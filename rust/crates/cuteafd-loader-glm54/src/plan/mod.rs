//! The GLM-5.4 family descriptor.
use crate::families::glm54::{catalog, config, Catalog, GlmLoopConfig, Operand, Role, Tensor};
use anyhow::{Context, Result};
use cuteafd_loader_placement::placement::AttentionPlacement;
use cuteafd_loader_placement::plan::checkpoint::{Checkpoint, CheckpointView};
use cuteafd_loader_plan::plan::{self, family::*, family_policy::family_policy, spec::*, QuantOperand};

pub struct Glm54;
pub static GLM54: Glm54 = Glm54;
pub const ID: &str = "glm54";

struct Model {
    catalog: Catalog,
    spec: ModelSpec,
}

/// The part of the model a tensor belongs to. Layers after the physical ones are the built-in drafter.
fn component(role: Role, spec: &ModelSpec) -> TensorRole {
    use Component as C;
    let layers = spec.layers.len();
    match role {
        Role::Embedding => TensorRole::new(C::Embedding),
        Role::FinalNorm => TensorRole::new(C::Norm),
        Role::Head => TensorRole::new(C::LmHead),
        Role::LoopGate { .. } | Role::LoopGateBias { .. } => TensorRole::new(C::Other),
        Role::Vision => TensorRole::new(C::Vision),
        Role::Expert { layer, expert, .. } =>
            TensorRole::expert(if layer < layers { C::RoutedExpert } else { C::SpeculatorExpert }, layer, expert),
        Role::Layer { layer, .. } if layer >= layers => TensorRole::layer(C::Speculator, layer),
        Role::Layer { layer, operand } => TensorRole::layer(match operand {
            Operand::InputNorm | Operand::PostAttentionNorm => C::Norm,
            Operand::IndexQ | Operand::IndexK | Operand::IndexKNorm | Operand::IndexKNormBias | Operand::IndexWeights => C::Indexer,
            Operand::Router | Operand::RouterBias => C::Router,
            Operand::Gate | Operand::Up | Operand::Down if spec.layers[layer].ffn == FfnKind::Moe => C::SharedExpert,
            Operand::Gate | Operand::Up | Operand::Down => C::DenseFfn,
            _ => C::Attention,
        }, layer),
    }
}

fn spec(cfg: &GlmLoopConfig) -> ModelSpec {
    let l = &cfg.loops;
    ModelSpec {
        family: ID,
        architecture: config::ARCHITECTURE.into(),
        hidden: cfg.hidden,
        vocab: cfg.vocab_size,
        layers: (0..cfg.layers).map(|layer| LayerSpec {
            attention: AttentionKind::MlaDsa { indexer: cfg.indexer[layer] },
            ffn: if cfg.is_moe(layer) { FfnKind::Moe } else { FfnKind::Dense { intermediate: cfg.dense_intermediate } },
            rope: Some(RopeSpec { dims: cfg.qk_rope_head_dim, theta: cfg.rope_theta }),
        }).collect(),
        moe: Some(MoeSpec {
            experts: cfg.experts,
            top_k: cfg.topk,
            intermediate: cfg.moe_intermediate,
            shared_experts: cfg.shared_experts,
            shared_intermediate: cfg.moe_intermediate * cfg.shared_experts,
            scoring: "sigmoid".into(),
            routed_scaling: Some(cfg.routed_scale),
            groups: None,
        }),
        speculator: Some(SpeculatorSpec::NativeMtp { layers: cfg.mtp_layers }),
        tables: Vec::new(),
        vision: true,
        notes: vec![format!(
            "layers {}..{} run {} times: {} physical layers make {} logical ones; from the second cycle on they attend \
             to the first cycle's selection and to their own last {} positions",
            l.prelude, l.prelude + l.layers, l.cycles, cfg.layers, cfg.layers + (l.cycles - 1) * l.layers, l.window)],
    }
}

impl Family for Glm54 {
    fn id(&self) -> &'static str { ID }
    fn runtime(&self) -> RuntimeStatus { RuntimeStatus::Planned }
    fn detect(&self, checkpoint: &Checkpoint) -> bool {
        checkpoint.model_type() == Some(config::MODEL_TYPE)
    }
    fn media_cache_headroom(&self) -> bool { true }
    fn decode_lanes(&self) -> plan::decode_lanes::LaneSupport { family_policy(ID).unwrap().decode_lanes }
    fn decode_rows(&self) -> plan::decode_rows::DecodeRowSupport { family_policy(ID).unwrap().decode_rows }
    fn spark_decode(&self) -> Option<plan::spark_executions::SparkDecode> { family_policy(ID).unwrap().spark_decode }
    fn attention_precision(&self) -> plan::attention_precision::PrecisionSupport { plan::attention_precision::MLA }
    fn optional(&self, component: Component) -> bool {
        matches!(component, Component::Speculator | Component::SpeculatorExpert | Component::Vision)
    }
    fn launch_description(&self, root: &serde_json::Value) -> Result<LaunchDescription> {
        let cfg = GlmLoopConfig::from_hf(root)?;
        Ok(LaunchDescription {
            family: ID,
            model_type: config::MODEL_TYPE.into(),
            first_expert_layer: cfg.first_moe_layer,
            last_expert_layer: Some(cfg.layers - 1),
        })
    }
    fn fitq2_dense_slices(&self, view: &CheckpointView, ranks: usize, attention: AttentionPlacement)
        -> Result<Option<plan::fitq2::DenseSlices>> {
        Catalog::open(view)?.dense_slices(view, ranks, attention).map(Some)
    }
    fn fitq2_components(&self, view: &CheckpointView) -> Result<Vec<plan::ComponentPlan>> {
        let catalog = Catalog::open(view)?;
        let spec = spec(&catalog.cfg);
        // The built-in drafter is stored and accounted for, but nothing runs it yet (#1216).
        plan::fitq2::components(view.fitq2().context("GLM-5.4 needs a FITQ 2.0 manifest")?,
            |name, _| Ok(component(catalog.get(name)?.role, &spec).component),
            |part| matches!(part, Component::Speculator | Component::SpeculatorExpert), [])
    }
    fn open(&self, checkpoint: &Checkpoint) -> Result<Box<dyn FamilyModel>, ConfigError> {
        // The configuration comes first: it names the format of a checkpoint without a manifest.
        let catalog = GlmLoopConfig::from_hf(&checkpoint.config)
            .and_then(|_| Catalog::open(checkpoint.view.as_ref().context("GLM-5.4 needs a checkpoint view")?))
            .map_err(ConfigError::from_anyhow)?;
        Ok(Box::new(Model { spec: spec(&catalog.cfg), catalog }))
    }
    fn classify(&self, spec: &ModelSpec, name: &str) -> Option<TensorRole> {
        catalog::role(name).map(|role| component(role, spec))
    }
    fn component_hint(&self, component: Component) -> Option<Hint> {
        matches!(component, Component::Speculator | Component::SpeculatorExpert).then(|| Hint {
            what: "the built-in draft layer is not run".into(),
            how: "Draft with Inferact/GLM-5.4-DFlash2.".into(),
        })
    }
}

impl Model {
    fn tensor(&self, stem: &str) -> Result<&Tensor, String> {
        [format!("{stem}.weight"), stem.to_owned()].iter().find_map(|name| self.catalog.tensors.get(name))
            .ok_or_else(|| format!("{stem} is not a tensor of GLM-5.4"))
    }
}

impl FamilyModel for Model {
    fn spec(&self) -> &ModelSpec { &self.spec }
    fn activation(&self, layer: usize, _shared: bool) -> Option<cuteafd_core::FfnActivation> {
        (layer < self.catalog.cfg.layers).then_some(cuteafd_core::FfnActivation::SiluBf16Product { limit: None })
    }
    /// [`Catalog::open`] has checked forms and shapes, so only what has no program is left to refuse.
    fn accepts(&self, role: &TensorRole, stem: &str, _: &mut QuantOperand) -> Result<(), String> {
        self.tensor(stem)?;
        match role.component {
            Component::Speculator | Component::SpeculatorExpert => Err("the built-in draft layer is not run".into()),
            _ => Ok(()),
        }
    }
}
