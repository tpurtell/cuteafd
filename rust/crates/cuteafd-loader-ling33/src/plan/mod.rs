//! The Ling-3.3-flash family descriptor.
use crate::families::ling33::{
    cache::{self, KdaState, PAGE_ROWS},
    catalog::{self, Catalog, Format, Operand, Role, Tensor},
    config::MODEL_TYPE,
    routed::{self, ActivationClass},
    routed_fp8,
    Ling33Attention, Ling33Config,
};
mod layout;

use anyhow::{Context, Result};
use cuteafd_loader_placement::placement::AttentionPlacement;
use cuteafd_loader_placement::plan::checkpoint::{Checkpoint, CheckpointView};
use cuteafd_loader_placement::serving_capacity::{
    CacheGeometryError, CacheOptions, FamilyCacheGeometry, KvPlacement,
};
use cuteafd_loader_plan::plan::{self, family::*, family_policy::family_policy, spec::*, QuantOperand};
use serde_json::Value;

pub struct Ling33;
pub static LING33: Ling33 = Ling33;
pub const ID: &str = "ling33";

struct Model {
    view: Option<CheckpointView>,
    catalog: Catalog,
    spec: ModelSpec,
}

fn component(role: Role, spec: &ModelSpec) -> TensorRole {
    use Component as C;
    match role {
        Role::Embedding => TensorRole::new(C::Embedding),
        Role::FinalNorm => TensorRole::new(C::Norm),
        Role::Head => TensorRole::new(C::LmHead),
        Role::Vision => TensorRole::new(C::Vision),
        Role::Expert { layer, expert, .. } => TensorRole::expert(C::RoutedExpert, layer, expert),
        Role::Layer { layer, operand } => TensorRole::layer(
            match operand {
                Operand::InputNorm | Operand::PostAttentionNorm => C::Norm,
                Operand::IndexQ
                | Operand::IndexK
                | Operand::IndexKGate
                | Operand::IndexApe
                | Operand::IndexKNorm
                | Operand::IndexKNormBias
                | Operand::IndexWeights => C::Indexer,
                Operand::Router | Operand::RouterBias => C::Router,
                Operand::Gate | Operand::Up | Operand::Down
                    if spec.layers[layer].ffn == FfnKind::Moe =>
                {
                    C::SharedExpert
                }
                Operand::Gate | Operand::Up | Operand::Down => C::DenseFfn,
                _ => C::Attention,
            },
            layer,
        ),
    }
}

fn spec(cfg: &Ling33Config) -> ModelSpec {
    ModelSpec {
        family: ID,
        architecture: "BailingMoeV3VLForConditionalGeneration".into(),
        hidden: cfg.hidden,
        vocab: cfg.vocab,
        layers: (0..cfg.layers)
            .map(|layer| LayerSpec {
                attention: match cfg.attention[layer] {
                    Ling33Attention::Kda => AttentionKind::Kda,
                    Ling33Attention::SparseMla => AttentionKind::MlaDsa { indexer: true },
                },
                ffn: if cfg.is_moe(layer) {
                    FfnKind::Moe
                } else {
                    FfnKind::Dense { intermediate: cfg.dense_intermediate }
                },
                rope: (cfg.attention[layer] == Ling33Attention::SparseMla).then_some(RopeSpec {
                    dims: cfg.qk_rope_dim,
                    theta: cfg.rope_theta,
                }),
            })
            .collect(),
        moe: Some(MoeSpec {
            experts: cfg.experts,
            top_k: cfg.topk,
            intermediate: cfg.moe_intermediate,
            shared_experts: 1,
            shared_intermediate: cfg.shared_intermediate,
            scoring: "sigmoid".into(),
            routed_scaling: Some(cfg.routed_scaling),
            groups: Some((cfg.n_group, cfg.topk_group)),
        }),
        speculator: None,
        tables: Vec::new(),
        vision: true,
        notes: vec![
            "63 KDA layers + 9 Sparse CSA-MLA layers (7,15,...,71); L4..63 unclamped SiLU, L64..71 post-SiLU clamp 10.0; \
             4 Sparks use EP2xTP2 (E=256, I=640); 2bpw fits on 2x RTX PRO 6000 with 0 Sparks."
                .into(),
        ],
    }
}

impl Family for Ling33 {
    fn id(&self) -> &'static str {
        ID
    }
    fn runtime(&self) -> RuntimeStatus {
        RuntimeStatus::Serving
    }
    fn detect(&self, checkpoint: &Checkpoint) -> bool {
        Ling33Config::detect(&checkpoint.config)
    }
    fn media_cache_headroom(&self) -> bool {
        true
    }
    fn decode_lanes(&self) -> plan::decode_lanes::LaneSupport {
        family_policy(ID).unwrap().decode_lanes
    }
    fn decode_rows(&self) -> plan::decode_rows::DecodeRowSupport {
        family_policy(ID).unwrap().decode_rows
    }
    fn spark_decode(&self) -> Option<plan::spark_executions::SparkDecode> {
        family_policy(ID).unwrap().spark_decode
    }
    fn attention_precision(&self) -> plan::attention_precision::PrecisionSupport {
        plan::attention_precision::MLA_BF16_ONLY
    }
    fn optional(&self, component: Component) -> bool {
        matches!(component, Component::Vision)
    }
    fn vision_attention_label(&self) -> Option<&'static str> {
        Some("Ling vision (qwen3_moe_vit)")
    }
    fn launch_description(&self, config: &Value) -> Result<LaunchDescription> {
        let cfg = Ling33Config::from_hf(config)?;
        Ok(LaunchDescription {
            family: ID,
            model_type: MODEL_TYPE.into(),
            first_expert_layer: cfg.first_dense,
            last_expert_layer: Some(cfg.layers - 1),
        })
    }
    fn fitq2_family_layout(&self) -> bool {
        true
    }
    fn fitq2_dense_slices(
        &self,
        view: &CheckpointView,
        ranks: usize,
        attention: AttentionPlacement,
    ) -> Result<Option<plan::fitq2::DenseSlices>> {
        Catalog::open(view)?.dense_slices(view, ranks, attention).map(Some)
    }
    fn fitq2_components(&self, view: &CheckpointView) -> Result<Vec<plan::ComponentPlan>> {
        let catalog = Catalog::open(view)?;
        let spec = spec(&catalog.cfg);
        plan::fitq2::components(
            view.fitq2().context("Ling-3.3-flash needs a FITQ 2.0 manifest")?,
            |name, _| Ok(match catalog.tensors.get(name) {
                Some(tensor) => component(tensor.role, &spec).component,
                // The scales of an FP8 matrix, the only records that are no tensor of their own.
                None => component(catalog::role_by_name(name).with_context(|| format!("{name} is not a tensor of Ling-3.3-flash"))?, &spec).component,
            }),
            |_| false,
            [],
        )
    }
    fn open(&self, checkpoint: &Checkpoint) -> Result<Box<dyn FamilyModel>, ConfigError> {
        let catalog = Catalog::of(checkpoint).map_err(ConfigError::from_anyhow)?;
        Ok(Box::new(Model {
            spec: spec(&catalog.cfg),
            view: checkpoint.view.clone(),
            catalog,
        }))
    }
    fn classify(&self, spec: &ModelSpec, name: &str) -> Option<TensorRole> {
        catalog::role_by_name(name).map(|role| component(role, spec))
    }
    fn component_hint(&self, _: Component) -> Option<Hint> {
        None
    }
    fn matches_expert_catalog_config(&self, config: &Value) -> bool {
        Ling33Config::detect(config)
    }
    fn read_expert_catalog(
        &self,
        snapshot: &std::path::Path,
        config: &Value,
        checkpoint: Option<&Checkpoint>,
    ) -> Option<Result<cuteafd_loader_placement::ExpertCatalog>> {
        if checkpoint.is_some_and(|cp| cp.view.as_ref().is_some_and(|v| v.fitq2().is_some()))
            || cuteafd_loader_io::formats::fitq2::detected(config)
        {
            return None;
        }
        Some(Ling33Config::from_hf(config).and_then(|cfg| {
            let shape = routed_fp8::shape(&cfg);
            cuteafd_loader_placement::fp8_catalog_with_checkpoint(snapshot, shape, checkpoint)
        }))
    }
}

impl Model {
    fn experts(&self) -> Option<ExpertContract> {
        if self.catalog.format == Format::Fp8 {
            return Some(ExpertContract {
                package: routed_fp8::package(),
                block: 128,
                spark_worlds: (1..=routed_fp8::MAX_SPARKS).collect(),
                local: Ok("the FP8 experts of the official Ling-3.3-flash checkpoint on 1 card, or halved on 2".into()),
            });
        }
        let view = self.view.as_ref()?;
        let routed = self.catalog.routed_programs(view).ok()?;
        let unclamped = routed::package_name(ActivationClass::Unclamped, routed)
            .replacen("exl3-ling33_unclamped-", "ling33_unclamped:exl3-", 1);
        let clamp10 = routed::package_name(ActivationClass::Clamp10, routed)
            .replacen("exl3-ling33_clamp10-", "ling33_clamp10:exl3-", 1);
        Some(ExpertContract {
            package: format!("{unclamped} + {clamp10}"),
            block: 128,
            spark_worlds: routed::SPARK_WORLDS.to_vec(),
            local: Ok("Ling-3.3-flash FITQ 2.0 routed experts on 1 card, or halved on 2 (0-Spark 2bpw)".into()),
        })
    }

    fn tensor(&self, stem: &str) -> Result<&Tensor, String> {
        [format!("{stem}.weight"), stem.to_owned()]
            .iter()
            .find_map(|name| self.catalog.tensors.get(name))
            .ok_or_else(|| format!("{stem} is not a tensor of Ling-3.3-flash"))
    }
}

impl FamilyModel for Model {
    fn spec(&self) -> &ModelSpec {
        &self.spec
    }
    fn contract_admission(&self) -> bool {
        true
    }
    fn native_serving_admission(&self) -> bool {
        true
    }
    fn cache_geometry(&self, options: CacheOptions) -> Result<Option<FamilyCacheGeometry>, CacheGeometryError> {
        let gpus = options.coordinator_ranks;
        let unsupported = |what| CacheGeometryError::Unsupported { family: ID, what };
        if !matches!(gpus, 1 | 2) {
            return Err(unsupported("runs on 1 or 2 cards"));
        }
        if options.native_mtp_layers > 0 {
            return Err(unsupported("has no bundled native MTP layer (uses external dSpark)"));
        }
        if gpus == 2 && !matches!(options.attention_placement, None | Some(AttentionPlacement::Layers)) {
            return Err(unsupported("keeps every MLA layer whole on one of two cards (ATTENTION_PLACEMENT=layers)"));
        }
        let kda_state = KdaState::from_storage(options.kda_state)
            .map_err(|_| unsupported("requires KDA_STATE=f32 or bf16"))?;
        let decode_rows = usize::try_from(options.decode_rows).unwrap_or(cache::DECODE_ROWS);
        cache::check_record(options.mla_kv, decode_rows)
            .map_err(|_| unsupported("unsupported KV format / DECODE_ROWS combination"))?;
        let ranks = (0..gpus)
            .map(|gpu| {
                cache::rank_geometry(
                    &self.catalog.cfg,
                    gpu,
                    gpus,
                    options.mla_kv,
                    kda_state,
                    decode_rows,
                )
                .map_err(|_| CacheGeometryError::Overflow("Ling-3.3-flash cache"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Some(FamilyCacheGeometry {
            logical_unit_rows: PAGE_ROWS as u64,
            placement: if gpus == 2 {
                KvPlacement::PartitionedLayers
            } else {
                KvPlacement::SingleDevice
            },
            ranks,
        }))
    }
    fn placement(
        &self,
        input: &plan::PlanInput,
        report: &mut plan::PlanReport,
        options: &mut plan::layout::LayoutOptions,
        requested: plan::ExpertPlacement,
    ) -> Option<Result<cuteafd_core::memory_layout::MemoryLayout>> {
        report.experts = self.experts();
        Some(Ok(layout::layout(&self.catalog, input, report, options, requested)))
    }
    fn activation(&self, layer: usize, shared: bool) -> Option<cuteafd_core::FfnActivation> {
        self.catalog.cfg.activation(layer, shared)
    }
    fn accepts(&self, _role: &TensorRole, stem: &str, _: &mut QuantOperand) -> Result<(), String> {
        self.tensor(stem)?;
        Ok(())
    }
    /// The Sparks are admitted by it from the vendor's checkpoint. A FITQ package has an admission of its own.
    fn experts(&self, _: &QuantOperand) -> Option<ExpertContract> {
        (self.catalog.format == Format::Fp8).then(|| Model::experts(self)).flatten()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ling33_family_status_is_serving() {
        assert_eq!(LING33.runtime(), RuntimeStatus::Serving);
    }
}
