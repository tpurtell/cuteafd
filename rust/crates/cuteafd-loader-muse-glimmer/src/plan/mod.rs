use crate::families::muse_glimmer::{weights, Config, KvLayout, Layer, WeightLayout};
use anyhow::Result;
use cuteafd_loader_placement::{
    formats::fitq2,
    placement::AttentionPlacement,
    plan::{
        checkpoint::{Checkpoint, CheckpointView},
        names::indexed,
    },
    serving_capacity::{
        prefill_waves::PrefillLimits, CacheGeometryError, CacheOptions, FamilyCacheGeometry,
    },
};
use cuteafd_loader_plan::plan::{self, family::*, family_policy::family_policy, spec::*};
pub mod admission;
pub mod drafter;

pub struct MuseGlimmer;
pub static MUSE_GLIMMER: MuseGlimmer = MuseGlimmer;
pub const ID: &str = "muse_glimmer";

struct Model {
    config: Config,
    spec: ModelSpec,
}
impl Family for MuseGlimmer {
    fn id(&self) -> &'static str {
        ID
    }
    fn detect(&self, c: &Checkpoint) -> bool {
        c.model_type() == Some(ID)
    }
    fn runtime(&self) -> RuntimeStatus {
        RuntimeStatus::Serving
    }
    fn media_cache_headroom(&self) -> bool {
        true
    }
    fn decode_rows(&self) -> plan::decode_rows::DecodeRowSupport {
        family_policy(ID).unwrap().decode_rows
    }
    fn decode_lanes(&self) -> plan::decode_lanes::LaneSupport {
        family_policy(ID).unwrap().decode_lanes
    }
    fn prefill_limits(&self) -> PrefillLimits {
        PrefillLimits {
            max_waves: 1,
            max_span_rows: 4096,
            ..Default::default()
        }
    }
    fn launch_description(&self, root: &serde_json::Value) -> Result<LaunchDescription> {
        let cfg = Config::parse(root)?;
        Ok(LaunchDescription {
            family: ID,
            model_type: ID.into(),
            first_expert_layer: cfg.num_hidden_layers,
            last_expert_layer: Some(cfg.num_hidden_layers - 1),
        })
    }
    fn open(&self, source: &Checkpoint) -> Result<Box<dyn FamilyModel>, ConfigError> {
        let cfg = Config::parse(&source.config).map_err(ConfigError::from_anyhow)?;
        // Role manifests open the BF16 index before any shards are staged.
        // Require the complete name inventory here. Placement and startup
        // still validate every tensor header through weights::validate.
        if source.tensors.is_empty()
            && source.missing_shards.is_empty()
            && source.view.as_ref().is_some_and(|v| v.fitq2().is_none())
        {
            if !source.weight_map.keys().eq(weights::inventory(&cfg).keys()) {
                return Err(ConfigError(
                    "Glimmer BF16 tensor index differs from configuration".into(),
                ));
            }
        } else {
            weights::validate(source, &cfg).map_err(ConfigError::from_anyhow)?;
        }
        let (heads, kv_heads, head_dim) = (
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.head_dim,
        );
        let layers = cfg
            .layer_types
            .iter()
            .zip(&cfg.layer_rope_theta)
            .map(|(&kind, &theta)| LayerSpec {
                attention: match kind {
                    Layer::FullAttention => AttentionKind::Gqa {
                        heads,
                        kv_heads,
                        head_dim,
                    },
                    Layer::SlidingAttention => AttentionKind::SlidingGqa {
                        heads,
                        kv_heads,
                        head_dim,
                        window: cfg.sliding_window,
                        sinks: false,
                    },
                },
                rope: (kind == Layer::SlidingAttention).then_some(RopeSpec {
                    dims: head_dim,
                    theta,
                }),
                ffn: FfnKind::Dense {
                    intermediate: cfg.intermediate_size,
                },
            })
            .collect();
        let spec=ModelSpec{family:ID,architecture:"MuseGlimmerForConditionalGeneration".into(),hidden:cfg.hidden_size,vocab:cfg.vocab_size,layers,moe:None,speculator:None,tables:vec![],vision:true,
      notes:vec!["Three sliding RoPE layers per full NoPE layer. Dense SwiGLU and per-channel attention gates.".into()]};
        Ok(Box::new(Model { config: cfg, spec }))
    }
    fn classify(&self, spec: &ModelSpec, name: &str) -> Option<TensorRole> {
        if cuteafd_loader_io::media::muse_vision::is_tensor(name) {
            return Some(TensorRole::new(Component::Vision));
        }
        match name {
            "lm_head.weight" => return Some(TensorRole::new(Component::LmHead)),
            "model.language_model.embed_tokens.weight" => {
                return Some(TensorRole::new(Component::Embedding))
            }
            "model.language_model.norm.weight" => return Some(TensorRole::new(Component::Norm)),
            _ => {}
        }
        let (layer, suffix) = indexed(name, "model.language_model.layers.")?;
        spec.layers.get(layer)?;
        let component = if suffix.starts_with("self_attn.") {
            Component::Attention
        } else if suffix.starts_with("mlp.") {
            Component::DenseFfn
        } else if suffix.ends_with("_layernorm.weight") {
            Component::Norm
        } else {
            return None;
        };
        Some(TensorRole::layer(component, layer))
    }
    fn component_hint(&self, _: Component) -> Option<Hint> {
        None
    }
    fn fitq2_dense_slices(
        &self,
        view: &CheckpointView,
        ranks: usize,
        _: AttentionPlacement,
    ) -> Result<Option<plan::fitq2::DenseSlices>> {
        let cfg = Config::parse(&view.config()?)?;
        fitq2::dense_slices(view, ranks, &weights::inventory(&cfg), weights::CORE_WIDTHS, weights::split).map(Some)
    }
    fn fitq2_dense_accounting(
        &self,
        ctx: &plan::fitq2::Fitq2PlanContext<'_>,
    ) -> Result<Option<fitq2::ResidentAccounting>> {
        let source = ctx.input.checkpoint();
        let cfg = Config::parse(&source.config)?;
        weights::validate(source, &cfg)?;
        let rank = WeightLayout::new(source, &cfg, 0, ctx.rtx_gpus)?;
        let mut exact = fitq2::plan_exact_staging(ctx.view)?;
        let local_vision = ctx.options.vision != plan::MediaMode::Off
            && !admission::spark_vision(ctx.options.vision, ctx.options.placement.spark_ranks());
        if !local_vision {
            exact.retain(|t| !cuteafd_loader_io::media::muse_vision::is_tensor(&t.record_name));
        }
        for t in &mut exact {
            if t.record_name == "lm_head.weight" {
                t.part.byte_length /= ctx.rtx_gpus as u64;
            }
        }
        let mut accounting = fitq2::resident_accounting(&exact, &rank.dense, &[])?;
        let mut total = rank.arena.bytes();
        let mut padding = rank.arena.padding_bytes();
        if local_vision {
            let tower = rank
                .vision
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("missing Glimmer vision arena"))?;
            total += tower.bytes();
            padding += tower.padding_bytes();
            // Generated axial positions are resident FP32 constants, not arena padding.
            accounting.exact_bytes += tower
                .view("inv_freq")
                .ok_or_else(|| anyhow::anyhow!("missing vision frequencies"))?
                .bytes() as u64;
        }
        accounting.peak_transient_staging_bytes = rank.peak_staging_bytes()?;
        accounting.dense_arena_alignment_bytes = padding as u64;
        accounting.total_resident_bytes = total as u64;
        accounting.validate()?;
        Ok(Some(accounting))
    }
}
impl FamilyModel for Model {
    fn spec(&self) -> &ModelSpec {
        &self.spec
    }
    fn native_serving_admission(&self) -> bool {
        true
    }
    fn contract_admission(&self) -> bool {
        true
    }
    fn cache_geometry(
        &self,
        o: CacheOptions,
    ) -> Result<Option<FamilyCacheGeometry>, CacheGeometryError> {
        KvLayout::new(
            &self.config,
            o.coordinator_ranks,
            o.glimmer_kv,
            o.decode_rows,
        )
        .map(|kv| Some(kv.geometry))
    }
    fn activation(&self, l: usize, shared: bool) -> Option<cuteafd_core::FfnActivation> {
        (!shared && l < self.config.num_hidden_layers)
            .then_some(cuteafd_core::FfnActivation::SiluBf16Product { limit: None })
    }
    fn accepts(
        &self,
        _: &TensorRole,
        stem: &str,
        operand: &mut plan::QuantOperand,
    ) -> Result<(), String> {
        plan::families::bf16(operand, stem)
    }
    fn placement(
        &self,
        input: &plan::PlanInput,
        report: &mut plan::PlanReport,
        opts: &mut plan::layout::LayoutOptions,
        requested: plan::ExpertPlacement,
    ) -> Option<Result<cuteafd_core::memory_layout::MemoryLayout>> {
        Some(admission::layout(input, report, opts, requested))
    }
}
