//! RTX-resident LFM3. The published checkpoint ties the output head to its embedding.
use crate::families::lfm3::{Config, Layer, ModelWeights};
use crate::plan::{checkpoint::Checkpoint, family::*, format, names::indexed, spec::*};

mod placement;

pub struct Lfm3;
pub static LFM3: Lfm3 = Lfm3;

/// Every 64-row page multiple up to the compiled 4096-row program capacity.
const UNIT_ROWS: [u32; 64] = {
    let mut rows = [0; 64];
    let mut page = 0;
    while page < rows.len() {
        rows[page] = 64 * (page as u32 + 1);
        page += 1;
    }
    rows
};

struct Model {
    spec: ModelSpec,
    weights: ModelWeights,
    config: Config,
}

impl Family for Lfm3 {
    fn id(&self) -> &'static str {
        "lfm3"
    }
    fn detect(&self, checkpoint: &Checkpoint) -> bool {
        checkpoint.model_type() == Some("lfm3")
            || checkpoint
                .architectures()
                .iter()
                .any(|a| a == "Lfm3ForCausalLM")
    }
    fn runtime(&self) -> RuntimeStatus {
        RuntimeStatus::Planned
    }
    fn prefill_limits(&self) -> crate::serving_capacity::prefill_waves::PrefillLimits {
        // One resident unit per rank: one workspace and one packed table set,
        // so one wave. The AOT programs take any page multiple up to the
        // compiled 4096-row capacity.
        crate::serving_capacity::prefill_waves::PrefillLimits {
            max_unit_rows: 4096,
            max_span_rows: 4096,
            max_waves: 1,
            capacities: &UNIT_ROWS,
            ..Default::default()
        }
    }
    fn decode_lanes(&self) -> crate::plan::decode_lanes::LaneSupport {
        crate::plan::decode_lanes::LaneSupport::One {
            reason: "RTX-resident dense LFM3 has no remote FFN latency to cover with a second decode lane (#199)",
        }
    }
    fn decode_rows(&self) -> crate::plan::decode_rows::DecodeRowSupport {
        crate::plan::decode_rows::DecodeRowSupport::fixed(
            crate::plan::decode_rows::DEFAULT_DECODE_ROWS,
            0,
            "LFM3 compiled verify/decode programs cover at most 64 rows (no bundled drafter)",
        )
    }
    fn open(&self, checkpoint: &Checkpoint) -> Result<Box<dyn FamilyModel>, ConfigError> {
        let cfg = Config::parse(checkpoint).map_err(ConfigError::from_anyhow)?;
        let weights = ModelWeights::open(&cfg, checkpoint).map_err(ConfigError::from_anyhow)?;
        let heads = cfg.num_attention_heads;
        let kv_heads = cfg.num_key_value_heads;
        let head_dim = cfg.head_dim;
        let layers = cfg
            .layer_types
            .iter()
            .map(|kind| {
                let (attention, rope) = match kind {
                    Layer::Conv => (
                        AttentionKind::ShortConv {
                            width: cfg.conv_width,
                        },
                        None,
                    ),
                    Layer::FullAttention => (
                        AttentionKind::Gqa {
                            heads,
                            kv_heads,
                            head_dim,
                        },
                        Some(&cfg.rope_parameters.full_attention),
                    ),
                    Layer::SlidingAttention => (
                        AttentionKind::SlidingGqa {
                            heads,
                            kv_heads,
                            head_dim,
                            window: cfg.sliding_window,
                            sinks: false,
                        },
                        Some(&cfg.rope_parameters.sliding_attention),
                    ),
                };
                LayerSpec {
                    attention,
                    ffn: FfnKind::Dense {
                        intermediate: cfg.intermediate_size,
                    },
                    rope: rope.map(|recipe| RopeSpec {
                        dims: head_dim,
                        theta: recipe.rope_theta,
                    }),
                }
            })
            .collect();
        let active = cfg
            .rope_parameters
            .full_attention
            .frequencies(head_dim)
            .iter()
            .filter(|&&f| f != 0.0)
            .count();
        let mut spec = ModelSpec { family: self.id(), architecture: "Lfm3ForCausalLM".into(), hidden: cfg.hidden_size,
            vocab: cfg.vocab_size, layers, moe: None, speculator: None, tables: Vec::new(), vision: false,
            notes: vec![format!("Full GQA rotates the first {active} pairs across head halves at distance {}; remaining pairs use identity. SWA rotates every pair.", head_dim/2),
                "Tied BF16 embedding/head. Each attention output is sigmoid-gated per query head; each residual branch is sandwich-normalized.".into()] };
        if checkpoint.tensors.len() == checkpoint.tensor_names().count()
            && checkpoint.missing_shards.is_empty()
        {
            for world in [1, 2] {
                let arenas = (0..world)
                    .map(|rank| {
                        weights
                            .rank_weights(checkpoint, rank, world)
                            .map(|plan| plan.arena.bytes())
                    })
                    .collect::<anyhow::Result<Vec<_>>>()
                    .map_err(ConfigError::from_anyhow)?;
                spec.notes.push(format!(
                    "{world} RTX target weight arena extents in bytes: {arenas:?}"
                ));
            }
        }
        Ok(Box::new(Model {
            spec,
            weights,
            config: cfg,
        }))
    }
    fn classify(&self, spec: &ModelSpec, name: &str) -> Option<TensorRole> {
        let (stem, _) = format::split_stem(name);
        match stem {
            "model.embed_tokens" => return Some(TensorRole::new(Component::Embedding)),
            "model.embedding_norm" => return Some(TensorRole::new(Component::Norm)),
            _ => {}
        }
        let (layer, suffix) = indexed(stem, "model.layers.")?;
        spec.layers.get(layer)?;
        let role = match suffix {
            "operator_norm" | "post_operator_norm" | "ffn_norm" | "post_ffn_norm" => {
                Component::Norm
            }
            "feed_forward.w1" | "feed_forward.w2" | "feed_forward.w3" => Component::DenseFfn,
            _ if suffix.starts_with("self_attn.") || suffix.starts_with("conv.") => {
                Component::Attention
            }
            _ => return None,
        };
        Some(TensorRole::layer(role, layer))
    }
    fn component_hint(&self, _: Component) -> Option<Hint> {
        Some(Hint { what: "LFM3 native execution is in development (#199)".into(),
            how: "Requires native RTX recurrent convolution, gated full/sliding attention and ModelOpt W4A4 FFN execution.".into() })
    }
}

impl FamilyModel for Model {
    fn contract_admission(&self) -> bool {
        true
    }
    fn native_serving_admission(&self) -> bool {
        true
    }
    fn placement(
        &self,
        input: &crate::plan::PlanInput,
        report: &mut crate::plan::PlanReport,
        options: &mut crate::plan::layout::LayoutOptions,
        requested: crate::plan::ExpertPlacement,
    ) -> Option<anyhow::Result<cuteafd_core::memory_layout::MemoryLayout>> {
        Some(placement::layout(self, input, report, options, requested))
    }
    fn spec(&self) -> &ModelSpec {
        &self.spec
    }
    fn cache_geometry(
        &self,
        options: crate::serving_capacity::CacheOptions,
    ) -> Result<
        Option<crate::serving_capacity::FamilyCacheGeometry>,
        crate::serving_capacity::CacheGeometryError,
    > {
        self.config
            .cache_geometry(
                options.lfm3_kv,
                options.coordinator_ranks,
                options.prefill_rows.max(options.decode_rows),
            )
            .map(Some)
    }

    fn activation(&self, layer: usize, shared: bool) -> Option<cuteafd_core::FfnActivation> {
        (!shared && layer < self.spec.layers.len())
            .then_some(cuteafd_core::FfnActivation::SiluBf16Product { limit: None })
    }
    fn accepts(
        &self,
        role: &TensorRole,
        stem: &str,
        operand: &mut format::QuantOperand,
    ) -> Result<(), String> {
        let weight = self
            .weights
            .modules
            .get(stem)
            .ok_or_else(|| format!("unrecognized LFM3 module {stem}"))?;
        if weight.role != *role || weight.shape != operand.logical || !operand.companions.is_empty()
        {
            return Err(format!(
                "{stem}: expected {:?} {:?}, found {:?}",
                weight.role, weight.shape, operand
            ));
        }
        if role.component != Component::DenseFfn {
            return super::bf16(operand, stem);
        }
        if operand.container == "u8"
            && operand.is_nvfp4()
            && operand.input_scale.is_some_and(|scale| {
                scale.encoding == format::ScaleEncoding::F32
                    && scale.direction == format::ScaleDirection::Multiply
            })
        {
            Ok(())
        } else {
            Err(format!(
                "{stem} requires ModelOpt NVFP4 with F32 weight and activation outer scales"
            ))
        }
    }
}
