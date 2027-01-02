//! RTX-resident LFM3. The published checkpoint ties the output head to its embedding.
use crate::{families::lfm3::Config, families::lfm3::Layer, families::lfm3::ModelWeights};
use cuteafd_loader_placement::{plan::checkpoint::Checkpoint, plan::format, plan::names::indexed};
use cuteafd_loader_plan::{plan::family::*, plan::spec::*};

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
    fn launch_description(&self, config: &serde_json::Value) -> anyhow::Result<cuteafd_loader_plan::plan::spec::LaunchDescription> {
        let model_type = config.get("model_type").and_then(serde_json::Value::as_str).unwrap_or("?");
        if model_type != "lfm3" { anyhow::bail!("not lfm3"); }
        let text = config.get("text_config").unwrap_or(config);
        let layers = match text.get("num_hidden_layers").and_then(serde_json::Value::as_u64) {
            Some(layers) if layers > 0 => layers as usize,
            _ => anyhow::bail!("config lacks num_hidden_layers"),
        };
        let Some(entries) = text.get("layer_types").and_then(serde_json::Value::as_array) else {
            anyhow::bail!("config lacks layer_types");
        };
        if entries.len() != layers { anyhow::bail!("layer_types must be a list of {layers} entries"); }
        if entries.iter().any(|entry| !matches!(entry.as_str(), Some("conv" | "full_attention" | "sliding_attention"))) {
            anyhow::bail!("layer_types has an unknown entry");
        }
        Ok(cuteafd_loader_plan::plan::spec::LaunchDescription {
            family: "lfm3", model_type: model_type.to_owned(), first_expert_layer: layers, last_expert_layer: Some(layers - 1),
        })
    }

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
        RuntimeStatus::Serving
    }
    fn prefill_limits(&self) -> cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillLimits {
        // One resident unit per rank: one workspace and one packed table set,
        // so one wave. The AOT programs take any page multiple up to the
        // compiled 4096-row capacity.
        cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillLimits {
            max_unit_rows: 4096,
            max_span_rows: 4096,
            max_waves: 1,
            capacities: &UNIT_ROWS,
            ..Default::default()
        }
    }
    fn decode_lanes(&self) -> cuteafd_loader_plan::plan::decode_lanes::LaneSupport {
        cuteafd_loader_plan::plan::decode_lanes::LaneSupport::One {
            reason: "RTX-resident dense LFM3 has no remote FFN latency to cover with a second decode lane (#199)",
        }
    }
    fn decode_rows(&self) -> cuteafd_loader_plan::plan::decode_rows::DecodeRowSupport {
        cuteafd_loader_plan::plan::decode_rows::DecodeRowSupport {
            single_gpu_max: 128,
            multi_gpu_max: cuteafd_loader_plan::plan::decode_rows::DEFAULT_DECODE_ROWS,
            native_draft_block: 15,
            default_draft_block: 15,
            missing_single_gpu: "LFM3 compiled verify/decode programs cover at most 128 rows",
            missing_multi_gpu: "LFM3 on two RTX serves without a drafter, so at most 64 decode rows apply",
        }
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
        None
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
        input: &cuteafd_loader_plan::plan::PlanInput,
        report: &mut cuteafd_loader_plan::plan::PlanReport,
        options: &mut cuteafd_loader_plan::plan::layout::LayoutOptions,
        requested: cuteafd_loader_plan::plan::ExpertPlacement,
    ) -> Option<anyhow::Result<cuteafd_core::memory_layout::MemoryLayout>> {
        Some(placement::layout(self, input, report, options, requested))
    }
    fn spec(&self) -> &ModelSpec {
        &self.spec
    }
    fn cache_geometry(
        &self,
        options: cuteafd_loader_placement::serving_capacity::CacheOptions,
    ) -> Result<
        Option<cuteafd_loader_placement::serving_capacity::FamilyCacheGeometry>,
        cuteafd_loader_placement::serving_capacity::CacheGeometryError,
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
            return cuteafd_loader_plan::plan::families::bf16(operand, stem);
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
