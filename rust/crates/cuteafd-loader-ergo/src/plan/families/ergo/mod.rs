//! Ergo (`ErgoForCausalLM`, `model_type=ergo`): 64-layer hybrid attention GQA
//! (3 sliding window 512 interleaved RoPE : 1 global NoPE; 64 Q / 8 KV x 128),
//! F32 residual stream with vector-H learned residual gates, dense ReLU^2 layer 0
//! (`I=32768`), and 63 routed ungated ReLU^2 MoE layers (`256` experts top-8,
//! `I=4096`, shared expert `I=8192`, direct per-expert output RMSNorm scale).
//!
//! Supports both official stacked MXFP4 (`Amazon-FMR/Ergo`) and quantized
//! EXL3-K4-MC (`original`, `k8-compact`, `k6-compact`, `fp8-compact`) under one
//! shared core inventory and Spark TP + coordinator partial-reply combine plan.
use std::collections::{BTreeMap, BTreeSet};

use anyhow::{ensure, Result};
use cuteafd_core::{DType, FfnActivation};

use crate::{families::ergo::core::CoreInventory, families::ergo::ErgoAttention, families::ergo::ErgoConfig};
use cuteafd_loader_io::formats::exl3_storage::Exl3Codebook;
use cuteafd_loader_placement::{plan::checkpoint::Checkpoint, plan::format, plan::format::QuantOperand, plan::names::indexed};
use cuteafd_loader_plan::{plan::family::*, plan::spec::*};

pub mod measured;
mod placement;
#[cfg(test)]
mod tests;

pub struct Ergo;
pub static ERGO: Ergo = Ergo;

pub const PREFIX: &str = "layers.";
pub const HEAD: &str = "output";
pub const PACKAGE_MXFP4: &str = "ergo:mxfp4";
pub const PACKAGE_EXL3: &str = "ergo:exl3-k45-mul1";

#[derive(Clone)]
struct Tensor {
    shape: Vec<usize>,
    dtype: DType,
}

pub(super) struct Model {
    cfg: ErgoConfig,
    spec: ModelSpec,
    /// Non-core, non-routed text tensors and their structural contract.
    tensors: BTreeMap<String, Tensor>,
    /// Header byte counts by component.
    bytes: BTreeMap<Component, u64>,
    /// Every expected text tensor has a readable header.
    complete: bool,
    /// Routed formats observed (`mxfp4-g32`, `exl3-k4`, ...).
    expert_formats: Vec<String>,
    /// EXL3 codebook for per-expert checkpoints (`Some(Mul1)`), or `None` for MXFP4.
    expert_codebook: Option<Exl3Codebook>,
    core: CoreInventory,
    /// Header-bounded dense mount staging for 1 and 2 RTX ranks.
    target_mount: [cuteafd_loader_placement::shared::dense_read::MountLoad; 2],
}

pub fn is_exl3_routed_expert_tensor(name: &str) -> bool {
    let Some((_, rest)) = indexed(name, PREFIX) else {
        return false;
    };
    rest.strip_prefix("feed_forward.experts.")
        .and_then(|tail| tail.split_once('.'))
        .is_some_and(|(expert, proj)| !proj.is_empty() && expert.parse::<usize>().is_ok())
}

fn is_mxfp4_stacked_tensor(name: &str) -> bool {
    let Some((_, rest)) = indexed(name, PREFIX) else {
        return false;
    };
    matches!(
        rest,
        "feed_forward.up_proj"
            | "feed_forward.up_proj_scale"
            | "feed_forward.down_proj"
            | "feed_forward.down_proj_scale"
    )
}

impl Model {
    fn open(checkpoint: &Checkpoint) -> Result<Self> {
        let cfg = ErgoConfig::from_hf(&checkpoint.config)?;
        cfg.release_geometry()?;
        let (h, v, d) = (cfg.hidden, cfg.vocab_size, cfg.head_dim);
        let (q, kv) = (cfg.heads * d, cfg.kv_heads * d);
        let mut tensors = BTreeMap::new();
        let mut add = |name: String, shape: Vec<usize>, dtype| {
            tensors.insert(name, Tensor { shape, dtype });
        };
        add("tok_embeddings.weight".into(), vec![v, h], DType::F32);
        add("norm.weight".into(), vec![h], DType::F32);
        add(format!("{HEAD}.weight"), vec![v, h], DType::Bf16);
        for layer in 0..cfg.layers {
            let b = format!("{PREFIX}{layer}");
            for norm in [
                "attention_norm",
                "ffn_norm",
                "post_attention_norm",
                "post_ffn_norm",
            ] {
                add(format!("{b}.{norm}.weight"), vec![h], DType::F32);
            }
            for gate in ["post_attention_residual", "post_ffn_residual"] {
                add(format!("{b}.{gate}.scale"), vec![h], DType::F32);
            }
            add(format!("{b}.attention.q_norm.weight"), vec![d], DType::F32);
            add(format!("{b}.attention.k_norm.weight"), vec![d], DType::F32);
            add(
                format!("{b}.attention.wqkv.weight"),
                vec![q + 2 * kv, h],
                DType::Bf16,
            );
            add(format!("{b}.attention.wo.weight"), vec![h, q], DType::Bf16);
            if cfg.dense[layer] {
                add(
                    format!("{b}.feed_forward.up.weight"),
                    vec![cfg.dense_intermediate, h],
                    DType::Bf16,
                );
                add(
                    format!("{b}.feed_forward.down.weight"),
                    vec![h, cfg.dense_intermediate],
                    DType::Bf16,
                );
            } else {
                add(
                    format!("{b}.feed_forward.gate_kernel"),
                    vec![h, cfg.experts],
                    DType::Bf16,
                );
                add(
                    format!("{b}.feed_forward.router_bias"),
                    vec![cfg.experts],
                    DType::F32,
                );
                add(
                    format!("{b}.feed_forward.shared_up_proj"),
                    vec![h, cfg.shared_intermediate],
                    DType::Bf16,
                );
                add(
                    format!("{b}.feed_forward.shared_down_proj"),
                    vec![cfg.shared_intermediate, h],
                    DType::Bf16,
                );
                add(
                    format!("{b}.feed_forward.shared_expert_output_norm.scale"),
                    vec![h],
                    DType::F32,
                );
                add(
                    format!("{b}.feed_forward.expert_output_norm.scale"),
                    vec![cfg.experts, h],
                    DType::F32,
                );
            }
        }
        let spec = build_spec(&cfg, checkpoint);
        let core = CoreInventory::from_checkpoint(&cfg, checkpoint)?;
        let mut headers = BTreeMap::new();
        for tensor in &checkpoint.tensors {
            headers.insert(tensor.meta.name.as_str(), &tensor.meta);
        }
        let mut complete = checkpoint.missing_shards.is_empty();
        for (name, expected) in &tensors {
            let stem = name.strip_suffix(".weight").unwrap_or(name);
            if core.get_weight(name).is_some() || core.native.contains_key(stem) {
                continue;
            }
            let Some(meta) = headers.get(name.as_str()) else {
                let quantized_core = crate::families::ergo::core::split(&cfg, stem).is_some()
                    && checkpoint.contains_tensor(&format!("{stem}.trellis"));
                ensure!(
                    checkpoint.contains_tensor(name) || quantized_core,
                    "Ergo checkpoint lacks {name}"
                );
                complete = false;
                continue;
            };
            ensure!(
                meta.shape == expected.shape,
                "{name}: header shape {:?}, expected {:?}",
                meta.shape,
                expected.shape
            );
            ensure!(
                meta.dtype == expected.dtype,
                "{name}: header dtype {:?}, expected {:?}",
                meta.dtype,
                expected.dtype
            );
        }

        let mut bytes = BTreeMap::new();
        let mut formats = BTreeSet::new();
        for tensor in &checkpoint.tensors {
            if let Some(role) = ERGO.classify(&spec, &tensor.meta.name) {
                *bytes.entry(role.component).or_default() += tensor.meta.byte_length;
            }
            let name = tensor.meta.name.as_str();
            if is_exl3_routed_expert_tensor(name) {
                if let Some(stem) = name.strip_suffix(".trellis") {
                    let bits = tensor.meta.shape.get(2).map_or(0, |packed| packed / 16);
                    ensure!(
                        stem.ends_with(".up_proj") || stem.ends_with(".down_proj"),
                        "{name}: Ergo ungated MoE expects up_proj or down_proj trellis"
                    );
                    formats.insert(format!("exl3-k{bits}"));
                }
            } else if is_mxfp4_stacked_tensor(name) {
                formats.insert("mxfp4-g32".to_string());
            }
        }
        let has_mxfp4 = formats.iter().any(|f| f == "mxfp4-g32");
        let has_exl3 = formats.iter().any(|f| f.starts_with("exl3-"));
        ensure!(
            !(has_mxfp4 && has_exl3),
            "Ergo checkpoint mixes stacked MXFP4 and per-expert EXL3 routed tensors"
        );
        let expert_codebook = cuteafd_loader_placement::formats::exl3_classify::classify_routed_exl3_codebook(
            checkpoint,
            "Ergo",
            is_exl3_routed_expert_tensor,
        )?;
        if has_exl3 {
            ensure!(
                expert_codebook == Some(Exl3Codebook::Mul1),
                "Ergo EXL3 routed experts require MUL1 codebook (found {:?})",
                expert_codebook.map(|c| c.marker())
            );
        }
        Ok(Self {
            cfg,
            spec,
            tensors,
            bytes,
            complete,
            expert_formats: formats.into_iter().collect(),
            expert_codebook,
            core,
            target_mount: [
                crate::families::ergo::weight_layout::target_mount_load(checkpoint, 1)?,
                crate::families::ergo::weight_layout::target_mount_load(checkpoint, 2)?,
            ],
        })
    }

    pub(super) fn cfg(&self) -> &ErgoConfig {
        &self.cfg
    }
}

fn build_spec(cfg: &ErgoConfig, checkpoint: &Checkpoint) -> ModelSpec {
    let layers = (0..cfg.layers)
        .map(|layer| {
            let attention = match cfg.attention[layer] {
                ErgoAttention::Full => AttentionKind::Gqa {
                    heads: cfg.heads,
                    kv_heads: cfg.kv_heads,
                    head_dim: cfg.head_dim,
                },
                ErgoAttention::Sliding => AttentionKind::SlidingGqa {
                    heads: cfg.heads,
                    kv_heads: cfg.kv_heads,
                    head_dim: cfg.head_dim,
                    window: cfg.window,
                    sinks: false,
                },
            };
            let ffn = if cfg.dense[layer] {
                FfnKind::Dense {
                    intermediate: cfg.dense_intermediate,
                }
            } else {
                FfnKind::Moe
            };
            let rope = (cfg.attention[layer] == ErgoAttention::Sliding).then_some(RopeSpec {
                dims: cfg.head_dim,
                theta: cfg.rope_theta,
            });
            LayerSpec {
                attention,
                ffn,
                rope,
            }
        })
        .collect();
    ModelSpec {
        family: "ergo",
        architecture: checkpoint
            .architectures()
            .first()
            .cloned()
            .unwrap_or_default(),
        hidden: cfg.hidden,
        vocab: cfg.vocab_size,
        layers,
        moe: Some(MoeSpec {
            experts: cfg.experts,
            top_k: cfg.topk,
            intermediate: cfg.moe_intermediate,
            shared_experts: 1,
            shared_intermediate: cfg.shared_intermediate,
            scoring: "sigmoid logits with bias selection only; top-k renormalize (eps 1e-20)".into(),
            routed_scaling: Some(cfg.routed_scale),
            groups: None,
        }),
        speculator: None,
        tables: Vec::new(),
        vision: false,
        notes: vec![
            format!(
                "{} layers: {} sliding GQA (window {}, interleaved 128-dim RoPE {}) + {} full GQA (NoPE); {} Q / {} KV x {}; F32 residual stream with vector residual gates",
                cfg.layers,
                cfg.sliding_layers(),
                cfg.window,
                cfg.rope_theta,
                cfg.full_layers(),
                cfg.heads,
                cfg.kv_heads,
                cfg.head_dim
            ),
            format!(
                "L0 dense ReLU^2 ({}); L1..63 {} experts top-{} (I={}, ungated ReLU^2) + shared expert (I_s={}) + direct F32 expert_output_norm.scale",
                cfg.dense_intermediate, cfg.experts, cfg.topk, cfg.moe_intermediate, cfg.shared_intermediate
            ),
            "Spark experts: TP intermediate slices with per-expert partial replies and coordinator combine".into(),
        ],
    }
}

impl Family for Ergo {
    fn launch_description(&self, config: &serde_json::Value) -> anyhow::Result<cuteafd_loader_plan::plan::spec::LaunchDescription> {
        let model_type = config.get("model_type").and_then(serde_json::Value::as_str).unwrap_or("?");
        if model_type != "ergo" { anyhow::bail!("not ergo"); }
        let cfg = crate::families::ergo::ErgoConfig::from_hf(config)?;
        let first = cfg.dense.iter().position(|dense| !dense).unwrap_or(cfg.layers);
        Ok(cuteafd_loader_plan::plan::spec::LaunchDescription {
            family: "ergo", model_type: model_type.to_owned(), first_expert_layer: first, last_expert_layer: Some(cfg.layers - 1),
        })
    }

    fn id(&self) -> &'static str {
        "ergo"
    }

    fn runtime(&self) -> RuntimeStatus {
        RuntimeStatus::Serving
    }

    fn prefill_limits(&self) -> cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillLimits {
        cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillLimits {
            max_waves: 3,
            ..Default::default()
        }
    }

    fn eager_native_core_headers(&self) -> bool {
        true
    }

    fn expert_catalog(&self) -> bool {
        true
    }

    fn decode_lanes(&self) -> cuteafd_loader_plan::plan::decode_lanes::LaneSupport {
        cuteafd_loader_plan::plan::decode_lanes::LaneSupport::One {
            reason: "initial single-lane decode execution before two-lane measurement",
        }
    }

    fn decode_rows(&self) -> cuteafd_loader_plan::plan::decode_rows::DecodeRowSupport {
        cuteafd_loader_plan::plan::decode_rows::DecodeRowSupport::fixed(
            crate::families::ergo::lane::MAX_DECODE_ROWS as u32,
            7,
            "Ergo decode programs cover up to 128 rows (missing ergo_*_m256 export)",
        )
    }

    fn spark_decode(&self) -> Option<cuteafd_loader_plan::plan::spark_executions::SparkDecode> {
        Some(cuteafd_loader_plan::plan::spark_executions::SparkDecode {
            rows: cuteafd_loader_plan::plan::decode_rows::DEFAULT_DECODE_ROWS,
        })
    }

    fn detect(&self, checkpoint: &Checkpoint) -> bool {
        ErgoConfig::is_ergo(&checkpoint.config)
    }

    fn open(&self, checkpoint: &Checkpoint) -> Result<Box<dyn FamilyModel>, ConfigError> {
        Ok(Box::new(
            Model::open(checkpoint).map_err(ConfigError::from_anyhow)?,
        ))
    }

    fn classify(&self, spec: &ModelSpec, name: &str) -> Option<TensorRole> {
        if name.starts_with("tok_embeddings.") {
            return Some(TensorRole::new(Component::Embedding));
        }
        if name.starts_with("norm.") {
            return Some(TensorRole::new(Component::Norm));
        }
        if name.starts_with("output.") {
            return Some(TensorRole::new(Component::LmHead));
        }
        let (layer, rest) = indexed(name, PREFIX)?;
        let spec = spec.layers.get(layer)?;
        if rest.starts_with("attention.") {
            return Some(TensorRole::layer(Component::Attention, layer));
        }
        if matches!(
            rest.split('.').next(),
            Some("attention_norm" | "ffn_norm" | "post_attention_norm" | "post_ffn_norm")
        ) {
            return Some(TensorRole::layer(Component::Norm, layer));
        }
        if matches!(
            rest.split('.').next(),
            Some("post_attention_residual" | "post_ffn_residual")
        ) {
            return Some(TensorRole::layer(Component::ResidualMix, layer));
        }
        let tail = rest.strip_prefix("feed_forward.")?;
        match spec.ffn {
            FfnKind::None => None,
            FfnKind::Dense { .. } => {
                if tail.starts_with("up.") || tail.starts_with("down.") {
                    Some(TensorRole::layer(Component::DenseFfn, layer))
                } else {
                    None
                }
            }
            FfnKind::Moe => {
                if tail == "gate_kernel" || tail == "router_bias" {
                    Some(TensorRole::layer(Component::Router, layer))
                } else if tail == "shared_expert_output_norm.scale"
                    || tail == "expert_output_norm.scale"
                {
                    Some(TensorRole::layer(Component::Norm, layer))
                } else if tail.starts_with("shared_up_proj")
                    || tail.starts_with("shared_down_proj")
                {
                    Some(TensorRole::layer(Component::SharedExpert, layer))
                } else if matches!(
                    tail,
                    "up_proj" | "up_proj_scale" | "down_proj" | "down_proj_scale"
                ) {
                    Some(TensorRole::layer(Component::RoutedExpert, layer))
                } else if let Some((expert, proj)) =
                    tail.strip_prefix("experts.").and_then(|s| s.split_once('.'))
                {
                    if !proj.is_empty() {
                        expert
                            .parse::<usize>()
                            .ok()
                            .map(|id| TensorRole::expert(Component::RoutedExpert, layer, id))
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
        }
    }

    fn component_hint(&self, _component: Component) -> Option<Hint> {
        None
    }


    fn matches_expert_catalog_config(&self, config: &serde_json::Value) -> bool {
        crate::families::ergo::ErgoConfig::is_ergo(config)
    }
    fn read_expert_catalog(
        &self,
        snapshot: &std::path::Path,
        config: &serde_json::Value,
        checkpoint: Option<&Checkpoint>,
    ) -> Option<anyhow::Result<cuteafd_loader_placement::OfficialV41Catalog>> {
        Some(read_ergo_expert_catalog(snapshot, config, checkpoint))
    }
}

impl FamilyModel for Model {
    fn contract_admission(&self) -> bool {
        true
    }

    fn native_serving_admission(&self) -> bool {
        false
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
        crate::families::ergo::cache::ErgoCacheLayout::with_formats(
            &self.cfg,
            options.coordinator_ranks,
            options.ergo_kv.full,
            options.ergo_kv.sliding,
        )
        .map(|layout| Some(layout.geometry))
    }

    fn activation(&self, layer: usize, _shared: bool) -> Option<FfnActivation> {
        (layer < self.cfg.layers).then_some(FfnActivation::Relu2)
    }

    fn accepts(
        &self,
        role: &TensorRole,
        stem: &str,
        operand: &mut QuantOperand,
    ) -> Result<(), String> {
        if let Some(projection) = self.core.projections.get(stem) {
            cuteafd_loader_plan::plan::families::require(
                operand.exl3_routed() == Some((projection.bits, projection.codebook))
                    && operand.logical == [projection.stored_outputs, projection.shape[1]],
                || {
                    format!(
                        "{stem}: expected header-native K{} {} {:?} (stored N {}), found {}",
                        projection.bits,
                        projection.codebook.marker(),
                        projection.shape,
                        projection.stored_outputs,
                        cuteafd_loader_plan::plan::families::describe(operand)
                    )
                },
            )?;
            operand.logical = projection.shape.to_vec();
            return Ok(());
        }
        if let Some(projection) = self.core.native.get(stem) {
            let expected = if stem == HEAD {
                vec![self.cfg.vocab_size, self.cfg.hidden]
            } else {
                crate::families::ergo::core::checkpoint_shape(stem, projection.shape)
            };
            let valid_shape = operand.logical == expected
                || (stem == HEAD && operand.logical == projection.shape);
            return cuteafd_loader_plan::plan::families::require(
                valid_shape
                    && (operand.is_plain(&[format::Encoding::Bf16])
                        || operand.is_fp8_block(128, &[format::ScaleEncoding::F32]))
                    && operand.input_scale.is_none()
                    && operand.global_scale.is_none()
                    && operand.companions.is_empty(),
                || {
                    format!(
                        "{stem}: expected selected native BF16 or E4M3/F32 block128 {expected:?}, found {}",
                        cuteafd_loader_plan::plan::families::describe(operand)
                    )
                },
            );
        }
        if role.component == Component::RoutedExpert && role.expert.is_none() {
            let expected = match cuteafd_loader_plan::plan::families::leaf(stem) {
                "up_proj" => [self.cfg.experts, self.cfg.moe_intermediate, self.cfg.hidden],
                "down_proj" => [self.cfg.experts, self.cfg.hidden, self.cfg.moe_intermediate],
                _ => return Err(format!("{stem}: unknown Ergo stacked routed projection")),
            };
            return cuteafd_loader_plan::plan::families::require(
                operand.is_mxfp4(32)
                    && operand.logical == expected
                    && operand.input_scale.is_none()
                    && operand.companions.is_empty(),
                || {
                    format!(
                        "{stem}: expected stacked MXFP4 K32 {expected:?}, found {}",
                        cuteafd_loader_plan::plan::families::describe(operand)
                    )
                },
            );
        }
        if role.component == Component::RoutedExpert && role.expert.is_some() {
            let expected = match cuteafd_loader_plan::plan::families::leaf(stem) {
                "up_proj" => [self.cfg.moe_intermediate, self.cfg.hidden],
                "down_proj" => [self.cfg.hidden, self.cfg.moe_intermediate],
                _ => return Err(format!("{stem}: unknown Ergo per-expert projection")),
            };
            let codebook = self.expert_codebook.unwrap_or(Exl3Codebook::Mul1);
            return cuteafd_loader_plan::plan::families::require(
                operand.exl3_routed().is_some_and(|(bits, cb)| {
                    (2..=6).contains(&bits) && cb == codebook && codebook == Exl3Codebook::Mul1
                }) && operand.logical == expected,
                || {
                    format!(
                        "{stem}: expected EXL3 MUL1 {expected:?}, found {}",
                        cuteafd_loader_plan::plan::families::describe(operand)
                    )
                },
            );
        }
        let expected = self
            .tensors
            .get(stem)
            .or_else(|| self.tensors.get(&format!("{stem}.weight")))
            .or_else(|| self.tensors.get(&format!("{stem}.scale")))
            .ok_or_else(|| {
                format!(
                    "{stem}: outside the Ergo text tensor contract ({})",
                    cuteafd_loader_plan::plan::families::describe(operand)
                )
            })?;
        let encoding = match expected.dtype {
            DType::Bf16 => format::Encoding::Bf16,
            DType::F32 => format::Encoding::F32,
            _ => {
                return Err(format!(
                    "{stem}: unsupported Ergo tensor dtype {:?}",
                    expected.dtype
                ))
            }
        };
        cuteafd_loader_plan::plan::families::require(
            operand.logical == expected.shape
                && operand.is_plain(&[encoding])
                && operand.input_scale.is_none()
                && operand.companions.is_empty(),
            || {
                format!(
                    "{stem}: expected plain {:?} {:?}, found {}",
                    expected.dtype,
                    expected.shape,
                    cuteafd_loader_plan::plan::families::describe(operand)
                )
            },
        )
    }

    fn experts(&self, operand: &QuantOperand) -> Option<ExpertContract> {
        if operand.is_mxfp4(32) {
            return Some(ExpertContract {
                spark_worlds: crate::families::ergo::NativeSparkFormat::Mxfp4.worlds().to_vec(),
                package: PACKAGE_MXFP4.into(),
                block: 32,
                local: Ok("Ergo MXFP4 RTX expert onboarding package".into()),
            });
        }
        if operand
            .exl3_routed()
            .is_some_and(|(bits, cb)| (4..=5).contains(&bits) && cb == Exl3Codebook::Mul1)
        {
            return Some(ExpertContract {
                spark_worlds: crate::families::ergo::NativeSparkFormat::Exl3.worlds().to_vec(),
                package: PACKAGE_EXL3.into(),
                block: 128,
                local: Ok("Ergo EXL3 MUL1 RTX expert onboarding package".into()),
            });
        }
        None
    }

    fn placement(
        &self,
        input: &cuteafd_loader_plan::plan::PlanInput,
        report: &mut cuteafd_loader_plan::plan::PlanReport,
        options: &mut cuteafd_loader_plan::plan::layout::LayoutOptions,
        requested: cuteafd_loader_plan::plan::ExpertPlacement,
    ) -> Option<anyhow::Result<cuteafd_core::memory_layout::MemoryLayout>> {
        Some(Ok(placement::layout(
            self, input, report, options, requested,
        )))
    }
}

fn ergo_expert_shape(config: &serde_json::Value) -> anyhow::Result<cuteafd_loader_io::RoutedExpertShape> {
    use anyhow::{ensure, Context};
    let cfg = crate::families::ergo::ErgoConfig::from_hf(config)?;
    let first_layer = cfg.dense.iter().position(|dense| !dense).context("Ergo config has no MoE layer")?;
    ensure!(cfg.dense[first_layer..].iter().all(|dense| !dense), "Ergo MoE layers must follow the dense prefix");
    Ok(cuteafd_loader_io::RoutedExpertShape {
        layers: cfg.layers, first_layer, experts: cfg.experts, topk: cfg.topk,
        hidden: cfg.hidden, intermediate: cfg.moe_intermediate,
        draft_stages: 0, draft_experts: 0, activation: cuteafd_core::ExpertActivation::Relu2,
    })
}

fn ensure_ergo_mxfp4_format(catalog: &cuteafd_loader_placement::OfficialV41Catalog) -> anyhow::Result<()> {
    let actual = catalog.fp8().map(|fp8| fp8.format());
    anyhow::ensure!(actual == Some(cuteafd_loader_placement::formats::fp8_experts::ExpertFormat::Mxfp4),
        "Ergo MXFP4 catalog expected MXFP4 experts, found {actual:?}");
    Ok(())
}

fn read_ergo_expert_catalog(
    snapshot: &std::path::Path,
    config: &serde_json::Value,
    checkpoint: Option<&Checkpoint>,
) -> anyhow::Result<cuteafd_loader_placement::OfficialV41Catalog> {
    let shape = ergo_expert_shape(config)?;
    match config["quantization_config"]["quant_method"].as_str() {
        Some("mxfp4") => {
            let catalog = cuteafd_loader_placement::families::deepseek_v41::v41_catalog::fp8_catalog_with_checkpoint(snapshot, shape, checkpoint)?;
            ensure_ergo_mxfp4_format(&catalog)?;
            Ok(catalog)
        }
        Some("exl3") => {
            let catalog = cuteafd_loader_placement::families::deepseek_v41::v41_catalog::exl3_catalog_or_read(snapshot, shape, &[4, 5], checkpoint)?;
            if let Some(exl3) = catalog.exl3() {
                anyhow::ensure!(exl3.codebook() == cuteafd_loader_io::Exl3Codebook::Mul1,
                    "Ergo EXL3 routed experts require MUL1 codebook (found {})", exl3.codebook().marker());
            }
            Ok(catalog)
        }
        other => anyhow::bail!("Ergo routed experts serve from native MXFP4 or EXL3 MUL1 checkpoints, found {other:?}"),
    }
}

/// Ergo Spark worker inventory: opens only routed-expert shards directly from `view`'s index.
pub fn read_ergo_spark_catalog_view(
    view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView,
    rank: usize,
    world: usize,
) -> anyhow::Result<cuteafd_loader_placement::OfficialV41Catalog> {
    use anyhow::{ensure, Context};
    ensure!(rank < world && (1..=8).contains(&world), "Ergo Spark rank {rank} outside TP{world}");
    let config = view.config()?;
    let shape = ergo_expert_shape(&config)?;
    let norm_name = format!("layers.{}.feed_forward.expert_output_norm.scale", shape.first_layer);
    match config["quantization_config"]["quant_method"].as_str() {
        Some("mxfp4") => {
            ensure!(view.weight_map().is_some_and(|map| map.contains_key(&norm_name)),
                "Ergo Spark catalog requires indexed {norm_name}");
            let fp8 = cuteafd_loader_placement::formats::fp8_experts::Fp8ExpertTensors::read_ergo_spark_view(view, shape)?;
            let mut catalog = cuteafd_loader_placement::OfficialV41Catalog::from_fp8(view.snapshot(), shape, fp8);
            catalog.set_selected_source(view.clone());
            ensure_ergo_mxfp4_format(&catalog)?;
            Ok(catalog)
        }
        Some("exl3") => {
            let role_cp = Checkpoint::open_view_for_spark_role(
                view,
                &format!("spark{rank} (TP{world})"),
                |name| {
                    is_exl3_routed_expert_tensor(name)
                        && cuteafd_loader_placement::families::deepseek_v41::v41_catalog::hf_layer(name)
                            .is_some_and(|layer| (shape.first_layer..shape.layers).contains(&layer))
                },
            )?;
            ensure!(role_cp.weight_map.contains_key(&norm_name), "Ergo Spark catalog requires indexed {norm_name}");
            let mut catalog = cuteafd_loader_placement::families::deepseek_v41::v41_catalog::deepseek_v4_exl3_catalog_input_with_role(
                view.snapshot(), &role_cp.weight_map, shape, &[4, 5], Some(&role_cp), true,
            )?;
            let exl3 = catalog.exl3().context("Ergo EXL3 Spark catalog missing EXL3 manifest")?;
            ensure!(exl3.codebook() == cuteafd_loader_io::Exl3Codebook::Mul1,
                "Ergo EXL3 routed experts require MUL1 codebook (found {})", exl3.codebook().marker());
            catalog.set_selected_source(view.clone());
            Ok(catalog)
        }
        other => anyhow::bail!("Ergo routed experts serve from native MXFP4 or EXL3 MUL1 checkpoints, found {other:?}"),
    }
}
