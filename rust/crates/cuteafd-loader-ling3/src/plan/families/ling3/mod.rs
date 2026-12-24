//! Ling-3.2-flash (`bailing_moe_v3_vl` / `BailingMoeV3VLForConditionalGeneration`):
//! 63 KDA + 9 gated MLA layers, 4 dense then 68 group-routed MoE layers, one
//! NextN MTP layer and a bundled vision tower. Opens the official FP8 release
//! (E4M3 128 x 128 blocks with FP32 `weight_scale_inv`) and the plain
//! EXL3-K4 package (#515: MUL1 K4 routed experts, the FP8 core byte for byte)
//! from their own config and safetensors headers. Planned until the ling3
//! kernels (#503-#505), engine (#506), MTP executor (#508) and vision (#510) land.
use std::collections::BTreeMap;

use anyhow::{ensure, Result};
use cuteafd_core::FfnActivation;

use crate::{families::ling3::cache, families::ling3::kit::SPARK_PREFILL_CAPACITY, families::ling3::weights, families::ling3::Ling3Attention, families::ling3::Ling3Config};
use cuteafd_loader_io::formats::exl3_storage::Exl3Codebook;
use cuteafd_loader_placement::{plan::checkpoint::Checkpoint, plan::format, plan::format::QuantOperand};
use cuteafd_loader_plan::{plan::family::*, plan::spec::*};
use cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillLimits;

mod placement;
pub use placement::{header_inventory, media_inventory};
#[cfg(any(test, feature = "test-support"))]
pub mod tests;

pub struct Ling3;
pub static LING3: Ling3 = Ling3;

pub const PACKAGE_FP8: &str = cuteafd_loader_placement::placement::shared_helpers::LING3_FP8_PACKAGE;
pub const PACKAGE_EXL3: &str = cuteafd_loader_placement::placement::shared_helpers::LING3_EXL3_PACKAGE;

/// How one logical weight is stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Storage {
    /// A projection: BF16 or E4M3 with FP32 128 x 128 block scales.
    Linear,
    /// A vector or small table kept in BF16 or F32 (norms, conv taps, A_log, biases).
    Plain,
    /// A routed expert projection: FP8 block 128 or EXL3 K4 MUL1.
    Routed,
}

pub(super) struct Model {
    cfg: Ling3Config,
    spec: ModelSpec,
    /// Logical shape and storage by stem.
    contract: BTreeMap<String, (Vec<usize>, Storage)>,
    /// The checkpoint stores the NextN layer (`model.layers.{layers}.eh_proj`).
    mtp: bool,
}

/// E4M3 with FP32 scales whose rows fit one partial 128-row block (the NextN
/// `g_proj` [64, 4096] with a [1, 32] grid): the same storage as block 128.
fn fp8_one_partial_block(operand: &QuantOperand) -> bool {
    operand.encoding == format::Encoding::E4m3 && operand.scale.as_ref().is_some_and(|scale| scale.cols == 128
        && scale.encoding == format::ScaleEncoding::F32
        && matches!(scale.rows, format::RowTiling::Uniform { rows } if operand.logical.first() == Some(&rows) && rows < 128))
}

fn add_linear(contract: &mut BTreeMap<String, (Vec<usize>, Storage)>, stem: String, n: usize, k: usize) {
    contract.insert(stem, (vec![n, k], Storage::Linear));
}

impl Model {
    fn open(checkpoint: &Checkpoint) -> Result<Self> {
        let cfg = Ling3Config::from_hf(&checkpoint.config)?;
        let mtp_stem = format!("{}{}.eh_proj.weight", weights::LAYERS, cfg.mtp_layer());
        let mtp = checkpoint.contains_tensor(&mtp_stem);
        let (h, v) = (cfg.hidden, cfg.vocab);
        let mut contract = BTreeMap::new();
        contract.insert("model.word_embeddings".into(), (vec![v, h], Storage::Linear));
        contract.insert("lm_head".into(), (vec![v, h], Storage::Linear));
        contract.insert("model.norm".into(), (vec![h], Storage::Plain));
        let heads = cfg.heads;
        let layers = cfg.layers + usize::from(mtp);
        for layer in 0..layers {
            let base = format!("{}{layer}", weights::LAYERS);
            let next = layer == cfg.layers;
            for norm in ["input_layernorm", "post_attention_layernorm"] {
                contract.insert(format!("{base}.{norm}"), (vec![h], Storage::Plain));
            }
            let a = format!("{base}.attention");
            if !next && cfg.attention[layer] == Ling3Attention::Kda {
                let d = cfg.kda_width();
                for proj in ["q_proj", "k_proj", "v_proj", "f_proj", "g_proj"] {
                    add_linear(&mut contract, format!("{a}.{proj}"), d, h);
                }
                add_linear(&mut contract, format!("{a}.b_proj"), heads, h);
                add_linear(&mut contract, format!("{a}.o_proj"), h, d);
                for conv in ["q_conv1d", "k_conv1d", "v_conv1d"] {
                    contract.insert(format!("{a}.{conv}"), (vec![d, 1, cfg.conv_kernel], Storage::Plain));
                }
                contract.insert(format!("{a}.A_log"), (vec![heads], Storage::Plain));
                contract.insert(format!("{a}.dt_bias"), (vec![d], Storage::Plain));
                contract.insert(format!("{a}.o_norm"), (vec![cfg.kda_head_dim], Storage::Plain));
            } else {
                add_linear(&mut contract, format!("{a}.q_a_proj"), cfg.q_lora_rank, h);
                add_linear(&mut contract, format!("{a}.q_b_proj"), heads * cfg.q_head_dim(), cfg.q_lora_rank);
                add_linear(&mut contract, format!("{a}.kv_a_proj_with_mqa"), cfg.kv_lora_rank + cfg.qk_rope_dim, h);
                add_linear(&mut contract, format!("{a}.kv_b_proj"), heads * (cfg.qk_nope_dim + cfg.v_head_dim),
                    cfg.kv_lora_rank);
                add_linear(&mut contract, format!("{a}.dense"), h, heads * cfg.v_head_dim);
                add_linear(&mut contract, format!("{a}.g_proj"), heads, h);
                contract.insert(format!("{a}.q_a_layernorm"), (vec![cfg.q_lora_rank], Storage::Plain));
                contract.insert(format!("{a}.kv_a_layernorm"), (vec![cfg.kv_lora_rank], Storage::Plain));
            }
            let m = format!("{base}.mlp");
            let ffn = |contract: &mut BTreeMap<_, _>, prefix: String, i: usize, storage: Storage| {
                for (proj, n, k) in [("gate_proj", i, h), ("up_proj", i, h), ("down_proj", h, i)] {
                    contract.insert(format!("{prefix}.{proj}"), (vec![n, k], storage));
                }
            };
            if !next && !cfg.is_moe(layer) {
                ffn(&mut contract, m, cfg.dense_intermediate, Storage::Linear);
                continue;
            }
            add_linear(&mut contract, format!("{m}.gate"), cfg.experts, h);
            contract.insert(format!("{m}.gate.expert_bias"), (vec![cfg.experts], Storage::Plain));
            ffn(&mut contract, format!("{m}.shared_experts"), cfg.shared_intermediate, Storage::Linear);
            for expert in 0..cfg.experts {
                ffn(&mut contract, format!("{m}.experts.{expert}"), cfg.moe_intermediate, Storage::Routed);
            }
            if next {
                add_linear(&mut contract, format!("{base}.eh_proj"), h, 2 * h);
                for norm in ["enorm", "hnorm", "final_layernorm"] {
                    contract.insert(format!("{base}.{norm}"), (vec![h], Storage::Plain));
                }
            }
        }
        // Open is structural: every contract stem has a member by name, so a
        // missing tensor is a typed open error naming it; dtype/shape drift is
        // an `accepts` verdict in the census.
        for stem in contract.keys() {
            let present = checkpoint.contains_tensor(&format!("{stem}.weight")) || checkpoint.contains_tensor(stem)
                || checkpoint.contains_tensor(&format!("{stem}.trellis"));
            ensure!(present, "Ling-3.2-flash checkpoint lacks {stem}");
        }
        let vision = cfg.vision.is_some() && checkpoint.contains_tensor("model.visual.patch_embed.proj.weight");
        let spec = spec(&cfg, mtp, vision, checkpoint);
        Ok(Self { cfg, spec, contract, mtp })
    }

    fn expected(&self, stem: &str) -> Option<&(Vec<usize>, Storage)> {
        self.contract.get(stem).or_else(|| stem.strip_suffix(".weight").and_then(|s| self.contract.get(s)))
    }

    pub(super) fn cfg(&self) -> &Ling3Config { &self.cfg }
    pub(super) fn has_mtp(&self) -> bool { self.mtp }
}

/// The catalog is a header/ownership fact, not an installed kernel receipt.
/// EXL3's adjacent decoder tier is not a second stored weight format; NextN
/// stays native FP8 even when every backbone expert is K4 MUL1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoutedCatalogFormat { Fp8, Exl3K4 }

pub fn routed_catalog_contract(checkpoint: &Checkpoint)
    -> Result<(cuteafd_loader_io::RoutedExpertShape, RoutedCatalogFormat, bool)> {
    use anyhow::Context;
    use cuteafd_core::DType;
    ensure!(checkpoint.missing_shards.is_empty(), "Ling expert catalog needs readable shards: {:?}", checkpoint.missing_shards);
    let model = Model::open(checkpoint)?;
    let cfg = &model.cfg;
    // Refuse orphan NextN headers even if its discriminator was removed.
    for name in checkpoint.tensor_names() {
        if let Some(layer) = name.strip_prefix(weights::LAYERS).and_then(|tail| tail.split('.').next())
            .and_then(|layer| layer.parse::<usize>().ok()) {
            ensure!(layer < cfg.layers || (layer == cfg.layers && model.mtp),
                "Ling unexpected or incomplete NextN layer tensor {name}");
        }
    }
    let routed = |name: &str| name.contains(".mlp.experts.");
    // Check every indexed routed member is present in its declared shard. An
    // omitted member must not disappear behind a first-layer family guess.
    let mut indexed = checkpoint.weight_map.iter().filter(|(name, _)| routed(name))
        .map(|(name, shard)| (name.as_str(), shard.as_str())).collect::<BTreeMap<_, _>>();
    ensure!(!indexed.is_empty(), "Ling expert catalog has no indexed routed tensors");
    let tensors = checkpoint.tensors.iter().filter(|tensor| routed(&tensor.meta.name));
    for tensor in tensors.clone() {
        ensure!(indexed.remove(tensor.meta.name.as_str()) == Some(tensor.shard.as_str()),
            "Ling expert header {} has duplicate or incorrect index ownership", tensor.meta.name);
    }
    ensure!(indexed.is_empty(), "Ling expert catalog is missing routed header {:?}", indexed.keys().next());
    let mut groups = format::group_tensor_refs(tensors);
    let mut backbone = None;
    for layer in cfg.first_dense..cfg.layers + usize::from(model.mtp) {
        let draft = layer == cfg.layers;
        for expert in 0..cfg.experts {
            for projection in ["gate_proj", "up_proj", "down_proj"] {
                let stem = format!("{}{}.mlp.experts.{expert}.{projection}", weights::LAYERS, layer);
                let members = groups.remove(&stem).with_context(|| format!("missing Ling expert {stem}"))?;
                let mut operand = format::detect(&members)?;
                let component = if draft { Component::SpeculatorExpert } else { Component::RoutedExpert };
                model.accepts(&TensorRole::expert(component, layer, expert), &stem, &mut operand)
                    .map_err(anyhow::Error::msg)?;
                let kind = if cuteafd_loader_plan::plan::families::fp8_f32_block128(&operand) {
                    ensure!(members.len() == 2 && members.contains_key("weight") && members.contains_key("weight_scale_inv"),
                        "Ling expert {stem} requires exactly weight and weight_scale_inv");
                    RoutedCatalogFormat::Fp8
                } else {
                    ensure!(operand.exl3_routed() == Some((4, Exl3Codebook::Mul1))
                        && members.len() == 4 && ["trellis", "suh", "svh", "mul1"].iter().all(|key| members.contains_key(*key)),
                        "Ling expert {stem} requires exactly uniform K4 MUL1 trellis and rotations");
                    RoutedCatalogFormat::Exl3K4
                };
                if draft {
                    ensure!(kind == RoutedCatalogFormat::Fp8, "Ling NextN expert {stem} must stay native FP8");
                } else {
                    ensure!(*backbone.get_or_insert(kind) == kind, "Ling backbone mixes routed expert formats at {stem}");
                }
            }
        }
    }
    ensure!(groups.is_empty(), "unexpected Ling routed expert header {:?}", groups.keys().next());
    let backbone = backbone.context("Ling expert catalog has no backbone experts")?;
    if let Some(quant) = checkpoint.quantization() {
        let method = match backbone { RoutedCatalogFormat::Fp8 => "fp8", RoutedCatalogFormat::Exl3K4 => "exl3" };
        ensure!(quant.get("quant_method").and_then(serde_json::Value::as_str) == Some(method),
            "Ling routed headers require quant_method {method}");
        if backbone == RoutedCatalogFormat::Fp8 {
            ensure!(quant["weight_block_size"] == serde_json::json!([128, 128]),
                "Ling FP8 routed experts require 128x128 block scales");
        }
    }
    if model.mtp {
        for (leaf, dims) in [("eh_proj.weight", [cfg.hidden, 2 * cfg.hidden]),
            ("mlp.gate.weight", [cfg.experts, cfg.hidden])] {
            let name = format!("{}{}.{leaf}", weights::LAYERS, cfg.layers);
            let header = checkpoint.header(&name).with_context(|| format!("missing Ling NextN header {name}"))?;
            ensure!(header.dtype == DType::Bf16 && header.shape == dims,
                "Ling NextN {name} must retain its BF16 shape {dims:?}");
        }
    }
    Ok((routed_shape(cfg), backbone, model.mtp))
}

/// The NextN layer's FP8 experts, which a Ling checkpoint keeps beside any backbone format.
pub fn read_nextn_experts(checkpoint: &Checkpoint) -> Result<cuteafd_loader_placement::formats::fp8_experts::Fp8ExpertTensors> {
    let shape = routed_shape(&Ling3Config::from_hf(&checkpoint.config)?);
    cuteafd_loader_placement::formats::fp8_experts::Fp8ExpertTensors::read_layer_with_checkpoint(checkpoint, shape, shape.layers)
}

/// The gated transport shape only. No family-wide activation bank is selected
/// here, and the native NextN owner remains separate.
pub fn routed_shape(cfg: &Ling3Config) -> cuteafd_loader_io::RoutedExpertShape {
    cuteafd_loader_io::RoutedExpertShape { layers: cfg.layers, first_layer: cfg.first_dense,
        experts: cfg.experts, topk: cfg.topk, hidden: cfg.hidden, intermediate: cfg.moe_intermediate,
        draft_stages: 0, draft_experts: 0, activation: cuteafd_core::ExpertActivation::SiluUnclamped }
}

/// The shared EXL3 manifest reader also sees the retained native core. Ling
/// is not Mistral: its core and NextN retain native FP8/BF16/F32, and only
/// the numbered backbone experts may have a plain K4 MUL1 storage map.
pub fn check_exl3_retained_native_headers(config: &serde_json::Value,
    derived: &cuteafd_loader_io::formats::exl3_storage::Exl3StorageMap,
    headers: &[&cuteafd_loader_io::SafetensorsTensorMetadata]) -> Result<()> {
    use anyhow::Context;
    use cuteafd_core::DType;
    let cfg = Ling3Config::from_hf(config)?;
    for (stem, module) in derived {
        let layer_expert = stem.strip_prefix(weights::LAYERS).and_then(|tail| tail.split_once(".mlp.experts."))
            .and_then(|(layer, tail)| tail.split_once('.').map(|(expert, projection)| (layer, expert, projection)))
            .and_then(|(layer, expert, projection)| Some((layer.parse::<usize>().ok()?, expert.parse::<usize>().ok()?, projection)));
        ensure!(layer_expert.is_some_and(|(layer, expert, projection)| (cfg.first_dense..cfg.layers).contains(&layer)
            && expert < cfg.experts && matches!(projection, "gate_proj" | "up_proj" | "down_proj"))
            && module.bits == 4 && module.codebook == Exl3Codebook::Mul1,
            "Ling EXL3 storage map must contain only K4 MUL1 backbone expert projections: {stem}");
    }
    let by_name = headers.iter().map(|&header| (header.name.as_str(), header)).collect::<BTreeMap<_, _>>();
    ensure!(by_name.len() == headers.len(), "duplicate Ling native header");
    for &header in headers {
        let (stem, _) = format::split_stem(&header.name);
        if derived.contains_key(stem) { continue; }
        if let Some(weight) = header.name.strip_suffix("_scale_inv") {
            let weight = by_name.get(weight).with_context(|| format!("orphan Ling native scale {}", header.name))?;
            ensure!(weight.dtype == DType::F8E4M3, "native scale {} requires an FP8 weight", header.name);
        }
        match header.dtype {
            DType::F8E4M3 => {
                ensure!(header.name.ends_with(".weight") && header.shape.len() == 2,
                    "Ling native FP8 projection {} must be a matrix weight", header.name);
                let scale = format!("{}_scale_inv", header.name);
                let grid = by_name.get(scale.as_str()).with_context(|| format!("missing Ling native scale {scale}"))?;
                ensure!(grid.dtype == DType::F32 && grid.shape == [header.shape[0].div_ceil(128), header.shape[1].div_ceil(128)],
                    "invalid Ling native FP8 scale grid {scale}");
            }
            DType::Bf16 | DType::F32 => (),
            ref dtype => anyhow::bail!("unsupported Ling retained native tensor {} dtype {dtype:?}", header.name),
        }
    }
    Ok(())
}

fn spec(cfg: &Ling3Config, mtp: bool, vision: bool, checkpoint: &Checkpoint) -> ModelSpec {
    let layers = (0..cfg.layers).map(|layer| LayerSpec {
        attention: match cfg.attention[layer] {
            Ling3Attention::Kda => AttentionKind::Kda,
            Ling3Attention::Mla => AttentionKind::Mla { rope: true, output_gate: true },
        },
        ffn: if cfg.is_moe(layer) { FfnKind::Moe } else { FfnKind::Dense { intermediate: cfg.dense_intermediate } },
        rope: (cfg.attention[layer] == Ling3Attention::Mla)
            .then_some(RopeSpec { dims: cfg.qk_rope_dim, theta: cfg.rope_theta }),
    }).collect();
    let clamped = cfg.clamped_layers();
    ModelSpec {
        family: "ling3",
        architecture: checkpoint.architectures().first().cloned().unwrap_or_default(),
        hidden: cfg.hidden,
        vocab: cfg.vocab,
        layers,
        moe: Some(MoeSpec {
            experts: cfg.experts,
            top_k: cfg.topk,
            intermediate: cfg.moe_intermediate,
            shared_experts: 1,
            shared_intermediate: cfg.shared_intermediate,
            scoring: "sigmoid (FP32 router), expert_bias for selection only, group-limited top-k, normalized".into(),
            routed_scaling: Some(cfg.routed_scaling),
            groups: Some((cfg.n_group, cfg.topk_group)),
        }),
        speculator: mtp.then_some(SpeculatorSpec::NativeMtp { layers: 1 }),
        tables: Vec::new(),
        vision,
        notes: vec![
            format!("{} layers: {} KDA ({} heads x {}, projected lower-bound decay {}, separate q/k/v short convs of {}) \
                + {} gated MLA at {:?} (q_lora {}, latent {} + RoPE {}, M-RoPE {:?}, head-wise sigmoid gate)",
                cfg.layers, cfg.kda_layers().len(), cfg.heads, cfg.kda_head_dim, cfg.kda_lower_bound, cfg.conv_kernel,
                cfg.mla_layers().len(), cfg.mla_layers(), cfg.q_lora_rank, cfg.kv_lora_rank, cfg.qk_rope_dim,
                cfg.mrope_section),
            format!("layers 0..{} dense SwiGLU ({}); {}..{} {} experts top-{} in {} groups (top-{} groups), I={}, \
                one shared expert I={}", cfg.first_dense, cfg.dense_intermediate, cfg.first_dense, cfg.layers,
                cfg.experts, cfg.topk, cfg.n_group, cfg.topk_group, cfg.moe_intermediate, cfg.shared_intermediate),
            format!("per-layer SwiGLU limits on layers {}..={} (routed and shared), unclamped elsewhere",
                clamped.first().copied().unwrap_or(0), clamped.last().copied().unwrap_or(0)),
            format!("routed expert width {} = ten 128-row blocks: Spark TP 2/5/10 slice evenly, TP 3/4/6/7/8 rotate whole \
                blocks by layer (balanced to one block over the {} routed layers); RTX onboarding holds whole layers \
                (1 RTX) or TP2 halves", cfg.moe_intermediate, cfg.routed_layers().len()),
        ],
    }
}

/// Prefill units the Ling executor keeps in flight (the shared depth; four is refused).
pub const MAX_PREFILL_WAVES: u64 = 3;

/// The executor's prefill capacities with `spark_ranks` expert ranks: EXL3 Spark class banks ship
/// a wide m2752 program (its time follows live rows, #755), while official FP8 Spark class banks
/// ship fixed m64 (`LingFixed64::FP8_CAPACITY`); without Sparks the family's shared limits apply.
pub fn prefill_limits_for(spark_ranks: usize, fp8: bool) -> PrefillLimits {
    let shared = PrefillLimits { max_waves: MAX_PREFILL_WAVES, ..Family::prefill_limits(&LING3) };
    if spark_ranks == 0 { return shared; }
    if fp8 {
        const FP8_CAP: u32 = cuteafd_core::expert_geometry::LingFixed64::FP8_CAPACITY as u32;
        return PrefillLimits { max_unit_rows: FP8_CAP.into(), capacities: &[FP8_CAP], ..shared };
    }
    PrefillLimits { max_unit_rows: SPARK_PREFILL_CAPACITY.into(), capacities: &[SPARK_PREFILL_CAPACITY], ..shared }
}

/// The executor's prefill capacities for EXL3 Spark class banks (m2752 wide unit, #755), or shared
/// limits when `spark_ranks == 0`.
pub fn prefill_limits(spark_ranks: usize) -> PrefillLimits {
    prefill_limits_for(spark_ranks, false)
}

/// The Spark workers' typed executions for EXL3 K4 class banks: decode runs the fixed m80 export,
/// prefill units the m80 or wide m2752 export that covers them.
pub fn spark_executions(decode_rows: u32, unit_rows: u64, waves: u64)
    -> Result<cuteafd_core::spark_executions::SparkExecutions> {
    let decode = cuteafd_core::expert_geometry::LingFixed64::EXL3_CAPACITY as u32;
    ensure!(decode_rows <= decode, "Ling Spark banks decode at most {decode} rows, not {decode_rows}");
    cuteafd_loader_plan::plan::spark_executions::admit_family("ling3", &[decode, SPARK_PREFILL_CAPACITY], Some(decode_rows),
        unit_rows, waves)
}

/// The Spark workers' typed executions for official FP8 class banks: decode and every prefill unit
/// run the fixed m64 export (`LingFixed64::FP8_CAPACITY = 64`).
pub fn spark_executions_fp8(decode_rows: u32, unit_rows: u64, waves: u64)
    -> Result<cuteafd_core::spark_executions::SparkExecutions> {
    let export = cuteafd_core::expert_geometry::LingFixed64::FP8_CAPACITY as u32;
    ensure!(decode_rows <= export, "Ling FP8 Spark banks decode at most {export} rows, not {decode_rows}");
    cuteafd_loader_plan::plan::spark_executions::admit_family("ling3", &[export], Some(decode_rows),
        unit_rows, waves)
}

impl Family for Ling3 {
    fn launch_description(&self, config: &serde_json::Value) -> anyhow::Result<cuteafd_loader_plan::plan::spec::LaunchDescription> {
        let model_type = config.get("model_type").and_then(serde_json::Value::as_str).unwrap_or("?");
        if model_type != "bailing_moe_v3_vl" { anyhow::bail!("not ling3"); }
        let cfg = crate::families::ling3::Ling3Config::from_hf(config)?;
        Ok(cuteafd_loader_plan::plan::spec::LaunchDescription {
            family: "ling3", model_type: model_type.to_owned(), first_expert_layer: cfg.first_dense, last_expert_layer: Some(cfg.layers - 1),
        })
    }

    fn id(&self) -> &'static str { "ling3" }
    fn runtime(&self) -> RuntimeStatus { RuntimeStatus::Planned }
    /// Unmeasured until the L8 engine measures its prefill waves (#506); [`prefill_limits`] narrows
    /// them for a Spark layout.
    fn prefill_limits(&self) -> PrefillLimits { Default::default() }
    fn decode_lanes(&self) -> cuteafd_loader_plan::plan::decode_lanes::LaneSupport {
        cuteafd_loader_plan::plan::decode_lanes::LaneSupport::One {
            reason: "the ling3 engine (#506) starts with one decode lane; a second lane needs its own KDA \
                state lanes, workspaces and a two-lane A/B (#744)" }
    }
    fn decode_rows(&self) -> cuteafd_loader_plan::plan::decode_rows::DecodeRowSupport {
        // Chained NextN drafts; L10a (#508) fixes the qualified depth.
        cuteafd_loader_plan::plan::decode_rows::DecodeRowSupport::fixed(crate::families::ling3::cache::WIDE_DECODE_ROWS as u32, 3,
            "ling3 decode programs cover up to 128 rows (missing ling3_*_m256 export, #503)")
    }
    fn spark_decode(&self) -> Option<cuteafd_loader_plan::plan::spark_executions::SparkDecode> {
        Some(cuteafd_loader_plan::plan::spark_executions::SparkDecode { rows: cuteafd_loader_plan::plan::decode_rows::DEFAULT_DECODE_ROWS })
    }
    fn attention_precision(&self) -> cuteafd_loader_plan::plan::attention_precision::PrecisionSupport {
        cuteafd_loader_plan::plan::attention_precision::MLA_BF16_ONLY
    }
    fn detect(&self, checkpoint: &Checkpoint) -> bool { Ling3Config::detect(&checkpoint.config) }
    fn open(&self, checkpoint: &Checkpoint) -> Result<Box<dyn FamilyModel>, ConfigError> {
        Ok(Box::new(Model::open(checkpoint).map_err(ConfigError::from_anyhow)?))
    }
    fn classify(&self, spec: &ModelSpec, name: &str) -> Option<TensorRole> {
        if name.starts_with("model.visual.") || name.starts_with("linear_proj.") {
            return Some(TensorRole::new(Component::Vision));
        }
        if name.starts_with("lm_head.") {
            return Some(TensorRole::new(Component::LmHead));
        }
        match name {
            weights::EMBEDDING => return Some(TensorRole::new(Component::Embedding)),
            weights::FINAL_NORM => return Some(TensorRole::new(Component::Norm)),
            _ => {}
        }
        let (layer, rest) = name.strip_prefix(weights::LAYERS)?.split_once('.')?;
        let layer: usize = layer.parse().ok()?;
        let expert = rest.strip_prefix("mlp.experts.").and_then(|r| r.split_once('.'))
            .filter(|(_, member)| !member.is_empty()).and_then(|(e, _)| e.parse::<usize>().ok());
        if layer == spec.layers.len() {
            return Some(match expert {
                Some(expert) => TensorRole::expert(Component::SpeculatorExpert, layer, expert),
                None => TensorRole::layer(Component::Speculator, layer),
            });
        }
        let ffn = &spec.layers.get(layer)?.ffn;
        if let Some(expert) = expert {
            return (*ffn == FfnKind::Moe).then(|| TensorRole::expert(Component::RoutedExpert, layer, expert));
        }
        let component = match rest.split('.').next()? {
            "input_layernorm" | "post_attention_layernorm" => Component::Norm,
            "attention" => Component::Attention,
            "mlp" => {
                let tail = rest.strip_prefix("mlp.")?;
                match ffn {
                    FfnKind::Moe if tail.starts_with("gate.") => Component::Router,
                    FfnKind::Moe if tail.starts_with("shared_experts.") => Component::SharedExpert,
                    FfnKind::Dense { .. } if ["gate_proj.", "up_proj.", "down_proj."].iter().any(|p| tail.starts_with(p)) =>
                        Component::DenseFfn,
                    _ => return None,
                }
            }
            _ => return None,
        };
        Some(TensorRole::layer(component, layer))
    }
    fn component_hint(&self, component: Component) -> Option<Hint> {
        let (what, how) = match component {
            Component::Attention => ("KDA (projected lower-bound decay, Ling beta, full-rank output gate) and gated MLA \
                (64 heads at hidden 4096, interleaved M-RoPE, head-wise sigmoid gate) kernels",
                "L7a (#503): KDA 64x128 via the projected-decay seam and gated MLA with every MLA_KV_CACHE record."),
            Component::Router => ("group-limited top-k routing (8 groups, top-4 groups, top-8 of 512 experts) in the engine",
                "L7b (#504): cuteafd_router_select group-limited top-k is shared; ling3 wires it in L8 (#506)."),
            Component::RoutedExpert => ("per-layer SwiGLU-limit routed expert kernels (FP8 and EXL3 K4, Spark and RTX)",
                "L7c (#505): silu(gate) clamp-max L times up clamp +-L on layers 64-71, unclamped elsewhere."),
            Component::SharedExpert | Component::DenseFfn => ("per-layer SwiGLU-limit dense and shared FFN kernels",
                "L7c (#505) with the L8 engine (#506)."),
            Component::Speculator | Component::SpeculatorExpert => ("native NextN MTP executor",
                "L10a (#508): independent NextN owners with exact commit/rewind/restore; off until L10b (#516)."),
            Component::Vision => ("Ling vision tower (norm-only merger) and linear_proj projector",
                "L12 (#510) on the shared Qwen3-VL tower."),
            Component::Embedding | Component::LmHead | Component::Norm => return None,
            _ => ("execution", "L8 (#506)."),
        };
        Some(Hint { what: format!("Ling-3.2-flash {what} not implemented in this build"), how: how.into() })
    }
    fn optional(&self, component: Component) -> bool {
        matches!(component, Component::Speculator | Component::SpeculatorExpert | Component::Vision)
    }
    fn native_mtp(&self) -> Option<NativeMtpPolicy> {
        Some(NativeMtpPolicy {
            label: "Ling",
            default_depth: 3,
            min_depth: 1,
            max_depth: 3,
            require_weights_on_explicit_mtp: false,
            record_resolved_setting: false,
            enabled_reason: "three native Ling NextN MTP drafts when checkpoint provides MTP weights; zero when disabled",
            disabled_reason: "zero when Ling native MTP is disabled or absent",
        })
    }
    fn has_native_mtp_weights(&self, snapshot: &std::path::Path) -> anyhow::Result<bool> {
        let config_path = snapshot.join("config.json");
        if !config_path.is_file() {
            return Ok(false);
        }
        let config = cuteafd_loader_io::read_json_file::<serde_json::Value>(&config_path)?;
        let Some(layers) = config
            .get("text_config")
            .unwrap_or(&config)
            .get("num_hidden_layers")
            .and_then(serde_json::Value::as_u64)
        else {
            return Ok(false);
        };
        if layers == 0 {
            return Ok(false);
        }
        snapshot_contains_tensor(snapshot, &format!("model.layers.{layers}.eh_proj.weight"))
    }


    fn matches_expert_catalog_config(&self, config: &serde_json::Value) -> bool {
        crate::families::ling3::Ling3Config::detect(config)
    }
    fn read_expert_catalog(
        &self,
        snapshot: &std::path::Path,
        _config: &serde_json::Value,
        checkpoint: Option<&Checkpoint>,
    ) -> Option<anyhow::Result<cuteafd_loader_placement::OfficialV41Catalog>> {
        use anyhow::{ensure, Context};
        Some((|| {
            let owned;
            let cp = match checkpoint {
                Some(cp) => cp,
                None => {
                    let (loaded, validation) = Checkpoint::open_with_header_validation(snapshot)?;
                    validation.map_err(anyhow::Error::msg)?;
                    owned = loaded;
                    &owned
                }
            };
            let (shape, format, mtp) = routed_catalog_contract(cp)?;
            match format {
                RoutedCatalogFormat::Fp8 => {
                    let catalog = cuteafd_loader_placement::families::deepseek_v41::v41_catalog::fp8_catalog_with_checkpoint(snapshot, shape, Some(cp))?;
                    let experts = catalog.fp8().context("missing Ling FP8 catalog")?;
                    for layer in shape.first_layer..shape.layers + usize::from(mtp) {
                        let view = experts.for_layer(layer)?;
                        ensure!(view.format() == cuteafd_loader_placement::formats::fp8_experts::ExpertFormat::Fp8Block128
                            && view.activation(layer).is_some(), "missing native Ling FP8 layer contract at {layer}");
                    }
                    Ok(catalog)
                }
                RoutedCatalogFormat::Exl3K4 => {
                    let check = |_snap: &std::path::Path, cfg: &serde_json::Value,
                                 derived: &cuteafd_loader_io::formats::exl3_storage::Exl3StorageMap,
                                 headers: &[&cuteafd_loader_io::SafetensorsTensorMetadata]| {
                        check_exl3_retained_native_headers(cfg, derived, headers)
                    };
                    let mut catalog = cuteafd_loader_placement::families::deepseek_v41::v41_catalog::exl3_catalog_or_read_checked(
                        snapshot, shape, &[4, 5], Some(cp), Some(&check),
                    )?;
                    let manifest = catalog.exl3_mut().context("missing Ling EXL3 manifest")?;
                    ensure!(manifest.codebook() == cuteafd_loader_io::Exl3Codebook::Mul1
                        && manifest.decoder_tiers() == [4, 5]
                        && manifest.projections.values().all(|p| p.bits == 4),
                        "Ling EXL3 routed experts require uniform K4 MUL1 with an empty K5 tier");
                    ensure!(manifest.ling3().is_none(), "Ling EXL3 manifest already bound to a config");
                    manifest.set_ling3(crate::families::ling3::Ling3Config::from_hf(&cp.config)?.routed_meta());
                    Ok(catalog)
                }
            }
        })())
    }
}

impl FamilyModel for Model {
    fn spec(&self) -> &ModelSpec { &self.spec }
    fn contract_admission(&self) -> bool { true }
    fn admits_expert_packages(&self) -> bool { true }
    fn activation(&self, layer: usize, shared: bool) -> Option<FfnActivation> {
        self.cfg.activation(layer, shared, self.mtp)
    }
    fn accepts(&self, role: &TensorRole, stem: &str, operand: &mut QuantOperand) -> Result<(), String> {
        if role.component == Component::Vision {
            // The tower's own contract (shapes, the norm-only merger) is L12's (#510).
            return cuteafd_loader_plan::plan::families::require(operand.is_plain(&[format::Encoding::Bf16, format::Encoding::F32])
                && operand.input_scale.is_none(), || format!("{stem}: expected plain BF16/F32 vision weight, found {}",
                    cuteafd_loader_plan::plan::families::describe(operand)));
        }
        let (shape, storage) = self.expected(stem)
            .ok_or_else(|| format!("{stem}: outside the Ling-3.2-flash tensor contract ({})", cuteafd_loader_plan::plan::families::describe(operand)))?;
        let shape_ok = operand.logical == *shape;
        let ok = match storage {
            Storage::Plain => operand.is_plain(&[format::Encoding::Bf16, format::Encoding::F32]),
            Storage::Linear => operand.is_plain(&[format::Encoding::Bf16]) || cuteafd_loader_plan::plan::families::fp8_f32_block128(operand)
                || fp8_one_partial_block(operand),
            Storage::Routed => cuteafd_loader_plan::plan::families::fp8_f32_block128(operand)
                || operand.exl3_routed() == Some((4, Exl3Codebook::Mul1)),
        } && operand.input_scale.is_none();
        cuteafd_loader_plan::plan::families::require(shape_ok && ok, || format!("{stem}: expected {storage:?} {shape:?}, found {}",
            cuteafd_loader_plan::plan::families::describe(operand)))
    }
    fn experts(&self, operand: &QuantOperand) -> Option<ExpertContract> {
        let package = if cuteafd_loader_plan::plan::families::fp8_f32_block128(operand) { PACKAGE_FP8 }
            else if operand.exl3_routed() == Some((4, Exl3Codebook::Mul1)) { PACKAGE_EXL3 }
            else { return None };
        Some(ExpertContract {
            package: package.into(),
            block: weights::BLOCK,
            // LayerShard slices whole 128-row blocks of the 1280 width on every transport world.
            spark_worlds: cuteafd_loader_placement::plan::experts_core::TRANSPORT_WORLDS.into_iter()
                .filter(|&world| world <= self.cfg.moe_intermediate / weights::BLOCK).collect(),
            local: Ok("ling3 RTX onboarding: whole layers on one RTX, TP2 halves on two (kernels #505)".into()),
        })
    }
    fn cache_geometry(&self, options: cuteafd_loader_placement::serving_capacity::CacheOptions)
        -> Result<Option<cuteafd_loader_placement::serving_capacity::FamilyCacheGeometry>, cuteafd_loader_placement::serving_capacity::CacheGeometryError> {
        use cuteafd_loader_placement::{serving_capacity::CacheGeometryError, serving_capacity::FamilyCacheGeometry, serving_capacity::KvPlacement};
        use crate::families::ling3::cache;
        let ranks = options.coordinator_ranks;
        if !matches!(ranks, 1 | 2) {
            return Err(CacheGeometryError::Unsupported { family: "ling3", what: "one RTX or a two-RTX KDA head split" });
        }
        let state = cache::KdaState::from_storage(options.kda_state)
            .map_err(|what| CacheGeometryError::Unsupported { family: "ling3", what })?;
        let rows = options.decode_rows.max(1);
        let geometry = (0..ranks).map(|rank| cache::rank_geometry(&self.cfg, rank, ranks, options.mla_kv, state, rows))
            .collect::<Result<Vec<_>>>()
            .map_err(|_| CacheGeometryError::Unsupported { family: "ling3", what: "MLA record at these decode rows" })?;
        Ok(Some(FamilyCacheGeometry { logical_unit_rows: cache::PAGE_ROWS,
            placement: if ranks == 1 { KvPlacement::SingleDevice } else { KvPlacement::PartitionedLayers },
            ranks: geometry }))
    }
    fn placement(&self, input: &cuteafd_loader_plan::plan::PlanInput, report: &mut cuteafd_loader_plan::plan::PlanReport,
        options: &mut cuteafd_loader_plan::plan::layout::LayoutOptions, requested: cuteafd_loader_plan::plan::ExpertPlacement)
        -> Option<Result<cuteafd_core::memory_layout::MemoryLayout>> {
        Some(Ok(placement::layout(self, input, report, options, requested)))
    }
}
