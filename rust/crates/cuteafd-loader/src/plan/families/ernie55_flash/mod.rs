//! ERNIE 5.5 Flash (`Ernie5_5_MoeForCausalLM`, `ernie5_5_moe`): 43 mHC layers,
//! 37 HCA (C128 compressed MQA + SWA-128) and 6 MLA-DSA (64-head MLA with an
//! exact 64-head indexer), latent MoE (42 routed layers x 512 EXL3 K4 MUL1
//! experts over a 2048 latent, top-10, SiTU 4/25, one shared expert), an F32
//! multimax head and a bundled 3-stage dSpark drafter (`model.mtp.*`).
//!
//! Validates strictly from the selected view's own `config.json`, safetensors
//! headers and `cuteafd-mc.json`: `original`, `k8-compact` and `k6-compact`
//! as stored, `fp8-compact` derived at load from `original`'s core tensors.
//! The runtime is planned (E2-E4); this descriptor plans memory only.
use std::collections::BTreeMap;

use anyhow::{ensure, Result};

use crate::families::ernie55_flash::weights::{self, Entry, Storage};
use crate::families::ernie55_flash::{fit::ExpertInventory, Ernie55FlashConfig, LayerAttention};
use crate::formats::trellis_core::CoreProjection;
use crate::plan::{
    checkpoint::Checkpoint,
    family::*,
    format::{Encoding, QuantOperand},
    names::indexed,
    spec::*,
};

mod placement;
#[cfg(test)]
pub(crate) mod tests;

pub struct Ernie55Flash;
pub static ERNIE55_FLASH: Ernie55Flash = Ernie55Flash;

/// Verify rows per lane the decode programs cover by default (64 slots).
pub const DECODE_ROWS: u32 = 64;
/// Maximum explicit `DECODE_ROWS` supported by ERNIE 5.5 Flash wide-decode exports (`*_m128`).
pub const WIDE_DECODE_ROWS: u32 = 128;

pub struct Model {
    pub cfg: Ernie55FlashConfig,
    spec: ModelSpec,
    contract: BTreeMap<String, Entry>,
    pub core: BTreeMap<String, CoreProjection>,
    pub experts: ExpertInventory,
    /// Routed expert width in bits (EXL3 MUL1).
    pub expert_bits: usize,
}

impl Model {
    pub fn open(checkpoint: &Checkpoint) -> Result<Self> {
        let cfg = Ernie55FlashConfig::from_hf(&checkpoint.config)?;
        let full = weights::contract(&cfg);
        let contract = weights::by_stem(&full);

        // EXL3 compact core: every eligible matrix, with o-groups as separate stems.
        let mut expected: BTreeMap<String, Vec<usize>> = full.iter()
            .filter(|(name, entry)| entry.shape.len() == 2 && entry.storage == Storage::Bf16
                && (name.ends_with(".weight") || name.ends_with(".linear_o_group_proj")))
            .map(|(name, entry)| (format!("{}.weight", name.strip_suffix(".weight").unwrap_or(name)), entry.shape.clone()))
            .collect();
        for attention in full.keys().filter_map(|name| name.strip_suffix(".linear_o_group_proj")) {
            for (stem, shape) in weights::o_group_stems(&cfg, attention) {
                expected.insert(format!("{stem}.weight"), shape.to_vec());
            }
        }
        let core = crate::formats::trellis_core::read_projections(checkpoint, &expected,
            |name| !name.contains(".experts."), weights::core_contract)?;
        if checkpoint.core_view().compact() {
            ensure!(!core.is_empty(), "CORE_VIEW={} selected no EXL3 core projections", checkpoint.core_view());
        } else {
            ensure!(core.is_empty(), "CORE_VIEW={} must keep a native core, found EXL3 {}",
                checkpoint.core_view(), core.keys().next().map_or("", String::as_str));
        }
        checkpoint.validate_fp8_roles("ERNIE 5.5 Flash", weights::fp8_role)?;

        // Structural presence: every contract tensor (or its EXL3 replacement).
        for (name, _) in &full {
            let stem = crate::plan::format::split_stem(name).0;
            let grouped = stem.strip_suffix(".linear_o_group_proj")
                .map(|attention| weights::o_group_stems(&cfg, attention).iter().all(|(s, _)| core.contains_key(s)))
                .unwrap_or(false);
            if core.contains_key(stem) || grouped { continue; }
            ensure!(checkpoint.contains_tensor(name) || checkpoint.has_header(name),
                "ERNIE 5.5 Flash checkpoint lacks {name}");
        }

        let experts = ExpertInventory::read(checkpoint)?;
        let expert_bits = expert_bits(checkpoint, cfg.routed_layers()[0])?;
        let spec = build_spec(&cfg, checkpoint, expert_bits);
        Ok(Self { cfg, spec, contract, core, experts, expert_bits })
    }
}

/// EXL3 width of the routed experts from the first routed layer's header.
fn expert_bits(checkpoint: &Checkpoint, layer: usize) -> Result<usize> {
    let name = format!("model.layers.{layer}.block_sparse_moe.experts.0.w1.trellis");
    let header = checkpoint.header(&name)
        .ok_or_else(|| anyhow::anyhow!("ERNIE 5.5 Flash checkpoint lacks routed expert header {name}"))?;
    let bits = header.shape.get(2).map(|rows| rows / 16).filter(|bits| (1..=8).contains(bits))
        .ok_or_else(|| anyhow::anyhow!("{name}: EXL3 trellis shape {:?} encodes no width", header.shape))?;
    ensure!(checkpoint.contains_tensor(&format!("model.layers.{layer}.block_sparse_moe.experts.0.w1.mul1"))
        || checkpoint.has_header(&format!("model.layers.{layer}.block_sparse_moe.experts.0.w1.mul1")),
        "ERNIE 5.5 Flash routed experts ship EXL3 MUL1 only");
    Ok(bits)
}

fn build_spec(cfg: &Ernie55FlashConfig, checkpoint: &Checkpoint, expert_bits: usize) -> ModelSpec {
    let layers = (0..cfg.layers).map(|layer| {
        let mla = cfg.attention[layer] == LayerAttention::MlaDsa;
        LayerSpec {
            attention: if mla { AttentionKind::MlaDsa { indexer: true } }
                else { AttentionKind::CompressedMla { ratio: crate::families::ernie55_flash::config::HCA_RATIO as usize, indexer: false } },
            ffn: if layer < cfg.first_dense { FfnKind::Dense { intermediate: cfg.dense_intermediate } } else { FfnKind::Moe },
            rope: Some(RopeSpec { dims: if mla { cfg.mla_qk_rope_dim } else { cfg.qk_rope_dim },
                theta: checkpoint.config["rope_theta"].as_f64().unwrap_or(0.0) }),
        }
    }).collect();
    let notes = vec![
        format!("attention: {} HCA layers (C128 compressed MQA, {}x{} heads, SWA-{}, VHA post-mix) + {} MLA-DSA layers {:?} \
            ({} heads, latent {} + RoPE {}, exact {}-head indexer top-{}); FlashIndexer is opt-in (off by default)",
            cfg.hca_layers().len(), cfg.heads, cfg.head_dim, cfg.sliding_window, cfg.mla_layers().len(), cfg.mla_layers(),
            cfg.mla_heads, cfg.mla_kv_lora_rank, cfg.mla_qk_rope_dim, cfg.index_heads, cfg.index_topk),
        format!("residuals: {}-stream mHC; F32 lm_head + multimax over {} tokens", cfg.hc_mult, cfg.vocab),
        format!("latent MoE: {} routed layers (layer 0 dense SiTU {}), {}->{} latent, {} experts top-{} (sigmoid, learnable per-expert scale), \
            1 shared expert; routed storage EXL3 K{expert_bits} MUL1", cfg.routed_layers().len(), cfg.dense_intermediate,
            cfg.hidden, cfg.latent, cfg.experts, cfg.topk),
        format!("bundled dSpark: {} stages tapping layers {:?}, block {}, Markov rank {}", cfg.dspark_stages(),
            cfg.dspark_taps, cfg.dspark_block, cfg.dspark_markov_rank),
    ];
    ModelSpec {
        family: "ernie55_flash",
        architecture: checkpoint.architectures().first().cloned().unwrap_or_default(),
        hidden: cfg.hidden,
        vocab: cfg.vocab,
        layers,
        moe: Some(MoeSpec {
            experts: cfg.experts, top_k: cfg.topk, intermediate: cfg.moe_intermediate,
            shared_experts: cfg.shared_experts, shared_intermediate: cfg.moe_intermediate * cfg.shared_experts,
            scoring: "sigmoid + bias (selection only)".into(), routed_scaling: Some(cfg.routed_scaling_factor),
            groups: None,
        }),
        speculator: (cfg.dspark_stages() > 0).then(|| SpeculatorSpec::Dspark {
            stages: cfg.dspark_stages(), experts: cfg.experts, top_k: cfg.topk, target_layers: cfg.dspark_taps.clone() }),
        tables: Vec::new(),
        vision: false,
        notes,
    }
}

impl Family for Ernie55Flash {
    fn id(&self) -> &'static str { "ernie55_flash" }
    fn runtime(&self) -> RuntimeStatus { RuntimeStatus::Serving }
    fn attention_precision(&self) -> crate::plan::attention_precision::PrecisionSupport {
        crate::plan::attention_precision::MLA_BF16_ONLY
    }
    fn decode_lanes(&self) -> crate::plan::decode_lanes::LaneSupport {
        crate::plan::decode_lanes::LaneSupport::One {
            reason: "ERNIE 5.5 Flash starts on one decode lane like its Hy4-flash template; a second lane waits for a measured A/B",
        }
    }
    fn decode_rows(&self) -> crate::plan::decode_rows::DecodeRowSupport {
        crate::plan::decode_rows::DecodeRowSupport::fixed(WIDE_DECODE_ROWS, 7,
            "ERNIE 5.5 Flash decode programs cover up to 128 verify rows (ernie55f*_m128; missing ernie55f*_m256)")
    }
    fn spark_decode(&self) -> Option<crate::plan::spark_executions::SparkDecode> {
        Some(crate::plan::spark_executions::SparkDecode { rows: DECODE_ROWS })
    }
    fn eager_native_core_headers(&self) -> bool { true }
    /// The bundled dSpark drafter's dense core (every `model.mtp.*` core tensor,
    /// `feature_projection` included) stays at checkpoint precision in
    /// fp8-compact, as Hy4-flash keeps DFly2: no FP8 drafter executor is qualified.
    fn fp8_native_tensor(&self, _config: &serde_json::Value, name: &str) -> bool {
        name.starts_with(weights::MTP_PREFIX)
    }
    fn eager_expert_header(&self, name: &str) -> bool {
        let Some((_, tail)) = indexed(name, "model.layers.") else { return false };
        matches!(tail.strip_prefix("block_sparse_moe.experts.0."), Some("w1.trellis" | "w1.mul1"))
    }
    fn detect(&self, checkpoint: &Checkpoint) -> bool {
        Ernie55FlashConfig::detect(&checkpoint.config)
    }
    fn open(&self, checkpoint: &Checkpoint) -> Result<Box<dyn FamilyModel>, ConfigError> {
        Ok(Box::new(Model::open(checkpoint).map_err(ConfigError::from_anyhow)?))
    }
    fn classify(&self, spec: &ModelSpec, name: &str) -> Option<TensorRole> {
        if name.starts_with("lm_head.") || name.starts_with("model.lm_head.") {
            return Some(TensorRole::new(Component::LmHead));
        }
        if let Some(rest) = name.strip_prefix(weights::MTP_PREFIX) {
            return Some(match indexed(rest, "").and_then(|(stage, rest)| indexed(rest, "block_sparse_moe.experts.")
                .map(|(expert, _)| (stage, expert))) {
                Some((stage, expert)) => TensorRole::expert(Component::SpeculatorExpert, stage, expert),
                None => TensorRole::new(Component::Speculator),
            });
        }
        let rest = name.strip_prefix("model.")?;
        if rest.starts_with("embed_tokens.") { return Some(TensorRole::new(Component::Embedding)); }
        if rest.starts_with("norm.") { return Some(TensorRole::new(Component::Norm)); }
        if rest.starts_with("mhc_contract.") { return Some(TensorRole::new(Component::HyperConnection)); }
        let (layer, rest) = indexed(rest, "layers.")?;
        if layer >= spec.layers.len() { return None; }
        if let Some((expert, _)) = indexed(rest, "block_sparse_moe.experts.") {
            return Some(TensorRole::expert(Component::RoutedExpert, layer, expert));
        }
        let component = if rest.starts_with("self_attn.core_attention.indexer.") { Component::Indexer }
            else if rest.starts_with("self_attn.core_attention.compressor.") { Component::Compressor }
            else if rest.starts_with("self_attn.") { Component::Attention }
            else if rest.starts_with("self_attention_hyper_connection.") || rest.starts_with("mlp_hyper_connection.") {
                Component::HyperConnection
            }
            else if rest.starts_with("input_layernorm.") || rest.starts_with("post_attention_layernorm.") { Component::Norm }
            else if rest.starts_with("block_sparse_moe.gate.") || rest.starts_with("block_sparse_moe.e_score_correction_bias") {
                Component::Router
            }
            else if rest.starts_with("block_sparse_moe.shared_experts.") { Component::SharedExpert }
            else if rest.starts_with("block_sparse_moe.") { Component::LatentProjection }
            else if rest.starts_with("mlp.") { Component::DenseFfn }
            else { return None };
        Some(TensorRole::layer(component, layer))
    }
    fn component_hint(&self, _component: Component) -> Option<Hint> { None }
    fn optional(&self, component: Component) -> bool {
        matches!(component, Component::Speculator | Component::SpeculatorExpert)
    }
}

impl FamilyModel for Model {
    fn spec(&self) -> &ModelSpec { &self.spec }
    fn cache_geometry(
        &self,
        options: crate::serving_capacity::CacheOptions,
    ) -> Result<Option<crate::serving_capacity::FamilyCacheGeometry>, crate::serving_capacity::CacheGeometryError> {
        use crate::families::ernie55_flash::{fit, kv::{KvAdmission, KvFormats, UNIT_TOKENS}};
        use crate::placement::AttentionPlacement;
        use crate::serving_capacity::{
            CacheGeometryError, FamilyCacheGeometry, KvPlacement, RankCacheGeometry,
        };
        let gpus = options.coordinator_ranks;
        if !matches!(gpus, 1 | 2) {
            return Err(CacheGeometryError::Unsupported {
                family: "ernie55_flash",
                what: "requires one or two coordinator GPUs",
            });
        }
        if options.native_mtp_layers != 0 && options.native_mtp_layers != self.cfg.dspark_stages() {
            return Err(CacheGeometryError::Unsupported {
                family: "ernie55_flash",
                what: "requires zero or all bundled dSpark stages",
            });
        }
        let attention = fit::resolve_attention(options.attention_placement, gpus).map_err(|_| {
            CacheGeometryError::Unsupported {
                family: "ernie55_flash",
                what: "unsupported attention placement",
            }
        })?;
        let context = attention == AttentionPlacement::Context;
        let formats = KvFormats { mla: options.ernie_mla_kv, ..KvFormats::DEFAULT };
        let drafter = options.native_mtp_layers > 0;
        let logical_unit_rows = if context { 2 * UNIT_TOKENS } else { UNIT_TOKENS };
        let placement = if gpus == 1 {
            KvPlacement::SingleDevice
        } else if context {
            KvPlacement::PartitionedContext
        } else {
            KvPlacement::PartitionedLayers
        };
        let ranks = (0..gpus)
            .map(|gpu| {
                let kv = KvAdmission::for_rank(&self.cfg, gpu, gpus, drafter, formats, context);
                let mark_bytes = kv.swa_ring_bytes() + kv.pending_bytes();
                RankCacheGeometry {
                    persistent_unit_bytes: kv.pool_bytes(logical_unit_rows),
                    active_state_per_sequence_bytes: kv.slot_bytes(),
                    retained_mark_bytes: mark_bytes,
                    ..Default::default()
                }
            })
            .collect();
        Ok(Some(FamilyCacheGeometry { logical_unit_rows, placement, ranks }))
    }
    fn activation(&self, layer: usize, _shared: bool) -> Option<cuteafd_core::FfnActivation> {
        (layer < self.cfg.layers).then_some(cuteafd_core::FfnActivation::Situ { beta: 4.0, linear_beta: Some(25.0) })
    }
    fn accepts(&self, role: &TensorRole, stem: &str, operand: &mut QuantOperand) -> Result<(), String> {
        if let Some(projection) = self.core.get(stem) {
            return super::require(
                matches!(operand.encoding, Encoding::Exl3 { bits } if bits == projection.bits)
                    && operand.logical == [projection.stored_outputs, projection.shape[1]],
                || format!("{stem}: expected selected header-native EXL3 K{} [{}, {}], found {}",
                    projection.bits, projection.stored_outputs, projection.shape[1], super::describe(operand)));
        }
        if matches!(role.component, Component::RoutedExpert | Component::SpeculatorExpert) {
            let leaf = super::leaf(stem);
            let (latent, inter) = (self.cfg.latent, self.cfg.moe_intermediate);
            let expected = match leaf {
                "w1" | "w3" => [inter, latent],
                "w2" => [latent, inter],
                other => return Err(format!("{stem}: unknown ERNIE routed projection {other}")),
            };
            return super::require(
                matches!(operand.encoding, Encoding::Exl3 { bits } if bits == self.expert_bits)
                    && operand.logical == expected && operand.companions.iter().any(|c| c == "mul1"),
                || format!("{stem}: expected EXL3 K{} MUL1 {expected:?}, found {}", self.expert_bits, super::describe(operand)));
        }
        let entry = self.contract.get(stem)
            .ok_or_else(|| format!("{stem}: outside the ERNIE 5.5 Flash tensor contract ({})", super::describe(operand)))?;
        let encoding = match entry.storage { Storage::Bf16 => Encoding::Bf16, Storage::F32 => Encoding::F32 };
        super::require(operand.logical == entry.shape && operand.is_plain(&[encoding]) && operand.input_scale.is_none(),
            || format!("{stem}: expected {:?} {:?}, found {}", entry.storage, entry.shape, super::describe(operand)))
    }
    fn experts(&self, operand: &QuantOperand) -> Option<ExpertContract> {
        matches!(operand.encoding, Encoding::Exl3 { bits: 4 }).then(|| ExpertContract {
            package: "ernie55f:exl3-k45-mul1".into(),
            block: crate::families::ernie55_flash::fit::EXPERT_BLOCK,
            // 2048 / 128 = 16 blocks: every world 1..8 owns whole blocks.
            spark_worlds: (1..=crate::families::ernie55_flash::fit::MAX_SPARKS).collect(),
            local: Ok("ERNIE 5.5 Flash RTX EXL3 K4 MUL1 onboarding (whole 2048, or TP2 1024+1024)".into()),
        })
    }
    fn placement(&self, input: &crate::plan::PlanInput, report: &mut crate::plan::PlanReport,
        options: &mut crate::plan::layout::LayoutOptions, requested: crate::plan::ExpertPlacement)
        -> Option<anyhow::Result<cuteafd_core::memory_layout::MemoryLayout>> {
        Some(Ok(placement::layout(self, input, report, options, requested)))
    }
}
