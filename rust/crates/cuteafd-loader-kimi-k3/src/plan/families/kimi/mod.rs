//! Kimi K3 (`KimiK3ForConditionalGeneration`, text `kimi_linear`): KDA + NoPE
//! MLA hybrid with attention-residual blocks, latent MoE and Situ FFNs. The
//! planner validates only the checkpoint's own config and tensor headers.
//! Runtime admission verifies installed native programs and expert packages.
use std::collections::BTreeMap;

use anyhow::{ensure, Result};
use cuteafd_core::{DType, FfnActivation};

use crate::{families::kimi_k3::config::KimiAttention, families::kimi_k3::config::KimiK3Config};
use cuteafd_loader_placement::{plan::checkpoint::Checkpoint, plan::format, plan::format::QuantOperand, plan::names::indexed};
use cuteafd_loader_plan::{plan::family::*, plan::spec::*};

mod placement;
#[cfg(test)]
mod tests;

pub struct KimiK3;
pub static KIMI_K3: KimiK3 = KimiK3;

/// The same validated header inventory used by planning, for native startup.
/// This does not grant serving admission or convert any core weight format.
pub fn core_inventory(checkpoint: &Checkpoint) -> Result<crate::families::kimi_k3::core::CoreInventory> {
    Ok(Model::open(checkpoint)?.core)
}

const TEXT: &str = "language_model.model.";
const HEAD: &str = "language_model.lm_head.";
const GIB: u64 = 1 << 30;

/// The EXL3 expert package Kimi K3 uses: H3584/E896/K16/I3072, uniform K2 in
/// the K2/K3 tier set, TP6 width 512.
pub const PACKAGE: &str = "kimik3:exl3-k23";

/// The external MC core view is independent of the routed projection codec.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoutedWeights {
    Exl3(cuteafd_loader_io::Exl3Codebook),
    Pmul1xF16K1p5,
}

impl RoutedWeights {
    pub fn from_checkpoint(checkpoint: &Checkpoint) -> Result<Option<Self>> {
        use cuteafd_loader_placement::plan::checkpoint::Exlr8Codec;
        if checkpoint.view.as_ref().and_then(|view| view.hybrid_codec()) == Some(Exlr8Codec::Pmul1xF16K1p5) {
            return Ok(Some(Self::Pmul1xF16K1p5));
        }
        Ok(classify_routed_codebook(checkpoint)?.map(Self::Exl3))
    }
}

/// Validate the native source and Spark reply contract before admitting a runtime role.
pub fn pmul_source(view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView, replies: cuteafd_core::spark_reply::SparkReplyFormats)
    -> Result<&cuteafd_loader_placement::plan::exlr8::pmul1x::Pmul1xCatalog> {
    ensure!(!replies.can_compress(), "Kimi PMUL1x supports compact BF16 Spark replies");
    view.pmul1x_catalog()
}

pub const PMUL_FORMAT: &str = "exlr8-v4/k1p5/pmul1x-f16";

/// Coordinator streams live at the load peak, per GPU: the retained exchange
/// stream (`startup.rs:292`) and lane compute stream (`startup.rs:304`), the
/// shared push copy set (`shared/memory/push_consumer.rs:99`, `COPY_STREAMS`),
/// and the drafter bridge stream (`draft.rs:168` for one owner,
/// `shared/draft/remote.rs:72` for TP2). KDA and MLA copy streams
/// (`state.rs:203`, `mla.rs:133`) are created only after the push set retires,
/// so they do not raise the retained slab count. SM120 driver/runtime 13020
/// LAZY retains 2 MiB per started group of four live streams (#1511).
pub fn startup_peak_live_streams() -> u64 {
    2 + 1 + cuteafd_loader_placement::push_load::COPY_STREAMS as u64
}

#[derive(Clone)]
struct Tensor {
    shape: Vec<usize>,
    dtype: DType,
}

pub(super) struct Model {
    cfg: KimiK3Config,
    spec: ModelSpec,
    tensors: BTreeMap<String, Tensor>,
    vision_shapes: BTreeMap<String, Vec<usize>>,
    has_vision_tensors: bool,
    /// Header byte counts by component.
    bytes: BTreeMap<Component, u64>,
    /// Every expected text tensor has a readable header.
    complete: bool,
    /// Routed formats observed (`exl3-k2`, ...).
    expert_formats: Vec<String>,
    routed: Option<RoutedWeights>,
    /// Coordinator text bytes by TP2 residency (embedding, head and MLA excluded).
    coordinator: Residency,
    /// One canonical latent/router frontend, alternating by routed ordinal.
    frontends: [u64; 2],
    /// MLA operands by layer, held whole on the owner or head-split explicitly.
    mla: Vec<Residency>,
    core: crate::families::kimi_k3::core::CoreInventory,
}

/// Coordinator text weights by how a two-GPU head split holds them.
#[derive(Debug, Default, Clone, Copy)]
pub(super) struct Residency {
    /// Head/column/intermediate-sharded: half on each GPU.
    pub(super) split: u64,
    /// Whole on each GPU: low-rank A projections, routers, latent projections,
    /// norms and residual-mix vectors.
    pub(super) replicated: u64,
}

/// Whether a coordinator tensor (`layers.N.` remainder) is whole on each GPU of a head split.
pub(super) fn replicated(rest: &str) -> bool {
    !rest.starts_with("self_attn.") && !rest.starts_with("block_sparse_moe.shared_experts.") && !rest.starts_with("mlp.")
        || ["self_attn.f_a_proj.", "self_attn.o_norm.", "self_attn.q_a_proj.", "self_attn.q_a_layernorm.",
            "self_attn.kv_a_proj_with_mqa.", "self_attn.kv_a_layernorm.", "self_attn.indexer."].iter().any(|p| rest.starts_with(p))
}

/// Strip the text prefix: `language_model.model.layers.3.x` -> `layers.3.x`.
fn text(name: &str) -> Option<&str> { name.strip_prefix(TEXT) }

impl Model {
    fn open(checkpoint: &Checkpoint) -> Result<Self> {
        let cfg = KimiK3Config::from_hf(&checkpoint.config)?;
        let native_exlr8_v4 = checkpoint.is_native_exlr8_v4();
        let has_vision_tensors = checkpoint
            .tensor_names()
            .any(|name| name.starts_with("vision_tower.") || name.starts_with("mm_projector."));
        let vision_shapes=if checkpoint.config.get("vision_config").is_some() {
            cuteafd_loader_io::media::vision_contracts::kimi::VisionContract::from_config(&checkpoint.config)?.tensor_shapes().into_iter().collect::<BTreeMap<_,_>>()
        }else{BTreeMap::new()};
        cfg.release_geometry()?;
        let (h, v, d) = (cfg.hidden, cfg.vocab_size, cfg.kda_heads * cfg.kda_head_dim);
        let mut tensors = BTreeMap::new();
        let mut add = |name: String, shape: Vec<usize>, dtype| { tensors.insert(name, Tensor { shape, dtype }); };
        add(format!("{TEXT}embed_tokens.weight"), vec![v, h], DType::Bf16);
        add(format!("{HEAD}weight"), vec![v, h], DType::Bf16);
        for name in ["norm", "output_attn_res_norm"] { add(format!("{TEXT}{name}.weight"), vec![h], DType::Bf16); }
        add(format!("{TEXT}output_attn_res_proj.weight"), vec![1, h], DType::Bf16);
        let heads = cfg.heads;
        let q_head = cfg.qk_nope_dim + cfg.qk_rope_dim;
        for layer in 0..cfg.layers {
            let base = format!("{TEXT}layers.{layer}");
            for norm in ["input_layernorm", "post_attention_layernorm", "self_attention_res_norm", "mlp_res_norm"] {
                add(format!("{base}.{norm}.weight"), vec![h], DType::Bf16);
            }
            for proj in ["self_attention_res_proj", "mlp_res_proj"] { add(format!("{base}.{proj}.weight"), vec![1, h], DType::Bf16); }
            let a = format!("{base}.self_attn");
            add(format!("{a}.g_proj.weight"), vec![heads * cfg.v_head_dim, h], DType::Bf16);
            add(format!("{a}.o_proj.weight"), vec![h, heads * cfg.v_head_dim], DType::Bf16);
            match cfg.attention[layer] {
                KimiAttention::Kda => {
                    for proj in ["q", "k", "v"] {
                        add(format!("{a}.{proj}_proj.weight"), vec![d, h], DType::Bf16);
                        add(format!("{a}.{proj}_conv1d.weight"), vec![d, 1, cfg.kda_conv], DType::F32);
                    }
                    add(format!("{a}.f_a_proj.weight"), vec![cfg.kda_head_dim, h], DType::Bf16);
                    add(format!("{a}.f_b_proj.weight"), vec![d, cfg.kda_head_dim], DType::Bf16);
                    add(format!("{a}.b_proj.weight"), vec![cfg.kda_heads, h], DType::Bf16);
                    // Zero-padded to 128 for 96 heads; the loader narrows exact +0 tails only.
                    add(format!("{a}.A_log"), vec![cfg.kda_heads.next_power_of_two()], DType::F32);
                    add(format!("{a}.dt_bias"), vec![d], DType::F32);
                    add(format!("{a}.o_norm.weight"), vec![cfg.kda_head_dim], DType::F32);
                }
                KimiAttention::Mla => {
                    add(format!("{a}.q_a_proj.weight"), vec![cfg.q_lora_rank, h], DType::Bf16);
                    add(format!("{a}.q_a_layernorm.weight"), vec![cfg.q_lora_rank], DType::Bf16);
                    add(format!("{a}.q_b_proj.weight"), vec![heads * q_head, cfg.q_lora_rank], DType::Bf16);
                    add(format!("{a}.kv_a_proj_with_mqa.weight"), vec![cfg.kv_lora_rank + cfg.qk_rope_dim, h], DType::Bf16);
                    add(format!("{a}.kv_a_layernorm.weight"), vec![cfg.kv_lora_rank], DType::Bf16);
                    add(format!("{a}.kv_b_proj.weight"), vec![heads * (cfg.qk_nope_dim + cfg.v_head_dim), cfg.kv_lora_rank], DType::Bf16);
                    if let Some(index) = cfg.dsa {
                        add(format!("{a}.indexer.wq_b.weight"), vec![index.heads * index.head_dim, cfg.q_lora_rank], DType::Bf16);
                        add(format!("{a}.indexer.wk.weight"), vec![index.head_dim, h], DType::Bf16);
                        add(format!("{a}.indexer.weights_proj.weight"), vec![index.heads, h], DType::Bf16);
                        for leaf in ["weight", "bias"] {
                            add(format!("{a}.indexer.k_norm.{leaf}"), vec![index.head_dim], DType::Bf16);
                        }
                    }
                }
            }
            if cfg.dense[layer] {
                for (proj, n, k) in [("gate", cfg.dense_intermediate, h), ("up", cfg.dense_intermediate, h), ("down", h, cfg.dense_intermediate)] {
                    add(format!("{base}.mlp.{proj}_proj.weight"), vec![n, k], DType::Bf16);
                }
            } else {
                let m = format!("{base}.block_sparse_moe");
                add(format!("{m}.gate.weight"), vec![cfg.experts, h], DType::Bf16);
                add(format!("{m}.gate.e_score_correction_bias"), vec![cfg.experts], DType::F32);
                add(format!("{m}.routed_expert_down_proj.weight"), vec![cfg.latent, h], DType::Bf16);
                add(format!("{m}.routed_expert_up_proj.weight"), vec![h, cfg.latent], DType::Bf16);
                add(format!("{m}.routed_expert_norm.weight"), vec![cfg.latent], DType::Bf16);
                if !native_exlr8_v4 {
                    let shared = cfg.moe_intermediate * cfg.shared_experts;
                    for (proj, n, k) in [("gate", shared, h), ("up", shared, h), ("down", h, shared)] {
                        add(format!("{m}.shared_experts.{proj}_proj.weight"), vec![n, k], DType::Bf16);
                    }
                }
            }
        }
        let spec = spec(&cfg, checkpoint);
        let mla = vec![Residency::default(); cfg.layers];
        let mut model = Self { vision_shapes, has_vision_tensors, cfg, spec, tensors, bytes: BTreeMap::new(), complete: true, expert_formats: Vec::new(),
            routed: RoutedWeights::from_checkpoint(checkpoint)?,
            coordinator: Residency::default(), frontends: [0; 2], mla,
            core: crate::families::kimi_k3::core::CoreInventory::default() };
        // A missing projection can make a whole runtime group look mixed.
        // Diagnose its indexed shard before validating the remaining headers.
        if !checkpoint.missing_shards.is_empty() {
            for stem in model.tensors.keys().filter_map(|name| name.strip_suffix(".weight")) {
                if crate::families::kimi_k3::core::split(stem).is_some() {
                    if let Some(reason) = checkpoint.unavailable_tensor(&format!("{stem}.trellis")) {
                        anyhow::bail!("Kimi K3 checkpoint: {reason}");
                    }
                }
            }
        }
        model.core = crate::families::kimi_k3::core::CoreInventory::from_checkpoint(&model.cfg, checkpoint,
            &model.tensors.iter().map(|(name, tensor)| (name.clone(), tensor.shape.clone())).collect())?;
        let mut headers = BTreeMap::new();
        for tensor in &checkpoint.tensors { headers.insert(tensor.meta.name.as_str(), &tensor.meta); }
        for (name, expected) in &model.tensors {
            if model.core.get_weight(name).is_some() { continue; }
            let Some(meta) = headers.get(name.as_str()) else {
                ensure!(checkpoint.contains_tensor(name), "Kimi K3 checkpoint lacks {name}");
                model.complete = false;
                continue;
            };
            ensure!(meta.shape == expected.shape, "{name}: header shape {:?}, the release contract is {:?}", meta.shape, expected.shape);
            ensure!(meta.dtype == expected.dtype, "{name}: header dtype {:?}, the release contract is {:?}", meta.dtype, expected.dtype);
        }
        for tensor in &checkpoint.tensors {
            if let Some(role) = KIMI_K3.classify(&model.spec, &tensor.meta.name) {
                *model.bytes.entry(role.component).or_default() += tensor.meta.byte_length;
                if model.core.projections.contains_key(format::split_stem(&tensor.meta.name).0) { continue; }
                if native_exlr8_v4 && role.component == Component::SharedExpert { continue; }
                if let Some((layer, rest)) = text(&tensor.meta.name).and_then(|r| indexed(r, "layers."))
                    .filter(|_| role.component != Component::RoutedExpert) {
                    let stem = format::split_stem(&tensor.meta.name).0;
                    let bytes = if let Some(p) = model.core.native.get(stem).filter(|p| p.fp8) {
                        crate::families::kimi_k3::core::native_layout(stem, p, 0, 1)?.bytes()?
                    } else { tensor.meta.byte_length };
                    if matches!(role.component, Component::LatentProjection | Component::Router) {
                        let ordinal = model.cfg.dense[..layer].iter().filter(|dense| !**dense).count();
                        model.frontends[ordinal % 2] += bytes;
                    }
                    let residency = if matches!(role.component, Component::Attention | Component::Indexer) && model.cfg.attention[layer] == KimiAttention::Mla {
                        &mut model.mla[layer]
                    } else { &mut model.coordinator };
                    let bucket = if replicated(rest) { &mut residency.replicated } else { &mut residency.split };
                    *bucket += bytes;
                } else if matches!(role.component, Component::Norm | Component::ResidualMix) {
                    model.coordinator.replicated += tensor.meta.byte_length;
                }
            }
        }
        for projection in model.core.projections.values() {
            let Some((layer, rest)) = text(&projection.stem).and_then(|r| indexed(r, "layers.")) else { continue; };
            let (split, replicated) = projection.residency();
            let residency = if rest.starts_with("self_attn.") && model.cfg.attention[layer] == KimiAttention::Mla {
                &mut model.mla[layer]
            } else { &mut model.coordinator };
            residency.split += split;
            residency.replicated += replicated;
            if rest.starts_with("block_sparse_moe.routed_expert_") {
                let ordinal = model.cfg.dense[..layer].iter().filter(|dense| !**dense).count();
                model.frontends[ordinal % 2] += replicated;
            }
        }
        if native_exlr8_v4 {
            let shared_tp1 = cuteafd_loader_placement::plan::exlr8::v4::SharedPmulK2Layout::for_rank(0, 1)?;
            let moe_layers = model.cfg.dense.iter().filter(|dense| !**dense).count() as u64;
            let split_per_layer = (shared_tp1.packed_bytes() + shared_tp1.channel_scale_bytes()) as u64 * 3;
            let replicated_per_layer = shared_tp1.block_scale_bytes() as u64 * 3 + shared_tp1.sign_bytes() as u64 * 2;
            model.coordinator.split += split_per_layer * moe_layers;
            model.coordinator.replicated += replicated_per_layer * moe_layers;
        }
        let mut formats = std::collections::BTreeSet::new();
        for tensor in &checkpoint.tensors {
            if let Some(bits) = tensor.meta.name.strip_suffix(".trellis")
                .filter(|_| is_routed_expert_tensor(&tensor.meta.name))
                .and(tensor.meta.shape.get(2)).map(|packed| packed / 16) {
                formats.insert(format!("exl3-k{bits}"));
            }
        }
        if model.routed == Some(RoutedWeights::Pmul1xF16K1p5) {
            formats.insert(PMUL_FORMAT.into());
        }
        model.expert_formats = formats.into_iter().collect();
        Ok(model)
    }

    pub(super) fn cfg(&self) -> &KimiK3Config { &self.cfg }
}

pub fn is_routed_expert_tensor(name: &str) -> bool {
    let Some(rest) = text(name) else { return false };
    let Some((_, rest)) = indexed(rest, "layers.") else { return false };
    rest.strip_prefix("block_sparse_moe.experts.")
        .and_then(|tail| tail.split_once('.'))
        .is_some_and(|(expert, proj)| !proj.is_empty() && expert.parse::<usize>().is_ok())
}

pub fn classify_routed_codebook(checkpoint: &Checkpoint) -> Result<Option<cuteafd_loader_io::formats::exl3_storage::Exl3Codebook>> {
    cuteafd_loader_io::formats::exl3_storage::refuse_routed_fitq("Kimi K3", cuteafd_loader_placement::formats::exl3_classify::classify_routed_exl3_codebook(
        checkpoint, "Kimi K3", is_routed_expert_tensor,
    )?)
}

pub fn routed_exl3_codebook(checkpoint: &Checkpoint) -> Result<cuteafd_loader_io::formats::exl3_storage::Exl3Codebook> {
    match RoutedWeights::from_checkpoint(checkpoint)? {
        Some(RoutedWeights::Exl3(codebook)) => Ok(codebook),
        Some(RoutedWeights::Pmul1xF16K1p5) => anyhow::bail!("selected routed experts are PMUL1x-F16 K1.5"),
        None => anyhow::bail!("Kimi K3 checkpoint has no routed EXL3 expert projections"),
    }
}

fn spec(cfg: &KimiK3Config, checkpoint: &Checkpoint) -> ModelSpec {
    let layers = (0..cfg.layers).map(|layer| LayerSpec {
        attention: match cfg.attention[layer] {
            KimiAttention::Kda => AttentionKind::Kda,
            KimiAttention::Mla if cfg.dsa.is_some() => AttentionKind::MlaDsa { indexer: true },
            KimiAttention::Mla => AttentionKind::Mla { rope: false, output_gate: true },
        },
        ffn: if cfg.dense[layer] { FfnKind::Dense { intermediate: cfg.dense_intermediate } } else { FfnKind::Moe },
        rope: None,
    }).collect();
    ModelSpec {
        family: "kimi_k3",
        architecture: checkpoint.architectures().first().cloned().unwrap_or_default(),
        hidden: cfg.hidden,
        vocab: cfg.vocab_size,
        layers,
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
        speculator: None,
        tables: Vec::new(),
        vision: checkpoint.config.get("vision_config").is_some(),
        notes: vec![
            format!("latent MoE: experts see routed_expert_down_proj {}->{}, combine, RMSNorm({}), up_proj back",
                cfg.hidden, cfg.latent, cfg.latent),
            format!("attention residuals: softmax mix over stored block residuals, a block every {} layers ({} max)",
                cfg.residual_block, cfg.max_residual_blocks()),
            format!("Situ FFNs (beta {}, linear beta {}); MLA without RoPE plus sigmoid output gate; KDA full-rank output gate",
                cfg.situ_beta, cfg.situ_linear_beta),
            if cfg.dsa.is_some() {
                "Gated DSA: native BF16 NoPE indexer; device execution and K3 drafter compatibility unqualified (#1777)".into()
            } else { "no native MTP; external K3 DFlash/dSpark drafters exist".into() },
        ],
    }
}

impl Family for KimiK3 {
    fn launch_description(&self, config: &serde_json::Value) -> anyhow::Result<cuteafd_loader_plan::plan::spec::LaunchDescription> {
        let model_type = config.get("model_type").and_then(serde_json::Value::as_str).unwrap_or("?");
        if !matches!(model_type, "kimi_k3" | "kimi_k31") { anyhow::bail!("not kimi_k3"); }
        let text = config.get("text_config").unwrap_or(config);
        let layers = match text.get("num_hidden_layers").and_then(serde_json::Value::as_u64) {
            Some(layers) if layers > 0 => layers as usize,
            _ => anyhow::bail!("config lacks num_hidden_layers"),
        };
        let first = match text.get("first_k_dense_replace") {
            None => 0,
            Some(value) => match value.as_u64() {
                Some(first) if value.is_u64() && (first as usize) < layers => first as usize,
                _ => anyhow::bail!("unsupported kimi_k3 MoE layer pattern"),
            },
        };
        if text.get("moe_layer_freq").is_some_and(|freq| freq.as_u64() != Some(1) || !freq.is_u64()) {
            anyhow::bail!("unsupported kimi_k3 MoE layer pattern");
        }
        Ok(cuteafd_loader_plan::plan::spec::LaunchDescription {
            family: "kimi_k3", model_type: model_type.to_owned(), first_expert_layer: first, last_expert_layer: Some(layers - 1),
        })
    }

    fn attention_precision(&self) -> cuteafd_loader_plan::plan::attention_precision::PrecisionSupport {
        cuteafd_loader_plan::plan::attention_precision::MLA_BF16_ONLY
    }
    fn eager_native_core_headers(&self) -> bool { true }
    fn native_head_widths(&self) -> &'static [usize] {
        crate::families::kimi_k3::core::NATIVE_CORE_WIDTHS
    }
    fn decode_lanes(&self) -> cuteafd_loader_plan::plan::decode_lanes::LaneSupport {
        cuteafd_loader_plan::plan::decode_lanes::LaneSupport::One {
            reason: "large experts and dense core: compute-heavy Spark waves leave little round trip to hide (predicted loss, #744)" }
    }
    fn decode_rows(&self) -> cuteafd_loader_plan::plan::decode_rows::DecodeRowSupport {
        cuteafd_loader_plan::plan::decode_rows::DecodeRowSupport::fixed(
            128,
            15,
            "Kimi coordinator decode programs cover at most 128 rows",
        )
    }
    fn spark_decode(&self) -> Option<cuteafd_loader_plan::plan::spark_executions::SparkDecode> {
        // Kimi decode/verify steps send at most 64 rows (`rows.min(64)`).
        Some(cuteafd_loader_plan::plan::spark_executions::SparkDecode { rows: 64 })
    }
    fn id(&self) -> &'static str { "kimi_k3" }
    fn runtime(&self) -> RuntimeStatus { RuntimeStatus::Serving }
    fn detect(&self, checkpoint: &Checkpoint) -> bool {
        checkpoint.architectures().iter().any(|a| matches!(a.as_str(), "KimiK3ForConditionalGeneration" | "KimiK31ForConditionalGeneration"))
            || matches!(checkpoint.model_type(), Some("kimi_k3" | "kimi_k31"))
    }
    fn open(&self, checkpoint: &Checkpoint) -> Result<Box<dyn FamilyModel>, ConfigError> {
        Ok(Box::new(Model::open(checkpoint).map_err(ConfigError::from_anyhow)?))
    }
    fn classify(&self, spec: &ModelSpec, name: &str) -> Option<TensorRole> {
        if name.starts_with("vision_tower.") || name.starts_with("mm_projector.") {
            return Some(TensorRole::new(Component::Vision));
        }
        if name.starts_with(HEAD) { return Some(TensorRole::new(Component::LmHead)); }
        let rest = text(name)?;
        if rest.starts_with("embed_tokens.") { return Some(TensorRole::new(Component::Embedding)); }
        if rest.starts_with("norm.") { return Some(TensorRole::new(Component::Norm)); }
        if rest.starts_with("output_attn_res_") { return Some(TensorRole::new(Component::ResidualMix)); }
        let (layer, rest) = indexed(rest, "layers.")?;
        if layer >= spec.layers.len() { return None; }
        if rest.starts_with("block_sparse_moe.experts.exlr8.") {
            return Some(TensorRole::layer(Component::RoutedExpert, layer));
        }
        if let Some(expert) = rest.strip_prefix("block_sparse_moe.experts.")
            .and_then(|r| r.split_once('.')).and_then(|(e, _)| e.parse().ok()) {
            return Some(TensorRole::expert(Component::RoutedExpert, layer, expert));
        }
        let component = if rest.starts_with("block_sparse_moe.gate.") { Component::Router }
            else if rest.starts_with("block_sparse_moe.shared_experts.") { Component::SharedExpert }
            else if rest.starts_with("block_sparse_moe.routed_expert_") { Component::LatentProjection }
            else if rest.starts_with("mlp.") { Component::DenseFfn }
            else if rest.starts_with("self_attn.indexer.") { Component::Indexer }
            else if rest.starts_with("self_attn.") { Component::Attention }
            else if rest.starts_with("self_attention_res_") || rest.starts_with("mlp_res_") { Component::ResidualMix }
            else if rest.starts_with("input_layernorm.") || rest.starts_with("post_attention_layernorm.") { Component::Norm }
            else { return None; };
        Some(TensorRole::layer(component, layer))
    }
    fn component_hint(&self, component: Component) -> Option<Hint> {
        match component {
            Component::Vision => None,
            Component::Speculator | Component::SpeculatorExpert => Some(Hint {
                what: "Kimi K3 draft execution is not implemented".into(),
                how: "Serve text without speculation; a windowed external drafter needs a native integration".into(),
            }),
            _ => None,
        }
    }
    fn pmul_uses_push(&self, snapshot: &std::path::Path) -> anyhow::Result<bool> {
        crate::families::kimi_k3::pmul::uses_push(snapshot)
    }


    fn matches_expert_catalog_config(&self, config: &serde_json::Value) -> bool {
        kimi_catalog_config(config)
    }
    fn read_hybrid_expert_catalog(
        &self,
        view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView,
    ) -> Option<anyhow::Result<cuteafd_loader_placement::OfficialV41Catalog>> {
        Some(read_kimi_pmul_catalog(view))
    }
    fn read_expert_catalog(
        &self,
        snapshot: &std::path::Path,
        config: &serde_json::Value,
        checkpoint: Option<&Checkpoint>,
    ) -> Option<anyhow::Result<cuteafd_loader_placement::OfficialV41Catalog>> {
        Some(read_kimi_expert_catalog(snapshot, config, checkpoint))
    }
}

impl FamilyModel for Model {
    fn contract_admission(&self) -> bool { true }
    fn spec(&self) -> &ModelSpec { &self.spec }
    fn vision_mode(&self, mode: cuteafd_loader_plan::plan::MediaMode) -> cuteafd_loader_plan::plan::MediaMode {
        if !self.has_vision_tensors && mode == cuteafd_loader_plan::plan::MediaMode::Auto {
            cuteafd_loader_plan::plan::MediaMode::Off
        } else {
            mode
        }
    }
    /// Header-native K6 core tensors are served natively; there is no BF16 fallback.
    fn configure(&mut self) -> Result<(), ConfigError> {
        self.core.validate_runtime_groups(&self.cfg).map_err(ConfigError::from_anyhow)
    }
    fn native_serving_admission(&self) -> bool { true }
    fn check_target_cache(&self, options: cuteafd_loader_placement::serving_capacity::CacheOptions) -> Result<(), ConfigError> {
        use crate::families::kimi_k3::{records::{DraftKv, IntegerKvSetup, KvFormats}, resolve_attention};
        let gpus = options.coordinator_ranks;
        let formats = KvFormats::new(options.mla_kv, DraftKv::Absent).map_err(ConfigError::from_anyhow)?;
        formats.require_qualified_setup(IntegerKvSetup {
            is_k31: self.cfg.dsa.is_some(),
            has_split_core: self.core.has_split_core(),
            gpus,
            attention: resolve_attention(options.attention_placement, gpus),
            decode_rows: usize::try_from(options.decode_rows).map_err(|_| ConfigError("Kimi decode rows overflow".into()))?,
        }).map_err(ConfigError::from_anyhow)
    }
    fn cache_geometry(&self, options: cuteafd_loader_placement::serving_capacity::CacheOptions)
        -> Result<Option<cuteafd_loader_placement::serving_capacity::FamilyCacheGeometry>, cuteafd_loader_placement::serving_capacity::CacheGeometryError> {
        use cuteafd_loader_placement::{placement::AttentionPlacement, serving_capacity::CacheGeometryError};
        let attention = crate::families::kimi_k3::resolve_attention(options.attention_placement, options.coordinator_ranks);
        let context = attention == AttentionPlacement::Context;
        if !matches!(options.coordinator_ranks, 1 | 2) || (context && options.coordinator_ranks != 2) {
            return Err(CacheGeometryError::Unsupported { family: "kimi_k3", what: "requires one owner or TP2 owned/head-split MLA" });
        }
        let layers = self.cfg.mla_layers();
        let resident = if options.coordinator_ranks == 1 { vec![layers] }
            else if matches!(attention, AttentionPlacement::Heads | AttentionPlacement::Context) { vec![layers; 2] }
            else { vec![layers.div_ceil(2), layers / 2] };
        Ok(Some(crate::families::kimi_k3::kda::cache_geometry_for_ranks(
            &self.cfg, &resident, options.mla_kv, context)?))
    }
    fn activation(&self, layer: usize, _shared: bool) -> Option<FfnActivation> {
        (layer < self.cfg.layers).then(|| self.cfg.activation())
    }
    fn accepts(&self, role: &TensorRole, stem: &str, operand: &mut QuantOperand) -> Result<(), String> {
        if role.component==Component::Vision {
            let expected=self.vision_shapes.get(&format!("{stem}.weight")).or_else(||self.vision_shapes.get(stem))
                .ok_or_else(||format!("{stem}: outside Kimi native tower contract"))?;
            return cuteafd_loader_plan::plan::families::require(operand.logical==*expected&&operand.is_plain(&[format::Encoding::Bf16])
                &&operand.input_scale.is_none()&&operand.companions.is_empty(),
                ||format!("{stem}: Kimi tower requires BF16 {expected:?}"));
        }
        if let Some(projection) = self.core.projections.get(stem) {
            return cuteafd_loader_plan::plan::families::require(matches!(operand.encoding, format::Encoding::Exl3 { bits } if bits == projection.bits)
                && operand.logical == [projection.stored_outputs, projection.shape[1]],
                || format!("{stem}: expected header-native K{} {:?}", projection.bits, projection.shape));
        }
        if role.component == Component::RoutedExpert && matches!(operand.exl3_routed(), Some((2, _))) {
            let (_, codebook) = operand.exl3_routed().unwrap();
            if self.routed != Some(RoutedWeights::Exl3(codebook)) {
                return Err(format!("{stem}: Kimi routed EXL3 codebook {} conflicts with selected {:?}",
                    codebook.marker(), self.routed));
            }
            let expected = match stem.rsplit_once('.').map(|(_, name)| name) {
                Some("w1" | "w3") => [self.cfg.moe_intermediate, self.cfg.latent],
                Some("w2") => [self.cfg.latent, self.cfg.moe_intermediate],
                _ => return Err(format!("{stem}: unknown Kimi routed projection")),
            };
            return cuteafd_loader_plan::plan::families::require(operand.logical == expected, ||
                format!("{stem}: Kimi routed shape {:?}, expected {expected:?}", operand.logical));
        }
        let expected = self.tensors.get(stem).or_else(|| self.tensors.get(&format!("{stem}.weight")))
            .ok_or_else(|| format!("{stem}: outside the Kimi K3 native text tensor contract ({})", cuteafd_loader_plan::plan::families::describe(operand)))?;
        let encoding = match expected.dtype {
            DType::Bf16 => format::Encoding::Bf16,
            DType::F32 => format::Encoding::F32,
            _ => return Err(format!("{stem}: unsupported Kimi text dtype {:?}", expected.dtype)),
        };
        let expected_companions: &[&str] = if self.tensors.contains_key(&format!("{stem}.bias")) {
            &["bias"]
        } else { &[] };
        cuteafd_loader_plan::plan::families::require(operand.logical == expected.shape && operand.is_plain(&[encoding])
            && operand.input_scale.is_none() && operand.companions == expected_companions, ||
            format!("{stem}: expected plain {:?} {:?}, found {}", expected.dtype, expected.shape, cuteafd_loader_plan::plan::families::describe(operand)))
    }
    fn experts(&self, operand: &QuantOperand) -> Option<ExpertContract> {
        operand.exl3_routed()
            .filter(|&(bits, codebook)| bits == 2 && self.routed == Some(RoutedWeights::Exl3(codebook)))
            .map(|(_, codebook)| {
                let package = format!("{PACKAGE}{}", codebook.package_suffix());
                ExpertContract {
                    spark_worlds: cuteafd_loader_placement::plan::experts_core::spark_worlds(&package, self.cfg.moe_intermediate),
                    package,
                    block: 128,
                    local: Ok("Kimi EXL3 RTX TP2 native expert package".into()),
                }
            })
    }
    fn placement(&self, input: &cuteafd_loader_plan::plan::PlanInput, report: &mut cuteafd_loader_plan::plan::PlanReport,
        options: &mut cuteafd_loader_plan::plan::layout::LayoutOptions, requested: cuteafd_loader_plan::plan::ExpertPlacement)
        -> Option<anyhow::Result<cuteafd_core::memory_layout::MemoryLayout>> {
        Some(Ok(placement::layout(self, input, report, options, requested)))
    }
}

pub fn kimi_catalog_config(config: &serde_json::Value) -> bool {
    matches!(config["model_type"].as_str(), Some("kimi_k3" | "kimi_k31" | "kimi_linear"))
        || config["architectures"].as_array().is_some_and(|architectures| architectures.iter().any(|name|
            matches!(name.as_str(), Some("KimiK3ForConditionalGeneration" | "KimiK31ForConditionalGeneration" | "KimiLinearForCausalLM"))))
}

fn kimi_expert_shape(config: &serde_json::Value) -> anyhow::Result<cuteafd_loader_io::RoutedExpertShape> {
    use anyhow::{ensure, Context};
    let cfg = crate::families::kimi_k3::config::KimiK3Config::from_hf(config)?;
    cfg.release_geometry()?;
    let first_layer = cfg.dense.iter().position(|dense| !dense).context("Kimi config has no routed layers")?;
    ensure!(cfg.dense[first_layer..].iter().all(|dense| !dense), "Kimi routed layers must follow dense layers");
    Ok(cuteafd_loader_io::RoutedExpertShape {
        layers: cfg.layers, first_layer, experts: cfg.experts,
        topk: cfg.topk, hidden: cfg.latent, intermediate: cfg.moe_intermediate,
        draft_stages: 0, draft_experts: 0, activation: cuteafd_core::ExpertActivation::Situ4_25,
    })
}

pub fn read_kimi_pmul_catalog(view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView) -> anyhow::Result<cuteafd_loader_placement::OfficialV41Catalog> {
    let shape = kimi_expert_shape(&view.config()?)?;
    view.pmul1x_catalog()?;
    let format = if view.is_native_exlr8_v4() {
        cuteafd_loader_placement::plan::checkpoint::CheckpointFormat::Exlr8V4
    } else {
        cuteafd_loader_placement::plan::checkpoint::CheckpointFormat::HfIndexed
    };
    Ok(cuteafd_loader_placement::OfficialV41Catalog::from_selected_pmul(view, format, shape))
}

fn read_kimi_expert_catalog(
    snapshot: &std::path::Path,
    config: &serde_json::Value,
    checkpoint: Option<&Checkpoint>,
) -> anyhow::Result<cuteafd_loader_placement::OfficialV41Catalog> {
    use anyhow::ensure;
    let selected;
    let view = match checkpoint.and_then(|cp| cp.view.as_ref()) {
        Some(view) => view,
        None => {
            selected = cuteafd_loader_placement::plan::checkpoint::CheckpointView::select(snapshot, cuteafd_loader_placement::plan::checkpoint::CoreView::Original)?;
            &selected
        }
    };
    if view.hybrid_codec().is_some() { return read_kimi_pmul_catalog(view); }
    let shape = kimi_expert_shape(config)?;
    ensure!(config["quantization_config"]["quant_method"] == "exl3",
        "Kimi Spark experts require the checkpoint's native EXL3 K2/K3 format");
    let catalog = if let Some(checkpoint) = checkpoint {
        cuteafd_loader_placement::families::deepseek_v41::v41_catalog::deepseek_v4_exl3_catalog_input(snapshot, &checkpoint.weight_map, shape, &[2, 3], Some(checkpoint))?
    } else {
        let checkpoint = Checkpoint::inventory(snapshot)?;
        cuteafd_loader_placement::families::deepseek_v41::v41_catalog::deepseek_v4_exl3_catalog(snapshot, &checkpoint.weight_map, shape, &[2, 3])?
    };
    ensure!(catalog.routed_experts().draft_stages == 0, "Kimi K3 has no native draft expert stages");
    Ok(catalog)
}
