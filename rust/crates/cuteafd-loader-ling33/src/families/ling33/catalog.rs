//! Every tensor of a Ling-3.3-flash checkpoint, by name: what it is, its shape and how it is stored. The checkpoint is a
//! FITQ 2.0 package or the vendor's own, in FP8 with block scales.
//!
//! [`Catalog::open`] checks the manifest or the headers against `config.json`. A tensor that is missing, unknown or stored in a
//! form without a program is an error that names it. The placement, the engine, the experts and the vision tower
//! take their tensors from here.
use super::{Ling33Attention, Ling33Config};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_core::DType;
use cuteafd_loader_io::formats::exl3_storage::{
    core_width, fitq_dense_code, FITQ_FQ2, FITQ_FQ3, FITQ_Q2K3P5, FITQ_Q3K2P5, FITQ_Q3K4P5,
    FITQ_Q3K5, FITQ_Q3K5P5,
};
use cuteafd_loader_io::formats::fitq2::{Bf16Rows, Kind, Manifest, Record};
use cuteafd_loader_placement::formats::fitq2::{
    dense_slices, fitq2_layer_codes, plan_dense_staging, DenseProjectionStaging, DenseSlice,
    Fitq2RoutedPrograms, PhysicalPart,
};
use cuteafd_loader_placement::formats::trellis_core::CoreSplit;
use cuteafd_loader_placement::placement::AttentionPlacement;
use cuteafd_loader_placement::plan::checkpoint::{Checkpoint, CheckpointView};
use cuteafd_loader_placement::serving_capacity::WeightArenaLayout;
use cuteafd_loader_plan::plan::fitq2::code_name;
use std::collections::{BTreeMap, BTreeSet};

pub const LAYERS: &str = "model.layers.";
pub const EMBEDDING: &str = "model.word_embeddings.weight";
pub const FINAL_NORM: &str = "model.norm.weight";
pub const HEAD: &str = "lm_head.weight";
pub const VISION: &str = "model.visual.";
pub const VISION_PROJ: &str = "linear_proj.";

/// Full dense FITQ 2.0 code ladder (`fq2..fq6 + plain8`), matching `glm5_flash::core::NATIVE_CORE_WIDTHS`.
pub const CORE_WIDTHS: &[usize] = &[
    4,
    6,
    8,
    FITQ_FQ2,
    FITQ_Q3K2P5,
    FITQ_FQ3,
    FITQ_Q2K3P5,
    FITQ_Q3K4P5,
    FITQ_Q3K5,
    FITQ_Q3K5P5,
];

/// Vision tower geometry shared verbatim with Ling-3.2-flash (`qwen3_moe_vit` + `linear_proj`).
pub const VISION_MAX_MERGED_ROWS: usize = 4096;
const VISION_HIDDEN: usize = 1152;
const VISION_INTERMEDIATE: usize = 4304;
const VISION_MERGE_WIDTH: usize = 4 * VISION_HIDDEN;
const VISION_PROJECTOR_HIDDEN: usize = 4096;
const VISION_OUTPUT_WIDTH: usize = 4096;
const VISION_CHUNK: usize = 4096;
const VISION_BLAS_BYTES: usize = 4 * 1024 * 1024;

/// One tensor of a decoder layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Operand {
    // Common to all 72 layers.
    InputNorm,
    PostAttentionNorm,
    /// Attention output projection: `attention.o_proj.weight` on KDA, `attention.dense.weight` on SparseMla.
    O,
    /// `gate` and `up` of the dense MLP (L0..3) or the shared expert (L4..71).
    Gate,
    Up,
    /// A routed expert's `gate` over its `up`, one matrix `[2 * 1280, 4096]` in one code, as FITQ writes them.
    GateUp,
    /// `down` of the dense MLP, the shared expert, or a routed expert. The vendor's checkpoint has `Gate` and `Up` of a
    /// routed expert on their own.
    Down,
    Router,
    RouterBias,
    // KDA attention (63 layers).
    Q,
    K,
    V,
    F,
    G,
    B,
    QConv,
    KConv,
    VConv,
    ALog,
    DtBias,
    ONorm,
    // Sparse CSA-MLA attention (9 layers: 7, 15, ..., 71).
    QA,
    QANorm,
    QB,
    KvA,
    KvANorm,
    WKc,
    WVc,
    /// Head-wise scalar gate projection on MLA (`attention.g_proj.weight`, `[64, 4096]`).
    HeadGate,
    IndexQ,
    IndexK,
    IndexKGate,
    IndexApe,
    IndexKNorm,
    IndexKNormBias,
    IndexWeights,
}

/// What a tensor is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Role {
    Embedding,
    FinalNorm,
    Head,
    Layer { layer: usize, operand: Operand },
    Expert { layer: usize, expert: usize, operand: Operand },
    Vision,
}

/// How the package stores a tensor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Stored {
    /// Unencoded: FP32 for `A_log`, `dt_bias`, and `expert_bias`; BF16 for all other exact tensors.
    Exact(DType),
    /// Encoded in `code`, by its program marker (`fq6` is 1046, `plain8` is 8). FITQ programs read it directly.
    Fitq { code: usize },
    /// 8 bits per value and one F16 scale per row: `model.word_embeddings.weight`, decoded to BF16 rows on host.
    Int8Row,
    /// Encoded matrix decoded to BF16 rows on the host via [`Bf16Rows`] (`#1404`, Ask `#425`):
    /// `lm_head` (`plain8` `rot_out=1`), `kv_a_proj_with_mqa` (`plain8` `rot_in=128, rot_out=64`),
    /// and the 111 stock `fq6` vision matrices (`rot_out=1`). Device sees BF16 (`2 * rows * cols`),
    /// while the planner retains this storage form so host staging charges [`Bf16Rows::host_bytes`].
    Decoded { code: usize, rot_in: usize, rot_out: usize },
    /// FP8 E4M3 rows with one FP32 scale per [`FP8_BLOCK`] rows and columns in `<name>_scale_inv`. Programs read it directly.
    Fp8,
}

/// Rows, and columns, that share a scale of an FP8 matrix. The last block may be smaller.
pub const FP8_BLOCK: usize = 128;

/// The tensor with the scales of an FP8 matrix.
pub fn scale_name(matrix: &str) -> String {
    format!("{matrix}_scale_inv")
}

pub fn scale_shape(shape: &[usize]) -> Vec<usize> {
    shape.iter().map(|side| side.div_ceil(FP8_BLOCK)).collect()
}

impl Stored {
    /// Whether the host decodes this tensor to BF16 rows via [`Bf16Rows`] while loading.
    pub fn is_decoded(&self) -> bool {
        matches!(self, Self::Int8Row | Self::Decoded { .. })
    }

    /// The unencoded element dtype held on the device (`None` for matrices that programs read as they are stored).
    pub fn device_dtype(&self) -> Option<DType> {
        match self {
            Self::Exact(dtype) => Some(dtype.clone()),
            Self::Int8Row | Self::Decoded { .. } => Some(DType::Bf16),
            Self::Fitq { .. } | Self::Fp8 => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tensor {
    pub role: Role,
    pub shape: Vec<usize>,
    pub stored: Stored,
}

/// Which of its two forms a checkpoint has.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    /// A FITQ 2.0 package.
    Fitq2,
    /// The vendor's checkpoint in FP8.
    Fp8,
}

impl Format {
    pub fn of(view: &CheckpointView) -> Self {
        if view.fitq2().is_some() { Self::Fitq2 } else { Self::Fp8 }
    }
}

#[derive(Debug, Clone)]
pub struct Catalog {
    pub cfg: Ling33Config,
    pub format: Format,
    /// By manifest record, which has the name of the official checkpoint (`.weight` included). The scales of an FP8 matrix
    /// belong to it and are no entry of their own.
    pub tensors: BTreeMap<String, Tensor>,
    /// Where the vendor's checkpoint has each tensor, scales included. Empty for a package, whose manifest says it.
    parts: BTreeMap<String, PhysicalPart>,
}

/// The forms the loader and engine accept a tensor in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Forms {
    /// BF16 only.
    Bf16,
    /// F32 only.
    F32,
    /// BF16 or `int8row`.
    Embedding,
    /// `lm_head`: BF16, `Kind::InputRotated` (`rot_out=1`, decoded via `Bf16Rows`), or `Kind::Linear` in `CORE_WIDTHS`.
    Head,
    /// Decoded BF16 matrix (`kv_a_proj_with_mqa` and the 111 vision matrices): `Kind::Decoded` or exact BF16.
    DecodedBf16,
    /// Dense FITQ core (`CORE_WIDTHS`: `fq2..fq6 + plain8`), or left in exact BF16.
    Core,
    /// Routed FITQ expert (`Kind::Linear` only).
    Expert,
    /// FP8 with block scales, which only the vendor's checkpoint has.
    Fp8,
}

pub(super) struct Expected {
    pub role: Role,
    pub shape: Vec<usize>,
    pub forms: Forms,
}

const COMMON_LAYER: [(Operand, &str); 4] = [
    (Operand::InputNorm, "input_layernorm.weight"),
    (Operand::PostAttentionNorm, "post_attention_layernorm.weight"),
    (Operand::Router, "mlp.gate.weight"),
    (Operand::RouterBias, "mlp.gate.expert_bias"),
];

const KDA_LAYER: [(Operand, &str); 13] = [
    (Operand::Q, "attention.q_proj.weight"),
    (Operand::K, "attention.k_proj.weight"),
    (Operand::V, "attention.v_proj.weight"),
    (Operand::O, "attention.o_proj.weight"),
    (Operand::F, "attention.f_proj.weight"),
    (Operand::G, "attention.g_proj.weight"),
    (Operand::B, "attention.b_proj.weight"),
    (Operand::QConv, "attention.q_conv1d.weight"),
    (Operand::KConv, "attention.k_conv1d.weight"),
    (Operand::VConv, "attention.v_conv1d.weight"),
    (Operand::ALog, "attention.A_log"),
    (Operand::DtBias, "attention.dt_bias"),
    (Operand::ONorm, "attention.o_norm.weight"),
];

const MLA_LAYER: [(Operand, &str); 16] = [
    (Operand::QA, "attention.q_a_proj.weight"),
    (Operand::QANorm, "attention.q_a_layernorm.weight"),
    (Operand::QB, "attention.q_b_proj.weight"),
    (Operand::KvA, "attention.kv_a_proj_with_mqa.weight"),
    (Operand::KvANorm, "attention.kv_a_layernorm.weight"),
    (Operand::O, "attention.dense.weight"),
    (Operand::WKc, "attention.w_kc"),
    (Operand::WVc, "attention.w_vc"),
    (Operand::HeadGate, "attention.g_proj.weight"),
    (Operand::IndexQ, "attention.indexer.wq_b.weight"),
    (Operand::IndexK, "attention.indexer.wk.weight"),
    (Operand::IndexKGate, "attention.indexer.wk_gate.weight"),
    (Operand::IndexApe, "attention.indexer.wk_gate_ape"),
    (Operand::IndexKNorm, "attention.indexer.k_norm.weight"),
    (Operand::IndexKNormBias, "attention.indexer.k_norm.bias"),
    (Operand::IndexWeights, "attention.indexer.weights_proj.weight"),
];

pub(super) const FFN: [(Operand, &str); 3] = [
    (Operand::Gate, "gate_proj.weight"),
    (Operand::Up, "up_proj.weight"),
    (Operand::Down, "down_proj.weight"),
];

/// A routed expert's two records (`fitq/format/records.py`).
const EXPERT: [(Operand, &str); 2] = [(Operand::GateUp, "gate_up"), (Operand::Down, "down")];

/// A routed expert's matrix, by its name in a package or in the vendor's checkpoint.
fn expert_operand(leaf: &str) -> Option<Operand> {
    operand(&EXPERT, leaf).or_else(|| operand(&FFN, leaf))
}

fn leaf(table: &[(Operand, &'static str)], operand: Operand) -> Option<&'static str> {
    table.iter().find(|(o, _)| *o == operand).map(|(_, leaf)| *leaf)
}

fn operand(table: &[(Operand, &str)], leaf: &str) -> Option<Operand> {
    table.iter().find(|(_, l)| *l == leaf).map(|(operand, _)| *operand)
}

/// Whether `name` belongs to the bundled vision tower (`model.visual.*` or `linear_proj.*`).
pub fn is_vision_tensor(name: &str) -> bool {
    name.starts_with(VISION) || name.starts_with(VISION_PROJ)
}

/// Whether a vision tensor is one of the 111 2D matrices that stock `fitq v2.0.1` encodes as `fq6` (`Kind::Decoded`).
pub fn is_decoded_vision_matrix(name: &str) -> bool {
    name == "model.visual.pos_embed.weight"
        || name == "linear_proj.0.weight"
        || name == "linear_proj.2.weight"
        || name
            .strip_prefix("model.visual.blocks.")
            .and_then(|rest| rest.split_once('.'))
            .is_some_and(|(block, tail)| {
                !block.is_empty()
                    && block.bytes().all(|b| b.is_ascii_digit())
                    && matches!(
                        tail,
                        "attn.qkv.weight"
                            | "attn.proj.weight"
                            | "mlp.linear_fc1.weight"
                            | "mlp.linear_fc2.weight"
                    )
            })
}

/// All 333 vision + projector tensor names and shapes of `inclusionAI/Ling-3.3-flash`
/// (identical to Ling-3.2-flash `qwen3_moe_vit` + `linear_proj`).
pub fn vision_tensor_shapes() -> Vec<(String, Vec<usize>)> {
    let mut out = vec![
        ("model.visual.patch_embed.proj.weight".into(), vec![VISION_HIDDEN, 3, 2, 16, 16]),
        ("model.visual.patch_embed.proj.bias".into(), vec![VISION_HIDDEN]),
        ("model.visual.pos_embed.weight".into(), vec![2304, VISION_HIDDEN]),
    ];
    for layer in 0..27 {
        for (tail, shape) in [
            ("attn.qkv.weight", vec![3 * VISION_HIDDEN, VISION_HIDDEN]),
            ("attn.qkv.bias", vec![3 * VISION_HIDDEN]),
            ("attn.proj.weight", vec![VISION_HIDDEN, VISION_HIDDEN]),
            ("attn.proj.bias", vec![VISION_HIDDEN]),
            ("mlp.linear_fc1.weight", vec![VISION_INTERMEDIATE, VISION_HIDDEN]),
            ("mlp.linear_fc1.bias", vec![VISION_INTERMEDIATE]),
            ("mlp.linear_fc2.weight", vec![VISION_HIDDEN, VISION_INTERMEDIATE]),
            ("mlp.linear_fc2.bias", vec![VISION_HIDDEN]),
            ("norm1.weight", vec![VISION_HIDDEN]),
            ("norm2.weight", vec![VISION_HIDDEN]),
            ("norm1.bias", vec![VISION_HIDDEN]),
            ("norm2.bias", vec![VISION_HIDDEN]),
        ] {
            out.push((format!("model.visual.blocks.{layer}.{tail}"), shape));
        }
    }
    out.extend([
        ("model.visual.merger.norm.weight".into(), vec![VISION_HIDDEN]),
        ("model.visual.merger.norm.bias".into(), vec![VISION_HIDDEN]),
        ("linear_proj.0.weight".into(), vec![VISION_PROJECTOR_HIDDEN, VISION_MERGE_WIDTH]),
        ("linear_proj.0.bias".into(), vec![VISION_PROJECTOR_HIDDEN]),
        ("linear_proj.2.weight".into(), vec![VISION_OUTPUT_WIDTH, VISION_PROJECTOR_HIDDEN]),
        ("linear_proj.2.bias".into(), vec![VISION_OUTPUT_WIDTH]),
    ]);
    out
}

/// Packed vision weight arena (903,927,880 B) and scratch arena matching Ling's native `qwen3_moe_vit` layout.
pub fn vision_arena_and_scratch(max_output_rows: usize) -> Result<(WeightArenaLayout, WeightArenaLayout)> {
    ensure!(
        (1..=VISION_MAX_MERGED_ROWS).contains(&max_output_rows),
        "Ling-3.3 vision merged rows outside 1..={VISION_MAX_MERGED_ROWS}"
    );
    let mut regions = Vec::with_capacity(334);
    for (name, shape) in vision_tensor_shapes() {
        let elems = shape
            .iter()
            .try_fold(1usize, |n, &dim| n.checked_mul(dim))
            .context("Ling-3.3 vision tensor extent overflow")?;
        // 1D vectors (biases / LayerNorms) are widened to F32 on load; matrices stay BF16.
        let elem_bytes = if shape.len() == 1 { 4 } else { 2 };
        regions.push((name, elems.checked_mul(elem_bytes).context("Ling-3.3 vision byte overflow")?));
    }
    regions.push(("rotary.inv_freq".into(), 18 * 4));
    let weights = WeightArenaLayout::new("ling33.vision.weights", regions)?;
    let n = max_output_rows * 4;
    let scratch_regions = [
        ("x", n * VISION_HIDDEN * 4),
        ("xt", n * VISION_HIDDEN * 4),
        ("norm", n * VISION_HIDDEN * 2),
        ("patches", n * 1536 * 2),
        ("q", n * VISION_HIDDEN * 2),
        ("k", n * VISION_HIDDEN * 2),
        ("v", n * VISION_HIDDEN * 2),
        ("attn", n * VISION_HIDDEN * 2),
        ("output", max_output_rows * VISION_OUTPUT_WIDTH * 2),
        ("qkv", VISION_CHUNK * VISION_HIDDEN * 3 * 4),
        ("proj", VISION_CHUNK * VISION_HIDDEN * 4),
        ("gu", VISION_CHUNK * VISION_INTERMEDIATE * 4),
        ("mlp", VISION_CHUNK * VISION_INTERMEDIATE * 2),
        ("fc1", VISION_CHUNK * VISION_PROJECTOR_HIDDEN * 4),
        ("gelu", VISION_CHUNK * VISION_PROJECTOR_HIDDEN * 2),
        ("fc2", VISION_CHUNK * VISION_OUTPUT_WIDTH * 4),
        ("rgb", n * 16 * 16 * 3),
        ("lut", 3 * 256 * 4),
        ("hw_row", n * 2 * 4),
        ("pos_indices", n * 4 * 4),
        ("pos_weights", n * 4 * 4),
        ("lse", VISION_MAX_MERGED_ROWS * 4 * 16 * 4),
        ("cu_seqlens", 2 * 4),
        ("blas", VISION_BLAS_BYTES),
    ];
    let scratch = WeightArenaLayout::new(
        "ling33.vision.scratch",
        scratch_regions.into_iter().map(|(name, bytes)| (name.into(), bytes)),
    )?;
    Ok((weights, scratch))
}

/// The name of a layer's tensor.
pub fn layer_tensor(cfg: &Ling33Config, layer: usize, operand: Operand) -> String {
    if let Some(leaf) = leaf(&FFN, operand) {
        return if cfg.is_moe(layer) {
            format!("{LAYERS}{layer}.mlp.shared_experts.{leaf}")
        } else {
            format!("{LAYERS}{layer}.mlp.{leaf}")
        };
    }
    if let Some(leaf) = leaf(&COMMON_LAYER, operand) {
        return format!("{LAYERS}{layer}.{leaf}");
    }
    let table: &[(Operand, &'static str)] = match cfg.attention[layer] {
        Ling33Attention::Kda => &KDA_LAYER,
        Ling33Attention::SparseMla => &MLA_LAYER,
    };
    let leaf = leaf(table, operand)
        .unwrap_or_else(|| panic!("layer {layer} ({:?}) has no operand {operand:?}", cfg.attention[layer]));
    format!("{LAYERS}{layer}.{leaf}")
}

fn expert_leaf(layer: usize, expert: usize, leaf: &str) -> String {
    format!("{LAYERS}{layer}.mlp.experts.{expert}.{leaf}")
}

/// The name of a routed expert's matrix (`GateUp` or `Down`).
pub fn expert_tensor(layer: usize, expert: usize, operand: Operand) -> Result<String> {
    let leaf = leaf(&EXPERT, operand)
        .with_context(|| format!("a routed expert has no {operand:?}, only GateUp and Down"))?;
    Ok(expert_leaf(layer, expert, leaf))
}

/// The prefix of a layer's routed experts, as `plan_routed_layer_staging_abi` takes it.
pub fn routed_prefix(layer: usize) -> String {
    format!("{LAYERS}{layer}.mlp")
}

/// What `name` is, given `cfg` (which disambiguates KDA `attention.g_proj.weight` vs MLA `attention.g_proj.weight`).
pub fn role(cfg: &Ling33Config, name: &str) -> Option<Role> {
    if is_vision_tensor(name) {
        return Some(Role::Vision);
    }
    match name {
        EMBEDDING => return Some(Role::Embedding),
        FINAL_NORM => return Some(Role::FinalNorm),
        HEAD => return Some(Role::Head),
        _ => {}
    }
    let (layer, rest) = name.strip_prefix(LAYERS)?.split_once('.')?;
    let layer: usize = layer.parse().ok()?;
    let &attn = cfg.attention.get(layer)?;
    if let Some(expert_rest) = rest.strip_prefix("mlp.experts.") {
        if !cfg.is_moe(layer) {
            return None;
        }
        let (expert, leaf) = expert_rest.split_once('.')?;
        let expert: usize = expert.parse().ok()?;
        if expert >= cfg.experts {
            return None;
        }
        return Some(Role::Expert { layer, expert, operand: expert_operand(leaf)? });
    }
    let op = operand(&COMMON_LAYER, rest)
        .or_else(|| match attn {
            Ling33Attention::Kda => operand(&KDA_LAYER, rest),
            Ling33Attention::SparseMla => operand(&MLA_LAYER, rest),
        })
        .or_else(|| {
            let ffn_leaf = if cfg.is_moe(layer) {
                rest.strip_prefix("mlp.shared_experts.")?
            } else {
                rest.strip_prefix("mlp.")?
            };
            operand(&FFN, ffn_leaf)
        })?;
    Some(Role::Layer { layer, operand: op })
}

/// Name-only role classification (for `Family::classify` when only `ModelSpec` is available;
/// `attention.g_proj.weight` maps to `Operand::G` here, which has the same `Component::Attention` as `HeadGate`).
/// The scales of an FP8 matrix have its role.
pub fn role_by_name(name: &str) -> Option<Role> {
    let name = name.strip_suffix("_scale_inv").unwrap_or(name);
    if is_vision_tensor(name) {
        return Some(Role::Vision);
    }
    match name {
        EMBEDDING => return Some(Role::Embedding),
        FINAL_NORM => return Some(Role::FinalNorm),
        HEAD => return Some(Role::Head),
        _ => {}
    }
    let (layer, rest) = name.strip_prefix(LAYERS)?.split_once('.')?;
    let layer: usize = layer.parse().ok()?;
    if let Some(expert_rest) = rest.strip_prefix("mlp.experts.") {
        let (expert, leaf) = expert_rest.split_once('.')?;
        return Some(Role::Expert { layer, expert: expert.parse().ok()?, operand: expert_operand(leaf)? });
    }
    let op = operand(&COMMON_LAYER, rest)
        .or_else(|| operand(&KDA_LAYER, rest))
        .or_else(|| operand(&MLA_LAYER, rest))
        .or_else(|| {
            let ffn_leaf = rest
                .strip_prefix("mlp.shared_experts.")
                .or_else(|| rest.strip_prefix("mlp."))?;
            operand(&FFN, ffn_leaf)
        })?;
    Some(Role::Layer { layer, operand: op })
}

/// Every tensor of a FITQ 2.0 package of this `config.json`: the 106,243 of `inclusionAI/Ling-3.3-flash`, with the `gate` and
/// `up` of each routed expert in one.
pub(super) fn expected(cfg: &Ling33Config) -> BTreeMap<String, Expected> {
    let mut out = BTreeMap::new();
    let mut add = |name: String, role, shape: &[usize], forms| {
        out.insert(name, Expected { role, shape: shape.to_vec(), forms });
    };
    let (h, vocab) = (cfg.hidden, cfg.vocab);
    add(EMBEDDING.into(), Role::Embedding, &[vocab, h], Forms::Embedding);
    add(FINAL_NORM.into(), Role::FinalNorm, &[h], Forms::Bf16);
    add(HEAD.into(), Role::Head, &[vocab, h], Forms::Head);

    let kda_w = cfg.kda_width();
    for layer in 0..cfg.layers {
        let mut put = |operand, shape: &[usize], forms| {
            add(layer_tensor(cfg, layer, operand), Role::Layer { layer, operand }, shape, forms);
        };
        put(Operand::InputNorm, &[h], Forms::Bf16);
        put(Operand::PostAttentionNorm, &[h], Forms::Bf16);

        match cfg.attention[layer] {
            Ling33Attention::Kda => {
                put(Operand::Q, &[kda_w, h], Forms::Core);
                put(Operand::K, &[kda_w, h], Forms::Core);
                put(Operand::V, &[kda_w, h], Forms::Core);
                put(Operand::O, &[h, kda_w], Forms::Core);
                put(Operand::F, &[kda_w, h], Forms::Bf16);
                put(Operand::G, &[kda_w, h], Forms::Bf16);
                put(Operand::B, &[cfg.heads, h], Forms::Bf16);
                put(Operand::QConv, &[kda_w, 1, cfg.conv_kernel], Forms::Bf16);
                put(Operand::KConv, &[kda_w, 1, cfg.conv_kernel], Forms::Bf16);
                put(Operand::VConv, &[kda_w, 1, cfg.conv_kernel], Forms::Bf16);
                put(Operand::ALog, &[cfg.heads], Forms::F32);
                put(Operand::DtBias, &[kda_w], Forms::F32);
                put(Operand::ONorm, &[cfg.kda_head_dim], Forms::Bf16);
            }
            Ling33Attention::SparseMla => {
                put(Operand::QA, &[cfg.q_lora_rank, h], Forms::Core);
                put(Operand::QANorm, &[cfg.q_lora_rank], Forms::Bf16);
                put(Operand::QB, &[cfg.heads * cfg.qk_head_dim(), cfg.q_lora_rank], Forms::Core);
                put(Operand::KvA, &[cfg.mla_latent_dim(), h], Forms::DecodedBf16);
                put(Operand::KvANorm, &[cfg.kv_lora_rank], Forms::Bf16);
                put(Operand::O, &[h, cfg.heads * cfg.v_head_dim], Forms::Core);
                put(Operand::WKc, &[cfg.heads, cfg.qk_nope_dim, cfg.kv_lora_rank], Forms::Bf16);
                put(Operand::WVc, &[cfg.heads, cfg.kv_lora_rank, cfg.v_head_dim], Forms::Bf16);
                put(Operand::HeadGate, &[cfg.heads, h], Forms::Bf16);
                put(Operand::IndexQ, &[cfg.index_heads * cfg.index_head_dim, cfg.q_lora_rank], Forms::Bf16);
                put(Operand::IndexK, &[cfg.index_head_dim, h], Forms::Bf16);
                put(Operand::IndexKGate, &[cfg.index_head_dim, h], Forms::Bf16);
                put(Operand::IndexApe, &[cfg.index_ratio, cfg.index_head_dim], Forms::Bf16);
                put(Operand::IndexKNorm, &[cfg.index_head_dim], Forms::Bf16);
                put(Operand::IndexKNormBias, &[cfg.index_head_dim], Forms::Bf16);
                put(Operand::IndexWeights, &[cfg.index_heads, h], Forms::Bf16);
            }
        }

        let inter = if cfg.is_moe(layer) {
            put(Operand::Router, &[cfg.experts, h], Forms::Bf16);
            put(Operand::RouterBias, &[cfg.experts], Forms::F32);
            cfg.shared_intermediate
        } else {
            cfg.dense_intermediate
        };
        put(Operand::Gate, &[inter, h], Forms::Core);
        put(Operand::Up, &[inter, h], Forms::Core);
        put(Operand::Down, &[h, inter], Forms::Core);

        if cfg.is_moe(layer) {
            for expert in 0..cfg.experts {
                for (op, leaf) in EXPERT {
                    let shape = if op == Operand::Down {
                        [h, cfg.moe_intermediate]
                    } else {
                        [2 * cfg.moe_intermediate, h]
                    };
                    add(
                        expert_leaf(layer, expert, leaf),
                        Role::Expert { layer, expert, operand: op },
                        &shape,
                        Forms::Expert,
                    );
                }
            }
        }
    }

    for (name, shape) in vision_tensor_shapes() {
        let forms = if is_decoded_vision_matrix(&name) {
            Forms::DecodedBf16
        } else {
            Forms::Bf16
        };
        add(name, Role::Vision, &shape, forms);
    }
    out
}

/// Every tensor of the vendor's checkpoint, the scales aside. FP8 are KDA `q`, `k`, `v`, `f`, `g` and `o`, MLA `q_a`, `q_b`,
/// `kv_a` and `dense`, and every FFN and expert. The rest is as a package leaves it.
pub(super) fn official(cfg: &Ling33Config) -> BTreeMap<String, Expected> {
    let mut out = BTreeMap::new();
    for (name, Expected { role, shape, forms }) in expected(cfg) {
        match (role, forms) {
            (Role::Expert { layer, expert, operand }, _) => {
                let [n, k] = shape[..] else { unreachable!("{name} is a matrix") };
                let matrices: &[(Operand, [usize; 2])] = if operand == Operand::GateUp {
                    &[(Operand::Gate, [n / 2, k]), (Operand::Up, [n / 2, k])]
                } else {
                    &[(operand, [n, k])]
                };
                for &(operand, shape) in matrices {
                    let leaf = leaf(&FFN, operand).expect("an FFN matrix");
                    out.insert(
                        expert_leaf(layer, expert, leaf),
                        Expected { role: Role::Expert { layer, expert, operand }, shape: shape.into(), forms: Forms::Fp8 },
                    );
                }
            }
            (Role::Layer { .. }, Forms::Core) | (Role::Layer { operand: Operand::F | Operand::G | Operand::KvA, .. }, _) => {
                out.insert(name, Expected { role, shape, forms: Forms::Fp8 });
            }
            (_, forms) => {
                let forms = if forms == Forms::F32 { forms } else { Forms::Bf16 };
                out.insert(name, Expected { role, shape, forms });
            }
        }
    }
    out
}

/// How two cards share the dense matrix `stem` that a FITQ or FP8 program runs. `None` for any other tensor.
///
/// Under `AttentionPlacement::Layers` (Ling-3.3's TP2 layout), KDA heads and dense/shared FFNs split
/// (`Output`/`Input`), while each Sparse MLA layer lives whole on its owning card (`CoreSplit::Whole`).
pub fn core_split(stem: &str, attention: AttentionPlacement) -> Option<CoreSplit> {
    let whole_mla = attention == AttentionPlacement::Layers;
    match role_by_name(&format!("{stem}.weight"))? {
        Role::Head => Some(CoreSplit::Whole),
        Role::Layer { operand, .. } => match operand {
            Operand::Q | Operand::K | Operand::V | Operand::Gate | Operand::Up => Some(CoreSplit::Output),
            Operand::Down => Some(CoreSplit::Input),
            Operand::O => {
                if stem.ends_with(".dense") && whole_mla {
                    Some(CoreSplit::Whole)
                } else {
                    Some(CoreSplit::Input)
                }
            }
            Operand::QA => Some(CoreSplit::Whole),
            Operand::QB => Some(if whole_mla { CoreSplit::Whole } else { CoreSplit::Output }),
            _ => None,
        },
        _ => None,
    }
}

pub(super) fn stored(name: &str, record: &Record, forms: Forms) -> Result<Stored> {
    let unencoded = if forms == Forms::F32 { DType::F32 } else { DType::Bf16 };
    Ok(match (&record.kind, forms) {
        (
            Kind::Exact,
            Forms::Bf16 | Forms::F32 | Forms::Embedding | Forms::Head | Forms::DecodedBf16 | Forms::Core,
        ) => {
            let found = &record
                .parts
                .get("data")
                .with_context(|| format!("{name}: no data"))?
                .dtype;
            ensure!(*found == unencoded, "{name}: expected {unencoded:?}, found {found:?}");
            Stored::Exact(unencoded)
        }
        (Kind::Linear { marker, .. }, Forms::Core | Forms::Head | Forms::Expert) => {
            let code = *marker as usize;
            ensure!(
                forms == Forms::Expert || (fitq_dense_code(code) && CORE_WIDTHS.contains(&core_width(code))),
                "{name}: no Ling-3.3-flash program runs a dense matrix in {}, only in fq2..fq6 and plain8",
                code_name(*marker)
            );
            Stored::Fitq { code }
        }
        (Kind::InputRotated { marker, .. }, Forms::Head) => {
            Stored::Decoded { code: *marker as usize, rot_in: 128, rot_out: 1 }
        }
        (Kind::Decoded { marker, rot_in, rot_out, .. }, Forms::DecodedBf16) => {
            Stored::Decoded { code: *marker as usize, rot_in: *rot_in, rot_out: *rot_out }
        }
        (Kind::Int8Row, Forms::Embedding) => Stored::Int8Row,
        (kind, _) => bail!("{name}: Ling-3.3-flash has no program for this tensor stored as {kind:?}"),
    })
}

impl Catalog {
    pub fn open(view: &CheckpointView) -> Result<Self> {
        let cfg = Ling33Config::from_hf(&view.config()?)?;
        match view.fitq2() {
            Some(manifest) => Self::from_manifest(cfg, manifest),
            None => Self::from_headers(cfg, &Checkpoint::open_view(view)?, false),
        }
    }

    /// [`Self::open`] for a checkpoint whose headers are read already. If they were read for one role, it has no [`Self::part`]
    /// of the tensors that the index lists and the role left out.
    pub fn of(checkpoint: &Checkpoint) -> Result<Self> {
        let cfg = Ling33Config::from_hf(&checkpoint.config)?;
        match checkpoint.view.as_ref().and_then(CheckpointView::fitq2) {
            Some(manifest) => Self::from_manifest(cfg, manifest),
            None => Self::from_headers(cfg, checkpoint, true),
        }
    }

    /// The vendor's checkpoint of a smaller model, which its configuration would refuse.
    #[cfg(any(test, feature = "test-support"))]
    pub fn small(cfg: Ling33Config, view: &CheckpointView) -> Result<Self> {
        Self::from_headers(cfg, &Checkpoint::open_view(view)?, false)
    }

    /// The vendor's checkpoint. Its headers have to hold exactly the tensors of [`official`], with one scale per block.
    /// `partial`: a tensor that only the index has is taken as expected.
    fn from_headers(cfg: Ling33Config, checkpoint: &Checkpoint, partial: bool) -> Result<Self> {
        let (mut tensors, mut parts, mut unread) = (BTreeMap::new(), BTreeMap::new(), BTreeSet::new());
        let mut take = |name: &str, dtype: DType, shape: &[usize]| -> Result<()> {
            let Ok(at) = checkpoint.tensors.binary_search_by(|tensor| tensor.meta.name.as_str().cmp(name)) else {
                if let Some(why) = checkpoint.unavailable_tensor(name) { bail!("{why}"); }
                ensure!(partial && checkpoint.weight_map.contains_key(name), "the checkpoint lacks {name}");
                unread.insert(name.to_owned());
                return Ok(());
            };
            let tensor = &checkpoint.tensors[at];
            ensure!(tensor.meta.dtype == dtype, "{name}: expected {dtype:?}, found {:?}", tensor.meta.dtype);
            ensure!(tensor.meta.shape == shape, "{name}: expected {shape:?}, found {:?}", tensor.meta.shape);
            let part = PhysicalPart {
                shard: tensor.shard.clone(),
                tensor_name: name.into(),
                byte_offset: tensor.meta.byte_offset,
                byte_length: tensor.meta.byte_length,
            };
            parts.insert(name.to_owned(), part);
            Ok(())
        };
        for (name, Expected { role, shape, forms }) in official(&cfg) {
            let stored = match forms {
                Forms::Fp8 => {
                    take(&name, DType::F8E4M3, &shape)?;
                    take(&scale_name(&name), DType::F32, &scale_shape(&shape))?;
                    Stored::Fp8
                }
                Forms::F32 => {
                    take(&name, DType::F32, &shape)?;
                    Stored::Exact(DType::F32)
                }
                _ => {
                    take(&name, DType::Bf16, &shape)?;
                    Stored::Exact(DType::Bf16)
                }
            };
            tensors.insert(name, Tensor { role, shape, stored });
        }
        if let Some(name) = checkpoint.tensor_names().find(|name| !parts.contains_key(*name) && !unread.contains(*name)) {
            bail!("{name} is not a tensor of Ling-3.3-flash");
        }
        Ok(Self { cfg, format: Format::Fp8, tensors, parts })
    }

    pub(super) fn from_manifest(cfg: Ling33Config, manifest: &Manifest) -> Result<Self> {
        let mut expected = expected(&cfg);
        let mut tensors = BTreeMap::new();
        for (name, record) in manifest.records.iter().filter(|(_, record)| record.kind != Kind::Signs) {
            let Expected { role, shape, forms } = expected
                .remove(name)
                .with_context(|| format!("{name} is not a tensor of Ling-3.3-flash"))?;
            ensure!(record.shape == shape, "{name}: expected {shape:?}, found {:?}", record.shape);
            tensors.insert(name.clone(), Tensor { role, shape, stored: stored(name, record, forms)? });
        }
        if let Some(name) = expected.keys().next() {
            bail!("the package lacks {name} ({} tensors missing)", expected.len());
        }
        Ok(Self { cfg, format: Format::Fitq2, tensors, parts: BTreeMap::new() })
    }

    /// Where the checkpoint has the bytes of an unencoded or FP8 tensor, or of the scales of an FP8 matrix.
    pub fn part(&self, view: &CheckpointView, name: &str) -> Result<PhysicalPart> {
        match view.fitq2() {
            Some(manifest) => {
                let record = manifest
                    .records
                    .get(name)
                    .with_context(|| format!("{name}: exact tensor missing from FITQ 2.0 manifest"))?;
                PhysicalPart::from_record(record, "data")
            }
            None => self.parts.get(name).cloned().with_context(|| format!("{name} is not a tensor of the checkpoint")),
        }
    }

    /// [`Self::part`] and the type of a tensor of the vendor's checkpoint.
    pub fn header(&self, name: &str) -> Option<(PhysicalPart, DType)> {
        let part = self.parts.get(name)?.clone();
        Some((part, match self.tensors.get(name).map(|tensor| &tensor.stored) {
            Some(Stored::Exact(dtype)) => dtype.clone(),
            Some(_) => DType::F8E4M3,
            // The scales of an FP8 matrix.
            None => DType::F32,
        }))
    }

    pub fn get(&self, name: &str) -> Result<&Tensor> {
        self.tensors
            .get(name)
            .with_context(|| format!("{name} is not a tensor of Ling-3.3-flash"))
    }

    pub fn layer(&self, layer: usize, operand: Operand) -> Result<&Tensor> {
        self.get(&layer_tensor(&self.cfg, layer, operand))
    }

    pub fn expert(&self, layer: usize, expert: usize, operand: Operand) -> Result<&Tensor> {
        self.get(&expert_tensor(layer, expert, operand)?)
    }

    /// The tensors of the bundled vision tower (`model.visual.*` and `linear_proj.*`), by full name.
    pub fn vision(&self) -> impl Iterator<Item = (&str, &Tensor)> {
        self.tensors
            .iter()
            .filter(|(_, t)| t.role == Role::Vision)
            .map(|(name, t)| (name.as_str(), t))
    }

    /// Every record's logical shape (`BTreeMap<String, Vec<usize>>`).
    pub fn dense_shapes(&self) -> BTreeMap<String, Vec<usize>> {
        self.tensors
            .iter()
            .map(|(name, tensor)| (name.clone(), tensor.shape.clone()))
            .collect()
    }

    /// Refuse what `cards` cards can't run. Two cards split the inputs of KDA `o_proj` and FFN `down_proj`,
    /// and only FITQ and FP8 programs split inputs; MLA `dense` in BF16 is also refused on two cards to match T7's
    /// dense contract.
    pub fn check_cards(&self, cards: usize) -> Result<()> {
        ensure!(matches!(cards, 1 | 2), "Ling-3.3-flash runs on 1 or 2 cards, not on {cards}");
        if cards == 2 {
            for layer in 0..self.cfg.layers {
                for operand in [Operand::O, Operand::Down] {
                    let name = layer_tensor(&self.cfg, layer, operand);
                    ensure!(
                        self.get(&name)?.stored != Stored::Exact(DType::Bf16),
                        "{name}: no Ling-3.3-flash program splits this matrix between two cards in BF16; \
                         it must be in fq2..fq6 or plain8, or the model must run on one card"
                    );
                }
            }
        }
        Ok(())
    }

    /// What one card holds of each encoded dense matrix, by stem, when `ranks` cards share the model.
    pub fn dense_slices(
        &self,
        view: &CheckpointView,
        ranks: usize,
        attention: AttentionPlacement,
    ) -> Result<BTreeMap<String, DenseSlice>> {
        self.check_cards(ranks)?;
        dense_slices(view, ranks, &self.dense_shapes(), CORE_WIDTHS, |stem| {
            core_split(stem, attention)
        })
    }

    /// Where card `rank` of `ranks` reads its part of each encoded dense matrix from.
    pub fn dense_staging(
        &self,
        view: &CheckpointView,
        rank: usize,
        ranks: usize,
        attention: AttentionPlacement,
    ) -> Result<Vec<DenseProjectionStaging>> {
        self.check_cards(ranks)?;
        plan_dense_staging(view, &self.dense_shapes(), CORE_WIDTHS, rank, ranks, |stem| {
            core_split(stem, attention).map(|split| if ranks == 1 { CoreSplit::Whole } else { split })
        })
    }

    /// The FITQ 2.0 slot class programs (`L`/`M`/`H`/`X`) that decode every routed expert layer.
    pub fn routed_programs(&self, view: &CheckpointView) -> Result<Fitq2RoutedPrograms> {
        let codes = fitq2_layer_codes(view)?;
        Fitq2RoutedPrograms::slots(codes.iter().map(|(layer, codes)| (layer.clone(), codes)), true)
    }

    /// Peak host staging bytes required by [`Bf16Rows`] across the named decoded matrices (`names`).
    /// Matrices are decoded sequentially on host during load, so the maximum over `names` bounds peak RAM.
    pub fn decoded_host_bytes<'a>(
        &self,
        view: &CheckpointView,
        names: impl IntoIterator<Item = &'a str>,
    ) -> Result<usize> {
        let mut peak = 0usize;
        for name in names {
            let tensor = self.get(name)?;
            if !tensor.stored.is_decoded() {
                continue;
            }
            let record = view
                .fitq2()
                .context("Ling-3.3-flash needs a FITQ 2.0 manifest")?
                .records
                .get(name)
                .with_context(|| format!("missing FITQ 2.0 record {name}"))?;
            let &[rows, cols] = tensor.shape.as_slice() else {
                bail!("{name}: decoded tensor is not a 2D matrix ({:?})", tensor.shape);
            };
            peak = peak.max(Bf16Rows::host_bytes(&record.kind, [rows, cols])?);
        }
        Ok(peak)
    }
}
