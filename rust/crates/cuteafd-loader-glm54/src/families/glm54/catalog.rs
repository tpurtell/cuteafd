//! Every tensor of a GLM-5.4 FITQ 2.0 package, by name: what it is, its shape and how it is stored.
//!
//! [`Catalog::open`] checks the manifest against `config.json`. A tensor that is missing, unknown or stored in a
//! form without a program is an error that names it. The placement, the engine, the experts and the vision tower take their
//! tensors from here; layers are physical ones throughout.
use super::GlmLoopConfig;
use anyhow::{bail, ensure, Context, Result};
use cuteafd_core::DType;
use cuteafd_loader_io::formats::exl3_storage::{core_width, fitq_dense_code, FITQ_DENSE_WIDTHS};
use cuteafd_loader_io::formats::fitq2::{Bf16Rows, Kind, Manifest, Record};
use cuteafd_loader_io::media::vision_contracts::glm::GLM54;
use cuteafd_loader_placement::formats::fitq2::{
    dense_slices, fitq2_layer_codes, plan_dense_staging, DenseProjectionStaging, DenseSlice, Fitq2RoutedPrograms,
};
use cuteafd_loader_placement::formats::trellis_core::CoreSplit;
use cuteafd_loader_placement::placement::AttentionPlacement;
use cuteafd_loader_placement::plan::checkpoint::CheckpointView;
use cuteafd_loader_plan::plan::fitq2::code_name;
use std::collections::BTreeMap;

pub const LAYERS: &str = "model.language_model.layers.";
pub const EMBEDDING: &str = "model.language_model.embed_tokens.weight";
pub const FINAL_NORM: &str = "model.language_model.norm.weight";
pub const HEAD: &str = "lm_head.weight";
pub const VISION: &str = "model.visual.";

/// Program widths (`core_width`) of the dense matrices: `fq0p5` through `fq6` and `plain8`.
pub const CORE_WIDTHS: &[usize] = FITQ_DENSE_WIDTHS;

/// One tensor of a layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Operand {
    InputNorm,
    PostAttentionNorm,
    QA,
    QANorm,
    QB,
    KvA,
    KvANorm,
    KvB,
    O,
    IndexQ,
    IndexK,
    IndexKNorm,
    IndexKNormBias,
    IndexWeights,
    Router,
    RouterBias,
    /// `gate`, `up` and `down` of the dense MLP, of the shared expert, or of one routed expert.
    Gate,
    Up,
    Down,
    /// The built-in drafter only: the norms of its two inputs, their projection and the norm before the head.
    DraftEmbeddingNorm,
    DraftHiddenNorm,
    DraftInput,
    DraftHeadNorm,
}

/// What a tensor is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Role {
    Embedding,
    FinalNorm,
    Head,
    LoopGate { cycle: usize },
    LoopGateBias { cycle: usize },
    /// Layers from `GlmLoopConfig::layers` on are the built-in drafter.
    Layer { layer: usize, operand: Operand },
    Expert { layer: usize, expert: usize, operand: Operand },
    Vision,
}

/// How the package stores a tensor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Stored {
    /// Unencoded: FP32 for the router bias, BF16 for all others.
    Exact(DType),
    /// Encoded in `code`, by its program marker (`fq6` is 1046). The programs read it as it is.
    Fitq { code: usize },
    /// 8 bits per value and one scale per row: the embedding, which the host decodes to BF16 rows.
    Int8Row,
    /// Encoded in FITQ without a native device kernel (`lm_head.weight` with `rot_out=1`, `kv_a`
    /// with `rot_out=64`, or 2D vision matrices with `rot_out=1`): decoded to BF16 rows at load.
    Decoded { code: usize, rot_in: usize, rot_out: usize },
}

impl Stored {
    /// Whether the host/push loader decodes this tensor to BF16 rows at load.
    pub fn is_decoded(&self) -> bool {
        matches!(self, Self::Int8Row | Self::Decoded { .. })
    }

    /// Device-resident element dtype when not stored as native FITQ tiles.
    pub fn device_dtype(&self) -> Option<DType> {
        match self {
            Self::Exact(dtype) => Some(dtype.clone()),
            Self::Int8Row | Self::Decoded { .. } => Some(DType::Bf16),
            Self::Fitq { .. } => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tensor {
    pub role: Role,
    pub shape: Vec<usize>,
    pub stored: Stored,
}

#[derive(Debug, Clone)]
pub struct Catalog {
    pub cfg: GlmLoopConfig,
    /// By manifest record, which has the name of the official 16-bit checkpoint, `.weight` included.
    pub tensors: BTreeMap<String, Tensor>,
}

/// The forms the programs take a tensor in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Forms {
    /// BF16 only.
    Bf16,
    F32,
    /// BF16 or `int8row`.
    Embedding,
    /// BF16, FITQ `rot_out=128`, or input-rotated FITQ (`rot_in=128, rot_out=1`, decoded to BF16).
    Head,
    /// BF16, or FITQ `Kind::Decoded` (decoded to BF16 at load via `Bf16Rows`).
    DecodedBf16,
    /// FITQ, or left in BF16.
    Core,
    /// FITQ only.
    Expert,
}

/// A tensor that `config.json` calls for.
pub(super) struct Expected {
    pub role: Role,
    pub shape: Vec<usize>,
    pub forms: Forms,
}

/// A layer's tensors by name, but for the matrices of [`FFN`].
pub(super) const LAYER: [(Operand, &str); 20] = [
    (Operand::InputNorm, "input_layernorm.weight"),
    (Operand::PostAttentionNorm, "post_attention_layernorm.weight"),
    (Operand::QA, "self_attn.q_a_proj.weight"),
    (Operand::QANorm, "self_attn.q_a_layernorm.weight"),
    (Operand::QB, "self_attn.q_b_proj.weight"),
    (Operand::KvA, "self_attn.kv_a_proj_with_mqa.weight"),
    (Operand::KvANorm, "self_attn.kv_a_layernorm.weight"),
    (Operand::KvB, "self_attn.kv_b_proj.weight"),
    (Operand::O, "self_attn.o_proj.weight"),
    (Operand::IndexQ, "self_attn.indexer.wq_b.weight"),
    (Operand::IndexK, "self_attn.indexer.wk.weight"),
    (Operand::IndexKNorm, "self_attn.indexer.k_norm.weight"),
    (Operand::IndexKNormBias, "self_attn.indexer.k_norm.bias"),
    (Operand::IndexWeights, "self_attn.indexer.weights_proj.weight"),
    (Operand::Router, "mlp.gate.weight"),
    (Operand::RouterBias, "mlp.gate.e_score_correction_bias"),
    (Operand::DraftEmbeddingNorm, "enorm.weight"),
    (Operand::DraftHiddenNorm, "hnorm.weight"),
    (Operand::DraftInput, "eh_proj.weight"),
    (Operand::DraftHeadNorm, "shared_head.norm.weight"),
];

/// The matrices of a dense MLP, the shared expert or a routed expert.
pub(super) const FFN: [(Operand, &str); 3] =
    [(Operand::Gate, "gate_proj.weight"), (Operand::Up, "up_proj.weight"), (Operand::Down, "down_proj.weight")];

fn leaf(table: &[(Operand, &'static str)], operand: Operand) -> Option<&'static str> {
    table.iter().find(|(o, _)| *o == operand).map(|(_, leaf)| *leaf)
}

fn operand(table: &[(Operand, &str)], leaf: &str) -> Option<Operand> {
    table.iter().find(|(_, l)| *l == leaf).map(|(operand, _)| *operand)
}

/// The name of a layer's tensor.
pub fn layer_tensor(cfg: &GlmLoopConfig, layer: usize, operand: Operand) -> String {
    match leaf(&FFN, operand) {
        Some(leaf) if cfg.is_moe(layer) => format!("{LAYERS}{layer}.mlp.shared_experts.{leaf}"),
        Some(leaf) => format!("{LAYERS}{layer}.mlp.{leaf}"),
        None => format!("{LAYERS}{layer}.{}", leaf(&LAYER, operand).expect("every operand has a name")),
    }
}

fn expert_leaf(layer: usize, expert: usize, leaf: &str) -> String {
    format!("{LAYERS}{layer}.mlp.experts.{expert}.{leaf}")
}

/// The name of a routed expert's matrix. It has `Gate`, `Up` and `Down`; any other operand is an error.
pub fn expert_tensor(layer: usize, expert: usize, operand: Operand) -> Result<String> {
    let leaf = leaf(&FFN, operand).with_context(|| format!("a routed expert has no {operand:?}, only Gate, Up and Down"))?;
    Ok(expert_leaf(layer, expert, leaf))
}

/// What `name` is, from the name alone.
pub fn role(name: &str) -> Option<Role> {
    if name.starts_with(VISION) { return Some(Role::Vision); }
    if let Some(gate) = name.strip_prefix("loop_region_gate_1_") {
        let (cycle, leaf) = gate.split_once('.')?;
        let cycle = cycle.parse().ok()?;
        return match leaf {
            "weight" => Some(Role::LoopGate { cycle }),
            "bias" => Some(Role::LoopGateBias { cycle }),
            _ => None,
        };
    }
    match name {
        EMBEDDING => return Some(Role::Embedding),
        FINAL_NORM => return Some(Role::FinalNorm),
        HEAD => return Some(Role::Head),
        _ => {}
    }
    let (layer, leaf) = name.strip_prefix(LAYERS)?.split_once('.')?;
    let layer = layer.parse().ok()?;
    if let Some(rest) = leaf.strip_prefix("mlp.experts.") {
        let (expert, leaf) = rest.split_once('.')?;
        return Some(Role::Expert { layer, expert: expert.parse().ok()?, operand: operand(&FFN, leaf)? });
    }
    let operand = operand(&LAYER, leaf).or_else(|| {
        operand(&FFN, leaf.strip_prefix("mlp.shared_experts.").or_else(|| leaf.strip_prefix("mlp."))?)
    })?;
    Some(Role::Layer { layer, operand })
}

/// Every tensor `config.json` calls for.
pub(super) fn expected(cfg: &GlmLoopConfig) -> BTreeMap<String, Expected> {
    let mut out = BTreeMap::new();
    let mut add = |name: String, role, shape: &[usize], forms| {
        out.insert(name, Expected { role, shape: shape.to_vec(), forms });
    };
    let (h, vocab) = (cfg.hidden, cfg.vocab_size);
    add(EMBEDDING.into(), Role::Embedding, &[vocab, h], Forms::Embedding);
    add(FINAL_NORM.into(), Role::FinalNorm, &[h], Forms::Bf16);
    add(HEAD.into(), Role::Head, &[vocab, h], Forms::Head);
    for cycle in 0..cfg.loops.cycles {
        add(format!("loop_region_gate_1_{cycle}.weight"), Role::LoopGate { cycle }, &[1, h], Forms::Bf16);
        add(format!("loop_region_gate_1_{cycle}.bias"), Role::LoopGateBias { cycle }, &[1], Forms::Bf16);
    }
    for layer in 0..cfg.layers + cfg.mtp_layers {
        let draft = layer >= cfg.layers;
        let mut put = |operand, shape: &[usize], forms| {
            add(layer_tensor(cfg, layer, operand), Role::Layer { layer, operand }, shape, forms);
        };
        put(Operand::InputNorm, &[h], Forms::Bf16);
        put(Operand::PostAttentionNorm, &[h], Forms::Bf16);
        put(Operand::QA, &[cfg.q_lora_rank, h], Forms::Core);
        put(Operand::QANorm, &[cfg.q_lora_rank], Forms::Bf16);
        put(Operand::QB, &[cfg.heads * (cfg.qk_nope_head_dim + cfg.qk_rope_head_dim), cfg.q_lora_rank], Forms::Core);
        // 576 outputs are no multiple of 128: exact BF16 (under --protect auto) or rot_out=64 decoded to BF16.
        put(Operand::KvA, &[cfg.kv_lora_rank + cfg.qk_rope_head_dim, h], Forms::DecodedBf16);
        put(Operand::KvANorm, &[cfg.kv_lora_rank], Forms::Bf16);
        // Absorbed into the attention's key and value parts at load, from BF16. Unused MTP may be FITQ-encoded.
        put(Operand::KvB, &[cfg.heads * (cfg.qk_nope_head_dim + cfg.v_head_dim), cfg.kv_lora_rank],
            if draft { Forms::Core } else { Forms::Bf16 });
        put(Operand::O, &[h, cfg.heads * cfg.v_head_dim], Forms::Core);
        if draft || cfg.indexer[layer] {
            let idx_linear = if draft { Forms::Core } else { Forms::Bf16 };
            put(Operand::IndexQ, &[cfg.index_heads * cfg.index_head_dim, cfg.q_lora_rank], idx_linear);
            put(Operand::IndexK, &[cfg.index_head_dim, h], idx_linear);
            put(Operand::IndexKNorm, &[cfg.index_head_dim], Forms::Bf16);
            put(Operand::IndexKNormBias, &[cfg.index_head_dim], Forms::Bf16);
            put(Operand::IndexWeights, &[cfg.index_heads, h], Forms::Bf16);
        }
        let inter = if cfg.is_moe(layer) {
            put(Operand::Router, &[cfg.experts, h], Forms::Bf16);
            put(Operand::RouterBias, &[cfg.experts], Forms::F32);
            cfg.moe_intermediate * cfg.shared_experts
        } else {
            cfg.dense_intermediate
        };
        put(Operand::Gate, &[inter, h], Forms::Core);
        put(Operand::Up, &[inter, h], Forms::Core);
        put(Operand::Down, &[h, inter], Forms::Core);
        if draft {
            put(Operand::DraftEmbeddingNorm, &[h], Forms::Bf16);
            put(Operand::DraftHiddenNorm, &[h], Forms::Bf16);
            put(Operand::DraftInput, &[h, 2 * h], Forms::Core);
            put(Operand::DraftHeadNorm, &[h], Forms::Bf16);
        }
        if !cfg.is_moe(layer) { continue; }
        for expert in 0..cfg.experts {
            for (operand, leaf) in FFN {
                let shape = if operand == Operand::Down { [h, cfg.moe_intermediate] } else { [cfg.moe_intermediate, h] };
                add(expert_leaf(layer, expert, leaf), Role::Expert { layer, expert, operand }, &shape, Forms::Expert);
            }
        }
    }
    for (name, shape) in GLM54.tensors() {
        let full = format!("{VISION}{name}");
        let forms = if GLM54.is_decoded_matrix(&full) { Forms::DecodedBf16 } else { Forms::Bf16 };
        add(full, Role::Vision, &shape, forms);
    }
    out
}

/// How two cards share the dense matrix `stem`, as in GLM-5.3. `None` for a tensor that no FITQ program runs.
pub fn core_split(stem: &str, attention: AttentionPlacement) -> Option<CoreSplit> {
    let whole = attention == AttentionPlacement::Layers;
    match role(&format!("{stem}.weight"))? {
        Role::Head => Some(CoreSplit::Whole),
        Role::Layer { operand, .. } => match operand {
            Operand::QA => Some(CoreSplit::Whole),
            Operand::QB | Operand::O if whole => Some(CoreSplit::Whole),
            Operand::QB | Operand::Gate | Operand::Up => Some(CoreSplit::Output),
            Operand::O | Operand::Down => Some(CoreSplit::Input),
            _ => None,
        },
        _ => None,
    }
}

pub(super) fn stored(name: &str, record: &Record, forms: Forms) -> Result<Stored> {
    let unencoded = if forms == Forms::F32 { DType::F32 } else { DType::Bf16 };
    Ok(match (&record.kind, forms) {
        (Kind::Exact, Forms::Bf16 | Forms::F32 | Forms::Embedding | Forms::Head | Forms::DecodedBf16 | Forms::Core) => {
            let found = &record.parts.get("data").with_context(|| format!("{name}: no data"))?.dtype;
            ensure!(*found == unencoded, "{name}: expected {unencoded:?}, found {found:?}");
            Stored::Exact(unencoded)
        }
        (Kind::Linear { marker, .. }, Forms::Core | Forms::Head | Forms::Expert) => {
            let code = *marker as usize;
            ensure!(forms == Forms::Expert || fitq_dense_code(code) && CORE_WIDTHS.contains(&core_width(code)),
                "{name}: no GLM-5.4 program runs a dense matrix in {} (only fq0p5 to fq6 and plain8)", code_name(*marker));
            Stored::Fitq { code }
        }
        (Kind::InputRotated { marker, .. }, Forms::Head) => {
            let code = *marker as usize;
            ensure!(fitq_dense_code(code),
                "{name}: no GLM-5.4 decoder handles input-rotated head in {}", code_name(*marker));
            Stored::Decoded { code, rot_in: 128, rot_out: 1 }
        }
        (Kind::Decoded { marker, rot_in, rot_out, .. }, Forms::DecodedBf16) => {
            let code = *marker as usize;
            ensure!(fitq_dense_code(code),
                "{name}: no GLM-5.4 decoder handles decoded tensor in {}", code_name(*marker));
            Stored::Decoded { code, rot_in: *rot_in, rot_out: *rot_out }
        }
        (Kind::Int8Row, Forms::Embedding) => Stored::Int8Row,
        (kind, _) => bail!("{name}: GLM-5.4 has no program for this tensor stored as {kind:?}"),
    })
}

impl Catalog {
    pub fn open(view: &CheckpointView) -> Result<Self> {
        let cfg = GlmLoopConfig::from_hf(&view.config()?)?;
        Self::from_manifest(cfg, view.fitq2().context("GLM-5.4 needs a FITQ 2.0 manifest")?)
    }

    pub(super) fn from_manifest(cfg: GlmLoopConfig, manifest: &Manifest) -> Result<Self> {
        let mut expected = expected(&cfg);
        let mut tensors = BTreeMap::new();
        for (name, record) in manifest.records.iter().filter(|(_, record)| record.kind != Kind::Signs) {
            let Expected { role, shape, forms } = expected.remove(name)
                .with_context(|| format!("{name} is not a tensor of GLM-5.4"))?;
            ensure!(record.shape == shape, "{name}: expected {shape:?}, found {:?}", record.shape);
            tensors.insert(name.clone(), Tensor { role, shape, stored: stored(name, record, forms)? });
        }
        if let Some(name) = expected.keys().next() {
            bail!("the package lacks {name} ({} tensors missing)", expected.len());
        }
        Ok(Self { cfg, tensors })
    }

    pub fn get(&self, name: &str) -> Result<&Tensor> {
        self.tensors.get(name).with_context(|| format!("{name} is not a tensor of GLM-5.4"))
    }

    pub fn layer(&self, layer: usize, operand: Operand) -> Result<&Tensor> {
        self.get(&layer_tensor(&self.cfg, layer, operand))
    }

    pub fn expert(&self, layer: usize, expert: usize, operand: Operand) -> Result<&Tensor> {
        self.get(&expert_tensor(layer, expert, operand)?)
    }

    /// The tensors of the vision tower, by full name.
    pub fn vision(&self) -> impl Iterator<Item = (&str, &Tensor)> {
        self.tensors.iter().filter(|(_, t)| t.role == Role::Vision).map(|(name, t)| (name.as_str(), t))
    }
    /// Refuse invalid card counts. Both one and two cards run FITQ and BF16 dense matrices
    /// (on two cards, `o_proj` and `down_proj` split along input columns K).
    pub fn check_cards(&self, cards: usize) -> Result<()> {
        ensure!(matches!(cards, 1 | 2), "GLM-5.4 runs on 1 or 2 cards, not on {cards}");
        Ok(())
    }

    /// Peak host staging bytes required by [`Bf16Rows`] across the named decoded matrices (`names`).
    /// Matrices are decoded sequentially on host during load, so the maximum over `names` bounds peak RAM.
    pub fn decoded_host_bytes<'a>(
        &self,
        view: &CheckpointView,
        names: impl IntoIterator<Item = &'a str>,
    ) -> Result<usize> {
        let manifest = view.fitq2().context("GLM-5.4 needs a FITQ 2.0 manifest")?;
        let mut peak = 0usize;
        for name in names {
            let tensor = self.get(name)?;
            if !tensor.stored.is_decoded() {
                continue;
            }
            let record = manifest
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

    fn dense_shapes(&self) -> BTreeMap<String, Vec<usize>> {
        self.tensors.iter().map(|(name, tensor)| (name.clone(), tensor.shape.clone())).collect()
    }

    /// What one card holds of each encoded dense matrix, by stem, when `ranks` cards share the model. The drafter is
    /// left out, and so are the experts.
    pub fn dense_slices(&self, view: &CheckpointView, ranks: usize, attention: AttentionPlacement)
        -> Result<BTreeMap<String, DenseSlice>> {
        self.check_cards(ranks)?;
        dense_slices(view, ranks, &self.dense_shapes(), CORE_WIDTHS, |stem| core_split(stem, attention))
    }

    /// Where card `rank` of `ranks` reads its part of each encoded dense matrix from.
    /// The order of a matrix's blocks follows the side that is split. One card splits nothing, and the programs of a whole matrix
    /// read the order of its outputs.
    pub fn dense_staging(&self, view: &CheckpointView, rank: usize, ranks: usize, attention: AttentionPlacement)
        -> Result<Vec<DenseProjectionStaging>> {
        self.check_cards(ranks)?;
        plan_dense_staging(view, &self.dense_shapes(), CORE_WIDTHS, rank, ranks,
            |stem| core_split(stem, attention).map(|split| if ranks == 1 { CoreSplit::Whole } else { split }))
    }

    /// The slot programs that decode every expert. `Fitq2RoutedPrograms::for_family` says whether they are exported.
    pub fn routed_programs(&self, view: &CheckpointView) -> Result<Fitq2RoutedPrograms> {
        let codes = fitq2_layer_codes(view)?;
        Fitq2RoutedPrograms::slots(codes.iter().map(|(layer, codes)| (layer.clone(), codes)), true)
    }
}

/// The prefix of a layer's experts, as `plan_routed_layer_staging_abi` takes it.
pub fn routed_prefix(layer: usize) -> String {
    format!("{LAYERS}{layer}.mlp")
}
