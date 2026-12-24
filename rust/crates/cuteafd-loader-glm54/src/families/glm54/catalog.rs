//! Every tensor of a GLM-5.4 FITQ 2.0 package, by name: what it is, its shape and how it is stored.
//!
//! [`Catalog::open`] checks the manifest against `config.json`. A tensor that is missing, unknown or stored in a
//! form without a program is an error that names it. The placement, the engine, the experts and the vision tower take their
//! tensors from here; layers are physical ones throughout.
use super::GlmLoopConfig;
use anyhow::{bail, ensure, Context, Result};
use cuteafd_core::DType;
use cuteafd_loader_io::formats::fitq2::{Kind, Manifest, Record};
use cuteafd_loader_placement::plan::checkpoint::CheckpointView;
use std::collections::BTreeMap;

pub const LAYERS: &str = "model.language_model.layers.";
pub const EMBEDDING: &str = "model.language_model.embed_tokens.weight";
pub const FINAL_NORM: &str = "model.language_model.norm.weight";
pub const HEAD: &str = "lm_head.weight";
pub const VISION: &str = "model.visual.";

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
const LAYER: [(Operand, &str); 20] = [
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
const FFN: [(Operand, &str); 3] =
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

/// The name of a routed expert's matrix: `operand` is `Gate`, `Up` or `Down`.
pub fn expert_tensor(layer: usize, expert: usize, operand: Operand) -> String {
    format!("{LAYERS}{layer}.mlp.experts.{expert}.{}", leaf(&FFN, operand).expect("a matrix of an expert"))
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

/// The vision tower, by name without [`VISION`].
fn vision_tensors(cfg: &GlmLoopConfig) -> Vec<(String, Vec<usize>)> {
    let v = &cfg.vision;
    let (h, i, out, proj, head) = (v.hidden, v.intermediate, v.out_hidden, v.projection_intermediate, v.hidden / v.heads);
    let mut tensors = vec![
        ("patch_embed.proj.weight".to_owned(), vec![h, v.in_channels, v.temporal_patch, v.patch, v.patch]),
        ("patch_embed.proj.bias".into(), vec![h]),
    ];
    for block in 0..v.depth {
        for (name, shape) in [
            ("attn.qkv.weight", vec![3 * h, h]), ("attn.qkv.bias", vec![3 * h]),
            ("attn.proj.weight", vec![h, h]), ("attn.proj.bias", vec![h]),
            ("attn.q_norm.weight", vec![head]), ("attn.k_norm.weight", vec![head]),
            ("mlp.gate_proj.weight", vec![i, h]), ("mlp.gate_proj.bias", vec![i]),
            ("mlp.up_proj.weight", vec![i, h]), ("mlp.up_proj.bias", vec![i]),
            ("mlp.down_proj.weight", vec![h, i]), ("mlp.down_proj.bias", vec![h]),
            ("norm1.weight", vec![h]), ("norm2.weight", vec![h]),
        ] {
            tensors.push((format!("blocks.{block}.{name}"), shape));
        }
    }
    for (name, shape) in [
        ("post_layernorm.weight", vec![h]),
        ("downsample.weight", vec![out, h, v.spatial_merge, v.spatial_merge]), ("downsample.bias", vec![out]),
        ("merger.proj.weight", vec![out, out]),
        ("merger.post_projection_norm.weight", vec![out]), ("merger.post_projection_norm.bias", vec![out]),
        ("merger.gate_proj.weight", vec![proj, out]), ("merger.up_proj.weight", vec![proj, out]),
        ("merger.down_proj.weight", vec![out, proj]),
    ] {
        tensors.push((name.into(), shape));
    }
    tensors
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
    add(HEAD.into(), Role::Head, &[vocab, h], Forms::Core);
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
        // FITQ takes whole blocks of 128 outputs. This one has 576, so the package keeps it in BF16.
        put(Operand::KvA, &[cfg.kv_lora_rank + cfg.qk_rope_head_dim, h], Forms::Bf16);
        put(Operand::KvANorm, &[cfg.kv_lora_rank], Forms::Bf16);
        // Absorbed into the attention's key and value parts at load, from BF16.
        put(Operand::KvB, &[cfg.heads * (cfg.qk_nope_head_dim + cfg.v_head_dim), cfg.kv_lora_rank], Forms::Bf16);
        put(Operand::O, &[h, cfg.heads * cfg.v_head_dim], Forms::Core);
        if draft || cfg.indexer[layer] {
            put(Operand::IndexQ, &[cfg.index_heads * cfg.index_head_dim, cfg.q_lora_rank], Forms::Bf16);
            put(Operand::IndexK, &[cfg.index_head_dim, h], Forms::Bf16);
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
            put(Operand::DraftInput, &[h, 2 * h], Forms::Bf16);
            put(Operand::DraftHeadNorm, &[h], Forms::Bf16);
        }
        if !cfg.is_moe(layer) { continue; }
        for expert in 0..cfg.experts {
            for (operand, shape) in [(Operand::Gate, [cfg.moe_intermediate, h]), (Operand::Up, [cfg.moe_intermediate, h]),
                (Operand::Down, [h, cfg.moe_intermediate])] {
                add(expert_tensor(layer, expert, operand), Role::Expert { layer, expert, operand }, &shape, Forms::Expert);
            }
        }
    }
    for (name, shape) in vision_tensors(cfg) {
        add(format!("{VISION}{name}"), Role::Vision, &shape, Forms::Bf16);
    }
    out
}

fn stored(name: &str, record: &Record, forms: Forms) -> Result<Stored> {
    let unencoded = if forms == Forms::F32 { DType::F32 } else { DType::Bf16 };
    Ok(match (&record.kind, forms) {
        (Kind::Exact, Forms::Bf16 | Forms::F32 | Forms::Embedding | Forms::Core) => {
            let found = &record.parts.get("data").with_context(|| format!("{name}: no data"))?.dtype;
            ensure!(*found == unencoded, "{name}: expected {unencoded:?}, found {found:?}");
            Stored::Exact(unencoded)
        }
        (Kind::Linear { marker, .. }, Forms::Core | Forms::Expert) => Stored::Fitq { code: *marker as usize },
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
        self.get(&expert_tensor(layer, expert, operand))
    }

    /// The tensors of the vision tower, by full name.
    pub fn vision(&self) -> impl Iterator<Item = (&str, &Tensor)> {
        self.tensors.iter().filter(|(_, t)| t.role == Role::Vision).map(|(name, t)| (name.as_str(), t))
    }
}
