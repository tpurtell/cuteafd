//! ERNIE 5.5 Flash tensor contract and coordinator weight ownership.
//!
//! The contract mirrors `python/reference/families/ernie55_flash/model.py`
//! (`tensor_contract`, `mtp_contract`, `flashindexer_contract`): every stored
//! tensor's logical shape and storage dtype, from `config.json` alone. Which
//! dense projections a view stores as EXL3 comes from `cuteafd-mc.json`
//! (`core_tensors`); `kv_b_proj`, embeddings, `lm_head`, routers, indexers,
//! mHC, VHA U/V and every vector stay native in all four views.
use std::collections::BTreeMap;

use cuteafd_loader_placement::formats::native_attention::Fp8Role;
use cuteafd_loader_placement::{formats::trellis_core::CoreContract, formats::trellis_core::CoreSplit};

use super::config::{Ernie55FlashConfig, LayerAttention, VHA_RANK};

/// Native storage of a contract tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Storage { Bf16, F32 }

/// One stored tensor's logical shape and native storage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    pub shape: Vec<usize>,
    pub storage: Storage,
}

pub const HEAD_STEM: &str = "lm_head";
pub const EMBED_STEM: &str = "model.embed_tokens";
pub const MTP_PREFIX: &str = "model.mtp.";
/// Opt-in FlashIndexer tensors (found by leaf name through the index): exact
/// 64-head DSA is the default, so they are never resident unless enabled.
pub const FLASHINDEXER_LEAVES: [&str; 2] = ["indexer.linear_gate", "indexer.flashindexer_bias"];

/// Every non-expert tensor by full name (`bare` names carry no `.weight`).
pub fn contract(cfg: &Ernie55FlashConfig) -> BTreeMap<String, Entry> {
    let mut out = BTreeMap::new();
    let (h, hc) = (cfg.hidden, cfg.hc_mult);
    let mut add = |stem: String, shape: Vec<usize>, storage: Storage, bare: bool| {
        out.insert(if bare { stem } else { format!("{stem}.weight") }, Entry { shape, storage });
    };
    use Storage::{Bf16, F32};
    add(EMBED_STEM.into(), vec![cfg.vocab, h], Bf16, false);
    add(HEAD_STEM.into(), vec![cfg.vocab, h], Bf16, false);
    add("model.norm".into(), vec![h], Bf16, false);
    add("model.lm_head.multimax_ranges".into(), vec![4], Bf16, true);
    add("model.lm_head.multimax_ts".into(), vec![4], Bf16, true);
    let mhc_head = |add: &mut dyn FnMut(String, Vec<usize>, Storage, bool), p: &str| {
        add(format!("{p}.hc_head_fn"), vec![hc * h, hc], F32, true);
        add(format!("{p}.hc_head_base"), vec![hc], F32, true);
        add(format!("{p}.hc_head_scale"), vec![1], F32, true);
    };
    mhc_head(&mut add, "model.mhc_contract");
    for layer in 0..cfg.layers {
        let base = format!("model.layers.{layer}");
        block(cfg, &mut add, &base, Some(cfg.attention[layer]), layer >= cfg.first_dense);
    }
    if cfg.dspark_stages() > 0 {
        let rank = cfg.dspark_markov_rank;
        add("model.mtp.feature_projection".into(), vec![h, h * cfg.dspark_stages()], Bf16, false);
        add("model.mtp.feature_norm".into(), vec![h], Bf16, false);
        mhc_head(&mut add, "model.mtp.mhc_contract");
        add("model.mtp.norm".into(), vec![h], Bf16, false);
        add("model.mtp.markov_head.markov_w1".into(), vec![rank, cfg.vocab], Bf16, false);
        add("model.mtp.markov_head.markov_w2".into(), vec![cfg.vocab, rank], Bf16, false);
        add("model.mtp.confidence_head.projection".into(), vec![1, h + rank], Bf16, false);
        for stage in 0..cfg.dspark_stages() {
            block(cfg, &mut add, &format!("model.mtp.{stage}"), None, true);
        }
    }
    out
}

/// One decoder block; `attention` is `None` for a dSpark stage (HCA without a compressor).
fn block(cfg: &Ernie55FlashConfig, add: &mut dyn FnMut(String, Vec<usize>, Storage, bool),
    base: &str, attention: Option<LayerAttention>, moe: bool) {
    use Storage::{Bf16, F32};
    let (h, hc) = (cfg.hidden, cfg.hc_mult);
    add(format!("{base}.input_layernorm"), vec![h], Bf16, false);
    add(format!("{base}.post_attention_layernorm"), vec![h], Bf16, false);
    for tag in ["self_attention_hyper_connection", "mlp_hyper_connection"] {
        let width = 2 * hc + hc * hc;
        add(format!("{base}.{tag}.mapping_proj"), vec![hc * h, width], F32, false);
        add(format!("{base}.{tag}.bias"), vec![width], F32, true);
        for alpha in ["alpha_pre", "alpha_post", "alpha_res"] {
            add(format!("{base}.{tag}.{alpha}"), vec![1], F32, true);
        }
    }
    let a = format!("{base}.self_attn");
    if attention == Some(LayerAttention::MlaDsa) {
        let (nh, ql, kvl) = (cfg.mla_heads, cfg.mla_q_lora_rank, cfg.mla_kv_lora_rank);
        let (nope, rope, vd) = (cfg.mla_qk_nope_dim, cfg.mla_qk_rope_dim, cfg.mla_v_head_dim);
        add(format!("{a}.q_a_proj"), vec![ql, h], Bf16, false);
        add(format!("{a}.q_a_layernorm"), vec![ql], Bf16, false);
        add(format!("{a}.q_b_proj"), vec![nh * (nope + rope), ql], Bf16, false);
        add(format!("{a}.kv_a_proj_with_mqa"), vec![kvl + rope, h], Bf16, false);
        add(format!("{a}.kv_a_layernorm"), vec![kvl], Bf16, false);
        add(format!("{a}.kv_b_proj"), vec![nh * (nope + vd), kvl], Bf16, false);
        add(format!("{a}.gate_proj"), vec![nh * vd, ql], Bf16, false);
        add(format!("{a}.o_proj"), vec![h, nh * vd], Bf16, false);
        add(format!("{a}.vha_postmix_U"), vec![nh, VHA_RANK], Bf16, true);
        add(format!("{a}.vha_postmix_V"), vec![nh, VHA_RANK], Bf16, true);
        add(format!("{a}.core_attention.softmax_offset"), vec![nh], Bf16, true);
        let ip = format!("{a}.core_attention.indexer");
        let (inh, ihd) = (cfg.index_heads, cfg.index_head_dim);
        add(format!("{ip}.wq_b"), vec![inh * ihd, ql], Bf16, false);
        add(format!("{ip}.wk"), vec![ihd, h], Bf16, false);
        add(format!("{ip}.k_norm"), vec![ihd], Bf16, false);
        add(format!("{ip}.k_norm.bias"), vec![ihd], Bf16, true);
        add(format!("{ip}.weights_proj"), vec![inh, h], Bf16, false);
        add(format!("{ip}.linear_gate"), vec![inh, h], Bf16, false);
        add(format!("{ip}.flashindexer_bias"), vec![inh], Bf16, true);
    } else {
        let (nh, hd, ql, og, ol) = (cfg.heads, cfg.head_dim, cfg.q_lora_rank, cfg.o_groups, cfg.o_lora_rank);
        add(format!("{a}.linear_q_down_proj"), vec![ql, h], Bf16, false);
        add(format!("{a}.q_layernorm"), vec![ql], Bf16, false);
        add(format!("{a}.linear_q_up_proj"), vec![nh * hd, ql], Bf16, false);
        add(format!("{a}.linear_kv_proj"), vec![hd, h], Bf16, false);
        add(format!("{a}.kv_layernorm"), vec![hd], Bf16, false);
        add(format!("{a}.gate_proj"), vec![og * ol, ql], Bf16, false);
        add(format!("{a}.linear_o_group_proj"), vec![og * ol, (nh / og) * hd], Bf16, true);
        add(format!("{a}.o_proj"), vec![h, og * ol], Bf16, false);
        add(format!("{a}.vha_postmix_U"), vec![nh, VHA_RANK], Bf16, true);
        add(format!("{a}.vha_postmix_V"), vec![nh, VHA_RANK], Bf16, true);
        add(format!("{a}.core_attention.attn_sink"), vec![nh], F32, true);
        if attention == Some(LayerAttention::Hca) {
            let cp = format!("{a}.core_attention.compressor");
            add(format!("{cp}.ape"), vec![super::config::HCA_RATIO as usize, hd], F32, true);
            add(format!("{cp}.linear_wkv"), vec![hd, h], Bf16, false);
            add(format!("{cp}.linear_wgate"), vec![hd, h], Bf16, false);
            add(format!("{cp}.norm"), vec![hd], Bf16, false);
        }
    }
    if moe {
        let p = format!("{base}.block_sparse_moe");
        let (ne, latent, shared) = (cfg.experts, cfg.latent, cfg.moe_intermediate * cfg.shared_experts);
        add(format!("{p}.gate"), vec![ne, h], F32, false);
        add(format!("{p}.gate.weight_1"), vec![ne, h], F32, true);
        add(format!("{p}.e_score_correction_bias"), vec![ne], F32, true);
        add(format!("{p}.gate.routed_scaling_factor_param"), vec![ne], F32, true);
        add(format!("{p}.fc1_latent_proj"), vec![latent, h], Bf16, false);
        add(format!("{p}.fc2_latent_proj"), vec![h, latent], Bf16, false);
        add(format!("{p}.latent_norm"), vec![latent], Bf16, false);
        add(format!("{p}.shared_experts.w1"), vec![shared, h], Bf16, false);
        add(format!("{p}.shared_experts.w2"), vec![h, shared], Bf16, false);
        add(format!("{p}.shared_experts.w3"), vec![shared, h], Bf16, false);
    } else {
        let i = cfg.dense_intermediate;
        add(format!("{base}.mlp.gate_proj"), vec![i, h], Bf16, false);
        add(format!("{base}.mlp.up_proj"), vec![i, h], Bf16, false);
        add(format!("{base}.mlp.down_proj"), vec![h, i], Bf16, false);
    }
}

/// The contract by operand stem (`split_stem`): a stem's `.weight` member
/// describes it, else its only member (`k_norm.bias` joins `k_norm`).
pub fn by_stem(contract: &BTreeMap<String, Entry>) -> BTreeMap<String, Entry> {
    let mut out: BTreeMap<String, Entry> = BTreeMap::new();
    for (name, entry) in contract {
        let (stem, suffix) = cuteafd_loader_placement::plan::format::split_stem(name);
        if suffix == "weight" || !out.contains_key(stem) { out.insert(stem.to_owned(), entry.clone()); }
    }
    out
}

/// The per-group stems an EXL3 compact view stores `linear_o_group_proj` as.
pub fn o_group_stems(cfg: &Ernie55FlashConfig, attention: &str) -> Vec<(String, [usize; 2])> {
    let shape = [cfg.o_lora_rank, (cfg.heads / cfg.o_groups) * cfg.head_dim];
    (0..cfg.o_groups).map(|g| (format!("{attention}.linear_o_group_proj.groups.{g}"), shape)).collect()
}

/// The stem's block/leaf after `model.layers.N.` or `model.mtp.N.` (or the whole outer name).
fn block_tail(stem: &str) -> (Option<usize>, &str) {
    for prefix in ["model.layers.", MTP_PREFIX] {
        if let Some((index, tail)) = cuteafd_loader_placement::plan::names::indexed(stem, prefix) {
            return (Some(index).filter(|_| prefix == "model.layers."), tail);
        }
    }
    (None, stem)
}

/// TP2 axis of a dense projection: HCA heads, o-groups and FFN intermediates split;
/// projections every rank needs whole (q/KV down-projections, compressor, latent
/// projections) stay [`CoreSplit::Whole`].
pub fn core_split(stem: &str) -> CoreSplit {
    if stem == EMBED_STEM { return CoreSplit::Input; }
    let (_, tail) = block_tail(stem);
    if tail.starts_with("self_attn.linear_o_group_proj.groups.") { return CoreSplit::Whole; }
    match tail {
        "self_attn.linear_q_up_proj" | "self_attn.gate_proj" | "block_sparse_moe.shared_experts.w1"
            | "block_sparse_moe.shared_experts.w3" | "mlp.gate_proj" | "mlp.up_proj" => CoreSplit::Output,
        "self_attn.o_proj" | "block_sparse_moe.shared_experts.w2" | "mlp.down_proj" => CoreSplit::Input,
        _ => CoreSplit::Whole,
    }
}

/// Dense projections a compact view may store as EXL3 (the MC `core_tensors`
/// set); `kv_b_proj`, indexers, routers and the head are not among them.
pub fn core_contract(stem: &str) -> Option<CoreContract> {
    let (_, tail) = block_tail(stem);
    let eligible = tail.starts_with("self_attn.linear_o_group_proj.groups.") || stem == "model.mtp.feature_projection"
        || matches!(tail,
            "self_attn.q_a_proj" | "self_attn.q_b_proj" | "self_attn.kv_a_proj_with_mqa" | "self_attn.gate_proj"
            | "self_attn.o_proj" | "self_attn.linear_q_down_proj" | "self_attn.linear_q_up_proj"
            | "self_attn.linear_kv_proj" | "self_attn.core_attention.compressor.linear_wkv"
            | "self_attn.core_attention.compressor.linear_wgate"
            | "block_sparse_moe.fc1_latent_proj" | "block_sparse_moe.fc2_latent_proj"
            | "block_sparse_moe.shared_experts.w1" | "block_sparse_moe.shared_experts.w2"
            | "block_sparse_moe.shared_experts.w3" | "mlp.gate_proj" | "mlp.up_proj" | "mlp.down_proj");
    eligible.then(|| CoreContract { wide_inputs: false,
        family: "ERNIE 5.5 Flash",
        widths: &[6, 8],
        split: core_split(stem),
        padded_outputs: tail == "self_attn.kv_a_proj_with_mqa",
        view_varying: true,
    })
}

/// Block-FP8 roles of runtime-derived `fp8-compact`: the target's MC original
/// `core_tensors` convert; the dSpark drafter and every other tensor are
/// refused so a view naming one fails closed.
pub fn fp8_role(name: &str) -> Fp8Role {
    let stem = name.strip_suffix(".weight").unwrap_or(name);
    if stem.starts_with(MTP_PREFIX) { return Fp8Role::exact("ERNIE dSpark drafter (native in fp8-compact)", false); }
    let (_, tail) = block_tail(stem);
    if tail == "self_attn.linear_o_group_proj" { return Fp8Role::exact("ERNIE o-group projection", true); }
    if tail == "self_attn.kv_a_proj_with_mqa" { return Fp8Role::padded("ERNIE kv_a_proj_with_mqa", true, 128); }
    if tail == "self_attn.kv_b_proj" { return Fp8Role::exact("ERNIE absorbed kv_b_proj", false); }
    if core_contract(stem).is_some() { return Fp8Role::exact("ERNIE core projection", true); }
    Fp8Role::exact("ERNIE native tensor", false)
}

/// Where a coordinator tensor lives on a pair of GPUs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Share {
    /// Every GPU holds it.
    Replicated,
    /// Halved across the pair (heads, o-groups, FFN intermediates, vocabulary).
    Split,
    /// Whole on one GPU: an MLA-DSA layer's attention and indexer.
    Owner(usize),
    /// Not resident by default (opt-in FlashIndexer).
    Optional,
}

/// The ownership of a non-expert tensor on `gpus` coordinator GPUs.
pub fn share(cfg: &Ernie55FlashConfig, name: &str, gpus: usize) -> Share {
    let stem = cuteafd_loader_placement::plan::format::split_stem(name).0;
    if FLASHINDEXER_LEAVES.iter().any(|leaf| stem.ends_with(leaf)) { return Share::Optional; }
    if gpus < 2 { return Share::Owner(0); }
    if stem == EMBED_STEM { return Share::Split; }
    if stem == HEAD_STEM || stem == "model.mtp.markov_head.markov_w2" { return Share::Split; }
    let (layer, tail) = block_tail(stem);
    if let Some(layer) = layer.filter(|&l| cfg.attention.get(l) == Some(&LayerAttention::MlaDsa)) {
        if tail.starts_with("self_attn.") {
            return Share::Owner(cfg.mla_owner(layer, gpus).unwrap_or(0));
        }
    }
    // A compact view stores each o-group as its own EXL3 projection: whole groups per GPU.
    if let Some(group) = tail.strip_prefix("self_attn.linear_o_group_proj.groups.").and_then(|g| g.parse::<usize>().ok()) {
        return Share::Owner(group * gpus / cfg.o_groups);
    }
    // EXL3 Hadamard vectors follow their own axis: an output split keeps the input-side
    // `suh` whole on every GPU, an input split keeps the output-side `svh` whole.
    let suffix = name.rsplit_once('.').map_or("", |(_, suffix)| suffix);
    match (core_split(stem), suffix) {
        (CoreSplit::Output, "suh") | (CoreSplit::Input, "svh") => Share::Replicated,
        (CoreSplit::Output | CoreSplit::Input, _) => Share::Split,
        // The native o-group matrix is group-major rows: halves are whole groups.
        (CoreSplit::Whole, _) if tail == "self_attn.linear_o_group_proj"
            || matches!(tail, "self_attn.vha_postmix_U" | "self_attn.vha_postmix_V" | "self_attn.core_attention.attn_sink") => Share::Split,
        (CoreSplit::Whole, _) => Share::Replicated,
    }
}
