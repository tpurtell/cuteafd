//! NemoChonk consolidated tensor ownership, TP1/TP2 splitting, Ask #301 Core View
//! sizing (`original` BF16 vs opt-in `fp8-compact` MXFP8 W8A8), and LayerShard
//! MXFP4 routed-expert slicing.
use anyhow::{ensure, Context, Result};
use cuteafd_core::expert_cache::{PlanarPoolKey, PlanarProjectionKind};
use cuteafd_loader_io::formats::{dense_trellis::TrellisSide, exl3_storage::Exl3Codebook};
use cuteafd_loader_placement::{
    families::deepseek_v41::{v41_exl3::V41Exl3Manifest, v41_exl3_residency::V41Exl3Layer},
    formats::trellis_core::{CoreProjection, CoreWeightLayout},
    serving_capacity::WeightArenaLayout,
};
use std::collections::{BTreeMap, BTreeSet};

use super::cache::{align, dsa_owner};
use super::config::{BlockFfn, BlockMixer, CoreNumericsMode, NemoChonkConfig};
use super::core;

/// The head rank: last coordinator GPU owns `output.weight`, MTP drafter, and selector.
pub const fn head_rank(ranks: usize) -> usize {
    ranks.saturating_sub(1)
}

/// Native slice alignment along `expert_hidden_dim`: 128-row MXFP4 MMA tiles on real
/// checkpoints (`4096` Nano / `7168` Flash), falling back to OCP MXFP4 32-row scale
/// blocks only for tiny synthetic fixtures whose intermediate cannot fit `128 * world`.
pub const fn slice_block(intermediate: usize, world: usize) -> usize {
    if world == 0 || (intermediate % 128 == 0 && intermediate / 128 >= world) {
        128
    } else {
        32
    }
}

/// Logical role of one consolidated NemoChonk tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Part {
    Embedding,
    Head,
    FinalNorm,
    WideResidualReadout,
    /// Per-sublayer RMS norms (`attention_norm`, `ffn_norm`, `shortcut_moe_pre_norm`).
    LayerNorm { block: usize },
    /// Wide-residual reader/writer/retention logits (`attention_connection.*`, `ffn_connection.*`, `shortcut_moe_reader.*`).
    WideResidual { block: usize },
    /// Rank-R GDP mixer weights (`layers.{m}.attention.*` on `M` blocks).
    Gdp { block: usize },
    /// DSA MQA projections (`layers.{m}.attention.{wq,wk,wv,wo}.*` on `*` blocks).
    Dsa { block: usize },
    /// DSA FP8 indexer (`layers.{m}.attention.indexer.*` on `*` blocks with `has_indexer`).
    Indexer { block: usize },
    /// Dense ungated FFN (`layers.{m+1}.ffn.ffn.{w1,w2}.*` on `-` blocks).
    DenseFfn { block: usize },
    /// MoE router (`gate.weight`, `router_biases`).
    Router { block: usize },
    /// MoE latent bottleneck (`routed_expert_down_proj`, `routed_expert_norm`, `routed_expert_up_proj`).
    LatentProj { block: usize },
    /// MoE ungated shared expert (`shared_experts.{w1,w2}.*`).
    SharedExpert { block: usize },
    /// MoE routed MXFP4 expert (`experts.{e}.{w1,w2}.{weight,weight_scale}`).
    Routed { block: usize, expert: usize },
    /// Native 1-layer MTP drafter core (`mtp_*`, `mtp_layers.0.*` excluding `experts.*`).
    MtpCore,
    /// Native MTP routed MXFP4 expert (`mtp_layers.0.experts.{e}.*`).
    MtpRouted { expert: usize },
    /// Bundled Pixtral 30L vision encoder + patch merger + vision-language adapter.
    Vision,
}

pub fn is_vision_tensor(name: &str) -> bool {
    name.starts_with("vision_encoder.")
        || name == "pre_mm_projector_norm.weight"
        || name == "patch_merger.merging_layer.weight"
        || name == "vision_language_adapter.w_in.weight"
        || name == "vision_language_adapter.w_out.weight"
}

fn is_wide_conn_tail(tail: &str) -> bool {
    matches!(
        tail,
        "reader.read_logit" | "writer.write_logit" | "writer.discount.retention_logit"
    )
}

/// Routed-expert storage backend for NemoChonk trunk MoE layers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RoutedBackend {
    Mxfp4,
    Exl3 {
        codebook: Exl3Codebook,
        tiers: Vec<usize>,
    },
}

impl RoutedBackend {
    pub const fn is_exl3(&self) -> bool {
        matches!(self, Self::Exl3 { .. })
    }

    pub const fn codebook(&self) -> Option<Exl3Codebook> {
        match self {
            Self::Mxfp4 => None,
            Self::Exl3 { codebook, .. } => Some(*codebook),
        }
    }

    pub fn tiers(&self) -> &[usize] {
        match self {
            Self::Mxfp4 => &[],
            Self::Exl3 { tiers, .. } => tiers.as_slice(),
        }
    }
}

/// Routed-expert storage backend for NemoChonk's 1-layer native MTP drafter:
/// MC `original` / `fp8-compact` keeps MTP experts as native MXFP4 beside an EXL3 trunk,
/// whereas MC `k8-compact` / `k6-compact` quantizes MTP experts to EXL3/FITQ.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MtpExpertBackend {
    Mxfp4,
    Exl3 {
        codebook: Exl3Codebook,
        tiers: Vec<usize>,
    },
}

impl MtpExpertBackend {
    pub const fn is_exl3(&self) -> bool {
        matches!(self, Self::Exl3 { .. })
    }
}

pub fn is_exl3_member(suffix: &str) -> bool {
    matches!(
        suffix,
        "trellis" | "suh" | "svh" | "fitq" | "fitq_srow" | "mul1" | "mcg"
    )
}

fn is_weight_or_qscale(tail: &str) -> bool {
    matches!(tail, "weight" | "qscale_weight") || is_exl3_member(tail)
}

fn parse_routed_expert(tail: &str, num_experts: usize) -> Option<usize> {
    let (expert_str, member) = tail.strip_prefix("experts.")?.split_once('.')?;
    let expert: usize = expert_str.parse().ok()?;
    if expert >= num_experts {
        return None;
    }
    if matches!(member, "gate_up" | "up" | "down") {
        return Some(expert);
    }
    let (proj, suffix) = member.split_once('.')?;
    ((matches!(proj, "w1" | "w2" | "gate_up" | "up" | "down")
        && matches!(suffix, "weight" | "weight_scale"))
        || (matches!(proj, "w1" | "w2") && is_exl3_member(suffix)))
    .then_some(expert)
}

fn is_dsa_proj(tail: &str) -> bool {
    let Some((proj, suffix)) = tail.split_once('.') else {
        return false;
    };
    matches!(proj, "wq" | "wk" | "wv" | "wo") && is_weight_or_qscale(suffix)
}

fn is_indexer_tail(tail: &str) -> bool {
    matches!(
        tail,
        "k_norm.weight"
            | "k_norm.bias"
            | "q_input_norm.weight"
            | "q_input_norm.bias"
            | "weights_proj.weight"
            | "wk.weight"
            | "wq_b.weight"
            | "wq_b.qscale_weight"
    )
}

fn is_gdp_tail(tail: &str) -> bool {
    if matches!(
        tail,
        "decay.A_log"
            | "decay.dt_bias"
            | "q_conv1d.weight"
            | "k_conv1d.weight"
            | "v_conv1d.weight"
            | "o_norm.weight"
            | "w_beta.weight"
            | "w_decay.weight"
    ) {
        return true;
    }
    let Some((proj, suffix)) = tail.split_once('.') else {
        return false;
    };
    matches!(proj, "wq" | "wk" | "wv" | "wo" | "wo_gate")
        && (suffix == "weight" || is_exl3_member(suffix))
}

fn is_shared_expert_tail(tail: &str) -> bool {
    let Some((proj, suffix)) = tail.split_once('.') else {
        return false;
    };
    matches!(proj, "w1" | "w2") && is_weight_or_qscale(suffix)
}

/// Classify a consolidated NemoChonk tensor name onto its exact [`Part`].
/// Returns `None` for any unknown or structurally invalid key.
pub fn part(cfg: &NemoChonkConfig, name: &str) -> Option<Part> {
    match name {
        "tok_embeddings.weight" => return Some(Part::Embedding),
        "output.weight" => return Some(Part::Head),
        "norm.weight" => return Some(Part::FinalNorm),
        "wide_residual_readout.read_logit" => return Some(Part::WideResidualReadout),
        _ => {}
    }
    if let Some(suffix) = name.strip_prefix("output.") {
        if is_exl3_member(suffix) {
            return Some(Part::Head);
        }
    }
    if cfg.vision.is_some() && is_vision_tensor(name) {
        if let Some(rest) = name.strip_prefix("vision_encoder.transformer.layers.") {
            let (layer_str, tail) = rest.split_once('.')?;
            let layer: usize = layer_str.parse().ok()?;
            let vis = cfg.vision.as_ref()?;
            if layer >= vis.num_hidden_layers {
                return None;
            }
            let valid = matches!(
                tail,
                "attention.wq.weight"
                    | "attention.wk.weight"
                    | "attention.wv.weight"
                    | "attention.wo.weight"
                    | "attention_norm.weight"
                    | "ffn_norm.weight"
                    | "feed_forward.w1.weight"
                    | "feed_forward.w2.weight"
                    | "feed_forward.w3.weight"
            );
            return valid.then_some(Part::Vision);
        }
        let valid_root = matches!(
            name,
            "vision_encoder.patch_conv.weight"
                | "vision_encoder.ln_pre.weight"
                | "pre_mm_projector_norm.weight"
                | "patch_merger.merging_layer.weight"
                | "vision_language_adapter.w_in.weight"
                | "vision_language_adapter.w_out.weight"
        );
        return valid_root.then_some(Part::Vision);
    }

    if let Some(mtp) = &cfg.mtp {
        if matches!(
            name,
            "mtp_linear.weight"
                | "mtp_linear.qscale_weight"
                | "mtp_norm.weight"
                | "mtp_norm_e.weight"
                | "mtp_norm_h.weight"
        ) {
            return Some(Part::MtpCore);
        }
        if let Some(rest) = name.strip_prefix("mtp_layers.0.") {
            if mtp.is_moe {
                if let Some(expert) = parse_routed_expert(rest, cfg.moe.num_experts) {
                    return Some(Part::MtpRouted { expert });
                }
            }
            if rest == "attention_norm.weight" || rest == "ffn_norm.weight" {
                return Some(Part::MtpCore);
            }
            if let Some(attn) = rest.strip_prefix("attention.") {
                if is_dsa_proj(attn) {
                    return Some(Part::MtpCore);
                }
                if let Some(idx) = attn.strip_prefix("indexer.") {
                    return is_indexer_tail(idx).then_some(Part::MtpCore);
                }
                return None;
            }
            if mtp.is_moe {
                if matches!(
                    rest,
                    "gate.weight"
                        | "router_biases"
                        | "routed_expert_down_proj.weight"
                        | "routed_expert_norm.weight"
                        | "routed_expert_up_proj.weight"
                ) {
                    return Some(Part::MtpCore);
                }
                if mtp.shortcut_moe && rest == "shortcut_moe_pre_norm.weight" {
                    return Some(Part::MtpCore);
                }
                if let Some(shared) = rest.strip_prefix("shared_experts.") {
                    return is_shared_expert_tail(shared).then_some(Part::MtpCore);
                }
            }
            return None;
        }
    }

    let rest = name.strip_prefix("layers.")?;
    let (sub_str, tail) = rest.split_once('.')?;
    let sublayer: usize = sub_str.parse().ok()?;
    if sublayer >= cfg.n_layers {
        return None;
    }

    // Dense FFN sublayer (`-`, stored at `layers.{mixer_idx + 1}.*`).
    if let Some(block) = cfg.sublayer_to_dense_block[sublayer] {
        if tail == "ffn_norm.weight" {
            return Some(Part::LayerNorm { block });
        }
        if let Some(conn) = tail.strip_prefix("ffn_connection.") {
            return is_wide_conn_tail(conn).then_some(Part::WideResidual { block });
        }
        if let Some(ffn) = tail.strip_prefix("ffn.ffn.") {
            let (proj, suffix) = ffn.split_once('.')?;
            return (matches!(proj, "w1" | "w2") && is_weight_or_qscale(suffix))
                .then_some(Part::DenseFfn { block });
        }
        return None;
    }

    // Mixer sublayer (`M` or `*`, plus co-indexed `E` MoE tensors when followed by `E`).
    let block_idx = cfg.sublayer_to_mixer_block[sublayer]?;
    let block = cfg.blocks[block_idx];
    if tail == "attention_norm.weight" {
        return Some(Part::LayerNorm { block: block_idx });
    }
    if let Some(conn) = tail.strip_prefix("attention_connection.") {
        return is_wide_conn_tail(conn).then_some(Part::WideResidual { block: block_idx });
    }
    if let Some(attn) = tail.strip_prefix("attention.") {
        return match block.mixer {
            BlockMixer::Gdp => is_gdp_tail(attn).then_some(Part::Gdp { block: block_idx }),
            BlockMixer::Dsa { has_indexer, .. } => {
                if is_dsa_proj(attn) {
                    Some(Part::Dsa { block: block_idx })
                } else if has_indexer {
                    attn.strip_prefix("indexer.")
                        .filter(|t| is_indexer_tail(t))
                        .map(|_| Part::Indexer { block: block_idx })
                } else {
                    None
                }
            }
        };
    }

    if !matches!(block.ffn, BlockFfn::Moe { .. }) {
        return None;
    }
    if let Some(expert) = parse_routed_expert(tail, cfg.moe.num_experts) {
        return Some(Part::Routed { block: block_idx, expert });
    }
    if tail == "ffn_norm.weight" || (cfg.moe.shortcut_moe_pos1 && tail == "shortcut_moe_pre_norm.weight") {
        return Some(Part::LayerNorm { block: block_idx });
    }
    if let Some(conn) = tail.strip_prefix("ffn_connection.") {
        return is_wide_conn_tail(conn).then_some(Part::WideResidual { block: block_idx });
    }
    if cfg.moe.shortcut_moe_pos1 && tail == "shortcut_moe_reader.read_logit" {
        return Some(Part::WideResidual { block: block_idx });
    }
    if tail == "gate.weight" || (cfg.moe.use_load_balancing_bias && tail == "router_biases") {
        return Some(Part::Router { block: block_idx });
    }
    if matches!(
        tail,
        "routed_expert_down_proj.weight" | "routed_expert_up_proj.weight"
    ) || (cfg.moe.expert_latent_rms_norm && tail == "routed_expert_norm.weight")
    {
        return Some(Part::LatentProj { block: block_idx });
    }
    if let Some(shared) = tail.strip_prefix("shared_experts.") {
        return is_shared_expert_tail(shared).then_some(Part::SharedExpert { block: block_idx });
    }
    None
}

/// Where a coordinator tensor lives on `ranks` RTX GPUs (1 or 2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Share {
    Whole(usize),
    Replicated,
    Split,
}

/// TP1/TP2 coordinator weight distribution:
/// - 1 RTX: every core/MTP tensor whole on GPU 0.
/// - 2 RTX:
///   - Embedding on GPU 0, MTP on GPU 1 (`head_rank`); the LM head too, unless [`share_for_mode`] splits it.
///   - GDP heads split 50/50 across both GPUs (all 13 tensors, including `[H*v_dim]` `o_norm`).
///   - DSA projections + indexer whole on alternating GPU owner (`dsa_owner`), zero replication.
///   - Dense FFN and shared experts split 50/50 along intermediate width.
///   - Norms, wide-residual scalars, routers, and latent projections replicated.
pub fn share(cfg: &NemoChonkConfig, p: Part, ranks: usize) -> Option<Share> {
    if ranks == 1 {
        return Some(Share::Whole(0));
    }
    Some(match p {
        Part::Embedding => Share::Whole(0),
        Part::Head | Part::MtpCore => Share::Whole(head_rank(ranks)),
        Part::FinalNorm
        | Part::WideResidualReadout
        | Part::LayerNorm { .. }
        | Part::WideResidual { .. }
        | Part::Router { .. }
        | Part::LatentProj { .. } => Share::Replicated,
        Part::Gdp { .. } | Part::DenseFfn { .. } | Part::SharedExpert { .. } => Share::Split,
        Part::Dsa { block } | Part::Indexer { block } => {
            Share::Whole(dsa_owner(cfg, block, ranks)?)
        }
        Part::Routed { .. } | Part::MtpRouted { .. } | Part::Vision => return None,
    })
}

/// Mode-aware TP1/TP2 coordinator weight distribution with explicit control over whether the
/// vocabulary head (`output`) is stored as a trellis projection (`head_is_trellis`).
///
/// When `output.weight` is decoded BF16 (e.g. FITQ 2.0 `Kind::InputRotated` via `Bf16Rows`),
/// `head_is_trellis` is `false`, so the head stays whole on `head_rank(ranks)` rather than
/// attempting a TP2 trellis split.
pub fn share_for_compact(
    cfg: &NemoChonkConfig,
    p: Part,
    ranks: usize,
    mode: CoreNumericsMode,
    head_is_trellis: bool,
) -> Option<Share> {
    if ranks > 1
        && p == Part::Head
        && head_is_trellis
        && mode.is_trellis()
        && core::head_splits_h128(cfg, ranks)
    {
        return Some(Share::Split);
    }
    if ranks > 1 && (mode.is_trellis() || mode.is_block_fp8()) {
        if let Part::SharedExpert { block } = p {
            if !core::shared_expert_splits_h128(cfg, ranks) {
                return Some(Share::Whole(block % ranks));
            }
        }
    }
    share(cfg, p, ranks)
}

/// Mode-aware TP1/TP2 coordinator weight distribution assuming a trellis head under trellis modes.
pub fn share_for_mode(
    cfg: &NemoChonkConfig,
    p: Part,
    ranks: usize,
    mode: CoreNumericsMode,
) -> Option<Share> {
    share_for_compact(cfg, p, ranks, mode, true)
}

/// Whether the vocabulary head runs as one half per card given whether `output` is trellis-stored.
pub fn splits_head_with(
    cfg: &NemoChonkConfig,
    ranks: usize,
    mode: CoreNumericsMode,
    head_is_trellis: bool,
) -> bool {
    share_for_compact(cfg, Part::Head, ranks, mode, head_is_trellis) == Some(Share::Split)
}

/// Whether the vocabulary head runs as one half per card ([`share_for_mode`]).
#[cfg(test)]
pub fn splits_head(cfg: &NemoChonkConfig, ranks: usize, mode: CoreNumericsMode) -> bool {
    splits_head_with(cfg, ranks, mode, true)
}

/// Owner name of a vocabulary head allocation: plain on the card that selects, with the rank on the other.
pub fn head_owner(rank: usize, ranks: usize, what: &str) -> String {
    if rank == head_rank(ranks) {
        format!("nemochonk.head.{what}")
    } else {
        format!("nemochonk.r{rank}.head.{what}")
    }
}

/// Exact resident device bytes of one core/MTP tensor under Ask #301:
/// - `Bf16` (`CORE_VIEW=original`): `*.qscale_weight` is NOT loaded (`0 B`); BF16 `.weight` keeps full `bytes`.
/// - `Mxfp8W8A8` (`CORE_VIEW=fp8-compact`): paired `BF16` `.weight` (`2*N*K`) packs to `E4M3` (`N*K` = `bytes / 2`)
///   and paired `F32` `.qscale_weight` (`4*N*K/32`) packs to `UE8M0` (`N*K/32` = `bytes / 4`).
pub fn core_resident_bytes(
    name: &str,
    bytes: u64,
    mode: CoreNumericsMode,
    qscale_stems: &BTreeSet<&str>,
) -> Result<u64> {
    if let Some(_stem) = name.strip_suffix(".qscale_weight") {
        return Ok(match mode {
            CoreNumericsMode::Bf16
            | CoreNumericsMode::Fp8Block128
            | CoreNumericsMode::Exl3Compact { .. }
            | CoreNumericsMode::Fitq2Native { .. } => 0,
            CoreNumericsMode::Mxfp8W8A8 => {
                ensure!(bytes % 4 == 0, "{name}: F32 qscale_weight {bytes} bytes not divisible by 4");
                bytes / 4
            }
        });
    }
    if mode == CoreNumericsMode::Mxfp8W8A8 {
        if let Some(stem) = name.strip_suffix(".weight") {
            if qscale_stems.contains(stem) {
                ensure!(bytes % 2 == 0, "{name}: BF16 weight {bytes} bytes not divisible by 2");
                return Ok(bytes / 2);
            }
        }
    }
    Ok(bytes)
}

pub fn rank_bytes(share: Share, bytes: u64, rank: usize, ranks: usize, name: &str) -> Result<u64> {
    Ok(match share {
        Share::Whole(owner) => if owner == rank { bytes } else { 0 },
        Share::Replicated => bytes,
        Share::Split => {
            ensure!(
                bytes % ranks as u64 == 0,
                "{name}: {bytes} bytes do not split evenly across {ranks} ranks"
            );
            bytes / ranks as u64
        }
    })
}

/// Whether `part` belongs to the trunk coordinator arena (excluding routed experts, MTP, and vision).
pub fn is_trunk_core(p: Part) -> bool {
    !matches!(
        p,
        Part::Routed { .. } | Part::MtpCore | Part::MtpRouted { .. } | Part::Vision
    )
}

/// Collect every stem `<stem>` that has a `<stem>.qscale_weight` tensor in `tensors`.
pub fn qscale_stems<'a>(tensors: &'a [(String, Vec<usize>, u64)]) -> BTreeSet<&'a str> {
    tensors
        .iter()
        .filter_map(|(name, _, _)| name.strip_suffix(".qscale_weight"))
        .collect()
}

/// Exact resident regions for one coordinator rank's trunk core arena.
///
/// GDP `wq`/`wk`/`wv` pack into one contiguous `layers.{m}.attention.wqkv.weight`
/// BF16 region (matching `NemoChonkBf16Projection`), `q_conv1d`/`k_conv1d`/`v_conv1d`
/// pack and widen BF16->FP32 into `layers.{m}.attention.conv_w`, and `decay.A_log` /
/// `decay.dt_bias` widen BF16->FP32 (matching `NemoChonkGdpCore`).
pub fn trunk_core_regions(
    cfg: &NemoChonkConfig,
    tensors: &[(String, Vec<usize>, u64)],
    mode: CoreNumericsMode,
    rank: usize,
    ranks: usize,
) -> Result<Vec<(String, usize)>> {
    let stems = qscale_stems(tensors);
    if mode == CoreNumericsMode::Mxfp8W8A8 {
        ensure!(
            !stems.is_empty(),
            "NemoChonk CORE_VIEW=fp8-compact requires qscale_weight tensors; none present in checkpoint"
        );
    }
    let mut gdp_wqkv: BTreeMap<usize, u64> = BTreeMap::new();
    let mut gdp_conv: BTreeMap<usize, u64> = BTreeMap::new();
    let mut regions = Vec::new();
    for (name, _, raw_bytes) in tensors {
        let Some(p) = part(cfg, name) else { continue };
        if !is_trunk_core(p) {
            continue;
        }
        let Some(sh) = share(cfg, p, ranks) else { continue };
        if let Part::Gdp { block } = p {
            let sub = cfg.blocks[block].mixer_sublayer;
            if let Some(tail) = name.strip_prefix(&format!("layers.{sub}.attention.")) {
                match tail {
                    "wq.weight" | "wk.weight" | "wv.weight" => {
                        let per_rank = rank_bytes(sh, *raw_bytes, rank, ranks, name)?;
                        let entry = gdp_wqkv.entry(sub).or_insert(0);
                        *entry = entry
                            .checked_add(per_rank)
                            .context("NemoChonk fused GDP wqkv size overflow")?;
                        continue;
                    }
                    "q_conv1d.weight" | "k_conv1d.weight" | "v_conv1d.weight" => {
                        // BF16 checkpoint weights widen to FP32 for NemoChonkGdpCore.
                        let widened = raw_bytes
                            .checked_mul(2)
                            .context("NemoChonk widened GDP conv_w overflow")?;
                        let per_rank = rank_bytes(sh, widened, rank, ranks, name)?;
                        let entry = gdp_conv.entry(sub).or_insert(0);
                        *entry = entry
                            .checked_add(per_rank)
                            .context("NemoChonk fused GDP conv_w size overflow")?;
                        continue;
                    }
                    "decay.A_log" | "decay.dt_bias" => {
                        let widened = raw_bytes
                            .checked_mul(2)
                            .context("NemoChonk widened GDP decay param overflow")?;
                        let per_rank = rank_bytes(sh, widened, rank, ranks, name)?;
                        if per_rank > 0 {
                            regions.push((
                                name.clone(),
                                usize::try_from(per_rank).context("NemoChonk GDP decay tensor size")?,
                            ));
                        }
                        continue;
                    }
                    _ => {}
                }
            }
        }
        let resident = core_resident_bytes(name, *raw_bytes, mode, &stems)?;
        if resident == 0 {
            continue;
        }
        let per_rank = rank_bytes(sh, resident, rank, ranks, name)?;
        if per_rank > 0 {
            regions.push((name.clone(), usize::try_from(per_rank).context("NemoChonk core tensor size")?));
        }
    }
    for (sub, bytes) in gdp_wqkv {
        if bytes > 0 {
            regions.push((
                format!("layers.{sub}.attention.wqkv.weight"),
                usize::try_from(bytes).context("NemoChonk fused GDP wqkv size")?,
            ));
        }
    }
    for (sub, bytes) in gdp_conv {
        if bytes > 0 {
            regions.push((
                format!("layers.{sub}.attention.conv_w"),
                usize::try_from(bytes).context("NemoChonk fused GDP conv_w size")?,
            ));
        }
    }
    ensure!(
        !regions.is_empty(),
        "NemoChonk rank {rank} trunk core arena has no tensors"
    );
    Ok(regions)
}

/// Exact resident regions for one coordinator rank's trunk core arena across all 4 core modes
/// (`Bf16`, `Mxfp8W8A8`, `Fp8Block128`, `Exl3Compact`).
///
/// For `Exl3Compact` and `Fp8Block128`, GDP `wq`/`wk`/`wv` remain independently calibrated
/// projections (never concatenated into `wqkv.weight`).
pub fn trunk_core_regions_with_compact(
    cfg: &NemoChonkConfig,
    tensors: &[(String, Vec<usize>, u64)],
    mode: CoreNumericsMode,
    rank: usize,
    ranks: usize,
    compact_core: &BTreeMap<String, CoreProjection>,
    fp8_core: &BTreeMap<String, [usize; 2]>,
) -> Result<Vec<(String, usize)>> {
    if matches!(mode, CoreNumericsMode::Bf16 | CoreNumericsMode::Mxfp8W8A8) {
        return trunk_core_regions(cfg, tensors, mode, rank, ranks);
    }
    let stems = qscale_stems(tensors);
    let head_is_trellis = mode.is_trellis() && compact_core.contains_key("output");
    let mut gdp_conv: BTreeMap<usize, u64> = BTreeMap::new();
    let mut regions = Vec::new();
    for (name, _, raw_bytes) in tensors {
        let Some(p) = part(cfg, name) else { continue };
        if !is_trunk_core(p) {
            continue;
        }
        let stem = name.rsplit_once('.').map_or(name.as_str(), |(s, _)| s);
        if (mode.is_trellis() && compact_core.contains_key(stem))
            || (mode.is_block_fp8() && fp8_core.contains_key(stem))
        {
            continue;
        }
        let Some(sh) = share_for_compact(cfg, p, ranks, mode, head_is_trellis) else { continue };
        if let Part::Gdp { block } = p {
            let sub = cfg.blocks[block].mixer_sublayer;
            if let Some(tail) = name.strip_prefix(&format!("layers.{sub}.attention.")) {
                match tail {
                    "q_conv1d.weight" | "k_conv1d.weight" | "v_conv1d.weight" => {
                        let widened = raw_bytes
                            .checked_mul(2)
                            .context("NemoChonk widened GDP conv_w overflow")?;
                        let per_rank = rank_bytes(sh, widened, rank, ranks, name)?;
                        let entry = gdp_conv.entry(sub).or_insert(0);
                        *entry = entry
                            .checked_add(per_rank)
                            .context("NemoChonk fused GDP conv_w size overflow")?;
                        continue;
                    }
                    "decay.A_log" | "decay.dt_bias" => {
                        let widened = raw_bytes
                            .checked_mul(2)
                            .context("NemoChonk widened GDP decay param overflow")?;
                        let per_rank = rank_bytes(sh, widened, rank, ranks, name)?;
                        if per_rank > 0 {
                            regions.push((
                                name.clone(),
                                usize::try_from(per_rank).context("NemoChonk GDP decay tensor size")?,
                            ));
                        }
                        continue;
                    }
                    _ => {}
                }
            }
        }
        let resident = core_resident_bytes(name, *raw_bytes, mode, &stems)?;
        if resident == 0 {
            continue;
        }
        let per_rank = rank_bytes(sh, resident, rank, ranks, name)?;
        if per_rank > 0 {
            regions.push((
                name.clone(),
                usize::try_from(per_rank).context("NemoChonk core tensor size")?,
            ));
        }
    }
    for (sub, bytes) in gdp_conv {
        if bytes > 0 {
            regions.push((
                format!("layers.{sub}.attention.conv_w"),
                usize::try_from(bytes).context("NemoChonk fused GDP conv_w size")?,
            ));
        }
    }
    if mode.is_trellis() {
        for (stem, proj) in compact_core {
            let Some(p) = part(cfg, &format!("{stem}.weight")) else { continue };
            if !is_trunk_core(p) {
                continue;
            }
            let Some(sh) = share_for_compact(cfg, p, ranks, mode, head_is_trellis) else { continue };
            let layout = match sh {
                Share::Whole(owner) => {
                    if owner != rank {
                        continue;
                    }
                    CoreWeightLayout::new(proj, TrellisSide::Output, 0, 1)?
                }
                Share::Replicated => CoreWeightLayout::new(proj, TrellisSide::Output, 0, 1)?,
                Share::Split => core::weight_layout(proj, rank, ranks)?,
            };
            regions.extend(layout.arena_tensors(stem)?);
        }
    } else if mode.is_block_fp8() {
        for (stem, &[n, k]) in fp8_core {
            let Some(p) = part(cfg, &format!("{stem}.weight")) else { continue };
            if !is_trunk_core(p) {
                continue;
            }
            let Some(sh) = share_for_mode(cfg, p, ranks, mode) else { continue };
            let Some((_, split)) = core::compact_core_shape_and_split(cfg, stem, ranks) else {
                continue;
            };
            let (local_n, local_k) = match sh {
                Share::Whole(owner) => {
                    if owner != rank {
                        continue;
                    }
                    (n, k)
                }
                Share::Replicated => (n, k),
                Share::Split => match split {
                    cuteafd_loader_placement::formats::trellis_core::CoreSplit::Output => {
                        ensure!(n % ranks == 0 && (n / ranks) % 128 == 0, "{stem}: FP8 output split not H128");
                        (n / ranks, k)
                    }
                    cuteafd_loader_placement::formats::trellis_core::CoreSplit::Input => {
                        ensure!(k % ranks == 0 && (k / ranks) % 128 == 0, "{stem}: FP8 input split not H128");
                        (n, k / ranks)
                    }
                    cuteafd_loader_placement::formats::trellis_core::CoreSplit::Whole => (n, k),
                },
            };
            let [fp8_name, scale_name] = core::fp8_arena_names(stem);
            let values = local_n
                .checked_mul(local_k)
                .context("NemoChonk block-FP8 values overflow")?;
            let scales = core::fp8_block_scale_bytes(local_n, local_k);
            regions.push((fp8_name, values));
            regions.push((scale_name, scales));
        }
    }
    ensure!(
        !regions.is_empty(),
        "NemoChonk rank {rank} trunk core arena has no tensors"
    );
    Ok(regions)
}

/// Exact resident regions for the MTP drafter core arena on `head_rank(ranks)`.
pub fn mtp_core_regions(
    cfg: &NemoChonkConfig,
    tensors: &[(String, Vec<usize>, u64)],
    mode: CoreNumericsMode,
) -> Result<Vec<(String, usize)>> {
    let stems = qscale_stems(tensors);
    let mut regions = Vec::new();
    for (name, _, raw_bytes) in tensors {
        if part(cfg, name) != Some(Part::MtpCore) {
            continue;
        }
        let resident = core_resident_bytes(name, *raw_bytes, mode, &stems)?;
        if resident > 0 {
            regions.push((name.clone(), usize::try_from(resident).context("NemoChonk MTP tensor size")?));
        }
    }
    Ok(regions)
}

/// Exact resident regions for the MTP drafter core arena across all 4 core modes.
pub fn mtp_core_regions_with_compact(
    cfg: &NemoChonkConfig,
    tensors: &[(String, Vec<usize>, u64)],
    mode: CoreNumericsMode,
    compact_core: &BTreeMap<String, CoreProjection>,
    fp8_core: &BTreeMap<String, [usize; 2]>,
) -> Result<Vec<(String, usize)>> {
    if matches!(mode, CoreNumericsMode::Bf16 | CoreNumericsMode::Mxfp8W8A8) {
        return mtp_core_regions(cfg, tensors, mode);
    }
    let stems = qscale_stems(tensors);
    let mut regions = Vec::new();
    for (name, _, raw_bytes) in tensors {
        if part(cfg, name) != Some(Part::MtpCore) {
            continue;
        }
        let stem = name.rsplit_once('.').map_or(name.as_str(), |(s, _)| s);
        if (mode.is_trellis() && compact_core.contains_key(stem))
            || (mode.is_block_fp8() && fp8_core.contains_key(stem))
        {
            continue;
        }
        let resident = core_resident_bytes(name, *raw_bytes, mode, &stems)?;
        if resident > 0 {
            regions.push((
                name.clone(),
                usize::try_from(resident).context("NemoChonk MTP tensor size")?,
            ));
        }
    }
    if mode.is_trellis() {
        for (stem, proj) in compact_core {
            if part(cfg, &format!("{stem}.weight")) != Some(Part::MtpCore) {
                continue;
            }
            let layout = CoreWeightLayout::new(proj, TrellisSide::Output, 0, 1)?;
            regions.extend(layout.arena_tensors(stem)?);
        }
    } else if mode.is_block_fp8() {
        for (stem, &[n, k]) in fp8_core {
            if part(cfg, &format!("{stem}.weight")) != Some(Part::MtpCore) {
                continue;
            }
            let [fp8_name, scale_name] = core::fp8_arena_names(stem);
            let values = n
                .checked_mul(k)
                .context("NemoChonk MTP block-FP8 values overflow")?;
            let scales = core::fp8_block_scale_bytes(n, k);
            regions.push((fp8_name, values));
            regions.push((scale_name, scales));
        }
    }
    Ok(regions)
}

/// Exact resident regions for the MTP drafter's MXFP4 routed experts arena on `head_rank(ranks)`.
pub fn mtp_expert_regions(
    cfg: &NemoChonkConfig,
    tensors: &[(String, Vec<usize>, u64)],
) -> Result<Vec<(String, usize)>> {
    let mut regions = Vec::new();
    for (name, _, bytes) in tensors {
        if matches!(part(cfg, name), Some(Part::MtpRouted { .. })) {
            regions.push((name.clone(), usize::try_from(*bytes).context("NemoChonk MTP expert size")?));
        }
    }
    Ok(regions)
}

/// Exact resident regions for the Pixtral 30L vision encoder + merger + adapter arena,
/// including the two BF16 marker embedding rows (`[IMG_BREAK]`, `[IMG_END]`) and 64 FP32
/// axial rotary frequencies, matching `NativeVision::required` byte-for-byte.
pub fn vision_regions(
    cfg: &NemoChonkConfig,
    tensors: &[(String, Vec<usize>, u64)],
) -> Result<Vec<(String, usize)>> {
    let Some(vis) = &cfg.vision else {
        return Ok(Vec::new());
    };
    let mut regions = Vec::new();
    for (name, _, bytes) in tensors {
        if part(cfg, name) == Some(Part::Vision) {
            regions.push((name.clone(), usize::try_from(*bytes).context("NemoChonk vision tensor size")?));
        }
    }
    if regions.is_empty() {
        return Ok(regions);
    }
    let row_bytes = cfg
        .dim
        .checked_mul(2)
        .context("NemoChonk vision marker row overflow")?;
    regions.push((format!("tok_embeddings.weight[{}]", vis.image_break_token_id), row_bytes));
    regions.push((format!("tok_embeddings.weight[{}]", vis.image_end_token_id), row_bytes));
    regions.push((
        "rotary.inv_freq".to_owned(),
        (cuteafd_loader_io::media::vision_contracts::pixtral::HEAD_DIM / 2) * 4,
    ));
    Ok(regions)
}

/// `cudaMalloc`-aligned arena extent of tensors laid out in order (`PackedWeightRegions`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Packed {
    pub padded: u64,
    pub tail: u64,
}

impl Packed {
    pub fn push(&mut self, bytes: u64) {
        let aligned = align(bytes);
        self.padded += aligned;
        self.tail = aligned - bytes;
    }

    pub fn extend(&mut self, other: Packed) {
        if other.padded > 0 {
            self.padded += other.padded;
            self.tail = other.tail;
        }
    }

    pub const fn bytes(&self) -> u64 {
        self.padded - self.tail
    }
}

/// Bytes of one MXFP4 routed-expert tensor kept by a slice `width` of `intermediate` rows.
///
/// For NemoChonk ungated MXFP4 experts:
/// - `w1.weight` `[intermediate, latent/2]` U8 -> slices on dim 0 (`width / intermediate`)
/// - `w1.weight_scale` `[intermediate, latent/32]` U8 -> slices on dim 0 (`width / intermediate`)
/// - `w2.weight` `[latent, intermediate/2]` U8 -> slices on dim 1 (`width / intermediate`)
/// - `w2.weight_scale` `[latent, intermediate/32]` U8 -> slices on dim 1 (`width / intermediate`)
pub fn slice_mxfp4_expert_bytes(
    name: &str,
    bytes: u64,
    intermediate: usize,
    width: usize,
    block: usize,
) -> Result<u64> {
    ensure!(
        width > 0 && width <= intermediate && width % block == 0 && intermediate % block == 0,
        "{name}: slice {width} of {intermediate} is not whole {block}-row MXFP4 blocks"
    );
    let kept = (bytes as u128) * (width as u128);
    ensure!(
        kept % (intermediate as u128) == 0,
        "{name}: {bytes} bytes do not slice cleanly at {width}/{intermediate}"
    );
    Ok((kept / (intermediate as u128)) as u64)
}

/// Spark projection payload only. Rotations retain their fixed stride, even for
/// zero-block shards, and are already charged in the staged arena.
pub(crate) fn spark_slot_bytes(key: PlanarPoolKey, hidden: usize, width: usize) -> Result<u64> {
    let tile = cuteafd_loader_io::formats::fitq2::fitq2_marker_tile_bytes(key.code_marker)
        .context("unknown Spark code")?;
    ensure!(hidden > 0 && hidden % 16 == 0 && width % 128 == 0, "invalid Spark slot geometry");
    let rows = if key.projection == PlanarProjectionKind::Down { hidden } else { width };
    let bytes = (hidden / 16)
        .checked_mul(width / 16)
        .and_then(|v| v.checked_mul(tile))
        .and_then(|v| v.checked_add(rows.checked_mul(4)?))
        .context("Spark slot overflow")?;
    Ok(bytes as u64)
}

/// Complete Spark storage has no spare capacity. Classify by the actual local
/// H128 count, including empty TP slices whose Down scale rows still exist.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct CompactSpark {
    pub counts: BTreeMap<(PlanarPoolKey, usize), usize>,
    fixed_bytes: u64,
}

impl CompactSpark {
    fn from_staging(plan: &cuteafd_loader_placement::formats::fitq2::RoutedLayerStaging) -> Result<Self> {
        use cuteafd_loader_placement::formats::fitq2::RoutedProjectionKind;
        ensure!(plan.spark && plan.is_ragged() && !plan.gated && plan.resident_experts.is_none(),
            "expected complete compact Spark layer");
        let mut slots = Self::default();
        for p in &plan.projections {
            let (projection, width) = match p.kind {
                RoutedProjectionKind::Up => (PlanarProjectionKind::Up, p.local_shape[0]),
                RoutedProjectionKind::Down => (PlanarProjectionKind::Down, p.local_shape[1]),
                RoutedProjectionKind::Gate => anyhow::bail!("unexpected NemoChonk gate"),
            };
            ensure!(width % 128 == 0 && width <= plan.local_intermediate, "invalid compact Spark width");
            let key = PlanarPoolKey { projection, code_marker: p.marker };
            *slots.counts.entry((key, width / 128)).or_default() += 1;
        }
        // These stay expert-indexed. Headers, guards and internal padding
        // belong to the layer, never to an individual width class.
        slots.fixed_bytes = [
            plan.matrix_bytes.input_signs, plan.matrix_bytes.output_signs,
            plan.replicated_rotation_bytes, plan.srow_header_bytes, plan.empty_tier_guard_bytes,
            plan.descriptor_bytes, plan.arena_alignment_bytes,
        ].into_iter().try_fold(0u64, u64::checked_add).context("compact Spark metadata overflow")?;
        Ok(slots)
    }

    pub fn bytes(&self, hidden: usize) -> Result<u64> {
        let mut total = self.fixed_bytes;
        for (&(key, blocks), &count) in &self.counts {
            let width = blocks.checked_mul(128).context("compact Spark width overflow")?;
            total = spark_slot_bytes(key, hidden, width)?.checked_mul(count as u64)
                .and_then(|n| total.checked_add(n))
                .context("compact Spark payload overflow")?;
        }
        Ok(total)
    }
}

/// One routed MoE block's exact expert bytes: whole on 1 RTX, per-rank TP2 slices on 2 RTX
/// (symmetric for uniform checkpoints, rank-asymmetric for ragged FITQ 2.0 layers),
/// and balanced `LayerShard` slices on each Spark rank.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RoutedLayer {
    pub block: usize,
    pub sublayer: usize,
    pub whole: Packed,
    pub rtx: [Packed; 2],
    pub is_ragged: bool,
    pub spark: Vec<Packed>,
    pub(crate) compact_spark: Vec<CompactSpark>,
}

/// Build the per-layer routed-expert inventory from checkpoint headers alone.
pub fn routed_layers(
    cfg: &NemoChonkConfig,
    tensors: &[(String, Vec<usize>, u64)],
    world: usize,
) -> Result<Vec<RoutedLayer>> {
    let intermediate = cfg.moe.expert_hidden_dim;
    let block_unit = slice_block(intermediate, world.max(2));
    let half = intermediate / 2;
    ensure!(
        intermediate % 2 == 0 && half % 32 == 0,
        "NemoChonk expert_hidden_dim {intermediate} has no valid MXFP4 TP2 halves"
    );

    let moe_blocks = cfg.moe_blocks();
    let mut index_by_block = BTreeMap::new();
    let mut layers: Vec<RoutedLayer> = moe_blocks
        .iter()
        .enumerate()
        .map(|(idx, &block)| {
            index_by_block.insert(block, idx);
            RoutedLayer {
                block,
                sublayer: cfg.blocks[block].mixer_sublayer,
                whole: Packed::default(),
                rtx: [Packed::default(), Packed::default()],
                is_ragged: false,
                spark: vec![Packed::default(); world],
                compact_spark: Vec::new(),
            }
        })
        .collect();

    let spark_block = if world > 0 && intermediate % 32 == 0 && intermediate / 32 >= world {
        32
    } else {
        slice_block(intermediate, world)
    };
    let spark_widths: Vec<Vec<usize>> = if world > 0 {
        layers
            .iter()
            .map(|entry| {
                (0..world)
                    .map(|rank| {
                        cuteafd_core::tp_units::LayerShard::new(
                            intermediate,
                            spark_block,
                            entry.sublayer,
                            world,
                            rank,
                        )
                        .map(|s| s.width)
                        .map_err(|e| anyhow::anyhow!("NemoChonk {world}-rank MXFP4 slice: {e:?}"))
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?
    } else {
        Vec::new()
    };

    let mut found = 0usize;
    for (name, _, bytes) in tensors {
        let Some(Part::Routed { block, .. }) = part(cfg, name) else {
            continue;
        };
        let ord = *index_by_block
            .get(&block)
            .with_context(|| format!("NemoChonk routed tensor on non-MoE block {block}: {name}"))?;
        let entry = &mut layers[ord];
        found += 1;
        entry.whole.push(*bytes);
        let half_bytes = slice_mxfp4_expert_bytes(name, *bytes, intermediate, half, block_unit.min(32))?;
        entry.rtx[0].push(half_bytes);
        entry.rtx[1].push(half_bytes);
        if world > 0 {
            for &width in &spark_widths[ord] {
                // Validate that every checkpoint tensor slices cleanly at each Spark rank's logical width.
                let _ = slice_mxfp4_expert_bytes(name, *bytes, intermediate, width, spark_block)?;
            }
        }
    }
    ensure!(found > 0, "NemoChonk checkpoint has no routed MXFP4 expert headers");
    let latent = cfg.moe.expert_latent_dim;
    let experts = cfg.moe.num_experts;
    let mxfp4_scale_cols = |cols: usize| (cols / 32).div_ceil(4) * 4;
    for (ord, entry) in layers.iter_mut().enumerate() {
        ensure!(
            entry.whole.padded > 0,
            "NemoChonk MoE block {} (sublayer {}) has no routed expert headers",
            entry.block,
            entry.sublayer
        );
        if world > 0 {
            // Match `Fp8ExpertTensors` / `SparkAssignment::resident_from_catalog` exactly:
            // 4 contiguous regions per layer ([up_w, up_s, down_w, down_s]) across all experts,
            // with `generic_stored_width` and 4-column UE8M0 scale alignment.
            for (rank, &logical_width) in spark_widths[ord].iter().enumerate() {
                let stored = cuteafd_core::mxfp4_layouts::generic_stored_width(latent, logical_width);
                let up_w = (experts as u64) * (stored as u64) * ((latent / 2) as u64);
                let up_s = (experts as u64) * (stored as u64) * (mxfp4_scale_cols(latent) as u64);
                let down_w = (experts as u64) * (latent as u64) * ((stored / 2) as u64);
                let down_s = (experts as u64) * (latent as u64) * (mxfp4_scale_cols(stored) as u64);
                entry.spark[rank].push(up_w);
                entry.spark[rank].push(up_s);
                entry.spark[rank].push(down_w);
                entry.spark[rank].push(down_s);
            }
        }
    }
    Ok(layers)
}

/// Build the per-layer EXL3/FITQ routed-expert inventory from the validated `V41Exl3Manifest`.
///
/// Exact per-layer arena bytes match `V41Exl3Residency::device_arena_layout`:
/// - `whole` (1 RTX): `manifest.resident_arena_bytes(Backbone(sublayer), 1, 0)`
/// - `halves` (2 RTX): `manifest.resident_arena_bytes(Backbone(sublayer), 2, 0)` when `gpus == 2`
/// - `spark[r]` (`world` Sparks): `manifest.balanced_resident_arena_bytes(Backbone(sublayer), world, r)`
pub fn routed_layers_exl3(
    cfg: &NemoChonkConfig,
    manifest: &V41Exl3Manifest,
    gpus: usize,
    world: usize,
) -> Result<Vec<RoutedLayer>> {
    let moe_blocks = cfg.moe_blocks();
    ensure!(
        !moe_blocks.is_empty(),
        "NemoChonk config has no routed MoE blocks for EXL3 inventory"
    );
    let mut layers = Vec::with_capacity(moe_blocks.len());
    for &block in &moe_blocks {
        let sublayer = cfg.blocks[block].mixer_sublayer;
        let layer = V41Exl3Layer::Backbone(sublayer);
        let mut whole = Packed::default();
        whole.push(manifest.resident_arena_bytes(layer, 1, 0, false)?);
        let mut halves = Packed::default();
        if gpus == 2 {
            halves.push(manifest.resident_arena_bytes(layer, 2, 0, false)?);
        }
        let mut spark = Vec::with_capacity(world);
        for rank in 0..world {
            let mut rank_packed = Packed::default();
            rank_packed.push(manifest.resident_arena_bytes(layer, world, rank, true)?);
            spark.push(rank_packed);
        }
        layers.push(RoutedLayer {
            block,
            sublayer,
            whole,
            rtx: [halves, halves],
            is_ragged: false,
            spark,
            compact_spark: Vec::new(),
        });
    }
    Ok(layers)
}

/// Exact per-layer FITQ 2.0 routed-expert `Packed` arena extents derived straight from
/// `#1061` [`super::fitq2::plan_trunk_routed_staging`] (256 B view alignment across one
/// rank-wide `DeviceWeightArena` with ZERO per-layer 2 MiB rounding), matching both
/// RTX `mount_fitq2_layers` and Spark `Fitq2RankPlan` / `SparkAdmission::plan_fitq2`
/// byte-for-byte.
pub fn routed_layers_fitq2(
    cfg: &NemoChonkConfig,
    catalog: &super::fitq2::Fitq2Catalog,
    view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView,
    gpus: usize,
    world: usize,
) -> Result<Vec<RoutedLayer>> {
    use cuteafd_loader_placement::formats::fitq2::ExpertTileOrder;

    let moe_blocks = cfg.moe_blocks();
    ensure!(
        !moe_blocks.is_empty(),
        "NemoChonk config has no routed MoE blocks for FITQ 2.0 inventory"
    );
    ensure!(
        matches!(gpus, 1 | 2),
        "NemoChonk FITQ 2.0 inventory expects 1 or 2 RTX GPUs (got {gpus})"
    );
    if world > 0 {
        cuteafd_core::tp_units::fitq_spark_split(world, cfg.moe.expert_hidden_dim).map_err(|_| {
            anyhow::anyhow!(
                "NemoChonk FITQ 2.0 routed experts support 1..=8 Sparks (got {world})"
            )
        })?;
    }
    let pack_plan = |plan: &cuteafd_loader_placement::formats::fitq2::RoutedLayerStaging| -> Packed {
        let mut packed = Packed::default();
        for &(_, bytes) in &plan.arena_regions {
            packed.push(bytes as u64);
        }
        packed
    };
    // Option-C tile orders (`InputMajor` `[K/16, N/16, W]` and `N64Major` `[N/64, K/16, 4, W]`)
    // are pure tile-order permutations with identical per-region and arena byte sizes (zero
    // resident growth), so offline/inventory sizing always passes `InputMajor`; actual runtime
    // mounts resolve the installed package's tile order from its `v41_exl3.json` manifests.
    let whole_plans = if gpus == 1 {
        Some(super::fitq2::plan_trunk_routed_staging(
            cfg,
            catalog,
            view,
            1,
            0,
            false,
            ExpertTileOrder::InputMajor,
        )?)
    } else {
        None
    };
    let rtx_tp2_plans = if gpus == 2 {
        let r0 = super::fitq2::plan_trunk_routed_staging(
            cfg,
            catalog,
            view,
            2,
            0,
            false,
            ExpertTileOrder::InputMajor,
        )?;
        let r1 = super::fitq2::plan_trunk_routed_staging(
            cfg,
            catalog,
            view,
            2,
            1,
            false,
            ExpertTileOrder::InputMajor,
        )?;
        for (&sub, p0) in &r0 {
            let p1 = r1
                .get(&sub)
                .with_context(|| format!("NemoChonk FITQ 2.0 TP2 rank 1 missing sublayer {sub}"))?;
            ensure!(
                p0.layer_prefix == p1.layer_prefix
                    && p0.world == 2
                    && p1.world == 2
                    && p0.rank == 0
                    && p1.rank == 1
                    && p0.experts == p1.experts
                    && p0.hidden == p1.hidden
                    && p0.global_intermediate == p1.global_intermediate
                    && p0.gated == p1.gated
                    && p0.tile_order == p1.tile_order
                    && p0.is_ragged() == p1.is_ragged(),
                "NemoChonk FITQ 2.0 TP2 sublayer {sub} rank 0/1 staging metadata disagree"
            );
            if !p0.is_ragged() {
                ensure!(
                    p0.arena_regions == p1.arena_regions,
                    "NemoChonk FITQ 2.0 TP2 uniform sublayer {sub} rank 0/1 arena regions disagree"
                );
            }
        }
        Some([r0, r1])
    } else {
        None
    };
    let spark_plans: Vec<_> = (0..world)
        .map(|rank| {
            super::fitq2::plan_trunk_routed_staging(
                cfg,
                catalog,
                view,
                world,
                rank,
                true,
                // Sizing-only: byte counts are invariant across `InputMajor` and `N64Major`.
                ExpertTileOrder::InputMajor,
            )
        })
        .collect::<Result<Vec<_>>>()?;

    let mut layers = Vec::with_capacity(moe_blocks.len());
    for &block in &moe_blocks {
        let sublayer = cfg.blocks[block].mixer_sublayer;
        let whole = match &whole_plans {
            Some(map) => pack_plan(
                map.get(&sublayer)
                    .with_context(|| format!("NemoChonk FITQ 2.0 TP1 missing sublayer {sublayer}"))?,
            ),
            None => Packed::default(),
        };
        let rtx = match &rtx_tp2_plans {
            Some([m0, m1]) => [
                pack_plan(
                    m0.get(&sublayer)
                        .with_context(|| format!("NemoChonk FITQ 2.0 TP2 rank 0 missing sublayer {sublayer}"))?,
                ),
                pack_plan(
                    m1.get(&sublayer)
                        .with_context(|| format!("NemoChonk FITQ 2.0 TP2 rank 1 missing sublayer {sublayer}"))?,
                ),
            ],
            None => [Packed::default(), Packed::default()],
        };
        let mut spark = Vec::with_capacity(world);
        let mut compact_spark = Vec::new();
        for (rank, map) in spark_plans.iter().enumerate() {
            let plan = map.get(&sublayer).with_context(|| {
                format!("NemoChonk FITQ 2.0 Spark rank {rank}/{world} missing sublayer {sublayer}")
            })?;
            if plan.is_ragged() {
                compact_spark.push(CompactSpark::from_staging(plan)?);
            }
            spark.push(pack_plan(plan));
        }
        layers.push(RoutedLayer {
            block,
            sublayer,
            whole,
            rtx,
            is_ragged: catalog.sublayer_is_ragged(sublayer),
            spark,
            compact_spark,
        });
    }
    Ok(layers)
}

/// Build the MTP core and MTP routed-expert `WeightArenaLayout`s when present.
pub fn mtp_arenas(
    cfg: &NemoChonkConfig,
    tensors: &[(String, Vec<usize>, u64)],
    mode: CoreNumericsMode,
) -> Result<Option<(WeightArenaLayout, WeightArenaLayout)>> {
    if cfg.mtp.is_none() {
        return Ok(None);
    }
    let core = mtp_core_regions(cfg, tensors, mode)?;
    let experts = mtp_expert_regions(cfg, tensors)?;
    if core.is_empty() {
        return Ok(None);
    }
    ensure!(
        !experts.is_empty(),
        "NemoChonk MTP layer has core tensors but no MXFP4 routed experts"
    );
    let core_arena = WeightArenaLayout::new("nemochonk.mtp.weights", core)?;
    let expert_arena = WeightArenaLayout::new("nemochonk.mtp.experts", experts)?;
    Ok(Some((core_arena, expert_arena)))
}

/// Build the MTP core + expert arenas across plain MXFP4, hybrid MC `original`/`fp8-compact`
/// (EXL3 trunk + MXFP4 MTP), and compact MC `k8-compact`/`k6-compact` (all-EXL3).
pub fn mtp_arenas_with_compact(
    cfg: &NemoChonkConfig,
    tensors: &[(String, Vec<usize>, u64)],
    mode: CoreNumericsMode,
    compact_core: &BTreeMap<String, CoreProjection>,
    fp8_core: &BTreeMap<String, [usize; 2]>,
    exl3_manifest: Option<&V41Exl3Manifest>,
) -> Result<Option<(WeightArenaLayout, WeightArenaLayout, MtpExpertBackend)>> {
    if cfg.mtp.is_none() {
        return Ok(None);
    }
    let core = mtp_core_regions_with_compact(cfg, tensors, mode, compact_core, fp8_core)?;
    if core.is_empty() {
        return Ok(None);
    }
    let core_arena = WeightArenaLayout::new("nemochonk.mtp.weights", core)?;
    if let Some(manifest) = exl3_manifest.filter(|m| m.experts.draft_stages > 0) {
        let bytes = manifest.resident_arena_bytes(V41Exl3Layer::Dspark(0), 1, 0, false)?;
        let expert_arena = WeightArenaLayout::new(
            "nemochonk.mtp.experts",
            vec![(
                "mtp_layers.0.experts.exl3".into(),
                usize::try_from(bytes).context("NemoChonk MTP EXL3 expert arena size")?,
            )],
        )?;
        let backend = MtpExpertBackend::Exl3 {
            codebook: manifest.codebook(),
            tiers: manifest.draft_decoder_tiers().to_vec(),
        };
        return Ok(Some((core_arena, expert_arena, backend)));
    }
    // Hybrid MC `original`/`fp8-compact` or plain checkpoints: MTP routed experts are MXFP4.
    let experts: Vec<(String, usize)> = tensors
        .iter()
        .filter(|(name, _, _)| {
            matches!(part(cfg, name), Some(Part::MtpRouted { .. }))
                && (name.ends_with(".weight") || name.ends_with(".weight_scale"))
        })
        .map(|(name, _, bytes)| {
            Ok((
                name.clone(),
                usize::try_from(*bytes).context("NemoChonk MTP expert size")?,
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    ensure!(
        !experts.is_empty(),
        "NemoChonk MTP layer has core tensors but no routed experts (neither EXL3 nor MXFP4)"
    );
    let expert_arena = WeightArenaLayout::new("nemochonk.mtp.experts", experts)?;
    Ok(Some((core_arena, expert_arena, MtpExpertBackend::Mxfp4)))
}

/// Build the Pixtral 30L vision `WeightArenaLayout` when present.
pub fn vision_arena(
    cfg: &NemoChonkConfig,
    tensors: &[(String, Vec<usize>, u64)],
) -> Result<Option<WeightArenaLayout>> {
    let regions = vision_regions(cfg, tensors)?;
    if regions.is_empty() {
        return Ok(None);
    }
    Ok(Some(WeightArenaLayout::new("nemochonk.vision.weights", regions)?))
}
