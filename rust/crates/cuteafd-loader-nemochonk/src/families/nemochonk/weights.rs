//! NemoChonk consolidated tensor ownership, TP1/TP2 splitting, Ask #301 Core View
//! sizing (`original` BF16 vs opt-in `fp8-compact` MXFP8 W8A8), and LayerShard
//! MXFP4 routed-expert slicing.
use anyhow::{ensure, Context, Result};
use cuteafd_loader_placement::serving_capacity::WeightArenaLayout;
use std::collections::{BTreeMap, BTreeSet};

use super::cache::{align, dsa_owner};
use super::config::{BlockFfn, BlockMixer, CoreNumericsMode, NemoChonkConfig};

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

fn is_weight_or_qscale(tail: &str) -> bool {
    matches!(tail, "weight" | "qscale_weight")
}

fn parse_routed_expert(tail: &str, num_experts: usize) -> Option<usize> {
    let (expert_str, member) = tail.strip_prefix("experts.")?.split_once('.')?;
    let expert: usize = expert_str.parse().ok()?;
    if expert >= num_experts {
        return None;
    }
    matches!(
        member,
        "w1.weight" | "w1.weight_scale" | "w2.weight" | "w2.weight_scale"
    )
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
    matches!(
        tail,
        "decay.A_log"
            | "decay.dt_bias"
            | "q_conv1d.weight"
            | "k_conv1d.weight"
            | "v_conv1d.weight"
            | "o_norm.weight"
            | "w_beta.weight"
            | "w_decay.weight"
            | "wq.weight"
            | "wk.weight"
            | "wv.weight"
            | "wo.weight"
            | "wo_gate.weight"
    )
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
///   - Embedding on GPU 0, LM head + MTP on GPU 1 (`head_rank`).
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
            CoreNumericsMode::Bf16 => 0,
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

/// One routed MoE block's exact MXFP4 expert bytes: whole on 1 RTX, TP2 halves on 2 RTX,
/// and balanced `LayerShard` slices on each Spark rank.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RoutedLayer {
    pub block: usize,
    pub sublayer: usize,
    pub whole: Packed,
    pub halves: Packed,
    pub spark: Vec<Packed>,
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
                halves: Packed::default(),
                spark: vec![Packed::default(); world],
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
        entry.halves.push(slice_mxfp4_expert_bytes(name, *bytes, intermediate, half, block_unit.min(32))?);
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
