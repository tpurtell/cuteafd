//! Ling-3.2-flash tensor ownership: which coordinator rank (or Spark slice)
//! holds which header bytes, exactly.
//!
//! Every byte count here is a safetensors header's `byte_length` or an exact
//! fraction of it: a TP2 split halves a tensor along an even axis, and a
//! routed expert's Spark/RTX slice keeps `width / intermediate` of each member
//! with an intermediate axis (FP8 weight rows or columns and their 128-block
//! scales, EXL3 trellis tiles and the `suh`/`svh` side of that axis) and the
//! whole of every member without one (the other side's `suh`/`svh`, the codebook
//! marker). Slices are whole 128-row blocks ([`cuteafd_core::tp_units::LayerShard`]).
use anyhow::{bail, ensure, Context, Result};

use super::config::{Ling3Attention, Ling3Config};

pub const TEXT: &str = "model.";
pub const LAYERS: &str = "model.layers.";
pub const EMBEDDING: &str = "model.word_embeddings.weight";
pub const HEAD: &str = "lm_head.weight";
pub const FINAL_NORM: &str = "model.norm.weight";
/// Intermediate rows per routed slice block (FP8 128 x 128 scale blocks, EXL3 tiles).
pub const BLOCK: usize = 128;

/// What one tensor name is, by role.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Part {
    Embedding,
    Head,
    FinalNorm,
    /// Per-layer RMSNorms (`input_layernorm`, `post_attention_layernorm`).
    LayerNorm { layer: usize },
    Attention { layer: usize },
    Router { layer: usize },
    Shared { layer: usize },
    Dense { layer: usize },
    Routed { layer: usize, expert: usize },
    /// NextN glue and attention/shared/router of the MTP layer (`layers.{layers}`).
    Mtp,
    MtpRouted { expert: usize },
    Vision,
}

/// Parse a checkpoint tensor name. `None`: no Ling rule names it.
pub fn part(cfg: &Ling3Config, name: &str) -> Option<Part> {
    match name {
        EMBEDDING => return Some(Part::Embedding),
        HEAD => return Some(Part::Head),
        FINAL_NORM => return Some(Part::FinalNorm),
        _ => {}
    }
    if super::vision::is_vision_tensor(name) {
        return Some(Part::Vision);
    }
    let rest = name.strip_prefix(LAYERS)?;
    let (layer, rest) = rest.split_once('.')?;
    let layer: usize = layer.parse().ok()?;
    let expert = || rest.strip_prefix("mlp.experts.")?.split_once('.')
        .filter(|(_, member)| !member.is_empty())?.0.parse::<usize>().ok();
    if layer == cfg.mtp_layer() {
        return Some(match expert() { Some(expert) => Part::MtpRouted { expert }, None => Part::Mtp });
    }
    if layer > cfg.layers { return None; }
    if let Some(expert) = expert() {
        return cfg.is_moe(layer).then_some(Part::Routed { layer, expert });
    }
    let head = rest.split('.').next()?;
    Some(match head {
        "input_layernorm" | "post_attention_layernorm" => Part::LayerNorm { layer },
        "attention" => Part::Attention { layer },
        "mlp" => {
            let tail = rest.strip_prefix("mlp.")?;
            if tail.starts_with("gate.") { if cfg.is_moe(layer) { Part::Router { layer } } else { return None } }
            else if tail.starts_with("shared_experts.") { if cfg.is_moe(layer) { Part::Shared { layer } } else { return None } }
            else if ["gate_proj.", "up_proj.", "down_proj."].iter().any(|p| tail.starts_with(p)) && !cfg.is_moe(layer) {
                Part::Dense { layer }
            } else { return None }
        }
        _ => return None,
    })
}

/// Where a coordinator tensor lives on `ranks` RTX.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Share {
    /// One owner rank holds all of it.
    Whole(usize),
    /// Each rank holds a copy.
    Replicated,
    /// Each rank holds `1/ranks`, an exact split along an even axis.
    Split,
}

/// The head rank: the last coordinator GPU owns `lm_head` and the selector.
pub fn head_rank(ranks: usize) -> usize { ranks.saturating_sub(1) }

/// The share of a coordinator text tensor on `ranks` RTX (one or two). Two
/// RTX split KDA heads, the dense FFN and the shared expert (TP2 neurons) and
/// give every MLA layer one whole owner (alternating), so no MLA latent
/// record or projection is replicated.
pub fn share(cfg: &Ling3Config, part: Part, name: &str, ranks: usize) -> Option<Share> {
    if ranks == 1 {
        return Some(Share::Whole(0));
    }
    Some(match part {
        Part::Embedding => Share::Whole(0),
        Part::Head => Share::Whole(head_rank(ranks)),
        Part::FinalNorm | Part::LayerNorm { .. } | Part::Router { .. } => Share::Replicated,
        Part::Attention { layer } => match cfg.attention[layer] {
            Ling3Attention::Mla => Share::Whole(super::cache::mla_owner(cfg, layer, ranks)?),
            // The per-head output norm weight is one 128-wide vector every head reads.
            Ling3Attention::Kda if name.contains(".o_norm.") => Share::Replicated,
            Ling3Attention::Kda => Share::Split,
        },
        Part::Shared { .. } | Part::Dense { .. } => Share::Split,
        // The NextN drafter is one owner set on the head GPU (DraftHome).
        Part::Mtp => Share::Whole(head_rank(ranks)),
        Part::Routed { .. } | Part::MtpRouted { .. } | Part::Vision => return None,
    })
}

/// Bytes of `bytes` on `rank` under `share` across `ranks`.
pub fn rank_bytes(share: Share, bytes: u64, rank: usize, ranks: usize, name: &str) -> Result<u64> {
    Ok(match share {
        Share::Whole(owner) => if owner == rank { bytes } else { 0 },
        Share::Replicated => bytes,
        Share::Split => {
            ensure!(bytes % ranks as u64 == 0, "{name}: {bytes} bytes do not split exactly over {ranks} ranks");
            bytes / ranks as u64
        }
    })
}

/// Bytes of one routed-expert member kept by a slice `width` of `intermediate` rows.
/// `shape` is the stored header shape; exactly one axis may carry the
/// intermediate dimension, either whole (FP8 rows/columns, `suh`/`svh`),
/// in 16-wide EXL3 tiles or in 128-wide scale blocks.
pub fn slice_bytes(name: &str, shape: &[usize], bytes: u64, intermediate: usize, width: usize) -> Result<u64> {
    ensure!(width > 0 && width <= intermediate && width % BLOCK == 0 && intermediate % BLOCK == 0,
        "{name}: slice {width} of {intermediate} is not whole {BLOCK}-row blocks");
    // Config admission refuses hidden widths whose whole, /16 or /128 sizes alias these;
    // a trellis's last axis is its 16 x bits tile width, never a model dim.
    let dims = if name.ends_with(".trellis") { &shape[..shape.len().min(2)] } else { shape };
    let axes = dims.iter().filter(|&&n| n == intermediate || n == intermediate / 16 || n == intermediate / BLOCK).count();
    match axes {
        0 => Ok(bytes),
        1 => {
            let kept = (bytes as u128) * width as u128;
            ensure!(kept % intermediate as u128 == 0, "{name}: {bytes} bytes do not slice at {width}/{intermediate}");
            Ok((kept / intermediate as u128) as u64)
        }
        _ => bail!("{name}: {shape:?} has more than one intermediate axis"),
    }
}

/// `cudaMalloc`-aligned arena extent of tensors laid out in order
/// (`PackedWeightRegions`): each region starts 256-aligned, the last ends raw.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Packed {
    /// Sum of every region padded to 256.
    pub padded: u64,
    /// Padding after the final region (not part of the extent).
    pub tail: u64,
}

impl Packed {
    pub fn push(&mut self, bytes: u64) {
        let aligned = crate::families::ling3::cache::align(bytes);
        self.padded += aligned;
        self.tail = aligned - bytes;
    }
    pub fn extend(&mut self, other: Packed) {
        if other.padded > 0 { self.padded += other.padded; self.tail = other.tail; }
    }
    /// The arena extent (`PackedWeightRegions::bytes`).
    pub fn bytes(&self) -> u64 { self.padded - self.tail }
}

/// One routed layer's exact expert bytes: whole on one GPU, TP2 halves on each
/// of two GPUs, and the [`cuteafd_core::tp_units::LayerShard`] slice of each
/// Spark rank of a world, each laid out as its owner's arena would pack it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RoutedLayer {
    pub layer: usize,
    pub whole: Packed,
    pub halves: Packed,
    pub spark: Vec<Packed>,
}

/// The routed-expert inventory for `world` Spark ranks, by routed layer (and
/// the MTP layer's experts last when `mtp`), from the headers alone.
pub fn routed_layers(cfg: &Ling3Config, tensors: &[(String, Vec<usize>, u64)], world: usize, mtp: bool,
    exl3: Option<&crate::V41Exl3Manifest>) -> Result<(Vec<RoutedLayer>, Option<RoutedLayer>)> {
    let intermediate = cfg.moe_intermediate;
    let mut layers: Vec<RoutedLayer> = cfg.routed_layers().into_iter()
        .map(|layer| RoutedLayer { layer, spark: vec![Packed::default(); world], ..Default::default() }).collect();
    let mut next = RoutedLayer { layer: cfg.mtp_layer(), spark: vec![Packed::default(); world], ..Default::default() };
    let shards = |layer: usize| -> Result<Vec<usize>> {
        (0..world).map(|rank| cuteafd_core::tp_units::LayerShard::new(intermediate, BLOCK, layer, world, rank)
            .map(|shard| shard.width).map_err(|error| anyhow::anyhow!("Ling {world}-rank expert slice: {error:?}"))).collect()
    };
    let half = intermediate / 2;
    ensure!(half % BLOCK == 0, "Ling routed width {intermediate} has no whole-block TP2 halves");
    let mut widths = std::collections::BTreeMap::new();
    let mut found = 0usize;
    for (name, shape, bytes) in tensors {
        let (entry, layer) = match part(cfg, name) {
            Some(Part::Routed { layer, .. }) => (&mut layers[layer - cfg.first_dense], layer),
            Some(Part::MtpRouted { .. }) if mtp => (&mut next, cfg.mtp_layer()),
            _ => continue,
        };
        found += 1;
        entry.whole.push(*bytes);
        entry.halves.push(slice_bytes(name, shape, *bytes, intermediate, half)?);
        // The K4 backbone packs by decoder tier. NextN retains its native FP8 slices.
        if world > 0 && (exl3.is_none() || layer == cfg.mtp_layer()) {
            let widths: &Vec<usize> = match widths.entry(layer) {
                std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
                std::collections::btree_map::Entry::Vacant(entry) => entry.insert(shards(layer)?),
            };
            for (rank, &width) in widths.iter().enumerate() {
                entry.spark[rank].push(slice_bytes(name, shape, *bytes, intermediate, width)?);
            }
        }
    }
    ensure!(found > 0, "Ling checkpoint has no routed expert headers");
    for entry in &mut layers {
        if let Some(manifest) = exl3 {
            let bytes = manifest.resident_arena_bytes_all_ranks(crate::V41Exl3Layer::Backbone(entry.layer), world, true)?;
            for (rank, bytes) in entry.spark.iter_mut().zip(bytes) { rank.push(bytes); }
        }
        ensure!(entry.whole.padded > 0, "Ling routed layer {} has no expert headers", entry.layer);
    }
    Ok((layers, (mtp && next.whole.padded > 0).then_some(next)))
}

/// Exact coordinator target tensors on `rank` of `ranks`: `(name, bytes)` in
/// checkpoint order, for [`crate::serving_capacity::WeightArenaLayout`].
pub fn coordinator_tensors(cfg: &Ling3Config, tensors: &[(String, Vec<usize>, u64)], rank: usize, ranks: usize,
    which: impl Fn(Part) -> bool) -> Result<Vec<(String, usize)>> {
    let mut out = Vec::new();
    for (name, _, bytes) in tensors {
        let Some(part) = part(cfg, name) else { continue };
        if !which(part) { continue; }
        let Some(share) = share(cfg, part, name, ranks) else { continue };
        let bytes = rank_bytes(share, *bytes, rank, ranks, name)?;
        if bytes > 0 {
            out.push((name.clone(), usize::try_from(bytes).context("Ling tensor size")?));
        }
    }
    Ok(out)
}

/// Whether `part` belongs to the target coordinator arena (not routed, MTP or vision).
pub fn target(part: Part) -> bool {
    !matches!(part, Part::Routed { .. } | Part::Mtp | Part::MtpRouted { .. } | Part::Vision)
}

/// Which bytes of one header tensor a rank keeps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cut {
    Whole,
    /// Rows `rank * n / ranks ..` of the leading axis (KDA heads, FFN neurons).
    Rows { rank: usize, ranks: usize },
    /// The same byte window of every row (`o_proj`/`down_proj` K, 1-D vectors).
    Cols { rank: usize, ranks: usize },
}

/// How one region of the runtime target arena is filled. Native FP8 bytes and
/// their FP32 128x128 grids land unchanged; fused operands are adjacent
/// placements of their members, never host copies.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Fill {
    /// A header tensor, or this rank's [`Cut`] of it.
    Tensor { name: String, cut: Cut },
    /// MLA `w_qkv_a`: `q_a_proj` rows, `kv_a_proj_with_mqa` rows, then zero rows to
    /// a whole 128-row block (`[q_lora + pad128(kv_lora + rope), hidden]` E4M3).
    QkvA { q_a: String, kv_a: String, pad: usize },
    /// The two FP32 grids of [`Fill::QkvA`], adjacent (`[q_lora/128 + ceil(576/128), hidden/128]`).
    QkvAScale { q_a: String, kv_a: String },
    /// KDA q|k|v depthwise taps widened BF16 -> F32 into the core's `[3 x channels, K]`.
    Conv { members: [String; 3], cut: Cut },
    /// MLA `kv_b_proj` split per head: `w_uk [H, 512, nope]`, `s_uk [H, 512, nope/64]`,
    /// `w_uv [H, v, 512]`, `s_uv [H, v, 512/64]` (bytes unchanged, one grid entry per 64-wide tile).
    KvB { weight: String, scale: String },
}

/// One named region of a rank's target arena.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Region {
    pub name: String,
    pub bytes: usize,
    pub fill: Fill,
}

/// The four sub-extents of a [`Fill::KvB`] region, in order (each a 256-byte multiple).
pub fn kv_b_split_bytes(cfg: &Ling3Config) -> [usize; 4] {
    let (h, lat, nope, v) = (cfg.heads, cfg.kv_lora_rank, cfg.qk_nope_dim, cfg.v_head_dim);
    [h * lat * nope, h * lat * (nope / 64) * 4, h * v * lat, h * v * (lat / 64) * 4]
}

/// Rows of the fused MLA `w_qkv_a` (`q_lora + pad128(kv_lora + rope)`).
pub fn qkv_a_rows(cfg: &Ling3Config) -> usize {
    cfg.q_lora_rank + (cfg.kv_lora_rank + cfg.qk_rope_dim).div_ceil(BLOCK) * BLOCK
}

/// Fused-region names of one layer's attention prefix `a` (`model.layers.{L}.attention`).
pub fn qkv_a_name(a: &str) -> String { format!("{a}.qkv_a.weight") }
pub fn qkv_a_scale_name(a: &str) -> String { format!("{a}.qkv_a.weight_scale_inv") }
pub fn conv_name(a: &str) -> String { format!("{a}.conv.weight") }
pub fn kv_b_name(a: &str) -> String { format!("{a}.kv_b_proj.split") }

/// The split axis of a TP2-split tensor: output projections split their K (columns), every
/// other split tensor its leading axis; 1-D vectors split their bytes.
fn split_cut(name: &str, shape: &[usize], rank: usize, ranks: usize) -> Cut {
    if shape.len() < 2 || name.contains(".o_proj.") || name.contains(".down_proj.") { Cut::Cols { rank, ranks } }
    else { Cut::Rows { rank, ranks } }
}

/// The runtime target arena of coordinator `rank` of `ranks`, in checkpoint order with
/// every fused operand at the position of its first member. Planned and served from
/// this one list ([`crate::serving_capacity::WeightArenaLayout`] over `(name, bytes)`).
pub fn target_regions(cfg: &Ling3Config, tensors: &[(String, Vec<usize>, u64)], rank: usize, ranks: usize)
    -> Result<Vec<Region>> {
    regions(cfg, tensors, rank, ranks, target)
}

/// The native NextN arena (`ling3.mtp.weights`, whole on the head GPU), laid out exactly as
/// a target MLA layer's: fused `qkv_a`, per-head `kv_b` split, and every other tensor in its
/// own source dtype (BF16 `eh_proj` without a scale, BF16 norms, router and `g_proj`, FP8
/// block projections). The MTP layer's attention runs the target's MLA programs verbatim.
pub fn mtp_regions(cfg: &Ling3Config, tensors: &[(String, Vec<usize>, u64)], ranks: usize) -> Result<Vec<Region>> {
    regions(cfg, tensors, head_rank(ranks), ranks, |part| part == Part::Mtp)
}

fn regions(cfg: &Ling3Config, tensors: &[(String, Vec<usize>, u64)], rank: usize, ranks: usize,
    which: impl Fn(Part) -> bool) -> Result<Vec<Region>> {
    ensure!(matches!(ranks, 1 | 2) && rank < ranks, "Ling target arena of rank {rank} of {ranks}");
    let shape_of = |name: &str| tensors.iter().find(|(n, _, _)| n == name).map(|(_, shape, bytes)| (shape, *bytes))
        .with_context(|| format!("Ling checkpoint lacks {name}"));
    let mut out = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    for (name, shape, bytes) in tensors {
        let Some(part) = part(cfg, name) else { continue };
        if !which(part) { continue; }
        let Some(share) = share(cfg, part, name, ranks) else { continue };
        if rank_bytes(share, *bytes, rank, ranks, name)? == 0 { continue; }
        let attention = name.rsplit_once(".attention.").map(|(layer, _)| format!("{layer}.attention"));
        let member = |stem: &str| name.ends_with(&format!(".attention.{stem}"));
        let region = match (&attention, part) {
            (Some(a), Part::Attention { .. } | Part::Mtp) if member("q_a_proj.weight") || member("kv_a_proj_with_mqa.weight") => {
                let (q_a, kv_a) = (format!("{a}.q_a_proj.weight"), format!("{a}.kv_a_proj_with_mqa.weight"));
                let (q_shape, _) = shape_of(&q_a)?;
                let (kv_shape, _) = shape_of(&kv_a)?;
                ensure!(q_shape[..] == [cfg.q_lora_rank, cfg.hidden]
                    && kv_shape[..] == [cfg.kv_lora_rank + cfg.qk_rope_dim, cfg.hidden],
                    "{a}: q_a {q_shape:?} / kv_a {kv_shape:?} differ from the config");
                let pad = qkv_a_rows(cfg) - cfg.q_lora_rank - kv_shape[0];
                Region { name: qkv_a_name(a), bytes: qkv_a_rows(cfg) * cfg.hidden, fill: Fill::QkvA { q_a, kv_a, pad } }
            }
            (Some(a), Part::Attention { .. } | Part::Mtp)
                if member("q_a_proj.weight_scale_inv") || member("kv_a_proj_with_mqa.weight_scale_inv") => {
                let (q_a, kv_a) = (format!("{a}.q_a_proj.weight_scale_inv"), format!("{a}.kv_a_proj_with_mqa.weight_scale_inv"));
                let bytes = shape_of(&q_a)?.1 + shape_of(&kv_a)?.1;
                Region { name: qkv_a_scale_name(a), bytes: usize::try_from(bytes)?, fill: Fill::QkvAScale { q_a, kv_a } }
            }
            (Some(a), Part::Attention { .. } | Part::Mtp) if ["q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight"].iter().any(|m| member(m)) => {
                let members = ["q", "k", "v"].map(|m| format!("{a}.{m}_conv1d.weight"));
                let mut channels = 0;
                for member in &members {
                    let (shape, _) = shape_of(member)?;
                    ensure!(shape.len() == 3 && shape[1] == 1 && shape[2] == cfg.conv_kernel && shape[0] % ranks == 0,
                        "{member}: {shape:?} is not a depthwise [channels, 1, {}] filter", cfg.conv_kernel);
                    channels += shape[0] / ranks;
                }
                let cut = if ranks == 1 { Cut::Whole } else { Cut::Rows { rank, ranks } };
                Region { name: conv_name(a), bytes: channels * cfg.conv_kernel * 4, fill: Fill::Conv { members, cut } }
            }
            (Some(a), Part::Attention { .. } | Part::Mtp) if member("kv_b_proj.weight") || member("kv_b_proj.weight_scale_inv") => {
                let (weight, scale) = (format!("{a}.kv_b_proj.weight"), format!("{a}.kv_b_proj.weight_scale_inv"));
                let (shape, _) = shape_of(&weight)?;
                ensure!(shape[..] == [cfg.heads * (cfg.qk_nope_dim + cfg.v_head_dim), cfg.kv_lora_rank]
                    && cfg.qk_nope_dim % 64 == 0 && cfg.kv_lora_rank % BLOCK == 0,
                    "{weight}: {shape:?} differs from the per-head nope|v split");
                Region { name: kv_b_name(a), bytes: kv_b_split_bytes(cfg).iter().sum(), fill: Fill::KvB { weight, scale } }
            }
            _ => {
                let cut = match share {
                    Share::Split => split_cut(name, shape, rank, ranks),
                    Share::Whole(_) | Share::Replicated => Cut::Whole,
                };
                if let Cut::Rows { .. } = cut {
                    ensure!(shape[0] % ranks == 0, "{name}: {shape:?} rows do not split over {ranks} ranks");
                }
                Region { name: name.clone(), bytes: usize::try_from(rank_bytes(share, *bytes, rank, ranks, name)?)?,
                    fill: Fill::Tensor { name: name.clone(), cut } }
            }
        };
        if seen.insert(region.name.clone()) { out.push(region); }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> Ling3Config {
        Ling3Config::from_hf(&serde_json::from_str(include_str!("fixtures/config.json")).unwrap()).unwrap()
    }

    #[test]
    fn names_parse_to_their_roles() {
        let cfg = cfg();
        assert_eq!(part(&cfg, EMBEDDING), Some(Part::Embedding));
        assert_eq!(part(&cfg, "model.layers.3.mlp.gate_proj.weight"), Some(Part::Dense { layer: 3 }));
        assert_eq!(part(&cfg, "model.layers.4.mlp.gate.expert_bias"), Some(Part::Router { layer: 4 }));
        assert_eq!(part(&cfg, "model.layers.4.mlp.experts.511.up_proj.weight_scale_inv"),
            Some(Part::Routed { layer: 4, expert: 511 }));
        assert_eq!(part(&cfg, "model.layers.72.eh_proj.weight"), Some(Part::Mtp));
        assert_eq!(part(&cfg, "model.layers.72.mlp.experts.3.down_proj.weight"), Some(Part::MtpRouted { expert: 3 }));
        assert_eq!(part(&cfg, "model.layers.3.mlp.experts.0.up_proj.weight"), None);
        assert_eq!(part(&cfg, "model.layers.73.input_layernorm.weight"), None);
        assert_eq!(part(&cfg, "linear_proj.2.bias"), Some(Part::Vision));
    }

    #[test]
    fn tp2_shares_split_kda_and_ffn_and_give_mla_one_owner() {
        let cfg = cfg();
        let kda = "model.layers.0.attention.q_proj.weight";
        assert_eq!(share(&cfg, Part::Attention { layer: 0 }, kda, 2), Some(Share::Split));
        assert_eq!(share(&cfg, Part::Attention { layer: 0 }, "model.layers.0.attention.o_norm.weight", 2),
            Some(Share::Replicated));
        assert_eq!(share(&cfg, Part::Attention { layer: 7 }, "model.layers.7.attention.q_b_proj.weight", 2),
            Some(Share::Whole(0)));
        assert_eq!(share(&cfg, Part::Attention { layer: 15 }, "model.layers.15.attention.q_b_proj.weight", 2),
            Some(Share::Whole(1)));
        assert_eq!(share(&cfg, Part::Head, HEAD, 2), Some(Share::Whole(1)));
        assert_eq!(rank_bytes(Share::Split, 8192 * 4096, 1, 2, kda).unwrap(), 4096 * 4096);
        assert!(rank_bytes(Share::Split, 3, 0, 2, kda).is_err());
    }

    /// FP8 and EXL3 K4 members slice by their intermediate axis only.
    #[test]
    fn expert_slices_keep_exact_block_fractions() {
        // FP8 gate [1280, 4096] + scale [10, 32]; down [4096, 1280] + scale [32, 10].
        assert_eq!(slice_bytes("w", &[1280, 4096], 1280 * 4096, 1280, 256).unwrap(), 256 * 4096);
        assert_eq!(slice_bytes("s", &[10, 32], 10 * 32 * 4, 1280, 384).unwrap(), 3 * 32 * 4);
        assert_eq!(slice_bytes("d", &[4096, 1280], 4096 * 1280, 1280, 640).unwrap(), 4096 * 640);
        // EXL3 K4 gate trellis [K/16, N/16, 64] I16, suh [K], svh [N]; marker [].
        assert_eq!(slice_bytes("x.trellis", &[256, 80, 64], 256 * 80 * 64 * 2, 1280, 128).unwrap(), 256 * 8 * 64 * 2);
        assert_eq!(slice_bytes("suh", &[4096], 8192, 1280, 128).unwrap(), 8192);
        assert_eq!(slice_bytes("svh", &[1280], 2560, 1280, 128).unwrap(), 256);
        assert_eq!(slice_bytes("mul1", &[], 4, 1280, 128).unwrap(), 4);
        assert!(slice_bytes("bad", &[1280, 10], 1, 1280, 128).is_err());
        assert!(slice_bytes("odd", &[1280], 2560, 1280, 100).is_err());
    }

    /// The expert-width question (#502): 1280 = ten 128-row blocks. TP 2, 5 and 10
    /// slice evenly; TP 3, 4, 6, 7 and 8 rotate whole blocks by layer, which
    /// balances the 68 routed layers to within two blocks (TP6: 112..=114 of 680).
    #[test]
    fn spark_worlds_slice_whole_blocks_balanced_over_routed_layers() {
        let cfg = cfg();
        for world in 1..=8usize {
            let mut blocks = vec![0usize; world];
            for layer in cfg.routed_layers() {
                let widths: Vec<usize> = (0..world).map(|rank|
                    cuteafd_core::tp_units::LayerShard::new(1280, BLOCK, layer, world, rank).unwrap().width).collect();
                assert_eq!(widths.iter().sum::<usize>(), 1280);
                for (rank, width) in widths.iter().enumerate() { blocks[rank] += width / BLOCK; }
            }
            let (low, high) = (*blocks.iter().min().unwrap(), *blocks.iter().max().unwrap());
            assert!(high - low <= 2, "TP{world}: {blocks:?}");
            if [1, 2, 5].contains(&world) { assert_eq!(low, high); }
        }
        assert_eq!(cuteafd_core::tp_units::LayerShard::new(1280, BLOCK, 4, 4, 0).unwrap().width, 384);
    }

    /// Headers of one KDA layer (0) and one MLA layer (7) of the release shapes.
    fn attention_headers(cfg: &Ling3Config) -> Vec<(String, Vec<usize>, u64)> {
        let fp8 = |name: &str, n: usize, k: usize| [(format!("{name}.weight"), vec![n, k], (n * k) as u64),
            (format!("{name}.weight_scale_inv"), vec![n.div_ceil(128), k / 128], (n.div_ceil(128) * (k / 128) * 4) as u64)];
        let (h, d) = (cfg.hidden, cfg.kda_width());
        let mut out = vec![];
        let a = "model.layers.0.attention";
        for proj in ["q_proj", "k_proj", "v_proj", "f_proj", "g_proj"] { out.extend(fp8(&format!("{a}.{proj}"), d, h)); }
        out.extend(fp8(&format!("{a}.o_proj"), h, d));
        for conv in ["q_conv1d", "k_conv1d", "v_conv1d"] { out.push((format!("{a}.{conv}.weight"), vec![d, 1, 4], (d * 8) as u64)); }
        out.push((format!("{a}.A_log"), vec![64], 256));
        out.push((format!("{a}.dt_bias"), vec![d], (d * 4) as u64));
        let m = "model.layers.7.attention";
        out.extend(fp8(&format!("{m}.kv_a_proj_with_mqa"), 576, h));
        out.extend(fp8(&format!("{m}.kv_b_proj"), 64 * 256, 512));
        out.extend(fp8(&format!("{m}.q_a_proj"), 1536, h));
        out.push((format!("{m}.g_proj.weight"), vec![64, h], (64 * h * 2) as u64));
        out
    }

    /// Fused regions sit at their first member and carry the kernels' exact extents;
    /// the arena extent is the planner's (`WeightArenaLayout` over the same list).
    #[test]
    fn target_regions_fuse_qkv_a_conv_and_kv_b_and_split_by_share() {
        let cfg = cfg();
        let headers = attention_headers(&cfg);
        let one = target_regions(&cfg, &headers, 0, 1).unwrap();
        let names: Vec<&str> = one.iter().map(|r| r.name.as_str()).collect();
        let conv = conv_name("model.layers.0.attention");
        let qkv_a = qkv_a_name("model.layers.7.attention");
        let at = |name: &str| names.iter().position(|n| *n == name).unwrap();
        // Checkpoint order, fused regions where their first member was.
        assert!(at("model.layers.0.attention.o_proj.weight_scale_inv") < at(&conv));
        assert!(at(&conv) < at("model.layers.0.attention.A_log"));
        // kv_a (the first fused member) precedes kv_b and q_a in these headers.
        assert!(at(&qkv_a) < at(&qkv_a_scale_name("model.layers.7.attention"))
            && at(&qkv_a_scale_name("model.layers.7.attention")) < at(&kv_b_name("model.layers.7.attention")));
        let region = |name: &str| one.iter().find(|r| r.name == name).unwrap();
        // w_qkv_a [2176, 4096] (q_a 1536 + kv_a 576 + 64 zero rows), grid [17, 32].
        assert_eq!(region(&qkv_a).bytes, 2176 * 4096);
        assert_eq!(region(&qkv_a).fill, Fill::QkvA { q_a: "model.layers.7.attention.q_a_proj.weight".into(),
            kv_a: "model.layers.7.attention.kv_a_proj_with_mqa.weight".into(), pad: 64 });
        assert_eq!(region(&qkv_a_scale_name("model.layers.7.attention")).bytes, 17 * 32 * 4);
        // conv F32 [3 x 8192, 4]; kv_b uk|s_uk|uv|s_uv.
        assert_eq!(region(&conv).bytes, 3 * 8192 * 4 * 4);
        assert_eq!(kv_b_split_bytes(&cfg), [64 * 512 * 128, 64 * 512 * 2 * 4, 64 * 128 * 512, 64 * 128 * 8 * 4]);
        assert!(names.iter().all(|n| !n.contains("q_conv1d") && !n.contains("kv_b_proj.weight") && !n.contains("q_a_proj")));
        // TP2: KDA rows halve, o_proj splits its K bytes, MLA layer 7 stays whole on rank 0.
        let pair = [target_regions(&cfg, &headers, 0, 2).unwrap(), target_regions(&cfg, &headers, 1, 2).unwrap()];
        let find = |rank: usize, name: &str| pair[rank].iter().find(|r| r.name == name).cloned();
        let q = find(1, "model.layers.0.attention.q_proj.weight").unwrap();
        assert_eq!((q.bytes, q.fill), (4096 * 4096, Fill::Tensor { name: q.name.clone(), cut: Cut::Rows { rank: 1, ranks: 2 } }));
        assert_eq!(find(0, "model.layers.0.attention.o_proj.weight").unwrap().fill,
            Fill::Tensor { name: "model.layers.0.attention.o_proj.weight".into(), cut: Cut::Cols { rank: 0, ranks: 2 } });
        assert_eq!(find(1, "model.layers.0.attention.dt_bias").unwrap().bytes, 4096 * 4);
        assert_eq!(find(0, &conv).unwrap().bytes, 3 * 4096 * 4 * 4);
        assert!(find(0, &qkv_a).is_some() && find(1, &qkv_a).is_none());
        // The extent the planner charges is the extent the runtime mounts.
        let layout = crate::serving_capacity::WeightArenaLayout::new("t", one.iter().map(|r| (r.name.clone(), r.bytes))).unwrap();
        let mut packed = Packed::default();
        for r in &one { packed.push(r.bytes as u64); }
        assert_eq!(layout.bytes() as u64, packed.bytes());
    }

    /// The NextN arena: the MTP layer's attention fused exactly like a target MLA layer, every
    /// other tensor whole in its source dtype, on the head GPU only; never in a target arena.
    #[test]
    fn mtp_regions_fuse_layer_72_like_a_target_mla_layer_on_the_head_gpu() {
        let cfg = cfg();
        let h = cfg.hidden;
        let fp8 = |name: &str, n: usize, k: usize| vec![(format!("{name}.weight"), vec![n, k], (n * k) as u64),
            (format!("{name}.weight_scale_inv"), vec![n.div_ceil(128), k.div_ceil(128)],
                (n.div_ceil(128) * k.div_ceil(128) * 4) as u64)];
        let m = "model.layers.72";
        let a = format!("{m}.attention");
        let mut headers = vec![(format!("{m}.eh_proj.weight"), vec![h, 2 * h], (h * 2 * h * 2) as u64)];
        for norm in ["enorm", "hnorm", "final_layernorm", "input_layernorm", "post_attention_layernorm"] {
            headers.push((format!("{m}.{norm}.weight"), vec![h], (h * 2) as u64));
        }
        headers.extend(fp8(&format!("{a}.q_a_proj"), 1536, h));
        headers.extend(fp8(&format!("{a}.kv_a_proj_with_mqa"), 576, h));
        headers.extend(fp8(&format!("{a}.kv_b_proj"), 64 * 256, 512));
        headers.push((format!("{a}.g_proj.weight"), vec![64, h], (64 * h * 2) as u64));
        headers.push((format!("{m}.mlp.gate.weight"), vec![512, h], (512 * h * 2) as u64));
        headers.extend(fp8(&format!("{m}.mlp.shared_experts.gate_proj"), 1280, h));
        headers.extend(fp8(&format!("{m}.mlp.experts.0.gate_proj"), 1280, h));
        for ranks in [1, 2] {
            let mtp = mtp_regions(&cfg, &headers, ranks).unwrap();
            let region = |name: &str| mtp.iter().find(|r| r.name == name).unwrap_or_else(|| panic!("{name}"));
            assert_eq!(region(&qkv_a_name(&a)).bytes, 2176 * h);
            assert_eq!(region(&kv_b_name(&a)).bytes, kv_b_split_bytes(&cfg).iter().sum::<usize>());
            // BF16 eh_proj lands whole without a scale; the router and g_proj stay BF16.
            let eh = region(&format!("{m}.eh_proj.weight"));
            assert_eq!((eh.bytes, &eh.fill), (h * 2 * h * 2,
                &Fill::Tensor { name: format!("{m}.eh_proj.weight"), cut: Cut::Whole }));
            assert!(mtp.iter().all(|r| !r.name.contains("eh_proj.weight_scale_inv") && !r.name.contains(".experts.")));
            assert_eq!(region(&format!("{m}.mlp.gate.weight")).bytes, 512 * h * 2);
            assert!(mtp.iter().all(|r| !matches!(r.fill, Fill::Tensor { cut: Cut::Rows { .. } | Cut::Cols { .. }, .. })));
            // The other rank of a pair holds nothing of it; no target arena names it.
            if ranks == 2 { assert!(regions(&cfg, &headers, 0, 2, |part| part == Part::Mtp).unwrap().is_empty()); }
            for rank in 0..ranks { assert!(target_regions(&cfg, &headers, rank, ranks).unwrap().is_empty()); }
        }
    }

    #[test]
    fn packed_extent_matches_the_shared_arena() {
        let sizes = [1000u64, 256, 7, 300];
        let mut packed = Packed::default();
        for size in sizes { packed.push(size); }
        let arena = crate::serving_capacity::WeightArenaLayout::new("t",
            sizes.iter().enumerate().map(|(i, &n)| (format!("t{i}"), n as usize))).unwrap();
        assert_eq!(packed.bytes(), arena.bytes() as u64);
        let mut split = Packed::default();
        split.push(1000); split.push(256);
        let mut rest = Packed::default();
        rest.push(7); rest.push(300);
        split.extend(rest);
        assert_eq!(split, packed);
    }
}
