//! Byte-exact `u64`-checked extent planner and half-part slicer for MAGI-2 Multi-Head MoE
//! (`part_p`, `a = 256*(h%2) + e`) and coalesced Shard-1 router slices (`18.03515625 MiB`/head).

use crate::abi::MAGI_MOE_WEIGHT_ALIGN;
use crate::config::{
    routed_layer_shard_filename, shard_filename, CoreError, DOWN_QWEIGHT_HEAD_BYTES,
    DOWN_SCALES_HEAD_BYTES, GATE_UP_QWEIGHT_HEAD_BYTES, GATE_UP_SCALES_HEAD_BYTES,
    MOE_LAYER_END, MOE_LAYER_START, NUM_MOE_HEADS, NUM_MOE_LAYERS, ROUTED_HEAD_ALL_LAYERS_BYTES,
    ROUTER_BIAS_HEAD_LAYER_BYTES, ROUTER_HEAD_ALL_LAYERS_BYTES, ROUTER_WEIGHT_HEAD_LAYER_BYTES,
};
use crate::safetensors_meta::SafetensorsHeader;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use thiserror::Error;

pub const fn align_up_u64(value: u64, align: u64) -> Result<u64, ExtentPlanError> {
    if align == 0 || !align.is_power_of_two() {
        return Err(ExtentPlanError::InvalidAlignment(align));
    }
    let mask = align - 1;
    match value.checked_add(mask) {
        Some(v) => Ok(v & !mask),
        None => Err(ExtentPlanError::Overflow("align_up_u64")),
    }
}

#[derive(Debug, Error)]
pub enum ExtentPlanError {
    #[error("invalid alignment {0}")]
    InvalidAlignment(u64),
    #[error("invalid head assignment: {0}")]
    InvalidAssignment(String),
    #[error("checked u64 overflow in {0}")]
    Overflow(&'static str),
    #[error("core metadata error: {0}")]
    Core(#[from] CoreError),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DeviceRank {
    Rtx(u8),
    Spark(u8),
}

impl std::fmt::Display for DeviceRank {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Rtx(r) => write!(f, "rtx{r}"),
            Self::Spark(s) => write!(f, "spark{s}"),
        }
    }
}

impl Serialize for DeviceRank {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for DeviceRank {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        if let Some(rest) = s.strip_prefix("rtx") {
            let idx: u8 = rest.parse().map_err(serde::de::Error::custom)?;
            Ok(Self::Rtx(idx))
        } else if let Some(rest) = s.strip_prefix("spark") {
            let idx: u8 = rest.parse().map_err(serde::de::Error::custom)?;
            Ok(Self::Spark(idx))
        } else {
            Err(serde::de::Error::custom(format!(
                "invalid DeviceRank {s:?} (expected rtxN or sparkN)"
            )))
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ArenaKind {
    RtxLocalExperts,
    RtxLocalRouters,
    SparkExperts,
    SparkRouters,
}

/// Complete, disjoint static whole-head ownership map covering all 16 global MoE heads (`0..16`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeadAssignment {
    pub rtx_count: u8,
    pub spark_count: u8,
    pub heads_rtx: u8,
    pub heads_spark: u8,
    /// Ordered, strictly ascending global head ids owned by each device rank.
    pub rank_heads: BTreeMap<DeviceRank, Vec<u8>>,
}

impl HeadAssignment {
    /// Builds a pure AFD `0+16` assignment across `spark_count` Sparks using quotient+remainder.
    pub fn pure_afd_sparks(rtx_count: u8, spark_count: u8) -> Result<Self, ExtentPlanError> {
        Self::heterogeneous(rtx_count, 0, spark_count)
    }

    /// Builds a heterogeneous `H_rtx + H_spark = 16` static whole-head assignment:
    /// - Heads `[0..heads_rtx)` are partitioned by quotient+remainder across `Rtx(0..rtx_count)`
    /// - Heads `[heads_rtx..16)` are partitioned by quotient+remainder across `Spark(0..spark_count)`
    /// Matches Astra RFC §3 & §6 verbatim (`0+16`, `4+12`, `6+10`, 4/6/8 Sparks, or general counts).
    pub fn heterogeneous(
        rtx_count: u8,
        heads_rtx: u8,
        spark_count: u8,
    ) -> Result<Self, ExtentPlanError> {
        if rtx_count == 0 {
            return Err(ExtentPlanError::InvalidAssignment(
                "rtx_count must be >= 1".into(),
            ));
        }
        if heads_rtx as usize > NUM_MOE_HEADS {
            return Err(ExtentPlanError::InvalidAssignment(format!(
                "heads_rtx={heads_rtx} exceeds {NUM_MOE_HEADS}"
            )));
        }
        let heads_spark = (NUM_MOE_HEADS as u8) - heads_rtx;
        if heads_spark > 0 && spark_count == 0 {
            return Err(ExtentPlanError::InvalidAssignment(
                "heads_spark > 0 requires spark_count >= 1".into(),
            ));
        }

        let mut rank_heads: BTreeMap<DeviceRank, Vec<u8>> = BTreeMap::new();
        let mut cursor = 0u8;

        // RTX local heads: [0, heads_rtx)
        if heads_rtx > 0 {
            let base = heads_rtx / rtx_count;
            let rem = heads_rtx % rtx_count;
            for r in 0..rtx_count {
                let count = base + u8::from(r < rem);
                let mut heads = Vec::with_capacity(count as usize);
                for _ in 0..count {
                    heads.push(cursor);
                    cursor += 1;
                }
                rank_heads.insert(DeviceRank::Rtx(r), heads);
            }
        } else {
            for r in 0..rtx_count {
                rank_heads.insert(DeviceRank::Rtx(r), Vec::new());
            }
        }

        // Spark remote heads: [heads_rtx, 16)
        if spark_count > 0 {
            let base = heads_spark / spark_count;
            let rem = heads_spark % spark_count;
            for s in 0..spark_count {
                let count = base + u8::from(s < rem);
                let mut heads = Vec::with_capacity(count as usize);
                for _ in 0..count {
                    heads.push(cursor);
                    cursor += 1;
                }
                rank_heads.insert(DeviceRank::Spark(s), heads);
            }
        }

        let assignment = Self {
            rtx_count,
            spark_count,
            heads_rtx,
            heads_spark,
            rank_heads,
        };
        assignment.validate()?;
        Ok(assignment)
    }

    pub fn validate(&self) -> Result<(), ExtentPlanError> {
        if self.heads_rtx as usize + self.heads_spark as usize != NUM_MOE_HEADS {
            return Err(ExtentPlanError::InvalidAssignment(format!(
                "heads_rtx ({}) + heads_spark ({}) != {NUM_MOE_HEADS}",
                self.heads_rtx, self.heads_spark
            )));
        }
        let mut seen = BTreeSet::new();
        for (rank, heads) in &self.rank_heads {
            for w in heads.windows(2) {
                if w[0] >= w[1] {
                    return Err(ExtentPlanError::InvalidAssignment(format!(
                        "rank {rank} heads not strictly ascending: {heads:?}"
                    )));
                }
            }
            for &h in heads {
                if h as usize >= NUM_MOE_HEADS {
                    return Err(ExtentPlanError::InvalidAssignment(format!(
                        "rank {rank} head {h} out of range 0..{NUM_MOE_HEADS}"
                    )));
                }
                if !seen.insert(h) {
                    return Err(ExtentPlanError::InvalidAssignment(format!(
                        "duplicate global head {h} assigned to {rank}"
                    )));
                }
            }
        }
        if seen.len() != NUM_MOE_HEADS {
            return Err(ExtentPlanError::InvalidAssignment(format!(
                "incomplete head coverage: got {} of {NUM_MOE_HEADS}",
                seen.len()
            )));
        }
        Ok(())
    }

    pub fn head_mask_for(&self, rank: DeviceRank) -> u16 {
        self.rank_heads
            .get(&rank)
            .map(|hs| hs.iter().fold(0u16, |m, &h| m | (1u16 << h)))
            .unwrap_or(0)
    }

    pub fn max_heads_per_spark(&self) -> u8 {
        self.rank_heads
            .iter()
            .filter_map(|(rank, hs)| match rank {
                DeviceRank::Spark(_) => Some(hs.len() as u8),
                DeviceRank::Rtx(_) => None,
            })
            .max()
            .unwrap_or(0)
    }

    pub fn max_heads_per_rtx(&self) -> u8 {
        self.rank_heads
            .iter()
            .filter_map(|(rank, hs)| match rank {
                DeviceRank::Rtx(_) => Some(hs.len() as u8),
                DeviceRank::Spark(_) => None,
            })
            .max()
            .unwrap_or(0)
    }

    /// True when every device rank owns only complete aligned 2-head parts `(2p, 2p+1)` with zero half-part splits.
    pub fn is_whole_part_aligned(&self) -> bool {
        self.rank_heads.values().all(|hs| {
            hs.len() % 2 == 0
                && hs
                    .chunks_exact(2)
                    .all(|pair| pair[0] % 2 == 0 && pair[1] == pair[0] + 1)
        })
    }
}

/// One byte-exact copy extent `(shard, file_offset, byte_len, rank, arena_offset)`
/// suitable for both `cuteafd-loader-io::ExpertReader::read_extents` and SparkNest `push_load`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CopyExtent {
    pub shard_index: u16,
    pub shard_name: String,
    pub file_offset: u64,
    pub byte_len: u64,
    pub rank: DeviceRank,
    pub arena_kind: ArenaKind,
    pub arena_offset: u64,
    pub layer_idx: u16,
    pub description: String,
}

/// Exact 256B-aligned (weights) and 16B-aligned (router) arena offsets for one `(rank, layer, head)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeadArenaLayout {
    pub rank: DeviceRank,
    pub layer_idx: u16,
    pub global_head_id: u8,
    pub part_idx: u8,
    pub half_idx: u8,
    pub w_gate_up_qweight_offset: u64,
    pub w_gate_up_scales_offset: u64,
    pub w_down_qweight_offset: u64,
    pub w_down_scales_offset: u64,
    pub router_weight_offset: u64,
    pub router_bias_offset: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RankArenaSummary {
    pub rank: DeviceRank,
    pub heads: Vec<u8>,
    pub head_mask: u16,
    pub expert_arena_bytes: u64,
    pub router_arena_bytes: u64,
    pub raw_extent_count: usize,
    pub coalesced_extent_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExtentPlan {
    pub assignment: HeadAssignment,
    pub extents: Vec<CopyExtent>,
    pub head_layouts: Vec<HeadArenaLayout>,
    pub rank_summaries: BTreeMap<DeviceRank, RankArenaSummary>,
}

/// Source of per-shard tensor file offsets for extent planning.
pub enum OffsetSource<'a> {
    /// Real parsed safetensors headers (keyed by 1-based shard index `1..=37`).
    Headers(&'a BTreeMap<u16, SafetensorsHeader>),
    /// Deterministic canonical synthetic offsets (using RFC §1 data bases: 89488 for Shard 1, 4400 for Shards 2..37)
    /// when planning offline before all 37 shards are on local disk.
    CanonicalSynthetic,
}

fn canonical_routed_tensor_file_offset(part: usize, matrix: &str, suffix: &str) -> Result<u64, ExtentPlanError> {
    // Matches synthetic / real layout order: W_down.qweight, W_down.scales, W_gate_up.qweight, W_gate_up.scales
    let base: u64 = 4400;
    let part_u64 = part as u64;
    let down_q_part = 2 * DOWN_QWEIGHT_HEAD_BYTES;
    let down_s_part = 2 * DOWN_SCALES_HEAD_BYTES;
    let gu_q_part = 2 * GATE_UP_QWEIGHT_HEAD_BYTES;
    let gu_s_part = 2 * GATE_UP_SCALES_HEAD_BYTES;
    let stride_down_pair = down_q_part + down_s_part;
    let stride_gu_pair = gu_q_part + gu_s_part;
    let all_down = 8 * stride_down_pair;
    let rel = match (matrix, suffix) {
        ("W_down", "qweight") => part_u64 * stride_down_pair,
        ("W_down", "scales_swizzled") => part_u64 * stride_down_pair + down_q_part,
        ("W_gate_up", "qweight") => all_down + part_u64 * stride_gu_pair,
        ("W_gate_up", "scales_swizzled") => all_down + part_u64 * stride_gu_pair + gu_q_part,
        _ => return Err(ExtentPlanError::InvalidAssignment(format!("unknown matrix/suffix {matrix}.{suffix}"))),
    };
    base.checked_add(rel).ok_or(ExtentPlanError::Overflow("canonical routed file offset"))
}

fn canonical_router_tensor_file_offset(layer_idx: usize, is_bias: bool) -> Result<u64, ExtentPlanError> {
    let base: u64 = 89_488;
    let l = (layer_idx - MOE_LAYER_START) as u64;
    let layer_router_bytes = 16 * (ROUTER_WEIGHT_HEAD_LAYER_BYTES + ROUTER_BIAS_HEAD_LAYER_BYTES);
    let rel = l * layer_router_bytes + if is_bias { 16 * ROUTER_WEIGHT_HEAD_LAYER_BYTES } else { 0 };
    base.checked_add(rel).ok_or(ExtentPlanError::Overflow("canonical router file offset"))
}

/// Plans exact `u64`-checked `(shard, file_offset, byte_len, rank, arena_offset)` copy extents
/// for all owned NVFP4 expert heads (with independent Q/S half-part slicing `a = 256*(h%2)+e`)
/// and Shard-1 router slices (`18.03515625 MiB`/head across 36 layers), coalescing contiguous runs.
pub fn plan_routed_and_router_extents(
    assignment: &HeadAssignment,
    source: OffsetSource<'_>,
) -> Result<ExtentPlan, ExtentPlanError> {
    assignment.validate()?;

    let mut all_extents = Vec::new();
    let mut head_layouts = Vec::new();
    let mut rank_summaries = BTreeMap::new();

    for (&rank, heads) in &assignment.rank_heads {
        if heads.is_empty() {
            rank_summaries.insert(
                rank,
                RankArenaSummary {
                    rank,
                    heads: Vec::new(),
                    head_mask: 0,
                    expert_arena_bytes: 0,
                    router_arena_bytes: 0,
                    raw_extent_count: 0,
                    coalesced_extent_count: 0,
                },
            );
            continue;
        }
        let (expert_arena, router_arena) = match rank {
            DeviceRank::Rtx(_) => (ArenaKind::RtxLocalExperts, ArenaKind::RtxLocalRouters),
            DeviceRank::Spark(_) => (ArenaKind::SparkExperts, ArenaKind::SparkRouters),
        };

        let mut expert_cursor = 0u64;
        let mut router_cursor = 0u64;
        let mut rank_extents = Vec::new();

        for layer in MOE_LAYER_START..=MOE_LAYER_END {
            let shard_idx = layer as u16;
            let shard_name = routed_layer_shard_filename(layer);

            // Lay out each plane across owned heads in ascending head order so intact 2-head
            // parts `(2p, 2p+1)` occupy contiguous arena bytes AND coalesce into 1 extent!
            let mut per_head_gu_q = Vec::with_capacity(heads.len());
            let mut per_head_gu_s = Vec::with_capacity(heads.len());
            let mut per_head_dn_q = Vec::with_capacity(heads.len());
            let mut per_head_dn_s = Vec::with_capacity(heads.len());
            let mut per_head_rw = Vec::with_capacity(heads.len());
            let mut per_head_rb = Vec::with_capacity(heads.len());

            // Order planes identically to the shard layout so contiguous halves coalesce cleanly:
            // W_gate_up.qweight, W_gate_up.scales_swizzled, W_down.qweight, W_down.scales_swizzled.
            let plane_specs: [(&str, &str, u64, &mut Vec<u64>); 4] = [
                ("W_gate_up", "qweight", GATE_UP_QWEIGHT_HEAD_BYTES, &mut per_head_gu_q),
                ("W_gate_up", "scales_swizzled", GATE_UP_SCALES_HEAD_BYTES, &mut per_head_gu_s),
                ("W_down", "qweight", DOWN_QWEIGHT_HEAD_BYTES, &mut per_head_dn_q),
                ("W_down", "scales_swizzled", DOWN_SCALES_HEAD_BYTES, &mut per_head_dn_s),
            ];

            for (matrix, suffix, head_bytes, out_offsets) in plane_specs {
                for &h in heads {
                    let part = (h / 2) as usize;
                    let half = (h % 2) as u64;
                    let half_byte_offset = half
                        .checked_mul(head_bytes)
                        .ok_or(ExtentPlanError::Overflow("half_byte_offset"))?;
                    let tensor_name = format!(
                        "block.layers.{layer}.mlp.moe_mlp.{matrix}.part_{part}.{suffix}"
                    );
                    let file_offset = match source {
                        OffsetSource::Headers(hdrs) => {
                            let hdr = hdrs.get(&shard_idx).ok_or_else(|| {
                                ExtentPlanError::InvalidAssignment(format!(
                                    "missing header for routed shard {shard_idx}"
                                ))
                            })?;
                            hdr.file_offset(&tensor_name, half_byte_offset)?
                        }
                        OffsetSource::CanonicalSynthetic => {
                            let base = canonical_routed_tensor_file_offset(part, matrix, suffix)?;
                            base.checked_add(half_byte_offset)
                                .ok_or(ExtentPlanError::Overflow("routed file_offset"))?
                        }
                    };

                    expert_cursor = align_up_u64(expert_cursor, MAGI_MOE_WEIGHT_ALIGN)?;
                    let arena_offset = expert_cursor;
                    expert_cursor = expert_cursor
                        .checked_add(head_bytes)
                        .ok_or(ExtentPlanError::Overflow("expert_cursor"))?;
                    out_offsets.push(arena_offset);

                    rank_extents.push(CopyExtent {
                        shard_index: shard_idx,
                        shard_name: shard_name.clone(),
                        file_offset,
                        byte_len: head_bytes,
                        rank,
                        arena_kind: expert_arena,
                        arena_offset,
                        layer_idx: layer as u16,
                        description: format!("L{layer}.h{h}.{matrix}.{suffix}"),
                    });
                }
            }

            // Router weight & expert_bias slices from Shard 1 (16B aligned; every head slice is
            // 524,288 B / 1,024 B which are both exact multiples of 256 B too!).
            let s1_name = shard_filename(1);
            let rw_name = format!("block.layers.{layer}.mlp.moe_mlp.router.weight");
            let rb_name = format!("block.layers.{layer}.mlp.moe_mlp.router.expert_bias");

            for &h in heads {
                let inner_w = (h as u64)
                    .checked_mul(ROUTER_WEIGHT_HEAD_LAYER_BYTES)
                    .ok_or(ExtentPlanError::Overflow("router weight inner offset"))?;
                let file_offset = match source {
                    OffsetSource::Headers(hdrs) => {
                        let hdr = hdrs.get(&1).ok_or_else(|| {
                            ExtentPlanError::InvalidAssignment("missing Shard 1 header".into())
                        })?;
                        hdr.file_offset(&rw_name, inner_w)?
                    }
                    OffsetSource::CanonicalSynthetic => {
                        canonical_router_tensor_file_offset(layer, false)?
                            .checked_add(inner_w)
                            .ok_or(ExtentPlanError::Overflow("router weight file offset"))?
                    }
                };
                let arena_offset = router_cursor;
                router_cursor = router_cursor
                    .checked_add(ROUTER_WEIGHT_HEAD_LAYER_BYTES)
                    .ok_or(ExtentPlanError::Overflow("router_cursor"))?;
                per_head_rw.push(arena_offset);
                rank_extents.push(CopyExtent {
                    shard_index: 1,
                    shard_name: s1_name.clone(),
                    file_offset,
                    byte_len: ROUTER_WEIGHT_HEAD_LAYER_BYTES,
                    rank,
                    arena_kind: router_arena,
                    arena_offset,
                    layer_idx: layer as u16,
                    description: format!("L{layer}.h{h}.router.weight"),
                });
            }

            for &h in heads {
                let inner_b = (h as u64)
                    .checked_mul(ROUTER_BIAS_HEAD_LAYER_BYTES)
                    .ok_or(ExtentPlanError::Overflow("router bias inner offset"))?;
                let file_offset = match source {
                    OffsetSource::Headers(hdrs) => {
                        let hdr = hdrs.get(&1).ok_or_else(|| {
                            ExtentPlanError::InvalidAssignment("missing Shard 1 header".into())
                        })?;
                        hdr.file_offset(&rb_name, inner_b)?
                    }
                    OffsetSource::CanonicalSynthetic => {
                        canonical_router_tensor_file_offset(layer, true)?
                            .checked_add(inner_b)
                            .ok_or(ExtentPlanError::Overflow("router bias file offset"))?
                    }
                };
                let arena_offset = router_cursor;
                router_cursor = router_cursor
                    .checked_add(ROUTER_BIAS_HEAD_LAYER_BYTES)
                    .ok_or(ExtentPlanError::Overflow("router_cursor"))?;
                per_head_rb.push(arena_offset);
                rank_extents.push(CopyExtent {
                    shard_index: 1,
                    shard_name: s1_name.clone(),
                    file_offset,
                    byte_len: ROUTER_BIAS_HEAD_LAYER_BYTES,
                    rank,
                    arena_kind: router_arena,
                    arena_offset,
                    layer_idx: layer as u16,
                    description: format!("L{layer}.h{h}.router.expert_bias"),
                });
            }

            for (idx, &h) in heads.iter().enumerate() {
                head_layouts.push(HeadArenaLayout {
                    rank,
                    layer_idx: layer as u16,
                    global_head_id: h,
                    part_idx: h / 2,
                    half_idx: h % 2,
                    w_gate_up_qweight_offset: per_head_gu_q[idx],
                    w_gate_up_scales_offset: per_head_gu_s[idx],
                    w_down_qweight_offset: per_head_dn_q[idx],
                    w_down_scales_offset: per_head_dn_s[idx],
                    router_weight_offset: per_head_rw[idx],
                    router_bias_offset: per_head_rb[idx],
                });
            }
        }

        // Exact accounting invariants:
        let expected_expert = (heads.len() as u64) * ROUTED_HEAD_ALL_LAYERS_BYTES;
        let expected_router = (heads.len() as u64) * ROUTER_HEAD_ALL_LAYERS_BYTES;
        debug_assert_eq!(expert_cursor, expected_expert);
        debug_assert_eq!(router_cursor, expected_router);

        let raw_extent_count = rank_extents.len();
        let coalesced = coalesce_extents(rank_extents)?;
        let coalesced_extent_count = coalesced.len();
        all_extents.extend(coalesced);

        rank_summaries.insert(
            rank,
            RankArenaSummary {
                rank,
                heads: heads.clone(),
                head_mask: assignment.head_mask_for(rank),
                expert_arena_bytes: expert_cursor,
                router_arena_bytes: router_cursor,
                raw_extent_count,
                coalesced_extent_count,
            },
        );
    }

    debug_assert_eq!(head_layouts.len(), NUM_MOE_LAYERS * NUM_MOE_HEADS);

    Ok(ExtentPlan {
        assignment: assignment.clone(),
        extents: all_extents,
        head_layouts,
        rank_summaries,
    })
}

/// Coalesces consecutive copy extents that are adjacent in BOTH shard file offset and target arena offset.
fn coalesce_extents(mut extents: Vec<CopyExtent>) -> Result<Vec<CopyExtent>, ExtentPlanError> {
    extents.sort_by_key(|e| (e.rank, e.arena_kind, e.shard_index, e.file_offset, e.arena_offset));
    let mut out: Vec<CopyExtent> = Vec::with_capacity(extents.len());
    for ext in extents {
        if let Some(last) = out.last_mut() {
            let last_file_end = last
                .file_offset
                .checked_add(last.byte_len)
                .ok_or(ExtentPlanError::Overflow("coalesce file end"))?;
            let last_arena_end = last
                .arena_offset
                .checked_add(last.byte_len)
                .ok_or(ExtentPlanError::Overflow("coalesce arena end"))?;
            if last.rank == ext.rank
                && last.arena_kind == ext.arena_kind
                && last.shard_index == ext.shard_index
                && last_file_end == ext.file_offset
                && last_arena_end == ext.arena_offset
            {
                last.byte_len = last
                    .byte_len
                    .checked_add(ext.byte_len)
                    .ok_or(ExtentPlanError::Overflow("coalesce byte_len"))?;
                last.description = format!("{}..{}", last.description, ext.description);
                continue;
            }
        }
        out.push(ext);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ROUTED_TOTAL_BYTES;
    use crate::safetensors_meta::{
        build_synthetic_routed_header_bytes, build_synthetic_shard1_header_bytes,
        parse_header_from_reader,
    };
    use std::io::Cursor;

    #[test]
    fn head_assignments_cover_all_topologies_exact() {
        // 1x RTX + 4 Sparks (0+16): 4 heads/Spark
        let a = HeadAssignment::pure_afd_sparks(1, 4).unwrap();
        assert_eq!(a.max_heads_per_spark(), 4);
        assert!(a.is_whole_part_aligned());

        // 1x RTX + 6 Sparks (0+16): 3,3,3,3,2,2
        let b = HeadAssignment::pure_afd_sparks(1, 6).unwrap();
        assert_eq!(b.rank_heads[&DeviceRank::Spark(0)], vec![0, 1, 2]);
        assert_eq!(b.rank_heads[&DeviceRank::Spark(4)], vec![12, 13]);
        assert_eq!(b.rank_heads[&DeviceRank::Spark(5)], vec![14, 15]);
        assert!(!b.is_whole_part_aligned()); // heads 2 & 3 split part_1

        // 2x RTX + 6 Sparks (4+12): exactly 1 intact 2-head part per device!
        let c = HeadAssignment::heterogeneous(2, 4, 6).unwrap();
        assert!(c.is_whole_part_aligned());
        assert_eq!(c.rank_heads[&DeviceRank::Rtx(0)], vec![0, 1]);
        assert_eq!(c.rank_heads[&DeviceRank::Rtx(1)], vec![2, 3]);
        assert_eq!(c.rank_heads[&DeviceRank::Spark(0)], vec![4, 5]);
        assert_eq!(c.rank_heads[&DeviceRank::Spark(5)], vec![14, 15]);

        // 2x RTX + 6 Sparks (6+10): 3/RTX + 2,2,2,2,1,1
        let d = HeadAssignment::heterogeneous(2, 6, 6).unwrap();
        assert_eq!(d.rank_heads[&DeviceRank::Rtx(0)], vec![0, 1, 2]);
        assert_eq!(d.rank_heads[&DeviceRank::Rtx(1)], vec![3, 4, 5]);
        assert_eq!(d.rank_heads[&DeviceRank::Spark(0)], vec![6, 7]);
        assert_eq!(d.rank_heads[&DeviceRank::Spark(5)], vec![15]);
    }

    #[test]
    fn extent_plan_coalesces_intact_parts_and_slices_half_parts_independently() {
        // Test with real parsed synthetic headers across all 37 shards!
        let mut hdrs = BTreeMap::new();
        let s1 = parse_header_from_reader(
            Cursor::new(build_synthetic_shard1_header_bytes()),
            shard_filename(1),
            None,
        )
        .unwrap();
        hdrs.insert(1u16, s1);
        for l in MOE_LAYER_START..=MOE_LAYER_END {
            let h = parse_header_from_reader(
                Cursor::new(build_synthetic_routed_header_bytes(l)),
                routed_layer_shard_filename(l),
                None,
            )
            .unwrap();
            hdrs.insert(l as u16, h);
        }

        // 4+12 on 2x RTX + 6 Sparks: every rank has 2 heads (1 intact part)
        let assign = HeadAssignment::heterogeneous(2, 4, 6).unwrap();
        let plan = plan_routed_and_router_extents(&assign, OffsetSource::Headers(&hdrs)).unwrap();

        let total_expert: u64 = plan
            .rank_summaries
            .values()
            .map(|s| s.expert_arena_bytes)
            .sum();
        assert_eq!(total_expert, ROUTED_TOTAL_BYTES);
        let total_router: u64 = plan
            .rank_summaries
            .values()
            .map(|s| s.router_arena_bytes)
            .sum();
        assert_eq!(total_router, 16 * ROUTER_HEAD_ALL_LAYERS_BYTES);

        // Each rank owns 2 consecutive heads => per layer: 4 coalesced expert planes + 2 coalesced router slices = 6/layer * 36 = 216!
        for summary in plan.rank_summaries.values() {
            assert_eq!(summary.expert_arena_bytes, 2 * ROUTED_HEAD_ALL_LAYERS_BYTES);
            assert_eq!(summary.router_arena_bytes, 2 * ROUTER_HEAD_ALL_LAYERS_BYTES);
            assert_eq!(summary.raw_extent_count, 36 * 2 * 6); // 432 raw
            assert_eq!(summary.coalesced_extent_count, 36 * 6); // 216 coalesced (exact 2x reduction!)
        }

        // Half-part split test: 1x RTX + 6 Sparks (0+16) splits part_1 across Spark 0 (head 2) and Spark 1 (head 3)
        let assign_split = HeadAssignment::pure_afd_sparks(1, 6).unwrap();
        let plan_split =
            plan_routed_and_router_extents(&assign_split, OffsetSource::Headers(&hdrs)).unwrap();
        let s0_h2_l2 = plan_split
            .head_layouts
            .iter()
            .find(|x| x.layer_idx == 2 && x.global_head_id == 2)
            .unwrap();
        let s1_h3_l2 = plan_split
            .head_layouts
            .iter()
            .find(|x| x.layer_idx == 2 && x.global_head_id == 3)
            .unwrap();
        assert_eq!(s0_h2_l2.rank, DeviceRank::Spark(0));
        assert_eq!(s0_h2_l2.part_idx, 1);
        assert_eq!(s0_h2_l2.half_idx, 0);
        assert_eq!(s1_h3_l2.rank, DeviceRank::Spark(1));
        assert_eq!(s1_h3_l2.part_idx, 1);
        assert_eq!(s1_h3_l2.half_idx, 1);
        // Verify Q and S offsets are independently advanced for half 1 in file extents!
        let s1_l2_gu_q = plan_split
            .extents
            .iter()
            .find(|e| {
                e.rank == DeviceRank::Spark(1)
                    && e.layer_idx == 2
                    && e.description.contains("h3.W_gate_up.qweight")
            })
            .unwrap();
        let s1_l2_gu_s = plan_split
            .extents
            .iter()
            .find(|e| {
                e.rank == DeviceRank::Spark(1)
                    && e.layer_idx == 2
                    && e.description.contains("h3.W_gate_up.scales_swizzled")
            })
            .unwrap();
        let hdr2 = &hdrs[&2];
        assert_eq!(
            s1_l2_gu_q.file_offset,
            hdr2.file_offset("block.layers.2.mlp.moe_mlp.W_gate_up.part_1.qweight", GATE_UP_QWEIGHT_HEAD_BYTES).unwrap()
        );
        assert_eq!(
            s1_l2_gu_s.file_offset,
            hdr2.file_offset("block.layers.2.mlp.moe_mlp.W_gate_up.part_1.scales_swizzled", GATE_UP_SCALES_HEAD_BYTES).unwrap()
        );
    }
}
