//! FITQ 2.0 Spark-to-RTX expert export, TP1/TP2 zero-custom-kernel async DMA repack,
//! and proven exact inverse (`#1520` Step 3, `#1657` PR 1, `#1564` return seam).
//!
//! - **Spark side**: [`Fitq2SparkLayerExportSpec`] / [`build_fitq2_spark_export_spec`] computes
//!   exact `(buffer_name, offset, bytes)` extents for every expert in a Spark FITQ 2.0 `Slots` +
//!   `InputMajor` `Exl3Weights` layer (even AND uneven `routed_shard` intermediate splits, EP×TP),
//!   feeding `service/pull_export.rs`'s `PerExpert` layout directly.
//! - **Card-side forward repack**: [`Fitq2RepackPlan`] translates ONLY the overlapping Spark TP
//!   shares concatenated in a `#1518` device pull staging slot into exact 1D (`copy_d2d_async`)
//!   and 2D (`copy_d2d_2d_async`) GPU-VRAM-only copies into this card's RTX TP1/TP2 weight-arena
//!   slot (`dst_bundle`) and expert-indexed rotation rows (`gate_suh`, `up_suh`, `down_svh`,
//!   `intermediate_rotations`). Zero host-RAM payload hops (`#820`).
//! - **Card-side exact inverse**: [`Fitq2InversePlan`] emits deterministic, transport-agnostic
//!   [`InverseWireFragment`]s (and coalesced [`InverseStagingFragment`]s) targeting each Spark
//!   rank's exact logical `Layer::per_expert` byte stream (independent of 512 KiB piece
//!   boundaries, zero on-wire headers, zero host-RAM staging). Across all RTX cards `0..world`,
//!   fragments cover 100% of every Spark rank's stream with ZERO overlap and ZERO gaps, even when
//!   a Spark TP rank straddles the RTX TP2 split boundary or `global_intermediate / 128` is odd.
//! - **Per-layer geometry (`#1646`)**: every geometric parameter (`hidden`, `global_intermediate`,
//!   `local_intermediate`, `intermediate_offset`, `world`, `rank`, `experts`, `gated`, `tiers`,
//!   `projection_counts`) is carried per layer on [`Fitq2LayerDeviceTarget`] /
//!   [`Fitq2TargetGeometry`] so heterogeneous-width layers repack cleanly without global width
//!   assumptions.

use super::epoch::{CompactDestination, LayerResidentState, SlotBundle};
use super::policy::ExpertCodePair;
use crate::shared::experts::exl3::Exl3Weights;
use anyhow::{bail, ensure, Context, Result};
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary};
use cuteafd_loader_io::formats::{
    exl3_storage::fitq_srow_header_bytes,
    fitq2::{fitq2_marker_tile_bytes, is_packed_fitq2_marker, RaggedExpertShard},
};
use cuteafd_loader_placement::{
    formats::fitq2::{routed_shard, ExpertTileOrder, Fitq2RoutedAbi},
    V41Exl3Layer, V41Exl3Residency,
};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::ops::Range;

/// Canonical FITQ 2.0 intermediate rotation / TP sharding block width (H128).
///
/// Every Spark TP and RTX TP2 boundary lands on an exact multiple of `128` columns (`8` 16×16
/// tiles), so no packed tile, row-scale entry, or H128 rotation block can ever straddle a split.
pub const FITQ2_ROTATION_BLOCK: usize = 128;

/// One contiguous slice inside a named FITQ 2.0 arena buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fitq2BufferExtent {
    pub buffer_name: String,
    pub offset: usize,
    pub bytes: usize,
}

/// Complete ordered Spark-side export specification for one expert on one Spark rank.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fitq2ExpertExportSpec {
    pub expert_id: usize,
    pub fc1_marker: u32,
    pub fc2_marker: u32,
    pub total_bytes: usize,
    pub extents: Vec<Fitq2BufferExtent>,
}

/// Complete Spark-side export specification for one FITQ 2.0 backbone layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fitq2SparkLayerExportSpec {
    pub layer_id: u32,
    pub world: usize,
    pub rank: usize,
    /// Number of expert-parallel groups (`1` for pure TP; e.g. `2` for `EP2 x TP2` on 4 Sparks).
    pub ep_groups: usize,
    /// Expert-parallel group index (`0..ep_groups`).
    pub ep_rank: usize,
    /// Total global experts across all EP groups (sum of `fitq_ep_group_size` across `0..ep_groups`).
    pub total_experts: usize,
    pub hidden: usize,
    pub local_intermediate: usize,
    /// Start column of this Spark rank's contiguous intermediate slice inside `[0..global_I)`.
    pub intermediate_start: usize,
    pub gated: bool,
    pub experts: Vec<Fitq2ExpertExportSpec>,
}

/// Exact Spark-side byte length of one expert share for a rank holding `local_intermediate`
/// columns (`local_intermediate` positive multiple of 16, `hidden` positive multiple of 16).
pub fn fitq2_spark_share_bytes_for_local_width(
    hidden: usize,
    local_intermediate: usize,
    gated: bool,
    codes: ExpertCodePair,
) -> Result<usize> {
    ensure!(
        hidden > 0 && local_intermediate > 0 && hidden % 16 == 0 && local_intermediate % 16 == 0,
        "invalid FITQ 2.0 share geometry (H={hidden}, local_I={local_intermediate})"
    );
    let fc1_tbytes = fitq2_marker_tile_bytes(codes.fc1_marker)
        .with_context(|| format!("unknown FC1 FITQ 2.0 marker {}", codes.fc1_marker))?;
    let fc2_tbytes = fitq2_marker_tile_bytes(codes.fc2_marker)
        .with_context(|| format!("unknown FC2 FITQ 2.0 marker {}", codes.fc2_marker))?;
    let tiles_per_proj = (hidden / 16)
        .checked_mul(local_intermediate / 16)
        .context("FITQ 2.0 tiles_per_proj overflow")?;
    let fc1_tiles = tiles_per_proj
        .checked_mul(fc1_tbytes)
        .context("FITQ 2.0 fc1_tiles overflow")?;
    let fc2_tiles = tiles_per_proj
        .checked_mul(fc2_tbytes)
        .context("FITQ 2.0 fc2_tiles overflow")?;
    let fc1_srow = local_intermediate.checked_mul(4).context("fc1_srow overflow")?;
    let fc2_srow = hidden.checked_mul(4).context("fc2_srow overflow")?;
    let suh_svh = hidden.checked_mul(2).context("suh_svh overflow")?;
    let kinds_len = if gated { 3usize } else { 2usize };
    let inter_rot = kinds_len
        .checked_mul(local_intermediate)
        .and_then(|v| v.checked_mul(2))
        .context("inter_rot overflow")?;

    let mut total = 0usize;
    let mut add = |n: usize| -> Result<()> {
        total = total.checked_add(n).context("FITQ 2.0 share bytes overflow")?;
        Ok(())
    };
    if gated {
        add(fc1_tiles)?; // 1. gate tiles
    }
    add(fc1_tiles)?; // 2. up tiles
    add(fc2_tiles)?; // 3. down tiles
    if gated {
        add(fc1_srow)?; // 4. gate srow
    }
    add(fc1_srow)?; // 5. up srow
    add(fc2_srow)?; // 6. down srow
    if gated {
        add(suh_svh)?; // 7. gate_suh
    }
    add(suh_svh)?; // 8. up_suh
    add(suh_svh)?; // 9. down_svh
    add(inter_rot)?; // 10. intermediate_rotations
    Ok(total)
}

/// Exact Spark-side byte length of one expert share on `spark_world` evenly split ranks for
/// geometry `(hidden, global_intermediate, gated, fc1_marker, fc2_marker)`.
///
/// For uneven H128 splits (`global_intermediate / 128 % spark_tp != 0`), use
/// [`fitq2_spark_share_bytes_for_rank`] or [`fitq2_spark_share_bytes_for_local_width`].
pub fn fitq2_spark_share_bytes(
    hidden: usize,
    global_intermediate: usize,
    spark_world: usize,
    gated: bool,
    codes: ExpertCodePair,
) -> Result<usize> {
    ensure!(
        spark_world > 0
            && hidden > 0
            && global_intermediate > 0
            && hidden % 16 == 0
            && global_intermediate % FITQ2_ROTATION_BLOCK == 0
            && (global_intermediate / FITQ2_ROTATION_BLOCK) % spark_world == 0,
        "invalid even H{FITQ2_ROTATION_BLOCK} FITQ 2.0 share geometry (H={hidden}, I={global_intermediate}, world={spark_world}); use fitq2_spark_share_bytes_for_rank for uneven H{FITQ2_ROTATION_BLOCK} splits"
    );
    let local_i = global_intermediate / spark_world;
    fitq2_spark_share_bytes_for_local_width(hidden, local_i, gated, codes)
}

/// Exact Spark-side byte length of one expert share on Spark TP rank `tp_rank` of `spark_tp`
/// under canonical H128 [`routed_shard`] partitioning (supports both even and uneven splits).
pub fn fitq2_spark_share_bytes_for_rank(
    hidden: usize,
    global_intermediate: usize,
    spark_tp: usize,
    tp_rank: usize,
    gated: bool,
    codes: ExpertCodePair,
) -> Result<usize> {
    ensure!(
        (1..=cuteafd_core::MAX_SPARK_WORLD).contains(&spark_tp),
        "invalid FITQ 2.0 spark_tp {spark_tp}"
    );
    let shard = routed_shard(global_intermediate, spark_tp, tp_rank).map_err(|err| {
        anyhow::anyhow!(
            "invalid FITQ 2.0 Spark routed_shard(I={global_intermediate}, tp={spark_tp}, rank={tp_rank}): {err}"
        )
    })?;
    fitq2_spark_share_bytes_for_local_width(hidden, shard.width, gated, codes)
}

/// Exact total pull staging bytes (`spark_world * share_bytes`) for one expert across all Sparks
/// (even splits). For per-card TP2 or uneven splits, use [`fitq2_card_pull_bytes`].
pub fn fitq2_total_pull_bytes(
    hidden: usize,
    global_intermediate: usize,
    spark_world: usize,
    gated: bool,
    codes: ExpertCodePair,
) -> Result<usize> {
    let share = fitq2_spark_share_bytes(hidden, global_intermediate, spark_world, gated, codes)?;
    share
        .checked_mul(spark_world)
        .context("FITQ 2.0 total pull bytes overflow")
}

/// Contiguous Spark TP rank range `first_tp..end_tp` whose canonical H128 [`routed_shard`]
/// intervals overlap `[intermediate_offset .. intermediate_offset + local_intermediate)` inside
/// `[0..global_intermediate)`.
///
/// Fails closed on non-H128 boundaries or invalid `spark_tp`, and proves the union of overlapping
/// intersections covers 100% of `[intermediate_offset .. intermediate_offset + local_intermediate)`
/// with zero gaps and zero overlaps.
pub fn fitq2_overlapping_spark_tp_ranks(
    global_intermediate: usize,
    spark_tp: usize,
    intermediate_offset: usize,
    local_intermediate: usize,
) -> Result<Range<usize>> {
    ensure!(
        (1..=cuteafd_core::MAX_SPARK_WORLD).contains(&spark_tp),
        "invalid FITQ 2.0 spark_tp {spark_tp} (expected 1..={})",
        cuteafd_core::MAX_SPARK_WORLD
    );
    ensure!(
        global_intermediate > 0 && global_intermediate % FITQ2_ROTATION_BLOCK == 0,
        "global_intermediate {global_intermediate} must be a positive multiple of {FITQ2_ROTATION_BLOCK}"
    );
    ensure!(
        local_intermediate > 0
            && local_intermediate % FITQ2_ROTATION_BLOCK == 0
            && intermediate_offset % FITQ2_ROTATION_BLOCK == 0
            && intermediate_offset
                .checked_add(local_intermediate)
                .is_some_and(|end| end <= global_intermediate),
        "invalid card intermediate slice [{intermediate_offset}..+{local_intermediate}) for global_intermediate={global_intermediate}"
    );
    let c_start = intermediate_offset;
    let c_end = intermediate_offset + local_intermediate;
    let mut first_overlap: Option<usize> = None;
    let mut last_overlap: Option<usize> = None;
    let mut cursor = c_start;

    for tp_rank in 0..spark_tp {
        let shard = routed_shard(global_intermediate, spark_tp, tp_rank).map_err(|err| {
            anyhow::anyhow!(
                "invalid Spark routed_shard(I={global_intermediate}, tp={spark_tp}, rank={tp_rank}): {err}"
            )
        })?;
        let s_start = shard.first;
        let s_end = shard.first + shard.width;
        ensure!(
            s_start % FITQ2_ROTATION_BLOCK == 0 && shard.width % FITQ2_ROTATION_BLOCK == 0,
            "Spark rank {tp_rank} shard [{s_start}..{s_end}) violates H{FITQ2_ROTATION_BLOCK} alignment"
        );
        if s_start < c_end && c_start < s_end {
            let ov_start = c_start.max(s_start);
            let ov_end = c_end.min(s_end);
            ensure!(
                ov_start == cursor && ov_end > ov_start,
                "non-contiguous overlap at Spark rank {tp_rank}: expected {cursor}, got [{ov_start}..{ov_end})"
            );
            ensure!(
                (ov_end - ov_start) % FITQ2_ROTATION_BLOCK == 0,
                "Spark/RTX intersection [{ov_start}..{ov_end}) straddles an H{FITQ2_ROTATION_BLOCK} block"
            );
            cursor = ov_end;
            if first_overlap.is_none() {
                first_overlap = Some(tp_rank);
            }
            if let Some(prev) = last_overlap {
                ensure!(
                    tp_rank == prev + 1,
                    "overlapping Spark TP ranks are not contiguous ({prev} -> {tp_rank})"
                );
            }
            last_overlap = Some(tp_rank);
        }
    }

    ensure!(
        cursor == c_end,
        "Spark TP{spark_tp} shards failed to cover card slice [{c_start}..{c_end}) (stopped at {cursor})"
    );
    let first = first_overlap.context("no overlapping Spark TP ranks found")?;
    let last = last_overlap.context("no overlapping Spark TP ranks found")?;
    Ok(first..last + 1)
}

/// Physical Spark ranks (`0..spark_world`, accounting for EP × TP) whose resident expert shares
/// overlap `target`'s `[intermediate_offset .. intermediate_offset + local_intermediate)` slice
/// for global expert `expert_id`.
pub fn fitq2_overlapping_spark_ranks(
    target: &Fitq2TargetGeometry,
    spark_world: usize,
    spark_tp: usize,
    expert_id: usize,
) -> Result<Vec<usize>> {
    target.validate()?;
    ensure!(
        expert_id < target.experts,
        "expert_id {expert_id} out of range 0..{}",
        target.experts
    );
    ensure!(
        (1..=cuteafd_core::MAX_SPARK_WORLD).contains(&spark_world)
            && spark_tp > 0
            && spark_world % spark_tp == 0,
        "invalid Spark topology (spark_world={spark_world}, spark_tp={spark_tp})"
    );
    let ep_groups = spark_world / spark_tp;
    let ep_slot = cuteafd_core::tp_units::fitq_expert_group(expert_id, target.experts, ep_groups)
        .map_err(|err| {
            anyhow::anyhow!(
                "invalid EP assignment for expert {expert_id}/{} with ep_groups={ep_groups}: {err}",
                target.experts
            )
        })?;
    let tp_ranks = fitq2_overlapping_spark_tp_ranks(
        target.global_intermediate,
        spark_tp,
        target.intermediate_offset,
        target.local_intermediate,
    )?;
    let rank_base = ep_slot.ep_rank * spark_tp;
    Ok(tp_ranks.map(|tp| rank_base + tp).collect())
}

/// Exact pull staging bytes required on `target`'s card to pull ONLY the Spark TP shares
/// overlapping `target`'s intermediate slice for one expert with `codes`.
pub fn fitq2_card_pull_bytes(
    target: &Fitq2TargetGeometry,
    spark_tp: usize,
    codes: ExpertCodePair,
) -> Result<usize> {
    target.validate()?;
    let overlap = fitq2_overlapping_spark_tp_ranks(
        target.global_intermediate,
        spark_tp,
        target.intermediate_offset,
        target.local_intermediate,
    )?;
    let mut total = 0usize;
    for tp_rank in overlap {
        let share = fitq2_spark_share_bytes_for_rank(
            target.hidden,
            target.global_intermediate,
            spark_tp,
            tp_rank,
            target.gated,
            codes,
        )?;
        total = total
            .checked_add(share)
            .context("FITQ 2.0 card pull bytes overflow")?;
    }
    Ok(total)
}

/// Derive `hidden` from a FITQ 2.0 `Slots` [`V41Exl3Residency`] (`up_suh.bytes / (2 * experts)`).
pub fn fitq2_residency_hidden(layout: &V41Exl3Residency) -> Result<usize> {
    let up_suh = layout
        .buffers
        .iter()
        .find(|b| b.name == "up_suh")
        .context("FITQ 2.0 residency missing up_suh")?;
    let denom = layout
        .experts
        .checked_mul(2)
        .filter(|&d| d > 0)
        .context("invalid FITQ 2.0 expert count")?;
    ensure!(
        up_suh.bytes % denom == 0 && up_suh.bytes > 0,
        "FITQ 2.0 up_suh size {} does not divide 2 * experts ({denom})",
        up_suh.bytes
    );
    Ok(up_suh.bytes / denom)
}

/// Pure-CPU builder for a Spark FITQ 2.0 `Slots` + `InputMajor` layer's per-expert export extents.
///
/// Supports both even and uneven H128 [`routed_shard`] Spark splits and EP × TP topologies.
/// Compact maps give the live width and tier-relative block offsets for each expert.
/// Empty TP shards have no extents, including no replicated fields.
/// Export order per nonempty expert:
/// 1. `gate` tiles (if gated)
/// 2. `up` tiles
/// 3. `down` tiles
/// 4. `gate_srow` (if gated)
/// 5. `up_srow`
/// 6. `down_srow` (replicated on all Spark ranks)
/// 7. `gate_suh` (if gated, replicated)
/// 8. `up_suh` (replicated)
/// 9. `down_svh` (replicated)
/// 10. `intermediate_rotations` (`kinds_len` rows of `local_I` F16 elements)
pub fn build_fitq2_spark_export_spec(
    layout: &V41Exl3Residency,
    tile_order: ExpertTileOrder,
) -> Result<Fitq2SparkLayerExportSpec> {
    ensure!(
        tile_order == ExpertTileOrder::InputMajor,
        "FITQ 2.0 online expert export requires InputMajor tile order, got {tile_order:?}"
    );
    ensure!(
        layout.fitq2_abi == Fitq2RoutedAbi::Slots && !layout.partial_residency,
        "FITQ 2.0 Spark export requires full-expert Slots ABI residency"
    );
    let V41Exl3Layer::Backbone(layer_id) = layout.layer else {
        bail!(
            "FITQ 2.0 Spark export supports backbone layers only, got {:?}",
            layout.layer
        );
    };
    ensure!(
        (1..=cuteafd_core::MAX_SPARK_WORLD).contains(&layout.world) && layout.rank < layout.world,
        "FITQ 2.0 Spark layer {layer_id} invalid TP rank {}/{}",
        layout.rank,
        layout.world
    );
    let e = layout.experts;
    let ep_groups = layout.ep_groups.max(1);
    let ep_rank = layout.ep_rank;
    ensure!(
        ep_rank < ep_groups,
        "FITQ 2.0 Spark layer {layer_id} invalid ep_rank {ep_rank} for ep_groups {ep_groups}"
    );
    let total_experts = if layout.total_experts > 0 {
        layout.total_experts
    } else {
        e.checked_mul(ep_groups)
            .context("FITQ 2.0 Spark total_experts overflow")?
    };
    let expected_group_size =
        cuteafd_core::tp_units::fitq_ep_group_size(total_experts, ep_groups, ep_rank).map_err(
            |err| {
                anyhow::anyhow!(
                    "FITQ 2.0 Spark layer {layer_id} invalid EP geometry \
                     (total_experts={total_experts}, ep_groups={ep_groups}, ep_rank={ep_rank}): {err}"
                )
            },
        )?;
    ensure!(
        e == expected_group_size,
        "FITQ 2.0 Spark layer {layer_id} local experts {e} != expected EP group size \
         {expected_group_size} (total_experts={total_experts}, ep_groups={ep_groups}, ep_rank={ep_rank})"
    );
    let local_i = layout.intermediate;
    let intermediate_start = layout.intermediate_start;
    let hidden = fitq2_residency_hidden(layout)?;
    ensure!(
        hidden > 0
            && hidden % FITQ2_ROTATION_BLOCK == 0
            && local_i > 0
            && local_i % FITQ2_ROTATION_BLOCK == 0
            && intermediate_start % FITQ2_ROTATION_BLOCK == 0,
        "FITQ 2.0 Spark layer {layer_id} dimensions must be H{FITQ2_ROTATION_BLOCK}-aligned \
         (H={hidden}, local_I={local_i}, start={intermediate_start})"
    );
    let gated = layout.buffers.iter().any(|b| b.name == "gate_suh");
    let kinds_len = if gated { 3usize } else { 2usize };
    let descriptor_bits = if e <= 512 { 9u32 } else { 10u32 };
    let local_mask = (1i32 << descriptor_bits) - 1;

    let desc_buf = layout
        .buffers
        .iter()
        .find(|b| b.name == "descriptor_map")
        .context("FITQ 2.0 Spark residency missing descriptor_map")?;
    ensure!(
        desc_buf.initial_words.len() == 3 * e,
        "FITQ 2.0 Spark layer {layer_id} descriptor_map initial_words len {} != {}",
        desc_buf.initial_words.len(),
        3 * e
    );
    let ragged = layout.buffers.iter().find(|b| b.name == "ragged_map");
    if ragged.is_some() {
        ensure!(!gated, "FITQ 2.0 gated compact Spark export is unsupported");
        use crate::shared::experts::exl3::execution::{validate_ragged_map, validate_slot_layer};
        validate_slot_layer(layout, gated, &desc_buf.initial_words, false, None)?;
        validate_ragged_map(layout, gated, hidden, &desc_buf.initial_words)?;
    }
    let buf_bytes: BTreeMap<&str, usize> = layout
        .buffers
        .iter()
        .map(|b| (b.name.as_str(), b.bytes))
        .collect();
    let check_extent = |name: &str, offset: usize, bytes: usize| -> Result<Fitq2BufferExtent> {
        let cap = *buf_bytes
            .get(name)
            .with_context(|| format!("FITQ 2.0 Spark layer {layer_id} missing buffer {name}"))?;
        ensure!(
            offset.checked_add(bytes).is_some_and(|end| end <= cap),
            "FITQ 2.0 Spark layer {layer_id} extent {name}[{offset}..+{bytes}] exceeds buffer size {cap}"
        );
        Ok(Fitq2BufferExtent {
            buffer_name: name.to_owned(),
            offset,
            bytes,
        })
    };

    let mut experts = Vec::with_capacity(e);
    for eid in 0..e {
        let up_word = desc_buf.initial_words[e + eid] as i32;
        let down_word = desc_buf.initial_words[2 * e + eid] as i32;
        ensure!(
            up_word >= 0 && down_word >= 0,
            "FITQ 2.0 Spark layer {layer_id} expert {eid} must be resident on Spark"
        );
        if gated {
            let gate_word = desc_buf.initial_words[eid] as i32;
            ensure!(
                gate_word == up_word,
                "FITQ 2.0 Spark layer {layer_id} expert {eid} gate/up descriptors differ"
            );
        }
        let fc1_tier = (up_word >> descriptor_bits) as usize;
        let fc1_local = (up_word & local_mask) as usize;
        let fc2_tier = (down_word >> descriptor_bits) as usize;
        let fc2_local = (down_word & local_mask) as usize;
        let fc1_marker = u32::try_from(*layout.tiers.get(fc1_tier).context("invalid fc1_tier")?)?;
        let fc2_marker = u32::try_from(*layout.tiers.get(fc2_tier).context("invalid fc2_tier")?)?;
        ensure!(
            is_packed_fitq2_marker(fc1_marker) && is_packed_fitq2_marker(fc2_marker),
            "FITQ 2.0 Spark layer {layer_id} unsupported markers ({fc1_marker}, {fc2_marker})"
        );

        let fc1_tbytes = fitq2_marker_tile_bytes(fc1_marker)
            .with_context(|| format!("unknown FITQ 2.0 FC1 marker {fc1_marker}"))?;
        let fc2_tbytes = fitq2_marker_tile_bytes(fc2_marker)
            .with_context(|| format!("unknown FITQ 2.0 FC2 marker {fc2_marker}"))?;
        let expert_id = cuteafd_core::tp_units::fitq_ep_global_expert(
            total_experts,
            ep_groups,
            ep_rank,
            eid,
        )
        .map_err(|err| {
            anyhow::anyhow!(
                "FITQ 2.0 Spark layer {layer_id} invalid EP global expert mapping \
                 (total_experts={total_experts}, ep_groups={ep_groups}, ep_rank={ep_rank}, local={eid}): {err}"
            )
        })?;
        // W13/W2 tiles and W13 scales are compact. W2 scales still use
        // the descriptor's slot index, including slots with zero live blocks.
        let (width, gate_start, up_start, down_start) = if let Some(map) = ragged {
            use cuteafd_loader_io::formats::fitq2::RAGGED_MAX_BLOCKS;
            let word = |row: usize| map.initial_words[row * e + eid] as usize;
            let start = |row| (word(row) >> 12) * FITQ2_ROTATION_BLOCK;
            let width = (word(1) & RAGGED_MAX_BLOCKS) * FITQ2_ROTATION_BLOCK;
            (width, 0, start(1), start(2))
        } else {
            let gate_count = layout.projection_counts[fc1_tier][0];
            (
                local_i,
                fc1_local * local_i,
                (gate_count + fc1_local) * local_i,
                fc2_local * local_i,
            )
        };
        if width == 0 {
            experts.push(Fitq2ExpertExportSpec {
                expert_id,
                fc1_marker,
                fc2_marker,
                total_bytes: 0,
                extents: Vec::new(),
            });
            continue;
        }
        let tile_bytes = |neurons: usize, bytes: usize| {
            (hidden / 16)
                .checked_mul(neurons / 16)
                .and_then(|tiles| tiles.checked_mul(bytes))
                .context("FITQ 2.0 Spark tile extent overflow")
        };
        let fc1_tiles_bytes = tile_bytes(width, fc1_tbytes)?;
        let fc2_tiles_bytes = tile_bytes(width, fc2_tbytes)?;
        let hdr1 = fitq_srow_header_bytes(fc1_marker as usize);
        let hdr2 = fitq_srow_header_bytes(fc2_marker as usize);
        let w13_name = format!("tier{fc1_tier}_w13");
        let w2_name = format!("tier{fc2_tier}_w2");
        let w13_srow_name = format!("tier{fc1_tier}_w13_srow");
        let w2_srow_name = format!("tier{fc2_tier}_w2_srow");

        let mut extents = Vec::with_capacity(if gated { 10 } else { 7 });
        if gated {
            extents.push(check_extent(
                &w13_name,
                tile_bytes(gate_start, fc1_tbytes)?,
                fc1_tiles_bytes,
            )?);
        }
        extents.push(check_extent(
            &w13_name,
            tile_bytes(up_start, fc1_tbytes)?,
            fc1_tiles_bytes,
        )?);
        extents.push(check_extent(
            &w2_name,
            tile_bytes(down_start, fc2_tbytes)?,
            fc2_tiles_bytes,
        )?);
        if gated {
            extents.push(check_extent(
                &w13_srow_name,
                hdr1 + gate_start * 4,
                width * 4,
            )?);
        }
        extents.push(check_extent(
            &w13_srow_name,
            hdr1 + up_start * 4,
            width * 4,
        )?);
        extents.push(check_extent(
            &w2_srow_name,
            hdr2 + fc2_local * hidden * 4,
            hidden * 4,
        )?);
        if gated {
            extents.push(check_extent("gate_suh", eid * hidden * 2, hidden * 2)?);
        }
        extents.push(check_extent("up_suh", eid * hidden * 2, hidden * 2)?);
        extents.push(check_extent("down_svh", eid * hidden * 2, hidden * 2)?);
        // Source rows retain the full stride. Concatenate only their live
        // prefixes so the card can read each rotation at the live width.
        let row_bytes = local_i * 2;
        let (pieces, piece_bytes) = if width == local_i {
            (1, kinds_len * row_bytes)
        } else {
            (kinds_len, width * 2)
        };
        for row in 0..pieces {
            extents.push(check_extent(
                "intermediate_rotations",
                (eid * kinds_len + row) * row_bytes,
                piece_bytes,
            )?);
        }

        let total_bytes: usize = extents.iter().map(|ex| ex.bytes).sum();
        let expected_bytes = fitq2_spark_share_bytes_for_local_width(
            hidden,
            width,
            gated,
            ExpertCodePair {
                fc1_marker,
                fc2_marker,
            },
        )?;
        ensure!(
            total_bytes == expected_bytes,
            "FITQ 2.0 Spark layer {layer_id} expert {eid} extent sum {total_bytes} != expected {expected_bytes}"
        );
        experts.push(Fitq2ExpertExportSpec {
            expert_id,
            fc1_marker,
            fc2_marker,
            total_bytes,
            extents,
        });
    }

    Ok(Fitq2SparkLayerExportSpec {
        layer_id: u32::try_from(layer_id)?,
        world: layout.world,
        rank: layout.rank,
        ep_groups,
        ep_rank,
        total_experts,
        hidden,
        local_intermediate: local_i,
        intermediate_start,
        gated,
        experts,
    })
}

fn gated_compact(layout: &V41Exl3Residency) -> bool {
    layout.buffers.iter().any(|b| b.name == "ragged_map")
        && layout.buffers.iter().any(|b| b.name == "gate_suh")
}

/// Whether a card can pull single experts of this Spark layer.
pub(crate) fn exports_experts(layout: &V41Exl3Residency, tile_order: ExpertTileOrder) -> bool {
    tile_order == ExpertTileOrder::InputMajor
        && layout.fitq2_abi == Fitq2RoutedAbi::Slots
        && !layout.partial_residency
        && !gated_compact(layout)
        && matches!(layout.layer, V41Exl3Layer::Backbone(_))
}

/// Bind a Spark `Exl3Weights` backbone FITQ 2.0 layer into a `pull_export::Layer` with exact
/// device-buffer extents. Returns `Ok(None)` for non-FITQ2 weights and for layers without [`exports_experts`].
pub(crate) fn spark_export_layer_for_exl3(
    weight: &Exl3Weights<'_>,
) -> Result<Option<crate::shared::experts::service::pull_export::Layer>> {
    let Some(tile_order) = weight.fitq2_tile_order() else {
        return Ok(None);
    };
    if !exports_experts(&weight.layout, tile_order) {
        if gated_compact(&weight.layout) {
            tracing::info!(layer = ?weight.layout.layer, "expert pull: skipping gated compact Spark export");
        }
        return Ok(None);
    }
    let spec = build_fitq2_spark_export_spec(&weight.layout, tile_order)?;
    let mut experts = vec![Vec::new(); spec.total_experts];
    for exp in &spec.experts {
        let mut slices = Vec::with_capacity(exp.extents.len());
        for ext in &exp.extents {
            let buffer = weight.buffer(&ext.buffer_name)?;
            ensure!(
                ext.offset
                    .checked_add(ext.bytes)
                    .is_some_and(|end| end <= buffer.bytes),
                "Spark FITQ 2.0 export slice {}[{}..+{}] exceeds device buffer {}",
                ext.buffer_name,
                ext.offset,
                ext.bytes,
                buffer.bytes
            );
            slices.push((buffer, ext.offset, ext.bytes));
        }
        let slot = experts.get_mut(exp.expert_id).with_context(|| {
            format!(
                "Spark FITQ 2.0 export global expert {} outside total_experts {}",
                exp.expert_id, spec.total_experts
            )
        })?;
        ensure!(
            slot.is_empty(),
            "Spark FITQ 2.0 export duplicate global expert {} in layer {}",
            exp.expert_id,
            spec.layer_id
        );
        *slot = slices;
    }
    Ok(Some(
        crate::shared::experts::service::pull_export::Layer::per_expert(
            spec.layer_id, experts, weight.layout.buffers.iter().any(|b| b.name == "ragged_map"),
        ),
    ))
}

/// Immutable fixed device-buffer descriptors of one RTX TP1 or TP2 FITQ 2.0 layer.
///
/// Every geometric parameter is owned per layer so heterogeneous-width models (`#1646`) repack
/// without model-wide width assumptions.
#[derive(Debug, Clone)]
pub struct Fitq2LayerDeviceTarget {
    pub layer_id: usize,
    pub world: usize,
    pub rank: usize,
    pub hidden: usize,
    pub global_intermediate: usize,
    pub local_intermediate: usize,
    pub intermediate_offset: usize,
    pub experts: usize,
    pub gated: bool,
    pub tile_order: ExpertTileOrder,
    pub tiers: Vec<usize>,
    pub projection_counts: Vec<[usize; 3]>,
    pub descriptor_map: CuteafdDeviceBuffer,
    pub ragged_map: Option<CuteafdDeviceBuffer>,
    pub gate_suh: Option<CuteafdDeviceBuffer>,
    pub up_suh: CuteafdDeviceBuffer,
    pub down_svh: CuteafdDeviceBuffer,
    pub intermediate_rotations: CuteafdDeviceBuffer,
    pub tier_w13: Vec<CuteafdDeviceBuffer>,
    pub tier_w2: Vec<CuteafdDeviceBuffer>,
    pub tier_w13_srow: Vec<CuteafdDeviceBuffer>,
    pub tier_w2_srow: Vec<CuteafdDeviceBuffer>,
}

impl Fitq2LayerDeviceTarget {
    /// Extract fixed device pointers and exact TP1/TP2 slice geometry from an RTX FITQ 2.0
    /// [`Exl3Weights`] (`world in {1, 2}`, `rank in 0..world`, even AND uneven H128 splits).
    pub fn from_rtx_weights(weight: &Exl3Weights<'_>) -> Result<Self> {
        let tile_order = weight
            .fitq2_tile_order()
            .context("Fitq2LayerDeviceTarget requires FITQ 2.0 Exl3Weights")?;
        ensure!(
            weight.fitq2_is_spark() == Some(false),
            "Fitq2LayerDeviceTarget requires RTX (spark=false) FITQ 2.0 Exl3Weights"
        );
        ensure!(
            tile_order == ExpertTileOrder::InputMajor
                && weight.layout.fitq2_abi == Fitq2RoutedAbi::Slots
                && matches!(weight.layout.world, 1 | 2)
                && weight.layout.rank < weight.layout.world,
            "FITQ 2.0 online swap target requires TP1/TP2 Slots InputMajor RTX weights \
             (got world={}, rank={}, abi={:?}, tile_order={tile_order:?})",
            weight.layout.world,
            weight.layout.rank,
            weight.layout.fitq2_abi
        );
        ensure!(
            weight.layout.ep_groups.max(1) == 1 && weight.layout.ep_rank == 0,
            "FITQ 2.0 RTX swap target requires EP1 full-expert layout (got ep={}/ep_rank={})",
            weight.layout.ep_groups,
            weight.layout.ep_rank
        );
        let V41Exl3Layer::Backbone(layer_id) = weight.layout.layer else {
            bail!("FITQ 2.0 online swap target must be a backbone layer");
        };
        let world = weight.layout.world;
        let rank = weight.layout.rank;
        let local_intermediate = weight.layout.intermediate;
        let intermediate_offset = weight.layout.intermediate_start;
        let global_intermediate = weight
            .fitq2_global_intermediate()
            .context("FITQ 2.0 Exl3Weights missing global_intermediate")?;
        let hidden = fitq2_residency_hidden(&weight.layout)?;
        let experts = weight.layout.experts;
        let gated = weight.buffer("gate_suh").is_ok();
        let kinds_len = if gated { 3usize } else { 2usize };

        let geom = Fitq2TargetGeometry {
            layer_id,
            world,
            rank,
            hidden,
            global_intermediate,
            local_intermediate,
            intermediate_offset,
            experts,
            gated,
            tile_order,
            tiers: weight.layout.tiers.clone(),
            projection_counts: weight.layout.projection_counts.clone(),
        };
        geom.validate()?;

        let descriptor_map = weight.buffer("descriptor_map")?;
        let device_id = descriptor_map.device_id;
        let check_buf = |name: &str, buf: CuteafdDeviceBuffer, min_bytes: usize| -> Result<()> {
            ensure!(
                buf.device_id == device_id,
                "FITQ 2.0 layer {layer_id} rank {rank}/{world} buffer {name} on device {} != {device_id}",
                buf.device_id
            );
            ensure!(
                buf.bytes >= min_bytes,
                "FITQ 2.0 layer {layer_id} rank {rank}/{world} buffer {name} bytes {} < required {min_bytes}",
                buf.bytes
            );
            Ok(())
        };

        let desc_min = experts
            .checked_mul(3)
            .and_then(|v| v.checked_mul(4))
            .context("descriptor_map bytes overflow")?;
        check_buf("descriptor_map", descriptor_map, desc_min)?;
        let ragged_map = if weight.layout.buffers.iter().any(|b| b.name == "ragged_map") {
            ensure!(world == 1 && !gated && weight.layout.partial_residency,
                "compact online target requires ungated partial TP1");
            let words = &weight.layout.buffers.iter().find(|b| b.name == "descriptor_map")
                .context("missing compact descriptors")?.initial_words;
            use crate::shared::experts::exl3::execution::{validate_slot_layer, validate_ragged_map};
            validate_slot_layer(&weight.layout, gated, words, true, weight.layout.resident_bitset.as_deref())?;
            validate_ragged_map(&weight.layout, gated, hidden, words)?;
            let map = weight.buffer("ragged_map")?;
            check_buf("ragged_map", map, desc_min)?;
            Some(map)
        } else {
            None
        };
        let suh_min = experts
            .checked_mul(hidden)
            .and_then(|v| v.checked_mul(2))
            .context("suh/svh bytes overflow")?;
        let gate_suh = if gated {
            let buf = weight.buffer("gate_suh")?;
            check_buf("gate_suh", buf, suh_min)?;
            Some(buf)
        } else {
            None
        };
        let up_suh = weight.buffer("up_suh")?;
        check_buf("up_suh", up_suh, suh_min)?;
        let down_svh = weight.buffer("down_svh")?;
        check_buf("down_svh", down_svh, suh_min)?;
        let inter_min = experts
            .checked_mul(kinds_len)
            .and_then(|v| v.checked_mul(local_intermediate))
            .and_then(|v| v.checked_mul(2))
            .context("intermediate_rotations bytes overflow")?;
        let intermediate_rotations = weight.buffer("intermediate_rotations")?;
        check_buf("intermediate_rotations", intermediate_rotations, inter_min)?;

        let num_tiers = weight.layout.tiers.len();
        let mut tier_w13 = Vec::with_capacity(num_tiers);
        let mut tier_w2 = Vec::with_capacity(num_tiers);
        let mut tier_w13_srow = Vec::with_capacity(num_tiers);
        let mut tier_w2_srow = Vec::with_capacity(num_tiers);
        let tiles_per_proj = (hidden / 16)
            .checked_mul(local_intermediate / 16)
            .context("RTX tiles_per_proj overflow")?;
        for t in 0..num_tiers {
            let marker = u32::try_from(weight.layout.tiers[t])?;
            let tbytes = fitq2_marker_tile_bytes(marker)
                .with_context(|| format!("unknown FITQ 2.0 tier {t} marker {marker}"))?;
            let [gate_count, up_count, down_count] = weight.layout.projection_counts[t];
            let fc1_slots = gate_count
                .checked_add(up_count)
                .context("tier fc1 slot count overflow")?;
            let slot_tiles = tiles_per_proj
                .checked_mul(tbytes)
                .context("tier slot tile bytes overflow")?;
            let hdr = fitq_srow_header_bytes(marker as usize);

            // Compact validation above proves the exact physical tier sizes, including
            // class padding. Full-width slot products would reject those arenas.
            let tier_buffer = |name: &str, uniform_bytes: usize| -> Result<_> {
                let expected = if ragged_map.is_some() {
                    weight.layout.buffers.iter().find(|b| b.name == name)
                        .with_context(|| format!("missing compact buffer {name}"))?.bytes
                } else {
                    uniform_bytes
                };
                let buffer = weight.buffer(name)?;
                check_buf(name, buffer, expected)?;
                Ok(buffer)
            };
            tier_w13.push(tier_buffer(&format!("tier{t}_w13"),
                fc1_slots.checked_mul(slot_tiles).context("w13 overflow")?)?);
            tier_w2.push(tier_buffer(&format!("tier{t}_w2"),
                down_count.checked_mul(slot_tiles).context("w2 overflow")?)?);
            let w13_srow_min = fc1_slots
                .checked_mul(local_intermediate)
                .and_then(|v| v.checked_mul(4))
                .and_then(|v| v.checked_add(hdr))
                .context("w13_srow overflow")?;
            tier_w13_srow.push(tier_buffer(&format!("tier{t}_w13_srow"), w13_srow_min)?);

            let w2_srow_name = format!("tier{t}_w2_srow");
            let w2_srow = weight.buffer(&w2_srow_name)?;
            let w2_srow_min = down_count
                .checked_mul(hidden)
                .and_then(|v| v.checked_mul(4))
                .and_then(|v| v.checked_add(hdr))
                .context("w2_srow overflow")?;
            check_buf(&w2_srow_name, w2_srow, w2_srow_min)?;
            tier_w2_srow.push(w2_srow);
        }
        Ok(Self {
            layer_id,
            world,
            rank,
            hidden,
            global_intermediate,
            local_intermediate,
            intermediate_offset,
            experts,
            gated,
            tile_order,
            tiers: weight.layout.tiers.clone(),
            projection_counts: weight.layout.projection_counts.clone(),
            descriptor_map,
            ragged_map,
            gate_suh,
            up_suh,
            down_svh,
            intermediate_rotations,
            tier_w13,
            tier_w2,
            tier_w13_srow,
            tier_w2_srow,
        })
    }

    pub fn device_id(&self) -> i32 {
        self.descriptor_map.device_id
    }

    pub fn geometry(&self) -> Fitq2TargetGeometry {
        Fitq2TargetGeometry {
            layer_id: self.layer_id,
            world: self.world,
            rank: self.rank,
            hidden: self.hidden,
            global_intermediate: self.global_intermediate,
            local_intermediate: self.local_intermediate,
            intermediate_offset: self.intermediate_offset,
            experts: self.experts,
            gated: self.gated,
            tile_order: self.tile_order,
            tiers: self.tiers.clone(),
            projection_counts: self.projection_counts.clone(),
        }
    }

    pub fn resolve_buffer(&self, target: &Fitq2TargetBuffer) -> Result<CuteafdDeviceBuffer> {
        Ok(match *target {
            Fitq2TargetBuffer::TierW13(t) => *self.tier_w13.get(t).context("missing tier_w13")?,
            Fitq2TargetBuffer::TierW2(t) => *self.tier_w2.get(t).context("missing tier_w2")?,
            Fitq2TargetBuffer::TierW13Srow(t) => {
                *self.tier_w13_srow.get(t).context("missing tier_w13_srow")?
            }
            Fitq2TargetBuffer::TierW2Srow(t) => {
                *self.tier_w2_srow.get(t).context("missing tier_w2_srow")?
            }
            Fitq2TargetBuffer::GateSuh => self.gate_suh.context("missing gate_suh")?,
            Fitq2TargetBuffer::UpSuh => self.up_suh,
            Fitq2TargetBuffer::DownSvh => self.down_svh,
            Fitq2TargetBuffer::IntermediateRotations => self.intermediate_rotations,
        })
    }
}

/// Pure-CPU geometry subset of [`Fitq2LayerDeviceTarget`] for planning & pure-CPU verification.
///
/// Every dimension is carried per layer so models with per-layer differing widths (`#1646`) never
/// depend on a global model-wide intermediate width.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fitq2TargetGeometry {
    pub layer_id: usize,
    pub world: usize,
    pub rank: usize,
    pub hidden: usize,
    pub global_intermediate: usize,
    pub local_intermediate: usize,
    pub intermediate_offset: usize,
    pub experts: usize,
    pub gated: bool,
    pub tile_order: ExpertTileOrder,
    pub tiers: Vec<usize>,
    pub projection_counts: Vec<[usize; 3]>,
}

impl Fitq2TargetGeometry {
    /// Construct a validated per-layer geometry for RTX rank `rank` of `world` (`1` or `2`),
    /// deriving `intermediate_offset` and `local_intermediate` from canonical H128 [`routed_shard`].
    #[allow(clippy::too_many_arguments)]
    pub fn from_routed_shard(
        layer_id: usize,
        world: usize,
        rank: usize,
        hidden: usize,
        global_intermediate: usize,
        experts: usize,
        gated: bool,
        tile_order: ExpertTileOrder,
        tiers: Vec<usize>,
        projection_counts: Vec<[usize; 3]>,
    ) -> Result<Self> {
        ensure!(
            matches!(world, 1 | 2) && rank < world,
            "FITQ 2.0 RTX target supports world in {{1, 2}} and rank < world, got {rank}/{world}"
        );
        let shard = routed_shard(global_intermediate, world, rank).map_err(|err| {
            anyhow::anyhow!(
                "invalid RTX routed_shard(I={global_intermediate}, world={world}, rank={rank}): {err}"
            )
        })?;
        let geom = Self {
            layer_id,
            world,
            rank,
            hidden,
            global_intermediate,
            local_intermediate: shard.width,
            intermediate_offset: shard.first,
            experts,
            gated,
            tile_order,
            tiers,
            projection_counts,
        };
        geom.validate()?;
        Ok(geom)
    }

    /// Validate all TP1/TP2 geometry, canonical [`routed_shard`] agreement, H128 alignment, and
    /// tier metadata invariants. Fails closed on any mismatch.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.tile_order == ExpertTileOrder::InputMajor,
            "FITQ 2.0 online repack requires InputMajor tile order, got {:?}",
            self.tile_order
        );
        ensure!(
            matches!(self.world, 1 | 2) && self.rank < self.world,
            "FITQ 2.0 RTX target requires world in {{1, 2}} and rank < world, got {}/{}",
            self.rank,
            self.world
        );
        ensure!(self.experts > 0, "FITQ 2.0 target requires experts > 0");
        ensure!(
            self.hidden > 0 && self.hidden % FITQ2_ROTATION_BLOCK == 0,
            "FITQ 2.0 target hidden {} must be a positive multiple of {FITQ2_ROTATION_BLOCK}",
            self.hidden
        );
        ensure!(
            self.global_intermediate > 0 && self.global_intermediate % FITQ2_ROTATION_BLOCK == 0,
            "FITQ 2.0 target global_intermediate {} must be a positive multiple of {FITQ2_ROTATION_BLOCK}",
            self.global_intermediate
        );
        let shard = routed_shard(self.global_intermediate, self.world, self.rank).map_err(|err| {
            anyhow::anyhow!(
                "invalid FITQ 2.0 RTX routed_shard(I={}, world={}, rank={}): {err}",
                self.global_intermediate,
                self.world,
                self.rank
            )
        })?;
        ensure!(
            self.intermediate_offset == shard.first && self.local_intermediate == shard.width,
            "FITQ 2.0 RTX rank {}/{} slice [{}..+{}) disagrees with canonical routed_shard [{}..+{}) \
             for global_intermediate={}",
            self.rank,
            self.world,
            self.intermediate_offset,
            self.local_intermediate,
            shard.first,
            shard.width,
            self.global_intermediate
        );
        ensure!(
            self.intermediate_offset % FITQ2_ROTATION_BLOCK == 0
                && self.local_intermediate % FITQ2_ROTATION_BLOCK == 0,
            "FITQ 2.0 RTX slice [{}..+{}) violates H{FITQ2_ROTATION_BLOCK} block boundary",
            self.intermediate_offset,
            self.local_intermediate
        );
        ensure!(
            !self.tiers.is_empty() && self.tiers.len() == self.projection_counts.len(),
            "FITQ 2.0 target tiers ({}) disagree with projection_counts ({})",
            self.tiers.len(),
            self.projection_counts.len()
        );
        for (idx, &marker) in self.tiers.iter().enumerate() {
            let marker_u32 = u32::try_from(marker)
                .with_context(|| format!("tier {idx} marker {marker} overflows u32"))?;
            ensure!(
                is_packed_fitq2_marker(marker_u32),
                "FITQ 2.0 target tier {idx} unsupported marker {marker_u32}"
            );
            if !self.gated {
                ensure!(
                    self.projection_counts[idx][0] == 0,
                    "ungated FITQ 2.0 target tier {idx} has nonzero gate_count {}",
                    self.projection_counts[idx][0]
                );
            }
        }
        Ok(())
    }

    pub fn intermediate_range(&self) -> Range<usize> {
        self.intermediate_offset..self.intermediate_offset + self.local_intermediate
    }
}

/// Destination / source buffer selector inside one RTX FITQ 2.0 layer arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Fitq2TargetBuffer {
    TierW13(usize),
    TierW2(usize),
    TierW13Srow(usize),
    TierW2Srow(usize),
    GateSuh,
    UpSuh,
    DownSvh,
    IntermediateRotations,
}

impl Fitq2TargetBuffer {
    pub fn arena_name(self) -> String {
        match self {
            Self::TierW13(t) => format!("tier{t}_w13"),
            Self::TierW2(t) => format!("tier{t}_w2"),
            Self::TierW13Srow(t) => format!("tier{t}_w13_srow"),
            Self::TierW2Srow(t) => format!("tier{t}_w2_srow"),
            Self::GateSuh => "gate_suh".into(),
            Self::UpSuh => "up_suh".into(),
            Self::DownSvh => "down_svh".into(),
            Self::IntermediateRotations => "intermediate_rotations".into(),
        }
    }
}

/// One hardware-DMA repack copy from the concatenated `#1518` device pull staging slot to the
/// card's RTX weight arena (GPU VRAM -> GPU VRAM only; zero host RAM).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RepackCopyOp {
    Copy1D {
        src_offset: usize,
        dst_buffer: Fitq2TargetBuffer,
        dst_offset: usize,
        bytes: usize,
    },
    Copy2D {
        src_offset: usize,
        src_pitch: usize,
        dst_buffer: Fitq2TargetBuffer,
        dst_offset: usize,
        dst_pitch: usize,
        width_bytes: usize,
        height: usize,
    },
}

/// Complete deterministic `TP-Spark -> TP-RTX` FITQ 2.0 repack plan for one expert promotion on
/// one RTX card (`world in {1, 2}`, `rank in 0..world`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fitq2RepackPlan {
    pub layer_id: usize,
    pub expert_id: usize,
    pub target_world: usize,
    pub target_rank: usize,
    /// Routed Spark TP world size (`1..=8`, matching `routed_tp` on EP × TP clusters).
    pub spark_world: usize,
    /// Contiguous Spark TP rank range overlapping this card's `[intermediate_offset..+local_I)`.
    pub overlapping_spark_tp_ranks: Range<usize>,
    /// Exact concatenated byte length of the overlapping Spark TP shares in `pull_slot`.
    pub total_pull_bytes: usize,
    pub ops: Vec<RepackCopyOp>,
    compact: bool,
}

fn validate_bundle_and_codes(
    target: &Fitq2TargetGeometry,
    codes: ExpertCodePair,
    bundle: SlotBundle,
) -> Result<(usize, usize, usize)> {
    let expected_fc1 = *target
        .tiers
        .get(bundle.fc1_tier)
        .context("invalid slot bundle fc1_tier")?;
    let expected_fc2 = *target
        .tiers
        .get(bundle.fc2_tier)
        .context("invalid slot bundle fc2_tier")?;
    ensure!(
        expected_fc1 == codes.fc1_marker as usize && expected_fc2 == codes.fc2_marker as usize,
        "slot bundle tiers ({expected_fc1}, {expected_fc2}) disagree with expert codes {codes:?}"
    );
    let [gate_count, up_count, _] = target.projection_counts[bundle.fc1_tier];
    let down_count = target.projection_counts[bundle.fc2_tier][2];
    ensure!(
        bundle.fc1_local < up_count
            && (!target.gated || bundle.fc1_local < gate_count)
            && bundle.fc2_local < down_count,
        "slot bundle {bundle:?} out of tier bounds [gate={gate_count}, up={up_count}, down={down_count}]"
    );
    let fc1_tbytes = fitq2_marker_tile_bytes(codes.fc1_marker)
        .with_context(|| format!("unknown FITQ 2.0 FC1 marker {}", codes.fc1_marker))?;
    let fc2_tbytes = fitq2_marker_tile_bytes(codes.fc2_marker)
        .with_context(|| format!("unknown FITQ 2.0 FC2 marker {}", codes.fc2_marker))?;
    Ok((gate_count, fc1_tbytes, fc2_tbytes))
}

impl Fitq2RepackPlan {
    /// Plan the exact 1D/2D GPU-to-GPU DMA copy sequence reassembling the Spark TP shares
    /// overlapping this card's `[intermediate_offset .. intermediate_offset + local_intermediate)`
    /// range (concatenated in ascending Spark TP rank order inside `pull_slot`) directly into
    /// this card's RTX slot `dst_bundle` and expert rotation row `expert_id`.
    ///
    /// Supports:
    /// - RTX `world == 1` (`rank == 0`, pulling all `0..spark_tp` shares — exact TP1 compatibility)
    /// - RTX `world == 2` (`rank in {0, 1}`, pulling ONLY the Spark TP ranks overlapping this card)
    /// - Even AND uneven `global_intermediate / 128` splits
    /// - All Spark TP worlds `1..=8`, including straddling Spark ranks spanning Card 0 / Card 1
    /// - Gated AND ungated experts, and per-layer differing widths (`#1646`).
    pub fn build(
        target: &Fitq2TargetGeometry,
        spark_tp: usize,
        expert_id: usize,
        codes: ExpertCodePair,
        dst_bundle: SlotBundle,
        share_bytes_per_rank: &[usize],
    ) -> Result<Self> {
        Self::build_for_slot(target, spark_tp, expert_id, codes, dst_bundle, share_bytes_per_rank, None)
    }

    /// Plan a TP1 compact destination. Each Spark TP rank supplies its actual
    /// tiles, scales, signs and two trimmed rotation rows in export order.
    /// Empty shards contribute no bytes but retain their rank in the size vector.
    /// The driver keeps compact swapping disabled pending mixed prefill and qualification.
    pub fn build_compact(
        layer: &LayerResidentState,
        spark_tp: usize,
        expert_id: usize,
        dst_bundle: SlotBundle,
        share_bytes_per_rank: &[usize],
    ) -> Result<Self> {
        layer.compact_reservation(dst_bundle)?;
        let (codes, dst) = layer.compact_destination(expert_id, dst_bundle)?;
        ensure!(
            !layer.is_resident(expert_id) && layer.is_spark_resident(expert_id),
            "compact promotion requires a cold expert backed by Spark"
        );
        let target = Self::compact_geometry(layer)?;
        Self::build_for_slot(&target, spark_tp, expert_id, codes, dst_bundle, share_bytes_per_rank, Some(dst))
    }

    pub(super) fn compact_geometry(layer: &LayerResidentState) -> Result<Fitq2TargetGeometry> {
        let layout = &layer.layout;
        // Compact offsets are relative to the whole expert. Only up and
        // down have entries in the directory, so there is no gate offset.
        ensure!(
            layout.world == 1 && layout.rank == 0 && layout.intermediate_start == 0 && !layer.gated,
            "compact repack requires ungated TP1 with a zero intermediate origin"
        );
        Fitq2TargetGeometry::from_routed_shard(
            layer.layer_id, layout.world, layout.rank, fitq2_residency_hidden(layout)?,
            layout.intermediate, layout.experts, layer.gated, ExpertTileOrder::InputMajor,
            layout.tiers.clone(), layout.projection_counts.clone(),
        )
    }

    fn build_for_slot(
        target: &Fitq2TargetGeometry,
        spark_tp: usize,
        expert_id: usize,
        codes: ExpertCodePair,
        dst_bundle: SlotBundle,
        share_bytes_per_rank: &[usize],
        compact: Option<CompactDestination>,
    ) -> Result<Self> {
        target.validate()?;
        ensure!(
            expert_id < target.experts,
            "invalid FITQ 2.0 expert_id {expert_id}/{}",
            target.experts
        );
        let overlap_ranks = if compact.is_some() {
            ensure!((1..=cuteafd_core::MAX_SPARK_WORLD).contains(&spark_tp), "invalid compact Spark TP");
            0..spark_tp
        } else {
            fitq2_overlapping_spark_tp_ranks(
                target.global_intermediate,
                spark_tp,
                target.intermediate_offset,
                target.local_intermediate,
            )?
        };
        ensure!(
            share_bytes_per_rank.len() == overlap_ranks.len(),
            "FITQ 2.0 repack rank {}/{}: got {} Spark shares, expected {} for overlapping Spark TP ranks {:?}",
            target.rank,
            target.world,
            share_bytes_per_rank.len(),
            overlap_ranks.len(),
            overlap_ranks
        );
        let (gate_count, fc1_tbytes, fc2_tbytes) =
            validate_bundle_and_codes(target, codes, dst_bundle)?;

        let h = target.hidden;
        let global_i = target.global_intermediate;
        let c_first = target.intermediate_offset;
        let c_width = compact.map_or(target.local_intermediate, |dst| dst.blocks * FITQ2_ROTATION_BLOCK);
        let c_end = c_first + c_width;

        let h_tiles = h / 16;
        let c_tiles = c_width / 16;

        let fc1_c_row = c_tiles * fc1_tbytes;
        let fc1_c_tiles = h_tiles * fc1_c_row;
        let fc2_row = h_tiles * fc2_tbytes;
        // Tiles and up scales use independent block offsets. Down scales
        // remain local-indexed and rotations keep the full layer stride.
        let (up_first, down_first) = match compact {
            Some(dst) => (dst.up_start * FITQ2_ROTATION_BLOCK, dst.down_start * FITQ2_ROTATION_BLOCK),
            None => ((gate_count + dst_bundle.fc1_local) * c_width, dst_bundle.fc2_local * c_width),
        };

        let fc1_c_srow = c_width * 4;
        let fc2_srow = h * 4;
        let suh_svh = h * 2;
        let kinds_len = if target.gated { 3usize } else { 2usize };
        let inter_c_row = target.local_intermediate * 2;
        let inter_c_total = kinds_len * inter_c_row;

        let hdr1 = fitq_srow_header_bytes(codes.fc1_marker as usize);
        let hdr2 = fitq_srow_header_bytes(codes.fc2_marker as usize);

        let mut ops = Vec::with_capacity(overlap_ranks.len() * 6 + 4);
        let mut src_cursor = 0usize;
        let mut covered_cols = 0usize;

        for (idx, tp_rank) in overlap_ranks.clone().enumerate() {
            let (s_first, s_width) = if let Some(dst) = compact {
                let shard = RaggedExpertShard::for_expert(dst.blocks, expert_id, spark_tp, tp_rank)?;
                if shard.count_blocks == 0 {
                    ensure!(share_bytes_per_rank[idx] == 0, "nonempty share for empty compact shard {tp_rank}");
                    continue;
                }
                (shard.start_neurons(), shard.count_neurons())
            } else {
                let shard = routed_shard(global_i, spark_tp, tp_rank).map_err(|err| {
                    anyhow::anyhow!(
                        "invalid Spark routed_shard(I={global_i}, tp={spark_tp}, rank={tp_rank}): {err}"
                    )
                })?;
                (shard.first, shard.width)
            };
            let s_end = s_first + s_width;
            let expected_share =
                fitq2_spark_share_bytes_for_local_width(h, s_width, target.gated, codes)?;
            ensure!(
                share_bytes_per_rank[idx] == expected_share,
                "Spark TP rank {tp_rank} share bytes {} != expected {expected_share} (local_I={s_width})",
                share_bytes_per_rank[idx]
            );

            let ov_first = c_first.max(s_first);
            let ov_end = c_end.min(s_end);
            ensure!(
                ov_first < ov_end
                    && ov_first % FITQ2_ROTATION_BLOCK == 0
                    && (ov_end - ov_first) % FITQ2_ROTATION_BLOCK == 0,
                "Spark TP rank {tp_rank} intersection [{ov_first}..{ov_end}) violates H{FITQ2_ROTATION_BLOCK} block boundary"
            );
            let ov_width = ov_end - ov_first;
            let src_col_off = ov_first - s_first;
            let dst_col_off = ov_first - c_first;
            let src_col_tiles = src_col_off / 16;
            let dst_col_tiles = dst_col_off / 16;
            let s_tiles = s_width / 16;
            let ov_tiles = ov_width / 16;

            let fc1_s_row = s_tiles * fc1_tbytes;
            let fc1_s_tiles = h_tiles * fc1_s_row;
            let fc1_ov_row = ov_tiles * fc1_tbytes;
            let fc2_s_tiles = s_tiles * fc2_row;
            let fc2_ov_tiles = ov_tiles * fc2_row;
            let fc1_s_srow = s_width * 4;
            let fc1_ov_srow = ov_width * 4;
            let inter_s_row = s_width * 2;
            let inter_ov_row = ov_width * 2;
            let inter_s_total = kinds_len * inter_s_row;

            let mut src = src_cursor;

            // 1. gate tiles (if gated): [H/16, ov_I/16] from [H/16, s_I/16] into [H/16, c_I/16]
            if target.gated {
                let src_off = src + src_col_tiles * fc1_tbytes;
                let dst_off = dst_bundle.fc1_local * fc1_c_tiles + dst_col_tiles * fc1_tbytes;
                if fc1_s_row == fc1_ov_row && fc1_c_row == fc1_ov_row {
                    ops.push(RepackCopyOp::Copy1D {
                        src_offset: src_off,
                        dst_buffer: Fitq2TargetBuffer::TierW13(dst_bundle.fc1_tier),
                        dst_offset: dst_off,
                        bytes: h_tiles * fc1_ov_row,
                    });
                } else {
                    ops.push(RepackCopyOp::Copy2D {
                        src_offset: src_off,
                        src_pitch: fc1_s_row,
                        dst_buffer: Fitq2TargetBuffer::TierW13(dst_bundle.fc1_tier),
                        dst_offset: dst_off,
                        dst_pitch: fc1_c_row,
                        width_bytes: fc1_ov_row,
                        height: h_tiles,
                    });
                }
                src += fc1_s_tiles;
            }

            // 2. up tiles: [H/16, ov_I/16] from [H/16, s_I/16] into [H/16, c_I/16]
            {
                let src_off = src + src_col_tiles * fc1_tbytes;
                let dst_off =
                    (up_first / 16) * h_tiles * fc1_tbytes + dst_col_tiles * fc1_tbytes;
                if fc1_s_row == fc1_ov_row && fc1_c_row == fc1_ov_row {
                    ops.push(RepackCopyOp::Copy1D {
                        src_offset: src_off,
                        dst_buffer: Fitq2TargetBuffer::TierW13(dst_bundle.fc1_tier),
                        dst_offset: dst_off,
                        bytes: h_tiles * fc1_ov_row,
                    });
                } else {
                    ops.push(RepackCopyOp::Copy2D {
                        src_offset: src_off,
                        src_pitch: fc1_s_row,
                        dst_buffer: Fitq2TargetBuffer::TierW13(dst_bundle.fc1_tier),
                        dst_offset: dst_off,
                        dst_pitch: fc1_c_row,
                        width_bytes: fc1_ov_row,
                        height: h_tiles,
                    });
                }
                src += fc1_s_tiles;
            }

            // 3. down tiles: contiguous along k_tile = I/16 -> single 1D copy per overlapping rank
            ops.push(RepackCopyOp::Copy1D {
                src_offset: src + src_col_tiles * fc2_row,
                dst_buffer: Fitq2TargetBuffer::TierW2(dst_bundle.fc2_tier),
                dst_offset: (down_first / 16) * fc2_row + dst_col_tiles * fc2_row,
                bytes: fc2_ov_tiles,
            });
            src += fc2_s_tiles;

            // 4. gate_srow (if gated): sharded along I
            if target.gated {
                ops.push(RepackCopyOp::Copy1D {
                    src_offset: src + src_col_off * 4,
                    dst_buffer: Fitq2TargetBuffer::TierW13Srow(dst_bundle.fc1_tier),
                    dst_offset: hdr1 + dst_bundle.fc1_local * fc1_c_srow + dst_col_off * 4,
                    bytes: fc1_ov_srow,
                });
                src += fc1_s_srow;
            }

            // 5. up_srow: sharded along I
            ops.push(RepackCopyOp::Copy1D {
                src_offset: src + src_col_off * 4,
                dst_buffer: Fitq2TargetBuffer::TierW13Srow(dst_bundle.fc1_tier),
                dst_offset: hdr1 + (up_first + dst_col_off) * 4,
                bytes: fc1_ov_srow,
            });
            src += fc1_s_srow;

            // 6. down_srow: replicated across all Spark ranks -> copy once from first overlapping rank
            if covered_cols == 0 {
                ops.push(RepackCopyOp::Copy1D {
                    src_offset: src,
                    dst_buffer: Fitq2TargetBuffer::TierW2Srow(dst_bundle.fc2_tier),
                    dst_offset: hdr2 + dst_bundle.fc2_local * fc2_srow,
                    bytes: fc2_srow,
                });
            }
            src += fc2_srow;

            // 7. gate_suh (if gated): replicated -> copy once from first overlapping rank
            if target.gated {
                if covered_cols == 0 {
                    ops.push(RepackCopyOp::Copy1D {
                        src_offset: src,
                        dst_buffer: Fitq2TargetBuffer::GateSuh,
                        dst_offset: expert_id * suh_svh,
                        bytes: suh_svh,
                    });
                }
                src += suh_svh;
            }

            // 8. up_suh: replicated -> copy once from first overlapping rank
            if covered_cols == 0 {
                ops.push(RepackCopyOp::Copy1D {
                    src_offset: src,
                    dst_buffer: Fitq2TargetBuffer::UpSuh,
                    dst_offset: expert_id * suh_svh,
                    bytes: suh_svh,
                });
            }
            src += suh_svh;

            // 9. down_svh: replicated -> copy once from first overlapping rank
            if covered_cols == 0 {
                ops.push(RepackCopyOp::Copy1D {
                    src_offset: src,
                    dst_buffer: Fitq2TargetBuffer::DownSvh,
                    dst_offset: expert_id * suh_svh,
                    bytes: suh_svh,
                });
            }
            src += suh_svh;

            // 10. intermediate_rotations: [kinds_len, ov_I] F16 from [kinds_len, s_I] into [kinds_len, c_I]
            {
                let src_off = src + src_col_off * 2;
                let dst_off = expert_id * inter_c_total + dst_col_off * 2;
                if inter_s_row == inter_ov_row && inter_c_row == inter_ov_row {
                    ops.push(RepackCopyOp::Copy1D {
                        src_offset: src_off,
                        dst_buffer: Fitq2TargetBuffer::IntermediateRotations,
                        dst_offset: dst_off,
                        bytes: kinds_len * inter_ov_row,
                    });
                } else {
                    ops.push(RepackCopyOp::Copy2D {
                        src_offset: src_off,
                        src_pitch: inter_s_row,
                        dst_buffer: Fitq2TargetBuffer::IntermediateRotations,
                        dst_offset: dst_off,
                        dst_pitch: inter_c_row,
                        width_bytes: inter_ov_row,
                        height: kinds_len,
                    });
                }
                src += inter_s_total;
            }

            ensure!(
                src == src_cursor + expected_share,
                "FITQ 2.0 repack share offset accounting mismatch at Spark TP rank {tp_rank}"
            );
            src_cursor = src;
            covered_cols += ov_width;
        }

        ensure!(
            covered_cols == c_width,
            "FITQ 2.0 repack covered {covered_cols} columns != card local_intermediate {c_width}"
        );

        Ok(Self {
            layer_id: target.layer_id,
            expert_id,
            target_world: target.world,
            target_rank: target.rank,
            spark_world: spark_tp,
            overlapping_spark_tp_ranks: overlap_ranks,
            total_pull_bytes: src_cursor,
            ops,
            compact: compact.is_some(),
        })
    }

    /// Prove no two copy ops in this forward plan write overlapping destination bytes.
    pub fn verify_disjoint_destinations(&self) -> Result<()> {
        let mut by_buf: BTreeMap<Fitq2TargetBuffer, Vec<(usize, usize)>> = BTreeMap::new();
        for op in &self.ops {
            match *op {
                RepackCopyOp::Copy1D {
                    dst_buffer,
                    dst_offset,
                    bytes,
                    ..
                } => {
                    ensure!(bytes > 0, "zero-length forward Copy1D op");
                    let end = dst_offset
                        .checked_add(bytes)
                        .context("forward Copy1D dst overflow")?;
                    by_buf.entry(dst_buffer).or_default().push((dst_offset, end));
                }
                RepackCopyOp::Copy2D {
                    dst_buffer,
                    dst_offset,
                    dst_pitch,
                    width_bytes,
                    height,
                    ..
                } => {
                    ensure!(
                        height > 0 && width_bytes > 0 && width_bytes <= dst_pitch,
                        "invalid forward Copy2D geometry"
                    );
                    let list = by_buf.entry(dst_buffer).or_default();
                    for row in 0..height {
                        let start = dst_offset
                            .checked_add(
                                row.checked_mul(dst_pitch)
                                    .context("forward Copy2D row overflow")?,
                            )
                            .context("forward Copy2D dst overflow")?;
                        let end = start
                            .checked_add(width_bytes)
                            .context("forward Copy2D end overflow")?;
                        list.push((start, end));
                    }
                }
            }
        }
        for (buf, mut ranges) in by_buf {
            ranges.sort_unstable();
            for pair in ranges.windows(2) {
                ensure!(
                    pair[0].1 <= pair[1].0,
                    "overlapping forward destination write on {}: {:?} vs {:?}",
                    buf.arena_name(),
                    pair[0],
                    pair[1]
                );
            }
        }
        Ok(())
    }

    /// Execute this repack plan purely in host memory (bit-exact oracle for unit tests).
    pub fn execute_cpu(
        &self,
        pull_slot: &[u8],
        dst_buffers: &mut BTreeMap<String, Vec<u8>>,
    ) -> Result<()> {
        ensure!(
            pull_slot.len() >= self.total_pull_bytes,
            "pull slot {} < required {}",
            pull_slot.len(),
            self.total_pull_bytes
        );
        for op in &self.ops {
            match *op {
                RepackCopyOp::Copy1D {
                    src_offset,
                    dst_buffer,
                    dst_offset,
                    bytes,
                } => {
                    let name = dst_buffer.arena_name();
                    let dst = dst_buffers
                        .get_mut(&name)
                        .with_context(|| format!("missing destination buffer {name}"))?;
                    ensure!(
                        src_offset
                            .checked_add(bytes)
                            .is_some_and(|end| end <= pull_slot.len())
                            && dst_offset
                                .checked_add(bytes)
                                .is_some_and(|end| end <= dst.len()),
                        "Copy1D bounds error on {name}"
                    );
                    dst[dst_offset..dst_offset + bytes]
                        .copy_from_slice(&pull_slot[src_offset..src_offset + bytes]);
                }
                RepackCopyOp::Copy2D {
                    src_offset,
                    src_pitch,
                    dst_buffer,
                    dst_offset,
                    dst_pitch,
                    width_bytes,
                    height,
                } => {
                    let name = dst_buffer.arena_name();
                    let dst = dst_buffers
                        .get_mut(&name)
                        .with_context(|| format!("missing destination buffer {name}"))?;
                    ensure!(
                        height > 0
                            && width_bytes > 0
                            && width_bytes <= src_pitch
                            && width_bytes <= dst_pitch,
                        "Copy2D pitch error on {name}"
                    );
                    for row in 0..height {
                        let s = src_offset
                            .checked_add(row.checked_mul(src_pitch).context("Copy2D src overflow")?)
                            .context("Copy2D src offset overflow")?;
                        let d = dst_offset
                            .checked_add(row.checked_mul(dst_pitch).context("Copy2D dst overflow")?)
                            .context("Copy2D dst offset overflow")?;
                        ensure!(
                            s.checked_add(width_bytes)
                                .is_some_and(|end| end <= pull_slot.len())
                                && d.checked_add(width_bytes)
                                    .is_some_and(|end| end <= dst.len()),
                            "Copy2D row {row} bounds error on {name}"
                        );
                        dst[d..d + width_bytes].copy_from_slice(&pull_slot[s..s + width_bytes]);
                    }
                }
            }
        }
        Ok(())
    }

    /// Enqueue this repack plan asynchronously on `repack_stream` using device-to-device hardware
    /// DMA (`copy_d2d_async` + `copy_d2d_2d_async`, zero host RAM, zero custom CUDA kernels).
    ///
    /// # Safety
    /// `pull_slot` holds `self.total_pull_bytes` of completed RDMA shares on the same GPU as
    /// `target`; `pull_slot` and `target` remain live and unaliased on `stream` until the
    /// caller's repack completion event queries ready.
    pub unsafe fn enqueue_gpu(
        &self,
        library: &NativeLibrary,
        pull_slot: CuteafdDeviceBuffer,
        target: &Fitq2LayerDeviceTarget,
        stream: *mut c_void,
    ) -> Result<()> {
        ensure!(
            self.compact == target.ragged_map.is_some(),
            "FITQ 2.0 repack plan and device target disagree on compact layout"
        );
        ensure!(
            target.layer_id == self.layer_id
                && target.world == self.target_world
                && target.rank == self.target_rank,
            "repack target (layer={}, rank={}/{}) disagrees with plan (layer={}, rank={}/{})",
            target.layer_id,
            target.rank,
            target.world,
            self.layer_id,
            self.target_rank,
            self.target_world
        );
        ensure!(
            pull_slot.bytes >= self.total_pull_bytes,
            "pull slot device buffer {} < required {}",
            pull_slot.bytes,
            self.total_pull_bytes
        );
        for op in &self.ops {
            match *op {
                RepackCopyOp::Copy1D {
                    src_offset,
                    dst_buffer,
                    dst_offset,
                    bytes,
                } => {
                    let dst_base = target.resolve_buffer(&dst_buffer)?;
                    ensure!(
                        pull_slot.device_id == dst_base.device_id,
                        "GPU Copy1D cross-device mismatch (pull device {} != target device {})",
                        pull_slot.device_id,
                        dst_base.device_id
                    );
                    ensure!(
                        src_offset
                            .checked_add(bytes)
                            .is_some_and(|e| e <= pull_slot.bytes)
                            && dst_offset
                                .checked_add(bytes)
                                .is_some_and(|e| e <= dst_base.bytes),
                        "GPU Copy1D bounds error on {}",
                        dst_buffer.arena_name()
                    );
                    // SAFETY: checked subranges of live device buffers on the same GPU and `stream`.
                    unsafe {
                        let src = CuteafdDeviceBuffer {
                            ptr: pull_slot.ptr.wrapping_byte_add(src_offset),
                            bytes,
                            ..pull_slot
                        };
                        let dst = CuteafdDeviceBuffer {
                            ptr: dst_base.ptr.wrapping_byte_add(dst_offset),
                            bytes,
                            ..dst_base
                        };
                        library.copy_d2d_async(dst, src, bytes, stream)?;
                    }
                }
                RepackCopyOp::Copy2D {
                    src_offset,
                    src_pitch,
                    dst_buffer,
                    dst_offset,
                    dst_pitch,
                    width_bytes,
                    height,
                } => {
                    let dst_base = target.resolve_buffer(&dst_buffer)?;
                    ensure!(
                        pull_slot.device_id == dst_base.device_id,
                        "GPU Copy2D cross-device mismatch (pull device {} != target device {})",
                        pull_slot.device_id,
                        dst_base.device_id
                    );
                    ensure!(
                        height > 0
                            && width_bytes > 0
                            && width_bytes <= src_pitch
                            && width_bytes <= dst_pitch,
                        "GPU Copy2D invalid geometry on {}",
                        dst_buffer.arena_name()
                    );
                    let src_span = height
                        .saturating_sub(1)
                        .checked_mul(src_pitch)
                        .and_then(|v| v.checked_add(width_bytes))
                        .context("GPU Copy2D src span overflow")?;
                    let dst_span = height
                        .saturating_sub(1)
                        .checked_mul(dst_pitch)
                        .and_then(|v| v.checked_add(width_bytes))
                        .context("GPU Copy2D dst span overflow")?;
                    ensure!(
                        src_offset
                            .checked_add(src_span)
                            .is_some_and(|e| e <= pull_slot.bytes)
                            && dst_offset
                                .checked_add(dst_span)
                                .is_some_and(|e| e <= dst_base.bytes),
                        "GPU Copy2D bounds error on {}",
                        dst_buffer.arena_name()
                    );
                    // SAFETY: checked 2D subranges of live device buffers on the same GPU and `stream`.
                    unsafe {
                        let src = CuteafdDeviceBuffer {
                            ptr: pull_slot.ptr.wrapping_byte_add(src_offset),
                            bytes: pull_slot.bytes - src_offset,
                            ..pull_slot
                        };
                        let dst = CuteafdDeviceBuffer {
                            ptr: dst_base.ptr.wrapping_byte_add(dst_offset),
                            bytes: dst_base.bytes - dst_offset,
                            ..dst_base
                        };
                        library.copy_d2d_2d_async(
                            dst,
                            dst_pitch,
                            src,
                            src_pitch,
                            width_bytes,
                            height,
                            stream,
                        )?;
                    }
                }
            }
        }
        Ok(())
    }
}

// =================================================================================================
// Exact Proven Inverse (`RTX Card TP1/TP2 -> Spark Layer::per_expert logical byte streams`, #1564)
// =================================================================================================

/// Device-memory source location of one inverse fragment on `source_card` (GPU VRAM only — never
/// host RAM!).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InverseFragmentSource {
    /// Bytes are already contiguous inside a single weight-arena device buffer on `source_card`.
    /// (The same bytes are ALSO packed into `outbound_slot[staging_offset..+exact_length]` by
    /// [`Fitq2InversePlan::enqueue_gpu`] for transports whose RDMA MR registers only the dedicated
    /// card-local device outbound staging buffer.)
    Direct {
        buffer: Fitq2TargetBuffer,
        offset: usize,
    },
    /// Bytes require a card-local 2D GPU-to-GPU gather copy into `outbound_slot` (e.g. a
    /// non-straddling Spark sub-slice of `tier_w13` or `intermediate_rotations` assembled into one
    /// contiguous Spark extent) before NIC read/write.
    Staged { staging_offset: usize },
}

/// One contributing inverse byte fragment from `source_card` into `dest_spark_rank`'s logical
/// `Layer::per_expert` expert byte stream.
///
/// Offsets are purely in logical `Layer::per_expert` coordinates (no extra wire header, no
/// per-card padding, completely independent of transport 512 KiB piece boundaries).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InverseWireFragment {
    /// Owning RTX card index (`0..world`).
    pub source_card: usize,
    /// Exact contiguous byte offset inside this card's device outbound staging buffer after
    /// running [`Fitq2InversePlan::enqueue_gpu`].
    pub staging_offset: usize,
    /// Direct weight-arena source when already contiguous in a single device buffer, or `Staged`
    /// when a card-local device gather into `outbound_slot` is required.
    pub source: InverseFragmentSource,
    /// Physical destination Spark rank (`0..spark_world`, accounting for EP × TP).
    pub dest_spark_rank: usize,
    /// Logical byte offset inside `dest_spark_rank`'s `Layer::per_expert` stream.
    pub dest_byte_offset: usize,
    /// Exact fragment length in bytes (`> 0`).
    pub exact_length: usize,
}

/// Maximal contiguous outbound-staging fragment produced by coalescing adjacent
/// [`InverseWireFragment`]s that share `(source_card, dest_spark_rank)` and are contiguous in BOTH
/// `outbound_slot` and `dest_spark_rank`'s logical `Layer::per_expert` stream.
///
/// For every non-straddling Spark rank, the entire Spark share collapses into a single
/// [`InverseStagingFragment`] with `dest_byte_offset == 0` and `exact_length == spark_share_bytes`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InverseStagingFragment {
    pub source_card: usize,
    pub staging_offset: usize,
    pub dest_spark_rank: usize,
    pub dest_byte_offset: usize,
    pub exact_length: usize,
}

/// One GPU-to-GPU DMA copy packing bytes from `source_card`'s weight arena into `source_card`'s
/// contiguous device outbound staging buffer (`outbound_slot`, GPU VRAM only — zero host RAM).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InverseStageCopyOp {
    Copy1D {
        src_buffer: Fitq2TargetBuffer,
        src_offset: usize,
        dst_offset: usize,
        bytes: usize,
    },
    Copy2D {
        src_buffer: Fitq2TargetBuffer,
        src_offset: usize,
        src_pitch: usize,
        dst_offset: usize,
        dst_pitch: usize,
        width_bytes: usize,
        height: usize,
    },
}

/// Complete deterministic `TP-RTX -> TP-Spark` exact inverse plan for one card returning one
/// resident FITQ 2.0 expert to the Spark cluster (`#1564` direct card-to-Spark return path).
///
/// Replicated per-expert metadata (`down_srow`, `gate_suh`, `up_suh`, `down_svh`) obeys a
/// deterministic single-writer rule: for each Spark rank `s` owning `[s_first..s_end)`, ONLY the
/// unique RTX card whose `[c_first..c_end)` contains `s_first` (`c_first <= s_first < c_end`)
/// emits those replicated vectors. Therefore:
/// - Every byte of every Spark rank's `Layer::per_expert` stream has **exactly one** writer card.
/// - Straddling Spark ranks (e.g. `spark_tp = 1, 3, 6`, or uneven `spark_tp = 4` on `I = 768`)
///   receive replicated metadata strictly from Card 0, while Card 0 and Card 1 partition sliced
///   tensors (`gate`, `up`, `down`, `gate_srow`, `up_srow`, `intermediate_rotations`) disjointly.
/// - Non-straddling Spark ranks wholly inside Card 1 (e.g. `spark_tp = 2, 4, 8`) receive 100% of
///   their bytes strictly from Card 1 with zero cross-card coordination.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fitq2InversePlan {
    source_geometry: Fitq2TargetGeometry,
    pub layer_id: usize,
    pub expert_id: usize,
    pub source_world: usize,
    pub source_card: usize,
    pub spark_world: usize,
    pub spark_tp: usize,
    pub ep_groups: usize,
    pub ep_rank: usize,
    pub overlapping_spark_tp_ranks: Range<usize>,
    /// Exact total bytes packed into this card's device outbound staging buffer (`sum(exact_length)`).
    pub outbound_staging_bytes: usize,
    pub staging_ops: Vec<InverseStageCopyOp>,
    pub fragments: Vec<InverseWireFragment>,
}

struct InverseDma {
    src: CuteafdDeviceBuffer,
    dst: CuteafdDeviceBuffer,
    src_pitch: usize,
    width: usize,
    rows: usize,
}

impl Fitq2InversePlan {
    /// Build the exact inverse plan for RTX card `target.rank` (of `target.world in {1, 2}`)
    /// returning global expert `expert_id` from resident slot `src_bundle` to a Spark cluster with
    /// topology `(spark_world, spark_tp)` (`ep_groups = spark_world / spark_tp`).
    pub fn build(
        target: &Fitq2TargetGeometry,
        spark_world: usize,
        spark_tp: usize,
        expert_id: usize,
        codes: ExpertCodePair,
        src_bundle: SlotBundle,
    ) -> Result<Self> {
        target.validate()?;
        ensure!(
            expert_id < target.experts,
            "invalid FITQ 2.0 inverse expert_id {expert_id}/{}",
            target.experts
        );
        ensure!(
            (1..=cuteafd_core::MAX_SPARK_WORLD).contains(&spark_world)
                && spark_tp > 0
                && spark_world % spark_tp == 0,
            "invalid FITQ 2.0 inverse Spark topology (spark_world={spark_world}, spark_tp={spark_tp})"
        );
        let ep_groups = spark_world / spark_tp;
        let ep_slot =
            cuteafd_core::tp_units::fitq_expert_group(expert_id, target.experts, ep_groups)
                .map_err(|err| {
                    anyhow::anyhow!(
                        "invalid EP assignment for expert {expert_id}/{} with ep_groups={ep_groups}: {err}",
                        target.experts
                    )
                })?;
        let ep_rank = ep_slot.ep_rank;
        let rank_base = ep_rank * spark_tp;

        let (gate_count, fc1_tbytes, fc2_tbytes) =
            validate_bundle_and_codes(target, codes, src_bundle)?;

        let overlap_ranks = fitq2_overlapping_spark_tp_ranks(
            target.global_intermediate,
            spark_tp,
            target.intermediate_offset,
            target.local_intermediate,
        )?;

        let h = target.hidden;
        let global_i = target.global_intermediate;
        let c_first = target.intermediate_offset;
        let c_width = target.local_intermediate;
        let c_end = c_first + c_width;

        let h_tiles = h / 16;
        let c_tiles = c_width / 16;

        let fc1_c_row = c_tiles * fc1_tbytes;
        let fc1_c_tiles = h_tiles * fc1_c_row;
        let fc2_row = h_tiles * fc2_tbytes;
        let fc2_c_tiles = c_tiles * fc2_row;

        let fc1_c_srow = c_width * 4;
        let fc2_srow = h * 4;
        let suh_svh = h * 2;
        let kinds_len = if target.gated { 3usize } else { 2usize };
        let inter_c_row = c_width * 2;
        let inter_c_total = kinds_len * inter_c_row;

        let hdr1 = fitq_srow_header_bytes(codes.fc1_marker as usize);
        let hdr2 = fitq_srow_header_bytes(codes.fc2_marker as usize);

        struct InverseEmitter {
            source_card: usize,
            staging_ops: Vec<InverseStageCopyOp>,
            fragments: Vec<InverseWireFragment>,
            stage_cursor: usize,
        }
        impl InverseEmitter {
            #[allow(clippy::too_many_arguments)]
            fn emit_sharded_2d(
                &mut self,
                dest_spark_rank: usize,
                straddles: bool,
                src_buffer: Fitq2TargetBuffer,
                card_base: usize,
                card_pitch: usize,
                card_col_bytes: usize,
                spark_base: usize,
                spark_pitch: usize,
                spark_col_bytes: usize,
                ov_row_bytes: usize,
                height: usize,
            ) {
                let stage_base = self.stage_cursor;
                let total_bytes = height * ov_row_bytes;
                let src_off = card_base + card_col_bytes;
                if card_pitch == ov_row_bytes {
                    self.staging_ops.push(InverseStageCopyOp::Copy1D {
                        src_buffer,
                        src_offset: src_off,
                        dst_offset: stage_base,
                        bytes: total_bytes,
                    });
                } else {
                    self.staging_ops.push(InverseStageCopyOp::Copy2D {
                        src_buffer,
                        src_offset: src_off,
                        src_pitch: card_pitch,
                        dst_offset: stage_base,
                        dst_pitch: ov_row_bytes,
                        width_bytes: ov_row_bytes,
                        height,
                    });
                }
                if straddles {
                    // Each row `r` lands at a disjoint sub-slice inside Spark rank's row `r`
                    // (complementary half owned by the other RTX card). Every row is ALREADY
                    // contiguous in `src_buffer` as well as in `outbound_slot`.
                    for r in 0..height {
                        self.fragments.push(InverseWireFragment {
                            source_card: self.source_card,
                            staging_offset: stage_base + r * ov_row_bytes,
                            source: InverseFragmentSource::Direct {
                                buffer: src_buffer,
                                offset: src_off + r * card_pitch,
                            },
                            dest_spark_rank,
                            dest_byte_offset: spark_base + r * spark_pitch + spark_col_bytes,
                            exact_length: ov_row_bytes,
                        });
                    }
                } else {
                    // Non-straddling: all `height` rows are contiguous in Spark's stream.
                    let source = if card_pitch == ov_row_bytes {
                        InverseFragmentSource::Direct {
                            buffer: src_buffer,
                            offset: src_off,
                        }
                    } else {
                        InverseFragmentSource::Staged {
                            staging_offset: stage_base,
                        }
                    };
                    self.fragments.push(InverseWireFragment {
                        source_card: self.source_card,
                        staging_offset: stage_base,
                        source,
                        dest_spark_rank,
                        dest_byte_offset: spark_base,
                        exact_length: total_bytes,
                    });
                }
                self.stage_cursor += total_bytes;
            }

            fn emit_1d(
                &mut self,
                dest_spark_rank: usize,
                src_buffer: Fitq2TargetBuffer,
                src_offset: usize,
                dest_byte_offset: usize,
                bytes: usize,
            ) {
                let stage_base = self.stage_cursor;
                self.staging_ops.push(InverseStageCopyOp::Copy1D {
                    src_buffer,
                    src_offset,
                    dst_offset: stage_base,
                    bytes,
                });
                self.fragments.push(InverseWireFragment {
                    source_card: self.source_card,
                    staging_offset: stage_base,
                    source: InverseFragmentSource::Direct {
                        buffer: src_buffer,
                        offset: src_offset,
                    },
                    dest_spark_rank,
                    dest_byte_offset,
                    exact_length: bytes,
                });
                self.stage_cursor += bytes;
            }
        }

        let mut emitter = InverseEmitter {
            source_card: target.rank,
            staging_ops: Vec::new(),
            fragments: Vec::new(),
            stage_cursor: 0,
        };

        for tp_rank in overlap_ranks.clone() {
            let dest_spark_rank = rank_base + tp_rank;
            let s_shard = routed_shard(global_i, spark_tp, tp_rank).map_err(|err| {
                anyhow::anyhow!(
                    "invalid Spark routed_shard(I={global_i}, tp={spark_tp}, rank={tp_rank}): {err}"
                )
            })?;
            let s_first = s_shard.first;
            let s_width = s_shard.width;
            let s_end = s_first + s_width;

            let ov_first = c_first.max(s_first);
            let ov_end = c_end.min(s_end);
            ensure!(
                ov_first < ov_end
                    && ov_first % FITQ2_ROTATION_BLOCK == 0
                    && (ov_end - ov_first) % FITQ2_ROTATION_BLOCK == 0,
                "inverse intersection [{ov_first}..{ov_end}) at Spark TP rank {tp_rank} violates H{FITQ2_ROTATION_BLOCK} block boundary"
            );
            let ov_width = ov_end - ov_first;
            let straddles = ov_width < s_width;
            // Deterministic single-writer ownership for replicated vectors: the unique card whose
            // `[c_first..c_end)` contains `s_first` (`Card 0` for Card-0-only and straddling Spark
            // ranks; `Card 1` for Card-1-only Spark ranks).
            let owns_replicated = c_first <= s_first && s_first < c_end;
            debug_assert!(
                !(!straddles && !owns_replicated),
                "a non-straddling overlapping Spark rank must always be owned by this card"
            );

            let card_col_off = ov_first - c_first;
            let spark_col_off = ov_first - s_first;
            let card_col_tiles = card_col_off / 16;
            let spark_col_tiles = spark_col_off / 16;
            let s_tiles = s_width / 16;
            let ov_tiles = ov_width / 16;

            let fc1_s_row = s_tiles * fc1_tbytes;
            let fc1_s_tiles = h_tiles * fc1_s_row;
            let fc1_ov_row = ov_tiles * fc1_tbytes;
            let fc2_s_tiles = s_tiles * fc2_row;
            let fc2_ov_tiles = ov_tiles * fc2_row;
            let fc1_s_srow = s_width * 4;
            let fc1_ov_srow = ov_width * 4;
            let inter_s_row = s_width * 2;
            let inter_ov_row = ov_width * 2;
            let inter_s_total = kinds_len * inter_s_row;

            let mut spark_cursor = 0usize;

            // 1. gate tiles (if gated)
            if target.gated {
                emitter.emit_sharded_2d(
                    dest_spark_rank,
                    straddles,
                    Fitq2TargetBuffer::TierW13(src_bundle.fc1_tier),
                    src_bundle.fc1_local * fc1_c_tiles,
                    fc1_c_row,
                    card_col_tiles * fc1_tbytes,
                    spark_cursor,
                    fc1_s_row,
                    spark_col_tiles * fc1_tbytes,
                    fc1_ov_row,
                    h_tiles,
                );
                spark_cursor += fc1_s_tiles;
            }

            // 2. up tiles
            emitter.emit_sharded_2d(
                dest_spark_rank,
                straddles,
                Fitq2TargetBuffer::TierW13(src_bundle.fc1_tier),
                (gate_count + src_bundle.fc1_local) * fc1_c_tiles,
                fc1_c_row,
                card_col_tiles * fc1_tbytes,
                spark_cursor,
                fc1_s_row,
                spark_col_tiles * fc1_tbytes,
                fc1_ov_row,
                h_tiles,
            );
            spark_cursor += fc1_s_tiles;

            // 3. down tiles: contiguous 1D slice in BOTH card arena and Spark stream (even when straddling!)
            emitter.emit_1d(
                dest_spark_rank,
                Fitq2TargetBuffer::TierW2(src_bundle.fc2_tier),
                src_bundle.fc2_local * fc2_c_tiles + card_col_tiles * fc2_row,
                spark_cursor + spark_col_tiles * fc2_row,
                fc2_ov_tiles,
            );
            spark_cursor += fc2_s_tiles;

            // 4. gate_srow (if gated)
            if target.gated {
                emitter.emit_1d(
                    dest_spark_rank,
                    Fitq2TargetBuffer::TierW13Srow(src_bundle.fc1_tier),
                    hdr1 + src_bundle.fc1_local * fc1_c_srow + card_col_off * 4,
                    spark_cursor + spark_col_off * 4,
                    fc1_ov_srow,
                );
                spark_cursor += fc1_s_srow;
            }

            // 5. up_srow
            emitter.emit_1d(
                dest_spark_rank,
                Fitq2TargetBuffer::TierW13Srow(src_bundle.fc1_tier),
                hdr1 + (gate_count + src_bundle.fc1_local) * fc1_c_srow + card_col_off * 4,
                spark_cursor + spark_col_off * 4,
                fc1_ov_srow,
            );
            spark_cursor += fc1_s_srow;

            // 6. down_srow (replicated: emitted ONLY by the single owning card)
            if owns_replicated {
                emitter.emit_1d(
                    dest_spark_rank,
                    Fitq2TargetBuffer::TierW2Srow(src_bundle.fc2_tier),
                    hdr2 + src_bundle.fc2_local * fc2_srow,
                    spark_cursor,
                    fc2_srow,
                );
            }
            spark_cursor += fc2_srow;

            // 7. gate_suh (if gated, replicated)
            if target.gated {
                if owns_replicated {
                    emitter.emit_1d(
                        dest_spark_rank,
                        Fitq2TargetBuffer::GateSuh,
                        expert_id * suh_svh,
                        spark_cursor,
                        suh_svh,
                    );
                }
                spark_cursor += suh_svh;
            }

            // 8. up_suh (replicated)
            if owns_replicated {
                emitter.emit_1d(
                    dest_spark_rank,
                    Fitq2TargetBuffer::UpSuh,
                    expert_id * suh_svh,
                    spark_cursor,
                    suh_svh,
                );
            }
            spark_cursor += suh_svh;

            // 9. down_svh (replicated)
            if owns_replicated {
                emitter.emit_1d(
                    dest_spark_rank,
                    Fitq2TargetBuffer::DownSvh,
                    expert_id * suh_svh,
                    spark_cursor,
                    suh_svh,
                );
            }
            spark_cursor += suh_svh;

            // 10. intermediate_rotations: [kinds_len, local_I] F16
            emitter.emit_sharded_2d(
                dest_spark_rank,
                straddles,
                Fitq2TargetBuffer::IntermediateRotations,
                expert_id * inter_c_total,
                inter_c_row,
                card_col_off * 2,
                spark_cursor,
                inter_s_row,
                spark_col_off * 2,
                inter_ov_row,
                kinds_len,
            );
            spark_cursor += inter_s_total;

            let expected_spark_bytes =
                fitq2_spark_share_bytes_for_local_width(h, s_width, target.gated, codes)?;
            ensure!(
                spark_cursor == expected_spark_bytes,
                "FITQ 2.0 inverse Spark offset accounting mismatch at TP rank {tp_rank}: \
                 {spark_cursor} != {expected_spark_bytes}"
            );
        }

        let InverseEmitter {
            staging_ops,
            fragments,
            stage_cursor,
            ..
        } = emitter;

        // Self-verify staging layout invariants: fragments tile `[0..stage_cursor)` contiguously.
        let mut verify_stage = 0usize;
        let mut last_by_rank: BTreeMap<usize, usize> = BTreeMap::new();
        for frag in &fragments {
            ensure!(frag.exact_length > 0, "zero-length inverse fragment");
            ensure!(
                frag.staging_offset == verify_stage,
                "inverse fragment staging gap/overlap: expected {verify_stage}, got {}",
                frag.staging_offset
            );
            verify_stage = verify_stage
                .checked_add(frag.exact_length)
                .context("inverse outbound staging overflow")?;
            if let Some(&prev_end) = last_by_rank.get(&frag.dest_spark_rank) {
                ensure!(
                    prev_end <= frag.dest_byte_offset,
                    "overlapping or out-of-order inverse fragments for Spark rank {}: {prev_end} > {}",
                    frag.dest_spark_rank,
                    frag.dest_byte_offset
                );
            }
            last_by_rank.insert(
                frag.dest_spark_rank,
                frag.dest_byte_offset
                    .checked_add(frag.exact_length)
                    .context("inverse dest_byte_offset overflow")?,
            );
        }
        ensure!(
            verify_stage == stage_cursor,
            "inverse staging accounting mismatch ({verify_stage} != {stage_cursor})"
        );

        Ok(Self {
            source_geometry: target.clone(),
            layer_id: target.layer_id,
            expert_id,
            source_world: target.world,
            source_card: target.rank,
            spark_world,
            spark_tp,
            ep_groups,
            ep_rank,
            overlapping_spark_tp_ranks: overlap_ranks,
            outbound_staging_bytes: stage_cursor,
            staging_ops,
            fragments,
        })
    }

    /// Coalesce adjacent [`Self::fragments`] that are contiguous in BOTH `outbound_slot` and
    /// `dest_spark_rank`'s logical `Layer::per_expert` byte stream into minimal maximal staging
    /// fragments for GPUDirect RDMA transmission (`#1564`).
    pub fn coalesced_staging_fragments(&self) -> Vec<InverseStagingFragment> {
        let mut out: Vec<InverseStagingFragment> = Vec::new();
        for frag in &self.fragments {
            if let Some(prev) = out.last_mut() {
                if prev.source_card == frag.source_card
                    && prev.dest_spark_rank == frag.dest_spark_rank
                    && prev.staging_offset + prev.exact_length == frag.staging_offset
                    && prev.dest_byte_offset + prev.exact_length == frag.dest_byte_offset
                {
                    prev.exact_length += frag.exact_length;
                    continue;
                }
            }
            out.push(InverseStagingFragment {
                source_card: frag.source_card,
                staging_offset: frag.staging_offset,
                dest_spark_rank: frag.dest_spark_rank,
                dest_byte_offset: frag.dest_byte_offset,
                exact_length: frag.exact_length,
            });
        }
        out
    }

    /// Bound each staged write to one Spark wire piece. A TP2 boundary can
    /// start a fragment partway through a piece, even in the middle of a row.
    pub fn staging_writes(&self) -> impl Iterator<Item = InverseStagingFragment> {
        use crate::shared::experts::pull_ring::PIECE;
        self.coalesced_staging_fragments().into_iter().flat_map(|mut rest| {
            std::iter::from_fn(move || {
                if rest.exact_length == 0 {
                    return None;
                }
                let bytes = rest.exact_length.min(PIECE - rest.dest_byte_offset % PIECE);
                let write = InverseStagingFragment { exact_length: bytes, ..rest };
                rest.staging_offset += bytes;
                rest.dest_byte_offset += bytes;
                rest.exact_length -= bytes;
                Some(write)
            })
        })
    }

    // A card's local width alone cannot distinguish even and uneven TP
    // layouts. Compare in place, including on the per-fragment fast path.
    fn matches_source(&self, target: &Fitq2LayerDeviceTarget) -> bool {
        let g = &self.source_geometry;
        target.ragged_map.is_none()
            && target.layer_id == self.layer_id
            && self.layer_id == g.layer_id
            && target.world == self.source_world
            && self.source_world == g.world
            && target.rank == self.source_card
            && self.source_card == g.rank
            && target.hidden == g.hidden
            && target.global_intermediate == g.global_intermediate
            && target.local_intermediate == g.local_intermediate
            && target.intermediate_offset == g.intermediate_offset
            && target.experts == g.experts
            && target.gated == g.gated
            && target.tile_order == g.tile_order
            && target.tiers == g.tiers
            && target.projection_counts == g.projection_counts
    }

    /// Resolve one [`InverseWireFragment`]'s device source range to a concrete GPU device buffer
    /// view on `target.device_id()` (zero host RAM!).
    ///
    /// # Safety
    /// `target` and `outbound_slot` must remain live on `target.device_id()` while the returned
    /// sub-buffer view is read by DMA or RDMA.
    pub unsafe fn resolve_fragment_device_buffer(
        &self,
        target: &Fitq2LayerDeviceTarget,
        fragment: &InverseWireFragment,
        outbound_slot: CuteafdDeviceBuffer,
    ) -> Result<CuteafdDeviceBuffer> {
        ensure!(
            self.matches_source(target) && fragment.source_card == self.source_card,
            "inverse fragment target mismatch"
        );
        ensure!(
            outbound_slot.device_id == target.device_id(),
            "outbound staging device {} != target device {}",
            outbound_slot.device_id,
            target.device_id()
        );
        let (base, offset, limit) = match fragment.source {
            InverseFragmentSource::Direct { buffer, offset } => {
                let base = target.resolve_buffer(&buffer)?;
                (base, offset, base.bytes)
            }
            InverseFragmentSource::Staged { staging_offset } => (
                outbound_slot,
                staging_offset,
                outbound_slot.bytes.min(self.outbound_staging_bytes),
            ),
        };
        ensure!(
            base.device_id == target.device_id()
                && !base.ptr.is_null()
                && (base.ptr as usize).checked_add(base.bytes).is_some()
                && fragment.exact_length > 0
                && offset
                    .checked_add(fragment.exact_length)
                    .is_some_and(|end| end <= limit),
            "invalid inverse fragment source or range [{offset}..+{}] (limit {limit})",
            fragment.exact_length
        );
        Ok(CuteafdDeviceBuffer {
            ptr: base.ptr.wrapping_byte_add(offset),
            bytes: fragment.exact_length,
            ..base
        })
    }

    /// Execute `self.staging_ops` purely in host memory (bit-exact oracle for GPU outbound staging).
    pub fn execute_cpu(
        &self,
        src_buffers: &BTreeMap<String, Vec<u8>>,
        outbound_slot: &mut [u8],
    ) -> Result<()> {
        ensure!(
            outbound_slot.len() >= self.outbound_staging_bytes,
            "outbound staging slot {} < required {}",
            outbound_slot.len(),
            self.outbound_staging_bytes
        );
        for op in &self.staging_ops {
            match *op {
                InverseStageCopyOp::Copy1D {
                    src_buffer,
                    src_offset,
                    dst_offset,
                    bytes,
                } => {
                    let name = src_buffer.arena_name();
                    let src = src_buffers
                        .get(&name)
                        .with_context(|| format!("missing inverse source buffer {name}"))?;
                    ensure!(
                        src_offset
                            .checked_add(bytes)
                            .is_some_and(|end| end <= src.len())
                            && dst_offset
                                .checked_add(bytes)
                                .is_some_and(|end| end <= outbound_slot.len()),
                        "inverse Copy1D bounds error on {name}"
                    );
                    outbound_slot[dst_offset..dst_offset + bytes]
                        .copy_from_slice(&src[src_offset..src_offset + bytes]);
                }
                InverseStageCopyOp::Copy2D {
                    src_buffer,
                    src_offset,
                    src_pitch,
                    dst_offset,
                    dst_pitch,
                    width_bytes,
                    height,
                } => {
                    let name = src_buffer.arena_name();
                    let src = src_buffers
                        .get(&name)
                        .with_context(|| format!("missing inverse source buffer {name}"))?;
                    ensure!(
                        height > 0
                            && width_bytes > 0
                            && width_bytes <= src_pitch
                            && width_bytes <= dst_pitch,
                        "inverse Copy2D pitch error on {name}"
                    );
                    for row in 0..height {
                        let s = src_offset
                            .checked_add(
                                row.checked_mul(src_pitch)
                                    .context("inverse Copy2D src overflow")?,
                            )
                            .context("inverse Copy2D src offset overflow")?;
                        let d = dst_offset
                            .checked_add(
                                row.checked_mul(dst_pitch)
                                    .context("inverse Copy2D dst overflow")?,
                            )
                            .context("inverse Copy2D dst offset overflow")?;
                        ensure!(
                            s.checked_add(width_bytes)
                                .is_some_and(|end| end <= src.len())
                                && d.checked_add(width_bytes)
                                    .is_some_and(|end| end <= outbound_slot.len()),
                            "inverse Copy2D row {row} bounds error on {name}"
                        );
                        outbound_slot[d..d + width_bytes]
                            .copy_from_slice(&src[s..s + width_bytes]);
                    }
                }
            }
        }
        Ok(())
    }

    // Resolve every range before the first submission. A late missing plane or
    // invalid pitch must never leave a partially staged image on the stream.
    fn prepare_dma(
        &self,
        target: &Fitq2LayerDeviceTarget,
        outbound_slot: CuteafdDeviceBuffer,
    ) -> Result<Vec<InverseDma>> {
        ensure!(
            self.matches_source(target),
            "inverse source target disagrees with planned geometry"
        );
        ensure!(
            self.outbound_staging_bytes > 0
                && outbound_slot.device_id == target.device_id()
                && !outbound_slot.ptr.is_null()
                && outbound_slot.bytes >= self.outbound_staging_bytes,
            "invalid inverse outbound staging buffer"
        );
        let start = outbound_slot.ptr as usize;
        let end = start
            .checked_add(outbound_slot.bytes)
            .context("inverse outbound address overflow")?;
        let mut copies = Vec::with_capacity(self.staging_ops.len());
        let mut cursor = 0;
        for op in &self.staging_ops {
            let (buffer, offset, pitch, dst_offset, width, rows) = match *op {
                InverseStageCopyOp::Copy1D {
                    src_buffer,
                    src_offset,
                    dst_offset,
                    bytes,
                } => (src_buffer, src_offset, bytes, dst_offset, bytes, 1),
                InverseStageCopyOp::Copy2D {
                    src_buffer,
                    src_offset,
                    src_pitch,
                    dst_offset,
                    dst_pitch,
                    width_bytes,
                    height,
                } => {
                    ensure!(
                        dst_pitch == width_bytes,
                        "inverse DMA destination must be packed"
                    );
                    (
                        src_buffer,
                        src_offset,
                        src_pitch,
                        dst_offset,
                        width_bytes,
                        height,
                    )
                }
            };
            let base = target.resolve_buffer(&buffer)?;
            ensure!(
                base.device_id == outbound_slot.device_id
                    && !base.ptr.is_null()
                    && rows > 0
                    && width > 0
                    && width <= pitch
                    && dst_offset == cursor,
                "invalid inverse DMA geometry or device for {}",
                buffer.arena_name()
            );
            let span = (rows - 1)
                .checked_mul(pitch)
                .and_then(|n| n.checked_add(width))
                .context("inverse DMA source span overflow")?;
            let bytes = rows
                .checked_mul(width)
                .context("inverse DMA image overflow")?;
            cursor = dst_offset
                .checked_add(bytes)
                .context("inverse DMA offset overflow")?;
            let src_start = base.ptr as usize;
            let src_end = src_start
                .checked_add(base.bytes)
                .context("inverse source address overflow")?;
            ensure!(
                (end <= src_start || src_end <= start)
                    && offset.checked_add(span).is_some_and(|n| n <= base.bytes)
                    && cursor <= self.outbound_staging_bytes,
                "overlapping or out-of-bounds inverse DMA on {}",
                buffer.arena_name()
            );
            copies.push(InverseDma {
                src: CuteafdDeviceBuffer {
                    ptr: base.ptr.wrapping_byte_add(offset),
                    bytes: span,
                    ..base
                },
                dst: CuteafdDeviceBuffer {
                    ptr: outbound_slot.ptr.wrapping_byte_add(dst_offset),
                    bytes,
                    ..outbound_slot
                },
                src_pitch: pitch,
                width,
                rows,
            });
        }
        ensure!(
            cursor == self.outbound_staging_bytes,
            "incomplete inverse DMA image"
        );
        Ok(copies)
    }

    /// Stage the packed image asynchronously on the source card.
    ///
    /// # Safety
    /// The current CUDA device and the stream's GPU must both equal `target.device_id()`.
    /// Supply live, disjoint allocations on that GPU. Keep the source
    /// pinned and both allocations live through stream completion, including
    /// after submission errors. Only hand off to the NIC after successful
    /// completion, and retain the outbound allocation until the NIC drains.
    pub unsafe fn enqueue_gpu(
        &self,
        library: &NativeLibrary,
        target: &Fitq2LayerDeviceTarget,
        outbound_slot: CuteafdDeviceBuffer,
        stream: *mut c_void,
    ) -> Result<()> {
        for copy in self.prepare_dma(target, outbound_slot)? {
            // SAFETY: prepare_dma checked all source and packed destination
            // ranges. The caller owns their lifetimes and the device stream.
            unsafe {
                if copy.rows == 1 {
                    library.copy_d2d_async(copy.dst, copy.src, copy.width, stream)?;
                } else {
                    library.copy_d2d_2d_async(
                        copy.dst,
                        copy.width,
                        copy.src,
                        copy.src_pitch,
                        copy.width,
                        copy.rows,
                        stream,
                    )?;
                }
            }
        }
        Ok(())
    }
}

fn verify_fragment_intervals(
    label: &str,
    by_spark_rank: BTreeMap<usize, Vec<(usize, usize)>>,
    expected_spark_share_bytes: &BTreeMap<usize, usize>,
) -> Result<()> {
    ensure!(
        !expected_spark_share_bytes.is_empty(),
        "{label}: expected_spark_share_bytes must be non-empty"
    );
    for (&spark_rank, _) in &by_spark_rank {
        ensure!(
            expected_spark_share_bytes.contains_key(&spark_rank),
            "{label}: unexpected fragment for Spark rank {spark_rank}"
        );
    }
    for (&spark_rank, &expected_len) in expected_spark_share_bytes {
        ensure!(
            expected_len > 0,
            "{label}: expected_spark_share_bytes for Spark rank {spark_rank} must be > 0"
        );
        let mut ranges = by_spark_rank
            .get(&spark_rank)
            .cloned()
            .with_context(|| format!("{label}: missing fragments for Spark rank {spark_rank}"))?;
        ranges.sort_unstable();
        ensure!(
            !ranges.is_empty() && ranges[0].0 == 0,
            "{label}: Spark rank {spark_rank} leading gap (first offset {:?})",
            ranges.first().map(|r| r.0)
        );
        for pair in ranges.windows(2) {
            ensure!(
                pair[0].1 <= pair[1].0,
                "{label}: overlapping fragments on Spark rank {spark_rank}: {:?} vs {:?}",
                pair[0],
                pair[1]
            );
            ensure!(
                pair[0].1 == pair[1].0,
                "{label}: gap between fragments on Spark rank {spark_rank}: {:?} vs {:?}",
                pair[0],
                pair[1]
            );
        }
        let end = ranges.last().expect("non-empty").1;
        ensure!(
            end == expected_len,
            "{label}: Spark rank {spark_rank} trailing mismatch (covered {end} != expected {expected_len})"
        );
    }
    Ok(())
}

/// Prove that the set of [`Fitq2InversePlan`]s across all RTX cards `0..world` partitions EVERY
/// target Spark rank's logical `Layer::per_expert` byte stream with 100% disjoint, gap-free
/// coverage (both raw [`Fitq2InversePlan::fragments`] and
/// [`Fitq2InversePlan::coalesced_staging_fragments`]).
pub fn verify_inverse_plans_coverage(
    plans: &[Fitq2InversePlan],
    expected_spark_share_bytes: &BTreeMap<usize, usize>,
) -> Result<()> {
    let first = plans
        .first()
        .context("verify_inverse_plans_coverage requires at least one card plan")?;
    ensure!(
        plans.len() == first.source_world,
        "expected {} card inverse plans for world {}, got {}",
        first.source_world,
        first.source_world,
        plans.len()
    );
    let mut seen_cards = vec![false; first.source_world];
    let mut raw_by_rank: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();
    let mut coalesced_by_rank: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();

    for plan in plans {
        ensure!(
            plan.layer_id == first.layer_id
                && plan.expert_id == first.expert_id
                && plan.source_world == first.source_world
                && plan.spark_world == first.spark_world
                && plan.spark_tp == first.spark_tp
                && plan.ep_groups == first.ep_groups
                && plan.ep_rank == first.ep_rank,
            "mismatched inverse plan metadata across cards"
        );
        let seen = seen_cards
            .get_mut(plan.source_card)
            .with_context(|| format!("invalid source_card {}", plan.source_card))?;
        ensure!(
            !*seen,
            "duplicate inverse plan for source_card {}",
            plan.source_card
        );
        *seen = true;

        for frag in &plan.fragments {
            ensure!(
                frag.source_card == plan.source_card && frag.exact_length > 0,
                "invalid raw inverse fragment metadata"
            );
            ensure!(
                frag.staging_offset
                    .checked_add(frag.exact_length)
                    .is_some_and(|e| e <= plan.outbound_staging_bytes),
                "raw inverse fragment staging range out of bounds"
            );
            let end = frag
                .dest_byte_offset
                .checked_add(frag.exact_length)
                .context("raw inverse fragment dest overflow")?;
            raw_by_rank
                .entry(frag.dest_spark_rank)
                .or_default()
                .push((frag.dest_byte_offset, end));
        }

        for frag in plan.coalesced_staging_fragments() {
            ensure!(
                frag.source_card == plan.source_card && frag.exact_length > 0,
                "invalid coalesced inverse fragment metadata"
            );
            ensure!(
                frag.staging_offset
                    .checked_add(frag.exact_length)
                    .is_some_and(|e| e <= plan.outbound_staging_bytes),
                "coalesced inverse fragment staging range out of bounds"
            );
            let end = frag
                .dest_byte_offset
                .checked_add(frag.exact_length)
                .context("coalesced inverse fragment dest overflow")?;
            coalesced_by_rank
                .entry(frag.dest_spark_rank)
                .or_default()
                .push((frag.dest_byte_offset, end));
        }
    }
    ensure!(
        seen_cards.iter().all(|&s| s),
        "incomplete card coverage across 0..{}",
        first.source_world
    );

    verify_fragment_intervals("raw inverse fragments", raw_by_rank, expected_spark_share_bytes)?;
    verify_fragment_intervals(
        "coalesced staging inverse fragments",
        coalesced_by_rank,
        expected_spark_share_bytes,
    )?;
    Ok(())
}

/// Pure-CPU oracle: reconstruct every target Spark rank's complete `Layer::per_expert` byte stream
/// SOLELY from the emitted `(source_card, staging_offset, dest_spark_rank, dest_byte_offset,
/// exact_length)` fragments, failing closed on ANY duplicate/overlapping byte write or ANY
/// unwritten byte gap!
pub fn reconstruct_spark_streams_from_inverse_plans(
    plans: &[Fitq2InversePlan],
    card_outbound_slots: &BTreeMap<usize, &[u8]>,
    expected_spark_share_bytes: &BTreeMap<usize, usize>,
) -> Result<BTreeMap<usize, Vec<u8>>> {
    verify_inverse_plans_coverage(plans, expected_spark_share_bytes)?;
    let mut streams: BTreeMap<usize, Vec<u8>> = expected_spark_share_bytes
        .iter()
        .map(|(&rank, &len)| (rank, vec![0u8; len]))
        .collect();
    let mut written: BTreeMap<usize, Vec<bool>> = expected_spark_share_bytes
        .iter()
        .map(|(&rank, &len)| (rank, vec![false; len]))
        .collect();

    for plan in plans {
        let slot = *card_outbound_slots
            .get(&plan.source_card)
            .with_context(|| format!("missing outbound staging slot for card {}", plan.source_card))?;
        ensure!(
            slot.len() >= plan.outbound_staging_bytes,
            "card {} outbound slot {} < required {}",
            plan.source_card,
            slot.len(),
            plan.outbound_staging_bytes
        );
        for frag in &plan.fragments {
            let dst = streams
                .get_mut(&frag.dest_spark_rank)
                .with_context(|| format!("missing Spark rank {} stream", frag.dest_spark_rank))?;
            let mask = written
                .get_mut(&frag.dest_spark_rank)
                .expect("matching written map");
            let d_end = frag.dest_byte_offset + frag.exact_length;
            let s_end = frag.staging_offset + frag.exact_length;
            ensure!(
                d_end <= dst.len() && s_end <= slot.len(),
                "inverse fragment bounds error for card {} -> Spark {}",
                frag.source_card,
                frag.dest_spark_rank
            );
            ensure!(
                mask[frag.dest_byte_offset..d_end].iter().all(|&b| !b),
                "duplicate/overlapping byte write on Spark rank {} range [{}..{d_end})",
                frag.dest_spark_rank,
                frag.dest_byte_offset
            );
            dst[frag.dest_byte_offset..d_end]
                .copy_from_slice(&slot[frag.staging_offset..s_end]);
            mask[frag.dest_byte_offset..d_end].fill(true);
        }
    }

    for (&rank, mask) in &written {
        ensure!(
            mask.iter().all(|&b| b),
            "unwritten byte gap on Spark rank {rank}"
        );
    }
    Ok(streams)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::fitq2_staging::{stage_routed_layer, HostArenaSink};
    use cuteafd_loader_io::formats::{
        exl3_storage::{FITQ_FQ2, FITQ_FQ3, FITQ_Q2K3P5, FITQ_Q4K6},
        fitq2::fixture::{generate_custom_checkpoint, FixtureLinearSpec},
    };
    const FITQ_FQ4: usize = 4;
    const FITQ_FQ6: usize = FITQ_Q4K6;
    use cuteafd_loader_placement::{
        formats::fitq2::{plan_routed_layer_staging_ep, ExpertTileOrder},
        plan::checkpoint::{CheckpointView, CoreView},
        serving_capacity::WeightArenaLayout,
        V41Exl3ResidentBuffer,
    };

    #[test]
    fn compact_repack_matches_live_width_and_committed_map() -> Result<()> {
        use super::super::epoch::{compact_master, ReaderEpochTracker};
        // Reversed down locals. Reserve expert 31's eight-block slot and
        // promote expert 33 (five blocks, rotated TP2 split 2+3).
        let mut widths = vec![4; 34];
        widths[29] = 5;
        widths[31] = 8;
        widths[33] = 5;
        widths[32] = 1;
        let mut master = compact_master(&widths, 32)?;
        let specs = master.policy_specs();
        let key = specs[0].expert_pools[33].unwrap();
        let dst = master.reserve_dest_bundle(3, key)?.unwrap();
        let small = master.reserve_dest_bundle(3, specs[0].expert_pools[32].unwrap())?.unwrap();
        let layer = master.layer(3).unwrap();
        let e = widths.len();
        let before = layer.compact_map_words()?;
        assert_eq!((before[e + 31], before[2 * e + 31]), (0, 0));
        let h = fitq2_residency_hidden(&layer.layout)?;
        let truth = SyntheticExpertTruth::new(33, h, 640, false, key.codes);
        let a = truth.spark_stream_for_shard(0, 256);
        let b = truth.spark_stream_for_shard(256, 384);
        let sizes = [a.len(), b.len()];
        let build = |slot, sizes: &[usize]| Fitq2RepackPlan::build_compact(layer, 2, 33, slot, sizes);
        assert!(build(small, &sizes).is_err());
        assert!(build(layer.decode_bundle(29)?.unwrap(), &sizes).is_err());
        assert!(build(dst, &[b.len(), a.len()]).is_err());
        let plan = build(dst, &sizes)?;
        plan.verify_disjoint_destinations()?;
        let mut arena: BTreeMap<_, _> = layer.layout.buffers.iter()
            .map(|buf| (buf.name.clone(), vec![0xa5; buf.bytes])).collect();
        let mut expected = arena.clone();
        plan.execute_cpu(&[a, b].concat(), &mut arena)?;
        let hdr = fitq_srow_header_bytes(key.codes.fc1_marker as usize);
        let block = 8 * (h / 16) * fitq2_marker_tile_bytes(key.codes.fc1_marker).unwrap();
        let mut put = |name: &str, at: usize, bytes: &[u8]| {
            expected.get_mut(name).unwrap()[at..at + bytes.len()].copy_from_slice(bytes);
        };
        let up = 30 * 4 + 8;
        put("tier0_w13", up * block, &truth.up_tiles);
        put("tier0_w2", 0, &truth.down_tiles);
        put("tier0_w13_srow", hdr + up * 128 * 4, &truth.up_srow);
        put("tier0_w2_srow", hdr, &truth.down_srow);
        put("up_suh", 33 * h * 2, &truth.up_suh);
        put("down_svh", 33 * h * 2, &truth.down_svh);
        for (row, bytes) in truth.inter_rot.iter().enumerate() {
            put("intermediate_rotations", (33 * 2 + row) * 1024 * 2, bytes);
        }
        for (name, bytes) in expected {
            assert!(arena[&name] == bytes, "compact repack mismatch in {name}");
        }
        // A single block on rank 2 of TP3 leaves two leading empty shares.
        let one = fitq2_spark_share_bytes_for_local_width(h, 128, false, key.codes)?;
        // EP2 x TP3 puts expert 32 in the second group. The transport
        // catalog omits both empty ranks. Only global rank 5 may send.
        use super::super::{plan_card_pull, Share};
        let target = Fitq2RepackPlan::compact_geometry(layer)?;
        let pull = |shares: &[Share]| {
            plan_card_pull(layer, &target, 6, 3, 32, key.codes, small, shares)
        };
        let sender = Share { rank: 5, bytes: one.try_into()? };
        let (ranks, narrow) = pull(&[sender])?;
        assert_eq!(ranks, [5]);
        assert_eq!(narrow, Fitq2RepackPlan::build_compact(layer, 3, 32, small, &[0, 0, one])?);
        assert!(pull(&[]).is_err());
        assert!(pull(&[Share { rank: 2, ..sender }]).is_err());
        assert!(pull(&[Share { rank: 4, ..sender }, sender]).is_err());
        assert!(pull(&[sender, sender]).is_err());
        assert!(pull(&[Share { bytes: sender.bytes - 1, ..sender }]).is_err());
        assert_eq!(narrow.total_pull_bytes, one);
        assert!(narrow.ops.iter().any(|op| matches!(op,
            RepackCopyOp::Copy1D { dst_buffer: Fitq2TargetBuffer::UpSuh, .. })));
        let tracker = ReaderEpochTracker::new(1)?;
        assert!(master.commit_swap(3, 33, 29, small, &tracker).is_err());
        assert_eq!(master.layer(3).unwrap().compact_map_words()?, before);
        master.commit_swap(3, 33, 29, dst, &tracker)?;
        let after = master.layer(3).unwrap().compact_map_words()?;
        assert_eq!((after[e + 29], after[2 * e + 29]), (0, 0));
        assert_eq!((after[e + 33], after[2 * e + 33]), ((up as i32) << 12 | 5, 5));
        Ok(())
    }

    /// Deterministic unique-byte generator keyed by `(tag, expert, row, col, sub_byte)` so ANY
    /// byte misplacement, row/column transposition, overlap, or truncation fails loudly.
    fn unique_byte(seed: u64, a: usize, b: usize, c: usize, d: usize) -> u8 {
        let mut x = seed
            ^ ((a as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
            ^ ((b as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9))
            ^ ((c as u64).wrapping_mul(0x94d0_49bb_1331_11eb))
            ^ ((d as u64).wrapping_mul(0x2545_f491_4f6c_dd1d));
        x ^= x >> 30;
        x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^= x >> 31;
        // Avoid 0x00 so unwritten zero bytes can never accidentally match synthetic payloads.
        ((x & 0xff) as u8).max(1)
    }

    /// Ground-truth global unsharded tensors for one expert with unique bytes at every coordinate.
    struct SyntheticExpertTruth {
        hidden: usize,
        global_intermediate: usize,
        gated: bool,
        codes: ExpertCodePair,
        gate_tiles: Vec<u8>,       // [H/16, I/16, fc1_tbytes]
        up_tiles: Vec<u8>,         // [H/16, I/16, fc1_tbytes]
        down_tiles: Vec<u8>,       // [I/16, H/16, fc2_tbytes]
        gate_srow: Vec<u8>,        // [I * 4]
        up_srow: Vec<u8>,          // [I * 4]
        down_srow: Vec<u8>,        // [H * 4]
        gate_suh: Vec<u8>,         // [H * 2]
        up_suh: Vec<u8>,           // [H * 2]
        down_svh: Vec<u8>,         // [H * 2]
        inter_rot: Vec<Vec<u8>>,   // [kinds_len][I * 2]
    }

    impl SyntheticExpertTruth {
        fn new(
            seed: u64,
            hidden: usize,
            global_intermediate: usize,
            gated: bool,
            codes: ExpertCodePair,
        ) -> Self {
            let fc1_tbytes = fitq2_marker_tile_bytes(codes.fc1_marker).unwrap();
            let fc2_tbytes = fitq2_marker_tile_bytes(codes.fc2_marker).unwrap();
            let h_tiles = hidden / 16;
            let i_tiles = global_intermediate / 16;
            let kinds_len = if gated { 3 } else { 2 };

            let mut gate_tiles = vec![0u8; if gated { h_tiles * i_tiles * fc1_tbytes } else { 0 }];
            if gated {
                for kt in 0..h_tiles {
                    for nt in 0..i_tiles {
                        for b in 0..fc1_tbytes {
                            gate_tiles[(kt * i_tiles + nt) * fc1_tbytes + b] =
                                unique_byte(seed ^ 1, kt, nt, b, 0);
                        }
                    }
                }
            }
            let mut up_tiles = vec![0u8; h_tiles * i_tiles * fc1_tbytes];
            for kt in 0..h_tiles {
                for nt in 0..i_tiles {
                    for b in 0..fc1_tbytes {
                        up_tiles[(kt * i_tiles + nt) * fc1_tbytes + b] =
                            unique_byte(seed ^ 2, kt, nt, b, 0);
                    }
                }
            }
            let mut down_tiles = vec![0u8; i_tiles * h_tiles * fc2_tbytes];
            for kt in 0..i_tiles {
                for nt in 0..h_tiles {
                    for b in 0..fc2_tbytes {
                        down_tiles[(kt * h_tiles + nt) * fc2_tbytes + b] =
                            unique_byte(seed ^ 3, kt, nt, b, 0);
                    }
                }
            }
            let gate_srow = if gated {
                (0..global_intermediate * 4)
                    .map(|i| unique_byte(seed ^ 4, i, 0, 0, 0))
                    .collect()
            } else {
                Vec::new()
            };
            let up_srow = (0..global_intermediate * 4)
                .map(|i| unique_byte(seed ^ 5, i, 0, 0, 0))
                .collect();
            let down_srow = (0..hidden * 4)
                .map(|i| unique_byte(seed ^ 6, i, 0, 0, 0))
                .collect();
            let gate_suh = if gated {
                (0..hidden * 2)
                    .map(|i| unique_byte(seed ^ 7, i, 0, 0, 0))
                    .collect()
            } else {
                Vec::new()
            };
            let up_suh = (0..hidden * 2)
                .map(|i| unique_byte(seed ^ 8, i, 0, 0, 0))
                .collect();
            let down_svh = (0..hidden * 2)
                .map(|i| unique_byte(seed ^ 9, i, 0, 0, 0))
                .collect();
            let inter_rot = (0..kinds_len)
                .map(|k| {
                    (0..global_intermediate * 2)
                        .map(|i| unique_byte(seed ^ 10, k, i, 0, 0))
                        .collect()
                })
                .collect();

            Self {
                hidden,
                global_intermediate,
                gated,
                codes,
                gate_tiles,
                up_tiles,
                down_tiles,
                gate_srow,
                up_srow,
                down_srow,
                gate_suh,
                up_suh,
                down_svh,
                inter_rot,
            }
        }

        /// Exact ground-truth Spark `Layer::per_expert` byte stream for a shard `[first..first+width)`.
        fn spark_stream_for_shard(&self, first: usize, width: usize) -> Vec<u8> {
            let fc1_tbytes = fitq2_marker_tile_bytes(self.codes.fc1_marker).unwrap();
            let fc2_tbytes = fitq2_marker_tile_bytes(self.codes.fc2_marker).unwrap();
            let h_tiles = self.hidden / 16;
            let global_i_tiles = self.global_intermediate / 16;
            let first_tile = first / 16;
            let width_tiles = width / 16;
            let mut out = Vec::new();

            // 1. gate tiles
            if self.gated {
                for kt in 0..h_tiles {
                    let row_start = (kt * global_i_tiles + first_tile) * fc1_tbytes;
                    out.extend_from_slice(&self.gate_tiles[row_start..row_start + width_tiles * fc1_tbytes]);
                }
            }
            // 2. up tiles
            for kt in 0..h_tiles {
                let row_start = (kt * global_i_tiles + first_tile) * fc1_tbytes;
                out.extend_from_slice(&self.up_tiles[row_start..row_start + width_tiles * fc1_tbytes]);
            }
            // 3. down tiles
            {
                let start = first_tile * h_tiles * fc2_tbytes;
                let len = width_tiles * h_tiles * fc2_tbytes;
                out.extend_from_slice(&self.down_tiles[start..start + len]);
            }
            // 4. gate_srow
            if self.gated {
                out.extend_from_slice(&self.gate_srow[first * 4..(first + width) * 4]);
            }
            // 5. up_srow
            out.extend_from_slice(&self.up_srow[first * 4..(first + width) * 4]);
            // 6. down_srow
            out.extend_from_slice(&self.down_srow);
            // 7. gate_suh
            if self.gated {
                out.extend_from_slice(&self.gate_suh);
            }
            // 8. up_suh
            out.extend_from_slice(&self.up_suh);
            // 9. down_svh
            out.extend_from_slice(&self.down_svh);
            // 10. intermediate_rotations
            for row in &self.inter_rot {
                out.extend_from_slice(&row[first * 2..(first + width) * 2]);
            }
            out
        }

        /// Ground-truth RTX card arena with this expert placed at `(expert_id, bundle)` inside an
        /// arena otherwise filled with a sentinel (`0xA5`) so untouched slots stay untouched.
        fn rtx_ground_truth_arena(
            &self,
            geom: &Fitq2TargetGeometry,
            expert_id: usize,
            bundle: SlotBundle,
            sentinel: u8,
        ) -> BTreeMap<String, Vec<u8>> {
            let mut arena = empty_rtx_arena(geom, sentinel);
            let fc1_tbytes = fitq2_marker_tile_bytes(self.codes.fc1_marker).unwrap();
            let fc2_tbytes = fitq2_marker_tile_bytes(self.codes.fc2_marker).unwrap();
            let h_tiles = self.hidden / 16;
            let global_i_tiles = self.global_intermediate / 16;
            let c_first = geom.intermediate_offset;
            let c_width = geom.local_intermediate;
            let c_first_tile = c_first / 16;
            let c_tiles = c_width / 16;
            let gate_count = geom.projection_counts[bundle.fc1_tier][0];
            let fc1_slot_bytes = h_tiles * c_tiles * fc1_tbytes;
            let fc2_slot_bytes = c_tiles * h_tiles * fc2_tbytes;
            let hdr1 = fitq_srow_header_bytes(self.codes.fc1_marker as usize);
            let hdr2 = fitq_srow_header_bytes(self.codes.fc2_marker as usize);

            // gate tiles
            if self.gated {
                let dst = arena.get_mut(&format!("tier{}_w13", bundle.fc1_tier)).unwrap();
                let base = bundle.fc1_local * fc1_slot_bytes;
                for kt in 0..h_tiles {
                    let s = (kt * global_i_tiles + c_first_tile) * fc1_tbytes;
                    let d = base + kt * c_tiles * fc1_tbytes;
                    dst[d..d + c_tiles * fc1_tbytes]
                        .copy_from_slice(&self.gate_tiles[s..s + c_tiles * fc1_tbytes]);
                }
            }
            // up tiles
            {
                let dst = arena.get_mut(&format!("tier{}_w13", bundle.fc1_tier)).unwrap();
                let base = (gate_count + bundle.fc1_local) * fc1_slot_bytes;
                for kt in 0..h_tiles {
                    let s = (kt * global_i_tiles + c_first_tile) * fc1_tbytes;
                    let d = base + kt * c_tiles * fc1_tbytes;
                    dst[d..d + c_tiles * fc1_tbytes]
                        .copy_from_slice(&self.up_tiles[s..s + c_tiles * fc1_tbytes]);
                }
            }
            // down tiles
            {
                let dst = arena.get_mut(&format!("tier{}_w2", bundle.fc2_tier)).unwrap();
                let base = bundle.fc2_local * fc2_slot_bytes;
                let s = c_first_tile * h_tiles * fc2_tbytes;
                dst[base..base + fc2_slot_bytes]
                    .copy_from_slice(&self.down_tiles[s..s + fc2_slot_bytes]);
            }
            // gate_srow
            if self.gated {
                let dst = arena.get_mut(&format!("tier{}_w13_srow", bundle.fc1_tier)).unwrap();
                let base = hdr1 + bundle.fc1_local * c_width * 4;
                dst[base..base + c_width * 4]
                    .copy_from_slice(&self.gate_srow[c_first * 4..(c_first + c_width) * 4]);
            }
            // up_srow
            {
                let dst = arena.get_mut(&format!("tier{}_w13_srow", bundle.fc1_tier)).unwrap();
                let base = hdr1 + (gate_count + bundle.fc1_local) * c_width * 4;
                dst[base..base + c_width * 4]
                    .copy_from_slice(&self.up_srow[c_first * 4..(c_first + c_width) * 4]);
            }
            // down_srow
            {
                let dst = arena.get_mut(&format!("tier{}_w2_srow", bundle.fc2_tier)).unwrap();
                let base = hdr2 + bundle.fc2_local * self.hidden * 4;
                dst[base..base + self.hidden * 4].copy_from_slice(&self.down_srow);
            }
            // gate_suh / up_suh / down_svh
            if self.gated {
                let dst = arena.get_mut("gate_suh").unwrap();
                dst[expert_id * self.hidden * 2..(expert_id + 1) * self.hidden * 2]
                    .copy_from_slice(&self.gate_suh);
            }
            arena.get_mut("up_suh").unwrap()
                [expert_id * self.hidden * 2..(expert_id + 1) * self.hidden * 2]
                .copy_from_slice(&self.up_suh);
            arena.get_mut("down_svh").unwrap()
                [expert_id * self.hidden * 2..(expert_id + 1) * self.hidden * 2]
                .copy_from_slice(&self.down_svh);
            // intermediate_rotations
            {
                let kinds_len = self.inter_rot.len();
                let dst = arena.get_mut("intermediate_rotations").unwrap();
                let base = expert_id * kinds_len * c_width * 2;
                for (k, row) in self.inter_rot.iter().enumerate() {
                    let d = base + k * c_width * 2;
                    dst[d..d + c_width * 2]
                        .copy_from_slice(&row[c_first * 2..(c_first + c_width) * 2]);
                }
            }
            arena
        }
    }

    fn empty_rtx_arena(geom: &Fitq2TargetGeometry, fill: u8) -> BTreeMap<String, Vec<u8>> {
        let mut map = BTreeMap::new();
        let h_tiles = geom.hidden / 16;
        let c_tiles = geom.local_intermediate / 16;
        let kinds_len = if geom.gated { 3 } else { 2 };
        for (t, &marker) in geom.tiers.iter().enumerate() {
            let tbytes = fitq2_marker_tile_bytes(marker as u32).unwrap();
            let [g, u, d] = geom.projection_counts[t];
            let slot_tiles = h_tiles * c_tiles * tbytes;
            let hdr = fitq_srow_header_bytes(marker);
            map.insert(format!("tier{t}_w13"), vec![fill; ((g + u) * slot_tiles).max(16)]);
            map.insert(format!("tier{t}_w2"), vec![fill; (d * slot_tiles).max(16)]);
            map.insert(
                format!("tier{t}_w13_srow"),
                vec![fill; hdr + ((g + u) * geom.local_intermediate * 4).max(16)],
            );
            map.insert(
                format!("tier{t}_w2_srow"),
                vec![fill; hdr + (d * geom.hidden * 4).max(16)],
            );
        }
        if geom.gated {
            map.insert("gate_suh".into(), vec![fill; geom.experts * geom.hidden * 2]);
        }
        map.insert("up_suh".into(), vec![fill; geom.experts * geom.hidden * 2]);
        map.insert("down_svh".into(), vec![fill; geom.experts * geom.hidden * 2]);
        map.insert(
            "intermediate_rotations".into(),
            vec![fill; geom.experts * kinds_len * geom.local_intermediate * 2],
        );
        map
    }

    /// Run a complete synthetic bit-exact round-trip proof:
    /// Spark synthetic unique-byte streams -> Forward repack independently onto every RTX card
    /// `0..rtx_world` (pulling ONLY each card's overlapping Spark ranks) -> bit-exact compare vs
    /// ground-truth RTX TP1/TP2 layout -> Inverse unpack independently on every RTX card ->
    /// verify disjoint/gap-free coverage AND bit-exact byte equality of BOTH raw fragments,
    /// `InverseFragmentSource::Direct` arena reads, and `coalesced_staging_fragments()` against
    /// every original Spark rank stream!
    #[allow(clippy::too_many_arguments)]
    fn assert_synthetic_round_trip(
        seed: u64,
        layer_id: usize,
        hidden: usize,
        global_intermediate: usize,
        rtx_world: usize,
        spark_world: usize,
        spark_tp: usize,
        experts: usize,
        expert_id: usize,
        gated: bool,
        tiers: Vec<usize>,
        projection_counts: Vec<[usize; 3]>,
        codes: ExpertCodePair,
        bundle: SlotBundle,
    ) -> Result<()> {
        let ep_groups = spark_world / spark_tp;
        let ep_slot = cuteafd_core::tp_units::fitq_expert_group(expert_id, experts, ep_groups)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let rank_base = ep_slot.ep_rank * spark_tp;

        let truth = SyntheticExpertTruth::new(seed, hidden, global_intermediate, gated, codes);

        // 1. Build ground-truth Spark `Layer::per_expert` streams for every Spark rank in this EP group.
        let mut orig_spark_streams: BTreeMap<usize, Vec<u8>> = BTreeMap::new();
        let mut expected_spark_lens: BTreeMap<usize, usize> = BTreeMap::new();
        for tp_rank in 0..spark_tp {
            let shard = routed_shard(global_intermediate, spark_tp, tp_rank)?;
            let stream = truth.spark_stream_for_shard(shard.first, shard.width);
            let expected_len = fitq2_spark_share_bytes_for_rank(
                hidden,
                global_intermediate,
                spark_tp,
                tp_rank,
                gated,
                codes,
            )?;
            assert_eq!(stream.len(), expected_len);
            let phys_rank = rank_base + tp_rank;
            orig_spark_streams.insert(phys_rank, stream);
            expected_spark_lens.insert(phys_rank, expected_len);
        }

        // 2. Forward repack onto each RTX card `0..rtx_world` independently, pulling ONLY each
        //    card's overlapping Spark ranks!
        let mut card_arenas: BTreeMap<usize, BTreeMap<String, Vec<u8>>> = BTreeMap::new();
        let mut inverse_plans: Vec<Fitq2InversePlan> = Vec::with_capacity(rtx_world);
        let mut card_outbound_bufs: BTreeMap<usize, Vec<u8>> = BTreeMap::new();

        for card in 0..rtx_world {
            let geom = Fitq2TargetGeometry::from_routed_shard(
                layer_id,
                rtx_world,
                card,
                hidden,
                global_intermediate,
                experts,
                gated,
                ExpertTileOrder::InputMajor,
                tiers.clone(),
                projection_counts.clone(),
            )?;

            let overlapping_phys =
                fitq2_overlapping_spark_ranks(&geom, spark_world, spark_tp, expert_id)?;
            let overlapping_tp = fitq2_overlapping_spark_tp_ranks(
                global_intermediate,
                spark_tp,
                geom.intermediate_offset,
                geom.local_intermediate,
            )?;
            assert_eq!(
                overlapping_phys,
                overlapping_tp.clone().map(|tp| rank_base + tp).collect::<Vec<_>>()
            );

            let mut pull_slot = Vec::new();
            let mut share_lens = Vec::with_capacity(overlapping_phys.len());
            for &phys_rank in &overlapping_phys {
                let s = &orig_spark_streams[&phys_rank];
                share_lens.push(s.len());
                pull_slot.extend_from_slice(s);
            }
            assert_eq!(pull_slot.len(), fitq2_card_pull_bytes(&geom, spark_tp, codes)?);

            let fwd = Fitq2RepackPlan::build(
                &geom,
                spark_tp,
                expert_id,
                codes,
                bundle,
                &share_lens,
            )?;
            assert_eq!(fwd.total_pull_bytes, pull_slot.len());
            assert_eq!(fwd.overlapping_spark_tp_ranks, overlapping_tp);
            fwd.verify_disjoint_destinations()?;

            let sentinel = 0xA5u8;
            let mut dst_arena = empty_rtx_arena(&geom, sentinel);
            fwd.execute_cpu(&pull_slot, &mut dst_arena)?;

            let expected_arena = truth.rtx_ground_truth_arena(&geom, expert_id, bundle, sentinel);
            for (buf_name, expected_bytes) in &expected_arena {
                assert_eq!(
                    &dst_arena[buf_name], expected_bytes,
                    "forward mismatch: layer={layer_id} H={hidden} I={global_intermediate} \
                     rtx={card}/{rtx_world} spark={spark_world}/tp{spark_tp} gated={gated} buf={buf_name}"
                );
            }

            // 3. Build & execute exact inverse plan on this card independently.
            let inv = Fitq2InversePlan::build(
                &geom,
                spark_world,
                spark_tp,
                expert_id,
                codes,
                bundle,
            )?;
            assert_eq!(inv.source_card, card);
            assert_eq!(inv.source_world, rtx_world);
            assert_eq!(inv.ep_groups, ep_groups);
            assert_eq!(inv.ep_rank, ep_slot.ep_rank);
            use cuteafd_loader_placement::placement::expert_cache::fitq2_card_writeback_bytes_for_codes;
            assert_eq!(
                inv.outbound_staging_bytes as u64,
                fitq2_card_writeback_bytes_for_codes(
                    hidden, global_intermediate, rtx_world, card, spark_tp, gated,
                    codes.fc1_marker, codes.fc2_marker,
                )?,
            );

            let mut outbound = vec![0x5Au8; inv.outbound_staging_bytes];
            inv.execute_cpu(&dst_arena, &mut outbound)?;

            // Verify every `Direct` fragment reads bit-identically from `dst_arena` AND `outbound`!
            for frag in &inv.fragments {
                if let InverseFragmentSource::Direct { buffer, offset } = frag.source {
                    let arena_buf = &dst_arena[&buffer.arena_name()];
                    assert_eq!(
                        &arena_buf[offset..offset + frag.exact_length],
                        &outbound[frag.staging_offset..frag.staging_offset + frag.exact_length],
                        "Direct vs Staged mismatch on card {card} buffer {}",
                        buffer.arena_name()
                    );
                }
            }

            card_arenas.insert(card, dst_arena);
            card_outbound_bufs.insert(card, outbound);
            inverse_plans.push(inv);
        }

        // 4. Verify exact conservation of outbound bytes across all cards == sum of Spark shares!
        let total_outbound: usize = inverse_plans.iter().map(|p| p.outbound_staging_bytes).sum();
        let total_spark: usize = expected_spark_lens.values().sum();
        assert_eq!(
            total_outbound, total_spark,
            "byte conservation failed: outbound {total_outbound} != Spark total {total_spark} \
             (I={global_intermediate}, rtx_world={rtx_world}, spark_tp={spark_tp})"
        );

        // 5. Reconstruct EVERY Spark rank's stream SOLELY from emitted fragments and assert
        //    100% disjoint, gap-free coverage AND bit-exact match vs `orig_spark_streams`!
        let slot_refs: BTreeMap<usize, &[u8]> = card_outbound_bufs
            .iter()
            .map(|(&c, v)| (c, v.as_slice()))
            .collect();
        let reconstructed = reconstruct_spark_streams_from_inverse_plans(
            &inverse_plans,
            &slot_refs,
            &expected_spark_lens,
        )?;
        assert_eq!(
            reconstructed, orig_spark_streams,
            "raw inverse reconstruction mismatch (I={global_intermediate}, rtx_world={rtx_world}, spark_tp={spark_tp})"
        );

        // 6. Also reconstruct using ONLY piece-bounded `staging_writes()` and prove bit-exact match!
        let mut coal_streams: BTreeMap<usize, Vec<u8>> = expected_spark_lens
            .iter()
            .map(|(&r, &l)| (r, vec![0u8; l]))
            .collect();
        let mut coal_written: BTreeMap<usize, Vec<bool>> = expected_spark_lens
            .iter()
            .map(|(&r, &l)| (r, vec![false; l]))
            .collect();
        for plan in &inverse_plans {
            let slot = slot_refs[&plan.source_card];
            for frag in plan.staging_writes() {
                use crate::shared::experts::pull_ring::PIECE;
                assert!(frag.exact_length > 0);
                assert!(frag.dest_byte_offset % PIECE + frag.exact_length <= PIECE);
                let dst = coal_streams.get_mut(&frag.dest_spark_rank).unwrap();
                let mask = coal_written.get_mut(&frag.dest_spark_rank).unwrap();
                let d_end = frag.dest_byte_offset + frag.exact_length;
                assert!(mask[frag.dest_byte_offset..d_end].iter().all(|&b| !b));
                dst[frag.dest_byte_offset..d_end].copy_from_slice(
                    &slot[frag.staging_offset..frag.staging_offset + frag.exact_length],
                );
                mask[frag.dest_byte_offset..d_end].fill(true);
            }
        }
        assert!(coal_written.values().all(|m| m.iter().all(|&b| b)));
        assert_eq!(coal_streams, orig_spark_streams);

        // 7. For every non-straddling Spark rank, prove `coalesced_staging_fragments()` collapses
        //    its entire Spark share into a single contiguous fragment at offset 0!
        for tp_rank in 0..spark_tp {
            let s_shard = routed_shard(global_intermediate, spark_tp, tp_rank)?;
            let phys_rank = rank_base + tp_rank;
            let mut straddled = false;
            for card in 0..rtx_world {
                let c_shard = routed_shard(global_intermediate, rtx_world, card)?;
                if c_shard.first < s_shard.first + s_shard.width
                    && s_shard.first < c_shard.first + c_shard.width
                {
                    let ov_len = (c_shard.first + c_shard.width).min(s_shard.first + s_shard.width)
                        - c_shard.first.max(s_shard.first);
                    if ov_len < s_shard.width {
                        straddled = true;
                    }
                }
            }
            let frags_for_rank: Vec<InverseStagingFragment> = inverse_plans
                .iter()
                .flat_map(|p| p.coalesced_staging_fragments())
                .filter(|f| f.dest_spark_rank == phys_rank)
                .collect();
            if !straddled {
                assert_eq!(
                    frags_for_rank.len(),
                    1,
                    "non-straddling Spark rank {phys_rank} (I={global_intermediate}, rtx_world={rtx_world}, tp={spark_tp}) must coalesce to 1 fragment"
                );
                assert_eq!(frags_for_rank[0].dest_byte_offset, 0);
                assert_eq!(frags_for_rank[0].exact_length, expected_spark_lens[&phys_rank]);
            }
        }

        // Ensure `card_arenas` isn't dead and has exact card count.
        assert_eq!(card_arenas.len(), rtx_world);
        Ok(())
    }

    #[test]
    fn exhaustive_tp1_tp2_even_uneven_straddling_gated_ungated_round_trip() -> Result<()> {
        let intermediates = [640usize, 768, 896, 1024, 1152, 1280, 1408, 1536, 2048];
        let spark_tps = [1usize, 2, 3, 4, 5, 6, 7, 8];
        let code_cases = [
            (
                vec![FITQ_FQ2, FITQ_FQ4],
                vec![[3, 3, 2], [2, 2, 4]],
                ExpertCodePair {
                    fc1_marker: FITQ_FQ2 as u32,
                    fc2_marker: FITQ_FQ4 as u32,
                },
                SlotBundle {
                    fc1_tier: 0,
                    fc1_local: 2,
                    fc2_tier: 1,
                    fc2_local: 3,
                },
            ),
            (
                vec![FITQ_FQ3, FITQ_FQ6],
                vec![[4, 4, 4], [2, 2, 3]],
                ExpertCodePair {
                    fc1_marker: FITQ_FQ3 as u32,
                    fc2_marker: FITQ_FQ6 as u32,
                },
                SlotBundle {
                    fc1_tier: 0,
                    fc1_local: 1,
                    fc2_tier: 1,
                    fc2_local: 2,
                },
            ),
            (
                vec![FITQ_Q2K3P5, FITQ_Q4K6],
                vec![[2, 2, 2], [3, 3, 3]],
                ExpertCodePair {
                    fc1_marker: FITQ_Q2K3P5 as u32,
                    fc2_marker: FITQ_Q4K6 as u32,
                },
                SlotBundle {
                    fc1_tier: 0,
                    fc1_local: 1,
                    fc2_tier: 1,
                    fc2_local: 2,
                },
            ),
        ];

        let mut case_idx = 0u64;
        for &global_i in &intermediates {
            let max_blocks = global_i / FITQ2_ROTATION_BLOCK;
            for &spark_tp in &spark_tps {
                if spark_tp > max_blocks {
                    continue;
                }
                for rtx_world in [1usize, 2] {
                    for gated in [true, false] {
                        let (ref tiers, ref raw_counts, codes, bundle) =
                            code_cases[(case_idx as usize) % code_cases.len()];
                        let counts: Vec<[usize; 3]> = raw_counts
                            .iter()
                            .map(|&[g, u, d]| [if gated { g } else { 0 }, u, d])
                            .collect();
                        assert_synthetic_round_trip(
                            0x1657_0000 + case_idx,
                            (case_idx as usize) % 32,
                            256,
                            global_i,
                            rtx_world,
                            spark_tp,
                            spark_tp,
                            8,
                            (case_idx as usize) % 8,
                            gated,
                            tiers.clone(),
                            counts,
                            codes,
                            bundle,
                        )?;
                        case_idx += 1;
                    }
                }
            }
        }
        assert!(case_idx >= 240, "expected >= 240 matrix cases (incl. TP5 & TP7), ran {case_idx}");
        Ok(())
    }

    #[test]
    fn legacy_equal_size_share_helper_rejects_uneven_h128_blocks() -> Result<()> {
        let fq4 = ExpertCodePair {
            fc1_marker: FITQ_FQ4 as u32,
            fc2_marker: FITQ_FQ4 as u32,
        };
        // Codex #5722 nit: I=640 / TP2 has 5 H128 blocks -> routed_shard gives 384 and 256,
        // NEVER 320/320. Legacy equal-size `fitq2_spark_share_bytes` must fail closed here,
        // while `fitq2_spark_share_bytes_for_rank` returns the exact asymmetric byte counts.
        for &(global_i, tp) in &[(640usize, 2usize), (768, 4), (896, 2), (1152, 5), (1280, 7)] {
            for gated in [true, false] {
                let err = fitq2_spark_share_bytes(256, global_i, tp, gated, fq4).unwrap_err();
                assert!(
                    err.to_string().contains("fitq2_spark_share_bytes_for_rank"),
                    "unexpected uneven error for I={global_i} TP{tp}: {err}"
                );
                let mut widths = Vec::new();
                for r in 0..tp {
                    let shard = routed_shard(global_i, tp, r)?;
                    let rank_bytes =
                        fitq2_spark_share_bytes_for_rank(256, global_i, tp, r, gated, fq4)?;
                    let direct_bytes =
                        fitq2_spark_share_bytes_for_local_width(256, shard.width, gated, fq4)?;
                    assert_eq!(rank_bytes, direct_bytes);
                    widths.push(shard.width);
                }
                assert_eq!(widths.iter().sum::<usize>(), global_i);
            }
        }
        // Even H128 blocks still succeed and match rank 0 == rank 1 identically.
        let even = fitq2_spark_share_bytes(256, 768, 2, true, fq4)?;
        assert_eq!(even, fitq2_spark_share_bytes_for_rank(256, 768, 2, 0, true, fq4)?);
        assert_eq!(even, fitq2_spark_share_bytes_for_rank(256, 768, 2, 1, true, fq4)?);
        Ok(())
    }

    #[test]
    fn tp2_ep_multi_group_straddling_and_interleaved_round_trip() -> Result<()> {
        // Test EP2×TP2 (4 Sparks), EP2×TP3 (6 Sparks, straddling!), EP2×TP4 (8 Sparks, uneven I=768
        // straddling!), and EP3×TP2 (6 Sparks, interleaved EP3 with odd expert count E=7!).
        let configs = [
            // (spark_world, spark_tp, experts, global_i, gated)
            (4usize, 2usize, 8usize, 640usize, true),  // EP2×TP2 uneven I=640
            (4, 2, 7, 896, false),                     // EP2×TP2 uneven I=896, odd E=7, ungated
            (6, 3, 6, 768, true),                      // EP2×TP3 straddling!
            (6, 3, 5, 1152, false),                    // EP2×TP3 uneven I=1152 straddling, odd E=5!
            (8, 4, 8, 768, true),                      // EP2×TP4 uneven I=768 straddling!
            (6, 2, 7, 1408, true),                     // EP3×TP2 interleaved EP3, uneven I=1408!
        ];
        for (idx, &(spark_world, spark_tp, experts, global_i, gated)) in configs.iter().enumerate() {
            let counts = vec![[if gated { 3 } else { 0 }, 3, 3]];
            let codes = ExpertCodePair {
                fc1_marker: FITQ_FQ4 as u32,
                fc2_marker: FITQ_FQ4 as u32,
            };
            let bundle = SlotBundle {
                fc1_tier: 0,
                fc1_local: 2,
                fc2_tier: 0,
                fc2_local: 1,
            };
            // Verify EVERY expert across ALL EP groups!
            for expert_id in 0..experts {
                assert_synthetic_round_trip(
                    0xE900_0000 + (idx as u64) * 100 + expert_id as u64,
                    idx,
                    256,
                    global_i,
                    2,
                    spark_world,
                    spark_tp,
                    experts,
                    expert_id,
                    gated,
                    vec![FITQ_FQ4],
                    counts.clone(),
                    codes,
                    bundle,
                )?;
            }
        }
        Ok(())
    }

    #[test]
    fn tp2_card_pulls_strictly_overlapping_spark_subset_and_single_writer_replicated_ownership()
    -> Result<()> {
        // 1. Even aligned case: I=1024, rtx_world=2, spark_tp=4
        //    Card 0 owns [0..512) -> Sparks [0, 1]; Card 1 owns [512..1024) -> Sparks [2, 3].
        //    ZERO cross-card Spark writes!
        let c0 = Fitq2TargetGeometry::from_routed_shard(
            0, 2, 0, 256, 1024, 4, true, ExpertTileOrder::InputMajor, vec![FITQ_FQ4], vec![[2, 2, 2]],
        )?;
        let c1 = Fitq2TargetGeometry::from_routed_shard(
            0, 2, 1, 256, 1024, 4, true, ExpertTileOrder::InputMajor, vec![FITQ_FQ4], vec![[2, 2, 2]],
        )?;
        assert_eq!(fitq2_overlapping_spark_ranks(&c0, 4, 4, 0)?, vec![0, 1]);
        assert_eq!(fitq2_overlapping_spark_ranks(&c1, 4, 4, 0)?, vec![2, 3]);
        let fq4 = ExpertCodePair { fc1_marker: FITQ_FQ4 as u32, fc2_marker: FITQ_FQ4 as u32 };
        let b = SlotBundle { fc1_tier: 0, fc1_local: 0, fc2_tier: 0, fc2_local: 0 };
        let inv0 = Fitq2InversePlan::build(&c0, 4, 4, 0, fq4, b)?;
        let inv1 = Fitq2InversePlan::build(&c1, 4, 4, 0, fq4, b)?;
        let ranks0: Vec<usize> = inv0.coalesced_staging_fragments().iter().map(|f| f.dest_spark_rank).collect();
        let ranks1: Vec<usize> = inv1.coalesced_staging_fragments().iter().map(|f| f.dest_spark_rank).collect();
        assert_eq!(ranks0, vec![0, 1], "Card 0 writes only Sparks 0 and 1 (1 fragment each)");
        assert_eq!(ranks1, vec![2, 3], "Card 1 writes only Sparks 2 and 3 (1 fragment each)");

        // 2. Straddling uneven case: I=896 (7×128), rtx_world=2 (Card 0=[0..512), Card 1=[512..896)),
        //    spark_tp=3 (Spark 0=[0..384), Spark 1=[384..640) STRADDLES!, Spark 2=[640..896)).
        let u0 = Fitq2TargetGeometry::from_routed_shard(
            1, 2, 0, 256, 896, 4, true, ExpertTileOrder::InputMajor, vec![FITQ_FQ4], vec![[2, 2, 2]],
        )?;
        let u1 = Fitq2TargetGeometry::from_routed_shard(
            1, 2, 1, 256, 896, 4, true, ExpertTileOrder::InputMajor, vec![FITQ_FQ4], vec![[2, 2, 2]],
        )?;
        assert_eq!((u0.intermediate_offset, u0.local_intermediate), (0, 512));
        assert_eq!((u1.intermediate_offset, u1.local_intermediate), (512, 384));
        assert_eq!(fitq2_overlapping_spark_ranks(&u0, 3, 3, 0)?, vec![0, 1]);
        assert_eq!(fitq2_overlapping_spark_ranks(&u1, 3, 3, 0)?, vec![1, 2]);
        let uinv0 = Fitq2InversePlan::build(&u0, 3, 3, 0, fq4, b)?;
        let uinv1 = Fitq2InversePlan::build(&u1, 3, 3, 0, fq4, b)?;
        // On straddling Spark 1: ONLY Card 0 emits replicated buffers (`UpSuh`, `GateSuh`, `DownSvh`, `TierW2Srow`).
        let is_replicated = |f: &InverseWireFragment| {
            matches!(
                f.source,
                InverseFragmentSource::Direct {
                    buffer: Fitq2TargetBuffer::GateSuh
                        | Fitq2TargetBuffer::UpSuh
                        | Fitq2TargetBuffer::DownSvh
                        | Fitq2TargetBuffer::TierW2Srow(_),
                    ..
                }
            )
        };
        assert_eq!(
            uinv0.fragments.iter().filter(|f| f.dest_spark_rank == 1 && is_replicated(f)).count(),
            4,
            "Card 0 must emit all 4 replicated metadata vectors to straddling Spark 1"
        );
        assert_eq!(
            uinv1.fragments.iter().filter(|f| f.dest_spark_rank == 1 && is_replicated(f)).count(),
            0,
            "Card 1 must emit ZERO replicated metadata vectors to straddling Spark 1"
        );
        assert_eq!(
            uinv1.fragments.iter().filter(|f| f.dest_spark_rank == 2 && is_replicated(f)).count(),
            4,
            "Card 1 must emit all 4 replicated metadata vectors to Card-1-only Spark 2"
        );
        Ok(())
    }

    #[test]
    fn real_fitq2_checkpoint_tp2_even_uneven_gated_ungated_and_per_layer_differing_widths()
    -> Result<()> {
        // Build ONE real multi-layer FITQ 2.0 checkpoint with THREE heterogeneous layers (#1646):
        // - Layer 0: H=256, I=640 (UNEVEN 5×128 -> RTX TP2 splits 384 + 256!), gated, mixed fq2 + fq4
        // - Layer 1: H=256, I=768 (EVEN 6×128 -> RTX TP2 splits 384 + 384), ungated, fq3
        // - Layer 2: H=384, I=896 (UNEVEN 7×128 -> RTX TP2 splits 512 + 384!), gated, mixed fq3 + fq6
        let dir = tempfile::tempdir()?;
        let layer_specs: [(usize, usize, usize, bool, [(&str, &str); 3]); 3] = [
            (0, 256, 640, true, [("fq2", "fq2"), ("fq4", "fq4"), ("fq2", "fq4")]),
            (1, 256, 768, false, [("fq3", "fq3"), ("fq3", "fq3"), ("fq3", "fq3")]),
            (2, 384, 896, true, [("fq3", "fq3"), ("fq6", "fq6"), ("fq3", "fq6")]),
        ];

        let mut signs = Vec::new();
        let mut linears = Vec::new();
        for &(layer, h, inter, gated, codes) in &layer_specs {
            let attn_sign = format!("L{layer}.in.attn");
            let mlp_sign = format!("L{layer}.in.mlp");
            signs.push((attn_sign.clone(), h, layer as i64));
            signs.push((mlp_sign.clone(), h, layer as i64));
            linears.push(FixtureLinearSpec {
                record_name: format!("layers.{layer}.attention.wq.weight"),
                layer: layer as i64,
                role: "proj".into(),
                shape: [h, h],
                code: "fq6".into(),
                sign_in: attn_sign,
                shard: 0,
            });
            for (e, &(fc1, fc2)) in codes.iter().enumerate() {
                let down_sign = format!("L{layer}.in.e{e}.down");
                signs.push((down_sign.clone(), inter, layer as i64));
                if gated {
                    linears.push(FixtureLinearSpec {
                        record_name: format!("layers.{layer}.experts.{e}.gate_proj.weight"),
                        layer: layer as i64,
                        role: "proj".into(),
                        shape: [inter, h],
                        code: fc1.into(),
                        sign_in: mlp_sign.clone(),
                        shard: 0,
                    });
                    linears.push(FixtureLinearSpec {
                        record_name: format!("layers.{layer}.experts.{e}.up_proj.weight"),
                        layer: layer as i64,
                        role: "proj".into(),
                        shape: [inter, h],
                        code: fc1.into(),
                        sign_in: mlp_sign.clone(),
                        shard: 0,
                    });
                    linears.push(FixtureLinearSpec {
                        record_name: format!("layers.{layer}.experts.{e}.down_proj.weight"),
                        layer: layer as i64,
                        role: "proj".into(),
                        shape: [h, inter],
                        code: fc2.into(),
                        sign_in: down_sign,
                        shard: 0,
                    });
                } else {
                    linears.push(FixtureLinearSpec {
                        record_name: format!("layers.{layer}.experts.{e}.w1.weight"),
                        layer: layer as i64,
                        role: "proj".into(),
                        shape: [inter, h],
                        code: fc1.into(),
                        sign_in: mlp_sign.clone(),
                        shard: 0,
                    });
                    linears.push(FixtureLinearSpec {
                        record_name: format!("layers.{layer}.experts.{e}.w2.weight"),
                        layer: layer as i64,
                        role: "proj".into(),
                        shape: [h, inter],
                        code: fc2.into(),
                        sign_in: down_sign,
                        shard: 0,
                    });
                }
            }
        }
        let sign_refs: Vec<(&str, usize, i64, usize)> =
            signs.iter().map(|(n, s, l)| (n.as_str(), *s, *l, 0)).collect();
        let exacts = [("norm.weight", "BF16", vec![256], -1i64, "norm", 0usize)];
        generate_custom_checkpoint(dir.path(), 1, 3, Some(Some(128)), &sign_refs, &linears, &exacts);
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;

        // Exercise Spark TP1, TP2, TP3 (straddling!), and TP4 across ALL 3 heterogeneous layers!
        for spark_tp in [1usize, 2, 3, 4] {
            for &(layer_id, h, global_i, gated, _) in &layer_specs {
                let prefix = format!("layers.{layer_id}");

                // 1. Ground-truth Spark arenas & `build_fitq2_spark_export_spec` for `0..spark_tp`.
                let mut spark_sinks = Vec::with_capacity(spark_tp);
                let mut spark_specs = Vec::with_capacity(spark_tp);
                for rank in 0..spark_tp {
                    let sp_plan = plan_routed_layer_staging_ep(
                        &view,
                        &prefix,
                        spark_tp,
                        rank,
                        1,
                        0,
                        true,
                        false,
                        ExpertTileOrder::InputMajor,
                    )?;
                    let mut sink = HostArenaSink::new(WeightArenaLayout::new(
                        format!("sp-l{layer_id}-tp{spark_tp}-r{rank}"),
                        sp_plan.arena_regions.clone(),
                    )?);
                    stage_routed_layer(view.snapshot(), &sp_plan, &mut sink)?;
                    let sp_res = crate::shared::experts::exl3::fitq2::residency_for_fitq2_layer(
                        V41Exl3Layer::Backbone(layer_id),
                        &sp_plan,
                    )?;
                    let spec =
                        build_fitq2_spark_export_spec(&sp_res, ExpertTileOrder::InputMajor)?;
                    assert_eq!(spec.hidden, h);
                    assert_eq!(spec.gated, gated);
                    assert_eq!(spec.local_intermediate, sp_plan.local_intermediate);
                    assert_eq!(spec.intermediate_start, sp_plan.intermediate_start);
                    spark_sinks.push(sink);
                    spark_specs.push(spec);
                }

                // 2. Ground-truth RTX TP2 Card 0 and Card 1 directly from checkpoint.
                let mut rtx_plans = Vec::with_capacity(2);
                let mut rtx_sinks = Vec::with_capacity(2);
                let mut rtx_geoms = Vec::with_capacity(2);
                let mut rtx_repacked_arenas: Vec<BTreeMap<String, Vec<u8>>> = Vec::with_capacity(2);
                for card in 0..2usize {
                    let rtx_plan = plan_routed_layer_staging_ep(
                        &view,
                        &prefix,
                        2,
                        card,
                        1,
                        0,
                        false,
                        false,
                        ExpertTileOrder::InputMajor,
                    )?;
                    let mut sink = HostArenaSink::new(WeightArenaLayout::new(
                        format!("rtx-l{layer_id}-tp2-c{card}"),
                        rtx_plan.arena_regions.clone(),
                    )?);
                    stage_routed_layer(view.snapshot(), &rtx_plan, &mut sink)?;
                    let res = crate::shared::experts::exl3::fitq2::residency_for_fitq2_layer(
                        V41Exl3Layer::Backbone(layer_id),
                        &rtx_plan,
                    )?;

                    // Also test `Fitq2LayerDeviceTarget::from_rtx_weights` on synthetic buffers matching `res`!
                    let dev_bufs: Vec<CuteafdDeviceBuffer> = res
                        .buffers
                        .iter()
                        .map(|b| CuteafdDeviceBuffer {
                            ptr: 0x1000 as *mut c_void,
                            bytes: b.bytes,
                            device_id: card as i32,
                            flags: 0,
                        })
                        .collect();
                    let exl3 = Exl3Weights::fitq2_rtx_for_test(
                        res,
                        ExpertTileOrder::InputMajor,
                        rtx_plan.global_intermediate,
                        false,
                        dev_bufs,
                    );
                    let dev_target = Fitq2LayerDeviceTarget::from_rtx_weights(&exl3)?;
                    assert_eq!(dev_target.world, 2);
                    assert_eq!(dev_target.rank, card);
                    assert_eq!(dev_target.global_intermediate, global_i);
                    assert_eq!(dev_target.local_intermediate, rtx_plan.local_intermediate);
                    assert_eq!(dev_target.intermediate_offset, rtx_plan.intermediate_start);
                    assert_eq!(dev_target.device_id(), card as i32);

                    let mut dst_bufs: BTreeMap<String, Vec<u8>> = rtx_plan
                        .arena_regions
                        .iter()
                        .map(|(name, bytes)| (name.clone(), vec![0u8; *bytes]))
                        .collect();
                    for spec_buf in &exl3.layout.buffers {
                        if !spec_buf.initial_words.is_empty() {
                            let dst = dst_bufs.get_mut(&spec_buf.name).unwrap();
                            for (chunk, &w) in
                                dst.chunks_exact_mut(4).zip(&spec_buf.initial_words)
                            {
                                chunk.copy_from_slice(&w.to_le_bytes());
                            }
                        }
                    }

                    rtx_geoms.push(dev_target.geometry());
                    rtx_plans.push(rtx_plan);
                    rtx_sinks.push(sink);
                    rtx_repacked_arenas.push(dst_bufs);
                }

                let e = rtx_plans[0].experts;
                let local_mask = (1i32 << 9) - 1;

                // 3. Forward repack EVERY expert onto Card 0 and Card 1 independently, THEN run
                //    exact inverse back to all Spark ranks and verify 100% bit-exactness!
                for eid in 0..e {
                    let up_word = rtx_plans[0].descriptor_map[e + eid];
                    let down_word = rtx_plans[0].descriptor_map[2 * e + eid];
                    let bundle = SlotBundle {
                        fc1_tier: (up_word >> 9) as usize,
                        fc1_local: (up_word & local_mask) as usize,
                        fc2_tier: (down_word >> 9) as usize,
                        fc2_local: (down_word & local_mask) as usize,
                    };
                    let codes = ExpertCodePair {
                        fc1_marker: spark_specs[0].experts[eid].fc1_marker,
                        fc2_marker: spark_specs[0].experts[eid].fc2_marker,
                    };

                    // Assemble ground-truth Spark per-expert streams for this expert.
                    let mut orig_streams = BTreeMap::new();
                    let mut expected_lens = BTreeMap::new();
                    for rank in 0..spark_tp {
                        let exp = &spark_specs[rank].experts[eid];
                        let mut bytes = Vec::with_capacity(exp.total_bytes);
                        for ext in &exp.extents {
                            let b = spark_sinks[rank].view_bytes(&ext.buffer_name)?;
                            bytes.extend_from_slice(&b[ext.offset..ext.offset + ext.bytes]);
                        }
                        assert_eq!(bytes.len(), exp.total_bytes);
                        expected_lens.insert(rank, exp.total_bytes);
                        orig_streams.insert(rank, bytes);
                    }

                    let mut inv_plans = Vec::with_capacity(2);
                    let mut outbound_bufs = BTreeMap::new();
                    for card in 0..2usize {
                        let geom = &rtx_geoms[card];
                        let overlap = fitq2_overlapping_spark_tp_ranks(
                            geom.global_intermediate,
                            spark_tp,
                            geom.intermediate_offset,
                            geom.local_intermediate,
                        )?;
                        let mut pull_slot = Vec::new();
                        let mut share_lens = Vec::new();
                        for r in overlap {
                            share_lens.push(orig_streams[&r].len());
                            pull_slot.extend_from_slice(&orig_streams[&r]);
                        }
                        let fwd =
                            Fitq2RepackPlan::build(geom, spark_tp, eid, codes, bundle, &share_lens)?;
                        fwd.verify_disjoint_destinations()?;
                        fwd.execute_cpu(&pull_slot, &mut rtx_repacked_arenas[card])?;

                        let inv = Fitq2InversePlan::build(geom, spark_tp, spark_tp, eid, codes, bundle)?;
                        let mut outbound = vec![0u8; inv.outbound_staging_bytes];
                        inv.execute_cpu(&rtx_repacked_arenas[card], &mut outbound)?;
                        outbound_bufs.insert(card, outbound);
                        inv_plans.push(inv);
                    }

                    let slot_refs: BTreeMap<usize, &[u8]> =
                        outbound_bufs.iter().map(|(&c, v)| (c, v.as_slice())).collect();
                    let reconstructed = reconstruct_spark_streams_from_inverse_plans(
                        &inv_plans,
                        &slot_refs,
                        &expected_lens,
                    )?;
                    assert_eq!(
                        reconstructed, orig_streams,
                        "real checkpoint inverse mismatch on layer={layer_id} spark_tp={spark_tp} expert={eid}"
                    );
                }

                // 4. Verify EVERY buffer of BOTH RTX TP2 cards matches `stage_routed_layer` ground truth!
                for card in 0..2usize {
                    for (name, _) in &rtx_plans[card].arena_regions {
                        assert_eq!(
                            rtx_repacked_arenas[card][name].as_slice(),
                            rtx_sinks[card].view_bytes(name)?,
                            "real checkpoint forward TP2 mismatch on layer={layer_id} card={card} spark_tp={spark_tp} buf={name}"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn fail_closed_validation_errors_across_target_forward_and_inverse() -> Result<()> {
        let fq4 = ExpertCodePair {
            fc1_marker: FITQ_FQ4 as u32,
            fc2_marker: FITQ_FQ4 as u32,
        };
        let bundle = SlotBundle {
            fc1_tier: 0,
            fc1_local: 0,
            fc2_tier: 0,
            fc2_local: 0,
        };

        // 1. Invalid RTX world / rank.
        assert!(Fitq2TargetGeometry::from_routed_shard(
            0, 0, 0, 256, 768, 4, true, ExpertTileOrder::InputMajor, vec![FITQ_FQ4], vec![[2, 2, 2]]
        ).is_err());
        assert!(Fitq2TargetGeometry::from_routed_shard(
            0, 3, 0, 256, 768, 4, true, ExpertTileOrder::InputMajor, vec![FITQ_FQ4], vec![[2, 2, 2]]
        ).is_err());
        assert!(Fitq2TargetGeometry::from_routed_shard(
            0, 2, 2, 256, 768, 4, true, ExpertTileOrder::InputMajor, vec![FITQ_FQ4], vec![[2, 2, 2]]
        ).is_err());

        // 2. Misaligned or non-canonical intermediate_offset / local_intermediate (e.g. 64 instead of 128).
        let mut bad_geom = Fitq2TargetGeometry::from_routed_shard(
            0, 2, 0, 256, 640, 4, true, ExpertTileOrder::InputMajor, vec![FITQ_FQ4], vec![[2, 2, 2]],
        )?;
        bad_geom.local_intermediate = 320;
        assert!(bad_geom.validate().is_err());
        bad_geom.local_intermediate = 256; // swapped rank 0 / rank 1 width on uneven 640!
        assert!(bad_geom.validate().is_err());

        // 3. Valid uneven TP2 card 0 (I=640 -> [0..384)): wrong Spark share count or truncated share.
        let good0 = Fitq2TargetGeometry::from_routed_shard(
            0, 2, 0, 256, 640, 4, true, ExpertTileOrder::InputMajor, vec![FITQ_FQ4], vec![[2, 2, 2]],
        )?;
        let good1 = Fitq2TargetGeometry::from_routed_shard(
            0, 2, 1, 256, 640, 4, true, ExpertTileOrder::InputMajor, vec![FITQ_FQ4], vec![[2, 2, 2]],
        )?;
        let s0 = fitq2_spark_share_bytes_for_rank(256, 640, 2, 0, true, fq4)?;
        let s1 = fitq2_spark_share_bytes_for_rank(256, 640, 2, 1, true, fq4)?;
        assert_ne!(s0, s1, "uneven I=640 TP2 must have distinct rank 0 (384) and rank 1 (256) share bytes");
        // Passing BOTH shares when Card 0 only overlaps Spark 0 MUST fail closed!
        assert!(Fitq2RepackPlan::build(&good0, 2, 0, fq4, bundle, &[s0, s1]).is_err());
        // Truncated share MUST fail closed!
        assert!(Fitq2RepackPlan::build(&good0, 2, 0, fq4, bundle, &[s0 - 4]).is_err());
        // Out-of-bounds expert / slot MUST fail closed!
        assert!(Fitq2RepackPlan::build(&good0, 2, 4, fq4, bundle, &[s0]).is_err());
        assert!(Fitq2RepackPlan::build(
            &good0,
            2,
            0,
            fq4,
            SlotBundle { fc1_tier: 0, fc1_local: 2, fc2_tier: 0, fc2_local: 0 },
            &[s0],
        ).is_err());
        // Spark TP > global_intermediate / 128 MUST fail closed!
        assert!(Fitq2RepackPlan::build(&good0, 6, 0, fq4, bundle, &[s0]).is_err());
        assert!(Fitq2InversePlan::build(&good0, 6, 6, 0, fq4, bundle).is_err());
        // Invalid EP divisibility (spark_world % spark_tp != 0) MUST fail closed!
        assert!(Fitq2InversePlan::build(&good0, 5, 2, 0, fq4, bundle).is_err());

        // 4. Truncated `pull_slot` or `outbound_slot` in `execute_cpu` MUST fail closed!
        let fwd = Fitq2RepackPlan::build(&good0, 2, 0, fq4, bundle, &[s0])?;
        let mut arena = empty_rtx_arena(&good0, 0);
        assert!(fwd.execute_cpu(&vec![0u8; s0 - 1], &mut arena).is_err());
        let inv0 = Fitq2InversePlan::build(&good0, 2, 2, 0, fq4, bundle)?;
        let inv1 = Fitq2InversePlan::build(&good1, 2, 2, 0, fq4, bundle)?;
        assert!(inv0.execute_cpu(&arena, &mut vec![0u8; inv0.outbound_staging_bytes - 1]).is_err());

        // 5. `verify_inverse_plans_coverage` MUST fail closed on duplicate card, overlap, or gap!
        let expected = BTreeMap::from([(0usize, s0), (1usize, s1)]);
        verify_inverse_plans_coverage(&[inv0.clone(), inv1.clone()], &expected)?;
        // Duplicate card 0:
        assert!(verify_inverse_plans_coverage(&[inv0.clone(), inv0.clone()], &expected).is_err());
        // Gap (trim last byte of card 1's last fragment):
        let mut inv1_gap = inv1.clone();
        inv1_gap.fragments.last_mut().unwrap().exact_length -= 1;
        assert!(verify_inverse_plans_coverage(&[inv0.clone(), inv1_gap], &expected).is_err());
        // Overlap (duplicate a fragment from card 0 into card 1):
        let mut inv1_overlap = inv1.clone();
        let mut dup = inv0.fragments[0];
        dup.source_card = 1;
        dup.staging_offset = 0;
        inv1_overlap.fragments.push(dup);
        assert!(verify_inverse_plans_coverage(&[inv0, inv1_overlap], &expected).is_err());

        // 6. `Fitq2LayerDeviceTarget::from_rtx_weights` MUST fail closed on:
        //    - spark=true weights
        //    - world=3
        //    - compact `ragged_map`
        //    - mismatched device_id across buffers
        //    - truncated device buffer
        let mk_res = |world: usize, rank: usize, first: usize, width: usize, ragged: bool| {
            let mut buffers = vec![
                V41Exl3ResidentBuffer { name: "tier0_w13".into(), bytes: 4 * (256 / 16) * (width / 16) * 128, initial_words: vec![] },
                V41Exl3ResidentBuffer { name: "tier0_w2".into(), bytes: 2 * (256 / 16) * (width / 16) * 128, initial_words: vec![] },
                V41Exl3ResidentBuffer { name: "gate_suh".into(), bytes: 4 * 256 * 2, initial_words: vec![] },
                V41Exl3ResidentBuffer { name: "up_suh".into(), bytes: 4 * 256 * 2, initial_words: vec![] },
                V41Exl3ResidentBuffer { name: "down_svh".into(), bytes: 4 * 256 * 2, initial_words: vec![] },
                V41Exl3ResidentBuffer { name: "intermediate_rotations".into(), bytes: 4 * 3 * width * 2, initial_words: vec![] },
                V41Exl3ResidentBuffer { name: "descriptor_map".into(), bytes: 12 * 4, initial_words: vec![0; 12] },
                V41Exl3ResidentBuffer { name: "tier0_w13_srow".into(), bytes: 4 * width * 4, initial_words: vec![] },
                V41Exl3ResidentBuffer { name: "tier0_w2_srow".into(), bytes: 2 * 256 * 4, initial_words: vec![] },
            ];
            if ragged {
                buffers.push(V41Exl3ResidentBuffer { name: "ragged_map".into(), bytes: 12 * 4, initial_words: vec![0; 12] });
            }
            V41Exl3Residency {
                layer: V41Exl3Layer::Backbone(0),
                world,
                rank,
                ep_groups: 1,
                ep_rank: 0,
                total_experts: 4,
                codebook: cuteafd_loader_io::Exl3Codebook::FitqF32,
                ergo_unit_major: false,
                ergo_spark_grouped: false,
                fitq2_abi: Fitq2RoutedAbi::Slots,
                partial_residency: true,
                resident_bitset: Some(vec![0b11]),
                intermediate_start: first,
                experts: 4,
                intermediate: width,
                tiers: vec![FITQ_FQ4],
                projection_counts: vec![[2, 2, 2]],
                unit_map: None,
                buffers,
                loads: vec![],
            }
        };
        let mk_bufs = |res: &V41Exl3Residency, dev: i32| -> Vec<CuteafdDeviceBuffer> {
            res.buffers
                .iter()
                .enumerate()
                .map(|(i, b)| CuteafdDeviceBuffer {
                    ptr: ((i + 1) << 24) as *mut c_void,
                    bytes: b.bytes,
                    device_id: dev,
                    flags: 0,
                })
                .collect()
        };

        // Valid uneven TP2 rank 0 (`I=640` vs `I=768` disambiguated by `global_intermediate`!).
        let r0_640 = mk_res(2, 0, 0, 384, false);
        let b0_640 = mk_bufs(&r0_640, 0);
        let w0_640 = Exl3Weights::fitq2_rtx_for_test(r0_640, ExpertTileOrder::InputMajor, 640, false, b0_640);
        let t0_640 = Fitq2LayerDeviceTarget::from_rtx_weights(&w0_640)?;
        assert_eq!((t0_640.global_intermediate, t0_640.local_intermediate, t0_640.intermediate_offset), (640, 384, 0));

        // Same rank 0 local width 384 with `global_intermediate = 768` (even TP2)!
        let r0_768 = mk_res(2, 0, 0, 384, false);
        let b0_768 = mk_bufs(&r0_768, 0);
        let w0_768 = Exl3Weights::fitq2_rtx_for_test(r0_768, ExpertTileOrder::InputMajor, 768, false, b0_768);
        let t0_768 = Fitq2LayerDeviceTarget::from_rtx_weights(&w0_768)?;
        assert_eq!((t0_768.global_intermediate, t0_768.local_intermediate, t0_768.intermediate_offset), (768, 384, 0));

        // Reject spark=true:
        let r_sp = mk_res(2, 0, 0, 384, false);
        let b_sp = mk_bufs(&r_sp, 0);
        let w_sp = Exl3Weights::fitq2_rtx_for_test(r_sp, ExpertTileOrder::InputMajor, 640, true, b_sp);
        assert!(Fitq2LayerDeviceTarget::from_rtx_weights(&w_sp).is_err());

        // Reject world=3:
        let r_w3 = mk_res(3, 0, 0, 256, false);
        let b_w3 = mk_bufs(&r_w3, 0);
        let w_w3 = Exl3Weights::fitq2_rtx_for_test(r_w3, ExpertTileOrder::InputMajor, 768, false, b_w3);
        assert!(Fitq2LayerDeviceTarget::from_rtx_weights(&w_w3).is_err());

        // Reject compact ragged_map on TP2:
        let r_rag = mk_res(2, 0, 0, 384, true);
        let b_rag = mk_bufs(&r_rag, 0);
        let w_rag = Exl3Weights::fitq2_rtx_for_test(r_rag, ExpertTileOrder::InputMajor, 640, false, b_rag);
        assert!(Fitq2LayerDeviceTarget::from_rtx_weights(&w_rag).is_err());

        // Reject mismatched device_id across buffers:
        let r_dev = mk_res(2, 1, 384, 256, false);
        let mut b_dev = mk_bufs(&r_dev, 1);
        b_dev[0].device_id = 0; // tier0_w13 on wrong GPU!
        let w_dev = Exl3Weights::fitq2_rtx_for_test(r_dev, ExpertTileOrder::InputMajor, 640, false, b_dev);
        assert!(Fitq2LayerDeviceTarget::from_rtx_weights(&w_dev).is_err());

        // Reject truncated device buffer:
        let r_trunc = mk_res(2, 1, 384, 256, false);
        let mut b_trunc = mk_bufs(&r_trunc, 1);
        b_trunc[0].bytes -= 16;
        let w_trunc = Exl3Weights::fitq2_rtx_for_test(r_trunc, ExpertTileOrder::InputMajor, 640, false, b_trunc);
        assert!(Fitq2LayerDeviceTarget::from_rtx_weights(&w_trunc).is_err());

        // 7. `resolve_fragment_device_buffer` resolves Direct & Staged to exact device pointer
        //    offsets on the owning card's GPU and fails closed on cross-device / OOB outbound_slot.
        let r0_ok = mk_res(2, 0, 0, 384, false);
        let b0_ok = mk_bufs(&r0_ok, 0);
        let w0_ok = Exl3Weights::fitq2_rtx_for_test(r0_ok, ExpertTileOrder::InputMajor, 640, false, b0_ok);
        let dev_target0 = Fitq2LayerDeviceTarget::from_rtx_weights(&w0_ok)?;
        let inv_straddle = Fitq2InversePlan::build(&dev_target0.geometry(), 3, 3, 0, fq4, bundle)?;
        let outbound_ok = CuteafdDeviceBuffer {
            ptr: 0x2000_0000 as *mut c_void,
            bytes: inv_straddle.outbound_staging_bytes,
            device_id: 0,
            flags: 0,
        };
        let copies = inv_straddle.prepare_dma(&dev_target0, outbound_ok)?;
        assert_eq!(copies.len(), inv_straddle.staging_ops.len());
        assert_eq!(
            copies.iter().map(|c| c.dst.bytes).sum::<usize>(),
            outbound_ok.bytes
        );
        // Same card and local width but different global shard boundaries.
        assert!(inv_straddle.prepare_dma(&t0_768, outbound_ok).is_err());
        // SAFETY: metadata validation only, no device memory is accessed.
        assert!(unsafe {
            inv_straddle.resolve_fragment_device_buffer(
                &t0_768,
                &inv_straddle.fragments[0],
                outbound_ok,
            )
        }
        .is_err());
        let alias = CuteafdDeviceBuffer {
            ptr: dev_target0.up_suh.ptr,
            ..outbound_ok
        };
        assert!(inv_straddle.prepare_dma(&dev_target0, alias).is_err());
        // The packed image ends just before the first plane, but the
        // reusable allocation extends one byte into it.
        let tail_alias = CuteafdDeviceBuffer {
            ptr: dev_target0.tier_w13[0]
                .ptr
                .wrapping_byte_sub(outbound_ok.bytes),
            bytes: outbound_ok.bytes + 1,
            ..outbound_ok
        };
        assert!(inv_straddle.prepare_dma(&dev_target0, tail_alias).is_err());
        let pitched = copies
            .iter()
            .find(|c| c.rows > 1 && c.src_pitch > c.width)
            .unwrap();
        let row_alias = CuteafdDeviceBuffer {
            ptr: pitched.src.ptr.wrapping_byte_add(pitched.src_pitch),
            ..outbound_ok
        };
        assert!(inv_straddle.prepare_dma(&dev_target0, row_alias).is_err());
        for bad_pitch in [true, false] {
            let mut malformed = inv_straddle.clone();
            let op = malformed
                .staging_ops
                .iter_mut()
                .find(|op| matches!(op, InverseStageCopyOp::Copy2D { .. }))
                .unwrap();
            if let InverseStageCopyOp::Copy2D {
                dst_pitch,
                dst_offset,
                ..
            } = op
            {
                if bad_pitch {
                    *dst_pitch += 1;
                } else {
                    *dst_offset += 1;
                }
            }
            assert!(malformed.prepare_dma(&dev_target0, outbound_ok).is_err());
        }
        let mut late = inv_straddle.clone();
        match late.staging_ops.last_mut().unwrap() {
            InverseStageCopyOp::Copy1D { src_offset, .. }
            | InverseStageCopyOp::Copy2D { src_offset, .. } => *src_offset = usize::MAX,
        }
        assert!(late.prepare_dma(&dev_target0, outbound_ok).is_err());
        late.staging_ops.pop();
        assert!(late.prepare_dma(&dev_target0, outbound_ok).is_err());
        let mut saw_direct = false;
        let mut saw_staged = false;
        for frag in &inv_straddle.fragments {
            // SAFETY: pure pointer-arithmetic view check; no GPU dereference.
            let view = unsafe {
                inv_straddle.resolve_fragment_device_buffer(&dev_target0, frag, outbound_ok)?
            };
            assert_eq!(view.device_id, 0);
            assert_eq!(view.bytes, frag.exact_length);
            match frag.source {
                InverseFragmentSource::Direct { buffer, offset } => {
                    saw_direct = true;
                    let base = dev_target0.resolve_buffer(&buffer)?;
                    assert_eq!(view.ptr as usize, (base.ptr as usize) + offset);
                }
                InverseFragmentSource::Staged { staging_offset } => {
                    saw_staged = true;
                    assert_eq!(view.ptr as usize, (outbound_ok.ptr as usize) + staging_offset);
                }
            }
        }
        assert!(saw_direct && saw_staged, "I=640 TP3 on Card 0 must exercise both Direct and Staged sources");
        let outbound_wrong_gpu = CuteafdDeviceBuffer { device_id: 1, ..outbound_ok };
        assert!(
            unsafe {
                inv_straddle.resolve_fragment_device_buffer(
                    &dev_target0,
                    &inv_straddle.fragments[0],
                    outbound_wrong_gpu,
                )
            }
            .is_err(),
            "cross-GPU outbound_slot must fail closed"
        );
        let outbound_too_small = CuteafdDeviceBuffer {
            bytes: 0,
            ..outbound_ok
        };
        let staged_frag = inv_straddle
            .fragments
            .iter()
            .find(|f| matches!(f.source, InverseFragmentSource::Staged { .. }))
            .expect("staged fragment present");
        let rejects = |target: &Fitq2LayerDeviceTarget, frag: &InverseWireFragment, slot| {
            // SAFETY: pure metadata checks, no device memory is accessed.
            unsafe { inv_straddle.resolve_fragment_device_buffer(target, frag, slot) }.is_err()
        };
        let direct = inv_straddle
            .fragments
            .iter()
            .find(|f| {
                matches!(
                    f.source,
                    InverseFragmentSource::Direct {
                        buffer: Fitq2TargetBuffer::UpSuh,
                        ..
                    }
                )
            })
            .unwrap();
        for invalid in [std::ptr::null_mut(), usize::MAX as *mut c_void] {
            let slot = CuteafdDeviceBuffer {
                ptr: invalid,
                ..outbound_ok
            };
            assert!(rejects(&dev_target0, staged_frag, slot));
            assert!(inv_straddle.prepare_dma(&dev_target0, slot).is_err());
            let mut bad = dev_target0.clone();
            bad.up_suh.ptr = invalid;
            assert!(rejects(&bad, direct, outbound_ok));
            assert!(inv_straddle.prepare_dma(&bad, outbound_ok).is_err());
        }
        let mut wrong = dev_target0.clone();
        wrong.up_suh.device_id = 1;
        assert!(rejects(&wrong, direct, outbound_ok));
        assert!(inv_straddle.prepare_dma(&wrong, outbound_ok).is_err());
        assert!(inv_straddle
            .prepare_dma(&dev_target0, outbound_wrong_gpu)
            .is_err());
        for frag in [direct, staged_frag] {
            let empty = InverseWireFragment {
                exact_length: 0,
                ..*frag
            };
            assert!(rejects(&dev_target0, &empty, outbound_ok));
            let overflow = InverseWireFragment {
                exact_length: usize::MAX,
                ..*frag
            };
            assert!(rejects(&dev_target0, &overflow, outbound_ok));
        }
        let oversized = CuteafdDeviceBuffer {
            bytes: outbound_ok.bytes + 1,
            ..outbound_ok
        };
        let tail = InverseWireFragment {
            source: InverseFragmentSource::Staged {
                staging_offset: outbound_ok.bytes,
            },
            exact_length: 1,
            ..*staged_frag
        };
        assert!(rejects(&dev_target0, &tail, oversized));
        assert!(
            unsafe {
                inv_straddle.resolve_fragment_device_buffer(
                    &dev_target0,
                    staged_frag,
                    outbound_too_small,
                )
            }
            .is_err(),
            "undersized outbound_slot must fail closed"
        );

        Ok(())
    }
}
