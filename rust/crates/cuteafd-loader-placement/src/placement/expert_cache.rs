//! Shared placement & FITQ 2.0 header bridge for `#1520` Step 2 deterministic
//! static expert startup fill (`other_bytes == 0`).
//!
//! - Emits exact named planner [`Component`]s matching `memory_report::reconcile`
//!   for `experts/cache-arena`, `experts/rotations`, `experts/lane-meta`,
//!   `experts/split-work`, `experts/exec-workspace` (when `P == 0 && S > 0`),
//!   and host-pinned `experts/lane-meta-stage`.
//! - Extracts exact per-expert planar `(projection, code_marker)` byte sizes
//!   from a FITQ 2.0 [`CheckpointView`] manifest with zero weight reads.

mod workspace;
mod writeback;
pub use workspace::{complete_layers, fill_workspace_note, solve_workspace, workspace_note, Attempt, CacheWorkspace};
pub use writeback::Writeback;

pub mod handoff;

use super::planner::{Allocation, ByteCurve, Component, Lifetime, Location, Refusal};
use crate::plan::checkpoint::CheckpointView;
use anyhow::{bail, ensure, Context, Result};
use cuteafd_core::expert_cache::{
    PlanarProjectionCost, PlanarProjectionKind, StartupCacheLedger, StartupExpertSpec,
    StartupFillPlan, StartupLayerSpec, OWNER_CACHE_ARENA, OWNER_EXEC_WORKSPACE, OWNER_LANE_META,
    OWNER_LANE_META_STAGE, OWNER_ROTATIONS, OWNER_SPLIT_WORK,
};
use cuteafd_core::memory_layout::Category;
use cuteafd_loader_io::formats::exl3_storage::fitq_srow_header_bytes;
use cuteafd_loader_io::formats::fitq2::{check_slice, fitq2_marker_tile_bytes, Kind, Record};
use std::collections::{BTreeMap, BTreeSet};

/// Exact named planner [`Component`]s for one coordinator GPU's static expert cache
/// ledger (`#1520` §2.1, `other_bytes == 0`).
///
/// Emits nothing when `ledger.total_card_bytes == 0 && ledger.host_lane_meta_stage_bytes == 0`.
pub fn static_cache_components(
    family: &str,
    gpu: u8,
    ledger: &StartupCacheLedger,
    maximum: u64,
) -> Result<Vec<Component>, Refusal> {
    static_cache_components_inner(family, gpu, ledger, true, maximum)
}

/// [`static_cache_components`] omitting `experts/exec-workspace` when the family recipe
/// already emits its own engine-named expert execution workspace (`scratch`, `output`, TP2 routes)
/// for `P == 0 && S > 0`, preventing double-counting while keeping `other_bytes == 0`.
pub fn static_cache_components_without_exec_workspace(
    family: &str,
    gpu: u8,
    ledger: &StartupCacheLedger,
    maximum: u64,
) -> Result<Vec<Component>, Refusal> {
    static_cache_components_inner(family, gpu, ledger, false, maximum)
}

fn static_cache_components_inner(
    family: &str,
    gpu: u8,
    ledger: &StartupCacheLedger,
    include_exec_workspace: bool,
    maximum: u64,
) -> Result<Vec<Component>, Refusal> {
    ledger
        .verify_reconciled()
        .map_err(|e| Refusal::InvalidFact(format!("{family} static expert cache ledger: {e}")))?;
    if ledger.total_card_bytes == 0 && ledger.host_lane_meta_stage_bytes == 0 {
        return Ok(Vec::new());
    }
    let location = Location::coordinator(gpu);
    let mut out = Vec::new();
    let mut push = |suffix: &str,
                    loc: Location,
                    bytes: u64,
                    lifetime: Lifetime,
                    category: Category,
                    group: &str| {
        if bytes > 0 {
            out.push(Component::allocation(
                Allocation::buffer(
                    format!("{family}.expert_cache.{gpu}.{suffix}"),
                    loc,
                    bytes,
                    lifetime,
                    category,
                    group,
                ),
                ByteCurve::fixed(bytes, maximum),
                false,
                maximum,
            ));
        }
    };
    push(
        "arena",
        location,
        ledger.cache_arena_bytes,
        Lifetime::RESIDENT,
        Category::Experts,
        OWNER_CACHE_ARENA,
    );
    push(
        "rotations",
        location,
        ledger.rotations_bytes,
        Lifetime::RESIDENT,
        Category::Experts,
        OWNER_ROTATIONS,
    );
    push(
        "lane_meta",
        location,
        ledger.lane_meta_bytes,
        Lifetime::TARGET,
        Category::Workspace,
        OWNER_LANE_META,
    );
    push(
        "split_work",
        location,
        ledger.split_work_bytes,
        Lifetime::TARGET,
        Category::Workspace,
        OWNER_SPLIT_WORK,
    );
    if include_exec_workspace && ledger.charges_exec_workspace {
        push(
            "exec_workspace",
            location,
            ledger.exec_workspace_bytes,
            Lifetime::RESIDENT,
            Category::Workspace,
            OWNER_EXEC_WORKSPACE,
        );
    }
    push(
        "lane_meta_stage",
        Location::PINNED,
        ledger.host_lane_meta_stage_bytes,
        Lifetime::TARGET,
        Category::Staging,
        OWNER_LANE_META_STAGE,
    );
    Ok(out)
}

/// Read FITQ 2.0 manifest headers only (zero weight file reads) and construct exact
/// checked-`u64` [`StartupLayerSpec`]s for `layers` on `(world, rank)`.
///
/// Each element of `layers` is `(layer_id, layer_prefix, priority_tier, pinned_whole)`. Layers of a ragged package that
/// keep full-width storage have full-width slots; compact TP1 layers charge each projection by width class.
pub fn fitq2_startup_layer_specs(
    view: &CheckpointView,
    layers: &[(usize, String, u8, bool)],
    world: usize,
    rank: usize,
) -> Result<Vec<StartupLayerSpec>> {
    ensure!(
        world > 0 && rank < world,
        "invalid FITQ 2.0 rank {rank} for world {world}"
    );
    let manifest = view.fitq2().context("missing FITQ 2.0 manifest")?;
    let family_gated = crate::plan::checkpoint::header_policy::detect_header_family(&view.config()?)
        .map(crate::plan::checkpoint::header_policy::HeaderFamily::routed_experts_are_gated);
    let mut specs = Vec::with_capacity(layers.len());

    for &(layer_id, ref layer_prefix, priority_tier, pinned_whole) in layers {
        let ragged = manifest.ragged_layer(layer_prefix);
        let compact = ragged.is_some_and(|summary| summary.uses_ragged_storage());
        ensure!(!compact || world == 1, "{layer_prefix}: compact FITQ 2.0 cache slots require TP1");
        let prefix_with_sep = format!("{layer_prefix}.experts.");
        struct Raw<'a> {
            gate: Option<(&'a str, &'a Record)>,
            gate_is_w1: bool,
            up: Option<(&'a str, &'a Record)>,
            fused: Option<(&'a str, &'a Record)>,
            down: Option<(&'a str, &'a Record)>,
        }
        let mut by_expert = BTreeMap::<usize, Raw<'_>>::new();
        for (name, r) in &manifest.records {
            if !matches!(r.kind, Kind::Linear { .. }) {
                continue;
            }
            let Some(tail) = name.strip_prefix(&prefix_with_sep) else {
                continue;
            };
            let (exp_str, proj_raw) = tail
                .split_once('.')
                .with_context(|| format!("{name}: missing expert projection suffix"))?;
            let expert: usize = exp_str
                .parse()
                .with_context(|| format!("{name}: invalid expert index {exp_str:?}"))?;
            let proj = proj_raw.strip_suffix(".weight").unwrap_or(proj_raw);
            let entry = by_expert.entry(expert).or_insert(Raw {
                gate: None,
                gate_is_w1: false,
                up: None,
                fused: None,
                down: None,
            });
            match proj {
                "gate_proj" | "gate" => {
                    ensure!(
                        entry.gate.replace((name.as_str(), r)).is_none(),
                        "{name}: duplicate gate"
                    );
                    entry.gate_is_w1 = false;
                }
                "w1" => {
                    ensure!(
                        entry.gate.replace((name.as_str(), r)).is_none(),
                        "{name}: duplicate gate"
                    );
                    entry.gate_is_w1 = true;
                }
                "up_proj" | "up" | "w3" => {
                    ensure!(
                        entry.up.replace((name.as_str(), r)).is_none(),
                        "{name}: duplicate up"
                    );
                }
                "gate_up_proj" | "gate_up" => {
                    ensure!(
                        entry.fused.replace((name.as_str(), r)).is_none(),
                        "{name}: duplicate gate_up"
                    );
                }
                "down_proj" | "down" | "w2" => {
                    ensure!(
                        entry.down.replace((name.as_str(), r)).is_none(),
                        "{name}: duplicate down"
                    );
                }
                _ => bail!("{name}: unknown routed projection {proj:?}"),
            }
        }
        ensure!(
            !by_expert.is_empty(),
            "no active FITQ 2.0 routed experts found for layer {layer_prefix}"
        );
        let total_experts = by_expert.len();
        ensure!(
            by_expert.keys().copied().eq(0..total_experts),
            "{layer_prefix}: routed experts must be contiguous 0..{total_experts}"
        );

        let mut expected_gated: Option<bool> = None;
        let mut expected_dims: Option<(usize, usize)> = None;
        let mut codes_seen = BTreeSet::<u32>::new();
        let mut expert_specs = Vec::with_capacity(total_experts);

        let marker_of = |r: &Record| -> u32 {
            match r.kind {
                Kind::Linear { marker, .. } => marker,
                _ => unreachable!(),
            }
        };

        for (expert_id, raw) in by_expert {
            let down = raw.down.with_context(|| {
                format!("{layer_prefix}.experts.{expert_id}: missing down projection")
            })?;
            let [hidden, global_intermediate] = down.1.shape.as_slice() else {
                bail!("{}: invalid down shape", down.0);
            };
            let fc1 = crate::formats::fitq2::classify_routed_fc1(
                layer_prefix,
                expert_id,
                *hidden,
                *global_intermediate,
                raw.fused,
                raw.gate,
                raw.gate_is_w1,
                raw.up,
                family_gated,
            )?;
            let record_width = *global_intermediate;
            // Compare the layer geometry across experts before choosing each slot's capacity.
            let slot_intermediate = ragged.map(|summary| summary.full_intermediate());
            let global_intermediate = slot_intermediate.as_ref().unwrap_or(global_intermediate);
            let gated = fc1.is_gated();
            ensure!(!compact || !gated, "{layer_prefix}: compact FITQ cache slots require ungated experts");
            let fc1_marker = marker_of(fc1.primary_record());
            if let Some(prev) = expected_gated {
                ensure!(
                    prev == gated,
                    "{layer_prefix}.experts.{expert_id}: mixed gated and ungated experts"
                );
            } else {
                expected_gated = Some(gated);
            }
            if let Some(dims) = expected_dims {
                ensure!(
                    dims == (*hidden, *global_intermediate),
                    "{layer_prefix}.experts.{expert_id}: inconsistent expert dimensions"
                );
            } else {
                expected_dims = Some((*hidden, *global_intermediate));
            }
            let local_intermediate = if compact {
                let blocks = record_width / 128;
                ensure!(
                    record_width % 128 == 0
                        && blocks > 0
                        && record_width <= *global_intermediate
                        && ragged.and_then(|r| r.expert_blocks(expert_id)) == Some(blocks),
                    "{layer_prefix}: invalid compact width for expert {expert_id}"
                );
                crate::formats::fitq2::compact_slot_blocks(blocks, *global_intermediate / 128)?
                    * 128
            } else {
                crate::formats::fitq2::routed_shard(*global_intermediate, world, rank)
                    .with_context(|| {
                        format!(
                            "{layer_prefix}: invalid FITQ 2.0 routed_shard(I={global_intermediate}, world={world}, rank={rank})"
                        )
                    })?
                    .width
            };
            check_slice(local_intermediate, *hidden)?;
            check_slice(*hidden, local_intermediate)?;

            let fc2_marker = marker_of(down.1);
            codes_seen.insert(fc1_marker);
            codes_seen.insert(fc2_marker);

            let fc1_tbytes = fitq2_marker_tile_bytes(fc1_marker)
                .with_context(|| format!("{layer_prefix}: unknown FITQ 2.0 marker {fc1_marker}"))?;
            let fc2_tbytes = fitq2_marker_tile_bytes(fc2_marker)
                .with_context(|| format!("{layer_prefix}: unknown FITQ 2.0 marker {fc2_marker}"))?;
            let tiles_per_proj = ((*hidden / 16) as u64)
                .checked_mul((local_intermediate / 16) as u64)
                .context("FITQ 2.0 tiles_per_proj overflow")?;

            let fc1_tiles = tiles_per_proj
                .checked_mul(fc1_tbytes as u64)
                .context("FITQ 2.0 fc1 tile bytes overflow")?;
            let fc1_srow = (local_intermediate as u64)
                .checked_mul(4)
                .context("FITQ 2.0 fc1 srow bytes overflow")?;
            let fc1_slot = fc1_tiles
                .checked_add(fc1_srow)
                .context("FITQ 2.0 fc1 slot bytes overflow")?;

            let fc2_tiles = tiles_per_proj
                .checked_mul(fc2_tbytes as u64)
                .context("FITQ 2.0 fc2 tile bytes overflow")?;
            let fc2_srow = (*hidden as u64)
                .checked_mul(4)
                .context("FITQ 2.0 fc2 srow bytes overflow")?;
            let fc2_slot = fc2_tiles
                .checked_add(fc2_srow)
                .context("FITQ 2.0 fc2 slot bytes overflow")?;

            let mut projections = Vec::with_capacity(if gated { 3 } else { 2 });
            if gated {
                projections.push(PlanarProjectionCost {
                    projection: PlanarProjectionKind::Gate,
                    code_marker: fc1_marker,
                    slot_bytes: fc1_slot,
                });
            }
            projections.push(PlanarProjectionCost {
                projection: PlanarProjectionKind::Up,
                code_marker: fc1_marker,
                slot_bytes: fc1_slot,
            });
            projections.push(PlanarProjectionCost {
                projection: PlanarProjectionKind::Down,
                code_marker: fc2_marker,
                slot_bytes: fc2_slot,
            });
            expert_specs.push(StartupExpertSpec {
                expert_id,
                projections,
            });
        }

        let gated = expected_gated.unwrap();
        let (hidden, global_intermediate) = expected_dims.unwrap();
        let local_intermediate = crate::formats::fitq2::routed_shard(
            global_intermediate,
            world,
            rank,
        )
        .with_context(|| {
            format!(
                "{layer_prefix}: invalid FITQ 2.0 routed_shard(I={global_intermediate}, world={world}, rank={rank})"
            )
        })?
        .width;
        let kinds_len = if gated { 3u64 } else { 2u64 };

        // Expert-indexed rotations (`copies = 1` in slot ABI).
        let hidden_rot_tables = if gated { 3u64 } else { 2u64 };
        let suh_svh = (total_experts as u64)
            .checked_mul(hidden as u64)
            .and_then(|v| v.checked_mul(2))
            .and_then(|v| v.checked_mul(hidden_rot_tables))
            .context("FITQ 2.0 suh/svh rotation bytes overflow")?;
        let inter_rot = (total_experts as u64)
            .checked_mul(local_intermediate as u64)
            .and_then(|v| v.checked_mul(kinds_len))
            .and_then(|v| v.checked_mul(2))
            .context("FITQ 2.0 intermediate rotation bytes overflow")?;
        let rotation_bytes = suh_svh
            .checked_add(inter_rot)
            .context("FITQ 2.0 rotation_bytes overflow")?;

        // Descriptor tables (`descriptor_map` 3*E, `global_to_combined` E, `dummy_scales` 1,
        // `unit_scales` E) + Q-tier headers, empty-tier guards, and 256-byte region alignment
        // matching `WeightArenaLayout::new` in `plan_routed_layer_staging_inner`.
        let align256 = |n: u64| {
            n.checked_next_multiple_of(256)
                .context("FITQ 2.0 256-byte arena alignment overflow")
        };
        let experts_u64 = total_experts as u64;
        let descriptor_map_bytes = experts_u64
            .checked_mul(3)
            .and_then(|v| v.checked_mul(4))
            .context("FITQ 2.0 descriptor_map bytes overflow")?;
        let g2c_bytes = experts_u64
            .checked_mul(4)
            .context("FITQ 2.0 global_to_combined bytes overflow")?;
        let dummy_bytes = 4u64;
        let unit_bytes = experts_u64
            .checked_mul(4)
            .context("FITQ 2.0 unit_scales bytes overflow")?;
        let descriptor_map_aligned = align256(descriptor_map_bytes)?;
        let g2c_aligned = align256(g2c_bytes)?;
        let dummy_aligned = align256(dummy_bytes)?;
        let unit_aligned = align256(unit_bytes)?;
        let descriptor_bytes = descriptor_map_aligned
            .checked_add(if compact { descriptor_map_aligned } else { 0 })
            .and_then(|v| v.checked_add(g2c_aligned))
            .and_then(|v| v.checked_add(dummy_aligned))
            .and_then(|v| v.checked_add(unit_aligned))
            .context("FITQ 2.0 descriptor bytes overflow")?;
        let mut tier_headers_and_guards = 0u64;
        for &code in &codes_seen {
            let hdr = fitq_srow_header_bytes(code as usize) as u64;
            // Each tier emits four separately 256B-aligned regions: `w13`, `w2`,
            // `w13_srow`, and `w2_srow`. Each region rounds up to a 256B boundary
            // (padding by < 256B when non-empty, or taking a 16B empty-tier guard
            // rounded up to 256B when empty). The `+ 512` term covers the 256B
            // per-region bound for `w13` and `w2`, and `srow_overhead` (`hdr + 16B`
            // guard, rounded up to 256B) covers each srow region because `check_slice`
            // constrains N and K to multiples of 128 elements (128 * 4B = 512B per
            // f32 row-scale group, which is 256B-aligned).
            let srow_overhead = hdr
                .checked_add(16)
                .context("FITQ 2.0 srow header overhead overflow")
                .and_then(align256)?;
            let per_tier = srow_overhead
                .checked_mul(2)
                .and_then(|v| v.checked_add(512))
                .context("FITQ 2.0 tier header overhead overflow")?;
            tier_headers_and_guards = tier_headers_and_guards
                .checked_add(per_tier)
                .context("FITQ 2.0 tier header sum overflow")?;
        }
        let per_layer_fixed_bytes = descriptor_bytes
            .checked_add(tier_headers_and_guards)
            .context("FITQ 2.0 per_layer_fixed_bytes overflow")?;

        specs.push(StartupLayerSpec {
            layer_id,
            priority_tier,
            pinned_whole,
            gated,
            rotation_bytes,
            per_layer_fixed_bytes,
            experts: expert_specs,
        });
    }

    Ok(specs)
}

/// Helper summarizing a static cache plan for a family's contract (`#1520` Step 2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StaticExpertCacheCharge {
    pub plan: StartupFillPlan,
}

impl StaticExpertCacheCharge {
    pub fn components(
        &self,
        family: &str,
        gpu: u8,
        maximum: u64,
    ) -> Result<Vec<Component>, Refusal> {
        static_cache_components(family, gpu, &self.plan.ledger, maximum)
    }
}

/// Exact FITQ 2.0 per-expert Spark share size in bytes for a rank holding `local_i` columns.
pub fn fitq2_spark_share_bytes_for_local_width_codes(
    hidden: usize,
    local_i: usize,
    gated: bool,
    fc1_marker: u32,
    fc2_marker: u32,
) -> Result<u64> {
    fitq2_fragment_bytes(hidden, local_i, gated, fc1_marker, fc2_marker, true)
}

fn fitq2_fragment_bytes(
    hidden: usize,
    local_i: usize,
    gated: bool,
    fc1_marker: u32,
    fc2_marker: u32,
    owns_replicated: bool,
) -> Result<u64> {
    ensure!(
        hidden > 0 && local_i > 0 && hidden % 16 == 0 && local_i % 16 == 0,
        "invalid FITQ 2.0 share geometry (H={hidden}, local_I={local_i})"
    );
    let fc1_tbytes = fitq2_marker_tile_bytes(fc1_marker)
        .with_context(|| format!("unknown FITQ 2.0 FC1 marker {fc1_marker}"))?;
    let fc2_tbytes = fitq2_marker_tile_bytes(fc2_marker)
        .with_context(|| format!("unknown FITQ 2.0 FC2 marker {fc2_marker}"))?;
    let tiles_per_proj = (hidden / 16)
        .checked_mul(local_i / 16)
        .context("FITQ 2.0 tiles_per_proj overflow")?;
    let fc1_tiles = tiles_per_proj
        .checked_mul(fc1_tbytes)
        .context("FITQ 2.0 fc1_tiles overflow")?;
    let fc2_tiles = tiles_per_proj
        .checked_mul(fc2_tbytes)
        .context("FITQ 2.0 fc2_tiles overflow")?;
    let fc1_srow = local_i
        .checked_mul(4)
        .context("FITQ 2.0 fc1_srow overflow")?;
    let fc2_srow = hidden
        .checked_mul(4)
        .context("FITQ 2.0 fc2_srow overflow")?;
    let suh_svh = hidden
        .checked_mul(2)
        .context("FITQ 2.0 suh_svh overflow")?;
    let kinds_len = if gated { 3usize } else { 2usize };
    let inter_rot = kinds_len
        .checked_mul(local_i)
        .and_then(|v| v.checked_mul(2))
        .context("FITQ 2.0 inter_rot overflow")?;
    let mut total = 0usize;
    let mut add = |n: usize| -> Result<()> {
        total = total.checked_add(n).context("FITQ 2.0 share bytes overflow")?;
        Ok(())
    };
    if gated {
        add(fc1_tiles)?;
        add(fc1_srow)?;
    }
    add(fc1_tiles)?;
    add(fc2_tiles)?;
    add(fc1_srow)?;
    if owns_replicated {
        add(fc2_srow)?;
        add(suh_svh)?;
        add(suh_svh)?;
        if gated {
            add(suh_svh)?;
        }
    }
    add(inter_rot)?;
    Ok(total as u64)
}

/// Exact FITQ 2.0 per-expert Spark share size in bytes for one evenly split H128 rank
/// (`(global_intermediate / 128) % spark_world == 0`). For uneven H128 splits use
/// [`fitq2_spark_share_bytes_for_rank_codes`] or [`fitq2_card_pull_bytes_for_codes`].
pub fn fitq2_spark_share_bytes_for_codes(
    hidden: usize,
    global_intermediate: usize,
    spark_world: usize,
    gated: bool,
    fc1_marker: u32,
    fc2_marker: u32,
) -> Result<u64> {
    ensure!(
        spark_world > 0
            && global_intermediate > 0
            && global_intermediate % 128 == 0
            && (global_intermediate / 128) % spark_world == 0,
        "FITQ 2.0 intermediate {global_intermediate} does not evenly divide spark_world {spark_world} on H128 blocks; use fitq2_spark_share_bytes_for_rank_codes"
    );
    let local_i = global_intermediate / spark_world;
    fitq2_spark_share_bytes_for_local_width_codes(hidden, local_i, gated, fc1_marker, fc2_marker)
}

/// Exact FITQ 2.0 per-expert Spark share size in bytes for canonical H128 `routed_shard` rank
/// `tp_rank` of `spark_tp` (supports both even and uneven H128 splits).
pub fn fitq2_spark_share_bytes_for_rank_codes(
    hidden: usize,
    global_intermediate: usize,
    spark_tp: usize,
    tp_rank: usize,
    gated: bool,
    fc1_marker: u32,
    fc2_marker: u32,
) -> Result<u64> {
    let shard = crate::formats::fitq2::routed_shard(global_intermediate, spark_tp, tp_rank)
        .with_context(|| {
            format!(
                "invalid FITQ 2.0 Spark routed_shard(I={global_intermediate}, tp={spark_tp}, rank={tp_rank})"
            )
        })?;
    fitq2_spark_share_bytes_for_local_width_codes(hidden, shard.width, gated, fc1_marker, fc2_marker)
}

/// Exact pull staging bytes required on RTX card `(rtx_rank / rtx_world)` (`rtx_world in 1..=2`)
/// to pull ONLY the Spark TP shares overlapping that card's H128 `routed_shard` slice for one
/// expert with `(fc1_marker, fc2_marker)`.
#[allow(clippy::too_many_arguments)]
pub fn fitq2_card_pull_bytes_for_codes(
    hidden: usize,
    global_intermediate: usize,
    rtx_world: usize,
    rtx_rank: usize,
    spark_tp: usize,
    gated: bool,
    fc1_marker: u32,
    fc2_marker: u32,
) -> Result<u64> {
    ensure!(
        matches!(rtx_world, 1 | 2) && rtx_rank < rtx_world,
        "invalid FITQ 2.0 RTX rank {rtx_rank}/{rtx_world}"
    );
    ensure!(
        (1..=cuteafd_core::MAX_SPARK_WORLD).contains(&spark_tp),
        "invalid FITQ 2.0 spark_tp {spark_tp}"
    );
    let card_shard = crate::formats::fitq2::routed_shard(global_intermediate, rtx_world, rtx_rank)
        .with_context(|| {
            format!(
                "invalid FITQ 2.0 RTX routed_shard(I={global_intermediate}, world={rtx_world}, rank={rtx_rank})"
            )
        })?;
    let c_first = card_shard.first;
    let c_end = c_first + card_shard.width;
    let mut total = 0u64;
    let mut covered = c_first;
    for tp_rank in 0..spark_tp {
        let s_shard = crate::formats::fitq2::routed_shard(global_intermediate, spark_tp, tp_rank)
            .with_context(|| {
                format!(
                    "invalid FITQ 2.0 Spark routed_shard(I={global_intermediate}, tp={spark_tp}, rank={tp_rank})"
                )
            })?;
        let s_first = s_shard.first;
        let s_end = s_first + s_shard.width;
        if s_first < c_end && c_first < s_end {
            let ov_first = c_first.max(s_first);
            let ov_end = c_end.min(s_end);
            ensure!(
                ov_first == covered && ov_end > ov_first,
                "FITQ 2.0 Spark TP{spark_tp} overlap gap at rank {tp_rank} for RTX rank {rtx_rank}/{rtx_world}"
            );
            covered = ov_end;
            let share = fitq2_spark_share_bytes_for_local_width_codes(
                hidden,
                s_shard.width,
                gated,
                fc1_marker,
                fc2_marker,
            )?;
            total = total
                .checked_add(share)
                .context("FITQ 2.0 card pull bytes overflow")?;
        }
    }
    ensure!(
        covered == c_end && total > 0,
        "FITQ 2.0 Spark TP{spark_tp} failed to cover RTX rank {rtx_rank}/{rtx_world} slice [{c_first}..{c_end})"
    );
    Ok(total)
}

/// Packed inverse slot for one card and one expert. Direct fragments also
/// traverse the slot. Each Spark rank gets its own replicated vectors, sent
/// only by the card owning that rank's first column.
#[allow(clippy::too_many_arguments)]
pub fn fitq2_card_writeback_bytes_for_codes(
    hidden: usize,
    global_intermediate: usize,
    rtx_world: usize,
    rtx_rank: usize,
    spark_tp: usize,
    gated: bool,
    fc1_marker: u32,
    fc2_marker: u32,
) -> Result<u64> {
    use crate::formats::fitq2::routed_shard;
    ensure!(
        matches!(rtx_world, 1 | 2) && (1..=cuteafd_core::MAX_SPARK_WORLD).contains(&spark_tp),
        "invalid FITQ 2.0 writeback topology RTX {rtx_world}, Spark TP {spark_tp}"
    );
    let card = routed_shard(global_intermediate, rtx_world, rtx_rank)?;
    let mut total = 0u64;
    for rank in 0..spark_tp {
        let spark = routed_shard(global_intermediate, spark_tp, rank)?;
        let start = card.first.max(spark.first);
        let end = (card.first + card.width).min(spark.first + spark.width);
        if start < end {
            let bytes = fitq2_fragment_bytes(
                hidden,
                end - start,
                gated,
                fc1_marker,
                fc2_marker,
                start == spark.first,
            )?;
            total = total.checked_add(bytes).context("FITQ 2.0 writeback overflow")?;
        }
    }
    Ok(total)
}

/// Spark-side `#1518` expert export ring arena + RDMA registration overhead bytes (`#1520` Step 3).
pub fn spark_expert_export_bytes() -> Result<(u64, u64)> {
    let arena = cuteafd_core::expert_cache::EXPERT_EXPORT_RING_ARENA_BYTES;
    let reg = cuteafd_core::remote_arena::registration_overhead_bytes_for_backing(
        arena,
        0,
        cuteafd_core::remote_arena::REMOTE_ARENA_DMABUF_ALIGN as u64,
    )
    .map_err(|e| anyhow::anyhow!("Spark expert-export registration overhead: {e}"))?;
    Ok((arena, reg))
}

/// Device buffers that split prefill waves between card and Sparks (#1645). Units overlap, so each unit slot
/// keeps its card result until the Spark wave lands; ids and masks are consumed in stream order and shared.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefillSplitSizing {
    pub rows: usize,
    pub slots: usize,
    pub topk: usize,
    /// Values of a row of the experts' output.
    pub width: usize,
    /// Byte offset of the second bitset table (the experts the card computes in prefill) in the bitset buffer.
    pub bitset_table_offset: usize,
    pub rtx_ids_bytes: u64,
    pub cold_masks_bytes: u64,
    /// Per-slot hot partial bytes per card (BF16 `[rows, hidden]` on 1× RTX; FP32 `[rows, hidden]`
    /// on 2× RTX so both halves reduce in FP32 with a single BF16 round).
    pub hot_slot_bytes: u64,
    /// Shared BF16 `[rows, hidden]` reduced hot buffer on GPU 0 ONLY when `rtx_world == 2` (`0` on 1× RTX).
    pub hot_reduced_bytes: u64,
}

/// Exact device buffer sizes for `#1520` / `#1657` static/online partial-layer route splitting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fitq2SplitWorkSizing {
    pub bitset_stride_bytes: usize,
    pub bitset_bytes: u64,
    pub split_rtx_ids_bytes: u64,
    pub split_cold_masks_bytes: u64,
    pub split_hot_shared_bytes: u64,
    /// Set iff the card may compute experts of partial layers in prefill.
    pub prefill: Option<PrefillSplitSizing>,
}

impl PrefillSplitSizing {
    /// The card results of all unit slots.
    pub fn hot_bytes(&self) -> Result<u64> {
        self.hot_slot_bytes.checked_mul(self.slots as u64).context("prefill split overflow")
    }
}

impl Fitq2SplitWorkSizing {
    /// Adds the second bitset table and the buffers of `slots` overlapping prefill units of up to `rows` rows (1× RTX).
    pub fn with_prefill(
        self,
        rows: usize,
        slots: usize,
        hidden: usize,
        topk: usize,
        remote_count: usize,
    ) -> Result<Self> {
        self.with_prefill_for_cards(1, rows, slots, hidden, topk, remote_count)
    }

    /// Adds the second bitset table and prefill split buffers for `rtx_world` (`1` or `2`) coordinator cards.
    pub fn with_prefill_for_cards(
        mut self,
        rtx_world: usize,
        rows: usize,
        slots: usize,
        hidden: usize,
        topk: usize,
        remote_count: usize,
    ) -> Result<Self> {
        ensure!(
            matches!(rtx_world, 1 | 2) && rows > 0 && slots > 0 && self.prefill.is_none(),
            "prefill split needs rtx_world in 1..=2, positive rows and unit slots, once"
        );
        let table = remote_count
            .checked_mul(self.bitset_stride_bytes)
            .context("prefill bitset table overflow")?;
        let bytes = |a: usize, b: usize| -> Result<u64> {
            Ok(rows
                .checked_mul(a)
                .and_then(|n| n.checked_mul(b))
                .context("prefill split overflow")? as u64)
        };
        let tables = (table as u64).checked_mul(2).context("prefill bitset table overflow")?;
        self.bitset_bytes = self.bitset_bytes.max(tables);
        let hot_elem_bytes = if rtx_world == 2 { 4 } else { 2 };
        let hot_reduced_bytes = if rtx_world == 2 {
            bytes(hidden, 2)?
                .checked_next_multiple_of(256)
                .context("prefill split overflow")?
        } else {
            0
        };
        let prefill = PrefillSplitSizing {
            rows,
            slots,
            topk,
            width: hidden,
            bitset_table_offset: table,
            rtx_ids_bytes: bytes(topk, 4)?.max(256),
            cold_masks_bytes: bytes(4, 1)?.max(256),
            hot_slot_bytes: bytes(hidden, hot_elem_bytes)?
                .checked_next_multiple_of(256)
                .context("prefill split overflow")?,
            hot_reduced_bytes,
        };
        prefill.hot_bytes()?;
        self.prefill = Some(prefill);
        Ok(self)
    }

    pub fn compute(
        decode_rows: usize,
        hidden: usize,
        topk: usize,
        experts: usize,
        remote_count: usize,
    ) -> Result<Self> {
        ensure!(
            decode_rows > 0 && hidden > 0 && topk > 0 && experts > 0 && remote_count > 0,
            "Fitq2SplitWorkSizing requires nonzero decode_rows, hidden, topk, experts, and remote_count"
        );
        let bitset_stride_bytes = cuteafd_core::expert_cache::resident_bitset_words(experts)
            .checked_mul(8)
            .context("static expert bitset stride overflow")?;
        let bitset_bytes = ((remote_count
            .checked_mul(bitset_stride_bytes)
            .context("static expert bitset table overflow")?) as u64)
            .max(256);
        let split_rtx_ids_bytes = ((decode_rows
            .checked_mul(topk)
            .and_then(|v| v.checked_mul(4))
            .context("static split rtx_ids overflow")?) as u64)
            .max(256);
        let split_cold_masks_bytes = ((decode_rows
            .checked_mul(4)
            .context("static split cold_masks overflow")?) as u64)
            .max(256);
        let split_hot_shared_bytes = ((decode_rows
            .checked_mul(hidden)
            .and_then(|v| v.checked_mul(2))
            .context("static split hot_shared overflow")?) as u64)
            .max(256);
        Ok(Self {
            bitset_stride_bytes,
            bitset_bytes,
            split_rtx_ids_bytes,
            split_cold_masks_bytes,
            split_hot_shared_bytes,
            prefill: None,
        })
    }
}

/// Exact per-card `#1518` pull staging area byte sizes for one RTX GPU (`#1657`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CardPullAreaSizing {
    pub max_expert_pull_bytes: u64,
    pub pull_slot_stride_bytes: u64,
    pub pull_area_logical_bytes: u64,
    pub pull_area_raw_bytes: u64,
}

/// Named topology for sizing `#1518` online expert pull staging across `rtx_world` (`1..=2`)
/// coordinator GPUs and `spark_world` Spark ranks (`ep_groups = spark_world / routed_tp`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OnlinePullTopology {
    pub rtx_world: usize,
    pub spark_world: usize,
    pub routed_tp: usize,
}

/// Exact card, pinned-host, and Spark byte sizes for `#1520` Step 3 / `#1657` online expert swapping.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OnlinePullPlanSizing {
    /// Total Spark ranks in the cluster (`peers.len()`, e.g. `1`, `2`, or `4`).
    pub spark_world: usize,
    /// Tensor-parallel Spark slices per expert (`spark_world / ep_groups`, e.g. `2` for both
    /// `EP1 x TP2` on 2 Sparks and `EP2 x TP2` on 4 Sparks).
    pub routed_tp: usize,
    pub k_stage: usize,
    pub staging_slots: usize,
    /// Card 0's exact pull staging area sizing (also the widest card on uneven H128 TP2 splits).
    pub max_expert_pull_bytes: u64,
    pub pull_slot_stride_bytes: u64,
    pub pull_area_logical_bytes: u64,
    pub pull_area_raw_bytes: u64,
    /// Card 1's exact `#1518` pull staging area sizing on 2× RTX (`None` on 1× RTX).
    pub card1_pull: Option<CardPullAreaSizing>,
    pub lane_meta_stage_bytes: u64,
    pub pull_words_bytes: u64,
    pub spark_export_arena_bytes: u64,
    pub spark_export_reg_bytes: u64,
}

impl OnlinePullPlanSizing {
    /// Number of RTX coordinator cards (`1` or `2`).
    pub const fn rtx_world(&self) -> usize {
        if self.card1_pull.is_some() { 2 } else { 1 }
    }

    /// Exact `#1518` pull staging area sizing for RTX card `card` (`0..self.rtx_world()`).
    pub fn card_pull(&self, card: usize) -> Result<CardPullAreaSizing> {
        match card {
            0 => Ok(CardPullAreaSizing {
                max_expert_pull_bytes: self.max_expert_pull_bytes,
                pull_slot_stride_bytes: self.pull_slot_stride_bytes,
                pull_area_logical_bytes: self.pull_area_logical_bytes,
                pull_area_raw_bytes: self.pull_area_raw_bytes,
            }),
            1 => self.card1_pull.context("card 1 pull sizing absent on 1xRTX OnlinePullPlanSizing"),
            _ => bail!("invalid RTX card index {card} (expected 0..{})", self.rtx_world()),
        }
    }

    /// Adds the prefill bitsets (#1645) to every frame of the step staging ring.
    pub fn with_prefill_bitsets(mut self, experts: usize, remote_count: usize) -> Result<Self> {
        let bytes = cuteafd_core::expert_cache::resident_bitset_words(experts)
            .checked_mul(8 * cuteafd_core::expert_cache::ONLINE_STEP_EVENT_RING)
            .and_then(|n| n.checked_mul(remote_count))
            .and_then(|n| self.lane_meta_stage_bytes.checked_add(n as u64));
        self.lane_meta_stage_bytes = bytes.context("online prefill bitset staging overflow")?;
        Ok(self)
    }

    /// Charge each Spark's export arena followed by its registration.
    pub fn spark_export_components(
        &self,
        family: &str,
        sparks: usize,
        held: usize,
        maximum: u64,
    ) -> Vec<Component> {
        use super::planner::serving::{buffer, spark_location};
        use cuteafd_core::remote_arena::{OWNER_REMOTE_ARENA_EXPERT_EXPORT, OWNER_REMOTE_ARENA_REGISTRATION};

        let mut out = Vec::new();
        for rank in 0..sparks {
            let location = spark_location(rank);
            out.extend(buffer(
                format!("{family}.spark.{rank}.expert_export.{held}"),
                location,
                self.spark_export_arena_bytes,
                Lifetime::TARGET,
                Category::Experts,
                OWNER_REMOTE_ARENA_EXPERT_EXPORT,
                maximum,
            ));
            out.extend(buffer(
                format!("{family}.spark.{rank}.expert_export_reg.{held}"),
                location,
                self.spark_export_reg_bytes,
                Lifetime::TARGET,
                Category::Transport,
                OWNER_REMOTE_ARENA_REGISTRATION,
                maximum,
            ));
        }
        out
    }

    /// Pure-TP convenience constructor (`routed_tp == spark_world`, `ep_groups == 1`).
    pub fn compute(
        view: &CheckpointView,
        hidden: usize,
        global_intermediate: usize,
        experts: usize,
        gated: bool,
        spark_world: usize,
        remote_count: usize,
    ) -> Result<Self> {
        Self::compute_with_tp(
            view,
            hidden,
            global_intermediate,
            experts,
            gated,
            spark_world,
            spark_world,
            remote_count,
        )
    }

    /// General `EP × TP` sizing (`ep_groups = spark_world / routed_tp`) for 1× RTX, where each
    /// expert is sharded across `routed_tp` Spark ranks while status words cover all `spark_world`.
    #[allow(clippy::too_many_arguments)]
    pub fn compute_with_tp(
        view: &CheckpointView,
        hidden: usize,
        global_intermediate: usize,
        experts: usize,
        gated: bool,
        spark_world: usize,
        routed_tp: usize,
        remote_count: usize,
    ) -> Result<Self> {
        Self::compute_with_tp_for_cards(
            view,
            hidden,
            global_intermediate,
            experts,
            gated,
            OnlinePullTopology {
                rtx_world: 1,
                spark_world,
                routed_tp,
            },
            remote_count,
        )
    }

    /// General `rtx_world` (`1..=2`) × `EP × TP` sizing (`ep_groups = spark_world / routed_tp`),
    /// sizing each RTX card's `#1518` pull staging area from ONLY the Spark TP ranks overlapping
    /// that card's H128 `routed_shard` (supports even AND uneven H128 intermediate splits).
    #[allow(clippy::too_many_arguments)]
    pub fn compute_with_tp_for_cards(
        view: &CheckpointView,
        hidden: usize,
        global_intermediate: usize,
        experts: usize,
        gated: bool,
        topology: OnlinePullTopology,
        remote_count: usize,
    ) -> Result<Self> {
        let OnlinePullTopology {
            rtx_world,
            spark_world,
            routed_tp,
        } = topology;
        ensure!(
            matches!(rtx_world, 1 | 2),
            "invalid online pull RTX world {rtx_world} (expected 1 or 2)"
        );
        ensure!(
            spark_world > 0 && routed_tp > 0 && spark_world % routed_tp == 0,
            "invalid online pull Spark topology (spark_world={spark_world}, routed_tp={routed_tp})"
        );
        let ep_groups = spark_world / routed_tp;
        ensure!(
            cuteafd_core::tp_units::fitq_ep_group_size(experts, ep_groups, 0).is_ok(),
            "invalid online pull EP split (experts={experts}, ep_groups={ep_groups})"
        );
        let codes_by_layer = crate::formats::fitq2::fitq2_layer_codes(view)?;
        let max_card_pull = |rtx_rank: usize| -> Result<u64> {
            let mut max_pull = 0u64;
            for codes in codes_by_layer.values() {
                for &fc1 in codes {
                    for &fc2 in codes {
                        let card_pull = fitq2_card_pull_bytes_for_codes(
                            hidden,
                            global_intermediate,
                            rtx_world,
                            rtx_rank,
                            routed_tp,
                            gated,
                            fc1 as u32,
                            fc2 as u32,
                        )?;
                        max_pull = max_pull.max(card_pull);
                    }
                }
            }
            Ok(max_pull)
        };
        let per_layer_meta =
            cuteafd_core::expert_cache::lane_meta_table_bytes(experts).context("online lane_meta_table_bytes overflow")?;
        let lane_meta_frame_bytes = per_layer_meta
            .checked_mul(remote_count as u64)
            .context("online lane_meta_frame_bytes overflow")?
            .max(256);
        Self::from_pulls(topology, max_card_pull, lane_meta_frame_bytes)
    }

    /// Final admission after startup fill. Only partial layers publish maps. A cold expert can
    /// be the largest transfer, and its live width is absent from the resident ragged map.
    pub fn for_staged(
        self,
        layers: &[(usize, crate::formats::fitq2::RoutedLayerStaging)],
        codes: &BTreeMap<usize, Vec<(u32, u32)>>,
        prefill: bool,
    ) -> Result<Self> {
        use cuteafd_core::expert_cache::{lane_meta_table_bytes, resident_bitset_words};
        use cuteafd_loader_io::formats::fitq2::RaggedExpertShard;

        let world = self.rtx_world();
        let tp = self.routed_tp;
        ensure!((1..=cuteafd_core::MAX_SPARK_WORLD).contains(&tp), "invalid Spark TP {tp}");
        let mut maxima = [0u64; 2];
        let mut frame = 0u64;
        let mut prefill_bytes = 0u64;
        let mut seen = BTreeSet::new();
        for (id, layer) in layers.iter().filter(|(_, layer)| layer.resident_experts.is_some()) {
            let pairs = codes.get(id).context("missing online expert codes")?;
            let experts = layer.experts;
            ensure!(seen.insert(*id) && pairs.len() == experts && layer.rank == 0
                && layer.world == world && !layer.spark, "invalid online layer {id}");
            let widths = layer.layer_wide.as_ref().context("missing partial layer facts")?
                .compact_blocks.as_deref();
            ensure!(layer.is_ragged() == widths.is_some(), "layer {id} compact width map mismatch");
            let overflow = "online staging frame overflow";
            frame = frame.checked_add(lane_meta_table_bytes(experts).context(overflow)?).context(overflow)?;
            if let Some(blocks) = widths {
                ensure!(world == 1 && !layer.gated && blocks.len() == experts,
                    "layer {id} compact pulls require ungated TP1 with all expert widths");
                frame = frame.checked_add((experts as u64).checked_mul(12).context(overflow)?).context(overflow)?;
                for (expert, (&n, &(up, down))) in blocks.iter().zip(pairs).enumerate() {
                    ensure!(n > 0 && n <= layer.global_intermediate / 128, "layer {id} invalid expert {expert} width");
                    let mut bytes = 0u64;
                    for rank in 0..tp {
                        let shard = RaggedExpertShard::for_expert(n, expert, tp, rank)?;
                        // An empty share exports no scales or rotation rows either.
                        if shard.count_blocks != 0 {
                            let share = fitq2_spark_share_bytes_for_local_width_codes(
                                layer.hidden, shard.count_neurons(), false, up, down,
                            )?;
                            bytes = bytes.checked_add(share).context("compact pull bytes overflow")?;
                        }
                    }
                    maxima[0] = maxima[0].max(bytes);
                }
            } else {
                for &(up, down) in pairs {
                    for (rank, max) in maxima[..world].iter_mut().enumerate() {
                        *max = (*max).max(fitq2_card_pull_bytes_for_codes(
                            layer.hidden, layer.global_intermediate, world, rank, tp, layer.gated, up, down,
                        )?);
                    }
                }
            }
            // OnlineStepDriver::enable_prefill_share appends one full expert bitset per
            // master layer. The larger device tables live separately in Fitq2SplitWorkSizing.
            if prefill {
                prefill_bytes = prefill_bytes.checked_add(resident_bitset_words(experts) as u64 * 8).context(overflow)?;
            }
        }
        ensure!(seen.len() == codes.len(), "unexpected online expert codes");
        frame = frame.max(256);
        if prefill {
            frame = frame.checked_next_multiple_of(8).and_then(|n| n.checked_add(prefill_bytes))
                .context("online prefill bitset staging overflow")?;
        }
        Self::from_pulls(OnlinePullTopology {
            rtx_world: world, spark_world: self.spark_world, routed_tp: tp,
        }, |card| Ok(maxima[card]), frame)
    }

    fn from_pulls(
        OnlinePullTopology { rtx_world, spark_world, routed_tp }: OnlinePullTopology,
        max_card_pull: impl Fn(usize) -> Result<u64>,
        lane_meta_frame_bytes: u64,
    ) -> Result<Self> {
        use cuteafd_core::expert_cache::{
            online_pull_area_logical_bytes, online_pull_area_raw_bytes,
            online_pull_words_bytes, DEFAULT_ONLINE_K_STAGE, DEFAULT_PULL_STAGING_SLOTS,
            ONLINE_STEP_EVENT_RING,
        };
        let staging_slots = DEFAULT_PULL_STAGING_SLOTS;
        let dmabuf_align = cuteafd_core::remote_arena::REMOTE_ARENA_DMABUF_ALIGN as u64;
        let size_card = |rtx_rank: usize| -> Result<CardPullAreaSizing> {
            let max_pull = max_card_pull(rtx_rank)?;
            ensure!(
                max_pull > 0,
                "EXPERT_SWAP_BOUNDARY=on requires nonzero FITQ 2.0 routed expert pull bytes on card {rtx_rank}"
            );
            let (pull_slot_stride_bytes, pull_area_logical_bytes) =
                online_pull_area_logical_bytes(max_pull, staging_slots)?;
            let pull_area_raw_bytes =
                online_pull_area_raw_bytes(pull_area_logical_bytes, dmabuf_align)?;
            Ok(CardPullAreaSizing {
                max_expert_pull_bytes: max_pull,
                pull_slot_stride_bytes,
                pull_area_logical_bytes,
                pull_area_raw_bytes,
            })
        };
        let card0 = size_card(0)?;
        let card1_pull = if rtx_world == 2 {
            Some(size_card(1)?)
        } else {
            None
        };
        let lane_meta_stage_bytes = lane_meta_frame_bytes
            .checked_mul(ONLINE_STEP_EVENT_RING as u64)
            .context("online lane_meta_stage_bytes overflow")?;
        let pull_words_bytes = online_pull_words_bytes(spark_world)?;
        let (spark_export_arena_bytes, spark_export_reg_bytes) = spark_expert_export_bytes()?;
        Ok(Self {
            spark_world,
            routed_tp,
            k_stage: DEFAULT_ONLINE_K_STAGE,
            staging_slots,
            max_expert_pull_bytes: card0.max_expert_pull_bytes,
            pull_slot_stride_bytes: card0.pull_slot_stride_bytes,
            pull_area_logical_bytes: card0.pull_area_logical_bytes,
            pull_area_raw_bytes: card0.pull_area_raw_bytes,
            card1_pull,
            lane_meta_stage_bytes,
            pull_words_bytes,
            spark_export_arena_bytes,
            spark_export_reg_bytes,
        })
    }
}

/// Opt-in `EXPERT_SWAP_BOUNDARY=static|on` configuration passed into family `admit_with_boundary`.
#[derive(Debug, Clone, Default)]
pub struct ExpertSwapOptions {
    pub boundary: cuteafd_core::expert_cache::ExpertSwapBoundary,
    /// Optional diagnostic byte cap on the partial expert cache arena.
    pub budget_bytes: Option<u64>,
    /// Optional diagnostic per-layer expert preference permutation.
    pub ranking: Option<BTreeMap<usize, Vec<usize>>>,
    /// Where a server saves its decode use; its file ranks the experts unless `ranking` does.
    pub saved_use: Option<super::saved_use::SavedUseDir>,
    /// Who computes an expert in prefill that the card and the Sparks hold.
    pub prefill_on_card: cuteafd_core::expert_cache::ExpertPrefillOnCard,
}

impl ExpertSwapOptions {
    pub fn splits_prefill(&self) -> bool {
        self.prefill_on_card == cuteafd_core::expert_cache::ExpertPrefillOnCard::All
    }

    /// Initial RTX0 fill budget before exact arena and workspace admission.
    pub fn partial_cache_budget(
        &self,
        solved: &super::planner::ResolvedPlan,
        resident_weight_limit: Option<super::ResidentWeights>,
    ) -> u64 {
        self.partial_cache_budget_for_cards(solved, 1, resident_weight_limit)
    }

    /// Initial per-card fill budget bounded by the tightest coordinator card (`rtx0..rtx{gpus}`)
    /// so paired TP2 halves fit identically across all cards under one synchronized map.
    pub fn partial_cache_budget_for_cards(
        &self,
        solved: &super::planner::ResolvedPlan,
        gpus: usize,
        resident_weight_limit: Option<super::ResidentWeights>,
    ) -> u64 {
        if gpus == 0 {
            return 0;
        }
        let slack = (0..gpus)
            .map(|gpu| {
                let budget_id = format!("rtx{gpu}");
                let mut card_slack = solved
                    .phases
                    .iter()
                    .filter(|pb| pb.budget == budget_id)
                    .map(|pb| pb.available.saturating_sub(pb.owned.saturating_add(pb.opaque)))
                    .min()
                    .unwrap_or(0);
                if let Some(limit) = resident_weight_limit {
                    let current_rw: u64 = solved
                        .facts
                        .resident_weights
                        .iter()
                        .filter(|rw| rw.location == Location::coordinator(gpu as u8))
                        .map(|rw| rw.weights.0)
                        .sum();
                    card_slack = card_slack.min(limit.0.saturating_sub(current_rw));
                }
                card_slack
            })
            .min()
            .unwrap_or(0);
        // Account for ~0.5% SM120 arena page-table + 2 MiB granule overhead on the unified arena.
        let mut cache_budget = slack.saturating_mul(995) / 1000;
        if let Some(cap_bytes) = self.budget_bytes {
            cache_budget = cache_budget.min(cap_bytes);
        }
        cache_budget
    }
}

/// Load a diagnostic `--expert-static-ranking-json` map (`{"<layer_id>": [<expert_id>, ...]}`),
/// rejecting duplicate numeric layer IDs as each JSON object entry is read (both identical
/// repeated keys such as `"1"` twice and numeric aliases such as `"1"` and `"01"`).
pub fn load_expert_static_ranking(path: &std::path::Path) -> Result<BTreeMap<usize, Vec<usize>>> {
    struct ExpertStaticRanking(BTreeMap<usize, Vec<usize>>);

    struct ExpertStaticRankingVisitor;

    impl<'de> serde::de::Visitor<'de> for ExpertStaticRankingVisitor {
        type Value = ExpertStaticRanking;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("a JSON object mapping numeric layer IDs to expert ID lists")
        }

        fn visit_map<A>(self, mut map: A) -> std::result::Result<Self::Value, A::Error>
        where
            A: serde::de::MapAccess<'de>,
        {
            let mut out = BTreeMap::new();
            while let Some(k) = map.next_key::<String>()? {
                let layer_id: usize = k.parse().map_err(|err| {
                    serde::de::Error::custom(format!("invalid layer key {k:?}: {err}"))
                })?;
                if out.contains_key(&layer_id) {
                    return Err(serde::de::Error::custom(format!(
                        "duplicate numeric layer id {layer_id} (key {k:?})"
                    )));
                }
                let v = map.next_value::<Vec<usize>>()?;
                out.insert(layer_id, v);
            }
            Ok(ExpertStaticRanking(out))
        }
    }

    impl<'de> serde::Deserialize<'de> for ExpertStaticRanking {
        fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
        where
            D: serde::Deserializer<'de>,
        {
            deserializer.deserialize_map(ExpertStaticRankingVisitor)
        }
    }

    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("reading --expert-static-ranking-json {}", path.display()))?;
    let parsed: ExpertStaticRanking = serde_json::from_str(&raw).map_err(|err| {
        anyhow::anyhow!(
            "parsing --expert-static-ranking-json {}: {err}",
            path.display()
        )
    })?;
    Ok(parsed.0)
}

/// Why an enabled `EXPERT_SWAP_BOUNDARY=static|on` fell back to whole-layer `off` placement.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PartialCacheFallback {
    /// All routed layers already live on cards (`ref_off_onboard_layers >= routed.len()`).
    AllLayersOnCards,
    /// GPU 0 had insufficient VRAM above the locked KV pool for split/pull buffers or partial experts.
    CardVramShortfall { detail: String },
    /// One or more Sparks lacked capacity for the remote expert layers plus online export buffers.
    SparkCapacityShortfall { detail: String },
    /// Another non-GPU / non-Spark budget (e.g. pinned host memory) lacked headroom.
    HostOrOtherShortfall { detail: String },
}

/// Returns `true` iff any cause in `err` is a memory-capacity planner [`Refusal`].
pub fn is_capacity_shortfall(err: &anyhow::Error) -> bool {
    err.chain().any(|cause| {
        cause
            .downcast_ref::<Refusal>()
            .is_some_and(super::fitq2_admission::lacks_memory)
    })
}

/// Returns `true` iff `refusal` (recursing into `Refusal::FullContextShortfall { limiting, .. }`)
/// attributes the memory limit to a Spark budget.
pub fn refusal_is_spark_capacity(refusal: &Refusal) -> bool {
    match refusal {
        Refusal::Capacity { budget, .. } => budget.starts_with("spark"),
        Refusal::FullContextShortfall { limiting, .. } => refusal_is_spark_capacity(limiting),
        _ => false,
    }
}

/// Returns `true` iff any cause in `err` attributes a capacity shortfall to a Spark budget.
pub fn is_spark_capacity_shortfall(err: &anyhow::Error) -> bool {
    err.chain()
        .any(|cause| cause.downcast_ref::<Refusal>().is_some_and(refusal_is_spark_capacity))
}

/// Classify a planner [`Refusal`] into a structured [`PartialCacheFallback`], recursing into
/// `Refusal::FullContextShortfall { limiting, .. }` so Spark shortfalls never falsely blame card VRAM.
pub fn classify_partial_cache_refusal(refusal: &Refusal, detail: String) -> PartialCacheFallback {
    match refusal {
        Refusal::Capacity { budget, .. } if budget.starts_with("spark") => {
            PartialCacheFallback::SparkCapacityShortfall { detail }
        }
        Refusal::Capacity { budget, .. } if budget.starts_with("rtx") => {
            PartialCacheFallback::CardVramShortfall { detail }
        }
        Refusal::FullContextShortfall { limiting, .. } => {
            classify_partial_cache_refusal(limiting, detail)
        }
        Refusal::PoolExceedsMemoryBound { .. } | Refusal::ResidentWeightLimit { .. } => {
            PartialCacheFallback::CardVramShortfall { detail }
        }
        _ => PartialCacheFallback::HostOrOtherShortfall { detail },
    }
}

/// Classify an `anyhow::Error` from a partial-cache dry run into a structured [`PartialCacheFallback`].
pub fn classify_partial_cache_shortfall(err: &anyhow::Error) -> PartialCacheFallback {
    let detail = format!("{err:#}");
    for cause in err.chain() {
        if let Some(refusal) = cause.downcast_ref::<Refusal>() {
            return classify_partial_cache_refusal(refusal, detail);
        }
    }
    PartialCacheFallback::CardVramShortfall { detail }
}

/// Why no cache size was admitted, for a start that fits as `off` and therefore runs as `off`: the refusal of the last size
/// tried, else what kept the online owners out of the dry pass, else that no expert fits.
pub fn unfilled_cache_fallback(
    last_error: Option<&anyhow::Error>,
    online_left_out: Option<PartialCacheFallback>,
) -> PartialCacheFallback {
    last_error.map(classify_partial_cache_shortfall).or(online_left_out).unwrap_or_else(|| {
        PartialCacheFallback::CardVramShortfall { detail: "no partial experts fit in leftover card VRAM".into() }
    })
}

/// Describe admitted partial residency or the enabled mode's whole-layer fallback.
pub fn partial_cache_note(
    cache: Option<&Fitq2PartialCacheAdmission>,
    mode: cuteafd_core::expert_cache::ExpertSwapBoundary,
    fallback: Option<&PartialCacheFallback>,
    pool_tokens: u64,
    held: usize,
) -> Option<String> {
    if let Some(cache) = cache {
        let pull_note = cache.online.as_ref().map_or_else(String::new, |o| {
            format!(
                ", pull_area_bytes={}, k_stage={}",
                o.sizing.pull_area_raw_bytes, o.sizing.k_stage
            )
        });
        let prefill_note = if cache.split.prefill.is_some() { ", prefill_on_card=all" } else { "" };
        Some(format!(
            "EXPERT_SWAP_BOUNDARY={}: pinned_layers={}, partial_layers={}, cached_experts={}, arena_bytes={}{pull_note}{prefill_note}",
            cache.plan.boundary,
            held,
            cache.partial_layer_ids.len(),
            cache.plan.cached_expert_count,
            cache.arena_layout.bytes(),
        ))
    } else {
        mode.is_enabled().then(|| format_partial_cache_fallback_note(mode, fallback, pool_tokens, held))
    }
}

/// Render a human-readable `cuteafd plan --layout` note explaining why `EXPERT_SWAP_BOUNDARY`
/// fell back to whole-layer placement.
pub fn format_partial_cache_fallback_note(
    mode: cuteafd_core::expert_cache::ExpertSwapBoundary,
    fallback: Option<&PartialCacheFallback>,
    pool_tokens: u64,
    held: usize,
) -> String {
    match fallback {
        Some(PartialCacheFallback::SparkCapacityShortfall { detail }) => {
            if mode.is_online() {
                format!(
                    "EXPERT_SWAP_BOUNDARY={mode}: Spark capacity could not fit online expert export allocations ({detail}); kept whole-layer placement (use EXPERT_SWAP_BOUNDARY=static or add Spark headroom)"
                )
            } else {
                format!(
                    "EXPERT_SWAP_BOUNDARY={mode}: Spark capacity could not fit remote layers and Spark RemoteArenas ({detail}); kept whole-layer placement (add Spark headroom or increase RTX_EXPERT_LAYERS)"
                )
            }
        }
        Some(PartialCacheFallback::CardVramShortfall { detail }) => format!(
            "EXPERT_SWAP_BOUNDARY={mode}: insufficient card VRAM above the {pool_tokens} token KV pool ({detail}; off onboard_layers={held}); kept whole-layer placement (set POOL_TOKENS below {pool_tokens} to budget card VRAM for partial experts)"
        ),
        Some(PartialCacheFallback::HostOrOtherShortfall { detail }) => format!(
            "EXPERT_SWAP_BOUNDARY={mode}: host/staging capacity could not fit partial cache staging ({detail}); kept whole-layer placement"
        ),
        Some(PartialCacheFallback::AllLayersOnCards) => format!(
            "EXPERT_SWAP_BOUNDARY={mode}: all {held} routed layers already live on cards; kept whole-layer placement"
        ),
        None => format!(
            "EXPERT_SWAP_BOUNDARY={mode}: fell back to whole-layer placement (off onboard_layers={held})"
        ),
    }
}

/// Extract per-expert `(fc1_code_marker, fc2_code_marker)` pairs strictly for genuinely swappable
/// partial-residency layers (`swappable_layer_ids`, sorted ascending; complete layers excluded).
pub fn extract_online_expert_codes(
    specs: &[StartupLayerSpec],
    swappable_layer_ids: &[usize],
) -> BTreeMap<usize, Vec<(u32, u32)>> {
    let mut expert_codes = BTreeMap::new();
    for spec in specs {
        if swappable_layer_ids.binary_search(&spec.layer_id).is_err() {
            continue;
        }
        let codes: Vec<(u32, u32)> = spec
            .experts
            .iter()
            .map(|exp| {
                let fc1 = exp
                    .projections
                    .iter()
                    .find(|p| p.projection == PlanarProjectionKind::Up)
                    .map(|p| p.code_marker)
                    .unwrap_or(0);
                let fc2 = exp
                    .projections
                    .iter()
                    .find(|p| p.projection == PlanarProjectionKind::Down)
                    .map(|p| p.code_marker)
                    .unwrap_or(0);
                (fc1, fc2)
            })
            .collect();
        expert_codes.insert(spec.layer_id, codes);
    }
    expert_codes
}

/// Admitted `#1520` Step 3 online step-boundary swapping geometry and per-layer planar code map.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fitq2OnlineCacheAdmission {
    pub sizing: OnlinePullPlanSizing,
    /// Per genuinely partial-residency layer: `(fc1_code_marker, fc2_code_marker)` for `0..E`.
    pub expert_codes: BTreeMap<usize, Vec<(u32, u32)>>,
    /// What filled the partial layers first, and where the server saves its own use.
    pub start: super::saved_use::StartOrder,
}

/// Card 1's TP2 staged layers and unified arena layout on 2× RTX (`#1657`).
#[derive(Debug, Clone)]
pub struct Fitq2PartialCacheCard {
    pub rtx_layers: Vec<(usize, crate::formats::fitq2::RoutedLayerStaging)>,
    pub arena_layout: crate::serving_capacity::WeightArenaLayout,
}

/// Admitted `#1520` / `#1657` unified partial/online expert cache on 1..=2 coordinator GPUs + N×Sparks.
#[derive(Debug, Clone)]
pub struct Fitq2PartialCacheAdmission {
    pub plan: StartupFillPlan,
    /// Card 0's RTX-resident layers in ascending `layer_id` order (whole-pinned `0..P` + partial-cached remote layers).
    pub rtx_layers: Vec<(usize, crate::formats::fitq2::RoutedLayerStaging)>,
    /// Ascending physical layer IDs with static/partial residency on coordinator GPU(s) (subset of Spark-backed remote layers).
    pub partial_layer_ids: Vec<usize>,
    /// Unified Card 0 weight arena layout covering all `rtx_layers`.
    pub arena_layout: crate::serving_capacity::WeightArenaLayout,
    /// Card 1's exact TP2 staged layers and unified weight arena layout on 2× RTX (`None` on 1× RTX).
    pub card1: Option<Fitq2PartialCacheCard>,
    /// Spark backing completeness mode (`SparkPoolMode::Complete` in PR 2; `#1564` seam).
    pub spark_pool_mode: cuteafd_core::expert_cache::SparkPoolMode,
    /// Exact RTX expert workspace row capacity (`decode_rows` when `P == 0`, `most_rows` when `P > 0` or when
    /// `split.prefill` is set), or as [`CacheWorkspace`] has it in the families that ask it.
    pub workspace_rows: usize,
    /// Exact card expert workspace `[scratch, output]` and per-request scratch list for `workspace_rows`.
    pub card_workspace: [u64; 2],
    pub card_scratch: Vec<u64>,
    /// Exact split/bitset device buffers per coordinator GPU.
    pub split: Fitq2SplitWorkSizing,
    /// Step 3 online swapping owners & code metadata (`None` in `static` mode or all-complete starts).
    pub online: Option<Fitq2OnlineCacheAdmission>,
    /// Where a server whose map stays as it is saves its decode use; `None` without a folder for it.
    pub saved_use: Option<std::sync::Arc<super::saved_use::SavedUse>>,
    /// Reference whole-layer onboarding stats from `EXPERT_SWAP_BOUNDARY=off` discovery (for audit).
    pub reference_off_onboard_layers: usize,
    pub reference_off_arena_bytes: u64,
}

impl Fitq2PartialCacheAdmission {
    /// Number of RTX coordinator cards (`1` or `2`).
    pub fn rtx_world(&self) -> usize {
        if self.card1.is_some() { 2 } else { 1 }
    }

    /// Staged RTX-resident layers for card `card` (`0..self.rtx_world()`).
    pub fn card_rtx_layers(
        &self,
        card: usize,
    ) -> Result<&[(usize, crate::formats::fitq2::RoutedLayerStaging)]> {
        match card {
            0 => Ok(&self.rtx_layers),
            1 => Ok(&self
                .card1
                .as_ref()
                .context("card 1 rtx_layers absent on 1xRTX Fitq2PartialCacheAdmission")?
                .rtx_layers),
            _ => bail!("invalid RTX card {card} (world={})", self.rtx_world()),
        }
    }

    /// Unified weight arena layout for card `card` (`0..self.rtx_world()`).
    pub fn card_arena_layout(
        &self,
        card: usize,
    ) -> Result<&crate::serving_capacity::WeightArenaLayout> {
        match card {
            0 => Ok(&self.arena_layout),
            1 => Ok(&self
                .card1
                .as_ref()
                .context("card 1 arena_layout absent on 1xRTX Fitq2PartialCacheAdmission")?
                .arena_layout),
            _ => bail!("invalid RTX card {card} (world={})", self.rtx_world()),
        }
    }

    /// Sum of unified expert cache weight arena bytes across all RTX cards (`0..self.rtx_world()`).
    pub fn total_arena_bytes(&self) -> u64 {
        let c0 = self.arena_layout.bytes() as u64;
        let c1 = self
            .card1
            .as_ref()
            .map_or(0, |c| c.arena_layout.bytes() as u64);
        c0.saturating_add(c1)
    }
}

/// Emit exact named GPU `gpu` + pinned-host [`Component`]s for unified `#1520` / `#1657`
/// partial/online expert caching (`other_bytes == 0`), defaulting landing buffers to GPU 0.
///
/// See [`fitq2_partial_cache_components_with_landing`] for families whose Spark decode link lands
/// on a non-zero GPU (e.g. DeepSeek-V4.1-Flash 2× RTX landing on GPU 1).
pub fn fitq2_partial_cache_components(
    family: &str,
    gpu: u8,
    split: &Fitq2SplitWorkSizing,
    online: Option<&OnlinePullPlanSizing>,
    maximum: u64,
) -> Result<Vec<Component>, Refusal> {
    fitq2_partial_cache_components_with_landing(family, gpu, 0, split, online, maximum)
}

/// Emit exact named GPU `gpu` + pinned-host [`Component`]s for unified `#1520` / `#1657`
/// partial/online expert caching (`other_bytes == 0`) with configurable Spark `landing_gpu`:
/// - Every GPU `gpu`: `bitsets` (`OWNER_LANE_META`), `split_rtx_ids`, `split_cold_masks`, and when
///   prefill splits, `prefill_rtx_ids`, `prefill_cold_masks`, `prefill_hot` (`OWNER_SPLIT_WORK`),
///   plus when `online.is_some()`: `pull_area` (`OWNER_PULL_AREA`) sized for card `gpu`.
/// - `landing_gpu` ONLY: `split_hot_shared` (`OWNER_SPLIT_WORK`) and `prefill_hot_reduced`
///   (when `> 0`, 2× RTX split prefill).
/// - GPU 0 ONLY (so pinned-host owners are never double-counted across multi-GPU loops):
///   `lane_meta_stage` (`OWNER_LANE_META_STAGE`) and `pull_words` (`OWNER_PULL_WORDS`) when
///   `online.is_some()`.
pub fn fitq2_partial_cache_components_with_landing(
    family: &str,
    gpu: u8,
    landing_gpu: u8,
    split: &Fitq2SplitWorkSizing,
    online: Option<&OnlinePullPlanSizing>,
    maximum: u64,
) -> Result<Vec<Component>, Refusal> {
    use cuteafd_core::expert_cache::{OWNER_PULL_AREA, OWNER_PULL_WORDS};
    let location = Location::coordinator(gpu);
    let mut out = Vec::new();
    let mut push = |suffix: &str, loc: Location, bytes: u64, category: Category, group: &str| {
        if bytes > 0 {
            out.push(Component::allocation(
                Allocation::buffer(
                    format!("{family}.expert_cache.{gpu}.{suffix}"),
                    loc,
                    bytes,
                    Lifetime::TARGET,
                    category,
                    group,
                ),
                ByteCurve::fixed(bytes, maximum),
                false,
                maximum,
            ));
        }
    };
    push("bitsets", location, split.bitset_bytes, Category::Workspace, OWNER_LANE_META);
    push(
        "split_rtx_ids",
        location,
        split.split_rtx_ids_bytes,
        Category::Workspace,
        OWNER_SPLIT_WORK,
    );
    push(
        "split_cold_masks",
        location,
        split.split_cold_masks_bytes,
        Category::Workspace,
        OWNER_SPLIT_WORK,
    );
    if gpu == landing_gpu {
        push(
            "split_hot_shared",
            location,
            split.split_hot_shared_bytes,
            Category::Workspace,
            OWNER_SPLIT_WORK,
        );
    }
    if let Some(prefill) = &split.prefill {
        for (suffix, bytes) in [
            ("prefill_rtx_ids", prefill.rtx_ids_bytes),
            ("prefill_cold_masks", prefill.cold_masks_bytes),
            ("prefill_hot", prefill.hot_bytes().map_err(|_| Refusal::Overflow("prefill card results"))?),
        ] {
            push(suffix, location, bytes, Category::Workspace, OWNER_SPLIT_WORK);
        }
        if gpu == landing_gpu && prefill.hot_reduced_bytes > 0 {
            push(
                "prefill_hot_reduced",
                location,
                prefill.hot_reduced_bytes,
                Category::Workspace,
                OWNER_SPLIT_WORK,
            );
        }
    }
    if let Some(online) = online {
        let card_pull = online
            .card_pull(usize::from(gpu))
            .map_err(|e| Refusal::InvalidFact(format!("{family} online pull sizing gpu {gpu}: {e}")))?;
        push(
            "pull_area",
            location,
            card_pull.pull_area_raw_bytes,
            Category::Experts,
            OWNER_PULL_AREA,
        );
        if gpu == 0 {
            push(
                "lane_meta_stage",
                Location::PINNED,
                online.lane_meta_stage_bytes,
                Category::Staging,
                OWNER_LANE_META_STAGE,
            );
            push(
                "pull_words",
                Location::PINNED,
                online.pull_words_bytes,
                Category::Transport,
                OWNER_PULL_WORDS,
            );
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::fitq2_writer_fixture::materialize_fitq2_writer_3code;
    use crate::placement::planner::ComponentKind;
    use crate::plan::checkpoint::{CheckpointView, CoreView};
    use cuteafd_core::expert_cache::{
        plan_deterministic_startup_fill, ExpertSwapBoundary, StartupFillBudget,
        PRIORITY_TIER_HIGH, PRIORITY_TIER_STANDARD, V1_MAX_LOCAL_SLOTS_PER_LAYER,
    };

    #[test]
    fn prefill_split_sizes_are_exact_and_oversized_ones_are_refused() -> Result<()> {
        let split = Fitq2SplitWorkSizing::compute(64, 1024, 8, 64, 1)?;
        assert_eq!(split.bitset_stride_bytes, 8);
        let sized = split.with_prefill(100, 3, 1000, 8, 40)?;
        let prefill = sized.prefill.unwrap();
        assert_eq!((sized.bitset_bytes, prefill.bitset_table_offset), (640, 320));
        assert_eq!((prefill.rtx_ids_bytes, prefill.cold_masks_bytes, prefill.hot_slot_bytes), (3_200, 400, 200_192));
        assert_eq!(prefill.hot_bytes()?, 600_576);
        assert!(split.with_prefill(1, 1, 1 << 62, 8, 40).is_ok());
        for (label, rows, hidden, remote_count) in [
            ("one table", 100, 1000, usize::MAX / 8 + 1),
            ("both tables", 100, 1000, usize::MAX / 8),
            ("one card result", usize::MAX / 1000, 1000, 40),
            ("one card result rounded to 256 bytes", 1, usize::MAX / 2, 40),
            ("all card results, where one fits", 1, 1 << 62, 40),
        ] {
            assert!(split.with_prefill(rows, 3, hidden, 8, remote_count).is_err(), "{label}");
        }
        Ok(())
    }

    #[test]
    fn fitq2_header_specs_drive_deterministic_startup_fill_and_reconciled_components() -> Result<()> {
        let dir = tempfile::tempdir()?;
        materialize_fitq2_writer_3code(dir.path())?;
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;

        // Layer 0 (3-code: fq1p25 + fq1p75 + fq2), Layer 1 (2-code), Layer 2 (flat fq1p25).
        // Mark layer 1 as high priority (simulating looped/encoder priority) and layer 0/2 standard.
        let layers = vec![
            (0usize, "model.layers.0.mlp".to_owned(), PRIORITY_TIER_STANDARD, false),
            (1usize, "model.layers.1.mlp".to_owned(), PRIORITY_TIER_HIGH, false),
            (2usize, "model.layers.2.mlp".to_owned(), PRIORITY_TIER_STANDARD, false),
        ];
        let specs = fitq2_startup_layer_specs(&view, &layers, 1, 0)?;
        assert_eq!(specs.len(), 3);
        // Verify expert 3 of layer 0 has distinct FC1 (`fq2`) and FC2 (`fq1p75`) code markers!
        let l0_e3 = &specs[0].experts[3];
        assert_ne!(l0_e3.projections[0].code_marker, l0_e3.projections[2].code_marker);

        let budget = StartupFillBudget {
            boundary: ExpertSwapBoundary::Static,
            cache_bytes: 8 << 20,
            per_layer_local_cap: V1_MAX_LOCAL_SLOTS_PER_LAYER,
            arena_alignment_bytes: 4096,
            exec_workspace_bytes: 1 << 20,
            decode_lanes: 1,
            split_work_bytes: 64 << 10,
        };
        let plan = plan_deterministic_startup_fill(&specs, &budget)?;
        assert_eq!(plan.fill_order, vec![1, 0, 2]);
        assert!(plan.ledger.charges_exec_workspace);
        assert_eq!(plan.ledger.other_bytes, 0);

        let comps = static_cache_components("test", 0, &plan.ledger, 100)?;
        let mut gpu_sum = 0u64;
        let mut pinned_sum = 0u64;
        for c in &comps {
            let ComponentKind::Allocation { template, .. } = &c.kind else {
                panic!("expected allocation");
            };
            if template.location == Location::coordinator(0) {
                gpu_sum += template.bytes;
            } else if template.location == Location::PINNED {
                pinned_sum += template.bytes;
            } else {
                panic!("unexpected location {:?}", template.location);
            }
        }
        assert_eq!(gpu_sum, plan.ledger.total_card_bytes);
        assert_eq!(pinned_sum, plan.ledger.host_lane_meta_stage_bytes);
        Ok(())
    }

    #[test]
    fn staged_fitq2_arena_bytes_fit_ledger_on_tight_near_full_budget() -> Result<()> {
        use crate::formats::fitq2::{plan_fitq2_static_startup_fill, ExpertTileOrder};

        let dir = tempfile::tempdir()?;
        materialize_fitq2_writer_3code(dir.path())?;
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let layers = vec![
            (0usize, "model.layers.0.mlp".to_owned(), PRIORITY_TIER_STANDARD, false),
            (1usize, "model.layers.1.mlp".to_owned(), PRIORITY_TIER_STANDARD, false),
            (2usize, "model.layers.2.mlp".to_owned(), PRIORITY_TIER_STANDARD, false),
        ];
        let specs = fitq2_startup_layer_specs(&view, &layers, 1, 0)?;

        // First compute exact card charge for all 3 layers (layer 0 has 3 populated Q tiers,
        // layer 1 has 2, layer 2 has 1), then re-plan at ZERO slack (`arena_alignment_bytes: 256`).
        let base_budget = StartupFillBudget {
            boundary: ExpertSwapBoundary::Static,
            cache_bytes: 64 << 20,
            per_layer_local_cap: V1_MAX_LOCAL_SLOTS_PER_LAYER,
            arena_alignment_bytes: 256,
            exec_workspace_bytes: 0,
            decode_lanes: 1,
            split_work_bytes: 0,
        };
        let full_plan = plan_deterministic_startup_fill(&specs, &base_budget)?;
        let tight_plan = plan_deterministic_startup_fill(
            &specs,
            &StartupFillBudget {
                cache_bytes: full_plan.ledger.total_card_bytes,
                ..base_budget
            },
        )?;
        assert_eq!(tight_plan.cached_expert_count, full_plan.cached_expert_count);
        assert_eq!(tight_plan.ledger.cache_arena_alignment_bytes, 0);

        let prefixes: BTreeMap<usize, String> = layers
            .iter()
            .map(|(id, prefix, _, _)| (*id, prefix.clone()))
            .collect();
        let staged = plan_fitq2_static_startup_fill(
            &view,
            &tight_plan,
            &prefixes,
            1,
            0,
            false,
            ExpertTileOrder::InputMajor,
        )?;
        assert_eq!(staged.len(), 3);
        let staged_bytes: u64 = staged.iter().map(|(_, p)| p.arena_bytes).sum();
        let charged_bytes =
            tight_plan.ledger.cache_arena_bytes + tight_plan.ledger.rotations_bytes;
        assert!(
            staged_bytes <= charged_bytes,
            "staged_bytes ({staged_bytes}) > charged_bytes ({charged_bytes})"
        );

        // Also test a partial single-expert slice on layer 0 (leaves empty tiers inside a 3-tier
        // layer, exercising every empty-tier guard + 256B rounding simultaneously) at zero slack!
        let partial_budget = StartupFillBudget {
            cache_bytes: specs[0].per_layer_fixed_bytes
                + specs[0].rotation_bytes
                + specs[0].experts[0].projections.iter().map(|p| p.slot_bytes).sum::<u64>()
                + cuteafd_core::expert_cache::lane_meta_table_bytes(specs[0].experts.len()).unwrap(),
            ..base_budget
        };
        let partial_plan = plan_deterministic_startup_fill(&specs[..1], &partial_budget)?;
        assert_eq!(partial_plan.cached_expert_count, 1);
        let partial_staged = plan_fitq2_static_startup_fill(
            &view,
            &partial_plan,
            &prefixes,
            1,
            0,
            false,
            ExpertTileOrder::InputMajor,
        )?;
        assert_eq!(partial_staged.len(), 1);
        let partial_bytes = partial_staged[0].1.arena_bytes;
        let partial_charged =
            partial_plan.ledger.cache_arena_bytes + partial_plan.ledger.rotations_bytes;
        assert!(
            partial_bytes <= partial_charged,
            "partial staged ({partial_bytes}) > charged ({partial_charged})"
        );
        Ok(())
    }

    #[test]
    fn classify_partial_cache_shortfall_recurses_into_full_context_shortfall() {
        use super::super::planner::{ContextRequirement, Phase};

        let full_ctx = |budget: &str| {
            let limiting = Refusal::Capacity {
                budget: budget.into(),
                phase: Phase::Ready,
                required: 120 << 30,
                available: 115 << 30,
                owners: Vec::new(),
            };
            anyhow::Error::new(Refusal::FullContextShortfall {
                context: 131_072,
                requirement: ContextRequirement::Pinned,
                tokens: 0,
                limiting: Box::new(limiting),
            })
        };

        let spark_err = full_ctx("spark0");
        assert!(is_spark_capacity_shortfall(&spark_err));
        assert!(matches!(
            classify_partial_cache_shortfall(&spark_err),
            PartialCacheFallback::SparkCapacityShortfall { ref detail } if detail.contains("spark0")
        ));

        let rtx_err = full_ctx("rtx0");
        assert!(!is_spark_capacity_shortfall(&rtx_err));
        assert!(matches!(
            classify_partial_cache_shortfall(&rtx_err),
            PartialCacheFallback::CardVramShortfall { ref detail } if detail.contains("rtx0")
        ));

        let host_err = full_ctx("host");
        assert!(!is_spark_capacity_shortfall(&host_err));
        assert!(matches!(
            classify_partial_cache_shortfall(&host_err),
            PartialCacheFallback::HostOrOtherShortfall { ref detail } if detail.contains("host")
        ));
    }

    #[test]
    fn load_expert_static_ranking_rejects_duplicate_parsed_numeric_keys() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let valid = dir.path().join("valid.json");
        std::fs::write(&valid, r#"{"4": [3, 2, 1, 0], "64": [0, 1]}"#)?;
        let parsed = load_expert_static_ranking(&valid)?;
        assert_eq!(parsed.get(&4), Some(&vec![3, 2, 1, 0]));
        assert_eq!(parsed.get(&64), Some(&vec![0, 1]));

        // Identical repeated JSON keys (`"1"` twice) must be rejected during map deserialization.
        let identical = dir.path().join("identical_dup.json");
        std::fs::write(&identical, r#"{"1": [0, 1], "1": [1, 0]}"#)?;
        let err = load_expert_static_ranking(&identical).unwrap_err().to_string();
        assert!(
            err.contains("duplicate numeric layer id 1")
                && err.contains(&identical.display().to_string()),
            "unexpected identical-key error: {err}"
        );

        // Distinct string aliases (`"1"` and `"01"`) parsing to the same numeric layer ID must be rejected.
        let alias = dir.path().join("alias_dup.json");
        std::fs::write(&alias, r#"{"1": [0, 1], "01": [1, 0]}"#)?;
        let err = load_expert_static_ranking(&alias).unwrap_err().to_string();
        assert!(
            err.contains("duplicate numeric layer id 1")
                && err.contains(&alias.display().to_string()),
            "unexpected alias error: {err}"
        );

        // Non-numeric key fails closed with the bad key and file path.
        let bad_key = dir.path().join("bad_key.json");
        std::fs::write(&bad_key, r#"{"layer1": [0, 1]}"#)?;
        let err = load_expert_static_ranking(&bad_key).unwrap_err().to_string();
        assert!(
            err.contains("invalid layer key \"layer1\"")
                && err.contains(&bad_key.display().to_string()),
            "unexpected bad-key error: {err}"
        );
        Ok(())
    }

    #[test]
    fn fitq2_startup_layer_specs_classifies_ungated_gate_up_by_shape_and_prices_two_slots() -> Result<()> {
        use cuteafd_loader_io::formats::{
            exl3_storage::{FITQ_Q3K2P5, FITQ_Q3K4P5},
            fitq2::fixture::{generate_custom_checkpoint, FixtureLinearSpec},
        };

        let hidden = 256usize;
        let inter = 512usize;
        let num_experts = 4usize;
        let build_fixture = |dir: &std::path::Path, fc1_rows: usize| {
            let mut signs = vec![("L0.in.mlp".to_owned(), hidden, 0i64)];
            let mut linears = Vec::new();
            for e in 0..num_experts {
                let down_sign = format!("L0.in.e{e}.down");
                signs.push((down_sign.clone(), inter, 0));
                let fc1_code = if e % 2 == 0 { "fq2p5" } else { "fq4p5" };
                let fc2_code = if e % 2 == 0 { "fq4p5" } else { "fq2p5" };
                linears.push(FixtureLinearSpec {
                    record_name: format!("layers.0.experts.{e}.gate_up"),
                    layer: 0,
                    role: "expert".into(),
                    shape: [fc1_rows, hidden],
                    code: fc1_code.into(),
                    sign_in: "L0.in.mlp".into(),
                    shard: 0,
                });
                linears.push(FixtureLinearSpec {
                    record_name: format!("layers.0.experts.{e}.down"),
                    layer: 0,
                    role: "expert".into(),
                    shape: [hidden, inter],
                    code: fc2_code.into(),
                    sign_in: down_sign,
                    shard: 0,
                });
            }
            let sign_refs: Vec<(&str, usize, i64, usize)> = signs
                .iter()
                .map(|(n, len, l)| (n.as_str(), *len, *l, 0))
                .collect();
            let exacts = [("norm.weight", "BF16", vec![hidden], -1i64, "norm", 0usize)];
            generate_custom_checkpoint(dir, 1, 1, Some(Some(128)), &sign_refs, &linears, &exacts);
        };

        // 1. Ungated `{gate_up [I_e, H], down [H, I_e]}` classifies as `!spec.gated` and prices
        //    ONLY `Up` + `Down` slots (no nonexistent `Gate` slot), with 2 hidden + 2 inter rot tables.
        let ungated_dir = tempfile::tempdir()?;
        build_fixture(ungated_dir.path(), inter);
        let view = CheckpointView::select(ungated_dir.path(), CoreView::Original)?;
        let layers = vec![(0usize, "layers.0".to_owned(), PRIORITY_TIER_STANDARD, false)];
        let specs = fitq2_startup_layer_specs(&view, &layers, 1, 0)?;
        assert_eq!(specs.len(), 1);
        let spec = &specs[0];
        assert!(!spec.gated, "ungated [I_e, H] gate_up must classify as gated=false");
        let expected_rot = (num_experts as u64) * ((hidden as u64) * 2 * 2 + (inter as u64) * 2 * 2);
        assert_eq!(spec.rotation_bytes, expected_rot);
        let tiles_per_proj = ((hidden / 16) * (inter / 16)) as u64;
        for e in 0..num_experts {
            let (fc1_marker, fc2_marker) = if e % 2 == 0 {
                (FITQ_Q3K2P5 as u32, FITQ_Q3K4P5 as u32)
            } else {
                (FITQ_Q3K4P5 as u32, FITQ_Q3K2P5 as u32)
            };
            let fc1_slot = tiles_per_proj * fitq2_marker_tile_bytes(fc1_marker).unwrap() as u64
                + (inter as u64) * 4;
            let fc2_slot = tiles_per_proj * fitq2_marker_tile_bytes(fc2_marker).unwrap() as u64
                + (hidden as u64) * 4;
            assert_eq!(
                spec.experts[e].projections,
                vec![
                    PlanarProjectionCost {
                        projection: PlanarProjectionKind::Up,
                        code_marker: fc1_marker,
                        slot_bytes: fc1_slot,
                    },
                    PlanarProjectionCost {
                        projection: PlanarProjectionKind::Down,
                        code_marker: fc2_marker,
                        slot_bytes: fc2_slot,
                    },
                ],
                "expert {e} must price exactly Up + Down with zero Gate slot"
            );
        }

        // 2. Fused gated `{gate_up [2 * I_e, H], down [H, I_e]}` still classifies as `spec.gated == true`.
        let gated_dir = tempfile::tempdir()?;
        build_fixture(gated_dir.path(), inter * 2);
        let gated_view = CheckpointView::select(gated_dir.path(), CoreView::Original)?;
        let gated_specs = fitq2_startup_layer_specs(&gated_view, &layers, 1, 0)?;
        assert!(gated_specs[0].gated);
        assert_eq!(gated_specs[0].experts[0].projections.len(), 3);
        assert_eq!(
            gated_specs[0].experts[0].projections[0].projection,
            PlanarProjectionKind::Gate
        );

        // 3. Invalid `gate_up` row count (neither I_e nor 2*I_e) fails closed.
        let bad_dir = tempfile::tempdir()?;
        build_fixture(bad_dir.path(), inter + 128);
        let bad_view = CheckpointView::select(bad_dir.path(), CoreView::Original)?;
        let err = format!(
            "{:#}",
            fitq2_startup_layer_specs(&bad_view, &layers, 1, 0).unwrap_err()
        );
        assert!(
            err.contains("expected ungated [512, 256] or fused [1024, 256]"),
            "unexpected invalid-shape error: {err}"
        );
        Ok(())
    }

    #[test]
    fn tp2_uneven_h128_startup_specs_online_pull_sizing_and_per_card_components() -> Result<()> {
        use crate::formats::fitq2::{plan_fitq2_static_startup_fill, ExpertTileOrder};
        use cuteafd_loader_io::formats::{
            exl3_storage::FITQ_FQ2,
            fitq2::fixture::{generate_custom_checkpoint, FixtureLinearSpec},
        };

        // Uneven H128 intermediate: I = 640 (5 H128 blocks) -> RTX TP2 gives rank 0 = 384, rank 1 = 256!
        let hidden = 256usize;
        let inter = 640usize;
        let num_experts = 4usize;
        let dir = tempfile::tempdir()?;
        let mut signs = vec![("L0.in.mlp".to_owned(), hidden, 0i64)];
        let mut linears = Vec::new();
        for e in 0..num_experts {
            let down_sign = format!("L0.in.e{e}.down");
            signs.push((down_sign.clone(), inter, 0));
            linears.push(FixtureLinearSpec {
                record_name: format!("layers.0.experts.{e}.gate_up"),
                layer: 0,
                role: "expert".into(),
                shape: [inter, hidden],
                code: "fq2".into(),
                sign_in: "L0.in.mlp".into(),
                shard: 0,
            });
            linears.push(FixtureLinearSpec {
                record_name: format!("layers.0.experts.{e}.down"),
                layer: 0,
                role: "expert".into(),
                shape: [hidden, inter],
                code: "fq2".into(),
                sign_in: down_sign,
                shard: 0,
            });
        }
        let sign_refs: Vec<(&str, usize, i64, usize)> = signs
            .iter()
            .map(|(n, len, l)| (n.as_str(), *len, *l, 0))
            .collect();
        let exacts = [("norm.weight", "BF16", vec![hidden], -1i64, "norm", 0usize)];
        generate_custom_checkpoint(dir.path(), 1, 1, Some(Some(128)), &sign_refs, &linears, &exacts);
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let layers = vec![(0usize, "layers.0".to_owned(), PRIORITY_TIER_STANDARD, false)];

        // 1. Legacy even helper fails closed on uneven I=640/TP2; rank-aware & card-pull succeed.
        assert!(fitq2_spark_share_bytes_for_codes(hidden, inter, 2, false, FITQ_FQ2 as u32, FITQ_FQ2 as u32).is_err());
        let r0_share = fitq2_spark_share_bytes_for_rank_codes(hidden, inter, 2, 0, false, FITQ_FQ2 as u32, FITQ_FQ2 as u32)?;
        let r1_share = fitq2_spark_share_bytes_for_rank_codes(hidden, inter, 2, 1, false, FITQ_FQ2 as u32, FITQ_FQ2 as u32)?;
        assert!(r0_share > r1_share, "384-col rank 0 ({r0_share}) must exceed 256-col rank 1 ({r1_share})");
        assert_eq!(
            fitq2_card_pull_bytes_for_codes(hidden, inter, 2, 0, 2, false, FITQ_FQ2 as u32, FITQ_FQ2 as u32)?,
            r0_share
        );
        assert_eq!(
            fitq2_card_pull_bytes_for_codes(hidden, inter, 2, 1, 2, false, FITQ_FQ2 as u32, FITQ_FQ2 as u32)?,
            r1_share
        );
        // Straddling 3-Spark split of I=640 (256, 256, 128): RTX0 [0..384) overlaps Spark 0+1;
        // RTX1 [384..640) overlaps Spark 1+2!
        let s3_0 = fitq2_spark_share_bytes_for_rank_codes(hidden, inter, 3, 0, false, FITQ_FQ2 as u32, FITQ_FQ2 as u32)?;
        let s3_1 = fitq2_spark_share_bytes_for_rank_codes(hidden, inter, 3, 1, false, FITQ_FQ2 as u32, FITQ_FQ2 as u32)?;
        let s3_2 = fitq2_spark_share_bytes_for_rank_codes(hidden, inter, 3, 2, false, FITQ_FQ2 as u32, FITQ_FQ2 as u32)?;
        assert_eq!(
            fitq2_card_pull_bytes_for_codes(hidden, inter, 2, 0, 3, false, FITQ_FQ2 as u32, FITQ_FQ2 as u32)?,
            s3_0 + s3_1
        );
        assert_eq!(
            fitq2_card_pull_bytes_for_codes(hidden, inter, 2, 1, 3, false, FITQ_FQ2 as u32, FITQ_FQ2 as u32)?,
            s3_1 + s3_2
        );

        // 2. Startup specs for TP2 rank 0 (384 cols) > rank 1 (256 cols), and one fill plan stages both!
        let specs_r0 = fitq2_startup_layer_specs(&view, &layers, 2, 0)?;
        let specs_r1 = fitq2_startup_layer_specs(&view, &layers, 2, 1)?;
        assert!(specs_r0[0].rotation_bytes > specs_r1[0].rotation_bytes);
        let fill_budget = StartupFillBudget {
            boundary: ExpertSwapBoundary::On,
            cache_bytes: 16 << 20,
            per_layer_local_cap: V1_MAX_LOCAL_SLOTS_PER_LAYER,
            arena_alignment_bytes: 256,
            exec_workspace_bytes: 0,
            decode_lanes: 1,
            split_work_bytes: 0,
        };
        let fill = plan_deterministic_startup_fill(&specs_r0, &fill_budget)?;
        let prefixes = BTreeMap::from([(0usize, "layers.0".to_owned())]);
        let staged0 = plan_fitq2_static_startup_fill(&view, &fill, &prefixes, 2, 0, false, ExpertTileOrder::InputMajor)?;
        let staged1 = plan_fitq2_static_startup_fill(&view, &fill, &prefixes, 2, 1, false, ExpertTileOrder::InputMajor)?;
        assert_eq!(staged0[0].1.local_intermediate, 384);
        assert_eq!(staged1[0].1.local_intermediate, 256);
        assert!(staged0[0].1.arena_bytes > staged1[0].1.arena_bytes);
        assert_eq!(staged0[0].1.descriptor_map, staged1[0].1.descriptor_map);
        assert_eq!(staged0[0].1.resident_bitset(), staged1[0].1.resident_bitset());

        // 3. OnlinePullPlanSizing::compute_with_tp_for_cards sizes asymmetric pull areas per card
        //    and `fitq2_partial_cache_components` never double-counts pinned host or GPU-0-only buffers.
        let split = Fitq2SplitWorkSizing::compute(64, hidden, 2, num_experts, 1)?
            .with_prefill_for_cards(2, 128, 2, hidden, 2, 1)?;
        assert!(split.prefill.unwrap().hot_reduced_bytes > 0);
        let online = OnlinePullPlanSizing::compute_with_tp_for_cards(
            &view,
            hidden,
            inter,
            num_experts,
            false,
            OnlinePullTopology {
                rtx_world: 2,
                spark_world: 2,
                routed_tp: 2,
            },
            1,
        )?;
        assert_eq!(online.rtx_world(), 2);
        let p0 = online.card_pull(0)?;
        let p1 = online.card_pull(1)?;
        assert_eq!(p0.max_expert_pull_bytes, r0_share);
        assert_eq!(p1.max_expert_pull_bytes, r1_share);
        assert!(p0.pull_area_raw_bytes > p1.pull_area_raw_bytes);

        let c0 = fitq2_partial_cache_components("test", 0, &split, Some(&online), 100)?;
        let c1 = fitq2_partial_cache_components("test", 1, &split, Some(&online), 100)?;
        let ids = |comps: &[Component]| -> Vec<String> {
            comps
                .iter()
                .map(|c| match &c.kind {
                    ComponentKind::Allocation { template, .. } => template.id.clone(),
                    _ => panic!("expected allocation"),
                })
                .collect()
        };
        let ids0 = ids(&c0);
        let ids1 = ids(&c1);
        assert!(ids0.contains(&"test.expert_cache.0.split_hot_shared".to_owned()));
        assert!(ids0.contains(&"test.expert_cache.0.prefill_hot_reduced".to_owned()));
        assert!(ids0.contains(&"test.expert_cache.0.lane_meta_stage".to_owned()));
        assert!(ids0.contains(&"test.expert_cache.0.pull_words".to_owned()));
        assert!(ids0.contains(&"test.expert_cache.0.pull_area".to_owned()));

        assert!(!ids1.iter().any(|id| id.ends_with(".split_hot_shared")));
        assert!(!ids1.iter().any(|id| id.ends_with(".prefill_hot_reduced")));
        assert!(!ids1.iter().any(|id| id.ends_with(".lane_meta_stage")));
        assert!(!ids1.iter().any(|id| id.ends_with(".pull_words")));
        assert!(ids1.contains(&"test.expert_cache.1.bitsets".to_owned()));
        assert!(ids1.contains(&"test.expert_cache.1.pull_area".to_owned()));
        // Verify exact asymmetric pull_area bytes on GPU 0 vs GPU 1.
        let pull_bytes = |comps: &[Component], gpu: u8| -> u64 {
            comps
                .iter()
                .find_map(|c| match &c.kind {
                    ComponentKind::Allocation { template, .. }
                        if template.id == format!("test.expert_cache.{gpu}.pull_area") =>
                    {
                        Some(template.bytes)
                    }
                    _ => None,
                })
                .unwrap()
        };
        assert_eq!(pull_bytes(&c0, 0), p0.pull_area_raw_bytes);
        assert_eq!(pull_bytes(&c1, 1), p1.pull_area_raw_bytes);

        // 4. `fitq2_partial_cache_components_with_landing` with `landing_gpu = 1` (2x RTX V4.1):
        //    `split_hot_shared` and `prefill_hot_reduced` charge ONLY on GPU 1, pinned host staging
        //    charges ONCE on GPU 0, and per-card bitsets/masks/pull_area charge on BOTH GPUs.
        let l0 = fitq2_partial_cache_components_with_landing("v41", 0, 1, &split, Some(&online), 100)?;
        let l1 = fitq2_partial_cache_components_with_landing("v41", 1, 1, &split, Some(&online), 100)?;
        let lids0 = ids(&l0);
        let lids1 = ids(&l1);
        assert!(!lids0.iter().any(|id| id.ends_with(".split_hot_shared")));
        assert!(!lids0.iter().any(|id| id.ends_with(".prefill_hot_reduced")));
        assert!(lids0.contains(&"v41.expert_cache.0.lane_meta_stage".to_owned()));
        assert!(lids0.contains(&"v41.expert_cache.0.pull_words".to_owned()));
        assert!(lids0.contains(&"v41.expert_cache.0.bitsets".to_owned()));
        assert!(lids0.contains(&"v41.expert_cache.0.split_rtx_ids".to_owned()));
        assert!(lids0.contains(&"v41.expert_cache.0.split_cold_masks".to_owned()));
        assert!(lids0.contains(&"v41.expert_cache.0.pull_area".to_owned()));

        assert!(lids1.contains(&"v41.expert_cache.1.split_hot_shared".to_owned()));
        assert!(lids1.contains(&"v41.expert_cache.1.prefill_hot_reduced".to_owned()));
        assert!(!lids1.iter().any(|id| id.ends_with(".lane_meta_stage")));
        assert!(!lids1.iter().any(|id| id.ends_with(".pull_words")));
        assert!(lids1.contains(&"v41.expert_cache.1.bitsets".to_owned()));
        assert!(lids1.contains(&"v41.expert_cache.1.split_rtx_ids".to_owned()));
        assert!(lids1.contains(&"v41.expert_cache.1.split_cold_masks".to_owned()));
        assert!(lids1.contains(&"v41.expert_cache.1.pull_area".to_owned()));
        Ok(())
    }

    #[test]
    fn partial_cache_budget_for_cards_takes_tightest_card_slack_and_caps_by_resident_limit() -> Result<()> {
        use crate::placement::planner::{
            Context, Decisions, Facts, Operation, Phase, PhaseBudget, PhaseOrder, Pin,
            PrefillShape, Request, ResolvedPlan,
        };
        use crate::placement::ResidentWeights;

        let make_plan = |slack0: u64, slack1: u64| ResolvedPlan {
            pool_policy: None,
            encoder_diagnostics: Vec::new(),
            request: Request {
                context: Context::automatic(512),
                pool: Pin::Auto,
                onboard: Pin::Auto,
                prefill: Pin::Auto,
                operation: Operation::Serving,
                resident_weight_limit: None,
                spark_reply_formats: Default::default(),
            },
            decisions: Decisions {
                attention: Vec::new(),
                onboard_layers: vec![Vec::new(), Vec::new()],
                expert_homes: BTreeMap::new(),
                embedding: None,
                draft_home: None,
                draft_traffic_bytes_per_cycle: 0,
                head_home: None,
                intake_home: None,
                encoder: None,
                prefill: PrefillShape { rows: 64, waves: 1 },
                lanes: 1,
                spark_reply_formats: None,
            },
            pool_tokens: 512,
            pool_page_rows: 512,
            budgets: Vec::new(),
            facts: Facts {
                phase_order: PhaseOrder::TARGET_THEN_DRAFT,
                resident_weights: Vec::new(),
                allocations: Vec::new(),
                deferred: Vec::new(),
                sequential: Vec::new(),
                reservations: Vec::new(),
                allowances: Vec::new(),
                driver_page_tables: Vec::new(),
                allocation_granularity: Vec::new(),
            },
            phases: vec![
                PhaseBudget {
                    budget: "rtx0".into(),
                    phase: Phase::Ready,
                    owned: (90 << 30) - slack0,
                    opaque: 0,
                    available: 90 << 30,
                },
                PhaseBudget {
                    budget: "rtx1".into(),
                    phase: Phase::Ready,
                    owned: (90 << 30) - slack1,
                    opaque: 0,
                    available: 90 << 30,
                },
            ],
        };
        let opts = ExpertSwapOptions {
            boundary: ExpertSwapBoundary::Static,
            ..Default::default()
        };
        let scaled = |b: u64| b.saturating_mul(995) / 1000;
        // GPU 0 tighter (e.g., target_snapshot_arenas + embedding on GPU 0)
        let p_gpu0_tight = make_plan(12 << 30, 18 << 30);
        assert_eq!(
            opts.partial_cache_budget_for_cards(&p_gpu0_tight, 2, None),
            scaled(12 << 30)
        );
        // GPU 1 tighter (e.g., drafter + hot_plus_shared on GPU 1)
        let p_gpu1_tight = make_plan(22 << 30, 9 << 30);
        assert_eq!(
            opts.partial_cache_budget_for_cards(&p_gpu1_tight, 2, None),
            scaled(9 << 30)
        );
        // Single-GPU ignores rtx1
        assert_eq!(
            opts.partial_cache_budget_for_cards(&p_gpu1_tight, 1, None),
            scaled(22 << 30)
        );
        // ResidentWeights cap clamps before the 0.995 SM120 headroom scaling
        assert_eq!(
            opts.partial_cache_budget_for_cards(&p_gpu0_tight, 2, Some(ResidentWeights(8 << 30))),
            scaled(8 << 30)
        );
        // Explicit diagnostic budget_bytes cap clamps the final budget
        let capped = ExpertSwapOptions {
            boundary: ExpertSwapBoundary::Static,
            budget_bytes: Some(5 << 30),
            ..Default::default()
        };
        assert_eq!(
            capped.partial_cache_budget_for_cards(&p_gpu0_tight, 2, None),
            5 << 30
        );
        Ok(())
    }
}
