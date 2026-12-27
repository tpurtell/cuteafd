//! Shared placement & FITQ 2.0 header bridge for `#1520` Step 2 deterministic
//! static expert startup fill (`other_bytes == 0`).
//!
//! - Emits exact named planner [`Component`]s matching `memory_report::reconcile`
//!   for `experts/cache-arena`, `experts/rotations`, `experts/lane-meta`,
//!   `experts/split-work`, `experts/exec-workspace` (when `P == 0 && S > 0`),
//!   and host-pinned `experts/lane-meta-stage`.
//! - Extracts exact per-expert planar `(projection, code_marker)` byte sizes
//!   from a FITQ 2.0 [`CheckpointView`] manifest with zero weight reads.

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
/// Each element of `layers` is `(layer_id, layer_prefix, priority_tier, pinned_whole)`.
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
    let mut specs = Vec::with_capacity(layers.len());

    for &(layer_id, ref layer_prefix, priority_tier, pinned_whole) in layers {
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
            let (gated, fc1_marker) = match (raw.fused, raw.gate, raw.up) {
                (Some(f), None, None) => (true, marker_of(f.1)),
                (None, Some(g), Some(u)) => {
                    let gm = marker_of(g.1);
                    let um = marker_of(u.1);
                    ensure!(
                        gm == um,
                        "{layer_prefix}.experts.{expert_id}: gate/up code markers differ ({gm} vs {um})"
                    );
                    (true, um)
                }
                (None, None, Some(u)) => (false, marker_of(u.1)),
                (None, Some(w1), None) if raw.gate_is_w1 => (false, marker_of(w1.1)),
                _ => bail!("{layer_prefix}.experts.{expert_id}: invalid FC1 projection combination"),
            };
            if let Some(prev) = expected_gated {
                ensure!(
                    prev == gated,
                    "{layer_prefix}.experts.{expert_id}: mixed gated and ungated experts"
                );
            } else {
                expected_gated = Some(gated);
            }
            let [hidden, global_intermediate] = down.1.shape.as_slice() else {
                bail!("{}: invalid down shape", down.0);
            };
            if let Some(dims) = expected_dims {
                ensure!(
                    dims == (*hidden, *global_intermediate),
                    "{layer_prefix}.experts.{expert_id}: inconsistent expert dimensions"
                );
            } else {
                expected_dims = Some((*hidden, *global_intermediate));
            }
            ensure!(
                *global_intermediate % world == 0,
                "{layer_prefix}: intermediate {global_intermediate} does not divide world {world}"
            );
            let local_intermediate = *global_intermediate / world;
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
        let local_intermediate = global_intermediate / world;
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
        // `unit_scales` E) + Q-tier headers and empty-tier guards across active layer codes.
        let desc_words = (total_experts as u64)
            .checked_mul(5)
            .and_then(|v| v.checked_add(1))
            .context("FITQ 2.0 descriptor words overflow")?;
        let descriptor_bytes = desc_words
            .checked_mul(4)
            .context("FITQ 2.0 descriptor bytes overflow")?;
        let mut tier_headers_and_guards = 0u64;
        for &code in &codes_seen {
            let hdr = fitq_srow_header_bytes(code as usize) as u64;
            // Two srow tables (w13_srow, w2_srow) + up to 4 16-byte empty-tier guards per tier.
            let per_tier = hdr
                .checked_mul(2)
                .and_then(|v| v.checked_add(64))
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
}
