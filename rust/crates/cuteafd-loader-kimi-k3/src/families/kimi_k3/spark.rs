//! Offline calibration for #1178's TP6 allocation budget, not a live inventory.
//! Other worlds and wider exports retain the conservative package bound.
use anyhow::{Context, Result};
use cuteafd_loader_placement::placement::SparkWorkerReserve;
use cuteafd_core::{OwnerBytes, OwnerExtent, SparkExecutions};

fn calibrated(world: usize, executions: &SparkExecutions) -> bool {
    cuteafd_core::memory_layout::calibrated_kimi_spark(Some((cuteafd_core::ExpertGeometry::KIMI_K3,
        world, executions.compiled_capacity())))
}

/// Recorded TP6 allocation census (`m1..m1024`) sized through the exact shared
/// EXL3 segment-slab packer in byte lockstep with `Exl3Worker::plan_for_extent`.
/// Other worlds and wider exports retain the conservative package bound.
pub fn owner_bytes(world: usize, extent: OwnerExtent) -> Result<OwnerBytes> {
    cuteafd_loader_plan::plan::layout::spark_slots::kimi_owner_bytes(world, extent)
}

/// Exact owners plus fixed startup reserve; the inventory adds arena-size growth.
pub fn reserve_bytes(world: usize, waves: u64, unit_rows: u64) -> Result<SparkWorkerReserve> {
    reserve_bytes_for_rows(world, waves, unit_rows, 64)
}

pub fn reserve_bytes_for_rows(world: usize, waves: u64, unit_rows: u64, decode_rows: u64) -> Result<SparkWorkerReserve> {
    let executions = super::spark_executions_for_rows(waves, unit_rows, decode_rows)?;
    let runtime = cuteafd_core::memory_layout::spark_runtime_bytes(Some((
        cuteafd_core::ExpertGeometry::KIMI_K3, world, executions.compiled_capacity())), 0)
        .context("Kimi Spark runtime reserve overflow")?;
    let workspace = executions.workspace_bytes(|extent| {
        if calibrated(world, &executions) { owner_bytes(world, extent) } else { super::spark_owner_bytes_for_world(world, extent) }
    })?.context("Kimi calibrated Spark workspace overflow")?;
    Ok(SparkWorkerReserve { workspace, runtime })
}

/// Use the same calibration in pre-placement admission and the published ledger.
pub fn charge(device: &mut cuteafd_core::memory_layout::DeviceLayout, world: usize,
    executions: &SparkExecutions) -> Result<()> {
    use cuteafd_core::memory_layout::{self, Basis, Category, Item};
    device.items.retain(|item| item.group != "Kimi synchronous upload staging");
    memory_layout::charge_spark_runtime(device).context("Spark arena charge overflow")?;
    if calibrated(world, executions) {
        device.items.push(Item::new(Category::Staging, "Kimi synchronous upload staging", "pinned",
            4096, Basis::Calibrated));
    }
    cuteafd_loader_plan::plan::layout::spark_slots::charge_owners(device, executions, |extent| {
        if calibrated(world, executions) { owner_bytes(world, extent) } else { super::spark_owner_bytes_for_world(world, extent) }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_core::memory_layout::{DeviceKind, DeviceLayout, Item, Basis, Category};

    #[test]
    fn measured_tp6_execution_and_startup_owners_preserve_other_worlds() -> Result<()> {
        let geometry = cuteafd_core::ExpertGeometry::KIMI_K3;
        let executions = super::super::spark_executions(3, 1024)?;
        let prefill = executions.owners().last().unwrap();
        let singleton_prefill = cuteafd_core::OwnerExtent { buffered_units: 1, ..prefill };
        let tp6_single = owner_bytes(6, singleton_prefill)?;
        let tp6_merged = owner_bytes(6, prefill)?;
        let tp6_delta_dev = (tp6_merged.scratch + tp6_merged.io) - (tp6_single.scratch + tp6_single.io);
        let retained = executions.workspace_bytes(|extent| owner_bytes(6, extent))?.unwrap();
        // Exact Kimi TP6 (3 x 1024) packed workspace: decode (29,774,948 scratch + 244,736 io)
        // + prefill (336,360,232 shared slab+private+LUT + 11,780,096 staged io/tables).
        assert_eq!(retained.device_bytes, 378_160_012);
        assert_eq!(retained.pinned_bytes, 450_560);
        assert_eq!(retained.total().unwrap(), 378_610_572);
        assert!(tp6_delta_dev < cuteafd_loader_plan::plan::layout::spark_slots::exl3_wave_bytes(geometry, 512, prefill).unwrap().0);
        assert_eq!(reserve_bytes(6, 3, 1024)?.total()?, retained.total().unwrap()
            + cuteafd_core::memory_layout::SPARK_WORKER_PROCESS_RESIDENT_BYTES + 4096);
        for world in [1, 2, 3, 4, 5, 7, 8] {
            let single = owner_bytes(world, singleton_prefill)?;
            let merged = owner_bytes(world, prefill)?;
            let delta = (merged.scratch + merged.io) - (single.scratch + single.io)
                + 3 * (merged.pinned_staging - single.pinned_staging);
            let expected = super::super::spark_reserve_bytes(3, 1024)? + delta;
            assert_eq!(reserve_bytes(world, 3, 1024)?.total()?, expected, "TP{world}");
        }
        let wide_exec = super::super::spark_executions(3, 2752)?;
        let wide_prefill = wide_exec.owners().last().unwrap();
        let wide_single = owner_bytes(6, cuteafd_core::OwnerExtent { buffered_units: 1, ..wide_prefill })?;
        let wide_merged = owner_bytes(6, wide_prefill)?;
        let wide_delta = (wide_merged.scratch + wide_merged.io) - (wide_single.scratch + wide_single.io)
            + 3 * (wide_merged.pinned_staging - wide_single.pinned_staging);
        assert_eq!(reserve_bytes(6, 3, 2752)?.total()?,
            super::super::spark_reserve_bytes(3, 2752)? + wide_delta);
        Ok(())
    }

    #[test]
    fn tp6_planner_never_undercharges_worker_across_all_64_multiples() -> Result<()> {
        use cuteafd_core::{spark_executions::Exl3SegmentGeometry, ExecutionOwner, ExpertGeometry};
        use cuteafd_loader_placement::serving_capacity::{Exl3Epilogue, Exl3WorkspaceLayout};
        use cuteafd_loader_plan::plan::layout::spark_slots::exl3_census;

        let geometry = ExpertGeometry::KIMI_K3;
        let row = exl3_census().iter().find(|r| r["family"] == "kimi_k3" && r["world"] == 6)
            .context("Kimi K3 TP6 census row")?;
        let all_manifests = row["manifests"].as_array().context("Kimi TP6 manifests")?;
        let segment = Exl3SegmentGeometry::for_spark(geometry.hidden, 512, geometry.topk, geometry.experts);
        let input_row = u64::from(geometry.hidden) + u64::from(geometry.hidden) / 32;
        let route_row = u64::from(geometry.topk) * 8;

        for unit in (64u32..=4096).step_by(64) {
            let capacities = cuteafd_core::Exl3RowPolicy::for_geometry(geometry).capacities(unit as usize)?;
            let compiled = *capacities.last().unwrap();
            let manifests: Vec<serde_json::Value> = capacities.iter().map(|&cap| {
                all_manifests.iter().find(|m| m["capacity"].as_u64() == Some(u64::from(cap))).unwrap().clone()
            }).collect();
            let layout = Exl3WorkspaceLayout::from_manifests(&manifests, true, Exl3Epilogue::Sum)?;

            for waves in 1u8..=4 {
                if u64::from(unit) * u64::from(waves) > 8256 && !(unit == 4096 && waves == 2) {
                    continue;
                }
                let extent = OwnerExtent {
                    owner: ExecutionOwner::Prefill,
                    capacity: unit,
                    compiled,
                    staging_rows: unit,
                    buffered_units: waves,
                };
                let planned = owner_bytes(6, extent)?;
                let (worker_dev, worker_pin) = if let (Some(seg_rows), Some(staged)) =
                    (extent.segment_rows(), extent.staged_rows())
                {
                    let (seg_layout, seg_total) = segment.named_layout(seg_rows).unwrap();
                    let scratch = layout.combined_with_segment(&seg_layout, seg_total)?
                        + Exl3SegmentGeometry::LUT_BYTES;
                    let io = u64::from(staged.max(unit)) * input_row
                        + u64::from(unit) * route_row
                        + u64::from(seg_rows) * (16 + route_row);
                    (scratch + io, u64::from(unit) * (route_row + 16))
                } else {
                    (layout.bytes()? + u64::from(unit) * (input_row + route_row), u64::from(unit) * route_row)
                };
                let planned_dev = planned.scratch + planned.io;
                if compiled <= 1024 {
                    assert_eq!(planned_dev, worker_dev,
                        "Kimi TP6 unit={unit} waves={waves} (m{compiled}) must match worker exactly");
                } else {
                    assert!(planned_dev >= worker_dev,
                        "Kimi TP6 unit={unit} waves={waves} (m{compiled}) under-charged: planned={planned_dev} < worker={worker_dev}");
                }
                assert_eq!(planned.pinned_staging, worker_pin, "Kimi TP6 unit={unit} waves={waves} pinned");
            }
        }
        Ok(())
    }

    #[test]
    fn calibration_recharges_the_ledger_without_duplicate_upload_or_runtime_reserve() -> Result<()> {
        let executions = super::super::spark_executions(3, 1024)?;
        let mut device = DeviceLayout { kind: DeviceKind::Spark, index: 0,
            capacity_bytes: 121 << 30, worker_budget_bytes: 110 << 30,
            kv_tokens: 0, items: vec![Item::new(Category::Experts, "arena", "", 64 << 30, Basis::Exact)] };
        for _ in 0..2 {
            device.items.push(cuteafd_core::memory_layout::spark_worker_process_resident_item());
            charge(&mut device, 6, &executions)?;
            assert_eq!(device.items.iter().map(|item| item.bytes).sum::<u64>(), (64 << 30)
                + cuteafd_core::memory_layout::spark_arena_driver_overhead_bytes(64 << 30)
                + reserve_bytes(6, 3, 1024)?.total()?);
        }
        // Other worlds keep their original residual and owner accounting.
        let mut device = DeviceLayout { items: vec![Item::new(Category::Workspace,
            cuteafd_core::memory_layout::SPARK_WORKER_PROCESS_RESIDENT_GROUP, "", 5 << 29, Basis::Calibrated),
            Item::new(Category::Experts, "arena", "", 64 << 30, Basis::Exact)], ..device };
        charge(&mut device, 5, &executions)?;
        assert_eq!(device.items.iter().map(|item| item.bytes).sum::<u64>(), (64 << 30)
            + cuteafd_core::memory_layout::spark_arena_driver_overhead_bytes(64 << 30)
            + reserve_bytes(5, 3, 1024)?.total()?);
        Ok(())
    }
}

/// The immutable decode and prefill execution owners of a K1.5 Spark.
pub use cuteafd_loader_placement::placement::shared_helpers::pmul_owner_bytes;
pub use cuteafd_loader_plan::plan::layout::spark_slots::pmul_executions;
