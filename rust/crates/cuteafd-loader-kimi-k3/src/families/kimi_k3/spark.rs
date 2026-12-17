//! Offline calibration for #1178's TP6 allocation budget, not a live inventory.
//! Other worlds and wider exports retain the conservative package bound.
use anyhow::{Context, Result};
use cuteafd_loader_placement::placement::SparkWorkerReserve;
use cuteafd_core::{OwnerBytes, OwnerExtent, SparkExecutions};

fn calibrated(world: usize, executions: &SparkExecutions) -> bool {
    cuteafd_core::memory_layout::calibrated_kimi_spark(Some((cuteafd_core::ExpertGeometry::KIMI_K3,
        world, executions.compiled_capacity())))
}

/// The 2026-11-04 TP6 census retained m1/m80 decode and m1/m80/m256/m1024
/// prefill owners. Use those maxima for smaller admitted exports too; never
/// extrapolate this rank-width measurement to other Spark worlds. Noncompact
/// worlds (TP6 width 512, TP8 width 384, ...) charge merged-wave segments once.
pub fn owner_bytes(world: usize, extent: OwnerExtent) -> Result<OwnerBytes> {
    if world != 6 || extent.compiled > 1024 { return super::spark_owner_bytes_for_world(world, extent); }
    let geometry = cuteafd_core::ExpertGeometry::KIMI_K3;
    let mut bytes = OwnerBytes {
        scratch: if extent.compiled <= 80 { 29_782_116 } else { 219_531_260 },
        io: u64::from(extent.capacity) * (3584 + 3584 / 32 + 16 * 8),
        pinned_staging: u64::from(extent.staging_rows) * 16 * 8,
    };
    if let Some(width) = cuteafd_loader_plan::plan::layout::spark_slots::exl3_segment_width(geometry, world) {
        cuteafd_loader_plan::plan::layout::spark_slots::exl3_merge_calibrated_waves(
            &mut bytes, geometry, width, extent, false)
            .context("Kimi EXL3 merged-wave extent overflow")?;
    }
    Ok(bytes)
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
        let mut tp6_expected = tp6_single;
        cuteafd_loader_plan::plan::layout::spark_slots::exl3_merge_calibrated_waves(
            &mut tp6_expected, geometry, 512, prefill, false).unwrap();
        let tp6_delta_dev = (tp6_expected.scratch + tp6_expected.io) - (tp6_single.scratch + tp6_single.io);
        let tp6_delta_pin = tp6_expected.pinned_staging - tp6_single.pinned_staging;
        let retained = executions.workspace_bytes(|extent| owner_bytes(6, extent))?.unwrap();
        assert_eq!(retained.device_bytes, 253_473_888 + tp6_delta_dev);
        assert_eq!(retained.pinned_bytes, 401_408 + 3 * tp6_delta_pin);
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
