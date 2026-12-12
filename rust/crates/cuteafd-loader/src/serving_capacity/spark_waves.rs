//! One manifest-backed merged-wave census for planner and worker admission.
use anyhow::{ensure, Context, Result};
use cuteafd_core::{ExpertGeometry, OwnerExtent};
use cuteafd_ffi::programs::ProgramSpec;

pub const NATIVE_PLANES: [&str; 7] = ["meta", "pair_row", "pair_pos", "act", "grouped_routing", "grouped_route", "partial"];

pub fn native_segment_layout(spec: &ProgramSpec, geometry: ExpertGeometry, width: usize)
    -> Result<(Vec<(String, u64, u64)>, u64)> {
    ensure!(spec.capacity_rows == 8192 && spec.geometry["row_addresses"] == true
        && spec.geometry["hidden"].as_u64() == Some(u64::from(geometry.hidden))
        && spec.geometry["intermediate"].as_u64() == Some(width as u64)
        && spec.geometry["experts"].as_u64() == Some(u64::from(geometry.experts))
        && spec.geometry["topk"].as_u64() == Some(u64::from(geometry.topk)), "native segment geometry mismatch");
    cuteafd_core::spark_executions::wave_scratch_layout(NATIVE_PLANES.iter().map(|&name|
        spec.scratch.get(name).copied().map(|bytes| (name, bytes))).collect::<Option<Vec<_>>>()
            .context("native segment scratch plane missing")?).context("native segment scratch layout overflow")
}

/// Plane/table/descriptor bytes do not depend on backend; scratch is the
/// maximum native width arena, or the one EXLR8 manifest-sized arena.
pub fn staging(extent: OwnerExtent, geometry: ExpertGeometry) -> Result<cuteafd_core::spark_executions::WaveStagingLayout> {
    staging_for_input(extent, geometry, geometry.hidden * 33 / 32)
}

/// Spark native/EXLR8 staging has one wire contract. Validate the actual
/// installed input stride before allocating, rather than undercharging BF16.
pub fn staging_for_input(extent: OwnerExtent, geometry: ExpertGeometry, row_bytes: u32)
    -> Result<cuteafd_core::spark_executions::WaveStagingLayout> {
    if extent.segment_rows().is_none() { return Ok(Default::default()); }
    ensure!(row_bytes == geometry.hidden * 33 / 32,
        "Spark wave staging requires FP8 K32 ingress, not {row_bytes}-byte rows");
    cuteafd_core::spark_executions::wave_staging_layout(extent, row_bytes, geometry.topk,
        cuteafd_core::spark_executions::MAX_MERGED_UNITS).context("Spark wave staging extent overflow")
}

/// Routed program capacities every Qwen4 MoE role exports, ascending
/// (`QWEN4MOE_ROUTED_CAPACITIES` in `python/tools/aot/export_b12x_dsv4_aot.py`). 8192 is
/// the merged Spark prefill wave: two 4096-row (or 2752-row) units in one launch.
pub const QWEN4_MOE_PROGRAM_ROWS: [u32; 6] = [64, 128, 2048, 2752, 4096, 8192];

/// The narrowest exported Qwen4 MoE routed program covering `rows`, if any.
pub fn qwen4_moe_covering_program(rows: u32) -> Option<u32> {
    QWEN4_MOE_PROGRAM_ROWS.into_iter().find(|&capacity| capacity >= rows)
}

/// BF16 Spark wave staging (used by `qwen4_moe` combined BF16 ingress).
/// `max_units == 1` stages a single-unit prefill owner off the mapped RDMA
/// ring onto a copy stream; `MAX_MERGED_UNITS` enables `#844` wave merging.
pub fn staging_bf16(extent: OwnerExtent, geometry: ExpertGeometry, max_units: u32)
    -> Result<cuteafd_core::spark_executions::WaveStagingLayout> {
    let row_bytes = geometry.hidden.checked_mul(size_of::<u16>() as u32).context("BF16 Spark row bytes overflow")?;
    cuteafd_core::spark_executions::wave_staging_layout(extent, row_bytes, geometry.topk, max_units)
        .context("BF16 Spark wave staging extent overflow")
}

/// The routed program a merged `#844` prefill wave of this owner launches: the narrowest
/// export covering both the merged rows and the owner's own unit program, so the slot's
/// widest program serves every narrower one. `None` when the owner never merges (decode,
/// one buffered unit) or no export covers the merged rows. Static in the owner extent:
/// no live row count selects a program.
pub fn qwen4_moe_merge_program_rows(extent: OwnerExtent) -> Option<u32> {
    match extent.owner {
        cuteafd_core::ExecutionOwner::Prefill if extent.buffered_units > 1 =>
            qwen4_moe_covering_program(extent.segment_rows()?.max(extent.compiled)),
        _ => None,
    }
}

/// The widest routed program one Qwen4 MoE Spark owner binds: its merged-wave program
/// when it merges, else its own compiled unit program. Its slot scratch and BF16 route
/// destination are sized here.
pub fn qwen4_moe_slot_program_rows(extent: OwnerExtent) -> u32 {
    qwen4_moe_merge_program_rows(extent).unwrap_or(extent.compiled)
}

/// Maximum units one staged Qwen4 MoE prefill wave merges on a Spark worker:
/// `#844` merged waves when a routed export covers the merged segment
/// ([`qwen4_moe_merge_program_rows`]); otherwise per-slot copy-stream staging (`1`)
/// across all `buffered_units` slots.
pub fn qwen4_moe_wave_max_units(extent: OwnerExtent) -> u32 {
    if qwen4_moe_merge_program_rows(extent).is_some() { cuteafd_core::spark_executions::MAX_MERGED_UNITS } else { 1 }
}

/// Shared BF16 wave staging layout for one Qwen4 MoE Spark execution owner.
pub fn qwen4_moe_wave_layout(extent: OwnerExtent, geometry: ExpertGeometry)
    -> Result<cuteafd_core::spark_executions::WaveStagingLayout> {
    staging_bf16(extent, geometry, qwen4_moe_wave_max_units(extent))
}

/// Contiguous device gather/scatter planes for merged multi-unit Qwen4 MoE waves
/// (`#844`), allocated only when `qwen4_moe_wave_max_units(extent) > 1`.
pub fn qwen4_moe_merged_io_bytes(extent: OwnerExtent, geometry: ExpertGeometry) -> Result<u64> {
    if qwen4_moe_wave_max_units(extent) <= 1 {
        return Ok(0);
    }
    let Some(rows) = extent.segment_rows() else { return Ok(0); };
    let row_bytes = u64::from(geometry.hidden) * size_of::<u16>() as u64;
    u64::from(rows)
        .checked_mul(row_bytes)
        .and_then(|plane| plane.checked_mul(2))
        .context("Qwen4 MoE merged wave I/O overflow")
}

pub fn native_scratch(programs: &serde_json::Value, extent: OwnerExtent, geometry: ExpertGeometry,
    widths: impl IntoIterator<Item = usize>) -> Result<u64> {
    if extent.segment_rows().is_none() { return Ok(0); }
    let family = geometry.family().context("unknown native family")?;
    widths.into_iter().try_fold(0, |maximum, width| {
        let name = format!("native_experts_{family}_w{width}_segments");
        ensure!(programs["programs"].as_array().is_some_and(|entries|
            entries.iter().filter(|entry| entry["name"] == name).count() == 1),
            "missing {name} in PROGRAMS.json; republish placement inputs");
        let spec = crate::plan::exlr8::workspace::program_spec(programs, &name)?;
        Ok(maximum.max(native_segment_layout(&spec, geometry, width)?.1))
    })
}

pub fn exlr8_scratch(programs: &serde_json::Value, extent: OwnerExtent, geometry: ExpertGeometry,
    unit_limit: usize, activations: crate::plan::exlr8::PrefillActivations) -> Result<u64> {
    let Some(rows) = extent.segment_rows().filter(|_| extent.staging_rows > 64) else { return Ok(0); };
    let family = cuteafd_ffi::exlr8::KernelFamily::from_geometry(geometry.hidden as usize,
        geometry.intermediate as usize / 128, geometry.topk as usize, geometry.experts as usize)?;
    let layout = crate::plan::exlr8::execution_workspace_from_manifest(programs, family, rows as usize,
        crate::plan::exlr8::ExecutionVariant::Segments, unit_limit, activations)?;
    Ok(layout.bytes.try_into()?)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn staging_skips_single_flight_and_rejects_noncanonical_native_ingress() {
        let geometry = ExpertGeometry::DEEPSEEK_V41;
        let mut extent = OwnerExtent { owner: cuteafd_core::ExecutionOwner::Prefill,
            capacity: 2752, compiled: 4096, staging_rows: 2752, buffered_units: 3 };
        assert_eq!(staging(extent, geometry).unwrap(), staging_for_input(extent, geometry, 5280).unwrap());
        assert!(staging_for_input(extent, geometry, geometry.hidden * 2).unwrap_err().to_string().contains("FP8 K32 ingress"));
        extent.buffered_units = 1;
        assert_eq!(staging_for_input(extent, geometry, geometry.hidden * 2).unwrap(), Default::default());
    }

    #[test]
    fn staging_bf16_covers_singleton_and_merged_prefill_and_skips_decode() {
        let geometry = ExpertGeometry::QWEN4_MOE;
        let decode = OwnerExtent {
            owner: cuteafd_core::ExecutionOwner::Decode(0),
            capacity: 64,
            compiled: 64,
            staging_rows: 64,
            buffered_units: 1,
        };
        assert_eq!(staging_bf16(decode, geometry, 1).unwrap(), Default::default());
        assert_eq!(
            staging_bf16(decode, geometry, cuteafd_core::spark_executions::MAX_MERGED_UNITS).unwrap(),
            Default::default()
        );
        let wave1 = OwnerExtent {
            owner: cuteafd_core::ExecutionOwner::Prefill,
            capacity: 4096,
            compiled: 4096,
            staging_rows: 4096,
            buffered_units: 1,
        };
        let s1 = staging_bf16(wave1, geometry, 1).unwrap();
        assert_eq!(s1.rows, 4096);
        assert_eq!(s1.plane_bytes, 4096 * 2048 * 2);
        assert_eq!(s1.pinned_per_unit, 4096 * 16);
        assert_eq!(s1.table_bytes, 4096 * (16 + 8 * 8));
        let wave2 = OwnerExtent { buffered_units: 2, staging_rows: 2048, ..wave1 };
        let s2 = staging_bf16(wave2, geometry, cuteafd_core::spark_executions::MAX_MERGED_UNITS).unwrap();
        assert_eq!(s2.rows, 4096);
        assert_eq!(s2.plane_bytes, 2 * 2048 * 2048 * 2);
        assert_eq!(s2.pinned_per_unit, 2048 * 16);

        // Single-source-of-truth Qwen4 MoE helper: merges when a routed export covers the
        // merged rows (and the owner's own unit program).
        assert_eq!(qwen4_moe_wave_max_units(decode), 1);
        assert_eq!(qwen4_moe_merge_program_rows(decode), None);
        assert_eq!(qwen4_moe_slot_program_rows(decode), 64);
        assert_eq!(qwen4_moe_merged_io_bytes(decode, ExpertGeometry::QWEN4_MOE).unwrap(), 0);
        assert_eq!(qwen4_moe_wave_max_units(wave1), 1);
        assert_eq!(qwen4_moe_slot_program_rows(wave1), 4096);
        assert_eq!(qwen4_moe_merged_io_bytes(wave1, ExpertGeometry::QWEN4_MOE).unwrap(), 0);
        assert_eq!(qwen4_moe_wave_max_units(wave2), cuteafd_core::spark_executions::MAX_MERGED_UNITS);
        assert_eq!(qwen4_moe_merge_program_rows(wave2), Some(4096));
        assert_eq!(qwen4_moe_merged_io_bytes(wave2, ExpertGeometry::QWEN4_MOE).unwrap(), 2 * 4096 * 4096);
        // #666: the normal Spark shapes merge two units on the covering export.
        for (unit, waves, program) in [(2048u32, 4u8, 4096u32), (2752, 3, 8192), (4096, 2, 8192)] {
            let native = OwnerExtent {
                owner: cuteafd_core::ExecutionOwner::Prefill,
                capacity: unit,
                compiled: unit,
                staging_rows: unit,
                buffered_units: waves,
            };
            assert_eq!(qwen4_moe_wave_max_units(native), cuteafd_core::spark_executions::MAX_MERGED_UNITS, "{waves}x{unit}");
            assert_eq!(qwen4_moe_merge_program_rows(native), Some(program), "{waves}x{unit}");
            assert_eq!(qwen4_moe_slot_program_rows(native), program, "{waves}x{unit}");
            assert_eq!(qwen4_moe_merged_io_bytes(native, ExpertGeometry::QWEN4_MOE).unwrap(),
                2 * 2 * u64::from(unit) * 4096, "{waves}x{unit}");
            let layout = qwen4_moe_wave_layout(native, ExpertGeometry::QWEN4_MOE).unwrap();
            assert_eq!(layout.rows, 2 * unit);
            assert_eq!(layout.plane_bytes, u64::from(waves) * u64::from(unit) * 4096);
            assert_eq!(layout.pinned_per_unit, u64::from(unit) * 16);
            assert_eq!(layout.table_bytes, u64::from(2 * unit) * (16 + 8 * 8));
            // A single buffered unit never merges and stays on its own program.
            let single = OwnerExtent { buffered_units: 1, ..native };
            assert_eq!((qwen4_moe_wave_max_units(single), qwen4_moe_slot_program_rows(single)), (1, unit));
        }
        // Every export is covered exactly; nothing covers past the widest program.
        for capacity in QWEN4_MOE_PROGRAM_ROWS {
            assert_eq!(qwen4_moe_covering_program(capacity), Some(capacity));
        }
        assert_eq!(qwen4_moe_covering_program(5504), Some(8192));
        assert_eq!(qwen4_moe_covering_program(8193), None);
    }

    #[test]
    fn missing_native_segments_name_the_export_and_republication() {
        let extent = OwnerExtent { owner: cuteafd_core::ExecutionOwner::Prefill, capacity: 2752,
            compiled: 4096, staging_rows: 2752, buffered_units: 3 };
        let error = native_scratch(&serde_json::json!({"programs":[]}), extent,
            ExpertGeometry::DEEPSEEK_V4_FLASH, [1024]).unwrap_err();
        assert_eq!(error.to_string(), "missing native_experts_dsv4f_w1024_segments in PROGRAMS.json; republish placement inputs");
    }

    #[test]
    fn native_widths_share_one_maximum_arena_and_planner_layout() -> Result<()> {
        let programs = serde_json::json!({"programs":crate::plan::testing::native_segment_programs()});
        let geometry = ExpertGeometry::DEEPSEEK_V41;
        let extent = OwnerExtent { owner: cuteafd_core::ExecutionOwner::Prefill, capacity: 2752,
            compiled: 4096, staging_rows: 2752, buffered_units: 3 };
        let first = native_scratch(&programs, extent, geometry, [448])?;
        let second = native_scratch(&programs, extent, geometry, [512])?;
        assert_eq!(native_scratch(&programs, extent, geometry, [448, 512, 448])?, first.max(second));
        assert_eq!(native_scratch(&programs, OwnerExtent { owner: cuteafd_core::ExecutionOwner::Decode(0), ..extent },
            geometry, [448,512])?, 0);
        Ok(())
    }
}

/// All retained EXLR8 execution owners, including the old K1 arenas. Spark
/// dispatch is SM121: compact decode plus grouped decode at its unit threshold.
pub fn exlr8_owner_bytes(programs: &serde_json::Value, extent: OwnerExtent, geometry: ExpertGeometry,
    units: usize, activations: crate::plan::exlr8::PrefillActivations) -> Result<cuteafd_core::OwnerBytes> {
    exlr8_owner_from_specs(|name| crate::plan::exlr8::workspace::program_spec(programs, name),
        extent, geometry, units, activations)
}

pub fn exlr8_owner_from_specs(mut spec: impl FnMut(&str) -> Result<ProgramSpec>, extent: OwnerExtent,
    geometry: ExpertGeometry, units: usize, activations: crate::plan::exlr8::PrefillActivations)
    -> Result<cuteafd_core::OwnerBytes> {
    use crate::plan::exlr8::{execution_workspace, residency::ExpertSet, ExecutionVariant, PrefillActivations};
    let family = cuteafd_ffi::exlr8::KernelFamily::from_geometry(geometry.hidden as usize,
        geometry.intermediate as usize / 128, geometry.topk as usize, geometry.experts as usize)?;
    let mut arena = |variant: ExecutionVariant, rows: usize, activations| -> Result<u64> {
        Ok(execution_workspace(&spec(variant.program(family, activations))?, rows,
            ExpertSet::Routed, variant, units, activations)?.bytes as u64)
    };
    let decode_rows = extent.capacity.min(64) as usize;
    let mut scratch = arena(ExecutionVariant::DecodeCompact, decode_rows, PrefillActivations::A16)?;
    if decode_rows >= if units <= 3 { 16 } else { 8 } {
        scratch += arena(ExecutionVariant::DecodeGrouped, decode_rows, PrefillActivations::A16)?;
    }
    if extent.capacity > 64 { scratch += arena(ExecutionVariant::Prefill, extent.capacity as usize, activations)?; }
    if let Some(rows) = extent.segment_rows().filter(|_| extent.staging_rows > 64) {
        scratch += arena(ExecutionVariant::Segments, rows as usize, activations)?;
    }
    let stage = staging(extent, geometry)?;
    Ok(cuteafd_core::OwnerBytes { scratch, io: stage.plane_bytes + stage.table_bytes,
        pinned_staging: u64::from(extent.staging_rows) * u64::from(geometry.topk) * 8 + stage.pinned_per_unit })
}

pub fn exlr8_worker_bytes(programs: &serde_json::Value, executions: &cuteafd_core::SparkExecutions,
    geometry: ExpertGeometry, units: usize, activations: crate::plan::exlr8::PrefillActivations) -> Result<u64> {
    let owners = executions.workspace_bytes(|extent| exlr8_owner_bytes(programs, extent, geometry, units, activations))?
        .context("EXLR8 worker owner overflow")?;
    owners.total().and_then(|bytes| bytes.checked_add(u64::from(executions.capacity()) * u64::from(geometry.hidden) * 33 / 32))
        .context("EXLR8 worker fallback staging overflow")
}
