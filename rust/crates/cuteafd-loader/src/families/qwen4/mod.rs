//! Qwen 3.8 Flash Next (qwen4_exp) family: configuration and the PLE n-gram
//! hashing for the generic engine.
pub mod config;
pub mod ngram;
pub mod moe_fp8;
pub mod resident;
pub mod weight_layout;
pub mod rope;
pub use rope::{ImageSpan, RopeError, RopePositions};
pub use config::{Qwen4Attention, Qwen4Config};
pub use ngram::{NgramHasher, NgramHistory};

/// The PLE KV projection uses the skinny arithmetic route through 24 live rows.
pub const PLE_SKINNY_ROWS: usize = 24;

/// The Qwen capture ladder includes the native PLE projection boundary.
pub fn decode_graph_buckets(capacity: usize) -> &'static [usize] {
    const ROWS: [usize; 10] = [1, 4, 8, 16, PLE_SKINNY_ROWS, 32, 48, 64, 96, 128];
    &ROWS[..ROWS.partition_point(|&rows| rows <= capacity)]
}

pub fn decode_graph_bucket(rows: usize, capacity: usize) -> usize {
    assert!(rows > 0 && rows <= capacity, "invalid Qwen decode extent {rows}/{capacity}");
    let buckets = decode_graph_buckets(capacity);
    buckets.get(buckets.partition_point(|&bucket| bucket < rows)).copied().unwrap_or(capacity)
}

/// Exact exported writer/reader names identify their physical record layout.
/// No suffix aliasing: other Qwen programs, and unknown names, are not records.
pub fn kv_record_program(name: &str) -> Option<cuteafd_core::GqaRowServingLayout> {
    let op = name.strip_prefix("qwen4_")?;
    kv_record_operation(op.strip_suffix("_live").unwrap_or(op))
}

/// Record writer/reader ABI for a previously family-qualified operation.
pub fn kv_record_operation(op: &str) -> Option<cuteafd_core::GqaRowServingLayout> {
    use cuteafd_core::{GqaRowServingLayout, PhysicalKvLayout};
    GqaRowServingLayout::ALL.iter().copied().find(|layout| {
        let suffix = layout.program_suffix();
        op.strip_prefix("attn_post") == Some(suffix)
            || op.strip_prefix("sparse_gqa")
                .and_then(|rest| rest.strip_prefix(suffix))
                .is_some_and(|rows| matches!(rows, "_m64" | "_m128" | "_m4096"))
    })
}

/// FlashNext target decode and verify use a row-count-invariant PLE projection.
pub fn flash_ple_program(fp8: bool, decode: bool) -> &'static str {
    match (fp8, decode) {
        (true, true) => "qwen4_ple_fp8_decode",
        (false, true) => "qwen4_ple_bf16_decode",
        (true, false) => "qwen4_ple_fp8",
        (false, false) => "qwen4_ple_bf16",
    }
}

/// Only the selected record ABI is loaded; all non-record Qwen names retain
/// their existing startup/validation policy (including fail-closed new names).
pub fn selected_program(name: &str, layout: cuteafd_core::GqaRowServingLayout, live: bool) -> bool {
    name.starts_with("qwen4_") && (live || !name.ends_with("_live")) && kv_record_program(name).is_none_or(|candidate| candidate == layout)
}

/// Check paged-record ABI and the decode/prefill routes actually required by this launch.
pub fn validate_integer_target_records(manifest: Option<&serde_json::Value>,
    layout: cuteafd_core::GqaRowServingLayout, decode_rows: u64) -> anyhow::Result<()> {
    if layout.legacy().is_some() { return Ok(()); }
    let cap = decode_capacity(usize::try_from(decode_rows)?);
    let suffix = layout.program_suffix();
    let required = [format!("qwen4_attn_post{suffix}"), format!("qwen4_sparse_gqa{suffix}_m{cap}"),
        format!("qwen4_sparse_gqa{suffix}_m4096")];
    let entries = manifest.and_then(|m| m["programs"].as_array())
        .ok_or_else(|| anyhow::anyhow!("Qwen4 integer target requires a native program manifest"))?;
    let mut seen = std::collections::BTreeSet::new();
    for entry in entries {
        let Some(name) = entry["name"].as_str() else { continue; };
        let Some((candidate, _)) = cuteafd_ffi::qwen4::integer_record_name(name)? else { continue; };
        if Some(candidate) != layout.integer() { continue; }
        anyhow::ensure!(seen.insert(name), "duplicate selected Qwen4 integer target export {name}");
        cuteafd_ffi::qwen4::validate_record_entry(name, entry)?;
    }
    for name in required {
        anyhow::ensure!(seen.contains(name.as_str()), "missing selected Qwen4 integer target export {name}");
    }
    Ok(())
}

/// Header inventory must match runtime load_matching. Leave the other family
/// namespaces alone for callers that share the image's manifest.
pub fn select_record_manifest(manifest: &mut serde_json::Value, layout: cuteafd_core::GqaRowServingLayout, live: bool) {
    if let Some(entries) = manifest["programs"].as_array_mut() {
        entries.retain(|entry| entry["name"].as_str().is_none_or(|name|
            !name.starts_with("qwen4_") || selected_program(name, layout, live)));
    }
}

/// Whole-step local owners are serial; Spark table slots follow the shared depth.
pub fn prefill_limits(local: bool) -> crate::serving_capacity::prefill_waves::PrefillLimits {
    crate::serving_capacity::prefill_waves::PrefillLimits {
        max_waves: if local { 1 } else { 4 },
        ..crate::plan::Family::prefill_limits(&crate::plan::families::qwen::QWEN4)
    }
}

/// Native verify capacity shared by scheduler geometry and retained-source admission.
pub const VERIFY_ROWS: usize = 64;
/// Maximum compiled decode/verify row capacity exported for Qwen4 (`_m64` / `_m128`).
pub const MAX_DECODE_ROWS: usize = 128;

/// Compiled decode program capacity covering `decode_rows` live rows (`64` or `128`).
pub const fn decode_capacity(decode_rows: usize) -> usize {
    if decode_rows <= VERIFY_ROWS { VERIFY_ROWS } else { MAX_DECODE_ROWS }
}

/// Worst-case source ownership with no assumed GPU progress. Unit hooks still
/// restage metadata (Q4); every such group needs its own source until read.
#[allow(clippy::too_many_arguments)]
pub fn upload_shape(rows: usize, decode: bool, pages: usize, pools: usize, ple_rows: usize,
    layers: usize, units: usize, spark: bool, mtp: bool, ple_ids: bool, packed_decode_tables: bool)
    -> anyhow::Result<crate::shared::token_table::UploadShape> {
    use anyhow::Context;
    let tables = StepTableBytes::new(rows, decode, pages, pools, ple_rows)?;
    let mut shape = crate::shared::token_table::UploadShape::default();
    let planes = [tables.positions, tables.rope_positions, tables.block_rope_positions,
        tables.kv_slots, tables.slots, tables.seq_first, tables.pool_slots,
        tables.cache_lengths, tables.page_table, tables.pool_table];
    let hooks = if units > 0 { layers.checked_mul(if spark { 3 } else { 2 })
        .and_then(|n| n.checked_add(2)).context("Qwen upload hook count overflow")? } else { 1 };
    let groups = hooks.checked_mul(units.max(1)).context("Qwen upload group count overflow")?;
    shape.append(&planes, groups)?;
    if ple_ids { shape.append(&[tables.ple_ids], groups)?; }
    shape.append(&[tables.ids], units.max(1))?;
    if mtp && units == 0 {
        if decode {
            // shared/qwen/scheduler.rs (resource::trim_budget) trims sum(depth + 1) to geometry.decode_rows;
            // pending catch-up and the subsequent draft chain each have at most `rows` decode rows.
            // Per-call alignment is bounded by one-row calls.
            let row = StepTableBytes::new(1, true, pages, pools, ple_rows)?;
            let mtp_planes = [row.positions, row.rope_positions, row.block_rope_positions,
                row.kv_slots, row.slots, row.seq_first, row.pool_slots, row.cache_lengths,
                row.page_table, row.pool_table, 4, 4];
            shape.append(&mtp_planes, 2 * rows)?;
        } else {
            shape.append(&planes, units.max(1))?;
            shape.append(&[rows.checked_mul(4).context("Qwen MTP upload rows overflow")?, tables.ids], units.max(1))?;
            // Packed MTP members divide the admitted rows/page tables, but each
            // independently queued call retains twelve immutable source ranges.
            shape.fragment(12, rows.saturating_sub(1))?;
        }
    }
    if decode && packed_decode_tables {
        // Commit/normalization may leave the previous round's sources live.
        // Charge one pack's worst-case refill of the borrowed decode planes.
        shape.append(&[tables.page_table, tables.pool_table], 1)?;
    }
    Ok(shape)
}

/// Separate prefill MTP workspace: no target hooks or PLE ids use this owner.
pub fn mtp_upload_shape(rows: usize, pages: usize, pools: usize, calls: usize)
    -> anyhow::Result<crate::shared::token_table::UploadShape> {
    let tables = StepTableBytes::new(rows, false, pages, pools, 0)?;
    let mut shape = crate::shared::token_table::UploadShape::default();
    shape.append(&[tables.positions, tables.rope_positions, tables.block_rope_positions,
        tables.kv_slots, tables.slots, tables.seq_first, tables.pool_slots,
        tables.cache_lengths, tables.page_table, tables.pool_table, tables.ids, tables.ids], calls)?;
    // Every live unit may split into one MTP call per row. Page lists are
    // disjoint within a unit, so only fence/alignment overhead multiplies.
    let extra = rows.saturating_sub(1).checked_mul(calls)
        .ok_or_else(|| anyhow::anyhow!("Qwen packed MTP call count overflow"))?;
    shape.fragment(12, extra)?;
    Ok(shape)
}

/// Destination extents shared by workspace allocation and ordered H2D admission.
#[derive(Debug)]
pub struct StepTableBytes {
    pub positions: usize, pub rope_positions: usize, pub block_rope_positions: usize,
    pub kv_slots: usize, pub slots: usize, pub seq_first: usize, pub pool_slots: usize,
    pub cache_lengths: usize, pub page_table: usize, pub pool_table: usize,
    pub ids: usize, pub ple_ids: usize,
}

pub const fn index_metadata_minimum(decode: bool) -> usize {
    if decode { std::mem::size_of::<cuteafd_ffi::DecodeStepHeader>() } else { 0 }
}

impl StepTableBytes {
    pub fn new(rows: usize, decode: bool, pages: usize, pool_pages: usize, ple_rows: usize) -> anyhow::Result<Self> {
        use anyhow::Context;
        let mul = |a: usize, b: usize| a.checked_mul(b).context("Qwen host table size overflow");
        let table_rows = if decode { rows } else { 1 };
        Ok(Self { positions: mul(rows, 8)?, rope_positions: mul(rows, 12)?,
            block_rope_positions: mul(rows, 12)?, kv_slots: mul(rows, 8)?,
            slots: mul(rows, 4)?, seq_first: mul(rows, 4)?, pool_slots: mul(rows, 8)?,
            cache_lengths: mul(rows, 4)?.max(index_metadata_minimum(decode)), page_table: mul(mul(table_rows, pages)?, 4)?,
            pool_table: mul(mul(table_rows, pool_pages)?, 4)?, ids: mul(rows, 4)?,
            ple_ids: mul(mul(rows, ple_rows)?, 8)? })
    }


}


#[cfg(test)]
mod kv_record_tests {

    #[test]
    fn retained_source_schedule_covers_units_and_live_verify_rows() -> anyhow::Result<()> {
        use super::{upload_shape, mtp_upload_shape, VERIFY_ROWS};
        use crate::shared::token_table::{UploadCursor, UploadShape};
        let plain = upload_shape(4096, false, 16384, 4096, 16, 48, 3, true, false, false, false)?;
        assert_eq!(plain.bytes, 143_572_992);
        assert_eq!(plain.capacity_bytes()?, 143_638_512);
        assert_eq!(plain, upload_shape(4096, false, 16384, 4096, 16, 48, 3, true, true, false, false)?,
            "separate MTP workspace must not duplicate source charges on target");
        let one = upload_shape(4096, false, 16384, 4096, 16, 48, 1, true, false, false, false)?;
        assert_eq!(plain.bytes, 3 * one.bytes, "diagnostic wave1 still uses per-hook tables");
        let decode = upload_shape(VERIFY_ROWS, true, 16384, 4096, 16, 48, 0, true, true, false, true)?;
        let mut cursor = UploadCursor::new(decode)?;
        let planes = |rows: usize| [rows * 8, rows * 12, rows * 12, rows * 8, rows * 4,
            rows * 4, rows * 8, rows * 4, rows * 16384 * 4, rows * 4096 * 4];
        for bytes in planes(VERIFY_ROWS).into_iter().chain([VERIFY_ROWS * 4]) {
            assert!(cursor.reserve(bytes)?.is_some());
        }
        // Most fragmented legal pending/chain schedule: one live row per call.
        for _ in 0..2 * VERIFY_ROWS {
            for bytes in planes(1).into_iter().chain([4, 4]) {
                assert!(cursor.reserve(bytes)?.is_some());
            }
        }
        assert!(cursor.reserve(planes(VERIFY_ROWS)[8])?.is_some());
        assert!(cursor.reserve(planes(VERIFY_ROWS)[9])?.is_some());
        assert!(cursor.reserve(16)?.is_none(), "decode plus next packed upload saturates the fence count");
        let mut expected = UploadShape::default();
        let mut prefill_planes = planes(4096);
        prefill_planes[8] = 16384 * 4;
        prefill_planes[9] = 4096 * 4;
        expected.append(&prefill_planes, 3)?;
        expected.append(&[4096 * 4, 4096 * 4], 3)?;
        expected.fragment(12, (4096 - 1) * 3)?;
        assert_eq!(mtp_upload_shape(4096, 16384, 4096, 3)?, expected);
        Ok(())
    }

    #[test]
    fn packed_mtp_sources_cover_all_members_without_gpu_progress() -> anyhow::Result<()> {
        use super::{mtp_upload_shape, upload_shape};
        use crate::shared::token_table::UploadCursor;
        let rows = 64;
        let waves = 3;
        let planes = |n: usize, pages: usize, pools: usize| [n * 8, n * 12, n * 12,
            n * 8, n * 4, n * 4, n * 8, n * 4, pages * 4, pools * 4, n * 4, n * 4];
        let mut cursor = UploadCursor::new(mtp_upload_shape(rows, rows, rows, waves)?)?;
        for _ in 0..waves {
            // One-row members have independent, disjoint page lists. None of
            // their twelve source fences may be recycled before completion.
            for _ in 0..rows {
                for bytes in planes(1, 1, 1) { assert!(cursor.reserve(bytes)?.is_some()); }
            }
        }
        assert!(cursor.reserve(16)?.is_none());
        let mut local = UploadCursor::new(upload_shape(rows, false, rows, rows, 0, 48, 0, false, true, false, false)?)?;
        for bytes in planes(rows, rows, rows).into_iter().take(10).chain([rows * 4]) {
            assert!(local.reserve(bytes)?.is_some());
        }
        for _ in 0..rows {
            for bytes in planes(1, 1, 1) { assert!(local.reserve(bytes)?.is_some()); }
        }
        assert!(local.reserve(16)?.is_none());
        assert!(mtp_upload_shape(2, 1, 1, usize::MAX).is_err());
        Ok(())
    }

    #[test]
    fn planar_records_keep_inline_scales_and_vector_alignment() {
        for (heads, dim, fp8_bytes) in [(2, 192, 400), (4, 192, 784), (2, 256, 528)] {
            assert_eq!(cuteafd_core::GqaPlaneKvLayout::Bf16.plane_record_bytes(heads, dim), heads * dim * 2);
            assert_eq!(cuteafd_core::GqaPlaneKvLayout::Fp8.plane_record_bytes(heads, dim), fp8_bytes);
            assert_eq!(fp8_bytes % 16, 0);
            assert!(fp8_bytes >= heads * (dim + 4));
            assert!(fp8_bytes < heads * (dim + 4) + 16);
        }
    }
}


#[cfg(test)]
mod native_record_tests {
    use super::*;
    use cuteafd_core::GqaRowServingLayout as Layout;

    #[test]
    fn bad_tag_route_or_capacity_is_never_a_valid_sparse_qwen_record() -> anyhow::Result<()> {
        let manifest: serde_json::Value = serde_json::from_str(include_str!(
            "../../../tests/fixtures/qwen4_integer_records.json"))?;
        let entries = manifest["programs"].as_array().unwrap();
        let check = |name: &str, raw: &serde_json::Value| {
            let message = cuteafd_ffi::qwen4::validate_record_entry(name, raw).unwrap_err().to_string();
            assert!(message.contains(name), "{message}");
        };
        let writer = &entries[0];
        let reader = &entries[1];
        for (raw, names) in [
            (writer, &["qwen4_attn_post_kv_new", "qwen4_attn_post_kv_i8_i4_m32"][..]),
            (reader, &["qwen4_sparse_gqa_kv_new_m64", "qwen4_sparse_gqa_kv_i8_i4",
                "qwen4_sparse_gqa_kv_i8_i4_mbogus", "qwen4_sparse_gqa_kv_i8_i4_m064",
                "qwen4_sparse_gqa_kv_i8_i4_m32", "qwen4_sparse_gqa_kv_i8_i4_m256"][..]),
        ] {
            for name in names {
                assert!(cuteafd_ffi::qwen4::integer_record_name(name).unwrap_err().to_string().contains(name));
                check(name, raw);
                let mut extra = raw.clone();
                extra["name"] = (*name).into();
                let mut corrupt = manifest.clone();
                corrupt["programs"].as_array_mut().unwrap().push(extra);
                let error = validate_integer_target_records(Some(&corrupt), Layout::I8I4, 64).unwrap_err();
                assert!(error.to_string().contains(name), "{error}");
            }
            let name = raw["name"].as_str().unwrap();
            for field in ["capacity_rows", "max_rows", "params", "params_format", "geometry_format",
                "geometry_route", "params_route"] {
                let mut changed = raw.clone();
                match field {
                    "capacity_rows" => changed["capacity_rows"] = 32.into(),
                    "max_rows" => changed["geometry"]["max_rows"] = 32.into(),
                    "params" => changed["params"]["max_rows"] = 32.into(),
                    "params_format" => changed["params"]["kv_format"] = "i4".into(),
                    "geometry_format" => changed["geometry"]["kv_format"] = "i4".into(),
                    "geometry_route" => changed["geometry"]["route"] = "prefill".into(),
                    _ => changed["params"]["route"] = "prefill".into(),
                }
                check(name, &changed);
            }
        }
        let mut too_small = writer.clone();
        for key in ["geometry", "params"] { too_small[key]["max_rows"] = 256.into(); }
        too_small["capacity_rows"] = 256.into();
        check(writer["name"].as_str().unwrap(), &too_small);
        let mut wrong_prefill = entries.iter().find(|entry| entry["geometry"]["route"] == "prefill").unwrap().clone();
        wrong_prefill["geometry"]["route"] = "decode".into();
        wrong_prefill["params"]["route"] = "decode".into();
        check(wrong_prefill["name"].as_str().unwrap(), &wrong_prefill);
        for name in ["qwen4_attn_post", "qwen4_sparse_gqa_m64", "qwen4_attn_post_kv_fp8",
            "qwen4_sparse_gqa_kv_fp8_m4096", "qwen4_sparse_gqa_kv_fp8_m32", "qwen35_attn_post_kv_other"] {
            assert!(cuteafd_ffi::qwen4::integer_record_name(name)?.is_none(), "{name}");
        }
        Ok(())
    }

    #[test]
    fn sparse_integer_target_uses_real_compiler_pages_and_required_capacities() -> anyhow::Result<()> {
        let manifest: serde_json::Value = serde_json::from_str(include_str!(
            "../../../tests/fixtures/qwen4_integer_records.json"))?;
        let validate = |m: &serde_json::Value, rows| validate_integer_target_records(Some(m), Layout::I8I4, rows);
        for rows in [64, 128] { validate(&manifest, rows)?; }
        let entries = manifest["programs"].as_array().unwrap();
        for (index, entry) in entries.iter().enumerate() {
            let name = entry["name"].as_str().unwrap();
            let mut missing = manifest.clone();
            missing["programs"].as_array_mut().unwrap().remove(index);
            assert_eq!(validate(&missing, 64).is_ok(), name.ends_with("_m128"));
            assert_eq!(validate(&missing, 128).is_ok(), name.ends_with("_m64"));
            let cache = entry["pointers"].as_array().unwrap().iter().position(|p| p["name"] == "kv_cache").unwrap();
            let mut corrupt = manifest.clone();
            corrupt["programs"][index]["pointers"][cache]["shape"] = "[record_slots,816]".into();
            assert!(validate(&corrupt, 64).unwrap_err().to_string().contains(name));
        }
        validate_integer_target_records(None, Layout::Fp8, 128)?;
        Ok(())
    }
}

#[cfg(test)]
mod live_record_tests {
    use super::*;
    use cuteafd_core::{GqaRowServingLayout, PhysicalKvLayout};

    #[test]
    fn live_record_selection_keeps_the_exact_kv_layout() {
        for &layout in GqaRowServingLayout::ALL {
            for op in [format!("attn_post{}", layout.program_suffix()),
                format!("sparse_gqa{}_m64", layout.program_suffix()),
                format!("sparse_gqa{}_m128", layout.program_suffix())] {
                let exact = format!("qwen4_{op}");
                let live = format!("{exact}_live");
                assert_eq!(kv_record_program(&exact), Some(layout));
                assert_eq!(kv_record_program(&live), Some(layout));
                for &candidate in GqaRowServingLayout::ALL {
                    assert_eq!(selected_program(&live, candidate, true), candidate == layout);
                    assert!(!selected_program(&live, candidate, false));
                    assert_eq!(selected_program(&exact, candidate, false), candidate == layout);
                }
            }
        }
    }
}
