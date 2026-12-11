//! Shared Hy4 family daemon primitives (`hy4` and `hy4_flash`).
//!
//! Lifts the genuinely identical compact-core native linear owner, absorbed
//! KV-B / dense weight loading helpers, router program contract validation,
//! and golden scoring helpers so `hy4` and `hy4_flash` share one implementation
//! without copy-paste.

use crate::shared::token_io::DeviceLogits;
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::programs::{Program, ProgramSpec, Programs};
use cuteafd_loader::families::hy4_records::RecordPrograms;

pub(crate) mod bms;
pub(crate) mod golden;
pub(crate) mod live;
pub(crate) mod native;
pub(crate) mod weights;

/// Tokens a launch serves: each of the `context_ranks` ranks a ContextSplit launch spreads the
/// context over holds `max_pages` parity pages; any other placement keeps it on one rank (#483).
pub(crate) fn served_context_tokens(max_pages: usize, context_ranks: usize) -> usize {
    max_pages * context_ranks * cuteafd_loader::families::hy4_common::PAGE_ROWS
}

/// The served context fits the checkpoint and the engine's [`served_context_tokens`].
pub(crate) fn ensure_served_context(context: usize, max_position: usize, capacity: usize) -> Result<()> {
    ensure!(
        context > 0 && context <= max_position && context <= capacity,
        "Hy4 served context {context} outside admitted pool/checkpoint (capacity {capacity}, checkpoint {max_position})"
    );
    Ok(())
}

/// Loads one of the launch's KV programs, after checking that it was compiled for the record the
/// launch stores there: a program for another record would read these bytes as its own.
pub(crate) fn record_program<'a>(
    programs: &'a Programs<'a>,
    records: &RecordPrograms,
    name: &str,
    pointers: &[&str],
) -> Result<Program<'a>> {
    let layout = records
        .get(name)
        .with_context(|| format!("{name} is not one of this launch's KV programs"))?;
    let spec = programs
        .spec(name)
        .with_context(|| format!("this build has no program for {} KV records", layout.label()))?;
    layout.require_program_record(name, &spec.geometry)?;
    programs.program(name, pointers)
}

/// Expected low-row skinny GEMV threshold shared with GLM (`dsv4_ffn.ROUTER_SKINNY_MAX_ROWS`).
pub(crate) const ROUTER_SKINNY_MAX_ROWS: u64 = 64;
/// Wide decode skinny GEMV ceiling for `*_router_m128` exports.
pub(crate) const ROUTER_WIDE_SKINNY_MAX_ROWS: u64 = 128;

/// Explicit execution phase for decode/verify vs prefill kernel dispatch.
/// Never infer phase from `rows <= 64` or `capacity == 64`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StepPhase {
    Decode,
    Prefill,
}

impl StepPhase {
    pub(crate) const fn from_decode(decode: bool) -> Self {
        if decode { Self::Decode } else { Self::Prefill }
    }
}

/// Build the ordered `(src_row_off, dst_row_off, count)` tile schedule for `total_rows`
/// projected in `<= tile_rows` (`HEAD_TILE_ROWS = 64`) chunks.
///
/// - When `retain_contiguous` is true (decode/verify/score), each tile writes into its own
///   disjoint destination slice `dst_row_off = src_row_off` inside rank 0's `head_logits_f32`
///   backing (`head_logits_rows(decode_rows)` rows), so all tiles remain live contiguously.
/// - When `retain_contiguous` is false (streaming prefill scoring / golden spans), each tile
///   reuses `dst_row_off = 0` and is consumed by the callback before the next tile runs.
pub(crate) fn head_tile_plan(
    total_rows: usize,
    tile_rows: usize,
    retain_contiguous: bool,
) -> Result<Vec<(usize, usize, usize)>> {
    ensure!(tile_rows > 0, "Hy4 head tile width must be positive");
    let mut plan = Vec::with_capacity(total_rows.div_ceil(tile_rows));
    for src_off in (0..total_rows).step_by(tile_rows) {
        let count = (total_rows - src_off).min(tile_rows);
        let dst_off = if retain_contiguous { src_off } else { 0 };
        plan.push((src_off, dst_off, count));
    }
    Ok(plan)
}

/// Fail-closed collector joining multi-tile `DeviceLogits` slices produced into a single
/// contiguous device backing (`head_logits_f32`) in exact row order `0..total_rows`.
///
/// Refuses silent tile overwrites (e.g. a second tile reusing offset 0), gaps, misordered
/// callbacks, mismatched vocabulary/stride/stream metadata, or truncated final row counts.
#[derive(Default)]
pub(crate) struct ContiguousLogits {
    accumulated: Option<DeviceLogits>,
}

impl ContiguousLogits {
    pub(crate) fn push(&mut self, row_off: usize, tile: DeviceLogits) -> Result<()> {
        ensure!(
            tile.rows > 0 && tile.vocab > 0 && tile.stride >= tile.vocab && tile.greedy.is_none(),
            "Hy4 logits tile has invalid extent or unexpected greedy payload (rows={}, vocab={}, stride={})",
            tile.rows,
            tile.vocab,
            tile.stride
        );
        match &mut self.accumulated {
            None => {
                ensure!(
                    row_off == 0,
                    "Hy4 first contiguous logits tile started at row {row_off}, expected 0"
                );
                self.accumulated = Some(tile);
            }
            Some(acc) => {
                ensure!(
                    row_off == acc.rows,
                    "Hy4 logits tile row offset {row_off} breaks contiguity at accumulated rows {}",
                    acc.rows
                );
                ensure!(
                    tile.vocab == acc.vocab
                        && tile.stride == acc.stride
                        && tile.stream == acc.stream,
                    "Hy4 logits tile metadata mismatch across tiles"
                );
                let byte_offset = acc
                    .rows
                    .checked_mul(acc.stride)
                    .and_then(|elems| elems.checked_mul(std::mem::size_of::<f32>()))
                    .context("Hy4 contiguous logits byte offset overflow")?;
                let expected_ptr = acc.ptr.wrapping_byte_add(byte_offset);
                ensure!(
                    tile.ptr == expected_ptr,
                    "Hy4 logits tile pointer {:p} is not contiguous with backing {:p} + {byte_offset} B (possible tile overwrite)",
                    tile.ptr,
                    acc.ptr
                );
                acc.rows = acc
                    .rows
                    .checked_add(tile.rows)
                    .context("Hy4 contiguous logits row count overflow")?;
            }
        }
        Ok(())
    }

    pub(crate) fn finish(self, expected_rows: usize) -> Result<DeviceLogits> {
        ensure!(expected_rows > 0, "Hy4 contiguous logits requires positive row count");
        let logits = self
            .accumulated
            .context("Hy4 decode produced no logits tiles")?;
        ensure!(
            logits.rows == expected_rows,
            "Hy4 decode produced {} logits rows, expected {expected_rows}",
            logits.rows
        );
        Ok(logits)
    }
}

/// Validate that a loaded Hy4 / Hy4-flash router program is the shared
/// skinny-GEMV (<= `cap` rows, row-invariant) / TMA-MMA (> `cap` rows) FP32 scores
/// program and not a stale `Bf16PrefillKernel` (`skinny_rows=0`) export.
pub(crate) fn validate_router_spec_with_cap(spec: &ProgramSpec, hidden: u64, experts: u64, cap: u64) -> Result<()> {
    let g = &spec.geometry;
    ensure!(
        g["hidden"].as_u64() == Some(hidden) && g["experts"].as_u64() == Some(experts),
        "{} router geometry {:?} does not match expected hidden={hidden} experts={experts}",
        spec.name,
        g
    );
    ensure!(
        g["skinny_max_rows"].as_u64() == Some(cap)
            && g["exact_row_cap"].as_u64() == Some(cap),
        "{} must publish skinny_max_rows={cap} and exact_row_cap={cap}, got {:?}",
        spec.name,
        g
    );
    Ok(())
}

/// Validate that a loaded Hy4 / Hy4-flash router program is the shared
/// skinny-GEMV (<= 64 rows, row-invariant) / TMA-MMA (> 64 rows) FP32 scores
/// program and not a stale `Bf16PrefillKernel` (`skinny_rows=0`) export.
pub(crate) fn validate_router_spec(spec: &ProgramSpec, hidden: u64, experts: u64) -> Result<()> {
    validate_router_spec_with_cap(spec, hidden, experts, ROUTER_SKINNY_MAX_ROWS)
}

#[cfg(test)]
mod tests {
    #[test]
    fn served_context_counts_every_context_split_rank() {
        let p = 2048;
        // ContextSplit over 2 ranks at max_pages = P serves 2*P*64 tokens.
        let split = super::served_context_tokens(p, 2);
        assert_eq!(split, 2 * p * 64);
        assert!(super::ensure_served_context(split, 1 << 20, split).is_ok());
        assert!(super::ensure_served_context(split + 1, 1 << 20, split).is_err());
        // Layers or one rank: unchanged at P*64.
        let single = super::served_context_tokens(p, 1);
        assert_eq!(single, p * 64);
        assert!(super::ensure_served_context(single, 1 << 20, single).is_ok());
        assert!(super::ensure_served_context(single + 1, 1 << 20, single).is_err());
        // The checkpoint bound and an empty context still refuse.
        assert!(super::ensure_served_context(0, 1 << 20, split).is_err());
        assert!(super::ensure_served_context(split, split - 1, split).is_err());
    }

    use super::*;
    use serde_json::json;
    use std::collections::HashMap;

    fn spec(name: &str, geometry: serde_json::Value) -> ProgramSpec {
        ProgramSpec {
            name: name.into(),
            pointers: vec!["x".into(), "w".into(), "logits".into()],
            scalar_kinds: vec![0],
            scratch: HashMap::new(),
            capacity_rows: 4096,
            geometry,
        }
    }

    #[test]
    fn validate_router_spec_accepts_skinny_router_for_hy4_and_hy4_flash() {
        let hy4 = spec(
            "hy4_router",
            json!({"hidden": 6144, "experts": 256, "skinny_max_rows": 64, "exact_row_cap": 64}),
        );
        validate_router_spec(&hy4, 6144, 256).unwrap();

        let hy4f = spec(
            "hy4f_router",
            json!({"hidden": 3072, "experts": 512, "skinny_max_rows": 64, "exact_row_cap": 64}),
        );
        validate_router_spec(&hy4f, 3072, 512).unwrap();
    }

    #[test]
    fn validate_router_spec_rejects_bf16_prefill_or_mismatched_geometry() {
        let stale = spec(
            "hy4_router",
            json!({"width": 6144, "outputs": 256, "output_dtype": "torch.float32", "skinny_rows": 0, "exact_row_cap": 2147483647}),
        );
        assert!(validate_router_spec(&stale, 6144, 256).is_err());

        let wrong_cap = spec(
            "hy4_router",
            json!({"hidden": 6144, "experts": 256, "skinny_max_rows": 0, "exact_row_cap": 2147483647}),
        );
        assert!(validate_router_spec(&wrong_cap, 6144, 256).is_err());

        let wrong_shape = spec(
            "hy4f_router",
            json!({"hidden": 6144, "experts": 256, "skinny_max_rows": 64, "exact_row_cap": 64}),
        );
        assert!(validate_router_spec(&wrong_shape, 3072, 512).is_err());
    }

    #[test]
    fn head_tile_plan_separates_contiguous_decode_from_streaming_suffix() -> Result<()> {
        assert_eq!(head_tile_plan(1, 64, true)?, vec![(0, 0, 1)]);
        assert_eq!(head_tile_plan(64, 64, true)?, vec![(0, 0, 64)]);
        assert_eq!(head_tile_plan(65, 64, true)?, vec![(0, 0, 64), (64, 64, 1)]);
        assert_eq!(head_tile_plan(128, 64, true)?, vec![(0, 0, 64), (64, 64, 64)]);
        // Streaming prefill scoring reuses destination row 0 for each tile.
        assert_eq!(head_tile_plan(65, 64, false)?, vec![(0, 0, 64), (64, 0, 1)]);
        assert_eq!(head_tile_plan(128, 64, false)?, vec![(0, 0, 64), (64, 0, 64)]);
        assert_eq!(head_tile_plan(0, 64, true)?, vec![]);
        assert!(head_tile_plan(64, 0, true).is_err());
        Ok(())
    }

    #[test]
    fn contiguous_logits_retains_ordered_multi_tile_rows_for_65_and_128() -> Result<()> {
        let vocab = 16usize;
        let stream = std::ptr::null_mut();
        for total_rows in [1usize, 64, 65, 97, 128] {
            let mut backing = vec![-1.0f32; total_rows * vocab];
            let base_ptr = backing.as_mut_ptr();
            let mut acc = ContiguousLogits::default();
            for (src_off, dst_off, count) in head_tile_plan(total_rows, 64, true)? {
                assert_eq!(src_off, dst_off);
                for local_row in 0..count {
                    let row = src_off + local_row;
                    for col in 0..vocab {
                        backing[(dst_off + local_row) * vocab + col] = (row * 1000 + col) as f32;
                    }
                }
                let tile = DeviceLogits {
                    ptr: base_ptr.wrapping_add(dst_off * vocab).cast(),
                    rows: count,
                    vocab,
                    stride: vocab,
                    stream,
                    greedy: None,
                };
                acc.push(src_off, tile)?;
            }
            let merged = acc.finish(total_rows)?;
            assert_eq!(merged.ptr, base_ptr.cast());
            assert_eq!(merged.rows, total_rows);
            assert_eq!(merged.vocab, vocab);
            assert_eq!(merged.stride, vocab);
            // Read back EVERY row across ALL tiles via merged.ptr to verify exact order and zero truncation.
            let out = unsafe { std::slice::from_raw_parts(merged.ptr.cast::<f32>(), merged.rows * merged.stride) };
            for row in 0..total_rows {
                for col in 0..vocab {
                    assert_eq!(
                        out[row * vocab + col],
                        (row * 1000 + col) as f32,
                        "row {row} col {col} corrupted at total_rows={total_rows}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn contiguous_logits_rejects_overwrite_gap_order_and_truncation() {
        let vocab = 8usize;
        let mut backing = vec![0.0f32; 128 * vocab];
        let base_ptr = backing.as_mut_ptr();
        let make = |dst_off: usize, rows: usize| DeviceLogits {
            ptr: base_ptr.wrapping_add(dst_off * vocab).cast(),
            rows,
            vocab,
            stride: vocab,
            stream: std::ptr::null_mut(),
            greedy: None,
        };

        // 1. Rejects silent offset-0 overwrite (the old 64-row overwrite bug).
        let mut overwrite = ContiguousLogits::default();
        overwrite.push(0, make(0, 64)).unwrap();
        assert!(overwrite.push(64, make(0, 1)).is_err());

        // 2. Rejects non-contiguous pointer gap.
        let mut gap = ContiguousLogits::default();
        gap.push(0, make(0, 64)).unwrap();
        assert!(gap.push(64, make(65, 1)).is_err());

        // 3. Rejects out-of-order row_off or non-zero first row_off.
        let mut bad_start = ContiguousLogits::default();
        assert!(bad_start.push(64, make(64, 1)).is_err());
        let mut bad_order = ContiguousLogits::default();
        bad_order.push(0, make(0, 64)).unwrap();
        assert!(bad_order.push(63, make(64, 1)).is_err());

        // 4. Rejects truncated final row count and empty accumulation.
        let mut truncated = ContiguousLogits::default();
        truncated.push(0, make(0, 64)).unwrap();
        assert!(truncated.finish(65).is_err());
        assert!(ContiguousLogits::default().finish(1).is_err());

        // 5. Rejects mismatched vocab / stride / stream / greedy.
        let mut bad_meta = ContiguousLogits::default();
        bad_meta.push(0, make(0, 64)).unwrap();
        let mut wrong_vocab = make(64, 1);
        wrong_vocab.vocab = vocab + 1;
        assert!(bad_meta.push(64, wrong_vocab).is_err());
        let mut wrong_stream = make(64, 1);
        wrong_stream.stream = std::ptr::dangling_mut();
        assert!(bad_meta.push(64, wrong_stream).is_err());
        let mut has_greedy = make(0, 64);
        has_greedy.greedy = Some((std::ptr::dangling(), std::ptr::dangling()));
        assert!(ContiguousLogits::default().push(0, has_greedy).is_err());
    }
}

#[cfg(test)]
mod record_tests {
    use super::*;
    use cuteafd_core::{MlaKvLayout, PhysicalKvLayout};
    use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
    use serde_json::json;

    const GATHER: [&str; 3] = ["pool", "table", "staging"];

    /// Loads `name` through the real table after the fixture library exports `geometry` for it.
    fn load(name: &str, geometry: serde_json::Value, records: &RecordPrograms) -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let pointers = GATHER.map(|name| json!({"name": name}));
        let entry = json!({"name": "hy4_draft_gather_i8", "pointers": pointers, "scalars": [], "geometry": geometry,
            "capacity_rows": 64, "scratch_bytes_at_capacity": {}});
        fixture.register_programs(&library, &[entry.clone()])?;
        let path = fixture.directory().join("PROGRAMS.json");
        std::fs::write(&path, serde_json::to_vec(&json!({"programs": [entry]}))?)?;
        let programs = library.programs()?.with_manifest(&path)?;
        record_program(&programs, records, name, &GATHER).map(|_| ())
    }

    /// Planning accepts a manifest exactly when the daemon's own table accepts the program on both
    /// card classes. The fixture has one SM, so a load itself uses the 170-SM plan.
    #[test]
    fn planning_and_the_daemon_agree_on_card_plans() {
        let name = "hy4_draft_gather_i8";
        let layout = MlaKvLayout::I8;
        let geometry = |layout: MlaKvLayout| json!({"row_bytes": layout.record_bytes()});
        let (right, wrong) = (geometry(layout), geometry(MlaKvLayout::I4));
        let plan = |sms: u32, geometry: &serde_json::Value| json!({"sm_count": sms, "scratch_bytes_at_capacity": {}, "geometry": geometry});
        let both = |first, second| json!([plan(170, first), plan(188, second)]);
        let none = json!({});
        let cases = [
            (Some(both(&right, &right)), right.clone(), true), (Some(both(&right, &right)), none.clone(), true),
            (Some(both(&wrong, &right)), right.clone(), false), (Some(both(&right, &wrong)), right.clone(), false),
            (Some(both(&none, &right)), right.clone(), false), (Some(both(&right, &none)), right.clone(), false),
            (Some(json!(null)), right.clone(), false), (Some(json!({})), right.clone(), false), (Some(json!([])), right.clone(), false),
            (Some(json!([plan(170, &right)])), right.clone(), false), (None, right.clone(), true), (None, wrong.clone(), false),
        ];
        let records = RecordPrograms::from([(name.to_owned(), layout)]);
        for (plans, own, accepted) in cases {
            let mut entry = json!({"name": name, "pointers": GATHER.map(|name| json!({"name": name})), "scalars": [],
                "geometry": own, "capacity_rows": 64, "scratch_bytes_at_capacity": {}});
            if let Some(plans) = &plans { entry["card_plans"] = plans.clone(); }
            let manifest = json!({"programs": [entry.clone()]});
            let planned = cuteafd_core::check_installed_programs(&manifest, &records) == Default::default();
            let fixture = Fixture::build_for_tests().unwrap();
            let library = fixture.load().unwrap();
            fixture.register_programs(&library, &[entry]).unwrap();
            let path = fixture.directory().join("PROGRAMS.json");
            std::fs::write(&path, manifest.to_string()).unwrap();
            let daemon = |sms: usize| -> Result<()> {
                let programs = library.programs()?.with_manifest_for_sms(&path, sms)?;
                layout.require_program_record(name, &programs.spec_for_sms(name, sms)?.geometry)?;
                if sms == 170 { record_program(&programs, &records, name, &GATHER)?; }
                Ok(())
            };
            let started = [170, 188].map(daemon).into_iter().all(|result| result.is_ok());
            assert_eq!((planned, started), (accepted, accepted), "{plans:?} with {own}");
        }
    }

    #[test]
    fn a_kv_program_loads_only_for_the_record_it_was_compiled_for() {
        let name = "hy4_draft_gather_i8";
        let bytes = |layout: MlaKvLayout| json!({"row_bytes": layout.record_bytes(), "page_bytes": layout.record_bytes()});
        let records = RecordPrograms::from([(name.to_owned(), MlaKvLayout::I8)]);
        load(name, bytes(MlaKvLayout::I8), &records).unwrap();
        // The right name compiled for another record, BF16 and FP8 included.
        for &layout in MlaKvLayout::ALL.iter().filter(|layout| **layout != MlaKvLayout::I8) {
            let error = format!("{:#}", load(name, bytes(layout), &records).unwrap_err());
            assert!(error.contains(name) && error.contains("was compiled for"), "{layout:?}: {error}");
        }
        let error = format!("{:#}", load(name, json!({"page_bytes": 672}), &records).unwrap_err());
        assert!(error.contains("does not say which KV record"), "{error}");
        // A program the launch did not list, and one this build does not have.
        let error = format!("{:#}", load(name, bytes(MlaKvLayout::I8), &RecordPrograms::new()).unwrap_err());
        assert!(error.contains("not one of this launch's KV programs"), "{error}");
        let absent = RecordPrograms::from([("hy4_draft_gather_i4".to_owned(), MlaKvLayout::I4)]);
        let error = format!("{:#}", load("hy4_draft_gather_i4", bytes(MlaKvLayout::I8), &absent).unwrap_err());
        assert!(error.contains("this build has no program for i4 KV records"), "{error}");
    }
}
