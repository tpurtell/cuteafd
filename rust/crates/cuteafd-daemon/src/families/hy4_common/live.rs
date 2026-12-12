//! Hy4 / Hy4-flash zero-waste `*d_live_rows` bucketed decode graphs (#300, #648): the
//! families' use of the shared `--decode-graph-buckets` switch (`shared::decode_graph`),
//! the rung ladder and graph key rows, and the per-rank live program set every bucketed
//! section launches through.
//!
//! Bucketed: the rank-local decode/verify sections (`hy4::graphs::Section`,
//! `hy4_flash::graphs::Section`). A section graph captured at rung `B` replays for every
//! live count `1..=B`. Inside capture every AOT program launches its `{name}_live` twin,
//! the native trellis / FP8 projections their #309 live routes and the router its
//! `cuteafd_router_select_live` form, all at `B` rows with the wave's `DecodeStepHeader`
//! (uploaded with the wave metadata on the rank stream before every replay) as
//! `live_rows_ptr`. Local EXL3 experts, host joins (DSA top-k outside `DsaSpark`, TP2
//! peer/context exchanges, Spark expert exchange), the head and DFly2 stay at the host
//! live count outside the bucketed graphs: the shared
//! [`BucketedTailCapturePolicy::ExactRowOutsideGraph`] rule.
//!
//! Contract (sparkinfer `b12x/_lib/live_rows.py`): the live count bounds early exit, row
//! skips and masked stores only; the bucket picks every route. Every route edge therefore
//! sits on a ladder rung (checked by the registered thresholds), so an exact-row replay and
//! a bucketed replay agree bit for bit.
use crate::shared::decode_graph::{
    check_bucket_thresholds, resolve_decode_graph_buckets_with_preflight, zero_waste_row_bucket,
    zero_waste_row_buckets, BucketReason, BucketedTailCapturePolicy, DecodeGraphBuckets, DecodeGraphState,
    LiveDecodeRequirements, ProjectionThreshold,
};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::programs::{Program, Programs, Scalar};
use cuteafd_ffi::{DecodeStepHeader, DecodeStepHeaderDeviceRef, LiveDecodeAbiSymbol};
use std::{cell::Cell, collections::HashMap, ffi::c_void};

/// Whether Hy4 and Hy4-flash bucketed decode graphs have cleared bitwise `spec == decode`,
/// on == off and the matched card bar. Until then `auto` keeps exact-row graphs without
/// probing; `on` captures buckets or fails closed.
pub(crate) const QUALIFIED: bool = false;

/// Hy4 MLA/DSA/SWA decode programs and the non-fused trellis live twins stop at 64 rows;
/// wider decode/verify rows keep exact-row graphs.
pub(crate) const LIVE_MAX_ROWS: usize = 64;

/// Head, greedy and DFly2 stay outside the bucketed graphs at exact rows.
pub(crate) const TAIL_CAPTURE_POLICY: BucketedTailCapturePolicy = BucketedTailCapturePolicy::ExactRowOutsideGraph;

/// Device bytes of the per-wave step header plane (the 16-byte `DecodeStepHeader`,
/// padded to the staging granularity).
pub(crate) const HEADER_BYTES: usize = 256;

/// Native C ABI symbols the bucketed sections dispatch: the router selector, the live
/// row copy (router logits) and the residual adds and narrows of the deferred FFN finish.
pub(crate) const LIVE_ABI: [LiveDecodeAbiSymbol; 4] = [
    LiveDecodeAbiSymbol::RouterSelect,
    LiveDecodeAbiSymbol::CopyRows,
    LiveDecodeAbiSymbol::AddTp2Shared,
    LiveDecodeAbiSymbol::LoadNarrowF32Bf16,
];

/// The shared live ABI symbols this library lacks. `f32_add` is the rank's bound F32
/// residual add (the TP2 reduce), whose live entry point has no `LiveDecodeAbiSymbol`.
pub(crate) fn missing_abi(library: &cuteafd_ffi::NativeLibrary, f32_add: &cuteafd_ffi::F32Add<'_>) -> Vec<String> {
    let mut missing: Vec<String> =
        library.missing_live_decode_abi(LIVE_ABI).into_iter().map(str::to_owned).collect();
    if !f32_add.has_live() {
        missing.push("cuteafd_cuda_residual_add_f32_live_async".into());
    }
    missing
}

/// The mode Hy4 resolves: `auto` on an unqualified build stays exact-row.
pub(crate) fn effective_mode(requested: DecodeGraphBuckets, qualified: bool) -> DecodeGraphBuckets {
    match requested {
        DecodeGraphBuckets::Auto if !qualified => DecodeGraphBuckets::Off,
        mode => mode,
    }
}

/// The rungs a lane admitted to `max_rows` captures: the shared rungs below `max_rows`,
/// then `max_rows` itself, where `zero_waste_row_bucket` clamps.
pub(crate) fn ladder(max_rows: usize) -> Vec<usize> {
    debug_assert!(max_rows > 0);
    let mut rungs: Vec<usize> =
        zero_waste_row_buckets(max_rows).iter().copied().filter(|&rung| rung < max_rows).collect();
    rungs.push(max_rows);
    rungs
}

/// The one key function: the row count a section graph is keyed, captured, looked up and
/// replayed at for `rows` live rows. `bucketed` is the decode width when buckets are
/// active; exact rows when off, at zero rows or above the width.
pub(crate) fn graph_rows(bucketed: Option<usize>, rows: usize) -> usize {
    match bucketed {
        Some(max) if rows > 0 && rows <= max => zero_waste_row_bucket(rows, max),
        _ => rows,
    }
}

/// The step header a bucketed batch uploads for `rows` live rows, or `None` when the step
/// is wider than the decode width (it keeps exact-row keys).
pub(crate) fn header(bucketed: Option<usize>, rows: usize, spec: bool) -> Result<Option<DecodeStepHeader>> {
    match bucketed {
        Some(max) if rows > 0 && rows <= max => {
            Ok(Some(DecodeStepHeader::new(rows, zero_waste_row_bucket(rows, max), spec)?))
        }
        _ => Ok(None),
    }
}

/// Row-count route edges a compiled program declares in its geometry below `max_rows`:
/// an explicit skinny crossover, an exact-row cap, a decode-route width and row-tiled
/// breakpoints.
pub(crate) fn program_edges(geometry: &serde_json::Value, max_rows: usize) -> Vec<usize> {
    let as_rows = |value: &serde_json::Value| value.as_u64().and_then(|n| usize::try_from(n).ok());
    let mut edges = Vec::new();
    for key in ["skinny_rows", "skinny_max_rows", "exact_row_cap", "decode_rows"] {
        if let Some(rows) = geometry.get(key).and_then(as_rows) {
            edges.push(rows);
        }
    }
    for key in ["tiles_by_rows", "decode_route_thresholds"] {
        for entry in geometry.get(key).and_then(|v| v.as_array()).into_iter().flatten() {
            let rows = entry.as_array().and_then(|pair| pair.first()).map_or_else(|| as_rows(entry), as_rows);
            edges.extend(rows);
        }
    }
    edges.retain(|&rows| rows > 0 && rows < max_rows);
    edges.sort_unstable();
    edges.dedup();
    edges
}

/// Resolves `--decode-graph-buckets` for one Hy4 engine through the shared resolver and
/// returns the bucketed decode width, or `None` for exact-row graphs. `on` fails closed on
/// `--decode-graphs false`, a zero graph reserve on every rank, decode rows past
/// [`LIVE_MAX_ROWS`], any ineligible launch feature, a missing `*_live` program or symbol
/// and a straddled route; `auto` resolves like `on` on a [`QUALIFIED`] family but falls
/// back to exact-row graphs instead of failing, and on an unqualified one never probes.
pub(crate) fn resolve(
    family: &str,
    requested: DecodeGraphBuckets,
    qualified: bool,
    graphs: DecodeGraphState,
    decode_rows: usize,
    requirements: impl FnOnce(&[usize]) -> LiveDecodeRequirements,
    thresholds: impl FnOnce(&[usize]) -> Vec<ProjectionThreshold>,
) -> Result<Option<usize>> {
    let mode = effective_mode(requested, qualified);
    if mode != requested {
        tracing::info!(family, ?requested, "decode graph buckets: auto keeps exact-row graphs until Hy4 qualifies");
    }
    let rows = decode_rows.clamp(1, LIVE_MAX_ROWS);
    let rungs = ladder(rows);
    let preflight = (mode != requested).then_some(BucketReason::FamilyUnqualified);
    let active = resolve_decode_graph_buckets_with_preflight(
        family,
        requested,
        graphs,
        &rungs,
        preflight,
        || {
            if decode_rows == 0 || decode_rows > LIVE_MAX_ROWS {
                return LiveDecodeRequirements::ineligible(format!(
                    "Hy4 live decode programs cover 1..={LIVE_MAX_ROWS} rows, not DECODE_ROWS={decode_rows}"
                ));
            }
            requirements(&rungs)
        },
        |buckets| check_bucket_thresholds(buckets, &thresholds(buckets)),
    )?;
    if active {
        TAIL_CAPTURE_POLICY.validate(&format!("{family} head/greedy/DFly2"), None)?;
    }
    Ok(active.then_some(rows))
}

/// One rank's `{exact}_live` twins, keyed by the exact program name, and the step header
/// of the bucketed capture in progress on this rank (null outside one).
#[derive(Default)]
pub(crate) struct LivePrograms<'a> {
    entries: HashMap<String, Program<'a>>,
    header: Cell<Option<DecodeStepHeaderDeviceRef>>,
}

impl<'a> LivePrograms<'a> {
    /// Loads and validates the twin of every `required` exact program on the current device.
    pub(crate) fn load(programs: &'a Programs<'a>, required: &[&Program<'_>]) -> Result<Self> {
        let mut result = Self::default();
        for exact in required {
            let spec = exact.spec();
            if result.entries.contains_key(&spec.name) {
                continue;
            }
            let name = cuteafd_ffi::live_program_name(&spec.name);
            let mut pointers: Vec<_> = spec.pointers.iter().map(String::as_str).collect();
            pointers.push(cuteafd_ffi::LIVE_ROWS_POINTER);
            let program = programs.program(&name, &pointers)?;
            cuteafd_ffi::validate_live_twin(spec, program.spec(), &[])?;
            ensure!(
                program.spec().capacity_rows as usize >= LIVE_MAX_ROWS.min(spec.capacity_rows as usize),
                "{name} supports {} decode rows, bucketed decode needs {LIVE_MAX_ROWS}",
                program.spec().capacity_rows
            );
            result.entries.insert(spec.name.clone(), program);
        }
        Ok(result)
    }

    /// The twins of `exact` absent from the loaded manifest.
    pub(crate) fn missing(programs: &Programs<'_>, exact: &[&Program<'_>]) -> Vec<String> {
        let mut missing: Vec<String> = exact
            .iter()
            .map(|p| cuteafd_ffi::live_program_name(&p.spec().name))
            .filter(|name| !matches!(programs.spec_optional(name), Ok(Some(_))))
            .collect();
        missing.sort();
        missing.dedup();
        missing
    }

    /// Route edges of `exact` below `max_rows`.
    pub(crate) fn edges(exact: &[&Program<'_>], max_rows: usize) -> Vec<usize> {
        let mut edges: Vec<usize> =
            exact.iter().flat_map(|p| program_edges(&p.spec().geometry, max_rows)).collect();
        edges.sort_unstable();
        edges.dedup();
        edges
    }

    /// The step header of the bucketed capture in progress, or `None`.
    pub(crate) fn step_header(&self) -> Option<DecodeStepHeaderDeviceRef> {
        self.header.get()
    }

    /// The `live_rows_ptr` of the bucketed capture in progress, or null.
    pub(crate) fn live_rows(&self) -> *const u32 {
        self.header.get().map_or(std::ptr::null(), DecodeStepHeaderDeviceRef::live_rows_ptr)
    }

    /// Runs `run` with `header` as this rank's capture header (`None` keeps exact launches);
    /// the previous header is restored on return and on unwind.
    pub(crate) fn with_header<T>(
        &self,
        header: Option<DecodeStepHeaderDeviceRef>,
        run: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        struct Restore<'c>(&'c Cell<Option<DecodeStepHeaderDeviceRef>>, Option<DecodeStepHeaderDeviceRef>);
        impl Drop for Restore<'_> {
            fn drop(&mut self) {
                self.0.set(self.1);
            }
        }
        ensure!(
            header.is_none() || self.header.get().is_none(),
            "nested Hy4 bucketed capture header scope"
        );
        let _restore = Restore(&self.header, self.header.replace(header));
        run()
    }

    /// Launches `exact`, or inside a bucketed capture its twin with the header appended.
    ///
    /// # Safety
    /// As [`Program::launch`]; inside a bucketed capture the header outlives every replay.
    pub(crate) unsafe fn launch(
        &self,
        exact: &Program<'_>,
        pointers: &[*mut c_void],
        scalars: &[Scalar],
        stream: *mut c_void,
    ) -> Result<()> {
        let live_rows = self.live_rows();
        if live_rows.is_null() {
            // SAFETY: the caller supplied the exact program's buffers.
            return unsafe { exact.launch(pointers, scalars, stream) };
        }
        let live = self.entries.get(&exact.spec().name).with_context(|| {
            format!("bucketed Hy4 capture requires {}_live (refusing exact-row fallback)", exact.spec().name)
        })?;
        let mut args = pointers.to_vec();
        args.push(live_rows.cast_mut().cast());
        // SAFETY: load verified the trailing header ABI; the wave arena owns the header.
        unsafe { live.launch(&args, scalars, stream) }
    }
}

/// Extends one rank's row-major DSA tables (write slots, candidate lengths and page table
/// with `stride` entries per row) from `live` to `bucket` rows with masked rows: no KV
/// write and zero candidates, so the page-table fillers are never read.
pub(crate) fn pad_dsa_tables(
    live: usize,
    bucket: usize,
    stride: usize,
    slots: &mut Vec<u8>,
    lengths: &mut Vec<u8>,
    pages: &mut Vec<u8>,
) -> Result<()> {
    ensure!(live > 0 && live <= bucket && stride > 0, "invalid Hy4 DSA bucket geometry");
    ensure!(
        slots.len() == live * 8 && lengths.len() == live * 4 && pages.len() == live * stride * 4,
        "incomplete Hy4 DSA metadata before padding"
    );
    for row in live..bucket {
        let pad = crate::shared::decode_graph::masked_row(row);
        slots.extend_from_slice(&pad.kv_slot.to_le_bytes());
        lengths.extend_from_slice(&pad.cache_length.to_le_bytes());
    }
    pages.resize(bucket * stride * 4, 0);
    Ok(())
}

/// Extends the per-row `[i64; 3]` and `i32` position planes from `live` to `bucket` rows
/// with the masked position.
pub(crate) fn pad_positions(live: usize, bucket: usize, pos_i64: &mut Vec<u8>, pos_i32: &mut Vec<u8>) -> Result<()> {
    ensure!(live > 0 && live <= bucket, "invalid Hy4 position bucket geometry");
    ensure!(pos_i64.len() == live * 24 && pos_i32.len() == live * 4, "incomplete Hy4 positions before padding");
    for row in live..bucket {
        let pad = crate::shared::decode_graph::masked_row(row);
        for _ in 0..3 {
            pos_i64.extend_from_slice(&pad.position.to_le_bytes());
        }
        pos_i32.extend_from_slice(&(pad.position as i32).to_le_bytes());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ready(_: &[usize]) -> LiveDecodeRequirements {
        LiveDecodeRequirements::checked(Vec::new(), Vec::new())
    }

    #[test]
    fn ladder_and_graph_rows_follow_the_shared_rungs() {
        assert_eq!(ladder(64), [1, 4, 8, 16, 32, 48, 64]);
        assert_eq!(ladder(40), [1, 4, 8, 16, 32, 40]);
        for rows in [1, 5, 33, 64, 65, 2048] {
            assert_eq!(graph_rows(None, rows), rows);
        }
        for (rows, rung) in [(1, 1), (2, 4), (4, 4), (5, 8), (9, 16), (17, 32), (33, 48), (49, 64), (64, 64)] {
            assert_eq!(graph_rows(Some(64), rows), rung, "rows={rows}");
        }
        assert_eq!(graph_rows(Some(64), 65), 65);
        assert_eq!(graph_rows(Some(64), 0), 0);
        assert_eq!(graph_rows(Some(24), 17), 24);
        let h = header(Some(64), 5, true).unwrap().unwrap();
        assert_eq!(&h.as_bytes()[..8], &[5, 0, 0, 0, 8, 0, 0, 0]);
        assert!(header(Some(64), 65, false).unwrap().is_none());
        assert!(header(None, 5, false).unwrap().is_none());
    }

    #[test]
    fn resolver_keeps_unqualified_auto_exact_and_fails_on_closed() {
        use DecodeGraphBuckets::{Auto, Off, On};
        use DecodeGraphState::{Captured, NoReserve, Off as Eager};
        let probe = |_: &[usize]| -> LiveDecodeRequirements { panic!("auto/off must not probe live programs") };
        let edges = |_: &[usize]| -> Vec<ProjectionThreshold> { panic!("auto/off must not check route edges") };
        for mode in [Auto, Off] {
            for graphs in [Captured, NoReserve, Eager] {
                assert_eq!(resolve("hy4", mode, false, graphs, 64, probe, edges).unwrap(), None);
            }
        }
        assert_eq!(resolve("hy4", On, false, Captured, 64, ready, |_| Vec::new()).unwrap(), Some(64));
        assert_eq!(resolve("hy4", Auto, true, Captured, 64, ready, |_| Vec::new()).unwrap(), Some(64));
        assert_eq!(resolve("hy4", On, false, Captured, 40, ready, |_| Vec::new()).unwrap(), Some(40));
        let seen = std::cell::RefCell::new(Vec::new());
        resolve("hy4", On, false, Captured, 64, |b| { seen.borrow_mut().extend_from_slice(b); ready(b) },
            |_| Vec::new()).unwrap();
        assert_eq!(*seen.borrow(), [1, 4, 8, 16, 32, 48, 64]);
        // Qualified auto falls back instead of failing.
        let missing = |_: &[usize]| LiveDecodeRequirements::checked(Vec::new(), vec!["hy4_ihc_pre_live".into()]);
        assert_eq!(resolve("hy4", Auto, true, Captured, 64, missing, |_| Vec::new()).unwrap(), None);
        assert_eq!(resolve("hy4", Auto, true, Captured, 128, ready, |_| Vec::new()).unwrap(), None);
        // On fails closed: eager decode, an all-zero reserve, a missing twin, a straddled
        // route edge, decode rows past the live programs.
        let straddle = |_: &[usize]| vec![ProjectionThreshold { name: "hy4.router", skinny_rows: 24 }];
        let cases: [(DecodeGraphState, usize, bool, bool, &str); 5] = [
            (Eager, 64, false, false, "--decode-graphs"),
            (NoReserve, 64, false, false, "reserve"),
            (Captured, 64, true, false, "hy4_ihc_pre_live"),
            (Captured, 64, false, true, "24"),
            (Captured, 96, false, false, "1..=64 rows"),
        ];
        for (graphs, rows, lacks, straddled, needle) in cases {
            let err = resolve("hy4", On, false, graphs, rows,
                |b| if lacks { missing(b) } else { ready(b) },
                |b| if straddled { straddle(b) } else { Vec::new() }).unwrap_err();
            assert!(format!("{err:#}").contains(needle), "{needle}: {err:#}");
        }
    }

    #[test]
    fn capture_header_restores_on_unwind_and_refuses_nesting() -> Result<()> {
        let programs = LivePrograms::default();
        // `from_buffer` needs 16-byte alignment, which a bare `[u32; 64]` does not promise.
        #[repr(C, align(16))]
        struct Words([u32; 64]);
        let mut words = Words([3_u32; 64]);
        let buffer = cuteafd_ffi::CuteafdDeviceBuffer {
            ptr: words.0.as_mut_ptr().cast(),
            bytes: std::mem::size_of_val(&words.0),
            device_id: 0,
            flags: 0,
        };
        let header = DecodeStepHeaderDeviceRef::from_buffer(buffer)?;
        let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            programs.with_header(Some(header), || -> Result<()> { panic!("interrupted capture") })
        }));
        assert!(panic.is_err());
        assert!(programs.live_rows().is_null());
        assert_eq!(programs.with_header(Some(header), || Ok(programs.live_rows()))?, header.live_rows_ptr());
        assert!(programs.with_header(Some(header), || programs.with_header(Some(header), || Ok(()))).is_err());
        assert!(programs.with_header(Some(header), || programs.with_header(None, || Ok(programs.live_rows())))?.is_null());
        assert!(programs.live_rows().is_null());
        Ok(())
    }

    #[test]
    fn padded_metadata_keeps_real_rows_and_masks_the_tail() -> Result<()> {
        let mut slots: Vec<u8> = [68_i64, -1, 130].into_iter().flat_map(i64::to_le_bytes).collect();
        let mut lengths: Vec<u8> = [5_i32, 0, 3].into_iter().flat_map(i32::to_le_bytes).collect();
        let mut pages: Vec<u8> = [3_i32, 1, 0, 0, 9, 4].into_iter().flat_map(i32::to_le_bytes).collect();
        let original = (slots.clone(), lengths.clone(), pages.clone());
        pad_dsa_tables(3, 4, 2, &mut slots, &mut lengths, &mut pages)?;
        assert_eq!(&slots[..24], original.0);
        assert_eq!(&lengths[..12], original.1);
        assert_eq!(&pages[..24], original.2);
        assert_eq!(&slots[24..], (-1_i64).to_le_bytes());
        assert_eq!(&lengths[12..], 0_i32.to_le_bytes());
        assert_eq!(&pages[24..], [0; 8]);
        let (mut p64, mut p32) = (vec![7_u8; 24], vec![7_u8; 4]);
        pad_positions(1, 4, &mut p64, &mut p32)?;
        assert_eq!(p64.len(), 96);
        assert_eq!(&p32[4..8], (-1_i32).to_le_bytes());
        assert!(pad_dsa_tables(5, 4, 2, &mut slots, &mut lengths, &mut pages).is_err());
        Ok(())
    }

    #[test]
    fn program_edges_read_router_and_tiled_geometry() {
        let geometry = serde_json::json!({"skinny_max_rows": 64, "exact_row_cap": 64,
            "tiles_by_rows": [[8, [1, 2]], [24, [2, 2]]], "decode_route_thresholds": [16]});
        assert_eq!(program_edges(&geometry, 64), [8, 16, 24]);
        assert_eq!(program_edges(&geometry, 65), [8, 16, 24, 64]);
    }
}
