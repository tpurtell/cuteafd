//! Step-5 zero-waste `*d_live_rows` bucketed decode graphs (#300 W2): the
//! family's use of the shared `--decode-graph-buckets` switch
//! (`shared::decode_graph`), its route threshold registry, live ABI probe and
//! the live-program wrapper every captured section launches through.
//!
//! Bucketed: the four rank-local sections (`graphs::Section`). A section graph
//! captured at rung `B` replays for every live count `1..=B`. Inside capture
//! each AOT program launches its `{name}_live` twin, the native K6 trellis and
//! FP8 projections their #309 live routes, and the router its
//! `cuteafd_router_select_live` form, all at `B` rows with the rank's
//! `DecodeStepHeader` (uploaded per step on the lane stream, `transaction`) as
//! `live_rows_ptr`. Copies and memsets in a section go through the shared
//! live row copy and zeroing (`cuteafd_peer_copy_rows_live_async`,
//! `cuteafd_zero_rows_live_async`), so a replay touches live rows only. KV
//! commits, TP2 joins and exchanges, the head and MTP stay eager at the host
//! live count, so the tail follows the shared
//! [`BucketedTailCapturePolicy::ExactRowOutsideGraph`] rule. Eager section
//! runs (first touch, one-shot shapes) keep exact rows and exact programs.
//!
//! Contract (sparkinfer `b12x/_lib/live_rows.py`): the live count bounds early
//! exit, row skips and masked stores only; the bucket picks every route. Every
//! route edge therefore sits on a ladder rung, checked by the registered
//! thresholds below, so an eager exact-row run and a bucketed replay agree.
use anyhow::{ensure, Context, Result};
use crate::shared::decode_graph::{check_bucket_thresholds, resolve_decode_graph_buckets_with_preflight, BucketReason,
    zero_waste_row_bucket, zero_waste_row_buckets, BucketedTailCapturePolicy, DecodeGraphBuckets,
    LiveDecodeRequirements, ProjectionThreshold};
use cuteafd_ffi::programs::{Program, Programs, Scalar};
use std::{cell::Cell, ffi::c_void};

/// Family name the shared resolver logs and errors with.
pub(super) const FAMILY: &str = "step5";

/// Step-5 bucketed decode graphs have cleared bitwise `spec == decode` (10/10,
/// lossless 10/10) and the paired-median card bar (#319), so `auto` captures
/// buckets when every `*_live` program and symbol is present and thresholds
/// align, and keeps exact-row graphs otherwise; `on` fails closed on anything
/// missing; `off` stays exact-row.
pub(super) const QUALIFIED: bool = true;

/// Head, greedy and the MTP predictor stay outside the bucketed graphs.
pub(super) const TAIL_CAPTURE_POLICY: BucketedTailCapturePolicy =
    BucketedTailCapturePolicy::ExactRowOutsideGraph;

/// Widest Step-5 decode/verify step (`backend` scores `rows.min(64)`); wider
/// steps keep exact-row keys.
pub(super) const DECODE_ROWS: usize = cuteafd_loader::plan::families::step5::decode::DecodeCapacity::M64.rows();

/// Device bytes of the per-rank step header plane (16-byte `DecodeStepHeader`,
/// floored to the staging region granularity).
pub(super) const HEADER_BYTES: usize = 256;

/// The mode Step-5 resolves: `auto` on an unqualified build stays exact-row.
pub(super) fn effective_mode(requested: DecodeGraphBuckets, qualified: bool) -> DecodeGraphBuckets {
    match requested {
        DecodeGraphBuckets::Auto if !qualified => DecodeGraphBuckets::Off,
        mode => mode,
    }
}

/// The decode width a lane admitted to `rows` buckets within.
pub(super) fn decode_rows(rows: usize) -> usize {
    cuteafd_loader::plan::families::step5::decode::DecodeCapacity::M64.owner_rows(rows)
}

/// The rungs a lane admitted to `max_rows` captures: the shared rungs below
/// `max_rows`, then `max_rows` itself, where `zero_waste_row_bucket` clamps.
pub(super) fn ladder(max_rows: usize) -> Vec<usize> {
    debug_assert!(max_rows > 0);
    let mut rungs: Vec<usize> = zero_waste_row_buckets(max_rows).iter().copied()
        .filter(|&rung| rung < max_rows).collect();
    rungs.push(max_rows);
    rungs
}

/// The one key function: the row count a section graph is keyed, captured,
/// looked up and replayed at for `rows` live rows. `bucketed` is the decode
/// width when buckets are active. Exact rows when off or above the width.
pub(super) fn graph_rows(bucketed: Option<usize>, rows: usize) -> usize {
    match bucketed {
        Some(max) if rows > 0 && rows <= max => zero_waste_row_bucket(rows, max),
        _ => rows,
    }
}

/// Startup prewarm widths: one selected (admitted) width per graph key, the
/// widest reaching it, pinned when any width reaching it is, in first-seen key
/// order. `key` is the graph banks' own row key (`Graphs::graph_rows`, the
/// function `Graphs::graph_key` applies), so the warm pass runs a scratch
/// transaction no wider than the trace and its prefill/context cap admitted,
/// and `Graphs::run` captures the rung every width in it replays.
pub(super) fn startup_rows(key: impl Fn(usize) -> usize, selected: &[(usize, bool)]) -> Vec<(usize, bool)> {
    let mut rows: Vec<(usize, usize, bool)> = Vec::new();
    for &(width, pin) in selected {
        let rung = key(width);
        match rows.iter_mut().find(|(seen, ..)| *seen == rung) {
            Some(entry) => { entry.1 = entry.1.max(width); entry.2 |= pin; }
            None => rows.push((rung, width, pin)),
        }
    }
    rows.into_iter().map(|(_, width, pin)| (width, pin)).collect()
}

/// Row-count route edges a compiled program declares in its geometry below
/// `max_rows`: an explicit skinny crossover, an exact-row cap (rows above it
/// take another route), a decode-route width and row-tiled breakpoints.
pub(super) fn program_edges(geometry: &serde_json::Value, max_rows: usize) -> Vec<usize> {
    let as_rows = |value: &serde_json::Value| value.as_u64().and_then(|n| usize::try_from(n).ok());
    let mut edges = Vec::new();
    for key in ["skinny_rows", "exact_row_cap", "decode_rows"] {
        if let Some(rows) = geometry.get(key).and_then(as_rows) { edges.push(rows); }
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

/// Step-5's threshold registration: every collected edge, named by its source.
pub(super) fn thresholds(native: &[usize], programs: &[usize]) -> Vec<ProjectionThreshold> {
    native.iter().map(|&rows| ProjectionThreshold { name: "step5.native_projection", skinny_rows: rows })
        .chain(programs.iter().map(|&rows| ProjectionThreshold { name: "step5.program_route", skinny_rows: rows }))
        .collect()
}

/// Native C ABI the bucketed sections dispatch: the routed front end's selector,
/// and the shared live row copy and zeroing every in-section copy and memset uses.
pub(super) const LIVE_ABI: [cuteafd_ffi::LiveDecodeAbiSymbol; 3] = [cuteafd_ffi::LiveDecodeAbiSymbol::RouterSelect,
    cuteafd_ffi::LiveDecodeAbiSymbol::CopyRows, cuteafd_ffi::LiveDecodeAbiSymbol::ZeroRows];

/// The shared live ABI symbols this library lacks.
pub(super) fn missing_abi(library: &cuteafd_ffi::NativeLibrary) -> Vec<String> {
    library.missing_live_decode_abi(LIVE_ABI).into_iter().map(str::to_owned).collect()
}

/// Resolves `--decode-graph-buckets` through the shared resolver. `on` fails
/// closed on `--decode-graphs false`, a missing `*_live` program or symbol and
/// a straddled route; `auto` resolves like `on` on a [`QUALIFIED`] family but
/// falls back to exact-row graphs instead of failing.
pub(super) fn resolve(requested: DecodeGraphBuckets, qualified: bool, use_graphs: bool, max_rows: usize,
    requirements: impl FnOnce() -> LiveDecodeRequirements, thresholds: &[ProjectionThreshold]) -> Result<bool> {
    let capacity = cuteafd_loader::plan::families::step5::decode::DecodeCapacity::for_rows(max_rows)?;
    if !capacity.qualified_buckets() {
        ensure!(requested != DecodeGraphBuckets::On,
            "Step-5 wide decode graph buckets are unqualified; use exact-row graphs");
        return Ok(false);
    }
    let mode = effective_mode(requested, qualified);
    if mode != requested {
        tracing::info!(family = FAMILY, ?requested, "decode graph buckets: auto keeps exact-row graphs until Step-5 qualifies");
    }
    let active = resolve_decode_graph_buckets_with_preflight(FAMILY, requested, use_graphs, &ladder(max_rows),
        (mode != requested).then_some(BucketReason::FamilyUnqualified), requirements,
        |buckets| check_bucket_thresholds(buckets, thresholds))?;
    if active { TAIL_CAPTURE_POLICY.validate("step5 head/greedy/MTP", None)?; }
    Ok(active)
}

/// The step header a bucketed lane uploads for `rows` live rows, or `None` when
/// the step is wider than the decode width (it keeps exact-row keys).
pub(super) fn header(max_rows: usize, rows: usize) -> Result<Option<cuteafd_ffi::DecodeStepHeader>> {
    if rows == 0 || rows > max_rows { return Ok(None); }
    Ok(Some(cuteafd_ffi::DecodeStepHeader::new(rows, zero_waste_row_bucket(rows, max_rows), false)?))
}

thread_local! {
    // Set only while a bucketed section records its capture on this (engine)
    // thread; every launch inside reads it. `None` everywhere else.
    static LIVE: Cell<Option<cuteafd_ffi::DecodeStepHeaderDeviceRef>> = const { Cell::new(None) };
}

/// Owner-backed 16-byte `DecodeStepHeader` reference of the bucketed capture in progress on this thread.
pub(super) fn current_header() -> Option<cuteafd_ffi::DecodeStepHeaderDeviceRef> { LIVE.with(Cell::get) }

/// The `live_rows_ptr` of the bucketed capture in progress on this thread, or null.
pub(super) fn current() -> *const u32 {
    current_header().map_or(std::ptr::null(), cuteafd_ffi::DecodeStepHeaderDeviceRef::live_rows_ptr)
}

/// Restores the previous step header on drop, also on an early return.
#[must_use = "the live header resets when the scope drops"]
pub(super) struct Scope(Option<cuteafd_ffi::DecodeStepHeaderDeviceRef>);
impl Drop for Scope {
    fn drop(&mut self) { LIVE.with(|live| live.set(self.0)); }
}

/// Points every launch on this thread at `live_header` until the scope drops.
pub(super) fn scope(live_header: Option<cuteafd_ffi::DecodeStepHeaderDeviceRef>) -> Scope {
    Scope(LIVE.with(|live| live.replace(live_header)))
}

/// A section program and its zero-waste twin (`{name}_live`, the exact ABI plus
/// a trailing `live_rows_ptr`), bound when the package exports it. Outside a
/// bucketed capture it is the exact program; inside, the twin, never a fallback.
pub(super) struct LiveProgram<'a> {
    exact: Program<'a>,
    live: Option<Program<'a>>,
}

impl<'a> LiveProgram<'a> {
    /// Loads `name` on the current device, and its validated twin when exported.
    pub(super) fn load(programs: &'a Programs<'a>, name: &str, pointers: &[&str]) -> Result<Self> {
        let exact = programs.program(name, pointers)?;
        let live_name = cuteafd_ffi::live_program_name(name);
        let live = match programs.spec_optional(&live_name)? {
            None => None,
            Some(spec) => {
                cuteafd_ffi::validate_live_twin(exact.spec(), spec, &[])?;
                let mut names = pointers.to_vec();
                names.push(cuteafd_ffi::LIVE_ROWS_POINTER);
                Some(programs.program(&live_name, &names)?)
            }
        };
        Ok(Self { exact, live })
    }

    pub(super) fn spec(&self) -> &cuteafd_ffi::programs::ProgramSpec { self.exact.spec() }

    /// The twin a bucketed capture needs and the package lacks.
    pub(super) fn missing(&self) -> Option<String> {
        self.live.is_none().then(|| cuteafd_ffi::live_program_name(&self.exact.spec().name))
    }

    /// Route edges of the exact program below `max_rows`.
    pub(super) fn edges(&self, max_rows: usize) -> Vec<usize> { program_edges(&self.exact.spec().geometry, max_rows) }

    /// # Safety
    /// As [`Program::launch`]; inside a bucketed capture the [`current`]
    /// pointer is the lane's live header, alive through every replay.
    pub(super) unsafe fn launch(&self, pointers: &[*mut c_void], scalars: &[Scalar], stream: *mut c_void) -> Result<()> {
        let live_rows = current();
        if live_rows.is_null() {
            // SAFETY: forwarded caller contract.
            return unsafe { self.exact.launch(pointers, scalars, stream) };
        }
        let live = self.live.as_ref().with_context(|| format!(
            "bucketed Step-5 capture requires {}_live (refusing exact-row fallback)", self.exact.spec().name))?;
        let mut pointers = pointers.to_vec();
        pointers.push(live_rows.cast_mut().cast());
        // SAFETY: as above, plus the trailing live header outlives every replay.
        unsafe { live.launch(&pointers, scalars, stream) }
    }
}

/// Missing twins and route edges over a set of section programs.
pub(super) fn audit<'p, 'a: 'p>(programs: impl IntoIterator<Item = &'p LiveProgram<'a>>, max_rows: usize,
    missing: &mut Vec<String>, edges: &mut Vec<usize>) {
    for program in programs {
        missing.extend(program.missing());
        edges.extend(program.edges(max_rows));
    }
}

/// Refuses a live launch at a row offset: the header holds one live count for
/// row zero, so a tiled sub-launch inside a bucketed capture must start there.
pub(super) fn require_row_zero(start: usize) -> Result<()> {
    ensure!(start == 0 || current().is_null(), "bucketed Step-5 capture cannot launch at row offset {start}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ready() -> LiveDecodeRequirements { LiveDecodeRequirements::checked(Vec::new(), Vec::new()) }

    #[test]
    fn step5_cpu_decode_wide_buckets_fail_closed() -> Result<()> {
        for rows in [65, 96, 128] {
            for mode in [DecodeGraphBuckets::Auto, DecodeGraphBuckets::Off] {
                assert!(!resolve(mode, QUALIFIED, true, rows, || panic!("wide must not probe live programs"), &[])?);
            }
            assert!(resolve(DecodeGraphBuckets::On, QUALIFIED, true, rows,
                || panic!("wide must not probe live programs"), &[]).is_err());
            assert_eq!(graph_rows(None, rows), rows);
        }
        Ok(())
    }

    #[test]
    fn graph_rows_round_up_inside_the_decode_width_only() {
        for rows in [1, 5, 33, 64, 65, 2048] { assert_eq!(graph_rows(None, rows), rows); }
        for (rows, rung) in [(1, 1), (2, 4), (4, 4), (5, 8), (9, 16), (17, 32), (33, 48), (49, 64), (64, 64)] {
            assert_eq!(graph_rows(Some(64), rows), rung, "rows={rows}");
        }
        // Wider verify steps and prefill chunks keep their exact key.
        assert_eq!(graph_rows(Some(64), 65), 65);
        assert_eq!(graph_rows(Some(64), 2048), 2048);
        // A narrower lane clamps at its own width.
        assert_eq!(graph_rows(Some(24), 17), 24);
        assert_eq!(graph_rows(Some(64), 0), 0);
    }

    #[test]
    fn every_live_count_replays_in_a_captured_rung() {
        for max_rows in [1, 4, 16, 24, 48, 64] {
            let rungs = ladder(max_rows);
            for rows in 1..=max_rows {
                let key = graph_rows(Some(max_rows), rows);
                assert!(rungs.contains(&key) && key >= rows, "rows={rows} max={max_rows}");
            }
        }
        assert_eq!(ladder(64), [1, 4, 8, 16, 32, 48, 64]);
        assert_eq!(ladder(24), [1, 4, 8, 16, 24]);
        assert_eq!(decode_rows(2048), 64);
        assert_eq!(decode_rows(16), 16);
    }

    #[test]
    fn startup_prewarm_captures_each_bucket_once() {
        let selected = [(1, false), (2, false), (3, true), (4, false), (46, true), (47, false), (64, false), (65, false)];
        let key = |bucketed| move |rows| graph_rows(bucketed, rows);
        // Off: the trace widths unchanged.
        assert_eq!(startup_rows(key(None), &selected), selected);
        // On: 2, 3 and 4 share rung 4 (pinned through 3) and warm at 4; 46 and 47
        // share 48 and warm at the widest admitted width, 47, never at the rung.
        let once = startup_rows(key(Some(64)), &selected);
        assert_eq!(once, [(1, false), (4, true), (47, true), (64, false), (65, false)]);
        let mut keys: Vec<_> = once.iter().map(|&(rows, _)| graph_rows(Some(64), rows)).collect();
        assert_eq!(keys, [1, 4, 48, 64, 65]);
        keys.dedup();
        assert_eq!(keys.len(), once.len(), "every key warms once");
        // A cap below the rung (trace row 3, warmup cap 3) warms at 3 and captures rung 4.
        assert_eq!(startup_rows(key(Some(64)), &[(1, false), (3, true)]), [(1, false), (3, true)]);
        assert_eq!(graph_rows(Some(64), 3), 4);
        // Every warm width is a selected width.
        assert!(once.iter().all(|width| selected.contains(&(width.0, false)) || selected.contains(&(width.0, true))));
    }

    #[test]
    fn program_geometry_edges_feed_the_threshold_registry() {
        let geometry = serde_json::json!({"skinny_rows": 0, "exact_row_cap": 2147483647,
            "tiles_by_rows": [[8, [64, 64]], [24, [64, 128]]], "decode_rows": 64});
        assert_eq!(program_edges(&geometry, 64), [8, 24]);
        let geometry = serde_json::json!({"skinny_rows": 16, "decode_route_thresholds": [8, 48]});
        assert_eq!(program_edges(&geometry, 64), [8, 16, 48]);
        assert!(program_edges(&serde_json::json!({"width": 4096}), 64).is_empty());
        // K6 unfused trellis edges sit on rungs; a 24-row tile edge straddles 16..32.
        let rungs = ladder(64);
        check_bucket_thresholds(&rungs, &thresholds(&[8, 16, 32, 48], &[])).unwrap();
        let error = check_bucket_thresholds(&rungs, &thresholds(&[], &[24])).unwrap_err().to_string();
        assert!(error.contains("step5.program_route") && error.contains("24"), "{error}");
    }

    #[test]
    fn step5_is_qualified_so_auto_captures_buckets_and_on_fails_closed() {
        assert_eq!(DecodeGraphBuckets::default(), DecodeGraphBuckets::Auto);
        assert!(QUALIFIED);
        assert_eq!(effective_mode(DecodeGraphBuckets::Auto, false), DecodeGraphBuckets::Off);
        assert_eq!(effective_mode(DecodeGraphBuckets::Auto, QUALIFIED), DecodeGraphBuckets::Auto);
        assert_eq!(effective_mode(DecodeGraphBuckets::On, QUALIFIED), DecodeGraphBuckets::On);
        assert_eq!(effective_mode(DecodeGraphBuckets::Off, QUALIFIED), DecodeGraphBuckets::Off);
        let probed = Cell::new(false);
        assert!(resolve(DecodeGraphBuckets::Auto, QUALIFIED, true, 64, || { probed.set(true); ready() }, &[]).unwrap());
        assert!(probed.get(), "qualified auto probes the live requirements");
        let probed = Cell::new(false);
        assert!(!resolve(DecodeGraphBuckets::Auto, false, true, 64, || { probed.set(true); ready() }, &[]).unwrap());
        assert!(!probed.get(), "unqualified auto never probes or captures buckets");
        let probed = Cell::new(false);
        assert!(!resolve(DecodeGraphBuckets::Off, QUALIFIED, true, 64, || { probed.set(true); ready() }, &[]).unwrap());
        assert!(!probed.get(), "off never probes");
        assert!(!resolve(DecodeGraphBuckets::Auto, QUALIFIED, false, 64, ready, &[]).unwrap());
        assert!(resolve(DecodeGraphBuckets::On, QUALIFIED, true, 64, ready, &[]).unwrap());
        // `on` fails closed: eager decode, a missing twin, an ineligible launch,
        // a straddled route; a qualified `auto` falls back to exact rows instead.
        let error = resolve(DecodeGraphBuckets::On, QUALIFIED, false, 64, ready, &[]).unwrap_err().to_string();
        assert!(error.contains("--decode-graphs true"), "{error}");
        let missing = || LiveDecodeRequirements::checked(Vec::new(), vec!["step5_hidden_norm_live".into()]);
        let error = resolve(DecodeGraphBuckets::On, QUALIFIED, true, 64, missing, &[]).unwrap_err().to_string();
        assert!(error.contains("step5_hidden_norm_live") && error.contains(FAMILY), "{error}");
        assert!(!resolve(DecodeGraphBuckets::Auto, QUALIFIED, true, 64, missing, &[]).unwrap());
        let ineligible = || LiveDecodeRequirements::ineligible("context split");
        assert!(resolve(DecodeGraphBuckets::On, QUALIFIED, true, 64, ineligible, &[]).is_err());
        let straddled = thresholds(&[], &[24]);
        let error = resolve(DecodeGraphBuckets::On, QUALIFIED, true, 64, ready, &straddled).unwrap_err().to_string();
        assert!(error.contains("step5.program_route"), "{error}");
        assert!(!resolve(DecodeGraphBuckets::Auto, QUALIFIED, true, 64, ready, &straddled).unwrap());
        assert!(!TAIL_CAPTURE_POLICY.captures_in_bucketed_graph());
    }

    #[test]
    fn live_abi_probe_reports_every_missing_symbol_of_a_real_library() -> Result<()> {
        // A real native library that exports the shared live row copy and zeroing only.
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let missing = missing_abi(&library);
        assert_eq!(missing, ["cuteafd_router_select_live"]);
        let probe = || LiveDecodeRequirements::checked(Vec::new(), missing_abi(&library));
        let error = resolve(DecodeGraphBuckets::On, QUALIFIED, true, 64, probe, &[]).unwrap_err().to_string();
        assert!(error.contains("cuteafd_router_select_live"), "{error}");
        assert!(!resolve(DecodeGraphBuckets::Auto, QUALIFIED, true, 64, probe, &[])?);
        Ok(())
    }

    #[test]
    fn bucketed_section_copies_and_memsets_touch_live_rows_only() -> Result<()> {
        use cuteafd_ffi::CuteafdDeviceBuffer;
        // The shared ops the sections call, on the CPU fixture's host-memory planes.
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        let stream = library.cuda_stream_create()?;
        const ROW: usize = 48;
        let rung = 8;
        let source: Vec<u8> = (0..rung * ROW).map(|i| (i % 251) as u8 + 1).collect();
        let plane = |bytes: &mut Vec<u8>| CuteafdDeviceBuffer { ptr: bytes.as_mut_ptr().cast(), bytes: bytes.len(),
            device_id: 0, flags: 0 };
        let mut source_plane = source.clone();
        let src = plane(&mut source_plane);
        let header_ref = |hdr: &cuteafd_ffi::DecodeStepHeader| {
            cuteafd_ffi::DecodeStepHeaderDeviceRef::from_buffer(CuteafdDeviceBuffer {
                ptr: (hdr as *const cuteafd_ffi::DecodeStepHeader).cast_mut().cast(),
                bytes: std::mem::size_of::<cuteafd_ffi::DecodeStepHeader>(),
                device_id: 0,
                flags: 0,
            }).unwrap()
        };
        let copy = |live: u32, scoped: bool| -> Result<Vec<u8>> {
            let mut out = vec![0xee; rung * ROW];
            let hdr = cuteafd_ffi::DecodeStepHeader::new(live as usize, (live as usize).max(rung), false)?;
            let _scope = scoped.then(|| scope(Some(header_ref(&hdr))));
            // SAFETY: host-memory fixture planes outlive the synchronous fixture copy.
            unsafe { crate::shared::memory::device::copy_device_rows_ordered(&library, plane(&mut out), src,
                ROW, rung, current(), stream) }?;
            Ok(out)
        };
        let zero = |live: u32| -> Result<Vec<u8>> {
            let mut out = vec![0xee; rung * ROW];
            let hdr = cuteafd_ffi::DecodeStepHeader::new(live as usize, (live as usize).max(rung), false)?;
            let _scope = scope(Some(header_ref(&hdr)));
            // SAFETY: as above.
            unsafe { library.zero_rows_live_async(plane(&mut out), ROW, rung, current(), stream) }?;
            Ok(out)
        };
        let touched = |out: &[u8], expected: &dyn Fn(usize) -> u8| (0..out.len()).all(|i| out[i] == expected(i));
        for live in [1u32, 3, 5, 8] {
            let rows = live as usize * ROW;
            // Inside a bucketed capture: the live rows only; the padded rows keep their bytes.
            assert!(touched(&copy(live, true)?, &|i| if i < rows { source[i] } else { 0xee }), "copy live={live}");
            assert!(touched(&zero(live)?, &|i| if i < rows { 0 } else { 0xee }), "zero live={live}");
            // Exact-row execution (no header) copies every row it is given.
            assert_eq!(copy(live, false)?, source, "exact live={live}");
        }
        // A header above the rung never reaches past it.
        assert_eq!(copy(64, true)?, source);

        // Every copy and memset a captured section records passes the live header.
        fn body(source: &'static str, start: &str, end: &str) -> &'static str {
            let at = source.find(start).unwrap_or_else(|| panic!("{start}"));
            &source[at..at + source[at..].find(end).unwrap_or_else(|| panic!("{end}"))]
        }
        let execution = include_str!("execution.rs");
        for section in [body(execution, "fn copy_post_to_ffn<", "\n}\n"),
            body(execution, "let pre_project = |rows: usize", "let post_attention =")] {
            assert!(section.contains("let live_rows = super::live_rows::current();"), "{section}");
            assert!(section.contains("copy_device_rows_ordered(") && section.contains("H * 4, rows, live_rows,"));
            assert!(!section.contains("copy_device_ordered("), "{section}");
        }
        let routed = include_str!("routed.rs");
        for (section, exact, live) in [
            (body(routed, "pub fn frontend_on(", "\n    }\n"), "copy_d2d_async(", "copy_rows_live_async("),
            (body(routed, "pub fn finish_on(", "\n    }\n"), "cuda_zero_bytes_async(", "zero_rows_live_async("),
        ] {
            let at = |text: &str| section.find(text).unwrap_or_else(|| panic!("{text}: {section}"));
            assert!(at("if live_rows.is_null() {") < at(exact) && at(exact) < at("} else {") && at("} else {") < at(live),
                "{section}");
            assert_eq!(section.matches(exact).count(), 1);
        }
        // Layer-local dense copies (`dense_on`, `finish_dense_on`) run only on layers
        // that own their FFN, which the graphed attention path refuses.
        for source in [include_str!("swa.rs"), include_str!("csa.rs")] {
            let graphed = body(source, "pub(super) fn enqueue_attention_graphed<", "\n    }\n");
            assert!(graphed.contains("ensure!(self.ffn.is_none(),"), "{graphed}");
        }
        assert!(LIVE_ABI.contains(&cuteafd_ffi::LiveDecodeAbiSymbol::CopyRows)
            && LIVE_ABI.contains(&cuteafd_ffi::LiveDecodeAbiSymbol::ZeroRows));
        Ok(())
    }

    #[test]
    fn header_and_scope_are_bounded_and_restored() {
        let step = header(64, 5).unwrap().unwrap();
        assert_eq!((step.live_rows, step.bucket_rows), (5, 8));
        assert!(header(64, 65).unwrap().is_none());
        assert!(header(64, 0).unwrap().is_none());
        assert!(current().is_null());
        let hdr = cuteafd_ffi::DecodeStepHeader::new(7, 8, false).unwrap();
        let hdr_ref = cuteafd_ffi::DecodeStepHeaderDeviceRef::from_buffer(cuteafd_ffi::CuteafdDeviceBuffer {
            ptr: (&hdr as *const cuteafd_ffi::DecodeStepHeader).cast_mut().cast(),
            bytes: std::mem::size_of::<cuteafd_ffi::DecodeStepHeader>(),
            device_id: 0,
            flags: 0,
        }).unwrap();
        {
            let _scope = scope(Some(hdr_ref));
            assert_eq!(current(), hdr_ref.live_rows_ptr());
            assert_eq!(current_header(), Some(hdr_ref));
            assert!(require_row_zero(0).is_ok());
            assert!(require_row_zero(64).is_err());
            std::thread::spawn(|| assert!(current().is_null())).join().unwrap();
        }
        assert!(current().is_null(), "the scope restores the pointer");
        assert!(current_header().is_none(), "the scope restores the header");
        assert!(require_row_zero(64).is_ok());
    }
}
