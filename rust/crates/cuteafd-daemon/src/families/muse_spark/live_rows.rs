//! Muse Spark zero-waste `*d_live_rows` bucketed decode graphs (#649, #300 W2):
//! the family's use of the shared `--decode-graph-buckets` switch
//! (`shared::decode_graph`), its route threshold registry and the thread's live
//! step header every captured section launches with.
//!
//! Bucketed: the rank-local Attention, Frontend and Residual sections of every
//! layer whose experts run on the Sparks (`graphs::Section`). A section graph
//! captured at rung `B` replays for every live count `1..=B`. Inside it every
//! section program launches its `{name}_live` twin (`device::RankPrograms`),
//! the core projections their #309 live routes (`core::CorePrograms`: the BF16
//! and FP8 native rows and the non-fused or fused K8 trellis chain), all at `B`
//! rows with the rank's `DecodeStepHeader` (the decode bank's `step_header`
//! plane, uploaded per step on the rank stream with the metadata) as
//! `live_rows_ptr`. Outside the graphs everything runs at the host live count:
//! the embedding, the Spark wire send, land and combine, every TP2 peer
//! exchange and its K-split meet, and the drafter taps.
//!
//! Exact rows: an onboarded layer (the shared EXL3 executor has no live route,
//! so its graphed experts and the one-GPU whole-layer section keep exact keys),
//! steps wider than [`MAX_ROWS`], and the head, greedy and drafter, which follow
//! the shared [`BucketedTailCapturePolicy::ExactRowOutsideGraph`] rule.
//!
//! Contract (sparkinfer `b12x/_lib/live_rows.py`): the live count bounds early
//! exit, row skips and masked stores only; the bucket picks every route. Every
//! route edge therefore sits on a ladder rung, checked by the registered
//! thresholds, so an eager exact-row run and a bucketed replay agree.
use anyhow::Result;
use crate::shared::decode_graph::{check_bucket_thresholds, resolve_decode_graph_buckets_with_preflight, BucketReason,
    effective_zero_waste_row_buckets, zero_waste_row_bucket, BucketedTailCapturePolicy, DecodeGraphBuckets, DecodeGraphState,
    LiveDecodeRequirements, ProjectionThreshold};
use std::cell::Cell;

/// Family name the shared resolver logs and errors with.
pub(crate) const FAMILY: &str = "muse_spark";

/// Whether Muse bucketed decode graphs have cleared qualification; the planner
/// (`muse_graphs::buckets`) reads the same flag.
pub(crate) const QUALIFIED: bool = cuteafd_loader::serving_capacity::muse_graphs::BUCKETS_QUALIFIED;

/// Head, greedy and the drafter stay outside the bucketed graphs at exact rows.
pub(crate) const TAIL_CAPTURE_POLICY: BucketedTailCapturePolicy = BucketedTailCapturePolicy::ExactRowOutsideGraph;

/// Widest bucketed decode/verify step: every section twin, the native FP8 decode
/// stage and the non-fused trellis chain cover `<= 64` rows.
pub(crate) const MAX_ROWS: usize = cuteafd_loader::serving_capacity::muse_graphs::BUCKET_MAX_ROWS as usize;

/// The mode Muse resolves: `auto` on an unqualified family stays exact-row.
pub(crate) fn effective_mode(requested: DecodeGraphBuckets, qualified: bool) -> DecodeGraphBuckets {
    match requested {
        DecodeGraphBuckets::Auto if !qualified => DecodeGraphBuckets::Off,
        mode => mode,
    }
}

/// The rungs a lane admitted to `max_rows` captures (the shared clamped ladder).
pub(crate) fn ladder(max_rows: usize) -> Vec<usize> { effective_zero_waste_row_buckets(max_rows) }

/// The one key function: the row count a section graph is keyed, captured,
/// looked up and replayed at for `rows` live rows. `bucketed` is the decode
/// width when buckets are active. Exact rows when off or above the width.
pub(crate) fn graph_rows(bucketed: Option<usize>, rows: usize) -> usize {
    match bucketed {
        Some(max) if rows > 0 && rows <= max => zero_waste_row_bucket(rows, max),
        _ => rows,
    }
}

/// Startup prewarm widths: one per graph key (`key`, the banks' own row key),
/// the widest selected width reaching it, pinned when any width reaching it is,
/// in first-seen key order.
pub(crate) fn startup_rows(key: impl Fn(usize) -> usize, selected: &[(usize, bool)]) -> Vec<(usize, bool)> {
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
/// `max_rows`: an explicit skinny crossover, an exact-row cap, a decode-route
/// width and row-tiled breakpoints.
pub(crate) fn program_edges(geometry: &serde_json::Value, max_rows: usize) -> Vec<usize> {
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

/// Muse's threshold registration: section program and core projection edges.
pub(crate) fn thresholds(programs: &[usize], core: &[usize]) -> Vec<ProjectionThreshold> {
    programs.iter().map(|&rows| ProjectionThreshold { name: "muse_spark.program_route", skinny_rows: rows })
        .chain(core.iter().map(|&rows| ProjectionThreshold { name: "muse_spark.core_projection", skinny_rows: rows }))
        .collect()
}

/// Why this launch can never bucket, before any program is probed: a decode
/// width above the qualified ladder or BMS full pages (their writers and readers
/// have no live twins).
pub(crate) fn ineligible(decode_rows: usize, full: cuteafd_core::GqaRowServingLayout) -> Vec<String> {
    let mut reasons = Vec::new();
    if decode_rows > MAX_ROWS {
        reasons.push(format!("DECODE_ROWS={decode_rows} is above the qualified {MAX_ROWS}-row Muse ladder"));
    }
    if full.bms_layout().is_some() {
        reasons.push(format!("BMS full pages ({}) have no live writers or readers", full.label()));
    }
    reasons
}

/// Resolves `--decode-graph-buckets` through the shared resolver on the banks'
/// [`DecodeGraphState`] over the ladder up to `decode_rows`. `on` fails closed on
/// `--decode-graphs false`, a zero graph reserve on every rank, an ineligible
/// launch, a missing `*_live` program and a straddled route; a qualified `auto`
/// checks the same and keeps exact-row graphs instead of failing. Off and an
/// unqualified `auto` return before `requirements` probes anything.
pub(crate) fn resolve(requested: DecodeGraphBuckets, qualified: bool, graphs: impl Into<DecodeGraphState>,
    decode_rows: usize, requirements: impl FnOnce() -> LiveDecodeRequirements,
    thresholds: &[ProjectionThreshold]) -> Result<bool> {
    let mode = effective_mode(requested, qualified);
    if mode != requested {
        tracing::info!(family = FAMILY, ?requested, "decode graph buckets: auto keeps exact-row graphs until Muse qualifies");
    }
    let active = resolve_decode_graph_buckets_with_preflight(FAMILY, requested, graphs, &ladder(decode_rows.max(1)),
        (mode != requested).then_some(BucketReason::FamilyUnqualified), requirements,
        |buckets| check_bucket_thresholds(buckets, thresholds))?;
    if active { TAIL_CAPTURE_POLICY.validate("muse_spark head/greedy/drafter", None)?; }
    Ok(active)
}

/// What one launch's programs give a bucketed decode: the `*_live` programs it
/// lacks and the route edges below the decode width (section programs, core
/// projections), merged over every rank. Admission probes the package before it
/// charges a census (`serve::with_backend`); the engine re-probes its bound banks
/// (`MuseBackend::configure_graphs`). Both resolve through [`resolve_launch`].
#[derive(Debug, Default, Clone)]
pub(crate) struct Probe {
    pub(crate) missing: Vec<String>,
    pub(crate) program_edges: Vec<usize>,
    pub(crate) core_edges: Vec<usize>,
}

impl Probe {
    /// Adds another rank's (or program set's) facts.
    pub(crate) fn merge(&mut self, other: Probe) {
        self.missing.extend(other.missing);
        self.program_edges.extend(other.program_edges);
        self.core_edges.extend(other.core_edges);
    }
}

/// The bucket mode a launch runs on `probe`: [`resolve`] with the width and BMS
/// rules ([`ineligible`]) checked before the probed programs.
pub(crate) fn resolve_launch(requested: DecodeGraphBuckets, graphs: impl Into<DecodeGraphState>, decode_rows: usize,
    full: cuteafd_core::GqaRowServingLayout, probe: &Probe) -> Result<bool> {
    let sorted = |values: &[usize]| { let mut values = values.to_vec(); values.sort_unstable(); values.dedup(); values };
    let thresholds = thresholds(&sorted(&probe.program_edges), &sorted(&probe.core_edges));
    resolve(requested, QUALIFIED, graphs, decode_rows, || {
        let ineligible = ineligible(decode_rows, full);
        if !ineligible.is_empty() { return LiveDecodeRequirements::checked(ineligible, Vec::new()); }
        let mut missing = probe.missing.clone();
        missing.sort();
        missing.dedup();
        LiveDecodeRequirements::checked(Vec::new(), missing)
    }, &thresholds)
}

/// The census admission charges (#693): the planner's rule on the requested mode
/// (`muse_graphs::buckets`, which an `on` launch that can never bucket fails),
/// then the engine's own resolution on the package `probe`, so a qualified `auto`
/// that will fall back to exact rows (a missing twin, a straddled route edge)
/// charges the exact-row census it runs, and `on` fails before any weight loads.
pub(crate) fn admitted_buckets(requested: DecodeGraphBuckets, decode_graphs: bool, decode_rows: usize,
    full: cuteafd_core::GqaRowServingLayout, ranks: usize, probe: &Probe) -> Result<bool> {
    let planned = cuteafd_loader::serving_capacity::muse_graphs::buckets(requested.into(), decode_graphs,
        u32::try_from(decode_rows)?, full, ranks).map_err(anyhow::Error::msg)?;
    // Planned implies graphs on with a non-zero reserve: the engine's `Captured` state.
    Ok(planned && resolve_launch(requested, true, decode_rows, full, probe)?)
}

/// The engine's resolution (`active`) against the census admission charged. Admission
/// resolved the same rule on the same package, so they differ only on a probe bug.
/// Exact-row graphs inside the bucketed census (under half their working set) would
/// evict and recapture every step: fail closed. Bucketed graphs inside the larger
/// exact-row census only waste reserve: warn.
pub(crate) fn check_charged(active: bool, charged: bool) -> Result<()> {
    anyhow::ensure!(active || !charged,
        "Muse decode graphs resolved exact rows on the bound programs, but admission charged the bucketed \
         census; set DECODE_GRAPH_BUCKETS=off to admit exact-row graphs");
    if active != charged {
        tracing::warn!(active, charged, "Muse bucketed decode graphs run inside the exact-row census admission charged");
    }
    Ok(())
}

thread_local! {
    // Set only while a bucketed section records or runs on this (engine) thread;
    // every launch inside reads it. `None` everywhere else.
    static LIVE: Cell<Option<cuteafd_ffi::DecodeStepHeaderDeviceRef>> = const { Cell::new(None) };
}

/// Owner-backed 16-byte `DecodeStepHeader` of the bucketed section in progress on this thread.
pub(crate) fn current_header() -> Option<cuteafd_ffi::DecodeStepHeaderDeviceRef> { LIVE.with(Cell::get) }

/// The `live_rows_ptr` of the bucketed section in progress on this thread, or null.
pub(crate) fn current() -> *const u32 {
    current_header().map_or(std::ptr::null(), cuteafd_ffi::DecodeStepHeaderDeviceRef::live_rows_ptr)
}

/// Restores the previous step header on drop, also on an early return.
#[must_use = "the live header resets when the scope drops"]
pub(crate) struct Scope(Option<cuteafd_ffi::DecodeStepHeaderDeviceRef>);
impl Drop for Scope {
    fn drop(&mut self) { LIVE.with(|live| live.set(self.0)); }
}

/// Points every launch on this thread at `header` until the scope drops.
pub(crate) fn scope(header: Option<cuteafd_ffi::DecodeStepHeaderDeviceRef>) -> Scope {
    Scope(LIVE.with(|live| live.replace(header)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ready() -> LiveDecodeRequirements { LiveDecodeRequirements::checked(Vec::new(), Vec::new()) }

    #[test]
    fn graph_rows_round_up_inside_the_decode_width_only() {
        for rows in [1, 5, 33, 64, 65, 2048] { assert_eq!(graph_rows(None, rows), rows); }
        for (rows, rung) in [(1, 1), (2, 4), (4, 4), (5, 8), (9, 16), (17, 32), (33, 48), (49, 64), (64, 64)] {
            assert_eq!(graph_rows(Some(64), rows), rung, "rows={rows}");
        }
        assert_eq!(graph_rows(Some(64), 65), 65);
        assert_eq!(graph_rows(Some(24), 17), 24);
        assert_eq!(graph_rows(Some(64), 0), 0);
        for max_rows in [1, 4, 16, 24, 48, 64] {
            let rungs = ladder(max_rows);
            for rows in 1..=max_rows {
                let key = graph_rows(Some(max_rows), rows);
                assert!(rungs.contains(&key) && key >= rows, "rows={rows} max={max_rows}");
            }
        }
        assert_eq!(ladder(64), [1, 4, 8, 16, 32, 48, 64]);
        assert_eq!(ladder(24), [1, 4, 8, 16, 24]);
    }

    #[test]
    fn startup_prewarm_captures_each_bucket_once() {
        let selected = [(1, false), (2, false), (3, true), (4, false), (46, true), (47, false), (64, false)];
        let key = |bucketed| move |rows| graph_rows(bucketed, rows);
        assert_eq!(startup_rows(key(None), &selected), selected);
        let once = startup_rows(key(Some(64)), &selected);
        assert_eq!(once, [(1, false), (4, true), (47, true), (64, false)]);
        let keys: Vec<_> = once.iter().map(|&(rows, _)| graph_rows(Some(64), rows)).collect();
        assert_eq!(keys, [1, 4, 48, 64]);
    }

    #[test]
    fn program_geometry_edges_feed_the_threshold_registry() {
        let geometry = serde_json::json!({"skinny_rows": 0, "exact_row_cap": 2147483647,
            "tiles_by_rows": [[8, [64, 64]], [24, [64, 128]]], "decode_rows": 64});
        assert_eq!(program_edges(&geometry, 64), [8, 24]);
        assert!(program_edges(&serde_json::json!({"width": 8192}), 64).is_empty());
        let rungs = ladder(64);
        check_bucket_thresholds(&rungs, &thresholds(&[8, 16, 32, 48], &[1, 4])).unwrap();
        let error = check_bucket_thresholds(&rungs, &thresholds(&[], &[24])).unwrap_err().to_string();
        assert!(error.contains("muse_spark.core_projection") && error.contains("24"), "{error}");
    }

    #[test]
    fn wide_decode_and_bms_pages_are_ineligible() {
        use cuteafd_core::GqaRowServingLayout::{Bf16, I4m, I8, I8I4m};
        assert!(ineligible(64, I8).is_empty() && ineligible(1, Bf16).is_empty());
        assert!(ineligible(65, I8)[0].contains("DECODE_ROWS=65"));
        for bms in [I4m, I8I4m] { assert!(ineligible(64, bms)[0].contains("BMS"), "{bms:?}"); }
        assert_eq!(ineligible(128, I4m).len(), 2);
    }

    #[test]
    fn resolver_follows_the_shared_rules() {
        assert_eq!(effective_mode(DecodeGraphBuckets::Auto, false), DecodeGraphBuckets::Off);
        assert_eq!(effective_mode(DecodeGraphBuckets::Auto, true), DecodeGraphBuckets::Auto);
        assert_eq!(effective_mode(DecodeGraphBuckets::On, false), DecodeGraphBuckets::On);
        // Off and an unqualified auto never probe.
        for (mode, qualified) in [(DecodeGraphBuckets::Off, true), (DecodeGraphBuckets::Auto, false)] {
            assert!(!resolve(mode, qualified, true, 64, || panic!("{mode:?} probed"), &[]).unwrap());
        }
        assert!(resolve(DecodeGraphBuckets::On, false, true, 64, ready, &[]).unwrap());
        assert!(resolve(DecodeGraphBuckets::Auto, true, true, 64, ready, &[]).unwrap());
        // On fails closed; a qualified auto falls back.
        let error = resolve(DecodeGraphBuckets::On, true, false, 64, ready, &[]).unwrap_err().to_string();
        assert!(error.contains("--decode-graphs true") && error.contains(FAMILY), "{error}");
        let error = resolve(DecodeGraphBuckets::On, true, DecodeGraphState::NoReserve, 64, ready, &[])
            .unwrap_err().to_string();
        assert!(error.contains("GPU_GRAPH_RESERVE"), "{error}");
        let missing = || LiveDecodeRequirements::checked(Vec::new(), vec!["muse_input_norm_live".into()]);
        let error = resolve(DecodeGraphBuckets::On, true, true, 64, missing, &[]).unwrap_err().to_string();
        assert!(error.contains("muse_input_norm_live"), "{error}");
        assert!(!resolve(DecodeGraphBuckets::Auto, true, true, 64, missing, &[]).unwrap());
        let wide = || LiveDecodeRequirements::checked(ineligible(128, cuteafd_core::GqaRowServingLayout::I8), Vec::new());
        assert!(resolve(DecodeGraphBuckets::On, true, true, 128, wide, &[]).is_err());
        assert!(!resolve(DecodeGraphBuckets::Auto, true, true, 128, wide, &[]).unwrap());
        let straddled = thresholds(&[24], &[]);
        assert!(resolve(DecodeGraphBuckets::On, true, true, 64, ready, &straddled).is_err());
        assert!(!resolve(DecodeGraphBuckets::Auto, true, true, 64, ready, &straddled).unwrap());
        assert!(!TAIL_CAPTURE_POLICY.captures_in_bucketed_graph());
    }

    #[test]
    fn planner_and_engine_agree_on_every_launch_shape() {
        use cuteafd_core::GqaRowServingLayout::{I4m, I8};
        use cuteafd_loader::serving_capacity::{decode_graph_buckets::BucketsMode, muse_graphs::buckets};
        for mode in [DecodeGraphBuckets::Off, DecodeGraphBuckets::Auto, DecodeGraphBuckets::On] {
            for graphs in [false, true] {
                for rows in [1usize, 16, 64, 65, 128] {
                    for full in [I8, I4m] {
                        let reasons = ineligible(rows, full);
                        let engine = resolve(mode, QUALIFIED, graphs, rows,
                            || LiveDecodeRequirements::checked(reasons.clone(), Vec::new()), &[]);
                        let planned = buckets(BucketsMode::from(mode), graphs, rows as u32, full, 1);
                        match (engine, planned) {
                            (Ok(engine), Ok(planned)) => assert_eq!(engine, planned, "{mode:?} {graphs} {rows} {full:?}"),
                            (Err(_), Err(_)) => (),
                            (engine, planned) => panic!("{mode:?} {graphs} {rows} {full:?}: {engine:?} vs {planned:?}"),
                        }
                    }
                }
            }
        }
    }

    /// #693: admission charges the census of the mode the engine runs. A qualified
    /// `auto` whose package lacks a twin or straddles a route edge used to charge the
    /// bucketed census while the engine fell back to exact rows inside it.
    #[test]
    fn admission_charges_the_census_of_the_mode_the_engine_runs() {
        use cuteafd_core::GqaRowServingLayout::{I4m, I8};
        use cuteafd_loader::serving_capacity::muse_graphs::policy;
        use DecodeGraphBuckets::{Auto, Off, On};
        let ready = Probe { missing: Vec::new(), program_edges: vec![16, 8, 16], core_edges: vec![4, 1] };
        let missing = Probe { missing: vec!["muse_input_norm_live".into()], ..ready.clone() };
        let straddled = Probe { core_edges: vec![24], ..ready.clone() };
        cuteafd_core::memory_policy::MemoryPolicy::default().scoped(|| {
            for (probe, bucketed) in [(&ready, true), (&missing, false), (&straddled, false)] {
                for ranks in [1, 2] {
                    let charged = admitted_buckets(Auto, true, 64, I8, ranks, probe).unwrap();
                    let active = resolve_launch(Auto, true, 64, I8, probe).unwrap();
                    assert_eq!((charged, active), (bucketed, bucketed), "{probe:?} ranks {ranks}");
                    check_charged(active, charged).unwrap();
                }
            }
            // Measured bucketed layouts: the fallback attaches with the exact-row census,
            // not the bucketed one (under half of it) it used to evict within.
            for (ranks, onboard, rank) in [(1, 0, 0), (2, 9, 0), (2, 9, 1)] {
                let reserve = |probe: &Probe| policy(ranks, onboard, rank, true,
                    admitted_buckets(Auto, true, 64, I8, ranks, probe).unwrap()).unwrap().bytes;
                let exact = policy(ranks, onboard, rank, true, false).unwrap().bytes;
                assert_eq!(reserve(&missing), exact);
                assert_eq!(reserve(&straddled), exact);
                assert!(reserve(&ready) < exact / 2, "{ranks}/{onboard}/{rank}");
            }
        });
        // `on` fails at admission, before any weight loads, naming what is missing.
        let error = admitted_buckets(On, true, 64, I8, 1, &missing).unwrap_err().to_string();
        assert!(error.contains("muse_input_norm_live"), "{error}");
        let error = admitted_buckets(On, true, 64, I8, 1, &straddled).unwrap_err().to_string();
        assert!(error.contains("24"), "{error}");
        assert!(admitted_buckets(On, true, 64, I8, 2, &ready).unwrap());
        // Off, eager decode and ineligible launches never charge the bucketed census.
        assert!(!admitted_buckets(Off, true, 64, I8, 1, &ready).unwrap());
        assert!(!admitted_buckets(Auto, false, 64, I8, 1, &ready).unwrap());
        assert!(!admitted_buckets(Auto, true, 128, I8, 1, &ready).unwrap());
        assert!(!admitted_buckets(Auto, true, 64, I4m, 1, &ready).unwrap());
        // The engine refuses exact rows inside a bucketed charge instead of thrashing.
        let error = check_charged(false, true).unwrap_err().to_string();
        assert!(error.contains("DECODE_GRAPH_BUCKETS=off"), "{error}");
        for (active, charged) in [(false, false), (true, true), (true, false)] { check_charged(active, charged).unwrap(); }
    }

    #[test]
    fn the_scope_restores_the_previous_header() {
        assert!(current().is_null() && current_header().is_none());
        #[repr(C, align(16))]
        struct Plane([u8; 16]);
        let plane = Plane([0; 16]);
        let header = cuteafd_ffi::DecodeStepHeaderDeviceRef::from_buffer(cuteafd_ffi::CuteafdDeviceBuffer {
            ptr: (&plane as *const Plane).cast_mut().cast(), bytes: 16, device_id: 0, flags: 0 }).unwrap();
        {
            let _outer = scope(Some(header));
            assert_eq!(current(), header.live_rows_ptr());
            {
                let _inner = scope(None);
                assert!(current().is_null());
            }
            assert_eq!(current_header(), Some(header));
            std::thread::spawn(|| assert!(current().is_null())).join().unwrap();
        }
        assert!(current().is_null());
    }
}
