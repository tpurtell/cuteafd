//! Ergo zero-waste `*d_live_rows` bucketed decode graphs (#300 W2): the
//! family's use of the shared `--decode-graph-buckets` switch
//! (`shared::decode_graph`), its route threshold registry, the live ABI probe
//! and the thread's live-row pointer every captured section launches with.
//!
//! Bucketed: every rank-local section (`graphs::Section`) except the head.
//! A section graph captured at rung `B` replays for every live count `1..=B`.
//! Inside a decode/verify section each AOT program launches its `{name}_live`
//! twin, the BF16 core projections their static `_live` twins, the router
//! `cuteafd_ergo_router_select_live` and the ReLU2, F32 add, narrow and shared
//! add their native live kernels, all at `B` rows with the rank's
//! `DecodeStepHeader` (the decode bank's `step_header` plane, uploaded per step
//! on the rank stream with the metadata, `Mounted::begin`) as `live_rows_ptr`.
//! Outside the graphs everything runs at the host live count: the embedding,
//! the Spark wire send and land, and every TP2 peer push, which ships only the
//! live rows. The head, greedy and sampling follow the shared
//! [`BucketedTailCapturePolicy::ExactRowOutsideGraph`] rule: an eager exact-row
//! launch at the live count after the last bucketed section.
//!
//! Not zero-waste yet (the probe reports them ineligible, so `on` fails closed
//! and `auto` keeps the padded ladder): the static FP8 core (fp8-compact view;
//! sparkinfer's `Fp8Projection` prefill route takes no `live_rows_ptr`) and the
//! static trellis core (MC K6/K8 views; `trellis_linear_static` has no live
//! route, nor does the K-split F32 meet).
//!
//! Contract (sparkinfer `b12x/_lib/live_rows.py`): the live count bounds early
//! exit, row skips and masked stores only; the bucket picks every route. Every
//! route edge therefore sits on a ladder rung, checked by the registered
//! thresholds below, so an eager exact-row run and a bucketed replay agree.
use anyhow::Result;
use crate::shared::decode_graph::{check_bucket_thresholds, resolve_decode_graph_buckets_with_preflight, BucketReason,
    zero_waste_row_buckets, BucketedTailCapturePolicy, DecodeGraphBuckets, DecodeGraphState,
    LiveDecodeRequirements, ProjectionThreshold};
use std::cell::Cell;

/// Family name the shared resolver logs and errors with.
pub(crate) const FAMILY: &str = "ergo";

/// Whether Ergo bucketed decode graphs have cleared bitwise `spec == decode`,
/// fidelity, graph VRAM and ABBA qualification. Until then the default `auto`
/// keeps Ergo's padded ladder; only an explicit `on` captures live buckets.
pub(crate) const QUALIFIED: bool = false;

/// Head, greedy and sampling stay outside the bucketed graphs at exact rows.
pub(crate) const TAIL_CAPTURE_POLICY: BucketedTailCapturePolicy =
    BucketedTailCapturePolicy::ExactRowOutsideGraph;

/// The mode Ergo resolves: `auto` on an unqualified family stays off.
pub(crate) fn effective_mode(requested: DecodeGraphBuckets, qualified: bool) -> DecodeGraphBuckets {
    match requested {
        DecodeGraphBuckets::Auto if !qualified => DecodeGraphBuckets::Off,
        mode => mode,
    }
}

/// The rungs a lane admitted to `max_rows` captures: the shared rungs below
/// `max_rows`, then `max_rows` itself, where `zero_waste_row_bucket` clamps.
/// `graphs::bucket_rows` over this ladder is the one key function: decode and
/// verify lookups and the startup prewarm key through it.
pub(crate) fn ladder(max_rows: usize) -> Vec<usize> {
    debug_assert!(max_rows > 0);
    let mut rungs: Vec<usize> = zero_waste_row_buckets(max_rows).iter().copied()
        .filter(|&rung| rung < max_rows).collect();
    rungs.push(max_rows);
    rungs
}

/// Every row-count route edge reached inside an Ergo decode/verify section that
/// a bucket could straddle. The BF16 static projections, attention, residual,
/// router and native element kernels are per-row with no edge; the local and
/// Spark EXL3 experts select by nearest compiled row capacity
/// (`Exl3RowPolicy::Nearest` at 1, 16 and 80).
pub(crate) fn route_thresholds(has_exl3: bool) -> Vec<ProjectionThreshold> {
    if !has_exl3 { return Vec::new(); }
    [1, 16, 80].into_iter().map(|skinny_rows| ProjectionThreshold { name: "ergo.exl3", skinny_rows }).collect()
}

/// Resolves `--decode-graph-buckets` through the shared resolver on the banks'
/// [`DecodeGraphState`]. `on` fails closed on `--decode-graphs false`, a zero
/// graph reserve on every rank, an ineligible core, a missing `*_live` program
/// or symbol and a straddled route; `auto` stays off until [`QUALIFIED`]. Off
/// and unqualified `auto` return before `requirements` probes anything.
pub(crate) fn resolve(requested: DecodeGraphBuckets, qualified: bool, graphs: impl Into<DecodeGraphState>,
    max_rows: usize, has_exl3: bool, requirements: impl FnOnce() -> LiveDecodeRequirements) -> Result<bool> {
    let mode = effective_mode(requested, qualified);
    if mode != requested {
        tracing::info!(family = FAMILY, ?requested, "decode graph buckets: auto keeps the padded ladder until Ergo qualifies");
    }
    let active = resolve_decode_graph_buckets_with_preflight(FAMILY, requested, graphs, &ladder(max_rows),
        (mode != requested).then_some(BucketReason::FamilyUnqualified), requirements,
        |buckets| check_bucket_thresholds(buckets, &route_thresholds(has_exl3)))?;
    if active { TAIL_CAPTURE_POLICY.validate("ergo head/greedy/sampling", None)?; }
    Ok(active)
}

thread_local! {
    // Set only while a bucketed decode section runs on this (engine) thread;
    // every launch inside reads it. Null everywhere else.
    static LIVE: Cell<*const u32> = const { Cell::new(std::ptr::null()) };
}

/// The `live_rows_ptr` of the bucketed section in progress on this thread, or null.
pub(crate) fn current() -> *const u32 { LIVE.with(Cell::get) }

/// Restores the previous pointer on drop, also on an early return.
#[must_use = "the live pointer resets when the scope drops"]
pub(crate) struct Scope(*const u32);
impl Drop for Scope {
    fn drop(&mut self) { LIVE.with(|live| live.set(self.0)); }
}

/// Points every launch on this thread at `live_rows` until the scope drops.
pub(crate) fn scope(live_rows: *const u32) -> Scope { Scope(LIVE.with(|live| live.replace(live_rows))) }

/// Bytes of `rows` rows of `row_bytes` a TP2 push ships: the live rows only when
/// the step is bucketed, otherwise every executed row.
pub(crate) fn push_bytes(live: Option<usize>, rows: usize, row_bytes: usize) -> usize {
    live.unwrap_or(rows).min(rows) * row_bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ready() -> LiveDecodeRequirements { LiveDecodeRequirements::checked(Vec::new(), Vec::new()) }

    #[test]
    fn auto_stays_off_until_qualified_and_off_never_probes() {
        assert_eq!(DecodeGraphBuckets::default(), DecodeGraphBuckets::Auto);
        assert!(!QUALIFIED);
        assert_eq!(effective_mode(DecodeGraphBuckets::Auto, false), DecodeGraphBuckets::Off);
        assert_eq!(effective_mode(DecodeGraphBuckets::Auto, true), DecodeGraphBuckets::Auto);
        assert_eq!(effective_mode(DecodeGraphBuckets::On, false), DecodeGraphBuckets::On);
        assert_eq!(effective_mode(DecodeGraphBuckets::Off, true), DecodeGraphBuckets::Off);
        let probed = Cell::new(false);
        let watch = || { probed.set(true); ready() };
        assert!(!resolve(DecodeGraphBuckets::Auto, QUALIFIED, true, 64, true, watch).unwrap());
        assert!(!probed.get(), "unqualified auto never probes or captures buckets");
        let probed = Cell::new(false);
        let watch = || { probed.set(true); ready() };
        assert!(!resolve(DecodeGraphBuckets::Off, true, true, 64, true, watch).unwrap());
        assert!(!probed.get(), "off never probes");
        // Neither probes on any graph state: no twin is looked up, let alone loaded.
        for graphs in [DecodeGraphState::Captured, DecodeGraphState::NoReserve, DecodeGraphState::Off] {
            for mode in [DecodeGraphBuckets::Auto, DecodeGraphBuckets::Off] {
                assert!(!resolve(mode, QUALIFIED, graphs, 64, true, || panic!("{mode:?} probed")).unwrap());
            }
        }
        // A qualified auto and an explicit on admit both views at every decode width.
        for max_rows in [1, 4, 24, 32, 64] {
            for exl3 in [false, true] {
                assert!(resolve(DecodeGraphBuckets::On, QUALIFIED, true, max_rows, exl3, ready).unwrap());
                assert!(resolve(DecodeGraphBuckets::Auto, true, true, max_rows, exl3, ready).unwrap());
            }
        }
        assert!(!TAIL_CAPTURE_POLICY.captures_in_bucketed_graph());
    }

    #[test]
    fn on_fails_closed_and_auto_falls_back() {
        let error = resolve(DecodeGraphBuckets::On, QUALIFIED, false, 64, true, ready).unwrap_err().to_string();
        assert!(error.contains("--decode-graphs true") && error.contains(FAMILY), "{error}");
        assert!(!resolve(DecodeGraphBuckets::Auto, true, false, 64, true, ready).unwrap());
        // A zero reserve on every rank runs decode eagerly: `on` fails closed, `auto` stays exact.
        let error = resolve(DecodeGraphBuckets::On, QUALIFIED, DecodeGraphState::NoReserve, 64, true, ready)
            .unwrap_err().to_string();
        assert!(error.contains("GPU_GRAPH_RESERVE") && error.contains(FAMILY), "{error}");
        assert!(!resolve(DecodeGraphBuckets::Auto, true, DecodeGraphState::NoReserve, 64, true, ready).unwrap());
        // The banks' state is the effective one: zero on every rank is no reserve.
        use cuteafd_loader::placement::graph_reserve::disabled;
        assert_eq!(DecodeGraphState::effective(true, [disabled(0), disabled(1)]), DecodeGraphState::NoReserve);
        assert_eq!(DecodeGraphState::effective(false, Vec::new()), DecodeGraphState::Off);
        let missing = || LiveDecodeRequirements::checked(Vec::new(),
            vec!["ergo_attention_norm_pre_live".into(), "cuteafd_ergo_router_select_live".into()]);
        let error = resolve(DecodeGraphBuckets::On, QUALIFIED, true, 64, true, missing).unwrap_err().to_string();
        assert!(error.contains("ergo_attention_norm_pre_live") && error.contains("cuteafd_ergo_router_select_live"), "{error}");
        assert!(!resolve(DecodeGraphBuckets::Auto, true, true, 64, true, missing).unwrap());
        let ineligible = || LiveDecodeRequirements::ineligible("static FP8 core");
        let error = resolve(DecodeGraphBuckets::On, QUALIFIED, true, 64, false, ineligible).unwrap_err().to_string();
        assert!(error.contains("static FP8 core"), "{error}");
        assert!(!resolve(DecodeGraphBuckets::Auto, true, true, 64, false, ineligible).unwrap());
        // Rows above the ladder: a wider admitted EXL3 lane would jump 64 -> 96
        // across the 80-row nearest-capacity edge.
        let error = resolve(DecodeGraphBuckets::On, QUALIFIED, true, 128, true, ready).unwrap_err().to_string();
        assert!(error.contains("ergo.exl3") && error.contains("80"), "{error}");
        assert!(!resolve(DecodeGraphBuckets::Auto, true, true, 128, true, ready).unwrap());
        assert!(resolve(DecodeGraphBuckets::On, QUALIFIED, true, 128, false, ready).unwrap());
    }

    #[test]
    fn ladder_is_the_shared_ladder_clamped_and_every_edge_is_a_rung() {
        use cuteafd_loader::serving_capacity::decode_graph_buckets::ZERO_WASTE_ROW_BUCKETS;
        assert_eq!(ladder(64), ZERO_WASTE_ROW_BUCKETS);
        assert_eq!(ladder(cuteafd_loader::families::ergo::lane::MAX_DECODE_ROWS), [1, 4, 8, 16, 32, 48, 64, 96, 128]);
        assert_eq!(ladder(24), [1, 4, 8, 16, 24]);
        assert_eq!(ladder(1), [1]);
        for max_rows in 1..=64 {
            check_bucket_thresholds(&ladder(max_rows), &route_thresholds(true)).unwrap_or_else(|error| panic!("max_rows={max_rows}: {error:#}"));
            for edge in route_thresholds(true) {
                assert!(edge.skinny_rows >= max_rows || ladder(max_rows).contains(&edge.skinny_rows),
                    "{} {} straddled at {max_rows}", edge.name, edge.skinny_rows);
            }
        }
        assert!(route_thresholds(false).is_empty());
        assert!(check_bucket_thresholds(&[1, 4, 8, 32], &route_thresholds(true)).unwrap_err().to_string().contains("16"));
    }

    #[test]
    fn the_capture_key_and_the_lookup_key_are_one_function() {
        use crate::shared::decode_graph::zero_waste_row_bucket;
        for max_rows in [1, 4, 16, 24, 48, 64] {
            let rungs = ladder(max_rows);
            for rows in 1..=max_rows {
                // Lookup: `JoinedGraphs::bucket_rows` keys a live count through
                // `graphs::bucket_rows` over the ladder; it is the shared bucket.
                let key = super::super::graphs::bucket_rows(rows, &rungs);
                assert_eq!(key, zero_waste_row_bucket(rows, max_rows), "rows={rows} max={max_rows}");
                assert!(rungs.contains(&key) && key >= rows);
            }
            // Startup: each rung is reached by its own width, so prewarm warms each once.
            for &rung in &rungs {
                assert_eq!(super::super::graphs::bucket_rows(rung, &rungs), rung);
            }
        }
    }

    #[test]
    fn the_scope_restores_the_previous_pointer() {
        assert!(current().is_null());
        let word = 7u32;
        {
            let _outer = scope(&word);
            assert_eq!(current(), &word as *const u32);
            {
                let _inner = scope(std::ptr::null());
                assert!(current().is_null());
            }
            assert_eq!(current(), &word as *const u32);
        }
        assert!(current().is_null());
    }

    #[test]
    fn tp2_pushes_ship_only_live_rows_when_bucketed() {
        assert_eq!(push_bytes(None, 8, 100), 800);
        assert_eq!(push_bytes(Some(5), 8, 100), 500);
        assert_eq!(push_bytes(Some(8), 8, 100), 800);
    }
}
