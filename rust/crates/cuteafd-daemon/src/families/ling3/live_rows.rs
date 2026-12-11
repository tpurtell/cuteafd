//! Ling zero-waste bucketed decode graphs: the family's use of the shared
//! `--decode-graph-buckets` switch (`shared::decode_graph`).
//!
//! Exact-row keys are the default: a section captured at `rows` replays for
//! that live count only. Bucketed, a section captured at rung `B` replays for
//! every live count `1..=B`: each launch inside is the program's `*_live` twin
//! (bound by name, `programs::LingPrograms::live`) or a native live kernel, at
//! `B` rows, with the decode workspace's `step_header` plane as
//! `live_rows_ptr`. The header is uploaded on the rank stream with the step's
//! tables. Padded rows carry [`shared::decode_graph::masked_row`] sentinels, so
//! they address no KDA slot and no MLA record.
//!
//! Outside the graphs everything runs at the host live count: the embedding,
//! the Spark send and landing, the RTX expert owner and every pair push. The
//! head follows [`BucketedTailCapturePolicy::ExactRowOutsideGraph`].
//!
//! Every Ling decode kernel is one route at any row count (GEMV FP8
//! projections at the `DECODE_ROWS` capacity, per-row KDA and MLA), so a
//! bucket straddles no route edge and the threshold registry is empty. The
//! routed experts run outside the graphs at the live count.
use crate::shared::decode_graph::{check_bucket_thresholds, resolve_decode_graph_buckets_with_preflight,
    zero_waste_row_buckets, BucketReason, BucketedTailCapturePolicy, DecodeGraphBuckets, DecodeGraphState,
    LiveDecodeRequirements, ProjectionThreshold};
use anyhow::Result;

/// Family name the shared resolver logs and errors with.
pub(crate) const FAMILY: &str = "ling3";

/// Whether Ling bucketed decode graphs have cleared bitwise `spec == decode`, fidelity,
/// graph VRAM and ABBA qualification on hardware. Until then the default `auto` keeps
/// exact-row keys; only an explicit `on` captures live buckets.
pub(crate) const QUALIFIED: bool = false;

/// The final norm's consumers (head, greedy, sampling) stay outside the graphs at exact rows.
pub(crate) const TAIL_CAPTURE_POLICY: BucketedTailCapturePolicy = BucketedTailCapturePolicy::ExactRowOutsideGraph;

/// The mode Ling resolves: `auto` on an unqualified family stays off.
pub(crate) fn effective_mode(requested: DecodeGraphBuckets, qualified: bool) -> DecodeGraphBuckets {
    match requested {
        DecodeGraphBuckets::Auto if !qualified => DecodeGraphBuckets::Off,
        mode => mode,
    }
}

/// The rungs a `max_rows` launch captures: the shared rungs below it, then `max_rows`.
pub(crate) fn ladder(max_rows: usize) -> Vec<usize> {
    let mut rungs: Vec<usize> = zero_waste_row_buckets(max_rows).iter().copied().filter(|&rung| rung < max_rows).collect();
    rungs.push(max_rows);
    rungs
}

/// Row-count route edges inside a Ling decode section a bucket could straddle: none.
pub(crate) fn route_thresholds() -> Vec<ProjectionThreshold> { Vec::new() }

/// Resolve `--decode-graph-buckets` through the shared resolver on the banks' effective
/// [`DecodeGraphState`]. `on` fails closed on `--decode-graphs false`, a zero graph reserve on
/// every rank and a missing `*_live` program; `auto` stays off until [`QUALIFIED`]. Off and
/// unqualified `auto` return before `requirements` probes anything.
pub(crate) fn resolve(requested: DecodeGraphBuckets, qualified: bool, graphs: impl Into<DecodeGraphState>,
    max_rows: usize, requirements: impl FnOnce() -> LiveDecodeRequirements) -> Result<bool> {
    let mode = effective_mode(requested, qualified);
    if mode != requested {
        tracing::info!(family = FAMILY, ?requested, "decode graph buckets: auto keeps exact-row keys until Ling qualifies");
    }
    let active = resolve_decode_graph_buckets_with_preflight(FAMILY, requested, graphs, &ladder(max_rows),
        (mode != requested).then_some(BucketReason::FamilyUnqualified), requirements,
        |buckets| check_bucket_thresholds(buckets, &route_thresholds()))?;
    if active { TAIL_CAPTURE_POLICY.validate("ling3 head/greedy/sampling", None)?; }
    Ok(active)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader::placement::graph_reserve::{disabled, resolve_envelope};
    use std::cell::Cell;

    fn ready() -> LiveDecodeRequirements { LiveDecodeRequirements::checked(Vec::new(), Vec::new()) }

    #[test]
    fn auto_stays_exact_until_qualified_and_off_never_probes() {
        assert!(!QUALIFIED);
        assert_eq!(effective_mode(DecodeGraphBuckets::Auto, false), DecodeGraphBuckets::Off);
        assert_eq!(effective_mode(DecodeGraphBuckets::Auto, true), DecodeGraphBuckets::Auto);
        assert_eq!(effective_mode(DecodeGraphBuckets::On, false), DecodeGraphBuckets::On);
        for graphs in [DecodeGraphState::Captured, DecodeGraphState::NoReserve, DecodeGraphState::Off] {
            for mode in [DecodeGraphBuckets::Auto, DecodeGraphBuckets::Off] {
                assert!(!resolve(mode, QUALIFIED, graphs, 64, || panic!("{mode:?} probed")).unwrap());
            }
        }
        let probed = Cell::new(false);
        for max_rows in [1, 16, 64, 128] {
            assert!(resolve(DecodeGraphBuckets::On, QUALIFIED, true, max_rows, || { probed.set(true); ready() }).unwrap());
            assert!(resolve(DecodeGraphBuckets::Auto, true, true, max_rows, ready).unwrap());
        }
        assert!(probed.get());
        assert!(!TAIL_CAPTURE_POLICY.captures_in_bucketed_graph());
    }

    /// The effective graph state is the banks': the flag and each rank's resolved reserve.
    #[test]
    fn on_fails_closed_on_the_effective_graph_state_and_missing_twins() {
        let reserve = |rank| resolve_envelope(None, None, None, rank, 256 << 20).unwrap();
        assert_eq!(DecodeGraphState::effective(true, [reserve(0), reserve(1)]), DecodeGraphState::Captured);
        assert_eq!(DecodeGraphState::effective(true, [disabled(0), reserve(1)]), DecodeGraphState::Captured);
        let none = DecodeGraphState::effective(true, [disabled(0), disabled(1)]);
        assert_eq!(none, DecodeGraphState::NoReserve);
        let off = DecodeGraphState::effective(false, [reserve(0)]);
        assert_eq!(off, DecodeGraphState::Off);
        let error = resolve(DecodeGraphBuckets::On, QUALIFIED, off, 64, ready).unwrap_err().to_string();
        assert!(error.contains("--decode-graphs true") && error.contains(FAMILY), "{error}");
        let error = resolve(DecodeGraphBuckets::On, QUALIFIED, none, 64, ready).unwrap_err().to_string();
        assert!(error.contains("GPU_GRAPH_RESERVE") && error.contains(FAMILY), "{error}");
        assert!(!resolve(DecodeGraphBuckets::Auto, true, none, 64, ready).unwrap());
        let missing = || LiveDecodeRequirements::checked(Vec::new(), vec!["ling32_rmsnorm_h4096_live".into()]);
        let error = resolve(DecodeGraphBuckets::On, QUALIFIED, true, 64, missing).unwrap_err().to_string();
        assert!(error.contains("ling32_rmsnorm_h4096_live"), "{error}");
        assert!(!resolve(DecodeGraphBuckets::Auto, true, true, 64, missing).unwrap());
    }

    /// The capture key and the lookup key are one function over the shared ladder.
    #[test]
    fn the_ladder_is_the_shared_one_clamped_to_decode_rows() {
        use crate::shared::decode_graph::zero_waste_row_bucket;
        assert_eq!(ladder(64), [1, 4, 8, 16, 32, 48, 64]);
        assert_eq!(ladder(128), [1, 4, 8, 16, 32, 48, 64, 96, 128]);
        assert_eq!(ladder(24), [1, 4, 8, 16, 24]);
        for max_rows in [1, 24, 64, 128] {
            let rungs = ladder(max_rows);
            check_bucket_thresholds(&rungs, &route_thresholds()).unwrap();
            for rows in 1..=max_rows {
                let key = super::super::graphs::bucket_rows(rows, &rungs);
                assert_eq!(key, zero_waste_row_bucket(rows, max_rows), "rows={rows} max={max_rows}");
            }
        }
    }
}
