//! LFM3 zero-waste `*d_live_rows` bucketed decode graphs (#322, #300 W2): the
//! family's use of the shared `--decode-graph-buckets` switch
//! (`shared::decode_graph`), its route threshold registry, the live twin probe
//! and the thread's live scope every launch of a bucketed step reads.
//!
//! With `on`, a graphed decode step pads its live rows to the shared ladder
//! (clamped at `DECODE_ROWS`) instead of the padded ladder, uploads one `DecodeStepHeader` per rank on the rank stream
//! (`Workspace::upload_header`) and launches every program of the step through
//! its `{name}_live` twin (`programs::Twin`) with the header as
//! `live_rows_ptr`: embedding, norms, BF16 projections, short conv, QKVG post,
//! full and sliding gated attention and the `lfm3_dense_nvfp4` W4A4 FFN, so
//! rows `live..bucket` do no work. The header upload and the live scope
//! precede the TP1/TP2 split (`Engine::verify_and_head_with`), and every step
//! keys its whole-step graph by bucket, never by live count. The head segment
//! (last post-FFN residual with the final norm, then the vocabulary
//! projection) stays inside that whole-step graph on its live twins
//! ([`TAIL_CAPTURE_POLICY`]): TP1 widens BF16 -> F32 after its executable at
//! the live count; a TP2 pair gathers and widens its bucket rows in-graph.
//! Padded rows keep the `-1` sentinels of `Tables::new` (`batch.rs`), so the
//! conv-state, full KV and SWA ring stores skip them even on an exact program.
//!
//! Not zero-waste yet: the TP2 peer reductions, head gather and widen ship
//! bucket rows.
//!
//! Contract (sparkinfer `b12x/_lib/live_rows.py`): the live count bounds early
//! exit, row skips and masked stores only; the bucket picks every route. Every
//! route edge therefore sits on a ladder rung, checked by the registered
//! thresholds below, so a live row of a bucketed replay keeps the bits of an
//! exact-row launch.
use super::rank::DECODE_SPLITS;
use crate::shared::decode_graph::{check_bucket_thresholds, resolve_decode_graph_buckets_with_preflight, BucketReason,
    zero_waste_row_bucket, zero_waste_row_buckets, BucketedTailCapturePolicy, DecodeGraphBuckets, DecodeGraphState,
    LiveDecodeRequirements, LiveTailEvidence, ProjectionThreshold};
use anyhow::Result;
use std::cell::Cell;

/// Family name the shared resolver logs and errors with.
pub const FAMILY: &str = "lfm3";

/// The head segment stays in its bucketed whole-step graph: both of its programs
/// run their live twins. TP1 widens after the graph at the live count.
pub const TAIL_CAPTURE_POLICY: BucketedTailCapturePolicy = BucketedTailCapturePolicy::LiveInsideGraph;

/// The bitwise gate the in-graph head segment cites: SparkInfer's #367 twin
/// suite holds every LFM3 `*_live` program bitwise equal to its exact program
/// at every live count of every bucket, under graph replay. LFM3 has no
/// drafter, so `spec == decode` is decode itself.
pub const HEAD_BITWISE_GATE: &str =
    "sparkinfer tests/integration/test_lfm3_live_rows_367_aot.py (#367 live == exact twins, graph replay)";

/// The mode LFM3 resolves: `auto` on an unqualified family stays off.
pub fn effective_mode(requested: DecodeGraphBuckets, qualified: bool) -> DecodeGraphBuckets {
    match requested {
        DecodeGraphBuckets::Auto if !qualified => DecodeGraphBuckets::Off,
        mode => mode,
    }
}

/// The rungs a lane admitted to `max_rows` captures: the shared rungs below
/// `max_rows`, then `max_rows` itself, where `zero_waste_row_bucket` clamps.
pub fn ladder(max_rows: usize) -> Vec<usize> {
    debug_assert!(max_rows > 0);
    let mut rungs: Vec<usize> = zero_waste_row_buckets(max_rows).iter().copied()
        .filter(|&rung| rung < max_rows).collect();
    rungs.push(max_rows);
    rungs
}

/// The rows a graphed decode step of `rows` live rows runs: the zero-waste
/// rung when bucketed, else the padded ladder in [`super::backend::bucket_rows`]. Both clamp at
/// `decode_rows`; capture, prewarm and lookup key through this one function.
pub fn step_rows(rows: usize, decode_rows: usize, live: bool) -> usize {
    if live {
        zero_waste_row_bucket(rows.clamp(1, decode_rows), decode_rows)
    } else {
        super::backend::bucket_rows(rows, decode_rows)
    }
}

/// Every row-count route edge inside an LFM3 bucketed step. Embedding, norms,
/// conv, QKVG post, sliding attention and the live W4A4 FFN (16-row chunks,
/// each run by the same sparse gate/up and down kernels at every row count,
/// `_StreamNvfp4A4Route(live_rows=True)`) are per-row with no edge; full attention keeps `DECODE_SPLITS` in one group
/// ([`ineligible`]). The BF16 projections up to 8192 outputs retile their TMA
/// route at 16, 32 and 64 rows (sparkinfer `b12x/gemm/bf16_gemv/_skinny.py`
/// `default_decode_tma_tiles`); the retile keeps the ordered-K16 fold, and the
/// edges sit on rungs regardless. The vocabulary heads (> 8192 outputs) have
/// one route.
pub fn route_thresholds() -> Vec<ProjectionThreshold> {
    [16, 32, 64].into_iter()
        .map(|skinny_rows| ProjectionThreshold { name: "lfm3.bf16_decode_tma_tile", skinny_rows })
        .collect()
}

/// Launch shapes with no zero-waste route: full attention splits decode rows
/// into `split_row_capacity / DECODE_SPLITS`-row groups (`Rank::operator_partial`),
/// so a narrower capacity would launch groups past the live rows and pick
/// splits from the bucket.
pub fn ineligible(capacity: usize, decode_rows: usize) -> Vec<String> {
    let group = capacity.max(32) / DECODE_SPLITS as usize;
    (group < decode_rows).then(|| format!(
        "full attention at {capacity} row capacity splits {decode_rows} decode rows into {group}-row groups"
    )).into_iter().collect()
}

/// The probe the shared resolver runs: the missing `*_live` twins
/// (`programs::missing_live`) and [`ineligible`] launch shapes.
pub fn requirements(missing: Vec<String>, capacity: usize, decode_rows: usize) -> LiveDecodeRequirements {
    LiveDecodeRequirements::checked(ineligible(capacity, decode_rows), missing)
}

/// Resolves `--decode-graph-buckets` through the shared resolver. `on` fails
/// closed on `--decode-graphs false`, a missing or malformed `*_live` twin, an
/// ineligible launch shape and a straddled route. Serving selects its measured
/// mode before calling this preflight. The golden keeps auto padded.
pub fn resolve(requested: DecodeGraphBuckets, qualified: bool, graphs: impl Into<DecodeGraphState>, max_rows: usize,
    requirements: impl FnOnce() -> Result<LiveDecodeRequirements>) -> Result<bool> {
    let mode = effective_mode(requested, qualified);
    if mode != requested {
        tracing::info!(family = FAMILY, ?requested, "decode graph buckets: auto keeps the padded ladder until LFM3 qualifies");
    }
    // A malformed twin is a reason this build cannot bucket: `on` fails closed with it.
    let requirements = || requirements().unwrap_or_else(|error| LiveDecodeRequirements::ineligible(format!("{error:#}")));
    let active = resolve_decode_graph_buckets_with_preflight(FAMILY, requested, graphs, &ladder(max_rows),
        (mode != requested).then_some(BucketReason::FamilyUnqualified), requirements,
        |buckets| check_bucket_thresholds(buckets, &route_thresholds()))?;
    if active {
        let checked = LiveDecodeRequirements::checked(Vec::new(), Vec::new());
        TAIL_CAPTURE_POLICY.validate("lfm3 head", Some(&LiveTailEvidence {
            requirements: &checked,
            bitwise_gate_ref: HEAD_BITWISE_GATE,
        }))?;
    }
    Ok(active)
}

/// [`resolve`] for one LFM3 launch: probes `programs` for the twins a rank of
/// `world` binds and the full-attention grouping at `capacity` unit rows.
/// `graphs` is the effective state from the reserve [`super::graphs::reserve`]
/// resolves: a zero reserve runs decode eagerly, so `on` fails closed.
pub fn resolve_launch(requested: DecodeGraphBuckets, graphs: DecodeGraphState, programs: &cuteafd_ffi::programs::Programs<'_>,
    world: usize, formats: cuteafd_loader_lfm3::families::lfm3::cache::KvFormats, capacity: usize, decode_rows: usize) -> Result<bool> {
    resolve(requested, false, graphs, decode_rows,
        || Ok(requirements(super::programs::missing_live(programs, world, formats)?, capacity, decode_rows)))
}

thread_local! {
    // The live row count of the bucketed decode step running on this (engine)
    // thread; every rank launch inside reads it. `None` everywhere else.
    static LIVE: Cell<Option<usize>> = const { Cell::new(None) };
}

/// Whether a bucketed decode step is in progress on this thread: every rank
/// launch then runs its `_live` twin with the rank's step header.
pub fn active() -> bool { live_count().is_some() }

/// The live rows of the bucketed decode step in progress on this thread.
pub fn live_count() -> Option<usize> { LIVE.with(Cell::get) }

/// Restores the previous state on drop, also on an early return.
#[must_use = "the live scope ends when it drops"]
pub struct Scope(Option<usize>);
impl Drop for Scope {
    fn drop(&mut self) { LIVE.with(|live| live.set(self.0)); }
}

/// Runs every rank launch on this thread through its live twin, for a step of
/// `live` rows (`None`: exact programs), until the scope drops.
pub fn scope(live: Option<usize>) -> Scope { Scope(LIVE.with(|cell| cell.replace(live))) }

/// Queue every rank's input upload before the following launches can read
/// the new live header through their scoped `*_live` programs.
pub(super) fn upload_then_scope(live: Option<usize>, upload: impl FnOnce() -> Result<()>) -> Result<Scope> {
    upload()?;
    Ok(scope(live))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ready() -> Result<LiveDecodeRequirements> { Ok(requirements(Vec::new(), 4096, 64)) }

    #[test]
    fn step_upload_precedes_scope_and_upload_failure_keeps_previous_scope() -> Result<()> {
        let parent = scope(Some(2));
        let mut uploaded = Vec::new();
        let step = upload_then_scope(Some(5), || {
            for rank in 0..2 {
                assert_eq!(live_count(), Some(2));
                uploaded.push(rank);
            }
            Ok(())
        })?;
        assert_eq!(uploaded, [0, 1]);
        assert_eq!(live_count(), Some(5));
        assert!(upload_then_scope(Some(8), || anyhow::bail!("upload failed")).is_err());
        assert_eq!(live_count(), Some(5));
        drop(step);
        drop(parent);
        assert_eq!(live_count(), None);
        Ok(())
    }

    #[test]
    fn auto_stays_on_the_padded_ladder_until_qualified_and_off_never_probes() {
        assert_eq!(DecodeGraphBuckets::default(), DecodeGraphBuckets::Auto);
        assert_eq!(effective_mode(DecodeGraphBuckets::Auto, false), DecodeGraphBuckets::Off);
        assert_eq!(effective_mode(DecodeGraphBuckets::Auto, true), DecodeGraphBuckets::Auto);
        assert_eq!(effective_mode(DecodeGraphBuckets::On, false), DecodeGraphBuckets::On);
        assert_eq!(effective_mode(DecodeGraphBuckets::Off, true), DecodeGraphBuckets::Off);
        for mode in [DecodeGraphBuckets::Auto, DecodeGraphBuckets::Off] {
            let probed = Cell::new(false);
            let watch = || { probed.set(true); ready() };
            let qualified = mode == DecodeGraphBuckets::Off;
            assert!(!resolve(mode, qualified, true, 64, watch).unwrap());
            assert!(!probed.get(), "{mode:?} never probes, binds or captures live buckets");
        }
        for max_rows in [1, 4, 24, 32, 64] {
            assert!(resolve(DecodeGraphBuckets::On, false, true, max_rows, ready).unwrap(), "{max_rows}");
            assert!(resolve(DecodeGraphBuckets::Auto, true, true, max_rows, ready).unwrap(), "{max_rows}");
        }
        // Padded and zero-waste steps key through one function.
        for rows in 1..=64 {
            assert_eq!(step_rows(rows, 64, false), super::super::backend::bucket_rows(rows, 64));
            assert_eq!(step_rows(rows, 64, true), zero_waste_row_bucket(rows, 64));
            assert!(ladder(64).contains(&step_rows(rows, 64, true)));
        }
        assert_eq!(step_rows(5, 64, false), 16);
        assert_eq!(step_rows(5, 64, true), 8);
        assert_eq!(step_rows(33, 64, true), 48);
    }

    #[test]
    fn on_fails_closed_and_auto_falls_back() {
        let error = resolve(DecodeGraphBuckets::On, false, false, 64, ready).unwrap_err().to_string();
        assert!(error.contains("--decode-graphs true") && error.contains(FAMILY), "{error}");
        assert!(!resolve(DecodeGraphBuckets::Auto, true, false, 64, ready).unwrap());
        // `CUTEAFD_GPU_GRAPH_RESERVE=0` runs decode eagerly: `on` fails closed, `auto` stays padded.
        let zero = DecodeGraphState::effective(true, [cuteafd_loader_placement::placement::graph_reserve::disabled(0)]);
        let error = resolve(DecodeGraphBuckets::On, false, zero, 64, ready).unwrap_err().to_string();
        assert!(error.contains("GPU_GRAPH_RESERVE"), "{error}");
        assert!(!resolve(DecodeGraphBuckets::Auto, true, zero, 64, ready).unwrap());
        let missing = || Ok(requirements(vec!["lfm3_tp1_ffn_live".into(), "lfm3_linear_2048_128000_live".into()], 4096, 64));
        let error = resolve(DecodeGraphBuckets::On, false, true, 64, missing).unwrap_err().to_string();
        assert!(error.contains("lfm3_tp1_ffn_live") && error.contains("lfm3_linear_2048_128000_live"), "{error}");
        assert!(!resolve(DecodeGraphBuckets::Auto, true, true, 64, missing).unwrap());
        // A narrow prefill capacity splits decode rows across full-attention groups.
        let narrow = || Ok(requirements(Vec::new(), 512, 64));
        let error = resolve(DecodeGraphBuckets::On, false, true, 64, narrow).unwrap_err().to_string();
        assert!(error.contains("full attention") && error.contains("32-row groups"), "{error}");
        assert!(!resolve(DecodeGraphBuckets::Auto, true, true, 64, narrow).unwrap());
        assert!(resolve(DecodeGraphBuckets::On, false, true, 32, || Ok(requirements(Vec::new(), 512, 32))).unwrap());
        for (capacity, allowed) in [(1920, false), (2048, true), (4096, true)] {
            let probe = || Ok(requirements(Vec::new(), capacity, 128));
            assert_eq!(resolve(DecodeGraphBuckets::On, false, true, 128, probe).is_ok(), allowed);
        }
        // A malformed twin is an error under `on`; `auto` keeps the padded ladder.
        let malformed = || anyhow::bail!("lfm3_tp1_ffn_live: geometry max_rows differs from lfm3_tp1_ffn");
        let error = resolve(DecodeGraphBuckets::On, false, true, 64, malformed).unwrap_err().to_string();
        assert!(error.contains("geometry max_rows"), "{error}");
        assert!(!resolve(DecodeGraphBuckets::Auto, true, true, 64, malformed).unwrap());
        // A straddled projection retile.
        assert!(check_bucket_thresholds(&[1, 4, 8, 48, 64], &route_thresholds()).unwrap_err().to_string().contains("16"));
    }

    #[test]
    fn ladder_is_the_shared_ladder_clamped_and_every_edge_is_a_rung() {
        use cuteafd_loader_placement::serving_capacity::decode_graph_buckets::ZERO_WASTE_ROW_BUCKETS;
        assert_eq!(ladder(64), ZERO_WASTE_ROW_BUCKETS);
        assert_eq!(ladder(24), [1, 4, 8, 16, 24]);
        assert_eq!(ladder(1), [1]);
        for max_rows in 1..=128 {
            check_bucket_thresholds(&ladder(max_rows), &route_thresholds())
                .unwrap_or_else(|error| panic!("max_rows={max_rows}: {error:#}"));
            for rows in 1..=max_rows {
                let key = step_rows(rows, max_rows, true);
                assert!(ladder(max_rows).contains(&key) && key >= rows, "rows={rows} max={max_rows}");
            }
        }
        // The in-graph head cites its bitwise gate and every in-graph op is live.
        assert!(TAIL_CAPTURE_POLICY.captures_in_bucketed_graph());
        assert!(TAIL_CAPTURE_POLICY.validate("lfm3 head", None).is_err());
    }

    #[test]
    fn the_scope_restores_the_previous_state() {
        assert!(!active() && live_count().is_none());
        {
            let _outer = scope(Some(5));
            assert!(active());
            assert_eq!(live_count(), Some(5));
            {
                let _inner = scope(None);
                assert!(!active());
            }
            assert_eq!(live_count(), Some(5));
        }
        assert!(!active());
    }
}
