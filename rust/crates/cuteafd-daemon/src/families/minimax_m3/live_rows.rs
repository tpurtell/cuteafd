//! MiniMax zero-waste `*d_live_rows` bucketed decode graphs (#321): the family's
//! route thresholds, live ABI requirements and qualification state on the shared
//! `--decode-graph-buckets` switch (`shared::decode_graph`).
//!
//! Ladder, bucket choice, mode, requirements type and resolver are the shared
//! ones. Capture and lookup share one key function, `graphs::row_key_for`:
//! startup bootstraps exactly the rungs a decode lookup can reach.
//!
//! Active buckets key Router, Ffn, JoinRouted and the Heads projection
//! sections on the shared ladder. Each rank uploads one `DecodeStepHeader`
//! (`cache::StepHeader`) on its decode stream before the step's first section,
//! and these kernels read `&header.live_rows`:
//! - `cuteafd_router_select_live` (padded rows get `ids = UINT32_MAX`, `routing = 0`);
//! - the MXFP8 quantizer and GEMM `*_live` twins and their `cuteafd_load_narrow_f32_bf16_live` egress;
//! - the BF16 join add (`cuteafd_add_tp2_shared_live_async`), the BF16/F32 widening
//!   add (`cuteafd_bf16_f32_add_live_async`) and the F32 -> BF16 narrow of the split
//!   and Heads joins and of the BF16-wire split fold.
//!
//! Still padded inside a bucket (row-independent kernels writing only private
//! unit planes; the zero-filled tails keep them finite): the residual norm and
//! router scores (sparkinfer has `*_live` twins; no MiniMax FFI twin yet), the
//! SwiGLU `oai` producer (same), the BF16 -> F32 residual accumulate and the
//! F32-wire fold add (no native `*_live` symbol), the F32 partial copies, and
//! the verify taps. Attention, KV/metadata writes, expert dispatch and usage
//! counts run outside capture at the host live count. Head, greedy and drafter
//! stay outside the bucketed graphs at exact rows.
//!
//! Contract (shared with the pilot, sparkinfer `b12x/_lib/live_rows.py`): a graph
//! captured at bucket `B` replays for any live count `1..=B`; the live count only
//! bounds early exit, whole-row skips and masked stores, never K-reduction order.
use anyhow::{ensure, Result};
use crate::shared::decode_graph::{check_bucket_thresholds, resolve_decode_graph_buckets_with_preflight, BucketReason,
    BucketedTailCapturePolicy, DecodeGraphBuckets, LiveDecodeRequirements, ProjectionThreshold};
use cuteafd_ffi::LiveDecodeAbiRequirements;

/// Family name the shared resolver logs and errors with.
pub(crate) const FAMILY: &str = "minimax_m3";

/// MiniMax bucketed decode graphs have cleared bitwise `spec == decode` (10/10,
/// drafts on and off) and the paired-median card bar (#321), so `auto` captures
/// zero-waste buckets when every `*_live` program and symbol is present and
/// thresholds align, and falls back to the padded ladder (`graphs::row_key_for`)
/// otherwise; `on` fails closed on anything missing; `off` keeps the padded ladder.
pub(crate) const QUALIFIED: bool = true;

/// Head, greedy and drafter stay outside the bucketed graphs at exact rows.
pub(crate) const TAIL_CAPTURE_POLICY: BucketedTailCapturePolicy =
    BucketedTailCapturePolicy::ExactRowOutsideGraph;

/// A decode unit's armed `*d_live_rows`: its rank's step header. Only decode
/// units are armed, and only when buckets resolve active; prefill never is.
#[derive(Clone)]
pub(crate) struct LiveRows<'a>(std::rc::Rc<super::cache::StepHeader<'a>>);
impl<'a> LiveRows<'a> {
    pub fn new(header: std::rc::Rc<super::cache::StepHeader<'a>>) -> Self { Self(header) }
    /// The device word for a launch over `rows` (a bucket, or the exact count when
    /// eager). Refuses a launch narrower than the uploaded count, whose kernels
    /// would otherwise skip live rows.
    pub fn ptr(&self, rows: usize) -> Result<*const u32> {
        let live = self.0.uploaded();
        ensure!(live > 0 && live <= rows,
            "MiniMax live launch over {rows} rows is narrower than the uploaded step ({live} live rows)");
        Ok(self.0.live_rows_ptr())
    }
}

/// The mode MiniMax resolves: `auto` on an unqualified family stays off.
pub(crate) fn effective_mode(requested: DecodeGraphBuckets, qualified: bool) -> DecodeGraphBuckets {
    match requested {
        DecodeGraphBuckets::Auto if !qualified => DecodeGraphBuckets::Off,
        mode => mode,
    }
}

/// Every row-count route edge inside a MiniMax bucketed section. The MXFP8
/// GEMM (`RoutedNativeMxfp8`, sparkinfer `b12x/integration/cuteafd/dense_mxfp8.py`
/// `NATIVE_DECODE_ROWS`) runs its split decode kernel up to 32 or 64 rows by
/// shape and the prefill kernel above. Router score tiles switch at 16 and 64
/// (`minimax_router.py` `MINIMAX_ROUTER_TILES`) with one K partition and
/// bitwise-identical logits, so they are not arithmetic edges. The norm, oai,
/// add, narrow and select kernels have no row-count route below 4096.
pub(crate) fn route_thresholds() -> Vec<ProjectionThreshold> {
    vec![
        ProjectionThreshold { name: "dense_mxfp8.native_decode_32", skinny_rows: 32 },
        ProjectionThreshold { name: "dense_mxfp8.native_decode_64", skinny_rows: 64 },
    ]
}

#[cfg(test)]
/// MiniMax's `check_bucket_thresholds` registration over the effective
/// clamped ladder one lane admitted to `max_rows` captures.
pub(crate) fn check_ladder(max_rows: usize) -> Result<()> {
    check_bucket_thresholds(&super::graphs::ladder(true, max_rows), &route_thresholds())
}

/// The native `*_live` symbols a MiniMax layout dispatches inside bucketed sections.
pub(crate) fn abi_requirements(router: bool, whole: bool) -> LiveDecodeAbiRequirements {
    LiveDecodeAbiRequirements {
        router_select: router,
        load_narrow_f32_bf16: true,
        add_tp2_shared: whole,
        bf16_f32_add: !whole,
        ..Default::default()
    }
}

/// The probe the shared resolver runs: the layout's native symbols plus every
/// bound MXFP8 projection's quantizer and GEMM twins. Never empty.
pub(crate) fn live_decode_requirements(library: &cuteafd_ffi::NativeLibrary, router: bool, whole: bool,
    missing_programs: impl IntoIterator<Item = String>) -> LiveDecodeRequirements {
    let mut missing = library.missing_live_decode_abi(abi_requirements(router, whole))
        .into_iter().map(str::to_owned).collect::<Vec<_>>();
    let mut programs = missing_programs.into_iter().collect::<Vec<_>>();
    programs.sort();
    programs.dedup();
    missing.extend(programs);
    LiveDecodeRequirements::checked(Vec::new(), missing)
}

/// Resolves `--decode-graph-buckets` for this MiniMax instance through the shared
/// resolver. `on` fails closed on `--decode-graphs false`, a missing `*_live`
/// symbol or program, or a straddled route threshold; `auto` resolves like `on` on a
/// [`QUALIFIED`] family but falls back to the padded ladder instead of failing.
pub(crate) fn resolve(requested: DecodeGraphBuckets, qualified: bool, use_graphs: bool, max_rows: usize,
    requirements: impl FnOnce() -> LiveDecodeRequirements) -> Result<bool> {
    let mode = effective_mode(requested, qualified);
    if mode != requested {
        tracing::info!(family = FAMILY, ?requested, "decode graph buckets: auto keeps the padded ladder until MiniMax qualifies");
    }
    let rungs = super::graphs::ladder(true, max_rows);
    let active = resolve_decode_graph_buckets_with_preflight(FAMILY, requested, use_graphs, &rungs,
        (mode != requested).then_some(BucketReason::FamilyUnqualified), requirements,
        |buckets| check_bucket_thresholds(buckets, &route_thresholds()))?;
    if active { TAIL_CAPTURE_POLICY.validate("minimax_m3 head/greedy/DSpark", None)?; }
    Ok(active)
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::graphs::{bootstrap_keys, ladder, row_key_for, Op};

    fn ready() -> LiveDecodeRequirements { LiveDecodeRequirements::checked(Vec::new(), Vec::new()) }

    #[test]
    fn the_bucketed_ladder_is_the_shared_ladder_clamped_at_the_workspace() {
        use cuteafd_loader::serving_capacity::decode_graph_buckets::{
            WIDE_ZERO_WASTE_ROW_BUCKETS, ZERO_WASTE_ROW_BUCKETS};
        assert_eq!(ladder(true, 64), ZERO_WASTE_ROW_BUCKETS);
        assert_eq!(ladder(true, 128), WIDE_ZERO_WASTE_ROW_BUCKETS);
        assert_eq!(ladder(true, 16), [1, 4, 8, 16]);
        assert_eq!(ladder(true, 24), [1, 4, 8, 16, 24]);
        assert_eq!(ladder(true, 1), [1]);
        // The unqualified default keeps the shipped padded rungs exactly.
        assert_eq!(ladder(false, 16), [1, 4, 16]);
        assert_eq!(ladder(false, 64), [1, 4, 16, 64]);
        assert_eq!(ladder(false, 128), [1, 4, 16, 64, 128]);
        assert_eq!(ladder(false, 100), [1, 4, 16, 64, 100]);
        assert_eq!(ladder(false, 3), [1, 3]);
    }

    #[test]
    fn capture_and_lookup_share_one_key_function_and_capture_each_rung_once() -> Result<()> {
        let sites = [(0, Op::Router), (0, Op::Ffn), (1, Op::JoinRouted)];
        for buckets in [false, true] {
            for capacity in [1, 3, 16, 24, 64, 80, 100, 128] {
                let keys = bootstrap_keys(0, capacity, &sites, buckets)?;
                // Capture once: no bootstrap key repeats.
                let unique = keys.iter().collect::<std::collections::HashSet<_>>();
                assert_eq!(unique.len(), keys.len(), "buckets={buckets} capacity={capacity}");
                let captured = keys.iter().map(|key| key.rows).collect::<std::collections::BTreeSet<_>>();
                // Every lookup lands on a captured rung at or above the live count,
                // and every captured rung is the lookup of some live count.
                let looked_up = (1..=capacity).map(|live| {
                    let key = row_key_for(buckets, live, capacity);
                    assert!(key >= live && key <= capacity && captured.contains(&key),
                        "buckets={buckets} capacity={capacity} live={live} key={key}");
                    key
                }).collect::<std::collections::BTreeSet<_>>();
                assert_eq!(looked_up, captured, "buckets={buckets} capacity={capacity}");
            }
        }
        Ok(())
    }

    #[test]
    fn decode_and_startup_key_through_row_key_only() {
        // Lookups go through Graphs::row_key (engine.rs) and startup through
        // Graphs::bootstrap (owners.rs); neither picks rows from a private ladder.
        let graphs = include_str!("graphs.rs");
        assert!(!graphs.contains("MINIMAX_ROW_BUCKETS"));
        assert!(graphs.contains("Ok(row_key_for(self.buckets, live, self.capacity))"));
        assert!(graphs.contains("let rows = ladder(buckets, capacity);"));
        let engine = include_str!("engine.rs");
        let decode = engine.split_once("    pub fn decode(").unwrap().1.split_once("\n#[cfg(test)]").unwrap().0;
        assert!(engine.contains("let bucket = if captured { graphs[0].row_key(rows)? } else { rows };"),
            "the step header bucket is the section key");
        assert!(!decode.contains("row_bucket(") && !decode.contains("zero_waste_row_bucket("));
        assert!(decode.matches(".row_key(rows)").count() >= 5, "whole, Heads and split lookups");
        let owners = include_str!("owners.rs");
        assert!(owners.matches(".bootstrap()?").count() >= 3);
    }

    #[test]
    fn route_thresholds_are_registered_and_sit_on_the_shared_rungs() {
        for max_rows in [1, 4, 16, 24, 32, 48, 64, 80, 96, 128] {
            check_ladder(max_rows).unwrap_or_else(|error| panic!("max_rows={max_rows}: {error:#}"));
        }
        // The padded default ladder straddles the 32-row MXFP8 route (16 -> 64),
        // which is why it cannot pass the shared check and stays off the live path.
        let error = check_bucket_thresholds(&ladder(false, 64), &route_thresholds()).unwrap_err().to_string();
        assert!(error.contains("dense_mxfp8.native_decode_32"), "{error}");
        for edge in route_thresholds() {
            assert!(ladder(true, 128).contains(&edge.skinny_rows), "{} is not a rung", edge.name);
        }
    }

    #[test]
    fn qualified_auto_is_on_on_is_admitted_and_fails_closed() {
        assert_eq!(DecodeGraphBuckets::default(), DecodeGraphBuckets::Auto);
        assert!(QUALIFIED);
        assert_eq!(effective_mode(DecodeGraphBuckets::Auto, false), DecodeGraphBuckets::Off);
        assert_eq!(effective_mode(DecodeGraphBuckets::Auto, QUALIFIED), DecodeGraphBuckets::Auto);
        assert_eq!(effective_mode(DecodeGraphBuckets::On, QUALIFIED), DecodeGraphBuckets::On);
        assert_eq!(effective_mode(DecodeGraphBuckets::Off, QUALIFIED), DecodeGraphBuckets::Off);
        // The qualified default probes and captures buckets when everything is present.
        let probed = std::cell::Cell::new(false);
        assert!(resolve(DecodeGraphBuckets::Auto, QUALIFIED, true, 64, || { probed.set(true); ready() }).unwrap());
        assert!(probed.get(), "qualified auto probes the live requirements");
        // An unqualified family's auto would never probe or capture buckets.
        let probed = std::cell::Cell::new(false);
        assert!(!resolve(DecodeGraphBuckets::Auto, false, true, 64, || { probed.set(true); ready() }).unwrap());
        assert!(!probed.get(), "unqualified auto never probes or captures buckets");
        // `off` keeps the padded ladder without probing; eager decode keeps auto off.
        let probed = std::cell::Cell::new(false);
        assert!(!resolve(DecodeGraphBuckets::Off, QUALIFIED, true, 64, || { probed.set(true); ready() }).unwrap());
        assert!(!probed.get(), "off never probes");
        assert!(!resolve(DecodeGraphBuckets::Auto, QUALIFIED, false, 64, ready).unwrap());
        for max_rows in [16, 64, 128] {
            assert!(resolve(DecodeGraphBuckets::On, QUALIFIED, true, max_rows, ready).unwrap(), "{max_rows}");
            assert!(resolve(DecodeGraphBuckets::Auto, QUALIFIED, true, max_rows, ready).unwrap(), "{max_rows}");
        }
        let error = resolve(DecodeGraphBuckets::On, QUALIFIED, false, 64, ready).unwrap_err().to_string();
        assert!(error.contains("--decode-graphs true"), "{error}");
        let missing = || LiveDecodeRequirements::checked(Vec::new(),
            vec!["exlr8_dense_mxfp8_k6144_n8192_s1_a8_live".into()]);
        assert!(!resolve(DecodeGraphBuckets::Auto, QUALIFIED, true, 64, missing).unwrap(), "auto falls back when a twin is missing");
        let error = resolve(DecodeGraphBuckets::On, QUALIFIED, true, 64, missing).unwrap_err().to_string();
        assert!(error.contains("exlr8_dense_mxfp8_k6144_n8192_s1_a8_live") && error.contains(FAMILY), "{error}");
        assert!(!TAIL_CAPTURE_POLICY.captures_in_bucketed_graph());
    }

    #[test]
    fn layouts_require_exactly_the_native_symbols_they_dispatch() {
        use cuteafd_ffi::LiveDecodeAbiSymbol as S;
        assert_eq!(abi_requirements(true, true).symbols(), [S::RouterSelect, S::AddTp2Shared, S::LoadNarrowF32Bf16]);
        assert_eq!(abi_requirements(true, false).symbols(), [S::RouterSelect, S::LoadNarrowF32Bf16, S::Bf16F32Add]);
        assert_eq!(abi_requirements(false, false).symbols(), [S::LoadNarrowF32Bf16, S::Bf16F32Add]);
    }

    #[test]
    fn requirements_are_non_vacuous_against_a_library_without_live_symbols() -> Result<()> {
        // A real native library that exports none of the shared `*_live` entry points.
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let programs = ["exlr8_dense_quant_k6144_bf16_a8_live".to_string(),
            "exlr8_dense_mxfp8_k6144_n8192_s1_a8_live".into(), "exlr8_dense_quant_k6144_bf16_a8_live".into()];
        for (router, whole) in [(true, true), (true, false), (false, false)] {
            let requirements = live_decode_requirements(&library, router, whole, programs.clone());
            assert!(requirements.ineligible.is_empty());
            let symbols = abi_requirements(router, whole).symbols();
            assert_eq!(requirements.missing.len(), symbols.len() + 2, "programs deduplicated");
            for symbol in &symbols {
                assert!(requirements.missing.iter().any(|name| name == symbol.c_name()), "{}", symbol.c_name());
            }
            let error = resolve(DecodeGraphBuckets::On, QUALIFIED, true, 64,
                || live_decode_requirements(&library, router, whole, programs.clone())).unwrap_err().to_string();
            for name in &requirements.missing { assert!(error.contains(name.as_str()), "{name}: {error}"); }
            assert!(!resolve(DecodeGraphBuckets::Auto, QUALIFIED, true, 64,
                || live_decode_requirements(&library, router, whole, programs.clone()))?);
        }
        // Even with every program twin present, the native symbols keep `on` closed.
        let requirements = live_decode_requirements(&library, true, true, Vec::new());
        assert!(!requirements.missing.is_empty());
        Ok(())
    }
}
