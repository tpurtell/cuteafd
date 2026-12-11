//! V4.1 zero-waste `*d_live_rows` bucketed decode graphs: the V4.1 route
//! threshold registry, live ABI requirements and the family's use of the
//! shared `--decode-graph-buckets` switch (`shared::decode_graph`).
//!
//! Bucketed banks (startup-resolved, `graph_policy::graph_rows`): attention
//! query (and its TP2 prefix), attention output, index query, window, backbone
//! router (local and remote), shared FFN, engram gate, TP2 projection ranks and
//! gather. Their captured kernels are per-row, every persistent write (KV,
//! index and pool commits, route counts, ring download, expert dispatch) runs
//! outside capture at the host live count, and every consumer reads the host
//! count, so padded rows compute stale rows into the bank's own planes and
//! never leave it. Exact-row for now: compressor (padded rows need `UINT64_MAX`
//! predecessor descriptors), index selection (key embeds `rows`, group rows and
//! the compressor capacity), sparse attention and dual tails (padded rows need
//! a valid view copy; the AOT kernel's invalid-row path is unverified),
//! `Tp2FfnGraphs` (block phase machine checks `rows == count`), target head
//! (exact cuBLAS mode picks its algorithm per N) and the dSpark chain/terminal
//! (request-stride layouts and per-N cuBLAS Markov/head GEMMs). The head,
//! greedy and drafter therefore follow the shared
//! [`BucketedTailCapturePolicy::ExactRowOutsideGraph`] rule.
//!
//! Ladder, bucket choice, mode, requirements type and resolver are the shared
//! ones; only the V4.1 thresholds, ABI list and qualification state live here.
//!
//! Contract (shared with the pilot, sparkinfer `b12x/_lib/live_rows.py`):
//! a graph captured at bucket `B` replays for any live count `1..=B`. The live
//! count is read on device from `&header.live_rows`. It may only bound early
//! exit, whole-row skips and masked stores; it never changes K-reduction order
//! or the arithmetic route, which the host still selects from `B`. Every route
//! threshold therefore sits on a ladder rung, checked by [`check_ladder`].
use anyhow::Result;
use crate::shared::decode_graph::{check_bucket_thresholds, resolve_decode_graph_buckets_with_preflight, BucketReason, DecodeGraphState,
    zero_waste_row_buckets, BucketedTailCapturePolicy, DecodeGraphBuckets, LiveDecodeRequirements,
    ProjectionThreshold};

/// Family name the shared resolver logs and errors with.
pub(crate) const FAMILY: &str = "deepseek_v41";

/// V4.1 bucketed decode graphs have cleared the load-matched ABBA card bar on
/// the min and max cards, so `auto` captures buckets when every `*_live`
/// symbol is present, the launch is eligible and thresholds align, and keeps
/// exact-row graphs otherwise; `on` fails closed on anything missing; `off`
/// stays exact-row.
pub(crate) const QUALIFIED: bool = true;

/// Head, greedy and drafter stay outside the bucketed graphs at exact rows.
pub(crate) const TAIL_CAPTURE_POLICY: BucketedTailCapturePolicy =
    BucketedTailCapturePolicy::ExactRowOutsideGraph;

/// The mode V4.1 resolves: `auto` on an unqualified build stays exact-row.
pub(crate) fn effective_mode(requested: DecodeGraphBuckets, qualified: bool) -> DecodeGraphBuckets {
    match requested {
        DecodeGraphBuckets::Auto if !qualified => DecodeGraphBuckets::Off,
        mode => mode,
    }
}

/// The rungs one V4.1 lane admitted to `max_rows` captures: the shared rungs
/// below `max_rows`, then `max_rows` itself, which is where the shared
/// `zero_waste_row_bucket` clamps a workspace narrower than, between or above
/// the shared rungs. The threshold check runs on this effective set.
pub(crate) fn ladder(max_rows: usize) -> Vec<usize> {
    debug_assert!(max_rows > 0);
    let mut rungs: Vec<usize> = zero_waste_row_buckets(max_rows).iter().copied()
        .filter(|&rung| rung < max_rows).collect();
    rungs.push(max_rows);
    rungs
}

/// Every row-count route edge reached inside a V4.1 decode/verify graph that a
/// bucket could straddle. A bucket replay picks the route of `B`, an exact
/// replay the route of the live count; they agree only when no edge lies
/// strictly between two adjacent rungs. Each edge cites the choosing code in
/// a comment so drift is reviewable.
///
/// Edges above every admitted width (FP8 1024/4096 covers, the hc_mixes
/// `sm_count * 8` pipe route, the post L2 budget) are listed when they are a
/// fixed constant and omitted when they depend on the device, which is fine
/// while `max_decode_rows <= 256`.
pub(crate) fn route_thresholds() -> Vec<ProjectionThreshold> {
    let mut edges = Vec::new();
    // FP8 target covers: `V41Fp8Plan::select` takes the first compiled
    // capacity >= rows (cuteafd-ffi v41_fp8_plan.rs `capacities`/`select`).
    for cover in cuteafd_core::V41_TARGET_CAPACITIES {
        edges.push(ProjectionThreshold { name: "fp8.target_cover", skinny_rows: cover as usize });
    }
    // FP8 decode covers (cuteafd-core dspark_verify.rs V41_DECODE_CAPACITIES).
    for cover in cuteafd_core::V41_DECODE_CAPACITIES {
        edges.push(ProjectionThreshold { name: "fp8.decode_cover", skinny_rows: cover });
    }
    edges.extend([
        // v41_hc.cu `cuteafd_v41_hc_mixes(_workspace)`: project_kernel (<=16),
        // mixes_small_2d<2> (<=32), mixes_small_2d<8> (<=160); `_workspace`
        // uses the AOT split-K at <=16.
        ProjectionThreshold { name: "hc_mixes.split_k", skinny_rows: 16 },
        ProjectionThreshold { name: "hc_mixes.small_2d_2", skinny_rows: 32 },
        ProjectionThreshold { name: "hc_mixes.small_2d_8", skinny_rows: 160 },
        // v41_hc.cu `cuteafd_v41_hc_post`: scalar kernel at <=16, vec4 above.
        ProjectionThreshold { name: "hc_post.vec4", skinny_rows: 16 },
        // cuteafd-ffi v41_hc.rs `V41Hc::try_begin`: the lagged AOT begin runs up to 256 rows.
        ProjectionThreshold { name: "hc_begin.lagged", skinny_rows: 256 },
        // expert_router.cu `cuteafd_v41_router`: skinny activated-score select at <=256.
        ProjectionThreshold { name: "router.skinny", skinny_rows: 256 },
    ]);
    edges
}

/// V4.1's `check_bucket_thresholds` registration: proves no rung of the
/// effective ladder straddles a registered V4.1 route.
pub(crate) fn check_ladder(max_rows: usize) -> Result<()> {
    check_bucket_thresholds(&ladder(max_rows), &route_thresholds())
}

/// The probe the shared resolver runs: V4.1 has no ineligible layout today
/// (every bank that cannot pad stays exact-row), and every V4.1-native
/// `*_live` entry point must be exported. The required list is never empty.
pub(crate) fn live_decode_requirements(library: &cuteafd_ffi::NativeLibrary) -> LiveDecodeRequirements {
    LiveDecodeRequirements::checked(Vec::new(), library.v41_missing_live_symbols())
}

/// Resolves `--decode-graph-buckets` for this V4.1 instance through the shared
/// resolver. `on` fails closed on `--decode-graphs false` or a zero graph
/// reserve on every rank, missing `*_live` symbols or a straddled V4.1 route
/// threshold; `auto` resolves like `on` on a [`QUALIFIED`] family but falls
/// back to exact-row graphs instead of failing.
pub(crate) fn resolve(requested: DecodeGraphBuckets, qualified: bool, graphs: impl Into<DecodeGraphState>, max_rows: usize,
    requirements: impl FnOnce() -> LiveDecodeRequirements) -> Result<bool> {
    let mode = effective_mode(requested, qualified);
    if mode != requested {
        tracing::info!(family = FAMILY, ?requested, "decode graph buckets: auto keeps exact-row graphs on an unqualified build");
    }
    let rungs = ladder(max_rows);
    let active = resolve_decode_graph_buckets_with_preflight(FAMILY, requested, graphs, &rungs,
        (mode != requested).then_some(BucketReason::FamilyUnqualified), requirements,
        |buckets| check_bucket_thresholds(buckets, &route_thresholds()))?;
    if active { TAIL_CAPTURE_POLICY.validate("deepseek_v41 head/greedy/dSpark", None)?; }
    Ok(active)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_live_count_replays_in_a_captured_rung_of_the_shared_ladder() {
        use crate::shared::decode_graph::zero_waste_row_bucket;
        for max_rows in [1, 4, 16, 24, 64, 80, 96, 128, 256] {
            let rungs = ladder(max_rows);
            for rows in 1..=max_rows {
                let bucket = zero_waste_row_bucket(rows, max_rows);
                assert!(rungs.contains(&bucket) && bucket >= rows, "rows={rows} max={max_rows}");
            }
        }
    }

    #[test]
    fn ladders_are_the_shared_rungs_clamped_at_the_workspace() {
        use cuteafd_loader::serving_capacity::decode_graph_buckets::{
            WIDE_ZERO_WASTE_ROW_BUCKETS, ZERO_WASTE_ROW_BUCKETS};
        assert_eq!(ladder(64), ZERO_WASTE_ROW_BUCKETS);
        assert_eq!(ladder(128), WIDE_ZERO_WASTE_ROW_BUCKETS);
        assert_eq!(ladder(24), [1, 4, 8, 16, 24]);
        assert_eq!(ladder(80), [1, 4, 8, 16, 32, 48, 64, 80]);
        assert_eq!(ladder(256), [1, 4, 8, 16, 32, 48, 64, 96, 128, 256]);
        assert_eq!(ladder(1), [1]);
        // An exact-row bank holds up to one graph per width; a bucketed bank
        // one per rung: 64 -> 7 and 128 -> 9 per layer and site.
        assert_eq!(ladder(64).len(), 7);
        assert_eq!(ladder(128).len(), 9);
    }

    /// Banks that key through `graph_policy::graph_rows`, and the ones that
    /// deliberately stay exact-row (module docs give the reasons).
    const BUCKETED: [(&str, &str); 8] = [
        ("attention query", include_str!("v41_attention_query.rs")),
        ("attention output", include_str!("v41_attention_output.rs")),
        ("index query", include_str!("v41_index_query.rs")),
        ("window", include_str!("v41_window.rs")),
        ("router", include_str!("v41_backbone_router.rs")),
        ("shared FFN", include_str!("v41_backbone_shared.rs")),
        ("engram gate", include_str!("v41_engram/layer.rs")),
        ("TP2 projection", include_str!("v41_projection_tp2.rs")),
    ];
    const EXACT: [(&str, &str); 6] = [
        ("compressor", include_str!("v41_compressor.rs")),
        ("index selection", include_str!("v41_index_selection.rs")),
        ("sparse attention", include_str!("v41_sparse_attention.rs")),
        ("dual tails", include_str!("v41_sparse_attention/dual.rs")),
        ("target head", include_str!("v41_target_head.rs")),
        ("dSpark chain", include_str!("v41_experts/dspark/chain.rs")),
    ];

    /// `source` without its `#[cfg(test)]` items that have a body (modules,
    /// functions, impls), matched by braces. Bodiless items are kept.
    fn production(source: &str) -> String {
        let mut code = String::new();
        let mut rest = source;
        while let Some(at) = rest.find("#[cfg(test)]") {
            code.push_str(&rest[..at]);
            let item = &rest[at..];
            let (Some(open), semi) = (item.find('{'), item.find(';')) else { rest = ""; break };
            if semi.is_some_and(|semi| semi < open) {
                code.push_str(&item[..semi.unwrap() + 1]);
                rest = &item[semi.unwrap() + 1..];
                continue;
            }
            let mut depth = 0usize;
            let mut end = item.len();
            for (i, c) in item[open..].char_indices() {
                match c {
                    '{' => depth += 1,
                    '}' => { depth -= 1; if depth == 0 { end = open + i + 1; break; } }
                    _ => {}
                }
            }
            rest = &item[end..];
        }
        code.push_str(rest);
        code
    }

    #[test]
    fn bucketed_banks_key_every_lookup_and_capture_through_graph_rows() {
        for (name, source) in BUCKETED {
            let code = production(source);
            let code = code.as_str();
            assert!(code.contains("graph_policy::graph_rows("), "{name} does not bucket its keys");
            // Every replay lookup uses the bucket key, never the live count.
            for (at, _) in code.match_indices("cached_launch(") {
                let open = at + "cached_launch".len();
                let mut depth = 0usize;
                let close = code[open..].char_indices().find_map(|(i, c)| {
                    match c { '(' => depth += 1, ')' => { depth -= 1; if depth == 0 { return Some(open + i); } } _ => {} }
                    None
                }).unwrap();
                let arguments = &code[open + 1..close];
                let last = arguments.rsplit(',').next().unwrap().trim();
                assert!(!matches!(last, "rows" | "gathered.rows"), "{name} replays by live rows: cached_launch({arguments})");
                assert!(!arguments.contains("prepared.rows") && !arguments.contains("&(rows"),
                    "{name} replays by live rows: cached_launch({arguments})");
            }
            // A replayed bucket checks the bucket, not the live count.
            assert!(!code.contains("ensure!(count == rows"), "{name} checks live rows against a bucket");
        }
        for (name, source) in EXACT {
            assert!(!production(source).contains("graph_rows("), "{name} must stay exact-row until its padded metadata lands");
        }
    }

    #[test]
    fn bucketed_startup_captures_key_through_startup_capture() {
        // A startup width must capture the key serving replays (its bucket) and
        // skip a resident rung; capturing the exact width leaves a graph no
        // replay reaches, and the rung is then captured inside timed work.
        // `graph_policy::startup_capture` hands its capture closure only the
        // resolved key (its behaviour is tested in graph_policy); each site
        // must capture through it and never pass the width itself.
        let mut warmed = 0;
        for (name, source) in BUCKETED {
            let code = production(source);
            for (at, _) in code.match_indices("fn capture_startup(") {
                let body = &code[at..];
                // Up to the next item at impl indentation.
                let end = ["\n    fn ", "\n    pub", "\n    unsafe fn", "\n    //", "\n}"].iter()
                    .filter_map(|item| body[1..].find(item)).min().map_or(body.len(), |end| end + 1);
                let body = &body[..end];
                assert!(body.contains("graph_policy::startup_capture(self, row"),
                    "{name} startup capture does not go through graph_policy::startup_capture");
                assert!(!body.contains("startup_capture_key("), "{name} resolves its own startup key");
                for exact in ["(rows", "(row ", "(row)", "(row,", "(row as"] {
                    for capture in ["capture_ready", "capture_ready_kind", "cache_ticket(&", "enqueue"] {
                        assert!(!body.contains(&format!("{capture}{exact}")),
                            "{name} startup captures the exact width: {capture}{exact}");
                    }
                }
                warmed += 1;
            }
        }
        // Query, index query, window, router, shared FFN and engram gate.
        assert!(warmed >= 6, "{warmed} bucketed startup capture sites");
    }

    #[test]
    fn padded_rows_cannot_reach_persistent_state() {
        // Commits run outside capture at the host live count; their kernels also
        // skip any destination at or beyond capacity (UINT64_MAX included).
        let kv = include_str!("../../../../../../native/families/deepseek_v41/cuda/v41_kv.cu");
        assert!(kv.contains("if(dst>=capacity)return;"));
        assert!(kv.contains("if(dst<layer.capacity)"));
        let compressor = include_str!("../../../../../../native/families/deepseek_v41/cuda/v41_compressor.cu");
        assert!(compressor.contains("if(dst>=capacity)return;"), "index store sentinel skip");
        assert!(compressor.contains("if(previous>=uint64_t(slots)+row)"), "pool predecessor sentinel");
        // The router's in-graph ids feed only host-counted consumers.
        let router = production(include_str!("v41_backbone_router.rs"));
        assert!(router.contains("pub(crate) struct BackboneRouterWave") || router.contains("struct BackboneRouterWave"));
        assert!(router.contains("record_v41_routes(Some(usage), ids.device_id, self.layer, ids.ptr,\n            rows as usize"));
        // Every zero-waste kernel skips whole rows at or above the device count.
        for (file, guards) in [
            (include_str!("../../../../../../native/families/deepseek_v41/cuda/v41_hc.cu"), 3),
            (include_str!("../../../../../../native/families/deepseek_v41/cuda/v41_attention_ops.cu"), 4),
            (include_str!("../../../../../../native/families/deepseek_v41/cuda/v41_kv.cu"), 2),
            (include_str!("../../../../../../native/families/deepseek_v41/cuda/v41_fp8.cu"), 1),
        ] {
            assert!(file.matches("if constexpr (Live)").count() + file.matches("if constexpr(Live)").count() >= guards);
        }
    }

    #[test]
    fn ladder_covers_every_registered_v41_route_threshold() {
        for max_rows in [1, 16, 24, 32, 64, 96, 128] {
            check_ladder(max_rows).unwrap_or_else(|error| panic!("max_rows={max_rows}: {error:#}"));
        }
        // A 256-row lane would jump 128 -> 256 across the hc_mixes 160 route:
        // the resolver keeps such a lane on exact-row graphs, and `on` refuses it.
        let error = check_ladder(256).unwrap_err().to_string();
        assert!(error.contains("hc_mixes.small_2d_8"), "{error}");
        assert!(!resolve(DecodeGraphBuckets::Auto, true, true, 256, ready).unwrap());
        let error = resolve(DecodeGraphBuckets::On, false, true, 256, ready).unwrap_err().to_string();
        assert!(error.contains("hc_mixes.small_2d_8") && error.contains(FAMILY), "{error}");
        let edges = route_thresholds();
        // FP8 cover edges named in the audit, and the hc/router edges.
        for edge in [1, 16, 64, 256] {
            assert!(edges.iter().any(|e| e.name.starts_with("fp8.") && e.skinny_rows == edge), "fp8 {edge}");
        }
        assert!(edges.iter().any(|e| e.name == "hc_mixes.split_k" && e.skinny_rows == 16));
        assert!(edges.iter().any(|e| e.name == "router.skinny" && e.skinny_rows == 256));
        // Each sub-256 edge is a rung of the wide ladder or above it.
        for edge in &edges {
            let wide = ladder(128);
            assert!(edge.skinny_rows > 128 || wide.contains(&edge.skinny_rows),
                "{} at {} is not a rung", edge.name, edge.skinny_rows);
        }
    }

    #[test]
    fn a_straddled_threshold_fails_closed_with_its_name() {
        let error = check_bucket_thresholds(&[1, 4, 8, 32], &route_thresholds()).unwrap_err();
        assert!(error.to_string().contains("16"), "{error:#}");
    }

    fn ready() -> LiveDecodeRequirements { LiveDecodeRequirements::checked(Vec::new(), Vec::new()) }

    #[test]
    fn v41_is_qualified_so_auto_captures_buckets() {
        // The shared CLI default is `auto`; qualified V4.1 captures buckets on it
        // when every live symbol is present.
        assert_eq!(DecodeGraphBuckets::default(), DecodeGraphBuckets::Auto);
        assert!(QUALIFIED);
        assert_eq!(effective_mode(DecodeGraphBuckets::Auto, false), DecodeGraphBuckets::Off);
        assert_eq!(effective_mode(DecodeGraphBuckets::Auto, QUALIFIED), DecodeGraphBuckets::Auto);
        assert_eq!(effective_mode(DecodeGraphBuckets::On, QUALIFIED), DecodeGraphBuckets::On);
        assert_eq!(effective_mode(DecodeGraphBuckets::Off, QUALIFIED), DecodeGraphBuckets::Off);
        let probed = std::cell::Cell::new(false);
        assert!(resolve(DecodeGraphBuckets::Auto, QUALIFIED, true, 64, || { probed.set(true); ready() }).unwrap());
        assert!(probed.get(), "qualified auto probes the live requirements");
        let probed = std::cell::Cell::new(false);
        assert!(!resolve(DecodeGraphBuckets::Auto, false, true, 64, || { probed.set(true); ready() }).unwrap());
        assert!(!probed.get(), "unqualified auto never probes or captures buckets");
        let probed = std::cell::Cell::new(false);
        assert!(!resolve(DecodeGraphBuckets::Off, QUALIFIED, true, 64, || { probed.set(true); ready() }).unwrap());
        assert!(!probed.get(), "off never probes");
        assert!(!resolve(DecodeGraphBuckets::Auto, QUALIFIED, false, 64, ready).unwrap());
        // `on` and `auto` admit V4.1 buckets at both shipped decode widths.
        for max_rows in [64, 128] {
            assert!(resolve(DecodeGraphBuckets::On, QUALIFIED, true, max_rows, ready).unwrap(), "{max_rows}");
            assert!(resolve(DecodeGraphBuckets::Auto, QUALIFIED, true, max_rows, ready).unwrap(), "{max_rows}");
        }
        // `on` fails closed on eager decode, missing symbols and ineligible launches.
        let error = resolve(DecodeGraphBuckets::On, QUALIFIED, false, 64, ready).unwrap_err().to_string();
        assert!(error.contains("--decode-graphs true"), "{error}");
        let error = resolve(DecodeGraphBuckets::On, QUALIFIED, DecodeGraphState::NoReserve, 64, ready).unwrap_err().to_string();
        assert!(error.contains("GPU_GRAPH_RESERVE"), "{error}");
        assert!(!resolve(DecodeGraphBuckets::Auto, true, DecodeGraphState::NoReserve, 64, ready).unwrap());
        let missing = || LiveDecodeRequirements::checked(Vec::new(), vec!["cuteafd_v41_hc_pre_live".into()]);
        assert!(!resolve(DecodeGraphBuckets::Auto, QUALIFIED, true, 64, missing).unwrap());
        let error = resolve(DecodeGraphBuckets::On, QUALIFIED, true, 64, missing).unwrap_err().to_string();
        assert!(error.contains("cuteafd_v41_hc_pre_live"), "{error}");
        let ineligible = || LiveDecodeRequirements::ineligible("windowed rows");
        assert!(!resolve(DecodeGraphBuckets::Auto, QUALIFIED, true, 64, ineligible).unwrap());
        assert!(resolve(DecodeGraphBuckets::On, QUALIFIED, true, 64, ineligible).is_err());
        assert!(!TAIL_CAPTURE_POLICY.captures_in_bucketed_graph());
    }

    /// Admission charges the graph working set of the mode the planner
    /// resolves (`cuteafd_loader::placement::graph_reserve::v41_buckets`,
    /// before any library loads); the engine charges the mode this resolver
    /// returns. They agree for every requested mode, graph switch (graphs
    /// off is the zero reserve) and admitted row cap, with every V4.1 twin
    /// present: the `*_live` entry points are native kernels compiled into
    /// every V4.1 library (`cuteafd_ffi` `live_symbols_match_the_native_header_and_sources`).
    /// Where `on` refuses to start, planning refuses too.
    #[test]
    fn planned_bucket_mode_agrees_with_the_engine_resolver() {
        use cuteafd_loader::placement::graph_reserve::{v41_buckets, V41_BUCKET_MAX_ROWS};
        assert!(cuteafd_core::V41_VOCAB_ROWS > V41_BUCKET_MAX_ROWS as usize, "the sweep crosses the bucket cap");
        let mut outcomes = std::collections::BTreeSet::new();
        for mode in [DecodeGraphBuckets::Off, DecodeGraphBuckets::Auto, DecodeGraphBuckets::On] {
            for decode_graphs in [false, true] {
                for rows in 1..=cuteafd_core::V41_VOCAB_ROWS {
                    let planned = v41_buckets(mode.into(), decode_graphs, rows as u32);
                    match resolve(mode, QUALIFIED, decode_graphs, rows, ready) {
                        Ok(active) => assert_eq!(planned, Ok(active), "{mode:?} graphs={decode_graphs} rows={rows}"),
                        Err(error) => {
                            assert_eq!(mode, DecodeGraphBuckets::On, "{error:#}");
                            assert!(planned.is_err(), "{mode:?} graphs={decode_graphs} rows={rows}: {error:#}");
                        }
                    }
                    outcomes.insert((format!("{mode:?}"), decode_graphs, planned.ok()));
                }
            }
        }
        // Both answers occur under auto and on with graphs, so the sweep is not vacuous.
        assert!(outcomes.contains(&("Auto".into(), true, Some(true))) && outcomes.contains(&("Auto".into(), true, Some(false))));
        assert!(outcomes.contains(&("On".into(), true, Some(true))) && outcomes.contains(&("On".into(), true, None)));
        // `on` without decode graphs is refused by both, never planned as a zero reserve.
        assert!(outcomes.contains(&("On".into(), false, None)) && !outcomes.contains(&("On".into(), false, Some(false))));
        let cap = V41_BUCKET_MAX_ROWS as usize;
        assert!(resolve(DecodeGraphBuckets::Auto, QUALIFIED, true, cap, ready).unwrap());
        assert!(!resolve(DecodeGraphBuckets::Auto, QUALIFIED, true, cap + 1, ready).unwrap());
    }

    #[test]
    fn live_requirements_are_non_vacuous_against_a_library_without_v41_symbols() -> anyhow::Result<()> {
        use cuteafd_ffi::V41_LIVE_DECODE_SYMBOLS;
        assert!(!V41_LIVE_DECODE_SYMBOLS.is_empty());
        // A real native library that exports none of the V4.1 entry points.
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let requirements = live_decode_requirements(&library);
        assert!(requirements.ineligible.is_empty());
        assert_eq!(requirements.missing, V41_LIVE_DECODE_SYMBOLS);
        let error = resolve(DecodeGraphBuckets::On, QUALIFIED, true, 64, || live_decode_requirements(&library))
            .unwrap_err().to_string();
        for symbol in V41_LIVE_DECODE_SYMBOLS {
            assert!(error.contains(symbol), "{symbol} not reported: {error}");
        }
        assert!(!resolve(DecodeGraphBuckets::Auto, QUALIFIED, true, 64, || live_decode_requirements(&library))?);
        Ok(())
    }
}
