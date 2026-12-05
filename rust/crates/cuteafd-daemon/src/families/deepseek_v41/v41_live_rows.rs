//! V4.1 zero-waste `*d_live_rows` bucketed decode graphs: bucket ladder,
//! route-threshold registry and mode resolution.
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
//! (request-stride layouts and per-N cuBLAS Markov/head GEMMs).
//!
//! SEAM: this module is the V4.1-local stand-in for the shared helper that
//! #308 hoists into `shared/decode_graph.rs` (`DecodeGraphBuckets`,
//! `resolve_decode_graph_buckets`, `LiveDecodeRequirements`, `padded_to`, the
//! zero-waste ladders). When #308 lands, replace the items marked `SEAM` with
//! re-exports of the shared ones; the V4.1-specific threshold registry
//! ([`route_thresholds`]) and ABI list stay here. Keep the signatures aligned
//! with the GLM 5.3 Flash pilot so the swap is mechanical.
//!
//! Contract (shared with the pilot, sparkinfer `b12x/_lib/live_rows.py`):
//! a graph captured at bucket `B` replays for any live count `1..=B`. The live
//! count is read on device from `&header.live_rows`. It may only bound early
//! exit, whole-row skips and masked stores; it never changes K-reduction order
//! or the arithmetic route, which the host still selects from `B`. Every route
//! threshold therefore sits on a ladder rung, checked by [`check_ladder`].
use anyhow::{ensure, Result};
use crate::shared::decode_graph::{check_bucket_thresholds, ProjectionThreshold};

/// SEAM(#308): zero-waste bucketed decode/verify graph mode.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, clap::ValueEnum)]
pub(crate) enum DecodeGraphBuckets {
    /// Exact-row decode graphs (one graph per live count), the current path.
    #[default]
    Off,
    /// Bucketed graphs when every route threshold sits on a rung and graphs
    /// are on; otherwise exact-row graphs.
    Auto,
    /// Require bucketed graphs; fail closed at startup when anything is missing.
    On,
}

/// The serving request. `NativeServeArgs` (cli.rs, outside this family) does
/// not carry `--decode-graph-buckets` yet; once it does, both serve startups
/// pass `args.decode_graph_buckets` instead and this goes away.
pub(crate) fn requested_mode() -> DecodeGraphBuckets { DecodeGraphBuckets::Off }

/// SEAM(#308): the pilot ladder for `decode_rows <= 64`.
pub(crate) const ZERO_WASTE_ROW_BUCKETS: [usize; 7] = [1, 4, 8, 16, 32, 48, 64];
/// SEAM(#308): the pilot ladder for wide decode (`decode_rows` up to 128).
pub(crate) const WIDE_ZERO_WASTE_ROW_BUCKETS: [usize; 9] = [1, 4, 8, 16, 32, 48, 64, 96, 128];

/// The rungs one V4.1 lane admitted to `max_rows` captures: the pilot rungs
/// below `max_rows`, then `max_rows` itself (a workspace narrower or between
/// rungs clamps to its own width, as the pilot does).
pub(crate) fn ladder(max_rows: usize) -> Vec<usize> {
    debug_assert!(max_rows > 0);
    let base: &[usize] = if max_rows > 64 { &WIDE_ZERO_WASTE_ROW_BUCKETS } else { &ZERO_WASTE_ROW_BUCKETS };
    let mut rungs: Vec<usize> = base.iter().copied().filter(|&rung| rung < max_rows).collect();
    rungs.push(max_rows);
    rungs
}

/// SEAM(#308, pilot `padded_to`): the bucket a live count of `rows` replays in.
pub(crate) fn bucket_rows(rows: usize, max_rows: usize) -> Result<usize> {
    ensure!(rows > 0 && rows <= max_rows, "V4.1 live rows {rows} outside 1..={max_rows}");
    let base: &[usize] = if max_rows > 64 { &WIDE_ZERO_WASTE_ROW_BUCKETS } else { &ZERO_WASTE_ROW_BUCKETS };
    Ok(base.iter().copied().find(|&rung| rung >= rows).unwrap_or(max_rows).min(max_rows))
}

/// One arithmetic or compiled-capacity route edge in a V4.1 decode kernel.
/// `rows <= skinny_rows` takes one route, `rows > skinny_rows` another.
/// `source` cites the code that makes the choice so drift is reviewable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RouteThreshold {
    pub name: &'static str,
    pub skinny_rows: usize,
    pub source: &'static str,
}

/// Every row-count route edge reached inside a V4.1 decode/verify graph that a
/// bucket could straddle. A bucket replay picks the route of `B`, an exact
/// replay the route of the live count; they agree only when no edge lies
/// strictly between two adjacent rungs.
///
/// Edges above every admitted width (FP8 1024/4096 covers, the hc_mixes
/// `sm_count * 8` pipe route, the post L2 budget) are listed when they are a
/// fixed constant and omitted when they depend on the device, which is fine
/// while `max_decode_rows <= 256`.
pub(crate) fn route_thresholds() -> Vec<RouteThreshold> {
    let mut edges = Vec::new();
    // FP8 decode/target covers: `V41Fp8Plan::select` takes the first compiled
    // capacity >= rows (`cuteafd-ffi/.../v41_fp8_plan.rs` `capacities`/`select`).
    for cover in cuteafd_core::V41_TARGET_CAPACITIES {
        edges.push(RouteThreshold { name: "fp8.target_cover", skinny_rows: cover as usize,
            source: "cuteafd-ffi/src/families/deepseek_v41/v41_fp8_plan.rs capacities()" });
    }
    for cover in cuteafd_core::V41_DECODE_CAPACITIES {
        edges.push(RouteThreshold { name: "fp8.decode_cover", skinny_rows: cover,
            source: "cuteafd-core/src/dspark_verify.rs V41_DECODE_CAPACITIES" });
    }
    edges.extend([
        // `cuteafd_v41_hc_mixes`: project_kernel (<=16), mixes_small_2d<2> (<=32),
        // mixes_small_2d<8> (<=160); `_workspace` uses the AOT split-K at <=16.
        RouteThreshold { name: "hc_mixes.split_k", skinny_rows: 16,
            source: "native/families/deepseek_v41/cuda/v41_hc.cu cuteafd_v41_hc_mixes(_workspace)" },
        RouteThreshold { name: "hc_mixes.small_2d_2", skinny_rows: 32,
            source: "native/families/deepseek_v41/cuda/v41_hc.cu cuteafd_v41_hc_mixes" },
        RouteThreshold { name: "hc_mixes.small_2d_8", skinny_rows: 160,
            source: "native/families/deepseek_v41/cuda/v41_hc.cu cuteafd_v41_hc_mixes" },
        // `cuteafd_v41_hc_post`: scalar kernel at <=16, vec4 above.
        RouteThreshold { name: "hc_post.vec4", skinny_rows: 16,
            source: "native/families/deepseek_v41/cuda/v41_hc.cu cuteafd_v41_hc_post" },
        // `V41Hc::try_begin`: the lagged AOT begin runs up to 256 rows.
        RouteThreshold { name: "hc_begin.lagged", skinny_rows: 256,
            source: "cuteafd-ffi/src/families/deepseek_v41/v41_hc.rs try_begin" },
        // `cuteafd_v41_router`: skinny activated-score select at <=256.
        RouteThreshold { name: "router.skinny", skinny_rows: 256,
            source: "native/shared/cuda/expert_router.cu cuteafd_v41_router" },
    ]);
    edges
}

/// The registered edges in the shape the shared checker takes.
fn projection_thresholds(edges: &[RouteThreshold]) -> Vec<ProjectionThreshold> {
    edges.iter().map(|edge| ProjectionThreshold { name: edge.name, skinny_rows: edge.skinny_rows }).collect()
}

/// Proves no rung of `ladder(max_rows)` straddles a registered V4.1 route.
pub(crate) fn check_ladder(max_rows: usize) -> Result<()> {
    check_bucket_thresholds(&ladder(max_rows), &projection_thresholds(&route_thresholds()))
}

/// SEAM(#308, pilot `LiveDecodeRequirements`): why bucketed graphs are off.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct LiveDecodeRequirements {
    /// Layout features without a zero-waste dispatcher on this path.
    pub ineligible: Vec<String>,
    /// Required `*_live` native symbols the loaded library does not export.
    pub missing: Vec<String>,
}

/// What the startup resolver needs to know about this serving instance.
#[derive(Debug, Clone, Copy)]
pub(crate) struct BucketEligibility {
    pub use_graphs: bool,
    pub max_rows: usize,
}

/// SEAM(#308, pilot `resolve_decode_graph_buckets`): `true` when this instance
/// captures bucketed decode graphs. `On` fails closed; `Auto` logs and keeps
/// exact-row graphs.
pub(crate) fn resolve(mode: DecodeGraphBuckets, eligibility: BucketEligibility,
    requirements: impl FnOnce() -> LiveDecodeRequirements) -> Result<bool> {
    let refuse = |reason: String| -> Result<bool> {
        ensure!(mode != DecodeGraphBuckets::On, "--decode-graph-buckets on: {reason}");
        tracing::info!(?mode, active = false, %reason, "V4.1 decode graph buckets");
        Ok(false)
    };
    if mode == DecodeGraphBuckets::Off {
        tracing::info!(?mode, active = false, "V4.1 decode graph buckets");
        return Ok(false);
    }
    if !eligibility.use_graphs { return refuse("requires --decode-graphs true".into()); }
    let req = requirements();
    if !req.ineligible.is_empty() { return refuse(format!("unsupported: {}", req.ineligible.join("; "))); }
    if !req.missing.is_empty() {
        return refuse(format!("missing zero-waste *_live symbols: {}", req.missing.join(", ")));
    }
    if let Err(error) = check_ladder(eligibility.max_rows) { return refuse(format!("{error:#}")); }
    tracing::info!(?mode, active = true, buckets = ?ladder(eligibility.max_rows),
        "V4.1 zero-waste *d_live_rows decode graph buckets active");
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bucket_choice_rounds_up_to_the_next_rung_and_clamps_at_the_workspace() {
        for (rows, bucket) in [(1, 1), (2, 4), (4, 4), (5, 8), (8, 8), (9, 16), (16, 16),
            (17, 32), (32, 32), (33, 48), (48, 48), (49, 64), (64, 64)] {
            assert_eq!(bucket_rows(rows, 64).unwrap(), bucket, "rows={rows}");
        }
        for (rows, bucket) in [(64, 64), (65, 96), (96, 96), (97, 128), (128, 128)] {
            assert_eq!(bucket_rows(rows, 128).unwrap(), bucket, "rows={rows}");
        }
        // Non-rung workspaces clamp to their own width.
        assert_eq!(bucket_rows(20, 24).unwrap(), 24);
        assert_eq!(bucket_rows(70, 80).unwrap(), 80);
        assert!(bucket_rows(0, 64).is_err());
        assert!(bucket_rows(65, 64).is_err());
        // Every live count lands in a captured rung.
        for max_rows in [1, 4, 16, 24, 64, 80, 96, 128] {
            let rungs = ladder(max_rows);
            for rows in 1..=max_rows {
                let bucket = bucket_rows(rows, max_rows).unwrap();
                assert!(rungs.contains(&bucket) && bucket >= rows, "rows={rows} max={max_rows}");
            }
        }
    }

    #[test]
    fn ladders_match_the_pilot_and_shrink_graph_counts() {
        assert_eq!(ladder(64), ZERO_WASTE_ROW_BUCKETS);
        assert_eq!(ladder(128), WIDE_ZERO_WASTE_ROW_BUCKETS);
        assert_eq!(ladder(24), [1, 4, 8, 16, 24]);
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
        // the resolver keeps such a lane on exact-row graphs.
        let error = check_ladder(256).unwrap_err().to_string();
        assert!(error.contains("hc_mixes.small_2d_8"), "{error}");
        let wide = BucketEligibility { use_graphs: true, max_rows: 256 };
        assert!(!resolve(DecodeGraphBuckets::Auto, wide, LiveDecodeRequirements::default).unwrap());
        assert!(resolve(DecodeGraphBuckets::On, wide, LiveDecodeRequirements::default).is_err());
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
        let error = check_bucket_thresholds(&[1, 4, 8, 32],
            &projection_thresholds(&route_thresholds())).unwrap_err();
        assert!(error.to_string().contains("16"), "{error:#}");
    }

    #[test]
    fn resolution_is_off_by_default_and_on_fails_closed() {
        let eligible = BucketEligibility { use_graphs: true, max_rows: 64 };
        let ready = LiveDecodeRequirements::default;
        assert_eq!(DecodeGraphBuckets::default(), DecodeGraphBuckets::Off);
        assert!(!resolve(DecodeGraphBuckets::Off, eligible, ready).unwrap());
        assert!(resolve(DecodeGraphBuckets::Auto, eligible, ready).unwrap());
        assert!(resolve(DecodeGraphBuckets::On, eligible, ready).unwrap());
        let missing = || LiveDecodeRequirements { missing: vec!["cuteafd_v41_hc_pre_live".into()], ..Default::default() };
        assert!(!resolve(DecodeGraphBuckets::Auto, eligible, missing).unwrap());
        let error = resolve(DecodeGraphBuckets::On, eligible, missing).unwrap_err();
        assert!(error.to_string().contains("cuteafd_v41_hc_pre_live"));
        let eager = BucketEligibility { use_graphs: false, max_rows: 64 };
        assert!(!resolve(DecodeGraphBuckets::Auto, eager, ready).unwrap());
        assert!(resolve(DecodeGraphBuckets::On, eager, ready).is_err());
        let ineligible = || LiveDecodeRequirements { ineligible: vec!["windowed rows".into()], ..Default::default() };
        assert!(!resolve(DecodeGraphBuckets::Auto, eligible, ineligible).unwrap());
    }
}
