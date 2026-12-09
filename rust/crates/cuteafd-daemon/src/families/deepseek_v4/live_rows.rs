//! DeepSeek V4 (Flash 0731 / Pro 0813) zero-waste `*d_live_rows` bucketed decode graphs:
//! the family's route thresholds, live program and ABI lists, qualification state and its
//! use of the shared `--decode-graph-buckets` switch (`shared::decode_graph`).
//!
//! Bucketed (startup-resolved, [`segment_rows`]): every rank's per-layer decode segment
//! (previous layer's reply reduction and mHC post, then mHC pre, producer, compressor,
//! indexer, sparse MLA (win/C4/C128), wo, mHC post_pre, router, expert input quantization,
//! the head split's all-reduce and shared-expert half, and C4 context attention). Its
//! programs launch their `*_live` twins with the step header's `live_rows` (the bucket
//! `rows` scalar still picks every route), the router runs `cuteafd_router_select_live`
//! (padded rows route to `UINT32_MAX`), the usage tally counts the live rows, the
//! embedding gather, peer adds and TP2 sums run their `*_live` kernels. The live producer
//! and compressor skip padded rows, so padded rows never write KV, index or carry state.
//!
//! Exact-row (outside the bucketed graphs, at the host live count): the tail (last post,
//! target taps, drafter KV and head, per the shared
//! [`BucketedTailCapturePolicy::ExactRowOutsideGraph`] rule; mid-step taps run eagerly
//! after their segment), the local-expert and TP2 expert graphs (they read `rows` route
//! entries the host counts), the Spark dispatch, and the eager dSpark drafter.
//!
//! Waste still left in a bucketed segment, on workspace rows only: the Spark
//! `ReplyReduction` (no live variant; it reads landed plane rows within the slot capacity
//! and writes `delta` rows every live consumer skips) and the head split's peer pushes
//! (fixed byte counts at capture).
//!
//! Ladder, bucket choice, mode, requirements type and resolver are the shared ones; only
//! the V4 thresholds, live program/ABI lists and qualification state live here.
use anyhow::Result;
use cuteafd_ffi::programs::ProgramSpec;
use cuteafd_ffi::LiveDecodeAbiSymbol;
use crate::shared::decode_graph::{check_bucket_thresholds, resolve_decode_graph_buckets_with_preflight, BucketReason,
    zero_waste_row_bucket, zero_waste_row_buckets, BucketedTailCapturePolicy, DecodeGraphBuckets,
    LiveDecodeRequirements, ProjectionThreshold};

/// Family name the shared resolver logs and errors with.
pub(crate) const FAMILY: &str = "deepseek_v4";

/// V4 bucketed decode graphs have cleared bitwise `spec == decode` (10/10) and the
/// paired-median card bar (#317), so `auto` captures buckets when every `*_live` program
/// and symbol is present, the layout is eligible and thresholds align, and keeps exact-row
/// graphs otherwise; `on` fails closed on anything missing; `off` stays exact-row.
pub(crate) const QUALIFIED: bool = true;

/// Head, taps and the dSpark drafter stay outside the bucketed graphs at exact rows.
pub(crate) const TAIL_CAPTURE_POLICY: BucketedTailCapturePolicy = BucketedTailCapturePolicy::ExactRowOutsideGraph;

/// sparkinfer `dsv4_ffn.ROUTER_SKINNY_MAX_ROWS`: `router_scores_live` runs the row-invariant
/// skinny GEMV up to 64 rows; `router_scores_m128_live` extends the same skinny GEMV to 128 rows.
pub(crate) const ROUTER_SKINNY_MAX_ROWS: usize = 64;
/// Maximum admitted wide-decode capacity for DeepSeek V4 live bucketed segments.
pub(crate) const WIDE_DECODE_MAX_ROWS: usize = 128;

/// Whether `DECODE_GRAPH_BUCKETS=auto` is physically qualified for `decode_rows`.
/// `#317` qualified `decode_rows <= 64`; wide decode (`65..=128`) stays exact-row under
/// `auto` until wide bucket qualification clears, while explicit `on` opts in.
pub(crate) const fn qualified_for(decode_rows: usize) -> bool {
    QUALIFIED && decode_rows <= ROUTER_SKINNY_MAX_ROWS
}

/// The mode V4 resolves: `auto` on an unqualified family stays exact-row.
pub(crate) fn effective_mode(requested: DecodeGraphBuckets, qualified: bool) -> DecodeGraphBuckets {
    match requested {
        DecodeGraphBuckets::Auto if !qualified => DecodeGraphBuckets::Off,
        mode => mode,
    }
}

/// The rungs a workspace admitted to `max_rows` captures: the shared rungs below
/// `max_rows`, then `max_rows` itself (where the shared bucket choice clamps).
pub(crate) fn ladder(max_rows: usize) -> Vec<usize> {
    debug_assert!(max_rows > 0);
    let mut rungs: Vec<usize> = zero_waste_row_buckets(max_rows).iter().copied()
        .filter(|&rung| rung < max_rows).collect();
    rungs.push(max_rows);
    rungs
}

/// Every row-count route edge inside a V4 decode segment that a bucket could straddle. A
/// bucket replay picks the route of `B`, an exact replay the route of the live count; they
/// agree only when no edge lies strictly between two adjacent rungs. Programs that carry
/// an `exact_row_cap` in their geometry are checked per launch layout in [`probe`].
pub(crate) fn route_thresholds(max_rows: usize) -> Vec<ProjectionThreshold> {
    let skinny_rows = if max_rows > ROUTER_SKINNY_MAX_ROWS {
        WIDE_DECODE_MAX_ROWS
    } else {
        ROUTER_SKINNY_MAX_ROWS
    };
    vec![
        // sparkinfer dsv4_ffn.py `_RouterScores`: skinny GEMV at `rows <= 64` (unshaped) or
        // `rows <= 128` (`router_scores_m128`), TMA MMA above.
        ProjectionThreshold { name: "router_scores.skinny", skinny_rows },
    ]
}

/// V4's `check_bucket_thresholds` registration over the effective ladder.
pub(crate) fn check_ladder(max_rows: usize) -> Result<()> {
    check_bucket_thresholds(&ladder(max_rows), &route_thresholds(max_rows))
}

/// The one key function of a decode segment: the rows its graph is captured, keyed and
/// replayed at, and its programs' `rows` scalar, for a step of `rows` live rows. Exact rows
/// when buckets are off or outside the decode workspace.
pub(crate) fn segment_rows(active: bool, rows: usize, max_rows: usize) -> usize {
    if !active || rows == 0 || rows > max_rows { return rows; }
    zero_waste_row_bucket(rows, max_rows)
}

/// Startup prewarm: the segment rows a prewarm width of `rows` captures at, or `None` when
/// that key is already resident or queued. Several prewarm widths share one bucket (2, 3
/// and 4 all key rung 4), so each bucket is captured once and never re-enters the cache.
pub(crate) fn startup_capture_rows(active: bool, rows: usize, max_rows: usize,
    resident: impl FnOnce(usize) -> bool) -> Option<usize> {
    let key = segment_rows(active, rows, max_rows);
    (!resident(key)).then_some(key)
}

/// What one launch places inside its bucketed decode segments.
#[derive(Debug, Clone)]
pub(crate) struct Layout<'a> {
    /// Whole-model program family (`dsv4f`, `dsv4p`).
    pub family: &'a str,
    /// Head-split share's program family (`dsv4f2`, `dsv4p2`), when split.
    pub split_family: Option<&'a str>,
    /// Exported decode capacity (`_m{decode_rows}` programs).
    pub decode_rows: usize,
    /// C4 context attention's partial programs (full names), when context is on.
    pub context_partials: Vec<String>,
    /// TP2 routed experts sum their payloads inside a segment.
    pub tp2: bool,
    /// Layer 0's segment gathers the token embedding on the device.
    pub device_gather: bool,
    /// That gather's table has a live kernel (BF16, not row-FP8).
    pub live_gather: bool,
}

/// Every exact-row program (full name, before precision/record selection binds its export)
/// a bucketed segment launches; each needs its `{name}_live` twin.
pub(crate) fn live_program_bases(layout: &Layout<'_>) -> Vec<String> {
    let d = layout.decode_rows;
    let whole = layout.family;
    let wide = d > ROUTER_SKINNY_MAX_ROWS;
    let mut names: Vec<String> = ["mhc_pre", "mhc_post", "expert_input_quant"].iter()
        .map(|suffix| format!("{whole}_{suffix}")).collect();
    names.push(if wide { format!("{whole}_router_scores_m{d}") } else { format!("{whole}_router_scores") });
    for suffix in ["mhc_post_pre", "producer", "index_producer", "wo", "shared_ffn", "index_topk_decode"] {
        names.push(format!("{whole}_{suffix}_m{d}"));
    }
    for ratio in [4, 128] {
        for mode in ["decode", "continuation"] {
            names.push(if wide {
                format!("{whole}_compressor_{mode}_c{ratio}_m{d}")
            } else {
                format!("{whole}_compressor_{mode}_c{ratio}")
            });
        }
    }
    for family in std::iter::once(whole).chain(layout.split_family) {
        if family != whole {
            for suffix in ["producer", "wo", "shared_ffn"] {
                names.push(format!("{family}_{suffix}_m{d}"));
            }
        }
        for attention in ["win", "c4", "c128"] {
            names.push(format!("{family}_sparse_mla_decode_{attention}_m{d}"));
        }
    }
    if !layout.context_partials.is_empty() {
        names.push(format!("{whole}_scored_index_topk_decode_m{d}"));
        names.push(format!("{whole}_dsa_candidate_merge"));
        names.push(format!("{whole}_lse_combine2"));
        names.extend(layout.context_partials.iter().cloned());
    }
    names.sort();
    names.dedup();
    names
}

/// Native `*_live` C ABI the segments call directly.
pub(crate) fn live_native_symbols(layout: &Layout<'_>) -> Vec<LiveDecodeAbiSymbol> {
    let mut symbols = vec![LiveDecodeAbiSymbol::RouterSelect];
    if layout.device_gather { symbols.push(LiveDecodeAbiSymbol::EmbedGatherBf16); }
    if layout.split_family.is_some() { symbols.push(LiveDecodeAbiSymbol::PeerAddBf16); }
    if layout.tp2 { symbols.push(LiveDecodeAbiSymbol::RtxTp2Sum); }
    symbols
}

/// The probe the shared resolver runs. `lookup` returns a program's selected spec (`None`
/// when absent), `has_symbol` whether the native library exports a symbol. Never vacuous:
/// the program and symbol lists are never empty.
pub(crate) fn probe<'s>(layout: &Layout<'_>, lookup: impl Fn(&str) -> Result<Option<&'s ProgramSpec>>,
    has_symbol: impl Fn(LiveDecodeAbiSymbol) -> bool) -> LiveDecodeRequirements {
    let mut ineligible = Vec::new();
    let mut missing = Vec::new();
    if layout.decode_rows > WIDE_DECODE_MAX_ROWS {
        ineligible.push(format!("decode rows {} exceed the live router's {WIDE_DECODE_MAX_ROWS}-row skinny route",
            layout.decode_rows));
    }
    if layout.device_gather && !layout.live_gather {
        ineligible.push("the row-FP8 token embedding has no live gather".into());
    }
    for base in live_program_bases(layout) {
        let live = cuteafd_ffi::live_program_name(&base);
        match (lookup(&base), lookup(&live)) {
            (Err(error), _) | (_, Err(error)) => ineligible.push(format!("{live}: {error:#}")),
            (Ok(None), _) => missing.push(base),
            (Ok(Some(_)), Ok(None)) => missing.push(live),
            (Ok(Some(exact)), Ok(Some(twin))) => {
                if let Err(error) = cuteafd_ffi::validate_live_twin(exact, twin, &[]) {
                    ineligible.push(format!("{error:#}"));
                } else if let Some(cap) = twin.geometry["exact_row_cap"].as_u64()
                    .filter(|&cap| cap < layout.decode_rows as u64) {
                    ineligible.push(format!("{live}: rows above its exact_row_cap {cap} change route"));
                }
            }
        }
    }
    for symbol in live_native_symbols(layout) {
        if !has_symbol(symbol) { missing.push(symbol.c_name().to_string()); }
    }
    LiveDecodeRequirements::checked(ineligible, missing)
}

/// Resolves `--decode-graph-buckets` for this V4 instance through the shared resolver:
/// `on` fails closed on `--decode-graphs false`, a missing `*_live` program or symbol, an
/// ineligible layout or a straddled route; `auto` resolves like `on` on a [`QUALIFIED`]
/// family but falls back to exact-row graphs instead of failing.
pub(crate) fn resolve(requested: DecodeGraphBuckets, qualified: bool, use_graphs: bool, max_rows: usize,
    requirements: impl FnOnce() -> LiveDecodeRequirements) -> Result<bool> {
    let mode = effective_mode(requested, qualified);
    if mode != requested {
        tracing::info!(family = FAMILY, ?requested, "decode graph buckets: auto keeps exact-row graphs until V4 qualifies");
    }
    let active = resolve_decode_graph_buckets_with_preflight(FAMILY, requested, use_graphs, &ladder(max_rows),
        (mode != requested).then_some(BucketReason::FamilyUnqualified), requirements,
        |buckets| check_bucket_thresholds(buckets, &route_thresholds(max_rows)))?;
    if active { TAIL_CAPTURE_POLICY.validate("deepseek_v4 head/taps/dSpark", None)?; }
    Ok(active)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layout() -> Layout<'static> {
        Layout { family: "dsv4f", split_family: None, decode_rows: 64, context_partials: Vec::new(),
            tp2: false, device_gather: true, live_gather: true }
    }

    fn spec(name: &str, live: bool) -> ProgramSpec {
        let mut pointers = vec!["x".to_string(), "out".to_string()];
        let mut geometry = serde_json::json!({"hidden": 4096});
        if live {
            pointers.push(cuteafd_ffi::LIVE_ROWS_POINTER.into());
            geometry["live_rows"] = true.into();
        }
        ProgramSpec { name: name.into(), pointers, scalar_kinds: vec![0], scratch: Default::default(),
            capacity_rows: 64, geometry }
    }

    /// A program table holding every base and (when `twins`) every live twin.
    fn table(layout: &Layout<'_>, twins: bool) -> std::collections::HashMap<String, ProgramSpec> {
        let mut table = std::collections::HashMap::new();
        for base in live_program_bases(layout) {
            if twins {
                let live = cuteafd_ffi::live_program_name(&base);
                table.insert(live.clone(), spec(&live, true));
            }
            table.insert(base.clone(), spec(&base, false));
        }
        table
    }

    fn ready() -> LiveDecodeRequirements { LiveDecodeRequirements::checked(Vec::new(), Vec::new()) }

    #[test]
    fn every_live_count_replays_in_a_captured_rung() {
        for max_rows in [1, 4, 16, 24, 64, 128] {
            let rungs = ladder(max_rows);
            for rows in 1..=max_rows {
                let bucket = segment_rows(true, rows, max_rows);
                assert!(rungs.contains(&bucket) && bucket >= rows, "rows={rows} max={max_rows}");
                assert_eq!(segment_rows(false, rows, max_rows), rows);
            }
            // Wider shapes (none reach a decode segment) keep their exact rows.
            assert_eq!(segment_rows(true, max_rows + 1, max_rows), max_rows + 1);
        }
        assert_eq!(ladder(64), [1, 4, 8, 16, 32, 48, 64]);
        assert_eq!(ladder(24), [1, 4, 8, 16, 24]);
    }

    #[test]
    fn startup_captures_each_bucket_once() {
        let mut resident = std::collections::BTreeSet::new();
        let mut captured = Vec::new();
        for rows in [1, 2, 3, 4, 5, 8, 6, 64, 49] {
            if let Some(key) = startup_capture_rows(true, rows, 64, |key| resident.contains(&key)) {
                resident.insert(key);
                captured.push(key);
            }
        }
        assert_eq!(captured, [1, 4, 8, 64]);
        // Exact-row startup keeps every distinct width.
        resident.clear();
        let exact: Vec<_> = [2, 3, 3, 4].into_iter()
            .filter_map(|rows| startup_capture_rows(false, rows, 64, |key| !resident.insert(key))).collect();
        assert_eq!(exact, [2, 3, 4]);
    }

    #[test]
    fn ladder_covers_every_registered_route_threshold() {
        for max_rows in [1, 16, 24, 32, 64, 128] {
            check_ladder(max_rows).unwrap_or_else(|error| panic!("max_rows={max_rows}: {error:#}"));
        }
        assert!(route_thresholds(64).iter().any(|t| t.name == "router_scores.skinny" && t.skinny_rows == 64));
        assert!(route_thresholds(128).iter().any(|t| t.name == "router_scores.skinny" && t.skinny_rows == 128));
        let error = check_bucket_thresholds(&[1, 4, 8, 16, 32, 48, 96], &route_thresholds(64)).unwrap_err();
        assert!(error.to_string().contains("router_scores.skinny"), "{error:#}");
        let wide_err = check_bucket_thresholds(&[1, 4, 8, 16, 32, 64, 96, 160], &route_thresholds(128)).unwrap_err();
        assert!(wide_err.to_string().contains("router_scores.skinny"), "{wide_err:#}");
    }

    #[test]
    fn v4_is_qualified_so_auto_captures_buckets() {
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
        assert!(resolve(DecodeGraphBuckets::On, QUALIFIED, true, 64, ready).unwrap());
        assert!(!TAIL_CAPTURE_POLICY.captures_in_bucketed_graph());
    }

    #[test]
    fn on_fails_closed_and_auto_falls_back_on_every_gap() {
        let error = resolve(DecodeGraphBuckets::On, QUALIFIED, false, 64, ready).unwrap_err().to_string();
        assert!(error.contains("--decode-graphs true"), "{error}");
        let missing = || LiveDecodeRequirements::checked(Vec::new(), vec!["dsv4f_producer_m64_live".into()]);
        let error = resolve(DecodeGraphBuckets::On, QUALIFIED, true, 64, missing).unwrap_err().to_string();
        assert!(error.contains("dsv4f_producer_m64_live") && error.contains(FAMILY), "{error}");
        assert!(!resolve(DecodeGraphBuckets::Auto, QUALIFIED, true, 64, missing).unwrap());
        let ineligible = || LiveDecodeRequirements::ineligible("row-FP8 embedding");
        assert!(resolve(DecodeGraphBuckets::On, QUALIFIED, true, 64, ineligible).is_err());
        assert!(!resolve(DecodeGraphBuckets::Auto, QUALIFIED, true, 64, ineligible).unwrap());
        // A 128-row workspace passes using the explicit m128 skinny router and compressors;
        // > 128 exceeds the skinny route cap and fails closed.
        let wide = Layout { decode_rows: 128, ..layout() };
        let wide_bases = live_program_bases(&wide);
        assert!(wide_bases.iter().any(|b| b == "dsv4f_router_scores_m128"));
        assert!(wide_bases.iter().any(|b| b == "dsv4f_compressor_decode_c4_m128"));
        assert!(wide_bases.iter().any(|b| b == "dsv4f_compressor_continuation_c128_m128"));
        let wide_table = table(&wide, true);
        assert_eq!(probe(&wide, |name| Ok(wide_table.get(name)), |_| true), ready());
        assert!(resolve(DecodeGraphBuckets::On, qualified_for(128), true, 128,
            || probe(&wide, |name| Ok(wide_table.get(name)), |_| true)).unwrap());
        assert!(!qualified_for(128) && qualified_for(64));
        assert!(!resolve(DecodeGraphBuckets::Auto, qualified_for(128), true, 128,
            || probe(&wide, |name| Ok(wide_table.get(name)), |_| true)).unwrap());
        let too_wide = Layout { decode_rows: 129, ..layout() };
        let too_wide_table = table(&too_wide, true);
        let probed = probe(&too_wide, |name| Ok(too_wide_table.get(name)), |_| true);
        assert!(probed.ineligible.iter().any(|reason| reason.contains("skinny route")), "{probed:?}");
        assert!(resolve(DecodeGraphBuckets::On, QUALIFIED, true, 129,
            || probe(&too_wide, |name| Ok(too_wide_table.get(name)), |_| true)).is_err());
    }

    #[test]
    fn probe_lists_every_segment_program_twin_and_symbol() {
        let mut layout = layout();
        layout.split_family = Some("dsv4f2");
        layout.tp2 = true;
        layout.context_partials = vec!["dsv4f_sparse_mla_partial_h0_s10_m64".into(), "dsv4f_sparse_mla_partial_h32_s10_m64".into()];
        let bases = live_program_bases(&layout);
        for name in ["dsv4f_producer_m64", "dsv4f_compressor_decode_c4", "dsv4f_compressor_continuation_c128",
            "dsv4f_index_producer_m64", "dsv4f_index_topk_decode_m64", "dsv4f_sparse_mla_decode_c128_m64",
            "dsv4f_wo_m64", "dsv4f_shared_ffn_m64", "dsv4f_router_scores", "dsv4f_expert_input_quant",
            "dsv4f_mhc_pre", "dsv4f_mhc_post", "dsv4f_mhc_post_pre_m64", "dsv4f2_producer_m64", "dsv4f2_wo_m64",
            "dsv4f2_shared_ffn_m64", "dsv4f2_sparse_mla_decode_win_m64", "dsv4f_scored_index_topk_decode_m64",
            "dsv4f_dsa_candidate_merge", "dsv4f_lse_combine2", "dsv4f_sparse_mla_partial_h32_s10_m64"] {
            assert!(bases.iter().any(|base| base == name), "{name} missing from {bases:?}");
        }
        // The tail and the drafter stay exact-row: no head, no index_topk prefill, no prefill routes.
        assert!(!bases.iter().any(|base| base.contains("mhc_head") || base.contains("prefill")), "{bases:?}");
        assert!(!bases.iter().any(|base| base.starts_with("dsv4f2_mhc") || base.starts_with("dsv4f2_compressor")));
        assert_eq!(live_native_symbols(&layout), [LiveDecodeAbiSymbol::RouterSelect,
            LiveDecodeAbiSymbol::EmbedGatherBf16, LiveDecodeAbiSymbol::PeerAddBf16, LiveDecodeAbiSymbol::RtxTp2Sum]);

        let full = table(&layout, true);
        let ok = probe(&layout, |name| Ok(full.get(name)), |_| true);
        assert_eq!(ok, ready());
        // Missing twins are reported by name; exact programs alone never pass.
        let bare = table(&layout, false);
        let probed = probe(&layout, |name| Ok(bare.get(name)), |_| true);
        assert_eq!(probed.missing.len(), bases.len());
        assert!(probed.missing.iter().all(|name| name.ends_with("_live")));
        // A twin whose ABI is not base + trailing live_rows_ptr is ineligible, not admitted.
        let mut broken = full.clone();
        broken.insert("dsv4f_wo_m64_live".into(), spec("dsv4f_wo_m64_live", false));
        let probed = probe(&layout, |name| Ok(broken.get(name)), |_| true);
        assert!(probed.ineligible.iter().any(|reason| reason.contains("dsv4f_wo_m64_live")), "{probed:?}");
        // An exact_row_cap below the workspace changes the route above it.
        let mut capped = full.clone();
        capped.get_mut("dsv4f_router_scores_live").unwrap().geometry["exact_row_cap"] = 32.into();
        capped.get_mut("dsv4f_router_scores").unwrap().geometry["exact_row_cap"] = 32.into();
        let probed = probe(&layout, |name| Ok(capped.get(name)), |_| true);
        assert!(probed.ineligible.iter().any(|reason| reason.contains("exact_row_cap 32")), "{probed:?}");
        // Lookup errors are ineligible.
        let probed = probe(&layout, |_| Err(anyhow::anyhow!("record ABI")), |_| true);
        assert!(!probed.ineligible.is_empty());
        // A row-FP8 embedding has no live gather.
        let fp8 = Layout { live_gather: false, ..layout.clone() };
        assert!(probe(&fp8, |name| Ok(full.get(name)), |_| true).ineligible.iter().any(|r| r.contains("row-FP8")));
    }

    #[test]
    fn requirements_are_non_vacuous_against_a_library_without_live_symbols() -> Result<()> {
        // A real native library exporting none of the live entry points.
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let mut layout = layout();
        layout.split_family = Some("dsv4f2");
        layout.tp2 = true;
        let full = table(&layout, true);
        let requirements = probe(&layout, |name| Ok(full.get(name)),
            |symbol| library.has_live_decode_symbol(symbol));
        assert!(requirements.ineligible.is_empty(), "{requirements:?}");
        let expected: Vec<String> = live_native_symbols(&layout).iter().map(|s| s.c_name().to_string()).collect();
        assert_eq!(requirements.missing, expected);
        let error = resolve(DecodeGraphBuckets::On, QUALIFIED, true, 64,
            || probe(&layout, |name| Ok(full.get(name)), |symbol| library.has_live_decode_symbol(symbol)))
            .unwrap_err().to_string();
        for symbol in &expected { assert!(error.contains(symbol.as_str()), "{symbol}: {error}"); }
        assert!(!resolve(DecodeGraphBuckets::Auto, QUALIFIED, true, 64,
            || probe(&layout, |name| Ok(full.get(name)), |symbol| library.has_live_decode_symbol(symbol)))?);
        Ok(())
    }
}
