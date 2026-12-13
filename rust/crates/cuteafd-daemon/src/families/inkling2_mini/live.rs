//! Inkling 2 Mini zero-waste bucketed decode graphs (#650): the family's use of the shared
//! `--decode-graph-buckets` switch (`shared::decode_graph`).
//!
//! Exact-row keys are the default: the monolithic 48-visit decode/verify graph captured at
//! `rows` replays for that live count only. Bucketed, a step of `L` live rows records and
//! replays its graph at `B = zero_waste_row_bucket(L, decode_rows)` (`Key { rows: B, .. }`):
//! every launch inside it (taps, attention, routes, the local NVFP4/MXFP8 experts and the
//! join of all 48 visits) runs at `B` rows on its `*_live` twin, or a native live kernel,
//! with the decode owner's step header as `live_rows_ptr` ([`super::layers::MiniKernels::section`]).
//! The packed metadata pads rows `L..B` (position 0, KV / ring slots -1, conv slot 0, own
//! segment start, own one-row tile, table 0) and the header is uploaded on the decode stream
//! once per step, after the metadata and before the graph launches ([`super::prefill`]).
//!
//! Outside the graph everything keeps exact rows: the embedding and metadata uploads, the
//! head, greedy selection, the drafter forward and its final-norm tap.
//!
//! Inside the graph, three things are not `*_live` programs and are stated here:
//! - The routed experts (`fp8_moe` dynamic NVFP4 W4A4 and MXFP8 W8A8) run their exact package
//!   at `B` rows. The router twin writes route id -1 and weight 0 on padded rows and
//!   `MoePrep` and the combine skip ids outside `[0, E)`, so padded rows add no expert pairs:
//!   live rows see the same pair set (and the same per-expert occupancy) as an exact-`L`
//!   launch. The package's capacity and arithmetic route edges must sit on the ladder
//!   ([`expert_edges`]); padded output rows are read only by the post-MLP FIR residual twin,
//!   which skips them.
//! - The relative-bias pad copy and 64->1024 BF16 projection run their exact programs over
//!   `B * heads` rows ([`super::layers::begin_visit`]): row-independent and ordered-K16, and
//!   padded attention tiles never read their rows.
//! - The drafter's mid-step entry taps (visits 5, 23, 41) narrow and copy on the native live
//!   kernels inside the graph: the [`TAIL_CAPTURE_POLICY`] `LiveInsideGraph` exception.
use crate::shared::decode_graph::{check_bucket_thresholds, effective_zero_waste_row_buckets, publish_bucket_resolution,
    resolve_bucket_resolution, BucketReason, BucketResolution, BucketedTailCapturePolicy, DecodeGraphBuckets,
    DecodeGraphState, LiveDecodeRequirements, LiveTailEvidence, ProjectionThreshold};
use anyhow::Result;
use cuteafd_core::GqaRowServingLayout as Kv;
use cuteafd_ffi::LiveDecodeAbiRequirements;
use cuteafd_loader::families::inkling2_mini::live_twins::{self, LIVE_DECODE_ROWS};
use std::collections::BTreeSet;

/// Family name the shared resolver logs and errors with.
pub(crate) const FAMILY: &str = "inkling2_mini";

/// Inkling 2 Mini bucketed decode graphs cleared bitwise `spec == decode`, lossless,
/// fidelity, graph-memory and ABBA qualification on the inkling2-mini-1x-rtx card (#650), so
/// the default `auto` resolves like `on` and falls back to exact rows instead of failing.
pub(crate) const QUALIFIED: bool = cuteafd_loader::serving_capacity::inkling2_mini_graphs::BUCKETS_QUALIFIED;

/// The drafter's mid-step entry taps run inside the monolithic graph on the native live
/// narrow and row-copy kernels (the head, greedy selection and the drafter forward stay
/// outside at exact rows).
pub(crate) const TAIL_CAPTURE_POLICY: BucketedTailCapturePolicy = BucketedTailCapturePolicy::LiveInsideGraph;

/// The tap segment [`TAIL_CAPTURE_POLICY`] validates.
pub(crate) const TAP_SEGMENT: &str = "inkling2_mini drafter entry taps";

/// The bitwise `spec == decode` gate the in-graph taps are qualified by: the family's own
/// dSpark bucketed qualification (#650), which [`QUALIFIED`] records.
pub(crate) const TAP_BITWISE_GATE: &str =
    "#650 Inkling 2 Mini bucketed spec == decode (dSpark taps inside the monolithic graph)";

/// The mode Mini resolves: `auto` on an unqualified family stays exact-row and probes nothing.
pub(crate) fn effective_mode(requested: DecodeGraphBuckets) -> DecodeGraphBuckets {
    match requested {
        DecodeGraphBuckets::Auto if !QUALIFIED => DecodeGraphBuckets::Off,
        mode => mode,
    }
}

/// Everything the Mini bucket decision reads. The package half (`missing`, `edges`) is the
/// planner's own proof ([`live_twins::proof`]); startup adds the native live ABI, the routed
/// expert packages' route edges and any twin that did not load ([`super::startup`]), all
/// before admission.
pub(crate) struct LiveFacts {
    pub graphs: DecodeGraphState,
    pub decode_rows: usize,
    pub ineligible: Vec<String>,
    /// `*_live` programs and native live ABI the graph needs and this build lacks.
    pub missing: Vec<String>,
    /// Route edges of the graph's exact programs the bucket ladder may never straddle.
    pub edges: Vec<ProjectionThreshold>,
}

/// Why this launch cannot bucket: BMS pages stay exact-row and wide (`DECODE_ROWS > 64`)
/// decode is unqualified. Every non-BMS global record (`bf16`, `fp8`, `i8`, `i8:i4`, `i4`,
/// including the `i8` default) and both SWA records (`bf16`, the `i8` default) have decode
/// attention, attention-input and KV writer twins. Graphs off and a zero reserve are the
/// shared resolver's [`DecodeGraphState`] reasons.
pub(crate) fn ineligible(kv_format: Kv, swa_format: Kv, decode_rows: usize) -> Vec<String> {
    let mut out = Vec::new();
    if kv_format.bms_layout().is_some() {
        out.push(format!("BMS KV format {} requires exact-row execution (live_rows=False)", kv_format.label()));
    }
    if !matches!(swa_format, Kv::Bf16 | Kv::I8) {
        out.push(format!("SWA_KV_CACHE={} has no *_live decode twins; use i8 or bf16", swa_format.label()));
    }
    if decode_rows > LIVE_DECODE_ROWS {
        out.push(format!("DECODE_ROWS={decode_rows} live decode buckets are unqualified (the m128 attention \
            and FIR replay have no *_live twins and FAST_ROUTER above 64 rows has none); wide decode stays exact-row"));
    }
    out
}

/// The native live ABI the graph calls: narrow (taps, K/V FIR input), BF16 + F32 widen and
/// row copies (residual arena, loop boundaries, taps).
fn abi() -> LiveDecodeAbiRequirements {
    LiveDecodeAbiRequirements { load_narrow_f32_bf16: true, bf16_f32_add: true, copy_rows: true, ..Default::default() }
}

/// What of the native live ABI `library` lacks.
pub(crate) fn missing_abi(library: &cuteafd_ffi::NativeLibrary) -> Vec<String> {
    library.missing_live_decode_abi(abi()).into_iter().map(str::to_owned).collect()
}

/// This launch's package [`LiveFacts`].
pub(crate) fn facts(graphs: DecodeGraphState, manifest: &serde_json::Value, kv_format: Kv, swa_format: Kv,
    decode_rows: usize) -> LiveFacts {
    let ineligible = ineligible(kv_format, swa_format, decode_rows);
    let proof = if ineligible.is_empty() {
        live_twins::proof(Some(manifest), kv_format, swa_format, decode_rows)
    } else {
        Default::default()
    };
    LiveFacts { graphs, decode_rows, ineligible, missing: proof.missing,
        edges: proof.edges.into_iter().map(|(name, skinny_rows)| ProjectionThreshold { name, skinny_rows }).collect() }
}

/// The one Mini bucket rule: `off` stays exact-row; `on` fails closed unless graphs capture,
/// the launch is eligible, nothing is `missing` and the route `edges` sit on the ladder;
/// `auto` ([`QUALIFIED`]) checks the same and falls back to exact rows instead of failing.
/// Publishes nothing: startup reads it to pick the twins to bind.
pub(crate) fn resolve(requested: DecodeGraphBuckets, facts: &LiveFacts) -> Result<BucketResolution> {
    resolve_bucket_resolution(FAMILY, requested, facts.graphs, &effective_zero_waste_row_buckets(facts.decode_rows),
        (effective_mode(requested) != requested).then_some(BucketReason::FamilyUnqualified),
        || requirements(facts), |buckets| check_bucket_thresholds(buckets, &facts.edges))
}

fn requirements(facts: &LiveFacts) -> LiveDecodeRequirements {
    if facts.ineligible.is_empty() {
        LiveDecodeRequirements::checked(Vec::new(), facts.missing.clone())
    } else {
        LiveDecodeRequirements::checked(facts.ineligible.clone(), Vec::new())
    }
}

/// Publish the launch's one authoritative decision, [`resolve`]d after startup bound the
/// twins (so `facts.missing` holds any that failed) and before admission fixes the graph
/// reserve: an `auto` launch that could not bind is admitted, and charged, at exact rows.
/// With a drafter (`taps`) an active decision also validates the in-graph tap segment under
/// [`TAIL_CAPTURE_POLICY`].
pub(crate) fn decide(requested: DecodeGraphBuckets, facts: &LiveFacts, taps: bool) -> Result<bool> {
    let decision = resolve(requested, facts)?;
    let active = decision.active();
    if active && taps {
        TAIL_CAPTURE_POLICY.validate(TAP_SEGMENT,
            Some(&LiveTailEvidence { requirements: &requirements(facts), bitwise_gate_ref: TAP_BITWISE_GATE }))?;
    }
    publish_bucket_resolution(decision);
    Ok(active)
}

/// [`expert_edges`] of every loaded routed-expert package; the graph needs at least one.
pub(crate) fn package_edges(modules: &[cuteafd_ffi::fp8_moe::Fp8MoeModule], decode_rows: usize)
    -> Result<Vec<ProjectionThreshold>> {
    anyhow::ensure!(!modules.is_empty(), "Inkling 2 Mini bucketed decode requires its routed expert packages");
    let mut edges = Vec::new();
    for module in modules {
        edges.extend(expert_edges(&module.info().capacities, decode_rows,
            |capacity, rows| module.arithmetic_route_for_capacity(capacity, rows))?);
    }
    Ok(edges)
}

/// Route edges of the routed-expert packages the graph launches at bucket rows: every
/// installed capacity below `decode_rows` (`capacity_for` switches program there) and every
/// arithmetic route interval end below its capacity's reach (`route(capacity, rows)` is
/// `Fp8MoeModule::arithmetic_route_for_capacity`). An unknown route (occupancy-dependent
/// NVFP4) has no row edge: padded rows route to id -1 and change no expert's occupancy.
pub(crate) fn expert_edges(capacities: &[usize], decode_rows: usize,
    route: impl Fn(usize, usize) -> Result<Option<(u32, usize)>>) -> Result<Vec<ProjectionThreshold>> {
    let mut edges = BTreeSet::new();
    let mut floor = 0;
    for &capacity in capacities {
        if floor >= decode_rows { break; }
        let reach = capacity.min(decode_rows);
        if capacity < decode_rows { edges.insert(capacity); }
        for rows in floor + 1..=reach {
            if let Some((_, end)) = route(capacity, rows)? {
                if end < reach { edges.insert(end); }
            }
        }
        floor = capacity;
    }
    anyhow::ensure!(floor >= decode_rows, "Inkling 2 Mini expert package cannot hold {decode_rows} decode rows");
    Ok(edges.into_iter().map(|skinny_rows| ProjectionThreshold { name: "Inkling 2 Mini routed expert route", skinny_rows })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::decode_graph::{zero_waste_row_bucket, zero_waste_row_buckets};
    use cuteafd_loader::placement::graph_reserve::disabled;
    use cuteafd_loader::serving_capacity::decode_graph_buckets::{twinned_manifest, without_program};

    /// A package carrying every section program and its twin.
    fn package() -> serde_json::Value {
        twinned_manifest(live_twins::section_programs(Kv::I8, Kv::I8).unwrap())
    }
    fn ready(graphs: DecodeGraphState) -> LiveFacts {
        facts(graphs, &package(), Kv::I8, Kv::I8, 64)
    }

    /// The default `auto` (qualified) resolves like `on` but falls back to exact rows on
    /// everything `on` refuses.
    #[test]
    fn qualified_auto_buckets_and_falls_back_where_on_fails_closed() -> Result<()> {
        assert!(QUALIFIED);
        assert_eq!(DecodeGraphBuckets::default(), DecodeGraphBuckets::Auto);
        assert_eq!(effective_mode(DecodeGraphBuckets::Auto), DecodeGraphBuckets::Auto);
        assert_eq!(effective_mode(DecodeGraphBuckets::On), DecodeGraphBuckets::On);
        let zero = DecodeGraphState::effective(true, [disabled(0)]);
        assert_eq!(zero, DecodeGraphState::NoReserve);
        for graphs in [DecodeGraphState::Captured, zero, DecodeGraphState::Off] {
            assert!(!decide(DecodeGraphBuckets::Off, &ready(graphs), true)?);
        }
        for mode in [DecodeGraphBuckets::Auto, DecodeGraphBuckets::On] {
            assert!(decide(mode, &ready(DecodeGraphState::Captured), true)?);
        }
        let mut missing = ready(DecodeGraphState::Captured);
        missing.missing.push("inkling2_mini_router_e128_k8_live (load failed)".into());
        let mut straddled = ready(DecodeGraphState::Captured);
        straddled.edges.push(ProjectionThreshold { name: "Inkling 2 Mini test tile", skinny_rows: 20 });
        for (facts, reason) in [(ready(zero), "GPU_GRAPH_RESERVE"), (ready(DecodeGraphState::Off), "--decode-graphs true"),
            (missing, "inkling2_mini_router_e128_k8_live (load failed)"), (straddled, "Inkling 2 Mini test tile")] {
            let error = decide(DecodeGraphBuckets::On, &facts, true).unwrap_err().to_string();
            assert!(error.contains(reason) && error.contains(FAMILY), "{error}");
            assert!(!decide(DecodeGraphBuckets::Auto, &facts, true)?);
        }
        Ok(())
    }

    /// The planner and startup read one proof, so they charge the bucketed graph census for
    /// the same packages: every twin installed, and not with any one of them absent.
    #[test]
    fn planner_and_startup_agree_on_every_partial_package() -> Result<()> {
        use cuteafd_loader::serving_capacity::decode_graph_buckets::BucketsMode;
        let planned = |manifest: &serde_json::Value| cuteafd_loader::families::inkling2::buckets_resolved(
            true, BucketsMode::Auto, true, 64, Kv::I8, Kv::I8,
            || live_twins::proof(Some(manifest), Kv::I8, Kv::I8, 64));
        let full = package();
        let programs = live_twins::section_programs(Kv::I8, Kv::I8)?;
        let complete = facts(DecodeGraphState::Captured, &full, Kv::I8, Kv::I8, 64);
        assert!(planned(&full) && decide(DecodeGraphBuckets::Auto, &complete, true)?);
        for name in &programs {
            let twin = cuteafd_ffi::live_program_name(name);
            let partial = without_program(&full, &twin);
            let facts = facts(DecodeGraphState::Captured, &partial, Kv::I8, Kv::I8, 64);
            assert!(!planned(&partial) && !decide(DecodeGraphBuckets::Auto, &facts, true)?, "{twin}");
            let error = decide(DecodeGraphBuckets::On, &facts, true).unwrap_err().to_string();
            assert!(error.contains(&twin), "{error}");
        }
        Ok(())
    }

    /// A twin that resolves but does not bind (its module fails to load), or a routed-expert
    /// package off the ladder, settles before admission: `auto` is admitted and charged at
    /// exact rows, `on` refuses to start. Nothing is left to bind once the reserve is charged.
    #[test]
    fn bind_failures_fall_back_before_admission() -> Result<()> {
        for taps in [false, true] {
            let mut facts = ready(DecodeGraphState::Captured);
            for mode in [DecodeGraphBuckets::Auto, DecodeGraphBuckets::On] { assert!(resolve(mode, &facts)?.active()); }
            facts.edges.extend(expert_edges(&[1, 24, 80], 64, |_, _| Ok(None))?);
            assert!(!decide(DecodeGraphBuckets::Auto, &facts, taps)?);
            assert!(decide(DecodeGraphBuckets::On, &facts, taps).is_err());
            facts.missing.push("inkling2_mini_gate_h3072_bf16_live (load failed)".into());
            assert!(!decide(DecodeGraphBuckets::Auto, &facts, taps)?);
            assert!(decide(DecodeGraphBuckets::On, &facts, taps).unwrap_err().to_string().contains("gate_h3072_bf16_live"));
        }
        assert!(package_edges(&[], 64).is_err(), "a bucketed graph needs its routed expert packages");

        let startup = include_str!("startup.rs").split("#[cfg(test)]").next().unwrap();
        let at = |text: &str| { assert_eq!(startup.matches(text).count(), 1, "{text}"); startup.find(text).unwrap() };
        assert!(at("live::resolve(options.decode_graph_buckets") < at("live_facts.missing.extend(bound.bind_live(programs))"));
        assert!(at("live_facts.missing.extend(bound.bind_live(programs))") < at("live::package_edges(&module_pins"));
        assert!(at("live::package_edges(&module_pins") < at("live::decide(options.decode_graph_buckets"));
        assert!(at("live::decide(options.decode_graph_buckets") < at("let request = FactsRequest {"));
        assert!(!include_str!("engine.rs").contains("bind_live"));
        Ok(())
    }

    /// The drafter's entry taps capture inside the graph only as the documented
    /// `LiveInsideGraph` exception, with checked requirements and a named bitwise gate.
    #[test]
    fn in_graph_taps_are_the_documented_live_inside_exception() {
        assert!(TAIL_CAPTURE_POLICY.captures_in_bucketed_graph());
        let clean = LiveDecodeRequirements::checked(Vec::new(), Vec::new());
        TAIL_CAPTURE_POLICY.validate(TAP_SEGMENT,
            Some(&LiveTailEvidence { requirements: &clean, bitwise_gate_ref: TAP_BITWISE_GATE })).unwrap();
        assert!(TAIL_CAPTURE_POLICY.validate(TAP_SEGMENT, None).is_err());
        let missing = LiveDecodeRequirements::checked(Vec::new(), vec!["cuteafd_peer_copy_rows_live_async".into()]);
        assert!(TAIL_CAPTURE_POLICY.validate(TAP_SEGMENT,
            Some(&LiveTailEvidence { requirements: &missing, bitwise_gate_ref: TAP_BITWISE_GATE })).is_err());
        assert!(abi().load_narrow_f32_bf16 && abi().copy_rows, "the taps' live kernels are required ABI");
        let taps = include_str!("draft_taps.rs");
        assert!(taps.contains("f32_bf16_narrow()?.launch_live(") && taps.contains("copy.launch_rows_live("));
    }

    /// Planning charges the bucketed census under the engine's record and width rule (#650).
    #[test]
    fn planner_eligibility_matches_the_engine() {
        for kv in [Kv::Bf16, Kv::Fp8, Kv::I8, Kv::I8I4, Kv::I4, Kv::I4m, Kv::I8I4m] {
            for swa in [Kv::Bf16, Kv::I8, Kv::Fp8] {
                for rows in [1, 17, 64, 65, 128] {
                    assert_eq!(ineligible(kv, swa, rows).is_empty(),
                        cuteafd_loader::families::inkling2::buckets_eligible(kv, swa, rows), "{kv:?}/{swa:?}/{rows}");
                }
            }
        }
    }

    /// BMS pages and wide decode refuse `on` by name and never probe; every non-BMS record,
    /// including the `i8` / `i8` launcher defaults, is eligible.
    #[test]
    fn ineligible_launches_name_their_reason_and_never_probe() -> Result<()> {
        for (kv, swa, rows, reason) in [(Kv::I4m, Kv::I8, 64, "BMS"), (Kv::I8I4m, Kv::Bf16, 64, "BMS"),
            (Kv::I8, Kv::I8, 128, "DECODE_ROWS=128"), (Kv::Bf16, Kv::Bf16, 65, "DECODE_ROWS=65")] {
            let facts = facts(DecodeGraphState::Captured, &package(), kv, swa, rows);
            assert!(facts.ineligible.iter().any(|r| r.contains(reason)), "{:?}", facts.ineligible);
            let error = decide(DecodeGraphBuckets::On, &facts, true).unwrap_err().to_string();
            assert!(error.contains(reason), "{error}");
            assert!(!decide(DecodeGraphBuckets::Auto, &facts, true)?);
        }
        for kv in [Kv::Bf16, Kv::Fp8, Kv::I8, Kv::I8I4, Kv::I4] {
            for swa in [Kv::Bf16, Kv::I8] {
                assert!(ineligible(kv, swa, 64).is_empty() && ineligible(kv, swa, 17).is_empty(), "{kv:?}/{swa:?}");
            }
        }
        Ok(())
    }

    /// The fused-input predicate is `begin_visit`'s own branch condition.
    #[test]
    fn fused_attention_input_matches_begin_visit() {
        let layers = include_str!("layers.rs");
        assert!(layers.contains("&& (if local { k.swa_format == GqaRowServingLayout::Bf16 } else { k.kv_format.legacy().is_some() }) {"));
        for (local, kv, swa, fused) in [(true, Kv::I8, Kv::Bf16, true), (true, Kv::Bf16, Kv::I8, false),
            (false, Kv::Fp8, Kv::I8, true), (false, Kv::Bf16, Kv::I8, true), (false, Kv::I8, Kv::Bf16, false),
            (false, Kv::I8I4, Kv::Bf16, false), (false, Kv::I4, Kv::Bf16, false)] {
            assert_eq!(live_twins::fused_attention_input(local, kv, swa), fused, "{local} {kv:?} {swa:?}");
        }
    }

    /// The installed expert capacities (`CUTEAFD_FP8_MOE_CAPACITIES` 1,16,80,128,...) sit on
    /// the ladder: rows 1 run capacity 1, 2..=16 capacity 16 and 17..=64 capacity 80, so a
    /// bucket and its live rows always share one package program. An off-ladder capacity or
    /// arithmetic route end fails closed by name.
    #[test]
    fn expert_capacities_and_routes_sit_on_the_ladder() -> Result<()> {
        let recipe = include_str!("../../../../../../native/cmake/shared/fp8_moe.cmake");
        let capacities = recipe.split("set(CUTEAFD_FP8_MOE_CAPACITIES \"").nth(1).unwrap().split('"').next().unwrap()
            .split(',').map(|value| value.parse::<usize>()).collect::<std::result::Result<Vec<_>, _>>()?;
        assert_eq!(capacities, [1, 16, 80, 128, 256, 1024, 4096]);
        // NVFP4 reports unknown (occupancy) routes; MXFP8 W8A8 one stream route per capacity.
        let unknown = |_: usize, _: usize| Ok(None);
        let stream = |capacity: usize, _: usize| Ok(Some((3, capacity)));
        for route in [&unknown as &dyn Fn(usize, usize) -> Result<Option<(u32, usize)>>, &stream] {
            let edges = expert_edges(&capacities, 64, route)?;
            assert_eq!(edges.iter().map(|edge| edge.skinny_rows).collect::<Vec<_>>(), [1, 16]);
            check_bucket_thresholds(&effective_zero_waste_row_buckets(64), &edges)?;
            for live in 1..=64 {
                let bucket = zero_waste_row_bucket(live, 64);
                let holds = |rows: usize| capacities.iter().copied().find(|&c| c >= rows);
                assert_eq!(holds(live), holds(bucket), "{live} -> {bucket}");
            }
        }
        let straddled = expert_edges(&[1, 24, 80], 64, unknown)?;
        assert!(check_bucket_thresholds(&effective_zero_waste_row_buckets(64), &straddled).unwrap_err()
            .to_string().contains("routed expert route"));
        let split = expert_edges(&capacities, 64, |capacity: usize, rows: usize|
            Ok(Some((if rows <= 40 { 1 } else { 3 }, if rows <= 40 { 40.min(capacity) } else { capacity }))))?;
        assert!(split.iter().any(|edge| edge.skinny_rows == 40));
        assert!(expert_edges(&[1, 16], 64, unknown).is_err(), "a package must hold the decode rows");
        Ok(())
    }

    /// The fixed kernel edges and the ladder clamped to `DECODE_ROWS`.
    #[test]
    fn ladder_is_shared_and_clamped_with_the_fixed_edges_on_it() {
        assert_eq!(effective_zero_waste_row_buckets(64), zero_waste_row_buckets(64));
        for rows in [1, 17, 40, 64] {
            let ladder = effective_zero_waste_row_buckets(rows);
            check_bucket_thresholds(&ladder, &ready(DecodeGraphState::Captured).edges).unwrap();
            for live in 1..=rows {
                assert!(ladder.contains(&zero_waste_row_bucket(live, rows)));
            }
        }
    }
}
