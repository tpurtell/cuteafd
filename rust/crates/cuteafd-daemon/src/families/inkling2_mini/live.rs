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
use crate::shared::decode_graph::{check_bucket_thresholds, effective_zero_waste_row_buckets,
    resolve_decode_graph_buckets_with_preflight, BucketReason, BucketedTailCapturePolicy, DecodeGraphBuckets,
    DecodeGraphState, LiveDecodeRequirements, LiveTailEvidence, ProjectionThreshold};
use anyhow::Result;
use cuteafd_core::GqaRowServingLayout as Kv;
use cuteafd_ffi::{draft_projection::ProjectionOutput, inkling2::producers::Precision,
    inkling2_mini::producers::Op, LiveDecodeAbiRequirements};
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

/// The export capacity of the decode programs the twins mirror.
const LIVE_DECODE_ROWS: usize = 64;

/// The BF16 projections the graph launches at bucket rows: `wo` and the router logits.
/// The relative-bias `(64, 1024)` projection keeps its exact program ([`super::layers::begin_visit`]).
pub(crate) const SECTION_PROJECTIONS: [(usize, usize, ProjectionOutput); 2] =
    [(3072, 2304, ProjectionOutput::Bf16), (2304, 128, ProjectionOutput::F32)];

/// The mode Mini resolves: `auto` on an unqualified family stays exact-row and probes nothing.
pub(crate) fn effective_mode(requested: DecodeGraphBuckets) -> DecodeGraphBuckets {
    match requested {
        DecodeGraphBuckets::Auto if !QUALIFIED => DecodeGraphBuckets::Off,
        mode => mode,
    }
}

/// Everything the Mini bucket decision reads: whether graphs capture, why this launch
/// cannot bucket, and the `*_live` programs and native live ABI the graph launches.
pub(crate) struct LiveFacts {
    pub graphs: DecodeGraphState,
    pub decode_rows: usize,
    pub ineligible: Vec<String>,
    pub required: BTreeSet<String>,
    pub abi: LiveDecodeAbiRequirements,
}

/// Whether the visit's attention input runs the fused `attn_prep` (local `bf16`, global
/// `bf16` / `fp8`); the integer records run the unfused clip / FIR / norm / KV-writer chain.
/// The same predicate as [`super::layers::begin_visit`]'s fused branch.
pub(crate) fn fused_attention_input(local: bool, kv_format: Kv, swa_format: Kv) -> bool {
    if local { swa_format == Kv::Bf16 } else { kv_format.legacy().is_some() }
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

/// The producer ops the bucketed graph launches for these formats; every one has a `*_live` twin.
pub(crate) fn section_ops(kv_format: Kv, swa_format: Kv) -> Vec<Op> {
    let mut ops = vec![
        Op::FastNorm,
        Op::ResidualNorm { queries: 1 },
        Op::ResidualNorm { queries: 3 },
        Op::AttnCrossPairNorm { broadcast_dest: true },
        Op::AttnCrossPairNorm { broadcast_dest: false },
        Op::ResidualPairNorm,
        Op::LoopBlendNormFast { slots: 1, broadcast_dest: false, broadcast_weight: false },
        Op::LoopBlendNormFast { slots: 3, broadcast_dest: true, broadcast_weight: true },
        Op::LoopBlendNormFast { slots: 3, broadcast_dest: false, broadcast_weight: false },
        Op::ControllerDown,
        Op::ControllerUp,
        Op::AttnInProjLocal,
        Op::AttnInProjGlobal,
        Op::Gate { precision: Precision::Bf16 },
        Op::Router,
    ];
    for replay in [true, false] {
        for starts_block in [true, false] {
            ops.push(Op::PostAttnConv { starts_block, replay });
        }
        ops.push(Op::PostMlpConvResidual { replay });
    }
    let mut unfused = false;
    for local in [true, false] {
        if fused_attention_input(local, kv_format, swa_format) {
            for replay in [true, false] {
                ops.push(Op::AttnPrep { local, fp8: !local && kv_format == Kv::Fp8, replay });
            }
            continue;
        }
        unfused = true;
        ops.push(Op::Clip { relative: false, key: false, global: !local, precision: Precision::Bf16 });
        ops.push(Op::Clip { relative: true, key: false, global: !local, precision: Precision::Bf16 });
        let pack = Op::KvPack { precision: Precision::Bf16, format: if local { swa_format } else { kv_format } };
        if !ops.contains(&pack) { ops.push(pack); }
    }
    if unfused {
        ops.push(Op::Clip { relative: false, key: true, global: false, precision: Precision::Bf16 });
        ops.push(Op::Norm { value: true, precision: Precision::Bf16 });
    }
    ops
}

/// The `(width, global)` FIR (strided and replay) the unfused integer-KV attention input
/// launches: static `h1024` for local, dynamic `h1024` for global.
pub(crate) fn section_convolutions(kv_format: Kv, swa_format: Kv) -> Vec<(usize, bool)> {
    [true, false].into_iter().filter(|&local| !fused_attention_input(local, kv_format, swa_format))
        .map(|local| (1024, !local)).collect()
}

/// Every family `*_live` twin the bucketed graph launches for these formats (`DECODE_ROWS <= 64`),
/// plus the BF16 projection twins.
pub(crate) fn required_programs(kv_format: Kv, swa_format: Kv) -> Result<BTreeSet<String>> {
    let live = |name: String| cuteafd_ffi::live_program_name(&name);
    let mut required = BTreeSet::new();
    for op in section_ops(kv_format, swa_format) {
        required.insert(live(op.name()?));
    }
    for (width, global) in section_convolutions(kv_format, swa_format) {
        let kind = if global { "dynamic" } else { "static" };
        required.insert(live(format!("inkling2_conv_{kind}_h{width}_f32_strided")));
        required.insert(live(format!("inkling2_conv_{kind}_h{width}_f32_replay")));
    }
    required.insert(live(format!("inkling2_mini_local_attention_decode_{}_v2_m{LIVE_DECODE_ROWS}",
        swa_format.program_tag())));
    required.insert(live(format!("inkling2_mini_global_attention_decode_{}_v2_m{LIVE_DECODE_ROWS}",
        kv_format.program_tag())));
    required.insert(live("inkling2_mini_expert_input_quant".into()));
    for (k, n, output) in SECTION_PROJECTIONS {
        required.insert(live(output.program_name(k, n)));
    }
    Ok(required)
}

/// The native live ABI the graph calls: narrow (taps, K/V FIR input), BF16 + F32 widen and
/// row copies (residual arena, loop boundaries, taps).
pub(crate) fn abi() -> LiveDecodeAbiRequirements {
    LiveDecodeAbiRequirements { load_narrow_f32_bf16: true, bf16_f32_add: true, copy_rows: true, ..Default::default() }
}

/// This launch's startup [`LiveFacts`].
pub(crate) fn facts(graphs: DecodeGraphState, kv_format: Kv, swa_format: Kv, decode_rows: usize) -> Result<LiveFacts> {
    Ok(LiveFacts { graphs, decode_rows, ineligible: ineligible(kv_format, swa_format, decode_rows),
        required: required_programs(kv_format, swa_format)?, abi: abi() })
}

/// What `facts` needs that the loaded build lacks: native live ABI symbols, and required
/// programs that are missing or lack the trailing `live_rows_ptr` ABI.
pub(crate) fn missing_live(facts: &LiveFacts, programs: &cuteafd_ffi::programs::Programs<'_>,
    library: &cuteafd_ffi::NativeLibrary) -> Vec<String> {
    let mut missing = library.missing_live_decode_abi(facts.abi).into_iter().map(str::to_owned).collect::<Vec<_>>();
    for name in &facts.required {
        match programs.spec_optional(name) {
            Ok(Some(spec)) if spec.pointers.last().map(String::as_str) == Some(cuteafd_ffi::LIVE_ROWS_POINTER)
                && spec.geometry["live_rows"].as_bool() == Some(true) => (),
            Ok(Some(_)) => missing.push(format!("{name} has an incompatible live-row ABI")),
            Ok(None) => missing.push(name.clone()),
            Err(err) => missing.push(format!("{name}: {err:#}")),
        }
    }
    missing
}

/// The one Mini bucket decision: `off` stays exact-row without probing; `on` fails closed
/// unless graphs capture, the launch is eligible, nothing is `missing` and the route
/// thresholds (`edges`) sit on the ladder; `auto` ([`QUALIFIED`]) checks the same and
/// falls back to exact rows instead of failing. With a drafter (`taps`) an active decision
/// also validates the in-graph tap segment under [`TAIL_CAPTURE_POLICY`].
pub(crate) fn decide(requested: DecodeGraphBuckets, facts: &LiveFacts, edges: &[ProjectionThreshold], taps: bool,
    missing: impl FnOnce(&LiveFacts) -> Vec<String>) -> Result<bool> {
    let mode = effective_mode(requested);
    // The (ineligible, missing) lists the resolver checked, for the tap segment's evidence.
    let checked = std::cell::RefCell::new(None);
    let active = resolve_decode_graph_buckets_with_preflight(FAMILY, requested, facts.graphs,
        &effective_zero_waste_row_buckets(facts.decode_rows),
        (mode != requested).then_some(BucketReason::FamilyUnqualified),
        || {
            let lists = if facts.ineligible.is_empty() {
                (Vec::new(), missing(facts))
            } else {
                (facts.ineligible.clone(), Vec::new())
            };
            *checked.borrow_mut() = Some(lists.clone());
            LiveDecodeRequirements::checked(lists.0, lists.1)
        },
        |buckets| check_bucket_thresholds(buckets, edges))?;
    if active && taps {
        let (ineligible, missing) = checked.into_inner()
            .unwrap_or_else(|| (vec!["the tap requirements were never checked".into()], Vec::new()));
        let requirements = LiveDecodeRequirements::checked(ineligible, missing);
        TAIL_CAPTURE_POLICY.validate(TAP_SEGMENT,
            Some(&LiveTailEvidence { requirements: &requirements, bitwise_gate_ref: TAP_BITWISE_GATE }))?;
    }
    Ok(active)
}

/// Route edges the ladder may never straddle, fixed in the pinned kernels and absent from
/// their export geometry: the controller-down split-K decode route (`decode_limit=16` in
/// `inkling2_loop_controller.py`) and the fused attention-input projections' stock TMA tile
/// (`STOCK_TILES` rows 16 in `inkling2_mini_projections.py`).
pub(crate) fn static_edges() -> Vec<ProjectionThreshold> {
    vec![ProjectionThreshold { name: "Inkling 2 Mini controller down decode route", skinny_rows: 16 },
        ProjectionThreshold { name: "Inkling 2 Mini attention-input stock tile", skinny_rows: 16 }]
}

/// Row-tile edges below `max_rows` a program declares (`tiles_by_rows`).
pub(crate) fn tile_edges(spec: &cuteafd_ffi::programs::ProgramSpec, max_rows: usize) -> Vec<usize> {
    crate::families::inkling2::live::tile_edges(spec, max_rows)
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

    fn ready(graphs: DecodeGraphState) -> LiveFacts {
        facts(graphs, Kv::Fp8, Kv::Bf16, 64).unwrap()
    }

    /// The default `auto` (qualified) resolves like `on` but falls back to exact rows on
    /// everything `on` refuses; `off` never probes.
    #[test]
    fn qualified_auto_buckets_and_falls_back_where_on_fails_closed() -> Result<()> {
        assert!(QUALIFIED);
        assert_eq!(DecodeGraphBuckets::default(), DecodeGraphBuckets::Auto);
        assert_eq!(effective_mode(DecodeGraphBuckets::Auto), DecodeGraphBuckets::Auto);
        assert_eq!(effective_mode(DecodeGraphBuckets::On), DecodeGraphBuckets::On);
        let unprobed = |_: &LiveFacts| -> Vec<String> { panic!("this decision must not probe live programs") };
        let nothing = |_: &LiveFacts| Vec::new();
        let edges = static_edges();
        let zero = DecodeGraphState::effective(true, [disabled(0)]);
        assert_eq!(zero, DecodeGraphState::NoReserve);
        for graphs in [DecodeGraphState::Captured, zero, DecodeGraphState::Off] {
            for taps in [false, true] {
                assert!(!decide(DecodeGraphBuckets::Off, &ready(graphs), &edges, taps, unprobed)?);
            }
        }
        for mode in [DecodeGraphBuckets::Auto, DecodeGraphBuckets::On] {
            for taps in [false, true] {
                assert!(decide(mode, &ready(DecodeGraphState::Captured), &edges, taps, nothing)?);
            }
        }
        let error = decide(DecodeGraphBuckets::On, &ready(zero), &edges, true, nothing).unwrap_err().to_string();
        assert!(error.contains("GPU_GRAPH_RESERVE") && error.contains(FAMILY), "{error}");
        assert!(!decide(DecodeGraphBuckets::Auto, &ready(zero), &edges, true, nothing)?);
        let error = decide(DecodeGraphBuckets::On, &ready(DecodeGraphState::Off), &edges, true, nothing).unwrap_err().to_string();
        assert!(error.contains("--decode-graphs true"), "{error}");
        assert!(!decide(DecodeGraphBuckets::Auto, &ready(DecodeGraphState::Off), &edges, true, nothing)?);
        let missing = |_: &LiveFacts| vec!["inkling2_mini_router_e128_k8_live".to_string()];
        let error = decide(DecodeGraphBuckets::On, &ready(DecodeGraphState::Captured), &edges, true, missing)
            .unwrap_err().to_string();
        assert!(error.contains("inkling2_mini_router_e128_k8_live"), "{error}");
        assert!(!decide(DecodeGraphBuckets::Auto, &ready(DecodeGraphState::Captured), &edges, true, missing)?);
        let straddled = [ProjectionThreshold { name: "Inkling 2 Mini test tile", skinny_rows: 20 }];
        let error = decide(DecodeGraphBuckets::On, &ready(DecodeGraphState::Captured), &straddled, false, nothing)
            .unwrap_err().to_string();
        assert!(error.contains("Inkling 2 Mini test tile"), "{error}");
        assert!(!decide(DecodeGraphBuckets::Auto, &ready(DecodeGraphState::Captured), &straddled, false, nothing)?);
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
        let unprobed = |_: &LiveFacts| -> Vec<String> { panic!("ineligible launch probed") };
        for (kv, swa, rows, reason) in [(Kv::I4m, Kv::I8, 64, "BMS"), (Kv::I8I4m, Kv::Bf16, 64, "BMS"),
            (Kv::I8, Kv::I8, 128, "DECODE_ROWS=128"), (Kv::Bf16, Kv::Bf16, 65, "DECODE_ROWS=65")] {
            let facts = facts(DecodeGraphState::Captured, kv, swa, rows)?;
            assert!(facts.ineligible.iter().any(|r| r.contains(reason)), "{:?}", facts.ineligible);
            let error = decide(DecodeGraphBuckets::On, &facts, &static_edges(), true, unprobed).unwrap_err().to_string();
            assert!(error.contains(reason), "{error}");
            assert!(!decide(DecodeGraphBuckets::Auto, &facts, &static_edges(), true, unprobed)?);
        }
        for kv in [Kv::Bf16, Kv::Fp8, Kv::I8, Kv::I8I4, Kv::I4] {
            for swa in [Kv::Bf16, Kv::I8] {
                assert!(ineligible(kv, swa, 64).is_empty() && ineligible(kv, swa, 17).is_empty(), "{kv:?}/{swa:?}");
            }
        }
        Ok(())
    }

    /// The twins name the exact programs `MiniKernels` binds: the fused glue on every launch,
    /// `attn_prep` for the fused records and the BF16 clip / norm / KV writer / `h1024` FIR
    /// chain for the integer ones, both decode attentions at `m64`, the quantizer and the
    /// two BF16 projections (never the relative-bias projection).
    #[test]
    fn required_twins_follow_formats() -> Result<()> {
        let always = ["inkling2_mini_fast_norm_h2304_bf16_live", "inkling2_mini_residual_norm_q1_c5_live",
            "inkling2_mini_residual_norm_q3_c5_live", "inkling2_mini_attn_cross_pair_norm_live",
            "inkling2_mini_attn_cross_pair_norm_bcast_live", "inkling2_mini_residual_pair_norm_s1_live",
            "inkling2_mini_loop_blend_norm_fast_s1_live", "inkling2_mini_loop_blend_norm_fast_s3_live",
            "inkling2_mini_loop_blend_norm_fast_s3_bcast_live", "inkling2_mini_controller_down_live",
            "inkling2_mini_controller_up_live", "inkling2_mini_attn_in_proj_local_live",
            "inkling2_mini_attn_in_proj_global_live", "inkling2_mini_gate_h3072_bf16_live",
            "inkling2_mini_router_e128_k8_live", "inkling2_mini_post_attn_conv_start_replay_live",
            "inkling2_mini_post_attn_conv_cont_strided_live", "inkling2_mini_post_mlp_conv_residual_replay_live",
            "inkling2_mini_post_mlp_conv_residual_strided_live", "inkling2_mini_expert_input_quant_live",
            "draft_bf16_k3072_n2304_live", "draft_bf16_k2304_n128_f32_live"];
        // Fused records: `attn_prep` packs, so no clip, value norm, KV writer or FIR twin.
        let fused = required_programs(Kv::Fp8, Kv::Bf16)?;
        for name in always.iter().copied().chain(["inkling2_mini_attn_prep_local_bf16_replay_live",
            "inkling2_mini_attn_prep_local_bf16_strided_live", "inkling2_mini_attn_prep_global_fp8_replay_live",
            "inkling2_mini_attn_prep_global_fp8_strided_live", "inkling2_mini_local_attention_decode_bf16_v2_m64_live",
            "inkling2_mini_global_attention_decode_fp8_v2_m64_live"]) {
            assert!(fused.contains(name), "{name} not in {fused:?}");
        }
        assert!(!fused.iter().any(|name| name.contains("clip") || name.contains("kv_pack") || name.contains("inkling2_conv_")
            || name.contains("norm_v") || name.contains("k64_n1024") || name.contains("m128") || name.contains("fast_router")));
        assert_eq!(required_programs(Kv::Bf16, Kv::Bf16)?.iter().filter(|n| n.contains("attn_prep_global_bf16")).count(), 2);
        // The launcher defaults (`GQA_KV_CACHE=i8`, `SWA_KV_CACHE=i8`): no `attn_prep`.
        let default = required_programs(Kv::I8, Kv::I8)?;
        for name in always.iter().copied().chain(["inkling2_mini_clip_local_q_bf16_live",
            "inkling2_mini_clip_local_r_bf16_live", "inkling2_mini_clip_global_q_bf16_live",
            "inkling2_mini_clip_global_r_bf16_live", "inkling2_mini_clip_local_k_bf16_live",
            "inkling2_mini_norm_v_h8_d128_bf16_live", "inkling2_mini_kv_pack_i8_bf16_v2_live",
            "inkling2_conv_static_h1024_f32_strided_live", "inkling2_conv_static_h1024_f32_replay_live",
            "inkling2_conv_dynamic_h1024_f32_strided_live", "inkling2_conv_dynamic_h1024_f32_replay_live",
            "inkling2_mini_local_attention_decode_i8_v2_m64_live", "inkling2_mini_global_attention_decode_i8_v2_m64_live"]) {
            assert!(default.contains(name), "{name} not in {default:?}");
        }
        assert!(!default.iter().any(|name| name.contains("attn_prep") || name.contains("h2304_f32")));
        assert_eq!(default.iter().filter(|name| name.contains("kv_pack")).count(), 1, "one shared i8 writer");
        // Mixed: a fused local ring with an integer global record, and the reverse.
        let mixed = required_programs(Kv::I8I4, Kv::Bf16)?;
        assert!(mixed.contains("inkling2_mini_attn_prep_local_bf16_strided_live")
            && mixed.contains("inkling2_mini_kv_pack_i8_i4_bf16_v2_live")
            && mixed.contains("inkling2_conv_dynamic_h1024_f32_replay_live")
            && !mixed.iter().any(|name| name.contains("conv_static") || name.contains("clip_local_q")));
        let reverse = required_programs(Kv::Fp8, Kv::I8)?;
        assert!(reverse.contains("inkling2_mini_attn_prep_global_fp8_replay_live")
            && reverse.contains("inkling2_mini_kv_pack_i8_bf16_v2_live")
            && reverse.contains("inkling2_conv_static_h1024_f32_strided_live")
            && !reverse.iter().any(|name| name.contains("conv_dynamic") || name.contains("clip_global")));
        assert_eq!(required_programs(Kv::I4, Kv::I8)?.iter().filter(|name| name.contains("kv_pack")).count(), 2);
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
            assert_eq!(fused_attention_input(local, kv, swa), fused, "{local} {kv:?} {swa:?}");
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
            check_bucket_thresholds(&ladder, &static_edges()).unwrap();
            for live in 1..=rows {
                assert!(ladder.contains(&zero_waste_row_bucket(live, rows)));
            }
        }
    }
}
