//! Inkling 2 (Small) zero-waste bucketed decode graphs (#650): the family's use of the
//! shared `--decode-graph-buckets` switch (`shared::decode_graph`).
//!
//! Exact-row keys are the default: a rank-local section captured at `rows` replays for that
//! live count only. Bucketed, a decode/verify unit of `L` live rows records and replays its
//! sections at `B = zero_waste_row_bucket(L, decode_rows)`: every launch inside a section is
//! the program's `*_live` twin (or a native live kernel) at `B` rows with the rank's step
//! header as `live_rows_ptr` ([`super::layers::Kernels::section`]). The packed metadata pads
//! rows `L..B` (position 0, slots -1, own segment start, table 0) and the header is uploaded
//! on each rank's decode stream once per step, before any section ([`super::prefill`]).
//!
//! Outside the sections everything keeps exact rows: metadata uploads, the embedding, peer
//! pushes, waits and head reductions, the TP2 attention input mix for the peer, expert
//! dispatch, the head, greedy selection and drafter taps
//! ([`BucketedTailCapturePolicy::ExactRowOutsideGraph`]).
//!
//! One documented exception is not zero-waste: the relative-bias pad copy and its 64->1024
//! BF16 projection run their exact programs over `B * heads` rows ([`super::layers::attend_heads`]).
use crate::shared::decode_graph::{check_bucket_thresholds, effective_zero_waste_row_buckets,
    resolve_decode_graph_buckets_with_preflight, BucketReason, BucketedTailCapturePolicy, DecodeGraphBuckets,
    DecodeGraphState, LiveDecodeRequirements, ProjectionThreshold};
use anyhow::Result;
use cuteafd_core::GqaRowServingLayout as Kv;
use cuteafd_ffi::{draft_projection::ProjectionOutput, inkling2::producers::{Op, Precision}, LiveDecodeAbiRequirements};
use std::collections::BTreeSet;

/// Family name the shared resolver logs and errors with.
pub(crate) const FAMILY: &str = "inkling2";

/// Inkling 2 bucketed decode graphs cleared bitwise `spec == decode`, lossless, fidelity,
/// graph-memory and ABBA qualification on the inkling2-exl3-min card (#650), so the default
/// `auto` resolves like `on` and falls back to exact rows instead of failing.
pub(crate) const QUALIFIED: bool = cuteafd_loader::serving_capacity::inkling2_graphs::BUCKETS_QUALIFIED;

/// The head, greedy selection and drafter taps stay outside the graphs at exact rows.
pub(crate) const TAIL_CAPTURE_POLICY: BucketedTailCapturePolicy = BucketedTailCapturePolicy::ExactRowOutsideGraph;

/// The export capacity of the decode programs the twins mirror.
const LIVE_DECODE_ROWS: usize = 64;

/// The mode Inkling resolves: `auto` on an unqualified family stays exact-row and probes nothing.
pub(crate) fn effective_mode(requested: DecodeGraphBuckets) -> DecodeGraphBuckets {
    match requested {
        DecodeGraphBuckets::Auto if !QUALIFIED => DecodeGraphBuckets::Off,
        mode => mode,
    }
}

/// Everything the Inkling bucket decision reads: whether graphs capture, why this launch
/// cannot bucket, and the `*_live` programs and native live ABI its sections launch.
/// Startup gathers them before any module loads ([`super::startup`]) so the twins it binds
/// are part of the sampled pre-weight code; the compact (trellis / FP8) projection twins
/// depend on the delivered weights and are bound and checked by the placed execution
/// ([`super::engine::Execution::bind_buckets`]), which fails closed on any it lacks.
pub(crate) struct LiveFacts {
    pub graphs: DecodeGraphState,
    pub decode_rows: usize,
    pub ineligible: Vec<String>,
    pub required: BTreeSet<String>,
    pub abi: LiveDecodeAbiRequirements,
    /// `cuteafd_cuda_residual_add_f32_live_async` (F32 residual adds; not a shared ABI flag).
    pub f32_add: bool,
}

/// Why this launch cannot bucket: BMS pages stay exact-row and wide (`DECODE_ROWS > 64`)
/// decode is unqualified. Every non-BMS global record (`bf16`, `fp8`, `i8`, `i8:i4`, `i4`,
/// including the `i8` default) and both SWA records (`bf16`, the `i8` default) have decode
/// attention and KV writer twins. Graphs off and a zero reserve are the shared resolver's
/// [`DecodeGraphState`] reasons.
pub(crate) fn ineligible(kv_format: Kv, swa_format: Kv, decode_rows: usize) -> Vec<String> {
    let mut out = Vec::new();
    if kv_format.bms_layout().is_some() {
        out.push(format!("BMS KV format {} requires exact-row execution (live_rows=False)", kv_format.label()));
    }
    if !matches!(swa_format, Kv::Bf16 | Kv::I8) {
        out.push(format!("SWA_KV_CACHE={} has no *_live decode twins; use i8 or bf16", swa_format.label()));
    }
    if decode_rows > LIVE_DECODE_ROWS {
        out.push(format!("DECODE_ROWS={decode_rows} live decode buckets are unqualified (the m128 *_live twins \
            have no bitwise receipt); wide decode stays exact-row"));
    }
    out
}

/// The producer ops a bucketed section launches (attention input, clips, gate, value norm,
/// the F32 KV writers, the residual mix and the router); every one has a `*_live` twin.
pub(crate) fn section_ops(kv_format: Kv, swa_format: Kv) -> Vec<Op> {
    let mut ops = vec![
        Op::Norm { value: false, precision: Precision::Bf16 },
        Op::Norm { value: true, precision: Precision::F32 },
        Op::Gate { situ: false, precision: Precision::F32 },
        Op::Residual { queries: 1, addend: false },
        Op::Router,
        Op::KvPack { precision: Precision::F32, format: swa_format },
    ];
    for (relative, key, global) in [(false, false, false), (false, false, true), (true, false, false),
        (true, false, true), (false, true, false)] {
        ops.push(Op::Clip { relative, key, global, precision: Precision::F32 });
    }
    if kv_format != swa_format && kv_format.bms_layout().is_none() {
        ops.push(Op::KvPack { precision: Precision::F32, format: kv_format });
    }
    ops
}

/// The BF16 ordered-K16 projections a section launches at bucket rows (`DraftProjections`):
/// every target shape except the relative-bias `(64, 1024)` projection, which keeps its
/// exact program over `rows * heads` rows.
pub(crate) fn section_projections(parts: usize) -> [(usize, usize); 7] {
    [(4608, 6144 / parts), (4608, 768 / parts), (4608, 1024 / parts), (4608, 48 / parts),
        (4608, 32 / parts), (4608, 384), (6144 / parts, 4608)]
}

/// Every family `*_live` twin bucketed sections launch for these formats, head parts and
/// decode capacity (`_m64` / `_m128` for attention and FIR replay), plus the BF16
/// projection twins. Compact projection twins are the placed execution's.
pub(crate) fn required_programs(kv_format: Kv, swa_format: Kv, parts: usize, decode_rows: usize) -> Result<BTreeSet<String>> {
    let cap = cuteafd_loader::families::inkling2::execution::replay_capacity(decode_rows);
    let tp = if parts == 2 { "_tp2" } else { "" };
    let live = |name: String| cuteafd_ffi::live_program_name(&name);
    let mut required = BTreeSet::new();
    for op in section_ops(kv_format, swa_format) {
        required.insert(live(op.rank_name(parts)?));
    }
    let kv = 1024 / parts;
    let replay = if cap == 64 { "" } else { "_m128" };
    for (width, dynamic) in [(4608, false), (kv, false), (kv, true)] {
        let kind = if dynamic { "dynamic" } else { "static" };
        required.insert(live(format!("inkling2_conv_{kind}_h{width}_f32_strided")));
        required.insert(live(format!("inkling2_conv_{kind}_h{width}_f32_replay{replay}")));
    }
    required.insert(live(format!("inkling2_local_attention_decode_{}_v2_m{cap}{tp}", swa_format.program_tag())));
    required.insert(live(format!("inkling2_global_attention_decode_{}_v2_m{cap}{tp}", kv_format.program_tag())));
    required.insert(live("inkling2_expert_input_quant".into()));
    for (k, n) in section_projections(parts) {
        required.insert(live(ProjectionOutput::F32.program_name(k, n)));
    }
    Ok(required)
}

/// The native live ABI the sections call: narrow, BF16 + F32 widen and row copies.
pub(crate) fn abi() -> LiveDecodeAbiRequirements {
    LiveDecodeAbiRequirements { load_narrow_f32_bf16: true, bf16_f32_add: true, copy_rows: true, ..Default::default() }
}

/// This launch's startup [`LiveFacts`].
pub(crate) fn facts(graphs: DecodeGraphState, kv_format: Kv, swa_format: Kv, parts: usize, decode_rows: usize)
    -> Result<LiveFacts> {
    Ok(LiveFacts { graphs, decode_rows, ineligible: ineligible(kv_format, swa_format, decode_rows),
        required: required_programs(kv_format, swa_format, parts, decode_rows)?, abi: abi(), f32_add: true })
}

/// What `facts` needs that the loaded build lacks: native live ABI symbols, and required
/// programs that are missing or lack the trailing `live_rows_ptr` ABI.
pub(crate) fn missing_live(facts: &LiveFacts, programs: &cuteafd_ffi::programs::Programs<'_>,
    library: &cuteafd_ffi::NativeLibrary) -> Vec<String> {
    let mut missing = library.missing_live_decode_abi(facts.abi).into_iter().map(str::to_owned).collect::<Vec<_>>();
    if facts.f32_add && !library.f32_add().is_ok_and(|add| add.has_live()) {
        missing.push("cuteafd_cuda_residual_add_f32_live_async".into());
    }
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

/// The one Inkling bucket decision: `off` stays exact-row without probing; `on` fails closed
/// unless graphs capture, the launch is eligible, nothing is `missing` and the route
/// thresholds (`edges`) sit on the ladder; `auto` ([`QUALIFIED`]) checks the same and falls
/// back to exact rows instead of failing.
pub(crate) fn decide(requested: DecodeGraphBuckets, facts: &LiveFacts, edges: &[ProjectionThreshold],
    missing: impl FnOnce(&LiveFacts) -> Vec<String>) -> Result<bool> {
    let mode = effective_mode(requested);
    let active = resolve_decode_graph_buckets_with_preflight(FAMILY, requested, facts.graphs,
        &effective_zero_waste_row_buckets(facts.decode_rows),
        (mode != requested).then_some(BucketReason::FamilyUnqualified),
        || if facts.ineligible.is_empty() {
            LiveDecodeRequirements::checked(Vec::new(), missing(facts))
        } else {
            LiveDecodeRequirements::checked(facts.ineligible.clone(), Vec::new())
        },
        |buckets| check_bucket_thresholds(buckets, edges))?;
    if active { TAIL_CAPTURE_POLICY.validate("inkling2 head/greedy/drafter taps", None)?; }
    Ok(active)
}

/// Route edges the bucket ladder may never straddle before any weight loads: the native FP8
/// projections take their decode program through 64 rows and the prefill program above.
pub(crate) fn static_edges() -> Vec<ProjectionThreshold> {
    vec![ProjectionThreshold { name: "Inkling FP8 decode route", skinny_rows: LIVE_DECODE_ROWS }]
}

/// Row-tile edges below `max_rows` a program declares (`tiles_by_rows`): the ordered-K16
/// BF16 projections pick a tile by `rows`.
pub(crate) fn tile_edges(spec: &cuteafd_ffi::programs::ProgramSpec, max_rows: usize) -> Vec<usize> {
    let mut edges = spec.geometry.get("tiles_by_rows").and_then(|v| v.as_array()).into_iter().flatten()
        .filter_map(|entry| entry.as_array()?.first()?.as_u64())
        .filter_map(|rows| usize::try_from(rows).ok()).filter(|&rows| rows > 0 && rows < max_rows)
        .collect::<Vec<_>>();
    edges.sort_unstable();
    edges.dedup();
    edges
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::decode_graph::{zero_waste_row_bucket, zero_waste_row_buckets};
    use cuteafd_loader::placement::graph_reserve::disabled;

    fn ready(graphs: DecodeGraphState) -> LiveFacts {
        facts(graphs, Kv::Fp8, Kv::Bf16, 1, 64).unwrap()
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
        let zero = DecodeGraphState::effective(true, [disabled(0), disabled(1)]);
        assert_eq!(zero, DecodeGraphState::NoReserve);
        for graphs in [DecodeGraphState::Captured, zero, DecodeGraphState::Off] {
            assert!(!decide(DecodeGraphBuckets::Off, &ready(graphs), &edges, unprobed)?);
        }
        for mode in [DecodeGraphBuckets::Auto, DecodeGraphBuckets::On] {
            assert!(decide(mode, &ready(DecodeGraphState::Captured), &edges, nothing)?);
        }
        let error = decide(DecodeGraphBuckets::On, &ready(zero), &edges, nothing).unwrap_err().to_string();
        assert!(error.contains("GPU_GRAPH_RESERVE") && error.contains(FAMILY), "{error}");
        assert!(!decide(DecodeGraphBuckets::Auto, &ready(zero), &edges, nothing)?);
        let error = decide(DecodeGraphBuckets::On, &ready(DecodeGraphState::Off), &edges, nothing).unwrap_err().to_string();
        assert!(error.contains("--decode-graphs true"), "{error}");
        assert!(!decide(DecodeGraphBuckets::Auto, &ready(DecodeGraphState::Off), &edges, nothing)?);
        let missing = |_: &LiveFacts| vec!["inkling2_router_e384_k8_live".to_string()];
        let error = decide(DecodeGraphBuckets::On, &ready(DecodeGraphState::Captured), &edges, missing)
            .unwrap_err().to_string();
        assert!(error.contains("inkling2_router_e384_k8_live"), "{error}");
        assert!(!decide(DecodeGraphBuckets::Auto, &ready(DecodeGraphState::Captured), &edges, missing)?);
        let straddled = [ProjectionThreshold { name: "Inkling test tile", skinny_rows: 20 }];
        let error = decide(DecodeGraphBuckets::On, &ready(DecodeGraphState::Captured), &straddled, nothing)
            .unwrap_err().to_string();
        assert!(error.contains("Inkling test tile"), "{error}");
        assert!(!decide(DecodeGraphBuckets::Auto, &ready(DecodeGraphState::Captured), &straddled, nothing)?);
        assert!(!TAIL_CAPTURE_POLICY.captures_in_bucketed_graph());
        Ok(())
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

    /// BMS pages and wide decode refuse `on` by name, keep `auto` exact and never probe; every
    /// non-BMS record, including the `i8` / `i8` launcher defaults, is eligible.
    #[test]
    fn ineligible_launches_name_their_reason_and_never_probe() -> Result<()> {
        let unprobed = |_: &LiveFacts| -> Vec<String> { panic!("ineligible launch probed") };
        for (kv, swa, rows, reason) in [(Kv::I4m, Kv::I8, 64, "BMS"), (Kv::I8I4m, Kv::Bf16, 64, "BMS"),
            (Kv::I8, Kv::I8, 128, "DECODE_ROWS=128")] {
            let facts = facts(DecodeGraphState::Captured, kv, swa, 1, rows)?;
            assert!(facts.ineligible.iter().any(|r| r.contains(reason)), "{:?}", facts.ineligible);
            let error = decide(DecodeGraphBuckets::On, &facts, &static_edges(), unprobed).unwrap_err().to_string();
            assert!(error.contains(reason), "{error}");
            assert!(!decide(DecodeGraphBuckets::Auto, &facts, &static_edges(), unprobed)?);
        }
        for kv in [Kv::Bf16, Kv::Fp8, Kv::I8, Kv::I8I4, Kv::I4] {
            for swa in [Kv::Bf16, Kv::I8] {
                assert!(ineligible(kv, swa, 64).is_empty() && ineligible(kv, swa, 17).is_empty(), "{kv:?}/{swa:?}");
            }
        }
        Ok(())
    }

    /// The twins name the exact programs `Kernels` binds: rank producers, strided and replay
    /// FIR, both decode attentions at the decode capacity, the quantizer and the section
    /// projections (never the relative-bias projection).
    #[test]
    fn required_twins_follow_formats_parts_and_capacity() -> Result<()> {
        let whole = required_programs(Kv::Fp8, Kv::Bf16, 1, 64)?;
        for name in ["inkling2_norm_h4608_bf16_live", "inkling2_norm_v_h8_d128_f32_live", "inkling2_gate_h6144_f32_live",
            "inkling2_clip_local_k_f32_live", "inkling2_clip_global_r_f32_live", "inkling2_residual_q1_keep_live",
            "inkling2_router_e384_k8_live", "inkling2_kv_pack_bf16_f32_v2_live", "inkling2_kv_pack_fp8_f32_v2_live",
            "inkling2_conv_static_h4608_f32_strided_live", "inkling2_conv_dynamic_h1024_f32_replay_live",
            "inkling2_local_attention_decode_bf16_v2_m64_live", "inkling2_global_attention_decode_fp8_v2_m64_live",
            "inkling2_expert_input_quant_live", "draft_bf16_k4608_n6144_f32_live", "draft_bf16_k6144_n4608_f32_live"] {
            assert!(whole.contains(name), "{name} not in {whole:?}");
        }
        assert!(!whole.iter().any(|name| name.contains("k64_n1024") || name.contains("_tp2") || name.contains("_m128")));
        let split = required_programs(Kv::Bf16, Kv::Bf16, 2, 48)?;
        for name in ["inkling2_gate_h3072_f32_live", "inkling2_clip_local_q_f32_tp2_live", "inkling2_kv_pack_bf16_f32_v2_tp2_live",
            "inkling2_norm_v_h4_d128_f32_live", "inkling2_conv_dynamic_h512_f32_strided_live",
            "inkling2_global_attention_decode_bf16_v2_m64_tp2_live", "draft_bf16_k3072_n4608_f32_live"] {
            assert!(split.contains(name), "{name} not in {split:?}");
        }
        // One shared format packs once.
        assert_eq!(split.iter().filter(|name| name.contains("kv_pack")).count(), 1);
        // The launcher defaults (`GQA_KV_CACHE=i8`, `SWA_KV_CACHE=i8`) and the other integer records.
        for parts in [1, 2] {
            let tp = if parts == 2 { "_tp2" } else { "" };
            let default = required_programs(Kv::I8, Kv::I8, parts, 64)?;
            for name in [format!("inkling2_kv_pack_i8_f32_v2{tp}_live"),
                format!("inkling2_local_attention_decode_i8_v2_m64{tp}_live"),
                format!("inkling2_global_attention_decode_i8_v2_m64{tp}_live")] {
                assert!(default.contains(&name), "{name} not in {default:?}");
            }
            assert_eq!(default.iter().filter(|name| name.contains("kv_pack")).count(), 1);
            for (kv, tag) in [(Kv::I8I4, "i8_i4"), (Kv::I4, "i4")] {
                let integer = required_programs(kv, Kv::I8, parts, 64)?;
                for name in [format!("inkling2_kv_pack_{tag}_f32_v2{tp}_live"), format!("inkling2_kv_pack_i8_f32_v2{tp}_live"),
                    format!("inkling2_global_attention_decode_{tag}_v2_m64{tp}_live")] {
                    assert!(integer.contains(&name), "{name} not in {integer:?}");
                }
            }
        }
        Ok(())
    }

    fn guard_lines(source: &str, patterns: &[&str]) -> Vec<String> {
        source.split("\n#[cfg(test)]\nmod tests").next().unwrap().lines().map(str::trim)
            .filter(|line| !line.starts_with("//") && patterns.iter().any(|p| line.contains(p)))
            .map(str::to_owned).collect()
    }

    /// The exact-row (`off` / `auto` fallback) path is unchanged: every bucketed deviation in
    /// the launch bodies and the decode hooks sits behind one of these guards, each live match
    /// keeps the exact launch as its `None` arm, and the exact-only bodies never name the live path.
    #[test]
    fn exact_row_path_is_unchanged_behind_explicit_bucket_guards() {
        let layers = include_str!("layers.rs");
        assert_eq!(guard_lines(layers, &["live_ptr()", ".live.get()", "project_exact(", "section("]), [
            "unsafe { match self.live_ptr() {",
            "if let Some(live) = self.live_ptr() {",
            "if let Some(live) = self.live_ptr() {",
            "return unsafe { match self.live_ptr() {",
            "return unsafe { match self.live_ptr() {",
            "match self.live.get() {",
            "unsafe { match self.live_ptr() {",
            "ensure!(self.live.get().is_none(), \"Inkling head reduction runs outside bucketed sections at exact rows\");",
            "unsafe { match self.live_ptr() {",
            "fn project_exact(&self, owner: &impl UnitBuffers<'a>, input: Buffer, weight: Buffer, output: Buffer,",
            "unsafe { match self.live_ptr() {",
            "unsafe { match self.live_ptr() {",
            "fn live_ptr(&self) -> Option<*const u32> { self.live.get().map(cuteafd_ffi::DecodeStepHeaderDeviceRef::live_rows_ptr) }",
            "unsafe { match kernels.live_ptr() {",
            "k.project_exact(owner, slice(b(\"relative_input\")?, first*64*2, count*64*2)?,",
            "return match k.live.get() {",
            "let tiles = if k.live.get().is_some() { rows } else { tiles };",
            "match k.live_ptr() {",
            "} else { match k.live_ptr() {",
        ], "a new bucketed deviation in layers.rs must be guarded and listed here");
        // Each live match keeps dev's exact call as its `None` arm.
        for exact in ["None => producer.launch(buffers, rows, residual, stream),",
            "None => program.launch(buffers,rows,slots,slot_stride,lag_stride,replay_stride,owner.stream().raw),",
            "None => program.launch(buffers, rows, slots, slot_stride, lag_stride, owner.stream().raw),",
            "None => projection.local(rows, input, w, scratch, output, stream.raw),",
            "None => self.projections.launch_checked(input.ptr, weight.ptr, output, rows, k, n, owner.stream().raw)?,",
            "None => self.narrow.launch(src.ptr, dst.ptr, rows*width, stream),",
            "None => self.add.launch(a, b, output, rows*width, stream),",
            "None => kernels.quant.launch(&pointers, &scalars, owner.stream().raw)?,",
            "None => projection.core_into(rows, b(\"gated\")?, w, scratch, b(\"branch\")?, owner.stream().raw),",
            "None => attention.local(batch, local, owner.stream().raw),",
            "None => attention.global(batch,global,owner.stream().raw),"] {
            assert!(layers.contains(exact), "exact arm missing: {exact}");
        }
        let body = |start: &str, end: &str| layers.split_once(start).unwrap().1.split_once(end).unwrap().0;
        for (start, end) in [("pub fn reduce_heads(", "\n    }\n"), ("pub(crate) fn mix_attention_input", "\n}\n")] {
            let text = body(start, end).replace(
                "ensure!(self.live.get().is_none(), \"Inkling head reduction runs outside bucketed sections at exact rows\");", "");
            for live in ["live_ptr", ".live.get()", "_live", "bucket"] {
                assert!(!text.contains(live), "{start} names {live}");
            }
        }
        let prefill = include_str!("prefill.rs");
        assert_eq!(guard_lines(prefill, &["bucket", "section("]), [
            "bucket: Option<usize>) -> Result<()> {",
            "let keyed = bucket.unwrap_or(rows);",
            "self.exchange.on(1, || peer.packed_metadata(layer, self.cache, members, bucket, &mut self.uploads[unit.slot]))?;",
            "let (peer_header, lead_header) = (step_header(peer, bucket)?, step_header(lead.unit, bucket)?);",
            "let input = if bucket.is_some() { cuteafd_ffi::CuteafdDeviceBuffer { bytes: keyed * cfg.hidden * 4, ..input } } else { input };",
            "self.exchange.on(1, || self.kernels.section(peer_header, || {",
            "kernels.section(lead_header, || graphs::local(lead_graphs.as_deref_mut(), lead.stream(), layer, keyed, Section::RankAttention, mode, || {",
            "kernels.section(lead_header, || graphs::local(lead_graphs, lead.stream(), layer, keyed, Section::AfterAttention, mode, || {",
            "fn step_header(owner: &super::owners::UnitOwner<'_>, bucket: Option<usize>)",
            "bucket.map(|_| owner.step_header()).transpose()",
            "fn bucket(&self, unit: &Unit) -> Option<usize> {",
            "self.graphs.as_deref().and_then(|graphs| graphs.bucket(unit.rows.len()))",
            "let bucket = self.bucket(unit);",
            "let rows = bucket.unwrap_or(unit.rows.len());",
            "kernels.section(step_header(owner, bucket)?, || graphs::local(self.graphs.as_deref_mut(), &owner.stream, layer, rows, Section::Routes, Mode::Decode, || {",
            "let bucket = self.bucket(unit);",
            "let rows = bucket.unwrap_or(unit.rows.len());",
            "kernels.section(step_header(owner, bucket)?, || graphs::local(self.graphs.as_deref_mut(), state.stream(), layer, rows, Section::ExpertFinish, mode, || {",
            "let bucket = self.bucket(unit);",
            "if let Some(bucket) = bucket {",
            "owner.stream.device.run(|| owner.upload_step_header(live, bucket, spec, &mut self.uploads[unit.slot]))?;",
            "peer.exchange.on(1, || owner.upload_step_header(live, bucket, spec, &mut peer.uploads[unit.slot]))?;",
            "let bucket = self.bucket(unit);",
            "owner.packed_metadata(layer, self.cache, &members, bucket, &mut self.uploads[unit.slot])?;",
            "peer.attention(self.kernels, self.graphs.as_deref_mut(), &state, self.target, self.cfg, layer, unit, &members, bucket)?;",
            "let rows = bucket.unwrap_or(unit.rows.len());",
            "kernels.section(step_header(owner, bucket)?, || graphs::local(self.graphs.as_deref_mut(), state.stream(), layer, rows, Section::WholeAttention, mode, || {",
        ], "a new bucketed deviation in prefill.rs must be guarded and listed here");
        // Pushes, waits and the head reduction keep exact rows; with no bucket `keyed == rows`.
        for exact in ["self.exchange.push_partial(1, 0, peer.buffer(\"branch\")?, peer.buffer(\"projection_input\")?, count)?;",
            "let reduced = kernels.reduce_heads(lead, layers::output_weight(target, layer)?, remote, rows, cfg.hidden)?;",
            "let input = layers::mix_attention_input(kernels, lead, target, cfg, layer, rows)?;"] {
            assert!(prefill.contains(exact), "exact-row call missing: {exact}");
        }
    }

    /// The relative-bias exception (#650): the pad copy and the 64->1024 BF16 projection
    /// keep their exact programs over `rows * heads` rows inside a bucketed section (the
    /// projection is not a required twin), and only the narrow into `relative` is the live
    /// twin over `rows` x `heads * 1024`.
    #[test]
    fn relative_bias_keeps_exact_pad_and_projection_and_narrows_live() -> Result<()> {
        let layers = include_str!("layers.rs");
        let attend = layers.split_once("fn attend_heads").unwrap().1.split_once("attention_cache(k, owner, cfg, layer, rows)?;").unwrap().0;
        assert!(attend.contains("Relative-bias exception (#650, not zero-waste)"));
        assert!(attend.contains("k.project_exact(owner, slice(b(\"relative_input\")?"));
        assert!(!attend.contains("k.project(owner, slice(b(\"relative_input\")"), "the relative projection must not take the live twin");
        assert!(attend.contains("k.narrow_rows(owner, b(\"relative_f32\")?, b(\"relative\")?, rows, heads*1024)?;"));
        let exact = layers.split_once("fn project_exact").unwrap().1.split_once("\n    }\n").unwrap().0;
        assert!(exact.contains("launch_checked") && !exact.contains("live"));
        for parts in [1, 2] {
            for rows in [64, 128] {
                let required = required_programs(Kv::Bf16, Kv::Bf16, parts, rows)?;
                assert!(!required.contains(&cuteafd_ffi::live_program_name(&ProjectionOutput::F32.program_name(64, 1024))));
            }
        }
        assert!(!section_projections(1).contains(&(64, 1024)) && !section_projections(2).contains(&(64, 1024)));
        Ok(())
    }

    /// The ladder is the shared one clamped to `DECODE_ROWS`; the FP8 decode edge is its top.
    #[test]
    fn ladder_is_shared_and_clamped_with_the_fp8_edge_on_top() {
        assert_eq!(effective_zero_waste_row_buckets(64), zero_waste_row_buckets(64));
        for rows in [1, 17, 40, 64] {
            let ladder = effective_zero_waste_row_buckets(rows);
            check_bucket_thresholds(&ladder, &static_edges()).unwrap();
            for live in 1..=rows {
                assert!(ladder.contains(&zero_waste_row_bucket(live, rows)));
            }
        }
        let spec = cuteafd_ffi::programs::ProgramSpec { name: "draft_bf16_k4608_n384_f32".into(), pointers: vec![],
            scalar_kinds: b"i".to_vec(), scratch: Default::default(), capacity_rows: 4096,
            geometry: serde_json::json!({"tiles_by_rows": [[8, 1, 4], [48, 1, 4], [64, 2, 4], [4096, 4, 4]]}) };
        assert_eq!(tile_edges(&spec, 64), [8, 48]);
    }
}
