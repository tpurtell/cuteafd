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
use crate::shared::decode_graph::{check_bucket_thresholds, effective_zero_waste_row_buckets, publish_bucket_resolution,
    resolve_bucket_resolution, BucketReason, BucketResolution, BucketedTailCapturePolicy, DecodeGraphBuckets,
    DecodeGraphState, LiveDecodeRequirements, ProjectionThreshold};
use anyhow::Result;
use cuteafd_core::GqaRowServingLayout as Kv;
use cuteafd_ffi::LiveDecodeAbiRequirements;
use cuteafd_loader::families::inkling2::{live_twins::{self, LIVE_DECODE_ROWS}, weight_layout::CoordinatorWeights};

/// Family name the shared resolver logs and errors with.
pub(crate) const FAMILY: &str = "inkling2";

/// Inkling 2 bucketed decode graphs cleared bitwise `spec == decode`, lossless, fidelity,
/// graph-memory and ABBA qualification on the inkling2-exl3-min card (#650), so the default
/// `auto` resolves like `on` and falls back to exact rows instead of failing.
pub(crate) const QUALIFIED: bool = cuteafd_loader::serving_capacity::inkling2_graphs::BUCKETS_QUALIFIED;

/// The head, greedy selection and drafter taps stay outside the graphs at exact rows.
pub(crate) const TAIL_CAPTURE_POLICY: BucketedTailCapturePolicy = BucketedTailCapturePolicy::ExactRowOutsideGraph;

/// The mode Inkling resolves: `auto` on an unqualified family stays exact-row and probes nothing.
pub(crate) fn effective_mode(requested: DecodeGraphBuckets) -> DecodeGraphBuckets {
    match requested {
        DecodeGraphBuckets::Auto if !QUALIFIED => DecodeGraphBuckets::Off,
        mode => mode,
    }
}

/// Everything the Inkling bucket decision reads. The package half (`missing`, `edges`) is the
/// planner's own proof ([`live_twins::proof`]); startup adds the native live ABI and, once it
/// bound the twins, any that did not load ([`super::startup`]), all before admission.
pub(crate) struct LiveFacts {
    pub graphs: DecodeGraphState,
    pub decode_rows: usize,
    pub ineligible: Vec<String>,
    /// `*_live` programs and native live ABI the sections need and this build lacks.
    pub missing: Vec<String>,
    /// Route edges of the sections' exact programs the bucket ladder may never straddle.
    pub edges: Vec<ProjectionThreshold>,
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

/// The native live ABI the sections call (narrow, BF16 + F32 widen, row copies and F32
/// residual adds) that `library` lacks.
pub(crate) fn missing_abi(library: &cuteafd_ffi::NativeLibrary) -> Vec<String> {
    let mut missing = library.missing_live_decode_abi(LiveDecodeAbiRequirements {
        load_narrow_f32_bf16: true, bf16_f32_add: true, copy_rows: true, ..Default::default() })
        .into_iter().map(str::to_owned).collect::<Vec<_>>();
    if !library.f32_add().is_ok_and(|add| add.has_live()) {
        missing.push("cuteafd_cuda_residual_add_f32_live_async".into());
    }
    missing
}

/// This launch's package [`LiveFacts`] over the ranks' `targets`.
pub(crate) fn facts(graphs: DecodeGraphState, manifest: &serde_json::Value, targets: &[CoordinatorWeights],
    kv_format: Kv, swa_format: Kv, decode_rows: usize) -> LiveFacts {
    let ineligible = ineligible(kv_format, swa_format, decode_rows);
    let proof = if ineligible.is_empty() {
        live_twins::proof(Some(manifest), kv_format, swa_format, decode_rows, targets)
    } else {
        Default::default()
    };
    LiveFacts { graphs, decode_rows, ineligible, missing: proof.missing,
        edges: proof.edges.into_iter().map(|(name, skinny_rows)| ProjectionThreshold { name, skinny_rows }).collect() }
}

/// The one Inkling bucket rule: `off` stays exact-row; `on` fails closed unless graphs
/// capture, the launch is eligible, nothing is `missing` and the route `edges` sit on the
/// ladder; `auto` ([`QUALIFIED`]) checks the same and falls back to exact rows instead of
/// failing. Publishes nothing: startup reads it to pick the twins to bind.
pub(crate) fn resolve(requested: DecodeGraphBuckets, facts: &LiveFacts) -> Result<BucketResolution> {
    resolve_bucket_resolution(FAMILY, requested, facts.graphs, &effective_zero_waste_row_buckets(facts.decode_rows),
        (effective_mode(requested) != requested).then_some(BucketReason::FamilyUnqualified),
        || if facts.ineligible.is_empty() {
            LiveDecodeRequirements::checked(Vec::new(), facts.missing.clone())
        } else {
            LiveDecodeRequirements::checked(facts.ineligible.clone(), Vec::new())
        },
        |buckets| check_bucket_thresholds(buckets, &facts.edges))
}

/// Publish the launch's one authoritative decision, [`resolve`]d after startup bound the
/// twins (so `facts.missing` holds any that failed) and before admission fixes the graph
/// reserve: an `auto` launch that could not bind is admitted, and charged, at exact rows.
pub(crate) fn decide(requested: DecodeGraphBuckets, facts: &LiveFacts) -> Result<bool> {
    let decision = resolve(requested, facts)?;
    let active = decision.active();
    if active { TAIL_CAPTURE_POLICY.validate("inkling2 head/greedy/drafter taps", None)?; }
    publish_bucket_resolution(decision);
    Ok(active)
}

/// After admission the bucketed graph reserve is fixed, too small for exact rows: a placed
/// execution that lacks a section twin refuses instead of falling back.
pub(crate) fn require_charged_twins(missing: &[String]) -> Result<()> {
    anyhow::ensure!(missing.is_empty(), "{FAMILY}: admission charged the bucketed decode-graph census but the placed \
        sections lack zero-waste programs: {}; restart with DECODE_GRAPH_BUCKETS=off to admit exact rows", missing.join(", "));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::decode_graph::{zero_waste_row_bucket, zero_waste_row_buckets};
    use cuteafd_ffi::draft_projection::ProjectionOutput;
    use cuteafd_loader::placement::graph_reserve::disabled;
    use cuteafd_loader::serving_capacity::{decode_graph_buckets::{twinned_manifest, without_program}, WeightArenaLayout};

    /// One rank whose core keeps BF16 projections.
    fn targets() -> [CoordinatorWeights; 1] {
        [CoordinatorWeights { rank: 0, layers: vec![], core: Default::default(), fp8: Default::default(),
            arena: WeightArenaLayout::new("live", [("fixture".to_string(), 256)]).unwrap() }]
    }
    /// A package carrying every section program and its twin.
    fn package() -> serde_json::Value {
        twinned_manifest(live_twins::section_programs(Kv::I8, Kv::I8, 1, 64).unwrap())
    }
    fn ready(graphs: DecodeGraphState) -> LiveFacts {
        facts(graphs, &package(), &targets(), Kv::I8, Kv::I8, 64)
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
            assert!(!decide(DecodeGraphBuckets::Off, &ready(graphs))?);
        }
        for mode in [DecodeGraphBuckets::Auto, DecodeGraphBuckets::On] {
            assert!(decide(mode, &ready(DecodeGraphState::Captured))?);
        }
        let mut missing = ready(DecodeGraphState::Captured);
        missing.missing.push("inkling2_router_e384_k8_live (load failed)".into());
        let mut straddled = ready(DecodeGraphState::Captured);
        straddled.edges.push(ProjectionThreshold { name: "Inkling test tile", skinny_rows: 20 });
        for (facts, reason) in [(ready(zero), "GPU_GRAPH_RESERVE"), (ready(DecodeGraphState::Off), "--decode-graphs true"),
            (missing, "inkling2_router_e384_k8_live (load failed)"), (straddled, "Inkling test tile")] {
            let error = decide(DecodeGraphBuckets::On, &facts).unwrap_err().to_string();
            assert!(error.contains(reason) && error.contains(FAMILY), "{error}");
            assert!(!decide(DecodeGraphBuckets::Auto, &facts)?);
        }
        Ok(())
    }

    /// The planner and startup read one proof, so they charge the bucketed graph census for
    /// the same packages: every twin installed, and not with any one of them absent.
    #[test]
    fn planner_and_startup_agree_on_every_partial_package() -> Result<()> {
        use cuteafd_loader::serving_capacity::decode_graph_buckets::BucketsMode;
        let planned = |manifest: &serde_json::Value| cuteafd_loader::families::inkling2::buckets_resolved(
            false, BucketsMode::Auto, true, 64, Kv::I8, Kv::I8,
            || live_twins::proof(Some(manifest), Kv::I8, Kv::I8, 64, &targets()));
        let full = package();
        let programs = live_twins::section_programs(Kv::I8, Kv::I8, 1, 64)?;
        let complete = facts(DecodeGraphState::Captured, &full, &targets(), Kv::I8, Kv::I8, 64);
        assert!(planned(&full) && decide(DecodeGraphBuckets::Auto, &complete)?);
        for name in &programs {
            let twin = cuteafd_ffi::live_program_name(name);
            let partial = without_program(&full, &twin);
            let facts = facts(DecodeGraphState::Captured, &partial, &targets(), Kv::I8, Kv::I8, 64);
            assert!(!planned(&partial) && !decide(DecodeGraphBuckets::Auto, &facts)?, "{twin}");
            let error = decide(DecodeGraphBuckets::On, &facts).unwrap_err().to_string();
            assert!(error.contains(&twin), "{error}");
        }
        Ok(())
    }

    /// A twin that resolves but does not bind (its module fails to load) settles before
    /// admission: `auto` is admitted and charged at exact rows, `on` refuses to start. Once
    /// the bucketed reserve is charged a gap can only refuse, and names the way out.
    #[test]
    fn bind_failures_fall_back_before_admission_and_refuse_after() -> Result<()> {
        let mut facts = ready(DecodeGraphState::Captured);
        for mode in [DecodeGraphBuckets::Auto, DecodeGraphBuckets::On] { assert!(resolve(mode, &facts)?.active()); }
        facts.missing.push("inkling2_gate_h6144_f32_live (load failed)".into());
        assert!(!decide(DecodeGraphBuckets::Auto, &facts)?);
        assert!(decide(DecodeGraphBuckets::On, &facts).unwrap_err().to_string().contains("inkling2_gate_h6144_f32_live"));
        use cuteafd_loader::serving_capacity::inkling2_graphs::policy;
        let reserve = |buckets| policy(0, 1, true, buckets).unwrap().bytes;
        assert!(reserve(true) < reserve(false), "exact rows never run in the bucketed reserve");

        require_charged_twins(&[])?;
        let error = require_charged_twins(&["native_attention_n6144_k4608_m64_f32_live".into()]).unwrap_err().to_string();
        assert!(error.contains("native_attention_n6144_k4608_m64_f32_live") && error.contains("DECODE_GRAPH_BUCKETS=off"), "{error}");

        // Binding reports gaps instead of aborting, and the decision lands between it and admission.
        let startup = include_str!("startup.rs").split("#[cfg(test)]").next().unwrap();
        let at = |text: &str| { assert_eq!(startup.matches(text).count(), 1, "{text}"); startup.find(text).unwrap() };
        assert!(at("live::resolve(options.decode_graph_buckets") < at("live_facts.missing.extend(kernels.last_mut()"));
        assert!(at("live_facts.missing.push(format!(\"compact projection twins") < at("live::decide(options.decode_graph_buckets"));
        assert!(at("live::decide(options.decode_graph_buckets") < at("let request = FactsRequest {"));
        assert!(include_str!("engine.rs").contains("super::live::require_charged_twins(&missing)?;"));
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
        for (kv, swa, rows, reason) in [(Kv::I4m, Kv::I8, 64, "BMS"), (Kv::I8I4m, Kv::Bf16, 64, "BMS"),
            (Kv::I8, Kv::I8, 128, "DECODE_ROWS=128")] {
            let facts = facts(DecodeGraphState::Captured, &package(), &targets(), kv, swa, rows);
            assert!(facts.ineligible.iter().any(|r| r.contains(reason)) && facts.missing.is_empty(), "{:?}", facts.ineligible);
            let error = decide(DecodeGraphBuckets::On, &facts).unwrap_err().to_string();
            assert!(error.contains(reason), "{error}");
            assert!(!decide(DecodeGraphBuckets::Auto, &facts)?);
        }
        for kv in [Kv::Bf16, Kv::Fp8, Kv::I8, Kv::I8I4, Kv::I4] {
            for swa in [Kv::Bf16, Kv::I8] {
                assert!(ineligible(kv, swa, 64).is_empty() && ineligible(kv, swa, 17).is_empty(), "{kv:?}/{swa:?}");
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
                let required = live_twins::section_programs(Kv::Bf16, Kv::Bf16, parts, rows)?;
                assert!(!required.contains(&ProjectionOutput::F32.program_name(64, 1024)));
            }
        }
        assert!([1, 2].iter().all(|&parts| !live_twins::section_projections(parts).contains(&(64, 1024))));
        Ok(())
    }

    /// The ladder is the shared one clamped to `DECODE_ROWS`; the FP8 decode edge is its top.
    #[test]
    fn ladder_is_shared_and_clamped_with_the_fp8_edge_on_top() {
        assert_eq!(effective_zero_waste_row_buckets(64), zero_waste_row_buckets(64));
        for rows in [1, 17, 40, 64] {
            let ladder = effective_zero_waste_row_buckets(rows);
            check_bucket_thresholds(&ladder, &ready(DecodeGraphState::Captured).edges).unwrap();
            for live in 1..=rows {
                assert!(ladder.contains(&zero_waste_row_bucket(live, rows)));
            }
        }
        let spec = cuteafd_ffi::programs::ProgramSpec { name: "draft_bf16_k4608_n384_f32".into(), pointers: vec![],
            scalar_kinds: b"i".to_vec(), scratch: Default::default(), capacity_rows: 4096,
            geometry: serde_json::json!({"tiles_by_rows": [[8, 1, 4], [48, 1, 4], [64, 2, 4], [4096, 4, 4]]}) };
        assert_eq!(live_twins::tile_edges(&spec, 64), [8, 48]);
    }
}
