//! Shared golden scoring and binary-reading helpers for `hy4-golden` and `hy4f-golden`.
use anyhow::{ensure, Context, Result};
use super::spark_census;
use cuteafd_bench::{fidelity, fidelity_dataset, fidelity_precision, reference::{Fidelity, Reference}};
use cuteafd_loader_placement::plan::checkpoint::CoreView;

use crate::shared::{
    dense_trellis::mul1_prefill::PREFIX,
    inventory::{InventoryPhase, RuntimeInventory},
    memory::device::Device,
};
use cuteafd_ffi::{programs::Programs, NativeLibrary};
use cuteafd_loader_hy4::families::hy4_common::prefill::TargetPrefill;
use cuteafd_loader_placement::formats::{mul1_prefill::Precision, trellis_core::CoreWeightLayout};
use std::{collections::BTreeMap, path::Path};

pub(crate) fn check_mul1_prompt(precision: Precision, longest: usize, unit: usize) -> Result<()> {
    let minimum = match precision {
        Precision::A8 => 1,
        Precision::A16 => cuteafd_loader_placement::formats::mul1_prefill::ROUTE_MIN_ROWS,
    };
    ensure!(longest.min(unit) >= minimum,
        "Hy4 qualification prompts are too short to run {precision:?} MUL1 prefill");
    Ok(())
}

pub(crate) enum Panel { Hy4, Flash }

pub(crate) struct PublishedRun<'a> {
    pub panel: Panel,
    pub snapshot: &'a Path,
    pub view: CoreView,
    pub settings: serde_json::Value,
    pub verify_rows: Option<usize>,
}

impl PublishedRun<'_> {
    pub(crate) fn score(self, reference: &Reference, score: Fidelity, seconds: f64) -> Result<fidelity::Run> {
        use fidelity_dataset::{HY4_REVISION, HY4_CONFIG, HY4_MANIFEST_SHA256,
            HY4_FULL_REVISION, HY4_FULL_CONFIG, HY4_FULL_MANIFEST_SHA256};
        let (family, revision, config, manifest) = match self.panel {
            Panel::Hy4 => ("hy4", HY4_FULL_REVISION, HY4_FULL_CONFIG, HY4_FULL_MANIFEST_SHA256),
            Panel::Flash => ("hy4_flash", HY4_REVISION, HY4_CONFIG, HY4_MANIFEST_SHA256),
        };
        let model = cuteafd_api::openai::snapshot_model_id(self.snapshot)
            .unwrap_or_else(|| self.snapshot.display().to_string());
        let view = self.view.name();
        let precision = fidelity_precision::resolve(&model, Some(self.snapshot),
            &serde_json::json!([{"name": "core-view", "value": view}]), &reference.checkpoint, None)?;
        // Only the complete panel is eligible for paired full-tier prefill comparisons.
        let scored: std::collections::HashSet<_> = score.records.iter()
            .map(|row| (row.window.as_str(), row.position)).collect();
        ensure!(scored.len() == score.records.len(), "duplicate Hy4 fidelity rows");
        let full = reference.windows.iter().all(|w|
            w.positions.iter().all(|p| scored.contains(&(w.id.as_str(), p.pos))));
        Ok(fidelity::Run {
            schema: "cuteafd.fidelity.run/2".into(), arm: view.into(), checkpoint: model,
            family: Some(family.into()), set_sha256: reference.set_sha256.clone(),
            reference_sha256: manifest.into(), tier: if full { "full" } else { "quick" }.into(),
            path_shape: if self.verify_rows.is_some() { "decode-shaped" } else { "prefill-shaped" }.into(),
            kl_kind: "reference-top1024-plus-tail".into(), verify_rows: self.verify_rows,
            dataset: Some(serde_json::json!({"repository": fidelity_dataset::REPOSITORY,
                "revision": revision, "config": config,
                "qualification": "reference"})),
            reference_selection: None, standard_balance: None, engine: format!("{family}-native"),
            settings: self.settings,
            seconds, score, floor_top1: reference.expect.top1_min, floor_kl: reference.expect.kl_max,
            precision: Some(precision), tripwire_expect: reference.expect.tripwires.clone(),
        })
    }
}

pub(crate) fn report_verdict(command: &str, save: Option<&Path>, enforce: bool, run: fidelity::Run) -> Result<()> {
    let decision = fidelity::verdict(&run);
    println!("{command} generated-row verdict positions={} pass={} reasons={:?}",
        decision.generated.positions, decision.pass, decision.reasons);
    if let Some(dir) = save {
        std::fs::create_dir_all(dir)?;
        std::fs::write(dir.join("fidelity.json"),
            serde_json::to_vec(&serde_json::json!({"run": run, "verdict": decision}))?)?;
    }
    if enforce {
        ensure!(decision.pass, "{command} generated-row fidelity verdict failed: {:?}", decision.reasons);
    }
    Ok(())
}

/// Golden runners have no serving pool solver. Use placement's exact per-rank
/// admission and measure the route modules before any expert or target weights.
#[allow(clippy::too_many_arguments)]
pub(crate) fn qualify_prefill<'a>(
    library: &NativeLibrary,
    devices: &[i32],
    programs: &Programs<'_>,
    manifest: &Path,
    precision: Precision,
    unit: usize,
    decode: usize,
    longest_prompt: usize,
    ranks: impl ExactSizeIterator<Item = (&'a BTreeMap<String, CoreWeightLayout>, bool)>,
) -> Result<TargetPrefill> {
    ensure!(matches!(devices.len(), 1 | 2) && ranks.len() == devices.len(),
        "Hy4 MUL1 qualification needs one target arena per GPU");
    let manifest = serde_json::from_slice(&std::fs::read(manifest)?)?;
    let sms = Device { library, id: devices[0] }.run(|| library.sm_count())?;
    let mut ranks = ranks.peekable();
    let first = ranks.peek().context("Hy4 MUL1 qualification missing target")?.0;
    let plan = TargetPrefill::qualify(first, unit, sms, precision, &manifest)?;
    for (rank, (core, has_fp8)) in ranks.enumerate() {
        let (chain_rows, slot) = plan.admit_rank(
            core, has_fp8, devices.len(), unit, decode,
        )?;
        tracing::info!(rank, ?precision, sms, unit, chain_rows, owners = ?slot.owners,
            "Hy4 golden MUL1 prefill qualification");
    }
    let owner = plan.owner();
    ensure!(longest_prompt > 0 && owner.matrices.iter().any(|&m| owner.runs(m, longest_prompt.min(unit))),
        "Hy4 qualification prompts are too short to run {precision:?} MUL1 prefill");
    let names = owner.programs();
    RuntimeInventory::measure(library, devices, InventoryPhase::PreWeight, |id| {
        let info = library.cuda_device_info(id)?;
        ensure!((info.compute_capability_major, info.compute_capability_minor) == (12, 0)
            && library.sm_count()? == sms,
            "Hy4 MUL1 qualification needs SM120 GPUs with the same SM count");
        let (loaded, _) = programs.load_matching(|name| {
            name.strip_prefix(PREFIX).is_some_and(|stem| names.contains(stem))
        })?;
        ensure!(loaded == names.len(), "Hy4 target MUL1 prefill package incomplete");
        Ok(())
    })?;
    Ok(plan)
}

pub use crate::shared::golden_scores::{
    build_probe_row, digest_f32, load_published_reference, read_u32_bin, score_window_direct_tail,
};

/// Check the full target output before discarding rejected speculative rows.
/// Otherwise truncation and a later zip can hide missing or extra logits.
pub(crate) fn check_target_logits(logits: &[f32], rows: usize, vocab: usize) -> Result<()> {
    ensure!(rows > 0 && vocab > 0 && rows.checked_mul(vocab) == Some(logits.len()),
        "Hy4 golden expected {rows} x {vocab} target logits, got {}", logits.len());
    ensure!(logits.iter().all(|x| x.is_finite()), "nonfinite Hy4 golden target logits");
    Ok(())
}

/// Count FP32 bit differences independently of the numerical diagnostic.
/// In particular +0 and -0 have zero absolute error but different bits.
pub(crate) fn target_diff(a: &[f32], b: &[f32]) -> Result<(usize, f64)> {
    ensure!(!a.is_empty() && a.len() == b.len(), "Hy4 target lengths {} vs {}", a.len(), b.len());
    let mut mismatches = 0;
    let mut max_abs = 0.0f64;
    for (&x, &y) in a.iter().zip(b) {
        mismatches += usize::from(x.to_bits() != y.to_bits());
        max_abs = max_abs.max((f64::from(x) - f64::from(y)).abs());
    }
    Ok((mismatches, max_abs))
}

/// Dense and indexed DSA both require the same FP32 bits, including signed zero.
pub(crate) fn exact_rows(prefix: usize, matching: usize, expected: usize) -> Result<()> {
    ensure!(expected > 0 && matching == expected,
        "Hy4 golden prefix={prefix}: bit-exact target rows {matching}/{expected}");
    Ok(())
}

/// Admit and bootstrap real Spark workers for a Hy4-family golden. The
/// caller owns the link and drains it as part of engine termination.
pub fn spark_link<'a>(
    library: &'a std::sync::Arc<cuteafd_ffi::NativeLibrary>,
    device: crate::shared::memory::device::Device<'a>,
    view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView,
    geometry: cuteafd_core::ExpertGeometry,
    rtx_layers: Vec<usize>,
    spark_layers: Vec<usize>,
    peers: &[std::net::SocketAddr],
    unit: usize,
    decode_rows: usize,
    prefill_waves: usize,
) -> Result<crate::shared::spark_intake::SparkLink<'a>> {
    use crate::shared::{placement::{spark_rings, SparkAdmission}, spark_intake::SparkLink};
    use cuteafd_core::{ExpertGeometry, SparkEndpoint, SparkIngress};
    use cuteafd_loader_hy4::{placement::families::hy4, placement::families::hy4_flash};
    use cuteafd_loader_placement::{placement::planner::PrefillShape, placement::SparkWorkingSet};
    use cuteafd_transport::{
        expert::{SparkWorld, EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16},
        worker_selection::ModelAdmission,
        ExpertV2Dtype, SparkSessionShape, TcpTransportConfig,
    };
    let (family, lanes) = match geometry {
        ExpertGeometry::HY4 => ("hy4", hy4::LANES),
        ExpertGeometry::HY4_FLASH => ("hy4_flash", hy4_flash::LANES),
        _ => anyhow::bail!("unsupported Hy4 golden Spark geometry {geometry:?}"),
    };
    let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_view_with_families(view, cuteafd_loader_hy4::FAMILIES)?;
    let capacity_rows = unit.max(decode_rows);
    let working = SparkWorkingSet {
        rtx_layers,
        spark_layers,
        spark_ranks: peers.len(),
        prefill_lanes: lanes,
    };
    let endpoint = SparkEndpoint {
        ring_depth: None,
        capacity: u32::try_from(capacity_rows)?,
        ingress: SparkIngress::Fp8K32,
        partial_reply_bytes: None,
    };
    let tcp = TcpTransportConfig::default();
    let backend = cuteafd_loader_plan::plan::spark_executions::SparkBackend::for_catalog(&catalog)?;
    let executions = cuteafd_loader_plan::plan::spark_executions::admit_family(
        family, &backend.exports(), Some(decode_rows as u32), unit as u64, prefill_waves as u64,
    )?;
    let model = ModelAdmission::for_clients(geometry, endpoint, spark_rings(tcp.max_frame_bytes)?, 1, executions)?;
    let census = (tracing::enabled!(target: "cuteafd::spark_memory", tracing::Level::INFO)
        && std::env::var("CUTEAFD_GRAPH_CENSUS").is_ok_and(|v| v == "1"))
        .then(|| model.clone());
    SparkAdmission::plan_view(view, geometry, Some(&catalog), &working, peers.len(), model, None)?
        .select(peers)?;
    if let Some(model) = census {
        let plan = spark_census::plan(family, geometry, &catalog, &working, &model, decode_rows as u32);
        if let Err(error) = &plan {
            tracing::warn!(target: "cuteafd::spark_memory", family, %error, "golden Spark planner census unavailable");
        }
        for &peer in peers {
            let Some((session, ready)) = cuteafd_transport::worker_selection::peer_ready_snapshot(peer) else {
                tracing::warn!(target: "cuteafd::spark_memory", family, "missing golden Spark Ready seal");
                continue;
            };
            let rank = ready.rank as usize;
            let record = serde_json::json!({
                "family": family, "rank": rank, "world": peers.len(), "worker_session_id": session,
                "hidden": geometry.hidden, "topk": geometry.topk, "model_admission": model,
                "rtx_layers": working.rtx_layers, "spark_layers": working.spark_layers,
                "serving_plan": plan.as_ref().ok().and_then(|rows| rows.get(rank)),
                "ready": {
                    "resident_bytes": ready.resident_bytes, "workspace_bytes": ready.runtime.workspace_bytes,
                    "pinned_workspace_bytes": ready.runtime.pinned_workspace_bytes,
                    "mapped_ring_bytes": ready.mapped_ring_bytes, "host_exchange_bytes": ready.host_exchange_bytes,
                    "row_indices_bytes": ready.row_indices_bytes, "allocations": ready.runtime.detail.allocations,
                },
            });
            tracing::info!(target: "cuteafd::spark_memory", %record, "Hy4 golden Spark admission census");
        }
    }
    let prefill = PrefillShape { rows: capacity_rows as u64, waves: prefill_waves as u64 };
    let replies = cuteafd_core::spark_reply::requested();
    let links = match geometry {
        ExpertGeometry::HY4 => hy4::spark_link(0, peers.len(), prefill, replies),
        ExpertGeometry::HY4_FLASH => hy4_flash::spark_link(0, peers.len(), prefill, replies),
        _ => unreachable!("geometry checked above"),
    }.map_err(|e| anyhow::anyhow!("{family} golden Spark link refused: {e}"))?;
    let mut link = device.run(|| SparkLink::prepared(
        library, SparkWorld::canonical(peers.len())?, peers, tcp,
        links.first().context("golden Spark geometry absent")?.clone(),
    ))?;
    link.enable_terminal_ownership(std::sync::Arc::clone(library))?;
    let mut session = SparkSessionShape::new(
        u32::try_from(capacity_rows)?, geometry.hidden, geometry.topk, ExpertV2Dtype::Fp8E4m3Ue8m0K32,
    )?;
    session.flags |= EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
    device.run(|| link.bootstrap(&session))?;
    Ok(link)
}

/// Shared multi-wave and concurrent two-sequence byte-identity proof returned by
/// `hy4-golden --verify-waves` and `hy4f-golden --verify-waves`.
pub struct TwoSeqWaveProof {
    pub gpus: usize,
    pub waves: usize,
    pub unit_rows: usize,
    pub prompt_a_len: usize,
    pub prompt_b_len: usize,
    pub units_a: usize,
    pub units_b: usize,
    pub logits_a_solo: Vec<f32>,
    pub logits_b_solo: Vec<f32>,
    pub tail_a: [u32; 2],
    pub tail_b: [u32; 2],
    pub buffer_summary: Vec<String>,
}

/// Family adapter for the shared two-sequence multi-wave byte-identity proof.
pub trait TwoSeqWaveEngine {
    type Placement;

    fn gpus(&self) -> usize;
    fn prefill_waves(&self) -> usize;
    fn max_sequences(&self) -> usize;
    fn max_rows(&self) -> usize;
    fn max_pages(&self) -> usize;
    fn context_split(&self) -> bool;
    fn layers(&self) -> usize;
    fn vocab_size(&self) -> usize;
    fn page_rows(&self) -> usize {
        64
    }
    fn check_wave_buffers(&self) -> Result<Vec<String>> {
        Ok(Vec::new())
    }
    fn reset_for_wave_proof(&mut self) -> Result<()>;
    fn make_wave_placement(&self, pages: Vec<u32>, slot: usize) -> Self::Placement;
    fn placement_tail(&self, _placement: &Self::Placement) -> [u32; 2] {
        [0, 0]
    }
    fn run_wave_units(
        &mut self,
        placements: &mut [Self::Placement],
        sources: &[&[u32]],
        units: &[crate::shared::prefill_pipeline::Unit],
        on_tile: &mut dyn FnMut(&crate::shared::prefill_pipeline::Unit, usize, &[f32]) -> Result<()>,
    ) -> Result<()>;
}

pub fn count_f32_bit_diffs(a: &[f32], b: &[f32]) -> usize {
    a.iter().zip(b.iter()).filter(|(x, y)| x.to_bits() != y.to_bits()).count() + a.len().abs_diff(b.len())
}

/// Shared 4-phase proof of single-sequence multi-wave and concurrent two-sequence
/// multi-wave byte-identity (`single_mw_diffs=0`, `conc_a_diffs=0`, `conc_b_diffs=0`).
pub fn verify_concurrent_two_seq_waves<E: TwoSeqWaveEngine>(
    engine: &mut E,
    prompt_a: &[u32],
    prompt_b: &[u32],
    unit_rows: usize,
    last_layer: usize,
) -> Result<TwoSeqWaveProof> {
    use crate::shared::prefill_pipeline::{prefill_units, sequence_units, Unit, UnitSegment};

    let page_rows = engine.page_rows();
    let layers = engine.layers();
    let vocab = engine.vocab_size();
    let waves = engine.prefill_waves();
    let gpus = engine.gpus();
    let context_split = engine.context_split();

    ensure!(
        waves >= 2 && engine.max_sequences() >= 2,
        "verify_concurrent_two_seq_waves requires prefill_waves >= 2 and max_sequences >= 2"
    );
    ensure!(
        !prompt_a.is_empty() && !prompt_b.is_empty() && unit_rows > 0 && unit_rows <= engine.max_rows(),
        "invalid prompt or unit_rows for wave verification"
    );
    ensure!(
        last_layer + 1 == layers,
        "verify_concurrent_two_seq_waves requires full {layers} layers"
    );
    let buffer_summary = engine.check_wave_buffers()?;

    let pages_a = prompt_a.len().div_ceil(page_rows);
    let pages_b = prompt_b.len().div_ceil(page_rows);
    let base_b = if context_split { (pages_a + 1) & !1 } else { pages_a };
    let pool_pages = if context_split { engine.max_pages() * 2 } else { engine.max_pages() };
    ensure!(
        base_b + pages_b <= pool_pages,
        "two-sequence wave proof needs {} pages, engine has {}",
        base_b + pages_b,
        pool_pages
    );

    let make_solo_units = |len: usize, w: usize| -> Result<Vec<Unit>> {
        let mut units = sequence_units(len, unit_rows, w, layers)?;
        let last_idx = units.len() - 1;
        for (i, u) in units.iter_mut().enumerate() {
            let span = u.rows.clone();
            u.segments = vec![UnitSegment {
                sequence: 0,
                rows: 0..span.len(),
                tokens: span,
                prompt_end: i == last_idx,
                snapshot: false,
                head: true,
            }];
        }
        Ok(units)
    };

    // 1. Prompt A solo at waves=1.
    engine.reset_for_wave_proof()?;
    let units_a1 = make_solo_units(prompt_a.len(), 1)?;
    let mut p_a1 = [engine.make_wave_placement((0..pages_a as u32).collect(), 0)];
    let mut logits_a_solo = vec![0f32; prompt_a.len() * vocab];
    for mut unit in units_a1 {
        unit.index = 0;
        unit.slot = 0;
        let src = &prompt_a[unit.rows.clone()];
        engine.run_wave_units(&mut p_a1, &[src], &[unit], &mut |u, row_off, tile| {
            let dst = (u.rows.start + row_off) * vocab;
            logits_a_solo[dst..dst + tile.len()].copy_from_slice(tile);
            Ok(())
        })?;
    }
    let tail_a_solo = engine.placement_tail(&p_a1[0]);

    // 2. Prompt B solo at waves=1.
    engine.reset_for_wave_proof()?;
    let units_b1 = make_solo_units(prompt_b.len(), 1)?;
    let mut p_b1 = [engine.make_wave_placement((base_b as u32..(base_b + pages_b) as u32).collect(), 1)];
    let mut logits_b_solo = vec![0f32; prompt_b.len() * vocab];
    for mut unit in units_b1 {
        unit.index = 0;
        unit.slot = 0;
        let src = &prompt_b[unit.rows.clone()];
        engine.run_wave_units(&mut p_b1, &[src], &[unit], &mut |u, row_off, tile| {
            let dst = (u.rows.start + row_off) * vocab;
            logits_b_solo[dst..dst + tile.len()].copy_from_slice(tile);
            Ok(())
        })?;
    }
    let tail_b_solo = engine.placement_tail(&p_b1[0]);

    // 3. Prompt A solo at waves=W (cross-wave boundary check).
    engine.reset_for_wave_proof()?;
    let units_aw = make_solo_units(prompt_a.len(), waves)?;
    ensure!(
        units_aw.len() >= 2,
        "prompt A must span >= 2 units at unit_rows={unit_rows} to cross wave boundary"
    );
    let mut p_aw = [engine.make_wave_placement((0..pages_a as u32).collect(), 0)];
    let mut logits_a_mw = vec![0f32; prompt_a.len() * vocab];
    engine.run_wave_units(&mut p_aw, &[prompt_a], &units_aw, &mut |u, row_off, tile| {
        let dst = (u.rows.start + row_off) * vocab;
        logits_a_mw[dst..dst + tile.len()].copy_from_slice(tile);
        Ok(())
    })?;
    let tail_a_mw = engine.placement_tail(&p_aw[0]);
    let diff_a_mw = count_f32_bit_diffs(&logits_a_solo, &logits_a_mw);
    ensure!(
        diff_a_mw == 0 && tail_a_mw == tail_a_solo,
        "single-sequence multi-wave (waves={waves}) diverged from waves=1: diff_elems={diff_a_mw} tail={tail_a_mw:?} != {tail_a_solo:?}"
    );

    // 4. Prompt A and Prompt B concurrently in interleaved waves.
    engine.reset_for_wave_proof()?;
    let a_ranges = prefill_units(prompt_a.len(), unit_rows, waves, 256)?;
    let b_ranges = prefill_units(prompt_b.len(), unit_rows, waves, 256)?;
    let mut interleaved = Vec::with_capacity(a_ranges.len() + b_ranges.len());
    let max_len = a_ranges.len().max(b_ranges.len());
    let mut idx = 0usize;
    for step in 0..max_len {
        if let Some(span) = a_ranges.get(step).cloned() {
            interleaved.push(Unit {
                index: idx,
                sequence: 0,
                segments: vec![UnitSegment {
                    sequence: 0,
                    rows: 0..span.len(),
                    tokens: span.clone(),
                    prompt_end: step + 1 == a_ranges.len(),
                    snapshot: false,
                    head: true,
                }],
                rows: span,
                layers: 0..layers,
                slot: idx % waves,
                barrier: false,
            });
            idx += 1;
        }
        if let Some(span) = b_ranges.get(step).cloned() {
            interleaved.push(Unit {
                index: idx,
                sequence: 1,
                segments: vec![UnitSegment {
                    sequence: 1,
                    rows: 0..span.len(),
                    tokens: span.clone(),
                    prompt_end: step + 1 == b_ranges.len(),
                    snapshot: false,
                    head: true,
                }],
                rows: span,
                layers: 0..layers,
                slot: idx % waves,
                barrier: false,
            });
            idx += 1;
        }
    }
    let mut placements = [
        engine.make_wave_placement((0..pages_a as u32).collect(), 0),
        engine.make_wave_placement((base_b as u32..(base_b + pages_b) as u32).collect(), 1),
    ];
    let mut logits_a_conc = vec![0f32; prompt_a.len() * vocab];
    let mut logits_b_conc = vec![0f32; prompt_b.len() * vocab];
    engine.run_wave_units(&mut placements, &[prompt_a, prompt_b], &interleaved, &mut |u, row_off, tile| {
        let dst = (u.rows.start + row_off) * vocab;
        if u.sequence == 0 {
            logits_a_conc[dst..dst + tile.len()].copy_from_slice(tile);
        } else {
            logits_b_conc[dst..dst + tile.len()].copy_from_slice(tile);
        }
        Ok(())
    })?;
    let tail_a_conc = engine.placement_tail(&placements[0]);
    let tail_b_conc = engine.placement_tail(&placements[1]);
    let diff_a_conc = count_f32_bit_diffs(&logits_a_solo, &logits_a_conc);
    let diff_b_conc = count_f32_bit_diffs(&logits_b_solo, &logits_b_conc);
    ensure!(
        diff_a_conc == 0 && tail_a_conc == tail_a_solo,
        "concurrent 2-seq multi-wave prompt A diverged: diff_elems={diff_a_conc} tail={tail_a_conc:?} != {tail_a_solo:?}"
    );
    ensure!(
        diff_b_conc == 0 && tail_b_conc == tail_b_solo,
        "concurrent 2-seq multi-wave prompt B diverged: diff_elems={diff_b_conc} tail={tail_b_conc:?} != {tail_b_solo:?}"
    );

    Ok(TwoSeqWaveProof {
        gpus,
        waves,
        unit_rows,
        prompt_a_len: prompt_a.len(),
        prompt_b_len: prompt_b.len(),
        units_a: a_ranges.len(),
        units_b: b_ranges.len(),
        logits_a_solo,
        logits_b_solo,
        tail_a: tail_a_solo,
        tail_b: tail_b_solo,
        buffer_summary,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn target_rows_must_be_complete_and_finite_before_tail_rejection() {
        let row = [1.0, -0.0];
        check_target_logits(&row, 1, 2).unwrap();
        assert!(check_target_logits(&row, 2, 2).is_err());
        assert!(check_target_logits(&row, 1, 1).is_err());
        assert!(check_target_logits(&[1.0, f32::NAN], 1, 2).is_err());
    }

    #[test]
    fn indexed_dsa_has_the_same_exactness_gate_as_dense() {
        let row = [1.0, 0.0];
        let (mismatches, error) = target_diff(&row, &[1.0, -0.0]).unwrap();
        assert_eq!((mismatches, error), (1, 0.0));
        assert!(target_diff(&row, &row[..1]).is_err());
        assert_eq!(target_diff(&[f32::MAX], &[f32::MIN]).unwrap(), (1, 2.0 * f64::from(f32::MAX)));
        for prefix in [2047, 2048, 2049] {
            assert!(exact_rows(prefix, usize::from(mismatches == 0), 1).is_err());
            assert!(exact_rows(prefix, 0, 0).is_err());
            exact_rows(prefix, 2, 2).unwrap();
        }
    }
}
