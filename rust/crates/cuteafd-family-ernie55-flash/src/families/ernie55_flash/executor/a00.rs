//! Opt-in, cold, target-only original-view qualification on the resident pair.
use super::{PairExecutor, startup::with_resident_pair};
use crate::families::ernie55_flash::cache::Placement;
use crate::shared::{
    golden_scores::{load_published_reference, score_window_direct_tail},
    memory::device::Device,
    prefill_pipeline::Unit,
};
use anyhow::{Context, Result, ensure};
use cuteafd_bench::{
    fidelity::{Run, verdict},
    fidelity_dataset as dataset,
    fidelity_precision::Precision,
    reference::Window,
};
use cuteafd_engine::prefix::{PrefixFamily, RefPagePool};
use cuteafd_ffi::NativeLibrary;
use cuteafd_loader_ernie55_flash::{families::ernie55_flash::Ernie55FlashConfig, families::ernie55_flash::KvFormats, families::ernie55_flash::fit::FitRequest, families::ernie55_flash::kv::HCA_SOURCE_PAGE, families::ernie55_flash::kv::UNIT_TOKENS};
use cuteafd_loader_placement::{placement::Onboard, placement::PoolFacts, placement::reserve, plan::checkpoint::CheckpointView, plan::checkpoint::CoreView};
use cuteafd_loader_plan::plan::PlanInput;
use serde_json::json;
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    time::Instant,
};

fn path(key: &str) -> Result<PathBuf> {
    std::env::var_os(key)
        .map(Into::into)
        .with_context(|| format!("missing {key}"))
}

fn check_window(w: &Window) -> Result<()> {
    ensure!(
        w.id == "a00"
            && w.tokens.len() == 1855
            && w.roles.len() == w.tokens.len()
            && w.positions.len() == 512
            && w.score_from == 1343,
        "unexpected a00 extent"
    );
    ensure!(
        w.positions
            .iter()
            .zip(1343..1855)
            .all(|(p, i)| p.pos == i && p.next == w.tokens[i]),
        "a00 target alignment"
    );
    ensure!(
        w.roles[1343..]
            .iter()
            .filter(|r| r.as_str() == "gen")
            .count()
            == 68
            && w.roles[1343..]
                .iter()
                .filter(|r| r.as_str() == "ctx")
                .count()
                == 444,
        "a00 role mask"
    );
    Ok(())
}

fn pilot_request(cfg: &Ernie55FlashConfig, budgets: Vec<u64>, formats: KvFormats, concurrency: u32) -> Result<FitRequest> {
    let capacity = cuteafd_core::serving_capacity::CapacityPolicy { concurrency, ..Default::default() };
    Ok(FitRequest {
        target_prefill: None,
        attention: cuteafd_loader_placement::placement::AttentionPlacement::Layers,
        device_sampling: None,
        gpu_bytes: budgets,
        resident_weight_limit: crate::shared::memory::budget::resident_weight_limit(),
        spark_bytes: vec![],
        drafter: false,
        draft_tp2: false,
        formats,
        state_slots: usize::try_from(capacity.state_slots()?)?,
        pool: PoolFacts::new(cfg.max_position, None, UNIT_TOKENS),
        onboard: Onboard::Auto,
        decode_rows: 64,
        prefill_waves: 1,
        stage_rows: 4096,
        prefix_mark_slots: 0,
        host_cache_enabled: false,
        host_quota: None,
        reserve: reserve::gpu_item("ernie55_flash"),
        host_mapping: Default::default(),
        preweight: None,
        graph_reserve: vec![],
    })
}

#[test]
#[ignore = "reads the sealed ERNIE reference and installed original checkpoint on CPU"]
fn published_a00_inputs() -> Result<()> {
    let input = cuteafd_loader_plan::plan::PlanInput::open_view_with_families(&CheckpointView::select(
        &path("CUTEAFD_SNAPSHOT")?,
        CoreView::Original,
    )?, cuteafd_loader_ernie55_flash::FAMILIES)?;
    let cfg = Ernie55FlashConfig::from_hf(&input.checkpoint().config)?;
    let reference = load_published_reference(
        &path("ERNIE55_REFERENCE")?,
        cfg.vocab,
        dataset::ERNIE55_FLASH_CONFIG,
        dataset::ERNIE55_FLASH_MANIFEST_SHA256,
        "ERNIE E3",
    )?;
    let w = reference
        .windows
        .iter()
        .find(|w| w.id == "a00")
        .context("missing a00")?;
    check_window(w)?;
    let manifest = path("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS")?;
    let request = pilot_request(
        &cfg,
        vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; 2],
        KvFormats::DEFAULT, 64,
    )?;
    let inventory =
        cuteafd_loader_ernie55_flash::families::ernie55_flash::fit::ExpertInventory::read(input.checkpoint())?;
    let fit = cuteafd_loader_ernie55_flash::families::ernie55_flash::fit::solve(
        &cfg,
        &input,
        &inventory,
        &request,
        Some(&manifest),
    )
    .map_err(anyhow::Error::msg)?;
    ensure!(
        fit.target_ranks.len() == 2
            && fit.pool_tokens >= 2 * 1024 * 1024
            && fit.onboarded == cfg.routed_layers().len(),
        "a00 pilot admission"
    );
    Ok(())
}

fn write_failed_row(out: &Path, position: usize, row: &[f32]) -> Result<()> {
    let mut file = std::io::BufWriter::new(fs::File::create_new(
        out.join(format!("position-{position}.f32le")),
    )?);
    for value in row {
        file.write_all(&value.to_le_bytes())?;
    }
    file.flush()?;
    Ok(())
}

fn score_rows(
    pair: &mut PairExecutor<'_, '_>,
    pool: &mut RefPagePool,
    w: &Window,
    out: &Path,
) -> Result<Vec<(usize, Vec<f32>)>> {
    let first = w.score_from - 1;
    let end = w.tokens.len() - 1;
    ensure!(
        pool.capacity() * pool.page_rows() >= 2 * 1024 * 1024,
        "admitted pool below pilot floor"
    );
    let units = pool.alloc(end.div_ceil(pool.page_rows()))?;
    let mut placement = Placement {
        units,
        slot: 0,
        len: 0,
        state_len: 0,
        pending: false,
    };
    let prefix = pair.prefix();
    prefix
        .bind(&mut placement)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let rank = &pair.ranks[0];
    let library = rank.stream.device.library;
    let stream = rank.stream.raw;
    let vocab = rank.cfg.vocab;
    let width = rank.head_rows;
    let unit = Unit {
        index: 0,
        sequence: 0,
        segments: vec![],
        rows: 0..first,
        layers: 0..rank.cfg.layers,
        slot: 0,
        barrier: false,
    };
    // SAFETY: the pilot owns fresh pages and the reset sequence slot until the pair drains.
    // It starts from no visible history. Every subsequent append starts at the committed frontier.
    unsafe {
        pair.prefill_resident(
            &mut [&mut placement],
            &[&w.tokens[..first]],
            &[0],
            &[unit],
            pool,
            &mut |heads| {
                ensure!(
                    heads.iter().all(|(_, h)| h.rows == 0),
                    "unexpected prefix head"
                );
                Ok(())
            },
        )?;
    }
    let mut scored = Vec::with_capacity(w.positions.len());
    for chunk in w.tokens[first..end].chunks(width) {
        let position = placement.len + 1;
        // SAFETY: the exclusive placement owns its entire writable tail. The pilot downloads
        // borrowed heads synchronously on their producing stream before another unit can reuse them.
        let h = unsafe { pair.score_resident(&mut [(&mut placement, chunk)], pool)? };
        ensure!(
            h.stream == stream && h.rows == chunk.len() && h.vocab == vocab,
            "a00 rank-0 head geometry"
        );
        let batch = h.to_host(library)?;
        for (i, row) in batch.chunks_exact(vocab).enumerate() {
            if row.iter().any(|x| !x.is_finite()) {
                write_failed_row(out, position + i, row)?;
                anyhow::bail!("nonfinite logits at target position {}", position + i);
            }
            scored.push((position + i, row.to_vec()));
        }
    }
    ensure!(
        placement.state_len == end && scored.iter().map(|(p, _)| *p).eq(1343..1855),
        "a00 scored coverage"
    );
    prefix.drain().map_err(|e| anyhow::anyhow!("{e}"))?;
    pool.release(&placement.units);
    Ok(scored)
}

#[test]
#[ignore = "requires the exact E3 native seal, published a00 and an exclusive RTX pair"]
fn original_resident_a00() -> Result<()> {
    resident_a00(CoreView::Original, KvFormats::DEFAULT)
}

#[test]
#[ignore = "requires a sealed K8 package, published a00 and an exclusive RTX pair"]
fn k8_resident_kv_survey_a00() -> Result<()> {
    let value = |key| -> Result<Option<String>> {
        match std::env::var(key) {
            Ok(s) => Ok(Some(s)),
            Err(std::env::VarError::NotPresent) => Ok(None),
            Err(e) => Err(e.into()),
        }
    };
    let formats = KvFormats::resolve(&cuteafd_core::KvFormatSet {
        mla: value("MLA_KV_CACHE")?.as_deref().map(str::parse).transpose()?,
        draft: value("DRAFT_KV_CACHE")?.as_deref().map(str::parse).transpose()?,
        ..Default::default()
    })?;
    resident_a00(CoreView::K8Compact, formats)
}

fn resident_a00(view: CoreView, formats: KvFormats) -> Result<()> {
    let snapshot = path("CUTEAFD_SNAPSHOT")?;
    ensure!(
        snapshot.file_name().and_then(|p| p.to_str())
            == Some("09ff8d43b2f40f687082bb4b6e5eb316bc7ee423"),
        "pilot checkpoint revision"
    );
    let input = cuteafd_loader_plan::plan::PlanInput::open_view_with_families(&CheckpointView::select(&snapshot, view)?, cuteafd_loader_ernie55_flash::FAMILIES)?;
    let cfg = Ernie55FlashConfig::from_hf(&input.checkpoint().config)?;
    let reference = load_published_reference(
        &path("ERNIE55_REFERENCE")?,
        cfg.vocab,
        dataset::ERNIE55_FLASH_CONFIG,
        dataset::ERNIE55_FLASH_MANIFEST_SHA256,
        "ERNIE E3",
    )?;
    let window = reference
        .windows
        .iter()
        .find(|w| w.id == "a00")
        .context("missing a00")?;
    check_window(window)?;
    let native = path("CUTEAFD_NATIVE_LIB")?;
    let manifest = path("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS")?;
    let output = path("ERNIE55_PILOT_OUTPUT")?;
    fs::create_dir(&output)?;
    // SAFETY: this explicit hardware-only gate receives a source-verified native library.
    let library = unsafe {
        NativeLibrary::load_for_experts(&native, cuteafd_core::ExpertGeometry::ERNIE55_FLASH)?
    };
    let mut budgets = Vec::new();
    for id in [0, 1] {
        let free = Device {
            id,
            library: &library,
        }
        .run(|| Ok(library.cuda_memory_info()?.1))?;
        budgets.push(u64::try_from(free)?);
    }
    let request = pilot_request(&cfg, budgets, formats, 64)?;
    let start = Instant::now();
    // SAFETY: native library and packages are sealed before the pilot; all head copies are drained.
    let rows = unsafe {
        with_resident_pair(
            &input,
            &request,
            [0, 1],
            &[],
            &native,
            &manifest,
            None,
            crate::shared::decode_graph::DecodeGraphBuckets::Off,
            |pair, fit, _preweight| {
                let mut pool = RefPagePool::new(fit.target_ranks[0].cache.pages, HCA_SOURCE_PAGE);
                score_rows(pair, &mut pool, window, &output)
            },
        )?
    };
    ensure!(rows.iter().all(|(_, logits)| logits.iter().all(|v| v.is_finite())), "nonfinite ERNIE a00 logits");
    let score = score_window_direct_tail(window, &rows, cfg.vocab);
    ensure!(
        score.records.len() == 512 && score.missing == 0,
        "incomplete a00 score"
    );
    let run = Run {
        schema: "cuteafd.fidelity.run/2".into(),
        arm: view.name().into(),
        checkpoint: "wrldsuksgo2mars/ERNIE-5.5-Flash-Preview-EXL3-K4-MC".into(),
        family: Some("ernie55_flash".into()),
        set_sha256: reference.set_sha256.clone(),
        reference_sha256: dataset::ERNIE55_FLASH_MANIFEST_SHA256.into(),
        tier: "a00-pilot".into(),
        path_shape: "resident-pair-teacher-forced".into(),
        kl_kind: "reference-top1024-plus-tail".into(),
        verify_rows: Some(64),
        dataset: Some(
            json!({"repository":dataset::REPOSITORY,"revision":dataset::ERNIE55_FLASH_REVISION,
            "config":dataset::ERNIE55_FLASH_CONFIG,"qualification":"reference"}),
        ),
        reference_selection: None,
        standard_balance: None,
        engine: "ernie55-e3-resident-tp2".into(),
        settings: json!({"window":"a00","core_view":view.name(),"mla_kv_cache":formats.mla.label(),"mla_record_bytes":formats.mla.record_bytes(),"prefill_rows":4096,"rank_devices":[0,1],"spark_count":0}),
        seconds: start.elapsed().as_secs_f64(),
        score,
        floor_top1: reference.expect.top1_min,
        floor_kl: reference.expect.kl_max,
        precision: Some(Precision::new(
            4.,
            "exl3",
            false,
            "published shared K4 MUL1 routed experts",
        )?),
        tripwire_expect: reference.expect.tripwires.clone(),
    };
    let decision = verdict(&run);
    serde_json::to_writer_pretty(
        fs::File::create_new(output.join("verdict.json"))?,
        &json!({"run":run,"verdict":decision}),
    )?;
    if !decision.pass {
        if let Some((r, (_, row))) = run
            .score
            .records
            .iter()
            .zip(&rows)
            .find(|(r, _)| r.role == "gen" && (!r.agree || r.kl > decision.kl_max))
        {
            write_failed_row(&output, r.position, row)?;
        }
    }
    ensure!(
        view == CoreView::K8Compact || decision.pass,
        "a00 generated-row verdict: {:?}",
        decision.reasons
    );
    Ok(())
}

// No public server or alternate scheduling path: submit ordinary NativeRequests
// to the existing scheduler against the same a00 panel and allocating fit.
#[test]
#[ignore = "requires sealed native package, published a00 and exclusive GPU pair"]
fn scheduler_resident_a00() -> Result<()> {
    use crate::shared::{
        loop_abort::LoopAbortConfig,
        prefill_share::DecodeShareArgs, prefix::PrefixArgs,
        token_io::SelectPlacement,
    };
    use clap::Parser;
    use cuteafd_api::openai::{InferenceChunk, NativeRequest, probe::{Probe, ProbeRecord, ProbeSpec}};
    use cuteafd_core::TargetSamplingParams;
    use std::sync::Mutex;
    use tokio::sync::mpsc;

    #[derive(Parser)]
    struct Args { #[command(flatten)] prefix: PrefixArgs }
    let args = Args::try_parse_from(["test", "--prefix-cache-entries", "1",
        "--host-cache-bytes", "0", "--prefix-partial", "off"])?;
    let snapshot = path("CUTEAFD_SNAPSHOT")?;
    ensure!(snapshot.file_name().and_then(|p| p.to_str()) ==
        Some("09ff8d43b2f40f687082bb4b6e5eb316bc7ee423"), "checkpoint revision");
    let input = cuteafd_loader_plan::plan::PlanInput::open_view_with_families(&CheckpointView::select(&snapshot, CoreView::Original)?, cuteafd_loader_ernie55_flash::FAMILIES)?;
    let cfg = Ernie55FlashConfig::from_hf(&input.checkpoint().config)?;
    let reference = load_published_reference(&path("ERNIE55_REFERENCE")?, cfg.vocab,
        dataset::ERNIE55_FLASH_CONFIG, dataset::ERNIE55_FLASH_MANIFEST_SHA256, "ERNIE scheduler")?;
    let window = reference.windows.iter().find(|w| w.id == "a00").context("missing a00")?;
    check_window(window)?;
    let output = path("ERNIE55_PILOT_OUTPUT")?;
    fs::create_dir(&output)?;
    let dump = output.join("score-rows");
    let native = path("CUTEAFD_NATIVE_LIB")?;
    let manifest = path("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS")?;
    // SAFETY: the opt-in runner seals the native artifact and excludes other GPU jobs.
    let library = unsafe { NativeLibrary::load_for_experts(&native, cuteafd_core::ExpertGeometry::ERNIE55_FLASH)? };
    let budgets = [0, 1].into_iter().map(|id| Device { id, library: &library }
        .run(|| Ok(u64::try_from(library.cuda_memory_info()?.1)?))).collect::<Result<Vec<_>>>()?;
    let request = pilot_request(&cfg, budgets, KvFormats::DEFAULT, 1)?;
    let start = Instant::now();
    let stats = Mutex::new(serde_json::Value::Null);
    let submit = |send: &mpsc::Sender<NativeRequest>, spec: ProbeSpec, sampling, max_tokens| -> Result<ProbeRecord> {
        let probe = Probe::new(spec);
        let (events, mut receive) = mpsc::unbounded_channel();
        send.blocking_send(NativeRequest { ignore_eos: false, min_tokens: 0, prefill_timing: None,
            prompt: String::new(), literal_spans: vec![], constraint: None, images: vec![],
            image_groups: vec![], media: vec![], audio: vec![], max_tokens, sampling,
            stop_token_ids: vec![], events, probe: Some(probe.clone()), usage: None,
            prefix_cache_source: Default::default(), finish_detail: Default::default(),
        }).map_err(|_| anyhow::anyhow!("scheduler request channel closed"))?;
        let mut finished = false;
        while let Some(event) = receive.blocking_recv() {
            if matches!(event?, InferenceChunk::Finish { .. }) { finished = true; }
        }
        let record = probe.record();
        ensure!(finished && record.engine.as_deref() == Some("ernie55_flash") && record.error.is_none(),
            "incomplete scheduler request: {:?}", record.error);
        Ok(record)
    };
    let (scored, seed, restored) = std::thread::scope(|scope| {
        let (send, mut receive) = mpsc::channel(1);
        let client = scope.spawn(move || -> Result<_> {
            let scored = submit(&send, ProbeSpec {
                prompt_ids: Some(window.tokens.clone()), cold: true, no_speculation: true,
                score_from: Some(window.score_from), score_path: Some("decode".into()),
                verify_rows: Some(64), want: window.want(), dump_rows: Some(dump.clone()),
                ..Default::default()
            }, TargetSamplingParams::greedy(), 1)?;
            // Non-greedy (seeded) full-vocabulary device selection at fresh prefill
            // and decode; the warm request must restore its exact retained prompt.
            let spec = ProbeSpec {
                prompt_ids: Some(window.tokens[..window.score_from].to_vec()), no_speculation: true,
                record_rows: 3, ..Default::default()
            };
            let sampling = TargetSamplingParams::new(0.75, 0.95, None, 0.0, 26)?;
            let seed = submit(&send, spec.clone(), sampling, 3)?;
            let restored = submit(&send, spec, sampling, 3)?;
            Ok((scored, seed, restored))
        });
        // SAFETY: the opt-in runner verifies the native artifacts before loading.
        let result = unsafe { super::startup::serve_resident(&input, request, [0, 1], &native,
            &manifest, &mut receive, &stats, 1, vec![], DecodeShareArgs { decode_share: 0.2 },
            args.prefix, LoopAbortConfig::default(), SelectPlacement::Device, || Ok(())) };
        drop(receive);
        let records = client.join().map_err(|_| anyhow::anyhow!("qualification client panicked"))?;
        result?;
        records
    })?;
    let stats = stats.into_inner().map_err(|_| anyhow::anyhow!("scheduler stats poisoned"))?;
    serde_json::to_writer_pretty(fs::File::create_new(output.join("scheduler.json"))?,
        &json!({"stats":stats,"score":scored,"seed":seed,"restored":restored}))?;
    ensure!(scored.cached_tokens == 0 && scored.prompt_ids == window.tokens
        && scored.score_path.as_deref() == Some("decode")
        && scored.rows.iter().map(|r| r.position).eq(1343..1855)
        && scored.rows.iter().all(|r| r.finite), "scored scheduler coverage");
    let mut score = window.score(&scored.rows);
    cuteafd_bench::fidelity_rows::score_compact(cfg.vocab, window, &output.join("score-rows"), &mut score)?;
    let run = Run {
        schema: "cuteafd.fidelity.run/2".into(), arm: "original".into(),
        checkpoint: "wrldsuksgo2mars/ERNIE-5.5-Flash-Preview-EXL3-K4-MC".into(),
        family: Some("ernie55_flash".into()), set_sha256: reference.set_sha256.clone(),
        reference_sha256: dataset::ERNIE55_FLASH_MANIFEST_SHA256.into(),
        tier: "a00-scheduler".into(), path_shape: "shared-scheduler-teacher-forced".into(),
        kl_kind: "reference-top1024-plus-tail".into(), verify_rows: Some(64),
        dataset: Some(json!({"repository":dataset::REPOSITORY,"revision":dataset::ERNIE55_FLASH_REVISION,
            "config":dataset::ERNIE55_FLASH_CONFIG,"qualification":"reference"})),
        reference_selection: None, standard_balance: None, engine: "ernie55-shared-scheduler-tp2".into(),
        settings: json!({"window":"a00","prefill_rows":4096,"rank_devices":[0,1],"spark_count":0,"device_sampling":true}),
        seconds: start.elapsed().as_secs_f64(), score,
        floor_top1: reference.expect.top1_min, floor_kl: reference.expect.kl_max,
        precision: Some(Precision::new(4., "exl3", false, "published shared K4 MUL1 routed experts")?),
        tripwire_expect: reference.expect.tripwires.clone(),
    };
    let decision = verdict(&run);
    serde_json::to_writer_pretty(fs::File::create_new(output.join("verdict.json"))?,
        &json!({"run":run,"verdict":decision}))?;
    ensure!(decision.pass, "scheduler generated-row verdict: {:?}", decision.reasons);
    ensure!(seed.cached_tokens == 0 && restored.cached_tokens == window.score_from
        && seed.prompt_ids == restored.prompt_ids && seed.generated.len() == 3
        && seed.generated == restored.generated && seed.rows.len() == 3 && restored.rows.len() == 3
        && seed.rows.iter().zip(&restored.rows).all(|(a,b)| a.finite && b.finite && a.position == b.position && a.hash == b.hash),
        "exact restore did not reproduce seeded tokens and raw-logit hashes");
    let cache = &stats["prefix_cache"];
    ensure!(cache["pages"].as_u64().context("scheduler pages")? * HCA_SOURCE_PAGE as u64 >= 2 * 1024 * 1024
        && cache["mark_slots"] == 4 && cache["exact_hits"] == 1 && cache["device_hits"] == 1
        && cache["host_hits"] == 0 && cache["approximate_replay_hits"] == 0
        && cache["restore_failures"] == 0 && stats["verify"]["rows"]["1"] == 4,
        "scheduler prefix ownership/frontier or verify coverage: {stats}");
    Ok(())
}

// Installed, header-only proof of the actual serving adapter's fit contract.
// The descriptor remains Planned; this is not a launchability or GPU verdict.
#[test]
#[ignore = "reads installed sealed checkpoint headers and native workspace manifests on CPU only"]
fn published_min_max_eager_serving_fit() -> Result<()> {
    use crate::shared::{prefix::PrefixArgs, token_io::SelectPlacement};
    use clap::Parser;
    use cuteafd_loader_ernie55_flash::families::ernie55_flash::fit;
    use cuteafd_loader_placement::{serving_capacity::prefill_waves::prefill_shape, serving_capacity::prefill_waves::PrefillOverrides};
    use cuteafd_loader_plan::plan::testing::SimCluster;
    #[derive(Parser)]
    struct Args { #[command(flatten)] prefix: PrefixArgs }
    let args = Args::try_parse_from(["test", "--host-cache-bytes", "0", "--prefix-partial", "off"])?;
    let input = cuteafd_loader_plan::plan::PlanInput::open_view_with_families(&CheckpointView::select(&path("CUTEAFD_SNAPSHOT")?, CoreView::K8Compact)?, cuteafd_loader_ernie55_flash::FAMILIES)?;
    let cfg = Ernie55FlashConfig::from_hf(&input.checkpoint().config)?;
    let inventory = fit::ExpertInventory::read(input.checkpoint())?;
    let manifest = path("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS")?;
    // Fixed device budgets from the prior private hardware receipt, not live host/GPU state.
    for (rtx, sparks) in [(1, 2), (2, 0)] {
        for drafter in [false, true] {
            let mut options = SimCluster::rtx_pro(rtx, sparks).host_gib(256, 256).plan_options();
            let layout = options.layout.as_mut().unwrap();
            layout.rtx_bytes = vec![101_375_541_248; rtx];
            layout.spark_bytes = 123_651_461_120;
            layout.spark_rank_bytes = vec![123_651_461_120; sparks];
            layout.host_cache_bytes = Some(0);
            layout.decode_graphs = false;
            layout.native_mtp_layers = if drafter { cfg.dspark_stages() } else { 0 };
            layout.tp2_dflash = drafter && rtx == 2;
            layout.concurrency = 16;
            layout.workspace_manifest = Some(manifest.clone());
            // Resolve the same prefix mark policy used by the shared scheduler.
            let mut prefix = args.prefix.clone();
            prefix.resolve_entries(16);
            layout.mimo_prefix_entries = prefix.prefix_cache_entries as u64;
            layout.mimo_prefix_mark_bytes = prefix.prefix_cache_mark_mib as u64 * (1 << 20);
            // The automatic shape: the shared depth of three reserve units on min, one unit on max
            // (the measured dSpark default with the drafter).
            let prefill = prefill_shape(sparks, fit::serving_prefill_limits(drafter, sparks), PrefillOverrides::default())?;
            assert_eq!((prefill.unit_rows, prefill.waves), match (sparks, drafter) {
                (0, true) => (fit::TP2_DRAFT_UNIT_ROWS as u64, 1), (0, false) => (4096, 1), _ => (2752, 3) });
            let request = fit::eager_request_from_layout(&cfg, cuteafd_loader_placement::plan::checkpoint::CoreView::K8Compact, layout, sparks, 64, prefill, KvFormats::DEFAULT, cuteafd_loader_placement::placement::AttentionPlacement::Layers)?;
            let request = super::startup::prepare_eager_request(&cfg, cuteafd_loader_placement::plan::checkpoint::CoreView::K8Compact, request, 16, &mut prefix, SelectPlacement::Device, false)?;
            let fit = fit::solve(&cfg, &input, &inventory, &request, Some(&manifest)).map_err(anyhow::Error::msg)?;
            let report = input.plan(&options)?;
            let planned = report.memory_layout.as_ref().context("missing ERNIE planned fit")?;
            ensure!(report.runtime == Some(cuteafd_loader_plan::plan::family::RuntimeStatus::Serving)
                && report.fits && report.placement_supported, "ERNIE supported topology must fit");
            assert_eq!(report.prefill_unit_rows, Some(prefill.unit_rows));
            assert_eq!(report.prefill_waves, Some(prefill.waves));
            // Startup allocates exactly the planner's per-wave owners.
            let waves = prefill.waves as usize;
            let rank0 = &fit.target_ranks[0];
            assert_eq!(rank0.workspace.ordinary_slots, waves);
            let group = |name: &str| fit.devices[0].items.iter().filter(|i| i.group == name).map(|i| i.bytes).sum::<u64>();
            assert_eq!(group("target ordinary units"), (rank0.workspace.ordinary * waves) as u64);
            if let Some(draft) = fit.draft_ranks.first() {
                assert_eq!((draft.tap_rows, draft.tap_slots), (request.stage_rows.max(128), waves));
                assert_eq!(draft.context, fit::draft_context_arena(0, draft.tap_rows, waves, draft.state_slots)?);
                assert_eq!(group("dSpark tap and KV staging"), draft.context.bytes() as u64);
            }
            if let Some(spark) = &fit.spark {
                assert_eq!(spark.working.prefill_lanes, prefill.waves);
                assert_eq!(usize::from(spark.executions.prefill.buffered_units), waves);
                let link = spark.link()?.geometry();
                assert_eq!((link.intake.waves, link.intake.rows), (waves, u64::from(spark.executions.capacity())));
            }
            assert_eq!(planned.pool_tokens, fit.pool_tokens);
            assert_eq!(report.onboard_layers, Some(fit.onboarded));
            assert_eq!(serde_json::to_value(&planned.devices)?, serde_json::to_value(&fit.devices)?);
            ensure!(fit.pool_tokens >= 2 << 20, "ERNIE {rtx}+{sparks} draft={drafter} pool shortfall");
            ensure!(fit.devices.iter().all(|device| device.used_bytes() <= device.capacity_bytes), "fit over budget");
            ensure!(fit.devices.iter().flat_map(|d| &d.items).all(|item| !item.group.contains("decode graphs")), "eager graph charge");
            println!("{}", serde_json::json!({"rtx":rtx,"sparks":sparks,"drafter":drafter,
                "pool_tokens":fit.pool_tokens,"onboarded":fit.onboarded,"prefill":prefill.unit_rows,
                "waves":prefill.waves,"marks":request.prefix_mark_slots,"selector":fit.selector,
                "devices":fit.devices,"projection_only":true,"planner_equals_scheduler":true}));
        }
    }
    Ok(())
}

// Header-only calibration proof based on the two successful A-stage physical
// HTTP receipts (#3250 and #3256). Explicit reserve and fixed prior capacities
// are supplied by the qualification launcher; no CUDA or weight payload.
#[test]
#[ignore = "reads installed sealed checkpoint headers and native workspace manifests only"]
fn published_min_max_private_graph_fit() -> Result<()> {
    use crate::shared::{prefix::PrefixArgs, token_io::SelectPlacement};
    use clap::Parser;
    use cuteafd_loader_ernie55_flash::families::ernie55_flash::fit;
    use cuteafd_loader_placement::{placement::OnboardSetting, placement::inventory::GRAPH_GROWTH, serving_capacity::prefill_waves::prefill_shape, serving_capacity::prefill_waves::PrefillOverrides};
    use cuteafd_loader_plan::plan::testing::SimCluster;
    #[derive(Parser)]
    struct Args { #[command(flatten)] prefix: PrefixArgs }
    let args = Args::try_parse_from(["test", "--host-cache-bytes", "0", "--prefix-partial", "off"])?;
    let input = cuteafd_loader_plan::plan::PlanInput::open_view_with_families(&CheckpointView::select(&path("CUTEAFD_SNAPSHOT")?, CoreView::K8Compact)?, cuteafd_loader_ernie55_flash::FAMILIES)?;
    let cfg = Ernie55FlashConfig::from_hf(&input.checkpoint().config)?;
    let inventory = fit::ExpertInventory::read(input.checkpoint())?;
    let manifest = path("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS")?;
    // This matched min/max calibration holds the same explicit scalar cap
    // chosen from the min headroom projection; the ordinary fit fixture
    // separately rejects missing ranks and covers unequal per-rank totals.
    let explicit_cap = std::env::var("ERNIE_EXPECT_GRAPH_RESERVE").ok()
        .map(|value| value.parse::<u64>()).transpose()?;
    let rank0 = fit::Preweight { total: 101_973_491_712, free: 101_286_412_288, modules: 100_663_296 };
    let rank1 = fit::Preweight { total: 101_970_345_984, free: 101_274_877_952, modules: 100_663_296 };
    for (rtx, sparks, onboard, samples) in [(1, 2, 19, vec![rank1]), (2, 0, 42, vec![rank0, rank1])] {
        let mut options = SimCluster::rtx_pro(rtx, sparks).host_gib(256, 256).plan_options();
        let layout = options.layout.as_mut().unwrap();
        layout.rtx_bytes = samples.iter().map(|rank| rank.total).collect();
        layout.spark_rank_bytes = if sparks == 2 { vec![125_805_453_312, 125_844_910_080] } else { vec![] };
        layout.spark_bytes = 0;
        layout.host_cache_bytes = Some(0);
        layout.decode_graphs = true;
        layout.native_mtp_layers = cfg.dspark_stages();
        layout.tp2_dflash = rtx == 2;
        // Replay the measured stock ABI (64 physical slots, even though
        // the live stock scheduler used C16). Keep exactly its 42 marks.
        // The new C16 graph geometry is deliberately not assigned this census.
        layout.concurrency = 64;
        layout.context_tokens = 0;
        layout.pool_tokens = explicit_cap.map(|_| 2 << 20);
        layout.target_pool_tokens = Some(2 << 20);
        layout.onboard = Some(if explicit_cap.is_some() { OnboardSetting::Layers(onboard) } else { OnboardSetting::Auto });
        layout.workspace_manifest = Some(manifest.clone());
        let mut prefix = args.prefix.clone();
        prefix.resolve_entries(64);
        let original_mark_budget = prefix.prefix_cache_mark_mib as u64 * (1 << 20);
        let one_mark = cuteafd_loader_ernie55_flash::families::ernie55_flash::execution::TargetCacheGeometry::budget_mark_bytes(
            &cfg, rtx, true, KvFormats::DEFAULT);
        prefix.prefix_cache_mark_mib = usize::try_from((42 * one_mark).div_ceil(1 << 20))?;
        layout.mimo_prefix_entries = prefix.prefix_cache_entries as u64;
        layout.mimo_prefix_mark_bytes = prefix.prefix_cache_mark_mib as u64 * (1 << 20);
        // The graph census was measured at one 128-row intake unit: pin that shape on both topologies.
        layout.prefill_rows = 128;
        layout.prefill_lanes = 1;
        let prefill = prefill_shape(sparks, fit::serving_prefill_limits(true, sparks),
            PrefillOverrides { unit_rows: Some(128), waves: Some(1), ..Default::default() })?;
        let request = fit::eager_request_from_layout(&cfg, cuteafd_loader_placement::plan::checkpoint::CoreView::K8Compact, layout, sparks, 64, prefill, KvFormats::DEFAULT, cuteafd_loader_placement::placement::AttentionPlacement::Layers)?;
        let request = super::startup::prepare_eager_request(&cfg, cuteafd_loader_placement::plan::checkpoint::CoreView::K8Compact, request, 64, &mut prefix, SelectPlacement::Device, true)?;
        let header = fit::solve(&cfg, &input, &inventory, &request, Some(&manifest)).map_err(anyhow::Error::msg)?;
        let report = input.plan(&options)?;
        let planned = report.memory_layout.as_ref().context("missing ERNIE graph planned fit")?;
        assert_eq!(serde_json::to_value(&planned.devices)?, serde_json::to_value(&header.devices)?);
        assert_eq!(report.runtime, Some(cuteafd_loader_plan::plan::family::RuntimeStatus::Serving));
        let measured = fit::solve(&cfg, &input, &inventory, &request.clone().record_preweight(samples.clone())?, Some(&manifest))
            .map_err(anyhow::Error::msg)?;
        let layout_reserve: Vec<u64> = if rtx == 1 { vec![188 << 20] } else { vec![282 << 20, 280 << 20] };
        for solved in [&header, &measured] {
            assert!(solved.pool_tokens >= 2 << 20);
            if explicit_cap.is_some() {
                assert_eq!(solved.pool_tokens, 2 << 20);
                assert_eq!(solved.onboarded, onboard);
            } else {
                assert_eq!(solved.onboarded, onboard);
            }
            assert_eq!(solved.graph_reserve.len(), rtx);
            for (rank, device) in solved.devices.iter().filter(|d| d.kind == cuteafd_core::memory_layout::DeviceKind::Rtx).enumerate() {
                let owners: Vec<_> = device.items.iter().filter(|i| i.group == GRAPH_GROWTH).collect();
                assert_eq!(owners.len(), 1);
                // The per-layout working set: 188 MiB on 1 RTX + 2 Sparks, 282/280 MiB on the ranks of 2 RTX.
                assert_eq!(owners[0].bytes, explicit_cap.unwrap_or(layout_reserve[rank]));
                assert_eq!(owners[0].lifetime, cuteafd_core::memory_layout::ItemLifetime::PostReadyReserve);
                assert!(device.used_bytes() <= device.capacity_bytes);
            }
        }
        assert_eq!(header.programs, measured.programs);
        // Header admission prices only the selected program set. Physical
        // admission replaces both estimated runtime owners with the complete
        // measured delta exactly once, independent of the rest of the union.
        let mut forecast = Vec::new();
        for (rank, sample) in samples.iter().enumerate() {
            let planned = &header.devices[rank];
            let actual = &measured.devices[rank];
            let owner = |device: &cuteafd_core::memory_layout::DeviceLayout, group: &str| {
                let items: Vec<_> = device.items.iter().filter(|item| item.group == group).collect();
                assert_eq!(items.len(), 1, "rank {rank}: {group}");
                items[0].clone()
            };
            let context = owner(planned, "CUDA context").bytes;
            let modules = owner(planned, "selected program modules");
            assert_eq!(modules.bytes, header.programs[rank].module_bytes());
            assert_eq!(modules.basis, cuteafd_core::memory_layout::Basis::Estimated);
            assert_eq!(owner(actual, "pre-weight context and existing residency").bytes,
                sample.total - sample.free - sample.modules);
            assert_eq!(owner(actual, "pre-weight program modules").bytes, sample.modules);
            assert!(!actual.items.iter().any(|item| matches!(item.group.as_str(), "CUDA context" | "selected program modules")));
            forecast.push(fit::Preweight { total: sample.total, free: sample.total - context - modules.bytes,
                modules: modules.bytes });
        }
        let equivalent = fit::solve(&cfg, &input, &inventory, &request.clone().record_preweight(forecast)?, Some(&manifest))
            .map_err(anyhow::Error::msg)?;
        assert_eq!((header.pool_tokens, header.onboarded), (equivalent.pool_tokens, equivalent.onboarded));
        assert!(header.devices.iter().zip(&equivalent.devices).all(|(a,b)| a.used_bytes() == b.used_bytes()));
        if explicit_cap.is_none() {
            // Existing fixed physical sample is unaffected by the offline
            // estimate. The landed per-rank mark budget retains 42 slots
            // instead of 25 on TP2, and the 16-member draft wave workspace
            // (56 -> 112 rows) charges exact extra bytes; prove the TP2 pool
            // reduction follows from removing the 17-mark byte delta. The
            // TP2 graph reserve is the per-layout working set (282/280 MiB
            // per rank, up from 184 MiB), which takes 39,424 tokens of pool.
            let measured_pool = if rtx == 1 { 2_315_264 } else { 5_570_304 };
            assert_eq!(measured.pool_tokens, measured_pool);
            if rtx == 2 {
                use cuteafd_loader_ernie55_flash::families::ernie55_flash::execution::TargetCacheGeometry;
                let previous_slots = cuteafd_core::prefix::mark_slots_with_host(16,
                    prefix.prefix_cache_entries as u64,
                    TargetCacheGeometry::total_mark_bytes(&cfg, rtx, true, request.formats),
                    original_mark_budget, false);
                assert_eq!((previous_slots, request.prefix_mark_slots), (25, 42));
                let previous_pool = measured.devices.iter().zip(&measured.target_ranks)
                    .map(|(device, rank)| {
                        let cache = rank.cache;
                        let added = (request.prefix_mark_slots as u64 - previous_slots)
                            * (cache.mark_bytes() + cache.draft_mark_bytes());
                        let bytes = device.capacity_bytes - device.used_bytes()
                            + cache.kv.pool_bytes(measured.pool_tokens) + added;
                        cache.kv.pool_tokens_in(bytes)
                    }).min().unwrap();
                // The seventeen marks are worth exactly 271,616 tokens of pool,
                // the same delta as before the larger graph reserve.
                assert_eq!(previous_pool, 5_841_920);
                assert_eq!(previous_pool - measured_pool, 271_616);
            }
            // A measured shape also accepts an explicit total while retaining
            // auto pool/onboard. Pin the *same* total and prove identical owners.
            use cuteafd_loader_ernie55_flash::serving_capacity::ernie55_graphs;
            use cuteafd_loader_placement::placement::graph_reserve::resolve_working_set;
            let layout = ernie55_graphs::ErnieGraphLayout::resolve(rtx, sparks, cuteafd_loader_placement::placement::AttentionPlacement::Layers);
            let total = layout_reserve.iter().enumerate().map(|(rank, bytes)| format!("gpu{rank}={bytes}"))
                .collect::<Vec<_>>().join(",");
            let mut explicit = request.clone();
            explicit.graph_reserve = (0..rtx).map(|rank| resolve_working_set(Some(&total), None, None, rank,
                ernie55_graphs::working_set(layout, rank).context("ERNIE layout census")?).map_err(anyhow::Error::from))
                .collect::<Result<_>>()?;
            let explicit = fit::solve(&cfg, &input, &inventory,
                &explicit.record_preweight(samples)?, Some(&manifest)).map_err(anyhow::Error::msg)?;
            assert_eq!((explicit.pool_tokens, explicit.onboarded), (measured_pool, onboard));
            assert!(explicit.graph_reserve.iter().zip(&layout_reserve).all(|(r, cap)| r.source == "user total" && r.bytes == *cap));
            assert_eq!(serde_json::to_value(&explicit.devices)?, serde_json::to_value(&measured.devices)?);
        }
        println!("{}", json!({"rtx":rtx,"sparks":sparks,"pool_tokens":measured.pool_tokens,
            "onboarded":measured.onboarded,"graph_reserve":measured.graph_reserve,
            "header_devices":header.devices,"measured_preweight_devices":measured.devices,
            "planner_equals_header_solver":true,"projection_only":true}));
    }
    Ok(())
}

// Installed K8 headers and native manifest only. Prior A physical capacities
// are fixed fixtures, not live host/GPU samples; no model payload.
#[test]
#[ignore = "reads installed sealed checkpoint headers and native workspace manifests only"]
fn published_min_max_private_host_fit() -> Result<()> {
    use crate::shared::{prefix::PrefixArgs, token_io::SelectPlacement};
    use clap::Parser;
    use cuteafd_loader_ernie55_flash::families::ernie55_flash::fit;
    use cuteafd_loader_placement::{placement::OnboardSetting, placement::planner::Location, serving_capacity::prefill_waves::prefill_shape, serving_capacity::prefill_waves::PrefillOverrides};
    use cuteafd_loader_plan::plan::testing::SimCluster;
    #[derive(Parser)] struct Args { #[command(flatten)] prefix: PrefixArgs }
    let args=Args::try_parse_from(["test","--host-cache-bytes","1GiB","--prefix-partial","off"])?;
    let input=cuteafd_loader_plan::plan::PlanInput::open_view_with_families(&CheckpointView::select(&path("CUTEAFD_SNAPSHOT")?,CoreView::K8Compact)?, cuteafd_loader_ernie55_flash::FAMILIES)?;
    let cfg=Ernie55FlashConfig::from_hf(&input.checkpoint().config)?;
    let inventory=fit::ExpertInventory::read(input.checkpoint())?;
    let manifest=path("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS")?;
    let rank0=fit::Preweight { total:101_973_491_712,free:101_286_412_288,modules:100_663_296 };
    let rank1=fit::Preweight { total:101_970_345_984,free:101_274_877_952,modules:100_663_296 };
    for (rtx,sparks,onboard,samples) in [(1,2,19,vec![rank1]),(2,0,42,vec![rank0,rank1])] {
        let mut options=SimCluster::rtx_pro(rtx,sparks).host_gib(256,256).plan_options();
        let layout=options.layout.as_mut().unwrap();
        layout.rtx_bytes=samples.iter().map(|rank|rank.total).collect();
        layout.spark_rank_bytes=if sparks==2 { vec![125_805_453_312,125_844_910_080] } else { vec![] };
        layout.spark_bytes=0;
        layout.host_cache_bytes=Some(1<<30);
        layout.decode_graphs=false;
        layout.native_mtp_layers=cfg.dspark_stages();
        layout.tp2_dflash=rtx==2;
        layout.concurrency=16;
        layout.context_tokens=0;
        layout.pool_tokens=Some(2<<20);
        layout.target_pool_tokens=Some(2<<20);
        layout.onboard=Some(OnboardSetting::Layers(onboard));
        layout.workspace_manifest=Some(manifest.clone());
        let mut prefix=args.prefix.clone(); prefix.resolve_entries(16);
        layout.mimo_prefix_entries=prefix.prefix_cache_entries as u64;
        layout.mimo_prefix_mark_bytes=prefix.prefix_cache_mark_mib as u64*(1<<20);
        // Fixed placement from the prior receipts, which ran one 128-row intake unit.
        layout.prefill_rows=128;
        layout.prefill_lanes=1;
        let prefill=prefill_shape(sparks,fit::serving_prefill_limits(true,sparks),
            PrefillOverrides { unit_rows:Some(128),waves:Some(1),..Default::default() })?;
        let request=fit::eager_request_from_layout(&cfg, cuteafd_loader_placement::plan::checkpoint::CoreView::K8Compact,layout,sparks,64,prefill,KvFormats::DEFAULT,cuteafd_loader_placement::placement::AttentionPlacement::Layers)?;
        let request=super::startup::prepare_eager_request(&cfg, cuteafd_loader_placement::plan::checkpoint::CoreView::K8Compact,request,16,&mut prefix,SelectPlacement::Device,false)?;
        let header=fit::solve(&cfg,&input,&inventory,&request,Some(&manifest)).map_err(anyhow::Error::msg)?;
        let report=input.plan(&options)?;
        let planned=report.memory_layout.as_ref().context("missing ERNIE retained host planned fit")?;
        assert_eq!(serde_json::to_value(&planned.devices)?,serde_json::to_value(&header.devices)?);
        assert_eq!(report.runtime,Some(cuteafd_loader_plan::plan::family::RuntimeStatus::Serving));
        let host=report.host_ledger.as_ref().context("missing ERNIE offline host ledger")?;
        assert_eq!(host.host_budget_bytes,1<<30);
        assert_eq!(host.shortfall_bytes,0);
        let owners:std::collections::BTreeMap<_,_>=host.items.iter()
            .map(|item|(item.group.as_str(),item.bytes)).collect();
        for (rank,&bytes) in header.target_pinned.iter().enumerate() {
            assert_eq!(owners[format!("ernie55_flash.host.rank.{rank}.ordered_h2d").as_str()],bytes);
        }
        for owner in header.selector.iter().filter(|o|o.location==Location::PINNED) {
            assert_eq!(owners[format!("ernie55_flash.host.{}",owner.id).as_str()],owner.bytes);
        }
        for owner in &header.spark_pinned { assert_eq!(owners[owner.id.as_str()],owner.bytes); }
        for (rank,draft) in header.draft_ranks.iter().enumerate() {
            assert_eq!(owners[format!("ernie55_flash.host.rank.{rank}.draft.write_descriptors").as_str()],draft.write_descriptor_pinned as u64);
            assert_eq!(owners[format!("ernie55_flash.host.rank.{rank}.draft.hca_accept").as_str()],fit::VERIFY_META_BYTES as u64);
            assert_eq!(owners[format!("ernie55_flash.host.rank.{rank}.draft.proposal_wave").as_str()],draft.wave_pinned as u64);
        }
        assert_eq!(owners["scoring/full-logits"],64*cfg.vocab as u64*4);
        assert!(!owners.contains_key("workspace/router") && !owners.contains_key("staging/tables-and-sync"),
            "ERNIE exact host owners must replace generic estimates");
        let measured=fit::solve(&cfg,&input,&inventory,&request.record_preweight(samples)?,Some(&manifest))
            .map_err(anyhow::Error::msg)?;
        for solved in [&header,&measured] {
            assert_eq!(solved.pool_tokens,2<<20);
            assert_eq!(solved.onboarded,onboard);
            assert!(solved.host_cache_enabled);
            assert_eq!(solved.served_context,1048576);
            assert!(solved.target_ranks.iter().all(|rank|rank.cache.marks==2));
            assert_eq!(solved.host_geometry,header.host_geometry);
            assert!(solved.devices.iter().all(|d|d.used_bytes()<=d.capacity_bytes));
        }
        println!("{}",json!({"rtx":rtx,"sparks":sparks,"pool_tokens":measured.pool_tokens,"onboarded":measured.onboarded,
            "host_quota":host.host_budget_bytes,"target_mark_bytes":header.host_geometry.mark_bytes,
            "draft_mark_bytes":header.host_geometry.draft_bytes,"page_bytes":header.host_geometry.page_bytes,
            "exact_host_owners":host.items,"planner_equals_header_solver":true,"projection_only":true}));
    }
    Ok(())
}

// Installed K8 headers and native manifest only: host off/auto x graphs
// off/on x min/max, at the measured 128-row unit and at the shipping shapes
// (min 2752 x 3 waves, max one 2048-row unit), with automatic pool and expert
// layers. The planner's devices, pool, onboarding and host quota equal the
// scheduler's header solve and its retained-host resolution over the same
// fixed host total. Graph mode charges the layout's working set at every
// shape, the same with retained host as with host off.
#[test]
#[ignore = "reads installed sealed checkpoint headers and native workspace manifests only"]
fn published_min_max_host_graph_auto_fit() -> Result<()> {
    use crate::shared::{prefix::{PrefixArgs, budget::HostMemory}, token_io::SelectPlacement};
    use clap::Parser;
    use cuteafd_engine::prefix::{FamilyLayout, MarkStore, PageOwners};
    use cuteafd_loader_ernie55_flash::families::ernie55_flash::fit;
    use cuteafd_loader_placement::{placement::OnboardSetting, placement::inventory::GRAPH_GROWTH, serving_capacity::prefill_waves::prefill_shape, serving_capacity::prefill_waves::PrefillOverrides};
    use cuteafd_loader_plan::plan::testing::SimCluster;
    #[derive(Parser)]
    struct Args { #[command(flatten)] prefix: PrefixArgs }
    let input = cuteafd_loader_plan::plan::PlanInput::open_view_with_families(&CheckpointView::select(&path("CUTEAFD_SNAPSHOT")?, CoreView::K8Compact)?, cuteafd_loader_ernie55_flash::FAMILIES)?;
    let cfg = Ernie55FlashConfig::from_hf(&input.checkpoint().config)?;
    let inventory = fit::ExpertInventory::read(input.checkpoint())?;
    let manifest = path("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS")?;
    let memory = HostMemory { total: 256 << 30, available: 256 << 30 };
    let rank0 = fit::Preweight { total: 101_973_491_712, free: 101_286_412_288, modules: 100_663_296 };
    let rank1 = fit::Preweight { total: 101_970_345_984, free: 101_274_877_952, modules: 100_663_296 };
    let cases = [(1, 2, vec![rank1], 128, 1), (1, 2, vec![rank1], 2752, 3),
        (2, 0, vec![rank0, rank1], 128, 1), (2, 0, vec![rank0, rank1], 2048, 1)];
    for (rtx, sparks, samples, unit_rows, waves) in cases {
        // The same charged graph reserve with and without retained host.
        let mut host_off_reserve = None;
        for (host, graphs) in [("0", false), ("auto", false), ("0", true), ("auto", true)] {
            let args = Args::try_parse_from(["test", "--host-cache-bytes", host, "--prefix-partial", "off"])?;
            let mut options = SimCluster::rtx_pro(rtx, sparks).host_gib(256, 256).plan_options();
            let layout = options.layout.as_mut().unwrap();
            layout.rtx_bytes = samples.iter().map(|rank| rank.total).collect();
            layout.spark_rank_bytes = if sparks == 2 { vec![125_805_453_312, 125_844_910_080] } else { vec![] };
            layout.spark_bytes = 0;
            layout.host_cache_bytes = (host == "0").then_some(0);
            layout.decode_graphs = graphs;
            layout.native_mtp_layers = cfg.dspark_stages();
            layout.concurrency = 16;
            layout.context_tokens = 0;
            layout.pool_tokens = None;
            layout.target_pool_tokens = Some(2 << 20);
            layout.onboard = Some(OnboardSetting::Auto);
            layout.workspace_manifest = Some(manifest.clone());
            let mut prefix = args.prefix.clone();
            prefix.resolve_entries(16);
            layout.mimo_prefix_entries = prefix.prefix_cache_entries as u64;
            layout.mimo_prefix_mark_bytes = prefix.prefix_cache_mark_mib as u64 * (1 << 20);
            layout.prefill_rows = unit_rows;
            layout.prefill_lanes = waves;
            let prefill = prefill_shape(sparks, fit::serving_prefill_limits(true, sparks),
                PrefillOverrides { unit_rows: Some(unit_rows), waves: Some(waves), ..Default::default() })?;
            let built = fit::eager_request_from_layout(&cfg, CoreView::K8Compact, layout, sparks, 64, prefill, KvFormats::DEFAULT, cuteafd_loader_placement::placement::AttentionPlacement::Layers);
            let report = input.plan(&options)?;
            let host_on = host != "0";
            // Graphs are admitted at every shape with retained host off or on:
            // the layout keys the working set, not the intake or the host tier.
            let request = super::startup::prepare_eager_request(&cfg, CoreView::K8Compact, built?, 16,
                &mut prefix, SelectPlacement::Device, graphs)?;
            assert!(request.pool.requested.is_none() && request.onboard == Onboard::Auto);
            assert_eq!(request.host_cache_enabled, host_on);
            let header = fit::solve(&cfg, &input, &inventory, &request, Some(&manifest)).map_err(anyhow::Error::msg)?;
            let planned = report.memory_layout.as_ref().context("missing ERNIE planned fit")?;
            assert_eq!(report.runtime, Some(cuteafd_loader_plan::plan::family::RuntimeStatus::Serving));
            assert!(report.fits && report.placement_supported, "{:?}", report.hints);
            assert_eq!(serde_json::to_value(&planned.devices)?, serde_json::to_value(&header.devices)?);
            assert_eq!((planned.pool_tokens, report.onboard_layers), (header.pool_tokens, Some(header.onboarded)));
            assert!(header.pool_tokens >= 2 << 20);
            assert!(header.target_ranks.iter().all(|rank| (rank.cache.marks == 2) == host_on));
            let graph_owners = header.devices.iter().flat_map(|d| &d.items).filter(|i| i.group == GRAPH_GROWTH).count();
            assert_eq!(graph_owners, if graphs { rtx } else { 0 });
            // The same charged graph reserve with and without retained host.
            if graphs && !host_on { host_off_reserve = Some(header.graph_reserve.clone()); }
            if graphs && host_on { assert_eq!(Some(&header.graph_reserve), host_off_reserve.as_ref()); }
            let measured = fit::solve(&cfg, &input, &inventory, &request.clone().record_preweight(samples.clone())?,
                Some(&manifest)).map_err(anyhow::Error::msg)?;
            assert!(measured.devices.iter().all(|d| d.used_bytes() <= d.capacity_bytes));
            assert_eq!(measured.host_geometry, header.host_geometry);
            let family = FamilyLayout { open_page: cuteafd_core::prefix::OpenPageRows::NoBmsPages, page_rows: header.host_geometry.unit_rows as usize,
                pages: usize::try_from(header.pool_tokens / UNIT_TOKENS)?,
                page_bytes: header.host_geometry.page_bytes as usize, mark_bytes: header.host_geometry.mark_bytes as usize,
                draft_bytes: header.host_geometry.draft_bytes as usize, draft_page_bytes: 0,
                rule: cuteafd_core::prefix::ReuseRule::EXACT, mark_store: MarkStore::Arena, page_owners: PageOwners::Uniform };
            let runtime = prefix.resolve_host_config_with(family, usize::try_from(header.served_context)?, 16, || Ok(memory))?;
            assert_eq!(runtime.as_ref().map_or(0, |config| config.bytes), report.host_budget_bytes);
            assert_eq!(runtime.is_some(), host_on);
            println!("{}", json!({"rtx":rtx,"sparks":sparks,"unit_rows":unit_rows,"waves":waves,
                "host":host,"graphs":graphs,"pool_tokens":header.pool_tokens,"measured_pool_tokens":measured.pool_tokens,
                "onboarded":header.onboarded,"marks":request.prefix_mark_slots,
                "host_quota":report.host_budget_bytes,"graph_reserve":header.graph_reserve,
                "planner_equals_scheduler":true,"projection_only":true}));
        }
    }
    Ok(())
}
