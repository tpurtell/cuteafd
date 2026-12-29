//! OpenAI-compatible API over the MiMo V2 engine via `shared::qwen::scheduler`:
//! continuous batching with unit-pipelined prefill, packed prefill, BMS full
//! pages, DFlash2 / native MTP speculation, vision + audio media, xgrammar
//! constraints, and exact/partial prefix caching (`super::prefix::MimoPrefix`).
use super::open;
use super::scheduler::MimoBackend;
use crate::shared::console;
use crate::shared::prefill_share::DecodeShareArgs;
pub use crate::shared::prefix::{PrefixArgs, Toggle};
use crate::shared::qwen::scheduler;
use anyhow::{Context, Result};
use cuteafd_api::openai::chat::qwen4::QwenEncoding;
use cuteafd_api::openai::{ModelEncoding, ModelProfile, NativeRequest};
use cuteafd_engine::media::{EmbeddingCache, MediaAdmission};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::mpsc;

#[derive(Debug, clap::Args)]
pub struct ServeArgs {
    #[command(flatten)]
    pub engine: super::EngineArgs,
    #[arg(long, default_value = "0.0.0.0:8000")]
    pub listen: String,
    /// Sequences decoding at once (each holds an SWA ring).
    #[arg(long)]
    pub max_sequences: Option<usize>,
    /// Bounded pending API requests (defaults to concurrency).
    #[arg(long, env = "CUTEAFD_HTTP_QUEUE_DEPTH")]
    pub http_queue_depth: Option<usize>,
    /// Time a caller waits for a pending-queue permit.
    #[arg(long, env = "CUTEAFD_HTTP_QUEUE_WAIT_MS", default_value_t = 25_000)]
    pub http_queue_wait_ms: u64,
    // Retired experimental #403 knobs; fail closed in `run_serve` if set.
    /// Retired: target seconds per long prefill chunk (use `--decode-share`).
    #[arg(long, env = "CUTEAFD_MIMO_PREFILL_CHUNK_S")]
    pub prefill_chunk_s: Option<f64>,
    /// Retired: snapshot coalescing is built into `shared::qwen::scheduler`.
    #[arg(long, env = "CUTEAFD_MIMO_SNAPSHOT_WAIT", default_value_t = false)]
    pub mimo_snapshot_wait: bool,
    /// Public model id; defaults to the snapshot's Hugging Face id.
    #[arg(long)]
    pub model_id: Option<String>,
    /// With --draft: verify this many DFlash drafts per sequence every step
    /// instead of the adaptive plan.
    #[command(flatten)]
    pub draft_length: crate::shared::draft::length::DraftLength,
    #[command(flatten)]
    pub decode_share: DecodeShareArgs,
    #[command(flatten)]
    pub prefix: PrefixArgs,
    #[command(flatten)]
    pub loop_abort: crate::shared::loop_abort::LoopAbortArgs,
    #[command(flatten)]
    pub console: console::ConsoleArgs,
    #[command(flatten)]
    pub api: crate::shared::api::ApiArgs,
    /// Resolved global vision policy, assigned before dispatch.
    #[arg(skip = cuteafd_loader_plan::plan::MediaMode::Off)]
    pub vision: cuteafd_loader_plan::plan::MediaMode,
    #[arg(skip = cuteafd_loader_plan::plan::MediaMode::Off)]
    pub audio: cuteafd_loader_plan::plan::MediaMode,
    /// Host embedding-cache quota; default min(8 GiB, 5% RAM).
    #[arg(long, value_parser = crate::shared::prefix::parse_bytes)]
    pub media_cache_bytes: Option<u64>,
    /// Admitted resident Spark encoder endpoints, in replica order.
    #[arg(long)]
    pub vision_peers: Option<String>,
    /// Shared planner admission hash (required with --vision-peers).
    #[arg(long, requires = "vision_peers")]
    pub encoder_plan_hash: Option<String>,
    /// Snapshot revision used in the encoder handshake.
    #[arg(long, requires = "vision_peers")]
    pub encoder_revision: Option<String>,
    /// Independently admitted audio tower endpoints.
    #[arg(long)]
    pub audio_peers: Option<String>,
    #[arg(long, requires = "audio_peers")]
    pub audio_encoder_plan_hash: Option<String>,
    #[arg(long, requires = "audio_peers")]
    pub audio_encoder_revision: Option<String>,
    /// Exact SM121 backend/export identity reported by the reserved worker.
    #[arg(long, requires = "audio_peers")]
    pub audio_encoder_backend: Option<String>,
}

pub(super) fn resolve_serving_capacity(engine_args: &mut super::EngineArgs, max_sequences: usize, prefix_draft: bool)
    -> Result<()> {
    engine_args.rings = cuteafd_core::concurrency::request_slots(max_sequences as u64, engine_args.rings as u64) as usize;
    engine_args.draft_sequences = engine_args.draft_sequences.max(max_sequences);
    engine_args.draft_context_slots = Some(serving_context_slots(
        engine_args.draft_sequences, engine_args.rings, engine_args.draft_context_slots, prefix_draft));
    for (name, value) in [("max-sequences", max_sequences), ("rings", engine_args.rings),
        ("draft-sequences", engine_args.draft_sequences)] {
        cuteafd_bench::context::set_resolved(name, &value.to_string());
    }
    if let Some(slots) = engine_args.draft_context_slots {
        cuteafd_bench::context::set_resolved("draft-context-slots", &slots.to_string());
    }
    // The logical decode budget, resolved once the rings (the boot concurrency) are known.
    cuteafd_bench::context::set_resolved("decode-rows", &engine_args.decode_budget()?.to_string());
    Ok(())
}

pub async fn run_serve(mut args: ServeArgs, loading: crate::shared::api::LoadingListener) -> Result<()> {
    super::validate_bms_decode_rows(args.engine.kv_cache, args.engine.decode_rows.as_option())?;
    anyhow::ensure!(
        args.prefill_chunk_s.is_none(),
        "--prefill-chunk-s was retired when mimo_v2 migrated to shared::qwen::scheduler (#1591); use --decode-share"
    );
    anyhow::ensure!(
        !args.mimo_snapshot_wait,
        "--mimo-snapshot-wait was retired when mimo_v2 migrated to shared::qwen::scheduler (#1591); shared-start follower coalescing is built in"
    );
    cuteafd_bench::context::set_resolved("prefill-scoring", "streamed");
    args.draft_length.report_inactive(args.engine.draft.is_some() || args.engine.mtp > 0);
    let max_sequences = crate::shared::memory::budget::serving_concurrency(
        args.max_sequences, &args.engine.native_lib, args.engine.device)?;
    cuteafd_core::concurrency::validate("mimo_v2", max_sequences as u64)?;
    args.prefix.resolve_entries(max_sequences);
    let api = args.api.load()?;
    let snapshot: PathBuf = args.engine.snapshot.clone();
    // MiMo's template and tool calls follow Qwen3-Coder's XML (`<tool_call>
    // <function=NAME><parameter=KEY>VALUE</parameter>`), its reasoning `<think>`.
    let encoding = QwenEncoding::from_snapshot(&snapshot)?;
    let eos = encoding.tokens().eos.clone();
    let mut profile = ModelProfile::new(
        args.model_id.clone().or_else(|| crate::shared::serve::model_id(&snapshot)).context("model id")?,
        ModelEncoding::Qwen(Arc::new(encoding)),
    );
    profile.expert_usage = args.engine.expert_usage_reader.clone();
    let depth = serving_queue_depth(args.http_queue_depth, max_sequences);
    anyhow::ensure!(depth > 0, "--http-queue-depth must be positive");
    let (queue, receive) = mpsc::channel::<NativeRequest>(depth);
    let stats = Arc::new(Mutex::new(serde_json::Value::Null));
    let (ready_tx, ready_rx) = tokio::sync::oneshot::channel();
    let mut engine_args = args.engine.clone();
    resolve_serving_capacity(&mut engine_args, max_sequences, args.prefix.mimo_prefix_draft)?;
    let (worker_stats, draft_length, decode_share) = (stats.clone(), args.draft_length, args.decode_share);
    let prefix = args.prefix.clone();
    let layout = console_layout(&args, &profile.id, max_sequences, 0);
    let vision = args.vision;
    let audio = args.audio;
    let remote = super::media::RemoteVision::from_args(&args)?;
    let remote_audio = super::media::RemoteAudio::from_args(&args)?;
    let media_cache_bytes = args.media_cache_bytes;
    let worker = tokio::task::spawn_blocking(move || {
        serve_worker(
            engine_args, receive, ready_tx, worker_stats, max_sequences, draft_length, eos,
            decode_share, prefix, vision, audio, media_cache_bytes, remote, remote_audio,
            layout, args.console.console_text, args.loop_abort.config(),
        )
    });
    let (max_context, media, hub) = ready_rx.await.context("engine failed before it was ready")??;
    let limits = args.prefix.reserve.limits(max_context)?;
    if let Some((preparer, audio_preparer, health, audio_health)) = media {
        if let Some(preparer) = preparer {
            profile = profile.with_loaded_vision(preparer);
            profile.vision_health = health.clone();
        }
        if let Some(preparer) = audio_preparer {
            profile = profile.with_loaded_audio(preparer, audio_health.context("audio owner health")?);
        }
    }
    cuteafd_bench::context::phase("engine loaded");
    let router = cuteafd_api::openai::router_for_model(
        queue, limits, stats, Duration::from_millis(args.http_queue_wait_ms),
        hub.clone(), api.serve(profile.clone(), &snapshot)?,
    );
    let listener = loading.ready().await;
    cuteafd_bench::ready(&listener);
    // The ready ledger (placement gate): one report at readiness, before any request captures
    // lazy graphs or loads more code.
    crate::shared::memory_report::log("ready");
    tracing::info!(listen = %args.listen, model = %profile.id, "MiMo V2 API is ready");
    let mut worker = Some(worker);
    tokio::select! {
        served = crate::shared::api::serve_http(listener, api.app(router, hub), "mimo_v2") => served?,
        _ = crate::shared::api::watch_scheduler(&mut worker) => unreachable!(),
    }
    crate::shared::api::finish_scheduler(&mut worker, "mimo_v2").await?;
    Ok(())
}

/// What the live console shows for MiMo V2 (Flash and V2.6 Pro).
fn console_layout(args: &ServeArgs, model: &str, max_sequences: usize, native: usize) -> console::Layout {
    use console::{Color::*, StepGroup};
    let mut layout = console::Layout::new("mimo_v2", model.into(), args.engine.snapshot.clone());
    let sparks = args.engine.peers.as_deref().map_or(0, |peers| peers.split(',').count());
    layout.hardware = console::hardware(
        1 + usize::from(args.engine.split_device.is_some()),
        sparks,
        args.engine.local_experts,
    );
    layout.split = args.engine.split_device.map(|_| "head split".into());
    layout.concurrency = max_sequences;
    let policy = args.draft_length.label(native);
    let drafter = if args.engine.draft.is_some() { Some("DFlash") } else if args.engine.mtp > 0 { Some("MTP") } else { None };
    layout.speculator = drafter.map(|name| console::Speculator {
        name: name.into(), positions: native, policy,
    });
    layout.steps = vec![
        StepGroup::new("Decode step", "host clock", &[
            ("round.cycle", "step", Target),
            ("draft", "draft plan + DFlash / MTP / copy", Accepted),
            ("verify", "verify pass + token selection", Target),
            ("emit", "accept + stream", Ink),
            ("commit", "commit kept rows + drafter context", Accepted),
        ]),
        StepGroup::new("Verify pass", "host clock, engine phases", &[
            ("gpu", "GPU until expert exchanges", Rtx),
            ("experts", "expert exchanges", Spark),
        ]),
        StepGroup::layers(),
        StepGroup::admission(false),
    ];
    layout.layers = Some(console::Layers::host_clock());
    layout
}

type VisionReady = Option<(
    Option<Arc<cuteafd_api::openai::media::MediaPreparer>>,
    Option<Arc<cuteafd_api::openai::media::audio::AudioPreparer>>,
    Option<Arc<std::sync::atomic::AtomicBool>>,
    Option<Arc<std::sync::atomic::AtomicBool>>,
)>;

#[allow(clippy::too_many_arguments)]
fn serve_worker(
    mut args: super::EngineArgs,
    mut receive: mpsc::Receiver<NativeRequest>,
    ready: tokio::sync::oneshot::Sender<Result<(usize, VisionReady, Arc<cuteafd_api::openai::ConsoleHub>)>>,
    stats: Arc<Mutex<serde_json::Value>>,
    max_sequences: usize,
    draft_length: crate::shared::draft::length::DraftLength,
    eos: Vec<u32>,
    decode_share: DecodeShareArgs,
    prefix: PrefixArgs,
    vision: cuteafd_loader_plan::plan::MediaMode,
    audio: cuteafd_loader_plan::plan::MediaMode,
    media_cache_bytes: Option<u64>,
    remote: Option<super::media::RemoteVision>,
    remote_audio: Option<super::media::RemoteAudio>,
    mut layout: console::Layout,
    console_text: bool,
    loop_abort: crate::shared::loop_abort::LoopAbortConfig,
) -> Result<()> {
    let opened = match open(&args) {
        Ok(opened) => opened,
        Err(error) => {
            let _ = ready.send(Err(anyhow::anyhow!("{error:#}")));
            return Ok(());
        }
    };
    let (mut vision, prefix) = match super::media::ReadyVision::load(
        &args, &opened.library, vision, audio, &prefix, media_cache_bytes, remote, remote_audio,
    ) {
        Ok(vision) => vision,
        Err(error) => {
            let _ = ready.send(Err(error));
            return Ok(());
        }
    };
    args.planner_media_weights = vision.as_ref().and_then(|vision| vision.weights);
    let media_push = vision.as_mut().map(|v| std::mem::take(&mut v.push)).unwrap_or_default();
    let preparer = vision.as_ref().and_then(|vision| vision.preparer.clone());
    let audio_preparer = vision.as_ref().and_then(|vision| vision.audio_preparer.clone());
    let (encoder, bytes) = vision.map_or((super::media::Encoder::Off, 0), |vision| {
        (vision.encoder, vision.cache_bytes)
    });
    let health = encoder.health_handle_for(false);
    let audio_health = encoder.health_handle_for(true);
    let mut media = MediaAdmission::new(EmbeddingCache::new(bytes), encoder, 16);
    let mut ready = Some(ready);
    let result = opened.with_engine_reserved_media(
        &args,
        Some((&prefix, max_sequences)),
        media_push.records(),
        cuteafd_loader_mimo_v2::families::mimo_v2::MimoPrefillOutput::LastRow,
        |engine, host_config| {
            layout.speculator = engine.drafter.as_ref().map(|draft| ("DFlash", draft.cfg.drafts()))
                .or_else(|| engine.mtp.as_ref().map(|mtp| ("MTP", mtp.stages.len())))
                .map(|(name, native)| console::Speculator {
                    name: name.into(), positions: native, policy: draft_length.label(native),
                });
            let mut hub = Some(console::hub(console_text, || Ok(layout)));
            media_push.commit()?;
            anyhow::ensure!(engine.weights.layers.len() == engine.cfg.layers, "serve-mimo needs every layer");
            anyhow::ensure!(engine.has_experts(), "serve-mimo needs --peers (or --local-experts) for the routed experts");
            let spark = args.peers.is_some() && !args.local_experts;
            console::layer_classes(
                engine.weights.layers.iter().map(|l| console::layer_class(l.dense, spark)).collect(),
            );
            // Best-effort prewarm of the selected checkpoint/layout row shapes.
            // Serving misses capture within the same reserve or run eagerly.
            let started = std::time::Instant::now();
            // The startup graph ladder spans the boot capacity, whatever the budget.
            let graphs = engine.capture_decode_graphs(engine.decode_rows())?;
            if graphs > 0 {
                tracing::info!(
                    graphs,
                    rows = engine.decode_rows(),
                    elapsed_ms = started.elapsed().as_millis() as u64,
                    "MiMo decode graphs captured"
                );
            }
            engine.check_tp2_routers()?;
            anyhow::ensure!(preparer.is_none() || media.encoder().available_for(false), "vision encoder unavailable before readiness");
            anyhow::ensure!(audio_preparer.is_none() || media.encoder().available_for(true), "audio encoder unavailable before readiness");
            if let Some(drafter) = &engine.drafter {
                drafter.prepare_workspace()?;
            }
            let drafts = if let Some(drafter) = &engine.drafter {
                scheduler::Drafts::Neural { depth: drafter.cfg.drafts() }
            } else if let Some(mtp) = &engine.mtp {
                scheduler::Drafts::Neural { depth: mtp.stages.len() }
            } else {
                scheduler::Drafts::None
            };
            let backend = MimoBackend::new(engine, &opened.checkpoint.config, host_config, prefix.mimo_prefix_draft);
            crate::shared::qwen::scheduler::schedule(
                &backend,
                &args.snapshot,
                &mut receive,
                &stats,
                max_sequences,
                drafts,
                draft_length,
                eos,
                decode_share,
                &prefix,
                loop_abort,
                args.token_io.token_select,
                &mut media,
                preparer.as_deref(),
                crate::shared::gpu_turn::primary_process_gpu_turn(args.split_device.is_some()),
                || {
                    if let Some(ready) = ready.take() {
                        let _ = ready.send(Ok((
                            engine.max_context,
                            (preparer.is_some() || audio_preparer.is_some()).then(|| {
                                (preparer.clone(), audio_preparer.clone(), health.clone(), audio_health.clone())
                            }),
                            hub.take().expect("console hub"),
                        )));
                    }
                    Ok(())
                },
            )
        },
    );
    crate::shared::serve::forward_initialization(result, ready.is_some(), "MiMo initialization failed", |error| {
        ready.take().expect("pending readiness").send(Err(error)).map_err(|result| match result {
            Err(error) => error,
            Ok(_) => unreachable!("sent an error"),
        })
    })
}

pub(super) fn serving_queue_depth(explicit: Option<usize>, concurrency: usize) -> usize {
    let depth = explicit.unwrap_or(cuteafd_core::concurrency::queue_depth(concurrency as u64) as usize);
    cuteafd_bench::context::set_resolved("http-queue-depth", &depth.to_string());
    depth
}

fn serving_context_slots(sequences: usize, rings: usize, explicit: Option<usize>, warm: bool) -> usize {
    if warm { explicit.unwrap_or(sequences).max(sequences).max(rings) }
    else { explicit.unwrap_or(sequences).max(rings) }
}

#[cfg(test)]
pub(super) use super::scheduler::prefix_cache;

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct Cli {
        #[command(flatten)]
        serve: ServeArgs,
    }

    #[test]
    fn admission_and_shared_scheduler_publish_reconciliation() {
        let admission = include_str!("admission.rs");
        let registered = admission.split_once("reserve::log_plan(&admitted.solved, \"mimo_v2\")").unwrap().1
            .split_once("MiMo shared admission solve").unwrap().0;
        assert!(registered.contains("memory_ledger::fault::set_inputs"));
        for field in ["memory_reconciliation_provenance", "family", "source_commit", "native_sha256",
            "programs_sha256", "layout", "devices", "spark_world", "onboard_layers", "prefill"] {
            assert!(registered.contains(&format!("\"{field}\"")), "missing provenance {field}");
        }
        let api = crate::shared::source_paths::read_shared_source("api.rs");
        assert!(api.contains("profile.stats_diagnostics = Some(collect_stats)"));
        let collect = api.split_once("fn collect_stats(").unwrap().1.split_once("\n}").unwrap().0;
        assert!(collect.contains("crate::shared::probe::graph_capture_stats(stats)"));
    }

    #[test]
    fn port_knobs_default_off_and_retired_knobs_fail_closed() {
        let default = Cli::parse_from(["serve", "--snapshot", "/model", "--native-lib", "/lib"]);
        let args = default.serve;
        assert_eq!(args.max_sequences, None);
        assert_eq!(args.http_queue_depth, None);
        assert_eq!(args.http_queue_wait_ms, 25_000);
        assert!(!args.prefix.mimo_prefix_draft && !args.mimo_snapshot_wait);
        assert!(args.prefill_chunk_s.is_none());

        let enabled = Cli::parse_from([
            "serve", "--snapshot", "/model", "--native-lib", "/lib",
            "--max-sequences", "16", "--http-queue-depth", "32", "--http-queue-wait-ms", "1234",
            "--mimo-prefix-draft", "--host-cache-bytes", "0",
        ]);
        assert_eq!((enabled.serve.max_sequences, enabled.serve.http_queue_depth), (Some(16), Some(32)));
        assert_eq!(enabled.serve.prefix.host_cache_bytes, crate::shared::prefix::HostBudget::Bytes(0));
        assert!(enabled.serve.prefix.mimo_prefix_draft);

        let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        for retired in [&["--prefill-chunk-s", "4"][..], &["--mimo-snapshot-wait"][..]] {
            let argv = ["serve", "--snapshot", "/missing/mimo", "--native-lib", "/missing/native.so"]
                .into_iter()
                .chain(retired.iter().copied());
            let parsed = Cli::try_parse_from(argv).unwrap().serve;
            let loading = runtime.block_on(crate::shared::api::LoadingListener::bind("127.0.0.1:0")).unwrap();
            let err = runtime.block_on(run_serve(parsed, loading)).unwrap_err();
            assert!(err.to_string().contains("retired"), "{retired:?}: {err:#}");
        }
    }

    #[test]
    fn flags_off_queue_depth_and_context_slots_match_contract() {
        for sequences in [1, 4, 16, 32, 64] {
            let parsed = Cli::parse_from([
                "serve", "--snapshot", "/model", "--native-lib", "/lib",
                "--max-sequences", &sequences.to_string(),
            ]);
            assert_eq!(
                serving_queue_depth(parsed.serve.http_queue_depth, parsed.serve.max_sequences.unwrap()),
                parsed.serve.max_sequences.unwrap()
            );
        }
        assert_eq!(serving_queue_depth(Some(32), 4), 32);
        assert_eq!(serving_queue_depth(Some(1), 4), 1);
        for sequences in [4, 16, 32] {
            for rings in [4, 16, 32] {
                for explicit in [None, Some(1), Some(20)] {
                    assert_eq!(
                        serving_context_slots(sequences, rings, explicit, false),
                        explicit.unwrap_or(sequences).max(rings)
                    );
                }
            }
        }
        assert_eq!(serving_context_slots(32, 16, Some(1), true), 32);
    }

    #[test]
    fn direct_serve_mimo_refuses_bms_decode_rows_above_64_before_loading() {
        let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        for (rows_str, rows) in [("65", 65usize), ("128", 128usize)] {
            for extra in [
                &["--gqa-kv-cache", "i8:i4mr", "--decode-rows", rows_str][..],
                &["--gqa-kv-cache", "i8:i4mr", "--decode-rows", rows_str, "--max-sequences", "16"],
                &["--gqa-kv-cache", "i8:i4mr", "--decode-rows", rows_str, "--split-device", "1"],
            ] {
                let argv = ["cuteafd", "serve-mimo", "--snapshot", "/missing/mimo", "--native-lib", "/missing/native.so"]
                    .into_iter().chain(extra.iter().copied());
                let crate::cli::Commands::ServeMimo(serve_args) = crate::cli::Cli::try_parse_from(argv).unwrap().command
                    else { unreachable!() };
                let loading = runtime.block_on(crate::shared::api::LoadingListener::bind("127.0.0.1:0")).unwrap();
                let err = runtime.block_on(super::run_serve(serve_args, loading)).unwrap_err();
                assert_eq!(
                    err.downcast_ref::<cuteafd_core::BmsError>(),
                    Some(&cuteafd_core::BmsError::DecodeRows(rows)),
                    "serve-mimo({extra:?}): {err:#}",
                );
            }
        }
    }

    #[test]
    fn p2p_fallback_one_card_still_attaches_process_paired_gpu_turn() {
        use crate::shared::gpu_turn::{
            acquire_sidecar_turn, install_process_paired_turn, primary_process_gpu_turn, GpuTurn, SchedulerMedia,
        };
        let turn = Arc::new(GpuTurn::new());
        let _guard = install_process_paired_turn(Arc::clone(&turn));
        // Even on 1-card P2P fallback (`primary_process_gpu_turn(false) == None`),
        // `shared::qwen::scheduler::schedule` falls back to `process_paired_turn()`.
        assert!(primary_process_gpu_turn(false).is_none());
        let resolved = primary_process_gpu_turn(false)
            .or_else(crate::shared::gpu_turn::process_paired_turn)
            .expect("1-card P2P fallback must still resolve process_paired_turn");
        assert!(Arc::ptr_eq(&resolved, &turn));
        let _media = SchedulerMedia::new(Some(resolved.as_ref())).unwrap();
        assert!(turn.is_scheduler_attached());
        drop(_media);
        assert!(acquire_sidecar_turn(Some(&turn)).is_err());
    }
}
