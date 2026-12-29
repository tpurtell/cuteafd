//! OpenAI-compatible API over GLM 5.3 and Mistral Large 4 via the shared request scheduler
//! (`crate::shared::qwen::scheduler`).
use super::{
    backend::GlmBackend,
    engine::DECODE_ROWS,
    ml4_media, open,
};
use crate::shared::{
    console,
    prefill_share::DecodeShareArgs,
    prefix::PrefixArgs,
    qwen::scheduler,
};
use anyhow::{ensure, Context, Result};
use cuteafd_api::openai::{
    chat::{
        glm5::{GlmEncoding, GlmThinkingOff},
        mistral::MistralEncoding,
    },
    ModelEncoding, ModelProfile, NativeRequest,
};
use cuteafd_engine::media::{EmbeddingCache, MediaAdmission};
use std::{
    path::PathBuf,
    sync::{Arc, Mutex},
    time::Duration,
};
use tokio::sync::{mpsc, oneshot};

#[derive(Debug, clap::Args)]
pub struct ServeArgs {
    #[command(flatten)]
    pub engine: super::EngineArgs,
    #[arg(long, default_value = "0.0.0.0:8000")]
    pub listen: String,
    /// Sequences decoding at once (at most the decode programs' 64 rows).
    #[arg(long)]
    pub max_sequences: Option<usize>,
    /// Bounded pending API requests; defaults to concurrency.
    #[arg(long, env = "CUTEAFD_HTTP_QUEUE_DEPTH", value_parser = clap::value_parser!(u32).range(1..=4096))]
    pub http_queue_depth: Option<u32>,
    /// Time a caller waits for a pending-queue permit.
    #[arg(long, env = "CUTEAFD_HTTP_QUEUE_WAIT_MS", default_value_t = 25_000)]
    pub http_queue_wait_ms: u64,
    /// Public model id; defaults to the snapshot's Hugging Face id.
    #[arg(long)]
    pub model_id: Option<String>,
    /// How a request that turns thinking off renders: empty (strictly off,
    /// an empty think block after the default Max effort) or low (the
    /// template's Low effort, think block open, a short plan as reasoning).
    #[arg(long, env = "CUTEAFD_GLM_THINKING_OFF", default_value = "empty")]
    pub thinking_off: GlmThinkingOff,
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
    /// Resolved global vision policy, assigned before dispatch (Mistral Large 4's tower).
    #[arg(skip = cuteafd_loader_plan::plan::MediaMode::Auto)]
    pub vision: cuteafd_loader_plan::plan::MediaMode,
    /// Host embedding-cache quota; default min(8 GiB, 5% RAM).
    #[arg(long, value_parser = crate::shared::prefix::parse_bytes)]
    pub media_cache_bytes: Option<u64>,
    /// Admitted resident Spark encoder endpoints, in replica order (planner-resolved).
    #[arg(long)]
    pub vision_peers: Option<String>,
    /// Shared planner admission hash (required with --vision-peers).
    #[arg(long, requires = "vision_peers")]
    pub encoder_plan_hash: Option<String>,
    /// Checkpoint revision the Spark encoders identify their tower with.
    #[arg(long, requires = "vision_peers")]
    pub encoder_revision: Option<String>,
}

fn model_id(snapshot: &std::path::Path) -> Option<String> {
    snapshot.ancestors().find_map(|dir| {
        let name = dir.file_name()?.to_str()?.strip_prefix("models--")?;
        let (org, model) = name.split_once("--")?;
        Some(format!("{org}/{model}"))
    })
}

/// The chat contract the checkpoint itself speaks: its tokenizer's control tokens
/// and its own template (Mistral instruct for Mistral Large 4), never the engine variant.
fn chat_encoding(snapshot: &std::path::Path, thinking_off: GlmThinkingOff) -> Result<ModelEncoding> {
    Ok(if MistralEncoding::recognizes(snapshot)? {
        ModelEncoding::Mistral(Arc::new(MistralEncoding::from_snapshot(snapshot)?))
    } else {
        ModelEncoding::Glm(Arc::new(GlmEncoding::from_snapshot(snapshot)?.with_thinking_off(thinking_off)))
    })
}

pub(super) fn resolve_serving_capacity(engine_args: &mut super::EngineArgs, max_sequences: usize) {
    if engine_args.draft_context_slots.is_none() {
        engine_args.draft_context_slots = Some(cuteafd_loader_plan::draft_representation::serving_draft_context_slots(
            engine_args.draft_sequences, max_sequences, None));
    }
    cuteafd_bench::context::set_resolved("max-sequences", &max_sequences.to_string());
    cuteafd_bench::context::set_resolved("draft-fp8", if engine_args.draft.is_some() {
        if engine_args.draft_fp8 == Some(false) { "false" } else { "true" }
    } else { "unused" });
    if let Some(slots) = engine_args.draft_context_slots {
        cuteafd_bench::context::set_resolved("draft-context-slots", &slots.to_string());
    }
}

pub(super) fn resolve_decode_rows(
    family: &str,
    engine_args: &mut super::EngineArgs,
    max_sequences: usize,
    draft_length: Option<usize>,
) -> Result<u32> {
    let verify_rows = cuteafd_loader_plan::plan::resolve_decode_rows(
        family,
        cuteafd_loader_plan::plan::decode_rows::DecodeRowsRequest {
            // BMS pages (#419 stage 1) have no wide-decode writer: an unset value resolves to 64.
            requested: engine_args.decode_rows.as_option().or_else(|| engine_args.mla_kv_cache.is_bms()
                .then_some(DECODE_ROWS as u32)),
            concurrency: max_sequences as u64,
            decode_lanes: 1,
            rtx_gpus: 1 + usize::from(engine_args.split_device.is_some()),
            draft_length: if engine_args.draft.is_some() || engine_args.dspark {
                draft_length.map(|n| n as u32)
            } else {
                Some(0)
            },
        },
    )?;
    engine_args.decode_rows = cuteafd_loader_plan::plan::decode_rows::DecodeRowsSetting::explicit(verify_rows);
    cuteafd_bench::context::set_resolved("decode-rows", &verify_rows.to_string());
    Ok(verify_rows)
}

pub async fn run_serve(mut args: ServeArgs, loading: crate::shared::api::LoadingListener) -> Result<()> {
    args.draft_length.report_inactive(args.engine.dspark || args.engine.draft.is_some());
    let view = args.engine.attention.selected_view.clone().map(Ok)
        .unwrap_or_else(|| args.engine.attention.select(&args.engine.snapshot))?;
    args.engine.attention.validate_view(&view)?;
    let cfg = cuteafd_loader_glm5::families::glm5::GlmDsaConfig::from_hf(&view.config()?)?;
    let record = super::check_records(&args.engine, &cfg)?;
    super::check_view_record_writer(&cfg.clone().with_kv_cache(record), &view)?;
    super::validate_selected_attention(&view, &cfg)?;
    args.engine.attention.selected_view = Some(view);
    let max_sequences = crate::shared::memory::budget::serving_concurrency(
        args.max_sequences, &args.engine.native_lib, args.engine.device)?;
    cuteafd_core::concurrency::validate(cfg.family_id(), max_sequences as u64)?;
    let verify_rows = resolve_decode_rows(cfg.family_id(), &mut args.engine, max_sequences, args.draft_length.draft_length)?;
    // BMS pages stage each request's open page in one of DECODE_ROWS admitted slots.
    ensure!(!record.is_bms() || max_sequences <= DECODE_ROWS,
        "{} MLA_KV_CACHE={record} serves at most {DECODE_ROWS} sequences at once (one open-page staging slot each), \
         not {max_sequences}: lower MAX_SEQUENCES", cfg.family_id());
    ensure!(!record.is_bms() || verify_rows as usize <= DECODE_ROWS,
        "{}", cuteafd_core::BmsError::DecodeRows(verify_rows as usize));
    args.prefix.resolve_entries(max_sequences);
    let api = args.api.load()?;
    let snapshot: PathBuf = args.engine.snapshot.clone();
    let mut profile = ModelProfile::new(
        args.model_id.clone().or_else(|| model_id(&snapshot)).context("model id")?,
        chat_encoding(&snapshot, args.thinking_off)?,
    );
    profile.expert_usage = args.engine.expert_usage_reader.clone();
    let depth = args.http_queue_depth.map_or_else(|| cuteafd_core::concurrency::queue_depth(max_sequences as u64) as usize,
        |depth| depth as usize);
    cuteafd_bench::context::set_resolved("http-queue-depth", &depth.to_string());
    let (queue, receive) = mpsc::channel::<NativeRequest>(depth);
    let stats = Arc::new(Mutex::new(serde_json::Value::Null));
    let (ready_tx, ready_rx) = oneshot::channel();
    let mut engine_args = args.engine.clone();
    resolve_serving_capacity(&mut engine_args, max_sequences);
    let mut engine_args = super::ResolvedEngineArgs::new(&engine_args)?;
    let bms_marks = cuteafd_loader_glm5::placement::families::glm5::bms_mark_segment(&cfg.clone().with_kv_cache(record),
        args.engine.layers.unwrap_or(cfg.layers));
    size_prefix_marks(&mut engine_args, &args.prefix, max_sequences, bms_marks)?;
    let worker_stats = stats.clone();
    let policy = Policy { length: args.draft_length, decode_share: args.decode_share };
    let prefix = args.prefix.clone();
    let layout = console_layout(&args, &profile.id, &cfg, max_sequences, 0);
    let (vision, media_cache_bytes) = (args.vision, args.media_cache_bytes);
    let remote = crate::shared::vision::encoder::RemoteVision::from_parts(args.vision, args.vision_peers.as_deref(),
        args.encoder_plan_hash.as_deref(), args.encoder_revision.as_deref())?;
    let worker = tokio::task::spawn_blocking(move || {
        let mut ready = Some(ready_tx);
        let result = serve_worker(engine_args, receive, &mut ready, &worker_stats, max_sequences, policy, prefix,
            vision, media_cache_bytes, remote, layout, args.console.console_text, args.loop_abort.config());
        crate::shared::serve::forward_initialization(result, ready.is_some(), "GLM initialization failed", |error| {
            ready.take().expect("pending readiness").send(Err(error))
                .map_err(|result| result.err().expect("sent an error"))
        })
    });
    let Ready { max_context, media, hub } = ready_rx.await.context("engine failed before it was ready")??;
    if let Some((preparer, health)) = media {
        profile = profile.with_loaded_vision(preparer);
        profile.vision_health = health;
    }
    let limits = args.prefix.reserve.limits(max_context)?;
    cuteafd_bench::context::phase("engine loaded");
    let router = cuteafd_api::openai::router_for_model(queue, limits, stats, Duration::from_millis(args.http_queue_wait_ms),
        hub.clone(), api.serve(profile.clone(), &snapshot)?);
    let listener = loading.ready().await;
    cuteafd_bench::ready(&listener);
    // The ready ledger (placement gate): one report at readiness, before any request captures
    // lazy graphs or loads more code.
    crate::shared::memory_report::log("ready");
    tracing::info!(listen = %args.listen, model = %profile.id, "GLM API is ready");
    let mut worker = Some(worker);
    tokio::select! {
        served = crate::shared::api::serve_http(listener, api.app(router, hub), "glm5") => served?,
        _ = crate::shared::api::watch_scheduler(&mut worker) => unreachable!(),
    }
    crate::shared::api::finish_scheduler(&mut worker, "glm5").await?;
    Ok(())
}

/// The prefix mark slots admission charges and the cache uses: one mark holds a window-ring
/// drafter's (`--dspark`) draft windows and, on BMS pages, `bms`, one request slot's open-page
/// staging (#419). No slots without retained snapshots or anything to mark.
fn size_prefix_marks(resolved: &mut super::ResolvedEngineArgs, prefix: &PrefixArgs,
    max_sequences: usize, bms: Option<cuteafd_core::BmsMarkSegment>) -> Result<()> {
    let args = &mut resolved.args;
    if prefix.prefix_cache_entries == 0 { return Ok(()); }
    // Marks and engine admission consume the same concrete context, never the auto sentinel.
    let draft = if args.dspark {
        let cache_format = cuteafd_core::MlaKvLayout::ml4_draft(Some(args.draft_kv_cache))?;
        let layout = cuteafd_loader_glm5::placement::families::glm5::ml4_draft_layout(&args.snapshot,
            args.draft_context_slots.unwrap_or(20), args.draft_sequences, args.max_context, 1, cache_format)?;
        layout.prefix_mark_bytes()?
    } else { 0 };
    let mark_bytes = draft + bms.map_or(0, |segment| segment.bytes());
    if mark_bytes == 0 { return Ok(()); }
    let host_total = cuteafd_loader_io::formats::mapped_preload::host_memory_before_process()
        .map_or(u64::MAX, |(total, _)| total);
    let host_geom = cuteafd_core::prefix::HostCacheGeometry {
        unit_rows: 64,
        page_bytes: 1,
        mark_bytes: mark_bytes as u64,
        draft_bytes: 0,
        draft_page_bytes: 0,
    };
    let mut rule = prefix.mark_rule_for_host(max_sequences, host_geom, host_total);
    let attention = cuteafd_loader_placement::placement::attention::parse(&args.attention_placement)
        .map_err(anyhow::Error::msg)?.unwrap_or(cuteafd_loader_placement::placement::AttentionPlacement::Context);
    rule.host = cuteafd_loader_glm5::families::glm5::host_prefix_enabled(
        if args.split_device.is_some() { 2 } else { 1 }, attention, rule.host, rule.entries as u64);
    args.prefix_mark_slots = rule.slots(mark_bytes);
    Ok(())
}

/// What the live console shows for GLM 5.3 / Mistral Large 4.
fn console_layout(args: &ServeArgs, model: &str, cfg: &cuteafd_loader_glm5::families::glm5::GlmDsaConfig, max_sequences: usize, native: usize) -> console::Layout {
    use console::{Color::*, StepGroup};
    let mut layout = console::Layout::new("glm5", model.into(), args.engine.snapshot.clone());
    let sparks = args.engine.peers.as_deref().map_or(0, |peers| peers.split(',').count());
    layout.hardware = console::hardware(1 + usize::from(args.engine.split_device.is_some()), sparks, false);
    layout.split = args.engine.split_device.map(|_| {
        let requested = cuteafd_loader_placement::placement::attention::parse(&args.engine.attention_placement).ok().flatten();
        let resolved = cuteafd_loader_glm5::placement::families::glm5::resolve_attention(cfg, requested, 2)
            .unwrap_or(cuteafd_loader_placement::placement::AttentionPlacement::Context);
        format!("{resolved} split")
    });
    layout.concurrency = max_sequences;
    let policy = args.draft_length.label(native);
    layout.speculator = (args.engine.draft.is_some() || args.engine.dspark).then(|| console::Speculator {
        name: if args.engine.dspark { "dSpark" } else { "DFlash2" }.into(),
        positions: native, policy });
    layout.steps = vec![
        StepGroup::new("Decode step", "host clock", &[
            ("round.cycle", "step", Target),
            ("draft", "DFlash2 draft", Accepted),
            ("verify", "verify pass + token selection", Target),
            ("emit", "accept + stream", Ink),
            ("commit", "drafter context", Accepted),
        ]),
        StepGroup::new("Verify pass", "host clock, engine phases", &[
            ("gpu", "GPU until expert exchanges", Rtx),
            ("experts", "Spark expert exchanges", Spark),
        ]),
        StepGroup::layers(),
        StepGroup::admission(false),
    ];
    layout.layers = Some(console::Layers::host_clock());
    layout
}

/// Neural draft and prefill-sharing settings.
#[derive(Debug, Clone, Copy)]
struct Policy {
    length: crate::shared::draft::length::DraftLength,
    decode_share: DecodeShareArgs,
}

type VisionReady = Option<(Arc<cuteafd_api::openai::media::MediaPreparer>, Option<Arc<std::sync::atomic::AtomicBool>>)>;

/// What the HTTP layer learns from the GLM/ML4 worker once the engine and scheduler are ready.
struct Ready {
    max_context: usize,
    media: VisionReady,
    hub: Arc<cuteafd_api::openai::ConsoleHub>,
}

#[allow(clippy::too_many_arguments)]
fn serve_worker(
    resolved: super::ResolvedEngineArgs,
    mut receive: mpsc::Receiver<NativeRequest>,
    ready: &mut Option<oneshot::Sender<Result<Ready>>>,
    stats: &Mutex<serde_json::Value>,
    max_sequences: usize,
    policy: Policy,
    prefix: PrefixArgs,
    vision: cuteafd_loader_plan::plan::MediaMode,
    media_cache_bytes: Option<u64>,
    remote: Option<crate::shared::vision::encoder::RemoteVision>,
    mut layout: console::Layout,
    console_text: bool,
    loop_abort: crate::shared::loop_abort::LoopAbortConfig,
) -> Result<()> {
    let args = &resolved.args;
    let opened = open(args)?;
    let is_mistral = MistralEncoding::recognizes(&opened.snapshot)?;
    // Retain the early tower allocation receipt for the joint LM recipe.
    let (mut vision, prefix) = ml4_media::ReadyVision::load(args, &opened.library, vision, &prefix, media_cache_bytes, remote)?;
    let media_owner = vision.as_ref().and_then(|v| v.device_owner);
    let media_push = vision.as_mut().map(|v| std::mem::take(&mut v.push)).unwrap_or_default();
    let preparer = vision.as_ref().map(|v| v.preparer.clone());
    let expander = vision.as_ref().map(|v| v.expander);
    let (encoder, bytes) = vision.map_or((ml4_media::Encoder::Off, 0), |v| (v.encoder, v.cache_bytes));
    let health = encoder.health_handle();
    let mut media = MediaAdmission::new(EmbeddingCache::new(bytes), encoder, 16);
    opened.with_resolved_engine_media(
        &resolved,
        media_push.records(),
        Some((&prefix, max_sequences)),
        (media_owner, bytes as u64),
        |engine, transport, runtime| {
            layout.speculator = engine.drafter.as_ref().map(|draft| console::Speculator {
                name: if draft.token_only() { "dSpark" } else { "DFlash2" }.into(),
                positions: draft.cfg.drafts(),
                policy: policy.length.label(draft.cfg.drafts()),
            });
            let mut hub = Some(console::hub(console_text, || Ok(layout)));
            media_push.commit()?;
            ensure!(
                transport.is_some() || engine.skip_routed() || engine.has_local(),
                "serve-glm needs Spark peers, local TP2 or --skip-routed-experts"
            );
            let spark = transport.is_some();
            console::layer_classes(engine.weights.layers.iter().map(|l| console::layer_class(l.dense, spark)).collect());
            ensure!(preparer.is_none() || media.encoder().available(), "vision encoder unavailable before readiness");
            let backend = GlmBackend::new(engine, &opened, transport, runtime, max_sequences, is_mistral, expander)?;
            let drafts = engine.drafter.as_ref().map_or(
                scheduler::Drafts::None,
                |draft| scheduler::Drafts::Neural { depth: draft.cfg.drafts() },
            );
            let eos = engine.cfg.eos_tokens.clone();
            let gpu_turn = crate::shared::gpu_turn::primary_process_gpu_turn(args.split_device.is_some());
            scheduler::schedule(
                &backend,
                &opened.snapshot,
                &mut receive,
                stats,
                max_sequences,
                drafts,
                policy.length,
                eos,
                policy.decode_share,
                &prefix,
                loop_abort,
                args.token_io.token_select,
                &mut media,
                preparer.as_deref(),
                gpu_turn,
                || {
                    engine.require_live()?;
                    crate::shared::memory_report::reconcile::capture("ready");
                    if crate::shared::inventory::startup_probe_enabled() {
                        let census = backend.allocation_census()?;
                        let devices = engine.census_physical_devices()?;
                        opened.startup_probe(&devices, "glm/ready", Some(&census), true)?;
                    }
                    ready
                        .take()
                        .context("GLM is already initialized")?
                        .send(Ok(Ready {
                            max_context: engine.max_context,
                            media: preparer.clone().map(|p| (p, health.clone())),
                            hub: hub.take().expect("console hub"),
                        }))
                        .map_err(|_| anyhow::anyhow!("the API of GLM closed before the engine was ready"))
                },
            )
        },
    )
}

#[cfg(test)]
mod media_tests {
    #[test]
    fn shared_signed_output_limits_are_not_a_family_cap() {
        for maximum in [-1, 0, 32768, 131072] {
            let reserve = crate::shared::kv_reserve::ReserveArgs { max_output_tokens: maximum, ..Default::default() };
            let limits = reserve.limits(262144).unwrap();
            assert_eq!(limits.output(), if maximum <= 0 { 262144 } else { maximum as u32 });
            assert!(reserve.config(262144).is_ok());
        }
    }

    /// Text prompts key and admit exactly as before: no spans, the keyed copy is the tokens, and
    /// the prefix calls are the media forms the text forms already delegate to.
    #[test]
    fn text_prompts_take_the_text_prefix_path() {
        let tokens = vec![3u32, 1, 4, 1, 5];
        let keys = cuteafd_engine::media::MediaKeys::new(&tokens, 10, &[]).unwrap();
        assert_eq!(keys.tokens(), tokens.as_slice());
        let policy = cuteafd_engine::prefix::PointPolicy { gap: 4, boundaries: 1, per_request: 2 };
        assert_eq!(cuteafd_engine::prefix::plan_media_points(0, 5, 2, &[2], 1, 1, policy, &[]),
            cuteafd_engine::prefix::plan_points(0, 5, 2, &[2], 1, 1, policy));
        let engine = include_str!("../../../../cuteafd-engine/src/prefix/cache.rs");
        assert!(engine.contains("self.admit_native(family, tokens, tokens, &[], capacity, sampled, build)"));
        assert!(engine.contains("self.capture_media(family, kind, tokens, &[], placement, after)"));
    }
}

#[cfg(test)]
mod scheduler_delegation_tests {
    #[test]
    fn glm5_delegates_completely_to_shared_qwen_scheduler() {
        let source = include_str!("serve.rs").split("\n#[cfg(test)]").next().unwrap();
        assert!(source.contains("scheduler::schedule("), "serve.rs must delegate to shared::qwen::scheduler::schedule");
        assert!(source.contains("shared::serve::forward_initialization("), "typed startup forwarding preserved");
        assert!(source.contains("primary_process_gpu_turn("), "paired GPU turn forwarded to shared scheduler");
        assert!(source.contains("reconcile::capture(\"ready\")"), "ready reconciliation preserved");
        assert!(!source.contains("fn serve_loop("), "legacy serve_loop must be deleted");
        assert!(!source.contains("async fn decode_round("), "legacy bespoke decode_round must be deleted");
        assert!(!source.contains("struct Prefill<"), "legacy Prefill struct must be deleted");
        assert!(!source.contains("struct Active<"), "legacy Active struct must be deleted");
        assert!(!source.contains("fn publish("), "legacy publish loop must be deleted");
    }

    #[test]
    fn shared_scheduler_preserves_p2p_fallback_gpu_turn_attachment() {
        use crate::shared::gpu_turn::{acquire_sidecar_turn, install_process_paired_turn, GpuTurn, SchedulerMedia};
        let turn = std::sync::Arc::new(GpuTurn::new());
        let _guard = install_process_paired_turn(std::sync::Arc::clone(&turn));
        // Simulates P2P probe fallback to 1 card with vision off: primary_process_gpu_turn(false)
        // is None, and the shared scheduler falls back to process_paired_turn() before building SchedulerMedia.
        let resolved = crate::shared::gpu_turn::primary_process_gpu_turn(false)
            .or_else(crate::shared::gpu_turn::process_paired_turn)
            .expect("1-card P2P fallback must still resolve process_paired_turn");
        assert!(std::sync::Arc::ptr_eq(&resolved, &turn));
        let _media = SchedulerMedia::new(Some(resolved.as_ref())).unwrap();
        assert!(turn.is_scheduler_attached());
        drop(_media);
        assert!(acquire_sidecar_turn(Some(&turn)).is_err());
    }
}

#[cfg(test)]
mod draft_tests {
    use super::*;

    #[test]
    fn streamed_scoring_dispatch_uses_the_checkpoint_engine_without_an_allowlist() {
        let backend = include_str!("backend.rs").split("\n#[cfg(test)]").next().unwrap();
        assert!(backend.contains("fn streamed_prefill_scoring(&self) -> bool { true }"));
        assert!(backend.contains("self.engine.prefill_streamed_scoring("));
        assert!(backend.contains("prefill_rows: self.engine.prefill_capacity()"));
    }

    #[test]
    fn ml4_console_reports_layers_context_and_bundled_dspark() -> Result<()> {
        #[derive(clap::Parser)]
        struct Cli { #[command(flatten)] args: ServeArgs }
        use clap::Parser;
        let dir = tempfile::tempdir()?;
        std::fs::write(dir.path().join("config.json"), include_str!(
            "../../../../cuteafd-loader/src/families/mistral_large4/official-config.json"))?;
        std::fs::write(dir.path().join("params.json"), serde_json::to_vec(&serde_json::json!({
            "mtp": { "n_layers": 3, "depth": 3, "ragged_attention": "2048,2048,2048",
                "target_activation_layers": "1,18,36,54,71", "norm_strategy": "eagle",
                "dspark": { "markov_rank": 512, "head_type": "rnn", "draft_input": "position_specific" } }
        }))?)?;
        let cfg = cuteafd_loader_glm5::families::glm5::GlmDsaConfig::read(dir.path())?;
        for (placement, expected) in [("auto", "context split"), ("layers", "layers split"),
            ("context", "context split"), ("heads", "heads split")] {
            let args = Cli::try_parse_from(["test", "--snapshot", dir.path().to_str().unwrap(),
                "--native-lib", "/unused", "--manifest", "/unused", "--split-device", "1",
                "--attention-placement", placement, "--dspark"])?.args;
            let layout = console_layout(&args, "ml4", &cfg, 16, 3);
            assert_eq!(layout.split.as_deref(), Some(expected));
            let spec = layout.speculator.unwrap();
            assert_eq!(spec.name, "dSpark");
            assert_eq!(spec.positions, 3);
        }
        Ok(())
    }

    #[test]
    fn http_queue_options_default_and_validate_depth() {
        #[derive(clap::Parser)]
        struct Cli { #[command(flatten)] args: ServeArgs }
        use clap::Parser;
        let base = ["test", "--snapshot", "/unused", "--native-lib", "/unused"];
        let default = Cli::try_parse_from(base).unwrap().args;
        assert_eq!((default.http_queue_depth, default.http_queue_wait_ms), (None, 25_000));
        let configured = Cli::try_parse_from(base.into_iter().chain([
            "--http-queue-depth", "32", "--http-queue-wait-ms", "0"])).unwrap().args;
        assert_eq!((configured.http_queue_depth, configured.http_queue_wait_ms), (Some(32), 0));
        for invalid in ["0", "4097"] {
            assert!(Cli::try_parse_from(base.into_iter().chain(["--http-queue-depth", invalid])).is_err());
        }
    }

    #[test]
    fn auto_context_is_resolved_once_before_window_marks_and_engine() -> Result<()> {
        #[derive(clap::Parser)]
        struct Cli { #[command(flatten)] args: ServeArgs }
        use clap::Parser;
        let dir = tempfile::tempdir()?;
        std::fs::write(dir.path().join("config.json"), include_str!(
            "../../../../cuteafd-loader/src/families/mistral_large4/official-config.json"))?;
        std::fs::write(dir.path().join("params.json"), serde_json::json!({"mtp": {
            "n_layers": 3, "depth": 3, "ragged_attention": "2048,2048,2048",
            "target_activation_layers": "1,18,36,54,71", "norm_strategy": "eagle",
            "dspark": {"markov_rank": 512, "head_type": "rnn", "draft_input": "position_specific"}
        }}).to_string())?;
        let manifest = dir.path().join("PROGRAMS.json");
        std::fs::write(&manifest, r#"{"capacities":{"max_context":1048576}}"#)?;
        let mut census = Vec::new();
        for context in [0usize, 1_048_576] {
            let context_arg = if context == 0 { "auto".into() } else { context.to_string() };
            let mut args = Cli::try_parse_from(["test", "--snapshot", dir.path().to_str().unwrap(),
                "--native-lib", "/unused", "--manifest", manifest.to_str().unwrap(),
                "--max-context-tokens", &context_arg, "--dspark", "--max-sequences", "16",
                "--host-cache-bytes", "auto"])?.args;
            args.prefix.resolve_entries(args.max_sequences.unwrap());
            let mut resolved = super::super::ResolvedEngineArgs::new(&args.engine)?;
            assert_eq!(resolved.args.max_context, 1_048_576);
            assert_eq!(matches!(resolved.context.pin, cuteafd_loader_placement::placement::planner::Pin::Auto), context == 0);
            assert_eq!(args.engine.max_context, context, "CLI auto policy must remain intact");
            // Removing the manifest after resolution proves sizing does not resolve it again.
            std::fs::remove_file(&manifest)?;
            size_prefix_marks(&mut resolved, &args.prefix, args.max_sequences.unwrap(), None)?;
            assert!(resolved.args.prefix_mark_slots > 0);
            census.push((resolved.args.max_context, resolved.args.prefix_mark_slots));
            resolved.args.split_device = Some(1);
            resolved.args.attention_placement = "heads".into();
            size_prefix_marks(&mut resolved, &args.prefix, args.max_sequences.unwrap(), None)?;
            let layout = cuteafd_loader_glm5::placement::families::glm5::ml4_draft_layout(&resolved.args.snapshot,
                resolved.args.draft_context_slots.unwrap_or(20), resolved.args.draft_sequences,
                resolved.args.max_context, 1, cuteafd_core::MlaKvLayout::Fp8)?;
            let mut rule = args.prefix.mark_rule(args.max_sequences.unwrap());
            rule.host = false;
            assert_eq!(resolved.args.prefix_mark_slots, rule.slots(
                layout.prefix_mark_bytes()?));
            assert!(resolved.args.prefix_mark_slots > census.last().unwrap().1);

            let pool_context = crate::shared::context::pool_context("glm5", resolved.context, 524_288);
            if context == 0 { assert_eq!(pool_context?, 524_288); }
            else { assert!(pool_context.is_err()); }
            std::fs::write(&manifest, r#"{"capacities":{"max_context":1048576}}"#)?;
        }
        assert_eq!(census[0], census[1]);
        Ok(())
    }

    #[test]
    fn boot_concurrency_resolves_retention_and_names_native_refusals() {
        #[derive(clap::Parser)]
        struct Cli { #[command(flatten)] args: ServeArgs }
        use clap::Parser;
        for c in [1usize, 4, 16, 17, 32, 64, 65] {
            let mut args = Cli::try_parse_from(["test", "--snapshot", "/absent", "--native-lib", "/absent",
                "--max-sequences", &c.to_string()]).unwrap().args;
            let admission = cuteafd_core::concurrency::validate("mistral_large4", args.max_sequences.unwrap() as u64);
            if c > DECODE_ROWS {
                let error = admission.unwrap_err().to_string();
                assert!(error.contains("mistral_large4") && error.contains("decode program capacity 64"));
                continue;
            }
            admission.unwrap();
            args.prefix.resolve_entries(c);
            assert_eq!(args.prefix.prefix_cache_entries, 20.max((5 * c).div_ceil(4)));
            assert_eq!(cuteafd_core::concurrency::state_slots(c as u64), c as u64);
            assert_eq!(cuteafd_core::concurrency::queue_depth(c as u64), c as u64);
        }
        assert_eq!(DECODE_ROWS, cuteafd_loader_glm5::plan::families::mistral_large4::DECODE_ROWS as usize);
    }
}

#[cfg(test)]
mod chat_encoding_tests {
    /// The served checkpoint picks its own chat contract (Mistral Large 4 → Mistral
    /// instruct; GLM 5.3 → GLM), whichever engine variant runs it.
    #[test]
    fn served_checkpoints_select_their_own_chat_encoding_when_present() {
        let hub = std::path::PathBuf::from(std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_HF_HOME")
            .expect("CUTEAFD_DEPLOYMENT_TEST_HF_HOME is required")).join("hub");
        let ml4_dir = tempfile::tempdir().unwrap();
        let controls = [
            (1, "<s>"), (2, "</s>"), (3, "[INST]"), (4, "[/INST]"), (5, "[AVAILABLE_TOOLS]"),
            (6, "[/AVAILABLE_TOOLS]"), (7, "[TOOL_RESULTS]"), (8, "[/TOOL_RESULTS]"), (9, "[TOOL_CALLS]"),
            (17, "[SYSTEM_PROMPT]"), (18, "[/SYSTEM_PROMPT]"), (32, "[ARGS]"),
            (34, "[THINK]"), (35, "[/THINK]"), (36, "[MODEL_SETTINGS]"), (37, "[/MODEL_SETTINGS]"),
        ];
        std::fs::write(ml4_dir.path().join("chat_template.jinja"),
            cuteafd_api::openai::chat::mistral::TEMPLATE_FOR_TESTS).unwrap();
        std::fs::write(ml4_dir.path().join("tokenizer_config.json"),
            serde_json::json!({"bos_token": "<s>", "eos_token": "</s>"}).to_string()).unwrap();
        std::fs::write(ml4_dir.path().join("tokenizer.json"), serde_json::json!({"added_tokens": controls.into_iter()
            .map(|(id, content)| serde_json::json!({"id": id, "content": content, "special": true})).collect::<Vec<_>>()}).to_string()).unwrap();
        for (label, path, mistral) in [
            ("synthetic Mistral-Large-4", ml4_dir.path().to_path_buf(), true),
            ("installed GLM-5.3-EXL3-K4-MC", hub.join("models--wrldsuksgo2mars--GLM-5.3-EXL3-K4-MC/snapshots/2e42b53e61f0f59f664c915fe2424ce9c9fa5f8e"), false),
        ] {
            assert!(path.exists(), "required checkpoint missing: {}", path.display());
            let encoding = super::chat_encoding(&path, Default::default()).unwrap();
            assert_eq!(matches!(encoding, super::ModelEncoding::Mistral(_)), mistral, "{label}");
            assert_eq!(matches!(encoding, super::ModelEncoding::Glm(_)), !mistral, "{label}");
        }
    }
}
