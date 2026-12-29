//! OpenAI-compatible API over the GLM 5.3 Flash engine: continuous batching
//! with one prefill per admitted request and one decode-shaped step for
//! every active sequence. With a DFlash2 drafter (--draft), every step first
//! drafts after each sequence's next token on the GPU and verifies as many
//! drafts as the shared `history` draft policy (`shared::draft::history`) keeps
//! under one row budget; a history copy the kept drafts agree with extends
//! them; copies never stand alone without a drafter.
//!
//! KDA layers advance recurrent state that a rejected draft cannot simply
//! drop, so a step that verifies drafts runs speculatively
//! (`GlmfEngine::verify_spec`: the KDA state stays, each row's replay inputs
//! are recorded) and then commits every sequence's kept rows
//! (`GlmfEngine::commit`), which leaves the state serial steps would have.
//! MLA records past the kept length are rewritten by later steps.
//!
//! Prefix cache (`cuteafd_engine::prefix` over `super::prefix::GlmfPrefix`):
//! admission restores the deepest retained snapshot whose tokens prefix the
//! prompt (shared units, the copied tail unit, the KDA state mark) and
//! prefills only the rest; a whole-prompt hit takes its first token from the
//! retained logits. The prompt is retained in front of its first user message
//! (`PrefixArgs::plan`) and at prompt end (unless it was a whole hit), the
//! conversation at a normal finish (`Turn`; its kept rows are committed to the
//! KDA state first), a prefill whose client left is parked at its last chunk;
//! a decode whose client left is not retained.
//! `prompt_cache_hit_tokens` reports the restored rows; `/v1/stats` carries
//! the cache's counters.
use crate::shared::gpu_turn::SchedulerMedia;
use crate::shared::draft::history::{self, Policy as DraftPolicy, Proposal};
use super::engine::{GlmfEngine, GlmfPlacement, DECODE_ROWS, PAGE_ROWS, WIDE_DECODE_ROWS};
use super::prefix::{GlmfPrefix, PrefixMarks};
use super::packing;
use cuteafd_engine::media::{EmbeddingCache, MediaAdmission, MediaPoll, MediaReady, MediaWaiter, RequestMedia, MediaKeys};
use crate::shared::prefix::HostCopyEngine;
use crate::shared::prefix::{PrefixArgs, Toggle};
use crate::shared::probe;
use crate::shared::console;
use crate::shared::serve::lanes::{self, LaneCommit, LaneLease, LaneSet};
use crate::shared::kv_reserve::{reserved_drafts, Holding, Reserve, Reserving};
use cuteafd_engine::reserve::Lease;
use cuteafd_engine::prefix::{After, PointPlan, PrefixCache, PrefixConfig, PrefixFamily, SnapshotKind};
use crate::shared::speculation::dflash::{ContextRow, Draft, DraftSeq, TAP_ROWS};
use super::Opened;
use crate::shared::token_io::{RowResult, SelectBatch, SelectPlacement, TokenSelector};
use crate::shared::prefill_share::{add_phases, isolated_phases, Chunk, DecodeShareArgs, StepPrompt};
use anyhow::{Context, Result};
use cuteafd_api::openai::chat::glm5::{GlmEncoding, GlmThinkingOff};
use cuteafd_api::openai::{
    first_prefill, InferenceChunk, InferenceFinishReason, ModelEncoding, ModelProfile, NativeFailure, NativeRequest,
    PromptUsage,
};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::mpsc;

#[derive(Debug, clap::Args)]
pub struct ServeArgs {
    #[command(flatten)]
    pub engine: super::EngineArgs,
    #[arg(long, default_value = "0.0.0.0:8000")]
    pub listen: String,
    /// Sequences decoding at once (each holds two KDA state slots).
    #[arg(long)]
    pub max_sequences: Option<usize>,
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
    /// Resolved global vision policy, assigned before dispatch.
    #[arg(skip = cuteafd_loader_plan::plan::MediaMode::Auto)]
    pub vision: cuteafd_loader_plan::plan::MediaMode,
    /// Explicit vendor template source for vision: cached HF id or snapshot directory.
    #[arg(long)]
    pub chat_template_from: Option<String>,
    /// Host embedding-cache quota; default min(8 GiB, 5% RAM).
    #[arg(long, value_parser = crate::shared::prefix::parse_bytes)]
    pub media_cache_bytes: Option<u64>,
    /// Admitted resident Spark encoder endpoints, in replica order.
    #[arg(long)]
    pub vision_peers: Option<String>,
    /// Physical Spark ranks from the solved media roles, in endpoint order.
    #[arg(long, requires = "vision_peers")]
    pub vision_peer_ranks: Option<String>,
    /// Shared planner admission hash (required with --vision-peers).
    #[arg(long, requires = "vision_peers")]
    pub encoder_plan_hash: Option<String>,
    /// Snapshot revision used in the encoder handshake.
    #[arg(long, requires = "vision_peers")]
    pub encoder_revision: Option<String>,
    #[command(flatten)]
    pub console: console::ConsoleArgs,
    #[command(flatten)]
    pub api: crate::shared::api::ApiArgs,
}

/// Per-request upper bound; the policy or final global cap shares the rows.
fn verify_room(verify_rows: usize, sequences: usize) -> usize {
    verify_rows.saturating_sub(sequences)
}

/// Shared neural length policy and packed admission prefill.
#[derive(Debug, Clone, Copy)]
struct Policy {
    length: crate::shared::draft::length::DraftLength,
}

pub use crate::shared::serve::model_id;

/// Automatic vision for a checkpoint that ships a tower but cannot mark images from its own files
/// (`GlmEncoding::vision_template_gap`): text only, with the note to log. An explicit placement, an
/// explicit template source and a checkpoint without a tower are returned as given; serving still
/// refuses an explicit placement its template cannot serve.
pub fn auto_vision(mode: cuteafd_loader_plan::plan::MediaMode, snapshot: &std::path::Path,
    template_from: Option<&str>) -> Result<(cuteafd_loader_plan::plan::MediaMode, Option<String>)> {
    use cuteafd_loader_plan::plan::MediaMode;
    if mode != MediaMode::Auto || template_from.is_some() || super::media::vision_config(mode, snapshot)?.is_none() {
        return Ok((mode, None));
    }
    let view = cuteafd_loader_placement::plan::checkpoint::CheckpointView::select(snapshot,
        cuteafd_loader_placement::plan::checkpoint::CoreView::Original)?;
    auto_vision_view(mode, &view, template_from)
}

pub fn auto_vision_view(mode: cuteafd_loader_plan::plan::MediaMode,
    view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView, template_from: Option<&str>)
    -> Result<(cuteafd_loader_plan::plan::MediaMode, Option<String>)> {
    use cuteafd_loader_plan::plan::MediaMode;
    if mode != MediaMode::Auto || template_from.is_some() || super::media::vision_config_view(mode, view)?.is_none() {
        return Ok((mode, None));
    }
    Ok(match GlmEncoding::vision_template_gap_with_config(view.snapshot(), &view.config()?)? {
        Some(gap) => (MediaMode::Off, Some(format!("VISION=auto serves text only (vision off): {gap}; \
            set CHAT_TEMPLATE_FROM=<HF id or snapshot> to the vendor template to serve images"))),
        None => (mode, None),
    })
}

pub(super) fn resolve_serving_capacity(engine_args: &mut super::EngineArgs, max_sequences: usize) {
    engine_args.slots = cuteafd_core::concurrency::state_slots(max_sequences as u64) as usize;
    (engine_args.draft_context_slots, engine_args.draft_sequences) = draft_capacity(max_sequences,
        engine_args.draft_sequences, engine_args.draft_context_slots);
    cuteafd_bench::context::set_resolved("max-sequences", &max_sequences.to_string());
    cuteafd_bench::context::set_resolved("draft-fp8", if engine_args.draft.is_some() {
        if engine_args.draft_fp8 == Some(false) { "false" } else { "true" }
    } else { "unused" });
    cuteafd_bench::context::set_resolved("slots", &engine_args.slots.to_string());
    cuteafd_bench::context::set_resolved("draft-sequences", &engine_args.draft_sequences.to_string());
    cuteafd_bench::context::set_resolved("draft-context-slots", &engine_args.draft_context_slots.unwrap_or(0).to_string());
}

pub(super) fn resolve_decode_rows(engine_args: &mut super::EngineArgs, max_sequences: usize, draft_length: Option<usize>) -> Result<u32> {
    let verify_rows = cuteafd_loader_plan::plan::resolve_decode_rows(
        "glm5_flash",
        cuteafd_loader_plan::plan::decode_rows::DecodeRowsRequest {
            // BMS pages (#419 stage 1) have no wide-decode writer: an unset value resolves to 64.
            requested: engine_args.decode_rows.as_option().or_else(|| engine_args.mla_kv_cache.is_bms()
                .then_some(super::engine::DECODE_ROWS as u32)),
            concurrency: max_sequences as u64,
            decode_lanes: 1,
            rtx_gpus: 1 + usize::from(engine_args.split_device.is_some()),
            draft_length: if engine_args.draft.is_some() { draft_length.map(|n| n as u32) } else { Some(0) },
        },
    )?;
    engine_args.decode_rows = cuteafd_loader_plan::plan::decode_rows::DecodeRowsSetting::explicit(verify_rows);
    cuteafd_bench::context::set_resolved("decode-rows", &verify_rows.to_string());
    Ok(verify_rows)
}

pub async fn run_serve(mut args: ServeArgs, loading: crate::shared::api::LoadingListener) -> Result<()> {
    args.draft_length.report_inactive(args.engine.draft.is_some());
    let max_sequences = crate::shared::memory::budget::serving_concurrency(
        args.max_sequences, &args.engine.native_lib, args.engine.device)?;
    cuteafd_core::concurrency::validate("glm5_flash", max_sequences as u64)?;
    resolve_decode_rows(&mut args.engine, max_sequences, args.draft_length.draft_length)?;
    args.prefix.resolve_entries(max_sequences as usize);
    let api = args.api.load()?;
    let snapshot: PathBuf = args.engine.snapshot.clone();
    let selected_view = args.engine.attention.selected_view.clone().map(Ok)
        .unwrap_or_else(|| args.engine.attention.select(&snapshot))?;
    args.engine.attention.selected_view = Some(selected_view.clone());
    let encoding = if super::media::vision_config_view(args.vision, &selected_view)?.is_none() {
        GlmEncoding::from_snapshot_with_config(&snapshot, &selected_view.config()?)?
    } else {
        GlmEncoding::from_snapshot_for_vision_with_config(&snapshot, &selected_view.config()?, args.chat_template_from.as_deref(), None)?
    }.with_thinking_off(args.thinking_off);
    if let Some(provenance) = encoding.template_provenance() {
        tracing::info!(chat_template = %serde_json::to_string(provenance)?, "GLM Flash chat template selected");
    }
    let mut profile = ModelProfile::new(
        args.model_id.clone().or_else(|| model_id(&snapshot)).context("model id")?,
        ModelEncoding::Glm(Arc::new(encoding)),
    );
    profile.trace_prefill = true;
    let (queue, receive) = mpsc::channel::<NativeRequest>(cuteafd_core::concurrency::queue_depth(max_sequences as u64) as usize);
    let stats = Arc::new(Mutex::new(serde_json::Value::Null));
    let (ready_tx, ready_rx) = tokio::sync::oneshot::channel();
    let mut engine_args = args.engine.clone();
    resolve_serving_capacity(&mut engine_args, max_sequences);
    let (worker_stats, max_sequences, decode_share) = (stats.clone(), max_sequences, args.decode_share);
    let policy = Policy { length: args.draft_length };
    let prefix = args.prefix.clone();
    let layout = console_layout(&args, &profile.id, max_sequences, None);
    let vision = args.vision;
    let remote = super::media::remote_from_args(&args)?;
    let media_cache_bytes = args.media_cache_bytes;
    let worker = tokio::task::spawn_blocking(move ||
        serve_loop(engine_args, receive, ready_tx, worker_stats, max_sequences, policy, decode_share, prefix, vision,
            media_cache_bytes, remote, layout, args.console.console_text, args.loop_abort.config()));
    let (max_context, media, hub) = ready_rx.await.context("engine failed before it was ready")??;
    let limits = args.prefix.reserve.limits(max_context)?;
    if let Some((preparer, health)) = media {
        profile = profile.with_loaded_vision(preparer);
        profile.vision_health = health;
    }
    cuteafd_bench::context::phase("engine loaded");
    let router = cuteafd_api::openai::router_for_model(queue, limits, stats, Duration::from_secs(25),
        hub.clone(), api.serve(profile.clone(), &snapshot)?);
    let listener = loading.ready().await;
    cuteafd_bench::ready(&listener);
    // The ready ledger (placement gate): one report at readiness, before any request captures
    // lazy graphs or loads more code.
    crate::shared::memory_report::log("ready");
    tracing::info!(listen = %args.listen, model = %profile.id, "GLM 5.3 Flash API is ready");
    let mut worker = Some(worker);
    tokio::select! {
        served = crate::shared::api::serve_http(listener, api.app(router, hub), "glm5_flash") => served?,
        _ = crate::shared::api::watch_scheduler(&mut worker) => unreachable!(),
    }
    crate::shared::api::finish_scheduler(&mut worker, "glm5_flash").await?;
    Ok(())
}

/// What the live console shows for GLM 5.3 Flash.
fn console_layout(args: &ServeArgs, model: &str, max_sequences: usize, speculator: Option<console::Speculator>) -> console::Layout {
    use console::{Color::*, StepGroup};
    let mut layout = console::Layout::new("glm5_flash", model.into(), args.engine.snapshot.clone());
    let sparks = super::peer_count(args.engine.peers.as_deref());
    layout.hardware = console::hardware(1 + usize::from(args.engine.split_device.is_some()), sparks,
        args.engine.local_experts);
    layout.split = args.engine.split_device.map(|_| "head split".into());
    layout.concurrency = max_sequences;
    layout.speculator = speculator;
    layout.steps = vec![
        StepGroup::new("Decode step", "host clock", &[("round.cycle", "step", Target),
            ("draft", "block draft", Accepted), ("plan", "draft plan + copy windows", Ink),
            ("verify", "verify pass + token selection", Target), ("emit", "accept + stream", Ink),
            ("commit", "KDA commit + drafter context", Accepted)]),
        StepGroup::new("Verify pass", "host clock, engine phases", &[
            ("gpu", "GPU until expert exchanges", Rtx), ("experts", "Spark expert exchanges", Spark),
            ("head", "head + logits", Target)]),
        StepGroup::layers(),
        StepGroup::admission(false),
    ];
    layout.layers = Some(console::Layers::host_clock());
    layout
}

type VisionReady = Option<(Arc<cuteafd_api::openai::media::MediaPreparer>, Option<Arc<std::sync::atomic::AtomicBool>>)>;

pub(super) fn open_serving(args: &super::EngineArgs, remote_vision: bool) -> Result<Opened> {
    let target = (args.local_experts || args.peers.is_some()) && args.expert_window.is_none() && !remote_vision;
    super::open_selected(args, target)
}

/// `sparks` hold expert layers.
pub(super) fn fitq2_serving_warning(args: &super::EngineArgs, view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView, sparks: usize)
    -> Result<cuteafd_core::unqualified_work::UnqualifiedWorkWarning> {
    // The engine normalizes a private copy. Use the same activation contract for this launch's identity.
    let mut resolved = args.clone();
    let decode = super::fitq2::runtime::resolve_activations(&mut resolved, view)?.decode;
    Ok(cuteafd_loader_glm5_flash::plan::families::glm5_flash::fitq2::serving_warning(
        view.fitq2().context("missing FITQ manifest")?, 1 + usize::from(args.split_device.is_some()), sparks, resolved.resolved_decode_rows().try_into()?, resolved.fitq_prefill, decode,
    ))
}

/// Emit the structured `[UNQUALIFIED_WORK]` warning for unmeasured `EXPERT_SWAP_BOUNDARY` cells on GLM Flash.
pub(super) fn emit_fitq2_expert_swap_warning(
    args: &super::EngineArgs,
    sparks: usize,
    drafting: bool,
) {
    if let Some(warning) =
        cuteafd_loader_glm5_flash::plan::families::glm5_flash::fitq2::expert_swap_unqualified_warning(
            args.expert_swap_boundary,
            sparks,
            drafting,
        )
    {
        warning.emit();
    }
}

#[allow(clippy::too_many_arguments)]
fn serve_loop(mut args: super::EngineArgs, mut receive: mpsc::Receiver<NativeRequest>,
    ready: tokio::sync::oneshot::Sender<Result<(usize, VisionReady, Arc<cuteafd_api::openai::ConsoleHub>)>>, stats: Arc<Mutex<serde_json::Value>>, max_sequences: usize,
    policy: Policy, decode_share: DecodeShareArgs, prefix: PrefixArgs,
    vision: cuteafd_loader_plan::plan::MediaMode, media_cache_bytes: Option<u64>, remote: Option<super::media::RemoteVision>,
    mut layout: console::Layout, console_text: bool,
    loop_abort: crate::shared::loop_abort::LoopAbortConfig) -> Result<()> {
    args.serving_graph_policy = Some((max_sequences, args.draft.is_some()));
    let lanes = max_sequences;
    // Without entries no mark is taken: pool marks keep no unit back and need no room in the pool.
    let marks = args.prefix_marks.with_entries(prefix.prefix_cache_entries);
    if marks != args.prefix_marks {
        tracing::info!("GLM 5.3 Flash prefix cache off (no entries): no prefix marks, no reserved unit");
        args.prefix_marks = marks;
    }
    cuteafd_bench::context::set_resolved("prefix-marks", match args.prefix_marks { PrefixMarks::Arena => "arena", PrefixMarks::Pool => "pool" });
    let opened = match open_serving(&args, remote.is_some()).and_then(|opened| {
        args.prefix_rings = args.kept_ring_bytes(prefix.keeps_draft())?;
        cuteafd_bench::context::set_resolved("prefix-draft", if args.prefix_rings[0] > 0 { "on" } else { "off" });
        Ok(opened)
    }) {
        Ok(opened) => opened,
        Err(error) => {
            let _ = ready.send(Err(anyhow::anyhow!("{error:#}")));
            return Ok(());
        }
    };
    // Either KV admission reserves the mark arena `prefix_cache` will allocate (none: marks in pool units),
    // counted once the engine's layout is known (`with_engine`).
    args.mark_arena = match args.prefix_marks {
        PrefixMarks::Arena => {
            let host_total = cuteafd_loader_io::formats::mapped_preload::host_memory_before_process()
                .map_or(u64::MAX, |(total, _)| total);
            let index = if args.index_cache == super::engine::IndexCache::Compact
                && !(args.split_device.is_some()
                    && args.attention_placement == "heads")
            {
                cuteafd_loader_placement::serving_capacity::GlmfIndexCache::Compact
            } else {
                cuteafd_loader_placement::serving_capacity::GlmfIndexCache::Keys
            };
            let target_mark = cuteafd_loader_glm5_flash::serving_capacity::glm_flash_budget_mark_bytes(
                &opened.cfg,
                args.layers.unwrap_or(opened.cfg.layers),
                index,
                args.kda_state.bytes() as u64,
            )
            .unwrap_or(0);
            let mark_bytes = args.prefix_rings.iter().try_fold(target_mark, |sum, &rings| sum.checked_add(rings))
                .context("GLM Flash prefix mark overflow")?;
            let host_geom = cuteafd_core::prefix::HostCacheGeometry {
                unit_rows: 256,
                page_bytes: 1,
                mark_bytes,
                draft_bytes: 0,
                draft_page_bytes: 0,
            };
            super::prefix::ArenaMarks::Rule(prefix.mark_rule_for_host(lanes, host_geom, host_total))
        }
        PrefixMarks::Pool => super::prefix::ArenaMarks::None,
    };
    args.serving_spark_peers = remote.as_ref().map_or_else(Vec::new,
        |remote| remote.capacity_peers(args.peers.as_deref()));
    args.serving_encoder = match super::media::ReadyVision::plan(&args, &opened.view, vision, remote.as_ref()) {
        Ok(encoder) => encoder,
        Err(error) => { let _ = ready.send(Err(error)); return Ok(()); }
    };
    let bytes = if args.serving_encoder.is_some() {
        let (total, _) = cuteafd_loader_io::formats::mapped_preload::host_memory_before_process()?;
        usize::try_from(media_cache_bytes.unwrap_or((8 << 30).min(total / 20)))?
    } else { 0 };
    args.serving_prefix = Some(prefix.clone());
    args.serving_media_bytes = bytes as u64;
    let prepared = std::cell::RefCell::new(None);
    let mut ready = Some(ready);
    let result = opened.with_engine_media(&args, |split_device| {
        let vision = super::media::ReadyVision::load(&args, &opened.view, &opened.library, vision, bytes, remote, split_device.is_some())?;
        let records = vision.as_ref().map(|vision| vision.push.records()).unwrap_or_default();
        *prepared.borrow_mut() = vision;
        Ok(records)
    }, |engine| {
        let mut vision = prepared.borrow_mut().take();
        let media_push = vision.as_mut().map(|vision| std::mem::take(&mut vision.push)).unwrap_or_default();
        layout.speculator = engine.drafter.as_ref().map(|draft| console::Speculator {
            name: if matches!(draft, super::dspark::Drafter::Dspark(_)) { "dSpark" } else { "DFlash2" }.into(),
            positions: draft.drafts(), policy: policy.length.label(draft.drafts()) });
        let mut hub = Some(console::hub(console_text, || Ok(layout)));
        media_push.commit()?;
        let preparer = vision.as_ref().map(|vision| vision.preparer.clone());
        let encoder = vision.map_or(super::media::Encoder::Off, |vision| vision.encoder);
        let health = encoder.health_handle();
        let mut media = MediaAdmission::new(EmbeddingCache::new(bytes), encoder, 16);
        {
            cuteafd_bench::context::set_resolved("prefill-scoring", "streamed");
        }
        anyhow::ensure!(engine.weights.layers.len() == engine.cfg.layers, "serve-glmf needs every layer");
        anyhow::ensure!(engine.has_expert_homes(), "serve-glmf needs an admitted home for every routed layer");
        anyhow::ensure!(preparer.is_none() || media.encoder().available(), "vision encoder unavailable before readiness");
        let _capture_session = crate::shared::decode_graph::CaptureWatch::session();
        let spark = matches!(engine.experts(), Some(super::engine::Experts::Spark { .. }));
        if opened.view.fitq2().is_some() {
            let sparks = if spark { super::peer_count(args.peers.as_deref()) } else { 0 };
            fitq2_serving_warning(&args, &opened.view, sparks)?.emit();
            emit_fitq2_expert_swap_warning(&args, sparks, engine.drafter.is_some());
            if let Some(warning) = cuteafd_core::tp_units::fitq_unqualified_spark_world_warning(
                "glm5_flash",
                cuteafd_core::ExpertGeometry::GLM5_FLASH.intermediate as usize,
                sparks,
            ) {
                warning.emit();
            }
        }
        console::layer_classes(engine.weights.layers.iter().map(|l| console::layer_class(l.dense, spark)).collect());
        schedule(engine, &opened, &args.snapshot, &mut receive, &stats, lanes, policy, decode_share, &prefix,
            loop_abort, (args.prefix_marks, args.mark_arena), args.token_io.token_select, &mut media, preparer.as_deref(),
            || {
                // Ready once the prefix cache and the token selector exist; the API task logs the
                // ready ledger (every start-up allocation) once it binds.
                if let Some(ready) = ready.take() {
                    let _ = ready.send(Ok((engine.max_context, preparer.clone().map(|p| (p, health.clone())), hub.take().expect("console hub"))));
                }
            })
    });
    crate::shared::serve::forward_initialization(result, ready.is_some(), "GLM Flash initialization failed", |error| {
        ready.take().expect("pending readiness").send(Err(error)).map_err(|result| match result { Err(error) => error, Ok(_) => unreachable!("sent an error") })
    })
}

/// An admitted prompt waiting for its remaining prefill chunks.
struct Prefill<'a> {
    job: NativeRequest,
    constraint: Option<crate::shared::constraints::State<'a>>,
    tokens: Vec<u32>,
    keys: MediaKeys,
    media: RequestMedia,
    /// Prompt tokens prefilled so far (from the prefix cache's restore point).
    done: usize,
    /// Rows restored from the prefix cache.
    resume: usize,
    /// Chunk ends and intermediate snapshot points (`cuteafd_engine::prefix::plan_points`).
    plan: PointPlan,
    /// Chunks prefilled so far.
    chunks: usize,
    /// The client left mid-prefill: its prefilled rows are parked as a prompt snapshot.
    cancelled: bool,
    placement: GlmfPlacement,
    capacity: usize,
    lease: Lease,
    slot: Option<usize>,
    /// A whole-prompt prefix hit's retained logits (its first token is selected from them).
    logits: Option<Vec<f32>>,
    /// The first generated token, selected right after the last chunk, and
    /// that row's logits when a prompt snapshot will keep them.
    first: Option<u32>,
    prompt_row: Option<Vec<f32>>,
    started: Instant,
    /// Seconds in this prompt's chunks, and their engine phases (a packed pass's split among its
    /// prompts by their rows, as their own passes' would compare).
    busy: f64,
    phases: [f64; 3],
    /// Chunks prefilled in packed passes (`--prefill-packing`).
    packed: usize,
    ticket: console::Ticket,
}

struct Active<'a> {
    job: NativeRequest,
    /// Prompt and generated tokens, for copy-window drafts.
    history: Vec<u32>,
    keys: MediaKeys,
    _media: RequestMedia,
    /// DFlash2 ring slot (None without a drafter slot).
    slot: Option<usize>,
    /// Hash of `history` (identical sequences share it).
    digest: u64,
    /// Steps, proposals verified/accepted, and actual neural forward calls.
    counts: [usize; 4],
    constraint: Option<crate::shared::constraints::State<'a>>,
    placement: GlmfPlacement,
    /// First position the DFlash2 drafter's context holds for this sequence: that of the
    /// snapshot it goes on from, or the restore point, where the drafter starts cold.
    draft_from: usize,
    /// The logit row that produced the last token, once the request finished
    /// normally (EOS or max_tokens with the client still there): what follows
    /// its `Turn` snapshot.
    turn: Option<Vec<f32>>,
    capacity: usize,
    lease: Lease,
    next: u32,
    decoder: cuteafd_loader_io::StreamingTokenDecoder,
    generated: usize,
    buffered: usize,
    started: Instant,
    ticket: console::Ticket,
    /// Loop abort: the per-request guard, built at admission from the live knobs.
    loop_abort: crate::shared::loop_abort::LoopAbort,
    /// The last emitted token tripped the loop guard (suppresses turn retention).
    looped: bool,
}

/// Commits a selected token to the request's grammar.
fn take(constraint: Option<&mut crate::shared::constraints::State<'_>>, selected: &RowResult) -> Result<u32> {
    let token = selected.as_ref().map_err(|e| anyhow::anyhow!("sampling: {e:?}"))?.token;
    if let Some(state) = constraint {
        state.accept(token)?;
    }
    Ok(token)
}

/// A sequence's verify rows in order (its next token, then its drafts): `emit(j)` emits row `j`'s
/// selection (the token, and whether the request is done), and row `j + 1` stands only while its
/// draft is that token, so the policy that chose the drafts never chooses a token. Returns the
/// rows committed and whether the request finished (an `emit` error finishes it too).
fn accept_rows(rows: &[u32], mut emit: impl FnMut(usize) -> Result<(u32, bool)>) -> (usize, Result<bool>) {
    for j in 0..rows.len() {
        match emit(j) {
            Ok((token, done)) => if done || rows.get(j + 1) != Some(&token) {
                return (j + 1, Ok(done));
            },
            Err(error) => return (j + 1, Err(error)),
        }
    }
    (rows.len(), Ok(false))
}

/// Selects (and commits) a token from host logits: a whole-prompt prefix hit's retained row.
fn select_host(
    constraint: Option<&mut crate::shared::constraints::State<'_>>,
    sampling: cuteafd_core::TargetSamplingParams,
    logits: &[f32],
    position: u64,
    stop_token_ids: &[u32],
    policy: cuteafd_core::StopPolicy,
) -> Result<u32> {
    crate::shared::token_io::select_host_with_stop(
        constraint, sampling, logits, position, stop_token_ids, 0, policy,
    )
}

impl Active<'_> {
    fn send(&self, chunk: InferenceChunk) -> Result<()> {
        self.job.events.send(Ok(chunk)).map_err(|_| anyhow::anyhow!("client went away"))
    }

    /// Streams `token` (special tokens stay text for the GLM parser); returns
    /// true when the request is finished.
    fn emit(&mut self, token: u32) -> Result<bool> {
        probe::token(&self.job.probe, token);
        self.history.push(token);
        self.digest = digest(self.digest, token);
        let generated_before = self.generated;
        self.generated += 1;
        let policy = self.job.stop_policy();
        self.looped = self.loop_abort.push_with_policy(token, generated_before, policy);
        self.buffered += 1;
        let is_stop_token = self.job.stop_token_ids.contains(&token);
        let suppressed = policy.eos_stop_suppressed(generated_before);
        // A grammar that accepted one of its stop tokens ends the request unless stop is
        // suppressed, in which case drop the finished grammar and continue unconstrained.
        let grammar_terminated = self.constraint.as_ref().is_some_and(|state| state.terminated());
        if grammar_terminated && suppressed {
            self.constraint = None;
        }
        if suppressed && (is_stop_token || grammar_terminated) {
            self.job.finish_detail.note_suppressed_stop(generated_before);
        }
        let stop = !suppressed && (is_stop_token || grammar_terminated);
        let mut sent = false;
        if !is_stop_token && !grammar_terminated && !stop {
            if let Some(content) = self.decoder.step(token)? {
                self.send(InferenceChunk::Text { content, content_tokens: self.buffered })?;
                self.buffered = 0;
                sent = true;
            }
        }
        if !sent && self.job.events.is_closed() {
            anyhow::bail!("client went away");
        }
        let finish = if stop {
            Some(InferenceFinishReason::Stop)
        } else if self.looped || self.generated >= self.job.max_tokens || self.placement.len + 1 >= self.capacity {
            Some(InferenceFinishReason::Length)
        } else {
            None
        };
        let Some(finish) = finish else {
            self.next = token;
            return Ok(false);
        };
        self.finish(finish)?;
        Ok(true)
    }

    /// Flushes buffered text and sends the finish reason.
    fn finish(&mut self, finish: InferenceFinishReason) -> Result<()> {
        let content = self.decoder.finish()?.unwrap_or_default();
        if !content.is_empty() || self.buffered > 0 {
            self.send(InferenceChunk::Text { content, content_tokens: self.buffered })?;
        }
        self.ticket.finishing();
        self.send(InferenceChunk::Finish { finish_reason: finish })
    }
}

impl Reserving for Active<'_> {
    type Placement = GlmfPlacement;
    fn lease(&self) -> &Lease { &self.lease }
    fn committed(&self) -> usize { self.placement.len }
    fn produced(&self) -> usize { self.generated }
    fn placement(&self) -> &GlmfPlacement { &self.placement }
    fn placement_mut(&mut self) -> &mut GlmfPlacement { &mut self.placement }
    fn closed(&self) -> bool { self.job.events.is_closed() }
}

const DIGEST_SEED: u64 = 0xcbf2_9ce4_8422_2325;

fn digest(state: u64, token: u32) -> u64 {
    (state ^ u64::from(token)).wrapping_mul(0x0100_0000_01b3)
}

fn media_digest(tokens: &[u32], spans: &[cuteafd_loader_io::media::MediaSpan]) -> u64 {
    let mut state = tokens.iter().fold(DIGEST_SEED, |d, &t| digest(d, t));
    // Radix hints truncate image identity; speculative grouping must see every key byte.
    for span in spans {
        for byte in span.start.to_le_bytes().into_iter().chain(span.len.to_le_bytes()).chain(*span.key.bytes()) {
            state = digest(state, u32::from(byte));
        }
    }
    state
}

fn cold_replay_plan(probe: &probe::ProbeRef, plan: PointPlan, retained_logits: bool) -> PointPlan {
    if let Some(probe) = probe.as_ref().filter(|p| !p.spec.cold_steps.is_empty()) {
        // Validation precedes admission; replay the source's exact prefill/decode boundaries.
        PointPlan { chunks: probe.spec.cold_steps.iter().map(|step| step.end).collect(), points: Vec::new() }
    } else if retained_logits { PointPlan::default() } else { plan }
}

fn cold_replay_decode(probe: &probe::ProbeRef, chunk: usize) -> bool {
    probe.as_ref().and_then(|p| p.spec.cold_steps.get(chunk)).is_some_and(|step| step.decode)
}

// Opt-in raw-state diagnostics for authenticated probes, never ordinary requests.
fn prefix_state_probe(engine: &GlmfEngine<'_>, family: &GlmfPrefix<'_, '_>, placement: &GlmfPlacement,
    probe: &probe::ProbeRef, phase: &str) -> Result<()> {
    let Some(probe) = probe.as_ref() else { return Ok(()) };
    let Some(root) = std::env::var_os("CUTEAFD_GLMF_PREFIX_STATE_ROOT") else { return Ok(()) };
    if ![513, 544, 560].contains(&placement.len) { return Ok(()) }
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = PathBuf::from(root).join(format!("{id:03}-{phase}-{}", placement.len));
    std::fs::create_dir(&dir)?;
    let state = engine.slot_state(placement.slot)?;
    let paged = super::prefix::paged_rows(family, placement, placement.len)?;
    let record = probe.record();
    let metadata = serde_json::json!({"phase": phase, "len": placement.len, "kda_len": placement.kda_len,
        "slot": placement.slot, "units": placement.units, "state_bytes": state.len(), "paged_bytes": paged.len(),
        "cold": record.cold, "cached_tokens": record.cached_tokens,
        "prompt_ids": record.prompt_ids, "generated": record.generated});
    std::fs::write(dir.join("state.bin"), state)?;
    std::fs::write(dir.join("paged.bin"), paged)?;
    std::fs::write(dir.join("metadata.json"), serde_json::to_vec(&metadata)?)?;
    Ok(())
}

#[cfg(test)]
mod media_tests {
    #[test]
    fn verify_histogram_counts_actual_steps_and_existing_timing_boundary() {
        let mut stats = super::VerifyStats::default();
        assert_eq!(stats.snapshot()["rows"], serde_json::json!({}));
        stats.record(7, 8, true, 12.5);
        stats.record(8, 8, true, 10.0);
        stats.record(1, 1, false, 3.0);
        let json = stats.snapshot();
        assert_eq!(json["rows"], serde_json::json!({"1": 1, "7": 1, "8": 1}));
        assert_eq!(json["by_bucket"]["8"]["steps"], 2);
        assert_eq!(json["by_bucket"]["8"]["speculative_steps"], 2);
        assert_eq!(json["by_bucket"]["8"]["verify_ms_sum"], 22.5);
        assert_eq!(json["by_bucket"]["8"]["verify_ms_max"], 12.5);
        assert_eq!(json["by_real_rows"]["1"]["speculative_steps"], 0);
        assert_eq!(json["verification_rounds"], 3);
        assert_eq!(json["output_tokens"], 0);
        stats.output_tokens = 9;
        stats.drafted_tokens = 12;
        stats.accepted_drafts = 6;
        assert_eq!(stats.snapshot()["output_tokens"], 9);
        assert_eq!(stats.snapshot()["accepted_drafts"], 6);
    }

    #[test]
    fn cold_replay_keeps_source_geometry_and_disables_snapshot_points() {
        use cuteafd_api::openai::probe::{Probe, ProbeColdStep, ProbeSpec};
        use cuteafd_engine::prefix::PointPlan;
        let spec = ProbeSpec { cold: true, no_speculation: true,
            cold_steps: vec![ProbeColdStep { end: 8, decode: false },
                ProbeColdStep { end: 9, decode: true }, ProbeColdStep { end: 12, decode: false }],
            ..Default::default() };
        spec.validate_cold_steps(12, 8, 2).unwrap();
        let probe = Some(Probe::new(spec));
        let ordinary = || PointPlan { chunks: vec![8, 12], points: vec![(0, 8)] };
        let plan = super::cold_replay_plan(&probe, ordinary(), false);
        assert_eq!(plan.chunks, [8, 9, 12]);
        assert!(plan.points.is_empty());
        assert!(!super::cold_replay_decode(&probe, 0));
        assert!(super::cold_replay_decode(&probe, 1));
        assert!(!super::cold_replay_decode(&probe, 2));
        assert!(!super::cold_replay_decode(&probe, 3));
        let plan = super::cold_replay_plan(&None, ordinary(), false);
        assert_eq!(plan.chunks, [8, 12]);
        assert_eq!(plan.points, [(0, 8)]);
        assert!(!super::cold_replay_decode(&None, 1));
        assert!(super::cold_replay_plan(&None, ordinary(), true).chunks.is_empty());
    }

    #[test]
    fn speculation_digest_keeps_text_and_binds_full_image_identity() {
        use cuteafd_loader_io::{media::ImageKey, media::MediaSpan};
        let tokens = [1, 4, 5, 6, 2];
        assert_eq!(super::media_digest(&tokens, &[]), tokens.iter().fold(super::DIGEST_SEED, |d, &t| super::digest(d, t)));
        let a = MediaSpan { start: 2, len: 1, key: ImageKey([0; 32]).into() };
        let mut b = a.clone(); let mut bytes = *b.key.bytes(); bytes[31] = 1; b.key = ImageKey(bytes).into();
        assert_ne!(super::media_digest(&tokens, &[a]), super::media_digest(&tokens, &[b]));
    }
}

/// Snapshots with what the drafter's rings in their marks hold.
type GlmfCache<'a> = PrefixCache<HostCopyEngine<'a>, crate::shared::speculation::dflash::RingSpan>;

/// The prefix cache over `engine` (always present: with zero entries it is the page allocator),
/// its marks in pool units or in the mark arena `arena`, sized by its rule over the engine's own
/// marks: the `engine.mark_slots` the KV admission reserved ([`super::prefix::ArenaMarks::slots_on`]).
fn prefix_cache<'e, 'a>(engine: &'e GlmfEngine<'a>, args: &PrefixArgs, (marks, arena): (PrefixMarks,
    super::prefix::ArenaMarks), _concurrency: usize) -> Result<(GlmfPrefix<'e, 'a>, GlmfCache<'a>)> {
    let args = &args.with_scoring(64,
        engine.prefill_rows, engine.cfg.vocab_size)?;
    let entries = args.prefix_cache_entries;
    anyhow::ensure!(args.prefix_partial == Toggle::Off, "GLM 5.3 Flash restores exact snapshots only (KDA state)");
    let family = GlmfPrefix::new(engine, marks, args.keeps_draft(), |mark| arena.slots(mark))?;
    anyhow::ensure!(family.slots() == engine.mark_slots, "the prefix mark arena holds {} marks of {} B, the KV \
        admission reserved {}", family.slots(), family.mark_bytes(), engine.mark_slots);
    let host = engine.admitted_host.clone().map(|config|
        HostCopyEngine::registered_with_owners(engine.library, &family.buffers(), family.arena_owners())
            .map(|copy| (config, copy))).transpose()?;
    let host_bytes = host.as_ref().map_or(0, |(config, _)| config.bytes);
    let layout = family.layout();
    if marks == PrefixMarks::Pool && host.is_none() && entries > 0 {
        tracing::info!("GLM 5.3 Flash pool marks without the host tier: snapshots the pool evicts are dropped \
            (--host-cache-bytes auto keeps them in RAM)");
    }
    let config = PrefixConfig { entries, mark_slots: family.slots(), keep_logits: true,
        min_tokens: args.prefix_cache_min_tokens };
    let cache = PrefixCache::new(layout, config, host)?;
    // The pages requests and snapshots share: the pool, without the units pool marks reserve.
    let pages = cache.pool().capacity();
    tracing::info!(entries, mark_slots = family.slots(), mark_bytes = family.mark_bytes(),
        mark_store = ?layout.mark_store, page_bytes = layout.page_bytes, pages,
        reserved_pages = layout.mark_store.reserved(), page_rows = layout.page_rows, host_bytes,
        points = ?args.points(), "GLM 5.3 Flash prefix cache");
    cuteafd_bench::context::set_kv((pages * layout.page_rows) as u64, engine.max_pool_tokens_no_onboard, pages as u64,
        &cuteafd_engine::prefix::PrefixFamily::record_format(&family).to_string(), host_bytes);
    Ok((family, cache))
}

/// The drafter's context rings and the most sequences of one draft step, for `max_sequences`
/// sequences: the rings given, or one per sequence the scheduler can hold (it admits while
/// fewer than `max_sequences` are active or prefilling, and every finished, failed or scoring
/// sequence gives its ring back), with the draft batch at most the rings (it never holds more
/// sequences than are active). Each ring is 2,048 rows x 5 layers x K and V x 1,024 BF16 values
/// (41,943,040 B for DFlash2).
pub fn draft_capacity(max_sequences: usize, draft_sequences: usize, context_slots: Option<usize>)
    -> (Option<usize>, usize) {
    cuteafd_loader_plan::draft_representation::flash_serving_draft_limits(
        max_sequences, draft_sequences, context_slots)
}

/// A drafter ring for a newly admitted sequence that drafts (`wanted`), counting the admissions
/// that found none (they decode without drafts until they finish).
fn take_ring(free: &mut Vec<usize>, wanted: bool, misses: &mut u64) -> Option<usize> {
    if !wanted {
        return None;
    }
    let slot = free.pop();
    if slot.is_none() {
        *misses += 1;
        tracing::warn!(misses = *misses, "a drafting request was admitted without a drafter ring: it decodes undrafted");
    }
    slot
}

/// Gives a finished or failed sequence's units, KDA slot and drafter slot back.
fn release(family: &GlmfPrefix<'_, '_>, cache: &mut GlmfCache<'_>, kda: &mut Vec<i32>,
    slots: &mut Vec<usize>, placement: &GlmfPlacement, slot: Option<usize>) {
    crate::shared::decode_graph::fatal_drain(family.finish_request(), "GLM Flash request acknowledgement");
    if let Err(error) = cache.release(family, &placement.units) {
        tracing::error!(%error, "releasing a GLM 5.3 Flash sequence's units");
    }
    kda.push(placement.slot);
    slots.extend(slot);
}

#[derive(Clone, Copy, Default, serde::Serialize)]
struct VerifyBucket {
    steps: u64,
    speculative_steps: u64,
    verify_ms_sum: f64,
    verify_ms_max: f64,
}

/// Verify steps by real rows and by the rows they ran (their bucket), up to the wide programs' 128.
struct VerifyStats {
    real: [VerifyBucket; WIDE_DECODE_ROWS + 1],
    bucket: [VerifyBucket; WIDE_DECODE_ROWS + 1],
    output_tokens: u64,
    drafted_tokens: u64,
    accepted_drafts: u64,
}

impl Default for VerifyStats {
    fn default() -> Self {
        Self { real: [VerifyBucket::default(); WIDE_DECODE_ROWS + 1],
            bucket: [VerifyBucket::default(); WIDE_DECODE_ROWS + 1],
            output_tokens: 0, drafted_tokens: 0, accepted_drafts: 0 }
    }
}

impl VerifyStats {
    fn record(&mut self, rows: usize, bucket: usize, spec: bool, ms: f64) {
        for entry in [&mut self.real[rows], &mut self.bucket[bucket]] {
            entry.steps += 1;
            entry.speculative_steps += u64::from(spec);
            entry.verify_ms_sum += ms;
            entry.verify_ms_max = entry.verify_ms_max.max(ms);
        }
    }

    fn snapshot(&self) -> serde_json::Value {
        let timing = |entries: &[VerifyBucket]| entries.iter().enumerate().filter(|(_, v)| v.steps > 0)
            .map(|(rows, value)| (rows.to_string(), *value)).collect::<std::collections::BTreeMap<_, _>>();
        let rows = self.real.iter().enumerate().filter(|(_, v)| v.steps > 0)
            .map(|(rows, value)| (rows.to_string(), value.steps)).collect::<std::collections::BTreeMap<_, _>>();
        serde_json::json!({"rows": rows, "by_real_rows": timing(&self.real), "by_bucket": timing(&self.bucket),
            "verification_rounds": self.real.iter().map(|b| b.steps).sum::<u64>(),
            "output_tokens": self.output_tokens, "drafted_tokens": self.drafted_tokens,
            "accepted_drafts": self.accepted_drafts,
            "timing_scope": "serving verify plus token selection host wall; existing synchronization boundary; excludes draft and commit; cumulative attempts including errors"})
    }
}

fn first_prefill_sample<T>(seen: &std::cell::Cell<[bool; 2]>, has_media: bool,
    sample: impl FnOnce() -> T) -> Option<T> {
    let index = usize::from(has_media);
    let mut kinds = seen.get();
    if kinds[index] { return None; }
    kinds[index] = true;
    seen.set(kinds);
    Some(sample())
}

#[cfg(test)]
mod memory_diagnostics_tests {
    use super::first_prefill_sample;
    use std::cell::Cell;

    #[test]
    fn samples_each_prefill_kind_once_even_when_query_is_unavailable() {
        let seen = Cell::new([false; 2]);
        let calls = Cell::new(0);
        for has_media in [false, false, true, true, false, true] {
            let before = calls.get();
            let sample = first_prefill_sample(&seen, has_media, || {
                calls.set(calls.get() + 1);
                None::<u64>
            });
            assert_eq!(sample.is_some(), calls.get() != before);
        }
        assert_eq!(calls.get(), 2);
        assert_eq!(seen.get(), [true, true]);
    }
}

fn prefill_memory_sample() -> serde_json::Value {
    use cuteafd_ffi::memory_ledger::{snapshot, Space};
    let runtime = cuteafd_ffi::memory_ledger::current_cuda_memory_snapshot();
    let ledger = snapshot();
    let device = runtime.as_ref().and_then(|r| r["device"].as_i64());
    let tracked = device.map(|device| ledger.total(Space::Device, device as i32)
        + ledger.total(Space::Managed, device as i32));
    serde_json::json!({"cuda_runtime": runtime, "tracked_device_and_managed_bytes": tracked})
}

/// Serving statistics for `/v1/stats`.
#[allow(clippy::too_many_arguments)]
fn publish(stats: &Mutex<serde_json::Value>, requests: u64, generated: u64, active: usize, prefilling: usize,
    ring_misses: u64, cache: &GlmfCache<'_>, media: &MediaAdmission<super::media::Prompt, super::media::Encoder>,
    preparer: Option<&cuteafd_api::openai::media::MediaPreparer>, verify: &VerifyStats,
    memory_boundaries: &std::cell::RefCell<Vec<serde_json::Value>>, reserve: &Reserve, stalled: usize) {
    // The second reconciliation stage: the Ready row is resident only, so this one
    // records what the first served request added (lazy graphs, wider workspaces).
    if requests > 0 {
        static FIRST: std::sync::Once = std::sync::Once::new();
        crate::shared::probe::first_request(&FIRST, requests, || crate::shared::memory_report::reconcile::capture("first_request"));
    }
    if active == 0 && prefilling == 0 { cache.refresh_serving_stats(); }
    let prefix_stats = cache.serving_stats();
    if let Ok(mut stats) = stats.lock() {
        *stats = serde_json::json!({"requests": requests, "generated_tokens": generated, "active": active,
            "prefilling": prefilling, "draft_ring_misses": ring_misses, "prefix_cache": prefix_stats,
            "kv_reserve": reserve.snapshot(stalled),
            "verify": verify.snapshot(), "draft_policy": history::snapshot(),
            "media": media.stats(prefix_stats.media_key_collisions, preparer.map_or(0, |p| p.memo_hits()))});
        crate::shared::host_cache_stats::add_host_cache(&mut stats, &prefix_stats, cache.host_config());
        // Idle checkpoints only: never sample the process ledger on the decode hot path.
        if active == 0 && prefilling == 0 {
            use cuteafd_ffi::memory_ledger::{snapshot, Space};
            let ledger = snapshot();
            let devices: Vec<_> = ledger.devices().into_iter().map(|device| serde_json::json!({
                "device": device, "device_bytes": ledger.total(Space::Device, device),
                "managed_bytes": ledger.total(Space::Managed, device),
                "device_by_scope": ledger.by_scope(Space::Device, device),
                "managed_by_scope": ledger.by_scope(Space::Managed, device)})).collect();
            stats["memory_ledger"] = serde_json::json!({"devices": devices,
                "cuda_runtime": cuteafd_ffi::memory_ledger::current_cuda_memory_snapshot(),
                "first_prefill_boundaries": memory_boundaries.borrow().as_slice(),
                "pinned_bytes": ledger.rows.iter().filter(|r| r.key.space == Space::Pinned).map(|r| r.bytes).sum::<usize>(),
                "scope": "idle live allocations tracked through NativeLibrary; runtime contexts, modules, cuBLAS and graph executables excluded"});
        }
    }
}

/// Message starts of the GLM chat template: a snapshot right before one is a message boundary.

#[allow(clippy::too_many_arguments)]
fn schedule(engine: &GlmfEngine<'_>, opened: &Opened, snapshot: &std::path::Path,
    receive: &mut mpsc::Receiver<NativeRequest>, stats: &Mutex<serde_json::Value>, max_sequences: usize,
    policy: Policy, decode_share: DecodeShareArgs, prefix: &PrefixArgs,
    loop_abort: crate::shared::loop_abort::LoopAbortConfig,
    marks: (PrefixMarks, super::prefix::ArenaMarks), select: SelectPlacement,
    media: &mut MediaAdmission<super::media::Prompt, super::media::Encoder>,
    preparer: Option<&cuteafd_api::openai::media::MediaPreparer>, ready: impl FnOnce())
    -> Result<()> {
    let (family, mut cache) = prefix_cache(engine, prefix, marks, max_sequences)?;
    // Made before the KV pool when start-up admitted it from measured memory.
    let mut selector = match engine.take_selector() {
        Some(selector) => selector,
        None => TokenSelector::new(&opened.library, select, engine.cfg.vocab_size, engine.decode_rows)?,
    };
    let starts = crate::shared::prefix::MessageStarts::load(snapshot, &crate::shared::serve::GLM_MESSAGE_STARTS,
        Some(crate::shared::prefix::GLM_USER), true)?;
    let mut free_kda: Vec<i32> = (0..engine.slots as i32).rev().collect();
    let mut grammars = crate::shared::constraints::Compiler::with_vocab(
        &opened.library, snapshot.join("tokenizer.json"), engine.cfg.vocab_size, engine.cfg.eos.clone());
    let tokenizer = cuteafd_loader_io::LoadedTokenizer::from_snapshot(snapshot)?;
    let config = opened.view.config()?;
    let drafter = engine.drafter.as_ref();
    let mut free_slots: Vec<usize> = drafter.map_or(Vec::new(), |d| (0..d.slots()).rev().collect());
    // Admissions that found no drafter ring (must stay 0: one ring per sequence the scheduler holds).
    let mut ring_misses = 0u64;
    // A verify step schedules up to `verify_rows` rows (64, or the GPU's whole sparse MLA waves with
    // `--decode-rows 128`).
    let verify_rows = engine.verify_rows;
    // The history draft policy chooses each request's verify length under the verify-row budget.
    let mut shared = match drafter {
        Some(drafter) => {
            Some(DraftPolicy::new(policy.length, drafter.drafts(), drafter.head_kind()))
        }
        _ => None,
    };
    let mut active: Vec<Active<'_>> = Vec::new();
    // Decoding requests waiting for KV units: they keep their KDA slot, ring and units, skip rounds.
    let mut stalled: Vec<Active<'_>> = Vec::new();
    let mut reserve = Reserve::new(prefix.reserve.config(engine.max_context)?, cache.pool().page_rows());
    let (mut requests, mut generated_total) = (0u64, 0u64);
    let mut trace = crate::shared::speculation_trace::Trace::open()?;
    // DFlash2 selector features land only for the open trace's round records.
    if let Some(drafter) = drafter {
        { let (traced, scored) = crate::shared::draft::history::score_readback(policy.length.control());
            drafter.set_selector_readback(traced && trace.is_some(), scored); }
    }
    let memory_boundaries = std::cell::RefCell::new(Vec::<serde_json::Value>::new());
    let first_prefill_seen = std::cell::Cell::new([false; 2]);
    let mut lane = DecodeLane::default();
    // GLM Flash's only decode lane (`LaneSupport::One`), polled on this thread.
    let lanes = LaneSet::default();
    let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
    let mut prefills = decode_share.queue::<Prefill<'_>>()?;
    let mut kv_waiter = cuteafd_engine::prefix::DeferredAdmission::<MediaReady<super::media::Prompt>>::default();
    publish(stats, requests, generated_total, 0, 0, ring_misses, &cache, media, preparer, &lane.stats,
        &memory_boundaries, &reserve, 0);
    let gpu_turn = resolve_scheduler_gpu_turn(media.encoder().gpu_turn());
    let turn = SchedulerMedia::new(gpu_turn.as_deref())?;
    let offer = || turn.offer(|| engine.require_live());
    ready();
    crate::shared::api::run_scheduler(|| {
    loop {
        engine.require_live()?;
        if active.is_empty() && prefills.is_empty() {
            offer()?;
        }
        if let Some(reason) = cuteafd_transport::health::failure_reason() {
            anyhow::bail!("expert wire unavailable until restart: {reason}");
        }
        while active.len() + stalled.len() + prefills.len() < max_sequences {
            let busy = !active.is_empty() || !stalled.is_empty() || !prefills.is_empty();
            let ready = match kv_waiter.poll(cache.pool().admission_free(), cache.pool().release_epoch(), busy,
                |ready| ready.job().job.events.is_closed()) {
                cuteafd_engine::prefix::AdmissionPoll::Blocked => break,
                cuteafd_engine::prefix::AdmissionPoll::Ready(ready) => ready,
                cuteafd_engine::prefix::AdmissionPoll::Empty => match media.poll(|prompt| prompt.job.events.is_closed()) {
                    MediaPoll::Ready(ready) => ready,
                    MediaPoll::Failed(prompt, error) => {
                        let _ = prompt.job.events.send(Err(super::media::failure(error)));
                        continue;
                    }
                    MediaPoll::Pending | MediaPoll::Empty => {
                        cache.tick();
                        publish(stats, requests, generated_total, active.len(), prefills.len(), ring_misses, &cache,
                            media, preparer, &lane.stats, &memory_boundaries, &reserve, stalled.len());
                        let job = if !busy && media.is_empty() {
                            let next = crate::shared::phase_stats::GLOBAL.time_idle_wait(|| turn.receive(&runtime, receive))?;
                            match next { Some(job) => job, None => return Ok(()) }
                        } else {
                            match receive.try_recv() {
                                Ok(job) => job,
                                Err(_) => break,
                            }
                        };

                        if let Some(timing) = &job.prefill_timing {
                            timing.dequeued();
                        }
                        if let Err(error) = probe::validate_scoring(&job.probe, true) {
                            let _ = job.events.send(Err(NativeFailure::BadRequest(format!("scoring: {error:#}"))));
                            continue;
                        }
                        if !job.media.is_empty() && !media.encoder().available() && !super::media::reference_probe(&job.probe) {
                            let _ = job.events.send(Err(NativeFailure::Unavailable("vision encoder unavailable".into())));
                            continue;
                        }
                        let Some(tokens) = crate::shared::api::admission_result(&job.events,
                            probe::prompt_ids(&job.probe, || Ok(job.encode_prompt(&tokenizer)?))) else { continue; };
                        if let Some(timing) = probe::verify_timing::admit(&job.probe, busy || !media.is_empty()) {
                            verify_timing(engine, opened, &family, &mut cache, &mut selector, &mut free_kda, job, tokens, timing);
                            continue;
                        }
                        let events = job.events.clone();
                        let (prompt, mut request_media, jobs) = match super::media::prepare(job, tokens, &config,
                            engine.cfg.vocab_size, engine.cfg.hidden, engine.max_context) {
                            Ok(prepared) => prepared,
                            Err(error) => { let _ = events.send(Err(NativeFailure::bad_request(error).within(Reserve::limit(&cache, &family, engine.max_context)))); continue; }
                        };
                        if prompt.tokens.is_empty() || prompt.tokens.len() >= engine.max_context {
                            let _ = events.send(Err(NativeFailure::prompt_outside(prompt.tokens.len(), engine.max_context)
                                .within(Reserve::limit(&cache, &family, engine.max_context))));
                            continue;
                        }
                        if let Err(error) = super::media::probe_features(&prompt, &mut request_media, &mut media.cache, &opened.view) {
                            if let Some(probe) = &prompt.job.probe { probe.fail(format!("reference features: {error:#}")); }
                            let _ = events.send(Err(NativeFailure::BadRequest(format!("reference features: {error:#}"))));
                            drop(request_media); media.cache.prune_reservations();
                            continue;
                        }
                        let resume = if probe::cold(&prompt.job.probe) { 0 }
                            else { cache.peek_media(prompt.keys.tokens(), prompt.keys.spans(), true) };
                        let waiter = MediaWaiter::new(prompt, request_media, jobs, resume)?;
                        if let Err((_, error)) = media.enqueue(waiter) {
                            let _ = events.send(Err(super::media::failure(error)));
                        }
                        continue;
                    }
                },
            };
            if !ready.job().job.media.is_empty() && !media.encoder().available() && !super::media::reference_probe(&ready.job().job.probe) {
                let _ = ready.job().job.events.send(Err(NativeFailure::Unavailable("vision encoder unavailable".into())));
                continue;
            }
            let reject = |ready: &MediaReady<super::media::Prompt>, message: String| {
                let _ = ready.job().job.events.send(Err(NativeFailure::BadRequest(message)));
            };
            let Some(constraint) = crate::shared::api::admission_result(&ready.job().job.events,
                ready.job().job.constraint.as_ref().map(|spec| grammars.matcher(spec)).transpose()) else { continue; };
            if let Some(probe) = &ready.job().job.probe {
                if let Err(error) = probe.spec.validate_cold_steps(ready.job().tokens.len(), engine.prefill_capacity(), verify_rows) {
                    probe.fail(format!("cold replay: {error:#}"));
                    reject(&ready, format!("cold replay: {error:#}"));
                    continue;
                }
            }
            let cold = ready.cold() || probe::cold(&ready.job().job.probe);
            let lease = match reserve.lease(ready.job().tokens.len(), ready.job().job.max_tokens, verify_rows,
                Reserve::limit(&cache, &family, engine.max_context)) {
                Ok(lease) => lease,
                Err(error) => {
                    let _ = ready.job().job.events.send(Err(NativeFailure::prompt_too_long(error.prompt, error.limit.saturating_sub(1), error.to_string())));
                    continue;
                }
            };
            let capacity = lease.end();
            cache.tick();
            let holding: Vec<Holding<'_>> = prefills.iter().map(|p| Holding { lease: p.lease, pages: &p.placement.units, draft: family.draft_demand(&p.placement) }).collect();
            let Some(rows) = reserve.admit(&cache, &family, &active, &stalled, &holding, &lease) else {
                drop(holding);
                // Waits for the drain rule: a retirement or a release retries it.
                match kv_waiter.defer_until_release(ready, busy, cache.pool().release_epoch()) {
                    Ok(()) => break,
                    Err(ready) => {
                        let maximum = reserve.largest_prompt(&cache, &family, &lease, ready.job().job.max_tokens,
                            Reserve::limit(&cache, &family, engine.max_context));
                        let _ = ready.job().job.events.send(Err(NativeFailure::prompt_too_long(lease.prompt(), maximum,
                            "prompt leaves no room for output in the GPU KV pool")));
                        continue;
                    }
                }
            };
            drop(holding);
            let Some(kda) = free_kda.pop() else {
                reject(&ready, "KDA state slots exhausted".into());
                continue;
            };
            // Disabled neural drafts need neither a ring slot nor context updates.
            let slot = take_ring(&mut free_slots, drafter.is_some() && !probe::no_speculation(&ready.job().job.probe), &mut ring_misses);
            cache.tick();
            let admit_started = Instant::now();
            // Lookup, fork of the retained pages and restore of the mark (byte-exact).
            if let (Some(drafter), Some(slot)) = (drafter, slot) { drafter.reset_context(slot)?; }
            let build = |units| GlmfPlacement { ring: slot, ..GlmfPlacement::new(units, kda) };
            let admission = if cold { cache.admit_cold(&family, ready.job().tokens.len(), rows, build) }
                else { cache.admit_media(&family, ready.job().keys.tokens(), ready.job().keys.spans(), rows, true, build) };
            let admitted = match admission {
                Ok(admitted) => admitted,
                Err(error) => {
                    free_kda.push(kda);
                    free_slots.extend(slot);
                    // Running requests keep their pages pinned. Delay a request
                    // that fits alone instead of rejecting transient KV pressure.
                    match kv_waiter.defer(ready, &error, busy, cache.pool().release_epoch()) {
                        Ok(()) => break,
                        Err(ready) => reject(&ready, format!("{error:#}")),
                    }
                    continue;
                }
            };
            let resume = admitted.resume;
            let ready = match ready.reconcile(resume) {
                Ok(ready) => ready,
                Err(waiter) => {
                    release(&family, &mut cache, &mut free_kda, &mut free_slots, &admitted.placement, slot);
                    let events = waiter.job.job.events.clone();
                    if let Err((_, error)) = media.enqueue(waiter) {
                        let _ = events.send(Err(super::media::failure(error)));
                    }
                    continue;
                }
            };
            if let Some(probe) = &ready.job().job.probe {
                let (encoded, ms) = ready.encoding();
                probe.encoding(encoded, ms);
            }
            let (super::media::Prompt { job, tokens, keys }, request_media) = ready.into_parts();
            if let Some(timing) = &job.prefill_timing {
                tracing::info!(request_id = %timing.request_id(), tokens = tokens.len(), cached = resume,
                    receipt_to_admit_us = timing.received().elapsed().as_micros() as u64, "request_admitted");
            }
            job.prefix_cache_source.set(resume, admitted.source.as_ref().is_some_and(|source| source.host));
            probe::admitted(&job.probe, "glm5_flash", &tokens, resume);
            prefix_state_probe(engine, &family, &admitted.placement, &job.probe, "admitted")?;
            let _ = job.events.send(Ok(InferenceChunk::Ready {
                system_fingerprint: Some(opened.view.fingerprint().to_owned()),
                prompt_usage: PromptUsage { prompt_tokens: tokens.len(), prompt_cache_hit_tokens: resume },
            }));
            if let Some(from) = probe::scoring(&job.probe) {
                // Teacher-forced scoring: every row's logits, no generation, nothing retained.
                let mut placement = admitted.placement;
                let mut first_pass = true;
                let scored = probe::score(&opened.library, &job.probe, &tokens, from, engine.prefill_capacity(),
                    verify_rows, probe::verify_rows(&job.probe), true, engine.bms_pages(), &mut placement,
                    |placement, chunk, rows, position| {
                        offer()?;
                        if std::mem::take(&mut first_pass) {
                            first_prefill(std::iter::once((job.prefill_timing.as_deref(), 0)));
                        }
                        if rows > 1 {
                            engine.prefill_streamed_scoring(placement, chunk, &request_media,
                                probe::ScoringRows { consumer: &job.probe, position })

                        } else {
                            Ok(engine.prefill_media_device(placement, chunk, &request_media)?.map(probe::ScoreLogits::Device))
                        }
                    },
                    |placement, chunk| {
                        offer()?;
                        // Teacher-forced rows are committed: seal the BMS pages each piece completed.
                        let start = placement.len;
                        let logits = if request_media.spans().is_empty() {
                            engine.verify_device(&mut [(&mut *placement, chunk.len())], chunk, false)?
                        } else {
                            engine.verify_media_device(&mut [(&mut *placement, chunk.len())], chunk, &request_media)?
                        }
                        .context("scoring needs every layer")?;
                        engine.seal_committed(&[(&*placement, start)])?;
                        Ok(logits)
                    });
                if let Err(stall) = turn.check() {
                    let error = anyhow::Error::from(stall);
                    crate::shared::api::publish_scheduler_failure(&error);
                    let _ = job.events.send(Err(NativeFailure::Worker(format!("{error:#}"))));
                    return Err(error);
                }
                match scored {
                    Ok(_) => { let _ = job.events.send(Ok(InferenceChunk::Finish { finish_reason: InferenceFinishReason::Length })); }
                    Err(error) => { let _ = job.events.send(Err(NativeFailure::Worker(format!("scoring: {error:#}")))); }
                }
                release(&family, &mut cache, &mut free_kda, &mut free_slots, &placement, slot);
                continue;
            }
            let ticket = console::admit(tokens.len(), resume, job.max_tokens, constraint.is_some(), job.media.len(),
                admit_started, job.usage.clone());
            if let (Some(usage), Some(session)) = (&job.usage, admitted.source.as_ref().and_then(|s| s.session.as_ref())) {
                usage.session(session.clone(), "prefix");
            }
            if let Some(source) = admitted.source {
                tracing::info!(tokens = tokens.len(), resume, kind = ?source.kind, frontier = source.frontier,
                    host = source.host, "prefix cache hit");
            }
            // A cold probe keeps the same chunk plan (identical numerics); it only skips the captures.
            let plan = prefix.plan(&starts, &tokens, resume, |_| engine.prefill_capacity(),
                cache.enabled().then(|| family.capture_reach()), keys.spans());
            // A whole-prompt hit brings its first token's logits: nothing to prefill.
            let logits = admitted.after.and_then(|after| after.logits).map(|logits| logits.to_vec());
            let plan = cold_replay_plan(&job.probe, plan, logits.is_some());
            prefills.push(Prefill { job, constraint, tokens, keys, media: request_media, done: resume, resume, plan, chunks: 0, cancelled: false,
                placement: admitted.placement, capacity, lease, slot, logits, first: None, prompt_row: None,
                started: Instant::now(), busy: 0.0, phases: [0.0; 3], packed: 0, ticket });
        }
        if prefills.due(!active.is_empty()) {
            let excluded = turn.prefill_excluded();
            let caching = cache.enabled();
            // One chunk (a lane wave) of each waiting prompt (whole prompts with --decode-share 0); with
            // --prefill-packing, adjacent prompts whose chunks fit one pass prefill together.
            let cx = PrefillCx { engine, library: &opened.library, family: &family, caching,
                first_prefill_seen: &first_prefill_seen, memory_boundaries: &memory_boundaries, offer: &offer };
            let limits = engine.packed_limits();
            // No row to share: every prompt runs alone.
            let cap = if engine.packs_prefill() { limits.rows } else { 0 };
            let finished = prefills.round_steps(cap, DECODE_ROWS, excluded, |group, next| packable(group, next, &limits),
                |group| if group.len() == 1 {
                    vec![prefill_chunk(&cx, &mut selector, &mut cache, &mut group[0])]
                } else {
                    prefill_group(&cx, &mut selector, &mut cache, group)
                });
            // The queue reports per-prompt errors, but a turn stall must stop the entire engine.
            if let Err(stall) = turn.check() {
                let error = anyhow::Error::from(stall);
                crate::shared::api::publish_scheduler_failure(&error);
                for (prompt, _) in &finished {
                    let _ = prompt.job.events.send(Err(NativeFailure::Worker(format!("{error:#}"))));
                }
                return Err(error);
            }
            for (mut p, prefilled) in finished {
                let (slot, placement, resume) = (p.slot, p.placement.clone(), p.resume);
                if let Err(error) = &prefilled {
                    if p.cancelled {
                        p.ticket.cancel();
                        // The client left during the prefill: keep what it computed for a retry.
                        if placement.len > resume && !probe::cold(&p.job.probe) {
                            cache.capture_session(p.ticket.session());
                            if let Err(error) = cache.park_media(&family, &p.keys.tokens()[..placement.len], p.keys.spans(), &placement) {
                                tracing::warn!("parking a cancelled prefill: {error:#}");
                            }
                        }
                    } else {
                        tracing::warn!("prefill failed: {error:#}");
                        let _ = p.job.events.send(Err(NativeFailure::Worker(format!("{error:#}"))));
                    }
                    release(&family, &mut cache, &mut free_kda, &mut free_slots, &placement, slot);
                    continue;
                }
                // A whole-prompt hit selects from its retained logits; a prefill selected already.
                let first = match (p.first, p.logits.as_deref()) {
                    (Some(first), _) => Ok(first),
                    (None, Some(logits)) => select_host({
                        if probe::wants_first(&p.job.probe) {
                            probe::host_row(&p.job.probe, p.tokens.len(), logits);
                        }
                        p.constraint.as_mut() }, p.job.sampling, logits,
                        p.placement.len as u64, &p.job.stop_token_ids, p.job.stop_policy()),
                    (None, None) => Err(anyhow::anyhow!("prefill produced no logits")),
                };
                let first = match first {
                    Ok(first) => first,
                    Err(error) => {
                        tracing::warn!("{error:#}");
                        release(&family, &mut cache, &mut free_kda, &mut free_slots, &placement, slot);
                        continue;
                    }
                };
                let logits = p.prompt_row.take();
                if resume < p.tokens.len() {
                    tracing::info!(tokens = p.tokens.len(), cached = resume,
                        elapsed_ms = p.started.elapsed().as_millis() as u64, busy_ms = (1e3 * p.busy) as u64,
                        tok_s = (p.tokens.len() - resume) as f64 / p.busy, gpu_wait_ms = (1e3 * p.phases[0]) as u64,
                        experts_ms = (1e3 * p.phases[1]) as u64, head_ms = (1e3 * p.phases[2]) as u64,
                        packed_chunks = p.packed,
                        request_id = p.job.prefill_timing.as_deref().map(|t| tracing::field::display(t.request_id())), "prefill");
                }
                // The prompt snapshot, taken once the first token is out (it only enqueues copies).
                let prompt = (resume < p.tokens.len() && !probe::cold(&p.job.probe)).then(|| p.keys.tokens().to_vec());
                let spans = p.keys.spans().to_vec();
                let session = p.ticket.session();
                let retain_prompt = |cache: &mut GlmfCache<'_>, placement: &GlmfPlacement| {
                    if let (Some(prompt), Some(logits)) = (&prompt, &logits) {
                        cache.capture_session(session.clone());
                        if let Err(error) = cache.capture_media(&family, SnapshotKind::Prompt, prompt, &spans, placement,
                            After::from_logits(logits, true)) {
                            tracing::warn!("prompt snapshot not retained: {error:#}");
                        }
                    }
                };
                let job_events = p.job.events.clone();
                let admitted = (|| -> Result<Active<'_>> {
                    let context = drafter.zip(slot).map_or(Ok(None), |(d, slot)| d.context_start(slot, p.placement.len))?;
                    let loop_abort = loop_abort.guard(p.job.finish_detail.clone(), p.ticket.id());
                    let mut request = Active {
                        digest: media_digest(&p.tokens, p.keys.spans()),
                        history: p.tokens,
                        keys: p.keys,
                        _media: p.media,
                        slot,
                        counts: [0; 4],
                        decoder: cuteafd_loader_io::streaming_token_decoder(snapshot, false)?,
                        job: p.job, constraint: p.constraint, placement: p.placement, draft_from: context.unwrap_or(resume), turn: None,
                        capacity: p.capacity, lease: p.lease, next: 0, generated: 0, buffered: 0, started: Instant::now(),
                        ticket: p.ticket,
                        loop_abort,
                        looped: false,
                    };
                    request.next = first;
                    Ok(request)
                })();
                match admitted {
                    Ok(mut request) => {
                        let token = request.next;
                        let emitted = request.emit(token);
                        request.ticket.first(token);
                        retain_prompt(&mut cache, &request.placement);
                        if crate::shared::serve::retire_first(emitted, &request.job.events, &mut request.ticket,
                            request.generated, &mut requests, &mut generated_total) {
                            release(&family, &mut cache, &mut free_kda, &mut free_slots, &request.placement,
                                request.slot);
                        } else {
                            active.push(request);
                        }
                    }
                    Err(error) => {
                        tracing::warn!("admission failed: {error:#}");
                        let _ = job_events.send(Err(NativeFailure::Worker(format!("{error:#}"))));
                        retain_prompt(&mut cache, &placement);
                        release(&family, &mut cache, &mut free_kda, &mut free_slots, &placement, slot);
                    }
                }
            }
            prefills.settle(!active.is_empty());
        }
        let holding: Vec<Holding<'_>> = prefills.iter().map(|p| Holding { lease: p.lease, pages: &p.placement.units, draft: family.draft_demand(&p.placement) }).collect();
        // Ended requests (early termination, the deadlock break, closed stalls) release their
        // pages inside the round, before anything is granted.
        reserve.round(&mut cache, &family, &mut active, &mut stalled, &holding, |cache, mut request| {
            if let Some(shared) = shared.as_mut() { shared.release(request.ticket.id()); }
            if !request.job.events.is_closed() { let _ = request.finish(InferenceFinishReason::Length); }
            crate::shared::serve::retire(&mut request.ticket, request.generated, &mut requests, &mut generated_total);
            release(&family, cache, &mut free_kda, &mut free_slots, &request.placement, request.slot);
        })?;
        drop(holding);
        if active.is_empty() {
            crate::shared::decode_graph::CaptureWatch::flush();
            if !media.is_empty() || !stalled.is_empty() { std::thread::park_timeout(Duration::from_millis(1)); }
            continue;
        }
        offer()?;
        let members = active.len() as u64;
        let prefill_waiting = !prefills.is_empty();
        let cycle = Instant::now();
        let Some(finished) = runtime.block_on(lanes.run_one(|lease| decode_round(lease, engine, opened,
            verify_rows, &mut lane, &mut active, &mut shared, &mut selector, &family, &mut cache, &mut free_kda,
            &mut free_slots, &mut trace)))? else {
            crate::shared::phase_stats::GLOBAL.record_decode_call(cycle.elapsed().as_nanos() as u64, prefill_waiting, members);
            continue;
        };
        for index in (0..active.len()).rev() {
            if !finished[index] {
                continue;
            }
            let mut request = active.remove(index);
            if let Some(shared) = shared.as_mut() { shared.release(request.ticket.id()); }
            crate::shared::serve::retire(&mut request.ticket, request.generated, &mut requests, &mut generated_total);
            let seconds = request.started.elapsed().as_secs_f64();
            let phases = std::mem::take(&mut *engine.profile.borrow_mut());
            let [steps_seen, dflash, dflash_ok, draft_calls] = request.counts;
            let graphs = engine.graph_stats();
            tracing::info!(tokens = request.generated, seconds, tok_s = request.generated as f64 / seconds,
                active = active.len(), steps = steps_seen, all_steps = lane.steps, dflash, dflash_ok, draft_calls,
                draft_s = lane.draft_s, verify_s = lane.verify_s, emit_s = lane.emit_s, gpu_wait_s = phases[0], experts_s = phases[1], head_s = phases[2],
                graph_held = graphs.held, graph_shapes = graphs.shapes,
                draft_ring_misses = ring_misses, "request complete");
            (lane.steps, lane.draft_s, lane.verify_s, lane.emit_s) = (0, 0.0, 0.0, 0.0);
            prefix_state_probe(engine, &family, &request.placement, &request.job.probe, "finished")?;
            if let Some(row) = request.turn.as_ref().filter(|_| !request.looped) {
                // The conversation so far: every committed row (the last token is not in it).
                let keys = MediaKeys::new(&request.history, engine.cfg.vocab_size as u32, request.keys.spans())?;
                let rows = &keys.tokens()[..request.placement.len];
                cache.capture_session(request.ticket.session());
                if let Err(error) = cache.capture_media(&family, SnapshotKind::Turn, rows, request.keys.spans(), &request.placement,
                    After::from_logits(row, true)) {
                    tracing::warn!("turn snapshot not retained: {error:#}");
                }
            }
            release(&family, &mut cache, &mut free_kda, &mut free_slots, &request.placement, request.slot);
        }
        cache.tick();
        publish(stats, requests, generated_total, active.len(), prefills.len(), ring_misses, &cache, media, preparer,
            &lane.stats, &memory_boundaries, &reserve, stalled.len());
        console::gauges(|| console::Gauges::prefix_cache(&cache, active.len() + stalled.len(), prefills.len(),
            receive.len() + kv_waiter.len() + media.len()));
        let elapsed = cycle.elapsed();
        crate::shared::phase_stats::GLOBAL.record_decode_call(elapsed.as_nanos() as u64, prefill_waiting, members);
        prefills.stepped(elapsed.as_secs_f64());
    }
    })
}

/// The serving decode path the verify-timing probe drives.
struct TimingTarget<'r, 'e, 'a> {
    engine: &'r GlmfEngine<'e>,
    library: &'r cuteafd_ffi::NativeLibrary,
    selector: &'r mut TokenSelector<'a>,
    logits: Option<crate::shared::token_io::DeviceLogits>,
}

impl probe::verify_timing::VerifyTarget for TimingTarget<'_, '_, '_> {
    type Placement = GlmfPlacement;
    fn prefill(&mut self, placement: &mut GlmfPlacement, tokens: &[u32]) -> Result<()> {
        self.engine.prefill_device(placement, tokens)?.context("verify timing needs every layer")?;
        Ok(())
    }
    fn verify(&mut self, step: &mut [(&mut GlmfPlacement, usize)], tokens: &[u32], forced: Option<usize>)
        -> Result<probe::verify_timing::Buckets> {
        let (logits, buckets) = self.engine.verify_timing_device(step, tokens, forced)?;
        self.logits = Some(logits.context("verify timing needs every layer")?);
        Ok(buckets)
    }
    fn select(&mut self, batch: &SelectBatch) -> Result<usize> {
        Ok(self.selector.select(self.logits.as_ref().context("selection before a verify")?, batch)?.len())
    }
    fn synchronize(&mut self) -> Result<()> { self.engine.synchronize() }
    fn len(placement: &GlmfPlacement) -> usize { placement.len }
    // A speculative step leaves the KDA state at the start; a plain one (one row per request)
    // advances it in place, which only changes this scratch slot's later timing inputs.
    fn reset(placement: &mut GlmfPlacement, len: usize) { (placement.len, placement.kda_len) = (len, len); }
    fn replay_ready(&self) -> bool { self.engine.production_replay_ready() }
}

/// Runs a verify-timing probe on scratch sequences of an idle server: cold units that fit the
/// free pool without evicting retained prefixes, no drafter ring, nothing captured or committed;
/// every unit and KDA slot goes back before the next request.
#[allow(clippy::too_many_arguments)]
fn verify_timing<'a>(engine: &GlmfEngine<'_>, opened: &Opened, family: &GlmfPrefix<'_, 'a>,
    cache: &mut GlmfCache<'a>, selector: &mut TokenSelector<'_>, free_kda: &mut Vec<i32>,
    job: NativeRequest, tokens: Vec<u32>, timing: Result<cuteafd_api::openai::probe::verify_timing::VerifyTiming>) {
    let probe = job.probe.clone().expect("verify timing is a probe");
    let mut placements: Vec<GlmfPlacement> = Vec::new();
    let result = (|| -> Result<cuteafd_api::openai::probe::verify_timing::VerifyTimingRecord> {
        let timing = timing?;
        let capacity = timing.context + timing.max_rows() + 1;
        anyhow::ensure!(capacity < engine.max_context, "verify timing rows exceed the context");
        anyhow::ensure!(timing.sequences() <= free_kda.len(), "verify timing needs {} KDA slots, {} free",
            timing.sequences(), free_kda.len());
        probe::admitted(&job.probe, "glm5_flash", &tokens, 0);
        for _ in 0..timing.sequences() {
            let need = cache.pool().need_for(0..cache.pool().pages_for(capacity));
            anyhow::ensure!(cache.pool().fits(need), "verify timing scratch units do not fit the free pool without eviction");
            let kda = free_kda.pop().context("KDA slot")?;
            match cache.admit_cold(family, capacity, capacity, |units| GlmfPlacement::new(units, kda)) {
                Ok(admitted) => placements.push(admitted.placement),
                Err(error) => { free_kda.push(kda); return Err(anyhow::anyhow!("{error:#}")); }
            }
        }
        let mut target = TimingTarget { engine, library: &opened.library, selector, logits: None };
        let library = target.library;
        probe::verify_timing::run(&mut target, Some(library), "glm5_flash", &timing, &tokens, &mut placements)
    })();
    // Drained before release: the scratch units' last readers are complete.
    let drained = engine.synchronize();
    let mut slots = Vec::new();
    for placement in &placements { release(family, cache, free_kda, &mut slots, placement, None); }
    match result.and_then(|record| drained.map(|()| record)) {
        Ok(record) => {
            probe.verify_timing(record);
            let _ = job.events.send(Ok(InferenceChunk::Ready { system_fingerprint: Some(opened.view.fingerprint().to_owned()),
                prompt_usage: PromptUsage { prompt_tokens: probe.record().prompt_ids.len(), prompt_cache_hit_tokens: 0 } }));
            let _ = job.events.send(Ok(InferenceChunk::Finish { finish_reason: InferenceFinishReason::Length }));
        }
        Err(error) => {
            probe.fail(format!("verify timing: {error:#}"));
            let _ = job.events.send(Err(NativeFailure::BadRequest(format!("verify timing: {error:#}"))));
        }
    }
}

/// Lane-owned decode state: GLM Flash's only lane (`LaneSupport::One`). Per
/// request window: verify steps, and host seconds drafting, verifying (engine
/// step + commit) and selecting/streaming tokens; the verify-row statistics
/// and the speculation trace's round counter.
#[derive(Default)]
struct DecodeLane {
    steps: u64,
    draft_s: f64,
    verify_s: f64,
    emit_s: f64,
    stats: VerifyStats,
    trace_round: u64,
}

/// What a verify round leaves of the requests that go on or whose turn is retained: a turn snapshot holds the KDA state
/// and the drafter's context at the kept length, so a finished request commits its last rows to both as well.
#[derive(Debug, Default, PartialEq, Eq)]
struct Kept {
    /// KDA slot, first verified row and kept rows.
    commits: Vec<(i32, usize, usize)>,
    context: Vec<ContextRow>,
    requests: Vec<usize>,
}

impl Kept {
    /// `rows` verified rows of request `index` from verify row `offset` on, at the places from `start` on.
    fn keep(&mut self, index: usize, kda: i32, ring: Option<usize>, offset: usize, start: usize, rows: usize) {
        self.commits.push((kda, offset, rows));
        self.requests.push(index);
        self.context.extend(ring.into_iter().flat_map(|slot|
            (0..rows).map(move |r| ContextRow { tap_row: offset + r, slot, position: start + r })));
    }
}

/// The lane's commit. The target half replays the kept rows of a speculative
/// step into the KDA state (`GlmfEngine::commit`, queued on the rank streams);
/// the drafter half updates the drafter's context from the committed rows'
/// taps. Publishing advances each kept sequence's committed KDA length. Both
/// halves are ordered on the device ahead of the next step, so the commit is
/// ready as soon as it is enqueued. A failed enqueue is fatal to the
/// scheduler, and the engine's teardown drains every rank before release.
struct Commit<'r, 'e, 'a, 'q> {
    engine: &'e GlmfEngine<'a>,
    drafter: Option<&'e super::dspark::Drafter<'a>>,
    spec: bool,
    commits: &'r [(i32, usize, usize)],
    context: &'r [ContextRow],
    kept: &'r [usize],
    active: &'r mut Vec<Active<'q>>,
}

impl LaneCommit for Commit<'_, '_, '_, '_> {
    fn begin(&mut self) -> Result<()> {
        if self.spec { self.engine.commit(self.commits)?; }
        self.drafter.map_or(Ok(()), |drafter| drafter.update(self.context))
    }
    fn ready(&mut self) -> Result<bool> { Ok(true) }
    fn publish(&mut self) -> Result<()> {
        if self.spec {
            for &i in self.kept {
                self.active[i].placement.kda_len = self.active[i].placement.len;
            }
        }
        // Step-boundary online expert cache tick (`#1520` Step 3): zero-stall, no-op in `off`/`static`.
        self.engine.tick_online_expert_cache()?;
        Ok(())
    }
    fn abort_and_drain(&mut self) -> Result<()> { Ok(()) }
}

/// One round of lane 0: draft, plan, verify, select, emit and commit. `None`
/// when the step failed and its requests were released.
#[allow(clippy::too_many_arguments)]
async fn decode_round(lease: LaneLease<'_>, engine: &GlmfEngine<'_>, opened: &Opened,
    verify_rows: usize, lane: &mut DecodeLane, active: &mut Vec<Active<'_>>, shared: &mut Option<DraftPolicy>,
    selector: &mut TokenSelector<'_>, family: &GlmfPrefix<'_, '_>, cache: &mut GlmfCache<'_>,
    free_kda: &mut Vec<i32>, free_slots: &mut Vec<usize>, trace: &mut Option<crate::shared::speculation_trace::Trace>)
    -> Result<Option<Vec<bool>>> {
    let drafter = engine.drafter.as_ref();
    // Option C3 (`#1520` Step 4, Decision #455): pin the active resident-expert map snapshot
    // across draft + verify + selection/rollback while `#1518` RDMA staging and async GPU repacks
    // keep running continuously in parallel. RAII guard guarantees zero leaked pins on error.
    engine.begin_online_expert_round();
    struct GlmfExpertRoundGuard<'e, 'a> {
        engine: &'e GlmfEngine<'a>,
        armed: bool,
    }
    impl GlmfExpertRoundGuard<'_, '_> {
        fn disarm(&mut self) {
            if self.armed {
                self.armed = false;
                self.engine.end_online_expert_round();
            }
        }
    }
    impl Drop for GlmfExpertRoundGuard<'_, '_> {
        fn drop(&mut self) {
            self.disarm();
        }
    }
    let mut expert_round = GlmfExpertRoundGuard { engine, armed: true };
    let mut tally = console::Step::begin(lease.index());
    let (draft0, verify0, emit0) = (lane.draft_s, lane.verify_s, lane.emit_s);
    let engine_before = tally.live().then(|| *engine.profile.borrow());
    // Each request may use leftover rows; selection spends one global budget.
    let room = verify_room(verify_rows, active.len());
    let mut limits: Vec<usize> = active.iter().map(|a| if probe::no_speculation(&a.job.probe) { 0 } else {
        room.min(a.job.max_tokens - a.generated - 1).min(a.capacity - a.placement.len - 1) }).collect();
    // Verify writes stay inside each request's reserved units; over BMS pages no verify window
    // crosses a page end (RFC #402 C5).
    let bms = engine.cfg.kv_cache.is_bms();
    for (limit, a) in limits.iter_mut().zip(active.iter()) {
        *limit = (*limit).min(reserved_drafts(a.placement.len, a.placement.pages.len(), PAGE_ROWS))
            .min(crate::shared::draft::length::DraftLength::page_clamp(bms, a.placement.len));
    }
    // The drafter's batch takes the first requests with a ring slot and room.
    let mut batch = drafter.map_or(0, |d| d.max_batch_sequences());
    let requests: Vec<(u64, usize)> = active.iter().zip(&limits).map(|(a, &limit)| {
        let drafts = a.slot.is_some() && limit > 0 && batch > 0;
        if drafts { batch -= 1; }
        (a.ticket.id(), if drafts { limit } else { 0 })
    }).collect();
    let depths = shared.as_mut().map_or_else(|| vec![0; active.len()], |policy| policy.plan(&requests, verify_rows));
    let run_draft = depths.iter().any(|&depth| depth > 0);
    let timer = Instant::now();
    let drafted: Vec<Option<Draft>> = match drafter {
        Some(drafter) if run_draft => {
            let seqs: Vec<(usize, DraftSeq)> = active.iter().enumerate()
                .filter_map(|(i, a)| a.slot.filter(|_| depths[i] > 0).map(|slot|
                    (i, DraftSeq { slot, anchor: a.next, position: a.placement.len, valid_from: a.draft_from })))
                .collect();
            for &(i, _) in &seqs {
                active[i].counts[3] += 1;
            }
            let draft_seqs: Vec<DraftSeq> = seqs.iter().map(|(_, s)| *s).collect();
            let drafts = drafter.draft_device(&draft_seqs, &engine.embedding, engine.draft_head());
            let mut out = vec![None; active.len()];
            match drafts {
                Ok(drafts) => {
                    for ((i, _), draft) in seqs.into_iter().zip(drafts) {
                        out[i] = Some(draft);
                    }
                }
                // Drafts only speed decoding up; the step verifies the next tokens alone.
                Err(error) => {
                    // A terminal peer bridge is not a reusable target-only fallback.
                    drafter.require_live()?;
                    tracing::warn!("{} draft failed: {error:#}", drafter.name());
                }
            }
            out
        }
        _ => vec![None; active.len()],
    };
    lane.draft_s += timer.elapsed().as_secs_f64();
    let plan_timer = Instant::now();
    let round_meta: Vec<_> = active.iter().map(|a| {
        let remaining = a.job.max_tokens.saturating_sub(a.generated)
            .min(a.capacity.saturating_sub(a.placement.len));
        crate::shared::constraints::RoundMemberMeta::capture(a.constraint.as_ref(), remaining)
    }).collect();
    // Cut each draft to its plan, extend agreeing ones with a history copy,
    // truncate against request grammars before settlement, then fit the row budget.
    let mut proposals: Vec<Vec<u32>> = drafted.iter().zip(&depths).map(|(draft, &depth)|
        draft.as_ref().map_or_else(Vec::new, |d| d.tokens[..depth.min(d.tokens.len())].to_vec())).collect();
    let shaped_round = match shared.as_mut() {
        Some(policy) => {
            let mut shaped: Vec<_> = active.iter().zip(proposals.iter_mut()).zip(&drafted).map(|((a, tokens), draft)|
                Proposal { id: a.ticket.id(), tokens, history: &a.history, greedy: a.job.sampling.is_greedy(),
                    head: draft.as_ref().map(|d| d.confidence.as_slice()).filter(|head| !head.is_empty()),
                    constraint: a.constraint.as_ref() }).collect();
            policy.shape(&mut shaped, verify_rows)
        }
        None => crate::shared::draft::history::ShapedRound::truncate_without_policy(
            &mut proposals,
            active.iter().map(|a| a.constraint.as_ref()),
        ),
    };
    let sequences: Vec<Vec<u32>> = active.iter().zip(&proposals)
        .map(|(a, proposal)| std::iter::once(a.next).chain(proposal.iter().copied()).collect())
        .collect();
    let copy_windows = trace.as_ref().map(|_| active.iter().zip(&drafted).map(|(a, d)| {
        let (start, suffix, tokens) = crate::shared::draft::copy::trace_window(&a.history,
            d.as_ref().map_or(0, |d| d.tokens.len()) + crate::shared::draft::copy::COPY_EXTENSION);
        crate::shared::speculation_trace::record! {start: start, matched_suffix: suffix, tokens: tokens.to_vec()}
    }).collect::<Vec<_>>());
    let mut poisoned: Vec<Option<String>> = vec![None; sequences.len()];
    let plan_us = console::us(plan_timer);
    let starts: Vec<usize> = active.iter().map(|a| a.placement.len).collect();
    let tokens: Vec<u32> = sequences.iter().flatten().copied().collect();
    // A step with drafts runs speculatively and commits what it keeps.
    let spec = sequences.iter().any(|rows| rows.len() > 1);
    let mut rows: Vec<(&mut GlmfPlacement, usize)> = active.iter_mut().zip(&sequences)
        .map(|(a, s)| (&mut a.placement, s.len())).collect();
    lane.steps += 1;
    // Pump any `#1518` RDMA pulls that landed during drafting straight into async GPU repack
    // while keeping the active resident-expert map strictly pinned for verify.
    engine.pump_online_expert_transfers()?;
    let timer = Instant::now();
    let want_forced_trace = trace.is_some();
    let mut raw_all_masks_none = vec![true; sequences.len()];
    let mut raw_forced: Vec<Vec<Option<u32>>> = Vec::new();
    let step = engine.verify_device(&mut rows, &tokens, spec).and_then(|logits| logits.context("decode needs every layer"))
        .and_then(|logits| {
            // Each row draws at the position after it, masked along its sequence's drafts.
            let mut batch = crate::shared::token_io::TracedSelectBatch::new(want_forced_trace);
            for (i, ((a, rows), &start)) in active.iter().zip(&sequences).zip(&starts).enumerate() {
                // A grammar failure fails that sequence alone, after the step.
                poisoned[i] = batch.push_sequence_isolated_with_stop(
                    a.job.sampling, a.constraint.as_ref(), rows, start as u64 + 1,
                    engine.cfg.vocab_size, &a.job.stop_token_ids, a.generated, a.job.stop_policy(),
                );
                raw_all_masks_none[i] = batch.raw_all_masks_none(i);
            }
            if want_forced_trace {
                raw_forced = (0..sequences.len()).map(|i| batch.raw_forced_tokens(i).to_vec()).collect();
            }
            Ok((selector.select(&logits, &batch.batch)?, logits))
        });
    let step_ms = timer.elapsed().as_secs_f64() * 1e3;
    lane.stats.record(tokens.len(), tokens.len(), spec, step_ms);
    lane.verify_s += step_ms / 1e3;
    let (selected, logits) = match step {
        Ok(step) => step,
        Err(error) => {
            tracing::warn!("decode step failed: {error:#}");
            for request in active.drain(..) {
                if let Some(shared) = shared.as_mut() { shared.release(request.ticket.id()); }
                let _ = request.job.events.send(Err(NativeFailure::Worker(format!("{error:#}"))));
                release(family, cache, free_kda, free_slots, &request.placement, request.slot);
            }
            return Ok(None);
        }
    };
    let timer = Instant::now();
    let mut offset = 0;
    let mut round = Kept::default();
    let caching = cache.enabled();
    let before: Vec<usize> = active.iter().map(|a| a.history.len()).collect();
    // Per request: rows executed, accepted inputs and whether verification stopped short of a miss.
    let mut verified: Vec<(usize, usize, bool)> = vec![(0, 0, false); active.len()];
    let finished: Vec<bool> = active.iter_mut().zip(&sequences).zip(starts.iter().copied()).enumerate()
        .map(|(i, ((request, rows), start))| {
        if let Some(error) = poisoned[i].take() {
            let _ = request.job.events.send(Err(NativeFailure::Worker(error)));
            verified[i] = (rows.len(), 1, true);
            offset += rows.len();
            return true;
        }
        let (_, outcome) = accept_rows(rows, |j| {
            // Rows 0..=j are committed; the token row j produces is next.
            request.placement.len = start + j + 1;
            probe::decode_row(&opened.library, &request.job.probe, &logits, offset + j, request.generated,
                request.history.len());
            let token = take(request.constraint.as_mut(), &selected[offset + j])?;
            let done = request.emit(token)?;
            if done && caching && !request.looped && !probe::cold(&request.job.probe) {
                // A normal finish (the client took the last chunk): the row that
                // produced the last token follows the turn snapshot.
                request.turn = logits.row_host(&opened.library, offset + j).ok();
            }
            Ok((token, done))
        });
        let finished = outcome.unwrap_or_else(|error| {
            let _ = request.job.events.send(Err(NativeFailure::Worker(format!("{error:#}"))));
            true
        });
        let committed = request.placement.len - start;
        verified[i] = (rows.len(), committed, history::finish_censored(finished, committed, rows,
            request.history.last().copied()));
        if !finished || request.turn.is_some() {
            round.keep(i, request.placement.slot, request.slot, offset, start, committed);
        }
        offset += rows.len();
        let (drafted, accepted) = (rows.len() - 1, committed - 1);
        request.counts[0] += 1;
        request.counts[1] += drafted;
        request.counts[2] += accepted;
        finished
    }).collect();
    lane.stats.output_tokens += active.iter().zip(&before)
        .map(|(a, &n)| a.history.len().saturating_sub(n) as u64).sum::<u64>();
    lane.stats.drafted_tokens += verified.iter().map(|r| r.0.saturating_sub(1) as u64).sum::<u64>();
    lane.stats.accepted_drafts += verified.iter().map(|r| r.1.saturating_sub(1) as u64).sum::<u64>();
    lane.emit_s += timer.elapsed().as_secs_f64();
    // Over BMS pages, seal every page this round's host commits completed (at most one per
    // request: the verify clamp), on the engine stream before the drafter commit, the next step,
    // a turn snapshot or any release.
    if bms {
        engine.seal_committed(&active.iter().zip(&starts).map(|(a, &start)| (&a.placement, start)).collect::<Vec<_>>())?;
    }
    let timer = Instant::now();
    // Release the round-level map pin right before `Commit::publish` ticks the step-boundary
    // swap coordinator; verify's non-blocking GPU completion fence protects evicted slots.
    expert_round.disarm();
    lanes::commit(&mut Commit { engine, drafter, spec, commits: &round.commits, context: &round.context, kept: &round.requests,
        active: &mut *active }).await?;
    lane.verify_s += timer.elapsed().as_secs_f64();
    if let Some(policy) = shared.as_mut() {
        let outcomes: Vec<_> = active.iter().zip(&verified).map(|(a, &(rows, accepted, censored))|
            history::outcome(a.ticket.id(), rows, accepted.max(1), censored)).collect();
        policy.observe_timed(&outcomes, Some(history::RoundTiming::since(tally.lane(),
            tally.started(), lane.draft_s - draft0, step_ms / 1e3, starts.clone())));
    }
    if let Some(trace) = trace.as_mut() {
        lane.trace_round += 1;
        let line = crate::shared::speculation_trace::record! {
            round: lane.trace_round, spec: spec,
            request_ids: active.iter().map(|a| a.ticket.id()).collect::<Vec<_>>(),
            starts: starts.clone(),
            prompt_ids: active.iter().zip(&starts).map(|(a, &start)|
                (a.counts[0] == 1).then(|| a.history[..start].to_vec())).collect::<Vec<_>>(),
            lengths: sequences.iter().map(|s| s.len() - 1).collect::<Vec<_>>(),
            accepted: verified.iter().map(|v| v.1.saturating_sub(1)).collect::<Vec<_>>(),
            neural_tokens: drafted.iter().map(|d| d.as_ref().map(|d| d.tokens.clone())).collect::<Vec<_>>(),
            // DFlash2 selector [margin, best probability, entropy, rank] per drafted token.
            neural_features: drafted.iter().map(|d| d.as_ref().map(|d| d.features.clone())).collect::<Vec<_>>(),
            copy_windows: copy_windows,
            verify_tokens: sequences.clone(),
            committed_tokens: active.iter().zip(&before).map(|(a, &n)| a.history[n..].to_vec()).collect::<Vec<_>>(),
            finished: finished.clone(),
        };
        if let Err(error) = trace.write(line) {
            tracing::warn!(%error, "GLM Flash speculation trace write failed");
        }
    }
    let mut trace_members = trace.as_ref().map(|_| Vec::with_capacity(active.len()));
    for (i, request) in active.iter().enumerate() {
        let emitted = &request.history[before[i]..];
        let verified_draft_len = sequences[i].len() - 1;
        let forced_unaccepted = if want_forced_trace {
            crate::shared::constraints::count_forced_unaccepted_tokens(
                raw_forced.get(i).map_or(&[], Vec::as_slice),
                &shaped_round.pre_truncation[i],
                emitted,
            )
        } else {
            0
        };
        crate::shared::constraints::record_round_stats(
            round_meta[i].grammar_kind != crate::shared::constraints::GrammarKind::None,
            shaped_round.truncations[i].reason,
            raw_all_masks_none[i],
            forced_unaccepted,
        );
        if let Some(members) = trace_members.as_mut() {
            members.push(crate::shared::constraints::ConstrainedMemberTrace {
                id: request.ticket.id(),
                grammar_kind: round_meta[i].grammar_kind,
                stop_ids: request.job.stop_token_ids.clone(),
                min_tokens: request.job.min_tokens,
                ignore_eos: request.job.ignore_eos,
                remaining_capacity: round_meta[i].remaining_capacity,
                in_reasoning: round_meta[i].in_reasoning,
                phase: round_meta[i].phase,
                raw_draft_len: shaped_round.raw_draft_len[i],
                verified_draft_len,
                accepted_drafts: verified[i].1.saturating_sub(1),
                truncation_reason: shaped_round.truncations[i].reason,
                grammar_truncated_at: shaped_round.truncations[i].truncated_at,
                grammar_truncated_source: shaped_round.truncated_sources[i],
                all_masks_none: raw_all_masks_none[i],
                forced_unaccepted_tokens: forced_unaccepted,
            });
        }
        // Pass pre-truncation proposal so grammar truncation never inflates apparent acceptance.
        tally.member(&request.ticket, &shaped_round.pre_truncation[i], verified_draft_len, emitted,
            request.constraint.is_some(), finished[i]);
    }
    if let (Some(trace), Some(members)) = (trace.as_ref(), trace_members) {
        crate::shared::constraints::emit_round_trace(trace, "glm5_flash", tally.lane(), members);
    }
    tally.end(|| {
        let engine_now = *engine.profile.borrow();
        let gpu = |i: usize| engine_before.map_or(f64::NAN, |before| 1e6 * (engine_now[i] - before[i]));
        vec![("draft", 1e6 * (lane.draft_s - draft0)), ("plan", plan_us), ("verify", 1e3 * step_ms),
            ("emit", 1e6 * (lane.emit_s - emit0)), ("commit", 1e6 * (lane.verify_s - verify0) - 1e3 * step_ms),
            ("gpu", gpu(0)), ("experts", gpu(1)), ("head", gpu(2))]
    });
    Ok(Some(finished))
}

/// What a prefill round's chunks share: the engine, the prefix family, whether the cache retains
/// snapshots, and the first-prefill memory boundaries.
#[derive(Clone, Copy)]
struct PrefillCx<'r, 'e, 'a> {
    engine: &'e GlmfEngine<'a>,
    library: &'r cuteafd_ffi::NativeLibrary,
    family: &'r GlmfPrefix<'e, 'a>,
    caching: bool,
    first_prefill_seen: &'r std::cell::Cell<[bool; 2]>,
    memory_boundaries: &'r std::cell::RefCell<Vec<serde_json::Value>>,
    offer: &'r dyn Fn() -> Result<()>,
}

/// One chunk of prompt `p` through its own pass (a lane wave where Spark prefill runs in lanes):
/// the first token after its last chunk, the chunk's drafter context, its snapshot points.
fn prefill_chunk<'a>(cx: &PrefillCx<'_, '_, 'a>, selector: &mut TokenSelector<'_>,
    cache: &mut GlmfCache<'a>, p: &mut Prefill<'_>) -> Result<Chunk> {
    let PrefillCx { engine, library, family, caching, first_prefill_seen, memory_boundaries, offer } = *cx;
    let drafter = engine.drafter.as_ref();
    if p.done == p.tokens.len() {
        return Ok(Chunk::Done);
    }
    if p.job.events.is_closed() {
        p.cancelled = true;
        anyhow::bail!("client went away");
    }
    offer()?;
    let timer = Instant::now();
    crate::shared::phase_stats::GLOBAL.record_first_chunk_wait(p.chunks, p.started, timer);
    let end = chunk_end(p);
    let draft_end = draft_context_end(p, p.placement.len);
    let chunk = &p.tokens[p.done..end];
    // One sample around the first text and first media prefill only;
    // no extra synchronization and no steady-state decode sampling.
    let media_index = usize::from(!p.media.spans().is_empty());
    let memory_before = first_prefill_sample(&first_prefill_seen, media_index != 0, prefill_memory_sample);
    let (result, phases) = isolated_phases(&engine.profile, || -> Result<()> {
        let start = p.placement.len;
        let decode = cold_replay_decode(&p.job.probe, p.chunks);
        let units = crate::shared::prefill_pipeline::PrefillUnitObserver::begin();
        let logits = if decode {
            // Text replay must use serving's captured/fused decode, not eager scoring arithmetic.
            // Over BMS pages the replayed rows run as pieces that each end in the page their first
            // row opens, each sealed after its commit.
            let pieces: Vec<_> = crate::shared::bms_seal::append_pieces(start..start + chunk.len(), engine.bms_pages()).collect();
            anyhow::ensure!(pieces.len() == 1 || end != p.tokens.len(),
                "a BMS cold replay's last decode step of {} rows at {start} crosses a page end", chunk.len());
            let mut logits = None;
            for piece in pieces {
                let chunk = &chunk[piece.start - start..piece.end - start];
                let before = p.placement.len;
                logits = if p.media.spans().is_empty() {
                    engine.verify_device(&mut [(&mut p.placement, chunk.len())], chunk, false)?
                } else {
                    engine.verify_media_device(&mut [(&mut p.placement, chunk.len())], chunk, &p.media)?
                };
                engine.seal_committed(&[(&p.placement, before)])?;
            }
            logits
        } else {
            first_prefill(std::iter::once((p.job.prefill_timing.as_deref(), p.chunks)));
            engine.prefill_draft_chunk(&mut p.placement, chunk, Some(&p.media), draft_end)?
        };
        let units = (!decode).then(|| units.finish().unwrap_or(1));
        if end == p.tokens.len() {
            // The first token, while this prompt's logits are the workspace's.
            let logits = logits.context("prefill produced no logits")?;
            if caching && !probe::cold(&p.job.probe) && p.resume < p.tokens.len() {
                p.prompt_row = Some(logits.row_host(library, 0)?);
            }
            if let Some(units) = units {
                probe::prefill_units(&p.job.probe, units);
            }
            if probe::wants_first(&p.job.probe) {
                probe::device_rows(library, &p.job.probe, &logits, 0, 1, p.tokens.len())?;
            }
            let mut batch = SelectBatch::default();
            batch.push_next_with_stop(
                p.job.sampling, p.constraint.as_mut(), p.placement.len as u64,
                engine.cfg.vocab_size, &p.job.stop_token_ids, p.job.stop_policy(),
            )?;
            let selected = selector.select(&logits, &batch)?;
            let first = take(p.constraint.as_mut(), &selected[0])?;
            p.first = Some(first);
        }
        // The chunk's tapped tail becomes drafter context before the next step.
        if let (Some(drafter), Some(slot)) = (drafter, p.slot) {
            let n = chunk.len().min(TAP_ROWS);
            let first = start + chunk.len() - n;
            if drafter.retain_context_chunk(first..first + n, draft_end) {
                drafter.update(&(0..n).map(|r| ContextRow { tap_row: r, slot, position: first + r })
                    .collect::<Vec<_>>())?;
            }
        }
        Ok(())
    });
    if let Some(before) = memory_before {
        let boundary = serde_json::json!({"kind": if media_index == 0 { "first-text-prefill" } else { "first-media-prefill" },
            "rows": chunk.len(), "success": result.is_ok(), "before": before,
            "after": prefill_memory_sample(),
            "scope": "first prefill engine/selection/drafter work on serving thread; no extra synchronization; media encoder preparation precedes this boundary"});
        tracing::info!(report = %boundary, "GLM Flash first prefill memory boundary");
        memory_boundaries.borrow_mut().push(boundary);
    }
    p.done += chunk.len();
    add_phases(&mut p.phases, phases);
    p.busy += timer.elapsed().as_secs_f64();
    p.ticket.prefill(chunk.len(), p.chunks, p.plan.chunks.len(), timer);
    result?;
    prefix_state_probe(engine, family, &p.placement, &p.job.probe, "prefilled")?;
    capture_points(family, cache, p);
    p.chunks += 1;
    Ok(if p.done == p.tokens.len() { Chunk::Done } else { Chunk::More })
}

fn draft_context_end(p: &Prefill<'_>, start: usize) -> usize {
    crate::shared::speculation::next_context_frontier(p.tokens.len(),
        &p.plan.points.iter().map(|&(_, point)| point).collect::<Vec<_>>(), start)
}

/// Intermediate snapshot points prompt `p`'s current chunk ends at.
fn capture_points<'a>(family: &GlmfPrefix<'_, 'a>, cache: &mut GlmfCache<'a>, p: &Prefill<'_>) {
    for &(_, point) in p.plan.points.iter().filter(|&&(chunk, _)| chunk == p.chunks && !probe::cold(&p.job.probe)) {
        cache.capture_session(p.ticket.session());
        if let Err(error) = cache.capture_media(family, SnapshotKind::Prompt, &p.keys.tokens()[..point],
            p.keys.spans(), &p.placement, After::default()) {
            tracing::warn!("snapshot point {point} not retained: {error:#}");
        }
    }
}

impl StepPrompt for Prefill<'_> {
    fn probe(&self) -> &probe::ProbeRef { &self.job.probe }
    fn chunk_rows(&self) -> usize { chunk_end(self) - self.done }
    fn packs(&self) -> bool { packs(self) }
}

/// Whether prompt `p`'s next chunk may run in a packed pass (`--prefill-packing`): still prefilling
/// with its client there, no media (its rows' embeddings are injected by its own pass), and not a
/// cold probe's replayed decode step.
fn packs(p: &Prefill<'_>) -> bool {
    packs_chunk(!p.job.events.is_closed(), p.tokens.len() - p.done, p.logits.is_some(), !p.media.spans().is_empty(),
        cold_replay_decode(&p.job.probe, p.chunks))
}

/// [`packs`] from a prompt's state: its client is there, rows are left, no whole-prompt hit's
/// retained logits, no media, and its next chunk is not a cold probe's replayed decode step.
fn packs_chunk(client: bool, left: usize, retained: bool, media: bool, replay_decode: bool) -> bool {
    client && left > 0 && !retained && !media && !replay_decode
}

/// Whether prompt `next` may join `group` in one packed pass (`--prefill-packing`): every member
/// [`packs`], and every member's next chunk fits the pass.
fn packable<'a>(group: &[Prefill<'a>], next: &Prefill<'a>, limits: &packing::Limits) -> bool {
    let chunk = |p: &Prefill<'a>| (p.placement.len, chunk_end(p) - p.done);
    packs(next) && group.iter().all(packs)
        && packing::fits(&group.iter().chain([next]).map(chunk).collect::<Vec<_>>(), limits)
}

/// One past the last token of prompt `p`'s next chunk.
fn chunk_end(p: &Prefill<'_>) -> usize {
    p.plan.chunks.get(p.chunks).copied().unwrap_or(p.tokens.len())
}

/// The next chunk of every prompt of `group` in one packed pass (`--prefill-packing`,
/// `GlmfEngine::prefill_packed`): each prompt's first token, prompt row, drafter context and
/// snapshot points as its own chunk takes them.
fn prefill_group<'a>(cx: &PrefillCx<'_, '_, 'a>, selector: &mut TokenSelector<'_>,
    cache: &mut GlmfCache<'a>, group: &mut [Prefill<'_>]) -> Vec<Result<Chunk>> {
    if let Err(error) = (cx.offer)() {
        let reason = error.to_string();
        return group.iter().map(|_| Err(anyhow::anyhow!(reason.clone()))).collect();
    }
    let engine = cx.engine;
    let timer = Instant::now();
    for p in group.iter() {
        crate::shared::phase_stats::GLOBAL.record_first_chunk_wait(p.chunks, p.started, timer);
    }
    let ends: Vec<usize> = group.iter().map(chunk_end).collect();
    let rows: usize = group.iter().zip(&ends).map(|(p, &end)| end - p.done).sum();
    let memory_before = first_prefill_sample(cx.first_prefill_seen, false, prefill_memory_sample);
    let (result, phases) = isolated_phases(&engine.profile, || -> Result<Vec<Result<()>>> {
        let draft_ends = group.iter().map(|p| draft_context_end(p, p.done)).collect::<Vec<_>>();
        let mut sequences = Vec::with_capacity(group.len());
        let mut firsts = Vec::with_capacity(group.len());
        for (p, &end) in group.iter_mut().zip(&ends) {
            let Prefill { job, constraint, tokens, done, resume, placement, first, prompt_row, .. } = p;
            let len = tokens.len();
            sequences.push((placement, &tokens[*done..end]));
            firsts.push((&*job, constraint, first, prompt_row, *resume, len, end, p.chunks));
        }
        first_prefill(firsts.iter().map(|(job, .., chunks)| (job.prefill_timing.as_deref(), *chunks)));
        let ((segments, outcomes), units) = crate::shared::qwen::scheduler::observe_prefill(|| {
            engine.prefill_packed_draft_ends(&mut sequences, &draft_ends, &mut |i, logits| {
                let (job, constraint, first, prompt_row, resume, len, end, _) = &mut firsts[i];
                if *end < *len {
                    return Ok(Ok(()));
                }
                // The first token, while this prompt's logits are the workspace's. The device work
                // (the row download, the selection) is the pass's: its failure fails every member.
                // The prompt's probe, grammar mask and token are its own: they fail it alone.
                if cx.caching && !probe::cold(&job.probe) && *resume < *len {
                    **prompt_row = Some(logits.row_host(cx.library, 0)?);
                }
                if probe::wants_first(&job.probe) {
                    probe::device_rows(cx.library, &job.probe, &logits, 0, 1, *len)?;
                }
                let mut batch = SelectBatch::default();
                if let Err(error) = batch.push_next_with_stop(
                    job.sampling, constraint.as_mut(), *end as u64,
                    engine.cfg.vocab_size, &job.stop_token_ids, job.stop_policy(),
                ) {
                    return Ok(Err(error));
                }
                let selected = selector.select(&logits, &batch)?;
                Ok(take(constraint.as_mut(), &selected[0]).map(|token| **first = Some(token)))
            })
        })?;
        drop((sequences, firsts));
        for ((p, &end), outcome) in group.iter().zip(&ends).zip(&outcomes) {
            if outcome.is_ok() && end == p.tokens.len() {
                probe::prefill_units(&p.job.probe, units);
            }
        }
        // Each healthy prompt's tapped tail becomes its drafter context before the next step (a
        // failed prompt's slot is released with its placement).
        if let Some(drafter) = engine.drafter.as_ref() {
            for (((p, segment), &end), outcome) in group.iter().zip(&segments).zip(&ends).zip(&outcomes) {
                if let (Some(slot), true) = (p.slot, outcome.is_ok()) {
                    let n = segment.tap_rows;
                    if drafter.retain_context_chunk(end - n..end, draft_context_end(p, p.done)) {
                        drafter.update(&(0..n).map(|r| ContextRow { tap_row: segment.tap_offset + r, slot,
                            position: end - n + r }).collect::<Vec<_>>())?;
                    }
                }
            }
        }
        Ok(outcomes)
    });
    if let Some(before) = memory_before {
        // The first text prefill's boundary, around the packed pass.
        let boundary = serde_json::json!({"kind": "first-text-prefill", "rows": rows, "packed_prompts": group.len(),
            "success": result.as_ref().is_ok_and(|outcomes| outcomes.iter().all(Result::is_ok)),
            "before": before, "after": prefill_memory_sample(),
            "scope": "first prefill engine/selection/drafter work on serving thread; no extra synchronization; media encoder preparation precedes this boundary"});
        tracing::info!(report = %boundary, "GLM Flash first prefill memory boundary");
        cx.memory_boundaries.borrow_mut().push(boundary);
    }
    // One pass for the group: its time and phases split among the prompts by their rows.
    let elapsed = timer.elapsed().as_secs_f64();
    let shares = row_shares(&group.iter().zip(&ends).map(|(p, &end)| end - p.done).collect::<Vec<_>>());
    for ((p, &end), share) in group.iter_mut().zip(&ends).zip(shares) {
        let rows = end - p.done;
        p.done = end;
        add_phases(&mut p.phases, phases.map(|seconds| seconds * share));
        p.busy += elapsed * share;
        p.packed += 1;
        p.ticket.prefill(rows, p.chunks, p.plan.chunks.len(), timer);
    }
    let outcomes = member_outcomes(group.len(), result);
    group.iter_mut().zip(outcomes).map(|(p, outcome)| {
        outcome?;
        capture_points(cx.family, cache, p);
        p.chunks += 1;
        Ok(if p.done == p.tokens.len() { Chunk::Done } else { Chunk::More })
    }).collect()
}

/// Each member's outcome of a packed pass ([`prefill_group`]): a failure the pass shares (the
/// engine's step or head, a selection, the drafter's context) fails every member; otherwise each
/// member has its own, so one prompt's grammar or sampling failure leaves the others' first
/// tokens, drafter context and snapshot points as their own passes would.
use crate::shared::prefill_packing::{member_outcomes, row_shares};

/// Always attach to an installed process-wide paired `GpuTurn` even if a
/// `--split-device` launch fell back to 1 card after P2P probing, because
/// co-resident sidecars already hold the process turn and require an attached
/// primary scheduler.
fn resolve_scheduler_gpu_turn(
    media_turn: Option<std::sync::Arc<crate::shared::gpu_turn::GpuTurn>>,
) -> Option<std::sync::Arc<crate::shared::gpu_turn::GpuTurn>> {
    media_turn.or_else(crate::shared::gpu_turn::process_paired_turn)
}

#[cfg(test)]
mod lane_tests {
    #[test]
    fn decode_runs_as_lane_zero_of_a_shared_lane_set() {
        let source = include_str!("serve.rs");
        let schedule = source.split_once("\nfn schedule(").unwrap().1
            .split_once("\n/// Lane-owned decode state").unwrap().0;
        // One lane (`LaneSupport::One`): every decode round, and only it, runs on the set.
        assert_eq!(schedule.matches("lanes.run_one(|lease| decode_round(lease,").count(), 1);
        assert!(!schedule.contains("lanes.run(") && !schedule.contains("lanes.join("));
        assert!(!schedule.contains("engine.verify_device(&mut rows,"), "no private decode round remains");
        let round = source.split_once("\nasync fn decode_round").unwrap().1
            .split_once("\n/// What a prefill round's chunks share").unwrap().0;
        assert!(round.contains("console::Step::begin(lease.index())"));
        assert!(round.contains("lanes::commit(&mut Commit {"));
        // The KDA replay and drafter update are the commit's halves, not inline calls.
        assert!(!round.contains("engine.commit(") && !round.contains("drafter.update("));
    }

    #[test]
    fn every_ended_request_releases_its_draft_policy_ticket_and_ready_logs_once() {
        let source = include_str!("serve.rs");
        let round = source.split_once("\nasync fn decode_round").unwrap().1
            .split_once("\n/// What a prefill round's chunks share").unwrap().0;
        let failed = round.split_once("decode step failed").unwrap().1.split_once("return Ok(None);").unwrap().0;
        assert!(failed.contains("shared.release(request.ticket.id())"));
        assert_eq!(source.matches(concat!("memory_report::log", "(")).count(), 1);
        assert!(!source.contains(concat!("system_fingerprint: ", "None")));
    }

    #[test]
    fn text_decode_scoring_uses_production_verify_device_not_forced_eager() {
        let serve = include_str!("serve.rs");
        let scoring = serve.split_once("let scored = probe::score(").unwrap().1
            .split_once("if let Err(stall) = turn.check()").unwrap().0;
        assert!(scoring.contains("if request_media.spans().is_empty() {\n                            engine.verify_device("),
            "text scoring must route through production verify_device so bucketed *_live graphs are exercised");
        let engine = include_str!("engine.rs");
        let vmd = engine.split_once("pub fn verify_media_device(").unwrap().1
            .split_once("pub fn verify_timing_device(").unwrap().0;
        assert!(vmd.contains("let has_media = !media.spans().is_empty();")
            && vmd.contains("has_media.then_some(media), has_media"),
            "verify_media_device must only force eager when media spans are present");
    }
}

#[cfg(test)]
mod ring_tests {
    use super::{draft_capacity, take_ring, ContextRow, Kept};

    #[test]
    fn rings_default_to_one_per_sequence_with_the_draft_batch_within_them() {
        // 16 sequences: 16 rings (4 x 41,943,040 B fewer than the 20 of max(20, 16, 5C/4)).
        assert_eq!(draft_capacity(16, 16, None), (Some(16), 16));
        assert_eq!(draft_capacity(8, 16, None), (Some(8), 8));
        assert_eq!(draft_capacity(64, 16, None), (Some(64), 16));
        assert_eq!(draft_capacity(0, 16, None), (Some(1), 1));
        // Explicit rings stay as given.
        assert_eq!(draft_capacity(16, 16, Some(20)), (Some(20), 16));
        assert_eq!(draft_capacity(4, 16, Some(2)), (Some(2), 16));
    }

    #[test]
    fn a_retained_turn_leaves_its_last_rows_to_the_ring_and_the_recurrent_state() {
        let row = |tap_row, slot, position| ContextRow { tap_row, slot, position };
        let mut round = Kept::default();
        // Request 0 goes on after 2 of its 4 rows, request 2 ended after 3 and keeps its turn, request 3 has no ring.
        round.keep(0, 5, Some(1), 0, 100, 2);
        round.keep(2, 7, Some(0), 6, 2047, 3);
        round.keep(3, 4, None, 9, 30, 1);
        assert_eq!(round, Kept { commits: vec![(5, 0, 2), (7, 6, 3), (4, 9, 1)], requests: vec![0, 2, 3],
            context: vec![row(0, 1, 100), row(1, 1, 101), row(6, 0, 2047), row(7, 0, 2048), row(8, 0, 2049)] });
    }

    #[test]
    fn admissions_without_a_ring_are_counted() {
        let (mut free, mut misses) = (vec![1usize, 0], 0u64);
        assert_eq!(take_ring(&mut free, true, &mut misses), Some(0));
        assert_eq!(take_ring(&mut free, false, &mut misses), None);
        assert_eq!(take_ring(&mut free, true, &mut misses), Some(1));
        assert_eq!(misses, 0);
        assert_eq!(take_ring(&mut free, true, &mut misses), None);
        assert_eq!(misses, 1);
        assert_eq!(take_ring(&mut free, false, &mut misses), None);
        assert_eq!(misses, 1);
    }
}

#[cfg(test)]
mod serve_cli_tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct Parse {
        #[command(flatten)]
        serve: ServeArgs,
    }

    fn parse(extra: &[&str]) -> Result<ServeArgs, clap::Error> {
        Parse::try_parse_from(["test", "--snapshot", "/checkpoint", "--native-lib", "/native"].into_iter()
            .chain(extra.iter().copied())).map(|p| p.serve)
    }

    #[test]
    fn only_plain_prompt_chunks_join_a_packed_pass() {
        assert!(packs_chunk(true, 1, false, false, false));
        // A client that left, nothing left, a whole-prompt hit, media rows (their embeddings are
        // injected by the prompt's own pass) or a cold probe's replayed decode step: its own path.
        assert!(!packs_chunk(false, 1, false, false, false));
        assert!(!packs_chunk(true, 0, false, false, false));
        assert!(!packs_chunk(true, 1, true, false, false));
        assert!(!packs_chunk(true, 1, false, true, false));
        assert!(!packs_chunk(true, 1, false, false, true));
    }

    #[test]
    fn shared_packing_option_alone_controls_packed_admission() {
        use crate::shared::prefill_packing::PackingMode;
        assert_eq!(parse(&[]).unwrap().engine.prefill_packing.unwrap_or_default(), PackingMode::Unrestricted);
        for (name, mode) in [("exact", PackingMode::Exact), ("unrestricted", PackingMode::Unrestricted)] {
            assert_eq!(parse(&["--prefill-packing", name]).unwrap().engine.prefill_packing, Some(mode));
        }
        let source = include_str!("serve.rs");
        assert!(source.contains("let finished = if engine.packs_prefill()"));
    }

    #[test]
    fn decode_graph_buckets_defaults_to_auto_and_accepts_off_escape_hatch() {
        use crate::shared::decode_graph::DecodeGraphBuckets;
        assert_eq!(parse(&[]).unwrap().engine.decode_graph_buckets, DecodeGraphBuckets::Auto);
        assert_eq!(
            parse(&["--decode-graph-buckets", "off"]).unwrap().engine.decode_graph_buckets,
            DecodeGraphBuckets::Off,
        );
    }

}

#[allow(dead_code)]
pub mod auto_vision_tests {
    #[cfg(test)]
    use super::auto_vision;
    #[cfg(test)]
    use cuteafd_loader_plan::plan::MediaMode;
    use serde_json::json;
    use std::path::Path;

    pub const MARKS_IMAGES: &str = "{% for m in messages %}{% for p in m.content %}{% if p.type in ['image','image_url'] %}<boi><img><eoi>{% elif p.type == 'text' %}{{ p.text }}{% endif %}{% endfor %}{% endfor %}<think>";
    pub const TEXT_ONLY: &str = "text-only quant reminder<think>";

    /// The chat files of a GLM 5.3 Flash snapshot: an eight-token vocabulary with the image
    /// markers, `template`, and a config with or without a tower and a declared base model.
    pub fn chat_files(path: &Path, template: &str, tower: bool, base: Option<&str>) {
        let markers = ["<unk>", "<boi>", "<img>", "<eoi>", "</think>", "<tool_call>", "</tool_call>", "<think>"];
        let vocab: serde_json::Map<String, serde_json::Value> = markers.iter().enumerate()
            .map(|(id, token)| (token.to_string(), json!(id))).collect();
        let added: Vec<_> = markers.iter().enumerate().map(|(id, content)| json!({"id":id,
            "content":content,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true})).collect();
        let tokenizer = json!({"version":"1.0","truncation":null,"padding":null,"added_tokens":added,
            "normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,
            "model":{"type":"WordLevel","vocab":vocab,"unk_token":"<unk>"}});
        std::fs::write(path.join("tokenizer.json"), tokenizer.to_string()).unwrap();
        let mut config = json!({"model_type":"glm5_next","vocab_size":8,"image_start_token_id":1,
            "image_token_id":2,"image_end_token_id":3,"eos_token_id":[0]});
        if tower { config["vision_config"] = json!({"depth":24}); }
        if let Some(base) = base { config["base_model"] = json!(base); }
        std::fs::write(path.join("config.json"), config.to_string()).unwrap();
        std::fs::write(path.join("chat_template.jinja"), template).unwrap();
    }

    #[cfg(test)]
    #[test]
    fn auto_serves_text_when_the_checkpoint_template_cannot_mark_images() {
        let temp = tempfile::tempdir().unwrap();
        chat_files(temp.path(), TEXT_ONLY, true, None);
        let (mode, note) = auto_vision(MediaMode::Auto, temp.path(), None).unwrap();
        let note = note.unwrap();
        assert_eq!(mode, MediaMode::Off);
        assert!(note.contains("vision off") && note.contains("does not render image markers")
            && note.contains("no base_model") && note.contains("CHAT_TEMPLATE_FROM=")
            && note.contains(&temp.path().display().to_string()), "{note}");
        // The resolved mode serves the text template; serving the tower still refuses this checkpoint.
        assert!(super::super::media::vision_config(mode, temp.path()).unwrap().is_none());
        let refused = super::GlmEncoding::from_snapshot_for_vision(temp.path(), None, None).unwrap_err().to_string();
        assert!(refused.contains("VISION enabled") && refused.contains("CHAT_TEMPLATE_FROM"), "{refused}");
    }

    #[cfg(test)]
    #[test]
    fn explicit_placement_and_an_explicit_template_source_are_left_to_serving() {
        let temp = tempfile::tempdir().unwrap();
        chat_files(temp.path(), TEXT_ONLY, true, None);
        for mode in [MediaMode::Spark(None), MediaMode::Spark(Some(1)), MediaMode::Rtx(None), MediaMode::Rtx(Some(0)),
            MediaMode::Off] {
            assert_eq!(auto_vision(mode, temp.path(), None).unwrap(), (mode, None));
        }
        // The source is not opened here: serve-glmf validates it, as before.
        assert_eq!(auto_vision(MediaMode::Auto, temp.path(), Some("vendor/flash")).unwrap(), (MediaMode::Auto, None));
        assert_eq!(auto_vision(MediaMode::Auto, temp.path(), Some("/does/not/exist")).unwrap(), (MediaMode::Auto, None));
    }

    #[cfg(test)]
    #[test]
    fn auto_is_unchanged_for_a_usable_template_a_declared_base_model_and_no_tower() {
        let temp = tempfile::tempdir().unwrap();
        chat_files(temp.path(), MARKS_IMAGES, true, None);
        assert_eq!(auto_vision(MediaMode::Auto, temp.path(), None).unwrap(), (MediaMode::Auto, None));
        // A declared base model is serving's to resolve (or to refuse when it is not downloaded).
        chat_files(temp.path(), TEXT_ONLY, true, Some("vendor/flash"));
        assert_eq!(auto_vision(MediaMode::Auto, temp.path(), None).unwrap(), (MediaMode::Auto, None));
        // No tower: no template is read at all, as on a text-only checkpoint today.
        chat_files(temp.path(), TEXT_ONLY, false, None);
        std::fs::remove_file(temp.path().join("chat_template.jinja")).unwrap();
        std::fs::remove_file(temp.path().join("tokenizer.json")).unwrap();
        assert_eq!(auto_vision(MediaMode::Auto, temp.path(), None).unwrap(), (MediaMode::Auto, None));
        // A tower whose chat files cannot be read is an error here, not a silent text launch.
        chat_files(temp.path(), TEXT_ONLY, true, None);
        std::fs::remove_file(temp.path().join("tokenizer.json")).unwrap();
        assert!(auto_vision(MediaMode::Auto, temp.path(), None).is_err());
    }
}

#[cfg(test)]
mod packed_member_tests {
    use super::*;
    use crate::shared::prefill_share::PrefillQueue;
    use crate::shared::token_io::Selected;

    /// A packed member's first token (`take` over its selected row): `token`, or an empty grammar.
    fn first_token(token: Option<u32>) -> Result<()> {
        let row: RowResult = token.map(|token| Selected { token, logprob: None })
            .ok_or(cuteafd_core::TargetSamplingError::EmptyCandidates);
        take(None, &row).map(drop)
    }

    #[test]
    fn a_packed_member_whose_grammar_allows_no_token_fails_alone() {
        // Two healthy prompts around one whose grammar allows no token, in one packed pass.
        let mut queue = PrefillQueue::new(0.2);
        for id in 0..3usize {
            queue.push(id);
        }
        let finished = queue.round_groups(3, |_, _| true, |group| {
            let pass = Ok(group.iter().map(|&id| first_token((id != 1).then_some(9))).collect());
            member_outcomes(group.len(), pass).into_iter().map(|outcome| outcome.map(|()| Chunk::Done)).collect()
        });
        let outcomes: Vec<(usize, Option<String>)> = finished.into_iter()
            .map(|(id, outcome)| (id, outcome.err().map(|e| format!("{e:#}")))).collect();
        assert_eq!(outcomes, [(0, None), (1, Some("sampling: EmptyCandidates".into())), (2, None)]);
    }

    #[test]
    fn shared_failure_or_malformed_outcomes_fail_every_member() {
        let all = member_outcomes(3, Err(anyhow::anyhow!("head failed")));
        assert_eq!(all.iter().map(|o| o.as_ref().unwrap_err().to_string()).collect::<Vec<_>>(),
            vec!["packed prefill of 3 prompts: head failed"; 3]);
        let short = member_outcomes(3, Ok(vec![Ok(())]));
        assert_eq!(short.iter().map(Result::is_ok).collect::<Vec<_>>(), [false, false, false]);
    }

    #[test]
    fn a_packed_pass_is_timed_by_each_members_rows() {
        assert_eq!(row_shares(&[30, 10]), [0.75, 0.25]);
        assert_eq!(row_shares(&[1, 1, 2]), [0.25, 0.25, 0.5]);
        assert_eq!(row_shares(&[0, 0]), [0.5, 0.5]);
    }
}

#[cfg(test)]
mod censor_tests {
    use super::*;

}

#[cfg(test)]
mod verify_rows_tests {
    use super::*;

    const VOCAB: u32 = 16;

    fn mix(mut x: u64) -> u64 {
        x ^= x >> 33;
        x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
        x ^= x >> 33;
        x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
        x ^ (x >> 33)
    }

    fn digest(context: &[u32]) -> u64 {
        context.iter().fold(0x9e37_79b9_7f4a_7c15, |h, &t| mix(h ^ u64::from(t)))
    }

    /// The target's logits for the row after `context`.
    fn target_logits(context: &[u32]) -> Vec<f32> {
        let h = digest(context);
        (0..VOCAB).map(|t| (mix(h ^ u64::from(t)) % 1000) as f32 / 100.0).collect()
    }

    /// The served greedy selection of a row.
    fn greedy(context: &[u32]) -> u32 {
        cuteafd_core::TargetSamplingParams::greedy().select_token(&target_logits(context), None, context.len() as u64)
            .unwrap() as u32
    }

    /// Seven drafts after `context` and the drafter's probability of each: the target's own
    /// tokens, but a wrong one where the drafter guesses, with likelihoods that vary by row.
    fn drafts(context: &[u32]) -> (Vec<u32>, Vec<f32>) {
        let mut ctx = context.to_vec();
        let (mut tokens, mut probs) = (Vec::new(), Vec::new());
        for _ in 0..7 {
            let h = mix(digest(&ctx) ^ 0x5eed);
            let wrong = h % 5 == 0;
            let token = if wrong { (greedy(&ctx) + 1) % VOCAB } else { greedy(&ctx) };
            probs.push(if wrong { 0.4 } else { 0.6 + (h % 40) as f32 / 100.0 });
            tokens.push(token);
            ctx.push(token);
        }
        (tokens, probs)
    }

    /// `streams` sequences decoded by speculative steps under a 64-row budget until
    /// each has `tokens` tokens: the emitted tokens (rows from [`accept_rows`], every row's
    /// selection the target's greedy token) and the rows verified.
    fn decode(streams: usize, tokens: usize) -> (Vec<Vec<u32>>, usize) {
        let mut history: Vec<Vec<u32>> = (0..streams as u32).map(|s| vec![s, s * 7 % VOCAB]).collect();
        // The prefill's first token, then every step's.
        let mut next: Vec<u32> = history.iter().map(|h| greedy(h)).collect();
        let mut out: Vec<Vec<u32>> = next.iter().map(|&n| vec![n]).collect();
        let mut verified = 0;
        while out.iter().any(|o| o.len() < tokens) {
            for (h, &n) in history.iter_mut().zip(&next) {
                h.push(n);
            }
            let proposals: Vec<(Vec<u32>, Vec<f32>)> = history.iter().map(|h| drafts(h)).collect();
            let room = verify_room(64, streams);
            let requests: Vec<_> = (0..streams as u64).map(|id| (id, room)).collect();
            let ks = cuteafd_core::DraftHistory::new(cuteafd_core::DrafterSpec { block: 7,
                head: cuteafd_core::HeadScore::None, copy: 0 }, cuteafd_core::DraftControl::Fixed(7)).plan(&requests, 64);
            for (i, ((tokens_i, _), &k)) in proposals.iter().zip(&ks).enumerate() {
                let rows: Vec<u32> = std::iter::once(next[i]).chain(tokens_i[..k].iter().copied()).collect();
                verified += rows.len();
                let start = history[i].clone();
                let (committed, finished) = accept_rows(&rows, |j| {
                    let token = greedy(&[start.as_slice(), &rows[1..=j]].concat());
                    out[i].push(token);
                    Ok((token, false))
                });
                assert!(!finished.unwrap() && committed >= 1);
                history[i].extend_from_slice(&rows[1..committed]);
                next[i] = *out[i].last().unwrap();
            }
        }
        (out.into_iter().map(|mut o| { o.truncate(tokens); o }).collect(), verified)
    }

    #[test]
    fn global_budget_verification_emits_target_greedy_tokens() {
        let (emissions, _) = decode(16, 48);
        for (s, emitted) in emissions.iter().enumerate() {
            let mut context = vec![s as u32, s as u32 * 7 % VOCAB];
            for &token in emitted {
                assert_eq!(token, greedy(&context), "stream {s}");
                context.push(token);
            }
        }
    }

    #[test]
    fn room_leaves_all_remaining_rows_available_to_each_request() {
        assert_eq!([1, 2, 9, 16, 64, 65].map(|s| verify_room(64, s)), [63, 62, 55, 48, 0, 0]);
        assert_eq!([1, 16, 17].map(|s| verify_room(127, s)), [126, 111, 110]);
    }

    #[test]
    fn a_draft_stands_only_while_it_is_the_rows_selection() {
        // Rows: next, then drafts 5, 6, 7; the selections are 5, 6, 8: the third draft goes and
        // the step emits 5, 6 and the correction 8.
        let selections = [5, 6, 8, 9];
        let mut emitted = Vec::new();
        let (committed, finished) = accept_rows(&[4, 5, 6, 7], |j| {
            emitted.push(selections[j]);
            Ok((selections[j], false))
        });
        assert_eq!((committed, finished.unwrap(), emitted), (3, false, vec![5, 6, 8]));
        // A finished request stops at its row; an error finishes it there.
        assert_eq!(accept_rows(&[4, 5, 6], |_| Ok((5, true))).0, 1);
        let (committed, error) = accept_rows(&[4, 5, 6],
            |j| if j == 1 { anyhow::bail!("grammar") } else { Ok((5, false)) });
        assert_eq!((committed, error.unwrap_err().to_string()), (2, "grammar".to_string()));
    }

    #[test]
    fn prefill_probe_records_last_prefill_units_for_multi_unit_seed_and_short_continuation() -> Result<()> {
        use crate::shared::prefill_pipeline::{FfnRoute, PrefillHooks, Unit, prefill_units, run_prefill_units};
        use crate::shared::qwen::scheduler::observe_prefill;
        use cuteafd_api::openai::probe::{Probe, ProbeSpec};

        struct NoopHooks;
        impl PrefillHooks for NoopHooks {
            type Ticket = ();
            fn route(&self, _: usize) -> FfnRoute { FfnRoute::Spark }
            fn begin_unit(&mut self, _: &Unit) -> Result<()> { Ok(()) }
            fn attention(&mut self, _: usize, _: &Unit) -> Result<()> { Ok(()) }
            fn local_ffn(&mut self, _: usize, _: &Unit) -> Result<()> { Ok(()) }
            fn send_experts(&mut self, _: usize, _: &Unit) -> Result<()> { Ok(()) }
            fn land_experts(&mut self, _: usize, _: &Unit, _: ()) -> Result<()> { Ok(()) }
            fn end_unit(&mut self, _: &Unit) -> Result<()> { Ok(()) }
            fn commit_unit(&mut self, _: &Unit) -> Result<()> { Ok(()) }
        }

        let run_glmf_units = |tokens: usize, unit_rows: usize, waves: usize| -> Result<usize> {
            let ((), count) = observe_prefill(|| {
                let units = prefill_units(tokens, unit_rows, waves, 256)?
                    .into_iter().enumerate().map(|(index, rows)| Unit {
                        index, sequence: 0, segments: Vec::new(), rows, layers: 0..2, slot: index % waves, barrier: false,
                    }).collect::<Vec<_>>();
                run_prefill_units(&mut NoopHooks, &units, waves)
            })?;
            Ok(count)
        };

        let seed = Some(Probe::new(ProbeSpec { record_rows: 1, ..ProbeSpec::default() }));
        crate::shared::probe::prefill_units(&seed, run_glmf_units(3 * 2752, 2752, 3)?);
        assert_eq!(seed.as_ref().unwrap().record().last_prefill_units, Some(3));

        let warm = Some(Probe::new(ProbeSpec { record_rows: 1, ..ProbeSpec::default() }));
        crate::shared::probe::prefill_units(&warm, run_glmf_units(64, 2752, 3)?);
        assert_eq!(warm.as_ref().unwrap().record().last_prefill_units, Some(1));

        let packed = Some(Probe::new(ProbeSpec { record_rows: 1, ..ProbeSpec::default() }));
        let ((), packed_units) = observe_prefill(|| Ok(()))?;
        crate::shared::probe::prefill_units(&packed, packed_units);
        assert_eq!(packed.as_ref().unwrap().record().last_prefill_units, Some(1));

        let source = include_str!("serve.rs").split_once("\nfn prefill_chunk").unwrap().1
            .split_once("\n#[cfg(test)]").unwrap().0;
        assert!(source.contains("PrefillUnitObserver::begin()"));
        assert!(source.contains("observe_prefill(|| {\n            engine.prefill_packed_draft_ends("));
        assert_eq!(source.matches("probe::prefill_units(&p.job.probe, units)").count(), 2);
        Ok(())
    }
}

#[cfg(test)]
mod prefill_step_tests {
    use super::*;

    #[test]
    fn a_probed_prompt_reports_every_prefill_step_that_ran_it() {
        crate::test_support::check_reported_prefill_steps(|job, tokens, resume, plan, lease| {
            let keys = MediaKeys::new(&tokens, 2, &[]).unwrap();
            let media = RequestMedia::new(Vec::new(), 1, tokens.len()).unwrap();
            let mut placement = GlmfPlacement::new(Vec::new(), 0);
            placement.len = resume;
            Prefill { job, constraint: None, tokens, keys, media, done: resume, resume, plan, chunks: 0,
                cancelled: false, placement, capacity: 0, lease, slot: None, logits: None, first: None,
                prompt_row: None, started: Instant::now(), busy: 0.0, phases: [0.0; 3], packed: 0,
                ticket: console::Ticket::new(0, 0, None) }
        }, |p| {
            p.done = p.plan.chunks[p.chunks];
            p.chunks += 1;
        });
    }
}

#[cfg(test)]
mod constrained_spec_tests {
    use super::*;

    const VOCAB: usize = 16;

    fn byte_tokenizer() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        let vocab: serde_json::Map<String, serde_json::Value> = (0..VOCAB)
            .map(|id| (((b'a' + id as u8) as char).to_string(), serde_json::json!(id)))
            .collect();
        std::fs::write(
            dir.path().join("tokenizer.json"),
            serde_json::json!({
                "version": "1.0",
                "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "a" }
            })
            .to_string(),
        )
        .unwrap();
        dir
    }

    fn make_active(
        dir: &tempfile::TempDir,
        id: u64,
        sampling: cuteafd_core::TargetSamplingParams,
        max_tokens: usize,
        ignore_eos: bool,
        min_tokens: usize,
        stop_token_ids: Vec<u32>,
        constraint: Option<crate::shared::constraints::State<'static>>,
    ) -> (Active<'static>, mpsc::UnboundedReceiver<Result<InferenceChunk, NativeFailure>>) {
        let (events, rx) = mpsc::unbounded_channel();
        let job = NativeRequest {
            prefill_timing: None,
            prompt: String::new(),
            literal_spans: Vec::new(),
            constraint: None,
            images: Vec::new(),
            image_groups: Vec::new(),
            media: Vec::new(),
            audio: Vec::new(),
            max_tokens,
            ignore_eos,
            min_tokens,
            sampling,
            stop_token_ids,
            events,
            probe: None,
            usage: None,
            prefix_cache_source: Default::default(),
            finish_detail: Default::default(),
        };
        let loop_abort = crate::shared::loop_abort::LoopAbortConfig { run: 0, copies: 8, fast_span: 0, fast_copies: 8 }
            .guard(job.finish_detail.clone(), 1);
        let lease = cuteafd_engine::reserve::KvReserve::new(
            cuteafd_engine::reserve::ReserveConfig::new(16_384, 0, -1, 1_000_000).unwrap(),
            1,
        )
        .lease(0, 64, 1, usize::MAX)
        .unwrap();
        let decoder = cuteafd_loader_io::streaming_token_decoder(dir.path(), false).unwrap();
        let mut placement = GlmfPlacement::new(vec![0], id as i32);
        placement.len = 4;
        placement.kda_len = 4;
        (
            Active {
                job,
                history: vec![2; 4],
                keys: MediaKeys::new(&[2; 4], VOCAB as u32, &[]).unwrap(),
                _media: RequestMedia::new(Vec::new(), 1, 4).unwrap(),
                slot: Some(id as usize),
                digest: DIGEST_SEED,
                counts: [0; 4],
                constraint,
                placement,
                draft_from: 0,
                turn: None,
                capacity: 256,
                lease,
                next: 2,
                decoder,
                generated: 0,
                buffered: 0,
                started: Instant::now(),
                ticket: console::Ticket::new(id, 0, None),
                loop_abort,
                looped: false,
            },
            rx,
        )
    }

    fn row_logits(slot: usize, pos: usize) -> Vec<f32> {
        let mut logits = vec![-10.0f32; VOCAB];
        let top = (slot * 5 + pos * 3) % VOCAB;
        logits[top] = 6.0;
        logits[(top + 1) % VOCAB] = 5.3;
        logits[(top + 2) % VOCAB] = 4.7;
        for t in 0..VOCAB {
            logits[t] = logits[t].max(2.0 + ((slot + pos + t) % 5) as f32 * 0.2);
        }
        logits
    }

    #[test]
    fn glm5_flash_constrained_spec_matches_decode_bitwise_and_reports_pre_truncation_proposals() {
        let src = include_str!("serve.rs");
        let code = src.split("\n#[cfg(test)]\nmod lane_tests").next().unwrap();
        assert!(code.contains("tally.member(&request.ticket, &shaped_round.pre_truncation[i],"));
        assert!(!code.contains("let proposal = &sequences[i][1..];"));

        let dir = byte_tokenizer();
        let eos = 15u32;
        let sampled = cuteafd_core::TargetSamplingParams::new(0.8, 0.9, Some(40), 0.05, 1289).unwrap();

        let run_c4 = |sampling: cuteafd_core::TargetSamplingParams, drafts_on: bool| -> Vec<(Vec<u32>, InferenceFinishReason, bool)> {
            let mut active = Vec::new();
            let mut rxs = Vec::new();
            let specs = [
                (12, false, 0, vec![eos], Some(crate::shared::constraints::State::scripted_for_test(VOCAB, vec![eos], vec![5, 7, 9, 11]).with_reasoning_close_for_test(5))),
                (10, true, 4, vec![eos], Some(crate::shared::constraints::State::scripted_for_test(VOCAB, vec![eos], vec![4]))),
                (10, false, 3, vec![eos], None),
                (10, false, 0, vec![eos], None),
            ];
            for (slot, (max_t, ign, min_t, stops, constraint)) in specs.into_iter().enumerate() {
                let (req, rx) = make_active(&dir, slot as u64 + 1, sampling, max_t, ign, min_t, stops, constraint);
                active.push(req);
                rxs.push(rx);
            }
            let mut policy = drafts_on.then(|| DraftPolicy::new(Default::default(), 4, cuteafd_core::HeadScore::None));
            let mut done_flags = vec![false; 4];

            for round in 0..32usize {
                let live: Vec<usize> = (0..4).filter(|&i| !done_flags[i]).collect();
                if live.is_empty() { break; }
                let mut proposals: Vec<Vec<u32>> = live.iter().map(|&i| {
                    if !drafts_on { return Vec::new(); }
                    let pos = active[i].placement.len;
                    match (i, round % 3) {
                        (0, 0) => vec![14, 7, 9, 11],
                        (0, _) => vec![5, 7, 9, 11][active[i].generated.min(4)..].to_vec(),
                        (1, _) if active[i].constraint.is_some() => vec![4, eos, 3, 2],
                        _ => (0..4).map(|k| ((i * 5 + (pos + k + 1) * 3) % VOCAB) as u32).collect(),
                    }
                }).collect();
                let shaped_round = if let Some(policy) = policy.as_mut() {
                    let reqs: Vec<_> = live.iter().map(|&i| (active[i].ticket.id(), active[i].job.max_tokens.saturating_sub(active[i].generated + 1))).collect();
                    let _ = policy.plan(&reqs, 10);
                    let mut props: Vec<_> = live.iter().zip(proposals.iter_mut()).map(|(&i, tokens)| Proposal {
                        id: active[i].ticket.id(), tokens, head: None, history: &active[i].history,
                        greedy: active[i].job.sampling.is_greedy(), constraint: active[i].constraint.as_ref(),
                    }).collect();
                    policy.shape(&mut props, 10)
                } else {
                    crate::shared::draft::history::ShapedRound::empty(live.len())
                };
                let sequences: Vec<Vec<u32>> = live.iter().zip(&proposals)
                    .map(|(&i, p)| std::iter::once(active[i].next).chain(p.iter().copied()).collect()).collect();
                if drafts_on && round == 0 {
                    assert!(shaped_round.pre_truncation[0].len() > sequences[0].len() - 1);
                }

                let mut batch = crate::shared::token_io::TracedSelectBatch::new(true);
                for (&i, rows) in live.iter().zip(&sequences) {
                    let a = &active[i];
                    let err = batch.push_sequence_isolated_with_stop(
                        a.job.sampling, a.constraint.as_ref(), rows, a.placement.len as u64 + 1,
                        VOCAB, &a.job.stop_token_ids, a.generated, a.job.stop_policy(),
                    );
                    assert!(err.is_none());
                }

                let mut row_idx = 0usize;
                let mut outcomes = Vec::new();
                for (&i, rows) in live.iter().zip(&sequences) {
                    let start = active[i].placement.len;
                    let (_, outcome) = accept_rows(rows, |j| {
                        active[i].placement.len = start + j + 1;
                        let sel_row = &batch.batch.rows[row_idx + j];
                        let logits = row_logits(i, start + j + 1);
                        let selected = sel_row.sampling.select_token(&logits, sel_row.mask.as_deref(), sel_row.position)
                            .map(|t| crate::shared::token_io::Selected { token: t as u32, logprob: None });
                        let tok = take(active[i].constraint.as_mut(), &selected)?;
                        let done = active[i].emit(tok)?;
                        Ok((tok, done))
                    });
                    let done = outcome.unwrap();
                    let committed = active[i].placement.len - start;
                    let censored = history::finish_censored(done, committed, rows, active[i].history.last().copied());
                    outcomes.push(history::outcome(active[i].ticket.id(), rows.len(), committed, censored));
                    if done { done_flags[i] = true; }
                    row_idx += rows.len();
                }
                if let Some(ctl) = policy.as_mut() {
                    ctl.observe_timed(&outcomes, None);
                    for &i in &live { if done_flags[i] { ctl.release(active[i].ticket.id()); } }
                }
            }

            active.into_iter().zip(rxs).map(|(a, mut rx)| {
                let mut reason = None;
                while let Ok(ev) = rx.try_recv() {
                    if let InferenceChunk::Finish { finish_reason } = ev.unwrap() { reason = Some(finish_reason); }
                }
                (a.history[4..].to_vec(), reason.unwrap(), a.constraint.is_some())
            }).collect()
        };

        for (label, sampling) in [("greedy", cuteafd_core::TargetSamplingParams::greedy()), ("sampled", sampled)] {
            let off = run_c4(sampling, false);
            let on = run_c4(sampling, true);
            assert_eq!(on, off, "glm5_flash C4 mixed constrained batch {label}: drafts ON != drafts OFF");
            assert_eq!(on[0].0, vec![5, 7, 9, 11, eos]);
            assert_eq!(on[0].1, InferenceFinishReason::Stop);
            assert_eq!(&on[1].0[..2], &[4, eos]);
            assert_eq!(on[1].0.len(), 10);
            assert_eq!(on[1].1, InferenceFinishReason::Length);
            assert!(!on[1].2);
        }
    }

    #[test]
    fn p2p_fallback_one_card_still_attaches_process_paired_gpu_turn() {
        use crate::shared::gpu_turn::{
            acquire_sidecar_turn, install_process_paired_turn, GpuTurn, SchedulerMedia,
        };
        let turn = std::sync::Arc::new(GpuTurn::new());
        let _guard = install_process_paired_turn(std::sync::Arc::clone(&turn));
        let resolved = super::resolve_scheduler_gpu_turn(None)
            .expect("1-card P2P fallback must still resolve process_paired_turn");
        assert!(std::sync::Arc::ptr_eq(&resolved, &turn));
        let _media = SchedulerMedia::new(Some(resolved.as_ref())).unwrap();
        assert!(turn.is_scheduler_attached());
        drop(_media);
        assert!(acquire_sidecar_turn(Some(&turn)).is_err());
    }

    #[test]
    fn glm5_flash_decode_round_pins_expert_map_across_draft_pump_verify_and_unpins_before_commit() {
        let round = include_str!("serve.rs")
            .split_once("\nasync fn decode_round")
            .unwrap()
            .1
            .split_once("\n#[cfg(test)]")
            .unwrap()
            .0;
        let begin = round
            .find("engine.begin_online_expert_round();")
            .expect("begin_online_expert_round");
        let draft = round.find("drafter.draft_device(").expect("draft_device");
        let pump = round
            .find("engine.pump_online_expert_transfers()?;")
            .expect("pump_online_expert_transfers");
        let verify = round.find("engine.verify_device(").expect("verify_device");
        let disarm = round
            .find("expert_round.disarm();")
            .expect("expert_round.disarm");
        let commit = round.find("lanes::commit(&mut Commit").expect("lanes::commit");
        assert!(
            begin < draft && draft < pump && pump < verify && verify < disarm && disarm < commit,
            "GLM Flash Option C3 round order violated: begin={begin} draft={draft} pump={pump} verify={verify} disarm={disarm} commit={commit}"
        );
        assert!(
            round.contains("impl Drop for GlmfExpertRoundGuard")
                && round.contains("self.engine.end_online_expert_round();"),
            "RAII GlmfExpertRoundGuard must release map pin on every error/cancel exit"
        );
    }

    #[test]
    fn glm5_flash_serve_emits_expert_swap_unqualified_warning_for_on_plus_draft() {
        use clap::Parser;
        use cuteafd_core::expert_cache::ExpertSwapBoundary;
        use cuteafd_core::unqualified_work::{UNQUALIFIED_WORK_MARKER, UNQUALIFIED_WORK_TARGET};
        use std::collections::BTreeMap;
        use std::sync::{Arc, Mutex};

        #[derive(Parser)]
        struct Cli {
            #[command(flatten)]
            engine: super::super::EngineArgs,
        }
        let make = |mode: &str| {
            Cli::try_parse_from([
                "glmf",
                "--snapshot",
                "/tmp/snap",
                "--native-lib",
                "/tmp/lib.so",
                "--expert-swap-boundary",
                mode,
            ])
            .unwrap()
            .engine
        };
        assert_eq!(make("off").expert_swap_boundary, ExpertSwapBoundary::Off);

        #[derive(Default)]
        struct UnqualifiedCapture {
            events: Arc<Mutex<Vec<(tracing::Level, BTreeMap<String, String>)>>>,
        }
        impl UnqualifiedCapture {
            fn take(&self) -> Vec<(tracing::Level, BTreeMap<String, String>)> {
                std::mem::take(&mut *self.events.lock().unwrap())
            }
        }
        struct CaptureSubscriber(Arc<Mutex<Vec<(tracing::Level, BTreeMap<String, String>)>>>);
        impl tracing::Subscriber for CaptureSubscriber {
            fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
                metadata.target() == UNQUALIFIED_WORK_TARGET
            }
            fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
                tracing::span::Id::from_u64(1)
            }
            fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
            fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
            fn event(&self, event: &tracing::Event<'_>) {
                if event.metadata().target() != UNQUALIFIED_WORK_TARGET {
                    return;
                }
                struct Visitor(BTreeMap<String, String>);
                impl tracing::field::Visit for Visitor {
                    fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
                        self.0.insert(field.name().to_owned(), value.to_owned());
                    }
                    fn record_debug(
                        &mut self,
                        field: &tracing::field::Field,
                        value: &dyn std::fmt::Debug,
                    ) {
                        self.0.insert(field.name().to_owned(), format!("{value:?}"));
                    }
                }
                let mut visitor = Visitor(BTreeMap::new());
                event.record(&mut visitor);
                self.0.lock().unwrap().push((*event.metadata().level(), visitor.0));
            }
            fn enter(&self, _: &tracing::span::Id) {}
            fn exit(&self, _: &tracing::span::Id) {}
        }

        let cap = UnqualifiedCapture::default();

        // Qualified 1xRTX+2xSpark cells (`off`, `static` without draft, `on` without draft) MUST
        // emit ZERO `[UNQUALIFIED_WORK]` tracing events through the startup helper.
        tracing::subscriber::with_default(CaptureSubscriber(Arc::clone(&cap.events)), || {
            for (mode, sparks, drafting) in [
                ("off", 2, false),
                ("off", 4, true),
                ("static", 2, false),
                ("on", 2, false),
            ] {
                super::emit_fitq2_expert_swap_warning(&make(mode), sparks, drafting);
            }
        });
        assert!(
            cap.take().is_empty(),
            "off and qualified 1xRTX+2xSpark without drafting must emit ZERO [UNQUALIFIED_WORK] warnings"
        );

        // Unmeasured cells (`on + draft` on 1xRTX+2xSpark, `static + draft` on 1xRTX+2xSpark, and
        // `sparks != 2`) MUST emit actual WARN `[UNQUALIFIED_WORK]` tracing events.
        for (mode, sparks, drafting, expected_cell, require_step4_rt) in [
            ("on", 2, true, "boundary=on/1xRTX+2xSpark+draft", true),
            ("static", 2, true, "boundary=static/1xRTX+2xSpark+draft", false),
            ("static", 1, false, "boundary=static/1xRTX+1xSpark", false),
            ("static", 4, false, "boundary=static/1xRTX+4xSpark", false),
            ("on", 1, false, "boundary=on/1xRTX+1xSpark", false),
            ("on", 4, false, "boundary=on/1xRTX+4xSpark", false),
            ("on", 4, true, "boundary=on/1xRTX+4xSpark+draft", true),
        ] {
            tracing::subscriber::with_default(CaptureSubscriber(Arc::clone(&cap.events)), || {
                super::emit_fitq2_expert_swap_warning(&make(mode), sparks, drafting);
            });
            let events = cap.take();
            assert_eq!(
                events.len(),
                1,
                "mode={mode} sparks={sparks} drafting={drafting} must emit 1 [UNQUALIFIED_WORK] tracing event"
            );
            let (level, fields) = &events[0];
            assert_eq!(*level, tracing::Level::WARN);
            assert_eq!(
                fields.get("marker").map(String::as_str),
                Some(UNQUALIFIED_WORK_MARKER)
            );
            assert_eq!(
                fields.get("area").map(String::as_str),
                Some("expert_swap_boundary")
            );
            assert_eq!(
                fields.get("family").map(String::as_str),
                Some("glm5_flash")
            );
            assert_eq!(fields.get("cell").map(String::as_str), Some(expected_cell));
            let detail = fields.get("detail").map(String::as_str).unwrap_or("");
            assert!(detail.contains("#1520"), "missing #1520 in detail: {detail}");
            if require_step4_rt {
                assert!(
                    detail.contains("R_t"),
                    "on + draft must cite fixed-snapshot R_t gate: {detail}"
                );
            }
        }

        let serve_src = include_str!("serve.rs")
            .split_once("\nfn serve_loop")
            .unwrap()
            .1
            .split_once("\n/// An admitted prompt")
            .unwrap()
            .0;
        assert!(
            serve_src.contains("emit_fitq2_expert_swap_warning(&args, sparks, engine.drafter.is_some());"),
            "serve_loop must invoke emit_fitq2_expert_swap_warning(&args, sparks, engine.drafter.is_some()) directly"
        );
    }
}
