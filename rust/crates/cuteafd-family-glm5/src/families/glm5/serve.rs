//! OpenAI-compatible API over the GLM engine: continuous batching with one
//! prefill per admitted request and one decode-shaped step for every active
//! sequence. With a DFlash2 drafter (--draft), every step first drafts after
//! each sequence's next token on the GPU and verifies as many drafts as the
//! shared history draft policy keeps. History copies extend only a
//! whole-window agreeing greedy neural draft, never replace it.
//!
//! Prefix cache (`cuteafd_engine::prefix` over `super::prefix::GlmPrefix`):
//! the pages are the whole state, so admission restores the deepest retained
//! snapshot whose tokens prefix the prompt by sharing its full pages and
//! copying its tail page, and prefills only the rest; a whole-prompt hit
//! takes its first token from the retained logits. The prompt is retained at
//! prompt end (unless it was a whole hit), the conversation at a normal
//! finish (`Turn`), a prefill whose client left is parked at its last chunk;
//! a decode whose client left is not retained. `prompt_cache_hit_tokens`
//! reports the restored rows; `/v1/stats` carries the cache's counters.
use crate::shared::speculation::dflash::{ContextRow, DraftSeq, TAP_ROWS};
use crate::shared::draft::history::{self, Policy as DraftPolicy, Proposal};
use super::engine::{GlmEngine, GlmPlacement, DECODE_ROWS, PAGE_ROWS};
use crate::shared::kv_reserve::{reserved_drafts, Holding, Reserve, Reserving};
use cuteafd_engine::reserve::Lease;
use super::prefix::GlmPrefix;
use crate::shared::prefix::HostCopyEngine;
use crate::shared::prefix::{PrefixArgs, Toggle};
use crate::shared::probe;
use cuteafd_engine::prefix::{After, PointPlan, PrefixCache, PrefixConfig, PrefixFamily, SnapshotKind};

use super::{open, Opened};
use crate::shared::token_io::{SelectBatch, SelectPlacement, TokenSelector};
use crate::shared::prefill_share::{Chunk, DecodeShareArgs, StepPrompt};
use anyhow::{ensure, Context, Result};
use cuteafd_api::openai::chat::{glm5::{GlmEncoding, GlmThinkingOff}, mistral::MistralEncoding};
use cuteafd_api::openai::{
    InferenceChunk, InferenceFinishReason, ModelEncoding, ModelProfile, NativeFailure, NativeRequest,
    PromptUsage,
};
use crate::shared::spark_intake::SparkLink;
use crate::shared::console;
use crate::shared::serve::lanes::{self, LaneCommit, LaneLease, LaneSet};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use cuteafd_engine::media::{EmbeddingCache, MediaAdmission, MediaKeys, MediaPoll, MediaWaiter, RequestMedia};
use super::ml4_media;
use std::time::{Duration, Instant};
use tokio::sync::mpsc;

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
    if !cuteafd_loader_placement::plan::exlr8::recognizes(&args.engine.snapshot)? {
        super::check_view_record_writer(&cfg.clone().with_kv_cache(record), &view)?;
    }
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
    if cuteafd_loader_placement::plan::exlr8::recognizes(&args.engine.snapshot)? {
        super::check_native_record(args.engine.mla_kv_cache, true)?;
        super::native_activation(&args.engine, cfg.first_moe_layer, cfg.layers, true)?;
    }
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
    let (ready_tx, ready_rx) = tokio::sync::oneshot::channel();
    let mut engine_args = args.engine.clone();
    resolve_serving_capacity(&mut engine_args, max_sequences);
    let mut engine_args = super::ResolvedEngineArgs::new(&engine_args)?;
    let bms_marks = cuteafd_loader_glm5::placement::families::glm5::bms_mark_segment(&cfg.clone().with_kv_cache(record),
        args.engine.layers.unwrap_or(cfg.layers));
    size_prefix_marks(&mut engine_args, &args.prefix, max_sequences, bms_marks)?;
    let (worker_stats, max_sequences) = (stats.clone(), max_sequences);
    let policy = Policy { length: args.draft_length,
        decode_share: args.decode_share };
    let prefix = args.prefix.clone();
    let layout = console_layout(&args, &profile.id, &cfg, max_sequences, 0);
    let (vision, media_cache_bytes) = (args.vision, args.media_cache_bytes);
    let remote = crate::shared::vision::encoder::RemoteVision::from_parts(args.vision, args.vision_peers.as_deref(),
        args.encoder_plan_hash.as_deref(), args.encoder_revision.as_deref())?;
    let worker = tokio::task::spawn_blocking(move ||
        serve_loop(engine_args, receive, ready_tx, worker_stats, max_sequences, policy, prefix, vision, media_cache_bytes,
            remote, layout, args.console.console_text, args.loop_abort.config()));
    let (max_context, media, hub) = ready_rx.await.context("engine failed before it was ready")??;
    let mut profile = profile;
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
        cuteafd_loader_glm5::placement::families::glm5::draft_window_mark_bytes(&layout)?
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

/// What the live console shows for GLM 5.3.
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
        StepGroup::new("Decode step", "host clock", &[("round.cycle", "step", Target),
            ("draft", "DFlash2 draft", Accepted), ("plan", "draft plan + copy windows", Ink),
            ("rows", "selection rows", Ink), ("verify", "verify pass + token selection", Target),
            ("emit", "accept + stream", Ink), ("update", "drafter context", Accepted)]),
        StepGroup::new("Verify pass", "host clock, engine phases", &[
            ("gpu", "GPU until expert exchanges", Rtx), ("experts", "Spark expert exchanges", Spark),
            ("head", "head + logits", Target)]),
        StepGroup::layers(),
        StepGroup::admission(false),
    ];
    layout.layers = Some(console::Layers::host_clock());
    layout
}

/// Neural draft settings.
#[derive(Debug, Clone, Copy)]
struct Policy {
    length: crate::shared::draft::length::DraftLength,
    decode_share: DecodeShareArgs,
}

type VisionReady = Option<(Arc<cuteafd_api::openai::media::MediaPreparer>, Option<Arc<std::sync::atomic::AtomicBool>>)>;

#[allow(clippy::too_many_arguments)]
fn serve_loop(resolved: super::ResolvedEngineArgs, mut receive: mpsc::Receiver<NativeRequest>,
    ready: tokio::sync::oneshot::Sender<Result<(usize, VisionReady, Arc<cuteafd_api::openai::ConsoleHub>)>>, stats: Arc<Mutex<serde_json::Value>>, max_sequences: usize,
    policy: Policy, prefix: PrefixArgs, vision: cuteafd_loader_plan::plan::MediaMode, media_cache_bytes: Option<u64>,
    remote: Option<crate::shared::vision::encoder::RemoteVision>,
    mut layout: console::Layout, console_text: bool,
    loop_abort: crate::shared::loop_abort::LoopAbortConfig) -> Result<()> {
    let args = &resolved.args;
    let opened = match open(args) {
        Ok(opened) => opened,
        Err(error) => {
            let _ = ready.send(Err(anyhow::anyhow!("{error:#}")));
            return Ok(());
        }
    };
    // Retain the early tower allocation receipt for the joint LM recipe.
    let (mut vision, prefix) = match ml4_media::ReadyVision::load(args, &opened.library, vision, &prefix, media_cache_bytes, remote) {
        Ok(vision) => vision,
        Err(error) => { let _ = ready.send(Err(error)); return Ok(()); }
    };
    let media_owner = vision.as_ref().and_then(|v| v.device_owner);
    let media_push = vision.as_mut().map(|v| std::mem::take(&mut v.push)).unwrap_or_default();
    let preparer = vision.as_ref().map(|v| v.preparer.clone());
    let expander = vision.as_ref().map(|v| v.expander);
    let (encoder, bytes) = vision.map_or((ml4_media::Encoder::Off, 0), |v| (v.encoder, v.cache_bytes));
    let health = encoder.health_handle();
    let mut media = MediaAdmission::new(EmbeddingCache::new(bytes), encoder, 16);
    let mut ready = Some(ready);
    let result = opened.with_resolved_engine_media(&resolved, media_push.records(), Some((&prefix, max_sequences)), (media_owner, bytes as u64), |engine, transport, runtime| {
        {
            cuteafd_bench::context::set_resolved("prefill-scoring", "streamed");
        }
        layout.speculator = engine.drafter.as_ref().map(|draft| console::Speculator {
            name: if draft.token_only() { "dSpark" } else { "DFlash2" }.into(),
            positions: draft.cfg.drafts(), policy: policy.length.label(draft.cfg.drafts()) });
        let mut hub = Some(console::hub(console_text, || Ok(layout)));
        media_push.commit()?;
        anyhow::ensure!(transport.is_some() || engine.skip_routed() || engine.has_local(), "serve-glm needs Spark peers, local TP2 or --skip-routed-experts");
        let spark = transport.is_some();
        console::layer_classes(engine.weights.layers.iter().map(|l| console::layer_class(l.dense, spark)).collect());
        anyhow::ensure!(preparer.is_none() || media.encoder().available(), "vision encoder unavailable before readiness");
        schedule(engine, &opened, &mut receive, transport, runtime, &stats, max_sequences, policy,
            &prefix, loop_abort, args.token_io.token_select, &mut media, expander.as_ref(), || {
                if let Some(ready) = ready.take() {
                    let _ = ready.send(Ok((engine.max_context, preparer.clone().map(|p| (p, health.clone())), hub.take().expect("console hub"))));
                }
            })
    });
    crate::shared::serve::forward_initialization(result, ready.is_some(), "GLM initialization failed", |error| {
        ready.take().expect("pending readiness").send(Err(error)).map_err(|result| match result { Err(error) => error, Ok(_) => unreachable!("sent an error") })
    })
}

/// A prompt ready for prefix-cache admission: its keyed tokens and features.
struct Admit<'a> {
    prompt: ml4_media::Prompt,
    media: RequestMedia,
    /// Kept across a KV deferral.
    constraint: Option<crate::shared::constraints::State<'a>>,
}

/// An admitted prompt waiting for its remaining prefill chunks.
struct Prefill<'a> {
    job: NativeRequest,
    constraint: Option<crate::shared::constraints::State<'a>>,
    tokens: Vec<u32>,
    /// The prefix cache's keyed copy of `tokens` (image rows keyed by their image; text: the tokens).
    keys: MediaKeys,
    /// The prompt's image features, injected where its chunks embed them.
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
    placement: GlmPlacement,
    capacity: usize,
    lease: Lease,
    slot: Option<usize>,
    /// The last row's logits on the host: a whole-prompt cache hit's retained
    /// row, or the prefill's last row downloaded for the prompt snapshot.
    logits: Option<Vec<f32>>,
    /// The first generated token, selected on the device after the last chunk.
    first: Option<u32>,
    started: Instant,
    /// Seconds in this prompt's chunks.
    busy: f64,
    id: u64,
    ticket: console::Ticket,
}

struct Active<'a> {
    job: NativeRequest,
    /// The prompt's image spans (the turn snapshot keys its rows like the prompt's).
    spans: Vec<cuteafd_loader_io::media::MediaSpan>,
    /// Serial number for routed-expert logging.
    id: u64,
    /// Prompt and generated tokens, for copy-window drafts.
    history: Vec<u32>,
    /// DFlash2 ring slot and draft outcomes (None without a drafter slot).
    slot: Option<usize>,
    /// Steps and neural/agreed-tail drafts verified and accepted.
    counts: [usize; 3],
    constraint: Option<crate::shared::constraints::State<'a>>,
    placement: GlmPlacement,
    /// First position the DFlash2 drafter's context holds for this sequence
    /// (the prefix-cache restore point; the drafter starts cold there).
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
fn take(constraint: Option<&mut crate::shared::constraints::State<'_>>, selected: &crate::shared::token_io::RowResult)
    -> Result<u32> {
    let token = selected.as_ref().map_err(|e| anyhow::anyhow!("sampling: {e:?}"))?.token;
    if let Some(state) = constraint {
        state.accept(token)?;
    }
    Ok(token)
}

impl Reserving for Active<'_> {
    type Placement = GlmPlacement;
    fn lease(&self) -> &Lease { &self.lease }
    fn committed(&self) -> usize { self.placement.len }
    fn produced(&self) -> usize { self.generated }
    fn placement(&self) -> &GlmPlacement { &self.placement }
    fn placement_mut(&mut self) -> &mut GlmPlacement { &mut self.placement }
    fn closed(&self) -> bool { self.job.events.is_closed() }
}

impl Active<'_> {
    /// Selects from a host logits row (a whole-prompt cache hit's retained row).
    fn select(&mut self, logits: &[f32]) -> Result<u32> {
        crate::shared::token_io::select_host_with_stop(
            self.constraint.as_mut(),
            self.job.sampling,
            logits,
            self.placement.len as u64,
            &self.job.stop_token_ids,
            0,
            self.job.stop_policy(),
        )
    }

    fn send(&self, chunk: InferenceChunk) -> Result<()> {
        self.job.events.send(Ok(chunk)).map_err(|_| anyhow::anyhow!("client went away"))
    }

    /// Streams `token` (special tokens stay text for the GLM parser); returns
    /// true when the request is finished.
    fn emit(&mut self, token: u32) -> Result<bool> {
        crate::shared::probe::token(&self.job.probe, token);
        self.history.push(token);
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

/// The prefix cache over `engine` (always present: with zero entries it is the page allocator).
fn prefix_cache<'e, 'a>(engine: &'e GlmEngine<'a>, args: &PrefixArgs, _concurrency: usize)
    -> Result<(GlmPrefix<'e, 'a>, PrefixCache<HostCopyEngine<'a>>)> {
    let entries = args.prefix_cache_entries;
    let family = GlmPrefix::new(engine, args.prefix_partial == Toggle::On, engine.prefix_mark_slots)?;
    // The host tier routes every page/mark through registered `Regions` on its owning GPU
    // (1 or 2 GPUs). A heads split keeps replicated pages on both GPUs and stays device-resident.
    let host = if engine.ranks() > 1 && !engine.context_kv() && !engine.layers_kv() {
        if args.host_cache_bytes.enabled() && args.prefix_cache_entries > 0 {
            tracing::warn!("GLM heads split: the prefix cache's host tier is off (device-resident snapshots only)");
        }
        None
    } else {
        // SAFETY of the registration: the engine (and its pools) outlives the cache, which
        // `schedule` drops first.
        engine.admitted_host_config.clone().map(|config|
            HostCopyEngine::registered(engine.library, &family.buffers()).map(|copy| (config, copy))).transpose()?
    };
    let host_bytes = host.as_ref().map_or(0, |(config, _)| config.bytes);
    let layout = family.layout();
    // Arena slots only when snapshots carry a mark (the count admission charged).
    let mark_slots = if layout.mark_bytes > 0 { engine.prefix_mark_slots } else { 0 };
    let config = PrefixConfig { entries, mark_slots, keep_logits: true, min_tokens: args.prefix_cache_min_tokens };
    let cache = PrefixCache::new(layout, config, host)?;
    tracing::info!(entries, page_bytes = layout.page_bytes, pages = layout.pages, host_bytes,
        rule = ?layout.reuse(), points = ?args.points(), "GLM prefix cache");
    cuteafd_bench::context::set_kv((layout.pages * layout.page_rows) as u64, engine.max_pool_tokens_no_onboard, layout.pages as u64,
        &cuteafd_engine::prefix::PrefixFamily::record_format(&family).to_string(), host_bytes);
    Ok((family, cache))
}

/// Gives a finished or failed sequence's pages, drafter slot and BMS staging slot back.
fn release(family: &GlmPrefix<'_, '_>, cache: &mut PrefixCache<HostCopyEngine<'_>>, slots: &mut Vec<usize>,
    placement: &GlmPlacement, slot: Option<usize>) {
    if let Err(error) = cache.release(family, &placement.pages) {
        tracing::error!(%error, "releasing a GLM sequence's pages");
    }
    slots.extend(slot);
    family.release_bms_slot(placement.bms_slot);
}

/// A queued chunk eligible for immediate shared admission.
fn packed_chunk(p: &Prefill<'_>) -> Option<(usize, usize)> {
    // A prompt with images prefills alone, where its chunks inject the features; so does every
    // prompt over BMS pages (its placement holds a staging slot): BMS launches never pack.
    if p.job.events.is_closed() || p.done == p.tokens.len() || p.logits.is_some()
        || !p.media.spans().is_empty() || p.placement.bms_slot.is_some() { return None; }
    Some((p.placement.len, p.plan.chunks.get(p.chunks).copied().unwrap_or(p.tokens.len()) - p.done))
}

impl StepPrompt for Prefill<'_> {
    fn probe(&self) -> &probe::ProbeRef { &self.job.probe }
    fn chunk_rows(&self) -> usize { self.plan.chunks.get(self.chunks).copied().unwrap_or(self.tokens.len()) - self.done }
    fn packs(&self) -> bool { packed_chunk(self).is_some() }
}

fn prefill_group(engine: &GlmEngine<'_>, family: &GlmPrefix<'_, '_>,
    cache: &mut PrefixCache<HostCopyEngine<'_>>, selector: &mut TokenSelector<'_>, group: &mut [Prefill<'_>])
    -> Vec<Result<Chunk>> {
    let timer = Instant::now();
    for p in group.iter() {
        crate::shared::phase_stats::GLOBAL.record_first_chunk_wait(p.chunks, p.started, timer);
    }
    let ends = group.iter().map(|p| p.plan.chunks.get(p.chunks).copied().unwrap_or(p.tokens.len())).collect::<Vec<_>>();
    let counts = group.iter().zip(&ends).map(|(p, end)| end - p.done).collect::<Vec<_>>();
    cuteafd_transport::route_log::step(|| group.iter().zip(&counts).map(|(p, &n)| (p.id, n as u32)).collect());
    let result = (|| -> Result<Vec<Result<()>>> {
        let mut sequences = Vec::new();
        let mut outputs = Vec::new();
        for (p, &end) in group.iter_mut().zip(&ends) {
            let Prefill { job, constraint, tokens, done, placement, first, logits, .. } = p;
            sequences.push((placement, &tokens[*done..end]));
            outputs.push((&*job, constraint, first, logits, tokens.len(), end));
        }
        let heads = outputs.iter().map(|(job, _, _, _, len, end)| (*job, end == len)).collect::<Vec<_>>();
        let (segments, outcomes) = engine.prefill_packed_selected(&mut sequences,
            &mut |i| heads[i].1 && !heads[i].0.events.is_closed(), &mut |i, logits| {
            let (job, constraint, first, retained, len, end) = &mut outputs[i];
            if job.events.is_closed() { return Ok(Err(anyhow::anyhow!("client went away"))); }
            if end != len { return Ok(Ok(())); }
            let mut batch = SelectBatch::default();
            if let Err(error) = batch.push_next_with_stop(
                job.sampling, constraint.as_mut(), *end as u64,
                engine.cfg.vocab_size, &job.stop_token_ids, job.stop_policy(),
            ) {
                return Ok(Err(error));
            }
            let selected = selector.select(&logits, &batch)?;
            match take(constraint.as_mut(), &selected[0]) {
                Ok(token) => **first = Some(token),
                Err(error) => return Ok(Err(error)),
            }
            if cache.enabled() && !probe::cold(&job.probe) { **retained = Some(logits.row_host(engine.library, 0)?); }
            if probe::wants_first(&job.probe) {
                if let Some(probe) = &job.probe { probe.prefill_units(engine.last_prefill_units.get()); }
                probe::device_rows(engine.library, &job.probe, &logits, 0, 1, *len)?;
            }
            Ok(Ok(()))
        })?;
        drop((sequences, outputs));
        if let Some(drafter) = &engine.drafter {
            for (p, s) in group.iter().zip(&segments) {
                if let Some(slot) = p.slot {
                    drafter.update(&(0..s.tap_rows).map(|r| ContextRow { tap_row: s.tap_offset + r, slot,
                        position: s.start + s.rows - s.tap_rows + r }).collect::<Vec<_>>())?;
                }
            }
        }
        Ok(outcomes)
    })();
    let elapsed = timer.elapsed().as_secs_f64();
    for (((p, &end), &count), share) in group.iter_mut().zip(&ends).zip(&counts)
        .zip(crate::shared::prefill_packing::row_shares(&counts)) {
        p.done = end;
        p.cancelled = p.job.events.is_closed();
        p.busy += elapsed * share;
        p.ticket.prefill(count, p.chunks, p.plan.chunks.len(), timer);
    }
    let outcomes = crate::shared::prefill_packing::member_outcomes(group.len(), result);
    group.iter_mut().zip(outcomes).map(|(p, outcome)| {
        outcome?;
        for &(_, point) in p.plan.points.iter().filter(|&&(chunk, _)| chunk == p.chunks && !probe::cold(&p.job.probe)) {
            cache.capture_session(p.ticket.session());
            if let Err(error) = cache.capture_media(family, SnapshotKind::Prompt, &p.keys.tokens()[..point], p.keys.spans(),
                &p.placement, After::default()) {
                tracing::warn!("snapshot point {point} not retained: {error:#}");
            }
        }
        p.chunks += 1;
        Ok(if p.done == p.tokens.len() { Chunk::Done } else { Chunk::More })
    }).collect()
}

/// Serving statistics for `/v1/stats`.
#[allow(clippy::too_many_arguments)]
fn publish(stats: &Mutex<serde_json::Value>, requests: u64, generated: u64, active: usize, prefilling: usize,
    cache: &PrefixCache<HostCopyEngine<'_>>, reserve: &Reserve, stalled: usize) {
    if requests > 0 {
        static FIRST: std::sync::Once = std::sync::Once::new();
        crate::shared::probe::first_request(&FIRST, requests, || crate::shared::memory_report::reconcile::capture("first_request"));
    }
    if active == 0 && prefilling == 0 { cache.refresh_serving_stats(); }
    let prefix_stats = cache.serving_stats();
    if let Ok(mut stats) = stats.lock() {
        *stats = serde_json::json!({"requests": requests, "generated_tokens": generated, "active": active,
            "prefilling": prefilling, "prefix_cache": prefix_stats, "kv_reserve": reserve.snapshot(stalled),
            "draft_policy": history::snapshot()});
        crate::shared::host_cache_stats::add_host_cache(&mut stats, &prefix_stats, cache.host_config());
    }
}

#[allow(clippy::too_many_arguments)]
fn schedule(engine: &GlmEngine<'_>, opened: &Opened, receive: &mut mpsc::Receiver<NativeRequest>,
    mut transport: Option<&mut SparkLink<'_>>, runtime: &tokio::runtime::Runtime, stats: &Mutex<serde_json::Value>,
    max_sequences: usize, policy: Policy, prefix: &PrefixArgs,
    loop_abort: crate::shared::loop_abort::LoopAbortConfig, select: SelectPlacement,
    media: &mut MediaAdmission<ml4_media::Prompt, ml4_media::Encoder>,
    expander: Option<&cuteafd_loader_io::media::MistralSpanExpander>, ready: impl FnOnce()) -> Result<()> {
    let (family, mut cache) = prefix_cache(engine, prefix, max_sequences)?;
    // Mistral Large 4 runs here too, with a chat template of its own.
    let user = (!MistralEncoding::recognizes(&opened.snapshot)?).then_some(crate::shared::prefix::GLM_USER);
    let starts = crate::shared::prefix::MessageStarts::load(&opened.snapshot,
        &crate::shared::serve::GLM_MESSAGE_STARTS, user, true)?;
    let mut grammars = crate::shared::constraints::Compiler::with_vocab(
        &opened.library, opened.snapshot.join("tokenizer.json"), engine.cfg.vocab_size, engine.cfg.eos_tokens.clone());
    let tokenizer = cuteafd_loader_io::LoadedTokenizer::from_snapshot(&opened.snapshot)?;
    let drafter = engine.drafter.as_ref();
    let mut free_slots: Vec<usize> = drafter.map_or(Vec::new(), |d| (0..d.slots).rev().collect());
    let mut shared = drafter.map(|d| {
        anyhow::Ok(DraftPolicy::new(policy.length, d.cfg.drafts(), d.score_source()))
    }).transpose()?;
    let mut active: Vec<Active<'_>> = Vec::new();
    // Decoding requests waiting for KV pages: they keep their slot and pages, skip rounds.
    let mut stalled: Vec<Active<'_>> = Vec::new();
    let mut reserve = Reserve::new(prefix.reserve.config(engine.max_context)?, cache.pool().page_rows());
    let (mut requests, mut generated_total, mut admitted_total) = (0u64, 0u64, 0u64);
    let mut selector = TokenSelector::new(&opened.library, select, engine.cfg.vocab_size, engine.decode_rows)?;
    // Host seconds per step phase since the last completed request: draft
    // (anchor rows + drafter), plan (policy + copy windows), embed (verify
    // rows), verify, select (sampling + streaming), drafter context update;
    // then steps and verified rows.
    let mut phases = [0f64; 8];
    let trace = crate::shared::speculation_trace::Trace::open()?;
    let mut trace_round = 0;
    if let Some(drafter) = drafter {
        { let (traced, scored) = crate::shared::draft::history::score_readback(policy.length.control());
            drafter.set_selector_readback(traced && trace.is_some(), scored); }
    }
    let mut prefills = policy.decode_share.queue::<Prefill<'_>>()?;
    // A request waits here for KV (and before that, with images, in `media` for its features).
    let mut kv_waiter = cuteafd_engine::prefix::DeferredAdmission::<Admit>::default();
    // GLM's only decode lane (`LaneSupport::One`), polled on this thread.
    let lanes = LaneSet::default();
    // Prefix capacity and all fallible scheduler initialization precede readiness.
    if crate::shared::inventory::startup_probe_enabled() {
        let census = engine.allocation_census(&family, &cache, &selector, transport.as_deref())?;
        let devices = engine.census_physical_devices()?;
        opened.startup_probe(&devices, "glm/ready", Some(&census), true)?;
    }
    let gpu_turn = resolve_scheduler_gpu_turn(media.encoder().gpu_turn());
    let turn = crate::shared::gpu_turn::SchedulerMedia::new(gpu_turn.as_deref())?;
    let offer = || turn.offer(|| engine.require_live());
    // The first sample exists before readiness, so the stats never lack host_cache.
    publish(stats, requests, generated_total, 0, 0, &cache, &reserve, 0);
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
            let admit = match kv_waiter.poll(cache.pool().admission_free(), cache.pool().release_epoch(), busy,
                |admit| admit.prompt.job.events.is_closed()) {
                cuteafd_engine::prefix::AdmissionPoll::Blocked => break,
                cuteafd_engine::prefix::AdmissionPoll::Ready(admit) => admit,
                cuteafd_engine::prefix::AdmissionPoll::Empty => match media.poll(|prompt| prompt.job.events.is_closed()) {
                    MediaPoll::Ready(ready) => {
                        if let Some(probe) = &ready.job().job.probe {
                            let (encoded, ms) = ready.encoding();
                            probe.encoding(encoded, ms);
                        }
                        let (prompt, request_media) = ready.into_parts();
                        Admit { prompt, media: request_media, constraint: None }
                    }
                    MediaPoll::Failed(prompt, error) => {
                        let _ = prompt.job.events.send(Err(ml4_media::failure(error)));
                        continue;
                    }
                    MediaPoll::Pending | MediaPoll::Empty => {
                        let job = if !busy && media.is_empty() {
                            // Idle: publish the state the server waits in (captures and releases done).
                            cache.tick();
                            publish(stats, requests, generated_total, 0, 0, &cache, &reserve, 0);
                            console::gauges_now(|| console::Gauges::prefix_cache(&cache, 0, 0, 0));
                            match crate::shared::phase_stats::GLOBAL.time_idle_wait(|| turn.receive(runtime, receive))? {
                                Some(job) => job,
                                None => return Ok(()),
                            }
                        } else {
                            match receive.try_recv() {
                                Ok(job) => job,
                                Err(_) => break,
                            }
                        };
                        let reject = |job: &NativeRequest, message: String| {
                            let _ = job.events.send(Err(NativeFailure::BadRequest(message)));
                        };
                        if let Err(error) = probe::validate_scoring(&job.probe, true) {
                            reject(&job, format!("scoring: {error:#}"));
                            continue;
                        }
                        if !job.media.is_empty() && !media.encoder().available()
                            && !probe::features::reference_probe(&job.probe) {
                            let _ = job.events.send(Err(NativeFailure::Unavailable("vision encoder unavailable".into())));
                            continue;
                        }
                        let tokens = match probe::prompt_ids(&job.probe, || Ok(job.encode_prompt(&tokenizer)?)) {
                            Ok(tokens) => tokens,
                            Err(error) => { reject(&job, format!("{error:#}")); continue; }
                        };
                        if let Some(timing) = probe::verify_timing::admit(&job.probe, busy || !media.is_empty()) {
                            verify_timing(engine, opened, &family, &mut cache, &mut selector,
                                transport.as_deref_mut(), runtime, job, tokens, timing);
                            continue;
                        }
                        let events = job.events.clone();
                        let (prompt, mut request_media, jobs) = match ml4_media::prepare(job, tokens, expander,
                            engine.cfg.vocab_size, engine.cfg.hidden, engine.max_context) {
                            Ok(prepared) => prepared,
                            Err(error) => {
                                let _ = events.send(Err(NativeFailure::bad_request(error).within(Reserve::limit(&cache, &family, engine.max_context))));
                                continue;
                            }
                        };
                        if let Err(error) = ml4_media::probe_features(&prompt, &mut request_media,
                            &mut media.cache, &opened.snapshot, expander) {
                            let _ = events.send(Err(NativeFailure::BadRequest(format!("{error:#}"))));
                            continue;
                        }
                        if jobs.is_empty() {
                            Admit { prompt, media: request_media, constraint: None }
                        } else {
                            // Encode first; the prefix lookup this waiter peeks only orders its encodes.
                            let resume = cache.peek_media(prompt.keys.tokens(), prompt.keys.spans(), true);
                            let waiter = match MediaWaiter::new(prompt, request_media, jobs, resume) {
                                Ok(waiter) => waiter,
                                Err(error) => { let _ = events.send(Err(ml4_media::failure(error))); continue; }
                            };
                            if let Err((_, error)) = media.enqueue(waiter) {
                                let _ = events.send(Err(ml4_media::failure(error)));
                            }
                            continue;
                        }
                    }
                },
            };
            let Admit { prompt: ml4_media::Prompt { job, tokens, keys }, media: request_media, constraint } = admit;
            let reject = |job: &NativeRequest, message: String| {
                let _ = job.events.send(Err(NativeFailure::BadRequest(message)));
            };
            let constraint = match constraint {
                Some(constraint) => Some(constraint),
                None => match job.constraint.as_ref().map(|spec| grammars.matcher(spec)).transpose() {
                    Ok(constraint) => constraint,
                    Err(error) => {
                        reject(&job, format!("{error:#}"));
                        continue;
                    }
                },
            };
            let cold = probe::cold(&job.probe);
            if tokens.is_empty() || tokens.len() >= engine.max_context {
                let _ = job.events.send(Err(NativeFailure::prompt_outside(tokens.len(), engine.max_context)
                    .within(Reserve::limit(&cache, &family, engine.max_context))));
                continue;
            }
            let lease = match reserve.lease(tokens.len(), job.max_tokens, engine.verify_rows, Reserve::limit(&cache, &family, engine.max_context)) {
                Ok(lease) => lease,
                Err(error) => {
                    let _ = job.events.send(Err(NativeFailure::prompt_too_long(error.prompt, error.limit.saturating_sub(1), error.to_string())));
                    continue;
                }
            };
            let capacity = lease.end();
            cache.tick();
            let holding: Vec<Holding<'_>> = prefills.iter().map(|p| Holding { lease: p.lease, pages: &p.placement.pages, draft: family.draft_demand(&p.placement) }).collect();
            let Some(rows) = reserve.admit(&cache, &family, &active, &stalled, &holding, &lease) else {
                drop(holding);
                // Waits for the drain rule: a retirement or a release retries it.
                let admit = Admit { prompt: ml4_media::Prompt { job, tokens, keys }, media: request_media, constraint };
                match kv_waiter.defer_until_release(admit, busy, cache.pool().release_epoch()) {
                    Ok(()) => break,
                    Err(admit) => {
                        let maximum = reserve.largest_prompt(&cache, &family, &lease, admit.prompt.job.max_tokens,
                            Reserve::limit(&cache, &family, engine.max_context));
                        let _ = admit.prompt.job.events.send(Err(NativeFailure::prompt_too_long(lease.prompt(), maximum,
                            "prompt leaves no room for output in the GPU KV pool")));
                        continue;
                    }
                }
            };
            drop(holding);
            let bms_slot = match engine.take_bms_slot() {
                Ok(bms_slot) => bms_slot,
                Err(error) => { reject(&job, format!("{error:#}")); continue; }
            };
            let slot = free_slots.pop();
            let admit_started = Instant::now();
            // Lookup and fork of the retained pages (byte-exact: the pages are the whole state);
            // image rows match only the same image (keyed rows, verified identities).
            let (lookup, spans): (&[u32], &[cuteafd_loader_io::media::MediaSpan]) =
                if cold { (&[], &[]) } else { (keys.tokens(), keys.spans()) };
            let admitted = match cache.admit_media(&family, lookup, spans, rows, true,
                |pages| GlmPlacement { pages, len: 0, draft_slot: slot, bms_slot }) {
                Ok(admitted) => admitted,
                Err(error) => {
                    free_slots.extend(slot);
                    engine.give_bms_slot(bms_slot);
                    // Running requests keep their pages pinned. Delay a request
                    // that fits alone instead of rejecting transient KV pressure.
                    let admit = Admit { prompt: ml4_media::Prompt { job, tokens, keys }, media: request_media, constraint };
                    match kv_waiter.defer(admit, &error, busy, cache.pool().release_epoch()) {
                        Ok(()) => break,
                        Err(admit) => reject(&admit.prompt.job, format!("{error:#}")),
                    }
                    continue;
                }
            };
            admitted_total += 1;
            let resume = admitted.resume;
            job.prefix_cache_source.set(resume, admitted.source.as_ref().is_some_and(|source| source.host));
            probe::admitted(&job.probe, "glm5", &tokens, resume);
            let _ = job.events.send(Ok(InferenceChunk::Ready {
                system_fingerprint: Some(opened.view.fingerprint().to_owned()),
                prompt_usage: PromptUsage { prompt_tokens: tokens.len(), prompt_cache_hit_tokens: resume },
            }));
            if let Some(from) = probe::scoring(&job.probe) {
                // Teacher-forced scoring: every row's logits, no generation, nothing retained.
                let mut placement = admitted.placement;
                let mut state = (&mut placement, transport.as_deref_mut());
                // Diagnostic tails can be smaller than the pipeline's 512-row minimum.
                let prefill_rows = engine.prefill_capacity();
                let scored = probe::score(&opened.library, &job.probe, &tokens, from, prefill_rows,
                    engine.verify_rows, probe::verify_rows(&job.probe), true, engine.bms_pages(), &mut state,
                    |(placement, transport), chunk, rows, position| {
                        offer()?;
                        let experts = transport.as_deref_mut().map(|t| (t, runtime));
                        if rows > 1 {
                            engine.prefill_streamed_scoring(placement, chunk, experts, &request_media,
                                probe::ScoringRows { consumer: &job.probe, position })

                        } else {
                            Ok(engine.prefill_media_device(placement, chunk, experts, 1, Some(&request_media))?.map(probe::ScoreLogits::Device))
                        }
                    },
                    |(placement, transport), chunk| {
                        offer()?;
                        // Teacher-forced rows are committed: seal the BMS pages each piece completed.
                        let start = placement.len;
                        let logits = engine.verify_scoring_media(placement, chunk, transport.as_deref_mut().map(|t| (t, runtime)),
                            &request_media)?.context("scoring needs every layer")?;
                        engine.seal_committed(&[(&**placement, start)])?;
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
                release(&family, &mut cache, &mut free_slots, &placement, slot);
                continue;
            }
            let ticket = console::admit(tokens.len(), resume, job.max_tokens, constraint.is_some(), job.images.len(),
                admit_started, job.usage.clone());
            if let (Some(usage), Some(session)) = (&job.usage, admitted.source.as_ref().and_then(|s| s.session.as_ref())) {
                usage.session(session.clone(), "prefix");
            }
            if let Some(source) = admitted.source {
                tracing::info!(tokens = tokens.len(), resume, kind = ?source.kind, frontier = source.frontier,
                    host = source.host, partial = source.partial, "prefix cache hit");
            }
            // A cold probe keeps the same chunk plan (identical numerics); it only skips the captures.
            let plan = prefix.plan(&starts, &tokens, resume, |_| engine.prefill_capacity(),
                cache.enabled().then(|| family.capture_reach()), keys.spans());
            // A whole-prompt hit brings its first token's logits: nothing to prefill.
            let logits = admitted.after.and_then(|after| after.logits).map(|logits| logits.to_vec());
            let plan = if logits.is_some() { PointPlan::default() } else { plan };
            prefills.push(Prefill { job, constraint, tokens, keys, media: request_media, done: resume, resume, plan, chunks: 0, cancelled: false,
                placement: admitted.placement, capacity, lease, slot, logits, first: None, started: Instant::now(), busy: 0.0,
                id: admitted_total, ticket });
        }
        if prefills.due(!active.is_empty()) {
            // One chunk (a lane wave) of each waiting prompt (whole prompts with --decode-share 0).
            let limits = engine.packed_limits();
            let finished = prefills.round_steps(limits.rows, DECODE_ROWS, turn.prefill_excluded(),
                |group, next| crate::shared::prefill_packing::plan(&group.iter().chain([next])
                    .filter_map(packed_chunk).collect::<Vec<_>>(), &limits).is_ok(),
                |group| {
                    if group.len() > 1 {
                        if let Err(error) = offer() {
                            let reason = error.to_string();
                            return group.iter().map(|_| Err(anyhow::anyhow!(reason.clone()))).collect();
                        }
                        return prefill_group(engine, &family, &mut cache, &mut selector, group);
                    }
                    group.iter_mut().map(|p| {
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
                        let end = p.plan.chunks.get(p.chunks).copied().unwrap_or(p.tokens.len());
                        let chunk = &p.tokens[p.done..end];
                        let start = p.placement.len;
                        cuteafd_transport::route_log::step(|| vec![(p.id, chunk.len() as u32)]);
                        let logits = engine.prefill_media_device(&mut p.placement, chunk,
                            transport.as_deref_mut().map(|t| (t, runtime)), usize::from(end == p.tokens.len()),
                            Some(&p.media))?;
                        if end == p.tokens.len() {
                            // The first token, while this prompt's logits are the workspace's; the
                            // prompt snapshot keeps that row (downloaded only when the cache retains).
                            let logits = logits.context("prefill produced no logits")?;
                            let mut batch = SelectBatch::default();
                            batch.push_next_with_stop(
                                p.job.sampling, p.constraint.as_mut(), p.placement.len as u64,
                                engine.cfg.vocab_size, &p.job.stop_token_ids, p.job.stop_policy(),
                            )?;
                            let selected = selector.select(&logits, &batch)?;
                            p.first = Some(take(p.constraint.as_mut(), &selected[0])?);
                            if cache.enabled() && !probe::cold(&p.job.probe) {
                                p.logits = Some(logits.row_host(&opened.library, 0)?);
                            }
                            if probe::wants_first(&p.job.probe) {
                                if let Some(probe) = &p.job.probe { probe.prefill_units(engine.last_prefill_units.get()); }
                                probe::device_rows(&opened.library, &p.job.probe, &logits, 0, 1, p.tokens.len())?;
                            }
                        }
                        // The chunk's tapped tail becomes drafter context before the next step.
                        if let (Some(drafter), Some(slot)) = (drafter, p.slot) {
                            let n = chunk.len().min(TAP_ROWS);
                            let first = start + chunk.len() - n;
                            drafter.update(&(0..n).map(|r| ContextRow { tap_row: r, slot, position: first + r })
                                .collect::<Vec<_>>())?;
                        }
                        p.done += chunk.len();
                        p.busy += timer.elapsed().as_secs_f64();
                        p.ticket.prefill(chunk.len(), p.chunks, p.plan.chunks.len(), timer);
                        // Intermediate snapshot points this chunk ends at.
                        for &(_, point) in p.plan.points.iter().filter(|&&(chunk, _)| chunk == p.chunks && !probe::cold(&p.job.probe)) {
                            cache.capture_session(p.ticket.session());
                            if let Err(error) = cache.capture_media(&family, SnapshotKind::Prompt, &p.keys.tokens()[..point],
                                p.keys.spans(), &p.placement, After::default()) {
                                tracing::warn!("snapshot point {point} not retained: {error:#}");
                            }
                        }
                        p.chunks += 1;
                        Ok(if p.done == p.tokens.len() { Chunk::Done } else { Chunk::More })
                    }).collect()
                });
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
                if p.cancelled || p.job.events.is_closed() {
                    p.ticket.cancel();
                    // A skipped final head is still successful computed KV.
                    // Park it before either the error or missing-logits path.
                    if placement.len > resume && !probe::cold(&p.job.probe) {
                        cache.capture_session(p.ticket.session());
                        if let Err(error) = cache.park_media(&family, &p.keys.tokens()[..placement.len], p.keys.spans(),
                            &placement) {
                            tracing::warn!("parking a cancelled prefill: {error:#}");
                        }
                    }
                    release(&family, &mut cache, &mut free_slots, &placement, slot);
                    continue;
                }
                if let Err(error) = &prefilled {
                    tracing::warn!("prefill failed: {error:#}");
                    let _ = p.job.events.send(Err(NativeFailure::Worker(format!("{error:#}"))));
                    release(&family, &mut cache, &mut free_slots, &placement, slot);
                    continue;
                }
                if p.first.is_none() && p.logits.is_none() {
                    tracing::warn!("prefill produced no logits");
                    release(&family, &mut cache, &mut free_slots, &placement, slot);
                    continue;
                }
                let logits = p.logits.clone();
                if resume < p.tokens.len() {
                    tracing::debug!(tokens = p.tokens.len(), cached = resume,
                        elapsed_ms = p.started.elapsed().as_millis() as u64, busy_ms = (1e3 * p.busy) as u64, "prefill");
                }
                // The prompt snapshot, taken once the first token is out (it only enqueues copies).
                let prompt = (resume < p.tokens.len()).then(|| p.keys.tokens().to_vec());
                let spans = p.keys.spans().to_vec();
                let session = p.ticket.session();
                let retain_prompt = |cache: &mut PrefixCache<HostCopyEngine<'_>>, placement: &GlmPlacement| {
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
                    let loop_abort = loop_abort.guard(p.job.finish_detail.clone(), p.id);
                    let mut request = Active {
                        spans: spans.clone(),
                        id: p.id,
                        history: p.tokens,
                        slot,
                        counts: [0; 3],
                        decoder: cuteafd_loader_io::streaming_token_decoder(&opened.snapshot, false)?,
                        job: p.job, constraint: p.constraint, placement: p.placement,
                        // An MLA drafter restored warm from its prefix mark holds history from 0.
                        draft_from: match (engine.drafter.as_ref(), slot) {
                            (Some(drafter), Some(slot)) if drafter.mla_windows_only() =>
                                drafter.mla_frontier(slot).map_or(resume, |(origin, _)| origin),
                            _ => resume,
                        }, turn: None,
                        capacity: p.capacity, lease: p.lease, next: 0, generated: 0, buffered: 0, started: Instant::now(),
                        ticket: p.ticket,
                        loop_abort,
                        looped: false,
                    };
                    request.next = match (p.first, &logits) {
                        (Some(first), _) => first,
                        (None, Some(logits)) => {
                            if probe::wants_first(&request.job.probe) {
                                probe::host_row(&request.job.probe, request.history.len(), logits);
                            }
                            request.select(logits)?
                        }
                        (None, None) => anyhow::bail!("prefill produced no first token"),
                    };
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
                            release(&family, &mut cache, &mut free_slots, &request.placement, request.slot);
                        } else {
                            active.push(request);
                        }
                    }
                    Err(error) => {
                        tracing::warn!("admission failed: {error:#}");
                        let _ = job_events.send(Err(NativeFailure::Worker(format!("{error:#}"))));
                        retain_prompt(&mut cache, &placement);
                        release(&family, &mut cache, &mut free_slots, &placement, slot);
                    }
                }
            }
            prefills.settle(!active.is_empty());
        }
        let holding: Vec<Holding<'_>> = prefills.iter().map(|p| Holding { lease: p.lease, pages: &p.placement.pages, draft: family.draft_demand(&p.placement) }).collect();
        // Ended requests (early termination, the deadlock break, closed stalls) release their
        // pages inside the round, before anything is granted.
        reserve.round(&mut cache, &family, &mut active, &mut stalled, &holding, |cache, mut request| {
            if let Some(shared) = shared.as_mut() { shared.release(request.ticket.id()); }
            if !request.job.events.is_closed() { let _ = request.finish(InferenceFinishReason::Length); }
            crate::shared::serve::retire(&mut request.ticket, request.generated, &mut requests, &mut generated_total);
            release(&family, cache, &mut free_slots, &request.placement, request.slot);
        })?;
        drop(holding);
        if active.is_empty() {
            if !stalled.is_empty() || !media.is_empty() {
                // Wait for retained pages or media encodes without spinning.
                publish(stats, requests, generated_total, 0, prefills.len(), &cache, &reserve, stalled.len());
                std::thread::park_timeout(Duration::from_millis(1));
            }
            continue;
        }
        offer()?;
        let members = active.len() as u64;
        let prefill_waiting = !prefills.is_empty();
        let cycle = Instant::now();
        let Some(finished) = runtime.block_on(lanes.run_one(|lease| decode_round(lease, engine, opened,
            &mut transport, runtime, &mut phases, &mut active, &mut shared, &mut selector, &family, &mut cache,
            &mut free_slots, trace.as_ref(), &mut trace_round)))? else {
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
            let engine_phases = std::mem::take(&mut *engine.profile.borrow_mut());
            let host = std::mem::take(&mut phases);
            let [steps, dflash, dflash_ok] = request.counts;
            let per_step = |s: f64| 1e3 * s / host[6].max(1.0);
            tracing::info!(tokens = request.generated, seconds, tok_s = request.generated as f64 / seconds,
                active = active.len(), steps, dflash, dflash_ok, gpu_wait_s = engine_phases[0],
                experts_s = engine_phases[1], head_s = engine_phases[2], "request complete");
            tracing::info!(steps = host[6], rows_per_step = host[7] / host[6].max(1.0), draft_ms = per_step(host[0]),
                plan_ms = per_step(host[1]), embed_ms = per_step(host[2]), verify_ms = per_step(host[3]),
                select_ms = per_step(host[4]), update_ms = per_step(host[5]),
                "host step phases since the last completed request (ms per step)");
            if let Some(row) = request.turn.as_ref().filter(|_| !request.looped) {
                // The conversation so far: every committed row (the last token is not in it).
                // Keyed like its prompt: image rows by their image identity.
                let keys = MediaKeys::new(&request.history, engine.cfg.vocab_size as u32, &request.spans)?;
                let rows = &keys.tokens()[..request.placement.len];
                cache.capture_session(request.ticket.session());
                if let Err(error) = cache.capture_media(&family, SnapshotKind::Turn, rows, &request.spans, &request.placement,
                    After::from_logits(row, true)) {
                    tracing::warn!("turn snapshot not retained: {error:#}");
                }
            }
            release(&family, &mut cache, &mut free_slots, &request.placement, request.slot);
        }
        cache.tick();
        publish(stats, requests, generated_total, active.len(), prefills.len(), &cache, &reserve, stalled.len());
        console::gauges(|| console::Gauges::prefix_cache(&cache, active.len() + stalled.len(), prefills.len(),
            receive.len() + kv_waiter.len() + media.len()));
        let elapsed = cycle.elapsed();
        crate::shared::phase_stats::GLOBAL.record_decode_call(elapsed.as_nanos() as u64, prefill_waiting, members);
        // Encodes in flight: wake for their completion without spinning.
        if active.is_empty() && prefills.is_empty() && !media.is_empty() { std::thread::park_timeout(Duration::from_millis(1)); }
        prefills.stepped(elapsed.as_secs_f64());
    }
    })
}

/// The lane's commit. GLM keeps no recurrent target state (a verify's
/// rejected rows just set the sequence length back during emission), so the
/// commit is the DFlash2 drafter's context update for the committed rows,
/// enqueued on the drafter's stream and ordered before its next draft.
struct DraftContext<'d, 'a> {
    drafter: Option<&'d super::drafter::GlmDrafter<'a>>,
    context: Vec<ContextRow>,
}

impl LaneCommit for DraftContext<'_, '_> {
    fn begin(&mut self) -> Result<()> {
        self.drafter.map_or(Ok(()), |drafter| drafter.update(&self.context))
    }
    fn ready(&mut self) -> Result<bool> { Ok(true) }
    fn publish(&mut self) -> Result<()> { Ok(()) }
    fn abort_and_drain(&mut self) -> Result<()> { Ok(()) }
}

/// One round of lane 0 (GLM's only decode lane, `LaneSupport::One`): draft,
/// plan, verify on the lane's decode link, select, emit and commit. `None`
/// when the step failed and its requests were released.
#[allow(clippy::too_many_arguments)]
/// The serving decode path the verify-timing probe drives.
struct TimingTarget<'r, 'e, 'l, 'a> {
    engine: &'r GlmEngine<'e>,
    transport: Option<&'r mut SparkLink<'l>>,
    runtime: &'r tokio::runtime::Runtime,
    selector: &'r mut TokenSelector<'a>,
    logits: Option<crate::shared::token_io::DeviceLogits>,
}

impl probe::verify_timing::VerifyTarget for TimingTarget<'_, '_, '_, '_> {
    type Placement = GlmPlacement;
    fn prefill(&mut self, placement: &mut GlmPlacement, tokens: &[u32]) -> Result<()> {
        let experts = self.transport.as_deref_mut().map(|t| (t, self.runtime));
        self.engine.prefill_device(placement, tokens, experts, 1)?.context("verify timing needs every layer")?;
        Ok(())
    }
    fn verify(&mut self, step: &mut [(&mut GlmPlacement, usize)], tokens: &[u32], forced: Option<usize>)
        -> Result<probe::verify_timing::Buckets> {
        let experts = self.transport.as_deref_mut().map(|t| (t, self.runtime));
        let (logits, buckets) = self.engine.verify_timing_device(step, tokens, experts, forced)?;
        self.logits = Some(logits.context("verify timing needs every layer")?);
        Ok(buckets)
    }
    fn select(&mut self, batch: &SelectBatch) -> Result<usize> {
        Ok(self.selector.select(self.logits.as_ref().context("selection before a verify")?, batch)?.len())
    }
    fn synchronize(&mut self) -> Result<()> { self.engine.synchronize() }
    fn len(placement: &GlmPlacement) -> usize { placement.len }
    fn reset(placement: &mut GlmPlacement, len: usize) { placement.len = len; }
    fn replay_ready(&self) -> bool { self.engine.production_replay_ready() }
}

/// Runs a verify-timing probe on scratch sequences of an idle server: cold pages that fit the
/// free pool without evicting retained prefixes, no drafter slot, nothing captured or committed;
/// every page goes back before the next request.
#[allow(clippy::too_many_arguments)]
fn verify_timing<'a>(engine: &GlmEngine<'_>, opened: &Opened, family: &GlmPrefix<'_, 'a>,
    cache: &mut PrefixCache<HostCopyEngine<'a>>, selector: &mut TokenSelector<'_>, transport: Option<&mut SparkLink<'_>>,
    runtime: &tokio::runtime::Runtime, job: NativeRequest, tokens: Vec<u32>,
    timing: Result<cuteafd_api::openai::probe::verify_timing::VerifyTiming>) {
    let probe = job.probe.clone().expect("verify timing is a probe");
    let mut placements: Vec<GlmPlacement> = Vec::new();
    let result = (|| -> Result<cuteafd_api::openai::probe::verify_timing::VerifyTimingRecord> {
        let timing = timing?;
        let capacity = timing.context + timing.max_rows() + 1;
        ensure!(capacity < engine.max_context, "verify timing rows exceed the context");
        ensure!(transport.is_some() || engine.skip_routed() || engine.has_local(), "verify timing needs the routed experts");
        probe::admitted(&job.probe, "glm5", &tokens, 0);
        for _ in 0..timing.sequences() {
            let need = cache.pool().need_for(0..cache.pool().pages_for(capacity));
            ensure!(cache.pool().fits(need), "verify timing scratch pages do not fit the free pool without eviction");
            // Over BMS pages each scratch sequence stages its rows in a slot of its own (given back
            // with its pages below).
            let bms_slot = engine.take_bms_slot()?;
            let admitted = match cache.admit_cold(family, capacity, capacity,
                |pages| GlmPlacement { pages, len: 0, draft_slot: None, bms_slot }) {
                Ok(admitted) => admitted,
                Err(error) => { engine.give_bms_slot(bms_slot); anyhow::bail!("{error:#}"); }
            };
            placements.push(admitted.placement);
        }
        let mut target = TimingTarget { engine, transport, runtime, selector, logits: None };
        probe::verify_timing::run(&mut target, Some(&opened.library), "glm5", &timing, &tokens, &mut placements)
    })();
    // Drained before release: the scratch pages' last readers are complete.
    let drained = engine.synchronize();
    let mut slots = Vec::new();
    for placement in &placements { release(family, cache, &mut slots, placement, None); }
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

async fn decode_round(lease: LaneLease<'_>, engine: &GlmEngine<'_>, opened: &Opened,
    transport: &mut Option<&mut SparkLink<'_>>, runtime: &tokio::runtime::Runtime, phases: &mut [f64; 8],
    active: &mut Vec<Active<'_>>, shared: &mut Option<DraftPolicy>,
    selector: &mut TokenSelector<'_>, family: &GlmPrefix<'_, '_>, cache: &mut PrefixCache<HostCopyEngine<'_>>,
    free_slots: &mut Vec<usize>, trace: Option<&crate::shared::speculation_trace::Trace>,
    trace_round: &mut u64) -> Result<Option<Vec<bool>>> {
    let drafter = engine.drafter.as_ref();
    let mut tally = console::Step::begin(lease.index());
    let (phases_before, engine_before) = (*phases, tally.live().then(|| *engine.profile.borrow()));
    // Rows each sequence may add after its next token. Over BMS pages no verify window crosses
    // a page end (RFC #402 C5).
    let room = engine.verify_rows.saturating_sub(active.len());
    let bms = engine.cfg.kv_cache.is_bms();
    let limits: Vec<usize> = active.iter().map(|a| if probe::no_speculation(&a.job.probe) { 0 } else {
        room.min(a.job.max_tokens - a.generated - 1).min(a.capacity - a.placement.len - 1)
            .min(reserved_drafts(a.placement.len, a.placement.pages.len(), PAGE_ROWS))
            .min(crate::shared::draft::length::DraftLength::page_clamp(bms, a.placement.len)) }).collect();
    // The drafter's batch takes the first requests with a ring slot and room.
    let mut batch = drafter.map_or(0, |d| d.max_batch_sequences());
    let requests: Vec<(u64, usize)> = active.iter().zip(&limits).map(|(a, &limit)| {
        let drafts = a.slot.is_some() && limit > 0 && batch > 0;
        if drafts { batch -= 1; }
        (a.ticket.id(), if drafts { limit } else { 0 })
    }).collect();
    let depths = shared.as_mut().map_or_else(|| vec![0; active.len()], |policy| policy.plan(&requests, engine.verify_rows));
    let run_draft = depths.iter().any(|&depth| depth > 0);
    let timer = Instant::now();
    let drafted: Vec<Option<crate::shared::speculation::dflash::Draft>> = match drafter {
        Some(drafter) if run_draft => {
            let seqs: Vec<(usize, DraftSeq)> = active.iter().enumerate()
                .filter_map(|(i, a)| a.slot.filter(|_| depths[i] > 0).map(|slot| (i, DraftSeq { slot, anchor: a.next, position: a.placement.len,
                    valid_from: a.draft_from })))
                .collect();
            let drafts = engine.draft_target_head().and_then(|head|
                drafter.draft_device(&seqs.iter().map(|(_, s)| *s).collect::<Vec<_>>(), &engine.embedding, head));

            let mut out = vec![None; active.len()];
            match drafts {
                Ok(drafts) => {
                    for ((i, _), draft) in seqs.into_iter().zip(drafts) {
                        out[i] = Some(draft);
                    }
                }
                // Drafts only speed decoding up; the step verifies the next tokens alone.
                Err(error) => tracing::warn!("DFlash2 draft failed: {error:#}"),
            }
            out
        }
        _ => vec![None; active.len()],
    };
    let draft_s = timer.elapsed().as_secs_f64();
    phases[0] += draft_s;
    let timer = Instant::now();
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
            let mut shaped: Vec<_> = active.iter().zip(proposals.iter_mut()).zip(&drafted).map(|((a, tokens), d)| Proposal {
                id: a.ticket.id(), tokens, head: d.as_ref().map(|d| d.confidence.as_slice()), history: &a.history,
                greedy: a.job.sampling.is_greedy(), constraint: a.constraint.as_ref(),
            }).collect();
            let min_end = active.iter().map(|a| a.placement.len + 1).max().unwrap_or(1);
            let max_end = active.iter().zip(&limits).map(|(a, &room)| a.placement.len + room + 1).max().unwrap_or(min_end);
            policy.shape_with_padding(&mut shaped, engine.verify_rows, None, |rows|
                Some(engine.verify_explore_bucket(rows, min_end, max_end)))
        }
        None => crate::shared::draft::history::ShapedRound::truncate_without_policy(
            &mut proposals,
            active.iter().map(|a| a.constraint.as_ref()),
        ),
    };
    let sequences: Vec<Vec<u32>> = active.iter().zip(&proposals)
        .map(|(a, proposal)| std::iter::once(a.next).chain(proposal.iter().copied()).collect())
        .collect();
    let copy_windows = trace.map(|_| active.iter().zip(&drafted).map(|(a, d)| {
        let (start, suffix, tokens) = crate::shared::draft::copy::trace_window(&a.history,
            d.as_ref().map_or(0, |d| d.tokens.len()) + crate::shared::draft::copy::COPY_EXTENSION);
        crate::shared::speculation_trace::record! {start: start, matched_suffix: suffix, tokens: tokens.to_vec()}
    }).collect::<Vec<_>>());
    let mut poisoned: Vec<Option<String>> = vec![None; sequences.len()];
    let starts: Vec<usize> = active.iter().map(|a| a.placement.len).collect();
    let tokens: Vec<u32> = sequences.iter().flatten().copied().collect();
    phases[1] += timer.elapsed().as_secs_f64();
    // Each row draws at the position after it, masked along its sequence's drafts.
    let timer = Instant::now();
    let want_forced_trace = trace.is_some();
    let mut batch = crate::shared::token_io::TracedSelectBatch::new(want_forced_trace);
    for (i, ((a, rows), &start)) in active.iter().zip(&sequences).zip(&starts).enumerate() {
        // A grammar failure fails that sequence alone, after the step.
        poisoned[i] = batch.push_sequence_isolated_with_stop(
            a.job.sampling, a.constraint.as_ref(), rows, start as u64 + 1,
            engine.cfg.vocab_size, &a.job.stop_token_ids, a.generated, a.job.stop_policy(),
        );
    }
    let raw_all_masks_none: Vec<bool> = (0..sequences.len()).map(|i| batch.raw_all_masks_none(i)).collect();
    let raw_forced: Vec<Vec<Option<u32>>> = if want_forced_trace {
        (0..sequences.len()).map(|i| batch.raw_forced_tokens(i).to_vec()).collect()
    } else {
        Vec::new()
    };
    phases[2] += timer.elapsed().as_secs_f64();
    cuteafd_transport::route_log::step(|| active.iter().zip(&sequences).map(|(a, s)| (a.id, s.len() as u32)).collect());
    let mut rows: Vec<(&mut GlmPlacement, usize)> = active.iter_mut().zip(&sequences)
        .map(|(a, s)| (&mut a.placement, s.len())).collect();
    let timer = Instant::now();
    let step = engine.verify_device(&mut rows, &tokens, transport.as_deref_mut().map(|t| (t, runtime)))
        .and_then(|logits| logits.context("decode needs every layer"))
        .and_then(|logits| Ok((selector.select(&logits, &batch.batch)?, logits)));
    let (selected, logits) = match step {
        Ok(step) => step,
        Err(error) => {
            tracing::warn!("decode step failed: {error:#}");
            for request in active.drain(..) {
                if let Some(shared) = shared.as_mut() { shared.release(request.ticket.id()); }
                let _ = request.job.events.send(Err(NativeFailure::Worker(format!("{error:#}"))));
                release(family, cache, free_slots, &request.placement, request.slot);
            }
            return Ok(None);
        }
    };
    let verify_ms = timer.elapsed().as_secs_f64() * 1e3;
    phases[3] += verify_ms / 1e3;
    phases[6] += 1.0;
    phases[7] += tokens.len() as f64;
    let timer = Instant::now();
    let mut offset = 0;
    let mut context = Vec::new();
    let before: Vec<usize> = active.iter().map(|a| a.history.len()).collect();
    // A normal finish's turn snapshot keeps the row that produced the last token.
    let retain_turn = cache.enabled();
    let mut verified = vec![(0usize, 1usize, true); active.len()];
    let finished: Vec<bool> = active.iter_mut().zip(&sequences).zip(&starts).enumerate()
        .map(|(i, ((request, rows), start))| {
        if let Some(error) = poisoned[i].take() {
            let _ = request.job.events.send(Err(NativeFailure::Worker(error)));
            verified[i] = (rows.len(), 1, true);
            offset += rows.len();
            return true;
        }
        let mut finished = false;
        let mut cancelled = false;
        for j in 0..rows.len() {
            // Rows 0..=j are committed; the token row j produces is next.
            request.placement.len = start + j + 1;
            probe::decode_row(&opened.library, &request.job.probe, &logits, offset + j, request.generated,
                request.history.len());
            match take(request.constraint.as_mut(), &selected[offset + j]).and_then(|t| Ok((t, request.emit(t)?))) {
                Ok((token, done)) => {
                    finished = done;
                    if done {
                        // A normal finish (the client took the last chunk): the row that
                        // produced the last token follows the turn snapshot.
                        if retain_turn && !request.looped && !probe::cold(&request.job.probe) {
                            request.turn = logits.row_host(&opened.library, offset + j)
                                .inspect_err(|error| tracing::warn!("turn logits: {error:#}")).ok();
                        }
                    }
                    if done || rows.get(j + 1) != Some(&token) {
                        break;
                    }
                }
                Err(error) => {
                    let _ = request.job.events.send(Err(NativeFailure::Worker(format!("{error:#}"))));
                    finished = true;
                    cancelled = true;
                    break;
                }
            }
        }
        let committed = request.placement.len - start;
        if let Some(slot) = request.slot.filter(|_| !finished) {
            context.extend((0..committed).map(|r| ContextRow { tap_row: offset + r, slot, position: start + r }));
        }
        offset += rows.len();
        let (drafted, accepted) = (rows.len() - 1, committed - 1);
        // A stop the next draft agreed with, or a cancellation, is not a miss.
        let censored = cancelled || history::finish_censored(finished, committed, rows, request.history.last().copied());
        verified[i] = (rows.len(), committed, censored);
        request.counts[0] += 1;
        request.counts[1] += drafted;
        request.counts[2] += accepted;
        finished
    }).collect();
    phases[4] += timer.elapsed().as_secs_f64();
    // Over BMS pages, seal every page this round's host commits completed (at most one per
    // request: the verify clamp), on the engine stream before the drafter commit, the next
    // step, a turn snapshot or any release.
    if bms {
        engine.seal_committed(&active.iter().zip(&starts).map(|(a, &start)| (&a.placement, start)).collect::<Vec<_>>())?;
    }
    let timer = Instant::now();
    lanes::commit(&mut DraftContext { drafter, context }).await?;
    phases[5] += timer.elapsed().as_secs_f64();
    if let Some(policy) = shared.as_mut() {
        let outcomes: Vec<_> = active.iter().zip(&verified).map(|(a, &(rows, accepted, censored))|
            history::outcome(a.ticket.id(), rows, accepted, censored)).collect();
        policy.observe_timed(&outcomes, Some(history::RoundTiming::since(tally.lane(),
            tally.started(), draft_s, verify_ms / 1e3, starts.clone())));
    }
    if let Some(trace) = trace {
        *trace_round += 1;
        let line = crate::shared::speculation_trace::record! {
            round: *trace_round, spec: sequences.iter().any(|rows| rows.len() > 1),
            request_ids: active.iter().map(|a| a.ticket.id()).collect::<Vec<_>>(),
            starts: starts.clone(),
            prompt_ids: active.iter().zip(&starts).map(|(a, &start)|
                (a.counts[0] == 1).then(|| a.history[..start].to_vec())).collect::<Vec<_>>(),
            lengths: sequences.iter().map(|s| s.len() - 1).collect::<Vec<_>>(),
            accepted: verified.iter().map(|v| v.1.saturating_sub(1)).collect::<Vec<_>>(),
            neural_tokens: drafted.iter().map(|d| d.as_ref().map(|d| d.tokens.clone())).collect::<Vec<_>>(),
            neural_features: drafted.iter().map(|d| d.as_ref().map(|d| d.features.clone())).collect::<Vec<_>>(),
            copy_windows: copy_windows,
            verify_tokens: sequences.clone(),
            committed_tokens: active.iter().zip(&before).map(|(a, &n)| a.history[n..].to_vec()).collect::<Vec<_>>(),
            finished: finished.clone(),
        };
        if let Err(error) = trace.write(line) {
            tracing::warn!(%error, "GLM speculation trace write failed");
        }
    }
    let mut trace_members = trace.map(|_| Vec::with_capacity(active.len()));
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
    if let (Some(trace), Some(members)) = (trace, trace_members) {
        crate::shared::constraints::emit_round_trace(trace, "glm5", tally.lane(), members);
    }
    tally.end(|| {
        let host = |i: usize| 1e6 * (phases[i] - phases_before[i]);
        let engine_now = *engine.profile.borrow();
        let gpu = |i: usize| engine_before.map_or(f64::NAN, |before| 1e6 * (engine_now[i] - before[i]));
        vec![("draft", host(0)), ("plan", host(1)), ("rows", host(2)), ("verify", host(3)), ("emit", host(4)),
            ("update", host(5)), ("gpu", gpu(0)), ("experts", gpu(1)), ("head", gpu(2))]
    });
    Ok(Some(finished))
}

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
mod lane_tests {
    #[test]
    fn publish_keeps_reconciliation_but_leaves_graph_inventory_to_http() {
        let source = include_str!("serve.rs");
        let publish = source.split_once("\nfn publish(").unwrap().1
            .split_once("\nfn schedule(").unwrap().0;
        assert!(publish.contains("capture(\"first_request\")"));
        assert!(!publish.contains("graph_capture_stats"));
        let api = crate::shared::source_paths::read_shared_source("api.rs");
        assert!(api.contains("profile.stats_diagnostics = Some(collect_stats)"));
        let collect = api.split_once("fn collect_stats(").unwrap().1.split_once("\n}").unwrap().0;
        assert!(collect.contains("crate::shared::probe::graph_capture_stats(stats)"));
    }

    #[test]
    fn final_chunk_cancellation_parks_before_error_or_missing_head() {
        let source = include_str!("serve.rs");
        let finish = source.split_once(concat!("for (mut p, pre", "filled) in finished {")).unwrap().1
            .split_once("let logits = p.logits.clone();").unwrap().0;
        let cancel = finish.find("if p.cancelled || p.job.events.is_closed()").unwrap();
        let park = finish.find("cache.park_media(").unwrap();
        let error = finish.find("if let Err(error) = &prefilled").unwrap();
        let missing_head = finish.find("prefill produced no logits").unwrap();
        assert!(cancel < park && park < error && error < missing_head);
        let cancelled = &finish[cancel..error];
        assert!(cancelled.contains("p.ticket.cancel()"));
        assert!(cancelled.contains("placement.len > resume"));
        assert!(cancelled.contains("release(&family") && cancelled.contains("continue;"));
        assert!(!cancelled.contains("prefilled.is_err()"));
    }

    #[test]
    fn decode_runs_as_lane_zero_of_a_shared_lane_set() {
        let source = include_str!("serve.rs");
        let schedule = source.split_once("\nfn schedule(").unwrap().1
            .split_once("\n/// The lane's commit.").unwrap().0;
        // One lane (`LaneSupport::One`): every decode round, and only it, runs on the set.
        assert_eq!(schedule.matches("lanes.run_one(|lease| decode_round(lease,").count(), 1);
        assert!(!schedule.contains("lanes.run(") && !schedule.contains("lanes.join("));
        assert!(!schedule.contains("engine.verify_device(&mut rows,"), "no private decode round remains");
        let round = source.split_once("\nasync fn decode_round").unwrap().1
            .split_once("\n#[cfg(test)]").unwrap().0;
        assert!(round.contains("console::Step::begin(lease.index())"));
        assert!(round.contains("lanes::commit(&mut DraftContext { drafter, context }).await?;"));
        assert!(!round.contains("drafter.update("), "the drafter commit goes through the lane commit");
    }
}

#[cfg(test)]
mod draft_tests {
    use super::*;

    #[test]
    fn streamed_scoring_dispatch_uses_the_checkpoint_engine_without_an_allowlist() {
        let source = include_str!("serve.rs");
        let scoring = source.split_once("if let Some(from) = probe::scoring(&job.probe)").unwrap().1
            .split_once("release(&family").unwrap().0;
        assert!(scoring.contains("engine.prefill_streamed_scoring("));
        assert!(scoring.contains("engine.prefill_capacity()"));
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
                cuteafd_loader_glm5::placement::families::glm5::draft_window_mark_bytes(&layout)?));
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

#[cfg(test)]
mod prefill_step_tests {
    use super::*;

    #[test]
    fn a_probed_prompt_reports_every_prefill_step_that_ran_it() {
        crate::test_support::check_reported_prefill_steps(|job, tokens, resume, plan, lease| {
            let keys = MediaKeys::new(&tokens, 2, &[]).unwrap();
            let media = RequestMedia::new(Vec::new(), 1, tokens.len()).unwrap();
            let placement = GlmPlacement { pages: Vec::new(), len: resume, draft_slot: None, bms_slot: None };
            Prefill { job, constraint: None, tokens, keys, media, done: resume, resume, plan, chunks: 0,
                cancelled: false, placement, capacity: 0, lease, slot: None, logits: None, first: None,
                started: Instant::now(), busy: 0.0, id: 0, ticket: console::Ticket::new(0, 0, None) }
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
        (
            Active {
                job,
                spans: Vec::new(),
                id,
                history: vec![2; 4],
                slot: Some(id as usize),
                counts: [0; 3],
                constraint,
                placement: GlmPlacement { pages: vec![0], len: 4, draft_slot: None, bms_slot: None },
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
    fn glm5_constrained_spec_matches_decode_bitwise_and_reports_pre_truncation_proposals() {
        let src = include_str!("serve.rs");
        let code = src.split("#[cfg(test)]").next().unwrap();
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
            let mut policy = drafts_on.then(|| DraftPolicy::new(Default::default(), 4, cuteafd_core::HeadScore::Logit));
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
                let heads = [3.0f32, 3.0, -2.0, -4.0];
                let shaped_round = if let Some(policy) = policy.as_mut() {
                    let reqs: Vec<_> = live.iter().map(|&i| (active[i].ticket.id(), active[i].job.max_tokens.saturating_sub(active[i].generated + 1))).collect();
                    let _ = policy.plan(&reqs, 10);
                    let mut props: Vec<_> = live.iter().zip(proposals.iter_mut()).map(|(&i, tokens)| Proposal {
                        id: active[i].ticket.id(), tokens, head: Some(&heads), history: &active[i].history,
                        greedy: active[i].job.sampling.is_greedy(), constraint: active[i].constraint.as_ref(),
                    }).collect();
                    policy.shape_with_padding(&mut props, 10, None, |r| Some(r.next_multiple_of(4)))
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
                    let mut done = false;
                    for j in 0..rows.len() {
                        active[i].placement.len = start + j + 1;
                        let sel_row = &batch.batch.rows[row_idx + j];
                        let logits = row_logits(i, start + j + 1);
                        let selected = sel_row.sampling.select_token(&logits, sel_row.mask.as_deref(), sel_row.position)
                            .map(|t| crate::shared::token_io::Selected { token: t as u32, logprob: None });
                        let tok = take(active[i].constraint.as_mut(), &selected).unwrap();
                        done = active[i].emit(tok).unwrap();
                        if done || rows.get(j + 1) != Some(&tok) { break; }
                    }
                    let committed = active[i].placement.len - start;
                    let censored = history::finish_censored(done, committed, rows, active[i].history.last().copied());
                    outcomes.push(history::outcome(active[i].ticket.id(), rows.len(), committed, censored));
                    if done { done_flags[i] = true; }
                    row_idx += rows.len();
                }
                if let Some(policy) = policy.as_mut() {
                    policy.observe_timed(&outcomes, None);
                    for &i in &live { if done_flags[i] { policy.release(active[i].ticket.id()); } }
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
            assert_eq!(on, off, "glm5 C4 mixed constrained batch {label}: drafts ON != drafts OFF");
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
        // Simulates P2P probe fallback to 1 card with vision off (`media_turn = None`):
        // the scheduler must still attach to the process-wide paired GpuTurn so
        // co-resident sidecars do not fail closed with "never attached".
        let resolved = super::resolve_scheduler_gpu_turn(None)
            .expect("1-card P2P fallback must still resolve process_paired_turn");
        assert!(std::sync::Arc::ptr_eq(&resolved, &turn));
        let _media = SchedulerMedia::new(Some(resolved.as_ref())).unwrap();
        assert!(turn.is_scheduler_attached());
        drop(_media);
        assert!(acquire_sidecar_turn(Some(&turn)).is_err());
    }
}
