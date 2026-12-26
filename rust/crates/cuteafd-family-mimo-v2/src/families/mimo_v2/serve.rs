//! OpenAI-compatible API over the MiMo V2 engine: continuous batching with
//! continuous unit-pipelined prefill spans and one decode-shaped step for every
//! active sequence, verifying drafts.
//!
//! MiMo keeps no recurrent state: full layers write paged records and SWA
//! layers a 256-slot ring that outlives the 128-token window by more than a
//! step's rows, so a verify whose drafts are rejected just sets the
//! sequence length back.
//!
//! Prefix cache (`cuteafd_engine::prefix` over `super::prefix::MimoPrefix`):
//! admission looks the prompt up, restores the longest retained exact
//! frontier (shared pages, the copied tail page, the SWA/MTP mark) and
//! prefills only the rest; a whole-prompt hit takes its first token from the
//! retained logits. The prompt is retained at prompt end (a `Prompt`
//! snapshot, unless it was a whole hit), the conversation at a normal finish
//! (`Turn`, EOS or max_tokens with the client still there); a prefill whose
//! client left is parked at its last chunk boundary; a decode whose client
//! left is not retained. `prompt_cache_hit_tokens` reports the restored rows.
use super::dflash::{ContextRow, DraftSeq};
use super::mtp::MtpSeq;
use super::engine::{MimoEngine, MimoPlacement, PAGE_ROWS};
use super::prefix::MimoPrefix;
use super::serve_failures::FailureRecipients;
use crate::shared::prefix::HostCopyEngine;
use cuteafd_engine::media::{EmbeddingCache, MediaAdmission, MediaPoll, MediaReady, MediaWaiter, RequestMedia, MediaKeys};
use cuteafd_engine::prefix::{After, MarkArena, PrefixCache, PrefixConfig, PrefixFamily, SnapshotKind};
use crate::shared::draft::history::{self, Policy as DraftPolicy, Proposal};
use crate::shared::draft::length::DraftLength;
use super::{open, Opened};
use crate::shared::token_io::{SelectBatch, SelectPlacement, TokenSelector};
use crate::shared::prefill_pipeline::PrefillUnitObserver;
use crate::shared::prefill_share::{add_phases, isolated_phases, Chunk, DecodeShareArgs, StepPrompt};
use anyhow::{Context, Result};
use cuteafd_api::openai::chat::qwen4::QwenEncoding;
use cuteafd_api::openai::{
    InferenceChunk, InferenceFinishReason, ModelEncoding, ModelProfile, NativeFailure, NativeRequest,
    PromptUsage,
};
use crate::shared::console;
use crate::shared::serve::lanes::{self, LaneCommit, LaneLease, LaneSet};
use crate::shared::kv_reserve::{reserved_drafts, Holding, Reserve, Reserving};
use cuteafd_engine::reserve::Lease;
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
    /// Sequences decoding at once (each holds an SWA ring).
    #[arg(long)]
    pub max_sequences: Option<usize>,
    /// Bounded pending API requests (defaults to concurrency).
    #[arg(long, env = "CUTEAFD_HTTP_QUEUE_DEPTH")]
    pub http_queue_depth: Option<usize>,
    /// Time a caller waits for a pending-queue permit.
    #[arg(long, env = "CUTEAFD_HTTP_QUEUE_WAIT_MS", default_value_t = 25_000)]
    pub http_queue_wait_ms: u64,
    // Keep these opt-in defaults; promote-or-delete decision: https://github.com/tpurtell/cuteafd/issues/403.
    /// Target seconds per long prefill chunk while another request decodes (experimental).
    #[arg(long, env = "CUTEAFD_MIMO_PREFILL_CHUNK_S")]
    pub prefill_chunk_s: Option<f64>,
    /// Wait for an identical in-flight prefill's snapshot before admitting an extension.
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

pub use crate::shared::prefix::{PrefixArgs, Toggle};
use crate::shared::probe;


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
    {
        cuteafd_bench::context::set_resolved("prefill-scoring", "streamed");
    }
    args.draft_length.report_inactive(args.engine.draft.is_some() || args.engine.mtp > 0);
    let max_sequences = crate::shared::memory::budget::serving_concurrency(
        args.max_sequences, &args.engine.native_lib, args.engine.device)?;
    cuteafd_core::concurrency::validate("mimo_v2", max_sequences as u64)?;
    args.prefix.resolve_entries(max_sequences as usize);
    anyhow::ensure!(args.prefill_chunk_s.is_none_or(|s| s.is_finite() && s > 0.0 && s <= 5.0),
        "--prefill-chunk-s must be finite and in (0, 5]");
    anyhow::ensure!(args.prefill_chunk_s.is_none() || args.decode_share.decode_share > 0.0,
        "--prefill-chunk-s requires a positive --decode-share");
    let api = args.api.load()?;
    let snapshot: PathBuf = args.engine.snapshot.clone();
    // MiMo's template and tool calls follow Qwen3-Coder's XML (`<tool_call>
    // <function=NAME><parameter=KEY>VALUE</parameter>`), its reasoning `<think>`.
    let encoding = QwenEncoding::from_snapshot(&snapshot)?;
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
    let (worker_stats, max_sequences) = (stats.clone(), max_sequences);
    let draft = Policy { length: args.draft_length,
        decode_share: args.decode_share, chunk_s: args.prefill_chunk_s,
        snapshot_wait: args.mimo_snapshot_wait };
    let prefix = args.prefix.clone();
    let layout = console_layout(&args, &profile.id, max_sequences, 0);
    let vision = args.vision;
    let audio = args.audio;
    let remote = super::media::RemoteVision::from_args(&args)?;
    let remote_audio = super::media::RemoteAudio::from_args(&args)?;
    let media_cache_bytes = args.media_cache_bytes;
    let worker = tokio::task::spawn_blocking(move ||
        serve_loop(engine_args, receive, ready_tx, worker_stats, max_sequences, draft, prefix, vision, audio,
            media_cache_bytes, remote, remote_audio, layout, args.console.console_text, args.loop_abort.config()));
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
    let router = cuteafd_api::openai::router_for_model(queue, limits, stats, Duration::from_millis(args.http_queue_wait_ms),
        hub.clone(), api.serve(profile.clone(), &snapshot)?);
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
    layout.hardware = console::hardware(1 + usize::from(args.engine.split_device.is_some()), sparks,
        args.engine.local_experts);
    layout.split = args.engine.split_device.map(|_| "head split".into());
    layout.concurrency = max_sequences;
    let policy = args.draft_length.label(native);
    let drafter = if args.engine.draft.is_some() { Some("DFlash") } else if args.engine.mtp > 0 { Some("MTP") } else { None };
    layout.speculator = drafter.map(|name| console::Speculator {
        name: name.into(), positions: native, policy });
    layout.steps = vec![
        StepGroup::new("Decode step", "host clock", &[("round.cycle", "step", Target),
            ("draft", "draft (DFlash / MTP)", Accepted), ("plan", "draft plan + copy windows", Ink),
            ("verify", "verify pass + token selection", Target), ("emit", "accept + stream + drafter context", Ink)]),
        StepGroup::new("Verify pass", "host clock, engine phases", &[
            ("gpu", "GPU until expert exchanges", Rtx), ("experts", "expert exchanges", Spark)]),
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
    chunk_s: Option<f64>,
    snapshot_wait: bool,
}

type VisionReady = Option<(Option<Arc<cuteafd_api::openai::media::MediaPreparer>>,
    Option<Arc<cuteafd_api::openai::media::audio::AudioPreparer>>, Option<Arc<std::sync::atomic::AtomicBool>>, Option<Arc<std::sync::atomic::AtomicBool>>)>;

fn serve_loop(mut args: super::EngineArgs, mut receive: mpsc::Receiver<NativeRequest>,
    ready: tokio::sync::oneshot::Sender<Result<(usize, VisionReady, Arc<cuteafd_api::openai::ConsoleHub>)>>, stats: Arc<Mutex<serde_json::Value>>, max_sequences: usize,
    draft: Policy, prefix: PrefixArgs, vision: cuteafd_loader_plan::plan::MediaMode, audio: cuteafd_loader_plan::plan::MediaMode, media_cache_bytes: Option<u64>, remote: Option<super::media::RemoteVision>, remote_audio: Option<super::media::RemoteAudio>,
    mut layout: console::Layout, console_text: bool,
    loop_abort: crate::shared::loop_abort::LoopAbortConfig) -> Result<()> {
    let opened = match open(&args) {
        Ok(opened) => opened,
        Err(error) => {
            let _ = ready.send(Err(anyhow::anyhow!("{error:#}")));
            return Ok(());
        }
    };
    let (mut vision, prefix) = match super::media::ReadyVision::load(&args, &opened.library, vision, audio, &prefix, media_cache_bytes, remote, remote_audio) {
        Ok(vision) => vision,
        Err(error) => { let _ = ready.send(Err(error)); return Ok(()); }
    };
    args.planner_media_weights = vision.as_ref().and_then(|vision| vision.weights);
    let media_push = vision.as_mut().map(|v| std::mem::take(&mut v.push)).unwrap_or_default();
    let preparer = vision.as_ref().and_then(|vision| vision.preparer.clone());
    let audio_preparer = vision.as_ref().and_then(|vision| vision.audio_preparer.clone());
    let (encoder, bytes) = vision.map_or((super::media::Encoder::Off, 0), |vision|
        (vision.encoder, vision.cache_bytes));
    let health = encoder.health_handle_for(false);
    let audio_health = encoder.health_handle_for(true);
    let mut media = MediaAdmission::new(EmbeddingCache::new(bytes), encoder, 16);
    let mut ready = Some(ready);
    let result = opened.with_engine_reserved_media(&args, Some((&prefix, max_sequences)), media_push.records(),
        cuteafd_loader_mimo_v2::families::mimo_v2::MimoPrefillOutput::LastRow, |engine, host_config| {
        layout.speculator = engine.drafter.as_ref().map(|draft| ("DFlash", draft.cfg.drafts()))
            .or_else(|| engine.mtp.as_ref().map(|mtp| ("MTP", mtp.stages.len())))
            .map(|(name, native)| console::Speculator { name: name.into(), positions: native,
                policy: draft.length.label(native) });
        let mut hub = Some(console::hub(console_text, || Ok(layout)));
        media_push.commit()?;
        anyhow::ensure!(engine.weights.layers.len() == engine.cfg.layers, "serve-mimo needs every layer");
        anyhow::ensure!(engine.has_experts(), "serve-mimo needs --peers (or --local-experts) for the routed experts");
        let spark = args.peers.is_some() && !args.local_experts;
        console::layer_classes(engine.weights.layers.iter().map(|l| console::layer_class(l.dense, spark)).collect());
        // Best-effort prewarm of the selected checkpoint/layout row shapes.
        // Serving misses capture within the same reserve or run eagerly.
        let started = std::time::Instant::now();
        // The startup graph ladder spans the boot capacity, whatever the budget.
        let graphs = engine.capture_decode_graphs(engine.decode_rows())?;
        if graphs > 0 {
            tracing::info!(graphs, rows = engine.decode_rows(), elapsed_ms = started.elapsed().as_millis() as u64,
                "MiMo decode graphs captured");
        }
        engine.check_tp2_routers()?;
        anyhow::ensure!(preparer.is_none() || media.encoder().available_for(false), "vision encoder unavailable before readiness");
        anyhow::ensure!(audio_preparer.is_none() || media.encoder().available_for(true), "audio encoder unavailable before readiness");
        schedule(engine, &opened, &args.snapshot, &mut receive, &stats, max_sequences, draft, &prefix,
            loop_abort, args.token_io.token_select, host_config, &mut media, preparer.as_deref(), || {
                if let Some(ready) = ready.take() {
                    let _ = ready.send(Ok((engine.max_context, (preparer.is_some() || audio_preparer.is_some()).then(|| (preparer.clone(), audio_preparer.clone(), health.clone(), audio_health.clone())), hub.take().expect("console hub"))));
                }
            })
    });
    crate::shared::serve::forward_initialization(result, ready.is_some(), "MiMo initialization failed", |error| {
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
    plan: cuteafd_engine::prefix::PointPlan,
    /// Chunks prefilled so far.
    chunks: usize,
    /// The client left mid-prefill: its prefilled rows are parked as a prompt snapshot.
    cancelled: bool,
    placement: super::engine::MimoPlacement,
    capacity: usize,
    lease: Lease,
    slot: Option<usize>,
    /// The last prompt row's logits: a whole-prompt hit's retained row, or
    /// (with the prefix cache on) the prefill's, for the prompt snapshot.
    logits: Option<Vec<f32>>,
    /// The first generated token, selected on the device after the last chunk.
    first: Option<u32>,
    started: Instant,
    /// Seconds in this prompt's chunks, and their engine phases.
    busy: f64,
    phases: [f64; 2],
    ticket: console::Ticket,
}

struct Active<'a> {
    job: NativeRequest,
    /// Prompt and generated tokens, for copy-window drafts.
    history: Vec<u32>,
    keyed_history: Vec<u32>,
    media: RequestMedia,
    /// The sequence's DFlash ring slot (None: no DFlash state).
    slot: Option<usize>,
    /// Recent DFlash (proposed, accepted) outcomes for the adaptive plan.
    /// Steps, neural drafts verified / accepted, copy drafts verified / accepted,
    /// and actual neural-drafter calls for this request.
    counts: [usize; 6],
    constraint: Option<crate::shared::constraints::State<'a>>,
    placement: MimoPlacement,
    /// First position the DFlash drafter's context holds for this sequence
    /// (the prefix-cache restore point; the drafter starts cold there).
    draft_from: usize,
    /// The logit row that produced the last token, once the request finished
    /// normally (EOS or max_tokens with the client still there) and the prefix
    /// cache retains turns: what follows its `Turn` snapshot.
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

impl Active<'_> {
    /// Selects from host logits (a whole-prompt hit's retained row).
    fn select_host(&mut self, logits: &[f32]) -> Result<u32> {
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

    /// Streams `token` (special tokens stay text for the output parser);
    /// returns true when the request is finished.
    fn emit(&mut self, token: u32) -> Result<bool> {
        probe::token(&self.job.probe, token);
        self.history.push(token);
        self.keyed_history.push(token);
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
    type Placement = super::engine::MimoPlacement;
    fn lease(&self) -> &Lease { &self.lease }
    fn committed(&self) -> usize { self.placement.len }
    fn produced(&self) -> usize { self.generated }
    fn placement(&self) -> &super::engine::MimoPlacement { &self.placement }
    fn placement_mut(&mut self) -> &mut super::engine::MimoPlacement { &mut self.placement }
    fn closed(&self) -> bool { self.job.events.is_closed() }
}

/// The prefix cache over `engine` (always present: with zero entries it is the page allocator).
pub(super) fn prefix_cache<'e, 'a>(engine: &'e MimoEngine<'a>, args: &PrefixArgs, concurrency: usize)
    -> Result<(MimoPrefix<'e, 'a>, PrefixCache<HostCopyEngine<'a>>)> {
    let rows = 64;
    let args = args.with_scoring(rows, rows, engine.cfg.vocab_size)?;
    prefix_cache_with(engine, &args, concurrency, None, |layout| args.host_config(layout, engine.max_context, concurrency))
}

fn prefix_cache_with<'e, 'a>(engine: &'e MimoEngine<'a>, args: &PrefixArgs, concurrency: usize,
    host_active: Option<bool>,
    host_config: impl FnOnce(cuteafd_engine::prefix::FamilyLayout)
        -> Result<Option<cuteafd_hostcache::config::Config>>)
    -> Result<(MimoPrefix<'e, 'a>, PrefixCache<HostCopyEngine<'a>>)> {
    let entries = args.prefix_cache_entries;
    let host_total = if host_active.is_none() {
        crate::shared::prefix::budget::host_memory().map_or(u64::MAX, |m| m.total)
    } else { 0 };
    let family = MimoPrefix::new_with_draft(engine, |mark| {
        let active = host_active.unwrap_or_else(|| args.host_tier_active(
            cuteafd_core::prefix::HostCacheGeometry {
                unit_rows: 64,
                page_bytes: 1,
                mark_bytes: mark as u64,
                draft_bytes: 0,
                draft_page_bytes: 0,
            },
            host_total,
        ));
        args.mark_rule_with_host(concurrency, active).slots(mark)
    },
        args.prefix_partial == Toggle::On, args.mimo_prefix_draft)?;
    let layout = family.layout();
    // Serving consumes the quota resolved before loading; diagnostics may
    // resolve it here. Register all pools/mark arenas on their actual GPUs.
    let rows = 64;
    let scoring = args.with_scoring(rows, rows, engine.cfg.vocab_size)?;
    let host = host_config(layout)?.map(|config| {
        // Preflight resolved the quota before loading. Re-admit with all pinned
        // engine and transport owners now resident, without charging them twice.
        crate::shared::prefix::budget::admit(config.bytes, scoring.scoring_host_bytes,
            args.host_cache_headroom_bytes)?;
        HostCopyEngine::registered_owned(engine.library, family.host_owners()).map(|copy| (config, copy))
    }).transpose()?;
    let host_bytes = host.as_ref().map_or(0, |(config, _)| config.bytes);
    let config = PrefixConfig { entries, mark_slots: family.slots(), keep_logits: true,
        min_tokens: args.prefix_cache_min_tokens };
    let cache = PrefixCache::new(layout, config, host)?;
    tracing::info!(entries, mark_slots = family.slots(), mark_bytes = family.mark_bytes(), page_bytes = layout.page_bytes,
        pages = layout.pages, host_bytes, rule = ?layout.rule, points = ?args.points(),
        reach = family.capture_reach(), "MiMo prefix cache");
    cuteafd_bench::context::set_kv((layout.pages * layout.page_rows) as u64, engine.max_pool_tokens_no_onboard, layout.pages as u64,
        &cuteafd_engine::prefix::PrefixFamily::record_format(&family).to_string(), host_bytes);
    Ok((family, cache))
}

/// Gives a finished or failed sequence's pages, ring and drafter slot back.
fn release(family: &MimoPrefix<'_, '_>, cache: &mut PrefixCache<HostCopyEngine<'_>>, rings: &mut Vec<i32>,
    slots: &mut Vec<usize>, placement: &MimoPlacement, slot: Option<usize>) {
    if let Err(error) = cache.release(family, &placement.pages) {
        tracing::error!(%error, "releasing a MiMo sequence's pages");
    }
    rings.push(placement.ring);
    slots.extend(slot);
}

#[allow(clippy::too_many_arguments)]
fn schedule(engine: &MimoEngine<'_>, opened: &Opened, snapshot: &std::path::Path,
    receive: &mut mpsc::Receiver<NativeRequest>, stats: &Mutex<serde_json::Value>, max_sequences: usize,
    policy: Policy, prefix: &PrefixArgs,
    loop_abort: crate::shared::loop_abort::LoopAbortConfig, select: SelectPlacement,
    host_config: Option<cuteafd_hostcache::config::Config>,
    media: &mut MediaAdmission<super::media::Prompt, super::media::Encoder>,
    preparer: Option<&cuteafd_api::openai::media::MediaPreparer>, ready: impl FnOnce()) -> Result<()> {
    let mut owners = super::serving_owners::ServingOwners::new(engine);
    let host_active = Some(host_config.is_some());
    let (family, cache) = prefix_cache_with(engine, prefix, max_sequences, host_active, |_| Ok(host_config))?;
    owners.prefix(family, cache);
    owners.selector(TokenSelector::new(engine.library, select, engine.cfg.vocab_size, engine.decode_rows())?);
    schedule_inner(engine, opened, snapshot, receive, stats, max_sequences, policy, prefix, loop_abort,
        &mut owners, media, preparer, ready)
}

fn draft_score_source(dflash2: bool) -> cuteafd_core::HeadScore {
    if dflash2 { cuteafd_core::HeadScore::CandidateProbability } else { cuteafd_core::HeadScore::None }
}

#[test]
fn mimo_dflash2_and_mtp_declare_distinct_score_sources() {
    assert_eq!(draft_score_source(true), cuteafd_core::HeadScore::CandidateProbability);
    assert_eq!(draft_score_source(false), cuteafd_core::HeadScore::None);
}

#[allow(clippy::too_many_arguments)]
fn schedule_inner(engine: &MimoEngine<'_>, opened: &Opened, snapshot: &std::path::Path,
    receive: &mut mpsc::Receiver<NativeRequest>, stats: &Mutex<serde_json::Value>, max_sequences: usize,
    policy: Policy, prefix: &PrefixArgs, loop_abort: crate::shared::loop_abort::LoopAbortConfig,
    owners: &mut super::serving_owners::ServingOwners<'_, '_>,
    media: &mut MediaAdmission<super::media::Prompt, super::media::Encoder>,
    preparer: Option<&cuteafd_api::openai::media::MediaPreparer>, ready: impl FnOnce()) -> Result<()> {
    let drafter = engine.drafter.as_ref();
    if let Some(drafter) = drafter { drafter.prepare_workspace()?; }
    let mut free_slots: Vec<usize> = drafter.map_or(Vec::new(), |d| (0..d.slots).rev().collect());
    let width = drafter.map_or_else(|| engine.mtp.as_ref().map_or(0, |m| m.stages.len()), |d| d.cfg.drafts());
    let mut shared = if width > 0 {
        Some(DraftPolicy::new(policy.length, width, draft_score_source(drafter.is_some())))
    } else { None };

    let mut trace = crate::shared::speculation_trace::Trace::open()?;
    if let Some(drafter) = drafter {
        { let (traced, scored) = crate::shared::draft::history::score_readback(policy.length.control());
            drafter.set_selector_readback(traced && trace.is_some(), scored); }
    }
    let (family, cache, selector) = owners.parts();
    let starts = crate::shared::prefix::MessageStarts::load(snapshot, &crate::shared::qwen::scheduler::MESSAGE_STARTS,
        Some(crate::shared::prefix::CHATML_USER), true)?;
    let mut free_rings: Vec<i32> = (0..engine.rings as i32).rev().collect();
    let mut grammars = crate::shared::constraints::Compiler::with_vocab(
        &opened.library, snapshot.join("tokenizer.json"), engine.cfg.vocab_size, QwenEncoding::from_snapshot(snapshot)?.tokens().eos.clone());
    let tokenizer = cuteafd_loader_io::LoadedTokenizer::from_snapshot(snapshot)?;
    let mut active: Vec<Active<'_>> = Vec::new();
    // Decoding requests waiting for KV pages: they keep their ring, slot and pages, skip rounds.
    let mut stalled: Vec<Active<'_>> = Vec::new();
    let mut reserve = Reserve::new(prefix.reserve.config(engine.max_context)?, cache.pool().page_rows());
    let (mut requests, mut generated_total) = (0u64, 0u64);
    let mut lane = DecodeLane::default();
    // MiMo's only decode lane (`LaneSupport::One`), polled on this thread.
    let lanes = LaneSet::default();
    let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
    let mut seconds_per_row = 0.01f64;
    let mut prefills = policy.decode_share.queue::<Prefill<'_>>()?;
    let mut snapshot_waiter: Option<MediaReady<super::media::Prompt>> = None;
    let mut kv_waiter = cuteafd_engine::prefix::DeferredAdmission::<MediaReady<super::media::Prompt>>::default();
    let config = &opened.checkpoint.config;
    let mut failures = FailureRecipients::default();
    publish(stats, requests, generated_total, 0, 0, cache, media, preparer, &reserve, 0);
    // The API may advertise capacity only after every fallible startup owner exists.
    let gpu_turn = resolve_scheduler_gpu_turn(media.encoder().gpu_turn());
    let turn = crate::shared::gpu_turn::SchedulerMedia::new(gpu_turn.as_deref())?;
    let offer = || turn.offer(|| engine.require_live());
    ready();
    // Keep admitted request owners alive until a fatal cause has reached every
    // affected client, including requests waiting for prefill or KV admission.
    let result = crate::shared::api::run_scheduler(|| { loop {
        if active.is_empty() && prefills.is_empty() {
            offer()?;
        }
        if let Some(reason) = cuteafd_transport::health::failure_reason() {
            anyhow::bail!("expert wire unavailable until restart: {reason}");
        }
        while active.len() + stalled.len() + prefills.len() < max_sequences {
            let busy = !active.is_empty() || !stalled.is_empty() || !prefills.is_empty();
            if snapshot_waiter.as_ref().is_some_and(|ready| ready.job().job.events.is_closed()) {
                snapshot_waiter = None;
            }
            if snapshot_waiter.as_ref().is_some_and(|ready| prefills.iter().any(|p|
                !p.job.events.is_closed() && !probe::cold(&p.job.probe)
                && snapshot_extension(&p.keys, &ready.job().keys, prefix.prefix_cache_min_tokens))) { break; }
            let ready = if let Some(ready) = snapshot_waiter.take() { ready } else { match kv_waiter.poll(cache.pool().admission_free(), cache.pool().release_epoch(), busy,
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
                        publish(stats, requests, generated_total, active.len(), prefills.len(), cache, media, preparer,
                            &reserve, stalled.len());
                        let job = if !busy && media.is_empty() {
                            match crate::shared::phase_stats::GLOBAL.time_idle_wait(|| turn.receive(&runtime, receive))? {
                                Some(job) => job,
                                None => return Ok(()),
                            }
                        } else {
                            match receive.try_recv() {
                                Ok(job) => job,
                                Err(_) => break,
                            }
                        };
                        failures.watch(&job.events);
                        if let Err(error) = probe::validate_scoring(&job.probe, true) {
                            let _ = job.events.send(Err(NativeFailure::BadRequest(format!("scoring: {error:#}"))));
                            continue;
                        }
                        if (!job.media.is_empty() && !media.encoder().available_for(false))
                            || (!job.audio.is_empty() && !media.encoder().available_for(true)) {
                            let _ = job.events.send(Err(NativeFailure::Unavailable("vision encoder unavailable".into())));
                            continue;
                        }
                        let Some(tokens) = crate::shared::api::admission_result(&job.events,
                            probe::prompt_ids(&job.probe, || Ok(job.encode_prompt(&tokenizer)?))) else { continue; };
                        let events = job.events.clone();
                        let (prompt, mut request_media, jobs) = match super::media::prepare(job, tokens, config,
                            engine.cfg.vocab_size, engine.cfg.hidden, engine.max_context) {
                            Ok(prepared) => prepared,
                            Err(error) => { let _ = events.send(Err(NativeFailure::bad_request(error).within(Reserve::limit(cache, family, engine.max_context)))); continue; }
                        };
                        if prompt.tokens.is_empty() || prompt.tokens.len() >= engine.max_context {
                            let _ = events.send(Err(NativeFailure::prompt_outside(prompt.tokens.len(), engine.max_context)
                                .within(Reserve::limit(cache, family, engine.max_context))));
                            continue;
                        }
                        if let Err(error) = super::media::probe_features(&prompt, &mut request_media, &mut media.cache, snapshot) {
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
            } };
            if (!ready.job().job.media.is_empty() && !media.encoder().available_for(false))
                || (!ready.job().job.audio.is_empty() && !media.encoder().available_for(true)) {
                let _ = ready.job().job.events.send(Err(NativeFailure::Unavailable("vision encoder unavailable".into())));
                continue;
            }
            let reject = |ready: &MediaReady<super::media::Prompt>, message: String| {
                let _ = ready.job().job.events.send(Err(NativeFailure::BadRequest(message)));
            };
            let Some(constraint) = crate::shared::api::admission_result(&ready.job().job.events,
                ready.job().job.constraint.as_ref().map(|spec| grammars.matcher(spec)).transpose()) else { continue; };
            if let Some(probe) = &ready.job().job.probe {
                if let Err(error) = probe.spec.validate_cold_steps(ready.job().tokens.len(), engine.prefill_capacity(), engine.decode_budget()) {
                    probe.fail(format!("cold replay: {error:#}"));
                    reject(&ready, format!("cold replay: {error:#}"));
                    continue;
                }
            }
            if policy.snapshot_wait && cache.enabled() && !ready.cold() && !probe::cold(&ready.job().job.probe)
                && prefills.iter().any(|p| !p.job.events.is_closed() && !probe::cold(&p.job.probe)
                    && snapshot_extension(&p.keys, &ready.job().keys, prefix.prefix_cache_min_tokens)) {
                snapshot_waiter = Some(ready);
                break;
            }
            let cold = ready.cold() || probe::cold(&ready.job().job.probe);
            let lease = match reserve.lease(ready.job().tokens.len(), ready.job().job.max_tokens, engine.decode_budget(),
                Reserve::limit(cache, family, engine.max_context)) {
                Ok(lease) => lease,
                Err(error) => {
                    let _ = ready.job().job.events.send(Err(NativeFailure::prompt_too_long(error.prompt, error.limit.saturating_sub(1), error.to_string())));
                    continue;
                }
            };
            let capacity = lease.end();
            cache.tick();
            let holding: Vec<Holding<'_>> = prefills.iter().map(|p| Holding { lease: p.lease, pages: &p.placement.pages, draft: family.draft_demand(&p.placement) }).collect();
            let Some(initial_capacity) = reserve.admit(cache, family, &active, &stalled, &holding, &lease) else {
                drop(holding);
                // Waits for the drain rule: a retirement or a release retries it.
                match kv_waiter.defer_until_release(ready, busy, cache.pool().release_epoch()) {
                    Ok(()) => break,
                    Err(ready) => {
                        let maximum = reserve.largest_prompt(cache, family, &lease, ready.job().job.max_tokens,
                            Reserve::limit(cache, family, engine.max_context));
                        let _ = ready.job().job.events.send(Err(NativeFailure::prompt_too_long(lease.prompt(), maximum,
                            "prompt leaves no room for output in the GPU KV pool")));
                        continue;
                    }
                }
            };
            drop(holding);
            let Some(ring) = free_rings.pop() else {
                reject(&ready, "SWA rings exhausted".into());
                continue;
            };
            // Disabled neural drafts need neither a ring slot nor context updates.
            let slot = if probe::no_speculation(&ready.job().job.probe) {
                None
            } else { free_slots.pop() };
            if prefix.mimo_prefix_draft && engine.drafter.is_some() { family.bind_drafter(ring, slot); }
            cache.tick();
            let admit_started = Instant::now();
            // Lookup, fork of the retained pages and restore of the mark (byte-exact).
            let build = |pages| MimoPlacement { pages, ring, len: 0 };
            let admission = if cold { cache.admit_cold(family, ready.job().tokens.len(), initial_capacity, build) }
                else { cache.admit_media(family, ready.job().keys.tokens(), ready.job().keys.spans(), initial_capacity, true, build) };
            let admitted = match admission {
                Ok(admitted) => admitted,
                Err(error) => {
                    free_rings.push(ring);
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
                    release(family, cache, &mut free_rings, &mut free_slots, &admitted.placement, slot);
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
            job.prefix_cache_source.set(resume, admitted.source.as_ref().is_some_and(|source| source.host));
            probe::admitted(&job.probe, "mimo_v2", &tokens, resume);
            let _ = job.events.send(Ok(InferenceChunk::Ready {
                system_fingerprint: None,
                prompt_usage: PromptUsage { prompt_tokens: tokens.len(), prompt_cache_hit_tokens: resume },
            }));
            if let Some(from) = probe::scoring(&job.probe) {
                // Teacher-forced scoring: every row's logits, no generation, nothing retained.
                let mut placement = admitted.placement;
                let scored = probe::score(engine.library, &job.probe, &tokens, from,
                    engine.prefill_capacity(),
                    engine.decode_budget(), probe::verify_rows(&job.probe), true, engine.bms_pages(), &mut placement,
                    |placement, chunk, rows, position| {
                        offer()?;
                        if rows > 1 {
                            engine.prefill_streamed_scoring(placement, chunk, &request_media,
                                probe::ScoringRows { consumer: &job.probe, position })
                        } else {
                            Ok(engine.prefill_media_device(placement, chunk, rows > 1, None, None, Some(&request_media))?
                                .map(probe::ScoreLogits::Device))
                        }
                    },
                    |placement, chunk| {
                        offer()?;
                        let before = placement.len;
                        let logits = engine.verify_media_device(&mut [(&mut *placement, chunk.len())], chunk, None,
                            Some(&request_media))?.context("scoring needs every layer")?;
                        // Teacher-forced rows are committed: seal the BMS pages they completed.
                        engine.seal_committed(&[(&*placement, before)])?;
                        Ok(logits)
                    });
                turn.check()?;
                match scored {
                    Ok(_) => { let _ = job.events.send(Ok(InferenceChunk::Finish { finish_reason: InferenceFinishReason::Length })); }
                    Err(error) => {
                        if let Some(probe) = &job.probe { probe.fail(format!("scoring: {error:#}")); }
                        let _ = job.events.send(Err(NativeFailure::Worker(format!("scoring: {error:#}"))));
                        if engine.is_terminal() { return Err(error); }
                    }
                }
                release(family, cache, &mut free_rings, &mut free_slots, &placement, slot);
                continue;
            }
            let ticket = console::admit(tokens.len(), resume, job.max_tokens, constraint.is_some(), job.media.len(),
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
            let plan = if let Some(probe) = job.probe.as_ref().filter(|p| !p.spec.cold_steps.is_empty()) {
                // Rebuild from zero with the source's exact prefill/decode boundaries.
                cuteafd_engine::prefix::PointPlan {
                    chunks: probe.spec.cold_steps.iter().map(|step| step.end).collect(), points: Vec::new(),
                }
            } else if logits.is_some() { cuteafd_engine::prefix::PointPlan::default() } else { plan };
            prefills.push(Prefill { job, constraint, tokens, keys, media: request_media, done: resume, resume, plan, chunks: 0, cancelled: false,
                placement: admitted.placement, capacity, lease, slot, logits, first: None, started: Instant::now(), busy: 0.0,
                phases: [0.0; 2], ticket });
        }
        if prefills.due(!active.is_empty()) {
            if !active.is_empty() {
                if let Some(target) = policy.chunk_s {
                    for p in prefills.iter_mut() {
                        if p.job.probe.is_none() {
                            split_timed_chunk(&mut p.plan, p.chunks, p.done,
                                timed_chunk_rows(target, seconds_per_row, p.done, engine.prefill_capacity()));
                        }
                    }
                }
            }
            // One chunk of each waiting prompt (whole prompts with --decode-share 0).
            let limits = engine.packed_limits();
            let finished = prefills.round_steps(limits.rows, engine.decode_budget(), turn.prefill_excluded(),
                |group, next| {
                    let chunks = group.iter().chain([next]).filter_map(packed_chunk).collect::<Vec<_>>();
                    // Over BMS pages each member must also be one legal launch unit.
                    crate::shared::prefill_packing::plan(&chunks, &limits).is_ok()
                        && (!engine.bms_pages() || crate::shared::bms_seal::packable(&chunks))
                },
                |group| {
                    if group.len() > 1 {
                        if let Err(error) = offer() {
                            let reason = error.to_string();
                            return group.iter().map(|_| Err(anyhow::anyhow!(reason.clone()))).collect();
                        }
                        let rows: usize = group.iter().filter_map(packed_chunk).map(|(_, rows)| rows).sum();
                        let clock = Instant::now();
                        let outcomes = prefill_group(engine, family, cache, selector, group);
                        if policy.chunk_s.is_some() && rows > 0 {
                            seconds_per_row = (clock.elapsed().as_secs_f64() / rows as f64).max(seconds_per_row * 0.9);
                        }
                        return outcomes;
                    }
                    group.iter_mut().map(|prompt| {
                        if prompt.done < prompt.tokens.len() && !prompt.job.events.is_closed() {
                            offer()?;
                        }
                        if policy.chunk_s.is_none() { return prefill_one(engine, family, cache, selector, prompt); }
                        let rows = prompt.plan.chunks.get(prompt.chunks).copied().unwrap_or(prompt.tokens.len()) - prompt.done;
                        let clock = Instant::now();
                        let outcome = prefill_one(engine, family, cache, selector, prompt);
                        if rows > 0 { seconds_per_row = (clock.elapsed().as_secs_f64() / rows as f64).max(seconds_per_row * 0.9); }
                        outcome
                    }).collect()
                });
            if engine.is_terminal() {
                let mut primary = None;
                let mut affected = Vec::new();
                for (p, prefilled) in finished {
                    affected.push(p);
                    if let Err(error) = prefilled {
                        if primary.is_none() { primary = Some(error); }
                    }
                }
                let error = primary.unwrap_or_else(|| engine.terminal_error());
                for p in affected {
                    let _ = p.job.events.send(Err(NativeFailure::Worker(format!("{error:#}"))));
                }
                return Err(error);
            }
            turn.check()?;
            for (mut p, prefilled) in finished {
                let (slot, placement, resume) = (p.slot, p.placement.clone(), p.resume);
                if let Err(error) = &prefilled {
                    if p.cancelled {
                        p.ticket.cancel();
                        // The client left during the prefill: keep what it computed for a retry.
                        if placement.len > resume && !probe::cold(&p.job.probe) {
                            cache.capture_session(p.ticket.session());
                            if let Err(error) = cache.park_media(family, &p.keys.tokens()[..placement.len], p.keys.spans(), &placement) {
                                tracing::warn!("parking a cancelled prefill: {error:#}");
                            }
                        }
                    } else {
                        tracing::warn!("prefill failed: {error:#}");
                        let _ = p.job.events.send(Err(NativeFailure::Worker(format!("{error:#}"))));
                    }
                    release(family, cache, &mut free_rings, &mut free_slots, &placement, slot);
                    continue;
                }
                if p.first.is_none() && p.logits.is_none() {
                    let error = anyhow::anyhow!("prefill produced no logits");
                    tracing::warn!("{error}");
                    failures.setup_failed(&p.job.events, error, engine.is_terminal(), || {
                        release(family, cache, &mut free_rings, &mut free_slots, &placement, slot);
                    })?;
                    continue;
                }
                let logits = p.logits.clone();
                if resume < p.tokens.len() {
                    tracing::info!(tokens = p.tokens.len(), cached = resume,
                        elapsed_ms = p.started.elapsed().as_millis() as u64, busy_ms = (1e3 * p.busy) as u64,
                        tok_s = (p.tokens.len() - resume) as f64 / p.busy, gpu_wait_ms = (1e3 * p.phases[0]) as u64,
                        experts_ms = (1e3 * p.phases[1]) as u64, "prefill");
                }
                // The prompt snapshot, taken once the first token is out (it only enqueues copies).
                let prompt = (resume < p.tokens.len() && !probe::cold(&p.job.probe)).then(|| p.keys.tokens().to_vec());
                let spans = p.keys.spans().to_vec();
                let session = p.ticket.session();
                let retain_prompt = |cache: &mut PrefixCache<HostCopyEngine<'_>>, placement: &MimoPlacement| {
                    if let Some(prompt) = &prompt {
                        let after = logits.as_deref().map_or_else(After::default, |l| After::from_logits(l, true));
                        cache.capture_session(session.clone());
                        if let Err(error) = cache.capture_media(family, SnapshotKind::Prompt, prompt, &spans, placement, after) {
                            tracing::warn!("prompt snapshot not retained: {error:#}");
                        }
                    }
                };
                engine.mtp_reset(p.placement.ring as usize, p.placement.len);
                // Construction can fail after moving the request into its active
                // state. Keep its event sender until that error is reported.
                let admission_events = p.job.events.clone();
                let draft_from = if prefix.mimo_prefix_draft && engine.drafter.is_some() { family.draft_from(p.placement.ring) } else { resume };
                let admitted = (|| -> Result<Active<'_>> {
                    let loop_abort = loop_abort.guard(p.job.finish_detail.clone(), p.ticket.id());
                    let mut request = Active {
                        slot,
                        counts: [0; 6],
                        history: p.tokens,
                        keyed_history: p.keys.tokens().to_vec(),
                        media: p.media,
                        decoder: cuteafd_loader_io::streaming_token_decoder(snapshot, false)?,
                        job: p.job, constraint: p.constraint, placement: p.placement, draft_from, turn: None,
                        capacity: p.capacity, lease: p.lease, next: 0, generated: 0, buffered: 0, started: Instant::now(),
                        ticket: p.ticket,
                        loop_abort,
                        looped: false,
                    };
                    request.next = match p.first {
                        Some(token) => token,
                        None => {
                            let logits = logits.as_deref().context("no first-token logits")?;
                            if probe::wants_first(&request.job.probe) {
                                probe::host_row(&request.job.probe, request.history.len(), logits);
                            }
                            request.select_host(logits)?
                        }
                    };
                    Ok(request)
                })();
                match admitted {
                    Ok(mut request) => {
                        let token = request.next;
                        let emitted = request.emit(token);
                        request.ticket.first(token);
                        retain_prompt(cache, &request.placement);
                        if crate::shared::serve::retire_first(emitted, &request.job.events, &mut request.ticket,
                            request.generated, &mut requests, &mut generated_total) {
                            failures.finished(&request.job.events);
                            release(family, cache, &mut free_rings, &mut free_slots, &request.placement,
                                request.slot);
                        } else {
                            active.push(request);
                        }
                    }
                    Err(error) => {
                        tracing::warn!("admission failed: {error:#}");
                        failures.setup_failed(&admission_events, error, engine.is_terminal(), || {
                            retain_prompt(cache, &placement);
                            release(family, cache, &mut free_rings, &mut free_slots, &placement, slot);
                        })?;
                    }
                }
            }
            prefills.settle(!active.is_empty());
        }
        // Reservation top-ups only between rounds; a refused one stalls the request.
        let holding: Vec<Holding<'_>> = prefills.iter().map(|p| Holding { lease: p.lease, pages: &p.placement.pages, draft: family.draft_demand(&p.placement) }).collect();
        // Ended requests (early termination, the deadlock break, closed stalls) release their
        // pages inside the round, before anything is granted.
        reserve.round(cache, family, &mut active, &mut stalled, &holding, |cache, mut request| {
            if let Some(shared) = shared.as_mut() { shared.release(request.ticket.id()); }
            if !request.job.events.is_closed() { let _ = request.finish(InferenceFinishReason::Length); }
            failures.finished(&request.job.events);
            crate::shared::serve::retire(&mut request.ticket, request.generated, &mut requests, &mut generated_total);
            release(family, cache, &mut free_rings, &mut free_slots, &request.placement, request.slot);
        })?;
        drop(holding);
        if active.is_empty() {
            if !media.is_empty() || !stalled.is_empty() { std::thread::park_timeout(Duration::from_millis(1)); }
            continue;
        }
        offer()?;
        let members = active.len() as u64;
        let prefill_waiting = !prefills.is_empty();
        let cycle = Instant::now();
        let Some(finished) = runtime.block_on(lanes.run_one(|lease| decode_round(lease, engine,
            prefix.mimo_prefix_draft, &mut lane, &mut active, &mut shared, selector, family, cache,
            &mut free_rings, &mut free_slots, &mut failures, &mut trace, cycle)))? else {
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
            let [cycles, dflash, dflash_ok, copy, copy_ok, draft_calls] = request.counts;
            tracing::info!(tokens = request.generated, seconds, tok_s = request.generated as f64 / seconds,
                active = active.len(), steps = lane.steps, verify_s = lane.verify_s, draft_s = lane.draft_s,
                emit_s = lane.emit_s, gpu_wait_s = phases[0],
                experts_s = phases[1], cycles, dflash, dflash_ok, copy, copy_ok, draft_calls,
                "request complete");
            (lane.steps, lane.verify_s, lane.draft_s, lane.emit_s) = (0, 0.0, 0.0, 0.0);
            if let Some(row) = request.turn.as_ref().filter(|_| !request.looped && !probe::cold(&request.job.probe)) {
                // The conversation so far: every committed row (the last token is not in it).
                let rows = &request.keyed_history[..request.placement.len];
                cache.capture_session(request.ticket.session());
                if let Err(error) = cache.capture_media(family, SnapshotKind::Turn, rows, request.media.spans(), &request.placement,
                    After::from_logits(row, true)) {
                    tracing::warn!("turn snapshot not retained: {error:#}");
                }
            }
            release(family, cache, &mut free_rings, &mut free_slots, &request.placement, request.slot);
        }
        cache.tick();
        publish(stats, requests, generated_total, active.len(), prefills.len(), cache, media, preparer,
            &reserve, stalled.len());
        console::gauges(|| console::Gauges::prefix_cache(cache, active.len() + stalled.len(), prefills.len(),
            receive.len() + kv_waiter.len() + usize::from(snapshot_waiter.is_some())));
        let elapsed = cycle.elapsed();
        crate::shared::phase_stats::GLOBAL.record_decode_call(elapsed.as_nanos() as u64, prefill_waiting, members);
        prefills.stepped(elapsed.as_secs_f64());
    } });
    if let Err(error) = &result {
        failures.fail_and_close(error, receive);
    }
    result
}

/// Lane-owned decode state: MiMo's only lane (`LaneSupport::One`). Verify
/// steps since the last completed request, host seconds in them (engine), in
/// drafting and in token selection + streaming.
#[derive(Default)]
struct DecodeLane {
    steps: u64,
    verify_s: f64,
    draft_s: f64,
    emit_s: f64,
}

/// The lane's commit. MiMo keeps no recurrent target state (a verify's
/// rejected rows just set the sequence length back during emission), so the
/// commit is the DFlash drafter's context update for the committed rows. A
/// failed submission has already drained the engine (`MimoEngine::submit`
/// tears it down terminally), so there is nothing left to drain here.
struct DraftContext<'e, 'a> {
    engine: &'e MimoEngine<'a>,
    drafter: Option<&'e super::dflash::MimoDrafter<'a>>,
    context: Vec<ContextRow>,
}

impl LaneCommit for DraftContext<'_, '_> {
    fn begin(&mut self) -> Result<()> {
        match self.drafter.filter(|_| !self.context.is_empty()) {
            Some(drafter) => self.engine.submit(|| drafter.update(&self.context)),
            None => Ok(()),
        }
    }
    fn ready(&mut self) -> Result<bool> { Ok(true) }
    fn publish(&mut self) -> Result<()> { Ok(()) }
    fn abort_and_drain(&mut self) -> Result<()> { Ok(()) }
}

/// One round of lane 0: draft, plan, verify, select, emit and commit. `None`
/// when a non-terminal step failure released every active request.
#[allow(clippy::too_many_arguments)]
async fn decode_round(lease: LaneLease<'_>, engine: &MimoEngine<'_>, prefix_draft: bool,
    lane: &mut DecodeLane, active: &mut Vec<Active<'_>>,
    shared: &mut Option<DraftPolicy>, selector: &mut TokenSelector<'_>,
    family: &MimoPrefix<'_, '_>, cache: &mut PrefixCache<HostCopyEngine<'_>>, free_rings: &mut Vec<i32>,
    free_slots: &mut Vec<usize>, failures: &mut FailureRecipients,
    trace: &mut Option<crate::shared::speculation_trace::Trace>, cycle: Instant) -> Result<Option<Vec<bool>>> {
    let drafter = engine.drafter.as_ref();
    let mut tally = console::Step::begin(lease.index());
    let (draft0, emit0) = (lane.draft_s, lane.emit_s);
    let engine_before = tally.live().then(|| *engine.profile.borrow());
    // Rows each sequence may add after its next token.
    let room = engine.decode_budget().saturating_sub(active.len());
    let limits: Vec<usize> = active.iter().map(|a| if probe::no_speculation(&a.job.probe) { 0 } else { room.min(a.job.max_tokens - a.generated - 1)
        .min(a.capacity - a.placement.len - 1).min(reserved_drafts(a.placement.len, a.placement.pages.len(), PAGE_ROWS))
        .min(DraftLength::page_clamp(engine.bms_pages(), a.placement.len)) }).collect();
    let ready: Vec<_> = active.iter().map(|a| match drafter {
        Some(_) => a.slot.is_some(),
        None => engine.mtp.as_ref().is_some_and(|mtp| {
            let start = a.placement.len.saturating_sub(engine.cfg.window + mtp.stages.len());
            if a.media.ready(start, a.history.len()) { true } else {
                // Restored media is in target state, not host embeddings.
                engine.mtp_reset(a.placement.ring as usize, a.placement.len);
                false
            }
        }),
    }).collect();
    let requests: Vec<_> = active.iter().zip(&limits).zip(&ready)
        .map(|((a, &limit), &ready)| (a.ticket.id(), if ready { limit } else { 0 })).collect();
    let draft_rooms = shared.as_mut().map_or_else(|| vec![0; active.len()], |policy| policy.plan(&requests, engine.decode_budget()));
    let run_draft = draft_rooms.iter().any(|&room| room > 0);
    // DFlash drafts after every next token (sequences with a ring slot),
    // then the adaptive plan's counts.
    let drafted: Vec<Option<super::dflash::Draft>> = match drafter {
        Some(drafter) if run_draft => {
            let seqs: Vec<(usize, DraftSeq)> = active.iter().enumerate()
                .filter_map(|(i, a)| a.slot.filter(|_| draft_rooms[i] > 0).map(|slot| (i, DraftSeq { slot, anchor: a.next, position: a.placement.len,
                    valid_from: a.draft_from })))
                .collect();
            for &(i, _) in &seqs {
                active[i].counts[5] += 1;
            }
            let timer = Instant::now();
            let drafts = engine.submit(|| drafter.draft(&seqs.iter().map(|(_, s)| *s).collect::<Vec<_>>(), &engine.embedding,
                engine.head()));
            let ms = timer.elapsed().as_secs_f64() * 1e3;
            lane.draft_s += ms / 1e3;
            let mut out = vec![None; active.len()];
            match drafts {
                Ok(drafts) => {
                    for ((i, _), draft) in seqs.into_iter().zip(drafts) {
                        out[i] = Some(draft);
                    }
                }
                Err(error) => {
                    tracing::warn!("DFlash draft failed: {error:#}");
                    if engine.is_terminal() {
                        return Err(error);
                    }
                }
            }
            out
        }
        // Native MTP drafts (MiMo V2 Flash; V2.6 Pro prefers DFlash).
        None if run_draft && engine.mtp.is_some()
            && limits.iter().any(|&limit| limit > 0) => {
            let indices: Vec<usize> = (0..active.len()).filter(|&i| draft_rooms[i] > 0).collect();
            for &i in &indices {
                active[i].counts[5] += 1;
            }
            let seqs: Vec<MtpSeq<'_>> = indices.iter().map(|&i| {
                let a = &active[i];
                MtpSeq { ring: a.placement.ring as usize, len: a.placement.len, tokens: &a.history, media: Some(&a.media) }
            }).collect();
            let stages = engine.mtp.as_ref().map_or(0, |m| m.stages.len());
            let timer = Instant::now();
            let drafts = engine.mtp_draft(&seqs, stages);
            let ms = timer.elapsed().as_secs_f64() * 1e3;
            lane.draft_s += ms / 1e3;
            match drafts {
                Ok(drafts) => {
                    let mut out = vec![None; active.len()];
                    for (i, tokens) in indices.into_iter().zip(drafts) {
                        out[i] = Some(super::dflash::Draft { tokens, features: Vec::new(), confidence: Vec::new() });
                    }
                    out
                },
                Err(error) => {
                    tracing::warn!("MTP draft failed: {error:#}");
                    if engine.is_terminal() {
                        return Err(error);
                    }
                    vec![None; active.len()]
                }
            }
        }
        _ => vec![None; active.len()],
    };
    let plan_timer = Instant::now();
    let copy_agreement = trace.as_ref().map(|_| active.iter().zip(&drafted).map(|(a, d)|
        d.as_ref().map_or(0, |d| crate::shared::draft::copy::agreement(&a.history, &d.tokens)))
        .collect::<Vec<_>>());
    let copy_windows = trace.as_ref().map(|_| active.iter().zip(&drafted).map(|(a, d)|
        crate::shared::draft::copy::trace_window(&a.history,
            d.as_ref().map_or(0, |d| d.tokens.len() + crate::shared::draft::copy::COPY_EXTENSION)))
        .collect::<Vec<_>>());
    let round_meta: Vec<_> = active.iter().map(|a| {
        let remaining = a.job.max_tokens.saturating_sub(a.generated)
            .min(a.capacity.saturating_sub(a.placement.len));
        crate::shared::constraints::RoundMemberMeta::capture(a.constraint.as_ref(), remaining)
    }).collect();
    // Cut each draft to its plan, extend agreeing ones with a history copy,
    // truncate against request grammars before settlement, then fit the row budget.
    let mut proposals: Vec<Vec<u32>> = drafted.iter().zip(&draft_rooms).map(|(draft, &depth)|
        draft.as_ref().map_or_else(Vec::new, |d| d.tokens[..depth.min(d.tokens.len())].to_vec())).collect();
    let shaped_round = match shared.as_mut() {
        Some(policy) => {
            let mut shaped: Vec<_> = active.iter().zip(proposals.iter_mut()).zip(&drafted).map(|((a, tokens), d)| Proposal {
                id: a.ticket.id(), tokens, head: d.as_ref().map(|d| d.confidence.as_slice()), history: &a.history,
                greedy: a.job.sampling.is_greedy(), constraint: a.constraint.as_ref(),
            }).collect();
            policy.shape(&mut shaped, engine.decode_budget())
        }
        None => crate::shared::draft::history::ShapedRound::truncate_without_policy(
            &mut proposals,
            active.iter().map(|a| a.constraint.as_ref()),
        ),
    };
    // The BMS page clamp, after the policy cut: drafted and copied tokens alike end in the
    // anchor's page (RFC #402 C5), as the shared scheduler clamps.
    let mut neural_lengths = shaped_round.neural;
    clamp_to_page(engine.bms_pages(), active.iter().map(|a| a.placement.len), &mut proposals, &mut neural_lengths);
    let sequences: Vec<Vec<u32>> = active.iter().zip(&proposals)
        .map(|(a, proposal)| std::iter::once(a.next).chain(proposal.iter().copied()).collect())
        .collect();
    let starts: Vec<usize> = active.iter().map(|a| a.placement.len).collect();
    let plan_us = console::us(plan_timer);
    let tokens: Vec<u32> = sequences.iter().flatten().copied().collect();
    lane.steps += 1;
    let timer = Instant::now();
    // A sequence whose grammar fails is failed alone after the step; an
    // error inside `submit` would end the engine.
    let mut poisoned: Vec<Option<String>> = vec![None; active.len()];
    let want_forced_trace = trace.is_some();
    let mut raw_all_masks_none = vec![true; sequences.len()];
    let mut raw_forced: Vec<Vec<Option<u32>>> = Vec::new();
    cuteafd_transport::route_log::step(|| active.iter().zip(&sequences).map(|(a, s)| (a.ticket.id(), s.len() as u32)).collect());
    let step = engine.submit(|| {
        let mut rows: Vec<(&mut MimoPlacement, usize)> = active.iter_mut().zip(&sequences)
            .map(|(a, s)| (&mut a.placement, s.len())).collect();
        let logits = engine.verify_device(&mut rows, &tokens, None)?.context("decode needs every layer")?;
        drop(rows);
        // Each row draws at the position after it, masked along its sequence's drafts.
        let mut batch = crate::shared::token_io::TracedSelectBatch::new(want_forced_trace);
        for (i, ((a, rows), &start)) in active.iter().zip(&sequences).zip(&starts).enumerate() {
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
    let step_s = timer.elapsed().as_secs_f64();
    lane.verify_s += step_s;
    let timer = Instant::now();
    let (selected, logits) = match step {
        Ok(step) => step,
        Err(error) => {
            tracing::warn!("decode step failed: {error:#}");
            if engine.is_terminal() {
                return Err(error);
            }
            for request in active.drain(..) {
                if let Some(shared) = shared.as_mut() { shared.release(request.ticket.id()); }
                let _ = request.job.events.send(Err(NativeFailure::Worker(format!("{error:#}"))));
                release(family, cache, free_rings, free_slots, &request.placement, request.slot);
            }
            return Ok(None);
        }
    };
    let mut offset = 0;
    let mut context = Vec::new();
    let before: Vec<usize> = active.iter().map(|a| a.history.len()).collect();
    let mut verified = vec![(0usize, 1usize, true); active.len()];
    let unsealed: Vec<bool> = poisoned.iter().map(Option::is_some).collect();
    let finished: Vec<bool> = active.iter_mut().zip(&sequences).zip(&starts).enumerate()
        .map(|(i, ((request, rows), &start))| {
        if let Some(error) = poisoned[i].take() {
            let _ = request.job.events.send(Err(NativeFailure::Worker(error)));
            verified[i] = (rows.len(), 1, true);
            offset += rows.len();
            return true;
        }
        let mut finished = false;
        let mut cancelled = false;
        let mut last = None;
        for j in 0..rows.len() {
            // Rows 0..=j are committed; the token row j produces is next.
            request.placement.len = start + j + 1;
            probe::decode_row(&engine.library, &request.job.probe, &logits, offset + j, request.generated,
                request.history.len());
            match take(request.constraint.as_mut(), &selected[offset + j]).and_then(|t| Ok((t, request.emit(t)?))) {
                Ok((token, done)) => {
                    last = Some(token);
                    finished = done;
                    if done && cache.enabled() && !request.looped && !probe::cold(&request.job.probe) {
                        // A normal finish (the client took the last chunk): the row that
                        // produced the last token follows the turn snapshot.
                        request.turn = logits.row_host(engine.library, offset + j).ok();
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
        if let Some(slot) = request.slot.filter(|_| !finished || (prefix_draft && request.turn.is_some())) {
            context.extend((0..committed).map(|r| ContextRow { tap_row: offset + r, slot, position: start + r }));
        }
        offset += rows.len();
        let (proposed, accepted) = (rows.len() - 1, committed - 1);
        if prefix_draft && request.counts[0] == 0 {
            tracing::info!(position = start, valid_from = request.draft_from, drafted = proposed, accepted,
                copy = false, neural_calls = request.counts[5], "first draft verification");
        }
        request.counts[0] += 1;
        // A stop the next draft agreed with, or a cancellation, is not a miss.
        let censored = cancelled || history::finish_censored(finished, committed, rows, last);
        verified[i] = (rows.len(), committed, censored);
        request.counts[1] += proposed;
        request.counts[2] += accepted;
        finished
    }).collect();
    // Seal every BMS page the accepted rows completed, in one launch, before the drafter
    // context, any prefix capture and the next step (RFC #402 C4); poisoned rows keep nothing.
    let commits: Vec<_> = active.iter().zip(&starts).zip(&unsealed).filter(|(_, &poisoned)| !poisoned)
        .map(|((a, &start), _)| (&a.placement, start)).collect();
    // A sealing failure must only reach clients still awaiting a terminal event.
    for (request, &done) in active.iter().zip(&finished) {
        if done { failures.finished(&request.job.events); }
    }
    engine.seal_committed(&commits)?;
    lanes::commit(&mut DraftContext { engine, drafter, context }).await?;
    lane.emit_s += timer.elapsed().as_secs_f64();
    if let Some(policy) = shared.as_mut() {
        let outcomes: Vec<_> = active.iter().zip(&verified).map(|(a, &(rows, accepted, censored))|
            history::outcome(a.ticket.id(), rows, accepted, censored)).collect();
        policy.observe_timed(&outcomes, Some(history::RoundTiming::since(tally.lane(),
            tally.started(), lane.draft_s - draft0, step_s, starts.clone())));
    }
    if let Some(trace) = trace.as_mut() {
        let line = crate::shared::speculation_trace::record! {rows: sequences.iter().map(Vec::len).sum::<usize>(),
            drafted_requests: drafted.iter().flatten().count(),
            lengths: sequences.iter().map(|s| s.len()-1).collect::<Vec<_>>(),
            accepted: verified.iter().map(|v| v.1.saturating_sub(1)).collect::<Vec<_>>(),
            neural_lengths: drafted.iter().map(|d| d.as_ref().map_or(0, |d| d.tokens.len())).collect::<Vec<_>>(),
            request_ids: active.iter().map(|a| a.ticket.id()).collect::<Vec<_>>(),
            neural_tokens: drafted.iter().map(|d| d.as_ref().map(|d| d.tokens.clone())).collect::<Vec<_>>(),
            // DFlash2 [margin, best probability, entropy, rank] per drafted token (pre-#2443 features).
            neural_features: drafted.iter().map(|d| d.as_ref().map(|d| d.features.clone())).collect::<Vec<_>>(),
            copy_windows: copy_windows.as_ref().map(|windows| windows.iter().map(|(start, suffix, tokens)|
                crate::shared::speculation_trace::record! {start: *start, matched_suffix: *suffix, tokens: tokens.clone()}).collect::<Vec<_>>()),
            committed_tokens: active.iter().zip(&before).map(|(a, &n)| a.history[n..].to_vec()).collect::<Vec<_>>(),
            copy_agreement: copy_agreement,
            copy_neural_prefix: neural_lengths.clone(),
            copy_lengths: proposals.iter().zip(&neural_lengths).map(|(p, &n)| p.len() - n.min(p.len())).collect::<Vec<_>>(),
            policy: history::trace_snapshot()};
        if let Err(error) = trace.write(line) {
            tracing::warn!(%error, "MiMo speculation trace write failed");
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
        crate::shared::constraints::emit_round_trace(trace, "mimo_v2", tally.lane(), members);
    }
    tally.end(|| {
        let engine_now = *engine.profile.borrow();
        let gpu = |i: usize| engine_before.map_or(f64::NAN, |before| 1e6 * (engine_now[i] - before[i]));
        vec![("draft", 1e6 * (lane.draft_s - draft0)), ("plan", plan_us), ("verify", 1e6 * step_s),
            ("emit", 1e6 * (lane.emit_s - emit0)), ("gpu", gpu(0)), ("experts", gpu(1))]
    });
    Ok(Some(finished))
}

/// Serving statistics for `/v1/stats`.
#[allow(clippy::too_many_arguments)]
fn publish(stats: &Mutex<serde_json::Value>, requests: u64, generated: u64, active: usize, prefilling: usize,
    cache: &PrefixCache<impl cuteafd_hostcache::copy::CopyEngine>, media: &MediaAdmission<super::media::Prompt, super::media::Encoder>,
    preparer: Option<&cuteafd_api::openai::media::MediaPreparer>, reserve: &Reserve, stalled: usize) {
    if requests > 0 {
        static FIRST: std::sync::Once = std::sync::Once::new();
        crate::shared::probe::first_request(&FIRST, requests, || crate::shared::memory_report::reconcile::capture("first_request"));
    }
    if active == 0 && prefilling == 0 { cache.refresh_serving_stats(); }
    let prefix_stats = cache.serving_stats();
    if let Ok(mut stats) = stats.lock() {
        *stats = serde_json::json!({ "draft_policy": history::snapshot(),"requests": requests, "generated_tokens": generated, "active": active,
            "prefilling": prefilling, "prefix_cache": prefix_stats, "kv_reserve": reserve.snapshot(stalled),
            "media": media.stats(prefix_stats.media_key_collisions, preparer.map_or(0, |p| p.memo_hits()))});
        crate::shared::host_cache_stats::add_host_cache(&mut stats, &prefix_stats, cache.host_config());
    }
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
    fn admission_and_completed_request_publish_reconciliation() {
        let admission = include_str!("admission.rs");
        let registered = admission.split_once("reserve::log_plan(&admitted.solved, \"mimo_v2\")").unwrap().1
            .split_once("MiMo shared admission solve").unwrap().0;
        assert!(registered.contains("memory_ledger::fault::set_inputs"));
        for field in ["memory_reconciliation_provenance", "family", "source_commit", "native_sha256",
            "programs_sha256", "layout", "devices", "spark_world", "onboard_layers", "prefill"] {
            assert!(registered.contains(&format!("\"{field}\"")), "missing provenance {field}");
        }
        let source = include_str!("serve.rs");
        let publish = source.split_once("\nfn publish(").unwrap().1
            .split_once("\npub(super) fn serving_queue_depth").unwrap().0;
        let completed = publish.find("if requests > 0").unwrap();
        let once = publish.find("static FIRST: std::sync::Once").unwrap();
        let capture = publish.find("crate::shared::probe::first_request(&FIRST, requests, || crate::shared::memory_report::reconcile::capture(\"first_request\"))").unwrap();
        let replace = publish.find("*stats = serde_json::json!").unwrap();
        assert!(completed < once && once < capture && capture < replace);
        assert!(!publish.contains("graph_capture_stats"), "diagnostics belong to HTTP stats fetches");
        assert!(publish.contains("cache.serving_stats()"));
        let api = crate::shared::source_paths::read_shared_source("api.rs");
        assert!(api.contains("profile.stats_diagnostics = Some(collect_stats)"));
        let collect = api.split_once("fn collect_stats(").unwrap().1.split_once("\n}").unwrap().0;
        assert!(collect.contains("crate::shared::probe::graph_capture_stats(stats)"));
    }

    #[test]
    fn decode_runs_as_lane_zero_of_a_shared_lane_set() {
        let source = include_str!("serve.rs");
        let schedule = source.split_once("\nfn schedule_inner(").unwrap().1
            .split_once("\n/// Lane-owned decode state").unwrap().0;
        // One lane (`LaneSupport::One`): every decode round, and only it, runs on the set.
        assert_eq!(schedule.matches("lanes.run_one(|lease| decode_round(lease,").count(), 1);
        assert!(!schedule.contains("lanes.run(") && !schedule.contains("lanes.join("));
        assert!(!schedule.contains("engine.verify_device(&mut rows,"), "no private decode round remains");
        let round = source.split_once("\nasync fn decode_round").unwrap().1
            .split_once("\n/// Serving statistics").unwrap().0;
        assert!(round.contains("console::Step::begin(lease.index())"));
        assert!(round.contains("lanes::commit(&mut DraftContext { engine, drafter, context }).await?;"));
        assert!(!round.contains("drafter.update("), "the drafter commit goes through the lane commit");
        // Draft rounds carry the step's measured times and the committed starts, only while tracing.
        assert!(round.contains("policy.observe_timed(&outcomes, Some(history::RoundTiming::since(tally.lane(),\n            tally.started(), lane.draft_s - draft0, step_s, starts.clone())));"));
    }
}

#[cfg(test)]
mod port_tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct Cli {
        #[command(flatten)]
        serve: ServeArgs,
    }

    #[test]
    fn port_knobs_default_off_and_sixteen_slots_are_configurable() {
        let default = Cli::parse_from(["serve", "--snapshot", "/model", "--native-lib", "/lib"]);
        let args = default.serve;
        assert_eq!(args.max_sequences, None);
        assert_eq!(args.http_queue_depth, None);
        assert_eq!(args.http_queue_wait_ms, 25_000);
        assert!(!args.prefix.mimo_prefix_draft && !args.mimo_snapshot_wait);
        assert!(args.prefill_chunk_s.is_none());
        let enabled = Cli::parse_from(["serve", "--snapshot", "/model", "--native-lib", "/lib",
            "--max-sequences", "16", "--http-queue-depth", "32", "--http-queue-wait-ms", "1234",
            "--mimo-prefix-draft", "--mimo-snapshot-wait",
            "--host-cache-bytes", "0", "--prefill-chunk-s", "4"]);
        assert_eq!((enabled.serve.max_sequences, enabled.serve.http_queue_depth), (Some(16), Some(32)));
        assert_eq!(enabled.serve.prefix.host_cache_bytes, crate::shared::prefix::HostBudget::Bytes(0));
        assert_eq!(enabled.serve.prefill_chunk_s, Some(4.0));
    }

    #[test]
    fn flags_off_queue_depth_matches_legacy_for_every_sequence_count() {
        for sequences in [1, 4, 16, 32, 64] {
            let parsed = Cli::parse_from(["serve", "--snapshot", "/model", "--native-lib", "/lib",
                "--max-sequences", &sequences.to_string()]);
            assert_eq!(serving_queue_depth(parsed.serve.http_queue_depth, parsed.serve.max_sequences.unwrap()), parsed.serve.max_sequences.unwrap());
        }
        assert_eq!(serving_queue_depth(Some(32), 4), 32);
        assert_eq!(serving_queue_depth(Some(1), 4), 1);
    }

    #[test]
    fn flags_off_context_slots_match_legacy_explicit_policy() {
        for sequences in [4, 16, 32] {
            for rings in [4, 16, 32] {
                for explicit in [None, Some(1), Some(24), Some(64)] {
                    assert_eq!(serving_context_slots(sequences, rings, explicit, false),
                        explicit.unwrap_or(sequences).max(rings));
                }
            }
        }
        assert_eq!(serving_context_slots(32, 16, Some(1), true), 32);
    }

    #[test]
    fn snapshot_extensions_require_retained_length_and_full_media_identity() {
        use cuteafd_engine::media::{ImageKey, MediaKeys, MediaSpan};
        let a = MediaSpan { start: 1, len: 1, key: ImageKey([0; 32]).into() };
        // These distinct SHA keys fold to the same radix hint.
        let mut collision = [0u8; 32];
        collision[0] = 1;
        collision[8..16].copy_from_slice(&1u64.rotate_right(13).to_le_bytes());
        let b = MediaSpan { key: ImageKey(collision).into(), ..a };
        let saved = MediaKeys::new(&[1, 2, 3], 100, &[a]).unwrap();
        let extension = MediaKeys::new(&[1, 2, 3, 4], 100, &[a]).unwrap();
        assert!(snapshot_extension(&saved, &extension, 3));
        assert!(!snapshot_extension(&saved, &extension, 4));
        let other = MediaKeys::new(&[1, 2, 3, 4], 100, &[b]).unwrap();
        assert_eq!(extension.tokens(), other.tokens());
        assert!(!snapshot_extension(&saved, &other, 3));
        let shorter = MediaKeys::new(&[1, 2], 100, &[a]).unwrap();
        assert!(!snapshot_extension(&saved, &shorter, 1));
    }

    #[test]
    fn timed_chunk_limits_long_positions_and_preserves_snapshot_ends() {
        assert_eq!(timed_chunk_rows(4.0, 0.001, 0, 4096), 1024);
        assert_eq!(timed_chunk_rows(4.0, 0.001, 65_536, 4096), 256);
        assert_eq!(timed_chunk_rows(4.0, 10.0, 65_536, 4096), 1);
        let mut plan = cuteafd_engine::prefix::PointPlan { chunks: vec![4096, 8192], points: vec![(0, 4096), (1, 8192)] };
        split_timed_chunk(&mut plan, 0, 0, 256);
        assert_eq!(plan.chunks, [256, 4096, 8192]);
        assert_eq!(plan.points, [(1, 4096), (2, 8192)]);
        split_timed_chunk(&mut plan, 1, 256, 3840);
        assert_eq!(plan.chunks, [256, 4096, 8192]);
    }

    #[test]
    fn publish_emits_top_level_host_cache_and_config() {
        use cuteafd_core::prefix::{OpenPageRows, ReuseRule};
        use cuteafd_engine::prefix::{FamilyLayout, MarkStore, PageOwners};
        use cuteafd_hostcache::{config::Config as HostConfig, copy::{CopyModel, StubCopyEngine}};

        let layout = FamilyLayout {
            open_page: OpenPageRows::NoBmsPages,
            page_rows: 64,
            pages: 4,
            page_bytes: 256,
            mark_bytes: 64,
            draft_bytes: 0,
            draft_page_bytes: 0,
            rule: ReuseRule::EXACT,
            mark_store: MarkStore::Arena,
            page_owners: PageOwners::Uniform,
        };
        let prefix_cfg = PrefixConfig { entries: 4, mark_slots: 2, keep_logits: true, min_tokens: 64 };
        let reserve = Reserve::new(crate::shared::kv_reserve::ReserveArgs::default().config(4096).unwrap(), 64);
        let media = MediaAdmission::new(EmbeddingCache::new(0), crate::families::mimo_v2::media::Encoder::Off, 16);

        let no_host: PrefixCache<StubCopyEngine> = PrefixCache::new(layout, prefix_cfg, None).unwrap();
        let stats = Mutex::new(serde_json::Value::Null);
        publish(&stats, 0, 0, 0, 0, &no_host, &media, None, &reserve, 0);
        let disabled = stats.lock().unwrap().clone();
        assert!(disabled["prefix_cache"].is_object(), "{disabled}");
        assert!(disabled["host_cache"].is_null() && disabled["host_cache_config"].is_null(), "{disabled}");

        let host_cfg = HostConfig { bytes: 1 << 20, chunk_bytes: 1 << 20, ..HostConfig::default() };
        let expected_host_cfg = HostConfig { min_tokens: 64, ..host_cfg.clone() };
        let stub = StubCopyEngine::new(CopyModel::default(), 4096, host_cfg.bytes as usize);
        let with_host = PrefixCache::new(layout, prefix_cfg, Some((host_cfg, stub))).unwrap();
        publish(&stats, 0, 0, 0, 0, &with_host, &media, None, &reserve, 0);
        let enabled = stats.lock().unwrap().clone();
        assert!(enabled["prefix_cache"].is_object(), "{enabled}");
        assert_eq!(enabled["host_cache"]["quota_bytes"], expected_host_cfg.bytes, "{enabled}");
        for key in ["stores_completed", "store_bytes", "device_evictions", "host_hits", "restores", "restore_bytes"] {
            assert_eq!(enabled["host_cache"][key], 0, "missing/unexpected {key}: {enabled}");
        }
        assert_eq!(enabled["host_cache_config"], serde_json::to_value(&expected_host_cfg).unwrap(), "{enabled}");
    }
}

// Hugh Madden's mimo26f-afd v1.3.0 api.rs/scheduler.rs snapshot coalescing,
// with CuteAFD's full media identity check rather than a hashed-token match alone.
fn snapshot_extension(saved: &cuteafd_engine::media::MediaKeys,
    request: &cuteafd_engine::media::MediaKeys, min_tokens: usize) -> bool {
    saved.tokens().len() >= min_tokens && request.tokens().starts_with(saved.tokens())
        && cuteafd_engine::media::verify_media(saved.tokens().len(), saved.spans(), request.spans())
}

fn timed_chunk_rows(target: f64, seconds_per_row: f64, position: usize, capacity: usize) -> usize {
    // Full-attention cost grows with position; keep a safety margin for the next chunk.
    let rows = (0.75 * target / seconds_per_row.max(1e-6)) as usize;
    rows.max(1).min(capacity).min(if position >= 65_536 { 256 } else { 1024 })
}

fn split_timed_chunk(plan: &mut cuteafd_engine::prefix::PointPlan, chunk: usize, start: usize, rows: usize) {
    if let Some(&end) = plan.chunks.get(chunk) {
        if start + rows < end {
            plan.chunks.insert(chunk, start + rows);
            for (index, _) in &mut plan.points {
                if *index >= chunk { *index += 1; }
            }
        }
    }
}


/// Cut each proposal (and its neural prefix) so the verify window of a request at `positions`
/// ends in its anchor's page over BMS pages; nothing changes otherwise.
fn clamp_to_page(bms: bool, positions: impl Iterator<Item = usize>, proposals: &mut [Vec<u32>], neural: &mut [usize]) {
    for ((position, tokens), neural) in positions.zip(proposals.iter_mut()).zip(neural.iter_mut()) {
        let cap = DraftLength::page_clamp(bms, position);
        tokens.truncate(cap);
        *neural = (*neural).min(cap);
    }
}

fn packed_chunk(p: &Prefill<'_>) -> Option<(usize, usize)> {
    if p.job.events.is_closed() || p.done == p.tokens.len() || p.logits.is_some()
        || !p.media.spans().is_empty() || p.job.probe.as_ref().is_some_and(|probe|
            probe.spec.cold_steps.get(p.chunks).is_some_and(|step| step.decode)) { return None; }
    Some((p.placement.len, p.plan.chunks.get(p.chunks).copied().unwrap_or(p.tokens.len()) - p.done))
}

impl StepPrompt for Prefill<'_> {
    fn probe(&self) -> &probe::ProbeRef { &self.job.probe }
    fn chunk_rows(&self) -> usize { self.plan.chunks.get(self.chunks).copied().unwrap_or(self.tokens.len()) - self.done }
    fn packs(&self) -> bool { packed_chunk(self).is_some() }
}

fn prefill_group(engine: &MimoEngine<'_>, family: &MimoPrefix<'_, '_>,
    cache: &mut PrefixCache<HostCopyEngine<'_>>, selector: &mut TokenSelector<'_>, group: &mut [Prefill<'_>])
    -> Vec<Result<Chunk>> {
    let timer = Instant::now();
    for p in group.iter() {
        crate::shared::phase_stats::GLOBAL.record_first_chunk_wait(p.chunks, p.started, timer);
    }
    let ends = group.iter().map(|p| p.plan.chunks.get(p.chunks).copied().unwrap_or(p.tokens.len())).collect::<Vec<_>>();
    let counts = group.iter().zip(&ends).map(|(p, end)| end - p.done).collect::<Vec<_>>();
    cuteafd_transport::route_log::step(|| group.iter().zip(&counts)
        .map(|(p, &count)| (p.ticket.id(), count as u32)).collect());
    let (result, phases) = isolated_phases(&engine.profile, || {
        let observer = group.iter().zip(&ends).any(|(p, &end)| p.job.probe.is_some() && end == p.tokens.len())
            .then(PrefillUnitObserver::begin);
        let mut sequences = Vec::new();
        let mut outputs = Vec::new();
        for (p, &end) in group.iter_mut().zip(&ends) {
            let Prefill { job, constraint, tokens, done, placement, first, logits, .. } = p;
            sequences.push((placement, &tokens[*done..end]));
            outputs.push((&*job, constraint, first, logits, tokens.len(), end));
        }
        let (segments, outcomes) = engine.prefill_packed(&mut sequences, &mut |i, logits| {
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
                probe::device_rows(engine.library, &job.probe, &logits, 0, 1, *len)?;
            }
            Ok(Ok(()))
        })?;
        drop((sequences, outputs));
        if let Some(units) = observer.and_then(PrefillUnitObserver::finish) {
            for ((p, &end), outcome) in group.iter().zip(&ends).zip(&outcomes) {
                if outcome.is_ok() && end == p.tokens.len() {
                    probe::prefill_units(&p.job.probe, units);
                }
            }
        }
        // prefill_packed guards its own issue and logit callbacks; its CPU
        // preflight can refuse without closing the engine. Guard subsequent
        // device work separately, after the packed prefill has succeeded.
        if let Some(drafter) = &engine.drafter {
            engine.submit(|| {
                // Every placement advanced, including clients that left during execution.
                // Cancellation can park it, so its draft state must advance as well.
                for (p, s) in group.iter().zip(&segments) {
                    if let Some(slot) = p.slot {
                        drafter.update(&(0..s.tap_rows).map(|r| ContextRow { tap_row: s.tap_offset + r, slot,
                            position: s.start + s.rows - s.tap_rows + r }).collect::<Vec<_>>())?;
                    }
                }
                Ok(())
            })?;
        }
        Ok(outcomes)
    });
    let elapsed = timer.elapsed().as_secs_f64();
    for (((p, &end), &count), share) in group.iter_mut().zip(&ends).zip(&counts)
        .zip(crate::shared::prefill_packing::row_shares(&counts)) {
        p.done = end;
        p.cancelled = p.job.events.is_closed();
        add_phases(&mut p.phases, phases.map(|seconds| seconds * share));
        p.busy += elapsed * share;
        p.ticket.prefill(count, p.chunks, p.plan.chunks.len(), timer);
    }
    let outcomes = crate::shared::prefill_packing::member_outcomes(group.len(), result);
    group.iter_mut().zip(outcomes).map(|(p, outcome)| {
        outcome?;
        complete_prefill_chunk(family, cache, p)
    }).collect()
}

fn prefill_one(engine: &MimoEngine<'_>, family: &MimoPrefix<'_, '_>,
    cache: &mut PrefixCache<HostCopyEngine<'_>>, selector: &mut TokenSelector<'_>, p: &mut Prefill<'_>)
    -> Result<Chunk> {
    if p.done == p.tokens.len() {
        return Ok(Chunk::Done);
    }
    if p.job.events.is_closed() {
        p.cancelled = true;
        anyhow::bail!("client went away");
    }
    let timer = Instant::now();
    crate::shared::phase_stats::GLOBAL.record_first_chunk_wait(p.chunks, p.started, timer);
    let end = p.plan.chunks.get(p.chunks).copied().unwrap_or(p.tokens.len());
    let count = end - p.done;
    let retain = cache.enabled() && !probe::cold(&p.job.probe);
    cuteafd_transport::route_log::step(|| vec![(p.ticket.id(), count as u32)]);
    let (result, phases) = isolated_phases(&engine.profile, || -> Result<()> {
        let start = p.placement.len;
        let decode = p.job.probe.as_ref().and_then(|probe| probe.spec.cold_steps.get(p.chunks))
            .is_some_and(|step| step.decode);
        let observer = (p.job.probe.is_some() && end == p.tokens.len() && !decode).then(PrefillUnitObserver::begin);
        let logits = if decode {
            // A decode-shaped cold replay commits every row and seals the BMS pages it completed;
            // over BMS pages one launch per page piece, sealed before the next stages its rows.
            // Cold replay can have already issued earlier pieces: retain
            // its existing outer guard for a partial append failure.
            engine.submit(|| {
                let mut logits = None;
                for piece in crate::shared::bms_seal::append_pieces(start..start + count, engine.bms_pages()) {
                    let tokens = &p.tokens[p.done + piece.start - start..p.done + piece.end - start];
                    logits = engine.verify_media_device(&mut [(&mut p.placement, piece.len())], tokens, None, Some(&p.media))?;
                    engine.seal_committed(&[(&p.placement, piece.start)])?;
                }
                Ok(logits)
            })?
        } else {
            engine.prefill_media_device(&mut p.placement, &p.tokens[p.done..end], false, None, None, Some(&p.media))?
        };
        // The ordinary prefill guards its issue itself; only guard the head
        // consumer after its pure host preflight and device phase succeed.
        engine.submit(|| consume_prefill_chunk(engine, selector, p, start, end, logits, retain))?;
        if let Some(units) = observer.and_then(PrefillUnitObserver::finish) {
            probe::prefill_units(&p.job.probe, units);
        }
        Ok(())
    });
    p.done += count;
    add_phases(&mut p.phases, phases);
    p.busy += timer.elapsed().as_secs_f64();
    p.ticket.prefill(count, p.chunks, p.plan.chunks.len(), timer);
    result?;
    complete_prefill_chunk(family, cache, p)
}

fn complete_prefill_chunk(family: &MimoPrefix<'_, '_>, cache: &mut PrefixCache<HostCopyEngine<'_>>,
    p: &mut Prefill<'_>) -> Result<Chunk> {
    // Intermediate snapshot points this chunk reaches.
    for &(_, point) in p.plan.points.iter().filter(|&&(chunk, _)| chunk == p.chunks && !probe::cold(&p.job.probe)) {
        cache.capture_session(p.ticket.session());
        if let Err(error) = cache.capture_media(family, SnapshotKind::Prompt, &p.keys.tokens()[..point], p.keys.spans(), &p.placement,
            After::default()) {
            tracing::warn!("snapshot point {point} not retained: {error:#}");
        }
    }
    p.chunks += 1;
    Ok(if p.done == p.tokens.len() { Chunk::Done } else { Chunk::More })
}

#[allow(clippy::too_many_arguments)]
fn consume_prefill_chunk(engine: &MimoEngine<'_>, selector: &mut TokenSelector<'_>, p: &mut Prefill<'_>,
    start: usize, end: usize, logits: Option<crate::shared::token_io::DeviceLogits>, retain: bool) -> Result<()> {
    if end == p.tokens.len() {
        let logits = logits.context("prefill produced no logits")?;
        let mut batch = SelectBatch::default();
        batch.push_next_with_stop(
            p.job.sampling, p.constraint.as_mut(), p.placement.len as u64,
            engine.cfg.vocab_size, &p.job.stop_token_ids, p.job.stop_policy(),
        )?;
        let selected = selector.select(&logits, &batch)?;
        p.first = Some(take(p.constraint.as_mut(), &selected[0])?);
        p.logits = if retain { Some(logits.row_host(engine.library, 0)?) } else { None };
        if probe::wants_first(&p.job.probe) {
            probe::device_rows(engine.library, &p.job.probe, &logits, 0, 1, p.tokens.len())?;
        }
    }
    if let (Some(drafter), Some(slot)) = (engine.drafter.as_ref(), p.slot) {
        let count = end - p.done;
        let n = count.min(super::dflash::TAP_ROWS);
        let rows = (0..n).map(|r| ContextRow { tap_row: r, slot, position: start + count - n + r })
            .collect::<Vec<_>>();
        drafter.update(&rows)?;
    }
    Ok(())
}

#[cfg(test)]
mod bms_clamp_tests {
    use super::clamp_to_page;

    #[test]
    fn bms_clamp_cuts_drafted_and_copied_tokens_after_the_policy_shape() {
        // Anchors at 62, 0 and 127: windows end in their pages (1, 63 and 0 drafts).
        let mut proposals = vec![vec![7; 5], vec![8; 70], vec![9; 3]];
        let mut neural = vec![4, 70, 2];
        clamp_to_page(true, [62, 0, 127].into_iter(), &mut proposals, &mut neural);
        assert_eq!(proposals.iter().map(Vec::len).collect::<Vec<_>>(), [1, 63, 0]);
        assert_eq!(neural, [1, 63, 0]);
        // Other records keep every shaped token.
        let mut proposals = vec![vec![7; 5]];
        let mut neural = vec![4];
        clamp_to_page(false, [62].into_iter(), &mut proposals, &mut neural);
        assert_eq!((proposals[0].len(), neural[0]), (5, 4));
        // The decode round applies it after the shape and seals after the accept loop.
        let source = include_str!("serve.rs");
        let round = source.split_once("\nasync fn decode_round").unwrap().1.split_once("\n}\n").unwrap().0;
        let shape = round.find("policy.shape(&mut shaped, engine.decode_budget())").unwrap();
        let clamp = round.find("clamp_to_page(engine.bms_pages()").unwrap();
        let accept = round.find("request.placement.len = start + j + 1;").unwrap();
        let seal = round.find("engine.seal_committed(&commits)?").unwrap();
        let context = round.find("lanes::commit(&mut DraftContext").unwrap();
        assert!(shape < clamp && accept < seal && seal < context);
    }

    /// Decode-shaped appends never cross a page end over BMS pages: a cold replay runs one
    /// launch per page piece and seals each before the next (a prefill ending at 63, then a
    /// 2-row chunk: row 63, seal page 0, row 64), and decode scoring steps end at page ends.
    #[test]
    fn bms_cold_replay_and_scoring_seal_at_each_page_end() {
        assert_eq!(crate::shared::bms_seal::append_pieces(63..65, true).collect::<Vec<_>>(), [63..64, 64..65]);
        let source = include_str!("serve.rs");
        let replay = source.split_once("let logits = if decode {").unwrap().1.split_once("} else {").unwrap().0;
        let pieces = replay.find("append_pieces(start..start + count, engine.bms_pages())").unwrap();
        let body = replay.split_once("engine.bms_pages()) {").unwrap().1;
        let launch = body.find("engine.verify_media_device(&mut [(&mut p.placement, piece.len())]").unwrap();
        let seal = body.find("engine.seal_committed(&[(&p.placement, piece.start)])?").unwrap();
        assert!(pieces < replay.find("engine.verify_media_device(").unwrap() && launch < seal);
        let scoring = source.split_once("let scored = probe::score(").unwrap().1.split_once("match scored").unwrap().0;
        assert!(scoring.contains("true, engine.bms_pages(), &mut placement"), "BMS scoring steps end at page ends");
    }

    #[test]
    fn direct_serve_mimo_refuses_bms_decode_rows_above_64_before_loading() {
        use clap::Parser;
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
}

#[cfg(test)]
mod prefill_step_tests {
    use super::*;

    #[test]
    fn a_probed_prompt_reports_every_prefill_step_that_ran_it() {
        crate::test_support::check_reported_prefill_steps(|job, tokens, resume, plan, lease| {
            let keys = MediaKeys::new(&tokens, 2, &[]).unwrap();
            let media = RequestMedia::new(Vec::new(), 1, tokens.len()).unwrap();
            let placement = MimoPlacement { pages: Vec::new(), ring: 0, len: resume };
            Prefill { job, constraint: None, tokens, keys, media, done: resume, resume, plan, chunks: 0,
                cancelled: false, placement, capacity: 0, lease, slot: None, logits: None, first: None,
                started: Instant::now(), busy: 0.0, phases: [0.0; 2], ticket: console::Ticket::new(0, 0, None) }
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
                history: vec![2; 4],
                keyed_history: vec![2; 4],
                media: RequestMedia::new(Vec::new(), 1, 4).unwrap(),
                slot: Some(id as usize),
                counts: [0; 6],
                constraint,
                placement: MimoPlacement { pages: vec![0], ring: id as i32, len: 4 },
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
    fn mimo_v2_constrained_spec_matches_decode_bitwise_and_reports_pre_truncation_proposals() {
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
                let mut neural_lengths = shaped_round.neural;
                clamp_to_page(true, live.iter().map(|&i| active[i].placement.len), &mut proposals, &mut neural_lengths);
                for (p, &n) in proposals.iter().zip(&neural_lengths) {
                    assert!(n <= p.len(), "mimo_v2 neural_lengths must stay clamped after grammar + BMS page clamp");
                }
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
                    let mut last = None;
                    for j in 0..rows.len() {
                        active[i].placement.len = start + j + 1;
                        let sel_row = &batch.batch.rows[row_idx + j];
                        let logits = row_logits(i, start + j + 1);
                        let selected = sel_row.sampling.select_token(&logits, sel_row.mask.as_deref(), sel_row.position)
                            .map(|t| crate::shared::token_io::Selected { token: t as u32, logprob: None });
                        let tok = take(active[i].constraint.as_mut(), &selected).unwrap();
                        last = Some(tok);
                        done = active[i].emit(tok).unwrap();
                        if done || rows.get(j + 1) != Some(&tok) { break; }
                    }
                    let committed = active[i].placement.len - start;
                    let censored = history::finish_censored(done, committed, rows, last);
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
            assert_eq!(on, off, "mimo_v2 C4 mixed constrained batch {label}: drafts ON != drafts OFF");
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
}
