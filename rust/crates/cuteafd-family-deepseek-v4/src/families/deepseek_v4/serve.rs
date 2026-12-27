//! OpenAI-compatible serving for DeepSeek V4: continuous batching over the
//! prefill/decode engine, with dSpark speculation on the shared history draft policy.
//!
//! Prefix cache (`cuteafd_engine::prefix` over `super::prefix::Dsv4Prefix`):
//! admission restores the deepest retained snapshot whose tokens prefix the
//! prompt (shared units, the copied tail unit, the window/compressor mark with
//! the dSpark stages' rings) and prefills only the rest; a whole-prompt hit
//! takes its first token from the retained logits. The prompt is retained at
//! prompt end (unless it was a whole hit), the conversation at a normal finish
//! (`Turn`), a prefill whose client left is parked at its last chunk; a decode
//! whose client left is not retained. `prompt_cache_hit_tokens` reports the
//! restored rows; `/v1/stats` carries the cache's counters.
use super::pool::Placement;
use super::prefix::Dsv4Prefix;
use super::{with_engine, EngineArgs};
use crate::shared::prefix::HostCopyEngine;
use crate::shared::prefix::{PrefixArgs, Toggle};
use crate::shared::probe;
use crate::shared::console;
use crate::shared::serve::lanes::{self, LaneCommit, LaneLease, LaneSet};
use crate::shared::kv_reserve::{reserved_drafts, Holding, Reserve, Reserving};
use cuteafd_engine::reserve::Lease;
use super::metadata::SOURCE_PAGE_TOKENS;
use crate::shared::draft::history::{self, Policy as DraftPolicy, Proposal};
use crate::shared::token_io::{DeviceLogits, RowResult, SelectBatch, TokenSelector};
use crate::shared::prefill_share::{Chunk, DecodeShareArgs, StepPrompt};
use cuteafd_engine::prefix::{After, MarkArena, PointPlan, PrefixCache, PrefixConfig, PrefixFamily, SnapshotKind};
use anyhow::{ensure, Context, Result};
use cuteafd_api::openai::{
    InferenceChunk, InferenceFinishReason, ModelEncoding, ModelProfile, NativeFailure,
    NativeRequest, PromptUsage,
};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::mpsc;

#[derive(Debug, clap::Args)]
pub struct ServeArgs {
    #[command(flatten)]
    pub draft_length: crate::shared::draft::length::DraftLength,
    #[command(flatten)]
    pub engine: EngineArgs,
    #[arg(long, default_value = "0.0.0.0:8000")]
    pub listen: String,
    /// Packed short-prompt arithmetic: unrestricted by default, exact keeps loaded routes.
    #[arg(long, value_enum)]
    pub prefill_packing: Option<crate::shared::prefill_packing::PackingMode>,
    /// Served context: auto fits the admitted pool; a positive count pins it.
    #[arg(long = "max-context-tokens", default_value = "auto", value_parser = crate::shared::context::parse_tokens::<u32>)]
    pub max_context: u32,
    /// Public model id; defaults to the snapshot's Hugging Face id.
    #[arg(long)]
    pub model_id: Option<String>,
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
}

/// "…/models--deepseek-ai--DeepSeek-V4-Flash-0731/snapshots/<rev>" -> "deepseek-ai/DeepSeek-V4-Flash-0731".
fn model_id(snapshot: &Path) -> Option<String> {
    snapshot.ancestors().find_map(|dir| {
        let name = dir.file_name()?.to_str()?.strip_prefix("models--")?;
        let (org, model) = name.split_once("--")?;
        Some(format!("{org}/{model}"))
    })
}

fn eos_token(snapshot: &Path) -> Result<u32> {
    let config: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(snapshot.join("generation_config.json"))?)?;
    Ok(config["eos_token_id"].as_u64().context("generation_config.json eos_token_id")? as u32)
}

fn prefix_score_path(position: usize, input_rows: usize) -> probe::ScorePath {
    if position > 0 && input_rows == 1 { probe::ScorePath::Decode } else { probe::ScorePath::Prefill }
}

pub(super) fn resolve_decode_rows(
    engine_args: &mut super::EngineArgs,
    draft_length: Option<usize>,
) -> Result<u32> {
    let verify_rows = cuteafd_loader_plan::plan::resolve_decode_rows(
        "deepseek_v4",
        cuteafd_loader_plan::plan::decode_rows::DecodeRowsRequest {
            requested: engine_args.decode_rows.as_option(),
            concurrency: engine_args.max_sequences as u64,
            decode_lanes: 1,
            rtx_gpus: 1 + usize::from(engine_args.split_device.is_some()),
            draft_length: if engine_args.dspark {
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
    {
        cuteafd_bench::context::set_resolved("prefill-scoring", "streamed");
    }
    args.draft_length.report_inactive(args.engine.dspark);
    cuteafd_core::concurrency::validate("deepseek_v4", args.engine.max_sequences as u64)?;
    let _verify_rows = resolve_decode_rows(&mut args.engine, args.draft_length.draft_length)?;
    args.prefix.resolve_entries(args.engine.max_sequences);
    let api = args.api.load()?;
    let mut profile = ModelProfile::new(
        args.model_id.clone().or_else(|| model_id(&args.engine.snapshot)).context("model id")?,
        ModelEncoding::DeepseekV4,
    );
    let (queue, receive) = mpsc::channel::<NativeRequest>(cuteafd_core::concurrency::queue_depth(args.engine.max_sequences as u64) as usize);
    let stats = Arc::new(Mutex::new(serde_json::Value::Null));
    let (ready_tx, ready_rx) = tokio::sync::oneshot::channel();
    let mut engine_args = args.engine.clone();
    engine_args.max_context = args.max_context as usize;
    profile.expert_usage = engine_args.expert_usage_reader.clone();
    let worker_stats = stats.clone();
    let (max_context, decode_share, prefix) =
        (args.max_context as usize, args.decode_share, args.prefix.clone());
    let hub = console::hub(args.console.console_text, || Ok(console_layout(&args, &profile.id)));
    let packing = args.prefill_packing.unwrap_or_default();
    let worker = tokio::task::spawn_blocking(move ||
        serve_loop(engine_args, args.loop_abort.config(), receive, ready_tx, worker_stats, max_context,
            decode_share, prefix, packing, args.draft_length));
    let max_context = ready_rx.await.context("engine failed before it was ready")??;
    let limits = args.prefix.reserve.limits(max_context)?;
    cuteafd_bench::context::phase("engine loaded");
    let router = cuteafd_api::openai::router_for_model(queue, limits, stats, Duration::from_secs(25),
        hub.clone(), api.serve(profile.clone(), &args.engine.snapshot)?);
    let listener = loading.ready().await;
    cuteafd_bench::ready(&listener);
    // The ready ledger (placement gate): one report at readiness, before any request captures
    // lazy graphs or loads more code.
    crate::shared::memory_report::log("ready");
    tracing::info!(listen = %args.listen, model = %profile.id, "DeepSeek V4 API is ready");
    let mut worker = Some(worker);
    tokio::select! {
        served = crate::shared::api::serve_http(listener, api.app(router, hub), "deepseek_v4") => served?,
        _ = crate::shared::api::watch_scheduler(&mut worker) => unreachable!(),
    }
    crate::shared::api::finish_scheduler(&mut worker, "deepseek_v4").await?;
    Ok(())
}

/// What the live console shows for DeepSeek V4 Flash / Pro.
fn console_layout(args: &ServeArgs, model: &str) -> console::Layout {
    use console::{Color::*, StepGroup};
    let mut layout = console::Layout::new("deepseek_v4", model.into(), args.engine.snapshot.clone());
    let sparks = args.engine.peers.split(',').filter(|peer| !peer.is_empty()).count();
    layout.hardware = console::hardware(1 + usize::from(args.engine.split_device.is_some()), sparks,
        args.engine.fixed_onboard());
    layout.split = args.engine.split_device.map(|_| "head split".into());
    layout.concurrency = args.engine.max_sequences;
    layout.eos = eos_token(&args.engine.snapshot).ok().into_iter().collect();
    if args.engine.dspark {
        let block = std::fs::read_to_string(args.engine.snapshot.join("config.json")).ok()
            .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok())
            .and_then(|config| config["dspark_block_size"].as_u64()).unwrap_or(8) as usize;
        layout.speculator = Some(console::Speculator { name: "dSpark".into(), positions: block.clamp(1, 16),
            policy: "history drafts and agreeing copies".into() });
    }
    layout.steps = vec![
        StepGroup::new("Decode step", "host clock", &[("round.cycle", "step", Target),
            ("draft", "dSpark draft", Accepted), ("verify", "verify pass + token selection", Target),
            ("emit", "accept + stream", Ink)]),
        StepGroup::new("Verify pass", "host clock, engine phases", &[
            ("router_sync", "GPU through router + quantizer", Rtx), ("routing", "route packing", Ink),
            ("experts", "Spark expert exchanges", Spark), ("head", "head + logits", Target)]),
        StepGroup::layers(),
        StepGroup::admission(false),
    ];
    layout.layers = Some(console::Layers::host_clock());
    layout
}

/// What a decode step did, for the console: each sequence's draft and
/// verified draft rows, and the draft and verify host time.
#[derive(Default)]
struct StepShape {
    drafts: Vec<Vec<u32>>,
    verified: Vec<usize>,
    draft_us: f64,
    verify_us: f64,
}

#[allow(clippy::too_many_arguments)]
fn serve_loop(
    args: EngineArgs,
    loop_abort: crate::shared::loop_abort::LoopAbortConfig,
    mut receive: mpsc::Receiver<NativeRequest>,
    ready: tokio::sync::oneshot::Sender<Result<usize>>,
    stats: Arc<Mutex<serde_json::Value>>,
    max_context: usize,
    decode_share: DecodeShareArgs,
    prefix: PrefixArgs,
    packing: crate::shared::prefill_packing::PackingMode,
    length: crate::shared::draft::length::DraftLength,
) -> Result<()> {
    let loaded = match super::load(&args) {
        Ok(loaded) => loaded,
        Err(error) => {
            let _ = ready.send(Err(anyhow::anyhow!("{error:#}")));
            return Ok(());
        }
    };
    let tokenizer = cuteafd_loader_io::LoadedTokenizer::from_snapshot(&args.snapshot)?;
    let eos = eos_token(&args.snapshot)?;
    let mut ready = Some(ready);
    // The mark arena is allocated before local experts fill the device.
    let host_total = cuteafd_loader_io::formats::mapped_preload::host_memory_before_process()
        .map_or(u64::MAX, |(total, _)| total);
    let arena = |engine: &super::engine::Engine<'_>| -> Result<usize> {
        let (budget_mark, physical_mark) = Dsv4Prefix::mark_geometry_of(engine)?;
        let host_active = prefix.host_tier_active(
            cuteafd_core::prefix::HostCacheGeometry {
                unit_rows: 512,
                page_bytes: 1,
                mark_bytes: budget_mark as u64,
                draft_bytes: 0,
                draft_page_bytes: 0,
            },
            host_total,
        );
        Ok(mark_slots(engine, &prefix, budget_mark, host_active) * physical_mark)
    };
    let result = with_engine(&loaded, &args, Some(&prefix), arena, |engine, transports, runtime, host_config| {
        if engine.skip_routed {
            tracing::warn!("serve-dsv4 --skip-routed-experts: replies do not match the model (plumbing and cache gates only)");
        }
        if max_context > engine.max_context {
            tracing::warn!(requested = max_context, supported = engine.max_context,
                "--max-context-tokens exceeds the exported programs; requests are limited to the programs' context");
        }
        engine.configure_packing(packing, transports)?;
        // V4's Markov dSpark proposes tokens only: no trained confidence head.
        let shared = (engine.draft_block() > 0 && !engine.skip_routed).then(||
            DraftPolicy::new(length, engine.draft_block(), cuteafd_core::HeadScore::None));
        let local = engine.local_layers();
        console::layer_classes((0..engine.weights.layers.len()).map(|l| console::layer_class(false, l >= local)).collect());
        let mut selector = TokenSelector::new(&loaded.library, args.token_io.token_select, engine.cfg.vocab_size,
            engine.decode_rows)?;
        schedule(engine, &loaded, &tokenizer, eos, &mut receive, transports, runtime, &stats,
            decode_share, &prefix, loop_abort, host_config, &mut selector, shared, || {
                if let Some(ready) = ready.take() {
                    let _ = ready.send(Ok(engine.max_context));
                }
            })
    });
    crate::shared::serve::forward_initialization(result, ready.is_some(), "V4 initialization failed", |error| {
        ready.take().expect("pending readiness").send(Err(error)).map_err(|result| match result { Err(error) => error, Ok(_) => unreachable!("sent an error") })
    })
}

/// An admitted prompt waiting for its remaining prefill chunks (from the
/// prefix cache's restore point; the last one returns the logits).
struct Prefill<'a> {
    job: NativeRequest,
    constraint: Option<crate::shared::constraints::State<'a>>,
    tokens: Vec<u32>,
    /// Rows restored from the prefix cache.
    resume: usize,
    /// Chunk ends (equal chunks of at most two prefill lanes) and intermediate
    /// snapshot points (`PrefixArgs::plan`).
    plan: PointPlan,
    /// Chunks prefilled so far.
    chunks: usize,
    /// The client left mid-prefill: its prefilled rows are parked as a prompt snapshot.
    cancelled: bool,
    placement: Placement,
    capacity: usize,
    lease: Lease,
    /// A whole-prompt prefix hit's retained logits (its first token is selected from them).
    logits: Option<Vec<f32>>,
    /// The first generated token, selected after the last chunk, and that
    /// row's logits when a prompt snapshot will keep them.
    first: Option<u32>,
    prompt_row: Option<Vec<f32>>,
    started: Instant,
    /// Seconds in this prompt's chunks.
    busy: f64,
    ticket: console::Ticket,
}

/// One admitted request: its placement, stream state and next input token.
struct Active<'a> {
    job: NativeRequest,
    /// Grammar for structured output and tool calls.
    constraint: Option<crate::shared::constraints::State<'a>>,
    placement: Placement,
    capacity: usize,
    lease: Lease,
    next: u32,
    /// Prompt and emitted tokens: the rows of the placement, then `next`.
    history: Vec<u32>,
    /// The logit row that produced the last token, once the request finished
    /// normally (EOS or max_tokens with the client still there): what follows
    /// its `Turn` snapshot.
    turn: Option<Vec<f32>>,
    decoder: cuteafd_loader_io::StreamingTokenDecoder,
    generated: usize,
    draft_calls: usize,
    buffered: usize,
    started: Instant,
    ticket: console::Ticket,
    /// Loop abort: the per-request guard, built at admission from the live knobs.
    loop_abort: crate::shared::loop_abort::LoopAbort,
    /// The last emitted token tripped the loop guard (suppresses turn retention).
    looped: bool,
}

impl Active<'_> {
    fn send(&self, chunk: InferenceChunk) -> Result<()> {
        self.job.events.send(Ok(chunk)).map_err(|_| anyhow::anyhow!("client went away"))
    }

    /// Streams `token`; returns true when the request is finished.
    fn emit(&mut self, token: u32, eos: u32) -> Result<bool> {
        probe::token(&self.job.probe, token);
        self.history.push(token);
        let generated_before = self.generated;
        self.generated += 1;
        let policy = self.job.stop_policy();
        self.looped = self.loop_abort.push_with_policy(token, generated_before, policy);
        self.buffered += 1;
        let is_stop_token = token == eos || self.job.stop_token_ids.contains(&token);
        let suppressed = policy.eos_stop_suppressed(generated_before);
        // A grammar that accepted its stop token ends the request unless stop is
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
    type Placement = Placement;
    fn lease(&self) -> &Lease { &self.lease }
    fn committed(&self) -> usize { self.placement.len }
    fn produced(&self) -> usize { self.generated }
    fn placement(&self) -> &Placement { &self.placement }
    fn placement_mut(&mut self) -> &mut Placement { &mut self.placement }
    fn closed(&self) -> bool { self.job.events.is_closed() }
}

/// Commits a selected token to the request's grammar.
fn take(constraint: Option<&mut crate::shared::constraints::State<'_>>, selected: &RowResult) -> Result<u32> {
    let token = selected.as_ref().map_err(|e| anyhow::anyhow!("sampling: {e:?}"))?.token;
    if let Some(state) = constraint {
        state.accept(token)?;
    }
    Ok(token)
}

/// Effective model stop token IDs for DeepSeek V4: always includes the
/// checkpoint `eos` plus any `stop_token_ids` carried on the request.
fn effective_stops(eos: u32, extra: &[u32]) -> Vec<u32> {
    let mut stops = Vec::with_capacity(1 + extra.len());
    stops.push(eos);
    for &id in extra {
        if id != eos {
            stops.push(id);
        }
    }
    stops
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

/// Emits `token` for `request`; on a normal finish with `caching`, keeps the
/// logit row that produced it for the turn snapshot. Returns whether the
/// request finished (normally, or because the client left).
fn finish_row(request: &mut Active<'_>, token: Result<u32>, eos: u32, logits: &DeviceLogits, row: usize,
    caching: bool, library: &cuteafd_ffi::NativeLibrary) -> bool {
    finish_row_status(request, token, eos, logits, row, caching, library).0
}

/// Preserve failures during decoding/streaming so they cannot train a rejection.
fn finish_row_status(request: &mut Active<'_>, token: Result<u32>, eos: u32, logits: &DeviceLogits, row: usize,
    caching: bool, library: &cuteafd_ffi::NativeLibrary) -> (bool, bool) {
    probe::decode_row(library, &request.job.probe, logits, row, request.generated, request.history.len());
    match token.and_then(|token| request.emit(token, eos)) {
        Ok(false) => (false, false),
        Ok(true) => {
            if caching && !request.looped && !probe::cold(&request.job.probe) {
                request.turn = logits.row_host(library, row).ok();
            }
            (true, false)
        }
        Err(error) => {
            // The request fails alone, with its cause on the stream.
            let _ = request.job.events.send(Err(NativeFailure::Worker(format!("{error:#}"))));
            (true, true)
        }
    }
}

/// Each row draws at the position after it, masked along its sequence's
/// drafts. A sequence whose grammar fails gets its error (and unmasked rows):
/// it fails alone, never the batch.
fn select_rows(selector: &mut TokenSelector<'_>, logits: &crate::shared::token_io::DeviceLogits, active: &[Active<'_>],
    sequences: &[Vec<u32>], starts: &[usize], eos: u32, want_forced_trace: bool)
    -> Result<(Vec<RowResult>, Vec<Option<String>>, Vec<bool>, Vec<Vec<Option<u32>>>)> {
    let mut batch = crate::shared::token_io::TracedSelectBatch::new(want_forced_trace);
    let poisoned = active.iter().zip(sequences).zip(starts).map(|((a, rows), &start)| {
        let stops = effective_stops(eos, &a.job.stop_token_ids);
        batch.push_sequence_isolated_with_stop(
            a.job.sampling, a.constraint.as_ref(), rows, start as u64 + 1,
            logits.vocab, &stops, a.generated, a.job.stop_policy(),
        )
    }).collect();
    let raw_all_masks_none = (0..sequences.len()).map(|i| batch.raw_all_masks_none(i)).collect();
    let raw_forced = if want_forced_trace {
        (0..sequences.len()).map(|i| batch.raw_forced_tokens(i).to_vec()).collect()
    } else {
        Vec::new()
    };
    Ok((selector.select(logits, &batch.batch)?, poisoned, raw_all_masks_none, raw_forced))
}

/// Whether a row's outcome left the next draft unjudged. A selected mismatch
/// was judged even if streaming it failed.
fn round_censored(done: bool, failed: bool, committed: usize, rows: &[u32], token: Option<u32>) -> bool {
    if failed { !(token.is_some() && rows.get(committed).is_some_and(|next| Some(*next) != token)) }
    else { history::finish_censored(done, committed, rows, token) }
}

/// The drafter's installed block widths: its native block and half of it.
fn draft_widths(native: usize) -> [usize; 2] { [native.div_ceil(2), native] }

/// Which requests one draft pass of `width` takes, and their room.
fn action_rooms(limits: &[usize], width: usize, rows: usize, start: usize) -> Vec<usize> {
    let mut rooms = vec![0; limits.len()];
    if width == 0 || limits.is_empty() { return rooms; }
    let mut remaining = rows / width;
    // Runtime workspace can fit fewer native than narrow participants. Rotate
    // the subset so workspace exclusion cannot starve an active request.
    for offset in 0..limits.len() {
        let index = (start % limits.len() + offset) % limits.len();
        if limits[index] == 0 || remaining == 0 { continue; }
        rooms[index] = limits[index].min(width);
        remaining -= 1;
    }
    rooms
}

/// Choose the narrowest installed width covering the plan. Even a short
/// grant runs the entire block, so exclude tails before rotating workspace
/// slots. Their zero room leaves the anchor in its original verifier row order.
fn draft_rooms(mut depths: Vec<usize>, starts: &[usize], native: usize, max_context: usize,
    rows: usize, round: usize) -> (usize, Vec<usize>) {
    let longest = depths.iter().copied().max().unwrap_or(0);
    let block = draft_widths(native).into_iter().find(|&width| width >= longest).unwrap_or(native);
    if longest == 0 { return (block, depths); }
    for (depth, &start) in depths.iter_mut().zip(starts) {
        if !super::engine::draft_fits(start, block, max_context) { *depth = 0; }
    }
    (block, action_rooms(&depths, block, rows, round))
}

/// One global verifier budget, including requests that did not draft.
#[allow(clippy::too_many_arguments)]
fn speculative_step(
    engine: &super::engine::Engine<'_>,
    active: &mut [Active<'_>],
    shared: &mut DraftPolicy,
    round: &mut u64,
    eos: u32,
    transports: &mut [crate::shared::spark_intake::SparkLink<'_>],
    runtime: &tokio::runtime::Runtime,
    selector: &mut TokenSelector<'_>,
    caching: bool,
    shape: &mut StepShape,
) -> Result<Vec<bool>> {
    let limits: Vec<usize> = active.iter().map(|a| if probe::no_speculation(&a.job.probe) { 0 } else {
        engine.verify_rows.saturating_sub(active.len())
            .min(a.job.max_tokens.saturating_sub(a.generated + 1))
            .min(a.capacity.saturating_sub(a.placement.len + 2))
            .min(reserved_drafts(a.placement.len, a.placement.units.len(), SOURCE_PAGE_TOKENS))
    }).collect();
    let native = shared.block();
    let round_started = Instant::now();
    let requests: Vec<_> = active.iter().zip(&limits).map(|(request, &room)| (request.ticket.id(), room)).collect();
    let depths = shared.plan(&requests, engine.verify_rows);
    let starts: Vec<usize> = active.iter().map(|a| a.placement.len).collect();
    let (block, rooms) = draft_rooms(depths, &starts, native, engine.max_context, engine.verify_rows, *round as usize);
    *round += 1;
    let noise = engine.cfg.dspark_noise_token_id as u32;
    let draft_indices: Vec<usize> = rooms.iter().enumerate().filter_map(|(i, &room)|
        (room > 0).then_some(i)).collect();
    let mut drafts = vec![Vec::new(); active.len()];
    if !draft_indices.is_empty() {
        let inputs: Vec<u32> = draft_indices.iter().flat_map(|&i|
            std::iter::once(active[i].next).chain(std::iter::repeat_n(noise, block - 1))).collect();
        let requests: Vec<super::engine::DraftRequest<'_>> = draft_indices.iter().map(|&i|
            super::engine::DraftRequest { placement: &active[i].placement, token: active[i].next }).collect();
        let timer = Instant::now();
        let proposed = engine.draft_width(&requests, &inputs, block)?;
        shape.draft_us = console::us(timer);
        ensure!(proposed.len() == draft_indices.len(), "dSpark proposal count differs from participating requests");
        for (&i, proposal) in draft_indices.iter().zip(proposed) {
            ensure!(proposal.len() == block, "dSpark proposal width differs from installed block");
            active[i].draft_calls += 1;
            drafts[i] = proposal[..rooms[i]].to_vec();
        }
    }
    let round_meta: Vec<_> = active.iter().map(|a| {
        let remaining = a.job.max_tokens.saturating_sub(a.generated)
            .min(a.capacity.saturating_sub(a.placement.len));
        crate::shared::constraints::RoundMemberMeta::capture(a.constraint.as_ref(), remaining)
    }).collect();
    // Cut each draft to its plan, extend agreeing ones with a history copy,
    // truncate against request grammars before settlement, then fit the row budget.
    let shaped_round = {
        let mut shaped: Vec<_> = active.iter().zip(drafts.iter_mut()).map(|(a, tokens)| Proposal {
            id: a.ticket.id(), tokens, head: None, history: &a.history, greedy: a.job.sampling.is_greedy(),
            constraint: a.constraint.as_ref(),
        }).collect();
        shared.shape(&mut shaped, engine.verify_rows)
    };
    let sequences: Vec<Vec<u32>> = active.iter().zip(&drafts)
        .map(|(a, proposal)| std::iter::once(a.next).chain(proposal.iter().copied()).collect())
        .collect();
    let total_rows: usize = sequences.iter().map(Vec::len).sum();
    ensure!(total_rows <= engine.verify_rows, "shared V4 verifier budget exceeded");
    let lengths: Vec<_> = sequences.iter().map(|rows| rows.len() - 1).collect();
    let before: Vec<usize> = active.iter().map(|a| a.history.len()).collect();
    let round_starts = starts.clone();
    let trace = history::replay_trace();
    let want_forced_trace = trace.is_some();
    let mut rows: Vec<(&mut Placement, &[u32])> = active.iter_mut().zip(&sequences)
        .map(|(a, tokens)| (&mut a.placement, tokens.as_slice())).collect();
    let timer = Instant::now();
    let verified = engine.verify_device(&mut rows, transports, runtime).and_then(|logits| {
        let (selected, poisoned, raw_all_masks_none, raw_forced) =
            select_rows(selector, &logits, active, &sequences, &starts, eos, want_forced_trace)?;
        crate::shared::spark_waves::healthy()?;
        Ok((logits, selected, poisoned, raw_all_masks_none, raw_forced))
    });
    let (logits, selected, mut poisoned, raw_all_masks_none, raw_forced) = verified?;
    shape.verify_us = console::us(timer);
    shape.verified = lengths;
    let mut offset = 0;
    let mut outcomes = Vec::with_capacity(active.len());
    let finished: Vec<_> = active.iter_mut().zip(&sequences).zip(starts).enumerate().map(|(i, ((request, rows), start))| {
        if let Some(error) = poisoned[i].take() {
            request.placement.len = start + 1;
            outcomes.push((1, true));
            let done = finish_row(request, Err(anyhow::anyhow!(error)), eos, &logits, offset, caching, engine.library);
            offset += rows.len();
            return done;
        }
        let (mut done, mut censored) = (false, false);
        for j in 0..rows.len() {
            request.placement.len = start + j + 1;
            let token = take(request.constraint.as_mut(), &selected[offset + j]);
            let kept = token.as_ref().ok().copied();
            let failed;
            (done, failed) = finish_row_status(request, token, eos, &logits, offset + j, caching, engine.library);
            censored = round_censored(done, failed, j + 1, rows, kept);
            if done || rows.get(j + 1) != kept.as_ref() { break; }
        }
        outcomes.push((request.placement.len - start, censored));
        offset += rows.len();
        done
    }).collect();
    let outcomes: Vec<_> = active.iter().zip(&sequences).zip(&outcomes).map(|((request, rows), &(accepted, censored))|
        history::outcome(request.ticket.id(), rows.len(), accepted, censored)).collect();
    shared.observe_timed(&outcomes, Some(history::RoundTiming { lane: 0,
        round_us: round_started.elapsed().as_micros() as u64, draft_us: shape.draft_us as u64,
        verify_us: shape.verify_us as u64, context: round_starts }));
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
                stop_ids: effective_stops(eos, &request.job.stop_token_ids),
                min_tokens: request.job.min_tokens,
                ignore_eos: request.job.ignore_eos,
                remaining_capacity: round_meta[i].remaining_capacity,
                in_reasoning: round_meta[i].in_reasoning,
                phase: round_meta[i].phase,
                raw_draft_len: shaped_round.raw_draft_len[i],
                verified_draft_len,
                accepted_drafts: emitted.len().saturating_sub(1).min(verified_draft_len),
                truncation_reason: shaped_round.truncations[i].reason,
                grammar_truncated_at: shaped_round.truncations[i].truncated_at,
                grammar_truncated_source: shaped_round.truncated_sources[i],
                all_masks_none: raw_all_masks_none[i],
                forced_unaccepted_tokens: forced_unaccepted,
            });
        }
    }
    if let (Some(trace), Some(members)) = (trace, trace_members) {
        crate::shared::constraints::emit_round_trace(trace, "deepseek_v4", 0, members);
    }
    // Report pre-truncation proposals to console::Step::member (never post-truncation slices).
    shape.drafts = shaped_round.pre_truncation;
    Ok(finished)
}

/// Host staging slots, or legacy retention when this layout cannot use the host tier.
fn mark_slots(engine: &super::engine::Engine<'_>, args: &PrefixArgs, mark: usize, host_active: bool) -> usize {
    let mut rule = args.mark_rule_with_host(engine.shape.sequences, host_active);
    rule.host = cuteafd_loader_deepseek::placement::families::deepseek_v4::host_marks_enabled(
        engine.ranks(), engine.context_kv(), rule.host);
    rule.slots(mark)
}

/// The prefix cache over `engine` (always present: with zero entries it is the unit allocator).
fn prefix_cache<'e, 'a>(engine: &'e super::engine::Engine<'a>, args: &PrefixArgs,
    host_config: Option<cuteafd_hostcache::config::Config>)
    -> Result<(Dsv4Prefix<'e, 'a>, PrefixCache<HostCopyEngine<'a>>)> {
    anyhow::ensure!(args.prefix_partial == Toggle::Off,
        "DeepSeek V4 restores exact snapshots only (window and compressor state)");
    let entries = args.prefix_cache_entries;
    let family = Dsv4Prefix::new(engine, |mark| mark_slots(engine, args, mark, host_config.is_some()))?;
    // The pinned host tier copies through registered `Regions` (1 or 2 GPUs); a heads split keeps
    // its (replicated) state on both GPUs, so it keeps device-resident snapshots only. Under
    // context each unit's C4 pages come from their owner and the replicated bytes from GPU0.
    let host = if !cuteafd_loader_deepseek::placement::families::deepseek_v4::host_marks_enabled(
        engine.ranks(), engine.context_kv(), true) {
        if args.host_cache_bytes.enabled() && args.prefix_cache_entries > 0 {
            tracing::warn!("DeepSeek V4 head split: the prefix cache's host tier is off (device-resident snapshots only)");
        }
        None
    } else {
        // SAFETY of the registration: the engine (and its pools) outlives the cache, which
        // `schedule` drops first.
        host_config.map(|config|
            HostCopyEngine::registered(engine.library, &family.buffers())
                .map(|copy| (config, copy))).transpose()?
    };
    let host_bytes = host.as_ref().map_or(0, |(config, _)| config.bytes);
    let layout = family.layout();
    let config = PrefixConfig { entries, mark_slots: family.slots(), keep_logits: true,
        min_tokens: args.prefix_cache_min_tokens };
    let cache = PrefixCache::new(layout, config, host)?;
    tracing::info!(entries, mark_slots = family.slots(), mark_bytes = family.mark_bytes(), page_bytes = layout.page_bytes,
        pages = layout.pages, page_rows = layout.page_rows, host_bytes, points = ?args.points(),
        "DeepSeek V4 prefix cache");
    cuteafd_bench::context::set_kv((layout.pages * layout.page_rows) as u64, None, layout.pages as u64,
        &"compressed C4/C128 + index".to_string(), host_bytes);
    Ok((family, cache))
}

/// Gives a finished or failed sequence's units and state slot back.
fn release(family: &Dsv4Prefix<'_, '_>, cache: &mut PrefixCache<HostCopyEngine<'_>>, states: &mut Vec<usize>,
    placement: &Placement) {
    if let Err(error) = cache.release(family, &placement.units) {
        tracing::error!(%error, "releasing a DeepSeek V4 sequence's units");
    }
    states.push(placement.state);
}

/// Serving statistics for `/v1/stats`.
#[allow(clippy::too_many_arguments)]
fn publish(engine: &super::engine::Engine<'_>, stats: &Mutex<serde_json::Value>, requests: u64, generated: u64, active: usize, prefilling: usize,
    cache: &PrefixCache<HostCopyEngine<'_>>, reserve: &Reserve, stalled: usize) {
    if active == 0 && prefilling == 0 { cache.refresh_serving_stats(); }
    let prefix_stats = cache.serving_stats();
    if requests > 0 {
        static FIRST: std::sync::Once = std::sync::Once::new();
        crate::shared::probe::first_request(&FIRST, requests, || crate::shared::memory_report::reconcile::capture("first_request"));
    }
    if let Ok(mut stats) = stats.lock() {
        *stats = serde_json::json!({"requests": requests, "generated_tokens": generated, "active": active,
            "prefilling": prefilling, "prefix_cache": prefix_stats, "draft_policy": history::snapshot(),
            "kv_reserve": reserve.snapshot(stalled)});
        stats["v4_runtime"] = engine.runtime_stats();
    }
}

/// Message starts of the DeepSeek V4 chat template: a snapshot right before one is a message boundary.
pub const MESSAGE_STARTS: [&str; 2] = ["<｜User｜>", "<｜Assistant｜>"];

fn packed_chunk(p: &Prefill<'_>) -> Option<(usize, usize)> {
    if p.cancelled || p.job.events.is_closed() || p.placement.len == p.tokens.len() { return None; }
    let end = p.plan.chunks.get(p.chunks).copied().unwrap_or(p.tokens.len());
    Some((p.placement.len, end - p.placement.len))
}

impl StepPrompt for Prefill<'_> {
    fn probe(&self) -> &probe::ProbeRef { &self.job.probe }
    fn chunk_rows(&self) -> usize { self.plan.chunks.get(self.chunks).copied().unwrap_or(self.tokens.len()) - self.placement.len }
    fn packs(&self) -> bool { packed_chunk(self).is_some() }
}

fn prefill_group(engine: &super::engine::Engine<'_>, loaded: &super::Loaded,
    family: &Dsv4Prefix<'_, '_>, cache: &mut PrefixCache<HostCopyEngine<'_>>,
    selector: &mut TokenSelector<'_>, transports: &mut [crate::shared::spark_intake::SparkLink<'_>],
    eos: u32, group: &mut [Prefill<'_>]) -> Vec<Result<Chunk>> {
    let timer = Instant::now();
    for p in group.iter() {
        crate::shared::phase_stats::GLOBAL.record_first_chunk_wait(p.chunks, p.started, timer);
    }
    let ends = group.iter().map(|p| p.plan.chunks.get(p.chunks).copied().unwrap_or(p.tokens.len())).collect::<Vec<_>>();
    let counts = group.iter().zip(&ends).map(|(p, end)| end - p.placement.len).collect::<Vec<_>>();
    let result = (|| {
        let mut sequences = Vec::new();
        let mut outputs = Vec::new();
        for (p, &end) in group.iter_mut().zip(&ends) {
            let Prefill { job, constraint, tokens, placement, first, prompt_row, .. } = p;
            let start = placement.len;
            sequences.push((&mut *placement, &tokens[start..end]));
            outputs.push((&*job, constraint, first, prompt_row, tokens.len(), end));
        }
        let prompt_ends = outputs.iter().map(|(_, _, _, _, len, end)| len == end).collect::<Vec<_>>();
        engine.prefill_packed(&mut sequences, transports, &prompt_ends, &mut |i, logits| {
            let (job, constraint, first, prompt_row, len, end) = &mut outputs[i];
            if job.events.is_closed() { return Ok(Err(anyhow::anyhow!("client went away"))); }
            if end != len { return Ok(Ok(())); }
            let mut batch = SelectBatch::default();
            let stops = effective_stops(eos, &job.stop_token_ids);
            if let Err(error) = batch.push_next_with_stop(
                job.sampling, constraint.as_mut(), *end as u64,
                engine.cfg.vocab_size, &stops, job.stop_policy(),
            ) {
                return Ok(Err(error));
            }
            let selected = selector.select(&logits, &batch)?;
            match take(constraint.as_mut(), &selected[0]) {
                Ok(token) => **first = Some(token),
                Err(error) => return Ok(Err(error)),
            }
            if cache.enabled() && !probe::cold(&job.probe) { **prompt_row = Some(logits.row_host(&loaded.library, 0)?); }
            if probe::wants_first(&job.probe) {
                probe::device_rows(&loaded.library, &job.probe, &logits, 0, 1, *len)?;
            }
            Ok(Ok(()))
        })
    })();
    let elapsed = timer.elapsed().as_secs_f64();
    let outcomes = crate::shared::prefill_packing::member_outcomes(group.len(), result);
    group.iter_mut().zip(outcomes).zip(&counts).zip(crate::shared::prefill_packing::row_shares(&counts))
        .map(|(((p, outcome), &count), share)| {
            p.cancelled = p.job.events.is_closed();
            p.busy += elapsed * share;
            p.ticket.prefill(count, p.chunks, p.plan.chunks.len(), timer);
            outcome?;
            for &(_, point) in p.plan.points.iter().filter(|&&(chunk, _)| chunk == p.chunks && !probe::cold(&p.job.probe)) {
                cache.capture_session(p.ticket.session());
                if let Err(error) = cache.capture(family, SnapshotKind::Prompt, &p.tokens[..point], &p.placement, After::default()) {
                    tracing::warn!("snapshot point {point} not retained: {error:#}");
                }
            }
            p.chunks += 1;
            Ok(if p.placement.len == p.tokens.len() { Chunk::Done } else { Chunk::More })
        }).collect()
}

/// Continuous batching: prefill each new request (one sequence per prefill),
/// then advance every active sequence by one token in a single decode step.
#[allow(clippy::too_many_arguments)]
fn schedule(
    engine: &super::engine::Engine<'_>,
    loaded: &super::Loaded,
    tokenizer: &cuteafd_loader_io::LoadedTokenizer,
    eos: u32,
    receive: &mut mpsc::Receiver<NativeRequest>,
    transports: &mut [crate::shared::spark_intake::SparkLink<'_>],
    runtime: &tokio::runtime::Runtime,
    stats: &Mutex<serde_json::Value>,
    decode_share: DecodeShareArgs,
    prefix: &PrefixArgs,
    loop_abort: crate::shared::loop_abort::LoopAbortConfig,
    host_config: Option<cuteafd_hostcache::config::Config>,
    selector: &mut TokenSelector<'_>,
    mut shared: Option<DraftPolicy>,
    ready: impl FnOnce(),
) -> Result<()> {
    let mut lane = DecodeLane::default();
    // V4's only decode lane (`LaneSupport::One`), polled on this thread.
    let lanes = LaneSet::default();
    let (family, mut cache) = prefix_cache(engine, prefix, host_config)?;
    let starts = crate::shared::prefix::MessageStarts::load(&loaded.snapshot, &MESSAGE_STARTS,
        Some(crate::shared::prefix::DEEPSEEK_USER), false)?;
    let mut states: Vec<usize> = (0..engine.shape.sequences).rev().collect();
    let mut grammars = crate::shared::constraints::Compiler::with_vocab(
        &loaded.library, loaded.snapshot.join("tokenizer.json"), engine.cfg.vocab_size, vec![eos]);
    let mut active: Vec<Active<'_>> = Vec::new();
    // Decoding requests waiting for KV units: they keep their state slot and units, skip rounds.
    let mut stalled: Vec<Active<'_>> = Vec::new();
    let mut reserve = Reserve::new(prefix.reserve.config(engine.max_context)?, cache.pool().page_rows());
    let (mut requests, mut generated_total) = (0u64, 0u64);
    let chunk_limit = engine.prefill_capacity().min(engine.max_context);
    let mut prefills = decode_share.queue::<Prefill<'_>>()?;
    let mut kv_waiter = cuteafd_engine::prefix::DeferredAdmission::<NativeRequest>::default();
    // Prefix capacity and all fallible scheduler initialization precede readiness.
    for rank in 0..engine.ranks() {
        engine.on(rank, || crate::shared::inventory::startup_probe(&loaded.library,
            &[loaded.library.cuda_get_device()?], "v4/ready", Default::default()))?;
    }
    let gpu_turn = crate::shared::gpu_turn::process_paired_turn();
    let turn = crate::shared::gpu_turn::SchedulerMedia::new(gpu_turn.as_deref())?;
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
        // Admit while sequence slots and decode rows remain.
        while !states.is_empty() && active.len() + stalled.len() + prefills.len() < engine.shape.sequences {
            let busy = !active.is_empty() || !stalled.is_empty() || !prefills.is_empty();
            let job = match kv_waiter.poll(cache.pool().admission_free(), cache.pool().release_epoch(), busy, |job| job.events.is_closed()) {
                cuteafd_engine::prefix::AdmissionPoll::Blocked => break,
                cuteafd_engine::prefix::AdmissionPoll::Ready(job) => job,
                cuteafd_engine::prefix::AdmissionPoll::Empty => {
                    if !busy {
                        // Idle: publish the state the server waits in (captures and releases done).
                        cache.tick();
                        publish(engine, stats, requests, generated_total, 0, 0, &cache, &reserve, 0);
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
                    }
                },
            };
            let reject = |job: &NativeRequest, message: String| {
                let _ = job.events.send(Err(NativeFailure::BadRequest(message)));
            };
            if let Err(error) = probe::validate_scoring(&job.probe, true) {
                reject(&job, format!("scoring: {error:#}"));
                continue;
            }
            if !job.images.is_empty() {
                reject(&job, "this checkpoint takes no images".into());
                continue;
            }
            let Some(constraint) = crate::shared::api::admission_result(&job.events,
                job.constraint.as_ref().map(|spec| grammars.matcher(spec)).transpose()) else { continue; };
            let Some(tokens) = crate::shared::api::admission_result(&job.events,
                probe::prompt_ids(&job.probe, || Ok(job.encode_prompt(&tokenizer)?))) else { continue; };
            let cold = probe::cold(&job.probe);
            if tokens.is_empty() || tokens.len() >= engine.max_context {
                let _ = job.events.send(Err(NativeFailure::prompt_outside(tokens.len(), engine.max_context)
                    .within(Reserve::limit(&cache, &family, engine.max_context))));
                continue;
            }
            let lease = match reserve.lease(tokens.len(), job.max_tokens, engine.verify_rows,
                Reserve::limit(&cache, &family, engine.max_context)) {
                Ok(lease) => lease,
                Err(error) => {
                    let _ = job.events.send(Err(NativeFailure::prompt_too_long(error.prompt, error.limit.saturating_sub(1), error.to_string())));
                    continue;
                }
            };
            let capacity = lease.end();
            cache.tick();
            let holding: Vec<Holding<'_>> = prefills.iter().map(|p| Holding { lease: p.lease, pages: &p.placement.units, draft: family.draft_demand(&p.placement) }).collect();
            let Some(rows) = reserve.admit(&cache, &family, &active, &stalled, &holding, &lease) else {
                drop(holding);
                // Waits for the drain rule: a retirement or a release retries it.
                match kv_waiter.defer_until_release(job, busy, cache.pool().release_epoch()) {
                    Ok(()) => break,
                    Err(job) => {
                        let maximum = reserve.largest_prompt(&cache, &family, &lease, job.max_tokens,
                            Reserve::limit(&cache, &family, engine.max_context));
                        let _ = job.events.send(Err(NativeFailure::prompt_too_long(lease.prompt(), maximum,
                            "prompt leaves no room for output in the GPU KV pool")));
                        continue;
                    }
                }
            };
            drop(holding);
            let state = states.pop().expect("checked");
            let admit_started = Instant::now();
            // Lookup, fork of the retained units and restore of the mark (byte-exact).
            let lookup: &[u32] = if cold { &[] } else { &tokens };
            let admitted = match cache.admit(&family, lookup, rows, true, |units| Placement::new(state, units)) {
                Ok(admitted) => admitted,
                Err(error) => {
                    states.push(state);
                    // Running requests keep their pages pinned. Delay a request
                    // that fits alone instead of rejecting transient KV pressure.
                    match kv_waiter.defer(job, &error, busy, cache.pool().release_epoch()) {
                        Ok(()) => break,
                        Err(job) => reject(&job, format!("{error:#}")),
                    }
                    continue;
                }
            };
            let resume = admitted.resume;
            job.prefix_cache_source.set(resume, admitted.source.as_ref().is_some_and(|source| source.host));
            probe::admitted(&job.probe, "deepseek_v4", &tokens, resume);
            let _ = job.events.send(Ok(InferenceChunk::Ready {
                system_fingerprint: None,
                prompt_usage: PromptUsage { prompt_tokens: tokens.len(), prompt_cache_hit_tokens: resume },
            }));
            if let Some(from) = probe::scoring(&job.probe) {
                // Teacher-forced scoring: every row's logits, no generation, nothing retained.
                let mut placement = admitted.placement;
                let scored = probe::score(&loaded.library, &job.probe, &tokens, from, chunk_limit, engine.verify_rows, probe::verify_rows(&job.probe), true, false,
                    &mut (&mut placement, &mut *transports),
                    |(placement, transports), chunk, rows, position| {
                        offer()?;
                        if prefix_score_path(placement.len, chunk.len()) == probe::ScorePath::Decode {
                            Ok(Some(probe::ScoreLogits::Device(engine.verify_device(
                                &mut [(&mut **placement, chunk)], transports, runtime)?)))
                        } else if rows > 1 {
                            Ok(Some(engine.prefill_streamed_scoring(placement, chunk, transports,
                                probe::ScoringRows { consumer: &job.probe, position })?))

                        } else {
                            Ok(engine.prefill_device(placement, chunk, transports, runtime, rows)?
                                .map(probe::ScoreLogits::Device))
                        }
                    },
                    |(placement, transports), chunk| {
                        offer()?;
                        engine.verify_device(&mut [(&mut **placement, chunk)], transports, runtime)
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
                release(&family, &mut cache, &mut states, &placement);
                continue;
            }
            let ticket = console::admit(tokens.len(), resume, job.max_tokens, constraint.is_some(), job.images.len(),
                admit_started, job.usage.clone());
            if let (Some(usage), Some(session)) = (&job.usage, admitted.source.as_ref().and_then(|s| s.session.as_ref())) {
                usage.session(session.clone(), "prefix");
            }
            if let Some(source) = admitted.source {
                tracing::info!(tokens = tokens.len(), resume, kind = ?source.kind, frontier = source.frontier,
                    host = source.host, "prefix cache hit");
            }
            // A whole-prompt hit brings its first token's logits: nothing to prefill.
            let logits = admitted.after.and_then(|after| after.logits).map(|logits| logits.to_vec());
            let plan = if resume == tokens.len() {
                PointPlan::default()
            } else {
                // Equal chunks, so no lane runs a tiny tail.
                // A cold probe keeps the same chunk plan (identical numerics); it only skips the captures.
                prefix.plan(&starts, &tokens, resume, |rows| rows.div_ceil(rows.div_ceil(chunk_limit)),
                    cache.enabled().then(|| family.capture_reach()), &[])
            };
            prefills.push(Prefill { job, constraint, tokens, resume, plan, chunks: 0, cancelled: false,
                placement: admitted.placement, capacity, lease, logits, first: None, prompt_row: None,
                started: Instant::now(), busy: 0.0, ticket });
        }
        if prefills.due(!active.is_empty()) {
            let caching = cache.enabled();
            // One chunk of each waiting prompt (whole prompts with --decode-share 0).
            let limits = engine.packed_limits();
            let finished = prefills.round_steps(limits.rows, engine.verify_rows, turn.prefill_excluded(),
                |group, next| engine.packed_plan(&group.iter().chain([next])
                    .filter_map(packed_chunk).collect::<Vec<_>>()).is_ok(),
                |group| {
                    if group.len() > 1 {
                        if let Err(error) = offer() {
                            let reason = error.to_string();
                            return group.iter_mut().map(|_| Err(anyhow::anyhow!(reason.clone()))).collect();
                        }
                        return prefill_group(engine, loaded, &family, &mut cache, selector, transports, eos, group);
                    }
                    group.iter_mut().map(|p| {
                        if p.placement.len == p.tokens.len() {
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
                        let last = end == p.tokens.len();
                        let chunk = &p.tokens[p.placement.len..end];
                        let rows = chunk.len();
                        let logits = engine.prefill_device(&mut p.placement, chunk, transports, runtime, usize::from(last))?;
                        if last {
                            // The first token, while this prompt's logits are the workspace's.
                            let logits = logits.context("prefill produced no logits")?;
                            if caching && !probe::cold(&p.job.probe) {
                                p.prompt_row = Some(logits.row_host(&loaded.library, 0)?);
                            }
                            if probe::wants_first(&p.job.probe) {
                                probe::device_rows(&loaded.library, &p.job.probe, &logits, 0, 1, p.tokens.len())?;
                            }
                            let mut batch = SelectBatch::default();
                            let stops = effective_stops(eos, &p.job.stop_token_ids);
                            batch.push_next_with_stop(
                                p.job.sampling, p.constraint.as_mut(), p.placement.len as u64,
                                engine.cfg.vocab_size, &stops, p.job.stop_policy(),
                            )?;
                            let selected = selector.select(&logits, &batch)?;
                            p.first = Some(take(p.constraint.as_mut(), &selected[0])?);
                        }
                        p.busy += timer.elapsed().as_secs_f64();
                        p.ticket.prefill(rows, p.chunks, p.plan.chunks.len(), timer);
                        // Intermediate snapshot points this chunk ends at (off unless configured).
                        for &(_, point) in p.plan.points.iter().filter(|&&(chunk, _)| chunk == p.chunks && !probe::cold(&p.job.probe)) {
                            cache.capture_session(p.ticket.session());
                            if let Err(error) = cache.capture(&family, SnapshotKind::Prompt, &p.tokens[..point], &p.placement,
                                After::default()) {
                                tracing::warn!("snapshot point {point} not retained: {error:#}");
                            }
                        }
                        p.chunks += 1;
                        Ok(if p.placement.len == p.tokens.len() { Chunk::Done } else { Chunk::More })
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
                let (placement, resume) = (p.placement.clone(), p.resume);
                if let Err(error) = &prefilled {
                    if p.cancelled {
                        p.ticket.cancel();
                        // The client left during the prefill: keep what it computed for a retry.
                        if placement.len > resume && !probe::cold(&p.job.probe) {
                            cache.capture_session(p.ticket.session());
                            if let Err(error) = cache.park(&family, &p.tokens[..placement.len], &placement) {
                                tracing::warn!("parking a cancelled prefill: {error:#}");
                            }
                        }
                    } else {
                        tracing::warn!("prefill failed: {error:#}");
                        let _ = p.job.events.send(Err(NativeFailure::Worker(format!("{error:#}"))));
                    }
                    release(&family, &mut cache, &mut states, &placement);
                    continue;
                }
                // A whole-prompt hit selects from its retained logits; a prefill selected already.
                let first = match (p.first, p.logits.as_deref()) {
                    (Some(first), _) => Ok(first),
                    (None, Some(logits)) => {
                        if probe::wants_first(&p.job.probe) {
                            probe::host_row(&p.job.probe, p.tokens.len(), logits);
                        }
                        let stops = effective_stops(eos, &p.job.stop_token_ids);
                        select_host(p.constraint.as_mut(), p.job.sampling, logits, p.placement.len as u64,
                            &stops, p.job.stop_policy())
                    }
                    (None, None) => Err(anyhow::anyhow!("prefill produced no logits")),
                };
                let first = match first {
                    Ok(first) => first,
                    Err(error) => {
                        tracing::warn!("{error:#}");
                        let _ = p.job.events.send(Err(NativeFailure::Worker(format!("{error:#}"))));
                        release(&family, &mut cache, &mut states, &placement);
                        continue;
                    }
                };
                if resume < p.tokens.len() {
                    tracing::debug!(tokens = p.tokens.len(), cached = resume,
                        elapsed_ms = p.started.elapsed().as_millis() as u64, busy_ms = (1e3 * p.busy) as u64, "prefill");
                }
                // The prompt snapshot, taken once the first token is out (it only enqueues copies).
                let prompt_row = p.prompt_row.take();
                let session = p.ticket.session();
                let retain_prompt = |cache: &mut PrefixCache<HostCopyEngine<'_>>, tokens: &[u32], placement: &Placement| {
                    if let Some(row) = &prompt_row {
                        cache.capture_session(session.clone());
                        if let Err(error) = cache.capture(&family, SnapshotKind::Prompt, tokens, placement,
                            After::from_logits(row, true)) {
                            tracing::warn!("prompt snapshot not retained: {error:#}");
                        }
                    }
                };
                let decoder = match cuteafd_loader_io::streaming_token_decoder(&loaded.snapshot, false) {
                    Ok(decoder) => decoder,
                    Err(error) => {
                        tracing::warn!("admission failed: {error:#}");
                        let _ = p.job.events.send(Err(NativeFailure::Worker(format!("{error:#}"))));
                        retain_prompt(&mut cache, &p.tokens, &placement);
                        release(&family, &mut cache, &mut states, &placement);
                        continue;
                    }
                };
                let loop_abort = loop_abort.guard(p.job.finish_detail.clone(), p.ticket.id());
                let mut request = Active {
                    decoder, job: p.job, constraint: p.constraint, placement: p.placement, capacity: p.capacity,
                    lease: p.lease, next: first, history: p.tokens, turn: None, generated: 0, draft_calls: 0, buffered: 0, started: Instant::now(),
                    ticket: p.ticket,
                    loop_abort,
                    looped: false,
                };
                let emitted = request.emit(first, eos);
                request.ticket.first(first);
                retain_prompt(&mut cache, &request.history[..request.placement.len], &request.placement);
                if crate::shared::serve::retire_first(emitted, &request.job.events, &mut request.ticket,
                    request.generated, &mut requests, &mut generated_total) {
                    release(&family, &mut cache, &mut states, &request.placement);
                } else {
                    active.push(request);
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
            release(&family, cache, &mut states, &request.placement);
        })?;
        drop(holding);
        if active.is_empty() {
            if !stalled.is_empty() {
                // Only stalled requests: wait for a capture or prefill to return pages.
                publish(engine, stats, requests, generated_total, 0, prefills.len(), &cache, &reserve, stalled.len());
                std::thread::park_timeout(Duration::from_millis(1));
            }
            continue;
        }
        offer()?;
        let members = active.len() as u64;
        let prefill_waiting = !prefills.is_empty();
        let cycle = Instant::now();
        let Some(finished) = runtime.block_on(lanes.run_one(|lease| decode_round(lease, engine, eos, transports,
            runtime, &mut lane, &mut active, &mut shared, selector, &family, &mut cache, &mut states, cycle)))?
            else {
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
            tracing::info!(tokens = request.generated, seconds, tok_s = request.generated as f64 / seconds,
                draft_calls = request.draft_calls,
                active = active.len(), "request complete");
            if let Some(row) = request.turn.as_ref().filter(|_| !request.looped) {
                // The conversation so far: every committed row (the last token is not in it).
                let rows = &request.history[..request.placement.len];
                cache.capture_session(request.ticket.session());
                if let Err(error) = cache.capture(&family, SnapshotKind::Turn, rows, &request.placement,
                    After::from_logits(row, true)) {
                    tracing::warn!("turn snapshot not retained: {error:#}");
                }
            }
            release(&family, &mut cache, &mut states, &request.placement);
        }
        cache.tick();
        publish(engine, stats, requests, generated_total, active.len(), prefills.len(), &cache, &reserve, stalled.len());
        console::gauges(|| console::Gauges::prefix_cache(&cache, active.len() + stalled.len(), prefills.len(),
            receive.len() + kv_waiter.len()));
        let elapsed = cycle.elapsed();
        crate::shared::phase_stats::GLOBAL.record_decode_call(elapsed.as_nanos() as u64, prefill_waiting, members);
        prefills.stepped(elapsed.as_secs_f64());
    }
    })
}

/// Lane-owned decode state: V4's only lane (`LaneSupport::One`), with its
/// draft rounds (which rotate the drafter's participants).
#[derive(Default)]
struct DecodeLane {
    rounds: u64,
}

/// The lane's commit. V4 commits by position inside the round: a verify
/// advances each sequence's length by its rows and emission sets it back to the
/// kept rows; compressor state and the dSpark main KV are addressed by
/// position, so rejected rows' writes are overwritten when their positions are
/// processed again. Nothing remains to enqueue, wait for or drain here.
struct Committed;

impl LaneCommit for Committed {
    fn begin(&mut self) -> Result<()> { Ok(()) }
    fn ready(&mut self) -> Result<bool> { Ok(true) }
    fn publish(&mut self) -> Result<()> { Ok(()) }
    fn abort_and_drain(&mut self) -> Result<()> { Ok(()) }
}

/// One round of lane 0: (speculative) verify or decode on the lane's decode
/// links, select, emit and commit. `None` when the step failed and its
/// requests were released.
#[allow(clippy::too_many_arguments)]
async fn decode_round(lease: LaneLease<'_>, engine: &super::engine::Engine<'_>, eos: u32,
    transports: &mut [crate::shared::spark_intake::SparkLink<'_>], runtime: &tokio::runtime::Runtime,
    lane: &mut DecodeLane, active: &mut Vec<Active<'_>>, shared: &mut Option<DraftPolicy>,
    selector: &mut TokenSelector<'_>, family: &Dsv4Prefix<'_, '_>, cache: &mut PrefixCache<HostCopyEngine<'_>>,
    states: &mut Vec<usize>, cycle: Instant) -> Result<Option<Vec<bool>>> {
    let mut tally = console::Step::begin(lease.index());
    let engine_before = tally.live().then(|| engine.profile.borrow().seconds);
    let before: Vec<usize> = active.iter().map(|a| a.history.len()).collect();
    let mut shape = StepShape::default();
    let caching = cache.enabled();
    // Undrafted rounds use the same route and resource observations.
    let step = if let Some(shared) = shared.as_mut() {
        speculative_step(engine, active, shared, &mut lane.rounds, eos,
            transports, runtime, selector, caching, &mut shape)
    } else {
        let round_meta: Vec<_> = active.iter().map(|a| {
            let remaining = a.job.max_tokens.saturating_sub(a.generated)
                .min(a.capacity.saturating_sub(a.placement.len));
            crate::shared::constraints::RoundMemberMeta::capture(a.constraint.as_ref(), remaining)
        }).collect();
        let trace = history::replay_trace();
        let want_forced_trace = trace.is_some();
        let sequences: Vec<Vec<u32>> = active.iter().map(|a| vec![a.next]).collect();
        let starts: Vec<usize> = active.iter().map(|a| a.placement.len).collect();
        let mut rows: Vec<(&mut Placement, u32)> = active.iter_mut().map(|a| (&mut a.placement, a.next)).collect();
        let timer = Instant::now();
        engine.decode_device(&mut rows, transports.first_mut(), runtime).and_then(|logits| {
            let (selected, mut poisoned, raw_all_masks_none, raw_forced) =
                select_rows(selector, &logits, active, &sequences, &starts, eos, want_forced_trace)?;
            crate::shared::spark_waves::healthy()?;
            shape.verify_us = console::us(timer);
            let done: Vec<bool> = active.iter_mut().zip(&selected).enumerate().map(|(row, (request, selected))| {
                let token = match poisoned[row].take() {
                    Some(error) => Err(anyhow::anyhow!(error)),
                    None => take(request.constraint.as_mut(), selected),
                };
                finish_row(request, token, eos, &logits, row, caching, engine.library)
            }).collect();
            let mut trace_members = trace.map(|_| Vec::with_capacity(active.len()));
            for (i, request) in active.iter().enumerate() {
                let emitted = &request.history[before[i]..];
                let forced_unaccepted = if want_forced_trace {
                    crate::shared::constraints::count_forced_unaccepted_tokens(
                        raw_forced.get(i).map_or(&[], Vec::as_slice),
                        &[],
                        emitted,
                    )
                } else {
                    0
                };
                crate::shared::constraints::record_round_stats(
                    round_meta[i].grammar_kind != crate::shared::constraints::GrammarKind::None,
                    crate::shared::constraints::TruncationReason::None,
                    raw_all_masks_none[i],
                    forced_unaccepted,
                );
                if let Some(members) = trace_members.as_mut() {
                    members.push(crate::shared::constraints::ConstrainedMemberTrace {
                        id: request.ticket.id(),
                        grammar_kind: round_meta[i].grammar_kind,
                        stop_ids: effective_stops(eos, &request.job.stop_token_ids),
                        min_tokens: request.job.min_tokens,
                        ignore_eos: request.job.ignore_eos,
                        remaining_capacity: round_meta[i].remaining_capacity,
                        in_reasoning: round_meta[i].in_reasoning,
                        phase: round_meta[i].phase,
                        raw_draft_len: 0,
                        verified_draft_len: 0,
                        accepted_drafts: 0,
                        truncation_reason: crate::shared::constraints::TruncationReason::None,
                        grammar_truncated_at: None,
                        grammar_truncated_source: crate::shared::constraints::TruncatedSource::None,
                        all_masks_none: raw_all_masks_none[i],
                        forced_unaccepted_tokens: forced_unaccepted,
                    });
                }
            }
            if let (Some(trace), Some(members)) = (trace, trace_members) {
                crate::shared::constraints::emit_round_trace(trace, "deepseek_v4", lease.index(), members);
            }
            Ok(done)
        })
    };
    let finished = match step {
        Ok(finished) => finished,
        Err(error) => {
            tracing::warn!("decode step failed: {error:#}");
            for request in active.drain(..) {
                if let Some(shared) = shared.as_mut() { shared.release(request.ticket.id()); }
                let _ = request.job.events.send(Err(NativeFailure::Worker(format!("{error:#}"))));
                release(family, cache, states, &request.placement);
            }
            return Ok(None);
        }
    };
    lanes::commit(&mut Committed).await?;
    for (i, request) in active.iter().enumerate() {
        let proposal = shape.drafts.get(i).map_or(&[][..], Vec::as_slice);
        tally.member(&request.ticket, proposal, shape.verified.get(i).copied().unwrap_or(0),
            &request.history[before[i]..], request.constraint.is_some(), finished[i]);
    }
    tally.end(|| {
        let engine_now = engine.profile.borrow().seconds;
        let phase = |i: usize| engine_before.map_or(f64::NAN, |before| 1e6 * (engine_now[i] - before[i]));
        let emit = 1e6 * cycle.elapsed().as_secs_f64() - shape.draft_us - shape.verify_us;
        vec![("draft", shape.draft_us), ("verify", shape.verify_us), ("emit", emit),
            ("router_sync", phase(0)), ("routing", phase(1)), ("experts", phase(2)), ("head", phase(3))]
    });
    Ok(Some(finished))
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
        assert!(!schedule.contains("speculative_step(") && !schedule.contains("engine.decode_device("),
            "no private decode round remains");
        let round = source.split_once("\nasync fn decode_round").unwrap().1
            .split_once("\n#[cfg(test)]").unwrap().0;
        assert!(round.contains("console::Step::begin(lease.index())"));
        assert!(round.contains("lanes::commit(&mut Committed).await?;"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_token_scoring_continuations_use_the_decode_link() {
        for position in [1, 127, 128, 8192] {
            assert_eq!(prefix_score_path(position, 1), probe::ScorePath::Decode);
            // One requested logit does not imply a one-token input chunk.
            for rows in [2, 64, 2752, 8192] {
                assert_eq!(prefix_score_path(position, rows), probe::ScorePath::Prefill);
            }
        }
        assert_eq!(prefix_score_path(0, 1), probe::ScorePath::Prefill,
            "the verifier requires an existing prefix");
        let source = include_str!("serve.rs");
        let scoring = source.split_once("let scored = probe::score(").unwrap().1
            .split_once("match scored {").unwrap().0;
        let decode = scoring.split_once("if prefix_score_path(placement.len, chunk.len())").unwrap().1
            .split_once("} else if rows > 1 {").unwrap().0;
        assert!(decode.contains("engine.verify_device("));
        assert!(!decode.contains("engine.prefill_device("));
    }

    #[test]
    fn dspark_skips_only_tails_that_cannot_run_the_selected_block() {
        use crate::shared::draft::length::DraftLength;

        // Three positions left allow one verified draft after the anchor
        // and final output. A longer peer forces the full five-row block.
        let length = DraftLength { draft_length: Some(4), ..Default::default() };
        let mut policy = DraftPolicy::new(length, 5, cuteafd_core::HeadScore::None);
        let depths = policy.plan(&[(1, 1), (2, 62)], 64);
        assert_eq!(depths, [1, 4]);
        assert_eq!(draft_rooms(depths, &[4093, 512], 5, 4096, 64, 0), (5, vec![0, 4]));
        // The same tail fits the narrow block exactly.
        assert_eq!(draft_rooms(vec![1], &[4093], 5, 4096, 64, 0), (3, vec![1]));
        // Rotation starts at the ineligible member. Both eligible requests
        // keep their positions, including the exact fit with a short grant.
        assert_eq!(draft_rooms(vec![4, 1, 2], &[512, 4092, 4091], 5, 4096, 10, 1),
            (5, vec![4, 0, 2]));
    }

    #[test]
    fn action_room_masks_use_runtime_width_capacity_and_skip_ineligible_requests() {
        let limits = [5; 16];
        assert_eq!(action_rooms(&limits, 0, 64, 0), [0; 16]);
        assert_eq!(action_rooms(&limits, 3, 64, 0), [3; 16]);
        assert_eq!(action_rooms(&limits, 5, 64, 0), [vec![5; 12], vec![0; 4]].concat());
        assert_eq!(action_rooms(&[0, 1, 0, 5, 2], 3, 6, 0), [0, 1, 0, 3, 0]);
        assert_eq!(action_rooms(&limits, 5, 4, 0), [0; 16]);
        let rotated = action_rooms(&limits, 5, 64, 4);
        assert!(rotated[..4].iter().all(|&room| room == 0));
        assert!(rotated[4..].iter().all(|&room| room == 5));
        for width in [1, 3, 5] {
            let rooms = action_rooms(&limits, width, 64, 0);
            assert!(rooms.iter().filter(|&&room| room > 0).count() * width <= 64);
        }
    }

    #[test]
    fn publish_leaves_graph_stats_to_request_time_and_keeps_reconciliation() {
        let source = include_str!("serve.rs");
        let publish = source.split_once("\nfn publish(").unwrap().1
            .split_once("\n/// Message starts").unwrap().0;
        let replace = publish.find("*stats = serde_json::json!").unwrap();
        assert!(!publish.contains("graph_capture_stats"),
            "graph inventory diagnostics belong to the shared request-time stats hook");
        let api = crate::shared::source_paths::read_shared_source("api.rs");
        assert!(api.contains("probe::graph_capture_stats"),
            "the shared stats endpoint retains graph inventory diagnostics");
        let guard = publish.find("if requests > 0 {").unwrap();
        let once = publish.find("static FIRST: std::sync::Once").unwrap();
        let first = publish.find("reconcile::capture(\"first_request\")").unwrap();
        assert!(guard < once && once < first && first < replace,
            "the once-guarded first request capture precedes the stats replacement");
    }

    #[test]
    fn model_id_from_snapshot_path() {
        let path = std::path::Path::new("/hub/models--deepseek-ai--DeepSeek-V4-Flash-0731/snapshots/abc");
        assert_eq!(super::model_id(path).as_deref(), Some("deepseek-ai/DeepSeek-V4-Flash-0731"));
    }
}

#[cfg(test)]
mod prefill_step_tests {
    use super::*;

    #[test]
    fn a_probed_prompt_reports_every_prefill_step_that_ran_it() {
        crate::test_support::check_reported_prefill_steps(|job, tokens, resume, plan, lease| {
            let mut placement = Placement::new(0, Vec::new());
            placement.len = resume;
            Prefill { job, constraint: None, tokens, resume, plan, chunks: 0, cancelled: false, placement,
                capacity: 0, lease, logits: None, first: None, prompt_row: None, started: Instant::now(), busy: 0.0,
                ticket: console::Ticket::new(0, 0, None) }
        }, |p| {
            p.placement.len = p.plan.chunks[p.chunks];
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
        let mut placement = Placement::new(id as usize, vec![0]);
        placement.len = 4;
        (
            Active {
                job,
                constraint,
                placement,
                capacity: 256,
                lease,
                next: 2,
                history: vec![2; 4],
                turn: None,
                decoder,
                generated: 0,
                draft_calls: 0,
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
    fn deepseek_v4_constrained_spec_matches_decode_bitwise_and_uses_vocab_eos_and_pre_truncation_telemetry() {
        // 1. Verify Compiler::with_vocab(..., vec![eos]) and pre-truncation shape.drafts wiring.
        let src = include_str!("serve.rs");
        let code = src.split("#[cfg(test)]").next().unwrap();
        assert!(!code.contains("constraints::Compiler::new("), "DeepSeek V4 must not hardcode Compiler::new EOS=1");
        assert!(code.contains("constraints::Compiler::with_vocab(") && code.contains("vec![eos]"));
        assert!(code.contains("shape.drafts = shaped_round.pre_truncation;"));

        // 2. Full greedy + sampled bitwise spec == decode C4 mixed matrix with non-1 EOS (eos = 15!).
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
                let mut drafts: Vec<Vec<u32>> = live.iter().map(|&i| {
                    if !drafts_on { return Vec::new(); }
                    let pos = active[i].placement.len;
                    match (i, round % 3) {
                        (0, 0) => vec![14, 7, 9, 11], // k = 0 grammar collapse
                        (0, _) => vec![5, 7, 9, 11][active[i].generated.min(4)..].to_vec(),
                        (1, _) if active[i].constraint.is_some() => vec![4, eos, 3, 2], // stop pre-exclusion
                        _ => (0..4).map(|k| ((i * 5 + (pos + k + 1) * 3) % VOCAB) as u32).collect(),
                    }
                }).collect();

                let shaped_round = if let Some(policy) = policy.as_mut() {
                    let reqs: Vec<_> = live.iter().map(|&i| (active[i].ticket.id(), active[i].job.max_tokens.saturating_sub(active[i].generated + 1))).collect();
                    let _ = policy.plan(&reqs, 10); // tight verify_rows budget
                    let mut props: Vec<_> = live.iter().zip(drafts.iter_mut()).map(|(&i, tokens)| Proposal {
                        id: active[i].ticket.id(), tokens, head: None, history: &active[i].history,
                        greedy: active[i].job.sampling.is_greedy(), constraint: active[i].constraint.as_ref(),
                    }).collect();
                    policy.shape(&mut props, 10)
                } else {
                    crate::shared::draft::history::ShapedRound::empty(live.len())
                };

                let sequences: Vec<Vec<u32>> = live.iter().zip(&drafts)
                    .map(|(&i, p)| std::iter::once(active[i].next).chain(p.iter().copied()).collect()).collect();
                if drafts_on && round == 0 {
                    assert!(shaped_round.pre_truncation[0].len() > sequences[0].len() - 1,
                        "pre_truncation must keep raw drafted length for tally.member");
                }

                let mut batch = crate::shared::token_io::TracedSelectBatch::new(true);
                for (&i, rows) in live.iter().zip(&sequences) {
                    let a = &active[i];
                    let stops = effective_stops(eos, &a.job.stop_token_ids);
                    let err = batch.push_sequence_isolated_with_stop(
                        a.job.sampling, a.constraint.as_ref(), rows, a.placement.len as u64 + 1,
                        VOCAB, &stops, a.generated, a.job.stop_policy(),
                    );
                    assert!(err.is_none(), "unexpected grammar error: {err:?}");
                }

                let mut row_idx = 0usize;
                let mut outcomes = Vec::new();
                for (&i, rows) in live.iter().zip(&sequences) {
                    let start = active[i].placement.len;
                    let mut done = false;
                    let mut censored = false;
                    for j in 0..rows.len() {
                        active[i].placement.len = start + j + 1;
                        let sel_row = &batch.batch.rows[row_idx + j];
                        let logits = row_logits(i, start + j + 1);
                        let selected = sel_row.sampling.select_token(&logits, sel_row.mask.as_deref(), sel_row.position)
                            .map(|t| crate::shared::token_io::Selected { token: t as u32, logprob: None });
                        let token = take(active[i].constraint.as_mut(), &selected);
                        let kept = token.as_ref().ok().copied();
                        done = token.and_then(|t| active[i].emit(t, eos)).unwrap();
                        censored = round_censored(done, false, j + 1, rows, kept);
                        if done || rows.get(j + 1) != kept.as_ref() { break; }
                    }
                    let committed = active[i].placement.len - start;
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
            assert_eq!(on, off, "deepseek_v4 C4 mixed constrained batch {label}: drafts ON != drafts OFF");
            assert_eq!(on[0].0, vec![5, 7, 9, 11, eos]);
            assert_eq!(on[0].1, InferenceFinishReason::Stop);
            assert_eq!(&on[1].0[..2], &[4, eos]);
            assert_eq!(on[1].0.len(), 10);
            assert_eq!(on[1].1, InferenceFinishReason::Length);
            assert!(!on[1].2);
        }
    }
}
