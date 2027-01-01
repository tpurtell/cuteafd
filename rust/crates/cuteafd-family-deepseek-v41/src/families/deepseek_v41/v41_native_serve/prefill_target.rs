//! Static prefill operations for the shared admission/continuation workflow.
use crate::families::deepseek_v41::v41_core_matrix::Step;
use super::*;
use crate::families::deepseek_v41::v41_backbone_cache::{CacheLease, CacheStage};
use crate::families::deepseek_v41::v41_block::EncoderSuffix;
use crate::shared::memory::device::DeviceOwner;
use crate::families::deepseek_v41::v41_requests::RequestBatch;
use crate::families::deepseek_v41::v41_target_pass::{DistributedTargetPass, VerificationTarget};
use speculative::DraftChain;
use std::cell::RefCell;
use crate::shared::prefill_share::{ChunkBudget, PrefillDriver, PrefillUnit};
use crate::shared::probe::{self, ProbeRef};
use std::ops::Range;
use std::time::Duration;

#[cfg(test)]
pub fn exercise_prefill<'a, P: PrefillTarget<'a>, C: DraftChain<'a>>(
    lib: &'a NativeLibrary, runtime: &tokio::runtime::Runtime, requests: &mut Requests<'a>,
    prefill: &mut PrefillSlots<'a, P>, lease: CacheLease, tokens: &[u32], chunk_rows: usize, waves: usize,
    draft: Option<&mut DraftRuntime<'_, 'a, C>>,
) -> Result<u32> {
    let (events, _receive) = mpsc::unbounded_channel();
    let job = NativeRequest { ignore_eos: false, min_tokens: 0, prefill_timing: None, image_groups: Vec::new(), prefix_cache_source: Default::default(), finish_detail: Default::default(), literal_spans: Vec::new(), prompt: String::new(), constraint: None, images: Vec::new(), media: Vec::new(), audio: Vec::new(), max_tokens: 16, sampling: Default::default(), stop_token_ids: Vec::new(), events, usage: None, probe: None };
    super::prefill(lib, runtime, requests, prefill, None, lease, tokens,
        super::PrefillShape { rows: chunk_rows, waves }, &job, draft, &mut || Ok(()), None)?.select(None)
}

/// [`exercise_prefill`] whose client disconnects at the first unit's begin
/// (its prefill hold drops the receiver): that call completes and drains, and
/// the prompt fails with [`super::ClientGone`] at the next call's boundary.
/// Returns that error; the slots must come back at rest, windows at rows from
/// 0 and slot 0 holding its link (C4, D1), with no link reset.
#[cfg(test)]
pub fn exercise_cancelled_prefill<'a, P: PrefillTarget<'a>, C: DraftChain<'a>>(
    lib: &'a NativeLibrary, runtime: &tokio::runtime::Runtime, requests: &mut Requests<'a>,
    prefill: &mut PrefillSlots<'a, P>, lease: CacheLease, tokens: &[u32], chunk_rows: usize, waves: usize,
) -> anyhow::Error {
    let (events, receive) = mpsc::unbounded_channel();
    let job = NativeRequest { ignore_eos: false, min_tokens: 0, prefill_timing: None, image_groups: Vec::new(), prefix_cache_source: Default::default(), finish_detail: Default::default(), literal_spans: Vec::new(), prompt: String::new(), constraint: None, images: Vec::new(), media: Vec::new(), audio: Vec::new(), max_tokens: 16, sampling: Default::default(), stop_token_ids: Vec::new(), events, usage: None, probe: None };
    let mut receive = Some(receive);
    match super::prefill::<P, C>(lib, runtime, requests, prefill, None, lease, tokens,
        super::PrefillShape { rows: chunk_rows, waves }, &job, None,
        &mut || { receive.take(); Ok(()) }, None) {
        Ok(_) => anyhow::anyhow!("cancelled prefill unexpectedly finished"),
        Err(error) => error,
    }
}

/// Only request-owned state survives a unit; both execution lanes are drained.
pub struct V41Prefill<S> {
    state: PrefillState<S>,
}

enum PrefillState<S> {
    Start,
    Encoder { suffix: S, next: usize, replay_end: usize, streamed: bool },
    Continuation { next: usize },
    Done,
}

impl<S> V41Prefill<S> {
    pub fn new() -> Self { Self { state: PrefillState::Start } }
    /// No call ran yet (packing and scoring take only such prompts).
    pub fn at_start(&self) -> bool { matches!(self.state, PrefillState::Start) }
}

/// The decode share's chunk: one call, the indivisible unit `prompt_units`
/// cuts (see [`V41PrefillTimes::encoder_unit`]).
pub const ONE_CALL: ChunkBudget = ChunkBudget { target: Some(Duration::ZERO), row_cap: 0 };

/// The row spans of the calls a cold prompt of `tokens` prefills in from
/// `cached`, one [`ONE_CALL`] unit at a time: the encoder's calls, then the
/// decoder replay (`tokens..tokens`).
#[cfg(test)]
pub fn one_call_spans(tokens: usize, cached: usize, chunk_rows: usize, waves: usize) -> Vec<Range<usize>> {
    let times = V41PrefillTimes::default();
    let streamed = (tokens - cached).div_ceil(chunk_rows) > 1;
    let mut next = cached;
    let mut spans = Vec::new();
    loop {
        match times.encoder_unit(tokens, chunk_rows, waves, next, cached, streamed, ONE_CALL) {
            V41Unit::DecoderReplay => { spans.push(tokens..tokens); return spans; }
            V41Unit::ReplayChunk(range) | V41Unit::Single(range) => { next = range.end; spans.push(range); }
            V41Unit::Stream(units) => {
                let span = units[0].start..units.last().unwrap().end;
                next = span.end;
                spans.push(span);
            }
            V41Unit::Continuation(_) => unreachable!("cold prompts encode"),
        }
    }
}

#[derive(Debug)]
pub enum V41Unit {
    ReplayChunk(Range<usize>),
    Single(Range<usize>),
    Stream(Vec<Range<usize>>),
    DecoderReplay,
    Continuation(Range<usize>),
}

impl V41Unit {
    const DECODER_REPLAY_KIND: usize = 3;

    fn uses_encoder_staging(&self) -> bool {
        matches!(self, Self::ReplayChunk(_) | Self::Single(_) | Self::Stream(_))
    }

    fn kind(&self) -> usize {
        match self {
            Self::ReplayChunk(_) => 0,
            Self::Single(_) => 1,
            Self::Stream(_) => 2,
            Self::DecoderReplay => Self::DECODER_REPLAY_KIND,
            Self::Continuation(_) => 4,
        }
    }
}

/// Runs `rows` as prefill steps of at most `step` rows and reports each to `probe` once it ran. A
/// client that left is answered before a step: the last one committed and drained.
pub(super) fn run_steps(probe: &ProbeRef, closed: impl Fn() -> bool, rows: Range<usize>, step: usize,
    mut run: impl FnMut(Range<usize>) -> Result<()>) -> Result<()> {
    for start in rows.clone().step_by(step) {
        ensure!(!closed(), super::ClientGone);
        let range = start..rows.end.min(start + step);
        run(range.clone())?;
        probe::prefill_step(probe, range.len());
    }
    Ok(())
}

fn decoder_replay_rows(tokens: usize) -> usize {
    tokens.min(128)
}

/// Whether `rows` uncached prompt rows run as streamed units on the shared
/// executor (more than one unit).
fn streams_encoder(rows: usize, chunk_rows: usize) -> bool {
    rows.div_ceil(chunk_rows.max(1)) > 1
}

/// Whether a finishing encoder unit runs its `DecoderReplay` inline in the same
/// `PrefillQueue` turn instead of rotating back for a second turn.
///
/// Every encoder unit reaching `tokens` (`Single`, a 0-new-token `ReplayChunk`,
/// or `Stream`'s final call) has already committed and drained all encoder rows
/// and populated the retained suffix. Running the <=128-row decoder replay
/// inline eliminates a full `PrefillQueue` rotation (+3.4–5.4 s TTFT behind
/// large queued cold prefills for ~74 ms of replay work), frees the suffix
/// arena immediately, and matches every other family's final-chunk semantics.
pub fn encoder_finalizes_inline(work: &V41Unit, tokens: usize) -> bool {
    match work {
        V41Unit::Single(range) | V41Unit::ReplayChunk(range) => range.end == tokens,
        V41Unit::Stream(ranges) => ranges.last().is_some_and(|range| range.end == tokens),
        V41Unit::DecoderReplay | V41Unit::Continuation(_) => false,
    }
}

fn unit_finalizes(work: &V41Unit, tokens: usize) -> bool {
    match work {
        V41Unit::DecoderReplay => true,
        V41Unit::Continuation(range) => range.end == tokens,
        _ => encoder_finalizes_inline(work, tokens),
    }
}

/// Initial cache state observed when a prompt leaves `PrefillState::Start`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct StartPlan {
    cached: usize,
    stage: CacheStage,
    history_end: usize,
}

fn plan_v41_unit<S>(
    cursor: &V41Prefill<S>,
    tokens: usize,
    chunk_rows: usize,
    waves: usize,
    times: &V41PrefillTimes,
    budget: ChunkBudget,
    start: impl FnOnce() -> Result<StartPlan>,
) -> Result<PrefillUnit<V41Unit>> {
    ensure!(chunk_rows > 0, "prefill chunk rows must be positive");
    let continuation = |next: usize| {
        let whole = budget.target.is_none() && budget.row_cap == usize::MAX;
        V41Unit::Continuation(next..if whole { tokens } else { (next + chunk_rows).min(tokens) })
    };
    let work = match &cursor.state {
        PrefillState::Start => {
            let StartPlan { cached, stage, history_end } = start()?;
            if cached > 0 && stage == CacheStage::Full {
                continuation(cached)
            } else {
                let next = if stage == CacheStage::EncoderReplay { history_end } else { cached };
                let streamed = streams_encoder(tokens.saturating_sub(cached), chunk_rows);
                times.encoder_unit(tokens, chunk_rows, waves, next, cached, streamed, budget)
            }
        }
        PrefillState::Encoder { next, replay_end, streamed, .. } =>
            times.encoder_unit(tokens, chunk_rows, waves, *next, *replay_end, *streamed, budget),
        PrefillState::Continuation { next } => continuation(*next),
        PrefillState::Done => anyhow::bail!("prefill already finished"),
    };
    let rows = match &work {
        V41Unit::ReplayChunk(range) | V41Unit::Single(range) | V41Unit::Continuation(range) => range.len(),
        V41Unit::Stream(chunks) => chunks.iter().map(|range| range.len()).sum(),
        V41Unit::DecoderReplay => decoder_replay_rows(tokens),
    };
    let inline_replay = encoder_finalizes_inline(&work, tokens);
    let finalizes = unit_finalizes(&work, tokens);
    let estimate = times.estimate(work.kind(), rows)
        + if inline_replay {
            times.estimate(V41Unit::DECODER_REPLAY_KIND, decoder_replay_rows(tokens))
        } else {
            Duration::ZERO
        };
    Ok(PrefillUnit { work, rows, estimate, finalizes })
}

/// Split encoder/replay durations recorded when an encoder unit runs
/// `DecoderReplay` inline, so [`V41PrefillTimes::observe_unit`] updates the
/// encoder kind and kind 3 (`DecoderReplay`) independently.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct InlineReplayTiming {
    encoder_took: Duration,
    replay_rows: usize,
    replay_took: Duration,
}

/// Execution hooks for [`execute_v41_unit`], implemented by [`V41PrefillStep`]
/// for serving and by CPU queue tests to drive the exact same state machine.
trait V41Executor {
    type Suffix;
    type Output;
    fn tokens_len(&self) -> usize;
    fn probe(&self) -> &ProbeRef;
    fn initialize(&mut self, cursor: &mut V41Prefill<Self::Suffix>) -> Result<()>;
    fn before_unit(&mut self, unit: &V41Unit) -> Result<()>;
    fn run_encoder_part(&mut self, range: &Range<usize>, replay_chunk: bool, suffix: &mut Self::Suffix) -> Result<()>;
    fn run_encoder_stream(&mut self, ranges: &[Range<usize>], suffix: &mut Self::Suffix) -> Result<()>;
    fn run_decoder_replay(&mut self, suffix: &Self::Suffix) -> Result<Self::Output>;
    fn run_continuation(&mut self, range: &Range<usize>) -> Result<Self::Output>;
    fn offer_turn(&mut self) -> Result<()> { Ok(()) }
    fn tick_inline_replay(&mut self) {}
    fn measure<T>(&mut self, f: impl FnOnce(&mut Self) -> Result<T>) -> Result<(T, Duration)> {
        let started = Instant::now();
        let output = f(self)?;
        Ok((output, started.elapsed()))
    }
}

fn execute_v41_unit<E: V41Executor>(
    exec: &mut E,
    cursor: &mut V41Prefill<E::Suffix>,
    unit: &PrefillUnit<V41Unit>,
) -> Result<(Option<E::Output>, Option<InlineReplayTiming>)> {
    let (finished, encoder_took) = exec.measure(|exec| {
        exec.initialize(cursor)?;
        exec.before_unit(&unit.work)?;
        let tokens = exec.tokens_len();
        match (&unit.work, &mut cursor.state) {
            (V41Unit::ReplayChunk(range) | V41Unit::Single(range), PrefillState::Encoder { suffix, next, .. }) => {
                let replay = matches!(unit.work, V41Unit::ReplayChunk(_));
                exec.run_encoder_part(range, replay, suffix)?;
                // A replay repeats restored rows: no step of the prompt.
                if !replay { probe::prefill_step(exec.probe(), range.len()); }
                *next = range.end;
                Ok(None)
            }
            (V41Unit::Stream(ranges), PrefillState::Encoder { suffix, next, .. }) => {
                let span = ranges.first().context("empty encoder units")?.start
                    ..ranges.last().context("empty encoder units")?.end;
                exec.run_encoder_stream(ranges, suffix)?;
                *next = span.end;
                Ok(None)
            }
            (V41Unit::DecoderReplay, PrefillState::Encoder { .. }) => {
                exec.offer_turn()?;
                let PrefillState::Encoder { suffix, .. } = std::mem::replace(&mut cursor.state, PrefillState::Done) else {
                    unreachable!();
                };
                Ok(Some(exec.run_decoder_replay(&suffix)?))
            }
            (V41Unit::Continuation(range), PrefillState::Continuation { next }) => {
                let scores = exec.run_continuation(range)?;
                *next = range.end;
                if range.end == tokens {
                    cursor.state = PrefillState::Done;
                    return Ok(Some(scores));
                }
                Ok(None)
            }
            _ => anyhow::bail!("prefill unit does not match cursor"),
        }
    })?;
    if let Some(scores) = finished {
        return Ok((Some(scores), None));
    }
    let tokens = exec.tokens_len();
    if matches!(cursor.state, PrefillState::Encoder { next, .. } if next == tokens) {
        let PrefillState::Encoder { suffix, .. } = std::mem::replace(&mut cursor.state, PrefillState::Done) else {
            unreachable!();
        };
        if encoder_finalizes_inline(&unit.work, tokens) {
            exec.offer_turn()?;
            exec.tick_inline_replay();
            let (scores, replay_took) = exec.measure(|exec| exec.run_decoder_replay(&suffix))?;
            return Ok((
                Some(scores),
                Some(InlineReplayTiming {
                    encoder_took,
                    replay_rows: decoder_replay_rows(tokens),
                    replay_took,
                }),
            ));
        }
        anyhow::bail!(
            "encoder reached prompt end ({tokens} tokens) for unit {:?} that does not finalize inline",
            unit.work,
        );
    }
    Ok((None, None))
}

/// Critical-path microseconds per row, retained across requests by the scheduler.
#[derive(Default)]
pub struct V41PrefillTimes {
    us_per_row: [Option<f64>; 5],
}

/// One stream call's units: the shared cut for page-aligned unit widths;
/// test geometries below a page (2-RTX fixture: 3 and 16 rows) keep plain
/// `chunk_rows` units, as `V41PrefillTimes::encoder_unit` streams them.
/// The prefill units the encoder runs a prompt in from `start`, as the
/// stream path cuts them: an encoder-prefix replay (`start..replay_end`, at
/// least one 128-token window, extended before images) first, then calls of `waves` units of
/// `chunk_rows` from its end, each call cut by [`stream_units`]; units run
/// `waves` deep in pipeline order.
pub(super) fn prompt_units(start: usize, replay_end: usize, tokens: usize, chunk_rows: usize, waves: usize)
    -> Result<cuteafd_loader_io::TableUnitPlan> {
    let call_rows = (waves * chunk_rows).max(1);
    let (mut ends, mut calls) = (Vec::new(), Vec::new());
    let mut at = replay_end.clamp(start, tokens);
    for end in (start..at).step_by(chunk_rows.max(1)).map(|s| (s + chunk_rows.max(1)).min(at)) {
        calls.push(ends.len()); ends.push(end as u64);
    }
    while at < tokens {
        let rows = (tokens - at).min(call_rows);
        calls.push(ends.len());
        ends.extend(stream_units(rows, chunk_rows.max(1), waves.max(1))?.iter().map(|unit| (at + unit.end) as u64));
        at += rows;
    }
    Ok(cuteafd_loader_io::TableUnitPlan { ends, depth: waves.max(1), calls })
}

fn stream_units(rows: usize, chunk_rows: usize, waves: usize) -> Result<Vec<std::ops::Range<usize>>> {
    if chunk_rows % 64 != 0 {
        ensure!(rows > 0 && chunk_rows > 0, "empty prefill stream units");
        return Ok((0..rows).step_by(chunk_rows).map(|first| first..rows.min(first + chunk_rows)).collect());
    }
    crate::shared::prefill_pipeline::prefill_units(rows, chunk_rows, waves,
        cuteafd_core::coordinator_programs::V41_LIVE_MIN_ROWS as usize)
}

impl V41PrefillTimes {
    /// The encoder's next unit from `next`. [`ChunkBudget::WHOLE`] streams
    /// the rest of the prompt; any other budget runs exactly one call (one
    /// replay window, one single unit, or one stream call of `waves` units of
    /// `chunk_rows`), the indivisible boundary `prompt_units` cuts at: a
    /// call's units are cut from its rows, so a smaller split would move them.
    fn encoder_unit(&self, tokens: usize, chunk_rows: usize, waves: usize, next: usize,
        replay_end: usize, streamed: bool, budget: ChunkBudget) -> V41Unit {
        if next < replay_end {
            return V41Unit::ReplayChunk(next..(next + chunk_rows).min(replay_end));
        }
        if next == tokens { return V41Unit::DecoderReplay; }
        let end = (next + chunk_rows).min(tokens);
        if !streamed { return V41Unit::Single(next..end); }
        let whole = budget.target.is_none() && budget.row_cap == usize::MAX;
        let span = if whole { tokens - next } else { (tokens - next).min((waves * chunk_rows).max(1)) };
        if waves > 1 && chunk_rows % 64 == 0 {
            // The shared cut: full units of the configured (captured) width and one tail.
            if let Ok(units) = stream_units(span, chunk_rows, waves) {
                return V41Unit::Stream(units.into_iter().map(|unit| next + unit.start..next + unit.end).collect());
            }
        }
        V41Unit::Stream((next..next + span).step_by(chunk_rows.max(1))
            .map(|start| start..(start + chunk_rows).min(next + span)).collect())
    }

    fn estimate(&self, kind: usize, rows: usize) -> Duration {
        // Stream samples use wall time across both lanes, not their summed execution times.
        Duration::from_secs_f64(self.us_per_row[kind].unwrap_or(100.0) * rows as f64 / 1_000_000.0)
    }

    fn observe(&mut self, kind: usize, rows: usize, took: Duration) {
        if rows == 0 { return; }
        let sample = took.as_secs_f64() * 1_000_000.0 / rows as f64;
        let previous = self.us_per_row[kind];
        self.us_per_row[kind] = Some(previous.map_or(sample, |old| old * 0.8 + sample * 0.2));
    }

    fn observe_unit(
        &mut self,
        unit: &PrefillUnit<V41Unit>,
        took: Duration,
        inline_replay: Option<InlineReplayTiming>,
    ) {
        if let Some(inline) = inline_replay {
            self.observe(unit.work.kind(), unit.rows, inline.encoder_took);
            self.observe(V41Unit::DECODER_REPLAY_KIND, inline.replay_rows, inline.replay_took);
        } else {
            self.observe(unit.work.kind(), unit.rows, took);
        }
    }
}

/// Per-call borrows; the cursor and timing estimates outlive this step.
pub struct V41PrefillStep<'s, 'w, 'a, P: PrefillTarget<'a>, C: DraftChain<'a>> {
    pub lib: &'a NativeLibrary,
    pub runtime: &'s tokio::runtime::Runtime,
    pub requests: &'s mut Requests<'a>,
    pub lease: CacheLease,
    pub tokens: &'s [u32],
    pub chunk_rows: usize,
    /// Units in flight on the shared executor.
    pub waves: usize,
    /// The prefill slots: slot 0 (with the prefill link) runs non-unit work.
    pub prefill: &'s mut PrefillSlots<'a, P>,
    pub job: &'s NativeRequest,
    pub draft: Option<&'s mut DraftRuntime<'w, 'a, C>>,
    pub hold: &'s mut dyn FnMut() -> Result<()>,
    pub times: &'s mut V41PrefillTimes,
    /// Other prompts' calls run between this prompt's (decode share): their
    /// held encoder prefetch waves are cancelled before this prompt's calls.
    pub interleaved: bool,
    /// Split encoder/replay durations from the most recent inline-finalizing unit.
    pub(super) last_inline_replay: Option<InlineReplayTiming>,
    /// Optional paired-RTX turn offered at drained chunk boundaries.
    pub turn: Option<&'s crate::shared::gpu_turn::SchedulerMedia<'s>>,
}

/// Encoder prefetch waves cancelled because another prompt's call came next
/// (decode share > 0 only; exported in the serving stats).
pub static PREFETCH_WAVES_CANCELLED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

impl<'a, P: PrefillTarget<'a>, C: DraftChain<'a>> V41PrefillStep<'_, '_, 'a, P, C> {
    fn initialize(&mut self, cursor: &mut V41Prefill<P::Suffix>) -> Result<()> {
        if !matches!(cursor.state, PrefillState::Start) { return Ok(()); }
        // The whole uncached prompt is known: read its Engram rows into the row
        // caches ahead of the gathers. A failure only leaves rows to load on demand.
        let (tokens, chunk_rows, waves) = (self.tokens.len(), self.chunk_rows, self.waves);
        let replay_end = self.requests.cache().committed_end(self.lease)? as usize;
        if let Err(error) = self.requests.start_lookahead(self.lease, self.tokens,
            |start| prompt_units(start, replay_end, tokens, chunk_rows, waves)) {
            tracing::warn!(%error, "Engram look-ahead not started; rows load on demand");
        }
        self.requests.lookahead_running(self.lease);
        let end = self.tokens.len() as u64;
        let cached = self.requests.cache().committed_end(self.lease)? as usize;
        let stage = self.requests.cache().stage(self.lease)?;
        if cached > 0 && stage == CacheStage::Full {
            cursor.state = PrefillState::Continuation { next: cached };
            return Ok(());
        }
        let suffix = self.prefill.prompt_suffix(end)?;
        let next = if stage == CacheStage::EncoderReplay {
            let start = self.requests.cache().history_end(self.lease)? as usize;
            // Images can extend replay beyond 128 rows; the family already rounded its start.
            ensure!(start < cached, "invalid encoder replay extent");
            start
        } else {
            if stage == CacheStage::Full { self.requests.begin_encoder(self.lease, end)?; }
            cached
        };
        cursor.state = PrefillState::Encoder { suffix, next, replay_end: cached,
            streamed: streams_encoder(self.tokens.len().saturating_sub(cached), self.chunk_rows) };
        Ok(())
    }
}

impl<'a, P: PrefillTarget<'a>, C: DraftChain<'a>> PrefillDriver for V41PrefillStep<'_, '_, 'a, P, C> {
    type Cursor = V41Prefill<P::Suffix>;
    type Unit = V41Unit;
    type Output = RetainedScores;

    fn plan(&self, cursor: &Self::Cursor, budget: ChunkBudget) -> Result<PrefillUnit<V41Unit>> {
        plan_v41_unit(cursor, self.tokens.len(), self.chunk_rows, self.waves, self.times, budget, || {
            let cached = self.requests.cache().committed_end(self.lease)? as usize;
            let stage = self.requests.cache().stage(self.lease)?;
            let history_end = if stage == CacheStage::EncoderReplay {
                self.requests.cache().history_end(self.lease)? as usize
            } else {
                cached
            };
            Ok(StartPlan { cached, stage, history_end })
        })
    }

    fn execute(&mut self, cursor: &mut Self::Cursor, unit: &PrefillUnit<V41Unit>) -> Result<Option<RetainedScores>> {
        self.last_inline_replay = None;
        // Prefill-slot graphs are proven by events on the streams they launch
        // on, like lane cycles (lane 0's clocks); prefill runs between lane sets.
        let scope = crate::shared::decode_graph::device::PrefillScope::open(self.lib, |f| {
            for (pass, _) in &mut self.prefill.slots { pass.visit_graph_banks(f)?; }
            if let Some(draft) = self.draft.as_deref_mut() { draft.visit_graph_banks(f)?; }
            Ok(())
        })?;
        let result = (|| self.execute_unit(cursor, unit))();
        let result = match result {
            Ok(output) => scope.close().map(|()| output),
            Err(error) => { drop(scope); Err(error) }
        };
        let measured = unsafe { // SAFETY: V4.1 graph owners borrow persistent engine storage only.
            crate::shared::decode_graph::device::observe_completed(self.lib, |f| {
            for (pass, _) in &mut self.prefill.slots { pass.visit_graph_banks(f)?; }
            if let Some(draft) = self.draft.as_deref_mut() { draft.visit_graph_banks(f)?; }
            Ok(())
        }) };
        let result = result.and_then(|output| measured.map(|()| output));
        if result.is_err() {
            self.last_inline_replay = None;
        }
        result
    }

    fn observe(&mut self, unit: &PrefillUnit<V41Unit>, took: Duration) {
        self.times.observe_unit(unit, took, self.last_inline_replay.take());
    }

    fn abort_and_drain(&mut self, _cursor: &mut Self::Cursor) -> Result<()> {
        self.last_inline_replay = None;
        // Batch failures discard locally; stream/commit helpers settle their lanes.
        unsafe { // SAFETY: V4.1 graph owners borrow persistent engine storage only.
            crate::shared::decode_graph::device::observe_completed(self.lib, |f| {
            for (pass, _) in &mut self.prefill.slots { pass.visit_graph_banks(f)?; }
            if let Some(draft) = self.draft.as_deref_mut() { draft.visit_graph_banks(f)?; }
            Ok(())
        }) }
    }
}

impl<'a, P: PrefillTarget<'a>, C: DraftChain<'a>> V41PrefillStep<'_, '_, 'a, P, C> {
    fn execute_unit(&mut self, cursor: &mut V41Prefill<P::Suffix>, unit: &PrefillUnit<V41Unit>) -> Result<Option<RetainedScores>> {
        self.last_inline_replay = None;
        crate::families::deepseek_v41::graph_policy::cycle(
            crate::shared::decode_graph::device::Cycle::Prefill, |f| {
                for (pass, _) in &mut self.prefill.slots { pass.visit_graph_banks(f)?; }
                Ok(())
            })?;
        super::scheduler::stall::tick();
        let (output, inline_replay) = execute_v41_unit(self, cursor, unit)?;
        self.last_inline_replay = inline_replay;
        Ok(output)
    }

    /// The `DecoderReplay` body, shared by the standalone `DecoderReplay` arm
    /// and the inline path taken whenever an encoder unit reaches the prompt's
    /// end: every encoder unit has committed and drained.
    fn run_decoder_replay(&mut self, suffix: &P::Suffix) -> Result<RetainedScores> {
        use crate::families::deepseek_v41::v41_backbone_cache::CacheWork;
        // Every encoder unit committed: a drained boundary.
        ensure!(!self.job.events.is_closed(), super::ClientGone);
        let start = self.requests.begin_decoder_replay(self.lease)?;
        let rows = (self.tokens.len() as u64 - start) as u32;
        let mut batch = self.requests.prepare_replay(&[CacheWork { lease: self.lease, tokens: rows, kind: ExpertV2SourceKind::Prefill }])?;
        let started = Instant::now();
        let (pass, transport) = self.prefill.slot0();
        let result = (|| -> Result<RetainedScores> {
            // SAFETY: all encoder rows committed and the retained suffix matches this replay.
            let bytes = self.runtime.block_on(unsafe { pass.prefill_logits(self.lib, self.requests,
                &mut batch, transport, &[rows as usize - 1], Some(suffix)) })?;
            let scores = RetainedScores::new(scores::VOCAB, bytes)?;
            self.runtime.block_on(pass.commit_step(self.requests, &mut batch, self.draft.as_deref_mut(), &[rows], Step::Prefill))?;
            Ok(scores)
        })();
        let result = super::scheduler::finish_pass(self.lib, result, || pass.discard(&mut batch));
        console::Prefill::done(console::PrefillKind::Replay, 0, 0, 1, rows as usize, started);
        tracing::debug!(target: "cuteafd::timing", rows, total_us=started.elapsed().as_micros() as u64, "target decoder replay");
        let scores = result?;
        // Committed: a client that left during the replay is answered
        // here, at a drained boundary, rather than admitted.
        ensure!(!self.job.events.is_closed(), super::ClientGone);
        Ok(scores)
    }
}

impl<'a, P: PrefillTarget<'a>, C: DraftChain<'a>> V41Executor for V41PrefillStep<'_, '_, 'a, P, C> {
    type Suffix = P::Suffix;
    type Output = RetainedScores;

    fn tokens_len(&self) -> usize { self.tokens.len() }

    fn probe(&self) -> &ProbeRef { &self.job.probe }

    fn initialize(&mut self, cursor: &mut V41Prefill<P::Suffix>) -> Result<()> {
        V41PrefillStep::initialize(self, cursor)
    }

    fn before_unit(&mut self, unit: &V41Unit) -> Result<()> {
        if self.interleaved && unit.uses_encoder_staging() {
            // Another prompt's held prefetch waves would hold the pinned prefill
            // staging this call's units gather into.
            let cancelled = self.requests.cancel_foreign_prefetch(self.lease);
            PREFETCH_WAVES_CANCELLED.fetch_add(cancelled as u64, std::sync::atomic::Ordering::Relaxed);
        }
        Ok(())
    }

    fn run_encoder_part(&mut self, range: &Range<usize>, replay_chunk: bool, suffix: &mut P::Suffix) -> Result<()> {
        let chunk = &self.tokens[range.clone()];
        // Every earlier unit committed: a drained boundary.
        ensure!(!self.job.events.is_closed(), super::ClientGone);
        self.offer_turn()?;
        ensure!(!self.job.events.is_closed(), super::ClientGone);
        prefill_hold(self.hold);
        let mut batch = self.requests.prepare(&[RequestTokens { lease: self.lease, tokens: chunk,
            image_mask: None, kind: ExpertV2SourceKind::Prefill }])?;
        let started = Instant::now();
        let (pass, transport) = self.prefill.slot0();
        let result = (|| -> Result<()> {
            // SAFETY: the live request owns the batch/suffix until execution and commit drain.
            self.runtime.block_on(unsafe { pass.encoder_part(self.requests, &mut batch, transport, suffix) })?;
            // A client that left during the pass is answered at the next
            // unit's boundary, after this commit.
            self.runtime.block_on(pass.commit_step::<C>(self.requests, &mut batch, None, &[chunk.len() as u32], Step::Prefill))
        })();
        let result = super::scheduler::finish_pass(self.lib, result, || pass.discard(&mut batch));
        result?;
        let kind = if replay_chunk { console::PrefillKind::Replay } else { console::PrefillKind::Single };
        console::totals::prefill(chunk.len());
        console::Prefill::done(kind, 0, 0, 1, chunk.len(), started);
        tracing::debug!(target: "cuteafd::timing", rows=chunk.len(), total_us=started.elapsed().as_micros() as u64, "target encoder step");
        Ok(())
    }

    fn run_encoder_stream(&mut self, ranges: &[Range<usize>], suffix: &mut P::Suffix) -> Result<()> {
        let span = ranges.first().context("empty encoder units")?.start..ranges.last().context("empty encoder units")?.end;
        let started = Instant::now();
        let hold = RefCell::new(&mut *self.hold);
        let before_unit = || -> Result<()> { prefill_hold(&mut *hold.borrow_mut()); Ok(()) };
        // Slot 0 lends the prefill link to the span's calls; every
        // slot's waves go out on it. Nothing fallible runs between the
        // take and the loop, and every error inside the loop lands in
        // `result`, so the link returns on every exit (D1).
        let mut link = P::take_link(&mut self.prefill.slots[0].1)?;
        let (waves, job, turn) = (self.waves, self.job, self.turn);
        // One step per call and window cycle: `waves` units of `chunk_rows` rows.
        // Between calls every unit of the last one landed its waves, committed
        // and drained: a drained boundary. A client that leaves inside a call is
        // not observed until the call completes, so a disconnect never drops a
        // wave unlanded (which would force a reset of every expert lane).
        let result = run_steps(&job.probe, || job.events.is_closed(), span.clone(), waves * self.chunk_rows, |call| {
            if let Some(turn) = turn { turn.offer(|| Ok(()))?; }
            ensure!(!job.events.is_closed(), super::ClientGone);
            let (at, rows) = (call.start, call.len());
            ensure!(waves <= self.prefill.slots.len(), "{waves} prefill waves exceed the {} slots",
                self.prefill.slots.len());
            let unit_rows = stream_units(rows, self.chunk_rows, waves)?;
            let chunks: Vec<_> = unit_rows.iter().map(|range| &self.tokens[at + range.start..at + range.end]).collect();
            // The next call's first units, cut as that call will cut them
            // (it may run in a later round: its span is the prompt's rest).
            let ahead: Vec<&[u32]> = lookahead(at + rows..self.tokens.len(), self.chunk_rows, waves)?
                .into_iter().map(|range| &self.tokens[range]).collect();
            let mut slots: Vec<(&mut P, &mut P::Transport)> = self.prefill.slots.iter_mut()
                .map(|(pass, transport)| (pass, transport)).collect();
            slots.truncate(waves);
            // SAFETY: every slot's pass and the link retain the request
            // and suffix through drained completion or cancellation.
            self.runtime.block_on(unsafe { P::encoder_units(slots, &mut link, self.requests,
                self.lease, &chunks, suffix, &ahead, &before_unit) })?;
            tracing::debug!(target: "cuteafd::timing", rows, units=chunks.len(), waves,
                total_us=started.elapsed().as_micros() as u64, "target encoder units");
            Ok(())
        });
        P::restore_link(&mut self.prefill.slots[0].1, link)?;
        result
    }

    fn run_decoder_replay(&mut self, suffix: &P::Suffix) -> Result<RetainedScores> {
        V41PrefillStep::run_decoder_replay(self, suffix)
    }

    fn run_continuation(&mut self, range: &Range<usize>) -> Result<RetainedScores> {
        let (pass, transport) = self.prefill.slot0();
        super::prefill_continuation(self.lib, self.runtime, pass, self.requests,
            transport, self.lease, &self.tokens[range.clone()], self.chunk_rows, self.job,
            self.draft.as_deref_mut(), self.hold, self.turn)
    }

    fn offer_turn(&mut self) -> Result<()> {
        if let Some(turn) = self.turn {
            turn.offer(|| Ok(()))?;
        }
        Ok(())
    }

    fn tick_inline_replay(&mut self) {
        super::scheduler::stall::tick();
    }
}

/// The prefill slots (PLAN "Prefill contract"), apart from the decode lanes:
/// `slots` passes on one shared storage set per GPU (row planes at the
/// reserve, scratch at the unit cap), each slot's FFN owner beside it. Slot
/// 0's FFN owner holds the one prefill link, whose return slots hold the
/// in-flight units' waves; slot 0 also runs every non-unit prefill step
/// (replay, continuation, scoring, cold steps) at rows from 0.
pub struct PrefillSlots<'a, P: PrefillTarget<'a>> {
    pub slots: Vec<(P, P::Transport)>,
    pub packed_suffix: P::Suffix,
    /// One prompt suffix arena per request slot, allocated at startup and
    /// charged with the slots (`owners::encoder_suffix_bytes`): every prompt
    /// mid-encoder holds one until its decoder replay.
    pub prompt_suffixes: Vec<P::Suffix>,
}
impl<'a, P: PrefillTarget<'a>> PrefillSlots<'a, P> {
    pub fn slot0(&mut self) -> (&mut P, &mut P::Transport) {
        let (pass, transport) = &mut self.slots[0];
        (pass, transport)
    }
    /// Bind a prompt ending at `end` to a free startup suffix arena.
    fn prompt_suffix(&self, end: u64) -> Result<P::Suffix> {
        let free = self.prompt_suffixes.iter().find(|storage| !P::suffix_in_use(storage))
            .context("every encoder suffix arena is held (more prompts mid-encoder than request slots)")?;
        P::bind_suffix(free, end)
    }
}

impl<'a, P: PrefillTarget<'a>> Drop for PrefillSlots<'a, P> {
    fn drop(&mut self) {
        // Retire every prefill Spark link (destroying its QPs and dma-buf
        // request-plane registrations) before any slot's pass drops its shared
        // `BackboneRouterStorage`.
        for (_, transport) in &mut self.slots {
            P::retire_link(transport);
        }
    }
}

pub trait PrefillTarget<'a>: VerificationTarget<'a> + Sized {
    fn visit_graph_banks(&mut self, f: &mut crate::shared::decode_graph::device::GraphVisitor<'_>) -> Result<()>;
    type Suffix;
    /// The one prefill transport (PLAN "Prefill contract"): its return slots
    /// hold the in-flight units' waves. Slot 0's FFN owner holds it, and lends
    /// an empty one when no Spark serves.
    type PrefillLink;
    fn take_link(transport: &mut Self::Transport) -> Result<Self::PrefillLink>;
    fn restore_link(transport: &mut Self::Transport, link: Self::PrefillLink) -> Result<()>;
    /// Drains `transport` and drops its Spark link before any slot pass frees
    /// router storage registered for in-place prefill sends.
    fn retire_link(transport: &mut Self::Transport);
    fn new_packed_storage(&self, lib: &'a NativeLibrary, unit: usize, concurrency: usize) -> Result<Self::Suffix>;
    fn new_packed_suffix(storage: &Self::Suffix,
        segments: &[crate::shared::prefill_packing::Segment]) -> Result<Self::Suffix>;
    /// # Safety
    /// Member leases, passes and packed suffix remain exclusive until all waves drain.
    async unsafe fn packed_encoder_unit(slots: Vec<(&mut Self, &mut Self::Transport)>,
        prefill: &mut Self::PrefillLink, requests: &mut Requests<'a>,
        members: &[(CacheLease, &[u32])], suffix: &mut Self::Suffix) -> Result<()>;
    #[cfg(test)]
    fn new_suffix(&self, lib: &'a NativeLibrary, end: u64) -> Result<Self::Suffix>;
    /// One prompt's suffix arena on the encoder GPU (startup, charged).
    fn new_prompt_storage(&self, lib: &'a NativeLibrary) -> Result<Self::Suffix>;
    fn suffix_in_use(storage: &Self::Suffix) -> bool;
    /// A prompt's suffix on `storage`, with no allocation.
    fn bind_suffix(storage: &Self::Suffix, end: u64) -> Result<Self::Suffix>;
    /// # Safety
    /// Batch and suffix belong to this request and layout; all owners remain
    /// live through completion/cancellation, with no conflicting access.
    async unsafe fn encoder_part(&mut self, requests: &mut Requests<'a>, batch: &mut RequestBatch,
        transport: &mut Self::Transport, suffix: &mut Self::Suffix) -> Result<()>;
    /// Encoder units of one prompt on the shared executor, one unit per slot
    /// in flight: slot k is `slots[k]`, a target pass with its reduce/FFN
    /// owner; every unit's wave goes out on the one `prefill` link.
    /// # Safety
    /// The passes have independent workspaces and the same layout/model; the
    /// chunks and suffix follow the encoder's request/cache contract.
    /// `before_unit` runs synchronously before each unit (host-cache store
    /// pacing, packet HC-9).
    async unsafe fn encoder_units(slots: Vec<(&mut Self, &mut Self::Transport)>, prefill: &mut Self::PrefillLink,
        requests: &mut Requests<'a>, lease: CacheLease, chunks: &[&[u32]], suffix: &mut Self::Suffix,
        ahead: &[&[u32]], before_unit: &dyn Fn() -> Result<()>) -> Result<()>;
    /// # Safety
    /// Batch inputs and optional completed encoder suffix match this target.
    async unsafe fn prefill_logits(&mut self, lib: &'a NativeLibrary, requests: &mut Requests<'a>,
        batch: &mut RequestBatch, transport: &mut Self::Transport, selected: &[usize],
        suffix: Option<&Self::Suffix>) -> Result<Vec<u8>>;
    /// Commit a finished batch, each request's `accepted` rows, to the target's and the drafter's caches. `step` is what the
    /// batch was: a prefill unit, or a probe's decode step.
    async fn commit_step<C: DraftChain<'a>>(&mut self, requests: &mut Requests<'a>, batch: &mut RequestBatch,
        draft: Option<&mut DraftRuntime<'_, 'a, C>>, accepted: &[u32], step: Step) -> Result<()>;
}
impl<'a> PrefillTarget<'a> for TargetPass<'_, 'a> {
    fn visit_graph_banks(&mut self, f: &mut crate::shared::decode_graph::device::GraphVisitor<'_>) -> Result<()> {
        self.visit_graph_banks(f)
    }
    type Suffix = EncoderSuffix<'a>;
    type PrefillLink = Option<crate::families::deepseek_v41::v41_experts::coordinator::V41Link<'a>>;
    fn take_link(transport: &mut Self::Transport) -> Result<Self::PrefillLink> { Ok(transport.take_link()) }
    fn restore_link(transport: &mut Self::Transport, link: Self::PrefillLink) -> Result<()> {
        transport.restore_link(link)
    }
    fn retire_link(transport: &mut Self::Transport) { transport.retire_link(); }
    fn new_packed_storage(&self, lib: &'a NativeLibrary, unit: usize, concurrency: usize) -> Result<Self::Suffix> {
        EncoderSuffix::packed_storage(lib, unit, concurrency)
    }
    fn new_packed_suffix(storage: &Self::Suffix,
        segments: &[crate::shared::prefill_packing::Segment]) -> Result<Self::Suffix> {
        EncoderSuffix::packed(storage, segments)
    }
    async unsafe fn packed_encoder_unit(slots: Vec<(&mut Self, &mut Self::Transport)>,
        prefill: &mut Self::PrefillLink, requests: &mut Requests<'a>,
        members: &[(CacheLease, &[u32])], suffix: &mut Self::Suffix) -> Result<()> {
        // SAFETY: the caller retains all packed owners until the shared executor drains.
        unsafe { Self::execute_packed_encoder_unit(slots, prefill, requests, members, suffix).await }
    }
    #[cfg(test)]
    fn new_suffix(&self, lib: &'a NativeLibrary, end: u64) -> Result<Self::Suffix> {
        EncoderSuffix::new(lib, end, EncoderSuffix::device_bytes(end)?)
    }
    fn new_prompt_storage(&self, lib: &'a NativeLibrary) -> Result<Self::Suffix> { EncoderSuffix::prompt_storage(lib) }
    fn suffix_in_use(storage: &Self::Suffix) -> bool { storage.in_use() }
    fn bind_suffix(storage: &Self::Suffix, end: u64) -> Result<Self::Suffix> { EncoderSuffix::prompt(storage, end) }
    async unsafe fn encoder_part(&mut self, requests: &mut Requests<'a>, batch: &mut RequestBatch,
        transport: &mut Self::Transport, suffix: &mut Self::Suffix) -> Result<()> {
        self.set_step(Step::Prefill);
        if batch.cache()?.stage() == CacheStage::EncoderReplay {
            unsafe { self.execute_encoder_replay(requests, batch, transport, 0, suffix).await }
        } else { unsafe { self.execute_encoder(requests, batch, transport, 0, suffix).await } }
    }
    async unsafe fn encoder_units(slots: Vec<(&mut Self, &mut Self::Transport)>, prefill: &mut Self::PrefillLink,
        requests: &mut Requests<'a>, lease: CacheLease, chunks: &[&[u32]], suffix: &mut Self::Suffix,
        ahead: &[&[u32]], before_unit: &dyn Fn() -> Result<()>) -> Result<()> {
        unsafe { Self::execute_encoder_units(slots, prefill, requests, lease, chunks, suffix, ahead, before_unit).await }
    }
    async unsafe fn prefill_logits(&mut self, lib: &'a NativeLibrary, requests: &mut Requests<'a>,
        batch: &mut RequestBatch, transport: &mut Self::Transport, selected: &[usize],
        suffix: Option<&Self::Suffix>) -> Result<Vec<u8>> {
        self.set_step(Step::Prefill);
        let logits = if let Some(suffix) = suffix {
            let encoder = suffix.output()?;
            unsafe { self.execute_replay(requests, batch, transport, 0, selected, &encoder).await? }
        } else { unsafe { self.execute(requests, batch, transport, 0, selected).await? } };
        let mut bytes = vec![0; logits.logits.bytes];
        logits.stream.copy_d2h(&mut bytes, logits.logits)?;
        Ok(bytes)
    }
    async fn commit_step<C: DraftChain<'a>>(&mut self, requests: &mut Requests<'a>, batch: &mut RequestBatch,
        draft: Option<&mut DraftRuntime<'_, 'a, C>>, accepted: &[u32], step: Step) -> Result<()> {
        if let Some(draft) = draft { draft.commit_batch(self, requests, batch, accepted, step) }
        else { self.commit(requests, batch, accepted) }
    }
}
impl<'a> PrefillTarget<'a> for DistributedTargetPass<'_, 'a> {
    fn visit_graph_banks(&mut self, f: &mut crate::shared::decode_graph::device::GraphVisitor<'_>) -> Result<()> {
        self.visit_graph_banks(f)
    }
    type Suffix = DeviceOwner<'a, EncoderSuffix<'a>>;
    type PrefillLink = DeviceOwner<'a, Option<crate::families::deepseek_v41::v41_experts::coordinator::V41Link<'a>>>;
    fn take_link(transport: &mut Self::Transport) -> Result<Self::PrefillLink> {
        let device = transport.device;
        device.own(|| Ok(transport.get_mut().take_link()))
    }
    fn restore_link(transport: &mut Self::Transport, link: Self::PrefillLink) -> Result<()> {
        let device = transport.device;
        ensure!(link.device.id == device.id, "prefill link device differs from slot 0's");
        device.run(|| transport.get_mut().restore_link(link.into_inner()))
    }
    fn retire_link(transport: &mut Self::Transport) {
        let device = transport.device;
        if let Err(error) = device.run(|| { transport.get_mut().retire_link(); Ok(()) }) {
            tracing::error!(%error, "retiring distributed prefill Spark link");
        }
    }
    fn new_packed_storage(&self, lib: &'a NativeLibrary, unit: usize, concurrency: usize) -> Result<Self::Suffix> {
        self.encoder_device()?.own(|| EncoderSuffix::packed_storage(lib, unit, concurrency))
    }
    fn new_packed_suffix(storage: &Self::Suffix,
        segments: &[crate::shared::prefill_packing::Segment]) -> Result<Self::Suffix> {
        storage.device.own(|| EncoderSuffix::packed(storage.get(), segments))
    }
    async unsafe fn packed_encoder_unit(slots: Vec<(&mut Self, &mut Self::Transport)>,
        prefill: &mut Self::PrefillLink, requests: &mut Requests<'a>,
        members: &[(CacheLease, &[u32])], suffix: &mut Self::Suffix) -> Result<()> {
        // SAFETY: the caller retains all packed owners until the shared executor drains.
        unsafe { Self::execute_packed_encoder_unit(slots, prefill, requests, members, suffix).await }
    }
    #[cfg(test)]
    fn new_suffix(&self, lib: &'a NativeLibrary, end: u64) -> Result<Self::Suffix> {
        self.encoder_device()?.own(|| EncoderSuffix::new(lib, end, EncoderSuffix::device_bytes(end)?))
    }
    fn new_prompt_storage(&self, lib: &'a NativeLibrary) -> Result<Self::Suffix> {
        self.encoder_device()?.own(|| EncoderSuffix::prompt_storage(lib))
    }
    fn suffix_in_use(storage: &Self::Suffix) -> bool { storage.get().in_use() }
    fn bind_suffix(storage: &Self::Suffix, end: u64) -> Result<Self::Suffix> {
        storage.device.own(|| EncoderSuffix::prompt(storage.get(), end))
    }
    async unsafe fn encoder_part(&mut self, requests: &mut Requests<'a>, batch: &mut RequestBatch,
        transport: &mut Self::Transport, suffix: &mut Self::Suffix) -> Result<()> {
        unsafe { self.execute(&RefCell::new(requests), batch, transport, 0, &[], Some(suffix), None, false, Step::Prefill).await }
    }
    async unsafe fn encoder_units(slots: Vec<(&mut Self, &mut Self::Transport)>, prefill: &mut Self::PrefillLink,
        requests: &mut Requests<'a>, lease: CacheLease, chunks: &[&[u32]], suffix: &mut Self::Suffix,
        ahead: &[&[u32]], before_unit: &dyn Fn() -> Result<()>) -> Result<()> {
        unsafe { Self::execute_encoder_units(slots, prefill, requests, lease, chunks, suffix, ahead, before_unit).await }
    }
    async unsafe fn prefill_logits(&mut self, _lib: &'a NativeLibrary, requests: &mut Requests<'a>,
        batch: &mut RequestBatch, transport: &mut Self::Transport, selected: &[usize],
        suffix: Option<&Self::Suffix>) -> Result<Vec<u8>> {
        let encoder = suffix.map(|suffix| suffix.output()).transpose()?;
        unsafe { self.execute(&RefCell::new(requests), batch, transport, 0, selected, None, encoder.as_ref(), false, Step::Prefill).await?; }
        self.download_logits(batch, &(0..selected.len()).collect::<Vec<_>>()).await
    }
    async fn commit_step<C: DraftChain<'a>>(&mut self, requests: &mut Requests<'a>, batch: &mut RequestBatch,
        draft: Option<&mut DraftRuntime<'_, 'a, C>>, accepted: &[u32], step: Step) -> Result<()> {
        struct Commit<'s, 'w, 'a, P: VerificationTarget<'a>, C: DraftChain<'a>> {
            pass: &'s mut P, requests: &'s mut Requests<'a>, batch: &'s mut RequestBatch,
            draft: Option<&'s mut DraftRuntime<'w, 'a, C>>, armed: bool,
        }
        impl<'a, P: VerificationTarget<'a>, C: DraftChain<'a>> Drop for Commit<'_, '_, 'a, P, C> {
            fn drop(&mut self) {
                if self.armed {
                    if let Err(error) = self.pass.abort_cache_commit(self.requests) { tracing::error!(%error, "aborting prefill target commit"); }
                    if let Some(draft) = &mut self.draft {
                        if let Err(error) = draft.abort_queued_commit(0, self.requests, self.batch) { tracing::error!(%error, "aborting prefill draft commit"); }
                    }
                }
            }
        }
        let mut commit = Commit { pass: self, requests, batch, draft, armed: true };
        if let Some(draft) = &mut commit.draft {
            draft.begin_queued_commit(0, step, commit.pass, commit.requests, commit.batch, accepted)?;
        }
        commit.pass.enqueue_cache_commit(commit.requests, commit.batch, accepted)?;
        loop {
            let target_ready = commit.pass.poll_cache_commit()?;
            let draft_ready = commit.draft.as_ref().map(|draft| draft.poll_queued_commit(0)).transpose()?.unwrap_or(true);
            if target_ready && draft_ready { break; }
            tokio::task::yield_now().await;
        }
        if let Some(draft) = &mut commit.draft {
            draft.finish_queued_commit(0, commit.pass, commit.requests, commit.batch, accepted)?;
        } else { commit.pass.commit(commit.requests, commit.batch, accepted)?; }
        commit.armed = false;
        Ok(())
    }
}

#[cfg(test)]
mod prefill_tests {
    use super::*;

    fn stream(unit: V41Unit) -> Vec<Range<usize>> {
        match unit { V41Unit::Stream(chunks) => chunks, _ => panic!("expected encoder stream") }
    }

    #[test]
    fn whole_preserves_all_chunk_boundaries_in_one_stream() {
        let times = V41PrefillTimes::default();
        assert_eq!(stream(times.encoder_unit(1050, 256, 1, 0, 0, true, ChunkBudget::WHOLE)),
            [0..256, 256..512, 512..768, 768..1024, 1024..1050]);
        assert_eq!(stream(times.encoder_unit(1050, 256, 1, 300, 300, true, ChunkBudget::WHOLE)),
            [300..556, 556..812, 812..1050]);
        assert!(matches!(times.encoder_unit(1050, 256, 1, 950, 950, false, ChunkBudget::WHOLE), V41Unit::Single(range) if range == (950..1050)));
    }

    #[test]
    fn whole_matches_original_chunk_iterator_at_legal_capacities() {
        let times = V41PrefillTimes::default();
        for chunk_rows in [80usize, 256, 1024, 4096] {
            for cached in [0, 2, 128, 300] {
                for remaining in [0, 1, chunk_rows - 1, chunk_rows, chunk_rows + 1, 2 * chunk_rows + 17] {
                    let tokens = cached + remaining;
                    let streamed = remaining.div_ceil(chunk_rows) > 1;
                    let unit = times.encoder_unit(tokens, chunk_rows, 1, cached, cached, streamed, ChunkBudget::WHOLE);
                    let expected: Vec<_> = (cached..tokens).step_by(chunk_rows)
                        .map(|start| start..(start + chunk_rows).min(tokens)).collect();
                    match unit {
                        V41Unit::DecoderReplay => assert!(expected.is_empty()),
                        V41Unit::Single(range) => assert_eq!(expected, [range]),
                        V41Unit::Stream(chunks) => assert_eq!(expected, chunks),
                        _ => panic!("unexpected uncached encoder unit"),
                    }
                }
            }
        }
    }

    /// The decode share's chunk is exactly one call: the units a whole
    /// stream's call loop cuts for that call (`stream_units` of up to
    /// `waves × chunk_rows` rows), never a sub-call split that would move a
    /// unit's rows (and so its row bucket).
    #[test]
    fn one_call_is_the_whole_streams_next_call() {
        let mut times = V41PrefillTimes::default();
        times.observe(2, 256, Duration::from_micros(256));
        assert_eq!(stream(times.encoder_unit(1050, 256, 1, 0, 0, true, ONE_CALL)), [0..256]);
        assert_eq!(stream(times.encoder_unit(1050, 256, 1, 1024, 0, true, ONE_CALL)), [1024..1050]);
        assert_eq!(stream(times.encoder_unit(20000, 2752, 3, 0, 0, true, ONE_CALL)), [0..2752, 2752..5504, 5504..8256]);
        // The tail call re-cuts its rows as the whole stream's call loop does.
        assert_eq!(stream(times.encoder_unit(10000, 2752, 3, 8256, 0, true, ONE_CALL)),
            stream_units(1744, 2752, 3).unwrap().into_iter().map(|u| 8256 + u.start..8256 + u.end).collect::<Vec<_>>());
        // Replay windows and single units are calls already.
        assert!(matches!(times.encoder_unit(1024, 80, 1, 128, 256, true, ONE_CALL), V41Unit::ReplayChunk(r) if r == (128..208)));
        assert!(matches!(times.encoder_unit(1050, 256, 1, 950, 950, false, ONE_CALL), V41Unit::Single(r) if r == (950..1050)));
    }

    /// Calls a prompt runs one per round line up with `prompt_units`' calls
    /// (the Engram look-ahead's plan) and cover the prompt exactly, so a
    /// prompt split across rounds resumes at the next call's first unit.
    #[test]
    fn one_call_spans_follow_prompt_units_calls() {
        for (chunk_rows, waves) in [(2752usize, 3usize), (1024, 3), (4096, 2), (2048, 4), (256, 1), (80, 1)] {
            for cached in [0usize, 300] {
                for rest in [1usize, chunk_rows, chunk_rows + 1, waves * chunk_rows, 2 * waves * chunk_rows + 17, 65536] {
                    let tokens = cached + rest;
                    let spans = one_call_spans(tokens, cached, chunk_rows, waves);
                    assert_eq!(spans.last().unwrap(), &(tokens..tokens), "ends with the decoder replay");
                    let calls = &spans[..spans.len() - 1];
                    assert_eq!(calls[0].start, cached);
                    assert!(calls.windows(2).all(|w| w[0].end == w[1].start), "{calls:?}");
                    assert_eq!(calls.last().unwrap().end, tokens);
                    if rest.div_ceil(chunk_rows) > 1 {
                        let plan = prompt_units(cached, cached, tokens, chunk_rows, waves).unwrap();
                        let starts: Vec<usize> = plan.calls.iter().map(|&unit| if unit == 0 { cached }
                            else { plan.ends[unit - 1] as usize }).collect();
                        assert_eq!(calls.iter().map(|c| c.start).collect::<Vec<_>>(), starts,
                            "rows {chunk_rows} waves {waves} cached {cached} rest {rest}");
                        assert!(calls.iter().all(|c| c.len() <= waves * chunk_rows));
                    } else {
                        assert_eq!(calls, [cached..tokens]);
                    }
                }
            }
        }
    }

    #[test]
    fn whole_streams_cut_fixed_captured_units_and_one_tail() {
        let times = V41PrefillTimes::default();
        // Every unit but the tail is exactly the registered (captured) width.
        assert_eq!(stream(times.encoder_unit(8192, 2752, 3, 0, 0, true, ChunkBudget::WHOLE)),
            [0..2752, 2752..5504, 5504..8192]);
        assert_eq!(stream(times.encoder_unit(8192, 1024, 3, 0, 0, true, ChunkBudget::WHOLE)).len(), 8);
        let units = stream(times.encoder_unit(65536, 2752, 3, 0, 0, true, ChunkBudget::WHOLE));
        assert!(units[..units.len() - 1].iter().all(|unit| unit.len() == 2752));
        assert_eq!((units[0].start, units.last().unwrap().end), (0, 65536));
        assert_eq!(stream(times.encoder_unit(8492, 2752, 3, 300, 300, true, ChunkBudget::WHOLE)),
            [300..3052, 3052..5804, 5804..8492]);
        assert_eq!(stream(times.encoder_unit(8192, 2752, 3, 0, 0, true, ONE_CALL)), [0..2752, 2752..5504, 5504..8192]);
    }

    #[test]
    fn image_extended_replay_is_chunked_before_new_source_rows() {
        let times = V41PrefillTimes::default();
        let mut next = 973;
        let mut ranges = Vec::new();
        while next < 1174 {
            let V41Unit::ReplayChunk(range) = times.encoder_unit(2000, 80, 3, next, 1174, true, ONE_CALL) else {
                panic!("expected encoder replay");
            };
            next = range.end;
            ranges.push(range);
        }
        assert_eq!(ranges, [973..1053, 1053..1133, 1133..1174]);
        let plan = prompt_units(973, 1174, 2000, 80, 3).unwrap();
        assert_eq!(&plan.ends[..3], &[1053, 1133, 1174]);
        assert_eq!(&plan.calls[..3], &[0, 1, 2]);
        assert!(matches!(times.encoder_unit(2000, 80, 3, next, 1174, true, ONE_CALL), V41Unit::Stream(_)));
    }

    #[test]
    fn history_replay_stops_at_cached_frontier_before_the_encoder_stream() {
        let times = V41PrefillTimes::default();
        let replay = times.encoder_unit(1024, 80, 1, 128, 256, true, ChunkBudget::WHOLE);
        assert!(replay.uses_encoder_staging(), "decode-share must cancel foreign prefetch before replay can gather");
        assert!(matches!(replay, V41Unit::ReplayChunk(range) if range == (128..208)));
        assert!(matches!(times.encoder_unit(1024, 80, 1, 208, 256, true, ChunkBudget::WHOLE), V41Unit::ReplayChunk(range) if range == (208..256)));
        assert!(matches!(times.encoder_unit(1024, 80, 1, 1024, 256, true, ChunkBudget::WHOLE), V41Unit::DecoderReplay));
    }

    #[test]
    fn timing_ewma_is_per_kind_and_uses_elapsed_critical_path() {
        let mut times = V41PrefillTimes::default();
        times.observe(2, 512, Duration::from_micros(512));
        assert_eq!(times.estimate(2, 256), Duration::from_micros(256));
        times.observe(2, 512, Duration::from_micros(1024));
        assert_eq!(times.estimate(2, 100), Duration::from_micros(120));
        times.observe(2, 0, Duration::from_secs(1));
        assert_eq!(times.estimate(2, 100), Duration::from_micros(120));
        assert_eq!(times.estimate(3, 100), Duration::from_millis(10));
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    enum RecordedOp {
        ReplayChunk(Range<usize>),
        Single(Range<usize>),
        Stream(Range<usize>),
        DecoderReplay,
        Continuation(Range<usize>),
    }

    /// Test prompt configuration matching the exact cache states `V41PrefillStep`
    /// observes from `BackboneCache`.
    struct TestPrompt {
        id: usize,
        tokens: usize,
        start: StartPlan,
        chunk_rows: usize,
        waves: usize,
        times: V41PrefillTimes,
        suffix_pool: std::rc::Rc<()>,
        closed: std::cell::Cell<bool>,
        disconnect_after_encoder: bool,
        inline_ticks: usize,
        clock: Duration,
        encoder_duration: Duration,
        replay_duration: Duration,
        last_inline_replay: Option<InlineReplayTiming>,
        ops: Vec<RecordedOp>,
        probe: ProbeRef,
    }

    impl TestPrompt {
        fn new(id: usize, tokens: usize, cached: usize, stage: CacheStage, history_end: usize) -> Self {
            Self {
                id,
                tokens,
                start: StartPlan { cached, stage, history_end },
                chunk_rows: 2752,
                waves: 3,
                times: V41PrefillTimes::default(),
                suffix_pool: std::rc::Rc::new(()),
                closed: std::cell::Cell::new(false),
                disconnect_after_encoder: false,
                inline_ticks: 0,
                clock: Duration::ZERO,
                encoder_duration: Duration::ZERO,
                replay_duration: Duration::ZERO,
                last_inline_replay: None,
                ops: Vec::new(),
                probe: None,
            }
        }
        fn cold(id: usize, tokens: usize) -> Self {
            Self::new(id, tokens, 0, CacheStage::Full, 0)
        }
        fn encoder_hit(id: usize, tokens: usize, cached: usize) -> Self {
            Self::new(id, tokens, cached, CacheStage::Encoder, cached)
        }
        fn replay_hit(id: usize, tokens: usize, cached: usize, history_end: usize) -> Self {
            Self::new(id, tokens, cached, CacheStage::EncoderReplay, history_end)
        }
        fn continuation_hit(id: usize, tokens: usize, cached: usize) -> Self {
            Self::new(id, tokens, cached, CacheStage::Full, cached)
        }
        fn run_steps(&self, rows: Range<usize>, step: usize) -> Result<()> {
            run_steps(&self.probe, || self.closed.get(), rows, step, |_| {
                if self.disconnect_after_encoder { self.closed.set(true); }
                Ok(())
            })
        }
        fn suffix_held(&self) -> bool {
            std::rc::Rc::strong_count(&self.suffix_pool) > 1
        }
    }

    impl V41Executor for TestPrompt {
        type Suffix = std::rc::Rc<()>;
        type Output = usize;

        fn tokens_len(&self) -> usize { self.tokens }

        fn probe(&self) -> &ProbeRef { &self.probe }

        fn initialize(&mut self, cursor: &mut V41Prefill<Self::Suffix>) -> Result<()> {
            if !matches!(cursor.state, PrefillState::Start) { return Ok(()); }
            let StartPlan { cached, stage, history_end } = self.start;
            if cached > 0 && stage == CacheStage::Full {
                cursor.state = PrefillState::Continuation { next: cached };
                return Ok(());
            }
            let suffix = self.suffix_pool.clone();
            let next = if stage == CacheStage::EncoderReplay {
                ensure!(history_end < cached, "invalid encoder replay extent");
                history_end
            } else {
                cached
            };
            cursor.state = PrefillState::Encoder {
                suffix,
                next,
                replay_end: cached,
                streamed: streams_encoder(self.tokens.saturating_sub(cached), self.chunk_rows),
            };
            Ok(())
        }

        fn before_unit(&mut self, _unit: &V41Unit) -> Result<()> { Ok(()) }

        fn run_encoder_part(&mut self, range: &Range<usize>, replay_chunk: bool, _suffix: &mut Self::Suffix) -> Result<()> {
            ensure!(!self.closed.get(), super::ClientGone);
            self.clock += self.encoder_duration;
            self.ops.push(if replay_chunk { RecordedOp::ReplayChunk(range.clone()) } else { RecordedOp::Single(range.clone()) });
            if self.disconnect_after_encoder { self.closed.set(true); }
            Ok(())
        }

        fn run_encoder_stream(&mut self, ranges: &[Range<usize>], _suffix: &mut Self::Suffix) -> Result<()> {
            let span = ranges.first().unwrap().start..ranges.last().unwrap().end;
            self.run_steps(span.clone(), self.waves * self.chunk_rows)?;
            self.clock += self.encoder_duration;
            self.ops.push(RecordedOp::Stream(span));
            Ok(())
        }

        fn run_decoder_replay(&mut self, _suffix: &Self::Suffix) -> Result<usize> {
            ensure!(!self.closed.get(), super::ClientGone);
            self.clock += self.replay_duration;
            self.ops.push(RecordedOp::DecoderReplay);
            ensure!(!self.closed.get(), super::ClientGone);
            Ok(self.id)
        }

        fn run_continuation(&mut self, range: &Range<usize>) -> Result<usize> {
            self.run_steps(range.clone(), self.chunk_rows)?;
            ensure!(!self.closed.get(), super::ClientGone);
            self.clock += self.encoder_duration;
            self.ops.push(RecordedOp::Continuation(range.clone()));
            Ok(self.id)
        }

        fn tick_inline_replay(&mut self) {
            self.inline_ticks += 1;
        }

        fn measure<T>(&mut self, f: impl FnOnce(&mut Self) -> Result<T>) -> Result<(T, Duration)> {
            let start = self.clock;
            let output = f(self)?;
            Ok((output, self.clock.saturating_sub(start)))
        }
    }

    impl PrefillDriver for TestPrompt {
        type Cursor = V41Prefill<std::rc::Rc<()>>;
        type Unit = V41Unit;
        type Output = usize;

        fn plan(&self, cursor: &Self::Cursor, budget: ChunkBudget) -> Result<PrefillUnit<V41Unit>> {
            plan_v41_unit(cursor, self.tokens, self.chunk_rows, self.waves, &self.times, budget, || Ok(self.start))
        }

        fn execute(&mut self, cursor: &mut Self::Cursor, unit: &PrefillUnit<V41Unit>) -> Result<Option<usize>> {
            self.last_inline_replay = None;
            let (out, inline_replay) = execute_v41_unit(self, cursor, unit)?;
            self.last_inline_replay = inline_replay;
            assert_eq!(unit.finalizes, out.is_some(),
                "prompt {} unit {:?} finalizes={} disagreed with execute outcome {:?}",
                self.id, unit.work, unit.finalizes, out.is_some());
            Ok(out)
        }

        fn observe(&mut self, unit: &PrefillUnit<V41Unit>, took: Duration) {
            self.times.observe_unit(unit, took, self.last_inline_replay.take());
        }

        fn abort_and_drain(&mut self, _cursor: &mut Self::Cursor) -> Result<()> {
            self.last_inline_replay = None;
            Ok(())
        }
    }

    struct QueuedTestPrompt {
        driver: TestPrompt,
        cursor: V41Prefill<std::rc::Rc<()>>,
    }

    fn run_queue_to_empty(
        prompts: Vec<TestPrompt>,
        one_wave: bool,
    ) -> (Vec<Option<usize>>, Vec<(usize, Vec<RecordedOp>)>, Vec<bool>) {
        use crate::shared::prefill_share::{run_unit, Chunk, PrefillQueue};
        let count = prompts.len();
        let mut queue = PrefillQueue::new(0.2);
        if one_wave { queue = queue.one_wave_rounds(); }
        for driver in prompts {
            queue.push(QueuedTestPrompt { driver, cursor: V41Prefill::new() });
        }
        let mut finish_round = vec![None; count];
        let mut ops = vec![Vec::new(); count];
        let mut suffix_held_after = vec![true; count];
        let mut rounds = 0;
        while !queue.is_empty() {
            rounds += 1;
            let finished = queue.round(|prompt| match run_unit(&mut prompt.driver, &mut prompt.cursor, ONE_CALL)? {
                Some(id) => {
                    assert_eq!(id, prompt.driver.id);
                    Ok(Chunk::Done)
                }
                None => Ok(Chunk::More),
            });
            for (prompt, result) in finished {
                result.unwrap();
                let id = prompt.driver.id;
                finish_round[id] = Some(rounds);
                ops[id] = prompt.driver.ops.clone();
                suffix_held_after[id] = prompt.driver.suffix_held();
            }
            queue.settle(false);
        }
        (finish_round, ops.into_iter().enumerate().collect(), suffix_held_after)
    }

    /// A 1-unit `>= 128`-token cached suffix (`V41Unit::Single`) queued behind
    /// a huge cold prompt finalizes in ONE `PrefillQueue` turn, running
    /// `DecoderReplay` inline and freeing its suffix arena immediately.
    #[test]
    fn a_single_unit_finishing_the_encoder_finalizes_in_one_queue_turn() {
        let (rounds, ops, suffix_held) = run_queue_to_empty(vec![
            TestPrompt::cold(0, 20_000),
            TestPrompt::encoder_hit(1, 127_139, 126_919),
        ], false);
        assert_eq!(rounds[1], Some(1),
            "a 1-unit >=128-token cached suffix must finalize in its first queue turn");
        assert_eq!(ops[1].1, [
            RecordedOp::Single(126_919..127_139),
            RecordedOp::DecoderReplay,
        ]);
        assert!(!suffix_held[1], "inline replay must release the prompt suffix arena immediately");
        assert_eq!(rounds[0], Some(3), "20k cold prompt finishes on its 3rd (final) stream turn");
        assert!(!suffix_held[0]);
    }

    /// Positive/negative control: reproduce the pre-fix behavior where a
    /// finishing `Single` unit defers `DecoderReplay` to a second queue turn
    /// (`Ok(None)` -> `Chunk::More`). Verify that under the exact same
    /// `PrefillQueue`, deferred replay rotates the 220-token hit behind the
    /// cold prompt for 2 turns (and behind the cold prompt's second chunk when
    /// `one_wave_rounds` models a cold chunk exceeding `ROUND_S`).
    #[test]
    fn negative_control_deferred_replay_rotates_behind_cold_prefill_for_two_turns() {
        use crate::shared::prefill_share::{Chunk, PrefillQueue};
        for one_wave in [false, true] {
            let mut queue = PrefillQueue::new(0.2);
            if one_wave { queue = queue.one_wave_rounds(); }
            queue.push(QueuedTestPrompt { driver: TestPrompt::cold(0, 20_000), cursor: V41Prefill::new() });
            queue.push(QueuedTestPrompt {
                driver: TestPrompt::encoder_hit(1, 127_139, 126_919),
                cursor: V41Prefill::new(),
            });
            let mut turn_order = Vec::new();
            let mut hit_done_round = None;
            let mut rounds = 0;
            while !queue.is_empty() {
                rounds += 1;
                let finished = queue.round(|prompt| {
                    let unit = prompt.driver.plan(&prompt.cursor, ONE_CALL)?;
                    prompt.driver.initialize(&mut prompt.cursor)?;
                    turn_order.push((rounds, prompt.driver.id, unit.work.kind()));
                    match (&unit.work, &mut prompt.cursor.state) {
                        (V41Unit::Single(range), PrefillState::Encoder { next, .. }) => {
                            *next = range.end;
                            // Pre-fix bug: defer DecoderReplay to the next queue turn.
                            Ok(Chunk::More)
                        }
                        (V41Unit::Stream(ranges), PrefillState::Encoder { next, .. }) => {
                            *next = ranges.last().unwrap().end;
                            Ok(Chunk::More)
                        }
                        (V41Unit::DecoderReplay, PrefillState::Encoder { .. }) => {
                            prompt.cursor.state = PrefillState::Done;
                            Ok(Chunk::Done)
                        }
                        _ => anyhow::bail!("unexpected unit {:?}", unit.work),
                    }
                });
                for (prompt, result) in finished {
                    result.unwrap();
                    if prompt.driver.id == 1 { hit_done_round = Some(rounds); }
                }
                queue.settle(false);
            }
            if one_wave {
                // Round 1: cold chunk 1; Round 2: hit Single (rotates behind cold!);
                // Round 3: cold chunk 2; Round 4: hit DecoderReplay.
                assert_eq!(hit_done_round, Some(4));
                assert_eq!(turn_order[..4], [(1, 0, 2), (2, 1, 1), (3, 0, 2), (4, 1, 3)]);
            } else {
                // Round 1: cold chunk 1, hit Single; Round 2: cold chunk 2, hit DecoderReplay.
                assert_eq!(hit_done_round, Some(2));
                assert_eq!(turn_order[..4], [(1, 0, 2), (1, 1, 1), (2, 0, 2), (2, 1, 3)]);
            }
        }
    }

    /// A probed prompt reports the rows of each call, the same whether calls run one per round or
    /// all at once. Restored rows, the window replayed from them and the decoder replay add none.
    #[test]
    fn a_probed_prompt_reports_the_rows_of_each_call() {
        use crate::shared::prefill_share::{run_to_end, run_unit};
        use cuteafd_api::openai::probe::{Probe, ProbeSpec};
        let steps = |prompt: fn() -> TestPrompt| {
            [false, true].map(|whole| {
                let probe = Probe::new(ProbeSpec::default());
                let mut prompt = prompt();
                prompt.probe = Some(probe.clone());
                let mut cursor = V41Prefill::new();
                if whole { run_to_end(&mut prompt, &mut cursor).unwrap(); }
                else { while run_unit(&mut prompt, &mut cursor, ONE_CALL).unwrap().is_none() {} }
                probe.record().prefill_steps
            })
        };
        // Alone in one unit, in one call of three units, and split over three calls.
        assert_eq!(steps(|| TestPrompt::cold(0, 900)), [[900]; 2]);
        assert_eq!(steps(|| TestPrompt::cold(0, 8_256)), [[8_256]; 2]);
        assert_eq!(steps(|| TestPrompt::cold(0, 20_000)), [[8_256, 8_256, 3_488]; 2]);
        // After a restore: with an encoder window to replay, without one, and with the whole state.
        assert_eq!(steps(|| TestPrompt::replay_hit(0, 10_220, 10_000, 9_872)), [[220]; 2]);
        assert_eq!(steps(|| TestPrompt::encoder_hit(0, 123_000, 120_000)), [[3_000]; 2]);
        assert_eq!(steps(|| TestPrompt::continuation_hit(0, 5_000, 1_000)), [[2_752, 1_248]; 2]);
        assert_eq!(steps(|| TestPrompt::replay_hit(0, 10_000, 10_000, 9_872)), [[0usize; 0]; 2]);
    }

    /// A client that leaves during a whole prompt's first step ends it at the next boundary: that
    /// step ran and is reported once, and none that did not run is.
    #[test]
    fn a_disconnect_keeps_the_steps_that_ran() {
        use cuteafd_api::openai::probe::{Probe, ProbeSpec};
        let steps = |mut prompt: TestPrompt| {
            let probe = Probe::new(ProbeSpec::default());
            prompt.probe = Some(probe.clone());
            let error = crate::shared::prefill_share::run_to_end(&mut prompt, &mut V41Prefill::new()).unwrap_err();
            assert!(error.downcast_ref::<super::ClientGone>().is_some());
            probe.record().prefill_steps
        };
        let leaving = |mut prompt: TestPrompt| { prompt.disconnect_after_encoder = true; prompt };
        // One of three stream calls; one of two continuation chunks; the last chunk; a single unit.
        assert_eq!(steps(leaving(TestPrompt::cold(0, 20_000))), [8_256]);
        assert_eq!(steps(leaving(TestPrompt::continuation_hit(0, 5_000, 1_000))), [2_752]);
        assert_eq!(steps(leaving(TestPrompt::continuation_hit(0, 1_300, 1_000))), [300]);
        assert_eq!(steps(leaving(TestPrompt::cold(0, 900))), [900]);
        let gone = TestPrompt::cold(0, 900);
        gone.closed.set(true);
        assert_eq!(steps(gone), [0usize; 0]);
    }

    /// Every finishing encoder path (`ReplayChunk` with 0 new tokens, `Single`
    /// after a partial `ReplayChunk`, 1-call `Stream` suffix > `chunk_rows`,
    /// and multi-call `Stream`'s final call) runs `DecoderReplay` inline while
    /// non-final chunks still yield cleanly to `PrefillQueue`.
    #[test]
    fn finishing_replay_chunk_and_stream_units_finalize_inline() {
        let (rounds, ops, suffix_held) = run_queue_to_empty(vec![
            // 0: large cold prompt (20k -> 3 stream calls: 0..8256, 8256..16512, 16512..20000+replay)
            TestPrompt::cold(0, 20_000),
            // 1: 0-new-token partial prefix hit (prefix of a longer cached snapshot: 128-row ReplayChunk)
            TestPrompt::replay_hit(1, 10_000, 10_000, 9_872),
            // 2: partial prefix hit with 220 new tokens (Turn 1 ReplayChunk, Turn 2 Single+replay)
            TestPrompt::replay_hit(2, 10_220, 10_000, 9_872),
            // 3: 1-call Stream cached suffix (3000 uncached rows: > 2752 chunk_rows, <= 8256 call_rows)
            TestPrompt::encoder_hit(3, 123_000, 120_000),
        ], false);

        assert_eq!(rounds[1], Some(1), "0-new-token ReplayChunk must finalize in 1 turn");
        assert_eq!(ops[1].1, [RecordedOp::ReplayChunk(9_872..10_000), RecordedOp::DecoderReplay]);
        assert!(!suffix_held[1]);

        assert_eq!(rounds[2], Some(2), "ReplayChunk + Single must finalize in 2 turns, not 3");
        assert_eq!(ops[2].1, [
            RecordedOp::ReplayChunk(9_872..10_000),
            RecordedOp::Single(10_000..10_220),
            RecordedOp::DecoderReplay,
        ]);
        assert!(!suffix_held[2]);

        assert_eq!(rounds[3], Some(1), "1-call Stream suffix (>chunk_rows, <=call_rows) must finalize in 1 turn");
        assert_eq!(ops[3].1, [RecordedOp::Stream(120_000..123_000), RecordedOp::DecoderReplay]);
        assert!(!suffix_held[3]);

        assert_eq!(rounds[0], Some(3), "20k cold prompt must finalize on its 3rd (final) stream turn, not 4th");
        assert_eq!(ops[0].1, [
            RecordedOp::Stream(0..8_256),
            RecordedOp::Stream(8_256..16_512),
            RecordedOp::Stream(16_512..20_000),
            RecordedOp::DecoderReplay,
        ]);
        assert!(!suffix_held[0]);
    }

    /// `< 128`-token `Continuation` hits stay 1-turn without `DecoderReplay`,
    /// multi-chunk continuations still yield between chunks, `run_to_end` works
    /// in a single call, and a client disconnecting during a finishing encoder
    /// unit aborts with `ClientGone` before running inline replay while freeing
    /// the suffix arena.
    #[test]
    fn continuation_whole_mode_and_cancellation_before_inline_replay() {
        use crate::shared::prefill_share::run_to_end;
        // 1) Short and multi-chunk Continuation through PrefillQueue.
        let (rounds, ops, suffix_held) = run_queue_to_empty(vec![
            TestPrompt::cold(0, 20_000),
            TestPrompt::continuation_hit(1, 149_992, 149_920),
            TestPrompt::continuation_hit(2, 10_000, 4_000),
        ], false);
        assert_eq!(rounds[1], Some(1));
        assert_eq!(ops[1].1, [RecordedOp::Continuation(149_920..149_992)]);
        assert!(!suffix_held[1]);
        assert_eq!(rounds[2], Some(3), "6000-row continuation at chunk_rows 2752 takes 3 turns");
        assert_eq!(ops[2].1, [
            RecordedOp::Continuation(4_000..6_752),
            RecordedOp::Continuation(6_752..9_504),
            RecordedOp::Continuation(9_504..10_000),
        ]);

        // 2) Client disconnect during finishing Single / ReplayChunk / Stream aborts
        //    at the drained boundary before DecoderReplay and drops the suffix arena.
        for mut driver in [
            TestPrompt::encoder_hit(10, 127_139, 126_919),
            TestPrompt::replay_hit(11, 10_000, 10_000, 9_872),
            TestPrompt::encoder_hit(12, 123_000, 120_000),
        ] {
            driver.disconnect_after_encoder = true;
            let mut cursor = V41Prefill::new();
            let err = crate::shared::prefill_share::run_unit(&mut driver, &mut cursor, ONE_CALL).unwrap_err();
            assert!(err.downcast_ref::<super::ClientGone>().is_some(), "expected ClientGone, got {err:#}");
            assert!(!driver.ops.contains(&RecordedOp::DecoderReplay),
                "cancelled client must not run inline DecoderReplay: {:?}", driver.ops);
            assert_eq!(driver.ops.len(), 1, "encoder unit completed and drained before abort");
            assert!(!driver.suffix_held(), "suffix arena must drop on inline-replay cancellation");
            assert!(matches!(cursor.state, PrefillState::Done));
        }

        // 3) Whole-prompt mode (`run_to_end` / `--decode-share 0`) finishes cleanly.
        let mut driver = TestPrompt::cold(20, 20_000);
        let mut cursor = V41Prefill::new();
        assert_eq!(run_to_end(&mut driver, &mut cursor).unwrap(), 20);
        assert_eq!(driver.ops, [RecordedOp::Stream(0..20_000), RecordedOp::DecoderReplay]);
        assert_eq!(driver.inline_ticks, 1);
        assert!(!driver.suffix_held());
    }

    /// `plan_v41_unit` adds `times.estimate(3, tokens.min(128))` to `estimate`
    /// for every inline-finalizing encoder unit (`Single`, 0-new-token
    /// `ReplayChunk`, finishing `Stream`), while leaving non-final encoder
    /// units, standalone `DecoderReplay`, and `Continuation` untouched.
    #[test]
    fn plan_v41_unit_includes_inline_replay_estimate_only_for_finishing_encoder_units() {
        let mut times = V41PrefillTimes::default();
        times.observe(0, 100, Duration::from_micros(2_000));   // ReplayChunk: 20 us/row
        times.observe(1, 100, Duration::from_micros(4_000));   // Single: 40 us/row
        times.observe(2, 100, Duration::from_micros(6_000));   // Stream: 60 us/row
        times.observe(3, 100, Duration::from_micros(50_000));  // DecoderReplay: 500 us/row
        times.observe(4, 100, Duration::from_micros(8_000));   // Continuation: 80 us/row

        let plan = |cursor: &V41Prefill<()>, tokens, start, budget| {
            plan_v41_unit(cursor, tokens, 2752, 3, &times, budget, || Ok(start)).unwrap()
        };
        let start_cursor = V41Prefill::<()>::new();

        // Finishing Single (>= 128 tokens): encoder rows + 128 replay rows.
        let unit = plan(&start_cursor, 127_139, StartPlan { cached: 126_919, stage: CacheStage::Encoder, history_end: 126_919 }, ONE_CALL);
        assert!(matches!(unit.work, V41Unit::Single(ref r) if *r == (126_919..127_139)));
        assert_eq!(unit.rows, 220);
        assert!(unit.finalizes);
        assert_eq!(unit.estimate, times.estimate(1, 220) + times.estimate(3, 128));

        // Short finishing Single (< 128 tokens): replay rows cap at `tokens`.
        let unit = plan(&start_cursor, 50, StartPlan { cached: 0, stage: CacheStage::Full, history_end: 0 }, ONE_CALL);
        assert!(matches!(unit.work, V41Unit::Single(ref r) if *r == (0..50)));
        assert_eq!(unit.rows, 50);
        assert!(unit.finalizes);
        assert_eq!(unit.estimate, times.estimate(1, 50) + times.estimate(3, 50));

        // Finishing 0-new-token ReplayChunk: replay chunk rows + 128 decoder replay rows.
        let unit = plan(&start_cursor, 10_000, StartPlan { cached: 10_000, stage: CacheStage::EncoderReplay, history_end: 9_872 }, ONE_CALL);
        assert!(matches!(unit.work, V41Unit::ReplayChunk(ref r) if *r == (9_872..10_000)));
        assert_eq!(unit.rows, 128);
        assert!(unit.finalizes);
        assert_eq!(unit.estimate, times.estimate(0, 128) + times.estimate(3, 128));

        // Non-final ReplayChunk (new tokens remain): NO decoder replay estimate.
        let unit = plan(&start_cursor, 10_220, StartPlan { cached: 10_000, stage: CacheStage::EncoderReplay, history_end: 9_872 }, ONE_CALL);
        assert!(matches!(unit.work, V41Unit::ReplayChunk(ref r) if *r == (9_872..10_000)));
        assert_eq!(unit.rows, 128);
        assert!(!unit.finalizes);
        assert_eq!(unit.estimate, times.estimate(0, 128));

        // Non-final Stream call: NO decoder replay estimate.
        let unit = plan(&start_cursor, 20_000, StartPlan { cached: 0, stage: CacheStage::Full, history_end: 0 }, ONE_CALL);
        assert!(matches!(unit.work, V41Unit::Stream(_)));
        assert_eq!(unit.rows, 8_256);
        assert!(!unit.finalizes);
        assert_eq!(unit.estimate, times.estimate(2, 8_256));

        // Finishing Stream call (final chunk of a multi-call stream): includes replay estimate.
        let final_stream_cursor = V41Prefill {
            state: PrefillState::Encoder { suffix: (), next: 16_512, replay_end: 0, streamed: true },
        };
        let unit = plan(&final_stream_cursor, 20_000, StartPlan { cached: 0, stage: CacheStage::Full, history_end: 0 }, ONE_CALL);
        assert!(matches!(unit.work, V41Unit::Stream(_)));
        assert_eq!(unit.rows, 3_488);
        assert!(unit.finalizes);
        assert_eq!(unit.estimate, times.estimate(2, 3_488) + times.estimate(3, 128));

        // Whole-prompt Stream: finishes inline, includes replay estimate.
        let unit = plan(&start_cursor, 20_000, StartPlan { cached: 0, stage: CacheStage::Full, history_end: 0 }, ChunkBudget::WHOLE);
        assert!(matches!(unit.work, V41Unit::Stream(_)));
        assert_eq!(unit.rows, 20_000);
        assert!(unit.finalizes);
        assert_eq!(unit.estimate, times.estimate(2, 20_000) + times.estimate(3, 128));

        // Standalone DecoderReplay (if planned directly): counted once, never doubled.
        let replay_cursor = V41Prefill {
            state: PrefillState::Encoder { suffix: (), next: 20_000, replay_end: 0, streamed: true },
        };
        let unit = plan(&replay_cursor, 20_000, StartPlan { cached: 0, stage: CacheStage::Full, history_end: 0 }, ONE_CALL);
        assert!(matches!(unit.work, V41Unit::DecoderReplay));
        assert_eq!(unit.rows, 128);
        assert!(unit.finalizes);
        assert_eq!(unit.estimate, times.estimate(3, 128));

        // Non-final and final Continuation: NO decoder replay estimate.
        let unit = plan(&start_cursor, 10_000, StartPlan { cached: 4_000, stage: CacheStage::Full, history_end: 4_000 }, ONE_CALL);
        assert!(matches!(unit.work, V41Unit::Continuation(ref r) if *r == (4_000..6_752)));
        assert_eq!(unit.rows, 2_752);
        assert!(!unit.finalizes);
        assert_eq!(unit.estimate, times.estimate(4, 2_752));

        let unit = plan(&start_cursor, 149_992, StartPlan { cached: 149_920, stage: CacheStage::Full, history_end: 149_920 }, ONE_CALL);
        assert!(matches!(unit.work, V41Unit::Continuation(ref r) if *r == (149_920..149_992)));
        assert_eq!(unit.rows, 72);
        assert!(unit.finalizes);
        assert_eq!(unit.estimate, times.estimate(4, 72));
    }

    /// `observe` after an inline-finalizing unit records ONLY the encoder-only
    /// duration under the encoder kind (`Single`, `ReplayChunk`, `Stream`) and
    /// feeds the inline `DecoderReplay` duration to kind 3, keeping encoder
    /// EWMA rates unskewed by a slow replay and updating kind 3 accurately.
    #[test]
    fn inline_replay_observe_splits_encoder_and_decoder_replay_timings() {
        use crate::shared::prefill_share::run_unit;

        // 1) Finishing 220-row Single with a fast encoder (50 us/row = 11 ms)
        //    and a slow inline DecoderReplay (74 ms across 128 rows = 578.125 us/row).
        let mut single = TestPrompt::encoder_hit(1, 127_139, 126_919);
        single.encoder_duration = Duration::from_micros(220 * 50);
        single.replay_duration = Duration::from_millis(74);
        let mut cursor = V41Prefill::new();
        assert_eq!(run_unit(&mut single, &mut cursor, ONE_CALL).unwrap(), Some(1));
        assert!(single.last_inline_replay.is_none(), "observe must consume and clear inline timing");
        assert_eq!(single.times.us_per_row[1], Some(50.0),
            "Single us/row must reflect encoder-only time, not combined encoder+replay");
        assert_eq!(single.times.us_per_row[3], Some(74_000.0 / 128.0),
            "DecoderReplay kind 3 must be trained from the inline replay duration");
        // Verify subsequent planning uses the unskewed per-kind estimates.
        let next_220 = plan_v41_unit(&V41Prefill::<()>::new(), 127_139, 2752, 3, &single.times, ONE_CALL,
            || Ok(StartPlan { cached: 126_919, stage: CacheStage::Encoder, history_end: 126_919 })).unwrap();
        assert_eq!(next_220.estimate, Duration::from_millis(11 + 74));
        let next_2000 = plan_v41_unit(&V41Prefill::<()>::new(), 128_919, 2752, 3, &single.times, ONE_CALL,
            || Ok(StartPlan { cached: 126_919, stage: CacheStage::Encoder, history_end: 126_919 })).unwrap();
        assert_eq!(next_2000.estimate, Duration::from_millis(100 + 74));

        // 2) Short finishing Single (< 128 tokens) uses `tokens.min(128)` replay rows.
        let mut short = TestPrompt::cold(2, 64);
        short.encoder_duration = Duration::from_micros(64 * 30);
        short.replay_duration = Duration::from_micros(64 * 400);
        assert_eq!(run_unit(&mut short, &mut V41Prefill::new(), ONE_CALL).unwrap(), Some(2));
        assert_eq!(short.times.us_per_row[1], Some(30.0));
        assert_eq!(short.times.us_per_row[3], Some(400.0));

        // 3) Finishing 0-new-token ReplayChunk splits kind 0 and kind 3 independently.
        let mut replay_hit = TestPrompt::replay_hit(3, 10_000, 10_000, 9_872);
        replay_hit.encoder_duration = Duration::from_micros(128 * 25);
        replay_hit.replay_duration = Duration::from_micros(128 * 600);
        assert_eq!(run_unit(&mut replay_hit, &mut V41Prefill::new(), ONE_CALL).unwrap(), Some(3));
        assert_eq!(replay_hit.times.us_per_row[0], Some(25.0));
        assert_eq!(replay_hit.times.us_per_row[3], Some(600.0));

        // 4) Multi-call Stream: non-final chunks observe only kind 2 and never
        //    touch kind 3; the final chunk splits kind 2 (encoder-only) and kind 3.
        let mut stream = TestPrompt::cold(4, 20_000);
        let mut cursor = V41Prefill::new();
        for _ in 0..2 {
            let unit = stream.plan(&cursor, ONE_CALL).unwrap();
            assert!(!unit.finalizes);
            assert_eq!(stream.execute(&mut cursor, &unit).unwrap(), None);
            assert!(stream.last_inline_replay.is_none());
            stream.observe(&unit, Duration::from_micros(unit.rows as u64 * 40));
            assert_eq!(stream.times.us_per_row[2], Some(40.0));
            assert_eq!(stream.times.us_per_row[3], None, "non-final Stream must not sample DecoderReplay");
        }
        stream.encoder_duration = Duration::from_micros(3_488 * 40);
        stream.replay_duration = Duration::from_micros(128 * 550);
        assert_eq!(run_unit(&mut stream, &mut cursor, ONE_CALL).unwrap(), Some(4));
        assert_eq!(stream.times.us_per_row[2], Some(40.0),
            "finishing Stream must observe encoder-only duration, leaving EWMA unskewed");
        assert_eq!(stream.times.us_per_row[3], Some(550.0));
        assert!(stream.last_inline_replay.is_none());

        // 5) Final Continuation never samples kind 3 and leaves no inline timing.
        let mut cont = TestPrompt::continuation_hit(5, 149_992, 149_920);
        assert_eq!(run_unit(&mut cont, &mut V41Prefill::new(), ONE_CALL).unwrap(), Some(5));
        assert_eq!(cont.times.us_per_row[3], None);
        assert!(cont.times.us_per_row[4].is_some());
        assert!(cont.last_inline_replay.is_none());

        // 6) Aborted inline replay (ClientGone) does not observe either kind or leak timing.
        let mut cancelled = TestPrompt::encoder_hit(6, 127_139, 126_919);
        cancelled.encoder_duration = Duration::from_millis(11);
        cancelled.replay_duration = Duration::from_millis(74);
        cancelled.disconnect_after_encoder = true;
        let err = run_unit(&mut cancelled, &mut V41Prefill::new(), ONE_CALL).unwrap_err();
        assert!(err.downcast_ref::<super::ClientGone>().is_some());
        assert_eq!(cancelled.times.us_per_row, [None; 5]);
        assert!(cancelled.last_inline_replay.is_none());
    }

    /// Review #4844: every V4.1 prefill GPU unit offers `GpuTurn` once (never
    /// skipped on standalone `DecoderReplay`, never duplicated across `ONE_CALL`
    /// or `ChunkBudget::WHOLE`), and unit-level `SchedulerMedia::offer` waits are
    /// excluded from `PrefillQueue::round_with` debt without any outer wrapper offer.
    #[test]
    fn v41_prefill_units_offer_gpu_turn_once_per_pass_and_exclude_wait() {
        use crate::shared::gpu_turn::{GpuTurn, SchedulerMedia};
        use crate::shared::prefill_share::{run_to_end, run_unit, Chunk, PrefillQueue};
        use std::sync::{Arc, mpsc};

        struct TurnPrompt<'a> {
            inner: TestPrompt,
            media: &'a SchedulerMedia<'a>,
            offers: std::cell::Cell<usize>,
            sidecar_on_offer: Option<Box<dyn FnMut(usize)>>,
        }
        impl<'a> TurnPrompt<'a> {
            fn new(inner: TestPrompt, media: &'a SchedulerMedia<'a>) -> Self {
                Self { inner, media, offers: std::cell::Cell::new(0), sidecar_on_offer: None }
            }
            fn do_offer(&mut self) -> Result<()> {
                let n = self.offers.get() + 1;
                self.offers.set(n);
                if let Some(hook) = self.sidecar_on_offer.as_mut() {
                    hook(n);
                }
                self.media.offer(|| Ok(()))
            }
        }
        impl V41Executor for TurnPrompt<'_> {
            type Suffix = std::rc::Rc<()>;
            type Output = usize;
            fn tokens_len(&self) -> usize { self.inner.tokens_len() }
            fn probe(&self) -> &ProbeRef { self.inner.probe() }
            fn initialize(&mut self, cursor: &mut V41Prefill<Self::Suffix>) -> Result<()> {
                self.inner.initialize(cursor)
            }
            fn before_unit(&mut self, unit: &V41Unit) -> Result<()> { self.inner.before_unit(unit) }
            fn run_encoder_part(&mut self, range: &Range<usize>, replay_chunk: bool, suffix: &mut Self::Suffix) -> Result<()> {
                ensure!(!self.inner.closed.get(), super::ClientGone);
                self.do_offer()?;
                self.inner.run_encoder_part(range, replay_chunk, suffix)
            }
            fn run_encoder_stream(&mut self, ranges: &[Range<usize>], suffix: &mut Self::Suffix) -> Result<()> {
                let span = ranges.first().unwrap().start..ranges.last().unwrap().end;
                let step = self.inner.waves * self.inner.chunk_rows;
                for start in span.clone().step_by(step) {
                    ensure!(!self.inner.closed.get(), super::ClientGone);
                    self.do_offer()?;
                    let _ = start;
                }
                self.inner.run_encoder_stream(ranges, suffix)
            }
            fn run_decoder_replay(&mut self, suffix: &Self::Suffix) -> Result<usize> {
                self.inner.run_decoder_replay(suffix)
            }
            fn run_continuation(&mut self, range: &Range<usize>) -> Result<usize> {
                for start in range.clone().step_by(self.inner.chunk_rows) {
                    ensure!(!self.inner.closed.get(), super::ClientGone);
                    self.do_offer()?;
                    let _ = start;
                }
                self.inner.run_continuation(range)
            }
            fn offer_turn(&mut self) -> Result<()> { self.do_offer() }
            fn tick_inline_replay(&mut self) { self.inner.tick_inline_replay(); }
        }
        impl PrefillDriver for TurnPrompt<'_> {
            type Cursor = V41Prefill<std::rc::Rc<()>>;
            type Unit = V41Unit;
            type Output = usize;
            fn plan(&self, cursor: &Self::Cursor, budget: ChunkBudget) -> Result<PrefillUnit<V41Unit>> {
                self.inner.plan(cursor, budget)
            }
            fn execute(&mut self, cursor: &mut Self::Cursor, unit: &PrefillUnit<V41Unit>) -> Result<Option<usize>> {
                let (out, _) = execute_v41_unit(self, cursor, unit)?;
                Ok(out)
            }
            fn observe(&mut self, _: &PrefillUnit<V41Unit>, _: Duration) {}
            fn abort_and_drain(&mut self, _: &mut Self::Cursor) -> Result<()> { Ok(()) }
        }

        let turn = Arc::new(GpuTurn::new());
        let media = SchedulerMedia::new(Some(&turn)).unwrap();

        // 1. Standalone DecoderReplay executes offer_turn() exactly once.
        let mut standalone = TurnPrompt::new(TestPrompt::cold(1, 20_000), &media);
        let mut cursor = V41Prefill {
            state: PrefillState::Encoder { suffix: standalone.inner.suffix_pool.clone(), next: 20_000, replay_end: 0, streamed: true },
        };
        assert_eq!(run_unit(&mut standalone, &mut cursor, ONE_CALL).unwrap(), Some(1));
        assert_eq!(standalone.offers.get(), 1, "standalone DecoderReplay must offer exactly once");

        // 2. Multi-call Stream (20,000 tokens = 3 stream calls + 1 inline DecoderReplay = 4 GPU passes):
        //    identical 4 offers under both ONE_CALL and run_to_end(WHOLE).
        for whole in [false, true] {
            let mut stream = TurnPrompt::new(TestPrompt::cold(2, 20_000), &media);
            let mut cursor = V41Prefill::new();
            if whole {
                assert_eq!(run_to_end(&mut stream, &mut cursor).unwrap(), 2);
            } else {
                while run_unit(&mut stream, &mut cursor, ONE_CALL).unwrap().is_none() {}
            }
            assert_eq!(stream.offers.get(), 4, "whole={whole}: 3 stream calls + 1 inline replay = 4 offers");
        }

        // 3. Single (1 encoder_part + 1 inline replay = 2 offers) and Continuation (2 chunks = 2 offers).
        let mut single = TurnPrompt::new(TestPrompt::cold(3, 900), &media);
        assert_eq!(run_unit(&mut single, &mut V41Prefill::new(), ONE_CALL).unwrap(), Some(3));
        assert_eq!(single.offers.get(), 2);

        let mut cont = TurnPrompt::new(TestPrompt::continuation_hit(4, 5_000, 1_000), &media);
        assert_eq!(run_to_end(&mut cont, &mut V41Prefill::new()).unwrap(), 4);
        assert_eq!(cont.offers.get(), 2);

        // 4. PrefillQueue::round_with without any outer round.offer(): unit-level offer
        //    grants GpuTurn::media() to a waiting sidecar and excludes the 25ms wait from debt.
        let (tx, rx) = mpsc::channel();
        let sidecar_handle = std::rc::Rc::new(RefCell::new(None::<std::thread::JoinHandle<()>>));
        let sidecar_slot = std::rc::Rc::clone(&sidecar_handle);
        let turn_for_hook = Arc::clone(&turn);
        let mut queued_prompt = TurnPrompt::new(TestPrompt::cold(5, 20_000), &media);
        queued_prompt.sidecar_on_offer = Some(Box::new(move |n| {
            if n == 1 {
                let t = Arc::clone(&turn_for_hook);
                let tx = tx.clone();
                *sidecar_slot.borrow_mut() = Some(std::thread::spawn(move || {
                    let _g = t.media();
                    std::thread::sleep(Duration::from_millis(25));
                    tx.send("ran").unwrap();
                }));
                while !turn_for_hook.has_waiters() { std::thread::yield_now(); }
            }
        }));
        let mut q = PrefillQueue::new(0.5);
        q.push((queued_prompt, V41Prefill::new()));
        let mut unit_offers = 0usize;
        let finished = q.round_with(media.prefill_excluded(), &mut unit_offers, |_, _| Ok(()), |count, (driver, cursor)| {
            let before = driver.offers.get();
            let out = run_unit(driver, cursor, ONE_CALL)?;
            *count += driver.offers.get() - before;
            Ok(if out.is_some() { Chunk::Done } else { Chunk::More })
        }).unwrap();
        assert!(finished.is_empty());
        assert_eq!(unit_offers, 1, "one non-final stream chunk must offer exactly once");
        assert_eq!(rx.recv_timeout(Duration::from_secs(5)), Ok("ran"));
        sidecar_handle.borrow_mut().take().unwrap().join().unwrap();
        q.settle(true);
        assert!(
            q.decode_seconds() < 0.02,
            "25ms unit-level sidecar wait must be excluded from decode_seconds(), got {}",
            q.decode_seconds()
        );
    }
}

#[cfg(test)]
pub use super::scheduler::exercise_distributed_decode;

/// The next call's units over the rest of `span`, cut exactly as that call
/// will cut them ([`stream_units`] of up to `waves` units of `chunk_rows`): the
/// rows whose Engram gathers the current call's last units prefetch.
fn lookahead(span: Range<usize>, chunk_rows: usize, waves: usize) -> Result<Vec<Range<usize>>> {
    if span.is_empty() { return Ok(Vec::new()); }
    let rows = span.len().min(waves.max(1) * chunk_rows.max(1));
    Ok(stream_units(rows, chunk_rows.max(1), waves.max(1))?.into_iter()
        .map(|unit| span.start + unit.start..span.start + unit.end).collect())
}

#[cfg(test)]
mod stream_tests {
    /// A call's last units prefetch the next call's first units (#762 window
    /// cycles; prof39: each cycle's first Engram layer-1 gathers waited
    /// 40-150 ms cold, ~2.3 s of a 64K prefill on max).
    #[test]
    fn engram_look_ahead_units_follow_the_encoder_cut() {
        let plan = super::prompt_units(100, 100, 100 + 8256 + 4000, 2752, 3).unwrap();
        assert_eq!(plan.depth, 3);
        assert_eq!(plan.ends[..3], [100 + 2752, 100 + 5504, 100 + 8256]);
        assert_eq!(*plan.ends.last().unwrap(), 100 + 8256 + 4000);
        assert!(plan.ends.windows(2).all(|w| w[0] < w[1]));
        // An encoder-prefix replay runs first; the stream cut starts at its end.
        let replay = super::prompt_units(400 - 128, 400, 400 + 8256, 2752, 3).unwrap();
        assert_eq!(replay.ends[..4], [400, 400 + 2752, 400 + 5504, 400 + 8256]);
        // Calls: the replay window, then each stream call's units.
        assert_eq!(replay.calls, [0, 1]);
        assert_eq!(plan.calls, [0, 3]);
    }

    #[test]
    fn calls_look_ahead_at_the_next_calls_first_units() {
        assert_eq!(super::lookahead(8256..20000, 2752, 3).unwrap(), [8256..11008, 11008..13760, 13760..16512]);
        assert!(super::lookahead(9000..9000, 2752, 3).unwrap().is_empty());
        // A partial tail is cut as the tail call cuts it, not at the first unit's width.
        for rows in [2400, 6000] {
            let tail = super::lookahead(8256..8256 + rows, 2752, 3).unwrap();
            assert_eq!(tail, super::stream_units(rows, 2752, 3).unwrap().into_iter()
                .map(|unit| 8256 + unit.start..8256 + unit.end).collect::<Vec<_>>());
            assert_eq!(tail.last().unwrap().end, 8256 + rows);
        }
    }
}

#[cfg(test)]
mod unit_exit_tests {
    /// Final-review regressions, at the source of each exit path:
    /// D1 the lent prefill link returns on every exit (nothing fallible
    /// between its take and the loop whose errors land in `result`);
    /// C4 every units call resets its slots' windows in `Drop`;
    /// C2 the layer-20 boundary releases the lane's guarded scratch.
    #[test]
    fn units_exits_return_the_link_reset_windows_and_release_boundary_scratch() {
        let step = include_str!("prefill_target.rs");
        let take = step.find("let mut link = P::take_link(").unwrap();
        let take = take + step[take..].find(";\n").unwrap() + 1;
        let restore = step[take..].find("P::restore_link(&mut self.prefill.slots[0].1, link)").unwrap() + take;
        let between = &step[take..restore];
        let loop_start = between.find("let result = run_steps(").unwrap();
        assert!(!between[..loop_start].contains('?'), "a fallible step between taking and lending the link (D1)");
        for (name, source) in [("1 RTX", include_str!("../v41_target_pass/encoder_units.rs")),
            ("2 RTX", include_str!("../v41_target_pass/distributed/encoder_units.rs"))] {
            let drop_impl = &source[source.find("impl Drop for UnitHooks").unwrap()..];
            let drop_body = &drop_impl[..drop_impl.find("\n}\n").unwrap()];
            assert!(drop_body.contains("select_window(") && drop_body.contains("RowWindow::NONE"),
                "{name}: UnitHooks::drop must reset every slot's window (C4)");
        }
        let one = include_str!("../v41_target_pass/encoder_units.rs");
        let end = &one[one.find("async fn end_unit_inner").unwrap()..];
        let end = &end[..end.find("\n    }\n").unwrap()];
        assert!(end.find("publish_encoder_boundary").unwrap() < end.find("lane.release_scratch()").unwrap(),
            "1 RTX: the boundary must release the lane's scratch after its publication (C2)");
        let two = include_str!("../v41_target_pass/distributed.rs");
        let finish = &two[two.find("async unsafe fn finish_encoder_stage").unwrap()..];
        let finish = &finish[..finish.find("\n    }\n").unwrap()];
        assert!(finish.find("finish_decoder_source").unwrap() < finish.find("lane.release_scratch()").unwrap(),
            "2 RTX: the boundary must release the lane's scratch after its production (C2)");
    }

    /// Review 1.1 (v41-final-deltas): remote layers always download their
    /// routes to the router ring, and a router refuses a window change while
    /// its ring is undrained. So every pass and unit settles its rings: 2 RTX
    /// units drain at commit as 1 RTX units do, both distributed pass exits
    /// drain a success and discard a failure (no success-only guard), the
    /// units' Drop discards before it resets the windows, and the router's
    /// discard lets its ring copies finish before the ring is reused.
    #[test]
    fn route_rings_settle_on_every_unit_and_pass_exit() {
        fn body<'s>(source: &'s str, start: &str) -> &'s str {
            let at = &source[source.find(start).unwrap_or_else(|| panic!("{start}"))..];
            &at[..at.find("\n    }\n").unwrap()]
        }
        let one = include_str!("../v41_target_pass/encoder_units.rs");
        let two = include_str!("../v41_target_pass/distributed/encoder_units.rs");
        let commit = body(one, "async fn commit_unit(");
        assert!(commit.find("drain_route_ring()").unwrap() < commit.find("commit_unit_inner").unwrap(), "1 RTX: {commit}");
        let commit = body(two, "async fn commit_unit(");
        assert!(commit.find("drain_route_rings()").is_some_and(|at| at < commit.find("commit_unit_inner").unwrap()),
            "2 RTX units must drain their route rings before committing: {commit}");
        let drop_impl = &two[two.find("impl Drop for UnitHooks").unwrap()..];
        let drop_body = &drop_impl[..drop_impl.find("\n}\n").unwrap()];
        assert!(drop_body.find("discard_route_rings()").is_some_and(|at| at < drop_body.find("RowWindow::NONE").unwrap()),
            "2 RTX: a failed or cancelled unit's captures are dropped before the window reset: {drop_body}");
        let pass = include_str!("../v41_target_pass/distributed.rs");
        let execute = body(pass, "pub async unsafe fn execute(");
        assert_eq!(execute.matches("self.settle_route_rings(result)").count(), 2, "{execute}");
        assert!(!execute.contains("if result.is_ok() { self.drain_route_rings()"), "{execute}");
        let settle = body(pass, "fn settle_route_rings(");
        assert!(settle.contains("self.discard_route_rings()?"), "{settle}");
        let router = include_str!("../v41_backbone_router.rs");
        let discard = body(router, "pub fn discard_ring(");
        assert!(discard.find("self.synchronize()?").unwrap() < discard.find("self.ring_pending.clear()").unwrap(), "{discard}");
    }

    /// `PrefillSlots::drop` must retire every Spark link (destroying its QPs
    /// and dma-buf request-plane registrations) before any slot's `TargetPass`
    /// drops its shared `BackboneRouterStorage` — including 1-wave configs
    /// where slot 0 holds the sole `Rc<BackboneRouterStorage>`.
    #[test]
    fn prefill_slots_drop_retires_spark_links_before_router_storage() {
        let source = include_str!("prefill_target.rs");
        let drop_impl = &source[source.find("impl<'a, P: PrefillTarget<'a>> Drop for PrefillSlots").unwrap()..];
        let drop_body = &drop_impl[..drop_impl.find("\n}\n").unwrap()];
        assert!(drop_body.contains("P::retire_link(transport)"), "{drop_body}");
        let coord = include_str!("../v41_experts/coordinator.rs");
        let retire = &coord[coord.find("pub fn retire_link(&mut self)").unwrap()..];
        let retire = &retire[..retire.find("\n    }\n").unwrap()];
        assert!(retire.find("link.close_exchange()").unwrap() < retire.find("self.synchronize()").unwrap());
        assert!(retire.find("self.synchronize()").unwrap() < retire.find("drop(self.link.take())").unwrap());
        // Decode lanes also declare `pass` before `transport` so `transport` drops first.
        for (name, serve) in [("1 RTX", include_str!("../v41_native_serve.rs")),
            ("2 RTX", include_str!("distributed.rs"))] {
            let pass_at = serve.find("let mut pass =").unwrap_or_else(|| panic!("{name}: pass"));
            let transport_at = serve.find("let mut transport = decode_transport").unwrap_or_else(|| panic!("{name}: transport"));
            assert!(pass_at < transport_at, "{name}: decode transport must drop before pass");
        }
    }
}
