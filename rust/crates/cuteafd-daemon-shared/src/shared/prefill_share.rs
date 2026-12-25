//! Prefill rounds that leave running streams a share of the time, shared by
//! every family's serve loop (GLM 5.3, GLM 5.3 Flash, MiMo, Qwen 3.8, V4).
//!
//! A serve loop used to prefill a whole prompt when it admitted it, so a long
//! prompt stalled every stream for its whole prefill (a 64K prompt: tens of
//! seconds without a token). Here admitted prompts wait in a [`PrefillQueue`]
//! and prefill in rounds: each waiting prompt runs one chunk (one engine
//! prefill call, a lane wave where the family pipelines lanes) in arrival
//! order, until the round has spent [`ROUND_S`]. After a round of `t` seconds
//! the running requests are owed `t * share / (1 - share)` seconds of decode
//! steps (one step at least) before the next round, so a stream keeps about
//! `share` of its rate while a long prompt prefills and the prompt takes about
//! `1 / (1 - share)` times as long. Nothing is owed while nothing decodes or
//! nothing waits.
//!
//! Share 0 is the previous rule: a round prefills every waiting prompt whole
//! before the next step. What a chunk computes never changes: a prompt's
//! chunks are cut at the same rows; only when other sequences step moves.
//!
//! Rotating every waiting prompt one chunk at a time is processor sharing: a
//! burst of equal long prompts all finish near the end of the burst (sixteen
//! 8.6K Ling prompts, #790: median first token 41.6 s of a 47 s burst). A
//! queue built [`PrefillQueue::shortest_first`] orders instead: each step of
//! a round runs the waiting prompt with the fewest rows left (ties to the
//! oldest), which may be the prompt that just ran, so prompts finish one
//! after another and short ones still pass long ones. The oldest waiting
//! prompt still runs a chunk in every round, so no prompt starves behind a
//! stream of shorter ones.
//! After Hugh Madden's glm53f-afd decode share (MIT, v1.1.0 49392af).
use super::probe::{self, ProbeRef};
use anyhow::Result;
use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::time::{Duration, Instant};

/// A soft time/row limit: the next indivisible family unit always runs.
#[derive(Clone, Copy, Debug)]
pub struct ChunkBudget {
    pub target: Option<Duration>,
    pub row_cap: usize,
}

impl ChunkBudget {
    pub const WHOLE: Self = Self { target: None, row_cap: usize::MAX };
}

/// A legal, drained boundary chosen by the family, not a generic row split.
pub struct PrefillUnit<U> {
    pub work: U,
    pub rows: usize,
    pub estimate: Duration,
    pub finalizes: bool,
}

pub trait PrefillDriver {
    type Cursor;
    type Unit;
    type Output;
    /// The next legal unit within `budget` (always at least one indivisible unit).
    fn plan(&self, cursor: &Self::Cursor, budget: ChunkBudget) -> Result<PrefillUnit<Self::Unit>>;
    /// Run one unit to drained, committed completion; `Some` finishes the prompt.
    fn execute(&mut self, cursor: &mut Self::Cursor, unit: &PrefillUnit<Self::Unit>) -> Result<Option<Self::Output>>;
    fn observe(&mut self, unit: &PrefillUnit<Self::Unit>, took: Duration);
    /// After a failed unit, drain queued work and leave the request releasable.
    fn abort_and_drain(&mut self, cursor: &mut Self::Cursor) -> Result<()>;
}

/// Plan, execute and observe one unit; preserve the original error if cleanup fails.
pub fn run_unit<D: PrefillDriver>(driver: &mut D, cursor: &mut D::Cursor,
    budget: ChunkBudget) -> Result<Option<D::Output>> {
    let result = (|| {
        let unit = driver.plan(cursor, budget)?;
        let started = Instant::now();
        let output = driver.execute(cursor, &unit)?;
        driver.observe(&unit, started.elapsed());
        Ok(output)
    })();
    if result.is_err() {
        if let Err(error) = driver.abort_and_drain(cursor) {
            tracing::error!(%error, "draining failed prefill unit");
        }
    }
    result
}

/// Finish a prompt without imposing a time or row boundary on its units.
pub fn run_to_end<D: PrefillDriver>(driver: &mut D, cursor: &mut D::Cursor) -> Result<D::Output> {
    run_to_end_yielding(driver, cursor, || Ok(()))
}

/// Finish a prompt without imposing a time or row boundary on its units,
/// calling `between_units` at each drained boundary between units.
pub fn run_to_end_yielding<D: PrefillDriver>(
    driver: &mut D,
    cursor: &mut D::Cursor,
    mut between_units: impl FnMut() -> Result<()>,
) -> Result<D::Output> {
    let mut first = true;
    loop {
        if !first {
            between_units()?;
        }
        first = false;
        if let Some(output) = run_unit(driver, cursor, ChunkBudget::WHOLE)? { return Ok(output); }
    }
}

/// A round starts no further chunk once it has spent this long (seconds):
/// a burst of short prompts prefills in one round, a long prompt gets one
/// chunk per round.
pub const ROUND_S: f64 = 1.0;

#[derive(Debug, Clone, Copy, clap::Args)]
pub struct DecodeShareArgs {
    /// Share of the time running requests keep while prompts prefill: after
    /// a prefill round (one chunk of each waiting prompt) of t seconds they
    /// step for t * share / (1 - share) seconds. 0 prefills whole prompts
    /// before the next step (the previous behaviour).
    #[arg(long, env = "CUTEAFD_DECODE_SHARE", default_value_t = 0.2)]
    pub decode_share: f64,
}

impl DecodeShareArgs {
    pub fn queue<P>(&self) -> Result<PrefillQueue<P>> {
        anyhow::ensure!((0.0..1.0).contains(&self.decode_share),
            "--decode-share must be in [0, 1), got {}", self.decode_share);
        tracing::info!(decode_share = self.decode_share, "{}", if self.decode_share > 0.0 {
            "prefill in rounds of one chunk per prompt; running requests keep their share between rounds"
        } else {
            "prompts prefill whole before the next decode step"
        });
        Ok(PrefillQueue::new(self.decode_share))
    }
}

/// Always-on prefill-round counters.
///
/// The round is where these quantities exist, so [`PrefillQueue`] records them itself: every
/// family that prefills through the queue counts the same way, and a caller cannot forget
/// to. Three relaxed adds per round; nothing allocates.
pub mod round_stats {
    use std::sync::atomic::{AtomicU64, Ordering};

    /// One queue's counters. Serving queues share [`GLOBAL`]; a test queue is given its own
    /// ([`super::PrefillQueue::counted_by`]), so its assertions never see another test's rounds.
    pub struct RoundStats {
        /// The time rounds were charged for: their wall time less the time the caller
        /// excluded (work for non-prefill owners between chunks). Exchange included.
        round_ns: AtomicU64,
        rounds: AtomicU64,
        /// Per round, the prompts that ran at least one chunk in it (finished ones plus the
        /// ones rotated back to wait). A prompt that takes five rounds counts five times.
        prompt_rounds: AtomicU64,
    }

    pub static GLOBAL: RoundStats = RoundStats::new();

    impl RoundStats {
        pub const fn new() -> Self {
            Self { round_ns: AtomicU64::new(0), rounds: AtomicU64::new(0), prompt_rounds: AtomicU64::new(0) }
        }
        /// One round: its charged seconds and the prompts that ran a chunk in it.
        pub(super) fn record_round(&self, seconds: f64, prompts: u64) {
            self.round_ns.fetch_add((seconds.max(0.0) * 1e9) as u64, Ordering::Relaxed);
            self.rounds.fetch_add(1, Ordering::Relaxed);
            self.prompt_rounds.fetch_add(prompts, Ordering::Relaxed);
        }
        pub fn round_ns(&self) -> u64 { self.round_ns.load(Ordering::Relaxed) }
        pub fn rounds(&self) -> u64 { self.rounds.load(Ordering::Relaxed) }
        pub fn prompt_rounds(&self) -> u64 { self.prompt_rounds.load(Ordering::Relaxed) }
    }
}

/// A chunk's outcome for [`PrefillQueue::round`].
pub enum Chunk {
    /// More of the prompt remains.
    More,
    /// The prompt is prefilled.
    Done,
}

/// A family's prompt in [`PrefillQueue::round_steps`].
pub trait StepPrompt {
    fn probe(&self) -> &ProbeRef;
    /// Rows of its next chunk; 0 once the prompt is prefilled.
    fn chunk_rows(&self) -> usize;
    /// Whether that chunk may share a step with other prompts'.
    fn packs(&self) -> bool;
}

/// Runs one step, the next chunk of every prompt of `group`, and reports its rows to the probe of
/// each prompt whose chunk succeeded.
fn reported_step<P: StepPrompt>(group: &mut [P], pass: &mut impl FnMut(&mut [P]) -> Vec<Result<Chunk>>)
    -> Vec<Result<Chunk>> {
    let rows = group.iter().map(P::chunk_rows).sum();
    let outcomes = pass(group);
    if rows > 0 {
        for (prompt, _) in group.iter().zip(&outcomes).filter(|(_, outcome)| outcome.is_ok()) {
            probe::prefill_step(prompt.probe(), rows);
        }
    }
    outcomes
}

/// Admitted prompts waiting to prefill, and the decode time owed.
pub struct PrefillQueue<P> {
    waiting: VecDeque<P>,
    share: f64,
    owed: f64,
    last_round: f64,
    round_s: f64,
    /// [`Self::shortest_first`]: a prompt's rows left to prefill; `None` rotates.
    remaining: Option<fn(&P) -> usize>,
    /// Where this queue's rounds are counted.
    stats: &'static round_stats::RoundStats,
}

impl<P> PrefillQueue<P> {
    pub fn new(share: f64) -> Self {
        Self { waiting: VecDeque::new(), share, owed: 0.0, last_round: 0.0, round_s: ROUND_S, remaining: None,
            stats: &round_stats::GLOBAL }
    }

    /// Order rounds by rows left (`remaining`) instead of rotating: every step runs the
    /// waiting prompt with the fewest rows left, ties to the oldest, and groups grow in that
    /// order; once a round's time is spent the oldest prompt still runs if it has not.
    /// Unfinished prompts keep their arrival order. Chunks are cut exactly as before.
    pub fn shortest_first(mut self, remaining: fn(&P) -> usize) -> Self {
        self.remaining = Some(remaining);
        self
    }

    /// Count this queue's rounds in `stats` instead of the process counters.
    #[cfg(any(test, feature = "test-support"))]
    pub fn counted_by(mut self, stats: &'static round_stats::RoundStats) -> Self {
        self.stats = stats;
        self
    }

    /// Rounds never run out of time: a test drains a queue in one round whatever the clock does.
    #[cfg(test)]
    pub(crate) fn unbounded_rounds(mut self) -> Self {
        self.round_s = f64::INFINITY;
        self
    }

    /// Limit a family round to one completed wave without changing its row plan.
    pub fn one_wave_rounds(mut self) -> Self {
        self.round_s = 0.0;
        self
    }

    /// Independent decode lanes stop at a completed boundary after this debt.
    pub fn decode_seconds(&self) -> f64 { self.owed.max(0.0) }

    pub fn len(&self) -> usize {
        self.waiting.len()
    }

    pub fn is_empty(&self) -> bool {
        self.waiting.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = &P> {
        self.waiting.iter()
    }

    pub fn iter_mut(&mut self) -> impl Iterator<Item = &mut P> {
        self.waiting.iter_mut()
    }

    pub fn push(&mut self, prompt: P) {
        self.waiting.push_back(prompt);
    }

    /// Whether the loop runs a prefill round before its next step: something
    /// waits and the running requests (if any) are owed nothing.
    pub fn due(&self, decoding: bool) -> bool {
        !self.waiting.is_empty() && (!decoding || self.share == 0.0 || self.owed <= 0.0)
    }

    /// One prefill round. `chunk` prefills the prompt's next chunk. With
    /// share 0 every waiting prompt runs to its end; otherwise each gets one
    /// chunk at most, in arrival order, until the round has spent
    /// [`ROUND_S`], and prompts that ran go behind those that did not.
    /// Returns the prompts that finished (`Ok`) or failed (`Err`); call
    /// [`Self::settle`] once the finished ones joined the running requests.
    pub fn round(&mut self, chunk: impl FnMut(&mut P) -> Result<Chunk>) -> Vec<(P, Result<()>)> {
        self.round_since(Instant::now(), &Cell::default(), chunk)
    }

    /// `excluded` tracks time spent on non-prefill owners between chunks of this round.
    #[cfg(test)]
    pub fn round_excluding(&mut self, excluded: &Cell<Duration>, chunk: impl FnMut(&mut P) -> Result<Chunk>)
        -> Vec<(P, Result<()>)> {
        self.round_since(Instant::now(), excluded, chunk)
    }

    /// [`Self::round`] after `prepare` (e.g. a family's packed pass over the
    /// waiting prompts) inside the same timed window: its time counts toward
    /// the round, so the running requests are owed their share of it too, while
    /// `excluded` tracks time spent on non-prefill owners (e.g. a co-resident
    /// media/sidecar `GpuTurn`) between chunks.
    /// `context` is lent to both steps in turn. A `prepare` error ends the
    /// round before any chunk runs.
    pub fn round_with<C>(&mut self, excluded: &Cell<Duration>, context: &mut C,
        prepare: impl FnOnce(&mut C, &mut Self) -> Result<()>,
        mut chunk: impl FnMut(&mut C, &mut P) -> Result<Chunk>) -> Result<Vec<(P, Result<()>)>> {
        let started = Instant::now();
        prepare(context, self)?;
        Ok(self.round_since(started, excluded, |prompt| chunk(context, prompt)))
    }

    fn round_since(&mut self, started: Instant, excluded: &Cell<Duration>, mut chunk: impl FnMut(&mut P) -> Result<Chunk>) -> Vec<(P, Result<()>)> {
        if let Some(remaining) = self.remaining {
            return self.round_ordered(started, excluded, 1, remaining, |_, _| false,
                |group| group.iter_mut().map(&mut chunk).collect());
        }
        let whole = self.share == 0.0;
        let mut out = Vec::new();
        let mut ran = VecDeque::new();
        while let Some(mut prompt) = self.waiting.pop_front() {
            if !whole && (!ran.is_empty() || !out.is_empty()) && started.elapsed().saturating_sub(excluded.get()).as_secs_f64() >= self.round_s {
                self.waiting.push_front(prompt);
                break;
            }
            loop {
                match chunk(&mut prompt) {
                    Ok(Chunk::Done) => out.push((prompt, Ok(()))),
                    Ok(Chunk::More) if whole => continue,
                    Ok(Chunk::More) => ran.push_back(prompt),
                    Err(error) => out.push((prompt, Err(error))),
                }
                break;
            }
        }
        let prompts = (out.len() + ran.len()) as u64;
        self.waiting.extend(ran);
        self.last_round = started.elapsed().saturating_sub(excluded.get()).as_secs_f64();
        self.stats.record_round(self.last_round, prompts);
        out
    }

    /// Opt-in adjacent pairing. The oldest prompt always runs; its immediate
    /// neighbour joins only when `eligible` accepts both. `chunk` receives one
    /// or two prompts and returns their independent outcomes (the second is
    /// ignored for a singleton). No prompt is pulled past an ineligible one.
    /// A pair consumes one elapsed-time budget, with one chunk per member.
    pub fn round_pairs(&mut self, eligible: impl Fn(&P, &P) -> bool,
        mut chunk: impl FnMut(&mut [P]) -> [Result<Chunk>; 2]) -> Vec<(P, Result<()>)> {
        let started = Instant::now();
        if let Some(remaining) = self.remaining {
            return self.round_ordered(started, &Cell::default(), 2, remaining, |group, next| eligible(&group[0], next),
                |group| chunk(group).into_iter().take(group.len()).collect());
        }
        let whole = self.share == 0.0;
        let mut out = Vec::new();
        let mut ran = VecDeque::new();
        let mut steps = 0;
        while !self.waiting.is_empty() {
            if !whole && steps > 0 && started.elapsed().as_secs_f64() >= self.round_s { break; }
            let mut batch = vec![self.waiting.pop_front().expect("nonempty prefill queue")];
            if self.waiting.front().is_some_and(|next| eligible(&batch[0], next)) {
                batch.push(self.waiting.pop_front().expect("eligible adjacent prompt"));
            }
            let outcomes = chunk(&mut batch);
            let mut unfinished = Vec::new();
            for (prompt, outcome) in batch.into_iter().zip(outcomes) {
                match outcome {
                    Ok(Chunk::Done) => out.push((prompt, Ok(()))),
                    Ok(Chunk::More) if whole => unfinished.push(prompt),
                    Ok(Chunk::More) => ran.push_back(prompt),
                    Err(error) => out.push((prompt, Err(error))),
                }
            }
            // Share zero finishes the oldest requests before admitting another
            // chunk group. Positive share rotates them behind unserved prompts.
            for prompt in unfinished.into_iter().rev() { self.waiting.push_front(prompt); }
            steps += 1;
        }
        let prompts = (out.len() + ran.len()) as u64;
        self.waiting.extend(ran);
        self.last_round = started.elapsed().as_secs_f64();
        self.stats.record_round(self.last_round, prompts);
        out
    }

    /// Greedily pack only already-queued adjacent chunks into the admitted unit.
    /// `rows` returns None for a member that must use the singleton path. Family
    /// resource checks can further bound taps/tables without adding a wait policy.
    #[cfg(test)]
    pub fn round_packed(&mut self, cap: usize, most: usize, rows: impl Fn(&P) -> Option<usize>,
        fits: impl Fn(&[P], &P) -> bool,
        chunk: impl FnMut(&mut [P]) -> Vec<Result<Chunk>>) -> Vec<(P, Result<()>)> {
        self.round_packed_excluding(cap, most, &Cell::default(), rows, fits, chunk)
    }

    pub fn round_packed_excluding(&mut self, cap: usize, most: usize, excluded: &Cell<Duration>,
        rows: impl Fn(&P) -> Option<usize>, fits: impl Fn(&[P], &P) -> bool,
        chunk: impl FnMut(&mut [P]) -> Vec<Result<Chunk>>) -> Vec<(P, Result<()>)> {
        self.round_groups_excluding(most, excluded, |group, next| {
            group.iter().chain([next]).try_fold(0usize, |total, p|
                rows(p).filter(|&n| n > 0).and_then(|n| total.checked_add(n)))
                .is_some_and(|total| total <= cap) && fits(group, next)
        }, chunk)
    }

    /// [`Self::round_packed_excluding`] in reported steps: `pass` gets either a group whose members
    /// all pack, or one prompt.
    pub fn round_steps(&mut self, cap: usize, most: usize, excluded: &Cell<Duration>, fits: impl Fn(&[P], &P) -> bool,
        mut pass: impl FnMut(&mut [P]) -> Vec<Result<Chunk>>) -> Vec<(P, Result<()>)> where P: StepPrompt {
        self.round_packed_excluding(cap, most, excluded, |p| p.packs().then(|| p.chunk_rows()), fits, |group| {
            // A client may have left since the group formed.
            if group.iter().all(P::packs) { return reported_step(group, &mut pass); }
            group.chunks_mut(1).flat_map(|alone| reported_step(alone, &mut pass)).collect()
        })
    }

    /// Opt-in groups of adjacent prompts, [`Self::round_pairs`] for up to `most`: the oldest
    /// prompt always runs; each next one joins while `eligible(group, next)` accepts it. `chunk`
    /// receives the group and returns one outcome per member (a member without one fails). No
    /// prompt is pulled past an ineligible one. A group consumes one elapsed-time budget, with
    /// one chunk per member; with share 0 unfinished members go back to the front.
    #[cfg(any(test, feature = "test-support"))]
    pub fn round_groups(&mut self, most: usize, eligible: impl Fn(&[P], &P) -> bool,
        chunk: impl FnMut(&mut [P]) -> Vec<Result<Chunk>>) -> Vec<(P, Result<()>)> {
        self.round_groups_excluding(most, &Cell::default(), eligible, chunk)
    }

    fn round_groups_excluding(&mut self, most: usize, excluded: &Cell<Duration>, eligible: impl Fn(&[P], &P) -> bool,
        mut chunk: impl FnMut(&mut [P]) -> Vec<Result<Chunk>>) -> Vec<(P, Result<()>)> {
        let started = Instant::now();
        if let Some(remaining) = self.remaining {
            return self.round_ordered(started, excluded, most, remaining, eligible, chunk);
        }
        let whole = self.share == 0.0;
        let mut out = Vec::new();
        let mut ran = VecDeque::new();
        let mut steps = 0;
        while !self.waiting.is_empty() {
            if !whole && steps > 0 && started.elapsed().saturating_sub(excluded.get()).as_secs_f64() >= self.round_s { break; }
            let mut group = vec![self.waiting.pop_front().expect("nonempty prefill queue")];
            while group.len() < most && self.waiting.front().is_some_and(|next| eligible(&group, next)) {
                group.push(self.waiting.pop_front().expect("eligible adjacent prompt"));
            }
            let mut outcomes = chunk(&mut group).into_iter();
            let mut unfinished = Vec::new();
            for prompt in group {
                match outcomes.next().unwrap_or_else(|| Err(anyhow::anyhow!("a prefill group gave no outcome"))) {
                    Ok(Chunk::Done) => out.push((prompt, Ok(()))),
                    Ok(Chunk::More) if whole => unfinished.push(prompt),
                    Ok(Chunk::More) => ran.push_back(prompt),
                    Err(error) => out.push((prompt, Err(error))),
                }
            }
            for prompt in unfinished.into_iter().rev() { self.waiting.push_front(prompt); }
            steps += 1;
        }
        let prompts = (out.len() + ran.len()) as u64;
        self.waiting.extend(ran);
        self.last_round = started.elapsed().saturating_sub(excluded.get()).as_secs_f64();
        self.stats.record_round(self.last_round, prompts);
        out
    }

    /// A [`Self::shortest_first`] round. Each step's group starts with the prompt with the
    /// fewest rows left (ties to the oldest) and grows in that order while `eligible`, never
    /// past an ineligible prompt. Once the round's time is spent it starts no further group,
    /// except one led by the oldest prompt if that has not run yet. Prompts sit in arrival
    /// order in `pool`; one taken for a step returns to its own index unless it finished.
    fn round_ordered(&mut self, started: Instant, excluded: &Cell<Duration>, most: usize,
        remaining: fn(&P) -> usize, eligible: impl Fn(&[P], &P) -> bool,
        mut chunk: impl FnMut(&mut [P]) -> Vec<Result<Chunk>>) -> Vec<(P, Result<()>)> {
        let whole = self.share == 0.0;
        let mut pool: Vec<Option<P>> = self.waiting.drain(..).map(Some).collect();
        let mut ran = vec![false; pool.len()];
        let mut out = Vec::new();
        let mut steps = 0;
        // Each live prompt's (rows left, index), refilled every step in one buffer.
        let mut keyed: Vec<(usize, usize)> = Vec::with_capacity(pool.len());
        loop {
            // Rows left are read once per step: a key may change between reads (a client
            // leaving), and the sort needs one consistent order. Ties go to the oldest.
            keyed.clear();
            keyed.extend((0..pool.len()).filter_map(|i| pool[i].as_ref().map(|prompt| (remaining(prompt), i))));
            if keyed.is_empty() { break; }
            let spent = !whole && steps > 0
                && started.elapsed().saturating_sub(excluded.get()).as_secs_f64() >= self.round_s;
            // Index 0 is the oldest prompt of the round; it is gone only once it finished.
            if spent && ran[0] { break; }
            keyed.sort_unstable();
            let lead = if spent { 0 } else { keyed[0].1 };
            let mut members = vec![lead];
            let mut group = vec![pool[lead].take().expect("live prompt")];
            for &(_, next) in keyed.iter().filter(|&&(_, i)| i != lead) {
                if group.len() >= most || !eligible(&group, pool[next].as_ref().expect("live prompt")) { break; }
                group.push(pool[next].take().expect("live prompt"));
                members.push(next);
            }
            let mut outcomes = chunk(&mut group).into_iter();
            for (index, prompt) in members.into_iter().zip(group) {
                ran[index] = true;
                match outcomes.next().unwrap_or_else(|| Err(anyhow::anyhow!("a prefill group gave no outcome"))) {
                    Ok(Chunk::Done) => out.push((prompt, Ok(()))),
                    Ok(Chunk::More) => pool[index] = Some(prompt),
                    Err(error) => out.push((prompt, Err(error))),
                }
            }
            steps += 1;
        }
        let prompts = (out.len() + (0..pool.len()).filter(|&i| ran[i] && pool[i].is_some()).count()) as u64;
        self.waiting.extend(pool.into_iter().flatten());
        self.last_round = started.elapsed().saturating_sub(excluded.get()).as_secs_f64();
        self.stats.record_round(self.last_round, prompts);
        out
    }

    /// After a round: the running requests are owed their share of its time
    /// while prompts still wait.
    pub fn settle(&mut self, decoding: bool) {
        self.owed = if decoding && !self.waiting.is_empty() {
            self.last_round * self.share / (1.0 - self.share)
        } else {
            0.0
        };
    }

    /// A step (drafting, verify, streaming) took `seconds`.
    pub fn stepped(&mut self, seconds: f64) {
        self.owed -= seconds;
    }

    /// Prompts waiting, for cleanup when the loop fails.
    pub fn drain(&mut self) -> impl Iterator<Item = P> + '_ {
        self.waiting.drain(..)
    }
}

/// Runs `f` with the engine's phase profile isolated: returns the phases `f`
/// added and leaves the profile as it was (decode steps between a prompt's
/// chunks keep their own phases).
pub fn isolated_phases<const N: usize, R>(profile: &RefCell<[f64; N]>, f: impl FnOnce() -> R)
    -> (R, [f64; N]) {
    let before = std::mem::replace(&mut *profile.borrow_mut(), [0.0; N]);
    let result = f();
    let mine = std::mem::replace(&mut *profile.borrow_mut(), before);
    (result, mine)
}

pub fn add_phases<const N: usize>(total: &mut [f64; N], phases: [f64; N]) {
    for (t, p) in total.iter_mut().zip(phases) {
        *t += p;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct FakeDriver {
        fail_plan: bool,
        fail_execute: bool,
        fail_abort: bool,
        log: Vec<&'static str>,
    }

    impl PrefillDriver for FakeDriver {
        type Cursor = usize;
        type Unit = usize;
        type Output = usize;
        fn plan(&self, cursor: &usize, budget: ChunkBudget) -> Result<PrefillUnit<usize>> {
            anyhow::ensure!(!self.fail_plan, "plan failed");
            let rows = if budget.target.is_none() { (*cursor).min(3) } else { budget.row_cap.max(1).min(*cursor) };
            Ok(PrefillUnit { work: rows, rows, estimate: Duration::from_micros(rows as u64), finalizes: rows == *cursor })
        }
        fn execute(&mut self, cursor: &mut usize, unit: &PrefillUnit<usize>) -> Result<Option<usize>> {
            self.log.push("execute");
            anyhow::ensure!(!self.fail_execute, "execute failed");
            assert_eq!(unit.rows, unit.work);
            assert_eq!(unit.estimate, Duration::from_micros(unit.rows as u64));
            *cursor -= unit.work;
            assert_eq!(unit.finalizes, *cursor == 0);
            Ok(unit.finalizes.then_some(42))
        }
        fn observe(&mut self, _unit: &PrefillUnit<usize>, _took: Duration) { self.log.push("observe"); }
        fn abort_and_drain(&mut self, _cursor: &mut usize) -> Result<()> {
            self.log.push("abort");
            anyhow::ensure!(!self.fail_abort, "abort failed");
            Ok(())
        }
    }

    fn fake_driver() -> FakeDriver {
        FakeDriver { fail_plan: false, fail_execute: false, fail_abort: false, log: Vec::new() }
    }

    #[test]
    fn driver_units_resume_and_whole_finishes_without_row_splits() {
        let mut driver = fake_driver();
        let mut cursor = 5;
        let budget = ChunkBudget { target: Some(Duration::ZERO), row_cap: 2 };
        assert_eq!(run_unit(&mut driver, &mut cursor, budget).unwrap(), None);
        assert_eq!(cursor, 3);
        assert_eq!(run_to_end(&mut driver, &mut cursor).unwrap(), 42);
        assert_eq!(cursor, 0);
        assert_eq!(driver.log, ["execute", "observe", "execute", "observe"]);
        let mut cursor = 1;
        assert_eq!(run_unit(&mut driver, &mut cursor, ChunkBudget { row_cap: 0, ..budget }).unwrap(), Some(42));
        let mut driver = fake_driver();
        let mut cursor = 7;
        assert_eq!(run_to_end(&mut driver, &mut cursor).unwrap(), 42);
        assert_eq!(driver.log, ["execute", "observe", "execute", "observe", "execute", "observe"]);
    }

    #[test]
    fn driver_failures_drain_and_preserve_the_original_error() {
        for plan in [false, true] {
            for cleanup in [false, true] {
                let mut driver = fake_driver();
                driver.fail_plan = plan;
                driver.fail_execute = !plan;
                driver.fail_abort = cleanup;
                let mut cursor = 5;
                let error = run_unit(&mut driver, &mut cursor, ChunkBudget::WHOLE).unwrap_err();
                assert_eq!(error.to_string(), if plan { "plan failed" } else { "execute failed" });
                assert_eq!(cursor, 5);
                assert_eq!(driver.log, if plan { vec!["abort"] } else { vec!["execute", "abort"] });
            }
        }
    }

    #[test]
    fn one_wave_rounds_bound_bursts_and_preserve_exclusive_zero_share() {
        for share in [0.0, 0.2, 0.5] {
            let mut queue = PrefillQueue::new(share).one_wave_rounds();
            queue.push(Prompt { id: 0, left: 3 });
            queue.push(Prompt { id: 1, left: 2 });
            let mut log = Vec::new();
            run(&mut queue, &mut log, 0);
            if share == 0.0 {
                assert_eq!(log, [0, 0, 0, 1, 1]);
                assert!(queue.is_empty());
            } else {
                assert_eq!(log, [0]);
                queue.settle(true);
                assert!(queue.decode_seconds() > 0.0);
                queue.stepped(queue.decode_seconds());
                assert!(queue.due(true));
                run(&mut queue, &mut log, 0);
                assert_eq!(log, [0, 1]);
            }
        }
    }

    /// A prompt of `left` chunks, recording the order chunks ran in.
    struct Prompt {
        id: usize,
        left: usize,
    }

    fn run(queue: &mut PrefillQueue<Prompt>, log: &mut Vec<usize>, sleep_ms: u64) -> Vec<usize> {
        queue.round(|p| {
            log.push(p.id);
            std::thread::sleep(std::time::Duration::from_millis(sleep_ms));
            p.left -= 1;
            Ok(if p.left == 0 { Chunk::Done } else { Chunk::More })
        }).into_iter().map(|(p, r)| {
            r.unwrap();
            p.id
        }).collect()
    }

    #[test]
    fn share_zero_prefills_whole_prompts_in_one_round() {
        let mut queue = PrefillQueue::new(0.0);
        queue.push(Prompt { id: 0, left: 3 });
        queue.push(Prompt { id: 1, left: 2 });
        let mut log = Vec::new();
        assert_eq!(run(&mut queue, &mut log, 0), vec![0, 1]);
        assert_eq!(log, vec![0, 0, 0, 1, 1]);
        queue.settle(true);
        assert!(!queue.due(true));
    }

    /// Driving a round moves the queue's counters: one round, the time it was charged for,
    /// and the prompts that ran a chunk in it — finished ones plus the ones rotated back.
    #[test]
    fn a_round_moves_its_counters() {
        static STATS: round_stats::RoundStats = round_stats::RoundStats::new();
        let mut queue = PrefillQueue::new(0.0).counted_by(&STATS);
        queue.push(Prompt { id: 0, left: 1 });
        queue.push(Prompt { id: 1, left: 1 });
        let mut log = Vec::new();
        assert_eq!(run(&mut queue, &mut log, 0), vec![0, 1]);
        assert_eq!(STATS.rounds(), 1, "one round ran");
        assert_eq!(STATS.prompt_rounds(), 2, "both prompts ran a chunk");
        assert_eq!(STATS.round_ns(), (queue.last_round * 1e9) as u64, "the round's charged time is what was recorded");
    }

    /// The counter is prompt-rounds: a prompt that runs several chunks in one round counts
    /// once for that round, and once more for every later round it runs a chunk in.
    #[test]
    fn a_prompt_counts_once_per_round_it_runs_in() {
        static STATS: round_stats::RoundStats = round_stats::RoundStats::new();
        let mut queue = PrefillQueue::new(0.0).counted_by(&STATS);
        queue.push(Prompt { id: 0, left: 3 });
        let mut log = Vec::new();
        assert_eq!(run(&mut queue, &mut log, 0), vec![0]);
        assert_eq!(log, vec![0, 0, 0], "three chunks in one round");
        assert_eq!((STATS.rounds(), STATS.prompt_rounds()), (1, 1), "one prompt-round, not three chunks");
        // With a share, the same prompt takes one chunk per round: three rounds, three prompt-rounds.
        static SHARED: round_stats::RoundStats = round_stats::RoundStats::new();
        let mut queue = PrefillQueue::new(0.2).counted_by(&SHARED);
        queue.push(Prompt { id: 0, left: 3 });
        let mut log = Vec::new();
        for _ in 0..3 { run(&mut queue, &mut log, 0); }
        assert_eq!(log, vec![0, 0, 0]);
        assert_eq!((SHARED.rounds(), SHARED.prompt_rounds()), (3, 3), "one prompt, three rounds it ran in");
    }

    #[test]
    fn a_long_prompt_runs_one_chunk_per_round_and_owes_the_share() {
        let mut queue = PrefillQueue::new(0.2);
        queue.push(Prompt { id: 0, left: 3 });
        let mut log = Vec::new();
        assert!(queue.due(true));
        assert!(run(&mut queue, &mut log, 1).is_empty());
        let elapsed = queue.last_round;
        queue.settle(true);
        // A 20% decode share owes one quarter of the measured prefill time.
        assert!(!queue.due(true));
        assert!(queue.due(false), "nothing decoding: prefill continues");
        queue.stepped(elapsed * 0.2);
        assert!(!queue.due(true));
        queue.stepped(elapsed * 0.1);
        assert!(queue.due(true));
        assert_eq!(log, vec![0]);
    }

    #[test]
    fn a_prepared_round_charges_its_preparation_to_the_owed_time() {
        let mut queue = PrefillQueue::new(0.5);
        queue.push(Prompt { id: 0, left: 2 });
        let mut log = Vec::new();
        let finished = queue.round_with(&Cell::default(), &mut log, |log, queue| {
            std::thread::sleep(std::time::Duration::from_millis(20));
            log.push(queue.len());
            Ok(())
        }, |log, p| { log.push(10 + p.id); p.left -= 1; Ok(if p.left == 0 { Chunk::Done } else { Chunk::More }) }).unwrap();
        assert!(finished.is_empty());
        assert_eq!(log, [1, 10]);
        queue.settle(true);
        // Share 0.5 owes the round's time, preparation included.
        assert!(queue.decode_seconds() >= 0.02, "{}", queue.decode_seconds());
        let failed = queue.round_with(&Cell::default(), &mut log, |_, _| anyhow::bail!("prepare failed"), |_, _| panic!("no chunk"));
        assert!(failed.is_err() && queue.len() == 1);
    }

    #[test]
    fn prepared_round_excludes_turn_wait_and_whole_driver_yields_between_units() {
        let mut queue = PrefillQueue::new(0.5);
        queue.round_s = 0.02;
        queue.push(Prompt { id: 0, left: 2 });
        queue.push(Prompt { id: 1, left: 2 });
        let excluded = Cell::new(Duration::ZERO);
        let mut ran = Vec::new();
        let finished = queue.round_with(&excluded, &mut ran, |_, _| Ok(()), |ran, p| {
            let wait = Duration::from_millis(30);
            std::thread::sleep(wait);
            excluded.set(excluded.get() + wait);
            ran.push(p.id);
            p.left -= 1;
            Ok(if p.left == 0 { Chunk::Done } else { Chunk::More })
        }).unwrap();
        assert!(finished.is_empty());
        // Both prompts ran despite sleeping 30ms > round_s (20ms), because wait was excluded.
        assert_eq!(ran, [0, 1]);
        queue.settle(true);
        assert!(queue.decode_seconds() < 0.02, "excluded wait leaked into decode_seconds: {}", queue.decode_seconds());

        let mut driver = fake_driver();
        let mut cursor = 7;
        let mut yields = 0usize;
        assert_eq!(run_to_end_yielding(&mut driver, &mut cursor, || { yields += 1; Ok(()) }).unwrap(), 42);
        assert_eq!(cursor, 0);
        // 7 tokens in chunks of 3 -> 3 units -> 2 drained boundaries between units.
        assert_eq!(yields, 2);

        let mut driver = fake_driver();
        let mut cursor = 7;
        let err = run_to_end_yielding(&mut driver, &mut cursor, || anyhow::bail!("turn stalled")).unwrap_err();
        assert!(format!("{err:#}").contains("turn stalled"));
        // Stopped after unit 1 before starting unit 2.
        assert_eq!(cursor, 4);
    }

    #[test]
    fn short_prompts_share_a_round_and_rotate_behind_unserved_ones() {
        let mut queue = PrefillQueue::new(0.2);
        queue.push(Prompt { id: 0, left: 2 });
        queue.push(Prompt { id: 1, left: 1 });
        queue.push(Prompt { id: 2, left: 1 });
        let mut log = Vec::new();
        assert_eq!(run(&mut queue, &mut log, 0), vec![1, 2]);
        assert_eq!(log, vec![0, 1, 2]);
        assert_eq!(run(&mut queue, &mut log, 0), vec![0]);
        queue.settle(true);
        assert!(!queue.due(true) && queue.is_empty());
    }

    #[test]
    fn a_round_stops_starting_chunks_after_its_budget() {
        let mut queue = PrefillQueue::new(0.5);
        queue.round_s = 0.01;
        queue.push(Prompt { id: 0, left: 2 });
        queue.push(Prompt { id: 1, left: 2 });
        let mut log = Vec::new();
        run(&mut queue, &mut log, 15);
        assert_eq!(log, vec![0]);
        run(&mut queue, &mut log, 0);
        // Prompt 1 did not run last round, so it goes first.
        assert_eq!(log, vec![0, 1, 0]);
    }

    fn pair_step(batch: &mut [Prompt], log: &mut Vec<Vec<usize>>) -> [Result<Chunk>; 2] {
        log.push(batch.iter().map(|p| p.id).collect());
        let mut outcomes = [Ok(Chunk::Done), Ok(Chunk::Done)];
        for (p, out) in batch.iter_mut().zip(&mut outcomes) {
            p.left -= 1;
            *out = Ok(if p.left == 0 { Chunk::Done } else { Chunk::More });
        }
        outcomes
    }

    #[test]
    fn pairs_rotate_after_unserved_requests_and_owe_one_round() {
        let mut queue = PrefillQueue::new(0.2);
        queue.round_s = 0.0; // One batch per round, without timing sleeps.
        for id in 0..4 { queue.push(Prompt { id, left: 2 }); }
        let mut log = Vec::new();
        assert!(queue.round_pairs(|_, _| true, |batch| pair_step(batch, &mut log)).is_empty());
        assert_eq!(log, [vec![0, 1]]);
        assert_eq!(queue.waiting.iter().map(|p| p.id).collect::<Vec<_>>(), [2, 3, 0, 1]);
        let elapsed = queue.last_round;
        queue.settle(true);
        assert_eq!(queue.owed, elapsed * 0.2 / 0.8);
        assert!(!queue.due(true));
        queue.stepped(queue.owed);
        assert!(queue.due(true));
        queue.round_pairs(|_, _| true, |batch| pair_step(batch, &mut log));
        assert_eq!(log, [vec![0, 1], vec![2, 3]]);
    }

    #[test]
    fn pairing_never_skips_an_ineligible_adjacent_request() {
        let mut queue = PrefillQueue::new(0.2);
        for id in 0..4 { queue.push(Prompt { id, left: 1 }); }
        let mut log = Vec::new();
        let finished = queue.round_pairs(|a, b| a.id != 1 && b.id != 1,
            |batch| pair_step(batch, &mut log));
        assert_eq!(log, [vec![0], vec![1], vec![2, 3]]);
        assert_eq!(finished.into_iter().map(|(p, result)| { result.unwrap(); p.id }).collect::<Vec<_>>(), [0, 1, 2, 3]);
    }

    #[test]
    fn paired_failure_does_not_discard_healthy_neighbour_or_repeat_chunk() {
        let mut queue = PrefillQueue::new(0.2);
        queue.push(Prompt { id: 0, left: 2 });
        queue.push(Prompt { id: 1, left: 2 });
        let mut log = Vec::new();
        let finished = queue.round_pairs(|_, _| true, |batch| {
            let mut out = pair_step(batch, &mut log);
            out[0] = Err(anyhow::anyhow!("client cancelled"));
            out
        });
        assert_eq!(finished.len(), 1);
        assert_eq!(finished[0].0.id, 0);
        assert!(finished[0].1.is_err());
        assert_eq!(queue.len(), 1);
        assert_eq!(queue.waiting[0].id, 1);
        assert_eq!(queue.waiting[0].left, 1);
        let finished = queue.round_pairs(|_, _| true, |batch| pair_step(batch, &mut log));
        assert_eq!(finished[0].0.id, 1);
        assert!(finished[0].1.is_ok());
        assert_eq!(log, [vec![0, 1], vec![1]]);
    }

    #[test]
    fn zero_share_finishes_oldest_pair_before_later_requests() {
        let mut queue = PrefillQueue::new(0.0);
        for id in 0..3 { queue.push(Prompt { id, left: if id == 2 { 1 } else { 2 } }); }
        let mut log = Vec::new();
        let finished = queue.round_pairs(|_, _| true, |batch| pair_step(batch, &mut log));
        assert_eq!(log, [vec![0, 1], vec![0, 1], vec![2]]);
        assert_eq!(finished.len(), 3);
        assert!(queue.is_empty());
    }

    fn group_step(group: &mut [Prompt], log: &mut Vec<Vec<usize>>) -> Vec<Result<Chunk>> {
        log.push(group.iter().map(|p| p.id).collect());
        group.iter_mut().map(|p| {
            p.left -= 1;
            Ok(if p.left == 0 { Chunk::Done } else { Chunk::More })
        }).collect()
    }

    #[test]
    fn media_time_is_excluded_from_prefill_cutoff_and_decode_credit() {
        for packed in [false, true] {
            let mut queue = PrefillQueue::new(0.2);
            queue.round_s = 0.001;
            for id in 0..2 { queue.push(Prompt { id, left: 2 }); }
            let excluded = Cell::default();
            let mut seen = Vec::new();
            let mut step = |p: &mut Prompt| {
                seen.push(p.id);
                // Simulate already-accounted non-prefill wall time without sleeping.
                excluded.set(Duration::from_secs(60));
                Ok(Chunk::More)
            };
            let done = if packed {
                queue.round_packed_excluding(0, 2, &excluded, |_| Some(1), |_, _| true,
                    |group| group.iter_mut().map(&mut step).collect())
            } else {
                queue.round_excluding(&excluded, step)
            };
            queue.settle(true);
            assert!(done.is_empty());
            assert_eq!(seen, [0, 1]);
            assert_eq!(queue.owed, 0.0);
        }
    }

    #[test]
    fn groups_take_adjacent_eligible_prompts_up_to_the_most() {
        let mut queue = PrefillQueue::new(0.2);
        for id in 0..7 { queue.push(Prompt { id, left: 1 }); }
        let mut log = Vec::new();
        // Prompt 3 never joins a group (it still runs, alone, as the oldest); groups hold three.
        let finished = queue.round_groups(3, |group, next| next.id != 3 && group.iter().all(|p| p.id != 3),
            |group| group_step(group, &mut log));
        assert_eq!(log, [vec![0, 1, 2], vec![3], vec![4, 5, 6]]);
        assert_eq!(finished.into_iter().map(|(p, result)| { result.unwrap(); p.id }).collect::<Vec<_>>(),
            [0, 1, 2, 3, 4, 5, 6]);
        assert!(queue.is_empty());
    }

    #[test]
    fn a_group_sees_its_members_so_far() {
        // A row budget of 5 across the group: 2 + 2 fit, a third 2 does not.
        let mut queue = PrefillQueue::new(0.2);
        for id in 0..4 { queue.push(Prompt { id, left: 2 }); }
        let mut log = Vec::new();
        let rows = |group: &[Prompt], next: &Prompt| group.iter().map(|p| p.left).sum::<usize>() + next.left <= 5;
        queue.round_s = 0.0;
        assert!(queue.round_groups(8, rows, |group| group_step(group, &mut log)).is_empty());
        assert_eq!(log, [vec![0, 1]]);
        // The unfinished members rotate behind the prompts that did not run.
        assert_eq!(queue.waiting.iter().map(|p| p.id).collect::<Vec<_>>(), [2, 3, 0, 1]);
    }

    #[test]
    fn a_failed_member_leaves_its_group_healthy_and_a_short_outcome_list_fails_the_rest() {
        let mut queue = PrefillQueue::new(0.2);
        for id in 0..3 { queue.push(Prompt { id, left: 2 }); }
        let mut log = Vec::new();
        queue.round_s = 0.0;
        let finished = queue.round_groups(3, |_, _| true, |group| {
            let mut out = group_step(group, &mut log);
            out[1] = Err(anyhow::anyhow!("client cancelled"));
            out.pop();
            out
        });
        assert_eq!(finished.iter().map(|(p, r)| (p.id, r.is_ok())).collect::<Vec<_>>(), [(1, false), (2, false)]);
        assert_eq!(queue.waiting.iter().map(|p| (p.id, p.left)).collect::<Vec<_>>(), [(0, 1)]);
    }

    /// Only a chunk that ran is a step, and a group that no longer packs runs, and counts, one by one.
    #[test]
    fn a_step_is_reported_to_each_prompt_whose_chunk_succeeded() {
        use cuteafd_api::openai::probe::{Probe, ProbeSpec};
        struct Probed { probe: ProbeRef, rows: usize, packs: std::rc::Rc<Cell<bool>> }
        impl StepPrompt for Probed {
            fn probe(&self) -> &ProbeRef { &self.probe }
            fn chunk_rows(&self) -> usize { self.rows }
            fn packs(&self) -> bool { self.packs.get() }
        }
        // `leaves`: the second prompt stops packing once its group has formed.
        let run = |leaves: bool| {
            let probes = [(); 3].map(|()| Probe::new(ProbeSpec::default()));
            let second = std::rc::Rc::new(Cell::new(true));
            let mut queue = PrefillQueue::new(0.0);
            for (i, rows) in [30, 20, 10].into_iter().enumerate() {
                queue.push(Probed { probe: Some(probes[i].clone()), rows,
                    packs: if i == 1 { second.clone() } else { std::rc::Rc::new(Cell::new(true)) } });
            }
            let mut passes = Vec::new();
            queue.round_steps(100, 8, &Cell::default(), |group, _| {
                if leaves && group.len() == 2 { second.set(false); }
                true
            }, |group| {
                passes.push(group.len());
                group.iter().map(|p| if p.rows == 20 { Err(anyhow::anyhow!("client went away")) }
                    else { Ok(Chunk::Done) }).collect()
            });
            (passes, probes.map(|probe| probe.record().prefill_steps))
        };
        assert_eq!(run(false), (vec![3], [vec![60], vec![], vec![60]]));
        assert_eq!(run(true), (vec![1, 1, 1], [vec![30], vec![], vec![10]]));
    }

    #[test]
    fn zero_packing_cap_runs_every_request_alone_without_changing_its_chunk() {
        let mut queue = PrefillQueue::new(0.0);
        for (id, left) in [29, 40, 100].into_iter().enumerate() { queue.push(Prompt { id, left }); }
        let mut observed = Vec::new();
        let finished = queue.round_packed(0, 8, |p| Some(p.left), |_, _| true, |group| {
            assert_eq!(group.len(), 1);
            observed.push((group[0].id, group[0].left));
            vec![Ok(Chunk::Done)]
        });
        assert_eq!(observed, [(0, 29), (1, 40), (2, 100)]);
        assert_eq!(finished.len(), 3);
        assert!(finished.into_iter().all(|(_, result)| result.is_ok()));
    }

    #[test]
    fn packed_round_is_queued_only_bounded_and_never_skips_an_ineligible_member() {
        let mut queue = PrefillQueue::new(0.2).one_wave_rounds();
        let mut groups = Vec::new();
        assert!(queue.round_packed(8, 8, |p: &Prompt| Some(p.left), |_, _| true,
            |_| panic!("empty queues must not execute or wait")).is_empty());
        queue.push(Prompt { id: 0, left: 3 });
        let finished = queue.round_packed(8, 8, |p| Some(p.left), |_, _| true, |group| {
            groups.push(group.iter().map(|p| p.id).collect::<Vec<_>>());
            vec![Ok(Chunk::Done)]
        });
        assert_eq!(groups, [vec![0]]); // immediate singleton, no partner wait
        assert_eq!(finished.len(), 1);
        for (id, left) in [(1, 3), (2, 5), (3, 1), (4, 1)] { queue.push(Prompt { id, left }); }
        let finished = queue.round_packed(8, 8, |p| Some(p.left), |_, _| true, |group| {
            assert_eq!(group.iter().map(|p| p.id).collect::<Vec<_>>(), [1, 2]);
            vec![Err(anyhow::anyhow!("cancelled after submission")), Ok(Chunk::Done)]
        });
        assert!(finished[0].1.is_err() && finished[1].1.is_ok());
        queue.push(Prompt { id: 5, left: 1 });
        let finished = queue.round_packed(8, 8, |p| (p.id != 4).then_some(p.left), |_, _| true, |group| {
            assert_eq!(group.iter().map(|p| p.id).collect::<Vec<_>>(), [3]);
            vec![Ok(Chunk::Done)]
        });
        assert_eq!(finished.len(), 1);
        assert_eq!(queue.iter().map(|p| p.id).collect::<Vec<_>>(), [4, 5]);
    }

    #[test]
    fn zero_share_finishes_the_oldest_group_before_later_prompts() {
        let mut queue = PrefillQueue::new(0.0);
        for id in 0..3 { queue.push(Prompt { id, left: if id == 2 { 1 } else { 2 } }); }
        let mut log = Vec::new();
        let finished = queue.round_groups(2, |_, _| true, |group| group_step(group, &mut log));
        assert_eq!(log, [vec![0, 1], vec![0, 1], vec![2]]);
        assert_eq!(finished.len(), 3);
        assert!(queue.is_empty());
    }

    #[test]
    fn ineligible_groups_match_original_singleton_rounds() {
        for share in [0.0, 0.2] {
            let mut serial = PrefillQueue::new(share);
            let mut grouped = PrefillQueue::new(share);
            serial.round_s = 0.0;
            grouped.round_s = 0.0;
            for id in 0..4 {
                serial.push(Prompt { id, left: id + 1 });
                grouped.push(Prompt { id, left: id + 1 });
            }
            while !serial.is_empty() {
                let mut serial_log = Vec::new();
                let serial_done = run(&mut serial, &mut serial_log, 0);
                let mut group_log = Vec::new();
                let group_done = grouped.round_groups(4, |_, _| false, |group| group_step(group, &mut group_log))
                    .into_iter().map(|(p, result)| { result.unwrap(); p.id }).collect::<Vec<_>>();
                assert_eq!(group_log.into_iter().flatten().collect::<Vec<_>>(), serial_log);
                assert_eq!(group_done, serial_done);
                assert_eq!(grouped.waiting.iter().map(|p| (p.id, p.left)).collect::<Vec<_>>(),
                    serial.waiting.iter().map(|p| (p.id, p.left)).collect::<Vec<_>>());
            }
            assert!(grouped.is_empty());
        }
    }

    fn left(p: &Prompt) -> usize { p.left }

    /// The round each prompt finished in, running one-step rounds until the queue drains.
    fn finish_rounds(mut queue: PrefillQueue<Prompt>) -> Vec<usize> {
        let mut rounds = Vec::new();
        let mut round = 0;
        while !queue.is_empty() {
            round += 1;
            for id in run(&mut queue, &mut Vec::new(), 0) {
                rounds.resize(rounds.len().max(id + 1), 0);
                rounds[id] = round;
            }
        }
        rounds
    }

    /// #790: sixteen equal two-chunk prompts at once. Rotating finishes every prompt in the
    /// second half of the burst (median round 24.5 of 32); fewest-rows-left finishes them one
    /// at a time (median 17), the oldest first, with the same 32 chunks.
    #[test]
    fn shortest_first_finishes_a_burst_one_prompt_at_a_time() {
        let burst = |queue: PrefillQueue<Prompt>| {
            let mut queue = queue.one_wave_rounds();
            for id in 0..16 { queue.push(Prompt { id, left: 2 }); }
            finish_rounds(queue)
        };
        assert_eq!(burst(PrefillQueue::new(0.2)), (17..33).collect::<Vec<_>>());
        assert_eq!(burst(PrefillQueue::new(0.2).shortest_first(left)), (1..17).map(|k| 2 * k).collect::<Vec<_>>());
    }

    /// Short prompts pass a long one, but the oldest prompt still runs a chunk in every round,
    /// even while new short prompts keep arriving, so it never starves.
    #[test]
    fn shortest_first_passes_long_prompts_and_the_oldest_runs_every_round() {
        let mut queue = PrefillQueue::new(0.2).one_wave_rounds().shortest_first(left);
        queue.push(Prompt { id: 0, left: 4 });
        for id in 1..4 { queue.push(Prompt { id, left: 1 }); }
        let mut logs = Vec::new();
        let mut done = Vec::new();
        for arriving in 10..14 {
            let mut log = Vec::new();
            done.extend(run(&mut queue, &mut log, 0));
            logs.push(log);
            queue.push(Prompt { id: arriving, left: 1 });
        }
        // In round 4 the long prompt's last chunk ties the new arrival and goes first as the older.
        assert_eq!(logs, [vec![1, 0], vec![2, 0], vec![3, 0], vec![0]]);
        assert_eq!(done, [1, 2, 3, 0]);
        // Unfinished prompts keep their arrival order.
        assert_eq!(queue.iter().map(|p| p.id).collect::<Vec<_>>(), [10, 11, 12, 13]);
    }

    /// Groups start with the fewest rows left and grow in that order; once the round's time is
    /// spent, the oldest prompt leads one more group. Equal rows keep arrival order, so the
    /// ineligible-member rule reads as before.
    #[test]
    fn shortest_first_groups_grow_in_row_order() {
        let mut queue = PrefillQueue::new(0.2).one_wave_rounds().shortest_first(left);
        for (id, left) in [3, 1, 2, 1].into_iter().enumerate() { queue.push(Prompt { id, left }); }
        let mut log = Vec::new();
        let finished = queue.round_groups(2, |_, _| true, |group| group_step(group, &mut log));
        assert_eq!(log, [vec![1, 3], vec![0, 2]]);
        assert_eq!(finished.into_iter().map(|(p, result)| { result.unwrap(); p.id }).collect::<Vec<_>>(), [1, 3]);
        assert_eq!(queue.iter().map(|p| (p.id, p.left)).collect::<Vec<_>>(), [(0, 2), (2, 1)]);
        let mut queue = PrefillQueue::new(0.2).unbounded_rounds().shortest_first(left);
        for id in 0..7 { queue.push(Prompt { id, left: 1 }); }
        let mut log = Vec::new();
        queue.round_groups(3, |group, next| next.id != 3 && group.iter().all(|p| p.id != 3),
            |group| group_step(group, &mut log));
        assert_eq!(log, [vec![0, 1, 2], vec![3], vec![4, 5, 6]]);
        assert!(queue.is_empty());
    }

    /// Share 0 still prefills every waiting prompt whole in one round, shortest first.
    #[test]
    fn shortest_first_zero_share_prefills_whole_prompts_shortest_first() {
        let mut queue = PrefillQueue::new(0.0).one_wave_rounds().shortest_first(left);
        for (id, left) in [3, 1, 2].into_iter().enumerate() { queue.push(Prompt { id, left }); }
        let mut log = Vec::new();
        assert_eq!(run(&mut queue, &mut log, 0), [1, 2, 0]);
        assert_eq!(log, [1, 2, 2, 0, 0, 0]);
        assert!(queue.is_empty());
    }

    /// A prompt that runs several steps of one round counts once for it; a failed member
    /// leaves the queue and a short outcome list fails the members it did not cover.
    #[test]
    fn shortest_first_counts_prompt_rounds_and_reports_failures() {
        static STATS: round_stats::RoundStats = round_stats::RoundStats::new();
        let mut queue = PrefillQueue::new(0.2).counted_by(&STATS).unbounded_rounds().shortest_first(left);
        queue.push(Prompt { id: 0, left: 3 });
        queue.push(Prompt { id: 1, left: 4 });
        let mut log = Vec::new();
        assert_eq!(run(&mut queue, &mut log, 0), [0, 1]);
        assert_eq!(log, [0, 0, 0, 1, 1, 1, 1]);
        assert_eq!((STATS.rounds(), STATS.prompt_rounds()), (1, 2));
        let mut queue = PrefillQueue::new(0.2).one_wave_rounds().shortest_first(left);
        for id in 0..3 { queue.push(Prompt { id, left: 2 }); }
        let finished = queue.round_groups(3, |_, _| true, |group| {
            let mut out = group_step(group, &mut Vec::new());
            out[1] = Err(anyhow::anyhow!("client cancelled"));
            out.pop();
            out
        });
        assert_eq!(finished.iter().map(|(p, r)| (p.id, r.is_ok())).collect::<Vec<_>>(), [(1, false), (2, false)]);
        assert_eq!(queue.iter().map(|p| (p.id, p.left)).collect::<Vec<_>>(), [(0, 1)]);
    }

    /// A prompt whose rows left changes on every read (as a client leaving changes Qwen's key):
    /// each step reads every live key exactly once, so the sort sees one consistent order.
    #[test]
    fn shortest_first_reads_each_key_once_per_step() {
        struct Flaky { id: usize, left: usize, reads: std::rc::Rc<Cell<usize>> }
        fn flaky(p: &Flaky) -> usize {
            p.reads.set(p.reads.get() + 1);
            // Odd reads see the real rows left, even reads a client that just left.
            if p.reads.get() % 2 == 1 { p.left } else { 0 }
        }
        let reads = std::rc::Rc::new(Cell::new(0));
        let mut queue = PrefillQueue::new(0.0).shortest_first(flaky);
        for (id, left) in [4, 3, 2, 1, 5, 2, 3].into_iter().enumerate() {
            queue.push(Flaky { id, left, reads: reads.clone() });
        }
        let mut steps = Vec::new();
        let mut live = Vec::new();
        let finished = queue.round(|p| {
            live.push(reads.get());
            steps.push(p.id);
            p.left -= 1;
            Ok(if p.left == 0 { Chunk::Done } else { Chunk::More })
        });
        assert_eq!(finished.len(), 7);
        // Before the k-th step (0-based) there were `live` prompts, so `reads` grew by exactly that.
        let mut expected = 0;
        let mut remaining = 7;
        for (step, &id) in steps.iter().enumerate() {
            expected += remaining;
            assert_eq!(live[step], expected, "step {step}: one read per live prompt");
            if steps[step + 1..].iter().all(|&later| later != id) { remaining -= 1; }
        }
    }

    #[test]
    fn ineligible_pairs_match_original_singleton_rounds() {
        for share in [0.0, 0.2] {
            let mut serial = PrefillQueue::new(share);
            let mut paired = PrefillQueue::new(share);
            serial.round_s = 0.0;
            paired.round_s = 0.0;
            for id in 0..4 {
                serial.push(Prompt { id, left: id + 1 });
                paired.push(Prompt { id, left: id + 1 });
            }
            while !serial.is_empty() {
                let mut serial_log = Vec::new();
                let serial_done = run(&mut serial, &mut serial_log, 0);
                let mut pair_log = Vec::new();
                let pair_done = paired.round_pairs(|_, _| false, |batch| pair_step(batch, &mut pair_log))
                    .into_iter().map(|(p, result)| { result.unwrap(); p.id }).collect::<Vec<_>>();
                assert_eq!(pair_log.into_iter().flatten().collect::<Vec<_>>(), serial_log);
                assert_eq!(pair_done, serial_done);
                assert_eq!(paired.waiting.iter().map(|p| (p.id, p.left)).collect::<Vec<_>>(),
                    serial.waiting.iter().map(|p| (p.id, p.left)).collect::<Vec<_>>());
            }
            assert!(paired.is_empty());
        }
    }
}
