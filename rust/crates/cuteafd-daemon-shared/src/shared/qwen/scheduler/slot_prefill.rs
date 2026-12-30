//! Prefill for backends that lease a request slot through admission and decode.
//! A packed pass can leave results for prompts beyond this round's time budget.
//! Keep those results on the requests until their individual chunks run.
use crate::shared::{gpu_turn::SchedulerMedia, prefill_share::{Chunk, PrefillQueue}};
use anyhow::{Context, Result};

/// A waiting prompt: its request slot, the request (taken when it leaves the
/// queue) and its driver cursor (request-owned state between calls).
pub struct Queued<T, C> {
    pub slot: usize,
    pub request: Option<T>,
    pub cursor: C,
    /// When the prompt entered the queue (`prefill_queue_wait_ns_total`).
    pub queued_at: std::time::Instant,
    /// Whether its first chunk has run; the wait is recorded exactly once.
    pub started: bool,
}

impl<T, C> Queued<T, C> {
    pub fn request(&self) -> Option<&T> { self.request.as_ref() }
}

/// The one-token generation marker always finishes inline, like decoder replay.
pub enum AfterMark { Admit, Continue }

/// What a round's chunk does with a prompt, implemented by the serve loop
/// (and by fakes in tests).
pub trait Host<T, C> {
    type Output;
    /// The prompt's next chunk; `Some` once it is prefilled.
    fn run(&mut self, request: &mut T, cursor: &mut C, tail: bool) -> Result<Option<Self::Output>>;
    /// The prefilled prompt joins the running requests. An error is fatal to
    /// the serve loop (a release that failed), as before the queue.
    fn admit(&mut self, slot: usize, request: T, output: Self::Output) -> Result<()>;
    /// A packed pass and a singleton can both finish at an intermediate prompt mark.
    fn finish_prefill(&mut self, request: &mut T, output: &Self::Output) -> Result<AfterMark>;
    /// Answer the client and release the request's owners (lease, draft).
    fn fail(&mut self, request: T, error: anyhow::Error) -> Result<()>;
    /// Stop, reset and restart every expert link (both decode lanes and the
    /// prefill slots): a failed call may have left a wave unlanded.
    fn reset_links(&mut self) -> Result<()>;
    /// Check cancellation only at a drained boundary.
    fn check_client(&self, request: &T) -> Result<()>;
    fn needs_reset(&self, error: &anyhow::Error) -> bool;
    fn progress(&self) {}
    /// Propagate a latched stream failure even after a successful call.
    fn check_drain<R>(&self, result: Result<R>) -> Result<R>;
    /// A packed group's stored result for this prompt, taken.
    fn take_stored(&mut self, request: &mut T) -> Option<Result<Self::Output>>;
    /// Mark a stored packed failure as recovered (its links were reset); true
    /// when it was an unrecovered failure.
    fn mark_recovered(&mut self, request: &mut T) -> bool;
    /// A fresh cursor: the left prompt's state (its suffix arena) drops now.
    fn rest(&self) -> C;
    /// Where this host's queue waits are counted (the serve loop's counters).
    fn phases(&self) -> &crate::shared::phase_stats::PhaseStats { &crate::shared::phase_stats::GLOBAL }
}

/// A packed pass that failed (every member stores the error) may have left a
/// wave unlanded on the prefill link. Reset once, here, before any other
/// prompt's call or a decode round reuses the links; its members are then
/// answered in their own chunks without a second reset.
fn recover_packed<'q, T: 'q, C: 'q, H: Host<T, C>>(
    host: &mut H, waiting: impl Iterator<Item = &'q mut Queued<T, C>>) -> Result<()> {
    let mut failed = false;
    for entry in waiting {
        if let Some(request) = entry.request.as_mut() { failed |= host.mark_recovered(request); }
    }
    if failed { host.reset_links()?; }
    Ok(())
}

/// One round chunk of `entry`; a prompt that leaves (admitted or answered)
/// reports `Done`, so the queue never holds a released request. `Err` only
/// for a fatal serve error (the loop stops; nothing else was released).
pub fn chunk<T, C, H: Host<T, C>>(host: &mut H,
    entry: &mut Queued<T, C>) -> Result<Chunk> {
    let request = entry.request.as_mut().context("a queued prompt already left")?;
    // The prompt's wait in the queue, recorded once at its first chunk.
    if !entry.started {
        entry.started = true;
        host.phases().record_prefill_queue_wait(entry.queued_at.elapsed().as_nanos() as u64);
    }
    // A packed group's stored result first, so a packed fault is reported as
    // itself; then a client that left, at this drained boundary (no call of
    // this prompt is in flight between chunks).
    let outcome = host.take_stored(request).transpose().and_then(|stored| {
        host.check_client(request)?;
        match stored {
            Some(output) => Ok(Some(output)),
            None => host.run(request, &mut entry.cursor, false),
        }
    });
    let outcome = match outcome {
        Ok(Some(output)) => match host.finish_prefill(request, &output) {
            Err(error) => Err(error),
            Ok(AfterMark::Admit) => Ok(Some(output)),
            Ok(AfterMark::Continue) => {
                // A positive chunk size always covers the last row. Never put
                // this continuation back into the queue or the packed pass.
                entry.cursor = host.rest();
                host.run(request, &mut entry.cursor, true)
                    .and_then(|scores| scores.context("one-token prompt tail did not finish")).map(Some)
            }
        },
        other => other,
    };
    // Watchdog progress: a chunk (a call, or a whole prompt) completed.
    host.progress();
    if matches!(outcome, Ok(None)) { return Ok(Chunk::More); }
    if let Err(error) = &outcome {
        if error.downcast_ref::<crate::shared::gpu_turn::MediaStalled>().is_some() {
            // Fatal turn stall at a drained boundary: keep entry.request owned so the
            // scheduler pushes it back for uniform exit cleanup without resetting links.
            let Err(error) = outcome else { unreachable!() };
            return Err(error);
        }
    }
    let request = entry.request.take().expect("checked above");
    entry.cursor = host.rest();
    match outcome {
        Ok(Some(output)) => host.admit(entry.slot, request, output)?,
        Err(error) => {
            let reset = host.needs_reset(&error);
            host.fail(request, error)?;
            if reset { host.reset_links()?; }
        }
        Ok(None) => unreachable!(),
    }
    Ok(Chunk::Done)
}

/// Run at a joined lane boundary. Charge packing and recovery to the round,
/// excluding only time lent to the paired owner. Return every still-owned
/// failed request to the queue for exit cleanup before reporting the first error.
pub fn round<T, C, H: Host<T, C>>(
    queue: &mut PrefillQueue<Queued<T, C>>,
    turn: &SchedulerMedia<'_>,
    host: &mut H,
    pack: impl FnOnce(&mut H, &mut PrefillQueue<Queued<T, C>>) -> Result<()>,
) -> Result<()> {
    let finished = queue.round_with(turn.prefill_excluded(), host, |host, waiting| {
        pack(host, waiting)?;
        host.check_drain(Ok(()))?;
        recover_packed(host, waiting.iter_mut())
    }, |host, entry| {
        host.check_drain(Ok(()))?;
        let result = chunk(host, entry);
        host.check_drain(result)
    })?;
    let mut first = None;
    for (entry, result) in finished {
        if let Err(error) = result {
            if entry.request.is_some() {
                queue.push(entry);
            }
            first.get_or_insert(error);
        }
    }
    let status = turn.check();
    if let Some(error) = first { return Err(error); }
    status.map_err(Into::into)
}
