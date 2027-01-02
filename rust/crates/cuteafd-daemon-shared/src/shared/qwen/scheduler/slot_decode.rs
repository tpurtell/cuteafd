//! Coordinate independent decode lanes between admission and prefill turns.
use crate::shared::serve::lanes::{LaneLease, LaneSet};
use anyhow::Result;
use cuteafd_api::openai::{InferenceChunk, NativeRequest};
use std::cell::RefCell;
use std::future::Future;
use std::ops::AsyncFnMut;
use std::time::Instant;

/// Live slot facts. The owning lane retires a finished or cancelled request,
/// while a stalled request on either lane can trigger a reservation retry.
pub trait LaneMember {
    fn owner(&self) -> usize;
    fn finished(&self) -> bool;
    fn closed(&self) -> bool;
    fn stalled(&self) -> bool;
}

/// A slot whose accepted rows have already been committed. The family owns
/// detokenization, stop policy and the generated count (including buffered text).
pub trait CommittedMember: LaneMember {
    type Chunks: IntoIterator<Item = Option<InferenceChunk>>;
    fn request(&self) -> &NativeRequest;
    fn generated(&self) -> usize;
    fn advance(&mut self, token: u32) -> Result<Self::Chunks>;
    fn finish_error(&mut self, failed: bool);
}

/// Deliver in commit order without holding the bank borrow while waking a
/// client. A failed stream retires only its slot. Trim the accepted tail to
/// actual generation before usage, draft feedback and tracing see this round.
pub fn emit_committed<M: CommittedMember>(
    active: &RefCell<&mut [Option<M>]>, members: &[usize], emissions: &mut [Vec<u32>],
) {
    for (&slot, tokens) in members.iter().zip(emissions) {
        let (sender, before) = {
            let bank = active.borrow();
            let member = bank[slot].as_ref().unwrap();
            (member.request().events.clone(), member.generated())
        };
        let delivered = (|| -> Result<()> {
            for &token in tokens.iter() {
                let (chunks, finished) = {
                    let mut bank = active.borrow_mut();
                    let member = bank[slot].as_mut().unwrap();
                    (member.advance(token)?, member.finished())
                };
                for chunk in chunks.into_iter().flatten() { sender.send(Ok(chunk))?; }
                if finished { break; }
            }
            Ok(())
        })();
        if let Err(error) = delivered {
            active.borrow_mut()[slot].as_mut().unwrap().finish_error(!sender.is_closed());
            let _ = sender.send(Err(format!("{error:#}").into()));
        }
        tokens.truncate(active.borrow()[slot].as_ref().unwrap().generated().saturating_sub(before));
    }
}

/// Stop independent lanes for admission only when it can make progress. In
/// particular, a full KV pool plus a nonempty HTTP queue must not repeatedly
/// drain both lanes before they have executed another token.
#[derive(Clone, Copy, Default)]
pub struct Wake<'p> {
    pub media_pending: bool,
    pub media_slots: usize,
    /// Admissible work waits host-side: image requests for an encoder waiter
    /// slot, or prompts deferred behind another's pending prompt snapshot.
    pub host_pending: bool,
    /// The deferred request and the release epoch it waits past.
    pub retry: Option<(&'p NativeRequest, u64)>,
    /// Prompts wait in the decode-share queue: the lanes owe decode time until
    /// this instant, then stop at their next completed boundary for a prefill
    /// round. None with share 0 (no prompt waits across a decode round).
    pub prefill_due: Option<Instant>,
    /// Shared paired-RTX GPU turn when a co-resident in-process sidecar is active.
    pub gpu_turn: Option<&'p crate::shared::gpu_turn::GpuTurn>,
}
impl Wake<'_> {
    pub fn poll_media(self, completed_rounds: u64) -> bool {
        self.media_pending && completed_rounds > 0
    }
    /// Yield at a completed lane boundary when a co-resident sidecar waits on the paired GPU turn.
    pub fn gpu_turn_waiting(self, completed_rounds: u64) -> bool {
        completed_rounds > 0
            && self.gpu_turn.is_some_and(crate::shared::gpu_turn::GpuTurn::has_waiters)
    }
    /// A completed lane round passed the decode share's debt (one round at least).
    pub fn prefill_due(self, completed_rounds: u64) -> bool {
        completed_rounds > 0 && self.prefill_due.is_some_and(|due| Instant::now() >= due)
    }
    /// `epoch` is the current release epoch: a deferred request retries once
    /// it moved (a request retired) or its client left.
    pub fn ready(self, active: usize, slots: usize, queued: bool, epoch: u64) -> bool {
        match self.retry {
            Some((job, _)) if job.events.is_closed() => true,
            Some((_, blocked)) => active + self.media_slots < slots && epoch != blocked,
            None => active + self.media_slots < slots && (queued || self.host_pending),
        }
    }
}

/// Sample the release epoch once before either lane runs. A retirement on
/// either lane can unblock a stalled request on the other. Each lane gets
/// its own progress counters and keeps its owners until the join completes.
pub async fn drive_lanes<'s, T, F>(set: &'s LaneSet, epoch: impl FnOnce() -> u64,
    first: T, second: Option<T>, run: impl Fn(LaneLease<'s>, LaneControl, T) -> F,
) -> Result<()>
where F: Future<Output = Result<()>> {
    let control = LaneControl::start(epoch());
    let first = |lease| run(lease, control, first);
    match second {
        Some(second) => set.run(first, |lease| run(lease, control, second)).await,
        None => set.run_one(first).await,
    }
}

/// One lane's boundary bookkeeping: the call's start epoch, rounds issued and whether it retired
/// a request. A lane records its work only through it and decides only through [`LaneControl::decide`].
#[derive(Clone, Copy, Debug)]
pub struct LaneControl {
    released_at: u64,
    rounds: u64,
    retired: bool,
}

/// A native round may reject excess owners before issue, or require
/// both lanes to drain for a KV reservation. Neither consumes a round.
pub enum RoundOutcome {
    Recheck,
    Drain,
    Completed,
}

impl LaneControl {
    fn start(released_at: u64) -> Self { Self { released_at, rounds: 0, retired: false } }
    /// Drive one leased lane to a completed boundary. Hooks own native
    /// resources and may suspend during retirement and execution. Never hold
    /// a slot borrow across either hook or cancel work on a peer stop.
    #[allow(clippy::too_many_arguments)]
    pub async fn run<M: LaneMember>(
        mut self, lease: LaneLease<'_>, active: &RefCell<impl AsRef<[Option<M>]>>, wake: Wake<'_>,
        check_drain: impl Fn() -> Result<()>, queued: impl Fn() -> bool, epoch: impl Fn() -> u64,
        mut retire: impl AsyncFnMut(u64, Vec<usize>) -> Result<()>,
        mut execute: impl AsyncFnMut(u64, Vec<usize>) -> Result<RoundOutcome>,
    ) -> Result<()> {
        let lane = lease.index();
        while !lease.stopping() {
            check_drain()?;
            let retired = self.retirements(lane, active.borrow().as_ref());
            retire(self.rounds, retired).await?;
            let boundary = self.decide(lane, active.borrow().as_ref(), wake, queued(), epoch());
            let members = match boundary {
                Boundary::Stop => break,
                Boundary::Done => return Ok(()),
                Boundary::Run(members) => members,
            };
            match execute(self.rounds + 1, members).await? {
                RoundOutcome::Drain => break,
                RoundOutcome::Recheck => continue,
                RoundOutcome::Completed => self.round_issued(),
            }
            // Poll ready remote completions before queuing another draft.
            tokio::task::yield_now().await;
        }
        lease.stop();
        Ok(())
    }

    /// Select only this lane's retirees. The caller releases them before
    /// deciding again, so a retirement counts as progress even without a round.
    pub fn retirements(&mut self, lane: usize, active: &[Option<impl LaneMember>]) -> Vec<usize> {
        let retired: Vec<_> = active.iter().enumerate().filter_map(|(slot, entry)| {
            let member = entry.as_ref()?;
            (member.owner() == lane && (member.finished() || member.closed())).then_some(slot)
        }).collect();
        self.retired |= !retired.is_empty();
        retired
    }
    pub fn round_issued(&mut self) { self.rounds += 1; }
    pub fn rounds(&self) -> u64 { self.rounds }
    /// Re-read the slots after retirement. Pending media gets one round
    /// before polling, even with fresh input and a free slot. A blocked KV
    /// waiter takes priority over fresh input until release or cancellation.
    pub fn decide(&self, lane: usize, active: &[Option<impl LaneMember>], wake: Wake<'_>,
        queued: bool, epoch: u64) -> Boundary {
        if wake.poll_media(self.rounds) || wake.gpu_turn_waiting(self.rounds)
            || (!wake.media_pending && wake.ready(active.iter().flatten().count(), active.len(), queued, epoch)) {
            return Boundary::Stop;
        }
        let stalled = active.iter().flatten().filter(|r| r.stalled()).map(|r| r.closed());
        let members = active.iter().enumerate().filter_map(|(slot, entry)| {
            let member = entry.as_ref()?;
            (member.owner() == lane && !member.stalled()).then_some(slot)
        });
        self.select(wake.prefill_due(self.rounds), stalled, epoch, members)
    }

    fn select(&self, prefill_due: bool, stalled: impl Iterator<Item = bool>, epoch: u64,
        members: impl Iterator<Item = usize>) -> Boundary {
        if prefill_due { return Boundary::Stop; }
        boundary(self.rounds + u64::from(self.retired), stalled, epoch, self.released_at, members)
    }
}

/// A lane's decision at a completed boundary (after its own retirements).
#[derive(Debug, PartialEq, Eq)]
pub enum Boundary {
    /// Stop both lanes for work requiring a drained boundary.
    Stop,
    /// Nothing runnable on this lane: return without stopping the peer, which keeps running its
    /// members and stops at its own boundary when a stalled request can resume.
    Done,
    /// Run a round over these slots.
    Run(Vec<usize>),
}

/// The boundary decision each lane makes ([`resume_due`], then its runnable members).
fn boundary(work: u64, stalled: impl Iterator<Item = bool>, epoch: u64, released_at: u64,
    members: impl Iterator<Item = usize>) -> Boundary {
    if resume_due(work, stalled, epoch, released_at) { return Boundary::Stop; }
    let members: Vec<usize> = members.collect();
    if members.is_empty() { Boundary::Done } else { Boundary::Run(members) }
}

/// Whether a lane that has done `work` (rounds plus retirements) stops so a stalled request may
/// resume at the drained boundary: there is a stalled request (`closed`: its client left), and
/// units were released since both lanes started (`released_at`) or a stalled client left. A
/// lane does some work first, so every call makes progress.
fn resume_due(work: u64, mut closed: impl Iterator<Item = bool>, epoch: u64, released_at: u64) -> bool {
    let mut closed = closed.by_ref().peekable();
    work > 0 && closed.peek().is_some() && (epoch != released_at || closed.any(|c| c))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn one_lane_keeps_its_owner_and_stops_for_prefill_after_progress() {
        let set = LaneSet::default();
        let calls = Cell::new(0);
        let runtime = tokio::runtime::Builder::new_current_thread().build().unwrap();
        runtime.block_on(drive_lanes(&set, || 8, &calls, None, |lease, mut control, owner| async move {
            assert_eq!(lease.index(), 0);
            owner.set(owner.get() + 1);
            assert_eq!(control.rounds(), 0);
            assert_eq!(control.select(false, [true].into_iter(), 8, [1].into_iter()), Boundary::Run(vec![1]));
            control.round_issued();
            assert_eq!(control.rounds(), 1);
            assert_eq!(control.select(false, std::iter::empty(), 9, std::iter::empty()), Boundary::Done);
            assert_eq!(control.select(true, std::iter::empty(), 8, [1].into_iter()), Boundary::Stop);
            Ok(())
        })).unwrap();
        assert_eq!(calls.get(), 1);
    }

    /// `drive_lanes` samples the release epoch once, before either lane is polled: a release on
    /// lane 0 before lane 1's first poll is still a release for lane 1. (Fails if each lane
    /// samples the epoch when it starts.)
    #[test]
    fn both_lanes_compare_against_one_epoch_sampled_before_either_runs() {
        let epoch = Cell::new(10);
        let seen = [Cell::new(0u64), Cell::new(0u64)];
        let set = LaneSet::default();
        let runtime = tokio::runtime::Builder::new_current_thread().build().unwrap();
        let samples = Cell::new(0);
        runtime.block_on(drive_lanes(&set, || {
            samples.set(samples.get() + 1);
            epoch.get()
        }, 4, Some(9), |lease, control, owner| {
            let (epoch, seen) = (&epoch, &seen);
            async move {
                assert_eq!(owner, [4, 9][lease.index()]);
                if lease.index() == 0 { epoch.set(epoch.get() + 1); }
                seen[lease.index()].set(control.released_at);
                anyhow::Ok(())
            }
        })).unwrap();
        assert_eq!(samples.get(), 1);
        assert_eq!((seen[0].get(), seen[1].get()), (10, 10));
        // And lane 1's decision sees lane 0's release.
        let control = LaneControl { released_at: 10, rounds: 1, retired: false };
        assert_eq!(control.select(false, [false].into_iter(), 11, [3].into_iter()), Boundary::Stop);
        // A due prefill round stops the lanes whatever else holds.
        let fresh = LaneControl { released_at: 11, rounds: 0, retired: false };
        assert_eq!(fresh.select(true, std::iter::empty(), 11, [3].into_iter()), Boundary::Stop);
        assert_eq!(fresh.select(false, std::iter::empty(), 11, [3].into_iter()), Boundary::Run(vec![3]));
    }
}
