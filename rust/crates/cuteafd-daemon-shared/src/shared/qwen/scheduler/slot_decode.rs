//! Coordinate independent decode lanes between admission and prefill turns.
use crate::shared::serve::lanes::{LaneLease, LaneSet};
use anyhow::Result;
use std::future::Future;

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

impl LaneControl {
    fn start(released_at: u64) -> Self { Self { released_at, rounds: 0, retired: false } }
    /// This lane retired a request (its units released): work, like a round.
    pub fn retired(&mut self) { self.retired = true; }
    pub fn round_issued(&mut self) { self.rounds += 1; }
    pub fn rounds(&self) -> u64 { self.rounds }
    /// The boundary decision after this lane's retirements: stop for a due prefill round (the
    /// shared decode share's deadline, `prefill_due`), else [`boundary`] over its work so far.
    pub fn decide(&self, prefill_due: bool, stalled: impl Iterator<Item = bool>, epoch: u64,
        members: impl Iterator<Item = usize>) -> Boundary {
        if prefill_due { return Boundary::Stop; }
        boundary(self.rounds + u64::from(self.retired), stalled, epoch, self.released_at, members)
    }
}

/// Whether lane `lane` retires a request owned by `owner` at its boundary: a finished one, or one
/// whose client left (stalled or not).
pub fn retire_due(lane: usize, owner: usize, finished: bool, closed: bool) -> bool {
    owner == lane && (finished || closed)
}

/// A lane's decision at a completed boundary (after its own retirements).
#[derive(Debug, PartialEq, Eq)]
pub enum Boundary {
    /// Stop both lanes: a stalled request can resume at the drained boundary.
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
fn resume_due(rounds: u64, mut closed: impl Iterator<Item = bool>, epoch: u64, released_at: u64) -> bool {
    let mut closed = closed.by_ref().peekable();
    rounds > 0 && closed.peek().is_some() && (epoch != released_at || closed.any(|c| c))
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
            assert_eq!(control.decide(false, [true].into_iter(), 8, [1].into_iter()), Boundary::Run(vec![1]));
            control.round_issued();
            assert_eq!(control.rounds(), 1);
            assert_eq!(control.decide(false, std::iter::empty(), 9, std::iter::empty()), Boundary::Done);
            assert_eq!(control.decide(true, std::iter::empty(), 8, [1].into_iter()), Boundary::Stop);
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
        assert_eq!(control.decide(false, [false].into_iter(), 11, [3].into_iter()), Boundary::Stop);
        // A due prefill round stops the lanes whatever else holds.
        let fresh = LaneControl { released_at: 11, rounds: 0, retired: false };
        assert_eq!(fresh.decide(true, std::iter::empty(), 11, [3].into_iter()), Boundary::Stop);
        assert_eq!(fresh.decide(false, std::iter::empty(), 11, [3].into_iter()), Boundary::Run(vec![3]));
    }
}
