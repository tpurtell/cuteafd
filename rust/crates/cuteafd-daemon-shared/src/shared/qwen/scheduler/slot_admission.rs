//! Admission order at a drained boundary. Only unleased work competes with
//! the KV waiter. Exhausting the input budget never prevents a wake.
use cuteafd_engine::prefix::AdmissionPoll;
use std::collections::VecDeque;

pub(super) fn dispatch<T>(kv: AdmissionPoll<T>, allow_input: bool,
    first: impl FnOnce() -> Option<T>, second: impl FnOnce() -> Option<T>) -> AdmissionPoll<T> {
    if !matches!(kv, AdmissionPoll::Empty) { return kv; }
    match first().or_else(second) {
        Some(job) => AdmissionPoll::Ready(job),
        None if allow_input => AdmissionPoll::Empty,
        None => AdmissionPoll::Blocked,
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum Next<L, T> {
    /// Media completed for an existing lease, even if every slot is busy.
    Resume(L),
    /// A prepared retry or permission to receive one fresh request.
    Open { slot: usize, prepared: Option<T> },
}

/// Visit each previous prefix waiter once. Deferrals append to the same FIFO
/// behind unvisited waiters and remain owned by the caller on every exit.
pub struct Wave<'a, T> {
    waiters: &'a mut VecDeque<T>,
    unvisited: usize,
    intake: usize,
}

impl<'a, T> Wave<'a, T> {
    /// A zero queue snapshot still allows one receive, which may block
    /// when the caller is idle and no deferred work is ready.
    pub fn new(waiters: &'a mut VecDeque<T>, queued: usize) -> Self {
        Self { unvisited: waiters.len(), waiters, intake: queued.max(1) }
    }

    pub fn defer(&mut self, job: T) { self.waiters.push_back(job); }

    pub fn next<L>(&mut self, ready: &mut VecDeque<L>, free_slot: Option<usize>,
        kv: impl FnOnce() -> AdmissionPoll<T>, backlog: Option<&mut VecDeque<T>>) -> Option<Next<L, T>> {
        if let Some(leased) = ready.pop_front() { return Some(Next::Resume(leased)); }
        let slot = free_slot?;
        let prepared = match dispatch(kv(), self.intake > 0, || {
            self.unvisited = self.unvisited.checked_sub(1)?;
            self.waiters.pop_front()
        }, || backlog.and_then(VecDeque::pop_front)) {
            AdmissionPoll::Blocked => return None,
            AdmissionPoll::Ready(job) => Some(job),
            AdmissionPoll::Empty => {
                self.intake -= 1;
                None
            }
        };
        Some(Next::Open { slot, prepared })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_engine::prefix::DeferredAdmission;

    #[test]
    fn leased_media_precedes_capacity_and_kv_blocks_unleased_work() {
        let mut ready = VecDeque::from([11]);
        let mut prefix = VecDeque::from([3]);
        let mut backlog = VecDeque::from([4]);
        let mut wave = Wave::new(&mut prefix, 0);
        let mut kv = DeferredAdmission::default();
        kv.defer_until_release(2, true, 9).unwrap();
        assert_eq!(wave.next(&mut ready, None, || panic!(), None), Some(Next::Resume(11)));
        assert_eq!(wave.next(&mut ready, None, || panic!(), None), None);
        let mut poll = |epoch| wave.next(&mut ready, Some(1),
            || kv.poll(0, epoch, true, |_| false), Some(&mut backlog));
        assert_eq!(poll(9), None);
        for prepared in [Some(2), Some(3), Some(4), None] {
            assert_eq!(poll(10), Some(Next::Open { slot: 1, prepared }));
        }
        assert_eq!(poll(10), None);
    }

    #[test]
    fn deferred_prefix_never_spins_or_overtakes_unvisited_work() {
        let mut prefix = VecDeque::from([1, 2]);
        let mut ready = VecDeque::<()>::new();
        let mut wave = Wave::new(&mut prefix, 2);
        let mut next = |wave: &mut Wave<'_, i32>| wave.next(&mut ready, Some(0), || AdmissionPoll::Empty, None);
        assert_eq!(next(&mut wave), Some(Next::Open { slot: 0, prepared: Some(1) }));
        wave.defer(1);
        assert_eq!(prefix, [2, 1]);
        let mut wave = Wave::new(&mut prefix, 2);
        for job in [2, 1] {
            assert_eq!(next(&mut wave), Some(Next::Open { slot: 0, prepared: Some(job) }));
            wave.defer(job);
        }
        for _ in 0..2 { assert_eq!(next(&mut wave), Some(Next::Open { slot: 0, prepared: None })); }
        assert_eq!(next(&mut wave), None);
        assert_eq!(prefix, [2, 1]);
    }
}
