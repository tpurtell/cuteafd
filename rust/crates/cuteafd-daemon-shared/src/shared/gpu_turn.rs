//! One paired RTX scheduler and its resident media owners take turns issuing CUDA work.
//!
//! A host driver call in the media owner can wait for a device to settle. If that device is
//! already spinning on a peer push that the scheduler has yet to issue, both hosts can stall.
//! The scheduler offers the turn only once all pushes of its current submission are queued.
//! Pending device work can then complete on its own; Spark exchange never takes this turn.

use std::cell::Cell;
use std::future::Future;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};
use tokio::sync::Notify;

#[derive(Default)]
struct State {
    scheduler: bool,
    scheduler_owner: bool,
    /// Set once a primary paired scheduler attaches via [`GpuTurn::scheduler`].
    /// Never cleared on drop so `is_closed()` stays distinct from an unattached
    /// paired turn where a primary scheduler forgot to register.
    scheduler_attached: bool,
    scheduler_waiting: bool,
    /// Set when a `MediaTurn` finishes while the primary scheduler is waiting
    /// (and no `joining()` drain is active) so back-to-back `media()` bursts
    /// yield at least one turn back to the scheduler instead of starving it.
    yield_to_scheduler: bool,
    media_waiting: usize,
    joining: usize,
    media_deadline: Option<Instant>,
    stalled: bool,
    closed: bool,
}

pub struct GpuTurn {
    stall: Duration,
    state: Mutex<State>,
    waiters: AtomicUsize,
    changed: Condvar,
    idle_changed: Notify,
}

impl std::fmt::Debug for GpuTurn {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let state = self.lock();
        f.debug_struct("GpuTurn")
            .field("stall", &self.stall)
            .field("scheduler", &state.scheduler)
            .field("scheduler_attached", &state.scheduler_attached)
            .field("media_waiting", &state.media_waiting)
            .field("joining", &state.joining)
            .field("stalled", &state.stalled)
            .field("closed", &state.closed)
            .finish()
    }
}

#[derive(Clone, Copy, Debug, thiserror::Error)]
#[error("a media owner held the GPU turn for more than {0:?}; the engine cannot continue")]
pub struct MediaStalled(Duration);

#[cfg(any(test, feature = "test-support"))]
pub fn media_stalled_for_test() -> MediaStalled {
    MediaStalled(Duration::from_millis(1))
}

impl GpuTurn {
    pub fn new() -> Self {
        Self::with_stall(Duration::from_secs(60))
    }

    /// Expire the turn deterministically at a chosen scheduler boundary.
    #[cfg(any(test, feature = "test-support"))]
    pub fn expire_media_deadline_for_test(&self) {
        self.lock().media_deadline = Some(Instant::now());
    }

    fn with_stall(stall: Duration) -> Self {
        Self {
            stall,
            state: Mutex::new(State::default()),
            waiters: AtomicUsize::new(0),
            changed: Condvar::new(),
            idle_changed: Notify::new(),
        }
    }

    /// Lock-free check for multi-round paired lane loops to yield at a
    /// completed boundary whenever a co-resident media or sidecar owner waits.
    pub fn has_waiters(&self) -> bool {
        self.waiters.load(Ordering::Acquire) != 0
    }

    /// True once the paired primary scheduler has closed or stalled this turn.
    pub fn is_closed(&self) -> bool {
        let state = self.lock();
        state.closed || state.stalled
    }

    /// True once a primary paired scheduler has attached via [`Self::scheduler`].
    /// Used by [`acquire_sidecar_turn`] to fail closed if a multi-RTX primary
    /// scheduler forgot to attach to the shared TP2 turn.
    pub fn is_scheduler_attached(&self) -> bool {
        self.lock().scheduler_attached
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn check(&self, state: &mut State) -> Result<(), MediaStalled> {
        state.stalled |= state
            .media_deadline
            .is_some_and(|deadline| Instant::now() >= deadline);
        if state.stalled {
            Err(MediaStalled(self.stall))
        } else {
            Ok(())
        }
    }

    /// Used by the single scheduler after startup, before serving requests.
    pub fn scheduler(&self) -> Result<SchedulerTurn<'_>, MediaStalled> {
        {
            let mut state = self.lock();
            assert!(
                !state.scheduler_owner,
                "at most one primary SchedulerTurn may attach to a GpuTurn; co-resident sidecars must use GpuTurn::media()"
            );
            state.scheduler_owner = true;
            state.scheduler_attached = true;
        }
        if let Err(err) = self.take() {
            self.lock().scheduler_owner = false;
            return Err(err);
        }
        Ok(SchedulerTurn(self))
    }

    fn take(&self) -> Result<(), MediaStalled> {
        let state = self.lock();
        self.take_locked(state, false)
    }

    fn take_locked(
        &self,
        mut state: MutexGuard<'_, State>,
        offered_to_media: bool,
    ) -> Result<(), MediaStalled> {
        state.scheduler_waiting = true;
        if offered_to_media {
            state.yield_to_scheduler = false;
            self.changed.notify_all();
        }
        loop {
            if let Err(err) = self.check(&mut state) {
                state.scheduler_waiting = false;
                state.yield_to_scheduler = false;
                self.changed.notify_all();
                return Err(err);
            }
            state = if let Some(deadline) = state.media_deadline {
                let left = deadline.saturating_duration_since(Instant::now());
                self.changed
                    .wait_timeout(state, left)
                    .unwrap_or_else(|p| p.into_inner())
                    .0
            } else if state.joining != 0 {
                self.changed.wait(state).unwrap_or_else(|p| p.into_inner())
            } else if !state.yield_to_scheduler && state.media_waiting != 0 {
                self.changed.wait(state).unwrap_or_else(|p| p.into_inner())
            } else {
                state.scheduler = true;
                state.scheduler_waiting = false;
                state.yield_to_scheduler = false;
                return Ok(());
            };
        }
    }

    fn release(&self) {
        {
            let mut state = self.lock();
            state.scheduler = false;
            state.yield_to_scheduler = false;
        }
        self.changed.notify_all();
    }

    /// Used by each local owner (media encoders and in-process sidecars) for
    /// bounded CUDA work and native teardown.
    pub fn media(&self) -> MediaTurn<'_> {
        let mut state = self.lock();
        state.media_waiting += 1;
        self.waiters.fetch_add(1, Ordering::Release);
        while state.scheduler
            || state.media_deadline.is_some()
            || (state.yield_to_scheduler
                && state.joining == 0
                && !state.closed
                && !state.stalled)
        {
            state = self.changed.wait(state).unwrap_or_else(|p| p.into_inner());
        }
        state.media_waiting -= 1;
        self.waiters.fetch_sub(1, Ordering::Release);
        state.media_deadline = Some(Instant::now() + self.stall);
        let closed = state.stalled || state.closed;
        self.changed.notify_all();
        self.idle_changed.notify_one();
        MediaTurn { turn: self, closed }
    }

    /// Number of local media/sidecar owners currently queued in [`Self::media`].
    pub fn media_waiting(&self) -> usize {
        self.lock().media_waiting
    }

    /// Block new paired submissions through the thread join. This is not a
    /// media permit: the closing thread must still be free to drain and exit.
    pub fn joining(&self) -> JoinTurn<'_> {
        let mut state = self.lock();
        state.joining += 1;
        self.waiters.fetch_add(1, Ordering::Release);
        state.yield_to_scheduler = false;
        self.changed.notify_all();
        while state.scheduler {
            state = self.changed.wait(state).unwrap_or_else(|p| p.into_inner());
        }
        JoinTurn(self)
    }

    async fn watch_idle(&self) -> MediaStalled {
        loop {
            let deadline = {
                let mut state = self.lock();
                if let Err(error) = self.check(&mut state) {
                    return error;
                }
                state.media_deadline
            };
            // Notify stores a permit if the owner changed state after the snapshot, before
            // we started waiting. With no owner working, idle has neither a timer nor a poll.
            if let Some(deadline) = deadline {
                tokio::select! {
                    _ = self.idle_changed.notified() => {},
                    _ = tokio::time::sleep_until(deadline.into()) => {},
                }
            } else {
                self.idle_changed.notified().await;
            }
        }
    }
}

pub struct SchedulerTurn<'a>(&'a GpuTurn);

impl SchedulerTurn<'_> {
    pub fn check(&self) -> Result<(), MediaStalled> {
        self.0.check(&mut self.0.lock())
    }

    /// Call only between complete submissions. If the owner is not waiting, retain the turn.
    pub fn offer(&self) -> Result<Duration, MediaStalled> {
        let mut state = self.0.lock();
        self.0.check(&mut state)?;
        if state.media_waiting == 0 && state.joining == 0 {
            return Ok(Duration::ZERO);
        }
        state.scheduler = false;
        let started = Instant::now();
        self.0.take_locked(state, true)?;
        Ok(started.elapsed())
    }

    /// Allow media while idle, but report a stall even if no request wakes the scheduler.
    pub async fn idle<T>(&self, wait: impl Future<Output = T>) -> Result<T, MediaStalled> {
        self.0.release();
        let value = tokio::select! {
            biased;
            error = self.0.watch_idle() => return Err(error),
            value = wait => value,
        };
        self.0.take()?;
        Ok(value)
    }
}

impl Drop for SchedulerTurn<'_> {
    fn drop(&mut self) {
        {
            let mut state = self.0.lock();
            state.closed = true;
            state.scheduler = false;
            state.scheduler_owner = false;
            state.scheduler_waiting = false;
            state.yield_to_scheduler = false;
        }
        self.0.changed.notify_all();
    }
}

pub struct JoinTurn<'a>(&'a GpuTurn);

impl Drop for JoinTurn<'_> {
    fn drop(&mut self) {
        self.0.lock().joining -= 1;
        self.0.waiters.fetch_sub(1, Ordering::Release);
        self.0.changed.notify_all();
    }
}

pub struct MediaTurn<'a> {
    turn: &'a GpuTurn,
    pub closed: bool,
}

impl Drop for MediaTurn<'_> {
    fn drop(&mut self) {
        {
            let mut state = self.turn.lock();
            let _ = self.turn.check(&mut state);
            state.media_deadline = None;
            if state.scheduler_waiting && state.joining == 0 && !state.stalled && !state.closed {
                state.yield_to_scheduler = true;
            }
        }
        self.turn.changed.notify_all();
        self.turn.idle_changed.notify_one();
    }
}

/// Scheduler-side adapter; absent on a single GPU or without a local tower.
pub struct SchedulerMedia<'a> {
    turn: Option<SchedulerTurn<'a>>,
    excluded: Cell<Duration>,
}

impl<'a> SchedulerMedia<'a> {
    pub fn new(turn: Option<&'a GpuTurn>) -> Result<Self, MediaStalled> {
        Ok(Self {
            turn: turn.map(GpuTurn::scheduler).transpose()?,
            excluded: Cell::default(),
        })
    }

    pub fn offer(
        &self,
        require_live: impl FnOnce() -> anyhow::Result<()>,
    ) -> anyhow::Result<()> {
        if let Some(turn) = &self.turn {
            require_live()?;
            let waited = turn.offer()?;
            if !waited.is_zero() {
                self.excluded.set(self.excluded.get() + waited);
            }
        }
        Ok(())
    }

    pub fn prefill_excluded(&self) -> &Cell<Duration> {
        self.excluded.set(Duration::ZERO);
        &self.excluded
    }

    pub fn check(&self) -> Result<(), MediaStalled> {
        self.turn.as_ref().map_or(Ok(()), SchedulerTurn::check)
    }

    pub fn is_active(&self) -> bool {
        self.turn.is_some()
    }

    pub fn raw(&self) -> Option<&'a GpuTurn> {
        self.turn.as_ref().map(|t| t.0)
    }

    pub fn receive<T>(
        &self,
        runtime: &tokio::runtime::Runtime,
        receive: &mut tokio::sync::mpsc::Receiver<T>,
    ) -> Result<Option<T>, MediaStalled> {
        match &self.turn {
            Some(turn) => runtime.block_on(turn.idle(receive.recv())),
            None => Ok(receive.blocking_recv()),
        }
    }

    /// Block on an arbitrary idle-wait future (such as `tokio::select!` combining primary
    /// requests with elastic VMM sidecar wake notifications), yielding the optional `GpuTurn`
    /// only when a paired local vision tower is active (zero `GpuTurn` on 1-GPU text serving).
    pub fn receive_select<R>(
        &self,
        runtime: &tokio::runtime::Runtime,
        fut: impl std::future::Future<Output = R>,
    ) -> Result<R, MediaStalled> {
        match &self.turn {
            Some(turn) => runtime.block_on(turn.idle(fut)),
            None => Ok(runtime.block_on(fut)),
        }
    }
}

static PROCESS_PAIRED_TURN: Mutex<Option<Arc<GpuTurn>>> = Mutex::new(None);

/// RAII guard restoring the previous process-wide paired-RTX [`GpuTurn`] on drop.
pub struct ProcessPairedTurnGuard(Option<Arc<GpuTurn>>);

impl Drop for ProcessPairedTurnGuard {
    fn drop(&mut self) {
        let mut slot = PROCESS_PAIRED_TURN
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *slot = self.0.take();
    }
}

/// Install a process-wide [`GpuTurn`] shared between a 2-GPU paired primary
/// scheduler, any local media encoders, and any in-process sidecars.
#[must_use = "the shared paired GpuTurn is removed when the guard drops"]
pub fn install_process_paired_turn(turn: Arc<GpuTurn>) -> ProcessPairedTurnGuard {
    let mut slot = PROCESS_PAIRED_TURN
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let prev = slot.replace(turn);
    ProcessPairedTurnGuard(prev)
}

/// Return the process-wide paired-RTX [`GpuTurn`] when installed (e.g. a 2-GPU
/// primary co-hosting an in-process sidecar). Returns `None` on 1-GPU launches
/// and standalone runs (zero overhead).
pub fn process_paired_turn() -> Option<Arc<GpuTurn>> {
    PROCESS_PAIRED_TURN
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .clone()
}

/// Return the process-wide paired-RTX [`GpuTurn`] exclusively for the sole
/// primary paired scheduler (`paired == true`). Non-primary schedulers (such as
/// in-process sidecars) MUST pass `None` rather than calling this helper so
/// `GpuTurn`'s single-scheduler invariant is preserved.
pub fn primary_process_gpu_turn(paired: bool) -> Option<Arc<GpuTurn>> {
    paired.then(process_paired_turn).flatten()
}

/// Acquire a bounded co-resident GPU turn for an in-process sidecar step when
/// sharing a 2-GPU paired primary process; returns `Ok(None)` with zero
/// overhead on 1-GPU launches, and fails closed if no primary paired scheduler
/// ever attached to the turn or once the paired primary turn has closed or stalled.
pub fn acquire_sidecar_turn(turn: Option<&GpuTurn>) -> anyhow::Result<Option<MediaTurn<'_>>> {
    let Some(turn) = turn else {
        return Ok(None);
    };
    if !turn.is_scheduler_attached() {
        anyhow::bail!(
            "paired primary scheduler never attached to shared TP2 GpuTurn; refusing unprotected sidecar CUDA work"
        );
    }
    let guard = turn.media();
    if guard.closed {
        anyhow::bail!("paired primary GPU turn closed; sidecar cannot submit CUDA work");
    }
    Ok(Some(guard))
}

pub fn paired_turn(paired: bool) -> Option<Arc<GpuTurn>> {
    if !paired {
        return None;
    }
    process_paired_turn().or_else(|| Some(Arc::new(GpuTurn::new())))
}

#[cfg(test)]
pub(crate) fn test_process_gpu_turn_lock() -> MutexGuard<'static, ()> {
    static LOCK: std::sync::OnceLock<Mutex<()>> = std::sync::OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, mpsc};
    use std::thread;

    /// Hang guard (and a stall bound that must not fire): generous, so a
    /// descheduled thread under concurrently running gates never trips it.
    const TEST_WAIT: Duration = Duration::from_secs(30);

    fn until_waiting(turn: &GpuTurn) {
        let deadline = Instant::now() + TEST_WAIT;
        while turn.lock().media_waiting == 0 {
            assert!(Instant::now() < deadline, "media did not queue");
            thread::yield_now();
        }
    }

    #[test]
    fn completed_submission_offers_the_turn_through_media_teardown() {
        let turn = Arc::new(GpuTurn::new());
        let scheduler = turn.scheduler().unwrap();
        let (stages, observed) = mpsc::channel();
        let owner = {
            let turn = turn.clone();
            thread::spawn(move || {
                let _media = turn.media();
                assert!(!turn.lock().scheduler);
                stages.send("encode").unwrap();
                assert!(!turn.lock().scheduler);
                stages.send("teardown").unwrap();
            })
        };
        until_waiting(&turn);
        assert!(
            observed.try_recv().is_err(),
            "media entered during a submission"
        );
        scheduler.offer().unwrap();
        assert_eq!(observed.try_recv(), Ok("encode"));
        assert_eq!(observed.try_recv(), Ok("teardown"));
        owner.join().unwrap();
        assert!(turn.lock().scheduler);
    }

    #[test]
    fn scheduler_exit_allows_teardown_but_not_a_queued_encode() {
        let turn = Arc::new(GpuTurn::new());
        let scheduler = turn.scheduler().unwrap();
        let owner = {
            let turn = turn.clone();
            thread::spawn(move || {
                let media = turn.media();
                assert!(media.closed);
                assert!(!turn.lock().scheduler);
            })
        };
        until_waiting(&turn);
        drop(scheduler);
        owner.join().unwrap();
    }

    #[test]
    fn two_owners_and_join_share_a_completed_boundary() {
        let turn = Arc::new(GpuTurn::with_stall(TEST_WAIT));
        let scheduler = turn.scheduler().unwrap();
        let (done, finished) = mpsc::channel();
        let owners: Vec<_> = (0..2)
            .map(|id| {
                let (turn, done) = (turn.clone(), done.clone());
                thread::spawn(move || {
                    let _media = turn.media();
                    assert!(!turn.lock().scheduler);
                    done.send(id).unwrap();
                })
            })
            .collect();
        let joiner = {
            let turn = turn.clone();
            thread::spawn(move || {
                let _join = turn.joining();
                for owner in owners {
                    owner.join().unwrap();
                }
                assert!(!turn.lock().scheduler);
            })
        };
        let deadline = Instant::now() + TEST_WAIT;
        loop {
            let state = turn.lock();
            if state.joining == 1 && state.media_waiting == 2 {
                break;
            }
            drop(state);
            assert!(Instant::now() < deadline, "owner or join did not queue");
            thread::yield_now();
        }
        assert!(finished.try_recv().is_err());
        scheduler.offer().unwrap();
        joiner.join().unwrap();
        assert_eq!(finished.try_iter().count(), 2);
        assert!(turn.lock().scheduler);
    }

    #[test]
    fn idle_reports_stall_before_receiving_a_request_or_joining_media() {
        let turn = Arc::new(GpuTurn::with_stall(Duration::from_millis(50)));
        let scheduler = turn.scheduler().unwrap();
        let (release, released) = mpsc::channel::<()>();
        let owner = {
            let turn = turn.clone();
            thread::spawn(move || {
                let _media = turn.media();
                released.recv_timeout(TEST_WAIT).unwrap();
            })
        };
        until_waiting(&turn);
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .unwrap();
        let result = runtime.block_on(async {
            tokio::time::timeout(TEST_WAIT, scheduler.idle(std::future::pending::<()>()))
                .await
                .unwrap()
        });
        assert!(matches!(result, Err(MediaStalled(_))));
        release.send(()).unwrap();
        owner.join().unwrap();
        assert!(scheduler.check().is_err());
    }

    #[test]
    fn deadline_follows_owner_acquisition_not_the_offer_or_previous_encode() {
        let turn = GpuTurn::with_stall(TEST_WAIT);
        let media = turn.media();
        // Simulate expiry without timing the test around a narrow sleep.
        turn.expire_media_deadline_for_test();
        drop(media);
        assert!(
            turn.scheduler().is_err(),
            "late completion must not hide a stall"
        );
        assert!(turn.media().closed, "a stalled turn stays terminal");
    }

    #[test]
    fn process_paired_turn_shares_instance_with_local_media_and_sidecar_steps() {
        let _lock = test_process_gpu_turn_lock();
        assert!(acquire_sidecar_turn(None).unwrap().is_none());
        let shared = Arc::new(GpuTurn::with_stall(TEST_WAIT));
        {
            let _guard = install_process_paired_turn(Arc::clone(&shared));
            assert!(Arc::ptr_eq(&process_paired_turn().unwrap(), &shared));
            assert!(Arc::ptr_eq(&paired_turn(true).unwrap(), &shared));
            assert!(paired_turn(false).is_none());
            let primary = primary_process_gpu_turn(true).expect("primary paired turn");
            assert!(Arc::ptr_eq(&primary, &shared));
            assert!(primary_process_gpu_turn(false).is_none());

            // Fail closed before a primary SchedulerTurn attaches (unattached TP2 guard).
            assert!(!shared.is_scheduler_attached());
            let unattached_err = acquire_sidecar_turn(Some(&shared))
                .err()
                .expect("unattached paired GpuTurn must refuse sidecar CUDA work");
            assert!(
                format!("{unattached_err:#}").contains("never attached"),
                "{unattached_err:#}"
            );

            let scheduler = shared.scheduler().unwrap();
            assert!(shared.is_scheduler_attached());
            assert!(!shared.has_waiters());
            let (entered, seen) = mpsc::channel();
            let sidecar = {
                let turn = Arc::clone(&shared);
                thread::spawn(move || {
                    let _step = acquire_sidecar_turn(Some(&turn)).unwrap().unwrap();
                    entered.send("step").unwrap();
                })
            };
            until_waiting(&shared);
            assert!(shared.has_waiters());
            assert!(seen.try_recv().is_err());
            scheduler.offer().unwrap();
            assert_eq!(seen.recv_timeout(TEST_WAIT), Ok("step"));
            sidecar.join().unwrap();
            assert!(!shared.has_waiters());

            // Dropping the primary SchedulerTurn closes the paired turn: future
            // sidecar GPU steps fail closed without touching CUDA.
            drop(scheduler);
            assert!(shared.is_closed());
            assert!(acquire_sidecar_turn(Some(&shared)).is_err());
        }
        assert!(process_paired_turn().is_none());
        assert!(primary_process_gpu_turn(true).is_none());
    }

    #[test]
    #[should_panic(expected = "at most one primary SchedulerTurn")]
    fn second_scheduler_cannot_attach_to_same_gpu_turn() {
        let turn = GpuTurn::new();
        let _primary = turn.scheduler().unwrap();
        let _duplicate = turn.scheduler();
    }

    /// Review #4739 Important 2 + Review #4813 Important 1: 60-burst back-to-back
    /// sidecar/media simulation.
    /// - With fairness, every released `MediaTurn` yields to a waiting scheduler so
    ///   primary and media alternate ~1:1 when the scheduler offers once per active
    ///   step (top-of-loop offer gated on `!active`, plus the pre-decode offer).
    /// - When `!active` (stalled/admitting), the top-of-loop offer still yields to
    ///   media cleanly.
    /// - Double-offering twice unconditionally per active step lets a waiting sidecar
    ///   claim TWO bursts per primary step (~BURSTS/2 primary rounds), proving why
    ///   active scheduler loops must gate their top-of-loop offer on idle/no-active.
    /// - When the primary scheduler is idle, back-to-back bursts run unthrottled.
    #[test]
    fn back_to_back_media_bursts_do_not_starve_waiting_scheduler_and_run_unthrottled_when_idle() {
        use std::sync::atomic::{AtomicBool, AtomicUsize};

        const BURSTS: usize = 60;
        let turn = Arc::new(GpuTurn::with_stall(TEST_WAIT));
        let primary = turn.scheduler().unwrap();
        let done = Arc::new(AtomicBool::new(false));
        let media_runs = Arc::new(AtomicUsize::new(0));

        let sidecar = {
            let turn = Arc::clone(&turn);
            let done = Arc::clone(&done);
            let media_runs = Arc::clone(&media_runs);
            thread::spawn(move || {
                for _ in 0..BURSTS {
                    let _guard = turn.media();
                    media_runs.fetch_add(1, Ordering::Relaxed);
                    thread::sleep(Duration::from_millis(16));
                }
                done.store(true, Ordering::Release);
            })
        };

        until_waiting(&turn);
        // Model both offer sites of the scheduler loops: top-of-loop (only when
        // nothing is active) and right before decode. With active=true, only the
        // pre-decode offer executes per step so primary and media alternate ~1:1.
        let active = true;
        let mut primary_rounds = 0usize;
        while !done.load(Ordering::Acquire) {
            if !active {
                primary.offer().unwrap();
            }
            primary.offer().unwrap();
            primary_rounds += 1;
            // Short simulated primary decode step.
            thread::sleep(Duration::from_millis(1));
        }
        sidecar.join().unwrap();
        assert_eq!(media_runs.load(Ordering::Relaxed), BURSTS);
        assert!(
            primary_rounds >= BURSTS - 2,
            "primary scheduler was starved during {BURSTS} back-to-back 16ms media bursts: got only {primary_rounds} rounds"
        );

        // Regression proof (Review #4813 #1): making BOTH offers unconditionally on
        // every active step lets a waiting back-to-back sidecar take TWO bursts per
        // primary round (halving primary rounds to ~BURSTS/2).
        const DOUBLE_BURSTS: usize = 20;
        let media_runs_double = Arc::new(AtomicUsize::new(0));
        let double_sidecar = {
            let turn = Arc::clone(&turn);
            let media_runs_double = Arc::clone(&media_runs_double);
            thread::spawn(move || {
                for _ in 0..DOUBLE_BURSTS {
                    let _guard = turn.media();
                    media_runs_double.fetch_add(1, Ordering::Relaxed);
                }
            })
        };
        // An offer with no queued waiter is a no-op. The scheduler can regain
        // the turn before the sidecar requeues, even between offers in a round.
        for round in 0..DOUBLE_BURSTS / 2 {
            for offer in 1..=2 {
                until_waiting(&turn);
                primary.offer().unwrap();
                assert_eq!(
                    media_runs_double.load(Ordering::Relaxed),
                    round * 2 + offer,
                    "each offer must run exactly one waiting burst"
                );
            }
        }
        double_sidecar.join().unwrap();
        assert_eq!(media_runs_double.load(Ordering::Relaxed), DOUBLE_BURSTS);

        // When active=false (e.g. stalled/media-pending), the top-of-loop offer
        // alone still yields cleanly to a waiting sidecar.
        let (stalled_tx, stalled_rx) = mpsc::channel();
        let stalled_sidecar = {
            let turn = Arc::clone(&turn);
            thread::spawn(move || {
                let _guard = turn.media();
                stalled_tx.send(()).unwrap();
            })
        };
        until_waiting(&turn);
        let active_stalled = false;
        if !active_stalled {
            primary.offer().unwrap();
        }
        stalled_rx.recv_timeout(TEST_WAIT).unwrap();
        stalled_sidecar.join().unwrap();

        // When the primary scheduler is idle, 60 back-to-back media bursts complete
        // unthrottled without needing any offer().
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .unwrap();
        let (tx, rx) = tokio::sync::oneshot::channel::<usize>();
        let idle_sidecar = {
            let turn = Arc::clone(&turn);
            thread::spawn(move || {
                let mut completed = 0usize;
                for _ in 0..BURSTS {
                    let guard = turn.media();
                    assert!(!guard.closed);
                    completed += 1;
                }
                tx.send(completed).unwrap();
            })
        };
        let completed = runtime
            .block_on(primary.idle(async { rx.await.unwrap() }))
            .unwrap();
        idle_sidecar.join().unwrap();
        assert_eq!(completed, BURSTS);
    }

    #[test]
    fn process_gpu_turn_is_shared_with_paired_turn_and_clears_on_drop() {
        let _lock = test_process_gpu_turn_lock();
        assert!(process_paired_turn().is_none());
        let turn = Arc::new(GpuTurn::new());
        {
            let _guard = install_process_paired_turn(turn.clone());
            let shared = paired_turn(true).expect("paired turn");
            assert!(Arc::ptr_eq(&shared, &turn));
            assert!(paired_turn(false).is_none());
            let primary = primary_process_gpu_turn(true).expect("primary paired turn");
            assert!(Arc::ptr_eq(&primary, &turn));
            assert!(primary_process_gpu_turn(false).is_none());
        }
        assert!(process_paired_turn().is_none());
        assert!(primary_process_gpu_turn(true).is_none());
    }
}
