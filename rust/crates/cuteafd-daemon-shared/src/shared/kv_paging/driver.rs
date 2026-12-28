//! Real OS/Condvar Progress Driver (`#1521` §4 — NEVER `wait_policy::Backoff`).
//!
//! `cuteafd_transport::wait_policy::Backoff` spins indefinitely under `HostWait::Spin` and
//! schedules no OS thread wake. `#1521` instead drives `#1519::drive()` and ALL attached engines
//! sharing a `PortBudget` (including delayed opposite-GPU `#1518` `Pull` engines) via a real
//! `Condvar::wait_timeout` wake loop — guaranteeing forward progress with **zero new compute
//! submissions** under both [`HostWait::Block`] and [`HostWait::Spin`].
//!
//! Shutdown uses a paced, bounded drain (`Condvar::wait_timeout` between polls, never tight-spin)
//! and returns an explicit [`DriverShutdownError::TimedOutNonQuiescent`] if any participant fails
//! to reach quiescence before the deadline.

use super::KvPagingError;
use cuteafd_transport::wait_policy::HostWait;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// Default bounded shutdown drain timeout for [`ProgressDriverHandle`].
pub const DEFAULT_SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(2);

/// Maximum representable driver timeout (`365` days). Larger values (including [`Duration::MAX`])
/// can overflow [`Instant::checked_add`] across process uptime and are rejected fail-closed.
pub const MAX_DRIVER_TIMEOUT: Duration = Duration::from_secs(365 * 24 * 3600);

fn checked_deadline(now: Instant, timeout: Duration) -> Result<Instant, KvPagingError> {
    if timeout > MAX_DRIVER_TIMEOUT {
        return Err(KvPagingError::InvalidConfig(format!(
            "driver timeout {timeout:?} exceeds representable maximum {MAX_DRIVER_TIMEOUT:?}"
        )));
    }
    now.checked_add(timeout).ok_or_else(|| {
        KvPagingError::InvalidConfig(format!(
            "driver timeout {timeout:?} overflows Instant deadline arithmetic"
        ))
    })
}

#[derive(Debug, Default)]
struct WakeState {
    epoch: u64,
    shutdown_deadline: Option<(Instant, Duration)>,
}

/// Explicit error returned when [`ProgressDriverHandle`] shutdown cannot drain cleanly to
/// quiescence within its bounded `shutdown_timeout`.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum DriverShutdownError {
    #[error(
        "progress driver shutdown timed out after {timeout:?} with non-quiescent participants: {pending_participants:?}"
    )]
    TimedOutNonQuiescent {
        timeout: Duration,
        pending_participants: Vec<String>,
        stats: DriverStats,
    },

    #[error("progress driver shutdown timeout {timeout:?} is unrepresentable")]
    InvalidTimeout { timeout: Duration },

    #[error("progress driver participant failed during run/drain: {0}")]
    ParticipantFailed(#[from] KvPagingError),

    #[error("progress driver background thread panicked")]
    ThreadPanicked,
}

/// Shared OS/condvar wake primitive signaled on ticket submission, CQ completion, or
/// `PortBudget` credit release.
#[derive(Clone, Debug, Default)]
pub struct WakeSignal {
    inner: Arc<(Mutex<WakeState>, Condvar)>,
}

impl WakeSignal {
    pub fn new() -> Self {
        Self::default()
    }

    /// Wakes the progress driver immediately (on ticket submit, completion, or credit release).
    pub fn notify(&self) {
        let (lock, cvar) = &*self.inner;
        let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
        state.epoch = state.epoch.wrapping_add(1);
        cvar.notify_all();
    }

    /// Requests bounded shutdown drain of a background [`ProgressDriverHandle`], validating that
    /// `timeout` is representable via checked deadline arithmetic.
    ///
    /// If already shutting down, retains the earlier deadline so repeated shutdown calls cannot
    /// extend the bound indefinitely.
    pub fn try_shutdown_with_timeout(&self, timeout: Duration) -> Result<(), KvPagingError> {
        let deadline = checked_deadline(Instant::now(), timeout)?;
        self.install_shutdown_deadline(deadline, timeout);
        Ok(())
    }

    /// Requests bounded shutdown drain of a background [`ProgressDriverHandle`] without ever
    /// panicking (safe for `Drop` and infallible teardown paths).
    ///
    /// Unrepresentable timeouts (e.g. [`Duration::MAX`]) clamp safely to
    /// [`DEFAULT_SHUTDOWN_TIMEOUT`] (or `Duration::ZERO` on extreme clock overflow) so the worker
    /// is always notified and joined without panicking.
    pub fn shutdown_with_timeout(&self, timeout: Duration) {
        let now = Instant::now();
        let (deadline, effective_timeout) = match checked_deadline(now, timeout) {
            Ok(dl) => (dl, timeout),
            Err(_) => match now.checked_add(DEFAULT_SHUTDOWN_TIMEOUT) {
                Some(dl) => (dl, DEFAULT_SHUTDOWN_TIMEOUT),
                None => (now, Duration::ZERO),
            },
        };
        self.install_shutdown_deadline(deadline, effective_timeout);
    }

    fn install_shutdown_deadline(&self, deadline: Instant, timeout: Duration) {
        let (lock, cvar) = &*self.inner;
        let mut state = lock.lock().unwrap_or_else(|e| e.into_inner());
        state.shutdown_deadline = Some(match state.shutdown_deadline {
            Some((existing, existing_timeout)) if existing <= deadline => {
                (existing, existing_timeout)
            }
            _ => (deadline, timeout),
        });
        state.epoch = state.epoch.wrapping_add(1);
        cvar.notify_all();
    }

    /// Requests clean shutdown of a background [`ProgressDriverHandle`] using
    /// [`DEFAULT_SHUTDOWN_TIMEOUT`].
    pub fn shutdown(&self) {
        self.shutdown_with_timeout(DEFAULT_SHUTDOWN_TIMEOUT);
    }

    pub fn epoch(&self) -> u64 {
        let (lock, _) = &*self.inner;
        lock.lock().unwrap_or_else(|e| e.into_inner()).epoch
    }

    pub fn is_shutdown(&self) -> bool {
        let (lock, _) = &*self.inner;
        lock.lock()
            .unwrap_or_else(|e| e.into_inner())
            .shutdown_deadline
            .is_some()
    }

    pub fn shutdown_deadline(&self) -> Option<(Instant, Duration)> {
        let (lock, _) = &*self.inner;
        lock.lock()
            .unwrap_or_else(|e| e.into_inner())
            .shutdown_deadline
    }

    /// Waits on the OS [`Condvar`] until either `epoch` advances OR `timeout` elapses.
    ///
    /// Because [`Self::shutdown_with_timeout`] always increments `epoch`, an active waiter wakes
    /// immediately when shutdown is requested, while subsequent shutdown-drain iterations still
    /// pace via `Condvar::wait_timeout` instead of tight-spinning.
    pub fn wait_timeout(&self, seen_epoch: u64, timeout: Duration) -> (u64, bool) {
        let (lock, cvar) = &*self.inner;
        let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        if guard.epoch != seen_epoch {
            return (guard.epoch, guard.shutdown_deadline.is_some());
        }
        let (guard, _) = cvar
            .wait_timeout_while(guard, timeout, |st| st.epoch == seen_epoch)
            .unwrap_or_else(|e| e.into_inner());
        (guard.epoch, guard.shutdown_deadline.is_some())
    }

    /// Parks indefinitely on the OS [`Condvar`] while completely idle until `notify()` or
    /// `shutdown()`.
    pub fn wait_idle(&self, seen_epoch: u64) -> (u64, bool) {
        let (lock, cvar) = &*self.inner;
        let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        if guard.epoch != seen_epoch || guard.shutdown_deadline.is_some() {
            return (guard.epoch, guard.shutdown_deadline.is_some());
        }
        let guard = cvar
            .wait_while(guard, |st| {
                st.epoch == seen_epoch && st.shutdown_deadline.is_none()
            })
            .unwrap_or_else(|e| e.into_inner());
        (guard.epoch, guard.shutdown_deadline.is_some())
    }
}

/// Any engine sharing a coordinator RDMA [`PortBudget`] that must be driven forward even when no
/// new compute steps are submitted (e.g. `#1519` KV vaults, `#1518` expert `Pull`).
pub trait ProgressParticipant: Send {
    fn name(&self) -> &str;
    /// Executes one non-blocking progress pass. Returns `Ok(true)` if any completion or
    /// submission made progress.
    fn drive(&mut self) -> Result<bool, KvPagingError>;
    /// True while this participant has pending tickets or holds `PortBudget` credits.
    fn has_work_or_credits(&self) -> bool;
}

/// Observable execution metrics for [`ProgressDriver`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DriverStats {
    pub host_wait_mode_block: bool,
    pub drive_rounds: u64,
    pub participant_drives: u64,
    pub progress_events: u64,
    pub condvar_waits: u64,
}

/// Real OS/condvar progress driver advancing all attached engines sharing `PortBudget`.
#[derive(Clone, Debug)]
pub struct ProgressDriver {
    wake: WakeSignal,
    poll_interval: Duration,
}

impl ProgressDriver {
    pub fn new(wake: WakeSignal, poll_interval: Duration) -> Self {
        Self {
            wake,
            poll_interval: poll_interval.max(Duration::from_micros(50)),
        }
    }

    pub fn wake_signal(&self) -> WakeSignal {
        self.wake.clone()
    }

    /// Drives ALL `participants` until none has pending tickets or held `PortBudget` credits,
    /// using real `Condvar::wait_timeout` (NEVER `wait_policy::Backoff`) under BOTH
    /// [`HostWait::Block`] and [`HostWait::Spin`].
    ///
    /// Never returns `Ok` while pending work or credits remain: if `wake.shutdown()` is signaled
    /// before quiescence, continues paced draining up to the earlier of `timeout` and the shutdown
    /// deadline, then returns an explicit non-quiescent `Err(KvPagingError::Transport {
    /// quiescent: false, .. })` if still pending.
    pub fn run_until_quiescent(
        &self,
        participants: &mut [Box<dyn ProgressParticipant>],
        host_wait: HostWait,
        timeout: Duration,
    ) -> Result<DriverStats, KvPagingError> {
        let started = Instant::now();
        let deadline = checked_deadline(started, timeout)?;
        let mut stats = DriverStats {
            host_wait_mode_block: host_wait == HostWait::Block,
            ..DriverStats::default()
        };

        loop {
            let round_epoch = self.wake.epoch();
            let mut pending_names = Vec::new();
            let mut any_progress = false;
            stats.drive_rounds = stats.drive_rounds.saturating_add(1);

            for participant in participants.iter_mut() {
                if participant.has_work_or_credits() {
                    stats.participant_drives = stats.participant_drives.saturating_add(1);
                    if participant.drive()? {
                        any_progress = true;
                        stats.progress_events = stats.progress_events.saturating_add(1);
                    }
                    if participant.has_work_or_credits() {
                        pending_names.push(participant.name().to_string());
                    }
                }
            }

            if pending_names.is_empty() {
                return Ok(stats);
            }

            let shutdown_info = self.wake.shutdown_deadline();
            let effective_deadline = match shutdown_info {
                Some((shutdown_dl, _)) => deadline.min(shutdown_dl),
                None => deadline,
            };
            let now = Instant::now();
            if now >= effective_deadline {
                return Err(KvPagingError::Transport {
                    quiescent: false,
                    reason: format!(
                        "progress driver timed out after {:?} with non-quiescent pending work/credits {:?} (host_wait={})",
                        started.elapsed(),
                        pending_names,
                        host_wait.name()
                    ),
                });
            }
            if any_progress && shutdown_info.is_none() {
                // Immediately re-poll while completions/credits are actively draining during
                // normal operation; during shutdown we pace every round via `wait_timeout`.
                continue;
            }

            // Always block on the real OS Condvar regardless of HostWait::Block vs HostWait::Spin,
            // and never tight-spin or return Ok early while pending work remains.
            let remaining = effective_deadline.saturating_duration_since(now);
            let slice = self.poll_interval.min(remaining);
            let wait_epoch = if any_progress {
                self.wake.epoch()
            } else {
                round_epoch
            };
            let _ = self.wake.wait_timeout(wait_epoch, slice);
            stats.condvar_waits = stats.condvar_waits.saturating_add(1);
        }
    }
}

/// Owned background OS thread running [`ProgressDriver`] with real `Condvar` waits and a paced,
/// bounded shutdown drain.
pub struct ProgressDriverHandle {
    wake: WakeSignal,
    shutdown_timeout: Duration,
    thread: Option<JoinHandle<Result<DriverStats, DriverShutdownError>>>,
}

impl ProgressDriverHandle {
    /// Spawns a dedicated owner-thread progress loop with [`DEFAULT_SHUTDOWN_TIMEOUT`].
    pub fn spawn(
        wake: WakeSignal,
        participants: Vec<Box<dyn ProgressParticipant>>,
        host_wait: HostWait,
        poll_interval: Duration,
    ) -> Result<Self, KvPagingError> {
        Self::spawn_with_shutdown_timeout(
            wake,
            participants,
            host_wait,
            poll_interval,
            DEFAULT_SHUTDOWN_TIMEOUT,
        )
    }

    /// Spawns a dedicated owner-thread progress loop that parks on `Condvar::wait` when idle,
    /// uses `Condvar::wait_timeout` whenever any participant has pending tickets or holds
    /// `PortBudget` credits — independent of `HostWait::Block` vs `HostWait::Spin` — and bounds
    /// shutdown drain by `shutdown_timeout` without tight-spinning.
    pub fn spawn_with_shutdown_timeout(
        wake: WakeSignal,
        mut participants: Vec<Box<dyn ProgressParticipant>>,
        host_wait: HostWait,
        poll_interval: Duration,
        shutdown_timeout: Duration,
    ) -> Result<Self, KvPagingError> {
        let _ = checked_deadline(Instant::now(), shutdown_timeout)?;
        let thread_wake = wake.clone();
        let interval = poll_interval.max(Duration::from_micros(50));
        let handle = thread::Builder::new()
            .name("kv-paging-progress".into())
            .spawn(move || -> Result<DriverStats, DriverShutdownError> {
                let mut stats = DriverStats {
                    host_wait_mode_block: host_wait == HostWait::Block,
                    ..DriverStats::default()
                };
                loop {
                    let round_epoch = thread_wake.epoch();
                    let mut pending_names = Vec::new();
                    let mut any_progress = false;
                    stats.drive_rounds = stats.drive_rounds.saturating_add(1);
                    for p in &mut participants {
                        if p.has_work_or_credits() {
                            stats.participant_drives = stats.participant_drives.saturating_add(1);
                            if p.drive()? {
                                any_progress = true;
                                stats.progress_events = stats.progress_events.saturating_add(1);
                            }
                            if p.has_work_or_credits() {
                                pending_names.push(p.name().to_string());
                            }
                        }
                    }

                    let shutdown_info = thread_wake.shutdown_deadline();
                    if pending_names.is_empty() {
                        if shutdown_info.is_some() {
                            return Ok(stats);
                        }
                        let _ = thread_wake.wait_idle(round_epoch);
                        stats.condvar_waits = stats.condvar_waits.saturating_add(1);
                        continue;
                    }

                    if let Some((deadline, timeout)) = shutdown_info {
                        let now = Instant::now();
                        if now >= deadline {
                            return Err(DriverShutdownError::TimedOutNonQuiescent {
                                timeout,
                                pending_participants: pending_names,
                                stats,
                            });
                        }
                        // During shutdown, ALWAYS pace drain rounds with a bounded
                        // `Condvar::wait_timeout` slice even when `any_progress` is true, so a
                        // continuously-progressing participant cannot busy-spin until deadline.
                        let remaining = deadline.saturating_duration_since(now);
                        let slice = interval.min(remaining);
                        let wait_epoch = if any_progress {
                            thread_wake.epoch()
                        } else {
                            round_epoch
                        };
                        let _ = thread_wake.wait_timeout(wait_epoch, slice);
                        stats.condvar_waits = stats.condvar_waits.saturating_add(1);
                        continue;
                    }

                    if any_progress {
                        continue;
                    }
                    let _ = thread_wake.wait_timeout(round_epoch, interval);
                    stats.condvar_waits = stats.condvar_waits.saturating_add(1);
                }
            })
            .map_err(|e| {
                KvPagingError::InvalidConfig(format!("failed spawning progress thread: {e}"))
            })?;
        Ok(Self {
            wake,
            shutdown_timeout,
            thread: Some(handle),
        })
    }

    pub fn wake(&self) {
        self.wake.notify();
    }

    pub fn shutdown_timeout(&self) -> Duration {
        self.shutdown_timeout
    }

    /// Initiates paced, bounded shutdown drain using `self.shutdown_timeout` and joins the
    /// background thread. Returns `Err(DriverShutdownError::TimedOutNonQuiescent { .. })` if
    /// pending participants did not drain before the deadline.
    pub fn shutdown_and_join(self) -> Result<DriverStats, DriverShutdownError> {
        let timeout = self.shutdown_timeout;
        self.shutdown_and_join_timeout(timeout)
    }

    /// Initiates paced, bounded shutdown drain using an explicit `shutdown_timeout` and joins
    /// the background thread.
    ///
    /// Rejects unrepresentable timeouts (e.g. [`Duration::MAX`]) with
    /// [`DriverShutdownError::InvalidTimeout`] after cleanly notifying and joining the worker
    /// using the validated `self.shutdown_timeout` (never panicking or leaking the worker thread).
    pub fn shutdown_and_join_timeout(
        mut self,
        shutdown_timeout: Duration,
    ) -> Result<DriverStats, DriverShutdownError> {
        if checked_deadline(Instant::now(), shutdown_timeout).is_err() {
            self.wake.shutdown_with_timeout(self.shutdown_timeout);
            if let Some(handle) = self.thread.take() {
                let _ = handle.join();
            }
            return Err(DriverShutdownError::InvalidTimeout {
                timeout: shutdown_timeout,
            });
        }
        self.wake.shutdown_with_timeout(shutdown_timeout);
        if let Some(handle) = self.thread.take() {
            handle
                .join()
                .map_err(|_| DriverShutdownError::ThreadPanicked)?
        } else {
            Ok(DriverStats::default())
        }
    }
}

impl Drop for ProgressDriverHandle {
    fn drop(&mut self) {
        self.wake.shutdown_with_timeout(self.shutdown_timeout);
        if let Some(handle) = self.thread.take() {
            match handle.join() {
                Ok(Ok(_)) => {}
                Ok(Err(err)) => {
                    tracing::error!(
                        error = %err,
                        "kv_paging ProgressDriverHandle dropped before quiescence"
                    );
                }
                Err(_) => {
                    tracing::error!(
                        "kv_paging ProgressDriverHandle background thread panicked during Drop"
                    );
                }
            }
        }
    }
}
