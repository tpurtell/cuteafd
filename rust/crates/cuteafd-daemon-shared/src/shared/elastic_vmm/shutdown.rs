//! Deterministic bounded shutdown for elastic VMM sidecars (`#1290` Track 5, RFC §3,
//! `claude #4676 I9`, `#4679`).
//!
//! Strict 5-step shutdown order:
//! 1. Stop all sidecars (close request queues + close every [`LaunchGate`] with bounded timeout).
//! 2. Join all sidecar threads with a **bounded timeout** — a wedged/deadlocked sidecar thread
//!    MUST NEVER hang daemon shutdown; any unjoined sidecar's slabs stay permanently quarantined
//!    rather than being unmapped live underneath the running thread!
//! 3. Synchronize all primary and joined-sidecar compute/copy/H2D streams.
//! 4. Reclaim all reclaimable lent slabs back to primary KV (zero-scrubbed + verified 0 VA holes).
//! 5. Destroy `ElasticVmmPool` ONLY when all sidecar threads joined cleanly, primary streams
//!    synced cleanly, zero slots are `Faulted`, zero slabs are quarantined, and the primary engine
//!    has not fail-stopped (leaving pool cleanup to process exit otherwise so bounded shutdown
//!    never hangs in `cudaDeviceSynchronize()` and quarantined slabs stay intact).

use super::coordinator::{CoordinatorError, ElasticVmmCoordinator, EvictOutcome, SidecarStreamFence};
use cuteafd_engine::prefix::RefPagePool;
use cuteafd_ffi::elastic_vmm::{ElasticVmmDriver, ElasticVmmFlags};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// Completion witness paired with a sidecar worker thread so shutdown can perform a true bounded
/// timed join without ever blocking indefinitely on a wedged thread.
pub struct BoundedSidecarThread {
    pub slot_id: u32,
    stop_fn: Box<dyn FnOnce() + Send>,
    done: Arc<(Mutex<bool>, Condvar)>,
    handle: Option<JoinHandle<()>>,
}

impl BoundedSidecarThread {
    /// Spawn a sidecar worker thread wrapped with a bounded-join completion witness.
    pub fn spawn<F, S>(slot_id: u32, stop_fn: S, body: F) -> Self
    where
        F: FnOnce() + Send + 'static,
        S: FnOnce() + Send + 'static,
    {
        let done = Arc::new((Mutex::new(false), Condvar::new()));
        let done_clone = Arc::clone(&done);
        let handle = thread::spawn(move || {
            let _notify_on_exit = ExitSignal(done_clone);
            body();
        });
        Self {
            slot_id,
            stop_fn: Box::new(stop_fn),
            done,
            handle: Some(handle),
        }
    }

    fn signal_stop(&mut self) {
        let f = std::mem::replace(&mut self.stop_fn, Box::new(|| {}));
        f();
    }

    /// Signal stop and join with a bounded timeout (used when aborting a half-booted sidecar).
    pub fn stop_and_join(mut self, timeout: Duration) -> bool {
        self.signal_stop();
        self.join_bounded(timeout)
    }

    fn join_bounded(&mut self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        let (mu, cv) = &*self.done;
        let mut finished = mu.lock().unwrap_or_else(|e| e.into_inner());
        while !*finished {
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            let remaining = deadline.saturating_duration_since(now);
            let (g, _) = cv
                .wait_timeout(finished, remaining)
                .unwrap_or_else(|e| e.into_inner());
            finished = g;
        }
        drop(finished);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
        true
    }
}

struct ExitSignal(Arc<(Mutex<bool>, Condvar)>);

impl Drop for ExitSignal {
    fn drop(&mut self) {
        let (mu, cv) = &*self.0;
        let mut finished = mu.lock().unwrap_or_else(|e| e.into_inner());
        *finished = true;
        cv.notify_all();
    }
}

/// Summary produced by [`deterministic_bounded_shutdown`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShutdownReport {
    pub joined_sidecars: Vec<u32>,
    pub unjoined_sidecars: Vec<u32>,
    pub reclaimed_sidecars: Vec<u32>,
    pub quarantined_slabs: usize,
    pub pool_destroyed: bool,
    pub primary_fail_stopped: bool,
    pub elapsed: Duration,
}

/// Execute the exact 5-step deterministic bounded shutdown sequence.
pub fn deterministic_bounded_shutdown<D, F, P>(
    coordinator: &mut ElasticVmmCoordinator<D, F>,
    pool: &mut RefPagePool,
    mut sidecar_threads: Vec<BoundedSidecarThread>,
    gate_timeout: Duration,
    join_timeout: Duration,
    mut sync_primary_streams: P,
) -> ShutdownReport
where
    D: ElasticVmmDriver,
    F: SidecarStreamFence,
    P: FnMut() -> Result<(), String>,
{
    let started = Instant::now();
    let mut joined_sidecars = Vec::new();
    let mut unjoined_sidecars = Vec::new();
    let mut reclaimed_sidecars = Vec::new();
    let mut quarantined_slabs = 0usize;
    let mut primary_fail_stopped = coordinator.is_primary_fail_stopped();

    // Step 1: Stop all sidecars (close request queues + close every LaunchGate).
    for worker in &mut sidecar_threads {
        worker.signal_stop();
    }
    for slot_id in coordinator.slot_ids() {
        if let Some(gate) = coordinator.launch_gate(slot_id) {
            let _ = gate.close_and_drain(gate_timeout);
        }
    }

    // Step 2: Join all sidecar threads with a BOUNDED timeout.
    // Any unjoined (wedged) sidecar has its slabs permanently quarantined and NEVER unmapped live!
    let join_deadline = Instant::now() + join_timeout;
    for worker in &mut sidecar_threads {
        let remaining = join_deadline.saturating_duration_since(Instant::now());
        if worker.join_bounded(remaining) {
            joined_sidecars.push(worker.slot_id);
        } else {
            unjoined_sidecars.push(worker.slot_id);
            quarantined_slabs += coordinator.quarantine_unjoined_sidecar(
                worker.slot_id,
                pool,
                format!(
                    "sidecar {} thread failed to join within bounded shutdown timeout ({} ms); slabs quarantined (0 live unmaps)",
                    worker.slot_id,
                    join_timeout.as_millis()
                ),
            );
        }
    }

    // Step 3: Synchronize primary compute/copy streams (joined sidecar streams are fenced inside Step 4).
    let primary_synced = sync_primary_streams().is_ok();

    // Step 4: Reclaim all reclaimable lent slabs back to primary KV (skipping unjoined/faulted sidecars).
    let now = Instant::now();
    for slot_id in coordinator.slot_ids() {
        if unjoined_sidecars.contains(&slot_id) {
            continue;
        }
        if !primary_synced {
            quarantined_slabs += coordinator.quarantine_unjoined_sidecar(
                slot_id,
                pool,
                "primary stream synchronization failed during shutdown; slabs quarantined".into(),
            );
            continue;
        }
        match coordinator.evict_sidecar(slot_id, pool, true, now) {
            Ok(EvictOutcome::Reclaimed { .. }) => {
                reclaimed_sidecars.push(slot_id);
            }
            Ok(EvictOutcome::FaultedAndQuarantined {
                quarantined_slabs: q,
                ..
            }) => {
                quarantined_slabs += q;
            }
            Ok(_) => {}
            Err(CoordinatorError::PrimaryFailStop(_)) => {
                primary_fail_stopped = true;
            }
            Err(_) => {
                quarantined_slabs += coordinator.quarantine_unjoined_sidecar(
                    slot_id,
                    pool,
                    "reclaim error during shutdown; slabs quarantined".into(),
                );
            }
        }
    }

    if coordinator
        .driver()
        .verify_no_kv_va_holes(ElasticVmmFlags::NONE)
        .is_err()
    {
        primary_fail_stopped = true;
    }

    // Step 5: Destroy ElasticVmmPool ONLY when zero wedged threads remain live, primary streams
    // synced cleanly, zero slots are Faulted, zero slabs are quarantined, and primary has not
    // fail-stopped. Otherwise explicitly disarm (`abandon_pool()`) the driver so dropping the
    // coordinator later never runs `cuteafd_elastic_vmm_destroy` / `cudaDeviceSynchronize()`,
    // leaving GPU cleanup safely to OS process exit.
    let any_faulted = coordinator.slot_ids().into_iter().any(|id| {
        matches!(
            coordinator.sidecar_state(id),
            Some(super::coordinator::SidecarSlotState::Faulted { .. })
        )
    });
    let any_pre_quarantined = coordinator.slab_map().quarantined_pages_halves() != [0, 0];
    let pool_destroyed = if unjoined_sidecars.is_empty()
        && primary_synced
        && !any_faulted
        && quarantined_slabs == 0
        && !any_pre_quarantined
        && !primary_fail_stopped
    {
        coordinator.driver_mut().destroy_pool().is_ok()
    } else {
        coordinator.driver_mut().abandon_pool();
        false
    };

    ShutdownReport {
        joined_sidecars,
        unjoined_sidecars,
        reclaimed_sidecars,
        quarantined_slabs,
        pool_destroyed,
        primary_fail_stopped,
        elapsed: started.elapsed(),
    }
}
