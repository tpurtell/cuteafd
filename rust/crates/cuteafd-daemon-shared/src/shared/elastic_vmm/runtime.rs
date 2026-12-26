//! Runtime bridge, bounded CUDA stream fence, process-level plan handoff, and live `/v1/stats`
//! telemetry for elastic VMM sidecars (`#1290` Track 5 PR 5b).
//!
//! Decouples `cuteafd-family-qwen4` (primary KV pool + coordinator owner) from
//! `cuteafd-family-lfm3` (independent-thread sidecar worker) without introducing a circular
//! crate dependency.

use super::config::ElasticVmmConfig;
use super::coordinator::{BoundedFenceResult, SidecarPriority, SidecarSlotSpec, SidecarStreamFence};
use super::shutdown::BoundedSidecarThread;
use super::wake_channel::SidecarWakeSender;
use crate::shared::api::EngineHealth;
use crate::shared::prefix::budget::SidecarHostMirror;
use cuteafd_engine::elastic::LaunchGate;
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, AtomicUsize};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Lifecycle state of an elastic sidecar slot's registered CUDA streams.
#[derive(Debug, Clone)]
enum SlotStreamState {
    /// Streams are live on the sidecar worker thread and must be fenced with CUDA events.
    Active(Vec<usize>),
    /// Sidecar worker exited cleanly, synchronized/drained all registered streams, and retired
    /// them before destroying the handles — coordinator fencing can skip CUDA calls cleanly.
    RetiredDrained,
    /// Sidecar worker failed to drain or exited with a fault — coordinator fence must fail
    /// closed so slabs are quarantined rather than reclaimed.
    Faulted(String),
}

/// Thread-safe registry of active raw CUDA stream handles (`cudaStream_t` stored as `usize`)
/// owned by each elastic sidecar slot (both compute streams and dedicated H2D upload streams).
///
/// Coordinates clean worker retirement (`retire_drained`) with coordinator stream fencing
/// (`RealSidecarStreamFence`) through a per-slot mutex so stream handles are never destroyed
/// while `cudaEventRecord` is accessing them, and normal shutdown of a `Resident` slot never
/// calls `cudaEventRecord` on already-destroyed handles.
#[derive(Clone, Default, Debug)]
pub struct SidecarStreamRegistry {
    slots: Arc<Mutex<BTreeMap<u32, Arc<Mutex<SlotStreamState>>>>>,
}

impl SidecarStreamRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    fn slot_lock(&self, slot_id: u32) -> Option<Arc<Mutex<SlotStreamState>>> {
        self.slots
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&slot_id)
            .cloned()
    }

    fn slot_lock_or_insert(&self, slot_id: u32, initial: SlotStreamState) -> Arc<Mutex<SlotStreamState>> {
        let mut map = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        Arc::clone(
            map.entry(slot_id)
                .or_insert_with(|| Arc::new(Mutex::new(initial))),
        )
    }

    /// Replace the set of CUDA streams (compute + H2D) that must be fenced before unmapping
    /// `sidecar_va[slot_id]`.
    pub fn register_streams(&self, slot_id: u32, raw_streams: &[*mut c_void]) {
        let handles: Vec<usize> = raw_streams
            .iter()
            .filter(|p| !p.is_null())
            .map(|&p| p as usize)
            .collect();
        let lock = self.slot_lock_or_insert(slot_id, SlotStreamState::Active(Vec::new()));
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        *guard = SlotStreamState::Active(handles);
    }

    /// Synchronize and retire a sidecar slot's registered streams under the per-slot fence lock
    /// BEFORE destroying those CUDA stream handles on clean worker exit.
    ///
    /// - If `drain()` succeeds, transitions the slot to `RetiredDrained` (clearing raw handles)
    ///   so any subsequent coordinator fence during bounded shutdown completes without touching
    ///   destroyed CUDA stream handles.
    /// - If `drain()` fails, transitions the slot to `Faulted` so the coordinator quarantines
    ///   slabs rather than reclaiming them.
    pub fn retire_drained<F>(&self, slot_id: u32, drain: F) -> anyhow::Result<()>
    where
        F: FnOnce() -> anyhow::Result<()>,
    {
        let lock = self.slot_lock_or_insert(slot_id, SlotStreamState::Active(Vec::new()));
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        match drain() {
            Ok(()) => {
                *guard = SlotStreamState::RetiredDrained;
                Ok(())
            }
            Err(err) => {
                *guard = SlotStreamState::Faulted(format!("{err:#}"));
                Err(err)
            }
        }
    }

    /// Mark a sidecar slot's streams as faulted (e.g. scheduler error, panic, or graph drain
    /// fault) so coordinator fencing fails closed and quarantines its slabs.
    pub fn mark_faulted(&self, slot_id: u32, reason: impl Into<String>) {
        let lock = self.slot_lock_or_insert(slot_id, SlotStreamState::Active(Vec::new()));
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        *guard = SlotStreamState::Faulted(reason.into());
    }

    /// Remove registered streams for `slot_id` (only after the sidecar thread has joined and
    /// bounded shutdown has finished fencing).
    pub fn clear_slot(&self, slot_id: u32) {
        self.slots
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&slot_id);
    }

    pub fn streams_for(&self, slot_id: u32) -> Vec<*mut c_void> {
        let Some(lock) = self.slot_lock(slot_id) else {
            return Vec::new();
        };
        let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        match &*guard {
            SlotStreamState::Active(v) => v.iter().map(|&addr| addr as *mut c_void).collect(),
            SlotStreamState::RetiredDrained | SlotStreamState::Faulted(_) => Vec::new(),
        }
    }
}

trait CudaEventFenceOps {
    fn get_device(&mut self) -> anyhow::Result<i32>;
    fn set_device(&mut self, device_id: i32) -> anyhow::Result<()>;
    fn event_create_ordering(&mut self) -> anyhow::Result<*mut c_void>;
    unsafe fn event_record(&mut self, event: *mut c_void, stream: *mut c_void) -> anyhow::Result<()>;
    unsafe fn event_query(&mut self, event: *mut c_void) -> anyhow::Result<bool>;
    unsafe fn event_destroy(&mut self, event: *mut c_void) -> anyhow::Result<()>;
}

impl CudaEventFenceOps for &NativeLibrary {
    fn get_device(&mut self) -> anyhow::Result<i32> {
        self.cuda_get_device()
    }
    fn set_device(&mut self, device_id: i32) -> anyhow::Result<()> {
        self.cuda_set_device(device_id)
    }
    fn event_create_ordering(&mut self) -> anyhow::Result<*mut c_void> {
        self.cuda_event_create_ordering()
    }
    unsafe fn event_record(&mut self, event: *mut c_void, stream: *mut c_void) -> anyhow::Result<()> {
        unsafe { self.cuda_event_record(event, stream) }
    }
    unsafe fn event_query(&mut self, event: *mut c_void) -> anyhow::Result<bool> {
        unsafe { self.cuda_event_query(event) }
    }
    unsafe fn event_destroy(&mut self, event: *mut c_void) -> anyhow::Result<()> {
        unsafe { self.cuda_event_destroy(event) }
    }
}

fn fence_slot_with<O: CudaEventFenceOps>(
    ops: &mut O,
    registry: &SidecarStreamRegistry,
    device_id: i32,
    slot_id: u32,
    timeout: Duration,
) -> BoundedFenceResult {
    let deadline = Instant::now() + timeout;
    let Some(slot_lock) = registry.slot_lock(slot_id) else {
        return BoundedFenceResult::Completed;
    };

    let prev_dev: Option<i32>;
    let events: Vec<*mut c_void> = {
        // Bound per-slot mutex acquisition by the same fence deadline so a coordinator reclaim
        // racing a stalled worker retirement drain returns `TimedOut` (quarantining slabs cleanly)
        // instead of blocking indefinitely outside the fence timeout. Recheck `deadline` both
        // BEFORE each `try_lock` AND IMMEDIATELY AFTER acquiring the lock so a descheduled retry
        // never submits CUDA events or returns `Completed` after expiry.
        let guard = loop {
            if Instant::now() >= deadline {
                return BoundedFenceResult::TimedOut;
            }
            match slot_lock.try_lock() {
                Ok(g) => {
                    if Instant::now() >= deadline {
                        return BoundedFenceResult::TimedOut;
                    }
                    break g;
                }
                Err(std::sync::TryLockError::Poisoned(e)) => {
                    if Instant::now() >= deadline {
                        return BoundedFenceResult::TimedOut;
                    }
                    break e.into_inner();
                }
                Err(std::sync::TryLockError::WouldBlock) => {
                    if Instant::now() >= deadline {
                        return BoundedFenceResult::TimedOut;
                    }
                    std::thread::sleep(Duration::from_micros(100));
                }
            }
        };
        match &*guard {
            SlotStreamState::RetiredDrained => return BoundedFenceResult::Completed,
            SlotStreamState::Faulted(reason) => {
                return BoundedFenceResult::Error(format!(
                    "sidecar {slot_id} retired in faulted state: {reason}"
                ));
            }
            SlotStreamState::Active(handles) => {
                if handles.is_empty() {
                    return BoundedFenceResult::Completed;
                }
                prev_dev = ops.get_device().ok();
                if let Err(err) = ops.set_device(device_id) {
                    return BoundedFenceResult::Error(format!(
                        "cuda_set_device({device_id}) failed during sidecar {slot_id} fence: {err:#}"
                    ));
                }
                let mut created_events: Vec<*mut c_void> = Vec::with_capacity(handles.len());
                for &addr in handles {
                    let stream = addr as *mut c_void;
                    let ev = match ops.event_create_ordering() {
                        Ok(ev) => ev,
                        Err(err) => {
                            for created in created_events {
                                // SAFETY: `created` is a valid event created on `device_id`.
                                let _ = unsafe { ops.event_destroy(created) };
                            }
                            if let Some(prev) = prev_dev {
                                if prev != device_id {
                                    let _ = ops.set_device(prev);
                                }
                            }
                            return BoundedFenceResult::Error(format!(
                                "cudaEventCreate failed for sidecar {slot_id}: {err:#}"
                            ));
                        }
                    };
                    // SAFETY: `ev` is valid and `stream` is live while `guard` holds the slot lock.
                    if let Err(err) = unsafe { ops.event_record(ev, stream) } {
                        let _ = unsafe { ops.event_destroy(ev) };
                        for created in created_events {
                            let _ = unsafe { ops.event_destroy(created) };
                        }
                        if let Some(prev) = prev_dev {
                            if prev != device_id {
                                let _ = ops.set_device(prev);
                            }
                        }
                        return BoundedFenceResult::Error(format!(
                            "cudaEventRecord failed for sidecar {slot_id}: {err:#}"
                        ));
                    }
                    created_events.push(ev);
                }
                created_events
            }
        }
    };

    let mut pending: Vec<bool> = vec![true; events.len()];
    let mut outcome = BoundedFenceResult::Completed;
    'poll: loop {
        let mut any_pending = false;
        for (idx, &ev) in events.iter().enumerate() {
            if !pending[idx] {
                continue;
            }
            if Instant::now() >= deadline {
                outcome = BoundedFenceResult::TimedOut;
                break 'poll;
            }
            // SAFETY: `ev` was recorded on a live stream of `device_id` before releasing the lock.
            match unsafe { ops.event_query(ev) } {
                Ok(true) => {
                    if Instant::now() >= deadline {
                        outcome = BoundedFenceResult::TimedOut;
                        break 'poll;
                    }
                    pending[idx] = false;
                }
                Ok(false) => any_pending = true,
                Err(err) => {
                    outcome = BoundedFenceResult::Error(format!(
                        "cudaEventQuery failed for sidecar {slot_id}: {err:#}"
                    ));
                    break 'poll;
                }
            }
        }
        if !any_pending {
            if Instant::now() >= deadline {
                outcome = BoundedFenceResult::TimedOut;
            }
            break;
        }
        if Instant::now() >= deadline {
            outcome = BoundedFenceResult::TimedOut;
            break;
        }
        std::thread::sleep(Duration::from_micros(100));
    }

    // Destroy ALL created events even on timeout or query error: `cudaEventDestroy` is
    // non-blocking for recorded, incomplete events (CUDA defers resource release until
    // completion), preventing permanent handle leaks while preserving the fence error outcome.
    for ev in events {
        // SAFETY: `ev` was created on `device_id` and is destroyed exactly once.
        let _ = unsafe { ops.event_destroy(ev) };
    }

    if let Some(prev) = prev_dev {
        if prev != device_id {
            let _ = ops.set_device(prev);
        }
    }
    outcome
}

/// Real CUDA bounded sidecar stream fence (`claude #4679 B2`).
///
/// Uses non-blocking `cudaEventRecord` + `cudaEventQuery` polling up to `timeout` on every
/// registered compute + H2D stream for `slot_id`. If a sidecar stream fails to finish within
/// `timeout`, returns [`BoundedFenceResult::TimedOut`] WITHOUT blocking indefinitely and WITHOUT
/// allowing `cuMemUnmap(sidecar_va)` to proceed (slabs are quarantined instead).
pub struct RealSidecarStreamFence {
    library: Arc<NativeLibrary>,
    device_id: i32,
    registry: SidecarStreamRegistry,
}

impl RealSidecarStreamFence {
    pub fn new(library: Arc<NativeLibrary>, device_id: i32, registry: SidecarStreamRegistry) -> Self {
        Self {
            library,
            device_id,
            registry,
        }
    }

    pub fn registry(&self) -> SidecarStreamRegistry {
        self.registry.clone()
    }
}

impl SidecarStreamFence for RealSidecarStreamFence {
    fn fence_sidecar(&mut self, slot_id: u32, timeout: Duration) -> BoundedFenceResult {
        let mut lib: &NativeLibrary = self.library.as_ref();
        fence_slot_with(&mut lib, &self.registry, self.device_id, slot_id, timeout)
    }
}

/// Binding handed from the primary engine (`Qwen4`) to an elastic sidecar worker at boot,
/// giving it its permanently invariant `sidecar_va`, generation-bound `LaunchGate`, wake channel,
/// active-request counter, and CUDA stream fence registry.
pub struct ElasticSidecarBinding {
    pub slot_id: u32,
    pub sidecar_va: CuteafdDeviceBuffer,
    pub launch_gate: Arc<LaunchGate>,
    pub wake_tx: SidecarWakeSender,
    pub config: ElasticVmmConfig,
    pub active_requests: Arc<AtomicUsize>,
    pub activity_seq: Arc<AtomicU64>,
    /// Per-slot admission mutex serializing worker request entry (`active_requests` 0 -> 1)
    /// against coordinator idle-victim selection + `LaunchGate::close_and_drain` so an
    /// equal-priority wake or idle eviction can never cancel a racing newly-entered request.
    pub admission_lock: Arc<Mutex<()>>,
    pub stream_registry: SidecarStreamRegistry,
}

/// Live handle returned to the primary engine after spawning an independent-thread elastic sidecar.
pub struct ElasticSidecarHandle {
    pub slot_id: u32,
    pub sidecar_id: String,
    pub entry: cuteafd_api::sidecar::SidecarEntry,
    pub health: EngineHealth,
    pub active_requests: Arc<AtomicUsize>,
    pub activity_seq: Arc<AtomicU64>,
    pub thread: BoundedSidecarThread,
}

/// Pre-planned elastic sidecar registration prepared on CPU (zero GPU VRAM!) by `main.rs`
/// before `serve-qwen4` creates `NativeElasticVmmPool` and reserves `sidecar_va`.
pub struct ElasticSidecarPlan {
    pub slot_id: u32,
    pub sidecar_id: String,
    pub priority: SidecarPriority,
    pub device: i32,
    pub spec: SidecarSlotSpec,
    pub host_mirror: SidecarHostMirror,
    /// True when this elastic sidecar pre-warmed cuBLAS (and any cuFFT modules) on its
    /// worker thread BEFORE primary baseline sampling, so `sampled baseline` already captures
    /// the process-wide `CUDA_MODULE_LOADING=EAGER` cuBLAS module residency.
    pub pre_primary_cublas_initialized: bool,
    pub spawn: Box<dyn FnOnce(ElasticSidecarBinding) -> anyhow::Result<ElasticSidecarHandle> + Send>,
}

static PENDING_PLANS: OnceLock<Mutex<Vec<ElasticSidecarPlan>>> = OnceLock::new();
static REGISTERED_MIRRORS: OnceLock<Mutex<Vec<SidecarHostMirror>>> = OnceLock::new();
static REGISTERED_LARGEST_SLOT_BYTES: OnceLock<Mutex<u64>> = OnceLock::new();
static REGISTERED_STATIC_RESERVE_BYTES: OnceLock<Mutex<u64>> = OnceLock::new();
static REGISTERED_PRE_PRIMARY_CUBLAS_DEVICES: OnceLock<Mutex<BTreeSet<i32>>> = OnceLock::new();
static ELASTIC_STATS: OnceLock<Mutex<Option<Value>>> = OnceLock::new();

/// RAII guard clearing process-registered elastic sidecar plans & stats on drop.
pub struct ElasticSidecarPlanGuard;

impl Drop for ElasticSidecarPlanGuard {
    fn drop(&mut self) {
        if let Some(cell) = PENDING_PLANS.get() {
            cell.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
        if let Some(cell) = REGISTERED_MIRRORS.get() {
            cell.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
        if let Some(cell) = REGISTERED_LARGEST_SLOT_BYTES.get() {
            *cell.lock().unwrap_or_else(|e| e.into_inner()) = 0;
        }
        if let Some(cell) = REGISTERED_STATIC_RESERVE_BYTES.get() {
            *cell.lock().unwrap_or_else(|e| e.into_inner()) = 0;
        }
        if let Some(cell) = REGISTERED_PRE_PRIMARY_CUBLAS_DEVICES.get() {
            cell.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
        publish_elastic_vmm_stats(None);
    }
}

/// Install prepared elastic sidecar plans before launching `serve-qwen4`.
pub fn install_elastic_sidecar_plans(plans: Vec<ElasticSidecarPlan>) -> ElasticSidecarPlanGuard {
    let mirrors: Vec<SidecarHostMirror> = plans.iter().map(|p| p.host_mirror.clone()).collect();
    let largest_slot = plans
        .iter()
        .map(|p| p.spec.slot_bytes as u64)
        .max()
        .unwrap_or(0);
    let static_reserve: u64 = plans
        .iter()
        .map(|p| p.spec.static_graph_and_const_bytes)
        .fold(0u64, u64::saturating_add);
    let pre_primary_cublas_devices: BTreeSet<i32> = plans
        .iter()
        .filter(|p| p.pre_primary_cublas_initialized)
        .map(|p| p.device)
        .collect();
    *REGISTERED_MIRRORS
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = mirrors;
    *REGISTERED_LARGEST_SLOT_BYTES
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = largest_slot;
    *REGISTERED_STATIC_RESERVE_BYTES
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = static_reserve;
    *REGISTERED_PRE_PRIMARY_CUBLAS_DEVICES
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = pre_primary_cublas_devices;
    *PENDING_PLANS
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = plans;
    ElasticSidecarPlanGuard
}

/// True when at least one registered elastic sidecar already initialized cuBLAS on `device_id`
/// BEFORE primary baseline sampling (so `sampled baseline` already captures SM120 EAGER cuBLAS
/// module residency and primary does not need a duplicate `EAGER_BLAS_INIT_RESERVE_NAME`).
pub fn device_has_pre_primary_cublas(device_id: i32) -> bool {
    REGISTERED_PRE_PRIMARY_CUBLAS_DEVICES
        .get()
        .is_some_and(|cell| cell.lock().unwrap_or_else(|e| e.into_inner()).contains(&device_id))
}

/// Inspect registered sidecar pinned host weight mirrors for startup admission & host RAM budget.
pub fn registered_sidecar_host_mirrors() -> Vec<SidecarHostMirror> {
    REGISTERED_MIRRORS
        .get()
        .map(|cell| cell.lock().unwrap_or_else(|e| e.into_inner()).clone())
        .unwrap_or_default()
}

/// Inspect largest registered elastic sidecar virtual slot byte requirement.
pub fn registered_largest_sidecar_slot_bytes() -> u64 {
    REGISTERED_LARGEST_SLOT_BYTES
        .get()
        .map(|cell| *cell.lock().unwrap_or_else(|e| e.into_inner()))
        .unwrap_or(0)
}

/// Inspect total static non-elastic device reserve (e.g. sidecar decode graph reserves)
/// across all registered elastic sidecars so primary KV alignment preserves physical headroom.
pub fn registered_static_sidecar_reserve_bytes() -> u64 {
    REGISTERED_STATIC_RESERVE_BYTES
        .get()
        .map(|cell| *cell.lock().unwrap_or_else(|e| e.into_inner()))
        .unwrap_or(0)
}

/// Take pending elastic sidecar plans once `Qwen4Engine` has created `NativeElasticVmmPool`.
pub fn take_elastic_sidecar_plans() -> Vec<ElasticSidecarPlan> {
    PENDING_PLANS
        .get()
        .map(|cell| std::mem::take(&mut *cell.lock().unwrap_or_else(|e| e.into_inner())))
        .unwrap_or_default()
}

/// Publish live `/v1/stats["elastic_vmm"]` telemetry (`None` when `ELASTIC_VMM=off`).
pub fn publish_elastic_vmm_stats(snapshot: Option<Value>) {
    *ELASTIC_STATS
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = snapshot;
}

/// Snapshot of live `/v1/stats["elastic_vmm"]` telemetry (`None` when `ELASTIC_VMM=off`).
pub fn elastic_vmm_stats_snapshot() -> Option<Value> {
    ELASTIC_STATS
        .get()
        .and_then(|cell| cell.lock().unwrap_or_else(|e| e.into_inner()).clone())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::elastic_vmm::{
        deterministic_bounded_shutdown, ElasticVmmCoordinator, SidecarSlotState,
    };
    use cuteafd_engine::elastic::{SlabMap, MIN_SLAB_BYTES};
    use cuteafd_engine::prefix::RefPagePool;
    use cuteafd_ffi::elastic_vmm::{MockVmmBackend, SteppedElasticVmmPool};
    use std::collections::{BTreeMap, BTreeSet};

    struct FakeEventFenceDriver {
        device: i32,
        next_ev: usize,
        live_events: BTreeSet<usize>,
        destroyed_events: Vec<usize>,
        recorded_streams: Vec<usize>,
        destroyed_streams: BTreeSet<usize>,
        /// Per event-index (0-based creation order): Ok(true)=ready, Ok(false)=pending, Err=query error.
        query_results: Vec<Result<bool, &'static str>>,
        fail_record_on_stream: Option<usize>,
        sleep_on_query: Option<Duration>,
        ev_to_idx: BTreeMap<usize, usize>,
    }

    impl FakeEventFenceDriver {
        fn new(query_results: Vec<Result<bool, &'static str>>) -> Self {
            Self {
                device: 2,
                next_ev: 500,
                live_events: BTreeSet::new(),
                destroyed_events: Vec::new(),
                recorded_streams: Vec::new(),
                destroyed_streams: BTreeSet::new(),
                query_results,
                fail_record_on_stream: None,
                sleep_on_query: None,
                ev_to_idx: BTreeMap::new(),
            }
        }
    }

    impl CudaEventFenceOps for FakeEventFenceDriver {
        fn get_device(&mut self) -> anyhow::Result<i32> {
            Ok(self.device)
        }
        fn set_device(&mut self, device_id: i32) -> anyhow::Result<()> {
            self.device = device_id;
            Ok(())
        }
        fn event_create_ordering(&mut self) -> anyhow::Result<*mut c_void> {
            let id = self.next_ev;
            self.next_ev += 1;
            let idx = self.ev_to_idx.len();
            self.ev_to_idx.insert(id, idx);
            self.live_events.insert(id);
            Ok(id as *mut c_void)
        }
        unsafe fn event_record(
            &mut self,
            event: *mut c_void,
            stream: *mut c_void,
        ) -> anyhow::Result<()> {
            let sid = stream as usize;
            assert!(self.live_events.contains(&(event as usize)));
            if self.destroyed_streams.contains(&sid) {
                anyhow::bail!("CUDA_ERROR_INVALID_RESOURCE_HANDLE: stream {sid:#x} already destroyed");
            }
            if self.fail_record_on_stream == Some(sid) {
                anyhow::bail!("simulated cudaEventRecord failure on stream {sid:#x}");
            }
            self.recorded_streams.push(sid);
            Ok(())
        }
        unsafe fn event_query(&mut self, event: *mut c_void) -> anyhow::Result<bool> {
            let id = event as usize;
            assert!(self.live_events.contains(&id));
            if let Some(delay) = self.sleep_on_query {
                std::thread::sleep(delay);
            }
            let idx = self.ev_to_idx[&id];
            match self.query_results.get(idx).copied().unwrap_or(Ok(true)) {
                Ok(ready) => Ok(ready),
                Err(msg) => anyhow::bail!("{msg}"),
            }
        }
        unsafe fn event_destroy(&mut self, event: *mut c_void) -> anyhow::Result<()> {
            let id = event as usize;
            assert!(self.live_events.remove(&id), "double destroy of event {id}");
            self.destroyed_events.push(id);
            Ok(())
        }
    }

    #[test]
    fn fence_destroys_all_created_events_on_completion_timeout_query_error_and_record_error() {
        let s0 = 0x1001usize as *mut c_void;
        let s1 = 0x1002usize as *mut c_void;
        let reg = SidecarStreamRegistry::new();
        reg.register_streams(0, &[s0, s1]);

        // 1. Completion: both events destroyed, device restored.
        let mut ok_drv = FakeEventFenceDriver::new(vec![Ok(true), Ok(true)]);
        assert_eq!(
            fence_slot_with(&mut ok_drv, &reg, 0, 0, Duration::from_millis(20)),
            BoundedFenceResult::Completed
        );
        assert!(ok_drv.live_events.is_empty());
        assert_eq!(ok_drv.destroyed_events.len(), 2);
        assert_eq!(ok_drv.device, 2);

        // 2. Timeout with 1 completed + 1 still pending: BOTH events MUST be destroyed, outcome stays TimedOut!
        let mut to_drv = FakeEventFenceDriver::new(vec![Ok(true), Ok(false)]);
        assert_eq!(
            fence_slot_with(&mut to_drv, &reg, 0, 0, Duration::from_millis(5)),
            BoundedFenceResult::TimedOut
        );
        assert!(
            to_drv.live_events.is_empty(),
            "incomplete timed-out event must still be destroyed (CUDA defers release)"
        );
        assert_eq!(to_drv.destroyed_events.len(), 2);
        assert_eq!(to_drv.device, 2);

        // 3. Query error on 2nd event while 1st is pending: ALL created events MUST be destroyed, outcome stays Error!
        let mut qerr_drv = FakeEventFenceDriver::new(vec![Ok(false), Err("simulated query error")]);
        let res = fence_slot_with(&mut qerr_drv, &reg, 0, 0, Duration::from_millis(20));
        assert!(matches!(res, BoundedFenceResult::Error(_)), "{res:?}");
        assert!(
            qerr_drv.live_events.is_empty(),
            "all created events must be destroyed on query error"
        );
        assert_eq!(qerr_drv.destroyed_events.len(), 2);
        assert_eq!(qerr_drv.device, 2);

        // 4. Record error on 2nd stream: BOTH events MUST be destroyed, device restored.
        let mut rerr_drv = FakeEventFenceDriver::new(vec![Ok(true), Ok(true)]);
        rerr_drv.fail_record_on_stream = Some(s1 as usize);
        let res = fence_slot_with(&mut rerr_drv, &reg, 0, 0, Duration::from_millis(20));
        assert!(matches!(res, BoundedFenceResult::Error(_)), "{res:?}");
        assert!(rerr_drv.live_events.is_empty());
        assert_eq!(rerr_drv.destroyed_events.len(), 2);
        assert_eq!(rerr_drv.device, 2);
    }

    struct RegistryBackedFakeFence {
        registry: SidecarStreamRegistry,
        driver: Arc<Mutex<FakeEventFenceDriver>>,
    }

    impl SidecarStreamFence for RegistryBackedFakeFence {
        fn fence_sidecar(&mut self, slot_id: u32, timeout: Duration) -> BoundedFenceResult {
            let mut drv = self.driver.lock().unwrap();
            fence_slot_with(&mut *drv, &self.registry, 0, slot_id, timeout)
        }
    }

    #[test]
    fn clean_shutdown_of_resident_slot_retires_drained_streams_and_reclaims_without_quarantine() {
        let slab_bytes = MIN_SLAB_BYTES;
        let plane_slabs = vec![4usize; 2];
        let backend = MockVmmBackend::new(&plane_slabs, slab_bytes);
        let vmm_driver =
            SteppedElasticVmmPool::new(backend, 0, &plane_slabs, slab_bytes, std::ptr::null_mut())
                .unwrap();
        let page_bytes = 65_536;
        let total_pages = (4 * slab_bytes) / page_bytes;
        let slab_map = SlabMap::new(
            &[page_bytes; 2],
            &[4 * slab_bytes; 2],
            slab_bytes,
            total_pages,
            1,
        )
        .unwrap();
        let mut pool = RefPagePool::with_reserved(total_pages, 64, 1);

        let registry = SidecarStreamRegistry::new();
        let fake_driver = Arc::new(Mutex::new(FakeEventFenceDriver::new(vec![
            Ok(true),
            Ok(true),
        ])));
        let fence = RegistryBackedFakeFence {
            registry: registry.clone(),
            driver: Arc::clone(&fake_driver),
        };
        let cfg = ElasticVmmConfig {
            enabled: true,
            prefix_floor: 0.10,
            ..Default::default()
        };
        let mut coord = ElasticVmmCoordinator::new(cfg, vmm_driver, slab_map, fence);
        coord.set_timeouts(Duration::from_millis(50), Duration::from_millis(50));

        let slot_bytes = 2 * slab_bytes;
        let spec = SidecarSlotSpec {
            slot_id: 0,
            sidecar_id: "lfm3".into(),
            priority: SidecarPriority::ActiveLlm,
            slot_bytes,
            active_weights_bytes: (slot_bytes / 2) as u64,
            active_kv_bytes: (slot_bytes / 4) as u64,
            active_workspace_bytes: (slot_bytes / 8) as u64,
            static_graph_and_const_bytes: 128 << 20,
            graphs_bytes: 122 << 20,
            graphs_resident_bytes: Some((122 << 20, 122 << 20)),
            graph_namespace: None,
            host_weights_mirror_bytes: 1792 << 20,
            pool_tokens: 131_072,
            served_context: 131_072,
        };
        let _gate = coord.register_sidecar(spec).unwrap();

        let compute_stream_id = 0xCAFE_0001usize;
        let h2d_stream_id = 0xCAFE_0002usize;
        let compute_stream = compute_stream_id as *mut c_void;
        let h2d_stream = h2d_stream_id as *mut c_void;
        registry.register_streams(0, &[compute_stream, h2d_stream]);

        // Wake and promote slot 0 to `Resident`!
        let t0 = Instant::now();
        let gen = coord.begin_wake(0, &mut pool, t0).unwrap();
        coord
            .complete_wake(0, gen, Ok(()), &mut pool, t0)
            .unwrap();
        assert!(matches!(
            coord.sidecar_state(0),
            Some(SidecarSlotState::Resident { .. })
        ));

        // Spawn a worker that simulates clean retirement: waits for stop, drains & retires
        // streams via `retire_drained`, THEN destroys those CUDA stream handles before exiting!
        let stop_flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let sf_cb = Arc::clone(&stop_flag);
        let sf_worker = Arc::clone(&stop_flag);
        let reg_worker = registry.clone();
        let drv_worker = Arc::clone(&fake_driver);
        let worker = BoundedSidecarThread::spawn(
            0,
            move || sf_cb.store(true, std::sync::atomic::Ordering::Release),
            move || {
                while !sf_worker.load(std::sync::atomic::Ordering::Acquire) {
                    std::thread::sleep(Duration::from_millis(1));
                }
                reg_worker
                    .retire_drained(0, || Ok(()))
                    .expect("clean drain succeeds");
                // Simulate `retire_sidecar_backend` dropping Engine + h2d_stream (cudaStreamDestroy).
                let mut drv = drv_worker.lock().unwrap();
                drv.destroyed_streams.insert(compute_stream_id);
                drv.destroyed_streams.insert(h2d_stream_id);
            },
        );

        let report = deterministic_bounded_shutdown(
            &mut coord,
            &mut pool,
            vec![worker],
            Duration::from_millis(100),
            Duration::from_secs(2),
            || Ok(()),
        );
        assert_eq!(report.joined_sidecars, vec![0]);
        assert!(report.unjoined_sidecars.is_empty());
        assert_eq!(
            report.reclaimed_sidecars,
            vec![0],
            "Resident slot must reclaim cleanly on normal shutdown without hitting destroyed stream handles"
        );
        assert_eq!(report.quarantined_slabs, 0);
        assert!(report.pool_destroyed);
        assert!(
            fake_driver.lock().unwrap().recorded_streams.is_empty(),
            "coordinator must skip recording events on already-drained retired streams"
        );
    }

    #[test]
    fn failed_retirement_drain_quarantines_slabs_on_shutdown() {
        let slab_bytes = MIN_SLAB_BYTES;
        let plane_slabs = vec![4usize; 2];
        let backend = MockVmmBackend::new(&plane_slabs, slab_bytes);
        let vmm_driver =
            SteppedElasticVmmPool::new(backend, 0, &plane_slabs, slab_bytes, std::ptr::null_mut())
                .unwrap();
        let page_bytes = 65_536;
        let total_pages = (4 * slab_bytes) / page_bytes;
        let slab_map = SlabMap::new(
            &[page_bytes; 2],
            &[4 * slab_bytes; 2],
            slab_bytes,
            total_pages,
            1,
        )
        .unwrap();
        let mut pool = RefPagePool::with_reserved(total_pages, 64, 1);

        let registry = SidecarStreamRegistry::new();
        let fake_driver = Arc::new(Mutex::new(FakeEventFenceDriver::new(vec![Ok(true)])));
        let fence = RegistryBackedFakeFence {
            registry: registry.clone(),
            driver: Arc::clone(&fake_driver),
        };
        let mut coord = ElasticVmmCoordinator::new(
            ElasticVmmConfig {
                enabled: true,
                prefix_floor: 0.10,
                ..Default::default()
            },
            vmm_driver,
            slab_map,
            fence,
        );
        coord.set_timeouts(Duration::from_millis(50), Duration::from_millis(50));
        let slot_bytes = 2 * slab_bytes;
        let _gate = coord
            .register_sidecar(SidecarSlotSpec {
                slot_id: 0,
                sidecar_id: "lfm3".into(),
                priority: SidecarPriority::ActiveLlm,
                slot_bytes,
                active_weights_bytes: (slot_bytes / 2) as u64,
                active_kv_bytes: (slot_bytes / 4) as u64,
                active_workspace_bytes: (slot_bytes / 8) as u64,
                static_graph_and_const_bytes: 128 << 20,
                graphs_bytes: 122 << 20,
                graphs_resident_bytes: Some((122 << 20, 122 << 20)),
                graph_namespace: None,
                host_weights_mirror_bytes: 1792 << 20,
                pool_tokens: 131_072,
                served_context: 131_072,
            })
            .unwrap();
        registry.register_streams(0, &[0xBEEF_0001usize as *mut c_void]);
        let t0 = Instant::now();
        let gen = coord.begin_wake(0, &mut pool, t0).unwrap();
        coord
            .complete_wake(0, gen, Ok(()), &mut pool, t0)
            .unwrap();

        assert!(registry
            .retire_drained(0, || anyhow::bail!("CUDA stream sync error"))
            .is_err());
        let report = deterministic_bounded_shutdown(
            &mut coord,
            &mut pool,
            vec![],
            Duration::from_millis(100),
            Duration::from_secs(1),
            || Ok(()),
        );
        assert!(report.reclaimed_sidecars.is_empty());
        assert_eq!(report.quarantined_slabs, 2);
        assert!(!report.pool_destroyed);
    }

    #[test]
    fn held_slot_lock_times_out_within_fence_deadline_and_quarantines_slabs_without_blocking() {
        use crate::shared::elastic_vmm::EvictOutcome;

        let slab_bytes = MIN_SLAB_BYTES;
        let plane_slabs = vec![4usize; 2];
        let backend = MockVmmBackend::new(&plane_slabs, slab_bytes);
        let vmm_driver =
            SteppedElasticVmmPool::new(backend, 0, &plane_slabs, slab_bytes, std::ptr::null_mut())
                .unwrap();
        let page_bytes = 65_536;
        let total_pages = (4 * slab_bytes) / page_bytes;
        let slab_map = SlabMap::new(
            &[page_bytes; 2],
            &[4 * slab_bytes; 2],
            slab_bytes,
            total_pages,
            1,
        )
        .unwrap();
        let mut pool = RefPagePool::with_reserved(total_pages, 64, 1);

        let registry = SidecarStreamRegistry::new();
        let fake_driver = Arc::new(Mutex::new(FakeEventFenceDriver::new(vec![Ok(true)])));
        let fence = RegistryBackedFakeFence {
            registry: registry.clone(),
            driver: Arc::clone(&fake_driver),
        };
        let mut coord = ElasticVmmCoordinator::new(
            ElasticVmmConfig {
                enabled: true,
                prefix_floor: 0.10,
                ..Default::default()
            },
            vmm_driver,
            slab_map,
            fence,
        );
        coord.set_timeouts(Duration::from_millis(20), Duration::from_millis(20));
        let slot_bytes = 2 * slab_bytes;
        let _gate = coord
            .register_sidecar(SidecarSlotSpec {
                slot_id: 0,
                sidecar_id: "lfm3".into(),
                priority: SidecarPriority::ActiveLlm,
                slot_bytes,
                active_weights_bytes: (slot_bytes / 2) as u64,
                active_kv_bytes: (slot_bytes / 4) as u64,
                active_workspace_bytes: (slot_bytes / 8) as u64,
                static_graph_and_const_bytes: 128 << 20,
                graphs_bytes: 122 << 20,
                graphs_resident_bytes: Some((122 << 20, 122 << 20)),
                graph_namespace: None,
                host_weights_mirror_bytes: 1792 << 20,
                pool_tokens: 131_072,
                served_context: 131_072,
            })
            .unwrap();
        registry.register_streams(0, &[0xDEAD_0001usize as *mut c_void]);
        let t0 = Instant::now();
        let gen = coord.begin_wake(0, &mut pool, t0).unwrap();
        coord
            .complete_wake(0, gen, Ok(()), &mut pool, t0)
            .unwrap();

        // Hold slot 0's per-slot mutex inside `retire_drained` (simulating a stalled drain)
        // via a deterministic handshake (no sleep).
        let (locked_tx, locked_rx) = std::sync::mpsc::sync_channel::<()>(1);
        let (release_tx, release_rx) = std::sync::mpsc::sync_channel::<()>(1);
        let reg_holder = registry.clone();
        let holder = std::thread::spawn(move || {
            let _ = reg_holder.retire_drained(0, || {
                locked_tx.send(()).unwrap();
                release_rx.recv().unwrap();
                Ok(())
            });
        });
        locked_rx.recv().unwrap();

        // 1. Direct fence_slot_with MUST return TimedOut promptly without blocking or touching CUDA ops!
        let started = Instant::now();
        let direct = {
            let mut drv = fake_driver.lock().unwrap();
            fence_slot_with(&mut *drv, &registry, 0, 0, Duration::from_millis(20))
        };
        assert_eq!(direct, BoundedFenceResult::TimedOut);
        assert!(started.elapsed() < Duration::from_secs(1));
        assert!(fake_driver.lock().unwrap().recorded_streams.is_empty());

        // 2. Normal coordinator urgent reclaim racing the held slot lock MUST NOT block:
        //    it observes TimedOut, faults the slot, and quarantines all lent slabs cleanly!
        let started = Instant::now();
        let outcome = coord.evict_sidecar(0, &mut pool, true, Instant::now()).unwrap();
        assert!(started.elapsed() < Duration::from_secs(1));
        assert!(
            matches!(
                outcome,
                EvictOutcome::FaultedAndQuarantined {
                    quarantined_slabs: 2,
                    ..
                }
            ),
            "expected FaultedAndQuarantined(2) on contended slot lock timeout, got {outcome:?}"
        );
        assert_eq!(
            coord.slab_map().quarantined_slab_bytes(),
            (2 * slab_bytes) as u64
        );

        // Release the holder thread cleanly.
        release_tx.send(()).unwrap();
        holder.join().unwrap();

        // 3. Contention that clears BEFORE the fence deadline still completes cleanly!
        let reg2 = SidecarStreamRegistry::new();
        reg2.register_streams(1, &[0xDEAD_0002usize as *mut c_void]);
        let (l2_tx, l2_rx) = std::sync::mpsc::sync_channel::<()>(1);
        let (r2_tx, r2_rx) = std::sync::mpsc::sync_channel::<()>(1);
        let reg2_holder = reg2.clone();
        let h2 = std::thread::spawn(move || {
            reg2_holder
                .retire_drained(1, || {
                    l2_tx.send(()).unwrap();
                    r2_rx.recv().unwrap();
                    Ok(())
                })
                .unwrap();
        });
        l2_rx.recv().unwrap();
        let releaser = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(10));
            r2_tx.send(()).unwrap();
        });
        let mut drv2 = FakeEventFenceDriver::new(vec![Ok(true)]);
        assert_eq!(
            fence_slot_with(&mut drv2, &reg2, 0, 1, Duration::from_secs(1)),
            BoundedFenceResult::Completed
        );
        releaser.join().unwrap();
        h2.join().unwrap();

        // 4. Expired fence deadline BEFORE lock acquisition (zero timeout on unlocked active
        //    and RetiredDrained slots) MUST return TimedOut without recording events or returning Completed!
        let reg3 = SidecarStreamRegistry::new();
        reg3.register_streams(2, &[0xDEAD_0003usize as *mut c_void]);
        let mut drv3 = FakeEventFenceDriver::new(vec![Ok(true)]);
        assert_eq!(
            fence_slot_with(&mut drv3, &reg3, 0, 2, Duration::ZERO),
            BoundedFenceResult::TimedOut
        );
        assert!(
            drv3.recorded_streams.is_empty(),
            "expired fence must not record events after deadline"
        );
        assert!(drv3.live_events.is_empty());

        reg3.retire_drained(2, || Ok(())).unwrap();
        assert_eq!(
            fence_slot_with(&mut drv3, &reg3, 0, 2, Duration::ZERO),
            BoundedFenceResult::TimedOut
        );

        // 5. Late `Ok(true)` from `event_query` AFTER deadline expires MUST still return TimedOut,
        //    destroy ALL created events unconditionally, and restore the previous CUDA device!
        let reg4 = SidecarStreamRegistry::new();
        reg4.register_streams(
            3,
            &[
                0xDEAD_0004usize as *mut c_void,
                0xDEAD_0005usize as *mut c_void,
            ],
        );
        let mut late_drv = FakeEventFenceDriver::new(vec![Ok(true), Ok(true)]);
        late_drv.sleep_on_query = Some(Duration::from_millis(25));
        assert_eq!(
            fence_slot_with(&mut late_drv, &reg4, 0, 3, Duration::from_millis(5)),
            BoundedFenceResult::TimedOut
        );
        assert!(
            late_drv.live_events.is_empty(),
            "all created events must be destroyed when late readiness expires past deadline"
        );
        assert_eq!(late_drv.destroyed_events.len(), 2);
        assert_eq!(late_drv.device, 2, "previous CUDA device must be restored");
    }
}
