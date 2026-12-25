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
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, AtomicUsize};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Thread-safe registry of active raw CUDA stream handles (`cudaStream_t` stored as `usize`)
/// owned by each elastic sidecar slot (both compute streams and dedicated H2D upload streams).
#[derive(Clone, Default, Debug)]
pub struct SidecarStreamRegistry {
    streams: Arc<Mutex<BTreeMap<u32, Vec<usize>>>>,
}

impl SidecarStreamRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Replace the set of CUDA streams (compute + H2D) that must be fenced before unmapping
    /// `sidecar_va[slot_id]`.
    pub fn register_streams(&self, slot_id: u32, raw_streams: &[*mut c_void]) {
        let handles: Vec<usize> = raw_streams
            .iter()
            .filter(|p| !p.is_null())
            .map(|&p| p as usize)
            .collect();
        self.streams
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(slot_id, handles);
    }

    /// Remove registered streams for `slot_id` (only after the sidecar thread has joined).
    pub fn clear_slot(&self, slot_id: u32) {
        self.streams
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&slot_id);
    }

    pub fn streams_for(&self, slot_id: u32) -> Vec<*mut c_void> {
        self.streams
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&slot_id)
            .map(|v| v.iter().map(|&addr| addr as *mut c_void).collect())
            .unwrap_or_default()
    }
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
        let streams = self.registry.streams_for(slot_id);
        if streams.is_empty() {
            return BoundedFenceResult::Completed;
        }
        let prev_dev = self.library.cuda_get_device().ok();
        if let Err(err) = self.library.cuda_set_device(self.device_id) {
            return BoundedFenceResult::Error(format!(
                "cuda_set_device({}) failed during sidecar {slot_id} fence: {err:#}",
                self.device_id
            ));
        }
        let result = (|| -> BoundedFenceResult {
            let mut events: Vec<*mut c_void> = Vec::with_capacity(streams.len());
            for &stream in &streams {
                let ev = match self.library.cuda_event_create_ordering() {
                    Ok(ev) => ev,
                    Err(err) => {
                        for created in events {
                            // SAFETY: freshly created unrecorded or completed event on current device.
                            let _ = unsafe { self.library.cuda_event_destroy(created) };
                        }
                        return BoundedFenceResult::Error(format!(
                            "cudaEventCreate failed for sidecar {slot_id}: {err:#}"
                        ));
                    }
                };
                // SAFETY: `ev` is valid and `stream` is registered by the sidecar whose LaunchGate
                // is already closed with active == 0.
                if let Err(err) = unsafe { self.library.cuda_event_record(ev, stream) } {
                    let _ = unsafe { self.library.cuda_event_destroy(ev) };
                    for created in events {
                        let _ = unsafe { self.library.cuda_event_destroy(created) };
                    }
                    return BoundedFenceResult::Error(format!(
                        "cudaEventRecord failed for sidecar {slot_id}: {err:#}"
                    ));
                }
                events.push(ev);
            }

            let deadline = Instant::now() + timeout;
            let mut pending: Vec<bool> = vec![true; events.len()];
            let mut outcome = BoundedFenceResult::Completed;
            loop {
                let mut any_pending = false;
                for (idx, &ev) in events.iter().enumerate() {
                    if !pending[idx] {
                        continue;
                    }
                    // SAFETY: `ev` was recorded on a live stream of `self.device_id`.
                    match unsafe { self.library.cuda_event_query(ev) } {
                        Ok(true) => pending[idx] = false,
                        Ok(false) => any_pending = true,
                        Err(err) => {
                            outcome = BoundedFenceResult::Error(format!(
                                "cudaEventQuery failed for sidecar {slot_id}: {err:#}"
                            ));
                            any_pending = false;
                            break;
                        }
                    }
                }
                if !any_pending {
                    break;
                }
                if Instant::now() >= deadline {
                    outcome = BoundedFenceResult::TimedOut;
                    break;
                }
                std::thread::sleep(Duration::from_micros(100));
            }

            // Destroy ONLY events known to have completed (do not destroy an event still queued
            // on a wedged stream after timeout; leaking one event handle avoids driver UAF).
            for (idx, ev) in events.into_iter().enumerate() {
                if !pending[idx] {
                    // SAFETY: event completed (`cudaEventQuery == true`).
                    let _ = unsafe { self.library.cuda_event_destroy(ev) };
                }
            }
            outcome
        })();

        if let Some(prev) = prev_dev {
            if prev != self.device_id {
                let _ = self.library.cuda_set_device(prev);
            }
        }
        result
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
    pub spawn: Box<dyn FnOnce(ElasticSidecarBinding) -> anyhow::Result<ElasticSidecarHandle> + Send>,
}

static PENDING_PLANS: OnceLock<Mutex<Vec<ElasticSidecarPlan>>> = OnceLock::new();
static REGISTERED_MIRRORS: OnceLock<Mutex<Vec<SidecarHostMirror>>> = OnceLock::new();
static REGISTERED_LARGEST_SLOT_BYTES: OnceLock<Mutex<u64>> = OnceLock::new();
static REGISTERED_STATIC_RESERVE_BYTES: OnceLock<Mutex<u64>> = OnceLock::new();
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
    *PENDING_PLANS
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = plans;
    ElasticSidecarPlanGuard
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
