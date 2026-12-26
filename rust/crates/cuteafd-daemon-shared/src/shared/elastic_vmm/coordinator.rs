//! Primary scheduler-thread elastic VMM coordinator (`#1290` Track 5, RFC §§1-3).
//!
//! Owns the [`ElasticVmmDriver`] and [`SlabMap`] exclusively on the primary scheduler thread,
//! coordinates per-sidecar [`LaunchGate`]s, monotonic `residency_generation` counters, bounded
//! stream fences, 5-tier [`SlabReclaimer`] eviction priority, and live per-sidecar
//! [`SidecarOwnerAccounting`] snapshots.

use super::config::ElasticVmmConfig;
use super::wake_channel::SidecarWakeError;
use crate::shared::memory_report::reconcile::SidecarOwnerAccounting;
use cuteafd_engine::elastic::{GatePhase, LaunchGate, LaunchGateError, SlabMap, SlabMapError};
use cuteafd_engine::prefix::{Need, PrefixError, RefPagePool, SlabReclaimer};
use cuteafd_ffi::elastic_vmm::{ElasticVmmDriver, ElasticVmmFlags, SlabId};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use thiserror::Error;

/// Sidecar eviction priority class (RFC §3):
/// `VoiceRealtime` (`Qwen3-ASR`/`Qwen3-TTS`) > `ActiveLlm` (`LFM3`) > `IdleResident`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum SidecarPriority {
    ActiveLlm = 1,
    VoiceRealtime = 2,
}

/// Static specification for one elastic VMM sidecar slot on a device.
#[derive(Debug, Clone)]
pub struct SidecarSlotSpec {
    pub slot_id: u32,
    pub sidecar_id: String,
    pub priority: SidecarPriority,
    pub slot_bytes: usize,
    pub active_weights_bytes: u64,
    pub active_kv_bytes: u64,
    pub active_workspace_bytes: u64,
    pub static_graph_and_const_bytes: u64,
    pub graphs_bytes: u64,
    pub graphs_resident_bytes: Option<(u64, u64)>,
    pub graph_namespace: Option<String>,
    pub host_weights_mirror_bytes: u64,
    pub pool_tokens: u64,
    pub served_context: usize,
}

impl SidecarSlotSpec {
    /// Exact tail rounding bytes inside the sidecar's borrowed 16 MiB slabs.
    pub fn slab_rounding_slack_bytes(&self) -> Result<u64, CoordinatorError> {
        let active = self
            .active_weights_bytes
            .checked_add(self.active_kv_bytes)
            .and_then(|v| v.checked_add(self.active_workspace_bytes))
            .ok_or_else(|| {
                CoordinatorError::InvalidSpec(format!(
                    "sidecar {} active bucket sum overflowed u64",
                    self.sidecar_id
                ))
            })?;
        (self.slot_bytes as u64).checked_sub(active).ok_or_else(|| {
            CoordinatorError::InvalidSpec(format!(
                "sidecar {} active buckets ({active} B) exceed reserved slot_bytes ({} B)",
                self.sidecar_id, self.slot_bytes
            ))
        })
    }
}

/// Live residency state of one elastic sidecar slot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SidecarSlotState {
    Cold,
    Waking {
        generation: u64,
        started_at: Instant,
        slabs: Vec<SlabId>,
    },
    Resident {
        generation: u64,
        resident_since: Instant,
        last_active_at: Instant,
        active_requests: usize,
        slabs: Vec<SlabId>,
    },
    Quiescing {
        generation: u64,
        slabs: Vec<SlabId>,
    },
    Evicting {
        generation: u64,
        slabs: Vec<SlabId>,
    },
    Faulted {
        reason: String,
        quarantined_slabs: Vec<SlabId>,
    },
}

/// Result of a bounded sidecar compute + H2D stream fence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BoundedFenceResult {
    Completed,
    TimedOut,
    Error(String),
}

/// Trait abstracting bounded sidecar stream synchronization (compute + H2D streams) so CPU
/// unit tests can inject fence timeouts and errors cleanly without a GPU.
pub trait SidecarStreamFence {
    fn fence_sidecar(&mut self, slot_id: u32, timeout: Duration) -> BoundedFenceResult;
}

/// Default no-op fence for pure-CPU tests where no real CUDA streams are executing.
#[derive(Debug, Default)]
pub struct ImmediateFence;

impl SidecarStreamFence for ImmediateFence {
    fn fence_sidecar(&mut self, _slot_id: u32, _timeout: Duration) -> BoundedFenceResult {
        BoundedFenceResult::Completed
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WakeCompletionDisposition {
    /// Generation matched active `Waking` state; gate promoted to `Resident`.
    PromotedResident { generation: u64 },
    /// Stale completion from an interrupted wake or already-evicted generation; ignored safely.
    StaleIgnored { expected: u64, got: u64 },
    /// Upload worker reported failure; sidecar was cleanly evicted and slabs reclaimed.
    UploadFailedReclaimed { reason: String },
    /// Upload worker reported failure and cleanup faulted/quarantined slabs (0 VA holes).
    UploadFailedQuarantined { reason: String },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EvictOutcome {
    AlreadyCold,
    AlreadyFaulted,
    ProtectedByMinDwell,
    Reclaimed {
        new_generation: u64,
        republished_pages: usize,
    },
    FaultedAndQuarantined {
        new_generation: u64,
        reason: String,
        quarantined_slabs: usize,
    },
}

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum CoordinatorError {
    #[error("invalid sidecar specification: {0}")]
    InvalidSpec(String),
    #[error("unknown sidecar slot {0}")]
    UnknownSlot(u32),
    #[error("slab map error: {0}")]
    SlabMap(#[from] SlabMapError),
    #[error("sidecar wake error: {0}")]
    Wake(#[from] SidecarWakeError),
    #[error("FATAL primary KV VA hole fail-stop: {0}")]
    PrimaryFailStop(String),
}

#[derive(Clone)]
struct LiveSlotActivity {
    active_requests: Arc<AtomicUsize>,
    admission_lock: Arc<Mutex<()>>,
}

struct ManagedSidecar {
    spec: SidecarSlotSpec,
    gate: Arc<LaunchGate>,
    va: cuteafd_ffi::CuteafdDeviceBuffer,
    residency_generation: u64,
    active_requests: usize,
    last_active_at: Option<Instant>,
    live_activity: Option<LiveSlotActivity>,
    state: SidecarSlotState,
}

/// Primary scheduler-thread elastic VMM coordinator managing slab lending, reclamation,
/// generation monotonicity, `LaunchGate` draining, quarantine accounting, and `SlabReclaimer`.
pub struct ElasticVmmCoordinator<D: ElasticVmmDriver, F: SidecarStreamFence = ImmediateFence> {
    config: ElasticVmmConfig,
    driver: D,
    slab_map: SlabMap,
    fence: F,
    sidecars: BTreeMap<u32, ManagedSidecar>,
    gate_drain_timeout: Duration,
    stream_fence_timeout: Duration,
    in_flight_transitions: usize,
    primary_fail_stopped: bool,
    flags: ElasticVmmFlags,
    reclaim_fence_streams: Vec<*mut c_void>,
    zero_scrub_stream: *mut c_void,
}

impl<D: ElasticVmmDriver, F: SidecarStreamFence> ElasticVmmCoordinator<D, F> {
    pub fn new(
        config: ElasticVmmConfig,
        driver: D,
        slab_map: SlabMap,
        fence: F,
    ) -> Self {
        Self {
            config,
            driver,
            slab_map,
            fence,
            sidecars: BTreeMap::new(),
            gate_drain_timeout: Duration::from_millis(15),
            stream_fence_timeout: Duration::from_millis(250),
            in_flight_transitions: 0,
            primary_fail_stopped: false,
            flags: ElasticVmmFlags::NONE,
            reclaim_fence_streams: Vec::new(),
            zero_scrub_stream: std::ptr::null_mut(),
        }
    }

    pub fn set_timeouts(&mut self, gate_drain_timeout: Duration, stream_fence_timeout: Duration) {
        self.gate_drain_timeout = gate_drain_timeout;
        self.stream_fence_timeout = stream_fence_timeout;
    }

    pub fn set_flags(&mut self, flags: ElasticVmmFlags) {
        self.flags = flags;
    }

    pub fn set_streams(
        &mut self,
        reclaim_fence_streams: Vec<*mut c_void>,
        zero_scrub_stream: *mut c_void,
    ) {
        self.reclaim_fence_streams = reclaim_fence_streams;
        self.zero_scrub_stream = zero_scrub_stream;
    }

    pub fn driver(&self) -> &D {
        &self.driver
    }

    pub fn driver_mut(&mut self) -> &mut D {
        &mut self.driver
    }

    pub fn slab_map(&self) -> &SlabMap {
        &self.slab_map
    }

    pub fn fence_mut(&mut self) -> &mut F {
        &mut self.fence
    }

    pub fn is_primary_fail_stopped(&self) -> bool {
        self.primary_fail_stopped
    }

    pub fn set_transition_in_flight_for_test(&mut self, active: bool) {
        self.in_flight_transitions = usize::from(active);
    }

    /// Reserve a permanent VA-invariant sidecar slot (`0 B` physical VRAM while `Cold`).
    pub fn register_sidecar(
        &mut self,
        spec: SidecarSlotSpec,
    ) -> Result<Arc<LaunchGate>, CoordinatorError> {
        self.register_sidecar_with_va(spec).map(|(gate, _)| gate)
    }

    /// Reserve a permanent VA-invariant sidecar slot (`0 B` physical VRAM while `Cold`),
    /// returning both its generation-bound [`LaunchGate`] and the reserved `sidecar_va` buffer.
    pub fn register_sidecar_with_va(
        &mut self,
        spec: SidecarSlotSpec,
    ) -> Result<(Arc<LaunchGate>, cuteafd_ffi::CuteafdDeviceBuffer), CoordinatorError> {
        let _ = spec.slab_rounding_slack_bytes()?;
        if spec.slot_bytes == 0 || spec.slot_bytes % self.driver.slab_bytes() != 0 {
            return Err(CoordinatorError::InvalidSpec(format!(
                "sidecar {} slot_bytes ({}) must be a positive multiple of slab_bytes ({})",
                spec.sidecar_id,
                spec.slot_bytes,
                self.driver.slab_bytes()
            )));
        }
        if self.sidecars.contains_key(&spec.slot_id) {
            return Err(CoordinatorError::InvalidSpec(format!(
                "duplicate sidecar slot_id {}",
                spec.slot_id
            )));
        }
        let va = self
            .driver
            .reserve_sidecar(spec.slot_id, spec.slot_bytes)
            .map_err(|e| CoordinatorError::InvalidSpec(e.to_string()))?;
        let gate = Arc::new(LaunchGate::new());
        let slot_id = spec.slot_id;
        self.sidecars.insert(
            slot_id,
            ManagedSidecar {
                spec,
                gate: Arc::clone(&gate),
                va,
                residency_generation: 0,
                active_requests: 0,
                last_active_at: None,
                live_activity: None,
                state: SidecarSlotState::Cold,
            },
        );
        Ok((gate, va))
    }

    /// Attach the worker's live `active_requests` atomic and `admission_lock` to `slot_id`
    /// so idle-victim eviction (`evict_one_sidecar_for_wake`, `poll_idle_evicts`, and
    /// `reclaim_idle_residents`) atomically revalidates live activity and closes `LaunchGate`
    /// under `admission_lock` — preventing equal-priority wakes or idle sweeps from ever
    /// cancelling a request that entered between polls.
    pub fn attach_live_activity(
        &mut self,
        slot_id: u32,
        active_requests: Arc<AtomicUsize>,
        admission_lock: Arc<Mutex<()>>,
    ) -> Result<(), CoordinatorError> {
        let slot = self
            .sidecars
            .get_mut(&slot_id)
            .ok_or(CoordinatorError::UnknownSlot(slot_id))?;
        slot.live_activity = Some(LiveSlotActivity {
            active_requests,
            admission_lock,
        });
        Ok(())
    }

    pub fn sidecar_va(&self, slot_id: u32) -> Option<cuteafd_ffi::CuteafdDeviceBuffer> {
        self.sidecars.get(&slot_id).map(|s| s.va)
    }

    pub fn sidecar_spec(&self, slot_id: u32) -> Option<&SidecarSlotSpec> {
        self.sidecars.get(&slot_id).map(|s| &s.spec)
    }

    pub fn slot_ids(&self) -> Vec<u32> {
        self.sidecars.keys().copied().collect()
    }

    pub fn launch_gate(&self, slot_id: u32) -> Option<Arc<LaunchGate>> {
        self.sidecars.get(&slot_id).map(|s| Arc::clone(&s.gate))
    }

    pub fn residency_generation(&self, slot_id: u32) -> Option<u64> {
        self.sidecars.get(&slot_id).map(|s| s.residency_generation)
    }

    pub fn sidecar_state(&self, slot_id: u32) -> Option<&SidecarSlotState> {
        self.sidecars.get(&slot_id).map(|s| &s.state)
    }

    pub fn set_active_requests(&mut self, slot_id: u32, count: usize, now: Instant) -> Result<(), CoordinatorError> {
        let slot = self
            .sidecars
            .get_mut(&slot_id)
            .ok_or(CoordinatorError::UnknownSlot(slot_id))?;
        let prev = slot.active_requests;
        slot.active_requests = count;
        if count > 0 || prev > 0 {
            slot.last_active_at = Some(now);
        }
        if let SidecarSlotState::Resident {
            active_requests,
            last_active_at,
            ..
        } = &mut slot.state
        {
            let prev_state = *active_requests;
            *active_requests = count;
            if count > 0 || prev_state > 0 {
                *last_active_at = now;
            }
        }
        Ok(())
    }

    /// Record completed or observed request activity on `slot_id` (e.g. a fast request that
    /// started and completed between primary idle polls) without resetting `last_active_at`
    /// during quiescent idle ticks.
    pub fn note_activity(&mut self, slot_id: u32, now: Instant) -> Result<(), CoordinatorError> {
        let slot = self
            .sidecars
            .get_mut(&slot_id)
            .ok_or(CoordinatorError::UnknownSlot(slot_id))?;
        slot.last_active_at = Some(now);
        if let SidecarSlotState::Resident { last_active_at, .. } = &mut slot.state {
            *last_active_at = now;
        }
        Ok(())
    }

    /// Begin waking a `Cold` sidecar slot: select free/already-drained slabs above slab 0 and
    /// `prefix_floor`, lend them via `ElasticVmmDriver::lend`, withhold newly covered pages from
    /// `pool`, bump `residency_generation`, and open the sidecar's [`LaunchGate`] in `Waking`
    /// phase for H2D upload chunks and `reinit_persistent_state()`.
    pub fn begin_wake(
        &mut self,
        slot_id: u32,
        pool: &mut RefPagePool,
        now: Instant,
    ) -> Result<u64, CoordinatorError> {
        if self.primary_fail_stopped {
            return Err(CoordinatorError::PrimaryFailStop(
                "primary engine already fail-stopped on KV VA hole".into(),
            ));
        }
        let needed_slabs = {
            let slot = self
                .sidecars
                .get(&slot_id)
                .ok_or(CoordinatorError::UnknownSlot(slot_id))?;
            match &slot.state {
                SidecarSlotState::Cold => slot.spec.slot_bytes / self.driver.slab_bytes(),
                SidecarSlotState::Waking { generation, .. }
                | SidecarSlotState::Resident { generation, .. } => return Ok(*generation),
                SidecarSlotState::Faulted { reason, .. } => {
                    return Err(CoordinatorError::Wake(SidecarWakeError::Faulted {
                        slot_id,
                        reason: reason.clone(),
                    }));
                }
                SidecarSlotState::Quiescing { .. } | SidecarSlotState::Evicting { .. } => {
                    return Err(CoordinatorError::Wake(SidecarWakeError::Preempted {
                        slot_id,
                    }));
                }
            }
        };

        let min_free_pages =
            ((pool.capacity() as f64) * self.config.prefix_floor).ceil() as usize;
        let selected_pairs = self
            .slab_map
            .select_slabs_to_lend(needed_slabs, pool, min_free_pages)
            .ok_or(CoordinatorError::Wake(SidecarWakeError::InsufficientRoom {
                slot_id,
            }))?;
        let slab_ids: Vec<SlabId> = selected_pairs
            .iter()
            .map(|&(plane, slab)| SlabId {
                plane: plane as u32,
                slab: slab as u32,
            })
            .collect();

        self.in_flight_transitions += 1;
        let lend_res = self.driver.lend(
            slot_id,
            &slab_ids,
            &self.reclaim_fence_streams,
            self.zero_scrub_stream,
            self.flags,
        );
        self.in_flight_transitions -= 1;

        match lend_res {
            Ok(()) => {
                self.slab_map.commit_lend(slot_id, &selected_pairs, pool)?;
                let slot = self.sidecars.get_mut(&slot_id).unwrap();
                slot.residency_generation = slot.residency_generation.wrapping_add(1);
                let gen = slot.residency_generation;
                if let Err(err) = slot.gate.open_for_waking(gen) {
                    slot.gate.mark_faulted();
                    let reason = format!("LaunchGate::open_for_waking failed: {err}");
                    let _ = self.slab_map.quarantine_slabs(&selected_pairs, pool);
                    slot.state = SidecarSlotState::Faulted {
                        reason: reason.clone(),
                        quarantined_slabs: slab_ids,
                    };
                    return Err(CoordinatorError::Wake(SidecarWakeError::Faulted {
                        slot_id,
                        reason,
                    }));
                }
                slot.state = SidecarSlotState::Waking {
                    generation: gen,
                    started_at: now,
                    slabs: slab_ids,
                };
                Ok(gen)
            }
            Err(err) => {
                // Quarantine any slabs that failed rollback restore/scrub and fell back to DummyRo!
                let q_pairs: Vec<(usize, usize)> = err
                    .quarantined_slabs()
                    .iter()
                    .map(|s| (s.plane as usize, s.slab as usize))
                    .collect();
                if !q_pairs.is_empty() {
                    let _ = self.slab_map.quarantine_slabs(&q_pairs, pool);
                }
                if err.is_fail_stop() {
                    self.primary_fail_stopped = true;
                    return Err(CoordinatorError::PrimaryFailStop(err.to_string()));
                }
                let reason = err.to_string();
                let driver_slot_faulted = self.driver.is_slot_faulted(slot_id);
                if q_pairs.is_empty() && !driver_slot_faulted {
                    // Clean pre-op fence failure or clean rollback with zero quarantined slabs
                    // and an unfaulted driver slot: leave slot Cold and gate unfaulted so a
                    // subsequent wake can retry cleanly.
                    return Err(CoordinatorError::Wake(
                        SidecarWakeError::TransientLendFailed { slot_id, reason },
                    ));
                }
                let slot = self.sidecars.get_mut(&slot_id).unwrap();
                slot.residency_generation = slot.residency_generation.wrapping_add(1);
                slot.gate.mark_faulted();
                slot.state = SidecarSlotState::Faulted {
                    reason: reason.clone(),
                    quarantined_slabs: err.quarantined_slabs().to_vec(),
                };
                Err(CoordinatorError::Wake(SidecarWakeError::Faulted {
                    slot_id,
                    reason,
                }))
            }
        }
    }

    /// Handle an upload + `reinit_persistent_state()` completion message on the primary scheduler
    /// thread. Rejects stale generations cleanly (`StaleIgnored`) without mutating live state!
    pub fn complete_wake(
        &mut self,
        slot_id: u32,
        generation: u64,
        outcome: Result<(), String>,
        pool: &mut RefPagePool,
        now: Instant,
    ) -> Result<WakeCompletionDisposition, CoordinatorError> {
        let (expected_gen, slabs_if_matching) = {
            let slot = self
                .sidecars
                .get(&slot_id)
                .ok_or(CoordinatorError::UnknownSlot(slot_id))?;
            let matching = match &slot.state {
                SidecarSlotState::Waking {
                    generation: g,
                    slabs,
                    ..
                } if *g == generation && slot.residency_generation == generation => {
                    Some(slabs.clone())
                }
                _ => None,
            };
            (slot.residency_generation, matching)
        };

        let Some(slabs) = slabs_if_matching else {
            return Ok(WakeCompletionDisposition::StaleIgnored {
                expected: expected_gen,
                got: generation,
            });
        };

        match outcome {
            Ok(()) => {
                let slot = self.sidecars.get_mut(&slot_id).unwrap();
                if slot.gate.promote_to_resident(generation).is_err() {
                    return Ok(WakeCompletionDisposition::StaleIgnored {
                        expected: slot.residency_generation,
                        got: generation,
                    });
                }
                let last_active_at = slot.last_active_at.map_or(now, |t| t.max(now));
                slot.last_active_at = Some(last_active_at);
                slot.state = SidecarSlotState::Resident {
                    generation,
                    resident_since: now,
                    last_active_at,
                    active_requests: slot.active_requests,
                    slabs,
                };
                Ok(WakeCompletionDisposition::PromotedResident { generation })
            }
            Err(reason) => {
                match self.evict_sidecar(slot_id, pool, true, now)? {
                    EvictOutcome::Reclaimed { .. } => {
                        Ok(WakeCompletionDisposition::UploadFailedReclaimed { reason })
                    }
                    EvictOutcome::FaultedAndQuarantined { reason: q_reason, .. } => {
                        Ok(WakeCompletionDisposition::UploadFailedQuarantined {
                            reason: format!("{reason}; {q_reason}"),
                        })
                    }
                    _ => Ok(WakeCompletionDisposition::UploadFailedReclaimed { reason }),
                }
            }
        }
    }

    /// Evict a `Waking` or `Resident` sidecar slot, reclaiming its slabs back to primary KV
    /// (with synchronized zero-scrub) OR faulting & quarantining its slabs with 0 unmaps if
    /// `LaunchGate::close_and_drain` or bounded stream fence times out.
    ///
    /// Monotonically bumps `residency_generation` on interrupted `Waking -> Evicting` AND on
    /// every eviction (including idle/LRU).
    pub fn evict_sidecar(
        &mut self,
        slot_id: u32,
        pool: &mut RefPagePool,
        urgent: bool,
        now: Instant,
    ) -> Result<EvictOutcome, CoordinatorError> {
        if self.primary_fail_stopped {
            return Err(CoordinatorError::PrimaryFailStop(
                "primary engine already fail-stopped on KV VA hole".into(),
            ));
        }

        let (slabs, prev_gen, gate) = {
            let slot = self
                .sidecars
                .get_mut(&slot_id)
                .ok_or(CoordinatorError::UnknownSlot(slot_id))?;
            match &slot.state {
                SidecarSlotState::Cold => return Ok(EvictOutcome::AlreadyCold),
                SidecarSlotState::Faulted { .. } => return Ok(EvictOutcome::AlreadyFaulted),
                SidecarSlotState::Resident {
                    generation,
                    resident_since,
                    slabs,
                    ..
                } => {
                    let min_dwell = Duration::from_millis(self.config.min_dwell_ms);
                    if !urgent && now.saturating_duration_since(*resident_since) < min_dwell {
                        return Ok(EvictOutcome::ProtectedByMinDwell);
                    }
                    let gen = *generation;
                    let s = slabs.clone();
                    slot.state = SidecarSlotState::Quiescing {
                        generation: gen,
                        slabs: s.clone(),
                    };
                    (s, gen, Arc::clone(&slot.gate))
                }
                SidecarSlotState::Waking {
                    generation, slabs, ..
                } => {
                    let gen = *generation;
                    let s = slabs.clone();
                    slot.state = SidecarSlotState::Evicting {
                        generation: gen,
                        slabs: s.clone(),
                    };
                    (s, gen, Arc::clone(&slot.gate))
                }
                SidecarSlotState::Quiescing { generation, slabs }
                | SidecarSlotState::Evicting { generation, slabs } => {
                    (slabs.clone(), *generation, Arc::clone(&slot.gate))
                }
            }
        };

        self.in_flight_transitions += 1;
        let gate_res = gate.close_and_drain(self.gate_drain_timeout);
        let result = self.finish_evict_after_gate_closed(
            slot_id,
            &slabs,
            prev_gen,
            &gate,
            gate_res,
            pool,
        );
        self.in_flight_transitions -= 1;
        result
    }

    /// Attempt to evict a `Resident` slot ONLY if it is still truly idle (`live active == 0`).
    ///
    /// Acquires the slot's `admission_lock` (if attached), revalidates live `active_requests`
    /// (`Ordering::SeqCst`), and closes `LaunchGate` while still holding `admission_lock` so no
    /// concurrent `begin_request()` can slip into `prev_gen`. If a request entered between
    /// coordinator polls and candidate selection, syncs cached `active_requests`, releases
    /// `admission_lock`, and returns `Ok(None)` WITHOUT touching `LaunchGate` or cancelling the
    /// active request.
    fn try_evict_idle_sidecar(
        &mut self,
        slot_id: u32,
        pool: &mut RefPagePool,
        urgent: bool,
        now: Instant,
    ) -> Result<Option<EvictOutcome>, CoordinatorError> {
        if self.primary_fail_stopped {
            return Err(CoordinatorError::PrimaryFailStop(
                "primary engine already fail-stopped on KV VA hole".into(),
            ));
        }

        let (slabs, prev_gen, gate, live_activity) = {
            let slot = self
                .sidecars
                .get(&slot_id)
                .ok_or(CoordinatorError::UnknownSlot(slot_id))?;
            match &slot.state {
                SidecarSlotState::Resident {
                    generation,
                    resident_since,
                    slabs,
                    ..
                } => {
                    let min_dwell = Duration::from_millis(self.config.min_dwell_ms);
                    if !urgent && now.saturating_duration_since(*resident_since) < min_dwell {
                        return Ok(Some(EvictOutcome::ProtectedByMinDwell));
                    }
                    (
                        slabs.clone(),
                        *generation,
                        Arc::clone(&slot.gate),
                        slot.live_activity.clone(),
                    )
                }
                _ => return Ok(None),
            }
        };

        let admit_guard = live_activity
            .as_ref()
            .map(|la| la.admission_lock.lock().unwrap_or_else(|e| e.into_inner()));
        let live_active = live_activity
            .as_ref()
            .map(|la| la.active_requests.load(Ordering::SeqCst))
            .unwrap_or_else(|| self.sidecars.get(&slot_id).map_or(0, |s| s.active_requests));
        if live_active > 0 {
            drop(admit_guard);
            let _ = self.set_active_requests(slot_id, live_active, now);
            return Ok(None);
        }

        // Still holding `admit_guard`: mark `Quiescing` and close `LaunchGate` atomically
        // against `begin_request()`, then drop `admit_guard` immediately BEFORE stream fence
        // and VMM reclaim!
        if let Some(slot) = self.sidecars.get_mut(&slot_id) {
            slot.state = SidecarSlotState::Quiescing {
                generation: prev_gen,
                slabs: slabs.clone(),
            };
        }
        self.in_flight_transitions += 1;
        let gate_res = gate.close_and_drain(self.gate_drain_timeout);
        drop(admit_guard);
        let result = self.finish_evict_after_gate_closed(
            slot_id,
            &slabs,
            prev_gen,
            &gate,
            gate_res,
            pool,
        );
        self.in_flight_transitions -= 1;
        result.map(Some)
    }

    fn finish_evict_after_gate_closed(
        &mut self,
        slot_id: u32,
        slabs: &[SlabId],
        prev_gen: u64,
        gate: &Arc<LaunchGate>,
        gate_res: Result<u64, LaunchGateError>,
        pool: &mut RefPagePool,
    ) -> Result<EvictOutcome, CoordinatorError> {
        let pairs: Vec<(usize, usize)> = slabs
            .iter()
            .map(|s| (s.plane as usize, s.slab as usize))
            .collect();

        // 1. Inspect LaunchGate drain result (NEVER fence while active > 0!).
        let next_gen = match gate_res {
            Ok(g) => g.max(prev_gen.wrapping_add(1)),
            Err(LaunchGateError::DrainTimeout { active, .. }) => {
                let reason = format!(
                    "LaunchGate drain timed out with {active} active launch guard(s); unmapped NOTHING and quarantined slabs"
                );
                let new_gen = self.quarantine_slot_locked(slot_id, slabs, &pairs, pool, reason.clone());
                return Ok(EvictOutcome::FaultedAndQuarantined {
                    new_generation: new_gen,
                    reason,
                    quarantined_slabs: slabs.len(),
                });
            }
            Err(err) => {
                let reason = format!("LaunchGate drain failed: {err}");
                let new_gen = self.quarantine_slot_locked(slot_id, slabs, &pairs, pool, reason.clone());
                return Ok(EvictOutcome::FaultedAndQuarantined {
                    new_generation: new_gen,
                    reason,
                    quarantined_slabs: slabs.len(),
                });
            }
        };

        // Immediately bump residency_generation on interrupted Waking -> Evicting AND every eviction!
        {
            let slot = self.sidecars.get_mut(&slot_id).unwrap();
            slot.residency_generation = slot.residency_generation.max(next_gen);
            slot.state = SidecarSlotState::Evicting {
                generation: slot.residency_generation,
                slabs: slabs.to_vec(),
            };
        }

        // 2. Bounded stream fence on sidecar compute + H2D streams (NEVER unmap if fence times out!).
        match self.fence.fence_sidecar(slot_id, self.stream_fence_timeout) {
            BoundedFenceResult::Completed => {}
            BoundedFenceResult::TimedOut => {
                gate.mark_faulted();
                let reason = format!(
                    "bounded sidecar stream fence timed out after {} ms; unmapped NOTHING and quarantined slabs",
                    self.stream_fence_timeout.as_millis()
                );
                let new_gen = self.quarantine_slot_locked(slot_id, slabs, &pairs, pool, reason.clone());
                return Ok(EvictOutcome::FaultedAndQuarantined {
                    new_generation: new_gen,
                    reason,
                    quarantined_slabs: slabs.len(),
                });
            }
            BoundedFenceResult::Error(msg) => {
                gate.mark_faulted();
                let reason = format!(
                    "bounded sidecar stream fence failed ({msg}); unmapped NOTHING and quarantined slabs"
                );
                let new_gen = self.quarantine_slot_locked(slot_id, slabs, &pairs, pool, reason.clone());
                return Ok(EvictOutcome::FaultedAndQuarantined {
                    new_generation: new_gen,
                    reason,
                    quarantined_slabs: slabs.len(),
                });
            }
        }

        // 3. Reclaim slabs via VMM driver (unmap sidecar -> unmap dummy -> map KV -> zero-scrub + sync!).
        match self.driver.reclaim(
            slot_id,
            &self.reclaim_fence_streams,
            self.zero_scrub_stream,
            self.flags,
        ) {
            Ok(()) => {
                // Zero-scrub sync has COMPLETED -> now safe to republish pages to RefPagePool!
                let republished = self.slab_map.commit_reclaim(slot_id, &pairs, pool)?;
                let slot = self.sidecars.get_mut(&slot_id).unwrap();
                let new_generation = slot.residency_generation;
                slot.state = SidecarSlotState::Cold;
                Ok(EvictOutcome::Reclaimed {
                    new_generation,
                    republished_pages: republished.len(),
                })
            }
            Err(err) => {
                gate.mark_faulted();
                let reason = err.to_string();
                let new_gen = self.quarantine_slot_locked(slot_id, slabs, &pairs, pool, reason.clone());
                if err.is_fail_stop() {
                    self.primary_fail_stopped = true;
                    return Err(CoordinatorError::PrimaryFailStop(reason));
                }
                Ok(EvictOutcome::FaultedAndQuarantined {
                    new_generation: new_gen,
                    reason,
                    quarantined_slabs: slabs.len(),
                })
            }
        }
    }

    fn quarantine_slot_locked(
        &mut self,
        slot_id: u32,
        slabs: &[SlabId],
        pairs: &[(usize, usize)],
        pool: &mut RefPagePool,
        reason: String,
    ) -> u64 {
        let _ = self.slab_map.quarantine_slabs(pairs, pool);
        let slot = self.sidecars.get_mut(&slot_id).unwrap();
        slot.residency_generation = slot.residency_generation.wrapping_add(1);
        let new_gen = slot.residency_generation;
        slot.state = SidecarSlotState::Faulted {
            reason,
            quarantined_slabs: slabs.to_vec(),
        };
        new_gen
    }

    /// Permanently quarantine a sidecar slot whose worker thread failed to join during bounded
    /// shutdown (unmapping NOTHING live under the wedged thread!).
    pub fn quarantine_unjoined_sidecar(
        &mut self,
        slot_id: u32,
        pool: &mut RefPagePool,
        reason: String,
    ) -> usize {
        let slabs = match self.sidecars.get(&slot_id) {
            Some(slot) => match &slot.state {
                SidecarSlotState::Waking { slabs, .. }
                | SidecarSlotState::Resident { slabs, .. }
                | SidecarSlotState::Quiescing { slabs, .. }
                | SidecarSlotState::Evicting { slabs, .. } => slabs.clone(),
                SidecarSlotState::Cold | SidecarSlotState::Faulted { .. } => return 0,
            },
            None => return 0,
        };
        if let Some(slot) = self.sidecars.get(&slot_id) {
            slot.gate.mark_faulted();
        }
        let pairs: Vec<(usize, usize)> = slabs
            .iter()
            .map(|s| (s.plane as usize, s.slab as usize))
            .collect();
        self.quarantine_slot_locked(slot_id, &slabs, &pairs, pool, reason);
        slabs.len()
    }

    /// Proactively evict idle `Resident` sidecars past `ELASTIC_VMM_IDLE_EVICT_MS`, bumping
    /// `residency_generation` on every eviction.
    pub fn poll_idle_evicts(
        &mut self,
        pool: &mut RefPagePool,
        now: Instant,
    ) -> Result<Vec<(u32, EvictOutcome)>, CoordinatorError> {
        if self.config.idle_evict_ms == 0 {
            return Ok(Vec::new());
        }
        let idle_limit = Duration::from_millis(self.config.idle_evict_ms);
        let candidates: Vec<(u32, Instant)> = self
            .sidecars
            .iter()
            .filter_map(|(&id, slot)| match &slot.state {
                SidecarSlotState::Resident {
                    active_requests: 0,
                    last_active_at,
                    ..
                } if now.saturating_duration_since(*last_active_at) >= idle_limit => {
                    Some((id, *last_active_at))
                }
                _ => None,
            })
            .collect();
        let mut sorted = candidates;
        sorted.sort_by_key(|&(_, last_active)| last_active);

        let mut outcomes = Vec::new();
        for (slot_id, _) in sorted {
            if let Some(outcome) = self.try_evict_idle_sidecar(slot_id, pool, false, now)? {
                outcomes.push((slot_id, outcome));
            }
        }
        Ok(outcomes)
    }

    /// Evict ONE eligible co-resident sidecar (`other != requester_slot_id`) to free slabs
    /// for a waking `requester_slot_id`, enforcing RFC §3 strict priority arbitration without
    /// deadlocking (`VoiceRealtime` ASR/TTS > `ActiveLlm` LFM3 > `Resident` warm LRU):
    /// 1. Idle `Resident` victims past `min_dwell_ms` (lower priority first, then oldest LRU).
    /// 2. Idle `Resident` victims with strictly lower priority (`other < requester`) even inside
    ///    `min_dwell_ms` (e.g. `ASR`/`TTS` waking evicts idle `LFM3` immediately).
    /// 3. Active or `Waking` victims with strictly lower priority (`other < requester`, e.g.
    ///    `VoiceRealtime` ASR/TTS preempting active `ActiveLlm` LFM3).
    /// 4. Idle `Resident` victims with equal priority (`other == requester`, e.g. `ASR -> TTS`
    ///    conversational turn-taking on tight pools) even inside `min_dwell_ms`; active
    ///    equal-priority voice sidecars are NEVER preempted.
    ///
    /// Every idle-only tier (1, 2, and 4) atomically revalidates live `active_requests == 0`
    /// under the candidate's `admission_lock` BEFORE closing `LaunchGate`; a candidate that
    /// became active between sampling and victim selection is skipped without cancellation.
    ///
    /// Returns `Ok(Some((victim_slot_id, was_active, outcome)))` when a victim was evicted, or
    /// `Ok(None)` when no eligible victim exists.
    pub fn evict_one_sidecar_for_wake(
        &mut self,
        requester_slot_id: u32,
        pool: &mut RefPagePool,
        now: Instant,
    ) -> Result<Option<(u32, bool, EvictOutcome)>, CoordinatorError> {
        let requester_prio = self
            .sidecars
            .get(&requester_slot_id)
            .ok_or(CoordinatorError::UnknownSlot(requester_slot_id))?
            .spec
            .priority;
        let min_dwell = Duration::from_millis(self.config.min_dwell_ms);

        // Tier 1: idle Resident past min_dwell_ms (lower priority first, then oldest LRU).
        let mut tier1: Vec<(SidecarPriority, Instant, u32)> = self
            .sidecars
            .iter()
            .filter(|&(&id, _)| id != requester_slot_id)
            .filter_map(|(&id, slot)| match &slot.state {
                SidecarSlotState::Resident {
                    active_requests: 0,
                    resident_since,
                    last_active_at,
                    ..
                } if now.saturating_duration_since(*resident_since) >= min_dwell => {
                    Some((slot.spec.priority, *last_active_at, id))
                }
                _ => None,
            })
            .collect();
        tier1.sort();
        for (_, _, victim_id) in tier1 {
            if let Some(outcome) = self.try_evict_idle_sidecar(victim_id, pool, true, now)? {
                return Ok(Some((victim_id, false, outcome)));
            }
        }

        // Tier 2: idle Resident with strictly lower priority (even inside min_dwell_ms).
        let mut tier2: Vec<(SidecarPriority, Instant, u32)> = self
            .sidecars
            .iter()
            .filter(|&(&id, slot)| id != requester_slot_id && slot.spec.priority < requester_prio)
            .filter_map(|(&id, slot)| match &slot.state {
                SidecarSlotState::Resident {
                    active_requests: 0,
                    last_active_at,
                    ..
                } => Some((slot.spec.priority, *last_active_at, id)),
                _ => None,
            })
            .collect();
        tier2.sort();
        for (_, _, victim_id) in tier2 {
            if let Some(outcome) = self.try_evict_idle_sidecar(victim_id, pool, true, now)? {
                return Ok(Some((victim_id, false, outcome)));
            }
        }

        // Tier 3: active or Waking victim with strictly lower priority (VoiceRealtime > ActiveLlm).
        let tier3 = self
            .sidecars
            .iter()
            .filter(|&(&id, slot)| id != requester_slot_id && slot.spec.priority < requester_prio)
            .filter_map(|(&id, slot)| match &slot.state {
                SidecarSlotState::Waking { .. } => Some((slot.spec.priority, 0u8, id)),
                SidecarSlotState::Resident { .. }
                | SidecarSlotState::Quiescing { .. }
                | SidecarSlotState::Evicting { .. } => Some((slot.spec.priority, 1u8, id)),
                SidecarSlotState::Cold | SidecarSlotState::Faulted { .. } => None,
            })
            .min();
        if let Some((_, _, victim_id)) = tier3 {
            let outcome = self.evict_sidecar(victim_id, pool, true, now)?;
            return Ok(Some((victim_id, true, outcome)));
        }

        // Tier 4: idle Resident with equal priority (e.g. ASR -> TTS voice handoff on tight pool);
        // active equal-priority sidecars are NEVER preempted (live activity rechecked under lock).
        let mut tier4: Vec<(Instant, u32)> = self
            .sidecars
            .iter()
            .filter(|&(&id, slot)| id != requester_slot_id && slot.spec.priority == requester_prio)
            .filter_map(|(&id, slot)| match &slot.state {
                SidecarSlotState::Resident {
                    active_requests: 0,
                    last_active_at,
                    ..
                } => Some((*last_active_at, id)),
                _ => None,
            })
            .collect();
        tier4.sort();
        for (_, victim_id) in tier4 {
            if let Some(outcome) = self.try_evict_idle_sidecar(victim_id, pool, true, now)? {
                return Ok(Some((victim_id, false, outcome)));
            }
        }

        Ok(None)
    }

    /// Build exact live [`SidecarOwnerAccounting`] for `slot_id` across `Cold`, `Waking`,
    /// `Resident`, `Quiescing`, `Evicting`, and `Faulted/Quarantined` states.
    pub fn sidecar_accounting(&self, slot_id: u32) -> Result<SidecarOwnerAccounting, CoordinatorError> {
        let slot = self
            .sidecars
            .get(&slot_id)
            .ok_or(CoordinatorError::UnknownSlot(slot_id))?;
        let slack = slot.spec.slab_rounding_slack_bytes()?;
        let dummy_bytes = self.driver.slab_bytes() as u64;
        let (bw, bkv, bws, bslack, qbytes) = match &slot.state {
            SidecarSlotState::Cold => (0, 0, 0, 0, 0),
            SidecarSlotState::Waking { .. }
            | SidecarSlotState::Resident { .. }
            | SidecarSlotState::Quiescing { .. }
            | SidecarSlotState::Evicting { .. } => (
                slot.spec.active_weights_bytes,
                slot.spec.active_kv_bytes,
                slot.spec.active_workspace_bytes,
                slack,
                0,
            ),
            SidecarSlotState::Faulted {
                quarantined_slabs, ..
            } => (
                0,
                0,
                0,
                0,
                (quarantined_slabs.len() as u64) * (self.driver.slab_bytes() as u64),
            ),
        };
        Ok(SidecarOwnerAccounting {
            sidecar: slot.spec.sidecar_id.clone(),
            device: self.driver.device_id(),
            weights_bytes: 0,
            kv_bytes: 0,
            workspace_bytes: 0,
            graphs_bytes: slot.spec.graphs_bytes,
            graphs_resident_bytes: slot.spec.graphs_resident_bytes,
            graph_namespace: slot.spec.graph_namespace.clone(),
            other_bytes: 0,
            pool_tokens: slot.spec.pool_tokens,
            served_context: slot.spec.served_context,
            elastic_vmm: true,
            borrowed_weights_bytes: bw,
            borrowed_kv_bytes: bkv,
            borrowed_workspace_bytes: bws,
            slab_rounding_slack_bytes: bslack,
            quarantined_slab_bytes: qbytes,
            static_graph_and_const_bytes: slot.spec.static_graph_and_const_bytes,
            dummy_zero_slab_bytes: dummy_bytes,
            host_weights_mirror_bytes: slot.spec.host_weights_mirror_bytes,
            pre_primary_baseline_bytes: 0,
            pre_primary_cublas_initialized: false,
        })
    }

    fn reclaim_idle_residents(
        &mut self,
        pool: &mut RefPagePool,
        need: Need,
    ) -> Result<usize, PrefixError> {
        let now = Instant::now();
        let mut victims: Vec<(Instant, SidecarPriority, u32)> = self
            .sidecars
            .iter()
            .filter_map(|(&id, slot)| match &slot.state {
                SidecarSlotState::Resident {
                    active_requests: 0,
                    last_active_at,
                    ..
                } => Some((*last_active_at, slot.spec.priority, id)),
                _ => None,
            })
            .collect();
        // Evict LRU idle sidecars first (breaking ties by lower priority).
        victims.sort_by_key(|&(last_active, prio, id)| (last_active, prio, id));

        let mut reclaimed_total = 0usize;
        for (_, _, slot_id) in victims {
            if pool.fits(need) {
                break;
            }
            match self.try_evict_idle_sidecar(slot_id, pool, true, now) {
                Ok(Some(EvictOutcome::Reclaimed {
                    republished_pages, ..
                })) => reclaimed_total += republished_pages,
                Ok(_) => {}
                Err(CoordinatorError::PrimaryFailStop(msg)) => {
                    return Err(PrefixError::ElasticVmmFailStop(msg));
                }
                Err(err) => return Err(PrefixError::ElasticVmm(err.to_string())),
            }
        }
        Ok(reclaimed_total)
    }

    fn reclaim_active_or_waking(
        &mut self,
        pool: &mut RefPagePool,
        need: Need,
    ) -> Result<usize, PrefixError> {
        let now = Instant::now();
        let mut victims: Vec<(SidecarPriority, u8, u32)> = self
            .sidecars
            .iter()
            .filter_map(|(&id, slot)| match &slot.state {
                SidecarSlotState::Waking { .. } => Some((slot.spec.priority, 0, id)),
                SidecarSlotState::Resident { .. }
                | SidecarSlotState::Quiescing { .. }
                | SidecarSlotState::Evicting { .. } => Some((slot.spec.priority, 1, id)),
                SidecarSlotState::Cold | SidecarSlotState::Faulted { .. } => None,
            })
            .collect();
        // Lowest priority first (`ActiveLlm` before `VoiceRealtime`), waking before resident on tie.
        victims.sort_by_key(|&(prio, phase_rank, id)| (prio, phase_rank, id));

        let mut reclaimed_total = 0usize;
        for (_, _, slot_id) in victims {
            if pool.fits(need) {
                break;
            }
            match self.evict_sidecar(slot_id, pool, true, now) {
                Ok(EvictOutcome::Reclaimed {
                    republished_pages, ..
                }) => reclaimed_total += republished_pages,
                Ok(_) => {}
                Err(CoordinatorError::PrimaryFailStop(msg)) => {
                    return Err(PrefixError::ElasticVmmFailStop(msg));
                }
                Err(err) => return Err(PrefixError::ElasticVmm(err.to_string())),
            }
        }
        Ok(reclaimed_total)
    }
}

impl<D: ElasticVmmDriver, F: SidecarStreamFence> SlabReclaimer for ElasticVmmCoordinator<D, F> {
    fn reclaim_for(&mut self, pool: &mut RefPagePool, need: Need) -> Result<usize, PrefixError> {
        let mut total = self.reclaim_idle_residents(pool, need)?;
        if !pool.fits(need) {
            total += self.reclaim_active_or_waking(pool, need)?;
        }
        Ok(total)
    }

    fn reclaim_idle_for(
        &mut self,
        pool: &mut RefPagePool,
        need: Need,
    ) -> Result<usize, PrefixError> {
        self.reclaim_idle_residents(pool, need)
    }

    fn reclaim_active_for(
        &mut self,
        pool: &mut RefPagePool,
        need: Need,
    ) -> Result<usize, PrefixError> {
        self.reclaim_active_or_waking(pool, need)
    }

    fn lent_reclaimable_halves(&self) -> [usize; 2] {
        self.slab_map.lent_reclaimable_halves()
    }

    fn quarantined_pages_halves(&self) -> [usize; 2] {
        self.slab_map.quarantined_pages_halves()
    }

    fn transition_in_flight(&self) -> bool {
        self.in_flight_transitions > 0
    }
}

/// Quick helper to verify whether a sidecar slot's gate is currently faulted.
pub fn gate_is_faulted(gate: &LaunchGate) -> bool {
    gate.phase() == GatePhase::Faulted
}
