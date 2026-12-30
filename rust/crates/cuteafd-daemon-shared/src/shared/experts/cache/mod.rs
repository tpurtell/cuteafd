//! Shared `#1520` Step 3 online step-boundary lossless expert cache subsystem.
//!
//! Coordinates:
//! - [`route_observer::WaveRouteObserver`]: lock-free distinct-expert & hot/cold telemetry recorded
//!   on the Spark exchange worker thread after RDMA dispatch.
//! - [`policy::AdaptivePerLayerPolicy`]: proven Arm 3 adaptive per-layer hot-expert controller
//!   (dual-timescale EWMA, hysteresis, hold age, `SLOT_ABI_VERSION = 1` `<= 511` cap, planar pool
//!   matching, deterministic tie-breaking).
//! - [`epoch::ReaderEpochTracker`], [`epoch::StagingAllocator`], [`epoch::MasterResidentTable`]:
//!   epoch-fenced slot retirement (`None` idle lanes, zero `stream.drain()` stalls), `#1518` seam
//!   safety (`Failed(Link)` != transport down, `Cancelling` never reused until terminal, permanent
//!   quarantine on unproven drain), and complete-layer table synchronization.
//! - [`fitq2_repack::Fitq2RepackPlan`]: zero-custom-kernel async DMA `TP-Spark -> TP-RTX` repack.

pub mod driver;
pub mod epoch;
pub mod fitq2_repack;
mod partial;
mod prefill_share;
pub mod policy;
pub mod route_observer;
pub mod trace;

pub use driver::{ExpertMapState, OnlineStepDriver};
pub use epoch::{
    LayerResidentState, MapPinId, MasterLayerInit, MasterResidentTable, PromotionId,
    ReaderEpochTracker, RetiringBundle, SlotBundle, StagingAllocator, StagingSlotState, SwapEpoch,
};
pub use cuteafd_core::expert_cache::SparkPoolMode;
pub use fitq2_repack::{
    build_fitq2_spark_export_spec, fitq2_card_pull_bytes, fitq2_overlapping_spark_ranks,
    fitq2_overlapping_spark_tp_ranks, fitq2_residency_hidden, fitq2_spark_share_bytes,
    fitq2_spark_share_bytes_for_local_width, fitq2_spark_share_bytes_for_rank,
    fitq2_total_pull_bytes, Fitq2BufferExtent, Fitq2ExpertExportSpec, Fitq2LayerDeviceTarget,
    Fitq2RepackPlan, Fitq2SparkLayerExportSpec, Fitq2TargetBuffer, Fitq2TargetGeometry,
    RepackCopyOp,
};
pub(crate) use fitq2_repack::spark_export_layer_for_exl3;
pub use partial::PartialExpertCache;
pub use prefill_share::PrefillShare;
pub use policy::{
    AdaptivePerLayerPolicy, ExpertCodePair, LayerPolicySpec, OnlinePolicyConfig, SwapDecision, SwapValue,
};
pub use route_observer::{RouteDeltaBatch, WaveRouteObserver};

use crate::shared::experts::pull::{now_ns, ExpertKey, Failure, PullError, Share, State, Ticket};
use crate::shared::experts::pull_transport::{AreaLease, PullTransport};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary};
use std::collections::{BTreeMap, VecDeque};
use std::ffi::c_void;
use std::sync::Arc;

/// Default timeout before an unresolved `State::Cancelling` staging slot is permanently
/// quarantined (`5.5 s`, safely above `#1518`'s `LINK_DEADLINE_NS = 5.0 s`).
pub const DEFAULT_CANCELLING_QUARANTINE_NS: u64 = 5_500_000_000;

/// Completed async GPU repack awaiting atomic map publication at the next unpinned round
/// boundary (`#1520` Step 4 Option C3).
///
/// The `#1518` pull staging slot has ALREADY been released back to `Free` once GPU repack fenced
/// complete so background pulls continue without stalling, while `dst_bundle` stays reserved and
/// unreferenced until [`OnlineSwapCoordinator::commit_ready_swaps`] publishes it atomically.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReadySwapCommit {
    pub promotion_id: PromotionId,
    pub layer_id: usize,
    pub promote_expert: usize,
    pub evict_expert: usize,
    pub dst_bundle: SlotBundle,
    pub completed_ns: u64,
}

/// Structured telemetry exported by [`OnlineSwapCoordinator`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OnlineCacheTelemetry {
    pub swaps_requested: u64,
    pub swaps_committed: u64,
    pub swaps_deferred_by_pin: u64,
    pub pinned_rounds_started: u64,
    pub pinned_rounds_released: u64,
    pub pull_failed_link: u64,
    pub pull_failed_starved: u64,
    pub pull_failed_stalled: u64,
    pub pull_failed_mismatch: u64,
    pub pull_cancelled: u64,
    pub cancelling_observed: u64,
    pub cancelling_resolved: u64,
    pub slots_quarantined: u64,
    pub transport_down_events: u64,
    pub k_stage_stalls: u64,
    pub repacks_started: u64,
    pub repacks_aborted: u64,
    pub hot_routes: u64,
    pub cold_routes: u64,
    pub observed_waves: u64,
    /// Swaps whose worth is known, and the waves their promoted and evicted experts appeared in since.
    pub swaps_matured: u64,
    pub swap_hits_gained: u64,
    pub swap_hits_lost: u64,
    pub step_boundary_stalls: u64,
    pub current_epoch: u64,
    pub active_staging_slots: usize,
    pub quarantined_staging_slots: usize,
    pub retiring_bundles: usize,
    pub ready_commits_pending: usize,
    pub active_map_pins: usize,
    pub transport_down: bool,
}

impl OnlineCacheTelemetry {
    pub fn hit_rate(&self) -> f64 {
        let total = self.hot_routes + self.cold_routes;
        if total == 0 {
            0.0
        } else {
            self.hot_routes as f64 / total as f64
        }
    }
}

/// Summary returned by one step-boundary [`OnlineSwapCoordinator::tick`] or
/// [`OnlineSwapCoordinator::pump_transfers`] call.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TickSummary {
    pub steps_retired: usize,
    pub bundles_reclaimed: usize,
    pub swaps_committed: usize,
    pub swaps_deferred: usize,
    pub swaps_requested: usize,
    pub slots_quarantined: usize,
    pub ready_commits_pending: usize,
    pub map_pinned: bool,
    pub epoch: SwapEpoch,
    pub transport_down: bool,
}

/// Abstract `#1518` expert pull seam allowing production [`PullTransport`] and deterministic
/// pure-CPU fault-injecting mock transports to share the exact same coordinator state machine.
pub trait ExpertPullClient {
    fn spark_world(&self) -> usize;
    fn shares(&self, key: ExpertKey) -> Result<Vec<Share>, PullError>;
    fn request(&self, key: ExpertKey, offset: u64) -> Result<Ticket, PullError>;
    fn state(&self, ticket: Ticket) -> State;
    fn cancel(&self, ticket: Ticket);
    fn close(&self, ticket: Ticket);
    /// When an ended ticket got there, for the trace (0: not known).
    fn ended_ns(&self, _ticket: Ticket) -> u64 { 0 }
}

/// Production [`ExpertPullClient`] backed by `#1518`'s [`PullTransport`] on card `card`.
pub struct PullTransportClient<'a> {
    transport: PullTransport<'a>,
    card: u8,
    spark_world: usize,
    /// Keeps the card's area lease alive alongside the transport.
    area: AreaLease<'a>,
}

impl<'a> PullTransportClient<'a> {
    pub fn new(transport: PullTransport<'a>, card: u8, spark_world: usize) -> Result<Self> {
        ensure!(spark_world > 0, "PullTransportClient requires spark_world > 0");
        let area = transport
            .area(card)
            .map_err(|e| anyhow::anyhow!("acquiring pull area lease for card {card}: {e}"))?;
        Ok(Self {
            transport,
            card,
            spark_world,
            area,
        })
    }

    pub fn area_lease(&self) -> AreaLease<'a> {
        self.area.clone()
    }

    pub fn transport(&self) -> &PullTransport<'a> {
        &self.transport
    }
}

impl ExpertPullClient for PullTransportClient<'_> {
    fn spark_world(&self) -> usize {
        self.spark_world
    }

    fn shares(&self, key: ExpertKey) -> Result<Vec<Share>, PullError> {
        self.transport.shares(key).map(|s| s.to_vec())
    }

    fn request(&self, key: ExpertKey, offset: u64) -> Result<Ticket, PullError> {
        self.transport.request(key, self.card, offset)
    }

    fn state(&self, ticket: Ticket) -> State {
        self.transport.state(ticket)
    }

    fn cancel(&self, ticket: Ticket) {
        self.transport.cancel(ticket);
    }

    fn close(&self, ticket: Ticket) {
        self.transport.close(ticket);
    }

    fn ended_ns(&self, ticket: Ticket) -> u64 {
        self.transport.ended_ns(ticket)
    }
}

/// Typed start failure distinguishing a validation error BEFORE any GPU copy was enqueued (safe
/// to release staging slot & destination bundle) from a failure AFTER a copy may be in flight
/// (MUST quarantine slot & destination bundle until drain proof!).
#[derive(Debug)]
pub enum RepackStartError {
    PreEnqueue(anyhow::Error),
    PostEnqueue(anyhow::Error),
}

/// Abstract asynchronous GPU repack backend (hardware DMA in production; deterministic mock in
/// pure-CPU tests).
pub trait RepackExecutor {
    /// Start asynchronous repack copies for `plan` from staging `slot` at byte `slot_offset`.
    /// Returns a fence identifier polled via non-blocking [`Self::poll_repack`].
    fn start_repack(
        &mut self,
        slot: usize,
        slot_offset: u64,
        plan: &Fitq2RepackPlan,
    ) -> std::result::Result<u64, RepackStartError>;

    /// Non-blocking completion query for `fence_id`. Never synchronizes or blocks!
    fn poll_repack(&mut self, fence_id: u64) -> Result<bool>;

    /// Card time of the finished repack that used `slot`; `None` without the trace.
    fn repack_us(&self, _slot: usize) -> Option<f64> { None }

    /// Fallback stream drain attempted ONLY when an `AbortingRepack` event query fails.
    /// Returning `Err` forces permanent quarantine of the staging slot and destination bundle.
    fn drain_repack_fallback(&mut self, fence_id: u64) -> Result<()>;
}

/// Type-erased marker for owning destination weight-arena / lane handles retained across async
/// GPU repack copies (supports non-`'static` handles such as `Rc<LocalLane<'a>>`).
pub trait RepackDestOwner {}
impl<T: ?Sized> RepackDestOwner for T {}

/// Retains BOTH the source `#1518` pull `AreaLease` and the owning GPU destination weight-arena
/// handles (e.g. `Rc<LocalLane<'a>>`) across async repack copies. On drop, releases both ONLY when
/// repack stream quiescence is proven (`drain.is_ok()`); on unproven drain, permanently retains
/// (forgets) BOTH the pull lease and every destination owner so neither RDMA nor GPU DMA can UAF.
pub(crate) struct RepackOwnerHold<'a> {
    area: Option<AreaLease<'a>>,
    dest_owners: Vec<Box<dyn RepackDestOwner + 'a>>,
}

impl<'a> RepackOwnerHold<'a> {
    pub(crate) fn new(
        area: Option<AreaLease<'a>>,
        dest_owners: Vec<Box<dyn RepackDestOwner + 'a>>,
    ) -> Self {
        Self { area, dest_owners }
    }

    pub(crate) fn area(&self) -> Option<&AreaLease<'a>> {
        self.area.as_ref()
    }

    /// Release all retained owners when `drain.is_ok()`; otherwise permanently retain (forget)
    /// BOTH pull lease and destination weight-arena owners and return `false`.
    pub(crate) fn finish(mut self, drain: Result<()>) -> bool {
        match drain {
            Ok(()) => {
                drop(self.area.take());
                self.dest_owners.clear();
                true
            }
            Err(error) => {
                tracing::error!(
                    %error,
                    dest_owner_count = self.dest_owners.len(),
                    "online expert repack stream failed to drain on drop; permanently retaining pull area lease and destination weight owners"
                );
                if let Some(area) = self.area.take() {
                    std::mem::forget(area);
                }
                for owner in self.dest_owners.drain(..) {
                    std::mem::forget(owner);
                }
                false
            }
        }
    }
}

/// Production GPU repack executor running async `copy_d2d_async` + `copy_d2d_2d_async` on a
/// dedicated non-blocking `repack_stream` with one ordering event per staging slot.
pub struct GpuRepackExecutor<'a> {
    library: &'a NativeLibrary,
    repack_stream: *mut c_void,
    slot_events: Vec<*mut c_void>,
    /// Per slot, start and end of its repack; empty without the trace.
    /// Start and end event of every slot, one after the other.
    slot_timers: Vec<*mut c_void>,
    /// Retains both `experts/pull-area` AND owning destination weight-arena handles until
    /// `repack_stream` is proven quiescent in `Drop`.
    owners: Option<RepackOwnerHold<'a>>,
    targets: BTreeMap<usize, Fitq2LayerDeviceTarget>,
    next_fence_id: u64,
    active_fences: BTreeMap<u64, usize>,
}

impl<'a> GpuRepackExecutor<'a> {
    pub fn new(
        library: &'a NativeLibrary,
        area: Option<AreaLease<'a>>,
        dest_owners: Vec<Box<dyn RepackDestOwner + 'a>>,
        targets: BTreeMap<usize, Fitq2LayerDeviceTarget>,
        slot_count: usize,
    ) -> Result<Self> {
        ensure!(slot_count > 0, "GpuRepackExecutor requires slot_count > 0");
        ensure!(
            targets.is_empty() || !dest_owners.is_empty(),
            "GpuRepackExecutor requires owning destination weight-arena handles whenever targets are present"
        );
        let repack_stream = library.cuda_stream_create_named("expert-repack")?;
        let mut slot_events = Vec::with_capacity(slot_count);
        for _ in 0..slot_count {
            match library.cuda_event_create_ordering() {
                Ok(ev) => slot_events.push(ev),
                Err(err) => {
                    for ev in slot_events {
                        // SAFETY: newly created unused events.
                        let _ = unsafe { library.cuda_event_destroy(ev) };
                    }
                    // SAFETY: newly created unused stream.
                    let _ = unsafe { library.cuda_stream_destroy(repack_stream) };
                    return Err(err);
                }
            }
        }
        let mut executor = Self {
            library,
            repack_stream,
            slot_events,
            slot_timers: Vec::new(),
            owners: Some(RepackOwnerHold::new(area, dest_owners)),
            targets,
            next_fence_id: 1,
            active_fences: BTreeMap::new(),
        };
        if trace::get().is_some() {
            // Each handle belongs to the executor at once, so a later failure destroys it.
            for _ in 0..2 * slot_count { executor.slot_timers.push(library.cuda_event_create()?); }
        }
        Ok(executor)
    }

    pub fn target(&self, layer_id: usize) -> Option<&Fitq2LayerDeviceTarget> {
        self.targets.get(&layer_id)
    }

    /// Synchronize the repack stream during orderly shutdown before tearing down device arenas.
    pub fn drain_shutdown(&self) -> Result<()> {
        // SAFETY: `repack_stream` belongs to this executor and is live until `Drop`.
        unsafe { self.library.cuda_stream_synchronize(self.repack_stream) }
    }
}

impl RepackExecutor for GpuRepackExecutor<'_> {
    fn start_repack(
        &mut self,
        slot: usize,
        slot_offset: u64,
        plan: &Fitq2RepackPlan,
    ) -> std::result::Result<u64, RepackStartError> {
        let Some(area) = self.owners.as_ref().and_then(RepackOwnerHold::area) else {
            return Err(RepackStartError::PreEnqueue(anyhow::anyhow!(
                "no pull area lease attached"
            )));
        };
        let Some(&event) = self.slot_events.get(slot) else {
            return Err(RepackStartError::PreEnqueue(anyhow::anyhow!(
                "invalid repack staging slot {slot}"
            )));
        };
        let Some(target) = self.targets.get(&plan.layer_id) else {
            return Err(RepackStartError::PreEnqueue(anyhow::anyhow!(
                "missing Fitq2LayerDeviceTarget for layer {}",
                plan.layer_id
            )));
        };
        let base = area.buffer();
        let offset = match usize::try_from(slot_offset) {
            Ok(v) => v,
            Err(e) => return Err(RepackStartError::PreEnqueue(e.into())),
        };
        if offset
            .checked_add(plan.total_pull_bytes)
            .is_none_or(|end| end > base.bytes)
        {
            return Err(RepackStartError::PreEnqueue(anyhow::anyhow!(
                "repack pull slot {slot} [{offset}..+{}] exceeds area {}",
                plan.total_pull_bytes,
                base.bytes
            )));
        }
        // SAFETY: checked subrange of the live leased pull area.
        let pull_slot = CuteafdDeviceBuffer {
            ptr: unsafe { base.ptr.cast::<u8>().add(offset).cast() },
            bytes: plan.total_pull_bytes,
            ..base
        };
        let timer = self.slot_timers.get(2 * slot..2 * slot + 2).map(|pair| [pair[0], pair[1]]);
        if let Some([start, _]) = timer {
            // SAFETY: a live timing event and stream of this executor.
            if let Err(err) = unsafe { self.library.cuda_event_record(start, self.repack_stream) } {
                return Err(RepackStartError::PreEnqueue(err));
            }
        }
        // Once `enqueue_gpu` starts issuing async copies, any subsequent error (including
        // `cuda_event_record` failure) must be treated as PostEnqueue so the caller quarantines!
        // SAFETY: `pull_slot` is owned by `self.area` and `target` is live on this GPU.
        if let Err(err) = unsafe { plan.enqueue_gpu(self.library, pull_slot, target, self.repack_stream) } {
            return Err(RepackStartError::PostEnqueue(err));
        }
        if let Some([_, end]) = timer {
            // SAFETY: a live timing event and stream of this executor.
            if let Err(err) = unsafe { self.library.cuda_event_record(end, self.repack_stream) } {
                return Err(RepackStartError::PostEnqueue(err));
            }
        }
        // SAFETY: `event` and `repack_stream` belong to this executor.
        if let Err(err) = unsafe { self.library.cuda_event_record(event, self.repack_stream) } {
            return Err(RepackStartError::PostEnqueue(err));
        }
        let fence_id = self.next_fence_id;
        self.next_fence_id = self.next_fence_id.wrapping_add(1).max(1);
        self.active_fences.insert(fence_id, slot);
        Ok(fence_id)
    }

    fn poll_repack(&mut self, fence_id: u64) -> Result<bool> {
        let slot = *self
            .active_fences
            .get(&fence_id)
            .with_context(|| format!("unknown repack fence_id {fence_id}"))?;
        let event = self.slot_events[slot];
        // SAFETY: event is live on this executor.
        let ready = unsafe { self.library.cuda_event_query(event)? };
        if ready {
            self.active_fences.remove(&fence_id);
        }
        Ok(ready)
    }

    fn repack_us(&self, slot: usize) -> Option<f64> {
        let &[start, end] = self.slot_timers.get(2 * slot..2 * slot + 2)? else { return None };
        // SAFETY: the slot's repack completed, so both events did.
        unsafe { self.library.cuda_event_elapsed_ms(start, end) }.ok().map(|ms| f64::from(ms) * 1e3)
    }

    fn drain_repack_fallback(&mut self, fence_id: u64) -> Result<()> {
        // SAFETY: live repack stream on this executor.
        unsafe { self.library.cuda_stream_synchronize(self.repack_stream)? };
        self.active_fences.remove(&fence_id);
        Ok(())
    }
}

impl Drop for GpuRepackExecutor<'_> {
    fn drop(&mut self) {
        // Drain all async repacks before releasing events, stream, pull area lease, and
        // destination weight-arena owners. On unproven drain, permanently retain BOTH pull
        // source and destination owners so GPU DMA cannot UAF freed CUDA memory!
        let drained = unsafe { self.library.cuda_stream_synchronize(self.repack_stream) };
        let owners_released = self
            .owners
            .take()
            .map_or(drained.is_ok(), |owners| owners.finish(drained));
        if !owners_released {
            return;
        }
        for event in self.slot_events.drain(..).chain(self.slot_timers.drain(..)) {
            // SAFETY: repack stream proven quiescent above.
            let _ = unsafe { self.library.cuda_event_destroy(event) };
        }
        // SAFETY: repack stream proven quiescent above.
        let _ = unsafe { self.library.cuda_stream_destroy(self.repack_stream) };
    }
}

/// Complete step-boundary online expert swap coordinator unifying Arm 3 policy, epoch-fenced slot
/// retirement, `#1518` seam-safe staging management, and async FITQ 2.0 repacking.
pub struct OnlineSwapCoordinator<C: ExpertPullClient, R: RepackExecutor> {
    policy: AdaptivePerLayerPolicy,
    master: MasterResidentTable,
    epochs: ReaderEpochTracker,
    staging: StagingAllocator,
    targets: BTreeMap<usize, Fitq2TargetGeometry>,
    pull: Option<C>,
    repack: R,
    spark_world: usize,
    /// Tensor-parallel Spark slices per expert (`spark_world / ep_groups`).
    routed_tp: usize,
    transport_down: bool,
    cancelling_quarantine_ns: u64,
    next_promotion_id: u64,
    /// Completed repacks queued while a speculative round pin holds the active map immutable.
    ready_commits: VecDeque<ReadySwapCommit>,
    telemetry: OnlineCacheTelemetry,
    trace: Option<&'static trace::SwapTrace>,
    /// Times of the swaps on their way, by promotion; only filled under the trace.
    times: BTreeMap<PromotionId, SwapTimes>,
    /// What serving does, unless the trace's control file says otherwise.
    controls: trace::Controls,
    /// Earliest time of the next order while the trace sets a rate; `None` before the first.
    next_order_ns: Option<u64>,
    /// Where the waves since the last drain are counted.
    observer: Option<Arc<WaveRouteObserver>>,
    next_decision_ns: u64,
    spent: TickParts,
}

/// Host nanoseconds of one tick by part, only measured under the trace.
#[derive(Debug, Clone, Copy, Default)]
pub struct TickParts {
    /// Step fences and retired bundles.
    pub fences: u64,
    /// Decay and new counts of every expert of the observed layers.
    pub observe: u64,
    /// Publishing ready swaps.
    pub commit: u64,
    /// Building the repack plan and queueing its copies.
    pub repack: u64,
    /// The rest of advancing the staging slots.
    pub advance: u64,
    /// Choosing swaps, and ordering their pulls.
    pub select: u64,
}

/// When a swap reached each stage, and its size.
#[derive(Debug, Clone, Copy, Default)]
struct SwapTimes { ordered_ns: u64, landed_ns: u64, repack_ns: u64, repack_us: Option<f64>, ready_ns: u64, bytes: u64 }

impl<C: ExpertPullClient, R: RepackExecutor> OnlineSwapCoordinator<C, R> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        config: OnlinePolicyConfig,
        master: MasterResidentTable,
        targets: BTreeMap<usize, Fitq2TargetGeometry>,
        num_lanes: usize,
        staging_slots: usize,
        slot_stride_bytes: u64,
        spark_world: usize,
        pull: Option<C>,
        repack: R,
        start_ns: u64,
    ) -> Result<Self> {
        ensure!(spark_world > 0, "OnlineSwapCoordinator requires spark_world > 0");
        for (&layer_id, _) in master.layers() {
            ensure!(
                targets.contains_key(&layer_id),
                "missing Fitq2TargetGeometry for online partial layer {layer_id}"
            );
        }
        let specs = master.policy_specs();
        let policy = AdaptivePerLayerPolicy::new(config, &specs, start_ns)?;
        let epochs = ReaderEpochTracker::new(num_lanes)?;
        let staging = StagingAllocator::new(staging_slots, slot_stride_bytes)?;
        let transport_down = pull.is_none();
        let mut telemetry = OnlineCacheTelemetry {
            transport_down,
            transport_down_events: u64::from(transport_down),
            ..Default::default()
        };
        telemetry.current_epoch = master.global_epoch().0;
        // Every uncommitted `ReadySwapCommit` holds a reserved `(fc1, fc2)` bundle taken from
        // `master`'s per-layer free pools, whose total count of non-resident slots is conserved
        // across swaps. Pre-sizing to that exact upper bound keeps `ready_commits` growth off
        // the serving path (unpinned promotions, pinned deferrals, and commit retries alike).
        let ready_commits_cap: usize = master
            .layers()
            .map(|(_, layer)| {
                let free_fc1: usize = layer.fc1_free.iter().map(VecDeque::len).sum();
                let free_fc2: usize = layer.fc2_free.iter().map(VecDeque::len).sum();
                free_fc1.min(free_fc2)
            })
            .sum::<usize>()
            .max(staging_slots);
        Ok(Self {
            policy,
            master,
            epochs,
            staging,
            targets,
            pull,
            repack,
            spark_world,
            routed_tp: spark_world,
            transport_down,
            cancelling_quarantine_ns: DEFAULT_CANCELLING_QUARANTINE_NS,
            next_promotion_id: 1,
            ready_commits: VecDeque::with_capacity(ready_commits_cap),
            telemetry,
            trace: trace::get(),
            times: BTreeMap::new(),
            controls: trace::Controls::default(),
            next_order_ns: None,
            observer: None,
            next_decision_ns: 0,
            spent: TickParts::default(),
        })
    }

    pub fn set_cancelling_quarantine_ns(&mut self, timeout_ns: u64) {
        self.cancelling_quarantine_ns = timeout_ns;
    }

    /// Configure expert-parallel / tensor-parallel Spark split (`ep_groups = spark_world / routed_tp`).
    /// For pure TP (`EP1 x TP{spark_world}`), `routed_tp == spark_world`.
    pub fn with_routed_tp(mut self, routed_tp: usize) -> Result<Self> {
        ensure!(
            routed_tp > 0 && self.spark_world % routed_tp == 0,
            "invalid online routed_tp {routed_tp} for spark_world {}",
            self.spark_world
        );
        let ep_groups = self.spark_world / routed_tp;
        for (&layer_id, target) in &self.targets {
            ensure!(
                cuteafd_core::tp_units::fitq_ep_group_size(target.experts, ep_groups, 0).is_ok()
                    && target.global_intermediate % routed_tp == 0,
                "online layer {layer_id} geometry (E={}, I={}) incompatible with EP{ep_groups}xTP{routed_tp}",
                target.experts,
                target.global_intermediate
            );
        }
        self.routed_tp = routed_tp;
        Ok(self)
    }

    pub fn policy(&self) -> &AdaptivePerLayerPolicy {
        &self.policy
    }

    pub fn policy_mut(&mut self) -> &mut AdaptivePerLayerPolicy {
        &mut self.policy
    }

    pub fn master(&self) -> &MasterResidentTable {
        &self.master
    }

    pub fn epochs(&self) -> &ReaderEpochTracker {
        &self.epochs
    }

    pub fn epochs_mut(&mut self) -> &mut ReaderEpochTracker {
        &mut self.epochs
    }

    /// Steers the swaps for a measurement; the default is what serving does.
    pub fn set_controls(&mut self, controls: trace::Controls) {
        self.controls = controls;
        self.next_order_ns = None;
    }

    /// Counts what a swap was worth to the wave although the driver drains `observer` only for decisions.
    pub fn with_observer(mut self, observer: Arc<WaveRouteObserver>) -> Self {
        self.observer = Some(observer);
        self
    }

    fn buffered(&self, layer_id: usize, expert_id: usize) -> u64 {
        self.observer.as_ref().map_or(0, |observer| observer.buffered(layer_id, expert_id))
    }

    /// Ends a finished repack without publishing it (`pull`): the residency stays as it is.
    fn discard_repack(&mut self, ready: ReadySwapCommit) -> Result<()> {
        self.master.release_unused_bundle(ready.layer_id, ready.dst_bundle)?;
        self.policy.abort_promotion(ready.layer_id, ready.promote_expert, ready.evict_expert, None);
        if let (Some(trace), Some(t)) = (self.trace, self.times.remove(&ready.promotion_id)) {
            trace.write(serde_json::json!({"type": "unpublished", "layer": ready.layer_id, "promote": ready.promote_expert,
                "ordered_ns": t.ordered_ns, "landed_ns": t.landed_ns, "repack_ns": t.repack_ns, "repack_us": t.repack_us,
                "ready_ns": t.ready_ns, "bytes": t.bytes}));
        }
        Ok(())
    }

    /// Frozen by the trace, and every swap that was on its way has ended.
    pub fn is_frozen(&self) -> bool {
        self.controls.freeze && self.staging.active_count() == 0 && self.ready_commits.is_empty()
    }

    /// Whether the next tick chooses swaps ([`OnlinePolicyConfig::decide_every_ns`]); only then does it need the route deltas.
    pub fn decision_due(&self, now_ns: u64) -> bool { now_ns >= self.next_decision_ns }

    /// What the last tick spent, by part.
    pub fn spent(&self) -> TickParts { self.spent }

    fn clock(&self) -> u64 { if self.trace.is_some() { now_ns() } else { 0 } }

    fn note(&mut self, promotion: PromotionId, set: impl FnOnce(&mut SwapTimes)) {
        if let Some(times) = self.times.get_mut(&promotion) { set(times); }
    }

    pub fn staging(&self) -> &StagingAllocator {
        &self.staging
    }

    pub fn repack(&self) -> &R {
        &self.repack
    }

    pub fn repack_mut(&mut self) -> &mut R {
        &mut self.repack
    }

    pub fn pull_client(&self) -> Option<&C> {
        self.pull.as_ref()
    }

    pub fn is_transport_down(&self) -> bool {
        self.transport_down
    }

    pub fn global_epoch(&self) -> SwapEpoch {
        self.master.global_epoch()
    }

    pub fn telemetry(&self) -> OnlineCacheTelemetry {
        let mut t = self.telemetry;
        t.current_epoch = self.master.global_epoch().0;
        t.active_staging_slots = self.staging.active_count();
        t.quarantined_staging_slots = self.staging.quarantined_count();
        t.retiring_bundles = self.master.retiring_count();
        t.ready_commits_pending = self.ready_commits.len();
        t.active_map_pins = self.epochs.active_pin_count();
        t.transport_down = self.transport_down;
        t
    }

    /// Pin the active resident-expert map snapshot across one speculative draft + verify +
    /// rollback/commit round (`#1520` Step 4 Option C3).
    ///
    /// While pinned:
    /// - `MasterResidentTable` and `global_epoch` remain strictly immutable so draft and verify
    ///   observe the exact same resident map (`Invariant I: per-step lossless`).
    /// - `#1518` RDMA pulls and async GPU repacks into unreferenced `dst_bundle`s keep running
    ///   continuously in parallel; finished repacks release their staging slots immediately and
    ///   queue into [`Self::ready_commits`] until [`Self::end_spec_round`] + boundary commit.
    pub fn begin_spec_round(&mut self) -> (MapPinId, SwapEpoch) {
        let epoch = self.master.global_epoch();
        let pin = self.epochs.pin_round(epoch);
        self.telemetry.pinned_rounds_started += 1;
        (pin, epoch)
    }

    /// Release a round-level map pin at the verified boundary (or after rejected-tail rollback /
    /// error / cancel). Fails closed on an unknown or double-released [`MapPinId`].
    ///
    /// Evicted slots belonging to the verify step remain protected by the verify step's non-blocking
    /// GPU completion fence in `self.epochs` even after the round pin releases.
    pub fn end_spec_round(&mut self, pin: MapPinId) -> Result<SwapEpoch> {
        let epoch = self.epochs.unpin_round(pin)?;
        self.telemetry.pinned_rounds_released += 1;
        Ok(epoch)
    }

    /// Returns `true` while at least one speculative round pin holds the active map immutable.
    pub fn is_map_pinned(&self) -> bool {
        self.epochs.has_active_pins()
    }

    /// Active pinned map epoch, or `None` when unpinned.
    pub fn pinned_epoch(&self) -> Option<SwapEpoch> {
        self.epochs.pinned_epoch()
    }

    /// Number of completed GPU repacks queued for atomic publication at the next unpinned boundary.
    pub fn ready_commit_count(&self) -> usize {
        self.ready_commits.len()
    }

    /// Read-only view of completed repacks waiting for the next unpinned boundary commit.
    pub fn ready_commits(&self) -> &VecDeque<ReadySwapCommit> {
        &self.ready_commits
    }

    /// Atomically commit all queued [`ReadySwapCommit`]s in FIFO completion order when unpinned.
    /// Returns `Ok(0)` without mutating `MasterResidentTable` if any map pin is still active.
    ///
    /// Preserves destination-bundle ownership in `ready_commits` if `commit_swap` fails (never
    /// pops and drops a `ReadySwapCommit` before its swap commits).
    pub fn commit_ready_swaps(&mut self, now_ns: u64) -> Result<usize> {
        if self.is_map_pinned() {
            return Ok(0);
        }
        let begun = self.clock();
        let mut committed = 0usize;
        while let Some(ready) = self.ready_commits.front().copied() {
            let (_, evicted_needs_retire) = self.master.commit_swap(
                ready.layer_id,
                ready.promote_expert,
                ready.evict_expert,
                ready.dst_bundle,
                &self.epochs,
            )?;
            let _ = self.ready_commits.pop_front();
            // Two loads, a few nanoseconds apart, beside the exchange worker that counts waves. A wave between them counts
            // for one of the two experts only: one hit, here and again at the end of the watch time (two waves of a layer
            // are milliseconds apart). A swap is watched for hundreds of waves, and only the throttle reads its worth.
            let buffered = (self.buffered(ready.layer_id, ready.promote_expert), self.buffered(ready.layer_id, ready.evict_expert));
            self.policy.commit_swap(
                ready.layer_id,
                ready.promote_expert,
                ready.evict_expert,
                now_ns,
                evicted_needs_retire,
                buffered,
            );
            self.telemetry.swaps_committed += 1;
            committed += 1;
            if let (Some(trace), Some(t)) = (self.trace, self.times.remove(&ready.promotion_id)) {
                trace.write(serde_json::json!({"type": "swap", "layer": ready.layer_id, "promote": ready.promote_expert,
                    "evict": ready.evict_expert, "ordered_ns": t.ordered_ns, "landed_ns": t.landed_ns, "repack_ns": t.repack_ns,
                    "repack_us": t.repack_us, "ready_ns": t.ready_ns, "committed_ns": now_ns, "bytes": t.bytes}));
            }
        }
        self.spent.commit += self.clock() - begun;
        Ok(committed)
    }

    /// Enter a decode/verify step on `lane`, locking the lane to `current_epoch` and returning the
    /// ascending list of layer IDs whose complete `(descriptor_map, resident_bitset)` tables
    /// changed since `lane_synced_epoch`.
    pub fn begin_lane_step(
        &mut self,
        lane: usize,
        lane_synced_epoch: SwapEpoch,
    ) -> Result<(SwapEpoch, Vec<usize>)> {
        let epoch = self.master.global_epoch();
        self.epochs.lane_enter(lane, epoch)?;
        let changed = self.master.changed_layers_since(lane_synced_epoch);
        Ok((epoch, changed))
    }

    /// Complete a decode/verify step on `lane` by recording its non-blocking GPU completion fence
    /// `step_fence_id` and releasing the logical lane (`None` while idle so idle lanes never block
    /// retirement).
    pub fn end_lane_step(
        &mut self,
        lane: usize,
        step_epoch: SwapEpoch,
        step_fence_id: u64,
    ) -> Result<()> {
        self.epochs.record_step_fence(step_epoch, step_fence_id);
        self.epochs.lane_leave(lane)
    }

    /// Explicitly cancel an in-flight staging slot (e.g., shutdown or fault-injection test).
    ///
    /// - `Pulling`: calls `pull.cancel(ticket)` and enters `Cancelling` (slot NOT reused until
    ///   terminal `ended()` state!).
    /// - `Repacking`: enters `AbortingRepack` (holds slot + `dst_bundle` until GPU fence drains!).
    pub fn cancel_slot(&mut self, slot: usize, now_ns: u64) -> Result<()> {
        match self.staging.state(slot).cloned() {
            Some(StagingSlotState::Pulling { ticket, .. }) => {
                if let Some(pull) = &self.pull {
                    pull.cancel(ticket);
                }
                self.staging.mark_cancelling(slot, now_ns)?;
                self.telemetry.cancelling_observed += 1;
                Ok(())
            }
            Some(StagingSlotState::Repacking { .. }) => {
                self.staging.mark_aborting_repack(slot)?;
                self.telemetry.repacks_aborted += 1;
                Ok(())
            }
            _ => Ok(()),
        }
    }

    /// Execute one non-blocking step-boundary tick:
    /// 1. Poll finished GPU decode/verify step fences & reclaim retired evicted slot bundles
    ///    strictly older than every active lane, round pin, and in-flight GPU step.
    /// 2. When unpinned (`!self.is_map_pinned()`), atomically commit queued [`ReadySwapCommit`]s
    ///    in FIFO order.
    /// 3. Ingest lock-free route deltas into the Arm 3 controller.
    /// 4. Advance all in-flight `#1518` pulls, `Cancelling` waits, and async GPU repacks.
    ///    When a repack finishes while the map is pinned, its staging slot frees IMMEDIATELY and
    ///    the completed replacement queues into [`Self::ready_commits`] instead of mutating the
    ///    pinned map.
    /// 5. Schedule up to available free staging slots & Arm 3 swap budget new pulls (runs
    ///    continuously even while pinned!).
    ///
    /// **Zero `stream.drain()` stalls**, **zero weight corruption**, and **clean static fallback**
    /// if `#1518` transport reports `PullError::Down`.
    pub fn tick<F>(
        &mut self,
        now_ns: u64,
        route_deltas: Option<&RouteDeltaBatch>,
        is_step_complete: F,
    ) -> Result<TickSummary>
    where
        F: FnMut(u64) -> Result<bool>,
    {
        let allow_commit = !self.is_map_pinned();
        self.tick_inner(now_ns, route_deltas, is_step_complete, allow_commit)
    }

    /// Non-blocking mid-round transfer pump (`allow_commit = false`): advances `#1518` pulls into
    /// async GPU repacks, releases staging slots of completed repacks into [`Self::ready_commits`],
    /// reclaims strictly-older retired bundles, and launches new `#1518` pulls WITHOUT ever
    /// mutating `MasterResidentTable` or advancing `global_epoch`.
    pub fn pump_transfers<F>(
        &mut self,
        now_ns: u64,
        route_deltas: Option<&RouteDeltaBatch>,
        is_step_complete: F,
    ) -> Result<TickSummary>
    where
        F: FnMut(u64) -> Result<bool>,
    {
        self.tick_inner(now_ns, route_deltas, is_step_complete, false)
    }

    fn tick_inner<F>(
        &mut self,
        now_ns: u64,
        route_deltas: Option<&RouteDeltaBatch>,
        is_step_complete: F,
        allow_commit: bool,
    ) -> Result<TickSummary>
    where
        F: FnMut(u64) -> Result<bool>,
    {
        let allow_commit = allow_commit && !self.is_map_pinned();
        let mut summary = TickSummary::default();
        self.spent = TickParts::default();
        let begun = self.clock();

        // 1. Poll GPU step completion fences and reclaim retired slot bundles.
        summary.steps_retired = self.epochs.poll_step_fences(is_step_complete)?;
        let reclaimed = self.master.reclaim_retired(&self.epochs)?;
        summary.bundles_reclaimed = reclaimed.len();
        for (layer_id, expert_id) in reclaimed {
            self.policy.clear_retiring(layer_id, expert_id);
        }

        let fenced = self.clock();
        self.spent.fences = fenced - begun;

        // 2. Observe drained route deltas: they belong to steps before the commits below.
        if let Some(deltas) = route_deltas {
            self.telemetry.hot_routes = self.telemetry.hot_routes.saturating_add(deltas.hot_routes);
            self.telemetry.cold_routes = self.telemetry.cold_routes.saturating_add(deltas.cold_routes);
            self.telemetry.observed_waves =
                self.telemetry.observed_waves.saturating_add(deltas.observed_waves);
            for (layer_id, wave_delta, counts) in &deltas.layers {
                self.policy
                    .observe_layer(*layer_id, now_ns, *wave_delta, counts);
            }
        }
        let observer = self.observer.as_deref();
        for value in self.policy.mature_swaps(now_ns, |layer, expert| observer.map_or(0, |o| o.buffered(layer, expert))) {
            self.telemetry.swaps_matured += 1;
            self.telemetry.swap_hits_gained += value.hits_gained;
            self.telemetry.swap_hits_lost += value.hits_lost;
            if let Some(trace) = self.trace {
                trace.write(serde_json::json!({"type": "value", "layer": value.layer_id, "promote": value.promote_expert,
                    "evict": value.evict_expert, "committed_ns": value.committed_ns, "gained": value.hits_gained, "lost": value.hits_lost}));
            }
        }

        let observed = self.clock();
        self.spent.observe = observed - fenced;

        // 2b. At an unpinned boundary, publish any repacks that completed during a pinned round
        //     in exact FIFO completion order before advancing newly finished repacks.
        if !self.controls.publish {
            // Completed before the mode changed, held back by a pin.
            while let Some(ready) = self.ready_commits.pop_front() { self.discard_repack(ready)?; }
        }
        if allow_commit && !self.ready_commits.is_empty() {
            summary.swaps_committed += self.commit_ready_swaps(now_ns)?;
        }

        // 3. Advance every active staging slot.
        let slot_count = self.staging.slot_count();
        for slot in 0..slot_count {
            let state = match self.staging.state(slot) {
                Some(s) => s.clone(),
                None => continue,
            };
            match state {
                StagingSlotState::Free | StagingSlotState::Quarantined { .. } => {}
                StagingSlotState::Pulling {
                    promotion_id,
                    ticket,
                    layer_id,
                    promote_expert,
                    evict_expert,
                    codes,
                    dst_bundle,
                    ..
                } => {
                    let pull_state = self
                        .pull
                        .as_ref()
                        .map_or(State::Cancelling, |p| p.state(ticket));
                    match pull_state {
                        State::Queued | State::Ordered | State::Landing => {}
                        State::Cancelling => {
                            // MANDATORY #1518 SEAM RULE #2: NEVER reuse while Cancelling!
                            self.staging.mark_cancelling(slot, now_ns)?;
                            self.telemetry.cancelling_observed += 1;
                            if self.transport_down {
                                // Transport is down without proven drain -> permanent quarantine!
                                self.quarantine_cancelling_slot(
                                    slot,
                                    layer_id,
                                    promote_expert,
                                    evict_expert,
                                    dst_bundle,
                                    "cancelling after transport down",
                                )?;
                                summary.slots_quarantined += 1;
                            }
                        }
                        State::Complete => {
                            // Pre-enqueue ownership transfer: inspect shares, call `close(ticket)`
                            // ONCE BEFORE enqueuing GPU repack copies!
                            let share_lens = self.pull.as_ref().and_then(|p| {
                                p.shares(ExpertKey {
                                    layer: layer_id as u32,
                                    expert: promote_expert as u32,
                                })
                                .ok()
                                .map(|shares| {
                                    shares.iter().map(|s| s.bytes as usize).collect::<Vec<_>>()
                                })
                            });
                            let landed_ns = self.pull.as_ref().map_or(0, |p| p.ended_ns(ticket));
                            if let Some(p) = &self.pull {
                                p.close(ticket);
                            }
                            let Some(share_lens) = share_lens else {
                                self.staging.release_free(slot)?;
                                self.master.release_unused_bundle(layer_id, dst_bundle)?;
                                self.policy.abort_promotion(
                                    layer_id,
                                    promote_expert,
                                    evict_expert,
                                    Some(now_ns),
                                );
                                continue;
                            };
                            let repack_begun = self.clock();
                            let target = &self.targets[&layer_id];
                            let plan = match Fitq2RepackPlan::build(
                                target,
                                self.routed_tp,
                                promote_expert,
                                codes,
                                dst_bundle,
                                &share_lens,
                            ) {
                                Ok(plan) => plan,
                                Err(err) => {
                                    tracing::warn!(
                                        layer_id,
                                        promote_expert,
                                        %err,
                                        "online expert cache: repack plan validation failed before enqueue"
                                    );
                                    self.staging.release_free(slot)?;
                                    self.master.release_unused_bundle(layer_id, dst_bundle)?;
                                    self.policy.abort_promotion(
                                        layer_id,
                                        promote_expert,
                                        evict_expert,
                                        Some(now_ns),
                                    );
                                    continue;
                                }
                            };
                            let slot_offset = self.staging.slot_offset(slot).unwrap();
                            let started = self.repack.start_repack(slot, slot_offset, &plan);
                            self.spent.repack += self.clock() - repack_begun;
                            match started {
                                Ok(fence_id) => {
                                    self.staging.transition_to_repacking(slot, fence_id)?;
                                    self.note(promotion_id, |t| {
                                        (t.landed_ns, t.repack_ns, t.bytes) = (landed_ns, now_ns, plan.total_pull_bytes as u64);
                                    });
                                    self.telemetry.repacks_started += 1;
                                }
                                Err(RepackStartError::PreEnqueue(err)) => {
                                    tracing::warn!(
                                        layer_id,
                                        promote_expert,
                                        %err,
                                        "online expert cache: repack failed before GPU enqueue"
                                    );
                                    self.staging.release_free(slot)?;
                                    self.master.release_unused_bundle(layer_id, dst_bundle)?;
                                    self.policy.abort_promotion(
                                        layer_id,
                                        promote_expert,
                                        evict_expert,
                                        Some(now_ns),
                                    );
                                }
                                Err(RepackStartError::PostEnqueue(err)) => {
                                    tracing::error!(
                                        slot,
                                        layer_id,
                                        promote_expert,
                                        %err,
                                        "online expert cache: repack failed after GPU enqueue; permanently quarantining staging slot and destination bundle"
                                    );
                                    self.staging.quarantine(slot, "post-enqueue repack failure")?;
                                    self.telemetry.slots_quarantined += 1;
                                    summary.slots_quarantined += 1;
                                    // Do NOT return `dst_bundle` (GPU copy may still write it!).
                                    self.policy.abort_promotion(
                                        layer_id,
                                        promote_expert,
                                        evict_expert,
                                        Some(now_ns),
                                    );
                                }
                            }
                        }
                        State::Failed(failure) => {
                            // MANDATORY #1518 SEAM RULE #1:
                            // `Failed(Link)` does NOT mean transport down! Close the ended ticket,
                            // free the staging slot & destination bundle, apply cooldown, and keep
                            // serving + pulling other experts!
                            if let Some(p) = &self.pull {
                                p.close(ticket);
                            }
                            self.staging.release_free(slot)?;
                            self.master.release_unused_bundle(layer_id, dst_bundle)?;
                            match failure {
                                Failure::Link => self.telemetry.pull_failed_link += 1,
                                Failure::Starved => self.telemetry.pull_failed_starved += 1,
                                Failure::Stalled => self.telemetry.pull_failed_stalled += 1,
                                Failure::Mismatch => self.telemetry.pull_failed_mismatch += 1,
                            }
                            self.policy.abort_promotion(
                                layer_id,
                                promote_expert,
                                evict_expert,
                                Some(now_ns),
                            );
                        }
                        State::Cancelled => {
                            if let Some(p) = &self.pull {
                                p.close(ticket);
                            }
                            self.staging.release_free(slot)?;
                            self.master.release_unused_bundle(layer_id, dst_bundle)?;
                            self.telemetry.pull_cancelled += 1;
                            self.policy.abort_promotion(
                                layer_id,
                                promote_expert,
                                evict_expert,
                                None,
                            );
                        }
                        State::Closed => {
                            self.staging.release_free(slot)?;
                            self.master.release_unused_bundle(layer_id, dst_bundle)?;
                            self.policy.abort_promotion(
                                layer_id,
                                promote_expert,
                                evict_expert,
                                None,
                            );
                        }
                    }
                }
                StagingSlotState::Cancelling {
                    ticket,
                    layer_id,
                    promote_expert,
                    evict_expert,
                    dst_bundle,
                    since_ns,
                    ..
                } => {
                    let pull_state = self
                        .pull
                        .as_ref()
                        .map_or(State::Cancelling, |p| p.state(ticket));
                    if pull_state.ended() {
                        // Proven terminal: safe to close and reclaim staging slot!
                        if let Some(p) = &self.pull {
                            p.close(ticket);
                        }
                        self.staging.release_free(slot)?;
                        self.master.release_unused_bundle(layer_id, dst_bundle)?;
                        self.telemetry.cancelling_resolved += 1;
                        if matches!(pull_state, State::Cancelled) {
                            self.telemetry.pull_cancelled += 1;
                        } else if let State::Failed(f) = pull_state {
                            match f {
                                Failure::Link => self.telemetry.pull_failed_link += 1,
                                Failure::Starved => self.telemetry.pull_failed_starved += 1,
                                Failure::Stalled => self.telemetry.pull_failed_stalled += 1,
                                Failure::Mismatch => self.telemetry.pull_failed_mismatch += 1,
                            }
                        }
                        self.policy.abort_promotion(
                            layer_id,
                            promote_expert,
                            evict_expert,
                            matches!(pull_state, State::Failed(_)).then_some(now_ns),
                        );
                    } else if self.transport_down
                        || now_ns.saturating_sub(since_ns) >= self.cancelling_quarantine_ns
                    {
                        // MANDATORY #1518 SEAM RULE #2: unproven Cancelling drain -> permanently
                        // quarantine this staging slot for the rest of the process!
                        self.quarantine_cancelling_slot(
                            slot,
                            layer_id,
                            promote_expert,
                            evict_expert,
                            dst_bundle,
                            "permanent unproven cancelling drain",
                        )?;
                        summary.slots_quarantined += 1;
                    }
                }
                StagingSlotState::Repacking {
                    promotion_id,
                    layer_id,
                    promote_expert,
                    evict_expert,
                    dst_bundle,
                    repack_fence_id,
                    ..
                } => match self.repack.poll_repack(repack_fence_id) {
                    Ok(false) => {}
                    Ok(true) => {
                        // GPU repack DMA from the staging slot is complete and `poll_repack` has
                        // already consumed `repack_fence_id`: release the staging slot immediately
                        // and transfer `dst_bundle` ownership into `ready_commits` BEFORE
                        // attempting publication. If `commit_swap` fails transiently, the swap
                        // stays safely at the front of `ready_commits` with `dst_bundle` intact
                        // and the next tick retries publication without re-polling a consumed fence.
                        self.staging.release_free(slot)?;
                        let repack_us = self.repack.repack_us(slot);
                        self.note(promotion_id, |t| (t.repack_us, t.ready_ns) = (repack_us, now_ns));
                        let ready = ReadySwapCommit {
                            promotion_id,
                            layer_id,
                            promote_expert,
                            evict_expert,
                            dst_bundle,
                            completed_ns: now_ns,
                        };
                        if !self.controls.publish {
                            self.discard_repack(ready)?;
                            continue;
                        }
                        self.ready_commits.push_back(ready);
                        if allow_commit {
                            summary.swaps_committed += self.commit_ready_swaps(now_ns)?;
                        } else {
                            self.telemetry.swaps_deferred_by_pin += 1;
                            summary.swaps_deferred += 1;
                        }
                    }
                    Err(err) => {
                        tracing::error!(
                            slot,
                            layer_id,
                            promote_expert,
                            %err,
                            "online expert cache: repack event query failed; permanently quarantining staging slot and destination bundle"
                        );
                        self.staging.quarantine(slot, "repack event query failed")?;
                        self.telemetry.slots_quarantined += 1;
                        summary.slots_quarantined += 1;
                        // Do NOT return `dst_bundle` while GPU copy completion is unproven!
                        self.policy.abort_promotion(
                            layer_id,
                            promote_expert,
                            evict_expert,
                            Some(now_ns),
                        );
                    }
                },
                StagingSlotState::AbortingRepack {
                    layer_id,
                    promote_expert,
                    evict_expert,
                    dst_bundle,
                    repack_fence_id,
                    ..
                } => match self.repack.poll_repack(repack_fence_id) {
                    Ok(false) => {}
                    Ok(true) => {
                        self.staging.release_free(slot)?;
                        self.master.release_unused_bundle(layer_id, dst_bundle)?;
                        self.policy.abort_promotion(
                            layer_id,
                            promote_expert,
                            evict_expert,
                            None,
                        );
                    }
                    Err(query_err) => {
                        // Try proven drain fallback before quarantining permanently.
                        match self.repack.drain_repack_fallback(repack_fence_id) {
                            Ok(()) => {
                                self.staging.release_free(slot)?;
                                self.master.release_unused_bundle(layer_id, dst_bundle)?;
                                self.policy.abort_promotion(
                                    layer_id,
                                    promote_expert,
                                    evict_expert,
                                    None,
                                );
                            }
                            Err(drain_err) => {
                                tracing::error!(
                                    slot,
                                    layer_id,
                                    promote_expert,
                                    %query_err,
                                    %drain_err,
                                    "online expert cache: aborting repack drain unproven; permanently quarantining staging slot and destination bundle"
                                );
                                self.staging
                                    .quarantine(slot, "aborting repack drain unproven")?;
                                self.telemetry.slots_quarantined += 1;
                                summary.slots_quarantined += 1;
                                self.policy.abort_promotion(
                                    layer_id,
                                    promote_expert,
                                    evict_expert,
                                    Some(now_ns),
                                );
                            }
                        }
                    }
                },
            }
        }

        let advanced = self.clock();
        self.spent.advance = (advanced - observed).saturating_sub(self.spent.commit + self.spent.repack);

        // 4. Schedule new pulls if transport is live and staging/in-flight capacity allows.
        let due = self.decision_due(now_ns);
        if due { self.next_decision_ns = now_ns.saturating_add(self.policy.config().decide_every_ns); }
        if due && !self.transport_down && self.pull.is_some() && self.controls.order
            && self.next_order_ns.is_none_or(|at| now_ns >= at) {
            let max_in_flight = self.policy.config().max_in_flight;
            let budget = self
                .staging
                .free_count()
                .min(max_in_flight.saturating_sub(self.staging.active_count()))
                .min(self.policy.config().max_swaps_per_step);
            let budget = if self.controls.interval_ns > 0 { budget.min(1) } else { budget };
            if budget > 0 {
                let blocked = self.master.pools_without_free_slots();
                let (decisions, stalled) = self.policy.choose_swaps(now_ns, budget, &blocked);
                self.telemetry.k_stage_stalls += stalled as u64;
                for dec in decisions {
                    let Some(slot) = self.staging.first_free_slot() else {
                        break;
                    };
                    let Some(dst_bundle) =
                        self.master.reserve_dest_bundle(dec.layer_id, dec.codes)?
                    else {
                        self.telemetry.k_stage_stalls += 1;
                        continue;
                    };
                    let offset = self.staging.slot_offset(slot).unwrap();
                    let key = ExpertKey {
                        layer: dec.layer_id as u32,
                        expert: dec.promote_expert as u32,
                    };
                    // Pre-DMA bounds & layout guard: verify exact Spark rank count, rank order,
                    // per-rank FITQ 2.0 share sizes, and checked total bytes <= `slot_stride`
                    // BEFORE issuing any `#1518` RDMA pull so an oversized share can NEVER
                    // overwrite a neighboring staging slot still being read by GPU repack!
                    let shares = match self.pull.as_ref().unwrap().shares(key) {
                        Ok(shares) => shares,
                        Err(PullError::Down) => {
                            self.master.release_unused_bundle(dec.layer_id, dst_bundle)?;
                            self.transport_down = true;
                            self.telemetry.transport_down_events += 1;
                            tracing::warn!(
                                layer_id = dec.layer_id,
                                expert_id = dec.promote_expert,
                                "online expert cache: #1518 pull transport reported Down during share validation; falling back to static residency"
                            );
                            break;
                        }
                        Err(_) => {
                            self.master.release_unused_bundle(dec.layer_id, dst_bundle)?;
                            self.policy.abort_promotion(
                                dec.layer_id,
                                dec.promote_expert,
                                dec.evict_expert,
                                Some(now_ns),
                            );
                            continue;
                        }
                    };
                    let ep_groups = self.spark_world / self.routed_tp;
                    let expected_ep_rank = cuteafd_core::tp_units::fitq_expert_group(
                        dec.promote_expert,
                        self.targets[&dec.layer_id].experts,
                        ep_groups,
                    )
                    .map(|slot| slot.ep_rank);
                    let ranks_ordered = expected_ep_rank.is_ok_and(|ep_rank| {
                        let rank_base = ep_rank * self.routed_tp;
                        shares.len() == self.routed_tp
                            && shares
                                .iter()
                                .enumerate()
                                .all(|(tp, s)| usize::from(s.rank) == rank_base + tp)
                    });
                    let total_share_bytes = shares
                        .iter()
                        .try_fold(0u64, |acc, s| acc.checked_add(u64::from(s.bytes)));
                    let share_lens: Vec<usize> =
                        shares.iter().map(|s| s.bytes as usize).collect();
                    let slot_stride = self.staging.slot_stride_bytes();
                    let pre_dma_valid = ranks_ordered
                        && total_share_bytes.is_some_and(|total| total <= slot_stride)
                        && Fitq2RepackPlan::build(
                            &self.targets[&dec.layer_id],
                            self.routed_tp,
                            dec.promote_expert,
                            dec.codes,
                            dst_bundle,
                            &share_lens,
                        )
                        .is_ok();
                    if !pre_dma_valid {
                        tracing::warn!(
                            layer_id = dec.layer_id,
                            expert_id = dec.promote_expert,
                            spark_world = self.spark_world,
                            share_count = shares.len(),
                            total_share_bytes = ?total_share_bytes,
                            slot_stride,
                            "online expert cache: pre-DMA share/slot_stride check failed; skipping pull without issuing DMA"
                        );
                        self.telemetry.pull_failed_mismatch += 1;
                        self.master.release_unused_bundle(dec.layer_id, dst_bundle)?;
                        self.policy.abort_promotion(
                            dec.layer_id,
                            dec.promote_expert,
                            dec.evict_expert,
                            Some(now_ns),
                        );
                        continue;
                    }
                    let req = self.pull.as_ref().unwrap().request(key, offset);
                    match req {
                        Ok(ticket) => {
                            let promo_id = PromotionId(self.next_promotion_id);
                            self.next_promotion_id = self.next_promotion_id.wrapping_add(1).max(1);
                            self.staging.occupy_pulling(
                                slot,
                                promo_id,
                                ticket,
                                dec.layer_id,
                                dec.promote_expert,
                                dec.evict_expert,
                                dec.codes,
                                dst_bundle,
                                now_ns,
                            )?;
                            self.policy.mark_in_flight(
                                dec.layer_id,
                                dec.promote_expert,
                                dec.evict_expert,
                            );
                            self.telemetry.swaps_requested += 1;
                            summary.swaps_requested += 1;
                            self.next_order_ns = Some(self.controls.next_order(self.next_order_ns, now_ns));
                            if self.trace.is_some() {
                                self.times.insert(promo_id, SwapTimes { ordered_ns: now_ns, ..Default::default() });
                                // Failed pulls leave their entry behind; the oldest go.
                                if self.times.len() > 256 { self.times.pop_first(); }
                            }
                        }
                        Err(PullError::Down) => {
                            // MANDATORY #1518 SEAM RULE #1: `PullError::Down` means the transport is
                            // down — fall back cleanly to static residency without crashing serving!
                            self.master.release_unused_bundle(dec.layer_id, dst_bundle)?;
                            self.transport_down = true;
                            self.telemetry.transport_down_events += 1;
                            tracing::warn!(
                                layer_id = dec.layer_id,
                                expert_id = dec.promote_expert,
                                "online expert cache: #1518 pull transport reported Down; falling back to static residency"
                            );
                            break;
                        }
                        Err(PullError::Unknown(_) | PullError::Range | PullError::Full) => {
                            self.master.release_unused_bundle(dec.layer_id, dst_bundle)?;
                            if matches!(req, Err(PullError::Unknown(_))) {
                                self.policy.abort_promotion(
                                    dec.layer_id,
                                    dec.promote_expert,
                                    dec.evict_expert,
                                    Some(now_ns),
                                );
                            }
                        }
                    }
                }
            }
        }

        self.spent.select = self.clock() - advanced;
        summary.epoch = self.master.global_epoch();
        summary.ready_commits_pending = self.ready_commits.len();
        summary.map_pinned = self.is_map_pinned();
        summary.transport_down = self.transport_down;
        Ok(summary)
    }

    fn quarantine_cancelling_slot(
        &mut self,
        slot: usize,
        layer_id: usize,
        promote_expert: usize,
        evict_expert: usize,
        dst_bundle: SlotBundle,
        reason: &'static str,
    ) -> Result<()> {
        tracing::error!(
            slot,
            layer_id,
            promote_expert,
            reason,
            "online expert cache: permanently quarantining Cancelling staging slot until process exit"
        );
        self.staging.quarantine(slot, reason)?;
        self.telemetry.slots_quarantined += 1;
        // GPU repack never started for a `Cancelling` pull, so `dst_bundle` was never written.
        self.master.release_unused_bundle(layer_id, dst_bundle)?;
        self.policy
            .abort_promotion(layer_id, promote_expert, evict_expert, None);
        Ok(())
    }
}

#[cfg(test)]
mod tests;
