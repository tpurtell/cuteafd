//! Shared `#1520` Step 3 online step-boundary lossless expert cache subsystem.
//!
//! Coordinates:
//! - [`route_observer::WaveRouteObserver`]: lock-free distinct-expert & hot/cold telemetry recorded
//!   on the Spark exchange worker thread after RDMA dispatch.
//! - [`finish::FinishClock`]: when card and Sparks were done with each decode wave, for the balancing loop.
//! - `decode_share`: which residents the card computes in decode, from those times.
//! - [`policy::AdaptivePerLayerPolicy`]: proven Arm 3 adaptive per-layer hot-expert controller
//!   (dual-timescale EWMA, hysteresis, hold age, `SLOT_ABI_VERSION = 1` `<= 511` cap, planar pool
//!   matching, deterministic tie-breaking).
//! - [`epoch::ReaderEpochTracker`], [`epoch::StagingAllocator`], [`epoch::MasterResidentTable`]:
//!   epoch-fenced slot retirement (`None` idle lanes, zero `stream.drain()` stalls), `#1518` seam
//!   safety (`Failed(Link)` != transport down, `Cancelling` never reused until terminal, permanent
//!   quarantine on unproven drain), and complete-layer table synchronization.
//! - [`fitq2_repack::Fitq2RepackPlan`]: zero-custom-kernel async DMA `TP-Spark -> TP-RTX` repack.

pub mod boundary;
pub mod control;
mod decode_share;
pub mod driver;
pub mod epoch;
pub mod finish;
pub mod fitq2_repack;
pub mod nvfp4_repack;
mod inverse;
pub use inverse::ResidentInverse;
mod partial;
mod prefill_share;
mod save_use;
pub(crate) mod steering;
pub mod policy;
pub mod route_observer;
#[cfg(any(test, feature = "test-support"))]
pub mod test_pull_harness;
pub mod trace;

pub use boundary::{Boundary, Next};
pub use driver::{CardStepStreams, ExpertMapState, OnlineStepDriver, MAX_CARD_READER_STREAMS};
pub use epoch::{
    CardTransferState, LayerResidentState, MapPinId, MasterLayerInit, MasterResidentTable,
    PromotionId, ReaderEpochTracker, RetiringBundle, SlotBundle, StagingAllocator,
    StagingSlotState, SwapEpoch,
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
pub use partial::{CardLayers, PartialExpertCache};
pub use prefill_share::{in_online_step, PrefillShare, PrefillSplit, SplitWave};
pub use policy::{
    AdaptivePerLayerPolicy, ExpertCodePair, LayerPolicySpec, OnlinePolicyConfig, ServedNs, SwapDecision, SwapValue,
};
pub use route_observer::{RouteDeltaBatch, WaveRouteObserver};
pub use save_use::FixedMapUse;

use crate::shared::experts::pull::{now_ns, ExpertKey, Failure, PullError, Share, State, Ticket, CARDS};
use crate::shared::experts::pull_transport::{AreaLease, PullTransport};
use crate::shared::memory::device::Device;
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary};
use cuteafd_loader_placement::formats::fitq2::routed_shard;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ffi::c_void;
use std::sync::Arc;
use std::time::Duration;

/// How soon an idle server looks again at a repack that is running: its end does not ring. One takes about 50 us, and the
/// scheduler's timer counts in milliseconds.
const REPACK_LOOK: Duration = Duration::from_millis(1);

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

/// Swaps committed so far, by layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerSwaps([u32; Self::LAYERS]);

impl LayerSwaps {
    /// More than any family has.
    const LAYERS: usize = 128;
    pub fn of(&self, layer: usize) -> u32 { self.0[layer] }
}

impl Default for LayerSwaps {
    fn default() -> Self { Self([0; Self::LAYERS]) }
}

/// Structured telemetry exported by [`OnlineSwapCoordinator`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OnlineCacheTelemetry {
    pub swaps_requested: u64,
    pub swaps_committed: u64,
    pub layer_swaps: LayerSwaps,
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
    /// Boundaries at which the card was given other residents to compute in decode.
    pub decode_shares_committed: u64,
    /// Decode waves of which the card and the Sparks each computed a part, with both finish times known, and those of them with
    /// the Sparks last. Only a driver knows them.
    pub split_waves: u64,
    pub sparks_last: u64,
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

/// Summary returned by one step-boundary [`OnlineSwapCoordinator::tick`],
/// [`OnlineSwapCoordinator::pump_transfers`], or [`OnlineSwapCoordinator::land_transfers`] call.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TickSummary {
    pub steps_retired: usize,
    pub bundles_reclaimed: usize,
    pub swaps_committed: usize,
    pub swaps_deferred: usize,
    pub swaps_requested: usize,
    /// Chosen experts that were put off before a transfer of theirs began.
    pub swaps_refused: usize,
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
    fn card_count(&self) -> usize {
        1
    }
    fn shares(&self, key: ExpertKey) -> Result<Vec<Share>, PullError>;
    fn request(&self, key: ExpertKey, offset: u64) -> Result<Ticket, PullError>;
    /// Pull ONLY the physical Spark `ranks` (strictly ascending) into `card`'s pull area at
    /// `offset`. Single-card implementations default `card == 0` to [`Self::request`].
    fn request_on_card(
        &self,
        key: ExpertKey,
        card: u8,
        offset: u64,
        _ranks: &[u8],
    ) -> Result<Ticket, PullError> {
        if card == 0 {
            self.request(key, offset)
        } else {
            Err(PullError::Range)
        }
    }
    fn state(&self, ticket: Ticket) -> State;
    fn cancel(&self, ticket: Ticket);
    fn close(&self, ticket: Ticket);
    /// When an ended ticket got there, for the trace (0: not known).
    fn ended_ns(&self, _ticket: Ticket) -> u64 { 0 }
}

/// Production [`ExpertPullClient`] backed by `#1518`'s [`PullTransport`] across `1..=2` RTX cards.
pub struct PullTransportClient<'a> {
    transport: PullTransport<'a>,
    cards: Vec<u8>,
    spark_world: usize,
    /// Keeps every attached card's area lease alive alongside the transport.
    areas: Vec<AreaLease<'a>>,
}

impl<'a> PullTransportClient<'a> {
    pub fn new(transport: PullTransport<'a>, card: u8, spark_world: usize) -> Result<Self> {
        ensure!(spark_world > 0, "PullTransportClient requires spark_world > 0");
        let area = transport
            .area(card)
            .map_err(|e| anyhow::anyhow!("acquiring pull area lease for card {card}: {e}"))?;
        Ok(Self {
            transport,
            cards: vec![card],
            spark_world,
            areas: vec![area],
        })
    }

    pub fn new_multi(
        transport: PullTransport<'a>,
        card_count: usize,
        spark_world: usize,
    ) -> Result<Self> {
        ensure!(
            (1..=CARDS).contains(&card_count) && spark_world > 0,
            "PullTransportClient requires 1..={CARDS} cards and spark_world > 0 (got {card_count}, {spark_world})"
        );
        let mut cards = Vec::with_capacity(card_count);
        let mut areas = Vec::with_capacity(card_count);
        for c in 0..card_count {
            let card = u8::try_from(c)?;
            let area = transport
                .area(card)
                .map_err(|e| anyhow::anyhow!("acquiring pull area lease for card {card}: {e}"))?;
            cards.push(card);
            areas.push(area);
        }
        Ok(Self {
            transport,
            cards,
            spark_world,
            areas,
        })
    }

    pub fn area_lease(&self) -> AreaLease<'a> {
        self.areas[0].clone()
    }

    pub fn area_leases(&self) -> Vec<AreaLease<'a>> {
        self.areas.clone()
    }

    pub fn transport(&self) -> &PullTransport<'a> {
        &self.transport
    }
}

impl ExpertPullClient for PullTransportClient<'_> {
    fn spark_world(&self) -> usize {
        self.spark_world
    }

    fn card_count(&self) -> usize {
        self.cards.len()
    }

    fn shares(&self, key: ExpertKey) -> Result<Vec<Share>, PullError> {
        self.transport.shares(key).map(|s| s.to_vec())
    }

    fn request(&self, key: ExpertKey, offset: u64) -> Result<Ticket, PullError> {
        self.transport.request(key, self.cards[0], offset)
    }

    fn request_on_card(
        &self,
        key: ExpertKey,
        card: u8,
        offset: u64,
        ranks: &[u8],
    ) -> Result<Ticket, PullError> {
        let &transport_card = self.cards.get(card as usize).ok_or(PullError::Range)?;
        self.transport
            .request_ranks(key, transport_card, offset, ranks)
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
pub trait RepackExecutor<P = Fitq2RepackPlan> {
    /// Start asynchronous repack copies for `plan` from staging `slot` at byte `slot_offset`.
    /// Returns a fence identifier polled via non-blocking [`Self::poll_repack`].
    fn start_repack(
        &mut self,
        slot: usize,
        slot_offset: u64,
        plan: &P,
    ) -> std::result::Result<u64, RepackStartError>;

    /// Start asynchronous repack copies on logical `card` (`0..CARDS`). Single-card executors
    /// default `card == 0` to [`Self::start_repack`].
    fn start_repack_on_card(
        &mut self,
        card: usize,
        slot: usize,
        slot_offset: u64,
        plan: &P,
    ) -> std::result::Result<u64, RepackStartError> {
        if card == 0 {
            self.start_repack(slot, slot_offset, plan)
        } else {
            Err(RepackStartError::PreEnqueue(anyhow::anyhow!(
                "RepackExecutor does not support card {card}"
            )))
        }
    }

    /// Non-blocking completion query for `fence_id`. Never synchronizes or blocks!
    fn poll_repack(&mut self, fence_id: u64) -> Result<bool>;

    /// Card time of the finished repack that used `slot`; `None` without the trace.
    fn repack_us(&self, _slot: usize) -> Option<f64> { None }

    /// Card time of the finished repack on `card` that used `slot`; `None` without the trace.
    fn repack_us_on_card(&self, card: usize, slot: usize) -> Option<f64> {
        (card == 0).then(|| self.repack_us(slot)).flatten()
    }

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

/// One format per executor. The cache owns streams, event lifetimes and quarantine.
/// A backend validates the move before launch, and may check asynchronous status
/// only once the slot event has completed.
pub(crate) trait CardRepack {
    type Plan;
    fn pull_bytes(plan: &Self::Plan, rank: usize, world: usize) -> Result<usize>;
    fn prepare<'b>(
        &'b mut self,
        device: Device<'b>,
        staging: CuteafdDeviceBuffer,
        slot: usize,
        plan: &'b Self::Plan,
    ) -> Result<impl FnOnce(*mut c_void) -> Result<()> + 'b>;
    fn complete(&self, _slot: usize) -> Result<()> { Ok(()) }
}

impl CardRepack for BTreeMap<usize, Fitq2LayerDeviceTarget> {
    type Plan = Fitq2RepackPlan;

    fn pull_bytes(plan: &Self::Plan, rank: usize, world: usize) -> Result<usize> {
        ensure!(
            plan.target_world == world && plan.target_rank == rank,
            "repack plan rank {}/{} disagrees with card {rank}/{world}",
            plan.target_rank, plan.target_world
        );
        Ok(plan.total_pull_bytes)
    }

    fn prepare<'b>(
        &'b mut self,
        device: Device<'b>,
        staging: CuteafdDeviceBuffer,
        _slot: usize,
        plan: &'b Self::Plan,
    ) -> Result<impl FnOnce(*mut c_void) -> Result<()> + 'b> {
        let target = self.get(&plan.layer_id)
            .with_context(|| format!("missing Fitq2LayerDeviceTarget for layer {}", plan.layer_id))?;
        // SAFETY: the executor retains the leased source and destination owners
        // through completion and invokes the closure on this card's stream.
        Ok(move |stream| unsafe { plan.enqueue_gpu(device.library, staging, target, stream) })
    }
}

/// Per-card construction parameters for [`GpuRepackExecutor::new_multi_card`].
pub struct GpuCardRepackSpec<'a, T = BTreeMap<usize, Fitq2LayerDeviceTarget>> {
    pub device_id: i32,
    pub area: Option<AreaLease<'a>>,
    pub dest_owners: Vec<Box<dyn RepackDestOwner + 'a>>,
    pub targets: T,
}

struct GpuCardRepack<'a, T = BTreeMap<usize, Fitq2LayerDeviceTarget>> {
    library: &'a NativeLibrary,
    device_id: i32,
    repack_stream: *mut c_void,
    slot_events: Vec<*mut c_void>,
    /// Per slot, start and end of its repack; empty without the trace.
    /// Start and end event of every slot, one after the other.
    slot_timers: Vec<*mut c_void>,
    /// Retains both `experts/pull-area` AND owning destination weight-arena handles until
    /// `repack_stream` is proven quiescent in `Drop`.
    owners: Option<RepackOwnerHold<'a>>,
    targets: Option<T>,
    busy: Vec<bool>,
}

impl<'a, T> GpuCardRepack<'a, T> {
    fn new(
        library: &'a NativeLibrary,
        spec: GpuCardRepackSpec<'a, T>,
        slot_count: usize,
    ) -> Result<Self> {
        let dev = Device {
            library,
            id: spec.device_id,
        };
        let (repack_stream, slot_events) = dev.run(|| {
            let repack_stream = library.cuda_stream_create_named("expert-repack")?;
            let mut slot_events = Vec::with_capacity(slot_count);
            for _ in 0..slot_count {
                match library.cuda_event_create_ordering() {
                    Ok(ev) => slot_events.push(ev),
                    Err(err) => {
                        for ev in slot_events {
                            // SAFETY: newly created unused events on `dev`.
                            let _ = unsafe { library.cuda_event_destroy(ev) };
                        }
                        // SAFETY: newly created unused stream on `dev`.
                        let _ = unsafe { library.cuda_stream_destroy(repack_stream) };
                        return Err(err);
                    }
                }
            }
            Ok((repack_stream, slot_events))
        })?;
        let mut card = Self {
            library,
            device_id: spec.device_id,
            repack_stream,
            slot_events,
            slot_timers: Vec::new(),
            owners: Some(RepackOwnerHold::new(spec.area, spec.dest_owners)),
            targets: Some(spec.targets),
            busy: vec![false; slot_count],
        };
        if trace::get().is_some() {
            // Each handle belongs to `card` at once, so a later failure destroys it on `dev`.
            dev.run(|| {
                for _ in 0..2 * slot_count {
                    card.slot_timers.push(library.cuda_event_create()?);
                }
                Ok(())
            })?;
        }
        Ok(card)
    }

    fn drain_shutdown(&self) -> Result<()> {
        Device {
            library: self.library,
            id: self.device_id,
        }
        // SAFETY: `repack_stream` belongs to this card and is live until `Drop`.
        .run(|| unsafe { self.library.cuda_stream_synchronize(self.repack_stream) })
    }
}

impl<T> Drop for GpuCardRepack<'_, T> {
    fn drop(&mut self) {
        // Drain all async repacks on this card's device before releasing events, stream, pull area
        // lease, and destination weight-arena owners. On unproven drain, permanently retain BOTH
        // pull source and destination owners so GPU DMA cannot UAF freed CUDA memory!
        let dev = Device {
            library: self.library,
            id: self.device_id,
        };
        let drained = dev.run(|| unsafe { self.library.cuda_stream_synchronize(self.repack_stream) });
        let owners_released = self
            .owners
            .take()
            .map_or(drained.is_ok(), |owners| owners.finish(drained));
        if !owners_released {
            // Native backends may own weights and status buffers used by queued DMA.
            std::mem::forget(self.targets.take());
            return;
        }
        let _ = dev.run(|| {
            for event in self.slot_events.drain(..).chain(self.slot_timers.drain(..)) {
                // SAFETY: repack stream proven quiescent above on `dev`.
                let _ = unsafe { self.library.cuda_event_destroy(event) };
            }
            // SAFETY: repack stream proven quiescent above on `dev`.
            let _ = unsafe { self.library.cuda_stream_destroy(self.repack_stream) };
            Ok(())
        });
    }
}

/// Production GPU repack executor running asynchronous copies or native kernels on each
/// card's dedicated non-blocking `repack_stream` (`1..=2` RTX cards) with one ordering event per
/// staging slot per card.
pub struct GpuRepackExecutor<'a, T = BTreeMap<usize, Fitq2LayerDeviceTarget>> {
    cards: Vec<GpuCardRepack<'a, T>>,
    next_fence_id: u64,
    active_fences: BTreeMap<u64, (usize, usize)>,
}

impl<'a> GpuRepackExecutor<'a> {
    pub fn new(
        library: &'a NativeLibrary,
        area: Option<AreaLease<'a>>,
        dest_owners: Vec<Box<dyn RepackDestOwner + 'a>>,
        targets: BTreeMap<usize, Fitq2LayerDeviceTarget>,
        slot_count: usize,
    ) -> Result<Self> {
        let device_id = targets
            .values()
            .next()
            .map(|t| t.descriptor_map.device_id)
            .or_else(|| area.as_ref().map(|a| a.buffer().device_id))
            .unwrap_or(0);
        Self::new_multi_card(
            library,
            vec![GpuCardRepackSpec {
                device_id,
                area,
                dest_owners,
                targets,
            }],
            slot_count,
        )
    }

    pub fn new_multi_card(
        library: &'a NativeLibrary,
        specs: Vec<GpuCardRepackSpec<'a>>,
        slot_count: usize,
    ) -> Result<Self> {
        for spec in &specs {
            ensure!(
                spec.targets.is_empty() || !spec.dest_owners.is_empty(),
                "GpuRepackExecutor card {} requires owning destination weight-arena handles whenever targets are present",
                spec.device_id
            );
            for (&layer_id, target) in &spec.targets {
                ensure!(
                    target.descriptor_map.device_id == spec.device_id,
                    "GpuRepackExecutor card {} layer {layer_id} target sits on device {}",
                    spec.device_id,
                    target.descriptor_map.device_id
                );
            }
        }
        Self::from_cards(library, specs, slot_count)
    }

    pub fn target(&self, layer_id: usize) -> Option<&Fitq2LayerDeviceTarget> {
        self.target_on_card(0, layer_id)
    }

    pub fn target_on_card(&self, card: usize, layer_id: usize) -> Option<&Fitq2LayerDeviceTarget> {
        self.cards.get(card)?.targets.as_ref()?.get(&layer_id)
    }
}

impl<'a, T> GpuRepackExecutor<'a, T> {
    pub(crate) fn from_cards(
        library: &'a NativeLibrary,
        specs: Vec<GpuCardRepackSpec<'a, T>>,
        slot_count: usize,
    ) -> Result<Self> {
        ensure!(slot_count > 0, "GpuRepackExecutor requires slot_count > 0");
        ensure!(
            !specs.is_empty() && specs.len() <= CARDS,
            "GpuRepackExecutor requires 1..={CARDS} cards (got {})",
            specs.len()
        );
        let mut cards = Vec::with_capacity(specs.len());
        for spec in specs {
            cards.push(GpuCardRepack::new(library, spec, slot_count)?);
        }
        Ok(Self {
            cards,
            next_fence_id: 1,
            active_fences: BTreeMap::new(),
        })
    }

    pub fn card_count(&self) -> usize {
        self.cards.len()
    }

    /// Synchronize every card's repack stream during orderly shutdown before tearing down device arenas.
    pub fn drain_shutdown(&self) -> Result<()> {
        let mut first_err: Option<anyhow::Error> = None;
        for card in &self.cards {
            if let Err(err) = card.drain_shutdown() {
                if first_err.is_none() {
                    first_err = Some(err);
                } else {
                    tracing::error!(device = card.device_id, %err, "online expert repack shutdown drain failed");
                }
            }
        }
        match first_err {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }
}

impl<T: CardRepack> RepackExecutor<T::Plan> for GpuRepackExecutor<'_, T> {
    fn start_repack(
        &mut self,
        slot: usize,
        slot_offset: u64,
        plan: &T::Plan,
    ) -> std::result::Result<u64, RepackStartError> {
        self.start_repack_on_card(0, slot, slot_offset, plan)
    }

    fn start_repack_on_card(
        &mut self,
        card_idx: usize,
        slot: usize,
        slot_offset: u64,
        plan: &T::Plan,
    ) -> std::result::Result<u64, RepackStartError> {
        let card_count = self.cards.len();
        let Some(card) = self.cards.get_mut(card_idx) else {
            return Err(RepackStartError::PreEnqueue(anyhow::anyhow!(
                "invalid repack card {card_idx} (cards={card_count})"
            )));
        };
        let bytes = T::pull_bytes(plan, card_idx, card_count).map_err(RepackStartError::PreEnqueue)?;
        let Some(area) = card.owners.as_ref().and_then(RepackOwnerHold::area) else {
            return Err(RepackStartError::PreEnqueue(anyhow::anyhow!(
                "no pull area lease attached on card {card_idx}"
            )));
        };
        let Some(&event) = card.slot_events.get(slot) else {
            return Err(RepackStartError::PreEnqueue(anyhow::anyhow!(
                "invalid repack staging slot {slot}"
            )));
        };
        if card.busy[slot] {
            return Err(RepackStartError::PreEnqueue(anyhow::anyhow!(
                "repack staging slot {slot} already in use on card {card_idx}"
            )));
        }
        let base = area.buffer();
        if base.device_id != card.device_id {
            return Err(RepackStartError::PreEnqueue(anyhow::anyhow!(
                "pull area lease on card {card_idx} sits on device {} != {}",
                base.device_id,
                card.device_id
            )));
        }
        let offset = match usize::try_from(slot_offset) {
            Ok(v) => v,
            Err(e) => return Err(RepackStartError::PreEnqueue(e.into())),
        };
        if offset
            .checked_add(bytes)
            .is_none_or(|end| end > base.bytes)
        {
            return Err(RepackStartError::PreEnqueue(anyhow::anyhow!(
                "repack card {card_idx} pull slot {slot} [{offset}..+{}] exceeds area {}",
                bytes,
                base.bytes
            )));
        }
        // SAFETY: checked subrange of the live leased pull area on `card.device_id`.
        let pull_slot = CuteafdDeviceBuffer {
            ptr: unsafe { base.ptr.cast::<u8>().add(offset).cast() },
            bytes,
            ..base
        };
        let timer = card
            .slot_timers
            .get(2 * slot..2 * slot + 2)
            .map(|pair| [pair[0], pair[1]]);
        let dev = Device {
            library: card.library,
            id: card.device_id,
        };
        let launch = card.targets.as_mut().expect("live card").prepare(dev, pull_slot, slot, plan)
            .map_err(RepackStartError::PreEnqueue)?;
        let mut enqueued = false;
        let launch_res = dev.run(|| {
            if let Some([start, _]) = timer {
                // SAFETY: live timing event and stream on `dev`.
                unsafe { card.library.cuda_event_record(start, card.repack_stream)? };
            }
            // Once `enqueue_gpu` starts issuing async copies, any subsequent error (including
            // `cuda_event_record` failure) MUST be treated as PostEnqueue so the caller quarantines!
            enqueued = true;
            card.busy[slot] = true;
            launch(card.repack_stream)?;
            if let Some([_, end]) = timer {
                // SAFETY: live timing event and stream on `dev`.
                unsafe { card.library.cuda_event_record(end, card.repack_stream)? };
            }
            // SAFETY: `event` and `repack_stream` belong to `card` on `dev`.
            unsafe { card.library.cuda_event_record(event, card.repack_stream)? };
            Ok(())
        });
        if let Err(err) = launch_res {
            return Err(if enqueued {
                RepackStartError::PostEnqueue(err)
            } else {
                RepackStartError::PreEnqueue(err)
            });
        }
        let fence_id = self.next_fence_id;
        self.next_fence_id = self.next_fence_id.wrapping_add(1).max(1);
        self.active_fences.insert(fence_id, (card_idx, slot));
        Ok(fence_id)
    }

    fn poll_repack(&mut self, fence_id: u64) -> Result<bool> {
        let &(card_idx, slot) = self
            .active_fences
            .get(&fence_id)
            .with_context(|| format!("unknown repack fence_id {fence_id}"))?;
        let card = &self.cards[card_idx];
        let event = card.slot_events[slot];
        let ready = Device {
            library: card.library,
            id: card.device_id,
        }
        // SAFETY: event is live on `card.device_id`.
        .run(|| unsafe { card.library.cuda_event_query(event) })?;
        if ready {
            card.targets.as_ref().expect("live card").complete(slot)?;
            self.cards[card_idx].busy[slot] = false;
            self.active_fences.remove(&fence_id);
        }
        Ok(ready)
    }

    fn repack_us(&self, slot: usize) -> Option<f64> {
        self.repack_us_on_card(0, slot)
    }

    fn repack_us_on_card(&self, card_idx: usize, slot: usize) -> Option<f64> {
        let card = self.cards.get(card_idx)?;
        let &[start, end] = card.slot_timers.get(2 * slot..2 * slot + 2)? else {
            return None;
        };
        Device {
            library: card.library,
            id: card.device_id,
        }
        // SAFETY: the slot's repack completed, so both events did.
        .run(|| unsafe { card.library.cuda_event_elapsed_ms(start, end) })
        .ok()
        .map(|ms| f64::from(ms) * 1e3)
    }

    fn drain_repack_fallback(&mut self, fence_id: u64) -> Result<()> {
        let &(card_idx, slot) = self
            .active_fences
            .get(&fence_id)
            .with_context(|| format!("unknown repack fence_id {fence_id}"))?;
        let card = &self.cards[card_idx];
        Device {
            library: card.library,
            id: card.device_id,
        }
        // SAFETY: live repack stream on `card.device_id`.
        .run(|| unsafe { card.library.cuda_stream_synchronize(card.repack_stream) })?;
        self.cards[card_idx].busy[slot] = false;
        self.active_fences.remove(&fence_id);
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct MultiCardSlotTransfer {
    promotion_id: PromotionId,
    layer_id: usize,
    promote_expert: usize,
    evict_expert: usize,
    pool: policy::SwapPoolKey,
    dst_bundle: SlotBundle,
    started_ns: u64,
    aborting: bool,
    cooldown_on_abort: bool,
    /// Per-card physical Spark ranks requested on card `c`.
    card_ranks: Vec<Vec<u8>>,
    /// Per-card transfer state (`len == card_count`).
    cards: Vec<CardTransferState>,
    card_landed_ns: Vec<u64>,
    card_repack_bytes: Vec<u64>,
    card_repack_us: Vec<Option<f64>>,
}

impl MultiCardSlotTransfer {
    fn summary_state(&self) -> StagingSlotState {
        for &state in &self.cards {
            if let CardTransferState::AbortingRepack { repack_fence_id } = state {
                return StagingSlotState::AbortingRepack {
                    promotion_id: self.promotion_id,
                    layer_id: self.layer_id,
                    promote_expert: self.promote_expert,
                    evict_expert: self.evict_expert,
                    dst_bundle: self.dst_bundle,
                    repack_fence_id,
                };
            }
        }
        for &state in &self.cards {
            if let CardTransferState::Cancelling { ticket, since_ns } = state {
                return StagingSlotState::Cancelling {
                    promotion_id: self.promotion_id,
                    ticket,
                    layer_id: self.layer_id,
                    promote_expert: self.promote_expert,
                    evict_expert: self.evict_expert,
                    dst_bundle: self.dst_bundle,
                    since_ns,
                };
            }
        }
        for &state in &self.cards {
            if let CardTransferState::Pulling { ticket } = state {
                return StagingSlotState::Pulling {
                    promotion_id: self.promotion_id,
                    ticket,
                    layer_id: self.layer_id,
                    promote_expert: self.promote_expert,
                    evict_expert: self.evict_expert,
                    pool: self.pool,
                    dst_bundle: self.dst_bundle,
                    started_ns: self.started_ns,
                };
            }
        }
        for &state in &self.cards {
            if let CardTransferState::Repacking { repack_fence_id } = state {
                return StagingSlotState::Repacking {
                    promotion_id: self.promotion_id,
                    layer_id: self.layer_id,
                    promote_expert: self.promote_expert,
                    evict_expert: self.evict_expert,
                    pool: self.pool,
                    dst_bundle: self.dst_bundle,
                    repack_fence_id,
                };
            }
        }
        // Only reachable transiently while a peer card is still resolving.
        StagingSlotState::Free
    }
}

/// Validate the catalog both before posting a pull and after landing. Compact
/// exports omit empty shards. Restore their TP positions for the copy planner
/// while keeping only actual senders in the ordered transport request.
#[allow(clippy::too_many_arguments)]
fn plan_card_pull(
    layer: &LayerResidentState,
    target: &Fitq2TargetGeometry,
    spark_world: usize,
    routed_tp: usize,
    expert: usize,
    codes: ExpertCodePair,
    dst: SlotBundle,
    shares: &[Share],
) -> Result<(Vec<u8>, Fitq2RepackPlan)> {
    ensure!(
        (1..=cuteafd_core::MAX_SPARK_WORLD).contains(&spark_world)
            && routed_tp > 0 && spark_world % routed_tp == 0,
        "invalid Spark pull topology"
    );
    let group = cuteafd_core::tp_units::fitq_expert_group(
        expert, target.experts, spark_world / routed_tp,
    ).map_err(|err| anyhow::anyhow!("invalid Spark pull expert group: {err}"))?;
    let base = group.ep_rank * routed_tp;
    let compact = layer.is_compact();
    let overlap = if compact {
        0..routed_tp
    } else {
        ensure!(shares.len() == routed_tp, "incomplete uniform pull catalog");
        fitq2_overlapping_spark_tp_ranks(
            target.global_intermediate, routed_tp,
            target.intermediate_offset, target.local_intermediate,
        )?
    };
    let mut sizes = vec![0; overlap.len()];
    let mut ranks = Vec::with_capacity(overlap.len());
    let mut next = base;
    for share in shares {
        let rank = usize::from(share.rank);
        ensure!(
            rank >= next && rank < base + routed_tp && share.bytes > 0,
            "invalid or unordered Spark pull rank {rank} for EP group {}", group.ep_rank
        );
        next = rank + 1;
        let tp = rank - base;
        if overlap.contains(&tp) {
            sizes[tp - overlap.start] = share.bytes as usize;
            ranks.push(share.rank);
        }
    }
    let plan = if compact {
        Fitq2RepackPlan::build_compact(layer, routed_tp, expert, dst, &sizes)?
    } else {
        Fitq2RepackPlan::build(target, routed_tp, expert, codes, dst, &sizes)?
    };
    Ok((ranks, plan))
}

/// Complete step-boundary online expert swap coordinator unifying Arm 3 policy, epoch-fenced slot
/// retirement, `#1518` seam-safe staging management, and async FITQ 2.0 repacking across `1..=2`
/// RTX cards under one authoritative logical [`SwapEpoch`].
pub struct OnlineSwapCoordinator<C: ExpertPullClient, R: RepackExecutor> {
    policy: AdaptivePerLayerPolicy,
    master: MasterResidentTable,
    epochs: ReaderEpochTracker,
    staging: StagingAllocator,
    /// Per-card target geometry (`len in 1..=CARDS`).
    targets: Vec<BTreeMap<usize, Fitq2TargetGeometry>>,
    /// Per-slot multi-card transfer state (`len == staging.slot_count()`).
    slot_transfers: Vec<Option<MultiCardSlotTransfer>>,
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
    policy_clock: PolicyClock,
    /// Use was counted since the policy last found nothing to move, or a goal was reached: an idle server has something to choose.
    unsettled: bool,
    /// No decode step has ended since the last pause: nothing is ordered for a request that is only beginning.
    no_step_yet: bool,
    /// What the policy doesn't try again in this pause: (layer, expert) whose transfer failed or was refused, and the groups of Sparks that
    /// left one unfinished. Each further try of those could take a second, and thousands may be wanted.
    failed: BTreeSet<(usize, usize)>,
    silent_groups: BTreeSet<usize>,
    spent: TickParts,
}

/// Runs the policy's clock: real time without the pauses in which no request was served.
#[derive(Default)]
struct PolicyClock {
    /// What the pauses before this one took.
    paused_ns: u64,
    /// When the pause began that lasts.
    stopped_ns: Option<u64>,
}

impl PolicyClock {
    /// Whether it ran until now.
    fn stop(&mut self, now_ns: u64) -> bool {
        let ran = self.stopped_ns.is_none();
        self.stopped_ns.get_or_insert(now_ns);
        ran
    }
    fn go_on(&mut self, now_ns: u64) {
        if let Some(stopped) = self.stopped_ns.take() { self.paused_ns += now_ns.saturating_sub(stopped); }
    }
    fn at(&self, now_ns: u64) -> ServedNs { ServedNs(self.stopped_ns.unwrap_or(now_ns).saturating_sub(self.paused_ns)) }
}

/// What a boundary lies behind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Behind {
    /// A decode step: its use counts, decisions come at their interval, and swaps are watched for their worth.
    Decode,
    Prefill,
    /// Nothing: no request is served. The policy's clock stands still, and an order waits for no interval.
    Pause,
}

/// What a boundary does besides moving the transfers and repacks under way on.
#[derive(Clone, Copy)]
struct Doing<'g> {
    /// Ready swaps and the decode sets asked for change the map, unless a round holds it.
    commit: bool,
    /// The decode sets are among that.
    share: bool,
    behind: Behind,
    order: Order<'g>,
}

/// Where new swaps come from.
#[derive(Clone, Copy)]
enum Order<'g> {
    Nothing,
    Policy,
    /// The controller's goal.
    Goal(&'g control::Controller),
}

impl<'g> Order<'g> {
    fn by(controller: &'g control::Controller) -> Self {
        match (controller.allows_new_swaps(), controller.is_moving_to_goal()) {
            (false, _) => Self::Nothing,
            (true, false) => Self::Policy,
            (true, true) => Self::Goal(controller),
        }
    }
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
        Self::new_multi_card(
            config,
            master,
            vec![targets],
            num_lanes,
            staging_slots,
            vec![slot_stride_bytes],
            spark_world,
            pull,
            repack,
            start_ns,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_multi_card(
        config: OnlinePolicyConfig,
        master: MasterResidentTable,
        targets: Vec<BTreeMap<usize, Fitq2TargetGeometry>>,
        num_lanes: usize,
        staging_slots: usize,
        card_slot_strides: Vec<u64>,
        spark_world: usize,
        pull: Option<C>,
        repack: R,
        start_ns: u64,
    ) -> Result<Self> {
        ensure!(
            master.spark_pool_mode().is_complete(),
            "capped Spark paging awaits writeback qualification"
        );
        ensure!(spark_world > 0, "OnlineSwapCoordinator requires spark_world > 0");
        ensure!(master.layers().all(|(layer, _)| *layer < LayerSwaps::LAYERS), "a layer beyond the {} that swaps are counted for", LayerSwaps::LAYERS);
        let card_count = targets.len();
        ensure!(
            (1..=CARDS).contains(&card_count),
            "OnlineSwapCoordinator requires 1..={CARDS} cards (got {card_count})"
        );
        ensure!(
            card_slot_strides.len() == card_count,
            "card_slot_strides len {} != card_count {card_count}",
            card_slot_strides.len()
        );
        if let Some(p) = &pull {
            ensure!(
                p.card_count() == card_count,
                "pull client card_count {} != coordinator card_count {card_count}",
                p.card_count()
            );
        }
        for (&layer_id, layer) in master.layers() {
            let mut ref_geom: Option<&Fitq2TargetGeometry> = None;
            for (card, card_targets) in targets.iter().enumerate() {
                let target = card_targets.get(&layer_id).with_context(|| {
                    format!("missing Fitq2TargetGeometry for online partial layer {layer_id} on card {card}")
                })?;
                target.validate()?;
                if layer.is_compact() {
                    ensure!(
                        *target == Fitq2RepackPlan::compact_geometry(layer)?,
                        "layer {layer_id} compact target disagrees with staged geometry"
                    );
                }
                ensure!(
                    target.world == card_count && target.rank == card,
                    "layer {layer_id} card {card} target world/rank {}/{} != expected {card}/{card_count}",
                    target.rank,
                    target.world
                );
                let shard = routed_shard(target.global_intermediate, card_count, card).map_err(|err| {
                    anyhow::anyhow!(
                        "layer {layer_id} card {card} routed_shard(I={}, world={card_count}) failed: {err}",
                        target.global_intermediate
                    )
                })?;
                ensure!(
                    target.intermediate_offset == shard.first
                        && target.local_intermediate == shard.width,
                    "layer {layer_id} card {card} slice [{}..+{}) != canonical routed_shard [{}..+{})",
                    target.intermediate_offset,
                    target.local_intermediate,
                    shard.first,
                    shard.width
                );
                if let Some(r0) = ref_geom {
                    ensure!(
                        target.hidden == r0.hidden
                            && target.global_intermediate == r0.global_intermediate
                            && target.experts == r0.experts
                            && target.gated == r0.gated
                            && target.tile_order == r0.tile_order
                            && target.tiers == r0.tiers
                            && target.projection_counts == r0.projection_counts,
                        "layer {layer_id} card {card} geometry diverges from card 0"
                    );
                } else {
                    ref_geom = Some(target);
                }
            }
        }
        let specs = master.policy_specs();
        let policy = AdaptivePerLayerPolicy::new(config, &specs, ServedNs(start_ns))?;
        let epochs = ReaderEpochTracker::new(num_lanes)?;
        let staging = StagingAllocator::new_multi_card(staging_slots, card_slot_strides)?;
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
            slot_transfers: vec![None; staging_slots],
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
            policy_clock: PolicyClock::default(),
            unsettled: false,
            no_step_yet: false,
            failed: BTreeSet::new(),
            silent_groups: BTreeSet::new(),
            spent: TickParts::default(),
        })
    }

    pub fn card_count(&self) -> usize {
        self.targets.len()
    }

    pub fn slot_card_states(&self, slot: usize) -> Option<&[CardTransferState]> {
        self.slot_transfers
            .get(slot)?
            .as_ref()
            .map(|t| t.cards.as_slice())
    }

    pub fn set_cancelling_quarantine_ns(&mut self, timeout_ns: u64) {
        self.cancelling_quarantine_ns = timeout_ns;
    }

    /// Configure expert-parallel / tensor-parallel Spark split (`ep_groups = spark_world / routed_tp`).
    /// For pure TP (`EP1 x TP{spark_world}`), `routed_tp == spark_world`.
    /// Validates canonical H128 `routed_shard` overlap across every RTX card (`1..=2`, even and
    /// uneven intermediate splits).
    pub fn with_routed_tp(mut self, routed_tp: usize) -> Result<Self> {
        ensure!(
            routed_tp > 0 && self.spark_world % routed_tp == 0,
            "invalid online routed_tp {routed_tp} for spark_world {}",
            self.spark_world
        );
        let ep_groups = self.spark_world / routed_tp;
        for (card, card_targets) in self.targets.iter().enumerate() {
            for (&layer_id, target) in card_targets {
                ensure!(
                    cuteafd_core::tp_units::fitq_ep_group_size(target.experts, ep_groups, 0).is_ok(),
                    "online layer {layer_id} experts={} incompatible with ep_groups={ep_groups}",
                    target.experts
                );
                // Compact experts use rotated, potentially empty shards. Their
                // exact rank set is checked against each catalog by plan_card_pull.
                if self.master.layer(layer_id).is_some_and(LayerResidentState::is_compact) {
                    continue;
                }
                fitq2_overlapping_spark_tp_ranks(
                    target.global_intermediate,
                    routed_tp,
                    target.intermediate_offset,
                    target.local_intermediate,
                )
                .with_context(|| {
                    format!(
                        "online layer {layer_id} card {card} geometry (E={}, I={}) incompatible with EP{ep_groups}xTP{routed_tp}",
                        target.experts, target.global_intermediate
                    )
                })?;
            }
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
        self.master.cancel_promotion(ready.layer_id, ready.dst_bundle, ready.promotion_id)?;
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

    /// Whether the next tick chooses swaps; only then does it need the route deltas. Decisions are
    /// [`OnlinePolicyConfig::decide_every_ns`] apart, and one that is due waits while a landed expert is about to have its
    /// repack started: the slot is free in the tick after that, and the decision then fills it too instead of leaving it
    /// empty for an interval.
    ///
    /// This looks at the pulls before the tick does. A pull that completes in between has its repack started in the tick
    /// that decides. That slot then stays empty until the next decision; it is reused only after its repack's fence.
    pub fn decision_due(&self, now_ns: u64) -> bool { now_ns >= self.next_decision_ns && !self.repack_starts_next() }

    /// Whether an expert has landed on every card its swap waits for, so that the next tick starts its last repack. A swap
    /// is in this state for one tick at most: that tick turns its landed pulls into repacks or ends it. So a repack that
    /// hangs or fails never holds a decision back, and without a decision no new pull can land after those under way.
    fn repack_starts_next(&self) -> bool {
        let Some(pull) = &self.pull else { return false };
        self.slot_transfers.iter().flatten().any(|transfer| {
            let mut landed = false;
            transfer.cards.iter().all(|card| match *card {
                CardTransferState::Pulling { ticket } => {
                    let complete = pull.state(ticket) == State::Complete;
                    landed |= complete;
                    complete
                }
                CardTransferState::Repacking { .. } | CardTransferState::RepackReady => true,
                // The swap is being given up.
                _ => false,
            }) && landed
        })
    }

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
        self.commit_ready_swaps_inner(now_ns, true)
    }

    fn commit_ready_swaps_inner(&mut self, now_ns: u64, start_watch: bool) -> Result<usize> {
        if self.is_map_pinned() {
            return Ok(0);
        }
        let begun = self.clock();
        let served_ns = self.policy_clock.at(now_ns);
        let mut committed = 0usize;
        while let Some(ready) = self.ready_commits.front().copied() {
            let (_, evicted_needs_retire) = self.master.commit_promotion(
                ready.layer_id,
                ready.promote_expert,
                ready.evict_expert,
                ready.dst_bundle,
                &self.epochs,
                ready.promotion_id,
            )?;
            let _ = self.ready_commits.pop_front();
            if start_watch {
                // Two loads, a few nanoseconds apart, beside the exchange worker that counts waves. A wave between them counts
                // for one of the two experts only: one hit, here and again at the end of the watch time (two waves of a layer
                // are milliseconds apart). A swap is watched for hundreds of waves, and only the throttle reads its worth.
                let buffered = (self.buffered(ready.layer_id, ready.promote_expert), self.buffered(ready.layer_id, ready.evict_expert));
                self.policy.commit_swap(
                    ready.layer_id,
                    ready.promote_expert,
                    ready.evict_expert,
                    served_ns,
                    evicted_needs_retire,
                    buffered,
                );
            } else {
                // Defer the `swap_eval_ns` watch until the next decode tick
                // so prefill-only wall time is never scored as zero decode waves (#1743 / #1649).
                self.policy.commit_swap_deferred_watch(
                    ready.layer_id,
                    ready.promote_expert,
                    ready.evict_expert,
                    served_ns,
                    evicted_needs_retire,
                );
            }
            self.telemetry.swaps_committed += 1;
            self.telemetry.layer_swaps.0[ready.layer_id] += 1;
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

    /// The experts of `layer_id` the card shall compute in decode ([`MasterResidentTable::set_decode_on_card`]), from the
    /// next tick on that may change the map: a round that pins it goes on with the old set.
    pub fn set_decode_on_card(&mut self, layer_id: usize, wanted: &[u64]) -> Result<()> {
        self.master.set_decode_on_card(layer_id, wanted)
    }

    /// Takes over the decode sets asked for, as every tick does that may change the map. By itself it is a boundary without
    /// swaps: those that are ready wait for the next tick.
    pub fn take_decode_sets(&mut self) -> Result<()> {
        ensure!(!self.is_map_pinned(), "a round holds the expert map");
        self.telemetry.decode_shares_committed += u64::from(self.master.commit_decode_on_card());
        Ok(())
    }

    /// Enter a decode/verify step on `lane`, locking the lane to `current_epoch` and returning the
    /// ascending list of layer IDs whose complete `(descriptor_map, decode_on_card)` tables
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

    /// Enter a synchronized multi-card decode/verify step across ALL lanes (`0..lane_count()`),
    /// locking every card to the exact same [`SwapEpoch`] and returning the ascending layer IDs
    /// whose tables changed since `synced_epoch`.
    pub fn begin_all_lanes_step(
        &mut self,
        synced_epoch: SwapEpoch,
    ) -> Result<(SwapEpoch, Vec<usize>)> {
        let epoch = self.master.global_epoch();
        self.epochs.enter_all_lanes(epoch);
        let changed = self.master.changed_layers_since(synced_epoch);
        Ok((epoch, changed))
    }

    /// Complete a synchronized multi-card decode/verify step across ALL lanes, recording one
    /// combined non-blocking step fence covering every card and releasing all logical lanes.
    pub fn end_all_lanes_step(
        &mut self,
        step_epoch: SwapEpoch,
        step_fence_id: u64,
    ) -> Result<()> {
        self.epochs.record_step_fence(step_epoch, step_fence_id);
        self.epochs.leave_all_lanes();
        Ok(())
    }

    /// Explicitly cancel an in-flight staging slot across ALL cards (e.g., shutdown or fault test).
    ///
    /// - `Pulling` cards: call `pull.cancel(ticket)` and enter `Cancelling` (slot NOT reused until
    ///   terminal `ended()` state on every card!).
    /// - `Repacking` cards: enter `AbortingRepack` (hold slot + `dst_bundle` until GPU fences drain!).
    /// - `RepackReady` cards: transition immediately to `Aborted` (never published!).
    pub fn cancel_slot(&mut self, slot: usize, now_ns: u64) -> Result<()> {
        let Some(mut transfer) = self.slot_transfers.get_mut(slot).and_then(Option::take) else {
            return Ok(());
        };
        transfer.aborting = true;
        for card_state in &mut transfer.cards {
            match *card_state {
                CardTransferState::Pulling { ticket } => {
                    if let Some(pull) = &self.pull {
                        pull.cancel(ticket);
                    }
                    *card_state = CardTransferState::Cancelling {
                        ticket,
                        since_ns: now_ns,
                    };
                    self.telemetry.cancelling_observed += 1;
                }
                CardTransferState::Repacking { repack_fence_id } => {
                    *card_state = CardTransferState::AbortingRepack { repack_fence_id };
                    self.telemetry.repacks_aborted += 1;
                }
                CardTransferState::RepackReady => {
                    *card_state = CardTransferState::Aborted;
                }
                CardTransferState::Cancelling { .. }
                | CardTransferState::AbortingRepack { .. }
                | CardTransferState::Aborted
                | CardTransferState::Quarantined { .. } => {}
            }
        }
        if transfer.cards.iter().all(|s| s.is_terminal()) {
            let _ = self.finalize_aborted_slot(slot, transfer, now_ns)?;
        } else {
            let summary = transfer.summary_state();
            self.staging.set_slot_state(slot, summary)?;
            self.slot_transfers[slot] = Some(transfer);
        }
        Ok(())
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
    ///    When unpinned, then take over the decode sets asked for since the last boundary.
    /// 5. If a decision is due ([`Self::decision_due`]), schedule up to available free staging slots &
    ///    Arm 3 swap budget new pulls (runs continuously even while pinned!).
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
        self.tick_inner(now_ns, route_deltas, is_step_complete, Doing { commit: true, share: true, behind: Behind::Decode, order: Order::Policy })
    }

    /// Non-blocking mid-round transfer pump, which commits nothing: advances `#1518` pulls into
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
        self.tick_inner(now_ns, route_deltas, is_step_complete, Doing { commit: false, share: true, behind: Behind::Decode, order: Order::Policy })
    }

    /// Non-blocking transfer landing (no decode step, `#1743` / `#1649`): polls finished
    /// step/repack fences, advances already-ordered `#1518` pulls and async GPU repacks, frees
    /// staging slots, and commits ready swaps when unpinned, WITHOUT ingesting decode route
    /// deltas, starting or maturing decode swap watches (watches for swaps committed here start on
    /// the next ordering tick), advancing `next_decision_ns`, or ordering new swaps.
    pub fn land_transfers<F>(
        &mut self,
        now_ns: u64,
        is_step_complete: F,
    ) -> Result<TickSummary>
    where
        F: FnMut(u64) -> Result<bool>,
    {
        self.tick_inner(now_ns, None, is_step_complete, Doing { commit: true, share: true, behind: Behind::Prefill, order: Order::Nothing })
    }

    /// When to land again although no transfer has ended: for a repack that runs, and when the quarantine of a cancelled transfer
    /// is due. `None` if the transfers under way all ring, or there are none.
    pub fn land_again(&self, now_ns: u64) -> Option<Duration> {
        self.slot_transfers.iter().flatten().flat_map(|transfer| &transfer.cards).filter_map(|card| match *card {
            CardTransferState::Repacking { .. } | CardTransferState::AbortingRepack { .. } => Some(REPACK_LOOK),
            CardTransferState::Cancelling { since_ns, .. } =>
                Some(Duration::from_nanos((since_ns + self.cancelling_quarantine_ns).saturating_sub(now_ns)).max(REPACK_LOOK)),
            _ => None,
        }).min()
    }

    /// An idle server stops the policy's clock. Whether that begins a pause: then the use of the last steps is still to be counted.
    fn begin_pause(&mut self, now_ns: u64) -> bool { self.policy_clock.stop(now_ns) }

    /// The Sparks that hold `expert`.
    fn spark_group(&self, layer: usize, expert: usize) -> Option<usize> {
        let experts = self.targets[0].get(&layer)?.experts;
        cuteafd_core::tp_units::fitq_expert_group(expert, experts, self.spark_world / self.routed_tp).ok().map(|group| group.ep_rank)
    }

    /// The Sparks of `expert` left its transfer unfinished.
    fn fell_silent(&mut self, layer: usize, expert: usize) {
        if self.policy_clock.stopped_ns.is_some() { self.silent_groups.extend(self.spark_group(layer, expert)); }
    }

    /// A swap is given up, and its expert waits before it is tried again.
    fn put_off(&mut self, layer: usize, promote: usize, evict: usize, now_ns: u64) {
        if self.policy_clock.stopped_ns.is_some() { self.failed.insert((layer, promote)); }
        self.policy.abort_promotion(layer, promote, evict, Some(now_ns));
    }

    fn out_of_reach(&self, layer: usize, expert: usize) -> bool {
        self.failed.contains(&(layer, expert))
            || !self.silent_groups.is_empty() && self.spark_group(layer, expert).is_some_and(|group| self.silent_groups.contains(&group))
    }

    /// A goal is reached: what was used before it is no reason to leave it while no request is served.
    fn settle(&mut self) { self.unsettled = false; }

    /// When an idle server comes back behind a boundary that ordered by `order`, although nothing rings then.
    fn come_back(&self, now_ns: u64, order: Order<'_>, summary: &TickSummary) -> Option<Duration> {
        // Those that were refused ring for nobody, and others may wait behind them.
        let refused = (summary.swaps_refused > 0 && summary.swaps_requested == 0).then_some(REPACK_LOOK);
        self.land_again(now_ns).into_iter().chain(self.order_again(now_ns, order)).chain(refused).min()
    }

    /// When to look again for a swap of `order` that could not be ordered, although nothing rings then: the pace of a measurement allows
    /// the next one, the wait after a failed transfer ends, or the last step lets go of the slots it may still read.
    fn order_again(&self, now_ns: u64, order: Order<'_>) -> Option<Duration> {
        let to_goal = matches!(order, Order::Goal(_));
        if !to_goal && !(matches!(order, Order::Policy) && self.unsettled) { return None; }
        if self.transport_down || !self.controls.order { return None; }
        // Before that none of the others helps.
        if let Some(at) = self.next_order_ns.filter(|&at| at > now_ns) { return Some(Duration::from_nanos(at - now_ns).max(REPACK_LOOK)); }
        let cooled = self.policy.next_cooled_ns(now_ns, |layer, expert| !to_goal && self.out_of_reach(layer, expert)).map(|at| Duration::from_nanos(at - now_ns).max(REPACK_LOOK));
        let read = (self.master.retiring_count() > 0 && !self.is_map_pinned()).then_some(REPACK_LOOK);
        cooled.into_iter().chain(read).min()
    }

    /// The experts on the card, per layer.
    fn residents(&self) -> BTreeMap<usize, BTreeSet<usize>> {
        self.master.layers().map(|(&layer, state)| (layer, state.resident_experts().into_iter().collect())).collect()
    }

    /// [`Self::residents`] once every swap under way that is not being given up has changed the map.
    fn projected_residents(&self) -> BTreeMap<usize, BTreeSet<usize>> {
        let mut map = self.residents();
        let ready = self.ready_commits.iter().map(|swap| (swap.layer_id, swap.promote_expert, swap.evict_expert));
        let moving = self.slot_transfers.iter().flatten().filter(|swap| !swap.aborting)
            .map(|swap| (swap.layer_id, swap.promote_expert, swap.evict_expert));
        for (layer, promote, evict) in ready.chain(moving) {
            if let Some(residents) = map.get_mut(&layer) {
                residents.remove(&evict);
                residents.insert(promote);
            }
        }
        map
    }

    /// Up to `budget` moves towards the controller's goal, the most used experts first and at most one per pool, and how many
    /// more wait for a free slot. Neither threshold nor hold time apply. An expert whose transfer failed waits as long as it would
    /// for the policy; the others go on.
    fn choose_goal_swaps(
        &self, now_ns: u64, budget: usize, blocked_pools: &BTreeSet<(usize, policy::SwapPoolKey)>, controller: &control::Controller,
    ) -> Result<(Vec<SwapDecision>, usize)> {
        let moves = controller.next_goal_moves(&self.projected_residents(), |layer, expert| {
            self.policy.expert_score(layer, expert).unwrap_or(0.0)
        })?;
        let (mut chosen, mut stalled, mut pools) = (Vec::new(), 0, BTreeSet::new());
        for step in moves {
            if chosen.len() == budget { break; }
            let layer = step.layer_id;
            let busy = |expert| self.policy.is_in_flight(layer, expert) == Some(true) || self.policy.is_retiring(layer, expert) == Some(true);
            if busy(step.promote_expert) || busy(step.evict_expert) || self.policy.cools_down(layer, step.promote_expert, now_ns) { continue; }
            let pool = controller.layout().pool_key(layer, step.pool_id)
                .with_context(|| format!("layer {layer}: no pool {} for a goal", step.pool_id))?;
            if pools.contains(&(layer, pool)) { continue; }
            if blocked_pools.contains(&(layer, pool)) {
                stalled += 1;
                continue;
            }
            pools.insert((layer, pool));
            chosen.push(SwapDecision {
                layer_id: layer,
                promote_expert: step.promote_expert,
                evict_expert: step.evict_expert,
                pool,
                promote_score: step.promote_score,
                evict_score: step.evict_score,
                ratio: if step.evict_score <= 0.0 { f64::INFINITY } else { step.promote_score / step.evict_score },
            });
        }
        Ok((chosen, stalled))
    }

    /// Adds drained route deltas to the counts. Nothing is decided or moved here.
    fn observe(&mut self, now_ns: u64, deltas: &RouteDeltaBatch) {
        self.telemetry.hot_routes = self.telemetry.hot_routes.saturating_add(deltas.hot_routes);
        self.telemetry.cold_routes = self.telemetry.cold_routes.saturating_add(deltas.cold_routes);
        self.telemetry.observed_waves = self.telemetry.observed_waves.saturating_add(deltas.observed_waves);
        self.unsettled |= !deltas.layers.is_empty();
        let served_ns = self.policy_clock.at(now_ns);
        for (layer_id, wave_delta, counts) in &deltas.layers {
            self.policy.observe_layer(*layer_id, served_ns, *wave_delta, counts);
        }
    }

    fn tick_inner<F>(
        &mut self,
        now_ns: u64,
        route_deltas: Option<&RouteDeltaBatch>,
        is_step_complete: F,
        doing: Doing<'_>,
    ) -> Result<TickSummary>
    where
        F: FnMut(u64) -> Result<bool>,
    {
        let Doing { commit, share, mut behind, mut order } = doing;
        // A round pumps before its first step has ended.
        if self.no_step_yet && behind == Behind::Decode && !commit { (behind, order) = (Behind::Prefill, Order::Nothing); }
        let (decode, pause) = (behind == Behind::Decode, behind == Behind::Pause);
        if pause { self.policy_clock.stop(now_ns); } else {
            self.policy_clock.go_on(now_ns);
            self.failed.clear();
            self.silent_groups.clear();
        }
        self.no_step_yet = pause || self.no_step_yet && !decode;
        let served_ns = self.policy_clock.at(now_ns);
        let commit = commit && !self.is_map_pinned();
        // Asked before the slots move on, as the driver asked it to drain the route deltas.
        let due = decode && self.decision_due(now_ns);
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
        //    Boundaries without a decode step (`decode = false`) skip decode watch start and
        //    maturation so prefill-only wall-clock time never scores watched decode swaps with
        //    zero decode waves; watches for swaps committed here start on the next decode tick.
        if let Some(deltas) = route_deltas { self.observe(now_ns, deltas); }
        if decode {
            let observer = self.observer.as_deref();
            for value in self.policy.mature_swaps(served_ns, |layer, expert| observer.map_or(0, |o| o.buffered(layer, expert))) {
                self.telemetry.swaps_matured += 1;
                self.telemetry.swap_hits_gained += value.hits_gained;
                self.telemetry.swap_hits_lost += value.hits_lost;
                if let Some(trace) = self.trace {
                    trace.write(serde_json::json!({"type": "value", "layer": value.layer_id, "promote": value.promote_expert,
                        "evict": value.evict_expert, "committed_served_ns": value.committed_ns.0, "gained": value.hits_gained, "lost": value.hits_lost}));
                }
            }
            self.policy
                .start_pending_watches(served_ns, |layer, expert| observer.map_or(0, |o| o.buffered(layer, expert)));
        }

        let observed = self.clock();
        self.spent.observe = observed - fenced;

        // 2b. At an unpinned boundary, publish any repacks that completed during a pinned round
        //     in exact FIFO completion order before advancing newly finished repacks.
        if !self.controls.publish {
            // Completed before the mode changed, held back by a pin.
            while let Some(ready) = self.ready_commits.pop_front() { self.discard_repack(ready)?; }
        }
        if commit && !self.ready_commits.is_empty() {
            summary.swaps_committed += self.commit_ready_swaps_inner(now_ns, decode)?;
        }

        // 3. Advance every active staging slot across all `1..=CARDS` RTX cards.
        let slot_count = self.staging.slot_count();
        let card_count = self.card_count();
        for slot in 0..slot_count {
            let Some(mut transfer) = self.slot_transfers[slot].take() else {
                continue;
            };
            let key = ExpertKey {
                layer: transfer.layer_id as u32,
                expert: transfer.promote_expert as u32,
            };

            for card in 0..card_count {
                match transfer.cards[card] {
                    CardTransferState::Pulling { ticket } => {
                        let pull_state = self
                            .pull
                            .as_ref()
                            .map_or(State::Cancelling, |p| p.state(ticket));
                        match pull_state {
                            State::Queued | State::Ordered | State::Landing => {}
                            State::Cancelling => {
                                // MANDATORY #1518 SEAM RULE #2: NEVER reuse while Cancelling!
                                self.telemetry.cancelling_observed += 1;
                                if self.transport_down {
                                    transfer.cards[card] = CardTransferState::Quarantined {
                                        reason: "cancelling after transport down",
                                        bundle_tainted: false,
                                    };
                                } else {
                                    transfer.cards[card] = CardTransferState::Cancelling {
                                        ticket,
                                        since_ns: now_ns,
                                    };
                                }
                                self.abort_peer_cards(&mut transfer, card, now_ns, false);
                            }
                            State::Complete => {
                                // Pre-enqueue ownership transfer: inspect shares, call `close(ticket)`
                                // ONCE BEFORE enqueuing GPU repack copies!
                                let shares = self.pull.as_ref().and_then(|p| p.shares(key).ok());
                                let landed_ns = self.pull.as_ref().map_or(0, |p| p.ended_ns(ticket));
                                if let Some(p) = &self.pull {
                                    p.close(ticket);
                                }
                                if transfer.aborting {
                                    // Peer card already aborted this swap: do NOT start GPU repack!
                                    transfer.cards[card] = CardTransferState::Aborted;
                                    continue;
                                }
                                let Some(shares) = shares else {
                                    transfer.cards[card] = CardTransferState::Aborted;
                                    self.abort_peer_cards(&mut transfer, card, now_ns, true);
                                    continue;
                                };
                                let repack_begun = self.clock();
                                let target = &self.targets[card][&transfer.layer_id];
                                let plan = match plan_card_pull(
                                    self.master.layer(transfer.layer_id).expect("active layer"),
                                    target,
                                    self.spark_world,
                                    self.routed_tp,
                                    transfer.promote_expert,
                                    transfer.pool.codes,
                                    transfer.dst_bundle,
                                    &shares,
                                ) {
                                    Ok((ranks, plan)) if ranks == transfer.card_ranks[card] => plan,
                                    Ok((ranks, _)) => {
                                        tracing::warn!(
                                            card,
                                            layer_id = transfer.layer_id,
                                            promote_expert = transfer.promote_expert,
                                            expected = ?transfer.card_ranks[card],
                                            received = ?ranks,
                                            "online expert cache: landed Spark ranks differ from the pull plan"
                                        );
                                        transfer.cards[card] = CardTransferState::Aborted;
                                        self.abort_peer_cards(&mut transfer, card, now_ns, true);
                                        continue;
                                    }
                                    Err(err) => {
                                        tracing::warn!(
                                            card,
                                            layer_id = transfer.layer_id,
                                            promote_expert = transfer.promote_expert,
                                            %err,
                                            "online expert cache: repack plan validation failed before enqueue"
                                        );
                                        transfer.cards[card] = CardTransferState::Aborted;
                                        self.abort_peer_cards(&mut transfer, card, now_ns, true);
                                        continue;
                                    }
                                };
                                let slot_offset = self
                                    .staging
                                    .slot_offset_for_card(card, slot)
                                    .expect("valid card and staging slot");
                                let started =
                                    self.repack.start_repack_on_card(card, slot, slot_offset, &plan);
                                self.spent.repack += self.clock() - repack_begun;
                                match started {
                                    Ok(fence_id) => {
                                        transfer.cards[card] = CardTransferState::Repacking {
                                            repack_fence_id: fence_id,
                                        };
                                        transfer.card_landed_ns[card] = landed_ns;
                                        transfer.card_repack_bytes[card] = plan.total_pull_bytes as u64;
                                        let max_landed = transfer
                                            .card_landed_ns
                                            .iter()
                                            .copied()
                                            .max()
                                            .unwrap_or(0);
                                        let sum_bytes: u64 =
                                            transfer.card_repack_bytes.iter().copied().sum();
                                        self.note(transfer.promotion_id, |t| {
                                            (t.landed_ns, t.repack_ns, t.bytes) =
                                                (max_landed, now_ns, sum_bytes);
                                        });
                                        self.telemetry.repacks_started += 1;
                                    }
                                    Err(RepackStartError::PreEnqueue(err)) => {
                                        tracing::warn!(
                                            card,
                                            layer_id = transfer.layer_id,
                                            promote_expert = transfer.promote_expert,
                                            %err,
                                            "online expert cache: repack failed before GPU enqueue"
                                        );
                                        transfer.cards[card] = CardTransferState::Aborted;
                                        self.abort_peer_cards(&mut transfer, card, now_ns, true);
                                    }
                                    Err(RepackStartError::PostEnqueue(err)) => {
                                        tracing::error!(
                                            card,
                                            slot,
                                            layer_id = transfer.layer_id,
                                            promote_expert = transfer.promote_expert,
                                            %err,
                                            "online expert cache: repack failed after GPU enqueue; permanently quarantining staging slot and destination bundle"
                                        );
                                        transfer.cards[card] = CardTransferState::Quarantined {
                                            reason: "post-enqueue repack failure",
                                            bundle_tainted: true,
                                        };
                                        self.abort_peer_cards(&mut transfer, card, now_ns, true);
                                    }
                                }
                            }
                            State::Failed(failure) => {
                                // MANDATORY #1518 SEAM RULE #1:
                                // `Failed(Link)` does NOT mean transport down! Close the ended
                                // ticket, abort peer cards cleanly, and keep serving!
                                if let Some(p) = &self.pull {
                                    p.close(ticket);
                                }
                                match failure {
                                    Failure::Link => self.telemetry.pull_failed_link += 1,
                                    Failure::Starved => self.telemetry.pull_failed_starved += 1,
                                    Failure::Stalled => self.telemetry.pull_failed_stalled += 1,
                                    Failure::Mismatch => self.telemetry.pull_failed_mismatch += 1,
                                }
                                if failure != Failure::Mismatch { self.fell_silent(transfer.layer_id, transfer.promote_expert); }
                                transfer.cards[card] = CardTransferState::Aborted;
                                self.abort_peer_cards(&mut transfer, card, now_ns, true);
                            }
                            State::Cancelled => {
                                if let Some(p) = &self.pull {
                                    p.close(ticket);
                                }
                                self.telemetry.pull_cancelled += 1;
                                transfer.cards[card] = CardTransferState::Aborted;
                                self.abort_peer_cards(&mut transfer, card, now_ns, false);
                            }
                            State::Closed => {
                                transfer.cards[card] = CardTransferState::Aborted;
                                self.abort_peer_cards(&mut transfer, card, now_ns, false);
                            }
                        }
                    }
                    CardTransferState::Cancelling { ticket, since_ns } => {
                        let pull_state = self
                            .pull
                            .as_ref()
                            .map_or(State::Cancelling, |p| p.state(ticket));
                        if pull_state.ended() {
                            // Proven terminal: safe to close ticket on this card!
                            if let Some(p) = &self.pull {
                                p.close(ticket);
                            }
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
                            transfer.cooldown_on_abort |= matches!(pull_state, State::Failed(_));
                            if matches!(pull_state, State::Failed(failure) if failure != Failure::Mismatch) {
                                self.fell_silent(transfer.layer_id, transfer.promote_expert);
                            }
                            transfer.cards[card] = CardTransferState::Aborted;
                        } else if self.transport_down
                            || now_ns.saturating_sub(since_ns) >= self.cancelling_quarantine_ns
                        {
                            // MANDATORY #1518 SEAM RULE #2: unproven Cancelling drain -> permanently
                            // quarantine this staging slot for the rest of the process!
                            transfer.cards[card] = CardTransferState::Quarantined {
                                reason: "permanent unproven cancelling drain",
                                bundle_tainted: false,
                            };
                            self.fell_silent(transfer.layer_id, transfer.promote_expert);
                            self.abort_peer_cards(&mut transfer, card, now_ns, false);
                        }
                    }
                    CardTransferState::Repacking { repack_fence_id } => {
                        match self.repack.poll_repack(repack_fence_id) {
                            Ok(false) => {}
                            Ok(true) => {
                                if transfer.aborting {
                                    transfer.cards[card] = CardTransferState::Aborted;
                                } else {
                                    transfer.card_repack_us[card] =
                                        self.repack.repack_us_on_card(card, slot);
                                    transfer.cards[card] = CardTransferState::RepackReady;
                                }
                            }
                            Err(err) => {
                                tracing::error!(
                                    card,
                                    slot,
                                    layer_id = transfer.layer_id,
                                    promote_expert = transfer.promote_expert,
                                    %err,
                                    "online expert cache: repack event query failed; permanently quarantining staging slot and destination bundle"
                                );
                                transfer.cards[card] = CardTransferState::Quarantined {
                                    reason: "repack event query failed",
                                    bundle_tainted: true,
                                };
                                self.abort_peer_cards(&mut transfer, card, now_ns, true);
                            }
                        }
                    }
                    CardTransferState::AbortingRepack { repack_fence_id } => {
                        match self.repack.poll_repack(repack_fence_id) {
                            Ok(false) => {}
                            Ok(true) => {
                                transfer.cards[card] = CardTransferState::Aborted;
                            }
                            Err(query_err) => {
                                // Try proven drain fallback before quarantining permanently.
                                match self.repack.drain_repack_fallback(repack_fence_id) {
                                    Ok(()) => {
                                        transfer.cards[card] = CardTransferState::Aborted;
                                    }
                                    Err(drain_err) => {
                                        tracing::error!(
                                            card,
                                            slot,
                                            layer_id = transfer.layer_id,
                                            promote_expert = transfer.promote_expert,
                                            %query_err,
                                            %drain_err,
                                            "online expert cache: aborting repack drain unproven; permanently quarantining staging slot and destination bundle"
                                        );
                                        transfer.cards[card] = CardTransferState::Quarantined {
                                            reason: "aborting repack drain unproven",
                                            bundle_tainted: true,
                                        };
                                        transfer.cooldown_on_abort = true;
                                    }
                                }
                            }
                        }
                    }
                    CardTransferState::RepackReady
                    | CardTransferState::Aborted
                    | CardTransferState::Quarantined { .. } => {}
                }
            }

            // Synchronized slot completion: publish ONLY once ALL cards reach `RepackReady`!
            if !transfer.aborting
                && transfer
                    .cards
                    .iter()
                    .all(|s| matches!(s, CardTransferState::RepackReady))
            {
                self.staging.release_free(slot)?;
                let repack_us = transfer
                    .card_repack_us
                    .iter()
                    .copied()
                    .flatten()
                    .reduce(f64::max);
                self.note(transfer.promotion_id, |t| {
                    (t.repack_us, t.ready_ns) = (repack_us, now_ns);
                });
                let ready = ReadySwapCommit {
                    promotion_id: transfer.promotion_id,
                    layer_id: transfer.layer_id,
                    promote_expert: transfer.promote_expert,
                    evict_expert: transfer.evict_expert,
                    dst_bundle: transfer.dst_bundle,
                    completed_ns: now_ns,
                };
                if !self.controls.publish {
                    self.discard_repack(ready)?;
                    continue;
                }
                self.ready_commits.push_back(ready);
                if commit {
                    summary.swaps_committed += self.commit_ready_swaps_inner(now_ns, decode)?;
                } else {
                    self.telemetry.swaps_deferred_by_pin += 1;
                    summary.swaps_deferred += 1;
                }
            } else if transfer.aborting && transfer.cards.iter().all(|s| s.is_terminal()) {
                if self.finalize_aborted_slot(slot, transfer, now_ns)? {
                    summary.slots_quarantined += 1;
                }
            } else {
                let slot_summary = transfer.summary_state();
                self.staging.set_slot_state(slot, slot_summary)?;
                self.slot_transfers[slot] = Some(transfer);
            }
        }

        if commit && share { self.take_decode_sets()?; }

        let advanced = self.clock();
        self.spent.advance = (advanced - observed).saturating_sub(self.spent.commit + self.spent.repack);

        // 4. Schedule new pulls if this boundary chooses swaps, transport is live, and capacity allows.
        if due { self.next_decision_ns = now_ns.saturating_add(self.policy.config().decide_every_ns); }
        let chooses = match order { Order::Nothing => false, Order::Policy => due || pause && self.unsettled, Order::Goal(_) => due || pause };
        if chooses && !self.transport_down && self.pull.is_some() && self.controls.order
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
                let (decisions, stalled) = match order {
                    Order::Goal(controller) => self.choose_goal_swaps(now_ns, budget, &blocked, controller)?,
                    _ => self.policy.choose_swaps(served_ns, now_ns, budget, &blocked, |layer, expert| self.out_of_reach(layer, expert)),
                };
                let found = !decisions.is_empty();
                self.telemetry.k_stage_stalls += stalled as u64;
                for dec in decisions {
                    let Some(slot) = self.staging.first_free_slot() else {
                        break;
                    };
                    let promo_id = PromotionId(self.next_promotion_id);
                    let next_id = promo_id.0.checked_add(1).context("promotion id exhausted")?;
                    let Some(dst_bundle) = self.master.reserve_promotion(
                        promo_id, dec.layer_id, dec.pool, dec.promote_expert, dec.evict_expert,
                    )? else {
                        self.telemetry.k_stage_stalls += 1;
                        continue;
                    };
                    self.next_promotion_id = next_id;
                    let key = ExpertKey {
                        layer: dec.layer_id as u32,
                        expert: dec.promote_expert as u32,
                    };
                    // Pre-DMA bounds & layout guard across ALL cards `0..card_count`: verify
                    // exact Spark EP×TP rank set, per-card overlapping Spark ranks, per-card
                    // share bytes <= `slot_stride[card]`, and valid `Fitq2RepackPlan` BEFORE
                    // issuing ANY `#1518` RDMA pull!
                    let shares = match self.pull.as_ref().unwrap().shares(key) {
                        Ok(shares) => shares,
                        Err(PullError::Down) => {
                            self.master.cancel_promotion(dec.layer_id, dst_bundle, promo_id)?;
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
                            self.master.cancel_promotion(dec.layer_id, dst_bundle, promo_id)?;
                            summary.swaps_refused += 1;
                            self.put_off(dec.layer_id, dec.promote_expert, dec.evict_expert, now_ns);
                            continue;
                        }
                    };
                    let mut card_ranks = Vec::with_capacity(card_count);
                    for card in 0..card_count {
                        let (ranks, plan) = match plan_card_pull(
                            self.master.layer(dec.layer_id).expect("policy layer"),
                            &self.targets[card][&dec.layer_id],
                            self.spark_world,
                            self.routed_tp,
                            dec.promote_expert,
                            dec.pool.codes,
                            dst_bundle,
                            &shares,
                        ) {
                            Ok(planned) => planned,
                            Err(err) => {
                                tracing::warn!(
                                    card,
                                    layer_id = dec.layer_id,
                                    promote_expert = dec.promote_expert,
                                    %err,
                                    "online expert cache: rejected pull plan before DMA"
                                );
                                break;
                            }
                        };
                        let slot_stride_bytes = self.staging.slot_stride_bytes_for_card(card).unwrap_or(0);
                        if plan.total_pull_bytes as u64 > slot_stride_bytes {
                            tracing::warn!(
                                card,
                                layer_id = dec.layer_id,
                                promote_expert = dec.promote_expert,
                                total_pull_bytes = plan.total_pull_bytes,
                                slot_stride_bytes,
                                "online expert cache: pull exceeds staging slot before DMA"
                            );
                            break;
                        }
                        card_ranks.push(ranks);
                    }
                    if card_ranks.len() != card_count {
                        tracing::warn!(
                            layer_id = dec.layer_id,
                            expert_id = dec.promote_expert,
                            spark_world = self.spark_world,
                            card_count,
                            share_count = shares.len(),
                            "online expert cache: pre-DMA share/slot_stride check failed; skipping pull without issuing DMA"
                        );
                        self.telemetry.pull_failed_mismatch += 1;
                        self.master.cancel_promotion(dec.layer_id, dst_bundle, promo_id)?;
                        summary.swaps_refused += 1;
                        self.put_off(dec.layer_id, dec.promote_expert, dec.evict_expert, now_ns);
                        continue;
                    }

                    // Issue per-card `#1518` pulls targeting ONLY each card's overlapping Spark ranks.
                    let mut opened: Vec<Ticket> = Vec::with_capacity(card_count);
                    let mut req_err: Option<PullError> = None;
                    for card in 0..card_count {
                        let offset = self
                            .staging
                            .slot_offset_for_card(card, slot)
                            .expect("valid card and staging slot");
                        match self.pull.as_ref().unwrap().request_on_card(
                            key,
                            card as u8,
                            offset,
                            &card_ranks[card],
                        ) {
                            Ok(ticket) => opened.push(ticket),
                            Err(err) => {
                                req_err = Some(err);
                                break;
                            }
                        }
                    }

                    if let Some(err) = req_err {
                        let is_down = matches!(err, PullError::Down);
                        if is_down {
                            self.transport_down = true;
                            self.telemetry.transport_down_events += 1;
                            tracing::warn!(
                                layer_id = dec.layer_id,
                                expert_id = dec.promote_expert,
                                "online expert cache: #1518 pull transport reported Down; falling back to static residency"
                            );
                        }
                        if opened.is_empty() {
                            self.master.cancel_promotion(dec.layer_id, dst_bundle, promo_id)?;
                            if matches!(err, PullError::Unknown(_)) {
                                summary.swaps_refused += 1;
                                self.put_off(dec.layer_id, dec.promote_expert, dec.evict_expert, now_ns);
                            }
                            if is_down {
                                break;
                            }
                            continue;
                        }
                        // Partial launch failure (card 0 opened a ticket, card 1 failed):
                        // MUST cancel card 0's ticket and track it in `Cancelling` until `ended()`
                        // (or quarantine immediately if transport is down) — NEVER reuse slot early!
                        let mut cards = Vec::with_capacity(card_count);
                        for (c, ticket) in opened.into_iter().enumerate() {
                            let _ = c;
                            if let Some(p) = &self.pull {
                                p.cancel(ticket);
                            }
                            self.telemetry.cancelling_observed += 1;
                            if self.transport_down {
                                cards.push(CardTransferState::Quarantined {
                                    reason: "cancelling after transport down",
                                    bundle_tainted: false,
                                });
                            } else {
                                cards.push(CardTransferState::Cancelling {
                                    ticket,
                                    since_ns: now_ns,
                                });
                            }
                        }
                        while cards.len() < card_count {
                            cards.push(CardTransferState::Aborted);
                        }
                        self.policy.mark_in_flight(
                            dec.layer_id,
                            dec.promote_expert,
                            dec.evict_expert,
                        );
                        let transfer = MultiCardSlotTransfer {
                            promotion_id: promo_id,
                            layer_id: dec.layer_id,
                            promote_expert: dec.promote_expert,
                            evict_expert: dec.evict_expert,
                            pool: dec.pool,
                            dst_bundle,
                            started_ns: now_ns,
                            aborting: true,
                            cooldown_on_abort: matches!(err, PullError::Unknown(_)),
                            card_ranks,
                            cards,
                            card_landed_ns: vec![0; card_count],
                            card_repack_bytes: vec![0; card_count],
                            card_repack_us: vec![None; card_count],
                        };
                        if transfer.cards.iter().all(|s| s.is_terminal()) {
                            if self.finalize_aborted_slot(slot, transfer, now_ns)? {
                                summary.slots_quarantined += 1;
                            }
                        } else {
                            let slot_summary = transfer.summary_state();
                            self.staging.set_slot_state(slot, slot_summary)?;
                            self.slot_transfers[slot] = Some(transfer);
                        }
                        if is_down {
                            break;
                        }
                        continue;
                    }

                    let transfer = MultiCardSlotTransfer {
                        promotion_id: promo_id,
                        layer_id: dec.layer_id,
                        promote_expert: dec.promote_expert,
                        evict_expert: dec.evict_expert,
                        pool: dec.pool,
                        dst_bundle,
                        started_ns: now_ns,
                        aborting: false,
                        cooldown_on_abort: false,
                        card_ranks,
                        cards: opened
                            .into_iter()
                            .map(|ticket| CardTransferState::Pulling { ticket })
                            .collect(),
                        card_landed_ns: vec![0; card_count],
                        card_repack_bytes: vec![0; card_count],
                        card_repack_us: vec![None; card_count],
                    };
                    let slot_summary = transfer.summary_state();
                    self.staging.set_slot_state(slot, slot_summary)?;
                    self.slot_transfers[slot] = Some(transfer);
                    self.policy.mark_in_flight(
                        dec.layer_id,
                        dec.promote_expert,
                        dec.evict_expert,
                    );
                    self.telemetry.swaps_requested += 1;
                    summary.swaps_requested += 1;
                    self.next_order_ns = Some(self.controls.next_order(self.next_order_ns, now_ns));
                    if self.trace.is_some() {
                        self.times.insert(
                            promo_id,
                            SwapTimes {
                                ordered_ns: now_ns,
                                ..Default::default()
                            },
                        );
                        // Failed pulls leave their entry behind; the oldest go.
                        if self.times.len() > 256 {
                            self.times.pop_first();
                        }
                    }
                }
                // Nothing under way can still free a slot or an expert: this was all.
                let at_rest = self.staging.active_count() + self.ready_commits.len() + self.master.retiring_count() == 0;
                if pause && !found && at_rest && self.order_again(now_ns, order).is_none() { self.unsettled = false; }
            }
        }

        self.spent.select = self.clock() - advanced;
        summary.epoch = self.master.global_epoch();
        summary.ready_commits_pending = self.ready_commits.len();
        summary.map_pinned = self.is_map_pinned();
        summary.transport_down = self.transport_down;
        Ok(summary)
    }

    fn abort_peer_cards(
        &mut self,
        transfer: &mut MultiCardSlotTransfer,
        trigger_card: usize,
        now_ns: u64,
        cooldown: bool,
    ) {
        transfer.aborting = true;
        transfer.cooldown_on_abort |= cooldown;
        for (peer, state) in transfer.cards.iter_mut().enumerate() {
            if peer == trigger_card {
                continue;
            }
            match *state {
                CardTransferState::Pulling { ticket } => {
                    if let Some(p) = &self.pull {
                        p.cancel(ticket);
                    }
                    self.telemetry.cancelling_observed += 1;
                    if self.transport_down {
                        *state = CardTransferState::Quarantined {
                            reason: "cancelling after transport down",
                            bundle_tainted: false,
                        };
                    } else {
                        *state = CardTransferState::Cancelling {
                            ticket,
                            since_ns: now_ns,
                        };
                    }
                }
                CardTransferState::Repacking { repack_fence_id } => {
                    *state = CardTransferState::AbortingRepack { repack_fence_id };
                    self.telemetry.repacks_aborted += 1;
                }
                CardTransferState::RepackReady => {
                    // Peer finished repacking into an unpublished `dst_bundle`: safe to discard!
                    *state = CardTransferState::Aborted;
                }
                CardTransferState::Cancelling { .. }
                | CardTransferState::AbortingRepack { .. }
                | CardTransferState::Aborted
                | CardTransferState::Quarantined { .. } => {}
            }
        }
    }

    /// Finalize an aborted slot once EVERY card has reached `Aborted | Quarantined`.
    /// Returns `Ok(true)` iff the slot was permanently quarantined.
    fn finalize_aborted_slot(
        &mut self,
        slot: usize,
        transfer: MultiCardSlotTransfer,
        now_ns: u64,
    ) -> Result<bool> {
        let first_quarantine = transfer.cards.iter().find_map(|s| match *s {
            CardTransferState::Quarantined { reason, .. } => Some(reason),
            _ => None,
        });
        let any_bundle_tainted = transfer.cards.iter().any(|s| {
            matches!(
                *s,
                CardTransferState::Quarantined {
                    bundle_tainted: true,
                    ..
                }
            )
        });
        let cooldown = transfer.cooldown_on_abort.then_some(now_ns);
        if cooldown.is_some() && self.policy_clock.stopped_ns.is_some() { self.failed.insert((transfer.layer_id, transfer.promote_expert)); }
        if let Some(reason) = first_quarantine {
            tracing::error!(
                slot,
                layer_id = transfer.layer_id,
                promote_expert = transfer.promote_expert,
                reason,
                any_bundle_tainted,
                "online expert cache: permanently quarantining staging slot until process exit"
            );
            self.staging.quarantine(slot, reason)?;
            self.telemetry.slots_quarantined += 1;
            if any_bundle_tainted {
                self.master.quarantine_destination(
                    transfer.layer_id, transfer.dst_bundle, transfer.promotion_id,
                )?;
            } else {
                // No card has unproven GPU writes into `dst_bundle` -> safe to return bundle!
                self.master
                    .cancel_promotion(transfer.layer_id, transfer.dst_bundle, transfer.promotion_id)?;
            }
            self.policy.abort_promotion(
                transfer.layer_id,
                transfer.promote_expert,
                transfer.evict_expert,
                cooldown,
            );
            Ok(true)
        } else {
            self.staging.release_free(slot)?;
            self.master
                .cancel_promotion(transfer.layer_id, transfer.dst_bundle, transfer.promotion_id)?;
            self.policy.abort_promotion(
                transfer.layer_id,
                transfer.promote_expert,
                transfer.evict_expert,
                cooldown,
            );
            Ok(false)
        }
    }
}

#[cfg(test)]
mod tests;
