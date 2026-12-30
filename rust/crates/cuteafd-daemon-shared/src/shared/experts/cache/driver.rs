//! Family-agnostic `#1520` Step 3 online step-boundary expert cache driver.
//!
//! Encapsulates the complete per-lane step lifecycle, non-blocking event ring, ring-framed
//! `sm_copy_regions` complete-layer metadata synchronization, `#1518` pull attachment (with clean
//! static fallback), `253152d6ee` complete-layer filtering, and `24fd7190de` dual destination +
//! pull-lease owner retention so every FITQ 2.0 family reuses one identical implementation.

use super::{
    ExpertCodePair, Fitq2LayerDeviceTarget, GpuRepackExecutor, MapPinId, MasterLayerInit,
    MasterResidentTable, OnlineCacheTelemetry, OnlinePolicyConfig, OnlineSwapCoordinator,
    PrefillShare, PullTransportClient, RepackDestOwner, RouteDeltaBatch, SwapEpoch, TickSummary,
    WaveRouteObserver,
};
use crate::shared::experts::{exl3::fitq2::residency_for_fitq2_layer, pull::now_ns, pull_attach};
use crate::shared::memory::{device::Allocation, HostAllocation, Tag};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{CuteafdDeviceBuffer, CuteafdHostBuffer, NativeLibrary};
use cuteafd_loader_placement::{
    formats::fitq2::RoutedLayerStaging, placement::expert_cache::Fitq2OnlineCacheAdmission,
    V41Exl3Layer,
};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ffi::c_void;
use std::net::SocketAddr;
use std::sync::Arc;

/// Interval between periodic structured online expert cache telemetry logs (10 seconds).
const ONLINE_TELEMETRY_LOG_INTERVAL_NS: u64 = 10_000_000_000;

/// Time between two decisions about swaps. The engine thread makes them, mostly while the card is idle. At
/// every tick (three per step) reading the counters and choosing took over 1 ms per step (#1648).
const DECIDE_EVERY_NS: u64 = 20_000_000;

/// RAII owner for the CUDA ordering event ring so any error or unwind during [`OnlineStepDriver::start`]
/// or driver teardown destroys every created CUDA event handle with zero leaks.
struct StepEventRing<'a> {
    library: &'a NativeLibrary,
    events: Vec<*mut c_void>,
}

impl<'a> StepEventRing<'a> {
    fn new(library: &'a NativeLibrary, depth: usize) -> Result<Self> {
        let mut ring = Self {
            library,
            events: Vec::with_capacity(depth),
        };
        for _ in 0..depth {
            ring.events.push(library.cuda_event_create_ordering()?);
        }
        Ok(ring)
    }

    fn get(&self, slot: usize) -> *mut c_void {
        self.events[slot]
    }
}

impl Drop for StepEventRing<'_> {
    fn drop(&mut self) {
        for event in self.events.drain(..) {
            // SAFETY: every handle in `self.events` was created by `cuda_event_create_ordering`
            // on `self.library`; during `OnlineStepDriver::start` error unwinds the events are
            // unrecorded, and during normal teardown the caller drains the compute stream first.
            let _ = unsafe { self.library.cuda_event_destroy(event) };
        }
    }
}

/// One look at the online expert map ([`OnlineStepDriver::map_state`]). Digests are per layer over slot table, resident
/// set and prefill set.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ExpertMapState {
    pub epoch: u64,
    /// Steps ended so far.
    pub steps: u64,
    /// Experts being pulled or written into their slots.
    pub in_flight: usize,
    /// Experts complete in their slots, waiting for a commit.
    pub ready: usize,
    pub committed: u64,
    /// Experts whose copy into their slot has been started so far.
    pub writes: u64,
    /// What the next step publishes.
    pub host: BTreeMap<usize, String>,
    /// What the card holds; empty if not asked for.
    pub card: BTreeMap<usize, String>,
}

/// The `bytes` of one table at `offset` of `bitsets`.
fn table_at(bitsets: CuteafdDeviceBuffer, offset: usize, bytes: usize) -> Result<CuteafdDeviceBuffer> {
    ensure!(
        offset.checked_add(bytes).is_some_and(|end| end <= bitsets.bytes),
        "expert bitset of {bytes} B at {offset} outside its buffer of {} B",
        bitsets.bytes
    );
    Ok(CuteafdDeviceBuffer { ptr: bitsets.ptr.wrapping_byte_add(offset), bytes, ..bitsets })
}

/// Reusable online step-boundary expert swap driver for one single-GPU coordinator lane.
pub struct OnlineStepDriver<'a> {
    family_label: &'static str,
    library: &'a NativeLibrary,
    observer: Arc<WaveRouteObserver>,
    coordinator: OnlineSwapCoordinator<PullTransportClient<'a>, GpuRepackExecutor<'a>>,
    lane_synced_epoch: SwapEpoch,
    lane_meta_stage: HostAllocation<'a>,
    lane_meta_stage_alias: *mut c_void,
    lane_meta_stage_frame_bytes: usize,
    /// Per swappable layer: offset of its prefill bitset in a stage frame (#1645); empty without a prefill share.
    prefill_stage: BTreeMap<usize, usize>,
    /// Per genuinely partial-residency layer: `(descriptor_stage_offset, bitset_stage_offset, descriptor_device_ptr)`.
    layer_stage_map: BTreeMap<usize, (usize, usize, *mut c_void)>,
    step_events: StepEventRing<'a>,
    next_step_fence_id: u64,
    active_step_events: BTreeMap<u64, usize>,
    free_step_event_slots: VecDeque<usize>,
    /// Stack of active round-level map snapshot pins (`#1520` Step 4 Option C3).
    round_pins: Vec<MapPinId>,
    delta_scratch: RouteDeltaBatch,
    last_log_ns: u64,
    trace: Option<(&'static super::trace::SwapTrace, super::trace::ModeFile)>,
}

impl<'a> OnlineStepDriver<'a> {
    /// Initialize an online step-boundary driver over the genuinely partial-residency layers in
    /// `partial_layers` (`(layer_id, staging, bitset_device_offset)`).
    ///
    /// - Complete layers (`staging.resident_experts.is_none()` or `!layout.partial_residency`) are
    ///   strictly excluded (`253152d6ee` invariant); if every cached layer filled completely,
    ///   returns `Ok(None)` so the caller runs cleanly as fixed static residency.
    /// - Writes post-`k_stage` `descriptor_map`s to the device targets and updates `host_bitsets`
    ///   and `layer_skip_spark` in place so GPU 0 starts in exact `SwapEpoch(0)` sync before
    ///   priming or CUDA graph capture.
    /// - Attaches `#1518` expert pull when `spark_peers.len() == online.sizing.spark_world`; if
    ///   attach fails, degrades cleanly to static residency (`is_transport_down() == true`) without
    ///   failing serving startup.
    #[allow(clippy::too_many_arguments)]
    pub fn start(
        family_label: &'static str,
        library_arc: &'a Arc<NativeLibrary>,
        device: i32,
        num_experts: usize,
        partial_layers: &[(usize, &RoutedLayerStaging, usize)],
        online: &Fitq2OnlineCacheAdmission,
        spark_peers: &[SocketAddr],
        mut get_target: impl FnMut(usize) -> Result<Option<Fitq2LayerDeviceTarget>>,
        dest_owners: Vec<Box<dyn RepackDestOwner + 'a>>,
        host_bitsets: &mut [u8],
        layer_skip_spark: &mut BTreeMap<usize, (usize, bool)>,
    ) -> Result<Option<Self>> {
        let library: &'a NativeLibrary = library_arc;
        let mut device_targets = BTreeMap::new();
        let mut target_geoms = BTreeMap::new();
        let mut swappable_layer_ids = Vec::new();
        let mut inits = Vec::with_capacity(partial_layers.len());

        for &(layer_id, staging, bitset_off) in partial_layers {
            // Complete layers (`resident_experts.is_none()`) stay fixed on `skip_spark = true`
            // and are excluded from online swapping; only genuinely partial-residency layers
            // enter `MasterResidentTable` and `WaveRouteObserver` (`253152d6ee`).
            if staging.resident_experts.is_none() {
                continue;
            }
            let layout = residency_for_fitq2_layer(V41Exl3Layer::Backbone(layer_id), staging)?;
            if !layout.partial_residency {
                continue;
            }
            let target = get_target(layer_id)?
                .with_context(|| format!("{family_label} layer {layer_id} does not expose FITQ 2.0 online swap buffers"))?;
            target_geoms.insert(layer_id, target.geometry());
            let raw_codes = online
                .expert_codes
                .get(&layer_id)
                .with_context(|| format!("{family_label} missing online expert_codes for layer {layer_id}"))?;
            let expert_codes = raw_codes
                .iter()
                .map(|&(fc1_marker, fc2_marker)| ExpertCodePair {
                    fc1_marker,
                    fc2_marker,
                })
                .collect();
            inits.push(MasterLayerInit {
                layer_id,
                layout,
                gated: staging.gated,
                expert_codes,
                descriptor_map: staging.descriptor_map.clone(),
                resident_bitset: staging.resident_bitset(),
                spark_resident: None,
                bitset_device_offset: bitset_off,
            });
            swappable_layer_ids.push(layer_id);
            device_targets.insert(layer_id, target);
        }

        if inits.is_empty() {
            // All cached layers are complete (`skip_spark = true`); run as fixed static residency.
            return Ok(None);
        }

        let master = MasterResidentTable::new(inits, online.sizing.k_stage)?;
        // Upload post-k_stage descriptor_map and update host_bitsets once at startup so GPU 0
        // begins in exact SwapEpoch(0) sync before priming and before any CUDA graph capture.
        let mut layer_stage_map = BTreeMap::new();
        let mut stage_cursor = 0usize;
        for (&layer_id, state) in master.layers() {
            let target = &device_targets[&layer_id];
            let mut desc_le = vec![0u8; state.descriptor_map_bytes()];
            state.write_descriptor_map_le(&mut desc_le)?;
            library.copy_h2d(target.descriptor_map, &desc_le)?;

            let bit_slice = &mut host_bitsets
                [state.bitset_device_offset..state.bitset_device_offset + state.bitset_bytes()];
            state.write_bitset_le(bit_slice)?;

            let resident_count: usize = state
                .resident_bitset
                .iter()
                .map(|w| w.count_ones() as usize)
                .sum();
            if let Some(entry) = layer_skip_spark.get_mut(&layer_id) {
                entry.1 = resident_count == num_experts;
            }
            let desc_stage_off = stage_cursor;
            stage_cursor += state.descriptor_map_bytes();
            let bit_stage_off = stage_cursor;
            stage_cursor += state.bitset_bytes();
            layer_stage_map.insert(layer_id, (desc_stage_off, bit_stage_off, target.descriptor_map.ptr));
        }

        let ring_depth = cuteafd_core::expert_cache::ONLINE_STEP_EVENT_RING;
        let stage_bytes = usize::try_from(online.sizing.lane_meta_stage_bytes)?;
        let frame_bytes = stage_cursor.max(256);
        let required_stage_bytes = frame_bytes
            .checked_mul(ring_depth)
            .context("online lane_meta_stage ring bytes overflow")?;
        ensure!(
            required_stage_bytes <= stage_bytes,
            "{family_label} online lane_meta_stage ring {required_stage_bytes} exceeds admitted {stage_bytes}"
        );
        let lane_meta_stage = HostAllocation::new(
            library,
            stage_bytes,
            Tag::staging(cuteafd_core::expert_cache::OWNER_LANE_META_STAGE),
        )?;
        let lane_meta_stage_alias = library
            .cuda_host_buffer_device_alias(lane_meta_stage.buffer)?
            .ptr;

        // Attach `#1518` expert pull transport; if attach fails (e.g. Spark export ring
        // unavailable), degrade cleanly to static residency without crashing serving.
        let (pull_client, area_lease) = if spark_peers.len() == online.sizing.spark_world {
            match pull_attach::attach(
                library_arc,
                spark_peers,
                &[device],
                usize::try_from(online.sizing.pull_area_logical_bytes)?,
                false,
            ) {
                Ok((transport, _)) => match PullTransportClient::new(transport, 0, online.sizing.spark_world) {
                    Ok(client) => {
                        let lease = client.area_lease();
                        (Some(client), Some(lease))
                    }
                    Err(err) => {
                        tracing::warn!(
                            family = family_label,
                            %err,
                            "EXPERT_SWAP_BOUNDARY=on: pull area lease failed; falling back to static residency"
                        );
                        (None, None)
                    }
                },
                Err(err) => {
                    tracing::warn!(
                        family = family_label,
                        %err,
                        "EXPERT_SWAP_BOUNDARY=on: #1518 pull attach failed; falling back to static residency"
                    );
                    (None, None)
                }
            }
        } else {
            tracing::warn!(
                family = family_label,
                peers = spark_peers.len(),
                world = online.sizing.spark_world,
                "EXPERT_SWAP_BOUNDARY=on: peer count disagrees with admitted world; falling back to static residency"
            );
            (None, None)
        };

        let repack = GpuRepackExecutor::new(
            library,
            area_lease,
            dest_owners,
            device_targets,
            online.sizing.staging_slots,
        )?;
        let start_ns = now_ns();
        let policy_cfg = OnlinePolicyConfig {
            max_in_flight: online.sizing.staging_slots,
            max_swaps_per_step: online.sizing.staging_slots,
            decide_every_ns: DECIDE_EVERY_NS,
            ..Default::default()
        };
        let coordinator = OnlineSwapCoordinator::new(
            policy_cfg,
            master,
            target_geoms,
            1,
            online.sizing.staging_slots,
            online.sizing.pull_slot_stride_bytes,
            online.sizing.spark_world,
            pull_client,
            repack,
            start_ns,
        )?
        .with_routed_tp(online.sizing.routed_tp)?;
        // Construct the observer BEFORE allocating the CUDA ordering event ring so any observer
        // validation error allocates zero CUDA events, and wrap the ring in `StepEventRing` RAII
        // so partial event-creation failures destroy all previously created handles automatically.
        let observer = Arc::new(WaveRouteObserver::new(swappable_layer_ids, num_experts)?);
        let coordinator = coordinator.with_observer(Arc::clone(&observer));
        let step_events = StepEventRing::new(library, ring_depth)?;
        Ok(Some(Self {
            family_label,
            library,
            observer,
            coordinator,
            lane_synced_epoch: SwapEpoch(0),
            lane_meta_stage,
            lane_meta_stage_alias,
            lane_meta_stage_frame_bytes: frame_bytes,
            prefill_stage: BTreeMap::new(),
            layer_stage_map,
            step_events,
            next_step_fence_id: 1,
            active_step_events: BTreeMap::new(),
            free_step_event_slots: (0..ring_depth).collect(),
            round_pins: Vec::new(),
            delta_scratch: Default::default(),
            last_log_ns: start_ns,
            trace: super::trace::get().map(|trace| (trace, super::trace::ModeFile::new(trace))),
        }))
    }

    /// Before the first step and before [`Self::observer`] is handed out: also publish the experts the card computes
    /// in prefill ([`Self::begin_step_with_prefill`]) and count split prefill waves.
    pub fn enable_prefill_share(&mut self) -> Result<()> {
        ensure!(
            self.prefill_stage.is_empty() && self.next_step_fence_id == 1 && self.active_step_events.is_empty(),
            "prefill share enabled after the first online step"
        );
        let overflow = "online prefill bitset staging overflow";
        let mut cursor = self.lane_meta_stage_frame_bytes.checked_next_multiple_of(8).context(overflow)?;
        for (&layer, state) in self.coordinator.master().layers() {
            self.prefill_stage.insert(layer, cursor);
            cursor = cursor.checked_add(state.bitset_bytes()).context(overflow)?;
        }
        let ring_bytes = cursor
            .checked_mul(cuteafd_core::expert_cache::ONLINE_STEP_EVENT_RING)
            .context("online lane_meta_stage ring bytes overflow")?;
        ensure!(
            ring_bytes <= self.lane_meta_stage.buffer.bytes,
            "{} online lane_meta_stage ring with prefill bitsets {ring_bytes} exceeds admitted {}",
            self.family_label,
            self.lane_meta_stage.buffer.bytes
        );
        self.lane_meta_stage_frame_bytes = cursor;
        self.observer.enable_prefill()
    }

    /// The experts of `layer` in the current map; `None` for a layer that is not swapped.
    pub fn resident_experts(&self, layer: usize) -> Option<Vec<usize>> {
        self.coordinator.master().layer(layer).map(|state| state.resident_experts())
    }

    fn prefill_totals(&self) -> (u64, u64, u64) {
        self.observer.prefill().map_or((0, 0, 0), WaveRouteObserver::totals)
    }

    pub fn observer(&self) -> Arc<WaveRouteObserver> {
        Arc::clone(&self.observer)
    }

    pub fn telemetry(&self) -> OnlineCacheTelemetry {
        self.coordinator.telemetry()
    }

    pub fn is_transport_down(&self) -> bool {
        self.coordinator.is_transport_down()
    }

    pub fn lane_meta_stage_buffer(&self) -> CuteafdHostBuffer {
        self.lane_meta_stage.buffer
    }

    pub fn drain_repack_shutdown(&self) -> Result<()> {
        self.coordinator.repack().drain_shutdown()
    }

    /// Pin the active resident-expert map snapshot across one speculative draft + verify +
    /// rollback/commit round (`#1520` Step 4 Option C3).
    ///
    /// Background `#1518` pulls and async GPU repacks continue running in parallel while pinned;
    /// atomic map publication defers cleanly until [`Self::end_spec_round`] + boundary [`Self::tick`].
    pub fn begin_spec_round(&mut self) -> SwapEpoch {
        let (pin, epoch) = self.coordinator.begin_spec_round();
        self.round_pins.push(pin);
        epoch
    }

    /// Release the most recently acquired round-level map pin. Returns `Ok(None)` if no round pin
    /// is active (safe for RAII teardown / cancel paths).
    pub fn end_spec_round(&mut self) -> Result<Option<SwapEpoch>> {
        let Some(pin) = self.round_pins.pop() else {
            return Ok(None);
        };
        self.coordinator.end_spec_round(pin).map(Some)
    }

    /// Explicit-token round pin API for callers managing pinned map lifetimes directly.
    pub fn pin_map(&mut self) -> (MapPinId, SwapEpoch) {
        self.coordinator.begin_spec_round()
    }

    /// Explicit-token round unpin API (fails closed on unknown or double-released tokens).
    pub fn unpin_map(&mut self, pin: MapPinId) -> Result<SwapEpoch> {
        self.coordinator.end_spec_round(pin)
    }

    /// The map for diagnosis, read without moving it. Tables on the card change only in `begin_step`, so after a step
    /// they are the ones it used. `bitsets` owns the buffer of `begin_step`; one that does not hold every table is
    /// refused. With `card` this waits for all work on that card, then reads the tables there; without, it reads host
    /// memory only and waits for nothing.
    pub fn map_state(
        &self,
        bitsets: &Allocation<'_>,
        share: Option<&PrefillShare>,
        card: bool,
    ) -> Result<ExpertMapState> {
        if card {
            bitsets.device.run(|| self.library.cuda_device_synchronize())?;
        }
        let t = self.coordinator.telemetry();
        let mut state = ExpertMapState {
            epoch: t.current_epoch,
            steps: self.next_step_fence_id - 1,
            in_flight: t.active_staging_slots,
            ready: t.ready_commits_pending,
            committed: t.swaps_committed,
            writes: t.repacks_started,
            ..Default::default()
        };
        for (&layer, resident) in self.coordinator.master().layers() {
            let &(_, _, descriptor) = self.layer_stage_map.get(&layer).context("layer without device tables")?;
            let mut slots = vec![0u8; resident.descriptor_map_bytes()];
            resident.write_descriptor_map_le(&mut slots)?;
            let mut bits = vec![0u8; resident.bitset_bytes()];
            resident.write_bitset_le(&mut bits)?;
            let prefill = share.and_then(|share| share.table(layer, &resident.resident_bitset));
            let at = |offset, table: &[u8]| table_at(bitsets.buffer, offset, table.len()).with_context(|| format!("layer {layer}"));
            // The upload at startup checked that the descriptor table holds this many bytes.
            let descriptor = CuteafdDeviceBuffer { ptr: descriptor, bytes: slots.len(), ..bitsets.buffer };
            let mut tables = vec![(descriptor, slots), (at(resident.bitset_device_offset, &bits)?, bits)];
            if let Some((offset, table)) = prefill {
                tables.push((at(offset, &table)?, table));
            }
            let (mut host, mut held) = (Sha256::new(), Sha256::new());
            for (source, table) in tables {
                host.update(&table);
                if !card {
                    continue;
                }
                let mut read = vec![0u8; table.len()];
                bitsets.device.run(|| self.library.copy_d2h_quiescent(&mut read, source))?;
                held.update(&read);
            }
            let hex = |hash: Sha256| hash.finalize()[..8].iter().map(|b| format!("{b:02x}")).collect::<String>();
            state.host.insert(layer, hex(host));
            if card {
                state.card.insert(layer, hex(held));
            }
        }
        Ok(state)
    }

    /// Whether a step or a pin still uses a map, as of the last tick: its slots cannot be refilled yet.
    pub fn is_map_in_use(&self) -> bool {
        self.coordinator.epochs().min_active_epoch().is_some()
    }

    pub fn is_map_pinned(&self) -> bool {
        self.coordinator.is_map_pinned()
    }

    pub fn ready_commit_count(&self) -> usize {
        self.coordinator.ready_commit_count()
    }

    fn poll_step_event(&mut self, fence_id: u64) -> Result<bool> {
        let Some(&slot) = self.active_step_events.get(&fence_id) else {
            return Ok(true);
        };
        let event = self.step_events.get(slot);
        // SAFETY: `event` is live on this driver until `Drop` after stream drain.
        let done = unsafe { self.library.cuda_event_query(event)? };
        if done {
            self.active_step_events.remove(&fence_id);
            self.free_step_event_slots.push_back(slot);
        }
        Ok(done)
    }

    /// Non-blocking mid-round `#1518` transfer pump: advances completed pulls straight into async
    /// GPU repacks, frees staging slots of completed repacks into `ready_commits`, and schedules
    /// new `#1518` pulls WITHOUT mutating the active resident-expert map or advancing `global_epoch`.
    pub fn pump_transfers(&mut self) -> Result<TickSummary> {
        self.tick_inner(false)
    }

    /// Legal step-boundary hook: drains lock-free route deltas, polls finished step/repack fences
    /// without blocking, commits ready swaps atomically into `MasterResidentTable` (when unpinned),
    /// and schedules new `#1518` pulls. Zero `stream.drain()` stalls.
    pub fn tick(&mut self) -> Result<TickSummary> {
        self.tick_inner(true)
    }

    fn tick_inner(&mut self, allow_commit: bool) -> Result<TickSummary> {
        let now = now_ns();
        if let Some((trace, mode)) = &mut self.trace {
            if let Some(controls) = mode.poll(now) {
                self.coordinator.set_controls(controls);
                let map: BTreeMap<_, _> = self.coordinator.master().layers()
                    .map(|(&layer, state)| (layer, state.resident_experts())).collect();
                trace.write(serde_json::json!({"type": "map", "ns": now, "layers": map}));
            }
            if self.coordinator.is_frozen() {
                return Ok(TickSummary::default());
            }
        }
        let read = now_ns();
        let due = self.coordinator.decision_due(now);
        if due { self.observer.drain_deltas(&mut self.delta_scratch); }
        let drained = now_ns();
        let deltas = due.then_some(&self.delta_scratch);
        let library = self.library;
        let step_events = &self.step_events;
        let active_step_events = &mut self.active_step_events;
        let free_step_event_slots = &mut self.free_step_event_slots;
        let poll_fence = |fence_id| {
            let Some(&slot) = active_step_events.get(&fence_id) else {
                return Ok(true);
            };
            let event = step_events.get(slot);
            // SAFETY: live ordering event owned by this driver.
            let done = unsafe { library.cuda_event_query(event)? };
            if done {
                active_step_events.remove(&fence_id);
                free_step_event_slots.push_back(slot);
            }
            Ok(done)
        };
        let summary = if allow_commit {
            self.coordinator.tick(now, deltas, poll_fence)?
        } else {
            self.coordinator
                .pump_transfers(now, deltas, poll_fence)?
        };
        if summary.swaps_requested + summary.swaps_committed > 0 {
            let t = self.coordinator.telemetry();
            super::route_observer::CACHE_STATS.swaps(t.swaps_requested, t.swaps_committed);
        }
        if let Some((trace, _)) = &self.trace {
            let (parts, us) = (self.coordinator.spent(), |ns: u64| ns as f64 * 1e-3);
            trace.write(serde_json::json!({"type": "tick", "ns": now, "us": us(now_ns() - now), "drain": us(drained - read),
                "fences": us(parts.fences), "observe": us(parts.observe), "commit": us(parts.commit), "repack": us(parts.repack),
                "advance": us(parts.advance), "select": us(parts.select), "publish": allow_commit,
                "committed": summary.swaps_committed, "requested": summary.swaps_requested}));
        }
        let should_log = summary.slots_quarantined > 0
            || (summary.transport_down && self.last_log_ns == 0)
            || now.saturating_sub(self.last_log_ns) >= ONLINE_TELEMETRY_LOG_INTERVAL_NS;
        if should_log {
            self.last_log_ns = now;
            let t = self.coordinator.telemetry();
            let (prefill_card_routes, prefill_spark_routes, prefill_waves) = self.prefill_totals();
            tracing::info!(
                family = self.family_label,
                epoch = t.current_epoch,
                swaps_requested = t.swaps_requested,
                swaps_committed = t.swaps_committed,
                swaps_deferred_by_pin = t.swaps_deferred_by_pin,
                swaps_matured = t.swaps_matured,
                swap_hits_gained = t.swap_hits_gained,
                swap_hits_lost = t.swap_hits_lost,
                hysteresis = self.coordinator.policy().effective_hysteresis(),
                hold_ms = self.coordinator.policy().effective_hold_ns() / 1_000_000,
                ready_commits_pending = t.ready_commits_pending,
                pull_failed_link = t.pull_failed_link,
                pull_failed_starved = t.pull_failed_starved,
                pull_failed_stalled = t.pull_failed_stalled,
                slots_quarantined = t.slots_quarantined,
                k_stage_stalls = t.k_stage_stalls,
                hit_rate = t.hit_rate(),
                prefill_card_routes,
                prefill_spark_routes,
                prefill_waves,
                step_boundary_stalls = t.step_boundary_stalls,
                transport_down = t.transport_down,
                "EXPERT_SWAP_BOUNDARY=on telemetry"
            );
        }
        Ok(summary)
    }

    /// Before layer 0 / CUDA graph replay of a decode step: reserve a verified-idle ring frame and
    /// sync any layers whose complete `(descriptor_map, resident_bitset)` changed since the last
    /// step into their exact fixed device addresses via stream-ordered `sm_copy_regions`.
    ///
    /// # Safety
    /// - `bitsets_base` must point to a valid, live device allocation on this driver's GPU that
    ///   covers `state.bitset_device_offset .. state.bitset_device_offset + state.bitset_bytes()`
    ///   for every swappable layer registered in [`Self::start`], and must not overlap any layer's
    ///   `descriptor_map` device buffer or this driver's `lane_meta_stage` host-mapped alias.
    /// - `stream` must be a valid, live CUDA stream handle on this driver's GPU and must remain
    ///   live until all async copies enqueued on it have completed (including if a multi-chunk
    ///   `sm_copy_regions` launch returns an error after an earlier chunk was already queued).
    /// - The caller must pair a successful call with [`Self::end_step`] on the **same** `stream`
    ///   (same-stream ordering protects this ring frame and any retired expert slots), and must
    ///   drain `stream` before dropping this [`OnlineStepDriver`] or freeing `bitsets_base`.
    pub unsafe fn begin_step(
        &mut self,
        bitsets_base: *mut c_void,
        stream: *mut c_void,
    ) -> Result<(SwapEpoch, usize)> {
        // SAFETY: forwarded caller contract.
        unsafe { self.begin_step_with_prefill(bitsets_base, None, stream) }
    }

    /// [`Self::begin_step`] that also publishes the prefill bitsets of `share`: of every layer whose resident map
    /// changed, and of every layer with a new wanted set. A driver with an enabled share takes it in every step.
    ///
    /// # Safety
    /// As [`Self::begin_step`]; `bitsets_base` also covers the table of `share`.
    pub unsafe fn begin_step_with_prefill(
        &mut self,
        bitsets_base: *mut c_void,
        mut share: Option<&mut PrefillShare>,
        stream: *mut c_void,
    ) -> Result<(SwapEpoch, usize)> {
        ensure!(share.is_some() != self.prefill_stage.is_empty(), "online step with a mismatched prefill share");
        if self.free_step_event_slots.is_empty() {
            let active_ids: Vec<u64> = self.active_step_events.keys().copied().collect();
            for fid in active_ids {
                if self.poll_step_event(fid)? {
                    break;
                }
            }
        }
        let ring_slot = match self.free_step_event_slots.pop_front() {
            Some(slot) => slot,
            None => {
                let (&oldest_fid, &oldest_slot) = self
                    .active_step_events
                    .iter()
                    .next()
                    .context("online step event ring empty with no active events")?;
                let oldest_event = self.step_events.get(oldest_slot);
                // SAFETY: live ordering event owned by this driver.
                unsafe {
                    self.library.cuda_event_synchronize(oldest_event)?;
                }
                self.active_step_events.remove(&oldest_fid);
                oldest_slot
            }
        };
        let started = self.trace.as_ref().map(|_| now_ns());
        let synced = self.lane_synced_epoch;
        let (epoch, changed) = self.coordinator.begin_lane_step(0, synced)?;
        let shares: BTreeSet<usize> = share.as_ref().map_or_else(BTreeSet::new, |share| share.due(&changed));
        if !changed.is_empty() || !shares.is_empty() {
            let mut regions: Vec<(*mut c_void, *const c_void, u64)> =
                Vec::with_capacity(changed.len() * 2 + shares.len());
            let frame_base = ring_slot * self.lane_meta_stage_frame_bytes;
            let alias_base = self.lane_meta_stage_alias.wrapping_byte_add(frame_base);
            let stage_bytes = &mut self.lane_meta_stage.bytes_mut()
                [frame_base..frame_base + self.lane_meta_stage_frame_bytes];
            for &layer_id in &changed {
                let state = self
                    .coordinator
                    .master()
                    .layer(layer_id)
                    .with_context(|| format!("missing online master layer {layer_id}"))?;
                let &(desc_off, bit_off, desc_dev_ptr) = self
                    .layer_stage_map
                    .get(&layer_id)
                    .with_context(|| format!("missing online stage offsets for layer {layer_id}"))?;
                let desc_len = state.descriptor_map_bytes();
                let bit_len = state.bitset_bytes();
                state.write_descriptor_map_le(&mut stage_bytes[desc_off..desc_off + desc_len])?;
                state.write_bitset_le(&mut stage_bytes[bit_off..bit_off + bit_len])?;
                regions.push((
                    desc_dev_ptr,
                    alias_base.wrapping_byte_add(desc_off) as *const c_void,
                    desc_len as u64,
                ));
                regions.push((
                    bitsets_base.wrapping_byte_add(state.bitset_device_offset),
                    alias_base.wrapping_byte_add(bit_off) as *const c_void,
                    bit_len as u64,
                ));
            }
            if let Some(share) = share.as_deref_mut() {
                for &layer_id in &shares {
                    let state = self
                        .coordinator
                        .master()
                        .layer(layer_id)
                        .with_context(|| format!("prefill share of layer {layer_id}, which has no online map"))?;
                    let offset = *self
                        .prefill_stage
                        .get(&layer_id)
                        .with_context(|| format!("missing prefill stage offset for layer {layer_id}"))?;
                    let len = state.bitset_bytes();
                    let device = share.publish(layer_id, &state.resident_bitset, &mut stage_bytes[offset..offset + len])?;
                    regions.push((
                        bitsets_base.wrapping_byte_add(device),
                        alias_base.wrapping_byte_add(offset) as *const c_void,
                        len as u64,
                    ));
                }
            }
            for chunk in regions.chunks(cuteafd_ffi::peer_exchange::SM_COPY_MAX_REGIONS) {
                // SAFETY: forwarded from caller's `begin_step` safety contract: mapped pinned
                // `lane_meta_stage_alias` ring frame is verified idle by its prior event completion,
                // `bitsets_base` and `desc_dev_ptr` are valid non-overlapping device ranges, and
                // `stream` remains live until async completion / drain before teardown.
                unsafe {
                    self.library.sm_copy_regions(chunk, stream)?;
                }
            }
            self.lane_synced_epoch = epoch;
        }
        if let (Some((trace, _)), Some(started)) = (&self.trace, started) {
            trace.write(serde_json::json!({"type": "step", "ns": started, "us": (now_ns() - started) as f64 * 1e-3, "changed_layers": changed.len()}));
        }
        Ok((epoch, ring_slot))
    }

    /// End of a decode step: record a non-blocking GPU completion fence on `stream` into the
    /// reserved ring slot so evicted slots and this step's `lane_meta_stage` frame stay protected
    /// until the step completes on GPU (zero `stream.drain()`).
    ///
    /// # Safety
    /// - `stream` must be the same valid, live CUDA stream handle on this driver's GPU that was
    ///   passed to the matching [`Self::begin_step`] call, and must remain live until recorded
    ///   events complete or are drained before dropping this [`OnlineStepDriver`].
    /// - `(epoch, ring_slot)` must be the exact unreleased token returned by the immediately
    ///   preceding [`Self::begin_step`] call on this driver.
    pub unsafe fn end_step(
        &mut self,
        (epoch, ring_slot): (SwapEpoch, usize),
        stream: *mut c_void,
    ) -> Result<()> {
        let event = self.step_events.get(ring_slot);
        // SAFETY: `event` belongs to this driver's `StepEventRing` and `stream` is live on GPU 0
        // per the caller's `end_step` safety contract.
        unsafe {
            self.library.cuda_event_record(event, stream)?;
        }
        let fence_id = self.next_step_fence_id;
        self.next_step_fence_id = self.next_step_fence_id.wrapping_add(1).max(1);
        self.active_step_events.insert(fence_id, ring_slot);
        self.coordinator.end_lane_step(0, epoch, fence_id)
    }
}

impl Drop for OnlineStepDriver<'_> {
    fn drop(&mut self) {
        let t = self.coordinator.telemetry();
        let (prefill_card_routes, prefill_spark_routes, prefill_waves) = self.prefill_totals();
        tracing::info!(
            family = self.family_label,
            epoch = t.current_epoch,
            swaps_requested = t.swaps_requested,
            swaps_committed = t.swaps_committed,
            swaps_deferred_by_pin = t.swaps_deferred_by_pin,
            ready_commits_pending = t.ready_commits_pending,
            pull_failed_link = t.pull_failed_link,
            slots_quarantined = t.slots_quarantined,
            hit_rate = t.hit_rate(),
            prefill_card_routes,
            prefill_spark_routes,
            prefill_waves,
            step_boundary_stalls = t.step_boundary_stalls,
            transport_down = t.transport_down,
            "EXPERT_SWAP_BOUNDARY=on driver drop summary"
        );
        // `self.step_events` (`StepEventRing`) destroys all CUDA ordering events automatically on drop.
    }
}

#[test]
fn a_bitset_table_lies_inside_its_buffer() {
    let bitsets = CuteafdDeviceBuffer { ptr: 4096 as *mut c_void, bytes: 32, ..Default::default() };
    for (offset, bytes) in [(0, 16), (16, 16), (0, 32)] {
        let table = table_at(bitsets, offset, bytes).unwrap();
        assert_eq!((table.ptr as usize, table.bytes), (4096 + offset, bytes));
    }
    for (offset, bytes) in [(16, 17), (24, 16), (33, 0), (usize::MAX - 7, 16)] {
        assert!(table_at(bitsets, offset, bytes).is_err(), "{bytes} B at {offset}");
    }
}
