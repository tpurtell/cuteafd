//! Family-agnostic `#1520` Step 3 online step-boundary expert cache driver.
//!
//! Encapsulates the complete per-lane step lifecycle, non-blocking event ring, ring-framed
//! `sm_copy_regions` complete-layer metadata synchronization, `#1518` pull attachment (with clean
//! static fallback), `253152d6ee` complete-layer filtering, and `24fd7190de` dual destination +
//! pull-lease owner retention so every FITQ 2.0 family reuses one identical implementation.

use super::{
    control::{BoundaryOutcome, BoundarySnapshot, ControlError, Controller, ControllerHandle, GoalLayout},
    decode_share::DecodeShare, ExpertCodePair, Fitq2LayerDeviceTarget, GpuCardRepackSpec, GpuRepackExecutor, MapPinId,
    MasterLayerInit, MasterResidentTable, OnlineCacheTelemetry, OnlinePolicyConfig,
    OnlineSwapCoordinator, PrefillShare, PullTransportClient, RepackDestOwner, RouteDeltaBatch,
    SparkPoolMode, SwapEpoch, TickGates, TickSummary, WaveRouteObserver,
};
use crate::shared::experts::{
    exl3::fitq2::residency_for_fitq2_layer,
    pull::{now_ns, CARDS},
    pull_attach,
};
use crate::shared::memory::{
    device::{Allocation, Device},
    HostAllocation, Tag,
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::expert_balance::Placement;
use cuteafd_ffi::{CuteafdDeviceBuffer, CuteafdHostBuffer, NativeLibrary};
use cuteafd_loader_placement::{
    formats::fitq2::RoutedLayerStaging, placement::{expert_cache::Fitq2OnlineCacheAdmission, saved_use::StartOrder},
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
/// every tick (three per step) reading the counters and choosing took over 1 ms per step (#1648). A decision waits for
/// the slots of the repacks that start ([`OnlineSwapCoordinator::decision_due`]), but that alone doesn't bound this: with
/// free slots and little worth moving, as at 1 request, every tick would decide again. The interval changes how often
/// that time is spent, not what is chosen (#1711: replayed without it, the share on the card stays within 0.003).
const DECIDE_EVERY_NS: u64 = 20_000_000;

/// RAII owner for one card's CUDA ordering event ring so any error or unwind during
/// [`OnlineStepDriver::start_multi`] or driver teardown destroys every created CUDA event handle
/// on its owning device with zero leaks.
struct StepEventRing<'a> {
    library: &'a NativeLibrary,
    device_id: i32,
    events: Vec<*mut c_void>,
}

impl<'a> StepEventRing<'a> {
    fn new(library: &'a NativeLibrary, device_id: i32, depth: usize) -> Result<Self> {
        let mut ring = Self {
            library,
            device_id,
            events: Vec::with_capacity(depth),
        };
        Device {
            library,
            id: device_id,
        }
        .run(|| {
            for _ in 0..depth {
                ring.events.push(library.cuda_event_create_ordering()?);
            }
            Ok(())
        })?;
        Ok(ring)
    }

    fn get(&self, slot: usize) -> *mut c_void {
        self.events[slot]
    }
}

impl Drop for StepEventRing<'_> {
    fn drop(&mut self) {
        let _ = Device {
            library: self.library,
            id: self.device_id,
        }
        .run(|| {
            for event in self.events.drain(..) {
                // SAFETY: every handle in `self.events` was created by `cuda_event_create_ordering`
                // on `self.device_id`; during error unwinds the events are unrecorded, and during
                // normal teardown the caller drains the compute stream first.
                let _ = unsafe { self.library.cuda_event_destroy(event) };
            }
            Ok(())
        });
    }
}

/// Maximum additional reader streams per card ordered by [`CardStepStreams`] within one step
/// (`ONLINE_STEP_EVENT_RING * MAX_CARD_READER_STREAMS` pre-allocated device-local ordering events
/// per card; zero steady-state allocations).
pub const MAX_CARD_READER_STREAMS: usize = 8;

/// Per-card stream set participating in one [`OnlineStepDriver`] / [`PartialExpertCache`] step
/// without cross-card event waits or host drains (Review `#6124` BLOCKER #1a).
///
/// - `publish_stream`: live CUDA stream on `card` where `begin_step_multi_streams*` enqueues
///   `sm_copy_regions` for updated `(descriptor_map, resident_bitset)` tables and where
///   `end_step_multi_streams` records the card's authoritative ring-slot completion fence.
/// - `reader_streams`: additional live CUDA streams on the SAME `card` (e.g., router split
///   stream, `tp2_ffn` streams, `OwnerPair` rank streams) that read `bitsets`, `descriptor_map`,
///   or resident expert weight slots during the step.
#[derive(Debug, Clone, Copy)]
pub struct CardStepStreams<'s> {
    pub publish_stream: *mut c_void,
    pub reader_streams: &'s [*mut c_void],
}

impl<'s> CardStepStreams<'s> {
    pub const fn single(publish_stream: *mut c_void) -> Self {
        Self {
            publish_stream,
            reader_streams: &[],
        }
    }

    pub const fn new(publish_stream: *mut c_void, reader_streams: &'s [*mut c_void]) -> Self {
        Self {
            publish_stream,
            reader_streams,
        }
    }
}

struct DriverCard<'a> {
    device_id: i32,
    stage_alias: *mut c_void,
    /// Fixed buffers in the same order as LayerResidentState::write_maps_le.
    layer_maps: BTreeMap<usize, Vec<CuteafdDeviceBuffer>>,
    /// Per-ring-slot step completion events on `device_id`.
    step_events: StepEventRing<'a>,
    /// Per-ring-slot metadata publication ordering events on `device_id` (publish -> readers).
    publish_events: StepEventRing<'a>,
    /// Per-ring-slot reader join ordering events on `device_id` (`ring_depth * MAX_CARD_READER_STREAMS`).
    reader_join_events: StepEventRing<'a>,
}

/// One look at the online expert map ([`OnlineStepDriver::map_state`]). Digests are per layer over slot table, decode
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

/// Build host residency before binding any device buffers. Only staging has the
/// logical widths of cold experts, which cannot be recovered from padded slots.
pub(crate) fn staged_master(
    family_label: &str,
    partial_layers: &[(usize, &RoutedLayerStaging, usize)],
    codes_by_layer: &BTreeMap<usize, Vec<(u32, u32)>>,
    k_stage: usize,
    start: &StartOrder,
) -> Result<Option<MasterResidentTable>> {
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
        let raw_codes = codes_by_layer
            .get(&layer_id)
            .with_context(|| format!("{family_label} missing online expert_codes for layer {layer_id}"))?;
        let expert_codes = raw_codes
            .iter()
            .map(|&(fc1_marker, fc2_marker)| ExpertCodePair {
                fc1_marker,
                fc2_marker,
            })
            .collect();
        let blocks = staging.layer_wide.as_ref().and_then(|facts| facts.compact_blocks.as_deref());
        ensure!(
            staging.is_ragged() == blocks.is_some(),
            "{family_label} layer {layer_id} compact width metadata disagrees with staging"
        );
        let init = MasterLayerInit {
            layer_id,
            layout,
            gated: staging.gated,
            expert_codes,
            descriptor_map: staging.descriptor_map.clone(),
            resident_bitset: staging.resident_bitset(),
            spark_resident: None,
            bitset_device_offset: bitset_off,
        };
        inits.push((init, blocks));
    }
    if inits.is_empty() {
        return Ok(None);
    }
    MasterResidentTable::initialize(inits, k_stage, None, start).map(Some)
}

/// Bind exact logical lengths once, before startup writes or graph capture. All
/// cards use the same host frame; a missing or extra ragged table is an error.
fn publication_maps(
    state: &super::LayerResidentState,
    target: &Fitq2LayerDeviceTarget,
) -> Result<Vec<CuteafdDeviceBuffer>> {
    let bytes = state.descriptor_map_bytes();
    ensure!(
        target.layer_id == state.layer_id && target.experts == state.layout.experts
            && target.ragged_map.is_some() == state.is_compact(),
        "layer {} device map layout mismatch", state.layer_id
    );
    if let Some(ragged) = target.ragged_map {
        ensure!(
            target.world == 1 && !target.gated
                && (ragged.ptr as usize).abs_diff(target.descriptor_map.ptr as usize) >= bytes,
            "layer {} needs disjoint ungated TP1 compact maps", state.layer_id
        );
    }
    let mut maps = Vec::with_capacity(1 + usize::from(target.ragged_map.is_some()));
    for buffer in std::iter::once(target.descriptor_map).chain(target.ragged_map) {
        ensure!(
            buffer.device_id == target.device_id() && !buffer.ptr.is_null() && buffer.bytes >= bytes,
            "layer {} invalid device map buffer", state.layer_id
        );
        maps.push(CuteafdDeviceBuffer { bytes, ..buffer });
    }
    Ok(maps)
}

/// Read the descriptor and optional width map from adjacent regions of this ring frame.
fn stage_map_regions(
    regions: &mut Vec<(*mut c_void, *const c_void, u64)>,
    maps: &[CuteafdDeviceBuffer],
    alias: *mut c_void,
    mut offset: usize,
) {
    for map in maps {
        regions.push((map.ptr, alias.wrapping_byte_add(offset), map.bytes as u64));
        offset += map.bytes;
    }
}

/// Reusable online step-boundary expert swap driver across `1..=2` RTX cards under one
/// synchronized logical [`SwapEpoch`].
pub struct OnlineStepDriver<'a> {
    family_label: &'static str,
    library: &'a NativeLibrary,
    observer: Arc<WaveRouteObserver>,
    coordinator: OnlineSwapCoordinator<PullTransportClient<'a>, GpuRepackExecutor<'a>>,
    controller: Controller,
    lane_synced_epoch: SwapEpoch,
    lane_meta_stage: HostAllocation<'a>,
    lane_meta_stage_frame_bytes: usize,
    /// Per swappable layer: offset of its prefill bitset in a stage frame (#1645); empty without a prefill share.
    prefill_stage: BTreeMap<usize, usize>,
    /// Per genuinely partial-residency layer: `(descriptor_stage_offset, bitset_stage_offset)`.
    layer_stage_offsets: BTreeMap<usize, (usize, usize)>,
    /// Per-card device alias, fixed `descriptor_map` pointers, and ordering event rings (`1..=CARDS`).
    cards: Vec<DriverCard<'a>>,
    next_step_fence_id: u64,
    /// `fence_id -> (ring_slot, per_card_done_flags)`.
    active_step_events: BTreeMap<u64, (usize, Vec<bool>)>,
    free_step_event_slots: VecDeque<usize>,
    /// Stack of active round-level map snapshot pins (`#1520` Step 4 Option C3).
    round_pins: Vec<MapPinId>,
    delta_scratch: RouteDeltaBatch,
    /// From [`Self::enable_decode_share`] on.
    share: Option<DecodeShare>,
    last_log_ns: u64,
    trace: Option<(&'static super::trace::SwapTrace, super::trace::ModeFile)>,
    /// Saves the decode use for the next start, with a folder for it.
    save: Option<super::save_use::UseWriter>,
    /// The next boundary fails with this message, like one whose card reports an error.
    #[cfg(any(test, feature = "test-support"))]
    pub fail_next: Option<String>,
}

impl<'a> OnlineStepDriver<'a> {
    /// Single-card convenience entry point delegating to [`Self::start_multi`].
    #[allow(clippy::too_many_arguments)]
    pub fn start(
        family_label: &'static str,
        library_arc: &'a Arc<NativeLibrary>,
        device: i32,
        num_experts: usize,
        partial_layers: &[(usize, &RoutedLayerStaging, usize)],
        spark_pool_mode: SparkPoolMode,
        online: &Fitq2OnlineCacheAdmission,
        spark_peers: &[SocketAddr],
        mut get_target: impl FnMut(usize) -> Result<Option<Fitq2LayerDeviceTarget>>,
        dest_owners: Vec<Box<dyn RepackDestOwner + 'a>>,
        host_bitsets: &mut [u8],
        layer_skip_spark: &mut BTreeMap<usize, (usize, bool)>,
    ) -> Result<Option<Self>> {
        Self::start_multi(
            family_label,
            library_arc,
            &[device],
            num_experts,
            partial_layers,
            spark_pool_mode,
            online,
            spark_peers,
            |card, layer_id| {
                ensure!(card == 0, "single-card OnlineStepDriver::start got card {card}");
                get_target(layer_id)
            },
            vec![dest_owners],
            host_bitsets,
            layer_skip_spark,
        )
    }

    /// Initialize an online step-boundary driver across `1..=2` RTX cards (`devices`) over the
    /// genuinely partial-residency layers in `partial_layers` (`(layer_id, staging, bitset_off)`).
    ///
    /// - Complete layers (`staging.resident_experts.is_none()` or `!layout.partial_residency`) are
    ///   strictly excluded (`253152d6ee` invariant); if every cached layer filled completely,
    ///   returns `Ok(None)` so the caller runs cleanly as fixed static residency.
    /// - Writes post-`k_stage` `descriptor_map`s identically onto EVERY card and updates
    ///   `host_bitsets` and `layer_skip_spark` in place so all cards begin in exact `SwapEpoch(0)`
    ///   sync before priming or CUDA graph capture.
    /// - Attaches `#1518` expert pull across all `devices` via `pull_attach::attach_per_card`
    ///   (allocating each card's exact admitted `pull_area_logical_bytes`); if attach fails,
    ///   degrades cleanly to static residency (`is_transport_down() == true`) without failing startup.
    #[allow(clippy::too_many_arguments)]
    pub fn start_multi(
        family_label: &'static str,
        library_arc: &'a Arc<NativeLibrary>,
        devices: &[i32],
        num_experts: usize,
        partial_layers: &[(usize, &RoutedLayerStaging, usize)],
        spark_pool_mode: SparkPoolMode,
        online: &Fitq2OnlineCacheAdmission,
        spark_peers: &[SocketAddr],
        get_target: impl FnMut(usize, usize) -> Result<Option<Fitq2LayerDeviceTarget>>,
        dest_owners_by_card: Vec<Vec<Box<dyn RepackDestOwner + 'a>>>,
        host_bitsets: &mut [u8],
        layer_skip_spark: &mut BTreeMap<usize, (usize, bool)>,
    ) -> Result<Option<Self>> {
        Self::start_multi_inner(
            family_label,
            library_arc,
            devices,
            num_experts,
            partial_layers,
            spark_pool_mode,
            online,
            spark_peers,
            None,
            get_target,
            dest_owners_by_card,
            host_bitsets,
            layer_skip_spark,
        )
    }

    #[cfg(any(test, feature = "test-support"))]
    #[allow(clippy::too_many_arguments)]
    pub fn start_multi_with_pull_for_test(
        family_label: &'static str,
        library_arc: &'a Arc<NativeLibrary>,
        devices: &[i32],
        num_experts: usize,
        partial_layers: &[(usize, &RoutedLayerStaging, usize)],
        spark_pool_mode: SparkPoolMode,
        online: &Fitq2OnlineCacheAdmission,
        pull_client: Option<PullTransportClient<'a>>,
        get_target: impl FnMut(usize, usize) -> Result<Option<Fitq2LayerDeviceTarget>>,
        dest_owners_by_card: Vec<Vec<Box<dyn RepackDestOwner + 'a>>>,
        host_bitsets: &mut [u8],
        layer_skip_spark: &mut BTreeMap<usize, (usize, bool)>,
    ) -> Result<Option<Self>> {
        Self::start_multi_inner(
            family_label,
            library_arc,
            devices,
            num_experts,
            partial_layers,
            spark_pool_mode,
            online,
            &[],
            Some(pull_client),
            get_target,
            dest_owners_by_card,
            host_bitsets,
            layer_skip_spark,
        )
    }

    /// With `pull_override` (tests only) this pull client stands for the attach to `spark_peers`, and every tick decides.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn start_multi_inner(
        family_label: &'static str,
        library_arc: &'a Arc<NativeLibrary>,
        devices: &[i32],
        num_experts: usize,
        partial_layers: &[(usize, &RoutedLayerStaging, usize)],
        spark_pool_mode: SparkPoolMode,
        online: &Fitq2OnlineCacheAdmission,
        spark_peers: &[SocketAddr],
        pull_override: Option<Option<PullTransportClient<'a>>>,
        mut get_target: impl FnMut(usize, usize) -> Result<Option<Fitq2LayerDeviceTarget>>,
        dest_owners_by_card: Vec<Vec<Box<dyn RepackDestOwner + 'a>>>,
        host_bitsets: &mut [u8],
        layer_skip_spark: &mut BTreeMap<usize, (usize, bool)>,
    ) -> Result<Option<Self>> {
        // Reject even all-complete or empty starts before staging can
        // synthesize complete Spark backing for a capped admission.
        ensure!(
            spark_pool_mode.is_complete(),
            "{family_label} capped Spark paging awaits writeback qualification"
        );
        let (decide_every_ns, start_ns) =
            if pull_override.is_some() { (0, 0) } else { (DECIDE_EVERY_NS, now_ns()) };
        let card_count = devices.len();
        ensure!(
            (1..=CARDS).contains(&card_count),
            "{family_label} OnlineStepDriver::start_multi requires 1..={CARDS} devices (got {card_count})"
        );
        ensure!(
            card_count == online.sizing.rtx_world(),
            "{family_label} OnlineStepDriver devices ({card_count}) != admitted online rtx_world ({})",
            online.sizing.rtx_world()
        );
        ensure!(
            dest_owners_by_card.len() == card_count,
            "{family_label} dest_owners_by_card len {} != card_count {card_count}",
            dest_owners_by_card.len()
        );
        let mut seen_devices = BTreeSet::new();
        for &dev in devices {
            ensure!(
                seen_devices.insert(dev),
                "{family_label} OnlineStepDriver duplicate device id {dev}"
            );
        }

        let library: &'a NativeLibrary = library_arc;
        let mut device_targets_by_card: Vec<BTreeMap<usize, Fitq2LayerDeviceTarget>> =
            (0..card_count).map(|_| BTreeMap::new()).collect();
        let mut target_geoms_by_card: Vec<BTreeMap<usize, super::Fitq2TargetGeometry>> =
            (0..card_count).map(|_| BTreeMap::new()).collect();
        let Some(master) = staged_master(
            family_label, partial_layers, &online.expert_codes, online.sizing.k_stage, &online.start,
        )? else {
            // All cached layers are complete and remain static.
            return Ok(None);
        };
        let mut swappable_layer_ids = Vec::new();
        for (&layer_id, state) in master.layers() {
            ensure!(
                !state.is_compact(),
                "{family_label} layer {layer_id} compact swapping awaits mixed prefill and live qualification"
            );
            for (card, &device_id) in devices.iter().enumerate() {
                let target = get_target(card, layer_id)?.with_context(|| {
                    format!(
                        "{family_label} card {card} (GPU {device_id}) layer {layer_id} does not expose FITQ 2.0 online swap buffers"
                    )
                })?;
                ensure!(
                    target.world == card_count
                        && target.rank == card
                        && target.descriptor_map.device_id == device_id,
                    "{family_label} card {card} layer {layer_id} target (rank={}/{}, dev={}) disagrees with expected ({card}/{card_count}, dev={device_id})",
                    target.rank,
                    target.world,
                    target.descriptor_map.device_id
                );
                target_geoms_by_card[card].insert(layer_id, target.geometry());
                device_targets_by_card[card].insert(layer_id, target);
            }
            swappable_layer_ids.push(layer_id);
        }

        // Upload post-k_stage maps identically onto EVERY card and update host_bitsets
        // once at startup so all cards begin in exact SwapEpoch(0) sync before priming and before
        // any CUDA graph capture.
        let mut layer_stage_offsets = BTreeMap::new();
        let mut card_maps: Vec<BTreeMap<usize, Vec<CuteafdDeviceBuffer>>> =
            (0..card_count).map(|_| BTreeMap::new()).collect();
        let mut stage_cursor = 0usize;
        for (&layer_id, state) in master.layers() {
            let mut map_le = vec![0u8; state.map_bytes()];
            state.write_maps_le(&mut map_le)?;
            for (card, &device_id) in devices.iter().enumerate() {
                let target = &device_targets_by_card[card][&layer_id];
                let maps = publication_maps(state, target)?;
                Device { library, id: device_id }.run(|| {
                    for (&map, src) in maps.iter().zip(map_le.chunks_exact(state.descriptor_map_bytes())) {
                        library.copy_h2d(map, src)?;
                    }
                    Ok(())
                })?;
                card_maps[card].insert(layer_id, maps);
            }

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
            stage_cursor += state.map_bytes();
            let bit_stage_off = stage_cursor;
            stage_cursor += state.bitset_bytes();
            layer_stage_offsets.insert(layer_id, (desc_stage_off, bit_stage_off));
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
        let mut stage_aliases = Vec::with_capacity(card_count);
        for &device_id in devices {
            let alias = Device {
                library,
                id: device_id,
            }
            .run(|| library.cuda_host_buffer_device_alias(lane_meta_stage.buffer))?
            .ptr;
            stage_aliases.push(alias);
        }

        // Attach `#1518` expert pull transport across ALL cards; if attach fails (e.g. Spark
        // export ring unavailable), degrade cleanly to static residency without crashing serving.
        let pull_client: Option<PullTransportClient<'a>> = match pull_override {
            Some(client) => client,
            None if spark_peers.len() == online.sizing.spark_world => {
                let mut card_specs = Vec::with_capacity(card_count);
                for (card, &device_id) in devices.iter().enumerate() {
                    let pull_sizing = online
                        .sizing
                        .card_pull(card)
                        .with_context(|| format!("{family_label} missing online pull sizing for card {card}"))?;
                    card_specs.push((device_id, usize::try_from(pull_sizing.pull_area_logical_bytes)?));
                }
                match pull_attach::attach_per_card(library_arc, spark_peers, &card_specs, false, None) {
                    Ok(pull_attach::Attachment { transport, .. }) => {
                        match PullTransportClient::new_multi(
                            transport,
                            card_count,
                            online.sizing.spark_world,
                        ) {
                            Ok(client) => Some(client),
                            Err(err) => {
                                tracing::warn!(
                                    family = family_label,
                                    %err,
                                    "EXPERT_SWAP_BOUNDARY=on: pull area leases failed; falling back to static residency"
                                );
                                None
                            }
                        }
                    }
                    Err(err) => {
                        tracing::warn!(
                            family = family_label,
                            %err,
                            "EXPERT_SWAP_BOUNDARY=on: #1518 pull attach failed; falling back to static residency"
                        );
                        None
                    }
                }
            }
            None => {
                tracing::warn!(
                    family = family_label,
                    peers = spark_peers.len(),
                    world = online.sizing.spark_world,
                    "EXPERT_SWAP_BOUNDARY=on: peer count disagrees with admitted world; falling back to static residency"
                );
                None
            }
        };

        let area_leases: Vec<Option<crate::shared::experts::pull_transport::AreaLease<'a>>> =
            match &pull_client {
                Some(client) => client.area_leases().into_iter().map(Some).collect(),
                None => vec![None; card_count],
            };
        let mut repack_specs = Vec::with_capacity(card_count);
        for (((card, &device_id), area), (dest_owners, targets)) in devices
            .iter()
            .enumerate()
            .zip(area_leases)
            .zip(dest_owners_by_card.into_iter().zip(device_targets_by_card))
        {
            let _ = card;
            repack_specs.push(GpuCardRepackSpec {
                device_id,
                area,
                dest_owners,
                targets,
            });
        }
        let repack =
            GpuRepackExecutor::new_multi_card(library, repack_specs, online.sizing.staging_slots)?;
        let mut card_slot_strides = Vec::with_capacity(card_count);
        for card in 0..card_count {
            let pull_sizing = online
                .sizing
                .card_pull(card)
                .with_context(|| format!("{family_label} missing online pull sizing for card {card}"))?;
            card_slot_strides.push(pull_sizing.pull_slot_stride_bytes);
        }
        let policy_cfg = OnlinePolicyConfig {
            max_in_flight: online.sizing.staging_slots,
            max_swaps_per_step: online.sizing.staging_slots,
            decide_every_ns,
            ..Default::default()
        };
        let coordinator = OnlineSwapCoordinator::new_multi_card(
            policy_cfg,
            master,
            target_geoms_by_card,
            card_count,
            online.sizing.staging_slots,
            card_slot_strides,
            online.sizing.spark_world,
            pull_client,
            repack,
            start_ns,
        )?
        .with_routed_tp(online.sizing.routed_tp)?;
        // Construct the observer BEFORE allocating CUDA ordering event rings so any observer
        // validation error allocates zero CUDA events, and wrap each card's ring in
        // `StepEventRing` RAII so partial creation failures clean up cleanly per device.
        let observer = Arc::new(
            WaveRouteObserver::new(swappable_layer_ids, num_experts)?.with_cards(card_count)?,
        );
        let coordinator = coordinator.with_observer(Arc::clone(&observer));
        let layout = GoalLayout::from_policy_specs(&coordinator.master().policy_specs())?;
        let controller = Controller::new(layout, coordinator.global_epoch().0);
        let mut cards = Vec::with_capacity(card_count);
        for ((&device_id, stage_alias), layer_maps) in devices
            .iter()
            .zip(stage_aliases)
            .zip(card_maps)
        {
            let step_events = StepEventRing::new(library, device_id, ring_depth)?;
            let publish_events = StepEventRing::new(library, device_id, ring_depth)?;
            let reader_join_events =
                StepEventRing::new(library, device_id, ring_depth * MAX_CARD_READER_STREAMS)?;
            cards.push(DriverCard {
                device_id,
                stage_alias,
                layer_maps,
                step_events,
                publish_events,
                reader_join_events,
            });
        }
        Ok(Some(Self {
            family_label,
            library,
            observer,
            coordinator,
            controller,
            lane_synced_epoch: SwapEpoch(0),
            lane_meta_stage,
            lane_meta_stage_frame_bytes: frame_bytes,
            prefill_stage: BTreeMap::new(),
            layer_stage_offsets,
            cards,
            next_step_fence_id: 1,
            active_step_events: BTreeMap::new(),
            free_step_event_slots: (0..ring_depth).collect(),
            round_pins: Vec::new(),
            delta_scratch: Default::default(),
            share: None,
            #[cfg(any(test, feature = "test-support"))]
            fail_next: None,
            last_log_ns: start_ns,
            trace: super::trace::get().map(|trace| (trace, super::trace::ModeFile::new(trace))),
            save: online.start.saved().and_then(|saved| super::save_use::UseWriter::start(saved, start_ns)),
        }))
    }

    pub fn card_count(&self) -> usize {
        self.cards.len()
    }

    /// Thread-safe handle for querying status and submitting mode/goal requests to the paging
    /// controller enforced at step boundaries.
    pub fn controller_handle(&self) -> ControllerHandle {
        self.controller.handle()
    }

    /// Gate [`PrefillShare::set_wanted`] through the paging controller so `prefill_on_card` freezes
    /// starting in `ReportedMode::Locking`.
    pub fn set_prefill_on_card(
        &mut self,
        share: &mut PrefillShare,
        layer: usize,
        wanted: &[u64],
    ) -> Result<()> {
        if !self.controller.allows_prefill_set_change() {
            return Ok(());
        }
        share.set_wanted(layer, wanted)
    }

    fn committed_residents_of(
        coordinator: &OnlineSwapCoordinator<PullTransportClient<'a>, GpuRepackExecutor<'a>>,
    ) -> BTreeMap<usize, BTreeSet<usize>> {
        coordinator
            .master()
            .layers()
            .map(|(&layer_id, state)| (layer_id, state.resident_experts().into_iter().collect()))
            .collect()
    }

    fn transfer_counts(&self) -> (usize, usize) {
        (
            self.coordinator.staging().active_count(),
            self.coordinator.ready_commit_count(),
        )
    }

    fn drop_finish_times_if_locked(&mut self) {
        if self.controller.drops_finish_times() {
            if let Some(share) = &mut self.share {
                share.drop_finish_times();
            }
        }
    }

    fn install_decode_goal(
        &mut self,
        decode_goal: &BTreeMap<usize, BTreeSet<usize>>,
    ) -> Result<()> {
        let mut encoded: Vec<(usize, Vec<u64>)> = Vec::with_capacity(decode_goal.len());
        for (&layer_id, experts) in decode_goal {
            let state = self
                .coordinator
                .master()
                .layer(layer_id)
                .with_context(|| format!("missing online master layer {layer_id} for decode goal"))?;
            let mut words = vec![0u64; cuteafd_core::expert_cache::resident_bitset_words(state.layout.experts)];
            for &expert_id in experts {
                ensure!(
                    expert_id < state.layout.experts,
                    "layer {layer_id} decode goal expert {expert_id} out of range ({})",
                    state.layout.experts
                );
                words[expert_id / 64] |= 1u64 << (expert_id % 64);
            }
            encoded.push((layer_id, words));
        }
        for (layer_id, words) in encoded {
            self.coordinator.set_decode_on_card(layer_id, &words)?;
        }
        self.coordinator.take_decode_sets()
    }

    fn sync_controller(&mut self) -> Result<()> {
        let epoch = self.coordinator.global_epoch().0;
        let needs_snapshot = self.controller.needs_residents_snapshot(epoch);
        self.sync_controller_with_hint_inner(needs_snapshot)
    }

    #[cfg(test)]
    pub(crate) fn sync_controller_with_hint(&mut self, needs_snapshot: bool) -> Result<()> {
        self.sync_controller_with_hint_inner(needs_snapshot)
    }

    fn sync_controller_with_hint_inner(&mut self, needs_snapshot: bool) -> Result<()> {
        let epoch = self.coordinator.global_epoch().0;
        let pinned = self.coordinator.is_map_pinned();
        let (in_flight, ready_to_commit) = self.transfer_counts();
        let coordinator = &self.coordinator;
        let outcome = Self::apply_boundary_with_retry(
            &mut self.controller,
            epoch,
            pinned,
            in_flight,
            ready_to_commit,
            needs_snapshot,
            || Self::committed_residents_of(coordinator),
        )?;
        if let Some(decode_goal) = outcome.apply_decode_goal {
            // Bypass `allows_decode_share_change`: goal installation runs directly on the
            // coordinator and confirms only after succeeding (even if `resulting_epoch == epoch`).
            self.install_decode_goal(&decode_goal)?;
            let resulting_epoch = self.coordinator.global_epoch().0;
            self.controller.decode_goal_installed(resulting_epoch);
        }
        Ok(())
    }

    fn sync_controller_pinned(&mut self) {
        let epoch = self.coordinator.global_epoch().0;
        let (in_flight, ready_to_commit) = self.transfer_counts();
        // `apply_boundary` with `pinned = true` never validates residents, applies requests, or
        // returns `MissingResidentsSnapshot`.
        let _ = self.controller.apply_boundary(BoundarySnapshot {
            epoch,
            pinned: true,
            in_flight,
            ready_to_commit,
            current_residents: None,
        });
    }

    fn apply_boundary_with_retry(
        controller: &mut Controller,
        epoch: u64,
        pinned: bool,
        in_flight: usize,
        ready_to_commit: usize,
        needs_snapshot: bool,
        build_residents: impl FnOnce() -> BTreeMap<usize, BTreeSet<usize>>,
    ) -> std::result::Result<BoundaryOutcome, ControlError> {
        if !pinned && needs_snapshot {
            let residents = build_residents();
            return controller.apply_boundary(BoundarySnapshot {
                epoch,
                pinned,
                in_flight,
                ready_to_commit,
                current_residents: Some(&residents),
            });
        }
        match controller.apply_boundary(BoundarySnapshot {
            epoch,
            pinned,
            in_flight,
            ready_to_commit,
            current_residents: None,
        }) {
            Err(ControlError::MissingResidentsSnapshot) => {
                // Concurrent cross-thread `set_goal` arrived between `needs_residents_snapshot`
                // and `apply_boundary`: build the committed snapshot and retry once.
                let residents = build_residents();
                controller.apply_boundary(BoundarySnapshot {
                    epoch,
                    pinned,
                    in_flight,
                    ready_to_commit,
                    current_residents: Some(&residents),
                })
            }
            other => other,
        }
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

    /// Where the experts of `layer` lie; `None` for a layer that is not swapped.
    pub fn placement(&self, layer: usize) -> Option<Placement<'_>> {
        self.coordinator.master().layer(layer).map(|state| state.placement())
    }

    /// From now on a rule decides at the step boundaries which residents the card computes in decode
    /// ([`super::decode_share`]), beginning with all of them; without it the card computes all. For good: nobody else sets
    /// them then. For a server; runs that compare bits keep the map in their own hands, but for the last ones of
    /// `--map-lossless`.
    pub fn enable_decode_share(&mut self) -> Result<()> {
        // Fails the second time: the finish times have one reader.
        let share = DecodeShare::new(&self.observer)?;
        let all: Vec<_> = self.coordinator.master().layers().map(|(&layer, state)| (layer, vec![u64::MAX; state.decode_on_card().len()])).collect();
        for (layer, set) in all { self.coordinator.set_decode_on_card(layer, &set)?; }
        self.share = Some(share);
        Ok(())
    }

    /// With a decode share: what the card is meant to keep of the residents' use (mean of the layers), and how many sets of a layer it
    /// has changed.
    pub fn decode_share(&self) -> Option<(f64, u64)> { self.share.as_ref().map(DecodeShare::state) }

    /// A decode step of so many requests is about to begin. Not for warm-up steps. Only the decode share needs it.
    pub fn decoding(&mut self, requests: usize) {
        if let Some(share) = &mut self.share { share.requests = requests; }
    }

    /// Begin the verify step of a `--map-lossless` round. The replay and control steps also call
    /// [`Self::decoding`], but only the verify step describes the load at the next boundary.
    /// Has no effect until the decode-share rule is enabled.
    pub fn map_verify(&mut self, requests: usize) {
        if let Some(share) = &mut self.share { share.map_verify(requests); }
    }

    /// See [`OnlineSwapCoordinator::set_decode_on_card`].
    pub fn set_decode_on_card(&mut self, layer: usize, wanted: &[u64]) -> Result<()> {
        ensure!(self.share.is_none(), "the decode share decides what the card computes");
        if !self.controller.allows_decode_share_change() {
            return Ok(());
        }
        self.coordinator.set_decode_on_card(layer, wanted)
    }

    /// The whole state of the decode share's rule.
    #[cfg(test)]
    pub(crate) fn decode_share_rule(&self) -> Option<&cuteafd_core::expert_balance::Share> {
        self.share.as_ref().map(|share| &share.rule)
    }

    /// Lets the decode share, if there is one, decide at the boundary of a decode step at which the map may change. How many layers
    /// got another set.
    fn decide_share(&mut self, now: u64) -> Result<usize> {
        if !self.controller.allows_decode_share_decide() {
            return Ok(0);
        }
        match &mut self.share {
            Some(share) if !self.coordinator.is_map_pinned() => share.step(now, &mut self.coordinator),
            _ => Ok(0),
        }
    }

    /// See [`OnlineSwapCoordinator::take_decode_sets`]. A decode share decides here as in [`Self::tick`].
    pub fn take_decode_sets(&mut self) -> Result<OnlineCacheTelemetry> { self.take_decode_sets_at(now_ns()) }

    pub(crate) fn take_decode_sets_at(&mut self, now: u64) -> Result<OnlineCacheTelemetry> {
        self.drop_finish_times_if_locked();
        self.sync_controller()?;
        self.drop_finish_times_if_locked();
        self.decide_share(now)?;
        if self.controller.allows_decode_share_change() {
            let before_epoch = self.coordinator.global_epoch().0;
            self.coordinator.take_decode_sets()?;
            let after_epoch = self.coordinator.global_epoch().0;
            if after_epoch != before_epoch {
                self.controller.record_epoch_change(after_epoch);
            }
        } else {
            ensure!(!self.coordinator.is_map_pinned(), "a round holds the expert map");
        }
        Ok(self.telemetry())
    }

    fn prefill_totals(&self) -> (u64, u64, u64) {
        self.observer.prefill().map_or((0, 0, 0), WaveRouteObserver::totals)
    }

    pub fn observer(&self) -> Arc<WaveRouteObserver> {
        Arc::clone(&self.observer)
    }

    pub fn telemetry(&self) -> OnlineCacheTelemetry {
        let (split_waves, sparks_last) = super::route_observer::CACHE_STATS.split_waves();
        OnlineCacheTelemetry { split_waves, sparks_last, ..self.coordinator.telemetry() }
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
        self.sync_controller_pinned();
        epoch
    }

    /// Release the most recently acquired round-level map pin. Returns `Ok(None)` if no round pin
    /// is active (safe for RAII teardown / cancel paths).
    pub fn end_spec_round(&mut self) -> Result<Option<SwapEpoch>> {
        let Some(pin) = self.round_pins.pop() else {
            return Ok(None);
        };
        let epoch = self.coordinator.end_spec_round(pin)?;
        self.drop_finish_times_if_locked();
        self.sync_controller()?;
        self.drop_finish_times_if_locked();
        Ok(Some(epoch))
    }

    /// Explicit-token round pin API for callers managing pinned map lifetimes directly.
    pub fn pin_map(&mut self) -> (MapPinId, SwapEpoch) {
        let res = self.coordinator.begin_spec_round();
        self.sync_controller_pinned();
        res
    }

    /// Explicit-token round unpin API (fails closed on unknown or double-released tokens).
    pub fn unpin_map(&mut self, pin: MapPinId) -> Result<SwapEpoch> {
        let epoch = self.coordinator.end_spec_round(pin)?;
        self.drop_finish_times_if_locked();
        self.sync_controller()?;
        self.drop_finish_times_if_locked();
        Ok(epoch)
    }

    /// Single-card convenience wrapper for [`Self::map_state_multi`].
    pub fn map_state(
        &self,
        bitsets: &Allocation<'_>,
        share: Option<&PrefillShare>,
        card: bool,
    ) -> Result<ExpertMapState> {
        self.map_state_multi(&[bitsets], share, card)
    }

    /// The map for diagnosis across ALL attached cards, read without moving it. Tables on the cards
    /// change only in `begin_step*`, so after a step they are the ones it used. Each `bitsets[c]`
    /// owns card `c`'s bitset buffer of `begin_step*`; one that does not hold every table is
    /// refused. With `card` this waits for all work on every card, then reads every card and proves
    /// all cards hold identical `(descriptor_map, optional ragged_map, decode_on_card, prefill_share)` tables; without,
    /// it validates buffer bounds and reads host memory only without waiting.
    pub fn map_state_multi(
        &self,
        bitsets: &[&Allocation<'_>],
        share: Option<&PrefillShare>,
        card: bool,
    ) -> Result<ExpertMapState> {
        ensure!(
            bitsets.len() == self.cards.len(),
            "map_state_multi bitsets len {} != card_count {}",
            bitsets.len(),
            self.cards.len()
        );
        for (c, (bitset, drv_card)) in bitsets.iter().zip(&self.cards).enumerate() {
            ensure!(
                bitset.device.id == drv_card.device_id,
                "map_state_multi card {c} bitsets device {} != driver device {}",
                bitset.device.id,
                drv_card.device_id
            );
        }
        if card {
            for bitset in bitsets {
                bitset.device.run(|| self.library.cuda_device_synchronize())?;
            }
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
        let hex = |hash: Sha256| -> String {
            hash.finalize()[..8]
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect()
        };
        for (&layer, resident) in self.coordinator.master().layers() {
            let mut slots = vec![0u8; resident.map_bytes()];
            resident.write_maps_le(&mut slots)?;
            let mut bits = vec![0u8; resident.bitset_bytes()];
            resident.write_bitset_le(&mut bits)?;
            let prefill = share.and_then(|share| share.table(layer, &resident.placement()));
            let mut host = Sha256::new();
            host.update(&slots);
            host.update(&bits);
            if let Some((_, ref table)) = prefill {
                host.update(table);
            }
            let mut ref_digest: Option<String> = None;
            for (c, (drv_card, bitset)) in self.cards.iter().zip(bitsets).enumerate() {
                let maps = drv_card
                    .layer_maps
                    .get(&layer)
                    .with_context(|| format!("card {c} layer {layer} without device descriptor_map"))?;
                let at = |offset, len| {
                    table_at(bitset.buffer, offset, len)
                        .with_context(|| format!("card {c} layer {layer}"))
                };
                let mut tables = maps.clone();
                tables.push(at(resident.bitset_device_offset, bits.len())?);
                if let Some((offset, ref table)) = prefill {
                    tables.push(at(offset, table.len())?);
                }
                if !card {
                    continue;
                }
                let mut held = Sha256::new();
                bitset.device.run(|| {
                    for source in tables {
                        let mut read = vec![0u8; source.bytes];
                        self.library.copy_d2h_quiescent(&mut read, source)?;
                        held.update(&read);
                    }
                    Ok(())
                })?;
                let digest = hex(held);
                if let Some(ref d0) = ref_digest {
                    ensure!(
                        &digest == d0,
                        "layer {layer} card {c} device map digest {digest} disagrees with card 0 {d0}"
                    );
                } else {
                    ref_digest = Some(digest);
                }
            }
            state.host.insert(layer, hex(host));
            if let Some(digest) = ref_digest {
                state.card.insert(layer, digest);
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

    fn poll_step_event_inner(
        library: &NativeLibrary,
        cards: &[DriverCard<'_>],
        active_step_events: &mut BTreeMap<u64, (usize, Vec<bool>)>,
        free_step_event_slots: &mut VecDeque<usize>,
        fence_id: u64,
    ) -> Result<bool> {
        let Some((ring_slot, done_flags)) = active_step_events.get_mut(&fence_id) else {
            return Ok(true);
        };
        let slot = *ring_slot;
        for (c, done) in done_flags.iter_mut().enumerate() {
            if !*done {
                let card = &cards[c];
                let event = card.step_events.get(slot);
                *done = Device {
                    library,
                    id: card.device_id,
                }
                // SAFETY: live ordering event owned by `card.step_events` on `card.device_id`.
                .run(|| unsafe { library.cuda_event_query(event) })?;
            }
        }
        if done_flags.iter().all(|&d| d) {
            active_step_events.remove(&fence_id);
            free_step_event_slots.push_back(slot);
            Ok(true)
        } else {
            Ok(false)
        }
    }

    fn poll_step_event(&mut self, fence_id: u64) -> Result<bool> {
        Self::poll_step_event_inner(
            self.library,
            &self.cards,
            &mut self.active_step_events,
            &mut self.free_step_event_slots,
            fence_id,
        )
    }

    /// For [`Boundary::Pump`](super::Boundary::Pump) alone, while a round holds the map: counts the use, moves transfers and
    /// repacks on, and orders new swaps. Commits nothing, and no share decides.
    pub fn pump_transfers(&mut self) -> Result<TickSummary> {
        self.tick_at(now_ns(), false)
    }

    /// For [`Boundary::Land`](super::Boundary::Land), and for a prefill that commits its own swaps: moves ordered transfers and
    /// repacks on, and commits finished swaps unless a round holds the map. Counts no use, orders nothing, and has no way to
    /// the decode share: prefill is no running time of decode.
    pub fn land_transfers(&mut self) -> Result<TickSummary> {
        self.land_transfers_at(now_ns())
    }

    pub(crate) fn land_transfers_at(&mut self, now: u64) -> Result<TickSummary> {
        if self.steer(now)? { return Ok(TickSummary::default()); }
        self.drop_finish_times_if_locked();
        self.sync_controller()?;
        self.drop_finish_times_if_locked();
        let before_epoch = self.coordinator.global_epoch().0;
        let allow_commit = self.controller.allows_commits();
        let allow_decode_share_change = self.controller.allows_decode_share_change();
        let fences = Self::step_fences(self.library, &self.cards, &mut self.active_step_events, &mut self.free_step_event_slots);
        let mut summary = self.coordinator.tick_controlled(
            now,
            None,
            fences,
            TickGates {
                allow_commit,
                allow_order: false,
                allow_new_swaps: false,
                allow_decode_share_change,
                goal_moves: None,
            },
        )?;
        let after_epoch = self.coordinator.global_epoch().0;
        if after_epoch != before_epoch {
            self.controller.record_epoch_change(after_epoch);
        }
        let (in_flight, ready_to_commit) = self.transfer_counts();
        self.controller.note_in_flight(in_flight, ready_to_commit);
        self.drop_finish_times_if_locked();
        self.sync_controller()?;
        self.drop_finish_times_if_locked();
        summary.epoch = self.coordinator.global_epoch();
        Ok(self.record(now, summary, allow_commit, [0, 0], 0))
    }

    /// For [`Boundary::Tick`](super::Boundary::Tick), behind a decode step: counts the use, lets the decode share decide, commits
    /// finished swaps unless a round holds the map, and orders new ones. Waits for nothing.
    pub fn tick(&mut self) -> Result<TickSummary> {
        self.tick_at(now_ns(), true)
    }

    #[cfg(test)]
    pub(crate) fn coordinator_slot_card_states(&self, slot: usize) -> Option<&[super::CardTransferState]> {
        self.coordinator.slot_card_states(slot)
    }

    /// Follows the swap trace's controls. Whether they freeze the map.
    fn steer(&mut self, now: u64) -> Result<bool> {
        #[cfg(any(test, feature = "test-support"))]
        if let Some(message) = self.fail_next.take() { anyhow::bail!("{message}"); }
        let Some((trace, mode)) = &mut self.trace else { return Ok(false) };
        if let Some(controls) = mode.poll(now) {
            self.coordinator.set_controls(controls);
            let map: BTreeMap<_, _> = self.coordinator.master().layers()
                .map(|(&layer, state)| (layer, state.resident_experts())).collect();
            trace.write(serde_json::json!({"type": "map", "ns": now, "layers": map}));
        }
        Ok(self.coordinator.is_frozen())
    }

    /// Whether a step has ended on every card.
    fn step_fences<'s>(
        library: &'s NativeLibrary,
        cards: &'s [DriverCard<'a>],
        active: &'s mut BTreeMap<u64, (usize, Vec<bool>)>,
        free: &'s mut VecDeque<usize>,
    ) -> impl FnMut(u64) -> Result<bool> + 's {
        move |fence| Self::poll_step_event_inner(library, cards, active, free, fence)
    }

    /// A tick, or a pump without `allow_commit`.
    pub(crate) fn tick_at(&mut self, now: u64, allow_commit: bool) -> Result<TickSummary> {
        if self.steer(now)? { return Ok(TickSummary::default()); }
        self.drop_finish_times_if_locked();
        self.sync_controller()?;
        self.drop_finish_times_if_locked();
        let before_epoch = self.coordinator.global_epoch().0;
        let read = now_ns();
        let due = self.coordinator.decision_due(now);
        if due && self.controller.counts_use() { self.observer.drain_deltas(&mut self.delta_scratch); }
        let drained = now_ns();
        // Before the tick, which takes the sets over.
        let sets_changed = if allow_commit { self.decide_share(now)? } else { 0 };
        let shared = now_ns();
        let deltas = due.then_some(&self.delta_scratch);
        let allow_commit_now = allow_commit && self.controller.allows_commits();
        let allow_new_swaps = self.controller.allows_new_swaps();
        let allow_decode_share_change = self.controller.allows_decode_share_change();
        let moving_to_goal = allow_new_swaps && self.controller.is_moving_to_goal();
        let controller = &self.controller;
        let mut goal_moves_cb = |projected: &BTreeMap<usize, BTreeSet<usize>>,
                                 use_score: &mut dyn FnMut(usize, usize) -> f64|
         -> Result<Vec<super::control::GoalMove>> {
            controller
                .next_goal_moves(projected, use_score)
                .map_err(Into::into)
        };
        let pool_key_cb = |layer_id: usize, pool_id: usize| controller.layout().pool_key(layer_id, pool_id);
        let goal_moves = moving_to_goal.then_some((
            &mut goal_moves_cb as &mut dyn FnMut(&BTreeMap<usize, BTreeSet<usize>>, &mut dyn FnMut(usize, usize) -> f64) -> Result<Vec<super::control::GoalMove>>,
            &pool_key_cb as &dyn Fn(usize, usize) -> Option<super::policy::SwapPoolKey>,
        ));
        let fences = Self::step_fences(self.library, &self.cards, &mut self.active_step_events, &mut self.free_step_event_slots);
        let mut summary = self.coordinator.tick_controlled(
            now,
            deltas,
            fences,
            TickGates {
                allow_commit: allow_commit_now,
                allow_order: true,
                allow_new_swaps,
                allow_decode_share_change,
                goal_moves,
            },
        )?;
        let after_epoch = self.coordinator.global_epoch().0;
        if after_epoch != before_epoch {
            self.controller.record_epoch_change(after_epoch);
        }
        let (in_flight, ready_to_commit) = self.transfer_counts();
        self.controller.note_in_flight(in_flight, ready_to_commit);
        self.drop_finish_times_if_locked();
        self.sync_controller()?;
        self.drop_finish_times_if_locked();
        summary.epoch = self.coordinator.global_epoch();
        Ok(self.record(now, summary, allow_commit_now, [drained - read, shared - drained], sets_changed))
    }

    /// Saves the use when it is time, and tells the statistics, the trace and the log what a tick or a landing did. `ns` is what
    /// reading the use and deciding the share took.
    fn record(&mut self, now: u64, summary: TickSummary, publish: bool, ns: [u64; 2], sets_changed: usize) -> TickSummary {
        if let Some(save) = &mut self.save { save.tick(now, self.coordinator.policy()); }
        if summary.swaps_requested + summary.swaps_committed > 0 {
            let t = self.coordinator.telemetry();
            super::route_observer::CACHE_STATS.swaps(t.swaps_requested, t.swaps_committed);
        }
        if let Some((trace, _)) = &self.trace {
            let (parts, us) = (self.coordinator.spent(), |ns: u64| ns as f64 * 1e-3);
            trace.write(serde_json::json!({"type": "tick", "ns": now, "us": us(now_ns() - now), "drain": us(ns[0]),
                "share": us(ns[1]), "sets_changed": sets_changed,
                "fences": us(parts.fences), "observe": us(parts.observe), "commit": us(parts.commit), "repack": us(parts.repack),
                "advance": us(parts.advance), "select": us(parts.select), "publish": publish,
                "committed": summary.swaps_committed, "requested": summary.swaps_requested}));
        }
        let should_log = summary.slots_quarantined > 0
            || (summary.transport_down && self.last_log_ns == 0)
            || now.saturating_sub(self.last_log_ns) >= ONLINE_TELEMETRY_LOG_INTERVAL_NS;
        if should_log {
            self.last_log_ns = now;
            let t = self.coordinator.telemetry();
            let (prefill_card_routes, prefill_spark_routes, prefill_waves) = self.prefill_totals();
            let decode_share = super::route_observer::CACHE_STATS.decode_share();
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
                decode_kept = decode_share.map(|(kept, ..)| kept),
                decode_sets_changed = decode_share.map(|(.., changed)| changed),
                prefill_card_routes,
                prefill_spark_routes,
                prefill_waves,
                step_boundary_stalls = t.step_boundary_stalls,
                transport_down = t.transport_down,
                "EXPERT_SWAP_BOUNDARY=on telemetry"
            );
        }
        summary
    }

    /// Single-card convenience wrapper for [`Self::begin_step_multi`].
    ///
    /// # Safety
    /// See [`Self::begin_step_multi_with_prefill`].
    pub unsafe fn begin_step(
        &mut self,
        bitsets_base: *mut c_void,
        stream: *mut c_void,
    ) -> Result<(SwapEpoch, usize)> {
        // SAFETY: forwarded caller contract.
        unsafe { self.begin_step_multi_with_prefill(&[bitsets_base], None, &[stream]) }
    }

    /// Single-card convenience wrapper for [`Self::begin_step_multi_with_prefill`].
    ///
    /// # Safety
    /// See [`Self::begin_step_multi_with_prefill`].
    pub unsafe fn begin_step_with_prefill(
        &mut self,
        bitsets_base: *mut c_void,
        share: Option<&mut PrefillShare>,
        stream: *mut c_void,
    ) -> Result<(SwapEpoch, usize)> {
        // SAFETY: forwarded caller contract.
        unsafe { self.begin_step_multi_with_prefill(&[bitsets_base], share, &[stream]) }
    }

    /// Multi-card step boundary without a prefill share (one stream per card).
    ///
    /// # Safety
    /// See [`Self::begin_step_multi_streams_with_prefill`].
    pub unsafe fn begin_step_multi(
        &mut self,
        bitsets_bases: &[*mut c_void],
        streams: &[*mut c_void],
    ) -> Result<(SwapEpoch, usize)> {
        let cards: Vec<CardStepStreams<'_>> =
            streams.iter().copied().map(CardStepStreams::single).collect();
        // SAFETY: forwarded caller contract.
        unsafe { self.begin_step_multi_streams_with_prefill(bitsets_bases, None, &cards) }
    }

    /// Multi-card, multi-stream step boundary without a prefill share.
    ///
    /// # Safety
    /// See [`Self::begin_step_multi_streams_with_prefill`].
    pub unsafe fn begin_step_multi_streams(
        &mut self,
        bitsets_bases: &[*mut c_void],
        cards: &[CardStepStreams<'_>],
    ) -> Result<(SwapEpoch, usize)> {
        // SAFETY: forwarded caller contract.
        unsafe { self.begin_step_multi_streams_with_prefill(bitsets_bases, None, cards) }
    }

    /// Single-stream-per-card wrapper for [`Self::begin_step_multi_streams_with_prefill`].
    ///
    /// # Safety
    /// See [`Self::begin_step_multi_streams_with_prefill`].
    pub unsafe fn begin_step_multi_with_prefill(
        &mut self,
        bitsets_bases: &[*mut c_void],
        share: Option<&mut PrefillShare>,
        streams: &[*mut c_void],
    ) -> Result<(SwapEpoch, usize)> {
        let cards: Vec<CardStepStreams<'_>> =
            streams.iter().copied().map(CardStepStreams::single).collect();
        // SAFETY: forwarded caller contract.
        unsafe { self.begin_step_multi_streams_with_prefill(bitsets_bases, share, &cards) }
    }

    /// Before layer 0 / CUDA graph replay of a `1..=2` card decode/verify/prefill step: reserve a
    /// verified-idle ring frame across ALL cards, stage the identical updated
    /// `(descriptor_map, optional ragged_map, decode_on_card, prefill_share)` tables ONCE into the shared portable
    /// mapped host frame, enqueue stream-ordered `sm_copy_regions` onto EVERY card's
    /// `publish_stream`, and fan out a strictly device-local publication event to EVERY
    /// `reader_stream` on that card so all streams on all cards observe the exact same [`SwapEpoch`]
    /// atomically before reading any bitset, descriptor map, or weight slot.
    ///
    /// # Safety
    /// - `bitsets_bases.len() == cards.len() == self.card_count()`.
    /// - Each `bitsets_bases[c]` must point to a valid, live device allocation on card `c`'s GPU
    ///   covering every swappable layer's decode bitset (and `share`'s table when present),
    ///   disjoint from `descriptor_map`, `ragged_map` and `lane_meta_stage`.
    /// - Every `publish_stream` and `reader_stream` in `cards[c]` must be a valid, live CUDA
    ///   stream on card `c`'s GPU remaining live until all async copies and step readers complete.
    /// - Every successful call must be paired with [`Self::end_step_multi_streams`] (or
    ///   [`Self::end_step_multi`] when `reader_streams` is empty) covering EVERY reader stream that
    ///   participated on each card, and all streams must be drained before dropping this driver.
    pub unsafe fn begin_step_multi_streams_with_prefill(
        &mut self,
        bitsets_bases: &[*mut c_void],
        mut share: Option<&mut PrefillShare>,
        cards: &[CardStepStreams<'_>],
    ) -> Result<(SwapEpoch, usize)> {
        ensure!(
            bitsets_bases.len() == self.cards.len() && cards.len() == self.cards.len(),
            "online step card count mismatch (bitsets={}, cards={}, expected={})",
            bitsets_bases.len(),
            cards.len(),
            self.cards.len()
        );
        for (c, card_streams) in cards.iter().enumerate() {
            let distinct_readers = card_streams
                .reader_streams
                .iter()
                .filter(|&&s| s != card_streams.publish_stream)
                .count();
            ensure!(
                distinct_readers <= MAX_CARD_READER_STREAMS,
                "online step card {c} has {distinct_readers} reader streams > MAX_CARD_READER_STREAMS ({MAX_CARD_READER_STREAMS})"
            );
        }
        ensure!(
            share.is_some() != self.prefill_stage.is_empty(),
            "online step with a mismatched prefill share"
        );
        // A second step would publish another map between the two halves of a split wave.
        ensure!(
            share.is_none() || self.coordinator.epochs().lane_epoch(0).is_none(),
            "{} online step begun inside another one",
            self.family_label
        );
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
                let (&oldest_fid, &(oldest_slot, ref done_flags)) = self
                    .active_step_events
                    .iter()
                    .next()
                    .context("online step event ring empty with no active events")?;
                for (c, &done) in done_flags.iter().enumerate() {
                    if !done {
                        let card = &self.cards[c];
                        let oldest_event = card.step_events.get(oldest_slot);
                        Device {
                            library: self.library,
                            id: card.device_id,
                        }
                        // SAFETY: live ordering event owned by `card.step_events`.
                        .run(|| unsafe { self.library.cuda_event_synchronize(oldest_event) })?;
                    }
                }
                self.active_step_events.remove(&oldest_fid);
                oldest_slot
            }
        };
        let started = self.trace.as_ref().map(|_| now_ns());
        let synced = self.lane_synced_epoch;
        let (epoch, changed) = self.coordinator.begin_all_lanes_step(synced)?;
        let allow_prefill = self.controller.allows_prefill_set_change();
        let shares: BTreeSet<usize> = share
            .as_ref()
            .map_or_else(BTreeSet::new, |share| share.due_if_allowed(&changed, allow_prefill));
        if !changed.is_empty() || !shares.is_empty() {
            let frame_base = ring_slot * self.lane_meta_stage_frame_bytes;
            let stage_bytes = &mut self.lane_meta_stage.bytes_mut()
                [frame_base..frame_base + self.lane_meta_stage_frame_bytes];
            let mut staged_layers: Vec<(usize, usize, usize, usize, usize)> =
                Vec::with_capacity(changed.len());
            for &layer_id in &changed {
                let state = self
                    .coordinator
                    .master()
                    .layer(layer_id)
                    .with_context(|| format!("missing online master layer {layer_id}"))?;
                let &(desc_off, bit_off) = self
                    .layer_stage_offsets
                    .get(&layer_id)
                    .with_context(|| format!("missing online stage offsets for layer {layer_id}"))?;
                let desc_len = state.map_bytes();
                let bit_len = state.bitset_bytes();
                state.write_maps_le(&mut stage_bytes[desc_off..desc_off + desc_len])?;
                state.write_bitset_le(&mut stage_bytes[bit_off..bit_off + bit_len])?;
                staged_layers.push((
                    layer_id,
                    desc_off,
                    bit_off,
                    bit_len,
                    state.bitset_device_offset,
                ));
            }
            let mut staged_prefill: Vec<(usize, usize, usize)> = Vec::with_capacity(shares.len());
            if let Some(share) = share.as_deref_mut() {
                for &layer_id in &shares {
                    let state = self
                        .coordinator
                        .master()
                        .layer(layer_id)
                        .with_context(|| {
                            format!("prefill share of layer {layer_id}, which has no online map")
                        })?;
                    let offset = *self
                        .prefill_stage
                        .get(&layer_id)
                        .with_context(|| format!("missing prefill stage offset for layer {layer_id}"))?;
                    let len = state.bitset_bytes();
                    let device_off = share.publish_if_allowed(
                        layer_id,
                        &state.placement(),
                        &mut stage_bytes[offset..offset + len],
                        allow_prefill,
                    )?;
                    staged_prefill.push((device_off, offset, len));
                }
            }

            let mut regions: Vec<(*mut c_void, *const c_void, u64)> =
                Vec::with_capacity(staged_layers.len() * 2 + staged_prefill.len());
            for (c, card) in self.cards.iter().enumerate() {
                regions.clear();
                let alias_base = card.stage_alias.wrapping_byte_add(frame_base);
                let bitsets_base = bitsets_bases[c];
                for &(layer_id, desc_off, bit_off, bit_len, bit_dev_off) in &staged_layers {
                    let maps = card
                        .layer_maps
                        .get(&layer_id)
                        .with_context(|| {
                            format!("missing card {c} descriptor_map pointer for layer {layer_id}")
                        })?;
                    stage_map_regions(&mut regions, maps, alias_base, desc_off);
                    regions.push((
                        bitsets_base.wrapping_byte_add(bit_dev_off),
                        alias_base.wrapping_byte_add(bit_off) as *const c_void,
                        bit_len as u64,
                    ));
                }
                for &(device_off, stage_off, len) in &staged_prefill {
                    regions.push((
                        bitsets_base.wrapping_byte_add(device_off),
                        alias_base.wrapping_byte_add(stage_off) as *const c_void,
                        len as u64,
                    ));
                }
                let publish_stream = cards[c].publish_stream;
                let reader_streams = cards[c].reader_streams;
                let publish_event = card.publish_events.get(ring_slot);
                Device {
                    library: self.library,
                    id: card.device_id,
                }
                .run(|| {
                    for chunk in regions.chunks(cuteafd_ffi::peer_exchange::SM_COPY_MAX_REGIONS) {
                        // SAFETY: forwarded from caller's `begin_step_multi_streams_with_prefill`
                        // safety contract: portable mapped `lane_meta_stage` ring frame is verified
                        // idle across all cards, device ranges are valid and non-overlapping on
                        // `card.device_id`, and `publish_stream` stays live until completion / drain.
                        unsafe {
                            self.library.sm_copy_regions(chunk, publish_stream)?;
                        }
                    }
                    let has_readers = reader_streams.iter().any(|&s| s != publish_stream);
                    if has_readers {
                        // SAFETY: `publish_event`, `publish_stream`, and every `reader` live on `card.device_id`.
                        unsafe {
                            self.library.cuda_event_record(publish_event, publish_stream)?;
                            for &reader in reader_streams {
                                if reader != publish_stream {
                                    self.library.cuda_stream_wait_event(reader, publish_event)?;
                                }
                            }
                        }
                    }
                    Ok(())
                })?;
            }
            self.lane_synced_epoch = epoch;
        }
        if let (Some((trace, _)), Some(started)) = (&self.trace, started) {
            trace.write(serde_json::json!({"type": "step", "ns": started, "us": (now_ns() - started) as f64 * 1e-3, "changed_layers": changed.len()}));
        }
        Ok((epoch, ring_slot))
    }

    /// Single-card convenience wrapper for [`Self::end_step_multi`].
    ///
    /// # Safety
    /// See [`Self::end_step_multi`].
    pub unsafe fn end_step(
        &mut self,
        token: (SwapEpoch, usize),
        stream: *mut c_void,
    ) -> Result<()> {
        // SAFETY: forwarded caller contract.
        unsafe { self.end_step_multi(token, &[stream]) }
    }

    /// End of a `1..=2` card decode/verify/prefill step (one stream per card).
    ///
    /// # Safety
    /// See [`Self::end_step_multi_streams`].
    pub unsafe fn end_step_multi(
        &mut self,
        token: (SwapEpoch, usize),
        streams: &[*mut c_void],
    ) -> Result<()> {
        let cards: Vec<CardStepStreams<'_>> =
            streams.iter().copied().map(CardStepStreams::single).collect();
        // SAFETY: forwarded caller contract.
        unsafe { self.end_step_multi_streams(token, &cards) }
    }

    /// End of a `1..=2` card, multi-stream decode/verify/prefill step: on each card `c`, record a
    /// strictly device-local join event on every distinct `reader_stream`, make `publish_stream`
    /// wait on those join events, and THEN record the ring-slot completion event on `publish_stream`.
    /// Evicted expert slots and this step's `lane_meta_stage` frame stay protected until EVERY
    /// participating stream on EVERY card completes (zero host drains, zero cross-card waits).
    ///
    /// # Safety
    /// - `cards.len() == self.card_count()`, and every `publish_stream` and `reader_stream` in
    ///   `cards[c]` must be a live CUDA stream on card `c`'s GPU remaining live until recorded
    ///   events complete or are drained before dropping this driver.
    /// - `(epoch, ring_slot)` must be the exact unreleased token from the matching `begin_step*`.
    pub unsafe fn end_step_multi_streams(
        &mut self,
        (epoch, ring_slot): (SwapEpoch, usize),
        cards: &[CardStepStreams<'_>],
    ) -> Result<()> {
        ensure!(
            cards.len() == self.cards.len(),
            "online end_step_multi_streams cards len {} != card_count {}",
            cards.len(),
            self.cards.len()
        );
        for (c, card_streams) in cards.iter().enumerate() {
            let distinct_readers = card_streams
                .reader_streams
                .iter()
                .filter(|&&s| s != card_streams.publish_stream)
                .count();
            ensure!(
                distinct_readers <= MAX_CARD_READER_STREAMS,
                "online end_step_multi_streams card {c} has {distinct_readers} reader streams > MAX_CARD_READER_STREAMS ({MAX_CARD_READER_STREAMS})"
            );
        }
        for (c, card) in self.cards.iter().enumerate() {
            let event = card.step_events.get(ring_slot);
            let publish_stream = cards[c].publish_stream;
            let reader_streams = cards[c].reader_streams;
            let join_base = ring_slot * MAX_CARD_READER_STREAMS;
            Device {
                library: self.library,
                id: card.device_id,
            }
            // SAFETY: every event belongs to `card` on `card.device_id` and every stream is live on `card.device_id`.
            .run(|| unsafe {
                let mut join_idx = 0usize;
                for &reader in reader_streams {
                    if reader != publish_stream {
                        let join_event = card.reader_join_events.get(join_base + join_idx);
                        self.library.cuda_event_record(join_event, reader)?;
                        self.library.cuda_stream_wait_event(publish_stream, join_event)?;
                        join_idx += 1;
                    }
                }
                self.library.cuda_event_record(event, publish_stream)
            })?;
        }
        let fence_id = self.next_step_fence_id;
        self.next_step_fence_id = self.next_step_fence_id.wrapping_add(1).max(1);
        self.active_step_events
            .insert(fence_id, (ring_slot, vec![false; self.cards.len()]));
        self.coordinator.end_all_lanes_step(epoch, fence_id)
    }
}

impl Drop for OnlineStepDriver<'_> {
    fn drop(&mut self) {
        // The waves since the last decision, in a short session all of them, are still with the observer.
        self.observer.drain_deltas(&mut self.delta_scratch);
        self.coordinator.observe(now_ns(), &self.delta_scratch);
        if let Some(save) = self.save.take() { save.finish(self.coordinator.policy()); }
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

#[test]
fn compact_publication_uses_committed_slots_and_exact_device_ranges() -> Result<()> {
    use super::epoch::{compact_master, ReaderEpochTracker};
    use crate::shared::experts::exl3::Exl3Weights;
    use cuteafd_loader_placement::formats::fitq2::ExpertTileOrder;

    let mut widths = [4; 17];
    widths[16] = 1;
    let mut master = compact_master(&widths, 16)?;
    let state = master.layer(3).unwrap();
    let layout = super::epoch::compact_init(&widths, 16).layout;
    let buffers = layout.buffers.iter().enumerate().map(|(i, b)| CuteafdDeviceBuffer {
        ptr: ((i + 1) << 24) as *mut c_void,
        bytes: b.bytes,
        ..Default::default()
    }).collect();
    let weights = Exl3Weights::fitq2_rtx_for_test(
        layout, ExpertTileOrder::InputMajor, 1024, false, buffers,
    );
    let mut target = Fitq2LayerDeviceTarget::from_rtx_weights(&weights)?;
    let n = state.descriptor_map_bytes();
    let maps = publication_maps(state, &target)?;
    assert_eq!(maps.len(), 2);
    assert_eq!(maps[0].ptr, weights.buffer("descriptor_map")?.ptr);
    assert_eq!(maps[1].ptr, weights.buffer("ragged_map")?.ptr);
    assert_eq!(master.total_lane_meta_stage_bytes(), 2 * n + state.bitset_bytes());
    let mut regions = Vec::new();
    let alias = 0x8000usize as *mut c_void;
    stage_map_regions(&mut regions, &maps, alias, 48);
    assert_eq!(regions, [
        (maps[0].ptr, alias.wrapping_byte_add(48).cast_const(), n as u64),
        (maps[1].ptr, alias.wrapping_byte_add(48 + n).cast_const(), n as u64),
    ]);
    target.ragged_map.as_mut().unwrap().bytes -= 1;
    assert!(publication_maps(state, &target).is_err());
    target.ragged_map = Some(target.descriptor_map);
    assert!(publication_maps(state, &target).is_err());
    target.ragged_map = None;
    assert!(publication_maps(state, &target).is_err());

    let snapshot = |master: &MasterResidentTable| -> Result<Vec<u8>> {
        let state = master.layer(3).unwrap();
        let mut frame = vec![0xa5; master.total_lane_meta_stage_bytes()];
        let (maps, bits) = frame.split_at_mut(2 * n);
        state.write_maps_le(maps)?;
        state.write_bitset_le(bits)?;
        Ok(frame)
    };
    let word = |frame: &[u8], row: usize, eid: usize| {
        let offset = (row * widths.len() + eid) * 4;
        i32::from_le_bytes(frame[offset..offset + 4].try_into().unwrap())
    };
    let before = snapshot(&master)?;
    // The last original resident was released into the reserve before epoch zero.
    assert_eq!((word(&before, 1, 15), word(&before, 4, 15)), (-1, 0));
    let key = master.policy_specs()[0].expert_pools[16].unwrap();
    let slot = master.reserve_dest_bundle(3, key)?.unwrap();
    assert_eq!(snapshot(&master)?, before);
    master.commit_swap(3, 16, 0, slot, &ReaderEpochTracker::new(1)?)?;
    let after = snapshot(&master)?;
    assert_eq!((word(&after, 1, 0), word(&after, 2, 0)), (-1, -1));
    assert_eq!((word(&after, 4, 0), word(&after, 5, 0)), (0, 0));
    assert_eq!((word(&after, 1, 16), word(&after, 2, 16)), (15, 0));
    assert_eq!((word(&after, 4, 16), word(&after, 5, 16)), ((60 << 12) | 1, 1));
    assert_eq!(&after[2 * n..], &0x17ffe_u64.to_le_bytes());
    Ok(())
}
