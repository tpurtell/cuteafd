//! Reusable pure-CPU single-card `#1518` pull + `OnlineStepDriver` test fixture (`#1746`).
//!
//! Avoids duplicating `Producer`/`Link`/`PullTransport` scaffolding across family crates
//! when verifying `scheduler::Backend::at_expert_boundary` with real `OnlineStepDriver`
//! instances built via [`OnlineStepDriver::start_multi_with_pull_for_test`].

use super::{
    build_fitq2_spark_export_spec, Boundary, Fitq2LayerDeviceTarget, Next, OnlineStepDriver,
    PullTransportClient, RepackDestOwner, SparkPoolMode,
};
use crate::shared::{
    experts::{
        exl3::fitq2::residency_for_fitq2_layer,
        pull::{Link, Op, Stamps},
        pull_ring::{
            self as ring, testing::Arena, Catalog, Copier, Producer, BATCH, HEAD_WORDS, ORDERS,
            PIECE, STATUS,
        },
        pull_transport::{AreaMemory, PullTransport},
    },
    fitq2_staging::{stage_routed_layer, HostArenaSink},
    memory::{
        device::{Allocation, Device, Stream},
        Tag,
    },
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::expert_cache::{
    plan_balanced_static_startup_fill, ExpertSwapBoundary, StartupFillBudget,
    V1_MAX_LOCAL_SLOTS_PER_LAYER,
};
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary};
use cuteafd_loader_placement::{
    formats::{
        fitq2::{
            plan_partial_routed_layer_staging, plan_routed_layer_staging_ep, rank_arena_layout,
            ExpertTileOrder, RoutedLayerStaging,
        },
        fitq2_writer_fixture::materialize_fitq2_writer_3code,
    },
    placement::expert_cache::{
        extract_online_expert_codes, fitq2_startup_layer_specs, Fitq2OnlineCacheAdmission,
        Fitq2PartialCacheAdmission, Fitq2SplitWorkSizing, OnlinePullPlanSizing,
        OnlinePullTopology,
    },
    plan::checkpoint::{CheckpointView, CoreView},
    V41Exl3Layer,
};
use cuteafd_transport::ExpertProtocolV2RouteEntry;
use std::{
    collections::BTreeMap,
    path::Path,
    sync::{
        atomic::{
            AtomicBool, AtomicUsize,
            Ordering::{Acquire, Release},
        },
        Arc, Condvar, Mutex,
    },
    time::{Duration, Instant},
};

/// Default layer in `fitq2_writer_3code`: flat `fq1p25`, 4 experts, hidden = intermediate = 256,
/// so both cold experts (`2` and `3`) share the same code pair as residents `[0, 1]`.
pub const FIXTURE_LAYER_ID: usize = 2;
pub const FIXTURE_PREFIX: &str = "model.layers.2.mlp";
pub const FIXTURE_NUM_EXPERTS: usize = 4;
pub const FIXTURE_HIDDEN: usize = 256;
pub const FIXTURE_RESIDENT_INIT: [usize; 2] = [0, 1];
pub const FIXTURE_COLD_EXPERT: usize = 3;
pub const FIXTURE_OTHER_COLD_EXPERT: usize = 2;

struct HostRankCopier {
    base: *mut u8,
    payloads: BTreeMap<(u32, u32), Vec<u8>>,
    queued: Vec<(u32, u32, usize, usize, usize)>,
    marked: usize,
}

// SAFETY: `base` points into the paired `Arc<Arena>` retained inside `SingleCardRingLink`.
unsafe impl Send for HostRankCopier {}

impl Copier for HostRankCopier {
    fn copy(&mut self, layer: u32, expert: u32, from: usize, to: usize, bytes: usize) -> Result<()> {
        ensure!(to + bytes <= ring::RING, "copy past ring");
        self.queued.push((layer, expert, from, to, bytes));
        Ok(())
    }
    fn mark(&mut self) -> Result<()> {
        self.marked = self.queued.len();
        Ok(())
    }
    fn done(&mut self) -> Result<bool> {
        for (layer, expert, from, to, bytes) in self.queued.drain(..self.marked) {
            let src = &self.payloads[&(layer, expert)][from..from + bytes];
            // SAFETY: bounds checked in `copy` and `Arena` stays live for `self`.
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), self.base.add(to), bytes);
            }
        }
        self.marked = 0;
        Ok(true)
    }
}

struct SingleCardRingLink {
    arena: Arc<Arena>,
    producer: Producer<HostRankCopier>,
    heads: Vec<u64>,
    card_ptr: (*mut u8, usize),
    data_done: Arc<(Mutex<usize>, Condvar)>,
    /// While it is set the Spark does nothing: the transfer stays under way. After a second its ticket ends as stalled.
    held: Arc<AtomicBool>,
}

// SAFETY: `arena` is owned by `self`, and `card_ptr` points into the host-backed `Allocation`
// retained inside `PullTransport` until after its worker thread joins on drop.
unsafe impl Send for SingleCardRingLink {}

impl Link for SingleCardRingLink {
    fn ranks(&self) -> usize {
        1
    }
    fn start(&mut self, _rank: usize, op: Op, _card: u8) -> Result<bool> {
        match op {
            Op::Write { index, words, count } => {
                for i in 0..count {
                    self.arena.word(ORDERS, index + i).store(words[i], Release);
                }
                if self.held.load(Acquire) { return Ok(true); }
                self.producer.step(BATCH)?;
                self.producer.step(0)?;
            }
            Op::Head if self.held.load(Acquire) => {}
            Op::Head => {
                self.producer.step(BATCH)?;
                self.producer.step(0)?;
                for i in 0..HEAD_WORDS {
                    self.heads[i] = self.arena.word(STATUS, i).load(Acquire);
                }
            }
            Op::Data { slot, bytes, card: _, offset } => {
                let src = self.arena.bytes(slot * PIECE, bytes);
                let (base, len) = self.card_ptr;
                let off = usize::try_from(offset)?;
                ensure!(off + bytes <= len, "card 0 pull data exceeds area");
                // SAFETY: `off + bytes <= len` and the host-backed CPU fixture allocation stays live.
                unsafe {
                    std::ptr::copy_nonoverlapping(src.as_ptr(), base.add(off), bytes);
                }
                let (lock, cv) = &*self.data_done;
                let mut count = lock.lock().unwrap();
                *count += 1;
                cv.notify_all();
            }
        }
        Ok(true)
    }
    fn done(&mut self, _rank: usize) -> Result<bool> {
        Ok(true)
    }
    fn head(&self, _rank: usize, index: usize) -> u64 {
        self.heads[index]
    }
    fn fail(&mut self, _reason: &str) -> bool {
        true
    }
}

struct DeviceAreaMemory<'a>(Allocation<'a>);

impl AreaMemory for DeviceAreaMemory<'_> {
    fn buffer(&self) -> CuteafdDeviceBuffer {
        self.0.buffer
    }
}

/// Wait until the fixture's pull link completes at least `target` `Op::Data` transfers.
pub fn wait_data_done(data_done: &(Mutex<usize>, Condvar), target: usize) -> Result<()> {
    let (lock, cv) = data_done;
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut guard = lock.lock().unwrap();
    while *guard < target {
        let now = Instant::now();
        ensure!(now < deadline, "timed out waiting for {target} pull Op::Data completions (got {})", *guard);
        let (next, _) = cv.wait_timeout(guard, deadline - now).unwrap();
        guard = next;
    }
    Ok(())
}

/// Record `waves` masked cold misses for `expert` on `FIXTURE_LAYER_ID`.
pub fn seed_masked_misses(observer: &super::WaveRouteObserver, layer_id: usize, expert: u32, waves: usize) {
    let routes = [ExpertProtocolV2RouteEntry {
        row_index: 0,
        expert_id: expert,
        gate_weight: 1.0,
    }];
    for _ in 0..waves {
        observer.record_masked_wave(layer_id, 1, &routes, &[0b1u32]);
    }
}

/// Materialize the tiny 3-code FITQ 2.0 checkpoint and construct a single-card `PullTransportClient`
/// paired with `staging`, `online_admission`, and `Fitq2LayerDeviceTarget`.
pub fn build_single_card_fixture_parts<'a>(
    library: &'a Arc<NativeLibrary>,
    snap_dir: &Path,
    layer_id: usize,
    prefix: &str,
    resident_init: &[usize],
    k_stage: usize,
) -> Result<SingleCardParts<'a>> {
    single_card_parts(library, snap_dir, layer_id, prefix, resident_init, k_stage, Arc::default())
}

type SingleCardParts<'a> = (
    RoutedLayerStaging,
    Fitq2PartialCacheAdmission,
    Fitq2LayerDeviceTarget,
    Vec<Box<dyn RepackDestOwner + 'a>>,
    PullTransportClient<'a>,
    Arc<(Mutex<usize>, Condvar)>,
);

fn single_card_parts<'a>(
    library: &'a Arc<NativeLibrary>,
    snap_dir: &Path,
    layer_id: usize,
    prefix: &str,
    resident_init: &[usize],
    k_stage: usize,
    held: Arc<AtomicBool>,
) -> Result<SingleCardParts<'a>> {
    materialize_fitq2_writer_3code(snap_dir)?;
    let view = CheckpointView::select(snap_dir, CoreView::Original)?;
    let d0 = Device { library, id: 0 };
    let tag = Tag::workspace("test/prefill-land-1746");

    let staging = plan_partial_routed_layer_staging(
        &view,
        prefix,
        1,
        0,
        false,
        false,
        ExpertTileOrder::InputMajor,
        resident_init,
    )?;
    let res = residency_for_fitq2_layer(V41Exl3Layer::Backbone(layer_id), &staging)?;
    let mut owned: Vec<Allocation<'a>> = Vec::new();
    let mut mk = |name: &str| -> Result<CuteafdDeviceBuffer> {
        let bytes = res
            .buffers
            .iter()
            .find(|b| b.name == name)
            .map_or(256, |b| b.bytes.max(256));
        let alloc = Allocation::new(d0, bytes, tag)?;
        let buf = alloc.buffer;
        owned.push(alloc);
        Ok(buf)
    };
    let descriptor_map = mk("descriptor_map")?;
    let gate_suh = Some(mk("gate_suh")?);
    let up_suh = mk("up_suh")?;
    let down_svh = mk("down_svh")?;
    let intermediate_rotations = mk("intermediate_rotations")?;
    let mut tier_w13 = Vec::with_capacity(res.tiers.len());
    let mut tier_w2 = Vec::with_capacity(res.tiers.len());
    let mut tier_w13_srow = Vec::with_capacity(res.tiers.len());
    let mut tier_w2_srow = Vec::with_capacity(res.tiers.len());
    for t in 0..res.tiers.len() {
        tier_w13.push(mk(&format!("tier{t}_w13"))?);
        tier_w2.push(mk(&format!("tier{t}_w2"))?);
        tier_w13_srow.push(mk(&format!("tier{t}_w13_srow"))?);
        tier_w2_srow.push(mk(&format!("tier{t}_w2_srow"))?);
    }
    let target = Fitq2LayerDeviceTarget {
        layer_id,
        world: 1,
        rank: 0,
        hidden: staging.hidden,
        global_intermediate: staging.global_intermediate,
        local_intermediate: staging.local_intermediate,
        intermediate_offset: staging.intermediate_start,
        experts: staging.experts,
        gated: staging.gated,
        tile_order: staging.tile_order,
        tiers: res.tiers.clone(),
        projection_counts: res.projection_counts.clone(),
        descriptor_map,
        ragged_map: None,
        gate_suh,
        up_suh,
        down_svh,
        intermediate_rotations,
        tier_w13,
        tier_w2,
        tier_w13_srow,
        tier_w2_srow,
    };

    let sp_plan = plan_routed_layer_staging_ep(
        &view,
        prefix,
        1,
        0,
        1,
        0,
        true,
        false,
        ExpertTileOrder::InputMajor,
    )?;
    let mut sink = HostArenaSink::new(
        cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new(
            format!("prefill-land-1746-spark-{layer_id}"),
            sp_plan.arena_regions.clone(),
        )?,
    );
    stage_routed_layer(view.snapshot(), &sp_plan, &mut sink)?;
    let sp_res = residency_for_fitq2_layer(V41Exl3Layer::Backbone(layer_id), &sp_plan)?;
    let spec = build_fitq2_spark_export_spec(&sp_res, ExpertTileOrder::InputMajor)?;
    let mut sizes = Vec::with_capacity(spec.experts.len());
    let mut payloads = BTreeMap::new();
    for (eid, exp) in spec.experts.iter().enumerate() {
        let mut bytes = Vec::with_capacity(exp.total_bytes);
        for ext in &exp.extents {
            let src = sink.view_bytes(&ext.buffer_name)?;
            bytes.extend_from_slice(&src[ext.offset..ext.offset + ext.bytes]);
        }
        sizes.push(exp.total_bytes as u32);
        payloads.insert((layer_id as u32, eid as u32), bytes);
    }
    let catalog = Catalog::new([(layer_id as u32, sizes)]);
    let arena = Arc::new(Arena::new());
    arena.word(ORDERS, ring::EPOCH).store(1, Release);
    let copier = HostRankCopier {
        base: arena.base(),
        payloads,
        queued: Vec::new(),
        marked: 0,
    };
    // SAFETY: `arena` lives alongside `producer` inside `SingleCardRingLink`.
    let mut producer = unsafe { Producer::new(arena.base(), copier, catalog.clone()) }?;
    producer.step(0)?;

    let split = Fitq2SplitWorkSizing::compute(4, staging.hidden, 1, staging.experts, 1)?;
    let online_sizing = OnlinePullPlanSizing::compute_with_tp_for_cards(
        &view,
        staging.hidden,
        staging.global_intermediate,
        staging.experts,
        staging.gated,
        OnlinePullTopology {
            rtx_world: 1,
            spark_world: 1,
            routed_tp: 1,
        },
        1,
    )?
    // With room for a prefill share, which only some tests attach.
    .with_prefill_bitsets(staging.experts, 1)?;
    let specs = fitq2_startup_layer_specs(&view, &[(layer_id, prefix.to_owned(), 1u8, false)], 1, 0)?;
    let plan = plan_balanced_static_startup_fill(
        &specs,
        &StartupFillBudget {
            boundary: ExpertSwapBoundary::On,
            cache_bytes: 64 << 20,
            per_layer_local_cap: V1_MAX_LOCAL_SLOTS_PER_LAYER,
            arena_alignment_bytes: 256,
            exec_workspace_bytes: 0,
            decode_lanes: 1,
            split_work_bytes: 0,
        },
        None,
    )?;
    let arena_layout = rank_arena_layout(0, "fitq2", &[&staging])?;
    let online = Fitq2OnlineCacheAdmission {
        sizing: online_sizing.clone(),
        expert_codes: extract_online_expert_codes(&specs, &[layer_id]),
        start: Default::default(),
    };
    let cache_admission = Fitq2PartialCacheAdmission {
        plan,
        rtx_layers: vec![(layer_id, staging.clone())],
        partial_layer_ids: vec![layer_id],
        arena_layout,
        card1: None,
        spark_pool_mode: SparkPoolMode::Complete,
        workspace_rows: 4,
        card_workspace: [4096, 4096],
        card_scratch: vec![4096],
        split,
        online: Some(online),
        saved_use: None,
        reference_off_onboard_layers: 0,
        reference_off_arena_bytes: 0,
    };

    let area_bytes = usize::try_from(online_sizing.card_pull(0)?.pull_area_logical_bytes)?;
    let area = Allocation::new(d0, area_bytes, tag)?;
    let card_ptr = (area.buffer.ptr.cast::<u8>(), area.buffer.bytes);
    let data_done = Arc::new((Mutex::new(0usize), Condvar::new()));
    let link = SingleCardRingLink {
        arena,
        producer,
        heads: vec![0; HEAD_WORDS],
        card_ptr,
        data_done: Arc::clone(&data_done),
        held,
    };
    static STAMP_SEQ: AtomicUsize = AtomicUsize::new(0);
    let _ = STAMP_SEQ.fetch_add(1, Acquire);
    let stamps: &'static Stamps = Box::leak(Box::default());
    stamps.restart(0);
    let transport = PullTransport::start(
        link,
        vec![Box::new(DeviceAreaMemory(area))],
        &[catalog],
        stamps,
        |_, _| {},
    )?;
    let pull_client = PullTransportClient::new(transport, 0, 1)?;
    // Keep `k_stage` referenced cleanly if callers customize it in the future.
    let _ = k_stage;
    Ok((
        staging,
        cache_admission,
        target,
        vec![Box::new(owned)],
        pull_client,
        data_done,
    ))
}

/// Build an [`OnlineStepDriver`] via [`OnlineStepDriver::start_multi_with_pull_for_test`] on
/// `FIXTURE_LAYER_ID` with resident `[0, 1]` and live single-Spark `#1518` pull transport.
pub fn build_single_card_driver<'a>(
    library: &'a Arc<NativeLibrary>,
    snap_dir: &Path,
    family_label: &'static str,
) -> Result<(
    OnlineStepDriver<'a>,
    Stream<'a>,
    Arc<(Mutex<usize>, Condvar)>,
)> {
    build_held_single_card_driver(library, snap_dir, family_label, Arc::default())
}

/// [`build_single_card_driver`], whose transfers stay under way while `held` is set, for less than a second.
pub fn build_held_single_card_driver<'a>(
    library: &'a Arc<NativeLibrary>,
    snap_dir: &Path,
    family_label: &'static str,
    held: Arc<AtomicBool>,
) -> Result<(
    OnlineStepDriver<'a>,
    Stream<'a>,
    Arc<(Mutex<usize>, Condvar)>,
)> {
    let d0 = Device { library, id: 0 };
    let stream = Stream::new(d0)?;
    let (staging, cache, target, owners, pull_client, data_done) = single_card_parts(
        library,
        snap_dir,
        FIXTURE_LAYER_ID,
        FIXTURE_PREFIX,
        &FIXTURE_RESIDENT_INIT,
        1,
        held,
    )?;
    let online = cache
        .online
        .as_ref()
        .context("fixture online admission missing")?;
    let mut host_bitsets = vec![0u8; usize::try_from(cache.split.bitset_bytes)?];
    let mut layer_skip_spark = BTreeMap::from([(FIXTURE_LAYER_ID, (0usize, false))]);
    let driver = OnlineStepDriver::start_multi_with_pull_for_test(
        family_label,
        library,
        &[0],
        FIXTURE_NUM_EXPERTS,
        &[(FIXTURE_LAYER_ID, &staging, 0)],
        SparkPoolMode::Complete,
        online,
        Some(pull_client),
        |card, lid| {
            ensure!(card == 0 && lid == FIXTURE_LAYER_ID, "unexpected target ({card}, {lid})");
            Ok(Some(target.clone()))
        },
        vec![owners],
        &mut host_bitsets,
        &mut layer_skip_spark,
    )?
    .context("fixture partial layer must instantiate OnlineStepDriver")?;
    Ok((driver, stream, data_done))
}

/// Drive the shared `#1746` prefill-boundary landing contract through a family's real hooks:
/// 1. Order cold expert `3` on a decode `tick` while the expert map is pinned (`begin_round`).
/// 2. Buffer 8 masked decode misses for cold expert `2` (must stay buffered, never ordered).
/// 3. Wait for the `#1518` pull to copy bytes, call `land()` while pinned -> advances pull/repack
///    and **defers** commit (`swaps_committed == 0`, `swaps_deferred_by_pin >= 1`, Ask `#455`).
/// 4. Unpin (`end_round`) and call `land()` -> commits swap (`swaps_committed == 1`) with
///    `swaps_requested == 1` and `observer.buffered(layer_id, 2) == 8`.
/// 5. Serve nothing more: waiting only as [`Boundary::Order`] says, the idle server counts the use, orders expert `2` and commits its
///    swap, and nothing is left to wait for but a request or a ring ([`idle_until_quiet`]).
pub fn assert_online_land_contract(
    label: &str,
    driver_telemetry: impl Fn() -> super::OnlineCacheTelemetry,
    observer: &super::WaveRouteObserver,
    data_done: &(Mutex<usize>, Condvar),
    mut at: impl FnMut(Boundary) -> Result<Next>,
    release: impl FnOnce(),
) -> Result<()> {
    at(Boundary::Hold)?;
    seed_masked_misses(observer, FIXTURE_LAYER_ID, FIXTURE_COLD_EXPERT as u32, 8);
    at(Boundary::Tick)?;
    let t0 = driver_telemetry();
    ensure!(t0.swaps_requested == 1, "{label}: decode tick must order 1 swap, got {t0:?}");
    ensure!(t0.swaps_committed == 0, "{label}: pinned decode tick must not commit, got {t0:?}");

    seed_masked_misses(observer, FIXTURE_LAYER_ID, FIXTURE_OTHER_COLD_EXPERT as u32, 8);
    wait_data_done(data_done, 1)?;

    // Advance the completed pull through async repack and confirm pin deferral.
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        at(Boundary::Land)?;
        let t = driver_telemetry();
        ensure!(t.swaps_committed == 0, "{label}: pinned land must defer commit, got {t:?}");
        ensure!(t.swaps_requested == 1, "{label}: land must not order new swaps, got {t:?}");
        ensure!(
            observer.buffered(FIXTURE_LAYER_ID, FIXTURE_OTHER_COLD_EXPERT) == 8,
            "{label}: land must not drain buffered decode route deltas"
        );
        if t.swaps_deferred_by_pin >= 1 {
            break;
        }
        ensure!(Instant::now() < deadline, "{label}: timed out waiting for pinned deferral, got {t:?}");
        std::thread::yield_now();
    }

    release();
    at(Boundary::Land)?;
    let t1 = driver_telemetry();
    ensure!(t1.swaps_committed == 1, "{label}: unpinned land must commit swap, got {t1:?}");
    ensure!(t1.swaps_requested == 1, "{label}: unpinned land must not order new swaps, got {t1:?}");
    ensure!(
        observer.buffered(FIXTURE_LAYER_ID, FIXTURE_OTHER_COLD_EXPERT) == 8,
        "{label}: unpinned land must not drain buffered decode route deltas"
    );

    // Expert 3 is now the fixture's only resident (its second slot is the spare one). The policy holds it for 2 s of serving, and
    // replaces it only by an expert that is used clearly more.
    seed_masked_misses(observer, FIXTURE_LAYER_ID, FIXTURE_OTHER_COLD_EXPERT as u32, 24);
    std::thread::sleep(Duration::from_millis(2_050));
    at(Boundary::Land)?;
    let t2 = driver_telemetry();
    ensure!((t2.swaps_requested, t2.swaps_committed) == (1, 1), "{label}: a landing must not order, got {t2:?}");
    let mut idle = || {
        at(Boundary::Idle)?;
        at(Boundary::Order)
    };
    idle_until_quiet(&mut idle, || driver_telemetry().swaps_committed == 2)?;
    let t3 = driver_telemetry();
    ensure!((t3.swaps_requested, t3.swaps_committed) == (2, 2), "{label}: idle must order and commit the second swap, got {t3:?}");
    ensure!(observer.buffered(FIXTURE_LAYER_ID, FIXTURE_OTHER_COLD_EXPERT) == 0, "{label}: idle must count the use of the last steps");
    for _ in 0..3 { ensure!(idle()?.again.is_none(), "{label}: nothing is left to do"); }
    let t4 = driver_telemetry();
    ensure!((t4.swaps_requested, t4.swaps_committed) == (2, 2), "{label}: a wake without cause must order nothing, got {t4:?}");
    Ok(())
}

/// What the scheduler does without a request: comes back when the [`Next`] of the last boundary says so, for 5 s at most, until
/// `committed` and no ring comes for 50 ms. How many boundaries it took. Before `committed` a wait without a timer ends by a ring
/// alone: a slow transfer is waited for, and one whose end doesn't ring is an error.
pub fn idle_until_quiet(mut idle: impl FnMut() -> Result<Next>, committed: impl Fn() -> bool) -> Result<usize> {
    let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
    let deadline = Instant::now() + Duration::from_secs(5);
    for boundaries in 1.. {
        let next = idle()?;
        let wake = next.wake.context("an online map has no ring")?;
        let done = committed();
        let quiet = if done { Duration::from_millis(50) } else { deadline.saturating_duration_since(Instant::now()) };
        let rang = runtime.block_on(async { tokio::time::timeout(next.again.unwrap_or(quiet), wake.notified()).await.is_ok() });
        if !rang && next.again.is_none() {
            ensure!(done, "no ring, and not committed after {boundaries} idle boundaries");
            return Ok(boundaries);
        }
        ensure!(Instant::now() < deadline, "still busy after {boundaries} idle boundaries");
    }
    unreachable!()
}
