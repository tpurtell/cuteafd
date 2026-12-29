//! `Qwen4` elastic VMM KV-plane adapter, primary scheduler-thread wake/evict/idle pump,
//! debug/test page-table lent-page assertion (`claude #4676/#4679 B4`), live `/v1/stats`
//! telemetry, and deterministic bounded shutdown (`#1290` Track 5 PR 5b).
//!
//! Zero overhead and zero behavior change when `ELASTIC_VMM=off`.

use super::engine::UNIT_PAGES;
use crate::shared::elastic_vmm::{
    deterministic_bounded_shutdown, publish_elastic_vmm_stats,
    registered_largest_sidecar_slot_bytes, registered_sidecar_host_mirrors,
    sidecar_wake_channel, take_elastic_sidecar_plans, validate_elastic_vmm_startup,
    CoordinatorError, ElasticSidecarBinding, ElasticSidecarHandle, ElasticSidecarPlan,
    ElasticVmmConfig, ElasticVmmCoordinator, EvictOutcome, RealSidecarStreamFence,
    SidecarSlotState, SidecarStreamRegistry, SidecarWakeError, SidecarWakeEvent,
    SidecarWakeReceiver, SidecarWakeSender, StartupGuardInputs, WakeCompletionDisposition,
};
use crate::shared::memory::device::{Device, Stream};
use crate::shared::memory::Tag;
use crate::shared::memory_report::reconcile::{
    record_sidecar_owners, update_sidecar_owners, SidecarMemoryTelemetryGuard,
};
use crate::shared::prefix::budget::host_memory;
use crate::shared::prefix::HostCopyEngine;
use anyhow::{bail, ensure, Context, Result};
use cuteafd_core::remote_arena::HostCachePlacementMode;
use cuteafd_engine::elastic::SlabMap;
use cuteafd_engine::prefix::{PageOwners, PrefixCache, PrefixFamily, SlabReclaimer};
use cuteafd_ffi::elastic_vmm::{
    probe_elastic_vmm, ElasticVmmFlags, OwnedNativeElasticVmmPool,
};
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary};
use serde_json::json;
use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Startup parameters passed into `Qwen4Engine` when `ELASTIC_VMM=on`.
#[derive(Clone)]
pub struct Qwen4ElasticSetup {
    pub library: Arc<NativeLibrary>,
    pub config: ElasticVmmConfig,
    pub host_cache_placement: HostCachePlacementMode,
}

/// 16 MiB-aligned elastic KV plane geometry computed without exceeding the admitted KV budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ElasticPlaneGeometry {
    pub slabs_per_plane: usize,
    pub plane_bytes: usize,
    pub unit_record_bytes: usize,
    pub effective_pool_pages: usize,
    pub effective_pages: usize,
}

/// Calibrated SM120 RTX PRO 6000 (CUDA 13.2) extra cuBLAS/cuBLASLt module residency when
/// `CUDA_MODULE_LOADING=EAGER` is active above the 2 MiB `LAZY` BLAS initialization budget
/// (measured `+256,516,096 B` at `ready`; `244 MiB = 255,852,544 B`, `< 1 MiB` residual).
pub const ELASTIC_SM120_EAGER_BLAS_EXTRA_BYTES: usize =
    cuteafd_loader_placement::placement::planner::serving::SM120_EAGER_BLAS_EXTRA_BYTES as usize;

/// Extra static VRAM bytes required for cuBLAS/cuBLASLt EAGER module loading when
/// `CUDA_MODULE_LOADING=EAGER` is active in an elastic VMM coordinator process.
pub fn elastic_eager_blas_extra_bytes() -> usize {
    if std::env::var("CUDA_MODULE_LOADING")
        .is_ok_and(|v| v.eq_ignore_ascii_case("eager"))
    {
        ELASTIC_SM120_EAGER_BLAS_EXTRA_BYTES
    } else {
        0
    }
}

/// Trim whole Qwen4 KV allocation units (`UNIT_PAGES = 4` record pages + `1` index pool page)
/// when `ELASTIC_VMM=off` runs under `CUDA_MODULE_LOADING=EAGER` (e.g. static in-process LFM3
/// sidecar) so the `244 MiB` SM120 EAGER cuBLAS/cuBLASLt load fits inside admitted VRAM and
/// reconciles cleanly against `memory_reconciliation`.
pub fn trim_static_eager_blas_pages(
    pages: usize,
    kv_page_bytes: usize,
    mtp_kv_page_bytes: usize,
    index_pool_page_bytes: usize,
    rank_planes: &[(usize, usize, bool)],
    need_ranks: &[usize],
    eager_blas_extra: usize,
) -> Result<usize> {
    if eager_blas_extra == 0 || need_ranks.is_empty() {
        return Ok(pages);
    }
    ensure!(
        pages >= UNIT_PAGES && pages % UNIT_PAGES == 0 && kv_page_bytes > 0,
        "invalid Qwen4 KV geometry for EAGER BLAS trim (pages={pages}, kv_page_bytes={kv_page_bytes})"
    );
    let unit_kv_bytes = UNIT_PAGES
        .checked_mul(kv_page_bytes)
        .and_then(|v| v.checked_add(index_pool_page_bytes))
        .ok_or_else(|| anyhow::anyhow!("Qwen4 EAGER BLAS unit byte overflow"))?;
    let unit_mtp_bytes = UNIT_PAGES
        .checked_mul(mtp_kv_page_bytes)
        .and_then(|v| v.checked_add(index_pool_page_bytes))
        .ok_or_else(|| anyhow::anyhow!("Qwen4 EAGER BLAS MTP unit byte overflow"))?;
    let mut max_trim_units = 0usize;
    for &req_rank in need_ranks {
        let Some(&(_, n_full, has_mtp)) = rank_planes.iter().find(|&&(owner, _, _)| owner == req_rank) else {
            bail!(
                "Qwen4 EAGER BLAS reserve admission failed: required rank {req_rank} missing from rank_planes (cannot reclaim {eager_blas_extra} B)"
            );
        };
        let mut rank_unit_bytes = n_full
            .checked_mul(unit_kv_bytes)
            .ok_or_else(|| anyhow::anyhow!("Qwen4 EAGER BLAS rank unit byte overflow"))?;
        if has_mtp {
            rank_unit_bytes = rank_unit_bytes
                .checked_add(unit_mtp_bytes)
                .ok_or_else(|| anyhow::anyhow!("Qwen4 EAGER BLAS rank+MTP unit byte overflow"))?;
        }
        ensure!(
            rank_unit_bytes > 0,
            "Qwen4 EAGER BLAS reserve admission failed: required rank {req_rank} has 0 reclaimable KV bytes/unit (n_full={n_full}, has_mtp={has_mtp}; cannot reserve {eager_blas_extra} B)"
        );
        max_trim_units = max_trim_units.max(eager_blas_extra.div_ceil(rank_unit_bytes));
    }
    let pool_units = pages / UNIT_PAGES;
    ensure!(
        max_trim_units < pool_units,
        "Qwen4 EAGER BLAS reserve admission failed: reserving {eager_blas_extra} B requires trimming {max_trim_units} KV unit(s) out of {pool_units} available (need >= 1 KV unit remaining)"
    );
    let trim_pages = max_trim_units
        .checked_mul(UNIT_PAGES)
        .ok_or_else(|| anyhow::anyhow!("Qwen4 EAGER BLAS trim page overflow"))?;
    Ok(pages - trim_pages)
}

/// Align uniform per-layer Qwen4 KV record planes to exact `slab_bytes` multiples while reserving
/// `slab_bytes` for `dummy_zero_handle` plus `extra_static_reserve_bytes` (sidecar static graph
/// reserves + EAGER BLAS residency) inside the admitted primary KV budget so enabling
/// `ELASTIC_VMM=on` never overshoots admitted VRAM or starves CUDA graph caches.
pub fn align_elastic_plane_geometry(
    pages: usize,
    kv_page_bytes: usize,
    n_elastic_planes: usize,
    slab_bytes: usize,
    extra_static_reserve_bytes: usize,
) -> Result<ElasticPlaneGeometry> {
    ensure!(
        n_elastic_planes > 0,
        "ELASTIC_VMM=on requires at least one full-attention KV plane on the elastic device"
    );
    ensure!(
        slab_bytes >= cuteafd_engine::elastic::MIN_SLAB_BYTES
            && slab_bytes % cuteafd_engine::elastic::MIN_SLAB_BYTES == 0,
        "ELASTIC_VMM slab_bytes ({slab_bytes}) must be a positive multiple of 16 MiB"
    );
    ensure!(
        pages >= UNIT_PAGES && pages % UNIT_PAGES == 0 && kv_page_bytes > 0,
        "invalid Qwen4 KV geometry (pages={pages}, kv_page_bytes={kv_page_bytes})"
    );
    let unit_record_bytes = UNIT_PAGES
        .checked_mul(kv_page_bytes)
        .context("Qwen4 elastic unit_record_bytes overflow")?;
    let pool_pages = pages / UNIT_PAGES;
    let raw_per_plane = pages
        .checked_mul(kv_page_bytes)
        .context("Qwen4 elastic per-plane bytes overflow")?;
    let total_raw = raw_per_plane
        .checked_mul(n_elastic_planes)
        .context("Qwen4 elastic total KV bytes overflow")?;
    let plane_group_bytes = n_elastic_planes
        .checked_mul(slab_bytes)
        .context("Qwen4 elastic slab-group bytes overflow")?;
    let reserved_from_kv = slab_bytes.saturating_add(extra_static_reserve_bytes);
    let slabs_per_plane = total_raw.saturating_sub(reserved_from_kv) / plane_group_bytes;
    ensure!(
        slabs_per_plane >= 2,
        "ELASTIC_VMM=on refused: Qwen4 KV budget ({total_raw} B across {n_elastic_planes} planes) yields only {slabs_per_plane} slabs/plane (need >= 2 because slab 0 is permanently pinned)"
    );
    let plane_bytes = slabs_per_plane
        .checked_mul(slab_bytes)
        .context("Qwen4 elastic plane_bytes overflow")?;
    let effective_pool_pages = (plane_bytes / unit_record_bytes).min(pool_pages);
    ensure!(
        effective_pool_pages >= 2,
        "ELASTIC_VMM=on refused: aligned plane ({plane_bytes} B) holds fewer than 2 allocation units ({unit_record_bytes} B/unit)"
    );
    let effective_pages = effective_pool_pages
        .checked_mul(UNIT_PAGES)
        .context("Qwen4 elastic effective_pages overflow")?;
    Ok(ElasticPlaneGeometry {
        slabs_per_plane,
        plane_bytes,
        unit_record_bytes,
        effective_pool_pages,
        effective_pages,
    })
}

/// Test-only deliberate stray-read negative test modes for `claude #4676/#4679 B4` qualification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StrayReadTestMode {
    /// Inject a lent unit into a synthetic copy checked by `assert_no_lent_pages_in_tables`,
    /// proving the debug/test page-table assertion catches stray lent-page references.
    AssertCheck,
    /// Substitute a lent page index into the GPU page table once a slab is lent (bypassing the
    /// CPU assertion), proving `TEST_UNMAPPED_LENT_TRAP` faults and `0xFF` dummy corrupts logits.
    GpuRead,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ElasticTestHooks {
    pub assert_page_table: bool,
    pub dummy_fill: Option<u8>,
    pub unmapped_lent_trap: bool,
    pub stray_read_mode: Option<StrayReadTestMode>,
}

impl ElasticTestHooks {
    pub fn from_env() -> Result<Self> {
        let assert_page_table = cfg!(debug_assertions)
            || std::env::var("CUTEAFD_ELASTIC_VMM_ASSERT_PAGE_TABLE")
                .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on"));
        let dummy_fill = match std::env::var("CUTEAFD_ELASTIC_VMM_TEST_DUMMY_FILL") {
            Ok(raw) if !raw.trim().is_empty() => {
                let s = raw.trim();
                let byte = if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
                    u8::from_str_radix(hex, 16)
                        .with_context(|| format!("invalid hex CUTEAFD_ELASTIC_VMM_TEST_DUMMY_FILL={raw:?}"))?
                } else {
                    s.parse::<u8>()
                        .with_context(|| format!("invalid byte CUTEAFD_ELASTIC_VMM_TEST_DUMMY_FILL={raw:?}"))?
                };
                tracing::warn!(
                    dummy_fill = format!("0x{byte:02x}"),
                    "TEST-ONLY CUTEAFD_ELASTIC_VMM_TEST_DUMMY_FILL active (not for production serving)"
                );
                Some(byte)
            }
            _ => None,
        };
        let unmapped_lent_trap = std::env::var("CUTEAFD_ELASTIC_VMM_TEST_UNMAPPED_LENT_TRAP")
            .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("on"));
        if unmapped_lent_trap {
            tracing::warn!(
                "TEST-ONLY CUTEAFD_ELASTIC_VMM_TEST_UNMAPPED_LENT_TRAP active (lent primary KV VAs intentionally unmapped)"
            );
        }
        let stray_read_mode = match std::env::var("CUTEAFD_ELASTIC_VMM_TEST_STRAY_READ_MODE") {
            Ok(raw) if !raw.trim().is_empty() => {
                let mode = match raw.trim().to_ascii_lowercase().as_str() {
                    "assert_check" => StrayReadTestMode::AssertCheck,
                    "gpu_read" => StrayReadTestMode::GpuRead,
                    other => bail!(
                        "invalid CUTEAFD_ELASTIC_VMM_TEST_STRAY_READ_MODE={other:?} (expected 'assert_check' or 'gpu_read')"
                    ),
                };
                tracing::warn!(
                    ?mode,
                    "TEST-ONLY CUTEAFD_ELASTIC_VMM_TEST_STRAY_READ_MODE active (deliberate negative test)"
                );
                Some(mode)
            }
            _ => None,
        };
        Ok(Self {
            assert_page_table,
            dummy_fill,
            unmapped_lent_trap,
            stray_read_mode,
        })
    }
}

/// Pure page-table validator checking that no live record-page or pool-page entry references a
/// currently withheld/lent or permanently quarantined unit in `slab_map` (`claude #4676 B4`).
pub fn assert_no_lent_pages_in_tables(
    slab_map: &SlabMap,
    page_table: &[i32],
    pool_table: &[i32],
) -> Result<()> {
    for &page in page_table {
        if page < 0 {
            continue;
        }
        let unit = (page as usize) / UNIT_PAGES;
        if unit < slab_map.total_pages() {
            let withheld = slab_map.withheld_groups_for_page(unit);
            let quarantined = slab_map.quarantined_groups_for_page(unit);
            if withheld > 0 || quarantined > 0 {
                bail!(
                    "ELASTIC_VMM_PAGE_TABLE_VIOLATION: live page_table entry {page} (unit {unit}) names withheld/lent or quarantined KV page (withheld_groups={withheld}, quarantined_groups={quarantined})"
                );
            }
        }
    }
    for &pool_page in pool_table {
        if pool_page < 0 {
            continue;
        }
        let unit = pool_page as usize;
        if unit < slab_map.total_pages() {
            let withheld = slab_map.withheld_groups_for_page(unit);
            let quarantined = slab_map.quarantined_groups_for_page(unit);
            if withheld > 0 || quarantined > 0 {
                bail!(
                    "ELASTIC_VMM_PAGE_TABLE_VIOLATION: live pool_table entry {pool_page} (unit {unit}) names withheld/lent or quarantined KV page (withheld_groups={withheld}, quarantined_groups={quarantined})"
                );
            }
        }
    }
    Ok(())
}

type Coordinator = ElasticVmmCoordinator<OwnedNativeElasticVmmPool, RealSidecarStreamFence>;

#[derive(Default)]
struct ElasticCounters {
    wakes_total: u64,
    evicts_total: u64,
    preempts_total: u64,
    timeouts_total: u64,
    faults_total: u64,
    page_table_checks_passed: u64,
    page_table_violations: u64,
    cold_prefix_evictions_for_wake: u64,
    last_wake_ms: Option<f64>,
}

/// Handle a single `SidecarWakeEvent::WakeRequest` on the primary scheduler thread:
/// - Skips lending completely if the caller already timed out and dropped `reply`.
/// - Tracks whether the slot started `Cold` so if `reply.send(...)` fails after `begin_wake`
///   granted a new `Waking` generation, the newly granted generation is immediately rolled back
///   (and slabs reclaimed cleanly) without stranding slabs or disturbing an already-`Resident` slot.
#[allow(clippy::too_many_arguments)]
fn handle_wake_request_with<C, D, F, WithPool, SyncFn, EvictFn, BeforeSendFn>(
    ctx: &mut C,
    coord: &mut ElasticVmmCoordinator<D, F>,
    counters: &mut ElasticCounters,
    slot_id: u32,
    reply: tokio::sync::oneshot::Sender<std::result::Result<u64, SidecarWakeError>>,
    has_pending_captures: bool,
    now: Instant,
    mut with_pool: WithPool,
    mut sync_primary: SyncFn,
    mut evict_one_cold_prefix: EvictFn,
    before_send: BeforeSendFn,
) -> Result<bool>
where
    D: cuteafd_ffi::elastic_vmm::ElasticVmmDriver,
    F: crate::shared::elastic_vmm::SidecarStreamFence,
    WithPool: FnMut(
        &mut C,
        &mut dyn FnMut(&mut cuteafd_engine::prefix::RefPagePool),
    ),
    SyncFn: FnMut(&mut C) -> Result<()>,
    EvictFn: FnMut(&mut C) -> Result<bool>,
    BeforeSendFn: FnOnce(),
{
    if reply.is_closed() {
        counters.timeouts_total += 1;
        tracing::debug!(slot_id, "dropping cancelled elastic sidecar WakeRequest before lending");
        return Ok(false);
    }
    if has_pending_captures {
        let _ = reply.send(Err(SidecarWakeError::Preempted { slot_id }));
        return Ok(true);
    }
    if let Err(err) = sync_primary(ctx) {
        tracing::error!(slot_id, %err, "primary stream fence failed before elastic lend");
        counters.faults_total += 1;
        let _ = reply.send(Err(SidecarWakeError::Faulted {
            slot_id,
            reason: err.to_string(),
        }));
        return Ok(true);
    }

    let was_cold = matches!(coord.sidecar_state(slot_id), Some(SidecarSlotState::Cold));
    let wake_result = loop {
        if reply.is_closed() {
            counters.timeouts_total += 1;
            tracing::debug!(
                slot_id,
                "dropping cancelled elastic sidecar WakeRequest during cold-prefix eviction"
            );
            return Ok(true);
        }
        let mut attempt = None;
        with_pool(ctx, &mut |pool| {
            attempt = Some(coord.begin_wake(slot_id, pool, now));
        });
        match attempt.expect("with_pool must invoke callback") {
            Ok(gen) => {
                if was_cold {
                    counters.wakes_total += 1;
                }
                break Ok(gen);
            }
            Err(CoordinatorError::Wake(SidecarWakeError::InsufficientRoom { .. })) => {
                match evict_one_cold_prefix(ctx) {
                    Ok(true) => {
                        counters.cold_prefix_evictions_for_wake += 1;
                        if let Err(err) = sync_primary(ctx) {
                            break Err(SidecarWakeError::Faulted {
                                slot_id,
                                reason: err.to_string(),
                            });
                        }
                        continue;
                    }
                    Ok(false) => {
                        // Primary cold prefixes hit SIDECAR_PREFIX_FLOOR (or none remain):
                        // arbitrate co-resident sidecar slabs by RFC §3 priority
                        // (`VoiceRealtime` ASR/TTS > `ActiveLlm` LFM3 > `Resident` warm LRU).
                        let mut victim_res = None;
                        with_pool(ctx, &mut |pool| {
                            victim_res = Some(coord.evict_one_sidecar_for_wake(slot_id, pool, now));
                        });
                        match victim_res.expect("with_pool must invoke callback") {
                            Ok(Some((victim_id, was_active, EvictOutcome::Reclaimed { .. }))) => {
                                counters.evicts_total += 1;
                                if was_active {
                                    counters.preempts_total += 1;
                                }
                                tracing::info!(
                                    requester_slot_id = slot_id,
                                    victim_slot_id = victim_id,
                                    was_active,
                                    "reclaimed co-resident elastic sidecar slabs for higher-priority/LRU wake"
                                );
                                continue;
                            }
                            Ok(Some((
                                victim_id,
                                was_active,
                                EvictOutcome::FaultedAndQuarantined { reason, .. },
                            ))) => {
                                counters.faults_total += 1;
                                if was_active {
                                    counters.preempts_total += 1;
                                }
                                tracing::error!(
                                    requester_slot_id = slot_id,
                                    victim_slot_id = victim_id,
                                    %reason,
                                    "co-resident sidecar eviction faulted during wake arbitration; slabs quarantined"
                                );
                                continue;
                            }
                            Ok(Some(_)) => continue,
                            Ok(None) => break Err(SidecarWakeError::InsufficientRoom { slot_id }),
                            Err(CoordinatorError::PrimaryFailStop(msg)) => {
                                counters.faults_total += 1;
                                let _ = reply.send(Err(SidecarWakeError::Faulted {
                                    slot_id,
                                    reason: msg.clone(),
                                }));
                                bail!("FATAL elastic VMM primary fail-stop: {msg}");
                            }
                            Err(err) => {
                                counters.faults_total += 1;
                                break Err(SidecarWakeError::Faulted {
                                    slot_id,
                                    reason: err.to_string(),
                                });
                            }
                        }
                    }
                    Err(err) => {
                        break Err(SidecarWakeError::Faulted {
                            slot_id,
                            reason: err.to_string(),
                        });
                    }
                }
            }
            Err(CoordinatorError::PrimaryFailStop(msg)) => {
                counters.faults_total += 1;
                let _ = reply.send(Err(SidecarWakeError::Faulted {
                    slot_id,
                    reason: msg.clone(),
                }));
                bail!("FATAL elastic VMM primary fail-stop: {msg}");
            }
            Err(CoordinatorError::Wake(wake_err)) => {
                if matches!(wake_err, SidecarWakeError::Faulted { .. }) {
                    counters.faults_total += 1;
                }
                break Err(wake_err);
            }
            Err(err) => {
                counters.faults_total += 1;
                break Err(SidecarWakeError::Faulted {
                    slot_id,
                    reason: err.to_string(),
                });
            }
        }
    };

    before_send();
    if let Err(undelivered) = reply.send(wake_result) {
        counters.timeouts_total += 1;
        if let Ok(gen) = undelivered {
            if was_cold {
                tracing::warn!(
                    slot_id,
                    generation = gen,
                    "elastic sidecar dropped WakeRequest receiver before grant delivery; rolling back Waking generation"
                );
                let mut rb = None;
                with_pool(ctx, &mut |pool| {
                    rb = Some(coord.complete_wake(
                        slot_id,
                        gen,
                        Err("wake reply receiver dropped before grant delivery".into()),
                        pool,
                        now,
                    ));
                });
                match rb.expect("with_pool must invoke rollback callback") {
                    Ok(WakeCompletionDisposition::UploadFailedReclaimed { .. }) => {
                        counters.evicts_total += 1;
                    }
                    Ok(WakeCompletionDisposition::UploadFailedQuarantined { reason }) => {
                        counters.faults_total += 1;
                        tracing::error!(
                            slot_id,
                            generation = gen,
                            %reason,
                            "abandoned wake rollback faulted; slabs quarantined"
                        );
                    }
                    Ok(_) => {}
                    Err(CoordinatorError::PrimaryFailStop(msg)) => {
                        counters.faults_total += 1;
                        bail!("FATAL elastic VMM primary fail-stop during abandoned wake rollback: {msg}");
                    }
                    Err(err) => {
                        counters.faults_total += 1;
                        tracing::error!(
                            slot_id,
                            generation = gen,
                            %err,
                            "abandoned wake rollback error"
                        );
                    }
                }
            }
        }
    }
    Ok(true)
}

/// Primary engine-owned elastic VMM state on `Qwen4Engine<'a>`.
///
/// Exclusively driven on the primary scheduler thread (zero `GpuTurn` used on 1-GPU hosts).
pub struct Qwen4ElasticVmmState<'a> {
    config: ElasticVmmConfig,
    device_id: i32,
    family: String,
    _zero_scrub_stream: Rc<Stream<'a>>,
    coordinator: Rc<RefCell<Coordinator>>,
    wake_rx: RefCell<SidecarWakeReceiver>,
    wake_tx: SidecarWakeSender,
    stream_registry: SidecarStreamRegistry,
    pending_plans: RefCell<Vec<ElasticSidecarPlan>>,
    sidecars: RefCell<Vec<ElasticSidecarHandle>>,
    last_activity_seq: RefCell<BTreeMap<u32, u64>>,
    telemetry_guards: RefCell<Vec<(u32, SidecarMemoryTelemetryGuard)>>,
    test_hooks: ElasticTestHooks,
    stray_read_injected: Cell<bool>,
    last_published_checks: Cell<u64>,
    shut_down: Cell<bool>,
    counters: RefCell<ElasticCounters>,
}

impl<'a> Qwen4ElasticVmmState<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        setup: &Qwen4ElasticSetup,
        device: Device<'a>,
        family: &str,
        n_elastic_planes: usize,
        geometry: ElasticPlaneGeometry,
        primary_fence_streams: Vec<*mut c_void>,
    ) -> Result<(Self, Vec<CuteafdDeviceBuffer>)> {
        let test_hooks = ElasticTestHooks::from_env()?;
        let slab_bytes = setup.config.slab_bytes();
        let device_info = setup.library.cuda_device_info(device.id)?;
        let probe = probe_elastic_vmm(&setup.library, device.id, slab_bytes)?;
        let host = host_memory()?;
        let sidecar_host_mirrors = registered_sidecar_host_mirrors();
        let largest_sidecar_slot_bytes = registered_largest_sidecar_slot_bytes();

        let plane_page_bytes = vec![geometry.unit_record_bytes; n_elastic_planes];
        let plane_bytes = vec![geometry.plane_bytes; n_elastic_planes];

        // Fail-closed startup guard enforcing WSL, RTX 5090, GB10, family allowlist, TP2 Parity,
        // Spark RDMA, uniform page_bytes, driver capability, lendable KV capacity, and host RAM.
        validate_elastic_vmm_startup(&StartupGuardInputs {
            config: setup.config,
            proc_version: crate::shared::elastic_vmm::read_proc_version()
                .map_err(|_| crate::shared::elastic_vmm::StartupGuardError::UnverifiableHostKernel)?,
            device_info,
            family: family.to_string(),
            page_owners: PageOwners::Uniform,
            host_cache_placement: setup.host_cache_placement,
            spark_rdma_active: setup.host_cache_placement == HostCachePlacementMode::Spark,
            plane_page_bytes: plane_page_bytes.clone(),
            plane_bytes: plane_bytes.clone(),
            total_pages: geometry.effective_pool_pages,
            reserved_pages: 0,
            probe,
            largest_sidecar_slot_bytes,
            host_memory: host,
            host_headroom_bytes: 0,
            sidecar_host_mirrors,
        })?;

        let zero_scrub_stream = Rc::new(Stream::new(device)?);
        let mut vmm_pool = OwnedNativeElasticVmmPool::create(
            Arc::clone(&setup.library),
            device.id,
            &plane_bytes,
            slab_bytes,
            zero_scrub_stream.raw,
            Tag::kv("qwen4/kv-arena"),
            Tag::kv("elastic-vmm/dummy-zero"),
        )?;
        if let Some(fill) = test_hooks.dummy_fill {
            vmm_pool.set_dummy_fill_for_test(fill, zero_scrub_stream.raw)?;
        }
        let kv_buffers = vmm_pool.kv_buffers().to_vec();

        let slab_map = SlabMap::new(
            &plane_page_bytes,
            &plane_bytes,
            slab_bytes,
            geometry.effective_pool_pages,
            0,
        )?;
        let stream_registry = SidecarStreamRegistry::new();
        let fence = RealSidecarStreamFence::new(
            Arc::clone(&setup.library),
            device.id,
            stream_registry.clone(),
        );
        let mut coordinator = ElasticVmmCoordinator::new(setup.config, vmm_pool, slab_map, fence);
        coordinator.set_streams(primary_fence_streams, zero_scrub_stream.raw);
        if test_hooks.unmapped_lent_trap {
            coordinator.set_flags(ElasticVmmFlags::TEST_UNMAPPED_LENT_TRAP);
        }

        let (wake_tx, wake_rx) = sidecar_wake_channel();
        let pending_plans = take_elastic_sidecar_plans();

        let state = Self {
            config: setup.config,
            device_id: device.id,
            family: family.to_string(),
            _zero_scrub_stream: zero_scrub_stream,
            coordinator: Rc::new(RefCell::new(coordinator)),
            wake_rx: RefCell::new(wake_rx),
            wake_tx,
            stream_registry,
            pending_plans: RefCell::new(pending_plans),
            sidecars: RefCell::new(Vec::new()),
            last_activity_seq: RefCell::new(BTreeMap::new()),
            telemetry_guards: RefCell::new(Vec::new()),
            test_hooks,
            stray_read_injected: Cell::new(false),
            last_published_checks: Cell::new(0),
            shut_down: Cell::new(false),
            counters: RefCell::new(ElasticCounters::default()),
        };
        state.publish_stats();
        Ok((state, kv_buffers))
    }

    /// Reserve invariant `sidecar_va` slots, spawn independent-thread elastic sidecars, and
    /// register their Cold memory accounting. Called AFTER Qwen4 finishes all device allocations
    /// and decode-graph prewarm so sidecar `DeviceCache` attach baselines start at 0 B.
    pub fn spawn_sidecars(&self) -> Result<()> {
        let plans = std::mem::take(&mut *self.pending_plans.borrow_mut());
        if plans.is_empty() {
            return Ok(());
        }
        let mut coord = self.coordinator.borrow_mut();
        let mut sidecars = self.sidecars.borrow_mut();
        let mut guards = self.telemetry_guards.borrow_mut();
        let mut seqs = self.last_activity_seq.borrow_mut();
        for plan in plans {
            ensure!(
                plan.device == self.device_id,
                "elastic sidecar {} targets logical device {}, but Qwen4 elastic VMM pool lives on device {}",
                plan.sidecar_id,
                plan.device,
                self.device_id
            );
            let slot_id = plan.slot_id;
            let (launch_gate, sidecar_va) = coord.register_sidecar_with_va(plan.spec)?;
            let active_requests = Arc::new(AtomicUsize::new(0));
            let activity_seq = Arc::new(AtomicU64::new(0));
            let admission_lock = Arc::new(std::sync::Mutex::new(()));
            coord.attach_live_activity(
                slot_id,
                Arc::clone(&active_requests),
                Arc::clone(&admission_lock),
            )?;
            let handle = (plan.spawn)(ElasticSidecarBinding {
                slot_id,
                sidecar_va,
                launch_gate,
                wake_tx: self.wake_tx.clone(),
                config: self.config,
                active_requests: Arc::clone(&active_requests),
                activity_seq: Arc::clone(&activity_seq),
                admission_lock: Arc::clone(&admission_lock),
                stream_registry: self.stream_registry.clone(),
            })?;
            let accounting = coord.sidecar_accounting(slot_id)?;
            let guard = record_sidecar_owners(accounting)?;
            guards.push((slot_id, guard));
            seqs.insert(slot_id, 0);
            sidecars.push(handle);
        }
        drop(seqs);
        drop(guards);
        drop(sidecars);
        drop(coord);
        self.publish_stats();
        Ok(())
    }

    /// Return a `'static` `Box<dyn SlabReclaimer>` handle sharing this coordinator with `PrefixCache`.
    pub fn reclaimer_box(&self) -> Box<dyn SlabReclaimer> {
        Box::new(Rc::clone(&self.coordinator))
    }

    /// Wakeup `Notify` polled inside the primary scheduler's idle `tokio::select!` loop.
    pub fn wakeup_notify(&self) -> Arc<tokio::sync::Notify> {
        self.wake_rx.borrow().wakeup_notify()
    }

    pub fn idle_poll_interval(&self) -> Duration {
        if self.config.idle_evict_ms == 0 {
            Duration::from_secs(60)
        } else {
            Duration::from_millis((self.config.idle_evict_ms / 4).clamp(250, 2_000))
        }
    }

    /// Sidecar HTTP/API entries to mount on the primary server (`install_process_sidecars`).
    pub fn sidecar_entries(&self) -> Vec<cuteafd_api::sidecar::SidecarEntry> {
        self.sidecars
            .borrow()
            .iter()
            .map(|h| h.entry.clone())
            .collect()
    }

    /// Validate live page tables before any Qwen4 decode/prefill GPU launch (`claude #4676 B4`).
    /// Returns `Ok(Some((patched_pages, patched_pools)))` ONLY in the test-only
    /// `CUTEAFD_ELASTIC_VMM_TEST_STRAY_READ_MODE=gpu_read` negative test mode.
    pub fn check_launch_page_tables(
        &self,
        page_table: &[i32],
        pool_table: &[i32],
        is_decode: bool,
    ) -> Result<Option<(Vec<i32>, Vec<i32>)>> {
        let coord = self.coordinator.borrow();
        let slab_map = coord.slab_map();

        // Optional test-only deliberate stray-read negative test (proves harness catches real reads).
        if let Some(mode) = self.test_hooks.stray_read_mode {
            if !self.stray_read_injected.get() {
                // Pick an INTERIOR lent unit (never a border unit whose page 0 still sits in a
                // mapped neighbor slab) so all 4 record pages lie strictly inside an unmapped slab.
                let total = slab_map.total_pages();
                let interior_lent_unit = (1..total.saturating_sub(1))
                    .find(|&u| {
                        slab_map.withheld_groups_for_page(u - 1) > 0
                            && slab_map.withheld_groups_for_page(u) > 0
                            && slab_map.withheld_groups_for_page(u + 1) > 0
                    })
                    .or_else(|| {
                        (0..total)
                            .rev()
                            .find(|&u| slab_map.withheld_groups_for_page(u) > 0)
                    });
                if let Some(lent_unit) = interior_lent_unit {
                    match mode {
                        StrayReadTestMode::AssertCheck => {
                            self.stray_read_injected.set(true);
                            let bad_page = (lent_unit * UNIT_PAGES) as i32;
                            let mut bad_pages = page_table.to_vec();
                            if bad_pages.is_empty() {
                                bad_pages.push(bad_page);
                            } else {
                                bad_pages[0] = bad_page;
                            }
                            let res = assert_no_lent_pages_in_tables(slab_map, &bad_pages, pool_table);
                            if res.is_err() {
                                self.counters.borrow_mut().page_table_violations += 1;
                                drop(coord);
                                self.publish_stats();
                            }
                            return res.map(|()| None);
                        }
                        StrayReadTestMode::GpuRead => {
                            // Inject on decode (when sparse_gqa reads `page_table` directly from GPU)
                            // overwriting every valid page entry with an interior unmapped lent page.
                            if is_decode && !page_table.is_empty() {
                                self.stray_read_injected.set(true);
                                let bad_page = (lent_unit * UNIT_PAGES) as i32;
                                let mut patched_pages = page_table.to_vec();
                                for p in &mut patched_pages {
                                    if *p >= 0 {
                                        *p = bad_page;
                                    }
                                }
                                let mut patched_pools = pool_table.to_vec();
                                for q in &mut patched_pools {
                                    if *q >= 0 {
                                        *q = lent_unit as i32;
                                    }
                                }
                                tracing::warn!(
                                    lent_unit,
                                    bad_page,
                                    "TEST-ONLY stray-read negative test injected interior unmapped lent page into decode GPU page table"
                                );
                                return Ok(Some((patched_pages, patched_pools)));
                            }
                        }
                    }
                }
            }
        }

        if self.test_hooks.assert_page_table {
            match assert_no_lent_pages_in_tables(slab_map, page_table, pool_table) {
                Ok(()) => {
                    self.counters.borrow_mut().page_table_checks_passed += 1;
                }
                Err(err) => {
                    self.counters.borrow_mut().page_table_violations += 1;
                    drop(coord);
                    self.publish_stats();
                    return Err(err);
                }
            }
        }
        Ok(None)
    }

    fn sync_all_primary_streams(
        cache: &mut PrefixCache<HostCopyEngine<'_>, super::prefix::Frontier>,
        family: &super::prefix::Qwen4Prefix<'_, '_>,
    ) -> Result<()> {
        family
            .drain()
            .map_err(|e| anyhow::anyhow!("Qwen4 elastic VMM primary PrefixCopies drain failed: {e}"))?;
        if let Some(host) = cache.host_engine_mut() {
            host.synchronize(crate::shared::prefix::cuda_copy::Stream::Store)?;
            host.synchronize(crate::shared::prefix::cuda_copy::Stream::Restore)?;
        }
        Ok(())
    }

    fn sync_sidecar_accounting_and_stats(&self) {
        let coord = self.coordinator.borrow();
        let guards = self.telemetry_guards.borrow();
        for (slot_id, guard) in guards.iter() {
            if let Ok(accounting) = coord.sidecar_accounting(*slot_id) {
                if let Err(err) = update_sidecar_owners(guard, accounting) {
                    tracing::error!(slot_id, %err, "failed to update live elastic sidecar accounting");
                }
            }
        }
        drop(guards);
        drop(coord);
        self.publish_stats();
    }

    /// Poll `SidecarWakeChannel` + idle evictions on the primary scheduler thread.
    /// Called strictly between complete primary step submissions AND inside the idle receive loop.
    pub fn poll_events(
        &self,
        cache: &mut PrefixCache<HostCopyEngine<'_>, super::prefix::Frontier>,
        family: &super::prefix::Qwen4Prefix<'_, '_>,
    ) -> Result<()> {
        if self.shut_down.get() {
            return Ok(());
        }
        let now = Instant::now();

        // Sync live sidecar active request counts & fast-request activity sequences into coordinator.
        {
            let sidecars = self.sidecars.borrow();
            let mut seqs = self.last_activity_seq.borrow_mut();
            let mut coord = self.coordinator.borrow_mut();
            for handle in sidecars.iter() {
                let seq = handle.activity_seq.load(Ordering::Acquire);
                let prev_seq = seqs.get(&handle.slot_id).copied().unwrap_or(0);
                if seq != prev_seq {
                    seqs.insert(handle.slot_id, seq);
                    let _ = coord.note_activity(handle.slot_id, now);
                }
                let active = handle.active_requests.load(Ordering::Acquire);
                let _ = coord.set_active_requests(handle.slot_id, active, now);
            }
        }

        let events = self.wake_rx.borrow_mut().try_drain();
        let mut changed = false;

        for event in events {
            match event {
                SidecarWakeEvent::WakeRequest { slot_id, reply } => {
                    let min_retained_pages = ((cache.pool().capacity() as f64)
                        * self.config.prefix_floor)
                        .ceil() as usize;
                    let has_pending = cache.has_pending_captures();
                    let res = {
                        let mut coord = self.coordinator.borrow_mut();
                        let mut counters = self.counters.borrow_mut();
                        handle_wake_request_with(
                            cache,
                            &mut *coord,
                            &mut counters,
                            slot_id,
                            reply,
                            has_pending,
                            now,
                            |c, f| c.with_pool_and_reclaimer(|pool, _| f(pool)),
                            |c| Self::sync_all_primary_streams(c, family),
                            |c| {
                                c.evict_one_cold_prefix_for_elastic(family, min_retained_pages)
                                    .map_err(|e| anyhow::anyhow!("{e}"))
                            },
                            || {},
                        )
                    };
                    match res {
                        Ok(did_change) => {
                            if did_change {
                                changed = true;
                            }
                        }
                        Err(err) => {
                            self.sync_sidecar_accounting_and_stats();
                            return Err(err);
                        }
                    }
                }
                SidecarWakeEvent::UploadComplete {
                    slot_id,
                    generation,
                    outcome,
                } => {
                    changed = true;
                    let waking_started = match self.coordinator.borrow().sidecar_state(slot_id) {
                        Some(SidecarSlotState::Waking {
                            generation: g,
                            started_at,
                            ..
                        }) if *g == generation => Some(*started_at),
                        _ => None,
                    };
                    let res = cache.with_pool_and_reclaimer(|pool, _| {
                        self.coordinator
                            .borrow_mut()
                            .complete_wake(slot_id, generation, outcome, pool, now)
                    });
                    match res {
                        Ok(WakeCompletionDisposition::PromotedResident { generation }) => {
                            if let Some(started_at) = waking_started {
                                let wake_ms =
                                    now.saturating_duration_since(started_at).as_secs_f64()
                                        * 1000.0;
                                self.counters.borrow_mut().last_wake_ms = Some(wake_ms);
                            }
                            tracing::info!(slot_id, generation, "elastic sidecar promoted Resident");
                        }
                        Ok(WakeCompletionDisposition::StaleIgnored { expected, got }) => {
                            tracing::debug!(
                                slot_id,
                                expected,
                                got,
                                "ignored stale elastic sidecar UploadComplete"
                            );
                        }
                        Ok(WakeCompletionDisposition::UploadFailedReclaimed { reason }) => {
                            self.counters.borrow_mut().evicts_total += 1;
                            tracing::warn!(
                                slot_id,
                                %reason,
                                "elastic sidecar wake upload failed; slabs cleanly reclaimed"
                            );
                        }
                        Ok(WakeCompletionDisposition::UploadFailedQuarantined { reason }) => {
                            self.counters.borrow_mut().faults_total += 1;
                            tracing::error!(
                                slot_id,
                                %reason,
                                "elastic sidecar wake upload cleanup faulted; slabs quarantined"
                            );
                        }
                        Err(CoordinatorError::PrimaryFailStop(msg)) => {
                            self.counters.borrow_mut().faults_total += 1;
                            self.sync_sidecar_accounting_and_stats();
                            bail!("FATAL elastic VMM primary fail-stop: {msg}");
                        }
                        Err(err) => {
                            tracing::error!(slot_id, %err, "elastic sidecar complete_wake error");
                        }
                    }
                }
                SidecarWakeEvent::IdleEvictTick { now: tick_now } => {
                    let outcomes = cache.with_pool_and_reclaimer(|pool, _| {
                        self.coordinator.borrow_mut().poll_idle_evicts(pool, tick_now)
                    });
                    match outcomes {
                        Ok(list) => {
                            for (_, outcome) in list {
                                if matches!(
                                    outcome,
                                    EvictOutcome::Reclaimed { .. }
                                        | EvictOutcome::FaultedAndQuarantined { .. }
                                ) {
                                    changed = true;
                                    self.counters.borrow_mut().evicts_total += 1;
                                }
                            }
                        }
                        Err(CoordinatorError::PrimaryFailStop(msg)) => {
                            self.counters.borrow_mut().faults_total += 1;
                            self.sync_sidecar_accounting_and_stats();
                            bail!("FATAL elastic VMM primary fail-stop: {msg}");
                        }
                        Err(err) => {
                            tracing::error!(%err, "elastic VMM idle evict error");
                        }
                    }
                }
                SidecarWakeEvent::Shutdown { reply } => {
                    let _ = self.shutdown(cache, family);
                    let _ = reply.send(());
                    return Ok(());
                }
            }
        }

        // Also opportunistically check idle evictions on every poll cycle.
        let idle_res = cache.with_pool_and_reclaimer(|pool, _| {
            self.coordinator.borrow_mut().poll_idle_evicts(pool, now)
        });
        match idle_res {
            Ok(list) => {
                for (_, outcome) in list {
                    if matches!(
                        outcome,
                        EvictOutcome::Reclaimed { .. } | EvictOutcome::FaultedAndQuarantined { .. }
                    ) {
                        changed = true;
                        self.counters.borrow_mut().evicts_total += 1;
                    }
                }
            }
            Err(CoordinatorError::PrimaryFailStop(msg)) => {
                self.counters.borrow_mut().faults_total += 1;
                self.sync_sidecar_accounting_and_stats();
                bail!("FATAL elastic VMM primary fail-stop: {msg}");
            }
            Err(err) => {
                tracing::error!(%err, "elastic VMM poll_idle_evicts error");
            }
        }

        let checks_now = self.counters.borrow().page_table_checks_passed;
        if checks_now != self.last_published_checks.get() {
            self.last_published_checks.set(checks_now);
            changed = true;
        }

        if changed || self.coordinator.borrow().is_primary_fail_stopped() {
            self.sync_sidecar_accounting_and_stats();
        }
        if self.coordinator.borrow().is_primary_fail_stopped() {
            bail!("FATAL elastic VMM primary engine fail-stopped on KV VA hole invariant");
        }
        Ok(())
    }

    /// Execute deterministic 5-step bounded shutdown (`claude #4676 I9`, `#4679`).
    pub fn shutdown(
        &self,
        cache: &mut PrefixCache<HostCopyEngine<'_>, super::prefix::Frontier>,
        family: &super::prefix::Qwen4Prefix<'_, '_>,
    ) -> Result<()> {
        if self.shut_down.replace(true) {
            return Ok(());
        }
        cache.set_reclaimer(None);
        let handles = std::mem::take(&mut *self.sidecars.borrow_mut());
        let threads: Vec<_> = handles.into_iter().map(|h| h.thread).collect();
        let report = cache.with_pool_and_reclaimer(|pool, _| {
            let mut coord = self.coordinator.borrow_mut();
            deterministic_bounded_shutdown(
                &mut coord,
                pool,
                threads,
                Duration::from_millis(250),
                Duration::from_secs(5),
                || {
                    family
                        .drain()
                        .map_err(|e| format!("primary PrefixCopies drain failed: {e}"))
                },
            )
        });
        for slot_id in &report.joined_sidecars {
            self.stream_registry.clear_slot(*slot_id);
        }
        self.telemetry_guards.borrow_mut().clear();
        publish_elastic_vmm_stats(None);
        tracing::info!(
            joined = ?report.joined_sidecars,
            unjoined = ?report.unjoined_sidecars,
            reclaimed = ?report.reclaimed_sidecars,
            quarantined_slabs = report.quarantined_slabs,
            pool_destroyed = report.pool_destroyed,
            primary_fail_stopped = report.primary_fail_stopped,
            elapsed_ms = report.elapsed.as_millis() as u64,
            "Qwen4 elastic VMM deterministic bounded shutdown complete"
        );
        Ok(())
    }

    /// Publish live `/v1/stats["elastic_vmm"]` telemetry snapshot.
    pub fn publish_stats(&self) {
        let coord = self.coordinator.borrow();
        let slab_map = coord.slab_map();
        let counters = self.counters.borrow();
        let mut slots = Vec::new();
        for slot_id in coord.slot_ids() {
            let state_label = match coord.sidecar_state(slot_id) {
                Some(SidecarSlotState::Cold) => "cold",
                Some(SidecarSlotState::Waking { .. }) => "waking",
                Some(SidecarSlotState::Resident { .. }) => "resident",
                Some(SidecarSlotState::Quiescing { .. }) => "quiescing",
                Some(SidecarSlotState::Evicting { .. }) => "evicting",
                Some(SidecarSlotState::Faulted { .. }) => "faulted",
                None => "unknown",
            };
            let active_requests = match coord.sidecar_state(slot_id) {
                Some(SidecarSlotState::Resident { active_requests, .. }) => *active_requests,
                _ => 0,
            };
            let priority_label = match coord.sidecar_spec(slot_id).map(|s| s.priority) {
                Some(crate::shared::elastic_vmm::SidecarPriority::VoiceRealtime) => "voice_realtime",
                Some(crate::shared::elastic_vmm::SidecarPriority::ActiveLlm) => "active_llm",
                None => "unknown",
            };
            let accounting = coord.sidecar_accounting(slot_id).ok();
            slots.push(json!({
                "slot_id": slot_id,
                "sidecar_id": coord.sidecar_spec(slot_id).map(|s| s.sidecar_id.as_str()).unwrap_or("unknown"),
                "priority": priority_label,
                "state": state_label,
                "generation": coord.residency_generation(slot_id).unwrap_or(0),
                "active_requests": active_requests,
                "lent_bytes": slab_map.lent_bytes_for_sidecar(slot_id),
                "accounting": accounting,
            }));
        }
        let lent_pages = slab_map.lent_reclaimable_halves()[0];
        let quarantined_pages = slab_map.quarantined_pages_halves()[0];
        let total_kv = slab_map.total_physical_kv_bytes();
        let quarantined_bytes = slab_map.quarantined_slab_bytes();
        let total_lent_bytes: u64 = coord
            .slot_ids()
            .into_iter()
            .map(|id| slab_map.lent_bytes_for_sidecar(id))
            .sum();
        let primary_active_kv_bytes = total_kv
            .checked_sub(total_lent_bytes.saturating_add(quarantined_bytes));
        publish_elastic_vmm_stats(Some(json!({
            "enabled": true,
            "family": self.family,
            "device": self.device_id,
            "slab_bytes": slab_map.slab_bytes(),
            "planes": slab_map.planes(),
            "slabs_per_plane": slab_map.slabs_per_plane(),
            "total_physical_kv_bytes": total_kv,
            "primary_active_kv_bytes": primary_active_kv_bytes,
            "lent_bytes": total_lent_bytes,
            "quarantined_bytes": quarantined_bytes,
            "lent_reclaimable_pages": lent_pages,
            "quarantined_pages": quarantined_pages,
            "primary_fail_stopped": coord.is_primary_fail_stopped(),
            "assert_page_table": self.test_hooks.assert_page_table,
            "config": self.config,
            "counters": {
                "wakes_total": counters.wakes_total,
                "evicts_total": counters.evicts_total,
                "preempts_total": counters.preempts_total,
                "timeouts_total": counters.timeouts_total,
                "faults_total": counters.faults_total,
                "cold_prefix_evictions_for_wake": counters.cold_prefix_evictions_for_wake,
                "page_table_checks_passed": counters.page_table_checks_passed,
                "page_table_violations": counters.page_table_violations,
                "last_wake_ms": counters.last_wake_ms,
            },
            "host_mirrors": crate::shared::memory_report::reconcile::sidecar_host_mirrors_snapshot(),
            "slots": slots,
        })));
    }
}

impl Drop for Qwen4ElasticVmmState<'_> {
    fn drop(&mut self) {
        if self.shut_down.replace(true) {
            return;
        }
        // Fallback bounded teardown when engine drops outside normal scheduler exit.
        let _ = self.wake_tx.request_shutdown();
        let handles = std::mem::take(&mut *self.sidecars.borrow_mut());
        let threads: Vec<_> = handles.into_iter().map(|h| h.thread).collect();
        let mut dummy_pool = cuteafd_engine::prefix::RefPagePool::new(
            self.coordinator.borrow().slab_map().total_pages(),
            super::engine::UNIT_ROWS,
        );
        let mut coord = self.coordinator.borrow_mut();
        let report = deterministic_bounded_shutdown(
            &mut coord,
            &mut dummy_pool,
            threads,
            Duration::from_millis(250),
            Duration::from_secs(5),
            || Ok(()),
        );
        for slot_id in &report.joined_sidecars {
            self.stream_registry.clear_slot(*slot_id);
        }
        self.telemetry_guards.borrow_mut().clear();
        publish_elastic_vmm_stats(None);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn align_elastic_plane_geometry_keeps_total_within_admitted_kv_budget() -> Result<()> {
        let slab = 16usize << 20;
        let kv_page_bytes = 64 * 1040; // FP8 Qwen4 record page = 66,560 B
        let n_planes = 10;
        let pages = 20_480; // 5,120 units * 4 = 20,480 pages (~1.3 GiB/plane -> ~13 GiB total)
        let geom = align_elastic_plane_geometry(pages, kv_page_bytes, n_planes, slab, 0)?;
        assert_eq!(geom.plane_bytes % slab, 0);
        assert!(geom.slabs_per_plane >= 2);
        assert_eq!(geom.effective_pages, geom.effective_pool_pages * UNIT_PAGES);
        assert!(geom.effective_pool_pages * geom.unit_record_bytes <= geom.plane_bytes);
        // Total physical VMM bytes (planes + 16 MiB dummy) must never exceed admitted raw records!
        let total_vmm = n_planes * geom.plane_bytes + slab;
        let total_admitted = n_planes * pages * kv_page_bytes;
        assert!(
            total_vmm <= total_admitted,
            "total_vmm ({total_vmm}) exceeded admitted ({total_admitted})"
        );
        // Reserving extra static sidecar + EAGER BLAS headroom leaves >= that much room inside total_admitted.
        let extra = (122usize << 20) + (244usize << 20);
        let geom_extra = align_elastic_plane_geometry(pages, kv_page_bytes, n_planes, slab, extra)?;
        assert!(n_planes * geom_extra.plane_bytes + slab + extra <= total_admitted);
        // Tiny budget yielding < 2 slabs/plane fails closed (slab 0 pinned).
        assert!(align_elastic_plane_geometry(64, kv_page_bytes, n_planes, slab, 0).is_err());
        Ok(())
    }

    #[test]
    fn page_table_assertion_accepts_live_and_slab0_and_catches_lent_or_quarantined_units() -> Result<()> {
        let slab = 16usize << 20;
        let unit_bytes = UNIT_PAGES * 64 * 1040; // 266,240 B/unit (63.01 units/slab -> border page 63!)
        let slabs_per_plane = 4;
        let plane_bytes = slabs_per_plane * slab;
        let total_pages = plane_bytes / unit_bytes;
        let mut map = SlabMap::new(&[unit_bytes; 2], &[plane_bytes; 2], slab, total_pages, 0)?;
        let mut pool = cuteafd_engine::prefix::RefPagePool::new(total_pages, super::super::engine::UNIT_ROWS);

        // Before lending: slab 0 (unit 0 / padded 0) and high units pass cleanly.
        assert_no_lent_pages_in_tables(&map, &[0, 4, 8, (total_pages - 1) as i32 * 4], &[0, 1, 2])?;

        // Lend slab group 3 (highest group) to slot 0.
        let lent_pages_range = map.pages_in_group(3);
        let lent_unit = lent_pages_range.start;
        map.commit_lend(0, &[(0, 3), (1, 3)], &mut pool)?;

        // Slab 0 padded entries (page 0, unit 0) MUST still pass!
        assert_no_lent_pages_in_tables(&map, &[0, 0, 4, -1], &[0, 1])?;

        // Any live page_table entry pointing into lent_unit MUST fail loudly!
        let bad_page = (lent_unit * UNIT_PAGES) as i32;
        let err = assert_no_lent_pages_in_tables(&map, &[0, bad_page], &[0]).unwrap_err();
        assert!(err.to_string().contains("ELASTIC_VMM_PAGE_TABLE_VIOLATION"), "{err}");

        // Any live pool_table entry pointing into lent_unit MUST fail loudly!
        let err = assert_no_lent_pages_in_tables(&map, &[0, 4], &[0, lent_unit as i32]).unwrap_err();
        assert!(err.to_string().contains("ELASTIC_VMM_PAGE_TABLE_VIOLATION"), "{err}");

        // Reclaim slab group 3 -> lent_unit passes again!
        map.commit_reclaim(0, &[(0, 3), (1, 3)], &mut pool)?;
        assert_no_lent_pages_in_tables(&map, &[0, bad_page], &[0, lent_unit as i32])?;

        // Quarantine slab group 2 -> its units MUST fail permanently!
        let q_unit = map.pages_in_group(2).start;
        map.quarantine_slabs(&[(0, 2)], &mut pool)?;
        let err = assert_no_lent_pages_in_tables(&map, &[(q_unit * UNIT_PAGES) as i32], &[0]).unwrap_err();
        assert!(err.to_string().contains("ELASTIC_VMM_PAGE_TABLE_VIOLATION"), "{err}");
        Ok(())
    }

    #[test]
    fn elastic_test_hooks_default_clean_and_verify_stray_read_modes() -> Result<()> {
        let default_hooks = ElasticTestHooks::from_env()?;
        assert!(!default_hooks.unmapped_lent_trap);
        assert!(default_hooks.dummy_fill.is_none());
        assert!(default_hooks.stray_read_mode.is_none());
        assert_eq!(default_hooks.assert_page_table, cfg!(debug_assertions));
        // Ensure `ELASTIC_VMM=off` default config disables elastic VMM completely.
        assert!(!ElasticVmmConfig::default().enabled);
        Ok(())
    }

    #[test]
    fn dropped_wake_receiver_skips_pre_lend_and_rolls_back_newly_granted_waking_generation() -> Result<()> {
        use crate::shared::elastic_vmm::{
            ImmediateFence, SidecarPriority, SidecarSlotSpec,
        };
        use cuteafd_engine::elastic::MIN_SLAB_BYTES;
        use cuteafd_ffi::elastic_vmm::{MockVmmBackend, SteppedElasticVmmPool};

        let slab_bytes = MIN_SLAB_BYTES;
        let plane_slabs = vec![4usize; 2];
        let backend = MockVmmBackend::new(&plane_slabs, slab_bytes);
        let driver =
            SteppedElasticVmmPool::new(backend, 0, &plane_slabs, slab_bytes, std::ptr::null_mut())?;
        let page_bytes = 65_536;
        let total_pages = (4 * slab_bytes) / page_bytes;
        let slab_map = SlabMap::new(
            &[page_bytes; 2],
            &[4 * slab_bytes; 2],
            slab_bytes,
            total_pages,
            1,
        )?;
        let mut pool = cuteafd_engine::prefix::RefPagePool::with_reserved(total_pages, 64, 1);
        let initial_free = pool.free();
        let cfg = ElasticVmmConfig {
            enabled: true,
            prefix_floor: 0.10,
            ..Default::default()
        };
        let mut coord = ElasticVmmCoordinator::new(cfg, driver, slab_map, ImmediateFence);
        let slot_bytes = 2 * slab_bytes;
        let _gate = coord.register_sidecar(SidecarSlotSpec {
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
        })?;
        let mut counters = ElasticCounters::default();
        let now = Instant::now();

        // 1. Pre-lend cancellation: receiver already dropped before coordinator runs -> 0 slabs lent!
        let (tx1, rx1) = tokio::sync::oneshot::channel();
        drop(rx1);
        let changed = handle_wake_request_with(
            &mut pool,
            &mut coord,
            &mut counters,
            0,
            tx1,
            false,
            now,
            |p, f| f(p),
            |_| Ok(()),
            |_| Ok(false),
            || {},
        )?;
        assert!(!changed);
        assert_eq!(coord.sidecar_state(0), Some(&SidecarSlotState::Cold));
        assert_eq!(coord.slab_map().lent_bytes_for_sidecar(0), 0);
        assert_eq!(pool.free(), initial_free);
        assert_eq!(counters.wakes_total, 0);
        assert_eq!(counters.timeouts_total, 1);

        // 2. Post-lend delivery failure: receiver drops AFTER `begin_wake` granted Waking gen,
        //    right before `reply.send` -> coordinator MUST immediately roll back to Cold with 0 lent slabs!
        let (tx2, rx2) = tokio::sync::oneshot::channel();
        let mut rx2_opt = Some(rx2);
        let changed = handle_wake_request_with(
            &mut pool,
            &mut coord,
            &mut counters,
            0,
            tx2,
            false,
            now,
            |p, f| f(p),
            |_| Ok(()),
            |_| Ok(false),
            || {
                // Simulate LFM3 timing out and dropping its receiver concurrently while `begin_wake` ran!
                drop(rx2_opt.take());
            },
        )?;
        assert!(changed);
        assert_eq!(
            coord.sidecar_state(0),
            Some(&SidecarSlotState::Cold),
            "abandoned Waking generation must be rolled back immediately to Cold"
        );
        assert_eq!(coord.slab_map().lent_bytes_for_sidecar(0), 0);
        assert_eq!(pool.free(), initial_free);
        assert_eq!(counters.wakes_total, 1);
        assert_eq!(counters.evicts_total, 1);
        assert_eq!(counters.timeouts_total, 2);
        assert!(coord.residency_generation(0).unwrap() >= 2);

        // 3. Duplicate WakeRequest on an already-Resident slot whose receiver drops MUST NOT evict it!
        let (tx3, rx3) = tokio::sync::oneshot::channel();
        handle_wake_request_with(
            &mut pool,
            &mut coord,
            &mut counters,
            0,
            tx3,
            false,
            now,
            |p, f| f(p),
            |_| Ok(()),
            |_| Ok(false),
            || {},
        )?;
        let gen3 = rx3.blocking_recv().unwrap().unwrap();
        coord.complete_wake(0, gen3, Ok(()), &mut pool, now)?;
        assert!(matches!(
            coord.sidecar_state(0),
            Some(SidecarSlotState::Resident { .. })
        ));

        let (tx4, rx4) = tokio::sync::oneshot::channel();
        let mut rx4_opt = Some(rx4);
        handle_wake_request_with(
            &mut pool,
            &mut coord,
            &mut counters,
            0,
            tx4,
            false,
            now,
            |p, f| f(p),
            |_| Ok(()),
            |_| Ok(false),
            || {
                drop(rx4_opt.take());
            },
        )?;
        assert!(
            matches!(coord.sidecar_state(0), Some(SidecarSlotState::Resident { .. })),
            "dropping a duplicate wake receiver on an already-Resident slot must not evict it"
        );
        assert_eq!(coord.slab_map().lent_bytes_for_sidecar(0), slot_bytes as u64);
        Ok(())
    }

    #[test]
    fn trim_static_eager_blas_pages_reserves_244mib_on_unit_boundary() -> Result<()> {
        // Representative Qwen4-35B-A3B FP8 single-RTX geometry: 10 full-attention planes,
        // 65,536 B KV page, 16,384 B index pool page, 77,600 pages (~19,400 units).
        let kv_page = 65_536usize;
        let idx_pool_page = 16_384usize;
        let orig_pages = 77_600usize;
        let trimmed = trim_static_eager_blas_pages(
            orig_pages,
            kv_page,
            kv_page,
            idx_pool_page,
            &[(0, 10, false)],
            &[0],
            ELASTIC_SM120_EAGER_BLAS_EXTRA_BYTES,
        )?;
        assert_eq!(trimmed % UNIT_PAGES, 0);
        assert!(trimmed < orig_pages);
        let freed_units = (orig_pages - trimmed) / UNIT_PAGES;
        let unit_bytes = 10 * (UNIT_PAGES * kv_page + idx_pool_page);
        let freed_bytes = freed_units * unit_bytes;
        assert!(
            freed_bytes >= ELASTIC_SM120_EAGER_BLAS_EXTRA_BYTES,
            "freed {freed_bytes} B < 244 MiB ({ELASTIC_SM120_EAGER_BLAS_EXTRA_BYTES} B)"
        );
        assert!(
            freed_bytes - ELASTIC_SM120_EAGER_BLAS_EXTRA_BYTES < unit_bytes,
            "trim must not exceed one extra allocation unit ({unit_bytes} B)"
        );
        // No-op when need_ranks is empty or eager_blas_extra == 0.
        assert_eq!(
            trim_static_eager_blas_pages(orig_pages, kv_page, kv_page, idx_pool_page, &[(0, 10, false)], &[], ELASTIC_SM120_EAGER_BLAS_EXTRA_BYTES)?,
            orig_pages
        );
        assert_eq!(
            trim_static_eager_blas_pages(orig_pages, kv_page, kv_page, idx_pool_page, &[(0, 10, false)], &[0], 0)?,
            orig_pages
        );

        // Exact 1-unit remaining boundary succeeds (`required == pool - 1` -> leaves `UNIT_PAGES`).
        let exact_fit_units = freed_units + 1;
        assert_eq!(
            trim_static_eager_blas_pages(
                exact_fit_units * UNIT_PAGES,
                kv_page,
                kv_page,
                idx_pool_page,
                &[(0, 10, false)],
                &[0],
                ELASTIC_SM120_EAGER_BLAS_EXTRA_BYTES,
            )?,
            UNIT_PAGES
        );

        // Required trim == pool (leaves 0 KV units) MUST fail admission, never silently return original!
        let err_eq = trim_static_eager_blas_pages(
            freed_units * UNIT_PAGES,
            kv_page,
            kv_page,
            idx_pool_page,
            &[(0, 10, false)],
            &[0],
            ELASTIC_SM120_EAGER_BLAS_EXTRA_BYTES,
        )
        .unwrap_err();
        assert!(
            err_eq.to_string().contains("need >= 1 KV unit remaining"),
            "expected admission error when required == pool, got: {err_eq:#}"
        );

        // Required trim > pool MUST fail admission!
        let err_gt = trim_static_eager_blas_pages(
            (freed_units.saturating_sub(1).max(1)) * UNIT_PAGES,
            kv_page,
            kv_page,
            idx_pool_page,
            &[(0, 10, false)],
            &[0],
            ELASTIC_SM120_EAGER_BLAS_EXTRA_BYTES,
        )
        .unwrap_err();
        assert!(
            err_gt.to_string().contains("need >= 1 KV unit remaining"),
            "expected admission error when required > pool, got: {err_gt:#}"
        );

        // Required rank with 0 reclaimable KV bytes/unit (`n_full=0, has_mtp=false`) MUST fail admission!
        let err_zero_rank = trim_static_eager_blas_pages(
            orig_pages,
            kv_page,
            kv_page,
            idx_pool_page,
            &[(0, 0, false), (1, 10, false)],
            &[0],
            ELASTIC_SM120_EAGER_BLAS_EXTRA_BYTES,
        )
        .unwrap_err();
        assert!(
            err_zero_rank.to_string().contains("0 reclaimable KV bytes/unit"),
            "expected zero-reclaimable-rank error, got: {err_zero_rank:#}"
        );

        // Required rank missing from rank_planes MUST fail admission!
        let err_missing_rank = trim_static_eager_blas_pages(
            orig_pages,
            kv_page,
            kv_page,
            idx_pool_page,
            &[(1, 10, false)],
            &[0],
            ELASTIC_SM120_EAGER_BLAS_EXTRA_BYTES,
        )
        .unwrap_err();
        assert!(
            err_missing_rank.to_string().contains("missing from rank_planes"),
            "expected missing-rank error, got: {err_missing_rank:#}"
        );
        Ok(())
    }
}
