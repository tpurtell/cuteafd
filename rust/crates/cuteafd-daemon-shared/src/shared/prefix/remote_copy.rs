//! One-sided RC RDMA Spark prefix-tier copy engine (`RemoteArenaCopyEngine`, RFC #425 R2 §§ 3, 4a, 7 M2b).
//!
//! Moves prefix snapshot pages and marks directly between GPUDirect dma-buf registered GPU VRAM
//! allocations and 2 MiB-striped Spark RAM arenas via per-rank [`RemoteArenaEngine`] (`kv` QP sets):
//! - Optional typed KV vaults reserve disjoint rank-local tails for whole bank pages.
//! - Splits prefix extents at both `Regions` allocation boundaries and 2 MiB stripe boundaries taken
//!   over the flat virtual offset `chunk_id * chunk_bytes + offset`, assigning stripes round-robin
//!   across Spark ranks (`(flat_offset / 2 MiB) % num_ranks`, RFC §4a N3).
//! - `d2h_many` posts batched `RDMA_WRITE`s immediately (via RO=1 read-source or RO=0 MR per
//!   negotiated capability, respecting `max_inflight_write_bytes` pacing); `h2d_many` posts batched
//!   `RDMA_READ`s strictly landing through the RO=0 MR.
//! - `completed`, `wait`, and `release_barrier` poll the CQ directly with no phantom anchor stream,
//!   so `before_device_evict`, `prefill_hold`, and `drain` make progress without `tick()` (RFC I1).
//! - Any terminal rank error cascades `#408` drain across every rank and fails closed without
//!   returning corrupt bytes or releasing device owners before proven DMA quiescence (RFC §3, I2).

use crate::shared::memory::device::{Allocation, Device};
use crate::shared::prefix::cuda_copy::{Regions, SnapshotOwner};
use anyhow::{anyhow, bail, ensure, Context, Result};
use cuteafd_core::remote_arena::{
    split_striped_extent, StripeSlice, REMOTE_ARENA_DMABUF_ALIGN, REMOTE_ARENA_DRAIN_BOUND_MS,
    REMOTE_ARENA_MAX_CHAIN, REMOTE_ARENA_STRIPE_BYTES,
};
use cuteafd_ffi::remote_arena::RemoteArenaOpcode;
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary};
use cuteafd_hostcache::copy::{CopyEngine, DeviceRange, Event, Stream};
use cuteafd_hostcache::pool::{HostChunk, HostRange, PinnedMemory};
use cuteafd_transport::remote_arena::port_budget::{Class, Limits, PortBudget, Waiting};
use cuteafd_transport::remote_arena::{
    NativeArenaContext, NativeRemoteArenaBackend, RemoteArenaBackend, RemoteArenaEngine,
    SharedPortMonitor, SharedPortPressure, SharedPortState, TransferHold, TransferId, TransferOp,
};
use std::collections::VecDeque;
use std::ffi::c_void;
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, Instant};

mod vault;
pub use vault::{
    KvVault, KvVaultTransport, ProducerReady, VaultError, VaultLimits, VaultPageFetch,
    VaultPageStore, VaultRecordFetch, VaultStatus, VaultTicket,
};

/// Default upper bound for [`CopyEngine::release_barrier`] waiting on live Spark CQEs before
/// escalating to `#408` terminal drain (`10 * REMOTE_ARENA_DRAIN_BOUND_MS` = 5 s).
pub const DEFAULT_RELEASE_BARRIER_TIMEOUT: Duration =
    Duration::from_millis(REMOTE_ARENA_DRAIN_BOUND_MS * 10);
/// Hard ceiling on configurable release-barrier deadlines so callers cannot disable the bound.
pub const MAX_RELEASE_BARRIER_TIMEOUT: Duration = Duration::from_secs(60);

/// Short active-poll window after recent progress in [`RemoteArenaCopyEngine::wait`] before
/// falling back to `std::thread::sleep` (not varied independently in the #835 sweep; avoids
/// Linux timer-slack gaps between paced READ waves without spinning indefinitely on a stall).
const WAIT_ACTIVE_SPIN_NS: u64 = 250_000;

/// Completion-driven RDMA_READ pacing policy for [`RemoteArenaCopyEngine`].
///
/// Caps concurrent Spark reading ranks, total outstanding RDMA_READ bytes, and per-WR slice size
/// (while serializing destination GPUs one `device_id` at a time) so multi-Spark fan-in does not
/// overrun coordinator RX buffers on an otherwise idle port and trigger PFC / RoCE
/// adaptive-retransmit stalls (#835).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReadPacingConfig {
    /// Maximum total RDMA_READ bytes outstanding across all Spark ranks simultaneously.
    pub max_inflight_read_bytes: usize,
    /// Maximum number of Spark ranks allowed to have RDMA_READs outstanding simultaneously.
    pub max_concurrent_read_ranks: usize,
    /// Maximum RDMA_READ WR payload length (splits larger 2 MiB stripes into finer slices so
    /// CQE-driven refill stays smooth and active ranks share the read window evenly).
    pub max_read_chunk_bytes: usize,
}

/// Default completion-driven RDMA_READ pacing policy (fallback when link rates are unknown;
/// live clusters derive `max_concurrent_read_ranks` via [`derive_idle_read_pacing`] and adapt to
/// shared-port ingress via [`effective_read_pacing`], #835 / #852):
/// - `max_concurrent_read_ranks = 3`: caps concurrent 100 GbE Spark fan-in to 300 GbE (75% of a
///   400 GbE coordinator port), staying below `raptor`'s pause watermark on a dedicated port across
///   `1×4`, `2×4`, `1×6`, and `2×6` (idle and same-server concurrent decode/prefill). In the live
///   `1×6` sweep (#835), 3 ranks at 4, 6, and 8 MiB all produced 0 pauses and 0 stalls, whereas 4
///   and 6 ranks at 6 MiB stalled (`r4-b6m`: 1,306 pauses, 85 ms max; `r6-b6m`: 1,826 pauses,
///   130 ms max) and 2 ranks capped throughput at 21.8 GB/s; when co-tenant traffic shares the
///   same coordinator port, [`effective_read_pacing`] dynamically paces reads down.
/// - `max_inflight_read_bytes = 4 MiB`: lowest tested in-flight read byte cap at 3 ranks (4, 6,
///   and 8 MiB all achieved 0 pauses/0 stalls and 28.4–29.7 GB/s median on an idle port, with
///   4 MiB showing the tightest p95 in the `1x6` sweep).
/// - `max_read_chunk_bytes = 512 KiB`: splits coalesced 2 MiB stripes into finer WRs for
///   CQE-driven refill (not varied independently in the sweep).
/// - Single destination GPU at a time: multi-GPU restores drain one target `device_id` to 0
///   outstanding READ bytes before activating the next so `mlx5_0` does not interleave
///   cross-root-complex GPUDirect P2P writes to two GPUs simultaneously (measured on `2x6`, where
///   concurrent dual-GPU reads stalled 20/20 even at 3 ranks / 4 MiB, whereas per-GPU serialized
///   reads ran at 28.6 GB/s median with 0 pauses and 0 stalls on an idle port).
pub const DEFAULT_READ_PACING: ReadPacingConfig = ReadPacingConfig {
    max_inflight_read_bytes: 4 * 1024 * 1024,
    max_concurrent_read_ranks: 3,
    max_read_chunk_bytes: 512 * 1024,
};

/// Target aggregate Spark RDMA_READ ingress ceiling as a rational fraction (`3/4 = 75%`) of the
/// coordinator's effective RDMA port rate on an otherwise idle port.
///
/// Matches #835's measured clean/stalled cliff on a 400 GbE coordinator with 100 GbE Sparks:
/// `3 × 100 Gb/s = 300 Gb/s (75%)` ran clean (`0` pauses, `0` stalls), whereas `4 × 100 Gb/s =
/// 400 Gb/s (100%)` triggered PFC pauses and adaptive retransmits (`r4-b6m`: 1,306 pauses,
/// 85 ms max).
const IDLE_READ_INGRESS_UTIL_NUM: u128 = 3;
const IDLE_READ_INGRESS_UTIL_DEN: u128 = 4;

/// Derives an idle-port [`ReadPacingConfig`] from the coordinator's effective RDMA port rate
/// (`local_port_mbps`) and the participating Spark ranks' reported effective RDMA port rates
/// (`peer_port_mbps`), keeping worst-case concurrent Spark ingress at or below 75% of coordinator
/// RX capacity (`floor(local_mbps * 3 / (max_peer_mbps * 4)).max(1)`).
///
/// Falls back to [`DEFAULT_READ_PACING`] whenever the coordinator rate is unknown/zero, the peer
/// list is empty, or any participating peer did not report a positive rate.
pub fn derive_idle_read_pacing(
    local_port_mbps: Option<u64>,
    peer_port_mbps: &[Option<u64>],
) -> ReadPacingConfig {
    let Some(local_mbps) = local_port_mbps.filter(|&mbps| mbps > 0) else {
        return DEFAULT_READ_PACING;
    };
    if peer_port_mbps.is_empty() {
        return DEFAULT_READ_PACING;
    }
    let mut max_peer_mbps = 0u64;
    for &rate in peer_port_mbps {
        let Some(peer_mbps) = rate.filter(|&mbps| mbps > 0) else {
            return DEFAULT_READ_PACING;
        };
        max_peer_mbps = max_peer_mbps.max(peer_mbps);
    }
    let numerator = u128::from(local_mbps).saturating_mul(IDLE_READ_INGRESS_UTIL_NUM);
    let denominator = u128::from(max_peer_mbps).saturating_mul(IDLE_READ_INGRESS_UTIL_DEN);
    let derived_ranks = (numerator / denominator)
        .max(1)
        .min(usize::MAX as u128) as usize;
    ReadPacingConfig {
        max_concurrent_read_ranks: derived_ranks,
        ..DEFAULT_READ_PACING
    }
}

/// Minimum WR chunk size (128 KiB, ~10 µs on 100 GbE) used when slicing RDMA_READs under
/// shared-port contention so cross-root-complex GPUDirect P2P bursts stay below NIC PFC watermarks.
const SHARED_PORT_READ_CHUNK_BYTES: usize = 128 * 1024;

/// Adjusts an idle-port [`ReadPacingConfig`] for live shared-port fabric pressure (#852).
///
/// - [`SharedPortState::Dedicated`]: returns `idle` unchanged (full idle-port concurrency,
///   in-flight window, and 512 KiB WR chunks).
/// - [`SharedPortState::SharedActive`]: caps concurrent reading ranks to
///   `(idle.max_concurrent_read_ranks / 3).max(1)` (`1` rank on a 400 GbE / 100 GbE cluster),
///   WR slice size to `min(idle.max_read_chunk_bytes, 128 KiB)` (~10 µs wire bursts instead of
///   41 µs 512 KiB bursts), and in-flight READ bytes to `2 * shared_chunk * shared_ranks`
///   (`256 KiB` for 1 rank, clamped to `idle.max_inflight_read_bytes`).
/// - [`SharedPortState::Congested`]: caps concurrent reading ranks to `1`, WR slice size to
///   `min(idle.max_read_chunk_bytes, 128 KiB)`, and in-flight READ bytes to `1 * shared_chunk`
///   (`128 KiB` serialized, clamped to `idle.max_inflight_read_bytes`) while hardware
///   `roce_adp_retrans` is active.
///
/// If pressure escalates mid-restore after larger `512 KiB` WRs were already queued,
/// `pump_paced_reads` issues any single oversized op strictly alone when `total_inflight == 0`
/// without needing to re-split queued ops.
pub fn effective_read_pacing(
    idle: ReadPacingConfig,
    pressure: SharedPortState,
) -> ReadPacingConfig {
    let idle_chunk = idle.max_read_chunk_bytes.max(1);
    let idle_inflight = idle.max_inflight_read_bytes.max(1);
    let shared_chunk = idle_chunk.min(SHARED_PORT_READ_CHUNK_BYTES).min(idle_inflight);
    match pressure {
        SharedPortState::Dedicated => ReadPacingConfig {
            max_inflight_read_bytes: idle_inflight,
            max_concurrent_read_ranks: idle.max_concurrent_read_ranks.max(1),
            max_read_chunk_bytes: idle_chunk,
        },
        SharedPortState::SharedActive => {
            let shared_ranks = (idle.max_concurrent_read_ranks / 3).max(1);
            let shared_inflight = shared_chunk
                .saturating_mul(2)
                .saturating_mul(shared_ranks)
                .min(idle_inflight);
            ReadPacingConfig {
                max_inflight_read_bytes: shared_inflight,
                max_concurrent_read_ranks: shared_ranks,
                max_read_chunk_bytes: shared_chunk,
            }
        }
        SharedPortState::Congested => ReadPacingConfig {
            max_inflight_read_bytes: shared_chunk,
            max_concurrent_read_ranks: 1,
            max_read_chunk_bytes: shared_chunk,
        },
    }
}

/// Validates the coordinator host's kernel page size against [`REMOTE_ARENA_DMABUF_ALIGN`] (4 KiB).
///
/// For any power-of-two host kernel page size `<= 4 KiB`, coordinator GPUDirect dma-buf export
/// alignment is pinned to [`REMOTE_ARENA_DMABUF_ALIGN`] (4 KiB) to match loader admission and
/// planner budgets byte-for-byte. Kernels with `page > 4 KiB` (or non-power-of-two/invalid
/// values) fail closed so physical dma-buf allocations can never silently diverge from the
/// planner's 4 KiB budget.
fn validate_dmabuf_host_page_size(host_page: isize) -> Result<usize> {
    ensure!(
        host_page > 0,
        "failed to query host page size for GPUDirect dma-buf export (sysconf returned {host_page})"
    );
    let page = host_page as usize;
    ensure!(
        page.is_power_of_two() && page <= REMOTE_ARENA_DMABUF_ALIGN,
        "host page size {page} B is incompatible with pinned REMOTE_ARENA_DMABUF_ALIGN ({REMOTE_ARENA_DMABUF_ALIGN} B); \
         planner and loader admission budgets assume a <=4 KiB coordinator host page size for GPUDirect \
         dma-buf exports; supporting >4 KiB coordinator kernels requires threading host page size into planner admission"
    );
    Ok(REMOTE_ARENA_DMABUF_ALIGN)
}

/// Pinned host-page alignment enforced for coordinator GPUDirect dma-buf device exports.
///
/// Pins to [`REMOTE_ARENA_DMABUF_ALIGN`] (4 KiB) on all `<=4 KiB` coordinator kernels and fails
/// closed on `>4 KiB` kernels so planner budgets and physical dma-buf receipts never diverge.
pub fn dmabuf_export_align() -> Result<usize> {
    // SAFETY: `sysconf(_SC_PAGESIZE)` has no safety preconditions.
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as isize;
    validate_dmabuf_host_page_size(page)
}

/// Validates that `buffer` is non-null, nonzero, and host-page-aligned in both base and length
/// for GPUDirect dma-buf MR export (RFC #425 R2 B2, `native.cc:4716-4720`).
pub fn validate_dmabuf_export_buffer(buffer: CuteafdDeviceBuffer) -> Result<()> {
    let align = dmabuf_export_align()?;
    let ptr = buffer.ptr as usize;
    ensure!(
        ptr != 0 && buffer.bytes > 0 && buffer.device_id >= 0,
        "RemoteArena device buffer must be non-null, nonzero, and on a valid GPU"
    );
    ensure!(
        ptr % align == 0 && buffer.bytes % align == 0,
        "RemoteArena dma-buf device buffer is not {align}-byte page aligned (ptr={ptr:#x}, bytes={}, device={})",
        buffer.bytes,
        buffer.device_id
    );
    ptr.checked_add(buffer.bytes)
        .context("RemoteArena device buffer address overflow")?;
    Ok(())
}

/// One dma-buf registered GPU buffer and its local HCA MR region IDs.
#[derive(Clone, Copy, Debug)]
pub struct RegisteredDeviceRegion {
    pub buffer: CuteafdDeviceBuffer,
    /// RO=0 MR (`IBV_ACCESS_LOCAL_WRITE`) used for `RDMA_READ` landings and fallback writes.
    pub read_landing_region: u32,
    /// MR used for `RDMA_WRITE` source reads (RO=1 when negotiated, else `read_landing_region`).
    pub write_source_region: u32,
}

/// One Spark rank's connected `kv` QP set and committed KV arena descriptor.
pub struct RemoteRankEndpoint<B: RemoteArenaBackend = NativeRemoteArenaBackend> {
    pub rank: usize,
    pub engine: RemoteArenaEngine<B>,
    /// Responder MR `rkey` at IOVA 0 for this rank's `remote-arena/kv` arena.
    pub rkey: u32,
    /// Per-rank arena capacity in bytes (positive multiple of 2 MiB).
    pub arena_bytes: u64,
}

#[derive(Clone, Copy, Debug)]
struct VirtualChunk {
    base_flat_offset: u64,
    bytes: usize,
}

#[derive(Clone, Copy, Debug)]
struct PendingTransfer {
    issue_seq: u64,
    rank_idx: usize,
    transfer_id: TransferId,
}

#[derive(Clone, Copy, Debug)]
struct QueuedReadOp {
    stream_i: usize,
    issue_seq: u64,
    op: TransferOp,
}

/// One Spark rank's part of a save that has no write credit on the port yet.
#[derive(Debug)]
struct QueuedWrite {
    stream_i: usize,
    issue_seq: u64,
    rank_idx: usize,
    /// The card the ops read from.
    device: i32,
    bytes: usize,
    ops: Vec<TransferOp>,
}

#[derive(Clone, Copy, Debug)]
struct RecordedEvent {
    stream: Stream,
    up_to_seq: u64,
}

#[derive(Clone, Debug)]
enum TerminalState {
    Active,
    /// `#408` drain completed with proven DMA quiescence across EVERY rank.
    Quiescent { reason: String },
    /// `#408` drain did NOT prove quiescence on at least one rank; owners and MRs stay retained.
    Unproven { reason: String },
}

struct NativeDeviceMrCleanup<'a> {
    library: &'a NativeLibrary,
    ctx: *mut c_void,
    region_ids: Vec<u32>,
}

/// Spark-tier one-sided RDMA copy engine implementing [`PinnedMemory`] and [`CopyEngine`].
pub struct RemoteArenaCopyEngine<'a, B: RemoteArenaBackend = NativeRemoteArenaBackend> {
    regions: Regions,
    /// Sorted in lockstep with `regions.buffers` by `buffer.ptr as u64`.
    device_regions: Vec<RegisteredDeviceRegion>,
    /// Sorted unique CUDA `device_id`s across `device_regions` (length 1 on single-GPU, 2 on TP2).
    read_device_ids: Vec<i32>,
    /// Index into `read_device_ids` for each entry of `device_regions`.
    region_dev_slots: Vec<usize>,
    ranks: Vec<RemoteRankEndpoint<B>>,
    /// Ordinary prefix chunks grow from the front. Vaults reserve THP-aligned tails.
    prefix_rank_bytes: u64,
    vaults: Option<Box<vault::VaultState<'a>>>,
    /// Set by `HostCopyEngine::prepare_for_kv_tier` under `KV_TIER=spark|spark-ddr5` so
    /// `PrefixCache::new` retains this engine with a zero-byte `SlabPool` before `reserve_vaults`
    /// runs during scheduler initialization.
    exclusive_kv_tier_enabled: bool,
    owner_landing_verified: bool,
    chunks: Vec<Option<VirtualChunk>>,
    next_flat_offset: u64,
    started: Instant,
    barrier_timeout: Duration,
    submissions: u64,
    issue_seq: u64,
    stream_last_seq: [u64; 2],
    stream_transfers: [VecDeque<PendingTransfer>; 2],
    read_pacing: ReadPacingConfig,
    /// Optional lock-free shared-port pressure handle read via one relaxed atomic load per pump.
    port_pressure: Option<Arc<SharedPortPressure>>,
    /// Optional background sysfs monitor shared by attached engines on the same port.
    port_monitor: Option<Arc<SharedPortMonitor>>,
    /// The port's budget over all engines (#1518). `None`: this engine paces only itself.
    port_budget: Option<Arc<PortBudget>>,
    /// While reads are queued: their place in the budget's line, with the device they wait for.
    port_waiting: Option<(i32, Waiting)>,
    /// Saves without a write credit yet, oldest first; empty without a port budget.
    queued_writes: VecDeque<QueuedWrite>,
    /// The cards queued saves read from, announced to the port's budget.
    write_waiting: Vec<(i32, Waiting)>,
    /// Paced RDMA_READ queues indexed `[dev_slot][rank_idx]` so multi-GPU restores drain one
    /// destination GPU at a time without cross-root-complex P2P write contention.
    queued_read_ops: Vec<Vec<VecDeque<QueuedReadOp>>>,
    queued_read_count: [usize; 2],
    active_read_dev_slot: Option<usize>,
    read_rank_cursor: usize,
    terminal: TerminalState,
    /// Reusable scratch buffers to keep hot-path submissions allocation-light.
    routed: Vec<(usize, HostRange, CuteafdDeviceBuffer)>,
    stripes: Vec<StripeSlice>,
    per_rank_ops: Vec<Vec<TransferOp>>,
    /// With a port budget: the card each of `per_rank_ops` reads from.
    per_rank_devices: Vec<Vec<i32>>,
    per_dev_rank_read_ops: Vec<Vec<Vec<TransferOp>>>,
    /// Registered allocation owners outlive every in-flight RDMA op (retained on unproven drain).
    owners: Vec<Rc<Allocation<'a>>>,
    retained: Vec<Rc<dyn SnapshotOwner + 'a>>,
    mr_cleanup: Option<NativeDeviceMrCleanup<'a>>,
    /// Keeps the parent `NativeArenaContext` (or test fabric) alive strictly past QP destroy and
    /// MR deregistration in `Drop` (forgotten if DMA quiescence is unproven).
    context_guard: Option<Arc<dyn std::any::Any + Send + Sync>>,
    /// Keeps committed post-`RACT` Spark `remote-arena/kv` + `remote-arena/registration` owners
    /// visible in `memory_reconciliation` until this engine tears down cleanly.
    telemetry_guard: Option<crate::shared::memory_report::reconcile::RemoteArenaTelemetryGuard>,
}

/// Pre-validated and GPUDirect dma-buf MR-registered coordinator device buffers ready to attach to
/// committed Spark `remote-arena/kv` ranks.
///
/// Automatically deregisters every registered device MR on drop if not consumed by
/// [`RemoteArenaCopyEngine::from_preregistered_native`], so validating `Regions` and registering
/// device MRs BEFORE `attach_kv` never leaks MRs or Spark arenas on error.
pub struct PreRegisteredNativeDeviceRegions<'a> {
    device_regions: Vec<RegisteredDeviceRegion>,
    owners: Vec<Rc<Allocation<'a>>>,
    retained: Vec<Rc<dyn SnapshotOwner + 'a>>,
    mr_cleanup: Option<NativeDeviceMrCleanup<'a>>,
    // Dropped strictly AFTER `mr_cleanup` deregisters MRs in `Drop::drop`.
    ctx: Arc<NativeArenaContext>,
}

impl Drop for PreRegisteredNativeDeviceRegions<'_> {
    fn drop(&mut self) {
        if let Some(cleanup) = self.mr_cleanup.take() {
            for region in cleanup.region_ids {
                // SAFETY: `self.ctx` outlives `mr_cleanup`, and no QP has been attached yet.
                if let Err(err) =
                    unsafe { cleanup.library.remote_arena_deregister(cleanup.ctx, region) }
                {
                    tracing::error!(
                        region,
                        %err,
                        "deregistering pre-registered RemoteArena device MR on drop"
                    );
                }
            }
        }
    }
}

impl<'a> RemoteArenaCopyEngine<'a, NativeRemoteArenaBackend> {
    /// Pre-validates `Regions` + 4 KiB dma-buf alignment and registers every owned snapshot buffer
    /// (`owners` and `retained`) on `ctx` via GPUDirect dma-buf BEFORE committing any Spark
    /// `remote-arena/kv` arena.
    ///
    /// Every registered buffer MUST be backed by a strong `Rc<Allocation<'a>>` in `owners` or an
    /// `Rc<dyn SnapshotOwner + 'a>` in `retained` so `RemoteArenaCopyEngine::drop` can quarantine
    /// every backing GPU allocation on unproven DMA quiescence or failed QP destruction even when
    /// the caller drops its own cache handles on unwind.
    pub fn register_native_device_regions(
        library: &'a NativeLibrary,
        ctx: Arc<NativeArenaContext>,
        owners: Vec<Rc<Allocation<'a>>>,
        retained: Vec<Rc<dyn SnapshotOwner + 'a>>,
        use_ro1_write_source: bool,
    ) -> Result<PreRegisteredNativeDeviceRegions<'a>> {
        let raw_ctx = ctx.raw();
        ensure!(!raw_ctx.is_null(), "RemoteArena native context is null");
        ensure!(
            owners
                .iter()
                .all(|owner| std::ptr::eq(owner.device.library, library)),
            "snapshot allocations belong to a different native library"
        );
        let retained_buffers = retained
            .iter()
            .map(|owner| owner.snapshot_buffers())
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .flatten();
        let all: Vec<CuteafdDeviceBuffer> = owners
            .iter()
            .map(|owner| owner.buffer)
            .chain(retained_buffers)
            .collect();
        ensure!(!all.is_empty(), "RemoteArena snapshot registration is empty");
        // Validate Regions & strict 4 KiB dma-buf alignment BEFORE registering any MR.
        let _ = Regions::new(&all)?;
        for &buf in &all {
            validate_dmabuf_export_buffer(buf)?;
        }

        let mut registered_ids =
            Vec::with_capacity(all.len() * (1 + usize::from(use_ro1_write_source)));
        let mut device_regions = Vec::with_capacity(all.len());

        let reg_result = (|| -> Result<()> {
            for &buf in &all {
                let device = Device {
                    library,
                    id: buf.device_id,
                };
                let (read_region, _lkey) = device.run(|| {
                    // SAFETY: `raw_ctx` is live, `buf` is dma-buf aligned and retained by caller/owners.
                    unsafe {
                        library.remote_arena_register_device(raw_ctx, buf.ptr, buf.bytes, false)
                    }
                })?;
                registered_ids.push(read_region);
                let write_region = if use_ro1_write_source {
                    let (ro1_region, _lkey) = device.run(|| {
                        // SAFETY: `raw_ctx` is live; RO=1 MR is strictly used as RDMA_WRITE source.
                        unsafe {
                            library.remote_arena_register_device(raw_ctx, buf.ptr, buf.bytes, true)
                        }
                    })?;
                    registered_ids.push(ro1_region);
                    ro1_region
                } else {
                    read_region
                };
                device_regions.push(RegisteredDeviceRegion {
                    buffer: buf,
                    read_landing_region: read_region,
                    write_source_region: write_region,
                });
            }
            Ok(())
        })();

        if let Err(err) = reg_result {
            for region in registered_ids {
                // SAFETY: rolling back MRs registered above; no QP has referenced them yet.
                let _ = unsafe { library.remote_arena_deregister(raw_ctx, region) };
            }
            return Err(err);
        }

        Ok(PreRegisteredNativeDeviceRegions {
            device_regions,
            owners,
            retained,
            mr_cleanup: Some(NativeDeviceMrCleanup {
                library,
                ctx: raw_ctx,
                region_ids: registered_ids,
            }),
            ctx,
        })
    }

    /// Consumes pre-registered coordinator device regions and attaches them to committed per-rank
    /// Spark `remote-arena/kv` endpoints. On error, `prereg` drops and deregisters every device MR.
    pub fn from_preregistered_native(
        mut prereg: PreRegisteredNativeDeviceRegions<'a>,
        ranks: Vec<RemoteRankEndpoint<NativeRemoteArenaBackend>>,
    ) -> Result<Self> {
        let device_regions = std::mem::take(&mut prereg.device_regions);
        let owners = std::mem::take(&mut prereg.owners);
        let retained = std::mem::take(&mut prereg.retained);
        let mut engine = Self::from_registered(device_regions, owners, retained, ranks)?;
        engine.mr_cleanup = prereg.mr_cleanup.take();
        let ctx_guard = Arc::clone(&prereg.ctx);
        engine.context_guard = Some(ctx_guard);
        Ok(engine)
    }
}

impl<'a, B: RemoteArenaBackend> RemoteArenaCopyEngine<'a, B> {
    /// Builds a [`RemoteArenaCopyEngine`] over pre-registered dma-buf device regions and
    /// connected per-Spark-rank [`RemoteArenaEngine`] endpoints.
    pub fn from_registered(
        mut device_regions: Vec<RegisteredDeviceRegion>,
        owners: Vec<Rc<Allocation<'a>>>,
        retained: Vec<Rc<dyn SnapshotOwner + 'a>>,
        ranks: Vec<RemoteRankEndpoint<B>>,
    ) -> Result<Self> {
        ensure!(!device_regions.is_empty(), "RemoteArena device regions are empty");
        ensure!(!ranks.is_empty(), "RemoteArena requires at least one Spark rank");
        for reg in &device_regions {
            validate_dmabuf_export_buffer(reg.buffer)?;
        }
        device_regions.sort_unstable_by_key(|reg| reg.buffer.ptr as u64);
        let buffers: Vec<CuteafdDeviceBuffer> = device_regions.iter().map(|r| r.buffer).collect();
        let regions = Regions::new(&buffers)?;

        let stripe = REMOTE_ARENA_STRIPE_BYTES as u64;
        let rank_arena_bytes = ranks[0].arena_bytes;
        ensure!(
            rank_arena_bytes > 0 && rank_arena_bytes % stripe == 0,
            "RemoteArena per-rank arena size ({rank_arena_bytes} B) must be a positive multiple of 2 MiB"
        );
        for (idx, ep) in ranks.iter().enumerate() {
            ensure!(
                ep.arena_bytes == rank_arena_bytes,
                "RemoteArena rank {idx} arena size {} B differs from rank 0 ({rank_arena_bytes} B)",
                ep.arena_bytes
            );
            ensure!(
                !ep.engine.is_terminal(),
                "RemoteArena rank {idx} engine is already terminal"
            );
        }

        let mut read_device_ids: Vec<i32> = device_regions
            .iter()
            .map(|r| r.buffer.device_id)
            .collect();
        read_device_ids.sort_unstable();
        read_device_ids.dedup();
        let region_dev_slots: Vec<usize> = device_regions
            .iter()
            .map(|r| read_device_ids.binary_search(&r.buffer.device_id).unwrap())
            .collect();
        let num_dev_slots = read_device_ids.len();
        let num_ranks = ranks.len();
        Ok(Self {
            regions,
            device_regions,
            read_device_ids,
            region_dev_slots,
            ranks,
            prefix_rank_bytes: rank_arena_bytes,
            vaults: None,
            exclusive_kv_tier_enabled: false,
            owner_landing_verified: false,
            chunks: Vec::new(),
            next_flat_offset: 0,
            started: Instant::now(),
            barrier_timeout: DEFAULT_RELEASE_BARRIER_TIMEOUT,
            submissions: 0,
            issue_seq: 0,
            stream_last_seq: [0; 2],
            stream_transfers: [VecDeque::new(), VecDeque::new()],
            read_pacing: DEFAULT_READ_PACING,
            port_pressure: None,
            port_monitor: None,
            port_budget: None,
            port_waiting: None,
            queued_writes: VecDeque::new(),
            write_waiting: Vec::new(),
            queued_read_ops: (0..num_dev_slots)
                .map(|_| (0..num_ranks).map(|_| VecDeque::new()).collect())
                .collect(),
            queued_read_count: [0; 2],
            active_read_dev_slot: None,
            read_rank_cursor: 0,
            terminal: TerminalState::Active,
            routed: Vec::new(),
            stripes: Vec::new(),
            per_rank_ops: (0..num_ranks).map(|_| Vec::new()).collect(),
            per_rank_devices: (0..num_ranks).map(|_| Vec::new()).collect(),
            per_dev_rank_read_ops: (0..num_dev_slots)
                .map(|_| (0..num_ranks).map(|_| Vec::new()).collect())
                .collect(),
            owners,
            retained,
            mr_cleanup: None,
            context_guard: None,
            telemetry_guard: None,
        })
    }

    pub fn set_telemetry_guard(
        &mut self,
        guard: crate::shared::memory_report::reconcile::RemoteArenaTelemetryGuard,
    ) {
        self.telemetry_guard = Some(guard);
    }

    pub fn num_ranks(&self) -> usize {
        self.ranks.len()
    }

    pub fn total_cluster_bytes(&self) -> u64 {
        (self.ranks.len() as u64).saturating_mul(self.ranks[0].arena_bytes)
    }

    /// Capacity for SlabPool after all vault reservations. Prefix chunks cannot enter a vault.
    pub fn prefix_cluster_bytes(&self) -> Result<u64> {
        self.prefix_rank_bytes.checked_mul(self.num_ranks() as u64)
            .context("prefix capacity overflow")
    }

    /// Remaining per-rank bytes reserved for bottom-up ordinary prefix `SlabPool` chunks.
    pub fn prefix_rank_bytes(&self) -> u64 {
        self.prefix_rank_bytes
    }

    /// Observed equal per-rank RACT arena grant across all connected Spark ranks.
    pub fn per_rank_arena_bytes(&self) -> u64 {
        self.ranks.first().map_or(0, |r| r.arena_bytes)
    }

    /// True once `#1519` KV vaults have been reserved on this engine.
    pub fn has_vault(&self) -> bool {
        self.vaults.is_some()
    }

    /// True when `#1521` exclusive Spark KV tiering has claimed this engine ahead of
    /// `reserve_vaults` (keeping `PrefixCache` `SlabPool` disabled while retaining this engine).
    pub fn exclusive_kv_tier_enabled(&self) -> bool {
        self.exclusive_kv_tier_enabled
    }

    pub fn set_exclusive_kv_tier_enabled(&mut self, enabled: bool) {
        self.exclusive_kv_tier_enabled = enabled;
    }

    /// True once GPUDirect dma-buf GPU landing ordering has been verified for every registered GPU.
    pub fn owner_landing_verified(&self) -> bool {
        self.owner_landing_verified
    }

    /// Sorted unique CUDA device ordinals covered by this engine's registered dma-buf regions.
    pub fn device_ids(&self) -> &[i32] {
        &self.read_device_ids
    }

    /// Returns the unique owning CUDA `device_id` for registered `range`, failing closed if
    /// unregistered or crossing GPU ownership.
    pub fn device_id_for_range(&self, range: DeviceRange) -> Result<i32> {
        self.regions.single_device(range)
    }

    /// True while any vault ticket still has queued ops or in-flight CQEs.
    pub fn has_pending_vault_work(&self) -> bool {
        self.vault_work_pending()
    }

    /// Shared coordinator RDMA port budget attached to this engine, if any.
    pub fn port_budget(&self) -> Option<&Arc<PortBudget>> {
        self.port_budget.as_ref()
    }

    #[cfg(test)]
    pub(crate) fn set_owner_landing_verified_for_test(&mut self, verified: bool) {
        self.owner_landing_verified = verified;
    }

    pub fn is_terminal(&self) -> bool {
        !matches!(self.terminal, TerminalState::Active)
    }

    pub fn is_drain_quiescent(&self) -> bool {
        matches!(self.terminal, TerminalState::Quiescent { .. })
    }

    pub fn read_pacing(&self) -> ReadPacingConfig {
        self.read_pacing
    }

    /// Current shared-port pressure state observed for this engine's coordinator RDMA port.
    pub fn shared_port_state(&self) -> SharedPortState {
        self.port_pressure
            .as_ref()
            .map_or(SharedPortState::Dedicated, |pressure| pressure.state())
    }

    /// Effective RDMA_READ pacing after applying live shared-port pressure to `read_pacing()`.
    pub fn effective_read_pacing(&self) -> ReadPacingConfig {
        effective_read_pacing(self.read_pacing, self.shared_port_state())
    }

    /// True when an off-path shared-port pressure handle or monitor is attached.
    pub fn has_port_pressure_monitor(&self) -> bool {
        self.port_monitor.is_some()
    }

    /// Attaches an externally driven [`SharedPortPressure`] handle (used in deterministic tests).
    pub fn set_port_pressure(&mut self, pressure: Arc<SharedPortPressure>) {
        self.port_monitor = None;
        self.port_pressure = Some(pressure);
        self.publish_port_limits();
    }

    /// Attaches an RAII [`SharedPortMonitor`] whose background thread updates live read pacing
    /// and stops cleanly when the last engine on the port drops.
    pub fn attach_port_monitor(&mut self, monitor: Arc<SharedPortMonitor>) {
        self.port_pressure = Some(monitor.pressure());
        self.port_monitor = Some(monitor);
        self.publish_port_limits();
    }

    /// Joins this engine and its rank engines to the port's budget (#1518). From then on every
    /// read goes through the paced refill and takes a `Prefix` credit per op, a save takes one
    /// `Prefix` write credit per Spark rank, and a drain that proves nothing closes the port.
    /// The budget takes this engine's pacing as the port's limits, so a restore is paced as
    /// without it. Without this call nothing changes.
    ///
    /// Refused, with nothing attached, if a Spark rank's engine is on another RDMA device or
    /// port than the budget's, prefix transfers are queued, or vaults already own the attachment.
    pub fn attach_port_budget(&mut self, budget: Arc<PortBudget>) -> Result<()> {
        ensure!(self.vaults.is_none(), "cannot replace the port budget after vault reservation");
        ensure!(self.queued_read_ops_len() == 0 && self.queued_writes.is_empty(),
            "cannot replace the port budget with queued prefix transfers");
        for rank in &self.ranks {
            rank.engine
                .port_budget_fits(&budget)
                .with_context(|| format!("Spark rank {}", rank.rank))?;
        }
        for rank in &mut self.ranks {
            rank.engine.attach_port_budget(Arc::clone(&budget))?;
        }
        self.port_budget = Some(budget);
        self.publish_port_limits();
        Ok(())
    }

    /// Hands the budget this engine's idle pacing and its view of the port's pressure.
    fn publish_port_limits(&self) {
        let Some(budget) = &self.port_budget else {
            return;
        };
        budget.set_limits(Limits {
            read_bytes: self.read_pacing.max_inflight_read_bytes,
            ranks: self.read_pacing.max_concurrent_read_ranks,
            requests: usize::MAX,
            chunk_bytes: self.read_pacing.max_read_chunk_bytes,
        });
        if let Some(pressure) = &self.port_pressure {
            budget.watch(Arc::clone(pressure));
        }
    }

    /// Keeps the budget's waiter in step with the queued reads: one for the device that is
    /// being read into, or else the first with reads queued.
    fn announce_queued_reads(&mut self) {
        let Some(budget) = &self.port_budget else {
            return;
        };
        let queued = |d: &usize| self.queued_read_ops[*d].iter().any(|q| !q.is_empty());
        let device = self
            .active_read_dev_slot
            .filter(queued)
            .or_else(|| (0..self.read_device_ids.len()).find(queued))
            .map(|d| self.read_device_ids[d]);
        if self.port_waiting.as_ref().map(|waiting| waiting.0) != device {
            self.port_waiting = device.map(|device| (device, budget.waiting(Class::Prefix, device)));
        }
    }

    /// Posts every queued save that gets its write credit, a Spark rank's saves in their
    /// order. Never waits: what gets no credit stays queued and announced, and the next poll
    /// tries again. Saves are queued only with a port budget.
    fn pump_writes(&mut self) -> Result<usize> {
        let Some(budget) = self.port_budget.clone() else {
            return Ok(0);
        };
        let (mut posted, mut held, mut index) = (0usize, 0u64, 0usize);
        while index < self.queued_writes.len() {
            let queued = &self.queued_writes[index];
            let rank_bit = 1u64 << queued.rank_idx;
            let hold = if held & rank_bit != 0 {
                None
            } else {
                budget
                    .try_write(Class::Prefix, queued.device, queued.bytes)
                    .map(|credit| Box::new(credit) as TransferHold)
            };
            let Some(hold) = hold else {
                held |= rank_bit;
                index += 1;
                continue;
            };
            let queued = self.queued_writes.remove(index).expect("index is in the queue");
            match self.ranks[queued.rank_idx]
                .engine
                .submit(RemoteArenaOpcode::Write, queued.ops, Some(hold))
            {
                Ok(transfer_id) => {
                    self.stream_transfers[queued.stream_i].push_back(PendingTransfer {
                        issue_seq: queued.issue_seq,
                        rank_idx: queued.rank_idx,
                        transfer_id,
                    });
                    posted += 1;
                }
                Err(err) => {
                    let reason = format!(
                        "RemoteArena Write submit failed on Spark rank {}: {err}",
                        self.ranks[queued.rank_idx].rank
                    );
                    self.fail_all_ranks(reason.clone());
                    bail!("{reason}");
                }
            }
        }
        let queued = &self.queued_writes;
        self.write_waiting
            .retain(|waiting| queued.iter().any(|write| write.device == waiting.0));
        for write in queued {
            if !self.write_waiting.iter().any(|waiting| waiting.0 == write.device) {
                self.write_waiting
                    .push((write.device, budget.waiting_write(Class::Prefix, write.device)));
            }
        }
        Ok(posted)
    }

    /// Total RDMA_READ bytes currently outstanding across all Spark ranks (posted in SQs or
    /// queued in per-rank engine `pending_ops`).
    pub fn outstanding_read_bytes(&self) -> usize {
        self.ranks
            .iter()
            .fold(0usize, |acc, r| acc.saturating_add(r.engine.outstanding_read_bytes()))
    }

    /// Number of Spark ranks currently carrying at least one outstanding RDMA_READ.
    pub fn active_read_ranks(&self) -> usize {
        self.ranks
            .iter()
            .filter(|r| r.engine.outstanding_read_bytes() > 0)
            .count()
    }

    /// Number of RDMA_READ ops waiting in the paced refill queues across all Spark ranks.
    pub fn queued_read_ops_len(&self) -> usize {
        self.queued_read_count[0].saturating_add(self.queued_read_count[1])
    }

    /// Destination GPU `device_id` currently receiving in-flight RDMA_READ landings, if any.
    pub fn active_read_device_id(&self) -> Option<i32> {
        self.active_read_dev_slot
            .map(|slot| self.read_device_ids[slot])
    }

    /// Replaces the engine's RDMA_READ pacing policy, failing closed if any bound is zero.
    pub fn set_read_pacing(&mut self, config: ReadPacingConfig) -> Result<()> {
        ensure!(
            config.max_inflight_read_bytes > 0
                && config.max_concurrent_read_ranks > 0
                && config.max_read_chunk_bytes > 0,
            "ReadPacingConfig bounds must all be positive: {config:?}"
        );
        self.read_pacing = config;
        self.publish_port_limits();
        Ok(())
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn set_barrier_timeout(&mut self, timeout: Duration) {
        self.barrier_timeout = timeout.min(MAX_RELEASE_BARRIER_TIMEOUT);
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn rank_engine_mut(&mut self, rank_idx: usize) -> &mut RemoteArenaEngine<B> {
        &mut self.ranks[rank_idx].engine
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn rank_engine(&self, rank_idx: usize) -> &RemoteArenaEngine<B> {
        &self.ranks[rank_idx].engine
    }

    /// Passive owner inventory: Spark RAM lives on the Spark workers, so the coordinator owns
    /// zero local pinned prefix slabs here — only its small host tracking containers.
    pub fn allocation_receipts(
        &self,
        inventory: &mut crate::shared::memory::receipts::Inventory<'_>,
        name: &str,
    ) -> Result<()> {
        inventory.host(&format!("{name}.device_regions"), &self.device_regions)?;
        inventory.host(&format!("{name}.chunks"), &self.chunks)?;
        if let Some(vaults) = &self.vaults {
            vaults.receipts(inventory, name)?;
        }
        inventory.host(&format!("{name}.routed"), &self.routed)?;
        inventory.host(&format!("{name}.stripes"), &self.stripes)?;
        inventory.host(&format!("{name}.owners"), &self.owners)?;
        inventory.host(&format!("{name}.retained"), &self.retained)?;
        self.regions.allocation_receipts(inventory, &format!("{name}.regions"))?;
        Ok(())
    }

    /// Synchronizes all queued transfers on `stream` (alias for [`CopyEngine::release_barrier`]).
    pub fn synchronize(&mut self, stream: Stream) -> Result<()> {
        self.release_barrier(stream)
    }

    fn ensure_active(&self) -> Result<()> {
        match &self.terminal {
            TerminalState::Active => Ok(()),
            TerminalState::Quiescent { reason } | TerminalState::Unproven { reason } => {
                bail!("RemoteArenaCopyEngine is terminal: {reason}")
            }
        }
    }

    fn resolve_flat_offset(&self, host: HostRange) -> Result<u64> {
        let chunk = self
            .chunks
            .get(host.chunk as usize)
            .and_then(Option::as_ref)
            .context("RemoteArena host cache chunk released")?;
        ensure!(
            host.offset
                .checked_add(host.bytes)
                .is_some_and(|end| end <= chunk.bytes),
            "RemoteArena host range {}..{} outside chunk {} ({} B)",
            host.offset,
            host.offset.saturating_add(host.bytes),
            host.chunk,
            chunk.bytes
        );
        chunk
            .base_flat_offset
            .checked_add(host.offset as u64)
            .context("RemoteArena flat virtual offset overflow")
    }

    fn min_max_msg_bytes(&self) -> usize {
        self.ranks
            .iter()
            .map(|r| r.engine.backend().max_msg_sz() as usize)
            .min()
            .unwrap_or(0)
    }

    /// Validates the complete batch across `Regions` AND 2 MiB stripes before submitting any WR,
    /// then posts single-opcode per-rank transfers immediately (RFC I1).
    fn issue_many(
        &mut self,
        stream: Stream,
        copies: impl IntoIterator<Item = (HostRange, DeviceRange)>,
        d2h: bool,
    ) -> Result<()> {
        self.ensure_active()?;
        let num_ranks = self.ranks.len();
        let rank_arena_bytes = self.prefix_rank_bytes;
        let max_msg_bytes = self.min_max_msg_bytes();
        ensure!(max_msg_bytes > 0, "RemoteArena backend reported max_msg_sz == 0");

        self.routed.clear();
        if d2h {
            for ops in &mut self.per_rank_ops {
                ops.clear();
            }
            for devices in &mut self.per_rank_devices {
                devices.clear();
            }
        } else {
            for dev_ops in &mut self.per_dev_rank_read_ops {
                for ops in dev_ops {
                    ops.clear();
                }
            }
        }

        // Phase 1: complete upfront validation & dual-boundary splitting (device region + 2 MiB stripe).
        let mut any_copy = false;
        for (host, device) in copies {
            any_copy = true;
            ensure!(host.bytes == device.bytes, "copy length mismatch");
            let _ = self.resolve_flat_offset(host)?;
            if device.bytes == 0 {
                continue;
            }
            self.regions.route_indices(host, device, &mut self.routed)?;
        }
        if !any_copy || self.routed.is_empty() {
            return Ok(());
        }

        let effective_pacing = self.effective_read_pacing();
        let slice_max_bytes = if d2h {
            max_msg_bytes
        } else {
            max_msg_bytes.min(effective_pacing.max_read_chunk_bytes.max(1))
        };

        for &(reg_idx, host_piece, dev_piece) in &self.routed {
            let flat_offset = self.resolve_flat_offset(host_piece)?;
            let reg = self.device_regions[reg_idx];
            let dev_slot = self.region_dev_slots[reg_idx];
            let local_base_offset = (dev_piece.ptr as u64)
                .checked_sub(reg.buffer.ptr as u64)
                .context("routed device pointer precedes registered region base")?;
            let local_region = if d2h {
                reg.write_source_region
            } else {
                reg.read_landing_region
            };

            self.stripes.clear();
            split_striped_extent(
                flat_offset,
                dev_piece.bytes,
                num_ranks,
                rank_arena_bytes,
                slice_max_bytes,
                &mut self.stripes,
            )
            .map_err(|e| anyhow!("{e}"))?;

            for slice in &self.stripes {
                let bytes = u32::try_from(slice.bytes)
                    .context("RemoteArena RDMA slice length exceeds u32")?;
                let local_offset = local_base_offset
                    .checked_add(slice.offset_in_extent as u64)
                    .context("RemoteArena local_offset overflow")?;
                let rkey = self.ranks[slice.rank].rkey;
                let op = TransferOp {
                    local_region,
                    local_offset,
                    remote_offset: slice.remote_offset,
                    rkey,
                    bytes,
                };
                if d2h {
                    self.per_rank_ops[slice.rank].push(op);
                    if self.port_budget.is_some() {
                        self.per_rank_devices[slice.rank].push(reg.buffer.device_id);
                    }
                } else {
                    self.per_dev_rank_read_ops[dev_slot][slice.rank].push(op);
                }
            }
        }

        // Phase 2: submit per-rank single-opcode transfers immediately (RFC I1).
        // RDMA_WRITE (d2h) posts directly per rank; RDMA_READ (h2d) uses the zero-overhead fast
        // path when targeting one destination GPU (matching any active GPU) and combined read
        // bytes and active ranks fit within `read_pacing`, otherwise feeds the completion-driven
        // per-GPU read pacer immediately.
        let next_seq = self.issue_seq + 1;
        let stream_i = stream_index(stream);

        if d2h && self.port_budget.is_none() {
            for rank_idx in 0..num_ranks {
                if self.per_rank_ops[rank_idx].is_empty() {
                    continue;
                }
                let ops = std::mem::take(&mut self.per_rank_ops[rank_idx]);
                match self.ranks[rank_idx]
                    .engine
                    .submit(RemoteArenaOpcode::Write, ops, None)
                {
                    Ok(transfer_id) => {
                        self.stream_transfers[stream_i].push_back(PendingTransfer {
                            issue_seq: next_seq,
                            rank_idx,
                            transfer_id,
                        });
                    }
                    Err(err) => {
                        let reason = format!(
                            "RemoteArena Write submit failed on Spark rank {}: {err}",
                            self.ranks[rank_idx].rank
                        );
                        self.fail_all_ranks(reason.clone());
                        bail!("{reason}");
                    }
                }
            }
        } else if d2h {
            // With a port budget a rank's ops go out per card, each on that card's credit.
            for rank_idx in 0..num_ranks {
                let (ops, devices) = (&self.per_rank_ops[rank_idx], &self.per_rank_devices[rank_idx]);
                let mut cards = Vec::new();
                for &device in devices {
                    if cards.contains(&device) {
                        continue;
                    }
                    cards.push(device);
                    let ops: Vec<_> = ops.iter().zip(devices).filter(|op| *op.1 == device).map(|op| *op.0).collect();
                    self.queued_writes.push_back(QueuedWrite {
                        stream_i,
                        issue_seq: next_seq,
                        rank_idx,
                        device,
                        bytes: ops.iter().map(|op| op.bytes as usize).sum(),
                        ops,
                    });
                }
            }
            self.pump_writes()?;
        } else {
            let num_dev_slots = self.read_device_ids.len();
            let mut single_dev_slot: Option<usize> = None;
            let mut multi_dev = false;
            for d in 0..num_dev_slots {
                if self.per_dev_rank_read_ops[d].iter().any(|v| !v.is_empty()) {
                    if single_dev_slot.is_none() {
                        single_dev_slot = Some(d);
                    } else {
                        multi_dev = true;
                        break;
                    }
                }
            }

            let effective_pacing = self.effective_read_pacing();
            // With a port budget every read takes its credit in the paced refill.
            let direct_dev_slot = if !multi_dev
                && self.port_budget.is_none()
                && self.queued_read_count[0] == 0
                && self.queued_read_count[1] == 0
            {
                single_dev_slot.filter(|&d| {
                    let existing_inflight = self.outstanding_read_bytes();
                    let dev_compatible =
                        existing_inflight == 0 || self.active_read_dev_slot == Some(d);
                    if !dev_compatible {
                        return false;
                    }
                    let mut total_bytes = 0usize;
                    let mut union_ranks = 0usize;
                    for rank_idx in 0..num_ranks {
                        let existing = self.ranks[rank_idx].engine.outstanding_read_bytes();
                        let added: usize = self.per_dev_rank_read_ops[d][rank_idx]
                            .iter()
                            .fold(0usize, |acc, op| acc.saturating_add(op.bytes as usize));
                        total_bytes = total_bytes
                            .saturating_add(existing)
                            .saturating_add(added);
                        if existing > 0 || added > 0 {
                            union_ranks += 1;
                        }
                    }
                    total_bytes <= effective_pacing.max_inflight_read_bytes
                        && union_ranks <= effective_pacing.max_concurrent_read_ranks
                })
            } else {
                None
            };

            if let Some(d) = direct_dev_slot {
                self.active_read_dev_slot = Some(d);
                for rank_idx in 0..num_ranks {
                    if self.per_dev_rank_read_ops[d][rank_idx].is_empty() {
                        continue;
                    }
                    let ops = std::mem::take(&mut self.per_dev_rank_read_ops[d][rank_idx]);
                    match self.ranks[rank_idx]
                        .engine
                        .submit(RemoteArenaOpcode::Read, ops, None)
                    {
                        Ok(transfer_id) => {
                            self.stream_transfers[stream_i].push_back(PendingTransfer {
                                issue_seq: next_seq,
                                rank_idx,
                                transfer_id,
                            });
                        }
                        Err(err) => {
                            let reason = format!(
                                "RemoteArena Read submit failed on Spark rank {}: {err}",
                                self.ranks[rank_idx].rank
                            );
                            self.fail_all_ranks(reason.clone());
                            bail!("{reason}");
                        }
                    }
                }
            } else {
                for d in 0..num_dev_slots {
                    for rank_idx in 0..num_ranks {
                        if self.per_dev_rank_read_ops[d][rank_idx].is_empty() {
                            continue;
                        }
                        let queue = &mut self.queued_read_ops[d][rank_idx];
                        let count = self.per_dev_rank_read_ops[d][rank_idx].len();
                        queue.reserve(count);
                        for op in self.per_dev_rank_read_ops[d][rank_idx].drain(..) {
                            queue.push_back(QueuedReadOp {
                                stream_i,
                                issue_seq: next_seq,
                                op,
                            });
                        }
                        self.queued_read_count[stream_i] =
                            self.queued_read_count[stream_i].saturating_add(count);
                    }
                }
                self.pump_paced_reads()?;
            }
        }

        self.issue_seq = next_seq;
        self.stream_last_seq[stream_i] = next_seq;
        self.submissions += 1;
        Ok(())
    }

    fn dev_slot_min_queued_seq(&self, dev_slot: usize) -> Option<u64> {
        self.queued_read_ops[dev_slot]
            .iter()
            .filter_map(|q| q.front().map(|op| op.issue_seq))
            .min()
    }

    /// Completion-driven RDMA_READ refill pump: serializes destination GPUs (one `device_id`
    /// receiving GPUDirect P2P writes at a time) and keeps up to
    /// `read_pacing.max_concurrent_read_ranks` Spark ranks balanced within
    /// `read_pacing.max_inflight_read_bytes` by always feeding the least-loaded eligible rank
    /// first, advancing `read_rank_cursor` as idle ranks activate.
    fn pump_paced_reads(&mut self) -> Result<usize> {
        let num_ranks = self.ranks.len();
        if self.queued_read_count[0] == 0 && self.queued_read_count[1] == 0 {
            if self.outstanding_read_bytes() == 0 {
                self.active_read_dev_slot = None;
            }
            self.port_waiting = None;
            return Ok(0);
        }
        self.announce_queued_reads();
        let effective_pacing = self.effective_read_pacing();
        let max_bytes = effective_pacing.max_inflight_read_bytes.max(1);
        let max_ranks = effective_pacing
            .max_concurrent_read_ranks
            .max(1)
            .min(num_ranks);
        let mut total_posted_ops = 0usize;
        // Spark ranks the port's budget gave nothing in this refill.
        let mut denied = 0u64;

        loop {
            let mut total_inflight = 0usize;
            for r in 0..num_ranks {
                total_inflight =
                    total_inflight.saturating_add(self.ranks[r].engine.outstanding_read_bytes());
            }

            let cur_dev_slot = if total_inflight > 0 {
                let Some(d) = self.active_read_dev_slot else {
                    break;
                };
                if self.dev_slot_min_queued_seq(d).is_none() {
                    // Wait for the current GPU's remaining in-flight READs to drain before
                    // activating another destination GPU.
                    break;
                }
                d
            } else {
                // Wire is completely idle for READs: pick the queued destination GPU with the
                // earliest `issue_seq`, preferring the current `active_read_dev_slot` on ties so
                // one GPU finishes cleanly before switching.
                let mut best: Option<(usize, u64, bool)> = None;
                for d in 0..self.read_device_ids.len() {
                    let Some(min_seq) = self.dev_slot_min_queued_seq(d) else {
                        continue;
                    };
                    let is_cur = self.active_read_dev_slot == Some(d);
                    let better = match best {
                        None => true,
                        Some((_, best_seq, best_is_cur)) => {
                            min_seq < best_seq || (min_seq == best_seq && is_cur && !best_is_cur)
                        }
                    };
                    if better {
                        best = Some((d, min_seq, is_cur));
                    }
                }
                let Some((d, _, _)) = best else {
                    self.active_read_dev_slot = None;
                    break;
                };
                self.active_read_dev_slot = Some(d);
                d
            };

            let mut active_ranks = 0usize;
            let mut active_with_work = 0usize;
            let mut idle_with_work = 0usize;
            let mut draining_only_bytes = 0usize;

            for r in 0..num_ranks {
                let rb = self.ranks[r].engine.outstanding_read_bytes();
                let has_work = !self.queued_read_ops[cur_dev_slot][r].is_empty();
                if rb > 0 {
                    active_ranks += 1;
                    if has_work {
                        active_with_work += 1;
                    } else {
                        draining_only_bytes = draining_only_bytes.saturating_add(rb);
                    }
                } else if has_work {
                    idle_with_work += 1;
                }
            }

            if active_ranks > max_ranks {
                // Pacing tightened mid-restore (shared-port contention detected while more than
                // `max_ranks` ranks were already in flight): let excess active ranks drain down
                // to `<= max_ranks` before issuing additional refills.
                break;
            }

            let idle_slots = max_ranks.saturating_sub(active_ranks);
            let effective_eligible = active_with_work + idle_slots.min(idle_with_work);
            if effective_eligible == 0 {
                break;
            }

            let remaining_bytes = max_bytes.saturating_sub(total_inflight);
            let mut chosen: Option<(usize, usize, bool)> = None;
            for step in 0..num_ranks {
                let r = (self.read_rank_cursor + step) % num_ranks;
                let Some(front) = self.queued_read_ops[cur_dev_slot][r].front() else {
                    continue;
                };
                if denied & (1u64 << r) != 0 {
                    continue;
                }
                let rb = self.ranks[r].engine.outstanding_read_bytes();
                let was_idle = rb == 0;
                if was_idle && active_ranks >= max_ranks {
                    continue;
                }
                let front_bytes = front.op.bytes as usize;
                // Allow a single op exceeding `max_bytes` strictly alone when nothing is in flight.
                if total_inflight > 0 && front_bytes > remaining_bytes {
                    continue;
                }
                if chosen.is_none_or(|(_, best_rb, _)| rb < best_rb) {
                    chosen = Some((r, rb, was_idle));
                }
            }

            let Some((rank_idx, rank_bytes, was_idle)) = chosen else {
                break;
            };

            let first = *self.queued_read_ops[cur_dev_slot][rank_idx].front().unwrap();
            let target_stream_i = first.stream_i;
            let target_issue_seq = first.issue_seq;
            let first_bytes = first.op.bytes as usize;

            let oversized_alone = total_inflight == 0 && first_bytes > remaining_bytes;
            let turn_budget = if oversized_alone {
                first_bytes
            } else {
                let shareable_bytes = max_bytes.saturating_sub(draining_only_bytes);
                let fair_target = shareable_bytes / effective_eligible;
                if rank_bytes < fair_target {
                    (fair_target - rank_bytes)
                        .max(first_bytes)
                        .min(remaining_bytes)
                } else {
                    remaining_bytes
                        .div_ceil(effective_eligible)
                        .max(first_bytes)
                        .min(remaining_bytes)
                }
            };

            let mut batch = Vec::with_capacity(REMOTE_ARENA_MAX_CHAIN);
            let mut batch_bytes = 0usize;
            let mut credits = Vec::new();
            let spark_rank = self.ranks[rank_idx].rank as u8;
            let device = self.read_device_ids[cur_dev_slot];
            while batch.len() < REMOTE_ARENA_MAX_CHAIN {
                let Some(next) = self.queued_read_ops[cur_dev_slot][rank_idx].front() else {
                    break;
                };
                if next.stream_i != target_stream_i || next.issue_seq != target_issue_seq {
                    break;
                }
                let op_bytes = next.op.bytes as usize;
                if !batch.is_empty() && batch_bytes.saturating_add(op_bytes) > turn_budget {
                    break;
                }
                if let Some(budget) = &self.port_budget {
                    // No credit: the op stays queued and is tried again at the next refill.
                    match budget.try_read(Class::Prefix, spark_rank, device, op_bytes as u32) {
                        Some(credit) => credits.push(credit),
                        None => break,
                    }
                }
                let popped = self.queued_read_ops[cur_dev_slot][rank_idx]
                    .pop_front()
                    .unwrap();
                self.queued_read_count[target_stream_i] =
                    self.queued_read_count[target_stream_i].saturating_sub(1);
                batch_bytes = batch_bytes.saturating_add(op_bytes);
                batch.push(popped.op);
                if oversized_alone {
                    break;
                }
            }

            let batch_len = batch.len();
            if batch_len == 0 {
                // The port's budget gave this Spark nothing, which can be the Spark's own doing
                // (the port's Spark limit): the others are still tried, and the next poll
                // tries this one again.
                denied |= 1u64 << rank_idx;
                continue;
            }
            let hold = self.port_budget.is_some().then(|| Box::new(credits) as TransferHold);
            match self.ranks[rank_idx]
                .engine
                .submit(RemoteArenaOpcode::Read, batch, hold)
            {
                Ok(transfer_id) => {
                    self.stream_transfers[target_stream_i].push_back(PendingTransfer {
                        issue_seq: target_issue_seq,
                        rank_idx,
                        transfer_id,
                    });
                    if was_idle {
                        self.read_rank_cursor = (rank_idx + 1) % num_ranks;
                    }
                    total_posted_ops += batch_len;
                }
                Err(err) => {
                    let reason = format!(
                        "RemoteArena Read submit failed on Spark rank {}: {err}",
                        self.ranks[rank_idx].rank
                    );
                    self.fail_all_ranks(reason.clone());
                    bail!("{reason}");
                }
            }
        }

        self.announce_queued_reads();
        Ok(total_posted_ops)
    }

    /// Polls every Spark rank that has in-flight WRs or queued ops, pruning completed transfers
    /// on both logical streams, refilling any paced READ queues, and cascading `#408` drain on
    /// any rank error (RFC I1, I2). Returns `true` when any CQE retired or paced op was posted.
    fn poll_all_ranks(&mut self) -> Result<bool> {
        self.ensure_active()?;
        let mut made_progress = false;
        for rank_idx in 0..self.ranks.len() {
            let engine = &mut self.ranks[rank_idx].engine;
            if engine.in_flight_wrs() == 0 && engine.pending_ops_len() == 0 {
                continue;
            }
            match engine.poll_once() {
                Ok(retired) => {
                    if retired > 0 {
                        made_progress = true;
                    }
                }
                Err(err) => {
                    let reason = format!(
                        "RemoteArena CQ poll failed on Spark rank {}: {err}",
                        self.ranks[rank_idx].rank
                    );
                    self.fail_all_ranks(reason.clone());
                    bail!("{reason}");
                }
            }
        }

        for stream_i in 0..2 {
            let mut idx = 0;
            while idx < self.stream_transfers[stream_i].len() {
                let entry = self.stream_transfers[stream_i][idx];
                match self.ranks[entry.rank_idx]
                    .engine
                    .completed_polled(entry.transfer_id)
                {
                    Ok(true) => {
                        self.stream_transfers[stream_i].remove(idx);
                        made_progress = true;
                    }
                    Ok(false) => {
                        idx += 1;
                    }
                    Err(err) => {
                        let reason = format!(
                            "RemoteArena completion check failed on Spark rank {}: {err}",
                            self.ranks[entry.rank_idx].rank
                        );
                        self.fail_all_ranks(reason.clone());
                        bail!("{reason}");
                    }
                }
            }
        }

        if self.vaults.is_some() {
            match self.progress_vaults() {
                Ok(progress) => made_progress |= progress,
                Err(err) => {
                    self.fail_all_ranks(format!("KV vault progress failed: {err}"));
                    return Err(err);
                }
            }
        }

        if !self.queued_writes.is_empty() && self.pump_writes()? > 0 {
            made_progress = true;
        }
        if self.queued_read_count[0] > 0 || self.queued_read_count[1] > 0 {
            if self.pump_paced_reads()? > 0 {
                made_progress = true;
            }
        } else if self.outstanding_read_bytes() == 0 {
            self.active_read_dev_slot = None;
        }

        Ok(made_progress)
    }

    /// Cascades `#408` terminal drain across EVERY Spark rank and records whether DMA quiescence
    /// was proven on every rank (`true`) or remained unproven on any rank (`false`).
    pub fn fail_all_ranks(&mut self, reason: impl Into<String>) -> bool {
        let reason = reason.into();
        match &self.terminal {
            TerminalState::Quiescent { .. } => return true,
            TerminalState::Unproven { .. } => return false,
            TerminalState::Active => {}
        }
        self.stream_transfers[0].clear();
        self.stream_transfers[1].clear();
        for dev_qs in &mut self.queued_read_ops {
            for q in dev_qs {
                q.clear();
            }
        }
        self.queued_read_count = [0; 2];
        self.active_read_dev_slot = None;
        self.port_waiting = None;
        self.queued_writes.clear();
        self.write_waiting.clear();
        let mut all_quiescent = true;
        for rank in &mut self.ranks {
            let _ = rank.engine.fail_and_drain(reason.clone());
            if !rank.engine.is_drain_quiescent() {
                all_quiescent = false;
            }
        }
        if let Some(vaults) = &mut self.vaults {
            vaults.drained(&self.ranks);
        }
        self.terminal = if all_quiescent {
            TerminalState::Quiescent { reason }
        } else {
            TerminalState::Unproven { reason }
        };
        all_quiescent
    }

    fn encode_event(stream: Stream, up_to_seq: u64) -> Result<Event> {
        ensure!(
            up_to_seq <= (u64::MAX >> 2),
            "RemoteArena event sequence overflow"
        );
        let stream_bit = (stream_index(stream) as u64) << 1;
        Ok(Event((up_to_seq << 2) | stream_bit | 1))
    }

    fn lookup_event(&self, event: Event) -> Result<RecordedEvent> {
        ensure!(
            event.0 != 0 && (event.0 & 1) == 1,
            "invalid RemoteArena event {}",
            event.0
        );
        let stream = if ((event.0 >> 1) & 1) == 0 {
            Stream::Store
        } else {
            Stream::Restore
        };
        let up_to_seq = event.0 >> 2;
        ensure!(
            up_to_seq <= self.stream_last_seq[stream_index(stream)],
            "unknown RemoteArena event {}",
            event.0
        );
        Ok(RecordedEvent { stream, up_to_seq })
    }

    fn event_done(&self, recorded: RecordedEvent) -> bool {
        let stream_i = stream_index(recorded.stream);
        if self.stream_transfers[stream_i]
            .iter()
            .any(|t| t.issue_seq <= recorded.up_to_seq)
            || self
                .queued_writes
                .iter()
                .any(|write| write.stream_i == stream_i && write.issue_seq <= recorded.up_to_seq)
        {
            return false;
        }
        if self.queued_read_count[stream_i] == 0 {
            return true;
        }
        !self.queued_read_ops.iter().any(|dev_qs| {
            dev_qs.iter().any(|q| {
                q.iter()
                    .any(|op| op.stream_i == stream_i && op.issue_seq <= recorded.up_to_seq)
            })
        })
    }
}

impl<B: RemoteArenaBackend> PinnedMemory for RemoteArenaCopyEngine<'_, B> {
    fn allocate_chunk(&mut self, bytes: usize) -> Result<HostChunk> {
        self.ensure_active()?;
        ensure!(bytes > 0, "RemoteArena chunk size must be positive");
        let id = u32::try_from(self.chunks.len()).context("too many RemoteArena chunks")?;
        let base_flat_offset = self.next_flat_offset;
        let end_flat = base_flat_offset
            .checked_add(bytes as u64)
            .context("RemoteArena virtual chunk end overflow")?;
        let cluster_bytes = self.prefix_cluster_bytes()?;
        ensure!(
            end_flat <= cluster_bytes,
            "RemoteArena Spark prefix capacity exhausted: chunk [{base_flat_offset}, {end_flat}) exceeds {cluster_bytes} B"
        );
        // Verify every 2 MiB stripe in this chunk lands within its owning rank's arena.
        let mut check = Vec::new();
        split_striped_extent(
            base_flat_offset,
            bytes,
            self.ranks.len(),
            self.prefix_rank_bytes,
            self.min_max_msg_bytes().max(1),
            &mut check,
        )
        .map_err(|e| anyhow!("{e}"))?;
        self.next_flat_offset = end_flat;
        self.chunks.push(Some(VirtualChunk {
            base_flat_offset,
            bytes,
        }));
        Ok(HostChunk { id, bytes })
    }

    fn release_chunk(&mut self, chunk: HostChunk) -> Result<()> {
        self.release_barrier(Stream::Store)?;
        self.release_barrier(Stream::Restore)?;
        let slot = self
            .chunks
            .get_mut(chunk.id as usize)
            .context("unknown RemoteArena host chunk")?;
        ensure!(
            slot.take().is_some(),
            "RemoteArena host chunk {} already released",
            chunk.id
        );
        Ok(())
    }
}

impl<B: RemoteArenaBackend> CopyEngine for RemoteArenaCopyEngine<'_, B> {
    fn check_registered(&self, ranges: &[DeviceRange]) -> Result<()> {
        ranges.iter().try_for_each(|&range| self.regions.check(range))
    }

    fn d2h(&mut self, stream: Stream, src: DeviceRange, dst: HostRange) -> Result<()> {
        self.issue_many(stream, std::iter::once((dst, src)), true)
    }

    fn h2d(&mut self, stream: Stream, src: HostRange, dst: DeviceRange) -> Result<()> {
        self.issue_many(stream, std::iter::once((src, dst)), false)
    }

    fn d2h_many(&mut self, stream: Stream, copies: &[(DeviceRange, HostRange)]) -> Result<()> {
        self.issue_many(
            stream,
            copies.iter().map(|&(device, host)| (host, device)),
            true,
        )
    }

    fn h2d_many(&mut self, stream: Stream, copies: &[(HostRange, DeviceRange)]) -> Result<()> {
        self.issue_many(stream, copies.iter().copied(), false)
    }

    fn submission_count(&self) -> u64 {
        self.submissions
    }

    fn has_vault(&self) -> bool {
        self.has_vault()
    }

    fn retain_zero_byte_host_cache(&self) -> bool {
        self.has_vault() || self.exclusive_kv_tier_enabled
    }

    fn record(&mut self, stream: Stream) -> Result<Event> {
        self.ensure_active()?;
        let up_to_seq = self.stream_last_seq[stream_index(stream)];
        Self::encode_event(stream, up_to_seq)
    }

    fn completed(&mut self, event: Event) -> Result<bool> {
        let recorded = self.lookup_event(event)?;
        let _ = self.poll_all_ranks()?;
        Ok(self.event_done(recorded))
    }

    fn wait(&mut self, event: Event, budget_ns: u64) -> Result<bool> {
        let recorded = self.lookup_event(event)?;
        let start_ns = self.now_ns();
        let deadline = start_ns.saturating_add(budget_ns);
        let mut last_progress_ns = start_ns;
        loop {
            let made_progress = self.poll_all_ranks()?;
            if self.event_done(recorded) {
                return Ok(true);
            }
            let now = self.now_ns();
            let remaining = deadline.saturating_sub(now);
            if remaining == 0 {
                return Ok(false);
            }
            if made_progress {
                last_progress_ns = now;
                continue;
            }
            if now.saturating_sub(last_progress_ns) < WAIT_ACTIVE_SPIN_NS || remaining <= 50_000 {
                std::hint::spin_loop();
            } else {
                std::thread::sleep(Duration::from_nanos(remaining.min(20_000)));
            }
        }
    }

    fn release_barrier(&mut self, stream: Stream) -> Result<()> {
        match &self.terminal {
            TerminalState::Quiescent { .. } => return Ok(()),
            TerminalState::Unproven { reason } => {
                bail!("RemoteArena DMA quiescence unproven; storage must remain held ({reason})")
            }
            TerminalState::Active => {}
        }
        let stream_i = stream_index(stream);
        let bounded_timeout = self.barrier_timeout.min(MAX_RELEASE_BARRIER_TIMEOUT);
        let started = Instant::now();
        let mut spins = 0u32;
        loop {
            match self.poll_all_ranks() {
                Ok(made_progress) => {
                    if made_progress {
                        spins = 0;
                    }
                }
                Err(err) => {
                    return match &self.terminal {
                        TerminalState::Quiescent { .. } => Ok(()),
                        TerminalState::Unproven { .. } | TerminalState::Active => Err(err),
                    };
                }
            }
            if self.stream_transfers[stream_i].is_empty()
                && self.queued_read_count[stream_i] == 0
                && !self.queued_writes.iter().any(|write| write.stream_i == stream_i)
            {
                return Ok(());
            }
            let remaining = bounded_timeout.saturating_sub(started.elapsed());
            if remaining.is_zero() {
                let reason = format!(
                    "RemoteArena release_barrier timed out after {} ms on {stream:?}",
                    bounded_timeout.as_millis()
                );
                if self.fail_all_ranks(reason.clone()) {
                    return Ok(());
                }
                bail!("{reason}; DMA quiescence unproven");
            }
            spins = spins.saturating_add(1);
            if spins < 64 || remaining <= Duration::from_micros(50) {
                std::hint::spin_loop();
            } else {
                std::thread::sleep(remaining.min(Duration::from_micros(100)));
            }
        }
    }

    fn now_ns(&self) -> u64 {
        self.started.elapsed().as_nanos().min(u64::MAX as u128) as u64
    }
}

impl<B: RemoteArenaBackend> Drop for RemoteArenaCopyEngine<'_, B> {
    fn drop(&mut self) {
        let quiescent = match &self.terminal {
            TerminalState::Active if self.vault_work_pending() => {
                self.fail_all_ranks("RemoteArenaCopyEngine dropped with outstanding vault work")
            }
            TerminalState::Active => {
                let store_ok = self.release_barrier(Stream::Store).is_ok();
                let restore_ok = self.release_barrier(Stream::Restore).is_ok();
                if store_ok && restore_ok && matches!(self.terminal, TerminalState::Active) {
                    true
                } else {
                    self.fail_all_ranks("RemoteArenaCopyEngine dropped with incomplete DMA")
                }
            }
            TerminalState::Quiescent { .. } => true,
            TerminalState::Unproven { .. } => false,
        };
        // Release the shared monitor before tearing down QPs/MRs (no DMA dependency).
        drop(self.port_monitor.take());
        if !quiescent {
            std::mem::forget(std::mem::take(&mut self.owners));
            std::mem::forget(std::mem::take(&mut self.retained));
            if let Some(cleanup) = self.mr_cleanup.take() {
                std::mem::forget(cleanup);
            }
            if let Some(guard) = self.context_guard.take() {
                std::mem::forget(guard);
            }
            if let Some(guard) = self.telemetry_guard.take() {
                std::mem::forget(guard);
            }
            tracing::error!(
                "RemoteArenaCopyEngine DMA quiescence unproven on drop; retaining device owners and MRs"
            );
            return;
        }
        // Destroy every QP set BEFORE deregistering device MRs or releasing device allocations.
        let mut destroy_failed = false;
        for rank in &mut self.ranks {
            if let Err(err) = rank.engine.backend_mut().destroy_set() {
                destroy_failed = true;
                tracing::error!(rank = rank.rank, %err, "destroying RemoteArena QP set on drop");
            }
        }
        if destroy_failed {
            #[cfg(feature = "dev-gather1519")]
            if let Some(vaults) = self.vaults.as_mut() {
                vaults.quarantine_gather();
            }
            std::mem::forget(std::mem::take(&mut self.owners));
            std::mem::forget(std::mem::take(&mut self.retained));
            if let Some(cleanup) = self.mr_cleanup.take() {
                std::mem::forget(cleanup);
            }
            if let Some(guard) = self.context_guard.take() {
                std::mem::forget(guard);
            }
            if let Some(guard) = self.telemetry_guard.take() {
                std::mem::forget(guard);
            }
            return;
        }
        if let Some(cleanup) = self.mr_cleanup.take() {
            for region in cleanup.region_ids {
                // SAFETY: `cleanup.ctx` outlives this engine and every QP set is drained & destroyed.
                if let Err(err) = unsafe { cleanup.library.remote_arena_deregister(cleanup.ctx, region) } {
                    tracing::error!(region, %err, "deregistering RemoteArena device MR on drop");
                }
            }
        }
        // Drop `ranks` (dropping their `Arc<NativeArenaContext>`) BEFORE dropping `context_guard`.
        self.ranks.clear();
        drop(self.telemetry_guard.take());
        drop(self.context_guard.take());
    }
}

fn stream_index(stream: Stream) -> usize {
    match stream {
        Stream::Store => 0,
        Stream::Restore => 1,
    }
}

#[cfg(any(test, feature = "test-support"))]
#[allow(dead_code)]
pub mod tests {
    use super::*;
    use crate::shared::memory::device::Allocation;
    #[cfg(test)]
    use crate::shared::memory::device::Device;
    #[cfg(test)]
    use cuteafd_hostcache::cache::{
        DevicePage, DeviceSnapshot, EvictDecision, HostCache, RestoreOutcome, RestoreTarget,
        StoreOutcome,
    };
    #[cfg(test)]
    use cuteafd_hostcache::config::Config;
    #[cfg(test)]
    use cuteafd_hostcache::pool::Layout;
    #[cfg(test)]
    use cuteafd_hostcache::snapshot::{DevicePageId, SnapshotMeta};
    #[cfg(test)]
    use cuteafd_hostcache::{SnapshotKind, PAGE_BANKS};
    use cuteafd_transport::remote_arena::{
        EngineConfig, FailureSink, MockLocalMemory, MockRemoteArenaBackend,
    };
    #[cfg(test)]
    use cuteafd_transport::remote_arena::MockFault;
    use std::sync::{Arc, Mutex};

    fn test_sink(log: Arc<Mutex<Vec<String>>>) -> FailureSink {
        Arc::new(move |reason: &str| {
            log.lock().unwrap().push(reason.to_string());
        })
    }

    pub(super) fn make_mock_cluster<'a>(
        num_ranks: usize,
        rank_arena_bytes: usize,
        region_specs: &[(u64, usize, i32, bool)],
        owners: Vec<Rc<Allocation<'a>>>,
        max_inflight_write_bytes: Option<usize>,
    ) -> Result<(
        RemoteArenaCopyEngine<'a, MockRemoteArenaBackend>,
        MockLocalMemory,
        Arc<Mutex<Vec<String>>>,
    )> {
        make_mock_cluster_with_retained(
            num_ranks,
            rank_arena_bytes,
            region_specs,
            owners,
            Vec::new(),
            max_inflight_write_bytes,
        )
    }

    pub fn make_mock_cluster_with_retained<'a>(
        num_ranks: usize,
        rank_arena_bytes: usize,
        region_specs: &[(u64, usize, i32, bool)],
        owners: Vec<Rc<Allocation<'a>>>,
        retained: Vec<Rc<dyn SnapshotOwner + 'a>>,
        max_inflight_write_bytes: Option<usize>,
    ) -> Result<(
        RemoteArenaCopyEngine<'a, MockRemoteArenaBackend>,
        MockLocalMemory,
        Arc<Mutex<Vec<String>>>,
    )> {
        let shared = MockLocalMemory::new();
        let mut device_regions = Vec::with_capacity(region_specs.len());
        let mut next_region_id = 0u32;
        for &(base, bytes, device_id, use_ro1) in region_specs {
            let read_id = next_region_id;
            next_region_id += 1;
            shared.insert_region(read_id, bytes);
            let write_id = if use_ro1 {
                let ro1_id = next_region_id;
                next_region_id += 1;
                shared.insert_ro1_alias(ro1_id, read_id);
                ro1_id
            } else {
                read_id
            };
            device_regions.push(RegisteredDeviceRegion {
                buffer: CuteafdDeviceBuffer {
                    ptr: base as *mut c_void,
                    bytes,
                    device_id,
                    flags: 0,
                },
                read_landing_region: read_id,
                write_source_region: write_id,
            });
        }
        let failures = Arc::new(Mutex::new(Vec::new()));
        let mut ranks = Vec::with_capacity(num_ranks);
        for rank in 0..num_ranks {
            let rkey = 0x7000 + rank as u32;
            let backend = MockRemoteArenaBackend::with_shared_local(
                4,
                256,
                shared.clone(),
                rank_arena_bytes,
                rkey,
            );
            let engine = RemoteArenaEngine::with_failure_sink(
                backend,
                EngineConfig {
                    drain_timeout: Duration::from_millis(10),
                    max_inflight_write_bytes,
                },
                test_sink(Arc::clone(&failures)),
            )?;
            ranks.push(RemoteRankEndpoint {
                rank,
                engine,
                rkey,
                arena_bytes: rank_arena_bytes as u64,
            });
        }
        let copy = RemoteArenaCopyEngine::from_registered(device_regions, owners, retained, ranks)?;
        Ok((copy, shared, failures))
    }

    #[cfg(test)]
    #[test]
    fn rejects_unaligned_and_sub_page_device_buffers_fail_closed() -> Result<()> {
        let shared = MockLocalMemory::new();
        shared.insert_region(0, 4096);
        let mk_rank = || {
            let backend = MockRemoteArenaBackend::with_shared_local(
                2,
                16,
                shared.clone(),
                REMOTE_ARENA_STRIPE_BYTES,
                1,
            );
            let engine = RemoteArenaEngine::with_failure_sink(
                backend,
                EngineConfig::default(),
                test_sink(Arc::new(Mutex::new(Vec::new()))),
            )
            .unwrap();
            vec![RemoteRankEndpoint {
                rank: 0,
                engine,
                rkey: 1,
                arena_bytes: REMOTE_ARENA_STRIPE_BYTES as u64,
            }]
        };
        // 256 B scratch (sub-page length) MUST fail closed.
        let sub_page = vec![RegisteredDeviceRegion {
            buffer: CuteafdDeviceBuffer {
                ptr: 0x10_0000 as *mut c_void,
                bytes: 256,
                device_id: 0,
                flags: 0,
            },
            read_landing_region: 0,
            write_source_region: 0,
        }];
        assert!(RemoteArenaCopyEngine::from_registered(sub_page, vec![], vec![], mk_rank()).is_err());

        // Sub-page base pointer MUST fail closed.
        let unaligned_ptr = vec![RegisteredDeviceRegion {
            buffer: CuteafdDeviceBuffer {
                ptr: 0x10_0100 as *mut c_void,
                bytes: 4096,
                device_id: 0,
                flags: 0,
            },
            read_landing_region: 0,
            write_source_region: 0,
        }];
        assert!(
            RemoteArenaCopyEngine::from_registered(unaligned_ptr, vec![], vec![], mk_rank()).is_err()
        );

        // V4.1 BackboneMark raw size (2,720,064 % 4096 = 320) MUST fail closed unless padded.
        let unaligned_mark = vec![RegisteredDeviceRegion {
            buffer: CuteafdDeviceBuffer {
                ptr: 0x20_0000 as *mut c_void,
                bytes: 2_720_064,
                device_id: 0,
                flags: 0,
            },
            read_landing_region: 0,
            write_source_region: 0,
        }];
        assert!(
            RemoteArenaCopyEngine::from_registered(unaligned_mark, vec![], vec![], mk_rank()).is_err()
        );
        Ok(())
    }

    #[cfg(test)]
    #[test]
    fn real_remote_arena_engine_roundtrips_dual_gpu_cross_stripe_with_ro1_write_and_ro0_read()
        -> Result<()>
    {
        // Two GPUs: GPU0 [0x1000_0000, +3 MiB), GPU1 [0x2000_0000, +3 MiB), both with RO=1 write source
        // and RO=0 read landing, striped across 6 Spark ranks x 4 MiB = 24 MiB cluster, paced at 1 MiB.
        let gpu0_base = 0x1000_0000u64;
        let gpu1_base = 0x2000_0000u64;
        let gpu_bytes = 3 * 1024 * 1024;
        let (copy, shared, failures) = make_mock_cluster(
            6,
            4 << 20,
            &[
                (gpu0_base, gpu_bytes, 0, true),
                (gpu1_base, gpu_bytes, 1, true),
            ],
            Vec::new(),
            Some(1 << 20),
        )?;

        let page_bytes = 128 * 1024;
        let tail_bytes = 2_720_064; // > 2 MiB: forces cross-stripe splitting!
        let config = Config {
            bytes: 24 << 20,
            chunk_bytes: 8 << 20,
            min_tokens: 1,
            ..Config::default()
        };
        let mut cache: HostCache<RemoteArenaCopyEngine<'_, MockRemoteArenaBackend>, ()> =
            HostCache::with_rule(
                config,
                Layout::family(page_bytes, tail_bytes, 0),
                copy,
                cuteafd_core::prefix::ReuseRule::EXACT,
                cuteafd_hostcache::snapshot::EvictionOrder::LeastRecent,
            )?;

        // Populate GPU0 (read region 0) and GPU1 (read region 2) with distinct byte patterns.
        let page0_bytes: Vec<u8> = (0..page_bytes).map(|i| (i * 13 + 7) as u8).collect();
        let tail_gpu0_len = 1_500_000;
        let tail_gpu1_len = tail_bytes - tail_gpu0_len;
        let tail0_bytes: Vec<u8> = (0..tail_gpu0_len).map(|i| (i * 29 + 3) as u8).collect();
        let tail1_bytes: Vec<u8> = (0..tail_gpu1_len).map(|i| (i * 41 + 19) as u8).collect();
        shared.write(0, 0, &page0_bytes);
        shared.write(0, page_bytes, &tail0_bytes);
        shared.write(2, 0, &tail1_bytes);

        let mut pages: [Vec<DevicePage>; PAGE_BANKS] = Default::default();
        pages[0].push(DevicePage {
            id: DevicePageId {
                compressor: 0,
                page: 0,
                generation: 1,
            },
            segments: vec![DeviceRange {
                addr: gpu0_base,
                bytes: page_bytes,
            }],
        });
        let snapshot = DeviceSnapshot {
            meta: SnapshotMeta {
                kind: SnapshotKind::Prompt,
                tokens: vec![42, 43, 44],
                end: 3,
                has_draft: false,
            },
            pages,
            tail: vec![
                DeviceRange {
                    addr: gpu0_base + page_bytes as u64,
                    bytes: tail_gpu0_len,
                },
                DeviceRange {
                    addr: gpu1_base,
                    bytes: tail_gpu1_len,
                },
            ],
            draft: None,
            scores: Vec::new(),
        };

        // Store and wait directly via before_device_evict (no tick() required, RFC I1).
        let StoreOutcome::Issued(ticket) = cache.store(&snapshot, ()) else {
            bail!("store was not issued");
        };
        assert!(matches!(
            cache.before_device_evict(Some(ticket)),
            EvictDecision::WaitedClean { .. }
        ));

        // Zero both GPUs completely, then restore and check byte-for-byte identity!
        shared.write(0, 0, &vec![0u8; gpu_bytes]);
        shared.write(2, 0, &vec![0u8; gpu_bytes]);
        let hit = cache.lookup(&[42, 43, 44]).context("snapshot missing")?;
        let mut target = RestoreTarget {
            pages: snapshot.pages.clone(),
            tail: snapshot.tail.clone(),
            draft: None,
            scores: Vec::new(),
        };
        target.pages[0][0].id.generation += 10;
        assert!(matches!(
            cache.restore(hit.key, &target),
            RestoreOutcome::Done { .. }
        ));

        assert_eq!(shared.read(0, 0, page_bytes), page0_bytes);
        assert_eq!(shared.read(0, page_bytes, tail_gpu0_len), tail0_bytes);
        assert_eq!(shared.read(2, 0, tail_gpu1_len), tail1_bytes);

        // Verify RO=1 regions (1, 3) were used exclusively for WRITEs and RO=0 regions (0, 2)
        // exclusively for READ landings!
        let mut saw_write = false;
        let mut saw_read = false;
        for rank in 0..6 {
            for &(op, reg_id) in &cache.engine().rank_engine(rank).backend().posted_local_regions {
                match op {
                    RemoteArenaOpcode::Write => {
                        saw_write = true;
                        assert!(matches!(reg_id, 1 | 3), "WRITE must use RO=1 region, got {reg_id}");
                    }
                    RemoteArenaOpcode::Read => {
                        saw_read = true;
                        assert!(matches!(reg_id, 0 | 2), "READ must land on RO=0 region, got {reg_id}");
                    }
                }
            }
        }
        assert!(saw_write && saw_read);
        assert!(failures.lock().unwrap().is_empty());
        Ok(())
    }

    #[cfg(test)]
    #[test]
    fn rank_fault_cascades_408_drain_and_unproven_quiescence_retains_device_owners() -> Result<()> {
        let (_dir, fixture) = crate::shared::memory::cpu_stream_fixture()?;
        let library = fixture.load()?;
        let device = Device {
            library: &library,
            id: 0,
        };

        // Case A: MidChainError with clean #408 drain across 4 ranks -> quiescence proven ->
        // device owner drops cleanly when engine drops, zero corrupt snapshot committed.
        {
            let owner = Rc::new(Allocation::dmabuf_exportable(
                device,
                256,
                crate::shared::memory::TEST,
            )?);
            let weak = Rc::downgrade(&owner);
            let (mut copy, _shared, failures) = make_mock_cluster(
                4,
                2 << 20,
                &[(owner.buffer.ptr as u64, owner.buffer.bytes, 0, false)],
                vec![Rc::clone(&owner)],
                None,
            )?;
            drop(owner);
            assert!(weak.upgrade().is_some());

            copy.rank_engine_mut(0)
                .backend_mut()
                .push_fault(MockFault::MidChainError {
                    qp_idx: 0,
                    fail_index: 0,
                    status: 12,
                    garbage_opcode: 0xdead_beef,
                });
            let chunk = copy.allocate_chunk(4 << 20)?;
            copy.d2h(
                Stream::Store,
                DeviceRange {
                    addr: weak.upgrade().unwrap().buffer.ptr as u64,
                    bytes: 4096,
                },
                HostRange {
                    chunk: chunk.id,
                    offset: 0,
                    bytes: 4096,
                },
            )?;
            let ev = copy.record(Stream::Store)?;
            assert!(copy.completed(ev).is_err());
            assert!(copy.is_terminal());
            assert!(copy.is_drain_quiescent());
            for r in 0..4 {
                assert!(copy.rank_engine(r).is_terminal());
                assert!(copy.rank_engine(r).backend().destroyed);
            }
            assert!(!failures.lock().unwrap().is_empty());
            copy.release_barrier(Stream::Store)?;
            drop(copy);
            assert!(
                weak.upgrade().is_none(),
                "quiescent drain must release device owners on drop"
            );
        }

        // Case B: PartialPost + DropMarkerFlush on rank 2 -> unproven quiescence ->
        // release_barrier fails closed AND drop retains Rc<Allocation> owner!
        {
            let owner = Rc::new(Allocation::dmabuf_exportable(
                device,
                256,
                crate::shared::memory::TEST,
            )?);
            let weak = Rc::downgrade(&owner);
            let (mut copy, _shared, _failures) = make_mock_cluster(
                4,
                2 << 20,
                &[(owner.buffer.ptr as u64, owner.buffer.bytes, 0, false)],
                vec![Rc::clone(&owner)],
                None,
            )?;
            drop(owner);

            copy.rank_engine_mut(0)
                .backend_mut()
                .push_fault(MockFault::PartialPost {
                    qp_idx: 0,
                    posted: 0,
                });
            copy.rank_engine_mut(2)
                .backend_mut()
                .push_fault(MockFault::DropMarkerFlush { qp_idx: 0 });
            let chunk = copy.allocate_chunk(4 << 20)?;
            let err = copy.d2h(
                Stream::Store,
                DeviceRange {
                    addr: weak.upgrade().unwrap().buffer.ptr as u64,
                    bytes: 4096,
                },
                HostRange {
                    chunk: chunk.id,
                    offset: 0,
                    bytes: 4096,
                },
            );
            assert!(err.is_err());
            assert!(copy.is_terminal());
            assert!(!copy.is_drain_quiescent());
            assert!(
                copy.release_barrier(Stream::Store).is_err(),
                "unproven quiescence must fail release_barrier so HostCache holds storage"
            );
            drop(copy);
            assert!(
                weak.upgrade().is_some(),
                "unproven drain quiescence must retain device owners (mem::forget) to prevent use-after-DMA"
            );
        }
        Ok(())
    }

    #[cfg(test)]
    #[test]
    fn dmabuf_export_align_pins_4k_and_refuses_larger_host_pages() {
        assert_eq!(validate_dmabuf_host_page_size(4096).unwrap(), REMOTE_ARENA_DMABUF_ALIGN);
        assert!(validate_dmabuf_host_page_size(16_384).is_err());
        assert!(validate_dmabuf_host_page_size(65_536).is_err());
        assert!(validate_dmabuf_host_page_size(3000).is_err());
        assert!(validate_dmabuf_host_page_size(0).is_err());
        assert!(validate_dmabuf_host_page_size(-1).is_err());
        assert_eq!(dmabuf_export_align().unwrap(), REMOTE_ARENA_DMABUF_ALIGN);
    }

    #[cfg(test)]
    #[test]
    fn release_barrier_and_drop_time_out_on_hung_rank_and_cascade_408_drain() -> Result<()> {
        // Generous: under concurrently running gates a thread can be descheduled for seconds.
        const HANG: Duration = Duration::from_secs(30);
        let (_dir, fixture) = crate::shared::memory::cpu_stream_fixture()?;
        let library = fixture.load()?;
        let device = Device {
            library: &library,
            id: 0,
        };

        // Case A: Hung Spark rank (never emits CQE while QP stays in RTS), local HCA flushes #408
        // drain marker cleanly -> release_barrier times out promptly, cascades fail_all_ranks,
        // proves quiescence, returns Ok(()), and Drop frees device owners cleanly.
        {
            let owner = Rc::new(Allocation::dmabuf_exportable(
                device,
                256,
                crate::shared::memory::TEST,
            )?);
            let weak = Rc::downgrade(&owner);
            let (mut copy, _shared, failures) = make_mock_cluster(
                2,
                2 << 20,
                &[(owner.buffer.ptr as u64, owner.buffer.bytes, 0, false)],
                vec![Rc::clone(&owner)],
                None,
            )?;
            drop(owner);
            copy.set_barrier_timeout(Duration::from_millis(15));
            copy.rank_engine_mut(0).backend_mut().auto_execute_on_post = false;

            let chunk = copy.allocate_chunk(2 << 20)?;
            copy.d2h(
                Stream::Store,
                DeviceRange {
                    addr: weak.upgrade().unwrap().buffer.ptr as u64,
                    bytes: 4096,
                },
                HostRange {
                    chunk: chunk.id,
                    offset: 0,
                    bytes: 4096,
                },
            )?;
            let started = Instant::now();
            copy.release_barrier(Stream::Store)?;
            let elapsed = started.elapsed();
            // A hang guard: the stuck rank never completes. That the injected
            // 15 ms bound (not the 5 s default) fired is checked by message.
            assert!(
                elapsed < HANG,
                "release_barrier must not hang on stuck rank (elapsed={elapsed:?})"
            );
            assert!(copy.is_terminal());
            assert!(copy.is_drain_quiescent());
            for r in 0..2 {
                assert!(copy.rank_engine(r).is_terminal());
                assert!(copy.rank_engine(r).backend().destroyed);
            }
            assert!(
                failures
                    .lock()
                    .unwrap()
                    .iter()
                    .any(|msg| msg.contains("release_barrier timed out after 15 ms")),
                "failure sink must record release_barrier timeout: {:?}",
                failures.lock().unwrap()
            );
            drop(copy);
            assert!(
                weak.upgrade().is_none(),
                "quiescent drain after barrier timeout must drop owners cleanly"
            );
        }

        // Case B: Hung Spark rank + DropMarkerFlush (unproven quiescence) -> release_barrier
        // returns Err promptly AND Drop retains Rc<Allocation> owner without hanging!
        {
            let owner = Rc::new(Allocation::dmabuf_exportable(
                device,
                256,
                crate::shared::memory::TEST,
            )?);
            let weak = Rc::downgrade(&owner);
            let (mut copy, _shared, _failures) = make_mock_cluster(
                2,
                2 << 20,
                &[(owner.buffer.ptr as u64, owner.buffer.bytes, 0, false)],
                vec![Rc::clone(&owner)],
                None,
            )?;
            drop(owner);
            copy.set_barrier_timeout(Duration::from_millis(15));
            copy.rank_engine_mut(0).backend_mut().auto_execute_on_post = false;
            copy.rank_engine_mut(0)
                .backend_mut()
                .push_fault(MockFault::DropMarkerFlush { qp_idx: 0 });

            let chunk = copy.allocate_chunk(2 << 20)?;
            copy.d2h(
                Stream::Store,
                DeviceRange {
                    addr: weak.upgrade().unwrap().buffer.ptr as u64,
                    bytes: 4096,
                },
                HostRange {
                    chunk: chunk.id,
                    offset: 0,
                    bytes: 4096,
                },
            )?;
            let started = Instant::now();
            let err = copy.release_barrier(Stream::Store).unwrap_err();
            assert!(started.elapsed() < HANG);
            assert!(
                err.to_string().contains("release_barrier timed out after 15 ms"),
                "unexpected error: {err:#}"
            );
            assert!(copy.is_terminal());
            assert!(!copy.is_drain_quiescent());
            drop(copy);
            assert!(
                weak.upgrade().is_some(),
                "unproven quiescence after hung barrier timeout must retain device owners"
            );
        }

        // Case C: Dropping an Active engine directly with a hung rank must exit promptly instead
        // of spinning forever in Drop.
        {
            let owner = Rc::new(Allocation::dmabuf_exportable(
                device,
                256,
                crate::shared::memory::TEST,
            )?);
            let weak = Rc::downgrade(&owner);
            let (mut copy, _shared, failures) = make_mock_cluster(
                2,
                2 << 20,
                &[(owner.buffer.ptr as u64, owner.buffer.bytes, 0, false)],
                vec![Rc::clone(&owner)],
                None,
            )?;
            drop(owner);
            copy.set_barrier_timeout(Duration::from_millis(15));
            copy.rank_engine_mut(0).backend_mut().auto_execute_on_post = false;

            let chunk = copy.allocate_chunk(2 << 20)?;
            copy.d2h(
                Stream::Store,
                DeviceRange {
                    addr: weak.upgrade().unwrap().buffer.ptr as u64,
                    bytes: 4096,
                },
                HostRange {
                    chunk: chunk.id,
                    offset: 0,
                    bytes: 4096,
                },
            )?;
            let started = Instant::now();
            drop(copy);
            assert!(started.elapsed() < HANG);
            assert!(weak.upgrade().is_none());
            assert!(!failures.lock().unwrap().is_empty());
            assert!(failures.lock().unwrap().iter().any(|msg| msg.contains("release_barrier timed out after 15 ms")),
                "the drop's barrier used the injected bound: {:?}", failures.lock().unwrap());
        }
        Ok(())
    }

    #[cfg(test)]
    #[test]
    fn mixed_chunk_sizes_never_overlap_remote_stripes() -> Result<()> {
        let small = 1usize << 20; // 1 MiB
        let large = 3usize << 20; // 3 MiB (> small)
        let gpu_base = 0x4000_0000u64;
        let (mut copy, shared, _failures) =
            make_mock_cluster(4, 4 << 20, &[(gpu_base, 4 << 20, 0, false)], Vec::new(), None)?;

        let c0 = copy.allocate_chunk(small)?;
        let c1 = copy.allocate_chunk(large)?;
        let c2 = copy.allocate_chunk(small)?;

        let p0: Vec<u8> = (0..small).map(|i| (i.wrapping_mul(17) ^ 0x11) as u8).collect();
        let p1: Vec<u8> = (0..large).map(|i| (i.wrapping_mul(31) ^ 0x55) as u8).collect();
        let p2: Vec<u8> = (0..small).map(|i| (i.wrapping_mul(43) ^ 0x99) as u8).collect();

        for (chunk, payload) in [(c0, &p0), (c1, &p1), (c2, &p2)] {
            shared.write(0, 0, payload);
            copy.d2h(
                Stream::Store,
                DeviceRange {
                    addr: gpu_base,
                    bytes: payload.len(),
                },
                HostRange {
                    chunk: chunk.id,
                    offset: 0,
                    bytes: payload.len(),
                },
            )?;
            copy.release_barrier(Stream::Store)?;
        }

        for (chunk, expected) in [(c0, &p0), (c1, &p1), (c2, &p2)] {
            shared.write(0, 0, &vec![0u8; expected.len()]);
            copy.h2d(
                Stream::Restore,
                HostRange {
                    chunk: chunk.id,
                    offset: 0,
                    bytes: expected.len(),
                },
                DeviceRange {
                    addr: gpu_base,
                    bytes: expected.len(),
                },
            )?;
            copy.release_barrier(Stream::Restore)?;
            assert_eq!(
                shared.read(0, 0, expected.len()),
                *expected,
                "chunk {} aliased by mixed-size allocation",
                chunk.id
            );
        }
        Ok(())
    }

    #[cfg(test)]
    #[test]
    fn read_pacing_bounds_peak_inflight_bytes_and_concurrent_ranks_across_multi_rank_restore()
        -> Result<()>
    {
        // 6 Spark ranks x 4 MiB = 24 MiB cluster; store 12 MiB (2 MiB per rank) and restore under
        // strict pacing (max 1 MiB in-flight, max 3 concurrent ranks, max 256 KiB chunk).
        let gpu_base = 0x5000_0000u64;
        let payload_len = 12 << 20;
        let (mut copy, shared, failures) = make_mock_cluster(
            6,
            4 << 20,
            &[(gpu_base, payload_len, 0, false)],
            Vec::new(),
            None,
        )?;
        let pacing = ReadPacingConfig {
            max_inflight_read_bytes: 1 << 20,
            max_concurrent_read_ranks: 3,
            max_read_chunk_bytes: 256 << 10,
        };
        copy.set_read_pacing(pacing)?;
        let chunk = copy.allocate_chunk(payload_len)?;
        let expected: Vec<u8> = (0..payload_len)
            .map(|i| (i.wrapping_mul(37) ^ (i >> 9) ^ 0x5a) as u8)
            .collect();
        shared.write(0, 0, &expected);

        copy.d2h(
            Stream::Store,
            DeviceRange {
                addr: gpu_base,
                bytes: payload_len,
            },
            HostRange {
                chunk: chunk.id,
                offset: 0,
                bytes: payload_len,
            },
        )?;
        copy.release_barrier(Stream::Store)?;

        // Disable auto-execution so we step completions deterministically and audit every peak.
        for r in 0..6 {
            copy.rank_engine_mut(r).backend_mut().auto_execute_on_post = false;
        }
        shared.write(0, 0, &vec![0u8; payload_len]);

        copy.h2d(
            Stream::Restore,
            HostRange {
                chunk: chunk.id,
                offset: 0,
                bytes: payload_len,
            },
            DeviceRange {
                addr: gpu_base,
                bytes: payload_len,
            },
        )?;
        let ev = copy.record(Stream::Restore)?;

        let mut peak_bytes = copy.outstanding_read_bytes();
        let mut peak_ranks = copy.active_read_ranks();
        let mut seen_ranks = [false; 6];
        for r in 0..6 {
            if copy.rank_engine(r).outstanding_read_bytes() > 0 {
                seen_ranks[r] = true;
            }
        }
        assert!(peak_bytes <= pacing.max_inflight_read_bytes);
        assert!(peak_ranks <= pacing.max_concurrent_read_ranks);
        assert_eq!(peak_ranks, 3, "initial wave must saturate all 3 allowed concurrent ranks");
        assert_eq!(
            peak_bytes, pacing.max_inflight_read_bytes,
            "initial wave must fill the 1 MiB byte window"
        );
        assert!(copy.queued_read_ops_len() > 0);
        assert!(!copy.completed(ev)?);

        // Complete one QP at a time across active ranks, asserting strict bounds after every step.
        let mut steps = 0usize;
        let mut qp_cursor = 0usize;
        while !copy.completed(ev)? {
            steps += 1;
            assert!(steps < 500, "paced restore did not converge within 500 steps");

            let bytes_now = copy.outstanding_read_bytes();
            let ranks_now = copy.active_read_ranks();
            assert!(
                bytes_now <= pacing.max_inflight_read_bytes,
                "step {steps}: outstanding READ bytes {bytes_now} exceeded bound {}",
                pacing.max_inflight_read_bytes
            );
            assert!(
                ranks_now <= pacing.max_concurrent_read_ranks,
                "step {steps}: active READ ranks {ranks_now} exceeded bound {}",
                pacing.max_concurrent_read_ranks
            );
            peak_bytes = peak_bytes.max(bytes_now);
            peak_ranks = peak_ranks.max(ranks_now);

            let mut completed_any = false;
            for r in 0..6 {
                if copy.rank_engine(r).outstanding_read_bytes() > 0 {
                    seen_ranks[r] = true;
                    let qp = qp_cursor % copy.rank_engine(r).backend().num_qps();
                    copy.rank_engine_mut(r).backend_mut().complete_qp(qp, false);
                    completed_any = true;
                    break;
                }
            }
            qp_cursor += 1;
            assert!(completed_any, "stalled with incomplete event and no active READ rank");
        }

        assert_eq!(peak_bytes, pacing.max_inflight_read_bytes);
        assert_eq!(peak_ranks, pacing.max_concurrent_read_ranks);
        assert!(seen_ranks.iter().all(|&s| s), "all 6 ranks must participate: {seen_ranks:?}");
        assert_eq!(copy.outstanding_read_bytes(), 0);
        assert_eq!(copy.active_read_ranks(), 0);
        assert_eq!(copy.queued_read_ops_len(), 0);
        assert_eq!(shared.read(0, 0, payload_len), expected);
        assert!(failures.lock().unwrap().is_empty());
        Ok(())
    }

    #[cfg(test)]
    #[test]
    fn read_pacing_handles_single_op_larger_than_bound_and_unequal_chunk_sizes() -> Result<()> {
        // 4 ranks; byte bound = 256 KiB, max_read_chunk_bytes = 2 MiB so a 512 KiB contiguous
        // slice becomes a single op exceeding the byte bound (deadlock-prevention path), mixed
        // with unequal smaller extents across all 4 ranks.
        let gpu_base = 0x6000_0000u64;
        let gpu_len = 8 << 20;
        let (mut copy, shared, failures) = make_mock_cluster(
            4,
            4 << 20,
            &[(gpu_base, gpu_len, 0, false)],
            Vec::new(),
            None,
        )?;
        let pacing = ReadPacingConfig {
            max_inflight_read_bytes: 256 << 10,
            max_concurrent_read_ranks: 2,
            max_read_chunk_bytes: 2 << 20,
        };
        copy.set_read_pacing(pacing)?;
        let chunk = copy.allocate_chunk(8 << 20)?;

        // Place unequal ranges on distinct 2 MiB stripes (ranks 0, 1, 2, 3):
        // rank 0: 512 KiB (> 256 KiB bound!) + 16 KiB
        // rank 1: 192 KiB + 64 KiB
        // rank 2: 384 KiB (> 256 KiB bound!) + 4 KiB
        // rank 3: 128 KiB + 96 KiB
        let spans: &[(usize, usize)] = &[
            (0, 512 << 10),
            (512 << 10, 16 << 10),
            (2 << 20, 192 << 10),
            ((2 << 20) + (192 << 10), 64 << 10),
            (4 << 20, 384 << 10),
            ((4 << 20) + (384 << 10), 4 << 10),
            (6 << 20, 128 << 10),
            ((6 << 20) + (128 << 10), 96 << 10),
        ];

        // Fill GPU with deterministic non-zero bytes and store each span to Spark ranks.
        let mut expected_map = Vec::new();
        let mut store_pairs = Vec::new();
        let mut restore_pairs = Vec::new();
        for (idx, &(off, len)) in spans.iter().enumerate() {
            let data: Vec<u8> = (0..len)
                .map(|i| ((i + idx * 17).wrapping_mul(29) ^ 0xa5) as u8)
                .collect();
            shared.write(0, off, &data);
            expected_map.push((off, data));
            let dev = DeviceRange {
                addr: gpu_base + off as u64,
                bytes: len,
            };
            let host = HostRange {
                chunk: chunk.id,
                offset: off,
                bytes: len,
            };
            store_pairs.push((dev, host));
            restore_pairs.push((host, dev));
        }
        copy.d2h_many(Stream::Store, &store_pairs)?;
        copy.release_barrier(Stream::Store)?;

        // Zero GPU, switch to manual completion, and verify oversized ops ALWAYS run strictly alone.
        shared.write(0, 0, &vec![0u8; gpu_len]);
        for r in 0..4 {
            copy.rank_engine_mut(r).backend_mut().auto_execute_on_post = false;
        }
        copy.h2d_many(Stream::Restore, &restore_pairs)?;
        let ev = copy.record(Stream::Restore)?;

        let mut saw_oversized_alone = false;
        let mut steps = 0usize;
        while !copy.completed(ev)? {
            steps += 1;
            assert!(steps < 200, "unequal/oversized restore did not converge");
            let inflight = copy.outstanding_read_bytes();
            let active = copy.active_read_ranks();
            assert!(active <= pacing.max_concurrent_read_ranks);
            if inflight > pacing.max_inflight_read_bytes {
                // Must ONLY happen for a single oversized op running completely alone!
                assert_eq!(active, 1, "oversized op must run strictly alone on 1 rank");
                let total_wrs: usize = (0..4).map(|r| copy.rank_engine(r).in_flight_wrs()).sum();
                assert_eq!(total_wrs, 1, "oversized op must post strictly 1 WR alone");
                saw_oversized_alone = true;
            }
            for r in 0..4 {
                if copy.rank_engine(r).outstanding_read_bytes() > 0 {
                    for qp in 0..copy.rank_engine(r).backend().num_qps() {
                        copy.rank_engine_mut(r).backend_mut().complete_qp(qp, false);
                    }
                    break;
                }
            }
        }

        assert!(saw_oversized_alone, "expected to observe single oversized op running alone");
        assert_eq!(copy.outstanding_read_bytes(), 0);
        assert_eq!(copy.queued_read_ops_len(), 0);
        for (off, expected) in expected_map {
            assert_eq!(shared.read(0, off, expected.len()), expected);
        }
        assert!(failures.lock().unwrap().is_empty());
        Ok(())
    }

    #[cfg(test)]
    #[test]
    fn read_pacing_zero_overhead_passthrough_and_write_path_independence() -> Result<()> {
        let gpu_base = 0x7000_0000u64;
        let cluster_len = 12 << 20;
        let (mut copy, shared, failures) = make_mock_cluster(
            6,
            4 << 20,
            &[(gpu_base, cluster_len, 0, false)],
            Vec::new(),
            None,
        )?;
        assert_eq!(copy.read_pacing(), DEFAULT_READ_PACING);
        let chunk = copy.allocate_chunk(cluster_len)?;
        let pattern: Vec<u8> = (0..cluster_len)
            .map(|i| (i.wrapping_mul(13) ^ 0x3c) as u8)
            .collect();
        shared.write(0, 0, &pattern);

        // Manual completion to observe exact immediate posting behavior.
        for r in 0..6 {
            copy.rank_engine_mut(r).backend_mut().auto_execute_on_post = false;
        }

        // 1. WRITE path (d2h) of 12 MiB across all 6 ranks is NOT throttled by READ pacing.
        copy.d2h(
            Stream::Store,
            DeviceRange {
                addr: gpu_base,
                bytes: cluster_len,
            },
            HostRange {
                chunk: chunk.id,
                offset: 0,
                bytes: cluster_len,
            },
        )?;
        let store_ev = copy.record(Stream::Store)?;
        assert_eq!(copy.queued_read_ops_len(), 0);
        for r in 0..6 {
            assert_eq!(
                copy.rank_engine(r).in_flight_write_bytes(),
                2 << 20,
                "WRITE path must post all 6 ranks immediately (rank {r})"
            );
            assert_eq!(copy.rank_engine(r).outstanding_read_bytes(), 0);
        }
        // Complete all WRITEs cleanly.
        for r in 0..6 {
            for qp in 0..copy.rank_engine(r).backend().num_qps() {
                copy.rank_engine_mut(r).backend_mut().complete_qp(qp, false);
            }
        }
        assert!(copy.completed(store_ev)?);

        // 2. Small READ below bound (3 MiB across 2 ranks <= 4 MiB & <= 3 ranks) uses zero-overhead
        //    direct passthrough: zero queued ops, all 3 MiB posted immediately!
        let small_len = 3 << 20;
        shared.write(0, 0, &vec![0u8; small_len]);
        copy.h2d(
            Stream::Restore,
            HostRange {
                chunk: chunk.id,
                offset: 0,
                bytes: small_len,
            },
            DeviceRange {
                addr: gpu_base,
                bytes: small_len,
            },
        )?;
        let fast_ev = copy.record(Stream::Restore)?;
        assert_eq!(copy.queued_read_ops_len(), 0, "below-bound READ must bypass paced queue");
        assert_eq!(copy.active_read_ranks(), 2);
        assert_eq!(copy.outstanding_read_bytes(), small_len);
        assert_eq!(copy.rank_engine(0).in_flight_transfers_len(), 1);
        assert_eq!(copy.rank_engine(1).in_flight_transfers_len(), 1);
        for r in 0..2 {
            for qp in 0..copy.rank_engine(r).backend().num_qps() {
                copy.rank_engine_mut(r).backend_mut().complete_qp(qp, false);
            }
        }
        assert!(copy.completed(fast_ev)?);
        assert_eq!(shared.read(0, 0, small_len), pattern[..small_len]);

        // 3. Concurrent in-flight WRITEs across all 6 ranks must NOT count against or block READ pacing.
        copy.d2h(
            Stream::Store,
            DeviceRange {
                addr: gpu_base,
                bytes: cluster_len,
            },
            HostRange {
                chunk: chunk.id,
                offset: 0,
                bytes: cluster_len,
            },
        )?;
        let conc_store_ev = copy.record(Stream::Store)?;
        copy.h2d(
            Stream::Restore,
            HostRange {
                chunk: chunk.id,
                offset: 0,
                bytes: cluster_len,
            },
            DeviceRange {
                addr: gpu_base,
                bytes: cluster_len,
            },
        )?;
        let conc_restore_ev = copy.record(Stream::Restore)?;
        assert_eq!(
            copy.active_read_ranks(),
            DEFAULT_READ_PACING.max_concurrent_read_ranks,
            "in-flight WRITEs must not suppress READ pacing rank slots"
        );
        assert!(copy.outstanding_read_bytes() <= DEFAULT_READ_PACING.max_inflight_read_bytes);
        assert!(copy.outstanding_read_bytes() > 0);
        for _ in 0..64 {
            for r in 0..6 {
                for qp in 0..copy.rank_engine(r).backend().num_qps() {
                    copy.rank_engine_mut(r).backend_mut().complete_qp(qp, false);
                }
            }
            if copy.completed(conc_store_ev)? && copy.completed(conc_restore_ev)? {
                break;
            }
        }
        assert!(copy.completed(conc_store_ev)?);
        assert!(copy.completed(conc_restore_ev)?);
        assert!(failures.lock().unwrap().is_empty());
        Ok(())
    }

    fn complete_all(copy: &mut RemoteArenaCopyEngine<'_, MockRemoteArenaBackend>, ranks: usize) {
        for r in 0..ranks {
            for qp in 0..copy.rank_engine(r).backend().num_qps() {
                copy.rank_engine_mut(r).backend_mut().complete_qp(qp, false);
            }
        }
    }

    #[test]
    fn a_save_behind_a_waiting_miss_is_queued_and_the_issuing_thread_goes_on() -> Result<()> {
        let (gpu_base, len) = (0x7000_0000u64, 8 << 20);
        let (mut copy, _shared, _failures) =
            make_mock_cluster(4, 4 << 20, &[(gpu_base, len, 0, false)], Vec::new(), None)?;
        let budget = PortBudget::new(Limits::IDLE);
        copy.attach_port_budget(Arc::clone(&budget))?;
        let chunk = copy.allocate_chunk(len)?;
        for r in 0..4 {
            copy.rank_engine_mut(r).backend_mut().auto_execute_on_post = false;
        }
        // The miss is this thread's own work: it cannot go on while the save waits here.
        let miss = budget.waiting(Class::Miss, 0);
        let read = budget.try_read(Class::Miss, 0, 0, 4096).expect("the miss reads");
        let started = Instant::now();
        copy.d2h(
            Stream::Store,
            DeviceRange { addr: gpu_base, bytes: len },
            HostRange { chunk: chunk.id, offset: 0, bytes: len },
        )?;
        let issued = started.elapsed();
        let event = copy.record(Stream::Store)?;
        assert!(issued < Duration::from_millis(90), "the save waited {issued:?} for the port");
        assert!(!copy.completed(event)?);
        assert_eq!((0..4).map(|r| copy.rank_engine(r).in_flight_wrs()).sum::<usize>(), 0, "nothing posted behind the miss");
        assert!(copy.attach_port_budget(PortBudget::new(Limits::IDLE)).is_err());
        // The same thread finishes the miss; the next poll posts the save.
        drop((miss, read));
        assert!(!copy.completed(event)?);
        assert!((0..4).all(|r| copy.rank_engine(r).in_flight_wrs() > 0));
        assert!(!budget.drain(0), "the save's credits are out");
        budget.resume(0);
        complete_all(&mut copy, 4);
        assert!(copy.completed(event)?);
        assert!(budget.drain(0), "every credit is back");
        Ok(())
    }

    #[test]
    fn a_port_budget_of_another_port_is_refused_and_nothing_is_attached() -> Result<()> {
        let (mut copy, _shared, _failures) =
            make_mock_cluster(3, 4 << 20, &[(0x7000_0000, 4 << 20, 0, false)], Vec::new(), None)?;
        let nic = format!("mock-prefix-port-{}", std::process::id());
        for r in 0..3 {
            copy.rank_engine_mut(r).backend_mut().set_rdma_port(nic.clone(), if r == 2 { 2 } else { 1 });
        }
        // One Spark's engine is on another port: no engine takes the budget.
        let error = copy.attach_port_budget(PortBudget::for_port(&nic, 1)).unwrap_err();
        assert!(format!("{error:#}").contains("Spark rank 2"), "{error:#}");
        assert!((0..3).all(|r| copy.rank_engine(r).port_budget().is_none()));
        copy.rank_engine_mut(2).backend_mut().set_rdma_port(nic.clone(), 1);
        assert!(copy.attach_port_budget(PortBudget::for_port(&nic, 2)).is_err());
        copy.attach_port_budget(PortBudget::for_port(&nic, 1))?;
        assert!((0..3).all(|r| copy.rank_engine(r).port_budget().is_some()));
        Ok(())
    }

    #[test]
    fn a_save_from_two_cards_takes_each_cards_own_write_credit() -> Result<()> {
        let (base_a, base_b, len) = (0x7000_0000u64, 0x9000_0000u64, 4 << 20);
        let (mut copy, _shared, _failures) = make_mock_cluster(
            2,
            8 << 20,
            &[(base_a, len, 0, false), (base_b, len, 1, false)],
            Vec::new(),
            None,
        )?;
        let budget = PortBudget::new(Limits::IDLE);
        copy.attach_port_budget(Arc::clone(&budget))?;
        let chunk = copy.allocate_chunk(2 * len)?;
        for r in 0..2 {
            copy.rank_engine_mut(r).backend_mut().auto_execute_on_post = false;
        }
        let saves = [
            (DeviceRange { addr: base_a, bytes: len }, HostRange { chunk: chunk.id, offset: 0, bytes: len }),
            (DeviceRange { addr: base_b, bytes: len }, HostRange { chunk: chunk.id, offset: len, bytes: len }),
        ];
        // Card 1 is being drained: only card 0's part of the batch may go out.
        assert!(budget.drain(1));
        copy.d2h_many(Stream::Store, &saves)?;
        let event = copy.record(Stream::Store)?;
        assert!(!budget.drain(0), "card 0's part is out on card 0's credit");
        budget.resume(0);
        complete_all(&mut copy, 2);
        assert!(!copy.completed(event)?, "card 1's part is still queued");
        assert_eq!((0..2).map(|r| copy.rank_engine(r).in_flight_wrs()).sum::<usize>(), 0);
        assert!(budget.drain(0) && budget.drain(1), "no credit is out for either card");
        budget.resume(0);
        budget.resume(1);
        assert!(!copy.completed(event)?);
        assert!(!budget.drain(1), "card 1's part is out on card 1's credit");
        assert!(budget.drain(0), "and not on card 0's");
        budget.resume(0);
        budget.resume(1);
        complete_all(&mut copy, 2);
        assert!(copy.completed(event)?);
        Ok(())
    }

    #[test]
    fn a_spark_the_port_has_no_room_for_does_not_stop_the_refill_for_the_others() -> Result<()> {
        let (gpu_base, len) = (0x7000_0000u64, 12 << 20);
        let (mut copy, _shared, _failures) =
            make_mock_cluster(6, 4 << 20, &[(gpu_base, len, 0, false)], Vec::new(), None)?;
        let budget = PortBudget::new(Limits::IDLE);
        copy.attach_port_budget(Arc::clone(&budget))?;
        let chunk = copy.allocate_chunk(len)?;
        for r in 0..6 {
            copy.rank_engine_mut(r).backend_mut().auto_execute_on_post = false;
        }
        // Pulls are out on Sparks 1, 2 and 3: the port's three Sparks are taken, but a restore
        // may still read from those three.
        let pulls: Vec<_> = (1..4).map(|rank| budget.try_read(Class::Pull, rank, 0, 8).expect("a pull reads")).collect();
        copy.h2d(
            Stream::Restore,
            HostRange { chunk: chunk.id, offset: 0, bytes: len },
            DeviceRange { addr: gpu_base, bytes: len },
        )?;
        let event = copy.record(Stream::Restore)?;
        assert_eq!(copy.rank_engine(0).in_flight_wrs(), 0, "Spark 0 would be a fourth");
        assert!(copy.outstanding_read_bytes() > 0, "the refill stopped at the first Spark it was refused");
        drop(pulls);
        for _ in 0..64 {
            if copy.completed(event)? {
                break;
            }
            complete_all(&mut copy, 6);
        }
        assert!(copy.completed(event)?);
        assert!(budget.drain(0), "every credit is back");
        Ok(())
    }

    #[test]
    fn a_port_budget_gives_every_read_and_save_its_credit_and_right_of_way() -> Result<()> {
        let gpu_base = 0x7000_0000u64;
        let cluster_len = 12 << 20;
        let (mut copy, shared, failures) = make_mock_cluster(
            6,
            4 << 20,
            &[(gpu_base, cluster_len, 0, false)],
            Vec::new(),
            None,
        )?;
        let budget = PortBudget::new(Limits::IDLE);
        copy.attach_port_budget(Arc::clone(&budget))?;
        let chunk = copy.allocate_chunk(cluster_len)?;
        let pattern: Vec<u8> = (0..cluster_len)
            .map(|i| (i.wrapping_mul(13) ^ 0x3c) as u8)
            .collect();
        shared.write(0, 0, &pattern);
        for r in 0..6 {
            copy.rank_engine_mut(r).backend_mut().auto_execute_on_post = false;
        }
        fn complete(copy: &mut RemoteArenaCopyEngine<'_, MockRemoteArenaBackend>) {
            for r in 0..6 {
                for qp in 0..copy.rank_engine(r).backend().num_qps() {
                    copy.rank_engine_mut(r).backend_mut().complete_qp(qp, false);
                }
            }
        }
        let device = DeviceRange { addr: gpu_base, bytes: cluster_len };
        let host = HostRange { chunk: chunk.id, offset: 0, bytes: cluster_len };

        // 1. A save takes a `Prefix` write credit per Spark: pulls and a drain of the card wait
        //    for it, and the credits come back with the completions.
        copy.d2h(Stream::Store, device, host)?;
        let store_ev = copy.record(Stream::Store)?;
        assert!(budget.try_read(Class::Pull, 0, 0, 4096).is_none(), "pulls wait behind a save");
        assert!(!budget.drain(0), "the save is out for the card");
        budget.resume(0);
        complete(&mut copy);
        assert!(copy.completed(store_ev)?);
        assert!(budget.try_read(Class::Pull, 0, 0, 4096).is_some());

        // 2. A read that fits the limits no longer bypasses the refill, but is posted at once
        //    all the same, on credits.
        let small_len = 3 << 20;
        shared.write(0, 0, &vec![0u8; small_len]);
        copy.h2d(
            Stream::Restore,
            HostRange { bytes: small_len, ..host },
            DeviceRange { bytes: small_len, ..device },
        )?;
        let small_ev = copy.record(Stream::Restore)?;
        assert_eq!((copy.queued_read_ops_len(), copy.outstanding_read_bytes()), (0, small_len));
        assert!(budget.try_read(Class::Pull, 2, 0, 4096).is_none(), "the restore's reads are out");
        assert!(budget.try_read(Class::Prefix, 5, 0, 1 << 20).is_none(), "3 of the port's 4 MiB are taken");
        complete(&mut copy);
        assert!(copy.completed(small_ev)?);
        assert_eq!(shared.read(0, 0, small_len), pattern[..small_len]);

        // 3. A large restore stays inside the port's limits, stops refilling while a miss
        //    waits, and goes on afterwards.
        copy.h2d(Stream::Restore, host, device)?;
        let restore_ev = copy.record(Stream::Restore)?;
        assert!(copy.outstanding_read_bytes() > 0 && copy.outstanding_read_bytes() <= 4 << 20);
        assert!(copy.active_read_ranks() <= 3);
        let queued = copy.queued_read_ops_len();
        assert!(queued > 0);
        let miss = budget.waiting(Class::Miss, 0);
        complete(&mut copy);
        assert!(!copy.completed(restore_ev)?);
        assert_eq!((copy.queued_read_ops_len(), copy.outstanding_read_bytes()), (queued, 0), "no refill past a waiting miss");
        let read = budget.try_read(Class::Miss, 0, 0, 4096).expect("the miss goes at once");
        drop((miss, read));
        for _ in 0..64 {
            if copy.completed(restore_ev)? {
                break;
            }
            complete(&mut copy);
        }
        assert!(copy.completed(restore_ev)?);
        assert_eq!(shared.read(0, 0, cluster_len), pattern);
        assert!(budget.drain(0), "every credit is back");
        budget.resume(0);

        // 4. Pacing derived from faster links carries over: the restore reads from all six
        //    Sparks and 8 MiB at a time, as it would without the budget.
        let wide = ReadPacingConfig {
            max_inflight_read_bytes: 8 << 20,
            max_concurrent_read_ranks: 6,
            max_read_chunk_bytes: 512 << 10,
        };
        copy.set_read_pacing(wide)?;
        assert_eq!((budget.limits().ranks, budget.limits().read_bytes), (6, 8 << 20));
        shared.write(0, 0, &vec![0u8; cluster_len]);
        copy.h2d(Stream::Restore, host, device)?;
        let wide_ev = copy.record(Stream::Restore)?;
        assert_eq!((copy.active_read_ranks(), copy.outstanding_read_bytes()), (6, 8 << 20));
        for _ in 0..64 {
            if copy.completed(wide_ev)? {
                break;
            }
            complete(&mut copy);
        }
        assert!(copy.completed(wide_ev)?);
        assert_eq!(shared.read(0, 0, cluster_len), pattern);
        assert!(failures.lock().unwrap().is_empty());
        Ok(())
    }

    #[cfg(test)]
    #[test]
    fn read_pacing_partial_failure_during_refill_cascades_408_drain_and_clears_queues() -> Result<()>
    {
        let (_dir, fixture) = crate::shared::memory::cpu_stream_fixture()?;
        let library = fixture.load()?;
        let device = Device {
            library: &library,
            id: 0,
        };
        let owner = Rc::new(Allocation::dmabuf_exportable(
            device,
            8 << 20,
            crate::shared::memory::TEST,
        )?);
        let weak = Rc::downgrade(&owner);
        let (mut copy, _shared, failures) = make_mock_cluster(
            4,
            2 << 20,
            &[(owner.buffer.ptr as u64, owner.buffer.bytes, 0, false)],
            vec![Rc::clone(&owner)],
            None,
        )?;
        let ptr = owner.buffer.ptr as u64;
        drop(owner);

        copy.set_read_pacing(ReadPacingConfig {
            max_inflight_read_bytes: 512 << 10,
            max_concurrent_read_ranks: 2,
            max_read_chunk_bytes: 256 << 10,
        })?;
        for r in 0..4 {
            copy.rank_engine_mut(r).backend_mut().auto_execute_on_post = false;
        }

        // Inject PartialPost on rank 2, which stays queued until ranks 0/1 complete and refill fires.
        copy.rank_engine_mut(2)
            .backend_mut()
            .push_fault(MockFault::PartialPost {
                qp_idx: 0,
                posted: 0,
            });
        let chunk = copy.allocate_chunk(8 << 20)?;
        copy.h2d(
            Stream::Restore,
            HostRange {
                chunk: chunk.id,
                offset: 0,
                bytes: 8 << 20,
            },
            DeviceRange {
                addr: ptr,
                bytes: 8 << 20,
            },
        )?;
        let ev = copy.record(Stream::Restore)?;
        assert_eq!(copy.active_read_ranks(), 2);
        assert!(copy.queued_read_ops_len() > 0);

        // Drain ranks 0 and 1 until completion-driven refill posts to rank 2 and hits PartialPost.
        let mut saw_err = false;
        for _ in 0..32 {
            for r in 0..2 {
                for qp in 0..copy.rank_engine(r).backend().num_qps() {
                    copy.rank_engine_mut(r).backend_mut().complete_qp(qp, false);
                }
            }
            if copy.completed(ev).is_err() {
                saw_err = true;
                break;
            }
        }
        assert!(saw_err, "refill submit fault on rank 2 must fail closed");
        assert!(copy.is_terminal());
        assert!(copy.is_drain_quiescent());
        assert_eq!(
            copy.queued_read_ops_len(),
            0,
            "fail_all_ranks must clear all queued paced READ ops"
        );
        for r in 0..4 {
            assert!(copy.rank_engine(r).is_terminal());
            assert!(copy.rank_engine(r).backend().destroyed);
        }
        assert!(!failures.lock().unwrap().is_empty());
        drop(copy);
        assert!(
            weak.upgrade().is_none(),
            "quiescent drain after refill fault must release device owners cleanly"
        );
        Ok(())
    }

    #[cfg(test)]
    #[test]
    fn read_pacing_wait_and_release_barrier_drain_multi_wave_six_rank_restore() -> Result<()> {
        // Exercises `wait()` and `release_barrier()` across a 24 MiB 6-rank restore under the
        // shipping `DEFAULT_READ_PACING` (3 ranks, 4 MiB, 512 KiB) so multi-wave refill and
        // exact event ordering are verified end-to-end.
        let gpu_base = 0x8000_0000u64;
        let payload_len = 24 << 20;
        let (mut copy, shared, failures) = make_mock_cluster(
            6,
            4 << 20,
            &[(gpu_base, payload_len, 0, false)],
            Vec::new(),
            None,
        )?;
        let chunk = copy.allocate_chunk(payload_len)?;
        let expected: Vec<u8> = (0..payload_len)
            .map(|i| (i.wrapping_mul(53) ^ (i >> 11) ^ 0xc3) as u8)
            .collect();
        shared.write(0, 0, &expected);
        copy.d2h(
            Stream::Store,
            DeviceRange {
                addr: gpu_base,
                bytes: payload_len,
            },
            HostRange {
                chunk: chunk.id,
                offset: 0,
                bytes: payload_len,
            },
        )?;
        copy.release_barrier(Stream::Store)?;

        // Restore via `wait()`
        shared.write(0, 0, &vec![0u8; payload_len]);
        copy.h2d(
            Stream::Restore,
            HostRange {
                chunk: chunk.id,
                offset: 0,
                bytes: payload_len,
            },
            DeviceRange {
                addr: gpu_base,
                bytes: payload_len,
            },
        )?;
        let ev = copy.record(Stream::Restore)?;
        assert!(copy.queued_read_ops_len() > 0);
        assert!(copy.wait(ev, 5_000_000_000)?);
        assert_eq!(copy.queued_read_ops_len(), 0);
        assert_eq!(copy.outstanding_read_bytes(), 0);
        assert_eq!(shared.read(0, 0, payload_len), expected);

        // Restore via `release_barrier()`
        shared.write(0, 0, &vec![0u8; payload_len]);
        copy.h2d(
            Stream::Restore,
            HostRange {
                chunk: chunk.id,
                offset: 0,
                bytes: payload_len,
            },
            DeviceRange {
                addr: gpu_base,
                bytes: payload_len,
            },
        )?;
        assert!(copy.queued_read_ops_len() > 0);
        copy.release_barrier(Stream::Restore)?;
        assert_eq!(copy.queued_read_ops_len(), 0);
        assert_eq!(copy.outstanding_read_bytes(), 0);
        assert_eq!(shared.read(0, 0, payload_len), expected);
        assert!(failures.lock().unwrap().is_empty());
        Ok(())
    }

    #[cfg(test)]
    #[test]
    fn read_pacing_serializes_multi_gpu_destinations_without_cross_gpu_overlap() -> Result<()> {
        // 2 GPUs (device_id 0 -> read_reg 0, device_id 1 -> read_reg 2) x 6 Spark ranks.
        let gpu0_base = 0x9000_0000u64;
        let gpu1_base = 0xa000_0000u64;
        let gpu_len = 6 << 20;
        let total_len = gpu_len * 2;
        let (mut copy, shared, failures) = make_mock_cluster(
            6,
            4 << 20,
            &[
                (gpu0_base, gpu_len, 0, true),
                (gpu1_base, gpu_len, 1, true),
            ],
            Vec::new(),
            None,
        )?;
        let pacing = ReadPacingConfig {
            max_inflight_read_bytes: 1 << 20,
            max_concurrent_read_ranks: 3,
            max_read_chunk_bytes: 256 << 10,
        };
        copy.set_read_pacing(pacing)?;
        let chunk = copy.allocate_chunk(total_len)?;

        // Interleave 256 KiB slices from GPU 0 and GPU 1 across the entire 12 MiB chunk so every
        // 2 MiB Spark stripe contains segments belonging to BOTH GPUs (mirroring TP2 KV layout).
        let expected_gpu0: Vec<u8> = (0..gpu_len)
            .map(|i| (i.wrapping_mul(19) ^ (i >> 7) ^ 0x2a) as u8)
            .collect();
        let expected_gpu1: Vec<u8> = (0..gpu_len)
            .map(|i| (i.wrapping_mul(41) ^ (i >> 8) ^ 0x7d) as u8)
            .collect();
        shared.write(0, 0, &expected_gpu0);
        shared.write(2, 0, &expected_gpu1);

        let unit = 256 << 10;
        let mut store_pairs = Vec::new();
        let mut restore_pairs = Vec::new();
        let mut host_off = 0usize;
        for step in 0..(gpu_len / unit) {
            let dev_off = step * unit;
            let d0 = DeviceRange {
                addr: gpu0_base + dev_off as u64,
                bytes: unit,
            };
            let h0 = HostRange {
                chunk: chunk.id,
                offset: host_off,
                bytes: unit,
            };
            host_off += unit;
            let d1 = DeviceRange {
                addr: gpu1_base + dev_off as u64,
                bytes: unit,
            };
            let h1 = HostRange {
                chunk: chunk.id,
                offset: host_off,
                bytes: unit,
            };
            host_off += unit;
            store_pairs.push((d0, h0));
            store_pairs.push((d1, h1));
            restore_pairs.push((h0, d0));
            restore_pairs.push((h1, d1));
        }
        assert_eq!(host_off, total_len);
        copy.d2h_many(Stream::Store, &store_pairs)?;
        copy.release_barrier(Stream::Store)?;

        // Switch to manual completion so we audit every single WR posted across all 6 ranks.
        for r in 0..6 {
            copy.rank_engine_mut(r).backend_mut().auto_execute_on_post = false;
        }

        let posted_read_regions = |c: &RemoteArenaCopyEngine<'_, MockRemoteArenaBackend>,
                                   cursors: &mut [usize; 6]|
         -> Vec<u32> {
            let mut newly_posted = Vec::new();
            for r in 0..6 {
                let posted = &c.rank_engine(r).backend().posted_local_regions;
                for &(op, reg_id) in &posted[cursors[r]..] {
                    if op == RemoteArenaOpcode::Read {
                        newly_posted.push(reg_id);
                    }
                }
                cursors[r] = posted.len();
            }
            newly_posted
        };
        let mut cursors = [0usize; 6];
        for r in 0..6 {
            cursors[r] = copy.rank_engine(r).backend().posted_local_regions.len();
        }

        // Case A: small interleaved multi-GPU batch (512 KiB total <= 1 MiB bound, 1 rank) MUST
        // STILL serialize GPU 0 before GPU 1 instead of firing both GPUs simultaneously.
        shared.write(0, 0, &vec![0u8; unit]);
        shared.write(2, 0, &vec![0u8; unit]);
        copy.h2d_many(Stream::Restore, &restore_pairs[..2])?;
        let small_ev = copy.record(Stream::Restore)?;
        assert_eq!(copy.active_read_device_id(), Some(0));
        assert!(copy.queued_read_ops_len() > 0, "multi-GPU batch must not fire both GPUs at once");
        let wave0 = posted_read_regions(&copy, &mut cursors);
        assert!(!wave0.is_empty());
        assert!(
            wave0.iter().all(|&reg| reg == 0),
            "only GPU 0 (reg 0) may post initially, got {wave0:?}"
        );
        // Complete GPU 0; GPU 1 activates ONLY after GPU 0 reaches 0 outstanding READ bytes.
        for r in 0..6 {
            for qp in 0..copy.rank_engine(r).backend().num_qps() {
                copy.rank_engine_mut(r).backend_mut().complete_qp(qp, false);
            }
        }
        assert!(!copy.completed(small_ev)?);
        assert_eq!(copy.active_read_device_id(), Some(1));
        let wave1 = posted_read_regions(&copy, &mut cursors);
        assert!(!wave1.is_empty());
        assert!(
            wave1.iter().all(|&reg| reg == 2),
            "after GPU 0 drains, only GPU 1 (reg 2) may post, got {wave1:?}"
        );
        for r in 0..6 {
            for qp in 0..copy.rank_engine(r).backend().num_qps() {
                copy.rank_engine_mut(r).backend_mut().complete_qp(qp, false);
            }
        }
        assert!(copy.completed(small_ev)?);
        assert_eq!(copy.active_read_device_id(), None);
        assert_eq!(shared.read(0, 0, unit), expected_gpu0[..unit]);
        assert_eq!(shared.read(2, 0, unit), expected_gpu1[..unit]);

        // Case B: full 12 MiB interleaved multi-GPU restore across all 6 ranks under pacing.
        shared.write(0, 0, &vec![0u8; gpu_len]);
        shared.write(2, 0, &vec![0u8; gpu_len]);
        copy.h2d_many(Stream::Restore, &restore_pairs)?;
        let full_ev = copy.record(Stream::Restore)?;

        let mut phase_switches = Vec::new();
        let mut cur_dev: Option<i32> = None;
        let mut peak_bytes = 0usize;
        let mut peak_ranks = 0usize;
        let mut seen_ranks = [false; 6];
        let mut steps = 0usize;
        let mut qp_cursor = 0usize;

        loop {
            let active_dev = copy.active_read_device_id();
            let newly_posted = posted_read_regions(&copy, &mut cursors);
            if let Some(dev) = active_dev {
                if cur_dev != Some(dev) {
                    phase_switches.push(dev);
                    cur_dev = Some(dev);
                }
                let expected_reg = if dev == 0 { 0 } else { 2 };
                assert!(
                    newly_posted.iter().all(|&reg| reg == expected_reg),
                    "step {steps}: while GPU {dev} active (reg {expected_reg}), saw cross-GPU READ posts {newly_posted:?}"
                );
            } else {
                assert!(newly_posted.is_empty());
            }

            let bytes_now = copy.outstanding_read_bytes();
            let ranks_now = copy.active_read_ranks();
            assert!(bytes_now <= pacing.max_inflight_read_bytes);
            assert!(ranks_now <= pacing.max_concurrent_read_ranks);
            peak_bytes = peak_bytes.max(bytes_now);
            peak_ranks = peak_ranks.max(ranks_now);

            if copy.completed(full_ev)? {
                break;
            }
            steps += 1;
            assert!(steps < 600, "multi-GPU paced restore did not converge");

            let mut completed_any = false;
            for r in 0..6 {
                if copy.rank_engine(r).outstanding_read_bytes() > 0 {
                    seen_ranks[r] = true;
                    let qp = qp_cursor % copy.rank_engine(r).backend().num_qps();
                    copy.rank_engine_mut(r).backend_mut().complete_qp(qp, false);
                    completed_any = true;
                    break;
                }
            }
            qp_cursor += 1;
            assert!(completed_any, "stalled with incomplete multi-GPU restore");
        }

        assert_eq!(
            phase_switches,
            vec![0, 1],
            "multi-GPU restore must drain GPU 0 completely before switching once to GPU 1"
        );
        assert_eq!(peak_bytes, pacing.max_inflight_read_bytes);
        assert_eq!(peak_ranks, pacing.max_concurrent_read_ranks);
        assert!(seen_ranks.iter().all(|&s| s));
        assert_eq!(copy.active_read_device_id(), None);
        assert_eq!(copy.outstanding_read_bytes(), 0);
        assert_eq!(copy.queued_read_ops_len(), 0);
        assert_eq!(shared.read(0, 0, gpu_len), expected_gpu0);
        assert_eq!(shared.read(2, 0, gpu_len), expected_gpu1);

        // Case C: back-to-back single-GPU small `h2d` calls (GPU 0 direct passthrough, then GPU 1
        // submitted while GPU 0 is still in flight) must serialize GPU 1 behind GPU 0.
        shared.write(0, 0, &vec![0u8; unit]);
        shared.write(2, 0, &vec![0u8; unit]);
        copy.h2d(Stream::Restore, restore_pairs[0].0, restore_pairs[0].1)?;
        assert_eq!(copy.queued_read_ops_len(), 0, "first single-GPU small READ takes direct path");
        assert_eq!(copy.active_read_device_id(), Some(0));
        let c0 = posted_read_regions(&copy, &mut cursors);
        assert!(c0.iter().all(|&reg| reg == 0) && !c0.is_empty());

        copy.h2d(Stream::Restore, restore_pairs[1].0, restore_pairs[1].1)?;
        let c_ev = copy.record(Stream::Restore)?;
        assert_eq!(copy.active_read_device_id(), Some(0));
        assert!(
            copy.queued_read_ops_len() > 0,
            "second GPU must queue while GPU 0 is still in flight"
        );
        assert!(
            posted_read_regions(&copy, &mut cursors).is_empty(),
            "GPU 1 must not post any WR before GPU 0 drains"
        );
        for _ in 0..4 {
            for r in 0..6 {
                for qp in 0..copy.rank_engine(r).backend().num_qps() {
                    copy.rank_engine_mut(r).backend_mut().complete_qp(qp, false);
                }
            }
            if copy.completed(c_ev)? {
                break;
            }
        }
        assert!(copy.completed(c_ev)?);
        assert_eq!(copy.active_read_device_id(), None);
        assert_eq!(shared.read(0, 0, unit), expected_gpu0[..unit]);
        assert_eq!(shared.read(2, 0, unit), expected_gpu1[..unit]);
        assert!(failures.lock().unwrap().is_empty());
        Ok(())
    }

    #[cfg(test)]
    #[test]
    fn read_pacing_error_completion_with_queued_ops_clears_queues_and_never_posts_after_failure()
        -> Result<()>
    {
        let (_dir, fixture) = crate::shared::memory::cpu_stream_fixture()?;
        let library = fixture.load()?;
        let device = Device {
            library: &library,
            id: 0,
        };
        let payload_len = 12 << 20;
        let owner = Rc::new(Allocation::dmabuf_exportable(
            device,
            payload_len,
            crate::shared::memory::TEST,
        )?);
        let ptr = owner.buffer.ptr as u64;
        let weak = Rc::downgrade(&owner);
        let (mut copy, shared, failures) = make_mock_cluster(
            6,
            4 << 20,
            &[(ptr, payload_len, 0, false)],
            vec![Rc::clone(&owner)],
            None,
        )?;
        drop(owner);

        copy.set_read_pacing(ReadPacingConfig {
            max_inflight_read_bytes: 1 << 20,
            max_concurrent_read_ranks: 3,
            max_read_chunk_bytes: 256 << 10,
        })?;
        let chunk = copy.allocate_chunk(payload_len)?;
        let pattern: Vec<u8> = (0..payload_len)
            .map(|i| (i.wrapping_mul(23) ^ 0x6b) as u8)
            .collect();
        shared.write(0, 0, &pattern);
        copy.d2h(
            Stream::Store,
            DeviceRange {
                addr: ptr,
                bytes: payload_len,
            },
            HostRange {
                chunk: chunk.id,
                offset: 0,
                bytes: payload_len,
            },
        )?;
        copy.release_barrier(Stream::Store)?;

        // Manual completion + MidChainError on rank 1 so wave 1 posts normally across ranks 0..2
        // while ranks 3..5 stay queued, and rank 1 emits an error CQE on the next poll.
        for r in 0..6 {
            copy.rank_engine_mut(r).backend_mut().auto_execute_on_post = false;
        }
        let rank1_qps = copy.rank_engine(1).backend().num_qps();
        for qp_idx in 0..rank1_qps {
            copy.rank_engine_mut(1)
                .backend_mut()
                .push_fault(MockFault::MidChainError {
                    qp_idx,
                    fail_index: 0,
                    status: 12,
                    garbage_opcode: 0xdead_beef,
                });
        }
        shared.write(0, 0, &vec![0u8; payload_len]);

        copy.h2d(
            Stream::Restore,
            HostRange {
                chunk: chunk.id,
                offset: 0,
                bytes: payload_len,
            },
            DeviceRange {
                addr: ptr,
                bytes: payload_len,
            },
        )?;
        let ev = copy.record(Stream::Restore)?;
        assert_eq!(copy.active_read_ranks(), 3);
        assert!(copy.queued_read_ops_len() > 0);

        let read_posts = |c: &RemoteArenaCopyEngine<'_, MockRemoteArenaBackend>| -> Vec<usize> {
            (0..6)
                .map(|r| {
                    c.rank_engine(r)
                        .backend()
                        .posted_local_regions
                        .iter()
                        .filter(|&&(op, _)| op == RemoteArenaOpcode::Read)
                        .count()
                })
                .collect()
        };
        let posts_before = read_posts(&copy);
        assert!(posts_before[0..3].iter().all(|&n| n > 0));
        assert_eq!(
            &posts_before[3..6],
            &[0, 0, 0],
            "ranks 3..5 must remain strictly queued before poll"
        );

        // Retire success CQEs on rank 0 BEFORE rank 1's error CQE in the same `poll_all_ranks`
        // pass to verify error handling aborts BEFORE `pump_paced_reads()` can refill anything.
        let rank0_qps = copy.rank_engine(0).backend().num_qps();
        for qp in 0..rank0_qps {
            copy.rank_engine_mut(0).backend_mut().complete_qp(qp, false);
        }

        assert!(
            copy.completed(ev).is_err(),
            "error completion on rank 1 must fail closed"
        );
        assert!(copy.is_terminal());
        assert!(copy.is_drain_quiescent());
        assert_eq!(copy.queued_read_ops_len(), 0);
        assert_eq!(copy.active_read_device_id(), None);
        assert_eq!(
            read_posts(&copy),
            posts_before,
            "fail_all_ranks must never post queued READ ops after an error completion"
        );
        for r in 0..6 {
            assert!(copy.rank_engine(r).is_terminal());
            assert!(copy.rank_engine(r).backend().destroyed);
        }
        assert!(
            copy.h2d(
                Stream::Restore,
                HostRange {
                    chunk: chunk.id,
                    offset: 0,
                    bytes: 4096,
                },
                DeviceRange {
                    addr: ptr,
                    bytes: 4096,
                },
            )
            .is_err()
        );
        assert_eq!(read_posts(&copy), posts_before);
        assert!(!failures.lock().unwrap().is_empty());
        drop(copy);
        assert!(
            weak.upgrade().is_none(),
            "quiescent drain after error completion must release device owners"
        );
        Ok(())
    }

    #[cfg(test)]
    #[test]
    fn read_pacing_wait_honors_budget_expiry_while_progress_arrives_and_barrier_drains()
        -> Result<()>
    {
        // With `auto_execute_on_post = true`, every `poll_all_ranks()` retires a wave and refills
        // the next (`made_progress == true`). With `budget_ns == 0`, `wait()` must check the
        // deadline BEFORE `continue` and return `Ok(false)` after at most one poll instead of
        // running through all remaining waves past its budget (N1).
        let gpu_base = 0xb000_0000u64;
        let payload_len = 12 << 20;
        let (mut copy, shared, failures) = make_mock_cluster(
            6,
            4 << 20,
            &[(gpu_base, payload_len, 0, false)],
            Vec::new(),
            None,
        )?;
        copy.set_read_pacing(ReadPacingConfig {
            max_inflight_read_bytes: 1 << 20,
            max_concurrent_read_ranks: 3,
            max_read_chunk_bytes: 256 << 10,
        })?;
        let chunk = copy.allocate_chunk(payload_len)?;
        let expected: Vec<u8> = (0..payload_len)
            .map(|i| (i.wrapping_mul(47) ^ (i >> 10) ^ 0x91) as u8)
            .collect();
        shared.write(0, 0, &expected);
        copy.d2h(
            Stream::Store,
            DeviceRange {
                addr: gpu_base,
                bytes: payload_len,
            },
            HostRange {
                chunk: chunk.id,
                offset: 0,
                bytes: payload_len,
            },
        )?;
        copy.release_barrier(Stream::Store)?;

        shared.write(0, 0, &vec![0u8; payload_len]);
        copy.h2d(
            Stream::Restore,
            HostRange {
                chunk: chunk.id,
                offset: 0,
                bytes: payload_len,
            },
            DeviceRange {
                addr: gpu_base,
                bytes: payload_len,
            },
        )?;
        let ev = copy.record(Stream::Restore)?;
        let queued_before = copy.queued_read_ops_len();
        assert!(queued_before > 8, "expected multi-wave queued READ ops");

        let done = copy.wait(ev, 0)?;
        assert!(
            !done,
            "wait(ev, 0) must return Ok(false) at deadline even when poll_all_ranks made progress"
        );
        let queued_after_wait = copy.queued_read_ops_len();
        assert!(
            queued_after_wait < queued_before,
            "first poll must still advance one paced wave (before={queued_before}, after={queued_after_wait})"
        );
        assert!(
            queued_after_wait > 0,
            "wait(ev, 0) must stop after one poll while pieces remain queued"
        );

        // Subsequent release_barrier must drain every remaining wave cleanly and restore exact data.
        copy.release_barrier(Stream::Restore)?;
        assert_eq!(copy.queued_read_ops_len(), 0);
        assert_eq!(copy.outstanding_read_bytes(), 0);
        assert!(copy.completed(ev)?);
        assert_eq!(shared.read(0, 0, payload_len), expected);
        assert!(failures.lock().unwrap().is_empty());
        Ok(())
    }

    #[cfg(test)]
    #[test]
    fn read_pacing_drop_with_queued_ops_drains_or_times_out_without_posting_queued_ranks()
        -> Result<()>
    {
        const HANG: Duration = Duration::from_secs(30);
        let (_dir, fixture) = crate::shared::memory::cpu_stream_fixture()?;
        let library = fixture.load()?;
        let device = Device {
            library: &library,
            id: 0,
        };
        let payload_len: usize = 12 << 20;
        let expected: Vec<u8> = (0..payload_len)
            .map(|i| (i.wrapping_mul(59) ^ (i >> 9) ^ 0x4e) as u8)
            .collect();
        let pacing = ReadPacingConfig {
            max_inflight_read_bytes: 1 << 20,
            max_concurrent_read_ranks: 3,
            max_read_chunk_bytes: 256 << 10,
        };

        // Case A: Healthy engine dropped while READ pieces remain queued drains all queued waves
        // cleanly via Drop's release_barrier and releases device owners.
        {
            let owner = Rc::new(Allocation::dmabuf_exportable(
                device,
                payload_len,
                crate::shared::memory::TEST,
            )?);
            let ptr = owner.buffer.ptr as u64;
            let weak = Rc::downgrade(&owner);
            let (mut copy, shared, failures) = make_mock_cluster(
                6,
                4 << 20,
                &[(ptr, payload_len, 0, false)],
                vec![Rc::clone(&owner)],
                None,
            )?;
            drop(owner);
            copy.set_read_pacing(pacing)?;
            let chunk = copy.allocate_chunk(payload_len)?;
            shared.write(0, 0, &expected);
            copy.d2h(
                Stream::Store,
                DeviceRange {
                    addr: ptr,
                    bytes: payload_len,
                },
                HostRange {
                    chunk: chunk.id,
                    offset: 0,
                    bytes: payload_len,
                },
            )?;
            copy.release_barrier(Stream::Store)?;

            shared.write(0, 0, &vec![0u8; payload_len]);
            copy.h2d(
                Stream::Restore,
                HostRange {
                    chunk: chunk.id,
                    offset: 0,
                    bytes: payload_len,
                },
                DeviceRange {
                    addr: ptr,
                    bytes: payload_len,
                },
            )?;
            assert!(copy.queued_read_ops_len() > 0);
            drop(copy);
            assert!(weak.upgrade().is_none());
            assert!(failures.lock().unwrap().is_empty());
            assert_eq!(shared.read(0, 0, payload_len), expected);
        }

        // Case B: Hung rank dropped while ranks 3..5 remain queued times out promptly, cascades
        // quiescent #408 drain, releases device owners, and never posts/DMAs queued ranks 3..5.
        {
            let owner = Rc::new(Allocation::dmabuf_exportable(
                device,
                payload_len,
                crate::shared::memory::TEST,
            )?);
            let ptr = owner.buffer.ptr as u64;
            let weak = Rc::downgrade(&owner);
            let (mut copy, shared, failures) = make_mock_cluster(
                6,
                4 << 20,
                &[(ptr, payload_len, 0, false)],
                vec![Rc::clone(&owner)],
                None,
            )?;
            drop(owner);
            copy.set_read_pacing(pacing)?;
            copy.set_barrier_timeout(Duration::from_millis(15));
            let chunk = copy.allocate_chunk(payload_len)?;
            shared.write(0, 0, &expected);
            copy.d2h(
                Stream::Store,
                DeviceRange {
                    addr: ptr,
                    bytes: payload_len,
                },
                HostRange {
                    chunk: chunk.id,
                    offset: 0,
                    bytes: payload_len,
                },
            )?;
            copy.release_barrier(Stream::Store)?;

            for r in 0..6 {
                copy.rank_engine_mut(r).backend_mut().auto_execute_on_post = false;
            }
            shared.write(0, 0, &vec![0u8; payload_len]);
            copy.h2d(
                Stream::Restore,
                HostRange {
                    chunk: chunk.id,
                    offset: 0,
                    bytes: payload_len,
                },
                DeviceRange {
                    addr: ptr,
                    bytes: payload_len,
                },
            )?;
            assert!(copy.queued_read_ops_len() > 0);
            let started = Instant::now();
            drop(copy);
            assert!(started.elapsed() < HANG);
            assert!(
                weak.upgrade().is_none(),
                "quiescent drain on drop timeout must release device owners"
            );
            assert!(failures
                .lock()
                .unwrap()
                .iter()
                .any(|msg| msg.contains("release_barrier timed out after 15 ms")));
            assert!(
                shared.read(0, 6 << 20, 6 << 20).iter().all(|&b| b == 0),
                "queued stripes for ranks 3..5 must never be posted or written after drop timeout"
            );
        }

        // Case C: Hung rank + DropMarkerFlush (unproven quiescence) on drop with queued ops exits
        // promptly, retains device owners via mem::forget, and never posts queued ranks 3..5.
        {
            let owner = Rc::new(Allocation::dmabuf_exportable(
                device,
                payload_len,
                crate::shared::memory::TEST,
            )?);
            let ptr = owner.buffer.ptr as u64;
            let weak = Rc::downgrade(&owner);
            let (mut copy, shared, _failures) = make_mock_cluster(
                6,
                4 << 20,
                &[(ptr, payload_len, 0, false)],
                vec![Rc::clone(&owner)],
                None,
            )?;
            drop(owner);
            copy.set_read_pacing(pacing)?;
            copy.set_barrier_timeout(Duration::from_millis(15));
            let chunk = copy.allocate_chunk(payload_len)?;
            shared.write(0, 0, &expected);
            copy.d2h(
                Stream::Store,
                DeviceRange {
                    addr: ptr,
                    bytes: payload_len,
                },
                HostRange {
                    chunk: chunk.id,
                    offset: 0,
                    bytes: payload_len,
                },
            )?;
            copy.release_barrier(Stream::Store)?;

            for r in 0..6 {
                copy.rank_engine_mut(r).backend_mut().auto_execute_on_post = false;
            }
            copy.rank_engine_mut(0)
                .backend_mut()
                .push_fault(MockFault::DropMarkerFlush { qp_idx: 0 });
            shared.write(0, 0, &vec![0u8; payload_len]);
            copy.h2d(
                Stream::Restore,
                HostRange {
                    chunk: chunk.id,
                    offset: 0,
                    bytes: payload_len,
                },
                DeviceRange {
                    addr: ptr,
                    bytes: payload_len,
                },
            )?;
            assert!(copy.queued_read_ops_len() > 0);
            let started = Instant::now();
            drop(copy);
            assert!(started.elapsed() < HANG);
            assert!(
                weak.upgrade().is_some(),
                "unproven quiescence on drop with queued ops must retain device owners"
            );
            assert!(
                shared.read(0, 6 << 20, 6 << 20).iter().all(|&b| b == 0),
                "queued stripes for ranks 3..5 must remain untouched after unproven drop"
            );
        }
        Ok(())
    }

    #[test]
    fn derive_idle_read_pacing_tracks_port_rate_ratios_and_safe_fallbacks() {
        // Raptor (400G) + 100G Sparks across 3/4/6-rank clusters -> 3 concurrent ranks (300G <= 75% of 400G).
        for n_ranks in [3usize, 4, 6] {
            let peers = vec![Some(100_000); n_ranks];
            let cfg = derive_idle_read_pacing(Some(400_000), &peers);
            assert_eq!(cfg.max_concurrent_read_ranks, 3, "n_ranks={n_ranks}");
            assert_eq!(cfg.max_inflight_read_bytes, DEFAULT_READ_PACING.max_inflight_read_bytes);
            assert_eq!(cfg.max_read_chunk_bytes, DEFAULT_READ_PACING.max_read_chunk_bytes);
        }

        // 400G coordinator + 200G Sparks PCIe Gen5 x4 bound (126.031 Gb/s) -> 2 ranks (252G <= 300G).
        assert_eq!(
            derive_idle_read_pacing(Some(400_000), &[Some(126_031); 6]).max_concurrent_read_ranks,
            2
        );
        // 400G coordinator + 200G peers -> 1 rank (200G <= 300G, avoids 2x200G=400G saturation).
        assert_eq!(
            derive_idle_read_pacing(Some(400_000), &[Some(200_000); 4]).max_concurrent_read_ranks,
            1
        );
        // 200G coordinator + 100G Sparks -> 1 rank (100G <= 150G, avoids 2x100G=200G saturation).
        assert_eq!(
            derive_idle_read_pacing(Some(200_000), &[Some(100_000); 4]).max_concurrent_read_ranks,
            1
        );
        // 200G coordinator + 50G peers -> 3 ranks (150G == 75% of 200G).
        assert_eq!(
            derive_idle_read_pacing(Some(200_000), &[Some(50_000); 6]).max_concurrent_read_ranks,
            3
        );
        // 800G coordinator + 100G Sparks -> 6 ranks (600G == 75% of 800G).
        assert_eq!(
            derive_idle_read_pacing(Some(800_000), &[Some(100_000); 6]).max_concurrent_read_ranks,
            6
        );
        // Equal or slower coordinator always allows at least 1 rank to make progress.
        assert_eq!(
            derive_idle_read_pacing(Some(100_000), &[Some(100_000); 4]).max_concurrent_read_ranks,
            1
        );
        assert_eq!(
            derive_idle_read_pacing(Some(100_000), &[Some(400_000); 2]).max_concurrent_read_ranks,
            1
        );
        // Heterogeneous peers use the fastest peer's egress rate conservatively.
        assert_eq!(
            derive_idle_read_pacing(
                Some(400_000),
                &[Some(100_000), Some(100_000), Some(200_000), Some(100_000)]
            )
            .max_concurrent_read_ranks,
            1
        );

        // Missing, zero, empty, or partial peer rates fall back cleanly to DEFAULT_READ_PACING.
        assert_eq!(derive_idle_read_pacing(None, &[Some(100_000); 4]), DEFAULT_READ_PACING);
        assert_eq!(derive_idle_read_pacing(Some(0), &[Some(100_000); 4]), DEFAULT_READ_PACING);
        assert_eq!(derive_idle_read_pacing(Some(400_000), &[]), DEFAULT_READ_PACING);
        assert_eq!(
            derive_idle_read_pacing(Some(400_000), &[Some(100_000), None, Some(100_000)]),
            DEFAULT_READ_PACING
        );
        assert_eq!(
            derive_idle_read_pacing(Some(400_000), &[Some(100_000), Some(0)]),
            DEFAULT_READ_PACING
        );
    }

    #[test]
    fn effective_read_pacing_scales_dedicated_shared_and_congested_tiers() {
        // 400G coordinator + 100G Sparks (idle = 3 ranks, 4 MiB inflight, 512 KiB chunks).
        assert_eq!(
            effective_read_pacing(DEFAULT_READ_PACING, SharedPortState::Dedicated),
            DEFAULT_READ_PACING
        );
        assert_eq!(
            effective_read_pacing(DEFAULT_READ_PACING, SharedPortState::SharedActive),
            ReadPacingConfig {
                max_inflight_read_bytes: 256 * 1024,
                max_concurrent_read_ranks: 1,
                max_read_chunk_bytes: 128 * 1024,
            }
        );
        assert_eq!(
            effective_read_pacing(DEFAULT_READ_PACING, SharedPortState::Congested),
            ReadPacingConfig {
                max_inflight_read_bytes: 128 * 1024,
                max_concurrent_read_ranks: 1,
                max_read_chunk_bytes: 128 * 1024,
            }
        );

        // 800G coordinator + 100G Sparks (idle = 6 ranks, 4 MiB inflight, 512 KiB chunks).
        let idle_800g = derive_idle_read_pacing(Some(800_000), &[Some(100_000); 6]);
        assert_eq!(idle_800g.max_concurrent_read_ranks, 6);
        assert_eq!(
            effective_read_pacing(idle_800g, SharedPortState::SharedActive),
            ReadPacingConfig {
                max_inflight_read_bytes: 512 * 1024,
                max_concurrent_read_ranks: 2,
                max_read_chunk_bytes: 128 * 1024,
            }
        );
        assert_eq!(
            effective_read_pacing(idle_800g, SharedPortState::Congested),
            ReadPacingConfig {
                max_inflight_read_bytes: 128 * 1024,
                max_concurrent_read_ranks: 1,
                max_read_chunk_bytes: 128 * 1024,
            }
        );

        // Never exceeds idle_inflight or idle_chunk even on smaller custom configs.
        let tiny = ReadPacingConfig {
            max_inflight_read_bytes: 64 * 1024,
            max_concurrent_read_ranks: 1,
            max_read_chunk_bytes: 64 * 1024,
        };
        assert_eq!(effective_read_pacing(tiny, SharedPortState::SharedActive), tiny);
        assert_eq!(effective_read_pacing(tiny, SharedPortState::Congested), tiny);
    }

    #[test]
    fn shared_port_pressure_throttles_fast_path_mid_restore_and_recovers_byte_exact() -> Result<()> {
        let total_bytes = 6 * REMOTE_ARENA_STRIPE_BYTES; // 12 MiB across 6 ranks (1 stripe/rank)
        let (mut copy, shared, _failures) = make_mock_cluster_with_retained(
            6,
            2 * REMOTE_ARENA_STRIPE_BYTES,
            &[(0x1000_0000, total_bytes, 0, false)],
            vec![],
            vec![],
            None,
        )?;
        let chunk = copy.allocate_chunk(total_bytes)?;
        let pattern: Vec<u8> = (0..total_bytes).map(|i| ((i * 29 + 7) & 0xff) as u8).collect();
        shared.write(0, 0, &pattern);

        // Store full 12 MiB to Spark ranks first.
        copy.d2h(
            Stream::Store,
            DeviceRange { addr: 0x1000_0000, bytes: total_bytes },
            HostRange { chunk: chunk.id, offset: 0, bytes: total_bytes },
        )?;
        copy.release_barrier(Stream::Store)?;

        // Pause backend auto-execution so we can observe exact in-flight rank & byte envelopes.
        for r in 0..6 {
            copy.rank_engine_mut(r).backend_mut().auto_execute_on_post = false;
        }
        let pressure = Arc::new(SharedPortPressure::new(SharedPortState::SharedActive));
        copy.set_port_pressure(Arc::clone(&pressure));
        assert_eq!(copy.shared_port_state(), SharedPortState::SharedActive);

        let complete_rank = |copy: &mut RemoteArenaCopyEngine<'_, MockRemoteArenaBackend>, r: usize| {
            let nq = copy.rank_engine(r).backend().num_qps();
            for qp in 0..nq {
                copy.rank_engine_mut(r).backend_mut().complete_qp(qp, false);
            }
        };

        // 1) Fast-path bypass check: a 3 MiB multi-rank restore would fit under Dedicated (3 ranks,
        //    4 MiB), but under SharedActive (1 rank, 256 KiB inflight, 128 KiB chunks) MUST enter
        //    the paced queue at <= 1 rank / <= 256 KiB.
        shared.write(0, 0, &vec![0u8; total_bytes]);
        copy.h2d(
            Stream::Restore,
            HostRange { chunk: chunk.id, offset: 0, bytes: 3 * 1024 * 1024 },
            DeviceRange { addr: 0x1000_0000, bytes: 3 * 1024 * 1024 },
        )?;
        assert_eq!(copy.active_read_ranks(), 1);
        assert!(copy.outstanding_read_bytes() <= 256 * 1024);
        assert!(copy.queued_read_ops_len() > 0);
        let ev1 = copy.record(Stream::Restore)?;
        while !copy.completed(ev1)? {
            assert!(copy.active_read_ranks() <= 1);
            assert!(copy.outstanding_read_bytes() <= 256 * 1024);
            for r in 0..6 {
                complete_rank(&mut copy, r);
            }
        }
        assert_eq!(shared.read(0, 0, 3 * 1024 * 1024), pattern[..3 * 1024 * 1024]);

        // 2) Mid-restore dynamic tightening: start Dedicated (3 active ranks, 4 MiB in flight,
        //    512 KiB queued chunks), then flip to Congested (1 rank, 128 KiB cap) mid-flight and
        //    confirm excess ranks drain down cleanly to <= 1 rank (issuing already-queued 512 KiB
        //    ops strictly one at a time via the oversized-alone path) and complete byte-exact!
        pressure.set(SharedPortState::Dedicated);
        shared.write(0, 0, &vec![0u8; total_bytes]);
        copy.h2d(
            Stream::Restore,
            HostRange { chunk: chunk.id, offset: 0, bytes: total_bytes },
            DeviceRange { addr: 0x1000_0000, bytes: total_bytes },
        )?;
        assert_eq!(copy.active_read_ranks(), 3);
        assert!(copy.outstanding_read_bytes() <= 4 * 1024 * 1024);
        let ev2 = copy.record(Stream::Restore)?;

        // Flip to Congested mid-restore, then retire active ranks one at a time to confirm
        // excess active ranks drain down to <= 1 WITHOUT refilling while active_ranks > 1.
        pressure.set(SharedPortState::Congested);
        let active_initial: Vec<usize> = (0..6)
            .filter(|&r| copy.rank_engine(r).outstanding_read_bytes() > 0)
            .collect();
        assert_eq!(active_initial.len(), 3);
        complete_rank(&mut copy, active_initial[0]);
        assert!(!copy.completed(ev2)?);
        assert_eq!(
            copy.active_read_ranks(),
            2,
            "excess active ranks must drain from 3 -> 2 without refilling"
        );
        complete_rank(&mut copy, active_initial[1]);
        assert!(!copy.completed(ev2)?);
        assert_eq!(
            copy.active_read_ranks(),
            1,
            "excess active ranks must drain from 2 -> 1 without exceeding Congested cap"
        );
        complete_rank(&mut copy, active_initial[2]);
        let mut saw_congested_refill = false;
        while !copy.completed(ev2)? {
            assert!(
                copy.active_read_ranks() <= 1,
                "active ranks {} exceeded Congested cap 1",
                copy.active_read_ranks()
            );
            assert!(
                copy.outstanding_read_bytes() <= 512 * 1024,
                "inflight bytes {} exceeded Congested cap 512 KiB",
                copy.outstanding_read_bytes()
            );
            if copy.active_read_ranks() == 1 {
                saw_congested_refill = true;
            }
            for r in 0..6 {
                complete_rank(&mut copy, r);
            }
        }
        assert!(saw_congested_refill);
        assert_eq!(shared.read(0, 0, total_bytes), pattern);

        // 3) Recovery back to Dedicated restores full 3-rank concurrency immediately.
        pressure.set(SharedPortState::Dedicated);
        copy.h2d(
            Stream::Restore,
            HostRange { chunk: chunk.id, offset: 0, bytes: total_bytes },
            DeviceRange { addr: 0x1000_0000, bytes: total_bytes },
        )?;
        assert_eq!(copy.active_read_ranks(), 3);
        let ev3 = copy.record(Stream::Restore)?;
        while !copy.completed(ev3)? {
            for r in 0..6 {
                complete_rank(&mut copy, r);
            }
        }
        assert_eq!(shared.read(0, 0, total_bytes), pattern);
        Ok(())
    }

    #[test]
    fn shared_port_throttled_restore_fails_closed_on_lost_spark_without_refill() -> Result<()> {
        let total_bytes = 6 * REMOTE_ARENA_STRIPE_BYTES; // 12 MiB across 6 ranks
        let read_posts = |c: &RemoteArenaCopyEngine<'_, MockRemoteArenaBackend>| -> Vec<usize> {
            (0..6)
                .map(|r| {
                    c.rank_engine(r)
                        .backend()
                        .posted_local_regions
                        .iter()
                        .filter(|&&(op, _)| op == RemoteArenaOpcode::Read)
                        .count()
                })
                .collect()
        };

        // Case 1: Restore starts throttled under SharedActive (1 rank, 256 KiB inflight, 128 KiB
        // chunks), escalates to Congested, and the active Spark rank fails with an RDMA error CQE.
        {
            let (mut copy, shared, _failures) = make_mock_cluster_with_retained(
                6,
                2 * REMOTE_ARENA_STRIPE_BYTES,
                &[(0x1000_0000, total_bytes, 0, false)],
                vec![],
                vec![],
                None,
            )?;
            let chunk = copy.allocate_chunk(total_bytes)?;
            let pattern: Vec<u8> = (0..total_bytes).map(|i| ((i * 17 + 3) & 0xff) as u8).collect();
            shared.write(0, 0, &pattern);
            copy.d2h(
                Stream::Store,
                DeviceRange { addr: 0x1000_0000, bytes: total_bytes },
                HostRange { chunk: chunk.id, offset: 0, bytes: total_bytes },
            )?;
            copy.release_barrier(Stream::Store)?;

            for r in 0..6 {
                copy.rank_engine_mut(r).backend_mut().auto_execute_on_post = false;
            }
            for qp_idx in 0..copy.rank_engine(0).backend().num_qps() {
                copy.rank_engine_mut(0)
                    .backend_mut()
                    .push_fault(MockFault::MidChainError {
                        qp_idx,
                        fail_index: 0,
                        status: 12,
                        garbage_opcode: 0xdead_beef,
                    });
            }
            let pressure = Arc::new(SharedPortPressure::new(SharedPortState::SharedActive));
            copy.set_port_pressure(Arc::clone(&pressure));

            copy.h2d(
                Stream::Restore,
                HostRange { chunk: chunk.id, offset: 0, bytes: total_bytes },
                DeviceRange { addr: 0x1000_0000, bytes: total_bytes },
            )?;
            let ev = copy.record(Stream::Restore)?;
            assert_eq!(copy.active_read_ranks(), 1);
            assert!(copy.outstanding_read_bytes() <= 256 * 1024);
            assert!(copy.queued_read_ops_len() > 0);
            let posts_before = read_posts(&copy);
            assert!(posts_before[0] > 0);
            assert_eq!(&posts_before[1..6], &[0, 0, 0, 0, 0]);

            // Escalate to Congested and poll rank 0's error CQE (lost Spark) mid-restore.
            pressure.set(SharedPortState::Congested);
            assert!(copy.completed(ev).is_err(), "lost Spark while throttled must fail closed");
            assert!(copy.is_terminal());
            assert!(copy.is_drain_quiescent());
            assert_eq!(copy.active_read_ranks(), 0);
            assert_eq!(copy.queued_read_ops_len(), 0);
            assert_eq!(copy.active_read_device_id(), None);
            assert_eq!(
                read_posts(&copy),
                posts_before,
                "queued ops on idle ranks must never be posted after error while throttled"
            );
            for r in 0..6 {
                assert!(copy.rank_engine(r).is_terminal());
                assert!(copy.rank_engine(r).backend().destroyed);
            }
            assert!(
                copy.h2d(
                    Stream::Restore,
                    HostRange { chunk: chunk.id, offset: 0, bytes: 4096 },
                    DeviceRange { addr: 0x1000_0000, bytes: 4096 },
                )
                .is_err()
            );
        }

        // Case 2: Restore starts Dedicated (3 active ranks), tightens mid-flight to Congested so
        // excess ranks are draining, and a draining rank fails while rank 0 succeeds.
        {
            let (mut copy, shared, _failures) = make_mock_cluster_with_retained(
                6,
                2 * REMOTE_ARENA_STRIPE_BYTES,
                &[(0x1000_0000, total_bytes, 0, false)],
                vec![],
                vec![],
                None,
            )?;
            let chunk = copy.allocate_chunk(total_bytes)?;
            let pattern: Vec<u8> = (0..total_bytes).map(|i| ((i * 19 + 5) & 0xff) as u8).collect();
            shared.write(0, 0, &pattern);
            copy.d2h(
                Stream::Store,
                DeviceRange { addr: 0x1000_0000, bytes: total_bytes },
                HostRange { chunk: chunk.id, offset: 0, bytes: total_bytes },
            )?;
            copy.release_barrier(Stream::Store)?;

            for r in 0..6 {
                copy.rank_engine_mut(r).backend_mut().auto_execute_on_post = false;
            }
            for qp_idx in 0..copy.rank_engine(1).backend().num_qps() {
                copy.rank_engine_mut(1)
                    .backend_mut()
                    .push_fault(MockFault::MidChainError {
                        qp_idx,
                        fail_index: 0,
                        status: 12,
                        garbage_opcode: 0xdead_beef,
                    });
            }
            let pressure = Arc::new(SharedPortPressure::new(SharedPortState::Dedicated));
            copy.set_port_pressure(Arc::clone(&pressure));

            copy.h2d(
                Stream::Restore,
                HostRange { chunk: chunk.id, offset: 0, bytes: total_bytes },
                DeviceRange { addr: 0x1000_0000, bytes: total_bytes },
            )?;
            let ev = copy.record(Stream::Restore)?;
            assert_eq!(copy.active_read_ranks(), 3);
            let posts_before = read_posts(&copy);
            assert_eq!(&posts_before[3..6], &[0, 0, 0]);

            pressure.set(SharedPortState::Congested);
            for qp in 0..copy.rank_engine(0).backend().num_qps() {
                copy.rank_engine_mut(0).backend_mut().complete_qp(qp, false);
            }
            assert!(
                copy.completed(ev).is_err(),
                "error on draining rank during mid-restore throttle must fail closed"
            );
            assert!(copy.is_terminal());
            assert!(copy.is_drain_quiescent());
            assert_eq!(copy.active_read_ranks(), 0);
            assert_eq!(copy.queued_read_ops_len(), 0);
            assert_eq!(read_posts(&copy), posts_before);
            for r in 0..6 {
                assert!(copy.rank_engine(r).is_terminal());
                assert!(copy.rank_engine(r).backend().destroyed);
            }
        }

        Ok(())
    }

}
