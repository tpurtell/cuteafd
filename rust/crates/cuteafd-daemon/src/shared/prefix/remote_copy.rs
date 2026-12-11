//! One-sided RC RDMA Spark prefix-tier copy engine (`RemoteArenaCopyEngine`, RFC #425 R2 §§ 3, 4a, 7 M2b).
//!
//! Moves prefix snapshot pages and marks directly between GPUDirect dma-buf registered GPU VRAM
//! allocations and 2 MiB-striped Spark RAM arenas via per-rank [`RemoteArenaEngine`] (`kv` QP sets):
//! - Splits every extent at both `Regions` allocation boundaries and 2 MiB stripe boundaries taken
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
    REMOTE_ARENA_STRIPE_BYTES,
};
use cuteafd_ffi::remote_arena::RemoteArenaOpcode;
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary};
use cuteafd_hostcache::copy::{CopyEngine, DeviceRange, Event, Stream};
use cuteafd_hostcache::pool::{HostChunk, HostRange, PinnedMemory};
use cuteafd_transport::remote_arena::{
    NativeArenaContext, NativeRemoteArenaBackend, RemoteArenaBackend, RemoteArenaEngine,
    TransferId, TransferOp,
};
use std::collections::VecDeque;
use std::ffi::c_void;
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Default upper bound for [`CopyEngine::release_barrier`] waiting on live Spark CQEs before
/// escalating to `#408` terminal drain (`10 * REMOTE_ARENA_DRAIN_BOUND_MS` = 5 s).
pub(crate) const DEFAULT_RELEASE_BARRIER_TIMEOUT: Duration =
    Duration::from_millis(REMOTE_ARENA_DRAIN_BOUND_MS * 10);
/// Hard ceiling on configurable release-barrier deadlines so callers cannot disable the bound.
pub(crate) const MAX_RELEASE_BARRIER_TIMEOUT: Duration = Duration::from_secs(60);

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
pub(crate) fn dmabuf_export_align() -> Result<usize> {
    // SAFETY: `sysconf(_SC_PAGESIZE)` has no safety preconditions.
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as isize;
    validate_dmabuf_host_page_size(page)
}

/// Validates that `buffer` is non-null, nonzero, and host-page-aligned in both base and length
/// for GPUDirect dma-buf MR export (RFC #425 R2 B2, `native.cc:4716-4720`).
pub(crate) fn validate_dmabuf_export_buffer(buffer: CuteafdDeviceBuffer) -> Result<()> {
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
pub(crate) struct RegisteredDeviceRegion {
    pub buffer: CuteafdDeviceBuffer,
    /// RO=0 MR (`IBV_ACCESS_LOCAL_WRITE`) used for `RDMA_READ` landings and fallback writes.
    pub read_landing_region: u32,
    /// MR used for `RDMA_WRITE` source reads (RO=1 when negotiated, else `read_landing_region`).
    pub write_source_region: u32,
}

/// One Spark rank's connected `kv` QP set and committed KV arena descriptor.
pub(crate) struct RemoteRankEndpoint<B: RemoteArenaBackend = NativeRemoteArenaBackend> {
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
pub(crate) struct RemoteArenaCopyEngine<'a, B: RemoteArenaBackend = NativeRemoteArenaBackend> {
    regions: Regions,
    /// Sorted in lockstep with `regions.buffers` by `buffer.ptr as u64`.
    device_regions: Vec<RegisteredDeviceRegion>,
    ranks: Vec<RemoteRankEndpoint<B>>,
    rank_arena_bytes: u64,
    chunks: Vec<Option<VirtualChunk>>,
    next_flat_offset: u64,
    started: Instant,
    barrier_timeout: Duration,
    submissions: u64,
    issue_seq: u64,
    stream_last_seq: [u64; 2],
    stream_transfers: [VecDeque<PendingTransfer>; 2],
    terminal: TerminalState,
    /// Reusable scratch buffers to keep hot-path submissions allocation-light.
    routed: Vec<(usize, HostRange, CuteafdDeviceBuffer)>,
    stripes: Vec<StripeSlice>,
    per_rank_ops: Vec<Vec<TransferOp>>,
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
pub(crate) struct PreRegisteredNativeDeviceRegions<'a> {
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
    pub(crate) fn register_native_device_regions(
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
    pub(crate) fn from_preregistered_native(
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
    pub(crate) fn from_registered(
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

        let num_ranks = ranks.len();
        Ok(Self {
            regions,
            device_regions,
            ranks,
            rank_arena_bytes,
            chunks: Vec::new(),
            next_flat_offset: 0,
            started: Instant::now(),
            barrier_timeout: DEFAULT_RELEASE_BARRIER_TIMEOUT,
            submissions: 0,
            issue_seq: 0,
            stream_last_seq: [0; 2],
            stream_transfers: [VecDeque::new(), VecDeque::new()],
            terminal: TerminalState::Active,
            routed: Vec::new(),
            stripes: Vec::new(),
            per_rank_ops: (0..num_ranks).map(|_| Vec::new()).collect(),
            owners,
            retained,
            mr_cleanup: None,
            context_guard: None,
            telemetry_guard: None,
        })
    }

    pub(crate) fn set_telemetry_guard(
        &mut self,
        guard: crate::shared::memory_report::reconcile::RemoteArenaTelemetryGuard,
    ) {
        self.telemetry_guard = Some(guard);
    }

    pub(crate) fn num_ranks(&self) -> usize {
        self.ranks.len()
    }

    pub(crate) fn total_cluster_bytes(&self) -> u64 {
        (self.ranks.len() as u64).saturating_mul(self.rank_arena_bytes)
    }

    pub(crate) fn is_terminal(&self) -> bool {
        !matches!(self.terminal, TerminalState::Active)
    }

    pub(crate) fn is_drain_quiescent(&self) -> bool {
        matches!(self.terminal, TerminalState::Quiescent { .. })
    }

    #[cfg(test)]
    pub(crate) fn set_barrier_timeout(&mut self, timeout: Duration) {
        self.barrier_timeout = timeout.min(MAX_RELEASE_BARRIER_TIMEOUT);
    }

    #[cfg(test)]
    pub(crate) fn rank_engine_mut(&mut self, rank_idx: usize) -> &mut RemoteArenaEngine<B> {
        &mut self.ranks[rank_idx].engine
    }

    #[cfg(test)]
    pub(crate) fn rank_engine(&self, rank_idx: usize) -> &RemoteArenaEngine<B> {
        &self.ranks[rank_idx].engine
    }

    /// Passive owner inventory: Spark RAM lives on the Spark workers, so the coordinator owns
    /// zero local pinned prefix slabs here — only its small host tracking containers.
    pub(crate) fn allocation_receipts(
        &self,
        inventory: &mut crate::shared::memory::receipts::Inventory<'_>,
        name: &str,
    ) -> Result<()> {
        inventory.host(&format!("{name}.device_regions"), &self.device_regions)?;
        inventory.host(&format!("{name}.chunks"), &self.chunks)?;
        inventory.host(&format!("{name}.routed"), &self.routed)?;
        inventory.host(&format!("{name}.stripes"), &self.stripes)?;
        inventory.host(&format!("{name}.owners"), &self.owners)?;
        inventory.host(&format!("{name}.retained"), &self.retained)?;
        self.regions.allocation_receipts(inventory, &format!("{name}.regions"))?;
        Ok(())
    }

    /// Synchronizes all queued transfers on `stream` (alias for [`CopyEngine::release_barrier`]).
    pub(crate) fn synchronize(&mut self, stream: Stream) -> Result<()> {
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
        let rank_arena_bytes = self.rank_arena_bytes;
        let max_msg_bytes = self.min_max_msg_bytes();
        ensure!(max_msg_bytes > 0, "RemoteArena backend reported max_msg_sz == 0");

        self.routed.clear();
        for ops in &mut self.per_rank_ops {
            ops.clear();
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

        for &(reg_idx, host_piece, dev_piece) in &self.routed {
            let flat_offset = self.resolve_flat_offset(host_piece)?;
            let reg = self.device_regions[reg_idx];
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
                max_msg_bytes,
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
                self.per_rank_ops[slice.rank].push(TransferOp {
                    local_region,
                    local_offset,
                    remote_offset: slice.remote_offset,
                    rkey,
                    bytes,
                });
            }
        }

        // Phase 2: submit per-rank single-opcode transfers immediately (RFC I1).
        let opcode = if d2h {
            RemoteArenaOpcode::Write
        } else {
            RemoteArenaOpcode::Read
        };
        let next_seq = self.issue_seq + 1;
        let stream_i = stream_index(stream);

        for rank_idx in 0..num_ranks {
            if self.per_rank_ops[rank_idx].is_empty() {
                continue;
            }
            let ops = std::mem::take(&mut self.per_rank_ops[rank_idx]);
            match self.ranks[rank_idx].engine.submit(opcode, ops, None) {
                Ok(transfer_id) => {
                    self.stream_transfers[stream_i].push_back(PendingTransfer {
                        issue_seq: next_seq,
                        rank_idx,
                        transfer_id,
                    });
                }
                Err(err) => {
                    let reason = format!(
                        "RemoteArena {opcode:?} submit failed on Spark rank {}: {err}",
                        self.ranks[rank_idx].rank
                    );
                    self.fail_all_ranks(reason.clone());
                    bail!("{reason}");
                }
            }
        }

        self.issue_seq = next_seq;
        self.stream_last_seq[stream_i] = next_seq;
        self.submissions += 1;
        Ok(())
    }

    /// Polls every Spark rank that has in-flight WRs or queued ops, pruning completed transfers
    /// on both logical streams and cascading `#408` drain on any rank error (RFC I1, I2).
    fn poll_all_ranks(&mut self) -> Result<()> {
        self.ensure_active()?;
        for rank_idx in 0..self.ranks.len() {
            let engine = &mut self.ranks[rank_idx].engine;
            if engine.in_flight_wrs() == 0 && engine.pending_ops_len() == 0 {
                continue;
            }
            if let Err(err) = engine.poll_once() {
                let reason = format!(
                    "RemoteArena CQ poll failed on Spark rank {}: {err}",
                    self.ranks[rank_idx].rank
                );
                self.fail_all_ranks(reason.clone());
                bail!("{reason}");
            }
        }

        for stream_i in 0..2 {
            let mut idx = 0;
            while idx < self.stream_transfers[stream_i].len() {
                let entry = self.stream_transfers[stream_i][idx];
                match self.ranks[entry.rank_idx].engine.completed(entry.transfer_id) {
                    Ok(true) => {
                        self.stream_transfers[stream_i].remove(idx);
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
        Ok(())
    }

    /// Cascades `#408` terminal drain across EVERY Spark rank and records whether DMA quiescence
    /// was proven on every rank (`true`) or remained unproven on any rank (`false`).
    pub(crate) fn fail_all_ranks(&mut self, reason: impl Into<String>) -> bool {
        let reason = reason.into();
        match &self.terminal {
            TerminalState::Quiescent { .. } => return true,
            TerminalState::Unproven { .. } => return false,
            TerminalState::Active => {}
        }
        self.stream_transfers[0].clear();
        self.stream_transfers[1].clear();
        let mut all_quiescent = true;
        for rank in &mut self.ranks {
            let _ = rank.engine.fail_and_drain(reason.clone());
            if !rank.engine.is_drain_quiescent() {
                all_quiescent = false;
            }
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
        !self.stream_transfers[stream_index(recorded.stream)]
            .iter()
            .any(|t| t.issue_seq <= recorded.up_to_seq)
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
        let cluster_bytes = self.total_cluster_bytes();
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
            self.rank_arena_bytes,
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

    fn record(&mut self, stream: Stream) -> Result<Event> {
        self.ensure_active()?;
        let up_to_seq = self.stream_last_seq[stream_index(stream)];
        Self::encode_event(stream, up_to_seq)
    }

    fn completed(&mut self, event: Event) -> Result<bool> {
        let recorded = self.lookup_event(event)?;
        self.poll_all_ranks()?;
        Ok(self.event_done(recorded))
    }

    fn wait(&mut self, event: Event, budget_ns: u64) -> Result<bool> {
        let recorded = self.lookup_event(event)?;
        let deadline = self.now_ns().saturating_add(budget_ns);
        loop {
            self.poll_all_ranks()?;
            if self.event_done(recorded) {
                return Ok(true);
            }
            let remaining = deadline.saturating_sub(self.now_ns());
            if remaining == 0 {
                return Ok(false);
            }
            if remaining > 50_000 {
                std::thread::sleep(Duration::from_nanos(remaining.min(20_000)));
            } else {
                std::hint::spin_loop();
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
            if let Err(err) = self.poll_all_ranks() {
                return match &self.terminal {
                    TerminalState::Quiescent { .. } => Ok(()),
                    TerminalState::Unproven { .. } | TerminalState::Active => Err(err),
                };
            }
            if self.stream_transfers[stream_i].is_empty() {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::memory::device::{Allocation, Device};
    use cuteafd_hostcache::cache::{
        DevicePage, DeviceSnapshot, EvictDecision, HostCache, RestoreOutcome, RestoreTarget,
        StoreOutcome,
    };
    use cuteafd_hostcache::config::Config;
    use cuteafd_hostcache::pool::Layout;
    use cuteafd_hostcache::snapshot::{DevicePageId, SnapshotMeta};
    use cuteafd_hostcache::{SnapshotKind, PAGE_BANKS};
    use cuteafd_transport::remote_arena::{
        EngineConfig, FailureSink, MockFault, MockLocalMemory, MockRemoteArenaBackend,
    };
    use std::sync::{Arc, Mutex};

    fn test_sink(log: Arc<Mutex<Vec<String>>>) -> FailureSink {
        Arc::new(move |reason: &str| {
            log.lock().unwrap().push(reason.to_string());
        })
    }

    fn make_mock_cluster<'a>(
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

    fn make_mock_cluster_with_retained<'a>(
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

    /// Review #1305 Finding 1: V4.1 `BackboneCache::source_buffer_owners()` exposes strong
    /// `Rc<Allocation>` handles for all 16 source planes (`packed`, `scales`, `kv_values`,
    /// `kv_scales` across 4 sources), and `RemoteArenaCopyEngine::drop` MUST quarantine BOTH
    /// `owners` and `retained` (`SnapshotOwner`) on unproven DMA drain AND on QP `destroy_set()`
    /// failure even after the caller drops `BackboneCache` on error unwind, while dropping every
    /// backing owner cleanly on normal quiescent teardown.
    #[test]
    fn v41_source_owners_and_retained_quarantine_on_unproven_drain_and_qp_destroy_failure(
    ) -> Result<()> {
        use crate::families::deepseek_v41::v41_backbone_cache::BackboneCache;
        use std::sync::atomic::{AtomicBool, Ordering};

        struct DropSentinelOwner {
            dropped: Arc<AtomicBool>,
        }
        impl SnapshotOwner for DropSentinelOwner {
            fn snapshot_buffers(&self) -> Result<Vec<CuteafdDeviceBuffer>> {
                Ok(Vec::new())
            }
        }
        impl Drop for DropSentinelOwner {
            fn drop(&mut self) {
                self.dropped.store(true, Ordering::Release);
            }
        }

        let (_dir, fixture) = crate::shared::memory::cpu_stream_fixture()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;

        let build_case = || -> Result<(
            BackboneCache<'_>,
            Vec<std::rc::Weak<Allocation<'_>>>,
            Arc<AtomicBool>,
            RemoteArenaCopyEngine<'_, MockRemoteArenaBackend>,
        )> {
            let bank = BackboneCache::new_with_dmabuf(&library, 1, [1, 1, 1, 2], usize::MAX, true)?;
            let owners = bank.source_buffer_owners();
            let raw_buffers = bank.source_buffers();
            assert_eq!(owners.len(), 16, "4 V4.1 sources × 4 planes must each have an owner");
            assert_eq!(owners.len(), raw_buffers.len());
            for (owner, raw) in owners.iter().zip(&raw_buffers) {
                assert_eq!(owner.buffer.ptr, raw.ptr);
                assert_eq!(owner.buffer.bytes, raw.bytes);
                assert_eq!(owner.buffer.device_id, raw.device_id);
                validate_dmabuf_export_buffer(owner.buffer)?;
            }
            let weaks: Vec<_> = owners.iter().map(Rc::downgrade).collect();
            let specs: Vec<(u64, usize, i32, bool)> = owners
                .iter()
                .map(|o| (o.buffer.ptr as u64, o.buffer.bytes, o.buffer.device_id, false))
                .collect();
            let sentinel_dropped = Arc::new(AtomicBool::new(false));
            let sentinel: Rc<dyn SnapshotOwner> = Rc::new(DropSentinelOwner {
                dropped: Arc::clone(&sentinel_dropped),
            });
            let (copy, _shared, _failures) = make_mock_cluster_with_retained(
                2,
                2 << 20,
                &specs,
                owners,
                vec![sentinel],
                None,
            )?;
            Ok((bank, weaks, sentinel_dropped, copy))
        };

        // Case A: Unproven DMA quiescence (`PartialPost` + `DropMarkerFlush`) ->
        // dropping `copy` AND then dropping `bank` (simulating error unwind) MUST keep every
        // V4.1 source backing allocation and `SnapshotOwner` alive (`dropped == false`).
        {
            let (bank, weaks, sentinel_dropped, mut copy) = build_case()?;
            copy.rank_engine_mut(0)
                .backend_mut()
                .push_fault(MockFault::PartialPost {
                    qp_idx: 0,
                    posted: 0,
                });
            copy.rank_engine_mut(1)
                .backend_mut()
                .push_fault(MockFault::DropMarkerFlush { qp_idx: 0 });
            let chunk = copy.allocate_chunk(2 << 20)?;
            let first_ptr = weaks[0].upgrade().unwrap().buffer.ptr as u64;
            assert!(copy
                .d2h(
                    Stream::Store,
                    DeviceRange {
                        addr: first_ptr,
                        bytes: 4096,
                    },
                    HostRange {
                        chunk: chunk.id,
                        offset: 0,
                        bytes: 4096,
                    },
                )
                .is_err());
            assert!(!copy.is_drain_quiescent());
            drop(copy);
            drop(bank);
            assert!(
                weaks.iter().all(|w| w.upgrade().is_some()),
                "unproven DMA drain must keep all 16 V4.1 source backing allocations quarantined even after BackboneCache drops"
            );
            assert!(
                !sentinel_dropped.load(Ordering::Acquire),
                "unproven DMA drain must quarantine SnapshotOwner sentinel"
            );
        }

        // Case B: QP `destroy_set()` failure during drop ->
        // dropping `copy` AND then dropping `bank` MUST keep every V4.1 source backing
        // allocation and `SnapshotOwner` alive (`dropped == false`).
        {
            let (bank, weaks, sentinel_dropped, mut copy) = build_case()?;
            copy.rank_engine_mut(1)
                .backend_mut()
                .push_fault(MockFault::FailDestroySet);
            drop(copy);
            drop(bank);
            assert!(
                weaks.iter().all(|w| w.upgrade().is_some()),
                "QP destroy_set() failure must keep all 16 V4.1 source backing allocations quarantined even after BackboneCache drops"
            );
            assert!(
                !sentinel_dropped.load(Ordering::Acquire),
                "QP destroy_set() failure must quarantine SnapshotOwner sentinel"
            );
        }

        // Case C: Clean quiescent teardown ->
        // dropping `copy` AND then dropping `bank` MUST drop all 16 V4.1 source backing
        // allocations and the `SnapshotOwner` sentinel cleanly (`dropped == true`).
        {
            let (bank, weaks, sentinel_dropped, copy) = build_case()?;
            drop(copy);
            assert!(
                sentinel_dropped.load(Ordering::Acquire),
                "clean teardown must drop SnapshotOwner sentinel immediately on engine drop"
            );
            assert!(
                weaks.iter().all(|w| w.upgrade().is_some()),
                "BackboneCache still holds its own Rc references while live"
            );
            drop(bank);
            assert!(
                weaks.iter().all(|w| w.upgrade().is_none()),
                "clean teardown must release every V4.1 source backing allocation once BackboneCache drops"
            );
        }

        Ok(())
    }
}
