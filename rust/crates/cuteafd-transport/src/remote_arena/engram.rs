//! Remote Engram over one-sided RC RDMA RemoteArena (RFC #425 R2 §§ 3, 4b, 4c, 6).
//!
//! Implements:
//! - Registered host staging, per-lane Uncached scratch (`17.4 MB` FP8 per layer), and
//!   `RowCache` local landing MR lifecycle.
//! - Coordinator RDMA Engram fill (`fill_spark_engram`) packing `[weight|scale]` rows for
//!   BOTH FP8 (`264 B/row`, paired or strided) and NVFP4 (`144 B/row`, paired) into Spark
//!   `ENGRAM_FILL` MRs (`LOCAL_WRITE | REMOTE_WRITE`).
//! - Post-fill 1,024-row per-column byte-exact spot-check (`spot_check_spark_engram`) over
//!   re-registered `REMOTE_READ`-only `ENGRAM_SERVING` MRs, followed by `MappedTable::drop_cached`.
//! - Runtime [`RemoteEngramLayerReader`] implementing [`cuteafd_loader::SparkEngramReader`],
//!   landing cached rows directly into `RowCache` slots under [`DmaHold`], uncached rows into
//!   the per-lane registered scratch pool, and failing over cleanly on `#408` rank death.

use crate::remote_arena::engine::{RemoteArenaBackend, RemoteArenaEngine, TransferHold, TransferOp};
use crate::remote_arena::error::RemoteArenaError;
use crate::remote_arena::lifecycle::{ArenaRegistrar, RegisteredMr};
use crate::remote_arena::window::TransferId;
use cuteafd_core::remote_arena::{
    EngramColumnMap, RemoteArenaContractError, ENGRAM_SPOT_CHECK_ROWS_PER_COLUMN,
};
use cuteafd_ffi::remote_arena::{RemoteArenaAccess, RemoteArenaOpcode};
use cuteafd_loader::formats::mapped_table::row_cache::{DmaHold, RowCache};
use cuteafd_loader::formats::mapped_table::ReadPriority;
use cuteafd_loader::{EngramEncoding, EngramTable, SparkEngramRead, SparkEngramReader};
use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};
use thiserror::Error;

/// Typed errors for Remote Engram coordinator fill, spot-check, and runtime RDMA reads.
#[derive(Debug, Error)]
pub enum EngramRemoteError {
    #[error("invalid Remote Engram configuration: {0}")]
    InvalidArgument(String),
    #[error("Remote Engram layout contract error: {0}")]
    Contract(#[from] RemoteArenaContractError),
    #[error("RemoteArena transport error: {0}")]
    Transport(#[from] RemoteArenaError),
    #[error("local Engram table I/O error: {0}")]
    LocalTable(String),
    #[error(
        "Remote Engram spot-check mismatch on layer {layer} col {column} row {row} (rank {rank}, remote_offset {remote_offset:#x}): first differing byte {first_diff_byte} expected {expected:#04x} got {actual:#04x}"
    )]
    SpotCheckMismatch {
        layer: usize,
        column: usize,
        row: u64,
        rank: usize,
        remote_offset: u64,
        first_diff_byte: usize,
        expected: u8,
        actual: u8,
    },
    #[error("Remote Engram {operation} timed out after {timeout_ms} ms on rank {rank}")]
    Timeout {
        operation: &'static str,
        rank: usize,
        timeout_ms: u64,
    },
}

/// Host memory buffer registered with `LOCAL_WRITE` as an RDMA source/landing MR.
///
/// Uses a pinned-address `Box<[u8]>` so the backing pointer never moves after registration,
/// and deregisters the MR before freeing the buffer (retaining the buffer on deregister failure
/// to preserve DMA safety).
pub struct RegisteredHostBuffer {
    backing: Option<Box<[u8]>>,
    mr: Option<RegisteredMr>,
    registrar: Arc<dyn ArenaRegistrar>,
}

// SAFETY: `RegisteredHostBuffer` exclusively owns its heap slice and `RegisteredMr`; moving it
// across threads carries no thread-local state.
unsafe impl Send for RegisteredHostBuffer {}
// SAFETY: Shared references expose only immutable slices and MR metadata; mutation requires `&mut`.
unsafe impl Sync for RegisteredHostBuffer {}

impl RegisteredHostBuffer {
    pub fn allocate_and_register<R: ArenaRegistrar + 'static>(
        bytes: usize,
        registrar: Arc<R>,
    ) -> Result<Self, EngramRemoteError> {
        Self::allocate_and_register_dyn(bytes, registrar as Arc<dyn ArenaRegistrar>)
    }

    pub fn allocate_and_register_dyn(
        bytes: usize,
        registrar: Arc<dyn ArenaRegistrar>,
    ) -> Result<Self, EngramRemoteError> {
        if bytes == 0 {
            return Err(EngramRemoteError::InvalidArgument(
                "RegisteredHostBuffer requires nonzero byte length".into(),
            ));
        }
        let mut backing = vec![0u8; bytes].into_boxed_slice();
        let ptr = backing.as_mut_ptr().cast::<c_void>();
        // SAFETY: `backing` stays pinned at this heap address until `deregister` succeeds.
        let mr = unsafe {
            registrar.register_host(ptr, bytes, RemoteArenaAccess::COORDINATOR_LANDING, false)?
        };
        Ok(Self {
            backing: Some(backing),
            mr: Some(mr),
            registrar,
        })
    }

    pub fn region(&self) -> u32 {
        self.mr.expect("live RegisteredHostBuffer MR").region
    }

    pub fn lkey(&self) -> u32 {
        self.mr.expect("live RegisteredHostBuffer MR").lkey
    }

    pub fn len(&self) -> usize {
        self.backing.as_ref().map_or(0, |b| b.len())
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.backing
            .as_ref()
            .map_or(std::ptr::null(), |b| b.as_ptr())
    }

    pub fn as_slice(&self) -> &[u8] {
        self.backing.as_deref().unwrap_or(&[])
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        self.backing.as_deref_mut().unwrap_or(&mut [])
    }

    pub fn deregister(mut self) -> Result<(), RemoteArenaError> {
        self.teardown_inner()
    }

    fn teardown_inner(&mut self) -> Result<(), RemoteArenaError> {
        if let Some(mr) = self.mr {
            self.registrar.deregister(mr.region)?;
            self.mr = None;
        }
        self.backing.take();
        Ok(())
    }
}

impl Drop for RegisteredHostBuffer {
    fn drop(&mut self) {
        if self.mr.is_some() || self.backing.is_some() {
            if let Err(err) = self.teardown_inner() {
                tracing::error!(
                    %err,
                    "failed to deregister RegisteredHostBuffer on drop; retaining backing for DMA safety"
                );
                if self.mr.is_some() {
                    if let Some(buf) = self.backing.take() {
                        std::mem::forget(buf);
                    }
                }
            }
        }
    }
}

/// RAII RDMA MR registration over a [`RowCache`]'s contiguous slot backing (`base + slot * width`).
///
/// Updates `RowCache::set_mr_registered` so opt-in 2 MiB THP backings stay exact in `VmPin`
/// accounting, and retains the `Arc<RowCache>` on deregister failure to preserve DMA safety.
pub struct RegisteredRowCacheMr {
    cache: Option<Arc<RowCache>>,
    mr: Option<RegisteredMr>,
    registrar: Arc<dyn ArenaRegistrar>,
}

impl RegisteredRowCacheMr {
    pub fn register<R: ArenaRegistrar + 'static>(
        cache: Arc<RowCache>,
        registrar: Arc<R>,
    ) -> Result<Self, EngramRemoteError> {
        Self::register_dyn(cache, registrar as Arc<dyn ArenaRegistrar>)
    }

    pub fn register_dyn(
        cache: Arc<RowCache>,
        registrar: Arc<dyn ArenaRegistrar>,
    ) -> Result<Self, EngramRemoteError> {
        let ptr = cache.backing_ptr().cast::<c_void>();
        let bytes = cache.backing_bytes();
        // SAFETY: `Arc<RowCache>` keeps `[ptr, ptr + bytes)` mapped until `deregister` succeeds.
        let mr = unsafe {
            registrar.register_host(ptr, bytes, RemoteArenaAccess::COORDINATOR_LANDING, false)?
        };
        cache.set_mr_registered(true);
        Ok(Self {
            cache: Some(cache),
            mr: Some(mr),
            registrar,
        })
    }

    pub fn region(&self) -> u32 {
        self.mr.expect("live RegisteredRowCacheMr").region
    }

    pub fn mr(&self) -> RegisteredMr {
        self.mr.expect("live RegisteredRowCacheMr")
    }

    pub fn cache(&self) -> &Arc<RowCache> {
        self.cache.as_ref().expect("live RegisteredRowCacheMr")
    }

    fn teardown_inner(&mut self) -> Result<(), RemoteArenaError> {
        if let Some(mr) = self.mr {
            self.registrar.deregister(mr.region)?;
            self.mr = None;
            if let Some(cache) = &self.cache {
                cache.set_mr_registered(false);
            }
        }
        self.cache.take();
        Ok(())
    }
}

impl Drop for RegisteredRowCacheMr {
    fn drop(&mut self) {
        if self.mr.is_some() || self.cache.is_some() {
            if let Err(err) = self.teardown_inner() {
                tracing::error!(
                    %err,
                    "failed to deregister RowCache landing MR on drop; retaining RowCache for DMA safety"
                );
                if self.mr.is_some() {
                    if let Some(cache) = self.cache.take() {
                        std::mem::forget(cache);
                    }
                }
            }
        }
    }
}

/// Bounded pool of per-lane registered host scratch buffers for `Lookup::Uncached` Engram rows
/// (`2,752 × 24 × 264 B = 17,436,672 B` ≈ 17.4 MB FP8 per layer per lane, RFC #425 R2 §4c, I6).
pub struct RegisteredScratchPool {
    slot_bytes: usize,
    total_lanes: usize,
    free: Mutex<VecDeque<RegisteredHostBuffer>>,
    available: Condvar,
}

impl RegisteredScratchPool {
    pub fn new<R: ArenaRegistrar + 'static>(
        lanes: usize,
        slot_bytes: usize,
        registrar: Arc<R>,
    ) -> Result<Arc<Self>, EngramRemoteError> {
        Self::new_dyn(lanes, slot_bytes, registrar as Arc<dyn ArenaRegistrar>)
    }

    pub fn new_dyn(
        lanes: usize,
        slot_bytes: usize,
        registrar: Arc<dyn ArenaRegistrar>,
    ) -> Result<Arc<Self>, EngramRemoteError> {
        if lanes == 0 || slot_bytes == 0 {
            return Err(EngramRemoteError::InvalidArgument(format!(
                "RegisteredScratchPool requires nonzero lanes ({lanes}) and slot_bytes ({slot_bytes})"
            )));
        }
        let mut buffers = VecDeque::with_capacity(lanes);
        for _ in 0..lanes {
            buffers.push_back(RegisteredHostBuffer::allocate_and_register_dyn(
                slot_bytes,
                Arc::clone(&registrar),
            )?);
        }
        Ok(Arc::new(Self {
            slot_bytes,
            total_lanes: lanes,
            free: Mutex::new(buffers),
            available: Condvar::new(),
        }))
    }

    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    pub fn total_lanes(&self) -> usize {
        self.total_lanes
    }

    pub fn available_lanes(&self) -> usize {
        self.free.lock().unwrap_or_else(|p| p.into_inner()).len()
    }

    /// Acquires one lane's registered scratch buffer, waiting up to `timeout` if all lanes are
    /// temporarily held by in-flight DMA.
    pub fn acquire(
        self: &Arc<Self>,
        timeout: Duration,
    ) -> Result<ScratchLease, EngramRemoteError> {
        let mut guard = self.free.lock().unwrap_or_else(|p| p.into_inner());
        let deadline = Instant::now().checked_add(timeout);
        loop {
            if let Some(buffer) = guard.pop_front() {
                return Ok(ScratchLease {
                    buffer: Some(buffer),
                    pool: Arc::clone(self),
                });
            }
            let Some(deadline) = deadline else {
                guard = self.available.wait(guard).unwrap_or_else(|p| p.into_inner());
                continue;
            };
            let now = Instant::now();
            if now >= deadline {
                return Err(EngramRemoteError::Timeout {
                    operation: "uncached_scratch_acquire",
                    rank: 0,
                    timeout_ms: u64::try_from(timeout.as_millis()).unwrap_or(u64::MAX),
                });
            }
            let (next_guard, _) = self
                .available
                .wait_timeout(guard, deadline.saturating_duration_since(now))
                .unwrap_or_else(|p| p.into_inner());
            guard = next_guard;
        }
    }
}

/// Exclusive RAII lease of one registered per-lane Uncached scratch buffer.
///
/// Wrapped in `Arc<ScratchLease>` inside `RemoteArenaEngine`'s `TransferHold` so early request
/// cancellation never recycles the scratch buffer while an HCA RDMA READ is still writing to it.
pub struct ScratchLease {
    buffer: Option<RegisteredHostBuffer>,
    pool: Arc<RegisteredScratchPool>,
}

impl ScratchLease {
    pub fn region(&self) -> u32 {
        self.buffer.as_ref().expect("live ScratchLease").region()
    }

    pub fn len(&self) -> usize {
        self.buffer.as_ref().expect("live ScratchLease").len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn as_slice(&self) -> &[u8] {
        self.buffer.as_ref().expect("live ScratchLease").as_slice()
    }
}

impl Drop for ScratchLease {
    fn drop(&mut self) {
        if let Some(buffer) = self.buffer.take() {
            let mut guard = self.pool.free.lock().unwrap_or_else(|p| p.into_inner());
            guard.push_back(buffer);
            self.pool.available.notify_one();
        }
    }
}

/// One Spark rank target during coordinator RDMA Engram fill (`ENGRAM_FILL` MR, RFC §4b).
pub struct SparkRankFillTarget<'a, B: RemoteArenaBackend> {
    pub engine: &'a mut RemoteArenaEngine<B>,
    pub fill_rkey: u32,
}

/// Summary of one completed coordinator RDMA Engram fill pass.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngramFillReport {
    pub encoding: EngramEncoding,
    pub row_bytes: usize,
    pub total_columns: usize,
    pub total_rows: u64,
    pub total_bytes: u64,
    pub per_rank_bytes: Vec<u64>,
    pub chunks_written: usize,
}

/// Coordinator one-sided `RDMA_WRITE` Engram fill into Spark `ENGRAM_FILL` MRs (RFC #425 R2 §4b).
///
/// Packs `[weight|scale]` rows from each local [`EngramTable`] for BOTH FP8 (`264 B/row`,
/// paired or strided) and NVFP4 (`144 B/row`, paired) into `staging`, streams batched
/// `RDMA_WRITE`s into each rank's assigned column ranges, drops clean local page cache behind
/// every chunk, and executes `release_barrier` on every rank before returning so the Spark
/// workers can safely deregister `ENGRAM_FILL` and re-register `REMOTE_READ`-only `ENGRAM_SERVING`.
pub fn fill_spark_engram<B: RemoteArenaBackend>(
    tables: &[&EngramTable],
    column_map: &EngramColumnMap,
    ranks: &mut [SparkRankFillTarget<'_, B>],
    staging: &mut RegisteredHostBuffer,
    timeout: Duration,
) -> Result<EngramFillReport, EngramRemoteError> {
    if tables.len() != column_map.num_layers() {
        return Err(EngramRemoteError::InvalidArgument(format!(
            "table count {} differs from column map layer count {}",
            tables.len(),
            column_map.num_layers()
        )));
    }
    if ranks.len() != column_map.num_ranks() {
        return Err(EngramRemoteError::InvalidArgument(format!(
            "rank target count {} differs from column map rank count {}",
            ranks.len(),
            column_map.num_ranks()
        )));
    }
    let row_bytes = column_map.row_bytes();
    if staging.len() < row_bytes {
        return Err(EngramRemoteError::InvalidArgument(format!(
            "staging buffer {} B smaller than one Engram row ({row_bytes} B)",
            staging.len()
        )));
    }
    let encoding = tables[0].encoding();
    for (layer, table) in tables.iter().enumerate() {
        if table.encoding() != encoding {
            return Err(EngramRemoteError::InvalidArgument(format!(
                "layer {layer} encoding {:?} differs from layer 0 encoding {encoding:?}",
                table.encoding()
            )));
        }
        if table.row_width() != row_bytes {
            return Err(EngramRemoteError::InvalidArgument(format!(
                "layer {layer} row width {} differs from column map row_bytes {row_bytes}",
                table.row_width()
            )));
        }
        let expected_rows = column_map.layer_rows(layer).unwrap_or(0);
        if table.weights().rows() != expected_rows {
            return Err(EngramRemoteError::InvalidArgument(format!(
                "layer {layer} rows {} differs from column map rows {expected_rows}",
                table.weights().rows()
            )));
        }
    }

    let rows_per_chunk = (staging.len() / row_bytes).max(1);
    let staging_region = staging.region();
    let mut per_rank_bytes = vec![0u64; ranks.len()];
    let mut total_rows = 0u64;
    let mut total_bytes = 0u64;
    let mut total_columns = 0usize;
    let mut chunks_written = 0usize;

    for col in column_map.all_columns() {
        total_columns += 1;
        let table = tables[col.layer];
        let mut offset_rows = 0u64;
        while offset_rows < col.row_count {
            let take = (col.row_count - offset_rows).min(rows_per_chunk as u64) as usize;
            let byte_len = take * row_bytes;
            table
                .pack_row_range(
                    col.row_start + offset_rows,
                    take,
                    &mut staging.as_mut_slice()[..byte_len],
                    true,
                )
                .map_err(|e| EngramRemoteError::LocalTable(format!("{e:#}")))?;

            let target = &mut ranks[col.rank];
            let max_msg = (target.engine.backend().max_msg_sz() as usize).max(1);
            let mut ops = Vec::with_capacity(byte_len.div_ceil(max_msg));
            let base_remote = col.remote_base_offset + offset_rows * row_bytes as u64;
            let mut cursor = 0usize;
            while cursor < byte_len {
                let seg = (byte_len - cursor).min(max_msg);
                ops.push(TransferOp {
                    local_region: staging_region,
                    local_offset: cursor as u64,
                    remote_offset: base_remote + cursor as u64,
                    rkey: target.fill_rkey,
                    bytes: seg as u32,
                });
                cursor += seg;
            }
            let tid = target
                .engine
                .submit(RemoteArenaOpcode::Write, ops, None)?;
            let done = target.engine.wait(tid, timeout)?;
            if !done {
                return Err(EngramRemoteError::Timeout {
                    operation: "engram_fill_write",
                    rank: col.rank,
                    timeout_ms: u64::try_from(timeout.as_millis()).unwrap_or(u64::MAX),
                });
            }
            per_rank_bytes[col.rank] += byte_len as u64;
            total_rows += take as u64;
            total_bytes += byte_len as u64;
            chunks_written += 1;
            offset_rows += take as u64;
        }
    }

    for target in ranks.iter_mut() {
        target.engine.release_barrier(timeout)?;
    }

    Ok(EngramFillReport {
        encoding,
        row_bytes,
        total_columns,
        total_rows,
        total_bytes,
        per_rank_bytes,
        chunks_written,
    })
}

/// One Spark rank target for post-fill spot-check over the `REMOTE_READ`-only `ENGRAM_SERVING` MR.
pub struct SparkRankServingTarget<'a, B: RemoteArenaBackend> {
    pub engine: &'a mut RemoteArenaEngine<B>,
    pub serving_rkey: u32,
}

/// Summary of one passed 1,024-row per-column byte-exact spot-check + `drop_cached`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngramSpotCheckReport {
    pub columns_checked: usize,
    pub rows_checked: u64,
    pub bytes_checked: u64,
    pub tables_dropped_cached: usize,
}

/// Executes the post-fill **1,024-row per-column byte-exact spot-check** over the re-registered
/// `REMOTE_READ`-only `ENGRAM_SERVING` MRs, failing closed on ANY single-byte mismatch, and calls
/// `EngramTable::drop_cached()` (`mapped_table.rs`) once every column passes (RFC #425 R2 §4b).
pub fn spot_check_spark_engram<B: RemoteArenaBackend>(
    tables: &[&EngramTable],
    column_map: &EngramColumnMap,
    ranks: &mut [SparkRankServingTarget<'_, B>],
    readback: &mut RegisteredHostBuffer,
    timeout: Duration,
) -> Result<EngramSpotCheckReport, EngramRemoteError> {
    if tables.len() != column_map.num_layers() {
        return Err(EngramRemoteError::InvalidArgument(format!(
            "table count {} differs from column map layer count {}",
            tables.len(),
            column_map.num_layers()
        )));
    }
    if ranks.len() != column_map.num_ranks() {
        return Err(EngramRemoteError::InvalidArgument(format!(
            "rank target count {} differs from column map rank count {}",
            ranks.len(),
            column_map.num_ranks()
        )));
    }
    let row_bytes = column_map.row_bytes();
    if readback.len() < row_bytes {
        return Err(EngramRemoteError::InvalidArgument(format!(
            "spot-check readback buffer {} B smaller than one Engram row ({row_bytes} B)",
            readback.len()
        )));
    }

    let rows_per_batch = (readback.len() / row_bytes)
        .min(ENGRAM_SPOT_CHECK_ROWS_PER_COLUMN)
        .max(1);
    let readback_region = readback.region();
    let mut expected_buf = vec![0u8; rows_per_batch * row_bytes];
    let mut columns_checked = 0usize;
    let mut rows_checked = 0u64;
    let mut bytes_checked = 0u64;

    for col in column_map.all_columns() {
        columns_checked += 1;
        let table = tables[col.layer];
        let sample_rows = EngramColumnMap::spot_check_rows(col);
        for batch in sample_rows.chunks(rows_per_batch) {
            let batch_bytes = batch.len() * row_bytes;
            let target = &mut ranks[col.rank];
            let mut ops = Vec::with_capacity(batch.len());
            for (i, &row) in batch.iter().enumerate() {
                let loc = column_map.locate(col.layer, row)?;
                debug_assert_eq!(loc.rank, col.rank);
                ops.push(TransferOp {
                    local_region: readback_region,
                    local_offset: (i * row_bytes) as u64,
                    remote_offset: loc.remote_offset,
                    rkey: target.serving_rkey,
                    bytes: loc.row_bytes,
                });
            }
            let tid = target.engine.submit(RemoteArenaOpcode::Read, ops, None)?;
            let done = target.engine.wait(tid, timeout)?;
            if !done {
                return Err(EngramRemoteError::Timeout {
                    operation: "engram_spot_check_read",
                    rank: col.rank,
                    timeout_ms: u64::try_from(timeout.as_millis()).unwrap_or(u64::MAX),
                });
            }

            let expected_slice = &mut expected_buf[..batch_bytes];
            table
                .pack_rows(batch, expected_slice)
                .map_err(|e| EngramRemoteError::LocalTable(format!("{e:#}")))?;
            let actual_slice = &readback.as_slice()[..batch_bytes];

            for (i, &row) in batch.iter().enumerate() {
                let exp = &expected_slice[i * row_bytes..(i + 1) * row_bytes];
                let act = &actual_slice[i * row_bytes..(i + 1) * row_bytes];
                if exp != act {
                    let first_diff_byte = exp
                        .iter()
                        .zip(act.iter())
                        .position(|(a, b)| a != b)
                        .unwrap_or(0);
                    let loc = column_map.locate(col.layer, row)?;
                    return Err(EngramRemoteError::SpotCheckMismatch {
                        layer: col.layer,
                        column: col.column,
                        row,
                        rank: col.rank,
                        remote_offset: loc.remote_offset,
                        first_diff_byte,
                        expected: exp[first_diff_byte],
                        actual: act[first_diff_byte],
                    });
                }
            }
            rows_checked += batch.len() as u64;
            bytes_checked += batch_bytes as u64;
        }
    }

    // All columns across all layers verified 100% byte-exact: release clean coordinator page cache.
    for table in tables {
        table.drop_cached();
    }

    Ok(EngramSpotCheckReport {
        columns_checked,
        rows_checked,
        bytes_checked,
        tables_dropped_cached: tables.len(),
    })
}

/// Shared ownership guard passed into each rank's `RemoteArenaEngine::submit` as a `TransferHold`.
/// Keeps BOTH the `RowCache` [`DmaHold`] AND the per-lane [`ScratchLease`] alive until every
/// participating rank completes or completes `#408` quiescent drain.
#[derive(Clone)]
struct CombinedLandingHold {
    _dma_hold: Option<Arc<DmaHold>>,
    _scratch_hold: Option<Arc<ScratchLease>>,
}

/// Runtime Spark RemoteArena reader for one Engram layer (`layer 0` or `layer 1`),
/// implementing [`cuteafd_loader::SparkEngramReader`] (RFC #425 R2 §§ 3, 4c).
pub struct RemoteEngramLayerReader<B: RemoteArenaBackend + 'static> {
    layer: usize,
    column_map: Arc<EngramColumnMap>,
    cache_mr: Arc<RegisteredRowCacheMr>,
    serving_rkeys: Vec<u32>,
    decode_engines: Vec<Arc<Mutex<RemoteArenaEngine<B>>>>,
    prefill_engines: Vec<Arc<Mutex<RemoteArenaEngine<B>>>>,
    scratch_pool: Arc<RegisteredScratchPool>,
    any_terminal: Arc<AtomicBool>,
    wait_timeout: Duration,
}

impl<B: RemoteArenaBackend + 'static> RemoteEngramLayerReader<B> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        layer: usize,
        column_map: Arc<EngramColumnMap>,
        cache_mr: Arc<RegisteredRowCacheMr>,
        serving_rkeys: Vec<u32>,
        decode_engines: Vec<Arc<Mutex<RemoteArenaEngine<B>>>>,
        prefill_engines: Vec<Arc<Mutex<RemoteArenaEngine<B>>>>,
        scratch_pool: Arc<RegisteredScratchPool>,
        wait_timeout: Duration,
    ) -> Result<Arc<Self>, EngramRemoteError> {
        let num_ranks = column_map.num_ranks();
        if layer >= column_map.num_layers() {
            return Err(EngramRemoteError::InvalidArgument(format!(
                "layer {layer} out of range for column map ({} layers)",
                column_map.num_layers()
            )));
        }
        if serving_rkeys.len() != num_ranks
            || decode_engines.len() != num_ranks
            || prefill_engines.len() != num_ranks
        {
            return Err(EngramRemoteError::InvalidArgument(format!(
                "rank counts differ (map={num_ranks}, rkeys={}, decode={}, prefill={})",
                serving_rkeys.len(),
                decode_engines.len(),
                prefill_engines.len()
            )));
        }
        if cache_mr.cache().width() != column_map.row_bytes() {
            return Err(EngramRemoteError::InvalidArgument(format!(
                "RowCache width {} differs from column map row_bytes {}",
                cache_mr.cache().width(),
                column_map.row_bytes()
            )));
        }
        Ok(Arc::new(Self {
            layer,
            column_map,
            cache_mr,
            serving_rkeys,
            decode_engines,
            prefill_engines,
            scratch_pool,
            any_terminal: Arc::new(AtomicBool::new(false)),
            wait_timeout,
        }))
    }

    pub fn scratch_pool(&self) -> &Arc<RegisteredScratchPool> {
        &self.scratch_pool
    }

    pub fn cache_mr(&self) -> &Arc<RegisteredRowCacheMr> {
        &self.cache_mr
    }

    /// Executes `#408` terminal failure drain across every decode and prefill `RemoteArenaEngine`
    /// owned by this reader so any pending RDMA READs are aborted/flushed, QP sets are destroyed,
    /// transfer holds are released after proven quiescence, and `"RemoteArena terminal failure
    /// drain complete"` (`drain_ms=...`) is emitted cleanly.
    ///
    /// Safe and idempotent when called multiple times or across both Engram layers that share the
    /// same per-rank `Arc<Mutex<RemoteArenaEngine<B>>>` handles.
    pub fn fail_and_drain(&self, reason: &str) {
        self.any_terminal.store(true, Ordering::Release);
        let mut unproven_engines = 0usize;
        for engine in self.decode_engines.iter().chain(self.prefill_engines.iter()) {
            let mut guard = engine.lock().unwrap_or_else(|p| p.into_inner());
            if !guard.is_terminal() {
                let _ = guard.fail_and_drain(reason);
                if !guard.is_drain_quiescent() {
                    unproven_engines += 1;
                }
            }
        }
        if unproven_engines > 0 {
            tracing::warn!(
                layer = self.layer,
                unproven_engines,
                reason,
                "RemoteArena Engram terminal drain finished with DMA quiescence unproven on at least one engine"
            );
        }
    }
}

/// Progressive backoff for CQ wait/drain loops: spins briefly for microsecond-scale RDMA
/// completions, yields to avoid starving sibling lanes contending on shared engine mutexes,
/// then steps bounded sleeps (5..=100 us) clamped to any remaining deadline.
fn poll_backoff(empty_spins: &mut u32, deadline: Option<Instant>) {
    const SPIN_LIMIT: u32 = 16;
    const YIELD_LIMIT: u32 = 32;
    *empty_spins = empty_spins.saturating_add(1);
    if *empty_spins <= SPIN_LIMIT {
        std::hint::spin_loop();
    } else if *empty_spins <= YIELD_LIMIT {
        std::thread::yield_now();
    } else {
        let shift = (*empty_spins - YIELD_LIMIT - 1).min(5);
        let target = Duration::from_micros((5u64 << shift).min(100));
        let sleep = match deadline {
            Some(dl) => target.min(dl.saturating_duration_since(Instant::now())),
            None => target,
        };
        if !sleep.is_zero() {
            std::thread::sleep(sleep);
        } else {
            std::thread::yield_now();
        }
    }
}

/// Maximum synchronous CQ poll grace before escalating still-pending RDMA ranks to `#408`
/// `fail_and_drain` on early `Drop`, peer-rank `poll` error, and `start_read` submit-failure
/// paths.
///
/// Healthy microsecond-scale RDMA READs retire within this short window without poisoning
/// sibling engines, whereas hung ranks escalate promptly instead of polling here for the full
/// `REMOTE_ARENA_DRAIN_BOUND_MS` (~500 ms) before `fail_and_drain`. Total worst-case
/// caller-thread block on a hung rank is `poll_grace + fail_and_drain(config.drain_timeout)`
/// (at most ~505 ms with default `REMOTE_ARENA_DRAIN_BOUND_MS = 500 ms`; microseconds on healthy
/// ranks).
///
/// When the thread is already unwinding (`std::thread::panicking()`), [`drop_drain_grace`]
/// returns [`Duration::ZERO`] so `Drop` performs only a single non-blocking poll check and
/// escalates directly to `#408` `fail_and_drain` (total bound `<= config.drain_timeout`) —
/// avoiding a second pre-escalation wait during panic unwinding while still proving DMA
/// quiescence before releasing `DmaHold` / `ScratchLease`.
const DROP_DRAIN_POLL_GRACE: Duration = Duration::from_millis(5);

fn drop_drain_grace(wait_timeout: Duration) -> Duration {
    if std::thread::panicking() {
        Duration::ZERO
    } else {
        wait_timeout
            .min(DROP_DRAIN_POLL_GRACE)
            .min(Duration::from_millis(
                cuteafd_core::remote_arena::REMOTE_ARENA_DRAIN_BOUND_MS,
            ))
    }
}

/// Polls remaining in-flight ranks until completion, terminal failure, or `poll_grace`,
/// then invokes `#408` `fail_and_drain` on any still-unretired engine so every `TransferHold`
/// (`DmaHold` + `ScratchLease`) is released strictly after proven DMA quiescence rather than
/// leaking across error, submit-failure, timeout, early-drop, or panic-unwinding paths.
///
/// When `poll_grace` is [`Duration::ZERO`] (e.g. `finish` timeout or panic unwinding inside
/// `Drop`), performs one non-blocking CQ poll pass to retire already-completed ranks and then
/// escalates any still-pending rank directly to `#408` `fail_and_drain` without spinning or
/// sleeping.
fn drain_pending_ranks<B: RemoteArenaBackend + 'static>(
    engines: &[Arc<Mutex<RemoteArenaEngine<B>>>],
    pending: &mut Vec<(usize, TransferId)>,
    any_terminal: &AtomicBool,
    poll_grace: Duration,
    reason: &str,
) {
    if pending.is_empty() {
        return;
    }
    let deadline = (!poll_grace.is_zero())
        .then(|| Instant::now().checked_add(poll_grace))
        .flatten();
    let mut empty_spins = 0u32;
    while !pending.is_empty() {
        let before = pending.len();
        let mut idx = 0usize;
        while idx < pending.len() {
            let (rank, tid) = pending[idx];
            let status = {
                let mut engine = engines[rank]
                    .lock()
                    .unwrap_or_else(|p| p.into_inner());
                engine.completed(tid)
            };
            match status {
                Ok(true) => {
                    pending.swap_remove(idx);
                }
                Ok(false) => {
                    idx += 1;
                }
                Err(_) => {
                    any_terminal.store(true, Ordering::Release);
                    pending.swap_remove(idx);
                }
            }
        }
        if pending.is_empty() || poll_grace.is_zero() {
            break;
        }
        if deadline.is_some_and(|dl| Instant::now() >= dl) {
            break;
        }
        if pending.len() < before {
            empty_spins = 0;
        }
        poll_backoff(&mut empty_spins, deadline);
    }
    for (rank, _tid) in pending.drain(..) {
        any_terminal.store(true, Ordering::Release);
        let mut engine = engines[rank]
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let _ = engine.fail_and_drain(reason);
    }
}

struct ActiveRemoteEngramRead<B: RemoteArenaBackend + 'static> {
    engines: Vec<Arc<Mutex<RemoteArenaEngine<B>>>>,
    pending: Vec<(usize, TransferId)>,
    scratch: Option<Arc<ScratchLease>>,
    row_bytes: usize,
    uncached_count: usize,
    any_terminal: Arc<AtomicBool>,
    wait_timeout: Duration,
}

impl<B: RemoteArenaBackend + 'static> ActiveRemoteEngramRead<B> {
    fn drain_remaining(&mut self, poll_grace: Duration, reason: &str) {
        drain_pending_ranks(
            &self.engines,
            &mut self.pending,
            &self.any_terminal,
            poll_grace,
            reason,
        );
    }
}

/// Proves DMA quiescence before releasing `DmaHold` and `ScratchLease` on early drop or unwinding.
///
/// Blocking cost is bounded by pre-escalation poll grace plus `#408` `fail_and_drain`:
/// - On normal early drop, polls pending CQs for at most [`DROP_DRAIN_POLL_GRACE`] (5 ms, capped
///   by `wait_timeout`) so microsecond-scale RDMA READs can retire cleanly without poisoning
///   sibling engines, then escalates any still-pending rank to `#408` `fail_and_drain`
///   (`config.drain_timeout`, default `REMOTE_ARENA_DRAIN_BOUND_MS` = 500 ms). Total worst-case
///   caller-thread block is `poll_grace + fail_and_drain drain_timeout` (~505 ms on a hung rank;
///   microseconds on healthy ranks).
/// - During panic unwinding (`std::thread::panicking()`), skips the poll grace (`Duration::ZERO`)
///   and escalates directly to `#408` `fail_and_drain` (`<= config.drain_timeout`) so unwinding
///   never adds a second pre-escalation wait while still guaranteeing DMA quiescence before holds
///   drop.
impl<B: RemoteArenaBackend + 'static> Drop for ActiveRemoteEngramRead<B> {
    fn drop(&mut self) {
        if !self.pending.is_empty() {
            // Bounded synchronous drain: DMA quiescence must be proven before holds release.
            // Keep the poll grace short (5 ms max), and skip it while already unwinding.
            let poll_grace = drop_drain_grace(self.wait_timeout);
            self.drain_remaining(
                poll_grace,
                "ActiveRemoteEngramRead dropped while RDMA READs were still in flight",
            );
        }
        self.scratch = None;
    }
}

impl<B: RemoteArenaBackend + 'static> SparkEngramRead for ActiveRemoteEngramRead<B> {
    fn poll(&mut self) -> anyhow::Result<bool> {
        let mut idx = 0usize;
        while idx < self.pending.len() {
            let (rank, tid) = self.pending[idx];
            // RFC §3: lock held strictly around `poll` / `completed`.
            let status = {
                let mut engine = self.engines[rank]
                    .lock()
                    .unwrap_or_else(|p| p.into_inner());
                engine.completed(tid)
            };
            match status {
                Ok(true) => {
                    self.pending.swap_remove(idx);
                }
                Ok(false) => {
                    idx += 1;
                }
                Err(err) => {
                    self.any_terminal.store(true, Ordering::Release);
                    self.pending.swap_remove(idx);
                    // Retire (or #408-drain) every remaining in-flight rank under the short poll
                    // grace so its TransferHold (DmaHold + ScratchLease) releases promptly.
                    self.drain_remaining(
                        drop_drain_grace(self.wait_timeout),
                        "peer rank failed during Remote Engram RDMA READ",
                    );
                    self.scratch = None;
                    return Err(anyhow::Error::new(err));
                }
            }
        }
        Ok(self.pending.is_empty())
    }

    fn finish(&mut self) -> anyhow::Result<()> {
        let deadline = Instant::now().checked_add(self.wait_timeout);
        let mut empty_spins = 0u32;
        loop {
            let before = self.pending.len();
            if self.poll()? {
                return Ok(());
            }
            if let Some(deadline) = deadline {
                if Instant::now() >= deadline {
                    let pending_count = self.pending.len();
                    self.any_terminal.store(true, Ordering::Release);
                    drain_pending_ranks(
                        &self.engines,
                        &mut self.pending,
                        &self.any_terminal,
                        Duration::ZERO,
                        "Remote Engram RDMA READ timed out",
                    );
                    self.scratch = None;
                    anyhow::bail!(
                        "Remote Engram RDMA READ timed out after {} ms ({pending_count} pending ranks)",
                        self.wait_timeout.as_millis(),
                    );
                }
            }
            if self.pending.len() < before {
                empty_spins = 0;
            }
            poll_backoff(&mut empty_spins, deadline);
        }
    }

    fn uncached_row(&self, uncached_idx: usize) -> &[u8] {
        debug_assert!(uncached_idx < self.uncached_count);
        let scratch = self
            .scratch
            .as_ref()
            .expect("uncached_row requires active scratch lease");
        let start = uncached_idx * self.row_bytes;
        &scratch.as_slice()[start..start + self.row_bytes]
    }
}

impl<B: RemoteArenaBackend + 'static> SparkEngramReader for RemoteEngramLayerReader<B> {
    fn start_read(
        &self,
        cached_rows: &[u64],
        cached_slots: &[u32],
        hold: Option<DmaHold>,
        uncached_rows: &[u64],
        priority: ReadPriority,
    ) -> anyhow::Result<Box<dyn SparkEngramRead>> {
        if !self.is_active() {
            anyhow::bail!("Remote Engram reader is permanently terminal after arena failure");
        }
        anyhow::ensure!(
            cached_rows.len() == cached_slots.len(),
            "cached row/slot count mismatch ({} vs {})",
            cached_rows.len(),
            cached_slots.len()
        );
        let row_bytes = self.column_map.row_bytes();
        let num_ranks = self.column_map.num_ranks();

        // Acquire per-lane registered Uncached scratch only when uncached rows are present.
        let scratch = if uncached_rows.is_empty() {
            None
        } else {
            let need = uncached_rows
                .len()
                .checked_mul(row_bytes)
                .ok_or_else(|| anyhow::anyhow!("uncached scratch byte size overflow"))?;
            anyhow::ensure!(
                need <= self.scratch_pool.slot_bytes(),
                "uncached Engram batch ({need} B) exceeds per-lane registered scratch ({} B)",
                self.scratch_pool.slot_bytes()
            );
            Some(Arc::new(self.scratch_pool.acquire(self.wait_timeout)?))
        };

        // Partition RDMA READ descriptors by Spark rank OUTSIDE any engine lock (RFC §3).
        let mut per_rank_ops: Vec<Vec<TransferOp>> = (0..num_ranks).map(|_| Vec::new()).collect();
        let cache_region = self.cache_mr.region();
        for (&row, &slot) in cached_rows.iter().zip(cached_slots) {
            let loc = self.column_map.locate(self.layer, row)?;
            per_rank_ops[loc.rank].push(TransferOp {
                local_region: cache_region,
                local_offset: self.cache_mr.cache().slot_offset(slot) as u64,
                remote_offset: loc.remote_offset,
                rkey: self.serving_rkeys[loc.rank],
                bytes: loc.row_bytes,
            });
        }
        if let Some(ref lease) = scratch {
            let scratch_region = lease.region();
            for (u_idx, &row) in uncached_rows.iter().enumerate() {
                let loc = self.column_map.locate(self.layer, row)?;
                per_rank_ops[loc.rank].push(TransferOp {
                    local_region: scratch_region,
                    local_offset: (u_idx * row_bytes) as u64,
                    remote_offset: loc.remote_offset,
                    rkey: self.serving_rkeys[loc.rank],
                    bytes: loc.row_bytes,
                });
            }
        }

        let engines = if priority.is_decode() {
            self.decode_engines.clone()
        } else {
            self.prefill_engines.clone()
        };

        let shared_hold = CombinedLandingHold {
            _dma_hold: hold.map(Arc::new),
            _scratch_hold: scratch.clone(),
        };

        let mut pending = Vec::new();
        for (rank, ops) in per_rank_ops.into_iter().enumerate() {
            if ops.is_empty() {
                continue;
            }
            let transfer_hold: TransferHold = Box::new(shared_hold.clone());
            // RFC §3: lock held strictly around `submit` / `post`.
            let tid = {
                let mut engine = engines[rank].lock().unwrap_or_else(|p| p.into_inner());
                engine.submit(RemoteArenaOpcode::Read, ops, Some(transfer_hold))
            };
            match tid {
                Ok(id) => pending.push((rank, id)),
                Err(err) => {
                    self.any_terminal.store(true, Ordering::Release);
                    // Drop our local hold/scratch clones BEFORE draining already-submitted ranks
                    // so `DmaHold` and `ScratchLease` release immediately on completion or `#408`
                    // quiescent drain instead of leaking.
                    drop(shared_hold);
                    drop(scratch);
                    // Bound the synchronous caller-thread poll grace to `DROP_DRAIN_POLL_GRACE`
                    // (5 ms max, or `Duration::ZERO` if unwinding) before `#408` `fail_and_drain`.
                    drain_pending_ranks(
                        &engines,
                        &mut pending,
                        &self.any_terminal,
                        drop_drain_grace(self.wait_timeout),
                        "submit failed on peer rank during Remote Engram start_read",
                    );
                    return Err(anyhow::Error::new(err));
                }
            }
        }

        // Drop our local clone of `shared_hold` so `DmaHold::drop` runs immediately when the
        // final participating rank retires its transfer (while `ActiveRemoteEngramRead` retains
        // `scratch` for post-completion `uncached_row` reads).
        drop(shared_hold);

        Ok(Box::new(ActiveRemoteEngramRead {
            engines,
            pending,
            scratch,
            row_bytes,
            uncached_count: uncached_rows.len(),
            any_terminal: Arc::clone(&self.any_terminal),
            wait_timeout: self.wait_timeout,
        }))
    }

    fn is_active(&self) -> bool {
        !self.any_terminal.load(Ordering::Acquire)
    }

    fn scratch_bytes_per_lane(&self) -> usize {
        self.scratch_pool.slot_bytes()
    }

    fn cache(&self) -> &Arc<RowCache> {
        self.cache_mr.cache()
    }

    fn fail_and_drain(&self, reason: &str) {
        RemoteEngramLayerReader::fail_and_drain(self, reason);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::remote_arena::engine::{EngineConfig, FailureSink};
    use crate::remote_arena::error::BackendPostError;
    use crate::remote_arena::lifecycle::{resolve_cluster_two_phase, CommittedRemoteArena, StagedRemoteArena};
    use crate::remote_arena::window::parse_drain_marker_wr_id;
    use cuteafd_core::remote_arena::{
        RemoteArenaOwner, ENGRAM_FP8_ROW_BYTES, ENGRAM_NVFP4_ROW_BYTES, REMOTE_ARENA_THP_BYTES,
    };
    use cuteafd_core::{DType, EngramHistory, ENGRAM_ROWS};
    use cuteafd_ffi::remote_arena::{
        CuteafdRemoteArenaOp, CuteafdRemoteArenaWc, CUTEAFD_REMOTE_ARENA_OP_READ,
        CUTEAFD_REMOTE_ARENA_OP_WRITE, CUTEAFD_REMOTE_ARENA_WC_SUCCESS,
        CUTEAFD_REMOTE_ARENA_WC_WR_FLUSH_ERR,
    };
    const TEST_WC_REM_ACCESS_ERR: u32 = 10;
    const TEST_WC_REM_OP_ERR: u32 = 11;
    use cuteafd_ffi::thp_arena::{ThpArenaError, ThpSystem};
    use cuteafd_loader::formats::mapped_table::row_cache::{Lookup, RowClass};
    use cuteafd_loader::{EngramBatchStaging, EngramLookahead, MappedTable, RowFormat, TableUnitPlan};
    use std::collections::BTreeMap;
    use std::os::unix::fs::FileExt;
    use std::sync::atomic::AtomicUsize;

    /// Deterministic fake Linux THP probe for CPU-only tests of strict 2 MiB THP arenas.
    struct TestThpSystem;
    impl ThpSystem for TestThpSystem {
        fn base_page_size(&self) -> Result<usize, ThpArenaError> {
            Ok(4096)
        }
        fn read_thp_enabled(&self) -> Result<String, ThpArenaError> {
            Ok("always [madvise] never\n".into())
        }
        fn read_hpage_pmd_size(&self) -> Result<u64, ThpArenaError> {
            Ok(REMOTE_ARENA_THP_BYTES as u64)
        }
        fn read_meminfo(&self) -> Result<String, ThpArenaError> {
            Ok("\
MemTotal:       196608000 kB\n\
MemFree:        100000000 kB\n\
MemAvailable:   120000000 kB\n\
Inactive(file):  30000000 kB\n\
CommitLimit:    200000000 kB\n\
Committed_AS:     1000000 kB\n"
                .into())
        }
        fn read_zoneinfo(&self) -> Result<String, ThpArenaError> {
            Ok("Node 0, zone Normal\n  pages free 10000\n        low 100\n        high 200\n"
                .into())
        }
        fn read_overcommit_memory(&self) -> Result<i32, ThpArenaError> {
            Ok(0)
        }
        fn memlock_limit_bytes(&self) -> Result<Option<u64>, ThpArenaError> {
            Ok(None)
        }
        fn read_self_smaps(&self) -> Result<String, ThpArenaError> {
            Ok(String::new())
        }
        fn read_self_smaps_for(&self, start: usize, bytes: usize) -> Result<String, ThpArenaError> {
            let kib = bytes / 1024;
            Ok(format!(
                "{start:x}-{:x} rw-p 00000000 00:00 0\nSize: {kib} kB\nKernelPageSize: 4 kB\nMMUPageSize: 4 kB\nRss: {kib} kB\nAnonHugePages: {kib} kB\nVmFlags: rd wr mr mw me ac hg\n",
                start + bytes
            ))
        }
        unsafe fn collapse_huge_pages(&self, _: *mut c_void, _: usize) -> Result<(), ThpArenaError> {
            Ok(())
        }
    }

    #[derive(Clone, Copy)]
    struct LiveMr {
        ptr: usize,
        bytes: usize,
        access: RemoteArenaAccess,
        rkey: u32,
    }

    /// Real-pointer in-memory MR table shared by coordinator local regions and simulated Spark
    /// responder arenas; strictly enforces MR `rkey`, access flags (`ENGRAM_FILL` vs
    /// `ENGRAM_SERVING`), and bounds just like an InfiniBand HCA!
    struct LiveHostRegistrar {
        next_region: Mutex<u32>,
        by_region: Mutex<BTreeMap<u32, LiveMr>>,
        by_rkey: Mutex<BTreeMap<u32, LiveMr>>,
    }

    impl LiveHostRegistrar {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                next_region: Mutex::new(1),
                by_region: Mutex::new(BTreeMap::new()),
                by_rkey: Mutex::new(BTreeMap::new()),
            })
        }

        fn lookup_local(&self, region: u32) -> Option<LiveMr> {
            self.by_region.lock().unwrap().get(&region).copied()
        }

        fn lookup_remote(&self, rkey: u32) -> Option<LiveMr> {
            self.by_rkey.lock().unwrap().get(&rkey).copied()
        }
    }

    impl ArenaRegistrar for LiveHostRegistrar {
        unsafe fn register_host(
            &self,
            ptr: *mut c_void,
            bytes: usize,
            access: RemoteArenaAccess,
            _iova_zero: bool,
        ) -> Result<RegisteredMr, RemoteArenaError> {
            let mut next = self.next_region.lock().unwrap();
            let region = *next;
            *next += 1;
            let lkey = 0x1000_0000 + region;
            let rkey = 0x2000_0000 + region;
            let live = LiveMr {
                ptr: ptr as usize,
                bytes,
                access,
                rkey,
            };
            self.by_region.lock().unwrap().insert(region, live);
            self.by_rkey.lock().unwrap().insert(rkey, live);
            Ok(RegisteredMr {
                region,
                lkey,
                rkey,
                access,
            })
        }

        fn deregister(&self, region: u32) -> Result<(), RemoteArenaError> {
            let removed = self.by_region.lock().unwrap().remove(&region);
            if let Some(live) = removed {
                self.by_rkey.lock().unwrap().remove(&live.rkey);
                Ok(())
            } else {
                Err(RemoteArenaError::DeregisterFailed {
                    detail: format!("unknown region {region}"),
                })
            }
        }
    }

    #[derive(Clone)]
    struct LiveSqEntry {
        wr_id: u64,
        opcode: RemoteArenaOpcode,
        signaled: bool,
        op: CuteafdRemoteArenaOp,
    }

    struct LiveQp {
        qp_num: u32,
        errored: bool,
        sq: VecDeque<LiveSqEntry>,
    }

    /// Real-pointer RDMA backend wired to [`LiveHostRegistrar`] so RDMA READs land straight into
    /// real `RowCache::backing_ptr()` / `RegisteredHostBuffer` memory, RDMA WRITEs land straight
    /// into real `CommittedRemoteArena` 2 MiB THP memory, MR `rkey` + `access` flags are strictly
    /// enforced, and mid-burst rank death / deferred CQE faults can be injected deterministically!
    struct LiveMemoryRdmaBackend {
        local_reg: Arc<LiveHostRegistrar>,
        remote_reg: Arc<LiveHostRegistrar>,
        qps: Vec<LiveQp>,
        window_per_qp: usize,
        max_msg_sz: u32,
        cq: VecDeque<CuteafdRemoteArenaWc>,
        auto_complete: bool,
        complete_on_poll: bool,
        fail_after_wrs: Option<usize>,
        wrs_executed: usize,
        poll_calls: usize,
        destroyed: bool,
    }

    impl LiveMemoryRdmaBackend {
        fn new(
            local_reg: Arc<LiveHostRegistrar>,
            remote_reg: Arc<LiveHostRegistrar>,
            num_qps: usize,
            window_per_qp: usize,
            max_msg_sz: u32,
        ) -> Self {
            let qps = (0..num_qps)
                .map(|i| LiveQp {
                    qp_num: 4000 + i as u32,
                    errored: false,
                    sq: VecDeque::new(),
                })
                .collect();
            Self {
                local_reg,
                remote_reg,
                qps,
                window_per_qp,
                max_msg_sz,
                cq: VecDeque::new(),
                auto_complete: true,
                complete_on_poll: false,
                fail_after_wrs: None,
                wrs_executed: 0,
                poll_calls: 0,
                destroyed: false,
            }
        }

        fn execute_entry(&self, entry: &LiveSqEntry) -> Result<(), u32> {
            let local = self
                .local_reg
                .lookup_local(entry.op.local_region)
                .ok_or(TEST_WC_REM_ACCESS_ERR)?;
            let remote = self
                .remote_reg
                .lookup_remote(entry.op.rkey)
                .ok_or(TEST_WC_REM_ACCESS_ERR)?;
            let bytes = entry.op.bytes as usize;
            let lo = entry.op.local_offset as usize;
            let ro = entry.op.remote_offset as usize;
            if lo.checked_add(bytes).is_none_or(|e| e > local.bytes)
                || ro.checked_add(bytes).is_none_or(|e| e > remote.bytes)
            {
                return Err(TEST_WC_REM_ACCESS_ERR);
            }
            match entry.opcode {
                RemoteArenaOpcode::Write => {
                    if !remote.access.has_remote_write() || !remote.access.has_local_write() {
                        return Err(TEST_WC_REM_ACCESS_ERR);
                    }
                    // SAFETY: bounds verified against live registered local + remote MRs.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            (local.ptr as *const u8).add(lo),
                            (remote.ptr as *mut u8).add(ro),
                            bytes,
                        );
                    }
                }
                RemoteArenaOpcode::Read => {
                    if !remote.access.has_remote_read() || !local.access.has_local_write() {
                        return Err(TEST_WC_REM_ACCESS_ERR);
                    }
                    // SAFETY: bounds verified against live registered local + remote MRs.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            (remote.ptr as *const u8).add(ro),
                            (local.ptr as *mut u8).add(lo),
                            bytes,
                        );
                    }
                }
            }
            Ok(())
        }

        fn complete_all_qps(&mut self) {
            for qp_idx in 0..self.qps.len() {
                self.complete_qp(qp_idx);
            }
        }

        fn complete_qp(&mut self, qp_idx: usize) {
            let qp_num = self.qps[qp_idx].qp_num;
            let mut qp_errored = self.qps[qp_idx].errored;
            while let Some(entry) = self.qps[qp_idx].sq.pop_front() {
                if qp_errored {
                    self.cq.push_back(CuteafdRemoteArenaWc {
                        wr_id: entry.wr_id,
                        status: CUTEAFD_REMOTE_ARENA_WC_WR_FLUSH_ERR,
                        opcode: 0xdead_beef, // garbage opcode on error (RFC B3)
                        qp_num,
                        vendor_err: 0,
                    });
                    continue;
                }
                if let Some(limit) = self.fail_after_wrs {
                    if self.wrs_executed >= limit {
                        qp_errored = true;
                        self.qps[qp_idx].errored = true;
                        self.cq.push_back(CuteafdRemoteArenaWc {
                            wr_id: entry.wr_id,
                            status: TEST_WC_REM_OP_ERR,
                            opcode: 0xbadc_0ffe, // garbage opcode on error (RFC B3)
                            qp_num,
                            vendor_err: 0x42,
                        });
                        continue;
                    }
                }
                match self.execute_entry(&entry) {
                    Ok(()) => {
                        self.wrs_executed += 1;
                        if entry.signaled {
                            self.cq.push_back(CuteafdRemoteArenaWc {
                                wr_id: entry.wr_id,
                                status: CUTEAFD_REMOTE_ARENA_WC_SUCCESS,
                                opcode: match entry.opcode {
                                    RemoteArenaOpcode::Read => CUTEAFD_REMOTE_ARENA_OP_READ,
                                    RemoteArenaOpcode::Write => CUTEAFD_REMOTE_ARENA_OP_WRITE,
                                },
                                qp_num,
                                vendor_err: 0,
                            });
                        }
                    }
                    Err(status) => {
                        qp_errored = true;
                        self.qps[qp_idx].errored = true;
                        self.cq.push_back(CuteafdRemoteArenaWc {
                            wr_id: entry.wr_id,
                            status,
                            opcode: 0xfeed_dead,
                            qp_num,
                            vendor_err: 0x99,
                        });
                    }
                }
            }
        }
    }

    impl RemoteArenaBackend for LiveMemoryRdmaBackend {
        fn num_qps(&self) -> usize {
            self.qps.len()
        }
        fn qp_nums(&self) -> Vec<u32> {
            self.qps.iter().map(|q| q.qp_num).collect()
        }
        fn window_per_qp(&self) -> usize {
            self.window_per_qp
        }
        fn max_msg_sz(&self) -> u32 {
            self.max_msg_sz
        }
        fn post(
            &mut self,
            qp_idx: usize,
            opcode: RemoteArenaOpcode,
            ops: &[CuteafdRemoteArenaOp],
        ) -> Result<u32, BackendPostError> {
            let requested = ops.len() as u32;
            if self.destroyed || self.qps[qp_idx].errored {
                return Err(BackendPostError {
                    posted: 0,
                    requested,
                    detail: "QP destroyed or in ERR".into(),
                });
            }
            for (i, &op) in ops.iter().enumerate() {
                let signaled = opcode == RemoteArenaOpcode::Read || (i + 1 == ops.len());
                self.qps[qp_idx].sq.push_back(LiveSqEntry {
                    wr_id: op.wr_id,
                    opcode,
                    signaled,
                    op,
                });
            }
            if self.auto_complete {
                self.complete_qp(qp_idx);
            }
            Ok(requested)
        }
        fn poll(&mut self, out: &mut [CuteafdRemoteArenaWc]) -> Result<usize, RemoteArenaError> {
            self.poll_calls += 1;
            if self.complete_on_poll {
                self.complete_all_qps();
            }
            let mut n = 0usize;
            while n < out.len() {
                let Some(wc) = self.cq.pop_front() else {
                    break;
                };
                out[n] = wc;
                n += 1;
            }
            Ok(n)
        }
        fn drain_qp(&mut self, qp_idx: usize, marker_wr_id: u64) -> Result<(), RemoteArenaError> {
            let qp = &mut self.qps[qp_idx];
            qp.errored = true;
            let qp_num = qp.qp_num;
            while let Some(entry) = qp.sq.pop_front() {
                self.cq.push_back(CuteafdRemoteArenaWc {
                    wr_id: entry.wr_id,
                    status: CUTEAFD_REMOTE_ARENA_WC_WR_FLUSH_ERR,
                    opcode: 0xbad0_1234,
                    qp_num,
                    vendor_err: 0,
                });
            }
            debug_assert_eq!(parse_drain_marker_wr_id(marker_wr_id), Some(qp_idx));
            self.cq.push_back(CuteafdRemoteArenaWc {
                wr_id: marker_wr_id,
                status: CUTEAFD_REMOTE_ARENA_WC_WR_FLUSH_ERR,
                opcode: 0xfeed_face,
                qp_num,
                vendor_err: 0,
            });
            Ok(())
        }
        fn destroy_set(&mut self) -> Result<(), RemoteArenaError> {
            self.destroyed = true;
            Ok(())
        }
    }

    fn test_failure_sink() -> (FailureSink, Arc<AtomicUsize>) {
        let count = Arc::new(AtomicUsize::new(0));
        let cloned = Arc::clone(&count);
        let sink: FailureSink = Arc::new(move |_reason: &str| {
            cloned.fetch_add(1, Ordering::AcqRel);
        });
        (sink, count)
    }

    /// Creates a compact multi-column local EngramTable pair (2 layers, 24 columns of `col_rows`
    /// each) for either FP8 (paired or strided, 264 B) or NVFP4 (paired, 144 B).
    fn make_compact_engram_tables(
        encoding: EngramEncoding,
        strided: bool,
        col_rows: u64,
    ) -> (Vec<tempfile::NamedTempFile>, [EngramTable; 2], EngramColumnMap) {
        let cols_per_layer = vec![col_rows; 24];
        make_compact_engram_tables_with_cols(encoding, strided, &cols_per_layer)
    }

    fn make_compact_engram_tables_with_cols(
        encoding: EngramEncoding,
        strided: bool,
        cols_per_layer: &[u64],
    ) -> (Vec<tempfile::NamedTempFile>, [EngramTable; 2], EngramColumnMap) {
        let total_rows: u64 = cols_per_layer.iter().sum();
        let row_bytes = encoding.row_bytes();
        let column_map = EngramColumnMap::from_layer_columns(
            &[cols_per_layer, cols_per_layer],
            row_bytes,
            3,
        )
        .unwrap();

        let mut files = Vec::new();
        let mut tables = Vec::with_capacity(2);
        for layer in 0..2usize {
            if strided {
                assert_eq!(encoding, EngramEncoding::Fp8);
                let f = tempfile::NamedTempFile::new().unwrap();
                let mut rows_lut = vec![0u8; 251 * row_bytes];
                for base in 0..251usize {
                    let row_slice = &mut rows_lut[base * row_bytes..(base + 1) * row_bytes];
                    for c in 0..row_bytes {
                        row_slice[c] = ((base + c * 7) % 251) as u8;
                    }
                }
                let mut buf = vec![0u8; total_rows as usize * row_bytes];
                let layer_base = (layer as u64 * 73) % 251;
                for row in 0..total_rows {
                    let key = ((layer_base + row.wrapping_mul(31)) % 251) as usize;
                    let dst = row as usize * row_bytes;
                    buf[dst..dst + row_bytes]
                        .copy_from_slice(&rows_lut[key * row_bytes..(key + 1) * row_bytes]);
                }
                f.as_file().write_all_at(&buf, 0).unwrap();
                // SAFETY: `files` keeps the temp file alive past the tables' lifetime.
                let mt = unsafe {
                    MappedTable::single(
                        f.path(),
                        0,
                        total_rows,
                        RowFormat::of(DType::U8, row_bytes).unwrap(),
                    )
                    .unwrap()
                };
                tables.push(EngramTable::new_strided(mt).unwrap());
                files.push(f);
            } else {
                let wb = encoding.weight_bytes();
                let sb = encoding.scale_bytes();
                let wf = tempfile::NamedTempFile::new().unwrap();
                let sf = tempfile::NamedTempFile::new().unwrap();
                let mut w_lut = vec![0u8; 241 * wb];
                for base in 0..241usize {
                    let row_slice = &mut w_lut[base * wb..(base + 1) * wb];
                    for c in 0..wb {
                        row_slice[c] = ((base + c * 3) % 241) as u8;
                    }
                }
                let mut s_lut = vec![0u8; 199 * sb];
                for base in 0..199usize {
                    let row_slice = &mut s_lut[base * sb..(base + 1) * sb];
                    for c in 0..sb {
                        row_slice[c] = ((base + c * 11) % 199) as u8;
                    }
                }
                let mut wbuf = vec![0u8; total_rows as usize * wb];
                let mut sbuf = vec![0u8; total_rows as usize * sb];
                let w_layer_base = (layer as u64 * 59) % 241;
                let s_layer_base = (layer as u64 * 17) % 199;
                for row in 0..total_rows {
                    let wk = ((w_layer_base + row.wrapping_mul(29)) % 241) as usize;
                    let wdst = row as usize * wb;
                    wbuf[wdst..wdst + wb].copy_from_slice(&w_lut[wk * wb..(wk + 1) * wb]);
                    let sk = ((s_layer_base + row.wrapping_mul(13)) % 199) as usize;
                    let sdst = row as usize * sb;
                    sbuf[sdst..sdst + sb].copy_from_slice(&s_lut[sk * sb..(sk + 1) * sb]);
                }
                wf.as_file().write_all_at(&wbuf, 0).unwrap();
                sf.as_file().write_all_at(&sbuf, 0).unwrap();
                let wm = unsafe {
                    MappedTable::single(
                        wf.path(),
                        0,
                        total_rows,
                        RowFormat {
                            dtype: DType::U8,
                            width: wb,
                            row_bytes: wb,
                        },
                    )
                    .unwrap()
                };
                let sm = unsafe {
                    MappedTable::single(
                        sf.path(),
                        0,
                        total_rows,
                        RowFormat {
                            dtype: DType::U8,
                            width: sb,
                            row_bytes: sb,
                        },
                    )
                    .unwrap()
                };
                let t = match encoding {
                    EngramEncoding::Fp8 => EngramTable::new(wm, sm).unwrap(),
                    EngramEncoding::Nvfp4 => EngramTable::new_nvfp4(wm, sm, 0.25).unwrap(),
                };
                tables.push(t);
                files.push(wf);
                files.push(sf);
            }
        }
        let [t0, t1]: [EngramTable; 2] = tables.try_into().ok().unwrap();
        (files, [t0, t1], column_map)
    }

    fn setup_spark_arenas(
        column_map: &EngramColumnMap,
        remote_reg: &Arc<LiveHostRegistrar>,
    ) -> Vec<CommittedRemoteArena<LiveHostRegistrar>> {
        let grant = column_map.per_rank_grant();
        let staged: Vec<_> = (0..column_map.num_ranks())
            .map(|rank| {
                (
                    rank,
                    StagedRemoteArena::allocate_with_system(
                        RemoteArenaOwner::Engram,
                        grant.bytes,
                        &TestThpSystem,
                        Arc::clone(remote_reg),
                    ),
                )
            })
            .collect();
        resolve_cluster_two_phase(grant, column_map.num_ranks(), staged)
            .expect("two-phase Engram commit")
            .into_iter()
            .map(|(_, arena)| arena)
            .collect()
    }

    #[test]
    fn fp8_paired_strided_and_nvfp4_fill_transition_spot_check_and_readback_are_byte_exact() {
        let _lifecycle = crate::remote_arena::mock::thp_lifecycle_test_guard();
        assert_eq!(EngramEncoding::Fp8.row_bytes(), ENGRAM_FP8_ROW_BYTES);
        assert_eq!(EngramEncoding::Nvfp4.row_bytes(), ENGRAM_NVFP4_ROW_BYTES);
        for (encoding, strided) in [
            (EngramEncoding::Fp8, false),
            (EngramEncoding::Fp8, true),
            (EngramEncoding::Nvfp4, false),
        ] {
            // Column 0 has 1,100 rows (> 1,024) to exercise the exact 1,024-row sampling formula and
            // multi-op WR splitting; the other 23 columns have 32 rows each across all 48 columns / 3 ranks.
            let mut cols_per_layer = vec![32u64; 24];
            cols_per_layer[0] = 1100;
            let rows_per_layer: u64 = cols_per_layer.iter().sum();
            let (_files, tables, column_map) =
                make_compact_engram_tables_with_cols(encoding, strided, &cols_per_layer);
            let local_reg = LiveHostRegistrar::new();
            let remote_reg = LiveHostRegistrar::new();
            let mut spark_arenas = setup_spark_arenas(&column_map, &remote_reg);
            let (sink, failures) = test_failure_sink();

            // 1. Coordinator RDMA fill into Spark ENGRAM_FILL MRs (LOCAL_WRITE | REMOTE_WRITE).
            let mut fill_engines: Vec<_> = (0..column_map.num_ranks())
                .map(|_| {
                    RemoteArenaEngine::with_failure_sink(
                        LiveMemoryRdmaBackend::new(
                            Arc::clone(&local_reg),
                            Arc::clone(&remote_reg),
                            4,
                            64,
                            64 * 1024, // force multi-op WR splitting within a chunk!
                        ),
                        EngineConfig::default(),
                        Arc::clone(&sink),
                    )
                    .unwrap()
                })
                .collect();
            let fill_rkeys: Vec<u32> = spark_arenas
                .iter()
                .map(|a| {
                    let mr = a.mr().unwrap();
                    assert_eq!(mr.access, RemoteArenaAccess::ENGRAM_FILL);
                    mr.rkey
                })
                .collect();
            let mut staging =
                RegisteredHostBuffer::allocate_and_register(256 * 1024, Arc::clone(&local_reg))
                    .unwrap();
            let mut targets: Vec<_> = fill_engines
                .iter_mut()
                .zip(&fill_rkeys)
                .map(|(engine, &fill_rkey)| SparkRankFillTarget { engine, fill_rkey })
                .collect();
            let fill_report = fill_spark_engram(
                &[&tables[0], &tables[1]],
                &column_map,
                &mut targets,
                &mut staging,
                Duration::from_secs(5),
            )
            .unwrap();
            assert_eq!(fill_report.encoding, encoding);
            assert_eq!(fill_report.row_bytes, encoding.row_bytes());
            assert_eq!(fill_report.total_columns, 48);
            assert_eq!(fill_report.total_rows, 2 * rows_per_layer);
            assert_eq!(
                fill_report.total_bytes,
                2 * rows_per_layer * encoding.row_bytes() as u64
            );
            assert_eq!(failures.load(Ordering::Acquire), 0);

            // 2. Transition every Spark arena from ENGRAM_FILL -> REMOTE_READ-only ENGRAM_SERVING (new rkey).
            let mut serving_rkeys = Vec::new();
            for (rank, arena) in spark_arenas.iter_mut().enumerate() {
                let new_mr = arena.transition_engram_to_serving().unwrap();
                assert_eq!(new_mr.access, RemoteArenaAccess::ENGRAM_SERVING);
                assert_ne!(
                    new_mr.rkey, fill_rkeys[rank],
                    "serving MR must receive a fresh rkey"
                );
                serving_rkeys.push(new_mr.rkey);
            }

            // Negative check: old fill rkey is deregistered and serving rkey refuses RDMA_WRITE!
            let mut probe_engine = RemoteArenaEngine::with_failure_sink(
                LiveMemoryRdmaBackend::new(
                    Arc::clone(&local_reg),
                    Arc::clone(&remote_reg),
                    1,
                    8,
                    4096,
                ),
                EngineConfig::default(),
                Arc::clone(&sink),
            )
            .unwrap();
            let bad_write = probe_engine.submit(
                RemoteArenaOpcode::Write,
                vec![TransferOp {
                    local_region: staging.region(),
                    local_offset: 0,
                    remote_offset: 0,
                    rkey: serving_rkeys[0],
                    bytes: encoding.row_bytes() as u32,
                }],
                None,
            );
            assert!(
                bad_write.is_err()
                    || probe_engine
                        .wait(bad_write.unwrap(), Duration::from_secs(1))
                        .is_err(),
                "ENGRAM_SERVING MR must reject RDMA_WRITE"
            );

            // 3. 1,024-row per-column byte-exact spot-check + drop_cached!
            let mut readback =
                RegisteredHostBuffer::allocate_and_register(512 * 1024, Arc::clone(&local_reg))
                    .unwrap();
            let mut serving_targets: Vec<_> = fill_engines
                .iter_mut()
                .zip(&serving_rkeys)
                .map(|(engine, &serving_rkey)| SparkRankServingTarget {
                    engine,
                    serving_rkey,
                })
                .collect();
            let spot = spot_check_spark_engram(
                &[&tables[0], &tables[1]],
                &column_map,
                &mut serving_targets,
                &mut readback,
                Duration::from_secs(5),
            )
            .unwrap();
            assert_eq!(spot.columns_checked, 48);
            assert_eq!(
                spot.rows_checked,
                2 * (ENGRAM_SPOT_CHECK_ROWS_PER_COLUMN as u64 + 23 * 32)
            );
            assert_eq!(
                spot.bytes_checked,
                spot.rows_checked * encoding.row_bytes() as u64
            );
            assert_eq!(spot.tables_dropped_cached, 2);

            // 4. Exhaustive byte-exact readback across EVERY row via RemoteEngramLayerReader
            // (exercising both cached RowCache landing under DmaHold AND Uncached scratch!).
            let decode_engines: Vec<_> = (0..column_map.num_ranks())
                .map(|_| {
                    Arc::new(Mutex::new(
                        RemoteArenaEngine::with_failure_sink(
                            LiveMemoryRdmaBackend::new(
                                Arc::clone(&local_reg),
                                Arc::clone(&remote_reg),
                                4,
                                64,
                                64 * 1024,
                            ),
                            EngineConfig::default(),
                            Arc::clone(&sink),
                        )
                        .unwrap(),
                    ))
                })
                .collect();
            let prefill_engines: Vec<_> = (0..column_map.num_ranks())
                .map(|_| {
                    Arc::new(Mutex::new(
                        RemoteArenaEngine::with_failure_sink(
                            LiveMemoryRdmaBackend::new(
                                Arc::clone(&local_reg),
                                Arc::clone(&remote_reg),
                                4,
                                64,
                                64 * 1024,
                            ),
                            EngineConfig::default(),
                            Arc::clone(&sink),
                        )
                        .unwrap(),
                    ))
                })
                .collect();

            let column_map_arc = Arc::new(column_map);
            let scratch_pool = RegisteredScratchPool::new(
                2,
                512 * encoding.row_bytes(),
                Arc::clone(&local_reg),
            )
            .unwrap();
            let cache_mr = Arc::new(
                RegisteredRowCacheMr::register(
                    Arc::clone(tables[0].cache()),
                    Arc::clone(&local_reg),
                )
                .unwrap(),
            );
            let reader = RemoteEngramLayerReader::new(
                0,
                Arc::clone(&column_map_arc),
                Arc::clone(&cache_mr),
                serving_rkeys.clone(),
                decode_engines,
                prefill_engines,
                Arc::clone(&scratch_pool),
                Duration::from_secs(5),
            )
            .unwrap();

            // Read 64 cached rows into RowCache slots + 32 uncached rows into registered scratch!
            let cached_ids: Vec<u64> = (0..64).map(|i| i * 29).collect();
            let uncached_ids: Vec<u64> = (0..32).map(|i| 1 + i * 58).collect();
            let (mut pins, lookups) = tables[0].cache().acquire(&cached_ids, RowClass::Prefill);
            let slots: Vec<u32> = lookups
                .iter()
                .map(|l| match *l {
                    Lookup::Fill(s) => s,
                    other => panic!("expected Fill, got {other:?}"),
                })
                .collect();
            let hold = pins.hold_for_dma(&slots).unwrap();
            let mut active = reader
                .start_read(
                    &cached_ids,
                    &slots,
                    Some(hold),
                    &uncached_ids,
                    ReadPriority::Prefill,
                )
                .unwrap();
            active.finish().unwrap();
            assert_eq!(tables[0].cache().dma_held_slots(), 0);
            assert_eq!(pins.publish_landed(&slots).unwrap(), cached_ids.len());

            // Verify byte-exact equality against local MappedTable for BOTH cached & uncached rows!
            let mut expected_cached = vec![0u8; cached_ids.len() * encoding.row_bytes()];
            tables[0]
                .pack_rows(&cached_ids, &mut expected_cached)
                .unwrap();
            for (i, &slot) in slots.iter().enumerate() {
                assert_eq!(
                    pins.row(slot),
                    &expected_cached[i * encoding.row_bytes()..(i + 1) * encoding.row_bytes()]
                );
            }
            let mut expected_uncached = vec![0u8; uncached_ids.len() * encoding.row_bytes()];
            tables[0]
                .pack_rows(&uncached_ids, &mut expected_uncached)
                .unwrap();
            for i in 0..uncached_ids.len() {
                assert_eq!(
                    active.uncached_row(i),
                    &expected_uncached[i * encoding.row_bytes()..(i + 1) * encoding.row_bytes()]
                );
            }
            drop(active);
            assert_eq!(
                scratch_pool.available_lanes(),
                2,
                "scratch lease returned cleanly on drop"
            );
            drop(pins);
        }
    }

    #[test]
    fn spot_check_refuses_single_bit_corruption_fail_closed() {
        let _lifecycle = crate::remote_arena::mock::thp_lifecycle_test_guard();
        let (_files, tables, column_map) = make_compact_engram_tables(EngramEncoding::Fp8, false, 64);
        let local_reg = LiveHostRegistrar::new();
        let remote_reg = LiveHostRegistrar::new();
        let mut spark_arenas = setup_spark_arenas(&column_map, &remote_reg);
        let (sink, _) = test_failure_sink();

        let mut engines: Vec<_> = (0..column_map.num_ranks())
            .map(|_| {
                RemoteArenaEngine::with_failure_sink(
                    LiveMemoryRdmaBackend::new(
                        Arc::clone(&local_reg),
                        Arc::clone(&remote_reg),
                        2,
                        32,
                        64 * 1024,
                    ),
                    EngineConfig::default(),
                    Arc::clone(&sink),
                )
                .unwrap()
            })
            .collect();
        let fill_rkeys: Vec<u32> = spark_arenas.iter().map(|a| a.mr().unwrap().rkey).collect();
        let mut staging =
            RegisteredHostBuffer::allocate_and_register(128 * 1024, Arc::clone(&local_reg))
                .unwrap();
        let mut fill_targets: Vec<_> = engines
            .iter_mut()
            .zip(&fill_rkeys)
            .map(|(engine, &fill_rkey)| SparkRankFillTarget { engine, fill_rkey })
            .collect();
        fill_spark_engram(
            &[&tables[0], &tables[1]],
            &column_map,
            &mut fill_targets,
            &mut staging,
            Duration::from_secs(5),
        )
        .unwrap();

        let serving_rkeys: Vec<u32> = spark_arenas
            .iter_mut()
            .map(|a| a.transition_engram_to_serving().unwrap().rkey)
            .collect();

        // Corrupt 1 single bit in layer 1, column 7, row 19 on its assigned Spark rank!
        let target_col = &column_map.layer_columns(1).unwrap()[7];
        let target_row = target_col.row_start + 19;
        let loc = column_map.locate(1, target_row).unwrap();
        let flip_byte = 131usize;
        let corrupt_offset = loc.remote_offset as usize + flip_byte;
        let before_byte = spark_arenas[loc.rank].as_slice()[corrupt_offset];
        spark_arenas[loc.rank].as_mut_slice()[corrupt_offset] ^= 0x01;

        let mut readback =
            RegisteredHostBuffer::allocate_and_register(128 * 1024, Arc::clone(&local_reg))
                .unwrap();
        let mut serving_targets: Vec<_> = engines
            .iter_mut()
            .zip(&serving_rkeys)
            .map(|(engine, &serving_rkey)| SparkRankServingTarget {
                engine,
                serving_rkey,
            })
            .collect();
        let err = spot_check_spark_engram(
            &[&tables[0], &tables[1]],
            &column_map,
            &mut serving_targets,
            &mut readback,
            Duration::from_secs(5),
        )
        .unwrap_err();
        match err {
            EngramRemoteError::SpotCheckMismatch {
                layer,
                column,
                row,
                rank,
                first_diff_byte,
                expected,
                actual,
                ..
            } => {
                assert_eq!(layer, 1);
                assert_eq!(column, 7);
                assert_eq!(row, target_row);
                assert_eq!(rank, loc.rank);
                assert_eq!(first_diff_byte, flip_byte);
                assert_eq!(expected, before_byte);
                assert_eq!(actual, before_byte ^ 0x01);
            }
            other => panic!("expected SpotCheckMismatch, got {other:?}"),
        }
    }

    /// RFC #425 R2 §3, §4c & G5:
    /// - Full V4.1 `EngramBatchStaging` + `EngramLookahead` over real `ENGRAM_ROWS` sparse files
    ///   (both FP8 264 B and NVFP4 144 B) reading via Spark RemoteArena (`Placement::Spark`,
    ///   2 MiB THP-backed `RowCache`, per-lane registered Uncached scratch).
    /// - Mid-burst rank death on rank 1 triggers `#408` drain (`destroy_set` + terminal `failure_sink`),
    ///   releases `DmaHold` after proven quiescence, and fails over cleanly to local `MappedTable`
    ///   with ZERO corrupt bytes!
    /// - Failed `Lookup::Wait` slots explicitly re-read from local `MappedTable` (never Spark).
    #[test]
    fn rank_death_mid_burst_drains_and_fails_over_to_local_mapped_table_with_zero_corrupt_bytes() {
        let _lifecycle = crate::remote_arena::mock::thp_lifecycle_test_guard();
        let history = EngramHistory::new(2).unwrap();
        let batch = history
            .prepare(0, &[Some(11), Some(23), None, Some(37), Some(41)], 5)
            .unwrap();
        let row_ids = batch.prefetch_rows(0).unwrap();
        let mut distinct_ids = row_ids.clone();
        distinct_ids.sort_unstable();
        distinct_ids.dedup();

        // Build a real sparse FP8 EngramTable at official `ENGRAM_ROWS[0]` so `EngramBatchStaging`
        // runs the exact production gather path!
        let wf = tempfile::NamedTempFile::new().unwrap();
        let sf = tempfile::NamedTempFile::new().unwrap();
        wf.as_file().set_len(ENGRAM_ROWS[0] * 256).unwrap();
        sf.as_file().set_len(ENGRAM_ROWS[0] * 8).unwrap();
        for &row in &distinct_ids {
            let w: Vec<u8> = (0..256).map(|c| ((row + c as u64 * 5) % 251) as u8).collect();
            let s: Vec<u8> = (0..8).map(|c| ((row + c as u64 * 13 + 1) % 197) as u8).collect();
            wf.as_file().write_all_at(&w, row * 256).unwrap();
            sf.as_file().write_all_at(&s, row * 8).unwrap();
        }
        let open_pair = || {
            let wm = unsafe {
                MappedTable::single(
                    wf.path(),
                    0,
                    ENGRAM_ROWS[0],
                    RowFormat {
                        dtype: DType::U8,
                        width: 256,
                        row_bytes: 256,
                    },
                )
                .unwrap()
            };
            let sm = unsafe {
                MappedTable::single(
                    sf.path(),
                    0,
                    ENGRAM_ROWS[0],
                    RowFormat {
                        dtype: DType::U8,
                        width: 8,
                        row_bytes: 8,
                    },
                )
                .unwrap()
            };
            EngramTable::new(wm, sm).unwrap()
        };

        // Ground-truth local gather.
        let local_oracle = open_pair();
        let mut oracle_staging = EngramBatchStaging::new(8).unwrap();
        let expected_view = oracle_staging.gather(&local_oracle, &[&batch], 0).unwrap();
        let expected_w = expected_view.weights.to_vec();
        let expected_s = expected_view.scales.to_vec();
        let expected_mask = expected_view.text_mask.to_vec();

        // Build a Spark-backed table with a tiny synthetic 3-rank arena containing the batch's
        // exact rows (we map 1-layer, 24 official columns onto 3 small in-memory remote regions
        // by overriding only the row offsets we need — or use a custom compact 3-rank map matching
        // `ENGRAM_ROWS[0]` with remote offsets wrapped via a tiny sparse-aware test backend!).
        let local_reg = LiveHostRegistrar::new();
        let remote_reg = LiveHostRegistrar::new();

        // Map official V4.1 layer-0 columns across 3 ranks (8 columns per rank).
        let primes = cuteafd_core::engram_column_primes();
        let column_map = Arc::new(
            EngramColumnMap::from_layer_columns(&[&primes[0][..]], ENGRAM_FP8_ROW_BYTES, 3)
                .unwrap(),
        );

        // Sparse-backed in-memory remote backend representing the 3 Spark ranks' 31.5 GiB arenas
        // without physically allocating 94 GiB in RAM!
        struct SparseSparkBackend {
            local_reg: Arc<LiveHostRegistrar>,
            expected_rkey: u32,
            rows_by_offset: Arc<BTreeMap<u64, Vec<u8>>>,
            qps: Vec<LiveQp>,
            cq: VecDeque<CuteafdRemoteArenaWc>,
            fail_after_wrs: Option<usize>,
            wrs_done: usize,
            destroyed: bool,
        }
        impl SparseSparkBackend {
            fn new(
                local_reg: Arc<LiveHostRegistrar>,
                expected_rkey: u32,
                rows_by_offset: Arc<BTreeMap<u64, Vec<u8>>>,
                fail_after_wrs: Option<usize>,
            ) -> Self {
                Self {
                    local_reg,
                    expected_rkey,
                    rows_by_offset,
                    qps: (0..2)
                        .map(|i| LiveQp {
                            qp_num: 7000 + i as u32,
                            errored: false,
                            sq: VecDeque::new(),
                        })
                        .collect(),
                    cq: VecDeque::new(),
                    fail_after_wrs,
                    wrs_done: 0,
                    destroyed: false,
                }
            }
        }
        impl RemoteArenaBackend for SparseSparkBackend {
            fn num_qps(&self) -> usize {
                self.qps.len()
            }
            fn qp_nums(&self) -> Vec<u32> {
                self.qps.iter().map(|q| q.qp_num).collect()
            }
            fn window_per_qp(&self) -> usize {
                64
            }
            fn max_msg_sz(&self) -> u32 {
                64 * 1024
            }
            fn post(
                &mut self,
                qp_idx: usize,
                opcode: RemoteArenaOpcode,
                ops: &[CuteafdRemoteArenaOp],
            ) -> Result<u32, BackendPostError> {
                if self.destroyed || self.qps[qp_idx].errored {
                    return Err(BackendPostError {
                        posted: 0,
                        requested: ops.len() as u32,
                        detail: "QP errored/destroyed".into(),
                    });
                }
                let qp_num = self.qps[qp_idx].qp_num;
                for &op in ops {
                    if self.qps[qp_idx].errored {
                        self.cq.push_back(CuteafdRemoteArenaWc {
                            wr_id: op.wr_id,
                            status: CUTEAFD_REMOTE_ARENA_WC_WR_FLUSH_ERR,
                            opcode: 0xdead_0001,
                            qp_num,
                            vendor_err: 0,
                        });
                        continue;
                    }
                    if let Some(limit) = self.fail_after_wrs {
                        if self.wrs_done >= limit {
                            // Simulate rank death mid-burst!
                            self.qps[qp_idx].errored = true;
                            self.cq.push_back(CuteafdRemoteArenaWc {
                                wr_id: op.wr_id,
                                status: TEST_WC_REM_OP_ERR,
                                opcode: 0xbad0_beef,
                                qp_num,
                                vendor_err: 0x77,
                            });
                            continue;
                        }
                    }
                    assert_eq!(opcode, RemoteArenaOpcode::Read);
                    assert_eq!(op.rkey, self.expected_rkey);
                    let local = self.local_reg.lookup_local(op.local_region).unwrap();
                    let payload = self
                        .rows_by_offset
                        .get(&op.remote_offset)
                        .expect("populated remote row");
                    assert_eq!(payload.len(), op.bytes as usize);
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            payload.as_ptr(),
                            (local.ptr as *mut u8).add(op.local_offset as usize),
                            payload.len(),
                        );
                    }
                    self.wrs_done += 1;
                    self.cq.push_back(CuteafdRemoteArenaWc {
                        wr_id: op.wr_id,
                        status: CUTEAFD_REMOTE_ARENA_WC_SUCCESS,
                        opcode: CUTEAFD_REMOTE_ARENA_OP_READ,
                        qp_num,
                        vendor_err: 0,
                    });
                }
                Ok(ops.len() as u32)
            }
            fn poll(&mut self, out: &mut [CuteafdRemoteArenaWc]) -> Result<usize, RemoteArenaError> {
                let mut n = 0;
                while n < out.len() {
                    let Some(wc) = self.cq.pop_front() else {
                        break;
                    };
                    out[n] = wc;
                    n += 1;
                }
                Ok(n)
            }
            fn drain_qp(&mut self, qp_idx: usize, marker_wr_id: u64) -> Result<(), RemoteArenaError> {
                self.qps[qp_idx].errored = true;
                self.cq.push_back(CuteafdRemoteArenaWc {
                    wr_id: marker_wr_id,
                    status: CUTEAFD_REMOTE_ARENA_WC_WR_FLUSH_ERR,
                    opcode: 0xfeed_face,
                    qp_num: self.qps[qp_idx].qp_num,
                    vendor_err: 0,
                });
                Ok(())
            }
            fn destroy_set(&mut self) -> Result<(), RemoteArenaError> {
                self.destroyed = true;
                Ok(())
            }
        }

        // Populate exact packed `[weight|scale]` bytes per Spark rank.
        let mut rank_rows: [BTreeMap<u64, Vec<u8>>; 3] = Default::default();
        let mut packed = vec![0u8; ENGRAM_FP8_ROW_BYTES];
        for &row in &distinct_ids {
            local_oracle.pack_rows(&[row], &mut packed).unwrap();
            let loc = column_map.locate(0, row).unwrap();
            rank_rows[loc.rank].insert(loc.remote_offset, packed.clone());
        }
        let rank_rows = rank_rows.map(Arc::new);

        // Part A: Healthy Spark gather with tight RowCache share (32 cached + rest Uncached scratch!)
        let (sink_ok, failures_ok) = test_failure_sink();
        let mut healthy_table = open_pair();
        healthy_table
            .set_cache_with_thp_system(
                64,
                [32, 32],
                cuteafd_core::remote_arena::engram_row_cache_owner_tag(),
                &TestThpSystem,
            )
            .unwrap();
        assert!(healthy_table.cache().is_thp());
        let cache_mr = Arc::new(
            RegisteredRowCacheMr::register(
                Arc::clone(healthy_table.cache()),
                Arc::clone(&local_reg),
            )
            .unwrap(),
        );
        let scratch_pool = RegisteredScratchPool::new(
            2,
            256 * ENGRAM_FP8_ROW_BYTES,
            Arc::clone(&local_reg),
        )
        .unwrap();
        let rkeys = vec![0x9000, 0x9001, 0x9002];
        let make_engines = |fail_rank: Option<usize>, sink: &FailureSink| -> Vec<_> {
            (0..3)
                .map(|r| {
                    let limit = if fail_rank == Some(r) { Some(2) } else { None };
                    Arc::new(Mutex::new(
                        RemoteArenaEngine::with_failure_sink(
                            SparseSparkBackend::new(
                                Arc::clone(&local_reg),
                                rkeys[r],
                                Arc::clone(&rank_rows[r]),
                                limit,
                            ),
                            EngineConfig::default(),
                            Arc::clone(sink),
                        )
                        .unwrap(),
                    ))
                })
                .collect()
        };
        let healthy_reader = RemoteEngramLayerReader::new(
            0,
            Arc::clone(&column_map),
            Arc::clone(&cache_mr),
            rkeys.clone(),
            make_engines(None, &sink_ok),
            make_engines(None, &sink_ok),
            Arc::clone(&scratch_pool),
            Duration::from_secs(5),
        )
        .unwrap();
        healthy_table.attach_spark_reader(healthy_reader).unwrap();
        let mut spark_staging = EngramBatchStaging::new(8).unwrap();
        let healthy_view = spark_staging.gather(&healthy_table, &[&batch], 0).unwrap();
        assert_eq!(healthy_view.weights, expected_w.as_slice());
        assert_eq!(healthy_view.scales, expected_s.as_slice());
        assert_eq!(healthy_view.text_mask, expected_mask.as_slice());
        assert_eq!(failures_ok.load(Ordering::Acquire), 0);
        assert_eq!(healthy_table.cache().dma_held_slots(), 0);
        assert_eq!(scratch_pool.available_lanes(), 2);

        // Part B: Rank 1 dies mid-burst (after 2 WRs) -> `#408` drain runs, `failure_sink` fires,
        // `DmaHold` releases after proven quiescence, and `EngramBatchStaging::gather` fails over
        // cleanly to local `MappedTable` with ZERO corrupt bytes!
        let (sink_fail, failures_fail) = test_failure_sink();
        let mut dying_table = open_pair();
        dying_table.set_cache_shares([128, 64]).unwrap();
        let dying_mr = Arc::new(
            RegisteredRowCacheMr::register(
                Arc::clone(dying_table.cache()),
                Arc::clone(&local_reg),
            )
            .unwrap(),
        );
        let dying_prefill_engines = make_engines(Some(1), &sink_fail);
        let dying_decode_engines = make_engines(Some(1), &sink_fail);
        let dying_reader = RemoteEngramLayerReader::new(
            0,
            Arc::clone(&column_map),
            Arc::clone(&dying_mr),
            rkeys,
            dying_decode_engines,
            dying_prefill_engines.clone(),
            Arc::clone(&scratch_pool),
            Duration::from_secs(5),
        )
        .unwrap();
        dying_table.attach_spark_reader(dying_reader.clone()).unwrap();

        let mut failover_staging = EngramBatchStaging::new(8).unwrap();
        let failover_view = failover_staging.gather(&dying_table, &[&batch], 0).unwrap();
        // Exact byte equality with local oracle — ZERO corrupt bytes!
        assert_eq!(failover_view.weights, expected_w.as_slice());
        assert_eq!(failover_view.scales, expected_s.as_slice());
        assert_eq!(failover_view.text_mask, expected_mask.as_slice());
        // Rank 1 entered terminal state after `#408` drain (`destroy_set` + `failure_sink`).
        assert!(dying_prefill_engines[1].lock().unwrap().is_terminal());
        assert!(dying_prefill_engines[1].lock().unwrap().backend().destroyed);
        assert!(failures_fail.load(Ordering::Acquire) >= 1);
        assert!(!dying_reader.is_active());
        // All DmaHolds released cleanly after proven quiescence; zero leaked slots or scratch!
        assert_eq!(dying_table.cache().dma_held_slots(), 0);
        assert_eq!(dying_table.cache().dma_quarantined_slots(), 0);
        assert_eq!(scratch_pool.available_lanes(), 2);

        // Part C: Failed `Lookup::Wait` slots re-read explicitly from local `MappedTable` (never Spark)!
        let _ = remote_reg;
        let waiter_table = open_pair();
        let (filler_pins, filler_lookups) = waiter_table
            .cache()
            .acquire(&distinct_ids[..4], RowClass::Prefill);
        assert!(filler_lookups
            .iter()
            .all(|l| matches!(l, Lookup::Fill(_))));
        // Drop filler without publishing after a gather joins them -> Waiters see Failed and read local!
        let waiter_table = Arc::new(waiter_table);
        let t_clone = Arc::clone(&waiter_table);
        let b_clone = Arc::new(batch);
        let b_thread = Arc::clone(&b_clone);
        let handle = std::thread::spawn(move || {
            let mut st = EngramBatchStaging::new(8).unwrap();
            let v = st.gather(&t_clone, &[b_thread.as_ref()], 0).unwrap();
            (v.weights.to_vec(), v.scales.to_vec(), v.text_mask.to_vec())
        });
        std::thread::sleep(Duration::from_millis(15));
        drop(filler_pins);
        let (ww, ws, wm) = handle.join().unwrap();
        assert_eq!(ww, expected_w);
        assert_eq!(ws, expected_s);
        assert_eq!(wm, expected_mask);
    }

    /// Live RDMA engine drop-order test (RFC #425 R2 B1 & §4c):
    /// Start an async RDMA READ with deferred CQEs (`auto_complete = false`), drop `Pins` BEFORE
    /// the CQE arrives -> slots stay strictly DMA-quarantined (`dma_quarantined == slots.len()`)
    /// until the CQE completes and `RemoteArenaEngine` drops its `TransferHold` (`DmaHold`)!
    #[test]
    fn live_rdma_engine_pins_dropped_before_cqe_quarantines_slots_until_cqe_drops_dma_hold() {
        let _lifecycle = crate::remote_arena::mock::thp_lifecycle_test_guard();
        let (_files, tables, column_map) = make_compact_engram_tables(EngramEncoding::Fp8, false, 32);
        let local_reg = LiveHostRegistrar::new();
        let remote_reg = LiveHostRegistrar::new();
        let mut spark_arenas = setup_spark_arenas(&column_map, &remote_reg);
        let (sink, _) = test_failure_sink();

        // Fill + transition to serving.
        let mut fill_engines: Vec<_> = (0..3)
            .map(|_| {
                RemoteArenaEngine::with_failure_sink(
                    LiveMemoryRdmaBackend::new(
                        Arc::clone(&local_reg),
                        Arc::clone(&remote_reg),
                        2,
                        32,
                        64 * 1024,
                    ),
                    EngineConfig::default(),
                    Arc::clone(&sink),
                )
                .unwrap()
            })
            .collect();
        let fill_rkeys: Vec<u32> = spark_arenas.iter().map(|a| a.mr().unwrap().rkey).collect();
        let mut staging =
            RegisteredHostBuffer::allocate_and_register(64 * 1024, Arc::clone(&local_reg)).unwrap();
        let mut fill_targets: Vec<_> = fill_engines
            .iter_mut()
            .zip(&fill_rkeys)
            .map(|(engine, &fill_rkey)| SparkRankFillTarget { engine, fill_rkey })
            .collect();
        fill_spark_engram(
            &[&tables[0], &tables[1]],
            &column_map,
            &mut fill_targets,
            &mut staging,
            Duration::from_secs(5),
        )
        .unwrap();
        let serving_rkeys: Vec<u32> = spark_arenas
            .iter_mut()
            .map(|a| a.transition_engram_to_serving().unwrap().rkey)
            .collect();

        // Create deferred-completion read engines (`auto_complete = false`).
        let deferred_engines: Vec<_> = (0..3)
            .map(|_| {
                let mut backend = LiveMemoryRdmaBackend::new(
                    Arc::clone(&local_reg),
                    Arc::clone(&remote_reg),
                    2,
                    32,
                    64 * 1024,
                );
                backend.auto_complete = false;
                Arc::new(Mutex::new(
                    RemoteArenaEngine::with_failure_sink(
                        backend,
                        EngineConfig::default(),
                        Arc::clone(&sink),
                    )
                    .unwrap(),
                ))
            })
            .collect();

        let mut table0 = tables.into_iter().next().unwrap();
        table0.set_cache_shares([4, 2]).unwrap();
        let cache_mr = Arc::new(
            RegisteredRowCacheMr::register(Arc::clone(table0.cache()), Arc::clone(&local_reg))
                .unwrap(),
        );
        let scratch_pool =
            RegisteredScratchPool::new(1, 64 * ENGRAM_FP8_ROW_BYTES, Arc::clone(&local_reg))
                .unwrap();
        let reader = RemoteEngramLayerReader::new(
            0,
            Arc::new(column_map),
            cache_mr,
            serving_rkeys,
            deferred_engines.clone(),
            deferred_engines.clone(),
            scratch_pool,
            Duration::from_secs(5),
        )
        .unwrap();

        let ids = [0u64, 32, 64, 96]; // 4 rows spanning ranks
        let (mut pins, lookups) = table0.cache().acquire(&ids, RowClass::Prefill);
        let slots: Vec<u32> = lookups
            .iter()
            .map(|l| match *l {
                Lookup::Fill(s) => s,
                other => panic!("expected Fill, got {other:?}"),
            })
            .collect();
        let hold = pins.hold_for_dma(&slots).unwrap();
        let mut active = reader
            .start_read(&ids, &slots, Some(hold), &[], ReadPriority::Prefill)
            .unwrap();
        // Not completed yet (CQEs deferred).
        assert!(!active.poll().unwrap());

        // Cancel request: drop `Pins` BEFORE CQE arrives!
        drop(pins);
        // All 4 slots MUST stay quarantined (unreusable!) while HCA DMA is still in flight!
        assert_eq!(table0.cache().dma_held_slots(), 4);
        assert_eq!(table0.cache().dma_quarantined_slots(), 4);
        assert_eq!(table0.cache().room(RowClass::Prefill), 2); // only 2 of 6 slots usable!

        // Now deliver all deferred CQEs and poll -> `RemoteArenaEngine` drops `TransferHold` (`DmaHold`)!
        for eng in &deferred_engines {
            eng.lock().unwrap().backend_mut().complete_all_qps();
        }
        assert!(active.poll().unwrap());
        assert_eq!(table0.cache().dma_held_slots(), 0);
        assert_eq!(table0.cache().dma_quarantined_slots(), 0);
        assert_eq!(table0.cache().room(RowClass::Prefill), 4);

        // Also verify `EngramLookahead` sees `Placement::Spark` (NOT `Remote`!).
        table0.attach_spark_reader(reader).unwrap();
        let t0 = Arc::new(table0);
        let ahead = EngramLookahead::new([Arc::clone(&t0), Arc::clone(&t0)], 1).unwrap();
        let _h = ahead.start(
            EngramHistory::new(2).unwrap(),
            vec![Some(1)],
            TableUnitPlan::new(vec![1], 1),
        );
    }

    /// Helper that builds a compact 3-rank filled+serving Spark fixture for targeted backoff,
    /// error-drain, submit-failure, timeout, and early-drop regression tests.
    struct FilledSparkFixture {
        _files: Vec<tempfile::NamedTempFile>,
        tables: [EngramTable; 2],
        column_map: Arc<EngramColumnMap>,
        local_reg: Arc<LiveHostRegistrar>,
        remote_reg: Arc<LiveHostRegistrar>,
        _spark_arenas: Vec<CommittedRemoteArena<LiveHostRegistrar>>,
        serving_rkeys: Vec<u32>,
    }

    fn build_filled_spark_fixture(col_rows: u64) -> FilledSparkFixture {
        let (_files, tables, column_map) = make_compact_engram_tables(EngramEncoding::Fp8, false, col_rows);
        let local_reg = LiveHostRegistrar::new();
        let remote_reg = LiveHostRegistrar::new();
        let mut spark_arenas = setup_spark_arenas(&column_map, &remote_reg);
        let (sink, _) = test_failure_sink();
        let mut fill_engines: Vec<_> = (0..column_map.num_ranks())
            .map(|_| {
                RemoteArenaEngine::with_failure_sink(
                    LiveMemoryRdmaBackend::new(
                        Arc::clone(&local_reg),
                        Arc::clone(&remote_reg),
                        2,
                        32,
                        64 * 1024,
                    ),
                    EngineConfig::default(),
                    Arc::clone(&sink),
                )
                .unwrap()
            })
            .collect();
        let fill_rkeys: Vec<u32> = spark_arenas.iter().map(|a| a.mr().unwrap().rkey).collect();
        let mut staging =
            RegisteredHostBuffer::allocate_and_register(64 * 1024, Arc::clone(&local_reg)).unwrap();
        let mut targets: Vec<_> = fill_engines
            .iter_mut()
            .zip(&fill_rkeys)
            .map(|(engine, &fill_rkey)| SparkRankFillTarget { engine, fill_rkey })
            .collect();
        fill_spark_engram(
            &[&tables[0], &tables[1]],
            &column_map,
            &mut targets,
            &mut staging,
            Duration::from_secs(5),
        )
        .unwrap();
        let serving_rkeys: Vec<u32> = spark_arenas
            .iter_mut()
            .map(|a| a.transition_engram_to_serving().unwrap().rkey)
            .collect();
        FilledSparkFixture {
            _files,
            tables,
            column_map: Arc::new(column_map),
            local_reg,
            remote_reg,
            _spark_arenas: spark_arenas,
            serving_rkeys,
        }
    }

    /// Regression test for Review #1233 [IMPORTANT #1]:
    /// `ActiveRemoteEngramRead::finish` uses progressive backoff (spin -> yield -> bounded sleep)
    /// rather than tight busy-spinning on every iteration.
    #[test]
    fn finish_uses_progressive_backoff_instead_of_busy_spinning() {
        let _lifecycle = crate::remote_arena::mock::thp_lifecycle_test_guard();
        let fixture = build_filled_spark_fixture(32);
        let (sink, _) = test_failure_sink();
        let engines: Vec<_> = (0..3)
            .map(|_| {
                let mut backend = LiveMemoryRdmaBackend::new(
                    Arc::clone(&fixture.local_reg),
                    Arc::clone(&fixture.remote_reg),
                    2,
                    32,
                    64 * 1024,
                );
                backend.auto_complete = false;
                Arc::new(Mutex::new(
                    RemoteArenaEngine::with_failure_sink(
                        backend,
                        EngineConfig::default(),
                        Arc::clone(&sink),
                    )
                    .unwrap(),
                ))
            })
            .collect();

        let table0 = &fixture.tables[0];
        let cache_mr = Arc::new(
            RegisteredRowCacheMr::register(Arc::clone(table0.cache()), Arc::clone(&fixture.local_reg))
                .unwrap(),
        );
        let scratch_pool = RegisteredScratchPool::new(
            1,
            64 * ENGRAM_FP8_ROW_BYTES,
            Arc::clone(&fixture.local_reg),
        )
        .unwrap();
        let reader = RemoteEngramLayerReader::new(
            0,
            Arc::clone(&fixture.column_map),
            cache_mr,
            fixture.serving_rkeys.clone(),
            engines.clone(),
            engines.clone(),
            Arc::clone(&scratch_pool),
            Duration::from_secs(2),
        )
        .unwrap();

        let cached_ids = [0u64, 32, 64]; // spans all 3 ranks
        let uncached_ids = [1u64, 33, 65];
        let (mut pins, lookups) = table0.cache().acquire(&cached_ids, RowClass::Prefill);
        let slots: Vec<u32> = lookups
            .iter()
            .map(|l| match *l {
                Lookup::Fill(s) => s,
                other => panic!("expected Fill, got {other:?}"),
            })
            .collect();
        let hold = pins.hold_for_dma(&slots).unwrap();
        let mut active = reader
            .start_read(&cached_ids, &slots, Some(hold), &uncached_ids, ReadPriority::Prefill)
            .unwrap();

        let completer_engines = engines.clone();
        let completer = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(25));
            for eng in &completer_engines {
                eng.lock().unwrap().backend_mut().complete_all_qps();
            }
        });

        active.finish().unwrap();
        completer.join().unwrap();

        let total_polls: usize = engines
            .iter()
            .map(|e| e.lock().unwrap().backend().poll_calls)
            .sum();
        assert!(
            total_polls < 4_000,
            "finish() polled {total_polls} times over 25 ms — progressive backoff should avoid busy-spinning"
        );
        assert_eq!(table0.cache().dma_held_slots(), 0);
        assert_eq!(pins.publish_landed(&slots).unwrap(), cached_ids.len());
        drop(active);
        assert_eq!(scratch_pool.available_lanes(), 1);
    }

    /// Regression test for Review #1233 [IMPORTANT #5]:
    /// When **rank 0** fails mid-burst while ranks 1 & 2 are still pending (both when ranks 1 & 2
    /// complete normally AND when rank 2 hangs and requires `#408` `fail_and_drain`), EVERY
    /// `DmaHold` slot and EVERY `ScratchLease` slot MUST be released cleanly with ZERO leaks!
    #[test]
    fn rank_zero_failure_drains_remaining_ranks_and_leaks_zero_dma_holds_or_scratch() {
        let _lifecycle = crate::remote_arena::mock::thp_lifecycle_test_guard();
        let fixture = build_filled_spark_fixture(32);
        let fast_cfg = EngineConfig {
            drain_timeout: Duration::from_millis(20),
            ..EngineConfig::default()
        };
        for hang_rank2 in [false, true] {
            let (sink, failures) = test_failure_sink();
            let engines: Vec<_> = (0..3)
                .map(|rank| {
                    let mut backend = LiveMemoryRdmaBackend::new(
                        Arc::clone(&fixture.local_reg),
                        Arc::clone(&fixture.remote_reg),
                        2,
                        32,
                        64 * 1024,
                    );
                    if rank == 0 {
                        // Rank 0 fails immediately on first WR!
                        backend.fail_after_wrs = Some(0);
                    } else if rank == 2 && hang_rank2 {
                        // Rank 2 never delivers CQEs on its own -> must be `#408`-drained after bound!
                        backend.auto_complete = false;
                    }
                    Arc::new(Mutex::new(
                        RemoteArenaEngine::with_failure_sink(
                            backend,
                            fast_cfg.clone(),
                            Arc::clone(&sink),
                        )
                        .unwrap(),
                    ))
                })
                .collect();

            let table0 = &fixture.tables[0];
            let cache_mr = Arc::new(
                RegisteredRowCacheMr::register(
                    Arc::clone(table0.cache()),
                    Arc::clone(&fixture.local_reg),
                )
                .unwrap(),
            );
            let scratch_pool = RegisteredScratchPool::new(
                1,
                64 * ENGRAM_FP8_ROW_BYTES,
                Arc::clone(&fixture.local_reg),
            )
            .unwrap();
            let reader = RemoteEngramLayerReader::new(
                0,
                Arc::clone(&fixture.column_map),
                cache_mr,
                fixture.serving_rkeys.clone(),
                engines.clone(),
                engines.clone(),
                Arc::clone(&scratch_pool),
                Duration::from_millis(25),
            )
            .unwrap();

            // Rows 0, 32, 64 span ranks 0, 1, 2 (both cached under DmaHold and uncached in scratch).
            let cached_ids = [0u64, 32, 64];
            let uncached_ids = [1u64, 33, 65];
            let (mut pins, lookups) = table0.cache().acquire(&cached_ids, RowClass::Prefill);
            let slots: Vec<u32> = lookups
                .iter()
                .map(|l| match *l {
                    Lookup::Fill(s) => s,
                    other => panic!("expected Fill, got {other:?}"),
                })
                .collect();
            let hold = pins.hold_for_dma(&slots).unwrap();
            assert_eq!(table0.cache().dma_held_slots(), 3);

            let mut active = reader
                .start_read(&cached_ids, &slots, Some(hold), &uncached_ids, ReadPriority::Prefill)
                .unwrap();
            assert_eq!(scratch_pool.available_lanes(), 0);

            // Rank 0 fails inside `poll`/`finish`; ranks 1 & 2 MUST be drained cleanly!
            let err = active
                .finish()
                .expect_err("rank 0 failure must return error");
            assert!(
                !reader.is_active(),
                "reader must become terminal after rank 0 failure (err={err:#})"
            );
            assert!(engines[0].lock().unwrap().is_terminal());
            assert!(!engines[1].lock().unwrap().is_terminal(), "healthy rank 1 should retire cleanly without forced drain");
            assert_eq!(
                engines[2].lock().unwrap().is_terminal(),
                hang_rank2,
                "rank 2 should be #408-drained iff it hung past the drain bound"
            );
            assert!(failures.load(Ordering::Acquire) >= 1);

            // Zero leaked DmaHold slots and zero leaked ScratchLease slots EVEN BEFORE dropping active/pins!
            assert_eq!(table0.cache().dma_held_slots(), 0, "hang_rank2={hang_rank2}: leaked DmaHold");
            assert_eq!(scratch_pool.available_lanes(), 1, "hang_rank2={hang_rank2}: leaked ScratchLease");
            drop(active);
            drop(pins);
            assert_eq!(table0.cache().dma_quarantined_slots(), 0, "hang_rank2={hang_rank2}: leaked quarantined slots");
            assert_eq!(scratch_pool.available_lanes(), 1);
            // Subsequent scratch acquisition succeeds immediately (no deadlock!).
            let lease = scratch_pool.acquire(Duration::from_millis(50)).unwrap();
            drop(lease);
        }
    }

    /// Regression test for Review #1233 [IMPORTANT #5]:
    /// Covers ALL remaining error/cleanup paths in `RemoteEngramLayerReader` / `ActiveRemoteEngramRead`:
    /// 1. `start_read` submit failure on rank 1 after rank 0 already submitted.
    /// 2. `finish` timeout on hung deferred ranks.
    /// 3. Early `Drop` of `ActiveRemoteEngramRead` when healthy ranks complete during drain.
    /// 4. Early `Drop` of `ActiveRemoteEngramRead` when deferred ranks hang past the drain bound.
    #[test]
    fn start_read_submit_failure_timeout_and_early_drop_never_leak_dma_holds_or_scratch() {
        let _lifecycle = crate::remote_arena::mock::thp_lifecycle_test_guard();
        let fixture = build_filled_spark_fixture(32);
        // The <200ms cleanup assertions distinguish the 5ms grace from
        // the default 500ms drain bound; do not shorten that bound here.
        let fast_cfg = EngineConfig::default();
        let cached_ids = [0u64, 32, 64]; // ranks 0, 1, 2
        let uncached_ids = [1u64, 33, 65];

        // 1. `start_read` submit failure on rank 1 after rank 0 already submitted!
        {
            let (sink, _) = test_failure_sink();
            let engines: Vec<_> = (0..3)
                .map(|rank| {
                    let mut backend = LiveMemoryRdmaBackend::new(
                        Arc::clone(&fixture.local_reg),
                        Arc::clone(&fixture.remote_reg),
                        2,
                        32,
                        64 * 1024,
                    );
                    if rank == 1 {
                        // Force immediate `post` failure inside `submit` on rank 1!
                        for qp in &mut backend.qps {
                            qp.errored = true;
                        }
                    }
                    Arc::new(Mutex::new(
                        RemoteArenaEngine::with_failure_sink(
                            backend,
                            fast_cfg.clone(),
                            Arc::clone(&sink),
                        )
                        .unwrap(),
                    ))
                })
                .collect();
            let table0 = &fixture.tables[0];
            let cache_mr = Arc::new(
                RegisteredRowCacheMr::register(Arc::clone(table0.cache()), Arc::clone(&fixture.local_reg))
                    .unwrap(),
            );
            let scratch_pool = RegisteredScratchPool::new(
                1,
                64 * ENGRAM_FP8_ROW_BYTES,
                Arc::clone(&fixture.local_reg),
            )
            .unwrap();
            let reader = RemoteEngramLayerReader::new(
                0,
                Arc::clone(&fixture.column_map),
                cache_mr,
                fixture.serving_rkeys.clone(),
                engines.clone(),
                engines.clone(),
                Arc::clone(&scratch_pool),
                Duration::from_millis(25),
            )
            .unwrap();

            let (mut pins, lookups) = table0.cache().acquire(&cached_ids, RowClass::Prefill);
            let slots: Vec<u32> = lookups.iter().map(|l| match *l { Lookup::Fill(s) => s, other => panic!("{other:?}") }).collect();
            let hold = pins.hold_for_dma(&slots).unwrap();
            assert!(
                reader
                    .start_read(&cached_ids, &slots, Some(hold), &uncached_ids, ReadPriority::Prefill)
                    .is_err(),
                "rank 1 submit failure must return Err"
            );
            assert!(!reader.is_active());
            assert_eq!(table0.cache().dma_held_slots(), 0, "submit failure must not leak DmaHold");
            assert_eq!(scratch_pool.available_lanes(), 1, "submit failure must not leak ScratchLease");
            drop(pins);
            assert_eq!(table0.cache().dma_quarantined_slots(), 0);
        }

        // 2. `finish` timeout on hung deferred ranks -> `#408` drains pending engines with zero leaks.
        {
            let (sink, failures) = test_failure_sink();
            let engines: Vec<_> = (0..3)
                .map(|_| {
                    let mut backend = LiveMemoryRdmaBackend::new(
                        Arc::clone(&fixture.local_reg),
                        Arc::clone(&fixture.remote_reg),
                        2,
                        32,
                        64 * 1024,
                    );
                    backend.auto_complete = false;
                    Arc::new(Mutex::new(
                        RemoteArenaEngine::with_failure_sink(
                            backend,
                            fast_cfg.clone(),
                            Arc::clone(&sink),
                        )
                        .unwrap(),
                    ))
                })
                .collect();
            let table0 = &fixture.tables[0];
            let cache_mr = Arc::new(
                RegisteredRowCacheMr::register(Arc::clone(table0.cache()), Arc::clone(&fixture.local_reg))
                    .unwrap(),
            );
            let scratch_pool = RegisteredScratchPool::new(
                1,
                64 * ENGRAM_FP8_ROW_BYTES,
                Arc::clone(&fixture.local_reg),
            )
            .unwrap();
            let reader = RemoteEngramLayerReader::new(
                0,
                Arc::clone(&fixture.column_map),
                cache_mr,
                fixture.serving_rkeys.clone(),
                engines.clone(),
                engines.clone(),
                Arc::clone(&scratch_pool),
                Duration::from_millis(20),
            )
            .unwrap();

            let (mut pins, lookups) = table0.cache().acquire(&cached_ids, RowClass::Prefill);
            let slots: Vec<u32> = lookups.iter().map(|l| match *l { Lookup::Fill(s) => s, other => panic!("{other:?}") }).collect();
            let hold = pins.hold_for_dma(&slots).unwrap();
            let mut active = reader
                .start_read(&cached_ids, &slots, Some(hold), &uncached_ids, ReadPriority::Prefill)
                .unwrap();
            let err = active.finish().expect_err("hung ranks must time out");
            assert!(err.to_string().contains("timed out"), "{err:#}");
            assert!(!reader.is_active());
            assert!(failures.load(Ordering::Acquire) >= 1);
            assert!(engines.iter().all(|e| e.lock().unwrap().is_terminal()));
            assert_eq!(table0.cache().dma_held_slots(), 0, "timeout must not leak DmaHold");
            assert_eq!(scratch_pool.available_lanes(), 1, "timeout must not leak ScratchLease");
            drop(active);
            drop(pins);
            assert_eq!(table0.cache().dma_quarantined_slots(), 0);
        }

        // 3 & 4. Early `Drop` of `ActiveRemoteEngramRead` (both healthy completion AND hung drain).
        for complete_async in [true, false] {
            let (sink, _) = test_failure_sink();
            let engines: Vec<_> = (0..3)
                .map(|_| {
                    let mut backend = LiveMemoryRdmaBackend::new(
                        Arc::clone(&fixture.local_reg),
                        Arc::clone(&fixture.remote_reg),
                        2,
                        32,
                        64 * 1024,
                    );
                    backend.auto_complete = false;
                    Arc::new(Mutex::new(
                        RemoteArenaEngine::with_failure_sink(
                            backend,
                            fast_cfg.clone(),
                            Arc::clone(&sink),
                        )
                        .unwrap(),
                    ))
                })
                .collect();
            let table0 = &fixture.tables[0];
            let cache_mr = Arc::new(
                RegisteredRowCacheMr::register(Arc::clone(table0.cache()), Arc::clone(&fixture.local_reg))
                    .unwrap(),
            );
            let scratch_pool = RegisteredScratchPool::new(
                1,
                64 * ENGRAM_FP8_ROW_BYTES,
                Arc::clone(&fixture.local_reg),
            )
            .unwrap();
            let reader = RemoteEngramLayerReader::new(
                0,
                Arc::clone(&fixture.column_map),
                cache_mr,
                fixture.serving_rkeys.clone(),
                engines.clone(),
                engines.clone(),
                Arc::clone(&scratch_pool),
                Duration::from_millis(25),
            )
            .unwrap();

            let (mut pins, lookups) = table0.cache().acquire(&cached_ids, RowClass::Prefill);
            let slots: Vec<u32> = lookups.iter().map(|l| match *l { Lookup::Fill(s) => s, other => panic!("{other:?}") }).collect();
            let hold = pins.hold_for_dma(&slots).unwrap();
            let active = reader
                .start_read(&cached_ids, &slots, Some(hold), &uncached_ids, ReadPriority::Prefill)
                .unwrap();

            // Keep reads deferred through submission. The healthy mock delivers CQEs
            // on the drain's first poll, rather than racing a helper thread against
            // the short wall-clock grace. The hung mock never completes normally.
            let polls_before_drop: Vec<_> = engines.iter().map(|eng| {
                let mut eng = eng.lock().unwrap();
                let backend = eng.backend_mut();
                assert!(backend.qps.iter().any(|qp| !qp.sq.is_empty()));
                backend.complete_on_poll = complete_async;
                backend.poll_calls
            }).collect();

            // Drop early without calling finish: retirement must happen in Drop.
            drop(active);
            for (eng, before) in engines.iter().zip(polls_before_drop) {
                let eng = eng.lock().unwrap();
                assert!(eng.backend().poll_calls > before, "Drop must poll pending work");
                assert_eq!(eng.is_terminal(), !complete_async);
            }

            assert_eq!(
                reader.is_active(),
                complete_async,
                "complete_async={complete_async}: healthy early-drop drain should preserve reader health, hung drain should mark terminal"
            );
            assert_eq!(table0.cache().dma_held_slots(), 0, "early drop must not leak DmaHold");
            assert_eq!(scratch_pool.available_lanes(), 1, "early drop must not leak ScratchLease");
            drop(pins);
            assert_eq!(table0.cache().dma_quarantined_slots(), 0);
        }
    }

    /// Regression test for Review #1233 [IMPORTANT #6]:
    /// Exercises the exact production `EngramPipeline` Spark table wiring
    /// (`cuteafd_loader::configure_engram_tables_with_placement`) over BOTH official-sized sparse
    /// layers, proving:
    /// (a) Strict 2 MiB THP `RowCache`s are installed BEFORE the reader factory runs, real
    ///     `RemoteEngramLayerReader`s register `tables[i].cache()`, and RDMA READ bytes land into
    ///     each table's exact THP `RowCache` matching the local oracle byte-for-byte.
    /// (b) A factory returning a `RemoteEngramLayerReader` bound to a different `RowCache` fails
    ///     closed inside `attach_spark_reader`.
    #[test]
    fn pipeline_spark_wiring_installs_thp_row_caches_lands_exact_bytes_and_rejects_cache_mismatch() {
        let _lifecycle = crate::remote_arena::mock::thp_lifecycle_test_guard();
        let history = EngramHistory::new(2).unwrap();
        let batch = history
            .prepare(0, &[Some(11), Some(23), None, Some(37)], 4)
            .unwrap();
        let distinct_per_layer: [Vec<u64>; 2] = [0, 1].map(|layer| {
            let mut ids = batch.prefetch_rows(layer).unwrap();
            ids.sort_unstable();
            ids.dedup();
            ids
        });

        // Build sparse official-size FP8 files for BOTH layer 0 and layer 1.
        let files: [(tempfile::NamedTempFile, tempfile::NamedTempFile); 2] = [0, 1].map(|layer| {
            let wf = tempfile::NamedTempFile::new().unwrap();
            let sf = tempfile::NamedTempFile::new().unwrap();
            wf.as_file().set_len(ENGRAM_ROWS[layer] * 256).unwrap();
            sf.as_file().set_len(ENGRAM_ROWS[layer] * 8).unwrap();
            for &row in &distinct_per_layer[layer] {
                let w: Vec<u8> = (0..256)
                    .map(|c| ((layer as u64 * 97 + row + c as u64 * 5) % 251) as u8)
                    .collect();
                let s: Vec<u8> = (0..8)
                    .map(|c| ((layer as u64 * 53 + row + c as u64 * 13 + 1) % 197) as u8)
                    .collect();
                wf.as_file().write_all_at(&w, row * 256).unwrap();
                sf.as_file().write_all_at(&s, row * 8).unwrap();
            }
            (wf, sf)
        });
        let open_tables = || -> [EngramTable; 2] {
            [0, 1].map(|layer| {
                let wm = unsafe {
                    MappedTable::single(
                        files[layer].0.path(),
                        0,
                        ENGRAM_ROWS[layer],
                        RowFormat { dtype: DType::U8, width: 256, row_bytes: 256 },
                    )
                    .unwrap()
                };
                let sm = unsafe {
                    MappedTable::single(
                        files[layer].1.path(),
                        0,
                        ENGRAM_ROWS[layer],
                        RowFormat { dtype: DType::U8, width: 8, row_bytes: 8 },
                    )
                    .unwrap()
                };
                EngramTable::new(wm, sm).unwrap()
            })
        };

        // Ground-truth local oracle across both layers.
        let oracle_tables = open_tables();
        let mut oracle_staging = EngramBatchStaging::new(8).unwrap();
        let expected: [(Vec<u8>, Vec<u8>, Vec<u8>); 2] = [0, 1].map(|layer| {
            let view = oracle_staging.gather(&oracle_tables[layer], &[&batch], layer).unwrap();
            (view.weights.to_vec(), view.scales.to_vec(), view.text_mask.to_vec())
        });

        let primes = cuteafd_core::engram_column_primes();
        let column_map = Arc::new(
            EngramColumnMap::from_layer_columns(&[&primes[0][..], &primes[1][..]], ENGRAM_FP8_ROW_BYTES, 3)
                .unwrap(),
        );
        let mut rank_rows: [BTreeMap<u64, Vec<u8>>; 3] = Default::default();
        let mut packed = vec![0u8; ENGRAM_FP8_ROW_BYTES];
        for layer in 0..2 {
            for &row in &distinct_per_layer[layer] {
                oracle_tables[layer].pack_rows(&[row], &mut packed).unwrap();
                let loc = column_map.locate(layer, row).unwrap();
                rank_rows[loc.rank].insert(loc.remote_offset, packed.clone());
            }
        }
        let rank_rows = rank_rows.map(Arc::new);

        struct SparseRdmaBackend {
            local_reg: Arc<LiveHostRegistrar>,
            expected_rkey: u32,
            rows_by_offset: Arc<BTreeMap<u64, Vec<u8>>>,
            qps: Vec<LiveQp>,
            cq: VecDeque<CuteafdRemoteArenaWc>,
            reads_executed: Arc<AtomicUsize>,
        }
        impl RemoteArenaBackend for SparseRdmaBackend {
            fn num_qps(&self) -> usize { self.qps.len() }
            fn qp_nums(&self) -> Vec<u32> { self.qps.iter().map(|q| q.qp_num).collect() }
            fn window_per_qp(&self) -> usize { 64 }
            fn max_msg_sz(&self) -> u32 { 64 * 1024 }
            fn post(&mut self, qp_idx: usize, opcode: RemoteArenaOpcode, ops: &[CuteafdRemoteArenaOp]) -> Result<u32, BackendPostError> {
                assert_eq!(opcode, RemoteArenaOpcode::Read);
                let qp_num = self.qps[qp_idx].qp_num;
                for &op in ops {
                    assert_eq!(op.rkey, self.expected_rkey);
                    let local = self.local_reg.lookup_local(op.local_region).unwrap();
                    let payload = self.rows_by_offset.get(&op.remote_offset).expect("populated remote row");
                    assert_eq!(payload.len(), op.bytes as usize);
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            payload.as_ptr(),
                            (local.ptr as *mut u8).add(op.local_offset as usize),
                            payload.len(),
                        );
                    }
                    self.reads_executed.fetch_add(1, Ordering::Relaxed);
                    self.cq.push_back(CuteafdRemoteArenaWc {
                        wr_id: op.wr_id,
                        status: CUTEAFD_REMOTE_ARENA_WC_SUCCESS,
                        opcode: CUTEAFD_REMOTE_ARENA_OP_READ,
                        qp_num,
                        vendor_err: 0,
                    });
                }
                Ok(ops.len() as u32)
            }
            fn poll(&mut self, out: &mut [CuteafdRemoteArenaWc]) -> Result<usize, RemoteArenaError> {
                let mut n = 0;
                while n < out.len() {
                    let Some(wc) = self.cq.pop_front() else { break };
                    out[n] = wc;
                    n += 1;
                }
                Ok(n)
            }
            fn drain_qp(&mut self, qp_idx: usize, marker_wr_id: u64) -> Result<(), RemoteArenaError> {
                self.cq.push_back(CuteafdRemoteArenaWc {
                    wr_id: marker_wr_id,
                    status: CUTEAFD_REMOTE_ARENA_WC_WR_FLUSH_ERR,
                    opcode: 0,
                    qp_num: self.qps[qp_idx].qp_num,
                    vendor_err: 0,
                });
                Ok(())
            }
            fn destroy_set(&mut self) -> Result<(), RemoteArenaError> { Ok(()) }
        }

        let local_reg = LiveHostRegistrar::new();
        let (sink, failures) = test_failure_sink();
        let reads_executed = Arc::new(AtomicUsize::new(0));
        let rkeys = vec![0xA000, 0xA001, 0xA002];
        let make_engines = || -> Vec<_> {
            (0..3)
                .map(|r| {
                    Arc::new(Mutex::new(
                        RemoteArenaEngine::with_failure_sink(
                            SparseRdmaBackend {
                                local_reg: Arc::clone(&local_reg),
                                expected_rkey: rkeys[r],
                                rows_by_offset: Arc::clone(&rank_rows[r]),
                                qps: (0..2)
                                    .map(|i| LiveQp { qp_num: 8000 + i, errored: false, sq: VecDeque::new() })
                                    .collect(),
                                cq: VecDeque::new(),
                                reads_executed: Arc::clone(&reads_executed),
                            },
                            EngineConfig::default(),
                            Arc::clone(&sink),
                        )
                        .unwrap(),
                    ))
                })
                .collect()
        };

        let shape = cuteafd_loader::EngramStagingShape::new(64, 1, 1).unwrap();
        let placement = cuteafd_loader::formats::mapped_preload::MappedPlacement::resolve(4, 2, 0, 0, 0);
        let decision = cuteafd_core::remote_arena::EngramPlacementDecision {
            requested: cuteafd_core::remote_arena::EngramPlacementMode::Spark,
            resolved: cuteafd_core::remote_arena::ResolvedEngramPlacement::Spark,
            reason: "test spark wiring".into(),
        };
        let scratch_pool = RegisteredScratchPool::new(
            2,
            256 * ENGRAM_FP8_ROW_BYTES,
            Arc::clone(&local_reg),
        )
        .unwrap();

        // (a) Production pipeline Spark wiring installs THP RowCaches first, constructs matching
        //     RemoteEngramLayerReaders against `tables[i].cache()`, and lands exact bytes!
        let reg_ok = Arc::clone(&local_reg);
        let map_ok = Arc::clone(&column_map);
        let rkeys_ok = rkeys.clone();
        let scratch_ok = Arc::clone(&scratch_pool);
        let (wired_tables, _) = cuteafd_loader::configure_engram_tables_with_placement(
            open_tables(),
            shape,
            placement.clone(),
            &decision,
            Some(Box::new(move |tables| {
                let build_layer = |layer: usize| -> anyhow::Result<Arc<dyn SparkEngramReader>> {
                    assert!(tables[layer].cache().is_thp());
                    let mr = Arc::new(RegisteredRowCacheMr::register(
                        Arc::clone(tables[layer].cache()),
                        Arc::clone(&reg_ok),
                    )?);
                    Ok(RemoteEngramLayerReader::new(
                        layer,
                        Arc::clone(&map_ok),
                        mr,
                        rkeys_ok.clone(),
                        make_engines(),
                        make_engines(),
                        Arc::clone(&scratch_ok),
                        Duration::from_secs(5),
                    )?)
                };
                Ok([build_layer(0)?, build_layer(1)?])
            })),
            Some(&TestThpSystem),
        )
        .unwrap();

        let mut spark_staging = EngramBatchStaging::new(8).unwrap();
        for layer in 0..2 {
            assert!(wired_tables[layer].is_spark_backed());
            assert!(wired_tables[layer].cache().is_thp());
            assert!(Arc::ptr_eq(
                wired_tables[layer].spark_reader().unwrap().cache(),
                wired_tables[layer].cache()
            ));
            let view = spark_staging.gather(&wired_tables[layer], &[&batch], layer).unwrap();
            assert_eq!(view.weights, expected[layer].0.as_slice());
            assert_eq!(view.scales, expected[layer].1.as_slice());
            assert_eq!(view.text_mask, expected[layer].2.as_slice());
            assert_eq!(wired_tables[layer].cache().dma_held_slots(), 0);
            assert_eq!(wired_tables[layer].cache().dma_quarantined_slots(), 0);
            // Prove every distinct row landed directly into the table's own THP RowCache!
            let (_hit_pins, hit_lookups) = wired_tables[layer]
                .cache()
                .acquire(&distinct_per_layer[layer], RowClass::Decode);
            assert!(
                hit_lookups.iter().all(|l| matches!(l, Lookup::Ready(_))),
                "layer {layer}: every RDMA-landed row must be Ready in table.cache()"
            );
        }
        assert_eq!(
            reads_executed.load(Ordering::Relaxed),
            distinct_per_layer[0].len() + distinct_per_layer[1].len(),
            "every distinct row across both layers must be served via RDMA READ into the table THP RowCache"
        );
        assert_eq!(failures.load(Ordering::Acquire), 0);
        assert_eq!(scratch_pool.available_lanes(), 2);

        // (b) Factory returning a RemoteEngramLayerReader registered against a DIFFERENT RowCache
        //     MUST fail closed inside `attach_spark_reader`!
        let foreign_cache = RowCache::new(
            ENGRAM_FP8_ROW_BYTES,
            [64, 32],
            Arc::new(cuteafd_loader::TableStats::default()),
        )
        .unwrap();
        let reg_bad = Arc::clone(&local_reg);
        let rkeys_bad = rkeys.clone();
        let err = cuteafd_loader::configure_engram_tables_with_placement(
            open_tables(),
            shape,
            placement,
            &decision,
            Some(Box::new(move |tables| {
                let mr0 = Arc::new(RegisteredRowCacheMr::register(
                    Arc::clone(tables[0].cache()),
                    Arc::clone(&reg_bad),
                )?);
                let mr_foreign = Arc::new(RegisteredRowCacheMr::register(
                    Arc::clone(&foreign_cache),
                    Arc::clone(&reg_bad),
                )?);
                let r0: Arc<dyn SparkEngramReader> = RemoteEngramLayerReader::new(
                    0,
                    Arc::clone(&column_map),
                    mr0,
                    rkeys_bad.clone(),
                    make_engines(),
                    make_engines(),
                    Arc::clone(&scratch_pool),
                    Duration::from_secs(5),
                )?;
                let r1: Arc<dyn SparkEngramReader> = RemoteEngramLayerReader::new(
                    1,
                    Arc::clone(&column_map),
                    mr_foreign,
                    rkeys_bad,
                    make_engines(),
                    make_engines(),
                    Arc::clone(&scratch_pool),
                    Duration::from_secs(5),
                )?;
                Ok([r0, r1])
            })),
            Some(&TestThpSystem),
        )
        .err()
        .expect("mismatched RemoteEngramLayerReader RowCache must fail closed");
        assert!(err.to_string().contains("RowCache identity mismatch"), "{err:#}");
    }

    /// Regression test for Review #1236 [IMPORTANT #1]:
    /// Proves that `Drop` and `start_read` submit-failure tightly bound their synchronous CQ poll
    /// grace to `DROP_DRAIN_POLL_GRACE` (5 ms, capped by `wait_timeout`) instead of stalling up
    /// to `REMOTE_ARENA_DRAIN_BOUND_MS` (~500 ms), and that panic unwinding skips the poll grace
    /// (`Duration::ZERO`) to escalate directly to `#408` `fail_and_drain` with zero hold leaks.
    #[test]
    fn drop_and_submit_failure_bound_poll_grace_and_unwinding_skips_grace() {
        let _lifecycle = crate::remote_arena::mock::thp_lifecycle_test_guard();
        assert_eq!(drop_drain_grace(Duration::from_secs(5)), DROP_DRAIN_POLL_GRACE);
        assert_eq!(
            drop_drain_grace(Duration::from_millis(2)),
            Duration::from_millis(2)
        );

        let fixture = build_filled_spark_fixture(32);
        let fast_cfg = EngineConfig {
            drain_timeout: Duration::from_millis(20),
            ..EngineConfig::default()
        };
        let cached_ids = [0u64, 32, 64]; // ranks 0, 1, 2
        let uncached_ids = [1u64, 33, 65];

        // 1. Normal early-drop on hung engines with large `wait_timeout = 5s` must NOT stall
        //    for `REMOTE_ARENA_DRAIN_BOUND_MS` (500 ms); bounded by `DROP_DRAIN_POLL_GRACE` (5 ms).
        {
            let (sink, _) = test_failure_sink();
            let engines: Vec<_> = (0..3)
                .map(|_| {
                    let mut backend = LiveMemoryRdmaBackend::new(
                        Arc::clone(&fixture.local_reg),
                        Arc::clone(&fixture.remote_reg),
                        2,
                        32,
                        64 * 1024,
                    );
                    backend.auto_complete = false;
                    Arc::new(Mutex::new(
                        RemoteArenaEngine::with_failure_sink(
                            backend,
                            fast_cfg.clone(),
                            Arc::clone(&sink),
                        )
                        .unwrap(),
                    ))
                })
                .collect();
            let table0 = &fixture.tables[0];
            let cache_mr = Arc::new(
                RegisteredRowCacheMr::register(Arc::clone(table0.cache()), Arc::clone(&fixture.local_reg))
                    .unwrap(),
            );
            let scratch_pool = RegisteredScratchPool::new(
                1,
                64 * ENGRAM_FP8_ROW_BYTES,
                Arc::clone(&fixture.local_reg),
            )
            .unwrap();
            let reader = RemoteEngramLayerReader::new(
                0,
                Arc::clone(&fixture.column_map),
                cache_mr,
                fixture.serving_rkeys.clone(),
                engines.clone(),
                engines.clone(),
                Arc::clone(&scratch_pool),
                Duration::from_secs(5),
            )
            .unwrap();
            let (mut pins, lookups) = table0.cache().acquire(&cached_ids, RowClass::Prefill);
            let slots: Vec<u32> = lookups
                .iter()
                .map(|l| match *l {
                    Lookup::Fill(s) => s,
                    other => panic!("{other:?}"),
                })
                .collect();
            let hold = pins.hold_for_dma(&slots).unwrap();
            let active = reader
                .start_read(&cached_ids, &slots, Some(hold), &uncached_ids, ReadPriority::Prefill)
                .unwrap();

            let started = Instant::now();
            drop(active);
            let elapsed = started.elapsed();

            assert!(
                elapsed < Duration::from_millis(200),
                "early-drop poll grace must stay tightly bounded (~5 ms), took {elapsed:?}"
            );
            assert!(!reader.is_active());
            assert!(engines.iter().all(|e| e.lock().unwrap().is_terminal()));
            assert_eq!(table0.cache().dma_held_slots(), 0);
            assert_eq!(scratch_pool.available_lanes(), 1);
            drop(pins);
            assert_eq!(table0.cache().dma_quarantined_slots(), 0);
        }

        // 2. Panic unwinding skips `DROP_DRAIN_POLL_GRACE` (`Duration::ZERO`) and escalates
        //    directly to `#408` `fail_and_drain` after a single non-blocking poll check.
        {
            let (sink, _) = test_failure_sink();
            let engines: Vec<_> = (0..3)
                .map(|_| {
                    let mut backend = LiveMemoryRdmaBackend::new(
                        Arc::clone(&fixture.local_reg),
                        Arc::clone(&fixture.remote_reg),
                        2,
                        32,
                        64 * 1024,
                    );
                    backend.auto_complete = false;
                    Arc::new(Mutex::new(
                        RemoteArenaEngine::with_failure_sink(
                            backend,
                            fast_cfg.clone(),
                            Arc::clone(&sink),
                        )
                        .unwrap(),
                    ))
                })
                .collect();
            let table0 = &fixture.tables[0];
            let cache_mr = Arc::new(
                RegisteredRowCacheMr::register(Arc::clone(table0.cache()), Arc::clone(&fixture.local_reg))
                    .unwrap(),
            );
            let scratch_pool = RegisteredScratchPool::new(
                1,
                64 * ENGRAM_FP8_ROW_BYTES,
                Arc::clone(&fixture.local_reg),
            )
            .unwrap();
            let reader = RemoteEngramLayerReader::new(
                0,
                Arc::clone(&fixture.column_map),
                cache_mr,
                fixture.serving_rkeys.clone(),
                engines.clone(),
                engines.clone(),
                Arc::clone(&scratch_pool),
                Duration::from_secs(5),
            )
            .unwrap();
            let (mut pins, lookups) = table0.cache().acquire(&cached_ids, RowClass::Prefill);
            let slots: Vec<u32> = lookups
                .iter()
                .map(|l| match *l {
                    Lookup::Fill(s) => s,
                    other => panic!("{other:?}"),
                })
                .collect();
            let hold = pins.hold_for_dma(&slots).unwrap();
            let active = reader
                .start_read(&cached_ids, &slots, Some(hold), &uncached_ids, ReadPriority::Prefill)
                .unwrap();

            struct UnwindGraceCheck(Arc<Mutex<Option<Duration>>>);
            impl Drop for UnwindGraceCheck {
                fn drop(&mut self) {
                    *self.0.lock().unwrap() = Some(drop_drain_grace(Duration::from_secs(5)));
                }
            }
            let observed_grace = Arc::new(Mutex::new(None));
            let started = Instant::now();
            let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _grace_probe = UnwindGraceCheck(Arc::clone(&observed_grace));
                let _active = active;
                panic!("simulated panic while ActiveRemoteEngramRead is in flight");
            }));
            let elapsed = started.elapsed();

            assert!(panicked.is_err());
            assert_eq!(*observed_grace.lock().unwrap(), Some(Duration::ZERO));
            assert!(
                elapsed < Duration::from_millis(100),
                "unwinding drop must not wait on poll grace, took {elapsed:?}"
            );
            assert!(!reader.is_active());
            for (rank, eng) in engines.iter().enumerate() {
                let guard = eng.lock().unwrap();
                assert!(guard.is_terminal(), "rank {rank} must be #408-drained on unwind");
                // One non-blocking `completed()` check plus immediate marker flush in `fail_and_drain`.
                assert!(
                    guard.backend().poll_calls <= 4,
                    "rank {rank} polled {} times during unwinding drop; expected immediate escalation",
                    guard.backend().poll_calls
                );
            }
            assert_eq!(table0.cache().dma_held_slots(), 0, "unwinding drop must not leak DmaHold");
            assert_eq!(scratch_pool.available_lanes(), 1, "unwinding drop must not leak ScratchLease");
            drop(pins);
            assert_eq!(table0.cache().dma_quarantined_slots(), 0);
        }

        // 3. `start_read` submit-failure on rank 1 with hung rank 0 and `wait_timeout = 5s`
        //    stays tightly bounded by `DROP_DRAIN_POLL_GRACE` and leaks zero holds.
        {
            let (sink, _) = test_failure_sink();
            let engines: Vec<_> = (0..3)
                .map(|rank| {
                    let mut backend = LiveMemoryRdmaBackend::new(
                        Arc::clone(&fixture.local_reg),
                        Arc::clone(&fixture.remote_reg),
                        2,
                        32,
                        64 * 1024,
                    );
                    if rank == 0 {
                        backend.auto_complete = false;
                    } else if rank == 1 {
                        for qp in &mut backend.qps {
                            qp.errored = true;
                        }
                    }
                    Arc::new(Mutex::new(
                        RemoteArenaEngine::with_failure_sink(
                            backend,
                            fast_cfg.clone(),
                            Arc::clone(&sink),
                        )
                        .unwrap(),
                    ))
                })
                .collect();
            let table0 = &fixture.tables[0];
            let cache_mr = Arc::new(
                RegisteredRowCacheMr::register(Arc::clone(table0.cache()), Arc::clone(&fixture.local_reg))
                    .unwrap(),
            );
            let scratch_pool = RegisteredScratchPool::new(
                1,
                64 * ENGRAM_FP8_ROW_BYTES,
                Arc::clone(&fixture.local_reg),
            )
            .unwrap();
            let reader = RemoteEngramLayerReader::new(
                0,
                Arc::clone(&fixture.column_map),
                cache_mr,
                fixture.serving_rkeys.clone(),
                engines.clone(),
                engines.clone(),
                Arc::clone(&scratch_pool),
                Duration::from_secs(5),
            )
            .unwrap();
            let (mut pins, lookups) = table0.cache().acquire(&cached_ids, RowClass::Prefill);
            let slots: Vec<u32> = lookups
                .iter()
                .map(|l| match *l {
                    Lookup::Fill(s) => s,
                    other => panic!("{other:?}"),
                })
                .collect();
            let hold = pins.hold_for_dma(&slots).unwrap();

            let started = Instant::now();
            assert!(reader
                .start_read(&cached_ids, &slots, Some(hold), &uncached_ids, ReadPriority::Prefill)
                .is_err());
            let elapsed = started.elapsed();

            assert!(
                elapsed < Duration::from_millis(200),
                "start_read submit-failure drain must stay tightly bounded (~5 ms), took {elapsed:?}"
            );
            assert!(!reader.is_active());
            assert!(engines[0].lock().unwrap().is_terminal());
            assert_eq!(table0.cache().dma_held_slots(), 0);
            assert_eq!(scratch_pool.available_lanes(), 1);
            drop(pins);
            assert_eq!(table0.cache().dma_quarantined_slots(), 0);
        }
    }

    #[test]
    fn remote_engram_layer_reader_fail_and_drain_emits_drain_ms_and_is_idempotent() {
        let _lifecycle = crate::remote_arena::mock::thp_lifecycle_test_guard();
        use std::io::Write;
        struct SharedBufWriter(Arc<Mutex<Vec<u8>>>);
        impl Write for SharedBufWriter {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(buf);
                Ok(buf.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        let fixture = build_filled_spark_fixture(32);
        let (sink, sink_calls) = test_failure_sink();
        let make_engines = |auto_complete: bool| -> Vec<Arc<Mutex<RemoteArenaEngine<LiveMemoryRdmaBackend>>>> {
            (0..3)
                .map(|_| {
                    let mut backend = LiveMemoryRdmaBackend::new(
                        Arc::clone(&fixture.local_reg),
                        Arc::clone(&fixture.remote_reg),
                        2,
                        32,
                        64 * 1024,
                    );
                    backend.auto_complete = auto_complete;
                    Arc::new(Mutex::new(
                        RemoteArenaEngine::with_failure_sink(
                            backend,
                            EngineConfig::default(),
                            Arc::clone(&sink),
                        )
                        .unwrap(),
                    ))
                })
                .collect()
        };
        // Separate decode & prefill engines shared across layers 0 and 1, matching production
        // `SparkEngramServingSession::into_reader_factory`. Keep prefill auto_complete=false so
        // an in-flight RDMA READ transfer hold is live when terminal shutdown triggers `fail_and_drain`.
        let decode_engines = make_engines(true);
        let prefill_engines = make_engines(false);

        let build_layer = |layer: usize| -> Arc<RemoteEngramLayerReader<LiveMemoryRdmaBackend>> {
            let table = &fixture.tables[layer];
            let cache_mr = Arc::new(
                RegisteredRowCacheMr::register(
                    Arc::clone(table.cache()),
                    Arc::clone(&fixture.local_reg),
                )
                .unwrap(),
            );
            let scratch_pool = RegisteredScratchPool::new(
                2,
                64 * ENGRAM_FP8_ROW_BYTES,
                Arc::clone(&fixture.local_reg),
            )
            .unwrap();
            RemoteEngramLayerReader::new(
                layer,
                Arc::clone(&fixture.column_map),
                cache_mr,
                fixture.serving_rkeys.clone(),
                decode_engines.clone(),
                prefill_engines.clone(),
                scratch_pool,
                Duration::from_secs(5),
            )
            .unwrap()
        };
        let layer0 = build_layer(0);
        let layer1 = build_layer(1);
        assert!(layer0.is_active() && layer1.is_active());

        // Submit an in-flight prefill RDMA READ on layer 0 so transfer holds are active when
        // coupled MoE Spark death terminates the scheduler.
        let cached_ids = [0u64, 32, 64]; // ranks 0, 1, 2
        let (mut pins, lookups) = fixture.tables[0].cache().acquire(&cached_ids, RowClass::Prefill);
        let slots: Vec<u32> = lookups
            .iter()
            .map(|l| match *l {
                Lookup::Fill(s) => s,
                other => panic!("expected Fill slot, got {other:?}"),
            })
            .collect();
        let hold = pins.hold_for_dma(&slots).unwrap();
        let mut inflight = layer0
            .start_read(&cached_ids, &slots, Some(hold), &[], ReadPriority::Prefill)
            .unwrap();
        assert_eq!(fixture.tables[0].cache().dma_held_slots(), slots.len());

        let captured = Arc::new(Mutex::new(Vec::<u8>::new()));
        let writer_buf = Arc::clone(&captured);
        let subscriber = tracing_subscriber::fmt()
            .with_ansi(false)
            .with_writer(move || SharedBufWriter(Arc::clone(&writer_buf)))
            .finish();

        let reason = "scheduler stopped: Spark rank 2 disconnected while wave pending";
        tracing::subscriber::with_default(subscriber, || {
            let r0: &dyn SparkEngramReader = layer0.as_ref();
            let r1: &dyn SparkEngramReader = layer1.as_ref();
            // First drain drains all 3 decode + 3 prefill = 6 unique engines.
            r0.fail_and_drain(reason);
            // Calling again on layer 1 (sharing engines) and repeating on layer 0 must be
            // strictly idempotent with zero duplicate drain logs or double destroys.
            r1.fail_and_drain("duplicate layer 1 call must be no-op");
            r0.fail_and_drain("duplicate layer 0 call must be no-op");
        });

        // All 6 engines are quiescent & terminal, and all transfer holds released immediately.
        assert!(!layer0.is_active());
        assert!(!layer1.is_active());
        for eng in decode_engines.iter().chain(prefill_engines.iter()) {
            let g = eng.lock().unwrap();
            assert!(g.is_terminal());
            assert_eq!(
                g.terminal_state(),
                Some(crate::remote_arena::TerminalState::Quiescent)
            );
        }
        assert_eq!(fixture.tables[0].cache().dma_held_slots(), 0);
        assert!(inflight.poll().is_err(), "in-flight read must observe terminal failure");
        drop(inflight);
        drop(pins);
        assert_eq!(fixture.tables[0].cache().dma_quarantined_slots(), 0);

        // Structured drain receipt emitted exactly once per unique engine (6 total), not 18!
        let output = String::from_utf8(captured.lock().unwrap().clone()).unwrap();
        let drain_lines: Vec<&str> = output
            .lines()
            .filter(|line| line.contains("RemoteArena terminal failure drain complete"))
            .collect();
        assert_eq!(
            drain_lines.len(),
            6,
            "expected exactly 6 drain_ms lines (3 decode + 3 prefill) with idempotent repeats, got:\n{output}"
        );
        for line in &drain_lines {
            assert!(line.contains("drain_ms="), "missing drain_ms field: {line}");
            assert!(line.contains("quiescent=true"), "expected quiescent=true: {line}");
            assert!(line.contains(reason), "expected reason in drain log: {line}");
        }
        assert_eq!(sink_calls.load(Ordering::Acquire), 6);

        // Post-drain start_read must fail closed immediately.
        assert!(layer0.start_read(&[], &[], None, &[], ReadPriority::Decode).is_err());
        assert!(layer1.start_read(&[], &[], None, &[], ReadPriority::Prefill).is_err());
    }
}
