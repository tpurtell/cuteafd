//! Spark RemoteArena one-sided RDMA read traits and byte-exact spot-check contract
//! shared across DeepSeek V4.1 Engram, Qwen PLE, and Hy4 Flash Engram (RFC #425 R2, Item #954).

use super::row_cache::{DmaHold, RowCache};
use super::ReadPriority;
use anyhow::Result;
use std::sync::Arc;

/// One in-flight one-sided RDMA READ batch of table rows from Spark RemoteArenas
/// (RFC #425 R2 §4c).
///
/// Cached rows (`Lookup::Fill(slot)`) land directly into `RowCache` at `base + slot * width`
/// under a [`DmaHold`]; uncached rows (`Lookup::Uncached`) land into a per-lane registered
/// host scratch buffer.
pub trait SparkTableRead: Send {
    /// Non-blocking CQ poll (RFC I1). Returns `Ok(true)` once every row has landed and
    /// its [`DmaHold`] has been released.
    fn poll(&mut self) -> Result<bool>;

    /// Polls the CQ directly until every row lands or the arena fails and completes `#408` drain.
    fn finish(&mut self) -> Result<()>;

    /// Packed row bytes of the `uncached_idx`-th uncached row passed to `start_read`.
    fn uncached_row(&self, uncached_idx: usize) -> &[u8];
}

/// Spark RemoteArena reader attached to one mapped table layer (`EngramTable` or `TokenTable`).
pub trait SparkTableReader: Send + Sync + 'static {
    /// Starts an asynchronous one-sided RDMA READ for `cached_rows` (landing directly into
    /// `RowCache` slots `cached_slots`, guarded by `hold`) and `uncached_rows` (landing into
    /// a per-lane registered scratch buffer).
    fn start_read(
        &self,
        cached_rows: &[u64],
        cached_slots: &[u32],
        hold: Option<DmaHold>,
        uncached_rows: &[u64],
        priority: ReadPriority,
    ) -> Result<Box<dyn SparkTableRead>>;

    /// True while the underlying RemoteArena QP sets remain active (not `#408` terminal).
    fn is_active(&self) -> bool;

    /// Registered scratch capacity per lane in bytes.
    fn scratch_bytes_per_lane(&self) -> usize;

    /// The exact [`RowCache`] whose contiguous backing is registered as this reader's RDMA landing
    /// MR (`attach_spark_reader` enforces `Arc::ptr_eq` identity).
    fn cache(&self) -> &Arc<RowCache>;

    /// Executes `#408` terminal failure drain across every underlying `RemoteArenaEngine`,
    /// aborting/flushing pending RDMA ops, destroying QP sets, and emitting the structured
    /// `"RemoteArena terminal failure drain complete"` (`drain_ms=...`) telemetry.
    /// Idempotent when called more than once or across layers sharing the same per-rank engines.
    fn fail_and_drain(&self, reason: &str);
}

/// Local mapped-table oracle for the mandatory post-load 1,024-row per-column byte-exact
/// Spark RemoteArena spot-check (`spot_check_spark_engram`) and clean page-cache release.
pub trait SpotCheckTable: Sync {
    /// Byte width of one packed row stored in the Spark RemoteArena and coordinator [`RowCache`].
    fn row_width(&self) -> usize;

    /// The layer's coordinator [`RowCache`] whose contiguous backing is registered as the RDMA
    /// landing MR.
    fn cache(&self) -> &Arc<RowCache>;

    /// Packs arbitrary row IDs into `dst` (`rows.len() * self.row_width()` bytes) from the local
    /// checkpoint mapping in the exact byte order stored in Spark RemoteArena.
    fn pack_rows(&self, rows: &[u64], dst: &mut [u8]) -> Result<()>;

    /// Releases clean OS page cache behind the local checkpoint mapping (`POSIX_FADV_DONTNEED`)
    /// once every Spark column passes the byte-exact spot-check.
    fn drop_cached(&self);
}
