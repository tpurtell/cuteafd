//! Core RemoteArena contracts shared across FFI, transport, and admission (RFC #425 R2).
//!
//! Covers:
//! - Protocol & geometry constants (2 MiB THP, 2 MiB stripe, 4 QPs, 256/16 window/chain).
//! - Named memory-ledger owners (`remote-arena/kv`, `remote-arena/engram`,
//!   `remote-arena/reply-ref`, `remote-arena/registration`, strictly zero `other_bytes`).
//! - 4 KiB dma-buf over-allocation and interior alignment math (RFC B2).
//! - Two-phase allocation -> commit/abort decision contracts (RFC §2, B4).

use crate::memory_layout::{MemoryKind, Tag};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use thiserror::Error;

mod bank_page;
pub use bank_page::{KvBankPage, KvVaultLayout};

/// Strict Spark arena transparent huge page backing size (2 MiB; no 4 KiB fallback, RFC I4).
pub const REMOTE_ARENA_THP_BYTES: usize = 2 * 1024 * 1024;
/// Virtual stripe unit across Spark ranks (2 MiB, RFC §4a, N3).
pub const REMOTE_ARENA_STRIPE_BYTES: usize = 2 * 1024 * 1024;
/// Default RC QP count per RemoteArena set (`engram-decode`, `engram-prefill`, `kv`).
pub const REMOTE_ARENA_DEFAULT_QPS: u32 = 4;
/// Default send-queue WR window per QP (RFC §1). Native SQ allocates `window + 1` for drain marker.
pub const REMOTE_ARENA_DEFAULT_WINDOW: u32 = 256;
/// Maximum WRs posted in one single-opcode doorbell chain (RFC §1).
pub const REMOTE_ARENA_MAX_CHAIN: usize = 16;
/// Maximum CQEs polled in one FFI call (RFC §1).
pub const REMOTE_ARENA_MAX_POLL: usize = 32;
/// Required host-page alignment for GPUDirect dma-buf exports (RFC B2).
pub const REMOTE_ARENA_DMABUF_ALIGN: usize = 4096;
/// Upper bound on RC QP error-drain wait (milliseconds, RFC §3).
pub const REMOTE_ARENA_DRAIN_BOUND_MS: u64 = 500;
/// Maximum census discrepancy allowed between `grant + registration` and measured delta (16 MiB, RFC §2).
pub const REMOTE_ARENA_CENSUS_TOLERANCE_BYTES: u64 = 16 * 1024 * 1024;
/// Locked GPUDirect dma-buf WRITE read-source relaxed-ordering flag (`RO=0`, locked by `#460` G0 Suite 4).
pub const REMOTE_ARENA_USE_RO1_WRITE_SOURCE: bool = false;

/// Named owner label for Spark prefix KV arena storage (`MemoryKind::Prefix`).
pub const OWNER_REMOTE_ARENA_KV: &str = "remote-arena/kv";
/// Named owner label for Spark Remote Engram arena storage (`MemoryKind::Tables`).
pub const OWNER_REMOTE_ARENA_ENGRAM: &str = "remote-arena/engram";
/// Named owner label for the Spark reply-wire reference table arena (#573, `MemoryKind::Tables`):
/// the rank's canonical BF16 direction table, served `REMOTE_READ`-only once at startup.
pub const OWNER_REMOTE_ARENA_REPLY_REF: &str = "remote-arena/reply-ref";
/// Named owner label for the Spark staging ring of the expert pull (#1518, `MemoryKind::Experts`).
pub const OWNER_REMOTE_ARENA_EXPERT_EXPORT: &str = "remote-arena/expert-export";
/// Dedicated Spark landing for expert writeback, independent of the pull ring.
pub const OWNER_REMOTE_ARENA_EXPERT_WRITEBACK: &str = "remote-arena/expert-writeback";
/// Named owner label for NIC/kernel `ib_umem` + MTT registration overhead (`MemoryKind::Transport`).
pub const OWNER_REMOTE_ARENA_REGISTRATION: &str = "remote-arena/registration";
/// Named owner label for V4.1 coordinator pinned Engram RowCache (data + metadata, RFC §2, I6).
pub const OWNER_V41_ENGRAM_ROW_CACHE: &str = "v41/engram-row-cache";
/// Named owner label for V4.1 per-lane registered Uncached Engram scratch (RFC §4c, I6).
pub const OWNER_V41_ENGRAM_UNCACHED_SCRATCH: &str = "v41/engram-uncached-scratch";
/// Byte-exact spot-check row count per Engram column after RDMA fill (RFC §4b).
pub const ENGRAM_SPOT_CHECK_ROWS_PER_COLUMN: usize = 1024;
/// Packed `[weight|scale]` byte width of one V4.1 FP8 Engram row (256 weight + 8 scale).
pub const ENGRAM_FP8_ROW_BYTES: usize = 264;
/// Packed `[weight|scale]` byte width of one V4.1 FITQ 2.0 `int8row` Engram row (256 U8 + 2 F16 scale).
pub const ENGRAM_INT8ROW_ROW_BYTES: usize = 258;
/// Packed `[weight|scale]` byte width of one V4.1 FITQ 2.0 `packedrow (fq6)` Engram row (192 stream + 2 F16 scale).
pub const ENGRAM_FQ6_ROW_BYTES: usize = 194;
/// Packed `[weight|scale]` byte width of one V4.1 NVFP4 Engram row (128 weight + 16 scale).
pub const ENGRAM_NVFP4_ROW_BYTES: usize = 144;
/// Row-interleaved byte width of one Hy4 Flash FP8 Engram row (96 E4M3 + 4 F32 scale).
pub const ENGRAM_HY4_FLASH_FP8_ROW_BYTES: usize = 100;
/// Single-plane byte width of one Qwen4 35B MoE FP8 PLE row.
pub const ENGRAM_QWEN4_MOE_FP8_ROW_BYTES: usize = 128;
/// Single-plane byte width of one Qwen4 Flash Next FP8 PLE row.
pub const ENGRAM_QWEN4_FP8_ROW_BYTES: usize = 160;
/// Single-plane byte width of one Qwen4 Flash Next BF16 PLE row.
pub const ENGRAM_QWEN4_BF16_ROW_BYTES: usize = 320;

/// Supported Remote Engram / PLE row widths across all enabled families (Item #954, #1535).
pub const SUPPORTED_ENGRAM_ROW_BYTES: &[usize] = &[
    ENGRAM_HY4_FLASH_FP8_ROW_BYTES,
    ENGRAM_QWEN4_MOE_FP8_ROW_BYTES,
    ENGRAM_NVFP4_ROW_BYTES,
    ENGRAM_QWEN4_FP8_ROW_BYTES,
    ENGRAM_FQ6_ROW_BYTES,
    ENGRAM_INT8ROW_ROW_BYTES,
    ENGRAM_FP8_ROW_BYTES,
    ENGRAM_QWEN4_BF16_ROW_BYTES,
];

/// Returns `true` iff `row_bytes` is a supported Remote Engram / PLE table row width.
pub const fn is_supported_engram_row_bytes(row_bytes: usize) -> bool {
    matches!(
        row_bytes,
        ENGRAM_HY4_FLASH_FP8_ROW_BYTES
            | ENGRAM_QWEN4_MOE_FP8_ROW_BYTES
            | ENGRAM_NVFP4_ROW_BYTES
            | ENGRAM_QWEN4_FP8_ROW_BYTES
            | ENGRAM_FQ6_ROW_BYTES
            | ENGRAM_INT8ROW_ROW_BYTES
            | ENGRAM_FP8_ROW_BYTES
            | ENGRAM_QWEN4_BF16_ROW_BYTES
    )
}

/// Logical owner of a Spark-side RemoteArena backing (RFC §2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RemoteArenaOwner {
    Kv,
    Engram,
    /// Spark-derived reply-wire reference table (#573), read once by the coordinator.
    ReplyRef,
    /// The staging ring the expert pull reads from and writes its orders to (#1518). Only
    /// sent by a coordinator that pulls experts.
    ExpertExport,
    /// One session-bound landing for writes from the coordinator.
    ExpertWriteback,
}

impl RemoteArenaOwner {
    pub const fn owner_name(self) -> &'static str {
        match self {
            Self::Kv => OWNER_REMOTE_ARENA_KV,
            Self::Engram => OWNER_REMOTE_ARENA_ENGRAM,
            Self::ReplyRef => OWNER_REMOTE_ARENA_REPLY_REF,
            Self::ExpertExport => OWNER_REMOTE_ARENA_EXPERT_EXPORT,
            Self::ExpertWriteback => OWNER_REMOTE_ARENA_EXPERT_WRITEBACK,
        }
    }

    pub const fn memory_kind(self) -> MemoryKind {
        match self {
            Self::Kv => MemoryKind::Prefix,
            Self::Engram | Self::ReplyRef => MemoryKind::Tables,
            Self::ExpertExport | Self::ExpertWriteback => MemoryKind::Experts,
        }
    }

    pub const fn tag(self) -> Tag {
        Tag::new(self.memory_kind(), self.owner_name())
    }
}

/// Tag for kernel/HCA registration overhead (`remote-arena/registration`).
pub const fn registration_owner_tag() -> Tag {
    Tag::new(MemoryKind::Transport, OWNER_REMOTE_ARENA_REGISTRATION)
}

/// Tag for V4.1 coordinator pinned Engram RowCache (`v41/engram-row-cache`).
pub const fn engram_row_cache_owner_tag() -> Tag {
    Tag::new(MemoryKind::Workspace, OWNER_V41_ENGRAM_ROW_CACHE)
}

/// Tag for V4.1 per-lane registered Uncached Engram scratch (`v41/engram-uncached-scratch`).
pub const fn engram_uncached_scratch_owner_tag() -> Tag {
    Tag::new(MemoryKind::Staging, OWNER_V41_ENGRAM_UNCACHED_SCRATCH)
}

/// Requested V4.1 Engram table placement (`ENGRAM_PLACEMENT`, RFC #425 R2 §5).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EngramPlacementMode {
    #[default]
    Auto,
    Local,
    Spark,
}

impl EngramPlacementMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Local => "local",
            Self::Spark => "spark",
        }
    }
}

impl std::fmt::Display for EngramPlacementMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for EngramPlacementMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "auto" => Ok(Self::Auto),
            "local" => Ok(Self::Local),
            "spark" => Ok(Self::Spark),
            other => Err(format!(
                "invalid ENGRAM_PLACEMENT `{other}`: must be auto, local, or spark"
            )),
        }
    }
}

/// Effective runtime V4.1 Engram placement after admission resolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ResolvedEngramPlacement {
    Local,
    Spark,
}

impl ResolvedEngramPlacement {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Local => "local",
            Self::Spark => "spark",
        }
    }
}

impl std::fmt::Display for ResolvedEngramPlacement {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Typed resolution outcome for `ENGRAM_PLACEMENT` with one human-readable reason (RFC §5).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngramPlacementDecision {
    pub requested: EngramPlacementMode,
    pub resolved: ResolvedEngramPlacement,
    pub reason: String,
}

/// Requested retained-prefix host tier placement (`HOST_CACHE_PLACEMENT`, RFC #425 R2 §5).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum HostCachePlacementMode {
    #[default]
    Auto,
    Local,
    Spark,
}

impl HostCachePlacementMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Local => "local",
            Self::Spark => "spark",
        }
    }
}

impl std::fmt::Display for HostCachePlacementMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for HostCachePlacementMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "auto" => Ok(Self::Auto),
            "local" => Ok(Self::Local),
            "spark" => Ok(Self::Spark),
            other => Err(format!(
                "invalid HOST_CACHE_PLACEMENT `{other}`: must be auto, local, or spark"
            )),
        }
    }
}

/// Effective runtime retained-prefix host tier placement after admission resolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ResolvedHostCachePlacement {
    Local,
    Spark,
    /// Host tier disabled (e.g. `HOST_CACHE_PLACEMENT=auto` fell back after a confirmed-clean
    /// live Spark KV attach failure when coordinator host RAM cannot fit the local quota).
    Off,
}

impl ResolvedHostCachePlacement {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Local => "local",
            Self::Spark => "spark",
            Self::Off => "off",
        }
    }
}

impl std::fmt::Display for ResolvedHostCachePlacement {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Typed resolution outcome for `HOST_CACHE_PLACEMENT` with one human-readable reason (RFC §5).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostCachePlacementDecision {
    pub requested: HostCachePlacementMode,
    pub resolved: ResolvedHostCachePlacement,
    pub reason: String,
}

/// Typed errors for RemoteArena geometry, registration overhead, and alignment math.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum RemoteArenaContractError {
    #[error("RemoteArena byte size {bytes} must be nonzero and a multiple of 2 MiB ({thp_bytes})")]
    UnalignedArenaSize { bytes: u64, thp_bytes: u64 },
    #[error("RemoteArena requires 2 MiB THP backing ({expected} B), refusing {actual} B page size (no 4 KiB fallback)")]
    UnsupportedHugePageSize { expected: u64, actual: u64 },
    #[error("invalid host base page size {page_bytes}")]
    InvalidBasePageSize { page_bytes: u64 },
    #[error(
        "certified AnonHugePages byte count {anon_huge_bytes} must be <= arena size {arena_bytes} and a multiple of 2 MiB ({thp_bytes})"
    )]
    InvalidAnonHugeBytes {
        anon_huge_bytes: u64,
        arena_bytes: u64,
        thp_bytes: u64,
    },
    #[error("RemoteArena requires at least one Spark rank (got {ranks})")]
    InvalidRankCount { ranks: usize },
    #[error("RemoteArena max_msg_bytes must be positive (got {bytes})")]
    InvalidMaxMsgBytes { bytes: usize },
    #[error(
        "striped extent [{flat_offset}, +{bytes}) exceeds rank {rank} arena capacity ({rank_arena_bytes} B)"
    )]
    ExtentOutOfBounds {
        flat_offset: u64,
        bytes: usize,
        rank: usize,
        rank_arena_bytes: u64,
    },
    #[error("invalid RemoteArena bank page: {0}")]
    InvalidBankPage(&'static str),
    #[error("RemoteArena arithmetic overflow")]
    Overflow,
    #[error("invalid RemoteArena Engram column layout: {detail}")]
    InvalidColumnLayout { detail: String },
    #[error("RemoteArena Engram row {row} out of range for layer {layer} ({rows} rows)")]
    RowOutOfRange { layer: usize, row: u64, rows: u64 },
}

/// One contiguous RDMA slice produced by splitting a flat virtual extent at 2 MiB stripe
/// boundaries and `max_msg_bytes` (RFC #425 R2 §4a, N3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StripeSlice {
    pub rank: usize,
    pub remote_offset: u64,
    pub offset_in_extent: usize,
    pub bytes: usize,
}

/// Maps a flat virtual offset (`chunk_id * chunk_bytes + offset`) to `(rank, remote_offset,
/// bytes_to_stripe_end)` using 2 MiB round-robin striping across `num_ranks` Spark ranks
/// (RFC #425 R2 §4a, N3).
pub fn stripe_location(
    flat_offset: u64,
    num_ranks: usize,
) -> Result<(usize, u64, u64), RemoteArenaContractError> {
    stripe_location_with_size(flat_offset, num_ranks, REMOTE_ARENA_STRIPE_BYTES as u64)
}

fn stripe_location_with_size(
    flat_offset: u64,
    num_ranks: usize,
    stripe: u64,
) -> Result<(usize, u64, u64), RemoteArenaContractError> {
    if num_ranks == 0 {
        return Err(RemoteArenaContractError::InvalidRankCount { ranks: 0 });
    }
    let ranks = num_ranks as u64;
    let stripe_index = flat_offset / stripe;
    let offset_in_stripe = flat_offset % stripe;
    let rank = (stripe_index % ranks) as usize;
    let rank_stripe = stripe_index / ranks;
    let remote_offset = rank_stripe
        .checked_mul(stripe)
        .and_then(|base| base.checked_add(offset_in_stripe))
        .ok_or(RemoteArenaContractError::Overflow)?;
    let stripe_remaining = stripe - offset_in_stripe;
    Ok((rank, remote_offset, stripe_remaining))
}

/// Splits a flat virtual extent `[flat_offset, flat_offset + bytes)` at 2 MiB stripe boundaries
/// and `max_msg_bytes`, appending every slice to `out`. On error `out` is restored to its prior
/// length so callers never observe partial splits.
pub fn split_striped_extent(
    flat_offset: u64,
    bytes: usize,
    num_ranks: usize,
    rank_arena_bytes: u64,
    max_msg_bytes: usize,
    out: &mut Vec<StripeSlice>,
) -> Result<(), RemoteArenaContractError> {
    let stripe = REMOTE_ARENA_STRIPE_BYTES as u64;
    if num_ranks == 0 {
        return Err(RemoteArenaContractError::InvalidRankCount { ranks: 0 });
    }
    if rank_arena_bytes == 0 || rank_arena_bytes % stripe != 0 {
        return Err(RemoteArenaContractError::UnalignedArenaSize {
            bytes: rank_arena_bytes,
            thp_bytes: stripe,
        });
    }
    if max_msg_bytes == 0 {
        return Err(RemoteArenaContractError::InvalidMaxMsgBytes { bytes: 0 });
    }
    flat_offset
        .checked_add(bytes as u64)
        .ok_or(RemoteArenaContractError::Overflow)?;
    if bytes == 0 {
        return Ok(());
    }

    let initial_len = out.len();
    let mut consumed = 0usize;
    while consumed < bytes {
        let cur_flat = flat_offset + consumed as u64;
        let (rank, remote_offset, stripe_rem) = match stripe_location(cur_flat, num_ranks) {
            Ok(v) => v,
            Err(err) => {
                out.truncate(initial_len);
                return Err(err);
            }
        };
        let remaining = bytes - consumed;
        let piece_u64 = (remaining as u64)
            .min(stripe_rem)
            .min(max_msg_bytes as u64);
        let piece = piece_u64 as usize;
        let remote_end = match remote_offset.checked_add(piece_u64) {
            Some(end) => end,
            None => {
                out.truncate(initial_len);
                return Err(RemoteArenaContractError::Overflow);
            }
        };
        if remote_end > rank_arena_bytes {
            out.truncate(initial_len);
            return Err(RemoteArenaContractError::ExtentOutOfBounds {
                flat_offset,
                bytes,
                rank,
                rank_arena_bytes,
            });
        }
        out.push(StripeSlice {
            rank,
            remote_offset,
            offset_in_extent: consumed,
            bytes: piece,
        });
        consumed += piece;
    }
    Ok(())
}

/// Models NIC/kernel registration metadata overhead (`remote-arena/registration`) over the
/// actual certified physical page backing (`anon_huge_bytes` in 2 MiB THP +
/// `arena_bytes - anon_huge_bytes` in host base pages).
///
/// Every physical page (whether a 2 MiB THP PMD or an uncollapsed host base page) is charged
/// a flat 136 B:
/// - 8 B mlx5 MTT entry,
/// - 64 B kernel `ib_umem`/`sg_table` scatterlist entry, and
/// - 64 B kernel xarray/page-tracking overhead.
///
/// The total (`(huge_pages + base_pages) * 136 B`) is rounded up to `base_page_bytes` so
/// every non-empty registration reports at least one host base page. When
/// `anon_huge_bytes == arena_bytes` (100% 2 MiB THP), this yields the exact same byte count as
/// [`registration_overhead_bytes`]; when backing is partial or 0% THP, every uncollapsed base
/// page is accounted accurately without understating registration overhead.
pub fn registration_overhead_bytes_for_backing(
    arena_bytes: u64,
    anon_huge_bytes: u64,
    base_page_bytes: u64,
) -> Result<u64, RemoteArenaContractError> {
    let thp = REMOTE_ARENA_THP_BYTES as u64;
    if base_page_bytes == 0 || !base_page_bytes.is_power_of_two() || base_page_bytes > thp {
        return Err(RemoteArenaContractError::InvalidBasePageSize {
            page_bytes: base_page_bytes,
        });
    }
    if arena_bytes == 0 || arena_bytes % thp != 0 {
        return Err(RemoteArenaContractError::UnalignedArenaSize {
            bytes: arena_bytes,
            thp_bytes: thp,
        });
    }
    if anon_huge_bytes > arena_bytes || anon_huge_bytes % thp != 0 {
        return Err(RemoteArenaContractError::InvalidAnonHugeBytes {
            anon_huge_bytes,
            arena_bytes,
            thp_bytes: thp,
        });
    }
    let huge_pages = anon_huge_bytes / thp;
    let base_pages = (arena_bytes - anon_huge_bytes) / base_page_bytes;
    // Per physical page (2 MiB huge page or uncollapsed base page):
    // 8 B mlx5 MTT entry + 64 B kernel sg/umem entry + 64 B xarray/page overhead.
    const PER_PHYSICAL_PAGE_BYTES: u64 = 136;
    let total_pages = huge_pages
        .checked_add(base_pages)
        .ok_or(RemoteArenaContractError::Overflow)?;
    let raw = total_pages
        .checked_mul(PER_PHYSICAL_PAGE_BYTES)
        .ok_or(RemoteArenaContractError::Overflow)?;
    // Round up to base_page_bytes so every non-empty registration reports at least one page.
    let rem = raw % base_page_bytes;
    if rem == 0 {
        Ok(raw)
    } else {
        raw.checked_add(base_page_bytes - rem)
            .ok_or(RemoteArenaContractError::Overflow)
    }
}

/// Models NIC/kernel registration metadata overhead (`remote-arena/registration`) strictly as
/// a function of `(arena_bytes, 2 MiB)` (RFC I4; refuses any non-2 MiB huge-page size).
///
/// Under 2 MiB THP, each 2 MiB huge page is charged a flat 136 B:
/// - 8 B mlx5 MTT entry,
/// - 64 B kernel `ib_umem`/`sg_table` scatterlist entry, and
/// - 64 B kernel xarray/page-tracking overhead.
///
/// The total (`(arena_bytes / 2 MiB) * 136 B`) is then rounded up to `base_page_bytes` so
/// every non-empty registration reports at least one host base page. For 31.5 GiB (16,128
/// 2 MiB huge pages) this yields 2,195,456 B (~2.1 MiB, matching the RFC §2 / I4 "few MiB"
/// budget under 2 MiB THP, vs ~1.05 GiB under pure 4 KiB backing).
pub fn registration_overhead_bytes(
    arena_bytes: u64,
    base_page_bytes: u64,
    huge_page_bytes: u64,
) -> Result<u64, RemoteArenaContractError> {
    let thp = REMOTE_ARENA_THP_BYTES as u64;
    if huge_page_bytes != thp {
        return Err(RemoteArenaContractError::UnsupportedHugePageSize {
            expected: thp,
            actual: huge_page_bytes,
        });
    }
    registration_overhead_bytes_for_backing(arena_bytes, arena_bytes, base_page_bytes)
}

/// Every byte belongs to a named arena owner or `remote-arena/registration`.
/// This guarantees zero `other_bytes` (RFC §2, G6).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemoteArenaAccounting {
    pub kv_bytes: u64,
    pub engram_bytes: u64,
    pub reply_ref_bytes: u64,
    /// Absent in what a build without the expert pull writes.
    #[serde(default)]
    pub expert_export_bytes: u64,
    #[serde(default, skip_serializing_if = "RemoteArenaAccounting::zero")]
    pub expert_writeback_bytes: u64,
    pub registration_bytes: u64,
}

impl RemoteArenaAccounting {
    fn zero(bytes: &u64) -> bool {
        *bytes == 0
    }

    pub fn for_arena(owner: RemoteArenaOwner, arena_bytes: u64, registration_bytes: u64) -> Self {
        let mut accounting = Self {
            registration_bytes,
            ..Self::default()
        };
        match owner {
            RemoteArenaOwner::Kv => accounting.kv_bytes = arena_bytes,
            RemoteArenaOwner::Engram => accounting.engram_bytes = arena_bytes,
            RemoteArenaOwner::ReplyRef => accounting.reply_ref_bytes = arena_bytes,
            RemoteArenaOwner::ExpertExport => accounting.expert_export_bytes = arena_bytes,
            RemoteArenaOwner::ExpertWriteback => accounting.expert_writeback_bytes = arena_bytes,
        }
        accounting
    }

    pub const fn other_bytes(&self) -> u64 {
        0
    }

    pub fn total_bytes(&self) -> u64 {
        self.kv_bytes
            .saturating_add(self.engram_bytes)
            .saturating_add(self.reply_ref_bytes)
            .saturating_add(self.expert_export_bytes)
            .saturating_add(self.expert_writeback_bytes)
            .saturating_add(self.registration_bytes)
    }

    pub fn named_entries(&self) -> Vec<(&'static str, MemoryKind, u64)> {
        let mut entries = Vec::with_capacity(4);
        if self.kv_bytes > 0 {
            entries.push((OWNER_REMOTE_ARENA_KV, MemoryKind::Prefix, self.kv_bytes));
        }
        if self.engram_bytes > 0 {
            entries.push((OWNER_REMOTE_ARENA_ENGRAM, MemoryKind::Tables, self.engram_bytes));
        }
        if self.reply_ref_bytes > 0 {
            entries.push((
                OWNER_REMOTE_ARENA_REPLY_REF,
                MemoryKind::Tables,
                self.reply_ref_bytes,
            ));
        }
        if self.expert_export_bytes > 0 {
            entries.push((
                OWNER_REMOTE_ARENA_EXPERT_EXPORT,
                MemoryKind::Experts,
                self.expert_export_bytes,
            ));
        }
        if self.expert_writeback_bytes > 0 {
            entries.push((
                OWNER_REMOTE_ARENA_EXPERT_WRITEBACK,
                MemoryKind::Experts,
                self.expert_writeback_bytes,
            ));
        }
        if self.registration_bytes > 0 {
            entries.push((
                OWNER_REMOTE_ARENA_REGISTRATION,
                MemoryKind::Transport,
                self.registration_bytes,
            ));
        }
        entries
    }

    pub fn add_assign(&mut self, other: Self) {
        self.kv_bytes = self.kv_bytes.saturating_add(other.kv_bytes);
        self.engram_bytes = self.engram_bytes.saturating_add(other.engram_bytes);
        self.reply_ref_bytes = self.reply_ref_bytes.saturating_add(other.reply_ref_bytes);
        self.expert_export_bytes = self
            .expert_export_bytes
            .saturating_add(other.expert_export_bytes);
        self.expert_writeback_bytes = self
            .expert_writeback_bytes
            .saturating_add(other.expert_writeback_bytes);
        self.registration_bytes = self.registration_bytes.saturating_add(other.registration_bytes);
    }
}

/// Typed errors for GPUDirect dma-buf 4 KiB over-allocation and interior alignment math (RFC B2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum DmabufAlignmentError {
    #[error("dma-buf logical byte size must be nonzero")]
    ZeroLength,
    #[error("dma-buf raw pointer must be non-null")]
    NullPointer,
    #[error("dma-buf page alignment {page_bytes} must be a power of two >= 4096")]
    InvalidPageSize { page_bytes: usize },
    #[error("dma-buf alignment arithmetic overflow")]
    Overflow,
    #[error(
        "raw buffer [{raw_ptr:#x}, +{raw_bytes}) lacks slack for aligned interior [{aligned_ptr:#x}, +{aligned_bytes}) (offset {offset})"
    )]
    InsufficientSlack {
        raw_ptr: usize,
        raw_bytes: usize,
        aligned_ptr: usize,
        aligned_bytes: usize,
        offset: usize,
    },
}

/// Validated host-page-aligned interior range inside a raw GPU allocation (RFC B2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DmabufInterior {
    pub raw_ptr: usize,
    pub raw_bytes: usize,
    pub interior_ptr: usize,
    pub interior_offset: usize,
    pub interior_bytes: usize,
    pub logical_bytes: usize,
}

fn validate_dmabuf_page(page_bytes: usize) -> Result<(), DmabufAlignmentError> {
    if page_bytes < REMOTE_ARENA_DMABUF_ALIGN || !page_bytes.is_power_of_two() {
        return Err(DmabufAlignmentError::InvalidPageSize { page_bytes });
    }
    Ok(())
}

fn align_up_usize(value: usize, align: usize) -> Result<usize, DmabufAlignmentError> {
    let mask = align - 1;
    value
        .checked_add(mask)
        .map(|v| v & !mask)
        .ok_or(DmabufAlignmentError::Overflow)
}

/// Aligned export length for `logical_bytes` (e.g. 256 B scratch -> 4 KiB,
/// V4.1 BackboneMark 2,720,064 B -> 2,723,840 B, DraftMark 202,752 B -> 204,800 B).
pub fn dmabuf_aligned_export_bytes(
    logical_bytes: usize,
    page_bytes: usize,
) -> Result<usize, DmabufAlignmentError> {
    validate_dmabuf_page(page_bytes)?;
    if logical_bytes == 0 {
        return Err(DmabufAlignmentError::ZeroLength);
    }
    align_up_usize(logical_bytes, page_bytes)
}

/// Exact affine over-allocation constant (`2 * REMOTE_ARENA_DMABUF_ALIGN = 8 KiB`) for
/// page-scaled KV pool allocations that must be 4 KiB dma-buf exportable under
/// `KV_TIER=spark|spark-ddr5`.
///
/// For every positive `logical_bytes` and `page_bytes == 4096`:
/// `dmabuf_overalloc_bytes(logical_bytes, 4096) <= logical_bytes + 8191 < logical_bytes + 8192`.
/// Adding a fixed `DMABUF_AFFINE_OVERALLOC_BYTES` keeps linear `ByteCurve` admission and runtime
/// `Allocation::inventory()` reconciliation exact to the byte (`other_bytes == 0`) across every
/// page count without perturbing `KV_TIER=off|host-ddr5`.
pub const DMABUF_AFFINE_OVERALLOC_BYTES: usize = REMOTE_ARENA_DMABUF_ALIGN * 2;

/// Raw device allocation size required so ANY sub-page raw base (e.g. 256 B `cudaMalloc`)
/// contains a host-page-aligned interior of `align_up(logical_bytes, page_bytes)` (RFC B2).
pub fn dmabuf_overalloc_bytes(
    logical_bytes: usize,
    page_bytes: usize,
) -> Result<usize, DmabufAlignmentError> {
    let aligned = dmabuf_aligned_export_bytes(logical_bytes, page_bytes)?;
    aligned
        .checked_add(page_bytes)
        .ok_or(DmabufAlignmentError::Overflow)
}

/// Computes the host-page-aligned interior range `[interior_ptr, interior_ptr + interior_bytes)`
/// strictly contained inside `[raw_ptr, raw_ptr + raw_bytes)` (RFC B2). Never exports padding
/// beyond the caller's allocation or into a neighbor's allocation.
pub fn dmabuf_interior_range(
    raw_ptr: usize,
    raw_bytes: usize,
    logical_bytes: usize,
    page_bytes: usize,
) -> Result<DmabufInterior, DmabufAlignmentError> {
    validate_dmabuf_page(page_bytes)?;
    if raw_ptr == 0 {
        return Err(DmabufAlignmentError::NullPointer);
    }
    if logical_bytes == 0 || raw_bytes == 0 {
        return Err(DmabufAlignmentError::ZeroLength);
    }
    let interior_bytes = align_up_usize(logical_bytes, page_bytes)?;
    let interior_ptr = align_up_usize(raw_ptr, page_bytes)?;
    let interior_offset = interior_ptr - raw_ptr;
    let end_offset = interior_offset
        .checked_add(interior_bytes)
        .ok_or(DmabufAlignmentError::Overflow)?;
    if end_offset > raw_bytes {
        return Err(DmabufAlignmentError::InsufficientSlack {
            raw_ptr,
            raw_bytes,
            aligned_ptr: interior_ptr,
            aligned_bytes: interior_bytes,
            offset: interior_offset,
        });
    }
    interior_ptr
        .checked_add(interior_bytes)
        .ok_or(DmabufAlignmentError::Overflow)?;
    Ok(DmabufInterior {
        raw_ptr,
        raw_bytes,
        interior_ptr,
        interior_offset,
        interior_bytes,
        logical_bytes,
    })
}

/// Planner grant for one Spark-resident RemoteArena owner (RFC §2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemoteArenaGrant {
    pub owner: RemoteArenaOwner,
    pub bytes: usize,
}

/// Typed refusal reasons returned by Phase 1 allocation/registration (RFC §2, B4, I4).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Error)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RemoteArenaRefusal {
    #[error("arena byte size {bytes} must be nonzero and 2 MiB-aligned")]
    InvalidSize { bytes: usize },
    #[error("2 MiB THP is unavailable on host: {detail}")]
    ThpUnavailable { detail: String },
    #[error("2 MiB THP smaps verification failed (no 4 KiB fallback): {detail}")]
    ThpVerificationFailed { detail: String },
    #[error("insufficient measured memory headroom: required {required_bytes} B, admissible {admissible_bytes} B")]
    InsufficientHeadroom {
        required_bytes: u64,
        admissible_bytes: u64,
    },
    #[error(
        "RLIMIT_MEMLOCK ({limit_bytes} B) below required pinned bytes ({total} B = {already_pinned_bytes} B already pinned + {arena_bytes} B arena)",
        total = already_pinned_bytes.saturating_add(*arena_bytes)
    )]
    MemlockInsufficient {
        limit_bytes: u64,
        already_pinned_bytes: u64,
        arena_bytes: u64,
    },
    #[error("RDMA memory registration failed: {detail}")]
    RegistrationFailed { detail: String },
}

/// Per-rank Phase 1 outcome reported to the coordinator (RFC §2, B4).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum RemoteArenaPhase1Outcome {
    Allocated {
        rkey: u32,
        registration_bytes: u64,
    },
    Refused {
        reason: RemoteArenaRefusal,
    },
}

/// Full Phase 1 admission report from one Spark rank for one owner.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemoteArenaPhase1Report {
    pub rank: usize,
    pub owner: RemoteArenaOwner,
    pub bytes: usize,
    pub outcome: RemoteArenaPhase1Outcome,
}

/// Coordinator two-phase decision across all participating ranks (RFC §2, B4).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RemoteArenaDecision {
    Commit,
    Abort {
        failed_ranks: Vec<(usize, RemoteArenaRefusal)>,
        missing_ranks: Vec<usize>,
        duplicate_ranks: Vec<usize>,
        mismatched_ranks: Vec<usize>,
    },
}

/// Pure two-phase commit/abort rule (RFC §2, B4): commit if and only if EVERY expected rank
/// `0..expected_ranks` reported `Allocated` matching `grant` with no duplicates or gaps.
pub fn decide_two_phase(
    grant: RemoteArenaGrant,
    expected_ranks: usize,
    reports: &[RemoteArenaPhase1Report],
) -> RemoteArenaDecision {
    if expected_ranks == 0 {
        return RemoteArenaDecision::Abort {
            failed_ranks: Vec::new(),
            missing_ranks: Vec::new(),
            duplicate_ranks: Vec::new(),
            mismatched_ranks: Vec::new(),
        };
    }
    let mut seen = BTreeSet::new();
    let mut failed_ranks = Vec::new();
    let mut duplicate_ranks = Vec::new();
    let mut mismatched_ranks = Vec::new();

    for report in reports {
        if report.rank >= expected_ranks {
            mismatched_ranks.push(report.rank);
            continue;
        }
        if !seen.insert(report.rank) {
            duplicate_ranks.push(report.rank);
        }
        if report.owner != grant.owner || report.bytes != grant.bytes {
            mismatched_ranks.push(report.rank);
            continue;
        }
        if let RemoteArenaPhase1Outcome::Refused { reason } = &report.outcome {
            failed_ranks.push((report.rank, reason.clone()));
        }
    }

    let missing_ranks: Vec<usize> = (0..expected_ranks)
        .filter(|rank| !seen.contains(rank))
        .collect();

    if failed_ranks.is_empty()
        && missing_ranks.is_empty()
        && duplicate_ranks.is_empty()
        && mismatched_ranks.is_empty()
    {
        RemoteArenaDecision::Commit
    } else {
        RemoteArenaDecision::Abort {
            failed_ranks,
            missing_ranks,
            duplicate_ranks,
            mismatched_ranks,
        }
    }
}

/// Byte-balanced assignment of one Engram `(layer, column)` into a Spark rank's RemoteArena
/// (RFC #425 R2 §4b). All offsets are 64-bit byte offsets from the rank's IOVA-0 arena base.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngramColumnAssignment {
    pub layer: usize,
    pub column: usize,
    pub row_start: u64,
    pub row_count: u64,
    pub rank: usize,
    pub remote_base_offset: u64,
    pub byte_len: u64,
}

/// Resolved 64-bit RemoteArena byte address for one Engram row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RemoteRowLocation {
    pub rank: usize,
    pub column: usize,
    pub row_in_column: u64,
    pub remote_offset: u64,
    pub row_bytes: u32,
}

/// Deterministic column-to-Spark rank byte map covering all Engram layers (RFC §4b).
///
/// Supports FP8 (`264 B/row = 256 weight + 8 scale`), FITQ 2.0 `int8row` (`258 B/row = 256 U8 + 2 F16`),
/// FITQ 2.0 `packedrow (fq6)` (`194 B/row = 192 stream + 2 F16`), and NVFP4 (`144 B/row = 128 weight + 16 scale`)
/// packed `[weight|scale]` rows. Columns are assigned greedily by byte length (LPT, tie-broken
/// deterministically by `(layer, column)`) to the least-loaded Spark rank, and every rank receives
/// the same 2 MiB THP-aligned [`Self::per_rank_arena_bytes`] grant for two-phase admission.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngramColumnMap {
    row_bytes: usize,
    num_ranks: usize,
    layers: Vec<Vec<EngramColumnAssignment>>,
    layer_rows: Vec<u64>,
    rank_used_bytes: Vec<u64>,
    per_rank_arena_bytes: usize,
}

impl EngramColumnMap {
    /// Builds the official DeepSeek V4.1 column map over layers 1 and 14 (`engram.rs:64-75`)
    /// for `row_bytes` (`ENGRAM_FP8_ROW_BYTES = 264`, `ENGRAM_INT8ROW_ROW_BYTES = 258`,
    /// `ENGRAM_FQ6_ROW_BYTES = 194`, or `ENGRAM_NVFP4_ROW_BYTES = 144`).
    pub fn for_v41(row_bytes: usize, num_ranks: usize) -> Result<Self, RemoteArenaContractError> {
        let primes = crate::engram_column_primes();
        let layer_slices: [&[u64]; 2] = [&primes[0][..], &primes[1][..]];
        Self::from_layer_columns(&layer_slices, row_bytes, num_ranks)
    }

    /// Builds a column-to-Spark rank byte map for arbitrary per-layer column row counts
    /// (used directly by both official V4.1 and compact deterministic CPU tests).
    pub fn from_layer_columns(
        layer_columns: &[&[u64]],
        row_bytes: usize,
        num_ranks: usize,
    ) -> Result<Self, RemoteArenaContractError> {
        if layer_columns.is_empty() {
            return Err(RemoteArenaContractError::InvalidColumnLayout {
                detail: "at least one Engram layer is required".into(),
            });
        }
        if num_ranks == 0 {
            return Err(RemoteArenaContractError::InvalidColumnLayout {
                detail: "at least one Spark rank is required".into(),
            });
        }
        if row_bytes == 0 || u32::try_from(row_bytes).is_err() {
            return Err(RemoteArenaContractError::InvalidColumnLayout {
                detail: format!("invalid Engram row_bytes {row_bytes}"),
            });
        }

        #[derive(Clone, Copy)]
        struct PendingCol {
            layer: usize,
            column: usize,
            row_start: u64,
            row_count: u64,
            byte_len: u64,
        }

        let mut pending = Vec::new();
        let mut layer_rows = Vec::with_capacity(layer_columns.len());
        let mut layer_col_counts = Vec::with_capacity(layer_columns.len());
        for (layer, cols) in layer_columns.iter().enumerate() {
            if cols.is_empty() {
                return Err(RemoteArenaContractError::InvalidColumnLayout {
                    detail: format!("Engram layer {layer} has zero columns"),
                });
            }
            let mut row_cursor = 0u64;
            for (column, &row_count) in cols.iter().enumerate() {
                if row_count == 0 {
                    return Err(RemoteArenaContractError::InvalidColumnLayout {
                        detail: format!("Engram layer {layer} column {column} has zero rows"),
                    });
                }
                let byte_len = row_count
                    .checked_mul(row_bytes as u64)
                    .ok_or(RemoteArenaContractError::Overflow)?;
                pending.push(PendingCol {
                    layer,
                    column,
                    row_start: row_cursor,
                    row_count,
                    byte_len,
                });
                row_cursor = row_cursor
                    .checked_add(row_count)
                    .ok_or(RemoteArenaContractError::Overflow)?;
            }
            layer_rows.push(row_cursor);
            layer_col_counts.push(cols.len());
        }

        // LPT greedy assignment by byte length (descending), tie-broken by `(layer, column)` ascending.
        pending.sort_by(|a, b| {
            b.byte_len
                .cmp(&a.byte_len)
                .then_with(|| a.layer.cmp(&b.layer))
                .then_with(|| a.column.cmp(&b.column))
        });

        let mut rank_used_bytes = vec![0u64; num_ranks];
        let mut assigned: Vec<Vec<Option<EngramColumnAssignment>>> = layer_col_counts
            .iter()
            .map(|&n| vec![None; n])
            .collect();

        for col in pending {
            let (best_rank, &base_offset) = rank_used_bytes
                .iter()
                .enumerate()
                .min_by_key(|&(rank, &bytes)| (bytes, rank))
                .expect("num_ranks > 0");
            let new_used = base_offset
                .checked_add(col.byte_len)
                .ok_or(RemoteArenaContractError::Overflow)?;
            rank_used_bytes[best_rank] = new_used;
            assigned[col.layer][col.column] = Some(EngramColumnAssignment {
                layer: col.layer,
                column: col.column,
                row_start: col.row_start,
                row_count: col.row_count,
                rank: best_rank,
                remote_base_offset: base_offset,
                byte_len: col.byte_len,
            });
        }

        let layers: Vec<Vec<EngramColumnAssignment>> = assigned
            .into_iter()
            .map(|cols| cols.into_iter().map(|c| c.expect("assigned")).collect())
            .collect();

        let max_used = rank_used_bytes.iter().copied().max().unwrap_or(0);
        let thp = REMOTE_ARENA_THP_BYTES as u64;
        let rem = max_used % thp;
        let aligned_u64 = if rem == 0 {
            max_used
        } else {
            max_used
                .checked_add(thp - rem)
                .ok_or(RemoteArenaContractError::Overflow)?
        };
        let per_rank_arena_bytes =
            usize::try_from(aligned_u64).map_err(|_| RemoteArenaContractError::Overflow)?;

        Ok(Self {
            row_bytes,
            num_ranks,
            layers,
            layer_rows,
            rank_used_bytes,
            per_rank_arena_bytes,
        })
    }

    pub fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    pub fn num_ranks(&self) -> usize {
        self.num_ranks
    }

    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    pub fn layer_rows(&self, layer: usize) -> Option<u64> {
        self.layer_rows.get(layer).copied()
    }

    pub fn layer_columns(&self, layer: usize) -> Option<&[EngramColumnAssignment]> {
        self.layers.get(layer).map(Vec::as_slice)
    }

    pub fn all_columns(&self) -> impl Iterator<Item = &EngramColumnAssignment> {
        self.layers.iter().flat_map(|cols| cols.iter())
    }

    pub fn rank_used_bytes(&self, rank: usize) -> Option<u64> {
        self.rank_used_bytes.get(rank).copied()
    }

    pub fn total_payload_bytes(&self) -> u64 {
        self.rank_used_bytes.iter().copied().sum()
    }

    /// Uniform 2 MiB THP-aligned arena size allocated on every Spark rank.
    pub fn per_rank_arena_bytes(&self) -> usize {
        self.per_rank_arena_bytes
    }

    /// Two-phase `RemoteArenaGrant` for `remote-arena/engram` on every Spark rank.
    pub fn per_rank_grant(&self) -> RemoteArenaGrant {
        RemoteArenaGrant {
            owner: RemoteArenaOwner::Engram,
            bytes: self.per_rank_arena_bytes,
        }
    }

    /// Per-rank named Spark ledger accounting (`remote-arena/engram` + `remote-arena/registration`,
    /// `other_bytes == 0`).
    pub fn per_rank_accounting(
        &self,
        base_page_bytes: u64,
    ) -> Result<RemoteArenaAccounting, RemoteArenaContractError> {
        let arena_bytes = self.per_rank_arena_bytes as u64;
        let reg = registration_overhead_bytes(
            arena_bytes,
            base_page_bytes,
            REMOTE_ARENA_THP_BYTES as u64,
        )?;
        Ok(RemoteArenaAccounting::for_arena(
            RemoteArenaOwner::Engram,
            arena_bytes,
            reg,
        ))
    }

    /// Resolves `(layer, row)` to its exact 64-bit `(rank, remote_offset)` inside the Spark arena.
    pub fn locate(&self, layer: usize, row: u64) -> Result<RemoteRowLocation, RemoteArenaContractError> {
        let cols = self.layers.get(layer).ok_or_else(|| {
            RemoteArenaContractError::InvalidColumnLayout {
                detail: format!("Engram layer {layer} out of range (layers={})", self.layers.len()),
            }
        })?;
        let rows = self.layer_rows[layer];
        if row >= rows {
            return Err(RemoteArenaContractError::RowOutOfRange { layer, row, rows });
        }
        let idx = cols.partition_point(|c| c.row_start <= row);
        debug_assert!(idx > 0);
        let col = &cols[idx - 1];
        let row_in_column = row - col.row_start;
        debug_assert!(row_in_column < col.row_count);
        let byte_delta = row_in_column
            .checked_mul(self.row_bytes as u64)
            .ok_or(RemoteArenaContractError::Overflow)?;
        let remote_offset = col
            .remote_base_offset
            .checked_add(byte_delta)
            .ok_or(RemoteArenaContractError::Overflow)?;
        Ok(RemoteRowLocation {
            rank: col.rank,
            column: col.column,
            row_in_column,
            remote_offset,
            row_bytes: self.row_bytes as u32,
        })
    }

    /// Deterministic `min(row_count, 1024)` distinct global row IDs spanning `col`, always
    /// including both endpoints (`row_start` and `row_start + row_count - 1`) plus uniform
    /// interior coverage for the post-fill byte-exact spot-check (RFC §4b).
    pub fn spot_check_rows(col: &EngramColumnAssignment) -> Vec<u64> {
        let count = col.row_count.min(ENGRAM_SPOT_CHECK_ROWS_PER_COLUMN as u64) as usize;
        if count == 0 {
            return Vec::new();
        }
        if col.row_count <= ENGRAM_SPOT_CHECK_ROWS_PER_COLUMN as u64 {
            return (col.row_start..col.row_start + col.row_count).collect();
        }
        let span = u128::from(col.row_count - 1);
        let denom = (ENGRAM_SPOT_CHECK_ROWS_PER_COLUMN - 1) as u128;
        let mut out = Vec::with_capacity(ENGRAM_SPOT_CHECK_ROWS_PER_COLUMN);
        for i in 0..ENGRAM_SPOT_CHECK_ROWS_PER_COLUMN {
            let local = ((i as u128 * span) / denom) as u64;
            out.push(col.row_start + local);
        }
        out
    }
}

/// Reservation priority order for Spark RAM RemoteArenas (Decision #163 A2):
/// `remote-arena/kv` (Host Prefix Cache) is ALWAYS reserved first, and
/// `remote-arena/engram` is reserved second all-or-nothing from the remaining Spark RAM.
pub const SPARK_ADMISSION_ORDER: [RemoteArenaOwner; 2] = [
    RemoteArenaOwner::Kv,
    RemoteArenaOwner::Engram,
];

/// Planned Spark `remote-arena/kv` grant reserved first from per-rank leftover Spark RAM
/// up to the bounded `HOST_CACHE_BYTES` quota (Decision #163 A2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SparkKvPlan {
    /// Requested total cluster HostCache quota in bytes (`0` when disabled).
    pub requested_cluster_bytes: u64,
    /// Uniform 2 MiB THP-aligned per-rank grant (`None` if quota is 0 or `< 1` stripe fits).
    pub per_rank_grant: Option<RemoteArenaGrant>,
    /// Total granted cluster KV bytes (`per_rank_grant.bytes * num_ranks`).
    pub granted_cluster_bytes: u64,
    /// Per-rank named ledger accounting (`remote-arena/kv` + `remote-arena/registration`,
    /// strictly zero `other_bytes`).
    pub per_rank_accounting: RemoteArenaAccounting,
    /// Remaining leftover bytes on each Spark rank AFTER reserving HostCache (input to Engram).
    pub per_rank_remaining_bytes: Vec<u64>,
}

/// Pure planner outcome for Spark-resident `remote-arena/engram` grant, evaluated SECOND
/// (all-or-nothing) strictly from remaining Spark RAM after HostCache reservation (Decision #163 A2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SparkEngramPlan {
    Granted {
        grant: RemoteArenaGrant,
        per_rank_accounting: RemoteArenaAccounting,
        per_rank_remaining_bytes: Vec<u64>,
    },
    Insufficient {
        rank: usize,
        required_bytes: u64,
        remaining_after_kv_bytes: u64,
    },
}

/// Combined HostCache-first Spark RemoteArena admission plan (Decision #163 A2).
///
/// Ordering invariant:
/// 1. `remote-arena/kv` + its `remote-arena/registration` is reserved FIRST up to `kv_quota_bytes`.
/// 2. `remote-arena/engram` + its `remote-arena/registration` is reserved SECOND, all-or-nothing,
///    strictly from `kv.per_rank_remaining_bytes`.
/// 3. `total_per_rank_accounting` carries strictly named owners (`other_bytes() == 0`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SparkRemoteArenaPlan {
    pub kv: SparkKvPlan,
    pub engram: SparkEngramPlan,
    pub total_per_rank_accounting: RemoteArenaAccounting,
    pub per_rank_remaining_bytes: Vec<u64>,
}

impl SparkRemoteArenaPlan {
    /// Two-phase admission grants in mandatory HostCache-first order (`[Kv?, Engram?]`).
    pub fn two_phase_grants(&self) -> Vec<RemoteArenaGrant> {
        let mut grants = Vec::with_capacity(SPARK_ADMISSION_ORDER.len());
        if let Some(kv_grant) = self.kv.per_rank_grant {
            debug_assert_eq!(kv_grant.owner, SPARK_ADMISSION_ORDER[0]);
            grants.push(kv_grant);
        }
        if let SparkEngramPlan::Granted { grant, .. } = self.engram {
            debug_assert_eq!(grant.owner, SPARK_ADMISSION_ORDER[1]);
            grants.push(grant);
        }
        grants
    }

    pub fn engram_granted(&self) -> bool {
        matches!(self.engram, SparkEngramPlan::Granted { .. })
    }

    /// Diagnostic reason string when remaining Spark RAM after HostCache cannot fit Engram.
    pub fn engram_unavailable_reason(&self) -> Option<String> {
        match self.engram {
            SparkEngramPlan::Granted { .. } => None,
            SparkEngramPlan::Insufficient {
                rank,
                required_bytes,
                remaining_after_kv_bytes,
            } => Some(format!(
                "Spark rank {rank} has {remaining_after_kv_bytes} B remaining after HostCache ({} B/rank), below required {required_bytes} B for {}",
                self.kv.per_rank_accounting.total_bytes(),
                OWNER_REMOTE_ARENA_ENGRAM,
            )),
        }
    }
}

/// Reserves `remote-arena/kv` FIRST from per-rank leftover Spark RAM up to `kv_quota_bytes`
/// (Decision #163 A2).
///
/// Every rank receives the same 2 MiB THP-aligned grant (`REMOTE_ARENA_STRIPE_BYTES`) so
/// round-robin 2 MiB striping and two-phase commit/abort operate uniformly across all ranks.
/// `kv_quota_bytes` is floored to whole uniform stripe sets (`num_ranks * REMOTE_ARENA_STRIPE_BYTES`)
/// so `granted_cluster_bytes <= kv_quota_bytes` always holds and a sub-stripe-set quota grants `0`
/// instead of over-reserving RAM that Engram could otherwise use.
/// Both the arena backing (`remote-arena/kv`) and exact 2 MiB THP registration overhead
/// (`remote-arena/registration`) are deducted from every rank's leftover bytes.
pub fn plan_spark_kv_arena(
    per_rank_leftover_bytes: &[u64],
    kv_quota_bytes: u64,
    base_page_bytes: u64,
) -> Result<SparkKvPlan, RemoteArenaContractError> {
    if per_rank_leftover_bytes.is_empty() {
        return Err(RemoteArenaContractError::InvalidRankCount { ranks: 0 });
    }
    let stripe = REMOTE_ARENA_STRIPE_BYTES as u64;
    if base_page_bytes == 0 || !base_page_bytes.is_power_of_two() || base_page_bytes > stripe {
        return Err(RemoteArenaContractError::InvalidBasePageSize {
            page_bytes: base_page_bytes,
        });
    }
    if kv_quota_bytes == 0 {
        return Ok(SparkKvPlan {
            requested_cluster_bytes: 0,
            per_rank_grant: None,
            granted_cluster_bytes: 0,
            per_rank_accounting: RemoteArenaAccounting::default(),
            per_rank_remaining_bytes: per_rank_leftover_bytes.to_vec(),
        });
    }

    let num_ranks = per_rank_leftover_bytes.len() as u64;
    // Floor the bounded quota to whole uniform stripe sets (`num_ranks * 2 MiB`) so granted
    // backing NEVER exceeds `kv_quota_bytes` and sub-stripe-set quotas reserve zero bytes.
    let stripe_set_bytes = u128::from(num_ranks) * u128::from(stripe);
    let target_per_rank_stripes = u64::try_from(u128::from(kv_quota_bytes) / stripe_set_bytes)
        .map_err(|_| RemoteArenaContractError::Overflow)?;
    let min_leftover = *per_rank_leftover_bytes.iter().min().expect("non-empty ranks");

    // Largest `stripes` in `0..=target_per_rank_stripes` whose exact arena + registration cost
    // fits within `min_leftover` (and `usize`).
    let fits = |stripes: u64| -> Result<bool, RemoteArenaContractError> {
        if stripes == 0 {
            return Ok(true);
        }
        let Some(arena_bytes) = stripes.checked_mul(stripe) else {
            return Ok(false);
        };
        if usize::try_from(arena_bytes).is_err() {
            return Ok(false);
        }
        let reg = match registration_overhead_bytes(arena_bytes, base_page_bytes, stripe) {
            Ok(v) => v,
            Err(RemoteArenaContractError::Overflow) => return Ok(false),
            Err(err) => return Err(err),
        };
        Ok(arena_bytes
            .checked_add(reg)
            .is_some_and(|total| total <= min_leftover))
    };

    let chosen_stripes = if fits(target_per_rank_stripes)? {
        target_per_rank_stripes
    } else {
        let mut lo = 0u64;
        let mut hi = target_per_rank_stripes.min(min_leftover / stripe);
        while lo < hi {
            let mid = lo + (hi - lo).div_ceil(2);
            if fits(mid)? {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        lo
    };

    if chosen_stripes == 0 {
        return Ok(SparkKvPlan {
            requested_cluster_bytes: kv_quota_bytes,
            per_rank_grant: None,
            granted_cluster_bytes: 0,
            per_rank_accounting: RemoteArenaAccounting::default(),
            per_rank_remaining_bytes: per_rank_leftover_bytes.to_vec(),
        });
    }

    let per_rank_bytes = chosen_stripes
        .checked_mul(stripe)
        .ok_or(RemoteArenaContractError::Overflow)?;
    let per_rank_bytes_usize =
        usize::try_from(per_rank_bytes).map_err(|_| RemoteArenaContractError::Overflow)?;
    let reg = registration_overhead_bytes(per_rank_bytes, base_page_bytes, stripe)?;
    let per_rank_accounting = RemoteArenaAccounting::for_arena(
        RemoteArenaOwner::Kv,
        per_rank_bytes,
        reg,
    );
    let cost = per_rank_accounting.total_bytes();
    let per_rank_remaining_bytes: Vec<u64> = per_rank_leftover_bytes
        .iter()
        .map(|&leftover| leftover - cost)
        .collect();
    let granted_cluster_bytes = per_rank_bytes
        .checked_mul(num_ranks)
        .ok_or(RemoteArenaContractError::Overflow)?;
    debug_assert!(granted_cluster_bytes <= kv_quota_bytes);

    Ok(SparkKvPlan {
        requested_cluster_bytes: kv_quota_bytes,
        per_rank_grant: Some(RemoteArenaGrant {
            owner: RemoteArenaOwner::Kv,
            bytes: per_rank_bytes_usize,
        }),
        granted_cluster_bytes,
        per_rank_accounting,
        per_rank_remaining_bytes,
    })
}

/// Exact Spark `#1519` KV-tier vault reservation plan derived from post-admission per-rank Spark
/// leftovers (`remote-arena/kv` + `remote-arena/registration`, `other_bytes == 0`, zero slack
/// stripes).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SparkKvTierPlan {
    pub spark_plan: SparkKvPlan,
    pub per_rank_arena_bytes: u64,
    pub per_rank_registration_bytes: u64,
    pub cluster_arena_bytes: u64,
    pub component_layouts: Vec<KvVaultLayout>,
    pub complete_native_units: u64,
    pub complete_vault_tokens: u64,
}

impl SparkKvTierPlan {
    /// Exact net complete native KV units that runtime `plan_ract_bundles` admits from
    /// `self.per_rank_arena_bytes` (with `prefix_per_rank = 0`, `reserved_slots = 0`).
    ///
    /// When `target_vault_units` capped `plan_spark_kv_tier_vaults`, rounding the exact
    /// reservation up to 2 MiB THPs may allow a few extra native units inside the same
    /// `per_rank_arena_bytes`. Both `cuteafd plan` and runtime mark-vault sizing must use
    /// this exact runtime capacity so plan == runtime stays bit-exact (`#1623`).
    pub fn runtime_capacity_units(&self) -> Result<u64, RemoteArenaContractError> {
        let Some(first) = self.component_layouts.first() else {
            return Err(RemoteArenaContractError::InvalidColumnLayout {
                detail: "SparkKvTierPlan has zero component layouts".into(),
            });
        };
        let ranks = first.ranks();
        let components: Vec<(u32, KvBankPage)> = self
            .component_layouts
            .iter()
            .map(|c| (c.group_banks(), c.page()))
            .collect();
        spark_kv_tier_capacity_units(self.per_rank_arena_bytes, ranks, &components)
    }
}

/// Exact maximum complete native KV units fitting inside `per_rank_arena_bytes` across `ranks`
/// Spark workers (matching runtime `plan_ract_bundles` with `prefix_per_rank = 0` and
/// `reserved_slots = 0`).
pub fn spark_kv_tier_capacity_units(
    per_rank_arena_bytes: u64,
    ranks: usize,
    components: &[(u32, KvBankPage)],
) -> Result<u64, RemoteArenaContractError> {
    if ranks == 0 {
        return Err(RemoteArenaContractError::InvalidRankCount { ranks: 0 });
    }
    if components.is_empty() {
        return Err(RemoteArenaContractError::InvalidColumnLayout {
            detail: "Spark KV-tier capacity sizing requires >= 1 component".into(),
        });
    }
    let mut unit_bytes = 0u64;
    for &(group_banks, page) in components {
        if group_banks == 0 || page.page_bytes == 0 || page.records_per_page == 0 || page.record_bytes == 0 {
            return Err(RemoteArenaContractError::InvalidColumnLayout {
                detail: "Spark KV-tier component must have positive group_banks and page geometry".into(),
            });
        }
        let comp_bytes = page
            .page_bytes
            .checked_mul(u64::from(group_banks))
            .ok_or(RemoteArenaContractError::Overflow)?;
        unit_bytes = unit_bytes
            .checked_add(comp_bytes)
            .ok_or(RemoteArenaContractError::Overflow)?;
    }
    let total_cluster = per_rank_arena_bytes
        .checked_mul(ranks as u64)
        .ok_or(RemoteArenaContractError::Overflow)?;
    let hi_bound = total_cluster / unit_bytes;
    let fits = |units: u64| -> Result<bool, RemoteArenaContractError> {
        let mut per_rank_sum = 0u64;
        for &(group_banks, page) in components {
            let layout = match KvVaultLayout::new(units, group_banks, page, ranks) {
                Ok(l) => l,
                Err(RemoteArenaContractError::Overflow) => return Ok(false),
                Err(err) => return Err(err),
            };
            let Some(next) = per_rank_sum.checked_add(layout.per_rank_reservation_bytes()) else {
                return Ok(false);
            };
            if next > per_rank_arena_bytes {
                return Ok(false);
            }
            per_rank_sum = next;
        }
        Ok(true)
    };
    let mut best = 0u64;
    if hi_bound >= 1 {
        let mut lo = 1u64;
        let mut hi = hi_bound;
        while lo <= hi {
            let mid = lo + (hi - lo) / 2;
            if fits(mid)? {
                best = mid;
                match mid.checked_add(1) {
                    Some(next) => lo = next,
                    None => break,
                }
            } else if mid == 1 {
                break;
            } else {
                hi = mid - 1;
            }
        }
    }
    if best == 0 {
        return Err(RemoteArenaContractError::InvalidColumnLayout {
            detail: format!(
                "Spark remote-arena/kv grant ({per_rank_arena_bytes} B/rank across {ranks} rank(s)) fits 0 complete KV units"
            ),
        });
    }
    Ok(best)
}

/// Plans an exact, zero-slack `#1519` Spark KV-tier vault reservation from per-rank Spark
/// leftover bytes (after experts, owners, runtime, vision, headroom, and `#1518` export-ring
/// reserve):
/// 1. Bounds Spark RAM by `target_vault_units` (when `Some(u)` with `u > 0`) or all available
///    uniform 2 MiB THP leftover across every rank.
/// 2. Binary-searches the largest positive complete-unit count `units >= 1` whose component
///    [`KvVaultLayout`] THP reservations fit inside the uniform per-rank arena grant (after
///    subtracting exact `remote-arena/registration` overhead).
/// 3. Re-runs [`plan_spark_kv_arena`] at the exact summed vault reservation bytes so every
///    reserved 2 MiB stripe on every Spark rank is owned by a vault (`other_bytes == 0`).
///
/// Fails closed if `per_rank_leftover_bytes` is empty, `components` is empty, `native_unit_rows`
/// is 0, or `< 1` complete native unit fits across all component vaults.
pub fn plan_spark_kv_tier_vaults(
    per_rank_leftover_bytes: &[u64],
    target_vault_units: Option<u64>,
    base_page_bytes: u64,
    native_unit_rows: u16,
    components: &[(u32, KvBankPage)],
) -> Result<SparkKvTierPlan, RemoteArenaContractError> {
    let ranks = per_rank_leftover_bytes.len();
    if ranks == 0 {
        return Err(RemoteArenaContractError::InvalidRankCount { ranks: 0 });
    }
    if native_unit_rows == 0 || components.is_empty() {
        return Err(RemoteArenaContractError::InvalidColumnLayout {
            detail: "Spark KV-tier vault planning requires positive native_unit_rows and >= 1 component".into(),
        });
    }
    let mut unit_bytes = 0u64;
    for &(group_banks, page) in components {
        if group_banks == 0 || page.page_bytes == 0 || page.records_per_page == 0 || page.record_bytes == 0 {
            return Err(RemoteArenaContractError::InvalidColumnLayout {
                detail: "Spark KV-tier component must have positive group_banks and page geometry".into(),
            });
        }
        let comp_bytes = page
            .page_bytes
            .checked_mul(u64::from(group_banks))
            .ok_or(RemoteArenaContractError::Overflow)?;
        unit_bytes = unit_bytes
            .checked_add(comp_bytes)
            .ok_or(RemoteArenaContractError::Overflow)?;
    }

    // First find the maximum uniform per-rank arena grant that fits inside all Spark ranks'
    // leftovers (after exact 2 MiB THP registration overhead).
    let max_plan = plan_spark_kv_arena(per_rank_leftover_bytes, u64::MAX, base_page_bytes)?;
    let Some(max_grant) = max_plan.per_rank_grant else {
        let min_leftover = *per_rank_leftover_bytes.iter().min().unwrap_or(&0);
        return Err(RemoteArenaContractError::InvalidColumnLayout {
            detail: format!(
                "Spark per-rank leftover ({min_leftover} B across {ranks} rank(s)) cannot fit even one 2 MiB remote-arena/kv stripe"
            ),
        });
    };
    let max_per_rank = max_grant.bytes as u64;
    let max_cluster = max_per_rank
        .checked_mul(ranks as u64)
        .ok_or(RemoteArenaContractError::Overflow)?;
    let mut hi_bound = max_cluster / unit_bytes;
    if let Some(target) = target_vault_units.filter(|&t| t > 0) {
        hi_bound = hi_bound.min(target);
    }

    let fits_units = |units: u64| -> Result<Option<(Vec<KvVaultLayout>, u64)>, RemoteArenaContractError> {
        if units == 0 {
            return Ok(None);
        }
        let mut layouts = Vec::with_capacity(components.len());
        let mut per_rank_sum = 0u64;
        for &(group_banks, page) in components {
            let layout = match KvVaultLayout::new(units, group_banks, page, ranks) {
                Ok(layout) => layout,
                Err(RemoteArenaContractError::Overflow) => return Ok(None),
                Err(err) => return Err(err),
            };
            let Some(next) = per_rank_sum.checked_add(layout.per_rank_reservation_bytes()) else {
                return Ok(None);
            };
            if next > max_per_rank {
                return Ok(None);
            }
            per_rank_sum = next;
            layouts.push(layout);
        }
        Ok(Some((layouts, per_rank_sum)))
    };

    let mut best: Option<(u64, Vec<KvVaultLayout>, u64)> = None;
    if hi_bound >= 1 {
        let mut lo = 1u64;
        let mut hi = hi_bound;
        while lo <= hi {
            let mid = lo + (hi - lo) / 2;
            if let Some((layouts, per_rank)) = fits_units(mid)? {
                best = Some((mid, layouts, per_rank));
                match mid.checked_add(1) {
                    Some(next) => lo = next,
                    None => break,
                }
            } else {
                if mid == 1 {
                    break;
                }
                hi = mid - 1;
            }
        }
    }

    let Some((complete_native_units, component_layouts, exact_per_rank)) = best else {
        return Err(RemoteArenaContractError::InvalidColumnLayout {
            detail: format!(
                "Spark remote-arena/kv max grant ({max_per_rank} B/rank across {ranks} rank(s)) cannot fit even 1 complete {native_unit_rows}-token KV vault unit ({} components, {unit_bytes} B/unit)",
                components.len()
            ),
        });
    };

    let exact_cluster = exact_per_rank
        .checked_mul(ranks as u64)
        .ok_or(RemoteArenaContractError::Overflow)?;
    let spark_plan = plan_spark_kv_arena(per_rank_leftover_bytes, exact_cluster, base_page_bytes)?;
    let Some(exact_grant) = spark_plan.per_rank_grant else {
        return Err(RemoteArenaContractError::InvalidColumnLayout {
            detail: "exact Spark KV-tier vault reservation unexpectedly yielded zero grant".into(),
        });
    };
    if exact_grant.bytes as u64 != exact_per_rank {
        return Err(RemoteArenaContractError::InvalidColumnLayout {
            detail: format!(
                "exact Spark KV-tier vault reservation mismatch: granted {} B/rank != required {exact_per_rank} B/rank",
                exact_grant.bytes
            ),
        });
    }
    let complete_vault_tokens = complete_native_units
        .checked_mul(u64::from(native_unit_rows))
        .ok_or(RemoteArenaContractError::Overflow)?;

    Ok(SparkKvTierPlan {
        per_rank_arena_bytes: spark_plan.per_rank_accounting.kv_bytes,
        per_rank_registration_bytes: spark_plan.per_rank_accounting.registration_bytes,
        cluster_arena_bytes: spark_plan.granted_cluster_bytes,
        spark_plan,
        component_layouts,
        complete_native_units,
        complete_vault_tokens,
    })
}

/// Plans Spark RemoteArena grants in mandatory HostCache-first order (Decision #163 A2):
/// 1. Reserves `remote-arena/kv` FIRST up to `kv_quota_bytes` (including exact registration overhead).
/// 2. Reserves `remote-arena/engram` SECOND all-or-nothing from the remaining per-rank Spark RAM.
///
/// If remaining Spark RAM after HostCache is insufficient for the full Engram grant, HostCache
/// keeps its full grant and `engram` returns [`SparkEngramPlan::Insufficient`].
pub fn plan_spark_remote_arenas(
    per_rank_leftover_bytes: &[u64],
    kv_quota_bytes: u64,
    column_map: &EngramColumnMap,
    base_page_bytes: u64,
) -> Result<SparkRemoteArenaPlan, RemoteArenaContractError> {
    if per_rank_leftover_bytes.is_empty() {
        return Err(RemoteArenaContractError::InvalidRankCount { ranks: 0 });
    }
    if per_rank_leftover_bytes.len() != column_map.num_ranks() {
        return Err(RemoteArenaContractError::InvalidColumnLayout {
            detail: format!(
                "Spark leftover rank count {} differs from Engram column map ranks {}",
                per_rank_leftover_bytes.len(),
                column_map.num_ranks()
            ),
        });
    }

    // Phase 1 (FIRST): reserve `remote-arena/kv` up to the bounded HostCache quota.
    let kv = plan_spark_kv_arena(per_rank_leftover_bytes, kv_quota_bytes, base_page_bytes)?;

    // Phase 2 (SECOND): reserve `remote-arena/engram` all-or-nothing from remaining Spark RAM.
    let engram_grant = column_map.per_rank_grant();
    let engram_accounting = column_map.per_rank_accounting(base_page_bytes)?;
    debug_assert_eq!(engram_accounting.other_bytes(), 0);
    let required_bytes = engram_accounting.total_bytes();

    let mut after_engram = Vec::with_capacity(kv.per_rank_remaining_bytes.len());
    for (rank, &remaining_after_kv_bytes) in kv.per_rank_remaining_bytes.iter().enumerate() {
        if remaining_after_kv_bytes < required_bytes {
            let total_per_rank_accounting = kv.per_rank_accounting;
            let per_rank_remaining_bytes = kv.per_rank_remaining_bytes.clone();
            return Ok(SparkRemoteArenaPlan {
                kv,
                engram: SparkEngramPlan::Insufficient {
                    rank,
                    required_bytes,
                    remaining_after_kv_bytes,
                },
                total_per_rank_accounting,
                per_rank_remaining_bytes,
            });
        }
        after_engram.push(remaining_after_kv_bytes - required_bytes);
    }

    let mut total_per_rank_accounting = kv.per_rank_accounting;
    total_per_rank_accounting.add_assign(engram_accounting);
    debug_assert_eq!(total_per_rank_accounting.other_bytes(), 0);
    Ok(SparkRemoteArenaPlan {
        kv,
        engram: SparkEngramPlan::Granted {
            grant: engram_grant,
            per_rank_accounting: engram_accounting,
            per_rank_remaining_bytes: after_engram.clone(),
        },
        total_per_rank_accounting,
        per_rank_remaining_bytes: after_engram,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dmabuf_interior_matches_rfc_b2_examples() {
        // V4.1 BackboneMark: 2,720,064 B (% 4096 = 320) -> 2,723,840 B aligned, +4096 raw.
        let backbone_logical = 2_720_064;
        let backbone_raw = dmabuf_overalloc_bytes(backbone_logical, 4096).unwrap();
        assert_eq!(backbone_raw, 2_723_840 + 4096);
        for sub_page_offset in [0usize, 256, 512, 3840, 4095] {
            let base = 0x10_0000 + sub_page_offset;
            let interior =
                dmabuf_interior_range(base, backbone_raw, backbone_logical, 4096).unwrap();
            assert_eq!(interior.interior_ptr % 4096, 0);
            assert_eq!(interior.interior_bytes, 2_723_840);
            assert!(interior.interior_ptr >= base);
            assert!(interior.interior_offset + interior.interior_bytes <= backbone_raw);
        }

        // V4.1 DRAFT_MARK_BYTES: 202,752 B (% 4096 = 2048) -> 204,800 B aligned.
        let draft_raw = dmabuf_overalloc_bytes(202_752, 4096).unwrap();
        assert_eq!(draft_raw, 204_800 + 4096);
        let draft = dmabuf_interior_range(0x20_0100, draft_raw, 202_752, 4096).unwrap();
        assert_eq!(draft.interior_ptr, 0x20_1000);
        assert_eq!(draft.interior_bytes, 204_800);

        // GLM-5 / MiniMax 256 B scratch -> 4096 B interior, 8192 B raw.
        let scratch_raw = dmabuf_overalloc_bytes(256, 4096).unwrap();
        assert_eq!(scratch_raw, 8192);
        let scratch = dmabuf_interior_range(0x30_0100, scratch_raw, 256, 4096).unwrap();
        assert_eq!(scratch.interior_ptr, 0x30_1000);
        assert_eq!(scratch.interior_bytes, 4096);
        assert_eq!(scratch.interior_offset, 3840);
    }

    #[test]
    fn dmabuf_interior_rejects_undersized_unaligned_and_overflow() {
        // Sub-page pointer without slack fails closed.
        let err = dmabuf_interior_range(0x10_0100, 4096, 256, 4096).unwrap_err();
        assert!(matches!(err, DmabufAlignmentError::InsufficientSlack { .. }));

        // Exact page-aligned base with exact aligned length succeeds without slack.
        let exact = dmabuf_interior_range(0x10_0000, 4096, 256, 4096).unwrap();
        assert_eq!(exact.interior_ptr, 0x10_0000);
        assert_eq!(exact.interior_offset, 0);
        assert_eq!(exact.interior_bytes, 4096);

        // Edge refusals.
        assert_eq!(
            dmabuf_interior_range(0, 8192, 256, 4096),
            Err(DmabufAlignmentError::NullPointer)
        );
        assert_eq!(
            dmabuf_interior_range(0x10_0000, 8192, 0, 4096),
            Err(DmabufAlignmentError::ZeroLength)
        );
        assert_eq!(
            dmabuf_overalloc_bytes(256, 2048),
            Err(DmabufAlignmentError::InvalidPageSize { page_bytes: 2048 })
        );
        assert_eq!(
            dmabuf_overalloc_bytes(usize::MAX, 4096),
            Err(DmabufAlignmentError::Overflow)
        );
    }

    #[test]
    fn registration_overhead_enforces_strict_2mib_thp() {
        // 31.5 GiB Engram shard under 2 MiB THP -> 2,195,456 B (~2.1 MiB, well under 16 MiB census tolerance).
        let engram_31_5g = 63u64 * (1u64 << 29);
        let reg = registration_overhead_bytes(engram_31_5g, 4096, REMOTE_ARENA_THP_BYTES as u64)
            .unwrap();
        assert_eq!(reg, 2_195_456);
        assert!(reg > 0 && reg < REMOTE_ARENA_CENSUS_TOLERANCE_BYTES);
        assert_eq!(reg % 4096, 0);

        // 4 KiB fallback is strictly refused (RFC I4).
        let err = registration_overhead_bytes(engram_31_5g, 4096, 4096).unwrap_err();
        assert!(matches!(
            err,
            RemoteArenaContractError::UnsupportedHugePageSize { .. }
        ));

        // Non-2 MiB aligned arena size refused.
        let err = registration_overhead_bytes(4096, 4096, REMOTE_ARENA_THP_BYTES as u64)
            .unwrap_err();
        assert!(matches!(
            err,
            RemoteArenaContractError::UnalignedArenaSize { .. }
        ));
    }

    #[test]
    fn registration_overhead_for_backing_accounts_for_full_partial_and_zero_thp() {
        let thp = REMOTE_ARENA_THP_BYTES as u64;
        let six_mib = 3 * thp;
        let engram_31_5g = 63u64 * (1u64 << 29);

        // 1. 100% 2 MiB THP matches `registration_overhead_bytes` identically.
        assert_eq!(
            registration_overhead_bytes_for_backing(six_mib, six_mib, 4096).unwrap(),
            registration_overhead_bytes(six_mib, 4096, thp).unwrap()
        );
        assert_eq!(
            registration_overhead_bytes_for_backing(six_mib, six_mib, 4096).unwrap(),
            4096
        );
        assert_eq!(
            registration_overhead_bytes_for_backing(engram_31_5g, engram_31_5g, 4096).unwrap(),
            registration_overhead_bytes(engram_31_5g, 4096, thp).unwrap()
        );
        assert_eq!(
            registration_overhead_bytes_for_backing(engram_31_5g, engram_31_5g, 4096).unwrap(),
            2_195_456
        );

        // 2. Partial THP (6 MiB arena: 4 MiB THP + 2 MiB base pages):
        //    (2 huge + 512 base) * 136 = 69,904 -> rounded up to 4096 = 73,728 B (NOT 4,096 B).
        let partial_4m_2m =
            registration_overhead_bytes_for_backing(six_mib, 2 * thp, 4096).unwrap();
        assert_eq!(partial_4m_2m, 73_728);
        assert_eq!(partial_4m_2m % 4096, 0);

        // 6 MiB arena: 2 MiB THP + 4 MiB base pages -> (1 + 1024) * 136 = 139,400 -> 143,360 B.
        let partial_2m_4m = registration_overhead_bytes_for_backing(six_mib, thp, 4096).unwrap();
        assert_eq!(partial_2m_4m, 143_360);

        // 3. 0% THP (pure 4 KiB base pages):
        //    6 MiB -> 1536 * 136 = 208,896 B (already 4096-aligned).
        //    31.5 GiB -> 8,257,536 * 136 = 1,123,024,896 B.
        let zero_thp_6m = registration_overhead_bytes_for_backing(six_mib, 0, 4096).unwrap();
        assert_eq!(zero_thp_6m, 208_896);
        assert_eq!(
            registration_overhead_bytes_for_backing(engram_31_5g, 0, 4096).unwrap(),
            1_123_024_896
        );
        assert!(4096 < partial_4m_2m && partial_4m_2m < partial_2m_4m && partial_2m_4m < zero_thp_6m);

        // 4. 64 KiB host base page support.
        //    6 MiB, 4 MiB THP + 2 MiB (32 x 64 KiB) -> (2 + 32) * 136 = 4,624 -> rounded up to 65,536.
        assert_eq!(
            registration_overhead_bytes_for_backing(six_mib, 2 * thp, 65_536).unwrap(),
            65_536
        );

        // 5. Invalid inputs fail closed.
        assert!(matches!(
            registration_overhead_bytes_for_backing(six_mib, six_mib + thp, 4096),
            Err(RemoteArenaContractError::InvalidAnonHugeBytes { .. })
        ));
        assert!(matches!(
            registration_overhead_bytes_for_backing(six_mib, thp + 4096, 4096),
            Err(RemoteArenaContractError::InvalidAnonHugeBytes { .. })
        ));
        assert!(matches!(
            registration_overhead_bytes_for_backing(0, 0, 4096),
            Err(RemoteArenaContractError::UnalignedArenaSize { .. })
        ));
        assert!(matches!(
            registration_overhead_bytes_for_backing(six_mib, 0, 0),
            Err(RemoteArenaContractError::InvalidBasePageSize { page_bytes: 0 })
        ));
    }

    #[test]
    fn accounting_has_named_owners_and_zero_other_bytes() {
        let mut acc = RemoteArenaAccounting::for_arena(RemoteArenaOwner::Kv, 1 << 30, 81_920);
        acc.add_assign(RemoteArenaAccounting::for_arena(
            RemoteArenaOwner::Engram,
            63 << 29,
            2_195_456,
        ));
        let reply_ref = RemoteArenaAccounting::for_arena(RemoteArenaOwner::ReplyRef, 252 << 20, 4096);
        assert_eq!(reply_ref.reply_ref_bytes, 252 << 20);
        assert_eq!((reply_ref.kv_bytes, reply_ref.engram_bytes), (0, 0));
        acc.add_assign(reply_ref);
        assert_eq!(acc.other_bytes(), 0);
        assert_eq!(
            acc.total_bytes(),
            (1 << 30) + (63 << 29) + (252 << 20) + 81_920 + 2_195_456 + 4096
        );
        let entries = acc.named_entries();
        let names: Vec<&str> = entries.iter().map(|(n, _, _)| *n).collect();
        assert_eq!(
            names,
            vec![
                OWNER_REMOTE_ARENA_KV,
                OWNER_REMOTE_ARENA_ENGRAM,
                OWNER_REMOTE_ARENA_REPLY_REF,
                OWNER_REMOTE_ARENA_REGISTRATION,
            ]
        );
        assert_eq!(entries[2].1, MemoryKind::Tables);
        assert_eq!(
            RemoteArenaOwner::ReplyRef.tag(),
            Tag::new(MemoryKind::Tables, OWNER_REMOTE_ARENA_REPLY_REF)
        );
        let sum: u64 = entries.iter().map(|(_, _, b)| *b).sum();
        assert_eq!(sum, acc.total_bytes());
        let export = RemoteArenaAccounting::for_arena(RemoteArenaOwner::ExpertExport, 8 << 20, 8192);
        assert_eq!(
            export.named_entries(),
            vec![
                (OWNER_REMOTE_ARENA_EXPERT_EXPORT, MemoryKind::Experts, 8 << 20),
                (OWNER_REMOTE_ARENA_REGISTRATION, MemoryKind::Transport, 8192),
            ]
        );
        assert_eq!(export.total_bytes(), (8 << 20) + 8192);
        assert!(serde_json::to_value(export).unwrap().get("expert_writeback_bytes").is_none());
        let mut combined = export;
        combined.add_assign(RemoteArenaAccounting::for_arena(
            RemoteArenaOwner::ExpertWriteback, 2 << 20, 4096,
        ));
        assert_eq!(combined.other_bytes(), 0);
        assert_eq!(combined.total_bytes(), (10 << 20) + 12288);
        assert_eq!(combined.named_entries()[1], (OWNER_REMOTE_ARENA_EXPERT_WRITEBACK, MemoryKind::Experts, 2 << 20));
    }

    #[test]
    fn two_phase_commits_only_when_all_ranks_succeed() {
        let grant = RemoteArenaGrant {
            owner: RemoteArenaOwner::Engram,
            bytes: 63 << 29,
        };
        let all_ok: Vec<_> = (0..6)
            .map(|rank| RemoteArenaPhase1Report {
                rank,
                owner: grant.owner,
                bytes: grant.bytes,
                outcome: RemoteArenaPhase1Outcome::Allocated {
                    rkey: 100 + rank as u32,
                    registration_bytes: 2_195_456,
                },
            })
            .collect();
        assert_eq!(decide_two_phase(grant, 6, &all_ok), RemoteArenaDecision::Commit);

        // One rank refused -> abort all 6 (RFC B4).
        let mut partial = all_ok.clone();
        partial[5].outcome = RemoteArenaPhase1Outcome::Refused {
            reason: RemoteArenaRefusal::ThpUnavailable {
                detail: "enabled=[never]".into(),
            },
        };
        match decide_two_phase(grant, 6, &partial) {
            RemoteArenaDecision::Abort {
                failed_ranks,
                missing_ranks,
                ..
            } => {
                assert_eq!(failed_ranks.len(), 1);
                assert_eq!(failed_ranks[0].0, 5);
                assert!(missing_ranks.is_empty());
            }
            RemoteArenaDecision::Commit => panic!("partial refusal must abort"),
        }

        // Missing rank -> abort.
        match decide_two_phase(grant, 6, &all_ok[..5]) {
            RemoteArenaDecision::Abort { missing_ranks, .. } => {
                assert_eq!(missing_ranks, vec![5]);
            }
            RemoteArenaDecision::Commit => panic!("missing rank must abort"),
        }
    }

    #[test]
    fn memlock_insufficient_refusal_reports_distinct_pinned_and_arena_bytes() {
        let refusal = RemoteArenaRefusal::MemlockInsufficient {
            limit_bytes: 4 * 1024 * 1024,
            already_pinned_bytes: 3 * 1024 * 1024,
            arena_bytes: 2 * 1024 * 1024,
        };
        let msg = refusal.to_string();
        assert!(msg.contains("4194304 B"), "missing limit_bytes in `{msg}`");
        assert!(msg.contains("5242880 B"), "missing total required bytes in `{msg}`");
        assert!(
            msg.contains("3145728 B already pinned"),
            "missing already_pinned_bytes in `{msg}`"
        );
        assert!(
            msg.contains("2097152 B arena"),
            "missing arena_bytes in `{msg}`"
        );
        let json = serde_json::to_string(&refusal).unwrap();
        let parsed: RemoteArenaRefusal = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed, refusal);
    }

    #[test]
    fn engram_column_map_balances_fp8_and_nvfp4_across_6_ranks_with_64bit_offsets() {
        for (row_bytes, expected_total) in [
            (
                ENGRAM_FP8_ROW_BYTES,
                (crate::ENGRAM_ROWS[0] + crate::ENGRAM_ROWS[1]) * 264,
            ),
            (
                ENGRAM_INT8ROW_ROW_BYTES,
                (crate::ENGRAM_ROWS[0] + crate::ENGRAM_ROWS[1]) * 258,
            ),
            (
                ENGRAM_FQ6_ROW_BYTES,
                (crate::ENGRAM_ROWS[0] + crate::ENGRAM_ROWS[1]) * 194,
            ),
            (
                ENGRAM_NVFP4_ROW_BYTES,
                (crate::ENGRAM_ROWS[0] + crate::ENGRAM_ROWS[1]) * 144,
            ),
        ] {
            let map = EngramColumnMap::for_v41(row_bytes, 6).unwrap();
            assert_eq!(map.num_layers(), 2);
            assert_eq!(map.num_ranks(), 6);
            assert_eq!(map.row_bytes(), row_bytes);
            assert_eq!(map.total_payload_bytes(), expected_total);
            assert_eq!(map.per_rank_arena_bytes() % REMOTE_ARENA_THP_BYTES, 0);

            // Every rank holds exactly 8 of the 48 official columns.
            let mut per_rank_cols = [0usize; 6];
            for col in map.all_columns() {
                per_rank_cols[col.rank] += 1;
                assert!(
                    col.remote_base_offset + col.byte_len <= map.per_rank_arena_bytes() as u64
                );
            }
            assert_eq!(per_rank_cols, [8; 6]);

            // 64-bit locate checks: first and last row of every column, including offsets > 2^31.
            let mut saw_above_2gib = false;
            for col in map.all_columns() {
                let first = map.locate(col.layer, col.row_start).unwrap();
                assert_eq!(first.rank, col.rank);
                assert_eq!(first.column, col.column);
                assert_eq!(first.row_in_column, 0);
                assert_eq!(first.remote_offset, col.remote_base_offset);
                assert_eq!(first.row_bytes as usize, row_bytes);

                let last_row = col.row_start + col.row_count - 1;
                let last = map.locate(col.layer, last_row).unwrap();
                assert_eq!(last.rank, col.rank);
                assert_eq!(
                    last.remote_offset,
                    col.remote_base_offset + (col.row_count - 1) * row_bytes as u64
                );
                if last.remote_offset > (1u64 << 31) {
                    saw_above_2gib = true;
                }

                // Spot-check sample returns exact 1,024 strictly increasing distinct rows covering endpoints.
                let sample = EngramColumnMap::spot_check_rows(col);
                assert_eq!(sample.len(), ENGRAM_SPOT_CHECK_ROWS_PER_COLUMN);
                assert_eq!(sample[0], col.row_start);
                assert_eq!(*sample.last().unwrap(), last_row);
                assert!(sample.windows(2).all(|w| w[0] < w[1]));
            }
            assert!(saw_above_2gib, "official 31.5 GiB arena must exercise >2 GiB 64-bit offsets");

            // Accounting has zero other_bytes and named remote-arena/engram + registration owners.
            let acc = map.per_rank_accounting(4096).unwrap();
            assert_eq!(acc.other_bytes(), 0);
            assert_eq!(acc.engram_bytes, map.per_rank_arena_bytes() as u64);
            assert_eq!(acc.kv_bytes, 0);
            assert!(acc.registration_bytes > 0);
            assert!(acc.registration_bytes < REMOTE_ARENA_CENSUS_TOLERANCE_BYTES);

            // Out-of-range row fails closed.
            assert!(matches!(
                map.locate(0, crate::ENGRAM_ROWS[0]),
                Err(RemoteArenaContractError::RowOutOfRange { layer: 0, .. })
            ));
        }
    }

    #[test]
    fn engram_placement_mode_parses_strict_values() {
        use std::str::FromStr;
        assert_eq!(EngramPlacementMode::default(), EngramPlacementMode::Auto);
        assert_eq!(EngramPlacementMode::from_str("auto").unwrap(), EngramPlacementMode::Auto);
        assert_eq!(EngramPlacementMode::from_str("local").unwrap(), EngramPlacementMode::Local);
        assert_eq!(EngramPlacementMode::from_str("spark").unwrap(), EngramPlacementMode::Spark);
        assert!(EngramPlacementMode::from_str("AUTO").is_err());
        assert!(EngramPlacementMode::from_str("remote").is_err());
    }

    #[test]
    fn host_cache_placement_mode_parses_strict_values() {
        use std::str::FromStr;
        assert_eq!(HostCachePlacementMode::default(), HostCachePlacementMode::Auto);
        assert_eq!(HostCachePlacementMode::from_str("auto").unwrap(), HostCachePlacementMode::Auto);
        assert_eq!(HostCachePlacementMode::from_str("local").unwrap(), HostCachePlacementMode::Local);
        assert_eq!(HostCachePlacementMode::from_str("spark").unwrap(), HostCachePlacementMode::Spark);
        assert!(HostCachePlacementMode::from_str("AUTO").is_err());
        assert!(HostCachePlacementMode::from_str("remote").is_err());
        assert!(!REMOTE_ARENA_USE_RO1_WRITE_SOURCE);
    }

    #[test]
    fn striped_extent_splitting_is_bijective_and_balanced_across_ranks() {
        let s = REMOTE_ARENA_STRIPE_BYTES as u64;
        // Single-rank identity mapping across multiple 2 MiB stripes.
        let mut out = Vec::new();
        split_striped_extent(s - 512, 2048, 1, 2 * s, 64 << 20, &mut out).unwrap();
        assert_eq!(
            out,
            vec![
                StripeSlice {
                    rank: 0,
                    remote_offset: s - 512,
                    offset_in_extent: 0,
                    bytes: 512,
                },
                StripeSlice {
                    rank: 0,
                    remote_offset: s,
                    offset_in_extent: 512,
                    bytes: 1536,
                },
            ]
        );

        // 6 ranks, 2 stripes (4 MiB) per rank = 24 MiB cluster; extent crossing 3 stripe boundaries
        // and bounded by max_msg_bytes = 1 MiB.
        out.clear();
        let start = s + (s / 2); // stripe 1 (rank 1), offset 1 MiB
        let len = (3 * s) as usize; // spans stripes 1 (1 MiB), 2 (2 MiB), 3 (2 MiB), 4 (1 MiB)
        split_striped_extent(start, len, 6, 2 * s, (s / 2) as usize, &mut out).unwrap();
        assert_eq!(out.iter().map(|x| x.bytes).sum::<usize>(), len);
        assert_eq!(out.len(), 6);
        assert_eq!((out[0].rank, out[0].remote_offset, out[0].bytes), (1, s / 2, (s / 2) as usize));
        assert_eq!((out[1].rank, out[1].remote_offset, out[1].bytes), (2, 0, (s / 2) as usize));
        assert_eq!((out[2].rank, out[2].remote_offset, out[2].bytes), (2, s / 2, (s / 2) as usize));
        assert_eq!((out[3].rank, out[3].remote_offset, out[3].bytes), (3, 0, (s / 2) as usize));
        assert_eq!((out[4].rank, out[4].remote_offset, out[4].bytes), (3, s / 2, (s / 2) as usize));
        assert_eq!((out[5].rank, out[5].remote_offset, out[5].bytes), (4, 0, (s / 2) as usize));

        // Wrap-around to second stripe on rank 0 (stripe 6 -> rank 0, remote_offset = 2 MiB).
        let (rank, remote_offset, rem) = stripe_location(6 * s + 123, 6).unwrap();
        assert_eq!((rank, remote_offset, rem), (0, s + 123, s - 123));

        // Out-of-bounds fails closed and leaves caller output untouched.
        let prev = out.len();
        let err = split_striped_extent(12 * s - 64, 128, 6, 2 * s, 64 << 20, &mut out).unwrap_err();
        assert!(matches!(err, RemoteArenaContractError::ExtentOutOfBounds { .. }));
        assert_eq!(out.len(), prev);
        assert!(matches!(
            stripe_location(0, 0),
            Err(RemoteArenaContractError::InvalidRankCount { ranks: 0 })
        ));
    }

    #[test]
    fn hostcache_first_spark_admission_grants_both_when_both_fit() {
        let kv_quota = 32u64 << 30; // 32 GiB bounded HostCache auto cap
        for row_bytes in [
            ENGRAM_FP8_ROW_BYTES,
            ENGRAM_INT8ROW_ROW_BYTES,
            ENGRAM_FQ6_ROW_BYTES,
            ENGRAM_NVFP4_ROW_BYTES,
        ] {
            let map = EngramColumnMap::for_v41(row_bytes, 6).unwrap();
            let engram_acc = map.per_rank_accounting(4096).unwrap();
            // 40 GiB leftover per rank easily fits 5.334 GiB KV + 31.502 GiB FP8 (or 17.2 GiB NVFP4) Engram.
            let leftovers = [40u64 << 30; 6];
            let plan = plan_spark_remote_arenas(&leftovers, kv_quota, &map, 4096).unwrap();

            // KV reserved FIRST up to the bounded quota (floored to whole uniform stripe sets).
            let stripe_set = 6 * REMOTE_ARENA_STRIPE_BYTES as u64;
            let expected_kv_cluster = (kv_quota / stripe_set) * stripe_set;
            let kv_grant = plan.kv.per_rank_grant.expect("KV must be granted");
            assert_eq!(kv_grant.owner, RemoteArenaOwner::Kv);
            assert_eq!(kv_grant.bytes % REMOTE_ARENA_THP_BYTES, 0);
            assert!(plan.kv.granted_cluster_bytes <= kv_quota);
            assert_eq!(plan.kv.granted_cluster_bytes, expected_kv_cluster);
            assert_eq!(plan.kv.per_rank_accounting.other_bytes(), 0);
            assert_eq!(plan.kv.per_rank_accounting.kv_bytes, kv_grant.bytes as u64);
            assert_eq!(plan.kv.per_rank_accounting.engram_bytes, 0);
            assert!(plan.kv.per_rank_accounting.registration_bytes > 0);

            // Engram reserved SECOND from remaining Spark RAM.
            assert!(plan.engram_granted());
            assert!(plan.engram_unavailable_reason().is_none());
            let grants = plan.two_phase_grants();
            assert_eq!(grants.len(), 2);
            assert_eq!(grants[0].owner, RemoteArenaOwner::Kv);
            assert_eq!(grants[1].owner, RemoteArenaOwner::Engram);
            assert_eq!(grants[1].bytes, map.per_rank_arena_bytes());

            // Named accounting has zero other_bytes and exact conservation on every rank.
            let total = plan.total_per_rank_accounting;
            assert_eq!(total.other_bytes(), 0);
            assert_eq!(total.kv_bytes, kv_grant.bytes as u64);
            assert_eq!(total.engram_bytes, engram_acc.engram_bytes);
            assert_eq!(
                total.registration_bytes,
                plan.kv.per_rank_accounting.registration_bytes + engram_acc.registration_bytes
            );
            let names: Vec<&str> = total.named_entries().into_iter().map(|(n, _, _)| n).collect();
            assert_eq!(
                names,
                vec![
                    OWNER_REMOTE_ARENA_KV,
                    OWNER_REMOTE_ARENA_ENGRAM,
                    OWNER_REMOTE_ARENA_REGISTRATION,
                ]
            );
            for (rank, &rem) in plan.per_rank_remaining_bytes.iter().enumerate() {
                assert_eq!(rem + total.total_bytes(), leftovers[rank]);
            }
        }
    }

    #[test]
    fn hostcache_first_protects_kv_grant_when_remaining_ram_cannot_fit_engram() {
        let map = EngramColumnMap::for_v41(ENGRAM_FP8_ROW_BYTES, 6).unwrap();
        let engram_req = map.per_rank_accounting(4096).unwrap().total_bytes();
        let kv_quota = 32u64 << 30;
        // 34 GiB/rank fits FP8 Engram (~31.502 GiB) alone, yet after reserving KV (~5.334 GiB/rank)
        // only ~28.666 GiB/rank remains -> KV MUST keep its full grant and Engram MUST be Insufficient.
        let mut leftovers = [40u64 << 30; 6];
        leftovers[3] = 34u64 << 30;
        assert!(leftovers[3] > engram_req, "sanity: Engram would fit if KV were starved");

        let plan = plan_spark_remote_arenas(&leftovers, kv_quota, &map, 4096).unwrap();
        let stripe_set = 6 * REMOTE_ARENA_STRIPE_BYTES as u64;
        let expected_kv_cluster = (kv_quota / stripe_set) * stripe_set;
        let kv_grant = plan.kv.per_rank_grant.expect("KV must keep its full grant");
        assert!(plan.kv.granted_cluster_bytes <= kv_quota);
        assert_eq!(plan.kv.granted_cluster_bytes, expected_kv_cluster);
        assert_eq!(plan.two_phase_grants(), vec![kv_grant]);
        assert!(!plan.engram_granted());
        match plan.engram {
            SparkEngramPlan::Insufficient {
                rank,
                required_bytes,
                remaining_after_kv_bytes,
            } => {
                assert_eq!(rank, 3);
                assert_eq!(required_bytes, engram_req);
                assert_eq!(
                    remaining_after_kv_bytes + plan.kv.per_rank_accounting.total_bytes(),
                    leftovers[3]
                );
                assert!(remaining_after_kv_bytes < required_bytes);
            }
            SparkEngramPlan::Granted { .. } => panic!("Engram must not starve HostCache"),
        }
        let reason = plan.engram_unavailable_reason().unwrap();
        assert!(reason.contains("rank 3") && reason.contains("HostCache"), "{reason}");
        assert_eq!(plan.total_per_rank_accounting, plan.kv.per_rank_accounting);
        assert_eq!(plan.total_per_rank_accounting.other_bytes(), 0);
        assert_eq!(plan.total_per_rank_accounting.engram_bytes, 0);

        // Zero KV requested -> exact same tight Spark RAM grants Engram cleanly!
        let zero_kv = plan_spark_remote_arenas(&leftovers, 0, &map, 4096).unwrap();
        assert_eq!(zero_kv.kv.per_rank_grant, None);
        assert_eq!(zero_kv.kv.granted_cluster_bytes, 0);
        assert!(zero_kv.engram_granted());
        assert_eq!(zero_kv.two_phase_grants(), vec![map.per_rank_grant()]);
        assert_eq!(zero_kv.total_per_rank_accounting.kv_bytes, 0);
        assert_eq!(zero_kv.total_per_rank_accounting.engram_bytes, map.per_rank_arena_bytes() as u64);
        assert_eq!(zero_kv.total_per_rank_accounting.other_bytes(), 0);
    }

    #[test]
    fn hostcache_first_caps_kv_to_available_stripes_and_rejects_invalid_inputs() {
        let map = EngramColumnMap::for_v41(ENGRAM_NVFP4_ROW_BYTES, 6).unwrap();
        // Only 10 MiB leftover per rank with 32 GiB quota -> KV gets 4 stripes (8 MiB + 4 KiB reg;
        // 5 stripes = 10 MiB + 4 KiB reg > 10 MiB), Engram is Insufficient.
        let tight = [10u64 << 20; 6];
        let plan = plan_spark_remote_arenas(&tight, 32u64 << 30, &map, 4096).unwrap();
        let kv_grant = plan.kv.per_rank_grant.expect("4 stripes must fit in 10 MiB");
        assert_eq!(kv_grant.bytes, 8 << 20);
        assert_eq!(plan.kv.granted_cluster_bytes, 6 * (8u64 << 20));
        assert!(plan.kv.per_rank_accounting.total_bytes() <= tight[0]);
        assert!(!plan.engram_granted());
        assert_eq!(plan.total_per_rank_accounting.other_bytes(), 0);

        // Less than 1 stripe + registration -> KV grant is None (0 bytes).
        let tiny = [REMOTE_ARENA_THP_BYTES as u64; 6];
        let kv_only = plan_spark_kv_arena(&tiny, 32u64 << 30, 4096).unwrap();
        assert_eq!(kv_only.per_rank_grant, None);
        assert_eq!(kv_only.per_rank_remaining_bytes, tiny.to_vec());

        // Invalid inputs fail closed.
        assert!(matches!(
            plan_spark_kv_arena(&[], 1 << 30, 4096),
            Err(RemoteArenaContractError::InvalidRankCount { ranks: 0 })
        ));
        assert!(matches!(
            plan_spark_kv_arena(&tight, 1 << 30, 0),
            Err(RemoteArenaContractError::InvalidBasePageSize { page_bytes: 0 })
        ));
        assert!(matches!(
            plan_spark_remote_arenas(&[40u64 << 30; 4], 32u64 << 30, &map, 4096),
            Err(RemoteArenaContractError::InvalidColumnLayout { .. })
        ));
    }

    #[test]
    fn hostcache_kv_quota_floors_to_whole_uniform_stripe_sets_and_never_exceeds_quota() {
        let stripe = REMOTE_ARENA_STRIPE_BYTES as u64;
        let ranks = 6u64;
        let stripe_set = ranks * stripe; // 12 MiB across 6 ranks

        // 1. 32 GiB on 6 ranks: 16384 / 6 = 2730 whole stripes/rank (32 GiB - 8 MiB),
        //    NOT 2731 stripes/rank (32 GiB + 4 MiB).
        let quota_32g = 32u64 << 30;
        let spacious = [40u64 << 30; 6];
        let kv_32g = plan_spark_kv_arena(&spacious, quota_32g, 4096).unwrap();
        let grant = kv_32g.per_rank_grant.expect("32 GiB / 6 ranks grants 2730 stripes/rank");
        assert_eq!(grant.bytes as u64, 2730 * stripe);
        assert_eq!(kv_32g.granted_cluster_bytes, 2730 * stripe_set);
        assert_eq!(kv_32g.granted_cluster_bytes, quota_32g - 4 * stripe);
        assert!(kv_32g.granted_cluster_bytes <= quota_32g);

        // 2. Boundary where rounding up by +1 stripe/rank would have starved Engram, while
        //    exact flooring preserves enough remaining RAM for Engram to fit cleanly!
        let map = EngramColumnMap::for_v41(ENGRAM_FP8_ROW_BYTES, 6).unwrap();
        let engram_cost = map.per_rank_accounting(4096).unwrap().total_bytes();
        let exact_fit_leftover = kv_32g.per_rank_accounting.total_bytes() + engram_cost;
        let exact_plan =
            plan_spark_remote_arenas(&[exact_fit_leftover; 6], quota_32g, &map, 4096).unwrap();
        assert_eq!(exact_plan.kv.granted_cluster_bytes, 2730 * stripe_set);
        assert!(exact_plan.kv.granted_cluster_bytes <= quota_32g);
        assert!(
            exact_plan.engram_granted(),
            "floored KV quota must leave exact room for Engram without over-reserving"
        );
        assert_eq!(exact_plan.per_rank_remaining_bytes, vec![0u64; 6]);

        // 3. Quotas strictly smaller than one uniform stripe set (`< num_ranks * 2 MiB`) grant 0
        //    and leave 100% of Spark RAM available for Engram.
        for small_quota in [1u64, 4096, stripe / 2, stripe, stripe_set - 1] {
            let plan = plan_spark_remote_arenas(&[engram_cost; 6], small_quota, &map, 4096).unwrap();
            assert_eq!(plan.kv.per_rank_grant, None, "quota {small_quota} must grant 0");
            assert_eq!(plan.kv.granted_cluster_bytes, 0);
            assert!(plan.kv.granted_cluster_bytes <= small_quota);
            assert_eq!(plan.kv.per_rank_remaining_bytes, vec![engram_cost; 6]);
            assert!(
                plan.engram_granted(),
                "zero-stripe KV quota {small_quota} must leave full RAM for Engram"
            );
        }

        // 4. Exact one uniform stripe set (`num_ranks * 2 MiB`) grants exactly 1 stripe/rank.
        let one_set = plan_spark_kv_arena(&spacious, stripe_set, 4096).unwrap();
        assert_eq!(one_set.per_rank_grant.unwrap().bytes as u64, stripe);
        assert_eq!(one_set.granted_cluster_bytes, stripe_set);
        assert!(one_set.granted_cluster_bytes <= stripe_set);
    }

    #[test]
    fn supported_engram_row_bytes_accepts_all_family_widths_and_rejects_others() {
        for width in [100usize, 128, 144, 160, 194, 258, 264, 320] {
            assert!(is_supported_engram_row_bytes(width), "width {width} should be supported");
            assert!(SUPPORTED_ENGRAM_ROW_BYTES.contains(&width));
        }
        assert_eq!(SUPPORTED_ENGRAM_ROW_BYTES.len(), 8);
        for invalid in [0usize, 1, 64, 96, 99, 101, 127, 129, 143, 145, 159, 161, 193, 195, 256, 257, 259, 263, 265, 319, 321, 512] {
            assert!(!is_supported_engram_row_bytes(invalid), "width {invalid} must be rejected");
        }
    }

    #[test]
    fn spark_kv_tier_vault_plan_zero_slack_and_fail_closed() {
        // 1. DMABUF_AFFINE_OVERALLOC_BYTES strictly dominates dmabuf_overalloc_bytes for all sizes.
        assert_eq!(DMABUF_AFFINE_OVERALLOC_BYTES, REMOTE_ARENA_DMABUF_ALIGN * 2);
        for logical in [1usize, 17, 4095, 4096, 4097, 8191, 8192, 37_376, 1_000_000] {
            let exact = dmabuf_overalloc_bytes(logical, REMOTE_ARENA_DMABUF_ALIGN).unwrap();
            assert!(
                exact <= logical + DMABUF_AFFINE_OVERALLOC_BYTES,
                "logical={logical}: exact={exact} > affine={}",
                logical + DMABUF_AFFINE_OVERALLOC_BYTES
            );
        }

        // 2. Multi-component 4-rank Spark KV-tier vault plan (Hy4 2-GPU Heads shape):
        //    zero slack stripes, 2 MiB THP aligned, exact `other_bytes == 0`, respects target cap.
        let comps = [
            (78u32, KvBankPage { page_bytes: 37_376, records_per_page: 64, record_bytes: 584, format_version: 1, bms: None }),
            (21u32, KvBankPage { page_bytes: 8_448, records_per_page: 64, record_bytes: 132, format_version: 1, bms: None }),
            (78u32, KvBankPage { page_bytes: 37_376, records_per_page: 64, record_bytes: 584, format_version: 1, bms: None }),
            (21u32, KvBankPage { page_bytes: 8_448, records_per_page: 64, record_bytes: 132, format_version: 1, bms: None }),
        ];
        let leftovers = [20u64 << 30, 18u64 << 30, 22u64 << 30, 19u64 << 30];
        let uncapped = plan_spark_kv_tier_vaults(&leftovers, None, 4096, 64, &comps).unwrap();
        assert_eq!(uncapped.per_rank_arena_bytes % REMOTE_ARENA_THP_BYTES as u64, 0);
        assert_eq!(uncapped.cluster_arena_bytes, uncapped.per_rank_arena_bytes * 4);
        assert_eq!(uncapped.spark_plan.per_rank_accounting.other_bytes(), 0);
        assert_eq!(uncapped.spark_plan.per_rank_accounting.kv_bytes, uncapped.per_rank_arena_bytes);
        assert_eq!(
            uncapped.spark_plan.per_rank_accounting.registration_bytes,
            uncapped.per_rank_registration_bytes
        );
        assert!(uncapped.complete_native_units >= 1);
        assert_eq!(uncapped.complete_vault_tokens, uncapped.complete_native_units * 64);
        let cost = uncapped.spark_plan.per_rank_accounting.total_bytes();
        assert!(cost <= 18u64 << 30);
        for (i, &rem) in uncapped.spark_plan.per_rank_remaining_bytes.iter().enumerate() {
            assert_eq!(rem, leftovers[i] - cost);
        }

        // Capping to 256 native units (16,384 tokens) reserves strictly less Spark RAM!
        let capped = plan_spark_kv_tier_vaults(&leftovers, Some(256), 4096, 64, &comps).unwrap();
        assert_eq!(capped.complete_native_units, 256);
        assert_eq!(capped.complete_vault_tokens, 256 * 64);
        assert!(capped.per_rank_arena_bytes < uncapped.per_rank_arena_bytes);
        assert_eq!(capped.spark_plan.per_rank_accounting.other_bytes(), 0);

        // 3. Fail-closed rejections: 0 ranks, empty components, 0 page_rows, insufficient leftover.
        assert!(plan_spark_kv_tier_vaults(&[], None, 4096, 64, &comps).is_err());
        assert!(plan_spark_kv_tier_vaults(&leftovers, None, 4096, 64, &[]).is_err());
        assert!(plan_spark_kv_tier_vaults(&leftovers, None, 4096, 0, &comps).is_err());
        assert!(plan_spark_kv_tier_vaults(&[1u64 << 20; 4], None, 4096, 64, &comps).is_err());
        assert!(plan_spark_kv_tier_vaults(
            &leftovers,
            None,
            4096,
            64,
            &[(0, comps[0].1)],
        )
        .is_err());

        // Invalid `KvBankPage` geometry (e.g. mismatched page_bytes vs records_per_page * record_bytes)
        // must propagate `InvalidBankPage` rather than disguising itself as insufficient Spark RAM
        // (Review #5437 Nit #1).
        let bad_page = KvBankPage {
            page_bytes: 37_376 + 1,
            records_per_page: 64,
            record_bytes: 584,
            format_version: 1,
            bms: None,
        };
        let bad_err = plan_spark_kv_tier_vaults(&leftovers, None, 4096, 64, &[(78, bad_page)])
            .expect_err("invalid KvBankPage must propagate InvalidBankPage");
        assert!(
            matches!(bad_err, RemoteArenaContractError::InvalidBankPage { .. }),
            "expected InvalidBankPage, got {bad_err:?}"
        );
    }
}
