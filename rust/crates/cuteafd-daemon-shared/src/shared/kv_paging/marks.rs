//! Vaulted positional-mark side-payload storage for `#1521` mark-bearing KV tiering
//! (GLM-5.4 looped-window / BMS open-page marks, NemoChonk Rank-3 GDP / BMS open-page marks).
//!
//! Keeps vaulted positional marks strictly bounded inside the admitted host prefix budget
//! (`HOST_CACHE_BYTES`, `other_bytes == 0`), linked atomically to each vaulted snapshot ID:
//! - On eviction: copies GPU mark arena segments (`PrefixFamily::mark_segments`) into a
//!   generation-checked host slot strictly before `PrefixCache::evict_snapshot` returns the GPU
//!   `MarkSlot` to `MarkArena`.
//! - On drop / LRU eviction / tier failure / cancel / shutdown: releases the host mark slot
//!   cleanly (zero leak).
//! - On restore: uploads the exact mark payload into a temporary GPU staging `MarkSlot` and
//!   synchronizes before `PrefixFamily::restore_with(Some(&Mark::Slot(staging)), ...)` runs,
//!   failing closed (and quarantining unproven slots on `!quiescent` DMA failures) so a
//!   half-restored prefix is never published.

use super::vault::SlotPool;
use super::{KvPagingError, TierHealth};
use crate::shared::prefix::cuda_copy::CudaCopyEngine;
use crate::shared::prefix::HostCopyEngine;
use cuteafd_engine::prefix::PrefixCache;
use cuteafd_hostcache::copy::{CopyEngine, DeviceRange, Stream};
use cuteafd_hostcache::pool::{HostChunk, HostRange, PinnedMemory};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;
use std::sync::{Arc, Mutex};

/// Synthetic vault ID reported by [`KvPagingError::VaultFull`] when the host mark side-vault
/// reaches its `HOST_CACHE_BYTES` slot cap.
pub const MARK_VAULT_ID: u32 = u32::MAX;

/// Reference average vaulted snapshot length (tokens) used to scale positional mark side-vault
/// capacity proportionally to the actual KV vault size (`#1521`, manual review `#52431` #3,
/// OCR `#5561`):
/// - Under `KV_TIER=spark` with `HOST_CACHE_BYTES=auto`, avoids pinning the entire auto host
///   quota (up to 32 GiB) for positional marks while giving 2x more slot headroom than `4096`
///   for shorter conversations (still strictly bounded by `HOST_CACHE_BYTES` and the physical
///   `min_tokens` snapshot ceiling). Explicit `HOST_CACHE_BYTES=<bytes>` overrides this
///   reference-length cap under `KV_TIER=spark` up to the physical `min_tokens` ceiling.
/// - Under `KV_TIER=spark-ddr5` and `KV_TIER=host-ddr5`, scales mark capacity smoothly with the
///   real Spark + DDR5 KV capacity instead of capping vaulted conversations at `2 * max_entries`
///   (`40` by default).
pub const DEFAULT_MARK_SIZING_TOKENS: u64 = 2048;

/// Sizes the coordinator pinned-DDR5 positional mark side-vault budget under `KV_TIER=spark`
/// (where KV pages live exclusively on `#1519` Spark vaults and coordinator DDR5 stores ONLY
/// vaulted positional marks).
///
/// Guarantees:
/// - When `explicit_host_budget` is `false` (`HOST_CACHE_BYTES=auto`), scales proportionally to
///   `spark_vault_units` (`~1` mark per [`DEFAULT_MARK_SIZING_TOKENS`] of Spark KV capacity,
///   floored at `max(2 * cache_max_entries, 2)`). If workloads hold shorter conversations near
///   `min_tokens`, the vault can fill before Spark KV does and trigger early mark-vault LRU drops;
///   the resolved slot count and effective tokens-per-mark ratio are logged at startup.
/// - When `explicit_host_budget` is `true` (`HOST_CACHE_BYTES=<bytes>`), honors the operator's
///   explicit host budget with NO [`DEFAULT_MARK_SIZING_TOKENS`] cap, bounded only by
///   `host_quota_bytes` and the physical `min_tokens` ceiling.
/// - Never pins more mark slots than the physical upper bound of snapshots that could
///   simultaneously fit in `spark_vault_units` (`spark_vault_units / min_units_per_snapshot`).
/// - Strictly bounded within `host_quota_bytes` (`HOST_CACHE_BYTES`) and an exact multiple of
///   `mark_bytes` (`>= mark_bytes`).
/// - Fails closed with [`KvPagingError::InvalidConfig`] when `host_quota_bytes < mark_bytes` or
///   geometry inputs are zero.
pub fn size_spark_mark_budget(
    host_quota_bytes: u64,
    spark_vault_units: u64,
    native_unit_rows: u16,
    min_tokens: usize,
    mark_bytes: usize,
    cache_max_entries: usize,
    explicit_host_budget: bool,
) -> Result<u64, KvPagingError> {
    if mark_bytes == 0 || native_unit_rows == 0 || spark_vault_units == 0 {
        return Err(KvPagingError::InvalidConfig(
            "size_spark_mark_budget requires positive mark_bytes, native_unit_rows, and spark_vault_units".into(),
        ));
    }
    let mark_u64 = mark_bytes as u64;
    let max_quota_slots = host_quota_bytes / mark_u64;
    if max_quota_slots == 0 {
        return Err(KvPagingError::InvalidConfig(format!(
            "HOST_CACHE_BYTES ({host_quota_bytes} B) cannot hold even one positional mark ({mark_u64} B)"
        )));
    }
    let unit_rows = u64::from(native_unit_rows);
    let min_tok = (min_tokens as u64).max(unit_rows);
    let min_units_per_snap = min_tok.div_ceil(unit_rows).max(1);
    let hard_cap_slots = (spark_vault_units / min_units_per_snap).max(1);
    let target_slots = if explicit_host_budget {
        max_quota_slots.min(hard_cap_slots).max(1)
    } else {
        let expected_units_per_snap = DEFAULT_MARK_SIZING_TOKENS
            .max(min_tok)
            .div_ceil(unit_rows)
            .max(1);
        let scaled_slots = spark_vault_units / expected_units_per_snap;
        let floor_slots = (cache_max_entries as u64).saturating_mul(2).max(2);
        scaled_slots
            .max(floor_slots)
            .min(hard_cap_slots)
            .min(max_quota_slots)
            .max(1)
    };
    target_slots
        .checked_mul(mark_u64)
        .ok_or(KvPagingError::Overflow("spark_mark_budget_bytes"))
}

/// Computes the target number of vaulted positional mark slots to pass to
/// [`partition_host_budget_with_marks`] when coordinator `HOST_CACHE_BYTES` stores BOTH DDR5 KV
/// pages AND vaulted positional marks (`KV_TIER=host-ddr5` with `spark_vault_units == 0`, or
/// `KV_TIER=spark-ddr5` with `spark_vault_units > 0`).
///
/// Scales marks proportionally to the combined Spark + DDR5 KV capacity (1 mark per
/// [`DEFAULT_MARK_SIZING_TOKENS`] of KV) instead of the fixed `2 * cache_max_entries` (`40`) cap,
/// bounded by the physical maximum number of snapshots that can fit across both KV tiers.
pub fn desired_mark_slots_for_host_budget(
    host_quota_bytes: u64,
    spark_vault_units: u64,
    native_unit_rows: u16,
    min_tokens: usize,
    page_bytes: usize,
    mark_bytes: usize,
    cache_max_entries: usize,
) -> u64 {
    let floor_slots = (cache_max_entries as u64).saturating_mul(2).max(2);
    if page_bytes == 0 || mark_bytes == 0 || native_unit_rows == 0 {
        return floor_slots;
    }
    let page_u64 = page_bytes as u64;
    let mark_u64 = mark_bytes as u64;
    let unit_rows = u64::from(native_unit_rows);
    let min_tok = (min_tokens as u64).max(unit_rows);
    let min_units_per_snap = min_tok.div_ceil(unit_rows).max(1);
    let expected_units_per_snap = DEFAULT_MARK_SIZING_TOKENS
        .max(min_tok)
        .div_ceil(unit_rows)
        .max(1);

    let spark_hard_cap = if spark_vault_units > 0 {
        (spark_vault_units / min_units_per_snap).max(1)
    } else {
        0
    };
    let spark_scaled = spark_vault_units / expected_units_per_snap;

    // Reserve Spark mark bytes first (clamped to host_quota_bytes) before sizing DDR5 fallback
    // KV+mark pairs in the remaining host budget.
    let spark_mark_bytes = spark_scaled.saturating_mul(mark_u64);
    let remaining_for_ddr5 = host_quota_bytes.saturating_sub(spark_mark_bytes);
    let ddr5_expected_conv_bytes = expected_units_per_snap
        .saturating_mul(page_u64)
        .saturating_add(mark_u64)
        .max(1);
    let ddr5_scaled = remaining_for_ddr5 / ddr5_expected_conv_bytes;

    let ddr5_min_conv_bytes = min_units_per_snap
        .saturating_mul(page_u64)
        .saturating_add(mark_u64)
        .max(1);
    let ddr5_hard_cap = host_quota_bytes / ddr5_min_conv_bytes;
    let total_hard_cap = spark_hard_cap.saturating_add(ddr5_hard_cap).max(1);

    spark_scaled
        .saturating_add(ddr5_scaled)
        .max(floor_slots)
        .min(total_hard_cap)
        .max(1)
}

/// Opaque generation-checked handle to one vaulted positional-mark payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct MarkPayloadHandle {
    pub slot: u32,
    pub generation: u64,
    pub bytes: usize,
}

/// Live telemetry snapshot for vaulted positional-mark side-payloads.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MarkVaultStats {
    pub mark_bytes: usize,
    pub budget_bytes: u64,
    pub capacity_slots: u32,
    pub used_slots: u32,
    pub used_bytes: u64,
    pub quarantined_slots: u32,
    pub captures: u64,
    pub restores: u64,
    pub releases: u64,
    pub budget_rejections: u64,
}

/// Partitions a shared admitted host quota (`HOST_CACHE_BYTES`) into `(kv_vault_bytes,
/// mark_budget_bytes)` when BOTH Host DDR5 KV pages AND vaulted positional marks share the same
/// coordinator host allowance (`KV_TIER=host-ddr5` or `KV_TIER=spark-ddr5` on mark-bearing
/// families).
///
/// Guarantees:
/// - `kv_vault_bytes >= page_bytes` (fits at least 1 KV page)
/// - `mark_budget_bytes >= mark_bytes` and `mark_budget_bytes % mark_bytes == 0` (at least 1 whole mark)
/// - `kv_vault_bytes + mark_budget_bytes == quota_bytes` (strictly within `HOST_CACHE_BYTES`)
/// - Fails closed with [`KvPagingError::InvalidConfig`] if `quota_bytes < page_bytes + mark_bytes`.
pub fn partition_host_budget_with_marks(
    quota_bytes: u64,
    page_bytes: usize,
    mark_bytes: usize,
    desired_mark_slots: u64,
) -> Result<(u64, u64), KvPagingError> {
    if page_bytes == 0 || mark_bytes == 0 {
        return Err(KvPagingError::InvalidConfig(
            "partition_host_budget_with_marks requires positive page_bytes and mark_bytes".into(),
        ));
    }
    let page_u64 = page_bytes as u64;
    let mark_u64 = mark_bytes as u64;
    let min_needed = page_u64
        .checked_add(mark_u64)
        .ok_or(KvPagingError::Overflow("host_budget_min_needed"))?;
    if quota_bytes < min_needed {
        return Err(KvPagingError::InvalidConfig(format!(
            "HOST_CACHE_BYTES ({quota_bytes} B) cannot hold at least one KV page ({page_u64} B) plus one positional mark ({mark_u64} B; need at least {min_needed} B)"
        )));
    }
    let max_mark_budget = quota_bytes - page_u64;
    let quarter = quota_bytes / 4;
    let wanted = desired_mark_slots.max(1).saturating_mul(mark_u64);
    let capped = wanted.min(quarter.max(mark_u64)).min(max_mark_budget);
    let mark_slots = (capped / mark_u64).max(1);
    let mark_budget = mark_slots
        .checked_mul(mark_u64)
        .ok_or(KvPagingError::Overflow("mark_budget_bytes"))?;
    let kv_budget = quota_bytes
        .checked_sub(mark_budget)
        .ok_or(KvPagingError::Overflow("kv_budget_bytes"))?;
    if kv_budget < page_u64 {
        return Err(KvPagingError::InvalidConfig(format!(
            "HOST_CACHE_BYTES ({quota_bytes} B) leaves {kv_budget} B < page_bytes ({page_u64} B)"
        )));
    }
    Ok((kv_budget, mark_budget))
}

/// Object-safe side-payload vault storing vaulted positional marks (and any BMS open-page rows
/// carried inside those marks) strictly bounded inside host memory.
pub trait MarkSideVault<E: CopyEngine, M = ()> {
    fn mark_bytes(&self) -> usize;
    fn budget_bytes(&self) -> u64;
    fn capacity_slots(&self) -> u32;
    fn free_slots(&self) -> u32;
    fn health(&self) -> &TierHealth;
    fn stats(&self) -> MarkVaultStats;

    /// Captures all GPU device ranges in `segments` (totaling `self.mark_bytes()`) into a newly
    /// reserved host mark slot and drains the copy before returning.
    fn capture_mark(
        &mut self,
        cache: &mut PrefixCache<E, M>,
        segments: &[DeviceRange],
    ) -> Result<MarkPayloadHandle, KvPagingError>;

    /// Restores the vaulted mark payload at `handle` into GPU device `segments` and drains the
    /// copy before returning. Does NOT release `handle` (caller releases strictly after GPU
    /// `PrefixFamily::restore_with` succeeds or cleans up).
    fn restore_mark(
        &mut self,
        cache: &mut PrefixCache<E, M>,
        handle: MarkPayloadHandle,
        segments: &[DeviceRange],
    ) -> Result<(), KvPagingError>;

    /// Releases a previously captured mark handle back to the host slot pool.
    fn release_mark(&mut self, handle: MarkPayloadHandle) -> Result<(), KvPagingError>;

    /// Records any physical pinned/host allocations owned directly by this vault into startup
    /// memory reconciliation (`other_bytes == 0`).
    fn allocation_receipts(
        &self,
        _inventory: &mut crate::shared::memory::receipts::Inventory<'_>,
        _name: &str,
    ) -> anyhow::Result<()> {
        Ok(())
    }
}

fn validate_segments(segments: &[DeviceRange], expected_bytes: usize) -> Result<(), KvPagingError> {
    if segments.is_empty() {
        return Err(KvPagingError::Rejected(
            "positional mark segment list must be non-empty".into(),
        ));
    }
    let mut sum = 0usize;
    for seg in segments {
        if seg.bytes == 0 {
            return Err(KvPagingError::Rejected(
                "positional mark segment has zero byte length".into(),
            ));
        }
        sum = sum
            .checked_add(seg.bytes)
            .ok_or(KvPagingError::Overflow("mark_segments_sum"))?;
    }
    if sum != expected_bytes {
        return Err(KvPagingError::Rejected(format!(
            "positional mark segments total {sum} B != expected {expected_bytes} B"
        )));
    }
    Ok(())
}

/// Shared pinned-DDR5 mark side-vault core backed by [`CudaCopyEngine`] chunks.
pub(crate) struct CudaMarkSideVaultState {
    mark_bytes: usize,
    budget_bytes: u64,
    slots: SlotPool,
    chunks: Vec<HostChunk>,
    slots_per_chunk: usize,
    total_pinned_bytes: u64,
    health: TierHealth,
    quarantined_slots: u32,
    captures: u64,
    restores: u64,
    releases: u64,
    budget_rejections: u64,
}

impl CudaMarkSideVaultState {
    /// Preallocates pinned host chunks strictly within `budget_bytes` through `cuda` WITHOUT
    /// calling `cuda.chunks_reserved` yet (so callers combining KV + mark chunks on one
    /// `CudaCopyEngine` call `chunks_reserved` exactly once with the combined chunk count!).
    pub(crate) fn allocate_unreserved(
        cuda: &mut CudaCopyEngine<'_>,
        mark_bytes: usize,
        budget_bytes: u64,
    ) -> Result<Self, KvPagingError> {
        if mark_bytes == 0 {
            return Err(KvPagingError::InvalidConfig(
                "CudaMarkSideVault requires positive mark_bytes".into(),
            ));
        }
        let total_slots_u64 = budget_bytes / (mark_bytes as u64);
        if total_slots_u64 == 0 {
            return Err(KvPagingError::InvalidConfig(format!(
                "HOST_CACHE_BYTES mark budget ({budget_bytes} B) cannot hold even one positional mark ({mark_bytes} B)"
            )));
        }
        let total_slots = u32::try_from(total_slots_u64.min(u64::from(u32::MAX)))
            .map_err(|_| KvPagingError::Overflow("cuda_mark_vault_slots"))?;
        let total_slots_usize = total_slots as usize;
        let slots = SlotPool::new(total_slots)?;

        let chunk_cap = (256usize << 20).max(mark_bytes);
        let slots_per_chunk = (chunk_cap / mark_bytes).max(1);
        let mut chunks = Vec::new();
        let mut remaining = total_slots_usize;
        let mut total_pinned_bytes = 0u64;
        while remaining > 0 {
            let take = remaining.min(slots_per_chunk);
            let bytes = take
                .checked_mul(mark_bytes)
                .ok_or(KvPagingError::Overflow("cuda_mark_chunk_bytes"))?;
            match cuda.allocate_chunk(bytes) {
                Ok(chunk) => {
                    total_pinned_bytes = total_pinned_bytes
                        .checked_add(bytes as u64)
                        .ok_or(KvPagingError::Overflow("cuda_mark_total_pinned"))?;
                    chunks.push(chunk);
                    remaining -= take;
                }
                Err(err) => {
                    for chunk in chunks.drain(..) {
                        let _ = cuda.release_chunk(chunk);
                    }
                    return Err(KvPagingError::InvalidConfig(format!(
                        "failed to allocate pinned mark side-vault chunk ({bytes} B): {err:#}"
                    )));
                }
            }
        }
        Ok(Self {
            mark_bytes,
            budget_bytes,
            slots,
            chunks,
            slots_per_chunk,
            total_pinned_bytes,
            health: TierHealth::Active,
            quarantined_slots: 0,
            captures: 0,
            restores: 0,
            releases: 0,
            budget_rejections: 0,
        })
    }

    pub(crate) fn chunk_count(&self) -> usize {
        self.chunks.len()
    }

    pub(crate) fn release_chunks(&mut self, cuda: &mut CudaCopyEngine<'_>) {
        for chunk in self.chunks.drain(..) {
            let _ = cuda.release_chunk(chunk);
        }
    }

    fn slot_base(&self, slot: u32) -> Result<(u32, usize, usize), KvPagingError> {
        let slot_idx = slot as usize;
        let chunk_idx = slot_idx / self.slots_per_chunk;
        let in_chunk = slot_idx % self.slots_per_chunk;
        let chunk = self.chunks.get(chunk_idx).ok_or_else(|| {
            KvPagingError::Rejected(format!(
                "mark slot {slot} chunk index {chunk_idx} out of bounds"
            ))
        })?;
        let base_offset = in_chunk
            .checked_mul(self.mark_bytes)
            .ok_or(KvPagingError::Overflow("cuda_mark_slot_offset"))?;
        if base_offset
            .checked_add(self.mark_bytes)
            .is_none_or(|end| end > chunk.bytes)
        {
            return Err(KvPagingError::Rejected(format!(
                "mark slot {slot} exceeds pinned chunk {} B",
                chunk.bytes
            )));
        }
        Ok((chunk.id, base_offset, chunk.bytes))
    }

    fn stats(&self) -> MarkVaultStats {
        let used_slots = self.slots.capacity.saturating_sub(self.slots.free_len());
        MarkVaultStats {
            mark_bytes: self.mark_bytes,
            budget_bytes: self.budget_bytes,
            capacity_slots: self.slots.capacity,
            used_slots,
            used_bytes: u64::from(used_slots).saturating_mul(self.mark_bytes as u64),
            quarantined_slots: self.quarantined_slots,
            captures: self.captures,
            restores: self.restores,
            releases: self.releases,
            budget_rejections: self.budget_rejections,
        }
    }

    fn capture_with_cuda(
        &mut self,
        cuda: &mut CudaCopyEngine<'_>,
        segments: &[DeviceRange],
    ) -> Result<MarkPayloadHandle, KvPagingError> {
        if let TierHealth::Down { quiescent, reason } = &self.health {
            return Err(KvPagingError::TierDown {
                tier: super::BackingTier::HostDdr5,
                quiescent: *quiescent,
                reason: reason.clone(),
            });
        }
        validate_segments(segments, self.mark_bytes)?;
        cuda.check_registered(segments).map_err(|e| {
            KvPagingError::Rejected(format!("unregistered positional mark range: {e:#}"))
        })?;
        if self.slots.free_len() == 0 {
            self.budget_rejections = self.budget_rejections.saturating_add(1);
            return Err(KvPagingError::VaultFull {
                vault_id: MARK_VAULT_ID,
            });
        }
        let (slot, generation) = self.slots.reserve(MARK_VAULT_ID)?;
        let (chunk_id, base_offset, _chunk_bytes) = match self.slot_base(slot) {
            Ok(v) => v,
            Err(err) => {
                let _ = self.slots.release(MARK_VAULT_ID, slot, generation);
                return Err(err);
            }
        };

        let mut copies = Vec::with_capacity(segments.len());
        let mut cursor = base_offset;
        for &seg in segments {
            copies.push((
                seg,
                HostRange {
                    chunk: chunk_id,
                    offset: cursor,
                    bytes: seg.bytes,
                },
            ));
            cursor += seg.bytes;
        }
        let copy_res = cuda
            .d2h_many(Stream::Store, &copies)
            .and_then(|()| cuda.synchronize(Stream::Store));
        if let Err(err) = copy_res {
            let barrier_ok = cuda.release_barrier(Stream::Store).is_ok();
            let reason = format!("CUDA positional mark D2H capture failed: {err:#}");
            if barrier_ok {
                let _ = self.slots.release(MARK_VAULT_ID, slot, generation);
                return Err(KvPagingError::Transport {
                    quiescent: true,
                    reason,
                });
            }
            self.quarantined_slots = self.quarantined_slots.saturating_add(1);
            self.health = TierHealth::Down {
                quiescent: false,
                reason: reason.clone(),
            };
            return Err(KvPagingError::Transport {
                quiescent: false,
                reason,
            });
        }
        self.captures = self.captures.saturating_add(1);
        Ok(MarkPayloadHandle {
            slot,
            generation,
            bytes: self.mark_bytes,
        })
    }

    fn restore_with_cuda(
        &mut self,
        cuda: &mut CudaCopyEngine<'_>,
        handle: MarkPayloadHandle,
        segments: &[DeviceRange],
    ) -> Result<(), KvPagingError> {
        if let TierHealth::Down { quiescent, reason } = &self.health {
            return Err(KvPagingError::TierDown {
                tier: super::BackingTier::HostDdr5,
                quiescent: *quiescent,
                reason: reason.clone(),
            });
        }
        if handle.bytes != self.mark_bytes {
            return Err(KvPagingError::Rejected(format!(
                "mark handle bytes ({}) != vault mark_bytes ({})",
                handle.bytes, self.mark_bytes
            )));
        }
        self.slots
            .validate_reserved(MARK_VAULT_ID, handle.slot, handle.generation)?;
        validate_segments(segments, self.mark_bytes)?;
        cuda.check_registered(segments).map_err(|e| {
            KvPagingError::Rejected(format!("unregistered positional mark restore range: {e:#}"))
        })?;
        let (chunk_id, base_offset, _chunk_bytes) = self.slot_base(handle.slot)?;
        let mut copies = Vec::with_capacity(segments.len());
        let mut cursor = base_offset;
        for &seg in segments {
            copies.push((
                HostRange {
                    chunk: chunk_id,
                    offset: cursor,
                    bytes: seg.bytes,
                },
                seg,
            ));
            cursor += seg.bytes;
        }
        let copy_res = cuda
            .h2d_many(Stream::Restore, &copies)
            .and_then(|()| cuda.synchronize(Stream::Restore));
        if let Err(err) = copy_res {
            let barrier_ok = cuda.release_barrier(Stream::Restore).is_ok();
            let reason = format!("CUDA positional mark H2D restore failed: {err:#}");
            if !barrier_ok {
                self.quarantined_slots = self.quarantined_slots.saturating_add(1);
                self.health = TierHealth::Down {
                    quiescent: false,
                    reason: reason.clone(),
                };
            }
            return Err(KvPagingError::Transport {
                quiescent: barrier_ok,
                reason,
            });
        }
        self.restores = self.restores.saturating_add(1);
        Ok(())
    }

    fn release_slot(&mut self, handle: MarkPayloadHandle) -> Result<(), KvPagingError> {
        self.slots
            .release(MARK_VAULT_ID, handle.slot, handle.generation)?;
        self.releases = self.releases.saturating_add(1);
        Ok(())
    }
}

/// Pinned-DDR5 [`MarkSideVault`] borrowing the sole [`CudaCopyEngine`] inside `PrefixCache`
/// (used under `KV_TIER=host-ddr5`, sharing `HOST_CACHE_BYTES` with `CudaPrefixHostVault` and
/// adding zero extra CUDA streams).
pub struct SharedCudaMarkSideVault {
    state: CudaMarkSideVaultState,
}

impl SharedCudaMarkSideVault {
    pub(crate) fn new_unreserved(
        cuda: &mut CudaCopyEngine<'_>,
        mark_bytes: usize,
        budget_bytes: u64,
    ) -> Result<Self, KvPagingError> {
        Ok(Self {
            state: CudaMarkSideVaultState::allocate_unreserved(cuda, mark_bytes, budget_bytes)?,
        })
    }

    pub fn chunk_count(&self) -> usize {
        self.state.chunk_count()
    }

    pub fn total_pinned_bytes(&self) -> u64 {
        self.state.total_pinned_bytes
    }

    pub(crate) fn release_chunks_on(&mut self, cuda: &mut CudaCopyEngine<'_>) {
        self.state.release_chunks(cuda);
    }
}

impl<'a, M: Clone + Default> MarkSideVault<HostCopyEngine<'a>, M> for SharedCudaMarkSideVault {
    fn mark_bytes(&self) -> usize {
        self.state.mark_bytes
    }

    fn budget_bytes(&self) -> u64 {
        self.state.budget_bytes
    }

    fn capacity_slots(&self) -> u32 {
        self.state.slots.capacity
    }

    fn free_slots(&self) -> u32 {
        self.state.slots.free_len()
    }

    fn health(&self) -> &TierHealth {
        &self.state.health
    }

    fn stats(&self) -> MarkVaultStats {
        self.state.stats()
    }

    fn capture_mark(
        &mut self,
        cache: &mut PrefixCache<HostCopyEngine<'a>, M>,
        segments: &[DeviceRange],
    ) -> Result<MarkPayloadHandle, KvPagingError> {
        let cuda = cache
            .host_engine_mut()
            .and_then(HostCopyEngine::as_cuda_mut)
            .ok_or_else(|| {
                KvPagingError::InvalidConfig(
                    "PrefixCache does not own a CudaCopyEngine for HostDdr5 positional marks"
                        .into(),
                )
            })?;
        self.state.capture_with_cuda(cuda, segments)
    }

    fn restore_mark(
        &mut self,
        cache: &mut PrefixCache<HostCopyEngine<'a>, M>,
        handle: MarkPayloadHandle,
        segments: &[DeviceRange],
    ) -> Result<(), KvPagingError> {
        let cuda = cache
            .host_engine_mut()
            .and_then(HostCopyEngine::as_cuda_mut)
            .ok_or_else(|| {
                KvPagingError::InvalidConfig(
                    "PrefixCache does not own a CudaCopyEngine for HostDdr5 positional marks"
                        .into(),
                )
            })?;
        self.state.restore_with_cuda(cuda, handle, segments)
    }

    fn release_mark(&mut self, handle: MarkPayloadHandle) -> Result<(), KvPagingError> {
        self.state.release_slot(handle)
    }
}

/// Self-contained pinned-DDR5 [`MarkSideVault`] owning its own [`CudaCopyEngine`] (used under
/// `KV_TIER=spark` on mark-bearing families where KV pages live strictly on Spark `#1519` vaults
/// while positional marks live in coordinator DDR5 strictly within `HOST_CACHE_BYTES`).
pub struct OwnedCudaMarkSideVault<'a> {
    cuda: CudaCopyEngine<'a>,
    state: CudaMarkSideVaultState,
}

impl<'a> OwnedCudaMarkSideVault<'a> {
    pub fn new(
        mut cuda: CudaCopyEngine<'a>,
        mark_bytes: usize,
        budget_bytes: u64,
    ) -> Result<Self, KvPagingError> {
        let mut state =
            CudaMarkSideVaultState::allocate_unreserved(&mut cuda, mark_bytes, budget_bytes)?;
        if let Err(err) = cuda.chunks_reserved(state.chunk_count()) {
            state.release_chunks(&mut cuda);
            return Err(KvPagingError::InvalidConfig(format!(
                "failed to publish pinned mark side-vault mapping cost: {err:#}"
            )));
        }
        Ok(Self { cuda, state })
    }

    pub fn total_pinned_bytes(&self) -> u64 {
        self.state.total_pinned_bytes
    }

    pub fn chunk_count(&self) -> usize {
        self.state.chunk_count()
    }
}

impl Drop for OwnedCudaMarkSideVault<'_> {
    fn drop(&mut self) {
        let _ = self.cuda.synchronize(Stream::Store);
        let _ = self.cuda.synchronize(Stream::Restore);
        self.state.release_chunks(&mut self.cuda);
    }
}

impl<E: CopyEngine, M> MarkSideVault<E, M> for OwnedCudaMarkSideVault<'_> {
    fn mark_bytes(&self) -> usize {
        self.state.mark_bytes
    }

    fn budget_bytes(&self) -> u64 {
        self.state.budget_bytes
    }

    fn capacity_slots(&self) -> u32 {
        self.state.slots.capacity
    }

    fn free_slots(&self) -> u32 {
        self.state.slots.free_len()
    }

    fn health(&self) -> &TierHealth {
        &self.state.health
    }

    fn stats(&self) -> MarkVaultStats {
        self.state.stats()
    }

    fn capture_mark(
        &mut self,
        _cache: &mut PrefixCache<E, M>,
        segments: &[DeviceRange],
    ) -> Result<MarkPayloadHandle, KvPagingError> {
        self.state.capture_with_cuda(&mut self.cuda, segments)
    }

    fn restore_mark(
        &mut self,
        _cache: &mut PrefixCache<E, M>,
        handle: MarkPayloadHandle,
        segments: &[DeviceRange],
    ) -> Result<(), KvPagingError> {
        self.state
            .restore_with_cuda(&mut self.cuda, handle, segments)
    }

    fn release_mark(&mut self, handle: MarkPayloadHandle) -> Result<(), KvPagingError> {
        self.state.release_slot(handle)
    }

    fn allocation_receipts(
        &self,
        inventory: &mut crate::shared::memory::receipts::Inventory<'_>,
        name: &str,
    ) -> anyhow::Result<()> {
        self.cuda.allocation_receipts(inventory, name)
    }
}

/// Pinned-DDR5 [`MarkSideVault`] sharing one `Rc<RefCell<CudaCopyEngine<'a>>>` with
/// `RcCudaPrefixHostVault` (used under `KV_TIER=spark-ddr5` on mark-bearing families so both DDR5
/// fallback KV pages and positional marks share ONE `CudaCopyEngine`, ONE stream pair per GPU,
/// ONE `chunks_reserved` call, and ONE `allocation_receipts` accounting pass — `other_bytes == 0`).
pub(crate) struct RcCudaMarkSideVault<'a> {
    cuda: Rc<RefCell<CudaCopyEngine<'a>>>,
    state: CudaMarkSideVaultState,
}

impl<'a> RcCudaMarkSideVault<'a> {
    pub(crate) fn new_unreserved(
        cuda: Rc<RefCell<CudaCopyEngine<'a>>>,
        mark_bytes: usize,
        budget_bytes: u64,
    ) -> Result<Self, KvPagingError> {
        let state = CudaMarkSideVaultState::allocate_unreserved(
            &mut cuda.borrow_mut(),
            mark_bytes,
            budget_bytes,
        )?;
        Ok(Self { cuda, state })
    }

    pub(crate) fn chunk_count(&self) -> usize {
        self.state.chunk_count()
    }

    pub(crate) fn total_pinned_bytes(&self) -> u64 {
        self.state.total_pinned_bytes
    }
}

impl Drop for RcCudaMarkSideVault<'_> {
    fn drop(&mut self) {
        let mut cuda = self.cuda.borrow_mut();
        let _ = cuda.synchronize(Stream::Store);
        let _ = cuda.synchronize(Stream::Restore);
        self.state.release_chunks(&mut cuda);
    }
}

impl<E: CopyEngine, M> MarkSideVault<E, M> for RcCudaMarkSideVault<'_> {
    fn mark_bytes(&self) -> usize {
        self.state.mark_bytes
    }

    fn budget_bytes(&self) -> u64 {
        self.state.budget_bytes
    }

    fn capacity_slots(&self) -> u32 {
        self.state.slots.capacity
    }

    fn free_slots(&self) -> u32 {
        self.state.slots.free_len()
    }

    fn health(&self) -> &TierHealth {
        &self.state.health
    }

    fn stats(&self) -> MarkVaultStats {
        self.state.stats()
    }

    fn capture_mark(
        &mut self,
        _cache: &mut PrefixCache<E, M>,
        segments: &[DeviceRange],
    ) -> Result<MarkPayloadHandle, KvPagingError> {
        self.state
            .capture_with_cuda(&mut self.cuda.borrow_mut(), segments)
    }

    fn restore_mark(
        &mut self,
        _cache: &mut PrefixCache<E, M>,
        handle: MarkPayloadHandle,
        segments: &[DeviceRange],
    ) -> Result<(), KvPagingError> {
        self.state
            .restore_with_cuda(&mut self.cuda.borrow_mut(), handle, segments)
    }

    fn release_mark(&mut self, handle: MarkPayloadHandle) -> Result<(), KvPagingError> {
        self.state.release_slot(handle)
    }
    // `allocation_receipts` intentionally omitted: the companion `RcCudaPrefixHostVault` owns
    // reporting the single shared `CudaCopyEngine` so pinned chunks are never double-counted.
}

/// Fault injection mode for deterministic CPU tests of [`InMemoryMarkSideVault`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MarkVaultFault {
    FailNextCapture { quiescent: bool, reason: String },
    FailNextRestore { quiescent: bool, reason: String },
}

/// Pure-CPU in-memory [`MarkSideVault`] operating against a simulated GPU byte address space
/// (`read_device` / `write_device` closures), exercising the exact `SlotPool` generation hygiene,
/// `HOST_CACHE_BYTES` slot cap, byte-for-byte segment packing/unpacking, and fail-closed
/// quiescent/non-quiescent fault semantics without requiring a live GPU.
pub struct InMemoryMarkSideVault {
    mark_bytes: usize,
    budget_bytes: u64,
    slots: SlotPool,
    storage: BTreeMap<(u32, u64), Vec<u8>>,
    read_device: Box<dyn Fn(DeviceRange) -> Result<Vec<u8>, KvPagingError> + Send>,
    write_device: Box<dyn Fn(DeviceRange, &[u8]) -> Result<(), KvPagingError> + Send>,
    fault: Arc<Mutex<Option<MarkVaultFault>>>,
    health: TierHealth,
    quarantined_slots: u32,
    captures: u64,
    restores: u64,
    releases: u64,
    budget_rejections: u64,
}

impl InMemoryMarkSideVault {
    pub fn new(
        mark_bytes: usize,
        budget_bytes: u64,
        read_device: impl Fn(DeviceRange) -> Result<Vec<u8>, KvPagingError> + Send + 'static,
        write_device: impl Fn(DeviceRange, &[u8]) -> Result<(), KvPagingError> + Send + 'static,
    ) -> Result<Self, KvPagingError> {
        if mark_bytes == 0 {
            return Err(KvPagingError::InvalidConfig(
                "InMemoryMarkSideVault requires positive mark_bytes".into(),
            ));
        }
        let slots_u64 = budget_bytes / (mark_bytes as u64);
        if slots_u64 == 0 {
            return Err(KvPagingError::InvalidConfig(format!(
                "mark budget ({budget_bytes} B) cannot hold even one {mark_bytes} B mark"
            )));
        }
        let capacity = u32::try_from(slots_u64.min(u64::from(u32::MAX)))
            .map_err(|_| KvPagingError::Overflow("in_memory_mark_vault_slots"))?;
        Ok(Self {
            mark_bytes,
            budget_bytes,
            slots: SlotPool::new(capacity)?,
            storage: BTreeMap::new(),
            read_device: Box::new(read_device),
            write_device: Box::new(write_device),
            fault: Arc::new(Mutex::new(None)),
            health: TierHealth::Active,
            quarantined_slots: 0,
            captures: 0,
            restores: 0,
            releases: 0,
            budget_rejections: 0,
        })
    }

    pub fn fault_handle(&self) -> Arc<Mutex<Option<MarkVaultFault>>> {
        Arc::clone(&self.fault)
    }

    pub fn with_fault_handle(mut self, fault: Arc<Mutex<Option<MarkVaultFault>>>) -> Self {
        self.fault = fault;
        self
    }

    pub fn stored_payload_count(&self) -> usize {
        self.storage.len()
    }
}

impl<E: CopyEngine, M> MarkSideVault<E, M> for InMemoryMarkSideVault {
    fn mark_bytes(&self) -> usize {
        self.mark_bytes
    }

    fn budget_bytes(&self) -> u64 {
        self.budget_bytes
    }

    fn capacity_slots(&self) -> u32 {
        self.slots.capacity
    }

    fn free_slots(&self) -> u32 {
        self.slots.free_len()
    }

    fn health(&self) -> &TierHealth {
        &self.health
    }

    fn stats(&self) -> MarkVaultStats {
        let used_slots = self.slots.capacity.saturating_sub(self.slots.free_len());
        MarkVaultStats {
            mark_bytes: self.mark_bytes,
            budget_bytes: self.budget_bytes,
            capacity_slots: self.slots.capacity,
            used_slots,
            used_bytes: u64::from(used_slots).saturating_mul(self.mark_bytes as u64),
            quarantined_slots: self.quarantined_slots,
            captures: self.captures,
            restores: self.restores,
            releases: self.releases,
            budget_rejections: self.budget_rejections,
        }
    }

    fn capture_mark(
        &mut self,
        _cache: &mut PrefixCache<E, M>,
        segments: &[DeviceRange],
    ) -> Result<MarkPayloadHandle, KvPagingError> {
        if let TierHealth::Down { quiescent, reason } = &self.health {
            return Err(KvPagingError::TierDown {
                tier: super::BackingTier::HostDdr5,
                quiescent: *quiescent,
                reason: reason.clone(),
            });
        }
        validate_segments(segments, self.mark_bytes)?;
        if self.slots.free_len() == 0 {
            self.budget_rejections = self.budget_rejections.saturating_add(1);
            return Err(KvPagingError::VaultFull {
                vault_id: MARK_VAULT_ID,
            });
        }
        let (slot, generation) = self.slots.reserve(MARK_VAULT_ID)?;
        if let Some(MarkVaultFault::FailNextCapture { quiescent, reason }) = {
            let mut guard = self.fault.lock().unwrap_or_else(|e| e.into_inner());
            if matches!(guard.as_ref(), Some(MarkVaultFault::FailNextCapture { .. })) {
                guard.take()
            } else {
                None
            }
        } {
            if quiescent {
                let _ = self.slots.release(MARK_VAULT_ID, slot, generation);
            } else {
                self.quarantined_slots = self.quarantined_slots.saturating_add(1);
                self.health = TierHealth::Down {
                    quiescent: false,
                    reason: reason.clone(),
                };
            }
            return Err(KvPagingError::Transport { quiescent, reason });
        }

        let mut payload = Vec::with_capacity(self.mark_bytes);
        for &seg in segments {
            match (self.read_device)(seg) {
                Ok(bytes) if bytes.len() == seg.bytes => payload.extend_from_slice(&bytes),
                Ok(bytes) => {
                    let _ = self.slots.release(MARK_VAULT_ID, slot, generation);
                    return Err(KvPagingError::Rejected(format!(
                        "read_device returned {} B != expected {} B",
                        bytes.len(),
                        seg.bytes
                    )));
                }
                Err(err) => {
                    let _ = self.slots.release(MARK_VAULT_ID, slot, generation);
                    return Err(err);
                }
            }
        }
        self.storage.insert((slot, generation), payload);
        self.captures = self.captures.saturating_add(1);
        Ok(MarkPayloadHandle {
            slot,
            generation,
            bytes: self.mark_bytes,
        })
    }

    fn restore_mark(
        &mut self,
        _cache: &mut PrefixCache<E, M>,
        handle: MarkPayloadHandle,
        segments: &[DeviceRange],
    ) -> Result<(), KvPagingError> {
        if let TierHealth::Down { quiescent, reason } = &self.health {
            return Err(KvPagingError::TierDown {
                tier: super::BackingTier::HostDdr5,
                quiescent: *quiescent,
                reason: reason.clone(),
            });
        }
        if handle.bytes != self.mark_bytes {
            return Err(KvPagingError::Rejected(format!(
                "mark handle bytes ({}) != vault mark_bytes ({})",
                handle.bytes, self.mark_bytes
            )));
        }
        self.slots
            .validate_reserved(MARK_VAULT_ID, handle.slot, handle.generation)?;
        validate_segments(segments, self.mark_bytes)?;

        if let Some(MarkVaultFault::FailNextRestore { quiescent, reason }) = {
            let mut guard = self.fault.lock().unwrap_or_else(|e| e.into_inner());
            if matches!(guard.as_ref(), Some(MarkVaultFault::FailNextRestore { .. })) {
                guard.take()
            } else {
                None
            }
        } {
            if !quiescent {
                self.quarantined_slots = self.quarantined_slots.saturating_add(1);
                self.health = TierHealth::Down {
                    quiescent: false,
                    reason: reason.clone(),
                };
            }
            return Err(KvPagingError::Transport { quiescent, reason });
        }

        let payload = self
            .storage
            .get(&(handle.slot, handle.generation))
            .ok_or_else(|| {
                KvPagingError::Rejected(format!(
                    "missing mark payload for slot {} generation {}",
                    handle.slot, handle.generation
                ))
            })?;
        let mut cursor = 0usize;
        for &seg in segments {
            let slice = &payload[cursor..cursor + seg.bytes];
            (self.write_device)(seg, slice)?;
            cursor += seg.bytes;
        }
        self.restores = self.restores.saturating_add(1);
        Ok(())
    }

    fn release_mark(&mut self, handle: MarkPayloadHandle) -> Result<(), KvPagingError> {
        self.slots
            .release(MARK_VAULT_ID, handle.slot, handle.generation)?;
        self.storage.remove(&(handle.slot, handle.generation));
        self.releases = self.releases.saturating_add(1);
        Ok(())
    }
}

#[cfg(test)]
mod mark_budget_sizing_tests {
    use super::*;

    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;

    #[test]
    fn spark_mark_budget_scales_with_spark_vault_and_honors_explicit_host_cache_bytes() {
        // GLM-5.4 1x4: 240 GiB Spark vault (~70,000 64-tok units), 3 MiB mark, HOST_CACHE_BYTES=auto (32 GiB).
        let mark_bytes = (3 * MIB) as usize;
        let budget_4spark_auto =
            size_spark_mark_budget(32 * GIB, 70_000, 64, 512, mark_bytes, 20, false).unwrap();
        let expected_4spark_auto_slots = 70_000 / 32; // 2,187 (~1 mark / 2048 tok)
        assert_eq!(budget_4spark_auto, expected_4spark_auto_slots * mark_bytes as u64);
        assert!(
            budget_4spark_auto < 7 * GIB,
            "KV_TIER=spark auto must NOT pin 32 GiB for marks (got {} MiB)",
            budget_4spark_auto / MIB
        );

        // Explicit HOST_CACHE_BYTES=8 GiB overrides the auto 2048-tok cap (no premature cap!).
        let explicit_8g =
            size_spark_mark_budget(8 * GIB, 70_000, 64, 512, mark_bytes, 20, true).unwrap();
        let expected_8g_slots = (8 * GIB) / mark_bytes as u64; // 2,730 (> 2,187 auto cap)
        assert_eq!(explicit_8g, expected_8g_slots * mark_bytes as u64);
        assert!(explicit_8g > budget_4spark_auto);

        // Explicit HOST_CACHE_BYTES=32 GiB honors full explicit budget up to physical min_tokens=512 ceiling.
        let explicit_32g =
            size_spark_mark_budget(32 * GIB, 70_000, 64, 512, mark_bytes, 20, true).unwrap();
        let hard_cap_slots = 70_000 / (512 / 64); // 8,750
        assert_eq!(explicit_32g, hard_cap_slots * mark_bytes as u64);
        assert!(explicit_32g <= 32 * GIB);

        // GLM-5.4 1x1: 60 GiB Spark vault (~17,500 units), 32 GiB auto host budget -> ~1.6 GiB (not 32 GiB).
        let budget_1spark_auto =
            size_spark_mark_budget(32 * GIB, 17_500, 64, 512, mark_bytes, 20, false).unwrap();
        assert_eq!(budget_1spark_auto, (17_500 / 32) * mark_bytes as u64);
        assert!(budget_1spark_auto < 2 * GIB);

        // Explicit tight HOST_CACHE_BYTES=512 MiB strictly clamps mark budget <= 512 MiB.
        let tight_auto =
            size_spark_mark_budget(512 * MIB, 70_000, 64, 512, mark_bytes, 20, false).unwrap();
        let tight_explicit =
            size_spark_mark_budget(512 * MIB, 70_000, 64, 512, mark_bytes, 20, true).unwrap();
        assert_eq!(tight_auto, (512 / 3) * mark_bytes as u64);
        assert_eq!(tight_explicit, (512 / 3) * mark_bytes as u64);
        assert!(tight_explicit <= 512 * MIB);

        // Small CPU test vault (4 units, min_tokens=64) never pins more slots than physical ceiling (4).
        assert_eq!(
            size_spark_mark_budget(64 * MIB, 4, 64, 64, 4096, 20, false).unwrap(),
            4 * 4096
        );
        assert_eq!(
            size_spark_mark_budget(64 * MIB, 4, 64, 64, 4096, 20, true).unwrap(),
            4 * 4096
        );

        // Fail closed when host_quota_bytes < mark_bytes or invalid geometry.
        assert!(size_spark_mark_budget(mark_bytes as u64 - 1, 70_000, 64, 512, mark_bytes, 20, false).is_err());
        assert!(size_spark_mark_budget(mark_bytes as u64 - 1, 70_000, 64, 512, mark_bytes, 20, true).is_err());
        assert!(size_spark_mark_budget(32 * GIB, 0, 64, 512, mark_bytes, 20, false).is_err());
        assert!(size_spark_mark_budget(32 * GIB, 70_000, 0, 512, mark_bytes, 20, false).is_err());
        assert!(size_spark_mark_budget(32 * GIB, 70_000, 64, 512, 0, 20, true).is_err());
    }

    #[test]
    fn host_ddr5_and_spark_ddr5_mark_budgets_scale_past_40_entry_cap_and_preserve_kv_share() {
        let page_bytes = (3532 * 1024) as usize; // ~3.45 MiB (GLM-5.4 FP8 64-tok unit)
        let mark_bytes = (3 * MIB) as usize;

        // 1. KV_TIER=host-ddr5 with 32 GiB HOST_CACHE_BYTES -> scales well beyond old 40 cap!
        let ddr5_desired =
            desired_mark_slots_for_host_budget(32 * GIB, 0, 64, 512, page_bytes, mark_bytes, 20);
        assert!(
            ddr5_desired > 120,
            "32 GiB host-ddr5 must allow > 120 vaulted conversations (got {ddr5_desired})"
        );
        let (kv_q, mark_q) =
            partition_host_budget_with_marks(32 * GIB, page_bytes, mark_bytes, ddr5_desired)
                .unwrap();
        assert_eq!(kv_q + mark_q, 32 * GIB);
        assert_eq!(mark_q / mark_bytes as u64, ddr5_desired);
        assert!(kv_q >= 30 * GIB, "KV pages must retain >= 93% of 32 GiB host-ddr5");

        // 2. KV_TIER=spark-ddr5 with 240 GiB Spark (70,000 units) + 32 GiB DDR5 -> scales to > 1,000!
        let spark_ddr5_desired = desired_mark_slots_for_host_budget(
            32 * GIB,
            70_000,
            64,
            512,
            page_bytes,
            mark_bytes,
            20,
        );
        assert!(
            spark_ddr5_desired > 1_100,
            "spark-ddr5 with 240 GiB Spark + 32 GiB DDR5 must allow > 1,100 vaulted conversations (got {spark_ddr5_desired})"
        );
        let (fb_kv_q, fb_mark_q) =
            partition_host_budget_with_marks(32 * GIB, page_bytes, mark_bytes, spark_ddr5_desired)
                .unwrap();
        assert_eq!(fb_kv_q + fb_mark_q, 32 * GIB);
        assert_eq!(fb_mark_q / mark_bytes as u64, spark_ddr5_desired);
        assert!(fb_kv_q >= 24 * GIB, "DDR5 fallback must keep >= 75% for KV pages");

        // 3. KV_TIER=spark-ddr5 with tight 1 GiB DDR5 + huge Spark vault still reserves 75% for DDR5 KV.
        let tight_desired = desired_mark_slots_for_host_budget(
            GIB, 70_000, 64, 512, page_bytes, mark_bytes, 20,
        );
        let (tight_kv, tight_mark) =
            partition_host_budget_with_marks(GIB, page_bytes, mark_bytes, tight_desired).unwrap();
        assert_eq!(tight_kv + tight_mark, GIB);
        assert!(tight_kv >= 768 * MIB);
        assert!(tight_mark / mark_bytes as u64 >= 80, "still > 2x old 40 cap even at 1 GiB");

        // 4. LFM3-like smaller pages (512 KiB page, 2 MiB mark, 32 GiB host-ddr5) scales past 1,000!
        let lfm_desired = desired_mark_slots_for_host_budget(
            32 * GIB,
            0,
            64,
            512,
            (512 * 1024) as usize,
            (2 * MIB) as usize,
            20,
        );
        assert!(
            lfm_desired > 900,
            "LFM3 32 GiB host-ddr5 must scale past 900 conversations (got {lfm_desired})"
        );
    }
}
