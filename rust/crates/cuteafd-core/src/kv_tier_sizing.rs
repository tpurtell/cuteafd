//! Authoritative byte-based `#1521`/`#1623` KV-tier host-DDR5 vault (KV pages + vaulted
//! positional marks) sizing shared identically by offline planners (`cuteafd plan`), placement
//! admission (`HostPrefixOwners` / `kv_tier_host_allocations`), and live runtime startup
//! (`CudaPrefixHostVault`, `MarkSideVault`, and `verify_startup_allocation_receipts`).
//!
//! Having a single pure function in `cuteafd-core` guarantees:
//! - Byte-based sizing under `KV_TIER=spark` with `HOST_CACHE_BYTES=auto` so heavy-mark families
//!   (Ling-3.3 `141 MB` BF16 / `273.5 MB` F32, Qwen4 `64–116 MB`, NemoChonk `28–59 MB`, Hy4-flash
//!   `10 MB`) never greedily pin the full `32 GiB` auto host quota, while light-mark families
//!   (GLM-5.4 `3.5 MB`) still scale smoothly below the byte cap on smaller Spark vaults.
//! - Explicit operator overrides (`HOST_CACHE_BYTES=<bytes>`) are honored up to the physical
//!   `min_tokens` snapshot ceiling.
//! - `cuteafd plan` / placement admission charges the **exact** chunk-level pinned byte total that
//!   runtime allocates, and startup receipt reconciliation checks physical CUDA pinned receipts
//!   non-tautologically against the exact chunk plan produced here (`other_bytes == 0`).

use crate::prefix::KvTierPlanMode;

/// Default minimum prefix snapshot length (tokens) used by offline planners when sizing KV-tier
/// mark vaults (matches `--prefix-cache-min-tokens`, default `64`).
pub const DEFAULT_KV_TIER_MIN_TOKENS: u64 = 64;

/// Reference average vaulted snapshot length (tokens) used as the token-proportional demand
/// baseline before byte-based ceilings are applied (`#1521` / `#1623`).
pub const DEFAULT_MARK_SIZING_TOKENS: u64 = 2048;

/// Maximum pinned host-DDR5 bytes automatically committed to vaulted positional marks under
/// `KV_TIER=spark` with `HOST_CACHE_BYTES=auto` (`4 GiB`, `#1623`).
///
/// Explicit `HOST_CACHE_BYTES=<bytes>` overrides this auto byte cap up to the physical
/// `min_tokens` snapshot ceiling.
pub const AUTO_SPARK_MARK_MAX_BYTES: u64 = 4u64 << 30;

/// Maximum share (`1/4` = 25%) of `host_quota_bytes` dedicated to vaulted positional marks:
/// - Under `KV_TIER=spark` with `HOST_CACHE_BYTES=auto`, keeps automatic mark pinning within
///   `min(host_quota_bytes / 4, AUTO_SPARK_MARK_MAX_BYTES, spark_kv_bytes)` (floored at one mark).
/// - Under `KV_TIER=spark-ddr5` and `KV_TIER=host-ddr5`, preserves at least 75% of
///   `HOST_CACHE_BYTES` for DDR5 KV pages.
pub const MAX_MARK_QUOTA_SHARE_DIVISOR: u64 = 4;

/// Target pinned host chunk cap (`256 MiB`) used identically by `CudaPrefixHostVault` and
/// `CudaMarkSideVaultState` when carving whole-slot pinned host chunks.
pub const KV_TIER_PINNED_CHUNK_CAP_BYTES: u64 = 256u64 << 20;

/// Which sizing policy governed [`KvTierHostVaultPlan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvTierMarkSizingMode {
    /// `KV_TIER=off` (no KV-tier host vault allocated).
    Off,
    /// Mark-free family (`mark_bytes == 0`): 0 host bytes under `spark`, KV-only under DDR5 modes.
    MarkFree,
    /// `KV_TIER=spark` with `HOST_CACHE_BYTES=auto`: byte-bounded proportional mark sizing.
    AutoByteBounded,
    /// `KV_TIER=spark` with explicit `HOST_CACHE_BYTES=<bytes>`: honors explicit budget up to the
    /// physical `min_tokens` snapshot ceiling.
    ExplicitHostBudget,
    /// `KV_TIER=host-ddr5` or `KV_TIER=spark-ddr5`: shared DDR5 KV + positional-mark partition
    /// preserving `>= 75%` of `HOST_CACHE_BYTES` for DDR5 KV pages.
    SharedHostBudget,
}

impl KvTierMarkSizingMode {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::MarkFree => "mark_free",
            Self::AutoByteBounded => "auto_byte_bounded",
            Self::ExplicitHostBudget => "explicit_host_budget",
            Self::SharedHostBudget => "shared_host_budget",
        }
    }
}

/// Fail-closed sizing errors returned by [`plan_kv_tier_host_vault`].
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum KvTierHostVaultError {
    #[error("invalid KV-tier host vault sizing input: {0}")]
    InvalidConfig(String),
    #[error(
        "HOST_CACHE_BYTES ({host_quota_bytes} B) is below minimum required {required_bytes} B: {detail}"
    )]
    InsufficientHostBudget {
        host_quota_bytes: u64,
        required_bytes: u64,
        detail: String,
    },
    #[error("KV-tier host vault sizing overflow ({0})")]
    Overflow(&'static str),
}

/// Inputs to the single authoritative [`plan_kv_tier_host_vault`] sizer shared by offline
/// planners, placement admission, and live runtime startup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvTierHostVaultRequest {
    /// Active `KV_TIER` mode (`Off`, `Spark`, `SparkDdr5`, `HostDdr5`).
    pub mode: KvTierPlanMode,
    /// Admitted `HOST_CACHE_BYTES` ceiling before KV-tier sizing (e.g. `32 GiB` under `auto` on
    /// 256 GiB host RAM, or the operator's explicit `--host-cache-bytes <bytes>`).
    pub host_quota_bytes: u64,
    /// `true` when the operator explicitly passed `HOST_CACHE_BYTES=<bytes>`; `false` for `auto`.
    pub explicit_host_budget: bool,
    /// Complete native KV units admitted on Spark `#1519` vaults (`0` for `Off`/`HostDdr5`;
    /// `SparkKvTierPlan::complete_native_units` / `RactAdmissionPlan::net_vault_units` for
    /// `Spark`/`SparkDdr5`).
    pub spark_vault_units: u64,
    /// Native allocation unit in tokens (e.g. `64` or `256`).
    pub native_unit_rows: u16,
    /// Shortest retained snapshot length in tokens (clamped to `>= native_unit_rows`).
    pub min_tokens: u64,
    /// Complete byte size of one native KV unit across all owned banks/ranks.
    pub page_bytes: u64,
    /// Complete byte size of one positional mark across all owned ranks (`0` for mark-free
    /// families such as non-BMS `hy4` and `minimax_m3`).
    pub mark_bytes: u64,
    /// Prefix cache entry limit (`PREFIX_CACHE_ENTRIES`), used for floor sizing within byte caps.
    pub cache_max_entries: u64,
}

/// Exact pinned host chunk geometry matching `CudaPrefixHostVault` and `CudaMarkSideVaultState`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KvTierPinnedChunkPlan {
    pub slot_bytes: u64,
    pub total_slots: u32,
    pub slots_per_chunk: u32,
    pub full_chunks: u32,
    pub full_chunk_bytes: u64,
    pub tail_chunk_bytes: u64,
    pub total_pinned_bytes: u64,
}

impl KvTierPinnedChunkPlan {
    pub const EMPTY: Self = Self {
        slot_bytes: 0,
        total_slots: 0,
        slots_per_chunk: 0,
        full_chunks: 0,
        full_chunk_bytes: 0,
        tail_chunk_bytes: 0,
        total_pinned_bytes: 0,
    };

    /// Computes the exact chunk layout for `total_slots` whole slots of `slot_bytes` bytes each.
    pub fn for_slots(slot_bytes: u64, total_slots: u64) -> Result<Self, KvTierHostVaultError> {
        if total_slots == 0 {
            return Ok(Self::EMPTY);
        }
        if slot_bytes == 0 {
            return Err(KvTierHostVaultError::InvalidConfig(
                "pinned chunk plan requires positive slot_bytes when total_slots > 0".into(),
            ));
        }
        let total_slots_u32 = u32::try_from(total_slots.min(u64::from(u32::MAX)))
            .map_err(|_| KvTierHostVaultError::Overflow("kv_tier_chunk_total_slots"))?;
        let chunk_cap = KV_TIER_PINNED_CHUNK_CAP_BYTES.max(slot_bytes);
        let slots_per_chunk_u64 = (chunk_cap / slot_bytes).max(1);
        let slots_per_chunk = u32::try_from(slots_per_chunk_u64.min(u64::from(u32::MAX)))
            .map_err(|_| KvTierHostVaultError::Overflow("kv_tier_slots_per_chunk"))?;
        let full_chunks = total_slots_u32 / slots_per_chunk;
        let tail_slots = total_slots_u32 % slots_per_chunk;
        let full_chunk_bytes = if full_chunks > 0 {
            u64::from(slots_per_chunk)
                .checked_mul(slot_bytes)
                .ok_or(KvTierHostVaultError::Overflow("kv_tier_full_chunk_bytes"))?
        } else {
            0
        };
        let tail_chunk_bytes = if tail_slots > 0 {
            u64::from(tail_slots)
                .checked_mul(slot_bytes)
                .ok_or(KvTierHostVaultError::Overflow("kv_tier_tail_chunk_bytes"))?
        } else {
            0
        };
        let total_pinned_bytes = u64::from(total_slots_u32)
            .checked_mul(slot_bytes)
            .ok_or(KvTierHostVaultError::Overflow("kv_tier_total_pinned_bytes"))?;
        debug_assert_eq!(
            u64::from(full_chunks)
                .saturating_mul(full_chunk_bytes)
                .saturating_add(tail_chunk_bytes),
            total_pinned_bytes
        );
        Ok(Self {
            slot_bytes,
            total_slots: total_slots_u32,
            slots_per_chunk,
            full_chunks,
            full_chunk_bytes,
            tail_chunk_bytes,
            total_pinned_bytes,
        })
    }

    /// Computes the exact chunk layout for all whole `slot_bytes` slots fitting inside `budget_bytes`.
    pub fn for_budget(slot_bytes: u64, budget_bytes: u64) -> Result<Self, KvTierHostVaultError> {
        if budget_bytes == 0 {
            return Ok(Self::EMPTY);
        }
        if slot_bytes == 0 {
            return Err(KvTierHostVaultError::InvalidConfig(
                "pinned chunk plan requires positive slot_bytes when budget_bytes > 0".into(),
            ));
        }
        Self::for_slots(slot_bytes, budget_bytes / slot_bytes)
    }

    /// Number of physical pinned host chunks allocated for this slab class.
    pub const fn chunk_count(&self) -> usize {
        self.full_chunks as usize + if self.tail_chunk_bytes > 0 { 1 } else { 0 }
    }

    /// Exact byte size of each physical pinned host chunk in allocation order.
    pub fn chunk_sizes(&self) -> Vec<u64> {
        let mut sizes = Vec::with_capacity(self.chunk_count());
        for _ in 0..self.full_chunks {
            sizes.push(self.full_chunk_bytes);
        }
        if self.tail_chunk_bytes > 0 {
            sizes.push(self.tail_chunk_bytes);
        }
        sizes
    }
}

/// Complete deterministic coordinator pinned host-DDR5 vault plan shared by `cuteafd plan`,
/// placement admission, and live runtime startup (`plan == runtime`, `other_bytes == 0`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvTierHostVaultPlan {
    pub mode: KvTierPlanMode,
    pub sizing_mode: KvTierMarkSizingMode,
    /// Original admitted `HOST_CACHE_BYTES` ceiling passed into sizing.
    pub host_quota_bytes: u64,
    /// Budget passed to `CudaPrefixHostVault` (`0` for `Off` and `Spark`).
    pub kv_quota_bytes: u64,
    /// Budget passed to `MarkSideVault` (`0` for `Off` and mark-free families).
    pub mark_quota_bytes: u64,
    /// Exact pinned chunk plan for coordinator DDR5 KV pages.
    pub kv_chunks: KvTierPinnedChunkPlan,
    /// Exact pinned chunk plan for vaulted positional marks.
    pub mark_chunks: KvTierPinnedChunkPlan,
    /// Exact total coordinator pinned host-DDR5 bytes allocated (`kv_chunks.total_pinned_bytes +
    /// mark_chunks.total_pinned_bytes`, strictly `<= host_quota_bytes`).
    pub total_pinned_bytes: u64,
    /// Effective average backed KV tokens per vaulted positional mark (`0` when mark-free / off).
    pub effective_tokens_per_mark: u64,
}

impl KvTierHostVaultPlan {
    pub const fn off(host_quota_bytes: u64) -> Self {
        Self {
            mode: KvTierPlanMode::Off,
            sizing_mode: KvTierMarkSizingMode::Off,
            host_quota_bytes,
            kv_quota_bytes: 0,
            mark_quota_bytes: 0,
            kv_chunks: KvTierPinnedChunkPlan::EMPTY,
            mark_chunks: KvTierPinnedChunkPlan::EMPTY,
            total_pinned_bytes: 0,
            effective_tokens_per_mark: 0,
        }
    }

    pub const fn kv_slots(&self) -> u32 {
        self.kv_chunks.total_slots
    }

    pub const fn mark_slots(&self) -> u32 {
        self.mark_chunks.total_slots
    }

    pub const fn total_chunk_count(&self) -> usize {
        self.kv_chunks.chunk_count() + self.mark_chunks.chunk_count()
    }

    /// Exact pinned chunk sizes in deterministic order (KV chunks followed by mark chunks).
    pub fn pinned_chunk_sizes(&self) -> Vec<u64> {
        let mut out = self.kv_chunks.chunk_sizes();
        out.extend(self.mark_chunks.chunk_sizes());
        out
    }
}

/// Computes a monotonic pre-solve upper bound on complete native Spark KV units from raw
/// per-rank Spark capacities (and optional `target_vault_tokens`), used only in Pass 1 placement
/// before `plan_spark_kv_tier_for_solved` yields the exact post-admission unit count.
pub fn upper_spark_vault_units(
    spark_capacities: &[u64],
    page_bytes: u64,
    native_unit_rows: u16,
    target_vault_tokens: Option<u64>,
) -> u64 {
    if spark_capacities.is_empty() || page_bytes == 0 || native_unit_rows == 0 {
        return 0;
    }
    let total_spark_bytes = spark_capacities
        .iter()
        .copied()
        .fold(0u64, u64::saturating_add);
    let cap_units = (total_spark_bytes / page_bytes).max(1);
    let effective_target = target_vault_tokens
        .filter(|&t| t > 0)
        .or_else(|| {
            crate::memory_policy::MemoryPolicy::current()
                .kv_target
                .filter(|&t| t > 0)
        });
    match effective_target {
        Some(tokens) => cap_units
            .min(tokens.div_ceil(u64::from(native_unit_rows)).max(1))
            .max(1),
        None => cap_units,
    }
}

/// Single authoritative byte-based `#1521`/`#1623` KV-tier coordinator host-DDR5 vault sizer.
///
/// Called identically by `cuteafd plan`, placement admission, and live runtime startup so
/// planner host charges and runtime physical pinned receipts match chunk-for-chunk and
/// byte-for-byte (`other_bytes == 0`).
pub fn plan_kv_tier_host_vault(
    req: KvTierHostVaultRequest,
) -> Result<KvTierHostVaultPlan, KvTierHostVaultError> {
    if req.mode == KvTierPlanMode::Off {
        return Ok(KvTierHostVaultPlan::off(req.host_quota_bytes));
    }
    if req.native_unit_rows == 0 {
        return Err(KvTierHostVaultError::InvalidConfig(
            "native_unit_rows must be positive".into(),
        ));
    }
    if req.page_bytes == 0 {
        return Err(KvTierHostVaultError::InvalidConfig(
            "page_bytes must be positive".into(),
        ));
    }
    if req.mode.uses_spark() && req.spark_vault_units == 0 {
        return Err(KvTierHostVaultError::InvalidConfig(format!(
            "KV_TIER={} requires positive spark_vault_units",
            req.mode.label()
        )));
    }

    let unit_rows = u64::from(req.native_unit_rows);
    let min_tok = req.min_tokens.max(unit_rows);
    let min_units_per_snap = min_tok.div_ceil(unit_rows).max(1);
    let expected_units_per_snap = DEFAULT_MARK_SIZING_TOKENS
        .max(min_tok)
        .div_ceil(unit_rows)
        .max(1);
    let floor_slots = req.cache_max_entries.saturating_mul(2).max(2);

    match req.mode {
        KvTierPlanMode::Off => Ok(KvTierHostVaultPlan::off(req.host_quota_bytes)),
        KvTierPlanMode::Spark => {
            if req.mark_bytes == 0 {
                return Ok(KvTierHostVaultPlan {
                    mode: req.mode,
                    sizing_mode: KvTierMarkSizingMode::MarkFree,
                    host_quota_bytes: req.host_quota_bytes,
                    kv_quota_bytes: 0,
                    mark_quota_bytes: 0,
                    kv_chunks: KvTierPinnedChunkPlan::EMPTY,
                    mark_chunks: KvTierPinnedChunkPlan::EMPTY,
                    total_pinned_bytes: 0,
                    effective_tokens_per_mark: 0,
                });
            }
            let max_quota_slots = req.host_quota_bytes / req.mark_bytes;
            if max_quota_slots == 0 {
                return Err(KvTierHostVaultError::InsufficientHostBudget {
                    host_quota_bytes: req.host_quota_bytes,
                    required_bytes: req.mark_bytes,
                    detail: format!(
                        "cannot hold even one positional mark ({} B)",
                        req.mark_bytes
                    ),
                });
            }
            let hard_cap_slots = (req.spark_vault_units / min_units_per_snap).max(1);
            let (target_slots, sizing_mode) = if req.explicit_host_budget {
                (
                    max_quota_slots.min(hard_cap_slots).max(1),
                    KvTierMarkSizingMode::ExplicitHostBudget,
                )
            } else {
                // Byte-based auto ceiling:
                // 1. At most 1/4 of admitted HOST_CACHE_BYTES (e.g. <= 4 GiB on 64 GiB host, <= 2 GiB on 32 GiB host).
                // 2. At most AUTO_SPARK_MARK_MAX_BYTES (4 GiB) so heavy-mark families (Ling-3.3
                //    141 MB BF16 / 273.5 MB F32, Qwen4, NemoChonk, Hy4-flash) never pin 32 GiB.
                // 3. Never larger than the Spark KV vault's own byte footprint (`spark_kv_bytes`).
                // 4. Always fits at least one mark within `host_quota_bytes`.
                let spark_kv_bytes = req.spark_vault_units.saturating_mul(req.page_bytes);
                let auto_byte_cap = (req.host_quota_bytes / MAX_MARK_QUOTA_SHARE_DIVISOR)
                    .min(AUTO_SPARK_MARK_MAX_BYTES)
                    .min(spark_kv_bytes)
                    .max(req.mark_bytes)
                    .min(req.host_quota_bytes);
                let byte_cap_slots = (auto_byte_cap / req.mark_bytes).max(1);
                let token_scaled_slots = req.spark_vault_units / expected_units_per_snap;
                (
                    token_scaled_slots
                        .max(floor_slots)
                        .min(byte_cap_slots)
                        .min(hard_cap_slots)
                        .min(max_quota_slots)
                        .max(1),
                    KvTierMarkSizingMode::AutoByteBounded,
                )
            };
            let clamped_slots = target_slots.min(u64::from(u32::MAX));
            let mark_chunks = KvTierPinnedChunkPlan::for_slots(req.mark_bytes, clamped_slots)?;
            let mark_quota_bytes = mark_chunks.total_pinned_bytes;
            let effective_tokens_per_mark = req
                .spark_vault_units
                .saturating_mul(unit_rows)
                / u64::from(mark_chunks.total_slots).max(1);
            Ok(KvTierHostVaultPlan {
                mode: req.mode,
                sizing_mode,
                host_quota_bytes: req.host_quota_bytes,
                kv_quota_bytes: 0,
                mark_quota_bytes,
                kv_chunks: KvTierPinnedChunkPlan::EMPTY,
                mark_chunks,
                total_pinned_bytes: mark_quota_bytes,
                effective_tokens_per_mark,
            })
        }
        KvTierPlanMode::HostDdr5 | KvTierPlanMode::SparkDdr5 => {
            let spark_units = if req.mode == KvTierPlanMode::SparkDdr5 {
                req.spark_vault_units
            } else {
                0
            };
            if req.mark_bytes == 0 {
                if req.host_quota_bytes < req.page_bytes {
                    return Err(KvTierHostVaultError::InsufficientHostBudget {
                        host_quota_bytes: req.host_quota_bytes,
                        required_bytes: req.page_bytes,
                        detail: format!(
                            "cannot hold even one KV page ({} B)",
                            req.page_bytes
                        ),
                    });
                }
                let kv_chunks =
                    KvTierPinnedChunkPlan::for_budget(req.page_bytes, req.host_quota_bytes)?;
                return Ok(KvTierHostVaultPlan {
                    mode: req.mode,
                    sizing_mode: KvTierMarkSizingMode::MarkFree,
                    host_quota_bytes: req.host_quota_bytes,
                    kv_quota_bytes: req.host_quota_bytes,
                    mark_quota_bytes: 0,
                    kv_chunks,
                    mark_chunks: KvTierPinnedChunkPlan::EMPTY,
                    total_pinned_bytes: kv_chunks.total_pinned_bytes,
                    effective_tokens_per_mark: 0,
                });
            }

            let min_needed = req
                .page_bytes
                .checked_add(req.mark_bytes)
                .ok_or(KvTierHostVaultError::Overflow("host_budget_min_needed"))?;
            if req.host_quota_bytes < min_needed {
                return Err(KvTierHostVaultError::InsufficientHostBudget {
                    host_quota_bytes: req.host_quota_bytes,
                    required_bytes: min_needed,
                    detail: format!(
                        "cannot hold at least one KV page ({} B) plus one positional mark ({} B)",
                        req.page_bytes, req.mark_bytes
                    ),
                });
            }

            let spark_hard_cap = if spark_units > 0 {
                (spark_units / min_units_per_snap).max(1)
            } else {
                0
            };
            let spark_scaled = spark_units / expected_units_per_snap;
            let spark_mark_bytes = spark_scaled.saturating_mul(req.mark_bytes);
            let remaining_for_ddr5 = req.host_quota_bytes.saturating_sub(spark_mark_bytes);
            let ddr5_expected_conv_bytes = expected_units_per_snap
                .saturating_mul(req.page_bytes)
                .saturating_add(req.mark_bytes)
                .max(1);
            let ddr5_scaled = remaining_for_ddr5 / ddr5_expected_conv_bytes;

            let ddr5_min_conv_bytes = min_units_per_snap
                .saturating_mul(req.page_bytes)
                .saturating_add(req.mark_bytes)
                .max(1);
            let ddr5_hard_cap = req.host_quota_bytes / ddr5_min_conv_bytes;
            let total_hard_cap = spark_hard_cap.saturating_add(ddr5_hard_cap).max(1);

            let desired_mark_slots = spark_scaled
                .saturating_add(ddr5_scaled)
                .max(floor_slots)
                .min(total_hard_cap)
                .max(1);

            let max_mark_budget = req.host_quota_bytes - req.page_bytes;
            let quarter = req.host_quota_bytes / MAX_MARK_QUOTA_SHARE_DIVISOR;
            let wanted = desired_mark_slots.max(1).saturating_mul(req.mark_bytes);
            let capped = wanted.min(quarter.max(req.mark_bytes)).min(max_mark_budget);
            let mark_slots = (capped / req.mark_bytes)
                .max(1)
                .min(u64::from(u32::MAX));
            let mark_chunks = KvTierPinnedChunkPlan::for_slots(req.mark_bytes, mark_slots)?;
            let mark_quota_bytes = mark_chunks.total_pinned_bytes;
            let kv_quota_bytes = req
                .host_quota_bytes
                .checked_sub(mark_quota_bytes)
                .ok_or(KvTierHostVaultError::Overflow("kv_quota_bytes"))?;
            if kv_quota_bytes < req.page_bytes {
                return Err(KvTierHostVaultError::InsufficientHostBudget {
                    host_quota_bytes: req.host_quota_bytes,
                    required_bytes: min_needed,
                    detail: format!(
                        "remaining KV budget ({kv_quota_bytes} B) < page_bytes ({} B)",
                        req.page_bytes
                    ),
                });
            }
            let kv_chunks = KvTierPinnedChunkPlan::for_budget(req.page_bytes, kv_quota_bytes)?;
            let total_pinned_bytes = kv_chunks
                .total_pinned_bytes
                .checked_add(mark_chunks.total_pinned_bytes)
                .ok_or(KvTierHostVaultError::Overflow("total_pinned_bytes"))?;
            let total_kv_units = spark_units.saturating_add(u64::from(kv_chunks.total_slots));
            let effective_tokens_per_mark = total_kv_units
                .saturating_mul(unit_rows)
                / u64::from(mark_chunks.total_slots).max(1);
            Ok(KvTierHostVaultPlan {
                mode: req.mode,
                sizing_mode: KvTierMarkSizingMode::SharedHostBudget,
                host_quota_bytes: req.host_quota_bytes,
                kv_quota_bytes,
                mark_quota_bytes,
                kv_chunks,
                mark_chunks,
                total_pinned_bytes,
                effective_tokens_per_mark,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;

    /// Exact representative geometries of all 7 mark-bearing families (1×RTX, default FP8/native KV).
    struct FamilyCase {
        name: &'static str,
        unit_rows: u16,
        page_bytes: u64,
        mark_bytes: u64,
        entries: u64,
        spark_capable: bool,
    }

    const ALL_7_MARK_BEARING_FAMILIES: &[FamilyCase] = &[
        FamilyCase {
            name: "glm54_fp8",
            unit_rows: 64,
            page_bytes: 64 * (78 * 656 + 21 * 132), // 3,452,160 B (3.29 MiB)
            mark_bytes: 3_526_656,                  // 3.36 MiB
            entries: 20,
            spark_capable: true,
        },
        FamilyCase {
            name: "nemochonk_nano_fp8",
            unit_rows: 64,
            page_bytes: 8 * 64 * (528 + 132), // 337,920 B (0.32 MiB)
            mark_bytes: 28_409_856,           // 27.09 MiB
            entries: 20,
            spark_capable: true,
        },
        FamilyCase {
            name: "nemochonk_flash_fp8",
            unit_rows: 64,
            page_bytes: 12 * 64 * (528 + 132), // 506,880 B (0.48 MiB)
            mark_bytes: 59_187_200,            // 56.45 MiB
            entries: 20,
            spark_capable: true,
        },
        FamilyCase {
            name: "hy4_flash_fp8",
            unit_rows: 64,
            page_bytes: 11 * (64 * 656 + 16 * 132), // 485,056 B (0.46 MiB)
            mark_bytes: 31 * 512 * 656 + 11 * 3 * 128 * 4, // 10,428,928 B (9.95 MiB)
            entries: 64,
            spark_capable: true,
        },
        FamilyCase {
            name: "ling33_bf16_kda",
            unit_rows: 256,
            page_bytes: 1_587_456,   // 1.51 MiB
            mark_bytes: 141_425_424, // 134.87 MiB (141.4 MB)
            entries: 20,
            spark_capable: true,
        },
        FamilyCase {
            name: "ling33_f32_kda",
            unit_rows: 256,
            page_bytes: 1_587_456,   // 1.51 MiB
            mark_bytes: 273_546_000, // 260.87 MiB (273.5 MB)
            entries: 20,
            spark_capable: true,
        },
        FamilyCase {
            name: "qwen4_moe_40l_fp8",
            unit_rows: 256,
            page_bytes: 10 * (256 * 1032 + 64 * 132), // 2,726,400 B (2.60 MiB)
            mark_bytes: 30 * (32 * 128 * 128 * 4 + 3 * 64 * 128 * 2) + 9 * 8192 * 2 + 10 * 784, // 64,538,096 B (61.55 MiB)
            entries: 20,
            spark_capable: true,
        },
        FamilyCase {
            name: "qwen4_dense_48l_fp8",
            unit_rows: 256,
            page_bytes: 12 * (256 * 1032 + 64 * 132), // 3,271,680 B (3.12 MiB)
            mark_bytes: 36 * (48 * 128 * 128 * 4 + 3 * 80 * 128 * 2) + 9 * 10240 * 2 + 12 * 784, // 115,650,960 B (110.29 MiB)
            entries: 20,
            spark_capable: true,
        },
        FamilyCase {
            name: "lfm3_i8i4_bf16",
            unit_rows: 64,
            page_bytes: 6 * 64 * 512 * 2, // 393,216 B (0.38 MiB)
            mark_bytes: 13 * 2048 * 7 * 2 + 5 * 256 * 4 * 128 * 4, // 2,994,176 B (2.86 MiB)
            entries: 20,
            spark_capable: false,
        },
    ];

    #[test]
    fn all_7_mark_bearing_families_stay_byte_bounded_under_spark_auto_and_honor_explicit_overrides()
    {
        for fam in ALL_7_MARK_BEARING_FAMILIES {
            // 1. KV_TIER=off pins 0 bytes for every family.
            let off = plan_kv_tier_host_vault(KvTierHostVaultRequest {
                mode: KvTierPlanMode::Off,
                host_quota_bytes: 32 * GIB,
                explicit_host_budget: false,
                spark_vault_units: 0,
                native_unit_rows: fam.unit_rows,
                min_tokens: DEFAULT_KV_TIER_MIN_TOKENS,
                page_bytes: fam.page_bytes,
                mark_bytes: fam.mark_bytes,
                cache_max_entries: fam.entries,
            })
            .unwrap();
            assert_eq!(off.total_pinned_bytes, 0, "{}", fam.name);
            assert_eq!(off.total_chunk_count(), 0, "{}", fam.name);
            assert_eq!(off.sizing_mode, KvTierMarkSizingMode::Off, "{}", fam.name);

            // 2. KV_TIER=host-ddr5 (32 GiB): exact chunk sum == total_pinned_bytes <= 32 GiB, >= 75% KV.
            let ddr5 = plan_kv_tier_host_vault(KvTierHostVaultRequest {
                mode: KvTierPlanMode::HostDdr5,
                host_quota_bytes: 32 * GIB,
                explicit_host_budget: false,
                spark_vault_units: 0,
                native_unit_rows: fam.unit_rows,
                min_tokens: DEFAULT_KV_TIER_MIN_TOKENS,
                page_bytes: fam.page_bytes,
                mark_bytes: fam.mark_bytes,
                cache_max_entries: fam.entries,
            })
            .unwrap();
            assert_eq!(ddr5.sizing_mode, KvTierMarkSizingMode::SharedHostBudget, "{}", fam.name);
            assert!(ddr5.mark_slots() >= 1 && ddr5.kv_slots() >= 1, "{}", fam.name);
            assert!(ddr5.mark_quota_bytes <= 8 * GIB, "{}: mark_quota={}", fam.name, ddr5.mark_quota_bytes);
            assert!(ddr5.kv_quota_bytes >= 24 * GIB, "{}: kv_quota={}", fam.name, ddr5.kv_quota_bytes);
            assert_eq!(
                ddr5.pinned_chunk_sizes().iter().sum::<u64>(),
                ddr5.total_pinned_bytes,
                "{}",
                fam.name
            );
            assert!(ddr5.total_pinned_bytes <= 32 * GIB, "{}", fam.name);

            if !fam.spark_capable {
                continue;
            }

            // 3. KV_TIER=spark with HOST_CACHE_BYTES=auto (32 GiB) on a 240 GiB 4-Spark vault:
            //    MUST NOT pin 32 GiB! Must stay strictly <= AUTO_SPARK_MARK_MAX_BYTES (4 GiB).
            let units_240g = (240 * GIB) / fam.page_bytes;
            let spark_auto = plan_kv_tier_host_vault(KvTierHostVaultRequest {
                mode: KvTierPlanMode::Spark,
                host_quota_bytes: 32 * GIB,
                explicit_host_budget: false,
                spark_vault_units: units_240g,
                native_unit_rows: fam.unit_rows,
                min_tokens: DEFAULT_KV_TIER_MIN_TOKENS,
                page_bytes: fam.page_bytes,
                mark_bytes: fam.mark_bytes,
                cache_max_entries: fam.entries,
            })
            .unwrap();
            assert_eq!(spark_auto.sizing_mode, KvTierMarkSizingMode::AutoByteBounded, "{}", fam.name);
            assert_eq!(spark_auto.kv_slots(), 0, "{}", fam.name);
            assert_eq!(spark_auto.kv_chunks.total_pinned_bytes, 0, "{}", fam.name);
            assert!(spark_auto.mark_slots() >= 1, "{}", fam.name);
            assert!(
                spark_auto.total_pinned_bytes <= AUTO_SPARK_MARK_MAX_BYTES,
                "{}: auto spark pinned {} B > 4 GiB cap!",
                fam.name,
                spark_auto.total_pinned_bytes
            );
            assert_eq!(
                spark_auto.pinned_chunk_sizes().iter().sum::<u64>(),
                spark_auto.total_pinned_bytes,
                "{}",
                fam.name
            );
            assert_eq!(
                spark_auto.total_pinned_bytes,
                u64::from(spark_auto.mark_slots()) * fam.mark_bytes,
                "{}",
                fam.name
            );

            // 4. Explicit HOST_CACHE_BYTES=16 GiB under KV_TIER=spark overrides the 4 GiB auto cap!
            let spark_explicit = plan_kv_tier_host_vault(KvTierHostVaultRequest {
                mode: KvTierPlanMode::Spark,
                host_quota_bytes: 16 * GIB,
                explicit_host_budget: true,
                spark_vault_units: units_240g,
                native_unit_rows: fam.unit_rows,
                min_tokens: DEFAULT_KV_TIER_MIN_TOKENS,
                page_bytes: fam.page_bytes,
                mark_bytes: fam.mark_bytes,
                cache_max_entries: fam.entries,
            })
            .unwrap();
            assert_eq!(
                spark_explicit.sizing_mode,
                KvTierMarkSizingMode::ExplicitHostBudget,
                "{}",
                fam.name
            );
            assert!(
                spark_explicit.total_pinned_bytes > spark_auto.total_pinned_bytes,
                "{}: explicit 16 GiB ({}) must exceed auto 4 GiB cap ({})",
                fam.name,
                spark_explicit.total_pinned_bytes,
                spark_auto.total_pinned_bytes
            );
            assert!(spark_explicit.total_pinned_bytes <= 16 * GIB, "{}", fam.name);
            assert_eq!(
                spark_explicit.pinned_chunk_sizes().iter().sum::<u64>(),
                spark_explicit.total_pinned_bytes,
                "{}",
                fam.name
            );

            // 5. KV_TIER=spark-ddr5 (240 GiB Spark + 32 GiB DDR5): preserves >= 75% DDR5 KV.
            let spark_ddr5 = plan_kv_tier_host_vault(KvTierHostVaultRequest {
                mode: KvTierPlanMode::SparkDdr5,
                host_quota_bytes: 32 * GIB,
                explicit_host_budget: false,
                spark_vault_units: units_240g,
                native_unit_rows: fam.unit_rows,
                min_tokens: DEFAULT_KV_TIER_MIN_TOKENS,
                page_bytes: fam.page_bytes,
                mark_bytes: fam.mark_bytes,
                cache_max_entries: fam.entries,
            })
            .unwrap();
            assert_eq!(spark_ddr5.sizing_mode, KvTierMarkSizingMode::SharedHostBudget, "{}", fam.name);
            assert!(spark_ddr5.kv_quota_bytes >= 24 * GIB, "{}", fam.name);
            assert!(spark_ddr5.mark_quota_bytes <= 8 * GIB, "{}", fam.name);
            assert_eq!(
                spark_ddr5.pinned_chunk_sizes().iter().sum::<u64>(),
                spark_ddr5.total_pinned_bytes,
                "{}",
                fam.name
            );
        }
    }

    #[test]
    fn ling33_bf16_and_f32_pin_exact_byte_bounded_slots_not_32_gib_under_auto() {
        let bf16 = plan_kv_tier_host_vault(KvTierHostVaultRequest {
            mode: KvTierPlanMode::Spark,
            host_quota_bytes: 32 * GIB,
            explicit_host_budget: false,
            spark_vault_units: (240 * GIB) / 1_587_456,
            native_unit_rows: 256,
            min_tokens: DEFAULT_KV_TIER_MIN_TOKENS,
            page_bytes: 1_587_456,
            mark_bytes: 141_425_424,
            cache_max_entries: 20,
        })
        .unwrap();
        assert_eq!(bf16.mark_slots(), 30);
        assert_eq!(bf16.total_pinned_bytes, 30 * 141_425_424);
        assert_eq!(bf16.total_chunk_count(), 30); // 134.87 MiB * 2 > 256 MiB -> 1 slot/chunk
        assert!(bf16.total_pinned_bytes < 4 * GIB);

        let f32_kda = plan_kv_tier_host_vault(KvTierHostVaultRequest {
            mode: KvTierPlanMode::Spark,
            host_quota_bytes: 32 * GIB,
            explicit_host_budget: false,
            spark_vault_units: (240 * GIB) / 1_587_456,
            native_unit_rows: 256,
            min_tokens: DEFAULT_KV_TIER_MIN_TOKENS,
            page_bytes: 1_587_456,
            mark_bytes: 273_546_000,
            cache_max_entries: 20,
        })
        .unwrap();
        assert_eq!(f32_kda.mark_slots(), 15);
        assert_eq!(f32_kda.total_pinned_bytes, 15 * 273_546_000);
        assert_eq!(f32_kda.total_chunk_count(), 15); // 260.87 MiB > 256 MiB -> 1 slot/chunk
        assert!(f32_kda.total_pinned_bytes < 4 * GIB);

        // Tiny Spark vault (2 GiB KV) caps Ling-3.3 BF16 marks at spark_kv_bytes (2 GiB), not 4 GiB.
        let tight_spark = plan_kv_tier_host_vault(KvTierHostVaultRequest {
            mode: KvTierPlanMode::Spark,
            host_quota_bytes: 32 * GIB,
            explicit_host_budget: false,
            spark_vault_units: (2 * GIB) / 1_587_456,
            native_unit_rows: 256,
            min_tokens: DEFAULT_KV_TIER_MIN_TOKENS,
            page_bytes: 1_587_456,
            mark_bytes: 141_425_424,
            cache_max_entries: 20,
        })
        .unwrap();
        assert_eq!(tight_spark.mark_slots(), 15);
        assert!(tight_spark.total_pinned_bytes <= 2 * GIB);
    }

    #[test]
    fn glm54_scales_proportionally_below_4gib_cap_on_1_and_2_sparks_and_caps_cleanly_at_4_sparks()
    {
        let page = 64 * (78 * 656 + 21 * 132);
        let mark = 3_526_656u64;

        let s1 = plan_kv_tier_host_vault(KvTierHostVaultRequest {
            mode: KvTierPlanMode::Spark,
            host_quota_bytes: 32 * GIB,
            explicit_host_budget: false,
            spark_vault_units: (60 * GIB) / page, // ~18,663 units
            native_unit_rows: 64,
            min_tokens: 512,
            page_bytes: page,
            mark_bytes: mark,
            cache_max_entries: 20,
        })
        .unwrap();
        assert_eq!(s1.mark_slots(), ((60 * GIB) / page / 32) as u32);
        assert!(s1.total_pinned_bytes < 2 * GIB);

        let s4 = plan_kv_tier_host_vault(KvTierHostVaultRequest {
            mode: KvTierPlanMode::Spark,
            host_quota_bytes: 32 * GIB,
            explicit_host_budget: false,
            spark_vault_units: (240 * GIB) / page,
            native_unit_rows: 64,
            min_tokens: 512,
            page_bytes: page,
            mark_bytes: mark,
            cache_max_entries: 20,
        })
        .unwrap();
        assert_eq!(s4.mark_slots(), (AUTO_SPARK_MARK_MAX_BYTES / mark) as u32);
        assert!(s4.total_pinned_bytes <= AUTO_SPARK_MARK_MAX_BYTES);
        assert!(s4.total_pinned_bytes > s1.total_pinned_bytes);
    }

    #[test]
    fn mark_free_families_pin_zero_under_spark_and_whole_pages_under_ddr5() {
        let spark = plan_kv_tier_host_vault(KvTierHostVaultRequest {
            mode: KvTierPlanMode::Spark,
            host_quota_bytes: 32 * GIB,
            explicit_host_budget: false,
            spark_vault_units: 10_000,
            native_unit_rows: 64,
            min_tokens: 64,
            page_bytes: 64 * 656 * 78,
            mark_bytes: 0,
            cache_max_entries: 20,
        })
        .unwrap();
        assert_eq!(spark.total_pinned_bytes, 0);
        assert_eq!(spark.total_chunk_count(), 0);
        assert_eq!(spark.sizing_mode, KvTierMarkSizingMode::MarkFree);

        let page_bytes = 64 * 656 * 78;
        let ddr5 = plan_kv_tier_host_vault(KvTierHostVaultRequest {
            mode: KvTierPlanMode::HostDdr5,
            host_quota_bytes: 10 * GIB,
            explicit_host_budget: true,
            spark_vault_units: 0,
            native_unit_rows: 64,
            min_tokens: 64,
            page_bytes,
            mark_bytes: 0,
            cache_max_entries: 20,
        })
        .unwrap();
        assert_eq!(ddr5.sizing_mode, KvTierMarkSizingMode::MarkFree);
        assert_eq!(ddr5.mark_slots(), 0);
        assert_eq!(ddr5.kv_slots(), ((10 * GIB) / page_bytes) as u32);
        assert_eq!(ddr5.total_pinned_bytes, u64::from(ddr5.kv_slots()) * page_bytes);
        assert_eq!(
            ddr5.pinned_chunk_sizes().iter().sum::<u64>(),
            ddr5.total_pinned_bytes
        );
    }

    #[test]
    fn spark_sizing_is_monotone_in_spark_vault_units_and_bounds_small_hosts() {
        let mut prev_pinned = 0u64;
        for units in [1u64, 4, 32, 256, 4096, 20_000, 100_000, 500_000] {
            let plan = plan_kv_tier_host_vault(KvTierHostVaultRequest {
                mode: KvTierPlanMode::Spark,
                host_quota_bytes: 32 * GIB,
                explicit_host_budget: false,
                spark_vault_units: units,
                native_unit_rows: 64,
                min_tokens: 64,
                page_bytes: 3_452_160,
                mark_bytes: 3_526_656,
                cache_max_entries: 20,
            })
            .unwrap();
            assert!(
                plan.total_pinned_bytes >= prev_pinned,
                "non-monotone at units={units}: {} < {prev_pinned}",
                plan.total_pinned_bytes
            );
            prev_pinned = plan.total_pinned_bytes;
        }

        // Small host (32 GiB RAM -> 8 GiB auto quota): auto Spark mark cap is <= 8/4 = 2 GiB!
        let small_host = plan_kv_tier_host_vault(KvTierHostVaultRequest {
            mode: KvTierPlanMode::Spark,
            host_quota_bytes: 8 * GIB,
            explicit_host_budget: false,
            spark_vault_units: 100_000,
            native_unit_rows: 256,
            min_tokens: 64,
            page_bytes: 1_587_456,
            mark_bytes: 141_425_424,
            cache_max_entries: 20,
        })
        .unwrap();
        assert!(small_host.total_pinned_bytes <= 2 * GIB);
        assert_eq!(small_host.mark_slots(), ((2 * GIB) / 141_425_424) as u32);
    }

    #[test]
    fn fail_closed_on_zero_geometry_undersized_budget_and_overflow_bounds() {
        let base = KvTierHostVaultRequest {
            mode: KvTierPlanMode::Spark,
            host_quota_bytes: 32 * GIB,
            explicit_host_budget: false,
            spark_vault_units: 10_000,
            native_unit_rows: 64,
            min_tokens: 64,
            page_bytes: 3_452_160,
            mark_bytes: 3_526_656,
            cache_max_entries: 20,
        };
        assert!(plan_kv_tier_host_vault(KvTierHostVaultRequest { native_unit_rows: 0, ..base }).is_err());
        assert!(plan_kv_tier_host_vault(KvTierHostVaultRequest { page_bytes: 0, ..base }).is_err());
        assert!(plan_kv_tier_host_vault(KvTierHostVaultRequest { spark_vault_units: 0, ..base }).is_err());
        assert!(matches!(
            plan_kv_tier_host_vault(KvTierHostVaultRequest { host_quota_bytes: base.mark_bytes - 1, ..base }),
            Err(KvTierHostVaultError::InsufficientHostBudget { .. })
        ));
        assert!(matches!(
            plan_kv_tier_host_vault(KvTierHostVaultRequest {
                mode: KvTierPlanMode::HostDdr5,
                host_quota_bytes: base.page_bytes + base.mark_bytes - 1,
                spark_vault_units: 0,
                ..base
            }),
            Err(KvTierHostVaultError::InsufficientHostBudget { .. })
        ));
        assert!(matches!(
            plan_kv_tier_host_vault(KvTierHostVaultRequest {
                mode: KvTierPlanMode::HostDdr5,
                host_quota_bytes: base.page_bytes - 1,
                spark_vault_units: 0,
                mark_bytes: 0,
                ..base
            }),
            Err(KvTierHostVaultError::InsufficientHostBudget { .. })
        ));
        // Overflow guard on u64::MAX page_bytes + mark_bytes.
        assert!(matches!(
            plan_kv_tier_host_vault(KvTierHostVaultRequest {
                mode: KvTierPlanMode::HostDdr5,
                host_quota_bytes: u64::MAX,
                spark_vault_units: 0,
                page_bytes: u64::MAX,
                mark_bytes: 16,
                ..base
            }),
            Err(KvTierHostVaultError::Overflow(_))
        ));

        // Tiny CPU fixture (4 units of 4 KiB KV + 4 KiB mark, min_tokens=64): caps cleanly at 4.
        let tiny = plan_kv_tier_host_vault(KvTierHostVaultRequest {
            mode: KvTierPlanMode::Spark,
            host_quota_bytes: 64 * MIB,
            explicit_host_budget: false,
            spark_vault_units: 4,
            native_unit_rows: 64,
            min_tokens: 64,
            page_bytes: 4096,
            mark_bytes: 4096,
            cache_max_entries: 20,
        })
        .unwrap();
        assert_eq!(tiny.mark_slots(), 4);
        assert_eq!(tiny.total_pinned_bytes, 4 * 4096);
    }
}
