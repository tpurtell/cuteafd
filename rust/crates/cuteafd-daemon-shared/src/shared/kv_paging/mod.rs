//! Exclusive Whole-Page KV Tiering (`#1521` Landing 1 — R2.1 Final Lock).
//!
//! Landing 1 builds directly on v10's `PrefixCache` + `RefPagePool` + `KvReserve` with zero new
//! GPU kernels, zero second CUDA graph set, zero miss scratch, and zero serving default changes
//! when `KV_TIER=off` (default).
//!
//! Core guarantees:
//! - **Strict exclusive single-copy invariant:** every sealed native allocation unit lives in
//!   exactly one physical storage home at rest (`total_unique_tokens == hot_card_tokens +
//!   exclusive_vault_tokens`). Card fills first with zero copy-out when workloads fit.
//! - **Atomic complete native units (`MigrationTx`):** moves one complete native unit (`64`-tok
//!   on GLM-5.4 across 78 latent + 21 index vaults; `256`-tok on GLM-5.3-Flash across 4×64-tok
//!   latent + pool-key + optional full index) across all participating `#1519` vaults with 5-step
//!   reserve / submit / destructive-poll-retention / dual-fence commit / rollback-or-quarantine.
//! - **Running-request safety & deadlock-free restore:** reuses v10 `freeing_victim`
//!   (`snapshot_only_pages`, zero running-request victims even between steps) and v10
//!   `KvReserve::admit` (one atomic admission per returning conversation).
//! - **Net complete-bundle RACT admission:** recomputes net logical capacity from complete bundles
//!   governed by the scarcest component after real per-rank RACT grants and reserves, strictly
//!   before handing freed card VRAM to `#1520`.
//! - **Real OS/condvar progress driver:** drives `#1519::drive()` and all engines sharing
//!   `PortBudget` via `Condvar::wait_timeout` (never `wait_policy::Backoff`) under both
//!   `HostWait::Block` and `HostWait::Spin`.
//!
//! ## Scope (`#1521` PRs 1–4 — Landing 1 Foundation + Opted-In Shared Serving Hookup)
//!
//! PRs 1–3 under `#1521` landed the shared foundation (`PrefixCache` DMA pinning & exclusive
//! victim selection, checked-`u64` RACT net-bundle admission, unified `BackingVault` over
//! `HostDdr5Vault` + `#1519` `SparkRdmaVault`, atomic `MigrationTx`, Condvar `ProgressDriver`,
//! `KvTierCoordinator` orchestration, and declarative `FamilyPrefixCapabilities`).
//! PR 4 (`serve.rs`, `shared::qwen::scheduler`, `PrefixArgs`, `main.rs`) wires `KvTierRuntime`
//! into the opted-in shared serving loop (`KV_TIER=spark|host_ddr5`, default `off` with zero
//! overhead) with clean `ProgressDriverHandle` shutdown, Spark-first + DDR5 fallback eviction,
//! non-blocking returning restores, and end-to-end pure-CPU serving integration tests.

pub mod admission;
pub mod driver;
pub mod manager;
pub mod marks;
pub mod records;
pub mod serve;
pub mod tx;
pub mod vault;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod serve_tests;
#[cfg(test)]
mod scheduler_mark_tests;

pub use admission::{
    build_unqualified_work_warning, compute_spark_per_rank_leftover,
    evaluate_explicit_vault_bundles, plan_ract_bundles, reconcile_ract_then_handoff_to_experts,
    ComponentBundleAccounting, ComponentVaultSpec, ExpertHandoffRequest, ExpertHandoffResult,
    FamilyKvTierSpec, NetBundleAdmission, RactAdmissionOutcome, RactPartitionRequest,
    SparkLeftoverInput, SPARK_EXPERT_PULL_EXPORT_RING_BYTES, SPARK_EXPERT_PULL_REG_OVERHEAD_BYTES,
    SPARSE_KV_PAGING_AREA,
};
pub use driver::{
    DriverShutdownError, DriverStats, ProgressDriver, ProgressDriverHandle, ProgressParticipant,
    WakeSignal, DEFAULT_SHUTDOWN_TIMEOUT, MAX_DRIVER_TIMEOUT,
};
pub use manager::{
    ActiveEviction, CancelOutcome, CleanupPollReport, EvictOutcome, EvictRollbackKind,
    ExclusiveAccounting, KvTierConfig, KvTierCoordinator, RecordVaultedSnapshotError,
    RestoreAdmission, RestoreState, RestoringConversation, TierFailureReport, UnreleasedVaultSlot,
    VaultSlotBinding, VaultedSnapshot, VaultedUnit,
};
pub use marks::{
    desired_mark_slots_for_host_budget, partition_host_budget_with_marks, plan_kv_tier_host_vault,
    size_spark_mark_budget, InMemoryMarkSideVault, KvTierHostVaultPlan, KvTierHostVaultRequest,
    KvTierMarkSizingMode, MarkPayloadHandle, MarkSideVault, MarkVaultFault, MarkVaultStats,
    OwnedCudaMarkSideVault, SharedCudaMarkSideVault, AUTO_SPARK_MARK_MAX_BYTES,
    DEFAULT_MARK_SIZING_TOKENS, MARK_VAULT_ID,
};
pub use serve::{
    build_shared_kv_tier_runtime, build_shared_kv_tier_runtime_for_library,
    build_shared_kv_tier_runtime_with_plan, build_shared_kv_tier_runtime_with_spark,
    build_spark_kv_tier_runtime_with_engine, default_spark_vault_limits,
    verify_startup_allocation_receipts, verify_startup_allocation_receipts_against_plan,
    BeginRestoreOutcome, CudaPrefixHostVault, EvictStepResult, KvTierPageMapper, KvTierRuntime,
    KvTierServingStats, KvTierStartupReceiptReport, OwnedCudaPrefixHostVault,
    OwnedSparkServingVault, PrefixFamilyPageMapper, RestoreCompletion, SchedulerWakeParticipant,
    ServingVault, SharedHostDdr5Vault, SharedHostVaultParticipant, ShutdownReport,
    SparkKvTierFactoryConfig, SparkPrefixServingVault, StepProgressReport, VaultedPrefixMatch,
    VaultedSnapshotMeta,
};
pub use tx::{
    BackingTicket, ComponentLeg, ConsumerEventId, FrameFenceTracker, FramePinSet, LegOutcome,
    MigrationDirection, MigrationTx, MigrationTxState, TransportRetireOutcome,
};
pub use vault::{
    BackingVault, HostDdr5Vault, HostVaultFault, RemoteVaultCarrier, SparkPrefixVault,
    SparkRdmaVault, SparkVaultRegistry, VaultComponentGeometry, VaultFetchReq, VaultHandle,
    VaultStoreReq,
};

/// Operator-facing mode for `#1521` KV tiering.
///
/// Defaults to [`Self::Off`] so v10 placement plans, compiled programs, memory owners, and CUDA
/// graphs remain 100% unchanged until explicitly enabled.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum KvTierMode {
    #[default]
    Off,
    /// Spark `#1519` RDMA KV vault only (default second home on Spark clusters per `#48274`).
    Spark,
    /// Spark `#1519` RDMA KV vault primary with coordinator Host DDR5 pinned fallback within
    /// `HOST_CACHE_BYTES`.
    SparkDdr5,
    /// Host DDR5 pinned backing (within existing host allowance or explicit opt-in).
    HostDdr5,
}

impl KvTierMode {
    pub const fn is_enabled(self) -> bool {
        !matches!(self, Self::Off)
    }

    pub const fn uses_spark(self) -> bool {
        matches!(self, Self::Spark | Self::SparkDdr5)
    }

    pub const fn uses_host_ddr5(self) -> bool {
        matches!(self, Self::SparkDdr5 | Self::HostDdr5)
    }

    pub const fn backing_tier(self) -> Option<BackingTier> {
        match self {
            Self::Off => None,
            Self::Spark | Self::SparkDdr5 => Some(BackingTier::SparkRdma),
            Self::HostDdr5 => Some(BackingTier::HostDdr5),
        }
    }

    pub const fn fallback_tier(self) -> Option<BackingTier> {
        match self {
            Self::SparkDdr5 => Some(BackingTier::HostDdr5),
            Self::Off | Self::Spark | Self::HostDdr5 => None,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Spark => "spark",
            Self::SparkDdr5 => "spark_ddr5",
            Self::HostDdr5 => "host_ddr5",
        }
    }

    pub const fn into_plan_mode(self) -> cuteafd_core::prefix::KvTierPlanMode {
        match self {
            Self::Off => cuteafd_core::prefix::KvTierPlanMode::Off,
            Self::Spark => cuteafd_core::prefix::KvTierPlanMode::Spark,
            Self::SparkDdr5 => cuteafd_core::prefix::KvTierPlanMode::SparkDdr5,
            Self::HostDdr5 => cuteafd_core::prefix::KvTierPlanMode::HostDdr5,
        }
    }
}

/// Physical backing tier behind [`BackingVault`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BackingTier {
    /// Default second home on Spark-attached clusters (`#1519` `KvVaultTransport`).
    SparkRdma,
    /// Coordinator host pinned RAM (`ThpHostArena` / opt-in host budget).
    HostDdr5,
}

impl BackingTier {
    pub const fn label(self) -> &'static str {
        match self {
            Self::SparkRdma => "spark_rdma",
            Self::HostDdr5 => "host_ddr5",
        }
    }
}

/// Operational health of one backing tier.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TierHealth {
    Active,
    Down {
        quiescent: bool,
        reason: String,
    },
}

impl TierHealth {
    pub const fn is_active(&self) -> bool {
        matches!(self, Self::Active)
    }
}

/// Typed errors within `shared::kv_paging` (never `anyhow` inside core state machines).
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum KvPagingError {
    #[error("checked u64 arithmetic overflow in {0}")]
    Overflow(&'static str),

    #[error("invalid KV tiering configuration: {0}")]
    InvalidConfig(String),

    #[error(
        "incomplete native allocation unit: sealed_rows={sealed_rows} < native_unit_rows={native_unit_rows} (partial subpages never evict)"
    )]
    IncompleteNativeUnit {
        sealed_rows: u16,
        native_unit_rows: u16,
    },

    #[error("backing vault {vault_id} has no free slots")]
    VaultFull { vault_id: u32 },

    #[error("unknown backing vault {vault_id}")]
    UnknownVault { vault_id: u32 },

    #[error("backing tier {tier:?} is down (quiescent={quiescent}): {reason}")]
    TierDown {
        tier: BackingTier,
        quiescent: bool,
        reason: String,
    },

    #[error("KV vault operation rejected before posting: {0}")]
    Rejected(String),

    #[error("KV vault transport failed (DMA quiescent={quiescent}): {reason}")]
    Transport { quiescent: bool, reason: String },

    #[error("card frame ({frame}, gen={frame_gen}) is still pinned by active fences")]
    FramePinned { frame: u32, frame_gen: u64 },

    #[error(
        "card frame ({frame}, gen={frame_gen}) is permanently quarantined after unproven DMA drain"
    )]
    FrameQuarantined { frame: u32, frame_gen: u64 },

    #[error(
        "Landing 1 context ({requested_tokens} tokens) exceeds card hot pool ({hot_card_tokens} tokens); declined fail-closed"
    )]
    OversizedContext {
        requested_tokens: usize,
        hot_card_tokens: usize,
    },

    #[error("prefix cache error during KV tiering: {0}")]
    Prefix(String),

    #[error("KV tiering admission declined fail-closed: {0}")]
    AdmissionDeclined(String),
}
