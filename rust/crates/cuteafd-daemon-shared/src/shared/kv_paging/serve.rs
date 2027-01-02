//! Opted-In Shared Serving Runtime for `#1521` Landing 1 Exclusive Whole-Page KV Tiering.
//!
//! Wires [`KvTierCoordinator`], [`SparkVaultRegistry`] / [`HostDdr5Vault`], and
//! [`ProgressDriverHandle`] cleanly into the shared request scheduler
//! (`shared::qwen::scheduler::schedule`) with zero per-family copy-paste sprawl:
//!
//! - **Zero-overhead fast path:** when `KV_TIER=off` (default), no [`KvTierRuntime`] is
//!   constructed; when enabled and active + cached conversations fit on GPU (`pool.free() >= need`),
//!   [`KvTierRuntime::ensure_free_pages`] returns immediately with zero copy-out or vault work.
//! - **Pressure eviction -> Spark-first exclusive vaulting (+ optional DDR5 fallback):** under GPU
//!   KV pressure, selects inactive `sole_owner_pages` via `PrefixCache::freeing_victim_snapshot`,
//!   DMA-pins, copies to the primary Spark `#1519` vault first (falling back to DDR5 within
//!   `HOST_CACHE_BYTES` when Spark is full/down), confirms completion + fences, preserves exact
//!   retained logits/media/identity metadata, and frees GPU frames strictly after completion.
//! - **Non-blocking returning restore:** matches returning conversations against vaulted snapshots,
//!   checks the Landing 1 single-context card bound and v10 banker's rule (`KvReserve`) atomically,
//!   streams vaulted units non-blocking across steps with `ProgressDriverHandle` background wakeup
//!   and `UnreleasedVaultSlot` retry hygiene, deletes vault copies exclusively on `Ready`, and
//!   rolls back fail-closed on cancellation or error.
//! - **Clean teardown & tier-failure isolation:** drains/stops `ProgressDriverHandle` with bounded
//!   timeout on shutdown, reclaims vault slots and quiescent pages cleanly, isolates single-tier
//!   failures via `on_tier_failure`, and permanently quarantines unproven (`!quiescent`) frames.

mod record_step;

use super::admission::{
    plan_ract_bundles, ComponentVaultSpec, FamilyKvTierSpec as AdmissionFamilyKvTierSpec,
    RactAdmissionOutcome, RactPartitionRequest,
};
use super::driver::{
    DriverShutdownError, DriverStats, ProgressDriverHandle, ProgressParticipant, WakeSignal,
};
use super::manager::{
    CancelOutcome, CleanupPollReport, EvictOutcome, EvictRollbackKind, ExclusiveAccounting,
    KvTierConfig, KvTierCoordinator, RestoreAdmission, RestoreState, TierFailureReport,
    VaultedSnapshot,
};
use super::marks::{
    plan_kv_tier_host_vault, KvTierHostVaultPlan, KvTierHostVaultRequest, MarkPayloadHandle,
    MarkSideVault, MarkVaultStats, OwnedCudaMarkSideVault, RcCudaMarkSideVault,
    SharedCudaMarkSideVault, AUTO_SPARK_MARK_MAX_BYTES, DEFAULT_MARK_SIZING_TOKENS,
    KV_TIER_PINNED_CHUNK_CAP_BYTES, MARK_VAULT_ID,
};
use super::records::{poll_record_ticket, RecordFence, RecordHold, RecordRead, RecordScratch, RecordSelection};
use super::tx::{BackingTicket, ComponentLeg, ConsumerEventId, FramePinSet, StoreLegSpec};
use super::vault::{
    validate_fetch_request, validate_seal_request, BackingVault, HostDdr5Vault,
    RemoteVaultCarrier, SlotPool, SparkRdmaVault, SparkVaultRegistry, VaultComponentGeometry,
    VaultFetchReq, VaultHandle, VaultStoreReq,
};
use super::{BackingTier, KvPagingError, KvTierMode, TierHealth};
use crate::shared::memory::device::{Device, Stream as DeviceStream};
use crate::shared::prefix::cuda_copy::CudaCopyEngine;
use crate::shared::prefix::remote_copy::{
    ProducerReady, RemoteArenaCopyEngine, VaultLimits, VaultStatus,
};
use crate::shared::prefix::{HostCopyEngine, PrefixArgs};
use cuteafd_core::prefix::{kv_tier_unqualified_warning, KvTierEligibility, SnapshotKind};
use cuteafd_core::remote_arena::{KvBankPage, KvVaultLayout};
use cuteafd_core::PrefixIdentity;
use cuteafd_engine::media::MediaSpan;
use cuteafd_engine::prefix::{
    validate_family_kv_tier_spec, After, EntryId, Mark, MarkSlot, PageOwners, PrefixCache,
    PrefixFamily, RestoreContext, RestorePlan, SnapshotEntryMeta,
};
use cuteafd_engine::reserve::{Demand, DraftDemand, KvReserve, Lease};
use cuteafd_ffi::NativeLibrary;
use cuteafd_hostcache::copy::{CopyEngine, DeviceRange, Event, Stream};
use cuteafd_hostcache::pool::{HostChunk, HostRange, PinnedMemory};
use cuteafd_transport::remote_arena::{NativeRemoteArenaBackend, RemoteArenaBackend};
use cuteafd_transport::wait_policy::HostWait;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Object-safe serving vault seam bridging production [`PrefixCache`]-owned Spark engines
/// ([`SparkPrefixServingVault`]), standalone in-memory `#1519` Spark engines
/// ([`OwnedSparkServingVault`]), and Host DDR5 vaults ([`HostDdr5Vault`] /
/// [`SharedHostDdr5Vault`]) with zero `&mut PrefixCache` borrow conflicts.
pub trait ServingVault<E: CopyEngine, M = ()> {
    fn backing_tier(&self) -> BackingTier;

    fn access_vault(
        &mut self,
        cache: &mut PrefixCache<E, M>,
        f: &mut dyn FnMut(&mut dyn BackingVault),
    ) -> Result<(), KvPagingError>;

    /// Records any physical pinned/device/host allocations owned directly by this vault (outside
    /// `PrefixCache`'s `HostCopyEngine`, e.g. `OwnedCudaPrefixHostVault` fallback in `spark-ddr5`)
    /// into startup memory reconciliation (`other_bytes == 0`).
    fn allocation_receipts(
        &self,
        _inventory: &mut crate::shared::memory::receipts::Inventory<'_>,
        _name: &str,
    ) -> anyhow::Result<()> {
        Ok(())
    }
}

struct DynVaultHandle<'v, E: CopyEngine, M>(&'v mut dyn ServingVault<E, M>);

impl<E: CopyEngine, M> VaultHandle<E, M> for DynVaultHandle<'_, E, M> {
    fn with_vault<R>(
        &mut self,
        cache: &mut PrefixCache<E, M>,
        f: impl FnOnce(&mut dyn BackingVault) -> Result<R, KvPagingError>,
    ) -> Result<R, KvPagingError> {
        let mut f = Some(f);
        let mut out: Option<Result<R, KvPagingError>> = None;
        self.0.access_vault(cache, &mut |vault| {
            if let Some(call) = f.take() {
                out = Some(call(vault));
            }
        })?;
        out.unwrap_or_else(|| {
            Err(KvPagingError::InvalidConfig(
                "ServingVault::access_vault did not invoke callback".into(),
            ))
        })
    }
}

/// Production `#1519` Spark vault adapter borrowing the sole [`RemoteArenaCopyEngine`] retained
/// inside `PrefixCache<HostCopyEngine<'a>, M>` strictly inside each transport call.
pub struct SparkPrefixServingVault<'a> {
    registry: SparkVaultRegistry,
    producers: Vec<ProducerReady<'a>>,
}

impl<'a> SparkPrefixServingVault<'a> {
    pub fn new(registry: SparkVaultRegistry, producers: Vec<ProducerReady<'a>>) -> Self {
        Self {
            registry,
            producers,
        }
    }

    pub fn registry(&self) -> &SparkVaultRegistry {
        &self.registry
    }

    pub fn registry_mut(&mut self) -> &mut SparkVaultRegistry {
        &mut self.registry
    }
}

impl<'a, E, M> ServingVault<E, M> for SparkPrefixServingVault<'a>
where
    E: CopyEngine + RemoteVaultCarrier<'a, Backend = NativeRemoteArenaBackend>,
    M: Clone + Default,
{
    fn backing_tier(&self) -> BackingTier {
        BackingTier::SparkRdma
    }

    fn access_vault(
        &mut self,
        cache: &mut PrefixCache<E, M>,
        f: &mut dyn FnMut(&mut dyn BackingVault),
    ) -> Result<(), KvPagingError> {
        let engine = cache
            .host_engine_mut()
            .and_then(RemoteVaultCarrier::remote_engine_mut)
            .ok_or_else(|| {
                KvPagingError::InvalidConfig(
                    "PrefixCache does not own a RemoteArenaCopyEngine for Spark KV tiering".into(),
                )
            })?;
        let mut vault = SparkRdmaVault::new(engine, &mut self.registry, &self.producers);
        f(&mut vault);
        Ok(())
    }
}

/// Standalone `#1519` Spark vault owning a [`RemoteArenaCopyEngine`] (e.g. production or
/// in-memory `MockRemoteArenaBackend` Spark cluster), composable with any `PrefixCache<E, M>`.
pub struct OwnedSparkServingVault<'a, B: RemoteArenaBackend = NativeRemoteArenaBackend> {
    engine: RemoteArenaCopyEngine<'a, B>,
    registry: SparkVaultRegistry,
    producers: Vec<ProducerReady<'a>>,
}

impl<'a, B: RemoteArenaBackend> OwnedSparkServingVault<'a, B> {
    pub fn new(
        engine: RemoteArenaCopyEngine<'a, B>,
        registry: SparkVaultRegistry,
        producers: Vec<ProducerReady<'a>>,
    ) -> Self {
        Self {
            engine,
            registry,
            producers,
        }
    }

    pub fn engine(&self) -> &RemoteArenaCopyEngine<'a, B> {
        &self.engine
    }

    pub fn engine_mut(&mut self) -> &mut RemoteArenaCopyEngine<'a, B> {
        &mut self.engine
    }

    pub fn registry(&self) -> &SparkVaultRegistry {
        &self.registry
    }
}

impl<E: CopyEngine, M, B: RemoteArenaBackend> ServingVault<E, M> for OwnedSparkServingVault<'_, B> {
    fn backing_tier(&self) -> BackingTier {
        BackingTier::SparkRdma
    }

    fn access_vault(
        &mut self,
        _cache: &mut PrefixCache<E, M>,
        f: &mut dyn FnMut(&mut dyn BackingVault),
    ) -> Result<(), KvPagingError> {
        let mut vault = SparkRdmaVault::new(&mut self.engine, &mut self.registry, &self.producers);
        f(&mut vault);
        Ok(())
    }

    fn allocation_receipts(
        &self,
        inventory: &mut crate::shared::memory::receipts::Inventory<'_>,
        name: &str,
    ) -> anyhow::Result<()> {
        self.engine.allocation_receipts(inventory, name)
    }
}

impl<E: CopyEngine, M> ServingVault<E, M> for HostDdr5Vault {
    fn backing_tier(&self) -> BackingTier {
        BackingVault::tier(self)
    }

    fn access_vault(
        &mut self,
        _cache: &mut PrefixCache<E, M>,
        f: &mut dyn FnMut(&mut dyn BackingVault),
    ) -> Result<(), KvPagingError> {
        f(self);
        Ok(())
    }
}

/// Thread-safe wrapper around [`HostDdr5Vault`] that serves BOTH as a [`ServingVault`] on the
/// scheduler thread AND as a [`ProgressParticipant`] driven on the background
/// [`ProgressDriverHandle`] OS thread (waking an idle scheduler via `tokio::sync::Notify`
/// whenever background tickets make progress).
#[derive(Clone)]
pub struct SharedHostDdr5Vault {
    inner: Arc<Mutex<HostDdr5Vault>>,
    tier: BackingTier,
}

impl SharedHostDdr5Vault {
    pub fn new(vault: HostDdr5Vault) -> Self {
        let tier = BackingVault::tier(&vault);
        Self {
            inner: Arc::new(Mutex::new(vault)),
            tier,
        }
    }

    pub fn shared(&self) -> Arc<Mutex<HostDdr5Vault>> {
        Arc::clone(&self.inner)
    }

    /// Creates a [`ProgressParticipant`] that drives this vault on the background
    /// [`ProgressDriverHandle`] thread and notifies `scheduler_wakeup` on progress.
    pub fn progress_participant(
        &self,
        name: impl Into<String>,
        scheduler_wakeup: Arc<tokio::sync::Notify>,
    ) -> SharedHostVaultParticipant {
        SharedHostVaultParticipant {
            name: name.into(),
            vault: Arc::clone(&self.inner),
            scheduler_wakeup,
        }
    }
}

impl<E: CopyEngine, M> ServingVault<E, M> for SharedHostDdr5Vault {
    fn backing_tier(&self) -> BackingTier {
        self.tier
    }

    fn access_vault(
        &mut self,
        _cache: &mut PrefixCache<E, M>,
        f: &mut dyn FnMut(&mut dyn BackingVault),
    ) -> Result<(), KvPagingError> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        f(&mut *guard);
        Ok(())
    }
}

/// Background [`ProgressParticipant`] driving a [`SharedHostDdr5Vault`] on
/// [`ProgressDriverHandle`]'s dedicated OS/Condvar thread.
pub struct SharedHostVaultParticipant {
    name: String,
    vault: Arc<Mutex<HostDdr5Vault>>,
    scheduler_wakeup: Arc<tokio::sync::Notify>,
}

impl ProgressParticipant for SharedHostVaultParticipant {
    fn name(&self) -> &str {
        &self.name
    }

    fn drive(&mut self) -> Result<bool, KvPagingError> {
        let mut guard = self.vault.lock().unwrap_or_else(|e| e.into_inner());
        let had_pending = guard.has_pending_work();
        if !had_pending {
            return Ok(false);
        }
        guard.drive()?;
        let still_pending = guard.has_pending_work();
        drop(guard);
        // Notify the scheduler whenever a drive round ran so newly-completed tickets wake an
        // idle scheduler immediately (and paced multi-drive tickets continue progressing).
        self.scheduler_wakeup.notify_one();
        Ok(!still_pending)
    }

    fn has_work_or_credits(&self) -> bool {
        let guard = self.vault.lock().unwrap_or_else(|e| e.into_inner());
        guard.has_pending_work()
    }
}

/// Lightweight [`ProgressParticipant`] for scheduler-thread-bound (`!Send`) vaults (such as
/// `#1519` `RemoteArenaCopyEngine`), waking the scheduler thread via `tokio::sync::Notify` at
/// `ProgressDriverHandle`'s `Condvar::wait_timeout` cadence whenever `pending_work` is set and
/// parking on `Condvar::wait_idle` when idle (zero spinning).
pub struct SchedulerWakeParticipant {
    name: String,
    pending_work: Arc<AtomicBool>,
    scheduler_wakeup: Arc<tokio::sync::Notify>,
}

impl SchedulerWakeParticipant {
    pub fn new(
        name: impl Into<String>,
        pending_work: Arc<AtomicBool>,
        scheduler_wakeup: Arc<tokio::sync::Notify>,
    ) -> Self {
        Self {
            name: name.into(),
            pending_work,
            scheduler_wakeup,
        }
    }
}

impl ProgressParticipant for SchedulerWakeParticipant {
    fn name(&self) -> &str {
        &self.name
    }

    fn drive(&mut self) -> Result<bool, KvPagingError> {
        if !self.pending_work.load(Ordering::Acquire) {
            return Ok(false);
        }
        self.scheduler_wakeup.notify_one();
        // Return Ok(false) so ProgressDriverHandle paces via Condvar::wait_timeout instead of
        // tight-looping until the scheduler clears `pending_work`.
        Ok(false)
    }

    fn has_work_or_credits(&self) -> bool {
        self.pending_work.load(Ordering::Acquire)
    }
}

/// Family-specific data mapper translating `PrefixCache` physical page IDs into per-tier
/// [`StoreLegSpec`] / [`VaultStoreReq`] / [`VaultFetchReq`] descriptors (pure data geometry;
/// zero policy or lifecycle ownership).
pub trait KvTierPageMapper {
    /// Static component leg specifications for ONE complete native allocation unit on `tier`.
    fn store_leg_specs(&self, tier: BackingTier) -> &[StoreLegSpec];

    /// Builds per-leg [`VaultStoreReq`]s copying `unit_pages` (one complete native unit's
    /// `PrefixCache` physical page IDs) into reserved destination `legs` on `tier`.
    fn build_store_reqs(
        &mut self,
        tier: BackingTier,
        unit_pages: &[u32],
        legs: &[ComponentLeg],
    ) -> Vec<VaultStoreReq>;

    /// Builds per-leg [`VaultFetchReq`]s restoring vaulted unit `unit_idx` from `legs` into
    /// destination card `frames` (`(page_id, frame_gen)`) on `tier`.
    fn build_fetch_reqs(
        &mut self,
        tier: BackingTier,
        unit_idx: usize,
        frames: &[(u32, u64)],
        legs: &[ComponentLeg],
    ) -> Vec<VaultFetchReq>;
}

/// Non-KV snapshot metadata preserved alongside a [`VaultedSnapshot`] so restored returning
/// conversations preserve exact retained logits, media spans, record format identity, and
/// family-specific compatibility metadata.
#[derive(Clone)]
pub struct VaultedSnapshotMeta<M = ()> {
    pub kind: SnapshotKind,
    pub original_tokens_len: usize,
    /// Exact vaulted token frontier length (equals `original_tokens_len` for mark-bearing exact
    /// snapshots, or `floor(original_tokens_len / native_unit_rows) * native_unit_rows` for
    /// mark-free whole-unit snapshots). Preserved across detached unreleased-slot retries.
    pub vaulted_tokens_len: Option<usize>,
    pub after: After,
    pub media: Vec<MediaSpan>,
    pub identity: PrefixIdentity,
    pub session: Option<String>,
    pub family_meta: M,
    pub approximate_from: Option<usize>,
    /// True whenever the family requires positional marks (`layout.mark_bytes > 0`), including
    /// entries whose mark was dropped/reaped (pages alone cannot synthesize an exact restore).
    pub requires_positional_mark: bool,
}

impl<M> From<SnapshotEntryMeta<M>> for VaultedSnapshotMeta<M> {
    fn from(entry: SnapshotEntryMeta<M>) -> Self {
        Self {
            kind: entry.kind,
            original_tokens_len: entry.tokens_len,
            vaulted_tokens_len: None,
            after: entry.after,
            media: entry.media,
            identity: entry.identity,
            session: entry.session,
            family_meta: entry.family_meta,
            approximate_from: entry.approximate_from,
            requires_positional_mark: entry.requires_positional_mark,
        }
    }
}

/// Result of matching a returning prompt against vaulted snapshots.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VaultedPrefixMatch {
    pub snapshot_id: u64,
    pub tier: BackingTier,
    pub kind: SnapshotKind,
    pub resume: usize,
    pub units: usize,
    pub exact_whole_prompt: bool,
}

/// Outcome of [`KvTierRuntime::ensure_free_pages`] under GPU KV pressure.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EvictStepResult {
    /// Card already had `>= needed_pages` free (zero copy-out fast path) or reached it cleanly.
    Sufficient,
    /// Multi-unit eviction made step-bounded progress (`max_evict_units_per_step`) and will
    /// resume on the next scheduler tick without blocking active decode.
    InProgress,
    /// No inactive `sole_owner_pages` snapshot exists (running requests are never evicted).
    NoEvictableVictim,
    /// Eviction rolled back cleanly (source remains valid on card).
    RolledBack { reason: String },
}

/// Completed or failed restore event emitted by [`KvTierRuntime::poll_and_step`].
#[derive(Clone)]
pub enum RestoreCompletion<M = ()> {
    Ready {
        conversation_id: u64,
        snapshot_id: u64,
        tier: BackingTier,
        resume: usize,
        meta: Option<VaultedSnapshotMeta<M>>,
    },
    Failed {
        conversation_id: u64,
        snapshot_id: u64,
        tier: BackingTier,
        quiescent: bool,
        reason: String,
    },
}

/// Summary of one non-blocking scheduler-tick progression pass.
pub struct StepProgressReport<M = ()> {
    pub cleanup: CleanupPollReport,
    pub retried_unreleased_slots: usize,
    pub completions: Vec<RestoreCompletion<M>>,
    /// State slots previously parked in `pending_cleanup` after cancellation that are now proven
    /// drained and recyclable.
    pub released_state_slots: Vec<i32>,
    /// True when Step 2 of `poll_and_step` executed this tick's bounded eviction step (so the
    /// scheduler enforces at most one bounded eviction step per tick across `poll_and_step`,
    /// `ensure_capture_room`, and `step_capture_headroom`).
    pub eviction_stepped: bool,
    /// Non-fatal incremental eviction error recorded without discarding released slots or
    /// skipping active restore progression on this tick (Review #5381 I5/I9).
    pub eviction_error: Option<String>,
}

impl<M> Default for StepProgressReport<M> {
    fn default() -> Self {
        Self {
            cleanup: CleanupPollReport::default(),
            retried_unreleased_slots: 0,
            completions: Vec::new(),
            released_state_slots: Vec::new(),
            eviction_stepped: false,
            eviction_error: None,
        }
    }
}

/// Summary returned by [`KvTierRuntime::shutdown`] on engine teardown.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShutdownReport {
    pub driver_stats: Option<DriverStats>,
    pub driver_timed_out_non_quiescent: bool,
    pub released_vaulted_snapshots: usize,
    pub pending_cleanup_remaining: usize,
    pub unreleased_vault_slots_remaining: usize,
    pub accounting: ExclusiveAccounting,
}

/// Snapshot of live KV tiering telemetry exposed to `/v1/stats` and integration tests.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct KvTierServingStats {
    pub mode: KvTierMode,
    pub primary_tier: Option<BackingTier>,
    pub fallback_tier: Option<BackingTier>,
    pub primary_active: bool,
    pub fallback_active: bool,
    /// True once newly started evictions/stores to the primary tier have been halted for this
    /// `KvTierRuntime` instance's lifetime after a detached vault slot exhausted bounded release
    /// retries (any already in-flight incremental eviction step continues on its locked tier
    /// unless the tier goes `Down`; existing vaulted snapshots and active restores remain intact).
    pub primary_eviction_halted: bool,
    /// True once newly started evictions/stores to the fallback tier have been halted for this
    /// `KvTierRuntime` instance's lifetime.
    pub fallback_eviction_halted: bool,
    pub vaulted_snapshots: usize,
    pub restoring_conversations: usize,
    pub pending_cleanup: usize,
    pub unreleased_vault_slots: usize,
    /// Count of detached unreleased vault slots abandoned after exhausting bounded release
    /// retries (Review #5389 #2 / #5393 #1-#2/N1). Monotonic over the lifetime of this
    /// `KvTierRuntime` instance (resets if the runtime is rebuilt). Abandoned vault-slot capacity
    /// may remain lost for this runtime's lifetime; whenever incremented, newly started
    /// evictions/stores to the offending tier are halted so further vault allocation is strictly
    /// bounded without dropping healthy vaulted snapshots or failing active restores.
    pub abandoned_vault_slots: u64,
    pub quarantined_frames: usize,
    pub quarantined_buffers: usize,
    pub accounting: ExclusiveAccounting,
    pub marks: Option<MarkVaultStats>,
    /// Count of continuing-request prompt / prefill-checkpoint captures dropped after eviction
    /// stayed in progress past `capture_reach` or request retirement.
    pub prompt_captures_skipped_blocked: u64,
    /// Count of deferred retiring captures dropped under genuine KV page pressure to unblock
    /// stalled live requests without deadlock-breaking them.
    pub deferred_captures_dropped_pressure: u64,
    /// Peak number of bounded eviction steps executed within any single scheduler tick (`<= 1`).
    pub max_eviction_steps_per_tick: u64,
    pub shutdown_completed: bool,
}

/// Maximum bounded retries for a detached [`super::UnreleasedVaultSlot`] whose
/// `BackingVault::release_slot` keeps failing before abandoning it with an error log so
/// housekeeping cannot spin forever (Review #5381 I16).
const MAX_UNRELEASED_SLOT_RETRIES: u32 = 16;

/// Maximum accumulated non-progressing/rolled-back eviction ticks (without completing a victim
/// eviction or freeing a GPU `MarkArena` staging slot) before falling back to
/// `PrefixCache::take_staging_mark_slot` (prevents livelock if an async backing vault repeatedly
/// rolls back — including after partial multi-unit progress — without going `Down`).
pub(super) const MAX_MARK_SLOT_EVICT_STALLS: u32 = 8;

/// Maximum consecutive transient store failures (`RolledBack` or non-`TierDown`/non-`Transport`
/// store/mark-capture errors while the backing vault stays `Active`) per card snapshot before
/// dropping that blocked inactive card snapshot cleanly so waiting requests are never stalled
/// indefinitely (`#1521`, Claude `#53988` `[NIT] 6`, `#5651` `[NIT] 1–4`).
pub(super) const MAX_EVICT_STORE_FAILURES: u32 = 3;

/// Classifies whether an eviction rollback is a non-fault card-side race (so it must NOT consume
/// per-snapshot [`MAX_EVICT_STORE_FAILURES`] retry budget).
///
/// Prefers the typed [`EvictRollbackKind::CardRace`] reported by [`KvTierCoordinator`], plus
/// explicit guards for protected `keep` anchors (`#1622`), entries already gone from the card
/// cache, and missing-anchor rollbacks.
pub(super) fn is_card_race_rollback(
    kind: EvictRollbackKind,
    attempt_entry_id: Option<EntryId>,
    keep: Option<EntryId>,
    entry_gone: bool,
    reason: &str,
) -> bool {
    kind == EvictRollbackKind::CardRace
        || (attempt_entry_id.is_some() && attempt_entry_id == keep)
        || entry_gone
        || reason.contains("anchor")
}

/// Completed mark-bearing vaulted restore parked across `poll_and_step` ticks while bounded
/// per-tick eviction (`<= max_evict_units_per_step` units/tick) frees a GPU `MarkArena` staging
/// slot (Review #5446 `[IMPORTANT]`).
struct PendingReadyMarkRestore<M> {
    snapshot_id: u64,
    tier: BackingTier,
    resume: usize,
    meta: Option<VaultedSnapshotMeta<M>>,
    mark_handle: MarkPayloadHandle,
}

/// Complete opted-in `#1521` Landing 1 serving runtime owned by the shared scheduler loop.
pub struct KvTierRuntime<'a, E: CopyEngine = HostCopyEngine<'a>, M: Clone + Default = ()> {
    coordinator: KvTierCoordinator,
    primary: Box<dyn ServingVault<E, M> + 'a>,
    fallback: Option<Box<dyn ServingVault<E, M> + 'a>>,
    mark_vault: Option<Box<dyn MarkSideVault<E, M> + 'a>>,
    mapper: Box<dyn KvTierPageMapper + 'a>,
    driver: Option<ProgressDriverHandle>,
    wake: WakeSignal,
    scheduler_wakeup: Arc<tokio::sync::Notify>,
    pending_work: Arc<AtomicBool>,
    meta: BTreeMap<u64, VaultedSnapshotMeta<M>>,
    active_eviction_meta: Option<(EntryId, VaultedSnapshotMeta<M>)>,
    /// Host positional-mark handles linked 1:1 to live vaulted `snapshot_id`s.
    vaulted_marks: BTreeMap<u64, MarkPayloadHandle>,
    /// Host positional-mark handle captured for the currently in-flight `ActiveEviction`.
    active_eviction_mark: Option<(EntryId, MarkSlot, MarkPayloadHandle)>,
    /// Completed mark-bearing restores deferred across `poll_and_step` ticks while `MarkArena` is
    /// full and bounded eviction (`<= max_evict_units_per_step` units/tick) frees a GPU staging
    /// `MarkSlot` (keyed by `conversation_id`). Released atomically on promotion, cancel, or
    /// shutdown.
    pending_ready_mark_restores: BTreeMap<u64, PendingReadyMarkRestore<M>>,
    /// Accumulated non-progressing/rolled-back eviction ticks while `pending_ready_mark_restores`
    /// is non-empty and `mark_arena_free() == 0` (bounded by [`MAX_MARK_SLOT_EVICT_STALLS`]).
    /// Resets only on completed eviction (`Progressed`) or queue drain; advancing multi-unit
    /// `InProgress` ticks are neutral so healthy evictions are never penalized while rollbacks
    /// accumulate across restarts (Review #5453).
    mark_slot_evict_stalls: u32,
    /// Consecutive transient store/mark-capture failures per card snapshot `EntryId` while the
    /// backing vault stays `Active` (bounded by [`MAX_EVICT_STORE_FAILURES`]). Entries are removed
    /// on `MovedToVault` / `DroppedCleanly` / card disappearance, and the map clears on tier
    /// failover/halt so one victim's failures never drop a different victim on its first failure
    /// (`#1521`, Claude `#5651` `[NIT] 1`).
    evict_store_failures: BTreeMap<EntryId, u32>,
    /// Host positional-mark handle handed from `poll_and_step` (`Ready`) to `apply_ready_restore`
    /// (keyed by `conversation_id`). Released atomically on apply, cancel, disconnect, or shutdown.
    ready_restore_marks: BTreeMap<u64, MarkPayloadHandle>,
    /// Outlives coordinator completion until the placement is applied, cancelled or retired.
    shared_restore_prefixes: BTreeMap<u64, (usize, BackingTier)>,
    /// State slots whose restore cancellation is parked in `pending_cleanup`, paired with their
    /// exact `(page, generation)` frames so reconciliation checks coordinator state directly
    /// (immune to one-shot `poll_cleanup` consumption by evictions or tier failures!).
    pending_slot_releases: BTreeMap<u64, (i32, Vec<(u32, u64)>)>,
    /// State slots permanently unavailable due to unproven DMA quarantine (Review #5381 I17).
    quarantined_state_slots: BTreeSet<i32>,
    /// Bounded retry counter per detached unreleased vault slot `(tier, vault_id, slot, gen)`.
    unreleased_slot_retries: BTreeMap<(BackingTier, u32, u32, u64), u32>,
    /// Tiers halted for NEWLY STARTED evictions/stores for the lifetime of this `KvTierRuntime`
    /// instance after abandoning a permanently wedged detached vault slot (Review #5393 #1-#2 /
    /// #51797). An already in-flight incremental `ActiveEviction` continues on its locked tier
    /// unless that tier goes `Down`; existing vaulted snapshots and in-flight restores remain
    /// intact; newly started evictions spill to any remaining healthy non-halted tier or drop
    /// cleanly on card while strictly bounding further vault allocation (abandoned slot capacity
    /// may remain lost for the runtime's lifetime).
    eviction_halted_tiers: BTreeSet<BackingTier>,
    /// Count of detached unreleased vault slots abandoned after `MAX_UNRELEASED_SLOT_RETRIES`.
    /// Monotonic over the lifetime of this `KvTierRuntime` instance (resets if rebuilt).
    abandoned_vault_slots: u64,
    max_poll_rounds_per_step: usize,
    next_conversation_id: u64,
    next_step_id: u64,
    record_hold: Option<RecordHold>,
    record_quarantined: bool,
    prompt_captures_skipped_blocked: u64,
    deferred_captures_dropped_pressure: u64,
    eviction_steps_this_tick: u64,
    max_eviction_steps_per_tick: u64,
    telemetry: Option<Arc<Mutex<KvTierServingStats>>>,
    shutdown_done: bool,
}

impl<'a, E: CopyEngine, M: Clone + Default> KvTierRuntime<'a, E, M> {
    /// Constructs a validated [`KvTierRuntime`].
    ///
    /// Fails closed if `config.mode` is [`KvTierMode::Off`], if `primary.backing_tier()` disagrees with
    /// `config.mode`, or if `fallback` duplicates `primary.backing_tier()`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        config: KvTierConfig,
        primary: Box<dyn ServingVault<E, M> + 'a>,
        fallback: Option<Box<dyn ServingVault<E, M> + 'a>>,
        mapper: Box<dyn KvTierPageMapper + 'a>,
        driver: Option<ProgressDriverHandle>,
        wake: WakeSignal,
        scheduler_wakeup: Arc<tokio::sync::Notify>,
        pending_work: Arc<AtomicBool>,
    ) -> Result<Self, KvPagingError> {
        let Some(expected_tier) = config.mode.backing_tier() else {
            return Err(KvPagingError::InvalidConfig(
                "KvTierRuntime requires an enabled KvTierMode (Spark, SparkDdr5, or HostDdr5)".into(),
            ));
        };
        if primary.backing_tier() != expected_tier {
            return Err(KvPagingError::InvalidConfig(format!(
                "KvTierRuntime primary vault tier {:?} does not match configured mode {:?}",
                primary.backing_tier(),
                config.mode
            )));
        }
        if config.mode == KvTierMode::SparkDdr5 {
            match fallback.as_ref().map(|f| f.backing_tier()) {
                Some(BackingTier::HostDdr5) => {}
                other => {
                    return Err(KvPagingError::InvalidConfig(format!(
                        "KvTierMode::SparkDdr5 requires a HostDdr5 fallback vault (got {other:?})"
                    )));
                }
            }
        }
        if let Some(fb) = &fallback {
            if fb.backing_tier() == primary.backing_tier() {
                return Err(KvPagingError::InvalidConfig(format!(
                    "KvTierRuntime fallback vault tier {:?} must differ from primary tier",
                    fb.backing_tier()
                )));
            }
        }
        Ok(Self {
            coordinator: KvTierCoordinator::new(config),
            primary,
            fallback,
            mark_vault: None,
            mapper,
            driver,
            wake,
            scheduler_wakeup,
            pending_work,
            meta: BTreeMap::new(),
            active_eviction_meta: None,
            vaulted_marks: BTreeMap::new(),
            active_eviction_mark: None,
            pending_ready_mark_restores: BTreeMap::new(),
            mark_slot_evict_stalls: 0,
            evict_store_failures: BTreeMap::new(),
            ready_restore_marks: BTreeMap::new(),
            shared_restore_prefixes: BTreeMap::new(),
            pending_slot_releases: BTreeMap::new(),
            quarantined_state_slots: BTreeSet::new(),
            unreleased_slot_retries: BTreeMap::new(),
            eviction_halted_tiers: BTreeSet::new(),
            abandoned_vault_slots: 0,
            max_poll_rounds_per_step: 8,
            next_conversation_id: 1,
            next_step_id: 1,
            record_hold: None,
            record_quarantined: false,
            prompt_captures_skipped_blocked: 0,
            deferred_captures_dropped_pressure: 0,
            eviction_steps_this_tick: 0,
            max_eviction_steps_per_tick: 0,
            telemetry: None,
            shutdown_done: false,
        })
    }

    /// Attaches a bounded host [`MarkSideVault`] storing vaulted positional marks (and any BMS
    /// open-page rows carried inside them) strictly within `HOST_CACHE_BYTES`.
    pub fn with_mark_vault(mut self, mark_vault: Box<dyn MarkSideVault<E, M> + 'a>) -> Self {
        self.mark_vault = Some(mark_vault);
        self.publish_telemetry();
        self
    }

    pub fn mark_vault_stats(&self) -> Option<MarkVaultStats> {
        self.mark_vault.as_ref().map(|v| v.stats())
    }

    pub fn with_max_poll_rounds_per_step(mut self, rounds: usize) -> Self {
        self.max_poll_rounds_per_step = rounds.max(1);
        self
    }

    /// Attaches an external observer handle updated on every progression and shutdown step
    /// (useful for deterministic serving telemetry assertions).
    pub fn with_telemetry_observer(mut self, observer: Arc<Mutex<KvTierServingStats>>) -> Self {
        self.telemetry = Some(observer);
        self.publish_telemetry();
        self
    }

    pub fn mode(&self) -> KvTierMode {
        self.coordinator.config().mode
    }

    pub fn coordinator(&self) -> &KvTierCoordinator {
        &self.coordinator
    }

    pub fn coordinator_mut(&mut self) -> &mut KvTierCoordinator {
        &mut self.coordinator
    }

    pub fn wake_signal(&self) -> &WakeSignal {
        &self.wake
    }

    pub fn scheduler_wakeup(&self) -> Arc<tokio::sync::Notify> {
        Arc::clone(&self.scheduler_wakeup)
    }

    /// True if ANY KV tier work (including background housekeeping such as unreleased vault slot
    /// retries) is pending.
    pub fn has_active_work(&self) -> bool {
        self.record_hold.is_some() || self.has_driver_work()
    }

    fn has_driver_work(&self) -> bool {
        self.has_cancelled_records()
            || self.has_blocking_page_work()
            || self.coordinator.pending_cleanup_count() > 0
            || self.coordinator.unreleased_vault_slot_count() > 0
    }

    /// True ONLY for work that holds live GPU card pages or can unblock a waiting admission
    /// (active restores, ready mark-bearing restores waiting for a GPU staging `MarkSlot`, active
    /// eviction, or cleanup batches holding card pages). Excludes detached
    /// `unreleased_vault_slots` so wedged vault slot release retries can never hang
    /// `DeferredAdmission` or block clean scheduler shutdown (Review #5381 I16).
    pub fn has_blocking_work(&self) -> bool {
        self.record_hold.is_some() || self.has_blocking_page_work()
    }

    fn has_cancelled_records(&self) -> bool {
        matches!(self.record_hold.as_ref().map(|h| h.fence), Some(RecordFence::Cancelled(_)))
    }

    fn has_blocking_page_work(&self) -> bool {
        !self.coordinator.active_restore_ids().is_empty()
            || !self.pending_ready_mark_restores.is_empty()
            || self.coordinator.active_eviction().is_some()
            || self.coordinator.pending_cleanup_holding_card_pages_count() > 0
            || self
                .coordinator
                .restoring_conversations()
                .values()
                .any(|c| matches!(c.state, RestoreState::Failed { .. }))
    }

    /// Number of completed mark-bearing restores currently waiting across ticks for bounded
    /// per-tick eviction to free a GPU `MarkArena` staging slot.
    pub fn pending_ready_mark_restore_count(&self) -> usize {
        self.pending_ready_mark_restores.len()
    }

    #[cfg(test)]
    pub(super) fn mark_slot_evict_stalls(&self) -> u32 {
        self.mark_slot_evict_stalls
    }

    #[cfg(test)]
    pub(super) fn evict_store_failure_count(&self, entry_id: EntryId) -> u32 {
        self.evict_store_failures
            .get(&entry_id)
            .copied()
            .unwrap_or(0)
    }

    #[cfg(test)]
    pub(super) fn evict_store_failures_len(&self) -> usize {
        self.evict_store_failures.len()
    }

    fn prune_stale_evict_store_failures(&mut self, cache: &PrefixCache<E, M>) {
        self.evict_store_failures
            .retain(|&id, _| cache.snapshot_entry_meta(id).is_some());
    }

    fn has_active_mark_bearing_restore(&self, cache: &PrefixCache<E, M>) -> bool {
        self.coordinator
            .restoring_conversations()
            .values()
            .any(|c| {
                c.state == RestoreState::Restoring
                    && (cache.layout().mark_bytes > 0
                        || self
                            .meta
                            .get(&c.snapshot_id)
                            .is_some_and(|m| m.requires_positional_mark))
            })
    }

    fn needs_staging_mark_room(&self, cache: &PrefixCache<E, M>) -> bool {
        cache.layout().mark_bytes > 0
            && cache.mark_arena_slots() > 0
            && cache.mark_arena_free() == 0
            && self
                .mark_vault
                .as_ref()
                .is_some_and(|mv| mv.health().is_active())
            && (!self.pending_ready_mark_restores.is_empty()
                || self.has_active_mark_bearing_restore(cache))
    }

    /// Number of scheduler state slots currently held in `pending_cleanup` awaiting proven DMA
    /// drain before being returned via [`StepProgressReport::released_state_slots`].
    pub fn pending_slot_release_count(&self) -> usize {
        self.pending_slot_releases.len()
    }

    /// Records a scheduler state slot as permanently quarantined after unproven DMA failure
    /// (Review #5381 I17) so admission concurrency accounting never loses track of it.
    pub fn record_quarantined_state_slot(&mut self, slot: i32) {
        if slot >= 0 {
            self.quarantined_state_slots.insert(slot);
        }
    }

    /// Number of scheduler state slots permanently quarantined due to unproven DMA failures.
    pub fn quarantined_state_slot_count(&self) -> usize {
        self.quarantined_state_slots.len()
    }

    /// Total scheduler state slots currently unavailable to `free_slots` (both draining cleanup
    /// slots and permanently quarantined slots).
    pub fn unavailable_state_slot_count(&self) -> usize {
        self.pending_slot_releases.len() + self.quarantined_state_slots.len()
    }

    /// Count of detached unreleased vault slots abandoned after exhausting bounded release
    /// retries (Review #5389 #2 / #5393 N1). Monotonic over the lifetime of this `KvTierRuntime`
    /// instance (resets if the runtime is rebuilt).
    pub fn abandoned_vault_slots(&self) -> u64 {
        self.abandoned_vault_slots
    }

    /// True if newly started evictions/stores to `tier` have been halted for this runtime's
    /// lifetime after abandoning a permanently wedged detached vault slot (Review #5393 #1-#2 /
    /// #51797). Halting does not abort an already in-flight incremental eviction step; abandoned
    /// vault-slot capacity may remain lost for this runtime's lifetime while strictly bounding
    /// further allocation on `tier`.
    pub fn is_eviction_halted(&self, tier: BackingTier) -> bool {
        self.eviction_halted_tiers.contains(&tier)
    }

    fn tier_accepts_evictions(&self, tier: BackingTier) -> bool {
        self.coordinator.tier_health(tier).is_active() && !self.eviction_halted_tiers.contains(&tier)
    }

    /// Resets the per-tick bounded eviction step counter at the start of a scheduler loop tick.
    pub fn begin_scheduler_tick(&mut self) {
        self.eviction_steps_this_tick = 0;
    }

    /// Records a prompt or prefill-checkpoint capture skipped because KV-tier eviction remained in
    /// progress past `capture_reach` or retirement.
    pub fn record_prompt_capture_skipped_blocked(&mut self) {
        self.prompt_captures_skipped_blocked =
            self.prompt_captures_skipped_blocked.saturating_add(1);
        self.publish_telemetry();
    }

    /// Records a deferred retiring capture dropped under genuine KV page pressure to unblock a
    /// stalled live request.
    pub fn record_deferred_capture_dropped_pressure(&mut self) {
        self.deferred_captures_dropped_pressure =
            self.deferred_captures_dropped_pressure.saturating_add(1);
        self.publish_telemetry();
    }

    /// True when a background `ProgressDriverHandle` is attached and the active eviction or a
    /// cancelled restore holding card pages is parked waiting on an in-flight async wire transfer
    /// (so an otherwise idle scheduler sleeps on `scheduler_wakeup` rather than spinning).
    pub fn has_parked_driver_work(&self) -> bool {
        self.driver.is_some()
            && (self.has_cancelled_records()
                || self.coordinator.active_eviction().is_some_and(|a| a.inflight_tx.is_some())
                || self.coordinator.pending_cleanup_holding_card_pages_count() > 0)
    }

    pub fn stats_snapshot(&self) -> KvTierServingStats {
        let primary_tier = self.primary.backing_tier();
        let fallback_tier = self.fallback.as_ref().map(|f| f.backing_tier());
        KvTierServingStats {
            mode: self.coordinator.config().mode,
            primary_tier: Some(primary_tier),
            fallback_tier,
            primary_active: self.coordinator.tier_health(primary_tier).is_active(),
            fallback_active: fallback_tier
                .is_some_and(|t| self.coordinator.tier_health(t).is_active()),
            primary_eviction_halted: self.eviction_halted_tiers.contains(&primary_tier),
            fallback_eviction_halted: fallback_tier
                .is_some_and(|t| self.eviction_halted_tiers.contains(&t)),
            vaulted_snapshots: self.coordinator.vaulted_snapshots().len(),
            restoring_conversations: self.coordinator.active_restore_ids().len()
                + self.pending_ready_mark_restores.len(),
            pending_cleanup: self.coordinator.pending_cleanup_count(),
            unreleased_vault_slots: self.coordinator.unreleased_vault_slot_count(),
            abandoned_vault_slots: self.abandoned_vault_slots,
            quarantined_frames: self.coordinator.fences().quarantined_frame_count(),
            quarantined_buffers: self.coordinator.fences().quarantined_buffer_count(),
            accounting: self.coordinator.accounting(),
            marks: self.mark_vault.as_ref().map(|v| v.stats()),
            prompt_captures_skipped_blocked: self.prompt_captures_skipped_blocked,
            deferred_captures_dropped_pressure: self.deferred_captures_dropped_pressure,
            max_eviction_steps_per_tick: self.max_eviction_steps_per_tick,
            shutdown_completed: self.shutdown_done,
        }
    }

    /// Records allocation receipts owned directly by the primary, optional fallback, and optional
    /// mark side-payload vaults into startup memory reconciliation (`other_bytes == 0`).
    pub fn allocation_receipts(
        &self,
        inventory: &mut crate::shared::memory::receipts::Inventory<'_>,
        name: &str,
    ) -> anyhow::Result<()> {
        self.primary
            .allocation_receipts(inventory, &format!("{name}.primary"))?;
        if let Some(fb) = &self.fallback {
            fb.allocation_receipts(inventory, &format!("{name}.fallback"))?;
        }
        if let Some(marks) = &self.mark_vault {
            marks.allocation_receipts(inventory, &format!("{name}.marks"))?;
        }
        Ok(())
    }

    /// JSON telemetry block published under `/v1/stats` `"kv_tier"` ONLY when KV tiering is on.
    /// Note: `abandoned_vault_slots` is monotonic over the lifetime of this `KvTierRuntime`
    /// instance and resets if the runtime is rebuilt.
    pub fn stats_json(&self) -> serde_json::Value {
        let snap = self.stats_snapshot();
        let mut out = serde_json::json!({
            "mode": snap.mode.label(),
            "primary_tier": snap.primary_tier.map(BackingTier::label),
            "primary_active": snap.primary_active,
            "primary_eviction_halted": snap.primary_eviction_halted,
            "fallback_tier": snap.fallback_tier.map(BackingTier::label),
            "fallback_active": snap.fallback_active,
            "fallback_eviction_halted": snap.fallback_eviction_halted,
            "vaulted_snapshots": snap.vaulted_snapshots,
            "restoring_conversations": snap.restoring_conversations,
            "pending_cleanup": snap.pending_cleanup,
            "unreleased_vault_slots": snap.unreleased_vault_slots,
            "abandoned_vault_slots": snap.abandoned_vault_slots,
            "quarantined_frames": snap.quarantined_frames,
            "quarantined_buffers": snap.quarantined_buffers,
            "accounting": {
                "hot_card_units": snap.accounting.hot_card_units,
                "exclusive_vault_units": snap.accounting.exclusive_vault_units,
                "hot_card_tokens": snap.accounting.hot_card_tokens,
                "exclusive_vault_tokens": snap.accounting.exclusive_vault_tokens,
                "total_unique_tokens": snap.accounting.total_unique_tokens,
                "vault_writes_submitted": snap.accounting.vault_writes_submitted,
                "vault_lru_drops": snap.accounting.vault_lru_drops,
                "card_clean_drops": snap.accounting.card_clean_drops,
                "restores_completed": snap.accounting.restores_completed,
                "vault_copies_deleted_after_restore": snap.accounting.vault_copies_deleted_after_restore,
            },
            "prompt_captures_skipped_blocked": snap.prompt_captures_skipped_blocked,
            "deferred_captures_dropped_pressure": snap.deferred_captures_dropped_pressure,
            "max_eviction_steps_per_tick": snap.max_eviction_steps_per_tick,
            "shutdown_completed": snap.shutdown_completed,
        });
        if let Some(marks) = snap.marks {
            if let Some(obj) = out.as_object_mut() {
                obj.insert(
                    "marks".to_string(),
                    serde_json::json!({
                        "mark_bytes": marks.mark_bytes,
                        "budget_bytes": marks.budget_bytes,
                        "capacity_slots": marks.capacity_slots,
                        "used_slots": marks.used_slots,
                        "used_bytes": marks.used_bytes,
                        "quarantined_slots": marks.quarantined_slots,
                        "captures": marks.captures,
                        "restores": marks.restores,
                        "releases": marks.releases,
                        "budget_rejections": marks.budget_rejections,
                    }),
                );
            }
        }
        out
    }

    fn publish_telemetry(&self) {
        if let Some(observer) = &self.telemetry {
            if let Ok(mut guard) = observer.lock() {
                *guard = self.stats_snapshot();
            }
        }
    }

    fn sync_pending_flag(&mut self, cache: &mut PrefixCache<E, M>) {
        cache.set_kv_tier_active_eviction(
            self.coordinator.active_eviction().map(|a| a.entry_id),
        );
        cache.set_kv_tier_eviction_anchor(
            self.coordinator.active_eviction().and_then(|a| a.shared_prefix.map(|(id, _)| id)),
        );
        let mut pending = self.has_driver_work();
        if !pending {
            let mut primary_pending = false;
            let _ = self.primary.access_vault(cache, &mut |v| {
                primary_pending = v.has_pending_work();
            });
            pending |= primary_pending;
        }
        if !pending {
            if let Some(fb) = &mut self.fallback {
                let mut fb_pending = false;
                let _ = fb.access_vault(cache, &mut |v| {
                    fb_pending = v.has_pending_work();
                });
                pending |= fb_pending;
            }
        }
        self.pending_work.store(pending, Ordering::Release);
        if pending {
            self.wake.notify();
            // When a bounded incremental eviction paused solely on `max_evict_units_per_step`
            // (`inflight_tx.is_none()`), or when running without a background ProgressDriverHandle
            // (`self.driver.is_none()`), wake an otherwise idle scheduler immediately for the next
            // bounded step while still letting busy schedulers interleave active decode steps.
            // When a background driver IS attached and an async wire transfer is parked
            // (`inflight_tx.is_some()`), let the driver pace wakeups via `Condvar::wait_timeout`.
            if self
                .coordinator
                .active_eviction()
                .is_some_and(|a| a.inflight_tx.is_none() || self.driver.is_none())
            {
                self.scheduler_wakeup.notify_one();
            }
        }
    }

    /// A failed drain can park prefix references even after the transport retired.
    pub(crate) fn sync_restore_cleanup(&mut self, cache: &mut PrefixCache<E, M>) {
        self.prune_stale_meta();
        self.sync_pending_flag(cache);
        self.refresh_accounting(cache);
    }

    fn refresh_accounting(&mut self, cache: &PrefixCache<E, M>) {
        let page_rows = cache.layout().page_rows.max(1);
        let native_rows = usize::from(self.coordinator.config().native_unit_rows).max(1);
        let pages_per_unit = (native_rows / page_rows).max(1);
        let occupied_units = cache.pool().used() / pages_per_unit;
        if let Err(error) = self.coordinator.refresh_accounting(occupied_units) {
            tracing::error!(%error, "KV tier accounting could not reconcile occupied pages");
        }
        self.publish_telemetry();
    }

    fn release_active_eviction_mark(&mut self) {
        if let Some((_, _, handle)) = self.active_eviction_mark.take() {
            if let Some(mv) = &mut self.mark_vault {
                let _ = mv.release_mark(handle);
            }
        }
    }

    fn drop_one_lru_mark_bearing_snapshot(&mut self, cache: &mut PrefixCache<E, M>) -> bool {
        let victim = self
            .coordinator
            .vaulted_snapshots()
            .iter()
            .filter(|(id, s)| !s.pinned_by_restore && self.vaulted_marks.contains_key(id))
            .min_by_key(|(&id, s)| {
                let live = s.prefix_available(cache);
                (live, s.last_use, s.kind == SnapshotKind::Turn, id)
            })
            .map(|(&id, s)| (id, s.tier));
        let Some((victim_id, tier)) = victim else {
            return false;
        };
        let dropped = self
            .with_tier_vault(cache, tier, |coord, vault| {
                coord.drop_lru_vault_snapshot_matching(vault, |s| s.snapshot_id == victim_id)
            })
            .ok()
            .flatten();
        if let Some(id) = dropped {
            if let Some(handle) = self.vaulted_marks.remove(&id) {
                if let Some(mv) = &mut self.mark_vault {
                    let _ = mv.release_mark(handle);
                }
            }
            self.meta.remove(&id);
            return true;
        }
        false
    }

    fn prune_stale_meta(&mut self) {
        // Review #5381 I10: retain metadata and vaulted mark handles for BOTH live vaulted
        // snapshots AND snapshots referenced by in-flight restoring conversations (e.g. during
        // transient `release_slot` retry after `complete_restore_and_release_vault_slots`
        // detached the snapshot from `vaulted`).
        let live: BTreeSet<u64> = self
            .coordinator
            .vaulted_snapshots()
            .keys()
            .copied()
            .chain(
                self.coordinator
                    .restoring_conversations()
                    .values()
                    .map(|c| c.snapshot_id),
            )
            .collect();
        self.meta.retain(|id, _| live.contains(id));
        let stale_marks: Vec<u64> = self
            .vaulted_marks
            .keys()
            .copied()
            .filter(|id| !live.contains(id))
            .collect();
        for id in stale_marks {
            if let Some(handle) = self.vaulted_marks.remove(&id) {
                if let Some(mv) = &mut self.mark_vault {
                    let _ = mv.release_mark(handle);
                }
            }
        }
        if self.coordinator.active_eviction().is_none() {
            self.release_active_eviction_mark();
        }
    }

    /// Reconciles `pending_slot_releases` directly against coordinator state (`pending_cleanup`
    /// held frames + `FrameFenceTracker`) rather than one-shot `poll_cleanup` return values, so
    /// cleanup drained by evictions or tier failures never leaks state slots (Review #5381 I8).
    fn reconcile_pending_slot_releases(&mut self) -> Vec<i32> {
        if self.pending_slot_releases.is_empty() {
            return Vec::new();
        }
        let held_frames = self.coordinator.pending_cleanup_held_frames();
        let mut released = Vec::new();
        let entries = std::mem::take(&mut self.pending_slot_releases);
        for (conv_id, (slot, frames)) in entries {
            let still_in_cleanup = self.coordinator.has_pending_cleanup_for_conversation(conv_id)
                || frames.iter().any(|f| held_frames.contains(f));
            if still_in_cleanup {
                self.pending_slot_releases.insert(conv_id, (slot, frames));
            } else if !self.coordinator.fences().all_recyclable(&frames) {
                if slot >= 0 {
                    self.quarantined_state_slots.insert(slot);
                }
            } else if slot >= 0 {
                released.push(slot);
            }
        }
        released
    }

    /// Sweeps ALL conversations in `restoring_conversations()` that have transitioned to
    /// `RestoreState::Failed` (including those failed by eviction-side or cleanup-side
    /// `on_tier_failure` calls!) into `completions` via `finish_restore` (Review #5381 B1).
    fn drain_failed_restores(&mut self, completions: &mut Vec<RestoreCompletion<M>>) {
        let failed: Vec<(u64, u64, BackingTier, bool, String)> = self
            .coordinator
            .restoring_conversations()
            .iter()
            .filter_map(|(&conv_id, c)| match &c.state {
                RestoreState::Failed { quiescent, reason } => {
                    Some((conv_id, c.snapshot_id, c.tier, *quiescent, reason.clone()))
                }
                _ => None,
            })
            .collect();
        for (conv_id, snapshot_id, tier, quiescent, reason) in failed {
            if self.coordinator.finish_restore(conv_id).is_some() {
                completions.push(RestoreCompletion::Failed {
                    conversation_id: conv_id,
                    snapshot_id,
                    tier,
                    quiescent,
                    reason,
                });
            }
        }
    }

    fn tier_has_free_capacity_for_unit(
        &mut self,
        cache: &mut PrefixCache<E, M>,
        tier: BackingTier,
    ) -> bool {
        if !self.coordinator.tier_health(tier).is_active() {
            return false;
        }
        let mut needed: BTreeMap<u32, u32> = BTreeMap::new();
        for leg in self.mapper.store_leg_specs(tier) {
            *needed.entry(leg.vault_id).or_default() += 1;
        }
        if needed.is_empty() {
            return false;
        }
        let vault: &mut dyn ServingVault<E, M> = if self.primary.backing_tier() == tier {
            &mut *self.primary
        } else if let Some(fb) = self.fallback.as_deref_mut() {
            if fb.backing_tier() == tier {
                fb
            } else {
                return false;
            }
        } else {
            return false;
        };
        let mut fits = true;
        let res = vault.access_vault(cache, &mut |v| {
            if !v.health().is_active() {
                fits = false;
                return;
            }
            for (&vault_id, &need_slots) in &needed {
                if v.vault_free_slots(vault_id).unwrap_or(0) < need_slots {
                    fits = false;
                    return;
                }
            }
        });
        res.is_ok() && fits
    }

    /// Selects destination backing tier following the strict Spark-first + DDR5-fallback hierarchy:
    /// 1. Continuing an already in-progress `ActiveEviction` always uses its locked tier as long
    ///    as that tier stays `Active` (halting newly started evictions via `eviction_halted_tiers`
    ///    does not abort an already in-flight incremental eviction step).
    /// 2. Primary tier (Spark `#1519` when `KV_TIER=spark`) if active, not eviction-halted, and
    ///    with free unit capacity.
    /// 3. Fallback tier (Host DDR5 within `HOST_CACHE_BYTES`) if attached, active, not
    ///    eviction-halted, and with free unit capacity (avoiding needless Spark LRU drops when
    ///    DDR5 slack is available).
    /// 4. Primary tier if active, not eviction-halted, with a droppable unpinned vaulted snapshot
    ///    (LRU replace).
    /// 5. Fallback tier if active, not eviction-halted, with a droppable unpinned vaulted snapshot
    ///    (LRU replace).
    /// 6. Otherwise returns `None` -> caller drops inactive card snapshot cleanly (zero jam!).
    fn choose_eviction_tier(&mut self, cache: &mut PrefixCache<E, M>) -> Option<BackingTier> {
        if let Some(active) = self.coordinator.active_eviction() {
            return self
                .coordinator
                .tier_health(active.tier)
                .is_active()
                .then_some(active.tier);
        }
        let primary_tier = self.primary.backing_tier();
        if self.tier_accepts_evictions(primary_tier)
            && self.tier_has_free_capacity_for_unit(cache, primary_tier)
        {
            return Some(primary_tier);
        }
        let fallback_tier = self.fallback.as_ref().map(|f| f.backing_tier());
        if let Some(fb) = fallback_tier {
            if self.tier_accepts_evictions(fb) && self.tier_has_free_capacity_for_unit(cache, fb) {
                return Some(fb);
            }
        }
        if self.tier_accepts_evictions(primary_tier)
            && self.coordinator.has_droppable_vault_snapshot(primary_tier)
        {
            return Some(primary_tier);
        }
        if let Some(fb) = fallback_tier {
            if self.tier_accepts_evictions(fb) && self.coordinator.has_droppable_vault_snapshot(fb) {
                return Some(fb);
            }
        }
        if self.tier_accepts_evictions(primary_tier) {
            return Some(primary_tier);
        }
        fallback_tier.filter(|&fb| self.tier_accepts_evictions(fb))
    }

    /// Registers an explicitly vaulted snapshot via [`KvTierCoordinator::record_vaulted_snapshot`],
    /// handling [`super::RecordVaultedSnapshotError`] cleanly by releasing every rejected slot
    /// binding back to its matching vault (retaining any failed release in `unreleased_vault_slots`
    /// for bounded retries; if a permanently wedged slot exhausts retries and is abandoned, its
    /// capacity may remain lost for this runtime's lifetime while `abandoned_vault_slots` records
    /// it and halting newly started evictions to that tier strictly bounds further allocation).
    pub fn register_vaulted_snapshot(
        &mut self,
        cache: &mut PrefixCache<E, M>,
        snapshot: VaultedSnapshot,
        mut meta: VaultedSnapshotMeta<M>,
    ) -> Result<u64, KvPagingError> {
        let vaulted_len = snapshot.tokens.len();
        match self.coordinator.record_vaulted_snapshot(snapshot) {
            Ok(id) => {
                if meta.vaulted_tokens_len.is_none() {
                    meta.vaulted_tokens_len = Some(vaulted_len);
                }
                self.meta.insert(id, meta);
                self.refresh_accounting(cache);
                Ok(id)
            }
            Err(rec_err) => {
                let (err, rejected) = rec_err.into_parts();
                let tier = rejected.tier;
                let _ = self.with_tier_vault(cache, tier, |coord, vault| {
                    let _ = coord.release_rejected_snapshot_slots(&rejected, vault);
                    Ok(())
                });
                self.refresh_accounting(cache);
                Err(err)
            }
        }
    }

    fn with_tier_vault<R>(
        &mut self,
        cache: &mut PrefixCache<E, M>,
        tier: BackingTier,
        f: impl FnOnce(&mut KvTierCoordinator, &mut dyn BackingVault) -> Result<R, KvPagingError>,
    ) -> Result<R, KvPagingError> {
        let vault: &mut dyn ServingVault<E, M> = if self.primary.backing_tier() == tier {
            &mut *self.primary
        } else if let Some(fb) = self.fallback.as_deref_mut() {
            if fb.backing_tier() == tier {
                fb
            } else {
                return Err(KvPagingError::InvalidConfig(format!(
                    "no backing vault attached for tier {tier:?}"
                )));
            }
        } else {
            return Err(KvPagingError::InvalidConfig(format!(
                "no backing vault attached for tier {tier:?}"
            )));
        };
        let coord = &mut self.coordinator;
        let mut f = Some(f);
        let mut out: Option<Result<R, KvPagingError>> = None;
        vault.access_vault(cache, &mut |v| {
            if let Some(call) = f.take() {
                out = Some(call(coord, v));
            }
        })?;
        out.unwrap_or_else(|| {
            Err(KvPagingError::InvalidConfig(
                "ServingVault did not run callback".into(),
            ))
        })
    }

    /// **Zero-pressure fast path + pressure-triggered exclusive eviction (per-half parity aware):**
    ///
    /// - Returns [`EvictStepResult::Sufficient`] immediately with **zero** vault ops whenever
    ///   both halves of `cache.pool().free_halves()` satisfy `needed_halves`.
    /// - Under GPU KV pressure, vaults inactive `sole_owner_pages` snapshots Spark-first (or DDR5
    ///   fallback within `HOST_CACHE_BYTES`), preserving exact metadata (`After`, `MediaSpan`,
    ///   `PrefixIdentity`, `family_meta`), freeing GPU frames strictly after completion fences,
    ///   and cleanly dropping inactive card snapshots if all vaults are down or un-droppable.
    pub fn ensure_free_halves<F: PrefixFamily<M>>(
        &mut self,
        cache: &mut PrefixCache<E, M>,
        family: &F,
        needed_halves: [usize; 2],
        keep: Option<EntryId>,
    ) -> Result<EvictStepResult, KvPagingError> {
        let satisfied = |c: &PrefixCache<E, M>| {
            let free = c.pool().free_halves();
            free[0] >= needed_halves[0] && free[1] >= needed_halves[1]
        };
        // Fast path: zero overhead and zero vault work when everything fits on GPU!
        if satisfied(cache) {
            return Ok(EvictStepResult::Sufficient);
        }

        while !satisfied(cache) {
            match self.evict_one_inactive_step_in_bank(cache, family, None, keep)? {
                SingleEvictProgress::Progressed => continue,
                SingleEvictProgress::InProgress => {
                    self.sync_pending_flag(cache);
                    self.refresh_accounting(cache);
                    return Ok(EvictStepResult::InProgress);
                }
                SingleEvictProgress::NoVictim => {
                    self.refresh_accounting(cache);
                    return Ok(EvictStepResult::NoEvictableVictim);
                }
                SingleEvictProgress::RolledBack(reason) => {
                    self.sync_pending_flag(cache);
                    self.refresh_accounting(cache);
                    return Ok(EvictStepResult::RolledBack { reason });
                }
            }
        }

        self.sync_pending_flag(cache);
        self.refresh_accounting(cache);
        Ok(EvictStepResult::Sufficient)
    }

    /// Single-step bounded variant of [`Self::ensure_free_halves`] used by the serving scheduler
    /// so per-tick eviction work never exceeds ONE bounded eviction step (`<= max_evict_units_per_step`
    /// units and `<= max_poll_rounds_per_step` polls).
    ///
    /// Returns [`EvictStepResult::Sufficient`] with zero work if `needed_halves` are already free;
    /// otherwise executes AT MOST ONE eviction step and returns `Sufficient` iff `needed_halves`
    /// are now free, else `InProgress` (or `NoEvictableVictim` / `RolledBack`).
    pub fn ensure_free_halves_step<F: PrefixFamily<M>>(
        &mut self,
        cache: &mut PrefixCache<E, M>,
        family: &F,
        needed_halves: [usize; 2],
        keep: Option<EntryId>,
    ) -> Result<EvictStepResult, KvPagingError> {
        let satisfied = |c: &PrefixCache<E, M>| {
            let free = c.pool().free_halves();
            free[0] >= needed_halves[0] && free[1] >= needed_halves[1]
        };
        if satisfied(cache) {
            return Ok(EvictStepResult::Sufficient);
        }
        let res = match self.evict_one_inactive_step_in_bank(cache, family, None, keep)? {
            SingleEvictProgress::Progressed => {
                if satisfied(cache) {
                    EvictStepResult::Sufficient
                } else {
                    EvictStepResult::InProgress
                }
            }
            SingleEvictProgress::InProgress => EvictStepResult::InProgress,
            SingleEvictProgress::NoVictim => EvictStepResult::NoEvictableVictim,
            SingleEvictProgress::RolledBack(reason) => EvictStepResult::RolledBack { reason },
        };
        self.sync_pending_flag(cache);
        self.refresh_accounting(cache);
        Ok(res)
    }

    /// Convenience wrapper over [`Self::ensure_free_halves`] for `needed_pages` starting at
    /// logical position 0 (correctly split per-half for parity pools via `pool().need_for`).
    pub fn ensure_free_pages<F: PrefixFamily<M>>(
        &mut self,
        cache: &mut PrefixCache<E, M>,
        family: &F,
        needed_pages: usize,
        keep: Option<EntryId>,
    ) -> Result<EvictStepResult, KvPagingError> {
        let need_halves = cache.pool().need_for(0..needed_pages).0;
        self.ensure_free_halves(cache, family, need_halves, keep)
    }

    /// Can a full bank make room without a vault transfer? Protect the active
    /// victim and its anchor during the store. A shared prefix still allows a
    /// transfer if the victim has complete private units behind it.
    ///
    /// Used by the scheduler when the tick's single vault-eviction step was already spent (or an
    /// eviction of another snapshot is in flight) so a capture that only requires a zero-DMA
    /// in-memory clean drop of a non-vaultable shared prefix does not stall or desynchronize the
    /// Prompt and Turn banks (`#53410` `[IMPORTANT] #3/#4`, `[NIT] #6`).
    pub fn bank_victim_is_unvaultable(
        &self,
        cache: &PrefixCache<E, M>,
        kind: SnapshotKind,
    ) -> bool {
        let bank_full =
            cache.max_entries() > 0 && cache.retained_bank_entries(kind) >= cache.max_entries();
        if !bank_full {
            return false;
        }
        let active_id = self.coordinator.active_eviction().map(|a| a.entry_id);
        let Some(oldest_id) = cache.oldest_entry_in_bank(kind, active_id) else {
            return false;
        };
        if self
            .coordinator
            .active_eviction()
            .is_some_and(|a| a.shared_prefix.is_some_and(|(id, _)| id == oldest_id))
        {
            return false;
        }
        let has_marks = cache.layout().mark_bytes > 0;
        let mark_arena_full = has_marks
            && cache.mark_arena_slots() > 0
            && cache.mark_arena_free() == 0;
        if mark_arena_full && cache.snapshot_entry_mark_slot(oldest_id).is_none() {
            return false;
        }
        // If `oldest_id` has all of its pages pinned by a live/deferred request, it cannot be
        // vaulted by `KV_TIER` either — `prepare_capture` dropping its bank entry only releases
        // the redundant bank/mark slot while keeping the live request's pages intact.
        let Some(victim) = cache.evictable_snapshot_by_id(oldest_id) else {
            return true;
        };
        let page_rows = cache.layout().page_rows.max(1);
        let native_rows = usize::from(self.coordinator.config().native_unit_rows).max(1);
        let pages_per_unit = (native_rows / page_rows).max(1);
        let complete_units = if has_marks {
            victim.tokens.len().div_ceil(native_rows)
        } else {
            victim.tokens.len() / native_rows
        };
        if complete_units == 0 {
            return true;
        }
        let total_unit_pages = complete_units.saturating_mul(pages_per_unit);
        victim
            .pages
            .get(..total_unit_pages)
            .and_then(|pages| cache.vault_move_plan(&victim, pages, pages_per_unit))
            .is_none()
    }

    /// Returns `true` when capturing a `kind` snapshot right now would force `PrefixCache` to
    /// drop an existing unvaulted card snapshot due to a full `kind` bank or full GPU `MarkArena`.
    pub fn needs_capture_room(&self, cache: &PrefixCache<E, M>, kind: SnapshotKind) -> bool {
        let bank_full =
            cache.max_entries() > 0 && cache.retained_bank_entries(kind) >= cache.max_entries();
        let mark_arena_full = cache.layout().mark_bytes > 0
            && cache.mark_arena_slots() > 0
            && cache.mark_arena_free() == 0;
        bank_full || mark_arena_full
    }

    /// Records `count` unvaulted card snapshot drops performed directly by `PrefixCache` (for
    /// example when `ensure_capture_room` hit `NoEvictableVictim` or a genuine rollback and
    /// `capture_media` / `park_media` evicted an existing card snapshot), keeping
    /// `accounting.card_clean_drops` exact.
    pub fn record_unvaulted_card_drops(&mut self, cache: &PrefixCache<E, M>, count: u64) {
        if count == 0 {
            return;
        }
        for _ in 0..count {
            self.coordinator.record_card_clean_drop();
        }
        self.refresh_accounting(cache);
    }

    /// Vaults inactive snapshot(s) BEFORE `PrefixCache::capture_media` would silently drop the
    /// oldest entry due to `retained_bank_entries(kind) >= max_entries` OR due to a full device
    /// `MarkArena` (`mark_arena_free() == 0` on mark-bearing families). No-op returning
    /// `EvictStepResult::Sufficient` when both the bank and device mark arena have room!
    ///
    /// Strictly bounded to AT MOST ONE bounded eviction step (`<= max_evict_units_per_step` units
    /// and `<= max_poll_rounds_per_step` polls) per call so a large snapshot or async Spark/PCIe
    /// store NEVER stalls active decodes on the scheduler thread (`#53219` `[IMPORTANT] #1 & #2`):
    /// - When a multi-unit or async store has not finished yet, parks `ActiveEviction` (with any
    ///   in-flight store `MigrationTx` parked on `active.inflight_tx`) and returns
    ///   `EvictStepResult::InProgress` so the scheduler can defer finishing captures and resume
    ///   across ticks while decodes keep flowing.
    /// - When the bounded step completes an eviction (including an earlier eviction from the other
    ///   bank), re-checks `needs_capture_room(cache, kind)` and returns `Sufficient` iff both the
    ///   bank and device mark arena now have room, else `InProgress`.
    pub fn ensure_capture_room<F: PrefixFamily<M>>(
        &mut self,
        cache: &mut PrefixCache<E, M>,
        family: &F,
        kind: SnapshotKind,
    ) -> Result<EvictStepResult, KvPagingError> {
        let bank_full =
            cache.max_entries() > 0 && cache.retained_bank_entries(kind) >= cache.max_entries();
        let mark_arena_full = cache.layout().mark_bytes > 0
            && cache.mark_arena_slots() > 0
            && cache.mark_arena_free() == 0;
        if !bank_full && !mark_arena_full {
            return Ok(EvictStepResult::Sufficient);
        }

        // Strictly target the full `kind` bank when it is full (Review #5381 I4), or any bank
        // when freeing a shared device `MarkArena` slot. If an incremental eviction is already in
        // progress for the other bank, `evict_one_inactive_step_in_bank` advances it by at most
        // one bounded step; re-checking `needs_capture_room` prevents falsely returning
        // `Sufficient` while `kind` is still full.
        let target_bank = bank_full.then_some(kind);
        let final_res = match self.evict_one_inactive_step_in_bank(cache, family, target_bank, None)? {
            SingleEvictProgress::Progressed => {
                if !self.needs_capture_room(cache, kind) {
                    EvictStepResult::Sufficient
                } else {
                    EvictStepResult::InProgress
                }
            }
            SingleEvictProgress::InProgress => EvictStepResult::InProgress,
            SingleEvictProgress::NoVictim => EvictStepResult::NoEvictableVictim,
            SingleEvictProgress::RolledBack(reason) => EvictStepResult::RolledBack { reason },
        };
        self.sync_pending_flag(cache);
        self.refresh_accounting(cache);
        Ok(final_res)
    }

    /// Proactive background headroom vaulting (`#52431` `[IMPORTANT] #2`): called once per
    /// scheduler tick ONLY while active/prefilling non-cold requests are in flight.
    ///
    /// - Strictly a zero-overhead no-op (`Ok(false)`) whenever the card banks and mark arena still
    ///   have free capacity, whenever idle (`!active_prompt_capture && !active_turn_capture`,
    ///   preserving zero copy-out when everything fits on card), or whenever an `ActiveEviction` is
    ///   already running.
    /// - When a bank (`Prompt` for active prefill, `Turn` for active decode) or the shared GPU
    ///   `MarkArena` is already full while an active request is running, starts ONE bounded
    ///   incremental eviction step (`<= max_evict_units_per_step` units, paced behind active
    ///   decode/prefill) so async RDMA/Spark evictions overlap compute and free the slot BEFORE the
    ///   finishing turn or prefill checkpoint captures!
    pub fn step_capture_headroom<F: PrefixFamily<M>>(
        &mut self,
        cache: &mut PrefixCache<E, M>,
        family: &F,
        active_prompt_capture: bool,
        active_turn_capture: bool,
    ) -> Result<bool, KvPagingError> {
        if (!active_prompt_capture && !active_turn_capture)
            || self.coordinator.active_eviction().is_some()
        {
            return Ok(false);
        }
        let max_entries = cache.max_entries();
        let prompt_bank_full = active_prompt_capture
            && max_entries > 0
            && cache.retained_bank_entries(SnapshotKind::Prompt) >= max_entries;
        let turn_bank_full = active_turn_capture
            && max_entries > 0
            && cache.retained_bank_entries(SnapshotKind::Turn) >= max_entries;
        let mark_arena_full = cache.layout().mark_bytes > 0
            && cache.mark_arena_slots() > 0
            && cache.mark_arena_free() == 0;
        if !prompt_bank_full && !turn_bank_full && !mark_arena_full {
            return Ok(false);
        }
        let target_bank = if prompt_bank_full {
            Some(SnapshotKind::Prompt)
        } else if turn_bank_full {
            Some(SnapshotKind::Turn)
        } else {
            None
        };
        let progressed = !matches!(
            self.evict_one_inactive_step_in_bank(cache, family, target_bank, None)?,
            SingleEvictProgress::NoVictim
        );
        self.sync_pending_flag(cache);
        self.refresh_accounting(cache);
        Ok(progressed)
    }

    fn evict_one_inactive_step_in_bank<F: PrefixFamily<M>>(
        &mut self,
        cache: &mut PrefixCache<E, M>,
        family: &F,
        bank: Option<SnapshotKind>,
        keep: Option<EntryId>,
    ) -> Result<SingleEvictProgress, KvPagingError> {
        let res = self.evict_one_inactive_step_in_bank_inner(cache, family, bank, keep);
        if !matches!(res, Ok(SingleEvictProgress::NoVictim)) {
            self.eviction_steps_this_tick = self.eviction_steps_this_tick.saturating_add(1);
            self.max_eviction_steps_per_tick = self
                .max_eviction_steps_per_tick
                .max(self.eviction_steps_this_tick);
        }
        res
    }

    fn evict_one_inactive_step_in_bank_inner<F: PrefixFamily<M>>(
        &mut self,
        cache: &mut PrefixCache<E, M>,
        family: &F,
        bank: Option<SnapshotKind>,
        keep: Option<EntryId>,
    ) -> Result<SingleEvictProgress, KvPagingError> {
        let has_marks = cache.layout().mark_bytes > 0;
        let Some(target_tier) = self.choose_eviction_tier(cache) else {
            self.release_active_eviction_mark();
            // Every backing tier is Down: drop the inactive card snapshot cleanly so GPU serving
            // never jams and running requests are never touched.
            let victim = match bank {
                Some(kind) => cache.freeing_victim_snapshot_in_bank(kind, keep),
                None => cache.freeing_victim_snapshot(keep),
            };
            let Some(victim) = victim else {
                return Ok(SingleEvictProgress::NoVictim);
            };
            if cache
                .evict_snapshot(family, victim.id)
                .map_err(|e| KvPagingError::Prefix(e.to_string()))?
            {
                self.coordinator.record_card_clean_drop();
            }
            self.evict_store_failures.remove(&victim.id);
            return Ok(SingleEvictProgress::Progressed);
        };

        let mut selected_victim: Option<(EntryId, Option<MarkSlot>)> = None;
        if self.coordinator.active_eviction().is_none() {
            // Drain any family-side copy streams ONCE when starting a new eviction (before sealing
            // pages OR capturing positional marks) so producer GPU writes are strictly complete
            // prior to `#1519` RDMA_WRITE / CUDA D2H copies without stalling active decode streams
            // on continuation ticks of an already-drained parked eviction (`#53219` #1).
            family
                .drain()
                .map_err(|e| KvPagingError::Prefix(e.to_string()))?;
            self.release_active_eviction_mark();
            self.active_eviction_meta = None;
            // Drain any parked cleanup on `target_tier` BEFORE picking the eviction victim so
            // newly released DMA refs participate in ONE unified victim selection (Review #5437 #7).
            {
                let coord = &mut self.coordinator;
                let vault_box: &mut dyn ServingVault<E, M> =
                    if self.primary.backing_tier() == target_tier {
                        &mut *self.primary
                    } else {
                        self.fallback
                            .as_deref_mut()
                            .expect("selected fallback tier must exist")
                    };
                let mut handle = DynVaultHandle(vault_box);
                let _ = coord.poll_cleanup(cache, family, &mut handle)?;
            }
            if !self.coordinator.tier_health(target_tier).is_active() {
                self.prune_stale_meta();
                return Ok(SingleEvictProgress::Progressed);
            }
            let victim = match bank {
                Some(kind) => cache.freeing_victim_snapshot_in_bank(kind, keep),
                None => cache.freeing_victim_snapshot(keep),
            };
            let Some(victim) = victim else {
                return Ok(SingleEvictProgress::NoVictim);
            };
            let mark_slot = if has_marks {
                cache.snapshot_entry_mark_slot(victim.id)
            } else {
                None
            };
            selected_victim = Some((victim.id, mark_slot));
            self.active_eviction_meta = cache
                .snapshot_entry_meta(victim.id)
                .map(|m| (victim.id, VaultedSnapshotMeta::from(m)));

            if has_marks {
                let page_rows = cache.layout().page_rows.max(1);
                let native_rows = usize::from(self.coordinator.config().native_unit_rows).max(1);
                let pages_per_unit = (native_rows / page_rows).max(1);
                let complete_units = victim.tokens.len().div_ceil(native_rows);
                let total_unit_pages = complete_units.saturating_mul(pages_per_unit);
                // Use the same private-unit eligibility check as the coordinator.
                let can_move = complete_units > 0
                    && victim
                        .pages
                        .get(..total_unit_pages)
                        .and_then(|pages| cache.vault_move_plan(&victim, pages, pages_per_unit))
                        .is_some();
                if can_move {
                    let Some(slot) = mark_slot else {
                        // No live GPU mark slot: let manager drop cleanly on card.
                        self.active_eviction_meta = None;
                        cache
                            .evict_snapshot(family, victim.id)
                            .map_err(|e| KvPagingError::Prefix(e.to_string()))?;
                        self.coordinator.record_card_clean_drop();
                        self.evict_store_failures.remove(&victim.id);
                        return Ok(SingleEvictProgress::Progressed);
                    };
                    if !self
                        .mark_vault
                        .as_ref()
                        .is_some_and(|mv| mv.health().is_active())
                    {
                        // Fail-closed: cannot vault a mark-bearing snapshot when MarkSideVault is
                        // missing or Down — drop inactive card snapshot cleanly so serving never jams.
                        self.active_eviction_meta = None;
                        cache
                            .evict_snapshot(family, victim.id)
                            .map_err(|e| KvPagingError::Prefix(e.to_string()))?;
                        self.coordinator.record_card_clean_drop();
                        self.evict_store_failures.remove(&victim.id);
                        self.prune_stale_meta();
                        return Ok(SingleEvictProgress::Progressed);
                    }
                    let segments = family.mark_segments(slot);
                    loop {
                        let cap_res = self
                            .mark_vault
                            .as_mut()
                            .expect("mark_vault checked Some")
                            .capture_mark(cache, &segments);
                        match cap_res {
                            Ok(handle) => {
                                self.active_eviction_mark = Some((victim.id, slot, handle));
                                break;
                            }
                            Err(KvPagingError::VaultFull { vault_id })
                                if vault_id == MARK_VAULT_ID =>
                            {
                                if self.drop_one_lru_mark_bearing_snapshot(cache) {
                                    continue;
                                }
                                // All vaulted mark-bearing snapshots are pinned by active restores:
                                // drop inactive card snapshot cleanly so GPU serving never jams.
                                self.active_eviction_meta = None;
                                cache
                                    .evict_snapshot(family, victim.id)
                                    .map_err(|e| KvPagingError::Prefix(e.to_string()))?;
                                self.coordinator.record_card_clean_drop();
                                self.evict_store_failures.remove(&victim.id);
                                self.prune_stale_meta();
                                return Ok(SingleEvictProgress::Progressed);
                            }
                            Err(KvPagingError::TierDown { .. })
                            | Err(KvPagingError::Transport { .. }) => {
                                self.active_eviction_meta = None;
                                cache
                                    .evict_snapshot(family, victim.id)
                                    .map_err(|e| KvPagingError::Prefix(e.to_string()))?;
                                self.coordinator.record_card_clean_drop();
                                self.evict_store_failures.remove(&victim.id);
                                self.prune_stale_meta();
                                return Ok(SingleEvictProgress::Progressed);
                            }
                            Err(err @ (KvPagingError::Rejected(_) | KvPagingError::VaultFull { .. })) => {
                                self.active_eviction_meta = None;
                                let reason = err.to_string();
                                if self.maybe_drop_after_repeated_store_failures(
                                    cache,
                                    family,
                                    Some(victim.id),
                                    &reason,
                                ) {
                                    return Ok(SingleEvictProgress::Progressed);
                                }
                                return Err(err);
                            }
                            Err(err) => {
                                self.active_eviction_meta = None;
                                return Err(err);
                            }
                        }
                    }
                }
            }
        }

        let attempt_entry_id = self
            .coordinator
            .active_eviction()
            .map(|a| a.entry_id)
            .or_else(|| selected_victim.map(|(id, _)| id));
        let leg_specs: Vec<StoreLegSpec> = self.mapper.store_leg_specs(target_tier).to_vec();
        let max_poll_rounds = self.max_poll_rounds_per_step;
        let mapper = &mut *self.mapper;
        let coord = &mut self.coordinator;
        let vault_box: &mut dyn ServingVault<E, M> = if self.primary.backing_tier() == target_tier {
            &mut *self.primary
        } else {
            self.fallback
                .as_deref_mut()
                .expect("selected fallback tier must exist")
        };
        let mut handle = DynVaultHandle(vault_box);
        let outcome = coord.evict_selected_snapshot_to_vault_in_bank(
            cache,
            family,
            &mut handle,
            bank,
            keep,
            selected_victim,
            &leg_specs,
            |unit_pages, legs| mapper.build_store_reqs(target_tier, unit_pages, legs),
            max_poll_rounds,
        );

        match outcome {
            Ok(EvictOutcome::Disabled) | Ok(EvictOutcome::NoEvictableVictim) => {
                self.active_eviction_meta = None;
                self.release_active_eviction_mark();
                self.prune_stale_evict_store_failures(cache);
                Ok(SingleEvictProgress::NoVictim)
            }
            Ok(EvictOutcome::InProgress { .. }) => {
                self.wake.notify();
                Ok(SingleEvictProgress::InProgress)
            }
            Ok(EvictOutcome::MovedToVault {
                snapshot_id,
                evicted_entry,
                ..
            }) => {
                self.evict_store_failures.remove(&evicted_entry);
                let meta_entry = self.active_eviction_meta.take();
                let mark_entry = self.active_eviction_mark.take();
                let meta_ok = meta_entry
                    .as_ref()
                    .is_none_or(|(entry_id, _)| *entry_id == evicted_entry);
                let mark_ok = if has_marks {
                    matches!(mark_entry, Some((entry_id, _, _)) if entry_id == evicted_entry)
                } else {
                    true
                };
                if !meta_ok || !mark_ok {
                    // Fail closed: never bind a mark or metadata from one snapshot to another
                    // snapshot's vaulted KV (Review #5437 #7)!
                    if let Some((_, _, mark_handle)) = mark_entry {
                        if let Some(mv) = &mut self.mark_vault {
                            let _ = mv.release_mark(mark_handle);
                        }
                    }
                    let _ = self.with_tier_vault(cache, target_tier, |coord, vault| {
                        coord.drop_lru_vault_snapshot_matching(vault, |s| {
                            s.snapshot_id == snapshot_id
                        })
                    });
                    self.prune_stale_meta();
                    return Ok(SingleEvictProgress::RolledBack(
                        "evicted snapshot entry mismatch with captured mark/metadata".into(),
                    ));
                }
                if let Some((_, _, mark_handle)) = mark_entry {
                    if has_marks {
                        self.vaulted_marks.insert(snapshot_id, mark_handle);
                    } else if let Some(mv) = &mut self.mark_vault {
                        let _ = mv.release_mark(mark_handle);
                    }
                }
                if let Some((_, mut meta)) = meta_entry {
                    // Only retain whole-prompt `After` logits when the vaulted snapshot was NOT
                    // truncated to shorter complete native units (prevents stale-frontier logits!).
                    let vaulted_len = self
                        .coordinator
                        .vaulted_snapshots()
                        .get(&snapshot_id)
                        .map_or(0, |s| s.tokens.len());
                    meta.vaulted_tokens_len = Some(vaulted_len);
                    if meta.original_tokens_len != vaulted_len {
                        meta.after = After::default();
                    }
                    self.meta.insert(snapshot_id, meta);
                }
                self.prune_stale_meta();
                Ok(SingleEvictProgress::Progressed)
            }
            Ok(EvictOutcome::DroppedCleanly { evicted_entry }) => {
                self.evict_store_failures.remove(&evicted_entry);
                self.active_eviction_meta = None;
                self.release_active_eviction_mark();
                self.prune_stale_meta();
                Ok(SingleEvictProgress::Progressed)
            }
            Ok(EvictOutcome::RolledBack {
                kind,
                outcome,
                reason,
            }) => {
                self.active_eviction_meta = None;
                self.release_active_eviction_mark();
                if let CancelOutcome::Quarantined { frames } = outcome {
                    self.evict_store_failures.clear();
                    let _ = self.handle_tier_failure(
                        cache,
                        family,
                        target_tier,
                        false,
                        &reason,
                        &frames,
                        &[],
                    );
                    return Ok(SingleEvictProgress::RolledBack(reason));
                }
                // If the vault transitioned to `TierHealth::Down` during a quiescent transport
                // rollback (`CancelOutcome::DrainedClean`), propagate `handle_tier_failure` now
                // so the failed tier is isolated and eviction continues cleanly on fallback/drop.
                let mut vault_down: Option<(bool, String)> = None;
                let _ = self.with_tier_vault(cache, target_tier, |_, v| {
                    if let TierHealth::Down { quiescent, reason } = v.health() {
                        vault_down = Some((*quiescent, reason.clone()));
                    }
                    Ok(())
                });
                if let Some((quiescent, down_reason)) = vault_down {
                    self.evict_store_failures.clear();
                    let _ = self.handle_tier_failure(
                        cache,
                        family,
                        target_tier,
                        quiescent,
                        &down_reason,
                        &[],
                        &[],
                    );
                    if quiescent {
                        return Ok(SingleEvictProgress::Progressed);
                    }
                    return Ok(SingleEvictProgress::RolledBack(reason));
                }
                // Bounded per-snapshot retry fallback for persistent store rollbacks while the
                // vault stays up (`#1521`, Claude `#53988` `[NIT] 6`, `#5651` `[NIT] 1–4`):
                // exclude non-fault card-side races (including `keep == entry_id`, victim changed /
                // acquired a new reference between steps, or missing/gone card anchor), and count
                // both `DrainedClean` and `PendingCleanup` store rollbacks toward
                // `MAX_EVICT_STORE_FAILURES` for that victim before dropping it cleanly on card.
                let entry_gone = attempt_entry_id
                    .is_some_and(|id| cache.snapshot_entry_meta(id).is_none());
                if entry_gone {
                    if let Some(id) = attempt_entry_id {
                        self.evict_store_failures.remove(&id);
                    }
                }
                let is_card_race = is_card_race_rollback(
                    kind,
                    attempt_entry_id,
                    keep,
                    entry_gone,
                    &reason,
                );
                if !is_card_race
                    && matches!(
                        outcome,
                        CancelOutcome::DrainedClean | CancelOutcome::PendingCleanup { .. }
                    )
                {
                    if self.maybe_drop_after_repeated_store_failures(
                        cache,
                        family,
                        attempt_entry_id,
                        &reason,
                    ) {
                        return Ok(SingleEvictProgress::Progressed);
                    }
                }
                Ok(SingleEvictProgress::RolledBack(reason))
            }
            Err(KvPagingError::TierDown {
                tier,
                quiescent,
                reason,
            }) => {
                self.evict_store_failures.clear();
                self.active_eviction_meta = None;
                self.release_active_eviction_mark();
                let _ = self.handle_tier_failure(cache, family, tier, quiescent, &reason, &[], &[]);
                // Retry next loop iteration on fallback tier (or clean card drop if none).
                Ok(SingleEvictProgress::Progressed)
            }
            Err(KvPagingError::Transport { quiescent, reason }) => {
                self.evict_store_failures.clear();
                self.active_eviction_meta = None;
                self.release_active_eviction_mark();
                let _ = self.handle_tier_failure(
                    cache,
                    family,
                    target_tier,
                    quiescent,
                    &reason,
                    &[],
                    &[],
                );
                Ok(SingleEvictProgress::Progressed)
            }
            Err(err @ (KvPagingError::Rejected(_) | KvPagingError::VaultFull { .. })) => {
                self.active_eviction_meta = None;
                self.release_active_eviction_mark();
                let reason = err.to_string();
                if self.coordinator.active_eviction().is_none()
                    && self.maybe_drop_after_repeated_store_failures(
                        cache,
                        family,
                        attempt_entry_id,
                        &reason,
                    )
                {
                    return Ok(SingleEvictProgress::Progressed);
                }
                Err(err)
            }
            Err(err) => {
                self.active_eviction_meta = None;
                self.release_active_eviction_mark();
                Err(err)
            }
        }
    }

    /// Bounded fallback for persistent transient store/mark-capture failures while the backing
    /// vault stays `Active`: increments per-snapshot `evict_store_failures[victim_id]` and, once
    /// [`MAX_EVICT_STORE_FAILURES`] is reached for that snapshot, drops `victim_id` cleanly on
    /// card so stalled decodes, deferred captures, and pending restores never wait forever.
    fn maybe_drop_after_repeated_store_failures<F: PrefixFamily<M>>(
        &mut self,
        cache: &mut PrefixCache<E, M>,
        family: &F,
        victim_entry: Option<EntryId>,
        reason: &str,
    ) -> bool {
        self.prune_stale_evict_store_failures(cache);
        let Some(victim_id) = victim_entry else {
            return false;
        };
        if cache.snapshot_entry_meta(victim_id).is_none() {
            self.evict_store_failures.remove(&victim_id);
            return false;
        }
        let failures = {
            let count = self.evict_store_failures.entry(victim_id).or_insert(0);
            *count = count.saturating_add(1);
            *count
        };
        if failures < MAX_EVICT_STORE_FAILURES {
            return false;
        }
        cache.set_kv_tier_active_eviction(None);
        match cache.evict_snapshot(family, victim_id) {
            Ok(true) => {
                self.coordinator.record_card_clean_drop();
                self.evict_store_failures.remove(&victim_id);
                self.prune_stale_meta();
                tracing::warn!(
                    entry_id = victim_id,
                    failures,
                    reason,
                    "kv_tier eviction store failed repeatedly while vault stayed active; dropping inactive card snapshot cleanly so waiting requests make progress"
                );
                true
            }
            Ok(false) => {
                self.evict_store_failures.remove(&victim_id);
                self.prune_stale_meta();
                true
            }
            Err(drop_err) => {
                tracing::warn!(
                    entry_id = victim_id,
                    error = %drop_err,
                    reason,
                    "kv_tier repeated store failure clean-drop deferred because snapshot is held"
                );
                false
            }
        }
    }

    /// Finds the deepest self-contained vaulted snapshot matching the request. Without
    /// cache access this omits suffixes backed by a shared card prefix. Call
    /// [`Self::match_available_vaulted_prefix`] with the cache to include those.
    ///
    /// Never selects pinned snapshots, snapshots on a `Down` tier, mismatched `PrefixIdentity`,
    /// snapshots whose positional mark cannot be restored from pages alone, or incompatible
    /// family metadata.
    pub fn match_vaulted_prefix(
        &self,
        tokens: &[u32],
        media: &[MediaSpan],
        sampled: bool,
        identity: &PrefixIdentity,
        compatible: Option<&dyn Fn(&M, usize) -> bool>,
    ) -> Option<VaultedPrefixMatch> {
        self.match_available_vaulted_prefix(None, tokens, media, sampled, identity, compatible)
    }

    /// A suffix can only be matched with proof that its retained prefix is still live.
    pub fn match_available_vaulted_prefix(
        &self,
        cache: Option<&PrefixCache<E, M>>,
        tokens: &[u32],
        media: &[MediaSpan],
        sampled: bool,
        identity: &PrefixIdentity,
        compatible: Option<&dyn Fn(&M, usize) -> bool>,
    ) -> Option<VaultedPrefixMatch> {
        if tokens.is_empty() {
            return None;
        }
        let mut best: Option<((usize, bool, bool, u64), VaultedPrefixMatch)> = None;
        for (&snapshot_id, snap) in self.coordinator.vaulted_snapshots() {
            if snap.pinned_by_restore || !self.coordinator.tier_health(snap.tier).is_active() {
                continue;
            }
            let resume = snap.tokens.len();
            if resume == 0 || resume > tokens.len() || !tokens.starts_with(&snap.tokens) {
                continue;
            }
            if snap.shared_prefix.is_some() && !cache.is_some_and(|c| snap.prefix_available(c)) {
                continue;
            }
            let exact_whole_prompt = resume == tokens.len();
            // Review #5381 I12: fail closed if metadata is missing — never serve a vaulted
            // snapshot without verified PrefixIdentity, media spans, mark requirement, and family
            // compatibility metadata.
            let Some(meta) = self.meta.get(&snapshot_id) else {
                continue;
            };
            if &meta.identity != identity {
                continue;
            }
            // Review #5381 I7 / Review #5389 #3 / PR 7 / Review #5437 #2: mark-bearing snapshots
            // require BOTH an attached ACTIVE `MarkSideVault` AND a live vaulted mark handle for
            // `snapshot_id` (skipping mark-bearing hits cleanly once the mark vault is Down so
            // requests fall back to cold prefill instead of fetching KV only to fail at apply).
            if meta.requires_positional_mark
                && (!self
                    .mark_vault
                    .as_ref()
                    .is_some_and(|mv| mv.health().is_active())
                    || !self.vaulted_marks.contains_key(&snapshot_id))
            {
                continue;
            }
            if exact_whole_prompt && !meta.after.serves(sampled) {
                continue;
            }
            if !spans_match_prefix(resume, &meta.media, media) {
                continue;
            }
            if let Some(check) = compatible {
                if !check(&meta.family_meta, resume) {
                    continue;
                }
            }
            let rank = (
                resume,
                exact_whole_prompt,
                snap.kind == SnapshotKind::Turn,
                snap.last_use,
            );
            let candidate = VaultedPrefixMatch {
                snapshot_id,
                tier: snap.tier,
                kind: snap.kind,
                resume,
                units: snap.units.len(),
                exact_whole_prompt,
            };
            if best.as_ref().is_none_or(|(best_rank, _)| rank > *best_rank) {
                best = Some((rank, candidate));
            }
        }
        best.map(|(_, m)| m)
    }

    /// Atomically admits a returning conversation against `snapshot_id` under v10 banker's rule
    /// (`KvReserve`), evicting inactive card snapshots if needed, allocating destination card
    /// pages in `PrefixCache`, and starting non-blocking restore in `KvTierCoordinator`.
    ///
    /// Returns:
    /// - `Ok(BeginRestoreOutcome::Admitted { conversation_id, placement, card_pages })`
    /// - `Ok(BeginRestoreOutcome::Waiting)` (banker's rule declined or multi-step eviction still
    ///   in progress — caller holds ZERO card frames and retries cleanly without blocking decode!)
    /// - `Err(...)` (e.g. Landing 1 oversized single context declined fail-closed, or invalid config)
    #[allow(clippy::too_many_arguments)]
    pub fn begin_vaulted_restore<F: PrefixFamily<M>>(
        &mut self,
        cache: &mut PrefixCache<E, M>,
        family: &F,
        reserve: &mut KvReserve,
        active_demands: &[Demand<'_>],
        lease: &Lease,
        draft: Option<DraftDemand>,
        stalled: bool,
        snapshot_id: u64,
        build_placement: impl FnOnce(Vec<u32>) -> F::Placement,
    ) -> Result<BeginRestoreOutcome<F::Placement>, KvPagingError> {
        let mut stepped = false;
        self.begin_vaulted_restore_inner(
            cache,
            family,
            reserve,
            active_demands,
            lease,
            draft,
            stalled,
            snapshot_id,
            true,
            false,
            &mut stepped,
            build_placement,
        )
    }

    /// Bounded-step variant of [`Self::begin_vaulted_restore`] honoring the scheduler's per-tick
    /// single-eviction-step budget: if card halves are short and `*eviction_stepped` is already
    /// `true`, returns [`BeginRestoreOutcome::Waiting`] without running another eviction step;
    /// otherwise runs at most ONE bounded eviction step via [`Self::ensure_free_halves_step`].
    #[allow(clippy::too_many_arguments)]
    pub fn begin_vaulted_restore_with_evict_budget<F: PrefixFamily<M>>(
        &mut self,
        cache: &mut PrefixCache<E, M>,
        family: &F,
        reserve: &mut KvReserve,
        active_demands: &[Demand<'_>],
        lease: &Lease,
        draft: Option<DraftDemand>,
        stalled: bool,
        snapshot_id: u64,
        eviction_stepped: &mut bool,
        build_placement: impl FnOnce(Vec<u32>) -> F::Placement,
    ) -> Result<BeginRestoreOutcome<F::Placement>, KvPagingError> {
        self.begin_vaulted_restore_inner(
            cache,
            family,
            reserve,
            active_demands,
            lease,
            draft,
            stalled,
            snapshot_id,
            !*eviction_stepped,
            true,
            eviction_stepped,
            build_placement,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn begin_vaulted_restore_inner<F: PrefixFamily<M>>(
        &mut self,
        cache: &mut PrefixCache<E, M>,
        family: &F,
        reserve: &mut KvReserve,
        active_demands: &[Demand<'_>],
        lease: &Lease,
        draft: Option<DraftDemand>,
        stalled: bool,
        snapshot_id: u64,
        allow_evict: bool,
        single_step_evict: bool,
        eviction_stepped: &mut bool,
        build_placement: impl FnOnce(Vec<u32>) -> F::Placement,
    ) -> Result<BeginRestoreOutcome<F::Placement>, KvPagingError> {
        let hot_card_tokens = cache
            .pool()
            .capacity()
            .checked_mul(cache.pool().page_rows())
            .ok_or(KvPagingError::Overflow("hot_card_tokens_cap"))?;
        self.coordinator
            .check_single_context_fits_card(lease.prompt(), hot_card_tokens)?;

        let Some(snap) = self.coordinator.resolve_snapshot(snapshot_id, cache) else {
            return Ok(BeginRestoreOutcome::SnapshotUnavailable);
        };
        let shared_prefix = snap.binding();
        let restore_tier = snap.tier;
        let first = shared_prefix.map_or(0, |(_, count)| count);
        let keep = shared_prefix.map(|(owner, _)| owner);
        if keep.is_some_and(|id| !cache.has_vault_prefix(id, first)
            || first > cache.pool().full_pages(family.write_frontier(snap.tokens.len())))
        {
            return Ok(BeginRestoreOutcome::SnapshotUnavailable);
        }

        // Check banker's rule BEFORE evicting or allocating any card pages!
        let pre_room = cache.room(family);
        let Some(admitted_pages) =
            reserve.check_admissible(pre_room, active_demands, lease, draft, stalled)
        else {
            let _ = reserve.admit(pre_room, active_demands, lease, draft, stalled);
            return Ok(BeginRestoreOutcome::Waiting);
        };

        // Review #5437 #2: if the mark side-vault went `Down` between match and admission, skip
        // starting a useless KV fetch so the caller falls back cleanly to cold prefill.
        if self
            .meta
            .get(&snapshot_id)
            .is_some_and(|m| m.requires_positional_mark)
            && (!self
                .mark_vault
                .as_ref()
                .is_some_and(|mv| mv.health().is_active())
                || !self.vaulted_marks.contains_key(&snapshot_id))
        {
            return Ok(BeginRestoreOutcome::SnapshotUnavailable);
        }

        // Review #5381 I11/I13: pre-pin `snapshot_id` BEFORE calling `ensure_free_halves` so a
        // full vault can NEVER LRU-drop the very snapshot we are making card room to restore!
        if !self.coordinator.try_pin_vaulted_snapshot(snapshot_id) {
            return Ok(BeginRestoreOutcome::SnapshotUnavailable);
        }

        // Ensure `admitted_pages` are physically free per-half by vaulting inactive card snapshots
        // first! Always release our pre-pin on EVERY non-admitted path and right before
        // `admit_returning_restore`.
        let need_halves = cache.pool().need_for(first..admitted_pages).0;
        let free_h = cache.pool().free_halves();
        if free_h[0] < need_halves[0] || free_h[1] < need_halves[1] {
            if !allow_evict {
                self.coordinator.unpin_vaulted_snapshot(snapshot_id);
                return Ok(BeginRestoreOutcome::Waiting);
            }
            let evict_res = if single_step_evict {
                self.ensure_free_halves_step(cache, family, need_halves, keep)
            } else {
                self.ensure_free_halves(cache, family, need_halves, keep)
            };
            if !matches!(evict_res, Ok(EvictStepResult::NoEvictableVictim)) {
                *eviction_stepped = true;
            }
            match evict_res {
                Ok(EvictStepResult::Sufficient) => {}
                Ok(EvictStepResult::InProgress) => {
                    self.coordinator.unpin_vaulted_snapshot(snapshot_id);
                    return Ok(BeginRestoreOutcome::Waiting);
                }
                Ok(EvictStepResult::NoEvictableVictim) => {
                    self.coordinator.unpin_vaulted_snapshot(snapshot_id);
                    if !self.coordinator.vaulted_snapshots().contains_key(&snapshot_id) {
                        return Ok(BeginRestoreOutcome::SnapshotUnavailable);
                    }
                    let now_h = cache.pool().free_halves();
                    if now_h[0] < need_halves[0] || now_h[1] < need_halves[1] {
                        // A longer sibling can hold more than just the common prefix.
                        // Fall through to ordinary admission instead of waiting on our own keep.
                        if keep.is_some() {
                            return Ok(BeginRestoreOutcome::SnapshotUnavailable);
                        }
                        return Ok(BeginRestoreOutcome::Waiting);
                    }
                }
                Ok(EvictStepResult::RolledBack { .. }) => {
                    self.coordinator.unpin_vaulted_snapshot(snapshot_id);
                    if !self.coordinator.vaulted_snapshots().contains_key(&snapshot_id) {
                        return Ok(BeginRestoreOutcome::SnapshotUnavailable);
                    }
                    let now_h = cache.pool().free_halves();
                    if now_h[0] < need_halves[0] || now_h[1] < need_halves[1] {
                        // Eviction rolled back without freeing enough card halves for a vaulted
                        // restore: signal `SnapshotUnavailable` so the scheduler falls through to
                        // normal card/cold `reserve.admit` (which either defers under active work
                        // or drops local card snapshots cleanly when idle) instead of spuriously
                        // returning `PromptTooLong`.
                        return Ok(BeginRestoreOutcome::SnapshotUnavailable);
                    }
                }
                Err(err) => {
                    self.coordinator.unpin_vaulted_snapshot(snapshot_id);
                    return Err(err);
                }
            }
        }
        // Release our pre-pin right before `admit_returning_restore` (which takes the official pin).
        self.coordinator.unpin_vaulted_snapshot(snapshot_id);
        // If a tier failure during `ensure_free_halves` dropped `snapshot_id`, signal cleanly so
        // the scheduler can fall back to cold prefill instead of failing a cold-servable request!
        if !self.coordinator.vaulted_snapshots().contains_key(&snapshot_id)
            || keep.is_some_and(|id| !cache.has_vault_prefix(id, first))
        {
            return Ok(BeginRestoreOutcome::SnapshotUnavailable);
        }

        // Manual review #52431 (BMS late-seal race): a previously ended request without a turn
        // snapshot may have returned pages via `PrefixCache::release` with `dirty == false` while
        // an asynchronous GPU BMS commit seal is still queued on the family's CUDA stream.
        // Unconditionally drain the family stream BEFORE allocating destination pages and queueing
        // any unordered RDMA/host restore copy onto them so a late seal can never overwrite
        // restored KV bytes.
        family
            .drain()
            .map_err(|e| KvPagingError::Prefix(e.to_string()))?;

        // Snapshot `Room` strictly BEFORE allocating destination card pages so `KvReserve::admit`
        // inside `KvTierCoordinator::admit_returning_restore` never double-subtracts them.
        let room_before_alloc = cache.room(family);
        let alloc_rows = admitted_pages
            .checked_mul(cache.pool().page_rows())
            .ok_or(KvPagingError::Overflow("restore_alloc_rows"))?;
        let admitted = cache
            .admit_vault_restore(family, lease.prompt(), alloc_rows, shared_prefix, build_placement)
            .map_err(|e| KvPagingError::Prefix(e.to_string()))?;
        let card_pages = family.pages(&admitted.placement).to_vec();
        // The request owns the entire placement. Only fresh suffix pages can be DMA
        // destinations or quarantined by a failed transport.
        if card_pages.len() < first {
            let _ = cache.release(family, &card_pages);
            return Err(KvPagingError::InvalidConfig("short restore placement".into()));
        }
        let dest_frames: Vec<(u32, u64)> = card_pages[first..]
            .iter()
            .map(|&p| (p, u64::from(cache.pool().generation(p))))
            .collect();

        let conversation_id = self.next_conversation_id;
        self.next_conversation_id = self
            .next_conversation_id
            .checked_add(1)
            .ok_or(KvPagingError::Overflow("kv_tier_conversation_id"))?;

        match self.coordinator.admit_bound_restore(
            shared_prefix,
            reserve,
            room_before_alloc,
            active_demands,
            lease,
            draft,
            stalled,
            conversation_id,
            snapshot_id,
            dest_frames,
        ) {
            Ok(RestoreAdmission::Admitted { .. }) => {
                if first != 0 {
                    self.shared_restore_prefixes.insert(conversation_id, (first, restore_tier));
                }
                self.pending_work.store(true, Ordering::Release);
                self.wake.notify();
                self.refresh_accounting(cache);
                Ok(BeginRestoreOutcome::Admitted {
                    conversation_id,
                    placement: admitted.placement,
                    card_pages,
                })
            }
            Ok(RestoreAdmission::Waiting) => {
                let _ = cache.release(family, &card_pages);
                self.refresh_accounting(cache);
                Ok(BeginRestoreOutcome::Waiting)
            }
            Err(err) => {
                let _ = cache.release(family, &card_pages);
                self.refresh_accounting(cache);
                Err(err)
            }
        }
    }

    pub(crate) fn take_restore_prefix(&mut self, conversation_id: u64) -> Option<(usize, BackingTier)> {
        self.shared_restore_prefixes.remove(&conversation_id)
    }

    /// Cancels an in-flight restoring conversation (e.g. client disconnect) using dual-fence
    /// safety. If cancellation cannot drain within `max_poll_rounds_per_step`, retains the state
    /// `slot` alongside `pending_cleanup` and returns it via [`StepProgressReport::released_state_slots`]
    /// only after `poll_cleanup` proves clean drain.
    pub fn cancel_restore<F: PrefixFamily<M>>(
        &mut self,
        conversation_id: u64,
        slot: i32,
        card_pages: Vec<u32>,
        cache: &mut PrefixCache<E, M>,
        family: &F,
    ) -> Result<CancelOutcome, KvPagingError> {
        let prefix = self.take_restore_prefix(conversation_id);
        let first = prefix.map_or(0, |(count, _)| count);
        if first > card_pages.len() {
            return Err(KvPagingError::InvalidConfig("short restore placement".into()));
        }
        self.discard_ready_restore_mark(conversation_id);
        if let Some(pending) = self.pending_ready_mark_restores.remove(&conversation_id) {
            if let Some(mv) = &mut self.mark_vault {
                let _ = mv.release_mark(pending.mark_handle);
            }
            if self.pending_ready_mark_restores.is_empty() {
                self.mark_slot_evict_stalls = 0;
            }
        }
        let tracked_frames: Vec<(u32, u64)> = card_pages[first..]
            .iter()
            .map(|&p| (p, u64::from(cache.pool().generation(p))))
            .collect();

        let conv_info = self
            .coordinator
            .restoring_conversations()
            .get(&conversation_id)
            .map(|c| (c.tier, c.state.clone()));

        let tier = match conv_info {
            Some((tier, RestoreState::Restoring)) => tier,
            // A tier failure or a completed fetch awaiting a staging mark can precede
            // disconnect. No active transport to cancel here. Check only DMA frames.
            state => {
                let quiescent = !matches!(state, Some((_, RestoreState::Failed { quiescent: false, .. })));
                let _ = self.coordinator.finish_restore(conversation_id);
                let result = if quiescent && self.coordinator.fences().all_recyclable(&tracked_frames) {
                    cache.release(family, &card_pages)
                        .map(|()| CancelOutcome::DrainedClean)
                        .map_err(|error| {
                            self.record_quarantined_state_slot(slot);
                            KvPagingError::Prefix(error.to_string())
                        })
                } else {
                    self.record_quarantined_state_slot(slot);
                    let release = match prefix {
                        Some((count, tier)) => self.coordinator.release_restore_prefix(
                            cache, family, &card_pages[..count], tier,
                        ),
                        None => Ok(()),
                    };
                    release.map(|()| CancelOutcome::Quarantined { frames: tracked_frames })
                };
                self.sync_restore_cleanup(cache);
                return result;
            }
        };

        let max_poll_rounds = self.max_poll_rounds_per_step;
        let coord = &mut self.coordinator;
        let vault_box: &mut dyn ServingVault<E, M> = if self.primary.backing_tier() == tier {
            &mut *self.primary
        } else {
            self.fallback
                .as_deref_mut()
                .ok_or_else(|| KvPagingError::InvalidConfig(format!("missing vault for {tier:?}")))?
        };
        let mut handle = DynVaultHandle(vault_box);
        match coord.cancel_restore_with_cache(
            conversation_id,
            cache,
            family,
            card_pages,
            &mut handle,
            max_poll_rounds,
        ) {
            Ok(outcome) => {
                match &outcome {
                    CancelOutcome::PendingCleanup { .. } if slot >= 0 => {
                        self.pending_slot_releases
                            .insert(conversation_id, (slot, tracked_frames));
                    }
                    CancelOutcome::Quarantined { .. } => {
                        self.record_quarantined_state_slot(slot);
                    }
                    _ => {}
                }
                self.sync_pending_flag(cache);
                self.refresh_accounting(cache);
                Ok(outcome)
            }
            Err(err) => {
                // Review #5381 I3/I17: `cancel_restore_with_cache` may have already parked the
                // pages in `pending_cleanup` (e.g. on `tx.poll` error or dirty `family.drain()`).
                // Track the slot cleanly so it either recovers on drain or accounts as quarantined!
                let held_frames = self.coordinator.pending_cleanup_held_frames();
                let parked = self.coordinator.has_pending_cleanup_for_conversation(conversation_id)
                    || tracked_frames.iter().any(|f| held_frames.contains(f));
                if parked && slot >= 0 {
                    self.pending_slot_releases
                        .insert(conversation_id, (slot, tracked_frames));
                } else {
                    self.record_quarantined_state_slot(slot);
                }
                self.sync_pending_flag(cache);
                self.refresh_accounting(cache);
                Err(err)
            }
        }
    }

    /// Executes one non-blocking progression pass across:
    /// 1. Pending cleanup & bounded `UnreleasedVaultSlot` retries on primary + fallback vaults
    /// 2. At most ONE bounded incremental eviction step (`<= max_evict_units_per_step` units) —
    ///    continuing any in-progress `ActiveEviction` OR proactively freeing a GPU `MarkArena`
    ///    staging slot when a mark-bearing restore is in-flight/pending and `mark_arena_free() == 0`
    /// 3. All active returning-conversation restores (`max_restore_units_per_step` per conversation)
    /// 4. Promotion of completed mark-bearing restores once a GPU staging `MarkSlot` is available
    ///    (or fallback when no inactive evictable GPU snapshot exists), reconciliation of
    ///    `pending_slot_releases`, and sweep of any `Failed` restores so zero requests hang and
    ///    zero slots leak!
    ///
    /// Never blocks active decode steps on the card!
    pub fn poll_and_step<F: PrefixFamily<M>>(
        &mut self,
        cache: &mut PrefixCache<E, M>,
        family: &F,
    ) -> Result<StepProgressReport<M>, KvPagingError> {
        self.poll_and_step_with_eviction_budget(cache, family, true)
    }

    /// Variant of [`Self::poll_and_step`] that executes Step 2's bounded eviction step ONLY when
    /// `allow_evict` is `true`, allowing the scheduler to poll cleanup, restores, and already-free
    /// promotions after restore admission or at end-of-tick without exceeding one eviction step
    /// per tick (`#53410` `[NIT] #6`).
    pub fn poll_and_step_with_eviction_budget<F: PrefixFamily<M>>(
        &mut self,
        cache: &mut PrefixCache<E, M>,
        family: &F,
        allow_evict: bool,
    ) -> Result<StepProgressReport<M>, KvPagingError> {
        let mut report = StepProgressReport::default();
        if self.record_hold.is_some() {
            self.poll_cancelled_records(cache, family);
        }

        // Review #5381 B1 + I8: sweep any restores already failed by an earlier eviction/cleanup
        // tier failure AND reconcile any slots whose cleanup already drained outside poll_and_step.
        self.drain_failed_restores(&mut report.completions);
        report
            .released_state_slots
            .extend(self.reconcile_pending_slot_releases());

        // 1. Poll cleanup & retry detached `UnreleasedVaultSlot`s on every attached tier.
        let tiers: Vec<BackingTier> = std::iter::once(self.primary.backing_tier())
            .chain(self.fallback.as_ref().map(|f| f.backing_tier()))
            .collect();
        for tier in tiers {
            if !self.coordinator.tier_health(tier).is_active()
                && self.coordinator.pending_cleanup_count() == 0
                && self.coordinator.unreleased_vault_slot_count() == 0
            {
                continue;
            }
            let coord = &mut self.coordinator;
            let vault_box: &mut dyn ServingVault<E, M> = if self.primary.backing_tier() == tier {
                &mut *self.primary
            } else if let Some(fb) = self.fallback.as_deref_mut() {
                fb
            } else {
                continue;
            };
            let mut handle = DynVaultHandle(vault_box);
            match coord.poll_cleanup(cache, family, &mut handle) {
                Ok(rep) => {
                    report.cleanup.drained_clean += rep.drained_clean;
                    report.cleanup.quarantined += rep.quarantined;
                    report
                        .cleanup
                        .newly_quarantined_frames
                        .extend(rep.newly_quarantined_frames.iter().copied());
                    report
                        .cleanup
                        .released_pages
                        .extend(rep.released_pages.iter().copied());
                }
                Err(KvPagingError::Transport { quiescent, reason }) => {
                    let _ = self.handle_tier_failure(cache, family, tier, quiescent, &reason, &[], &[]);
                }
                Err(err) => {
                    tracing::warn!(tier = tier.label(), error = %err, "kv_tier poll_cleanup deferred");
                }
            }
            // Retry any detached unreleased vault slots on this tier (skipping slots owned by an
            // actively restoring conversation, which retries them inside step_restore_nonblocking),
            // bounding persistent release failures so housekeeping never spins forever (I16).
            let detached_before: Vec<(u32, u32, u64)> = self
                .coordinator
                .unreleased_vault_slots()
                .iter()
                .filter(|u| u.tier == tier && u.conversation_id.is_none())
                .map(|u| (u.vault_id, u.slot, u.generation))
                .collect();
            if !detached_before.is_empty() {
                let res = self.with_tier_vault(cache, tier, |coord, vault| {
                    coord.retry_unreleased_vault_slots(vault)
                });
                if let Ok(released) = res {
                    report.retried_unreleased_slots += released;
                }
                let still_detached: BTreeSet<(u32, u32, u64)> = self
                    .coordinator
                    .unreleased_vault_slots()
                    .iter()
                    .filter(|u| u.tier == tier && u.conversation_id.is_none())
                    .map(|u| (u.vault_id, u.slot, u.generation))
                    .collect();
                for (vid, slot, gen) in detached_before {
                    let key = (tier, vid, slot, gen);
                    if !still_detached.contains(&(vid, slot, gen)) {
                        self.unreleased_slot_retries.remove(&key);
                    } else {
                        let count = self.unreleased_slot_retries.entry(key).or_insert(0);
                        *count += 1;
                        if *count >= MAX_UNRELEASED_SLOT_RETRIES {
                            if self
                                .coordinator
                                .abandon_detached_unreleased_slot(tier, vid, slot, gen)
                            {
                                self.abandoned_vault_slots =
                                    self.abandoned_vault_slots.saturating_add(1);
                                // Review #5393 #1-#2: halt ONLY new evictions/stores to `tier`
                                // for this runtime's lifetime to strictly bound leaked vault
                                // capacity without falsely asserting quiescence on other transfers
                                // or dropping healthy already-vaulted snapshots / active restores
                                // on `tier` (new evictions spill cleanly to any healthy fallback).
                                self.eviction_halted_tiers.insert(tier);
                                self.evict_store_failures.clear();
                                tracing::error!(
                                    tier = tier.label(),
                                    vault_id = vid,
                                    slot,
                                    generation = gen,
                                    retries = *count,
                                    abandoned_vault_slots = self.abandoned_vault_slots,
                                    "abandoning permanently wedged detached unreleased vault slot after bounded retries; halting new evictions to this tier for this runtime's lifetime while preserving existing vaulted snapshots and in-flight restores"
                                );
                            }
                            self.unreleased_slot_retries.remove(&key);
                        }
                    }
                }
            }
        }
        report.cleanup.remaining = self.coordinator.pending_cleanup_count();

        // 2. Advance at most ONE bounded incremental eviction step (`<= max_evict_units_per_step`
        //    units) per tick — either continuing an in-progress `ActiveEviction` OR proactively
        //    vaulting an inactive LRU GPU snapshot to free a GPU `MarkArena` staging slot for an
        //    in-flight / pending-ready mark-bearing restore (Review #5446 [IMPORTANT]).
        //    Review #5381 I5/I9: NEVER `?` out here — log and record any eviction error so already
        //    released state slots and step 3 active restores are NEVER lost on this tick!
        let mut mark_evict_outcome: Option<Result<SingleEvictProgress, ()>> = None;
        let active_evict_before = self
            .coordinator
            .active_eviction()
            .map(|a| (a.entry_id, a.next_unit_idx));
        if allow_evict
            && (self.coordinator.active_eviction().is_some() || self.needs_staging_mark_room(cache))
        {
            match self.evict_one_inactive_step_in_bank(cache, family, None, None) {
                Ok(progress) => {
                    if !matches!(progress, SingleEvictProgress::NoVictim) {
                        report.eviction_stepped = true;
                    }
                    mark_evict_outcome = Some(Ok(progress));
                }
                Err(err) => {
                    report.eviction_stepped = true;
                    tracing::warn!(error = %err, "kv_tier incremental eviction step failed");
                    report.eviction_error = Some(err.to_string());
                    mark_evict_outcome = Some(Err(()));
                }
            }
        }
        let active_evict_after = self
            .coordinator
            .active_eviction()
            .map(|a| (a.entry_id, a.next_unit_idx));

        // Sweep any restores failed by cleanup/eviction tier failures BEFORE step 3.
        self.drain_failed_restores(&mut report.completions);

        // 3. Advance all active returning-conversation restores non-blocking.
        let restore_ids = self.coordinator.active_restore_ids();
        for conv_id in restore_ids {
            let Some((tier, snapshot_id, resume_len)) = self
                .coordinator
                .restoring_conversations()
                .get(&conv_id)
                .map(|c| {
                    let len = self
                        .coordinator
                        .vaulted_snapshots()
                        .get(&c.snapshot_id)
                        .map(|s| s.tokens.len())
                        .or_else(|| {
                            // Snapshot may already be detached during unreleased-slot retry!
                            self.meta.get(&c.snapshot_id).map(|m| {
                                m.vaulted_tokens_len.unwrap_or_else(|| {
                                    let unit =
                                        usize::from(self.coordinator.config().native_unit_rows);
                                    (m.original_tokens_len / unit) * unit
                                })
                            })
                        })
                        .unwrap_or_else(|| {
                            c.shared_prefix_pages * cache.layout().page_rows
                                + c.total_units * usize::from(self.coordinator.config().native_unit_rows)
                        });
                    (c.tier, c.snapshot_id, len)
                })
            else {
                continue;
            };

            let step_res = {
                let mapper = &mut *self.mapper;
                let coord = &mut self.coordinator;
                let vault_box: &mut dyn ServingVault<E, M> = if self.primary.backing_tier() == tier {
                    &mut *self.primary
                } else if let Some(fb) = self.fallback.as_deref_mut() {
                    fb
                } else {
                    continue;
                };
                let mut result = None;
                let access = vault_box.access_vault(cache, &mut |vault| {
                    result = Some(coord.step_restore_nonblocking(
                        conv_id,
                        vault,
                        |unit_idx, frames, legs| {
                            mapper.build_fetch_reqs(tier, unit_idx, frames, legs)
                        },
                    ));
                });
                match access {
                    Ok(()) => result.unwrap_or_else(|| {
                        Err(KvPagingError::InvalidConfig(
                            "ServingVault did not invoke step_restore_nonblocking".into(),
                        ))
                    }),
                    Err(e) => Err(e),
                }
            };

            match step_res {
                Ok(RestoreState::Restoring) => {}
                Ok(RestoreState::Ready) => {
                    let _ = self.coordinator.finish_restore(conv_id);
                    let meta = self.meta.remove(&snapshot_id);
                    let needs_mark = meta
                        .as_ref()
                        .is_some_and(|m| m.requires_positional_mark)
                        || cache.layout().mark_bytes > 0;
                    if needs_mark {
                        if let Some(handle) = self.vaulted_marks.remove(&snapshot_id) {
                            // Park until Step 4 confirms a GPU `MarkArena` staging slot is free
                            // (or bounded eviction exhausted evictable victims), so full-arena
                            // mark-bearing restores never block active decode steps!
                            self.pending_ready_mark_restores.insert(
                                conv_id,
                                PendingReadyMarkRestore {
                                    snapshot_id,
                                    tier,
                                    resume: resume_len,
                                    meta,
                                    mark_handle: handle,
                                },
                            );
                        } else {
                            // Fail-closed: never publish Ready without its vaulted positional mark!
                            report.completions.push(RestoreCompletion::Failed {
                                conversation_id: conv_id,
                                snapshot_id,
                                tier,
                                quiescent: true,
                                reason: format!(
                                    "vaulted snapshot {snapshot_id} missing positional mark side-payload at restore completion"
                                ),
                            });
                        }
                    } else {
                        if let Some(stale) = self.vaulted_marks.remove(&snapshot_id) {
                            if let Some(mv) = &mut self.mark_vault {
                                let _ = mv.release_mark(stale);
                            }
                        }
                        report.completions.push(RestoreCompletion::Ready {
                            conversation_id: conv_id,
                            snapshot_id,
                            tier,
                            resume: resume_len,
                            meta,
                        });
                    }
                }
                Ok(RestoreState::Failed { quiescent, reason }) => {
                    if !quiescent {
                        let dest_frames = self
                            .coordinator
                            .restoring_conversations()
                            .get(&conv_id)
                            .map(|c| c.destination_frames.clone())
                            .unwrap_or_default();
                        let _ = self.handle_tier_failure(
                            cache,
                            family,
                            tier,
                            false,
                            &reason,
                            &dest_frames,
                            &[],
                        );
                        self.drain_failed_restores(&mut report.completions);
                    } else {
                        let _ = self.coordinator.finish_restore(conv_id);
                        report.completions.push(RestoreCompletion::Failed {
                            conversation_id: conv_id,
                            snapshot_id,
                            tier,
                            quiescent: true,
                            reason,
                        });
                    }
                }
                Err(KvPagingError::Transport { quiescent, reason })
                | Err(KvPagingError::TierDown {
                    quiescent, reason, ..
                }) => {
                    let dest_frames = self
                        .coordinator
                        .restoring_conversations()
                        .get(&conv_id)
                        .map(|c| c.destination_frames.clone())
                        .unwrap_or_default();
                    let _ = self.handle_tier_failure(
                        cache,
                        family,
                        tier,
                        quiescent,
                        &reason,
                        &dest_frames,
                        &[],
                    );
                    self.drain_failed_restores(&mut report.completions);
                }
                Err(err) => {
                    // Preserve `Restoring` state when unreleased vault slots remain (transient
                    // `release_slot` fault — automatic retry on the next tick per Review #5354 I2!).
                    let has_conv_unreleased = self
                        .coordinator
                        .unreleased_vault_slots()
                        .iter()
                        .any(|u| u.conversation_id == Some(conv_id));
                    if has_conv_unreleased {
                        tracing::warn!(
                            conversation_id = conv_id,
                            error = %err,
                            "kv_tier restore release_slot failed transiently; retaining for retry"
                        );
                    } else {
                        tracing::warn!(
                            conversation_id = conv_id,
                            error = %err,
                            "kv_tier restore failed; rolling back fail-closed"
                        );
                        let max_poll = self.max_poll_rounds_per_step;
                        let cancel_out = self.with_tier_vault(cache, tier, |coord, vault| {
                            coord.cancel_restore_detached(conv_id, vault, max_poll)
                        });
                        let quiescent = matches!(cancel_out, Ok(CancelOutcome::DrainedClean));
                        let _ = self.coordinator.finish_restore(conv_id);
                        // Review #5381 I12: do NOT call `self.meta.remove(&snapshot_id)` here!
                        // On `DrainedClean`, `snapshot_id` remains live and unpinned in `vaulted`;
                        // `prune_stale_meta()` below removes metadata iff the snapshot is gone.
                        report.completions.push(RestoreCompletion::Failed {
                            conversation_id: conv_id,
                            snapshot_id,
                            tier,
                            quiescent,
                            reason: err.to_string(),
                        });
                    }
                }
            }
        }

        // 4. Promote completed mark-bearing restores parked in `pending_ready_mark_restores` once
        //    a GPU `MarkArena` staging slot is free (or fall back when no inactive evictable GPU
        //    snapshot exists so `apply_ready_restore` can use `take_staging_mark_slot`).
        if self.pending_ready_mark_restores.is_empty() {
            self.mark_slot_evict_stalls = 0;
        } else {
            let mark_vault_fault: Option<String> = match self.mark_vault.as_ref() {
                None => Some(
                    "mark-bearing vaulted restore requires an attached MarkSideVault".into(),
                ),
                Some(mv) => match mv.health() {
                    TierHealth::Active => None,
                    TierHealth::Down { reason, .. } => Some(format!(
                        "mark side-vault is down before staging restore: {reason}"
                    )),
                },
            };
            if let Some(reason) = mark_vault_fault {
                self.mark_slot_evict_stalls = 0;
                let parked = std::mem::take(&mut self.pending_ready_mark_restores);
                for (conv_id, pending) in parked {
                    if let Some(mv) = &mut self.mark_vault {
                        let _ = mv.release_mark(pending.mark_handle);
                    }
                    report.completions.push(RestoreCompletion::Failed {
                        conversation_id: conv_id,
                        snapshot_id: pending.snapshot_id,
                        tier: pending.tier,
                        quiescent: true,
                        reason: reason.clone(),
                    });
                }
            } else if cache.mark_arena_slots() == 0 || cache.mark_arena_free() > 0 {
                self.mark_slot_evict_stalls = 0;
                let parked = std::mem::take(&mut self.pending_ready_mark_restores);
                for (conv_id, pending) in parked {
                    self.ready_restore_marks.insert(conv_id, pending.mark_handle);
                    report.completions.push(RestoreCompletion::Ready {
                        conversation_id: conv_id,
                        snapshot_id: pending.snapshot_id,
                        tier: pending.tier,
                        resume: pending.resume,
                        meta: pending.meta,
                    });
                }
            } else if allow_evict {
                // 3-state stall accounting (Review #5450 + Review #5453):
                // - `Progressed` (completed victim eviction or tier failover): reset stalls to 0.
                // - `InProgress` with a genuine forward unit step (`active_evict_after !=
                //   active_evict_before`): neutral (neither reset nor increment) so long healthy
                //   multi-unit evictions are never penalized while repeated rollbacks after
                //   partial progress accumulate monotonically across restarts.
                // - Everything else (`RolledBack`, non-advancing `InProgress`, `NoVictim`, error,
                //   or idle while still waiting): increment stalls so breakout fires
                //   deterministically at `MAX_MARK_SLOT_EVICT_STALLS`.
                // Draining a rolled-back store in `report.cleanup.drained_clean` is NOT progress
                // (if cleanup had freed a slot, `mark_arena_free() > 0` above already promoted).
                match mark_evict_outcome {
                    Some(Ok(SingleEvictProgress::Progressed)) => {
                        self.mark_slot_evict_stalls = 0;
                    }
                    Some(Ok(SingleEvictProgress::InProgress))
                        if self.coordinator.active_eviction().is_some_and(|a| {
                            a.inflight_tx.is_some() || active_evict_after != active_evict_before
                        }) => {}
                    _ => {
                        self.mark_slot_evict_stalls =
                            self.mark_slot_evict_stalls.saturating_add(1);
                    }
                }

                let no_evictable_victim = self.coordinator.active_eviction().is_none()
                    && self.coordinator.pending_cleanup_holding_card_pages_count() == 0
                    && (matches!(
                        mark_evict_outcome,
                        Some(Ok(SingleEvictProgress::NoVictim))
                    ) || cache.freeing_victim_snapshot(None).is_none());
                let eviction_errored = self.coordinator.active_eviction().is_none()
                    && matches!(mark_evict_outcome, Some(Err(())));
                let eviction_stalled = self.mark_slot_evict_stalls >= MAX_MARK_SLOT_EVICT_STALLS;

                if no_evictable_victim || eviction_errored || eviction_stalled {
                    self.mark_slot_evict_stalls = 0;
                    let parked = std::mem::take(&mut self.pending_ready_mark_restores);
                    for (conv_id, pending) in parked {
                        self.ready_restore_marks.insert(conv_id, pending.mark_handle);
                        report.completions.push(RestoreCompletion::Ready {
                            conversation_id: conv_id,
                            snapshot_id: pending.snapshot_id,
                            tier: pending.tier,
                            resume: pending.resume,
                            meta: pending.meta,
                        });
                    }
                }
            }
        }

        // Final sweep & state-slot reconciliation (catches anything drained/failed in steps 1-4!).
        self.drain_failed_restores(&mut report.completions);
        report
            .released_state_slots
            .extend(self.reconcile_pending_slot_releases());
        report.cleanup.remaining = self.coordinator.pending_cleanup_count();
        self.prune_stale_meta();
        self.prune_stale_evict_store_failures(cache);
        self.sync_pending_flag(cache);
        self.refresh_accounting(cache);
        Ok(report)
    }

    /// Releases any ready-restore positional mark payload held for `conversation_id` when the
    /// scheduler discards a completed restore before calling [`Self::apply_ready_restore`] (e.g.
    /// client disconnect or media reconcile defer). Zero leak!
    pub fn discard_ready_restore_mark(&mut self, conversation_id: u64) {
        self.shared_restore_prefixes.remove(&conversation_id);
        if let Some(handle) = self.ready_restore_marks.remove(&conversation_id) {
            if let Some(mv) = &mut self.mark_vault {
                let _ = mv.release_mark(handle);
            }
            self.publish_telemetry();
        }
    }

    /// Applies the family-level restore for a completed vaulted KV restore (`conversation_id`),
    /// staging and restoring the exact vaulted positional mark (and any BMS open-page rows carried
    /// by that mark) into GPU memory BEFORE invoking [`PrefixFamily::restore_with`].
    ///
    /// Bounded per-tick eviction inside [`Self::poll_and_step`] (`<= max_evict_units_per_step`
    /// units/tick) proactively frees a GPU `MarkArena` staging slot by vaulting an inactive LRU
    /// GPU snapshot before emitting [`RestoreCompletion::Ready`] (preserving the displaced
    /// snapshot in the vault without stalling active decode steps or holding a sidecar GPU turn;
    /// Review #5437 #1 + Review #5446). Only falls back to `take_staging_mark_slot` (and
    /// `record_card_clean_drop`) when no inactive evictable GPU snapshot exists to free a slot.
    /// Fails closed on any missing mark, `Down` mark vault, staging shortage, H2D copy error, or
    /// GPU restore/drain failure — never publishing a half-restored prefix! Quarantines a GPU
    /// staging `MarkSlot` ONLY on non-quiescent [`KvPagingError::Transport`] H2D DMA failure
    /// (never on [`KvPagingError::TierDown`], which fails before any copy is submitted; Review
    /// #5437 #2).
    #[allow(clippy::too_many_arguments)]
    pub fn apply_ready_restore<F: PrefixFamily<M>>(
        &mut self,
        conversation_id: u64,
        cache: &mut PrefixCache<E, M>,
        family: &F,
        placement: &mut F::Placement,
        meta: Option<&VaultedSnapshotMeta<M>>,
        plan: &RestorePlan,
        ctx: &RestoreContext,
    ) -> Result<(), KvPagingError> {
        self.shared_restore_prefixes.remove(&conversation_id);
        let mark_handle = self.ready_restore_marks.remove(&conversation_id);
        let needs_mark = meta.is_some_and(|m| m.requires_positional_mark)
            || cache.layout().mark_bytes > 0;
        let family_meta = meta.map(|m| &m.family_meta);
        if !needs_mark {
            if let Some(stale) = mark_handle {
                if let Some(mv) = &mut self.mark_vault {
                    let _ = mv.release_mark(stale);
                }
            }
            family
                .restore_with(None, family_meta, placement, plan, ctx)
                .map_err(|e| KvPagingError::Prefix(e.to_string()))?;
            self.publish_telemetry();
            return Ok(());
        }

        let Some(handle) = mark_handle else {
            return Err(KvPagingError::Rejected(format!(
                "vaulted restore {conversation_id} missing positional mark side-payload"
            )));
        };
        let Some(mv_ref) = self.mark_vault.as_ref() else {
            return Err(KvPagingError::InvalidConfig(
                "mark-bearing vaulted restore requires an attached MarkSideVault".into(),
            ));
        };
        if let TierHealth::Down { quiescent, reason } = mv_ref.health() {
            let err = KvPagingError::TierDown {
                tier: BackingTier::HostDdr5,
                quiescent: *quiescent,
                reason: reason.clone(),
            };
            if let Some(mv) = self.mark_vault.as_mut() {
                let _ = mv.release_mark(handle);
            }
            self.publish_telemetry();
            return Err(err);
        }

        // Last-resort staging slot acquisition protects any in-progress `active_eviction` entry
        // from being clobbered mid-spill (Review #5437 #1) and never runs unbounded eviction here.
        let keep_evicting = self.coordinator.active_eviction().map(|a| a.entry_id);
        let dropped_on_card = cache.mark_arena_free() == 0;
        let staging_slot = match cache.take_staging_mark_slot(family, keep_evicting) {
            Ok(Some(slot)) => {
                if dropped_on_card {
                    self.coordinator.record_card_clean_drop();
                }
                slot
            }
            Ok(None) => {
                if let Some(mv) = self.mark_vault.as_mut() {
                    let _ = mv.release_mark(handle);
                }
                self.publish_telemetry();
                return Err(KvPagingError::Rejected(
                    "no GPU staging mark slot available in MarkArena for vaulted restore".into(),
                ));
            }
            Err(err) => {
                if let Some(mv) = self.mark_vault.as_mut() {
                    let _ = mv.release_mark(handle);
                }
                self.publish_telemetry();
                return Err(KvPagingError::Prefix(err.to_string()));
            }
        };

        let segments = family.mark_segments(staging_slot);
        let restore_mark_res = self
            .mark_vault
            .as_mut()
            .expect("mark_vault checked Some")
            .restore_mark(cache, handle, &segments);
        if let Err(err) = restore_mark_res {
            // `TierDown` is returned before any copy is submitted, so only a non-quiescent
            // `Transport` failure leaves DMA unproven on this staging slot (Review #5437 #2).
            let quiescent = !matches!(
                err,
                KvPagingError::Transport {
                    quiescent: false,
                    ..
                }
            );
            if quiescent {
                if let Some(mv) = self.mark_vault.as_mut() {
                    let _ = mv.release_mark(handle);
                }
                if cache.release_staging_mark_slot(family, staging_slot).is_err() {
                    cache.quarantine_staging_mark_slot(staging_slot);
                }
            } else {
                // Non-quiescent H2D DMA failure: quarantine BOTH the GPU staging slot and the
                // host mark slot so neither side can be overwritten/reused while DMA is unproven.
                cache.quarantine_staging_mark_slot(staging_slot);
            }
            self.refresh_accounting(cache);
            return Err(err);
        }

        let restore_res = family.restore_with(
            Some(&Mark::Slot(staging_slot)),
            family_meta,
            placement,
            plan,
            ctx,
        );
        if let Some(mv) = self.mark_vault.as_mut() {
            let _ = mv.release_mark(handle);
        }
        match restore_res {
            Ok(()) => {
                if let Err(drain_err) = cache.release_staging_mark_slot(family, staging_slot) {
                    cache.quarantine_staging_mark_slot(staging_slot);
                    self.refresh_accounting(cache);
                    return Err(KvPagingError::Prefix(drain_err.to_string()));
                }
                self.refresh_accounting(cache);
                Ok(())
            }
            Err(err) => {
                if cache.release_staging_mark_slot(family, staging_slot).is_err() {
                    cache.quarantine_staging_mark_slot(staging_slot);
                }
                self.refresh_accounting(cache);
                Err(KvPagingError::Prefix(err.to_string()))
            }
        }
    }

    /// Pins every `(page, generation)` frame referenced by a launched GPU step in
    /// [`super::FrameFenceTracker`] before kernel execution.
    pub fn pin_gpu_step(
        &mut self,
        lane: u8,
        frames: Vec<(u32, u64)>,
    ) -> Result<ConsumerEventId, KvPagingError> {
        let step_id = self.next_step_id;
        self.next_step_id = self
            .next_step_id
            .checked_add(1)
            .ok_or(KvPagingError::Overflow("kv_tier_step_id"))?;
        let event = ConsumerEventId(step_id);
        self.coordinator.fences_mut().pin_step(FramePinSet {
            step_id,
            lane,
            frames,
            consumer_event: event,
        })?;
        Ok(event)
    }

    /// Retires the GPU consumer fence recorded by [`Self::pin_gpu_step`].
    pub fn retire_gpu_step(&mut self, event: ConsumerEventId) -> Vec<(u32, u64)> {
        if matches!(self.record_hold.as_ref().map(|h| h.fence), Some(RecordFence::Consumer(e)) if e == event) {
            let hold = self.record_hold.take().expect("matching record fence");
            hold.release(&mut self.coordinator);
        }
        self.coordinator.fences_mut().retire_consumer_event(event)
    }

    /// Isolates a backing-tier failure (`on_tier_failure`): marks ONLY `tier` as `Down`, drops
    /// vaulted snapshots and fails restoring conversations backed by `tier`, quarantines unproven
    /// frames on `quiescent == false`, and leaves healthy active requests and any other backing
    /// tier (e.g. Host DDR5 fallback) 100% untouched!
    #[allow(clippy::too_many_arguments)]
    pub fn handle_tier_failure<F: PrefixFamily<M>>(
        &mut self,
        cache: &mut PrefixCache<E, M>,
        family: &F,
        tier: BackingTier,
        quiescent: bool,
        reason: &str,
        affected_frames: &[(u32, u64)],
        affected_buffers: &[u64],
    ) -> TierFailureReport {
        // Review #5381 B2: capture any active eviction frames on `tier` BEFORE `on_tier_failure`
        // consumes `active_eviction`, so non-quiescent failure unlinks any retained snapshot
        // referencing quarantined frames from `PrefixCache`.
        let active_evict_pages: Vec<u32> = if !quiescent {
            self.coordinator
                .active_eviction()
                .filter(|a| a.tier == tier)
                .map(|a| a.unit_frames.iter().map(|&(p, _)| p).collect())
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let report = self
            .with_tier_vault(cache, tier, |coord, vault| {
                Ok(coord.on_tier_failure(
                    tier,
                    quiescent,
                    reason,
                    vault,
                    affected_frames,
                    affected_buffers,
                ))
            })
            .unwrap_or_else(|_| TierFailureReport {
                tier,
                quiescent,
                dropped_vaulted_snapshots: 0,
                failed_conversations: Vec::new(),
                quarantined_frames: self.coordinator.fences().quarantined_frame_count(),
                quarantined_buffers: self.coordinator.fences().quarantined_buffer_count(),
            });
        if !quiescent {
            let mut bad_pages: Vec<u32> = affected_frames.iter().map(|&(p, _)| p).collect();
            bad_pages.extend(active_evict_pages);
            cache.unlink_snapshots_referencing_pages(family, &bad_pages);
        }
        self.evict_store_failures.clear();
        self.prune_stale_meta();
        if quiescent {
            let coord = &mut self.coordinator;
            let vault_opt: Option<&mut dyn ServingVault<E, M>> = if self.primary.backing_tier() == tier {
                Some(&mut *self.primary)
            } else {
                self.fallback.as_deref_mut().filter(|f| f.backing_tier() == tier)
            };
            if let Some(vault_box) = vault_opt {
                let mut handle = DynVaultHandle(vault_box);
                let _ = coord.poll_cleanup(cache, family, &mut handle);
            }
        }
        self.sync_pending_flag(cache);
        self.refresh_accounting(cache);
        report
    }

    /// Cleanly drains and shuts down [`KvTierRuntime`] on engine teardown:
    /// 1. Cancels any in-progress eviction and any remaining in-flight restores.
    /// 2. Stops and joins [`ProgressDriverHandle`] with bounded drain (marking tier
    ///    non-quiescent if background drain times out, never panicking!).
    /// 3. Polls `poll_cleanup` and retries `unreleased_vault_slots` across attached vaults.
    /// 4. Releases all remaining unpinned vaulted snapshots back to their vaults (zero leaked
    ///    vault slots on clean exit!).
    pub fn shutdown<F: PrefixFamily<M>>(
        &mut self,
        cache: &mut PrefixCache<E, M>,
        family: &F,
        remaining_restores: Vec<(u64, Vec<u32>)>,
    ) -> Result<ShutdownReport, KvPagingError> {
        if self.shutdown_done {
            return Ok(ShutdownReport {
                driver_stats: None,
                driver_timed_out_non_quiescent: false,
                released_vaulted_snapshots: 0,
                pending_cleanup_remaining: self.coordinator.pending_cleanup_count() + usize::from(self.record_quarantined),
                unreleased_vault_slots_remaining: self.coordinator.unreleased_vault_slot_count(),
                accounting: self.coordinator.accounting(),
            });
        }

        // Stop submitting at cancellation. Keep the progress driver armed
        // until the final destructive ticket poll or bounded shutdown.
        if self.record_hold.is_some() {
            self.shutdown_records(cache, family);
        }

        // 1. Cancel any active incremental eviction on its tier.
        if let Some(active_tier) = self.coordinator.active_eviction().map(|a| a.tier) {
            let max_poll = self.max_poll_rounds_per_step;
            let _ = self.with_tier_vault(cache, active_tier, |coord, vault| {
                let _ = coord.cancel_active_eviction(vault, max_poll)?;
                Ok(())
            });
        }
        self.active_eviction_meta = None;
        self.release_active_eviction_mark();
        self.evict_store_failures.clear();

        // 2. Cancel every remaining in-flight restore safely through dual-fence cancel.
        for (conv_id, card_pages) in remaining_restores {
            let _ = self.cancel_restore(conv_id, -1, card_pages, cache, family);
        }
        let pending_ready_marks: Vec<MarkPayloadHandle> =
            std::mem::take(&mut self.pending_ready_mark_restores)
                .into_values()
                .map(|p| p.mark_handle)
                .collect();
        self.mark_slot_evict_stalls = 0;
        let ready_marks: Vec<MarkPayloadHandle> =
            std::mem::take(&mut self.ready_restore_marks).into_values().collect();
        if let Some(mv) = &mut self.mark_vault {
            for handle in pending_ready_marks.into_iter().chain(ready_marks) {
                let _ = mv.release_mark(handle);
            }
        }

        // 3. Clear wake pending flag and cleanly drain + join ProgressDriverHandle!
        self.pending_work.store(false, Ordering::Release);
        let mut driver_stats = None;
        let mut driver_timed_out_non_quiescent = false;
        if let Some(driver) = self.driver.take() {
            match driver.shutdown_and_join() {
                Ok(stats) => {
                    driver_stats = Some(stats);
                }
                Err(DriverShutdownError::TimedOutNonQuiescent {
                    timeout,
                    pending_participants,
                    stats,
                }) => {
                    driver_stats = Some(stats);
                    driver_timed_out_non_quiescent = true;
                    let reason = format!(
                        "progress driver shutdown timed out after {timeout:?} with non-quiescent participants {pending_participants:?}"
                    );
                    let primary_tier = self.primary.backing_tier();
                    let _ = self.handle_tier_failure(
                        cache,
                        family,
                        primary_tier,
                        false,
                        &reason,
                        &[],
                        &[],
                    );
                    if let Some(fb_tier) = self.fallback.as_ref().map(|f| f.backing_tier()) {
                        let _ = self.handle_tier_failure(
                            cache,
                            family,
                            fb_tier,
                            false,
                            &reason,
                            &[],
                            &[],
                        );
                    }
                }
                Err(err) => {
                    tracing::error!(error = %err, "kv_tier ProgressDriverHandle shutdown error");
                }
            }
        }

        // 4. Final cleanup poll + unreleased-slot retries + drop all unpinned vaulted snapshots.
        let tiers: Vec<BackingTier> = std::iter::once(self.primary.backing_tier())
            .chain(self.fallback.as_ref().map(|f| f.backing_tier()))
            .collect();
        let mut released_vaulted_snapshots = 0usize;
        for tier in tiers {
            if self.record_quarantined && tier == BackingTier::SparkRdma
                && matches!(self.coordinator.tier_health(tier), TierHealth::Down { quiescent: false, .. })
            {
                continue;
            }
            let coord = &mut self.coordinator;
            let vault_box: &mut dyn ServingVault<E, M> = if self.primary.backing_tier() == tier {
                &mut *self.primary
            } else if let Some(fb) = self.fallback.as_deref_mut() {
                fb
            } else {
                continue;
            };
            let mut handle = DynVaultHandle(vault_box);
            let _ = coord.poll_cleanup(cache, family, &mut handle);
            let _ = self.with_tier_vault(cache, tier, |coord, vault| {
                let _ = coord.retry_unreleased_vault_slots(vault);
                while let Ok(Some(_)) = coord.drop_lru_vault_snapshot(vault) {
                    released_vaulted_snapshots += 1;
                }
                let _ = coord.retry_unreleased_vault_slots(vault);
                Ok(())
            });
        }

        let remaining_marks: Vec<MarkPayloadHandle> =
            std::mem::take(&mut self.vaulted_marks).into_values().collect();
        if let Some(mv) = &mut self.mark_vault {
            for handle in remaining_marks {
                let _ = mv.release_mark(handle);
            }
        }
        self.meta.clear();
        self.pending_slot_releases.clear();
        self.shared_restore_prefixes.clear();
        self.shutdown_done = true;
        cache.set_kv_tier_active_eviction(None);
        cache.set_kv_tier_defer_card_eviction(false);
        self.refresh_accounting(cache);
        Ok(ShutdownReport {
            driver_stats,
            driver_timed_out_non_quiescent,
            released_vaulted_snapshots,
            pending_cleanup_remaining: self.coordinator.pending_cleanup_count() + usize::from(self.record_quarantined),
            unreleased_vault_slots_remaining: self.coordinator.unreleased_vault_slot_count(),
            accounting: self.coordinator.accounting(),
        })
    }
}

impl<E: CopyEngine, M: Clone + Default> Drop for KvTierRuntime<'_, E, M> {
    fn drop(&mut self) {
        self.pending_work.store(false, Ordering::Release);
        if let Some(driver) = self.driver.take() {
            // Bounded non-panicking shutdown even on unwind.
            if let Err(err) = driver.shutdown_and_join() {
                tracing::error!(error = %err, "kv_tier ProgressDriverHandle failed during Drop");
            }
        }
    }
}

/// Outcome of [`KvTierRuntime::begin_vaulted_restore`].
pub enum BeginRestoreOutcome<P> {
    Admitted {
        conversation_id: u64,
        placement: P,
        card_pages: Vec<u32>,
    },
    Waiting,
    /// The matched vaulted snapshot is no longer available (e.g. already pinned by another restore
    /// or dropped by a tier failure while making card room); caller should fall through cleanly to
    /// normal card/cold admission rather than failing the request (Review #5381 I11/I13).
    SnapshotUnavailable,
}

enum SingleEvictProgress {
    Progressed,
    InProgress,
    NoVictim,
    RolledBack(String),
}

fn spans_match_prefix(resume: usize, saved: &[MediaSpan], query: &[MediaSpan]) -> bool {
    let saved_prefix: Vec<&MediaSpan> = saved.iter().filter(|s| s.start < resume).collect();
    let query_prefix: Vec<&MediaSpan> = query.iter().filter(|s| s.start < resume).collect();
    if saved_prefix.len() != query_prefix.len() {
        return false;
    }
    saved_prefix
        .iter()
        .zip(query_prefix.iter())
        .all(|(a, b)| a == b && a.start.saturating_add(a.len) <= resume)
}

#[derive(Clone, Copy, Debug)]
struct LinearSegment {
    base_addr: u64,
    stride_bytes: i64,
    bytes: usize,
}

impl LinearSegment {
    fn range_for(&self, local_idx: usize) -> Option<DeviceRange> {
        let delta = i128::from(local_idx as u64).checked_mul(i128::from(self.stride_bytes))?;
        let addr = i128::from(self.base_addr).checked_add(delta)?;
        Some(DeviceRange {
            addr: u64::try_from(addr).ok()?,
            bytes: self.bytes,
        })
    }
}

#[derive(Clone, Debug)]
struct ComponentGroup {
    page: KvBankPage,
    segment_indices: Vec<usize>,
    /// For `PageOwners::Uniform`, the unique CUDA `device_id` owning all segments in this
    /// component vault (never crossing GPUs inside a single `#1519` `VaultStoreReq`).
    /// For `PageOwners::Parity`, unused (resolved per-page from `parity_devices[page & 1]`).
    owner_device_id: i32,
    /// Index into `PrefixFamilyPageMapper::device_ids` (used as `producer_ready_token` on
    /// `PageOwners::Uniform`).
    producer_token: u64,
}

/// Generic, zero-allocation-at-runtime [`KvTierPageMapper`] derived directly from any mark-free
/// [`PrefixFamily`]'s registered linear-stride `page_segments` (supporting both
/// [`PageOwners::Uniform`] — including 2-GPU Uniform splits such as MiniMax Heads/Layers and Hy4
/// Heads — and [`PageOwners::Parity`] TP2 ContextSplit, across BOTH [`BackingTier::SparkRdma`]
/// and [`BackingTier::HostDdr5`]).
///
/// Guarantees every single [`VaultStoreReq`] and [`VaultFetchReq`] targets strictly ONE CUDA
/// device with its matching recorded [`ProducerReady`] token (`#1519` `Plan::seal` contract).
pub struct PrefixFamilyPageMapper {
    parity: bool,
    /// Sorted unique CUDA device ordinals referenced by this family's page segments (indexed by
    /// `producer_ready_token`).
    device_ids: Vec<i32>,
    /// `[even_device_id, odd_device_id]` when `parity == true`.
    parity_devices: [i32; 2],
    /// `[even_producer_token, odd_producer_token]` when `parity == true`.
    parity_producer_tokens: [u64; 2],
    /// `[uniform]` for `PageOwners::Uniform`, or `[even_gpu0, odd_gpu1]` for `PageOwners::Parity`.
    templates: Vec<Vec<LinearSegment>>,
    components: Vec<ComponentGroup>,
    leg_specs: Vec<StoreLegSpec>,
    native_unit_rows: u16,
    page_bytes: usize,
}

impl PrefixFamilyPageMapper {
    /// Extracts and exhaustively verifies linear page segment templates across every physical page
    /// `0..family.layout().pages`, grouping homogeneous segment sizes into component vaults.
    ///
    /// Assumes default device IDs (`0` for Uniform; `[0, 1]` for Parity). For multi-GPU Uniform
    /// layouts or live `#1519` Spark vaults, prefer [`Self::from_family_with_devices`] using
    /// `RemoteArenaCopyEngine::device_id_for_range` / `CudaCopyEngine::device_id_for_range`.
    pub fn from_family<M: Clone + Default, F: PrefixFamily<M>>(
        family: &F,
    ) -> Result<Self, KvPagingError> {
        let parity = family.layout().page_owners == PageOwners::Parity;
        if parity {
            // Collect segment keys across EVERY odd physical page so parity pools with >= 4 pages
            // resolve every odd page to GPU 1 and every even page to GPU 0 (Review #5437 Nit #3).
            let mut odd_addrs: BTreeSet<(u64, usize)> = BTreeSet::new();
            for page in (1..family.layout().pages).step_by(2) {
                for r in family.page_segments(page as u32) {
                    odd_addrs.insert((r.addr, r.bytes));
                }
            }
            Self::from_family_with_devices(family, |range| {
                let key = (range.addr, range.bytes);
                if odd_addrs.contains(&key) {
                    Ok(1)
                } else {
                    Ok(0)
                }
            })
        } else {
            Self::from_family_with_devices(family, |_| Ok(0))
        }
    }

    /// Extracts and exhaustively verifies linear page segment templates AND per-segment CUDA GPU
    /// ownership across every physical page `0..family.layout().pages`:
    /// - Under [`PageOwners::Parity`]: verifies every even page's segments live on one GPU `d0`,
    ///   every odd page's segments live on one GPU `d1`, and `d0 != d1`.
    /// - Under [`PageOwners::Uniform`]: groups segments by `(device_id, seg.bytes)` so every
    ///   component vault stays strictly single-GPU (even on 2-GPU Uniform layouts like MiniMax
    ///   Heads/Layers or Hy4 Heads!), never crossing GPU ownership inside a single `#1519`
    ///   `VaultStoreReq`.
    pub fn from_family_with_devices<M: Clone + Default, F: PrefixFamily<M>>(
        family: &F,
        mut resolve_device: impl FnMut(DeviceRange) -> Result<i32, KvPagingError>,
    ) -> Result<Self, KvPagingError> {
        let layout = family.layout();
        if layout.pages == 0 || layout.page_rows == 0 || layout.page_bytes == 0 {
            return Err(KvPagingError::InvalidConfig(
                "PrefixFamilyPageMapper requires positive pages, page_rows, and page_bytes".into(),
            ));
        }
        let subpage_rows = u16::try_from(layout.page_rows)
            .map_err(|_| KvPagingError::Overflow("prefix_mapper_page_rows_u16"))?;
        let parity = layout.page_owners == PageOwners::Parity;
        if parity && (layout.pages < 2 || layout.pages % 2 != 0) {
            return Err(KvPagingError::InvalidConfig(
                "parity PrefixFamilyPageMapper requires an even non-zero page count".into(),
            ));
        }

        let extract_template = |p0: u32, p1: Option<u32>| -> Result<Vec<LinearSegment>, KvPagingError> {
            let s0 = family.page_segments(p0);
            if s0.is_empty() {
                return Err(KvPagingError::InvalidConfig(format!(
                    "PrefixFamily::page_segments({p0}) returned empty segments"
                )));
            }
            let total: usize = s0.iter().map(|r| r.bytes).sum();
            if total != layout.page_bytes {
                return Err(KvPagingError::InvalidConfig(format!(
                    "PrefixFamily::page_segments({p0}) total bytes ({total}) != layout.page_bytes ({})",
                    layout.page_bytes
                )));
            }
            for seg in &s0 {
                if seg.bytes == 0 || seg.bytes % layout.page_rows != 0 {
                    return Err(KvPagingError::InvalidConfig(format!(
                        "segment bytes ({}) must be a positive multiple of page_rows ({})",
                        seg.bytes, layout.page_rows
                    )));
                }
            }
            let s1 = p1.map(|p| family.page_segments(p));
            if let Some(ref s1) = s1 {
                if s1.len() != s0.len() {
                    return Err(KvPagingError::InvalidConfig(
                        "PrefixFamily::page_segments length varies across pages".into(),
                    ));
                }
            }
            let mut out = Vec::with_capacity(s0.len());
            for (idx, seg0) in s0.iter().enumerate() {
                let stride_bytes = if let Some(ref s1) = s1 {
                    let seg1 = s1[idx];
                    if seg1.bytes != seg0.bytes {
                        return Err(KvPagingError::InvalidConfig(
                            "PrefixFamily::page_segments byte sizes vary across pages".into(),
                        ));
                    }
                    let diff = i128::from(seg1.addr) - i128::from(seg0.addr);
                    i64::try_from(diff)
                        .map_err(|_| KvPagingError::Overflow("prefix_mapper_segment_stride"))?
                } else {
                    0
                };
                out.push(LinearSegment {
                    base_addr: seg0.addr,
                    stride_bytes,
                    bytes: seg0.bytes,
                });
            }
            Ok(out)
        };

        let templates = if parity {
            let even = extract_template(0, (layout.pages >= 4).then_some(2))?;
            let odd = extract_template(1, (layout.pages >= 4).then_some(3))?;
            if even.len() != odd.len()
                || even.iter().zip(&odd).any(|(a, b)| a.bytes != b.bytes)
            {
                return Err(KvPagingError::InvalidConfig(
                    "parity even/odd page_segments shapes disagree".into(),
                ));
            }
            vec![even, odd]
        } else {
            vec![extract_template(0, (layout.pages >= 2).then_some(1))?]
        };

        // Resolve template segment CUDA device IDs from page 0 (and page 1 for parity).
        let template_devices: Vec<Vec<i32>> = if parity {
            let even_devs = family
                .page_segments(0)
                .into_iter()
                .map(&mut resolve_device)
                .collect::<Result<Vec<_>, _>>()?;
            let odd_devs = family
                .page_segments(1)
                .into_iter()
                .map(&mut resolve_device)
                .collect::<Result<Vec<_>, _>>()?;
            let d0 = even_devs[0];
            let d1 = odd_devs[0];
            if even_devs.iter().any(|&d| d != d0) || odd_devs.iter().any(|&d| d != d1) {
                return Err(KvPagingError::InvalidConfig(
                    "parity page segments cross GPU ownership within a single page".into(),
                ));
            }
            if d0 == d1 {
                return Err(KvPagingError::InvalidConfig(format!(
                    "parity even and odd pages must live on distinct GPUs (both resolved to GPU {d0})"
                )));
            }
            vec![even_devs, odd_devs]
        } else {
            let devs = family
                .page_segments(0)
                .into_iter()
                .map(&mut resolve_device)
                .collect::<Result<Vec<_>, _>>()?;
            vec![devs]
        };

        // Exhaustively verify every physical page matches its linear template and keeps exact
        // per-segment GPU ownership.
        for page in 0..layout.pages {
            let page_u32 = u32::try_from(page)
                .map_err(|_| KvPagingError::Overflow("prefix_mapper_page_u32"))?;
            if parity && family.page_device(page_u32) != Some((page & 1) as u8) {
                return Err(KvPagingError::InvalidConfig(format!(
                    "parity page {page_u32} reported unexpected page_device {:?}",
                    family.page_device(page_u32)
                )));
            }
            let (tmpl_idx, local) = if parity {
                (page & 1, page >> 1)
            } else {
                (0, page)
            };
            let tmpl = &templates[tmpl_idx];
            let got = family.page_segments(page_u32);
            if got.len() != tmpl.len() {
                return Err(KvPagingError::InvalidConfig(format!(
                    "page {page_u32} segment count {} != template {}",
                    got.len(),
                    tmpl.len()
                )));
            }
            for (seg_idx, (actual, lin)) in got.iter().zip(tmpl.iter()).enumerate() {
                let expected = lin
                    .range_for(local)
                    .ok_or(KvPagingError::Overflow("prefix_mapper_verify_range"))?;
                if *actual != expected {
                    return Err(KvPagingError::InvalidConfig(format!(
                        "page {page_u32} segment {seg_idx} is non-linear (got {actual:?}, expected {expected:?})"
                    )));
                }
                if page >= templates.len() {
                    let dev = resolve_device(*actual)?;
                    let expected_dev = template_devices[tmpl_idx][seg_idx];
                    if dev != expected_dev {
                        return Err(KvPagingError::InvalidConfig(format!(
                            "page {page_u32} segment {seg_idx} GPU ownership {dev} differs from template GPU {expected_dev}"
                        )));
                    }
                }
            }
        }

        // Collect sorted unique CUDA device IDs (indexed by `producer_ready_token`).
        let mut device_ids: Vec<i32> = template_devices
            .iter()
            .flat_map(|devs| devs.iter().copied())
            .collect();
        device_ids.sort_unstable();
        device_ids.dedup();
        if device_ids.is_empty() {
            return Err(KvPagingError::InvalidConfig(
                "PrefixFamilyPageMapper resolved zero CUDA devices".into(),
            ));
        }
        let token_for = |dev: i32| -> u64 {
            device_ids
                .binary_search(&dev)
                .expect("device_id collected from template_devices") as u64
        };

        let (parity_devices, parity_producer_tokens) = if parity {
            let d0 = template_devices[0][0];
            let d1 = template_devices[1][0];
            ([d0, d1], [token_for(d0), token_for(d1)])
        } else {
            ([device_ids[0], device_ids[0]], [0, 0])
        };

        // Group segments into `#1519`-compatible homogeneous single-GPU component vaults:
        // - Parity: group by `seg.bytes` (each single page already lives wholly on 1 GPU).
        // - Uniform: group by `(owner_device_id, seg.bytes)` so TP2 Uniform layouts keep every
        //   vault strictly single-GPU (never violating `#1519` `Plan::seal`).
        let mut groups: Vec<(i32, usize, Vec<usize>)> = Vec::new();
        for (idx, seg) in templates[0].iter().enumerate() {
            let group_dev = if parity {
                0
            } else {
                template_devices[0][idx]
            };
            if let Some((_, _, indices)) = groups
                .iter_mut()
                .find(|(dev, sz, _)| *dev == group_dev && *sz == seg.bytes)
            {
                indices.push(idx);
            } else {
                groups.push((group_dev, seg.bytes, vec![idx]));
            }
        }
        let mut components = Vec::with_capacity(groups.len());
        let mut leg_specs = Vec::with_capacity(groups.len());
        for (vault_idx, (owner_device_id, seg_bytes, segment_indices)) in groups.into_iter().enumerate()
        {
            let page = KvBankPage {
                page_bytes: seg_bytes as u64,
                records_per_page: layout.page_rows as u64,
                record_bytes: (seg_bytes / layout.page_rows) as u64,
                format_version: 1,
                bms: None,
            };
            let producer_token = if parity {
                0
            } else {
                token_for(owner_device_id)
            };
            let owner_rank = if parity { 0 } else { producer_token as u16 };
            components.push(ComponentGroup {
                page,
                segment_indices,
                owner_device_id,
                producer_token,
            });
            leg_specs.push(StoreLegSpec {
                vault_id: vault_idx as u32,
                owner_rank,
                format_tag: (vault_idx as u64) + 1,
                subpage_rows,
            });
        }

        Ok(Self {
            parity,
            device_ids,
            parity_devices,
            parity_producer_tokens,
            templates,
            components,
            leg_specs,
            native_unit_rows: subpage_rows,
            page_bytes: layout.page_bytes,
        })
    }

    pub fn device_ids(&self) -> &[i32] {
        &self.device_ids
    }

    pub fn component_specs(&self) -> Vec<(u32, KvBankPage)> {
        self.components
            .iter()
            .map(|c| (c.segment_indices.len() as u32, c.page))
            .collect()
    }

    /// Builds an [`AdmissionFamilyKvTierSpec`] matching this mapper's exact homogeneous single-GPU
    /// component vaults for [`plan_ract_bundles`] and [`SparkVaultRegistry::apply_family_spec`].
    pub fn admission_spec(
        &self,
        family: &'static str,
        kv_format: &'static str,
        reserved_vault_slots: u64,
    ) -> AdmissionFamilyKvTierSpec {
        const COMPONENT_NAMES: [&str; 8] = [
            "comp0", "comp1", "comp2", "comp3", "comp4", "comp5", "comp6", "comp7",
        ];
        let components = self
            .components
            .iter()
            .enumerate()
            .map(|(idx, c)| ComponentVaultSpec {
                name: COMPONENT_NAMES.get(idx).copied().unwrap_or("comp"),
                page: c.page,
                group_banks: c.segment_indices.len() as u32,
                slots_per_native_unit: 1,
                reserved_slots: reserved_vault_slots,
            })
            .collect();
        AdmissionFamilyKvTierSpec {
            family,
            kv_format,
            native_unit_rows: self.native_unit_rows,
            components,
        }
    }

    pub fn page_bytes(&self) -> usize {
        self.page_bytes
    }

    fn page_ranges_for_component(&self, page: u32, comp: &ComponentGroup) -> Vec<DeviceRange> {
        let (tmpl, local) = if self.parity {
            (&self.templates[(page as usize) & 1], (page as usize) >> 1)
        } else {
            (&self.templates[0], page as usize)
        };
        let mut out = Vec::with_capacity(comp.segment_indices.len());
        for &idx in &comp.segment_indices {
            if let Some(range) = tmpl[idx].range_for(local) {
                out.push(range);
            }
        }
        out
    }
}

impl KvTierPageMapper for PrefixFamilyPageMapper {
    fn store_leg_specs(&self, _tier: BackingTier) -> &[StoreLegSpec] {
        &self.leg_specs
    }

    fn build_store_reqs(
        &mut self,
        _tier: BackingTier,
        unit_pages: &[u32],
        legs: &[ComponentLeg],
    ) -> Vec<VaultStoreReq> {
        if unit_pages.len() != 1 || legs.len() != self.components.len() {
            return Vec::new();
        }
        let page = unit_pages[0];
        let parity_half = (page as usize) & 1;
        self.components
            .iter()
            .zip(legs)
            .map(|(comp, leg)| {
                let (device_id, producer_ready_token) = if self.parity {
                    (
                        self.parity_devices[parity_half],
                        self.parity_producer_tokens[parity_half],
                    )
                } else {
                    (comp.owner_device_id, comp.producer_token)
                };
                VaultStoreReq {
                    vault_id: leg.vault_id,
                    slot: leg.slot,
                    generation: leg.generation,
                    bank_ranges: self.page_ranges_for_component(page, comp),
                    producer_ready_token,
                    device_id,
                }
            })
            .collect()
    }

    fn build_fetch_reqs(
        &mut self,
        _tier: BackingTier,
        unit_idx: usize,
        frames: &[(u32, u64)],
        legs: &[ComponentLeg],
    ) -> Vec<VaultFetchReq> {
        if frames.len() != 1 || legs.len() != self.components.len() {
            return Vec::new();
        }
        let page = frames[0].0;
        let parity_half = (page as usize) & 1;
        // Under PageOwners::Parity, logical unit `unit_idx` MUST land on matching GPU parity.
        if self.parity && parity_half != (unit_idx & 1) {
            return Vec::new();
        }
        self.components
            .iter()
            .zip(legs)
            .map(|(comp, leg)| {
                let dst_ranges = self
                    .page_ranges_for_component(page, comp)
                    .into_iter()
                    .enumerate()
                    .map(|(bank, r)| (bank as u32, r))
                    .collect();
                let device_id = if self.parity {
                    self.parity_devices[parity_half]
                } else {
                    comp.owner_device_id
                };
                VaultFetchReq {
                    vault_id: leg.vault_id,
                    slot: leg.slot,
                    generation: leg.generation,
                    dst_ranges,
                    device_id,
                }
            })
            .collect()
    }
}

struct CudaComponentPool {
    layout: KvVaultLayout,
    geometry: VaultComponentGeometry,
    slots: SlotPool,
    sealed_gen: Vec<Option<u64>>,
    slot_offset: usize,
    bank_bytes: usize,
}

struct CudaTicketState {
    event: Event,
    vault_id: u32,
    slot: u32,
    generation: u64,
    is_seal: bool,
    terminal: Option<VaultStatus>,
}

struct CudaPrefixHostVaultState {
    pools: Vec<CudaComponentPool>,
    chunks: Vec<HostChunk>,
    slots_per_chunk: usize,
    page_bytes: usize,
    total_pinned_bytes: u64,
    health: TierHealth,
    next_ticket: u64,
    tickets: BTreeMap<u64, CudaTicketState>,
}

impl CudaPrefixHostVaultState {
    fn host_range_for(
        &self,
        vault_id: u32,
        slot: u32,
        bank: u32,
    ) -> Result<HostRange, KvPagingError> {
        let pool = self
            .pools
            .get(vault_id as usize)
            .ok_or(KvPagingError::UnknownVault { vault_id })?;
        let slot_idx = slot as usize;
        let chunk_idx = slot_idx / self.slots_per_chunk;
        let in_chunk_slot = slot_idx % self.slots_per_chunk;
        let chunk = self.chunks.get(chunk_idx).ok_or_else(|| {
            KvPagingError::Rejected(format!("slot {slot} chunk index {chunk_idx} out of bounds"))
        })?;
        let offset = in_chunk_slot
            .checked_mul(self.page_bytes)
            .and_then(|o| o.checked_add(pool.slot_offset))
            .and_then(|o| o.checked_add((bank as usize).checked_mul(pool.bank_bytes)?))
            .ok_or(KvPagingError::Overflow("cuda_host_vault_offset"))?;
        if offset
            .checked_add(pool.bank_bytes)
            .is_none_or(|end| end > chunk.bytes)
        {
            return Err(KvPagingError::Rejected(format!(
                "slot {slot} bank {bank} range exceeds pinned chunk {} bytes",
                chunk.bytes
            )));
        }
        Ok(HostRange {
            chunk: chunk.id,
            offset,
            bytes: pool.bank_bytes,
        })
    }
}

/// Real pinned-DDR5 [`ServingVault`] backed by the sole [`CudaCopyEngine`] inside
/// `PrefixCache<HostCopyEngine<'a>, M>` (`Tag::prefix("shared/prefix-host")`, `other_bytes == 0`,
/// zero steady-state allocations, real async CUDA D2H/H2D transfers + events).
pub struct CudaPrefixHostVault {
    state: CudaPrefixHostVaultState,
}

impl CudaPrefixHostVault {
    /// Preallocates pinned host chunks strictly within `quota_bytes` through `cuda` WITHOUT
    /// calling `cuda.chunks_reserved` yet (so callers combining KV + mark chunks on one
    /// `CudaCopyEngine` call `chunks_reserved` once with the combined chunk count).
    pub(crate) fn new_unreserved(
        cuda: &mut CudaCopyEngine<'_>,
        components: &[(u32, KvBankPage)],
        page_bytes: usize,
        quota_bytes: u64,
    ) -> Result<Self, KvPagingError> {
        if components.is_empty() || page_bytes == 0 {
            return Err(KvPagingError::InvalidConfig(
                "CudaPrefixHostVault requires non-empty components and positive page_bytes".into(),
            ));
        }
        let total_slots_u64 = quota_bytes / (page_bytes as u64);
        if total_slots_u64 == 0 {
            return Err(KvPagingError::InvalidConfig(format!(
                "HOST_CACHE_BYTES ({quota_bytes} B) cannot hold even one KV page ({page_bytes} B)"
            )));
        }
        let total_slots = u32::try_from(total_slots_u64.min(u64::from(u32::MAX)))
            .map_err(|_| KvPagingError::Overflow("cuda_host_vault_slots"))?;
        let total_slots_usize = total_slots as usize;

        let mut pools = Vec::with_capacity(components.len());
        let mut slot_offset = 0usize;
        for &(group_banks, page) in components {
            let bank_bytes = usize::try_from(page.page_bytes)
                .map_err(|_| KvPagingError::Overflow("cuda_host_bank_bytes"))?;
            let comp_bytes = (group_banks as usize)
                .checked_mul(bank_bytes)
                .ok_or(KvPagingError::Overflow("cuda_host_comp_bytes"))?;
            let layout = KvVaultLayout::new(u64::from(total_slots), group_banks, page, 1)
                .map_err(|e| KvPagingError::InvalidConfig(format!("vault layout error: {e}")))?;
            let geometry = VaultComponentGeometry::full_density(layout)?;
            let slots = SlotPool::new(total_slots)?;
            pools.push(CudaComponentPool {
                layout,
                geometry,
                slots,
                sealed_gen: vec![None; total_slots_usize],
                slot_offset,
                bank_bytes,
            });
            slot_offset = slot_offset
                .checked_add(comp_bytes)
                .ok_or(KvPagingError::Overflow("cuda_host_slot_offset"))?;
        }
        if slot_offset != page_bytes {
            return Err(KvPagingError::InvalidConfig(format!(
                "component bytes sum ({slot_offset}) != page_bytes ({page_bytes})"
            )));
        }

        let chunk_cap = (KV_TIER_PINNED_CHUNK_CAP_BYTES as usize).max(page_bytes);
        let slots_per_chunk = (chunk_cap / page_bytes).max(1);
        let mut chunks = Vec::new();
        let mut remaining = total_slots_usize;
        let mut total_pinned_bytes = 0u64;
        while remaining > 0 {
            let take = remaining.min(slots_per_chunk);
            let bytes = take
                .checked_mul(page_bytes)
                .ok_or(KvPagingError::Overflow("cuda_host_chunk_bytes"))?;
            match cuda.allocate_chunk(bytes) {
                Ok(chunk) => {
                    total_pinned_bytes = total_pinned_bytes
                        .checked_add(bytes as u64)
                        .ok_or(KvPagingError::Overflow("cuda_host_total_pinned"))?;
                    chunks.push(chunk);
                    remaining -= take;
                }
                Err(err) => {
                    for chunk in chunks.drain(..) {
                        let _ = cuda.release_chunk(chunk);
                    }
                    return Err(KvPagingError::InvalidConfig(format!(
                        "failed to allocate pinned KV tier chunk ({bytes} B): {err:#}"
                    )));
                }
            }
        }

        Ok(Self {
            state: CudaPrefixHostVaultState {
                pools,
                chunks,
                slots_per_chunk,
                page_bytes,
                total_pinned_bytes,
                health: TierHealth::Active,
                next_ticket: 1,
                tickets: BTreeMap::new(),
            },
        })
    }

    /// Preallocates pinned host chunks strictly within `quota_bytes` through `cuda` and publishes
    /// measured page-table overhead via `cuda.chunks_reserved`.
    pub fn new(
        cuda: &mut CudaCopyEngine<'_>,
        components: &[(u32, KvBankPage)],
        page_bytes: usize,
        quota_bytes: u64,
    ) -> Result<Self, KvPagingError> {
        let mut vault = Self::new_unreserved(cuda, components, page_bytes, quota_bytes)?;
        if let Err(err) = cuda.chunks_reserved(vault.chunk_count()) {
            vault.release_chunks_on(cuda);
            return Err(KvPagingError::InvalidConfig(format!(
                "failed to publish pinned KV tier mapping cost: {err:#}"
            )));
        }
        Ok(vault)
    }

    pub(crate) fn release_chunks_on(&mut self, cuda: &mut CudaCopyEngine<'_>) {
        for chunk in self.state.chunks.drain(..) {
            let _ = cuda.release_chunk(chunk);
        }
    }

    pub fn total_pinned_bytes(&self) -> u64 {
        self.state.total_pinned_bytes
    }

    pub fn chunk_count(&self) -> usize {
        self.state.chunks.len()
    }
}

struct CudaVaultSession<'s, 'a> {
    cuda: &'s mut CudaCopyEngine<'a>,
    state: &'s mut CudaPrefixHostVaultState,
}

impl CudaVaultSession<'_, '_> {
    fn poll_one(&mut self, id: u64) {
        let Some(t) = self.state.tickets.get(&id) else {
            return;
        };
        if t.terminal.is_some() {
            return;
        }
        let event = t.event;
        match self.cuda.completed(event) {
            Ok(true) => {
                if let Some(t) = self.state.tickets.get_mut(&id) {
                    if t.is_seal {
                        let Some(pool) = self.state.pools.get_mut(t.vault_id as usize) else {
                            t.terminal = Some(VaultStatus::Failed {
                                quiescent: true,
                                reason: format!("seal completion unknown vault {}", t.vault_id),
                            });
                            return;
                        };
                        match pool
                            .slots
                            .validate_reserved(t.vault_id, t.slot, t.generation)
                        {
                            Ok(()) => {
                                if let Some(entry) = pool.sealed_gen.get_mut(t.slot as usize) {
                                    *entry = Some(t.generation);
                                }
                            }
                            Err(err) => {
                                t.terminal = Some(VaultStatus::Failed {
                                    quiescent: true,
                                    reason: format!("seal completion slot validation failed: {err}"),
                                });
                                return;
                            }
                        }
                    }
                    t.terminal = Some(if t.is_seal {
                        VaultStatus::Sealed
                    } else {
                        VaultStatus::CompleteGpuVisible
                    });
                }
            }
            Ok(false) => {}
            Err(err) => {
                let reason = format!("CUDA KV tier event poll failed: {err:#}");
                self.state.health = TierHealth::Down {
                    quiescent: false,
                    reason: reason.clone(),
                };
                if let Some(t) = self.state.tickets.get_mut(&id) {
                    t.terminal = Some(VaultStatus::Failed {
                        quiescent: false,
                        reason,
                    });
                }
            }
        }
    }
}

impl BackingVault for CudaVaultSession<'_, '_> {
    fn tier(&self) -> BackingTier {
        BackingTier::HostDdr5
    }

    fn health(&self) -> &TierHealth {
        &self.state.health
    }

    fn vault_count(&self) -> usize {
        self.state.pools.len()
    }

    fn vault_layout(&self, vault_id: u32) -> Result<KvVaultLayout, KvPagingError> {
        self.state
            .pools
            .get(vault_id as usize)
            .map(|p| p.layout)
            .ok_or(KvPagingError::UnknownVault { vault_id })
    }

    fn vault_geometry(&self, vault_id: u32) -> Result<VaultComponentGeometry, KvPagingError> {
        self.state
            .pools
            .get(vault_id as usize)
            .map(|p| p.geometry.clone())
            .ok_or(KvPagingError::UnknownVault { vault_id })
    }

    fn vault_capacity(&self, vault_id: u32) -> Result<u32, KvPagingError> {
        self.state
            .pools
            .get(vault_id as usize)
            .map(|p| p.slots.capacity)
            .ok_or(KvPagingError::UnknownVault { vault_id })
    }

    fn vault_free_slots(&self, vault_id: u32) -> Result<u32, KvPagingError> {
        self.state
            .pools
            .get(vault_id as usize)
            .map(|p| p.slots.free_len())
            .ok_or(KvPagingError::UnknownVault { vault_id })
    }

    fn destination_address_space(&self, _device_id: u32) -> u64 {
        // Unified CUDA UVA address space enforced by `CudaCopyEngine::Regions`.
        0
    }

    fn reserve_slot(&mut self, vault_id: u32) -> Result<(u32, u64), KvPagingError> {
        if let TierHealth::Down { quiescent, reason } = &self.state.health {
            return Err(KvPagingError::TierDown {
                tier: BackingTier::HostDdr5,
                quiescent: *quiescent,
                reason: reason.clone(),
            });
        }
        let pool = self
            .state
            .pools
            .get_mut(vault_id as usize)
            .ok_or(KvPagingError::UnknownVault { vault_id })?;
        pool.slots.reserve(vault_id)
    }

    fn release_slot(
        &mut self,
        vault_id: u32,
        slot: u32,
        generation: u64,
    ) -> Result<(), KvPagingError> {
        if self.state.tickets.values().any(|t| {
            t.terminal.is_none()
                && t.vault_id == vault_id
                && t.slot == slot
                && t.generation == generation
        }) {
            return Err(KvPagingError::Rejected(format!(
                "cannot release vault {vault_id} slot {slot} generation {generation} while an async CUDA copy ticket is still pending"
            )));
        }
        let pool = self
            .state
            .pools
            .get_mut(vault_id as usize)
            .ok_or(KvPagingError::UnknownVault { vault_id })?;
        pool.slots.release(vault_id, slot, generation)?;
        if let Some(entry) = pool.sealed_gen.get_mut(slot as usize) {
            *entry = None;
        }
        Ok(())
    }

    fn submit_seal(&mut self, req: &VaultStoreReq) -> Result<BackingTicket, KvPagingError> {
        if let TierHealth::Down { quiescent, reason } = &self.state.health {
            return Err(KvPagingError::TierDown {
                tier: BackingTier::HostDdr5,
                quiescent: *quiescent,
                reason: reason.clone(),
            });
        }
        let pool = self
            .state
            .pools
            .get(req.vault_id as usize)
            .ok_or(KvPagingError::UnknownVault {
                vault_id: req.vault_id,
            })?;
        validate_seal_request(req.vault_id, pool.layout, &pool.slots, req)?;
        self.cuda
            .check_registered(&req.bank_ranges)
            .map_err(|e| KvPagingError::Rejected(format!("unregistered KV store range: {e:#}")))?;

        let mut copies = Vec::with_capacity(req.bank_ranges.len());
        for (bank, &dev_range) in req.bank_ranges.iter().enumerate() {
            let host_range = self.state.host_range_for(req.vault_id, req.slot, bank as u32)?;
            copies.push((dev_range, host_range));
        }

        if let Err(err) = self.cuda.d2h_many(Stream::Store, &copies) {
            let reason = format!("CUDA KV tier d2h_many failed: {err:#}");
            self.state.health = TierHealth::Down {
                quiescent: false,
                reason: reason.clone(),
            };
            return Err(KvPagingError::Transport {
                quiescent: false,
                reason,
            });
        }
        let event = match self.cuda.record(Stream::Store) {
            Ok(ev) => ev,
            Err(err) => {
                let reason = format!("CUDA KV tier store event record failed: {err:#}");
                self.state.health = TierHealth::Down {
                    quiescent: false,
                    reason: reason.clone(),
                };
                return Err(KvPagingError::Transport {
                    quiescent: false,
                    reason,
                });
            }
        };
        let id = self.state.next_ticket;
        self.state.next_ticket = self
            .state
            .next_ticket
            .checked_add(1)
            .ok_or(KvPagingError::Overflow("cuda_host_ticket_id"))?;
        self.state.tickets.insert(
            id,
            CudaTicketState {
                event,
                vault_id: req.vault_id,
                slot: req.slot,
                generation: req.generation,
                is_seal: true,
                terminal: None,
            },
        );
        Ok(BackingTicket::Host(id))
    }

    fn submit_fetch(&mut self, req: &VaultFetchReq) -> Result<BackingTicket, KvPagingError> {
        if let TierHealth::Down { quiescent, reason } = &self.state.health {
            return Err(KvPagingError::TierDown {
                tier: BackingTier::HostDdr5,
                quiescent: *quiescent,
                reason: reason.clone(),
            });
        }
        let pool = self
            .state
            .pools
            .get(req.vault_id as usize)
            .ok_or(KvPagingError::UnknownVault {
                vault_id: req.vault_id,
            })?;
        validate_fetch_request(req.vault_id, pool.layout, &pool.slots, req)?;
        if pool.sealed_gen.get(req.slot as usize).copied().flatten() != Some(req.generation) {
            return Err(KvPagingError::Rejected(format!(
                "vault {} slot {} generation {} is not sealed",
                req.vault_id, req.slot, req.generation
            )));
        }
        let dst_only: Vec<DeviceRange> = req.dst_ranges.iter().map(|&(_, r)| r).collect();
        self.cuda
            .check_registered(&dst_only)
            .map_err(|e| KvPagingError::Rejected(format!("unregistered KV fetch range: {e:#}")))?;

        let mut copies = Vec::with_capacity(req.dst_ranges.len());
        for &(bank, dev_range) in &req.dst_ranges {
            let host_range = self.state.host_range_for(req.vault_id, req.slot, bank)?;
            copies.push((host_range, dev_range));
        }

        if let Err(err) = self.cuda.h2d_many(Stream::Restore, &copies) {
            let reason = format!("CUDA KV tier h2d_many failed: {err:#}");
            self.state.health = TierHealth::Down {
                quiescent: false,
                reason: reason.clone(),
            };
            return Err(KvPagingError::Transport {
                quiescent: false,
                reason,
            });
        }
        let event = match self.cuda.record(Stream::Restore) {
            Ok(ev) => ev,
            Err(err) => {
                let reason = format!("CUDA KV tier restore event record failed: {err:#}");
                self.state.health = TierHealth::Down {
                    quiescent: false,
                    reason: reason.clone(),
                };
                return Err(KvPagingError::Transport {
                    quiescent: false,
                    reason,
                });
            }
        };
        let id = self.state.next_ticket;
        self.state.next_ticket = self
            .state
            .next_ticket
            .checked_add(1)
            .ok_or(KvPagingError::Overflow("cuda_host_ticket_id"))?;
        self.state.tickets.insert(
            id,
            CudaTicketState {
                event,
                vault_id: req.vault_id,
                slot: req.slot,
                generation: req.generation,
                is_seal: false,
                terminal: None,
            },
        );
        Ok(BackingTicket::Host(id))
    }

    fn drive(&mut self) -> Result<(), KvPagingError> {
        let ids: Vec<u64> = self
            .state
            .tickets
            .iter()
            .filter_map(|(&id, t)| t.terminal.is_none().then_some(id))
            .collect();
        for id in ids {
            self.poll_one(id);
        }
        Ok(())
    }

    fn poll_ticket(&mut self, ticket: BackingTicket) -> VaultStatus {
        let BackingTicket::Host(id) = ticket else {
            return VaultStatus::Closed;
        };
        self.poll_one(id);
        let ready = self
            .state
            .tickets
            .get_mut(&id)
            .and_then(|t| t.terminal.take());
        match ready {
            Some(status) => {
                self.state.tickets.remove(&id);
                status
            }
            None if self.state.tickets.contains_key(&id) => VaultStatus::Pending,
            None => VaultStatus::Closed,
        }
    }

    fn has_pending_work(&self) -> bool {
        !self.state.tickets.is_empty()
    }

    fn mark_down(&mut self, quiescent: bool, reason: String) {
        if self.state.health.is_active() {
            self.state.health = TierHealth::Down { quiescent, reason };
        }
    }
}

impl<'a, M: Clone + Default> ServingVault<HostCopyEngine<'a>, M> for CudaPrefixHostVault {
    fn backing_tier(&self) -> BackingTier {
        BackingTier::HostDdr5
    }

    fn access_vault(
        &mut self,
        cache: &mut PrefixCache<HostCopyEngine<'a>, M>,
        f: &mut dyn FnMut(&mut dyn BackingVault),
    ) -> Result<(), KvPagingError> {
        let cuda = cache
            .host_engine_mut()
            .and_then(HostCopyEngine::as_cuda_mut)
            .ok_or_else(|| {
                KvPagingError::InvalidConfig(
                    "PrefixCache does not own a CudaCopyEngine for HostDdr5 KV tiering".into(),
                )
            })?;
        let mut session = CudaVaultSession {
            cuda,
            state: &mut self.state,
        };
        f(&mut session);
        Ok(())
    }
}

/// Self-contained pinned-DDR5 [`ServingVault`] owning its own [`CudaCopyEngine`] (for use as
/// the Host DDR5 fallback in `KV_TIER=spark-ddr5` while `PrefixCache` holds
/// `HostCopyEngine::Remote`, or as a standalone CUDA host vault).
///
/// Shares the exact same `CudaPrefixHostVaultState` / `CudaVaultSession` transfer path and
/// publishes exact pinned allocation receipts (`other_bytes == 0`).
pub struct OwnedCudaPrefixHostVault<'a> {
    cuda: CudaCopyEngine<'a>,
    state: CudaPrefixHostVaultState,
}

impl<'a> OwnedCudaPrefixHostVault<'a> {
    pub fn new(
        mut cuda: CudaCopyEngine<'a>,
        components: &[(u32, KvBankPage)],
        page_bytes: usize,
        quota_bytes: u64,
    ) -> Result<Self, KvPagingError> {
        let inner = CudaPrefixHostVault::new(&mut cuda, components, page_bytes, quota_bytes)?;
        Ok(Self {
            cuda,
            state: inner.state,
        })
    }

    pub fn total_pinned_bytes(&self) -> u64 {
        self.state.total_pinned_bytes
    }

    pub fn chunk_count(&self) -> usize {
        self.state.chunks.len()
    }
}

impl Drop for OwnedCudaPrefixHostVault<'_> {
    fn drop(&mut self) {
        let _ = self.cuda.synchronize(Stream::Store);
        let _ = self.cuda.synchronize(Stream::Restore);
        for chunk in self.state.chunks.drain(..) {
            let _ = self.cuda.release_chunk(chunk);
        }
    }
}

impl<E: CopyEngine, M> ServingVault<E, M> for OwnedCudaPrefixHostVault<'_> {
    fn backing_tier(&self) -> BackingTier {
        BackingTier::HostDdr5
    }

    fn access_vault(
        &mut self,
        _cache: &mut PrefixCache<E, M>,
        f: &mut dyn FnMut(&mut dyn BackingVault),
    ) -> Result<(), KvPagingError> {
        let mut session = CudaVaultSession {
            cuda: &mut self.cuda,
            state: &mut self.state,
        };
        f(&mut session);
        Ok(())
    }

    fn allocation_receipts(
        &self,
        inventory: &mut crate::shared::memory::receipts::Inventory<'_>,
        name: &str,
    ) -> anyhow::Result<()> {
        self.cuda.allocation_receipts(inventory, name)
    }
}

/// Pinned-DDR5 [`ServingVault`] sharing one `Rc<RefCell<CudaCopyEngine<'a>>>` with
/// `RcCudaMarkSideVault` under `KV_TIER=spark-ddr5` on mark-bearing families so fallback KV pages
/// and vaulted positional marks share ONE `CudaCopyEngine`, ONE stream pair/GPU, ONE
/// `chunks_reserved` call, and ONE `allocation_receipts` accounting pass (`other_bytes == 0`).
pub(crate) struct RcCudaPrefixHostVault<'a> {
    cuda: Rc<RefCell<CudaCopyEngine<'a>>>,
    state: CudaPrefixHostVaultState,
}

impl<'a> RcCudaPrefixHostVault<'a> {
    pub(crate) fn new_unreserved(
        cuda: Rc<RefCell<CudaCopyEngine<'a>>>,
        components: &[(u32, KvBankPage)],
        page_bytes: usize,
        quota_bytes: u64,
    ) -> Result<Self, KvPagingError> {
        let inner = CudaPrefixHostVault::new_unreserved(
            &mut cuda.borrow_mut(),
            components,
            page_bytes,
            quota_bytes,
        )?;
        Ok(Self {
            cuda,
            state: inner.state,
        })
    }

    pub(crate) fn chunk_count(&self) -> usize {
        self.state.chunks.len()
    }

    pub(crate) fn total_pinned_bytes(&self) -> u64 {
        self.state.total_pinned_bytes
    }
}

impl Drop for RcCudaPrefixHostVault<'_> {
    fn drop(&mut self) {
        let mut cuda = self.cuda.borrow_mut();
        let _ = cuda.synchronize(Stream::Store);
        let _ = cuda.synchronize(Stream::Restore);
        for chunk in self.state.chunks.drain(..) {
            let _ = cuda.release_chunk(chunk);
        }
    }
}

impl<E: CopyEngine, M> ServingVault<E, M> for RcCudaPrefixHostVault<'_> {
    fn backing_tier(&self) -> BackingTier {
        BackingTier::HostDdr5
    }

    fn access_vault(
        &mut self,
        _cache: &mut PrefixCache<E, M>,
        f: &mut dyn FnMut(&mut dyn BackingVault),
    ) -> Result<(), KvPagingError> {
        let mut cuda = self.cuda.borrow_mut();
        let mut session = CudaVaultSession {
            cuda: &mut cuda,
            state: &mut self.state,
        };
        f(&mut session);
        Ok(())
    }

    fn allocation_receipts(
        &self,
        inventory: &mut crate::shared::memory::receipts::Inventory<'_>,
        name: &str,
    ) -> anyhow::Result<()> {
        self.cuda.borrow().allocation_receipts(inventory, name)
    }
}

/// Derives bounded `#1519` [`VaultLimits`] from a mapper's component list and concurrent-unit
/// budget so every component leg fits inside preallocated vault ticket/op descriptors without
/// runtime reallocation.
pub fn default_spark_vault_limits(
    components: &[(u32, KvBankPage)],
    max_units_in_flight: usize,
) -> VaultLimits {
    let max_banks = components
        .iter()
        .map(|&(banks, _)| banks as usize)
        .max()
        .unwrap_or(1);
    let tickets = (components.len().saturating_mul(max_units_in_flight.max(1)).saturating_mul(2))
        .max(16);
    let ops_per_ticket = (max_banks.saturating_mul(4)).max(64);
    VaultLimits {
        tickets,
        ops_per_ticket,
        timeout: Duration::from_secs(30),
    }
}

/// Builds one recorded [`ProducerReady`] event per CUDA device ordinal in `device_ids`.
///
/// The runtime drains `family.drain()` before submitting `seal_pages` on inactive
/// `sole_owner_pages`, so each recorded event strictly satisfies `#1519` `Plan::seal`'s
/// `producer_ready.recorded` and owning-device checks without racing active compute streams.
fn build_recorded_producers<'a>(
    library: &'a NativeLibrary,
    device_ids: &[i32],
) -> anyhow::Result<Vec<ProducerReady<'a>>> {
    anyhow::ensure!(
        !device_ids.is_empty(),
        "Spark KV tiering requires at least one registered CUDA device for ProducerReady events"
    );
    let mut producers = Vec::with_capacity(device_ids.len());
    for &id in device_ids {
        let dev = Device { library, id };
        let stream = DeviceStream::new(dev)?;
        let mut producer = ProducerReady::new(dev)?;
        producer.record(&stream)?;
        stream.drain()?;
        producers.push(producer);
    }
    Ok(producers)
}

/// Live startup configuration for [`build_shared_kv_tier_runtime_with_spark`].
pub struct SparkKvTierFactoryConfig<'a> {
    pub library: &'a NativeLibrary,
    /// Optional Host DDR5 fallback `(CudaCopyEngine, admitted_quota_bytes)`:
    /// - Required (`Some` with `quota_bytes > 0`) when `KV_TIER=spark-ddr5` (and for mark-bearing
    ///   families, must also register GPU mark arena owners so DDR5 fallback KV and vaulted
    ///   positional marks share one `CudaCopyEngine` + `HOST_CACHE_BYTES` budget).
    /// - Must be `None` when `KV_TIER=spark` (fail closed so no extra DDR5 is silently pinned).
    pub fallback_ddr5: Option<(CudaCopyEngine<'a>, u64)>,
    /// Optional Host DDR5 positional-mark side-payload engine `(CudaCopyEngine, admitted_quota_bytes)`:
    /// - Required (`Some` with `quota_bytes > 0`) when `KV_TIER=spark` on mark-bearing families
    ///   (`layout.mark_bytes > 0`); registers ONLY GPU mark arena owners (KV pages stay strictly
    ///   on Spark `#1519` vaults).
    /// - Must be `None` on mark-free families and under `KV_TIER=spark-ddr5` (which shares
    ///   `fallback_ddr5`).
    pub mark_host_ddr5: Option<(CudaCopyEngine<'a>, u64)>,
    /// Whether the operator explicitly supplied `HOST_CACHE_BYTES=<bytes>` (`true`) rather than
    /// leaving it at `HOST_CACHE_BYTES=auto` (`false`). Passed explicitly because some families
    /// (such as GLM-5.4 and Ling-3.3) materialize `planned.prefix(&args.prefix)` as
    /// `HostBudget::Bytes(quota_bytes)` even for `auto`.
    pub explicit_host_budget: bool,
    /// Optional precomputed [`KvTierHostVaultPlan`] from placement admission (`#1623`).
    /// When provided, startup asserts exact chunk-for-chunk and byte-for-byte parity between the
    /// planner's admitted host-vault charge and the live runtime plan before allocating chunks.
    pub planned_host_vault: Option<KvTierHostVaultPlan>,
    /// Reserved vault slots per component subtracted before net-bundle capacity (default 0).
    pub reserved_vault_slots: u64,
    /// Minimum required net logical tokens (`KV_MIN_TOKENS`; 0 requires `>= 1` complete vault unit).
    pub kv_min_tokens: u64,
    /// Optional explicit `#1519` descriptor limits (`None` derives via [`default_spark_vault_limits`]).
    pub vault_limits: Option<VaultLimits>,
    /// Topology label for telemetry/diagnostics (e.g. `"2xRTX+4xSpark"`).
    pub topology: String,
    /// KV format label for telemetry/diagnostics (e.g. `"fp8"`).
    pub kv_format: &'static str,
}

fn boundary_check_pages(pages: usize) -> BTreeSet<u32> {
    let mut check_pages = BTreeSet::new();
    if pages == 0 {
        return check_pages;
    }
    check_pages.insert(0u32);
    if pages > 1 {
        check_pages.insert(1u32);
        check_pages.insert((pages - 1) as u32);
    }
    if pages > 2 {
        check_pages.insert((pages - 2) as u32);
    }
    check_pages
}

fn validate_spark_engine_ready<B: RemoteArenaBackend>(
    family: &str,
    mode: KvTierMode,
    engine: &RemoteArenaCopyEngine<'_, B>,
) -> anyhow::Result<()> {
    anyhow::ensure!(
        engine.num_ranks() > 0,
        "KV_TIER={} for family '{family}' requires at least one connected Spark rank",
        mode.label()
    );
    anyhow::ensure!(
        !engine.is_terminal(),
        "KV_TIER={} for family '{family}' refused: Spark RemoteArenaCopyEngine is terminal",
        mode.label()
    );
    anyhow::ensure!(
        engine.owner_landing_verified(),
        "KV_TIER={} for family '{family}' refused: GPUDirect dma-buf owner GPU landing ordering is unverified",
        mode.label()
    );
    if let Some(budget) = engine.port_budget() {
        anyhow::ensure!(
            !budget.closed(),
            "KV_TIER={} for family '{family}' refused: coordinator RDMA PortBudget is closed",
            mode.label()
        );
    }
    anyhow::ensure!(
        engine.per_rank_arena_bytes() > 0,
        "KV_TIER={} for family '{family}' refused: Spark per-rank remote-arena/kv grant is 0 B",
        mode.label()
    );
    Ok(())
}

/// Shared declarative `#1521` KV-tiering runtime builder for every `shared::qwen::scheduler`
/// family (`#1566` impl/verify split: default-off zero overhead, fail-closed on unsupported
/// families/modes or layout mismatches, structured `[UNQUALIFIED_WORK]` warning when enabled on
/// an unverified family).
///
/// Handles `Off` and `HostDdr5` without requiring a `NativeLibrary`; for `Spark` and `SparkDdr5`
/// (which require `ProducerReady` events on `library`), use
/// [`build_shared_kv_tier_runtime_for_library`] or [`build_shared_kv_tier_runtime_with_spark`].
pub fn build_shared_kv_tier_runtime<'a, M, F>(
    args: &PrefixArgs,
    family: &F,
    cache: &mut PrefixCache<HostCopyEngine<'a>, M>,
) -> anyhow::Result<Option<KvTierRuntime<'a, HostCopyEngine<'a>, M>>>
where
    M: Clone + Default,
    F: PrefixFamily<M>,
{
    build_shared_kv_tier_runtime_inner(args, None, None, family, cache)
}

/// Same as [`build_shared_kv_tier_runtime`], additionally enforcing non-tautological exact
/// chunk-for-chunk parity against `planned_host_vault` computed by offline/startup admission
/// (`#1623`).
pub fn build_shared_kv_tier_runtime_with_plan<'a, M, F>(
    args: &PrefixArgs,
    family: &F,
    cache: &mut PrefixCache<HostCopyEngine<'a>, M>,
    planned_host_vault: Option<KvTierHostVaultPlan>,
) -> anyhow::Result<Option<KvTierRuntime<'a, HostCopyEngine<'a>, M>>>
where
    M: Clone + Default,
    F: PrefixFamily<M>,
{
    build_shared_kv_tier_runtime_inner(args, None, planned_host_vault, family, cache)
}

/// Library-aware shared `#1521` KV-tiering runtime builder called by
/// `Backend::build_kv_tier_runtime` for `Off`, `HostDdr5`, and `Spark` (using the
/// `RemoteArenaCopyEngine` retained inside `PrefixCache`). For `SparkDdr5`, supply the fallback
/// `CudaCopyEngine` via [`build_shared_kv_tier_runtime_with_spark`].
pub fn build_shared_kv_tier_runtime_for_library<'a, M, F>(
    args: &PrefixArgs,
    library: &'a NativeLibrary,
    family: &F,
    cache: &mut PrefixCache<HostCopyEngine<'a>, M>,
    spark_cfg: Option<SparkKvTierFactoryConfig<'a>>,
) -> anyhow::Result<Option<KvTierRuntime<'a, HostCopyEngine<'a>, M>>>
where
    M: Clone + Default,
    F: PrefixFamily<M>,
{
    let cfg = spark_cfg.unwrap_or_else(|| SparkKvTierFactoryConfig {
        library,
        fallback_ddr5: None,
        mark_host_ddr5: None,
        explicit_host_budget: matches!(
            args.host_cache_bytes,
            crate::shared::prefix::budget::HostBudget::Bytes(_)
        ),
        planned_host_vault: None,
        reserved_vault_slots: 0,
        kv_min_tokens: 0,
        vault_limits: None,
        topology: format!("kv_tier_{}", args.kv_tier.into_mode().label()),
        kv_format: "native",
    });
    build_shared_kv_tier_runtime_inner(args, Some(cfg), None, family, cache)
}

/// Full live startup `#1521` `ServingVault` factory supporting `Off`, `HostDdr5` (`ddr5`),
/// `Spark` (`#1519` `SparkPrefixServingVault`), and `SparkDdr5` (`SparkPrefixServingVault` +
/// `OwnedCudaPrefixHostVault` fallback) with exact RACT net-bundle partition, per-GPU
/// `ProducerReady` events, `ProgressDriverHandle` wake loop, and `[UNQUALIFIED_WORK]` emission.
pub fn build_shared_kv_tier_runtime_with_spark<'a, M, F>(
    args: &PrefixArgs,
    family: &F,
    cache: &mut PrefixCache<HostCopyEngine<'a>, M>,
    spark_cfg: SparkKvTierFactoryConfig<'a>,
) -> anyhow::Result<Option<KvTierRuntime<'a, HostCopyEngine<'a>, M>>>
where
    M: Clone + Default,
    F: PrefixFamily<M>,
{
    build_shared_kv_tier_runtime_inner(args, Some(spark_cfg), None, family, cache)
}

fn verify_planned_host_vault_parity(
    family: &str,
    mode: KvTierMode,
    runtime_plan: &KvTierHostVaultPlan,
    planned: Option<KvTierHostVaultPlan>,
) -> anyhow::Result<()> {
    let Some(planned) = planned else {
        return Ok(());
    };
    anyhow::ensure!(
        runtime_plan.mode == planned.mode
            && runtime_plan.total_pinned_bytes == planned.total_pinned_bytes
            && runtime_plan.kv_slots() == planned.kv_slots()
            && runtime_plan.mark_slots() == planned.mark_slots()
            && runtime_plan.total_chunk_count() == planned.total_chunk_count()
            && runtime_plan.pinned_chunk_sizes() == planned.pinned_chunk_sizes(),
        "KV_TIER={} for family '{family}' runtime host vault plan ({} B, {} KV / {} mark slots, {} chunks, mode={}) != admission plan ({} B, {} KV / {} mark slots, {} chunks, mode={})",
        mode.label(),
        runtime_plan.total_pinned_bytes,
        runtime_plan.kv_slots(),
        runtime_plan.mark_slots(),
        runtime_plan.total_chunk_count(),
        runtime_plan.sizing_mode.label(),
        planned.total_pinned_bytes,
        planned.kv_slots(),
        planned.mark_slots(),
        planned.total_chunk_count(),
        planned.sizing_mode.label(),
    );
    Ok(())
}

fn build_shared_kv_tier_runtime_inner<'a, M, F>(
    args: &PrefixArgs,
    spark_cfg: Option<SparkKvTierFactoryConfig<'a>>,
    ddr5_planned_host_vault: Option<KvTierHostVaultPlan>,
    family: &F,
    cache: &mut PrefixCache<HostCopyEngine<'a>, M>,
) -> anyhow::Result<Option<KvTierRuntime<'a, HostCopyEngine<'a>, M>>>
where
    M: Clone + Default,
    F: PrefixFamily<M>,
{
    let mode = args.kv_tier.into_mode();
    if !mode.is_enabled() {
        return Ok(None);
    }

    let spec = family.kv_tier_spec();
    let layout = family.layout();
    validate_family_kv_tier_spec(&spec, layout).map_err(|err| {
        anyhow::anyhow!(
            "family '{}' FamilyKvTierSpec failed layout contract validation: {err}",
            spec.family
        )
    })?;

    let (backing, native_unit_rows, hardware_verified) = match spec.eligibility {
        KvTierEligibility::Supported {
            backing,
            native_unit_rows,
            hardware_verified,
        } => (backing, native_unit_rows, hardware_verified),
        KvTierEligibility::Unsupported { reason } => {
            anyhow::bail!(
                "KV_TIER={} is not supported for family '{}': {reason}",
                mode.label(),
                spec.family
            );
        }
    };

    match mode {
        KvTierMode::Off => Ok(None),
        KvTierMode::Spark | KvTierMode::SparkDdr5 => {
            anyhow::ensure!(
                backing.spark_rdma,
                "KV_TIER={} is not supported for family '{}': Spark #1519 vault staging is not wired for this family (#1521)",
                mode.label(),
                spec.family
            );
            if mode == KvTierMode::SparkDdr5 {
                anyhow::ensure!(
                    backing.host_ddr5,
                    "KV_TIER=spark_ddr5 is not supported for family '{}': Host DDR5 fallback is not supported (#1521)",
                    spec.family
                );
            }
            let Some(mut cfg) = spark_cfg else {
                anyhow::bail!(
                    "KV_TIER={} for family '{}' requires a NativeLibrary / SparkKvTierFactoryConfig to construct #1519 Spark vaults",
                    mode.label(),
                    spec.family
                );
            };
            if mode == KvTierMode::Spark {
                anyhow::ensure!(
                    cfg.fallback_ddr5.is_none(),
                    "KV_TIER=spark for family '{}' does not accept a Host DDR5 fallback engine (use --kv-tier spark-ddr5)",
                    spec.family
                );
            } else {
                anyhow::ensure!(
                    cfg.mark_host_ddr5.is_none(),
                    "KV_TIER=spark_ddr5 for family '{}' shares fallback_ddr5 for both DDR5 KV fallback and positional marks; do not supply a separate mark_host_ddr5 engine",
                    spec.family
                );
            }
            if layout.mark_bytes == 0 {
                anyhow::ensure!(
                    cfg.mark_host_ddr5.is_none(),
                    "KV_TIER={} for mark-free family '{}' does not accept a mark_host_ddr5 engine",
                    mode.label(),
                    spec.family
                );
            } else {
                anyhow::ensure!(
                    cache.mark_arena_slots() > 0,
                    "KV_TIER={} for mark-bearing family '{}' requires at least one GPU MarkArena staging slot (check --prefix-cache-mark-mib; #1521)",
                    mode.label(),
                    spec.family
                );
            }
            let fallback_ddr5 = if mode == KvTierMode::SparkDdr5 {
                let (fb_cuda, fb_quota) = cfg.fallback_ddr5.take().ok_or_else(|| {
                    anyhow::anyhow!(
                        "KV_TIER=spark_ddr5 for family '{}' requires a registered fallback CudaCopyEngine and positive HOST_CACHE_BYTES",
                        spec.family
                    )
                })?;
                anyhow::ensure!(
                    fb_quota > 0,
                    "KV_TIER=spark_ddr5 for family '{}' requires positive HOST_CACHE_BYTES for DDR5 fallback (got 0)",
                    spec.family
                );
                Some((fb_cuda, fb_quota))
            } else {
                None
            };
            let spark_mark_host = if mode == KvTierMode::Spark && layout.mark_bytes > 0 {
                let (mark_cuda, mark_quota) = cfg.mark_host_ddr5.take().ok_or_else(|| {
                    anyhow::anyhow!(
                        "KV_TIER=spark for mark-bearing family '{}' requires a registered mark_host_ddr5 CudaCopyEngine and positive HOST_CACHE_BYTES (#1521)",
                        spec.family
                    )
                })?;
                anyhow::ensure!(
                    mark_quota > 0,
                    "KV_TIER=spark for mark-bearing family '{}' requires positive HOST_CACHE_BYTES for vaulted positional marks (got 0; #1521)",
                    spec.family
                );
                Some((mark_cuda, mark_quota))
            } else {
                None
            };

            let cache_max_entries = cache.max_entries();
            let cache_min_tokens = cache.min_tokens();
            let remote = cache
                .host_engine_mut()
                .and_then(HostCopyEngine::as_remote_mut)
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "KV_TIER={} for family '{}' requires PrefixCache to own a connected #1519 RemoteArenaCopyEngine (check Spark peers and HostTier::build)",
                        mode.label(),
                        spec.family
                    )
                })?;
            validate_spark_engine_ready(spec.family, mode, remote)?;

            let mapper = PrefixFamilyPageMapper::from_family_with_devices(family, |range| {
                remote
                    .device_id_for_range(range)
                    .map_err(|e| KvPagingError::Rejected(format!("{e:#}")))
            })
            .map_err(|e| {
                anyhow::anyhow!(
                    "family '{}' Spark KV tier mapper init failed: {e}",
                    spec.family
                )
            })?;

            for page in boundary_check_pages(layout.pages) {
                let segs = family.page_segments(page);
                remote.check_registered(&segs).map_err(|e| {
                    anyhow::anyhow!(
                        "KV_TIER={} for family '{}' page {page} is not registered in RemoteArenaCopyEngine: {e:#}",
                        mode.label(),
                        spec.family
                    )
                })?;
            }

            let components = mapper.component_specs();
            let page_bytes = mapper.page_bytes();
            let admission_spec =
                mapper.admission_spec(spec.family, cfg.kv_format, cfg.reserved_vault_slots);
            let ract_req = RactPartitionRequest {
                spec: admission_spec.clone(),
                tier: BackingTier::SparkRdma,
                topology: cfg.topology.clone(),
                ranks: remote.num_ranks(),
                grant_per_rank: remote.per_rank_arena_bytes(),
                prefix_per_rank: 0,
                hot_card_units: layout.pages as u64,
                reserved_hot_units: 0,
                kv_min_tokens: cfg.kv_min_tokens,
                kv_target_tokens: (layout.pages as u64).saturating_mul(u64::from(native_unit_rows)),
                hardware_verified: true, // warning emitted once below using canonical kv_tier area
            };
            let admission = match plan_ract_bundles(&ract_req)
                .map_err(|e| anyhow::anyhow!("family '{}' Spark RACT partition failed: {e}", spec.family))?
            {
                RactAdmissionOutcome::Admitted(plan) => plan,
                RactAdmissionOutcome::DeclinedAndReleased { reason, .. } => {
                    anyhow::bail!(
                        "KV_TIER={} for family '{}' declined fail-closed by RACT bundle admission: {reason}",
                        mode.label(),
                        spec.family
                    );
                }
            };
            anyhow::ensure!(
                admission.net_vault_units >= 1,
                "KV_TIER={} for family '{}' refused: Spark RACT grant ({} B/rank across {} rank(s)) fits 0 complete {}-token KV units",
                mode.label(),
                spec.family,
                remote.per_rank_arena_bytes(),
                remote.num_ranks(),
                native_unit_rows
            );
            let vault_layouts: Vec<KvVaultLayout> = admission
                .components
                .iter()
                .map(|c| {
                    c.layout.ok_or_else(|| {
                        anyhow::anyhow!(
                            "KV_TIER={} component '{}' has no KvVaultLayout",
                            mode.label(),
                            c.name
                        )
                    })
                })
                .collect::<anyhow::Result<_>>()?;

            let mapper_device_ids = mapper.device_ids().to_vec();
            let producers = build_recorded_producers(cfg.library, &mapper_device_ids)?;
            let SparkHostMarkVaults {
                fallback,
                mark_vault,
                host_plan,
            } = build_spark_host_and_mark_vaults(
                mode,
                spec.family,
                family,
                layout,
                &components,
                page_bytes,
                native_unit_rows,
                admission.net_vault_units,
                cache_min_tokens,
                cache_max_entries,
                cfg.explicit_host_budget,
                cfg.planned_host_vault,
                fallback_ddr5,
                spark_mark_host,
            )?;

            let limits = cfg
                .vault_limits
                .unwrap_or_else(|| default_spark_vault_limits(&components, 4));
            let mut registry = SparkVaultRegistry::reserve_on_engine(remote, &vault_layouts, limits)
                .map_err(|e| {
                    anyhow::anyhow!(
                        "KV_TIER={} for family '{}' failed to reserve #1519 Spark vaults: {e}",
                        mode.label(),
                        spec.family
                    )
                })?;
            registry.apply_family_spec(&admission_spec).map_err(|e| {
                anyhow::anyhow!(
                    "KV_TIER={} for family '{}' failed to install Spark vault geometry: {e}",
                    mode.label(),
                    spec.family
                )
            })?;

            let wake = WakeSignal::new();
            let scheduler_wakeup = Arc::new(tokio::sync::Notify::new());
            let pending_work = Arc::new(AtomicBool::new(false));
            let participant = SchedulerWakeParticipant::new(
                format!("kv-tier-spark-{}", spec.family),
                Arc::clone(&pending_work),
                Arc::clone(&scheduler_wakeup),
            );
            let driver = ProgressDriverHandle::spawn(
                wake.clone(),
                vec![Box::new(participant)],
                HostWait::Block,
                Duration::from_millis(2),
            )
            .map_err(|e| {
                anyhow::anyhow!(
                    "family '{}' Spark KV tier progress driver spawn failed: {e}",
                    spec.family
                )
            })?;

            let mut runtime = KvTierRuntime::new(
                KvTierConfig {
                    mode,
                    native_unit_rows,
                    max_restore_units_per_step: 4,
                    max_evict_units_per_step: 4,
                },
                Box::new(SparkPrefixServingVault::new(registry, producers)),
                fallback,
                Box::new(mapper),
                Some(driver),
                wake,
                scheduler_wakeup,
                pending_work,
            )
            .map_err(|e| {
                anyhow::anyhow!(
                    "family '{}' Spark KvTierRuntime init failed: {e}",
                    spec.family
                )
            })?;
            if let Some(mv) = mark_vault {
                runtime = runtime.with_mark_vault(mv);
            }
            verify_startup_allocation_receipts_against_plan(
                &runtime,
                cache,
                &mapper_device_ids,
                &host_plan,
            )
            .map_err(|e| {
                anyhow::anyhow!(
                    "KV_TIER={} for family '{}' startup allocation receipt reconciliation failed: {e:#}",
                    mode.label(),
                    spec.family
                )
            })?;

            if !hardware_verified {
                kv_tier_unqualified_warning(
                    spec.family,
                    mode.label(),
                    spec.page_kind,
                    spec.parity_pool,
                )
                .emit();
            }
            Ok(Some(runtime))
        }
        KvTierMode::HostDdr5 => {
            anyhow::ensure!(
                backing.host_ddr5,
                "KV_TIER=host-ddr5 is not supported for family '{}' (#1521)",
                spec.family
            );
            let cache_mark_arena_slots = cache.mark_arena_slots();
            let cache_max_entries = cache.max_entries();
            let cache_min_tokens = cache.min_tokens();
            let cuda = cache
                .host_engine_mut()
                .and_then(HostCopyEngine::as_cuda_mut)
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "KV_TIER=host-ddr5 for family '{}' requires a registered CudaCopyEngine with positive HOST_CACHE_BYTES",
                        spec.family
                    )
                })?;
            let quota_bytes = cuda.exclusive_vault_quota_bytes().ok_or_else(|| {
                anyhow::anyhow!(
                    "KV_TIER=host-ddr5 for family '{}' requires HostCopyEngine::prepare_for_kv_tier with positive HOST_CACHE_BYTES",
                    spec.family
                )
            })?;
            let mapper = PrefixFamilyPageMapper::from_family_with_devices(family, |range| {
                cuda.device_id_for_range(range)
                    .map_err(|e| KvPagingError::Rejected(format!("{e:#}")))
            })
            .map_err(|e| {
                anyhow::anyhow!("family '{}' KV tier mapper init failed: {e}", spec.family)
            })?;
            let mapper_device_ids = mapper.device_ids().to_vec();
            let components = mapper.component_specs();
            let page_bytes = mapper.page_bytes();

            // Verify registration of boundary pages (covering both GPU halves on parity pools)
            // before allocating pinned vault chunks.
            for page in boundary_check_pages(layout.pages) {
                let segs = family.page_segments(page);
                cuda.check_registered(&segs).map_err(|e| {
                    anyhow::anyhow!(
                        "KV_TIER=host-ddr5 for family '{}' page {page} is not registered in CudaCopyEngine: {e:#}",
                        spec.family
                    )
                })?;
            }
            let explicit_host_budget = matches!(
                args.host_cache_bytes,
                crate::shared::prefix::budget::HostBudget::Bytes(_)
            );
            let host_plan = plan_kv_tier_host_vault(KvTierHostVaultRequest {
                mode: KvTierMode::HostDdr5.into_plan_mode(),
                host_quota_bytes: quota_bytes,
                explicit_host_budget,
                spark_vault_units: 0,
                native_unit_rows,
                min_tokens: cache_min_tokens as u64,
                page_bytes: page_bytes as u64,
                mark_bytes: layout.mark_bytes as u64,
                cache_max_entries: cache_max_entries as u64,
            })
            .map_err(|e| {
                anyhow::anyhow!(
                    "family '{}' HostDdr5 HOST_CACHE_BYTES budget sizing failed: {e}",
                    spec.family
                )
            })?;
            verify_planned_host_vault_parity(
                spec.family,
                KvTierMode::HostDdr5,
                &host_plan,
                ddr5_planned_host_vault,
            )?;

            let (vault, mark_vault): (
                CudaPrefixHostVault,
                Option<Box<dyn MarkSideVault<HostCopyEngine<'a>, M> + 'a>>,
            ) = if layout.mark_bytes > 0 {
                anyhow::ensure!(
                    cache_mark_arena_slots > 0,
                    "KV_TIER=host-ddr5 for mark-bearing family '{}' requires at least one GPU MarkArena staging slot (check --prefix-cache-mark-mib; #1521)",
                    spec.family
                );
                let mark_segs = family.mark_segments(MarkSlot(0));
                validate_startup_mark_segments(
                    spec.family,
                    KvTierMode::HostDdr5,
                    &mark_segs,
                    layout.mark_bytes,
                )?;
                cuda.check_registered(&mark_segs).map_err(|e| {
                    anyhow::anyhow!(
                        "KV_TIER=host-ddr5 for mark-bearing family '{}' GPU mark arena is not registered in CudaCopyEngine: {e:#}",
                        spec.family
                    )
                })?;
                let mut vault = CudaPrefixHostVault::new_unreserved(
                    cuda,
                    &components,
                    page_bytes,
                    host_plan.kv_quota_bytes,
                )
                .map_err(|e| {
                    anyhow::anyhow!(
                        "family '{}' HostDdr5 KV vault init failed: {e}",
                        spec.family
                    )
                })?;
                let mut mv = match SharedCudaMarkSideVault::new_unreserved(
                    cuda,
                    layout.mark_bytes,
                    host_plan.mark_quota_bytes,
                ) {
                    Ok(v) => v,
                    Err(e) => {
                        vault.release_chunks_on(cuda);
                        anyhow::bail!(
                            "family '{}' HostDdr5 positional mark side-vault init failed: {e}",
                            spec.family
                        );
                    }
                };
                if let Err(e) = cuda.chunks_reserved(vault.chunk_count() + mv.chunk_count()) {
                    mv.release_chunks_on(cuda);
                    vault.release_chunks_on(cuda);
                    anyhow::bail!(
                        "family '{}' HostDdr5 failed to publish pinned mapping cost: {e:#}",
                        spec.family
                    );
                }
                tracing::info!(
                    family = spec.family,
                    kv_tier = KvTierMode::HostDdr5.label(),
                    sizing_mode = host_plan.sizing_mode.label(),
                    mark_slots = host_plan.mark_slots(),
                    mark_bytes = layout.mark_bytes,
                    mark_budget_bytes = host_plan.mark_chunks.total_pinned_bytes,
                    kv_budget_bytes = host_plan.kv_chunks.total_pinned_bytes,
                    total_pinned_bytes = host_plan.total_pinned_bytes,
                    host_quota_bytes = quota_bytes,
                    native_unit_rows,
                    min_tokens = cache_min_tokens,
                    default_mark_sizing_tokens = DEFAULT_MARK_SIZING_TOKENS,
                    effective_tokens_per_mark = host_plan.effective_tokens_per_mark,
                    "KV_TIER positional mark side-vault sized"
                );
                (vault, Some(Box::new(mv)))
            } else {
                let vault = CudaPrefixHostVault::new(
                    cuda,
                    &components,
                    page_bytes,
                    host_plan.kv_quota_bytes,
                )
                .map_err(|e| {
                    anyhow::anyhow!(
                        "family '{}' HostDdr5 KV vault init failed: {e}",
                        spec.family
                    )
                })?;
                (vault, None)
            };
            cuda.mark_vault_attached()?;

            let mut runtime = KvTierRuntime::new(
                KvTierConfig {
                    mode: KvTierMode::HostDdr5,
                    native_unit_rows,
                    max_restore_units_per_step: 4,
                    max_evict_units_per_step: 4,
                },
                Box::new(vault),
                None,
                Box::new(mapper),
                None,
                WakeSignal::new(),
                Arc::new(tokio::sync::Notify::new()),
                Arc::new(AtomicBool::new(false)),
            )
            .map_err(|e| anyhow::anyhow!("family '{}' KvTierRuntime init failed: {e}", spec.family))?;
            if let Some(mv) = mark_vault {
                runtime = runtime.with_mark_vault(mv);
            }
            verify_startup_allocation_receipts_against_plan(
                &runtime,
                cache,
                &mapper_device_ids,
                &host_plan,
            )
            .map_err(|e| {
                anyhow::anyhow!(
                    "KV_TIER=host-ddr5 for family '{}' startup allocation receipt reconciliation failed: {e:#}",
                    spec.family
                )
            })?;

            if !hardware_verified {
                kv_tier_unqualified_warning(
                    spec.family,
                    BackingTier::HostDdr5.label(),
                    spec.page_kind,
                    spec.parity_pool,
                )
                .emit();
            }
            Ok(Some(runtime))
        }
    }
}

/// Verified startup pinned/host allocation receipt census returned by
/// [`verify_startup_allocation_receipts`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvTierStartupReceiptReport {
    pub pinned_chunk_bytes: u64,
    pub pinned_chunk_count: usize,
    pub host_metadata_bytes: u64,
}

/// Verifies `plan == runtime` for all KV-tier pinned host allocations (KV vault chunks + vaulted
/// positional-mark chunks) at startup before readiness (`#52431` `[NIT]`, `other_bytes == 0`):
/// - Collects real physical receipts via [`KvTierRuntime::allocation_receipts`] AND
///   `PrefixCache::host_engine().allocation_receipts`.
/// - Ensures zero duplicate receipt IDs and valid non-zero addresses/sizes across all receipts.
/// - Enforces exact byte equality `pinned_chunk_bytes == expected_pinned_bytes` AND
///   `pinned_chunk_bytes <= max_host_quota_bytes`, failing closed on any drift or double-count.
pub fn verify_startup_allocation_receipts<M: Clone + Default>(
    runtime: &KvTierRuntime<'_, HostCopyEngine<'_>, M>,
    cache: &PrefixCache<HostCopyEngine<'_>, M>,
    device_ids: &[i32],
    expected_pinned_bytes: u64,
    max_host_quota_bytes: u64,
) -> anyhow::Result<KvTierStartupReceiptReport> {
    use crate::shared::memory::receipts::Inventory;
    use cuteafd_core::memory_layout::Category;
    use cuteafd_loader_placement::placement::planner::serving::ServingOwners;
    use cuteafd_loader_placement::placement::planner::{CoordinatorDevices, Location};

    anyhow::ensure!(
        expected_pinned_bytes <= max_host_quota_bytes,
        "planned KV-tier pinned bytes ({expected_pinned_bytes} B) exceed admitted host budget ({max_host_quota_bytes} B)"
    );
    let mut inventory = Inventory::new(
        CoordinatorDevices::new(device_ids)?,
        "kv_tier",
        ServingOwners::LIFETIME,
        Category::Prefix,
        "kv_tier",
    );
    runtime.allocation_receipts(&mut inventory, "runtime")?;
    if let Some(engine) = cache.host_engine() {
        engine.allocation_receipts(&mut inventory, "host_engine")?;
    }

    let mut seen_ids = BTreeSet::new();
    let mut pinned_chunk_bytes = 0u64;
    let mut pinned_chunk_count = 0usize;
    let mut host_metadata_bytes = 0u64;
    for receipt in &inventory.receipts {
        anyhow::ensure!(
            seen_ids.insert(receipt.allocation.id.as_str()),
            "duplicate KV-tier startup receipt '{}'",
            receipt.allocation.id
        );
        anyhow::ensure!(
            receipt.address != 0 && receipt.allocation.bytes > 0,
            "invalid KV-tier startup receipt '{}' (addr={}, bytes={})",
            receipt.allocation.id,
            receipt.address,
            receipt.allocation.bytes
        );
        if receipt.allocation.location == Location::PINNED {
            pinned_chunk_bytes = pinned_chunk_bytes
                .checked_add(receipt.allocation.bytes)
                .ok_or_else(|| anyhow::anyhow!("KV-tier pinned receipt bytes overflow"))?;
            pinned_chunk_count += 1;
        } else if receipt.allocation.location == Location::HOST {
            host_metadata_bytes = host_metadata_bytes
                .checked_add(receipt.allocation.bytes)
                .ok_or_else(|| anyhow::anyhow!("KV-tier host receipt bytes overflow"))?;
        }
    }
    anyhow::ensure!(
        pinned_chunk_bytes == expected_pinned_bytes,
        "KV-tier startup pinned receipt bytes ({pinned_chunk_bytes} B across {pinned_chunk_count} chunk(s)) != expected planned pinned bytes ({expected_pinned_bytes} B)"
    );
    anyhow::ensure!(
        pinned_chunk_bytes <= max_host_quota_bytes,
        "KV-tier startup pinned receipt bytes ({pinned_chunk_bytes} B) exceed admitted host budget ({max_host_quota_bytes} B)"
    );
    Ok(KvTierStartupReceiptReport {
        pinned_chunk_bytes,
        pinned_chunk_count,
        host_metadata_bytes,
    })
}

/// Non-tautological `plan == runtime` receipt check against an independently computed
/// [`KvTierHostVaultPlan`] (`#1623`, `other_bytes == 0`):
/// - Verifies every receipt ID is unique and every allocation has non-zero address/bytes.
/// - Enforces exact byte equality `pinned_chunk_bytes == host_plan.total_pinned_bytes`, exact
///   chunk-count equality `pinned_chunk_count == host_plan.total_chunk_count()`, AND exact
///   sorted per-chunk byte equality `actual_chunk_sizes == host_plan.pinned_chunk_sizes()`.
/// - Enforces `pinned_chunk_bytes <= host_plan.host_quota_bytes`.
pub fn verify_startup_allocation_receipts_against_plan<M: Clone + Default>(
    runtime: &KvTierRuntime<'_, HostCopyEngine<'_>, M>,
    cache: &PrefixCache<HostCopyEngine<'_>, M>,
    device_ids: &[i32],
    host_plan: &KvTierHostVaultPlan,
) -> anyhow::Result<KvTierStartupReceiptReport> {
    use crate::shared::memory::receipts::Inventory;
    use cuteafd_core::memory_layout::Category;
    use cuteafd_loader_placement::placement::planner::serving::ServingOwners;
    use cuteafd_loader_placement::placement::planner::{CoordinatorDevices, Location};

    let report = verify_startup_allocation_receipts(
        runtime,
        cache,
        device_ids,
        host_plan.total_pinned_bytes,
        host_plan.host_quota_bytes,
    )?;
    let mut inventory = Inventory::new(
        CoordinatorDevices::new(device_ids)?,
        "kv_tier",
        ServingOwners::LIFETIME,
        Category::Prefix,
        "kv_tier",
    );
    runtime.allocation_receipts(&mut inventory, "runtime")?;
    if let Some(engine) = cache.host_engine() {
        engine.allocation_receipts(&mut inventory, "host_engine")?;
    }
    let mut actual_chunks: Vec<u64> = inventory
        .receipts
        .iter()
        .filter(|r| r.allocation.location == Location::PINNED)
        .map(|r| r.allocation.bytes)
        .collect();
    actual_chunks.sort_unstable();
    let mut planned_chunks = host_plan.pinned_chunk_sizes();
    planned_chunks.sort_unstable();
    anyhow::ensure!(
        actual_chunks.len() == planned_chunks.len() && actual_chunks == planned_chunks,
        "KV-tier startup pinned receipt chunk layout ({:?}) != planned KvTierHostVaultPlan chunk layout ({:?})",
        actual_chunks,
        planned_chunks
    );
    Ok(report)
}

/// Generic `#1519` Spark `ServingVault` factory taking an owned [`RemoteArenaCopyEngine`] (for
/// both production `NativeRemoteArenaBackend` and CPU loopback/in-process
/// `MockRemoteArenaBackend` clusters) plus an optional fallback [`ServingVault`] (`HostDdr5Vault`
/// or `OwnedCudaPrefixHostVault`), exercising the exact same validation, per-GPU
/// `PrefixFamilyPageMapper`, `plan_ract_bundles`, `SparkVaultRegistry::reserve_on_engine`,
/// `ProducerReady`, `ProgressDriverHandle`, and `[UNQUALIFIED_WORK]` pipeline as live startup!
#[allow(clippy::too_many_arguments)]
pub fn build_spark_kv_tier_runtime_with_engine<'a, B, E, M, F>(
    mode: KvTierMode,
    library: &'a NativeLibrary,
    family: &F,
    mut engine: RemoteArenaCopyEngine<'a, B>,
    fallback: Option<Box<dyn ServingVault<E, M> + 'a>>,
    reserved_vault_slots: u64,
    kv_min_tokens: u64,
    vault_limits: Option<VaultLimits>,
    topology: &str,
    kv_format: &'static str,
) -> anyhow::Result<Option<KvTierRuntime<'a, E, M>>>
where
    B: RemoteArenaBackend + 'a,
    E: CopyEngine,
    M: Clone + Default,
    F: PrefixFamily<M>,
{
    if !mode.is_enabled() {
        return Ok(None);
    }
    anyhow::ensure!(
        mode.uses_spark(),
        "build_spark_kv_tier_runtime_with_engine requires KvTierMode::Spark or SparkDdr5 (got {mode:?})"
    );
    let spec = family.kv_tier_spec();
    let layout = family.layout();
    validate_family_kv_tier_spec(&spec, layout).map_err(|err| {
        anyhow::anyhow!(
            "family '{}' FamilyKvTierSpec failed layout contract validation: {err}",
            spec.family
        )
    })?;
    let (backing, native_unit_rows, hardware_verified) = match spec.eligibility {
        KvTierEligibility::Supported {
            backing,
            native_unit_rows,
            hardware_verified,
        } => (backing, native_unit_rows, hardware_verified),
        KvTierEligibility::Unsupported { reason } => {
            anyhow::bail!(
                "KV_TIER={} is not supported for family '{}': {reason}",
                mode.label(),
                spec.family
            );
        }
    };
    anyhow::ensure!(
        backing.spark_rdma,
        "KV_TIER={} is not supported for family '{}': Spark #1519 vault staging is not declared (#1521)",
        mode.label(),
        spec.family
    );
    if mode == KvTierMode::SparkDdr5 {
        anyhow::ensure!(
            backing.host_ddr5,
            "KV_TIER=spark_ddr5 is not supported for family '{}' (#1521)",
            spec.family
        );
        anyhow::ensure!(
            fallback
                .as_ref()
                .is_some_and(|fb| fb.backing_tier() == BackingTier::HostDdr5),
            "KV_TIER=spark_ddr5 for family '{}' requires a HostDdr5 fallback ServingVault",
            spec.family
        );
    } else {
        anyhow::ensure!(
            fallback.is_none(),
            "KV_TIER=spark for family '{}' does not accept a fallback vault (use SparkDdr5)",
            spec.family
        );
    }
    validate_spark_engine_ready(spec.family, mode, &engine)?;

    let mapper = PrefixFamilyPageMapper::from_family_with_devices(family, |range| {
        engine
            .device_id_for_range(range)
            .map_err(|e| KvPagingError::Rejected(format!("{e:#}")))
    })
    .map_err(|e| {
        anyhow::anyhow!(
            "family '{}' Spark KV tier mapper init failed: {e}",
            spec.family
        )
    })?;
    for page in boundary_check_pages(layout.pages) {
        let segs = family.page_segments(page);
        engine.check_registered(&segs).map_err(|e| {
            anyhow::anyhow!(
                "KV_TIER={} for family '{}' page {page} is not registered in RemoteArenaCopyEngine: {e:#}",
                mode.label(),
                spec.family
            )
        })?;
    }

    let components = mapper.component_specs();
    let admission_spec = mapper.admission_spec(spec.family, kv_format, reserved_vault_slots);
    let ract_req = RactPartitionRequest {
        spec: admission_spec.clone(),
        tier: BackingTier::SparkRdma,
        topology: topology.to_string(),
        ranks: engine.num_ranks(),
        grant_per_rank: engine.per_rank_arena_bytes(),
        prefix_per_rank: 0,
        hot_card_units: layout.pages as u64,
        reserved_hot_units: 0,
        kv_min_tokens,
        kv_target_tokens: (layout.pages as u64).saturating_mul(u64::from(native_unit_rows)),
        hardware_verified: true,
    };
    let admission = match plan_ract_bundles(&ract_req)
        .map_err(|e| anyhow::anyhow!("family '{}' Spark RACT partition failed: {e}", spec.family))?
    {
        RactAdmissionOutcome::Admitted(plan) => plan,
        RactAdmissionOutcome::DeclinedAndReleased { reason, .. } => {
            anyhow::bail!(
                "KV_TIER={} for family '{}' declined fail-closed by RACT bundle admission: {reason}",
                mode.label(),
                spec.family
            );
        }
    };
    anyhow::ensure!(
        admission.net_vault_units >= 1,
        "KV_TIER={} for family '{}' refused: Spark RACT grant ({} B/rank across {} rank(s)) fits 0 complete {}-token KV units",
        mode.label(),
        spec.family,
        engine.per_rank_arena_bytes(),
        engine.num_ranks(),
        native_unit_rows
    );
    let vault_layouts: Vec<KvVaultLayout> = admission
        .components
        .iter()
        .map(|c| {
            c.layout.ok_or_else(|| {
                anyhow::anyhow!(
                    "KV_TIER={} component '{}' has no KvVaultLayout",
                    mode.label(),
                    c.name
                )
            })
        })
        .collect::<anyhow::Result<_>>()?;
    let producers = build_recorded_producers(library, mapper.device_ids())?;
    let limits = vault_limits.unwrap_or_else(|| default_spark_vault_limits(&components, 4));
    let mut registry = SparkVaultRegistry::reserve_on_engine(&mut engine, &vault_layouts, limits)
        .map_err(|e| {
            anyhow::anyhow!(
                "KV_TIER={} for family '{}' failed to reserve #1519 Spark vaults: {e}",
                mode.label(),
                spec.family
            )
        })?;
    registry.apply_family_spec(&admission_spec).map_err(|e| {
        anyhow::anyhow!(
            "KV_TIER={} for family '{}' failed to install Spark vault geometry: {e}",
            mode.label(),
            spec.family
        )
    })?;

    let wake = WakeSignal::new();
    let scheduler_wakeup = Arc::new(tokio::sync::Notify::new());
    let pending_work = Arc::new(AtomicBool::new(false));
    let participant = SchedulerWakeParticipant::new(
        format!("kv-tier-spark-{}", spec.family),
        Arc::clone(&pending_work),
        Arc::clone(&scheduler_wakeup),
    );
    let driver = ProgressDriverHandle::spawn(
        wake.clone(),
        vec![Box::new(participant)],
        HostWait::Block,
        Duration::from_millis(2),
    )
    .map_err(|e| {
        anyhow::anyhow!(
            "family '{}' Spark KV tier progress driver spawn failed: {e}",
            spec.family
        )
    })?;

    let runtime = KvTierRuntime::new(
        KvTierConfig {
            mode,
            native_unit_rows,
            max_restore_units_per_step: 4,
            max_evict_units_per_step: 4,
        },
        Box::new(OwnedSparkServingVault::new(engine, registry, producers)),
        fallback,
        Box::new(mapper),
        Some(driver),
        wake,
        scheduler_wakeup,
        pending_work,
    )
    .map_err(|e| {
        anyhow::anyhow!(
            "family '{}' Spark KvTierRuntime init failed: {e}",
            spec.family
        )
    })?;

    if !hardware_verified {
        kv_tier_unqualified_warning(
            spec.family,
            mode.label(),
            spec.page_kind,
            spec.parity_pool,
        )
        .emit();
    }
    Ok(Some(runtime))
}

/// Validates at startup that `PrefixFamily::mark_segments` covers the exact `layout.mark_bytes`
/// declared for mark-bearing KV tiering (failing closed at startup rather than silently failing
/// every eviction with a warning, e.g. if a family adds drafter rings to marks without covering
/// them in `mark_segments`, `#1583`).
fn validate_startup_mark_segments(
    family: &str,
    mode: KvTierMode,
    mark_segs: &[DeviceRange],
    expected_mark_bytes: usize,
) -> anyhow::Result<()> {
    anyhow::ensure!(
        !mark_segs.is_empty(),
        "KV_TIER={} for mark-bearing family '{family}' returned empty mark_segments (expected {expected_mark_bytes} B)",
        mode.label()
    );
    let mut sum = 0usize;
    for seg in mark_segs {
        anyhow::ensure!(
            seg.bytes > 0,
            "KV_TIER={} for mark-bearing family '{family}' returned a zero-length mark segment",
            mode.label()
        );
        sum = sum
            .checked_add(seg.bytes)
            .ok_or_else(|| anyhow::anyhow!("mark_segments byte sum overflow for '{family}'"))?;
    }
    anyhow::ensure!(
        sum == expected_mark_bytes,
        "KV_TIER={} for mark-bearing family '{family}' mark_segments sum ({sum} B) != layout.mark_bytes ({expected_mark_bytes} B); update mark_segments to cover all mark rings/segments or refuse KV_TIER",
        mode.label()
    );
    Ok(())
}

struct SparkHostMarkVaults<'a, M: Clone + Default> {
    fallback: Option<Box<dyn ServingVault<HostCopyEngine<'a>, M> + 'a>>,
    mark_vault: Option<Box<dyn MarkSideVault<HostCopyEngine<'a>, M> + 'a>>,
    host_plan: KvTierHostVaultPlan,
}

#[allow(clippy::too_many_arguments)]
fn build_spark_host_and_mark_vaults<'a, M: Clone + Default, F: PrefixFamily<M>>(
    mode: KvTierMode,
    family_name: &str,
    family: &F,
    layout: cuteafd_engine::prefix::FamilyLayout,
    components: &[(u32, KvBankPage)],
    page_bytes: usize,
    native_unit_rows: u16,
    spark_vault_units: u64,
    cache_min_tokens: usize,
    cache_max_entries: usize,
    explicit_host_budget: bool,
    planned_host_vault: Option<KvTierHostVaultPlan>,
    fallback_ddr5: Option<(CudaCopyEngine<'a>, u64)>,
    spark_mark_host: Option<(CudaCopyEngine<'a>, u64)>,
) -> anyhow::Result<SparkHostMarkVaults<'a, M>> {
    if let Some((fb_cuda, fb_quota)) = fallback_ddr5 {
        for page in boundary_check_pages(layout.pages) {
            let segs = family.page_segments(page);
            fb_cuda.check_registered(&segs).map_err(|e| {
                anyhow::anyhow!(
                    "KV_TIER=spark_ddr5 for family '{family_name}' page {page} is not registered in fallback CudaCopyEngine: {e:#}"
                )
            })?;
        }
        let host_plan = plan_kv_tier_host_vault(KvTierHostVaultRequest {
            mode: mode.into_plan_mode(),
            host_quota_bytes: fb_quota,
            explicit_host_budget,
            spark_vault_units,
            native_unit_rows,
            min_tokens: cache_min_tokens as u64,
            page_bytes: page_bytes as u64,
            mark_bytes: layout.mark_bytes as u64,
            cache_max_entries: cache_max_entries as u64,
        })
        .map_err(|e| {
            anyhow::anyhow!(
                "family '{family_name}' SparkDdr5 HOST_CACHE_BYTES budget sizing failed: {e}"
            )
        })?;
        verify_planned_host_vault_parity(family_name, mode, &host_plan, planned_host_vault)?;
        if layout.mark_bytes > 0 {
            let mark_segs = family.mark_segments(MarkSlot(0));
            validate_startup_mark_segments(family_name, mode, &mark_segs, layout.mark_bytes)?;
            fb_cuda.check_registered(&mark_segs).map_err(|e| {
                anyhow::anyhow!(
                    "KV_TIER=spark_ddr5 for mark-bearing family '{family_name}' GPU mark arena is not registered in fallback CudaCopyEngine: {e:#}"
                )
            })?;
            let shared_cuda = Rc::new(RefCell::new(fb_cuda));
            let fb_vault = RcCudaPrefixHostVault::new_unreserved(
                Rc::clone(&shared_cuda),
                components,
                page_bytes,
                host_plan.kv_quota_bytes,
            )
            .map_err(|e| {
                anyhow::anyhow!(
                    "family '{family_name}' SparkDdr5 fallback HostDdr5 KV vault init failed: {e}"
                )
            })?;
            let mv = RcCudaMarkSideVault::new_unreserved(
                Rc::clone(&shared_cuda),
                layout.mark_bytes,
                host_plan.mark_quota_bytes,
            )
            .map_err(|e| {
                anyhow::anyhow!(
                    "family '{family_name}' SparkDdr5 positional mark side-vault init failed: {e}"
                )
            })?;
            let total_chunks = fb_vault.chunk_count() + mv.chunk_count();
            shared_cuda
                .borrow_mut()
                .chunks_reserved(total_chunks)
                .map_err(|e| {
                    anyhow::anyhow!(
                        "family '{family_name}' SparkDdr5 failed to publish pinned mapping cost: {e:#}"
                    )
                })?;
            tracing::info!(
                family = family_name,
                kv_tier = mode.label(),
                sizing_mode = host_plan.sizing_mode.label(),
                mark_slots = host_plan.mark_slots(),
                mark_bytes = layout.mark_bytes,
                mark_budget_bytes = host_plan.mark_chunks.total_pinned_bytes,
                kv_budget_bytes = host_plan.kv_chunks.total_pinned_bytes,
                total_pinned_bytes = host_plan.total_pinned_bytes,
                host_quota_bytes = fb_quota,
                spark_vault_units,
                native_unit_rows,
                min_tokens = cache_min_tokens,
                default_mark_sizing_tokens = DEFAULT_MARK_SIZING_TOKENS,
                effective_tokens_per_mark = host_plan.effective_tokens_per_mark,
                "KV_TIER positional mark side-vault sized"
            );
            Ok(SparkHostMarkVaults {
                fallback: Some(Box::new(fb_vault)),
                mark_vault: Some(Box::new(mv)),
                host_plan,
            })
        } else {
            let fb_vault = OwnedCudaPrefixHostVault::new(
                fb_cuda,
                components,
                page_bytes,
                host_plan.kv_quota_bytes,
            )
            .map_err(|e| {
                anyhow::anyhow!(
                    "family '{family_name}' SparkDdr5 fallback HostDdr5 KV vault init failed: {e}"
                )
            })?;
            Ok(SparkHostMarkVaults {
                fallback: Some(Box::new(fb_vault)),
                mark_vault: None,
                host_plan,
            })
        }
    } else if let Some((mark_cuda, mark_quota)) = spark_mark_host {
        let mark_segs = family.mark_segments(MarkSlot(0));
        validate_startup_mark_segments(family_name, mode, &mark_segs, layout.mark_bytes)?;
        mark_cuda.check_registered(&mark_segs).map_err(|e| {
            anyhow::anyhow!(
                "KV_TIER=spark for mark-bearing family '{family_name}' GPU mark arena is not registered in mark_host_ddr5 CudaCopyEngine: {e:#}"
            )
        })?;
        let host_plan = plan_kv_tier_host_vault(KvTierHostVaultRequest {
            mode: mode.into_plan_mode(),
            host_quota_bytes: mark_quota,
            explicit_host_budget,
            spark_vault_units,
            native_unit_rows,
            min_tokens: cache_min_tokens as u64,
            page_bytes: page_bytes as u64,
            mark_bytes: layout.mark_bytes as u64,
            cache_max_entries: cache_max_entries as u64,
        })
        .map_err(|e| {
            anyhow::anyhow!(
                "family '{family_name}' Spark positional mark budget sizing failed: {e}"
            )
        })?;
        verify_planned_host_vault_parity(family_name, mode, &host_plan, planned_host_vault)?;
        let mv = OwnedCudaMarkSideVault::new(
            mark_cuda,
            layout.mark_bytes,
            host_plan.mark_quota_bytes,
        )
        .map_err(|e| {
            anyhow::anyhow!(
                "family '{family_name}' Spark positional mark side-vault init failed: {e}"
            )
        })?;
        tracing::info!(
            family = family_name,
            kv_tier = mode.label(),
            sizing_mode = host_plan.sizing_mode.label(),
            mark_slots = host_plan.mark_slots(),
            mark_bytes = layout.mark_bytes,
            mark_budget_bytes = host_plan.mark_chunks.total_pinned_bytes,
            total_pinned_bytes = host_plan.total_pinned_bytes,
            host_quota_bytes = mark_quota,
            auto_spark_mark_max_bytes = AUTO_SPARK_MARK_MAX_BYTES,
            spark_vault_units,
            native_unit_rows,
            min_tokens = cache_min_tokens,
            default_mark_sizing_tokens = DEFAULT_MARK_SIZING_TOKENS,
            effective_tokens_per_mark = host_plan.effective_tokens_per_mark,
            "KV_TIER positional mark side-vault sized"
        );
        Ok(SparkHostMarkVaults {
            fallback: None,
            mark_vault: Some(Box::new(mv)),
            host_plan,
        })
    } else {
        let host_plan = plan_kv_tier_host_vault(KvTierHostVaultRequest {
            mode: mode.into_plan_mode(),
            host_quota_bytes: 0,
            explicit_host_budget,
            spark_vault_units,
            native_unit_rows,
            min_tokens: cache_min_tokens as u64,
            page_bytes: page_bytes as u64,
            mark_bytes: 0,
            cache_max_entries: cache_max_entries as u64,
        })
        .map_err(|e| anyhow::anyhow!("family '{family_name}' Spark mark-free plan failed: {e}"))?;
        verify_planned_host_vault_parity(family_name, mode, &host_plan, planned_host_vault)?;
        Ok(SparkHostMarkVaults {
            fallback: None,
            mark_vault: None,
            host_plan,
        })
    }
}

/// Test-visible factory exercising the EXACT production Spark / SparkDdr5 host & mark sizing helper
/// ([`build_spark_host_and_mark_vaults`]) AND startup [`verify_startup_allocation_receipts_against_plan`]
/// check over any generic [`RemoteArenaBackend`] (such as `MockRemoteArenaBackend`).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn build_spark_kv_tier_runtime_with_host_engines<'a, B, M, F>(
    mode: KvTierMode,
    library: &'a NativeLibrary,
    family: &F,
    cache: &PrefixCache<HostCopyEngine<'a>, M>,
    mut engine: RemoteArenaCopyEngine<'a, B>,
    fallback_ddr5: Option<(CudaCopyEngine<'a>, u64)>,
    spark_mark_host: Option<(CudaCopyEngine<'a>, u64)>,
    explicit_host_budget: bool,
    planned_host_vault: Option<KvTierHostVaultPlan>,
    topology: &str,
    kv_format: &'static str,
) -> anyhow::Result<(
    KvTierRuntime<'a, HostCopyEngine<'a>, M>,
    KvTierStartupReceiptReport,
    KvTierHostVaultPlan,
    u64,
)>
where
    B: RemoteArenaBackend + 'a,
    M: Clone + Default,
    F: PrefixFamily<M>,
{
    anyhow::ensure!(
        mode.uses_spark(),
        "build_spark_kv_tier_runtime_with_host_engines requires Spark or SparkDdr5"
    );
    let spec = family.kv_tier_spec();
    let layout = family.layout();
    validate_family_kv_tier_spec(&spec, layout).map_err(|err| {
        anyhow::anyhow!("family '{}' layout validation failed: {err}", spec.family)
    })?;
    let (_, native_unit_rows, _) = match spec.eligibility {
        KvTierEligibility::Supported {
            backing,
            native_unit_rows,
            hardware_verified,
        } => (backing, native_unit_rows, hardware_verified),
        KvTierEligibility::Unsupported { reason } => anyhow::bail!("{reason}"),
    };
    validate_spark_engine_ready(spec.family, mode, &engine)?;
    let mapper = PrefixFamilyPageMapper::from_family_with_devices(family, |range| {
        engine
            .device_id_for_range(range)
            .map_err(|e| KvPagingError::Rejected(format!("{e:#}")))
    })
    .map_err(|e| anyhow::anyhow!("mapper init failed: {e}"))?;
    let components = mapper.component_specs();
    let page_bytes = mapper.page_bytes();
    let admission_spec = mapper.admission_spec(spec.family, kv_format, 0);
    let ract_req = RactPartitionRequest {
        spec: admission_spec.clone(),
        tier: BackingTier::SparkRdma,
        topology: topology.to_string(),
        ranks: engine.num_ranks(),
        grant_per_rank: engine.per_rank_arena_bytes(),
        prefix_per_rank: 0,
        hot_card_units: layout.pages as u64,
        reserved_hot_units: 0,
        kv_min_tokens: 0,
        kv_target_tokens: (layout.pages as u64).saturating_mul(u64::from(native_unit_rows)),
        hardware_verified: true,
    };
    let admission = match plan_ract_bundles(&ract_req)
        .map_err(|e| anyhow::anyhow!("RACT partition failed: {e}"))?
    {
        RactAdmissionOutcome::Admitted(plan) => plan,
        RactAdmissionOutcome::DeclinedAndReleased { reason, .. } => anyhow::bail!("{reason}"),
    };
    let vault_layouts: Vec<KvVaultLayout> = admission
        .components
        .iter()
        .map(|c| c.layout.ok_or_else(|| anyhow::anyhow!("missing layout")))
        .collect::<anyhow::Result<_>>()?;
    let mapper_device_ids = mapper.device_ids().to_vec();
    let producers = build_recorded_producers(library, &mapper_device_ids)?;
    let SparkHostMarkVaults {
        fallback,
        mark_vault,
        host_plan,
    } = build_spark_host_and_mark_vaults(
        mode,
        spec.family,
        family,
        layout,
        &components,
        page_bytes,
        native_unit_rows,
        admission.net_vault_units,
        cache.min_tokens(),
        cache.max_entries(),
        explicit_host_budget,
        planned_host_vault,
        fallback_ddr5,
        spark_mark_host,
    )?;

    let limits = default_spark_vault_limits(&components, 4);
    let mut registry = SparkVaultRegistry::reserve_on_engine(&mut engine, &vault_layouts, limits)
        .map_err(|e| anyhow::anyhow!("reserve_on_engine failed: {e}"))?;
    registry
        .apply_family_spec(&admission_spec)
        .map_err(|e| anyhow::anyhow!("apply_family_spec failed: {e}"))?;

    let wake = WakeSignal::new();
    let scheduler_wakeup = Arc::new(tokio::sync::Notify::new());
    let pending_work = Arc::new(AtomicBool::new(false));
    let participant = SchedulerWakeParticipant::new(
        format!("kv-tier-spark-test-{}", spec.family),
        Arc::clone(&pending_work),
        Arc::clone(&scheduler_wakeup),
    );
    let driver = ProgressDriverHandle::spawn(
        wake.clone(),
        vec![Box::new(participant)],
        HostWait::Block,
        Duration::from_millis(2),
    )
    .map_err(|e| anyhow::anyhow!("driver spawn failed: {e}"))?;

    let mut runtime = KvTierRuntime::new(
        KvTierConfig {
            mode,
            native_unit_rows,
            max_restore_units_per_step: 4,
            max_evict_units_per_step: 4,
        },
        Box::new(OwnedSparkServingVault::new(engine, registry, producers)),
        fallback,
        Box::new(mapper),
        Some(driver),
        wake,
        scheduler_wakeup,
        pending_work,
    )
    .map_err(|e| anyhow::anyhow!("KvTierRuntime init failed: {e}"))?;
    if let Some(mv) = mark_vault {
        runtime = runtime.with_mark_vault(mv);
    }
    let report = verify_startup_allocation_receipts_against_plan(
        &runtime,
        cache,
        &mapper_device_ids,
        &host_plan,
    )?;
    Ok((runtime, report, host_plan, admission.net_vault_units))
}
