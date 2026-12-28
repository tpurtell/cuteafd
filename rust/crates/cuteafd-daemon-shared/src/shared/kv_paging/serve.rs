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

use super::driver::{
    DriverShutdownError, DriverStats, ProgressDriverHandle, ProgressParticipant, WakeSignal,
};
use super::manager::{
    CancelOutcome, CleanupPollReport, EvictOutcome, ExclusiveAccounting, KvTierConfig,
    KvTierCoordinator, RestoreAdmission, RestoreState, TierFailureReport, VaultedSnapshot,
};
use super::tx::{ComponentLeg, ConsumerEventId, FramePinSet, StoreLegSpec};
use super::vault::{
    BackingVault, HostDdr5Vault, RemoteVaultCarrier, SparkRdmaVault, SparkVaultRegistry,
    VaultFetchReq, VaultHandle, VaultStoreReq,
};
use super::{BackingTier, KvPagingError, KvTierMode, TierHealth};
use crate::shared::prefix::remote_copy::{ProducerReady, RemoteArenaCopyEngine};
use crate::shared::prefix::HostCopyEngine;
use cuteafd_core::prefix::SnapshotKind;
use cuteafd_core::PrefixIdentity;
use cuteafd_engine::media::MediaSpan;
use cuteafd_engine::prefix::{
    After, EntryId, PrefixCache, PrefixFamily, SnapshotEntryMeta,
};
use cuteafd_engine::reserve::{Demand, DraftDemand, KvReserve, Lease};
use cuteafd_hostcache::copy::CopyEngine;
use cuteafd_transport::remote_arena::{NativeRemoteArenaBackend, RemoteArenaBackend};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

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
    /// True once new evictions/stores to the primary tier have been halted for this
    /// `KvTierRuntime` instance's lifetime after a detached vault slot exhausted bounded
    /// release retries (existing vaulted snapshots and active restores remain intact).
    pub primary_eviction_halted: bool,
    /// True once new evictions/stores to the fallback tier have been halted for this
    /// `KvTierRuntime` instance's lifetime.
    pub fallback_eviction_halted: bool,
    pub vaulted_snapshots: usize,
    pub restoring_conversations: usize,
    pub pending_cleanup: usize,
    pub unreleased_vault_slots: usize,
    /// Count of detached unreleased vault slots abandoned after exhausting bounded release
    /// retries (Review #5389 #2 / #5393 #1-#2/N1). Monotonic over the lifetime of this
    /// `KvTierRuntime` instance (resets if the runtime is rebuilt). Whenever incremented, new
    /// evictions/stores to the offending tier are halted for this runtime's lifetime so leaked
    /// vault capacity is observable and bounded without dropping healthy vaulted snapshots or
    /// failing active restores.
    pub abandoned_vault_slots: u64,
    pub quarantined_frames: usize,
    pub quarantined_buffers: usize,
    pub accounting: ExclusiveAccounting,
    pub shutdown_completed: bool,
}

/// Maximum bounded retries for a detached [`super::UnreleasedVaultSlot`] whose
/// `BackingVault::release_slot` keeps failing before abandoning it with an error log so
/// housekeeping cannot spin forever (Review #5381 I16).
const MAX_UNRELEASED_SLOT_RETRIES: u32 = 16;

/// Complete opted-in `#1521` Landing 1 serving runtime owned by the shared scheduler loop.
pub struct KvTierRuntime<'a, E: CopyEngine = HostCopyEngine<'a>, M: Clone + Default = ()> {
    coordinator: KvTierCoordinator,
    primary: Box<dyn ServingVault<E, M> + 'a>,
    fallback: Option<Box<dyn ServingVault<E, M> + 'a>>,
    mapper: Box<dyn KvTierPageMapper + 'a>,
    driver: Option<ProgressDriverHandle>,
    wake: WakeSignal,
    scheduler_wakeup: Arc<tokio::sync::Notify>,
    pending_work: Arc<AtomicBool>,
    meta: BTreeMap<u64, VaultedSnapshotMeta<M>>,
    active_eviction_meta: Option<VaultedSnapshotMeta<M>>,
    /// State slots whose restore cancellation is parked in `pending_cleanup`, paired with their
    /// exact `(page, generation)` frames so reconciliation checks coordinator state directly
    /// (immune to one-shot `poll_cleanup` consumption by evictions or tier failures!).
    pending_slot_releases: BTreeMap<u64, (i32, Vec<(u32, u64)>)>,
    /// State slots permanently unavailable due to unproven DMA quarantine (Review #5381 I17).
    quarantined_state_slots: BTreeSet<i32>,
    /// Bounded retry counter per detached unreleased vault slot `(tier, vault_id, slot, gen)`.
    unreleased_slot_retries: BTreeMap<(BackingTier, u32, u32, u64), u32>,
    /// Tiers halted for NEW evictions/stores for the lifetime of this `KvTierRuntime` instance
    /// after abandoning a permanently wedged detached vault slot (Review #5393 #1-#2). Existing
    /// vaulted snapshots and in-flight restores on these tiers remain intact; new evictions spill
    /// to any remaining healthy non-halted tier or drop cleanly on card.
    eviction_halted_tiers: BTreeSet<BackingTier>,
    /// Count of detached unreleased vault slots abandoned after `MAX_UNRELEASED_SLOT_RETRIES`.
    /// Monotonic over the lifetime of this `KvTierRuntime` instance (resets if rebuilt).
    abandoned_vault_slots: u64,
    max_poll_rounds_per_step: usize,
    next_conversation_id: u64,
    next_step_id: u64,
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
                "KvTierRuntime requires an enabled KvTierMode (Spark or HostDdr5)".into(),
            ));
        };
        if primary.backing_tier() != expected_tier {
            return Err(KvPagingError::InvalidConfig(format!(
                "KvTierRuntime primary vault tier {:?} does not match configured mode {:?}",
                primary.backing_tier(),
                config.mode
            )));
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
            mapper,
            driver,
            wake,
            scheduler_wakeup,
            pending_work,
            meta: BTreeMap::new(),
            active_eviction_meta: None,
            pending_slot_releases: BTreeMap::new(),
            quarantined_state_slots: BTreeSet::new(),
            unreleased_slot_retries: BTreeMap::new(),
            eviction_halted_tiers: BTreeSet::new(),
            abandoned_vault_slots: 0,
            max_poll_rounds_per_step: 8,
            next_conversation_id: 1,
            next_step_id: 1,
            telemetry: None,
            shutdown_done: false,
        })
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
        self.has_blocking_work()
            || self.coordinator.pending_cleanup_count() > 0
            || self.coordinator.unreleased_vault_slot_count() > 0
    }

    /// True ONLY for work that holds live GPU card pages or can unblock a waiting admission
    /// (active restores, active eviction, or cleanup batches holding card pages). Excludes
    /// detached `unreleased_vault_slots` so wedged vault slot release retries can never hang
    /// `DeferredAdmission` or block clean scheduler shutdown (Review #5381 I16).
    pub fn has_blocking_work(&self) -> bool {
        !self.coordinator.active_restore_ids().is_empty()
            || self.coordinator.active_eviction().is_some()
            || self.coordinator.pending_cleanup_holding_card_pages_count() > 0
            || self
                .coordinator
                .restoring_conversations()
                .values()
                .any(|c| matches!(c.state, RestoreState::Failed { .. }))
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

    /// True if new evictions/stores to `tier` have been halted for this runtime's lifetime
    /// after abandoning a permanently wedged detached vault slot (Review #5393 #1-#2).
    pub fn is_eviction_halted(&self, tier: BackingTier) -> bool {
        self.eviction_halted_tiers.contains(&tier)
    }

    fn tier_accepts_evictions(&self, tier: BackingTier) -> bool {
        self.coordinator.tier_health(tier).is_active() && !self.eviction_halted_tiers.contains(&tier)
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
            restoring_conversations: self.coordinator.active_restore_ids().len(),
            pending_cleanup: self.coordinator.pending_cleanup_count(),
            unreleased_vault_slots: self.coordinator.unreleased_vault_slot_count(),
            abandoned_vault_slots: self.abandoned_vault_slots,
            quarantined_frames: self.coordinator.fences().quarantined_frame_count(),
            quarantined_buffers: self.coordinator.fences().quarantined_buffer_count(),
            accounting: self.coordinator.accounting(),
            shutdown_completed: self.shutdown_done,
        }
    }

    /// JSON telemetry block published under `/v1/stats` `"kv_tier"` ONLY when KV tiering is on.
    /// Note: `abandoned_vault_slots` is monotonic over the lifetime of this `KvTierRuntime`
    /// instance and resets if the runtime is rebuilt.
    pub fn stats_json(&self) -> serde_json::Value {
        let snap = self.stats_snapshot();
        serde_json::json!({
            "mode": match snap.mode {
                KvTierMode::Off => "off",
                KvTierMode::Spark => "spark",
                KvTierMode::HostDdr5 => "host_ddr5",
            },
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
            "shutdown_completed": snap.shutdown_completed,
        })
    }

    fn publish_telemetry(&self) {
        if let Some(observer) = &self.telemetry {
            if let Ok(mut guard) = observer.lock() {
                *guard = self.stats_snapshot();
            }
        }
    }

    fn sync_pending_flag(&mut self, cache: &mut PrefixCache<E, M>) {
        let mut pending = self.has_active_work();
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
        }
    }

    fn refresh_accounting(&mut self, cache: &PrefixCache<E, M>) {
        let page_rows = cache.layout().page_rows.max(1);
        let native_rows = usize::from(self.coordinator.config().native_unit_rows).max(1);
        let pages_per_unit = (native_rows / page_rows).max(1);
        let used_pages = cache.pool().capacity().saturating_sub(cache.pool().free());
        let hot_card_units = used_pages / pages_per_unit;
        let _ = self.coordinator.refresh_accounting(hot_card_units);
        self.publish_telemetry();
    }

    fn prune_stale_meta(&mut self) {
        // Review #5381 I10: retain metadata for BOTH live vaulted snapshots AND snapshots
        // referenced by in-flight restoring conversations (e.g. during transient `release_slot`
        // retry after `complete_restore_and_release_vault_slots` detached the snapshot from
        // `vaulted`).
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
    /// 1. Continuing an in-progress `ActiveEviction` always uses its locked tier.
    /// 2. Primary tier (Spark `#1519` when `KV_TIER=spark`) if active with free unit capacity.
    /// 3. Fallback tier (Host DDR5 within `HOST_CACHE_BYTES`) if attached, active, with free unit
    ///    capacity (avoiding needless Spark LRU drops when DDR5 slack is available).
    /// 4. Primary tier if active with a droppable unpinned vaulted snapshot (LRU replace).
    /// 5. Fallback tier if active with a droppable unpinned vaulted snapshot (LRU replace).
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
    /// so zero vault capacity is ever leaked!).
    pub fn register_vaulted_snapshot(
        &mut self,
        cache: &mut PrefixCache<E, M>,
        snapshot: VaultedSnapshot,
        meta: VaultedSnapshotMeta<M>,
    ) -> Result<u64, KvPagingError> {
        match self.coordinator.record_vaulted_snapshot(snapshot) {
            Ok(id) => {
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

    /// Vaults one inactive snapshot strictly from the `kind` bank (`Prompt` or `Turn`) BEFORE
    /// `PrefixCache::capture_media` would silently drop the oldest entry in that bank due to
    /// `retained_bank_entries(kind) >= max_entries`. No-op returning `EvictStepResult::Sufficient`
    /// when the bank has room (`zero overhead` when everything fits!).
    pub fn ensure_capture_room<F: PrefixFamily<M>>(
        &mut self,
        cache: &mut PrefixCache<E, M>,
        family: &F,
        kind: SnapshotKind,
    ) -> Result<EvictStepResult, KvPagingError> {
        if cache.max_entries() == 0 || cache.retained_bank_entries(kind) < cache.max_entries() {
            return Ok(EvictStepResult::Sufficient);
        }
        // If an incremental eviction is already in progress for another bank, let it continue
        // rather than colliding; otherwise strictly target the full `kind` bank (Review #5381 I4).
        let res = match self.evict_one_inactive_step_in_bank(cache, family, Some(kind), None)? {
            SingleEvictProgress::Progressed => EvictStepResult::Sufficient,
            SingleEvictProgress::InProgress => EvictStepResult::InProgress,
            SingleEvictProgress::NoVictim => EvictStepResult::NoEvictableVictim,
            SingleEvictProgress::RolledBack(reason) => EvictStepResult::RolledBack { reason },
        };
        self.sync_pending_flag(cache);
        self.refresh_accounting(cache);
        Ok(res)
    }

    fn evict_one_inactive_step_in_bank<F: PrefixFamily<M>>(
        &mut self,
        cache: &mut PrefixCache<E, M>,
        family: &F,
        bank: Option<SnapshotKind>,
        keep: Option<EntryId>,
    ) -> Result<SingleEvictProgress, KvPagingError> {
        let Some(target_tier) = self.choose_eviction_tier(cache) else {
            // Every backing tier is Down: drop the inactive card snapshot cleanly so GPU serving
            // never jams and running requests are never touched.
            let victim = match bank {
                Some(kind) => cache.freeing_victim_snapshot_in_bank(kind, keep),
                None => cache.freeing_victim_snapshot(keep),
            };
            let Some(victim) = victim else {
                return Ok(SingleEvictProgress::NoVictim);
            };
            cache
                .evict_snapshot(family, victim.id)
                .map_err(|e| KvPagingError::Prefix(e.to_string()))?;
            return Ok(SingleEvictProgress::Progressed);
        };

        if self.coordinator.active_eviction().is_none() {
            let victim = match bank {
                Some(kind) => cache.freeing_victim_snapshot_in_bank(kind, keep),
                None => cache.freeing_victim_snapshot(keep),
            };
            let Some(victim) = victim else {
                return Ok(SingleEvictProgress::NoVictim);
            };
            self.active_eviction_meta = cache
                .snapshot_entry_meta(victim.id)
                .map(VaultedSnapshotMeta::from);
        }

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
        let outcome = coord.evict_inactive_snapshot_to_vault_in_bank(
            cache,
            family,
            &mut handle,
            bank,
            keep,
            &leg_specs,
            |unit_pages, legs| mapper.build_store_reqs(target_tier, unit_pages, legs),
            max_poll_rounds,
        );

        match outcome {
            Ok(EvictOutcome::Disabled) | Ok(EvictOutcome::NoEvictableVictim) => {
                self.active_eviction_meta = None;
                Ok(SingleEvictProgress::NoVictim)
            }
            Ok(EvictOutcome::InProgress { .. }) => {
                self.wake.notify();
                Ok(SingleEvictProgress::InProgress)
            }
            Ok(EvictOutcome::MovedToVault { snapshot_id, .. }) => {
                if let Some(mut meta) = self.active_eviction_meta.take() {
                    // Only retain whole-prompt `After` logits when the vaulted snapshot was NOT
                    // truncated to shorter complete native units (prevents stale-frontier logits!).
                    let vaulted_len = self
                        .coordinator
                        .vaulted_snapshots()
                        .get(&snapshot_id)
                        .map_or(0, |s| s.tokens.len());
                    if meta.original_tokens_len != vaulted_len {
                        meta.after = After::default();
                    }
                    self.meta.insert(snapshot_id, meta);
                }
                self.prune_stale_meta();
                Ok(SingleEvictProgress::Progressed)
            }
            Ok(EvictOutcome::DroppedCleanly { .. }) => {
                self.active_eviction_meta = None;
                self.prune_stale_meta();
                Ok(SingleEvictProgress::Progressed)
            }
            Ok(EvictOutcome::RolledBack { outcome, reason }) => {
                self.active_eviction_meta = None;
                if let CancelOutcome::Quarantined { frames } = outcome {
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
                }
                Ok(SingleEvictProgress::RolledBack(reason))
            }
            Err(KvPagingError::TierDown {
                tier,
                quiescent,
                reason,
            }) => {
                self.active_eviction_meta = None;
                let _ = self.handle_tier_failure(cache, family, tier, quiescent, &reason, &[], &[]);
                // Retry next loop iteration on fallback tier (or clean card drop if none).
                Ok(SingleEvictProgress::Progressed)
            }
            Err(KvPagingError::Transport { quiescent, reason }) => {
                self.active_eviction_meta = None;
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
            Err(err) => {
                self.active_eviction_meta = None;
                Err(err)
            }
        }
    }

    /// Finds the deepest eligible vaulted snapshot matching `(tokens, media, sampled, identity)`.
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
            // Review #5381 I7 / Review #5389 #3: `requires_positional_mark` is populated from
            // `layout.mark_bytes > 0` at snapshot capture time (even if the device mark slot was
            // later dropped/reaped), so mark-bearing snapshots fail closed until vaulted mark
            // payloads are implemented, without unnecessarily rejecting mark-less snapshots.
            if meta.requires_positional_mark {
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
        let hot_card_tokens = cache
            .pool()
            .capacity()
            .checked_mul(cache.pool().page_rows())
            .ok_or(KvPagingError::Overflow("hot_card_tokens_cap"))?;
        self.coordinator
            .check_single_context_fits_card(lease.prompt(), hot_card_tokens)?;

        // Check banker's rule BEFORE evicting or allocating any card pages!
        let pre_room = cache.room(family);
        let Some(admitted_pages) =
            reserve.check_admissible(pre_room, active_demands, lease, draft, stalled)
        else {
            let _ = reserve.admit(pre_room, active_demands, lease, draft, stalled);
            return Ok(BeginRestoreOutcome::Waiting);
        };

        // Review #5381 I11/I13: pre-pin `snapshot_id` BEFORE calling `ensure_free_halves` so a
        // full vault can NEVER LRU-drop the very snapshot we are making card room to restore!
        if !self.coordinator.try_pin_vaulted_snapshot(snapshot_id) {
            return Ok(BeginRestoreOutcome::SnapshotUnavailable);
        }

        // Ensure `admitted_pages` are physically free per-half by vaulting inactive card snapshots
        // first! Always release our pre-pin on EVERY non-admitted path and right before
        // `admit_returning_restore`.
        let need_halves = cache.pool().need_for(0..admitted_pages).0;
        let free_h = cache.pool().free_halves();
        if free_h[0] < need_halves[0] || free_h[1] < need_halves[1] {
            let evict_res = self.ensure_free_halves(cache, family, need_halves, None);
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
        if !self.coordinator.vaulted_snapshots().contains_key(&snapshot_id) {
            return Ok(BeginRestoreOutcome::SnapshotUnavailable);
        }

        // Snapshot `Room` strictly BEFORE allocating destination card pages so `KvReserve::admit`
        // inside `KvTierCoordinator::admit_returning_restore` never double-subtracts them.
        let room_before_alloc = cache.room(family);
        let alloc_rows = admitted_pages
            .checked_mul(cache.pool().page_rows())
            .ok_or(KvPagingError::Overflow("restore_alloc_rows"))?;
        let admitted = cache
            .admit_cold(family, lease.prompt(), alloc_rows, build_placement)
            .map_err(|e| KvPagingError::Prefix(e.to_string()))?;
        let card_pages = family.pages(&admitted.placement).to_vec();
        let dest_frames: Vec<(u32, u64)> = card_pages
            .iter()
            .map(|&p| (p, u64::from(cache.pool().generation(p))))
            .collect();

        let conversation_id = self.next_conversation_id;
        self.next_conversation_id = self
            .next_conversation_id
            .checked_add(1)
            .ok_or(KvPagingError::Overflow("kv_tier_conversation_id"))?;

        match self.coordinator.admit_returning_restore(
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
        let tracked_frames: Vec<(u32, u64)> = card_pages
            .iter()
            .map(|&p| (p, u64::from(cache.pool().generation(p))))
            .collect();

        let conv_info = self
            .coordinator
            .restoring_conversations()
            .get(&conversation_id)
            .map(|c| (c.tier, c.state.clone()));

        let tier = match conv_info {
            None => {
                // Already reaped/failed; release pages only if not quarantined.
                if self.coordinator.fences().all_recyclable(&tracked_frames) {
                    let _ = cache.release(family, &card_pages);
                    return Ok(CancelOutcome::DrainedClean);
                }
                self.record_quarantined_state_slot(slot);
                return Ok(CancelOutcome::Quarantined {
                    frames: tracked_frames,
                });
            }
            // Review #5381 B1: if an eviction/cleanup-side `on_tier_failure` already moved this
            // conversation to `Failed` before the client disconnected, reap it cleanly here rather
            // than calling `cancel_restore_with_cache` (which rejects non-Restoring entries!).
            Some((_, RestoreState::Failed { quiescent, .. })) => {
                let _ = self.coordinator.finish_restore(conversation_id);
                if quiescent && self.coordinator.fences().all_recyclable(&tracked_frames) {
                    let _ = cache.release(family, &card_pages);
                    self.prune_stale_meta();
                    self.sync_pending_flag(cache);
                    self.refresh_accounting(cache);
                    return Ok(CancelOutcome::DrainedClean);
                }
                self.record_quarantined_state_slot(slot);
                self.prune_stale_meta();
                self.sync_pending_flag(cache);
                self.refresh_accounting(cache);
                return Ok(CancelOutcome::Quarantined {
                    frames: tracked_frames,
                });
            }
            Some((_, RestoreState::Ready)) => {
                let _ = self.coordinator.finish_restore(conversation_id);
                let _ = cache.release(family, &card_pages);
                self.prune_stale_meta();
                self.sync_pending_flag(cache);
                self.refresh_accounting(cache);
                return Ok(CancelOutcome::DrainedClean);
            }
            Some((tier, RestoreState::Restoring)) => tier,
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
    /// 2. Any in-progress incremental multi-unit eviction (never dropping already-released slots!)
    /// 3. All active returning-conversation restores (`max_restore_units_per_step` per conversation)
    /// 4. Reconciliation of `pending_slot_releases` and sweep of any `Failed` restores (from
    ///    eviction/cleanup/restore tier failures) so zero requests hang and zero slots leak!
    ///
    /// Never blocks active decode steps on the card!
    pub fn poll_and_step<F: PrefixFamily<M>>(
        &mut self,
        cache: &mut PrefixCache<E, M>,
        family: &F,
    ) -> Result<StepProgressReport<M>, KvPagingError> {
        let mut report = StepProgressReport::default();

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

        // 2. Advance any in-progress incremental multi-unit eviction by one bounded step.
        // Review #5381 I5/I9: NEVER `?` out here — log and record any eviction error so already
        // released state slots and step 3 active restores are NEVER lost on this tick!
        if self.coordinator.active_eviction().is_some() {
            if let Err(err) = self.evict_one_inactive_step_in_bank(cache, family, None, None) {
                tracing::warn!(error = %err, "kv_tier incremental eviction step failed");
                report.eviction_error = Some(err.to_string());
            }
        }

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
                                let unit = usize::from(self.coordinator.config().native_unit_rows);
                                (m.original_tokens_len / unit) * unit
                            })
                        })
                        .unwrap_or_else(|| {
                            c.total_units * usize::from(self.coordinator.config().native_unit_rows)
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
                    report.completions.push(RestoreCompletion::Ready {
                        conversation_id: conv_id,
                        snapshot_id,
                        tier,
                        resume: resume_len,
                        meta,
                    });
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

        // Final sweep & state-slot reconciliation (catches anything drained/failed in steps 1-3!).
        self.drain_failed_restores(&mut report.completions);
        report
            .released_state_slots
            .extend(self.reconcile_pending_slot_releases());
        report.cleanup.remaining = self.coordinator.pending_cleanup_count();
        self.prune_stale_meta();
        self.sync_pending_flag(cache);
        self.refresh_accounting(cache);
        Ok(report)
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
                pending_cleanup_remaining: self.coordinator.pending_cleanup_count(),
                unreleased_vault_slots_remaining: self.coordinator.unreleased_vault_slot_count(),
                accounting: self.coordinator.accounting(),
            });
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

        // 2. Cancel every remaining in-flight restore safely through dual-fence cancel.
        for (conv_id, card_pages) in remaining_restores {
            let _ = self.cancel_restore(conv_id, -1, card_pages, cache, family);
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

        self.meta.clear();
        self.pending_slot_releases.clear();
        self.shutdown_done = true;
        self.refresh_accounting(cache);
        Ok(ShutdownReport {
            driver_stats,
            driver_timed_out_non_quiescent,
            released_vaulted_snapshots,
            pending_cleanup_remaining: self.coordinator.pending_cleanup_count(),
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
