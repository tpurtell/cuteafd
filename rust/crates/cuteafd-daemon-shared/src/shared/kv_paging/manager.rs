//! Landing 1 Exclusive Whole-Page KV Tiering Coordinator on v10 `PrefixCache` + `KvReserve`
//! (`#1521` §§1, 3, 5).
//!
//! Enforces the 4 surgical deltas on v10:
//! 1. **Eviction-time exclusive store:** zero copy-out when active requests and retained snapshots
//!    fit on card; under card pressure, selects victims strictly via v10 `freeing_victim`
//!    (`sole_owner_pages`, no running or shared frames copied),
//!    bounds per-step work by `config.max_evict_units_per_step` via incremental [`ActiveEviction`],
//!    and moves complete native units via atomic 5-step [`MigrationTx`].
//! 2. **Full-card + full-vault no-jam rule:** drops the LRU retained snapshot in the vault first
//!    (prompt-first tiebreak); if no vault snapshot is droppable, drops the evicted inactive card
//!    unit cleanly (zero `H_swap`, zero cooldown, zero running victims).
//! 3. **Atomic non-blocking returning restore:** admits every returning conversation via ONE
//!    atomic [`KvReserve::admit`] call (zero piecemeal deadlock), rejects duplicate conversation
//!    IDs and concurrent restores of an already-pinned snapshot before admission, derives exact
//!    frame stride from `(native_unit_rows, cache_page_rows)`, holds vault-slot release until ALL
//!    units of a conversation succeed (invalidating and cleanly reclaiming on partial failure),
//!    and retains any unfinished cancelled/timed-out/failed transactions and held `PrefixCache`
//!    pages in `pending_cleanup` until every leg and dual fence retires cleanly (or permanently
//!    quarantines on `quiescent == false`).
//! 4. **Opaque Spark rank loss & dual-fence quarantine:** on tier failure, drops all vaulted
//!    conversations and snapshots cleanly; recycles frames iff `quiescent == true` AND GPU
//!    `FramePinSet` consumers retire, or permanently quarantines frames & buffers on
//!    `quiescent == false`.

use super::tx::{
    ComponentLeg, FrameFenceTracker, LegOutcome, MigrationTx, MigrationTxState, RestoreLegSpec,
    StoreLegSpec,
};
use super::vault::{BackingVault, VaultFetchReq, VaultHandle, VaultStoreReq};
use super::{BackingTier, KvPagingError, KvTierMode, TierHealth};
use cuteafd_core::prefix::SnapshotKind;
use cuteafd_engine::prefix::{EntryId, MarkSlot, PrefixCache, PrefixError, PrefixFamily, ResidentPrefix};
use cuteafd_engine::reserve::{Demand, DraftDemand, KvReserve, Lease, Room};
use cuteafd_hostcache::copy::CopyEngine;
use std::collections::{BTreeMap, BTreeSet};

/// Static configuration of the Landing 1 tiering coordinator.
///
/// Defaults to [`KvTierMode::Off`] so v10 behavior is 100% untouched unless explicitly enabled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvTierConfig {
    pub mode: KvTierMode,
    /// Complete native allocation unit in tokens (`64` on GLM-5.4, `256` on GLM-5.3-Flash).
    pub native_unit_rows: u16,
    /// Fixed per-step unit budget for non-blocking returning-conversation restores (`Class::Prefix`).
    pub max_restore_units_per_step: usize,
    /// Fixed per-step unit budget for eviction move-outs (`Class::Prefix`).
    pub max_evict_units_per_step: usize,
}

impl Default for KvTierConfig {
    fn default() -> Self {
        Self {
            mode: KvTierMode::Off,
            native_unit_rows: 64,
            max_restore_units_per_step: 4,
            max_evict_units_per_step: 4,
        }
    }
}

/// One committed component vault slot belonging to a vaulted native unit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VaultSlotBinding {
    pub vault_id: u32,
    pub owner_rank: u16,
    pub format_tag: u64,
    pub slot: u32,
    pub generation: u64,
    pub subpage_rows: u16,
}

/// One complete native allocation unit residing exclusively in a backing vault.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VaultedUnit {
    pub logical_unit_idx: usize,
    pub native_unit_rows: u16,
    pub tier: BackingTier,
    pub legs: Vec<VaultSlotBinding>,
}

/// An inactive snapshot with an exclusively vaulted suffix.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VaultedSnapshot {
    pub snapshot_id: u64,
    pub kind: SnapshotKind,
    pub last_use: u64,
    pub tokens: Vec<u32>,
    pub tier: BackingTier,
    /// The anchor is protected during the store only. Keep the complete leading
    /// page identities without pinning them so another retained entry can take over.
    pub shared_prefix: Option<ResidentPrefix>,
    pub units: Vec<VaultedUnit>,
    /// True while a returning conversation is actively restoring (or draining cancellation of)
    /// this snapshot, preventing LRU vault drops or duplicate restores from touching its slots.
    pub pinned_by_restore: bool,
}

impl VaultedSnapshot {
    pub(super) fn binding(&self) -> Option<(EntryId, usize)> {
        self.shared_prefix.as_ref().map(ResidentPrefix::binding)
    }

    pub(super) fn prefix_available<E: CopyEngine, M: Clone + Default>(
        &self, cache: &PrefixCache<E, M>,
    ) -> bool {
        self.shared_prefix.as_ref().is_none_or(|prefix| cache.resolve_resident_prefix(prefix).is_some())
    }

    fn rebind_prefix<E: CopyEngine, M: Clone + Default>(&mut self, cache: &PrefixCache<E, M>) -> bool {
        let Some(prefix) = &self.shared_prefix else { return true };
        let Some(owner) = cache.resolve_resident_prefix(prefix) else { return false };
        if prefix.binding().0 != owner {
            let Some(rebound) = cache.resident_prefix(owner, prefix.pages().len()) else { return false };
            self.shared_prefix = Some(rebound);
        }
        true
    }
}

/// State of a returning conversation restoring its vaulted units without blocking active requests.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RestoreState {
    Restoring,
    Ready,
    Failed { quiescent: bool, reason: String },
}

/// In-flight non-blocking restore of one atomically admitted returning conversation.
#[derive(Clone, Debug)]
pub struct RestoringConversation {
    pub conversation_id: u64,
    pub snapshot_id: u64,
    pub tier: BackingTier,
    pub lease: Lease,
    pub admitted_pages: usize,
    /// Exact number of `PrefixCache` pages per native allocation unit
    /// (`native_unit_rows / cache_page_rows`), derived from geometry rather than dividing
    /// `destination_frames.len() / total_units`.
    pub pages_per_unit: usize,
    /// Shared placement pages preceding the DMA destinations.
    pub shared_prefix_pages: usize,
    pub destination_frames: Vec<(u32, u64)>,
    pub total_units: usize,
    pub restored_units: usize,
    pub inflight_tx: Option<MigrationTx>,
    pub state: RestoreState,
}

/// Outcome of attempting ONE atomic `KvReserve::admit` for a returning conversation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RestoreAdmission {
    /// Atomically admitted under v10 banker's rule (`KvReserve::admit`).
    Admitted { pages: usize },
    /// Banker's rule declined admission now; newcomer waits cleanly holding ZERO card frames.
    Waiting,
}

/// Explicit outcome of cancelling an in-flight restore or eviction transaction.
///
/// Never reports quiescence or clean release on poll-budget exhaustion.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CancelOutcome {
    /// Every submitted leg reached a quiescent terminal state AND every frame passed
    /// `fences.is_recyclable(frame, gen)`; any held destination `PrefixCache` pages have been
    /// released cleanly.
    DrainedClean,
    /// At least one leg is still pending (or a frame still holds an active fence) after the
    /// bounded poll attempt. The transaction and any held `PrefixCache` page references remain
    /// safely owned inside `KvTierCoordinator::pending_cleanup` until retired by `poll_cleanup`.
    PendingCleanup { remaining_txs: usize },
    /// At least one leg terminated with `Failed { quiescent: false }` (unproven DMA drain) or
    /// referenced an already-quarantined frame. Affected frames are permanently quarantined in
    /// `FrameFenceTracker` and NEVER returned to `PrefixCache`.
    Quarantined { frames: Vec<(u32, u64)> },
}

/// Summary returned by [`KvTierCoordinator::poll_cleanup`] /
/// [`KvTierCoordinator::poll_cleanup_vault_only`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CleanupPollReport {
    /// Pending cleanup entries that reached full quiescence + recyclability (and released any held
    /// `PrefixCache` pages).
    pub drained_clean: usize,
    /// Pending cleanup entries that hit unproven DMA and permanently quarantined their frames
    /// without returning held pages to `PrefixCache`.
    pub quarantined: usize,
    /// Pending cleanup entries still waiting on transport legs, fences, or a `PrefixCache` handle.
    pub remaining: usize,
    /// Frames permanently quarantined during this poll pass.
    pub newly_quarantined_frames: Vec<(u32, u64)>,
    /// Card pages safely returned to `PrefixCache` during this poll pass.
    pub released_pages: Vec<u32>,
}

/// Incremental state of an in-progress multi-unit eviction bounded by
/// `KvTierConfig::max_evict_units_per_step`.
#[derive(Clone, Debug)]
pub struct ActiveEviction {
    pub entry_id: EntryId,
    pub kind: SnapshotKind,
    pub tier: BackingTier,
    pub tokens: Vec<u32>,
    pub shared_prefix: Option<(EntryId, usize)>,
    pub unit_pages: Vec<u32>,
    /// DMA and failure quarantine apply only to the private suffix.
    pub unit_frames: Vec<(u32, u64)>,
    pub pages_per_unit: usize,
    pub complete_units: usize,
    pub next_unit_idx: usize,
    pub moved_units: Vec<VaultedUnit>,
    pub inflight_tx: Option<MigrationTx>,
    /// Explicit DMA source page references retained on `PrefixCache` while `inflight_tx` is live.
    pub held_cache_pages: Vec<u32>,
    /// Device arena [`MarkSlot`] owned by `entry_id` at eviction start for mark-bearing families
    /// (`None` for mark-free families). Re-verified across incremental steps before ownership flip.
    pub expected_mark_slot: Option<MarkSlot>,
    pub total_vault_lru_dropped: usize,
}

/// Classifies why an eviction rolled back so callers distinguish non-fault card-side races
/// (protected `keep` anchor, new shared reference, mark-slot/generation change, or disappeared
/// card entry) from genuine backing-vault store failures without brittle string matching.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvictRollbackKind {
    /// Non-fault card-side race: victim matched `keep`, disappeared/became unfreeable, acquired a
    /// new reference or consumer pin, or changed bank/mark-slot/generation mid-eviction.
    CardRace,
    /// Backing-vault store transaction failed or rolled back while writing units to the vault.
    StoreFailure,
}

/// Outcome of evicting one inactive snapshot under card pool pressure.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EvictOutcome {
    /// Tiering disabled (`KV_TIER=off`).
    Disabled,
    /// No inactive snapshot with `snapshot_only_pages` exists (running requests are NEVER victims).
    NoEvictableVictim,
    /// Incremental step-bounded eviction moved at most `config.max_evict_units_per_step` units and
    /// preserved remaining units on [`ActiveEviction`] for subsequent steps.
    InProgress {
        evicting_entry: EntryId,
        units_moved_this_step: usize,
        units_moved_total: usize,
        total_units: usize,
        vault_lru_dropped: usize,
    },
    /// Moved the private complete native units exclusively to the vault and freed card frames.
    MovedToVault {
        snapshot_id: u64,
        evicted_entry: EntryId,
        units_moved: usize,
        vault_lru_dropped: usize,
    },
    /// Full-card + full-vault with no droppable vault snapshot, incomplete tail, or shared page:
    /// dropped the evicted inactive card snapshot cleanly (recomputable later; zero `H_swap`,
    /// zero jam, zero running victims, zero duplicate vault copies).
    DroppedCleanly { evicted_entry: EntryId },
    /// Move-out transaction rolled back (cleanly drained, parked in `pending_cleanup`, or
    /// permanently quarantined); source stayed valid on card.
    RolledBack {
        kind: EvictRollbackKind,
        outcome: CancelOutcome,
        reason: String,
    },
}

/// Report returned by [`KvTierCoordinator::on_tier_failure`] after opaque Spark rank loss.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TierFailureReport {
    pub tier: BackingTier,
    pub quiescent: bool,
    pub dropped_vaulted_snapshots: usize,
    pub failed_conversations: Vec<u64>,
    pub quarantined_frames: usize,
    pub quarantined_buffers: usize,
}

/// Exclusive single-copy capacity & lifecycle accounting (`§1`, `§7.1`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExclusiveAccounting {
    pub hot_card_units: usize,
    pub exclusive_vault_units: usize,
    pub hot_card_tokens: u64,
    pub exclusive_vault_tokens: u64,
    pub total_unique_tokens: u64,
    pub vault_writes_submitted: u64,
    pub vault_lru_drops: u64,
    pub card_clean_drops: u64,
    pub restores_completed: u64,
    pub vault_copies_deleted_after_restore: u64,
}

impl ExclusiveAccounting {
    /// Verifies the strict exclusive single-copy invariant:
    /// `total_unique_tokens == hot_card_tokens + exclusive_vault_tokens`.
    pub fn check_exclusive_invariant(&self) -> Result<(), KvPagingError> {
        let sum = self
            .hot_card_tokens
            .checked_add(self.exclusive_vault_tokens)
            .ok_or(KvPagingError::Overflow("exclusive_accounting_sum"))?;
        if sum != self.total_unique_tokens {
            return Err(KvPagingError::InvalidConfig(format!(
                "exclusive single-copy violation: hot ({}) + vault ({}) != total ({})",
                self.hot_card_tokens, self.exclusive_vault_tokens, self.total_unique_tokens
            )));
        }
        Ok(())
    }
}

/// Typed error returned by [`KvTierCoordinator::record_vaulted_snapshot`] preserving ownership
/// of the rejected [`VaultedSnapshot`] (and all of its allocated vault slot bindings) so the
/// caller can release or re-register those slots without leaking vault capacity.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{error}")]
pub struct RecordVaultedSnapshotError {
    #[source]
    pub error: KvPagingError,
    pub snapshot: VaultedSnapshot,
}

impl RecordVaultedSnapshotError {
    pub fn into_parts(self) -> (KvPagingError, VaultedSnapshot) {
        (self.error, self.snapshot)
    }
}

/// One unreleased vault slot binding retained after a failed [`BackingVault::release_slot`] so
/// neither the failing leg nor any sibling leg is ever silently orphaned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnreleasedVaultSlot {
    pub tier: BackingTier,
    pub snapshot_id: Option<u64>,
    pub conversation_id: Option<u64>,
    pub vault_id: u32,
    pub slot: u32,
    pub generation: u64,
}

/// Owned cleanup entry holding a cancelled/timed-out/fence-blocked `MigrationTx` and/or held
/// `PrefixCache` page references until EVERY leg reaches terminal quiescent status AND EVERY
/// frame satisfies `fences.is_recyclable(frame, gen)`.
#[derive(Clone, Debug)]
struct PendingCleanupItem {
    tx: Option<MigrationTx>,
    held_cache_pages: Vec<u32>,
    held_frames: Vec<(u32, u64)>,
    pinned_snapshot_id: Option<u64>,
    invalidate_snapshot_on_drain: bool,
    conversation_id: Option<u64>,
    tier: BackingTier,
}

enum UnitEvictResult {
    Committed {
        unit: VaultedUnit,
        lru_dropped: usize,
        release_dma_pages: Vec<u32>,
    },
    /// Transfer still in-flight on the backing vault after the per-step poll budget: park the
    /// `MigrationTx` and its retained DMA source pages on [`ActiveEviction`] and return
    /// [`EvictOutcome::InProgress`] without cancelling or restarting from unit 0.
    InFlight {
        tx: MigrationTx,
        lru_dropped: usize,
        held_dma_pages: Vec<u32>,
    },
    DropCleanly {
        release_dma_pages: Vec<u32>,
    },
    RolledBack {
        outcome: CancelOutcome,
        reason: String,
        release_dma_pages: Option<Vec<u32>>,
    },
    ErrorWithRelease {
        err: KvPagingError,
        release_dma_pages: Option<Vec<u32>>,
    },
}

/// Landing 1 exclusive whole-page tiering coordinator layered directly over v10 `PrefixCache` +
/// `KvReserve` (zero duplicate `BackingDirectory`/`PageLease`).
///
/// This PR (`#1521` PR 3/3, `closes_item=false`) lands the shared coordinator state machine and
/// daemon placement validation foundation; opted-in live serving-loop hookup is tracked in the
/// follow-up serving-integration PR under `#1521`.
pub struct KvTierCoordinator {
    config: KvTierConfig,
    fences: FrameFenceTracker,
    tier_health: BTreeMap<BackingTier, TierHealth>,
    vaulted: BTreeMap<u64, VaultedSnapshot>,
    last_retained_ids: Vec<EntryId>,
    restoring: BTreeMap<u64, RestoringConversation>,
    active_eviction: Option<ActiveEviction>,
    pending_cleanup: Vec<PendingCleanupItem>,
    unreleased_vault_slots: Vec<UnreleasedVaultSlot>,
    accounting: ExclusiveAccounting,
    next_tx_id: u64,
    next_snapshot_id: u64,
    clock: u64,
}

impl KvTierCoordinator {
    pub fn new(config: KvTierConfig) -> Self {
        let mut tier_health = BTreeMap::new();
        tier_health.insert(BackingTier::SparkRdma, TierHealth::Active);
        tier_health.insert(BackingTier::HostDdr5, TierHealth::Active);
        Self {
            config,
            fences: FrameFenceTracker::new(),
            tier_health,
            vaulted: BTreeMap::new(),
            last_retained_ids: Vec::new(),
            restoring: BTreeMap::new(),
            active_eviction: None,
            pending_cleanup: Vec::new(),
            unreleased_vault_slots: Vec::new(),
            accounting: ExclusiveAccounting::default(),
            next_tx_id: 1,
            next_snapshot_id: 1,
            clock: 0,
        }
    }

    pub fn config(&self) -> KvTierConfig {
        self.config
    }

    pub fn is_enabled(&self) -> bool {
        self.config.mode.is_enabled()
    }

    pub fn fences(&self) -> &FrameFenceTracker {
        &self.fences
    }

    pub fn fences_mut(&mut self) -> &mut FrameFenceTracker {
        &mut self.fences
    }

    pub fn tier_health(&self, tier: BackingTier) -> &TierHealth {
        self.tier_health
            .get(&tier)
            .unwrap_or(&TierHealth::Active)
    }

    pub fn vaulted_snapshots(&self) -> &BTreeMap<u64, VaultedSnapshot> {
        &self.vaulted
    }

    pub fn restoring_conversations(&self) -> &BTreeMap<u64, RestoringConversation> {
        &self.restoring
    }

    /// Conversation IDs currently in [`RestoreState::Restoring`].
    pub fn active_restore_ids(&self) -> Vec<u64> {
        self.restoring
            .iter()
            .filter(|(_, c)| c.state == RestoreState::Restoring)
            .map(|(&id, _)| id)
            .collect()
    }

    /// True iff `tier` has at least one unpinned vaulted snapshot eligible for LRU vault drop.
    pub fn has_droppable_vault_snapshot(&self, tier: BackingTier) -> bool {
        self.vaulted
            .values()
            .any(|s| !s.pinned_by_restore && s.tier == tier)
    }

    /// Releases every allocated vault slot belonging to a rejected [`VaultedSnapshot`] (for
    /// example one returned inside [`RecordVaultedSnapshotError`]) back to `vault`.
    ///
    /// Attempts EVERY leg across all units (never skipping sibling legs on an early error) and
    /// retains any failed slot release inside `unreleased_vault_slots` so zero vault capacity is
    /// ever silently leaked.
    pub fn release_rejected_snapshot_slots<V: BackingVault + ?Sized>(
        &mut self,
        snapshot: &VaultedSnapshot,
        vault: &mut V,
    ) -> Result<(), KvPagingError> {
        if snapshot.tier != vault.tier() {
            return Err(KvPagingError::InvalidConfig(format!(
                "release_rejected_snapshot_slots vault tier {:?} does not match snapshot tier {:?}",
                vault.tier(),
                snapshot.tier
            )));
        }
        match self.release_snapshot_slots_or_retain(snapshot, None, &BTreeSet::new(), vault) {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }

    pub fn active_eviction(&self) -> Option<&ActiveEviction> {
        self.active_eviction.as_ref()
    }

    pub fn pending_cleanup_count(&self) -> usize {
        self.pending_cleanup.len()
    }

    /// Number of `pending_cleanup` batches that still hold unreleased GPU `PrefixCache` pages.
    pub fn pending_cleanup_holding_card_pages_count(&self) -> usize {
        self.pending_cleanup
            .iter()
            .filter(|item| !item.held_cache_pages.is_empty())
            .count()
    }

    /// Pre-pins a vaulted snapshot against `drop_lru_vault_snapshot` while making card room for
    /// its restore (Review #5381 I11/I13). Returns `true` if newly pinned by this call, `false`
    /// if the snapshot does not exist or is already pinned by another restore.
    pub fn try_pin_vaulted_snapshot(&mut self, snapshot_id: u64) -> bool {
        let Some(snap) = self.vaulted.get_mut(&snapshot_id) else {
            return false;
        };
        if snap.pinned_by_restore {
            return false;
        }
        snap.pinned_by_restore = true;
        true
    }

    /// Release a pre-pin or a drained restore. A pinned suffix may have missed
    /// an anchor replacement during the last retained-entry scan.
    pub fn unpin_vaulted_snapshot(&mut self, snapshot_id: u64) {
        if let Some(snap) = self.vaulted.get_mut(&snapshot_id) {
            if snap.pinned_by_restore && snap.shared_prefix.is_some() {
                self.last_retained_ids.clear();
            }
            snap.pinned_by_restore = false;
        }
    }

    /// Removes a permanently wedged detached [`UnreleasedVaultSlot`] after exhausting bounded
    /// retries so housekeeping cannot spin indefinitely (Review #5381 I16).
    pub fn abandon_detached_unreleased_slot(
        &mut self,
        tier: BackingTier,
        vault_id: u32,
        slot: u32,
        generation: u64,
    ) -> bool {
        let before = self.unreleased_vault_slots.len();
        self.unreleased_vault_slots.retain(|u| {
            !(u.conversation_id.is_none()
                && u.tier == tier
                && u.vault_id == vault_id
                && u.slot == slot
                && u.generation == generation)
        });
        self.unreleased_vault_slots.len() != before
    }

    /// Vault slot bindings whose [`BackingVault::release_slot`] returned an error and are
    /// retained under coordinator ownership until successfully reclaimed via
    /// [`Self::retry_unreleased_vault_slots`], [`Self::step_restore_nonblocking`], or
    /// [`Self::poll_cleanup`].
    pub fn unreleased_vault_slots(&self) -> &[UnreleasedVaultSlot] {
        &self.unreleased_vault_slots
    }

    pub fn unreleased_vault_slot_count(&self) -> usize {
        self.unreleased_vault_slots.len()
    }

    /// Retries releasing all retained [`UnreleasedVaultSlot`] entries belonging to `vault.tier()`.
    ///
    /// Attempts EVERY matching slot without stopping on the first error, removes every slot that
    /// releases cleanly, and retains any still-failing slots under coordinator ownership. Returns
    /// `Ok(released_count)` when every attempted slot for `vault.tier()` succeeded, or
    /// `Err(first_err)` if one or more slots still failed.
    pub fn retry_unreleased_vault_slots<V: BackingVault + ?Sized>(
        &mut self,
        vault: &mut V,
    ) -> Result<usize, KvPagingError> {
        let tier = vault.tier();
        let entries = std::mem::take(&mut self.unreleased_vault_slots);
        let mut released = 0usize;
        let mut first_err: Option<KvPagingError> = None;
        for entry in entries {
            if entry.tier != tier {
                self.unreleased_vault_slots.push(entry);
                continue;
            }
            match vault.release_slot(entry.vault_id, entry.slot, entry.generation) {
                Ok(()) => released += 1,
                Err(err) => {
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                    self.unreleased_vault_slots.push(entry);
                }
            }
        }
        if let Some(err) = first_err {
            Err(err)
        } else {
            Ok(released)
        }
    }

    /// Physical card page IDs currently held unreleased inside `pending_cleanup` awaiting proven
    /// transport + GPU fence retirement.
    pub fn pending_cleanup_held_pages(&self) -> Vec<u32> {
        self.pending_cleanup
            .iter()
            .flat_map(|item| item.held_cache_pages.iter().copied())
            .collect()
    }

    /// Generation-exact `(page, generation)` frames currently held inside `pending_cleanup`.
    pub fn pending_cleanup_held_frames(&self) -> BTreeSet<(u32, u64)> {
        self.pending_cleanup
            .iter()
            .flat_map(|item| item.held_frames.iter().copied())
            .collect()
    }

    /// True if `pending_cleanup` currently holds a cleanup batch for `conversation_id`.
    pub fn has_pending_cleanup_for_conversation(&self, conversation_id: u64) -> bool {
        self.pending_cleanup
            .iter()
            .any(|item| item.conversation_id == Some(conversation_id))
    }

    /// Reaps a completed (`Ready`) or failed (`Failed`) conversation entry from `restoring`.
    /// Refuses to remove an actively `Restoring` conversation.
    pub fn finish_restore(&mut self, conversation_id: u64) -> Option<RestoringConversation> {
        if self
            .restoring
            .get(&conversation_id)
            .is_some_and(|c| c.state != RestoreState::Restoring)
        {
            self.restoring.remove(&conversation_id)
        } else {
            None
        }
    }

    /// Recomputes live exclusive accounting (`hot_card_tokens + exclusive_vault_tokens ==
    /// total_unique_tokens`) from occupied card units, including restore destinations.
    pub fn refresh_accounting(
        &mut self,
        occupied_card_units: usize,
    ) -> Result<ExclusiveAccounting, KvPagingError> {
        // A restore owns its full destination placement for admission, but the suffix
        // still belongs to the vault until the atomic detach. Count only that overlap:
        // shared anchors, extra growth pages and pre-pins without destinations stay hot.
        // Cancellation transfers the destination and pin to cleanup together.
        let restoring = self.restoring.values().map(|c| c.snapshot_id);
        let draining = self.pending_cleanup.iter()
            .filter(|item| !item.held_cache_pages.is_empty())
            .filter_map(|item| item.pinned_snapshot_id);
        let staging_units: usize = restoring.chain(draining)
            .filter_map(|id| self.vaulted.get(&id))
            .map(|snap| snap.units.len())
            .sum();
        let hot_card_units = occupied_card_units.checked_sub(staging_units)
            .ok_or_else(|| KvPagingError::InvalidConfig(format!(
                "{staging_units} staged restore units exceed {occupied_card_units} occupied card units"
            )))?;
        let unit_rows = u64::from(self.config.native_unit_rows);
        let exclusive_vault_units: usize = self.vaulted.values().map(|s| s.units.len()).sum();
        let hot_card_tokens = (hot_card_units as u64)
            .checked_mul(unit_rows)
            .ok_or(KvPagingError::Overflow("hot_card_tokens"))?;
        let exclusive_vault_tokens = (exclusive_vault_units as u64)
            .checked_mul(unit_rows)
            .ok_or(KvPagingError::Overflow("exclusive_vault_tokens"))?;
        let total_unique_tokens = hot_card_tokens
            .checked_add(exclusive_vault_tokens)
            .ok_or(KvPagingError::Overflow("total_unique_tokens"))?;
        self.accounting.hot_card_units = hot_card_units;
        self.accounting.exclusive_vault_units = exclusive_vault_units;
        self.accounting.hot_card_tokens = hot_card_tokens;
        self.accounting.exclusive_vault_tokens = exclusive_vault_tokens;
        self.accounting.total_unique_tokens = total_unique_tokens;
        self.accounting.check_exclusive_invariant()?;
        Ok(self.accounting)
    }

    pub fn accounting(&self) -> ExclusiveAccounting {
        self.accounting
    }

    /// Landing 1 single-context bound (§1, §2): declines prompts/contexts exceeding card hot
    /// capacity fail-closed at admission before serve.
    pub fn check_single_context_fits_card(
        &self,
        requested_tokens: usize,
        hot_card_tokens: usize,
    ) -> Result<(), KvPagingError> {
        if requested_tokens > hot_card_tokens {
            return Err(KvPagingError::OversizedContext {
                requested_tokens,
                hot_card_tokens,
            });
        }
        Ok(())
    }

    fn pages_per_unit(
        native_unit_rows: u16,
        cache_page_rows: usize,
    ) -> Result<usize, KvPagingError> {
        let native_rows = usize::from(native_unit_rows);
        if cache_page_rows == 0 || native_rows == 0 || native_rows % cache_page_rows != 0 {
            return Err(KvPagingError::InvalidConfig(format!(
                "native_unit_rows ({native_rows}) must be a positive multiple of cache_page_rows ({cache_page_rows})"
            )));
        }
        let pages_per_unit = native_rows / cache_page_rows;
        if pages_per_unit == 0 {
            return Err(KvPagingError::InvalidConfig(
                "pages_per_unit must be positive".into(),
            ));
        }
        Ok(pages_per_unit)
    }

    fn dedup_frames(a: &[(u32, u64)], b: &[(u32, u64)]) -> Vec<(u32, u64)> {
        let mut out = Vec::with_capacity(a.len() + b.len());
        for &f in a.iter().chain(b.iter()) {
            if !out.contains(&f) {
                out.push(f);
            }
        }
        out
    }

    /// Attempts to release EVERY leg in `snap` (except any listed in `skip_slots`), NEVER
    /// returning early on the first error, and retains every failed leg inside
    /// `self.unreleased_vault_slots` so no sibling leg is skipped or silently orphaned.
    fn release_snapshot_slots_or_retain<V: BackingVault + ?Sized>(
        &mut self,
        snap: &VaultedSnapshot,
        conversation_id: Option<u64>,
        skip_slots: &BTreeSet<(u32, u32, u64)>,
        vault: &mut V,
    ) -> Option<KvPagingError> {
        let mut first_err: Option<KvPagingError> = None;
        for unit in &snap.units {
            for leg in &unit.legs {
                if skip_slots.contains(&(leg.vault_id, leg.slot, leg.generation)) {
                    continue;
                }
                if let Err(err) = vault.release_slot(leg.vault_id, leg.slot, leg.generation) {
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                    self.unreleased_vault_slots.push(UnreleasedVaultSlot {
                        tier: snap.tier,
                        snapshot_id: Some(snap.snapshot_id),
                        conversation_id,
                        vault_id: leg.vault_id,
                        slot: leg.slot,
                        generation: leg.generation,
                    });
                }
            }
        }
        first_err
    }

    /// Removes `snapshot_id` from `self.vaulted` and releases every vault slot NOT listed in
    /// `unproven_slots` (preventing reuse of slots touched by unproven `!quiescent` DMA),
    /// retaining any failed releases in `self.unreleased_vault_slots`.
    /// Guards against wrong-tier slot release by verifying `snap.tier == vault.tier()`.
    fn invalidate_snapshot_reclaiming_quiescent_slots<V: BackingVault + ?Sized>(
        &mut self,
        snapshot_id: u64,
        unproven_slots: &BTreeSet<(u32, u32, u64)>,
        vault: &mut V,
    ) {
        if self
            .vaulted
            .get(&snapshot_id)
            .is_some_and(|s| s.tier != vault.tier())
        {
            return;
        }
        let Some(snap) = self.vaulted.remove(&snapshot_id) else {
            return;
        };
        let _ = self.release_snapshot_slots_or_retain(&snap, None, unproven_slots, vault);
    }

    fn unproven_slots_of(tx: &MigrationTx) -> BTreeSet<(u32, u32, u64)> {
        tx.legs
            .iter()
            .filter(|l| l.outcome.is_unproven())
            .map(|l| (l.vault_id, l.slot, l.generation))
            .collect()
    }

    /// Picks the LRU unpinned vaulted snapshot (prompt first at equal `last_use`, matching
    /// `prefix/cache.rs:1899-1901`) and releases all of its component slots from `vault`,
    /// retaining any failed slot release in `self.unreleased_vault_slots`.
    pub fn drop_lru_vault_snapshot<V: BackingVault + ?Sized>(
        &mut self,
        vault: &mut V,
    ) -> Result<Option<u64>, KvPagingError> {
        self.drop_lru_vault_snapshot_matching(vault, |_| true)
    }

    /// Picks the LRU unpinned vaulted snapshot on `vault.tier()` matching `predicate` (prompt
    /// first at equal `last_use`) and releases all of its component slots from `vault`, retaining
    /// any failed slot release in `self.unreleased_vault_slots`.
    pub fn drop_lru_vault_snapshot_matching<V: BackingVault + ?Sized>(
        &mut self,
        vault: &mut V,
        mut predicate: impl FnMut(&VaultedSnapshot) -> bool,
    ) -> Result<Option<u64>, KvPagingError> {
        let victim_id = self
            .vaulted
            .iter()
            .filter(|(_, s)| !s.pinned_by_restore && s.tier == vault.tier() && predicate(s))
            .min_by_key(|(&id, s)| (s.last_use, s.kind == SnapshotKind::Turn, id))
            .map(|(&id, _)| id);
        let Some(id) = victim_id else {
            return Ok(None);
        };
        let snap = self.vaulted.remove(&id).expect("selected vaulted victim");
        let _ = self.release_snapshot_slots_or_retain(&snap, None, &BTreeSet::new(), vault);
        self.accounting.vault_lru_drops = self.accounting.vault_lru_drops.saturating_add(1);
        Ok(Some(id))
    }

    /// Drives all owned `pending_cleanup` transactions against `vault`, releasing held
    /// `PrefixCache` pages ONLY once every leg reaches a quiescent terminal outcome AND
    /// `fences.is_recyclable(frame, gen)` is true for EVERY held frame.
    ///
    /// On `Failed { quiescent: false }` (unproven DMA), permanently quarantines affected frames
    /// and NEVER returns held pages to `PrefixCache`.
    ///
    /// If `PrefixCache::release_dma_pages` fails a dirty `family.drain()` (before decrementing
    /// pool refs), preserves BOTH the failed batch AND all unvisited ready batches back in
    /// `self.pending_cleanup` for later retry or explicit quarantine via
    /// [`Self::quarantine_pending_cleanup`].
    pub fn poll_cleanup<E, M, F, V>(
        &mut self,
        cache: &mut PrefixCache<E, M>,
        family: &F,
        vault: &mut V,
    ) -> Result<CleanupPollReport, KvPagingError>
    where
        E: CopyEngine,
        M: Clone + Default,
        F: PrefixFamily<M>,
        V: VaultHandle<E, M>,
    {
        if self.pending_cleanup.is_empty() && self.unreleased_vault_slots.is_empty() {
            return Ok(CleanupPollReport::default());
        }
        let (mut report, ready_cache_items) =
            vault.with_vault(cache, |v| self.poll_cleanup_inner(v, true))?;
        if !report.newly_quarantined_frames.is_empty() {
            let bad_pages: Vec<u32> = report
                .newly_quarantined_frames
                .iter()
                .map(|&(p, _)| p)
                .collect();
            cache.unlink_snapshots_referencing_pages(family, &bad_pages);
        }
        let mut iter = ready_cache_items.into_iter();
        while let Some(item) = iter.next() {
            match cache.release_dma_pages(family, &item.held_cache_pages) {
                Ok(()) => {
                    if let Some(snap_id) = item.pinned_snapshot_id {
                        self.unpin_vaulted_snapshot(snap_id);
                    }
                    if let Some(conv_id) = item.conversation_id {
                        self.restoring.remove(&conv_id);
                    }
                    report.released_pages.extend(item.held_cache_pages);
                    report.drained_clean += 1;
                }
                Err(err) => {
                    // `PrefixCache::release` fails a dirty family drain BEFORE decrementing pool
                    // refs: re-queue the failed batch AND every remaining unvisited batch so zero
                    // page refs, snapshot pins, or conversation bindings are ever dropped!
                    self.pending_cleanup.push(item);
                    self.pending_cleanup.extend(iter);
                    return Err(KvPagingError::Prefix(err.to_string()));
                }
            }
        }
        report.remaining = self.pending_cleanup.len();
        Ok(report)
    }

    /// Explicitly quarantines all `pending_cleanup` batches belonging to `vault.tier()` (e.g.
    /// when a dirty `PrefixFamily::drain` fails unrecoverably and held cache pages cannot safely
    /// return to `PrefixCache`). Permanently quarantines every held frame and landing buffer in
    /// `fences`, never returns held cache pages to `PrefixCache`, and reclaims any quiescent
    /// staged vault slots for pinned snapshots.
    pub fn quarantine_pending_cleanup<V: BackingVault + ?Sized>(
        &mut self,
        vault: &mut V,
    ) -> CleanupPollReport {
        let tier = vault.tier();
        let mut report = CleanupPollReport::default();
        let items = std::mem::take(&mut self.pending_cleanup);
        for mut item in items {
            if item.tier != tier {
                self.pending_cleanup.push(item);
                continue;
            }
            let mut q_frames = item.held_frames;
            let mut unproven = BTreeSet::new();
            if let Some(tx) = item.tx.take() {
                unproven = tx
                    .legs
                    .iter()
                    .filter(|l| l.outcome.is_unproven() || l.outcome == LegOutcome::Pending)
                    .map(|l| (l.vault_id, l.slot, l.generation))
                    .collect();
                q_frames = Self::dedup_frames(&q_frames, &tx.frames);
                let _ = self
                    .fences
                    .retire_transport(tx.tx_id, false, &tx.landing_buffers);
                self.fences
                    .quarantine_permanently(&q_frames, &tx.landing_buffers);
            } else {
                self.fences.quarantine_permanently(&q_frames, &[]);
            }
            if let Some(snap_id) = item.pinned_snapshot_id {
                self.invalidate_snapshot_reclaiming_quiescent_slots(snap_id, &unproven, vault);
            }
            if let Some(conv_id) = item.conversation_id {
                if let Some(conv) = self.restoring.get_mut(&conv_id) {
                    conv.state = RestoreState::Failed {
                        quiescent: false,
                        reason: "pending cleanup batch explicitly quarantined".into(),
                    };
                }
            }
            report.quarantined += 1;
            report.newly_quarantined_frames.extend(q_frames);
        }
        report.remaining = self.pending_cleanup.len();
        report
    }

    /// Drives pending cleanup transactions without a `PrefixCache` handle.
    ///
    /// Transactions that hold `PrefixCache` pages still advance their transport state here, but
    /// remain safely parked in `pending_cleanup` until [`Self::poll_cleanup`] is called with
    /// `cache` + `family` to release their page references.
    pub fn poll_cleanup_vault_only<V: BackingVault + ?Sized>(
        &mut self,
        vault: &mut V,
    ) -> Result<CleanupPollReport, KvPagingError> {
        if self.pending_cleanup.is_empty() && self.unreleased_vault_slots.is_empty() {
            return Ok(CleanupPollReport::default());
        }
        let (mut report, _none) = self.poll_cleanup_inner(vault, false)?;
        report.remaining = self.pending_cleanup.len();
        Ok(report)
    }

    fn poll_cleanup_inner<V: BackingVault + ?Sized>(
        &mut self,
        vault: &mut V,
        can_release_cache_pages: bool,
    ) -> Result<(CleanupPollReport, Vec<PendingCleanupItem>), KvPagingError> {
        let mut report = CleanupPollReport::default();
        let mut ready_cache_items = Vec::new();
        let items = std::mem::take(&mut self.pending_cleanup);
        let mut remaining = Vec::with_capacity(items.len());
        let mut iter = items.into_iter();

        while let Some(mut item) = iter.next() {
            if item.tier != vault.tier() {
                remaining.push(item);
                continue;
            }
            if let Some(tx) = item.tx.as_mut() {
                match tx.poll(vault, &mut self.fences) {
                    Ok(_) => {}
                    Err(KvPagingError::Transport {
                        quiescent: false,
                        reason,
                    }) => {
                        let _ =
                            self.fences
                                .retire_transport(tx.tx_id, false, &tx.landing_buffers);
                        tx.state = MigrationTxState::RolledBack {
                            quarantined: true,
                            reason,
                        };
                    }
                    Err(err) => {
                        // Preserve ready items, previously kept items, current item, AND all
                        // unvisited items before returning error!
                        self.pending_cleanup.extend(ready_cache_items);
                        remaining.push(item);
                        remaining.extend(iter);
                        self.pending_cleanup.extend(remaining);
                        return Err(err);
                    }
                }
                if !tx.is_final() {
                    remaining.push(item);
                    continue;
                }
                let tx_quarantined = matches!(
                    tx.state,
                    MigrationTxState::RolledBack {
                        quarantined: true,
                        ..
                    }
                ) || tx
                    .frames
                    .iter()
                    .any(|&(f, g)| self.fences.is_quarantined(f, g))
                    || item
                        .held_frames
                        .iter()
                        .any(|&(f, g)| self.fences.is_quarantined(f, g));
                if tx_quarantined {
                    let q_frames = Self::dedup_frames(&item.held_frames, &tx.frames);
                    let unproven = Self::unproven_slots_of(tx);
                    self.fences
                        .quarantine_permanently(&q_frames, &tx.landing_buffers);
                    if let Some(snap_id) = item.pinned_snapshot_id {
                        self.invalidate_snapshot_reclaiming_quiescent_slots(
                            snap_id, &unproven, vault,
                        );
                    }
                    if let Some(conv_id) = item.conversation_id {
                        if let Some(conv) = self.restoring.get_mut(&conv_id) {
                            conv.state = RestoreState::Failed {
                                quiescent: false,
                                reason: "cancelled/cleaned migration hit unproven DMA drain".into(),
                            };
                        }
                    }
                    report.quarantined += 1;
                    report.newly_quarantined_frames.extend(q_frames);
                    // NEVER release `item.held_cache_pages` to `PrefixCache`!
                    continue;
                }
                // Transaction finalized cleanly and retired its own transport pins.
                item.tx = None;
            }

            // `item.tx` is None: check if any held frame was quarantined externally.
            if item
                .held_frames
                .iter()
                .any(|&(f, g)| self.fences.is_quarantined(f, g))
            {
                let q_frames = item.held_frames.clone();
                self.fences.quarantine_permanently(&q_frames, &[]);
                if let Some(snap_id) = item.pinned_snapshot_id {
                    self.invalidate_snapshot_reclaiming_quiescent_slots(
                        snap_id,
                        &BTreeSet::new(),
                        vault,
                    );
                }
                if let Some(conv_id) = item.conversation_id {
                    if let Some(conv) = self.restoring.get_mut(&conv_id) {
                        conv.state = RestoreState::Failed {
                            quiescent: false,
                            reason: "held restore frame permanently quarantined".into(),
                        };
                    }
                }
                report.quarantined += 1;
                report.newly_quarantined_frames.extend(q_frames);
                continue;
            }

            // Gate release strictly on `fences.all_recyclable` (`gpu_pins == 0 && transport_pins
            // == 0 && !quarantined`) for EVERY held frame.
            if !self.fences.all_recyclable(&item.held_frames) {
                remaining.push(item);
                continue;
            }

            if !item.held_cache_pages.is_empty() {
                if !can_release_cache_pages {
                    // Keep parked until caller supplies `&mut PrefixCache` via `poll_cleanup`.
                    remaining.push(item);
                    continue;
                }
                // Transport is quiescent (`item.tx` is `None`); if marked for snapshot
                // invalidation on drain, reclaim its quiescent vault slots now before handing the
                // batch to `poll_cleanup` for `PrefixCache::release_dma_pages`.
                if item.invalidate_snapshot_on_drain {
                    if let Some(snap_id) = item.pinned_snapshot_id.take() {
                        self.invalidate_snapshot_reclaiming_quiescent_slots(
                            snap_id,
                            &BTreeSet::new(),
                            vault,
                        );
                    }
                    item.invalidate_snapshot_on_drain = false;
                }
                ready_cache_items.push(item);
                continue;
            }

            if let Some(snap_id) = item.pinned_snapshot_id {
                if item.invalidate_snapshot_on_drain {
                    self.invalidate_snapshot_reclaiming_quiescent_slots(
                        snap_id,
                        &BTreeSet::new(),
                        vault,
                    );
                } else {
                    self.unpin_vaulted_snapshot(snap_id);
                }
            }
            if let Some(conv_id) = item.conversation_id {
                self.restoring.remove(&conv_id);
            }
            report.drained_clean += 1;
        }

        self.pending_cleanup.extend(remaining);

        // Retry detached unreleased vault slots on this tier (skipping slots owned by an actively
        // `Restoring` conversation, which retries them explicitly during completion).
        if !self.unreleased_vault_slots.is_empty() {
            let tier = vault.tier();
            let slots = std::mem::take(&mut self.unreleased_vault_slots);
            for entry in slots {
                let owned_by_active_restore = entry.conversation_id.is_some_and(|cid| {
                    self.restoring
                        .get(&cid)
                        .is_some_and(|c| c.state == RestoreState::Restoring)
                });
                if entry.tier != tier || owned_by_active_restore {
                    self.unreleased_vault_slots.push(entry);
                    continue;
                }
                if vault
                    .release_slot(entry.vault_id, entry.slot, entry.generation)
                    .is_err()
                {
                    self.unreleased_vault_slots.push(entry);
                }
            }
        }

        Ok((report, ready_cache_items))
    }

    /// Shared card pages are never transport destinations. Drop our references independently
    /// of suffix transport fences, including on a pending or unproven cancellation. A sibling
    /// reader holds its own reference. A quarantined page must never return to the free list.
    pub(crate) fn release_restore_prefix<E, M, F>(
        &mut self, cache: &mut PrefixCache<E, M>, family: &F, prefix: &[u32], tier: BackingTier,
    ) -> Result<(), KvPagingError>
    where
        E: CopyEngine,
        M: Clone + Default,
        F: PrefixFamily<M>,
    {
        let pages = prefix.iter().copied().filter(|&p| {
            !self.fences.is_quarantined(p, u64::from(cache.pool().generation(p)))
        }).collect();
        self.release_or_park_cache_pages(cache, family, pages, Vec::new(), tier)
    }

    /// Releases `pages` back to `cache` via `release_dma_pages`, or — if `PrefixCache::release`
    /// fails a dirty `family.drain()` before decrementing pool refs — parks ownership of `pages`
    /// and `held_frames` in `self.pending_cleanup` for later retry (`poll_cleanup`) or explicit
    /// quarantine (`quarantine_pending_cleanup`).
    fn release_or_park_cache_pages<E, M, F>(
        &mut self,
        cache: &mut PrefixCache<E, M>,
        family: &F,
        pages: Vec<u32>,
        held_frames: Vec<(u32, u64)>,
        tier: BackingTier,
    ) -> Result<(), KvPagingError>
    where
        E: CopyEngine,
        M: Clone + Default,
        F: PrefixFamily<M>,
    {
        if pages.is_empty() {
            return Ok(());
        }
        match cache.release_dma_pages(family, &pages) {
            Ok(()) => Ok(()),
            Err(err) => {
                self.pending_cleanup.push(PendingCleanupItem {
                    tx: None,
                    held_cache_pages: pages,
                    held_frames,
                    pinned_snapshot_id: None,
                    invalidate_snapshot_on_drain: false,
                    conversation_id: None,
                    tier,
                });
                Err(KvPagingError::Prefix(err.to_string()))
            }
        }
    }

    /// Cancels an in-progress incremental [`ActiveEviction`] (if any), validating that `vault`
    /// matches `active.tier` UP FRONT before mutating state or touching any slot, releasing
    /// already-sealed units from `vault`, and draining or queueing any in-flight `MigrationTx`
    /// (along with its retained DMA `held_cache_pages`) in `pending_cleanup`.
    pub fn cancel_active_eviction<V: BackingVault + ?Sized>(
        &mut self,
        vault: &mut V,
        max_poll_rounds: usize,
    ) -> Result<CancelOutcome, KvPagingError> {
        if let Some(active) = &self.active_eviction {
            if vault.tier() != active.tier {
                return Err(KvPagingError::InvalidConfig(format!(
                    "cancel_active_eviction vault tier {:?} does not match active eviction tier {:?}",
                    vault.tier(),
                    active.tier
                )));
            }
        }
        let Some(active) = self.active_eviction.take() else {
            return Ok(CancelOutcome::DrainedClean);
        };
        Self::release_units_from_vault(&active.moved_units, vault);
        let Some(tx) = active.inflight_tx else {
            if !active.held_cache_pages.is_empty() {
                self.pending_cleanup.push(PendingCleanupItem {
                    tx: None,
                    held_cache_pages: active.held_cache_pages,
                    held_frames: active.unit_frames,
                    pinned_snapshot_id: None,
                    invalidate_snapshot_on_drain: false,
                    conversation_id: None,
                    tier: active.tier,
                });
                return Ok(CancelOutcome::PendingCleanup {
                    remaining_txs: self.pending_cleanup.len(),
                });
            }
            return Ok(CancelOutcome::DrainedClean);
        };
        let tx_frames = tx.frames.clone();
        let (outcome, release_pages) =
            self.cancel_eviction_tx(tx, active.tier, active.held_cache_pages, vault, max_poll_rounds)?;
        if let Some(pages) = release_pages {
            if !pages.is_empty() {
                // No `&mut PrefixCache` handle here: park in `pending_cleanup` until `poll_cleanup`
                // releases the retained DMA references.
                self.pending_cleanup.push(PendingCleanupItem {
                    tx: None,
                    held_cache_pages: pages,
                    held_frames: tx_frames,
                    pinned_snapshot_id: None,
                    invalidate_snapshot_on_drain: false,
                    conversation_id: None,
                    tier: active.tier,
                });
                return Ok(CancelOutcome::PendingCleanup {
                    remaining_txs: self.pending_cleanup.len(),
                });
            }
        }
        Ok(outcome)
    }

    fn cancel_eviction_tx<V: BackingVault + ?Sized>(
        &mut self,
        mut tx: MigrationTx,
        tier: BackingTier,
        held_cache_pages: Vec<u32>,
        vault: &mut V,
        max_poll_rounds: usize,
    ) -> Result<(CancelOutcome, Option<Vec<u32>>), KvPagingError> {
        tx.cancel("eviction cancelled");
        for _ in 0..max_poll_rounds.max(1) {
            match tx.poll(vault, &mut self.fences) {
                Ok(_) => {}
                Err(KvPagingError::Transport {
                    quiescent: false,
                    reason,
                }) => {
                    let _ = self
                        .fences
                        .retire_transport(tx.tx_id, false, &tx.landing_buffers);
                    tx.state = MigrationTxState::RolledBack {
                        quarantined: true,
                        reason,
                    };
                    break;
                }
                Err(err) => {
                    let held_frames = tx.frames.clone();
                    self.pending_cleanup.push(PendingCleanupItem {
                        tx: Some(tx),
                        held_cache_pages,
                        held_frames,
                        pinned_snapshot_id: None,
                        invalidate_snapshot_on_drain: false,
                        conversation_id: None,
                        tier,
                    });
                    return Err(err);
                }
            }
            if tx.is_final() {
                break;
            }
        }
        if !tx.is_final() {
            let held_frames = tx.frames.clone();
            self.pending_cleanup.push(PendingCleanupItem {
                tx: Some(tx),
                held_cache_pages,
                held_frames,
                pinned_snapshot_id: None,
                invalidate_snapshot_on_drain: false,
                conversation_id: None,
                tier,
            });
            return Ok((
                CancelOutcome::PendingCleanup {
                    remaining_txs: self.pending_cleanup.len(),
                },
                None,
            ));
        }
        let quarantined = matches!(
            tx.state,
            MigrationTxState::RolledBack {
                quarantined: true,
                ..
            }
        ) || tx
            .frames
            .iter()
            .any(|&(f, g)| self.fences.is_quarantined(f, g));
        if quarantined {
            self.fences
                .quarantine_permanently(&tx.frames, &tx.landing_buffers);
            // Unproven DMA: permanently retain `held_cache_pages` (NEVER release to PrefixCache!).
            return Ok((CancelOutcome::Quarantined { frames: tx.frames }, None));
        }
        if !self.fences.all_recyclable(&tx.frames) {
            let held_frames = tx.frames.clone();
            self.pending_cleanup.push(PendingCleanupItem {
                tx: None,
                held_cache_pages,
                held_frames,
                pinned_snapshot_id: None,
                invalidate_snapshot_on_drain: false,
                conversation_id: None,
                tier,
            });
            return Ok((
                CancelOutcome::PendingCleanup {
                    remaining_txs: self.pending_cleanup.len(),
                },
                None,
            ));
        }
        let release_now = (!held_cache_pages.is_empty()).then_some(held_cache_pages);
        Ok((CancelOutcome::DrainedClean, release_now))
    }

    /// Eviction-time exclusive move-out using v10's exact `PrefixCache::freeing_victim_snapshot`
    /// (only private units move, even across steps), strictly bounded by
    /// `config.max_evict_units_per_step` units per call.
    ///
    /// - When card has no pressure, callers simply do not invoke eviction -> `0` copy-out!
    /// - Large multi-unit snapshots persist incremental progress on [`ActiveEviction`] across
    ///   calls and publish/evict atomically only after ALL units succeed (returning
    ///   [`EvictOutcome::InProgress`] between steps without leaking partial state).
    /// - When a component vault is full, drops the LRU unpinned vaulted snapshot first and
    ///   retries; if no vaulted snapshot can be dropped, drops the inactive card snapshot cleanly
    ///   (`EvictOutcome::DroppedCleanly`) with zero `H_swap`, zero cooldown, and zero jam.
    /// - When a store transfer does not finish within `max_poll_rounds` (e.g. async Spark RDMA or
    ///   PCIe copy), parks the in-flight `MigrationTx` and its retained DMA source page refs on
    ///   [`ActiveEviction`] and returns [`EvictOutcome::InProgress`] so subsequent ticks resume
    ///   from the exact in-flight unit without rolling back or restarting from unit 0.
    /// - If explicit cancellation (`cancel_active_eviction`) or an ownership-change rollback cannot
    ///   drain within bounded cancel polls, retains the `MigrationTx` safely in `pending_cleanup`
    ///   and reports `CancelOutcome::PendingCleanup` (never dropping the handle or falsely
    ///   reporting `quarantined: false`).
    #[allow(clippy::too_many_arguments)]
    pub fn evict_inactive_snapshot_to_vault<E, M, F, V>(
        &mut self,
        cache: &mut PrefixCache<E, M>,
        family: &F,
        vault: &mut V,
        keep: Option<EntryId>,
        leg_specs: &[StoreLegSpec],
        build_store_reqs: impl FnMut(&[u32], &[ComponentLeg]) -> Vec<VaultStoreReq>,
        max_poll_rounds: usize,
    ) -> Result<EvictOutcome, KvPagingError>
    where
        E: CopyEngine,
        M: Clone + Default,
        F: PrefixFamily<M>,
        V: VaultHandle<E, M>,
    {
        self.evict_inactive_snapshot_to_vault_in_bank(
            cache,
            family,
            vault,
            None,
            keep,
            leg_specs,
            build_store_reqs,
            max_poll_rounds,
        )
    }

    /// Variant of [`Self::evict_inactive_snapshot_to_vault`] that optionally restricts victim
    /// selection strictly to `bank` (`Some(SnapshotKind::Prompt | Turn)`), used before
    /// `PrefixCache::capture_media` so pre-capture vaulting evicts from the bank that is full.
    #[allow(clippy::too_many_arguments)]
    pub fn evict_inactive_snapshot_to_vault_in_bank<E, M, F, V>(
        &mut self,
        cache: &mut PrefixCache<E, M>,
        family: &F,
        vault: &mut V,
        bank: Option<SnapshotKind>,
        keep: Option<EntryId>,
        leg_specs: &[StoreLegSpec],
        build_store_reqs: impl FnMut(&[u32], &[ComponentLeg]) -> Vec<VaultStoreReq>,
        max_poll_rounds: usize,
    ) -> Result<EvictOutcome, KvPagingError>
    where
        E: CopyEngine,
        M: Clone + Default,
        F: PrefixFamily<M>,
        V: VaultHandle<E, M>,
    {
        self.evict_selected_snapshot_to_vault_in_bank(
            cache,
            family,
            vault,
            bank,
            keep,
            None,
            leg_specs,
            build_store_reqs,
            max_poll_rounds,
        )
    }

    /// Records a clean inactive-card drop performed outside the coordinator (e.g. last-resort
    /// staging mark slot drop or mark-vault unavailability drop in `KvTierRuntime`).
    pub fn record_card_clean_drop(&mut self) {
        self.accounting.card_clean_drops = self.accounting.card_clean_drops.saturating_add(1);
    }

    /// Variant of [`Self::evict_inactive_snapshot_to_vault_in_bank`] that optionally pins victim
    /// initialization to a pre-selected `(EntryId, Option<MarkSlot>)` chosen after `poll_cleanup`,
    /// eliminating any double-selection race between positional-mark capture and KV store
    /// (Review #5437 #7). If `selected` no longer exists, is no longer freeable, mismatches `bank`
    /// or `keep`, or its `MarkSlot` changed, rolls back cleanly BEFORE reserving/storing any unit.
    #[allow(clippy::too_many_arguments)]
    pub fn evict_selected_snapshot_to_vault_in_bank<E, M, F, V>(
        &mut self,
        cache: &mut PrefixCache<E, M>,
        family: &F,
        vault: &mut V,
        bank: Option<SnapshotKind>,
        keep: Option<EntryId>,
        selected: Option<(EntryId, Option<MarkSlot>)>,
        leg_specs: &[StoreLegSpec],
        mut build_store_reqs: impl FnMut(&[u32], &[ComponentLeg]) -> Vec<VaultStoreReq>,
        max_poll_rounds: usize,
    ) -> Result<EvictOutcome, KvPagingError>
    where
        E: CopyEngine,
        M: Clone + Default,
        F: PrefixFamily<M>,
        V: VaultHandle<E, M>,
    {
        if !self.is_enabled() {
            return Ok(EvictOutcome::Disabled);
        }
        // Validate `vault.tier()` matches any in-progress `ActiveEviction` UP FRONT before
        // taking state, advancing cleanup, or touching/releasing any vault slot!
        let vault_tier = vault.with_vault(cache, |v| Ok(v.tier()))?;
        if let Some(active) = &self.active_eviction {
            if vault_tier != active.tier {
                return Err(KvPagingError::InvalidConfig(format!(
                    "eviction vault tier {:?} does not match active eviction tier {:?}",
                    vault_tier, active.tier
                )));
            }
        }

        // Automatically advance any pending cleanup on this tier on each step.
        let _ = self.poll_cleanup(cache, family, vault)?;

        let page_rows = cache.layout().page_rows;
        let native_rows = usize::from(self.config.native_unit_rows);
        let pages_per_unit = Self::pages_per_unit(self.config.native_unit_rows, page_rows)?;

        // Initialize incremental `ActiveEviction` if none is currently in progress.
        if self.active_eviction.is_none() {
            let has_marks = cache.layout().mark_bytes > 0;
            let (victim, expected_mark_slot) = if let Some((entry_id, expected_slot)) = selected {
                if Some(entry_id) == keep {
                    return Ok(EvictOutcome::RolledBack {
                        kind: EvictRollbackKind::CardRace,
                        outcome: CancelOutcome::DrainedClean,
                        reason: "selected eviction victim matches protected keep entry".into(),
                    });
                }
                let Some(victim) = cache.evictable_snapshot_by_id(entry_id) else {
                    return Ok(EvictOutcome::RolledBack {
                        kind: EvictRollbackKind::CardRace,
                        outcome: CancelOutcome::DrainedClean,
                        reason: "selected eviction victim disappeared or is no longer freeable"
                            .into(),
                    });
                };
                if bank.is_some_and(|kind| victim.kind != kind) {
                    return Ok(EvictOutcome::RolledBack {
                        kind: EvictRollbackKind::CardRace,
                        outcome: CancelOutcome::DrainedClean,
                        reason: "selected eviction victim bank mismatch".into(),
                    });
                }
                let live_slot = cache.snapshot_entry_mark_slot(entry_id);
                if has_marks && live_slot != expected_slot {
                    return Ok(EvictOutcome::RolledBack {
                        kind: EvictRollbackKind::CardRace,
                        outcome: CancelOutcome::DrainedClean,
                        reason: "selected eviction victim mark slot changed before store started"
                            .into(),
                    });
                }
                let expected = if has_marks {
                    let Some(slot) = live_slot else {
                        cache
                            .evict_snapshot(family, victim.id)
                            .map_err(|e| KvPagingError::Prefix(e.to_string()))?;
                        self.accounting.card_clean_drops =
                            self.accounting.card_clean_drops.saturating_add(1);
                        return Ok(EvictOutcome::DroppedCleanly {
                            evicted_entry: victim.id,
                        });
                    };
                    Some(slot)
                } else {
                    None
                };
                (victim, expected)
            } else {
                let victim = match bank {
                    Some(kind) => cache.freeing_victim_snapshot_in_bank(kind, keep),
                    None => cache.freeing_victim_snapshot(keep),
                };
                let Some(victim) = victim else {
                    return Ok(EvictOutcome::NoEvictableVictim);
                };
                let expected = if has_marks {
                    let Some(slot) = cache.snapshot_entry_mark_slot(victim.id) else {
                        // Mark-bearing snapshot without a live GPU arena mark cannot be vaulted
                        // byte-identically: drop cleanly on card.
                        cache
                            .evict_snapshot(family, victim.id)
                            .map_err(|e| KvPagingError::Prefix(e.to_string()))?;
                        self.accounting.card_clean_drops =
                            self.accounting.card_clean_drops.saturating_add(1);
                        return Ok(EvictOutcome::DroppedCleanly {
                            evicted_entry: victim.id,
                        });
                    };
                    Some(slot)
                } else {
                    None
                };
                (victim, expected)
            };
            // Mark-bearing families (e.g. GLM-5.4 looped window, NemoChonk GDP, optional BMS
            // `OpenPageRows::CarriedByMark`) restore exact frontiers only: vault ALL `ceil(len /
            // native_rows)` physical pages (including any partial tail page holding partial KV
            // records / BMS headers / planar indexer keys) alongside the exact token frontier.
            // Mark-free families continue vaulting `floor(len / native_rows)` complete units.
            let complete_units = if has_marks {
                victim.tokens.len().div_ceil(native_rows)
            } else {
                victim.tokens.len() / native_rows
            };
            if complete_units == 0 {
                // Incomplete/partial tail unit: never vault; drop cleanly to free room if needed.
                cache
                    .evict_snapshot(family, victim.id)
                    .map_err(|e| KvPagingError::Prefix(e.to_string()))?;
                self.accounting.card_clean_drops =
                    self.accounting.card_clean_drops.saturating_add(1);
                return Ok(EvictOutcome::DroppedCleanly {
                    evicted_entry: victim.id,
                });
            }

            // Verify every page to be moved (excluding a shared prefix) is solely owned
            // (zero running-request refs, zero pending DMA refs, AND zero other retained inactive
            // snapshots sharing it — including any retained `Prompt` sharing a prefix with a
            // `Turn`, since Landing 1's vault matches whole vaulted snapshots only and never
            // retires a `Prompt` that the vault cannot serve!).
            let total_unit_pages = complete_units
                .checked_mul(pages_per_unit)
                .ok_or(KvPagingError::Overflow("evict_total_unit_pages"))?;
            let vaulted_tokens = if has_marks {
                victim.tokens.clone()
            } else {
                victim.tokens[..complete_units * native_rows].to_vec()
            };
            let plan = victim
                .pages
                .get(..total_unit_pages)
                .and_then(|pages| cache.vault_move_plan(&victim, pages, pages_per_unit));
            let Some(shared_prefix) = plan else {
                // Victim shares complete-unit pages with a running request, pending DMA, or another
                // retained inactive snapshot: drop only this victim's refs cleanly (zero duplicate
                // vault copies, zero dangling card frames for the surviving holder, and every
                // retained Prompt prefix remains intact on card!).
                cache
                    .evict_snapshot(family, victim.id)
                    .map_err(|e| KvPagingError::Prefix(e.to_string()))?;
                self.accounting.card_clean_drops =
                    self.accounting.card_clean_drops.saturating_add(1);
                return Ok(EvictOutcome::DroppedCleanly {
                    evicted_entry: victim.id,
                });
            };

            let unit_pages = victim.pages[..total_unit_pages].to_vec();
            let first = shared_prefix.map_or(0, |(_, count)| count);
            let unit_frames: Vec<(u32, u64)> = unit_pages[first..]
                .iter()
                .map(|&p| (p, u64::from(cache.pool().generation(p))))
                .collect();

            self.active_eviction = Some(ActiveEviction {
                entry_id: victim.id,
                kind: victim.kind,
                tier: vault_tier,
                tokens: vaulted_tokens,
                unit_pages,
                unit_frames,
                pages_per_unit,
                complete_units,
                shared_prefix,
                next_unit_idx: first / pages_per_unit,
                moved_units: Vec::with_capacity(complete_units - first / pages_per_unit),
                inflight_tx: None,
                held_cache_pages: Vec::new(),
                expected_mark_slot,
                total_vault_lru_dropped: 0,
            });
        }

        let mut active = self.active_eviction.take().expect("active eviction set");
        let budget = self.config.max_evict_units_per_step.max(1);

        // O(budget) per-step re-verification of sole ownership (accounting for any DMA refs held
        // by a parked `active.inflight_tx`), unchanged page generations, and intact mark slot
        // before continuing an incremental eviction across steps! Checking the first private unit catches
        // any prefix fork from `active.entry_id` immediately without O(N^2) per-step full-entry
        // rescans; a single full O(N) check runs once at final ownership flip below.
        let step_start_idx = active.next_unit_idx.saturating_mul(active.pages_per_unit);
        let step_end_idx = active
            .next_unit_idx
            .saturating_add(budget)
            .min(active.complete_units)
            .saturating_mul(active.pages_per_unit);
        let first = active.shared_prefix.map_or(0, |(_, n)| n);
        let root_end_idx = first + active.pages_per_unit;
        let checked_indices =
            (first..root_end_idx).chain(step_start_idx.max(root_end_idx)..step_end_idx);
        let still_sole_owned = Some(active.entry_id) != keep
            && active.shared_prefix.is_none_or(|(id, count)| cache.has_vault_prefix(id, count))
            && cache.is_sole_entry_owner_at(
                active.entry_id,
                &active.unit_pages,
                checked_indices.clone(),
                &active.held_cache_pages,
            )
            && active
                .expected_mark_slot
                .is_none_or(|slot| cache.snapshot_entry_mark_slot(active.entry_id) == Some(slot))
            && checked_indices.into_iter().all(|idx| {
                active.unit_frames.get(idx - first).is_some_and(|&(p, g)| {
                    u64::from(cache.pool().generation(p)) == g
                })
            });
        if !still_sole_owned {
            let (outcome, release_now) = vault.with_vault(cache, |v| {
                Self::release_units_from_vault(&active.moved_units, v);
                if let Some(tx) = active.inflight_tx.take() {
                    self.cancel_eviction_tx(
                        tx,
                        active.tier,
                        active.held_cache_pages,
                        v,
                        max_poll_rounds,
                    )
                } else {
                    Ok((
                        CancelOutcome::DrainedClean,
                        (!active.held_cache_pages.is_empty()).then_some(active.held_cache_pages),
                    ))
                }
            })?;
            if let Some(pages) = release_now {
                let held_frames: Vec<(u32, u64)> = pages
                    .iter()
                    .map(|&p| (p, u64::from(cache.pool().generation(p))))
                    .collect();
                self.release_or_park_cache_pages(cache, family, pages, held_frames, active.tier)?;
            }
            return Ok(EvictOutcome::RolledBack {
                kind: EvictRollbackKind::CardRace,
                outcome,
                reason: "eviction victim changed or acquired a new reference between steps".into(),
            });
        }

        // Vault handles borrow the cache during submission. Refresh stale anchors
        // before ranking orphans, but never rescan the vault on every poll of a
        // parked store. Only changes in retained entries can supply a new anchor.
        if !cache.retained_entry_ids().eq(self.last_retained_ids.iter().copied()) {
            self.last_retained_ids.clear();
            self.last_retained_ids.extend(cache.retained_entry_ids());
            for snapshot in self.vaulted.values_mut().filter(|s| !s.pinned_by_restore) {
                snapshot.rebind_prefix(cache);
            }
        }
        let live_entries = self.last_retained_ids.clone();
        let mut units_moved_this_step = 0usize;
        let mut lru_dropped_this_step = 0usize;

        while units_moved_this_step < budget && active.next_unit_idx < active.complete_units {
            let unit_idx = active.next_unit_idx;
            let start = unit_idx * active.pages_per_unit;
            let end = start + active.pages_per_unit;
            let unit_pages = active.unit_pages[start..end].to_vec();
            let unit_frames = active.unit_frames[start - first..end - first].to_vec();

            // Hold explicit `PrefixCache` DMA references on the source pages BEFORE submitting
            // any store DMA so ordinary cache pressure or full-vault retry/eviction can NEVER
            // recycle these source pages while store DMA is live!
            let retained_dma_pages = if active.inflight_tx.is_some() {
                std::mem::take(&mut active.held_cache_pages)
            } else {
                if let Err(err) = cache.retain_pages_for_dma(&unit_pages) {
                    let _ = vault.with_vault(cache, |v| {
                        Self::release_units_from_vault(&active.moved_units, v);
                        Ok(())
                    });
                    return Err(KvPagingError::Prefix(err.to_string()));
                }
                unit_pages.clone()
            };

            let step_res = vault.with_vault(cache, |v| -> Result<UnitEvictResult, KvPagingError> {
                let mut lru_dropped = 0usize;
                let mut tx = if let Some(tx) = active.inflight_tx.take() {
                    tx
                } else {
                    // Step 1 with full-card + full-vault no-jam rule: reserve ALL component legs.
                    let mut tx = loop {
                        let tx_id = match self.alloc_tx_id() {
                            Ok(id) => id,
                            Err(err) => {
                                Self::release_units_from_vault(&active.moved_units, v);
                                return Ok(UnitEvictResult::ErrorWithRelease {
                                    err,
                                    release_dma_pages: Some(retained_dma_pages),
                                });
                            }
                        };
                        match MigrationTx::reserve_store(
                            tx_id,
                            self.config.native_unit_rows,
                            self.config.native_unit_rows,
                            unit_frames.clone(),
                            leg_specs,
                            Vec::new(),
                            v,
                            &mut self.fences,
                        ) {
                            Ok(tx) => break tx,
                            Err(KvPagingError::VaultFull { .. }) => {
                                let orphan = |s: &VaultedSnapshot| s.binding()
                                    .is_some_and(|(owner, _)| live_entries.binary_search(&owner).is_err());
                                let dropped = self.drop_lru_vault_snapshot_matching(v, orphan)
                                    .and_then(|id| match id {
                                        Some(_) => Ok(id),
                                        None => self.drop_lru_vault_snapshot(v),
                                    });
                                match dropped {
                                    Ok(Some(_)) => {
                                        lru_dropped += 1;
                                        continue;
                                    }
                                    Ok(None) => {
                                        // No droppable vault snapshot exists: release any earlier
                                        // units moved for this snapshot and drop card snapshot
                                        // cleanly.
                                        Self::release_units_from_vault(&active.moved_units, v);
                                        return Ok(UnitEvictResult::DropCleanly {
                                            release_dma_pages: retained_dma_pages,
                                        });
                                    }
                                    Err(err) => {
                                        Self::release_units_from_vault(&active.moved_units, v);
                                        return Ok(UnitEvictResult::ErrorWithRelease {
                                            err,
                                            release_dma_pages: Some(retained_dma_pages),
                                        });
                                    }
                                }
                            }
                            Err(err) => {
                                Self::release_units_from_vault(&active.moved_units, v);
                                return Ok(UnitEvictResult::ErrorWithRelease {
                                    err,
                                    release_dma_pages: Some(retained_dma_pages),
                                });
                            }
                        }
                    };

                    // Step 2: Submit typed per-vault tickets with ALL pages of this native unit.
                    let reqs = build_store_reqs(&unit_pages, &tx.legs);
                    if let Err(err) = tx.submit_store(&reqs, v) {
                        Self::release_units_from_vault(&active.moved_units, v);
                        let (_out, rel) = self.cancel_eviction_tx(
                            tx,
                            active.tier,
                            retained_dma_pages,
                            v,
                            max_poll_rounds,
                        )?;
                        return Ok(UnitEvictResult::ErrorWithRelease {
                            err,
                            release_dma_pages: rel,
                        });
                    }
                    self.accounting.vault_writes_submitted =
                        self.accounting.vault_writes_submitted.saturating_add(1);
                    tx
                };

                // Step 3-5: Drive & poll until Committed or RolledBack (bounded rounds).
                for _ in 0..max_poll_rounds.max(1) {
                    match tx.poll(v, &mut self.fences) {
                        Ok(_) => {}
                        Err(KvPagingError::Transport {
                            quiescent: false,
                            reason,
                        }) => {
                            let _ = self
                                .fences
                                .retire_transport(tx.tx_id, false, &tx.landing_buffers);
                            self.fences
                                .quarantine_permanently(&tx.frames, &tx.landing_buffers);
                            Self::release_units_from_vault(&active.moved_units, v);
                            return Ok(UnitEvictResult::RolledBack {
                                outcome: CancelOutcome::Quarantined { frames: tx.frames },
                                reason,
                                release_dma_pages: None,
                            });
                        }
                        Err(err) => {
                            Self::release_units_from_vault(&active.moved_units, v);
                            let (_out, rel) = self.cancel_eviction_tx(
                                tx,
                                active.tier,
                                retained_dma_pages,
                                v,
                                max_poll_rounds,
                            )?;
                            return Ok(UnitEvictResult::ErrorWithRelease {
                                err,
                                release_dma_pages: rel,
                            });
                        }
                    }
                    if tx.is_final() {
                        break;
                    }
                }

                match tx.state {
                    MigrationTxState::Committed => {
                        let bindings = tx
                            .legs
                            .iter()
                            .map(|l| VaultSlotBinding {
                                vault_id: l.vault_id,
                                owner_rank: l.owner_rank,
                                format_tag: l.format_tag,
                                slot: l.slot,
                                generation: l.generation,
                                subpage_rows: l.subpage_rows,
                            })
                            .collect();
                        Ok(UnitEvictResult::Committed {
                            unit: VaultedUnit {
                                logical_unit_idx: unit_idx,
                                native_unit_rows: self.config.native_unit_rows,
                                tier: v.tier(),
                                legs: bindings,
                            },
                            lru_dropped,
                            release_dma_pages: retained_dma_pages,
                        })
                    }
                    MigrationTxState::RolledBack {
                        quarantined,
                        reason,
                    } => {
                        Self::release_units_from_vault(&active.moved_units, v);
                        if quarantined {
                            self.fences
                                .quarantine_permanently(&tx.frames, &tx.landing_buffers);
                            // Unproven DMA: permanently retain `retained_dma_pages`!
                            Ok(UnitEvictResult::RolledBack {
                                outcome: CancelOutcome::Quarantined { frames: tx.frames },
                                reason,
                                release_dma_pages: None,
                            })
                        } else if self.fences.all_recyclable(&tx.frames) {
                            Ok(UnitEvictResult::RolledBack {
                                outcome: CancelOutcome::DrainedClean,
                                reason,
                                release_dma_pages: Some(retained_dma_pages),
                            })
                        } else {
                            self.pending_cleanup.push(PendingCleanupItem {
                                tx: None,
                                held_cache_pages: retained_dma_pages,
                                held_frames: tx.frames,
                                pinned_snapshot_id: None,
                                invalidate_snapshot_on_drain: false,
                                conversation_id: None,
                                tier: active.tier,
                            });
                            Ok(UnitEvictResult::RolledBack {
                                outcome: CancelOutcome::PendingCleanup {
                                    remaining_txs: self.pending_cleanup.len(),
                                },
                                reason,
                                release_dma_pages: None,
                            })
                        }
                    }
                    _ => {
                        // Still in-flight after the per-step poll budget: park `tx` AND its
                        // retained DMA source pages on `ActiveEviction` just like restores do,
                        // returning `InProgress` so the next scheduler tick resumes without
                        // cancelling or restarting from unit 0 (`#53219` `[IMPORTANT] #1`).
                        Ok(UnitEvictResult::InFlight {
                            tx,
                            lru_dropped,
                            held_dma_pages: retained_dma_pages,
                        })
                    }
                }
            })?;

            match step_res {
                UnitEvictResult::Committed {
                    unit,
                    lru_dropped,
                    release_dma_pages,
                } => {
                    if let Err(err) = self.release_or_park_cache_pages(
                        cache,
                        family,
                        release_dma_pages,
                        unit_frames,
                        active.tier,
                    ) {
                        // `PrefixCache::release` failed a dirty `family.drain()` BEFORE
                        // decrementing pool refs! Reclaim ALL quiescent staged vault slots (both
                        // prior committed units AND the current committed unit); `release_dma_pages`
                        // is already parked safely in `self.pending_cleanup` for retry/quarantine.
                        active.moved_units.push(unit);
                        let _ = vault.with_vault(cache, |v| {
                            Self::release_units_from_vault(&active.moved_units, v);
                            Ok(())
                        });
                        return Err(err);
                    }
                    active.moved_units.push(unit);
                    active.next_unit_idx += 1;
                    active.total_vault_lru_dropped += lru_dropped;
                    lru_dropped_this_step += lru_dropped;
                    units_moved_this_step += 1;
                }
                UnitEvictResult::InFlight {
                    tx,
                    lru_dropped,
                    held_dma_pages,
                } => {
                    active.inflight_tx = Some(tx);
                    active.held_cache_pages = held_dma_pages;
                    active.total_vault_lru_dropped += lru_dropped;
                    lru_dropped_this_step += lru_dropped;
                    break;
                }
                UnitEvictResult::DropCleanly { release_dma_pages } => {
                    self.release_or_park_cache_pages(
                        cache,
                        family,
                        release_dma_pages,
                        unit_frames,
                        active.tier,
                    )?;
                    cache
                        .evict_snapshot(family, active.entry_id)
                        .map_err(|e| KvPagingError::Prefix(e.to_string()))?;
                    self.accounting.card_clean_drops =
                        self.accounting.card_clean_drops.saturating_add(1);
                    return Ok(EvictOutcome::DroppedCleanly {
                        evicted_entry: active.entry_id,
                    });
                }
                UnitEvictResult::RolledBack {
                    outcome,
                    reason,
                    release_dma_pages,
                } => {
                    if let Some(pages) = release_dma_pages {
                        self.release_or_park_cache_pages(
                            cache,
                            family,
                            pages,
                            unit_frames,
                            active.tier,
                        )?;
                    }
                    // Review #5381 B2: on non-quiescent store quarantine, unlink any retained
                    // snapshot referencing the quarantined frames so no future device prefix hit
                    // can share quarantined pages into an active request (the retained DMA ref
                    // still prevents those quarantined frames from returning to `pool.free`).
                    if let CancelOutcome::Quarantined { ref frames } = outcome {
                        let bad_pages: Vec<u32> = frames.iter().map(|&(p, _)| p).collect();
                        cache.unlink_snapshots_referencing_pages(family, &bad_pages);
                    }
                    return Ok(EvictOutcome::RolledBack {
                        kind: EvictRollbackKind::StoreFailure,
                        outcome,
                        reason,
                    });
                }
                UnitEvictResult::ErrorWithRelease {
                    err,
                    release_dma_pages,
                } => {
                    if let Some(pages) = release_dma_pages {
                        let _ = self.release_or_park_cache_pages(
                            cache,
                            family,
                            pages,
                            unit_frames,
                            active.tier,
                        );
                    }
                    return Err(err);
                }
            }
        }

        if active.next_unit_idx < active.complete_units {
            let evicting_entry = active.entry_id;
            let units_moved_total = active.moved_units.len();
            let total_units = active.complete_units - first / active.pages_per_unit;
            self.active_eviction = Some(active);
            return Ok(EvictOutcome::InProgress {
                evicting_entry,
                units_moved_this_step,
                units_moved_total,
                total_units,
                vault_lru_dropped: lru_dropped_this_step,
            });
        }

        let shared_prefix = active.shared_prefix.and_then(|(owner, count)| cache.resident_prefix(owner, count));
        // Final full-snapshot exclusive-ownership, generation, mark-slot, and recyclability
        // verification ONCE before ownership flip (O(N) total across the whole eviction)!
        if (active.shared_prefix.is_some() && shared_prefix.is_none())
            || !cache.is_sole_entry_owner(active.entry_id, &active.unit_pages[first..])
            || !active
                .unit_frames
                .iter()
                .all(|&(p, g)| u64::from(cache.pool().generation(p)) == g)
            || !active
                .expected_mark_slot
                .is_none_or(|slot| cache.snapshot_entry_mark_slot(active.entry_id) == Some(slot))
            || !self.fences.all_recyclable(&active.unit_frames)
        {
            let _ = vault.with_vault(cache, |v| {
                Self::release_units_from_vault(&active.moved_units, v);
                Ok(())
            });
            let any_q = active
                .unit_frames
                .iter()
                .any(|&(f, g)| self.fences.is_quarantined(f, g));
            let outcome = if any_q {
                CancelOutcome::Quarantined {
                    frames: active.unit_frames,
                }
            } else {
                CancelOutcome::DrainedClean
            };
            return Ok(EvictOutcome::RolledBack {
                kind: EvictRollbackKind::CardRace,
                outcome,
                reason: "eviction frames became pinned or shared before final ownership flip"
                    .into(),
            });
        }

        // Check snapshot-id overflow BEFORE evicting from card so publication after eviction is
        // strictly infallible (reclaiming staged vault slots on overflow and never `?`-bailing
        // after `self.vaulted.insert`, which would orphan metadata/marks!).
        let Some(next_snapshot_id) = self.next_snapshot_id.checked_add(1) else {
            let _ = vault.with_vault(cache, |v| {
                Self::release_units_from_vault(&active.moved_units, v);
                Ok(())
            });
            return Err(KvPagingError::Overflow("vaulted_snapshot_id"));
        };

        // Step 4 ownership flip: evict card snapshot FIRST (can fail with `Held` when a host
        // snapshot copy did not drain!); publish vaulted binding infallibly ONLY on `Ok(true)`.
        match cache.evict_snapshot(family, active.entry_id) {
            Ok(true) => {
                let snapshot_id = self.next_snapshot_id;
                self.next_snapshot_id = next_snapshot_id;
                self.clock = self.clock.saturating_add(1);
                let units_moved = active.moved_units.len();
                let vault_lru_dropped = active.total_vault_lru_dropped;
                self.vaulted.insert(
                    snapshot_id,
                    VaultedSnapshot {
                        snapshot_id,
                        kind: active.kind,
                        last_use: self.clock,
                        tokens: active.tokens,
                        tier: active.tier,
                        shared_prefix,
                        units: active.moved_units,
                        pinned_by_restore: false,
                    },
                );
                Ok(EvictOutcome::MovedToVault {
                    snapshot_id,
                    evicted_entry: active.entry_id,
                    units_moved,
                    vault_lru_dropped,
                })
            }
            Ok(false) => {
                let _ = vault.with_vault(cache, |v| {
                    Self::release_units_from_vault(&active.moved_units, v);
                    Ok(())
                });
                Ok(EvictOutcome::RolledBack {
                    kind: EvictRollbackKind::CardRace,
                    outcome: CancelOutcome::DrainedClean,
                    reason: "eviction victim disappeared before final card eviction".into(),
                })
            }
            Err(err) => {
                let _ = vault.with_vault(cache, |v| {
                    Self::release_units_from_vault(&active.moved_units, v);
                    Ok(())
                });
                Err(KvPagingError::Prefix(err.to_string()))
            }
        }
    }

    /// Registers a pre-vaulted snapshot directly (used by multi-turn/restore orchestration &
    /// deterministic tests).
    ///
    /// Rejects duplicate `snapshot_id`s (whether currently in `vaulted`, pinned by an active
    /// restore, or still awaiting cleanup/unreleased-slot retirement) and `snapshot_id` overflows
    /// without mutating or replacing any existing binding, returning the untouched
    /// [`VaultedSnapshot`] inside [`RecordVaultedSnapshotError`] so the caller retains ownership
    /// of its allocated vault slots and can release or re-register them cleanly.
    pub fn record_vaulted_snapshot(
        &mut self,
        mut snapshot: VaultedSnapshot,
    ) -> Result<u64, RecordVaultedSnapshotError> {
        if snapshot.shared_prefix.is_some() {
            return Err(RecordVaultedSnapshotError {
                error: KvPagingError::Rejected("shared bindings require a cache eviction".into()),
                snapshot,
            });
        }
        if snapshot.snapshot_id == 0 {
            let id = match self.alloc_snapshot_id() {
                Ok(id) => id,
                Err(error) => {
                    return Err(RecordVaultedSnapshotError { error, snapshot });
                }
            };
            snapshot.snapshot_id = id;
        } else {
            if self.vaulted.contains_key(&snapshot.snapshot_id)
                || self
                    .restoring
                    .values()
                    .any(|c| c.snapshot_id == snapshot.snapshot_id)
                || self
                    .pending_cleanup
                    .iter()
                    .any(|p| p.pinned_snapshot_id == Some(snapshot.snapshot_id))
                || self
                    .unreleased_vault_slots
                    .iter()
                    .any(|u| u.snapshot_id == Some(snapshot.snapshot_id))
            {
                let id = snapshot.snapshot_id;
                return Err(RecordVaultedSnapshotError {
                    error: KvPagingError::Rejected(format!(
                        "duplicate vaulted snapshot_id {id} is already registered or awaiting cleanup"
                    )),
                    snapshot,
                });
            }
            if snapshot.snapshot_id >= self.next_snapshot_id {
                let Some(next) = snapshot.snapshot_id.checked_add(1) else {
                    return Err(RecordVaultedSnapshotError {
                        error: KvPagingError::Overflow("vaulted_snapshot_id"),
                        snapshot,
                    });
                };
                self.next_snapshot_id = next;
            }
        }
        let id = snapshot.snapshot_id;
        self.vaulted.insert(id, snapshot);
        Ok(id)
    }

    /// Resolve again at admission because the anchor can change after lookup.
    pub(super) fn resolve_snapshot<E: CopyEngine, M: Clone + Default>(
        &mut self, snapshot_id: u64, cache: &PrefixCache<E, M>,
    ) -> Option<&VaultedSnapshot> {
        let snapshot = self.vaulted.get_mut(&snapshot_id)?;
        if !snapshot.pinned_by_restore && !snapshot.rebind_prefix(cache) {
            return None;
        }
        Some(snapshot)
    }

    /// Pre-admission validation shared by `admit_returning_restore` and `restore_then_fork_step`.
    ///
    /// Rejects duplicate `conversation_id`, unknown `snapshot_id`, already-pinned `snapshot_id`,
    /// down tier, and invalid `(native_unit_rows, cache_page_rows)` geometry strictly BEFORE
    /// touching `KvReserve` or setting any pins.
    fn validate_restore_admission_preconditions(
        &self,
        conversation_id: u64,
        snapshot_id: u64,
        cache_page_rows: usize,
    ) -> Result<(BackingTier, usize, usize), KvPagingError> {
        if self.restoring.contains_key(&conversation_id)
            || self
                .pending_cleanup
                .iter()
                .any(|p| p.conversation_id == Some(conversation_id))
        {
            return Err(KvPagingError::Rejected(format!(
                "conversation {conversation_id} already has an active or unretired restore"
            )));
        }
        let snapshot = self.vaulted.get(&snapshot_id).ok_or_else(|| {
            KvPagingError::Rejected(format!("vaulted snapshot {snapshot_id} not found"))
        })?;
        if snapshot.pinned_by_restore
            || self
                .pending_cleanup
                .iter()
                .any(|p| p.pinned_snapshot_id == Some(snapshot_id))
        {
            return Err(KvPagingError::Rejected(format!(
                "vaulted snapshot {snapshot_id} is already pinned by an in-flight restore"
            )));
        }
        let tier = snapshot.tier;
        if let TierHealth::Down { quiescent, reason } = self.tier_health(tier).clone() {
            return Err(KvPagingError::TierDown {
                tier,
                quiescent,
                reason,
            });
        }
        let pages_per_unit = Self::pages_per_unit(self.config.native_unit_rows, cache_page_rows)?;
        for unit in &snapshot.units {
            if unit.native_unit_rows != self.config.native_unit_rows {
                return Err(KvPagingError::InvalidConfig(format!(
                    "vaulted snapshot {snapshot_id} unit {} native_unit_rows ({}) != coordinator native_unit_rows ({})",
                    unit.logical_unit_idx, unit.native_unit_rows, self.config.native_unit_rows
                )));
            }
        }
        Ok((tier, snapshot.units.len(), pages_per_unit))
    }

    /// **Atomic Returning-Conversation Admission (`reserve.rs`, Closes Claude `#5235` B2):**
    ///
    /// Rejects duplicate `conversation_id` and concurrent restore of an already-pinned
    /// `snapshot_id` BEFORE touching `KvReserve`. Executes ONE atomic [`KvReserve::admit`] call
    /// honoring `stalled` requests and v10's exact definition of free (`RefPagePool::free() +
    /// snapshot_only_pages().count()`, i.e. `PrefixCache::target_room()`). Validates explicit
    /// destination frame capacity (`destination_frames.len() >= vaulted_units * pages_per_unit`)
    /// before setting pins or posting any fetch.
    #[allow(clippy::too_many_arguments)]
    pub fn admit_returning_restore(
        &mut self,
        reserve: &mut KvReserve,
        room: Room,
        active_demands: &[Demand<'_>],
        lease: &Lease,
        draft: Option<DraftDemand>,
        stalled: bool,
        conversation_id: u64,
        snapshot_id: u64,
        destination_frames: Vec<(u32, u64)>,
    ) -> Result<RestoreAdmission, KvPagingError> {
        self.admit_bound_restore(
            None, reserve, room, active_demands, lease, draft, stalled, conversation_id,
            snapshot_id, destination_frames,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn admit_bound_restore(
        &mut self,
        shared_prefix: Option<(EntryId, usize)>,
        reserve: &mut KvReserve,
        room: Room,
        active_demands: &[Demand<'_>],
        lease: &Lease,
        draft: Option<DraftDemand>,
        stalled: bool,
        conversation_id: u64,
        snapshot_id: u64,
        destination_frames: Vec<(u32, u64)>,
    ) -> Result<RestoreAdmission, KvPagingError> {
        if self.vaulted.get(&snapshot_id).and_then(VaultedSnapshot::binding) != shared_prefix {
            return Err(KvPagingError::Rejected("missing retained prefix binding".into()));
        }
        let (tier, total_units, pages_per_unit) = self.validate_restore_admission_preconditions(
            conversation_id,
            snapshot_id,
            reserve.page_rows(),
        )?;

        let Some(admitted_pages) = reserve.admit(room, active_demands, lease, draft, stalled)
        else {
            return Ok(RestoreAdmission::Waiting);
        };

        let required_frames = total_units
            .checked_mul(pages_per_unit)
            .ok_or(KvPagingError::Overflow("restore_required_frames"))?;
        if destination_frames.len() < required_frames {
            return Err(KvPagingError::InvalidConfig(format!(
                "destination_frames ({}) insufficient for {total_units} vaulted unit(s) * {pages_per_unit} page(s)/unit (need at least {required_frames})",
                destination_frames.len()
            )));
        }

        let snapshot = self.vaulted.get_mut(&snapshot_id).expect("checked");
        snapshot.pinned_by_restore = true;
        self.restoring.insert(
            conversation_id,
            RestoringConversation {
                conversation_id,
                snapshot_id,
                tier,
                lease: *lease,
                admitted_pages,
                pages_per_unit,
                shared_prefix_pages: shared_prefix.map_or(0, |(_, n)| n),
                destination_frames,
                total_units,
                restored_units: 0,
                inflight_tx: None,
                state: RestoreState::Restoring,
            },
        );
        Ok(RestoreAdmission::Admitted {
            pages: admitted_pages,
        })
    }

    /// Cancels an in-flight restore without a `PrefixCache` handle (for restores admitted via
    /// [`Self::admit_returning_restore`]). Retains any unfinished `MigrationTx` safely in
    /// `pending_cleanup` until drained cleanly or quarantined; never reports `DrainedClean` on
    /// poll-budget exhaustion.
    pub fn cancel_restore_detached<V: BackingVault + ?Sized>(
        &mut self,
        conversation_id: u64,
        vault: &mut V,
        max_poll_rounds: usize,
    ) -> Result<CancelOutcome, KvPagingError> {
        self.cancel_restore_inner(conversation_id, Vec::new(), vault, max_poll_rounds)
            .map(|(outcome, _)| outcome)
    }

    /// Cancels an in-flight restore that owns `held_cache_pages` allocated from `PrefixCache`.
    ///
    /// Releases `held_cache_pages` back to `PrefixCache` ONLY if every leg reaches a quiescent
    /// terminal status AND `fences.all_recyclable(&destination_frames)` is true! Otherwise:
    /// - If legs or fences are still pending after `max_poll_rounds`: retains BOTH `MigrationTx`
    ///   and `held_cache_pages` inside `pending_cleanup` and returns
    ///   [`CancelOutcome::PendingCleanup`] (never returning pages early!).
    /// - If any leg returned `Failed { quiescent: false }`: permanently quarantines the frames in
    ///   `fences`, NEVER returns `held_cache_pages` to `PrefixCache`, invalidates the snapshot,
    ///   and returns [`CancelOutcome::Quarantined`].
    pub fn cancel_restore_with_cache<E, M, F, V>(
        &mut self,
        conversation_id: u64,
        cache: &mut PrefixCache<E, M>,
        family: &F,
        held_cache_pages: Vec<u32>,
        vault: &mut V,
        max_poll_rounds: usize,
    ) -> Result<CancelOutcome, KvPagingError>
    where
        E: CopyEngine,
        M: Clone + Default,
        F: PrefixFamily<M>,
        V: VaultHandle<E, M>,
    {
        let mut suffix = held_cache_pages;
        let mut prefix = None;
        let result = vault.with_vault(cache, |v| {
            if let Some(conv) = self.restoring.get(&conversation_id) {
                if conv.state == RestoreState::Restoring && conv.tier == v.tier()
                    && conv.shared_prefix_pages > 0
                {
                    if suffix.len() < conv.shared_prefix_pages {
                        return Err(KvPagingError::InvalidConfig("short restore placement".into()));
                    }
                    prefix = Some((suffix.drain(..conv.shared_prefix_pages).collect::<Vec<_>>(), conv.tier));
                }
            }
            self.cancel_restore_inner(conversation_id, suffix, v, max_poll_rounds)
        });
        // Even a polling error may have transferred the suffix to pending_cleanup.
        let prefix_result = match prefix {
            Some((pages, tier)) => self.release_restore_prefix(cache, family, &pages, tier),
            None => Ok(()),
        };
        let (outcome, release_item) = result?;
        if let Some(item) = release_item {
            match cache.release(family, &item.held_cache_pages) {
                Ok(()) => {
                    if let Some(snap_id) = item.pinned_snapshot_id {
                        self.unpin_vaulted_snapshot(snap_id);
                    }
                }
                Err(err) => {
                    // `PrefixCache::release` failed a dirty family drain before decrementing refs:
                    // keep ownership of the held pages & snapshot pin inside `pending_cleanup`!
                    self.pending_cleanup.push(item);
                    return Err(KvPagingError::Prefix(err.to_string()));
                }
            }
        }
        prefix_result?;
        Ok(outcome)
    }

    fn cancel_restore_inner<V: BackingVault + ?Sized>(
        &mut self,
        conversation_id: u64,
        held_cache_pages: Vec<u32>,
        vault: &mut V,
        max_poll_rounds: usize,
    ) -> Result<(CancelOutcome, Option<PendingCleanupItem>), KvPagingError> {
        if self
            .pending_cleanup
            .iter()
            .any(|p| p.conversation_id == Some(conversation_id))
        {
            return Err(KvPagingError::Rejected(format!(
                "conversation {conversation_id} is already cancelled and awaiting pending_cleanup drain"
            )));
        }
        // Validate conversation existence, state, and exact `vault.tier()` match UP FRONT BEFORE
        // taking `inflight_tx` or mutating any state or vault slots!
        {
            let Some(conv) = self.restoring.get(&conversation_id) else {
                return Err(KvPagingError::Rejected(format!(
                    "unknown restoring conversation {conversation_id}"
                )));
            };
            if conv.state != RestoreState::Restoring {
                return Err(KvPagingError::Rejected(format!(
                    "conversation {conversation_id} is not actively restoring ({:?})",
                    conv.state
                )));
            }
            if vault.tier() != conv.tier {
                return Err(KvPagingError::InvalidConfig(format!(
                    "cancel_restore vault tier {:?} does not match conversation {conversation_id} tier {:?}",
                    vault.tier(),
                    conv.tier
                )));
            }
        }

        let conv = self
            .restoring
            .get_mut(&conversation_id)
            .expect("validated above");
        let snapshot_id = conv.snapshot_id;
        let tier = conv.tier;
        let held_frames = conv.destination_frames.clone();
        let inflight_tx = conv.inflight_tx.take();

        if let Some(mut tx) = inflight_tx {
            tx.cancel("restore cancelled");
            for _ in 0..max_poll_rounds.max(1) {
                match tx.poll(vault, &mut self.fences) {
                    Ok(_) => {}
                    Err(KvPagingError::Transport {
                        quiescent: false,
                        reason,
                    }) => {
                        let _ = self
                            .fences
                            .retire_transport(tx.tx_id, false, &tx.landing_buffers);
                        tx.state = MigrationTxState::RolledBack {
                            quarantined: true,
                            reason,
                        };
                        break;
                    }
                    Err(err) => {
                        // Never drop `tx` or `held_cache_pages` on error: remove from active
                        // `restoring` so it cannot be re-stepped or double-cancelled, and park in
                        // `pending_cleanup`!
                        self.restoring.remove(&conversation_id);
                        self.pending_cleanup.push(PendingCleanupItem {
                            tx: Some(tx),
                            held_cache_pages,
                            held_frames,
                            pinned_snapshot_id: Some(snapshot_id),
                            invalidate_snapshot_on_drain: false,
                            conversation_id: Some(conversation_id),
                            tier,
                        });
                        return Err(err);
                    }
                }
                if tx.is_final() {
                    break;
                }
            }

            if !tx.is_final() {
                // Still in flight after bounded poll: remove from active `restoring` so neither
                // re-stepping nor duplicate cancel can race with in-flight DMA, and retain BOTH
                // `tx` AND `held_cache_pages` in `pending_cleanup`!
                self.restoring.remove(&conversation_id);
                self.pending_cleanup.push(PendingCleanupItem {
                    tx: Some(tx),
                    held_cache_pages,
                    held_frames,
                    pinned_snapshot_id: Some(snapshot_id),
                    invalidate_snapshot_on_drain: false,
                    conversation_id: Some(conversation_id),
                    tier,
                });
                return Ok((
                    CancelOutcome::PendingCleanup {
                        remaining_txs: self.pending_cleanup.len(),
                    },
                    None,
                ));
            }

            let tx_quarantined = matches!(
                tx.state,
                MigrationTxState::RolledBack {
                    quarantined: true,
                    ..
                }
            ) || tx
                .frames
                .iter()
                .any(|&(f, g)| self.fences.is_quarantined(f, g))
                || held_frames
                    .iter()
                    .any(|&(f, g)| self.fences.is_quarantined(f, g));
            if tx_quarantined {
                let q_frames = Self::dedup_frames(&held_frames, &tx.frames);
                let unproven = Self::unproven_slots_of(&tx);
                self.fences
                    .quarantine_permanently(&q_frames, &tx.landing_buffers);
                self.invalidate_snapshot_reclaiming_quiescent_slots(snapshot_id, &unproven, vault);
                if let Some(conv) = self.restoring.get_mut(&conversation_id) {
                    conv.state = RestoreState::Failed {
                        quiescent: false,
                        reason: "restore cancellation hit unproven DMA drain; frames quarantined"
                            .into(),
                    };
                }
                // NEVER return `held_cache_pages` to `PrefixCache`!
                return Ok((CancelOutcome::Quarantined { frames: q_frames }, None));
            }
        }

        // No in-flight tx remains (either none existed or it retired cleanly). Check fences!
        if held_frames
            .iter()
            .any(|&(f, g)| self.fences.is_quarantined(f, g))
        {
            self.fences.quarantine_permanently(&held_frames, &[]);
            self.invalidate_snapshot_reclaiming_quiescent_slots(
                snapshot_id,
                &BTreeSet::new(),
                vault,
            );
            if let Some(conv) = self.restoring.get_mut(&conversation_id) {
                conv.state = RestoreState::Failed {
                    quiescent: false,
                    reason: "restore destination frame permanently quarantined".into(),
                };
            }
            return Ok((CancelOutcome::Quarantined { frames: held_frames }, None));
        }

        if !self.fences.all_recyclable(&held_frames) {
            self.restoring.remove(&conversation_id);
            self.pending_cleanup.push(PendingCleanupItem {
                tx: None,
                held_cache_pages,
                held_frames,
                pinned_snapshot_id: Some(snapshot_id),
                invalidate_snapshot_on_drain: false,
                conversation_id: Some(conversation_id),
                tier,
            });
            return Ok((
                CancelOutcome::PendingCleanup {
                    remaining_txs: self.pending_cleanup.len(),
                },
                None,
            ));
        }

        // Fully drained AND every frame recyclable: remove from active `restoring`. If there are
        // held `PrefixCache` pages, defer unpinning `snapshot_id` until `cache.release` succeeds
        // (and park the item in `pending_cleanup` if a dirty family drain fails).
        self.restoring.remove(&conversation_id);
        if held_cache_pages.is_empty() {
            self.unpin_vaulted_snapshot(snapshot_id);
            return Ok((CancelOutcome::DrainedClean, None));
        }
        Ok((
            CancelOutcome::DrainedClean,
            Some(PendingCleanupItem {
                tx: None,
                held_cache_pages,
                held_frames,
                pinned_snapshot_id: Some(snapshot_id),
                invalidate_snapshot_on_drain: false,
                conversation_id: None,
                tier,
            }),
        ))
    }

    /// Advances non-blocking returning-conversation restores by at most
    /// `config.max_restore_units_per_step` units per call while active card requests keep stepping
    /// uninterrupted.
    ///
    /// - Uses explicit geometry (`pages_per_unit = native_unit_rows / cache_page_rows`) so unit
    ///   `u` maps strictly to `destination_frames[u * pages_per_unit .. (u + 1) * pages_per_unit]`
    ///   without shifting even when extra frontier/output pages are allocated.
    /// - Holds off releasing vault slots until ALL units of the snapshot reach
    ///   `CompleteGpuVisible`, then deletes ALL vault slots atomically before returning
    ///   [`RestoreState::Ready`] (preserving strictly 1 copy total at rest!).
    /// - On partial or full failure: invalidates the snapshot and cleanly reclaims all
    ///   still-valid quiescent vault slots so a subsequent restore can NEVER read freed/reused
    ///   vault slots.
    pub fn step_restore_nonblocking<V: BackingVault + ?Sized>(
        &mut self,
        conversation_id: u64,
        vault: &mut V,
        mut build_fetch_reqs: impl FnMut(usize, &[(u32, u64)], &[ComponentLeg]) -> Vec<VaultFetchReq>,
    ) -> Result<RestoreState, KvPagingError> {
        if self
            .pending_cleanup
            .iter()
            .any(|p| p.conversation_id == Some(conversation_id))
        {
            return Err(KvPagingError::Rejected(format!(
                "conversation {conversation_id} is parked in pending_cleanup and cannot be stepped"
            )));
        }
        // Validate conversation existence and exact `vault.tier()` match UP FRONT BEFORE running
        // cleanup, taking `inflight_tx`, or touching/releasing any vault slots!
        let (conv_tier, snapshot_id, is_restoring) = {
            let Some(conv) = self.restoring.get(&conversation_id) else {
                return Err(KvPagingError::Rejected(format!(
                    "unknown restoring conversation {conversation_id}"
                )));
            };
            (
                conv.tier,
                conv.snapshot_id,
                conv.state == RestoreState::Restoring,
            )
        };
        if vault.tier() != conv_tier {
            return Err(KvPagingError::InvalidConfig(format!(
                "step_restore vault tier {:?} does not match conversation {conversation_id} tier {:?}",
                vault.tier(),
                conv_tier
            )));
        }
        if let Some(snap) = self.vaulted.get(&snapshot_id) {
            if snap.tier != vault.tier() {
                return Err(KvPagingError::InvalidConfig(format!(
                    "step_restore vault tier {:?} does not match snapshot {snapshot_id} tier {:?}",
                    vault.tier(),
                    snap.tier
                )));
            }
        }
        if !is_restoring {
            return Ok(self.restoring[&conversation_id].state.clone());
        }

        let _ = self.poll_cleanup_vault_only(vault)?;
        let budget = self.config.max_restore_units_per_step.max(1);
        let mut units_progressed = 0usize;

        while units_progressed < budget {
            let mut active_tx = self
                .restoring
                .get_mut(&conversation_id)
                .expect("checked")
                .inflight_tx
                .take();

            if active_tx.is_none() {
                let (next_unit_idx, total_units, pages_per_unit, dest_frames) = {
                    let conv = &self.restoring[&conversation_id];
                    (
                        conv.restored_units,
                        conv.total_units,
                        conv.pages_per_unit,
                        conv.destination_frames.clone(),
                    )
                };
                if next_unit_idx >= total_units {
                    self.complete_restore_and_release_vault_slots(
                        conversation_id,
                        snapshot_id,
                        vault,
                    )?;
                    return Ok(RestoreState::Ready);
                }

                let required_frames = total_units
                    .checked_mul(pages_per_unit)
                    .ok_or(KvPagingError::Overflow("restore_required_frames"))?;
                if pages_per_unit == 0 || dest_frames.len() < required_frames {
                    return Err(KvPagingError::InvalidConfig(format!(
                        "destination_frames ({}) insufficient for {total_units} vaulted unit(s) * {pages_per_unit} page(s)/unit",
                        dest_frames.len()
                    )));
                }

                let unit = self
                    .vaulted
                    .get(&snapshot_id)
                    .and_then(|s| s.units.get(next_unit_idx))
                    .cloned()
                    .ok_or_else(|| {
                        KvPagingError::Rejected(format!(
                            "missing vaulted unit {next_unit_idx} for snapshot {snapshot_id}"
                        ))
                    })?;
                let leg_specs: Vec<RestoreLegSpec> = unit
                    .legs
                    .iter()
                    .map(|b| RestoreLegSpec {
                        vault_id: b.vault_id,
                        owner_rank: b.owner_rank,
                        format_tag: b.format_tag,
                        slot: b.slot,
                        generation: b.generation,
                        subpage_rows: b.subpage_rows,
                    })
                    .collect();

                let frame_start = next_unit_idx
                    .checked_mul(pages_per_unit)
                    .ok_or(KvPagingError::Overflow("restore_frame_start"))?;
                let frame_end = frame_start
                    .checked_add(pages_per_unit)
                    .ok_or(KvPagingError::Overflow("restore_frame_end"))?;
                let unit_frames = dest_frames[frame_start..frame_end].to_vec();

                let tx_id = self.alloc_tx_id()?;
                let mut tx = MigrationTx::prepare_restore(
                    tx_id,
                    unit.native_unit_rows,
                    unit_frames.clone(),
                    &leg_specs,
                    Vec::new(),
                    vault,
                    &mut self.fences,
                )?;
                // Hold vault-slot release until ALL units of this snapshot commit so partial
                // multi-unit failures never leave freed/reused slots advertised!
                tx.set_defer_restore_vault_release(true);
                let reqs = build_fetch_reqs(unit.logical_unit_idx, &unit_frames, &tx.legs);
                if let Err(err) = tx.submit_restore(&reqs, vault) {
                    let _ = self.fences.retire_transport(tx.tx_id, true, &[]);
                    return Err(err);
                }
                active_tx = Some(tx);
            }

            let mut tx = active_tx.expect("just initialized");
            tx.poll(vault, &mut self.fences)?;

            match &tx.state {
                MigrationTxState::Committed => {
                    let conv = self.restoring.get_mut(&conversation_id).expect("checked");
                    conv.restored_units += 1;
                    units_progressed += 1;
                    if conv.restored_units >= conv.total_units {
                        self.complete_restore_and_release_vault_slots(
                            conversation_id,
                            snapshot_id,
                            vault,
                        )?;
                        return Ok(RestoreState::Ready);
                    }
                }
                MigrationTxState::RolledBack {
                    quarantined,
                    reason,
                } => {
                    let quarantined = *quarantined;
                    let err_msg = reason.clone();
                    let unproven = Self::unproven_slots_of(&tx);
                    // Invalidate snapshot and reclaim all still-valid quiescent vault slots!
                    self.invalidate_snapshot_reclaiming_quiescent_slots(
                        snapshot_id,
                        &unproven,
                        vault,
                    );
                    let dest_frames = self.restoring[&conversation_id].destination_frames.clone();
                    if quarantined {
                        let q_frames = Self::dedup_frames(&dest_frames, &tx.frames);
                        self.fences
                            .quarantine_permanently(&q_frames, &tx.landing_buffers);
                    }
                    let conv = self.restoring.get_mut(&conversation_id).expect("checked");
                    let failed = RestoreState::Failed {
                        quiescent: !quarantined,
                        reason: err_msg,
                    };
                    conv.state = failed.clone();
                    return Ok(failed);
                }
                _ => {
                    // Still in-flight across decode gaps: park `tx` on the conversation and let
                    // active requests continue stepping uninterrupted!
                    self.restoring
                        .get_mut(&conversation_id)
                        .expect("checked")
                        .inflight_tx = Some(tx);
                    return Ok(RestoreState::Restoring);
                }
            }
        }

        Ok(RestoreState::Restoring)
    }

    fn complete_restore_and_release_vault_slots<V: BackingVault + ?Sized>(
        &mut self,
        conversation_id: u64,
        snapshot_id: u64,
        vault: &mut V,
    ) -> Result<(), KvPagingError> {
        let vault_tier = vault.tier();
        if let Some(snap) = self.vaulted.get(&snapshot_id) {
            if snap.tier != vault_tier {
                return Err(KvPagingError::InvalidConfig(format!(
                    "complete_restore vault tier {:?} does not match snapshot {snapshot_id} tier {:?}",
                    vault_tier,
                    snap.tier
                )));
            }
        }
        if let Some(bad) = self
            .unreleased_vault_slots
            .iter()
            .find(|u| u.conversation_id == Some(conversation_id) && u.tier != vault_tier)
        {
            return Err(KvPagingError::InvalidConfig(format!(
                "complete_restore vault tier {:?} does not match unreleased slot tier {:?}",
                vault_tier, bad.tier
            )));
        }

        let mut first_err: Option<KvPagingError> = None;
        if let Some(snap) = self.vaulted.remove(&snapshot_id) {
            // Detach the snapshot from restorable lookup so no new restore can bind it, attempt to
            // release EVERY leg across all units (never skipping later legs on an early error),
            // and retain any failed legs in `self.unreleased_vault_slots`.
            first_err = self.release_snapshot_slots_or_retain(
                &snap,
                Some(conversation_id),
                &BTreeSet::new(),
                vault,
            );
        } else if self
            .unreleased_vault_slots
            .iter()
            .any(|u| u.conversation_id == Some(conversation_id))
        {
            // Snapshot was already detached on an earlier attempt that failed releasing one or
            // more legs: retry all remaining unreleased legs for this conversation.
            let entries = std::mem::take(&mut self.unreleased_vault_slots);
            for entry in entries {
                if entry.conversation_id != Some(conversation_id) {
                    self.unreleased_vault_slots.push(entry);
                    continue;
                }
                if let Err(err) = vault.release_slot(entry.vault_id, entry.slot, entry.generation) {
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                    self.unreleased_vault_slots.push(entry);
                }
            }
        }

        // Do NOT mark `RestoreState::Ready` or report completion while unreleased slots remain!
        if self
            .unreleased_vault_slots
            .iter()
            .any(|u| u.conversation_id == Some(conversation_id))
        {
            return Err(first_err.unwrap_or_else(|| {
                KvPagingError::Rejected(format!(
                    "restore for conversation {conversation_id} still has unreleased vault slots"
                ))
            }));
        }

        let total_units = {
            let conv = self.restoring.get_mut(&conversation_id).expect("checked");
            conv.state = RestoreState::Ready;
            conv.total_units as u64
        };
        self.accounting.vault_copies_deleted_after_restore = self
            .accounting
            .vault_copies_deleted_after_restore
            .saturating_add(total_units);
        self.accounting.restores_completed = self.accounting.restores_completed.saturating_add(1);
        Ok(())
    }

    /// Restores vaulted boundary units of `snapshot_id` back into card pages (deleting vault
    /// copies once ALL units reach `CompleteGpuVisible`) BEFORE executing `PrefixCache::fork_step`
    /// (`prefix/cache.rs:1619-1645`, Closing Claude `#5231` I13).
    ///
    /// Enforces:
    /// - Duplicate `conversation_id` and already-pinned `snapshot_id` rejected before admission.
    /// - Fork frontier consistency against the restored vaulted prefix (`frontier <=
    ///   restored_prefix_tokens && end >= frontier`), preventing forks past a truncated snapshot.
    /// - Explicit geometry stride (`pages_per_unit = native_unit_rows / cache_page_rows`).
    /// - Safe failed/timed-out/cancelled restore cleanup: NEVER releases `card_pages` back to
    ///   `PrefixCache` while a fetch is still in flight or unproven — retains unfinished
    ///   transactions + `card_pages` in `pending_cleanup` until drained cleanly + recyclable, or
    ///   permanently quarantines pages on `quiescent == false`.
    #[allow(clippy::too_many_arguments)]
    pub fn restore_then_fork_step<E, M, F, V>(
        &mut self,
        cache: &mut PrefixCache<E, M>,
        family: &F,
        reserve: &mut KvReserve,
        active_demands: &[Demand<'_>],
        lease: &Lease,
        stalled: bool,
        conversation_id: u64,
        snapshot_id: u64,
        frontier: usize,
        end: usize,
        vault: &mut V,
        mut build_placement: impl FnMut(Vec<u32>) -> F::Placement,
        mut build_fetch_reqs: impl FnMut(usize, &[(u32, u64)], &[ComponentLeg]) -> Vec<VaultFetchReq>,
        max_steps: usize,
    ) -> Result<Option<Vec<u32>>, KvPagingError>
    where
        E: CopyEngine,
        M: Clone + Default,
        F: PrefixFamily<M>,
        V: VaultHandle<E, M>,
    {
        let page_rows = cache.layout().page_rows;
        if reserve.page_rows() != page_rows {
            return Err(KvPagingError::InvalidConfig(format!(
                "KvReserve page_rows ({}) != PrefixCache page_rows ({page_rows})",
                reserve.page_rows()
            )));
        }

        // Validate preconditions AND vault tier match BEFORE touching `KvReserve`, allocating
        // `PrefixCache` pages, or setting any pins.
        let (tier, snap_units, pages_per_unit) =
            self.validate_restore_admission_preconditions(conversation_id, snapshot_id, page_rows)?;
        let vault_tier = vault.with_vault(cache, |v| Ok(v.tier()))?;
        if vault_tier != tier {
            return Err(KvPagingError::InvalidConfig(format!(
                "restore_then_fork_step vault tier {:?} does not match snapshot {snapshot_id} tier {:?}",
                vault_tier, tier
            )));
        }
        let native_rows = usize::from(self.config.native_unit_rows);
        let Some(snapshot) = self.resolve_snapshot(snapshot_id, cache) else {
            return Ok(None);
        };
        let shared_prefix = snapshot.binding();
        let first = shared_prefix.map_or(0, |(_, count)| count);
        if shared_prefix.is_some_and(|(id, n)| !cache.has_vault_prefix(id, n)
            || n > cache.pool().full_pages(family.write_frontier(self.vaulted[&snapshot_id].tokens.len())))
        {
            return Ok(None);
        }
        let logical_units = snap_units.checked_add(first / pages_per_unit)
            .ok_or(KvPagingError::Overflow("fork_logical_units"))?;
        let vaulted_prefix_tokens = logical_units
            .checked_mul(native_rows)
            .ok_or(KvPagingError::Overflow("vaulted_prefix_tokens"))?;
        let snap_token_len = self.vaulted[&snapshot_id].tokens.len();
        let restored_prefix_tokens = snap_token_len.min(vaulted_prefix_tokens);
        if end < frontier {
            return Err(KvPagingError::Rejected(format!(
                "invalid fork_step range: end ({end}) < frontier ({frontier})"
            )));
        }
        if frontier > restored_prefix_tokens {
            return Err(KvPagingError::Rejected(format!(
                "fork frontier ({frontier}) exceeds restored vaulted prefix length ({restored_prefix_tokens}) for snapshot {snapshot_id} (truncated tail must be recomputed)"
            )));
        }

        let room = cache.room(family);
        if reserve
            .admit(room, active_demands, lease, None, stalled)
            .is_none()
        {
            return Ok(None);
        }

        // Allocate destination card pages in `PrefixCache` covering all vaulted units (which also
        // covers `frontier <= restored_prefix_tokens`).
        let required_pages = logical_units
            .checked_mul(pages_per_unit)
            .ok_or(KvPagingError::Overflow("fork_restore_required_pages"))?;
        let alloc_tokens = required_pages
            .checked_mul(page_rows)
            .ok_or(KvPagingError::Overflow("fork_restore_alloc_tokens"))?;
        if let Some((owner, count)) = shared_prefix {
            let need = cache.pool().need_for(count..required_pages);
            if !cache.make_room_for(family, need, Some(owner))
                .map_err(|e| KvPagingError::Prefix(e.to_string()))?
                || !cache.has_vault_prefix(owner, count)
            {
                return Ok(None);
            }
        }
        let admitted = cache
            .admit_vault_restore(family, alloc_tokens, alloc_tokens, shared_prefix, &mut build_placement)
            .map_err(|e| KvPagingError::Prefix(e.to_string()))?;
        let card_pages = family.pages(&admitted.placement).to_vec();
        if card_pages.len() < required_pages {
            let _ = cache.release(family, &card_pages);
            return Err(KvPagingError::InvalidConfig(format!(
                "allocated card_pages ({}) insufficient for {snap_units} vaulted unit(s) * {pages_per_unit} page(s)/unit",
                card_pages.len()
            )));
        }
        let dest_frames: Vec<(u32, u64)> = card_pages[first..]
            .iter()
            .map(|&p| (p, u64::from(cache.pool().generation(p))))
            .collect();

        // Mark snapshot pinned and restore all vaulted units into `card_pages`.
        let snapshot = self.vaulted.get_mut(&snapshot_id).expect("checked");
        snapshot.pinned_by_restore = true;
        self.restoring.insert(
            conversation_id,
            RestoringConversation {
                conversation_id,
                snapshot_id,
                tier,
                lease: *lease,
                admitted_pages: card_pages.len(),
                pages_per_unit,
                shared_prefix_pages: first,
                destination_frames: dest_frames.clone(),
                total_units: snap_units,
                restored_units: 0,
                inflight_tx: None,
                state: RestoreState::Restoring,
            },
        );

        let mut ready = false;
        for _ in 0..max_steps.max(1) {
            let step_res = vault.with_vault(cache, |v| {
                self.step_restore_nonblocking(conversation_id, v, &mut build_fetch_reqs)
            });
            match step_res {
                Ok(RestoreState::Ready) => {
                    ready = true;
                    break;
                }
                Ok(RestoreState::Restoring) => continue,
                Ok(RestoreState::Failed { quiescent, reason }) => {
                    // No fork will run. Separate the card-only references before parking
                    // or quarantining suffix destinations.
                    let mut card_pages = card_pages;
                    let prefix: Vec<_> = card_pages.drain(..first).collect();
                    let _ = self.release_restore_prefix(cache, family, &prefix, tier);
                    if !quiescent {
                        // Unproven DMA: only the suffix is a transport destination.
                        self.fences.quarantine_permanently(&dest_frames, &[]);
                        self.restoring.remove(&conversation_id);
                        return Err(KvPagingError::Transport {
                            quiescent: false,
                            reason,
                        });
                    }
                    // Quiescent failure: release `card_pages` ONLY if every frame passes
                    // `fences.is_recyclable`; otherwise hold in `pending_cleanup`!
                    if self.fences.all_recyclable(&dest_frames) {
                        self.restoring.remove(&conversation_id);
                        self.release_or_park_cache_pages(
                            cache,
                            family,
                            card_pages,
                            dest_frames,
                            tier,
                        )?;
                        return Err(KvPagingError::Transport {
                            quiescent: true,
                            reason,
                        });
                    }
                    self.restoring.remove(&conversation_id);
                    self.pending_cleanup.push(PendingCleanupItem {
                        tx: None,
                        held_cache_pages: card_pages,
                        held_frames: dest_frames,
                        pinned_snapshot_id: None,
                        invalidate_snapshot_on_drain: false,
                        conversation_id: Some(conversation_id),
                        tier,
                    });
                    return Err(KvPagingError::Transport {
                        quiescent: false,
                        reason: format!(
                            "{reason} (destination frames still pinned; held in pending_cleanup)"
                        ),
                    });
                }
                Err(err) => {
                    let _ = self.cancel_restore_with_cache(
                        conversation_id,
                        cache,
                        family,
                        card_pages,
                        vault,
                        1,
                    );
                    return Err(err);
                }
            }
        }

        if !ready {
            // Timed-out restore: cancel and NEVER release `card_pages` while any leg or fence is
            // still pending or unproven!
            let cancel_outcome = self.cancel_restore_with_cache(
                conversation_id,
                cache,
                family,
                card_pages,
                vault,
                1,
            )?;
            return match cancel_outcome {
                CancelOutcome::DrainedClean => Err(KvPagingError::Transport {
                    quiescent: true,
                    reason: "vault restore before fork_step did not complete within step bound; cancelled and drained cleanly".into(),
                }),
                CancelOutcome::PendingCleanup { remaining_txs } => Err(KvPagingError::Transport {
                    quiescent: false,
                    reason: format!(
                        "vault restore before fork_step did not complete within step bound; {remaining_txs} tx(s) and destination pages retained in pending_cleanup"
                    ),
                }),
                CancelOutcome::Quarantined { frames } => Err(KvPagingError::Transport {
                    quiescent: false,
                    reason: format!(
                        "vault restore before fork_step cancelled with unproven DMA; permanently quarantined {} frame(s)",
                        frames.len()
                    ),
                }),
            };
        }

        // Now every unit of the snapshot is card-resident and its vault copy is deleted: reap the
        // completed restore entry and execute v10's unmodified `PrefixCache::fork_step`.
        self.restoring.remove(&conversation_id);
        let quarantined_before = cache.stats().quarantined;
        let forked = match cache.fork_step(family, &card_pages, frontier, end) {
            Ok(forked) => forked,
            Err(err) => {
                // Classify proven-safe pre-copy/quiescent errors vs failed-drain / unproven copy
                // errors using typed `PrefixError::Drain`, `PrefixCache` quarantine count, and an
                // explicit `family.drain()` check (zero string matching!).
                let is_unproven = matches!(err, PrefixError::Drain { .. })
                    || cache.stats().quarantined > quarantined_before
                    || (!matches!(err, PrefixError::Pages(_) | PrefixError::DraftPages(_))
                        && family.drain().is_err());
                if is_unproven {
                    // Submitted reads/copies may still reference `card_pages`: permanently
                    // quarantine `dest_frames` and NEVER release `card_pages` back to PrefixCache!
                    self.fences.quarantine_permanently(&dest_frames, &[]);
                } else if self.fences.all_recyclable(&dest_frames) {
                    if cache.release(family, &card_pages).is_err() {
                        self.fences.quarantine_permanently(&dest_frames, &[]);
                    }
                } else {
                    self.pending_cleanup.push(PendingCleanupItem {
                        tx: None,
                        held_cache_pages: card_pages,
                        held_frames: dest_frames,
                        pinned_snapshot_id: None,
                        invalidate_snapshot_on_drain: false,
                        conversation_id: None,
                        tier,
                    });
                }
                return Err(KvPagingError::Prefix(err.to_string()));
            }
        };
        if self.fences.all_recyclable(&dest_frames) {
            if let Err(err) =
                self.release_or_park_cache_pages(cache, family, card_pages, dest_frames, tier)
            {
                if !forked.is_empty() {
                    let forked_frames: Vec<(u32, u64)> = forked
                        .iter()
                        .map(|&p| (p, u64::from(cache.pool().generation(p))))
                        .collect();
                    self.pending_cleanup.push(PendingCleanupItem {
                        tx: None,
                        held_cache_pages: forked,
                        held_frames: forked_frames,
                        pinned_snapshot_id: None,
                        invalidate_snapshot_on_drain: false,
                        conversation_id: None,
                        tier,
                    });
                }
                return Err(err);
            }
        } else {
            self.pending_cleanup.push(PendingCleanupItem {
                tx: None,
                held_cache_pages: card_pages,
                held_frames: dest_frames,
                pinned_snapshot_id: None,
                invalidate_snapshot_on_drain: false,
                conversation_id: None,
                tier,
            });
        }
        Ok(Some(forked))
    }

    /// Handles unrecoverable opaque Spark rank / tier failure (§5, Closes Claude B5 & I13):
    /// - Marks `tier` as `Down` on coordinator and `vault`.
    /// - Drops ALL vaulted snapshots and fails ALL restoring conversations backed by `tier`.
    /// - Retires/quarantines any in-progress eviction or `pending_cleanup` transactions on `tier`.
    /// - On `quiescent == false`: permanently quarantines all `affected_frames` and
    ///   `affected_buffers` until restart (NEVER releasing held `PrefixCache` pages!).
    /// - On `quiescent == true`: retires transport fences cleanly; card frames recycle ONLY once
    ///   `FramePinSet` GPU consumer fences also retire.
    pub fn on_tier_failure<V: BackingVault + ?Sized>(
        &mut self,
        tier: BackingTier,
        quiescent: bool,
        reason: impl Into<String>,
        vault: &mut V,
        affected_frames: &[(u32, u64)],
        affected_buffers: &[u64],
    ) -> TierFailureReport {
        let reason = reason.into();
        self.tier_health.insert(
            tier,
            TierHealth::Down {
                quiescent,
                reason: reason.clone(),
            },
        );
        if vault.tier() == tier {
            vault.mark_down(quiescent, reason.clone());
        }

        let dropped_ids: Vec<u64> = self
            .vaulted
            .iter()
            .filter(|(_, s)| s.tier == tier)
            .map(|(&id, _)| id)
            .collect();
        for id in &dropped_ids {
            self.vaulted.remove(id);
        }

        if self
            .active_eviction
            .as_ref()
            .is_some_and(|a| a.tier == tier)
        {
            if let Some(active) = self.active_eviction.take() {
                let held_frames = active
                    .inflight_tx
                    .as_ref()
                    .map(|tx| tx.frames.clone())
                    .unwrap_or_else(|| active.unit_frames.clone());
                if let Some(tx) = active.inflight_tx {
                    let _ = self.fences.retire_transport(
                        tx.tx_id,
                        quiescent,
                        if quiescent { &[] } else { &tx.landing_buffers },
                    );
                }
                if !quiescent {
                    self.fences
                        .quarantine_permanently(&active.unit_frames, &[]);
                    // Unproven DMA: drop `active.held_cache_pages` WITHOUT releasing to PrefixCache!
                } else if !active.held_cache_pages.is_empty() {
                    self.pending_cleanup.push(PendingCleanupItem {
                        tx: None,
                        held_cache_pages: active.held_cache_pages,
                        held_frames,
                        pinned_snapshot_id: None,
                        invalidate_snapshot_on_drain: false,
                        conversation_id: None,
                        tier,
                    });
                }
            }
        }

        let mut failed_conversations = Vec::new();
        for (&conv_id, conv) in &mut self.restoring {
            if conv.tier == tier && conv.state == RestoreState::Restoring {
                if let Some(tx) = conv.inflight_tx.take() {
                    let _ = self.fences.retire_transport(
                        tx.tx_id,
                        quiescent,
                        if quiescent { &[] } else { affected_buffers },
                    );
                }
                if !quiescent {
                    self.fences
                        .quarantine_permanently(&conv.destination_frames, affected_buffers);
                }
                conv.state = RestoreState::Failed {
                    quiescent,
                    reason: reason.clone(),
                };
                failed_conversations.push(conv_id);
            }
        }

        // Update any `pending_cleanup` entries on this tier.
        let pending = std::mem::take(&mut self.pending_cleanup);
        for mut item in pending {
            if item.tier != tier {
                self.pending_cleanup.push(item);
                continue;
            }
            if let Some(tx) = item.tx.take() {
                let _ = self.fences.retire_transport(
                    tx.tx_id,
                    quiescent,
                    if quiescent { &[] } else { &tx.landing_buffers },
                );
            }
            if !quiescent && !item.held_frames.is_empty() {
                self.fences
                    .quarantine_permanently(&item.held_frames, affected_buffers);
                // Permanently quarantined: drop item WITHOUT returning `held_cache_pages`!
            } else if !item.held_cache_pages.is_empty() {
                // Quiescent tier failure: keep item with `tx: None` so `poll_cleanup` releases
                // `held_cache_pages` once GPU consumer fences also retire.
                item.pinned_snapshot_id = None;
                self.pending_cleanup.push(item);
            }
        }

        // Drop unreleased vault slots belonging to the dead tier (tier is unrecoverable).
        self.unreleased_vault_slots.retain(|u| u.tier != tier);

        if !quiescent {
            self.fences
                .quarantine_permanently(affected_frames, affected_buffers);
        }

        TierFailureReport {
            tier,
            quiescent,
            dropped_vaulted_snapshots: dropped_ids.len(),
            failed_conversations,
            quarantined_frames: self.fences.quarantined_frame_count(),
            quarantined_buffers: self.fences.quarantined_buffer_count(),
        }
    }

    fn release_units_from_vault<V: BackingVault + ?Sized>(units: &[VaultedUnit], vault: &mut V) {
        for unit in units {
            for leg in &unit.legs {
                let _ = vault.release_slot(leg.vault_id, leg.slot, leg.generation);
            }
        }
    }

    fn alloc_tx_id(&mut self) -> Result<u64, KvPagingError> {
        let id = self.next_tx_id;
        self.next_tx_id = self
            .next_tx_id
            .checked_add(1)
            .ok_or(KvPagingError::Overflow("migration_tx_id"))?;
        Ok(id)
    }

    fn alloc_snapshot_id(&mut self) -> Result<u64, KvPagingError> {
        let id = self.next_snapshot_id;
        self.next_snapshot_id = self
            .next_snapshot_id
            .checked_add(1)
            .ok_or(KvPagingError::Overflow("vaulted_snapshot_id"))?;
        Ok(id)
    }
}
