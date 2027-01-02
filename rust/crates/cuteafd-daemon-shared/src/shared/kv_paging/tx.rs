//! Atomic Multi-Vault `MigrationTx` & Dual-Fence (`FramePinSet` + Transport) Lifecycle (`#1521` §3).
//!
//! Moves ONE complete native allocation unit (`64`-tok on GLM-5.4 across latent + index vaults;
//! `256`-tok on GLM-5.3-Flash across 4×64-tok latent segments + pool-keys + optional full index)
//! atomically in 5 strict steps:
//! 1. Reserve ALL component destination `(vault_id, slot, generation)` first (fail cleanly before
//!    submitting if any vault lacks room).
//! 2. Submit typed per-vault tickets (`seal_pages` / `fetch_pages`).
//! 3. Poll tickets and **retain every destructive terminal `poll_ticket` outcome** inside
//!    `leg.outcome` (never re-polling a retired ticket).
//! 4. Commit ownership flip and release source (card frames on store, vault slots on restore)
//!    strictly after ALL legs succeed AND both GPU `FramePinSet` consumer fences and transport
//!    fences retire.
//! 5. On partial submission failure, completion failure, or cancellation: keep the source valid
//!    and drain or permanently quarantine (`LegOutcome::Quarantined` when `quiescent == false`)
//!    EVERY submitted leg.

use super::vault::{BackingVault, VaultFetchReq, VaultStoreReq};
use super::{BackingTier, KvPagingError};
use crate::shared::prefix::remote_copy::{VaultStatus, VaultTicket};
use std::collections::{BTreeMap, BTreeSet};

/// Opaque identifier of a CUDA consumer event recorded on a lane's stream after its last KV use.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ConsumerEventId(pub u64);

/// Host-owned pin set attached to one launched GPU step covering every `(frame, frame_gen)` named
/// in that step's page table (§3).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FramePinSet {
    pub step_id: u64,
    pub lane: u8,
    pub frames: Vec<(u32, u64)>,
    pub consumer_event: ConsumerEventId,
}

/// Outcome of retiring transport pins for one `MigrationTx`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TransportRetireOutcome {
    /// Transport DMA quiescence was proven (`quiescent == true`).
    Released {
        /// Frames that now have zero consumer pins AND zero transport pins (safe to recycle).
        recyclable_now: Vec<(u32, u64)>,
        /// Frames whose transport pins dropped to zero but STILL have live GPU `FramePinSet`
        /// consumers (must NOT recycle until those CUDA events complete!).
        waiting_on_gpu_consumers: Vec<(u32, u64)>,
    },
    /// Transport DMA quiescence was NOT proven (`quiescent == false`): frames and landing buffers
    /// are permanently quarantined until process restart.
    Quarantined {
        frames: Vec<(u32, u64)>,
        buffers: Vec<u64>,
    },
}

/// Independent dual-fence tracker enforcing that no card frame is recycled until BOTH:
/// - Fence 1: every referencing lane's GPU `FramePinSet` CUDA consumer event has retired, AND
/// - Fence 2: every in-flight transport `MigrationTx` referencing that frame has retired cleanly
///   (`quiescent == true`), AND the frame was never permanently quarantined.
#[derive(Debug, Default)]
pub struct FrameFenceTracker {
    active_steps: BTreeMap<ConsumerEventId, FramePinSet>,
    consumer_pins: BTreeMap<(u32, u64), u32>,
    active_txs: BTreeMap<u64, Vec<(u32, u64)>>,
    transport_pins: BTreeMap<(u32, u64), u32>,
    quarantined_frames: BTreeSet<(u32, u64)>,
    quarantined_buffers: BTreeSet<u64>,
}

impl FrameFenceTracker {
    pub fn new() -> Self {
        Self::default()
    }

    pub(super) fn has_consumer(&self, event: ConsumerEventId) -> bool {
        self.active_steps.contains_key(&event)
    }

    /// Pin every frame in a launched GPU step before kernel enqueue.
    pub fn pin_step(&mut self, pin_set: FramePinSet) -> Result<(), KvPagingError> {
        if self.active_steps.contains_key(&pin_set.consumer_event) {
            return Err(KvPagingError::InvalidConfig(format!(
                "duplicate consumer event {:?}",
                pin_set.consumer_event
            )));
        }
        for &(frame, frame_gen) in &pin_set.frames {
            if self.quarantined_frames.contains(&(frame, frame_gen)) {
                return Err(KvPagingError::FrameQuarantined { frame, frame_gen });
            }
        }
        for &(frame, frame_gen) in &pin_set.frames {
            let count = self.consumer_pins.entry((frame, frame_gen)).or_insert(0);
            *count = count
                .checked_add(1)
                .ok_or(KvPagingError::Overflow("consumer_pins"))?;
        }
        self.active_steps.insert(pin_set.consumer_event, pin_set);
        Ok(())
    }

    /// Retire one completed CUDA consumer event (`cudaEventQuery == true`). Returns every frame
    /// whose consumer AND transport pin counts are now zero (and not quarantined).
    pub fn retire_consumer_event(&mut self, event: ConsumerEventId) -> Vec<(u32, u64)> {
        let Some(pin_set) = self.active_steps.remove(&event) else {
            return Vec::new();
        };
        let mut newly_recyclable = Vec::new();
        for key in pin_set.frames {
            if let Some(count) = self.consumer_pins.get_mut(&key) {
                *count = count.saturating_sub(1);
                if *count == 0 {
                    self.consumer_pins.remove(&key);
                }
            }
            if self.is_recyclable(key.0, key.1) && !newly_recyclable.contains(&key) {
                newly_recyclable.push(key);
            }
        }
        newly_recyclable
    }

    /// Pin frames for an in-flight `MigrationTx` transport lifetime.
    pub fn pin_transport(
        &mut self,
        tx_id: u64,
        frames: &[(u32, u64)],
    ) -> Result<(), KvPagingError> {
        if self.active_txs.contains_key(&tx_id) {
            return Err(KvPagingError::InvalidConfig(format!(
                "duplicate transport tx_id {tx_id}"
            )));
        }
        for &(frame, frame_gen) in frames {
            if self.quarantined_frames.contains(&(frame, frame_gen)) {
                return Err(KvPagingError::FrameQuarantined { frame, frame_gen });
            }
        }
        for &(frame, frame_gen) in frames {
            let count = self.transport_pins.entry((frame, frame_gen)).or_insert(0);
            *count = count
                .checked_add(1)
                .ok_or(KvPagingError::Overflow("transport_pins"))?;
        }
        self.active_txs.insert(tx_id, frames.to_vec());
        Ok(())
    }

    /// Retire transport pins for `tx_id`.
    ///
    /// - When `quiescent == true`: decrements transport pins; frames with active GPU consumer pins
    ///   stay non-recyclable until their `FramePinSet` events retire.
    /// - When `quiescent == false`: permanently quarantines every frame in `tx_id` AND every
    ///   landing/device buffer owner in `landing_buffers` until process restart.
    pub fn retire_transport(
        &mut self,
        tx_id: u64,
        quiescent: bool,
        landing_buffers: &[u64],
    ) -> TransportRetireOutcome {
        let frames = self.active_txs.remove(&tx_id).unwrap_or_default();
        for &key in &frames {
            if let Some(count) = self.transport_pins.get_mut(&key) {
                *count = count.saturating_sub(1);
                if *count == 0 {
                    self.transport_pins.remove(&key);
                }
            }
        }
        if !quiescent {
            for &key in &frames {
                self.quarantined_frames.insert(key);
            }
            for &buf in landing_buffers {
                self.quarantined_buffers.insert(buf);
            }
            return TransportRetireOutcome::Quarantined {
                frames,
                buffers: landing_buffers.to_vec(),
            };
        }
        let mut recyclable_now = Vec::new();
        let mut waiting_on_gpu_consumers = Vec::new();
        for key in frames {
            if self.is_recyclable(key.0, key.1) {
                if !recyclable_now.contains(&key) {
                    recyclable_now.push(key);
                }
            } else if !self.is_quarantined(key.0, key.1)
                && !waiting_on_gpu_consumers.contains(&key)
            {
                waiting_on_gpu_consumers.push(key);
            }
        }
        TransportRetireOutcome::Released {
            recyclable_now,
            waiting_on_gpu_consumers,
        }
    }

    /// Permanently quarantine frames and landing buffers directly (e.g. opaque Spark rank loss
    /// with `quiescent == false`).
    pub fn quarantine_permanently(&mut self, frames: &[(u32, u64)], buffers: &[u64]) {
        for &f in frames {
            self.quarantined_frames.insert(f);
        }
        for &b in buffers {
            self.quarantined_buffers.insert(b);
        }
    }

    pub fn consumer_pin_count(&self, frame: u32, frame_gen: u64) -> u32 {
        self.consumer_pins.get(&(frame, frame_gen)).copied().unwrap_or(0)
    }

    pub fn transport_pin_count(&self, frame: u32, frame_gen: u64) -> u32 {
        self.transport_pins.get(&(frame, frame_gen)).copied().unwrap_or(0)
    }

    pub fn is_quarantined(&self, frame: u32, frame_gen: u64) -> bool {
        self.quarantined_frames.contains(&(frame, frame_gen))
    }

    pub fn is_buffer_quarantined(&self, buffer_id: u64) -> bool {
        self.quarantined_buffers.contains(&buffer_id)
    }

    /// True iff BOTH GPU consumer pins and transport pins are zero AND the frame is NOT
    /// quarantined.
    pub fn is_recyclable(&self, frame: u32, frame_gen: u64) -> bool {
        !self.is_quarantined(frame, frame_gen)
            && self.consumer_pin_count(frame, frame_gen) == 0
            && self.transport_pin_count(frame, frame_gen) == 0
    }

    /// True iff EVERY frame in `frames` has zero GPU consumer pins, zero transport pins, AND is
    /// NOT quarantined.
    pub fn all_recyclable(&self, frames: &[(u32, u64)]) -> bool {
        frames.iter().all(|&(f, g)| self.is_recyclable(f, g))
    }

    /// True iff every frame in `frames` has zero GPU consumer pins (safe to free once all
    /// transport pins have ALSO retired cleanly — callers releasing frames must check
    /// [`Self::all_recyclable`]).
    pub fn all_consumers_retired(&self, frames: &[(u32, u64)]) -> bool {
        frames
            .iter()
            .all(|&(f, g)| self.consumer_pin_count(f, g) == 0 && !self.is_quarantined(f, g))
    }

    pub fn quarantined_frame_count(&self) -> usize {
        self.quarantined_frames.len()
    }

    pub fn quarantined_buffer_count(&self) -> usize {
        self.quarantined_buffers.len()
    }
}

/// Typed per-vault ticket handle avoiding dynamic dispatch across Spark (`#1519`) and Host DDR5.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackingTicket {
    Spark(VaultTicket),
    Host(u64),
}

/// Direction of an atomic whole-unit migration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MigrationDirection {
    /// Eviction-time exclusive store: card frames -> backing vaults.
    Store,
    /// Non-blocking returning-conversation restore: backing vaults -> card frames.
    Restore,
}

/// Retained terminal or in-flight status of one component leg inside [`MigrationTx`].
///
/// `#1519`'s `poll_ticket` is destructive (subsequent polls return `VaultStatus::Closed`), so
/// [`MigrationTx::poll`] stores every terminal status here and never re-polls a finalized leg.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LegOutcome {
    Reserved,
    Pending,
    Sealed,
    CompleteGpuVisible,
    Failed { quiescent: bool },
    Quarantined,
}

impl LegOutcome {
    pub const fn is_terminal(self) -> bool {
        matches!(
            self,
            Self::Sealed | Self::CompleteGpuVisible | Self::Failed { .. } | Self::Quarantined
        )
    }

    pub const fn is_success(self, dir: MigrationDirection) -> bool {
        match (dir, self) {
            (MigrationDirection::Store, Self::Sealed)
            | (MigrationDirection::Restore, Self::CompleteGpuVisible) => true,
            _ => false,
        }
    }

    pub const fn is_unproven(self) -> bool {
        matches!(
            self,
            Self::Failed { quiescent: false } | Self::Quarantined
        )
    }
}

/// One component slice of a complete native allocation unit inside one homogeneous vault.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ComponentLeg {
    pub tier: BackingTier,
    pub vault_id: u32,
    pub owner_rank: u16,
    pub format_tag: u64,
    pub slot: u32,
    pub generation: u64,
    pub subpage_rows: u16,
    pub ticket: Option<BackingTicket>,
    pub outcome: LegOutcome,
}

/// Lifecycle state of an atomic [`MigrationTx`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MigrationTxState {
    /// Step 1 complete: all component slots reserved; zero tickets posted.
    Reserved,
    /// Step 2 complete: all component tickets posted; polling in progress.
    Submitted,
    /// Step 3 complete for all legs (every leg succeeded), this transaction's transport pin
    /// retired cleanly, waiting strictly on remaining GPU `FramePinSet` consumer pins and/or any
    /// other concurrent transport pins until `fences.all_recyclable(&self.frames)` becomes true.
    WaitingConsumerFences,
    /// Step 4 complete: ownership flipped and source freed (1 copy total at rest).
    Committed,
    /// Partial submission failure, leg failure, or cancellation: source stays valid while all
    /// already-submitted legs drain to terminal status.
    RollingBack { reason: String },
    /// Step 5 complete: source kept valid; all submitted legs drained cleanly or quarantined.
    RolledBack {
        quarantined: bool,
        reason: String,
    },
}

/// Descriptor for one component leg to reserve during Step 1 of a `Store` migration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StoreLegSpec {
    pub vault_id: u32,
    pub owner_rank: u16,
    pub format_tag: u64,
    pub subpage_rows: u16,
}

/// Descriptor for one already-vaulted component leg during Step 1 of a `Restore` migration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RestoreLegSpec {
    pub vault_id: u32,
    pub owner_rank: u16,
    pub format_tag: u64,
    pub slot: u32,
    pub generation: u64,
    pub subpage_rows: u16,
}

/// Bounded atomic transaction moving ONE complete native allocation unit across ALL participating
/// component vaults (§3).
///
/// Uses pre-reserved `Vec`s (zero external dependencies, zero hot-path reallocations).
#[derive(Clone, Debug)]
pub struct MigrationTx {
    pub tx_id: u64,
    tier: BackingTier,
    pub direction: MigrationDirection,
    /// Native unit size in tokens (`64` on GLM-5.4, `256` on GLM-5.3-Flash).
    pub native_unit_rows: u16,
    /// Sealed token rows in this unit; MUST equal `native_unit_rows` (partial units never evict).
    pub sealed_rows: u16,
    /// Card `(frame, frame_gen)` pairs pinned across the entire unit.
    pub frames: Vec<(u32, u64)>,
    /// All participating component legs across homogeneous vaults.
    pub legs: Vec<ComponentLeg>,
    /// Landing/device buffer owner ids associated with this tx (quarantined if `!quiescent`).
    pub landing_buffers: Vec<u64>,
    pub state: MigrationTxState,
    transport_retired: bool,
    defer_restore_vault_release: bool,
}

impl MigrationTx {
    /// Backing tier this transaction was reserved/prepared against.
    pub const fn tier(&self) -> BackingTier {
        self.tier
    }

    /// Validates that `vault` AND every leg in `self.legs` match the tier recorded at reservation
    /// / preparation time BEFORE any state mutation, ticket submission, or vault slot release.
    fn validate_vault_tier<V: BackingVault + ?Sized>(
        &self,
        vault: &V,
        op: &str,
    ) -> Result<(), KvPagingError> {
        if vault.tier() != self.tier {
            return Err(KvPagingError::InvalidConfig(format!(
                "MigrationTx::{op} vault tier {:?} does not match prepared tx tier {:?}",
                vault.tier(),
                self.tier
            )));
        }
        if let Some(bad_leg) = self.legs.iter().find(|l| l.tier != self.tier) {
            return Err(KvPagingError::InvalidConfig(format!(
                "MigrationTx::{op} leg (vault_id={}, slot={}) tier {:?} does not match prepared tx tier {:?}",
                bad_leg.vault_id, bad_leg.slot, bad_leg.tier, self.tier
            )));
        }
        Ok(())
    }
    /// Validates complete native-unit coverage across ALL required component vaults BEFORE
    /// reserving any slot or posting any transfer, strictly against each vault's independent
    /// [`super::VaultComponentGeometry`] (NEVER trusting an inflated caller-supplied
    /// `subpage_rows` claim!):
    /// 1. Every individual leg covers **exactly one physical vault slot**: `subpage_rows` MUST
    ///    equal `vault.vault_geometry(vault_id).rows_per_slot` (`layout.page().records_per_page`
    ///    for full-density vaults, or the explicitly configured sub-sampled rows per slot for
    ///    components such as 4-tok pool keys).
    /// 2. Every required component vault `0..vault.vault_count()` is represented, and its
    ///    `owner_rank` set matches `geom.required_owner_ranks` (or a single consistent
    ///    `owner_rank` when `None`).
    /// 3. Each `(vault_id, owner_rank)` uses a consistent `format_tag` and supplies **exactly**
    ///    `expected_slots_per_unit = native_unit_rows / geom.rows_per_slot` physical legs.
    fn validate_complete_unit_coverage<V: BackingVault + ?Sized>(
        native_unit_rows: u16,
        legs_meta: &[(u32, u16, u64, u16)], // (vault_id, owner_rank, format_tag, subpage_rows)
        vault: &V,
    ) -> Result<(), KvPagingError> {
        let vault_count = vault.vault_count();
        if vault_count == 0 {
            return Err(KvPagingError::InvalidConfig(
                "backing vault has zero component vaults".into(),
            ));
        }
        let target_rows = u32::from(native_unit_rows);
        let mut vault_specs = Vec::with_capacity(vault_count);
        for required_vault_id in 0..(vault_count as u32) {
            let layout = vault.vault_layout(required_vault_id)?;
            let geom = vault.vault_geometry(required_vault_id)?;
            geom.validate_against(layout)?;
            let rows_per_slot = u32::from(geom.rows_per_slot);
            if target_rows == 0 || target_rows % rows_per_slot != 0 {
                return Err(KvPagingError::Rejected(format!(
                    "vault {required_vault_id} geometry rows_per_slot={rows_per_slot} does not divide native_unit_rows={native_unit_rows}"
                )));
            }
            let expected_slots = target_rows / rows_per_slot;
            vault_specs.push((layout, geom, expected_slots));
        }

        let mut owner_ranks_by_vault: Vec<BTreeSet<u16>> = vec![BTreeSet::new(); vault_count];
        let mut slot_counts: BTreeMap<(u32, u16), (u64, u32)> = BTreeMap::new();

        for &(vault_id, owner_rank, format_tag, subpage_rows) in legs_meta {
            let Some((layout, geom, _expected_slots)) = vault_specs.get(vault_id as usize) else {
                return Err(KvPagingError::UnknownVault { vault_id });
            };
            if subpage_rows != geom.rows_per_slot {
                return Err(KvPagingError::Rejected(format!(
                    "leg for vault {vault_id} claims subpage_rows={subpage_rows}, but vault geometry requires exact rows_per_slot={} (records_per_page={})",
                    geom.rows_per_slot,
                    layout.page().records_per_page
                )));
            }
            if let Some(ref req_ranks) = geom.required_owner_ranks {
                if !req_ranks.contains(&owner_rank) {
                    return Err(KvPagingError::Rejected(format!(
                        "leg for vault {vault_id} uses unexpected owner_rank={owner_rank} (required: {req_ranks:?})"
                    )));
                }
            }
            owner_ranks_by_vault[vault_id as usize].insert(owner_rank);
            let entry = slot_counts
                .entry((vault_id, owner_rank))
                .or_insert((format_tag, 0));
            if entry.0 != format_tag {
                return Err(KvPagingError::Rejected(format!(
                    "inconsistent format_tag ({} vs {}) for component (vault_id={vault_id}, owner_rank={owner_rank})",
                    entry.0, format_tag
                )));
            }
            entry.1 = entry
                .1
                .checked_add(1)
                .ok_or(KvPagingError::Overflow("native_unit_slot_count"))?;
        }

        for (idx, (_layout, geom, expected_slots)) in vault_specs.iter().enumerate() {
            let required_vault_id = idx as u32;
            let seen_ranks = &owner_ranks_by_vault[idx];
            if seen_ranks.is_empty() {
                return Err(KvPagingError::Rejected(format!(
                    "incomplete native unit: missing required component vault {required_vault_id} (expected all {vault_count} vaults)"
                )));
            }
            if let Some(ref req_ranks) = geom.required_owner_ranks {
                for &req_rank in req_ranks {
                    if !seen_ranks.contains(&req_rank) {
                        return Err(KvPagingError::Rejected(format!(
                            "incomplete native unit: vault {required_vault_id} missing required owner_rank {req_rank}"
                        )));
                    }
                }
            } else if seen_ranks.len() != 1 {
                return Err(KvPagingError::Rejected(format!(
                    "vault {required_vault_id} received multiple owner_ranks {seen_ranks:?} without explicit required_owner_ranks"
                )));
            }
            for &owner_rank in seen_ranks {
                let &(_fmt, count) = slot_counts
                    .get(&(required_vault_id, owner_rank))
                    .expect("owner rank recorded");
                if count < *expected_slots {
                    let covered_rows = count
                        .saturating_mul(u32::from(geom.rows_per_slot))
                        .min(u32::from(u16::MAX)) as u16;
                    return Err(KvPagingError::IncompleteNativeUnit {
                        sealed_rows: covered_rows,
                        native_unit_rows,
                    });
                }
                if count > *expected_slots {
                    return Err(KvPagingError::Rejected(format!(
                        "oversized native unit for (vault_id={required_vault_id}, owner_rank={owner_rank}): got {count} legs, expected exactly {expected_slots} slots of {} rows",
                        geom.rows_per_slot
                    )));
                }
            }
        }
        Ok(())
    }

    /// Controls whether a `Restore` transaction deletes its source vault slots immediately inside
    /// [`Self::poll`] upon reaching `CompleteGpuVisible` (`false`, default for standalone
    /// single-unit restores) or defers vault-slot release to the multi-unit coordinator so partial
    /// multi-unit failures never leave freed slots advertised (`true`).
    pub fn set_defer_restore_vault_release(&mut self, defer: bool) {
        self.defer_restore_vault_release = defer;
    }

    /// **Step 1 (Store):** Validates complete native unit (`sealed_rows == native_unit_rows`),
    /// validates complete coverage of all component vaults, reserves ALL component destination
    /// `(vault_id, slot, generation)` first, and pins source frames in `fences`. If ANY vault
    /// lacks room, releases all already-reserved slots in this transaction and returns
    /// `Err(KvPagingError::VaultFull)` before posting any transfer.
    pub fn reserve_store<V: BackingVault + ?Sized>(
        tx_id: u64,
        native_unit_rows: u16,
        sealed_rows: u16,
        frames: Vec<(u32, u64)>,
        leg_specs: &[StoreLegSpec],
        landing_buffers: Vec<u64>,
        vault: &mut V,
        fences: &mut FrameFenceTracker,
    ) -> Result<Self, KvPagingError> {
        if native_unit_rows == 0 || sealed_rows != native_unit_rows {
            return Err(KvPagingError::IncompleteNativeUnit {
                sealed_rows,
                native_unit_rows,
            });
        }
        if leg_specs.is_empty() || frames.is_empty() {
            return Err(KvPagingError::InvalidConfig(
                "MigrationTx requires at least one frame and one component leg".into(),
            ));
        }
        if let super::TierHealth::Down { quiescent, reason } = vault.health() {
            return Err(KvPagingError::TierDown {
                tier: vault.tier(),
                quiescent: *quiescent,
                reason: reason.clone(),
            });
        }
        // Validate that no frame is quarantined BEFORE taking any vault reservations.
        for &(frame, frame_gen) in &frames {
            if fences.is_quarantined(frame, frame_gen) {
                return Err(KvPagingError::FrameQuarantined { frame, frame_gen });
            }
        }
        // Validate COMPLETE native-unit coverage across all required component vaults BEFORE
        // reserving any slot.
        let legs_meta: Vec<(u32, u16, u64, u16)> = leg_specs
            .iter()
            .map(|s| (s.vault_id, s.owner_rank, s.format_tag, s.subpage_rows))
            .collect();
        Self::validate_complete_unit_coverage(native_unit_rows, &legs_meta, vault)?;

        let tier = vault.tier();
        let mut legs = Vec::new();
        legs.try_reserve_exact(leg_specs.len())
            .map_err(|_| KvPagingError::Overflow("migration_tx_legs_reserve"))?;

        for spec in leg_specs {
            match vault.reserve_slot(spec.vault_id) {
                Ok((slot, generation)) => {
                    legs.push(ComponentLeg {
                        tier,
                        vault_id: spec.vault_id,
                        owner_rank: spec.owner_rank,
                        format_tag: spec.format_tag,
                        slot,
                        generation,
                        subpage_rows: spec.subpage_rows,
                        ticket: None,
                        outcome: LegOutcome::Reserved,
                    });
                }
                Err(err) => {
                    Self::release_reserved_legs(&legs, vault);
                    return Err(err);
                }
            }
        }

        if let Err(err) = fences.pin_transport(tx_id, &frames) {
            Self::release_reserved_legs(&legs, vault);
            return Err(err);
        }

        Ok(Self {
            tx_id,
            tier,
            direction: MigrationDirection::Store,
            native_unit_rows,
            sealed_rows,
            frames,
            legs,
            landing_buffers,
            state: MigrationTxState::Reserved,
            transport_retired: false,
            defer_restore_vault_release: false,
        })
    }

    /// **Step 1 (Restore):** Prepares an atomic restore of ONE complete vaulted native unit into
    /// pre-admitted destination card `frames`, validating complete native-unit coverage across
    /// all component vaults and pinning `frames` in `fences`.
    pub fn prepare_restore<V: BackingVault + ?Sized>(
        tx_id: u64,
        native_unit_rows: u16,
        frames: Vec<(u32, u64)>,
        leg_specs: &[RestoreLegSpec],
        landing_buffers: Vec<u64>,
        vault: &V,
        fences: &mut FrameFenceTracker,
    ) -> Result<Self, KvPagingError> {
        if native_unit_rows == 0 || leg_specs.is_empty() || frames.is_empty() {
            return Err(KvPagingError::InvalidConfig(
                "restore MigrationTx requires positive native_unit_rows, frames, and legs".into(),
            ));
        }
        if let super::TierHealth::Down { quiescent, reason } = vault.health() {
            return Err(KvPagingError::TierDown {
                tier: vault.tier(),
                quiescent: *quiescent,
                reason: reason.clone(),
            });
        }
        let legs_meta: Vec<(u32, u16, u64, u16)> = leg_specs
            .iter()
            .map(|s| (s.vault_id, s.owner_rank, s.format_tag, s.subpage_rows))
            .collect();
        Self::validate_complete_unit_coverage(native_unit_rows, &legs_meta, vault)?;

        let mut seen_slots = BTreeSet::new();
        for spec in leg_specs {
            if !seen_slots.insert((spec.vault_id, spec.slot)) {
                return Err(KvPagingError::Rejected(format!(
                    "duplicate restore leg binding (vault_id={}, slot={})",
                    spec.vault_id, spec.slot
                )));
            }
        }

        let tier = vault.tier();
        let mut legs = Vec::new();
        legs.try_reserve_exact(leg_specs.len())
            .map_err(|_| KvPagingError::Overflow("migration_tx_restore_legs"))?;
        for spec in leg_specs {
            legs.push(ComponentLeg {
                tier,
                vault_id: spec.vault_id,
                owner_rank: spec.owner_rank,
                format_tag: spec.format_tag,
                slot: spec.slot,
                generation: spec.generation,
                subpage_rows: spec.subpage_rows,
                ticket: None,
                outcome: LegOutcome::Reserved,
            });
        }
        fences.pin_transport(tx_id, &frames)?;
        Ok(Self {
            tx_id,
            tier,
            direction: MigrationDirection::Restore,
            native_unit_rows,
            sealed_rows: native_unit_rows,
            frames,
            legs,
            landing_buffers,
            state: MigrationTxState::Reserved,
            transport_retired: false,
            defer_restore_vault_release: false,
        })
    }

    /// **Step 2 (Store):** Submits typed per-vault `seal_pages` tickets for every leg.
    ///
    /// On partial submission failure at leg `k` (e.g., late index vault rejection after latent
    /// legs succeeded): keeps the source valid, marks unsubmitted legs `k..` as
    /// `Failed { quiescent: true }` (releasing unsubmitted destination slots immediately), leaves
    /// already-submitted legs `0..k` `Pending` to be drained/quarantined via `poll`, and enters
    /// `MigrationTxState::RollingBack`.
    pub fn submit_store<V: BackingVault + ?Sized>(
        &mut self,
        reqs: &[VaultStoreReq],
        vault: &mut V,
    ) -> Result<(), KvPagingError> {
        self.validate_vault_tier(vault, "submit_store")?;
        if self.direction != MigrationDirection::Store
            || self.state != MigrationTxState::Reserved
        {
            return Err(KvPagingError::InvalidConfig(
                "submit_store requires a Reserved Store MigrationTx".into(),
            ));
        }
        if reqs.len() != self.legs.len() {
            return Err(KvPagingError::InvalidConfig(format!(
                "submit_store req count {} != leg count {}",
                reqs.len(),
                self.legs.len()
            )));
        }

        for (idx, req) in reqs.iter().enumerate() {
            let leg = &mut self.legs[idx];
            if req.vault_id != leg.vault_id
                || req.slot != leg.slot
                || req.generation != leg.generation
            {
                self.enter_partial_submit_rollback(
                    idx,
                    "store request (vault_id, slot, generation) mismatch".into(),
                    vault,
                );
                return Ok(());
            }
            match vault.submit_seal(req) {
                Ok(ticket) => {
                    leg.ticket = Some(ticket);
                    leg.outcome = LegOutcome::Pending;
                }
                Err(err) => {
                    let quiescent = !matches!(err, KvPagingError::Transport { quiescent: false, .. });
                    let reason = err.to_string();
                    self.legs[idx].outcome = if quiescent {
                        LegOutcome::Failed { quiescent: true }
                    } else {
                        LegOutcome::Quarantined
                    };
                    self.enter_partial_submit_rollback(idx, reason, vault);
                    return Ok(());
                }
            }
        }
        self.state = MigrationTxState::Submitted;
        Ok(())
    }

    /// **Step 2 (Restore):** Pre-validates ALL leg requests and enforces transaction-wide
    /// per-device disjoint destination spans across EVERY leg and EVERY bank BEFORE posting any
    /// fetch, then submits typed per-vault `fetch_pages` tickets. Partial submission failure
    /// enters `RollingBack` and drains all already-submitted legs while keeping the vaulted source
    /// intact.
    pub fn submit_restore<V: BackingVault + ?Sized>(
        &mut self,
        reqs: &[VaultFetchReq],
        vault: &mut V,
    ) -> Result<(), KvPagingError> {
        self.validate_vault_tier(vault, "submit_restore")?;
        if self.direction != MigrationDirection::Restore
            || self.state != MigrationTxState::Reserved
        {
            return Err(KvPagingError::InvalidConfig(
                "submit_restore requires a Reserved Restore MigrationTx".into(),
            ));
        }
        if reqs.len() != self.legs.len() {
            return Err(KvPagingError::InvalidConfig(format!(
                "submit_restore req count {} != leg count {}",
                reqs.len(),
                self.legs.len()
            )));
        }

        // Pre-validate EVERY leg binding, owner_rank -> device_id consistency, bank counts/sizes,
        // and transaction-wide per-address-space disjoint destination spans BEFORE posting any
        // fetch!
        let mut owner_device: BTreeMap<u16, i32> = BTreeMap::new();
        let mut all_dst_spans: Vec<(u64, u64, u64, i32, u32, u32)> = Vec::new();
        for (idx, req) in reqs.iter().enumerate() {
            let leg = &self.legs[idx];
            if req.vault_id != leg.vault_id
                || req.slot != leg.slot
                || req.generation != leg.generation
            {
                return Err(KvPagingError::Rejected(format!(
                    "fetch request {idx} (vault_id={}, slot={}, gen={}) mismatches prepared leg (vault_id={}, slot={}, gen={})",
                    req.vault_id, req.slot, req.generation, leg.vault_id, leg.slot, leg.generation
                )));
            }
            let device_u32 = u32::try_from(req.device_id).map_err(|_| {
                KvPagingError::Rejected(format!(
                    "fetch request {idx} has negative device_id {}",
                    req.device_id
                ))
            })?;
            if let Some(&prev_dev) = owner_device.get(&leg.owner_rank) {
                if prev_dev != req.device_id {
                    return Err(KvPagingError::Rejected(format!(
                        "inconsistent device_id ({} vs {}) for owner_rank {} across restore transaction",
                        prev_dev, req.device_id, leg.owner_rank
                    )));
                }
            } else {
                owner_device.insert(leg.owner_rank, req.device_id);
            }
            let addr_space = vault.destination_address_space(device_u32);
            let layout = vault.vault_layout(req.vault_id)?;
            let expected_banks = layout.group_banks() as usize;
            if req.dst_ranges.len() != expected_banks {
                return Err(KvPagingError::Rejected(format!(
                    "fetch request {idx} for vault {} has {} bank ranges, expected {expected_banks}",
                    req.vault_id,
                    req.dst_ranges.len()
                )));
            }
            let page_bytes = layout.page().page_bytes;
            let mut seen_banks = vec![false; expected_banks];
            for &(bank, range) in &req.dst_ranges {
                let bank_idx = bank as usize;
                if bank_idx >= expected_banks {
                    return Err(KvPagingError::Rejected(format!(
                        "fetch request {idx} bank {bank} out of range for vault {} (expected 0..{expected_banks})",
                        req.vault_id
                    )));
                }
                if seen_banks[bank_idx] {
                    return Err(KvPagingError::Rejected(format!(
                        "fetch request {idx} has duplicate bank {bank} for vault {}",
                        req.vault_id
                    )));
                }
                seen_banks[bank_idx] = true;
                if range.bytes == 0 || range.bytes as u64 != page_bytes {
                    return Err(KvPagingError::Rejected(format!(
                        "fetch request {idx} bank {bank} bytes ({}) do not match vault {} page_bytes ({page_bytes})",
                        range.bytes, req.vault_id
                    )));
                }
                let end = range
                    .addr
                    .checked_add(range.bytes as u64)
                    .ok_or(KvPagingError::Overflow("restore_tx_dst_end"))?;
                all_dst_spans.push((
                    addr_space,
                    range.addr,
                    end,
                    req.device_id,
                    req.vault_id,
                    bank,
                ));
            }
        }
        all_dst_spans.sort_unstable_by_key(|&(space, start, end, _, _, _)| (space, start, end));
        for pair in all_dst_spans.windows(2) {
            let (space_a, start_a, end_a, dev_a, vault_a, bank_a) = pair[0];
            let (space_b, start_b, end_b, dev_b, vault_b, bank_b) = pair[1];
            if space_a == space_b && end_a > start_b {
                return Err(KvPagingError::Rejected(format!(
                    "overlapping restore destination spans in address space {space_a:#x}: (device {dev_a} vault {vault_a} bank {bank_a} [{start_a:#x}..{end_a:#x})) vs (device {dev_b} vault {vault_b} bank {bank_b} [{start_b:#x}..{end_b:#x}))"
                )));
            }
        }

        for (idx, req) in reqs.iter().enumerate() {
            let leg = &mut self.legs[idx];
            match vault.submit_fetch(req) {
                Ok(ticket) => {
                    leg.ticket = Some(ticket);
                    leg.outcome = LegOutcome::Pending;
                }
                Err(err) => {
                    let quiescent = !matches!(err, KvPagingError::Transport { quiescent: false, .. });
                    let reason = err.to_string();
                    self.legs[idx].outcome = if quiescent {
                        LegOutcome::Failed { quiescent: true }
                    } else {
                        LegOutcome::Quarantined
                    };
                    self.enter_partial_submit_rollback(idx, reason, vault);
                    return Ok(());
                }
            }
        }
        self.state = MigrationTxState::Submitted;
        Ok(())
    }

    fn enter_partial_submit_rollback<V: BackingVault + ?Sized>(
        &mut self,
        failed_idx: usize,
        reason: String,
        vault: &mut V,
    ) {
        // Release unsubmitted store destination slots immediately (zero DMA ever touched them).
        for leg in &mut self.legs[failed_idx..] {
            if leg.outcome == LegOutcome::Reserved {
                leg.outcome = LegOutcome::Failed { quiescent: true };
            }
            if self.direction == MigrationDirection::Store
                && leg.ticket.is_none()
                && !leg.outcome.is_unproven()
            {
                let _ = vault.release_slot(leg.vault_id, leg.slot, leg.generation);
            }
        }
        self.state = MigrationTxState::RollingBack { reason };
    }

    /// Requests cancellation of an in-flight transaction.
    ///
    /// Keeps every card frame and every submitted vault leg pinned until BOTH transport quiescence
    /// and GPU consumer fences retire (never reusing storage while DMA is live).
    pub fn cancel(&mut self, reason: impl Into<String>) {
        match self.state {
            MigrationTxState::Committed | MigrationTxState::RolledBack { .. } => {}
            MigrationTxState::RollingBack { .. } => {}
            MigrationTxState::Reserved
            | MigrationTxState::Submitted
            | MigrationTxState::WaitingConsumerFences => {
                self.state = MigrationTxState::RollingBack {
                    reason: reason.into(),
                };
            }
        }
    }

    /// **Steps 3, 4 & 5:** Drives `vault`, polls every `Pending` leg (retaining destructive
    /// `poll_ticket` outcomes in `leg.outcome`), and commits or rolls back strictly once ALL
    /// submitted legs AND required fences retire.
    pub fn poll<V: BackingVault + ?Sized>(
        &mut self,
        vault: &mut V,
        fences: &mut FrameFenceTracker,
    ) -> Result<&MigrationTxState, KvPagingError> {
        self.validate_vault_tier(vault, "poll")?;
        if matches!(
            self.state,
            MigrationTxState::Committed | MigrationTxState::RolledBack { .. }
        ) {
            return Ok(&self.state);
        }

        // Drive transport only when at least one leg is still Pending.
        if self.legs.iter().any(|l| l.outcome == LegOutcome::Pending) {
            if let Err(err) = vault.drive() {
                if !matches!(self.state, MigrationTxState::RollingBack { .. }) {
                    self.state = MigrationTxState::RollingBack {
                        reason: err.to_string(),
                    };
                }
            }
        }

        // Poll every still-Pending leg and immediately retain destructive terminal outcomes.
        for leg in &mut self.legs {
            if leg.outcome != LegOutcome::Pending {
                continue;
            }
            let Some(ticket) = leg.ticket else {
                leg.outcome = LegOutcome::Failed { quiescent: true };
                continue;
            };
            match vault.poll_ticket(ticket) {
                VaultStatus::Pending => {}
                VaultStatus::Sealed => {
                    leg.outcome = LegOutcome::Sealed;
                    if self.direction != MigrationDirection::Store
                        && !matches!(self.state, MigrationTxState::RollingBack { .. })
                    {
                        self.state = MigrationTxState::RollingBack {
                            reason: "unexpected Sealed status on restore leg".into(),
                        };
                    }
                }
                VaultStatus::CompleteGpuVisible => {
                    leg.outcome = LegOutcome::CompleteGpuVisible;
                    if self.direction != MigrationDirection::Restore
                        && !matches!(self.state, MigrationTxState::RollingBack { .. })
                    {
                        self.state = MigrationTxState::RollingBack {
                            reason: "unexpected CompleteGpuVisible status on store leg".into(),
                        };
                    }
                }
                VaultStatus::Failed { quiescent, reason } => {
                    leg.outcome = if quiescent {
                        LegOutcome::Failed { quiescent: true }
                    } else {
                        LegOutcome::Quarantined
                    };
                    if !quiescent {
                        vault.mark_down(false, reason.clone());
                    }
                    if !matches!(self.state, MigrationTxState::RollingBack { .. }) {
                        self.state = MigrationTxState::RollingBack { reason };
                    }
                }
                VaultStatus::Closed => {
                    // Defensive: a pending leg should never observe Closed unless the engine died.
                    leg.outcome = LegOutcome::Quarantined;
                    if !matches!(self.state, MigrationTxState::RollingBack { .. }) {
                        self.state = MigrationTxState::RollingBack {
                            reason: "vault ticket closed unexpectedly while pending".into(),
                        };
                    }
                }
            }
        }

        // Wait until EVERY submitted leg has reached a terminal outcome.
        if self.legs.iter().any(|l| l.outcome == LegOutcome::Pending) {
            return Ok(&self.state);
        }

        // All submitted legs have reached terminal outcomes.
        match &self.state {
            MigrationTxState::RollingBack { reason } => {
                let reason = reason.clone();
                let any_unproven = self.legs.iter().any(|l| l.outcome.is_unproven());
                if !self.transport_retired {
                    let _ = fences.retire_transport(
                        self.tx_id,
                        !any_unproven,
                        if any_unproven {
                            &self.landing_buffers
                        } else {
                            &[]
                        },
                    );
                    self.transport_retired = true;
                }
                // On store rollback, release destination slots whose legs reached a quiescent
                // terminal outcome (never release slots for unproven DMA legs).
                if self.direction == MigrationDirection::Store {
                    for leg in &self.legs {
                        if leg.ticket.is_some() && !leg.outcome.is_unproven() {
                            let _ = vault.release_slot(leg.vault_id, leg.slot, leg.generation);
                        } else if leg.ticket.is_none() && leg.outcome == LegOutcome::Reserved {
                            let _ = vault.release_slot(leg.vault_id, leg.slot, leg.generation);
                        }
                    }
                }
                // Wait for GPU consumer fences on cancel/rollback too? On rollback, source frames
                // stay owned by the source (not freed here!), and destination frames are only
                // recyclable when `fences.is_recyclable(frame, gen)` returns true.
                let any_frame_quarantined = self
                    .frames
                    .iter()
                    .any(|&(f, g)| fences.is_quarantined(f, g));
                self.state = MigrationTxState::RolledBack {
                    quarantined: any_unproven || any_frame_quarantined,
                    reason,
                };
            }
            MigrationTxState::Submitted | MigrationTxState::WaitingConsumerFences => {
                let all_succeeded = self
                    .legs
                    .iter()
                    .all(|l| l.outcome.is_success(self.direction));
                if !all_succeeded {
                    self.state = MigrationTxState::RollingBack {
                        reason: "not all component legs succeeded".into(),
                    };
                    return self.poll(vault, fences);
                }
                // Retire THIS transaction's transport pin once (all legs proven quiescent & succeeded).
                if !self.transport_retired {
                    let _ = fences.retire_transport(self.tx_id, true, &[]);
                    self.transport_retired = true;
                }
                // If any frame was permanently quarantined by another concurrent transaction,
                // never commit/free it — roll back as quarantined instead!
                if self
                    .frames
                    .iter()
                    .any(|&(f, g)| fences.is_quarantined(f, g))
                {
                    self.state = MigrationTxState::RollingBack {
                        reason: "card frame was permanently quarantined before migration commit"
                            .into(),
                    };
                    return self.poll(vault, fences);
                }
                // Step 4 dual-fence gate: on Store, source card frames MUST NOT be freed until
                // EVERY frame passes `fences.is_recyclable(frame, gen)` (`consumer_pins == 0 &&
                // transport_pins == 0 && !quarantined`), including any concurrent transport pins!
                if self.direction == MigrationDirection::Store
                    && !fences.all_recyclable(&self.frames)
                {
                    self.state = MigrationTxState::WaitingConsumerFences;
                    return Ok(&self.state);
                }
                // On Restore, delete the source vault copies now that all legs reached
                // CompleteGpuVisible unless deferred to the multi-unit coordinator (which deletes
                // all units atomically once every unit of the snapshot succeeds).
                if self.direction == MigrationDirection::Restore
                    && !self.defer_restore_vault_release
                {
                    for leg in &self.legs {
                        vault.release_slot(leg.vault_id, leg.slot, leg.generation)?;
                    }
                }
                self.state = MigrationTxState::Committed;
            }
            MigrationTxState::Reserved => {
                // Nothing submitted yet; stays Reserved until submit_* or cancel.
            }
            MigrationTxState::Committed | MigrationTxState::RolledBack { .. } => {}
        }

        Ok(&self.state)
    }

    /// True when the transaction has finalized (either `Committed` or `RolledBack`).
    pub fn is_final(&self) -> bool {
        matches!(
            self.state,
            MigrationTxState::Committed | MigrationTxState::RolledBack { .. }
        )
    }

    /// True iff all component legs succeeded AND the transaction committed.
    pub fn is_committed(&self) -> bool {
        self.state == MigrationTxState::Committed
    }

    fn release_reserved_legs<V: BackingVault + ?Sized>(legs: &[ComponentLeg], vault: &mut V) {
        for leg in legs {
            let _ = vault.release_slot(leg.vault_id, leg.slot, leg.generation);
        }
    }
}
