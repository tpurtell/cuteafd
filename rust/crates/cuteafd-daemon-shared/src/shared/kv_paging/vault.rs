//! Unified [`BackingVault`] interface over `#1519` Spark RDMA vaults ([`SparkRdmaVault`] /
//! [`SparkPrefixVault`]) and coordinator Host DDR5 pinned backing ([`HostDdr5Vault`]).

use super::admission::{ComponentVaultSpec, FamilyKvTierSpec};
use super::records::LeasedRecords;
use super::tx::BackingTicket;
use super::{BackingTier, KvPagingError, TierHealth};
use crate::shared::prefix::remote_copy::{
    KvVault, KvVaultTransport, ProducerReady, RemoteArenaCopyEngine, VaultError, VaultLimits,
    VaultPageFetch, VaultPageStore, VaultStatus,
};
use crate::shared::prefix::HostCopyEngine;
use cuteafd_core::remote_arena::KvVaultLayout;
use cuteafd_engine::prefix::PrefixCache;
use cuteafd_hostcache::copy::{CopyEngine, DeviceRange};
use cuteafd_transport::remote_arena::port_budget::{Class, Credit, PortBudget, Waiting};
use cuteafd_transport::remote_arena::{NativeRemoteArenaBackend, RemoteArenaBackend};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::{Arc, Mutex};

/// Independent per-vault native-unit geometry owned by a [`BackingVault`] (never trusted from
/// caller-supplied per-leg `subpage_rows` claims during [`super::MigrationTx`] setup).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VaultComponentGeometry {
    /// Exact token rows represented by ONE physical vault slot
    /// (`layout.page().records_per_page * tokens_per_record`).
    ///
    /// Full-density components (latent, index, full index keys) have `rows_per_slot ==
    /// layout.page().records_per_page` (`tokens_per_record == 1`). Sub-sampled components (e.g.
    /// GLM-5.3-Flash 4-tok pool keys: `64` records × `4` tok/record = `256` rows per slot, `1`
    /// slot per `256`-tok native unit) must explicitly declare their geometry at vault setup via
    /// [`Self::from_component_spec`] or [`Self::subsampled`].
    pub rows_per_slot: u16,
    /// Optional explicit required `owner_rank` set for every complete native unit on this vault.
    ///
    /// - `None`: every leg targeting this vault in one `MigrationTx` must belong to a single
    ///   consistent `owner_rank` (matching `KvVaultLayout`'s one-owner-per-vault contract).
    /// - `Some(ranks)`: EVERY rank in `ranks` must supply exact `expected_slots_per_unit` legs,
    ///   and no unlisted rank is accepted.
    pub required_owner_ranks: Option<Vec<u16>>,
}

impl VaultComponentGeometry {
    /// Default full-density geometry (`1` token per record): `rows_per_slot ==
    /// layout.page().records_per_page`.
    pub fn full_density(layout: KvVaultLayout) -> Result<Self, KvPagingError> {
        let records = layout.page().records_per_page;
        if records == 0 {
            return Err(KvPagingError::InvalidConfig(
                "vault layout records_per_page must be positive".into(),
            ));
        }
        let rows_per_slot = u16::try_from(records)
            .map_err(|_| KvPagingError::Overflow("vault_rows_per_slot_u16"))?;
        Ok(Self {
            rows_per_slot,
            required_owner_ranks: None,
        })
    }

    /// Explicit sub-sampled or owner-constrained geometry for one component vault.
    pub fn subsampled(rows_per_slot: u16, required_owner_ranks: Option<Vec<u16>>) -> Self {
        Self {
            rows_per_slot,
            required_owner_ranks,
        }
    }

    /// Derives exact vault geometry independently from [`ComponentVaultSpec`] (`admission.rs`).
    pub fn from_component_spec(
        native_unit_rows: u16,
        spec: &ComponentVaultSpec,
        required_owner_ranks: Option<Vec<u16>>,
    ) -> Result<Self, KvPagingError> {
        spec.validate()?;
        if native_unit_rows == 0 || u64::from(native_unit_rows) % spec.slots_per_native_unit != 0 {
            return Err(KvPagingError::InvalidConfig(format!(
                "component '{}' slots_per_native_unit ({}) does not divide native_unit_rows ({native_unit_rows})",
                spec.name, spec.slots_per_native_unit
            )));
        }
        let rows = u64::from(native_unit_rows) / spec.slots_per_native_unit;
        if rows == 0
            || rows < spec.page.records_per_page
            || rows % spec.page.records_per_page != 0
        {
            return Err(KvPagingError::InvalidConfig(format!(
                "component '{}' rows_per_slot ({rows}) is not a positive multiple of records_per_page ({})",
                spec.name, spec.page.records_per_page
            )));
        }
        let rows_per_slot = u16::try_from(rows)
            .map_err(|_| KvPagingError::Overflow("component_rows_per_slot_u16"))?;
        let geom = Self {
            rows_per_slot,
            required_owner_ranks,
        };
        geom.validate_owner_ranks()?;
        Ok(geom)
    }

    fn validate_owner_ranks(&self) -> Result<(), KvPagingError> {
        if let Some(ref ranks) = self.required_owner_ranks {
            if ranks.is_empty() {
                return Err(KvPagingError::InvalidConfig(
                    "required_owner_ranks cannot be empty when specified".into(),
                ));
            }
            let mut seen = BTreeSet::new();
            for &r in ranks {
                if !seen.insert(r) {
                    return Err(KvPagingError::InvalidConfig(format!(
                        "duplicate owner_rank {r} in required_owner_ranks"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Validates this geometry against `layout`.
    pub fn validate_against(&self, layout: KvVaultLayout) -> Result<(), KvPagingError> {
        let records = layout.page().records_per_page;
        if self.rows_per_slot == 0
            || records == 0
            || u64::from(self.rows_per_slot) < records
            || u64::from(self.rows_per_slot) % records != 0
        {
            return Err(KvPagingError::InvalidConfig(format!(
                "vault geometry rows_per_slot={} is not a positive multiple of records_per_page={records}",
                self.rows_per_slot
            )));
        }
        self.validate_owner_ranks()
    }
}

/// Validates that a vault's physical [`KvVaultLayout`] matches the complete component specification
/// (`page_bytes`, `records_per_page`, `record_bytes`, `format_version`, `bms`, AND `group_banks`)
/// before installing derived geometry.
fn validate_layout_matches_component(
    vault_id: usize,
    layout: KvVaultLayout,
    comp: &ComponentVaultSpec,
) -> Result<(), KvPagingError> {
    if layout.page() != comp.page {
        return Err(KvPagingError::InvalidConfig(format!(
            "vault {vault_id} page {:?} does not match component '{}' page {:?}",
            layout.page(),
            comp.name,
            comp.page
        )));
    }
    if layout.group_banks() != comp.group_banks {
        return Err(KvPagingError::InvalidConfig(format!(
            "vault {vault_id} group_banks {} does not match component '{}' group_banks {}",
            layout.group_banks(),
            comp.name,
            comp.group_banks
        )));
    }
    Ok(())
}

/// Request to seal ONE component leg (`group_banks` whole native pages) into one vault slot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VaultStoreReq {
    pub vault_id: u32,
    pub slot: u32,
    pub generation: u64,
    /// One full native page range per bank in the homogeneous vault, in bank order.
    pub bank_ranges: Vec<DeviceRange>,
    /// Index into the caller's preallocated `ProducerReady` event table.
    pub producer_ready_token: u64,
    /// Owning CUDA device ordinal (used for `PortBudget` pacing).
    pub device_id: i32,
}

/// Request to fetch ONE component leg (`group_banks` whole native pages) from one vault slot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VaultFetchReq {
    pub vault_id: u32,
    pub slot: u32,
    pub generation: u64,
    /// `(bank, destination_range)` for every bank in the homogeneous vault.
    pub dst_ranges: Vec<(u32, DeviceRange)>,
    /// Owning CUDA device ordinal (used for `PortBudget` pacing).
    pub device_id: i32,
}

/// Unified multi-vault backing contract shared by [`SparkRdmaVault`] (`#1519` default on Spark
/// clusters) and [`HostDdr5Vault`] (opt-in / within host allowance).
pub trait BackingVault {
    fn tier(&self) -> BackingTier;
    fn health(&self) -> &TierHealth;
    fn vault_count(&self) -> usize;
    fn vault_layout(&self, vault_id: u32) -> Result<KvVaultLayout, KvPagingError>;
    fn vault_geometry(&self, vault_id: u32) -> Result<VaultComponentGeometry, KvPagingError>;
    fn vault_capacity(&self, vault_id: u32) -> Result<u32, KvPagingError>;
    fn vault_free_slots(&self, vault_id: u32) -> Result<u32, KvPagingError>;

    /// Identifies the actual destination address space written by `submit_fetch` for `device_id`.
    ///
    /// [`super::MigrationTx::submit_restore`] groups destination spans by this address-space ID
    /// (rather than raw `device_id`) so overlapping offsets fail closed BEFORE posting whenever
    /// two `device_id`s target the same underlying address space (e.g., a single shared host
    /// `device_mem` buffer or unified 64-bit CUDA UVA in `RemoteArenaCopyEngine`), while
    /// genuinely independent per-device backing buffers get distinct address spaces.
    fn destination_address_space(&self, device_id: u32) -> u64;

    /// Step 1: Reserve one dense `(slot, generation)` in `vault_id` prior to any transfer.
    fn reserve_slot(&mut self, vault_id: u32) -> Result<(u32, u64), KvPagingError>;

    /// Release a reserved or retired `(slot, generation)` back to `vault_id`'s free list.
    fn release_slot(
        &mut self,
        vault_id: u32,
        slot: u32,
        generation: u64,
    ) -> Result<(), KvPagingError>;

    /// Step 2 (Store): Submit `seal_pages` for one component leg.
    fn submit_seal(&mut self, req: &VaultStoreReq) -> Result<BackingTicket, KvPagingError>;

    /// Step 2 (Restore): Submit `fetch_pages` for one component leg.
    fn submit_fetch(&mut self, req: &VaultFetchReq) -> Result<BackingTicket, KvPagingError>;

    /// Read a leased subset into compact owner staging without migrating the source.
    fn submit_records(&mut self, _batch: &LeasedRecords<'_>) -> Result<BackingTicket, KvPagingError> {
        Err(KvPagingError::Rejected("vault does not support leased record reads".into()))
    }

    /// Drive one non-blocking transport progress pass (CQ poll + paced refill).
    fn drive(&mut self) -> Result<(), KvPagingError>;

    /// Poll a submitted ticket. Terminal returns are destructive (subsequent polls return
    /// [`VaultStatus::Closed`]), matching `#1519`'s contract verbatim.
    fn poll_ticket(&mut self, ticket: BackingTicket) -> VaultStatus;

    /// True while any ticket or transfer is still in flight.
    fn has_pending_work(&self) -> bool;

    /// Shared coordinator RDMA [`PortBudget`], if attached.
    fn port_budget(&self) -> Option<Arc<PortBudget>> {
        None
    }

    /// Marks this backing tier down after an unrecoverable rank/link error.
    fn mark_down(&mut self, quiescent: bool, reason: String);
}

/// Engine carrier trait exposing an owned [`RemoteArenaCopyEngine`] inside [`PrefixCache`]
/// without forcing a long-lived `&mut PrefixCache` borrow across coordinator calls.
pub trait RemoteVaultCarrier<'a> {
    type Backend: RemoteArenaBackend;
    fn remote_engine_mut(&mut self) -> Option<&mut RemoteArenaCopyEngine<'a, Self::Backend>>;
}

impl<'a> RemoteVaultCarrier<'a> for HostCopyEngine<'a> {
    type Backend = NativeRemoteArenaBackend;
    fn remote_engine_mut(&mut self) -> Option<&mut RemoteArenaCopyEngine<'a, Self::Backend>> {
        self.as_remote_mut()
    }
}

impl<'a, B: RemoteArenaBackend> RemoteVaultCarrier<'a> for RemoteArenaCopyEngine<'a, B> {
    type Backend = B;
    fn remote_engine_mut(&mut self) -> Option<&mut RemoteArenaCopyEngine<'a, B>> {
        Some(self)
    }
}

/// Short-lived access seam letting `KvTierCoordinator` compose cleanly with BOTH
/// independent backing vaults ([`HostDdr5Vault`], standalone [`SparkRdmaVault`]) AND
/// [`PrefixCache`]-owned `#1519` Spark engines ([`SparkPrefixVault`]) with zero `&mut PrefixCache`
/// borrow conflict.
pub trait VaultHandle<E: CopyEngine, M = ()> {
    fn with_vault<R>(
        &mut self,
        cache: &mut PrefixCache<E, M>,
        f: impl FnOnce(&mut dyn BackingVault) -> Result<R, KvPagingError>,
    ) -> Result<R, KvPagingError>;
}

#[derive(Debug)]
pub(super) struct SlotPool {
    pub(super) capacity: u32,
    free: VecDeque<u32>,
    generations: Vec<u64>,
    in_use: Vec<bool>,
}

impl SlotPool {
    pub(super) fn new(capacity: u32) -> Result<Self, KvPagingError> {
        let cap = usize::try_from(capacity).map_err(|_| KvPagingError::Overflow("slot_pool_cap"))?;
        let mut free = VecDeque::new();
        free.try_reserve_exact(cap)
            .map_err(|_| KvPagingError::Overflow("slot_pool_free"))?;
        for slot in 0..capacity {
            free.push_back(slot);
        }
        let mut generations = Vec::new();
        generations
            .try_reserve_exact(cap)
            .map_err(|_| KvPagingError::Overflow("slot_pool_generations"))?;
        generations.resize(cap, 0);
        let mut in_use = Vec::new();
        in_use
            .try_reserve_exact(cap)
            .map_err(|_| KvPagingError::Overflow("slot_pool_in_use"))?;
        in_use.resize(cap, false);
        Ok(Self {
            capacity,
            free,
            generations,
            in_use,
        })
    }

    pub(super) fn reserve(&mut self, vault_id: u32) -> Result<(u32, u64), KvPagingError> {
        let slot = self
            .free
            .pop_front()
            .ok_or(KvPagingError::VaultFull { vault_id })?;
        let idx = slot as usize;
        let next_gen = self.generations[idx]
            .checked_add(1)
            .ok_or(KvPagingError::Overflow("slot_generation"))?;
        self.generations[idx] = next_gen;
        self.in_use[idx] = true;
        Ok((slot, next_gen))
    }

    pub(super) fn validate_reserved(
        &self,
        vault_id: u32,
        slot: u32,
        generation: u64,
    ) -> Result<(), KvPagingError> {
        let idx = slot as usize;
        if slot >= self.capacity || idx >= self.in_use.len() {
            return Err(KvPagingError::Rejected(format!(
                "slot {slot} out of range for vault {vault_id} (capacity {})",
                self.capacity
            )));
        }
        if !self.in_use[idx] {
            return Err(KvPagingError::Rejected(format!(
                "slot {slot} is not reserved in vault {vault_id}"
            )));
        }
        if self.generations[idx] != generation {
            return Err(KvPagingError::Rejected(format!(
                "stale generation {generation} for vault {vault_id} slot {slot} (live reserved generation is {})",
                self.generations[idx]
            )));
        }
        Ok(())
    }

    pub(super) fn release(&mut self, vault_id: u32, slot: u32, generation: u64) -> Result<(), KvPagingError> {
        self.validate_reserved(vault_id, slot, generation)?;
        let idx = slot as usize;
        self.in_use[idx] = false;
        self.free.push_back(slot);
        Ok(())
    }

    pub(super) fn free_len(&self) -> u32 {
        self.free.len() as u32
    }
}

/// Validates a seal request against slot bounds, live reservation, exact generation, bank group
/// completeness, and per-bank native page byte size BEFORE enqueueing on either Spark or Host.
pub(super) fn validate_seal_request(
    vault_id: u32,
    layout: KvVaultLayout,
    slots: &SlotPool,
    req: &VaultStoreReq,
) -> Result<u64, KvPagingError> {
    slots.validate_reserved(vault_id, req.slot, req.generation)?;
    let expected_banks = layout.group_banks() as usize;
    if req.bank_ranges.len() != expected_banks {
        return Err(KvPagingError::Rejected(format!(
            "incomplete or oversized seal group for vault {vault_id}: got {} banks, expected {expected_banks}",
            req.bank_ranges.len()
        )));
    }
    let page_bytes = layout.page().page_bytes;
    let mut bytes = 0u64;
    for range in &req.bank_ranges {
        if range.bytes as u64 != page_bytes {
            return Err(KvPagingError::Rejected(format!(
                "seal range bytes ({}) do not match native KvBankPage::page_bytes ({page_bytes}) in vault {vault_id}",
                range.bytes
            )));
        }
        range
            .addr
            .checked_add(range.bytes as u64)
            .ok_or(KvPagingError::Overflow("seal_range_end"))?;
        bytes = bytes
            .checked_add(range.bytes as u64)
            .ok_or(KvPagingError::Overflow("seal_bytes"))?;
    }
    Ok(bytes)
}

#[derive(Debug, Default)]
struct FetchValidation {
    seen: Vec<bool>,
    spans: Vec<(u64, u64)>,
}

/// Validates a fetch request against slot bounds, live reservation, exact generation, EXACT
/// one-to-one coverage of every bank `0..group_banks` (rejecting missing, out-of-range, and
/// duplicate banks), per-bank page size, and pairwise-disjoint destination ranges BEFORE
/// enqueueing on either Spark or Host.
pub(super) fn validate_fetch_request(
    vault_id: u32,
    layout: KvVaultLayout,
    slots: &SlotPool,
    req: &VaultFetchReq,
) -> Result<u64, KvPagingError> {
    validate_fetch_with(vault_id, layout, slots, req, &mut FetchValidation::default())
}

fn validate_fetch_with(
    vault_id: u32,
    layout: KvVaultLayout,
    slots: &SlotPool,
    req: &VaultFetchReq,
    scratch: &mut FetchValidation,
) -> Result<u64, KvPagingError> {
    slots.validate_reserved(vault_id, req.slot, req.generation)?;
    let expected_banks = layout.group_banks() as usize;
    if req.dst_ranges.len() != expected_banks {
        return Err(KvPagingError::Rejected(format!(
            "incomplete or oversized fetch group for vault {vault_id}: got {} banks, expected {expected_banks}",
            req.dst_ranges.len()
        )));
    }
    let page_bytes = layout.page().page_bytes;
    let FetchValidation { seen, spans } = scratch;
    seen.clear();
    seen.resize(expected_banks, false);
    spans.clear();
    let mut bytes = 0u64;
    for &(bank, range) in &req.dst_ranges {
        let bank_idx = bank as usize;
        if bank_idx >= expected_banks {
            return Err(KvPagingError::Rejected(format!(
                "bank {bank} out of range for vault {vault_id} (expected 0..{expected_banks})"
            )));
        }
        if seen[bank_idx] {
            return Err(KvPagingError::Rejected(format!(
                "duplicate bank {bank} in fetch request for vault {vault_id}"
            )));
        }
        seen[bank_idx] = true;
        if range.bytes as u64 != page_bytes {
            return Err(KvPagingError::Rejected(format!(
                "fetch destination bytes ({}) do not match native KvBankPage::page_bytes ({page_bytes}) in vault {vault_id}",
                range.bytes
            )));
        }
        let end = range
            .addr
            .checked_add(range.bytes as u64)
            .ok_or(KvPagingError::Overflow("fetch_dst_end"))?;
        spans.push((range.addr, end));
        bytes = bytes
            .checked_add(range.bytes as u64)
            .ok_or(KvPagingError::Overflow("fetch_bytes"))?;
    }
    spans.sort_unstable_by_key(|&(start, _)| start);
    for pair in spans.windows(2) {
        if pair[0].1 > pair[1].0 {
            return Err(KvPagingError::Rejected(format!(
                "overlapping fetch destination ranges [{:#x}..{:#x}) and [{:#x}..{:#x}) in vault {vault_id}",
                pair[0].0, pair[0].1, pair[1].0, pair[1].1
            )));
        }
    }
    Ok(bytes)
}

/// Persistent `#1519` vault handle & dense slot registry owned by the coordinator outside any
/// short-lived [`PrefixCache::host_engine_mut`] borrow.
#[derive(Debug)]
pub struct SparkVaultRegistry {
    handles: Vec<KvVault>,
    layouts: Vec<KvVaultLayout>,
    geometries: Vec<VaultComponentGeometry>,
    slots: Vec<SlotPool>,
    // Shared by all components. The transport copies each plan into its ticket
    // before submit_fetch returns, including when several tickets overlap.
    validation: FetchValidation,
    fetches: Vec<VaultPageFetch>,
    health: TierHealth,
}

impl SparkVaultRegistry {
    /// Reserves all homogeneous component `layouts` atomically on `engine` via `#1519`'s
    /// fallible [`RemoteArenaCopyEngine::reserve_vaults`] (honoring `#1519`'s port
    /// attachment validation!).
    ///
    /// Performs ALL fallible local geometry validation, `u32` capacity conversions, and `SlotPool`
    /// allocations BEFORE calling `engine.reserve_vaults`, so any local or transport failure
    /// leaves `engine` completely unreserved and ready for a corrected retry.
    pub fn reserve_on_engine<B: RemoteArenaBackend>(
        engine: &mut RemoteArenaCopyEngine<'_, B>,
        layouts: &[KvVaultLayout],
        limits: VaultLimits,
    ) -> Result<Self, KvPagingError> {
        Self::reserve_on_engine_with(engine, layouts, limits, |_idx, cap| SlotPool::new(cap))
    }

    #[cfg(test)]
    pub(super) fn reserve_on_engine_failing_pool_for_test<B: RemoteArenaBackend>(
        engine: &mut RemoteArenaCopyEngine<'_, B>,
        layouts: &[KvVaultLayout],
        limits: VaultLimits,
        fail_vault_idx: usize,
    ) -> Result<Self, KvPagingError> {
        Self::reserve_on_engine_with(engine, layouts, limits, |idx, cap| {
            if idx == fail_vault_idx {
                Err(KvPagingError::Overflow("injected_slot_pool_alloc_failure"))
            } else {
                SlotPool::new(cap)
            }
        })
    }

    fn reserve_on_engine_with<B: RemoteArenaBackend>(
        engine: &mut RemoteArenaCopyEngine<'_, B>,
        layouts: &[KvVaultLayout],
        limits: VaultLimits,
        mut build_slot_pool: impl FnMut(usize, u32) -> Result<SlotPool, KvPagingError>,
    ) -> Result<Self, KvPagingError> {
        let mut geometries = Vec::new();
        geometries
            .try_reserve_exact(layouts.len())
            .map_err(|_| KvPagingError::Overflow("spark_vault_geometries_reserve"))?;
        let mut slots = Vec::new();
        slots
            .try_reserve_exact(layouts.len())
            .map_err(|_| KvPagingError::Overflow("spark_vault_slots_reserve"))?;
        let mut owned_layouts = Vec::new();
        owned_layouts
            .try_reserve_exact(layouts.len())
            .map_err(|_| KvPagingError::Overflow("spark_vault_layouts_reserve"))?;
        for (idx, &layout) in layouts.iter().enumerate() {
            geometries.push(VaultComponentGeometry::full_density(layout)?);
            let cap = u32::try_from(layout.slots())
                .map_err(|_| KvPagingError::Overflow("spark_vault_slots_u32"))?;
            slots.push(build_slot_pool(idx, cap)?);
            owned_layouts.push(layout);
        }
        let banks = layouts.iter().map(|l| l.group_banks() as usize).max().unwrap_or(0);
        let mut validation = FetchValidation::default();
        validation.seen.try_reserve_exact(banks)
            .map_err(|_| KvPagingError::Overflow("spark_vault_seen"))?;
        validation.spans.try_reserve_exact(banks)
            .map_err(|_| KvPagingError::Overflow("spark_vault_spans"))?;
        let mut fetches = Vec::new();
        fetches.try_reserve_exact(banks)
            .map_err(|_| KvPagingError::Overflow("spark_vault_fetches"))?;
        let handles = engine
            .reserve_vaults(layouts, limits)
            .map_err(|e| KvPagingError::Rejected(format!("reserve_vaults failed: {e:#}")))?;
        Ok(Self {
            handles,
            layouts: owned_layouts,
            validation,
            fetches,
            geometries,
            slots,
            health: TierHealth::Active,
        })
    }

    /// Configures independent native-unit geometry (sub-sampling and/or required owner ranks) for
    /// `vault_id`, validated against the vault's [`KvVaultLayout`].
    pub fn set_vault_geometry(
        &mut self,
        vault_id: u32,
        geometry: VaultComponentGeometry,
    ) -> Result<(), KvPagingError> {
        let layout = self.layout(vault_id)?;
        geometry.validate_against(layout)?;
        self.geometries[vault_id as usize] = geometry;
        Ok(())
    }

    /// Applies exact per-component geometry derived from `spec` (`admission.rs`) across all
    /// vaults in order, validating each vault's complete [`KvBankPage`] (`page_bytes`,
    /// `records_per_page`, `record_bytes`, `format_version`, `bms`) AND `group_banks` BEFORE
    /// installing any geometry, while preserving each vault's existing `required_owner_ranks`.
    pub fn apply_family_spec(&mut self, spec: &FamilyKvTierSpec) -> Result<(), KvPagingError> {
        let existing_ranks: Vec<Option<Vec<u16>>> = self
            .geometries
            .iter()
            .map(|g| g.required_owner_ranks.clone())
            .collect();
        self.apply_family_spec_with_owner_ranks(spec, &existing_ranks)
    }

    /// Applies exact per-component geometry derived from `spec` (`admission.rs`) with explicit
    /// per-vault `required_owner_ranks`, validating each vault's complete [`KvBankPage`] AND
    /// `group_banks` atomically BEFORE installing any geometry.
    pub fn apply_family_spec_with_owner_ranks(
        &mut self,
        spec: &FamilyKvTierSpec,
        required_owner_ranks: &[Option<Vec<u16>>],
    ) -> Result<(), KvPagingError> {
        spec.validate()?;
        if spec.components.len() != self.layouts.len() {
            return Err(KvPagingError::InvalidConfig(format!(
                "family spec '{}' component count {} != vault count {}",
                spec.family,
                spec.components.len(),
                self.layouts.len()
            )));
        }
        if required_owner_ranks.len() != self.layouts.len() {
            return Err(KvPagingError::InvalidConfig(format!(
                "required_owner_ranks count {} != vault count {}",
                required_owner_ranks.len(),
                self.layouts.len()
            )));
        }
        let mut next = Vec::with_capacity(spec.components.len());
        for (idx, comp) in spec.components.iter().enumerate() {
            let layout = self.layouts[idx];
            validate_layout_matches_component(idx, layout, comp)?;
            let geom = VaultComponentGeometry::from_component_spec(
                spec.native_unit_rows,
                comp,
                required_owner_ranks[idx].clone(),
            )?;
            geom.validate_against(layout)?;
            next.push(geom);
        }
        self.geometries = next;
        Ok(())
    }

    pub fn geometry(&self, vault_id: u32) -> Result<VaultComponentGeometry, KvPagingError> {
        self.geometries
            .get(vault_id as usize)
            .cloned()
            .ok_or(KvPagingError::UnknownVault { vault_id })
    }

    pub fn vault_count(&self) -> usize {
        self.handles.len()
    }

    pub fn vault_capacity(&self, vault_id: u32) -> Result<u32, KvPagingError> {
        self.slots
            .get(vault_id as usize)
            .map(|p| p.capacity)
            .ok_or(KvPagingError::UnknownVault { vault_id })
    }

    pub fn vault_free_slots(&self, vault_id: u32) -> Result<u32, KvPagingError> {
        self.slots
            .get(vault_id as usize)
            .map(SlotPool::free_len)
            .ok_or(KvPagingError::UnknownVault { vault_id })
    }

    pub fn handle(&self, vault_id: u32) -> Result<KvVault, KvPagingError> {
        self.handles
            .get(vault_id as usize)
            .copied()
            .ok_or(KvPagingError::UnknownVault { vault_id })
    }

    pub fn layout(&self, vault_id: u32) -> Result<KvVaultLayout, KvPagingError> {
        self.layouts
            .get(vault_id as usize)
            .copied()
            .ok_or(KvPagingError::UnknownVault { vault_id })
    }

    pub fn health(&self) -> &TierHealth {
        &self.health
    }

    pub fn mark_down(&mut self, quiescent: bool, reason: String) {
        if self.health.is_active() {
            self.health = TierHealth::Down { quiescent, reason };
        }
    }
}

/// Borrow-split `#1519` Spark RDMA vault handle holding NO borrow of [`PrefixCache`].
///
/// Implements [`VaultHandle`] for any [`PrefixCache`] whose copy engine implements
/// [`RemoteVaultCarrier`] (`HostCopyEngine` in production and `RemoteArenaCopyEngine<Mock>` in
/// CPU tests), borrowing `&mut RemoteArenaCopyEngine` strictly inside each transport call so
/// `KvTierCoordinator` can freely alternate between `PrefixCache` and Spark `#1519`
/// vault operations with zero borrow conflict.
pub struct SparkPrefixVault<'r, 'a> {
    registry: &'r mut SparkVaultRegistry,
    producers: &'r [ProducerReady<'a>],
}

impl<'r, 'a> SparkPrefixVault<'r, 'a> {
    pub fn new(registry: &'r mut SparkVaultRegistry, producers: &'r [ProducerReady<'a>]) -> Self {
        Self {
            registry,
            producers,
        }
    }

    pub fn registry(&self) -> &SparkVaultRegistry {
        self.registry
    }

    pub fn registry_mut(&mut self) -> &mut SparkVaultRegistry {
        self.registry
    }
}

impl<'a, E, M> VaultHandle<E, M> for SparkPrefixVault<'_, 'a>
where
    E: CopyEngine + RemoteVaultCarrier<'a>,
    M: Clone + Default,
{
    fn with_vault<R>(
        &mut self,
        cache: &mut PrefixCache<E, M>,
        f: impl FnOnce(&mut dyn BackingVault) -> Result<R, KvPagingError>,
    ) -> Result<R, KvPagingError> {
        let engine = cache
            .host_engine_mut()
            .and_then(RemoteVaultCarrier::remote_engine_mut)
            .ok_or_else(|| {
                KvPagingError::InvalidConfig(
                    "PrefixCache does not own a RemoteArenaCopyEngine".into(),
                )
            })?;
        let mut vault = SparkRdmaVault::new(engine, self.registry, self.producers);
        f(&mut vault)
    }
}

/// Short-lived `#1519` Spark RDMA [`BackingVault`] borrowing [`RemoteArenaCopyEngine`] (directly
/// or through [`PrefixCache::host_engine_mut`] -> [`HostCopyEngine::as_remote_mut`]).
pub struct SparkRdmaVault<'e, 'a, B: RemoteArenaBackend = NativeRemoteArenaBackend> {
    engine: &'e mut RemoteArenaCopyEngine<'a, B>,
    registry: &'e mut SparkVaultRegistry,
    producers: &'e [ProducerReady<'a>],
}

impl<'e, 'a> SparkRdmaVault<'e, 'a, NativeRemoteArenaBackend> {
    /// Borrows the sole [`RemoteArenaCopyEngine`] retained inside [`PrefixCache`] (even when the
    /// ordinary prefix `SlabPool` is 0 bytes or `entries == 0`!).
    ///
    /// For coordinator calls that ALSO mutate [`PrefixCache`] (e.g.
    /// `KvTierCoordinator::evict_inactive_snapshot_to_vault` or
    /// `KvTierCoordinator::restore_then_fork_step`), use [`SparkPrefixVault`] instead so
    /// the engine is borrowed strictly inside transport calls.
    pub fn from_prefix<M: Clone + Default>(
        prefix: &'e mut PrefixCache<HostCopyEngine<'a>, M>,
        registry: &'e mut SparkVaultRegistry,
        producers: &'e [ProducerReady<'a>],
    ) -> Result<Self, KvPagingError> {
        let engine = prefix
            .host_engine_mut()
            .and_then(HostCopyEngine::as_remote_mut)
            .ok_or_else(|| {
                KvPagingError::InvalidConfig(
                    "PrefixCache does not own a RemoteArenaCopyEngine".into(),
                )
            })?;
        Ok(Self {
            engine,
            registry,
            producers,
        })
    }
}

impl<'e, 'a, B: RemoteArenaBackend> SparkRdmaVault<'e, 'a, B> {
    pub fn new(
        engine: &'e mut RemoteArenaCopyEngine<'a, B>,
        registry: &'e mut SparkVaultRegistry,
        producers: &'e [ProducerReady<'a>],
    ) -> Self {
        Self {
            engine,
            registry,
            producers,
        }
    }

    pub fn transport(&mut self) -> KvVaultTransport<'_, 'a, B> {
        self.engine.vault_transport()
    }
}

impl<E: CopyEngine, M, B: RemoteArenaBackend> VaultHandle<E, M> for SparkRdmaVault<'_, '_, B> {
    fn with_vault<R>(
        &mut self,
        _cache: &mut PrefixCache<E, M>,
        f: impl FnOnce(&mut dyn BackingVault) -> Result<R, KvPagingError>,
    ) -> Result<R, KvPagingError> {
        f(self)
    }
}

impl<B: RemoteArenaBackend> BackingVault for SparkRdmaVault<'_, '_, B> {
    fn tier(&self) -> BackingTier {
        BackingTier::SparkRdma
    }

    fn health(&self) -> &TierHealth {
        &self.registry.health
    }

    fn vault_count(&self) -> usize {
        self.registry.vault_count()
    }

    fn vault_layout(&self, vault_id: u32) -> Result<KvVaultLayout, KvPagingError> {
        self.registry.layout(vault_id)
    }

    fn vault_geometry(&self, vault_id: u32) -> Result<VaultComponentGeometry, KvPagingError> {
        self.registry.geometry(vault_id)
    }

    fn vault_capacity(&self, vault_id: u32) -> Result<u32, KvPagingError> {
        self.registry.vault_capacity(vault_id)
    }

    fn vault_free_slots(&self, vault_id: u32) -> Result<u32, KvPagingError> {
        self.registry.vault_free_slots(vault_id)
    }

    fn destination_address_space(&self, _device_id: u32) -> u64 {
        // `RemoteArenaCopyEngine` routes every `VaultPageFetch::dst` strictly through `Regions`,
        // which maps a single unified 64-bit CUDA UVA space across all registered GPUs (distinct
        // GPUs always hold non-overlapping registered UVA pointers). Equal UVA addresses across
        // different `device_id`s therefore target the exact same memory and MUST share one space.
        0
    }

    fn reserve_slot(&mut self, vault_id: u32) -> Result<(u32, u64), KvPagingError> {
        if let TierHealth::Down { quiescent, reason } = &self.registry.health {
            return Err(KvPagingError::TierDown {
                tier: BackingTier::SparkRdma,
                quiescent: *quiescent,
                reason: reason.clone(),
            });
        }
        let pool = self
            .registry
            .slots
            .get_mut(vault_id as usize)
            .ok_or(KvPagingError::UnknownVault { vault_id })?;
        pool.reserve(vault_id)
    }

    fn release_slot(
        &mut self,
        vault_id: u32,
        slot: u32,
        generation: u64,
    ) -> Result<(), KvPagingError> {
        let pool = self
            .registry
            .slots
            .get_mut(vault_id as usize)
            .ok_or(KvPagingError::UnknownVault { vault_id })?;
        pool.release(vault_id, slot, generation)
    }

    fn submit_seal(&mut self, req: &VaultStoreReq) -> Result<BackingTicket, KvPagingError> {
        if let TierHealth::Down { quiescent, reason } = &self.registry.health {
            return Err(KvPagingError::TierDown {
                tier: BackingTier::SparkRdma,
                quiescent: *quiescent,
                reason: reason.clone(),
            });
        }
        let handle = self.registry.handle(req.vault_id)?;
        let layout = self.registry.layout(req.vault_id)?;
        let pool = self
            .registry
            .slots
            .get(req.vault_id as usize)
            .ok_or(KvPagingError::UnknownVault {
                vault_id: req.vault_id,
            })?;
        validate_seal_request(req.vault_id, layout, pool, req)?;
        let producer = self
            .producers
            .get(req.producer_ready_token as usize)
            .ok_or_else(|| {
                KvPagingError::Rejected(format!(
                    "unknown producer_ready_token {}",
                    req.producer_ready_token
                ))
            })?;
        let store = VaultPageStore {
            slot: u64::from(req.slot),
            generation: req.generation,
            bank_ranges: &req.bank_ranges,
            producer_ready: producer,
        };
        match self.engine.vault_transport().seal_pages(handle, &[store]) {
            Ok(ticket) => Ok(BackingTicket::Spark(ticket)),
            Err(VaultError::Rejected(msg)) => Err(KvPagingError::Rejected(msg)),
            Err(VaultError::Transport { quiescent, reason }) => {
                self.registry.mark_down(quiescent, reason.clone());
                Err(KvPagingError::Transport { quiescent, reason })
            }
        }
    }

    fn submit_fetch(&mut self, req: &VaultFetchReq) -> Result<BackingTicket, KvPagingError> {
        if let TierHealth::Down { quiescent, reason } = &self.registry.health {
            return Err(KvPagingError::TierDown {
                tier: BackingTier::SparkRdma,
                quiescent: *quiescent,
                reason: reason.clone(),
            });
        }
        let handle = self.registry.handle(req.vault_id)?;
        let layout = self.registry.layout(req.vault_id)?;
        let pool = self
            .registry
            .slots
            .get(req.vault_id as usize)
            .ok_or(KvPagingError::UnknownVault {
                vault_id: req.vault_id,
            })?;
        validate_fetch_with(req.vault_id, layout, pool, req, &mut self.registry.validation)?;
        let fetches = &mut self.registry.fetches;
        fetches.clear();
        for &(bank, dst) in &req.dst_ranges {
            fetches.push(VaultPageFetch {
                slot: u64::from(req.slot),
                generation: req.generation,
                bank,
                dst,
            });
        }
        match self.engine.vault_transport().fetch_pages(handle, fetches) {
            Ok(ticket) => Ok(BackingTicket::Spark(ticket)),
            Err(VaultError::Rejected(msg)) => Err(KvPagingError::Rejected(msg)),
            Err(VaultError::Transport { quiescent, reason }) => {
                self.registry.mark_down(quiescent, reason.clone());
                Err(KvPagingError::Transport { quiescent, reason })
            }
        }
    }

    fn submit_records(&mut self, batch: &LeasedRecords<'_>) -> Result<BackingTicket, KvPagingError> {
        if let TierHealth::Down { quiescent, reason } = self.registry.health() {
            return Err(KvPagingError::TierDown {
                tier: BackingTier::SparkRdma,
                quiescent: *quiescent,
                reason: reason.clone(),
            });
        }
        let (binding, device, fetch) = batch.parts();
        let id = binding.vault_id;
        let handle = self.registry.handle(id)?;
        self.registry.slots[id as usize].validate_reserved(id, binding.slot, binding.generation)?;
        match self.engine.vault_transport().fetch_owner_records(handle, fetch, device) {
            Ok(ticket) => Ok(BackingTicket::Spark(ticket)),
            Err(VaultError::Rejected(msg)) => Err(KvPagingError::Rejected(msg)),
            Err(VaultError::Transport { quiescent, reason }) => {
                self.registry.mark_down(quiescent, reason.clone());
                Err(KvPagingError::Transport { quiescent, reason })
            }
        }
    }

    fn drive(&mut self) -> Result<(), KvPagingError> {
        match self.engine.vault_transport().drive() {
            Ok(()) => Ok(()),
            Err(VaultError::Rejected(msg)) => Err(KvPagingError::Rejected(msg)),
            Err(VaultError::Transport { quiescent, reason }) => {
                self.registry.mark_down(quiescent, reason.clone());
                Err(KvPagingError::Transport { quiescent, reason })
            }
        }
    }

    fn poll_ticket(&mut self, ticket: BackingTicket) -> VaultStatus {
        let BackingTicket::Spark(spark_ticket) = ticket else {
            return VaultStatus::Closed;
        };
        let status = self.engine.vault_transport().poll_ticket(spark_ticket);
        if let VaultStatus::Failed {
            quiescent,
            ref reason,
        } = status
        {
            self.registry.mark_down(quiescent, reason.clone());
        }
        status
    }

    fn has_pending_work(&self) -> bool {
        self.engine.has_pending_vault_work()
    }

    fn port_budget(&self) -> Option<Arc<PortBudget>> {
        self.engine.port_budget().cloned()
    }

    fn mark_down(&mut self, quiescent: bool, reason: String) {
        self.registry.mark_down(quiescent, reason);
    }
}

/// Deterministic fault hooks for [`HostDdr5Vault`] testing (multi-vault rejection, delayed TP
/// siblings, unproven drain quarantine, unsignaled `producer_ready` gating).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HostVaultFault {
    /// Reject the next submit (`seal` or `fetch`) targeting `vault_id` BEFORE posting.
    RejectNextSubmit { vault_id: u32, reason: String },
    /// Delay completion of the next ticket targeting `vault_id` by `drives` calls to `drive()`.
    DelayNextTicket { vault_id: u32, drives: u32 },
    /// Fail the next submitted ticket targeting `vault_id` after `after_drives` calls to `drive()`.
    FailNextTicket {
        vault_id: u32,
        after_drives: u32,
        quiescent: bool,
        reason: String,
    },
}

struct HostVaultPool {
    layout: KvVaultLayout,
    geometry: VaultComponentGeometry,
    slots: SlotPool,
    sealed_gen: Vec<Option<u64>>,
    /// Backing storage: `slots * group_banks * page_bytes` bytes (empty ONLY under explicit
    /// `#[cfg(test)]` metadata-only mock construction).
    storage: Vec<u8>,
}

enum HostOpKind {
    Seal {
        bank_ranges: Vec<DeviceRange>,
        producer_ready_token: u64,
        producer_signaled: bool,
    },
    Fetch {
        dst_ranges: Vec<(u32, DeviceRange)>,
    },
}

struct HostTicketState {
    vault_id: u32,
    slot: u32,
    generation: u64,
    device_id: i32,
    kind: HostOpKind,
    remaining_drives: u32,
    fail_on_complete: Option<(bool, String)>,
    waiting: Option<Waiting>,
    credit: Option<Credit>,
    terminal: Option<VaultStatus>,
}

enum HostDeviceBacking {
    /// Single shared host-simulated device buffer: ALL `device_id`s index into this one buffer,
    /// so every `device_id` maps to the same shared destination address space (`0`).
    Shared(Arc<Mutex<Vec<u8>>>),
    /// Independent per-device buffers keyed by `device_id: u32`. Each distinct allocation gets
    /// its own address-space ID (`Arc::as_ptr`), so genuinely independent buffers allow equal
    /// per-device offsets while aliased `Arc`s still collide and fail closed.
    PerDevice(BTreeMap<u32, Arc<Mutex<Vec<u8>>>>),
    /// Explicit `#[cfg(test)]` metadata-only mock (no byte backing).
    #[cfg(test)]
    MetadataOnly,
}

impl HostDeviceBacking {
    fn destination_address_space(&self, device_id: u32) -> u64 {
        match self {
            Self::Shared(_) => 0,
            Self::PerDevice(map) => map
                .get(&device_id)
                .map_or(0, |buf| Arc::as_ptr(buf) as usize as u64),
            #[cfg(test)]
            Self::MetadataOnly => 0,
        }
    }

    fn validate_device(&self, device_id: i32) -> Result<(), KvPagingError> {
        match self {
            Self::Shared(_) => Ok(()),
            Self::PerDevice(map) => {
                let dev = u32::try_from(device_id).map_err(|_| {
                    KvPagingError::Rejected(format!("negative device_id {device_id}"))
                })?;
                if !map.contains_key(&dev) {
                    return Err(KvPagingError::Rejected(format!(
                        "HostDdr5Vault has no per-device backing buffer attached for device_id {dev}"
                    )));
                }
                Ok(())
            }
            #[cfg(test)]
            Self::MetadataOnly => Ok(()),
        }
    }

    fn buffer_for_device(
        &self,
        device_id: i32,
        op: &str,
    ) -> Result<Option<&Arc<Mutex<Vec<u8>>>>, KvPagingError> {
        match self {
            Self::Shared(buf) => Ok(Some(buf)),
            Self::PerDevice(map) => {
                let dev = u32::try_from(device_id).map_err(|_| {
                    KvPagingError::Rejected(format!("negative device_id {device_id} for {op}"))
                })?;
                let Some(buf) = map.get(&dev) else {
                    return Err(KvPagingError::Rejected(format!(
                        "HostDdr5Vault has no attached device_mem for device_id {dev} during {op}"
                    )));
                };
                Ok(Some(buf))
            }
            #[cfg(test)]
            Self::MetadataOnly => Ok(None),
        }
    }

    fn is_metadata_only_mock(&self) -> bool {
        #[cfg(test)]
        {
            matches!(self, Self::MetadataOnly)
        }
        #[cfg(not(test))]
        {
            false
        }
    }
}

/// Host DDR5 pinned backing vault implementing the exact same [`BackingVault`] contract as
/// [`SparkRdmaVault`], including real byte-exact storage, destructive `poll_ticket`, optional
/// [`PortBudget`] pacing (`Class::Prefix`, `Waiting` armed strictly after `producer_ready`!), and
/// deterministic fault hooks for CPU verification.
///
/// Outside explicit `#[cfg(test)]` metadata-only constructors, construction AND transfer
/// execution fail closed whenever host backing storage or attached `device_mem` is absent (zero
/// silent no-copy success!).
pub struct HostDdr5Vault {
    tier: BackingTier,
    health: TierHealth,
    pools: Vec<HostVaultPool>,
    device_backing: HostDeviceBacking,
    port_budget: Option<Arc<PortBudget>>,
    tickets: BTreeMap<u64, HostTicketState>,
    next_ticket_id: u64,
    unsignaled_producers: BTreeMap<u64, bool>,
    faults: VecDeque<HostVaultFault>,
    pub total_writes_submitted: u64,
    pub total_bytes_written: u64,
    pub total_reads_submitted: u64,
    pub total_bytes_read: u64,
}

impl HostDdr5Vault {
    /// Creates a [`HostDdr5Vault`] from homogeneous component [`KvVaultLayout`]s with real host
    /// byte storage and attached shared `device_mem`. Fails closed if `!allocate_backing_bytes`
    /// or `device_mem.is_none()` (never silently succeeds without copying bytes).
    pub fn new(
        layouts: &[KvVaultLayout],
        allocate_backing_bytes: bool,
        device_mem: Option<Arc<Mutex<Vec<u8>>>>,
    ) -> Result<Self, KvPagingError> {
        Self::with_tier(
            BackingTier::HostDdr5,
            layouts,
            allocate_backing_bytes,
            device_mem,
        )
    }

    /// Variant specifying the logical [`BackingTier`] while enforcing identical real byte-copy
    /// storage and shared `device_mem` invariants (fail-closed whenever backing storage or
    /// `device_mem` is absent).
    pub fn with_tier(
        tier: BackingTier,
        layouts: &[KvVaultLayout],
        allocate_backing_bytes: bool,
        device_mem: Option<Arc<Mutex<Vec<u8>>>>,
    ) -> Result<Self, KvPagingError> {
        if !allocate_backing_bytes {
            return Err(KvPagingError::InvalidConfig(
                "HostDdr5Vault requires allocated backing storage (allocate_backing_bytes must be true)"
                    .into(),
            ));
        }
        let Some(dev) = device_mem else {
            return Err(KvPagingError::InvalidConfig(
                "HostDdr5Vault requires attached device_mem; silent no-copy mode is forbidden"
                    .into(),
            ));
        };
        Self::build_inner(tier, layouts, true, HostDeviceBacking::Shared(dev))
    }

    /// Creates a [`HostDdr5Vault`] backed by independent per-device buffers keyed by `device_id`
    /// (`BackingTier::HostDdr5`), so each device reads/writes strictly its own buffer and gets its
    /// own destination address space.
    pub fn with_per_device_mem(
        layouts: &[KvVaultLayout],
        per_device_mem: BTreeMap<u32, Arc<Mutex<Vec<u8>>>>,
    ) -> Result<Self, KvPagingError> {
        Self::with_tier_per_device_mem(BackingTier::HostDdr5, layouts, per_device_mem)
    }

    /// Variant of [`Self::with_per_device_mem`] specifying the logical [`BackingTier`].
    pub fn with_tier_per_device_mem(
        tier: BackingTier,
        layouts: &[KvVaultLayout],
        per_device_mem: BTreeMap<u32, Arc<Mutex<Vec<u8>>>>,
    ) -> Result<Self, KvPagingError> {
        if per_device_mem.is_empty() {
            return Err(KvPagingError::InvalidConfig(
                "HostDdr5Vault::with_per_device_mem requires at least one device buffer".into(),
            ));
        }
        Self::build_inner(
            tier,
            layouts,
            true,
            HostDeviceBacking::PerDevice(per_device_mem),
        )
    }

    /// Test-only metadata-only mock constructor for unit tests verifying protocol state machines
    /// (fences, fault injection, slot accounting, PortBudget) without allocating multi-GiB host
    /// buffers. Not compiled outside `#[cfg(test)]`.
    #[cfg(test)]
    pub fn new_metadata_only_for_test(
        tier: BackingTier,
        layouts: &[KvVaultLayout],
    ) -> Result<Self, KvPagingError> {
        Self::build_inner(tier, layouts, false, HostDeviceBacking::MetadataOnly)
    }

    fn build_inner(
        tier: BackingTier,
        layouts: &[KvVaultLayout],
        allocate_backing_bytes: bool,
        device_backing: HostDeviceBacking,
    ) -> Result<Self, KvPagingError> {
        if layouts.is_empty() {
            return Err(KvPagingError::InvalidConfig(
                "HostDdr5Vault requires at least one layout".into(),
            ));
        }
        let mut pools = Vec::with_capacity(layouts.len());
        for &layout in layouts {
            let cap = u32::try_from(layout.slots())
                .map_err(|_| KvPagingError::Overflow("host_vault_slots_u32"))?;
            let slot_bytes = layout
                .page()
                .page_bytes
                .checked_mul(u64::from(layout.group_banks()))
                .ok_or(KvPagingError::Overflow("host_vault_slot_bytes"))?;
            let storage = if allocate_backing_bytes {
                let total = layout
                    .slots()
                    .checked_mul(slot_bytes)
                    .ok_or(KvPagingError::Overflow("host_vault_storage_bytes"))?;
                let len = usize::try_from(total)
                    .map_err(|_| KvPagingError::Overflow("host_vault_storage_usize"))?;
                vec![0u8; len]
            } else {
                Vec::new()
            };
            let geometry = VaultComponentGeometry::full_density(layout)?;
            pools.push(HostVaultPool {
                layout,
                geometry,
                slots: SlotPool::new(cap)?,
                sealed_gen: vec![None; cap as usize],
                storage,
            });
        }
        Ok(Self {
            tier,
            health: TierHealth::Active,
            pools,
            device_backing,
            port_budget: None,
            tickets: BTreeMap::new(),
            next_ticket_id: 1,
            unsignaled_producers: BTreeMap::new(),
            faults: VecDeque::new(),
            total_writes_submitted: 0,
            total_bytes_written: 0,
            total_reads_submitted: 0,
            total_bytes_read: 0,
        })
    }

    pub fn attach_port_budget(&mut self, budget: Arc<PortBudget>) {
        self.port_budget = Some(budget);
    }

    /// Configures independent native-unit geometry (sub-sampling and/or required owner ranks) for
    /// `vault_id`, validated against the vault's [`KvVaultLayout`].
    pub fn set_vault_geometry(
        &mut self,
        vault_id: u32,
        geometry: VaultComponentGeometry,
    ) -> Result<(), KvPagingError> {
        let pool = self
            .pools
            .get_mut(vault_id as usize)
            .ok_or(KvPagingError::UnknownVault { vault_id })?;
        geometry.validate_against(pool.layout)?;
        pool.geometry = geometry;
        Ok(())
    }

    /// Applies exact per-component geometry derived from `spec` (`admission.rs`) across all
    /// vaults in order, validating each vault's complete [`KvBankPage`] (`page_bytes`,
    /// `records_per_page`, `record_bytes`, `format_version`, `bms`) AND `group_banks` BEFORE
    /// installing any geometry, while preserving each vault's existing `required_owner_ranks`.
    pub fn apply_family_spec(&mut self, spec: &FamilyKvTierSpec) -> Result<(), KvPagingError> {
        let existing_ranks: Vec<Option<Vec<u16>>> = self
            .pools
            .iter()
            .map(|p| p.geometry.required_owner_ranks.clone())
            .collect();
        self.apply_family_spec_with_owner_ranks(spec, &existing_ranks)
    }

    /// Applies exact per-component geometry derived from `spec` (`admission.rs`) with explicit
    /// per-vault `required_owner_ranks`, validating each vault's complete [`KvBankPage`] AND
    /// `group_banks` atomically BEFORE installing any geometry.
    pub fn apply_family_spec_with_owner_ranks(
        &mut self,
        spec: &FamilyKvTierSpec,
        required_owner_ranks: &[Option<Vec<u16>>],
    ) -> Result<(), KvPagingError> {
        spec.validate()?;
        if spec.components.len() != self.pools.len() {
            return Err(KvPagingError::InvalidConfig(format!(
                "family spec '{}' component count {} != vault count {}",
                spec.family,
                spec.components.len(),
                self.pools.len()
            )));
        }
        if required_owner_ranks.len() != self.pools.len() {
            return Err(KvPagingError::InvalidConfig(format!(
                "required_owner_ranks count {} != vault count {}",
                required_owner_ranks.len(),
                self.pools.len()
            )));
        }
        let mut next = Vec::with_capacity(spec.components.len());
        for (idx, comp) in spec.components.iter().enumerate() {
            let layout = self.pools[idx].layout;
            validate_layout_matches_component(idx, layout, comp)?;
            let geom = VaultComponentGeometry::from_component_spec(
                spec.native_unit_rows,
                comp,
                required_owner_ranks[idx].clone(),
            )?;
            geom.validate_against(layout)?;
            next.push(geom);
        }
        for (pool, geom) in self.pools.iter_mut().zip(next) {
            pool.geometry = geom;
        }
        Ok(())
    }

    pub fn push_fault(&mut self, fault: HostVaultFault) {
        self.faults.push_back(fault);
    }

    /// Marks `producer_ready_token` as NOT yet signaled (`false`) or signaled (`true`).
    /// While `false`, a submitted seal ticket MUST NOT register `Waiting` in `PortBudget` (§4).
    pub fn set_producer_ready(&mut self, token: u64, ready: bool) {
        self.unsignaled_producers.insert(token, ready);
    }

    /// Returns whether `ticket` currently holds a `PortBudget::Waiting` registration.
    pub fn ticket_holds_waiting(&self, ticket: BackingTicket) -> bool {
        let BackingTicket::Host(id) = ticket else {
            return false;
        };
        self.tickets
            .get(&id)
            .is_some_and(|t| t.waiting.is_some())
    }

    /// Inspect the sealed generation recorded on `(vault_id, slot)`.
    pub fn sealed_generation(&self, vault_id: u32, slot: u32) -> Option<u64> {
        self.pools
            .get(vault_id as usize)?
            .sealed_gen
            .get(slot as usize)
            .copied()
            .flatten()
    }

    fn take_reject_fault(&mut self, vault_id: u32) -> Option<String> {
        let pos = self.faults.iter().position(|f| {
            matches!(f, HostVaultFault::RejectNextSubmit { vault_id: v, .. } if *v == vault_id)
        })?;
        match self.faults.remove(pos) {
            Some(HostVaultFault::RejectNextSubmit { reason, .. }) => Some(reason),
            _ => None,
        }
    }

    fn take_delay_or_fail_fault(&mut self, vault_id: u32) -> (u32, Option<(bool, String)>) {
        let mut delay = 0u32;
        let mut fail = None;
        if let Some(pos) = self.faults.iter().position(|f| {
            matches!(f, HostVaultFault::DelayNextTicket { vault_id: v, .. } if *v == vault_id)
        }) {
            if let Some(HostVaultFault::DelayNextTicket { drives, .. }) = self.faults.remove(pos) {
                delay = drives;
            }
        }
        if let Some(pos) = self.faults.iter().position(|f| {
            matches!(f, HostVaultFault::FailNextTicket { vault_id: v, .. } if *v == vault_id)
        }) {
            if let Some(HostVaultFault::FailNextTicket {
                after_drives,
                quiescent,
                reason,
                ..
            }) = self.faults.remove(pos)
            {
                delay = delay.max(after_drives);
                fail = Some((quiescent, reason));
            }
        }
        (delay, fail)
    }

    fn is_producer_signaled(&self, token: u64) -> bool {
        self.unsignaled_producers
            .get(&token)
            .copied()
            .unwrap_or(true)
    }

    fn execute_copy_seal(
        pool: &mut HostVaultPool,
        slot: u32,
        device_id: i32,
        bank_ranges: &[DeviceRange],
        device_backing: &HostDeviceBacking,
    ) -> Result<(), KvPagingError> {
        let dev_opt = device_backing.buffer_for_device(device_id, "seal")?;
        if device_backing.is_metadata_only_mock() && pool.storage.is_empty() && dev_opt.is_none() {
            return Ok(());
        }
        if pool.storage.is_empty() {
            return Err(KvPagingError::Rejected(
                "HostDdr5Vault has no allocated host backing storage for seal".into(),
            ));
        }
        let Some(dev) = dev_opt else {
            return Err(KvPagingError::Rejected(
                "HostDdr5Vault has no attached device_mem for seal".into(),
            ));
        };
        let dev = dev.lock().unwrap_or_else(|e| e.into_inner());
        let page_bytes = pool.layout.page().page_bytes as usize;
        let slot_stride = page_bytes
            .checked_mul(pool.layout.group_banks() as usize)
            .ok_or(KvPagingError::Overflow("host_seal_slot_stride"))?;
        let slot_base = (slot as usize)
            .checked_mul(slot_stride)
            .ok_or(KvPagingError::Overflow("host_seal_slot_base"))?;
        for (bank, range) in bank_ranges.iter().enumerate() {
            let src_start = usize::try_from(range.addr)
                .map_err(|_| KvPagingError::Overflow("host_seal_src_addr"))?;
            let src_end = src_start
                .checked_add(range.bytes)
                .ok_or(KvPagingError::Overflow("host_seal_src_end"))?;
            if src_end > dev.len() {
                return Err(KvPagingError::Rejected(format!(
                    "device {device_id} range {src_start}..{src_end} out of bounds ({})",
                    dev.len()
                )));
            }
            let dst_start = slot_base + bank * page_bytes;
            pool.storage[dst_start..dst_start + page_bytes]
                .copy_from_slice(&dev[src_start..src_end]);
        }
        Ok(())
    }

    fn execute_copy_fetch(
        pool: &HostVaultPool,
        slot: u32,
        device_id: i32,
        dst_ranges: &[(u32, DeviceRange)],
        device_backing: &HostDeviceBacking,
    ) -> Result<(), KvPagingError> {
        let dev_opt = device_backing.buffer_for_device(device_id, "fetch")?;
        if device_backing.is_metadata_only_mock() && pool.storage.is_empty() && dev_opt.is_none() {
            return Ok(());
        }
        if pool.storage.is_empty() {
            return Err(KvPagingError::Rejected(
                "HostDdr5Vault has no allocated host backing storage for fetch".into(),
            ));
        }
        let Some(dev) = dev_opt else {
            return Err(KvPagingError::Rejected(
                "HostDdr5Vault has no attached device_mem for fetch".into(),
            ));
        };
        let mut dev = dev.lock().unwrap_or_else(|e| e.into_inner());
        let page_bytes = pool.layout.page().page_bytes as usize;
        let slot_stride = page_bytes
            .checked_mul(pool.layout.group_banks() as usize)
            .ok_or(KvPagingError::Overflow("host_fetch_slot_stride"))?;
        let slot_base = (slot as usize)
            .checked_mul(slot_stride)
            .ok_or(KvPagingError::Overflow("host_fetch_slot_base"))?;
        for &(bank, range) in dst_ranges {
            let dst_start = usize::try_from(range.addr)
                .map_err(|_| KvPagingError::Overflow("host_fetch_dst_addr"))?;
            let dst_end = dst_start
                .checked_add(range.bytes)
                .ok_or(KvPagingError::Overflow("host_fetch_dst_end"))?;
            if dst_end > dev.len() {
                return Err(KvPagingError::Rejected(format!(
                    "device {device_id} destination {dst_start}..{dst_end} out of bounds ({})",
                    dev.len()
                )));
            }
            let src_start = slot_base + (bank as usize) * page_bytes;
            dev[dst_start..dst_end]
                .copy_from_slice(&pool.storage[src_start..src_start + page_bytes]);
        }
        Ok(())
    }
}

impl<E: CopyEngine, M> VaultHandle<E, M> for HostDdr5Vault {
    fn with_vault<R>(
        &mut self,
        _cache: &mut PrefixCache<E, M>,
        f: impl FnOnce(&mut dyn BackingVault) -> Result<R, KvPagingError>,
    ) -> Result<R, KvPagingError> {
        f(self)
    }
}

impl BackingVault for HostDdr5Vault {
    fn tier(&self) -> BackingTier {
        self.tier
    }

    fn health(&self) -> &TierHealth {
        &self.health
    }

    fn vault_count(&self) -> usize {
        self.pools.len()
    }

    fn vault_layout(&self, vault_id: u32) -> Result<KvVaultLayout, KvPagingError> {
        self.pools
            .get(vault_id as usize)
            .map(|p| p.layout)
            .ok_or(KvPagingError::UnknownVault { vault_id })
    }

    fn vault_geometry(&self, vault_id: u32) -> Result<VaultComponentGeometry, KvPagingError> {
        self.pools
            .get(vault_id as usize)
            .map(|p| p.geometry.clone())
            .ok_or(KvPagingError::UnknownVault { vault_id })
    }

    fn vault_capacity(&self, vault_id: u32) -> Result<u32, KvPagingError> {
        self.pools
            .get(vault_id as usize)
            .map(|p| p.slots.capacity)
            .ok_or(KvPagingError::UnknownVault { vault_id })
    }

    fn vault_free_slots(&self, vault_id: u32) -> Result<u32, KvPagingError> {
        self.pools
            .get(vault_id as usize)
            .map(|p| p.slots.free_len())
            .ok_or(KvPagingError::UnknownVault { vault_id })
    }

    fn destination_address_space(&self, device_id: u32) -> u64 {
        self.device_backing.destination_address_space(device_id)
    }

    fn reserve_slot(&mut self, vault_id: u32) -> Result<(u32, u64), KvPagingError> {
        if let TierHealth::Down { quiescent, reason } = &self.health {
            return Err(KvPagingError::TierDown {
                tier: self.tier,
                quiescent: *quiescent,
                reason: reason.clone(),
            });
        }
        let pool = self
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
        let pool = self
            .pools
            .get_mut(vault_id as usize)
            .ok_or(KvPagingError::UnknownVault { vault_id })?;
        pool.slots.release(vault_id, slot, generation)?;
        if pool.sealed_gen[slot as usize] == Some(generation) {
            pool.sealed_gen[slot as usize] = None;
        }
        Ok(())
    }

    fn submit_seal(&mut self, req: &VaultStoreReq) -> Result<BackingTicket, KvPagingError> {
        if let TierHealth::Down { quiescent, reason } = &self.health {
            return Err(KvPagingError::TierDown {
                tier: self.tier,
                quiescent: *quiescent,
                reason: reason.clone(),
            });
        }
        if let Some(reason) = self.take_reject_fault(req.vault_id) {
            return Err(KvPagingError::Rejected(reason));
        }
        let pool = self
            .pools
            .get(req.vault_id as usize)
            .ok_or(KvPagingError::UnknownVault {
                vault_id: req.vault_id,
            })?;
        // Validate slot bounds, live `in_use` reservation, exact reserved generation, bank count,
        // native page bytes, and attached device backing BEFORE enqueueing!
        let bytes = validate_seal_request(req.vault_id, pool.layout, &pool.slots, req)?;
        self.device_backing.validate_device(req.device_id)?;
        if let Some(prev) = pool.sealed_gen[req.slot as usize] {
            if req.generation <= prev {
                return Err(KvPagingError::Rejected(
                    "non-monotonic or already-sealed generation".into(),
                ));
            }
        }
        let (delay, fail) = self.take_delay_or_fail_fault(req.vault_id);
        let ticket_id = self.next_ticket_id;
        self.next_ticket_id = self
            .next_ticket_id
            .checked_add(1)
            .ok_or(KvPagingError::Overflow("host_ticket_id"))?;
        // Per #49110 & §4: producer_ready wait is NOT ready work and MUST NOT hold `Waiting`
        // until the CUDA producer event signals!
        self.tickets.insert(
            ticket_id,
            HostTicketState {
                vault_id: req.vault_id,
                slot: req.slot,
                generation: req.generation,
                device_id: req.device_id,
                kind: HostOpKind::Seal {
                    bank_ranges: req.bank_ranges.clone(),
                    producer_ready_token: req.producer_ready_token,
                    producer_signaled: false,
                },
                remaining_drives: delay,
                fail_on_complete: fail,
                waiting: None,
                credit: None,
                terminal: None,
            },
        );
        self.total_writes_submitted = self.total_writes_submitted.saturating_add(1);
        self.total_bytes_written = self.total_bytes_written.saturating_add(bytes);
        Ok(BackingTicket::Host(ticket_id))
    }

    fn submit_fetch(&mut self, req: &VaultFetchReq) -> Result<BackingTicket, KvPagingError> {
        if let TierHealth::Down { quiescent, reason } = &self.health {
            return Err(KvPagingError::TierDown {
                tier: self.tier,
                quiescent: *quiescent,
                reason: reason.clone(),
            });
        }
        if let Some(reason) = self.take_reject_fault(req.vault_id) {
            return Err(KvPagingError::Rejected(reason));
        }
        let pool = self
            .pools
            .get(req.vault_id as usize)
            .ok_or(KvPagingError::UnknownVault {
                vault_id: req.vault_id,
            })?;
        // Validate slot bounds, live reservation, exact generation, EXACT one-to-one bank
        // coverage (rejecting missing/duplicate/out-of-range banks), page size, disjoint
        // destinations, and attached device backing BEFORE enqueueing!
        let bytes = validate_fetch_request(req.vault_id, pool.layout, &pool.slots, req)?;
        self.device_backing.validate_device(req.device_id)?;
        if pool.sealed_gen[req.slot as usize] != Some(req.generation) {
            return Err(KvPagingError::Rejected(format!(
                "stale or unsealed slot {} (gen {}) in vault {}",
                req.slot, req.generation, req.vault_id
            )));
        }
        let (delay, fail) = self.take_delay_or_fail_fault(req.vault_id);
        let ticket_id = self.next_ticket_id;
        self.next_ticket_id = self
            .next_ticket_id
            .checked_add(1)
            .ok_or(KvPagingError::Overflow("host_ticket_id"))?;
        // Reads are immediately ready: register `Waiting` under `Class::Prefix` at submission.
        let waiting = self
            .port_budget
            .as_ref()
            .map(|b| b.waiting(Class::Prefix, req.device_id));
        self.tickets.insert(
            ticket_id,
            HostTicketState {
                vault_id: req.vault_id,
                slot: req.slot,
                generation: req.generation,
                device_id: req.device_id,
                kind: HostOpKind::Fetch {
                    dst_ranges: req.dst_ranges.clone(),
                },
                remaining_drives: delay,
                fail_on_complete: fail,
                waiting,
                credit: None,
                terminal: None,
            },
        );
        self.total_reads_submitted = self.total_reads_submitted.saturating_add(1);
        self.total_bytes_read = self.total_bytes_read.saturating_add(bytes);
        Ok(BackingTicket::Host(ticket_id))
    }

    fn drive(&mut self) -> Result<(), KvPagingError> {
        let ids: Vec<u64> = self.tickets.keys().copied().collect();
        let budget = self.port_budget.clone();
        for id in ids {
            let producer_ready = match self.tickets.get(&id).map(|t| &t.kind) {
                Some(HostOpKind::Seal {
                    producer_ready_token,
                    ..
                }) => self.is_producer_signaled(*producer_ready_token),
                _ => true,
            };
            let Some(t) = self.tickets.get_mut(&id) else {
                continue;
            };
            if t.terminal.is_some() {
                continue;
            }
            // For stores: do NOT announce `Waiting` or acquire a write credit until `producer_ready`
            // has signaled!
            if let HostOpKind::Seal {
                producer_signaled, ..
            } = &mut t.kind
            {
                if !*producer_signaled {
                    if !producer_ready {
                        continue;
                    }
                    *producer_signaled = true;
                    if let Some(b) = &budget {
                        t.waiting = Some(b.waiting_write(Class::Prefix, t.device_id));
                    }
                }
            }
            // Pace via attached `PortBudget` (`Class::Prefix`) when present.
            if let Some(b) = &budget {
                if t.credit.is_none() {
                    let acquired = match &t.kind {
                        HostOpKind::Seal { bank_ranges, .. } => {
                            b.try_write(Class::Prefix, t.device_id, bank_ranges.iter().map(|r| r.bytes).sum())
                        }
                        HostOpKind::Fetch { dst_ranges } => {
                            let req_bytes = dst_ranges
                                .iter()
                                .map(|(_, r)| r.bytes as u32)
                                .sum::<u32>()
                                .min(b.limits().chunk_bytes.min(u32::MAX as usize) as u32)
                                .max(1);
                            b.try_read(Class::Prefix, 0, t.device_id, req_bytes)
                        }
                    };
                    if let Some(credit) = acquired {
                        t.credit = Some(credit);
                    } else {
                        continue;
                    }
                }
            }
            if t.remaining_drives > 0 {
                t.remaining_drives -= 1;
                continue;
            }
            if let Some((quiescent, reason)) = t.fail_on_complete.take() {
                t.waiting = None;
                if quiescent {
                    t.credit = None;
                } else {
                    // Unproven drain: keep credit leaked and mark port unproven (exact #49110 contract!).
                    if let Some(b) = &budget {
                        b.unproven();
                    }
                    if let Some(credit) = t.credit.take() {
                        std::mem::forget(credit);
                    }
                    self.health = TierHealth::Down {
                        quiescent: false,
                        reason: reason.clone(),
                    };
                }
                t.terminal = Some(VaultStatus::Failed { quiescent, reason });
                continue;
            }
            // Execute real byte copy & complete, re-validating live reservation before writing.
            let pool = &mut self.pools[t.vault_id as usize];
            match &t.kind {
                HostOpKind::Seal { bank_ranges, .. } => {
                    let res = pool
                        .slots
                        .validate_reserved(t.vault_id, t.slot, t.generation)
                        .and_then(|()| {
                            Self::execute_copy_seal(
                                pool,
                                t.slot,
                                t.device_id,
                                bank_ranges,
                                &self.device_backing,
                            )
                        });
                    match res {
                        Ok(()) => {
                            pool.sealed_gen[t.slot as usize] = Some(t.generation);
                            t.waiting = None;
                            t.credit = None;
                            t.terminal = Some(VaultStatus::Sealed);
                        }
                        Err(err) => {
                            t.waiting = None;
                            t.credit = None;
                            t.terminal = Some(VaultStatus::Failed {
                                quiescent: true,
                                reason: err.to_string(),
                            });
                        }
                    }
                }
                HostOpKind::Fetch { dst_ranges } => {
                    let res = pool
                        .slots
                        .validate_reserved(t.vault_id, t.slot, t.generation)
                        .and_then(|()| {
                            if pool.sealed_gen[t.slot as usize] != Some(t.generation) {
                                Err(KvPagingError::Rejected(format!(
                                    "slot {} (gen {}) no longer sealed during fetch",
                                    t.slot, t.generation
                                )))
                            } else {
                                Self::execute_copy_fetch(
                                    pool,
                                    t.slot,
                                    t.device_id,
                                    dst_ranges,
                                    &self.device_backing,
                                )
                            }
                        });
                    match res {
                        Ok(()) => {
                            t.waiting = None;
                            t.credit = None;
                            t.terminal = Some(VaultStatus::CompleteGpuVisible);
                        }
                        Err(err) => {
                            t.waiting = None;
                            t.credit = None;
                            t.terminal = Some(VaultStatus::Failed {
                                quiescent: true,
                                reason: err.to_string(),
                            });
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn poll_ticket(&mut self, ticket: BackingTicket) -> VaultStatus {
        let BackingTicket::Host(id) = ticket else {
            return VaultStatus::Closed;
        };
        let is_ready = self
            .tickets
            .get(&id)
            .is_some_and(|t| t.terminal.is_some());
        if !is_ready {
            return if self.tickets.contains_key(&id) {
                VaultStatus::Pending
            } else {
                VaultStatus::Closed
            };
        }
        // Destructive terminal removal: second poll of the same ticket returns `VaultStatus::Closed`.
        self.tickets
            .remove(&id)
            .and_then(|t| t.terminal)
            .unwrap_or(VaultStatus::Closed)
    }

    fn has_pending_work(&self) -> bool {
        self.tickets.values().any(|t| t.terminal.is_none())
    }

    fn port_budget(&self) -> Option<Arc<PortBudget>> {
        self.port_budget.clone()
    }

    fn mark_down(&mut self, quiescent: bool, reason: String) {
        if self.health.is_active() {
            self.health = TierHealth::Down { quiescent, reason };
        }
    }
}
