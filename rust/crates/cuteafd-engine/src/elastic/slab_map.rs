//! Per-page border-safe slab mapping and slab-group lending/quarantine state for
//! [`ElasticVmmPool`](https://github.com/tpurtell/cuteafd/issues/1290).
//!
//! Contracts (RFC #1290 R2 §2):
//! - PR 5a/5b **fail closed** unless every elastic plane shares identical `page_bytes`.
//! - **Slab 0 of every plane is permanently `PinnedNonLendable`** (protects `0..pool.reserved()`
//!   and page-0 padding).
//! - Border pages (e.g. `399.6` pages per 16 MiB slab) are tracked via per-page covering counts
//!   `withheld_groups_per_page[p]: u8` and `quarantined_groups_per_page[p]: u8`:
//!   - Page `p` is withheld from `RefPagePool` on `0 -> 1`.
//!   - Page `p` is republished ONLY when `withheld_groups_per_page[p]` reaches `0` AND
//!     `quarantined_groups_per_page[p] == 0` (after synchronized zero-scrub!).
//! - `lent_reclaimable_halves()` counts distinct pages with `withheld > 0 && quarantined == 0`,
//!   preventing double-counting border pages across adjacent lent slab groups.
//! - Two sidecar helpers can cleanly share a single drained slab group via per-slab `SlabOwner`
//!   and `lent_slabs_in_group[g]`, keeping the group's pages (and borders) withheld until ALL
//!   slabs in group `g` return.

use crate::prefix::RefPagePool;
use std::collections::BTreeSet;
use std::ops::Range;
use thiserror::Error;

/// Minimum supported physical slab size (16 MiB).
pub const MIN_SLAB_BYTES: usize = 16 << 20;

/// Ownership of one physical 16 MiB slab `(plane, slab)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlabOwner {
    /// Slab 0 of every elastic plane: permanently pinned and never lendable.
    PinnedNonLendable,
    /// Resident in primary KV (`KvRw`, zero-scrubbed).
    Primary,
    /// Lent to sidecar slot `slot_id` (`SidecarRw`, primary KV VA backed by `DummyRo`).
    Sidecar(u32),
    /// Permanently quarantined (`QuarantinedDummyRo`); covering pages removed from `capacity()`.
    Quarantined,
}

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum SlabMapError {
    #[error("elastic VMM requires at least one elastic plane")]
    EmptyPlanes,
    #[error("plane_page_bytes length ({page_len}) != plane_bytes length ({bytes_len})")]
    PlaneCountMismatch { page_len: usize, bytes_len: usize },
    #[error("elastic VMM slab_bytes ({0}) must be >= 16 MiB and a multiple of 16 MiB")]
    InvalidSlabBytes(usize),
    #[error("mixed per-layer page_bytes unsupported in PR 5a/5b: plane {plane} has {actual} B vs plane 0 {expected} B")]
    MixedPageBytes {
        plane: usize,
        expected: usize,
        actual: usize,
    },
    #[error("elastic plane {plane} bytes ({actual}) must match plane 0 ({expected}) and be a multiple of slab_bytes ({slab_bytes})")]
    InvalidPlaneBytes {
        plane: usize,
        expected: usize,
        actual: usize,
        slab_bytes: usize,
    },
    #[error("elastic plane needs at least 2 slabs (slab 0 is permanently PinnedNonLendable), got {0}")]
    InsufficientSlabs(usize),
    #[error("invalid page_bytes ({page_bytes}) or total_pages ({total_pages}) for slab_bytes ({slab_bytes})")]
    InvalidPageGeometry {
        page_bytes: usize,
        total_pages: usize,
        slab_bytes: usize,
    },
    #[error("slab 0 of plane {plane} is permanently PinnedNonLendable")]
    SlabZeroPinned { plane: usize },
    #[error("slab ({plane}, {slab}) out of range")]
    SlabOutOfRange { plane: usize, slab: usize },
    #[error("duplicate slab ({plane}, {slab}) in operation")]
    DuplicateSlab { plane: usize, slab: usize },
    #[error("slab ({plane}, {slab}) has owner {actual:?}, expected {expected:?}")]
    UnexpectedOwner {
        plane: usize,
        slab: usize,
        expected: SlabOwner,
        actual: SlabOwner,
    },
    #[error("slab group {group} is quarantined and cannot lend additional slabs")]
    GroupQuarantined { group: usize },
    #[error("page {page} in slab group {group} is not free/lendable (refs={refs}, reserved={reserved})")]
    PageNotLendable {
        group: usize,
        page: u32,
        refs: u32,
        reserved: usize,
    },
    #[error("per-page covering group count overflow at page {page}")]
    CoveringCountOverflow { page: usize },
}

/// Border-safe slab-group-to-page map over `1..R` uniform-`page_bytes` elastic KV planes.
#[derive(Debug, Clone)]
pub struct SlabMap {
    planes: usize,
    slabs_per_plane: usize,
    slab_bytes: usize,
    page_bytes: usize,
    total_pages: usize,
    reserved_pages: usize,
    /// Per-slab ownership: `owners[plane][slab]`.
    owners: Vec<Vec<SlabOwner>>,
    /// Number of slabs in group `g` currently lent to any sidecar (`0..=planes`).
    lent_slabs_in_group: Vec<u32>,
    /// Number of slabs in group `g` currently permanently quarantined (`0..=planes`).
    quarantined_slabs_in_group: Vec<u32>,
    /// Per-page count of currently withheld (lent OR quarantined) slab groups covering page `p`.
    withheld_groups_per_page: Vec<u8>,
    /// Per-page count of currently quarantined slab groups covering page `p`.
    quarantined_groups_per_page: Vec<u8>,
}

impl SlabMap {
    /// Build a uniform-`page_bytes` slab map, failing closed on mixed `page_bytes` across planes,
    /// `< 16 MiB` slabs, misaligned plane sizes, or `< 2` slabs per plane.
    pub fn new(
        plane_page_bytes: &[usize],
        plane_bytes: &[usize],
        slab_bytes: usize,
        total_pages: usize,
        reserved_pages: usize,
    ) -> Result<Self, SlabMapError> {
        if plane_page_bytes.is_empty() {
            return Err(SlabMapError::EmptyPlanes);
        }
        if plane_page_bytes.len() != plane_bytes.len() {
            return Err(SlabMapError::PlaneCountMismatch {
                page_len: plane_page_bytes.len(),
                bytes_len: plane_bytes.len(),
            });
        }
        if slab_bytes < MIN_SLAB_BYTES || slab_bytes % MIN_SLAB_BYTES != 0 {
            return Err(SlabMapError::InvalidSlabBytes(slab_bytes));
        }

        let page_bytes = plane_page_bytes[0];
        if page_bytes == 0 || total_pages == 0 || page_bytes > 128 * slab_bytes {
            return Err(SlabMapError::InvalidPageGeometry {
                page_bytes,
                total_pages,
                slab_bytes,
            });
        }
        for (plane, &pb) in plane_page_bytes.iter().enumerate().skip(1) {
            if pb != page_bytes {
                return Err(SlabMapError::MixedPageBytes {
                    plane,
                    expected: page_bytes,
                    actual: pb,
                });
            }
        }

        let expected_plane_bytes = plane_bytes[0];
        if expected_plane_bytes == 0 || expected_plane_bytes % slab_bytes != 0 {
            return Err(SlabMapError::InvalidPlaneBytes {
                plane: 0,
                expected: expected_plane_bytes,
                actual: expected_plane_bytes,
                slab_bytes,
            });
        }
        for (plane, &bytes) in plane_bytes.iter().enumerate().skip(1) {
            if bytes != expected_plane_bytes || bytes % slab_bytes != 0 {
                return Err(SlabMapError::InvalidPlaneBytes {
                    plane,
                    expected: expected_plane_bytes,
                    actual: bytes,
                    slab_bytes,
                });
            }
        }

        let slabs_per_plane = expected_plane_bytes / slab_bytes;
        if slabs_per_plane < 2 {
            return Err(SlabMapError::InsufficientSlabs(slabs_per_plane));
        }
        if total_pages.saturating_mul(page_bytes) > expected_plane_bytes {
            return Err(SlabMapError::InvalidPageGeometry {
                page_bytes,
                total_pages,
                slab_bytes,
            });
        }

        let planes = plane_bytes.len();
        let mut owners = Vec::with_capacity(planes);
        for _ in 0..planes {
            let mut row = vec![SlabOwner::Primary; slabs_per_plane];
            // Slab 0 is permanently PinnedNonLendable across every elastic plane.
            row[0] = SlabOwner::PinnedNonLendable;
            owners.push(row);
        }

        Ok(Self {
            planes,
            slabs_per_plane,
            slab_bytes,
            page_bytes,
            total_pages,
            reserved_pages,
            owners,
            lent_slabs_in_group: vec![0; slabs_per_plane],
            quarantined_slabs_in_group: vec![0; slabs_per_plane],
            withheld_groups_per_page: vec![0; total_pages],
            quarantined_groups_per_page: vec![0; total_pages],
        })
    }

    pub fn planes(&self) -> usize {
        self.planes
    }

    pub fn slabs_per_plane(&self) -> usize {
        self.slabs_per_plane
    }

    pub fn slab_bytes(&self) -> usize {
        self.slab_bytes
    }

    pub fn page_bytes(&self) -> usize {
        self.page_bytes
    }

    pub fn total_pages(&self) -> usize {
        self.total_pages
    }

    pub fn owner(&self, plane: usize, slab: usize) -> Option<SlabOwner> {
        self.owners.get(plane).and_then(|p| p.get(slab)).copied()
    }

    pub fn lent_slabs_in_group(&self, group: usize) -> u32 {
        self.lent_slabs_in_group[group]
    }

    pub fn quarantined_slabs_in_group(&self, group: usize) -> u32 {
        self.quarantined_slabs_in_group[group]
    }

    pub fn withheld_groups_for_page(&self, page: usize) -> u8 {
        self.withheld_groups_per_page[page]
    }

    pub fn quarantined_groups_for_page(&self, page: usize) -> u8 {
        self.quarantined_groups_per_page[page]
    }

    /// Exact half-open page range `P(group)` whose byte interval overlaps slab `group`.
    /// When `slab_bytes % page_bytes != 0`, adjacent groups share border pages!
    pub fn pages_in_group(&self, group: usize) -> Range<usize> {
        debug_assert!(group < self.slabs_per_plane);
        let start_byte = group * self.slab_bytes;
        let end_byte = (group + 1) * self.slab_bytes;
        let first = (start_byte / self.page_bytes).min(self.total_pages);
        let end_excl = end_byte.div_ceil(self.page_bytes).min(self.total_pages);
        first..end_excl
    }

    pub fn group_is_withheld(&self, group: usize) -> bool {
        self.lent_slabs_in_group[group] > 0 || self.quarantined_slabs_in_group[group] > 0
    }

    pub fn group_is_quarantined(&self, group: usize) -> bool {
        self.quarantined_slabs_in_group[group] > 0
    }

    /// Total physical bytes across all elastic planes (including slab 0).
    pub fn total_physical_kv_bytes(&self) -> u64 {
        (self.planes as u64) * (self.slabs_per_plane as u64) * (self.slab_bytes as u64)
    }

    /// Maximum lendable bytes (excluding permanently pinned slab 0 of every plane).
    pub fn max_lendable_bytes(&self) -> u64 {
        (self.planes as u64)
            * (self.slabs_per_plane.saturating_sub(1) as u64)
            * (self.slab_bytes as u64)
    }

    /// Physical bytes currently lent to `slot_id`.
    pub fn lent_bytes_for_sidecar(&self, slot_id: u32) -> u64 {
        let count: usize = self
            .owners
            .iter()
            .flatten()
            .filter(|&&o| o == SlabOwner::Sidecar(slot_id))
            .count();
        (count as u64) * (self.slab_bytes as u64)
    }

    /// Slabs currently owned by `slot_id`.
    pub fn sidecar_slabs(&self, slot_id: u32) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        for (plane, row) in self.owners.iter().enumerate() {
            for (slab, &owner) in row.iter().enumerate() {
                if owner == SlabOwner::Sidecar(slot_id) {
                    out.push((plane, slab));
                }
            }
        }
        out
    }

    /// Physical bytes currently permanently quarantined across all planes.
    pub fn quarantined_slab_bytes(&self) -> u64 {
        let count: usize = self
            .owners
            .iter()
            .flatten()
            .filter(|&&o| o == SlabOwner::Quarantined)
            .count();
        (count as u64) * (self.slab_bytes as u64)
    }

    /// Deduplicated count of distinct reclaimable lent pages (border pages covered by two
    /// adjacent lent groups are counted EXACTLY ONCE; quarantined pages are excluded).
    pub fn lent_reclaimable_halves(&self) -> [usize; 2] {
        let count = self
            .withheld_groups_per_page
            .iter()
            .zip(self.quarantined_groups_per_page.iter())
            .filter(|&(&w, &q)| w > 0 && q == 0)
            .count();
        [count, 0]
    }

    /// Deduplicated count of distinct permanently quarantined pages.
    pub fn quarantined_pages_halves(&self) -> [usize; 2] {
        let count = self
            .quarantined_groups_per_page
            .iter()
            .filter(|&&q| q > 0)
            .count();
        [count, 0]
    }

    /// Whether slab group `group` can supply additional Primary slabs right now.
    pub fn group_can_supply_slabs(&self, group: usize, pool: &RefPagePool) -> bool {
        if group == 0 || group >= self.slabs_per_plane || self.group_is_quarantined(group) {
            return false;
        }
        let available_primary = self.planes - (self.lent_slabs_in_group[group] as usize);
        if available_primary == 0 {
            return false;
        }
        if self.lent_slabs_in_group[group] > 0 {
            // Already drained & withheld by another helper sharing this group!
            return true;
        }
        for page in self.pages_in_group(group) {
            if page < self.reserved_pages.max(pool.reserved()) {
                return false;
            }
            if pool.refs(page as u32) != 0 || pool.is_quarantined(page as u32) {
                return false;
            }
        }
        true
    }

    /// Choose `needed_slabs` `(plane, slab)` pairs to lend without violating slab 0 pinning,
    /// quarantined groups, live page references, or `min_remaining_free_pages`.
    /// Prefers already-drained partially-lent groups first (sharing a drained group between
    /// helpers with 0 extra withheld pages), then highest group index down to 1.
    pub fn select_slabs_to_lend(
        &self,
        needed_slabs: usize,
        pool: &RefPagePool,
        min_remaining_free_pages: usize,
    ) -> Option<Vec<(usize, usize)>> {
        if needed_slabs == 0 {
            return Some(Vec::new());
        }
        let mut chosen = Vec::with_capacity(needed_slabs);
        let mut newly_withheld_pages = BTreeSet::<usize>::new();

        // Pass 1: Share already-drained partially-lent groups first (zero extra page loss!).
        for group in (1..self.slabs_per_plane).rev() {
            if chosen.len() == needed_slabs {
                break;
            }
            if self.lent_slabs_in_group[group] == 0 || self.group_is_quarantined(group) {
                continue;
            }
            for plane in 0..self.planes {
                if chosen.len() == needed_slabs {
                    break;
                }
                if self.owners[plane][group] == SlabOwner::Primary {
                    chosen.push((plane, group));
                }
            }
        }

        // Pass 2: Drain fresh unwithheld groups from highest group index down to 1.
        for group in (1..self.slabs_per_plane).rev() {
            if chosen.len() == needed_slabs {
                break;
            }
            if self.lent_slabs_in_group[group] > 0 || !self.group_can_supply_slabs(group, pool) {
                continue;
            }
            let extra_pages: Vec<usize> = self
                .pages_in_group(group)
                .filter(|&p| {
                    self.withheld_groups_per_page[p] == 0 && !newly_withheld_pages.contains(&p)
                })
                .collect();
            let projected_withheld = newly_withheld_pages.len() + extra_pages.len();
            if pool.free() < min_remaining_free_pages + projected_withheld {
                continue;
            }
            newly_withheld_pages.extend(extra_pages);
            for plane in 0..self.planes {
                if chosen.len() == needed_slabs {
                    break;
                }
                if self.owners[plane][group] == SlabOwner::Primary {
                    chosen.push((plane, group));
                }
            }
        }

        (chosen.len() == needed_slabs).then_some(chosen)
    }

    /// Record lending `slabs` to `slot_id` and withhold any newly covered primary KV pages
    /// (`withheld_groups_per_page[p]: 0 -> 1`) from `pool`.
    pub fn commit_lend(
        &mut self,
        slot_id: u32,
        slabs: &[(usize, usize)],
        pool: &mut RefPagePool,
    ) -> Result<Vec<u32>, SlabMapError> {
        let mut seen = BTreeSet::new();
        let mut groups_touched = BTreeSet::new();
        for &(plane, slab) in slabs {
            if plane >= self.planes || slab >= self.slabs_per_plane {
                return Err(SlabMapError::SlabOutOfRange { plane, slab });
            }
            if slab == 0 {
                return Err(SlabMapError::SlabZeroPinned { plane });
            }
            if !seen.insert((plane, slab)) {
                return Err(SlabMapError::DuplicateSlab { plane, slab });
            }
            let actual = self.owners[plane][slab];
            if actual != SlabOwner::Primary {
                return Err(SlabMapError::UnexpectedOwner {
                    plane,
                    slab,
                    expected: SlabOwner::Primary,
                    actual,
                });
            }
            if self.group_is_quarantined(slab) {
                return Err(SlabMapError::GroupQuarantined { group: slab });
            }
            groups_touched.insert(slab);
        }

        // Validate every newly-drained group's pages are free and unreserved before mutating.
        let min_reserved = self.reserved_pages.max(pool.reserved());
        for &group in &groups_touched {
            if self.group_is_withheld(group) {
                continue;
            }
            for page in self.pages_in_group(group) {
                let refs = pool.refs(page as u32);
                if page < min_reserved || refs != 0 || pool.is_quarantined(page as u32) {
                    return Err(SlabMapError::PageNotLendable {
                        group,
                        page: page as u32,
                        refs,
                        reserved: min_reserved,
                    });
                }
            }
        }

        // Pre-validate covering counts won't overflow u8.
        let mut newly_withheld_groups = Vec::new();
        for &group in &groups_touched {
            if !self.group_is_withheld(group) {
                newly_withheld_groups.push(group);
            }
        }
        let mut pending_increments = std::collections::BTreeMap::<usize, u8>::new();
        for &group in &newly_withheld_groups {
            for page in self.pages_in_group(group) {
                let inc = pending_increments.entry(page).or_insert(0);
                *inc = inc
                    .checked_add(1)
                    .ok_or(SlabMapError::CoveringCountOverflow { page })?;
                if self.withheld_groups_per_page[page].checked_add(*inc).is_none() {
                    return Err(SlabMapError::CoveringCountOverflow { page });
                }
            }
        }

        // Commit slab ownership and group counts.
        for &(plane, slab) in slabs {
            self.owners[plane][slab] = SlabOwner::Sidecar(slot_id);
            self.lent_slabs_in_group[slab] += 1;
        }

        // Update per-page covering counts and withhold pages transitioning 0 -> >0.
        let mut to_withhold = Vec::new();
        for (page, inc) in pending_increments {
            let prev = self.withheld_groups_per_page[page];
            self.withheld_groups_per_page[page] = prev + inc;
            if prev == 0 && self.quarantined_groups_per_page[page] == 0 {
                to_withhold.push(page as u32);
            }
        }
        pool.withhold_pages(&to_withhold);
        Ok(to_withhold)
    }

    /// Record reclaiming `slabs` from `slot_id` AFTER zero-scrub synchronization has succeeded,
    /// republishing page `p` to `pool` ONLY when `withheld_groups_per_page[p]` reaches `0` AND
    /// `quarantined_groups_per_page[p] == 0`.
    pub fn commit_reclaim(
        &mut self,
        slot_id: u32,
        slabs: &[(usize, usize)],
        pool: &mut RefPagePool,
    ) -> Result<Vec<u32>, SlabMapError> {
        let mut seen = BTreeSet::new();
        let mut groups_touched = BTreeSet::new();
        for &(plane, slab) in slabs {
            if plane >= self.planes || slab >= self.slabs_per_plane {
                return Err(SlabMapError::SlabOutOfRange { plane, slab });
            }
            if !seen.insert((plane, slab)) {
                return Err(SlabMapError::DuplicateSlab { plane, slab });
            }
            let actual = self.owners[plane][slab];
            if actual != SlabOwner::Sidecar(slot_id) {
                return Err(SlabMapError::UnexpectedOwner {
                    plane,
                    slab,
                    expected: SlabOwner::Sidecar(slot_id),
                    actual,
                });
            }
            groups_touched.insert(slab);
        }

        let mut was_withheld = Vec::with_capacity(groups_touched.len());
        for &group in &groups_touched {
            was_withheld.push((group, self.group_is_withheld(group)));
        }

        for &(plane, slab) in slabs {
            self.owners[plane][slab] = SlabOwner::Primary;
            self.lent_slabs_in_group[slab] -= 1;
        }

        let mut republished = Vec::new();
        for (group, before) in was_withheld {
            let after = self.group_is_withheld(group);
            if before && !after {
                for page in self.pages_in_group(group) {
                    debug_assert!(self.withheld_groups_per_page[page] > 0);
                    self.withheld_groups_per_page[page] -= 1;
                    if self.withheld_groups_per_page[page] == 0
                        && self.quarantined_groups_per_page[page] == 0
                    {
                        republished.push(page as u32);
                    }
                }
            }
        }
        pool.republish_pages(&republished);
        Ok(republished)
    }

    /// Permanently quarantine `slabs`, immediately deducting all newly quarantined covering pages
    /// from `pool.capacity()` and removing them from `lent_reclaimable_halves()`.
    pub fn quarantine_slabs(
        &mut self,
        slabs: &[(usize, usize)],
        pool: &mut RefPagePool,
    ) -> Result<Vec<u32>, SlabMapError> {
        let mut seen = BTreeSet::new();
        let mut groups_touched = BTreeSet::new();
        for &(plane, slab) in slabs {
            if plane >= self.planes || slab >= self.slabs_per_plane {
                return Err(SlabMapError::SlabOutOfRange { plane, slab });
            }
            if slab == 0 {
                return Err(SlabMapError::SlabZeroPinned { plane });
            }
            if !seen.insert((plane, slab)) {
                return Err(SlabMapError::DuplicateSlab { plane, slab });
            }
            groups_touched.insert(slab);
        }

        let mut group_before = Vec::with_capacity(groups_touched.len());
        for &group in &groups_touched {
            group_before.push((
                group,
                self.group_is_withheld(group),
                self.group_is_quarantined(group),
            ));
        }

        for &(plane, slab) in slabs {
            match self.owners[plane][slab] {
                SlabOwner::Quarantined => continue,
                SlabOwner::Sidecar(_) => {
                    self.lent_slabs_in_group[slab] -= 1;
                    self.quarantined_slabs_in_group[slab] += 1;
                    self.owners[plane][slab] = SlabOwner::Quarantined;
                }
                SlabOwner::Primary => {
                    self.quarantined_slabs_in_group[slab] += 1;
                    self.owners[plane][slab] = SlabOwner::Quarantined;
                }
                SlabOwner::PinnedNonLendable => {
                    return Err(SlabMapError::SlabZeroPinned { plane });
                }
            }
        }

        let mut newly_quarantined = Vec::new();
        for (group, was_withheld, was_quarantined) in group_before {
            if !was_withheld && self.group_is_withheld(group) {
                for page in self.pages_in_group(group) {
                    self.withheld_groups_per_page[page] = self.withheld_groups_per_page[page]
                        .checked_add(1)
                        .ok_or(SlabMapError::CoveringCountOverflow { page })?;
                }
            }
            if !was_quarantined && self.group_is_quarantined(group) {
                for page in self.pages_in_group(group) {
                    let prev = self.quarantined_groups_per_page[page];
                    self.quarantined_groups_per_page[page] = prev
                        .checked_add(1)
                        .ok_or(SlabMapError::CoveringCountOverflow { page })?;
                    if prev == 0 {
                        newly_quarantined.push(page as u32);
                    }
                }
            }
        }
        pool.quarantine_pages(&newly_quarantined);
        Ok(newly_quarantined)
    }
}
