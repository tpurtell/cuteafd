//! Ling-3.3-flash in the prefix cache, whose pages are this family's units ([`super::pools`]). What a sequence has left
//! behind is more than its units: recurrent states, convolution tails and open blocks. Until a snapshot holds all of them
//! (#1399) none is taken, and every request is computed in full.
use super::{engine::Engine, owners::Owner, pools::{IndexTable, UNIT_PAGES, UNIT_ROWS}, scheduler::{Placement, Sizes, Snapshots}};
use crate::shared::prefix::{HostCopyEngine, PrefixArgs};
use anyhow::{ensure, Result};
use cuteafd_core::{concurrency::AUTO_ENTRIES, prefix::OpenPageRows};
use cuteafd_engine::prefix::{BoxError, FamilyLayout, MarkSlot, MarkStore, PageOwners, PrefixCache, PrefixConfig, PrefixFamily, ReuseRule, TailCopy};
use cuteafd_hostcache::copy::DeviceRange;
use std::{cell::RefCell, rc::Rc};

const NO_SNAPSHOTS: &str = "Ling-3.3-flash keeps no prefix snapshots yet (#1399)";

/// The cache's knobs as this family runs them: left alone they mean no cache, and a number of entries asks for one
/// that is not there.
pub fn resolve(args: &PrefixArgs) -> Result<PrefixArgs> {
    ensure!(matches!(args.prefix_cache_entries, 0 | AUTO_ENTRIES),
        "--prefix-cache-entries {}: {NO_SNAPSHOTS}; leave it out or set it to 0", args.prefix_cache_entries);
    Ok(PrefixArgs { prefix_cache_entries: 0, ..args.clone() })
}

/// The units of the requests, and nothing of any earlier one.
pub struct Recomputed {
    layout: FamilyLayout,
    table: Rc<RefCell<IndexTable>>,
}

impl Recomputed {
    /// `units` units, each of `unit_bytes` over all MLA layers of all GPUs. `table` is the one the steps upload.
    pub fn new(units: usize, unit_bytes: usize, table: Rc<RefCell<IndexTable>>) -> Self {
        Self { layout: FamilyLayout { page_rows: UNIT_ROWS, pages: units, page_bytes: unit_bytes, mark_bytes: 0, draft_bytes: 0, draft_page_bytes: 0,
            rule: ReuseRule::EXACT, mark_store: MarkStore::Arena, page_owners: PageOwners::Uniform, open_page: OpenPageRows::NoBmsPages }, table }
    }

    /// A cache that hands out pages and keeps none.
    pub fn cache<'a>(&self, args: &PrefixArgs) -> Result<PrefixCache<HostCopyEngine<'a>, ()>> {
        let args = resolve(args)?;
        let config = PrefixConfig { entries: args.prefix_cache_entries, mark_slots: 0, keep_logits: false, min_tokens: args.prefix_cache_min_tokens };
        Ok(PrefixCache::new(self.layout, config, None)?)
    }
}

impl PrefixFamily for Recomputed {
    type Placement = Placement;

    fn layout(&self) -> FamilyLayout { self.layout }
    fn pages<'p>(&self, placement: &'p Placement) -> &'p [u32] { &placement.pages }

    fn extend_pages(&self, placement: &mut Placement, pages: &[u32]) -> Result<(), BoxError> {
        // Nothing has written the new units, so no queued work looks their index pages up in another place.
        self.table.borrow_mut().bind(placement.pages.len(), pages)?;
        placement.pages.extend_from_slice(pages);
        Ok(())
    }

    fn commit_point(&self, placement: &Placement) -> usize { placement.len }
    fn capture(&self, _: MarkSlot, _: &Placement, _: usize) -> Result<(), BoxError> { Err(NO_SNAPSHOTS.into()) }

    fn restore(&self, mark: Option<MarkSlot>, placement: &mut Placement, len: usize) -> Result<(), BoxError> {
        if mark.is_some() || len > 0 { return Err(NO_SNAPSHOTS.into()); }
        placement.len = 0;
        Ok(())
    }

    fn copy_rows(&self, _: TailCopy) -> Result<(), BoxError> { Err(NO_SNAPSHOTS.into()) }
    /// Nothing is copied, and the steps of a GPU are ordered on its one stream.
    fn drain(&self) -> Result<(), BoxError> { Ok(()) }
    fn page_segments(&self, _: u32) -> Vec<DeviceRange> { Vec::new() }
    fn mark_segments(&self, _: MarkSlot) -> Vec<DeviceRange> { Vec::new() }
}

/// A deployment without snapshots.
pub struct Recompute;

impl<'a> Snapshots<'a> for Recompute {
    type Family = Recomputed;

    fn open(&self, engine: &Engine<'a>, table: Rc<RefCell<IndexTable>>, sizes: &Sizes, args: &PrefixArgs, _: usize)
        -> Result<(Recomputed, PrefixCache<HostCopyEngine<'a>, ()>, Vec<Owner>)> {
        // The plan would charge them, and the check at Ready would miss them.
        ensure!(sizes.marks == 0, "{NO_SNAPSHOTS}, and its plan has {} on the cards", sizes.marks);
        let unit = |gpu: &super::engine::Gpu<'_>| UNIT_PAGES * gpu.cache.layout.page_stride() + gpu.cache.layout.index_page_stride();
        let family = Recomputed::new(engine.layout.units(), engine.gpus.iter().map(unit).sum(), table);
        let cache = family.cache(args)?;
        Ok((family, cache, Vec::new()))
    }
}

#[cfg(test)]
#[path = "prefix_tests.rs"]
pub(super) mod tests;
