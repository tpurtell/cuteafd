//! Units: what the prefix cache hands out and shares. An indexer has one key for every 4 tokens and 64 keys on a page, so
//! an index page spans 256 tokens, four record pages. A unit is those four record pages and that index page under one id,
//! in every MLA layer of every GPU. A sequence's `n`-th unit holds its tokens `256 * n..`.
//!
//! A rejected row may have written a key. Nobody selects it, because a row selects among the complete blocks in front of
//! itself, and the row that completes the block for good writes it again.
use anyhow::{ensure, Context, Result};
use cuteafd_loader_ling33::families::ling33::cache::{INDEX_POOLS_PER_PAGE, INDEX_RATIO, INDEX_TOKENS_PER_PAGE, PAGE_ROWS};
use std::{cell::Cell, ops::Range};

/// Tokens of a unit.
pub const UNIT_ROWS: usize = INDEX_TOKENS_PER_PAGE;
/// Record pages of a unit.
pub const UNIT_PAGES: usize = UNIT_ROWS / PAGE_ROWS;

/// Complete blocks of a sequence of `tokens` tokens.
pub const fn blocks(tokens: usize) -> usize { tokens / INDEX_RATIO }

/// Index pages that hold the complete blocks of `tokens` tokens.
pub const fn pages(tokens: usize) -> usize { blocks(tokens).div_ceil(INDEX_POOLS_PER_PAGE) }

/// Units that hold `tokens` tokens.
pub const fn units(tokens: usize) -> usize { tokens.div_ceil(UNIT_ROWS) }

/// The record page of a sequence's `page`-th 64 tokens.
pub fn record_page(units: &[u32], page: usize) -> u32 { units[page / UNIT_PAGES] * UNIT_PAGES as u32 + (page % UNIT_PAGES) as u32 }

/// For every index page the place it has in its sequence, as `ling33_index_expand` reads it. Sequences that share a unit
/// have it in the same place.
pub struct IndexTable {
    /// One entry more than there are units, for the page that takes the rows that fill a step up.
    logical: Vec<i32>,
    units: usize,
    /// Whether `logical` has changed since [`Self::uploaded`].
    stale: Cell<bool>,
}

impl IndexTable {
    /// `units` units with the ids `0..units`, in a table of `entries` on the GPUs.
    pub fn new(units: usize, entries: usize) -> Result<Self> {
        // A launch addresses keys in 32 bits.
        ensure!(units < entries && entries < i32::MAX as usize / INDEX_POOLS_PER_PAGE, "Ling-3.3 has {units} units in a table of {entries} index pages");
        Ok(Self { logical: vec![0; entries], units, stale: Cell::new(true) })
    }

    /// `units` are a sequence's, from its `first`-th on.
    pub fn bind(&mut self, first: usize, units: &[u32]) -> Result<()> {
        for (place, &unit) in (first..).zip(units) {
            let entry = self.logical.get_mut(unit as usize).filter(|_| (unit as usize) < self.units)
                .with_context(|| format!("Ling-3.3 has no unit {unit}"))?;
            let place = i32::try_from(place)?;
            if *entry != place { self.stale.set(true); }
            *entry = place;
        }
        Ok(())
    }

    /// An error unless the units `range` of a sequence are bound in their places: a step must not write keys that the
    /// expansion would look up elsewhere.
    pub fn check(&self, units: &[u32], range: Range<usize>) -> Result<()> {
        for place in range {
            let unit = *units.get(place).with_context(|| format!("a Ling-3.3 sequence has no unit {place}"))?;
            ensure!(self.logical.get(unit as usize).is_some_and(|&entry| entry as usize == place),
                "Ling-3.3 unit {unit} is not bound as a sequence's unit {place}");
        }
        Ok(())
    }

    /// The table of all pages if a GPU's copy is out of date.
    pub fn changed(&self) -> Option<&[i32]> { self.stale.get().then_some(&self.logical) }

    /// Every GPU has the table as it is now.
    pub fn uploaded(&self) { self.stale.set(false); }
}

#[cfg(test)]
#[path = "pools_tests.rs"]
mod tests;
