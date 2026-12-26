//! Who holds which index page. An indexer has one key for every 4 tokens; 64 keys lie on a page, and all MLA layers
//! of a GPU use the same page ids. A sequence takes pages as its blocks fill and gives back those past its end when
//! rows are rejected.
//!
//! A rejected row may have written a key. Nobody selects it, because a row selects among the complete blocks in front of
//! itself, and the row that completes the block for good writes it again.
use anyhow::{ensure, Context, Result};
use cuteafd_loader_ling33::families::ling33::cache::{INDEX_POOLS_PER_PAGE, INDEX_RATIO};
use std::cell::Cell;

/// Complete blocks of a sequence of `tokens` tokens.
pub const fn blocks(tokens: usize) -> usize { tokens / INDEX_RATIO }

/// Index pages that hold the complete blocks of `tokens` tokens.
pub const fn pages(tokens: usize) -> usize { blocks(tokens).div_ceil(INDEX_POOLS_PER_PAGE) }

#[derive(Debug, Default, Clone)]
struct Sequence {
    /// Page `n` holds the blocks `64 * n..`.
    pages: Vec<u32>,
    /// Tokens written or reserved so far.
    end: usize,
    /// Tokens in front of the last reservation, which are final.
    floor: usize,
}

/// The index pages of every sequence, by request slot.
pub struct IndexPool {
    free: Vec<u32>,
    sequences: Vec<Sequence>,
    /// For every page the place it has in its sequence, as `ling33_index_expand` reads it. Free pages keep their last one.
    logical: Vec<i32>,
    /// Whether `logical` has changed since [`Self::uploaded`].
    stale: Cell<bool>,
}

impl IndexPool {
    /// `pages` pages with the ids `0..pages`; the one after them takes the rows that fill a step up.
    pub fn new(slots: usize, pages: usize) -> Result<Self> {
        let end = u32::try_from(pages)?;
        // A launch addresses keys in 32 bits.
        ensure!(pages < i32::MAX as usize / INDEX_POOLS_PER_PAGE, "Ling-3.3 index page {pages} is past the 32-bit key slots");
        // Handed out from the back, so in ascending order at first.
        Ok(Self { free: (0..end).rev().collect(), sequences: vec![Sequence::default(); slots], logical: vec![0; pages + 1], stale: Cell::new(true) })
    }

    fn sequence(&self, slot: usize) -> Result<&Sequence> {
        self.sequences.get(slot).with_context(|| format!("Ling-3.3 has no request slot {slot}"))
    }

    /// Makes room for the keys of the tokens `start..start + rows`, which follow the last ones. On an error nothing has
    /// changed.
    pub fn reserve(&mut self, slot: usize, start: usize, rows: usize) -> Result<()> {
        let sequence = self.sequence(slot)?;
        ensure!(rows > 0 && start == sequence.end, "Ling-3.3 index of slot {slot} ends at {}, not {start}", sequence.end);
        let wanted = pages(start + rows).saturating_sub(sequence.pages.len());
        ensure!(wanted <= self.free.len(), "Ling-3.3 index pool has {} pages for {wanted}", self.free.len());
        let sequence = &mut self.sequences[slot];
        for _ in 0..wanted {
            let page = self.free.pop().expect("counted above");
            self.logical[page as usize] = sequence.pages.len() as i32;
            sequence.pages.push(page);
        }
        if wanted > 0 { self.stale.set(true); }
        (sequence.floor, sequence.end) = (start, start + rows);
        Ok(())
    }

    /// The sequence now ends at `len`: rows past it were rejected.
    pub fn commit(&mut self, slot: usize, len: usize) -> Result<()> {
        let sequence = self.sequence(slot)?;
        ensure!((sequence.floor..=sequence.end).contains(&len),
            "Ling-3.3 index of slot {slot} cannot end at {len}: tokens {}..{} were reserved", sequence.floor, sequence.end);
        self.keep(slot, len);
        Ok(())
    }

    fn keep(&mut self, slot: usize, len: usize) {
        let sequence = &mut self.sequences[slot];
        // In ascending order again for the next one.
        self.free.extend(sequence.pages.drain(pages(len)..).rev());
        (sequence.floor, sequence.end) = (len, len);
    }

    /// Gives every page of the slot back. The caller has drained or ordered the work that still reads them.
    pub fn release(&mut self, slot: usize) -> Result<()> {
        self.sequence(slot)?;
        self.keep(slot, 0);
        Ok(())
    }

    /// Pages for a sequence that a snapshot continues at `len`: those of [`Self::pages`], still to be filled.
    pub fn restore(&mut self, slot: usize, len: usize) -> Result<()> {
        self.release(slot)?;
        if len > 0 { self.reserve(slot, 0, len)?; }
        self.sequences[slot].floor = len;
        Ok(())
    }

    /// The pages of a slot in the order of its blocks.
    pub fn pages(&self, slot: usize) -> Result<&[u32]> { Ok(&self.sequence(slot)?.pages) }

    pub fn len(&self, slot: usize) -> Result<usize> { Ok(self.sequence(slot)?.end) }

    pub fn free(&self) -> usize { self.free.len() }

    /// The table of all pages if a GPU's copy is out of date.
    pub fn changed(&self) -> Option<&[i32]> { self.stale.get().then_some(&self.logical) }

    /// Every GPU has the table as it is now.
    pub fn uploaded(&self) { self.stale.set(false); }

    /// Entries of the table on a GPU.
    pub fn table_entries(&self) -> usize { self.logical.len() }
}

#[cfg(test)]
#[path = "pools_tests.rs"]
mod tests;
