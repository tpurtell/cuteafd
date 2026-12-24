//! Who holds which window page. The second cycle's keys and values live in pages of their own behind the history
//! pages; a page belongs to one logical page (64 positions) of one sequence until every row on it has left the
//! window.
//!
//! A slot therefore stands for one position as long as anything can read it. A rejected row can only lie at or past
//! the committed length, so taking it back is a change of length and nothing else.
use anyhow::{ensure, Context, Result};
use cuteafd_loader_glm54::families::glm54::{window::PAGE_ROWS, WindowPages};
use std::collections::VecDeque;

/// One page of a sequence: rows `64 * logical..` lie on page `id` of GPU `rank`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Page {
    pub logical: usize,
    pub rank: usize,
    pub id: u32,
}

#[derive(Debug, Default, Clone)]
struct Sequence {
    /// Consecutive logical pages, ascending.
    pages: VecDeque<Page>,
    /// Rows written or reserved so far.
    end: usize,
    /// First row of the last reservation: rows before it are committed, and their pages may be gone.
    floor: usize,
}

/// The window pages of every sequence, by request slot. The ids are those of the 28 bounded banks, all alike.
pub struct WindowPool {
    geometry: WindowPages,
    free: Vec<Vec<u32>>,
    sequences: Vec<Sequence>,
}

impl WindowPool {
    /// `pages` pages on each GPU with the ids `first..`.
    pub fn new(geometry: WindowPages, slots: usize, first: usize, pages: usize) -> Result<Self> {
        let end = u32::try_from(first + pages)?;
        // A launch addresses rows in 32 bits.
        ensure!(end as usize <= i32::MAX as usize / PAGE_ROWS, "GLM-5.4 window page {end} is past the 32-bit row slots");
        // Handed out from the back, so in ascending order at first.
        let free = (first as u32..end).rev().collect::<Vec<_>>();
        Ok(Self { free: vec![free; geometry.ranks], sequences: vec![Sequence::default(); slots], geometry })
    }

    pub fn geometry(&self) -> WindowPages { self.geometry }

    fn sequence(&self, slot: usize) -> Result<&Sequence> {
        self.sequences.get(slot).with_context(|| format!("GLM-5.4 has no request slot {slot}"))
    }

    /// Makes room for the rows `start..start + rows`, which follow the last ones. Pages whose rows none of them
    /// reads any more go back first: a launch reads them before a later one on the same stream writes them again.
    /// On an error nothing has changed.
    pub fn reserve(&mut self, slot: usize, start: usize, rows: usize) -> Result<()> {
        let geometry = self.geometry;
        let sequence = self.sequence(slot)?;
        ensure!(rows > 0 && start == sequence.end, "GLM-5.4 window of slot {slot} ends at {}, not {start}", sequence.end);
        let live = geometry.live_pages(start, rows);
        let held = sequence.pages.iter().filter(|page| live.contains(&page.logical)).count();
        // Everything a row reads must still be there. The page of `start` itself is new if it starts one.
        let old = live.start..start.div_ceil(PAGE_ROWS);
        ensure!(held == old.len() && sequence.pages.iter().rev().take(held).rev().map(|page| page.logical).eq(old.clone()),
            "GLM-5.4 window of slot {slot} lacks rows before {start}");
        let returned = |rank: usize| sequence.pages.iter().filter(|p| p.rank == rank && !live.contains(&p.logical)).count();
        for (rank, free) in self.free.iter().enumerate() {
            let wanted = (old.end..live.end).filter(|logical| logical % geometry.ranks == rank).count();
            let there = free.len() + returned(rank);
            ensure!(wanted <= there, "GLM-5.4 window pool of GPU {rank} has {there} pages for {wanted}");
        }
        let sequence = &mut self.sequences[slot];
        while sequence.pages.front().is_some_and(|page| page.logical < live.start) {
            let page = sequence.pages.pop_front().expect("a front page");
            self.free[page.rank].push(page.id);
        }
        for logical in old.end..live.end {
            let rank = logical % geometry.ranks;
            let id = self.free[rank].pop().expect("counted above");
            sequence.pages.push_back(Page { logical, rank, id });
        }
        (sequence.floor, sequence.end) = (start, start + rows);
        Ok(())
    }

    /// The sequence now ends at `len`: rows past it were rejected. Keeps the pages the next row reads.
    pub fn commit(&mut self, slot: usize, len: usize) -> Result<()> {
        let sequence = self.sequence(slot)?;
        ensure!((sequence.floor..=sequence.end).contains(&len),
            "GLM-5.4 window of slot {slot} cannot end at {len}: rows {}..{} were reserved", sequence.floor, sequence.end);
        let live = self.geometry.live_pages(len, 0);
        self.keep(slot, len, live);
        Ok(())
    }

    fn keep(&mut self, slot: usize, len: usize, live: std::ops::Range<usize>) {
        let sequence = &mut self.sequences[slot];
        for page in std::mem::take(&mut sequence.pages) {
            if live.contains(&page.logical) { sequence.pages.push_back(page) } else { self.free[page.rank].push(page.id) }
        }
        (sequence.floor, sequence.end) = (len, len);
    }

    /// Gives every page of the slot back. The caller has drained or ordered the work that still reads them.
    pub fn release(&mut self, slot: usize) -> Result<()> {
        self.sequence(slot)?;
        self.keep(slot, 0, 0..0);
        Ok(())
    }

    /// Pages for a sequence that a snapshot continues at `len`: those of [`Self::pages`], still to be filled.
    pub fn restore(&mut self, slot: usize, len: usize) -> Result<()> {
        self.release(slot)?;
        let live = self.geometry.live_pages(len, 0);
        for (rank, free) in self.free.iter().enumerate() {
            let wanted = live.clone().filter(|logical| logical % self.geometry.ranks == rank).count();
            ensure!(wanted <= free.len(), "GLM-5.4 window pool of GPU {rank} has {} pages for {wanted}", free.len());
        }
        let sequence = &mut self.sequences[slot];
        for logical in live {
            let rank = logical % self.geometry.ranks;
            sequence.pages.push_back(Page { logical, rank, id: self.free[rank].pop().expect("counted above") });
        }
        (sequence.floor, sequence.end) = (len, len);
        Ok(())
    }

    /// The pages of a slot, ascending. After a commit, those a snapshot copies.
    pub fn pages(&self, slot: usize) -> Result<impl Iterator<Item = Page> + '_> {
        Ok(self.sequence(slot)?.pages.iter().copied())
    }

    pub fn len(&self, slot: usize) -> Result<usize> { Ok(self.sequence(slot)?.end) }

    /// The row slot of `position` on GPU `rank`, or none if the other GPU has it.
    pub fn slot(&self, slot: usize, rank: usize, position: usize) -> Result<Option<i64>> {
        let page = self.sequence(slot)?.pages.iter().find(|page| page.logical == position / PAGE_ROWS)
            .with_context(|| format!("GLM-5.4 window of slot {slot} has no page for row {position}"))?;
        Ok((page.rank == rank).then(|| i64::from(page.id) * PAGE_ROWS as i64 + (position % PAGE_ROWS) as i64))
    }

    /// One row of the page table that `glm54_loop_indices` reads on GPU `rank`: logical page `p` in column
    /// `p % table.len()`, -1 where this GPU has none.
    pub fn fill_table(&self, slot: usize, rank: usize, table: &mut [i32]) -> Result<()> {
        let pages = &self.sequence(slot)?.pages;
        ensure!(pages.len() <= table.len(), "GLM-5.4 window table has {} columns for {} pages", table.len(), pages.len());
        table.fill(-1);
        for page in pages.iter().filter(|page| page.rank == rank) {
            table[page.logical % table.len()] = page.id as i32;
        }
        Ok(())
    }

    /// Free pages on each GPU.
    pub fn free(&self) -> Vec<usize> { self.free.iter().map(Vec::len).collect() }
}

#[cfg(test)]
#[path = "window_tests.rs"]
mod tests;
