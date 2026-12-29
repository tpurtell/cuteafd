//! Paged DeepSeek V4 caches shared by every sequence.
//!
//! Each layer owns one window pool (FP8 584-byte records, 256 per page), one
//! compressed pool per ratio (C4: 64 rows per page with a same-numbered index
//! page; C128: 2 rows per page) and compressor state arrays indexed by a
//! sequence's state slot. Both compressed pools hold one page per 256 source
//! tokens, so one page index (a unit) names a C4 page, its index page and a
//! C128 page: a sequence owns a list of units (refcounted by the prefix cache,
//! `cuteafd_engine::prefix::RefPagePool`), and the host maps logical positions
//! and groups to physical slots for every step.
//!
//! Window attention reads only the last 128 positions, so a sequence's window
//! pages form a ring (in its state slot) large enough for one prefill chunk
//! plus the window.
use super::metadata::{compressed_page_rows, SOURCE_PAGE_TOKENS, WINDOW};
use anyhow::{ensure, Context, Result};
use cuteafd_engine::prefix::{RefPagePool, TailCopy};

/// Page and slot geometry of the pool (identical for every layer).
#[derive(Debug, Clone, Copy)]
pub struct PoolShape {
    /// Sequences that can hold state at once.
    pub sequences: usize,
    /// Window pages per sequence (ring).
    pub ring_pages: usize,
    /// Compressed-cache units (one C4 page, its index page and one C128 page each).
    pub units: usize,
}

impl PoolShape {
    pub fn new(sequences: usize, prefill_rows: usize, units: usize) -> Self {
        // Window + one prefill unit, 256-row pages: the shared ring rule. The
        // planner's `deepseek_v4_cache_geometry` charges the same pages.
        let ring = cuteafd_core::prefix::swa_ring(WINDOW as u64, prefill_rows.max(1) as u64,
            SOURCE_PAGE_TOKENS as u64).expect("V4 window, unit and page constants are nonzero");
        Self { sequences, ring_pages: (ring.rows / SOURCE_PAGE_TOKENS as u64) as usize, units }
    }

    /// Units for `pool_tokens` tokens across sequences plus one partial unit per sequence.
    pub fn units_for(pool_tokens: usize, sequences: usize) -> usize {
        pool_tokens.div_ceil(SOURCE_PAGE_TOKENS) + sequences
    }

    /// `units` rounded up to an even count under C4 context attention (two equal parity halves).
    /// The extra unit is within admission: the solver charges every sequence's partial unit at its
    /// full replicated bytes on each GPU, of which a context unit costs half.
    pub fn context_units(units: usize, context: bool) -> usize {
        if context { units.next_multiple_of(2) } else { units }
    }

    pub fn window_pages(&self) -> usize {
        self.sequences * self.ring_pages
    }
}

/// One sequence's placement in the pool.
#[derive(Debug, Clone)]
pub struct Placement {
    pub state: usize,
    /// Compressed-cache units in token order (unit `i` holds tokens `[256 i, 256 (i + 1))`).
    pub units: Vec<u32>,
    /// The same units as the programs' page ids.
    pub pages: Vec<i32>,
    /// Tokens whose KV is in the caches.
    pub len: usize,
}

impl crate::shared::qwen::scheduler::Placement for Placement {
    fn len(&self) -> usize { self.len }

    // Rewinding rejected verify rows keeps the reservation and both page tables.
    fn set_len(&mut self, len: usize) { self.len = len }

    fn units(&self) -> &[u32] { &self.units }

    fn slot(&self) -> i32 {
        i32::try_from(self.state).expect("DeepSeek V4 state slot fits the validated decode capacity")
    }

    fn spans(&self) -> &[cuteafd_core::MediaSpan] { &[] }
}

impl Placement {
    pub fn new(state: usize, units: Vec<u32>) -> Self {
        let pages = units.iter().map(|&u| u as i32).collect();
        Self { state, units, pages, len: 0 }
    }

    /// Appends freshly reserved units (a decode top-up).
    pub fn extend(&mut self, units: &[u32]) {
        self.pages.extend(units.iter().map(|&u| u as i32));
        self.units.extend_from_slice(units);
    }

    /// Physical window slot of `position` (ring of this sequence's pages).
    pub fn window_slot(&self, shape: &PoolShape, position: usize) -> i64 {
        let page = self.state * shape.ring_pages + (position / SOURCE_PAGE_TOKENS) % shape.ring_pages;
        (page * SOURCE_PAGE_TOKENS + position % SOURCE_PAGE_TOKENS) as i64
    }

    /// Physical compressed slot of group `group` for `ratio` (C4 also names the index slot).
    pub fn group_slot(&self, ratio: usize, group: usize) -> Result<i32> {
        let rows = compressed_page_rows(ratio);
        let page = *self.pages.get(group / rows).with_context(|| format!("group {group} has no C{ratio} page"))?;
        Ok(page * rows as i32 + (group % rows) as i32)
    }
}

/// Host bookkeeping outside the prefix cache (goldens, tests): free state
/// slots and a unit pool.
pub struct PoolAllocator {
    free_states: Vec<usize>,
    units: RefPagePool,
}

impl PoolAllocator {
    pub fn new(shape: PoolShape) -> Self {
        Self { free_states: (0..shape.sequences).rev().collect(), units: RefPagePool::new(shape.units, SOURCE_PAGE_TOKENS) }
    }

    /// Context C4 units use stable logical parity; C128 pages retain the same
    /// IDs in their replicated pools. Scratch lives outside the allocatable units.
    pub fn context(shape: PoolShape) -> Result<Self> {
        ensure!(shape.units > 0 && shape.units % 2 == 0, "C4 context pool needs two equal halves");
        Ok(Self { free_states: (0..shape.sequences).rev().collect(),
            units: RefPagePool::parity(shape.units, SOURCE_PAGE_TOKENS, 0) })
    }

    /// `engine`'s allocator: parity units under C4 context attention.
    pub fn for_engine(engine: &super::engine::Engine<'_>) -> Result<Self> {
        if engine.context_kv() { Self::context(engine.shape) } else { Ok(Self::new(engine.shape)) }
    }

    pub fn free_states(&self) -> usize {
        self.free_states.len()
    }

    /// Admits a sequence that may grow to `capacity` tokens, reserving every
    /// unit up front so decode never runs out mid-request.
    pub fn admit(&mut self, capacity: usize) -> Result<Placement> {
        ensure!(!self.free_states.is_empty(), "every sequence slot is busy");
        let units = self.units.alloc(self.units.pages_for(capacity))
            .map_err(|e| anyhow::anyhow!("compressed cache units exhausted: {e}"))?;
        Ok(Placement::new(self.free_states.pop().expect("checked"), units))
    }

    /// A second sequence that starts as `source`'s first `len` rows: full units shared, the
    /// partial tail unit to be copied (the returned copy), its own state slot.
    pub fn fork(&mut self, source: &Placement, len: usize, capacity: usize) -> Result<(Placement, Option<TailCopy>)> {
        ensure!(!self.free_states.is_empty(), "every sequence slot is busy");
        let total = self.units.pages_for(capacity.max(len));
        let fork = self.units.fork(&source.units, len, total).map_err(|e| anyhow::anyhow!("{e}"))?;
        Ok((Placement::new(self.free_states.pop().expect("checked"), fork.pages), fork.copy))
    }

    pub fn release(&mut self, placement: Placement) {
        self.free_states.push(placement.state);
        self.units.release(&placement.units);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::qwen::scheduler::Placement as _;

    #[test]
    fn scheduler_placement_keeps_reserved_pages_on_rewind_and_resets_on_reuse() -> Result<()> {
        let mut pool = PoolAllocator::new(PoolShape::new(2, 4096, 3));
        let other = pool.admit(1)?;
        let mut seq = pool.admit(SOURCE_PAGE_TOKENS)?;
        let slot = seq.slot();
        assert_ne!(slot, other.slot());
        assert!(seq.spans().is_empty());

        let first = seq.units()[0];
        seq.set_len(SOURCE_PAGE_TOKENS);
        let extra = pool.units.alloc(1).expect("one unit left");
        seq.extend(&extra);
        assert_eq!(seq.len(), SOURCE_PAGE_TOKENS);
        seq.set_len(SOURCE_PAGE_TOKENS + 2);
        seq.set_len(SOURCE_PAGE_TOKENS - 1);
        assert_eq!(seq.len(), SOURCE_PAGE_TOKENS - 1);
        assert_eq!(seq.slot(), slot);
        assert_eq!(seq.units(), &[first, extra[0]]);
        assert_eq!(seq.pages, [first as i32, extra[0] as i32]);

        pool.release(seq);
        let fresh = pool.admit(1)?;
        assert_eq!(fresh.slot(), slot);
        assert_eq!(fresh.len(), 0);
        assert_eq!(fresh.units().len(), 1);
        assert_eq!(fresh.pages, [fresh.units()[0] as i32]);
        Ok(())
    }

    #[test]
    #[should_panic(expected = "DeepSeek V4 state slot")]
    fn scheduler_placement_rejects_slot_overflow() {
        Placement::new(i32::MAX as usize + 1, vec![]).slot();
    }

    #[test]
    fn a_decode_top_up_extends_units_and_their_program_page_ids_together() {
        let mut placement = Placement::new(3, vec![7, 2]);
        placement.len = 300;
        placement.extend(&[9, 4]);
        assert_eq!((placement.units.as_slice(), placement.pages.as_slice(), placement.len, placement.state),
            (&[7, 2, 9, 4][..], &[7, 2, 9, 4][..], 300, 3));
    }

    #[test]
    fn context_forks_preserve_compression_unit_owner() -> Result<()> {
        let shape = PoolShape::new(3, 4096, 16);
        let mut pool = PoolAllocator::context(shape)?;
        let source = pool.admit(1024)?;
        for (logical, &id) in source.units.iter().enumerate() {
            assert_eq!(id as usize % 2, logical % 2);
        }
        for len in [1, 255, 256, 257, 511, 512, 513, 767, 768, 769, 1024] {
            let (fork, tail) = pool.fork(&source, len, 1280)?;
            for (logical, &id) in fork.units.iter().enumerate() {
                assert_eq!(id as usize % 2, logical % 2);
            }
            if let Some(tail) = tail {
                assert_eq!(tail.from % 2, tail.to % 2);
                assert_eq!(tail.from as usize % 2, (len / SOURCE_PAGE_TOKENS) % 2);
            }
            pool.release(fork);
        }
        pool.release(source);
        assert_eq!(pool.free_states(), shape.sequences);
        assert!(PoolAllocator::context(PoolShape::new(1, 4096, 15)).is_err());
        Ok(())
    }

    #[test]
    fn ring_and_group_slots() -> Result<()> {
        let shape = PoolShape::new(4, 4096, 64);
        assert_eq!(shape.ring_pages, 17);
        let mut pool = PoolAllocator::new(shape);
        let a = pool.admit(1000)?;
        let b = pool.admit(1000)?;
        assert_ne!(a.state, b.state);
        // Positions one ring apart share a slot; the window never spans a ring.
        assert_eq!(a.window_slot(&shape, 5), a.window_slot(&shape, 5 + 17 * 256));
        assert_ne!(a.window_slot(&shape, 5), b.window_slot(&shape, 5));
        // One unit per 256 tokens names the C4, index and C128 pages of those tokens.
        assert_eq!(a.units.len(), 4);
        assert_eq!(a.group_slot(4, 65)?, a.pages[1] * 64 + 1);
        assert_eq!(a.group_slot(128, 3)?, a.pages[1] * 2 + 1);
        assert!(a.group_slot(4, 256).is_err());
        let (c, copy) = pool.fork(&a, 300, 2000)?;
        assert_eq!((c.units.len(), c.units[0]), (8, a.units[0]));
        let copy = copy.context("a partial tail")?;
        assert_eq!((copy.from, copy.to, copy.rows), (a.units[1], c.units[1], 44));
        assert_ne!(c.state, a.state);
        pool.release(c);
        pool.release(a);
        assert_eq!(pool.free_states(), 3);
        assert_eq!(PoolShape::units_for(262_144, 8), 1032);
        // 262,144 tokens over three sequences is 1,027 units: context needs two equal halves.
        assert_eq!(PoolShape::context_units(PoolShape::units_for(262_144, 3), true), 1028);
        assert_eq!(PoolShape::context_units(1027, false), 1027);
        // Every requested pool and sequence count: an even pool under context, at most one unit added,
        // and a parity allocator accepts it.
        for tokens in [1usize, 255, 256, 257, 262_144, 262_145, 1 << 20] {
            for sequences in 1..=9 {
                let units = PoolShape::units_for(tokens, sequences);
                let context = PoolShape::context_units(units, true);
                assert!(context % 2 == 0 && context - units <= 1, "{tokens} tokens, {sequences} sequences");
                assert!(PoolAllocator::context(PoolShape::new(sequences, 4096, context)).is_ok());
            }
        }
        Ok(())
    }
}
