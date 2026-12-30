use super::*;
use cuteafd_loader_glm54::families::glm54::{testing, GlmLoopConfig, WindowPages};
use std::collections::BTreeSet;

const HISTORY: usize = 200;
const STAGING: usize = 128;
const CONTEXT: usize = STAGING * PAGE_ROWS;
const LAYOUT: Layout = Layout { history_pages: HISTORY, context: CONTEXT, topk: 2048, decode_rows: 128 };

/// Which position of which sequence every row slot of a buffer holds.
type Memory = Vec<Option<(usize, usize)>>;

/// Two GPUs that only remember what lies where. The history and the window of one pair of layers.
struct Cards {
    window: WindowPool,
    own: [Memory; 2],
    /// Pages of each sequence: the scheduler's pool gives page `n` an id of `n`'s parity.
    pages: Vec<Vec<u32>>,
    lens: Vec<usize>,
    /// A planted mistake in the copies back.
    forget: Option<fn(&Store) -> bool>,
}

impl Cards {
    fn new(sequences: usize) -> Self {
        let cfg = GlmLoopConfig::from_hf(&testing::config()).unwrap();
        let geometry = WindowPages::new(&cfg, 2);
        let pages = geometry.pool_pages(sequences, 1024);
        let rows = (LAYOUT.first_window_page() + pages) * PAGE_ROWS;
        // Every sequence has pages that lie apart, and other ones on each GPU.
        let of = |s: usize| (0..STAGING).map(|n| (2 * ((n / 2 * sequences + s + 7 * (n % 2)) % HISTORY) + n % 2) as u32).collect();
        Self { window: WindowPool::new(geometry, sequences, LAYOUT.first_window_page(), pages).unwrap(), own: [vec![None; rows], vec![None; rows]],
            pages: (0..sequences).map(of).collect(), lens: vec![0; sequences], forget: None }
    }

    /// A decode step: `(sequence, rows, accepted)`. Every row must find its history and its window once on the two GPUs.
    fn decode(&mut self, steps: &[(usize, usize, usize)], bucket: usize) -> Result<()> {
        let rope = RopePositions::default();
        for &(s, rows, _) in steps { self.window.reserve(s, self.lens[s], rows)?; }
        let spans = steps.iter().map(|&(s, rows, _)| Span { slot: s, pages: &self.pages[s], start: self.lens[s], rows, rope: &rope }).collect::<Vec<_>>();
        let tables = [0, 1].map(|rank| StepTables::decode(&LAYOUT, &self.window, &spans, bucket, rank).unwrap());
        let rows = steps.iter().flat_map(|&(s, rows, _)| (0..rows).map(move |n| (s, n))).map(|(s, n)| (s, self.lens[s] + n)).collect::<Vec<_>>();
        for (rank, table) in tables.iter().enumerate() {
            for (row, &(s, position)) in rows.iter().enumerate() {
                for slot in [table.history_slots[row], table.window_slots[row]] { self.own[rank][slot as usize] = Some((s, position)); }
            }
            // Rows that fill the step up go where nobody reads.
            for row in rows.len()..bucket {
                assert_eq!((table.history_slots[row], table.window_slots[row], table.cache_lengths[row]), (LAYOUT.padding_slot(), LAYOUT.padding_slot(), 0));
            }
        }
        for (row, &(s, position)) in rows.iter().enumerate() {
            let (mut history, mut window) = (Vec::new(), Vec::new());
            for (rank, table) in tables.iter().enumerate() {
                let shape = table.sequences[0];
                let pages = &table.page_table[row * shape.history.stride..][..shape.history.width];
                for n in 0..table.cache_lengths[row] as usize {
                    history.push((self.own[rank][pages[n / PAGE_ROWS] as usize * PAGE_ROWS + n % PAGE_ROWS], (s, (2 * (n / PAGE_ROWS) + rank) * PAGE_ROWS + n % PAGE_ROWS)));
                }
                let columns = &table.window_table[row * shape.window.stride..][..shape.window.width];
                for p in (position + 1).saturating_sub(128)..=position {
                    let page = columns[p / PAGE_ROWS % columns.len()];
                    if page >= 0 { window.push((self.own[rank][page as usize * PAGE_ROWS + p % PAGE_ROWS], (s, p))); }
                }
            }
            for (name, found, first) in [("history", history, 0), ("window", window, (position + 1).saturating_sub(128))] {
                for (found, wanted) in &found { ensure!(*found == Some(*wanted), "{name} of row {position}: {found:?} instead of {wanted:?}"); }
                let seen = found.iter().map(|(_, (_, p))| *p).collect::<BTreeSet<_>>();
                ensure!(seen.len() == found.len() && seen.into_iter().eq(first..=position), "{name} of row {position} is not all there once");
            }
        }
        for &(s, _, kept) in steps { self.lens[s] += kept; self.window.commit(s, self.lens[s])?; }
        Ok(())
    }

    /// A prefill unit, through the staging buffer of each GPU.
    fn prefill(&mut self, s: usize, rows: usize) -> Result<()> {
        let (rope, start) = (RopePositions::default(), self.lens[s]);
        self.window.reserve(s, start, rows)?;
        let unit = Gathered::new(&LAYOUT, &self.window, &[Span { slot: s, pages: &self.pages[s], start, rows, rope: &rope }],
            STAGING..STAGING + self.window.geometry().table_width(rows))?;
        let shape = unit.tables.sequences[0];
        let page = |memory: &Memory, id: usize| memory[id * PAGE_ROWS..][..PAGE_ROWS].to_vec();
        let mut stored = self.own.clone();
        for rank in 0..2 {
            // The other sequences' rows from before are still in it.
            let mut staging: Memory = vec![Some((99, 0)); (STAGING + shape.window.width) * PAGE_ROWS];
            for owner in 0..2 {
                for (n, &id) in unit.history[owner][..unit.pages(owner, false)].iter().enumerate() {
                    staging[(2 * n + owner) * PAGE_ROWS..][..PAGE_ROWS].clone_from_slice(&page(&self.own[owner], id as usize));
                }
            }
            for owner in 0..2 {
                for (n, &id) in unit.window[owner].iter().enumerate() {
                    staging[(unit.window_place(owner) + 2 * n) * PAGE_ROWS..][..PAGE_ROWS].clone_from_slice(&page(&self.own[owner], id as usize));
                }
            }
            for (owner, store) in unit.tails.iter().flat_map(|&(owner, stores)| stores.map(|store| (owner, store))) {
                let block = store.block(PAGE_ROWS, 0, 1);
                staging[block.to..][..block.bytes].clone_from_slice(&self.own[owner][block.from..][..block.bytes]);
            }
            for row in 0..rows {
                for slot in [unit.tables.history_slots[row], unit.tables.window_slots[row]] { staging[slot as usize] = Some((s, start + row)); }
            }
            for row in 0..rows {
                let position = start + row;
                for p in 0..unit.tables.cache_lengths[row] as usize {
                    let at = unit.tables.page_table[p / PAGE_ROWS] as usize * PAGE_ROWS + p % PAGE_ROWS;
                    ensure!(staging[at] == Some((s, p)), "history row {p} for row {position}: {:?}", staging[at]);
                }
                for p in (position + 1).saturating_sub(128)..=position {
                    let at = unit.tables.window_table[p / PAGE_ROWS % shape.window.width];
                    ensure!(at >= 0 && staging[at as usize * PAGE_ROWS + p % PAGE_ROWS] == Some((s, p)), "window row {p} for row {position}");
                }
            }
            for store in unit.store_history[rank].iter().chain(&unit.store_window[rank]) {
                if self.forget.is_some_and(|forget| forget(store)) { continue; }
                // Rows of one byte, as a copy sees them.
                let block = store.block(PAGE_ROWS, 0, 1);
                stored[rank][block.to..][..block.bytes].clone_from_slice(&staging[block.from..][..block.bytes]);
            }
        }
        self.own = stored;
        // The second cycle finds the rows of the unit itself in the pages, too.
        for owner in 0..2 {
            for (n, &id) in unit.history[owner][..unit.pages(owner, true)].iter().enumerate() {
                let first = (2 * n + owner) * PAGE_ROWS;
                let rows = (start + rows).min(first + PAGE_ROWS) - first;
                ensure!((0..rows).all(|row| self.own[owner][id as usize * PAGE_ROWS + row] == Some((s, first + row))), "page {n} of GPU {owner}");
            }
        }
        self.lens[s] += rows;
        self.window.commit(s, self.lens[s])
    }
}

/// Prefill in units that begin and end anywhere, then steps with rejected rows, for three sequences in turn.
fn run(cards: &mut Cards) -> Result<()> {
    for (s, units) in [(0, &[1024usize, 1000, 1, 63, 65][..]), (1, &[30, 40, 1024]), (2, &[128, 127])] {
        for &rows in units { cards.prefill(s, rows)?; }
    }
    for n in 0..150 {
        let rows = [1 + n * 7 % 60, 1 + n * 5 % 40, 1 + n * 3 % 28];
        let kept = [(n * 11) % (rows[0] + 1), rows[1], (n * 5) % (rows[2] + 1)];
        let steps = (0..3).map(|s| (s, rows[s], kept[s])).collect::<Vec<_>>();
        cards.decode(&steps[n % 3..], 128)?;
        if n % 40 == 39 { cards.prefill(n % 3, 200)?; }
    }
    Ok(())
}

#[test]
fn two_gpus_together_hold_every_row_once() { run(&mut Cards::new(3)).unwrap(); }

#[test]
fn a_page_that_is_not_stored_is_missed() {
    // The last rows of a unit on a page that goes on, and any page of the window.
    for forget in [(|store: &Store| store.first == 0 && store.rows < PAGE_ROWS) as fn(&Store) -> bool, |store| store.from >= STAGING] {
        assert!(run(&mut Cards { forget: Some(forget), ..Cards::new(3) }).is_err());
    }
}

#[test]
fn both_gpus_choose_the_same_places_for_a_unit() {
    let mut cards = Cards::new(1);
    cards.prefill(0, 1000).unwrap();
    cards.window.reserve(0, 1000, 700).unwrap();
    let rope = RopePositions::default();
    let unit = Gathered::new(&LAYOUT, &cards.window, &[Span { slot: 0, pages: &cards.pages[0], start: 1000, rows: 700, rope: &rope }],
        STAGING..STAGING + cards.window.geometry().table_width(700)).unwrap();
    // 1000 rows are 15 pages and a part of one, which is gathered on its own; 1700 are 26 and a part of one.
    assert_eq!([0, 1].map(|gpu| (unit.pages(gpu, false), unit.pages(gpu, true))), [(8, 14), (7, 13)]);
    // Rows 873 to 999 are still read: pages 13, 14 and a part of 15.
    assert_eq!((unit.window[0].len(), unit.window[1].len()), (1, 1));
    let (owner, [history, window]) = unit.tails[0];
    assert_eq!((owner, history), (1, Store { from: cards.pages[0][15] as usize / 2, to: 15, first: 0, rows: 40 }));
    assert_eq!((window.to, window.rows), (STAGING + 2, 40));
    assert_eq!([0, 1].map(|gpu| unit.window_place(gpu)), [STAGING + 1, STAGING]);
    // The first page is half full already; the last is left open.
    assert_eq!(unit.store_history[1][0], Store { from: 15, to: cards.pages[0][15] as usize / 2, first: 40, rows: 24 });
    assert_eq!(unit.store_history[0].last().unwrap().rows, 1700 % 64);
    // Rows 1573 to 1699 are what comes next needs.
    assert_eq!(unit.store_window.iter().map(Vec::len).sum::<usize>(), 3);
    // Index keys and their scales lie one behind the other in a page.
    assert_eq!(unit.store_history[1][0].block(8448, 8192, 4), Block { from: 15 * 8448 + 8192 + 160, to: cards.pages[0][15] as usize / 2 * 8448 + 8352, bytes: 96 });
}

/// A page on the wrong GPU, or a unit larger than the staging buffer.
#[test]
fn wrong_pages_are_refused() {
    let mut cards = Cards::new(1);
    let rope = RopePositions::default();
    cards.window.reserve(0, 0, 200).unwrap();
    let swapped = cards.pages[0].iter().map(|page| page ^ 1).collect::<Vec<_>>();
    let span = |pages| Span { slot: 0, pages, start: 0, rows: 200, rope: &rope };
    assert!(Gathered::new(&LAYOUT, &cards.window, &[span(&swapped)], STAGING..STAGING + 4).is_err());
    assert!(Gathered::new(&LAYOUT, &cards.window, &[span(&cards.pages[0])], 3..7).is_err());
    assert!(StepTables::decode(&LAYOUT, &cards.window, &[Span { rows: 100, ..span(&swapped) }], 128, 0).is_err());
    assert!(StepTables::prefill(&LAYOUT, &cards.window, &[span(&cards.pages[0])]).is_err());
}

#[test]
fn packed_restores_gather_prefixes_before_partial_pages_on_both_owners() -> Result<()> {
    let mut cards = Cards::new(2);
    let rope = RopePositions::default();
    let spans = [(0, 193, 3), (1, 257, 1)].map(|(slot, start, rows)| Span {
        slot, pages: &cards.pages[slot], start, rows, rope: &rope,
    });
    for span in &spans {
        cards.window.restore(span.slot, span.start)?;
        cards.window.reserve(span.slot, span.start, span.rows)?;
    }
    // Slot 0 retains logical pages 1..=3, slot 1 pages 2..=4. Each has one partial prefix row.
    let gather = |pages| Gathered::new(&LAYOUT, &cards.window, &spans, STAGING..STAGING + pages);
    assert!(gather(5).unwrap_err().to_string().contains("window page"));
    let unit = gather(6)?;
    assert_eq!(unit.before, [4, 3]);
    assert_eq!(unit.within, [5, 4]);
    assert_eq!(unit.tables.page_table, [0, 1, 2, 7, 4, 3, 6, 5, 8]);
    let w = STAGING as i32;
    assert_eq!(unit.tables.window_table, [-1, w, w + 1, w + 4, w + 2, w + 5, w + 3]);
    for (slot, owner, history, window, rows) in [(0, 1, 7, STAGING + 4, 3), (1, 0, 8, STAGING + 5, 1)] {
        let h = cards.pages[slot][3 + slot] as usize / 2;
        let v = cards.window.pages(slot)?.last().unwrap().id as usize;
        assert_eq!(unit.tails[slot], (owner, [Store { from: h, to: history, first: 0, rows: 1 },
            Store { from: v, to: window, first: 0, rows: 1 }]));
        assert_eq!(unit.store_history[owner], [Store { from: history, to: h, first: 1, rows }]);
        assert_eq!(unit.store_window[owner], [Store { from: window, to: v, first: 1, rows }]);
    }
    Ok(())
}

#[test]
fn native_mtp_writes_parity_history_across_an_unreserved_window_boundary() -> Result<()> {
    let cfg = GlmLoopConfig::from_hf(&testing::config())?;
    let rope = RopePositions::default();
    let spans = [Span { slot: 0, pages: &[6, 9], start: 63, rows: 2, rope: &rope }];
    for ranks in [1, 2] {
        let geometry = WindowPages::new(&cfg, ranks);
        let mut window = WindowPool::new(geometry, 1, LAYOUT.first_window_page(), 12)?;
        window.restore(0, 64)?;
        assert!(StepTables::decode(&LAYOUT, &window, &spans, 2, 0).is_err());
        for rank in 0..ranks {
            let draft = StepTables::mtp(&LAYOUT, geometry, &spans, 4, rank)?;
            let update = StepTables::mtp_update(&LAYOUT, geometry, &spans, 4, rank)?;
            assert!(update.page_table.is_empty() && update.window_table.is_empty());
            assert_eq!(update.history_slots, draft.history_slots);
            assert_eq!(update.rope_positions, draft.rope_positions);
            assert_eq!(update.positions, draft.positions[..draft.live]);
            assert_eq!((update.live, update.rows), (draft.live, draft.rows));
            for (row, (page, offset)) in [(6, 63), (9, 0)].into_iter().enumerate() {
                let slot = if page % ranks == rank { (page / ranks * PAGE_ROWS + offset) as i64 } else { LAYOUT.padding_slot() };
                assert_eq!(draft.history_slots[row], slot);
            }
            assert!(draft.window_slots.iter().all(|&s| s == LAYOUT.padding_slot()));
            assert_eq!(window.len(0)?, 64);
        }
    }
    Ok(())
}
