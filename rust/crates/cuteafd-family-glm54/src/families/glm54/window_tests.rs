//! The pool against memory that remembers what was written: every row a launch may read must be the committed one.
use super::*;
use crate::shared::prefill_pipeline::{prefill_schedule, FfnRoute, Step, Unit};
use cuteafd_loader_glm54::families::glm54::{testing, GlmLoopConfig};

fn geometry(ranks: usize) -> WindowPages {
    WindowPages::new(&GlmLoopConfig::from_hf(&testing::config()).unwrap(), ranks)
}

/// A small generator, so a failure repeats.
struct Random(u64);
impl Random {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 33) as usize) % n
    }
}

/// What one bank's slots hold: the request, the position and the token that was run there.
type Bank = std::collections::HashMap<(usize, i64), (usize, usize, u64)>;

fn write(bank: &mut Bank, pool: &WindowPool, slot: usize, position: usize, token: u64) {
    for rank in 0..pool.geometry().ranks {
        if let Some(at) = pool.slot(slot, rank, position).unwrap() { bank.insert((rank, at), (slot, position, token)); }
    }
}

/// Row `row` of `slot` reads its window through the table a launch gets, as the kernel does.
fn read(bank: &Bank, pool: &WindowPool, slot: usize, row: usize, width: usize, text: &[u64]) {
    let g = pool.geometry();
    let tables = (0..g.ranks).map(|rank| {
        let mut table = vec![0; width];
        pool.fill_table(slot, rank, &mut table).unwrap();
        table
    }).collect::<Vec<_>>();
    for position in (row + 1).saturating_sub(g.window)..=row {
        let found = (0..g.ranks).filter_map(|rank| {
            let page = tables[rank][position / PAGE_ROWS % width];
            (page >= 0).then(|| bank[&(rank, i64::from(page) * PAGE_ROWS as i64 + (position % PAGE_ROWS) as i64)])
        }).collect::<Vec<_>>();
        assert_eq!(found, [(slot, position, text[position])], "row {row} of slot {slot} reads {position}");
    }
}

/// Many requests share a pool of exactly the admitted size. They take steps of every shape and lose any part of them.
#[test]
fn rejected_rows_never_reach_a_later_one() {
    for (ranks, decode) in [(1, 1), (1, 7), (1, 64), (1, 128), (2, 64), (2, 128)] {
        let g = geometry(ranks);
        let sequences = 5;
        let mut pool = WindowPool::new(g, sequences, 1000, g.pool_pages(sequences, decode)).unwrap();
        let (mut bank, mut random) = (Bank::new(), Random(decode as u64 + ranks as u64));
        let mut texts = vec![Vec::<u64>::new(); sequences];
        for step in 0..4000u64 {
            // Shares out the step's rows; now and then one sequence gets nearly all of them.
            let mut left = decode;
            let mut parts = Vec::new();
            for slot in 0..sequences {
                let rows = if random.below(4) == 0 { left } else { random.below(left.min(9) + 1) }.min(left);
                if rows > 0 { parts.push((slot, rows)); }
                left -= rows;
            }
            for &(slot, rows) in &parts { pool.reserve(slot, texts[slot].len(), rows).unwrap(); }
            for &(slot, rows) in &parts {
                let start = texts[slot].len();
                for at in start..start + rows {
                    texts[slot].push(step << 8 | (at - start) as u64);
                    write(&mut bank, &pool, slot, at, texts[slot][at]);
                }
            }
            for &(slot, rows) in &parts {
                let end = texts[slot].len();
                for row in end - rows..end { read(&bank, &pool, slot, row, g.table_width(decode), &texts[slot]); }
            }
            for &(slot, rows) in &parts {
                let kept = texts[slot].len() - random.below(rows + 1);
                texts[slot].truncate(kept);
                pool.commit(slot, kept).unwrap();
                if random.below(50) == 0 { pool.release(slot).unwrap(); texts[slot].clear(); }
            }
        }
        for slot in 0..sequences { pool.release(slot).unwrap(); }
        assert_eq!(pool.free(), vec![g.pool_pages(sequences, decode); ranks]);
    }
}

/// The units of one call share the pages of one unit. At every layer they run in the order the shared executor gives
/// them, and nothing may be written over before its last reader ran.
#[test]
fn prefill_units_in_flight_pass_pages_on() {
    let g = geometry(1);
    for (start, unit_rows, waves, units) in [(0, 128, 3, 9), (37, 128, 3, 9), (100, 2752, 3, 4), (63, 64, 4, 12)] {
        let layers = 5;
        let mut pool = WindowPool::new(g, 1, 0, g.pool_pages(1, unit_rows)).unwrap();
        let text = (0..start + units * unit_rows).map(|p| p as u64).collect::<Vec<_>>();
        let mut banks = vec![Bank::new(); layers];
        for at in (0..start).step_by(unit_rows) {
            let rows = unit_rows.min(start - at);
            pool.reserve(0, at, rows).unwrap();
            for bank in &mut banks { for p in at..at + rows { write(bank, &pool, 0, p, text[p]); } }
        }
        let calls = (0..units).map(|index| Unit { index, sequence: 0, segments: Vec::new(), layers: 0..layers,
            rows: index * unit_rows..(index + 1) * unit_rows, slot: index % waves, barrier: false }).collect::<Vec<_>>();
        // What `begin_unit` uploads: the unit's own view of the pool, taken when it is planned.
        let mut views = std::collections::BTreeMap::new();
        for step in prefill_schedule(&vec![FfnRoute::Spark; layers], &calls, waves).unwrap() {
            match step {
                Step::Begin { unit } => {
                    pool.reserve(0, start + unit * unit_rows, unit_rows).unwrap();
                    views.insert(unit, WindowPool { geometry: g, free: pool.free.clone(), sequences: pool.sequences.clone() });
                }
                Step::Attention { layer, unit } => {
                    let (view, first) = (&views[&unit], start + unit * unit_rows);
                    for p in first..first + unit_rows { write(&mut banks[layer], view, 0, p, text[p]); }
                    for row in [first, first + 1, first + unit_rows / 2, first + unit_rows - 1] {
                        read(&banks[layer], view, 0, row, g.table_width(unit_rows), &text);
                    }
                }
                _ => {}
            }
        }
        pool.commit(0, text.len()).unwrap();
        assert!(pool.pages(0).unwrap().count() <= g.committed());
    }
}

/// A snapshot holds the pages in order; a request that continues there reads the same rows from other pages.
#[test]
fn a_restored_window_reads_the_stored_rows() {
    for ranks in [1, 2] {
        let g = geometry(ranks);
        for len in (0..260).chain([4095, 4096, 4097]) {
            let mut pool = WindowPool::new(g, 2, 0, 16).unwrap();
            let mut bank = Bank::new();
            let text = (0..len + 70).map(|p| 7 * p as u64).collect::<Vec<_>>();
            for at in (0..len).step_by(64) {
                pool.reserve(0, at, 64.min(len - at)).unwrap();
                for p in at..len.min(at + 64) { write(&mut bank, &pool, 0, p, text[p]); }
            }
            pool.commit(0, len).unwrap();
            // The stored sequence runs on after the snapshot, and its pages are gone by the time of the restore.
            let mark = pool.pages(0).unwrap().map(|page| {
                let rows = (0..PAGE_ROWS as i64).map(|r| bank.get(&(page.rank, i64::from(page.id) * 64 + r)).copied()).collect::<Vec<_>>();
                (page.logical, rows)
            }).collect::<Vec<_>>();
            assert!(mark.len() <= g.committed() && mark.is_empty() == (len == 0));
            pool.reserve(0, len, 200).unwrap();
            for p in len..len + 200 { write(&mut bank, &pool, 0, p, 1); }
            pool.commit(0, len + 200).unwrap();
            pool.restore(1, len).unwrap();
            let pages = pool.pages(1).unwrap().collect::<Vec<_>>();
            assert_eq!(pages.iter().map(|p| p.logical).collect::<Vec<_>>(), mark.iter().map(|m| m.0).collect::<Vec<_>>());
            for (page, (_, rows)) in pages.iter().zip(&mark) {
                for (r, row) in rows.iter().enumerate() {
                    if let Some((_, position, token)) = *row {
                        bank.insert((page.rank, i64::from(page.id) * 64 + r as i64), (1, position, token));
                    }
                }
            }
            pool.reserve(1, len, 64).unwrap();
            for p in len..len + 64 { write(&mut bank, &pool, 1, p, text[p]); }
            for row in len..len + 64 { read(&bank, &pool, 1, row, g.table_width(64), &text); }
        }
    }
}

#[test]
fn wrong_requests_change_nothing() {
    let g = geometry(1);
    let mut pool = WindowPool::new(g, 2, 10, 4).unwrap();
    pool.reserve(0, 0, 100).unwrap();
    let before = pool.pages(0).unwrap().collect::<Vec<_>>();
    // A gap, a repeat, a request the pool cannot hold, and lengths outside the reservation.
    assert!(pool.reserve(0, 101, 1).is_err() && pool.reserve(0, 40, 1).is_err());
    assert!(pool.reserve(1, 0, 200).unwrap_err().to_string().contains("has 2 pages for 4"));
    assert!(pool.commit(0, 101).is_err());
    assert_eq!((pool.pages(0).unwrap().collect::<Vec<_>>(), pool.free()), (before, vec![2]));
    pool.reserve(0, 100, 20).unwrap();
    // The first 100 rows are committed: their pages may be gone, so the length cannot go below them.
    assert!(pool.commit(0, 99).is_err());
    pool.commit(0, 100).unwrap();
    pool.release(0).unwrap();
    assert_eq!(pool.free(), vec![4]);
    assert!(pool.reserve(2, 0, 1).is_err());
}
