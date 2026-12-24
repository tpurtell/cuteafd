//! Page arithmetic of the bounded key/value banks: the layers of the second cycle read only the newest `window`
//! positions of their own keys and values, the current one included. The planner charges what the engine reserves,
//! so both take it from here.
//!
//! A window page holds the 64 positions of one logical page of one sequence, like a history page. It is free again
//! once every position on it has left the window of the next row. Sequences share one pool of page ids, the same ids
//! in every bounded bank.
use super::GlmLoopConfig;
use std::ops::Range;

pub const PAGE_ROWS: usize = cuteafd_core::KV_BMS_SEAL_ROWS;

/// Most pages that `rows` consecutive positions can touch.
const fn touched(rows: usize) -> usize {
    if rows == 0 { 0 } else { (rows + PAGE_ROWS - 2) / PAGE_ROWS + 1 }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WindowPages {
    /// Positions a row reads, itself included.
    pub window: usize,
    /// GPUs that share the pages by the parity of the logical page: 1 or 2.
    pub ranks: usize,
}

impl WindowPages {
    pub fn new(cfg: &GlmLoopConfig, ranks: usize) -> Self {
        assert!(matches!(ranks, 1 | 2), "GLM-5.4 runs on one or two GPUs, not {ranks}");
        Self { window: cfg.loops.window, ranks }
    }

    /// The positions that must be in the banks while the rows `len..len + rows` run: theirs, and those the first
    /// of them still reads.
    pub fn live(&self, len: usize, rows: usize) -> Range<usize> {
        (len + 1).saturating_sub(self.window)..len + rows
    }

    /// The logical pages of [`Self::live`].
    pub fn live_pages(&self, len: usize, rows: usize) -> Range<usize> {
        let live = self.live(len, rows);
        if live.is_empty() { return 0..0; }
        live.start / PAGE_ROWS..(live.end - 1) / PAGE_ROWS + 1
    }

    /// Most pages one sequence holds while `rows` of its rows run, over all GPUs. This is also the least table width:
    /// logical page `p` in column `p % width` then has a column of its own.
    pub fn table_width(&self, rows: usize) -> usize {
        touched(self.window - 1 + rows)
    }

    /// Most pages of a sequence between two steps, which is what a snapshot keeps, over all GPUs.
    pub fn committed(&self) -> usize {
        touched(self.window - 1)
    }

    /// The largest part of `pages` consecutive logical pages that one GPU can hold.
    fn on_rank(&self, pages: usize) -> usize {
        pages.div_ceil(self.ranks)
    }

    /// Pages of a snapshot on each GPU.
    pub fn mark_pages(&self) -> usize {
        self.on_rank(self.committed())
    }

    /// Pages each GPU needs so that no step can run out: `sequences` between steps or in one, and one step of at most
    /// `rows` rows shared out among them in any way. `rows` is the larger of the decode rows and the prefill unit:
    /// the units of a call pass their pages on, since at every layer a unit attends after the one before it.
    pub fn pool_pages(&self, sequences: usize, rows: usize) -> usize {
        let idle = self.on_rank(self.committed());
        let held = |rows: usize| self.on_rank(self.table_width(rows));
        // The first page beyond the idle ones comes at `first` rows, each further one after a full page per GPU.
        let first = (1..).find(|&rows| held(rows) > idle).expect("more rows need more pages");
        let stretched = sequences.min(rows / first);
        let further = if stretched == 0 { 0 } else { (rows - stretched * first) / (PAGE_ROWS * self.ranks) };
        sequences * idle + stretched + further
    }

    /// Bytes on each GPU of `pages` window pages, over all bounded banks.
    pub fn bytes(&self, cfg: &GlmLoopConfig, pages: usize) -> usize {
        (cfg.loops.cycles - 1) * cfg.loops.layers * pages * cfg.page_bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> GlmLoopConfig {
        GlmLoopConfig::from_hf(&crate::families::glm54::testing::config()).unwrap()
    }

    #[test]
    fn a_step_never_touches_more_pages_than_the_table_has_columns() {
        for ranks in [1, 2] {
            let pages = WindowPages::new(&cfg(), ranks);
            assert_eq!(pages.committed(), 3);
            assert_eq!([64, 128, 2048, 4096].map(|rows| pages.table_width(rows)), [4, 5, 35, 67]);
            for rows in (1..=130).chain([2048, 2752, 4096]) {
                let mut most = 0;
                for len in 0..400 {
                    let span = pages.live_pages(len, rows);
                    // Exactly the rows that a row of the step reads.
                    let read = |at: usize| (len..len + rows).any(|q| at <= q && at + pages.window > q);
                    assert!((0..len + rows).all(|at| read(at) == pages.live(len, rows).contains(&at)));
                    most = most.max(span.len());
                }
                assert_eq!(most, pages.table_width(rows), "{rows} rows");
            }
        }
    }

    /// The closed form against every way to share a step's rows out.
    #[test]
    fn the_pool_covers_the_worst_split_and_nothing_more() {
        for ranks in [1, 2] {
            let pages = WindowPages::new(&cfg(), ranks);
            let held = |rows: usize| pages.on_rank(if rows == 0 { pages.committed() } else { pages.table_width(rows) });
            for budget in [1, 2, 3, 8, 64, 66, 67, 128, 200, 400] {
                // worst[r]: most pages of the sequences so far with r rows between them.
                let mut worst = vec![0usize; budget + 1];
                for sequences in 1..=6 {
                    worst = (0..=budget).map(|r| (0..=r).map(|own| worst[r - own] + held(own)).max().unwrap()).collect();
                    assert_eq!(pages.pool_pages(sequences, budget), worst[budget], "{ranks} {sequences} {budget}");
                }
            }
        }
    }

    #[test]
    fn sizes_of_the_shipping_records() {
        let cfg = cfg();
        let one = WindowPages::new(&cfg, 1);
        // A snapshot: three FP8 pages of 28 banks.
        assert_eq!(one.bytes(&cfg, one.mark_pages()), 3 * 28 * 64 * 656);
        assert_eq!(one.pool_pages(16, 64), 16 * 4);
        assert_eq!(one.pool_pages(16, 2752), 16 * 4 + 42);
        assert_eq!(WindowPages::new(&cfg, 2).mark_pages(), 2);
    }
}
