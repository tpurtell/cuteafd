//! Where the keys and values of all layers lie on one card. The planner charges these bytes and the engine addresses
//! them, both from here.
//!
//! One allocation holds the 78 latent banks, one after the other, and a second one the 21 banks of indexer keys. A
//! latent bank is `[history pages][1 padding page]`; the bank of a looped layer goes on with `[window pages]`, so the
//! second cycle reads both of its page kinds from one buffer. Page ids count from the start of a bank and mean the
//! same position in every bank.
use super::{GlmLoopConfig, LayerPlan, WindowPages};
use anyhow::{ensure, Context, Result};
use std::ops::Range;

/// One indexer key: 128 E4M3 values and their FP32 scale.
pub const INDEX_RECORD_BYTES: usize = 132;
/// The page that takes the rows a decode step is filled up with. Every bank has one.
pub const PADDING_PAGES: usize = 1;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CacheLayout {
    /// Pages of the KV pool on this card. Two cards share the pool by the parity of the logical page.
    pub history_pages: usize,
    /// Window pages of all sequences together on this card ([`WindowPages::pool_pages`]).
    pub window_pages: usize,
    pub page_bytes: usize,
    pub index_page_bytes: usize,
    pub banks: usize,
    pub index_banks: usize,
    /// The banks with window pages.
    pub looped: Range<usize>,
}

impl CacheLayout {
    /// `rows` is the larger of the decode rows and the rows of one prefill unit.
    pub fn new(cfg: &GlmLoopConfig, gpus: usize, history_pages: usize, sequences: usize, rows: usize) -> Result<Self> {
        ensure!(matches!(gpus, 1 | 2) && history_pages > 0 && sequences > 0 && rows > 0, "empty GLM-5.4 cache");
        let plan = LayerPlan::new(cfg);
        let looped = cfg.loops.prelude..cfg.loops.prelude + cfg.loops.layers;
        ensure!(plan.window_banks == looped.len(), "GLM-5.4 keeps one window per looped layer, not {}", plan.window_banks);
        Ok(Self {
            history_pages,
            window_pages: WindowPages::new(cfg, gpus).pool_pages(sequences, rows),
            page_bytes: cfg.page_bytes(),
            index_page_bytes: super::window::PAGE_ROWS * INDEX_RECORD_BYTES,
            banks: plan.history_banks,
            index_banks: plan.index_banks,
            looped,
        })
    }

    /// Page id of the padding page, in latent and index banks alike.
    pub fn padding_page(&self) -> usize { self.history_pages }

    /// Page ids of the window pages, in the banks of the looped layers only.
    pub fn window_ids(&self) -> Range<usize> {
        let first = self.history_pages + PADDING_PAGES;
        first..first + self.window_pages
    }

    /// Where bank `bank` (a physical layer) lies in the latent allocation.
    pub fn bank(&self, bank: usize) -> Range<usize> {
        assert!(bank < self.banks, "GLM-5.4 has no latent bank {bank}");
        let plain = (self.history_pages + PADDING_PAGES) * self.page_bytes;
        let windows = bank.clamp(self.looped.start, self.looped.end) - self.looped.start;
        let window = self.window_pages * self.page_bytes;
        let start = bank * plain + windows * window;
        start..start + plain + if self.looped.contains(&bank) { window } else { 0 }
    }

    /// Where index bank `bank` (`TopK::Indexer`) lies in the index allocation.
    pub fn index_bank(&self, bank: usize) -> Range<usize> {
        assert!(bank < self.index_banks, "GLM-5.4 has no index bank {bank}");
        let bytes = (self.history_pages + PADDING_PAGES) * self.index_page_bytes;
        bank * bytes..(bank + 1) * bytes
    }

    /// Bytes one page of the pool takes in the latent allocation.
    pub fn page_stride(&self) -> usize { self.banks * self.page_bytes }

    pub fn index_page_stride(&self) -> usize { self.index_banks * self.index_page_bytes }

    pub fn window_bytes(&self) -> usize { self.looped.len() * self.window_pages * self.page_bytes }

    pub fn bytes(&self) -> Result<usize> {
        self.page_stride().checked_mul(self.history_pages + PADDING_PAGES)
            .and_then(|bytes| bytes.checked_add(self.window_bytes())).context("GLM-5.4 KV cache overflow")
    }

    pub fn index_bytes(&self) -> Result<usize> {
        self.index_page_stride().checked_mul(self.history_pages + PADDING_PAGES).context("GLM-5.4 index cache overflow")
    }
}

/// One snapshot on one card: the window pages of its last rows. A BMS launch also keeps the rows of the open page,
/// which are not in the pages yet, for all 78 + 28 banks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MarkLayout {
    pub window_bytes: usize,
    pub open_rows: Option<cuteafd_core::BmsMarkSegment>,
}

impl MarkLayout {
    pub fn new(cfg: &GlmLoopConfig, gpus: usize) -> Self {
        let pages = WindowPages::new(cfg, gpus);
        Self {
            window_bytes: pages.bytes(cfg, pages.mark_pages()),
            open_rows: cfg.kv_cache.is_bms().then(|| cuteafd_core::BmsMarkSegment {
                layers: bms_banks(cfg),
                channels: cuteafd_core::KV_BMS_MLA_CHANNELS,
            }),
        }
    }

    pub fn bytes(&self) -> Result<usize> {
        match self.open_rows {
            Some(segment) => Ok(segment.extend(self.window_bytes).context("GLM-5.4 mark overflow")?.1),
            None => Ok(self.window_bytes),
        }
    }
}

/// Banks a BMS launch keeps an open page for: history and windows.
pub fn bms_banks(cfg: &GlmLoopConfig) -> usize {
    let plan = LayerPlan::new(cfg);
    plan.history_banks + plan.window_banks
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_core::{MlaKvLayout, PhysicalKvLayout as _};

    fn cfg() -> GlmLoopConfig { GlmLoopConfig::from_hf(&crate::families::glm54::testing::config()).unwrap() }

    /// 1,000 pool pages, 16 sequences, 64 decode rows and prefill units of 2752, worked out by hand.
    #[test]
    fn sizes_by_hand() {
        let one = CacheLayout::new(&cfg(), 1, 1000, 16, 2752).unwrap();
        // Between steps each sequence reads 127 rows, on at most 3 pages. A 4th comes with 3 more rows: 1 + 64 + 64 + 1
        // rows on 4 pages. All 16 get there with 48 of the unit's rows, and the other 2704 fill 42 more pages.
        assert_eq!(one.window_pages, 16 * 3 + 16 + 42);
        assert_eq!(one.page_bytes, 64 * 656);
        assert_eq!(one.bytes().unwrap(), (78 * 1001 + 28 * 106) * 41_984);
        assert_eq!(one.index_bytes().unwrap(), 21 * 1001 * 8448);
        // Per token of the pool: 49.97 KiB of records and 2.71 KiB of index keys.
        assert_eq!((one.page_stride() + one.index_page_stride()) / 64, 78 * 656 + 21 * 132);
        // Two cards share the pages by turns, so one has at most 2 of 3 or 4. A 5th page, its 3rd, comes with 67 rows.
        // 16 * 67 rows leave 1680, and each 128 of them add a page: 13.
        let two = CacheLayout::new(&cfg(), 2, 500, 16, 2752).unwrap();
        assert_eq!(two.window_pages, 16 * 2 + 16 + 13);
    }

    /// A bank ends where the next one starts, for every record format, and the last ones end the allocations.
    #[test]
    fn banks_tile_their_allocations() {
        for &format in MlaKvLayout::ALL.iter().chain(&[MlaKvLayout::I4m, MlaKvLayout::I4mRopeI8]) {
            let cfg = cfg().with_kv_cache(format);
            for gpus in [1, 2] {
                let cache = CacheLayout::new(&cfg, gpus, 77, 5, 2048).unwrap();
                let mut end = 0;
                for bank in 0..78 {
                    let range = cache.bank(bank);
                    assert_eq!(range.start, end, "{format:?} {bank}");
                    let pages = if (26..54).contains(&bank) { cache.window_ids().end } else { cache.padding_page() + 1 };
                    assert_eq!(range.len(), pages * cfg.page_bytes(), "{format:?} {bank}");
                    end = range.end;
                }
                assert_eq!(end, cache.bytes().unwrap());
                assert_eq!(cache.index_bank(20).end, cache.index_bytes().unwrap());
                assert_eq!(cache.window_ids().start, 78);
            }
        }
    }

    #[test]
    fn a_snapshot_keeps_three_pages_of_28_banks() {
        let mark = |gpus, format| MarkLayout::new(&cfg().with_kv_cache(format), gpus).bytes().unwrap();
        assert_eq!(mark(1, MlaKvLayout::Fp8), 3_526_656);
        assert_eq!(mark(2, MlaKvLayout::Fp8), 2 * 28 * 41_984);
        let bms = cfg().with_kv_cache(MlaKvLayout::I4mRopeI8);
        assert_eq!(mark(1, MlaKvLayout::I4mRopeI8), 3 * 28 * bms.page_bytes() + 106 * 64 * 512 * 2);
    }
}
