//! Design B BMS page sealing in the shared serve loop (RFC #402 C4). A page's block means are
//! written once, when it holds 64 committed tokens:
//! - in prefill, per BMS layer, around that layer's attention ([`PrefillSealer`]): the pages
//!   below the call's last page before it, the call's final page after it when the call ends on
//!   a page boundary;
//! - in decode and verify, right after the host commit (or rewind) that completed a page
//!   ([`seal_commits`]), on the engine stream, before the next step, any prefix capture or fork
//!   and host offload. The shared scheduler's accept hook and its eager appends call it; the
//!   verify clamp keeps that to at most one page per request and commit.
//!
//! The seal is one direct, precompiled launch a family's BMS kernels provide through
//! [`BmsPageSealer`]: never captured, so decode graphs and their census are unchanged, and only
//! on steps that complete a page. A family without BMS pages has no sealer and nothing here runs.
use anyhow::{Context, Result};
use cuteafd_core::{committed_seals, prefill_seals, KV_BMS_SEAL_ROWS};
use std::ops::Range;

/// One 64-token page of one request to seal: the pool page holding it, its first row in that
/// page, and the request's open-page staging slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BmsSeal {
    pub slot: i32,
    pub unit: u32,
    pub row: u32,
}

/// Where a seal launch runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code, reason = "each family's BMS rollout seals its prefill layers")]
pub(crate) enum SealSite {
    /// Every BMS layer, after a host commit.
    Commit,
    /// One BMS layer of a prefill unit, before its attention.
    PrefillBefore { layer: usize },
    /// One BMS layer of a prefill unit, after its attention: the call's final page.
    PrefillAfter { layer: usize },
}

/// A family's precompiled seal launch (the BMS kernels, B2/B3). `seal` enqueues one direct
/// launch over `seals` (never empty) on the family's engine stream: it reads each page's
/// staged BF16 rows (and, in prefill, the launch's own rows), writes the page's re-quantized
/// records and its block headers, and is ordered before whatever that stream runs next.
pub(crate) trait BmsPageSealer {
    fn seal(&self, site: SealSite, seals: &[BmsSeal]) -> Result<()>;
}

/// The seal of the 64-token page `page` of a request in `slot` placed on `units` of
/// `page_rows` rows.
fn locate(slot: i32, units: &[u32], page_rows: usize, page: usize) -> Result<BmsSeal> {
    anyhow::ensure!(page_rows > 0 && page_rows % KV_BMS_SEAL_ROWS == 0,
        "BMS pages need whole 64-row seal blocks, not {page_rows}-row pages");
    let position = page * KV_BMS_SEAL_ROWS;
    let unit = *units.get(position / page_rows)
        .with_context(|| format!("BMS seal of page {page} past the request's {} pool pages", units.len()))?;
    Ok(BmsSeal { slot, unit, row: u32::try_from(position % page_rows)? })
}

/// The seals one request needs after its committed length moved from `before` to `after`.
pub(crate) fn commit_seals(slot: i32, units: &[u32], page_rows: usize, before: usize, after: usize)
    -> Result<Vec<BmsSeal>> {
    committed_seals(before, after).map(|page| locate(slot, units, page_rows, page)).collect()
}

/// Seal every page a commit completed, in one launch; no launch when none did.
pub(crate) fn seal_commits(sealer: &dyn BmsPageSealer, seals: &[BmsSeal]) -> Result<()> {
    if seals.is_empty() { return Ok(()); }
    sealer.seal(SealSite::Commit, seals)
}

/// One prefill launch's seals: each member's unit of its call, merged for one launch per
/// layer and side of attention. A family's BMS prefill builds one per launch and calls it in
/// every BMS layer.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
#[allow(dead_code, reason = "each family's BMS rollout seals its prefill layers")]
pub(crate) struct PrefillSealer {
    before: Vec<BmsSeal>,
    after: Vec<BmsSeal>,
}

#[allow(dead_code, reason = "each family's BMS rollout seals its prefill layers")]
impl PrefillSealer {
    /// Add a member in `slot` on `units` running `unit` of a prefill call ending at `end`.
    pub fn member(&mut self, slot: i32, units: &[u32], page_rows: usize, unit: Range<usize>, end: usize) -> Result<()> {
        let seals = prefill_seals(unit, end)?;
        for page in seals.before { self.before.push(locate(slot, units, page_rows, page)?); }
        if let Some(page) = seals.after { self.after.push(locate(slot, units, page_rows, page)?); }
        Ok(())
    }

    /// Before `layer`'s attention.
    pub fn before_attention(&self, sealer: &dyn BmsPageSealer, layer: usize) -> Result<()> {
        if self.before.is_empty() { return Ok(()); }
        sealer.seal(SealSite::PrefillBefore { layer }, &self.before)
    }

    /// After `layer`'s attention.
    pub fn after_attention(&self, sealer: &dyn BmsPageSealer, layer: usize) -> Result<()> {
        if self.after.is_empty() { return Ok(()); }
        sealer.seal(SealSite::PrefillAfter { layer }, &self.after)
    }
}

/// A sealer that records every launch, for tests of the trigger and of the shared scheduler.
#[cfg(test)]
#[derive(Default)]
pub(crate) struct RecordingSealer {
    pub launches: std::cell::RefCell<Vec<(SealSite, Vec<BmsSeal>)>>,
}

#[cfg(test)]
impl BmsPageSealer for RecordingSealer {
    fn seal(&self, site: SealSite, seals: &[BmsSeal]) -> Result<()> {
        assert!(!seals.is_empty(), "a seal launch always has pages");
        self.launches.borrow_mut().push((site, seals.to_vec()));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Prefill of `prompt` rows in units ending at `ends`, `layers` BMS layers.
    fn prefill(prompt: usize, ends: &[usize], layers: usize) -> Vec<(SealSite, Vec<BmsSeal>)> {
        let sealer = RecordingSealer::default();
        let units: Vec<u32> = (0..prompt.div_ceil(64) as u32).map(|page| 100 + page).collect();
        let mut start = 0;
        for &end in ends {
            let mut seals = PrefillSealer::default();
            seals.member(3, &units, 64, start..end, prompt).unwrap();
            for layer in 0..layers {
                seals.before_attention(&sealer, layer).unwrap();
                seals.after_attention(&sealer, layer).unwrap();
            }
            start = end;
        }
        sealer.launches.into_inner()
    }

    fn pages(range: Range<u32>) -> Vec<BmsSeal> { range.map(|page| BmsSeal { slot: 3, unit: 100 + page, row: 0 }).collect() }

    #[test]
    fn prefill_seals_around_each_layers_attention() {
        // prompt_len 64: only after attention.
        assert_eq!(prefill(64, &[64], 2), [(SealSite::PrefillAfter { layer: 0 }, pages(0..1)),
            (SealSite::PrefillAfter { layer: 1 }, pages(0..1))]);
        // prompt_len 65: page 0 before attention, page 1 stays open.
        assert_eq!(prefill(65, &[65], 1), [(SealSite::PrefillBefore { layer: 0 }, pages(0..1))]);
        // prompt_len 128: page 0 before, page 1 after.
        assert_eq!(prefill(128, &[128], 1), [(SealSite::PrefillBefore { layer: 0 }, pages(0..1)),
            (SealSite::PrefillAfter { layer: 0 }, pages(1..2))]);
        // prompt_len 8192 in four units: each page once, the last after attention.
        let launches = prefill(8192, &[2048, 4096, 6144, 8192], 1);
        assert_eq!(launches, [(SealSite::PrefillBefore { layer: 0 }, pages(0..32)),
            (SealSite::PrefillBefore { layer: 0 }, pages(32..64)), (SealSite::PrefillBefore { layer: 0 }, pages(64..96)),
            (SealSite::PrefillBefore { layer: 0 }, pages(96..127)), (SealSite::PrefillAfter { layer: 0 }, pages(127..128))]);
        // Short prompts launch nothing.
        assert!(prefill(40, &[40], 4).is_empty());
    }

    #[test]
    fn packed_members_share_one_launch_and_find_their_pool_pages() {
        let sealer = RecordingSealer::default();
        let mut seals = PrefillSealer::default();
        // 128-row pool pages hold two seal blocks each.
        seals.member(0, &[7, 9], 128, 0..192, 192).unwrap();
        seals.member(5, &[4], 128, 0..64, 64).unwrap();
        seals.before_attention(&sealer, 0).unwrap();
        seals.after_attention(&sealer, 0).unwrap();
        assert_eq!(sealer.launches.into_inner(), [
            (SealSite::PrefillBefore { layer: 0 }, vec![BmsSeal { slot: 0, unit: 7, row: 0 }, BmsSeal { slot: 0, unit: 7, row: 64 }]),
            (SealSite::PrefillAfter { layer: 0 }, vec![BmsSeal { slot: 0, unit: 9, row: 0 }, BmsSeal { slot: 5, unit: 4, row: 0 }])]);
        assert!(PrefillSealer::default().member(0, &[1], 48, 0..64, 64).is_err());
        assert!(PrefillSealer::default().member(0, &[1], 0, 0..64, 64).is_err(), "zero-row pages");
        assert!(commit_seals(0, &[1], 0, 63, 64).is_err(), "zero-row pages");
        assert!(PrefillSealer::default().member(0, &[1], 64, 0..128, 128).is_err(), "page past the request's units");
        assert!(PrefillSealer::default().member(0, &[1, 2], 64, 0..100, 128).is_err(), "unaligned unit");
    }

    #[test]
    fn commits_launch_only_when_they_complete_a_page() {
        let sealer = RecordingSealer::default();
        let units = [10, 11, 12];
        for (before, after) in [(60, 63), (63, 64), (64, 66), (100, 128), (128, 129)] {
            seal_commits(&sealer, &commit_seals(2, &units, 64, before, after).unwrap()).unwrap();
        }
        assert_eq!(sealer.launches.into_inner(), [(SealSite::Commit, vec![BmsSeal { slot: 2, unit: 10, row: 0 }]),
            (SealSite::Commit, vec![BmsSeal { slot: 2, unit: 11, row: 0 }])]);
        assert!(commit_seals(2, &units, 64, 190, 260).is_err(), "page past the request's units");
    }
}
