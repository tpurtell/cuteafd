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
//! [`BmsPageSealer`] (bound from the program manifest by [`super::bms_kernels`]): never
//! captured, so decode graphs and their census are unchanged, and only on steps that complete a
//! page. A family without BMS pages has no sealer and nothing here runs.
//!
//! GQA and MLA families share this plan and one launch path
//! ([`super::bms_kernels::ProgramSealer`]). A [`BmsSeal`] names a request's page by its pool
//! page and row; each rank's [`super::bms_kernels::SealPages`] maps it to the rank's own 64-row
//! page, or skips it when another rank holds the page. Under ContextSplit a page lives on one
//! rank, which alone staged its open rows: a prefill unit resuming inside a page
//! ([`PrefillSealer::resumes_page`]) seals it there before attention, and the family must hand
//! the sealed page to every peer whose gathered attention reads it before that attention
//! ([`super::bms_kernels::SplitPageSync`]); a family without that synchronization is refused
//! ([`cuteafd_core::BmsSplitResumeNotSynced`]).
use anyhow::{Context, Result};
use cuteafd_core::{committed_seals, max_verify_drafts, prefill_seal_rows, prefill_seals, prefill_unit_end,
    KV_BMS_SEAL_ROWS};
use super::prefill_pipeline::{sequence_units, Unit};
use std::ops::Range;

/// Whether packed prefill members `(start, rows)` may share one launch over BMS pages: each
/// member is one whole unit of that launch, so its rows must form a legal BMS unit (a member
/// resuming mid-page ends at or before that page's end; [`cuteafd_core::prefill_seals`]).
pub fn packable(chunks: &[(usize, usize)]) -> bool {
    chunks.iter().all(|&(start, rows)| rows > 0 && prefill_seals(start..start + rows, start + rows).is_ok())
}

/// One 64-token page of one request to seal: the pool page holding it, its first row in that
/// page, the request's open-page staging slot, and where the page's 64 BF16 rows are read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BmsSeal {
    pub slot: i32,
    pub unit: u32,
    pub row: u32,
    /// The page's first row in the prefill launch's own BMS rows; `-1` reads the request's
    /// open-page staging (every commit seal, and the prefill pages the writer staged:
    /// [`cuteafd_core::prefill_seal_rows`]).
    pub start: i32,
}

/// [`BmsSeal::start`] of a page read from open-page staging.
pub const FROM_STAGING: i32 = -1;

/// Where a seal launch runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SealSite {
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
pub trait BmsPageSealer {
    fn seal(&self, site: SealSite, seals: &[BmsSeal]) -> Result<()>;
}

/// The seal of the 64-token page `page` of a request in `slot` placed on `units` of
/// `page_rows` rows, reading its rows from staging.
fn locate(slot: i32, units: &[u32], page_rows: usize, page: usize) -> Result<BmsSeal> {
    anyhow::ensure!(page_rows > 0 && page_rows % KV_BMS_SEAL_ROWS == 0,
        "BMS pages need whole 64-row seal blocks, not {page_rows}-row pages");
    let position = page * KV_BMS_SEAL_ROWS;
    let unit = *units.get(position / page_rows)
        .with_context(|| format!("BMS seal of page {page} past the request's {} pool pages", units.len()))?;
    Ok(BmsSeal { slot, unit, row: u32::try_from(position % page_rows)?, start: FROM_STAGING })
}

/// The seals one request needs after its committed length moved from `before` to `after`.
pub fn commit_seals(slot: i32, units: &[u32], page_rows: usize, before: usize, after: usize)
    -> Result<Vec<BmsSeal>> {
    committed_seals(before, after).map(|page| locate(slot, units, page_rows, page)).collect()
}

/// Seal every page a commit completed, in one launch; no launch when none did.
pub fn seal_commits(sealer: &dyn BmsPageSealer, seals: &[BmsSeal]) -> Result<()> {
    if seals.is_empty() { return Ok(()); }
    sealer.seal(SealSite::Commit, seals)
}

/// The pieces an eager append over the rows `rows` runs as (teacher-forced decode scoring, a
/// decode-shaped cold replay). A request stages one open page, so with BMS pages each piece
/// ends in the page its first row opens, as the verify clamp ends a verify window, and commits
/// and seals before the next piece stages; without them the append is one piece.
pub fn append_pieces(rows: Range<usize>, bms: bool) -> impl Iterator<Item = Range<usize>> {
    let mut at = rows.start;
    std::iter::from_fn(move || (at < rows.end).then(|| {
        let end = if bms { rows.end.min(at + max_verify_drafts(at) + 1) } else { rows.end };
        let piece = at..end;
        at = end;
        piece
    }))
}

/// [`sequence_units`] of a prefill call of `span` rows resuming at position `start` (rows stay
/// relative to the call). On BMS pages (`bms`) a call resuming inside a page (an exact restore,
/// a later chunk or turn) finishes that page in its own first unit
/// ([`cuteafd_core::prefill_unit_end`]: no later row may overwrite its staged rows before it
/// seals), and the page-aligned rest is cut as usual. Without BMS pages, or from a page
/// boundary, exactly [`sequence_units`].
pub fn call_units(bms: bool, start: usize, span: usize, unit_rows: usize, waves: usize, layers: usize)
    -> Result<Vec<Unit>> {
    if !bms || start % KV_BMS_SEAL_ROWS == 0 { return sequence_units(span, unit_rows, waves, layers); }
    let lead = prefill_unit_end(start, start + span, unit_rows)? - start;
    let rest = if lead < span { sequence_units(span - lead, unit_rows, waves, layers)? } else { Vec::new() };
    Ok(std::iter::once(0..lead).chain(rest.into_iter().map(|unit| unit.rows.start + lead..unit.rows.end + lead))
        .enumerate().map(|(index, rows)| Unit { index, sequence: 0, segments: Vec::new(), rows, layers: 0..layers,
            slot: index % waves, barrier: false }).collect())
}

/// The units of a call of `rows` rows from position `start` on, as `cut` cuts them. With BMS pages (`bms`) a call that begins
/// inside a page and goes on behind it has the rows up to the page's end as a unit of their own, and `cut` gets the others.
pub fn units_behind_open_page(bms: bool, start: usize, rows: usize, cut: impl FnOnce(usize) -> Result<Vec<Range<usize>>>) -> Result<Vec<Range<usize>>> {
    let open = start % KV_BMS_SEAL_ROWS;
    let lead = if bms && open > 0 && open + rows > KV_BMS_SEAL_ROWS { KV_BMS_SEAL_ROWS - open } else { 0 };
    Ok((lead > 0).then_some(0..lead).into_iter().chain(cut(rows - lead)?.into_iter().map(|rows| lead + rows.start..lead + rows.end)).collect())
}

/// The calls that give the logits of all `rows` rows from `start` on: a call keeps those of its last unit, up to `logit_rows`.
/// With BMS pages (`bms`) one that begins inside a page ends with it at the latest, as its first unit does.
pub fn scored_calls(start: usize, rows: usize, logit_rows: usize, bms: bool) -> impl Iterator<Item = Range<usize>> {
    let mut at = 0;
    std::iter::from_fn(move || (at < rows).then(|| {
        let open = (start + at) % KV_BMS_SEAL_ROWS;
        let most = if bms && open > 0 { logit_rows.min(KV_BMS_SEAL_ROWS - open) } else { logit_rows };
        let call = at..rows.min(at + most);
        at = call.end;
        call
    }))
}

/// One prefill launch's seals: each member's unit of its call, merged for one launch per
/// layer and side of attention. A family's BMS prefill builds one per launch and calls it in
/// every BMS layer.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct PrefillSealer {
    before: Vec<BmsSeal>,
    after: Vec<BmsSeal>,
}

impl PrefillSealer {
    /// Add a member in `slot` on `units` running `unit` of a prefill call ending at `end`,
    /// its rows starting at launch row `first_row`.
    pub fn member(&mut self, slot: i32, units: &[u32], page_rows: usize, unit: Range<usize>, end: usize,
        first_row: usize) -> Result<()> {
        let seals = prefill_seals(unit.clone(), end)?;
        for page in seals.before {
            let mut seal = locate(slot, units, page_rows, page)?;
            if let Some(offset) = prefill_seal_rows(page, &unit, end) { seal.start = i32::try_from(first_row + offset)?; }
            self.before.push(seal);
        }
        if let Some(page) = seals.after { self.after.push(locate(slot, units, page_rows, page)?); }
        Ok(())
    }

    /// The immutable before/after plans for prepared-list preflight (#487).
    /// Preserve launch-local row origins; callers prepare each unit/member separately.
    pub fn lists(&self) -> [&[BmsSeal]; 2] { [&self.before, &self.after] }

    /// No seal in either list: the launch seals nothing.
    pub fn is_empty(&self) -> bool { self.before.is_empty() && self.after.is_empty() }

    /// Whether a member resumes inside a page this launch completes: a seal before attention
    /// read from the request's staging, not from the launch's own rows. Under ContextSplit that
    /// page's owner must seal it and synchronize it to its peers before any rank's attention
    /// ([`super::bms_kernels::SplitPageSync`]).
    #[allow(dead_code, reason = "a ContextSplit family plans its page synchronization with it (#420)")]
    pub fn resumes_page(&self) -> bool { self.before.iter().any(|seal| seal.start == FROM_STAGING) }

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

/// A sealer that logs each launch as `seal {layer}` (prefill) or `seal commit` into a log the
/// test's writer and attention stand-ins share, for the per-layer ordering tests.
#[cfg(any(test, feature = "test-support"))]
pub struct LoggingSealer(pub std::rc::Rc<std::cell::RefCell<Vec<String>>>);

#[cfg(any(test, feature = "test-support"))]
impl BmsPageSealer for LoggingSealer {
    fn seal(&self, site: SealSite, seals: &[BmsSeal]) -> Result<()> {
        let rows = if seals.iter().any(|seal| seal.start != FROM_STAGING) { " launch-rows" } else { "" };
        self.0.borrow_mut().push(match site {
            SealSite::Commit => "seal commit".into(),
            SealSite::PrefillBefore { layer } | SealSite::PrefillAfter { layer } => format!("seal {layer}{rows}"),
        });
        Ok(())
    }
}

/// One launch-rows scratch serves every layer: each layer's seals that read it come after that
/// layer's `write {layer}` and before the next layer's `write`.
#[cfg(any(test, feature = "test-support"))]
pub fn assert_layer_seal_order(log: &[String], layers: usize) {
    let at = |event: String| log.iter().position(|entry| *entry == event).unwrap_or_else(|| panic!("{event} in {log:?}"));
    for layer in 0..layers {
        let write = at(format!("write {layer}"));
        let next = (layer + 1 < layers).then(|| at(format!("write {}", layer + 1))).unwrap_or(log.len());
        let seals = log.iter().enumerate().filter(|(_, entry)| entry.starts_with(&format!("seal {layer} launch-rows")))
            .map(|(index, _)| index).collect::<Vec<_>>();
        assert!(!seals.is_empty(), "layer {layer} seals from its launch rows: {log:?}");
        assert!(seals.iter().all(|&seal| write < seal && seal < next), "layer {layer}: {log:?}");
    }
}

/// A sealer that records every launch, for tests of the trigger and of the shared scheduler.
#[cfg(any(test, feature = "test-support"))]
#[derive(Default)]
pub struct RecordingSealer {
    pub launches: std::cell::RefCell<Vec<(SealSite, Vec<BmsSeal>)>>,
}

#[cfg(any(test, feature = "test-support"))]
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

    /// Prefill of `prompt` rows in units ending at `ends`, `layers` BMS layers; each unit is
    /// its own launch, the member's rows first.
    fn prefill(prompt: usize, ends: &[usize], layers: usize) -> Vec<(SealSite, Vec<BmsSeal>)> {
        let sealer = RecordingSealer::default();
        let units: Vec<u32> = (0..prompt.div_ceil(64) as u32).map(|page| 100 + page).collect();
        let mut start = 0;
        for &end in ends {
            let mut seals = PrefillSealer::default();
            seals.member(3, &units, 64, start..end, prompt, 0).unwrap();
            for layer in 0..layers {
                seals.before_attention(&sealer, layer).unwrap();
                seals.after_attention(&sealer, layer).unwrap();
            }
            start = end;
        }
        sealer.launches.into_inner()
    }

    /// Pages `range` read from the launch's rows of a unit starting at `unit_start`.
    fn launched(range: Range<u32>, unit_start: u32) -> Vec<BmsSeal> {
        range.map(|page| BmsSeal { slot: 3, unit: 100 + page, row: 0, start: (64 * page - unit_start) as i32 }).collect()
    }

    /// Pages `range` read from staging.
    fn staged(range: Range<u32>) -> Vec<BmsSeal> {
        range.map(|page| BmsSeal { slot: 3, unit: 100 + page, row: 0, start: FROM_STAGING }).collect()
    }

    #[test]
    fn prefill_seals_around_each_layers_attention() {
        // prompt_len 64: only after attention, from the staged last page.
        assert_eq!(prefill(64, &[64], 2), [(SealSite::PrefillAfter { layer: 0 }, staged(0..1)),
            (SealSite::PrefillAfter { layer: 1 }, staged(0..1))]);
        // prompt_len 65: page 0 before attention from the launch's rows, page 1 stays open.
        assert_eq!(prefill(65, &[65], 1), [(SealSite::PrefillBefore { layer: 0 }, launched(0..1, 0))]);
        // prompt_len 128: page 0 before, page 1 after.
        assert_eq!(prefill(128, &[128], 1), [(SealSite::PrefillBefore { layer: 0 }, launched(0..1, 0)),
            (SealSite::PrefillAfter { layer: 0 }, staged(1..2))]);
        // prompt_len 8192 in four units: each page once, the last after attention.
        let launches = prefill(8192, &[2048, 4096, 6144, 8192], 1);
        assert_eq!(launches, [(SealSite::PrefillBefore { layer: 0 }, launched(0..32, 0)),
            (SealSite::PrefillBefore { layer: 0 }, launched(32..64, 2048)),
            (SealSite::PrefillBefore { layer: 0 }, launched(64..96, 4096)),
            (SealSite::PrefillBefore { layer: 0 }, launched(96..127, 6144)),
            (SealSite::PrefillAfter { layer: 0 }, staged(127..128))]);
        // Short prompts launch nothing.
        assert!(prefill(40, &[40], 4).is_empty());
    }

    /// A BMS call resuming mid-page finishes its page in its own unit; every unit then passes
    /// the prefill rule, and a call from a page boundary (or without BMS) plans as before.
    #[test]
    fn resumed_calls_finish_their_page_first() {
        let rows = |units: Vec<Unit>| units.into_iter().map(|unit| (unit.rows, unit.slot)).collect::<Vec<_>>();
        for start in [0, 64, 4096] {
            assert_eq!(call_units(true, start, 5000, 2048, 2, 4).unwrap(), sequence_units(5000, 2048, 2, 4).unwrap());
        }
        assert_eq!(call_units(false, 100, 5000, 2048, 2, 4).unwrap(), sequence_units(5000, 2048, 2, 4).unwrap());
        // A restore at 100: rows 100..128 first, then 2048-row units from the page boundary.
        assert_eq!(rows(call_units(true, 100, 5000, 2048, 2, 4).unwrap()),
            [(0..28, 0), (28..2076, 1), (2076..4124, 0), (4124..5000, 1)]);
        // A call inside one page is one unit.
        assert_eq!(rows(call_units(true, 100, 20, 2048, 3, 4).unwrap()), [(0..20, 0)]);
        for start in [1, 63, 100, 4095] {
            for span in [1, 27, 28, 29, 300, 8192] {
                let units = call_units(true, start, span, 2048, 3, 43).unwrap();
                assert_eq!(units.last().unwrap().rows.end, span);
                for (index, unit) in units.iter().enumerate() {
                    assert_eq!((unit.index, unit.slot, unit.layers.clone()), (index, index % 3, 0..43));
                    assert!(index == 0 || unit.rows.start == units[index - 1].rows.end);
                    prefill_seals(start + unit.rows.start..start + unit.rows.end, start + span)
                        .unwrap_or_else(|error| panic!("{start}+{span} unit {:?}: {error}", unit.rows));
                }
            }
        }
    }

    #[test]
    fn packed_members_share_one_launch_and_find_their_pool_pages() {
        let sealer = RecordingSealer::default();
        let mut seals = PrefillSealer::default();
        // 128-row pool pages hold two seal blocks each; member 5's rows follow member 0's 192.
        seals.member(0, &[7, 9], 128, 0..192, 192, 0).unwrap();
        seals.member(5, &[4], 128, 0..64, 64, 192).unwrap();
        // A mid-page resume (an exact restore at 100) seals its page from staging.
        seals.member(6, &[2, 8], 128, 100..128, 300, 256).unwrap();
        assert!(!seals.is_empty() && seals.resumes_page(), "member 6 resumes page 1 of its call");
        let mut whole = PrefillSealer::default();
        whole.member(0, &[7, 9], 128, 0..192, 192, 0).unwrap();
        assert!(!whole.resumes_page(), "pages sealed from the launch rows and the call's final page");
        seals.before_attention(&sealer, 0).unwrap();
        seals.after_attention(&sealer, 0).unwrap();
        assert_eq!(sealer.launches.into_inner(), [
            (SealSite::PrefillBefore { layer: 0 }, vec![BmsSeal { slot: 0, unit: 7, row: 0, start: 0 },
                BmsSeal { slot: 0, unit: 7, row: 64, start: 64 }, BmsSeal { slot: 6, unit: 2, row: 64, start: FROM_STAGING }]),
            (SealSite::PrefillAfter { layer: 0 }, vec![BmsSeal { slot: 0, unit: 9, row: 0, start: FROM_STAGING },
                BmsSeal { slot: 5, unit: 4, row: 0, start: FROM_STAGING }])]);
        assert!(PrefillSealer::default().member(0, &[1], 48, 0..64, 64, 0).is_err());
        assert!(PrefillSealer::default().member(0, &[1], 0, 0..64, 64, 0).is_err(), "zero-row pages");
        assert!(commit_seals(0, &[1], 0, 63, 64).is_err(), "zero-row pages");
        assert!(PrefillSealer::default().member(0, &[1], 64, 0..128, 128, 0).is_err(), "page past the request's units");
        assert!(PrefillSealer::default().member(0, &[1, 2], 64, 0..100, 128, 0).is_err(), "unaligned unit");
        assert!(PrefillSealer::default().member(0, &[1, 2, 3, 4, 5], 64, 100..300, 300, 0).is_err(), "straddling unit");
        assert!(PrefillSealer::default().is_empty());
    }

    /// Stage each piece into the one open-page slot, then commit and seal it: a row may only
    /// land in a slot row whose page is sealed or still its own.
    #[test]
    fn packed_members_must_each_be_a_legal_bms_unit() {
        assert!(packable(&[(0, 64), (128, 300), (100, 20), (100, 28)]));
        assert!(!packable(&[(0, 64), (100, 100)]), "a mid-page member past its page end needs two launches");
        assert!(!packable(&[(60, 10), (0, 20)]), "a resume at 60 crossing its page end");
        assert!(!packable(&[(0, 0)]));
    }

    fn eager_append(prefill: usize, rows: usize, pieces: &[Range<usize>]) -> Result<Vec<usize>> {
        let sealer = RecordingSealer::default();
        let units = [10, 11, 12];
        let mut staging = [None::<usize>; KV_BMS_SEAL_ROWS];
        let mut sealed = Vec::new();
        // The prefill ends inside page 0: its rows are staged there and nothing is sealed.
        assert!(prefill < KV_BMS_SEAL_ROWS);
        for row in &mut staging[..prefill] { *row = Some(0); }
        assert_eq!(pieces.iter().flat_map(Clone::clone).collect::<Vec<_>>(), (prefill..prefill + rows).collect::<Vec<_>>());
        for piece in pieces {
            for position in piece.clone() {
                let page = position / KV_BMS_SEAL_ROWS;
                if let Some(held) = staging[position % KV_BMS_SEAL_ROWS].filter(|&held| held != page && !sealed.contains(&held)) {
                    anyhow::bail!("position {position} overwrites unsealed page {held}");
                }
                staging[position % KV_BMS_SEAL_ROWS] = Some(page);
            }
            seal_commits(&sealer, &commit_seals(0, &units, 64, piece.start, piece.end)?)?;
            sealed.extend(sealer.launches.borrow_mut().drain(..).flat_map(|(_, seals)| seals)
                .map(|seal| units.iter().position(|&unit| unit == seal.unit).unwrap()));
        }
        Ok(sealed)
    }

    #[test]
    fn eager_appends_seal_each_page_before_the_next_one_stages() {
        for (prefill, rows, split) in [(63, 2, vec![63..64, 64..65]), (62, 3, vec![62..64, 64..65])] {
            let pieces = append_pieces(prefill..prefill + rows, true).collect::<Vec<_>>();
            assert_eq!(pieces, split);
            assert_eq!(eager_append(prefill, rows, &pieces).unwrap(), [0], "page 0 sealed before row 64 stages");
            let whole = [prefill..prefill + rows];
            assert_eq!(append_pieces(whole[0].clone(), false).collect::<Vec<_>>(), whole);
            assert_eq!(eager_append(prefill, rows, &whole).unwrap_err().to_string(),
                "position 64 overwrites unsealed page 0");
        }
        let pieces = append_pieces(0..200, true).collect::<Vec<_>>();
        assert_eq!(pieces, [0..64, 64..128, 128..192, 192..200]);
        assert_eq!(eager_append(0, 200, &pieces).unwrap(), [0, 1, 2]);
        assert!(pieces.iter().all(|piece| piece.len() <= max_verify_drafts(piece.start) + 1));
        assert_eq!(append_pieces(5..5, true).count(), 0);
    }

    #[test]
    fn commits_launch_only_when_they_complete_a_page() {
        let sealer = RecordingSealer::default();
        let units = [10, 11, 12];
        for (before, after) in [(60, 63), (63, 64), (64, 66), (100, 128), (128, 129)] {
            seal_commits(&sealer, &commit_seals(2, &units, 64, before, after).unwrap()).unwrap();
        }
        assert_eq!(sealer.launches.into_inner(), [
            (SealSite::Commit, vec![BmsSeal { slot: 2, unit: 10, row: 0, start: FROM_STAGING }]),
            (SealSite::Commit, vec![BmsSeal { slot: 2, unit: 11, row: 0, start: FROM_STAGING }])]);
        assert!(commit_seals(2, &units, 64, 190, 260).is_err(), "page past the request's units");
    }
}
