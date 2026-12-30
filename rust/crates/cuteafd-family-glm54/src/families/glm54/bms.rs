//! BMS records (`i4m`): while a page of 64 rows is still filling up, its rows also lie next to the banks in BF16. Once it is
//! full, a seal launch turns them into the records that stay, with a header per quarter of the page. That happens in every
//! history bank and in every window bank, whose pages have ids of their own.
//!
//! As for GLM-5.3: one GPU, no graphs, one prefill unit at a time, and no step crosses the end of a page.
use std::rc::Rc;
use cuteafd_core::BmsStaging;
use crate::shared::{
    bms_kernels::{bind_mla, staging_slot_stride, MlaPrograms, MlaSealLayer, ProgramSealer, RankSealer, SealPages},
    bms_seal::seal_commits, memory::device::{Allocation, Stream}, prefix::view,
};
use super::window::WindowPool;
use crate::shared::{
    bms_mla::{bms::page_programs, open_pages::{unit_seals, unit_slots, CardPages, Setup}},
    bms_seal::{BmsSeal, PrefillSealer},
    memory::device::Device,
};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{programs::Programs, CuteafdDeviceBuffer as Buffer};
use cuteafd_loader_glm54::families::glm54::{window::PAGE_ROWS, CacheLayout, GlmLoopConfig};
use std::ffi::c_void;

pub use crate::shared::bms_mla::open_pages::{OpenPages, Part};

/// What a deployment with BMS records may be.
pub fn check(cfg: &GlmLoopConfig, gpus: usize, waves: usize, decode_rows: usize) -> Result<()> {
    if !cfg.kv_cache.is_bms() { return Ok(()); }
    let kv = cfg.kv_cache;
    ensure!(gpus == 1, "GLM-5.4 runs {kv} KV on one GPU only (two: #1239)");
    ensure!(waves == 1, "GLM-5.4 prefills one unit at a time with {kv} KV: PREFILL_WAVES=1, not {waves}");
    ensure!(decode_rows <= PAGE_ROWS, "GLM-5.4 decodes up to {PAGE_ROWS} rows a step with {kv} KV, not {decode_rows}");
    Ok(())
}

/// A native predictor owns one open page per slot, plus one per prefix mark.
/// Its committed frontier trails the target by a row. Never seal it with the target.
pub(super) struct Draft<'a> {
    sealer: ProgramSealer<'a>,
    pub open: OpenPages<'a>,
    // The sealer stores raw addresses. Retain each owner until the sealer drops.
    _bank: Rc<Allocation<'a>>,
    _target: Rc<Bms<'a>>,
    _stream: Rc<Stream<'a>>,
}

impl<'a> Draft<'a> {
    /// The target and predictor run serially on this stream, so they can use
    /// the same upload list, slot table and launch-row storage.
    pub fn bind(target: &Rc<Bms<'a>>, stream: &Rc<Stream<'a>>, programs: &Programs<'a>, cfg: &GlmLoopConfig,
        layout: &CacheLayout, unit_rows: usize, staging: BmsStaging, records: Rc<Allocation<'a>>) -> Result<Self> {
        let device = stream.device;
        ensure!(staging.layers == 1 && staging.channels == cuteafd_core::KV_BMS_MLA_CHANNELS, "invalid MTP BMS shape");
        let open = OpenPages::allocate(device, "GLM-5.4 MTP", staging)?;
        let names = page_programs("glm54", cfg.kv_cache, [true]);
        let owner = names.first().context("missing native MTP seal programs")?.owner;
        ensure!(owner.page().stride() == layout.page_bytes, "native MTP BMS record size mismatch");
        let names = names.into_iter().map(|p| p.name).collect::<Vec<_>>().try_into()
            .map_err(|_| anyhow::anyhow!("invalid MTP BMS program set"))?;
        let MlaPrograms { seals, .. } = bind_mla(device, programs, &names, owner, unit_rows)?;
        // The arena allocation has a rounded tail. Only complete bank pages belong to the sealer.
        let bank = view(records.buffer, 0, layout.bank(0).len())?;
        let layer = MlaSealLayer { staging: open.bank(0)?.ptr, rows: target.pages.launch_rows.buffer.ptr, bank };
        // SAFETY: this object retains every allocation and the stream. The engine
        // drains it before dropping the predictor and target's shared list.
        let rank = unsafe { RankSealer::mla(device, stream.raw, seals, target.pages.seal_list(0)?,
            staging_slot_stride(staging)?, vec![Some(layer)], SealPages::Whole { pool_rows: PAGE_ROWS })? };
        Ok(Self { sealer: ProgramSealer::new(vec![rank]), open, _bank: records, _target: target.clone(), _stream: stream.clone() })
    }

    pub fn seal(&self, seals: &[BmsSeal]) -> Result<()> { seal_commits(&self.sealer, seals) }
}

/// The seals of a prefill unit in the history banks and in the windows.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct UnitSeals {
    pub history: PrefillSealer,
    pub window: PrefillSealer,
}

/// The window pages of `slot` by logical page. Those it does not hold are past any pool.
fn window_ids(window: &WindowPool, slot: usize) -> Result<Vec<u32>> {
    let mut ids = Vec::new();
    for page in window.pages(slot)? {
        ids.resize(page.logical, u32::MAX);
        ids.push(page.id);
    }
    Ok(ids)
}

/// The slot of the open page for every row of a unit, -1 for the rows of pages that are complete at once, and its seals.
pub fn unit(parts: &[Part<'_>], window: &WindowPool) -> Result<(Vec<i32>, UnitSeals)> {
    let ids = parts.iter().map(|part| window_ids(window, part.slot)).collect::<Result<Vec<_>>>()?;
    let seals = UnitSeals { history: unit_seals(parts, PAGE_ROWS, |n| parts[n].pages)?, window: unit_seals(parts, PAGE_ROWS, |n| &ids[n])? };
    ensure!(seals.window.lists().iter().all(|list| list.iter().all(|seal| seal.unit != u32::MAX)), "GLM-5.4 seals a window page it has given back");
    Ok((unit_slots(parts)?, seals))
}

/// The windows' pages that end with the history pages `seals` of a commit. A step ends at the latest with the page it began in,
/// so a sequence completes one page at most, and that is the last full one in front of its length.
pub fn window_commits(seals: &[BmsSeal], window: &WindowPool) -> Result<Vec<BmsSeal>> {
    seals.iter().enumerate().map(|(n, seal)| {
        let slot = usize::try_from(seal.slot)?;
        ensure!(seals[..n].iter().all(|other| other.slot != seal.slot), "GLM-5.4 slot {slot} completes two pages in one step");
        let logical = (window.len(slot)? / PAGE_ROWS).checked_sub(1).with_context(|| format!("GLM-5.4 slot {slot} has no full page"))?;
        let page = window.pages(slot)?.find(|page| page.logical == logical)
            .with_context(|| format!("GLM-5.4 window of slot {slot} no longer has page {logical}"))?;
        Ok(BmsSeal { unit: page.id, ..*seal })
    }).collect()
}

/// The open pages of the card and the two seal lists: the first for the history banks, the second for the windows.
pub struct Bms<'a> {
    pub pages: CardPages<'a>,
    /// The pages that commits have completed, each in all banks.
    #[cfg(test)]
    pub committed: std::cell::Cell<usize>,
}

impl<'a> Bms<'a> {
    /// `bank` gives the records of a history bank, the window pages of a looped one included. The seals run on `stream`, as
    /// everything that reads or writes the banks does.
    pub fn new(device: Device<'a>, stream: *mut c_void, programs: &Programs<'a>, cfg: &GlmLoopConfig, layout: &CacheLayout,
        bank: impl Fn(usize) -> Result<Buffer>, sequences: usize, decode_rows: usize, unit_rows: usize) -> Result<Self> {
        let programs_of = page_programs("glm54", cfg.kv_cache, [true]);
        let owner = programs_of.first().context("GLM-5.4's KV has no seals")?.owner;
        let names = programs_of.into_iter().map(|program| program.name).collect::<Vec<_>>().try_into().map_err(|names| anyhow::anyhow!("seals {names:?}"))?;
        let banks = vec![("seal.history", (0..layout.banks).map(&bank).collect::<Result<Vec<_>>>()?),
            ("seal.window", layout.looped.clone().map(&bank).collect::<Result<_>>()?)];
        let setup = Setup { family: "GLM-5.4", id: "glm54", names: &names, owner, page_bytes: layout.page_bytes, pool_rows: PAGE_ROWS, sequences, decode_rows, unit_rows };
        // SAFETY: the banks are those of the engine's cache. The engine drains `stream` before it frees any of it, and nobody
        // else writes these pages.
        Ok(Self { pages: unsafe { CardPages::new(device, stream, programs, &setup, banks)? }, #[cfg(test)] committed: Default::default() })
    }

    /// In front of the attention over a bank the unit's full pages, or `after` it the page that ends the call.
    pub fn seal(&self, layout: &CacheLayout, seals: &UnitSeals, bank: usize, second: bool, after: bool) -> Result<()> {
        if second { self.pages.seal(1, bank - layout.looped.start, &seals.window, after) } else { self.pages.seal(0, bank, &seals.history, after) }
    }

    /// The pages that accepted rows have completed, in all banks. The windows end where the sequences do.
    pub fn seal_committed(&self, seals: &[BmsSeal], window: &WindowPool) -> Result<()> {
        #[cfg(test)]
        self.committed.set(self.committed.get() + seals.len());
        let windows = window_commits(seals, window)?;
        self.pages.seal_committed(0, seals)?;
        self.pages.seal_committed(1, &windows)
    }
}
