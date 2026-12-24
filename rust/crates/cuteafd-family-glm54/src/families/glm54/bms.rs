//! BMS records (`i4m`): while a page of 64 rows is still filling up, its rows also lie next to the banks in BF16. Once it is
//! full, a seal launch turns them into the records that stay, with a header per quarter of the page. That happens in every
//! history bank and in every window bank, whose pages have ids of their own.
//!
//! As for GLM-5.3: one GPU, no graphs, one prefill unit at a time, and no step crosses the end of a page.
use super::{owners::Owner, window::WindowPool};
use crate::shared::{
    bms_kernels::{bind_mla, staging_slot_stride, MlaPrograms, MlaSealLayer, ProgramSealer, RankSealer, SealPages},
    bms_mla::{bms::{launch_seals, page_programs, staging_slots, Member}, bms_state::allocate},
    bms_seal::{seal_commits, BmsSeal, PrefillSealer},
    memory::{device::{Allocation, Device}, BmsOwner},
    prefix::view,
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{BmsMarkSegment, BmsStaging, KV_BMS_LAUNCH_ROWS_OWNER, KV_BMS_SEAL_LIST_OWNER, KV_BMS_STAGING_OWNER, KV_BMS_STAGING_SLOTS_OWNER};
use cuteafd_ffi::{programs::Programs, CuteafdDeviceBuffer as Buffer};
use cuteafd_loader_glm54::families::glm54::{cache::bms_banks, window::PAGE_ROWS, CacheLayout, GlmLoopConfig};
use cuteafd_loader_placement::placement::bms::BmsCharges;
use std::{ffi::c_void, rc::Rc};

/// What a deployment with BMS records may be.
pub fn check(cfg: &GlmLoopConfig, gpus: usize, waves: usize, decode_rows: usize) -> Result<()> {
    if !cfg.kv_cache.is_bms() { return Ok(()); }
    let kv = cfg.kv_cache;
    ensure!(gpus == 1, "GLM-5.4 runs {kv} KV on one GPU only (two: #1239)");
    ensure!(waves == 1, "GLM-5.4 prefills one unit at a time with {kv} KV: PREFILL_WAVES=1, not {waves}");
    ensure!(decode_rows <= PAGE_ROWS, "GLM-5.4 decodes up to {PAGE_ROWS} rows a step with {kv} KV, not {decode_rows}");
    Ok(())
}

/// The BF16 rows of every request's open pages, by slot and bank. The prefix cache copies them, too.
#[derive(Clone)]
pub struct OpenPages<'a> {
    pub staging: BmsStaging,
    rows: Rc<Allocation<'a>>,
}

impl OpenPages<'_> {
    /// Of `bank` in the first slot. The windows follow the history banks.
    pub fn bank(&self, bank: usize) -> Result<Buffer> {
        let offset = self.staging.offset(0, bank).with_context(|| format!("GLM-5.4 has no open page of bank {bank}"))?;
        view(self.rows.buffer, offset, self.rows.buffer.bytes - offset)
    }

    pub fn segment(&self) -> BmsMarkSegment { self.staging.mark_segment() }

    /// All banks of `slot`, laid out as in a snapshot.
    pub fn slot(&self, slot: usize) -> Result<Buffer> {
        let offset = self.staging.offset(slot, 0).with_context(|| format!("GLM-5.4 has no open pages of slot {slot}"))?;
        view(self.rows.buffer, offset, self.segment().bytes())
    }
}

/// The seals of a prefill unit in the history banks and in the windows.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct UnitSeals {
    pub history: PrefillSealer,
    pub window: PrefillSealer,
}

/// A sequence in a prefill unit: its pages, its rows in the unit, and where the call ends.
pub struct Part<'p> {
    pub slot: usize,
    pub pages: &'p [u32],
    pub rows: std::ops::Range<usize>,
    pub end: usize,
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
    let slots = staging_slots(parts.iter().map(|part| (part.slot, part.rows.clone(), Some(part.end))))?;
    let ids = parts.iter().map(|part| window_ids(window, part.slot)).collect::<Result<Vec<_>>>()?;
    let seals = |pages: &dyn Fn(usize) -> Vec<u32>| {
        let (mut first, held) = (0, (0..parts.len()).map(pages).collect::<Vec<_>>());
        let members = parts.iter().zip(&held).map(|(part, pages)| {
            let first_row = first;
            first += part.rows.len();
            Member { slot: part.slot, pages, unit: part.rows.clone(), end: part.end, first_row }
        }).collect::<Vec<_>>();
        launch_seals(&members, PAGE_ROWS)
    };
    let seals = UnitSeals { history: seals(&|n| parts[n].pages.to_vec())?, window: seals(&|n| ids[n].clone())? };
    ensure!(seals.window.lists().iter().all(|list| list.iter().all(|seal| seal.unit != u32::MAX)), "GLM-5.4 seals a window page it has given back");
    Ok((slots, seals))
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

/// The seal programs of one GPU and what they and the writers need besides the caches.
pub struct Bms<'a> {
    /// First, as they hold addresses of the others. History, then windows.
    sealers: [ProgramSealer<'a>; 2],
    pub open: OpenPages<'a>,
    pub launch_rows: Allocation<'a>,
    lists: [Allocation<'a>; 2],
    /// For a decode step's rows, then for a unit's.
    slots: Allocation<'a>,
    decode_rows: usize,
    /// The pages that commits have completed, each in all banks.
    #[cfg(test)]
    pub committed: std::cell::Cell<usize>,
}

impl<'a> Bms<'a> {
    /// `bank` gives the records of a history bank, the window pages of a looped one included. The seals run on `stream`, as
    /// everything that reads or writes the banks does.
    pub fn new(device: Device<'a>, stream: *mut c_void, programs: &Programs<'a>, cfg: &GlmLoopConfig, layout: &CacheLayout,
        bank: impl Fn(usize) -> Result<Buffer>, sequences: usize, decode_rows: usize, unit_rows: usize) -> Result<Self> {
        let banks = bms_banks(cfg);
        let charges = BmsCharges::new(banks as u64, sequences as u64, decode_rows as u64, unit_rows as u64).map_err(|error| anyhow::anyhow!("{error:?}"))?;
        let owned = charges.owners().map_err(|error| anyhow::anyhow!("{error:?}"))?;
        let bytes = |name| owned.iter().find(|(owner, _)| *owner == name).map(|&(_, bytes)| bytes).with_context(|| format!("no size for {name}"));
        let open = OpenPages { staging: charges.staging, rows: Rc::new(allocate(device, BmsOwner::OpenPages, bytes(KV_BMS_STAGING_OWNER)?)?) };
        let launch_rows = allocate(device, BmsOwner::LaunchRows, bytes(KV_BMS_LAUNCH_ROWS_OWNER)?)?;
        let list = || allocate(device, BmsOwner::SealList, bytes(KV_BMS_SEAL_LIST_OWNER)?);
        let lists = [list()?, list()?];
        let slots = allocate(device, BmsOwner::StagingSlots, bytes(KV_BMS_STAGING_SLOTS_OWNER)?)?;
        let programs_of = page_programs("glm54", cfg.kv_cache, [true]);
        let owner = programs_of.first().context("GLM-5.4's KV has no seals")?.owner;
        ensure!(owner.page().stride() == layout.page_bytes, "GLM-5.4's seals write pages of {} bytes, the cache has {}", owner.page().stride(), layout.page_bytes);
        let names: [String; 3] = programs_of.into_iter().map(|program| program.name).collect::<Vec<_>>().try_into().map_err(|names| anyhow::anyhow!("seals {names:?}"))?;
        let sealer = |list: &Allocation<'a>, banks: Vec<(usize, usize)>| {
            let layers = banks.into_iter().map(|(open_bank, records)| Ok(Some(MlaSealLayer { staging: open.bank(open_bank)?.ptr,
                rows: launch_rows.buffer.ptr, bank: bank(records)? }))).collect::<Result<Vec<_>>>()?;
            // The writers of the records have the open pages built in, so the separate one is only checked.
            let MlaPrograms { seals, .. } = bind_mla(device, programs, &names, owner, unit_rows)?;
            // SAFETY: all of it is memory of `device`, the banks that of the engine's cache. The engine drains `stream` before
            // it frees any of it, and nobody else writes these pages.
            let rank = unsafe { RankSealer::mla(device, stream, seals, list.buffer, staging_slot_stride(open.staging)?, layers,
                SealPages::Whole { pool_rows: PAGE_ROWS })? };
            Ok::<_, anyhow::Error>(ProgramSealer::new(vec![rank.with_launch_rows(charges.launch.rows)?]))
        };
        let sealers = [sealer(&lists[0], (0..layout.banks).map(|bank| (bank, bank)).collect())?,
            sealer(&lists[1], layout.looped.clone().enumerate().map(|(n, bank)| (layout.banks + n, bank)).collect())?];
        let out = Self { sealers, open, launch_rows, lists, slots, decode_rows, #[cfg(test)] committed: Default::default() };
        for decode in [true, false] {
            let table = out.slots(decode)?;
            // SAFETY: a live buffer of this device, which only this stream uses.
            device.run(|| unsafe { device.library.reserve_h2d_ordered(table, stream) })?;
        }
        Ok(out)
    }

    /// The table of a decode step or of a prefill unit.
    pub fn slots(&self, decode: bool) -> Result<Buffer> {
        let split = self.decode_rows * 4;
        if decode { view(self.slots.buffer, 0, split) } else { view(self.slots.buffer, split, self.slots.buffer.bytes - split) }
    }

    /// In front of the attention over a bank the unit's full pages, or `after` it the page that ends the call.
    pub fn seal(&self, layout: &CacheLayout, seals: &UnitSeals, bank: usize, second: bool, after: bool) -> Result<()> {
        let (sealer, seals, layer) = if second { (&self.sealers[1], &seals.window, bank - layout.looped.start) } else { (&self.sealers[0], &seals.history, bank) };
        if after { seals.after_attention(sealer, layer) } else { seals.before_attention(sealer, layer) }
    }

    /// The pages that accepted rows have completed, in all banks. The windows end where the sequences do.
    pub fn seal_committed(&self, seals: &[BmsSeal], window: &WindowPool) -> Result<()> {
        #[cfg(test)]
        self.committed.set(self.committed.get() + seals.len());
        let windows = window_commits(seals, window)?;
        seal_commits(&self.sealers[0], seals)?;
        seal_commits(&self.sealers[1], &windows)
    }

    /// By the names of the plan. The pinned copies of `lists` and tables are asked for with `pinned`.
    pub fn owners(&self, gpu: usize, pinned: impl Fn(String, Buffer) -> Result<Owner>) -> Result<Vec<Owner>> {
        let id = |name: &str| format!("glm54.bms.{gpu}.{}", name.replace(' ', "_"));
        let mut out = vec![Owner::device(id(KV_BMS_STAGING_OWNER), gpu, self.open.rows.buffer),
            Owner::device(id(KV_BMS_LAUNCH_ROWS_OWNER), gpu, self.launch_rows.buffer), Owner::device(id(KV_BMS_STAGING_SLOTS_OWNER), gpu, self.slots.buffer)];
        for (name, list) in ["seal.history", "seal.window"].into_iter().zip(&self.lists) {
            out.push(Owner::device(id(name), gpu, list.buffer));
            out.push(pinned(id(&format!("{name}.upload")), list.buffer)?);
        }
        for (name, decode) in [("slots.decode.upload", true), ("slots.prefill.upload", false)] { out.push(pinned(id(name), self.slots(decode)?)?); }
        Ok(out)
    }

    /// What tests fill with other values.
    #[cfg(test)]
    pub fn buffers(&self) -> [Buffer; 2] { [self.open.rows.buffer, self.launch_rows.buffer] }
}
