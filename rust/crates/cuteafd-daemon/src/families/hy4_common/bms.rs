//! Design B BMS KV pages (RFC #402) in the Hy4 and Hy4-flash runtimes: the open-page writer,
//! the seal launches and the operands one rank owns, bound through the shared MLA binding
//! ([`crate::shared::bms_kernels::bind_mla`], Option (a)). Hy4 seals all 78 DSA layers; Hy4-flash its
//! full-history DSA layers only (the SWA-512 rings keep their own record, RFC C2). A family
//! binds a [`BmsRank`] only when its launch stores BMS pages, which needs the BMS programs: a
//! launch without them was refused before any allocation (`hy4_records::require_installed`).
//!
//! Two-GPU BMS launches run ContextSplit (#483; integer records refuse the head split): each rank
//! holds the parity pages `page % 2 == rank` ([`SealPages::Parity`]) and seals them after decode
//! and verify commits. A gathered prefill writes and seals a logical copy of the member's pages
//! in each rank's staging ([`ContextBms`]); see [`GatheredBms`] for its seals and the one page it
//! orders across the ranks.
use std::cell::RefCell;
use std::ffi::c_void;
use std::ops::Range;
use std::rc::Rc;

use anyhow::{ensure, Context, Result};
use cuteafd_core::{BmsStaging, MlaKvLayout, KV_BMS_MLA_CHANNELS, MLA_ROPE_DIMS};
use cuteafd_ffi::programs::Programs;
use cuteafd_ffi::{CuteafdDeviceBuffer, CuteafdHostBuffer};
use cuteafd_loader::families::hy4_bms::{BmsOwners, BmsPrograms};
use cuteafd_loader::families::hy4_common::PAGE_ROWS;

use super::weights::slice_buf;
use crate::shared::bms_kernels::{bind_mla, MlaOpenWrite, MlaPrograms, MlaSealLayer, ProgramSealer, RankSealer, SealPages};
use crate::shared::bms_seal::{BmsPageSealer, BmsSeal, PrefillSealer, SealSite, FROM_STAGING};
use crate::shared::memory::device::{Allocation, Device, Event, Stream};
use crate::shared::memory::receipts::Inventory;
use crate::shared::memory::{HostAllocation, Tag};
use crate::shared::prefill_pipeline::Unit;

/// What a family's cache rank lends BMS writers and seals: each BMS layer's `[pages, stride]`
/// bank (layers numbered `0..` in the family's BMS order) and the rank's open-page staging.
pub(crate) trait BmsCache {
    fn bms_bank(&self, layer: usize) -> Result<CuteafdDeviceBuffer>;
    fn bms_staging(&self) -> Option<(CuteafdDeviceBuffer, BmsStaging)>;
}

/// The end of each sequence's prefill call over `units` (RFC C4: one call's units and waves
/// together); `starts` for a sequence the call does not extend.
pub(crate) fn call_ends(units: &[Unit], starts: &[usize]) -> Vec<usize> {
    let mut ends = starts.to_vec();
    for segment in units.iter().flat_map(|unit| &unit.segments) {
        if let Some(end) = ends.get_mut(segment.sequence) { *end = (*end).max(segment.tokens.end); }
    }
    ends
}

/// A ContextSplit rank's BMS role (#483): its rank of two and its gathered-prefill KV staging,
/// the logical copy of a member's pages (`[pages, page stride]`, logical page ids) that the
/// gathered prefill writes, seals and attends before committing the rank's own pages.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ContextBms {
    pub rank: usize,
    pub staging: CuteafdDeviceBuffer,
}

/// A ContextSplit rank's gathered-prefill seals over its logical staging, and the events that
/// order the one page two ranks share across a gathered prefill ([`GatheredBms`]).
struct Gathered<'a> {
    /// Before the list and staging it writes, so it drops first.
    sealer: ProgramSealer<'a>,
    list: Allocation<'a>,
    rank: usize,
    /// Recorded on this rank's stream before a peer pulls its open rows.
    rows_ready: RefCell<Event<'a>>,
    /// Recorded on this rank's stream after it pulled a peer's open rows.
    rows_pulled: RefCell<Event<'a>>,
    /// Recorded on this rank's stream after a gathered member's gathers.
    gathered: RefCell<Event<'a>>,
}

/// One rank's BMS launch state (the shared MLA Option (a) programs): the open-page writer, the
/// staging and launch-row seals, the writer operands ([`BmsOwners`]) and their pinned upload
/// source.
pub(crate) struct BmsRank<'a> {
    /// Before the storage they write, so they drop first (`RankSealer::mla`'s contract).
    open_write: MlaOpenWrite<'a>,
    sealer: ProgramSealer<'a>,
    gathered: Option<Gathered<'a>>,
    device: Device<'a>,
    stream: Rc<Stream<'a>>,
    cache: Rc<dyn BmsCache + 'a>,
    layers: usize,
    family: &'static str,
    gpu: usize,
    owners: BmsOwners,
    operands: Allocation<'a>,
    seal_list: Allocation<'a>,
    uploads: RefCell<HostAllocation<'a>>,
    /// The last upload into each wave's staging slots: a pinned region is rewritten only after
    /// its previous copy completed.
    uploaded: RefCell<Vec<Event<'a>>>,
}

impl<'a> BmsRank<'a> {
    /// Bind the BMS writer and seals of target `prefix` (their operands, scalars and page
    /// geometry checked by the shared MLA binding) over this rank's admitted `owners`; `family`
    /// names the owners. A launch-row seal reads the pre-pass's latent rows of the launch.
    /// `context`: a ContextSplit rank, which seals only its parity pages in its pool and binds a
    /// second set of seals over its gathered-prefill staging.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(family: &'static str, prefix: &str, gpu: usize, stream: Rc<Stream<'a>>, cache: Rc<dyn BmsCache + 'a>,
        layers: usize, programs: &Programs<'a>, layout: MlaKvLayout, owners: BmsOwners, context: Option<ContextBms>)
        -> Result<Self> {
        let device = stream.device;
        let (staging_buffer, staging) = cache.bms_staging().context("BMS rank without open-page staging")?;
        ensure!(staging == owners.staging && staging.layers == layers,
            "{family} BMS staging {staging:?} is not the admitted {:?}", owners.staging);
        let bms = BmsPrograms::new(prefix, layout).context("BMS rank of a non-BMS record")?;
        let MlaPrograms { open_write, seals } = bind_mla(device, programs, &bms.shared, bms.owner, owners.rows)?;
        let operands = Allocation::new(device, owners.operands.bytes(), Tag::workspace("hy4/bms-operands"))?;
        let seal_bytes = usize::try_from(owners.seal_bytes()?)?;
        let seal_list = {
            let _owner = cuteafd_ffi::memory_ledger::owner(cuteafd_core::KV_BMS_SEAL_LIST_OWNER);
            Allocation::new(device, seal_bytes, Tag::workspace("hy4/bms-seal-list"))?
        };
        let uploads = HostAllocation::new(device.library, owners.uploads.bytes(), Tag::staging("hy4/bms-uploads"))?;
        let latent = owners.operands.view("latent").context("BMS operand view latent missing")?;
        let launch_rows = slice_buf(operands.buffer, latent.offset(), latent.bytes())?.ptr;
        let stride = i64::try_from(staging.slot_bytes()? / 2)?;
        let seal_layers = |bank: &dyn Fn(usize) -> Result<CuteafdDeviceBuffer>| (0..layers).map(|layer| Ok(Some(MlaSealLayer {
            staging: staging_layer(staging_buffer, staging, layer)?.ptr, rows: launch_rows, bank: bank(layer)?,
        }))).collect::<Result<Vec<_>>>();
        let pages = match context {
            None => SealPages::Whole { pool_rows: PAGE_ROWS },
            Some(context) => SealPages::Parity { pool_rows: PAGE_ROWS, rank: context.rank, ranks: 2, family, layout, sync: None },
        };
        // SAFETY: the seal list and the latent rows are this rank's allocations and the staging
        // and banks the cache's admitted owners, all on `device`; this rank holds both (and the
        // cache's `Rc`) for the sealer's lifetime.
        let rank = unsafe { RankSealer::mla(device, stream.raw, seals, seal_list.buffer, stride,
            seal_layers(&|layer| cache.bms_bank(layer))?, pages)? };
        let sealer = ProgramSealer::new(vec![rank]);
        let gathered = match context {
            None => None,
            Some(context) => {
                ensure!(context.rank < 2 && context.staging.device_id == device.id,
                    "{family} BMS gathered staging of rank {} is not on GPU {}", context.rank, device.id);
                let MlaPrograms { seals, .. } = bind_mla(device, programs, &bms.shared, bms.owner, owners.rows)?;
                let list = {
                    let _owner = cuteafd_ffi::memory_ledger::owner(cuteafd_core::KV_BMS_SEAL_LIST_OWNER);
                    Allocation::new(device, seal_bytes, Tag::workspace("hy4/bms-gathered-seal-list"))?
                };
                // SAFETY: as above; the gathered staging is the rank's admitted context staging,
                // which the engine's rank outlives this sealer with (`RankRuntime` field order).
                let rank = unsafe { RankSealer::mla(device, stream.raw, seals, list.buffer, stride,
                    seal_layers(&|_| Ok(context.staging))?, SealPages::Whole { pool_rows: PAGE_ROWS })? };
                Some(Gathered { sealer: ProgramSealer::new(vec![rank]), list, rank: context.rank,
                    rows_ready: RefCell::new(Event::new(device)?), rows_pulled: RefCell::new(Event::new(device)?),
                    gathered: RefCell::new(Event::new(device)?) })
            }
        };
        let uploaded = (0..owners.waves).map(|_| Event::new(device)).collect::<Result<_>>()?;
        Ok(Self { device, stream, cache, layers, family, gpu, open_write, owners, operands, seal_list, sealer, gathered,
            uploads: RefCell::new(uploads), uploaded: RefCell::new(uploaded) })
    }

    pub(crate) fn inventory(&self, inventory: &mut Inventory<'_>) -> Result<()> {
        self.operands.inventory(inventory, self.owners.operands.id())?;
        self.seal_list.inventory(inventory, &BmsOwners::seal_list_id(self.family, self.gpu))?;
        inventory.pinned(self.owners.uploads.id(), self.uploads.borrow().buffer)?;
        let upload = self.device.library.ordered_h2d_staging_buffer(self.seal_list.buffer, self.stream.raw)?
            .context("BMS seal list without its ordered upload staging")?;
        inventory.pinned(&BmsOwners::seal_upload_id(self.family, self.gpu), upload)?;
        if let Some(gathered) = &self.gathered {
            gathered.list.inventory(inventory, &BmsOwners::gathered_seal_list_id(self.family, self.gpu))?;
            let upload = self.device.library.ordered_h2d_staging_buffer(gathered.list.buffer, self.stream.raw)?
                .context("BMS gathered seal list without its ordered upload staging")?;
            inventory.pinned(&BmsOwners::gathered_seal_upload_id(self.family, self.gpu), upload)?;
        }
        Ok(())
    }

    /// This rank's ContextSplit rank (`None`: its pages are whole on one GPU).
    pub(crate) fn context_rank(&self) -> Option<usize> { self.gathered.as_ref().map(|gathered| gathered.rank) }

    fn gathered(&self) -> Result<&Gathered<'a>> {
        self.gathered.as_ref().with_context(|| format!("{} BMS rank {} has no ContextSplit staging", self.family, self.gpu))
    }

    fn operand(&self, name: &str) -> Result<CuteafdDeviceBuffer> {
        let view = self.owners.operands.view(name).with_context(|| format!("BMS operand view {name} missing"))?;
        slice_buf(self.operands.buffer, view.offset(), view.bytes())
    }

    /// The pre-pass's outputs: the launch's BF16 latent and RoPE rows.
    pub(crate) fn latent_rope(&self) -> Result<[*mut c_void; 2]> { self.latent_rope_at(0) }

    /// [`Self::latent_rope`] from launch row `row` on.
    pub(crate) fn latent_rope_at(&self, row: usize) -> Result<[*mut c_void; 2]> {
        ensure!(row < self.owners.rows, "BMS launch row {row} past {}", self.owners.rows);
        let at = |name: &str, row_bytes: usize| -> Result<*mut c_void> {
            let operand = self.operand(name)?;
            Ok(slice_buf(operand, row * row_bytes, operand.bytes - row * row_bytes)?.ptr)
        };
        Ok([at("latent", KV_BMS_MLA_CHANNELS * 2)?, at("rope", MLA_ROPE_DIMS * 2)?])
    }

    /// Write `rows` rows of BMS layer `layer` for wave slot `wave` into its bank from the
    /// pre-pass's rows: K1 records at `physical_slots` (`i64`), each row of an open page staged
    /// at its uploaded slot.
    pub(crate) fn open_write(&self, layer: usize, wave: usize, physical_slots: *mut c_void, rows: usize) -> Result<()> {
        let bank = self.cache.bms_bank(layer)?;
        self.open_write_rows(layer, wave, bank, physical_slots, 0..rows)
    }

    /// [`Self::open_write`] of launch rows `rows` (their pre-pass rows and uploaded staging slots)
    /// into `cache`, whole pages of this rank's record: the layer's bank, or a ContextSplit rank's
    /// gathered staging (`physical_slots` then logical positions).
    pub(crate) fn open_write_rows(&self, layer: usize, wave: usize, cache: CuteafdDeviceBuffer, physical_slots: *mut c_void,
        rows: Range<usize>) -> Result<()> {
        ensure!(layer < self.layers && wave < self.owners.waves && !rows.is_empty() && rows.end <= self.owners.rows,
            "BMS open-page write outside layer {layer}, wave {wave}, rows {rows:?}");
        let (buffer, staging) = self.cache.bms_staging().context("BMS rank without open-page staging")?;
        let [latent, rope] = self.latent_rope_at(rows.start)?;
        let stride = i64::try_from(staging.slot_bytes()? / 2)?;
        let slots = self.operand(&format!("slots.{wave}"))?;
        let slots = slice_buf(slots, rows.start * 4, rows.len() * 4)?.ptr;
        // SAFETY: every operand is admitted device memory of this rank, alive with the engine; the
        // writer reads the pre-pass's rows and the uploaded slots in stream order.
        self.device.run(|| unsafe { self.open_write.launch(latent, rope, cache,
            staging_layer(buffer, staging, layer)?.ptr, physical_slots, slots, stride, rows.len(), self.stream.raw) })
    }

    /// Upload the staging slot of each row of wave slot `wave`, before the wave's writers run.
    pub(crate) fn upload_slots(&self, wave: usize, slots: &[i32]) -> Result<()> {
        ensure!(wave < self.owners.waves && slots.len() <= self.owners.rows, "BMS staging slots outside wave {wave}");
        let name = format!("slots.{wave}");
        let bytes = slots.iter().flat_map(|slot| slot.to_le_bytes()).collect::<Vec<_>>();
        if bytes.is_empty() { return Ok(()); }
        let view = self.owners.uploads.view(&name).with_context(|| format!("BMS upload view {name} missing"))?;
        let mut events = self.uploaded.borrow_mut();
        let event = events.get_mut(wave).context("BMS upload event missing")?;
        // SAFETY: the event belongs to this rank's device; an unrecorded event completes at once.
        self.device.run(|| unsafe { self.device.library.cuda_event_synchronize(event.raw) })?;
        let mut uploads = self.uploads.borrow_mut();
        let source = uploads.buffer;
        uploads.bytes_mut()[view.offset()..view.offset() + bytes.len()].copy_from_slice(&bytes);
        let source = CuteafdHostBuffer { ptr: source.ptr.wrapping_byte_add(view.offset()), bytes: bytes.len(), ..source };
        let destination = self.operand(&name)?;
        self.device.run(|| {
            // SAFETY: the pinned region stays unchanged until `event` completes; the device view
            // is read only by launches enqueued after this copy on the same stream.
            unsafe {
                self.device.library.copy_host_buffers_h2d_batch_async(&[destination], &[source], &[bytes.len()],
                    self.stream.raw)
            }
        })?;
        event.record(&self.stream)
    }

    /// The seals of this ContextSplit rank's gathered-prefill staging ([`GatheredBms::staging`]).
    pub(crate) fn staging_sealer(&self) -> Result<&dyn BmsPageSealer> { Ok(&self.gathered()?.sealer) }

    /// Copy the first `rows` staged rows of request slot `slot`'s open page, every BMS layer, from
    /// `owner` (the page's ContextSplit owner, the one rank that staged them) into this rank's
    /// slot: one peer 2D copy on this rank's stream after an event on `owner`'s (recorded after
    /// every earlier write of those rows, a restore's included), and `owner`'s stream waits for
    /// the copy before any later write.
    fn pull_open_rows(&self, owner: &BmsRank<'a>, slot: usize, rows: usize) -> Result<()> {
        ensure!(self.gathered.is_some() && owner.gathered.is_some() && !std::ptr::eq(self, owner) && (1..PAGE_ROWS).contains(&rows),
            "BMS open-row pull of {rows} rows needs two ContextSplit ranks");
        let ((destination, staging), (source, theirs)) = (
            self.cache.bms_staging().context("BMS rank without open-page staging")?,
            owner.cache.bms_staging().context("BMS rank without open-page staging")?);
        ensure!(staging == theirs, "BMS ranks' open-page staging differs: {staging:?} vs {theirs:?}");
        let offset = staging.offset(slot, 0).with_context(|| format!("BMS staging has no slot {slot}"))?;
        let bytes = staging.slot_bytes()?;
        let pitch = staging.layer_bytes()?;
        let width = rows * staging.channels * 2;
        let (destination, source) = (slice_buf(destination, offset, bytes)?, slice_buf(source, offset, bytes)?);
        let (theirs, mine) = (owner.gathered()?, self.gathered()?);
        owner.device.run(|| theirs.rows_ready.borrow_mut().record(&owner.stream))?;
        self.device.run(|| {
            // SAFETY: the event was recorded above on `owner`'s stream (peer access is enabled
            // between ContextSplit ranks); both slices are admitted staging of one slot, `layers`
            // pitched rows of `width <= pitch` bytes, and only this stream writes `destination`.
            unsafe {
                self.device.library.cuda_stream_wait_event(self.stream.raw, theirs.rows_ready.borrow().raw)?;
                self.device.library.copy_d2d_2d_async(destination, pitch, source, pitch, width, staging.layers, self.stream.raw)?;
            }
            mine.rows_pulled.borrow_mut().record(&self.stream)
        })?;
        owner.device.run(|| {
            // SAFETY: as above, the event this rank recorded after its copy.
            unsafe { owner.device.library.cuda_stream_wait_event(owner.stream.raw, mine.rows_pulled.borrow().raw) }
        })
    }

    /// Mark the end of a gathered member's gathers (both pools) on this rank's stream.
    pub(crate) fn finish_gather(&self) -> Result<()> {
        let gathered = self.gathered()?;
        self.device.run(|| gathered.gathered.borrow_mut().record(&self.stream))
    }

    /// Order this rank's stream after `peer`'s last [`Self::finish_gather`].
    fn after_peer_gather(&self, peer: &BmsRank<'a>) -> Result<()> {
        let done = peer.gathered()?;
        self.device.run(|| {
            // SAFETY: `peer`'s event, recorded on its stream by `finish_gather`, outlives this
            // enqueue (both ranks live with the engine); peer access is enabled.
            unsafe { self.device.library.cuda_stream_wait_event(self.stream.raw, done.gathered.borrow().raw) }
        })
    }
}

/// Every rank's [`BmsRank`] of a BMS launch: the scheduler's commit seals run on each (a
/// ContextSplit rank seals only its parity pages), and a gathered prefill orders its seam pages
/// across them.
pub(crate) struct BmsRanks<'a> {
    ranks: Vec<Rc<BmsRank<'a>>>,
}

impl<'a> BmsRanks<'a> {
    /// One rank, or the two ContextSplit ranks in rank order.
    pub(crate) fn new(ranks: Vec<Rc<BmsRank<'a>>>) -> Result<Self> {
        let contexts = ranks.iter().map(|rank| rank.context_rank()).collect::<Vec<_>>();
        ensure!(contexts == [None] || contexts == [Some(0), Some(1)], "BMS ranks {contexts:?}: one GPU or two ContextSplit ranks");
        Ok(Self { ranks })
    }

    pub(crate) fn split(&self) -> bool { self.ranks.len() == 2 }

    /// Before a gathered prefill unit's first layer: give the peer of each member's seam page the
    /// owner's staged rows of that page ([`BmsRank::pull_open_rows`]).
    pub(crate) fn pull_seams<'s>(&self, seams: impl IntoIterator<Item = &'s Seam>) -> Result<()> {
        for seam in seams {
            let (owner, peer) = (self.rank(seam.owner)?, self.rank(1 - seam.owner)?);
            peer.pull_open_rows(owner, seam.slot, seam.rows.start)?;
        }
        Ok(())
    }

    /// The seam owner's wait (on its stream) for the peer's gather of the member (its
    /// [`BmsRank::finish_gather`], enqueued first), before the owner's commit writes anything of
    /// the seam page: the peer's KV and index gathers read the whole page, and the owner's index
    /// commit and seam copy write into it (review #1379).
    pub(crate) fn seam_gathered<'s>(&'s self, seam: &'s Seam) -> Result<SeamGathered<'s, 'a>> {
        let owner = self.rank(seam.owner)?;
        owner.after_peer_gather(self.rank(1 - seam.owner)?)?;
        Ok(SeamGathered { owner, seam })
    }

    /// ContextSplit rank `rank`.
    pub(crate) fn context(&self, rank: usize) -> Result<&BmsRank<'a>> { self.rank(rank) }

    fn rank(&self, rank: usize) -> Result<&BmsRank<'a>> {
        ensure!(self.split(), "BMS seam pages belong to ContextSplit launches");
        self.ranks.get(rank).map(|rank| &**rank).with_context(|| format!("BMS rank {rank} missing"))
    }
}

/// A seam page its peer has gathered ([`BmsRanks::seam_gathered`]): only then does the owner
/// commit the page's rows and seal it.
pub(crate) struct SeamGathered<'s, 'a> {
    owner: &'s BmsRank<'a>,
    seam: &'s Seam,
}

impl SeamGathered<'_, '_> {
    /// The owner's commit of BMS layer `layer`'s seam page (after its attention and its commit
    /// blocks, on its stream): copy the unit's rows of the page from `staging` into `pool` and,
    /// when the unit completes the page, seal it there from the owner's open-page staging.
    pub(crate) fn commit(self, layer: usize, staging: CuteafdDeviceBuffer, pool: CuteafdDeviceBuffer,
        record_bytes: usize, page_bytes: usize) -> Result<()> {
        let Self { owner, seam } = self;
        // SAFETY: the caller's layer staging and pool of the owner, whole pages of `page_bytes`;
        // the owner's stream orders the copy after the member's writers and the peer's gather.
        unsafe { commit_seam_rows(owner.device, owner.stream.raw, staging, pool, seam, record_bytes, page_bytes)? };
        if let Some(seal) = seam.seal { owner.seal(SealSite::PrefillAfter { layer }, &[seal])?; }
        Ok(())
    }
}

impl BmsPageSealer for BmsRanks<'_> {
    /// Every rank in turn; each seals the pages it holds (on two GPUs its parity pages, so the
    /// ranks' lists are disjoint).
    fn seal(&self, site: SealSite, seals: &[BmsSeal]) -> Result<()> {
        for rank in &self.ranks { rank.seal(site, seals)?; }
        Ok(())
    }
}

/// The page a gathered prefill member resumes inside (`start % 64 != 0`): the one page both
/// ranks read as history and also change. Its owner staged its earlier rows; the peer pulls them
/// before the unit ([`BmsRanks::pull_seams`]) so both ranks can seal it in their staging; the
/// owner commits only the unit's rows of it ([`Seam::rows`]) and, when the unit completes it,
/// seals it in its pool, both after the peer's gather of it ([`BmsRanks::seam_gathered`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Seam {
    pub slot: usize,
    pub logical: usize,
    pub owner: usize,
    /// The owner's pool page (`units[logical] >> 1` is its local page).
    pub unit: u32,
    /// Rows of the page this unit writes (`start % 64..`).
    pub rows: Range<usize>,
    /// The pool seal when the unit completes the page.
    pub seal: Option<BmsSeal>,
}

/// One gathered ContextSplit prefill member's BMS plan (#483): the seals of its logical staging
/// pages around each layer's attention (both ranks: before attention the pages it holds whole,
/// from launch rows, and its seam page, from staging; after attention the call's final page),
/// the pages it opens (committed whole, headers included) and its seam page.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct GatheredBms {
    pub staging: PrefillSealer,
    /// Logical pages the member opens: every page it writes but the seam page.
    pub opened: Range<usize>,
    pub seam: Option<Seam>,
}

impl GatheredBms {
    /// Plan the member in request slot `slot` on pool `units` writing `tokens` of a call ending
    /// at `end`, its rows from launch row `launch_row`.
    pub(crate) fn plan(slot: usize, units: &[u32], tokens: Range<usize>, end: usize, launch_row: usize) -> Result<Self> {
        ensure!(!tokens.is_empty() && tokens.end <= end && tokens.end.div_ceil(PAGE_ROWS) <= units.len(),
            "BMS gathered member {tokens:?} of a call ending at {end} on {} pages", units.len());
        let logical = (0..tokens.end.div_ceil(PAGE_ROWS)).map(u32::try_from).collect::<Result<Vec<_>, _>>()?;
        let mut staging = PrefillSealer::default();
        staging.member(i32::try_from(slot)?, &logical, PAGE_ROWS, tokens.clone(), end, launch_row)?;
        let seam = (tokens.start % PAGE_ROWS != 0).then(|| -> Result<Seam> {
            let page = tokens.start / PAGE_ROWS;
            let unit = units[page];
            ensure!(unit as usize % 2 == page % 2, "BMS seam page {page} has pool page {unit} of the wrong parity");
            // `prefill_seals` keeps a unit resuming inside a page within it.
            let rows = tokens.start % PAGE_ROWS..tokens.end - page * PAGE_ROWS;
            ensure!(rows.end <= PAGE_ROWS, "BMS gathered member {tokens:?} straddles its seam page");
            let seal = (rows.end == PAGE_ROWS).then_some(BmsSeal { slot: i32::try_from(slot)?, unit, row: 0, start: FROM_STAGING });
            Ok(Seam { slot, logical: page, owner: page % 2, unit, rows, seal })
        }).transpose()?;
        Ok(Self { staging, opened: opened_pages(&tokens), seam })
    }

}

/// The pages a gathered member writing `tokens` opens: every page it writes but a seam page.
pub(crate) fn opened_pages(tokens: &Range<usize>) -> Range<usize> {
    tokens.start.div_ceil(PAGE_ROWS)..tokens.end.div_ceil(PAGE_ROWS)
}

/// The KV commit of the pages a gathered BMS member writing `tokens` opens ([`opened_pages`]):
/// whole pages, records and headers, of `page_bytes` each (`rows_per_unit = 1`,
/// [`crate::shared::peer_split::context::commit_blocks`]). Its seam page's rows are copied by
/// their owner ([`BmsRanks::seam_gathered`]).
pub(crate) fn opened_commit_plane(tokens: Range<usize>, page_bytes: usize) -> crate::shared::peer_split::context::CommitPlane {
    let pages = opened_pages(&tokens);
    crate::shared::peer_split::context::CommitPlane { first: pages.start, rows: pages.len(), rows_per_unit: 1,
        row_bytes: page_bytes, base: 0, unit_bytes: page_bytes }
}

/// Copy the seam page's new rows (records only, no headers) from a rank's gathered staging into
/// its pool page, on `stream`: the bytes a K1 commit would write.
///
/// # Safety
/// `staging` and `pool` are this device's gathered staging and pool of one layer, whole pages of
/// `page_bytes`; `stream` belongs to `device` and orders the copy after the staging's writers.
unsafe fn commit_seam_rows(device: Device<'_>, stream: *mut c_void, staging: CuteafdDeviceBuffer,
    pool: CuteafdDeviceBuffer, seam: &Seam, record_bytes: usize, page_bytes: usize) -> Result<()> {
    let bytes = seam.rows.len() * record_bytes;
    let offset = seam.rows.start * record_bytes;
    let source = slice_buf(staging, seam.logical * page_bytes + offset, bytes)?;
    let destination = slice_buf(pool, (seam.unit as usize >> 1) * page_bytes + offset, bytes)?;
    // SAFETY: forwarded from this function's contract; `slice_buf` checked both extents.
    device.run(|| unsafe { device.library.copy_d2d_async(destination, source, bytes, stream) })
}

/// `layer`'s staging from slot 0.
fn staging_layer(buffer: CuteafdDeviceBuffer, staging: BmsStaging, layer: usize) -> Result<CuteafdDeviceBuffer> {
    let offset = staging.offset(0, layer).with_context(|| format!("BMS staging has no layer {layer}"))?;
    slice_buf(buffer, offset, buffer.bytes - offset)
}

impl BmsPageSealer for BmsRank<'_> {
    fn seal(&self, site: SealSite, seals: &[BmsSeal]) -> Result<()> { self.sealer.seal(site, seals) }
}

/// One prefill launch's member: its request slot and pages, the rows it runs
/// (`tokens`), the end of its whole call and its first row in the launch.
pub(crate) struct SealMember<'p> {
    pub slot: i32,
    pub units: &'p [u32],
    pub tokens: Range<usize>,
    pub end: usize,
    pub launch_row: usize,
}

/// The seals of one prefill launch over `members` (none: nothing to seal, the launch may run
/// a captured graph).
pub(crate) fn prefill_sealer<'p>(members: impl IntoIterator<Item = SealMember<'p>>, page_rows: usize)
    -> Result<PrefillSealer> {
    let mut sealer = PrefillSealer::default();
    for member in members {
        sealer.member(member.slot, member.units, page_rows, member.tokens, member.end, member.launch_row)?;
    }
    Ok(sealer)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::bms_seal::RecordingSealer;
    use crate::shared::prefill_pipeline::UnitSegment;

    fn unit(index: usize, segments: &[(usize, Range<usize>)]) -> Unit {
        let mut row = 0;
        let segments = segments.iter().map(|(sequence, tokens)| {
            let rows = row..row + tokens.len();
            row = rows.end;
            UnitSegment { sequence: *sequence, rows, tokens: tokens.clone(), prompt_end: false, snapshot: false, head: false }
        }).collect::<Vec<_>>();
        Unit { index, sequence: segments[0].sequence, rows: 0..row, segments, layers: 0..78, slot: index % 2, barrier: false }
    }

    /// The programs a Hy4 or Hy4-flash rank binds (TP1 and TP2 targets, both records) are the
    /// landed SparkInfer Option (a) exports (1a2dfed64f), at the shared binding's operands,
    /// `lli` / `li` scalars and page geometry.
    #[test]
    fn bms_ranks_bind_the_landed_option_a_exports() {
        use crate::shared::bms_kernels::{check_mla, mla_fixture, mla_fixture_spec};
        use cuteafd_core::MlaBmsProgram;
        let fixture = mla_fixture();
        let mut bound = 0;
        for (family, prefix) in [("hy4", "hy4"), ("hy4", "hy42"), ("hy4_flash", "hy4f"), ("hy4_flash", "hy4f2")] {
            for layout in [MlaKvLayout::I4m, MlaKvLayout::I4mRopeI8] {
                let bms = BmsPrograms::new(prefix, layout).unwrap();
                for (name, program) in bms.shared.iter().zip(MlaBmsProgram::ALL) {
                    let entry = fixture.iter().find(|entry| entry["name"] == name.as_str()).unwrap_or_else(|| panic!("{name} not exported"));
                    assert_eq!(entry["family"], family, "{name}");
                    bms.owner.check_entry(program, entry).unwrap();
                    let spec = mla_fixture_spec(name);
                    // Hy4's widest launch: 4096 rows (the exports' capacity).
                    check_mla(&spec, name, program, bms.owner, 4096).unwrap();
                    assert_eq!(spec.pointers, program.pointers(), "{name}");
                    assert_eq!(spec.scalar_kinds, program.scalar_kinds(), "{name}");
                    // Each export also passes the record check every Hy4 KV program takes.
                    layout.require_program_record(name, &spec.geometry).unwrap();
                    bound += 1;
                }
            }
        }
        assert_eq!(bound, fixture.iter().filter(|entry| entry["family"] == "hy4" || entry["family"] == "hy4_flash").count());
    }

    /// Every BMS program a one-GPU Hy4 or Hy4-flash launch loads, with and without the DFly2
    /// drafter, is a SparkInfer Wave E export (#421) at the contract the engine binds and admits:
    /// the pre-pass, the shared writer and seals, the paged DSA reader, the drafter's flat K1 pack
    /// and attention and the recall gather that decodes sealed pages into K1 records. Each takes
    /// the engine's operands and scalar kinds, its capacity covers the engine's widest launch
    /// (4096 target rows, the drafter's 7 x 64 or 6 x 64 rows), and the two readers' split-K
    /// scratch fits what admission reserves (the target's per-row split planes, the drafter's
    /// batch scratch); every other program needs none. Each record program passes the record
    /// check its load takes, and the TP2 partials and page gathers exist for both models.
    #[test]
    fn one_gpu_bms_launches_load_the_wave_e_exports() {
        use crate::shared::bms_wave_e;
        use cuteafd_core::{check_installed_programs, MlaBmsProgram};
        use cuteafd_loader::families::hy4_bms::{LATENT_POINTERS, LATENT_STEM};
        use cuteafd_loader::families::hy4_flash::records::{record_programs as flash_programs, KvFormats};
        use cuteafd_loader::families::hy4_records::RecordScope;
        const ATTENTION: &[&str] = &["query", "kv_cache", "page_table", "cache_seqlens", "cu_seqlens_q", "attn", "lse", "scratch"];
        const PACK: &[&str] = &["q_a", "kv_a", "q_norm", "kv_norm", "slots", "positions", "inv_freq", "q_resid", "kv_cache"];
        let manifest = bms_wave_e::manifest();
        for layout in [MlaKvLayout::I4m, MlaKvLayout::I4mRopeI8] {
            let ring = if layout == MlaKvLayout::I4m { MlaKvLayout::I8 } else { MlaKvLayout::I8RopeI8 };
            for draft_tp in [None, Some(1)] {
                let scope = RecordScope { gpus: 1, context_split: false, draft_tp };
                for (prefix, programs, draft_rows, draft_scratch) in [
                    ("hy4", cuteafd_loader::families::hy4::records::record_programs(layout, scope), 7 * 64,
                        cuteafd_loader::families::hy4::draft::attention_scratch_bytes(64, 1)),
                    ("hy4f", flash_programs(KvFormats { dsa: layout, swa: ring }, scope), 6 * 64,
                        cuteafd_loader::families::hy4_flash::draft::attention_scratch_bytes(64, 1))] {
                    let bms: std::collections::BTreeMap<_, _> = programs.into_iter().filter(|(_, record)| *record == layout).collect();
                    let stem = |name: &str| name.split_once('_').unwrap().1.trim_end_matches(&format!("_{}", layout.program_tag()))
                        .to_string();
                    for name in bms.keys() {
                        let spec = bms_wave_e::spec(name);
                        // (operands, scalar kinds, least capacity, split-K scratch the engine admits
                        // per capacity row (`None`: the program takes no scratch)).
                        let (pointers, kinds, rows, scratch): (&[&str], Vec<u8>, usize, Option<usize>) = match stem(name).as_str() {
                            LATENT_STEM => (LATENT_POINTERS, b"i".to_vec(), 4096, None),
                            // The target's per-row split planes (both models admit 64 heads' worth).
                            "mla_dsa_decode" => (ATTENTION, b"iili".to_vec(), 4096,
                                Some(cuteafd_loader::families::hy4::execution::mla_split_scratch_bytes(1, 1))),
                            // The drafter's batch scratch, over its widest launch.
                            "draft_attention" => (ATTENTION, b"iili".to_vec(), draft_rows, Some(draft_scratch / draft_rows)),
                            "mla_rank_norm_pack" => (PACK, b"i".to_vec(), draft_rows, None),
                            "draft_gather" => (&["pool", "table", "staging"], b"iii".to_vec(), draft_rows, None),
                            other => {
                                let program = MlaBmsProgram::ALL.into_iter().find(|program| program.stem() == other)
                                    .unwrap_or_else(|| panic!("{name}: unexpected BMS program"));
                                // A seal is page-indexed; the writer takes the target's launches.
                                let rows = if program == MlaBmsProgram::OpenWrite { 4096 } else { 1 };
                                (program.pointers(), program.scalar_kinds(), rows, None)
                            }
                        };
                        assert!(name.starts_with(prefix), "{name}");
                        assert_eq!(spec.pointers, pointers, "{name}");
                        assert_eq!(spec.scalar_kinds, kinds, "{name}");
                        assert!(spec.capacity_rows as usize >= rows, "{name}: capacity {} < {rows}", spec.capacity_rows);
                        let capacity = spec.capacity_rows as usize;
                        match scratch {
                            None => assert!(spec.scratch.is_empty(), "{name}: {:?}", spec.scratch),
                            Some(per_row) => {
                                assert_eq!(spec.scratch.keys().collect::<Vec<_>>(), ["scratch"], "{name}");
                                let bytes = spec.scratch["scratch"] as usize;
                                assert!(bytes > 0 && bytes <= per_row * capacity, "{name}: scratch {bytes} > {per_row} x {capacity}");
                            }
                        }
                    }
                    let records = bms.into_iter().filter(|(name, _)| !name.ends_with(LATENT_STEM)).collect();
                    assert_eq!(check_installed_programs(&manifest, &records), Default::default(), "{prefix} {layout:?}");
                }
            }
            for (prefix, half) in [("hy42", 32), ("hy4f2", 16)] {
                let tag = layout.program_tag();
                for name in [format!("{prefix}_mla_dsa_partial_{tag}_h0"), format!("{prefix}_mla_dsa_partial_{tag}_h{half}"),
                    format!("{prefix}_paged_staging_gather_kv_{tag}"), format!("{prefix}_mla_dsa_decode_{tag}")] {
                    layout.require_program_record(&name, &bms_wave_e::spec(&name).geometry).unwrap();
                }
            }
        }
    }

    /// Every BMS program a two-GPU (ContextSplit) Hy4 or Hy4-flash launch loads, with and without
    /// its TP2 DFly2 drafter, is a SparkInfer Wave E export at the contract the engine binds
    /// (#483): the TP2 pre-pass, writer and seals, the gathered-prefill reader, the decode
    /// partials of both head halves over parity pages, the whole-page staging gather, the TP2
    /// drafter's flat pack and attention and the TP1 recall gather. Split-K scratch fits what the
    /// engine admits per row (the reader's split planes, the partials' decode chunk).
    #[test]
    fn context_split_bms_launches_load_the_wave_e_tp2_exports() {
        use crate::shared::bms_wave_e;
        use cuteafd_core::{check_installed_programs, MlaBmsProgram};
        use cuteafd_loader::families::hy4_bms::{LATENT_POINTERS, LATENT_STEM};
        use cuteafd_loader::families::hy4_flash::records::{record_programs as flash_programs, KvFormats};
        use cuteafd_loader::families::hy4_records::RecordScope;
        const ATTENTION: &[&str] = &["query", "kv_cache", "page_table", "cache_seqlens", "cu_seqlens_q", "attn", "lse", "scratch"];
        const PACK: &[&str] = &["q_a", "kv_a", "q_norm", "kv_norm", "slots", "positions", "inv_freq", "q_resid", "kv_cache"];
        let manifest = bms_wave_e::manifest();
        let mut partials = 0;
        for layout in [MlaKvLayout::I4m, MlaKvLayout::I4mRopeI8] {
            let ring = if layout == MlaKvLayout::I4m { MlaKvLayout::I8 } else { MlaKvLayout::I8RopeI8 };
            let tag = layout.program_tag();
            for draft_tp in [None, Some(2)] {
                let scope = RecordScope { gpus: 2, context_split: true, draft_tp };
                for (prefix, tp1, programs, half, reader_row, partial, draft_rows, draft_scratch) in [
                    ("hy42", "hy4", cuteafd_loader::families::hy4::records::record_programs(layout, scope), 32,
                        cuteafd_loader::families::hy4::execution::mla_split_scratch_bytes(1, 2),
                        cuteafd_loader::families::hy4::execution::hy4_dsa_partial_scratch_bytes(64), 7 * 64,
                        cuteafd_loader::families::hy4::draft::attention_scratch_bytes(64, 2)),
                    ("hy4f2", "hy4f", flash_programs(KvFormats { dsa: layout, swa: ring }, scope), 16,
                        cuteafd_loader::families::hy4_flash::execution::mla_split_scratch_bytes(1, 2),
                        cuteafd_loader::families::hy4_flash::execution::hy4_dsa_partial_scratch_bytes(64), 6 * 64,
                        cuteafd_loader::families::hy4_flash::draft::attention_scratch_bytes(64, 2))] {
                    let bms: std::collections::BTreeMap<_, _> = programs.into_iter().filter(|(_, record)| *record == layout).collect();
                    for name in bms.keys() {
                        let spec = bms_wave_e::spec(name);
                        if name == &format!("{tp1}_draft_gather_{tag}") {
                            assert_eq!(spec.pointers, ["pool", "table", "staging"], "{name}");
                            continue;
                        }
                        let stem = name.strip_prefix(&format!("{prefix}_")).unwrap_or_else(|| panic!("{name}: not a {prefix} program"));
                        let stem = stem.strip_suffix(&format!("_{tag}")).unwrap_or(stem);
                        // (operands, scalar kinds, least capacity, scratch bytes the engine admits)
                        let (pointers, kinds, rows, scratch): (&[&str], Vec<u8>, usize, Option<usize>) = match stem {
                            LATENT_STEM => (LATENT_POINTERS, b"i".to_vec(), 4096, None),
                            "mla_dsa_decode" => (ATTENTION, b"iili".to_vec(), 4096, Some(reader_row * spec.capacity_rows as usize)),
                            "draft_attention" => (ATTENTION, b"iili".to_vec(), draft_rows, Some(draft_scratch)),
                            "mla_rank_norm_pack" => (PACK, b"i".to_vec(), draft_rows, None),
                            "paged_staging_gather_kv" => (&["pool", "table", "staging"], b"iii".to_vec(), 1, None),
                            _ if stem == format!("mla_dsa_partial_{tag}_h0") || stem == format!("mla_dsa_partial_{tag}_h{half}") => {
                                partials += 1;
                                (ATTENTION, b"ili".to_vec(), 64, Some(partial))
                            }
                            other => {
                                let program = MlaBmsProgram::ALL.into_iter().find(|program| program.stem() == other)
                                    .unwrap_or_else(|| panic!("{name}: unexpected BMS program"));
                                let rows = if program == MlaBmsProgram::OpenWrite { 4096 } else { 1 };
                                (program.pointers(), program.scalar_kinds(), rows, None)
                            }
                        };
                        assert_eq!(spec.pointers, pointers, "{name}");
                        assert_eq!(spec.scalar_kinds, kinds, "{name}");
                        assert!(spec.capacity_rows as usize >= rows, "{name}: capacity {} < {rows}", spec.capacity_rows);
                        match scratch {
                            None => assert!(spec.scratch.is_empty(), "{name}: {:?}", spec.scratch),
                            Some(admitted) => {
                                assert_eq!(spec.scratch.keys().collect::<Vec<_>>(), ["scratch"], "{name}");
                                let bytes = spec.scratch["scratch"] as usize;
                                assert!(bytes > 0 && bytes <= admitted, "{name}: scratch {bytes} > {admitted}");
                            }
                        }
                        // The pre-pass is record-independent; every other program takes the record check.
                        if stem != LATENT_STEM { layout.require_program_record(name, &spec.geometry).unwrap(); }
                    }
                    let records = bms.into_iter().filter(|(name, _)| !name.ends_with(LATENT_STEM)).collect();
                    assert_eq!(check_installed_programs(&manifest, &records), Default::default(), "{prefix} {layout:?}");
                }
            }
        }
        // Two head halves, two records, two models, with and without the drafter.
        assert_eq!(partials, 2 * 2 * 2 * 2);
    }

    /// The staging seals a gathered member runs around attention on both ranks (logical page ids),
    /// as `before_attention` / `after_attention` launch them.
    fn staging_seals(plan: &GatheredBms) -> (Vec<BmsSeal>, Vec<BmsSeal>) {
        let sealer = RecordingSealer::default();
        plan.staging.before_attention(&sealer, 5).unwrap();
        let before = sealer.launches.borrow_mut().drain(..).flat_map(|(site, seals)| {
            assert_eq!(site, SealSite::PrefillBefore { layer: 5 });
            seals
        }).collect();
        plan.staging.after_attention(&sealer, 5).unwrap();
        let after = sealer.launches.borrow_mut().drain(..).flat_map(|(site, seals)| {
            assert_eq!(site, SealSite::PrefillAfter { layer: 5 });
            seals
        }).collect();
        (before, after)
    }

    fn seal(slot: i32, unit: u32, start: i32) -> BmsSeal { BmsSeal { slot, unit, row: 0, start } }

    /// #483 / review #1370 I2: a gathered member's plan names its own logical pages (never its
    /// pool pages) at its own launch rows, opens every page it writes but a resumed one, and
    /// orders that seam page on its parity owner.
    #[test]
    fn gathered_members_seal_logical_pages_and_order_their_seam_page() -> Result<()> {
        // Prompts 64, 65, 128 and 8192 from a page boundary: launch-row seals of the whole pages
        // below the call's last, the last after attention when the call ends on a boundary.
        let units = (0..128u32).map(|page| 200 + page).collect::<Vec<_>>();
        for (prompt, before, after) in [(64, vec![], vec![0]), (65, vec![0], vec![]), (128, vec![0], vec![1]),
            (8192, (0..127).collect::<Vec<_>>(), vec![127])] {
            let plan = GatheredBms::plan(2, &units, 0..prompt, prompt, 0)?;
            let (b, a) = staging_seals(&plan);
            assert_eq!(b, before.iter().map(|&page| seal(2, page, page as i32 * 64)).collect::<Vec<_>>(), "{prompt}");
            assert_eq!(a, after.iter().map(|&page| seal(2, page, FROM_STAGING)).collect::<Vec<_>>(), "{prompt}");
            assert_eq!((plan.opened, plan.seam), (0..prompt.div_ceil(64), None), "{prompt}");
        }

        // Resumed inside logical page 1 (pool page 33, owned by rank 1) at k = 1, 37, 63.
        let units = [10, 33, 74, 95];
        for k in [1, 37, 63] {
            let start = 64 + k;
            // Completes the page, call continues: sealed before attention from staging.
            let plan = GatheredBms::plan(4, &units, start..128, 200, 0)?;
            assert_eq!(staging_seals(&plan), (vec![seal(4, 1, FROM_STAGING)], vec![]), "{k}");
            assert_eq!(plan.opened, 2..2);
            assert_eq!(plan.seam, Some(Seam { slot: 4, logical: 1, owner: 1, unit: 33, rows: k..64,
                seal: Some(seal(4, 33, FROM_STAGING)) }), "{k}");
            // Completes the page at the call's end: sealed after attention.
            let plan = GatheredBms::plan(4, &units, start..128, 128, 0)?;
            assert_eq!(staging_seals(&plan), (vec![], vec![seal(4, 1, FROM_STAGING)]), "{k}");
            assert_eq!(plan.seam.as_ref().and_then(|seam| seam.seal), Some(seal(4, 33, FROM_STAGING)));
            // Stays open: no seal anywhere, only its rows commit.
            if k < 63 {
                let plan = GatheredBms::plan(4, &units, start..start + 1, start + 1, 0)?;
                assert_eq!(staging_seals(&plan), (vec![], vec![]));
                assert_eq!(plan.seam.map(|seam| (seam.rows, seam.seal)), Some((k..k + 1, None)));
            }
        }
        // A unit straddling its seam page, or a pool page of the wrong parity, is refused.
        assert!(GatheredBms::plan(4, &units, 100..200, 200, 0).is_err());
        assert!(GatheredBms::plan(4, &[10, 34, 74], 100..128, 128, 0).is_err());

        // Packed members: each plans its own logical pages from 0 at its own launch rows, and
        // a seam names its member's own pool page.
        let (first, second, third) = ([8u32, 13, 6], [40u32, 21, 30], [4u32, 7, 12, 9, 16, 3, 0]);
        let a = GatheredBms::plan(0, &first, 0..129, 129, 0)?;
        let b = GatheredBms::plan(1, &second, 100..128, 300, 129)?;
        let c = GatheredBms::plan(2, &third, 128..320, 400, 157)?;
        assert_eq!(staging_seals(&a), (vec![seal(0, 0, 0), seal(0, 1, 64)], vec![]));
        assert_eq!(staging_seals(&b), (vec![seal(1, 1, FROM_STAGING)], vec![]));
        assert_eq!(b.seam.as_ref().map(|seam| (seam.owner, seam.unit, seam.seal)), Some((1, 21, Some(seal(1, 21, FROM_STAGING)))));
        assert_eq!(staging_seals(&c), ((2..5).map(|page| seal(2, page, 157 + (page as i32 - 2) * 64)).collect(), vec![]));
        assert_eq!((a.opened, b.opened, c.opened, c.seam), (0..3, 2..2, 2..5, None));
        Ok(())
    }

    /// The pages a gathered BMS member opens commit whole on their parity owner (records and
    /// headers, `rows_per_unit = 1`); a seam page never commits through the plane.
    #[test]
    fn opened_pages_commit_whole_on_their_owner() -> Result<()> {
        use crate::shared::peer_split::context::commit_blocks;
        let page = MlaKvLayout::I4m.page_bytes(MLA_ROPE_DIMS, PAGE_ROWS);
        assert_eq!(page, 27_712);
        let units = [8u32, 13, 6, 11, 2];
        let plane = opened_commit_plane(100..300, page);
        let [even, odd] = [0, 1].map(|rank| commit_blocks(rank, &units, std::slice::from_ref(&plane), 8).unwrap());
        // Logical pages 2 and 4 on rank 0 (pool pages 6 and 2: local 3 and 1), 3 on rank 1 (11:
        // local 5); page 1 (the seam) is not in the plane.
        assert_eq!(even.counts, [2]);
        assert_eq!(&even.table[..2], &[2 * page as u64, 4 * page as u64]);
        assert_eq!(&even.table[8..10], &[3 * page as u64, page as u64]);
        assert_eq!(&even.table[16..18], &[page as u64; 2]);
        assert_eq!(odd.counts, [1]);
        assert_eq!((odd.table[0], odd.table[8], odd.table[16]), (3 * page as u64, 5 * page as u64, page as u64));
        // A member inside its seam page opens none.
        assert_eq!(commit_blocks(1, &units, &[opened_commit_plane(70..100, page)], 8)?.counts, [0]);
        Ok(())
    }

    /// A ContextSplit mark keeps the open page's rows on its owner only.
    #[test]
    fn context_split_marks_keep_the_open_page_on_its_owner() {
        use crate::shared::bms_kernels::rank_mark_live_len;
        assert_eq!([0, 1].map(|rank| rank_mark_live_len(100, rank, true)), [64, 100]);
        assert_eq!([0, 1].map(|rank| rank_mark_live_len(130, rank, true)), [130, 128]);
        assert_eq!([0, 1].map(|rank| rank_mark_live_len(128, rank, true)), [128, 128]);
        assert_eq!(rank_mark_live_len(100, 0, false), 100);
    }

    #[test]
    fn a_call_ends_where_its_last_unit_of_each_sequence_ends() {
        let units = [unit(0, &[(0, 0..2048), (1, 100..300)]), unit(1, &[(0, 2048..4096)]), unit(2, &[(0, 4096..4160)])];
        assert_eq!(call_ends(&units, &[0, 100, 7]), [4160, 300, 7]);
    }

    /// Prompt lengths 64, 65, 128 and 8192 (four 2048-row units), sealed around the attention of
    /// each of 78 layers as a Hy4 prefill call does.
    #[test]
    fn prefill_launches_seal_each_page_once_by_the_call_end() -> Result<()> {
        let pages = |prompt: usize| (0..prompt.div_ceil(64) as u32).map(|page| 200 + page).collect::<Vec<_>>();
        let run = |prompt: usize, step: usize| -> Result<Vec<(SealSite, Vec<BmsSeal>)>> {
            let units = pages(prompt);
            let sealer = RecordingSealer::default();
            let mut start = 0;
            while start < prompt {
                let end = (start + step).min(prompt);
                let launch = prefill_sealer([SealMember { slot: 2, units: &units, tokens: start..end, end: prompt,
                    launch_row: 0 }], 64)?;
                for layer in 0..78 {
                    launch.before_attention(&sealer, layer)?;
                    launch.after_attention(&sealer, layer)?;
                }
                start = end;
            }
            Ok(sealer.launches.into_inner())
        };
        let sealed = |launches: &[(SealSite, Vec<BmsSeal>)]| {
            let mut pages = launches.iter().filter(|(site, _)| matches!(site,
                SealSite::PrefillBefore { layer: 0 } | SealSite::PrefillAfter { layer: 0 }))
                .flat_map(|(_, seals)| seals.iter().map(|seal| seal.unit - 200)).collect::<Vec<_>>();
            pages.sort_unstable();
            pages
        };
        // 64: page 0 after attention only (row 63 sees it open).
        let launches = run(64, 64)?;
        assert_eq!(launches.len(), 78);
        assert!(launches.iter().all(|(site, _)| matches!(site, SealSite::PrefillAfter { .. })));
        assert_eq!(sealed(&launches), [0]);
        // 65: page 0 before attention, page 1 stays open.
        let launches = run(65, 65)?;
        assert!(launches.iter().all(|(site, _)| matches!(site, SealSite::PrefillBefore { .. })));
        assert_eq!(sealed(&launches), [0]);
        // 128: page 0 before, page 1 after.
        assert_eq!(sealed(&run(128, 128)?), [0, 1]);
        // 8192 in four units: every page once, the last after attention.
        let launches = run(8192, 2048)?;
        assert_eq!(sealed(&launches), (0..128).collect::<Vec<_>>());
        assert_eq!(launches.iter().filter(|(site, _)| matches!(site, SealSite::PrefillAfter { .. })).count(), 78);
        assert_eq!(launches.len(), 5 * 78);
        // Short prompts and decode-sized launches inside one page seal nothing.
        assert!(prefill_sealer([SealMember { slot: 0, units: &[1], tokens: 0..40, end: 40, launch_row: 0 }], 64)?.is_empty());
        Ok(())
    }
}
