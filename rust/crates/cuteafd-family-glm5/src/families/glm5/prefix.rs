//! GLM 5.3 (glm_moe_dsa) as a prefix-cache family (`cuteafd_engine::prefix`).
//!
//! The pages are the whole state: every layer's FP8 latent records (656 B per row) and every
//! full-indexer layer's DSA index keys (64 x 128 E4M3 keys then 64 FP32 scales per 64-row page)
//! share page ids, 64 rows per page (78 x 41,984 + 21 x 8,448 B = 3.45 MB per page, 54 KB per
//! token). There is no recurrent or windowed state, so a snapshot has no mark: a restore
//! shares the full pages, copies the partial tail page and sets the length. Full pages are
//! shared by reference; nobody writes them again (every sequence appends past its own length).
//!
//! BMS latent pages (`MLA_KV_CACHE=i4m`, `i4m:i8`, #419): an open page's rows live in the
//! request's BF16 staging slot until the page seals, so every mark carries that slot's staging
//! (one [`cuteafd_core::BmsMarkSegment`], 64 x 512 x 2 B per latent owner: 5.0 MiB on GLM 5.3),
//! as GLM Flash and ERNIE marks do. A capture zero-fills its rows past `len % 64` so one prefix
//! always yields the same bytes, and a restore copies it into the new sequence's slot; the
//! layout declares the rows carried, so a hit resumes at its exact frontier inside an open page
//! and recomputes nothing.
//!
//! Exact frontiers by default (the deepest retained snapshot whose tokens prefix the request).
//! With `--prefix-partial on` a request that shares only part of a snapshot resumes at its last
//! common page boundary (`ReuseRule::paged`): the shared rows are the snapshot's own bytes, so
//! this is exact too. The DFlash2 drafter is not captured: a restored sequence drafts cold
//! with `valid_from` at the restore point. Under a `heads` split both GPUs hold identical
//! copies of the latent and index pages (the replicated MLA projection and indexer write
//! them): tail copies run on each GPU's stream, and the host tier is off. Under `context`
//! (K3) each page lives once, page id `i` on GPU `i & 1` at local page `i >> 1`
//! ([`PageOwners::Parity`]): tail copies run on the owner, and the host tier stores each page
//! once from its owner through a copy engine with both GPUs' pools registered. Under `layers`,
//! each logical page consists of disjoint owner-local layer records across both GPUs; tail
//! copies and the host tier preserve all those segments without replicating any layer.
use super::engine::{GlmEngine, GlmPlacement, INDEX_PAGE_BYTES, PAGE_ROWS, RECORD_BYTES};
use crate::shared::draft::window_marks::WindowMarks;
use crate::shared::memory::{device::Device, DeviceAllocation, Tag};
use crate::shared::prefix::{view, PrefixCopies, Reader};
use anyhow::Result;
use cuteafd_engine::prefix::{BoxError, FamilyLayout, MarkSlot, MarkStore, PageOwners, PrefixFamily, ReuseRule,
    TailCopy};
use cuteafd_ffi::CuteafdDeviceBuffer;
use cuteafd_hostcache::copy::DeviceRange;

/// Index-key page: 64 rows x 128 E4M3, then 64 FP32 scales.
const INDEX_KEY_BYTES: usize = 128;
const INDEX_SCALES: usize = PAGE_ROWS * INDEX_KEY_BYTES;

/// Per rank and attention layer: its latent records at their row bytes (none on a layer reading
/// another's latent) and, on full-indexer layers, its index pages.
type PagedBuffers = (usize, Option<(CuteafdDeviceBuffer, usize)>, Option<CuteafdDeviceBuffer>);

/// Bytes of one latent page's block headers after its 64 records: four 272 B `sealkv_i4`
/// headers on a BMS page (`i4m`, `i4m:i8`, RFC #402 C9; RoPE and NoPE alike), none otherwise.
fn latent_headers(record: cuteafd_core::MlaKvLayout) -> usize {
    record.bms_page(cuteafd_core::MLA_ROPE_DIMS, PAGE_ROWS).map_or(0, |page| page.headers() * page.header)
}

fn locate_page(parity: bool, page: u32) -> (usize, usize) {
    if parity { ((page & 1) as usize, (page >> 1) as usize) } else { (0, page as usize) }
}

/// Every device range of logical page `page`: whole latent pages (`headers`: their block-header
/// bytes, [`latent_headers`]) and index pages.
fn page_segments(paged: &[PagedBuffers], parity: bool, layers: bool, headers: usize, page: u32) -> Vec<DeviceRange> {
    let (owner, page) = locate_page(parity, page);
    let mut out = Vec::new();
    for &(_, records, index) in paged.iter().filter(|(rank, _, _)| layers || *rank == owner) {
        if let Some((records, row_bytes)) = records {
            let record_page = PAGE_ROWS * row_bytes + headers;
            out.push(DeviceRange { addr: records.ptr as u64 + (page * record_page) as u64, bytes: record_page });
        }
        if let Some(index) = index {
            out.push(DeviceRange { addr: index.ptr as u64 + (page * INDEX_PAGE_BYTES) as u64, bytes: INDEX_PAGE_BYTES });
        }
    }
    out
}

/// A tail copy's views: `rows` records of each latent page, then (a BMS page, `headers` > 0) its
/// header region, which travels with the rows (RFC #402 C4: an open page's headers are zero, and a
/// reused destination page must not keep a sealed page's headers), and the index rows.
fn copy_rows(paged: &[PagedBuffers], parity: bool, headers: usize, copy: TailCopy,
    mut submit: impl FnMut(usize, CuteafdDeviceBuffer, CuteafdDeviceBuffer) -> Result<()>) -> Result<()> {
    let (rows, owner) = (copy.rows, copy.owner.map(usize::from));
    let ((from_rank, from), (to_rank, to)) = (locate_page(parity, copy.from), locate_page(parity, copy.to));
    anyhow::ensure!(rows <= PAGE_ROWS && from_rank == to_rank
        && owner.is_none_or(|o| o == from_rank) && owner.is_some() == parity,
        "tail copy {copy:?} crosses GPUs or exceeds a page");
    for &(rank, records, index) in paged.iter().filter(|(rank, _, _)| owner.is_none_or(|o| o == *rank)) {
        if let Some((records, row_bytes)) = records {
            let record_page = PAGE_ROWS * row_bytes + headers;
            submit(rank, view(records, to * record_page, rows * row_bytes)?,
                view(records, from * record_page, rows * row_bytes)?)?;
            if headers > 0 {
                let region = PAGE_ROWS * row_bytes;
                submit(rank, view(records, to * record_page + region, headers)?,
                    view(records, from * record_page + region, headers)?)?;
            }
        }
        if let Some(index) = index {
            let (from, to) = (from * INDEX_PAGE_BYTES, to * INDEX_PAGE_BYTES);
            submit(rank, view(index, to, rows * INDEX_KEY_BYTES)?, view(index, from, rows * INDEX_KEY_BYTES)?)?;
            submit(rank, view(index, to + INDEX_SCALES, rows * 4)?, view(index, from + INDEX_SCALES, rows * 4)?)?;
        }
    }
    Ok(())
}

pub struct NativePrefix<'e, 'a> {
    engine: &'e GlmEngine<'a>,
    /// Per rank and layer: latent records and, on full-indexer layers, index keys.
    paged: Vec<PagedBuffers>,
    partial: bool,
    /// The host tier's stand-in tail (one byte host restores overwrite and nothing reads).
    scratch: DeviceAllocation<'a>,
    /// Per rank: the prefix copy stream, fenced against that rank's engine stream.
    copies: PrefixCopies<'a>,
    /// A window-ring MLA drafter's marks (mtp_dspark): per arena slot, a header
    /// then one slot's draft windows ([`WindowMarks`]). None for every other drafter (GLM DFlash2's unpaged GQA
    /// ring restarts cold), so their layout is unchanged.
    draft_marks: Option<DraftMarks<'a>>,
    /// On BMS pages, every mark's open-page staging (one request slot's), on the attention GPU.
    bms_marks: Option<BmsMarks<'a>>,
    /// Optional serving drafter ring-slot pool shared with [`super::backend::GlmBackend`],
    /// so failed admission rollbacks return (`discard`) or permanently quarantine (`quarantine`)
    /// ring slots even when the scheduler never calls `Backend::cancel`.
    draft_slots: Option<std::rc::Rc<std::cell::RefCell<super::backend::DraftSlotPool>>>,
}

/// The open-page staging of every mark slot: `slots` segments end to end.
struct BmsMarks<'a> {
    storage: DeviceAllocation<'a>,
    segment: cuteafd_core::BmsMarkSegment,
    slots: usize,
}

impl BmsMarks<'_> {
    fn mark(&self, slot: MarkSlot) -> Result<CuteafdDeviceBuffer> {
        anyhow::ensure!((slot.0 as usize) < self.slots, "BMS mark outside the arena");
        view(self.storage.buffer, slot.0 as usize * self.segment.bytes(), self.segment.bytes())
    }
}

struct DraftMarks<'a> {
    storage: DeviceAllocation<'a>,
    /// What is in a mark, and how it gets there and back.
    rings: WindowMarks<'a>,
    slots: usize,
}

impl DraftMarks<'_> {
    fn bytes(&self) -> usize { self.rings.bytes() }
    fn mark(&self, slot: MarkSlot) -> Result<CuteafdDeviceBuffer> {
        anyhow::ensure!((slot.0 as usize) < self.slots, "draft window mark outside the arena");
        view(self.storage.buffer, slot.0 as usize * self.bytes(), self.bytes())
    }
}

impl<'e, 'a> NativePrefix<'e, 'a> {
    /// `mark_slots`: the prefix arena's slots, each holding a window-ring drafter's windows.
    pub fn new(engine: &'e GlmEngine<'a>, partial: bool, mark_slots: usize) -> Result<Self> {
        let paged = (0..engine.ranks())
            .flat_map(|rank| engine.paged_buffers_on(rank).into_iter().map(move |(records, index)| (rank, records, index)))
            .collect();
        // A GPU1 drafter writes its window marks on its own bridge stream, so
        // that stream is one of rank 1's readers: the copy fence orders it.
        let draft_reader = engine.drafter.as_ref().and_then(|drafter| drafter.device().zip(drafter.stream()))
            .map(|(device, stream)| Reader { device: device.id, stream });
        let copies = PrefixCopies::new(engine.library, (0..engine.ranks())
            .map(|rank| {
                let device = engine.on(rank, || engine.library.cuda_get_device())?;
                Ok(std::iter::once(Reader { device, stream: engine.stream_of(rank) })
                    .chain(draft_reader.filter(|reader| reader.device == device)).collect())
            }).collect::<Result<_>>()?)?;
        if engine.context_kv() { PrefixCopies::pair([(&copies, 0, &[]), (&copies, 1, &[])])?; }
        let draft_marks = match engine.drafter.as_ref().filter(|d| d.mla_windows_only()) {
            Some(drafter) if mark_slots > 0 => {
                let lead = Device { library: engine.library, id: engine.on(0, || engine.library.cuda_get_device())? };
                let rings = WindowMarks::new(drafter, lead, engine.stream_of(0), Tag::prefix("glm/prefix-draft-header"))?;
                let bytes = rings.bytes().checked_mul(mark_slots).ok_or_else(|| anyhow::anyhow!("draft window marks overflow"))?;
                // Marks snapshot the drafter's rings and live on its admitted GPU.
                let storage = rings.device().run(|| DeviceAllocation::dmabuf_exportable(engine.library, bytes.max(256),
                    Tag::prefix("glm/prefix-draft-marks")))?;
                Some(DraftMarks { storage, rings, slots: mark_slots })
            }
            _ => None,
        };
        let bms_marks = match engine.bms_mark_segment() {
            Some(segment) if mark_slots > 0 => {
                let bytes = segment.checked_bytes().and_then(|bytes| bytes.checked_mul(mark_slots))
                    .ok_or_else(|| anyhow::anyhow!("BMS prefix marks overflow"))?;
                Some(engine.on(0, || Ok(BmsMarks { segment, slots: mark_slots,
                    storage: DeviceAllocation::dmabuf_exportable(engine.library, bytes, Tag::prefix("glm/prefix-staging-marks"))? }))?)
            }
            _ => None,
        };
        let built = Self { engine, paged, partial, copies, draft_marks, bms_marks, draft_slots: None,
            scratch: DeviceAllocation::dmabuf_exportable(engine.library, 256, Tag::prefix("glm/prefix-tail"))? };
        built.copies.check_layout(&built.layout())?;
        Ok(built)
    }

    pub fn allocation_receipts(&self,
        devices: cuteafd_loader_placement::placement::planner::CoordinatorDevices<'_>)
        -> Result<Vec<cuteafd_loader_placement::placement::planner::Receipt>> {
        use cuteafd_core::memory_layout::Category;
        use cuteafd_loader_placement::{placement::planner::Lifetime, placement::planner::Phase};
        let mut inventory = crate::shared::memory::receipts::Inventory::new(devices, "glm.prefix",
            Lifetime { first: Phase::Warmup, last: Phase::Growth }, Category::Prefix, "prefix owners");
        self.scratch.inventory(&mut inventory, "scratch")?;
        if let Some(marks) = &self.draft_marks {
            marks.storage.inventory(&mut inventory, "draft_marks")?;
            inventory.pinned("draft_header", marks.rings.header())?;
        }
        if let Some(marks) = &self.bms_marks { marks.storage.inventory(&mut inventory, "bms_marks")?; }
        // Paged descriptors borrow target KV/index storage; charge only their host container here.
        inventory.host("paged_descriptors", &self.paged)?;
        self.copies.allocation_receipts(&mut inventory, "copies")?;
        Ok(inventory.receipts)
    }

    /// Give a released placement's BMS staging slot back to the engine ([`GlmEngine::give_bms_slot`]).
    pub fn release_bms_slot(&self, slot: Option<usize>) { self.engine.give_bms_slot(slot) }

    /// The bytes of one prefix mark: a window-ring drafter's windows, then on BMS pages one
    /// request slot's open-page staging; none without either.
    pub fn mark_bytes(&self) -> usize {
        self.draft_marks.as_ref().map_or(0, DraftMarks::bytes) + self.bms_marks.as_ref().map_or(0, |m| m.segment.bytes())
    }

    /// Copies the placement's open-page staging into (`capture`) or out of its mark. A capture
    /// zero-fills the rows past `len % 64` in every layer ([`cuteafd_core::BmsMarkSegment::stale`]),
    /// so one prefix always yields the same mark bytes.
    fn move_bms_staging(&self, mark: MarkSlot, placement: &GlmPlacement, len: usize, capture: bool) -> Result<()> {
        let marks = self.bms_marks.as_ref().ok_or_else(|| anyhow::anyhow!("no BMS marks"))?;
        let slot = placement.bms_slot.ok_or_else(|| anyhow::anyhow!("GLM BMS placement without a staging slot"))?;
        let (saved, live) = (marks.mark(mark)?, self.engine.bms_slot_staging(slot)?);
        // SAFETY: the mark arena and the staging slot are distinct live allocations on rank 0;
        // the copy fence orders the copy against the engine stream.
        unsafe { self.copies.copy_d2d(&[if capture { (0, saved, live) } else { (0, live, saved) }])? };
        if !capture { return Ok(()); }
        let stale = marks.segment.stale(len).map(|range| view(saved, range.start, range.len())).collect::<Result<Vec<_>>>()?;
        let library = self.engine.library;
        self.copies.ordered(0, |stream| {
            for part in &stale {
                // SAFETY: this rank's mark arena, ordered after the copy above on the same stream.
                unsafe { library.cuda_zero_bytes_async(*part, part.bytes, stream)? };
            }
            Ok(())
        })
    }

    /// The drafter whose state a snapshot of `placement` carries (a window-ring MLA drafter
    /// with the placement's slot), if any.
    fn draft_of(&self, placement: &GlmPlacement)
        -> Option<(&super::drafter::GlmDrafter<'a>, usize)> {
        let drafter = self.engine.drafter.as_ref().filter(|d| d.mla_windows_only() || d.mla_draft_page_bytes() > 0)?;
        Some((drafter, placement.draft_slot?))
    }

    /// Host bytes of one logical page: one complete layer set, replicated under heads,
    /// parity-owned under context, or split into disjoint owner-local layer segments.
    pub fn page_bytes(&self) -> usize {
        self.paged.iter().filter(|(rank, _, _)| self.engine.layers_kv() || *rank == 0)
            .map(|(_, records, index)| records.map_or(0, |(_, row_bytes)| PAGE_ROWS * row_bytes + self.headers())
                + index.map_or(0, |_| INDEX_PAGE_BYTES)).sum()
    }

    /// Block-header bytes of each latent page ([`latent_headers`]).
    fn headers(&self) -> usize { latent_headers(self.engine.cfg.kv_cache) }

    /// Whether pages are partitioned by parity (context attention).
    fn parity(&self) -> bool {
        self.engine.context_kv()
    }

    /// Every allocation the host tier copies (both GPUs' pools and the stand-in tail), for the
    /// copy engine's routing by owning device.
    pub fn buffers(&self) -> Vec<CuteafdDeviceBuffer> {
        self.paged.iter().flat_map(|&(_, records, index)| records.map(|(records, _)| records).into_iter().chain(index))
            .chain(self.draft_marks.as_ref().map(|m| m.storage.buffer))
            .chain(self.bms_marks.as_ref().map(|m| m.storage.buffer))
            .chain(std::iter::once(self.scratch.buffer)).collect()
    }

}

/// Every paged layer's owner rank, latent record bytes (0: a shared-latent reader) and index
/// presence, in snapshot order: the per-layer composition a prefix identity names.
fn layer_geometry(paged: &[PagedBuffers]) -> Vec<u64> {
    paged.iter().flat_map(|(rank, records, index)|
        [*rank as u64, records.map_or(0, |(_, row_bytes)| row_bytes as u64), u64::from(index.is_some())]).collect()
}

/// Permanently detaches a placement's drafter ring slot from the shared pool (without
/// returning it to `free`) and clears `placement.draft_slot`.
fn quarantine_draft_slot(
    placement: &mut GlmPlacement,
    draft_slots: Option<&std::cell::RefCell<super::backend::DraftSlotPool>>,
) {
    if let Some(ring) = placement.draft_slot.take() {
        if let (Some(pool), Ok(state_slot)) = (draft_slots, usize::try_from(placement.state_slot)) {
            pool.borrow_mut().quarantine(state_slot, ring);
        }
    }
}

/// Production discard step for [`NativePrefix::discard`]: discards the placement's GPU
/// draft context when bound, quarantining both pooled MLA pages and the ring slot (clearing
/// `placement.draft_slot` and unbinding `state_slot` without returning to `free`) on error,
/// or releasing the ring slot back to `draft_slots` on success.
fn discard_draft_slot(
    placement: &mut GlmPlacement,
    draft_slots: Option<&std::cell::RefCell<super::backend::DraftSlotPool>>,
    discard_context: impl FnOnce(usize) -> Result<()>,
    quarantine_mla_pages: impl FnOnce(usize),
) -> Result<(), BoxError> {
    if let Some(draft_slot) = placement.draft_slot {
        if let Err(error) = discard_context(draft_slot) {
            quarantine_mla_pages(draft_slot);
            quarantine_draft_slot(placement, draft_slots);
            return Err(error.into());
        }
    }
    if let Some(pool) = draft_slots {
        if let (Ok(state_slot), Some(ring)) = (usize::try_from(placement.state_slot), placement.draft_slot.take()) {
            pool.borrow_mut().release(state_slot, ring);
        }
    }
    Ok(())
}

/// Device-independent prefix state; the native backend retains the engine calls unchanged.
pub struct Prefix<D> { device: D }
pub type GlmPrefix<'e, 'a> = Prefix<NativePrefix<'e, 'a>>;
impl<D> std::ops::Deref for Prefix<D> {
    type Target = D;
    fn deref(&self) -> &D { &self.device }
}
impl<'e, 'a> Prefix<NativePrefix<'e, 'a>> {
    pub fn new(engine: &'e GlmEngine<'a>, partial: bool, mark_slots: usize) -> Result<Self> {
        Ok(Self { device: NativePrefix::new(engine, partial, mark_slots)? })
    }

    pub(super) fn with_draft_slots(
        mut self,
        slots: std::rc::Rc<std::cell::RefCell<super::backend::DraftSlotPool>>,
    ) -> Self {
        self.device.draft_slots = Some(slots);
        self
    }
}

pub trait PrefixDevice {
    fn layout(&self) -> FamilyLayout;
    fn identity(&self) -> cuteafd_core::PrefixIdentity;
    fn capture(&self, slot: MarkSlot, placement: &GlmPlacement, len: usize) -> Result<(), BoxError>;
    fn restore(&self, mark: Option<MarkSlot>, placement: &mut GlmPlacement, len: usize) -> Result<(), BoxError>;
    fn bind(&self, placement: &mut GlmPlacement) -> Result<(), BoxError>;
    fn discard(&self, placement: &mut GlmPlacement) -> Result<(), BoxError>;
    fn quarantine_draft_pages(&self, placement: &GlmPlacement) {
        let _ = placement;
        debug_assert_eq!(self.draft_page_bytes(), 0, "pooled GLM drafter requires quarantine");
    }
    fn quarantine(&self, placement: &mut GlmPlacement) {
        let _ = placement;
    }
    fn draft_page_bytes(&self) -> usize;
    fn admit_draft_pages(&self, placement: &mut GlmPlacement, capacity: usize) -> Result<(), BoxError>;
    fn draft_pages_valid(&self, attachment: &cuteafd_engine::prefix::DraftPageAttachment) -> bool;
    fn draft_pages_revocable(&self, attachment: &cuteafd_engine::prefix::DraftPageAttachment) -> bool;
    fn retain_draft_pages(&self, attachment: &cuteafd_engine::prefix::DraftPageAttachment) -> Result<(), BoxError>;
    fn capture_draft_pages(&self, placement: &GlmPlacement, len: usize)
        -> Result<Option<cuteafd_engine::prefix::DraftPageAttachment>, BoxError>;
    fn release_draft_pages(&self, attachment: &cuteafd_engine::prefix::DraftPageAttachment) -> Result<(), BoxError>;
    fn promote_draft_pages(&self, saved: &cuteafd_engine::prefix::DraftPageAttachment)
        -> Result<cuteafd_engine::prefix::DraftPageAttachment, BoxError>;
    fn draft_page_segments(&self, page: cuteafd_engine::prefix::DraftPageId) -> Vec<DeviceRange>;
    fn restore_draft_pages(&self, attachment: Option<&cuteafd_engine::prefix::DraftPageAttachment>,
        placement: &mut GlmPlacement, frontier: usize) -> Result<(), BoxError>;
    fn copy_rows(&self, copy: TailCopy) -> Result<(), BoxError>;
    fn drain(&self) -> Result<(), BoxError>;
    fn page_device(&self, page: u32) -> Option<u8>;
    fn page_segments(&self, page: u32) -> Vec<DeviceRange>;
    fn mark_segments(&self, slot: MarkSlot) -> Vec<DeviceRange>;
    fn host_tail(&self) -> Vec<DeviceRange>;
    /// Whether the latent pages are BMS pages (`i4m`, `i4m:i8`).
    fn bms(&self) -> bool { false }
}

impl<D: PrefixDevice> PrefixFamily for Prefix<D> {
    type Placement = GlmPlacement;
    fn layout(&self) -> FamilyLayout{ self.device.layout() }
    fn kv_tier_spec(&self) -> cuteafd_engine::prefix::FamilyKvTierSpec {
        let layout = self.device.layout();
        cuteafd_engine::prefix::FamilyKvTierSpec::unsupported(
            "glm5",
            cuteafd_engine::prefix::KvTierPageKind::MlaHybridWithMarks,
            true,
            layout.mark_bytes > 0,
            layout.page_owners == PageOwners::Parity,
            layout.draft_bytes > 0 || layout.draft_page_bytes > 0,
            "glm5 carries optional BMS open-page marks and pooled draft pages; KvTierRuntime qualification is not wired yet (#1521)",
        )
    }
    /// A BMS open page is rewritten when it seals, so capture and fork copy it (RFC #402 C6).
    fn write_frontier(&self, len: usize) -> usize {
        if self.device.bms() { cuteafd_core::bms_write_frontier(len) } else { len }
    }
    fn record_format(&self) -> cuteafd_core::PrefixIdentity { self.device.identity() }
    fn pages<'p>(&self, placement: &'p GlmPlacement) -> &'p [u32] {
        &placement.pages
    }
    /// Verify rebuilds its target table each step; fixed drafter rings keep their slot/frontier.
    fn extend_pages(&self, placement: &mut GlmPlacement, pages: &[u32]) -> Result<(), BoxError> {
        placement.pages.extend_from_slice(pages);
        Ok(())
    }
    fn commit_point(&self, placement: &GlmPlacement) -> usize {
        placement.len
    }
    fn capture(&self, slot: MarkSlot, placement: &GlmPlacement, len: usize) -> Result<(), BoxError>{ self.device.capture(slot, placement, len) }
    /// A restore inside a BMS open page needs the mark carrying its staged rows (the layout
    /// declares them [`cuteafd_core::prefix::OpenPageRows::CarriedByMark`] when marks exist, else
    /// `NotCarried` and the cache resumes on sealed pages): without it the slot's stale staging
    /// would stand in for the snapshot's rows.
    fn restore(&self, mark: Option<MarkSlot>, placement: &mut GlmPlacement, len: usize) -> Result<(), BoxError>{
        if !self.device.layout().open_page.restores_at(len, mark.is_some()) {
            return Err(format!("GLM BMS restore at {len} rows lies inside an open page without the mark carrying its staged rows").into());
        }
        self.device.restore(mark, placement, len)
    }
    fn bind(&self, placement: &mut GlmPlacement) -> Result<(), BoxError>{ self.device.bind(placement) }
    fn discard(&self, placement: &mut GlmPlacement) -> Result<(), BoxError>{ self.device.discard(placement) }
    fn quarantine_draft_pages(&self, placement: &GlmPlacement) { self.device.quarantine_draft_pages(placement) }
    fn quarantine(&self, placement: &mut GlmPlacement) { self.device.quarantine(placement) }
    fn admit_draft_pages(&self, placement: &mut GlmPlacement, capacity: usize) -> Result<(), BoxError>{ self.device.admit_draft_pages(placement, capacity) }
    fn draft_pages_valid(&self, attachment: &cuteafd_engine::prefix::DraftPageAttachment) -> bool{ self.device.draft_pages_valid(attachment) }
    fn draft_pages_revocable(&self, attachment: &cuteafd_engine::prefix::DraftPageAttachment) -> bool{ self.device.draft_pages_revocable(attachment) }
    fn retain_draft_pages(&self, attachment: &cuteafd_engine::prefix::DraftPageAttachment) -> Result<(), BoxError>{ self.device.retain_draft_pages(attachment) }
    fn capture_draft_pages(&self, placement: &GlmPlacement, len: usize)
        -> Result<Option<cuteafd_engine::prefix::DraftPageAttachment>, BoxError>{ self.device.capture_draft_pages(placement, len) }
    fn release_draft_pages(&self, attachment: &cuteafd_engine::prefix::DraftPageAttachment) -> Result<(), BoxError>{ self.device.release_draft_pages(attachment) }
    fn promote_draft_pages(&self, saved: &cuteafd_engine::prefix::DraftPageAttachment)
        -> Result<cuteafd_engine::prefix::DraftPageAttachment, BoxError>{ self.device.promote_draft_pages(saved) }
    fn draft_page_segments(&self, page: cuteafd_engine::prefix::DraftPageId) -> Vec<DeviceRange>{ self.device.draft_page_segments(page) }
    fn restore_draft_pages(&self, attachment: Option<&cuteafd_engine::prefix::DraftPageAttachment>,
        placement: &mut GlmPlacement, frontier: usize) -> Result<(), BoxError>{ self.device.restore_draft_pages(attachment, placement, frontier) }
    fn copy_rows(&self, copy: TailCopy) -> Result<(), BoxError>{ self.device.copy_rows(copy) }
    fn drain(&self) -> Result<(), BoxError>{ self.device.drain() }
    fn page_device(&self, page: u32) -> Option<u8>{ self.device.page_device(page) }
    fn page_segments(&self, page: u32) -> Vec<DeviceRange>{ self.device.page_segments(page) }
    fn mark_segments(&self, slot: MarkSlot) -> Vec<DeviceRange>{ self.device.mark_segments(slot) }
    fn host_tail(&self) -> Vec<DeviceRange>{ self.device.host_tail() }
}

impl PrefixDevice for NativePrefix<'_, '_> {
    fn bms(&self) -> bool { self.engine.cfg.kv_cache.is_bms() }

    /// The GLM latent records (with each paged layer's DSA index keys), split as the engine
    /// places attention, plus the drafter records a snapshot carries: a window-ring drafter's
    /// marks or pooled draft pages. The geometry names every paged layer's owner and record
    /// bytes in order: ML4's 656 B RoPE and 528 B NoPE records and its shared-latent readers
    /// (index pages, no latent of their own).
    fn identity(&self) -> cuteafd_core::PrefixIdentity {
        use cuteafd_core::{KvRecords, KvSplit, PrefixIdentity};
        let cfg = &self.engine.cfg;
        let kv = KvRecords::Mla { layout: cfg.kv_cache,
            latent: cfg.kv_lora_rank, rope: cfg.qk_rope_head_dim };
        let ranks = self.engine.ranks();
        let split = if self.parity() { KvSplit::Tokens { ranks } }
            else if ranks == 1 { KvSplit::Whole }
            else if self.engine.layers_kv() { KvSplit::Layers { ranks } }
            else { KvSplit::Replicated { ranks } };
        let schema = if self.paged.iter().any(|(_, _, index)| index.is_some()) { "glm5_dsa_index_v1" } else { "glm5_v1" };
        let draft = self.engine.drafter.as_ref().filter(|_| self.draft_marks.is_some() || self.draft_page_bytes() > 0)
            .map(|drafter| drafter.draft_records());
        PrefixIdentity::new(schema, kv).with_draft(draft).with_split(split).with_geometry(&layer_geometry(&self.paged))
    }

    fn layout(&self) -> FamilyLayout {
        FamilyLayout { open_page: cuteafd_core::prefix::OpenPageRows::of(self.bms(), self.bms_marks.is_some()),
            page_rows: PAGE_ROWS,
            pages: self.engine.pages,
            page_bytes: self.page_bytes(),
            mark_bytes: self.mark_bytes(),
            draft_bytes: 0,
            draft_page_bytes: self.draft_page_bytes(),
            // Marks carry a BMS open page's staged rows, so a hit resumes at its exact frontier.
            // Without marks (no mark slots) the rows are not carried and the cache holds every
            // hit, an exact frontier's too, to a sealed page (RFC #402 C6).
            rule: if self.partial || (self.bms() && self.bms_marks.is_none()) { ReuseRule::paged(PAGE_ROWS) }
                else { ReuseRule::EXACT },
            mark_store: MarkStore::Arena,
            page_owners: if self.parity() { PageOwners::Parity } else { PageOwners::Uniform },
        }
    }

    /// A mark holds a window-ring drafter's windows (and, when its history was the canonical
    /// `(0, len)`, the frontier a restore resumes them at) and, on BMS pages, the open page's
    /// staging.
    fn capture(&self, slot: MarkSlot, placement: &GlmPlacement, len: usize) -> Result<(), BoxError> {
        if self.mark_bytes() == 0 { return Err("GLM 5.3 snapshots have no mark".into()); }
        if let Some(marks) = &self.draft_marks {
            let drafter = self.engine.drafter.as_ref().ok_or("GLM draft marks without a drafter")?;
            marks.rings.capture(drafter, marks.mark(slot)?, self.draft_of(placement).map(|(_, draft_slot)| (draft_slot, len)))?;
        }
        if self.bms_marks.is_some() { self.move_bms_staging(slot, placement, len, true)?; }
        Ok(())
    }

    /// The target pages are the snapshot's own bytes and a BMS open page's staging is its
    /// mark's. A window-ring drafter resumes warm from its mark at a canonical frontier, exactly
    /// the state a fresh prefill would leave; otherwise it starts cold at the restore point.
    fn restore(&self, mark: Option<MarkSlot>, placement: &mut GlmPlacement, len: usize) -> Result<(), BoxError> {
        if (mark.is_some() && self.mark_bytes() == 0) || len == 0
            || len.div_ceil(PAGE_ROWS) > placement.pages.len() {
            return Err(format!("restore of {len} rows into {} pages", placement.pages.len()).into());
        }
        if let (Some(mark), Some(_)) = (mark, &self.bms_marks) { self.move_bms_staging(mark, placement, len, false)?; }
        if let Some((drafter, draft_slot)) = self.draft_of(placement) {
            match &self.draft_marks {
                Some(marks) => { marks.rings.restore(drafter, mark.map(|mark| marks.mark(mark)).transpose()?, draft_slot, len)?; }
                None => drafter.reset_context(draft_slot, len)?,
            }
        }
        placement.len = len;
        Ok(())
    }

    /// Every admitted placement starts its drafter slot at a fresh, empty history.
    fn bind(&self, placement: &mut GlmPlacement) -> Result<(), BoxError> {
        if let Some((drafter, draft_slot)) = self.draft_of(placement) { drafter.reset_context(draft_slot, 0)?; }
        Ok(())
    }

    fn quarantine_draft_pages(&self, placement: &GlmPlacement) {
        if let Some((drafter, slot)) = self.draft_of(placement) { drafter.quarantine_mla_pages(slot); }
    }
    fn quarantine(&self, placement: &mut GlmPlacement) {
        quarantine_draft_slot(placement, self.draft_slots.as_deref());
    }
    fn discard(&self, placement: &mut GlmPlacement) -> Result<(), BoxError> {
        let drafter = self.draft_of(placement).map(|(drafter, _)| drafter);
        discard_draft_slot(
            placement,
            self.draft_slots.as_deref(),
            |draft_slot| match drafter {
                Some(drafter) => drafter.discard_context(draft_slot),
                None => Ok(()),
            },
            |draft_slot| {
                if let Some(drafter) = drafter {
                    drafter.quarantine_mla_pages(draft_slot);
                }
            },
        )
    }

    // Pooled MLA draft pages: the shared drafter's, as Kimi's prefix family delegates them. No
    // GLM drafter pools pages today (DFlash2 rings, mtp_dspark windows), so these stay inert.
    fn draft_page_bytes(&self) -> usize {
        self.engine.drafter.as_ref().map_or(0, |d| d.mla_draft_page_bytes())
    }
    fn admit_draft_pages(&self, placement: &mut GlmPlacement, capacity: usize) -> Result<(), BoxError> {
        match (self.engine.drafter.as_ref(), placement.draft_slot) {
            (Some(drafter), Some(slot)) if drafter.mla_draft_page_bytes() > 0 => drafter.admit_mla_pages(slot, capacity),
            _ => Ok(()),
        }
    }
    fn draft_pages_valid(&self, attachment: &cuteafd_engine::prefix::DraftPageAttachment) -> bool {
        self.engine.drafter.as_ref().is_some_and(|d| d.mla_pages_valid(attachment))
    }
    fn draft_pages_revocable(&self, attachment: &cuteafd_engine::prefix::DraftPageAttachment) -> bool {
        self.engine.drafter.as_ref().is_some_and(|d| d.mla_pages_revocable(attachment))
    }
    fn retain_draft_pages(&self, attachment: &cuteafd_engine::prefix::DraftPageAttachment) -> Result<(), BoxError> {
        let drafter = self.engine.drafter.as_ref().ok_or("GLM draft attachment without a drafter")?;
        Ok(drafter.retain_mla_pages(attachment)?)
    }
    fn capture_draft_pages(&self, placement: &GlmPlacement, len: usize)
        -> Result<Option<cuteafd_engine::prefix::DraftPageAttachment>, BoxError> {
        match (self.engine.drafter.as_ref(), placement.draft_slot) {
            (Some(drafter), Some(slot)) if drafter.mla_draft_page_bytes() > 0
                && drafter.mla_frontier(slot)? == (0, len) => drafter.capture_mla_pages(slot, len, len).map(Some),
            _ => Ok(None),
        }
    }
    fn release_draft_pages(&self, attachment: &cuteafd_engine::prefix::DraftPageAttachment) -> Result<(), BoxError> {
        let drafter = self.engine.drafter.as_ref().ok_or("GLM draft attachment without a drafter")?;
        Ok(drafter.release_mla_pages(attachment)?)
    }
    fn promote_draft_pages(&self, saved: &cuteafd_engine::prefix::DraftPageAttachment)
        -> Result<cuteafd_engine::prefix::DraftPageAttachment, BoxError> {
        self.engine.drafter.as_ref().ok_or("GLM draft attachment without a drafter")?.promote_mla_pages(saved)
    }
    fn draft_page_segments(&self, page: cuteafd_engine::prefix::DraftPageId) -> Vec<DeviceRange> {
        self.engine.drafter.as_ref().and_then(|d| d.mla_page_segments(page).ok()).unwrap_or_default()
    }
    fn restore_draft_pages(&self, attachment: Option<&cuteafd_engine::prefix::DraftPageAttachment>,
        placement: &mut GlmPlacement, frontier: usize) -> Result<(), BoxError> {
        match (attachment, self.engine.drafter.as_ref(), placement.draft_slot) {
            (Some(attachment), Some(drafter), Some(slot)) => {
                if attachment.origin != 0 || attachment.frontier != frontier {
                    return Err("GLM noncanonical draft snapshot".into());
                }
                drafter.restore_mla_pages(slot, attachment, frontier)
            }
            (Some(_), _, _) => Err("GLM draft attachment without a drafter slot".into()),
            // Window-ring drafters restore with the mark (`restore`); nothing pooled here.
            (None, _, _) => Ok(()),
        }
    }

    fn copy_rows(&self, copy: TailCopy) -> Result<(), BoxError> {
        let mut copies = Vec::new();
        copy_rows(&self.paged, self.parity(), self.headers(), copy, |rank, dst, src| { copies.push((rank, dst, src)); Ok(()) })?;
        // SAFETY: every view lies inside a live page pool of its rank (checked by `view`); the
        // cache drains the copy stream before it hands either page to anyone else.
        Ok(unsafe { self.copies.copy_d2d(&copies) }?)
    }

    fn drain(&self) -> Result<(), BoxError> {
        Ok(self.copies.drain()?)
    }

    fn page_device(&self, page: u32) -> Option<u8> {
        self.parity().then_some((page & 1) as u8)
    }

    fn page_segments(&self, page: u32) -> Vec<DeviceRange> {
        page_segments(&self.paged, self.parity(), self.engine.layers_kv(), self.headers(), page)
    }

    fn mark_segments(&self, slot: MarkSlot) -> Vec<DeviceRange> {
        let draft = self.draft_marks.as_ref().and_then(|marks| marks.mark(slot).ok());
        let bms = self.bms_marks.as_ref().and_then(|marks| marks.mark(slot).ok());
        draft.into_iter().chain(bms).map(|mark| DeviceRange { addr: mark.ptr as u64, bytes: mark.bytes }).collect()
    }

    fn host_tail(&self) -> Vec<DeviceRange> {
        vec![DeviceRange { addr: self.scratch.buffer.ptr as u64, bytes: 1 }]
    }
}

/// One continued prefill: every layer's output digest, every row's logits digest and argmax,
/// and the last row.
struct SuffixRun {
    layers: Vec<u64>,
    logits: u64,
    argmax: Vec<usize>,
    last: Vec<f32>,
}

type Experts<'t, 'l> = Option<(&'t mut crate::shared::spark_intake::SparkLink<'l>, &'t tokio::runtime::Runtime)>;

/// Prefill `embed` into `placement` in chunks of `chunk` rows, digesting each layer's rows and
/// (with `logits`) every row's logits.
fn prefill_digest(engine: &GlmEngine<'_>, placement: &mut GlmPlacement, tokens: &[u32], chunk: usize, logits: bool,
    experts: &mut Experts<'_, '_>) -> Result<SuffixRun> {
    use std::hash::{Hash, Hasher};
    let vocab = engine.cfg.vocab_size;
    let mut hashers: Vec<std::collections::hash_map::DefaultHasher> = Vec::new();
    let mut logit_hash = std::collections::hash_map::DefaultHasher::new();
    let (mut argmax, mut last) = (Vec::new(), Vec::new());
    for part in tokens.chunks(chunk) {
        let mut on_layer = |layer: usize, rows: &[u8]| -> Result<()> {
            if hashers.len() <= layer {
                hashers.resize_with(layer + 1, Default::default);
            }
            rows.hash(&mut hashers[layer]);
            Ok(())
        };
        let transport = experts.as_mut().map(|(t, r)| (&mut **t, *r));
        if logits {
            let consumer = crate::shared::probe::CallbackRows::new(|_, values: &[f32]| {
                anyhow::ensure!(values.len() == vocab && values.iter().all(|v| v.is_finite()),
                    "GLM resume logits shape/finite mismatch");
                values.iter().for_each(|v| v.to_bits().hash(&mut logit_hash));
                argmax.push(values.iter().enumerate().max_by(|x, y| x.1.total_cmp(y.1)).map_or(0, |(i, _)| i));
                last = values.to_vec();
                Ok(())
            });
            engine.prefill_consumer(placement, part, transport, Some(&mut on_layer),
                crate::shared::probe::ScoringRows { consumer: &consumer, position: 1 })?
                .ok_or_else(|| anyhow::anyhow!("the resume check needs every layer"))?;
        } else {
            engine.prefill_rows_logits(placement, part, transport, Some(&mut on_layer), 1)?
                .ok_or_else(|| anyhow::anyhow!("the resume check needs every layer"))?;
        }
    }
    Ok(SuffixRun { layers: hashers.iter().map(Hasher::finish).collect(), logits: logit_hash.finish(), argmax, last })
}

fn download(engine: &GlmEngine<'_>, addr: u64, bytes: usize, template: CuteafdDeviceBuffer) -> Result<Vec<u8>> {
    // SAFETY: the engine owns this stream; draining it retires every write to the range.
    for rank in 0..engine.ranks() {
        engine.on(rank, || unsafe { engine.library.cuda_stream_synchronize(engine.stream_of(rank)) })?;
    }
    let mut out = vec![0u8; bytes];
    let rank = (0..engine.ranks())
        .find(|&r| engine.device_of(r) == template.device_id)
        .unwrap_or(0);
    engine.rank_stream(rank).copy_d2h(
        &mut out,
        CuteafdDeviceBuffer { ptr: addr as *mut std::ffi::c_void, bytes, ..template },
    )?;
    Ok(out)
}

/// Every paged byte of `placement`'s first `len` rows (latent records; index keys and scales on
/// full-indexer layers), layer by layer, in position order.
fn paged_rows(family: &GlmPrefix<'_, '_>, placement: &GlmPlacement, len: usize) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    for (p, &page) in placement.pages.iter().enumerate().take(len.div_ceil(PAGE_ROWS)) {
        let rows = (len - p * PAGE_ROWS).min(PAGE_ROWS);
        let (owner, page) = locate_page(family.parity(), page);
        for &(_, records, index) in family.paged.iter().filter(|(rank, _, _)| !family.parity() || *rank == owner) {
            if let Some((records, row_bytes)) = records {
                let record_page = PAGE_ROWS * row_bytes + family.headers();
                out.extend_from_slice(&download(family.engine, records.ptr as u64 + (page * record_page) as u64,
                    rows * row_bytes, records)?);
            }
            if let Some(index) = index {
                let bytes = download(family.engine, index.ptr as u64 + (page * INDEX_PAGE_BYTES) as u64,
                    INDEX_PAGE_BYTES, index)?;
                out.extend_from_slice(&bytes[..rows * INDEX_KEY_BYTES]);
                out.extend_from_slice(&bytes[INDEX_SCALES..INDEX_SCALES + rows * 4]);
            }
        }
    }
    Ok(out)
}

/// glm-golden --resume-at P: prefill `tokens[..P]` into sequence A, capture its snapshot (shared
/// pages, the copied tail page), restore it into sequence B, continue both with the same chunks
/// and `decode` greedy single-row steps, and compare every layer's rows, every logit and every
/// paged row byte for byte (a restore must be exact). A straight prefill without the boundary
/// at P is reported too (informational: chunking changes may round differently).
/// With `cold`, B is prefilled from scratch on its own pages instead (no restore): the floor of
/// what the kernels themselves vary. The check runs `repeat` times on fresh sequences (every
/// attempt must be identical: the DSA top-k is deterministic, ties going to the lower index).
#[allow(clippy::too_many_arguments)]
pub fn resume_check(engine: &GlmEngine<'_>, tokens: &[u32],
    at: usize, n: usize, chunk: usize, decode: usize, cold: bool, repeat: usize, mut experts: Experts<'_, '_>)
    -> Result<()> {
    use super::engine::PageAllocator;
    use anyhow::{ensure, Context};
    ensure!(engine.weights.layers.len() == engine.cfg.layers, "--resume-at needs every layer");
    ensure!(experts.is_some() || engine.skip_routed(), "--resume-at needs Spark peers or --skip-routed-experts");
    ensure!(at > 0 && at < n && n <= tokens.len(), "--resume-at {at} must lie inside the {n} prefilled tokens");
    let chunk = chunk.clamp(1, engine.prefill_rows);
    let embed = &tokens[..n];
    let family = GlmPrefix::new(engine, false, 0)?;
    let mut allocator = PageAllocator::new(engine);
    let err = |e: BoxError| anyhow::anyhow!("{e}");
    let (mut identical, mut states_identical, mut last) = (0, 0, None);
    for _ in 0..repeat.max(1) {
    // A: prefill [0, P), capture (pages only), continue in place.
    let mut a = allocator.admit(n + decode)?;
    prefill_digest(engine, &mut a, &embed[..at], chunk, false, &mut experts)?;
    family.drain().map_err(err)?;
    let started = std::time::Instant::now();
    // B: a second sequence restored from the snapshot (shared full pages, its own tail page).
    let mut b = if cold {
        let mut b = allocator.admit(n + decode)?;
        prefill_digest(engine, &mut b, &embed[..at], chunk, false, &mut experts)?;
        b
    } else {
        let (mut b, copy) = allocator.fork(&a, at, n + decode)?;
        if let Some(copy) = copy {
            family.copy_rows(copy).map_err(err)?;
        }
        family.restore(None, &mut b, at).map_err(err)?;
        b
    };
    family.drain().map_err(err)?;
    let restore_ms = started.elapsed().as_secs_f64() * 1e3;
    // The state at P (every paged row): what a restore must reproduce.
    let state_at = paged_rows(&family, &a, at)? == paged_rows(&family, &b, at)?;
    let straight = prefill_digest(engine, &mut a, &embed[at..], chunk, true, &mut experts)?;
    let restored = prefill_digest(engine, &mut b, &embed[at..], chunk, true, &mut experts)?;
    let first_layer = straight.layers.iter().zip(&restored.layers).position(|(x, y)| x != y);
    let logits_equal = straight.logits == restored.logits;
    let max_diff = straight.last.iter().zip(&restored.last).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    let argmax = |l: &[f32]| l.iter().enumerate().max_by(|x, y| x.1.total_cmp(y.1)).map_or(0, |(i, _)| i as u32);
    let (mut next_a, mut next_b) = (argmax(&straight.last), argmax(&restored.last));
    let mut decode_equal = next_a == next_b;
    for _ in 0..decode {
        let transport = experts.as_mut().map(|(t, r)| (&mut **t, *r));
        let la = engine.verify(&mut [(&mut a, 1)], &[next_a], transport, None)?.context("decode logits")?;
        let transport = experts.as_mut().map(|(t, r)| (&mut **t, *r));
        let lb = engine.verify(&mut [(&mut b, 1)], &[next_b], transport, None)?.context("decode logits")?;
        decode_equal &= la.iter().zip(&lb).all(|(x, y)| x.to_bits() == y.to_bits());
        (next_a, next_b) = (argmax(&la), argmax(&lb));
    }
    let len = a.len;
    let paged_equal = paged_rows(&family, &a, len)? == paged_rows(&family, &b, len)?;
    println!("resume at {at} of {n} (chunks of {chunk}, {decode} decode steps): state at {at} {} | layers {} | logits \
        {} (last row max |diff| {max_diff:.3e}) | decode {} | paged rows 0..{len} {} | fork+restore {restore_ms:.1} ms",
        if state_at { "identical" } else { "DIFFERS" },
        first_layer.map_or("identical".to_string(), |l| format!("differ from layer {l}")),
        if logits_equal { "identical" } else { "DIFFER" }, if decode_equal { "identical" } else { "DIFFERS" },
        if paged_equal { "identical" } else { "DIFFER" });
    allocator.release(b);
    allocator.release(a);
    identical += usize::from(first_layer.is_none() && logits_equal && decode_equal && paged_equal);
    states_identical += usize::from(state_at);
    last = Some(restored);
    }
    let restored = last.context("no attempt")?;
    let repeat = repeat.max(1);
    // C: one prefill with no boundary at P (chunking changes may round differently; informational).
    let mut c = allocator.admit(n)?;
    let whole = prefill_digest(engine, &mut c, embed, chunk, true, &mut experts)?;
    let x = &whole.argmax[at..];
    let agree = x.iter().zip(&restored.argmax).filter(|(p, q)| p == q).count();
    let last_equal = whole.last.iter().zip(&restored.last).all(|(p, q)| p.to_bits() == q.to_bits());
    println!("vs one straight prefill without the boundary at {at}: suffix top-1 agreement {agree}/{}, last row logits {}",
        x.len(), if last_equal { "identical" } else { "differ" });
    allocator.release(c);
    println!("resume at {at} of {n} (chunks of {chunk}): {identical}/{repeat} attempts byte-identical, state at {at} \
        identical in {states_identical}/{repeat}{}", if cold { " [cold floor: B prefilled, not restored]" } else { "" });
    ensure!(states_identical == repeat, "the restored state differs from the captured one");
    ensure!(identical == repeat, "the restored sequence's continuation differs from the straight one");
    Ok(())
}

#[cfg(test)]
mod ownership_tests {
    use super::*;

    #[test]
    #[ignore = "sealed ML4 native library, published checkpoint and five real Spark workers"]
    fn native_ml4_window_restore_matches_fresh_warm_and_cold() -> Result<()> {
        use super::super::{dflash, EngineArgs};
        use anyhow::{Context, ensure};
        use clap::Parser;
        #[derive(Parser)]
        struct Parse { #[command(flatten)] engine: EngineArgs }
        let env = |key| std::env::var(key).with_context(|| format!("ML4 native proof needs {key}"));
        let mut args = Parse::try_parse_from(["test", "--snapshot", &env("CUTEAFD_GOLDEN_SNAPSHOT")?,
            "--native-lib", &env("CUTEAFD_NATIVE_LIB")?, "--manifest", &env("CUTEAFD_PROGRAM_MANIFEST")?,
            "--peers", &env("CUTEAFD_GOLDEN_PEERS")?, "--dspark", "--pool-tokens", "0",
            "--max-context-tokens", "1048576", "--rtx-expert-layers", "0", "--prefix-mark-slots", "2"] )?.engine;
        super::super::resolve_prefill(&mut args)?;
        let opened = super::super::open(&args)?;
        ensure!(opened.cfg.variant.ml4().is_some(), "native proof requires ML4");
        opened.with_engine(&args, |engine, mut transport, runtime| {
            let error = |e: BoxError| anyhow::anyhow!("{e}");
            let family = GlmPrefix::new(engine, false, 2)?;
            let drafter = engine.drafter.as_ref().context("native proof needs bundled drafter")?;
            ensure!(drafter.mla_windows_only() && family.mark_bytes() > cuteafd_loader_plan::formats::dflash::WINDOW_MARK_HEADER,
                "native proof requires retained MLA window marks");
            // Hold target taps fixed: full contiguous and tail-only histories must leave
            // every raw ring byte identical, independently of target prefill row ordering.
            let tap_width = drafter.cfg.taps.len() * drafter.cfg.hidden;
            let taps = (6284usize..8332).flat_map(|position| (0..tap_width).flat_map(move |column| {
                (0x3d00u16 + ((position * 37 + column) % 256) as u16).to_le_bytes()
            })).collect::<Vec<_>>();
            drafter.put_taps(&taps)?;
            let wide = drafter.mla_context_projection_readback(0, 2048)?;
            let tail = drafter.mla_context_projection_readback(1908, 140)?;
            let mut projection_identical = true;
            for (index, label) in ["fc", "rmsnorm"].iter().enumerate() {
                let expected = &wide[index][1908 * drafter.cfg.hidden * 2..];
                let differing = expected.iter().zip(&tail[index]).enumerate()
                    .filter(|(_, (a, b))| a != b).map(|(offset, (a, b))| (offset, *a, *b))
                    .collect::<Vec<_>>();
                println!("ML4 context {label} n2048/tail140: differing_bytes={} first={:?}",
                    differing.len(), differing.first());
                projection_identical &= differing.is_empty();
            }
            ensure!(projection_identical, "MLA context FC/norm arithmetic is not row-invariant");
            for length in [8192usize, 8332] {
                let mut states = Vec::new();
                let mut proposals = Vec::new();
                for tail_only in [false, true] {
                    drafter.reset_context(0, 0)?;
                    let first = if tail_only { length - dflash::TAP_ROWS } else { 0 };
                    for start in (first..length).step_by(dflash::TAP_ROWS) {
                        let rows = (length - start).min(dflash::TAP_ROWS);
                        let taps = (start..start + rows).flat_map(|position| (0..tap_width).flat_map(move |column| {
                            (0x3d00u16 + ((position * 37 + column) % 256) as u16).to_le_bytes()
                        })).collect::<Vec<_>>();
                        drafter.put_taps(&taps)?;
                        drafter.update(&(0..rows).map(|tap_row| dflash::ContextRow {
                            tap_row, slot: 0, position: start + tap_row }).collect::<Vec<_>>())?;
                    }
                    let state = drafter.mla_readback(0, 0)?;
                    assert_eq!(state.frontier, (0, length));
                    let proposal = drafter.draft_device_diagnostic(&[dflash::DraftSeq {
                        slot: 0, anchor: 2201, position: length, valid_from: 0 }],
                        &engine.embedding, engine.draft_target_head()?)?.remove(0).tokens;
                    assert_eq!(drafter.mla_readback(0, 0)?, state, "proposal rollback canonicalizes slack");
                    states.push(state);
                    proposals.push(proposal);
                }
                assert_eq!(states[0], states[1], "full/tail entire raw owners and frontier at {length}");
                assert_eq!(proposals[0], proposals[1], "full/tail native proposals at {length}");
                println!("ML4 native full/tail {length}: raw owner bytes, frontier and proposals identical");
            }
            let params = cuteafd_loader_placement::plan::checkpoint::read_json(&opened.snapshot.join("params.json"))?;
            let cfg = cuteafd_loader_glm5::families::mistral_large4::dspark::Ml4DsparkConfig::from_params(
                &params, engine.cfg.layers)?;
            // Cross the page-rounded (window + block) ring and retain a partial target page.
            let prefix_len = (cfg.window + cfg.depth).div_ceil(PAGE_ROWS) * PAGE_ROWS + 3;
            let tokens = (0..prefix_len).map(|i| 1000 + (i * 37 % 4096) as u32).collect::<Vec<_>>();
            let suffix = [2201, 2202, 2203];
            let capacity = tokens.len() + suffix.len() + drafter.cfg.drafts() + 2;
            let mut allocator = super::super::engine::PageAllocator::new(engine);
            let argmax = |values: &[f32]| values.iter().enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
            let mut prefill = |placement: &mut GlmPlacement, ids: &[u32]| -> Result<u32> {
                let mut next = None;
                for chunk in ids.chunks(256) {
                    let start = placement.len;
                    let logits = engine.prefill(placement, chunk,
                        transport.as_deref_mut().map(|t| (t, runtime)), None)?.context("prefill logits")?;
                    drafter.update(&(0..chunk.len()).map(|r| dflash::ContextRow {
                        tap_row: r, slot: 0, position: start + r }).collect::<Vec<_>>())?;
                    next = Some(argmax(&logits));
                }
                next.context("empty native prefill")
            };
            let mut saved = allocator.admit(capacity)?;
            saved.draft_slot = Some(0);
            family.bind(&mut saved).map_err(error)?;
            prefill(&mut saved, &tokens)?;
            assert_eq!(drafter.mla_frontier(0)?, (0, prefix_len));
            family.capture(MarkSlot(0), &saved, prefix_len).map_err(error)?;
            family.drain().map_err(error)?;
            let saved_draft = drafter.mla_readback(0, 0)?;
            let saved_target = paged_rows(&family, &saved, prefix_len)?;
            family.discard(&mut saved).map_err(error)?;
            drop(prefill);
            let mut states = Vec::new();
            let mut proposals = Vec::new();
            let mut verifies = Vec::new();
            let mut common_verify = Vec::new();
            for arm in 0..4 {
                let restored = arm == 0 || arm == 3;
                let cold = arm < 2;
                let mut placement = if restored {
                    let (placement, tail) = allocator.fork(&saved, prefix_len, capacity)?;
                    if let Some(copy) = tail { family.copy_rows(copy).map_err(error)?; }
                    placement
                } else { allocator.admit(capacity)? };
                placement.draft_slot = Some(0);
                family.bind(&mut placement).map_err(error)?;
                if restored {
                    family.restore((!cold).then_some(MarkSlot(0)), &mut placement, prefix_len).map_err(error)?;
                    assert_eq!(paged_rows(&family, &placement, prefix_len)?, saved_target,
                        "restored target pages at the exact frontier");
                    if !cold { assert_eq!(drafter.mla_readback(0, 0)?, saved_draft, "warm window bytes"); }
                } else {
                    for chunk in tokens.chunks(256) {
                        let start = placement.len;
                        engine.prefill(&mut placement, chunk,
                            transport.as_deref_mut().map(|t| (t, runtime)), None)?;
                        drafter.update(&(0..chunk.len()).map(|r| dflash::ContextRow {
                            tap_row: r, slot: 0, position: start + r }).collect::<Vec<_>>())?;
                    }
                    if cold { drafter.reset_context(0, prefix_len)?; }
                }
                assert_eq!(drafter.mla_frontier(0)?, (if cold { prefix_len } else { 0 }, prefix_len));
                if cold {
                    let readback = drafter.mla_readback(0, 0)?;
                    assert!(readback.layers.iter().all(Vec::is_empty));
                    // A noncanonical captured frontier must restore cold, never reuse old windows.
                    family.capture(MarkSlot(1), &placement, prefix_len).map_err(error)?;
                    family.restore(Some(MarkSlot(1)), &mut placement, prefix_len).map_err(error)?;
                    assert_eq!(drafter.mla_frontier(0)?, (prefix_len, prefix_len));
                }
                let start = placement.len;
                let logits = engine.prefill(&mut placement, &suffix,
                    transport.as_deref_mut().map(|t| (t, runtime)), None)?.context("suffix logits")?;
                let anchor = argmax(&logits);
                drafter.update(&(0..suffix.len()).map(|r| dflash::ContextRow {
                    tap_row: r, slot: 0, position: start + r }).collect::<Vec<_>>())?;
                states.push(drafter.mla_readback(0, suffix.len())?);
                let proposed = drafter.draft_device_diagnostic(&[dflash::DraftSeq { slot: 0, anchor,
                    position: placement.len, valid_from: if cold { prefix_len } else { 0 } }],
                    &engine.embedding, engine.draft_target_head()?)?.remove(0).tokens;
                assert_eq!(proposed.len(), drafter.cfg.drafts());
                if arm == 0 { common_verify = std::iter::once(anchor).chain(proposed.iter().copied()).collect(); }
                else { assert_eq!(common_verify[0], anchor); }
                proposals.push(proposed);
                let start = placement.len;
                let logits = engine.verify(&mut [(&mut placement, common_verify.len())], &common_verify,
                    transport.as_deref_mut().map(|t| (t, runtime)), None)?.context("verify logits")?;
                verifies.push(logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
                // Only the anchor is committed; rejected provisional rows must stay unreachable.
                placement.len = start + 1;
                drafter.update(&[dflash::ContextRow { tap_row: 0, slot: 0, position: start }])?;
                assert_eq!(drafter.mla_frontier(0)?, (if cold { prefix_len } else { 0 }, start + 1));
                states.push(drafter.mla_readback(0, 1)?);
                family.drain().map_err(error)?;
                family.discard(&mut placement).map_err(error)?;
                allocator.release(placement);
            }
            assert_eq!(states[0], states[2], "restored/fresh cold suffix bytes and taps");
            assert_eq!(states[1], states[3], "restored/fresh cold accepted-only bytes and taps");
            assert_eq!(states[4], states[6], "fresh/restored warm suffix bytes and taps");
            assert_eq!(states[5], states[7], "fresh/restored warm accepted-only bytes and taps");
            assert_eq!(proposals[0], proposals[1], "restored/fresh cold proposals");
            assert_eq!(proposals[2], proposals[3], "fresh/restored warm proposals");
            assert!(verifies.iter().all(|v| *v == verifies[0]), "all four target verify logits must match bitwise");
            allocator.release(saved);
            println!("ML4 native window restore: warm/cold frontiers, window bytes, proposals and target verify PASS");
            Ok(())
        })
    }

    struct MockDevice {
        layout: FamilyLayout,
        frontiers: std::cell::RefCell<[usize; 3]>,
    }
    impl PrefixDevice for MockDevice {
        fn layout(&self) -> FamilyLayout { self.layout }
        fn identity(&self) -> cuteafd_core::PrefixIdentity {
            cuteafd_core::PrefixIdentity::new("glm5_mock_v1", cuteafd_core::KvRecords::mla(cuteafd_core::MlaKvLayout::Fp8))
        }
        fn capture(&self, _slot: MarkSlot, _placement: &GlmPlacement, _len: usize) -> Result<(), BoxError> { Ok(()) }
        fn restore(&self, _mark: Option<MarkSlot>, placement: &mut GlmPlacement, len: usize) -> Result<(), BoxError> { placement.len = len; if let Some(slot) = placement.draft_slot { self.frontiers.borrow_mut()[slot] = len; } Ok(()) }
        fn bind(&self, placement: &mut GlmPlacement) -> Result<(), BoxError> { if let Some(slot) = placement.draft_slot { self.frontiers.borrow_mut()[slot] = 0; } Ok(()) }
        fn discard(&self, _placement: &mut GlmPlacement) -> Result<(), BoxError> { Ok(()) }
        fn draft_page_bytes(&self) -> usize { 0 }
        fn admit_draft_pages(&self, _placement: &mut GlmPlacement, _capacity: usize) -> Result<(), BoxError> { Ok(()) }
        fn draft_pages_valid(&self, _attachment: &cuteafd_engine::prefix::DraftPageAttachment) -> bool { false }
        fn draft_pages_revocable(&self, _attachment: &cuteafd_engine::prefix::DraftPageAttachment) -> bool { false }
        fn retain_draft_pages(&self, _attachment: &cuteafd_engine::prefix::DraftPageAttachment) -> Result<(), BoxError> { Ok(()) }
        fn capture_draft_pages(&self, _placement: &GlmPlacement, _len: usize)
        -> Result<Option<cuteafd_engine::prefix::DraftPageAttachment>, BoxError> { Ok(None) }
        fn release_draft_pages(&self, _attachment: &cuteafd_engine::prefix::DraftPageAttachment) -> Result<(), BoxError> { Ok(()) }
        fn promote_draft_pages(&self, _saved: &cuteafd_engine::prefix::DraftPageAttachment)
        -> Result<cuteafd_engine::prefix::DraftPageAttachment, BoxError> { Err("no pooled draft pages".into()) }
        fn draft_page_segments(&self, _page: cuteafd_engine::prefix::DraftPageId) -> Vec<DeviceRange> { Vec::new() }
        fn restore_draft_pages(&self, _attachment: Option<&cuteafd_engine::prefix::DraftPageAttachment>,
        _placement: &mut GlmPlacement, _frontier: usize) -> Result<(), BoxError> { Ok(()) }
        fn copy_rows(&self, _copy: TailCopy) -> Result<(), BoxError> { Ok(()) }
        fn drain(&self) -> Result<(), BoxError> { Ok(()) }
        fn page_device(&self, page: u32) -> Option<u8> { (self.layout.page_owners == PageOwners::Parity).then_some((page & 1) as u8) }
        fn page_segments(&self, _page: u32) -> Vec<DeviceRange> { Vec::new() }
        fn mark_segments(&self, _slot: MarkSlot) -> Vec<DeviceRange> { Vec::new() }
        fn host_tail(&self) -> Vec<DeviceRange> { Vec::new() }
        fn bms(&self) -> bool { self.layout.open_page != cuteafd_core::prefix::OpenPageRows::NoBmsPages }
    }

    #[test]
    fn ml4_reservation_top_up_past_16k_preserves_media_and_draft_frontiers() -> Result<()> {
        use crate::shared::kv_reserve::{Reserve, Reserving};
        use cuteafd_engine::prefix::{PrefixCache, PrefixConfig};
        use cuteafd_engine::reserve::{Lease, ReserveConfig};
        use cuteafd_hostcache::copy::StubCopyEngine;
        struct Request { placement: GlmPlacement, lease: Lease, produced: usize,
            initial_rows: usize, media: Vec<u8> }
        impl Reserving for Request {
            type Placement = GlmPlacement;
            fn lease(&self) -> &Lease { &self.lease }
            fn committed(&self) -> usize { self.placement.len }
            fn produced(&self) -> usize { self.produced }
            fn placement(&self) -> &GlmPlacement { &self.placement }
            fn placement_mut(&mut self) -> &mut GlmPlacement { &mut self.placement }
            fn closed(&self) -> bool { false }
        }
        for parity in [false, true] {
            let pages = if parity { 850 } else { 849 };
            let family = Prefix { device: MockDevice {
                layout: FamilyLayout { open_page: cuteafd_core::prefix::OpenPageRows::NoBmsPages, page_rows: PAGE_ROWS, pages, page_bytes: 64,
                    mark_bytes: 0, draft_bytes: 0, rule: ReuseRule::EXACT, mark_store: MarkStore::Arena,
                    page_owners: if parity { PageOwners::Parity } else { PageOwners::Uniform }, draft_page_bytes: 0 },
                frontiers: std::cell::RefCell::new([0; 3]) } };
            let mut cache = PrefixCache::<StubCopyEngine>::new(family.layout(), PrefixConfig {
                entries: 0, mark_slots: 0, keep_logits: false, min_tokens: PAGE_ROWS }, None)?;
            let mut reserve = Reserve::new(ReserveConfig::new(640, 0, -1, 1 << 20)?, PAGE_ROWS);
            let (mut active, mut stalled) = (Vec::<Request>::new(), Vec::<Request>::new());
            for slot in 0..3 {
                let lease = reserve.lease(16_320, 3000, 4, Reserve::limit(&cache, &family, 1 << 20))?;
                let rows = reserve.admit(&cache, &family, &active, &stalled, &[], &lease).unwrap();
                let placement = cache.admit_cold(&family, 16_320, rows,
                    |pages| GlmPlacement { pages, len: 16_320, state_slot: slot as i32, draft_slot: Some(slot), bms_slot: None, media_spans: Vec::new() })?.placement;
                family.frontiers.borrow_mut()[slot] = 16_320;
                let initial_rows = placement.pages.len() * PAGE_ROWS;
                active.push(Request { placement, lease, produced: 1, initial_rows, media: vec![slot as u8; 128] });
            }
            let mut waited = std::collections::BTreeSet::new();
            let (mut resumed, mut beyond_initial) = (false, false);
            for _ in 0..4000 {
                let before = *family.frontiers.borrow();
                reserve.round(&mut cache, &family, &mut active, &mut stalled, &[], |_, _| panic!("no early end"))?;
                assert_eq!(*family.frontiers.borrow(), before, "top-up/stall cannot reset a drafter ring");
                for request in &stalled { waited.insert(request.placement.draft_slot.unwrap()); }
                for request in active.iter().chain(&stalled) {
                    let slot = request.placement.draft_slot.unwrap();
                    assert_eq!(request.media, vec![slot as u8; 128]);
                    assert_eq!(family.frontiers.borrow()[slot], request.placement.len);
                }
                for request in &mut active {
                    let p = &mut request.placement;
                    let slot = p.draft_slot.unwrap();
                    resumed |= waited.contains(&slot);
                    beyond_initial |= p.len + 4 > request.initial_rows;
                    for pos in p.len..p.len + 4 {
                        let physical = p.slot(pos)? as usize;
                        let page = physical / PAGE_ROWS;
                        assert!(page < pages && cache.pool().refs(page as u32) > 0);
                        if parity {
                            let (owner, local) = locate_page(true, page as u32);
                            assert_eq!(family.page_device(page as u32), Some(owner as u8));
                            assert!(local < pages.div_ceil(2));
                        }
                    }
                    p.len += 4;
                    family.frontiers.borrow_mut()[slot] = p.len;
                    request.produced += 4;
                }
                let (done, running): (Vec<_>, Vec<_>) = active.drain(..).partition(|r| r.placement.len >= r.lease.end());
                active = running;
                for request in done { cache.release(&family, &request.placement.pages)?; }
                if active.is_empty() && stalled.is_empty() { break; }
            }
            assert!(active.is_empty() && stalled.is_empty());
            assert!(resumed && beyond_initial && !waited.is_empty());
            assert!(reserve.stats().top_ups > 0 && reserve.stats().stalls > 0);
            assert_eq!(cache.pool().free(), pages);
        }
        Ok(())
    }


    fn buffer(addr: usize, bytes: usize, rank: usize) -> CuteafdDeviceBuffer {
        CuteafdDeviceBuffer { ptr: addr as *mut std::ffi::c_void, bytes, device_id: rank as i32, flags: 0 }
    }

    /// BMS latent pages (#419): each page is its 64 records then four 272 B headers; snapshots and
    /// host offload carry the whole page, a tail copy carries the rows and the header region, and
    /// every other record keeps its plain page (no header bytes).
    /// #419 (GLM 5.3 G9): a BMS launch declares its open page's staged rows not carried, so the
    /// cache holds a hit on a 2660-row prompt (41 sealed pages and 36 open rows) to 2624 rows,
    /// and a restore inside the open page is refused rather than read from stale staging.
    #[test]
    fn bms_launches_resume_on_sealed_pages_and_refuse_open_page_restores() {
        use cuteafd_core::prefix::OpenPageRows;
        let open_page = OpenPageRows::of(true, false);
        assert_eq!(open_page, OpenPageRows::NotCarried);
        let layout = FamilyLayout { open_page, page_rows: PAGE_ROWS, pages: 64, page_bytes: 64, mark_bytes: 0,
            draft_bytes: 0, rule: ReuseRule::paged(PAGE_ROWS), mark_store: MarkStore::Arena,
            page_owners: PageOwners::Uniform, draft_page_bytes: 0 };
        assert_eq!(layout.reuse().skipped(2660, 2660), 2624, "an exact frontier inside the open page");
        assert_eq!(layout.reuse().skipped(2700, 2760), 2688, "a partial match");
        assert_eq!(layout.reuse().skipped(2624, 2624), 2624);
        let family = Prefix { device: MockDevice { layout, frontiers: std::cell::RefCell::new([0; 3]) } };
        let mut placement = GlmPlacement { pages: (0..42).collect(), len: 0, state_slot: 0, draft_slot: None, bms_slot: None, media_spans: Vec::new() };
        let refused = family.restore(None, &mut placement, 2660).unwrap_err().to_string();
        assert!(refused.contains("inside an open page"), "{refused}");
        assert_eq!(placement.len, 0, "nothing restored");
        family.restore(None, &mut placement, 2624).unwrap();
        assert_eq!(placement.len, 2624);
        // The production layout declares it from the launch's record (fp8: no BMS pages) and
        // whether marks carry the staging (none without mark slots).
        let source = include_str!("prefix.rs").split("\n#[cfg(test)]").next().unwrap();
        assert!(source.contains("open_page: cuteafd_core::prefix::OpenPageRows::of(self.bms(), self.bms_marks.is_some())"));
    }

    /// #419: marks carry the BMS open page's staging, so an identical repeat of a prompt ending
    /// inside an open page (70 rows: 6 past the sealed page) resumes whole at its frontier with
    /// its mark and recomputes nothing; cold and cached runs then append through the same rows.
    #[test]
    fn bms_marks_resume_an_identical_repeat_whole() -> Result<()> {
        use cuteafd_core::prefix::OpenPageRows;
        use cuteafd_engine::prefix::{After, PrefixCache, PrefixConfig, SnapshotKind};
        use cuteafd_hostcache::copy::StubCopyEngine;
        let layout = FamilyLayout { open_page: OpenPageRows::of(true, true), page_rows: PAGE_ROWS, pages: 64,
            page_bytes: 64, mark_bytes: 64, draft_bytes: 0, rule: ReuseRule::EXACT, mark_store: MarkStore::Arena,
            page_owners: PageOwners::Uniform, draft_page_bytes: 0 };
        assert_eq!(layout.open_page, OpenPageRows::CarriedByMark);
        let family = Prefix { device: MockDevice { layout, frontiers: std::cell::RefCell::new([0; 3]) } };
        let mut cache = PrefixCache::<StubCopyEngine>::new(layout, PrefixConfig {
            entries: 4, mark_slots: 4, keep_logits: true, min_tokens: 1 }, None)?;
        let prompt: Vec<u32> = (100..170).collect();
        let placement = |slot: usize| move |pages: Vec<u32>| GlmPlacement { pages, len: 0, state_slot: slot as i32, draft_slot: None, bms_slot: Some(slot), media_spans: Vec::new() };
        let cold = cache.admit(&family, &prompt, 160, false, placement(0))?;
        assert_eq!(cold.resume, 0);
        let mut cold = cold.placement;
        cold.len = prompt.len();
        cache.capture(&family, SnapshotKind::Prompt, &prompt, &cold, After::from_logits(&[0.0, 1.0], true))?;
        let repeat = cache.admit(&family, &prompt, 160, false, placement(1))?;
        assert_eq!((repeat.resume, repeat.placement.len), (prompt.len(), prompt.len()), "nothing recomputed");
        assert!(repeat.after.is_some_and(|after| after.logits.is_some()), "the first token comes from the snapshot");
        assert_eq!(cache.stats().hit_tokens, prompt.len() as u64);
        // Without the mark the same restore is refused: the staging would be the slot's stale rows.
        let mut bare = GlmPlacement { pages: (0..3).collect(), len: 0, state_slot: 2, draft_slot: None, bms_slot: Some(2), media_spans: Vec::new() };
        assert!(family.restore(None, &mut bare, prompt.len()).is_err());
        family.restore(Some(MarkSlot(0)), &mut bare, prompt.len()).unwrap();
        cache.release(&family, &cold.pages)?;
        cache.release(&family, &repeat.placement.pages)?;
        Ok(())
    }

    #[test]
    fn bms_pages_snapshot_their_headers_with_their_rows() {
        use cuteafd_core::MlaKvLayout::{Fp8, I4, I4m, I4mRopeI8};
        assert_eq!([Fp8, I4].map(latent_headers), [0, 0]);
        assert_eq!([I4m, I4mRopeI8].map(latent_headers), [4 * 272, 4 * 272]);
        let (rope, nope, headers) = (352, 288, 4 * 272);
        let (rope_page, nope_page) = (PAGE_ROWS * rope + headers, PAGE_ROWS * nope + headers);
        assert_eq!((rope_page, nope_page), (23_616, 19_520));
        let paged = vec![
            (0, Some((buffer(0x100000, 4 * rope_page, 0), rope)), Some(buffer(0x200000, 4 * INDEX_PAGE_BYTES, 0))),
            (0, Some((buffer(0x300000, 4 * nope_page, 0), nope)), None),
        ];
        let segments = page_segments(&paged, false, true, headers, 2);
        assert_eq!(segments.iter().map(|s| (s.addr, s.bytes)).collect::<Vec<_>>(), vec![
            (0x100000 + 2 * rope_page as u64, rope_page), (0x200000 + 2 * INDEX_PAGE_BYTES as u64, INDEX_PAGE_BYTES),
            (0x300000 + 2 * nope_page as u64, nope_page)]);
        let mut copies = Vec::new();
        copy_rows(&paged, false, headers, TailCopy { from: 1, to: 3, rows: 5, owner: None }, |_, dst, src| {
            copies.push((dst.ptr as usize, src.ptr as usize, src.bytes)); Ok(())
        }).unwrap();
        assert_eq!(copies, [
            (0x100000 + 3 * rope_page, 0x100000 + rope_page, 5 * rope),
            (0x100000 + 3 * rope_page + 64 * rope, 0x100000 + rope_page + 64 * rope, headers),
            (0x200000 + 3 * INDEX_PAGE_BYTES, 0x200000 + INDEX_PAGE_BYTES, 5 * INDEX_KEY_BYTES),
            (0x200000 + 3 * INDEX_PAGE_BYTES + INDEX_SCALES, 0x200000 + INDEX_PAGE_BYTES + INDEX_SCALES, 5 * 4),
            (0x300000 + 3 * nope_page, 0x300000 + nope_page, 5 * nope),
            (0x300000 + 3 * nope_page + 64 * nope, 0x300000 + nope_page + 64 * nope, headers)]);
        // A BMS family's continuing writer rewrites the open page when it seals (RFC #402 C6).
        for (len, frontier) in [(0, 0), (63, 0), (64, 64), (65, 64), (8191, 8128)] {
            assert_eq!(cuteafd_core::bms_write_frontier(len), frontier);
        }
    }

    #[test]
    fn layers_page_segments_and_copy_rows_cover_each_owner_once() {
        let record_page = PAGE_ROWS * RECORD_BYTES;
        let paged = vec![
            (0, Some((buffer(0x100000, 4 * record_page, 0), RECORD_BYTES)), Some(buffer(0x200000, 4 * INDEX_PAGE_BYTES, 0))),
            (1, Some((buffer(0x300000, 4 * record_page, 1), RECORD_BYTES)), None),
            (1, Some((buffer(0x400000, 4 * record_page, 1), RECORD_BYTES)), Some(buffer(0x500000, 4 * INDEX_PAGE_BYTES, 1))),
        ];
        let segments = page_segments(&paged, false, true, 0, 2);
        assert_eq!(segments.iter().map(|s| (s.addr, s.bytes)).collect::<Vec<_>>(), vec![
            (0x100000 + (2 * record_page) as u64, record_page),
            (0x200000 + (2 * INDEX_PAGE_BYTES) as u64, INDEX_PAGE_BYTES),
            (0x300000 + (2 * record_page) as u64, record_page),
            (0x400000 + (2 * record_page) as u64, record_page),
            (0x500000 + (2 * INDEX_PAGE_BYTES) as u64, INDEX_PAGE_BYTES),
        ]);
        for rows in [1, 17, PAGE_ROWS] {
            let mut copies = Vec::new();
            copy_rows(&paged, false, 0, TailCopy { from: 1, to: 2, rows, owner: None }, |rank, dst, src| {
                assert_eq!((src.device_id, dst.device_id), (rank as i32, rank as i32));
                copies.push((rank, dst.ptr as usize, src.ptr as usize, src.bytes));
                Ok(())
            }).unwrap();
            let mut expected = Vec::new();
            for &(rank, records, index) in &paged {
                let (records, _) = records.unwrap();
                expected.push((rank, records.ptr as usize + 2 * record_page,
                    records.ptr as usize + record_page, rows * RECORD_BYTES));
                if let Some(index) = index {
                    for (offset, bytes) in [(0, rows * INDEX_KEY_BYTES), (INDEX_SCALES, rows * 4)] {
                        expected.push((rank, index.ptr as usize + 2 * INDEX_PAGE_BYTES + offset,
                            index.ptr as usize + INDEX_PAGE_BYTES + offset, bytes));
                    }
                }
            }
            assert_eq!(copies, expected);
        }
        assert!(copy_rows(&paged, false, 0, TailCopy { from: 1, to: 2, rows: 1, owner: Some(0) },
            |_, _, _| panic!("invalid owner must not submit")).is_err());
    }

    /// Mistral Large 4: each layer's records at its own pitch (656 B RoPE, 528 B NoPE); a layer
    /// reading another's latent snapshots only its index pages (its source holds the records).
    #[test]
    fn mixed_record_contracts_and_latent_readers_snapshot_their_own_bytes() {
        let (rope, nope) = (PAGE_ROWS * 656, PAGE_ROWS * 528);
        let paged = vec![
            (0, Some((buffer(0x100000, 4 * rope, 0), 656)), Some(buffer(0x200000, 4 * INDEX_PAGE_BYTES, 0))),
            (0, Some((buffer(0x300000, 4 * nope, 0), 528)), None),
            (0, None, Some(buffer(0x400000, 4 * INDEX_PAGE_BYTES, 0))),
        ];
        let segments = page_segments(&paged, false, true, 0, 1);
        assert_eq!(segments.iter().map(|s| (s.addr, s.bytes)).collect::<Vec<_>>(), vec![
            (0x100000 + rope as u64, rope), (0x200000 + INDEX_PAGE_BYTES as u64, INDEX_PAGE_BYTES),
            (0x300000 + nope as u64, nope), (0x400000 + INDEX_PAGE_BYTES as u64, INDEX_PAGE_BYTES)]);
        let mut copies = Vec::new();
        copy_rows(&paged, false, 0, TailCopy { from: 0, to: 3, rows: 5, owner: None }, |_, dst, src| {
            copies.push((dst.ptr as usize, src.ptr as usize, src.bytes)); Ok(())
        }).unwrap();
        assert_eq!(copies[0], (0x100000 + 3 * rope, 0x100000, 5 * 656));
        assert_eq!(copies[3], (0x300000 + 3 * nope, 0x300000, 5 * 528));
        assert_eq!(copies.len(), 1 + 2 + 1 + 2, "no record copy for the latent reader");
        // The identity geometry names each layer's record pitch and latent ownership: the same
        // layers as RoPE records everywhere, without the reader, or on another rank differ.
        let identity = |paged: &[PagedBuffers]| cuteafd_core::PrefixIdentity::new("glm5_dsa_index_v1",
            cuteafd_core::KvRecords::mla(cuteafd_core::MlaKvLayout::Fp8)).with_geometry(&layer_geometry(paged));
        let ml4 = identity(&paged);
        assert_eq!(ml4, identity(&paged.clone()));
        let rope_only = paged.iter().map(|&(rank, records, index)|
            (rank, records.map(|(buffer, _)| (buffer, 656)), index)).collect::<Vec<_>>();
        let owned = paged.iter().map(|&(rank, records, index)|
            (rank, records.or(Some((buffer(0x500000, 4 * rope, 0), 656))), index)).collect::<Vec<_>>();
        let moved = paged.iter().map(|&(_, records, index)| (1, records, index)).collect::<Vec<_>>();
        for other in [rope_only, owned, moved] { assert_ne!(identity(&other), ml4); }
    }

    /// Every record on both models' real layers: a saved page and a restored row have each
    /// owner's own record size, and no record's prefixes match another's. The sizes are
    /// written by hand.
    #[test]
    fn every_record_saves_and_restores_its_own_bytes() {
        use cuteafd_core::MlaKvLayout::{Bf16, Fp8, I4RopeI8, I8RopeI8, I4, I8};
        for config in [cuteafd_loader_placement::plan::testing::glm5_full_config(), cuteafd_loader_placement::plan::testing::mistral_large4_config()] {
            let mut identities = Vec::new();
            for (record, rope, nope) in [(Fp8, 656, 528), (Bf16, 1152, 1024), (I8, 672, 544), (I8RopeI8, 608, 544), (I4, 416, 288), (I4RopeI8, 352, 288)] {
                let cfg = cuteafd_loader_glm5::families::glm5::GlmDsaConfig::from_hf(&config).unwrap().with_kv_cache(record);
                let paged: Vec<PagedBuffers> = super::super::engine::paged_layers(&cfg, &vec![true; cfg.layers]).into_iter()
                    .map(|(layer, bytes)| (0, bytes.map(|bytes| (buffer((layer + 1) << 32, 4 * PAGE_ROWS * bytes, 0), bytes)), None))
                    .collect();
                let owners: Vec<usize> = (0..cfg.layers).filter(|&layer| cfg.owns_kv(layer))
                    .map(|layer| if cfg.rope(layer) { rope } else { nope }).collect();
                let segments = page_segments(&paged, false, true, 0, 1);
                assert_eq!(segments.iter().map(|s| s.bytes).collect::<Vec<_>>(),
                    owners.iter().map(|bytes| PAGE_ROWS * bytes).collect::<Vec<_>>(), "{record}");
                let mut copies = Vec::new();
                copy_rows(&paged, false, 0, TailCopy { from: 0, to: 3, rows: 5, owner: None }, |_, _, src| {
                    copies.push(src.bytes); Ok(())
                }).unwrap();
                assert_eq!(copies, owners.iter().map(|bytes| 5 * bytes).collect::<Vec<_>>(), "{record}");
                identities.push(cuteafd_core::PrefixIdentity::new("glm5_dsa_index_v1", cuteafd_core::KvRecords::Mla {
                    layout: cfg.kv_cache, latent: cfg.kv_lora_rank, rope: cfg.qk_rope_head_dim })
                    .with_geometry(&layer_geometry(&paged)));
            }
            for (i, a) in identities.iter().enumerate() {
                for (j, b) in identities.iter().enumerate() { assert_eq!(a == b, i == j, "{i} {j}"); }
            }
        }
    }

    #[test]
    fn parity_tail_copy_rejects_cross_owner_pages() {
        assert!(copy_rows(&[], true, 0, TailCopy { from: 0, to: 1, rows: 1, owner: Some(0) },
            |_, _, _| panic!("cross-owner copy must not submit")).is_err());
    }

    /// Review #5513 (R2 Finding 1): if `drafter.discard_context(draft_slot)` fails inside
    /// `NativePrefix::discard`, the production helper (`discard_draft_slot`) must quarantine
    /// pooled MLA pages + the ring slot (never returning it to `free`), clear
    /// `placement.draft_slot`, and unbind `state_slot`, both on direct `discard` calls and
    /// when driven through `PrefixCache::admit` rollback.
    #[test]
    fn failed_discard_context_quarantines_ring_clears_draft_slot_and_unbinds_state_slot() -> Result<()> {
        use super::super::backend::DraftSlotPool;
        use cuteafd_engine::prefix::{After, PrefixCache, PrefixConfig, PrefixError, SnapshotKind};
        use cuteafd_hostcache::copy::StubCopyEngine;
        use std::{cell::RefCell, rc::Rc};

        // 1. Direct production `discard_draft_slot` call with failing `discard_context`.
        let pool = Rc::new(RefCell::new(DraftSlotPool::new(Some(2), 4)));
        let ring0 = pool.borrow_mut().acquire(2).expect("ring 0 acquired for state_slot 2");
        let ring1 = pool.borrow_mut().acquire(1).expect("ring 1 acquired for state_slot 1");
        assert_eq!((ring0, ring1, pool.borrow().free_len()), (0, 1, 0));

        let mut failed = GlmPlacement {
            pages: vec![0],
            len: 0,
            state_slot: 2,
            draft_slot: Some(ring0),
            bms_slot: None,
            media_spans: Vec::new(),
        };
        let mut quarantined_mla = Vec::new();
        let err = discard_draft_slot(
            &mut failed,
            Some(pool.as_ref()),
            |slot| {
                assert_eq!(slot, ring0);
                anyhow::bail!("injected discard_context failure")
            },
            |slot| quarantined_mla.push(slot),
        )
        .unwrap_err();
        assert!(err.to_string().contains("injected discard_context failure"), "{err}");
        assert_eq!(quarantined_mla, vec![ring0], "pooled MLA pages must be quarantined before taking draft_slot");
        assert_eq!(failed.draft_slot, None, "failed discard must clear placement.draft_slot");
        assert_eq!(pool.borrow().bound(2), None, "failed discard must unbind state_slot");
        assert_eq!(pool.borrow().free_len(), 0, "quarantined ring must not return to free");
        assert_eq!(pool.borrow().quarantined(), &[ring0]);
        assert!(!pool.borrow_mut().release(2, ring0), "later release cannot recycle quarantined ring");
        assert_eq!(pool.borrow_mut().acquire(2), None, "subsequent acquire must not reissue ring 0");
        assert_eq!(pool.borrow().quarantined(), &[ring0], "unbound state_slot must not double-quarantine");

        // Healthy sibling ring 1 still releases cleanly on successful discard_context.
        let mut healthy = GlmPlacement {
            pages: vec![1],
            len: 0,
            state_slot: 1,
            draft_slot: Some(ring1),
            bms_slot: None,
            media_spans: Vec::new(),
        };
        discard_draft_slot(&mut healthy, Some(pool.as_ref()), |_| Ok(()), |_| panic!("healthy discard must not quarantine"))
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        assert_eq!(healthy.draft_slot, None);
        assert_eq!(pool.borrow().bound(1), None);
        assert_eq!(pool.borrow().free_len(), 1);
        assert_eq!(pool.borrow_mut().acquire(2), Some(ring1), "state_slot 2 acquires healthy ring 1, never ring 0");

        // 2. Full `PrefixCache::admit` rollback when `restore` fails and `discard_context` also fails.
        struct FailingDiscardDevice {
            layout: FamilyLayout,
            draft_slots: Rc<RefCell<DraftSlotPool>>,
            quarantined_mla: RefCell<Vec<usize>>,
        }
        impl PrefixDevice for FailingDiscardDevice {
            fn layout(&self) -> FamilyLayout { self.layout }
            fn identity(&self) -> cuteafd_core::PrefixIdentity {
                cuteafd_core::PrefixIdentity::new("glm5_discard_test_v1", cuteafd_core::KvRecords::mla(cuteafd_core::MlaKvLayout::Fp8))
            }
            fn capture(&self, _: MarkSlot, _: &GlmPlacement, _: usize) -> Result<(), BoxError> { Ok(()) }
            fn restore(&self, _: Option<MarkSlot>, _: &mut GlmPlacement, _: usize) -> Result<(), BoxError> {
                Err("injected restore fault".into())
            }
            fn bind(&self, _: &mut GlmPlacement) -> Result<(), BoxError> { Ok(()) }
            fn quarantine_draft_pages(&self, placement: &GlmPlacement) {
                if let Some(slot) = placement.draft_slot {
                    self.quarantined_mla.borrow_mut().push(slot);
                }
            }
            fn quarantine(&self, placement: &mut GlmPlacement) {
                quarantine_draft_slot(placement, Some(self.draft_slots.as_ref()));
            }
            fn discard(&self, placement: &mut GlmPlacement) -> Result<(), BoxError> {
                discard_draft_slot(
                    placement,
                    Some(self.draft_slots.as_ref()),
                    |_| anyhow::bail!("injected rollback discard_context fault"),
                    |slot| self.quarantined_mla.borrow_mut().push(slot),
                )
            }
            fn draft_page_bytes(&self) -> usize { 0 }
            fn admit_draft_pages(&self, _: &mut GlmPlacement, _: usize) -> Result<(), BoxError> { Ok(()) }
            fn draft_pages_valid(&self, _: &cuteafd_engine::prefix::DraftPageAttachment) -> bool { false }
            fn draft_pages_revocable(&self, _: &cuteafd_engine::prefix::DraftPageAttachment) -> bool { false }
            fn retain_draft_pages(&self, _: &cuteafd_engine::prefix::DraftPageAttachment) -> Result<(), BoxError> { Ok(()) }
            fn capture_draft_pages(&self, _: &GlmPlacement, _: usize)
                -> Result<Option<cuteafd_engine::prefix::DraftPageAttachment>, BoxError> { Ok(None) }
            fn release_draft_pages(&self, _: &cuteafd_engine::prefix::DraftPageAttachment) -> Result<(), BoxError> { Ok(()) }
            fn promote_draft_pages(&self, _: &cuteafd_engine::prefix::DraftPageAttachment)
                -> Result<cuteafd_engine::prefix::DraftPageAttachment, BoxError> { Err("no pooled draft pages".into()) }
            fn draft_page_segments(&self, _: cuteafd_engine::prefix::DraftPageId) -> Vec<DeviceRange> { Vec::new() }
            fn restore_draft_pages(&self, _: Option<&cuteafd_engine::prefix::DraftPageAttachment>,
                _: &mut GlmPlacement, _: usize) -> Result<(), BoxError> { Ok(()) }
            fn copy_rows(&self, _: TailCopy) -> Result<(), BoxError> { Ok(()) }
            fn drain(&self) -> Result<(), BoxError> { Ok(()) }
            fn page_device(&self, _: u32) -> Option<u8> { None }
            fn page_segments(&self, _: u32) -> Vec<DeviceRange> { Vec::new() }
            fn mark_segments(&self, _: MarkSlot) -> Vec<DeviceRange> { Vec::new() }
            fn host_tail(&self) -> Vec<DeviceRange> { Vec::new() }
        }

        let rollback_pool = Rc::new(RefCell::new(DraftSlotPool::new(Some(2), 4)));
        let layout = FamilyLayout {
            open_page: cuteafd_core::prefix::OpenPageRows::NoBmsPages,
            page_rows: PAGE_ROWS,
            pages: 16,
            page_bytes: 64,
            mark_bytes: 0,
            draft_bytes: 0,
            rule: ReuseRule::EXACT,
            mark_store: MarkStore::Arena,
            page_owners: PageOwners::Uniform,
            draft_page_bytes: 0,
        };
        let family = Prefix {
            device: FailingDiscardDevice {
                layout,
                draft_slots: Rc::clone(&rollback_pool),
                quarantined_mla: RefCell::new(Vec::new()),
            },
        };
        let mut cache = PrefixCache::<StubCopyEngine>::new(
            layout,
            PrefixConfig { entries: 4, mark_slots: 0, keep_logits: true, min_tokens: 1 },
            None,
        )?;
        let prompt: Vec<u32> = (10..80).collect();
        let mut seed = cache.admit_cold(&family, prompt.len(), 128, |pages| GlmPlacement {
            pages,
            len: 0,
            state_slot: 0,
            draft_slot: None,
            bms_slot: None,
            media_spans: Vec::new(),
        })?.placement;
        seed.len = prompt.len();
        cache.capture(&family, SnapshotKind::Prompt, &prompt, &seed, After::from_logits(&[0.0, 1.0], true))?;
        cache.release(&family, &seed.pages)?;

        // Restore hit acquires ring 0 for state_slot=3, fails restore, then fails discard_context.
        let err = cache.admit(&family, &prompt, 128, false, |pages| {
            let draft_slot = rollback_pool.borrow_mut().acquire(3);
            GlmPlacement { pages, len: 0, state_slot: 3, draft_slot, bms_slot: None, media_spans: Vec::new() }
        });
        assert!(matches!(err, Err(PrefixError::Rollback { .. })), "failed discard_context must return PrefixError::Rollback");
        assert_eq!(rollback_pool.borrow().bound(3), None, "state_slot 3 must be unbound after failed discard");
        assert_eq!(rollback_pool.borrow().free_len(), 1, "only untouched ring 1 remains free");
        assert_eq!(rollback_pool.borrow().quarantined(), &[0], "ring 0 quarantined exactly once");
        assert_eq!(*family.quarantined_mla.borrow(), vec![0], "MLA pages quarantined exactly once");
        assert_eq!(rollback_pool.borrow_mut().acquire(3), Some(1), "next acquire on state_slot 3 gets healthy ring 1");
        Ok(())
    }

    /// Claude manual review #52619 idempotency guard: calling `discard` (when `discard_context`
    /// fails) FOLLOWED BY rollback calling `quarantine(placement)` again (or a redundant
    /// `DraftSlotPool::quarantine` / `release`) must NEVER quarantine or free the ring twice.
    #[test]
    fn failed_discard_followed_by_rollback_quarantine_is_idempotent() {
        use super::super::backend::DraftSlotPool;
        use std::cell::RefCell;

        let pool = RefCell::new(DraftSlotPool::new(Some(2), 4));
        let ring0 = pool.borrow_mut().acquire(2).expect("ring 0 acquired for state_slot 2");
        assert_eq!((ring0, pool.borrow().free_len()), (0, 1));

        let mut placement = GlmPlacement {
            pages: vec![0],
            len: 0,
            state_slot: 2,
            draft_slot: Some(ring0),
            bms_slot: None,
            media_spans: Vec::new(),
        };
        let mut mla_quarantines = 0usize;
        let err = discard_draft_slot(
            &mut placement,
            Some(&pool),
            |_| anyhow::bail!("injected discard_context fault"),
            |_| mla_quarantines += 1,
        )
        .unwrap_err();
        assert!(err.to_string().contains("injected discard_context fault"), "{err}");
        assert_eq!(mla_quarantines, 1);
        assert_eq!(placement.draft_slot, None);
        assert_eq!(pool.borrow().bound(2), None);
        assert_eq!(pool.borrow().free_len(), 1, "free_len unchanged (ring 1 still free, ring 0 not returned)");
        assert_eq!(pool.borrow().quarantined(), &[ring0]);

        // Now simulate PrefixCache::rollback calling family.quarantine(&mut placement) after
        // family.discard(&mut placement) returned Err, plus direct redundant pool calls.
        quarantine_draft_slot(&mut placement, Some(&pool));
        assert!(!pool.borrow_mut().quarantine(2, ring0));
        assert!(!pool.borrow_mut().release(2, ring0));

        assert_eq!(placement.draft_slot, None);
        assert_eq!(pool.borrow().bound(2), None);
        assert_eq!(pool.borrow().quarantined().len(), 1, "ring must be quarantined exactly once");
        assert_eq!(pool.borrow().quarantined(), &[ring0]);
        assert_eq!(pool.borrow().free_len(), 1, "free_len must remain unchanged");
    }
}

/// #2342: GLM 5.3's drafter/target state is GPU-only, so the rollback contract is
/// checked on the source: a restore rejects a placement without its pages before the
/// rings move (the shared window marks compare a mark's row before they copy it), and
/// discard drops the slot's drafter context for the cold bind.
#[cfg(test)]
mod rollback_tests {
    fn production() -> &'static str {
        include_str!("prefix.rs").split("\n#[cfg(test)]").next().unwrap()
    }
    fn body<'a>(source: &'a str, needle: &str) -> &'a str {
        let rest = &source[source.find(needle).unwrap_or_else(|| panic!("{needle}"))..];
        let end = rest.find("\n    }\n").map_or(rest.len(), |e| e + 6);
        &rest[..end]
    }
    fn body_containing<'a>(source: &'a str, needle: &str, marker: &str) -> &'a str {
        let mut at = 0;
        while let Some(found) = source[at..].find(needle) {
            let start = at + found;
            let rest = &source[start..];
            let end = rest.find("\n    }\n").map_or(rest.len(), |e| e + 6);
            if rest[..end].contains(marker) { return &rest[..end]; }
            at = start + needle.len();
        }
        panic!("no {needle} body contains {marker}");
    }

    #[test]
    fn a_failed_restore_is_discarded_before_the_cold_bind() {
        let source = production();
        let restore = body_containing(source, "fn restore(&self, mark: Option<MarkSlot>, placement: &mut GlmPlacement, len: usize) -> Result<(), BoxError> {", "rings.restore");
        let extent = restore.find("len.div_ceil(PAGE_ROWS) > placement.pages.len()")
            .expect("restore validates the destination pages");
        let write = restore.find("marks.rings.restore").expect("restore moves the window mark");
        assert!(extent < write, "restore must reject before moving any state");
        let discard = body_containing(source, "fn discard(&self, placement: &mut GlmPlacement) -> Result<(), BoxError> {",
            "discard_context");
        assert!(discard.contains("discard_context(draft_slot)"),
            "discard drops the partially restored drafter context");
        assert!(discard.contains("discard_draft_slot("),
            "NativePrefix::discard delegates to production discard_draft_slot helper");
        assert!(discard.contains("quarantine_mla_pages(draft_slot)"),
            "NativePrefix::discard quarantines pooled MLA pages on discard_context error");
        let quarantine = body_containing(source, "fn quarantine(&self, placement: &mut GlmPlacement) {",
            "quarantine_draft_slot");
        assert!(quarantine.contains("quarantine_draft_slot(placement, self.draft_slots.as_deref())"),
            "NativePrefix::quarantine delegates to production quarantine_draft_slot helper");
        let bind = body_containing(source, "fn bind(&self, placement: &mut GlmPlacement) -> Result<(), BoxError> {", "reset_context");
        assert!(bind.contains("reset_context(draft_slot, 0)"),
            "a cold bind starts the drafter slot empty");
        assert!(source.contains("fn discard(&self, placement: &mut GlmPlacement) -> Result<(), BoxError>{ self.device.discard(placement) }"),
            "the family wrapper delegates discard to the device");
    }
}

#[cfg(test)]
#[path = "prefix/restore_order_tests.rs"]
mod restore_order_tests;
