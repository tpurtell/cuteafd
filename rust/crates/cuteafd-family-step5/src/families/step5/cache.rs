//! Committed state only. Proposal workspaces never alias these planes.
use crate::shared::memory::{device::{Allocation, Device, Event, Stream}, BmsOwner, Tag};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::CuteafdDeviceBuffer;
use cuteafd_loader::serving_capacity::step5::{summary_prefix_bytes, ByteSpan, RegionState, Step5BmsRank, Step5CacheLayout,
    PAGE_ROWS, PROXY_DIM, REGION_ROWS, SUMMARY_PAGE_BYTES};
use std::{cell::{Cell, RefCell}, rc::{Rc, Weak}};

pub(super) use cuteafd_loader::plan::families::step5::admission::Reservation;

/// Maintenance owns its stream; transactions use registered lane streams.
/// Boundary operations join every live lane before copying shared state, on
/// the device ([`Self::ordered`]): the maintenance stream waits for each lane's
/// queued work, copies, and every lane waits for the copies. No lane stream is
/// synchronized on the host; [`Self::drain`] is that fence plus a host wait on
/// the maintenance stream alone (the argument in `shared::prefix::copy_stream`).
pub(super) struct CacheRank<'a> {
    pub stream: Stream<'a>,
    lane_streams: RefCell<Vec<Weak<Stream<'a>>>>,
    /// Join events: one per registered lane (grown on registration), and the
    /// copies' completion.
    produced: RefCell<Vec<Event<'a>>>,
    landed: RefCell<Event<'a>>,
    active: Allocation<'a>,
    marks: Option<Rc<Allocation<'a>>>,
    pages: Option<Rc<Allocation<'a>>>,
    page_count: u64,
    layout: Step5CacheLayout,
    rank: usize,
    sequences: u64,
    slots: u64,
    marks_at: Vec<Option<u64>>,
    pending_bank: Vec<Cell<bool>>,
    predictor_evidence: Vec<Vec<Cell<u64>>>,
    pub(super) poisoned: Cell<bool>,
    pub(super) busy: Vec<Cell<bool>>,
    reservation: Reservation,
    /// BMS CSA pages: this rank's open-page storage (RFC #402 C4).
    bms: Option<BmsStorage<'a>>,
}

/// The admitted bytes of the open pages, seal list and launch rows, in that order, each taken
/// from the [`Step5BmsRank::owners`] component of its own name, never by position alone.
fn bms_bytes(owners: [cuteafd_core::memory_policy::ReserveComponent; 3]) -> Result<[usize; 3]> {
    let mut bytes = [0; 3];
    for ((component, owner), out) in owners.iter().zip([BmsOwner::OpenPages, BmsOwner::SealList, BmsOwner::LaunchRows])
        .zip(&mut bytes) {
        ensure!(component.name == owner.name(), "Step-5 BMS {} sized from the {} component", owner.name(), component.name);
        *out = usize::try_from(component.bytes)?;
    }
    Ok(bytes)
}

/// One rank's BMS open-page storage, each allocation its admitted named owner
/// ([`Step5BmsRank::owners`]): the open-page staging `[sequence][CSA layer][64][C]`, the seal
/// list and the launch rows.
pub(super) struct BmsStorage<'a> {
    pub plan: Step5BmsRank,
    pub staging: Allocation<'a>,
    pub seal_list: Allocation<'a>,
    pub launch_rows: Allocation<'a>,
}

impl BmsStorage<'_> {
    /// The staging of `sequence`'s open page in the rank's CSA layer `at`.
    pub fn staging_layer(&self, sequence: usize, at: usize) -> Result<CuteafdDeviceBuffer> {
        let offset = self.plan.staging.offset(sequence, at).context("Step-5 BMS staging slot or layer")?;
        view(self.staging.buffer, ByteSpan { offset: offset as u64, bytes: self.plan.staging.layer_bytes()? as u64 })
    }

    /// Every CSA layer's staging of `sequence`: the open-page segment a mark carries.
    pub fn staging_slot(&self, sequence: usize) -> Result<CuteafdDeviceBuffer> {
        let offset = self.plan.staging.offset(sequence, 0).context("Step-5 BMS staging slot")?;
        view(self.staging.buffer, ByteSpan { offset: offset as u64, bytes: self.plan.staging.slot_bytes()? as u64 })
    }
}

fn view(buffer: CuteafdDeviceBuffer, span: ByteSpan) -> Result<CuteafdDeviceBuffer> {
    let offset = usize::try_from(span.offset)?;
    let bytes = usize::try_from(span.bytes)?;
    ensure!(offset.checked_add(bytes).is_some_and(|end| end <= buffer.bytes),
        "Step-5 cache view outside allocation");
    Ok(CuteafdDeviceBuffer { ptr: buffer.ptr.cast::<u8>().wrapping_add(offset).cast(), bytes, ..buffer })
}

/// Byte ranges in logical dense order and their physical page backing. Neither
/// range includes an unfinished region. Adjacent physical pages coalesce.
fn summary_copy_spans(pages: &[u32], page_count: u64, start: u64, end: u64)
    -> Result<Vec<(ByteSpan, ByteSpan)>> {
    ensure!(start <= end, "Step-5 reversed summary range");
    let mut runs = Vec::new();
    let per_page = PAGE_ROWS / REGION_ROWS;
    let mut at = start;
    while at < end {
        let page = u64::from(*pages.get((at / per_page) as usize).context("Step-5 summary page missing")?);
        ensure!(page < page_count, "Step-5 summary page outside pool");
        let mut count = (per_page - at % per_page).min(end - at);
        // Coalesce consecutive physical pages; the common restore path is a
        // contiguous run, not one launch per region page.
        while at + count < end && (at + count) % per_page == 0 {
            let next = (at + count) / per_page;
            let expected = page + (next - at / per_page);
            if expected >= page_count || pages.get(next as usize).map(|&p| u64::from(p)) != Some(expected) {
                break;
            }
            count += per_page.min(end - at - count);
        }
        let bytes = count * PROXY_DIM;
        runs.push((ByteSpan { offset: at * PROXY_DIM, bytes },
            ByteSpan { offset: page * SUMMARY_PAGE_BYTES + at % per_page * PROXY_DIM, bytes }));
        at += count;
    }
    Ok(runs)
}

impl<'a> CacheRank<'a> {
    pub fn new(device: Device<'a>, layout: Step5CacheLayout, rank: usize,
        sequences: u64, slots: u64, pages: u64, available: usize) -> Result<Self> {
        let reservation = Reservation::new(&layout, rank, sequences, slots, pages, available)?;
        let marks_at = vec![None; usize::try_from(slots)?];
        let stream = Stream::new(device)?;
        // Allocate all storage before enqueueing initialization: failed allocation
        // cannot release an earlier plane still being initialized asynchronously.
        let active = Allocation::new(device, reservation.active, Tag::kv("step5/kv-active"))?;
        let marks = if reservation.marks > 0 {
            Some(Rc::new(Allocation::new(device, reservation.marks, Tag::prefix("step5/prefix-marks"))?))
        } else { None };
        let page_count = pages;
        let pages = if reservation.pages > 0 {
            Some(Rc::new(Allocation::new(device, reservation.pages, Tag::kv("step5/kv-pages"))?))
        } else { None };
        let predictor_evidence = (0..sequences).map(|_|
            (0..layout.ranks[rank].mtp_lengths.len()).map(|_| Cell::new(0)).collect()).collect();
        let landed = RefCell::new(Event::new(device)?);
        let owner = Self { stream, lane_streams: RefCell::new(Vec::new()), produced: RefCell::new(Vec::new()), landed,
            active, marks, pages, page_count, layout, rank, sequences, slots,
            marks_at, pending_bank: vec![Cell::new(false); usize::try_from(sequences)?], predictor_evidence,
            poisoned: Cell::new(false), busy: vec![Cell::new(false); usize::try_from(sequences)?], reservation, bms: None };
        let mut guard = owner.stream.cancellation_guard("Step-5 cache initialization");
        device.run(|| {
            // SAFETY: the active allocation is live through completion on the owned stream.
            unsafe { device.library.cuda_zero_bytes_async(owner.active.buffer,
                owner.active.buffer.bytes, owner.stream.raw) }
        })?;
        owner.stream.drain()?;
        guard.complete = true;
        drop(guard);
        Ok(owner)
    }

    /// Allocate the BMS open-page storage of [`Step5CacheLayout::bms_rank`] (`None`: not BMS
    /// on this rank). The staging starts zeroed, so a mark's open-page segment is deterministic.
    pub fn with_bms(mut self, plan: Option<Step5BmsRank>) -> Result<Self> {
        ensure!(plan.is_some() == self.layout.ranks[self.rank].open_page.is_some(),
            "Step-5 BMS storage differs from the CSA page format");
        let Some(plan) = plan else { return Ok(self) };
        ensure!(plan.staging.slots as u64 == self.sequences
            && plan.staging.layers == self.layout.ranks[self.rank].regions.len(),
            "Step-5 BMS staging differs from the admitted sequences or CSA layers");
        let [staging, list, rows] = bms_bytes(plan.owners()?)?;
        let device = self.stream.device;
        let storage = BmsStorage { plan,
            staging: Allocation::bms(device, BmsOwner::OpenPages, staging, Tag::kv("step5/kv-bms-open-pages"))?,
            seal_list: Allocation::bms(device, BmsOwner::SealList, list, Tag::kv("step5/kv-bms-seal-list"))?,
            launch_rows: Allocation::bms(device, BmsOwner::LaunchRows, rows, Tag::kv("step5/kv-bms-launch-rows"))? };
        let mut guard = self.stream.cancellation_guard("Step-5 BMS staging initialization");
        device.run(|| {
            // SAFETY: the staging allocation is live through completion on the owned stream.
            unsafe { device.library.cuda_zero_bytes_async(storage.staging.buffer, storage.staging.buffer.bytes, self.stream.raw) }
        })?;
        self.stream.drain()?;
        guard.complete = true;
        drop(guard);
        self.bms = Some(storage);
        Ok(self)
    }

    pub(super) fn bms(&self) -> Option<&BmsStorage<'a>> { self.bms.as_ref() }

    pub fn register_lane(&self, stream: &Rc<Stream<'a>>) -> Result<()> {
        ensure!(stream.device.id == self.stream.device.id
            && std::ptr::eq(stream.device.library, self.stream.device.library),
            "Step-5 cache lane stream device mismatch");
        let mut streams = self.lane_streams.borrow_mut();
        streams.retain(|stream| stream.strong_count() > 0);
        // Sequential target/predictor owners share one stream; retain it once.
        let stream = Rc::downgrade(stream);
        if streams.iter().all(|other| !other.ptr_eq(&stream)) {
            streams.push(stream);
        }
        let mut produced = self.produced.borrow_mut();
        while produced.len() < streams.len() { produced.push(Event::new(self.stream.device)?); }
        Ok(())
    }

    /// Runs `copies` on the maintenance stream between two device fences: it
    /// first waits for every live lane's queued work, and every live lane then
    /// waits for whatever `copies` queued (even after a partial failure).
    fn ordered<T>(&self, copies: impl FnOnce() -> Result<T>) -> Result<T> {
        let lanes: Vec<_> = self.lane_streams.borrow().iter().filter_map(Weak::upgrade).collect();
        let mut produced = self.produced.borrow_mut();
        ensure!(produced.len() >= lanes.len(), "Step-5 cache lane without a join event");
        let device = self.stream.device;
        for (event, lane) in produced.iter_mut().zip(&lanes) {
            event.record(lane)?;
            // SAFETY: the maintenance stream and the event are owned here and live.
            device.run(|| unsafe { device.library.cuda_stream_wait_event(self.stream.raw, event.raw) })?;
        }
        let result = copies();
        let mut landed = self.landed.borrow_mut();
        landed.record(&self.stream)?;
        for lane in &lanes {
            // SAFETY: the lane stream is retained above; the event is owned here.
            device.run(|| unsafe { device.library.cuda_stream_wait_event(lane.raw, landed.raw) })?;
        }
        result
    }

    /// Order subsequent lane work after all current cache producers without
    /// waiting on the host. Call once before a retained predictor chain.
    pub(super) fn fence(&self) -> Result<()> {
        self.ordered(|| Ok(()))
    }

    /// Every lane's and the maintenance stream's queued work has completed
    /// when this returns: a device fence, then a host wait on the maintenance
    /// stream only.
    pub fn drain(&self) -> Result<()> {
        self.ordered(|| Ok(()))?;
        self.stream.drain()
    }

    pub(super) fn validate_reset(&self, sequence: u64) -> Result<()> {
        self.check_idle(sequence)
    }

    /// Old KV and summaries remain masked by the zero frontier. Only canonical
    /// lengths and both pending banks must be initialized before slot reuse.
    pub(super) fn reset_sequence(&self, sequence: u64) -> Result<()> {
        self.validate_reset(sequence)?;
        self.drain()?;
        let state = &self.layout.ranks[self.rank];
        let spans = [state.length, state.next_length].into_iter()
            .chain(state.mtp_lengths.iter().copied())
            .chain(state.regions.iter().flat_map(|region| [region.pending_key,
                region.pending_z, region.next_key, region.next_z]));
        let mut guard = self.stream.cancellation_guard("Step-5 cold sequence reset");
        for span in spans {
            let target = self.request_component(span, sequence)?;
            self.stream.device.run(|| {
                // SAFETY: an idle private sequence owns these nonpaged banks;
                // the guard drains errors before any state can be reused.
                unsafe { self.stream.device.library.cuda_zero_bytes_async(
                    target, target.bytes, self.stream.raw) }
            })?;
        }
        self.stream.drain()?;
        self.pending_bank[sequence as usize].set(false);
        for stage in &self.predictor_evidence[sequence as usize] { stage.set(0); }
        guard.complete = true;
        Ok(())
    }

    pub fn bytes(&self) -> usize { self.reservation.total }
    pub fn identity(&self) -> usize { self.active.buffer.ptr as usize }
    pub fn page_pool(&self) -> CuteafdDeviceBuffer {
        self.pages.as_ref().map_or(CuteafdDeviceBuffer {
            ptr: std::ptr::null_mut(), bytes: 0, ..self.active.buffer
        }, |pages| pages.buffer)
    }
    /// Complete registered snapshot inventory, not just one slot or page view.
    pub(super) fn snapshot_owners(&self) -> Vec<Rc<Allocation<'a>>> {
        self.marks.iter().chain(self.pages.iter()).cloned().collect()
    }
    pub fn layout(&self) -> &Step5CacheLayout { &self.layout }
    pub fn rank(&self) -> usize { self.rank }
    pub fn sequences(&self) -> u64 { self.sequences }
    pub fn slots(&self) -> u64 { self.slots }
    pub fn page_count(&self) -> u64 { self.page_count }

    /// Native selected-GQA planes: [physical_page,64,local_kv_heads,192].
    pub fn csa_planes(&self, layer: usize) -> Result<(CuteafdDeviceBuffer, CuteafdDeviceBuffer)> {
        let at = self.layout.ranks[self.rank].regions.iter().position(|r| r.layer == layer)
            .context("Step-5 layer is not CSA")?;
        let regions = &self.layout.ranks[self.rank].regions;
        let key_bytes = regions[at].key_page_bytes.checked_mul(self.page_count)
            .context("Step-5 CSA key plane overflow")?;
        let value_bytes = regions[at].value_page_bytes.checked_mul(self.page_count)
            .context("Step-5 CSA value plane overflow")?;
        let offset = regions[..at].iter().try_fold(0u64, |sum, r|
            sum.checked_add(r.persistent_page_bytes().checked_mul(self.page_count)?))
            .context("Step-5 CSA plane offset overflow")?;
        let pool = self.pages.as_ref().context("Step-5 rank has no CSA storage")?.buffer;
        Ok((view(pool, ByteSpan { offset, bytes: key_bytes })?,
            view(pool, ByteSpan { offset: offset.checked_add(key_bytes).context("Step-5 V plane overflow")?, bytes: value_bytes })?))
    }

    /// Each complete region is immutable once its eight token rows commit.
    /// Its persistent backing follows the same page id and COW as CSA K/V.
    pub(super) fn summary_plane(&self, layer: usize) -> Result<Option<CuteafdDeviceBuffer>> {
        let regions = &self.layout.ranks[self.rank].regions;
        let region = regions.iter().find(|r| r.layer == layer).context("Step-5 layer is not CSA")?;
        if region.summaries.is_none() { return Ok(None); }
        let (_, value) = self.csa_planes(layer)?;
        let pool = self.page_pool();
        let offset = (value.ptr as usize).checked_sub(pool.ptr as usize)
            .and_then(|at| at.checked_add(value.bytes)).context("Step-5 summary plane offset")?;
        Ok(Some(view(pool, ByteSpan { offset: offset as u64,
            bytes: SUMMARY_PAGE_BYTES.checked_mul(self.page_count).context("Step-5 summary plane extent")? })?))
    }

    /// Copy whole-region runs between dense kernel state and page-indexed retention.
    /// The caller orders this on the producing stream, or on the maintenance fence.
    pub(super) fn summary_runs(&self, layer: usize, sequence: u64, pages: &[u32],
        start: u64, end: u64) -> Result<Vec<(CuteafdDeviceBuffer, CuteafdDeviceBuffer)>> {
        let region = self.layout.ranks[self.rank].regions.iter().find(|r| r.layer == layer)
            .context("Step-5 layer is not CSA")?;
        let Some(span) = region.summaries else { return Ok(Vec::new()); };
        ensure!(start <= end && end <= self.layout.context.div_ceil(REGION_ROWS), "Step-5 summary extent");
        let dense = self.request_component(span, sequence)?;
        let pool = self.summary_plane(layer)?.context("Step-5 summary pool missing")?;
        summary_copy_spans(pages, self.page_count, start, end)?.into_iter()
            .map(|(dense_span, page_span)| Ok((view(dense, dense_span)?, view(pool, page_span)?)))
            .collect()
    }

    pub(super) fn restore_summaries(&self, sequence: u64, pages: &[u32], frontier: u64) -> Result<()> {
        self.check_idle(sequence)?;
        let mut guard = self.stream.cancellation_guard("Step-5 summary restore");
        self.ordered(|| {
            for region in &self.layout.ranks[self.rank].regions {
                for (dense, page) in self.summary_runs(region.layer, sequence, pages, 0, frontier / REGION_ROWS)? {
                    self.copy(dense, page)?;
                }
            }
            Ok(())
        })?;
        guard.complete = true;
        Ok(())
    }

    /// Page ranges and the number of bytes of each range visible at `rows`: per CSA plane its
    /// first `rows` records, plus a BMS plane's header region when the rows end inside the page
    /// (a tail copy carries the open page's zero headers; RFC #402 C4); then the summaries.
    pub(super) fn page_parts(&self, page: u32, rows: u64) -> Result<Vec<(CuteafdDeviceBuffer, usize)>> {
        ensure!(rows <= PAGE_ROWS, "Step-5 CSA page row extent");
        let mut result = Vec::new();
        let records = self.layout.ranks[self.rank].regions.iter()
            .flat_map(|region| [region.key_record_bytes, region.value_record_bytes]);
        for (plane, record) in self.page_views(page)?.into_iter().zip(records) {
            let page_bytes = plane.bytes as u64;
            if rows == PAGE_ROWS {
                result.push((plane, plane.bytes));
                continue;
            }
            result.push((plane, usize::try_from(rows * record)?));
            let header = RegionState::plane_tail_bytes(page_bytes, record, 0);
            if header > 0 {
                let part = view(plane, ByteSpan { offset: page_bytes - header, bytes: header })?;
                result.push((part, part.bytes));
            }
        }
        for region in &self.layout.ranks[self.rank].regions {
            if let Some(plane) = self.summary_plane(region.layer)? {
                let part = view(plane, ByteSpan { offset: u64::from(page) * SUMMARY_PAGE_BYTES, bytes: SUMMARY_PAGE_BYTES })?;
                result.push((part, summary_prefix_bytes(rows) as usize));
            }
        }
        Ok(result)
    }

    /// K/V planes only, for the native attention ABI and diagnostic callers.
    pub fn page_views(&self, page: u32) -> Result<Vec<CuteafdDeviceBuffer>> {
        ensure!(u64::from(page) < self.page_count(), "Step-5 CSA page outside pool");
        let mut result = Vec::new();
        for region in &self.layout.ranks[self.rank].regions {
            let (key, value) = self.csa_planes(region.layer)?;
            for plane in [key, value] {
                let bytes = plane.bytes as u64 / self.page_count();
                result.push(view(plane, ByteSpan { offset: u64::from(page) * bytes, bytes })?);
            }
        }
        Ok(result)
    }

    pub fn mark_view(&self, slot: u32) -> Result<CuteafdDeviceBuffer> {
        ensure!(u64::from(slot) < self.slots, "Step-5 mark outside arena");
        let bytes = self.layout.ranks[self.rank].mark_bytes;
        view(self.marks.as_ref().context("Step-5 prefix retention is disabled")?.buffer,
            ByteSpan { offset: u64::from(slot).checked_mul(bytes).context("Step-5 mark offset overflow")?, bytes })
    }

    pub fn copy_page_rows(&self, from: u32, to: u32, rows: usize) -> Result<()> {
        ensure!(rows <= cuteafd_loader::serving_capacity::step5::PAGE_ROWS as usize,
            "Step-5 CSA tail longer than a page");
        ensure!(from != to, "Step-5 CSA COW requires distinct pages");
        let source = self.page_parts(from, rows as u64)?;
        let target = self.page_parts(to, rows as u64)?;
        let mut guard = self.stream.cancellation_guard("Step-5 CSA tail copy");
        self.ordered(|| {
            for ((source, bytes), (target, _)) in source.into_iter().zip(target) {
                if bytes > 0 {
                    self.copy(view(target, ByteSpan { offset: 0, bytes: bytes as u64 })?,
                        view(source, ByteSpan { offset: 0, bytes: bytes as u64 })?)?;
                }
            }
            Ok(())
        })?;
        // The shared prefix cache drains before it hands either page to anyone else.
        guard.complete = true;
        Ok(())
    }

    /// Full contiguous request plane for one declared component; summaries use
    /// full admitted capacity even when a snapshot retains fewer complete rows.
    pub fn component(&self, span: ByteSpan) -> Result<CuteafdDeviceBuffer> {
        let state = &self.layout.ranks[self.rank];
        let declared = span == state.length || span == state.next_length || state.mtp_hidden == Some(span)
            || state.mtp_lengths.contains(&span) || state.mtp_stage_hidden.contains(&span)
            || state.sliding.iter().any(|s| s.key == span || s.value == span)
            || state.regions.iter().any(|r| r.pending_key == span || r.pending_z == span || r.next_key == span || r.next_z == span || r.summaries == Some(span));
        ensure!(declared, "Step-5 component is not part of this rank's cache layout");
        view(self.active.buffer, ByteSpan {
            offset: span.offset.checked_mul(self.sequences).context("Step-5 component offset overflow")?,
            bytes: span.bytes.checked_mul(self.sequences).context("Step-5 component size overflow")?,
        })
    }

    pub fn request_component(&self, span: ByteSpan, sequence: u64) -> Result<CuteafdDeviceBuffer> {
        ensure!(sequence < self.sequences, "Step-5 sequence outside cache");
        view(self.component(span)?, ByteSpan { offset: sequence * span.bytes, bytes: span.bytes })
    }

    pub fn pending(&self, layer: usize, sequence: u64, next: bool)
        -> Result<(CuteafdDeviceBuffer, CuteafdDeviceBuffer)> {
        ensure!(sequence < self.sequences, "Step-5 sequence outside cache");
        let region = self.layout.ranks[self.rank].regions.iter().find(|r| r.layer == layer)
            .context("Step-5 layer is not CSA")?;
        let bank = self.pending_bank[sequence as usize].get() ^ next;
        let (key, z) = if bank { (region.next_key, region.next_z) }
            else { (region.pending_key, region.pending_z) };
        Ok((self.request_component(key, sequence)?, self.request_component(z, sequence)?))
    }

    pub fn length(&self, sequence: u64, next: bool) -> Result<CuteafdDeviceBuffer> {
        ensure!(sequence < self.sequences, "Step-5 sequence outside cache");
        let state = &self.layout.ranks[self.rank];
        let bank = self.pending_bank[sequence as usize].get() ^ next;
        self.request_component(if bank { state.next_length } else { state.length }, sequence)
    }

    /// Submission evidence only; the authoritative length remains in device state.
    /// Restore refreshes this evidence once at the prefix boundary, never per step.
    pub(super) fn predictor_frontier(&self, sequence: u64, stage: usize) -> Result<u64> {
        self.validate_reset(sequence)?;
        Ok(self.predictor_evidence[sequence as usize].get(stage)
            .context("Step-5 predictor stage evidence missing")?.get())
    }

    pub(super) fn record_predictor_frontier(&self, sequence: u64, stage: usize, end: u64) -> Result<()> {
        self.predictor_evidence.get(sequence as usize).and_then(|stages| stages.get(stage))
            .context("Step-5 predictor publication evidence missing")?.set(end);
        Ok(())
    }

    fn predictor_frontiers(&self, sequence: u64, slot: Option<u64>) -> Result<Vec<u64>> {
        let mark = slot.map(|slot| self.mark_view(u32::try_from(slot)?)).transpose()?;
        self.layout.ranks[self.rank].mtp_lengths.iter().map(|&span| {
            ensure!(span.bytes == 8, "Step-5 predictor frontier width");
            let source = if let Some(mark) = mark { view(mark, self.layout.ranks[self.rank].mark_component(span)?)? }
                else { self.request_component(span, sequence)? };
            let mut encoded = [0; 8];
            self.stream.copy_d2h(&mut encoded, source)?;
            Ok(u64::from_le_bytes(encoded))
        }).collect()
    }

    fn snapshot_copies(&self, sequence: u64, slot: u64, frontier: u64, stages: &[u64])
        -> Result<Vec<cuteafd_loader::serving_capacity::step5::SnapshotCopy>> {
        let mut copies = self.layout.snapshot_copies(self.rank, frontier, stages, self.sequences,
            sequence, self.slots, slot)?;
        if self.pending_bank[sequence as usize].get() {
            let state = &self.layout.ranks[self.rank];
            let pairs = std::iter::once((state.length, state.next_length)).chain(state.regions.iter()
                .flat_map(|r| [(r.pending_key, r.next_key), (r.pending_z, r.next_z)]));
            for (canonical, selected) in pairs {
                let at = canonical.offset * self.sequences + sequence * canonical.bytes;
                if let Some(copy) = copies.iter_mut().find(|c| c.active.offset == at) {
                    copy.active.offset = selected.offset * self.sequences + sequence * selected.bytes;
                }
            }
        }
        Ok(copies)
    }

    /// Called only after all ranks have drained, with exclusive step ownership.
    pub fn publish_bank(&self, sequence: u64) {
        let bank = &self.pending_bank[sequence as usize];
        bank.set(!bank.get());
    }

    /// CSA page references/COW are handled by the shared prefix pool separately.
    /// This captures every nonpaged byte at the exact committed frontier only.
    pub fn capture(&mut self, sequence: u64, slot: u64, frontier: u64) -> Result<()> {
        self.check_idle(sequence)?;
        self.drain()?;
        let stages = self.predictor_frontiers(sequence, None)?;
        let copies = self.snapshot_copies(sequence, slot, frontier, &stages)?;
        let marks = self.marks.as_ref().context("Step-5 prefix retention is disabled")?.buffer;
        self.marks_at[usize::try_from(slot)?] = None;
        let mut guard = self.stream.cancellation_guard("Step-5 cache capture");
        let mark = self.mark_view(u32::try_from(slot)?)?;
        self.ordered(|| {
            self.stream.device.run(|| {
                // SAFETY: this owned slot is unpublished until the cache drains.
                // Deterministic padding and unused short-window rows in this compact mark.
                unsafe { self.stream.device.library.cuda_zero_bytes_async(mark, mark.bytes, self.stream.raw) }
            })?;
            for copy in copies {
                let source = view(self.active.buffer, copy.active)?;
                let target = view(marks, copy.mark)?;
                self.copy(target, source)?;
            }
            // BMS: the open page's staged rows, zero past `frontier % 64` in every layer, so one
            // prefix always yields the same mark bytes (RFC #402 C6, N1).
            if let Some((segment, staged, marked)) = self.open_page_segment(sequence, slot)? {
                self.copy(marked, staged)?;
                for stale in segment.stale(usize::try_from(frontier)?) {
                    let part = view(marked, ByteSpan { offset: stale.start as u64, bytes: stale.len() as u64 })?;
                    self.stream.device.run(|| {
                        // SAFETY: a checked view of this owned, still unpublished mark slot.
                        unsafe { self.stream.device.library.cuda_zero_bytes_async(part, part.bytes, self.stream.raw) }
                    })?;
                }
            }
            Ok(())
        })?;
        guard.complete = true;
        self.marks_at[usize::try_from(slot)?] = Some(frontier);
        Ok(())
    }

    /// A BMS mark's open-page segment and the request's staging slot it mirrors:
    /// `(segment, staging, mark segment)`; `None` without BMS pages on this rank.
    fn open_page_segment(&self, sequence: u64, slot: u64)
        -> Result<Option<(cuteafd_core::BmsMarkSegment, CuteafdDeviceBuffer, CuteafdDeviceBuffer)>> {
        let (Some((offset, segment)), Some(bms)) = (self.layout.ranks[self.rank].open_page, self.bms.as_ref())
            else { return Ok(None) };
        let bytes = segment.checked_bytes().context("Step-5 BMS mark segment bytes")? as u64;
        let staged = bms.staging_slot(usize::try_from(sequence)?)?;
        ensure!(staged.bytes as u64 == bytes, "Step-5 BMS staging slot differs from the mark segment");
        let marked = view(self.mark_view(u32::try_from(slot)?)?, ByteSpan { offset, bytes })?;
        Ok(Some((segment, staged, marked)))
    }

    pub fn restore(&mut self, sequence: u64, slot: u64, frontier: u64) -> Result<()> {
        self.check_idle(sequence)?;
        self.drain()?;
        let stages = self.predictor_frontiers(sequence, Some(slot))?;
        let copies = self.snapshot_copies(sequence, slot, frontier, &stages)?;
        ensure!(self.marks_at[usize::try_from(slot)?] == Some(frontier),
            "Step-5 mark is absent or belongs to a different frontier");
        self.restore_copies(sequence, slot, copies)?;
        for (stage, end) in stages.into_iter().enumerate() {
            self.record_predictor_frontier(sequence, stage, end)?;
        }
        Ok(())
    }

    /// Validate canonical bytes, not arena-local capture bookkeeping, before
    /// any rank installs a host-promoted snapshot into active state.
    pub fn validate_retained(&self, sequence: u64, slot: u64, frontier: u64) -> Result<()> {
        self.check_idle(sequence)?;
        self.drain()?;
        let stages = self.predictor_frontiers(sequence, Some(slot))?;
        self.snapshot_copies(sequence, slot, frontier, &stages)?;
        let mark = self.mark_view(u32::try_from(slot)?)?;
        let state = &self.layout.ranks[self.rank];
        let length = state.mark_component(state.length)?;
        ensure!(length.bytes == 8, "Step-5 canonical mark length width");
        let source = view(mark, length)?;
        let mut encoded = [0; 8];
        self.stream.copy_d2h(&mut encoded, source)?;
        validate_mark_length(encoded, frontier)
    }

    pub(super) fn validate_predictor_metadata(&self, sequence: u64, slot: u64, expected: &[u64]) -> Result<()> {
        self.check_idle(sequence)?;
        self.drain()?;
        ensure!(self.predictor_frontiers(sequence, Some(slot))? == expected,
            "Step-5 retained predictor metadata differs from canonical mark counters");
        Ok(())
    }

    /// Caller validates every rank with validate_retained before installing any
    /// rank. The shared family retains the arena slot across both phases.
    pub fn restore_retained(&self, sequence: u64, slot: u64, frontier: u64) -> Result<()> {
        self.check_idle(sequence)?;
        self.drain()?;
        let stages = self.predictor_frontiers(sequence, Some(slot))?;
        let copies = self.snapshot_copies(sequence, slot, frontier, &stages)?;
        self.restore_copies(sequence, slot, copies)?;
        for (stage, end) in stages.into_iter().enumerate() {
            self.record_predictor_frontier(sequence, stage, end)?;
        }
        Ok(())
    }

    fn check_idle(&self, sequence: u64) -> Result<()> {
        ensure!(!self.poisoned.get() && sequence < self.sequences
            && !self.busy[sequence as usize].get(), "Step-5 cache sequence unavailable");
        Ok(())
    }

    fn restore_copies(&self, sequence: u64, slot: u64,
        copies: Vec<cuteafd_loader::serving_capacity::step5::SnapshotCopy>) -> Result<()> {
        let marks = self.marks.as_ref().context("Step-5 prefix retention is disabled")?.buffer;
        let open_page = self.open_page_segment(sequence, slot)?;
        let mut guard = self.stream.cancellation_guard("Step-5 cache restore");
        // Every lane's next work on the restored state waits for these copies.
        self.ordered(|| {
            for copy in copies {
                let source = view(marks, copy.mark)?;
                let target = view(self.active.buffer, copy.active)?;
                self.copy(target, source)?;
            }
            if let Some((_, staged, marked)) = open_page { self.copy(staged, marked)?; }
            Ok(())
        })?;
        guard.complete = true;
        Ok(())
    }

    fn copy(&self, target: CuteafdDeviceBuffer, source: CuteafdDeviceBuffer) -> Result<()> {
        self.stream.device.run(|| {
            // SAFETY: both checked views belong to this owner on the stream's device;
            // the lane fences order them, and the cancellation guards and the cache's
            // drain retire them before any storage is reused or freed.
            unsafe { self.stream.device.library.copy_d2d_async(target, source, source.bytes, self.stream.raw) }
        })
    }
}

fn validate_mark_length(encoded: [u8; 8], frontier: u64) -> Result<()> {
    ensure!(u64::from_le_bytes(encoded) == frontier,
        "Step-5 canonical mark length differs from retained frontier");
    Ok(())
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    pub(super) fn layout() -> Step5CacheLayout { layout_at(65) }

    pub(in crate::families::step5) fn layout_at(context: u64) -> Step5CacheLayout {
        layout_for(context, 1, 3, 64)
    }

    pub(in crate::families::step5) fn layout_for(context: u64, ranks: usize, mtp: usize, step: u64) -> Step5CacheLayout {
        layout_with_format(context, ranks, mtp, step, cuteafd_core::GqaPlaneKvLayout::Bf16)
    }

    pub(in crate::families::step5) fn layout_with_format(context: u64, ranks: usize, mtp: usize, step: u64,
        kv_format: cuteafd_core::GqaPlaneKvLayout) -> Step5CacheLayout {
        Step5CacheLayout::new(&config(), ranks, context, mtp, step, step, kv_format).unwrap()
    }

    /// The Step-5 geometry: 92 layers, every fourth a CSA layer, three MTP stages.
    pub(in crate::families::step5) fn config() -> cuteafd_loader::plan::families::step5::Config {
        cuteafd_loader::plan::families::step5::Config {
            norm_eps: 1e-5, hidden: 4096, vocab: 128896, layers: 92, mtp: 3,
            dense: 13824, experts: 352, intermediate: 1536, shared: 1536, topk: 8,
            heads: 64, groups: 4, dim: 192, window: 512, max_context: 1 << 20,
            full: (0..95).map(|l| l < 92 && l % 4 == 3).collect(),
            moe: Vec::new(), theta: Vec::new(), rotary: Vec::new(),
            rope_scaling: None, scale_full: false, scale_sliding: false,
            activation: Vec::new(), shared_activation: Vec::new(),
        }
    }

    /// Each BMS buffer is sized from its own admitted component for i4m and i8:i4m; components
    /// in another order or under other names are refused rather than paired by position.
    #[test]
    fn bms_buffers_take_the_bytes_of_their_own_named_components() {
        use cuteafd_core::{memory_policy::ReserveComponent, GqaPlaneServingLayout};
        for full in [GqaPlaneServingLayout::I4m, GqaPlaneServingLayout::I8I4m] {
            let layout = Step5CacheLayout::with_formats(&config(), 1, 4096, 0, 64, 64, full, GqaPlaneServingLayout::Fp8)
                .unwrap();
            let plan = layout.bms_rank(0, 4, 16, 64, 64).unwrap().unwrap();
            let owners = plan.owners().unwrap();
            assert_eq!(bms_bytes(owners.clone()).unwrap(), owners.clone().map(|owner| owner.bytes as usize), "{full:?}");
            assert_eq!(owners.clone().map(|owner| owner.name), [cuteafd_core::KV_BMS_STAGING_OWNER,
                cuteafd_core::KV_BMS_SEAL_LIST_OWNER, cuteafd_core::KV_BMS_LAUNCH_ROWS_OWNER].map(String::from));
            let [staging, list, rows] = owners;
            assert!(bms_bytes([staging.clone(), rows.clone(), list.clone()]).is_err(), "{full:?}: swapped");
            let renamed = ReserveComponent { name: "kv bms marks".into(), bytes: list.bytes };
            assert!(bms_bytes([staging, renamed, rows]).is_err(), "{full:?}: renamed");
        }
    }

    #[test]
    #[ignore = "requires CUTEAFD_NATIVE_LIB and CUDA"]
    fn native_cold_slot_reset_clears_both_banks_without_touching_other_slots() -> Result<()> {
        use cuteafd_core::GqaPlaneKvLayout;
        // SAFETY: the selected library implements the native CUDA ABI.
        let library = unsafe { cuteafd_ffi::NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
        let device = crate::shared::memory::device::cache_test_device(&library)?;
        for (kv_format, depth) in [GqaPlaneKvLayout::Bf16, GqaPlaneKvLayout::Fp8].into_iter()
            .flat_map(|format| (0..=3).map(move |depth| (format, depth))) {
        let layout = layout_with_format(65, 1, depth, 64, kv_format);
        let cache = CacheRank::new(device, layout.clone(), 0, 2, 1, 2, usize::MAX)?;
        let initial = vec![0xa5; cache.active.buffer.bytes];
        device.run(|| library.copy_h2d(cache.active.buffer, &initial))?;
        cache.publish_bank(1);
        cache.reset_sequence(1)?;
        let mut actual = vec![0; initial.len()];
        device.run(|| library.copy_d2h_quiescent(&mut actual, cache.active.buffer))?;
        let mut expected = initial;
        let state = &layout.ranks[0];
        for span in [state.length, state.next_length].into_iter()
            .chain(state.mtp_lengths.iter().copied())
            .chain(state.regions.iter().flat_map(|region| [region.pending_key,
                region.pending_z, region.next_key, region.next_z])) {
            let offset = usize::try_from(span.offset * 2 + span.bytes)?;
            expected[offset..offset + usize::try_from(span.bytes)?].fill(0);
        }
        assert_eq!(actual, expected);
        assert!(!cache.pending_bank[1].get());
        cache.busy[1].set(true);
        assert!(cache.reset_sequence(1).is_err());
        cache.busy[1].set(false);
        assert!(cache.reset_sequence(2).is_err());
        }
        Ok(())
    }

    #[test]
    fn paged_summary_restore_round_trips_only_complete_regions() -> Result<()> {
        // Include contiguous and fragmented physical pages, plus a nonzero tail
        // start, exercising the exact ranges used by staging and restoration.
        let source_pages = [4, 5, 1, 7];
        let restored_pages = [3, 0, 1, 6];
        let capacity = 8 * SUMMARY_PAGE_BYTES as usize;
        let width = PROXY_DIM as usize;
        let source: Vec<_> = (0usize..32 * width).map(|n| ((n * 37 + n / width * 11) % 251) as u8).collect();
        for frontier in [0, 1, 7, 8, 9, 63, 64, 65, 127, 128, 129, 255, 256] {
            let end = frontier / REGION_ROWS;
            let mut pool = vec![0xa5; capacity];
            let mut promoted = vec![0xa5; capacity];
            let mut restored = vec![0xa5; source.len()];
            let span = |s: ByteSpan| s.offset as usize..(s.offset + s.bytes) as usize;
            // Incremental append crosses both region and page boundaries.
            for region in 0..end {
                for (dense, page) in summary_copy_spans(&source_pages, 8, region, region + 1)? {
                    pool[span(page)].copy_from_slice(&source[span(dense)]);
                }
            }
            // Copy retained full pages and precisely the completed summary
            // prefix of the private partial page (the shared COW contract).
            for (logical, (&from, &to)) in source_pages.iter().zip(&restored_pages).enumerate() {
                let live = frontier.saturating_sub(logical as u64 * PAGE_ROWS).min(PAGE_ROWS);
                let bytes = summary_prefix_bytes(live) as usize;
                let from = from as usize * SUMMARY_PAGE_BYTES as usize;
                let to = to as usize * SUMMARY_PAGE_BYTES as usize;
                promoted[to..to + bytes].copy_from_slice(&pool[from..from + bytes]);
            }
            for (dense, page) in summary_copy_spans(&restored_pages, 8, 0, end)? {
                restored[span(dense)].copy_from_slice(&promoted[span(page)]);
            }
            let bytes = end as usize * width;
            assert_eq!(&restored[..bytes], &source[..bytes], "frontier {frontier}");
            assert!(restored[bytes..].iter().all(|&b| b == 0xa5));
        }
        assert!(summary_copy_spans(&source_pages, 8, 0, 33).is_err());
        assert!(summary_copy_spans(&[8], 8, 0, 1).is_err());
        Ok(())
    }

    #[test]
    fn shipping_mark_is_context_independent_and_summary_pages_scale() {
        use cuteafd_core::GqaPlaneKvLayout::Fp8;
        let short = layout_with_format(32 << 10, 1, 3, 2752, Fp8);
        let long = layout_with_format(1 << 20, 1, 3, 2752, Fp8);
        assert_eq!(short.ranks[0].mark_bytes, long.ranks[0].mark_bytes);
        assert_eq!(long.ranks[0].mark_bytes, 87_581_696);
        let summary_page: u64 = long.ranks[0].regions.iter().map(|r| r.summary_page_bytes()).sum();
        assert_eq!(summary_page * ((32 << 10) / PAGE_ROWS), 23 << 20);
        assert_eq!(summary_page * ((1 << 20) / PAGE_ROWS), 736 << 20);
        assert_eq!(long.geometry.ranks[0].persistent_unit_bytes, 2_355_200);
        let geometry = cuteafd_core::prefix::HostCacheGeometry { unit_rows: PAGE_ROWS,
            page_bytes: long.geometry.ranks[0].persistent_unit_bytes,
            mark_bytes: long.ranks[0].mark_bytes, draft_bytes: 0, draft_page_bytes: 0 };
        assert_eq!(geometry.conversations(32 << 30, 50_000, geometry.chunk_bytes()), 16);
    }

    #[test]
    fn canonical_mark_length_requires_exact_encoded_frontier() {
        for frontier in [0u64, 1, 63, 64, 65, 1 << 20, u64::MAX] {
            validate_mark_length(frontier.to_le_bytes(), frontier).unwrap();
            assert!(validate_mark_length(frontier.wrapping_add(1).to_le_bytes(), frontier).is_err());
            assert!(validate_mark_length(frontier.wrapping_sub(1).to_le_bytes(), frontier).is_err());
        }
    }

    #[test]
    fn cache_reservation_charges_all_storage_before_allocation() {
        let layout = layout();
        let state = layout.ranks[0].bytes as usize;
        let page = layout.geometry.ranks[0].persistent_unit_bytes as usize;
        let marks = layout.ranks[0].mark_bytes as usize;
        let expected = state * 3 + marks * 34 + page * 2;
        let r = Reservation::new(&layout, 0, 3, 34, 2, expected).unwrap();
        assert_eq!(r, Reservation { active: state * 3, marks: marks * 34, pages: page * 2, total: expected });
        assert!(Reservation::new(&layout, 0, 3, 34, 2, expected - 1).is_err());
        assert!(Reservation::new(&layout, 1, 3, 34, 2, usize::MAX).is_err());
        assert!(Reservation::new(&layout, 0, u64::MAX, 34, 2, usize::MAX).is_err());
        assert!(Reservation::new(&layout, 0, 3, u64::MAX, 2, usize::MAX).is_err());
        assert!(Reservation::new(&layout, 0, 3, 34, u64::MAX, usize::MAX).is_err());
        assert!(Reservation::new(&layout, 0, 0, 34, 2, usize::MAX).is_err());
        assert!(Reservation::new(&layout, 0, 3, 34, 0, usize::MAX).is_err());
        assert_eq!(Reservation::new(&layout, 0, 3, 0, 2, usize::MAX).unwrap().marks, 0);
    }

    #[test]
    fn peer_without_csa_reserves_no_physical_pages() {
        let mut layout = layout_for(1024, 2, 0, 64);
        layout.ranks[1].regions.clear();
        layout.geometry.ranks[1].persistent_unit_bytes = 0;
        let state = layout.ranks[1].bytes as usize;
        let reservation = Reservation::new(&layout, 1, 3, 2, 16, state * 3 + layout.ranks[1].mark_bytes as usize * 2).unwrap();
        assert_eq!(reservation.pages, 0);
        assert_eq!(reservation.total, state * 3 + layout.ranks[1].mark_bytes as usize * 2);
        layout.geometry.ranks[1].persistent_unit_bytes = 1;
        assert!(Reservation::new(&layout, 1, 3, 2, 16, usize::MAX).is_err());
    }

    #[test]
    fn byte_views_reject_truncation_and_overflow_without_pointer_dereference() {
        let buffer = CuteafdDeviceBuffer { ptr: std::ptr::null_mut(), bytes: 256, device_id: 0, flags: 0 };
        assert_eq!(view(buffer, ByteSpan { offset: 16, bytes: 32 }).unwrap().bytes, 32);
        assert!(view(buffer, ByteSpan { offset: 255, bytes: 2 }).is_err());
        assert!(view(buffer, ByteSpan { offset: u64::MAX, bytes: 2 }).is_err());
    }

    #[test]
    #[ignore = "requires CUTEAFD_NATIVE_LIB and CUDA"]
    fn native_cache_components_restore_exact_committed_bytes() -> Result<()> {
        // SAFETY: the explicitly selected native library implements the CUDA ABI.
        let library = unsafe { cuteafd_ffi::NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
        let device = crate::shared::memory::device::cache_test_device(&library)?;
        for kv_format in [cuteafd_core::GqaPlaneKvLayout::Bf16,
            cuteafd_core::GqaPlaneKvLayout::Fp8] {
        for depth in 0..=3 {
        let layout = layout_with_format(65, 1, depth, 64, kv_format);
        let stages = [64u64, 62, 60][..depth].to_vec();
        let mut cache = CacheRank::new(device, layout.clone(), 0, 2, 2, 1, usize::MAX)?;
        assert_eq!(cache.bytes(), Reservation::new(&layout, 0, 2, 2, 1, usize::MAX)?.total);
        assert!(cache.page_pool().bytes > 0);
        let copies = layout.snapshot_copies(0, 65, &stages, 2, 0, 2, 0)?;
        for (i, copy) in copies.iter().enumerate() {
            let plane = view(cache.active.buffer, copy.active)?;
            let data: Vec<u8> = (0..plane.bytes).map(|n| (n.wrapping_mul(37) + i) as u8).collect();
            device.run(|| library.copy_h2d(plane, &data))?;
        }
        for (&span, &frontier) in layout.ranks[0].mtp_lengths.iter().zip(&stages) {
            device.run(|| library.copy_h2d(cache.request_component(span, 0)?, &frontier.to_le_bytes()))?;
        }
        assert!(cache.restore(0, 0, 65).is_err());
        cache.capture(0, 0, 65)?;
        assert!(cache.restore(1, 0, 64).is_err());
        device.run(|| library.copy_h2d(cache.active.buffer, &vec![0xa5; cache.active.buffer.bytes]))?;
        cache.restore(1, 0, 65)?;
        let restored = layout.snapshot_copies(0, 65, &stages, 2, 1, 2, 0)?;
        let mut actual = vec![0; cache.active.buffer.bytes];
        device.run(|| library.copy_d2h_quiescent(&mut actual, cache.active.buffer))?;
        let mut expected = vec![0xa5; actual.len()];
        for (i, copy) in restored.iter().enumerate() {
            let at = copy.active.offset as usize;
            let predictor_length = layout.ranks[0].mtp_lengths.iter().position(|s|
                copy.mark.offset == layout.ranks[0].mark_component(*s).unwrap().offset).map(|stage| stages[stage].to_le_bytes());
            for n in 0..copy.active.bytes as usize {
                expected[at + n] = if let Some(length) = predictor_length { length[n] } else { (n.wrapping_mul(37) + i) as u8 };
            }
        }
        assert_eq!(actual, expected);
        assert!(cache.capture(2, 0, 65).is_err());
        assert!(cache.capture(0, 2, 65).is_err());
        }
        }
        Ok(())
    }
}
