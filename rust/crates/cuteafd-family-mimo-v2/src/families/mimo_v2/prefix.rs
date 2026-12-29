//! MiMo V2 (Flash, V2.6 Pro) as a prefix-cache family (`cuteafd_engine::prefix`).
//!
//! Paged state: the selected full-attention records, 64 rows per page; one page index
//! spans every full layer. Codes and FP32 descales are copied without conversion.
//! Full pages are shared by reference; nobody writes them again (every sequence appends past
//! its own length), so only a partial tail page is copied.
//!
//! Mark: the sliding-window layers keep a 256-slot ring per sequence that the next step
//! overwrites, and their attention reads keys `p - window + 1 ..= p`, so a sequence continuing
//! at `P` needs ring rows `P - window + 1 .. P`; the mark keeps the last `window` rows of
//! every SWA layer in position order, using its selected record bytes. With MTP it
//! also keeps the last `window + stages + 1` rows of the MTP
//! hidden ring: `mtp_reset` at the restored length makes every stage recompute its own ring
//! from them, exactly as after a full prefill (~1 MiB). Rows go back to the same `position %
//! 256` slots of the new sequence's ring, so the restored ring reads exactly as the captured
//! one. DFlash restores cold by default. `--mimo-prefix-draft` also retains its K/V rings
//! and a conservative valid-context floor, excluding rows speculative writes may have
//! overwritten. Drafts only steer speculation; target state restores exactly.
//!
//! Restores are exact: the deepest retained point whose tokens prefix the request wins
//! (`ReuseRule::EXACT`), and intermediate points (message boundaries, periodic chunk ends; see
//! `cuteafd_engine::prefix::plan_points`) keep one close. A point may lie up to
//! `capture_reach` rows behind the committed length: the rings still hold its window there
//! (256 slots, minus a verify step's 64 rows that may be written past the commit point, minus
//! the rows a mark keeps).
//!
//! Opt-in (`--prefix-partial on`, off by default): V4.1-style partial reuse. A partial match
//! shares the pages below `aligned common - window`, restarts the positional state there and
//! replays the window. The kernels have no per-sequence key floor, so "restarts" means the
//! ring rows before the restart point are zeroed (zero keys and values: an extra zero-logit
//! sink for the first replayed rows); approximate by design, not byte-exact. The shared cache
//! labels such restores `ApproximateReplay` and scopes their lineage per ring
//! ([`PrefixFamily::approximate_from`]): descendants captured from that ring carry the taint row
//! (the replay's shared frontier), pages before it keep token-content host identities, and the
//! counters and provenance report the inherited approximation.
//!
//! Every copy is enqueued on the engine stream, in order with the forward passes, and `drain`
//! synchronizes it. Under a head split each GPU keeps its own KV heads: its pages and ring rows
//! are copied on that GPU's stream into its own mark arena (the same slot on both GPUs).
use super::engine::{MimoEngine, MimoPlacement, PAGE_ROWS, RING_ROWS};
use super::mtp::HIDDEN_ROWS;
use crate::shared::memory::device::{Allocation, Device};
use crate::shared::memory::Tag;
use anyhow::{ensure, Context, Result};
use cuteafd_engine::prefix::{BoxError, FamilyLayout, MarkSlot, MarkStore, PrefixFamily, ReuseRule, TailCopy};
use cuteafd_ffi::CuteafdDeviceBuffer;
use cuteafd_hostcache::copy::DeviceRange;
use cuteafd_loader_mimo_v2::families::mimo_v2::MimoAttention;
use std::rc::Rc;
use std::cell::RefCell;

/// One ring-structured state the mark keeps rows of: `rows` rows before the frontier, each
/// `row` bytes, ring `r` position `p` at `(r * ring_rows + p % ring_rows) * row`.
#[derive(Clone, Copy)]
struct RingState {
    /// The head-split rank whose GPU holds the ring (0 without a split).
    rank: usize,
    buffer: CuteafdDeviceBuffer,
    row: usize,
    ring_rows: usize,
    rows: usize,
    /// Byte offset of this state's rows inside a mark.
    offset: usize,
    draft: bool,
}

impl RingState {
    fn mark_views(&self, arena: CuteafdDeviceBuffer, base: usize, ring: usize, len: usize)
        -> Result<Vec<(CuteafdDeviceBuffer, CuteafdDeviceBuffer)>> {
        runs(ring, self.ring_rows, self.rows, len).into_iter().map(|(ring_row, mark_row, rows)| {
            Ok((view(self.buffer, ring_row * self.row, rows * self.row)?,
                view(arena, base + self.offset + mark_row * self.row, rows * self.row)?))
        }).collect()
    }
}

/// How far below the committed frontier a capture may land: what the SWA rings keep past a
/// step's `decode_rows` rows (the boot decode capacity; `kept`: the widest kept window). Over
/// BMS pages none: the open page's staging and its pool page change when it seals, so only
/// the committed frontier's are its own.
fn capture_reach(kept: usize, bms: bool, decode_rows: usize) -> usize {
    if bms { 0 } else { RING_ROWS.saturating_sub(decode_rows + kept) }
}

/// Shared per-ring drafter binding for `--mimo-prefix-draft` between `MimoPrefix`
/// and `MimoBackend` (the shared scheduler owns `MimoPrefix` inside `SchedulerGpuOwners`
/// while `MimoBackend` binds/clears drafter slots at placement/bind/restore/cancel).
pub(super) struct DraftPrefixBinding {
    slots: RefCell<Vec<Option<usize>>>,
    floors: RefCell<Vec<usize>>,
}

impl DraftPrefixBinding {
    pub(super) fn new(rings: usize) -> Self {
        Self {
            slots: RefCell::new(vec![None; rings]),
            floors: RefCell::new(vec![0; rings]),
        }
    }

    pub(super) fn bind_drafter(&self, ring: i32, slot: Option<usize>) {
        if let Ok(idx) = usize::try_from(ring) {
            if let Some(entry) = self.slots.borrow_mut().get_mut(idx) { *entry = slot; }
            if let Some(entry) = self.floors.borrow_mut().get_mut(idx) { *entry = 0; }
        }
    }

    pub(super) fn set_slot(&self, ring: i32, slot: Option<usize>) {
        if let Ok(idx) = usize::try_from(ring) {
            if let Some(entry) = self.slots.borrow_mut().get_mut(idx) { *entry = slot; }
        }
    }

    pub(super) fn slot(&self, ring: usize) -> Option<usize> {
        self.slots.borrow().get(ring).copied().flatten()
    }

    pub(super) fn draft_from(&self, ring: i32) -> usize {
        usize::try_from(ring).ok().and_then(|idx| self.floors.borrow().get(idx).copied()).unwrap_or(0)
    }

    pub(super) fn set_floor(&self, ring: usize, floor: usize) {
        if let Some(entry) = self.floors.borrow_mut().get_mut(ring) { *entry = floor; }
    }
}

pub struct MimoPrefix<'e, 'a> {
    engine: &'e MimoEngine<'a>,
    /// Full-attention record pools: (rank, buffer, record bytes, page bytes). A BMS page's
    /// block headers follow its 64 records inside the page.
    full: Vec<(usize, CuteafdDeviceBuffer, usize, usize)>,
    /// BMS pages: per rank, the offset of the open-page segment inside its share of a mark.
    bms_marks: Vec<usize>,
    states: Vec<RingState>,
    /// Bytes of one mark on each rank's GPU, and their sum.
    rank_mark_bytes: Vec<usize>,
    mark_bytes: usize,
    /// Per rank: its marks' arena.
    arenas: Vec<Rc<Allocation<'a>>>,
    slots: usize,
    partial: bool,
    /// Per SWA ring: the approximate lineage of the placement on it (`--prefix-partial on`),
    /// set by every bind and restore, read at capture.
    lineage: RefCell<Vec<Option<usize>>>,
    draft_binding: Option<Rc<DraftPrefixBinding>>,
    draft_metadata: Option<Rc<Allocation<'a>>>,
    draft_offset: usize,
    /// Validated prefix identity computed once before Ready (including any `/rht128=<digest>`).
    identity: cuteafd_core::PrefixIdentity,
    /// Per rank: the prefix copy stream, fenced against that rank's engine stream (the
    /// TP2 drafter shares both target streams; MTP uses rank 0's).
    copies: crate::shared::prefix::PrefixCopies<'a>,
}

/// Device copies `(rank, destination, source)` queued as one batch.
type Copies = Vec<(usize, CuteafdDeviceBuffer, CuteafdDeviceBuffer)>;

fn copy_readers<'a>(engine: &MimoEngine<'a>) -> Result<crate::shared::prefix::PrefixCopies<'a>> {
    crate::shared::prefix::PrefixCopies::new(engine.library, (0..engine.ranks())
        .map(|rank| Ok(vec![crate::shared::prefix::Reader {
            device: engine.on(rank, || engine.library.cuda_get_device())?, stream: engine.stream_of(rank) }]))
        .collect::<Result<_>>()?)
}

/// A byte range inside `buffer` (bounds-checked; pointer arithmetic only).
fn view(buffer: CuteafdDeviceBuffer, offset: usize, bytes: usize) -> Result<CuteafdDeviceBuffer> {
    ensure!(offset.checked_add(bytes).is_some_and(|end| end <= buffer.bytes),
        "view {offset}+{bytes} past a {}-byte buffer", buffer.bytes);
    Ok(CuteafdDeviceBuffer { ptr: buffer.ptr.cast::<u8>().wrapping_add(offset).cast(), bytes, ..buffer })
}

impl<'e, 'a> MimoPrefix<'e, 'a> {
    /// The family over `engine`'s buffers with a device arena of `slots(mark_bytes)` marks;
    /// `partial` opts into V4.1-style partial reuse (approximate).
    pub fn new(engine: &'e MimoEngine<'a>, slots: impl FnOnce(usize) -> usize, partial: bool) -> Result<Self> {
        Self::new_with_draft(engine, slots, partial, false)
    }

    pub fn new_with_draft(engine: &'e MimoEngine<'a>, slots: impl FnOnce(usize) -> usize,
        partial: bool, warm_draft: bool) -> Result<Self> {
        let _memory_scope = cuteafd_ffi::memory_ledger::scope("prefix");
        let (mut full, mut states) = (Vec::new(), Vec::new());
        let mut offsets = vec![0usize; engine.ranks()];
        let window = engine.cfg.window;
        ensure!(window > 0 && window <= RING_ROWS, "SWA window {window} does not fit the {RING_ROWS}-slot ring");
        for rank in 0..engine.ranks() {
            for layer in 0..engine.weights.layers.len() {
                let (attention, buffer, record) = engine.kv_layer_on(rank, layer);
                match attention {
                    MimoAttention::Full => full.push((rank, buffer, record, engine.kv_page_bytes_on(rank, layer))),
                    MimoAttention::Sliding => {
                        states.push(RingState { rank, buffer, row: record, ring_rows: RING_ROWS, rows: window,
                            offset: offsets[rank], draft: false });
                        offsets[rank] += window * record;
                    }
                }
            }
        }
        if let Some(mtp) = &engine.mtp {
            let rows = window + mtp.stages.len() + 1;
            ensure!(rows <= HIDDEN_ROWS, "MTP catch-up of {rows} rows exceeds the {HIDDEN_ROWS}-row hidden ring");
            let row = engine.cfg.hidden * 2;
            states.push(RingState { rank: 0, buffer: mtp.hidden.buffer, row, ring_rows: HIDDEN_ROWS, rows,
                offset: offsets[0], draft: false });
            offsets[0] += rows * row;
        }
        // BMS pages: every rank's open-page segment follows its ring rows (RFC #402 C6), at the
        // offsets `mimo_cache_geometry` charges, before any drafter state.
        let mut bms_marks = Vec::new();
        if let Some(bms) = &engine.bms {
            for offset in &mut offsets {
                let (segment, end) = bms.staging.mark_segment().extend(*offset).context("MiMo BMS mark size")?;
                bms_marks.push(segment);
                *offset = end;
            }
        }
        let draft_offset = offsets[0];
        let draft_metadata = if let Some(drafter) = engine.drafter.as_ref().filter(|_| warm_draft) {
            // Leave room for speculative writes and the target mark's capture reach.
            let rows = draft_mark_rows(window, engine.decode_rows());
            let row = drafter.kv_cache.plane_record_bytes(drafter.cfg.kv_heads, drafter.cfg.head_dim);
            for (rank, buffer) in drafter.context_rings() {
                states.push(RingState { rank, buffer, row, ring_rows: super::dflash::RING,
                    rows, offset: offsets[rank], draft: true });
                offsets[rank] += super::dflash::RING * row;
            }
            offsets[0] += 8;
            debug_assert_eq!((offsets[0] - draft_offset) as u64,
                cuteafd_loader_mimo_v2::families::mimo_v2::draft_representation::mimo_draft_mark_bytes(
                    drafter.cfg.layers as u64, drafter.cfg.kv_heads as u64, drafter.cfg.head_dim as u64, drafter.kv_cache)?);
            Some(Rc::new(Allocation::dmabuf_exportable(Device { library: engine.library, id: engine.kv_layer_on(0, 0).1.device_id },
                engine.rings * 8, Tag::drafter_workspace("mimo/prefix-draft-floors"))?))
        } else { None };
        let mark_bytes: usize = offsets.iter().sum();
        let slots = slots(mark_bytes);
        let arenas = if slots > 0 && mark_bytes > 0 {
            offsets.iter().enumerate().map(|(rank, &bytes)| {
                let device = Device { library: engine.library, id: engine.kv_layer_on(rank, 0).1.device_id };
                Allocation::dmabuf_exportable(device, (slots * bytes).max(256), Tag::prefix("mimo/prefix-marks")).map(Rc::new)
            }).collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        ensure!(!partial || window % PAGE_ROWS == 0, "partial reuse replays a whole number of pages");
        let draft_records = engine.drafter.as_ref().filter(|_| draft_metadata.is_some())
            .map(|drafter| drafter.draft_records());
        let rht128_digest = engine.rht128_digest()?;
        let identity = cuteafd_loader_mimo_v2::families::mimo_v2::config::mimo_prefix_identity(engine.kv_cache(), 
            &engine.cfg,
            engine.ranks(),
            engine.mtp.as_ref().map(|mtp| mtp.stages.len()),
            draft_records,
        ).with_rht128_digest(rht128_digest);
        let draft_binding = draft_metadata.is_some().then(|| Rc::new(DraftPrefixBinding::new(engine.rings)));
        Ok(Self { engine, full, bms_marks, states, rank_mark_bytes: offsets, mark_bytes, arenas, slots, partial,
            lineage: RefCell::new(vec![None; engine.rings]),
            draft_binding,
            draft_metadata, draft_offset, identity, copies: copy_readers(engine)? })
    }

    pub(super) fn draft_binding(&self) -> Option<Rc<DraftPrefixBinding>> {
        self.draft_binding.clone()
    }

    pub fn bind_drafter(&self, ring: i32, slot: Option<usize>) {
        if let Some(binding) = &self.draft_binding {
            binding.bind_drafter(ring, slot);
        }
    }

    pub fn draft_from(&self, ring: i32) -> usize {
        self.draft_binding.as_ref().map_or(0, |binding| binding.draft_from(ring))
    }

    fn state_ring(&self, state: &RingState, ring: usize) -> Option<usize> {
        if state.draft {
            self.draft_binding.as_ref().and_then(|binding| binding.slot(ring))
        } else {
            Some(ring)
        }
    }

    fn draft_metadata_offset(&self) -> usize {
        self.states.iter().filter(|s| s.draft && s.rank == 0).map(|s| s.ring_rows * s.row).sum::<usize>() + self.draft_offset
    }

    pub fn mark_bytes(&self) -> usize {
        self.mark_bytes
    }

    pub fn page_bytes(&self) -> usize {
        self.full.iter().map(|&(_, _, _, page)| page).sum()
    }

    pub fn slots(&self) -> usize {
        if self.arenas.is_empty() { 0 } else { self.slots }
    }

    /// Stable allocations the host snapshot tier may copy. Full pages and
    /// per-rank SWA/MTP mark arenas are registered on their actual devices;
    /// the live rings are captured into those arenas before host submission.
    pub fn host_owners(&self) -> Vec<Rc<Allocation<'a>>> {
        self.engine.full_kv_owners().into_iter().chain(self.arenas.iter().cloned())
            .chain(self.draft_metadata.iter().cloned()).collect()
    }

    /// Component-only positional storage; no attention/model state is claimed.
    #[cfg(test)]
    pub(super) fn terminal_fixture(engine: &'e MimoEngine<'a>) -> Result<Self> {
        let arenas = (0..engine.ranks()).map(|rank| engine.on(rank, || {
            let device = Device { library: engine.library, id: engine.library.cuda_get_device()? };
            Allocation::new(device, 4096, crate::shared::memory::TEST).map(Rc::new)
        })).collect::<Result<Vec<_>>>()?;
        Ok(Self { engine, full: Vec::new(), bms_marks: Vec::new(), states: Vec::new(),
            rank_mark_bytes: vec![4096; engine.ranks()], mark_bytes: 4096 * engine.ranks(),
            arenas, slots: 1, partial: false, lineage: RefCell::new(vec![None; engine.rings]),
            draft_binding: None, draft_metadata: None, draft_offset: 0,
            identity: cuteafd_loader_mimo_v2::families::mimo_v2::config::mimo_prefix_identity(engine.kv_cache(), &engine.cfg, engine.ranks(), None, None),
            copies: copy_readers(engine)? })
    }

    fn set_lineage(&self, placement: &MimoPlacement, from: Option<usize>) -> Result<(), BoxError> {
        let ring = usize::try_from(placement.ring).map_err(|_| "MiMo placement has no SWA ring")?;
        *self.lineage.borrow_mut().get_mut(ring).ok_or("MiMo SWA ring out of range")? = from;
        Ok(())
    }

    /// Zero every state's rows before `len` (a partial restore's empty window).
    fn empty_window(&self, ring: usize, len: usize) -> Result<()> {
        for rank in 0..self.copies.ranks() {
            let mut targets = Vec::new();
            for state in self.states.iter().filter(|state| state.rank == rank) {
                let Some(ring) = self.state_ring(state, ring) else { continue };
                for (ring_row, _, rows) in runs(ring, state.ring_rows, state.rows, len) {
                    targets.push(view(state.buffer, ring_row * state.row, rows * state.row)?);
                }
            }
            if targets.is_empty() { continue; }
            self.copies.ordered(rank, |stream| {
                for target in targets {
                    // SAFETY: the view lies inside a live allocation of the state's GPU; the copy
                    // stream is fenced against every forward pass on both sides.
                    unsafe { self.engine.library.cuda_zero_bytes_async(target, target.bytes, stream)? };
                }
                Ok(())
            })?;
        }
        Ok(())
    }

    /// Queues `copies` on their ranks' prefix copy streams.
    fn submit(&self, copies: &Copies) -> Result<()> {
        // SAFETY: every view lies inside a live allocation of its rank (checked by `view`); the
        // cache drains the copy streams before it hands any of that storage to someone else.
        unsafe { self.copies.copy_d2d(copies) }
    }

    /// Copy every state's last rows before `len` between ring `ring` and mark `slot`.
    fn move_mark(&self, slot: MarkSlot, ring: usize, len: usize, capture: bool) -> Result<()> {
        ensure!(!self.arenas.is_empty(), "no mark arena");
        ensure!((slot.0 as usize) < self.slots, "mark slot {} of {}", slot.0, self.slots);
        let mut copies = Copies::new();
        for state in &self.states {
            let arena = self.arenas[state.rank].buffer;
            let base = slot.0 as usize * self.rank_mark_bytes[state.rank];
            let Some(state_ring) = self.state_ring(state, ring) else { continue };
            for (ring_view, mark_view) in state.mark_views(arena, base, state_ring, len)? {
                copies.push(if capture { (state.rank, mark_view, ring_view) } else { (state.rank, ring_view, mark_view) });
            }
        }
        self.submit(&copies)?;
        self.move_open_page(slot, ring, len, capture)
    }

    /// BMS pages: copy the request slot's open-page staging rows between its staging and the
    /// mark's segment on every rank (a capture zero-fills the rows past `len % 64`).
    fn move_open_page(&self, slot: MarkSlot, ring: usize, len: usize, capture: bool) -> Result<()> {
        let Some(bms) = &self.engine.bms else { return Ok(()) };
        let segment = bms.staging.mark_segment();
        for (rank, &offset) in self.bms_marks.iter().enumerate() {
            let base = slot.0 as usize * self.rank_mark_bytes[rank];
            let mark = view(self.arenas[rank].buffer, base + offset, segment.bytes())?;
            // SAFETY: both views lie in live allocations of `rank` (the staging and this rank's
            // mark arena) and stay until the cache drains this copy stream.
            unsafe { crate::shared::bms_kernels::copy_open_page(&self.copies, self.engine.library, rank, segment,
                bms.staging_slot(rank, ring)?, mark, len, capture)? };
        }
        Ok(())
    }
}

fn draft_mark_rows(window: usize, decode_rows: usize) -> usize {
    super::dflash::RING - decode_rows - RING_ROWS.saturating_sub(decode_rows + window)
}

/// The last `min(len, rows)` positions before `len` of ring `ring` as runs whose ring slots do
/// not wrap: (ring row, mark row, rows), mark rows in position order from the first kept one.
fn runs(ring: usize, ring_rows: usize, rows: usize, len: usize) -> Vec<(usize, usize, usize)> {
    let first = len - len.min(rows);
    let mut out = Vec::new();
    let mut position = first;
    while position < len {
        let at = position % ring_rows;
        let run = (len - position).min(ring_rows - at);
        out.push((ring * ring_rows + at, position - first, run));
        position += run;
    }
    out
}

impl PrefixFamily for MimoPrefix<'_, '_> {
    type Placement = MimoPlacement;

    fn record_format(&self) -> cuteafd_core::PrefixIdentity {
        self.identity.clone()
    }

    fn kv_tier_spec(&self) -> cuteafd_engine::prefix::FamilyKvTierSpec {
        let layout = self.layout();
        cuteafd_engine::prefix::FamilyKvTierSpec::unsupported(
            "mimo_v2",
            cuteafd_engine::prefix::KvTierPageKind::GqaHybridWithMarks,
            true,
            layout.mark_bytes > 0,
            layout.page_owners == cuteafd_engine::prefix::PageOwners::Parity,
            layout.draft_bytes > 0 || layout.draft_page_bytes > 0,
            "mimo_v2 carries positional SWA ring marks (and optional draft/BMS marks); vaulted mark payloads are not yet implemented (#1521)",
        )
    }


    fn layout(&self) -> FamilyLayout {
        FamilyLayout { open_page: cuteafd_core::prefix::OpenPageRows::of(self.engine.bms.is_some(), true),
            page_rows: PAGE_ROWS,
            pages: self.engine.pages,
            page_bytes: self.page_bytes(),
            mark_bytes: self.mark_bytes,
            draft_bytes: 0,
            rule: if self.partial {
                ReuseRule { align: PAGE_ROWS, replay: Some(self.engine.cfg.window), seal: cuteafd_core::prefix::Seal::Off }
            } else {
                ReuseRule::EXACT
            },
            mark_store: MarkStore::Arena,
            page_owners: Default::default(), draft_page_bytes: 0,
        }
    }

    /// Every admission binds: a cold placement on a reused ring carries no lineage.
    fn bind(&self, placement: &mut MimoPlacement) -> Result<(), BoxError> {
        self.set_lineage(placement, None)
    }

    fn restore_with(&self, mark: Option<&cuteafd_engine::prefix::Mark>, _: Option<&()>, placement: &mut MimoPlacement,
        plan: &cuteafd_engine::prefix::RestorePlan, context: &cuteafd_engine::prefix::RestoreContext<'_>) -> Result<(), BoxError> {
        match mark {
            Some(cuteafd_engine::prefix::Mark::Slot(slot)) => self.restore(Some(*slot), placement, plan.resume())?,
            None => self.restore(None, placement, plan.resume())?,
            Some(cuteafd_engine::prefix::Mark::Pages(_)) => return Err("MiMo keeps its marks in an arena".into()),
        }
        self.set_lineage(placement, context.approximate_from)
    }

    fn approximate_from(&self, placement: &MimoPlacement) -> Result<Option<usize>, BoxError> {
        let ring = usize::try_from(placement.ring).map_err(|_| "MiMo placement has no SWA ring")?;
        Ok(*self.lineage.borrow().get(ring).ok_or("MiMo SWA ring out of range")?)
    }

    fn capture_reach(&self) -> usize {
        let kept = self.states.iter().filter(|s| !s.draft).map(|s| s.rows).max().unwrap_or(0);
        capture_reach(kept, self.engine.bms.is_some(), self.engine.decode_rows())
    }

    fn pages<'p>(&self, placement: &'p MimoPlacement) -> &'p [u32] {
        &placement.pages
    }

    /// Verify copies the placement's pages into its page table every step.
    fn extend_pages(&self, placement: &mut MimoPlacement, pages: &[u32]) -> Result<(), BoxError> {
        placement.pages.extend_from_slice(pages);
        Ok(())
    }

    fn commit_point(&self, placement: &MimoPlacement) -> usize {
        placement.len
    }

    fn capture(&self, slot: MarkSlot, placement: &MimoPlacement, len: usize) -> Result<(), BoxError> {
        if len > placement.len || placement.len - len > self.capture_reach() {
            return Err(format!("capture at {len} is out of reach of the committed {} rows", placement.len).into());
        }
        self.move_mark(slot, placement.ring as usize, len, true)?;
        if let (Some(metadata), Some(binding)) = (&self.draft_metadata, &self.draft_binding) {
            let ring = placement.ring as usize;
            let rows = self.states.iter().find(|s| s.draft).map_or(0, |s| s.rows);
            let floor = if binding.slot(ring).is_some() {
                binding.draft_from(placement.ring).max(len.saturating_sub(rows))
            } else { len };
            let source = view(metadata.buffer, ring * 8, 8)?;
            // Only the copy stream reads the metadata words: a synchronous host write must not
            // race a previous snapshot's queued read of them.
            self.copies.synchronize(0)?;
            self.engine.library.copy_h2d(source, &(floor as u64).to_le_bytes())?;
            let target = view(self.arenas[0].buffer,
                slot.0 as usize * self.rank_mark_bytes[0] + self.draft_metadata_offset(), 8)?;
            self.submit(&vec![(0, target, source)])?;
        }
        Ok(())
    }

    fn restore(&self, mark: Option<MarkSlot>, placement: &mut MimoPlacement, len: usize) -> Result<(), BoxError> {
        if len.div_ceil(PAGE_ROWS) > placement.pages.len() {
            return Err(format!("restore of {len} rows into {} pages", placement.pages.len()).into());
        }
        // A markless (partial) restore inside a BMS open page would read the ring's stale
        // staging: only the mark carries the open page's rows (#1484 I3).
        if !self.layout().open_page.restores_at(len, mark.is_some()) {
            return Err(format!("MiMo BMS restore at {len} rows lies inside an open page without its mark").into());
        }
        match mark {
            Some(slot) => self.move_mark(slot, placement.ring as usize, len, false)?,
            None if self.partial => self.empty_window(placement.ring as usize, len)?,
            None => return Err("MiMo restores exact snapshots with their positional mark".into()),
        }
        let ring = placement.ring as usize;
        if let Some(binding) = &self.draft_binding { binding.set_floor(ring, len); }
        if let (Some(slot), Some(metadata), Some(binding)) = (mark, &self.draft_metadata, &self.draft_binding) {
            let source = view(self.arenas[0].buffer,
                slot.0 as usize * self.rank_mark_bytes[0] + self.draft_metadata_offset(), 8)?;
            let target = view(metadata.buffer, ring * 8, 8)?;
            self.submit(&vec![(0, target, source)])?;
            // The metadata words are written only by the copy stream.
            self.copies.synchronize(0)?;
            let mut bytes = [0u8; 8];
            self.copies.copy_d2h(0, &mut bytes, target)?;
            binding.set_floor(ring, usize::try_from(u64::from_le_bytes(bytes))?);
        }
        placement.len = len;
        Ok(())
    }

    fn copy_rows(&self, copy: TailCopy) -> Result<(), BoxError> {
        let mut copies = Copies::new();
        for &(rank, buffer, record, page) in &self.full {
            copies.push((rank, view(buffer, copy.to as usize * page, copy.rows * record)?,
                view(buffer, copy.from as usize * page, copy.rows * record)?));
            // A BMS page's header region travels with its rows (RFC #402 C4).
            let headers = page - PAGE_ROWS * record;
            if headers > 0 {
                let at = PAGE_ROWS * record;
                copies.push((rank, view(buffer, copy.to as usize * page + at, headers)?,
                    view(buffer, copy.from as usize * page + at, headers)?));
            }
        }
        Ok(self.submit(&copies)?)
    }

    /// Over BMS pages the open page is rewritten when it seals: capture and fork copy it.
    fn write_frontier(&self, len: usize) -> usize {
        if self.engine.bms.is_some() { cuteafd_core::bms_write_frontier(len) } else { len }
    }

    fn drain(&self) -> Result<(), BoxError> {
        // Never synchronize copy streams that may sit behind an unproven compute drain.
        if self.engine.retain_queued_storage() {
            return Err("MiMo engine storage retained after failed compute drain".into());
        }
        Ok(self.copies.drain()?)
    }

    fn page_segments(&self, page: u32) -> Vec<DeviceRange> {
        self.full.iter().map(|&(_, buffer, _, bytes)| {
            DeviceRange { addr: buffer.ptr as u64 + (page as usize * bytes) as u64, bytes }
        }).collect()
    }

    fn mark_segments(&self, slot: MarkSlot) -> Vec<DeviceRange> {
        self.arenas.iter().zip(&self.rank_mark_bytes).map(|(arena, &bytes)| DeviceRange {
            addr: arena.buffer.ptr as u64 + (slot.0 as usize * bytes) as u64,
            bytes,
        }).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::{capture_reach, draft_mark_rows, runs, RING_ROWS};
    use super::super::engine::DECODE_ROWS;

    /// Over BMS pages a capture lands only at the committed frontier: a capture lagging across
    /// a page end (committed 65..124, capture at 60) would copy a sealed page as open and the
    /// next page's staged rows as its open-page segment. K1 records keep the ring's reach.
    #[test]
    fn bms_captures_never_lag_the_committed_frontier() {
        for decode in [DECODE_ROWS, 128] {
            for kept in [64, 128, RING_ROWS] {
                assert_eq!(capture_reach(kept, true, decode), 0);
                assert_eq!(capture_reach(kept, false, decode), RING_ROWS.saturating_sub(decode + kept));
            }
        }
        assert!(capture_reach(64, false, DECODE_ROWS) > 0, "K1 captures may lag the frontier");
        // A 128-row capacity keeps the 128-row window and one full step: no lag remains (#438).
        assert_eq!(capture_reach(128, false, 128), 0);
        let source = include_str!("prefix.rs").split("\n#[cfg(test)]\nmod tests").next().unwrap();
        assert!(source.contains("capture_reach(kept, self.engine.bms.is_some(), self.engine.decode_rows())"));
        assert!(source.contains("placement.len - len > self.capture_reach()"), "capture enforces the reach");
    }

    #[test]
    fn draft_marks_exclude_speculative_and_target_reach_overwrites() {
        let ring = super::super::dflash::RING;
        for decode in [DECODE_ROWS, 128] {
            for window in [64, 128, 192, 256] {
                let rows = draft_mark_rows(window, decode);
                let reach = RING_ROWS.saturating_sub(decode + window);
                assert!(rows + decode + reach <= ring);
                assert_eq!(runs(2, ring, rows, 4096).iter().map(|r| r.2).sum::<usize>(), rows);
            }
        }
        // Every window the 128-row capacity admits (at most RING_ROWS - 128) keeps the m64 mark rows.
        for window in [64, 128] { assert_eq!(draft_mark_rows(window, 128), draft_mark_rows(window, DECODE_ROWS)); }
        assert_eq!(draft_mark_rows(128, DECODE_ROWS), 896);
        assert_eq!(runs(3, ring, 896, 64), vec![(3 * ring, 0, 64)]);
    }

    #[test]
    #[ignore = "requires CUTEAFD_NATIVE_LIB and CUDA"]
    fn native_draft_marks_preserve_record_bytes_at_page_and_ring_frontiers() -> anyhow::Result<()> {
        use super::{RingState, view};
        use crate::shared::memory::device::{Allocation, Stream, cache_test_device};
        use cuteafd_core::GqaPlaneKvLayout;
        // SAFETY: the explicitly selected test library implements the native CUDA ABI.
        let library = unsafe { cuteafd_ffi::NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
        let device = cache_test_device(&library)?;
        device.run(|| {
            let stream = Stream::new(device)?;
            for format in [GqaPlaneKvLayout::Bf16, GqaPlaneKvLayout::Fp8] {
                for (heads, dim, ring_rows) in [(1, 64, 1024), (2, 128, 1024), (8, 128, 2048)] {
                    let row = format.plane_record_bytes(heads, dim);
                    let ring = Allocation::new(device, 3 * ring_rows * row, crate::shared::memory::TEST)?;
                    let arena = Allocation::new(device, ring_rows * row + 32, crate::shared::memory::TEST)?;
                    let state = RingState { rank: 0, buffer: ring.buffer, row, ring_rows,
                        rows: ring_rows - 128, offset: 16, draft: true };
                    for len in [1, 63, 64, 65, ring_rows - 1, ring_rows, ring_rows + 1,
                        2 * ring_rows - 1, 2 * ring_rows + 1] {
                        let source: Vec<u8> = (0..ring.buffer.bytes).map(|i| ((i * 37 + len) % 251) as u8).collect();
                        library.copy_h2d(ring.buffer, &source)?;
                        // Exercise the production mark range generator for capture on slot 1.
                        for (src, dst) in state.mark_views(arena.buffer, 0, 1, len)? {
                            // SAFETY: checked views are live on this device and ordered on the owned stream.
                            unsafe { library.copy_d2d_async(dst, src, src.bytes, stream.raw)?; }
                        }
                        // Restore into another ring after poisoning every destination byte.
                        let destination = view(ring.buffer, 2 * ring_rows * row, ring_rows * row)?;
                        // SAFETY: the destination and prior copies are on this owned stream.
                        unsafe { library.cuda_zero_bytes_async(destination, destination.bytes, stream.raw)?; }
                        for (dst, src) in state.mark_views(arena.buffer, 0, 2, len)? {
                            // SAFETY: checked views are live on this device and ordered on the owned stream.
                            unsafe { library.copy_d2d_async(dst, src, src.bytes, stream.raw)?; }
                        }
                        // SAFETY: retire every queued copy before host inspection or storage release.
                        unsafe { library.cuda_stream_synchronize(stream.raw)?; }
                        let mut actual = vec![0; destination.bytes];
                        library.copy_d2h_quiescent(&mut actual, destination)?;
                        let mut expected = vec![0; destination.bytes];
                        for (ring_row, _, rows) in runs(1, ring_rows, state.rows, len) {
                            let at = (ring_row % ring_rows) * row;
                            expected[at..at + rows * row].copy_from_slice(&source[ring_row * row..(ring_row + rows) * row]);
                        }
                        assert_eq!(actual, expected, "{format} H{heads} D{dim} frontier {len}");
                    }
                }
            }
            Ok(())
        })
    }

    #[test]
    fn mark_rows_follow_positions_across_the_ring_wrap() {
        // Positions 172..300 of ring 2: slots 172..255, then 0..43.
        assert_eq!(runs(2, 256, 128, 300), vec![(512 + 172, 0, 84), (512, 84, 44)]);
        // A short sequence keeps what it has; an aligned one is one run.
        assert_eq!(runs(0, 256, 128, 50), vec![(0, 0, 50)]);
        assert_eq!(runs(1, 256, 128, 256), vec![(256 + 128, 0, 128)]);
        assert!(runs(3, 256, 128, 0).is_empty());
        // The MTP hidden ring keeps window + stages + 1 rows.
        assert_eq!(runs(0, 256, 132, 1000), vec![(100, 0, 132)]);
        assert_eq!(runs(0, 256, 132, 1100), vec![(200, 0, 56), (0, 56, 76)]);
    }
}

/// #2342: MiMo keeps no family discard; its restore validates the destination
/// pages before it moves ring state, and the cold admission builds a placement
/// at len 0. The state is GPU-only, so this is a source contract.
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

    #[test]
    fn partial_lineage_is_reported_per_ring_and_cleared_by_every_admission() {
        // #2463: the shared cache scopes MiMo's opt-in partial lineage (three-turn device/host
        // behaviour: cuteafd-engine `approximate_lineage_is_scoped_to_its_taint_row_*`). MiMo
        // must record it per ring at restore and clear it on every cold bind.
        let source = production();
        let bind = body(source, "fn bind(&self, placement: &mut MimoPlacement)");
        assert!(bind.contains("self.set_lineage(placement, None)"));
        let restore = body(source, "fn restore_with(");
        assert!(restore.contains("self.set_lineage(placement, context.approximate_from)"));
        let read = body(source, "fn approximate_from(&self, placement: &MimoPlacement)");
        assert!(read.contains("self.lineage.borrow()"));
    }

    #[test]
    fn a_failed_restore_cannot_leave_a_bound_partial_placement() {
        let source = production();
        let restore = body(source, "fn restore(&self, mark: Option<MarkSlot>");
        let extent = restore.find("len.div_ceil(PAGE_ROWS) > placement.pages.len()")
            .expect("restore validates the destination extent");
        restore.find("MiMo restores exact snapshots with their positional mark")
            .expect("an exact restore requires its typed mark");
        let write = restore.find("self.move_mark(slot, placement.ring as usize, len, false)?")
            .expect("restore installs the ring state");
        assert!(extent < write, "restore must validate before writing state");
        assert!(!source.contains("fn discard("), "MiMo relies on the fresh cold placement");
        let scheduler = include_str!("scheduler.rs");
        assert!(scheduler.contains("MimoPlacement { pages, ring, len: 0, media: None }"),
            "the cold admission starts every request at zero rows");
    }

    /// Review #1631 I1 (MTP + `i8:i4mr` invariance):
    /// (a) `mimo_v2/mtp.rs` uses ONLY unrotated SWA rings and is excluded from `rht128-sign-tables`;
    /// (b) `mimo_swa_rings_mtp_hidden_bf16_v1` schema and `geometry` (`[window, stages, hidden]`)
    ///     remain preserved unchanged under `i8:i4mr + MTP`;
    /// (c) full-attention `PrefixIdentity` carries the additive `/rht128=<digest>` while MTP
    ///     prefix compatibility remains intact and unrotated `i8:i4m + MTP` stays bit-identical.
    #[test]
    fn mtp_with_i8_i4mr_uses_only_unrotated_swa_rings_and_preserves_prefix_schema_and_geometry() {
        use cuteafd_core::{GqaBmsKvLayout, MimoKvLayout, MimoServingKvLayout};
        use cuteafd_loader_mimo_v2::{families::mimo_v2::bms::MimoBmsRank, families::mimo_v2::MimoAttention, families::mimo_v2::MimoKvFormats, families::mimo_v2::MimoV2Config};

        // (a) Source + table-plan check: mtp.rs never reads BMS full KV or rht128 sign tables;
        //     rht128-sign-tables covers ONLY backbone Full layers (0 bytes for SWA / MTP stages).
        let mtp_src = include_str!("mtp.rs");
        let mtp_code = mtp_src
            .lines()
            .filter(|l| !l.trim_start().starts_with("//"))
            .collect::<Vec<_>>()
            .join("\n");
        for forbidden in ["rht128", "v_signs", "k_signs", "MimoBms", "bms_layer"] {
            assert!(!mtp_code.contains(forbidden), "mtp.rs code must not reference {forbidden}");
        }
        let cfg = MimoV2Config::from_hf(&cuteafd_loader_placement::plan::testing::mimo_flash_config()).unwrap();
        let full_layers = cfg.attention.iter().filter(|&&a| a == MimoAttention::Full).count();
        let plan = MimoBmsRank::rht128_table_plan(&cfg.attention, cfg.v_head_dim, Some(GqaBmsKvLayout::I8I4mr)).unwrap();
        assert_eq!(plan.total_bytes(), full_layers * cuteafd_core::RHT128_SLICE_ALIGN);
        // Any layer index past cfg.layers (where MTP stages live) is strictly excluded from the plan.
        assert!(plan.layer_offsets(cfg.layers).is_err(), "MTP stage indices must be excluded from rht128-sign-tables");

        // (b) & (c) PrefixIdentity with MTP (3 stages) + i8:i4mr preserves schema & geometry
        //     while adding /rht128=<digest>; unrotated i8:i4m + MTP stays bit-identical.
        let unrot_kv = MimoKvFormats {
            full: MimoServingKvLayout::Bms(GqaBmsKvLayout::I8I4m),
            sliding: MimoKvLayout::I8.into(),
        };
        let rot_kv = MimoKvFormats {
            full: MimoServingKvLayout::Bms(GqaBmsKvLayout::I8I4mr),
            sliding: MimoKvLayout::I8.into(),
        };
        let unrot_digest = MimoBmsRank::rht128_prefix_digest(
            &cfg.attention, 1, cfg.full_kv_heads, cfg.v_head_dim, Some(GqaBmsKvLayout::I8I4m),
        ).unwrap();
        assert_eq!(unrot_digest, None);
        let unrot_base = cuteafd_loader_mimo_v2::families::mimo_v2::config::mimo_prefix_identity(unrot_kv, &cfg, 1, Some(3), None);
        let unrot_id = unrot_base.clone().with_rht128_digest(unrot_digest);
        assert_eq!(unrot_id.to_string(), unrot_base.to_string());
        assert!(!unrot_id.to_string().contains("/rht128="));

        let rot_digest = MimoBmsRank::rht128_prefix_digest(
            &cfg.attention, 1, cfg.full_kv_heads, cfg.v_head_dim, Some(GqaBmsKvLayout::I8I4mr),
        ).unwrap().expect("i8:i4mr digest");
        let rot_base = cuteafd_loader_mimo_v2::families::mimo_v2::config::mimo_prefix_identity(rot_kv, &cfg, 1, Some(3), None);
        let rot_id = rot_base.clone().with_rht128_digest(Some(rot_digest));
        let rendered = rot_id.to_string();
        assert!(rendered.starts_with("mimo_swa_rings_mtp_hidden_bf16_v1/"), "schema preserved: {rendered}");
        assert!(rendered.contains(&format!("/geometry={:016x}/rht128=", rot_base.geometry)),
            "MTP geometry fingerprint preserved before additive /rht128: {rendered}");
        assert_ne!(rot_base.geometry, 0, "MTP sets non-zero geometry fingerprint");
        assert_eq!(rot_id.geometry, rot_base.geometry, "self.geometry preserved unchanged");
        assert_eq!(rot_id.schema, "mimo_swa_rings_mtp_hidden_bf16_v1");
        assert_ne!(rot_id, unrot_id, "rotated i8:i4mr + MTP must never collide with unrotated i8:i4m + MTP");

        // 1xRTX vs 2xRTX head-split MTP + i8:i4mr digests are also distinct.
        let rot_digest_tp2 = MimoBmsRank::rht128_prefix_digest(
            &cfg.attention, 2, cfg.full_kv_heads / 2, cfg.v_head_dim, Some(GqaBmsKvLayout::I8I4mr),
        ).unwrap().expect("2xRTX i8:i4mr digest");
        let rot_id_tp2 = cuteafd_loader_mimo_v2::families::mimo_v2::config::mimo_prefix_identity(rot_kv, &cfg, 2, Some(3), None).with_rht128_digest(Some(rot_digest_tp2));
        assert_ne!(rot_id, rot_id_tp2);
    }
}
