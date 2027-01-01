//! A fake family whose device state lives in the host tier's stub memory: page row `r` holds a
//! hash of `tokens[..=r]`, the sliding-window ring holds the same for its last rows, and every
//! forward first checks that the whole context it reads is exactly what a straight prefill of
//! the same tokens would have written. Copies are queued until a drain or a forward (stream
//! order), so a snapshot published before its copies drained restores wrong bytes and fails.
//! Its mark (the ring's last `WINDOW` rows) lives in arena slots or, as `pooled`, in
//! `MARK_PAGES` pages of the same pool (mark row `i` at row `i % ROWS` of page `i / ROWS`).
//!
//! Like GLM 5.3 Flash's decode sparse MLA, every forward also reads page 0 row 0 as the stand-in
//! for masked rows and weights it by zero: mark rows carry a NaN-like byte ([`POISON`]), so a
//! mark on page 0 poisons every forward. A pooled fake therefore reserves page 0.
use super::*;
use cuteafd_hostcache::snapshot::DevicePageId;
use cuteafd_hostcache::config::Config as HostConfig;
use cuteafd_hostcache::copy::{CopyEngine, CopyModel, DeviceRange, Event, Stream, StubCopyEngine};
use cuteafd_hostcache::pool::{HostChunk, HostRange, PinnedMemory};
use std::cell::{Cell, RefCell};
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::rc::Rc;
use super::points::{plan as plan_points, PointPolicy};
use super::family::{CaptureTicket, Eviction, LaggedState, RestoreCandidate, RestoreContext, RestoreFidelity, RestorePlan};
use super::cache::Captured;

include!("media_tests.rs");
include!("plan_tests.rs");
include!("shared_start_tests.rs");
include!("host_page_tests.rs");

const ROWS: usize = 4; // page rows
const RING: usize = 16; // ring slots per sequence
const WINDOW: usize = 8; // rows a forward reads back from the ring
const ROW: usize = 8; // bytes per row
const MARK_PAGES: usize = WINDOW.div_ceil(ROWS); // pool pages of a pool-page mark
/// Byte 7 of every ring (and so mark) row: as in an E4M3 record, 0x7F reads as NaN. Page rows
/// and untouched memory carry 0 there.
const POISON: u8 = 0x7F;

#[derive(Clone)]
struct Shared(Rc<RefCell<StubCopyEngine>>);

impl PinnedMemory for Shared {
    fn allocate_chunk(&mut self, bytes: usize) -> anyhow::Result<HostChunk> {
        self.0.borrow_mut().allocate_chunk(bytes)
    }
    fn release_chunk(&mut self, chunk: HostChunk) -> anyhow::Result<()> {
        self.0.borrow_mut().release_chunk(chunk)
    }
}

impl CopyEngine for Shared {
    fn d2h(&mut self, stream: Stream, src: DeviceRange, dst: HostRange) -> anyhow::Result<()> {
        self.0.borrow_mut().d2h(stream, src, dst)
    }
    fn h2d(&mut self, stream: Stream, src: HostRange, dst: DeviceRange) -> anyhow::Result<()> {
        self.0.borrow_mut().h2d(stream, src, dst)
    }
    fn d2h_many(&mut self, stream: Stream, copies: &[(DeviceRange, HostRange)]) -> anyhow::Result<()> {
        self.0.borrow_mut().d2h_many(stream, copies)
    }
    fn h2d_many(&mut self, stream: Stream, copies: &[(HostRange, DeviceRange)]) -> anyhow::Result<()> {
        self.0.borrow_mut().h2d_many(stream, copies)
    }
    fn record(&mut self, stream: Stream) -> anyhow::Result<Event> {
        self.0.borrow_mut().record(stream)
    }
    fn completed(&mut self, event: Event) -> anyhow::Result<bool> {
        self.0.borrow_mut().completed(event)
    }
    fn wait(&mut self, event: Event, budget_ns: u64) -> anyhow::Result<bool> {
        self.0.borrow_mut().wait(event, budget_ns)
    }
    fn release_barrier(&mut self, stream: Stream) -> anyhow::Result<()> {
        self.0.borrow_mut().release_barrier(stream)
    }
    fn now_ns(&self) -> u64 {
        self.0.borrow().now_ns()
    }
}

/// Page rows (salt 1) carry 0 in byte 7, ring rows (salt 2) [`POISON`].
fn value(salt: u64, tokens: &[u32]) -> [u8; ROW] {
    let mut h = DefaultHasher::new();
    salt.hash(&mut h);
    tokens.hash(&mut h);
    let mut bytes = h.finish().to_le_bytes();
    match salt {
        1 => bytes[7] = 0,
        2 => bytes[7] = POISON,
        _ => {}
    }
    bytes
}

#[derive(Debug, Clone)]
struct Placement {
    pages: Vec<u32>,
    ring: usize,
    len: usize,
    /// First position the ring holds for this sequence (a partial restore starts it empty).
    ring_from: usize,
}

enum Op {
    Copy(DeviceRange, DeviceRange),
    Write(DeviceRange, Vec<u8>),
}

struct Fake {
    mem: Rc<RefCell<StubCopyEngine>>,
    pages: usize,
    rings: usize,
    slots: usize,
    queue: RefCell<Vec<Op>>,
    writable_lag: usize,
    fail_restore: Cell<bool>,
    fail_discard: Cell<bool>,
    fail_draft_admission: Cell<bool>,
    fail_copy: Cell<bool>,
    fail_drain: Cell<bool>,
    record_format: Cell<cuteafd_core::PrefixIdentity>,
    /// Mixed into every page row it writes and checks: equal tokens under another epoch are
    /// other bytes of the same size, as another physical layout's records are.
    epoch: Cell<u32>,
    drains: Cell<usize>,
    rule: ReuseRule,
    open_page: OpenPageRows,
    /// A pages-only family (GLM 5.3): no mark; restores resume at the snapshot's length and the
    /// host tier keeps a one-byte stand-in tail.
    markless: bool,
    /// Marks in pool pages (`MarkStore::Pool`) instead of the arena.
    pooled: bool,
    /// Store the second half of an arena mark in the family's optional draft slab.
    split_mark: bool,
    /// Leading pool pages never handed out (a pooled fake reserves page 0, the stand-in).
    reserved: usize,
    draft: RefCell<Option<DraftFixture>>,
}

struct DraftFixture {
    pool: DraftPagePool,
    bindings: Vec<Option<DraftBinding>>,
}

impl Fake {
    fn new(pages: usize, rings: usize, slots: usize) -> Self {
        let bytes = (pages * ROWS + rings * RING + slots * WINDOW) * ROW;
        let mem = Rc::new(RefCell::new(StubCopyEngine::new(CopyModel::default(), bytes, 1 << 26)));
        Self { mem, pages, rings, slots, writable_lag: 0, queue: RefCell::new(Vec::new()), fail_restore: Cell::new(false), fail_discard: Cell::new(false), fail_draft_admission: Cell::new(false), fail_copy: Cell::new(false), fail_drain: Cell::new(false), record_format: Cell::new(cuteafd_core::PrefixIdentity::NATIVE), epoch: Cell::new(0), drains: Cell::new(0),
            rule: ReuseRule::EXACT, open_page: OpenPageRows::NoBmsPages, markless: false, pooled: false, split_mark: false, reserved: 0, draft: RefCell::new(None) }
    }
    /// Marks in pool pages: no arena slot exists (any use of one panics). `pages` pages hand
    /// out, past the reserved page 0.
    fn pooled(pages: usize, rings: usize) -> Self {
        Self { pooled: true, reserved: 1, ..Self::new(pages + 1, rings, 0) }
    }
    /// [`Fake::pooled`] without the reserved page: a mark can land on the stand-in.
    fn pooled_unreserved(pages: usize, rings: usize) -> Self {
        Self { pooled: true, ..Self::new(pages, rings, 0) }
    }
    fn layout(&self) -> FamilyLayout {
        let draft_bytes = if self.split_mark { WINDOW * ROW / 2 } else { 0 };
        FamilyLayout { page_rows: ROWS, pages: self.pages, page_bytes: ROWS * ROW,
            mark_bytes: if self.markless { 0 } else { WINDOW * ROW - draft_bytes }, draft_bytes, rule: self.rule,
            mark_store: if self.pooled { MarkStore::Pool { pages: MARK_PAGES, reserved: self.reserved } }
                else { MarkStore::Arena }, page_owners: Default::default(),
            draft_page_bytes: if self.draft.borrow().is_some() { DRAFT_PAGE_ROWS * ROW } else { 0 },
            open_page: self.open_page }
    }
    fn draft_range(&self, page: u32) -> DeviceRange {
        DeviceRange { addr: ((self.pages * ROWS + self.rings * RING + self.slots * WINDOW) * ROW
            + page as usize * DRAFT_PAGE_ROWS * ROW) as u64, bytes: DRAFT_PAGE_ROWS * ROW }
    }
    fn draft_copies(&self, copies: Vec<TailCopy>) {
        for copy in copies {
            let mut from = self.draft_range(copy.from);
            let mut to = self.draft_range(copy.to);
            from.bytes = copy.rows * ROW;
            to.bytes = from.bytes;
            self.queue.borrow_mut().push(Op::Copy(from, to));
        }
    }
    /// Row `i` of the mark held in pool `pages`.
    fn mark_row(&self, pages: &[u32], i: usize) -> DeviceRange {
        assert!(pages.len() == MARK_PAGES && i < WINDOW, "mark of {} pages", pages.len());
        self.page_row(pages[i / ROWS], i % ROWS)
    }
    /// The ring rows a mark at `len` holds, or why `p` cannot capture there.
    fn mark_window(p: &Placement, len: usize) -> Result<std::ops::Range<usize>, BoxError> {
        if len > p.len || p.len - len > RING - WINDOW || len.saturating_sub(WINDOW) < p.ring_from.min(len) {
            return Err(format!("capture at {len} of {} is out of reach", p.len).into());
        }
        Ok(len.saturating_sub(WINDOW)..len)
    }
    /// Page row of `tokens`' last row under the current [`Fake::epoch`].
    fn page_value(&self, tokens: &[u32]) -> [u8; ROW] {
        match self.epoch.get() {
            0 => value(1, tokens),
            epoch => value(1, &[&[u32::MAX, epoch], tokens].concat()),
        }
    }
    fn page_row(&self, page: u32, row: usize) -> DeviceRange {
        DeviceRange { addr: ((page as usize * ROWS + row) * ROW) as u64, bytes: ROW }
    }
    fn ring_row(&self, ring: usize, position: usize) -> DeviceRange {
        assert!(ring < self.rings);
        DeviceRange { addr: ((self.pages * ROWS + ring * RING + position % RING) * ROW) as u64, bytes: ROW }
    }
    fn slot_row(&self, slot: MarkSlot, i: usize) -> DeviceRange {
        assert!((slot.0 as usize) < self.slots);
        DeviceRange { addr: ((self.pages * ROWS + self.rings * RING + slot.0 as usize * WINDOW + i) * ROW) as u64, bytes: ROW }
    }
    fn flush(&self) {
        let mut mem = self.mem.borrow_mut();
        for op in self.queue.borrow_mut().drain(..) {
            match op {
                Op::Copy(from, to) => {
                    let bytes = mem.read_device(from);
                    mem.write_device(to, &bytes);
                }
                Op::Write(to, bytes) => mem.write_device(to, &bytes),
            }
        }
    }
    /// Enqueue an asynchronous GPU write (such as a BMS commit seal queued on the family compute
    /// stream) onto `page` outside `PrefixCache`, leaving `PrefixCache::dirty` unchanged until
    /// `PrefixFamily::drain` or a later forward pass flushes the stream.
    fn queue_async_page_write(&self, page: u32, byte: u8) {
        let range = DeviceRange { addr: self.page_row(page, 0).addr, bytes: ROWS * ROW };
        self.queue.borrow_mut().push(Op::Write(range, vec![byte; ROWS * ROW]));
    }
    /// Prefill `tokens[p.len..]` after checking the whole context and the stand-in for masked
    /// rows (page 0 row 0); returns a logit row.
    fn forward(&self, p: &mut Placement, tokens: &[u32]) -> Result<Vec<f32>, String> {
        self.flush();
        let mut mem = self.mem.borrow_mut();
        if mem.read_device(self.page_row(0, 0))[7] == POISON {
            return Err("the stand-in for masked rows (page 0 row 0) holds mark bytes".into());
        }
        for r in 0..p.len {
            let page = p.pages[r / ROWS];
            if mem.read_device(self.page_row(page, r % ROWS)) != self.page_value(&tokens[..=r]) {
                return Err(format!("page row {r} differs"));
            }
        }
        for r in p.len.saturating_sub(WINDOW).max(p.ring_from)..p.len {
            if mem.read_device(self.ring_row(p.ring, r)) != value(2, &tokens[..=r]) {
                return Err(format!("ring row {r} differs"));
            }
        }
        for r in p.len..tokens.len() {
            let page = *p.pages.get(r / ROWS).ok_or("past the placement")?;
            mem.write_device(self.page_row(page, r % ROWS), &self.page_value(&tokens[..=r]));
            mem.write_device(self.ring_row(p.ring, r), &value(2, &tokens[..=r]));
        }
        p.len = tokens.len();
        let v = u64::from_le_bytes(value(3, tokens));
        Ok((0..8).map(|i| ((v >> (i * 8)) & 0xff) as f32).collect())
    }
}

impl PrefixFamily for Fake {
    type Placement = Placement;
    fn write_frontier(&self, len: usize) -> usize {
        len.saturating_sub(self.writable_lag)
    }
    fn record_format(&self) -> cuteafd_core::PrefixIdentity {
        self.record_format.get()
    }
    fn layout(&self) -> FamilyLayout {
        Fake::layout(self)
    }
    fn kv_tier_spec(&self) -> FamilyKvTierSpec {
        let l = Fake::layout(self);
        FamilyKvTierSpec::test_only("test_fake", l.page_rows, l.mark_bytes > 0, l.page_owners == PageOwners::Parity, l.draft_bytes > 0 || l.draft_page_bytes > 0)
    }
    fn discard(&self, placement: &mut Placement) -> Result<(), BoxError> {
        if self.fail_discard.get() { return Err("injected discard failure".into()); }
        if let Some(draft) = self.draft.borrow_mut().as_mut() {
            if let Some(binding) = draft.bindings[placement.ring].take() { draft.pool.release(binding)?; }
        }
        Ok(())
    }
    fn quarantine_draft_pages(&self, placement: &Placement) {
        if let Some(draft) = self.draft.borrow_mut().as_mut() {
            if let Some(binding) = draft.bindings[placement.ring] { draft.pool.quarantine(binding).unwrap(); }
        }
    }
    fn admit_draft_pages(&self, placement: &mut Placement, capacity: usize) -> Result<(), BoxError> {
        let mut draft = self.draft.borrow_mut();
        let Some(draft) = draft.as_mut() else { return Ok(()) };
        let binding = match draft.bindings[placement.ring] {
            Some(binding) => binding,
            None => {
                let binding = draft.pool.bind(placement.ring, placement.len)?;
                draft.bindings[placement.ring] = Some(binding);
                binding
            }
        };
        draft.pool.admit(binding, capacity, 8)?;
        if self.fail_draft_admission.get() {
            let (_, end) = draft.pool.frontier(binding)?;
            draft.pool.reserve(binding, end, 64)?;
            return Err("injected failure after provisional draft allocation".into());
        }
        Ok(())
    }
    fn draft_pages_valid(&self, attachment: &DraftPageAttachment) -> bool {
        self.draft.borrow().as_ref().is_some_and(|d| d.pool.check_attachment(attachment).is_ok())
    }
    fn draft_pages_revocable(&self, attachment: &DraftPageAttachment) -> bool {
        self.draft.borrow().as_ref().is_some_and(|d| d.pool.snapshot_revocable(attachment.snapshot))
    }
    fn retain_draft_pages(&self, attachment: &DraftPageAttachment) -> Result<(), BoxError> {
        self.draft.borrow_mut().as_mut().ok_or("missing draft pool")?.pool.retain_snapshot(attachment.snapshot)?;
        Ok(())
    }
    fn capture_draft_pages(&self, placement: &Placement, len: usize) -> Result<Option<DraftPageAttachment>, BoxError> {
        let mut draft = self.draft.borrow_mut();
        let Some(draft) = draft.as_mut() else { return Ok(None) };
        let binding = draft.bindings[placement.ring].ok_or("missing draft binding")?;
        assert_eq!(draft.pool.frontier(binding)?.1, len);
        let (snapshot, copies) = draft.pool.capture_writable(binding, self.write_frontier(len))?;
        self.draft_copies(copies);
        Ok(Some(draft.pool.attachment(snapshot)?))
    }
    fn release_draft_pages(&self, attachment: &DraftPageAttachment) -> Result<(), BoxError> {
        let mut draft = self.draft.borrow_mut();
        let draft = draft.as_mut().ok_or("missing draft pool")?;
        draft.pool.check_attachment(attachment)?;
        draft.pool.release_snapshot(attachment.snapshot)?;
        Ok(())
    }
    fn restore_draft_pages(&self, attachment: Option<&DraftPageAttachment>, placement: &mut Placement,
        frontier: usize) -> Result<(), BoxError> {
        let mut draft = self.draft.borrow_mut();
        let Some(draft) = draft.as_mut() else { return Ok(()) };
        if let Some(old) = draft.bindings[placement.ring].take() { draft.pool.release(old)?; }
        let binding = if let Some(attachment) = attachment {
            draft.pool.check_attachment(attachment)?;
            draft.pool.pin_snapshot(attachment.snapshot)?;
            let (binding, copies) = match draft.pool.restore_writable(placement.ring, attachment.snapshot,
                frontier, self.write_frontier(frontier)) {
                Ok(restored) => restored,
                Err(error) => { draft.pool.unpin_snapshot(attachment.snapshot)?; return Err(error.into()); }
            };
            self.draft_copies(copies);
            self.flush();
            draft.pool.unpin_snapshot(attachment.snapshot)?;
            binding
        } else { draft.pool.bind(placement.ring, frontier)? };
        draft.bindings[placement.ring] = Some(binding);
        Ok(())
    }
    fn promote_draft_pages(&self, saved: &DraftPageAttachment) -> Result<DraftPageAttachment, BoxError> {
        Ok(self.draft.borrow_mut().as_mut().ok_or("missing draft pool")?.pool.promote(saved)?)
    }
    fn draft_page_segments(&self, page: DraftPageId) -> Vec<DeviceRange> { vec![self.draft_range(page.index)] }
    fn pages<'p>(&self, placement: &'p Placement) -> &'p [u32] {
        &placement.pages
    }
    fn extend_pages(&self, placement: &mut Placement, pages: &[u32]) -> Result<(), BoxError> {
        placement.pages.extend_from_slice(pages);
        Ok(())
    }
    fn commit_point(&self, placement: &Placement) -> usize {
        placement.len
    }
    fn capture_reach(&self) -> usize {
        RING - WINDOW
    }
    fn capture(&self, slot: MarkSlot, p: &Placement, len: usize) -> Result<(), BoxError> {
        for (i, r) in Fake::mark_window(p, len)?.enumerate() {
            self.queue.borrow_mut().push(Op::Copy(self.ring_row(p.ring, r), self.slot_row(slot, i)));
        }
        Ok(())
    }
    fn capture_pages(&self, pages: &[u32], p: &Placement, len: usize) -> Result<(), BoxError> {
        assert!(self.pooled, "pool-page capture of an arena family");
        for (i, r) in Fake::mark_window(p, len)?.enumerate() {
            self.queue.borrow_mut().push(Op::Copy(self.ring_row(p.ring, r), self.mark_row(pages, i)));
        }
        Ok(())
    }
    fn restore_pages(&self, pages: &[u32], p: &mut Placement, len: usize) -> Result<(), BoxError> {
        assert!(self.pooled, "pool-page restore of an arena family");
        if self.fail_restore.get() {
            return Err("injected restore failure".into());
        }
        for (i, r) in (len.saturating_sub(WINDOW)..len).enumerate() {
            self.queue.borrow_mut().push(Op::Copy(self.mark_row(pages, i), self.ring_row(p.ring, r)));
        }
        p.len = len;
        Ok(())
    }
    fn mark_page_segments(&self, pages: &[u32]) -> Result<Vec<DeviceRange>, BoxError> {
        Ok((0..WINDOW).map(|i| self.mark_row(pages, i)).collect())
    }
    fn restore(&self, mark: Option<MarkSlot>, p: &mut Placement, len: usize) -> Result<(), BoxError> {
        if self.fail_restore.get() {
            return Err("injected restore failure".into());
        }
        let Some(slot) = mark else {
            // Partial hit: the ring starts empty here and the replayed rows rebuild it.
            p.len = len;
            p.ring_from = len;
            return Ok(());
        };
        let first = len.saturating_sub(WINDOW);
        for (i, r) in (first..len).enumerate() {
            self.queue.borrow_mut().push(Op::Copy(self.slot_row(slot, i), self.ring_row(p.ring, r)));
        }
        p.len = len;
        Ok(())
    }
    fn copy_rows(&self, copy: TailCopy) -> Result<(), BoxError> {
        if self.fail_copy.get() { return Err("injected copy failure".into()); }
        for row in 0..copy.rows {
            self.queue.borrow_mut().push(Op::Copy(self.page_row(copy.from, row), self.page_row(copy.to, row)));
        }
        Ok(())
    }
    fn drain(&self) -> Result<(), BoxError> {
        self.drains.set(self.drains.get() + 1);
        if self.fail_drain.get() { return Err("injected drain failure".into()); }
        self.flush();
        Ok(())
    }
    fn page_segments(&self, page: u32) -> Vec<DeviceRange> {
        vec![DeviceRange { addr: self.page_row(page, 0).addr, bytes: ROWS * ROW }]
    }
    fn mark_segments(&self, slot: MarkSlot) -> Vec<DeviceRange> {
        vec![DeviceRange { addr: self.slot_row(slot, 0).addr, bytes: self.layout().mark_bytes }]
    }
    fn draft_mark_segments(&self, slot: MarkSlot) -> Option<Vec<DeviceRange>> {
        self.split_mark.then(|| vec![DeviceRange { addr: self.slot_row(slot, WINDOW / 2).addr, bytes: WINDOW * ROW / 2 }])
    }
    fn host_tail(&self) -> Vec<DeviceRange> {
        if self.markless { vec![DeviceRange { addr: self.slot_row(MarkSlot(0), 0).addr, bytes: 1 }] } else { Vec::new() }
    }
}

fn config(entries: usize, slots: usize) -> PrefixConfig {
    PrefixConfig { entries, mark_slots: slots, keep_logits: true, min_tokens: 1 }
}

fn cache(fake: &Fake, entries: usize, host_bytes: u64) -> PrefixCache<Shared> {
    let host = HostConfig { bytes: host_bytes, chunk_bytes: 1 << 16, min_tokens: 1, ..HostConfig::default() };
    PrefixCache::new(fake.layout(), config(entries, fake.slots), Some((host, Shared(fake.mem.clone())))).unwrap()
}

#[test]
fn serving_stats_keep_counters_live_while_sampling_only_occupancy_walks() {
    let fake = Fake::new(32, 2, 8);
    let mut cache = cache(&fake, 8, 0);
    assert_eq!(cache.serving_stats(), cache.stats());
    let tokens = vec![1, 2, 3, 4, 5, 6, 7, 8];
    let mut p = cache.admit_cold(&fake, tokens.len(), tokens.len(), |pages| Placement {
        pages, ring: 0, len: 0, ring_from: 0 }).unwrap().placement;
    let logits = fake.forward(&mut p, &tokens).unwrap();
    cache.capture(&fake, SnapshotKind::Prompt, &tokens, &p, After::from_logits(&logits, true)).unwrap();
    cache.tick();
    let sampled = cache.serving_stats();
    let exact = cache.stats();
    assert_eq!(sampled.captures_prompt, exact.captures_prompt);
    assert_eq!(sampled.entries_prompt, exact.entries_prompt);
    assert_eq!(sampled.pages_free, exact.pages_free);
    assert_eq!(sampled.marks_in_use, exact.marks_in_use);
    assert_eq!(sampled.pages_retained, 0, "detail is cached inside one second");
    assert!(exact.pages_retained > 0);
    // The request retires within the sample interval, then the scheduler parks.
    cache.release(&fake, &p.pages).unwrap();
    cache.refresh_serving_stats();
    assert_eq!(cache.serving_stats(), cache.stats(), "final idle publication is exact");
    assert_eq!(cache.serving_stats().pages_retained, cache.pool().capacity() - cache.pool().free());
}

#[test]
fn extending_a_live_placement_waits_instead_of_failing_and_counts_snapshot_pages() {
    let fake = Fake::new(8, 2, 4);
    let mut cache = cache(&fake, 0, 0);
    let placement = |pages| Placement { pages, ring: 0, len: 0, ring_from: 0 };
    let mut a = cache.admit_cold(&fake, 1, 1, placement).unwrap().placement;
    let b = cache.admit_cold(&fake, 1, 1, placement).unwrap().placement;
    let rows = cache.pool().page_rows();
    assert_eq!((cache.room(&fake).total(), cache.settled()), (6, true));
    assert!(cache.extend(&fake, &mut a, 7 * rows).unwrap());
    assert_eq!((a.pages.len(), cache.room(&fake).total()), (7, 0));
    assert!(!cache.extend(&fake, &mut a, 8 * rows).unwrap(), "no page: the request waits");
    assert_eq!(a.pages.len(), 7);
    assert!(cache.extend(&fake, &mut a, 3 * rows).unwrap(), "already reserved");
    cache.release(&fake, &b.pages).unwrap();
    assert!(cache.extend(&fake, &mut a, 8 * rows).unwrap());
    cache.release(&fake, &a.pages).unwrap();
    assert_eq!(cache.pool().free(), 8);
}

#[test]
fn growing_live_leases_is_atomic_and_never_evicts_live_pages() {
    let fake = Fake::new(8, 2, 4);
    let mut cache = cache(&fake, 0, 0);
    let placement = |pages| Placement { pages, ring: 0, len: 0, ring_from: 0 };
    let mut a = cache.admit_cold(&fake, 1, 1, placement).unwrap().placement.pages;
    let b = cache.admit_cold(&fake, 1, 1, placement).unwrap().placement.pages;
    let rows = cache.pool().page_rows();
    cache.grow(&fake, &mut a, 7 * rows).unwrap();
    assert_eq!(a.len(), 7);
    let before = a.clone();
    assert!(cache.grow(&fake, &mut a, 8 * rows).is_err());
    assert_eq!(a, before);
    assert_eq!(cache.pool().refs(b[0]), 1);
    cache.release(&fake, &b).unwrap();
    cache.grow(&fake, &mut a, 8 * rows).unwrap();
    assert_eq!(a.len(), 8);
    cache.release(&fake, &a).unwrap();
    assert_eq!(cache.pool().free(), 8);
}

/// One request through the cache: admit, prefill the rest, capture its prompt, then optionally
/// "decode" `generated` tokens and capture a turn. Returns (resume, final tokens, placement).
fn serve(cache: &mut PrefixCache<Shared>, fake: &Fake, ring: usize, prompt: &[u32], generated: &[u32],
    capacity: usize) -> (usize, Vec<u32>, Placement) {
    serve_with(cache, fake, ring, prompt, generated, capacity)
}

fn serve_with<E: CopyEngine>(cache: &mut PrefixCache<E>, fake: &Fake, ring: usize, prompt: &[u32], generated: &[u32],
    capacity: usize) -> (usize, Vec<u32>, Placement) {
    let admitted = cache.admit(fake, prompt, capacity, false, |pages| Placement { pages, ring, len: 0, ring_from: 0 }).unwrap();
    let mut placement = admitted.placement;
    assert_eq!(placement.len, admitted.resume);
    let logits = if admitted.resume == prompt.len() {
        admitted.after.expect("exact-length hit brings its first token").logits.unwrap().to_vec()
    } else {
        let logits = fake.forward(&mut placement, prompt).unwrap();
        cache.capture(fake, SnapshotKind::Prompt, prompt, &placement, After::from_logits(&logits, true)).unwrap();
        logits
    };
    assert_eq!(logits.len(), 8);
    let mut tokens = prompt.to_vec();
    if !generated.is_empty() {
        tokens.extend_from_slice(generated);
        let logits = fake.forward(&mut placement, &tokens).unwrap();
        cache.capture(fake, SnapshotKind::Turn, &tokens, &placement, After::from_logits(&logits, true)).unwrap();
    }
    (admitted.resume, tokens, placement)
}

fn seq(base: u32, n: usize) -> Vec<u32> {
    (0..n as u32).map(|i| base + i).collect()
}

#[test]
fn kv_pressure_delays_a_second_job_and_keeps_active_state_and_host_prefix_exact() {
    let fake = Fake::new(4, 2, 4);
    let mut cache = cache(&fake, 2, 1 << 20);
    let prompt = seq(100, 8);
    let (_, original, mut first) = serve(&mut cache, &fake, 0, &prompt, &[], 12);
    fake.mem.borrow_mut().advance(10_000_000);
    cache.tick();
    let second_prompt = seq(1000, 8);
    let error = match cache.admit(&fake, &second_prompt, 12, false,
        |pages| Placement { pages, ring: 1, len: 0, ring_from: 0 }) {
        Err(error) => error,
        Ok(_) => panic!("both three-page requests cannot fit in four pages"),
    };
    let mut waiter = DeferredAdmission::default();
    waiter.defer(second_prompt, &error, true, cache.pool().release_epoch()).unwrap();
    assert!(matches!(waiter.poll(cache.pool().free(), cache.pool().release_epoch(), true, |_| false), AdmissionPoll::Blocked));
    // Failed admission may evict inactive snapshots to RAM, but may never
    // overwrite the running request's page rows or positional ring.
    let mut longer = original.clone();
    longer.push(900);
    fake.forward(&mut first, &longer).unwrap();
    cache.release(&fake, &first.pages).unwrap();
    let AdmissionPoll::Ready(second_prompt) = waiter.poll(cache.pool().free(), cache.pool().release_epoch(), false, |_| false) else {
        panic!("released running request must unblock admission");
    };
    let (_, _, second) = serve(&mut cache, &fake, 1, &second_prompt, &[], 12);
    cache.release(&fake, &second.pages).unwrap();
    fake.mem.borrow_mut().advance(10_000_000);
    cache.tick();
    let admitted = cache.admit(&fake, &original, 12, false,
        |pages| Placement { pages, ring: 0, len: 0, ring_from: 0 }).unwrap();
    assert_eq!(admitted.resume, original.len(), "pressure preserves a reusable host prefix");
    assert!(admitted.source.unwrap().host);
    let mut restored = admitted.placement;
    // Every prior KV and ring row is checked before extending the prefix.
    fake.forward(&mut restored, &longer).unwrap();
    cache.release(&fake, &restored.pages).unwrap();
    cache.clear(&fake).unwrap();
    assert_eq!(cache.pool().free(), 4);
    assert_eq!(cache.arena().in_use(), 0);
}

#[test]
fn completed_retained_pages_unblock_admission_while_another_request_is_running() {
    let fake = Fake::new(6, 3, 6);
    let mut cache = cache(&fake, 2, 0);
    let (_, first_tokens, first) = serve(&mut cache, &fake, 0, &seq(100, 12), &[], 12);
    let (_, second_tokens, mut second) = serve(&mut cache, &fake, 1, &seq(1000, 8), &[], 8);
    let third_tokens = seq(2000, 12);
    let error = match cache.admit(&fake, &third_tokens, 12, false,
        |pages| Placement { pages, ring: 2, len: 0, ring_from: 0 }) {
        Err(error) => error,
        Ok(_) => panic!("three running placements need eight pages, but the arena holds six"),
    };
    let mut waiter = DeferredAdmission::default();
    waiter.defer(third_tokens, &error, true, cache.pool().release_epoch()).unwrap();
    assert_eq!(cache.pool().free(), 1);
    // Completion retains all of the first placement's pages. Dropping the
    // active references makes that snapshot evictable, without freeing any
    // physical page; the unrelated second request still runs.
    cache.capture(&fake, SnapshotKind::Turn, &first_tokens, &first, After::default()).unwrap();
    let free_before = cache.pool().free();
    cache.release(&fake, &first.pages).unwrap();
    assert_eq!(cache.pool().free(), free_before);
    let AdmissionPoll::Ready(third_tokens) = waiter.poll(cache.pool().free(), cache.pool().release_epoch(), true, |_| false) else {
        panic!("retained completed pages must not stall the FIFO until every other request finishes");
    };
    let admitted = cache.admit(&fake, &third_tokens, 12, false,
        |pages| Placement { pages, ring: 2, len: 0, ring_from: 0 }).unwrap();
    let mut third = admitted.placement;
    fake.forward(&mut third, &third_tokens).unwrap();
    fake.forward(&mut second, &second_tokens).unwrap();
    cache.release(&fake, &second.pages).unwrap();
    cache.release(&fake, &third.pages).unwrap();
    cache.clear(&fake).unwrap();
    assert_eq!(cache.pool().free(), 6);
    assert_eq!(cache.arena().in_use(), 0);
}

#[test]
fn prompt_repeat_is_an_exact_hit_with_its_logits_and_no_forward() {
    let fake = Fake::new(64, 4, 8);
    let mut cache = cache(&fake, 4, 0);
    let prompt = seq(100, 50);
    let (resume, _, a) = serve(&mut cache, &fake, 0, &prompt, &[], 64);
    assert_eq!(resume, 0);
    let (resume, _, mut b) = serve(&mut cache, &fake, 1, &prompt, &[], 64);
    assert_eq!(resume, 50);
    // B continues exactly as a straight prefill would (the forward checks every context row).
    let mut longer = prompt.clone();
    longer.extend(seq(900, 9));
    fake.forward(&mut b, &longer).unwrap();
    let stats = cache.stats();
    assert_eq!((stats.hits, stats.exact_hits, stats.hit_tokens, stats.cow_copies), (1, 1, 50, 1));
    cache.release(&fake, &a.pages).unwrap();
    cache.release(&fake, &b.pages).unwrap();
    cache.clear(&fake).unwrap();
    assert_eq!(cache.pool().free(), 64);
    assert_eq!(cache.arena().in_use(), 0);
}

#[test]
fn eight_active_sequences_need_only_four_retained_marks_for_exact_restores() {
    let slots = 4; // Capacity-constrained placement retains four complete TP2 marks.
    let fake = Fake::new(128, 8, slots);
    let mut cache = cache(&fake, 20, 0);
    let mut active = Vec::new();
    for ring in 0..8 {
        let prompt = seq(100 + ring as u32 * 100, 12);
        let (_, _, placement) = serve(&mut cache, &fake, ring, &prompt, &[], 16);
        active.push((prompt, placement));
        assert!(cache.arena().in_use() <= 4);
    }
    assert_eq!(cache.arena().in_use(), 4);
    // Retention pressure does not change any running sequence's recurrent state.
    for (tokens, placement) in &mut active {
        tokens.push(900);
        fake.forward(placement, tokens).unwrap();
    }
    let prompt = &active[7].0[..12];
    let admitted = cache.admit(&fake, prompt, 16, false,
        |pages| Placement { pages, ring: 0, len: 0, ring_from: 0 }).unwrap();
    assert_eq!(admitted.resume, 12);
    let mut restored = admitted.placement;
    let mut longer = prompt.to_vec();
    longer.push(901);
    fake.forward(&mut restored, &longer).unwrap();
    cache.release(&fake, &restored.pages).unwrap();
    for (_, placement) in active { cache.release(&fake, &placement.pages).unwrap(); }
    cache.clear(&fake).unwrap();
    assert_eq!(cache.pool().free(), 128);
    assert_eq!(cache.arena().in_use(), 0);
}

#[test]
fn a_single_mark_drains_queued_restore_before_reuse_under_capture_pressure() {
    let fake = Fake::new(64, 3, 1);
    let mut cache = cache(&fake, 20, 0);
    let first = seq(100, 12);
    let (_, _, original) = serve(&mut cache, &fake, 0, &first, &[], 16);
    cache.release(&fake, &original.pages).unwrap();
    let next = seq(500, 12);
    let mut writer = cache.admit(&fake, &next, 16, false,
        |pages| Placement { pages, ring: 2, len: 0, ring_from: 0 }).unwrap().placement;
    let logits = fake.forward(&mut writer, &next).unwrap();
    let admitted = cache.admit(&fake, &first, 16, false,
        |pages| Placement { pages, ring: 1, len: 0, ring_from: 0 }).unwrap();
    assert_eq!(admitted.resume, first.len());
    assert!(!fake.queue.borrow().is_empty(), "restore is still queued");
    let before = fake.drains.get();
    assert!(cache.capture(&fake, SnapshotKind::Prompt, &next, &writer,
        After::from_logits(&logits, true)).unwrap());
    assert!(fake.drains.get() > before, "old mark readers drain before slot reuse");
    let mut restored = admitted.placement;
    let mut longer = first;
    longer.push(900);
    fake.forward(&mut restored, &longer).unwrap();
    fake.forward(&mut writer, &next).unwrap();
    cache.release(&fake, &restored.pages).unwrap();
    cache.release(&fake, &writer.pages).unwrap();
    cache.clear(&fake).unwrap();
    assert_eq!(cache.pool().free(), 64);
    assert_eq!(cache.arena().in_use(), 0);
}

#[test]
fn zero_mark_budget_skips_capture_without_changing_active_state() {
    let fake = Fake::new(16, 1, 0);
    let mut cache = cache(&fake, 20, 0);
    let prompt = seq(100, 12);
    let mut placement = cache.admit(&fake, &prompt, 16, false,
        |pages| Placement { pages, ring: 0, len: 0, ring_from: 0 }).unwrap().placement;
    let logits = fake.forward(&mut placement, &prompt).unwrap();
    assert!(!cache.capture(&fake, SnapshotKind::Prompt, &prompt, &placement,
        After::from_logits(&logits, true)).unwrap());
    assert_eq!(cache.stats().capture_skips, 1);
    let mut longer = prompt;
    longer.push(900);
    fake.forward(&mut placement, &longer).unwrap();
    cache.release(&fake, &placement.pages).unwrap();
    cache.clear(&fake).unwrap();
    assert_eq!(cache.pool().free(), 16);
    assert_eq!(cache.arena().in_use(), 0);
}

/// #419 (GLM 5.3 BMS): a snapshot ending inside a BMS open page (100 = 64 + 36 rows) whose
/// mark does not carry the page's staged rows is reused only up to the sealed boundary. The
/// reported hit is the 64 rows really reused, the 36-row tail is recomputed, and the next
/// request appending past it sees every context row exactly (the forward checks each one).
/// With the staging carried, or without BMS pages, the exact frontier is reused whole.
#[test]
fn bms_hits_without_carried_staging_resume_at_the_last_sealed_page() {
    let seal = cuteafd_core::KV_BMS_SEAL_ROWS;
    let prompt = seq(100, seal + 36);
    for (open_page, rule, want) in [
        (OpenPageRows::NotCarried, ReuseRule::paged(ROWS), seal),
        (OpenPageRows::CarriedByMark, ReuseRule::paged(ROWS), prompt.len()),
        (OpenPageRows::NoBmsPages, ReuseRule::paged(ROWS), prompt.len()),
        // A rule without partial reuse cannot resume short of the frontier: no reuse at all.
        (OpenPageRows::NotCarried, ReuseRule::EXACT, 0),
        (OpenPageRows::CarriedByMark, ReuseRule::EXACT, prompt.len()),
    ] {
        let mut fake = Fake::new(96, 4, 8);
        fake.rule = rule;
        fake.open_page = open_page;
        let mut cache = cache(&fake, 4, 0);
        let (resume, _, a) = serve(&mut cache, &fake, 0, &prompt, &[], 160);
        assert_eq!(resume, 0);
        let (resume, _, mut b) = serve(&mut cache, &fake, 1, &prompt, &[], 160);
        assert_eq!(resume, want, "{open_page:?} {rule:?}");
        assert_eq!(cache.stats().hit_tokens, want as u64, "{open_page:?} {rule:?}: the reported hit is the reuse");
        // The next request appends and the rows it reads back are the straight prefill's.
        let mut longer = prompt.clone();
        longer.extend(seq(900, 40));
        fake.forward(&mut b, &longer).unwrap();
        cache.release(&fake, &a.pages).unwrap();
        cache.release(&fake, &b.pages).unwrap();
        cache.clear(&fake).unwrap();
        assert_eq!(cache.pool().free(), 96);
    }
    // A frontier on a sealed boundary is whole under every declaration.
    for open_page in [OpenPageRows::NotCarried, OpenPageRows::CarriedByMark, OpenPageRows::NoBmsPages] {
        assert_eq!(open_page.rule(ReuseRule::EXACT).skipped(2 * seal, 2 * seal), 2 * seal);
        assert_eq!(open_page.rule(ReuseRule::paged(seal)).skipped(2 * seal + 36, 2 * seal + 36),
            if open_page == OpenPageRows::NotCarried { 2 * seal } else { 2 * seal + 36 });
        assert_eq!(open_page.restores_at(2 * seal + 36, true), open_page != OpenPageRows::NotCarried);
        assert_eq!(open_page.restores_at(2 * seal + 36, false), open_page == OpenPageRows::NoBmsPages);
        assert!(open_page.restores_at(2 * seal, false));
    }
}

/// #1484 N4: a snapshot evicted to the host tier and promoted back is held to the sealed page
/// under `NotCarried` exactly as on the device (64 of 100 rows, the tail recomputed), and whole
/// when the mark carries the open page.
#[test]
fn bms_host_promotions_without_carried_staging_resume_at_the_last_sealed_page() {
    let seal = cuteafd_core::KV_BMS_SEAL_ROWS;
    let prompt = seq(100, seal + 36);
    for (open_page, want) in [(OpenPageRows::NotCarried, seal), (OpenPageRows::CarriedByMark, prompt.len())] {
        let mut fake = Fake::new(96, 4, 8);
        fake.rule = ReuseRule::paged(ROWS);
        fake.open_page = open_page;
        let mut cache = cache(&fake, 8, 1 << 20);
        let (resume, _, p) = serve(&mut cache, &fake, 0, &prompt, &[], 160);
        assert_eq!(resume, 0);
        fake.mem.borrow_mut().advance(10_000_000);
        cache.tick();
        cache.release(&fake, &p.pages).unwrap();
        assert_eq!(cache.stats().host.unwrap().stores_completed, 1);
        cache.clear(&fake).unwrap();
        assert_eq!(cache.pool().free(), 96);
        let mut next = prompt.clone();
        next.extend(seq(3000, 5));
        assert_eq!(cache.peek(&next, false), want, "{open_page:?}");
        let (resume, _, mut q) = serve(&mut cache, &fake, 1, &next, &[], 160);
        assert_eq!(resume, want, "{open_page:?}");
        let stats = cache.stats();
        assert_eq!((stats.host_promotions, stats.host.unwrap().restores, stats.restore_failures), (1, 1, 0), "{open_page:?}");
        assert_eq!(stats.hit_tokens, want as u64);
        let mut longer = next.clone();
        longer.push(7);
        fake.forward(&mut q, &longer).unwrap();
        cache.release(&fake, &q.pages).unwrap();
        cache.clear(&fake).unwrap();
        assert_eq!(cache.pool().free(), 96);
    }
}

#[test]
fn a_turn_snapshot_serves_the_next_turn_and_the_writer_keeps_its_own_tail() {
    let fake = Fake::new(64, 4, 8);
    let mut cache = cache(&fake, 4, 0);
    let prompt = seq(100, 30);
    let (_, turn, mut a) = serve(&mut cache, &fake, 0, &prompt, &seq(500, 13), 80);
    // The writer keeps decoding past its turn snapshot (43 rows: page 10 is partial and copied).
    let mut more = turn.clone();
    more.extend(seq(700, 7));
    fake.forward(&mut a, &more).unwrap();
    // The next turn re-sends the whole conversation plus a new user message.
    let mut next = turn.clone();
    next.extend(seq(800, 11));
    let (resume, _, mut b) = serve(&mut cache, &fake, 1, &next, &[], 80);
    assert_eq!(resume, turn.len());
    let mut after = next.clone();
    after.push(1);
    fake.forward(&mut b, &after).unwrap();
    // The writer's rows past the snapshot are untouched by B.
    fake.forward(&mut a, &more).unwrap();
    // A prefix of the snapshot is not an exact frontier: MiMo-style families reuse no partial match.
    let mut partial = turn[..35].to_vec();
    partial.push(4242);
    let (resume, _, c) = serve(&mut cache, &fake, 2, &partial, &[], 80);
    assert_eq!(resume, prompt.len(), "the prompt snapshot is the exact ancestor");
    for p in [a, b, c] {
        cache.release(&fake, &p.pages).unwrap();
    }
    cache.clear(&fake).unwrap();
    assert_eq!(cache.pool().free(), 64);
}

#[test]
fn a_parked_prefill_without_logits_gives_way_to_a_shorter_snapshot() {
    let fake = Fake::new(64, 4, 8);
    let mut cache = cache(&fake, 4, 0);
    let prompt = seq(100, 40);
    let (_, _, a) = serve(&mut cache, &fake, 0, &prompt[..20], &[], 64);
    // A prefill of the whole prompt is cancelled at a chunk boundary (32 rows): parked.
    let mut admitted = cache.admit(&fake, &prompt, 64, false, |pages| Placement { pages, ring: 1, len: 0, ring_from: 0 }).unwrap();
    assert_eq!(admitted.resume, 20);
    fake.forward(&mut admitted.placement, &prompt[..32]).unwrap();
    assert!(cache.park(&fake, &prompt[..32], &admitted.placement).unwrap());
    cache.release(&fake, &admitted.placement.pages).unwrap();
    // The retry resumes at the parked boundary.
    let (resume, _, b) = serve(&mut cache, &fake, 1, &prompt, &[], 64);
    assert_eq!(resume, 32);
    // A request of exactly the parked tokens cannot take its first token from the parked
    // snapshot (no logits), so it resumes from the 20-token prompt snapshot instead.
    let admitted = cache.admit(&fake, &prompt[..32], 64, false, |pages| Placement { pages, ring: 2, len: 0, ring_from: 0 }).unwrap();
    assert_eq!((admitted.resume, admitted.after.is_none()), (20, true));
    assert_eq!(cache.stats().parked, 1);
    for pages in [a.pages, b.pages, admitted.placement.pages] {
        cache.release(&fake, &pages).unwrap();
    }
}

#[test]
fn eviction_is_least_recent_prompt_first_and_admission_makes_room() {
    // 20 pages: a 30-token request takes 8, its snapshot shares 7 of them and copies 1.
    let fake = Fake::new(20, 4, 8);
    let mut cache = cache(&fake, 8, 0);
    let (_, _, a) = serve(&mut cache, &fake, 0, &seq(100, 30), &[], 30);
    cache.release(&fake, &a.pages).unwrap();
    let (_, _, b) = serve(&mut cache, &fake, 1, &seq(200, 30), &[], 30);
    cache.release(&fake, &b.pages).unwrap();
    assert_eq!(cache.stats().entries_prompt, 2);
    // Touch A's snapshot so B's is the least recently used.
    let (resume, _, a2) = serve(&mut cache, &fake, 0, &seq(100, 30), &[], 30);
    assert_eq!(resume, 30);
    cache.release(&fake, &a2.pages).unwrap();
    // A third conversation needs room: B's snapshot goes, A's stays.
    let (_, _, c) = serve(&mut cache, &fake, 2, &seq(300, 40), &[], 40);
    assert!(cache.stats().evictions >= 1);
    let (resume, _, a3) = serve(&mut cache, &fake, 0, &seq(100, 30), &[], 30);
    assert_eq!(resume, 30);
    cache.release(&fake, &a3.pages).unwrap();
    let (resume, _, b2) = serve(&mut cache, &fake, 1, &seq(200, 30), &[], 30);
    assert_eq!(resume, 0);
    for pages in [c.pages, b2.pages] {
        cache.release(&fake, &pages).unwrap();
    }
    cache.clear(&fake).unwrap();
    assert_eq!(cache.pool().free(), 20);
}

/// One request of a conversation, finished and released; what it resumed from.
fn ask(cache: &mut PrefixCache<Shared>, fake: &Fake, prompt: &[u32], answer: &[u32]) -> usize {
    let (resume, _, p) = serve(cache, fake, 0, prompt, answer, prompt.len() + answer.len());
    cache.release(fake, &p.pages).unwrap();
    resume
}

#[test]
fn older_turns_and_the_unused_half_of_a_pair_go_before_what_a_conversation_needs() {
    let (first, second, answer) = (seq(100, 20), seq(200, 20), seq(1000, 10));
    let fake = Fake::new(256, 4, 4);
    // Clients that leave the reasoning out go on from their prompts.
    let mut kept = cache(&fake, 4, 0);
    ask(&mut kept, &fake, &first, &answer);
    ask(&mut kept, &fake, &second, &answer);
    let next = [&first[..], &seq(2000, 5)].concat();
    assert_eq!(ask(&mut kept, &fake, &next, &answer), 20);
    let next = [&second[..], &seq(2000, 5)].concat();
    assert_eq!(ask(&mut kept, &fake, &next, &answer), 20, "the second conversation kept its prompt, not its answer");
    kept.clear(&fake).unwrap();
    // One that sends it back goes on from its answers.
    let mut kept = patient(&fake, 4, 0);
    ask(&mut kept, &fake, &first, &answer);
    let next = [&first[..], &answer, &seq(2000, 5)].concat();
    assert_eq!(ask(&mut kept, &fake, &next, &answer), 30);
    for base in [300, 400, 500] { ask(&mut kept, &fake, &seq(base, 20), &[]); }
    let next = [&next[..], &answer, &seq(2000, 5)].concat();
    assert_eq!(ask(&mut kept, &fake, &next, &[]), 45, "its last answer outlived its prompts");
}

/// A cache whose follow-ups so far came at once, with `over` conversations that ended.
fn used(fake: &Fake, places: usize, over: u32) -> PrefixCache<Shared> {
    let mut cache = cache(fake, places, 0);
    ask(&mut cache, fake, &seq(5000, 20), &[]);
    assert_eq!(ask(&mut cache, fake, &[seq(5000, 20), seq(2000, 5)].concat(), &[]), 20);
    for i in 0..over { ask(&mut cache, fake, &seq(6000 + 100 * i, 20), &[]); }
    cache
}

/// A cache where a conversation came back late, so that idle marks look alive.
fn patient(fake: &Fake, places: usize, host_bytes: u64) -> PrefixCache<Shared> {
    let mut cache = cache(fake, places, host_bytes);
    for i in 0..2 * places as u32 - 1 { ask(&mut cache, fake, &seq(5000 + 100 * i, 20), &[]); }
    ask(&mut cache, fake, &[seq(5000, 20), seq(2000, 5)].concat(), &[]);
    cache.clear(fake).unwrap();
    cache
}

#[test]
fn finished_conversations_go_before_the_answer_of_a_live_one() {
    let fake = Fake::new(256, 4, 6);
    let mut cache = used(&fake, 6, 4);
    let mut prompts = [seq(100, 20), seq(200, 20)];
    for turn in 0..3 {
        for prompt in &mut prompts {
            let resumed = ask(&mut cache, &fake, prompt, &seq(1000 + 100 * turn, 10));
            assert_eq!(resumed, prompt.len() - if turn == 0 { 20 } else { 5 }, "turn {turn} goes on from the answer before");
            prompt.extend([seq(1000 + 100 * turn, 10), seq(2000, 5)].concat());
        }
    }
}

#[test]
fn the_prompt_before_a_tool_loop_outlives_the_answers_in_it() {
    let fake = Fake::new(256, 4, 6);
    let mut cache = patient(&fake, 6, 0);
    let start = seq(100, 20);
    let mut prompt = start.clone();
    for step in 0..3 {
        ask(&mut cache, &fake, &prompt, &seq(1000 + 100 * step, 10));
        prompt = [&prompt[..], &seq(1000 + 100 * step, 10), &seq(2000, 5)].concat();
    }
    // Another conversation needs the place of one mark or two; then a new question drops the loop's reasoning.
    ask(&mut cache, &fake, &seq(300, 20), &seq(1500, 10));
    assert_eq!(ask(&mut cache, &fake, &[&start[..], &seq(3000, 5)].concat(), &[]), 20);
}

#[test]
fn a_follow_up_whose_mark_was_gone_counts_as_a_long_wait() {
    let fake = Fake::new(256, 4, 4);
    let mut cache = used(&fake, 4, 1);
    let next = |base: u32| [seq(base, 20), seq(2000, 5)].concat();
    // Five conversations do not fit: the first one comes back too late.
    for base in [100, 200, 300, 400, 500] { ask(&mut cache, &fake, &seq(base, 20), &[]); }
    assert_eq!(ask(&mut cache, &fake, &next(100), &[]), 0);
    // From now on an idle mark is no sign of a finished conversation, so the older turn goes instead of the oldest mark.
    assert_eq!(ask(&mut cache, &fake, &next(500), &[]), 20);
    ask(&mut cache, &fake, &seq(700, 20), &[]);
    assert_eq!(ask(&mut cache, &fake, &next(400), &[]), 20);
}

#[test]
fn an_older_turn_goes_before_another_conversations_only_mark() {
    let fake = Fake::new(256, 4, 3);
    let mut cache = patient(&fake, 3, 0);
    let next = |base: u32| [seq(base, 20), seq(2000, 5)].concat();
    for base in [300, 100] { ask(&mut cache, &fake, &seq(base, 20), &[]); }
    assert_eq!(ask(&mut cache, &fake, &next(100), &[]), 20);
    ask(&mut cache, &fake, &seq(900, 20), &[]);
    assert_eq!(ask(&mut cache, &fake, &next(300), &[]), 20, "the least recently used mark is still there");
}

#[test]
fn a_follow_up_that_the_host_serves_counts_as_a_long_wait() {
    let fake = Fake::new(256, 4, 3);
    let mut cache = patient(&fake, 3, 1 << 20);
    assert_eq!(cache.stats().host_promotions, 1);
    for base in [300, 100] { ask(&mut cache, &fake, &seq(base, 20), &[]); }
    ask(&mut cache, &fake, &[seq(100, 20), seq(2000, 5)].concat(), &[]);
    ask(&mut cache, &fake, &seq(900, 20), &[]);
    assert_eq!(ask(&mut cache, &fake, &[seq(300, 20), seq(2000, 5)].concat(), &[]), 20);
    assert_eq!(cache.stats().host_promotions, 1, "the least recently used mark is still on the device");
}

#[test]
fn a_follow_up_that_restored_nothing_is_no_quick_return() {
    let fake = Fake::new(256, 4, 3);
    let mut cache = cache(&fake, 3, 0);
    let next = |base: u32| [seq(base, 20), seq(2000, 5)].concat();
    for base in [300, 100] { ask(&mut cache, &fake, &seq(base, 20), &[]); }
    fake.fail_restore.set(true);
    assert_eq!(ask(&mut cache, &fake, &next(100), &[]), 0);
    fake.fail_restore.set(false);
    ask(&mut cache, &fake, &seq(900, 20), &[]);
    assert_eq!(ask(&mut cache, &fake, &next(300), &[]), 20, "nobody came back yet, so no mark is known to be idle for long");
}

#[test]
fn a_copy_from_the_host_of_a_mark_long_gone_is_no_quick_return() {
    let fake = Fake::new(256, 4, 3);
    let mut cache = cache(&fake, 3, 1 << 20);
    let next = |base: u32| [seq(base, 20), seq(2000, 5)].concat();
    // The cache remembers three evicted marks, so not the first one's.
    for i in 1..=8 { ask(&mut cache, &fake, &seq(100 * i, 20), &[]); }
    assert_eq!((ask(&mut cache, &fake, &next(100), &[]), cache.stats().host_promotions), (20, 1));
    ask(&mut cache, &fake, &seq(900, 20), &[]);
    assert_eq!((ask(&mut cache, &fake, &next(800), &[]), cache.stats().host_promotions), (20, 1), "still on the device");
}

/// `prompt` prefilled without a look at the cache (after repeated admission races) and stored.
fn store_cold(cache: &mut PrefixCache<Shared>, fake: &Fake, prompt: &[u32]) {
    let mut p = cache.admit_cold(fake, prompt.len(), prompt.len(), |pages| Placement { pages, ring: 0, len: 0, ring_from: 0 }).unwrap().placement;
    let logits = fake.forward(&mut p, prompt).unwrap();
    assert!(cache.capture(fake, SnapshotKind::Prompt, prompt, &p, After::from_logits(&logits, true)).unwrap());
    cache.release(fake, &p.pages).unwrap();
}

#[test]
fn a_mark_of_unknown_age_gives_no_sample_after_it_went_again() {
    let (first, second) = (seq(100, 20), [seq(100, 20), seq(2000, 5)].concat());
    // With the longer mark, the shorter one of its conversation went at a known time.
    for (mark, shorter_known) in [(&first, false), (&second, true)] {
        let fake = Fake::new(18, 4, 3);
        let mut cache = cache(&fake, 3, 1 << 20);
        for prompt in [&first, mark] { store_cold(&mut cache, &fake, prompt); }
        for i in 3..=8 { store_cold(&mut cache, &fake, &seq(100 * i, 20)); }
        if shorter_known { assert_eq!(ask(&mut cache, &fake, &first, &[]), 20); }
        assert!(cache.returns.recent.is_empty());
        // It comes back from the host, but the pages of a running request leave no room to go on from it.
        let place = |pages| Placement { pages, ring: 1, len: 0, ring_from: 0 };
        let running = cache.admit_cold(&fake, 32, 32, place).unwrap().placement;
        let (promoted, next) = (cache.stats().host_promotions, [&mark[..], &seq(3000, 5)].concat());
        assert!(cache.admit(&fake, &next, 44, false, place).is_err());
        assert_eq!((cache.stats().host_promotions, cache.stats().fork_no_room), (promoted + 1, 1));
        assert_eq!(cache.retained_entry_count(), 0, "it went again");
        cache.release(&fake, &running.pages).unwrap();
        store_cold(&mut cache, &fake, &next);
        assert!(cache.returns.recent.is_empty(), "shorter known: {shorter_known}, samples {:?}", cache.returns.recent);
    }
}

#[test]
fn a_shorter_marks_time_does_not_stand_in_for_an_unknown_one() {
    let (first, second) = (seq(100, 20), [seq(100, 20), seq(2000, 5)].concat());
    let fake = Fake::new(256, 4, 12);
    let mut cache = cache(&fake, 3, 1 << 20);
    for prompt in [&first, &second] { store_cold(&mut cache, &fake, prompt); }
    for i in 3..=8 { store_cold(&mut cache, &fake, &seq(100 * i, 20)); }
    assert_eq!(ask(&mut cache, &fake, &first, &[]), 20);
    // The longer mark comes back from the host, serves nothing and goes again.
    let next = [&second[..], &seq(3000, 5)].concat();
    fake.fail_restore.set(true);
    let place = |pages| Placement { pages, ring: 1, len: 0, ring_from: 0 };
    let failed = cache.admit(&fake, &next, 30, false, place).unwrap();
    fake.fail_restore.set(false);
    cache.release(&fake, &failed.placement.pages).unwrap();
    assert_eq!((failed.resume, cache.stats().host_promotions), (0, 2));
    let longer = cache.retained_entry_ids().max().unwrap();
    assert!(cache.evict_snapshot(&fake, longer).unwrap());
    // The shorter one is resumed from by a request that stores nothing.
    let other = cache.admit(&fake, &[&first[..], &seq(4000, 5)].concat(), 25, false, place).unwrap();
    assert_eq!((other.resume, cache.stats().host_promotions), (20, 2), "from the retained mark");
    cache.release(&fake, &other.placement.pages).unwrap();
    store_cold(&mut cache, &fake, &next);
    assert!(cache.returns.recent.is_empty(), "samples {:?}", cache.returns.recent);
}

#[test]
fn an_idle_time_counts_for_one_return_only() {
    let fake = Fake::new(256, 4, 12);
    let mut cache = cache(&fake, 12, 0);
    let (prompt, answer) = (seq(100, 20), seq(1000, 10));
    ask(&mut cache, &fake, &prompt, &answer);
    let turn = cache.retained_entry_ids().max().unwrap();
    cache.evict_snapshot(&fake, turn).unwrap();
    // It resumes from the prompt, and the sample is that of the answer.
    assert_eq!(ask(&mut cache, &fake, &[&prompt[..], &answer, &seq(2000, 5)].concat(), &[]), 20);
    assert_eq!(cache.returns.recent.len(), 1);
    fake.fail_restore.set(true);
    assert_eq!(ask(&mut cache, &fake, &[&prompt[..], &seq(3000, 5)].concat(), &[]), 0);
    assert_eq!(cache.returns.recent.len(), 1, "nothing was resumed, so nothing is known");
}

#[test]
fn equal_placeholders_of_other_images_are_no_older_turn() {
    let (a, b) = colliding_keys();
    // A longer prompt with the other image, and one that takes the place of an older turn.
    for longer in [true, false] {
        let fake = Fake::new(256, 4, 3);
        let mut cache = patient(&fake, 3, 0);
        let show = |cache: &mut PrefixCache<Shared>, key, n| {
            let keys = media_keys(key, n);
            let p = media_capture(cache, &fake, &keys, keys.tokens(), 0);
            cache.release(&fake, &p.pages).unwrap();
        };
        ask(&mut cache, &fake, &seq(300, 20), &[]);
        show(&mut cache, a, 8);
        if longer {
            show(&mut cache, b, 12);
        } else {
            show(&mut cache, a, 12);
            show(&mut cache, b, 8);
        }
        ask(&mut cache, &fake, &seq(900, 20), &[]);
        let next = media_keys(if longer { a } else { b }, 12);
        assert_eq!(cache.peek_media(next.tokens(), next.spans(), false), 8, "longer: {longer}");
    }
}

#[test]
fn a_mark_that_two_conversations_use_is_not_an_older_turn() {
    let fake = Fake::new(256, 4, 3);
    let mut cache = cache(&fake, 3, 0);
    let with = |base| [seq(100, 20), seq(base, 5)].concat();
    ask(&mut cache, &fake, &seq(100, 20), &[]);
    assert_eq!((ask(&mut cache, &fake, &with(200), &[]), ask(&mut cache, &fake, &with(300), &[])), (20, 20));
    ask(&mut cache, &fake, &seq(900, 20), &[]);
    assert_eq!(cache.stats().evictions, 1);
    assert_eq!(ask(&mut cache, &fake, &with(400), &[]), 20, "the shared start is still there");
}

#[test]
fn an_edited_earlier_message_keeps_the_turn_it_goes_on_from() {
    let fake = Fake::new(256, 4, 4);
    let mut cache = cache(&fake, 4, 0);
    let (prompt, answer) = (seq(100, 20), seq(1000, 10));
    let edited = |base| [&prompt[..], &answer, &seq(base, 5)].concat();
    ask(&mut cache, &fake, &prompt, &answer);
    assert_eq!(ask(&mut cache, &fake, &edited(200), &answer), 30);
    assert_eq!(ask(&mut cache, &fake, &edited(300), &[]), 30, "the first edit");
    for base in [900, 950] { ask(&mut cache, &fake, &seq(base, 20), &[]); }
    assert_eq!(ask(&mut cache, &fake, &edited(400), &[]), 30, "another edit, after marks ran out");
}

/// The prompt mark once more, as the second of two equal requests that ran at the same time stores it.
fn store_again(cache: &mut PrefixCache<Shared>, fake: &Fake, prompt: &[u32]) {
    let admitted = cache.admit(fake, prompt, prompt.len(), false, |pages| Placement { pages, ring: 0, len: 0, ring_from: 0 }).unwrap();
    let after = admitted.after.expect("an exact hit");
    assert!(cache.capture(fake, SnapshotKind::Prompt, prompt, &admitted.placement, after).unwrap());
    cache.release(fake, &admitted.placement.pages).unwrap();
}

#[test]
fn a_mark_that_is_stored_again_keeps_its_place_in_the_order() {
    let fake = Fake::new(256, 4, 3);
    let with = |start: u32, end: u32| [seq(start, 20), seq(end, 5)].concat();
    let mut kept = patient(&fake, 3, 0);
    ask(&mut kept, &fake, &seq(100, 20), &[]);
    for end in [200, 300] { ask(&mut kept, &fake, &with(100, end), &[]); }
    store_again(&mut kept, &fake, &seq(100, 20));
    ask(&mut kept, &fake, &seq(900, 20), &[]);
    assert_eq!(ask(&mut kept, &fake, &with(100, 400), &[]), 20);
    ask(&mut kept, &fake, &seq(950, 20), &[]);
    assert_eq!(ask(&mut kept, &fake, &with(100, 500), &[]), 20, "the shared start is still shared");
    kept.clear(&fake).unwrap();
    let mut kept = patient(&fake, 3, 0);
    for start in [300, 100] { ask(&mut kept, &fake, &seq(start, 20), &[]); }
    ask(&mut kept, &fake, &with(100, 200), &[]);
    store_again(&mut kept, &fake, &with(100, 200));
    ask(&mut kept, &fake, &seq(900, 20), &[]);
    assert_eq!(ask(&mut kept, &fake, &with(300, 200), &[]), 20, "the older turn is still spare and went first");
}

/// Regression for #1739 (NemoChonk RC3 shared_prefix C=16): with host retention off and
/// `mark_slots = 42` (`entries = 20 -> 2*20 + 2`, `table_entries = 42`), prior quick returns
/// (like `tool_eval`) populate `returns.recent`, and a retained base prefix captured at an
/// intermediate boundary (`last_inst`, `!ends_prompt()`) is shared across C=1, C=4, and a C=16
/// warm wave where each request writes 3 marks (intermediate `len - 2` unstable-tail point +
/// prompt-end + turn-end = 48 marks > 42 slots). The hot shared base prefix mark must survive
/// the C=16 warm wave and hit on all 16 timed follow-up requests.
#[test]
fn c16_shared_prefix_warm_wave_preserves_intermediate_base_mark_under_42_slots() {
    let fake = Fake::new(4096, 16, 42);
    // Start with quick sequential returns (simulating earlier tool_eval / single-turn panels).
    let mut cache = used(&fake, 42, 4);
    let base_len = 60usize;
    let base = seq(10_000, base_len);
    let think_off_tail = [99_001u32, 99_002u32];

    // Retained prewarm captures the intermediate shared boundary (`base`, After::default()),
    // then its own `len - 2` tail, prompt-end, and turn-end.
    {
        let mut prewarm = base.clone();
        prewarm.extend([7001, 7002]);
        prewarm.extend(think_off_tail);
        let admitted = cache
            .admit(&fake, &prewarm, prewarm.len() + 8, false, |pages| Placement {
                pages,
                ring: 0,
                len: 0,
                ring_from: 0,
            })
            .unwrap();
        let mut p = admitted.placement;
        fake.forward(&mut p, &base).unwrap();
        assert!(cache.capture(&fake, SnapshotKind::Prompt, &base, &p, After::default()).unwrap());
        let tail_cut = prewarm.len() - think_off_tail.len();
        fake.forward(&mut p, &prewarm[..tail_cut]).unwrap();
        assert!(cache.capture(&fake, SnapshotKind::Prompt, &prewarm[..tail_cut], &p, After::default()).unwrap());
        let logits = fake.forward(&mut p, &prewarm).unwrap();
        assert!(cache.capture(&fake, SnapshotKind::Prompt, &prewarm, &p, After::from_logits(&logits, true)).unwrap());
        let mut turn = prewarm.clone();
        turn.extend([7003, 7004]);
        let logits = fake.forward(&mut p, &turn).unwrap();
        assert!(cache.capture(&fake, SnapshotKind::Turn, &turn, &p, After::from_logits(&logits, true)).unwrap());
        cache.release(&fake, &p.pages).unwrap();
    }

    // Run a concurrent wave of `c` distinct follow-ups sharing `base`, each capturing 3 marks:
    // intermediate `len - 2` (unstable tail), prompt-end, and turn-end.
    let run_wave = |cache: &mut PrefixCache<Shared>, phase: u32, c: usize| -> Vec<usize> {
        let prompts: Vec<Vec<u32>> = (0..c)
            .map(|i| {
                let mut prompt = base.clone();
                prompt.extend(seq(20_000 + phase * 1000 + i as u32 * 20, 12));
                prompt.extend(think_off_tail);
                prompt
            })
            .collect();
        // Concurrent admission: all `c` requests look up and restore before any finishes prefill.
        let mut active: Vec<(usize, Placement, Vec<u32>)> = prompts
            .into_iter()
            .enumerate()
            .map(|(ring, prompt)| {
                let admitted = cache
                    .admit(&fake, &prompt, prompt.len() + 16, false, |pages| Placement {
                        pages,
                        ring,
                        len: 0,
                        ring_from: 0,
                    })
                    .unwrap();
                (admitted.resume, admitted.placement, prompt)
            })
            .collect();
        let resumes: Vec<usize> = active.iter().map(|(r, _, _)| *r).collect();
        // Prefill phase: every request writes `len - 2` (intermediate) + `len` (prompt-end).
        for (_, p, prompt) in &mut active {
            let tail_cut = prompt.len() - think_off_tail.len();
            fake.forward(p, &prompt[..tail_cut]).unwrap();
            assert!(cache.capture(&fake, SnapshotKind::Prompt, &prompt[..tail_cut], p, After::default()).unwrap());
            let logits = fake.forward(p, prompt).unwrap();
            assert!(cache.capture(&fake, SnapshotKind::Prompt, prompt, p, After::from_logits(&logits, true)).unwrap());
        }
        // Decode phase: every request finishes and writes its Turn mark, then releases pages.
        for (i, (_, mut p, prompt)) in active.into_iter().enumerate() {
            let mut turn = prompt;
            turn.extend(seq(50_000 + phase * 1000 + i as u32 * 20, 8));
            let logits = fake.forward(&mut p, &turn).unwrap();
            assert!(cache.capture(&fake, SnapshotKind::Turn, &turn, &p, After::from_logits(&logits, true)).unwrap());
            cache.release(&fake, &p.pages).unwrap();
        }
        resumes
    };

    for (phase, c) in [(1, 1), (2, 1), (3, 4), (4, 4), (5, 16), (6, 16)] {
        let resumes = run_wave(&mut cache, phase, c);
        assert_eq!(
            resumes,
            vec![base_len; c],
            "phase {phase} C={c}: every request must reuse the retained shared base prefix"
        );
    }
    assert_eq!(cache.arena().in_use(), 42);
    cache.clear(&fake).unwrap();
    assert_eq!(cache.pool().free(), cache.pool().capacity());
}

/// Other mark-bearing families running with `HOST_CACHE_BYTES=0` (e.g. GLM-5.3 Flash with 14
/// device mark slots < C=16) also retain a regular Prompt or Turn shared base across a C=16
/// warm wave even after prior quick sequential returns populate `returns.recent`.
#[test]
fn c16_shared_prefix_warm_wave_preserves_prompt_and_turn_base_under_14_slots() {
    for base_is_turn in [false, true] {
        let slots = 14usize;
        let fake = Fake::new(4096, 16, slots);
        let mut cache = used(&fake, slots, 4);
        let prompt_base = seq(12_000, 40);
        let answer_base = if base_is_turn { seq(13_000, 8) } else { Vec::new() };
        ask(&mut cache, &fake, &prompt_base, &answer_base);
        let base = [prompt_base, answer_base].concat();
        let base_len = base.len();
        for phase in 1u32..=2 {
            let prompts: Vec<Vec<u32>> = (0..16)
                .map(|i| [base.clone(), seq(40_000 + phase * 1000 + i as u32 * 20, 10)].concat())
                .collect();
            let mut active: Vec<(usize, Placement, Vec<u32>)> = prompts
                .into_iter()
                .enumerate()
                .map(|(ring, prompt)| {
                    let admitted = cache
                        .admit(&fake, &prompt, prompt.len() + 12, false, |pages| Placement {
                            pages,
                            ring,
                            len: 0,
                            ring_from: 0,
                        })
                        .unwrap();
                    (admitted.resume, admitted.placement, prompt)
                })
                .collect();
            assert_eq!(
                active.iter().map(|(r, _, _)| *r).collect::<Vec<_>>(),
                vec![base_len; 16],
                "base_is_turn={base_is_turn} phase={phase}: all 16 requests must reuse shared base"
            );
            for (_, p, prompt) in &mut active {
                let logits = fake.forward(p, prompt).unwrap();
                assert!(cache.capture(&fake, SnapshotKind::Prompt, prompt, p, After::from_logits(&logits, true)).unwrap());
            }
            for (i, (_, mut p, mut turn)) in active.into_iter().enumerate() {
                turn.extend(seq(60_000 + phase * 1000 + i as u32 * 10, 6));
                let logits = fake.forward(&mut p, &turn).unwrap();
                assert!(cache.capture(&fake, SnapshotKind::Turn, &turn, &p, After::from_logits(&logits, true)).unwrap());
                cache.release(&fake, &p.pages).unwrap();
            }
        }
        cache.clear(&fake).unwrap();
    }
}

/// Even when `2 * C > mark_slots` (so prompt marks alone overflow the mark arena before any
/// Turn mark arrives, e.g. C=64 on tight mark budgets or explicit `entries = 20`), an active
/// shared base prefix survives the warm wave and hits on every timed follow-up.
#[test]
fn shared_base_survives_wave_wider_than_mark_arena_and_explicit_bank_cap() {
    for (slots, entries, c) in [(24usize, 24usize, 16usize), (42, 20, 16)] {
        let fake = Fake::new(4096, c, slots);
        let mut cache = PrefixCache::<Shared>::new(fake.layout(), config(entries, slots), None).unwrap();
        let base_len = 40usize;
        let base = seq(1000, base_len);
        // Capture base as an intermediate shared point.
        {
            let mut prewarm = base.clone();
            prewarm.extend([9001, 9002]);
            let mut p = cache
                .admit(&fake, &prewarm, prewarm.len() + 8, false, |pages| Placement {
                    pages,
                    ring: 0,
                    len: 0,
                    ring_from: 0,
                })
                .unwrap()
                .placement;
            fake.forward(&mut p, &base).unwrap();
            assert!(cache.capture(&fake, SnapshotKind::Prompt, &base, &p, After::default()).unwrap());
            let logits = fake.forward(&mut p, &prewarm).unwrap();
            assert!(cache.capture(&fake, SnapshotKind::Prompt, &prewarm, &p, After::from_logits(&logits, true)).unwrap());
            cache.release(&fake, &p.pages).unwrap();
        }
        for phase in 1u32..=2 {
            let prompts: Vec<Vec<u32>> = (0..c)
                .map(|i| {
                    let mut prompt = base.clone();
                    prompt.extend(seq(30_000 + phase * 1000 + i as u32 * 20, 10));
                    prompt
                })
                .collect();
            let mut active: Vec<(usize, Placement, Vec<u32>)> = prompts
                .into_iter()
                .enumerate()
                .map(|(ring, prompt)| {
                    let admitted = cache
                        .admit(&fake, &prompt, prompt.len() + 12, false, |pages| Placement {
                            pages,
                            ring,
                            len: 0,
                            ring_from: 0,
                        })
                        .unwrap();
                    (admitted.resume, admitted.placement, prompt)
                })
                .collect();
            assert_eq!(
                active.iter().map(|(r, _, _)| *r).collect::<Vec<_>>(),
                vec![base_len; c],
                "slots={slots} entries={entries} C={c} phase={phase}"
            );
            for (_, p, prompt) in &mut active {
                let tail = prompt.len() - 2;
                fake.forward(p, &prompt[..tail]).unwrap();
                assert!(cache.capture(&fake, SnapshotKind::Prompt, &prompt[..tail], p, After::default()).unwrap());
                let logits = fake.forward(p, prompt).unwrap();
                assert!(cache.capture(&fake, SnapshotKind::Prompt, prompt, p, After::from_logits(&logits, true)).unwrap());
            }
            for (i, (_, mut p, mut turn)) in active.into_iter().enumerate() {
                turn.extend(seq(70_000 + phase * 1000 + i as u32 * 10, 6));
                let logits = fake.forward(&mut p, &turn).unwrap();
                assert!(cache.capture(&fake, SnapshotKind::Turn, &turn, &p, After::from_logits(&logits, true)).unwrap());
                cache.release(&fake, &p.pages).unwrap();
            }
        }
        cache.clear(&fake).unwrap();
    }
}

/// On a cold concurrent burst where multiple requests miss and capture the same intermediate
/// shared boundary (`shared_start` / `last_inst`) in chunk 1 before finishing chunk 2 (`len - 2`,
/// prompt-end, turn-end), the boundary is recognized as shared and survives even when total
/// captures exceed `mark_slots` and earlier quick returns exist.
#[test]
fn cold_concurrent_burst_keeps_shared_intermediate_boundary() {
    let c = 8usize;
    let slots = 12usize;
    let fake = Fake::new(2048, c, slots);
    let mut cache = used(&fake, slots, 2);
    let shared_len = 40usize;
    let shared = seq(500, shared_len);

    // Cold wave: all `c` requests admit at 0, capture `shared` in chunk 1, then prompt & turn.
    let prompts: Vec<Vec<u32>> = (0..c)
        .map(|i| [shared.clone(), seq(10_000 + i as u32 * 30, 10)].concat())
        .collect();
    let mut active: Vec<(Placement, Vec<u32>)> = prompts
        .into_iter()
        .enumerate()
        .map(|(ring, prompt)| {
            let admitted = cache
                .admit(&fake, &prompt, prompt.len() + 10, false, |pages| Placement {
                    pages,
                    ring,
                    len: 0,
                    ring_from: 0,
                })
                .unwrap();
            assert_eq!(admitted.resume, 0);
            (admitted.placement, prompt)
        })
        .collect();
    // Chunk 1 completes for all `c` concurrent requests before chunk 2, making `shared` older
    // than every subsequent prompt/turn mark.
    for (p, _) in &mut active {
        fake.forward(p, &shared).unwrap();
        assert!(cache.capture(&fake, SnapshotKind::Prompt, &shared, p, After::default()).unwrap());
    }
    for (p, prompt) in &mut active {
        let tail = prompt.len() - 2;
        fake.forward(p, &prompt[..tail]).unwrap();
        assert!(cache.capture(&fake, SnapshotKind::Prompt, &prompt[..tail], p, After::default()).unwrap());
        let logits = fake.forward(p, prompt).unwrap();
        assert!(cache.capture(&fake, SnapshotKind::Prompt, prompt, p, After::from_logits(&logits, true)).unwrap());
    }
    for (i, (mut p, mut turn)) in active.into_iter().enumerate() {
        turn.extend(seq(40_000 + i as u32 * 10, 6));
        let logits = fake.forward(&mut p, &turn).unwrap();
        assert!(cache.capture(&fake, SnapshotKind::Turn, &turn, &p, After::from_logits(&logits, true)).unwrap());
        cache.release(&fake, &p.pages).unwrap();
    }
    // Follow-up request with a brand new suffix must hit the shared boundary.
    let followup = [shared.clone(), seq(99_000, 10)].concat();
    assert_eq!(ask(&mut cache, &fake, &followup, &[]), shared_len);
    cache.clear(&fake).unwrap();
}

/// An abandoned shared ancestor must NOT leak mark slots forever: once unrelated traffic evicts
/// all of its retained descendants, the shared ancestor becomes a leaf again and is reclaimed.
#[test]
fn abandoned_shared_ancestor_is_reclaimed_once_descendants_age_out() {
    let slots = 6usize;
    let fake = Fake::new(1024, 4, slots);
    let mut cache = PrefixCache::<Shared>::new(fake.layout(), config(slots, slots), None).unwrap();
    let base = seq(100, 20);
    ask(&mut cache, &fake, &base, &[]);
    assert_eq!(ask(&mut cache, &fake, &[base.clone(), seq(200, 6)].concat(), &[]), 20);
    assert_eq!(ask(&mut cache, &fake, &[base.clone(), seq(300, 6)].concat(), &[]), 20);
    // While its descendants are present, `base` is protected as an active shared ancestor.
    for i in 0..3u32 {
        ask(&mut cache, &fake, &seq(1000 + i * 100, 20), &[]);
    }
    assert_eq!(cache.peek(&[base.clone(), seq(400, 6)].concat(), false), 20);
    // Enough unrelated conversations evict all descendants AND then reclaim `base` itself.
    for i in 3..15u32 {
        ask(&mut cache, &fake, &seq(1000 + i * 100, 20), &[]);
    }
    assert_eq!(
        cache.peek(&[base.clone(), seq(400, 6)].concat(), false),
        0,
        "abandoned shared ancestor must be evicted once its descendants are gone"
    );
    assert_eq!(cache.arena().in_use(), slots);
    cache.clear(&fake).unwrap();
}

/// A conversation that branches at every turn (retries, parallel tries) makes each of its older turns shared. They must
/// not hold the marks: every prompt still finds the newest turn.
#[test]
fn a_conversation_that_branches_at_every_turn_keeps_its_newest_turn() {
    let fake = Fake::new(4096, 4, 14);
    let mut cache = used(&fake, 14, 2);
    let mut history = seq(100, 20);
    for turn in 0..20u32 {
        for branch in 0..2u32 {
            let prompt = [history.clone(), seq(10_000 + turn * 100 + branch * 10, 5)].concat();
            let answer = if branch == 0 { seq(20_000 + turn * 100, 6) } else { Vec::new() };
            let resume = ask(&mut cache, &fake, &prompt, &answer);
            if turn > 0 { assert_eq!(resume, history.len(), "turn {turn} branch {branch}"); }
        }
        history.extend([seq(10_000 + turn * 100, 5), seq(20_000 + turn * 100, 6)].concat());
    }
    cache.clear(&fake).unwrap();
}

/// A single linear multi-turn conversation using an intermediate `len - 2` thinking-off point
/// only resumes from each turn's tail once (`continues == 1`), so older turns' tail points are
/// never falsely promoted to `shared` and are reclaimed cleanly.
#[test]
fn linear_thinking_off_multi_turn_does_not_pin_old_tail_marks_as_shared() {
    let slots = 6usize;
    let fake = Fake::new(1024, 4, slots);
    let mut cache = PrefixCache::<Shared>::new(fake.layout(), config(slots, slots), None).unwrap();
    let think_off = [99_001u32, 99_002u32];
    let mut history = seq(100, 20);
    let mut turn1_tail = Vec::new();
    for turn in 0..5u32 {
        let mut prompt = history.clone();
        prompt.extend(think_off);
        let tail_cut = prompt.len() - think_off.len();
        if turn == 0 {
            turn1_tail = prompt[..tail_cut].to_vec();
        }
        let admitted = cache
            .admit(&fake, &prompt, prompt.len() + 16, false, |pages| Placement {
                pages,
                ring: 0,
                len: 0,
                ring_from: 0,
            })
            .unwrap();
        if turn > 0 {
            assert_eq!(admitted.resume, history.len() - 6, "turn {turn} reuses previous tail");
        }
        let mut p = admitted.placement;
        fake.forward(&mut p, &prompt[..tail_cut]).unwrap();
        assert!(cache.capture(&fake, SnapshotKind::Prompt, &prompt[..tail_cut], &p, After::default()).unwrap());
        let logits = fake.forward(&mut p, &prompt).unwrap();
        assert!(cache.capture(&fake, SnapshotKind::Prompt, &prompt, &p, After::from_logits(&logits, true)).unwrap());
        cache.release(&fake, &p.pages).unwrap();
        // Next turn drops `[THINK][/THINK]` and appends reply + next user message.
        history.extend(seq(5000 + turn * 100, 6));
    }
    // Push unrelated turns through the 6-slot arena; Turn 1's old tail must not be pinned.
    for i in 0..6u32 {
        ask(&mut cache, &fake, &seq(80_000 + i * 100, 20), &[]);
    }
    assert_eq!(
        cache.peek(&[turn1_tail, seq(90_000, 4)].concat(), false),
        0,
        "old single-conversation tail mark must not be pinned as shared"
    );
    cache.clear(&fake).unwrap();
}

#[test]
fn nothing_goes_while_marks_and_places_are_free() {
    let fake = Fake::new(256, 4, 12);
    let mut cache = cache(&fake, 12, 0);
    let mut prompts = [seq(100, 20), seq(200, 20)];
    for turn in 0..3u32 {
        for (sends_back, prompt) in prompts.iter_mut().enumerate() {
            let answer = seq(1000 + 100 * turn, 10);
            ask(&mut cache, &fake, prompt, &answer);
            if sends_back == 1 { prompt.extend(answer); }
            prompt.extend(seq(2000 + 100 * turn, 5));
        }
    }
    assert_eq!((cache.stats().evictions, cache.arena().in_use()), (0, 12));
}

#[test]
fn full_arena_and_full_banks_evict_the_victim() {
    let fake = Fake::new(128, 4, 2);
    let mut cache = cache(&fake, 8, 0);
    for base in [100, 200, 300] {
        let (_, _, p) = serve(&mut cache, &fake, 0, &seq(base, 20), &[], 20);
        cache.release(&fake, &p.pages).unwrap();
    }
    assert_eq!((cache.stats().entries_prompt, cache.arena().in_use()), (2, 2));
    let (resume, _, p) = serve(&mut cache, &fake, 0, &seq(100, 20), &[], 20);
    assert_eq!(resume, 0, "the oldest snapshot was evicted for the third mark");
    cache.release(&fake, &p.pages).unwrap();
    let mut small = cache_with(&fake, 1);
    for base in [100, 200] {
        let (_, _, p) = serve(&mut small, &fake, 0, &seq(base, 20), &[], 20);
        small.release(&fake, &p.pages).unwrap();
    }
    assert_eq!(small.stats().entries_prompt, 1);
}

fn cache_with(fake: &Fake, entries: usize) -> PrefixCache<Shared> {
    cache(fake, entries, 0)
}

#[test]
fn a_failed_restore_is_a_miss_and_holds_nothing() {
    let fake = Fake::new(32, 4, 4);
    let mut cache = cache(&fake, 4, 0);
    let (_, _, a) = serve(&mut cache, &fake, 0, &seq(100, 20), &[], 20);
    cache.release(&fake, &a.pages).unwrap();
    fake.fail_restore.set(true);
    let admitted = cache.admit(&fake, &seq(100, 21), 24, false, |pages| Placement { pages, ring: 1, len: 0, ring_from: 0 }).unwrap();
    fake.fail_restore.set(false);
    assert_eq!((admitted.resume, cache.stats().restore_failures), (0, 1));
    cache.release(&fake, &admitted.placement.pages).unwrap();
    cache.clear(&fake).unwrap();
    assert_eq!(cache.pool().free(), 32);
}

#[test]
fn failed_restore_fallback_is_byte_identical_to_cold() {
    for pooled in [false, true] {
        let fake = if pooled { Fake::pooled(64, 4) } else { Fake::new(64, 4, 4) };
        let mut cache = cache(&fake, 4, 0);
        let prompt = seq(100, 21);
        let (_, _, original) = serve(&mut cache, &fake, 0, &prompt[..20], &[], 24);
        cache.release(&fake, &original.pages).unwrap();
        fake.fail_restore.set(true);
        let mut fallback = cache.admit(&fake, &prompt, 24, false, |pages| Placement {
            pages, ring: 1, len: 0, ring_from: 0 }).unwrap();
        fake.fail_restore.set(false);
        assert_eq!((fallback.resume, cache.stats().restore_failures), (0, 1));
        let mut cold = cache.admit_cold(&fake, prompt.len(), 24, |pages| Placement {
            pages, ring: 2, len: 0, ring_from: 0 }).unwrap();
        let a = fake.forward(&mut fallback.placement, &prompt).unwrap();
        let b = fake.forward(&mut cold.placement, &prompt).unwrap();
        assert_eq!(a.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            b.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
        for row in 0..prompt.len() {
            assert_eq!(fake.mem.borrow().read_device(fake.page_row(fallback.placement.pages[row / ROWS], row % ROWS)),
                fake.mem.borrow().read_device(fake.page_row(cold.placement.pages[row / ROWS], row % ROWS)));
        }
        cache.release(&fake, &fallback.placement.pages).unwrap();
        cache.release(&fake, &cold.placement.pages).unwrap();
        cache.clear(&fake).unwrap();
        assert_eq!(cache.pool().free(), fake.pages - fake.reserved);
    }
}

#[test]
fn a_failed_discard_stops_admission_and_quarantines_its_pages() {
    let fake = Fake::new(32, 4, 4);
    let mut cache = cache(&fake, 4, 0);
    let (_, _, original) = serve(&mut cache, &fake, 0, &seq(100, 20), &[], 24);
    cache.release(&fake, &original.pages).unwrap();
    fake.fail_restore.set(true);
    fake.fail_discard.set(true);
    let builds = Cell::new(0);
    let result = cache.admit(&fake, &seq(100, 21), 24, false, |pages| {
        builds.set(builds.get() + 1);
        Placement { pages, ring: 1, len: 0, ring_from: 0 }
    });
    assert!(matches!(result, Err(super::cache::PrefixError::Rollback { .. })));
    assert!(result.as_ref().is_err_and(|error| error.requires_quarantine()));
    assert_eq!(builds.get(), 1, "no cold bind over a failed rollback");
    assert_eq!(cache.stats().quarantined, 1);
}

#[test]
fn failed_restore_drain_stops_admission_and_keeps_pages_quarantined() {
    let fake = Fake::new(32, 4, 4);
    let mut cache = cache(&fake, 4, 0);
    let (_, _, original) = serve(&mut cache, &fake, 0, &seq(100, 20), &[], 24);
    cache.release(&fake, &original.pages).unwrap();
    let free = cache.pool().free();
    fake.fail_restore.set(true);
    fake.fail_drain.set(true);
    let builds = Cell::new(0);
    let forked = RefCell::new(Vec::new());
    let result = cache.admit(&fake, &seq(100, 21), 24, false, |pages| {
        builds.set(builds.get() + 1);
        *forked.borrow_mut() = pages.clone();
        Placement { pages, ring: 1, len: 0, ring_from: 0 }
    });
    assert!(matches!(result, Err(super::cache::PrefixError::Rollback { .. })));
    assert!(result.as_ref().is_err_and(|error| error.requires_quarantine()));
    assert_eq!(builds.get(), 1);
    assert_eq!(cache.stats().quarantined, 1);
    assert!(cache.pool().free() < free);
    // A later successful drain does not silently recycle an unknown binding. Restart
    // destroys the cache; until then gauges continue to expose the lost capacity.
    let quarantined = forked.into_inner();
    fake.fail_drain.set(false);
    cache.clear(&fake).unwrap();
    assert!(cache.pool().free() < cache.pool().capacity());
    assert_eq!(cache.stats().quarantined, 1);
    let mut later = Vec::new();
    while cache.pool().free() > 0 {
        let admitted = cache.admit_cold(&fake, ROWS, ROWS, |pages| Placement {
            pages, ring: 2, len: 0, ring_from: 0 }).unwrap();
        assert!(admitted.placement.pages.iter().all(|page| !quarantined.contains(page)));
        later.extend(admitted.placement.pages);
    }
    assert!(cache.admit_cold(&fake, ROWS, ROWS, |pages| Placement {
        pages, ring: 2, len: 0, ring_from: 0 }).is_err());
    cache.release(&fake, &later).unwrap();
}

#[test]
fn fatal_rollback_holds_provisional_draft_pages_after_normal_cleanup() {
    let fake = Fake::new(64, 3, 8);
    *fake.draft.borrow_mut() = Some(DraftFixture {
        pool: DraftPagePool::new(8 * 64, 3, 4096, 23).unwrap(), bindings: vec![None; 3],
    });
    let mut cache: PrefixCache<Shared> = PrefixCache::new(fake.layout(),
        config(8, 8), None).unwrap();
    fake.fail_draft_admission.set(true);
    fake.fail_drain.set(true);
    assert!(matches!(cache.admit_cold(&fake, 64, 64, |pages| Placement {
        pages, ring: 0, len: 0, ring_from: 0 }), Err(PrefixError::Rollback { .. })));
    let held = fake.draft.borrow().as_ref().unwrap().bindings[0].unwrap();
    fake.fail_draft_admission.set(false);
    fake.fail_drain.set(false);
    let mut failed = Placement { pages: Vec::new(), ring: 0, len: 0, ring_from: 0 };
    fake.discard(&mut failed).unwrap();
    let mut draft = fake.draft.borrow_mut();
    let draft = draft.as_mut().unwrap();
    assert_eq!(draft.pool.free(), 7, "normal cleanup cannot free provisional quarantined pages");
    assert!(draft.pool.bind(0, 0).is_err(), "quarantined slot remains occupied");
    assert!(draft.pool.frontier(held).is_err());
    let next = draft.pool.bind(1, 0).unwrap();
    let reservation = draft.pool.reserve(next, 0, 7 * 64).unwrap();
    let later = draft.pool.destinations(reservation).unwrap();
    assert!(later.iter().all(|&row| row >= 64), "first physical page never recycles");
    assert!(draft.pool.bind(2, 0).and_then(|b| draft.pool.reserve(b, 0, 64)).is_err());
}

/// Copy engine wrapper declaring an attached KV vault (`has_vault() == true`) while recording
/// any unexpected `SlabPool` chunk allocations.
struct VaultAttached {
    inner: Shared,
    chunks_allocated: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

impl VaultAttached {
    fn new(inner: Shared) -> Self {
        Self {
            inner,
            chunks_allocated: std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        }
    }
}

impl PinnedMemory for VaultAttached {
    fn allocate_chunk(&mut self, bytes: usize) -> anyhow::Result<HostChunk> {
        self.chunks_allocated
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.inner.allocate_chunk(bytes)
    }
    fn release_chunk(&mut self, chunk: HostChunk) -> anyhow::Result<()> {
        self.inner.release_chunk(chunk)
    }
}

impl CopyEngine for VaultAttached {
    fn d2h(&mut self, stream: Stream, src: DeviceRange, dst: HostRange) -> anyhow::Result<()> {
        self.inner.d2h(stream, src, dst)
    }
    fn h2d(&mut self, stream: Stream, src: HostRange, dst: DeviceRange) -> anyhow::Result<()> {
        self.inner.h2d(stream, src, dst)
    }
    fn record(&mut self, stream: Stream) -> anyhow::Result<Event> {
        self.inner.record(stream)
    }
    fn completed(&mut self, event: Event) -> anyhow::Result<bool> {
        self.inner.completed(event)
    }
    fn wait(&mut self, event: Event, budget_ns: u64) -> anyhow::Result<bool> {
        self.inner.wait(event, budget_ns)
    }
    fn now_ns(&self) -> u64 {
        self.inner.now_ns()
    }
    fn has_vault(&self) -> bool {
        true
    }
}

#[test]
fn zero_byte_tier_keeps_transport_iff_vault_attached_and_preserves_v10_equivalence() {
    let fake = Fake::new(400, 8, 42);

    // 1. Non-vault engine with `bytes == 0` OR `entries == 0` MUST hit `_ => None` (v10 identical).
    for (entries, host_bytes) in [(20, 0), (0, 0), (0, 1 << 20)] {
        let host = (
            HostConfig {
                bytes: host_bytes,
                chunk_bytes: if host_bytes > 0 { 256 << 10 } else { 0 },
                ..HostConfig::default()
            },
            Shared(fake.mem.clone()),
        );
        let mut cache: PrefixCache<Shared> = PrefixCache::new(fake.layout(), config(entries, fake.slots), Some(host)).unwrap();
        assert!(
            cache.host_engine().is_none() && cache.host_engine_mut().is_none(),
            "non-vault engine must drop when disabled (entries={entries}, host_bytes={host_bytes})"
        );
        assert!(cache.host_config().is_none());
        assert!(cache.stats().host.is_none());
    }

    // 2. Vault-attached engine with `bytes == 0` retains `host_engine_mut()` with zero SlabPool
    //    chunks and matches v10 device-only behavior across every audited `self.host` call site.
    let vault_engine = VaultAttached::new(Shared(fake.mem.clone()));
    let chunks_zero = vault_engine.chunks_allocated.clone();
    let host = (HostConfig { bytes: 0, ..HostConfig::default() }, vault_engine);
    let mut cache = PrefixCache::new(fake.layout(), config(20, fake.slots), Some(host)).unwrap();
    assert!(cache.host_engine().is_some());
    assert!(cache.host_engine_mut().is_some());
    assert!(cache.host_config().is_none());
    assert_eq!(chunks_zero.load(std::sync::atomic::Ordering::Relaxed), 0);

    // Exercise capture, hit, miss (promote), compatible/media peek, prefill_hold, tick, release,
    // stats, and clear — verifying zero host stores/hits/promotions and v10 equivalence.
    let prompt = seq(100, 14);
    let (_, _, p) = serve_with(&mut cache, &fake, 0, &prompt, &seq(5000, 3), 64);
    cache.prefill_hold().unwrap();
    cache.tick();
    assert_eq!(cache.peek(&prompt, false), 14);
    assert_eq!(cache.peek_media(&prompt, &[], false), 14);
    assert_eq!(cache.peek_media_compatible(&prompt, &[], false, &|_, _| true), 14);
    // The incompatible prompt is considered once. A disabled host tier must not
    // attempt promotion and then rescan the same device entries.
    let checks = Cell::new(0);
    let cold = cache.admit_native_compatible(&fake, &prompt, &prompt, &[], 64, false,
        Some(&|_, _| { checks.set(checks.get() + 1); false }),
        |pages| Placement { pages, ring: 2, len: 0, ring_from: 0 }).unwrap();
    assert_eq!((cold.resume, checks.get()), (0, 1));
    cache.release(&fake, &cold.placement.pages).unwrap();
    let miss = seq(999, 10);
    assert_eq!(cache.peek(&miss, false), 0);
    assert_eq!(cache.peek_media_compatible(&miss, &[], false, &|_, _| true), 0);
    let (resume, _, p_miss) = serve_with(&mut cache, &fake, 1, &miss, &[], 32);
    assert_eq!(resume, 0);
    cache.release(&fake, &p.pages).unwrap();
    cache.release(&fake, &p_miss.pages).unwrap();
    let stats = cache.stats();
    assert!(stats.host.is_none());
    assert_eq!(stats.host_store_skips, 0);
    assert_eq!(stats.host_hits, 0);
    assert_eq!(stats.host_promotions, 0);
    assert_eq!(stats.marks_lost, 0);
    assert_eq!(chunks_zero.load(std::sync::atomic::Ordering::Relaxed), 0);
    cache.clear(&fake).unwrap();

    // 3. Vault-attached engine with `entries == 0` STILL retains `host_engine_mut()` with a
    //    disabled `HostCache` (0 SlabPool chunks) even when `host_config.bytes > 0`!
    for host_bytes in [0u64, 1 << 20] {
        let vault_engine = VaultAttached::new(Shared(fake.mem.clone()));
        let chunks = vault_engine.chunks_allocated.clone();
        let host = (
            HostConfig {
                bytes: host_bytes,
                chunk_bytes: if host_bytes > 0 { 256 << 10 } else { 0 },
                ..HostConfig::default()
            },
            vault_engine,
        );
        let mut cache: PrefixCache<VaultAttached> = PrefixCache::new(fake.layout(), config(0, fake.slots), Some(host)).unwrap();
        assert!(
            cache.host_engine().is_some() && cache.host_engine_mut().is_some(),
            "vault engine must be retained even with entries == 0 (host_bytes={host_bytes})"
        );
        assert!(cache.host_config().is_none(), "prefix host tier must stay disabled when entries == 0");
        assert!(cache.stats().host.is_none());
        assert_eq!(chunks.load(std::sync::atomic::Ordering::Relaxed), 0, "zero SlabPool chunks allocated");
    }
}

#[test]
fn disabled_cache_is_a_plain_allocator() {
    let fake = Fake::new(8, 2, 0);
    let mut cache = cache(&fake, 0, 1 << 20);
    let (resume, _, a) = serve(&mut cache, &fake, 0, &seq(1, 20), &[], 20);
    let (resume2, _, b) = serve(&mut cache, &fake, 1, &seq(1, 11), &[], 12);
    assert_eq!((resume, resume2), (0, 0));
    assert!(cache.admit(&fake, &seq(1, 4), 4, false, |pages| Placement { pages, ring: 0, len: 0, ring_from: 0 }).is_err());
    cache.release(&fake, &a.pages).unwrap();
    cache.release(&fake, &b.pages).unwrap();
    assert_eq!((cache.pool().free(), cache.stats().captures_prompt), (8, 0));
}

/// A copy engine whose registrations cover none of the family's device memory.
struct Unregistered(Shared);

impl PinnedMemory for Unregistered {
    fn allocate_chunk(&mut self, bytes: usize) -> anyhow::Result<HostChunk> { self.0.allocate_chunk(bytes) }
    fn release_chunk(&mut self, chunk: HostChunk) -> anyhow::Result<()> { self.0.release_chunk(chunk) }
}

impl CopyEngine for Unregistered {
    fn check_registered(&self, ranges: &[DeviceRange]) -> anyhow::Result<()> {
        anyhow::ensure!(ranges.is_empty(), "snapshot copy address is not registered");
        Ok(())
    }
    fn d2h(&mut self, stream: Stream, src: DeviceRange, dst: HostRange) -> anyhow::Result<()> { self.0.d2h(stream, src, dst) }
    fn h2d(&mut self, stream: Stream, src: HostRange, dst: DeviceRange) -> anyhow::Result<()> { self.0.h2d(stream, src, dst) }
    fn record(&mut self, stream: Stream) -> anyhow::Result<Event> { self.0.record(stream) }
    fn completed(&mut self, event: Event) -> anyhow::Result<bool> { self.0.completed(event) }
    fn wait(&mut self, event: Event, budget_ns: u64) -> anyhow::Result<bool> { self.0.wait(event, budget_ns) }
    fn now_ns(&self) -> u64 { self.0.now_ns() }
}

/// #421: a family whose snapshot segments lie outside the copy engine's registered buffers
/// fails the capture loudly, before any store is issued, instead of counting a failed store.
#[test]
fn host_store_refuses_snapshot_segments_outside_registered_buffers() {
    let fake = Fake::new(24, 4, 8);
    let host = HostConfig { bytes: 1 << 20, chunk_bytes: 1 << 16, min_tokens: 1, ..HostConfig::default() };
    let mut cache = PrefixCache::new(fake.layout(), config(8, fake.slots),
        Some((host, Unregistered(Shared(fake.mem.clone()))))).unwrap();
    let tokens = seq(100, 16);
    let mut p = cache.admit_cold(&fake, tokens.len(), tokens.len(), |pages| Placement {
        pages, ring: 0, len: 0, ring_from: 0 }).unwrap().placement;
    let logits = fake.forward(&mut p, &tokens).unwrap();
    let error = cache.capture(&fake, SnapshotKind::Prompt, &tokens, &p, After::from_logits(&logits, true)).unwrap_err();
    assert!(matches!(&error, PrefixError::Host(message) if message.contains("registered buffers")), "{error}");
    assert_eq!(cache.stats().host.unwrap().stores_issued, 0);
}

#[test]
fn host_tier_restores_evicted_snapshots_exactly() {
    let fake = Fake::new(24, 4, 8);
    let mut cache = cache(&fake, 8, 1 << 20);
    let system = seq(100, 16);
    let mut first = system.clone();
    first.extend(seq(1000, 10));
    let mut second = system.clone();
    second.extend(seq(2000, 10));
    for (ring, prompt) in [(0, &first), (1, &second)] {
        let (_, _, p) = serve(&mut cache, &fake, ring, prompt, &[], 26);
        // The store stream runs ahead of anything the family does next: a snapshot published
        // before its capture copies drained would be stored with stale bytes.
        fake.mem.borrow_mut().advance(10_000_000);
        cache.tick();
        cache.release(&fake, &p.pages).unwrap();
    }
    let host = cache.stats().host.unwrap();
    assert_eq!(host.stores_completed, 2);
    // The second request computed the common 16 tokens (4 full pages) itself, so it keeps its own.
    assert_eq!((host.pages_copied, host.pages_shared), (7 + 7, 0));
    // Evict both from the device.
    cache.clear(&fake).unwrap();
    assert_eq!(cache.pool().free(), 24);
    // The first conversation comes back: promoted from the host tier, then continued exactly.
    let mut next = first.clone();
    next.extend(seq(3000, 5));
    let (resume, _, mut p) = serve(&mut cache, &fake, 2, &next, &[], 40);
    assert_eq!(resume, first.len());
    let stats = cache.stats();
    assert_eq!((stats.host_promotions, stats.mark_promotions, stats.host.unwrap().restores), (1, 0, 1));
    let mut longer = next.clone();
    longer.push(7);
    fake.forward(&mut p, &longer).unwrap();
    cache.release(&fake, &p.pages).unwrap();
}

#[test]
fn draft_pressure_evicts_only_retention_and_guarantees_live_proposal_credit() {
    let fake = Fake::new(256, 3, 16);
    let draft_tokens = 12 * 64;
    let bytes = fake.draft_range(0).addr as usize + draft_tokens * ROW;
    *fake.mem.borrow_mut() = StubCopyEngine::new(CopyModel::default(), bytes, 1 << 26);
    *fake.draft.borrow_mut() = Some(DraftFixture {
        pool: DraftPagePool::new(draft_tokens, 3, 4096, 23).unwrap(), bindings: vec![None; 3],
    });
    let mut cache: PrefixCache<Shared> = PrefixCache::new(fake.layout(),
        config(16, 16), None).unwrap();
    for n in 0..10 {
        let tokens = seq(100 + n, 64);
        let mut p = cache.admit_cold(&fake, 64, 64,
            |pages| Placement { pages, ring: 0, len: 0, ring_from: 0 }).unwrap().placement;
        let logits = fake.forward(&mut p, &tokens).unwrap();
        {
            let mut draft = fake.draft.borrow_mut();
            let draft = draft.as_mut().unwrap();
            let binding = draft.bindings[0].unwrap();
            let producer = draft.pool.reserve(binding, 0, 64).unwrap();
            draft.pool.commit(producer, 64).unwrap();
        }
        cache.capture(&fake, SnapshotKind::Turn, &tokens, &p, After::from_logits(&logits, true)).unwrap();
        fake.discard(&mut p).unwrap();
        cache.release(&fake, &p.pages).unwrap();
    }
    assert_eq!(cache.stats().entries_turn, 10);
    let before = fake.draft.borrow().as_ref().unwrap().pool.free();
    assert!(before <= 3);
    let mut live = Vec::new();
    for slot in 0..3 {
        live.push(cache.admit_cold(&fake, 65, 65,
            |pages| Placement { pages, ring: slot, len: 0, ring_from: 0 }).unwrap().placement);
    }
    // Every old draft attachment was revoked, but all target snapshots survive.
    assert_eq!(cache.stats().entries_turn, 10);
    {
        let mut draft = fake.draft.borrow_mut();
        let draft = draft.as_mut().unwrap();
        for slot in 0..3 {
            let binding = draft.bindings[slot].unwrap();
            let rows = draft.pool.reserve(binding, 0, 65).unwrap();
            draft.pool.commit(rows, 65).unwrap();
            let proposal = draft.pool.reserve(binding, 65, 8).unwrap();
            draft.pool.commit(proposal, 0).unwrap();
        }
    }
    for p in &mut live { fake.discard(p).unwrap(); cache.release(&fake, &p.pages).unwrap(); }
    // Draft-only revocation never turns a valid target hit into a miss. Its drafter
    // binds cold at P, with no historical page from a previous slot occupant.
    let prompt = seq(100, 64);
    let mut hit = cache.admit(&fake, &prompt, 0, false,
        |pages| Placement { pages, ring: 0, len: 0, ring_from: 0 }).unwrap();
    assert_eq!(hit.resume, 64);
    let binding = fake.draft.borrow().as_ref().unwrap().bindings[0].unwrap();
    assert_eq!(fake.draft.borrow().as_ref().unwrap().pool.frontier(binding).unwrap(), (64, 64));
    fake.discard(&mut hit.placement).unwrap();
    cache.release(&fake, &hit.placement.pages).unwrap();
    cache.clear(&fake).unwrap();
    assert_eq!(fake.draft.borrow().as_ref().unwrap().pool.free(), 12);
}

/// `clear` right after a capture, with no tick between and the source still running, finishes the
/// host copy before it evicts the device snapshot; a promoted snapshot is evicted the same way.
#[test]
fn clearing_the_device_keeps_a_just_captured_snapshot_on_the_host() {
    let fake = Fake::new(40, 4, 8);
    let mut cache = cache(&fake, 8, 1 << 20);
    let prompt = seq(100, 26);
    let (_, _, source) = serve(&mut cache, &fake, 0, &prompt, &[], 30);
    assert_eq!(cache.stats().host.unwrap().stores_completed, 0, "the copy is still in flight");
    let mut open = vec![source];
    let mut longer = prompt.clone();
    longer.push(7);
    for (ring, tokens) in [(1, &prompt), (2, &longer)] {
        cache.clear(&fake).unwrap();
        assert_eq!(cache.stats().host_evict_uncached, 0);
        let admitted = cache.admit(&fake, tokens, 30, true,
            |pages| Placement { pages, ring, len: 0, ring_from: 0 }).unwrap();
        assert_eq!(admitted.resume, prompt.len());
        assert!(admitted.source.unwrap().host);
        open.push(admitted.placement);
    }
    assert_eq!(cache.stats().host_promotions, 2);
    for p in open { cache.release(&fake, &p.pages).unwrap(); }
}

#[test]
fn typed_draft_pages_follow_target_device_and_host_restores_exactly() {
    for frontier in [63usize, 64, 65] {
        let mut fake = Fake::new(80, 4, 8);
        fake.writable_lag = 1;
        let draft_tokens = 2048;
        let device_bytes = fake.draft_range(0).addr as usize + draft_tokens * ROW;
        *fake.mem.borrow_mut() = StubCopyEngine::new(CopyModel::default(), device_bytes, 1 << 26);
        *fake.draft.borrow_mut() = Some(DraftFixture {
            pool: DraftPagePool::new(draft_tokens, 4, 4096, 23).unwrap(), bindings: vec![None; 4],
        });
        let host = HostConfig { bytes: 1 << 20, chunk_bytes: 1 << 16, min_tokens: 1, ..HostConfig::default() };
        let mut cache = PrefixCache::new(fake.layout(), config(8, 8),
            Some((host, Shared(fake.mem.clone())))).unwrap();
        let tokens = seq(100, frontier);
        let mut p = cache.admit_cold(&fake, frontier, 0,
            |pages| Placement { pages, ring: 0, len: 0, ring_from: 0 }).unwrap().placement;
        let logits = fake.forward(&mut p, &tokens).unwrap();
        {
            let mut state = fake.draft.borrow_mut();
            let state = state.as_mut().unwrap();
            let binding = state.bindings[0].unwrap();
            let reservation = state.pool.reserve(binding, 0, frontier).unwrap();
            for (position, physical) in state.pool.destinations(reservation).unwrap().into_iter().enumerate() {
                let range = DeviceRange { addr: fake.draft_range(0).addr + physical as u64 * ROW as u64, bytes: ROW };
                fake.mem.borrow_mut().write_device(range, &(position as u64 + 1).to_le_bytes());
            }
            state.pool.commit(reservation, frontier).unwrap();
            state.bindings[0] = Some(binding);
        }
        cache.capture(&fake, SnapshotKind::Turn, &tokens, &p, After::from_logits(&logits, true)).unwrap();
        fake.mem.borrow_mut().advance(10_000_000);
        cache.tick();
        assert_eq!(cache.stats().host.unwrap().stores_completed, 1);
        cache.release(&fake, &p.pages).unwrap();
        // First the device attachment, then the same snapshot after device eviction.
        for host_hit in [false, true] {
            if host_hit { cache.clear(&fake).unwrap(); }
            let admitted = cache.admit(&fake, &tokens, 0, false,
                |pages| Placement { pages, ring: 1, len: 0, ring_from: 0 }).unwrap();
            assert_eq!(admitted.resume, frontier);
            fake.forward(&mut { admitted.placement.clone() }, &tokens).unwrap();
            fake.drain().unwrap();
            let mut state = fake.draft.borrow_mut();
            let state = state.as_mut().unwrap();
            let binding = state.bindings[1].unwrap();
            assert_eq!(state.pool.frontier(binding).unwrap(), (0, frontier));
            let proposal = state.pool.reserve(binding, frontier, 1).unwrap();
            let pages = state.pool.page_table(proposal).unwrap();
            for position in 0..frontier {
                let row = pages[position / 64] as u64 * 64 + (position % 64) as u64;
                let range = DeviceRange { addr: fake.draft_range(0).addr + row * ROW as u64, bytes: ROW };
                assert_eq!(fake.mem.borrow().read_device(range), (position as u64 + 1).to_le_bytes());
            }
            state.pool.commit(proposal, 0).unwrap();
            state.pool.release(binding).unwrap();
            state.bindings[1] = None;
            cache.release(&fake, &admitted.placement.pages).unwrap();
        }
        assert_eq!(cache.stats().host_promotions, 1);
        cache.clear(&fake).unwrap();
        let mut state = fake.draft.borrow_mut();
        let state = state.as_mut().unwrap();
        state.pool.release(state.bindings[0].take().unwrap()).unwrap();
        assert_eq!(state.pool.free(), state.pool.capacity());
        assert!(cache.stats().host.unwrap().bytes_used <= 1 << 20);
    }
}

#[test]
fn family_metadata_survives_host_promotion_and_tail_cow() {
    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    struct Metadata { len: usize, logical_pages: usize, generation: u64 }

    struct Family {
        fake: Fake,
        generation: Cell<u64>,
        restored: RefCell<Vec<Metadata>>,
    }
    impl PrefixFamily<Metadata> for Family {
        type Placement = Placement;
        fn layout(&self) -> FamilyLayout { self.fake.layout() }
        fn kv_tier_spec(&self) -> FamilyKvTierSpec { self.fake.kv_tier_spec() }
        fn record_format(&self) -> cuteafd_core::PrefixIdentity {
            cuteafd_core::PrefixIdentity::new("fake_frontier_metadata_v1", cuteafd_core::KvRecords::Native)
        }
        fn pages<'p>(&self, placement: &'p Placement) -> &'p [u32] { &placement.pages }
        fn commit_point(&self, placement: &Placement) -> usize { placement.len }
        fn capture_meta(&self, placement: &Placement, len: usize) -> Result<Metadata, BoxError> {
            if placement.len != len { return Err("metadata must describe the committed frontier".into()); }
            Ok(Metadata { len, logical_pages: len.div_ceil(ROWS), generation: self.generation.get() })
        }
        fn capture(&self, slot: MarkSlot, placement: &Placement, len: usize) -> Result<(), BoxError> {
            self.fake.capture(slot, placement, len)
        }
        fn restore(&self, mark: Option<MarkSlot>, placement: &mut Placement, len: usize) -> Result<(), BoxError> {
            self.fake.restore(mark, placement, len)
        }
        fn restore_with(&self, mark: Option<&Mark>, saved: Option<&Metadata>, placement: &mut Placement,
            plan: &RestorePlan, _context: &RestoreContext<'_>) -> Result<(), BoxError> {
            let saved = saved.ok_or("snapshot lost its family metadata")?;
            if !plan.exact() || saved.len != plan.snapshot_end || saved.len != plan.resume()
                || saved.logical_pages != saved.len.div_ceil(ROWS) || placement.len != 0 {
                return Err("snapshot metadata differs from exact restore plan".into());
            }
            let Some(Mark::Slot(slot)) = mark else { return Err("snapshot lost its arena mark".into()); };
            self.fake.restore(Some(*slot), placement, plan.resume())?;
            self.restored.borrow_mut().push(saved.clone());
            Ok(())
        }
        fn copy_rows(&self, copy: TailCopy) -> Result<(), BoxError> { self.fake.copy_rows(copy) }
        fn drain(&self) -> Result<(), BoxError> { self.fake.drain() }
        fn page_segments(&self, page: u32) -> Vec<DeviceRange> { self.fake.page_segments(page) }
        fn mark_segments(&self, slot: MarkSlot) -> Vec<DeviceRange> { self.fake.mark_segments(slot) }
    }

    let family = Family { fake: Fake::new(64, 4, 4), generation: Cell::new(0), restored: RefCell::new(Vec::new()) };
    let host = HostConfig { bytes: 1 << 20, chunk_bytes: 1 << 16, min_tokens: 1, ..HostConfig::default() };
    let mut cache = PrefixCache::<Shared, Metadata>::new(family.layout(), config(4, 4),
        Some((host, Shared(family.fake.mem.clone())))).unwrap();
    let prompts = [seq(100, 13), seq(1000, 21)];
    for (index, prompt) in prompts.iter().enumerate() {
        family.generation.set(100 + index as u64);
        let mut source = cache.admit(&family, prompt, prompt.len() + 1, false,
            |pages| Placement { pages, ring: index, len: 0, ring_from: 0 }).unwrap().placement;
        let logits = family.fake.forward(&mut source, prompt).unwrap();
        assert!(cache.capture(&family, SnapshotKind::Prompt, prompt, &source,
            After::from_logits(&logits, true)).unwrap());
        family.fake.mem.borrow_mut().advance(10_000_000);
        cache.tick();
        cache.release(&family, &source.pages).unwrap();
    }
    assert_eq!(cache.stats().host.unwrap().stores_completed, 2);
    cache.clear(&family).unwrap();
    assert_eq!(cache.pool().free(), 64);
    // Neither the current capture generation nor a reused arena slot identifies
    // the evicted snapshot: its own metadata must travel through the host tier.
    family.generation.set(u64::MAX);
    for (index, prompt) in prompts.iter().enumerate() {
        let mut next = prompt.clone();
        next.push(9000 + index as u32);
        let copies = cache.stats().cow_copies;
        let admitted = cache.admit(&family, &next, next.len(), false,
            |pages| Placement { pages, ring: index + 2, len: 0, ring_from: 0 }).unwrap();
        assert_eq!(admitted.resume, prompt.len());
        assert!(admitted.source.unwrap().host);
        assert_eq!(cache.stats().cow_copies, copies + 1, "partial tail must be COW");
        let mut restored = admitted.placement;
        family.fake.forward(&mut restored, &next).unwrap();
        cache.release(&family, &restored.pages).unwrap();
    }
    assert_eq!(*family.restored.borrow(), vec![
        Metadata { len: 13, logical_pages: 4, generation: 100 },
        Metadata { len: 21, logical_pages: 6, generation: 101 },
    ]);
    assert_eq!(cache.stats().host_promotions, 2);
    cache.clear(&family).unwrap();
    assert_eq!(cache.pool().free(), 64);

    // A target-only turn must not hide a shorter predictor-complete prompt.
    // Repeat selection on device, then with both entries resident only on host.
    let short = seq(3000, 13);
    let mut long = short.clone();
    long.extend(seq(4000, 8));
    for (tokens, generation, kind) in [(&short, 200, SnapshotKind::Prompt), (&long, 0, SnapshotKind::Turn)] {
        family.generation.set(generation);
        let mut source = cache.admit_cold(&family, tokens.len(), tokens.len(),
            |pages| Placement { pages, ring: 0, len: 0, ring_from: 0 }).unwrap().placement;
        let logits = family.fake.forward(&mut source, tokens).unwrap();
        assert!(cache.capture(&family, kind, tokens, &source, After::from_logits(&logits, true)).unwrap());
        family.fake.mem.borrow_mut().advance(10_000_000);
        cache.tick();
        cache.release(&family, &source.pages).unwrap();
    }
    let mut next = long.clone();
    next.push(5000);
    let complete = |meta: &Metadata, frontier| meta.generation == 200 && meta.len == frontier;
    for host_only in [false, true] {
        if host_only { cache.clear(&family).unwrap(); }
        assert_eq!(cache.peek_media(&next, &[], false), long.len());
        assert_eq!(cache.peek_media_compatible(&next, &[], false, &complete), short.len());
        let hit = cache.admit_native_compatible(&family, &next, &next, &[], next.len(), false,
            Some(&complete), |pages| Placement { pages, ring: 1, len: 0, ring_from: 0 }).unwrap();
        assert_eq!(hit.resume, short.len());
        if host_only { assert!(hit.source.unwrap().host); }
        let mut restored = hit.placement;
        let restored_logits = family.fake.forward(&mut restored, &next).unwrap();
        let mut cold = cache.admit_cold(&family, next.len(), next.len(),
            |pages| Placement { pages, ring: 2, len: 0, ring_from: 0 }).unwrap().placement;
        assert_eq!(restored_logits, family.fake.forward(&mut cold, &next).unwrap());
        for row in next.len().saturating_sub(WINDOW)..next.len() {
            let mem = family.fake.mem.borrow();
            assert_eq!(mem.read_device(family.fake.ring_row(restored.ring, row)),
                mem.read_device(family.fake.ring_row(cold.ring, row)));
        }
        cache.release(&family, &cold.pages).unwrap();
        cache.release(&family, &restored.pages).unwrap();
    }
    let hit = cache.admit_native_compatible(&family, &next, &next, &[], next.len(), false,
        Some(&complete), |pages| Placement { pages, ring: 1, len: 0, ring_from: 0 }).unwrap();
    let mut restored = hit.placement;
    let restored_logits = family.fake.forward(&mut restored, &next).unwrap();
    // A drafting continuation publishes a complete turn, then hits it on
    // the next turn rather than falling back to its original prompt.
    family.generation.set(200);
    assert!(cache.capture(&family, SnapshotKind::Turn, &next, &restored,
        After::from_logits(&restored_logits, true)).unwrap());
    cache.release(&family, &restored.pages).unwrap();
    let mut turn = next.clone();
    turn.push(5001);
    let hit = cache.admit_native_compatible(&family, &turn, &turn, &[], turn.len(), false,
        Some(&complete), |pages| Placement { pages, ring: 3, len: 0, ring_from: 0 }).unwrap();
    assert_eq!(hit.resume, next.len());
    let mut continued = hit.placement;
    let logits = family.fake.forward(&mut continued, &turn).unwrap();
    let mut cold = cache.admit_cold(&family, turn.len(), turn.len(),
        |pages| Placement { pages, ring: 2, len: 0, ring_from: 0 }).unwrap().placement;
    assert_eq!(logits, family.fake.forward(&mut cold, &turn).unwrap());
    for row in turn.len().saturating_sub(WINDOW)..turn.len() {
        let mem = family.fake.mem.borrow();
        assert_eq!(mem.read_device(family.fake.ring_row(continued.ring, row)),
            mem.read_device(family.fake.ring_row(cold.ring, row)));
    }
    cache.release(&family, &cold.pages).unwrap();
    cache.release(&family, &continued.pages).unwrap();
    let reject = |_: &Metadata, _: usize| false;
    let hit = cache.admit_native_compatible(&family, &next, &next, &[], next.len(), false,
        Some(&reject), |pages| Placement { pages, ring: 1, len: 0, ring_from: 0 }).unwrap();
    assert_eq!(hit.resume, 0);
    cache.release(&family, &hit.placement.pages).unwrap();
    cache.clear(&family).unwrap();
}

#[test]
fn host_retention_exceeds_device_banks() {
    let fake = Fake::new(64, 4, 8);
    let mut cache = cache(&fake, 1, 1 << 20);
    let system = seq(100, 16);
    for n in 0..12 {
        let mut prompt = system.clone();
        prompt.extend(seq(1000 + n * 100, 10));
        let (_, _, p) = serve(&mut cache, &fake, 0, &prompt, &[], 26);
        fake.mem.borrow_mut().advance(10_000_000);
        cache.tick();
        cache.release(&fake, &p.pages).unwrap();
    }
    let stats = cache.stats();
    let host = stats.host.unwrap();
    assert_eq!(stats.entries_prompt, 1);
    assert_eq!(host.resident_snapshots, 12);
    assert_eq!(host.host_evictions, 0);
    assert_eq!((host.pages_copied, host.pages_shared), (12 * 7, 0));
    assert_eq!(host.bytes_used, 12 * 7 * (ROWS * ROW) as u64 + 12 * (WINDOW * ROW) as u64);
}

/// A host snapshot restores only into an equal identity: another versioned layout, record
/// geometry, schema, drafter layout or tensor-parallel split is a cold miss, refused before any
/// host copy, and the snapshot still restores once the identity matches again.
#[test]
fn host_snapshot_rejects_a_different_identity_before_copying() {
    use cuteafd_core::{GqaPlaneKvLayout as Planes, GqaRowKvLayout as Rows, KvRecords, KvSplit, MimoKvLayout,
        PrefixIdentity};
    let saved = PrefixIdentity::new("fake_v1", KvRecords::gqa_planes(Planes::Fp8, 2, 256));
    let dflash = |kv| Some(cuteafd_core::DraftRecords::new(cuteafd_core::DraftSpecies::Dflash, kv));
    let drafted = saved.with_draft(dflash(KvRecords::gqa_planes(Planes::Fp8, 8, 128)));
    let swa = PrefixIdentity::new("fake_v1", KvRecords::mimo(MimoKvLayout::I8, 4, 192, 128))
        .with_swa(KvRecords::mimo(MimoKvLayout::I8, 8, 192, 128));
    let bms_plain = PrefixIdentity::new(
        "lfm3_v1",
        KvRecords::gqa_serving_rows(cuteafd_core::GqaRowServingLayout::I4m, 4, 128),
    )
    .with_geometry(&[64, 3, 2048]);
    let bms_rot_base = PrefixIdentity::new(
        "lfm3_v1",
        KvRecords::gqa_serving_rows(cuteafd_core::GqaRowServingLayout::I4mr, 4, 128),
    )
    .with_geometry(&[64, 3, 2048]);
    let bms_rot_a = bms_rot_base.with_rht128_digest(Some([0x11u8; 32]));
    let bms_rot_b = bms_rot_base.with_rht128_digest(Some([0x22u8; 32]));
    let bms_rot_other_geom = PrefixIdentity::new(
        "lfm3_v1",
        KvRecords::gqa_serving_rows(cuteafd_core::GqaRowServingLayout::I4mr, 4, 128),
    )
    .with_geometry(&[64, 4, 2048])
    .with_rht128_digest(Some([0x11u8; 32]));
    for (a, b) in [
        (saved, PrefixIdentity { kv: KvRecords::gqa_planes(Planes::Bf16, 2, 256), ..saved }),
        (saved, PrefixIdentity { kv: KvRecords::gqa_planes(Planes::Fp8, 4, 256), ..saved }),
        (saved, PrefixIdentity { kv: KvRecords::gqa_rows(Rows::Fp8, 2, 256), ..saved }),
        (saved, PrefixIdentity { schema: "fake_v2", ..saved }),
        (saved, drafted),
        (drafted, saved.with_draft(dflash(KvRecords::gqa_planes(Planes::Bf16, 8, 128)))),
        // The same records retained by another drafter species are other snapshot state.
        (drafted, saved.with_draft(Some(cuteafd_core::DraftRecords::new(cuteafd_core::DraftSpecies::Recurrent,
            KvRecords::gqa_planes(Planes::Fp8, 8, 128))))),
        (saved, saved.with_geometry(&[656, 528])),
        (saved, saved.with_split(KvSplit::Heads { ranks: 2 })),
        (saved.with_split(KvSplit::Heads { ranks: 2 }), saved.with_split(KvSplit::Layers { ranks: 2 })),
        (saved.with_split(KvSplit::Layers { ranks: 2 }), saved.with_split(KvSplit::Tokens { ranks: 2 })),
        (swa, swa.with_swa(KvRecords::mimo(MimoKvLayout::Fp8, 8, 192, 128))),
        (bms_plain, bms_rot_a),
        (bms_rot_base, bms_rot_a),
        (bms_rot_a, bms_rot_b),
        (bms_rot_a, bms_rot_other_geom),
    ] {
        assert_ne!(a, b);
        different_record_format_is_cold(a, b);
        different_record_format_is_cold(b, a);
    }
}

/// A device entry whose pages stay resident and whose mark moved to the host is restored only
/// under its capture identity: another identity is a cold admission that allocates no mark and
/// copies nothing from the host; the original identity restores it again.
#[test]
fn spilled_host_mark_on_retained_device_pages_is_refused_under_another_identity() {
    use cuteafd_core::{GqaRowKvLayout, KvRecords, KvSplit, PrefixIdentity};
    let saved = PrefixIdentity::new("fake_v1", KvRecords::gqa_rows(GqaRowKvLayout::Fp8, 2, 256));
    for other in [saved.with_split(KvSplit::Heads { ranks: 2 }),
        PrefixIdentity { kv: KvRecords::gqa_rows(GqaRowKvLayout::Bf16, 2, 256), ..saved }] {
        let fake = Fake::new(24, 4, 8);
        fake.record_format.set(saved);
        let mut cache = cache(&fake, 8, 1 << 20);
        let prompt = seq(100, 26);
        let (_, _, p) = serve(&mut cache, &fake, 0, &prompt, &[], 32);
        fake.mem.borrow_mut().advance(10_000_000);
        cache.tick();
        cache.release(&fake, &p.pages).unwrap();
        let stats = cache.stats();
        assert_eq!(stats.entries_prompt, 1, "the device entry and its pages stay retained");
        assert_eq!(stats.marks_in_use, 0, "its only mark is the host copy");
        let host = stats.host.unwrap();
        fake.record_format.set(other);
        let hit = cache.admit(&fake, &prompt, 32, false,
            |pages| Placement { pages, ring: 1, len: 0, ring_from: 0 }).unwrap();
        assert_eq!(hit.resume, 0);
        let after = cache.stats();
        assert_eq!((after.host_promotions, after.marks_in_use), (0, 0), "no mark allocated");
        let after = after.host.unwrap();
        assert_eq!((after.restores, after.restore_bytes, after.host_hits), (host.restores, host.restore_bytes, host.host_hits),
            "refused before any host copy or hit");
        cache.release(&fake, &hit.placement.pages).unwrap();
        fake.record_format.set(saved);
        let (resume, _, p) = serve(&mut cache, &fake, 2, &prompt, &[], 32);
        assert_eq!(resume, prompt.len());
        assert_eq!(cache.stats().host.unwrap().restores, host.restores + 1, "the host mark restores again");
        cache.release(&fake, &p.pages).unwrap();
    }
}

/// Host page sharing never crosses identities: a capture under B of the same tokens as a
/// resident A snapshot copies its own bytes (other bytes, equal size), so B restores B's rows.
/// The host tier keys snapshots by tokens, so B's replaces A's, and A then admits cold rather
/// than reading B's bytes.
#[test]
fn host_page_sharing_is_partitioned_by_identity() {
    use cuteafd_core::{GqaRowKvLayout, KvRecords, PrefixIdentity};
    let a = PrefixIdentity::new("fake_v1", KvRecords::gqa_rows(GqaRowKvLayout::Fp8, 2, 256));
    let b = PrefixIdentity { kv: KvRecords::gqa_rows(GqaRowKvLayout::Bf16, 2, 128), ..a };
    let fake = Fake::new(24, 4, 8);
    let mut cache = cache(&fake, 8, 1 << 20);
    let prompt = seq(100, 26);
    let capture = |cache: &mut PrefixCache<Shared>, identity, epoch, ring, expect| {
        fake.record_format.set(identity);
        fake.epoch.set(epoch);
        // A decoded token makes the fake read back (and check) every restored page row.
        let (resume, _, p) = serve(cache, &fake, ring, &prompt, &[7], 32);
        assert_eq!(resume, expect, "identity {identity}");
        fake.mem.borrow_mut().advance(10_000_000);
        cache.tick();
        cache.release(&fake, &p.pages).unwrap();
        cache.clear(&fake).unwrap();
    };
    capture(&mut cache, a, 0, 0, 0);
    let shared = cache.stats().host.unwrap().pages_shared;
    capture(&mut cache, b, 1, 1, 0);
    assert_eq!(cache.stats().host.unwrap().pages_shared, shared, "B shares none of A's host pages");
    // Each identity promotes its own snapshot; the fake checks every restored row's bytes.
    capture(&mut cache, b, 1, 2, prompt.len());
    assert_eq!(cache.stats().host_promotions, 1);
    capture(&mut cache, a, 0, 3, 0);
    assert_eq!(cache.stats().host_promotions, 1);
    // A's own capture is back; B now admits cold, and A restores its rows.
    capture(&mut cache, a, 0, 0, prompt.len());
    assert_eq!(cache.stats().host_promotions, 2);
}

fn different_record_format_is_cold(saved: cuteafd_core::PrefixIdentity, other: cuteafd_core::PrefixIdentity) {
    let fake = Fake::new(24, 4, 8);
    fake.record_format.set(saved);
    let mut cache = cache(&fake, 8, 1 << 20);
    let prompt = seq(100, 26);
    let (_, _, p) = serve(&mut cache, &fake, 0, &prompt, &[], 32);
    fake.mem.borrow_mut().advance(10_000_000);
    cache.tick();
    cache.release(&fake, &p.pages).unwrap();
    assert_eq!(cache.stats().host.unwrap().stores_completed, 1);
    cache.clear(&fake).unwrap();
    let hits = cache.stats().host.unwrap().host_hits;
    fake.record_format.set(other);
    let hit = cache.admit(&fake, &prompt, 32, false,
        |pages| Placement { pages, ring: 1, len: 0, ring_from: 0 }).unwrap();
    assert_eq!(hit.resume, 0);
    assert_eq!(cache.stats().host_promotions, 0);
    assert_eq!(cache.stats().host.unwrap().restores, 0);
    assert_eq!(cache.stats().host.unwrap().host_hits, hits, "a rejected snapshot counts no host hit");
    cache.release(&fake, &hit.placement.pages).unwrap();
    fake.record_format.set(saved);
    let (resume, _, p) = serve(&mut cache, &fake, 2, &prompt, &[], 32);
    assert_eq!(resume, prompt.len());
    assert_eq!(cache.stats().host_promotions, 1);
    assert_eq!(cache.stats().host.unwrap().restores, 1);
    cache.release(&fake, &p.pages).unwrap();
}

#[test]
fn pages_only_family_restores_from_device_and_host_without_a_mark() {
    let mut fake = Fake::new(24, 4, 1);
    fake.markless = true;
    let mut cache = cache(&fake, 8, 1 << 20);
    assert_eq!(cache.arena().slots(), 0);
    let prompt = seq(100, 22);
    let (resume, _, p) = serve(&mut cache, &fake, 0, &prompt, &[], 26);
    assert_eq!(resume, 0);
    fake.mem.borrow_mut().advance(10_000_000);
    cache.tick();
    cache.release(&fake, &p.pages).unwrap();
    // A device hit: shared full pages, the copied tail, no mark.
    let mut next = prompt.clone();
    next.extend(seq(3000, 5));
    let (resume, _, p) = serve(&mut cache, &fake, 1, &next, &[], 40);
    assert_eq!(resume, prompt.len());
    fake.mem.borrow_mut().advance(10_000_000);
    cache.tick();
    cache.release(&fake, &p.pages).unwrap();
    assert_eq!(cache.stats().host.unwrap().stores_completed, 2);
    // Evicted from the device, the longer prompt comes back from the host tier, exactly.
    cache.clear(&fake).unwrap();
    assert_eq!(cache.pool().free(), 24);
    let (resume, _, mut q) = serve(&mut cache, &fake, 2, &next, &[], 40);
    assert_eq!(resume, next.len());
    let stats = cache.stats();
    assert_eq!((stats.host_promotions, stats.marks_in_use, stats.host.unwrap().restores), (1, 0, 1));
    let mut longer = next.clone();
    longer.push(7);
    fake.forward(&mut q, &longer).unwrap();
    cache.release(&fake, &q.pages).unwrap();
    cache.clear(&fake).unwrap();
    assert_eq!(cache.pool().free(), 24);
}

/// Idle, one mark per entry of a mark family and none of a pages-only one, on whichever tier: after
/// a capture, a restore from the host and the restored entry's eviction. The host copy of a
/// restored entry is pinned only while that entry needs it for its mark.
#[test]
fn marks_match_entries_after_a_host_restore_and_its_eviction() {
    for (name, fake) in [("pages-only", Fake { markless: true, ..Fake::new(64, 4, 1) }), ("arena", Fake::new(64, 4, 2)),
        ("pooled", Fake::pooled(64, 4))] {
        let mark_family = !fake.markless;
        let mut cache = cache(&fake, 8, 1 << 20);
        let check = |cache: &mut PrefixCache<Shared>, entries: usize, step: &str| {
            fake.mem.borrow_mut().advance(10_000_000);
            cache.tick();
            let stats = cache.stats();
            assert_eq!(stats.entries_prompt + stats.entries_turn, entries, "{name}: {step}");
            assert_eq!(stats.mark_family, mark_family, "{name}: {step}");
            assert_eq!(stats.marks_in_use + stats.marks_on_host, if mark_family { entries } else { 0 }, "{name}: {step}");
            assert_eq!(cache.host_mark_keys().len(), stats.marks_on_host, "{name}: {step}");
            assert_eq!(stats.pages - stats.pages_free, stats.pages_retained, "{name}: {step}");
            assert_eq!((stats.marks_lost, stats.dead_marks), (0, 0), "{name}: {step}");
        };
        let prompts = [seq(100, 22), seq(1000, 13)];
        for prompt in &prompts {
            let (_, _, p) = serve(&mut cache, &fake, 0, prompt, &[], 32);
            cache.release(&fake, &p.pages).unwrap();
        }
        check(&mut cache, 2, "captured");
        cache.clear(&fake).unwrap();
        check(&mut cache, 0, "evicted");
        for (n, prompt) in prompts.iter().enumerate() {
            let (resume, _, p) = serve(&mut cache, &fake, 1, prompt, &[], 32);
            assert_eq!(resume, prompt.len(), "{name}");
            cache.release(&fake, &p.pages).unwrap();
            assert_eq!(cache.stats().host_promotions, n as u64 + 1, "{name}");
            check(&mut cache, n + 1, "restored");
            let key = cache.host_mut().unwrap().peek(prompt).unwrap().key;
            assert_eq!(cache.host_mut().unwrap().pinned(key), mark_family, "{name}");
        }
        cache.clear(&fake).unwrap();
        check(&mut cache, 0, "restored entries evicted");
        for prompt in &prompts {
            let host = cache.host_mut().unwrap();
            let key = host.peek(prompt).unwrap().key;
            assert!(!host.pinned(key), "{name}");
        }
    }
}

/// A pages-only family's restored entries leave their host copies evictable: with the quota full of
/// them, a new snapshot still reaches the host.
#[test]
fn restored_pages_only_entries_do_not_block_the_host_quota() {
    let fake = Fake { markless: true, ..Fake::new(64, 4, 1) };
    // Four two-page snapshots, a chunk each, and one chunk of stand-in tails.
    let host = HostConfig { bytes: 5 * 64, chunk_bytes: 64, min_tokens: 1, ..HostConfig::default() };
    let mut cache = PrefixCache::new(fake.layout(), config(8, 0), Some((host, Shared(fake.mem.clone())))).unwrap();
    let request = |cache: &mut PrefixCache<Shared>, prompt: &[u32]| {
        let (resume, _, p) = serve(cache, &fake, 0, prompt, &[], 16);
        cache.release(&fake, &p.pages).unwrap();
        settle(cache, &fake);
        resume
    };
    let prompts: Vec<_> = (0..4).map(|i| seq(100 + i * 100, 8)).collect();
    for prompt in &prompts { assert_eq!(request(&mut cache, prompt), 0); }
    cache.clear(&fake).unwrap();
    for prompt in &prompts { assert_eq!(request(&mut cache, prompt), 8); }
    assert_eq!(cache.stats().host_promotions, 4);
    let new = seq(1000, 8);
    assert_eq!(request(&mut cache, &new), 0);
    let stats = cache.stats();
    assert_eq!((stats.host_store_skips, stats.host.unwrap().stores_completed), (0, 5));
    cache.clear(&fake).unwrap();
    assert_eq!(request(&mut cache, &new), 8, "the new snapshot comes back from the host");
}

/// Randomized conversations over shared system prompts, with rings reused across requests and a
/// small pool, so eviction, forks, copies and host promotions interleave. Every forward checks its
/// whole context; at the end every page and slot is back.
#[test]
fn torture_interleaved_conversations_stay_exact_and_leak_nothing() {
    for (host_bytes, pooled) in [(0u64, false), (1 << 20, false), (0, true), (1 << 20, true)] {
        // Pool-page marks compete with the rows for the same 40 pages.
        let fake = if pooled { Fake::pooled(40, 4) } else { Fake::new(40, 4, 6) };
        let mut cache = cache(&fake, 3, host_bytes);
        let mut rng = 0x2545_f491_4f6c_dd1du64;
        let mut next = |n: u64| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng % n
        };
        let mut conversations: Vec<Vec<u32>> = (0..4).map(|c| seq(100 * (c % 2 + 1), 9)).collect();
        for step in 0..300 {
            let c = next(4) as usize;
            let mut prompt = conversations[c].clone();
            prompt.extend(seq(10_000 + step * 7, 1 + next(6) as usize));
            if prompt.len() > 60 {
                prompt = seq(100 * (c as u32 % 2 + 1), 9);
            }
            let generated = seq(50_000 + step * 3, next(5) as usize);
            let capacity = prompt.len() + generated.len() + next(4) as usize;
            let (_, tokens, p) = serve(&mut cache, &fake, c, &prompt, &generated, capacity);
            conversations[c] = tokens;
            fake.mem.borrow_mut().advance(1_000_000);
            cache.tick();
            cache.release(&fake, &p.pages).unwrap();
        }
        let stats = cache.stats();
        assert!(stats.hits > 50, "{stats:?}");
        // Idle: every used page belongs to a retained snapshot (its rows or its mark), every
        // mark to an entry.
        assert_eq!(stats.pages - stats.pages_free, stats.pages_retained, "{stats:?}");
        let retained_marks = if stats.host.is_some() { 0 } else { stats.entries_prompt + stats.entries_turn };
        assert_eq!(stats.marks_in_use, retained_marks, "host-off retains marks; completed host writes free them: {stats:?}");
        assert_eq!(stats.mark_pages, if pooled { MARK_PAGES * stats.marks_in_use } else { 0 }, "{stats:?}");
        cache.clear(&fake).unwrap();
        assert_eq!((cache.pool().free(), cache.arena().in_use(), cache.stats().mark_pages), (40, 0, 0), "{stats:?}");
        assert_eq!((cache.pool().capacity(), cache.pool().reserved()), (40, usize::from(pooled)));
    }
}

/// Prefill `prompt` from `resume` in `plan`'s chunks, capturing its intermediate points (the way
/// serve-mimo does), then the prompt-end snapshot.
fn serve_with_points(cache: &mut PrefixCache<Shared>, fake: &Fake, ring: usize, prompt: &[u32], boundaries: &[usize],
    policy: PointPolicy) -> (usize, Placement) {
    let admitted = cache.admit(fake, prompt, prompt.len() + 4, false,
        |pages| Placement { pages, ring, len: 0, ring_from: 0 }).unwrap();
    let mut placement = admitted.placement;
    let resume = admitted.resume;
    if resume == prompt.len() {
        return (resume, placement);
    }
    let plan = plan_points(resume, prompt.len(), 5, boundaries, fake.capture_reach(), 1, policy);
    for (index, &end) in plan.chunks.iter().enumerate() {
        fake.forward(&mut placement, &prompt[..end]).unwrap();
        for &(_, point) in plan.points.iter().filter(|&&(chunk, _)| chunk == index) {
            assert!(cache.capture(fake, SnapshotKind::Prompt, &prompt[..point], &placement, After::default()).unwrap());
        }
    }
    let logits = fake.forward(&mut placement, prompt).unwrap();
    cache.capture(fake, SnapshotKind::Prompt, prompt, &placement, After::from_logits(&logits, true)).unwrap();
    (resume, placement)
}

#[test]
fn divergent_suffixes_restore_exactly_from_the_deepest_shared_point() {
    let fake = Fake::new(128, 4, 16);
    let mut cache = cache(&fake, 16, 0);
    // Messages start at 0, 12, 23 and 37; the prompt is 40 tokens (chunks of 5 rows).
    let prompt = seq(100, 40);
    let policy = PointPolicy { gap: 10, boundaries: 2, per_request: 4 };
    let (resume, a) = serve_with_points(&mut cache, &fake, 0, &prompt, &[0, 12, 23, 37], policy);
    assert_eq!(resume, 0);
    // Periodic 10, 20, 30 and boundaries 23, 37: the cap keeps the four deepest (20, 23, 30,
    // 37), plus the prompt-end snapshot.
    assert_eq!(cache.stats().captures_prompt, 5);
    cache.release(&fake, &a.pages).unwrap();
    for (diverge, expected) in [(38, 37), (36, 30), (29, 23), (22, 20), (15, 0), (7, 0)] {
        let mut other = prompt[..diverge].to_vec();
        other.extend(seq(9000 + diverge as u32 * 10, 6));
        let (resume, mut b) = serve_with_points(&mut cache, &fake, 1, &other, &[], PointPolicy { gap: 0, boundaries: 0,
            per_request: 0 });
        assert_eq!(resume, expected, "diverging at {diverge}");
        // Every context row (pages and ring) of the continuation is exact.
        let mut longer = other.clone();
        longer.push(1);
        fake.forward(&mut b, &longer).unwrap();
        cache.release(&fake, &b.pages).unwrap();
    }
    // A point more than the family's reach behind the commit point is refused, not approximated.
    let admitted = cache.admit(&fake, &seq(5000, 30), 30, false,
        |pages| Placement { pages, ring: 2, len: 0, ring_from: 0 }).unwrap();
    let mut p = admitted.placement;
    fake.forward(&mut p, &seq(5000, 30)).unwrap();
    assert!(matches!(cache.capture(&fake, SnapshotKind::Prompt, &seq(5000, 21), &p, After::default()),
        Err(PrefixError::Frontier { tokens: 21, committed: 30, reach: 8 })));
    assert!(cache.capture(&fake, SnapshotKind::Prompt, &seq(5000, 22), &p, After::default()).unwrap());
    cache.release(&fake, &p.pages).unwrap();
    cache.clear(&fake).unwrap();
    assert_eq!(cache.pool().free(), 128);
}

#[test]
fn rewritten_assistant_turn_restores_the_stable_message_boundary() {
    for boundaries in [0, 1] {
        let fake = Fake::new(128, 4, 16);
        let mut cache = cache(&fake, 16, 0);
        let user_end = 24;
        let mut prompt = seq(100, user_end);
        prompt.extend(seq(1000, 8)); // assistant generation/thinking suffix
        let policy = PointPolicy { gap: 0, boundaries, per_request: 4 };
        let (_, mut placement) = serve_with_points(&mut cache, &fake, 0, &prompt, &[0, 12, user_end], policy);
        let mut turn = prompt.clone();
        turn.extend(seq(2000, 3));
        let logits = fake.forward(&mut placement, &turn).unwrap();
        assert!(cache.capture(&fake, SnapshotKind::Turn, &turn, &placement, After::from_logits(&logits, true)).unwrap());
        assert!(cache.stats().captures_prompt > 0 && cache.stats().captures_turn > 0);
        cache.release(&fake, &placement.pages).unwrap();
        // Rendering a later user drops the old assistant's thinking suffix.
        let mut next = prompt[..user_end].to_vec();
        next.extend(seq(3000, 16));
        let (resume, mut restored) = serve_with_points(&mut cache, &fake, 1, &next, &[], PointPolicy::default());
        assert_eq!(resume, if boundaries == 0 { 0 } else { user_end });
        next.push(42);
        fake.forward(&mut restored, &next).unwrap();
        cache.release(&fake, &restored.pages).unwrap();
        cache.clear(&fake).unwrap();
        assert_eq!(cache.pool().free(), 128);
    }
}

/// Opt-in partial reuse (`PREFIX_PARTIAL=on`): a partial match shares pages below the replay
/// window and restarts the positional state there; the page rows it shares stay exact and the
/// snapshot it came from is untouched (its later exact restore still checks every row).
#[test]
fn opt_in_partial_reuse_replays_the_window_without_touching_shared_pages() {
    let mut fake = Fake::new(64, 4, 8);
    fake.rule = ReuseRule { align: ROWS, replay: Some(WINDOW), seal: cuteafd_core::prefix::Seal::Off };
    let mut cache = cache(&fake, 4, 0);
    let prompt = seq(100, 30);
    let (_, _, a) = serve(&mut cache, &fake, 0, &prompt, &[], 30);
    cache.release(&fake, &a.pages).unwrap();
    let mut other = prompt[..27].to_vec();
    other.extend(seq(900, 5));
    let (resume, _, b) = serve(&mut cache, &fake, 1, &other, &[], 40);
    assert_eq!(resume, 24 - WINDOW);
    assert_eq!(cache.stats().partial_hits, 1);
    cache.release(&fake, &b.pages).unwrap();
    let mut longer = prompt.clone();
    longer.push(5);
    let (resume, _, c) = serve(&mut cache, &fake, 2, &longer, &[], 40);
    assert_eq!((resume, cache.stats().partial_hits), (30, 1), "an exact ancestor saves more");
    cache.release(&fake, &c.pages).unwrap();
}

/// Agentic sessions: every turn leaves a prompt-end and a turn-end snapshot, so a session that
/// forks from any earlier turn (a retry, a subagent, an edited later message) restores the
/// deepest turn it still shares, byte-exactly, and prefills only its own suffix.
#[test]
fn sessions_fork_from_the_deepest_earlier_turn() {
    let fake = Fake::new(160, 4, 16);
    let mut cache = cache(&fake, 8, 0);
    let mut conversation = seq(100, 20);
    let mut turn_ends = Vec::new();
    for turn in 0..3u32 {
        let (_, tokens, p) = serve(&mut cache, &fake, 0, &conversation, &seq(1000 * (turn + 1), 7), 64);
        cache.release(&fake, &p.pages).unwrap();
        turn_ends.push(tokens.len());
        conversation = tokens;
        conversation.extend(seq(5000 + turn * 10, 5)); // tool result / next user message
    }
    for (turn, &end) in turn_ends.iter().enumerate() {
        let mut fork = conversation[..end].to_vec();
        fork.extend(seq(7000 + turn as u32 * 10, 6));
        let (resume, _, mut p) = serve(&mut cache, &fake, 1, &fork, &[], 64);
        assert_eq!(resume, end, "fork after turn {turn}");
        let mut longer = fork.clone();
        longer.push(3);
        fake.forward(&mut p, &longer).unwrap();
        cache.release(&fake, &p.pages).unwrap();
    }
}

#[test]
fn failed_store_release_keeps_device_pages_mark_and_host_slabs() {
    use cuteafd_hostcache::copy::CopyFault;
    for pooled in [false, true] {
        let fake = if pooled { Fake::pooled(24, 2) } else { Fake::new(24, 2, 4) };
        let mut cache = cache(&fake, 2, 1 << 20);
        fake.mem.borrow_mut().inject(CopyFault::StreamStalls(Stream::Store));
        let prompt = seq(700, 13);
        let (_, _, placement) = serve(&mut cache, &fake, 0, &prompt, &[], 20);
        cache.release(&fake, &placement.pages).unwrap();
        let free = cache.pool().free();
        let marks = cache.stats().marks_in_use;
        let held = cache.stats().host.unwrap().bytes_used;
        assert!(free < 24 && marks > 0 && held > 0);
        for _ in 0..2 {
            assert!(cache.clear(&fake).is_err());
            assert_eq!(cache.pool().free(), free);
            assert_eq!(cache.stats().marks_in_use, marks);
            assert_eq!(cache.stats().host.unwrap().bytes_used, held);
        }
        // The entry was never removed: its exact positional state still restores.
        let (resume, _, mut restored) = serve(&mut cache, &fake, 1, &prompt, &[], 20);
        assert_eq!(resume, prompt.len());
        let mut continuation = prompt;
        continuation.push(99);
        fake.forward(&mut restored, &continuation).unwrap();
        cache.release(&fake, &restored.pages).unwrap();
    }
}

/// Pool-page marks: a capture takes its mark's pages from the pool beside the snapshot's rows,
/// a device hit restores the ring from them, and the host tier stores rows and mark together
/// and brings both back into fresh pages; every forward checks every context row exactly.
#[test]
fn pool_page_marks_round_trip_exactly_on_the_device_and_through_the_host_tier() {
    let fake = Fake::pooled(32, 4);
    let mut cache = cache(&fake, 8, 1 << 20);
    assert_eq!((cache.arena().slots(), cache.layout().mark_store),
        (0, MarkStore::Pool { pages: MARK_PAGES, reserved: 1 }));
    let prompt = seq(100, 22);
    let (resume, _, p) = serve(&mut cache, &fake, 0, &prompt, &[], 26);
    assert_eq!(resume, 0);
    let stats = cache.stats();
    assert_eq!((stats.marks_in_use, stats.mark_pages, stats.mark_slots), (1, MARK_PAGES, 0));
    // 7 placement pages, the snapshot's copied tail page and its mark's pages.
    assert_eq!(cache.pool().free(), 32 - 7 - 1 - MARK_PAGES);
    fake.mem.borrow_mut().advance(10_000_000);
    cache.tick();
    cache.release(&fake, &p.pages).unwrap();
    // A device hit: the ring comes back from the mark's pages.
    let mut next = prompt.clone();
    next.extend(seq(3000, 5));
    let (resume, _, mut q) = serve(&mut cache, &fake, 1, &next, &[], 40);
    assert_eq!(resume, prompt.len());
    let mut longer = next.clone();
    longer.push(7);
    fake.forward(&mut q, &longer).unwrap();
    fake.mem.borrow_mut().advance(10_000_000);
    cache.tick();
    cache.release(&fake, &q.pages).unwrap();
    assert_eq!(cache.stats().host.unwrap().stores_completed, 2);
    // Evicted from the device (rows and marks), the longer prompt comes back from the host tier
    // into fresh pages, rows and mark, and continues exactly.
    cache.clear(&fake).unwrap();
    assert_eq!((cache.pool().free(), cache.stats().mark_pages), (32, 0));
    let mut fork = next.clone();
    fork.extend(seq(5000, 3));
    let (resume, _, mut r) = serve(&mut cache, &fake, 2, &fork, &[], 40);
    assert_eq!(resume, next.len());
    let stats = cache.stats();
    assert_eq!((stats.host_promotions, stats.mark_promotions, stats.host.unwrap().restores), (1, 1, 2));
    let mut longest = fork.clone();
    longest.push(9);
    fake.forward(&mut r, &longest).unwrap();
    cache.release(&fake, &r.pages).unwrap();
    cache.clear(&fake).unwrap();
    assert_eq!((cache.pool().free(), cache.arena().in_use()), (32, 0));
}

/// Pool-page marks under pressure: a capture into a full pool evicts the least recently used
/// snapshot, rows and mark, for its own mark pages. The fake has no arena slot and no device
/// memory beyond the pool and its rings, so no mark can live anywhere but in pool pages.
#[test]
fn a_capture_into_a_full_pool_evicts_for_its_mark_pages() {
    let fake = Fake::pooled(10, 2);
    let mut cache = cache(&fake, 8, 0);
    let (_, _, a) = serve(&mut cache, &fake, 0, &seq(100, 12), &[], 12);
    cache.release(&fake, &a.pages).unwrap();
    // A's snapshot: its three page-aligned rows pages and its mark's two.
    assert_eq!((cache.pool().free(), cache.stats().mark_pages), (10 - 3 - MARK_PAGES, MARK_PAGES));
    // B runs on four pages; its prompt snapshot needs two mark pages with one free: A goes.
    let (_, _, b) = serve(&mut cache, &fake, 1, &seq(200, 16), &[], 16);
    let stats = cache.stats();
    assert_eq!((stats.evictions, stats.captures_prompt, stats.capture_skips), (1, 2, 0));
    assert_eq!((stats.entries_prompt, stats.marks_in_use, stats.mark_pages), (1, 1, MARK_PAGES));
    assert_eq!(cache.arena().slots(), 0);
    cache.release(&fake, &b.pages).unwrap();
    assert_eq!(cache.pool().free(), 10 - 4 - MARK_PAGES);
    // B's snapshot restores exactly (ring from its mark pages); A's is gone.
    let (resume, _, mut b2) = serve(&mut cache, &fake, 1, &seq(200, 16), &[], 20);
    assert_eq!(resume, 16);
    let mut longer = seq(200, 16);
    longer.push(5);
    fake.forward(&mut b2, &longer).unwrap();
    cache.release(&fake, &b2.pages).unwrap();
    let (resume, _, a2) = serve(&mut cache, &fake, 0, &seq(100, 12), &[], 12);
    assert_eq!(resume, 0);
    cache.release(&fake, &a2.pages).unwrap();
    cache.clear(&fake).unwrap();
    assert_eq!(cache.pool().free(), 10);
}

/// With every page held by a running request nothing can be evicted: the capture is skipped
/// and counted, holds no page, and leaves the request's own rows and ring alone.
#[test]
fn a_capture_with_nothing_to_evict_is_skipped_and_counted() {
    let fake = Fake::pooled(6, 2);
    let mut cache = cache(&fake, 8, 0);
    let prompt = seq(100, 18);
    let admitted = cache.admit(&fake, &prompt, 20, false, |pages| Placement { pages, ring: 0, len: 0, ring_from: 0 })
        .unwrap();
    let mut a = admitted.placement;
    let logits = fake.forward(&mut a, &prompt).unwrap();
    // Five pages run A; its snapshot needs a copied tail page and two mark pages, one is free.
    assert_eq!(cache.pool().free(), 1);
    assert!(!cache.capture(&fake, SnapshotKind::Prompt, &prompt, &a, After::from_logits(&logits, true)).unwrap());
    let stats = cache.stats();
    assert_eq!((stats.capture_skips, stats.captures_prompt, stats.entries_prompt, stats.mark_pages), (1, 0, 0, 0));
    assert_eq!(cache.pool().free(), 1);
    let mut longer = prompt.clone();
    longer.push(1);
    fake.forward(&mut a, &longer).unwrap();
    cache.release(&fake, &a.pages).unwrap();
    assert_eq!(cache.pool().free(), 6);
}

/// Pool-page marks with the host tier on: under pressure a capture evicts the least recently
/// used snapshot only once its rows and mark reached pinned RAM (the eviction waits for the
/// write-behind copy still in flight), and a later request brings both back into fresh pages
/// and continues exactly.
#[test]
fn pool_mark_evictions_reach_the_host_tier_and_come_back_exactly() {
    let fake = Fake::pooled(10, 3);
    let mut cache = cache(&fake, 8, 1 << 20);
    let first = seq(100, 12);
    let (_, _, a) = serve(&mut cache, &fake, 0, &first, &[], 12);
    cache.release(&fake, &a.pages).unwrap();
    // The second prompt's snapshot needs the first one's pages; nothing has advanced the copy
    // clock, so the first snapshot's store is still in flight when it is evicted.
    let (_, _, b) = serve(&mut cache, &fake, 1, &seq(200, 16), &[], 16);
    cache.release(&fake, &b.pages).unwrap();
    let stats = cache.stats();
    let host = stats.host.clone().unwrap();
    assert_eq!((stats.evictions, stats.host_evict_waits, stats.host_evict_uncached), (1, 1, 0), "{stats:?}");
    assert_eq!((host.stores_completed, stats.entries_prompt), (1, 1), "{stats:?}");
    // The first conversation continues: rows and mark come back from RAM (evicting the second
    // snapshot, again only after its copy landed), and every context row checks out.
    let mut next = first.clone();
    next.push(5);
    let (resume, _, mut c) = serve(&mut cache, &fake, 2, &next, &[], 16);
    assert_eq!(resume, first.len());
    let stats = cache.stats();
    assert_eq!((stats.host_promotions, stats.host.unwrap().restores, stats.evictions, stats.host_evict_waits), (1, 1, 2, 2));
    let mut longer = next.clone();
    longer.push(6);
    fake.forward(&mut c, &longer).unwrap();
    cache.release(&fake, &c.pages).unwrap();
    cache.clear(&fake).unwrap();
    assert_eq!((cache.pool().free(), cache.stats().mark_pages), (10, 0));
}

/// A mark on page 0 poisons the stand-in every forward reads for masked rows (GLM 5.3 Flash's
/// decode sparse MLA reads record slot 0 for every masked candidate and weights it by zero, and
/// 0 x NaN is NaN). Unreserved, the free list hands page 0 to the second request's mark and its
/// next forward fails; with page 0 reserved no allocation ever takes it.
#[test]
fn a_mark_never_lands_on_the_stand_in_page() {
    for reserved in [false, true] {
        let fake = if reserved { Fake::pooled(8, 2) } else { Fake::pooled_unreserved(8, 2) };
        let mut cache = cache(&fake, 4, 0);
        // A takes the first page handed out, its mark the next two; evicted, page 0 (unreserved)
        // goes back under the mark's pages.
        let (_, _, a) = serve(&mut cache, &fake, 0, &seq(100, 4), &[], 4);
        assert_eq!(a.pages, vec![if reserved { 1 } else { 0 }]);
        cache.release(&fake, &a.pages).unwrap();
        cache.clear(&fake).unwrap();
        // B's mark takes the two pages freed first: 0 and 1 unreserved.
        let prompt = seq(200, 4);
        let (_, _, mut b) = serve(&mut cache, &fake, 1, &prompt, &[], 8);
        let mut longer = prompt.clone();
        longer.push(9);
        match (reserved, fake.forward(&mut b, &longer)) {
            (false, Err(error)) => assert!(error.contains("stand-in"), "{error}"),
            (true, Ok(_)) => {}
            (reserved, outcome) => panic!("reserved {reserved}: {outcome:?}"),
        }
        cache.release(&fake, &b.pages).unwrap();
        cache.clear(&fake).unwrap();
    }
}

/// A pool-page layout must hold a mark of at least one page in its unreserved pages; an arena
/// family keeps its arena.
#[test]
fn pool_page_layouts_are_checked() {
    let fake = Fake::pooled(4, 1);
    for (pages, reserved) in [(0, 1), (5, 1), (2, 4), (1, 5)] {
        let layout = FamilyLayout { mark_store: MarkStore::Pool { pages, reserved }, ..fake.layout() };
        assert!(matches!(PrefixCache::<Shared>::new(layout, config(2, 0), None), Err(PrefixError::Layout(_))));
    }
    let fits = FamilyLayout { mark_store: MarkStore::Pool { pages: 4, reserved: 1 }, ..fake.layout() };
    assert_eq!(PrefixCache::<Shared>::new(fits, config(2, 0), None).unwrap().pool().capacity(), 4);
    let markless = FamilyLayout { mark_bytes: 0, ..fake.layout() };
    assert!(matches!(PrefixCache::<Shared>::new(markless, config(2, 0), None), Err(PrefixError::Layout(_))));
    let arena = Fake::new(4, 1, 3);
    assert_eq!(PrefixCache::<Shared>::new(arena.layout(), config(2, 3), None).unwrap().arena().slots(), 3);
}

#[test]
fn usage_provenance_survives_device_and_host_restore() {
    let fake = Fake::new(24,4,8);
    let mut cache = cache(&fake,8,1 << 20);
    let prompt = seq(100,26);
    cache.capture_session(Some("creating-request".into()));
    let (_,_,p) = serve(&mut cache,&fake,0,&prompt,&[],40);
    let device = cache.admit(&fake,&prompt,40,false,
        |pages| Placement {pages,ring:1,len:0,ring_from:0}).unwrap();
    let source = device.source.unwrap();
    assert!(!source.host, "an in-flight mark is still a device hit");
    assert_eq!(source.session.as_deref(), Some("creating-request"));
    cache.release(&fake,&device.placement.pages).unwrap();
    fake.mem.borrow_mut().advance(10_000_000);
    cache.tick();
    cache.release(&fake,&p.pages).unwrap();
    cache.capture_session(Some("unrelated-request".into()));
    let mut next = prompt.clone(); next.extend(seq(200,5));
    for full in [false,true] {
        if full { cache.clear(&fake).unwrap(); }
        let admitted = cache.admit(&fake,&next,40,false,|pages| Placement {pages,ring:1,len:0,ring_from:0}).unwrap();
        let source = admitted.source.unwrap();
        assert_eq!(source.session.as_deref(),Some("creating-request"));
        assert!(source.host, "completed marks and full promotions both restore host bytes");
        cache.release(&fake,&admitted.placement.pages).unwrap();
    }
}

#[test]
fn private_step_forks_cow_abort_and_failures_preserve_live_lease() {
    let fake = Fake::new(8, 2, 0);
    let mut cache = cache(&fake, 0, 0);
    let mut placement = cache.admit_cold(&fake, 5, 5,
        |pages| Placement { pages, ring: 0, len: 0, ring_from: 0 }).unwrap().placement;
    let tokens = seq(1, 5);
    fake.forward(&mut placement, &tokens).unwrap();
    let free = cache.pool().free();
    assert!(cache.fork_step(&fake, &[], 5, 6).is_err());
    assert!(cache.fork_step(&fake, &placement.pages, 5, 4).is_err());
    assert!(cache.fork_step(&fake, &placement.pages, 5, 100).is_err());
    assert_eq!(cache.pool().free(), free);
    let proposal = cache.fork_step(&fake, &placement.pages, 5, 9).unwrap();
    assert_eq!(proposal[0], placement.pages[0]);
    assert_ne!(proposal[1], placement.pages[1]);
    assert_eq!(cache.pool().refs(placement.pages[0]), 2);
    cache.release(&fake, &proposal).unwrap();
    assert_eq!(cache.pool().free(), free);
    fake.forward(&mut placement, &tokens).unwrap();
    fake.fail_copy.set(true);
    assert!(cache.fork_step(&fake, &placement.pages, 5, 9).is_err());
    assert_eq!(cache.pool().free(), free);
    assert_eq!(cache.pool().refs(placement.pages[0]), 1);
    fake.fail_drain.set(true);
    assert!(cache.fork_step(&fake, &placement.pages, 5, 9).is_err());
    assert_eq!(cache.stats().quarantined, 1);
    assert_eq!(cache.pool().free(), free - 2);
    assert_eq!(cache.pool().refs(placement.pages[0]), 2);
    fake.fail_drain.set(false);
    fake.fail_copy.set(false);
    fake.forward(&mut placement, &tokens).unwrap();
    cache.release(&fake, &placement.pages).unwrap();
}

/// Item #1596: a request ending without a turn snapshot frees its pages through `release` while
/// `PrefixCache::dirty == false` and an async GPU BMS commit seal is still queued on the family's
/// compute stream. A subsequent host-cache promotion (`promote`) allocates those LIFO-recycled
/// pages and must drain the family stream unconditionally before `HostCache::restore` writes onto
/// them on the independent `Stream::Restore`, or the late seal will overwrite the restored KV.
#[test]
fn host_promote_drains_pending_async_bms_seal_after_non_dirty_release() {
    for markless in [false, true] {
        let mut fake = Fake::new(16, 4, 4);
        fake.markless = markless;
        let mut pc = cache(&fake, 4, 1 << 20);
        let prompt_a = seq(100, 2 * ROWS);

        // 1. Capture prompt A, mirror it to the host tier, and evict it from device so only host holds it.
        let (_, _, pa) = serve(&mut pc, &fake, 0, &prompt_a, &[], prompt_a.len() + ROWS);
        pc.release(&fake, &pa.pages).unwrap();
        fake.mem.borrow_mut().advance(10_000_000);
        pc.tick();
        pc.clear(&fake).unwrap();
        assert_eq!(pc.retained_entry_count(), 0);
        assert_eq!(pc.pool().free(), pc.pool().capacity());

        // 2. Admit request B cold (leaves `dirty == false`), enqueue an async GPU BMS commit seal on
        // its pages, then retire B without a turn snapshot (`release` with `dirty == false`).
        let cold_b = pc
            .admit_cold(&fake, prompt_a.len(), prompt_a.len(), |pages| Placement {
                pages,
                ring: 1,
                len: 0,
                ring_from: 0,
            })
            .unwrap()
            .placement;
        let b_pages = cold_b.pages.clone();
        for &page in &b_pages {
            fake.queue_async_page_write(page, 0xEE);
        }
        let drains_before_release = fake.drains.get();
        pc.release(&fake, &b_pages).unwrap();
        assert_eq!(
            fake.drains.get(),
            drains_before_release,
            "non-dirty release intentionally skips family.drain on the compute-only path"
        );
        assert_eq!(
            fake.queue.borrow().len(),
            b_pages.len(),
            "async BMS commit seals are still queued on the compute stream after non-dirty release"
        );

        // 3. Admit request C matching prompt A -> host-cache promotion reuses B's LIFO-freed pages.
        let prompt_c = [prompt_a.as_slice(), &[999]].concat();
        let drains_before_promote = fake.drains.get();
        let mut restored = pc
            .admit(&fake, &prompt_c, prompt_c.len(), false, |pages| Placement {
                pages,
                ring: 2,
                len: 0,
                ring_from: 0,
            })
            .unwrap();
        assert_eq!(restored.resume, prompt_a.len());
        assert!(restored.source.as_ref().is_some_and(|s| s.host));
        assert_eq!(pc.stats().host_promotions, 1);
        assert!(
            fake.drains.get() > drains_before_promote,
            "host-cache promote must drain the family stream unconditionally even when dirty == false (markless={markless})"
        );
        assert!(
            restored.placement.pages.iter().any(|p| b_pages.contains(p)),
            "LIFO page pool must actually recycle B's freed pages for the regression test to bind"
        );

        // 4. Advance C with `forward`, which flushes any remaining queued stream work and checks every
        // restored KV byte against prompt A. Without the unconditional drain before `HostCache::restore`,
        // B's queued `0xEE` seal write would flush AFTER restore and corrupt C's restored pages.
        fake.forward(&mut restored.placement, &prompt_c)
            .expect("late BMS seal must have flushed before host-cache restore wrote recycled pages");
        pc.release(&fake, &restored.placement.pages).unwrap();
    }
}

/// Item #1596 sibling path (`MarkStore::Pool`, e.g. GLM-5.3 Flash): when a device hit has its mark
/// offloaded to host RAM, `restore_mark` allocates fresh pool pages via `take_mark_pages()` and
/// writes host mark bytes into them on `Stream::Restore`. It must drain the family stream before
/// `HostCache::restore_mark_with_draft` so a pending async GPU BMS seal on those LIFO-recycled
/// pool pages cannot overwrite the restored mark.
#[test]
fn host_mark_restore_on_pool_marks_drains_pending_async_bms_seal_after_non_dirty_release() {
    let fake = Fake::pooled(16, 4);
    let mut pc = cache(&fake, 4, 1 << 20);
    let prompt_a = seq(200, 2 * ROWS);

    // 1. Capture prompt A on a `MarkStore::Pool` family, let host store finish so A's KV pages
    // stay resident on device while its mark lives only on host (`entry.mark == None`).
    let (_, _, pa) = serve(&mut pc, &fake, 0, &prompt_a, &[], prompt_a.len() + ROWS);
    pc.release(&fake, &pa.pages).unwrap();
    fake.mem.borrow_mut().advance(10_000_000);
    pc.tick();
    assert_eq!(pc.stats().marks_in_use, 0);
    assert_eq!(pc.stats().marks_on_host, 1);

    // 2. Admit request B cold (`dirty == false`), enqueue async GPU BMS commit seals on its pool
    // pages, and retire B without a turn snapshot so those pages sit at the top of the LIFO free list.
    let cold_b = pc
        .admit_cold(&fake, MARK_PAGES * ROWS, MARK_PAGES * ROWS, |pages| Placement {
            pages,
            ring: 1,
            len: 0,
            ring_from: 0,
        })
        .unwrap()
        .placement;
    let b_pages = cold_b.pages.clone();
    assert_eq!(b_pages.len(), MARK_PAGES);
    for &page in &b_pages {
        fake.queue_async_page_write(page, 0xEE);
    }
    let drains_before_release = fake.drains.get();
    pc.release(&fake, &b_pages).unwrap();
    assert_eq!(fake.drains.get(), drains_before_release);
    assert_eq!(fake.queue.borrow().len(), MARK_PAGES);

    // 3. Admit request C matching prompt A: device hit on KV pages + host mark restore into
    // `take_mark_pages()` (which recycles `b_pages` LIFO).
    let prompt_c = [prompt_a.as_slice(), &[777]].concat();
    let drains_before_admit = fake.drains.get();
    let mut restored = pc
        .admit(&fake, &prompt_c, prompt_c.len(), false, |pages| Placement {
            pages,
            ring: 2,
            len: 0,
            ring_from: 0,
        })
        .unwrap();
    assert_eq!(restored.resume, prompt_a.len());
    assert_eq!(pc.stats().host_promotions, 0);
    assert_eq!(pc.stats().mark_promotions, 1);
    assert!(
        fake.drains.get() > drains_before_admit,
        "restore_mark must drain before HostCache::restore_mark_with_draft writes recycled pool pages"
    );

    // 4. `forward` checks both KV pages and the restored positional ring window: if B's queued
    // `0xEE` write ran after `restore_mark_with_draft`, `restore_pages` copied corrupted mark bytes
    // into C's ring and `forward` fails.
    fake.forward(&mut restored.placement, &prompt_c)
        .expect("late BMS seal must have flushed before host mark restore wrote recycled pool pages");
    pc.release(&fake, &restored.placement.pages).unwrap();
}

/// Item #1596 fail-closed check: if the unconditional drain fails during host-cache `promote` or
/// `restore_mark` (even when `dirty == false`), admission returns `PrefixError::Drain`, skips the
/// host-to-device copy, and quarantines the newly allocated destination pages/mark.
#[test]
fn host_restore_quarantines_allocated_storage_when_unconditional_drain_fails() {
    // Part 1: `promote` fail-closed drain error when `dirty == false`.
    {
        let fake = Fake::new(16, 4, 4);
        let mut pc = cache(&fake, 4, 1 << 20);
        let prompt_a = seq(300, 2 * ROWS);
        let (_, _, pa) = serve(&mut pc, &fake, 0, &prompt_a, &[], prompt_a.len() + ROWS);
        pc.release(&fake, &pa.pages).unwrap();
        fake.mem.borrow_mut().advance(10_000_000);
        pc.tick();
        pc.clear(&fake).unwrap();

        let free_before = pc.pool().free();
        let arena_free_before = pc.arena().free();
        let host_restores_before = pc.stats().host_promotions;
        fake.fail_drain.set(true);
        let err = pc
            .admit(&fake, &prompt_a, prompt_a.len(), false, |pages| Placement {
                pages,
                ring: 1,
                len: 0,
                ring_from: 0,
            })
            .err()
            .expect("promote must fail closed when unconditional drain fails");
        assert!(matches!(err, PrefixError::Drain { .. }), "expected Drain error, got {err:?}");
        assert_eq!(pc.stats().host_promotions, host_restores_before);
        assert_eq!(pc.stats().quarantined, 1);
        assert_eq!(pc.pool().free(), free_before - 2);
        assert_eq!(pc.arena().free(), arena_free_before - 1);
        fake.fail_drain.set(false);
    }

    // Part 2: `restore_mark` (`MarkStore::Pool`) fail-closed drain error when `dirty == false`.
    {
        let fake = Fake::pooled(16, 4);
        let mut pc = cache(&fake, 4, 1 << 20);
        let prompt_a = seq(400, 2 * ROWS);
        let (_, _, pa) = serve(&mut pc, &fake, 0, &prompt_a, &[], prompt_a.len() + ROWS);
        pc.release(&fake, &pa.pages).unwrap();
        fake.mem.borrow_mut().advance(10_000_000);
        pc.tick();

        let free_before = pc.pool().free();
        fake.fail_drain.set(true);
        let err = pc
            .admit(&fake, &prompt_a, prompt_a.len(), false, |pages| Placement {
                pages,
                ring: 1,
                len: 0,
                ring_from: 0,
            })
            .err()
            .expect("restore_mark must fail closed when unconditional drain fails");
        assert!(matches!(err, PrefixError::Drain { .. }), "expected Drain error, got {err:?}");
        assert_eq!(pc.stats().mark_promotions, 0);
        assert_eq!(pc.stats().quarantined, 1);
        assert_eq!(pc.pool().free(), free_before - MARK_PAGES);
        fake.fail_drain.set(false);
    }
}

#[test]
fn two_slot_host_working_set_retains_pages_and_promotes_only_marks_under_pressure() {
    for pooled in [false, true] {
        let fake = if pooled { Fake::pooled(160, 4) } else { Fake::new(160, 4, 2) };
        let mut cache = cache(&fake, 12, 1 << 20);
        let mut frontiers = Vec::new();
        for i in 0..6 {
            let prompt = seq(100 + i * 100, 13);
            let generated = seq(1000 + i * 100, 3);
            let (_, turn, p) = serve(&mut cache, &fake, 0, &prompt, &generated, 20);
            cache.release(&fake, &p.pages).unwrap();
            assert!(cache.stats().marks_in_use <= 2);
            frontiers.extend([prompt, turn]);
        }
        fake.mem.borrow_mut().advance(10_000_000);
        cache.tick();
        assert_eq!(cache.stats().marks_in_use, 0);
        assert_eq!(cache.stats().entries_prompt + cache.stats().entries_turn, 12);
        assert!(cache.stats().capture_stalls > 0);
        let pages_before = cache.stats().pages_retained;
        for frontier in frontiers {
            let mut next = frontier.clone();
            next.push(9999);
            let admitted = cache.admit(&fake, &next, 20, false,
                |pages| Placement { pages, ring: 1, len: 0, ring_from: 0 }).unwrap();
            assert_eq!(admitted.resume, frontier.len());
            assert!(admitted.source.unwrap().host);
            let mut p = admitted.placement;
            fake.forward(&mut p, &next).unwrap();
            cache.release(&fake, &p.pages).unwrap();
            assert_eq!(cache.stats().marks_in_use, 0);
        }
        assert_eq!(cache.stats().pages_retained, pages_before);
        assert_eq!((cache.stats().mark_promotions, cache.stats().host_promotions), (12, 0));
        assert_eq!((cache.stats().host_hits, cache.stats().device_hits), (12, 0));
    }
}

#[test]
fn split_draft_marks_roundtrip_host_promotions() {
    let fake = Fake { split_mark: true, ..Fake::new(160, 4, 2) };
    let mut cache = cache(&fake, 12, 1 << 20);
    for i in 0..6 {
        let (_, _, placement) = serve(&mut cache, &fake, 0, &seq(100 + i * 100, 13),
            &seq(1000 + i * 100, 3), 20);
        cache.release(&fake, &placement.pages).unwrap();
    }
    fake.mem.borrow_mut().advance(10_000_000);
    cache.tick();
    let mut next = seq(100, 13);
    next.push(9999);
    for (ring, full) in [(1, false), (2, true)] {
        if full { cache.clear(&fake).unwrap(); }
        assert_eq!(cache.stats().marks_in_use, 0);
        for slot in 0..fake.slots {
            let range = fake.draft_mark_segments(MarkSlot(slot as u32)).unwrap()[0];
            fake.mem.borrow_mut().write_device(range, &[POISON; WINDOW * ROW / 2]);
        }
        let mut hit = cache.admit(&fake, &next, 20, false,
            |pages| Placement { pages, ring, len: 0, ring_from: 0 }).unwrap();
        assert_eq!(hit.resume, next.len() - 1);
        assert!(hit.source.unwrap().host);
        fake.forward(&mut hit.placement, &next).unwrap();
        cache.release(&fake, &hit.placement.pages).unwrap();
        assert_eq!((cache.stats().mark_promotions, cache.stats().host_promotions), (1, u64::from(full)));
    }
}

#[test]
fn lagging_predictor_readers_and_writer_cannot_mutate_retained_snapshot() {
    for frontier in [255, 256, 257, 512] {
        for lag in [1, 5] {
            for queued in [false, true] {
                let fake = Fake { writable_lag: lag, ..Fake::new(600, 4, 2) };
                let mut cache = cache(&fake, 2, 0);
                let tokens = seq(100, frontier);
                let build = |ring| move |pages| Placement { pages, ring, len: 0, ring_from: 0 };
                let mut writer = cache.admit_cold(&fake, frontier, frontier + 1, build(0)).unwrap().placement;
                fake.forward(&mut writer, &tokens).unwrap();
                if queued {
                    assert_eq!(cache.queue_capture(&fake, SnapshotKind::Turn, &tokens, &[], &writer,
                        After::default()).unwrap(), Captured::Done);
                } else {
                    assert!(cache.capture(&fake, SnapshotKind::Turn, &tokens, &writer, After::default()).unwrap());
                }
                fake.drain().unwrap();
                let row = |p: &Placement, position: usize| fake.page_row(p.pages[position / ROWS], position % ROWS);
                let snapshot = |p: &Placement| (0..frontier).map(|i|
                    fake.mem.borrow().read_device(row(p, i)).to_vec()).collect::<Vec<_>>();
                let original = snapshot(&writer);
                // A writer can close its own pending row after retaining the snapshot.
                fake.mem.borrow_mut().write_device(row(&writer, frontier - lag), &value(4, &[900]));
                let mut continuation = tokens.clone();
                continuation.push(903);
                let first = cache.admit(&fake, &continuation, frontier + 1, false, build(1)).unwrap();
                assert_eq!(first.resume, frontier);
                fake.drain().unwrap();
                assert_eq!(snapshot(&first.placement), original);
                fake.mem.borrow_mut().write_device(row(&first.placement, frontier - lag), &value(4, &[901]));
                let second = cache.admit(&fake, &continuation, frontier + 1, false, build(2)).unwrap();
                assert_eq!(second.resume, frontier);
                fake.drain().unwrap();
                assert_eq!(snapshot(&second.placement), original);
                fake.mem.borrow_mut().write_device(row(&second.placement, frontier - lag), &value(4, &[902]));
                assert_eq!(fake.mem.borrow().read_device(row(&first.placement, frontier - lag)), &value(4, &[901]));
                let third = cache.admit(&fake, &continuation, frontier + 1, false, build(3)).unwrap();
                assert_eq!(third.resume, frontier);
                fake.drain().unwrap();
                assert_eq!(snapshot(&third.placement), original, "frontier={frontier} lag={lag} queued={queued}");
                for placement in [&writer, &first.placement, &second.placement, &third.placement] {
                    cache.release(&fake, &placement.pages).unwrap();
                }
                cache.clear(&fake).unwrap();
                assert_eq!(cache.pool().free(), fake.pages);
            }
        }
    }
}

#[test]
fn predictor_inclusive_host_pages_do_not_deduplicate_by_target_tokens() {
    let fake = Fake { writable_lag: 1, ..Fake::new(600, 2, 2) };
    let mut cache = cache(&fake, 2, 1 << 20);
    let tokens = seq(100, 256);
    let mut writer = cache.admit_cold(&fake, 256, 257,
        |pages| Placement { pages, ring: 0, len: 0, ring_from: 0 }).unwrap().placement;
    fake.forward(&mut writer, &tokens).unwrap();
    let row = |p: &Placement| fake.page_row(p.pages[255 / ROWS], 255 % ROWS);
    fake.mem.borrow_mut().write_device(row(&writer), &value(4, &[900]));
    assert!(cache.capture(&fake, SnapshotKind::Prompt, &tokens, &writer, After::default()).unwrap());
    fake.mem.borrow_mut().advance(10_000_000);
    cache.tick();
    fake.mem.borrow_mut().write_device(row(&writer), &value(4, &[901]));
    assert!(cache.capture(&fake, SnapshotKind::Turn, &tokens, &writer, After::default()).unwrap());
    fake.mem.borrow_mut().advance(10_000_000);
    cache.tick();
    cache.release(&fake, &writer.pages).unwrap();
    cache.clear(&fake).unwrap();
    let mut continuation = tokens.clone();
    continuation.push(902);
    let restored = cache.admit(&fake, &continuation, 257, false,
        |pages| Placement { pages, ring: 1, len: 0, ring_from: 0 }).unwrap();
    assert_eq!(restored.resume, 256);
    assert!(restored.source.unwrap().host);
    fake.drain().unwrap();
    assert_eq!(fake.mem.borrow().read_device(row(&restored.placement)), value(4, &[901]));
    cache.release(&fake, &restored.placement.pages).unwrap();
    cache.clear(&fake).unwrap();
}

/// #2582: the `context_load` pattern on a staged-mark family with the host tier on (two device
/// mark slots, the shipped default). One retained base, a warm wave of base + distinct suffix
/// (each captures a prompt and a turn), then a timed wave with new suffixes: every timed request
/// must restore the whole base exactly. Bases below and above the host tier's own minimum.
#[test]
fn a_short_shared_base_survives_the_warm_wave_on_two_staging_slots() {
    const HOST_MIN: u32 = 32;
    for pooled in [false, true] {
        for base_len in [14usize, 40] {
            for wave in [1usize, 3] {
                let fake = if pooled { Fake::pooled(400, 8) } else { Fake::new(400, 8, 2) };
                let host = HostConfig { bytes: 1 << 22, chunk_bytes: 1 << 16, min_tokens: HOST_MIN, ..HostConfig::default() };
                let mut cache = PrefixCache::new(fake.layout(), config(20, fake.slots),
                    Some((host, Shared(fake.mem.clone())))).unwrap();
                let settle = |cache: &mut PrefixCache<Shared>| { fake.mem.borrow_mut().advance(10_000_000); cache.tick(); };
                let base = seq(100, base_len);
                let (_, _, p) = serve(&mut cache, &fake, 0, &base, &seq(5000, 3), 64);
                cache.release(&fake, &p.pages).unwrap();
                settle(&mut cache);
                let suffixed = |phase: u32, i: usize| {
                    let mut prompt = base.clone();
                    prompt.extend(seq(10_000 + phase * 1000 + i as u32 * 10, 5));
                    prompt
                };
                for (phase, name) in [(1u32, "warm"), (2, "timed")] {
                    let promoted = cache.stats().mark_promotions;
                    for i in 0..wave {
                        let prompt = suffixed(phase, i);
                        let (resume, _, mut p) = serve(&mut cache, &fake, 1 + i, &prompt, &seq(20_000 + i as u32 * 10, 4), 64);
                        assert_eq!(resume, base_len, "pooled {pooled} base {base_len} C{wave}: {name} request {i}");
                        let mut longer = prompt.clone();
                        longer.extend(seq(20_000 + i as u32 * 10, 4));
                        longer.push(7);
                        fake.forward(&mut p, &longer).unwrap();
                        cache.release(&fake, &p.pages).unwrap();
                    }
                    // Settled marks went to the host: the base's mark came back through the
                    // host round trip, and the forwards above found every row exact.
                    assert!(cache.stats().mark_promotions > promoted, "{name}: no host mark restore");
                    settle(&mut cache);
                }
                // An exact repeat of the base restores from the host with the first token's logits
                // of a fresh prefill and no forward.
                let admitted = cache.admit(&fake, &base, 64, true,
                    |pages| Placement { pages, ring: 7, len: 0, ring_from: 0 }).unwrap();
                assert_eq!(admitted.resume, base_len);
                assert!(admitted.source.as_ref().unwrap().host);
                // The fake's logits are a pure function of the tokens a fresh prefill reads.
                let v = u64::from_le_bytes(value(3, &base));
                let fresh: Vec<f32> = (0..8).map(|i| ((v >> (i * 8)) & 0xff) as f32).collect();
                assert_eq!(admitted.after.unwrap().logits.unwrap().to_vec(), fresh);
                let mut p = admitted.placement;
                let mut longer = base.clone();
                longer.push(3);
                fake.forward(&mut p, &longer).unwrap();
                cache.release(&fake, &p.pages).unwrap();
                // The base and every turn short of the host minimum went to the host tier.
                assert_eq!(cache.host_config().unwrap().min_tokens, 1);
                assert_eq!(cache.stats().host.unwrap().stores_skipped, 0);
                // Idle: every entry holds one mark, on the device or only on the host.
                let stats = cache.stats();
                assert!(stats.mark_family && stats.marks_in_use <= 2);
                assert_eq!(stats.marks_in_use + stats.marks_on_host, stats.entries_prompt + stats.entries_turn);
                cache.clear(&fake).unwrap();
                assert_eq!(cache.pool().free(), cache.pool().capacity());
            }
        }
    }
}

/// #2783: once all host slabs are pinned by device retention, newer captures
/// must still displace idle old leaves and preserve the common turn across fanout.
#[test]
fn full_host_quota_recycles_old_marks_and_keeps_new_turn_exact() {
    for pooled in [false, true] {
        let fake = if pooled { Fake::pooled(400, 8) } else { Fake::new(400, 8, 2) };
        // One mark per 64-byte chunk, two KV pages per chunk. Sixteen disjoint
        // one-page snapshots fill twenty-four chunks while both device slots stay free.
        let host = HostConfig { bytes: 24 * 64, chunk_bytes: 64, min_tokens: 1, ..HostConfig::default() };
        let quota = host.bytes;
        let mut cache = PrefixCache::new(fake.layout(), config(40, fake.slots),
            Some((host, Shared(fake.mem.clone())))).unwrap();
        let settle = |cache: &mut PrefixCache<Shared>| { fake.mem.borrow_mut().advance(10_000_000); cache.tick(); };
        for i in 0..16 {
            let (_, _, p) = serve(&mut cache, &fake, 0, &seq(100 + i * 100, 4), &[], 8);
            cache.release(&fake, &p.pages).unwrap();
            settle(&mut cache);
        }
        assert_eq!(cache.stats().marks_on_host, 16);
        assert_eq!(cache.stats().host.unwrap().bytes_used, quota);
        // Another restore has its own pin. Reclaiming the engine's retention
        // pin would not actually free this snapshot and must not retire it.
        let protected = cache.host_mark_keys()[0];
        cache.host_mut().unwrap().pin(protected);
        let (_, base, p) = serve(&mut cache, &fake, 0, &seq(2000, 9), &seq(3000, 3), 24);
        cache.release(&fake, &p.pages).unwrap();
        settle(&mut cache);
        assert!(cache.host_mark_keys().contains(&protected));
        cache.host_mut().unwrap().release_pin(protected);
        assert_eq!(cache.stats().marks_in_use, 0);
        for i in 0..3u32 {
            let mut next = base.clone();
            next.extend(seq(4000 + i * 100, 3));
            let (resume, turn, mut p) = serve(&mut cache, &fake, 1, &next, &seq(5000 + i * 100, 3), 24);
            assert_eq!(resume, base.len(), "pooled={pooled} follow-up={i}");
            // Verify all cached bytes, not only the hit length.
            let mut longer = turn.clone(); longer.push(9000);
            fake.forward(&mut p, &longer).unwrap();
            cache.release(&fake, &p.pages).unwrap();
            settle(&mut cache);
            assert_eq!(cache.stats().marks_in_use, 0);
            let restored = cache.admit(&fake, &longer, 24, false,
                |pages| Placement { pages, ring: 2, len: 0, ring_from: 0 }).unwrap();
            assert_eq!(restored.resume, turn.len());
            assert!(restored.source.as_ref().unwrap().host);
            let mut p = restored.placement;
            fake.forward(&mut p, &longer).unwrap();
            cache.release(&fake, &p.pages).unwrap();
        }
        let stats = cache.stats();
        assert_eq!(stats.host_store_skips, 0);
        assert!(stats.host.as_ref().unwrap().host_evictions > 0);
        assert!(stats.host.unwrap().bytes_used <= quota);
        assert_eq!((stats.dead_marks, stats.restore_failures), (0, 0));
    }
}

/// Regression for #1762: when a same-`(kind, tokens)` host commit is refused because an earlier
/// snapshot is still pinned (e.g. a held restore barrier pin), the new device entry keeps its
/// device mark and remains reusable without promoting from the host tier.
#[test]
fn refused_host_commit_keeps_device_mark_and_entry_reusable() {
    let fake = Fake::new(64, 4, 2);
    let mut cache = cache(&fake, 8, 1 << 20);
    let settle = |cache: &mut PrefixCache<Shared>| {
        fake.mem.borrow_mut().advance(10_000_000);
        cache.tick();
    };
    let prompt = seq(100, 16);
    let (_, _, p) = serve(&mut cache, &fake, 0, &prompt, &[], 24);
    cache.release(&fake, &p.pages).unwrap();
    settle(&mut cache);
    assert_eq!(cache.stats().marks_on_host, 1);
    assert_eq!(cache.stats().marks_in_use, 0);
    let key1 = cache.host_mark_keys()[0];
    assert!(cache.host_mut().unwrap().pinned(key1));

    // Hold an extra pin on the committed host snapshot (simulating a held restore barrier pin)
    // so evicting the first device entry leaves it pinned on the host.
    cache.host_mut().unwrap().pin(key1);
    store_again(&mut cache, &fake, &prompt);
    assert_eq!((cache.stats().marks_in_use, cache.arena().in_use()), (1, 1));
    settle(&mut cache);

    let stats = cache.stats();
    let host = stats.host.unwrap();
    assert_eq!((host.stores_completed, host.stores_failed, host.stores_replaced), (1, 1, 0));
    assert_eq!((stats.marks_in_use, stats.marks_on_host, cache.arena().in_use()), (1, 0, 1));
    assert!(cache.host_mark_keys().is_empty());
    assert!(cache.host_mut().unwrap().pinned(key1));
    assert!(cache.host_mut().unwrap().payload(key1).is_some());

    // The entry with the refused host commit keeps its device mark and serves reuse directly.
    let promotions_before = stats.host_promotions;
    let mut next = prompt.clone();
    next.extend(seq(200, 4));
    let mut reused = cache.admit(&fake, &next, next.len(), false,
        |pages| Placement { pages, ring: 1, len: 0, ring_from: 0 }).unwrap();
    assert_eq!(reused.resume, prompt.len());
    assert!(!reused.source.as_ref().unwrap().host, "must reuse device entry with its kept mark");
    assert_eq!(cache.stats().host_promotions, promotions_before);
    fake.forward(&mut reused.placement, &next).unwrap();
    cache.release(&fake, &reused.placement.pages).unwrap();

    // Once the extra pin drops, recapturing replaces the old host snapshot cleanly.
    cache.host_mut().unwrap().release_pin(key1);
    assert!(!cache.host_mut().unwrap().pinned(key1));
    store_again(&mut cache, &fake, &prompt);
    settle(&mut cache);
    let stats = cache.stats();
    let host = stats.host.unwrap();
    assert_eq!((host.stores_completed, host.stores_failed, host.stores_replaced), (2, 1, 1));
    assert_eq!((stats.marks_in_use, stats.marks_on_host, cache.arena().in_use()), (0, 1, 0));
    let keys = cache.host_mark_keys();
    assert_eq!(keys.len(), 1);
    assert_ne!(keys[0], key1);
    assert!(cache.host_mut().unwrap().payload(key1).is_none());
    assert_eq!((stats.dead_marks, stats.restore_failures), (0, 0));
}

/// The #2582 clamp is only for staged marks: with the host tier off, a mark family retains short
/// marks in its full device arena as before, and a pages-only family keeps the host minimum (its
/// device snapshot needs no slot, so a short one stays device-resident).
#[test]
fn host_minimum_clamps_only_for_staged_marks() {
    const HOST_MIN: u32 = 32;
    let host = |fake: &Fake| Some((HostConfig { bytes: 1 << 22, chunk_bytes: 1 << 16, min_tokens: HOST_MIN,
        ..HostConfig::default() }, Shared(fake.mem.clone())));
    // Host off: the device arena holds every bank's marks; the short base survives both waves.
    let fake = Fake::new(400, 8, 42);
    let mut cache = PrefixCache::new(fake.layout(), config(20, fake.slots), None).unwrap();
    let base = seq(100, 14);
    let (_, _, p) = serve(&mut cache, &fake, 0, &base, &seq(5000, 3), 64);
    cache.release(&fake, &p.pages).unwrap();
    for i in 0..6u32 {
        let mut prompt = base.clone();
        prompt.extend(seq(10_000 + i * 10, 5));
        let (resume, _, p) = serve(&mut cache, &fake, 1, &prompt, &seq(20_000 + i * 10, 4), 64);
        assert_eq!(resume, 14, "host-off request {i}");
        cache.release(&fake, &p.pages).unwrap();
    }
    assert!(cache.host_config().is_none());
    cache.clear(&fake).unwrap();
    // Pages-only: the host minimum stands and short snapshots are skipped there, served on device.
    let fake = Fake { markless: true, ..Fake::new(400, 8, 1) };
    let mut cache = PrefixCache::new(fake.layout(), config(20, 0), host(&fake)).unwrap();
    assert_eq!(cache.host_config().unwrap().min_tokens, HOST_MIN);
    let (_, _, p) = serve(&mut cache, &fake, 0, &base, &seq(5000, 3), 64);
    cache.release(&fake, &p.pages).unwrap();
    fake.mem.borrow_mut().advance(10_000_000);
    cache.tick();
    assert_eq!(cache.stats().host.unwrap().stores_skipped, 2);
    for i in 0..6u32 {
        let mut prompt = base.clone();
        prompt.extend(seq(10_000 + i * 10, 5));
        let (resume, _, p) = serve(&mut cache, &fake, 1, &prompt, &[], 64);
        assert_eq!(resume, 14, "pages-only request {i}");
        cache.release(&fake, &p.pages).unwrap();
    }
    cache.clear(&fake).unwrap();
    // A mark family with a larger device minimum keeps it on the host too.
    let fake = Fake::new(400, 8, 2);
    let cache: PrefixCache<Shared> = PrefixCache::new(fake.layout(), PrefixConfig { min_tokens: 64, ..config(20, 2) }, host(&fake)).unwrap();
    assert_eq!(cache.host_config().unwrap().min_tokens, HOST_MIN);
}

/// The stressed V4.1 failure: with a host tier, a device entry keeps its positional mark only on
/// the host. Host eviction takes leaves before reusable ancestors, and in a growing agentic
/// conversation the newest turn (the one the next request continues) is the leaf. Without a pin
/// its mark went first and the next turn prefilled cold (dev: 20 total misses of 30-62K tokens
/// on V4.1 with a 1 GiB host tier). Pinned, every live entry restores exactly.
#[test]
fn host_pressure_never_orphans_a_live_device_entry() {
    for pooled in [false, true] {
        let fake = if pooled { Fake::pooled(1200, 4) } else { Fake::new(1200, 4, 2) };
        let host = HostConfig { bytes: 3 << 10, chunk_bytes: 1 << 10, min_tokens: 1, ..HostConfig::default() };
        let mut cache = PrefixCache::new(fake.layout(), config(6, fake.slots), Some((host, Shared(fake.mem.clone())))).unwrap();
        let mut history = seq(100, 13);
        for turn in 0..16u32 {
            let reply = seq(5000 + turn * 10, 3);
            let admitted = cache.admit(&fake, &history, history.len() + 8, false,
                |pages| Placement { pages, ring: 0, len: 0, ring_from: 0 }).unwrap();
            if turn > 0 {
                let source = admitted.source.as_ref().expect("the live previous turn is restored");
                assert_eq!((admitted.resume, source.plan.exact()), (history.len() - 2, true), "turn {turn}");
            }
            let mut p = admitted.placement;
            let logits = fake.forward(&mut p, &history).unwrap();
            cache.capture(&fake, SnapshotKind::Prompt, &history, &p, After::from_logits(&logits, true)).unwrap();
            let mut tokens = history.clone();
            tokens.extend(&reply);
            let logits = fake.forward(&mut p, &tokens).unwrap();
            cache.capture(&fake, SnapshotKind::Turn, &tokens, &p, After::from_logits(&logits, true)).unwrap();
            cache.release(&fake, &p.pages).unwrap();
            fake.mem.borrow_mut().advance(10_000_000);
            cache.tick();
            // Other conversations' traffic presses the host tier (new leaves, unrelated tokens).
            for other in 0..3u32 {
                let (_, _, f) = serve(&mut cache, &fake, 1, &seq(20_000 + (turn * 3 + other) * 100, 13), &seq(30_000, 3), 20);
                cache.release(&fake, &f.pages).unwrap();
                fake.mem.borrow_mut().advance(10_000_000);
                cache.tick();
                let stats = cache.stats();
                assert_eq!(stats.marks_lost, 0, "turn {turn}: a live device entry's host mark was evicted");
            }
            history = tokens;
            history.extend([9000 + turn, 9001]); // the next user message (resumes 2 short of its end)
        }
        let stats = cache.stats();
        assert!(stats.host.unwrap().host_evictions > 0, "the host tier was under pressure");
        assert_eq!((stats.dead_marks, stats.restore_failures), (0, 0));
    }
}

/// A dead mark (an invariant violation the pin prevents) is counted. An exact-only family evicts
/// the entry and selection falls through to the next exact candidate; a replay rule keeps the
/// entry's exact pages and replays from just short of its frontier. Neither goes cold.
#[test]
#[cfg_attr(debug_assertions, should_panic(expected = "lost its pinned host mark"))]
fn a_dead_mark_falls_through_or_replays_by_rule() {
    for replay in [false, true] {
        let mut fake = Fake::new(600, 4, 2);
        if replay { fake.rule = ReuseRule::V41; }
        let mut cache = cache(&fake, 8, 1 << 20);
        let prompt = seq(100, 260);
        let (_, turn, p) = serve(&mut cache, &fake, 0, &prompt, &seq(5000, 300), 600);
        cache.release(&fake, &p.pages).unwrap();
        fake.mem.borrow_mut().advance(10_000_000);
        cache.tick();
        // Both marks are host-only now; remove the turn's (the newest entry) behind the pin.
        let keys = cache.host_mark_keys();
        assert_eq!(keys.len(), 2);
        let turn_key = *keys.iter().max().unwrap();
        assert!(cache.host_mut().unwrap().pinned(turn_key));
        assert!(cache.host_mut().unwrap().remove_for_test(turn_key));
        assert_eq!(cache.stats().marks_lost, 1);
        let mut next = turn.clone();
        next.push(9999);
        let admitted = cache.admit(&fake, &next, 600, false,
            |pages| Placement { pages, ring: 1, len: 0, ring_from: 0 }).unwrap();
        let source = admitted.source.unwrap();
        if replay {
            // Common 559 (one short of 560): sources through 558, replay from 430 > the 260 prompt.
            assert_eq!((admitted.resume, source.partial, source.plan.exact()), (430, true, false));
        } else {
            assert_eq!((admitted.resume, source.plan.exact()), (prompt.len(), true));
        }
        assert_eq!((cache.stats().dead_marks, cache.stats().marks_lost), (1, 0));
        cache.release(&fake, &admitted.placement.pages).unwrap();
    }
}

/// The frontier row a restore serves is the row the cold path computed, byte for byte.
///
/// `After` keeps the row that follows a snapshot so an exact-length hit is served without a
/// forward. That row is a cache of the cold row, so the store must be lossless: a lossy store
/// (bf16, or any narrowing) makes the restored row differ from the cold one at exactly the
/// frontier position, which changes the sampled token silently. The KV is not the difference —
/// the forward below re-checks every page row and ring row of the restored placement.
#[test]
fn a_restored_frontier_row_is_byte_identical_to_the_cold_row() {
    let fake = Fake::new(8, 2, 4);
    let mut cache = cache(&fake, 4, 0);
    let prompt = seq(100, 8);
    // The head emits f32. These values are not representable in bf16, so a narrowing store loses
    // bits exactly where a restore serves them: the row predicting the first generated token.
    let cold: Vec<f32> = (0..8).map(|i| 0.1 + i as f32 * 0.037).collect();
    let mut p = cache.admit_cold(&fake, prompt.len(), prompt.len(), |pages| Placement {
        pages, ring: 0, len: 0, ring_from: 0 }).unwrap().placement;
    let _ = fake.forward(&mut p, &prompt).unwrap();
    cache.capture(&fake, SnapshotKind::Prompt, &prompt, &p, After::from_logits(&cold, true)).unwrap();
    cache.release(&fake, &p.pages).unwrap();
    let admitted = cache.admit(&fake, &prompt, prompt.len(), false, |pages| Placement {
        pages, ring: 1, len: 0, ring_from: 0 }).unwrap();
    assert_eq!(admitted.resume, prompt.len(), "the whole prompt is restored");
    let after = admitted.after.expect("an exact hit brings its frontier row");
    assert_eq!(after.greedy, Some(greedy(&cold)), "the same top-1");
    let restored = after.logits.as_ref().expect("the row is kept");
    let bits = |row: &[f32]| row.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(restored), bits(&cold),
        "the restored frontier row must be the cold row byte for byte");
    // The KV is exact: a forward re-checks every page row and every ring row of the restore.
    let mut restored_placement = admitted.placement;
    fake.forward(&mut restored_placement, &prompt).expect("the restored KV is byte-exact");
    cache.release(&fake, &restored_placement.pages).unwrap();
    cache.clear(&fake).unwrap();
}

/// #493: a paged-rule family (`ReuseRule::paged(N)`, `approximate_partial() == false`) must still
/// promote a strictly higher-ranked host snapshot when a shorter device partial hit shares a
/// common header (e.g. MiniMax's boilerplate system prompt). Equal-rank ties remain on device.
#[test]
fn paged_rule_promotes_deeper_host_hit_over_shorter_device_partial_hit() {
    let seal = cuteafd_core::KV_BMS_SEAL_ROWS;
    let header = seq(100, 2 * seal);
    let mut seed = header.clone();
    seed.extend(seq(10_000, seal + 20)); // 3*seal + 20 = 212 tokens
    let mut filler = header;
    filler.extend(seq(20_000, 40)); // shares 2*seal = 128 header tokens
    for (open_page, want_resume, expect_after) in [
        (OpenPageRows::CarriedByMark, seed.len(), true),
        (OpenPageRows::NoBmsPages, seed.len(), true),
        (OpenPageRows::NotCarried, 3 * seal, false),
    ] {
        let mut fake = Fake::new(256, 4, 4);
        fake.rule = ReuseRule::paged(ROWS);
        fake.open_page = open_page;
        let mut cache = cache(&fake, 1, 1 << 22);
        let settle = |cache: &mut PrefixCache<Shared>| {
            fake.mem.borrow_mut().advance(10_000_000);
            cache.tick();
        };
        let (resume, _, p) = serve(&mut cache, &fake, 0, &seed, &[], seed.len() + 8);
        assert_eq!(resume, 0, "{open_page:?}");
        settle(&mut cache);
        cache.release(&fake, &p.pages).unwrap();
        // Filler shares 2*seal header tokens with seed, then evicts seed from the 1-entry Prompt bank.
        let (filler_resume, _, f) = serve(&mut cache, &fake, 1, &filler, &[], filler.len() + 8);
        assert_eq!(filler_resume, 2 * seal, "{open_page:?}");
        settle(&mut cache);
        cache.release(&fake, &f.pages).unwrap();
        assert_eq!(cache.stats().evictions, 1, "{open_page:?}: seed evicted to host");
        // Device now holds only filler (rank 128), while host holds seed (rank 212 or 192).
        assert_eq!(cache.peek(&seed, false), want_resume, "{open_page:?}: peek picks host seed");
        let admitted = cache.admit(&fake, &seed, seed.len() + 8, false,
            |pages| Placement { pages, ring: 2, len: 0, ring_from: 0 }).unwrap();
        let source = admitted.source.as_ref().expect("promoted host snapshot");
        assert_eq!(admitted.resume, want_resume, "{open_page:?}");
        assert!(source.host, "{open_page:?}: must promote seed from host over shorter device hit");
        assert_eq!(admitted.after.is_some(), expect_after, "{open_page:?}");
        assert_eq!(cache.stats().host_promotions, 1, "{open_page:?}");
        if expect_after {
            let v = u64::from_le_bytes(value(3, &seed));
            let expected_logits: Vec<f32> = (0..8).map(|i| ((v >> (i * 8)) & 0xff) as f32).collect();
            assert_eq!(admitted.after.as_ref().unwrap().logits.as_deref(), Some(expected_logits.as_slice()));
        }
        let mut p = admitted.placement;
        let mut next = seed.clone();
        next.push(99_999);
        fake.forward(&mut p, &next).unwrap();
        cache.release(&fake, &p.pages).unwrap();
        // Equal-rank repeat stays on device without triggering a redundant host promotion.
        let repeat = cache.admit(&fake, &seed, seed.len() + 8, false,
            |pages| Placement { pages, ring: 3, len: 0, ring_from: 0 }).unwrap();
        assert_eq!(repeat.resume, want_resume, "{open_page:?}");
        assert_eq!(cache.stats().host_promotions, 1, "{open_page:?}: tie stays on device");
        cache.release(&fake, &repeat.placement.pages).unwrap();
        cache.clear(&fake).unwrap();
        assert_eq!((cache.pool().free(), cache.arena().in_use()), (256, 0), "{open_page:?}");
    }
}

/// Exact-only families (`ReuseRule::EXACT`) and equal-row exact-ancestor ties promote a strictly
/// higher-ranked host snapshot over a weaker device hit; equal-rank ties stay on device.
#[test]
fn exact_rule_and_ancestor_tiebreak_promote_higher_ranked_host_snapshots() {
    // Part 1: ReuseRule::EXACT — deeper host ancestor beats shallow device ancestor.
    {
        let fake = Fake::new(64, 4, 4);
        let mut cache = cache(&fake, 1, 1 << 20);
        let shallow = seq(100, 12);
        let mut deep = shallow.clone();
        deep.extend(seq(500, 16));
        let settle = |cache: &mut PrefixCache<Shared>| {
            fake.mem.borrow_mut().advance(10_000_000);
            cache.tick();
        };
        let (_, _, p) = serve(&mut cache, &fake, 0, &deep, &[], 32);
        settle(&mut cache);
        cache.release(&fake, &p.pages).unwrap();
        // Capture shallow cold so deep is evicted to host while shallow stays on device.
        let mut s = cache.admit_cold(&fake, shallow.len(), shallow.len(),
            |pages| Placement { pages, ring: 1, len: 0, ring_from: 0 }).unwrap().placement;
        let logits = fake.forward(&mut s, &shallow).unwrap();
        assert!(cache.capture(&fake, SnapshotKind::Prompt, &shallow, &s,
            After::from_logits(&logits, true)).unwrap());
        settle(&mut cache);
        cache.release(&fake, &s.pages).unwrap();
        let mut next = deep.clone();
        next.push(999);
        assert_eq!(cache.peek(&next, false), deep.len());
        let admitted = cache.admit(&fake, &next, 32, false,
            |pages| Placement { pages, ring: 2, len: 0, ring_from: 0 }).unwrap();
        assert_eq!(admitted.resume, deep.len());
        assert!(admitted.source.as_ref().unwrap().host);
        assert_eq!(cache.stats().host_promotions, 1);
        let mut p = admitted.placement;
        fake.forward(&mut p, &next).unwrap();
        cache.release(&fake, &p.pages).unwrap();
        // Repeat stays on device (tie).
        let repeat = cache.admit(&fake, &next, 32, false,
            |pages| Placement { pages, ring: 3, len: 0, ring_from: 0 }).unwrap();
        assert_eq!(repeat.resume, deep.len());
        assert_eq!(cache.stats().host_promotions, 1);
        cache.release(&fake, &repeat.placement.pages).unwrap();
        cache.clear(&fake).unwrap();
        assert_eq!((cache.pool().free(), cache.arena().in_use()), (64, 0));
    }
    // Part 2: ReuseRule::paged(ROWS) — equal row count, exact host ancestor beats device partial.
    {
        let mut fake = Fake::new(64, 4, 4);
        fake.rule = ReuseRule::paged(ROWS);
        let mut cache = cache(&fake, 1, 1 << 20);
        let exact = seq(100, 2 * ROWS);
        let mut sibling = exact.clone();
        sibling.extend(seq(900, 2 * ROWS));
        let settle = |cache: &mut PrefixCache<Shared>| {
            fake.mem.borrow_mut().advance(10_000_000);
            cache.tick();
        };
        let (_, _, p) = serve(&mut cache, &fake, 0, &exact, &[], 32);
        settle(&mut cache);
        cache.release(&fake, &p.pages).unwrap();
        // Sibling evicts exact to host; device holds sibling (partial match of 2*ROWS for exact+suffix).
        let (_, _, s) = serve(&mut cache, &fake, 1, &sibling, &[], 32);
        settle(&mut cache);
        cache.release(&fake, &s.pages).unwrap();
        let mut query = exact.clone();
        query.extend(seq(2000, 3));
        // Both save 2*ROWS rows, but host `exact` is an exact ancestor (rank (8, true) > (8, false)).
        let admitted = cache.admit(&fake, &query, 32, false,
            |pages| Placement { pages, ring: 2, len: 0, ring_from: 0 }).unwrap();
        let source = admitted.source.as_ref().unwrap();
        assert_eq!((admitted.resume, source.host, source.partial), (exact.len(), true, false));
        assert_eq!(cache.stats().host_promotions, 1);
        let mut p = admitted.placement;
        fake.forward(&mut p, &query).unwrap();
        cache.release(&fake, &p.pages).unwrap();
        cache.clear(&fake).unwrap();
        assert_eq!((cache.pool().free(), cache.arena().in_use()), (64, 0));
    }
}

/// When a strictly better host promotion fails under `ReuseRule::paged(ROWS)`, admission falls back
/// to the surviving device partial hit if still retained, or to cold if promotion evicted it first.
#[test]
fn host_better_promotion_failure_falls_back_cleanly_on_paged_rule() {
    use cuteafd_hostcache::copy::CopyFault;
    let header = seq(100, 2 * ROWS); // 8 tokens = 2 pages
    let mut seed = header.clone();
    seed.extend(seq(1000, 3 * ROWS)); // 20 tokens = 5 pages
    let mut filler = header;
    filler.extend(seq(2000, 2 * ROWS)); // 16 tokens = 4 pages
    // Plenty of pages (32): filler stays retained when seed promotion fails -> fallback to filler.
    // Tight pages (7): seed promotion needs 5 pages and must evict filler (4 pages) first -> cold.
    for (pool_pages, expect_resume) in [(32usize, 2 * ROWS), (7, 0)] {
        let mut fake = Fake::new(pool_pages, 4, 4);
        fake.rule = ReuseRule::paged(ROWS);
        let mut cache = cache(&fake, 1, 1 << 20);
        let settle = |cache: &mut PrefixCache<Shared>| {
            fake.mem.borrow_mut().advance(10_000_000);
            cache.tick();
        };
        let (_, _, p) = serve(&mut cache, &fake, 0, &seed, &[], seed.len());
        settle(&mut cache);
        cache.release(&fake, &p.pages).unwrap();
        let (filler_resume, _, f) = serve(&mut cache, &fake, 1, &filler, &[], filler.len());
        assert_eq!(filler_resume, 2 * ROWS, "pool_pages={pool_pages}");
        settle(&mut cache);
        cache.release(&fake, &f.pages).unwrap();
        fake.mem.borrow_mut().inject(CopyFault::IssueFails(Stream::Restore));
        let admitted = cache.admit(&fake, &seed, seed.len(), false,
            |pages| Placement { pages, ring: 2, len: 0, ring_from: 0 }).unwrap();
        assert_eq!(admitted.resume, expect_resume, "pool_pages={pool_pages}");
        assert_eq!(cache.stats().host_promotions, 0, "pool_pages={pool_pages}");
        assert_eq!(cache.stats().restore_failures, 1, "pool_pages={pool_pages}");
        if expect_resume > 0 {
            let source = admitted.source.as_ref().expect("device fallback hit");
            assert!(!source.host && source.partial);
        } else {
            assert!(admitted.source.is_none());
        }
        let mut p = admitted.placement;
        fake.forward(&mut p, &seed).unwrap();
        cache.release(&fake, &p.pages).unwrap();
        cache.clear(&fake).unwrap();
        assert_eq!((cache.pool().free(), cache.arena().in_use()), (pool_pages, 0), "pool_pages={pool_pages}");
    }
}

/// Under `ReuseRule::paged(ROWS)`, a strict prefix prompt whose length is a page multiple must
/// never skip its entire prefill or serve the longer snapshot's `after` logits (which belong to
/// the longer snapshot's frontier, not the prefix's end). Holds on device, host, and media paths.
#[test]
fn paged_partial_prefix_matching_whole_prompt_never_serves_longer_snapshots_after() {
    let mut fake = Fake::new(64, 4, 4);
    fake.rule = ReuseRule::paged(ROWS);
    let mut cache = cache(&fake, 4, 1 << 20);
    let long = seq(100, 4 * ROWS); // 16 tokens
    let mut p = cache.admit_cold(&fake, long.len(), long.len(),
        |pages| Placement { pages, ring: 0, len: 0, ring_from: 0 }).unwrap().placement;
    let long_logits = fake.forward(&mut p, &long).unwrap();
    assert!(cache.capture(&fake, SnapshotKind::Prompt, &long, &p,
        After::from_logits(&long_logits, true)).unwrap());
    fake.mem.borrow_mut().advance(10_000_000);
    cache.tick();
    cache.release(&fake, &p.pages).unwrap();
    let prefix_2pages = &long[..2 * ROWS]; // 8 tokens = 2 pages, strict prefix of 16
    let prefix_1page = &long[..ROWS]; // 4 tokens = 1 page, backoff leaves 0 pages
    for host_only in [false, true] {
        for sampled in [false, true] {
            if host_only { cache.clear(&fake).unwrap(); }
            assert_eq!(cache.peek(prefix_2pages, sampled), ROWS, "host_only={host_only} sampled={sampled}");
            let admitted = cache.admit(&fake, prefix_2pages, prefix_2pages.len(), sampled,
                |pages| Placement { pages, ring: 1, len: 0, ring_from: 0 }).unwrap();
            assert_eq!(admitted.resume, ROWS, "host_only={host_only} sampled={sampled}");
            assert!(admitted.after.is_none(), "must not serve longer snapshot's after logits");
            let source = admitted.source.as_ref().expect("partial page hit");
            assert!(source.partial);
            assert_eq!(source.host, host_only, "host_only={host_only} sampled={sampled}");
            let mut q = admitted.placement;
            let prefix_logits = fake.forward(&mut q, prefix_2pages).unwrap();
            assert_ne!(prefix_logits, long_logits);
            cache.release(&fake, &q.pages).unwrap();
            // Single-page strict prefix backs off below 1 full page -> cold prefill.
            assert_eq!(cache.peek(prefix_1page, sampled), 0, "host_only={host_only} sampled={sampled}");
            let cold = cache.admit(&fake, prefix_1page, prefix_1page.len(), sampled,
                |pages| Placement { pages, ring: 2, len: 0, ring_from: 0 }).unwrap();
            assert_eq!((cold.resume, cold.after.is_none(), cold.source.is_none()), (0, true, true));
            let mut r = cold.placement;
            fake.forward(&mut r, prefix_1page).unwrap();
            cache.release(&fake, &r.pages).unwrap();
        }
    }
    cache.clear(&fake).unwrap();
    // Media path (`media_resume` on device and host) enforces the same invariant.
    let image = MediaSpan { start: 0, len: 2, key: ImageKey([5; 32]).into() };
    let long_media = MediaKeys::new(&long, 5000, &[image]).unwrap();
    let short_media = MediaKeys::new(prefix_2pages, 5000, &[image]).unwrap();
    let mp = media_capture(&mut cache, &fake, &long_media, long_media.tokens(), 0);
    fake.mem.borrow_mut().advance(10_000_000);
    cache.tick();
    cache.release(&fake, &mp.pages).unwrap();
    for host_only in [false, true] {
        if host_only { cache.clear(&fake).unwrap(); }
        assert_eq!(cache.peek_media(short_media.tokens(), short_media.spans(), false), ROWS, "media host_only={host_only}");
        let admitted = cache.admit_media(&fake, short_media.tokens(), short_media.spans(),
            short_media.tokens().len(), false, |pages| media_place(pages, 1)).unwrap();
        assert_eq!(admitted.resume, ROWS, "media host_only={host_only}");
        assert!(admitted.after.is_none(), "media path must not serve longer snapshot's after logits");
        let mut q = admitted.placement;
        fake.forward(&mut q, short_media.tokens()).unwrap();
        cache.release(&fake, &q.pages).unwrap();
    }
    cache.clear(&fake).unwrap();
    assert_eq!((cache.pool().free(), cache.arena().in_use()), (64, 0));
}

#[test]
fn elastic_cold_prefix_eviction_enforces_post_eviction_retention_floor_with_shared_and_mark_pages() {
    // 1. Disjoint entries: 101 retained pages with floor 100.
    //    Oldest LRU entry holds 4 exclusive pages (evicting it would drop to 97 < 100) -> MUST be skipped!
    //    Newer entry holds 1 exclusive page (evicting it leaves exactly 100 >= 100) -> MUST be selected!
    let fake = Fake::new(128, 8, 8);
    let mut c = cache(&fake, 8, 0);

    let capture_seq = |c: &mut PrefixCache<Shared>, tokens: &[u32], ring: usize| {
        let mut p = c
            .admit(&fake, tokens, tokens.len(), false, |pages| Placement {
                pages,
                ring,
                len: 0,
                ring_from: 0,
            })
            .unwrap()
            .placement;
        let logits = fake.forward(&mut p, tokens).unwrap();
        assert!(c
            .capture(
                &fake,
                SnapshotKind::Prompt,
                tokens,
                &p,
                After::from_logits(&logits, false)
            )
            .unwrap());
        c.release(&fake, &p.pages).unwrap();
    };

    // Oldest entry: 4 exclusive pages (16 tokens).
    let four_page = seq(1_000, 4 * ROWS);
    capture_seq(&mut c, &four_page, 0);
    // Middle entry: 96 exclusive pages (384 tokens) to bring total to 100.
    let bulk = seq(2_000, 96 * ROWS);
    capture_seq(&mut c, &bulk, 1);
    // Newest entry: 1 exclusive page (4 tokens) -> total retained == 101.
    let one_page = seq(3_000, ROWS);
    capture_seq(&mut c, &one_page, 2);
    assert_eq!(c.stats().pages_retained, 101);

    // Evict with floor 100: skips 4-page oldest victim and evicts 1-page victim -> 100 retained.
    assert!(c.evict_one_cold_prefix_for_elastic(&fake, 100).unwrap());
    assert_eq!(c.stats().pages_retained, 100);
    assert!(c.peek(&four_page, false) > 0, "4-page entry must be preserved above floor");
    assert_eq!(c.peek(&one_page, false), 0, "1-page eligible victim must have been evicted");

    // Further eviction at floor 100 must return Ok(false) without breaching floor.
    assert!(!c.evict_one_cold_prefix_for_elastic(&fake, 100).unwrap());
    assert_eq!(c.stats().pages_retained, 100);
    c.clear(&fake).unwrap();

    // 2. Shared pages excluded from drop count:
    //    Under `ReuseRule::paged(ROWS)`, entry_b forks entry_a's first 3 physical pages so
    //    entry_a has 4 total pages (3 shared + 1 exclusive) and entry_b has 5 total pages
    //    (3 shared + 2 exclusive) -> total distinct retained = 3 + 1 + 2 = 6.
    //    At floor 5 (max_drop = 1), entry_a's exclusive drop is 1 <= 1 so entry_a IS eligible!
    let mut paged_fake = Fake::new(64, 8, 8);
    paged_fake.rule = ReuseRule::paged(ROWS);
    let mut pc_shared = cache(&paged_fake, 8, 0);
    let capture_paged = |c: &mut PrefixCache<Shared>, tokens: &[u32], ring: usize| {
        let mut p = c
            .admit(&paged_fake, tokens, tokens.len(), false, |pages| Placement {
                pages,
                ring,
                len: 0,
                ring_from: 0,
            })
            .unwrap()
            .placement;
        let logits = paged_fake.forward(&mut p, tokens).unwrap();
        assert!(c
            .capture(
                &paged_fake,
                SnapshotKind::Prompt,
                tokens,
                &p,
                After::from_logits(&logits, false)
            )
            .unwrap());
        c.release(&paged_fake, &p.pages).unwrap();
    };
    let shared_prefix = seq(5_000, 3 * ROWS);
    let mut entry_a = shared_prefix.clone();
    entry_a.extend(seq(6_000, ROWS)); // 3 shared + 1 exclusive = 4 pages
    let mut entry_b = shared_prefix.clone();
    entry_b.extend(seq(7_000, 2 * ROWS)); // 3 shared + 2 exclusive = 5 pages
    capture_paged(&mut pc_shared, &entry_a, 0);
    capture_paged(&mut pc_shared, &entry_b, 1);
    assert_eq!(pc_shared.stats().pages_retained, 6);
    assert!(pc_shared.evict_one_cold_prefix_for_elastic(&paged_fake, 5).unwrap());
    assert_eq!(pc_shared.stats().pages_retained, 5);
    assert_eq!(
        pc_shared.peek(&entry_a, false),
        3 * ROWS,
        "entry_a exclusive tail evicted, shared prefix still retained via entry_b"
    );
    assert_eq!(pc_shared.peek(&entry_b, false), entry_b.len());
    pc_shared.clear(&paged_fake).unwrap();

    // 3. Pool-page marks (`Mark::Pages`) count toward both retained total and post-eviction drop!
    let pooled_fake = Fake::pooled(64, 4);
    let mut pc = cache(&pooled_fake, 4, 0);
    let capture_pooled = |pc: &mut PrefixCache<Shared>, tokens: &[u32], ring: usize| {
        let mut p = pc
            .admit(&pooled_fake, tokens, tokens.len(), false, |pages| Placement {
                pages,
                ring,
                len: 0,
                ring_from: 0,
            })
            .unwrap()
            .placement;
        let logits = pooled_fake.forward(&mut p, tokens).unwrap();
        assert!(pc
            .capture(
                &pooled_fake,
                SnapshotKind::Prompt,
                tokens,
                &p,
                After::from_logits(&logits, false)
            )
            .unwrap());
        pc.release(&pooled_fake, &p.pages).unwrap();
    };
    // Each pooled entry holds KV pages + MARK_PAGES (2) exclusive mark pages.
    let p_big = seq(8_000, 3 * ROWS); // 3 KV + 2 mark = 5 exclusive pages
    let p_small = seq(9_000, ROWS);   // 1 KV + 2 mark = 3 exclusive pages
    capture_pooled(&mut pc, &p_big, 0);
    capture_pooled(&mut pc, &p_small, 1);
    assert_eq!(pc.stats().pages_retained, 5 + 3);
    // Floor = 5 (max_drop = 3): p_big drops 5 (breaches floor -> 3 < 5), p_small drops 3 (leaves 5 >= 5).
    assert!(pc.evict_one_cold_prefix_for_elastic(&pooled_fake, 5).unwrap());
    assert_eq!(pc.stats().pages_retained, 5);
    assert!(pc.peek(&p_big, false) > 0, "entry whose KV+mark pages breach floor must be skipped");
    assert_eq!(pc.peek(&p_small, false), 0, "smaller KV+mark entry must be selected");
    pc.clear(&pooled_fake).unwrap();
}

#[test]
fn freeing_victim_snapshot_distinguishes_snapshot_only_and_sole_owner_pages() {
    let fake = Fake::new(16, 4, 8);
    let mut pc = cache(&fake, 8, 0);

    // S1: 2 pages (8 tokens), released so it is inactive.
    let s1_tokens = seq(100, 2 * ROWS);
    let mut p1 = pc
        .admit(&fake, &s1_tokens, s1_tokens.len(), false, |pages| Placement {
            pages,
            ring: 0,
            len: 0,
            ring_from: 0,
        })
        .unwrap()
        .placement;
    let l1 = fake.forward(&mut p1, &s1_tokens).unwrap();
    assert!(pc
        .capture(&fake, SnapshotKind::Prompt, &s1_tokens, &p1, After::from_logits(&l1, false))
        .unwrap());
    pc.release(&fake, &p1.pages).unwrap();

    // S2: extends S1 by 1 more page (12 tokens), sharing S1's first 2 pages, also inactive.
    let mut s2_tokens = s1_tokens.clone();
    s2_tokens.extend(seq(200, ROWS));
    let mut p2 = pc
        .admit(&fake, &s2_tokens, s2_tokens.len(), false, |pages| Placement {
            pages,
            ring: 1,
            len: 0,
            ring_from: 0,
        })
        .unwrap()
        .placement;
    let l2 = fake.forward(&mut p2, &s2_tokens).unwrap();
    assert!(pc
        .capture(&fake, SnapshotKind::Turn, &s2_tokens, &p2, After::from_logits(&l2, false))
        .unwrap());
    pc.release(&fake, &p2.pages).unwrap();

    // S1 is LRU prompt victim: its 2 pages are snapshot-only (zero running refs),
    // BUT NOT sole-owned (shared with S2)!
    let victim1 = pc.freeing_victim_snapshot(None).unwrap();
    assert_eq!(victim1.tokens, s1_tokens);
    assert_eq!(victim1.snapshot_only_pages.len(), 2);
    assert!(
        victim1.sole_owner_pages.is_empty(),
        "pages shared with S2 must NOT be reported as sole-owned by S1"
    );
    assert!(!pc.is_sole_entry_owner(victim1.id, &victim1.pages));

    // Evict S1 -> S2 now solely owns ALL 3 of its pages!
    assert!(pc.evict_snapshot(&fake, victim1.id).unwrap());
    let victim2 = pc.freeing_victim_snapshot(None).unwrap();
    assert_eq!(victim2.tokens, s2_tokens);
    assert_eq!(victim2.snapshot_only_pages.len(), 3);
    assert_eq!(victim2.sole_owner_pages, victim2.pages);
    assert!(pc.is_sole_entry_owner(victim2.id, &victim2.pages));
    pc.clear(&fake).unwrap();
}

#[test]
fn freeing_victim_snapshot_includes_exclusive_mark_pages_and_excludes_shared_mark_pages() {
    let fake = Fake::pooled(32, 4);
    let mut pc = cache(&fake, 8, 0);

    // Capture a pooled-mark snapshot (2 KV pages + MARK_PAGES exclusive Mark::Pages pages).
    let tokens = seq(500, 2 * ROWS);
    let mut p = pc
        .admit(&fake, &tokens, tokens.len(), false, |pages| Placement {
            pages,
            ring: 0,
            len: 0,
            ring_from: 0,
        })
        .unwrap()
        .placement;
    let logits = fake.forward(&mut p, &tokens).unwrap();
    assert!(pc
        .capture(
            &fake,
            SnapshotKind::Prompt,
            &tokens,
            &p,
            After::from_logits(&logits, false)
        )
        .unwrap());

    // Review #5336 I3 (Codex #51207): BEFORE releasing live placement `p`, every KV page is still
    // pinned by `p` (refs == 2), while the snapshot's pool-backed `Mark::Pages` pages are
    // exclusively snapshot-only (refs == 1). `freeing_victim_snapshot` MUST select the snapshot
    // AND enumerate those deduplicated mark pages in `snapshot_only_pages` (never empty!).
    let live_pinned_victim = pc
        .freeing_victim_snapshot(None)
        .expect("snapshot with exclusively owned Mark::Pages must be evictable while KV pages are live-pinned");
    assert_eq!(live_pinned_victim.pages, p.pages);
    assert_eq!(live_pinned_victim.snapshot_only_pages.len(), MARK_PAGES);
    assert_eq!(
        live_pinned_victim.snapshot_only_pages,
        live_pinned_victim.sole_owner_pages
    );
    for kv in &p.pages {
        assert!(!live_pinned_victim.snapshot_only_pages.contains(kv));
    }
    let live_unique: std::collections::BTreeSet<u32> =
        live_pinned_victim.snapshot_only_pages.iter().copied().collect();
    assert_eq!(live_unique.len(), MARK_PAGES, "snapshot_only_pages must be deduplicated");

    pc.release(&fake, &p.pages).unwrap();

    // All KV pages AND all MARK_PAGES exclusively owned mark pages must appear in `sole_owner_pages`
    // in deterministic deduplicated order.
    let victim = pc.freeing_victim_snapshot(None).unwrap();
    assert_eq!(victim.pages.len(), 2);
    assert_eq!(
        victim.sole_owner_pages.len(),
        victim.pages.len() + MARK_PAGES,
        "sole_owner_pages must include exclusively owned Mark::Pages pages"
    );
    assert_eq!(&victim.sole_owner_pages[..victim.pages.len()], &victim.pages[..]);
    let mark_pages = victim.sole_owner_pages[victim.pages.len()..].to_vec();
    assert_eq!(mark_pages.len(), MARK_PAGES);
    assert!(pc.is_sole_entry_owner(victim.id, &victim.sole_owner_pages));

    // Hold a second reference on the first mark page (simulating shared/DMA ref):
    // that shared mark page MUST be excluded from `sole_owner_pages`, while the remaining
    // exclusively owned mark page and all KV pages stay included!
    let shared_mark = mark_pages[0];
    let exclusive_mark = mark_pages[1];
    pc.retain_pages_for_dma(&[shared_mark]).unwrap();
    assert_eq!(pc.pool().refs(shared_mark), 2);
    assert!(!pc.is_sole_entry_owner(victim.id, &[shared_mark]));
    assert!(pc.is_sole_entry_owner(victim.id, &[exclusive_mark]));

    let victim_shared = pc.freeing_victim_snapshot(None).unwrap();
    assert!(
        !victim_shared.sole_owner_pages.contains(&shared_mark),
        "shared Mark::Pages page must be excluded from sole_owner_pages"
    );
    assert!(
        victim_shared.sole_owner_pages.contains(&exclusive_mark),
        "exclusively owned Mark::Pages page must remain in sole_owner_pages"
    );
    assert_eq!(
        victim_shared.sole_owner_pages.len(),
        victim.pages.len() + MARK_PAGES - 1
    );

    // Release DMA reference -> mark page becomes sole-owned again; clear frees entire pool.
    pc.release_dma_pages(&fake, &[shared_mark]).unwrap();
    let victim_restored = pc.freeing_victim_snapshot(None).unwrap();
    assert_eq!(victim_restored.sole_owner_pages, victim.sole_owner_pages);
    assert_eq!(victim_restored.snapshot_only_pages, victim.sole_owner_pages);

    // Review #5336 I3: pin ALL KV pages (simulating running requests holding every KV page while
    // pool-backed `Mark::Pages` pages remain snapshot-only). `freeing_victim_snapshot` MUST still
    // report the snapshot AND populate `snapshot_only_pages` with the deduplicated snapshot-only
    // mark pages (never empty!) so the descriptor agrees with `freeing_victim`'s selection rule.
    let kv_pages = victim.pages.clone();
    pc.retain_pages_for_dma(&kv_pages).unwrap();
    let victim_marks_only = pc
        .freeing_victim_snapshot(None)
        .expect("mark-only freeable snapshot must still be selected");
    assert_eq!(victim_marks_only.id, victim.id);
    assert_eq!(
        victim_marks_only.snapshot_only_pages, mark_pages,
        "snapshot_only_pages must enumerate pool-backed mark pages when all KV pages are pinned"
    );
    assert_eq!(victim_marks_only.sole_owner_pages, mark_pages);
    pc.release_dma_pages(&fake, &kv_pages).unwrap();

    pc.clear(&fake).unwrap();
    assert_eq!(pc.pool().free(), pc.pool().capacity());
}

/// Review #5381 I2, I4, I7, B2:
/// - `peek_device_hit_entry` respects `compatible` filter & `PrefixIdentity` and matches admission.
/// - `snapshot_entry_meta` sets `requires_positional_mark = true` for mark families even after
///   `drop_marks_for_test` reaps `entry.mark`.
/// - `freeing_victim_snapshot_in_bank` selects strictly within the requested bank.
/// - `unlink_snapshots_referencing_pages` removes entries referencing quarantined pages while
///   keeping those pages permanently non-free.
#[test]
fn peek_compatible_identity_requires_mark_after_drop_bank_victim_and_unlink_quarantined() {
    let fake = Fake::new(32, 4, 8);
    let mut pc = cache(&fake, 8, 0);

    // 1. Capture shallower (8 tok, Prompt) and deeper (12 tok, Turn) on the same prefix.
    let shallow = seq(700, 2 * ROWS);
    let deep = seq(700, 3 * ROWS);
    let query = seq(700, 4 * ROWS);

    let mut p1 = pc
        .admit(&fake, &shallow, shallow.len(), false, |pages| Placement {
            pages,
            ring: 0,
            len: 0,
            ring_from: 0,
        })
        .unwrap()
        .placement;
    let l1 = fake.forward(&mut p1, &shallow).unwrap();
    assert!(pc
        .capture(&fake, SnapshotKind::Prompt, &shallow, &p1, After::from_logits(&l1, false))
        .unwrap());
    pc.release(&fake, &p1.pages).unwrap();

    pc.tick();
    let mut p2 = pc
        .admit(&fake, &deep, deep.len(), false, |pages| Placement {
            pages,
            ring: 0,
            len: 0,
            ring_from: 0,
        })
        .unwrap()
        .placement;
    let l2 = fake.forward(&mut p2, &deep).unwrap();
    assert!(pc
        .capture(&fake, SnapshotKind::Turn, &deep, &p2, After::from_logits(&l2, false))
        .unwrap());
    pc.release(&fake, &p2.pages).unwrap();

    // I2: Without filter, peek picks the deeper 12-tok Turn snapshot.
    let id_ref = fake.record_format();
    let (deep_id, deep_resume) = pc
        .peek_device_hit_entry(&query, &[], true, None, Some(&id_ref))
        .expect("unfiltered peek hits deep");
    assert_eq!(deep_resume, 3 * ROWS);

    // With a compatibility filter rejecting frontier == 12, peek MUST pick the shallower 8-tok
    // compatible ancestor — matching `admit_native_compatible`!
    let only_shallow = |_: &(), frontier: usize| frontier <= 2 * ROWS;
    let (shallow_id, shallow_resume) = pc
        .peek_device_hit_entry(&query, &[], true, Some(&only_shallow), Some(&id_ref))
        .expect("filtered peek must fall back to shallower compatible ancestor");
    assert_eq!(shallow_resume, 2 * ROWS);
    assert_ne!(shallow_id, deep_id);

    // Mismatched PrefixIdentity MUST return None!
    let foreign_id = cuteafd_core::PrefixIdentity::new("foreign_schema", fake.record_format().kv);
    assert!(
        pc.peek_device_hit_entry(&query, &[], true, None, Some(&foreign_id))
            .is_none(),
        "mismatched PrefixIdentity must not peek a hit"
    );

    // Verify admission picks the exact same shallow resume under the filter.
    let admitted = pc
        .admit_native_compatible(
            &fake,
            &query,
            &query,
            &[],
            query.len(),
            true,
            Some(&only_shallow),
            |pages| Placement { pages, ring: 0, len: 0, ring_from: 0 },
        )
        .unwrap();
    assert_eq!(admitted.resume, shallow_resume);
    pc.release(&fake, &admitted.placement.pages).unwrap();

    // I4: Prompt is older than Turn, yet `freeing_victim_snapshot_in_bank(Turn)` MUST pick Turn!
    let turn_victim = pc.freeing_victim_snapshot_in_bank(SnapshotKind::Turn, None).unwrap();
    assert_eq!(turn_victim.id, deep_id);
    assert_eq!(turn_victim.kind, SnapshotKind::Turn);
    let prompt_victim = pc.freeing_victim_snapshot_in_bank(SnapshotKind::Prompt, None).unwrap();
    assert_eq!(prompt_victim.id, shallow_id);
    assert_eq!(prompt_victim.kind, SnapshotKind::Prompt);

    // I7: Mark family with dropped marks (`drop_marks_for_test`) MUST still report
    // `requires_positional_mark == true`!
    assert!(pc.snapshot_entry_meta(deep_id).unwrap().requires_positional_mark);
    assert!(pc.drop_marks_for_test(&fake) >= 2);
    assert!(
        pc.snapshot_entry_meta(deep_id).unwrap().requires_positional_mark,
        "dropped mark on mark-bearing family must still set requires_positional_mark=true"
    );

    // B2: `unlink_snapshots_referencing_pages` removes all entries holding quarantined page while
    // keeping that page permanently allocated (refs >= 1, not in free).
    let quarantined_page = turn_victim.pages[0];
    let unlinked = pc.unlink_snapshots_referencing_pages(&fake, &[quarantined_page]);
    assert_eq!(unlinked, 2, "both shallow and deep shared page 0 and must be unlinked");
    assert_eq!(pc.retained_entry_count(), 0);
    assert!(
        pc.pool().refs(quarantined_page) >= 1,
        "quarantined page must NOT return to pool free list"
    );
    assert!(
        pc.peek_device_hit_entry(&query, &[], true, None, Some(&id_ref))
            .is_none(),
        "unlinked quarantined snapshots must never match future lookups"
    );
}

/// Review #5389 #1 + #5:
/// - #1: `freeing_victim_snapshot_in_bank` skips a bank entry whose pages are ALL pinned by live
///   requests in favor of a freeable (newer) entry in the same bank, and returns `None` if every
///   entry in the target bank is fully pinned.
/// - #5: `unlink_snapshots_referencing_pages` with a mixed (healthy + quarantined) `Mark::Pages`
///   set releases all healthy KV pages AND all healthy mark pages back to the pool free list while
///   keeping ONLY the quarantined mark page permanently allocated (`refs >= 1`).
#[test]
fn bank_victim_skips_pinned_entry_and_unlink_releases_healthy_mark_pages() {
    // Part 1 (Review #5389 #1): pinned older Turn is skipped in favor of freeable newer Turn.
    {
        let fake = Fake::new(32, 4, 8);
        let mut pc = cache(&fake, 8, 0);

        let turn_a = seq(800, 2 * ROWS);
        let mut pa = pc
            .admit(&fake, &turn_a, turn_a.len(), false, |pages| Placement {
                pages,
                ring: 0,
                len: 0,
                ring_from: 0,
            })
            .unwrap()
            .placement;
        let la = fake.forward(&mut pa, &turn_a).unwrap();
        assert!(pc
            .capture(&fake, SnapshotKind::Turn, &turn_a, &pa, After::from_logits(&la, false))
            .unwrap());
        // Keep `pa` pinned (do NOT release `pa.pages` yet!) so older Turn A has ZERO freeable pages.

        pc.tick();
        let turn_b = seq(900, 2 * ROWS);
        let mut pb = pc
            .admit(&fake, &turn_b, turn_b.len(), false, |pages| Placement {
                pages,
                ring: 0,
                len: 0,
                ring_from: 0,
            })
            .unwrap()
            .placement;
        let lb = fake.forward(&mut pb, &turn_b).unwrap();
        assert!(pc
            .capture(&fake, SnapshotKind::Turn, &turn_b, &pb, After::from_logits(&lb, false))
            .unwrap());
        // Release `pb` so newer Turn B's pages are freeable snapshot-only pages!
        pc.release(&fake, &pb.pages).unwrap();

        let chosen = pc
            .freeing_victim_snapshot_in_bank(SnapshotKind::Turn, None)
            .expect("must select freeable newer Turn B when older Turn A is pinned");
        assert_eq!(
            chosen.tokens, turn_b,
            "Review #5389 #1: bank victim must skip pinned older Turn A and pick freeable Turn B"
        );
        assert!(
            !chosen.snapshot_only_pages.is_empty(),
            "chosen bank victim must actually free pages"
        );

        // If Turn B is ALSO pinned, no entry in Turn bank is freeable -> must return None!
        pc.retain_pages_for_dma(&chosen.pages).unwrap();
        assert!(
            pc.freeing_victim_snapshot_in_bank(SnapshotKind::Turn, None)
                .is_none(),
            "Review #5389 #1: must return None when every entry in target bank is pinned"
        );
        pc.release_dma_pages(&fake, &chosen.pages).unwrap();
        pc.release(&fake, &pa.pages).unwrap();
        pc.clear(&fake).unwrap();
    }

    // Part 2 (Review #5389 #5): mixed healthy + quarantined `Mark::Pages` set releases EVERY
    // healthy KV page and EVERY healthy mark page back to `pool().free()`, retaining ONLY the
    // quarantined mark page!
    {
        let fake = Fake::pooled(32, 4);
        let mut pc = cache(&fake, 8, 0);
        assert!(MARK_PAGES >= 2, "test requires >= 2 mark pages to exercise mixed quarantine");

        let tokens = seq(950, 2 * ROWS);
        let mut p = pc
            .admit(&fake, &tokens, tokens.len(), false, |pages| Placement {
                pages,
                ring: 0,
                len: 0,
                ring_from: 0,
            })
            .unwrap()
            .placement;
        let logits = fake.forward(&mut p, &tokens).unwrap();
        assert!(pc
            .capture(&fake, SnapshotKind::Prompt, &tokens, &p, After::from_logits(&logits, false))
            .unwrap());
        pc.release(&fake, &p.pages).unwrap();

        let victim = pc.freeing_victim_snapshot(None).unwrap();
        let kv_pages = victim.pages.clone();
        let mark_pages = victim.sole_owner_pages[kv_pages.len()..].to_vec();
        assert_eq!(mark_pages.len(), MARK_PAGES);

        let bad_mark = mark_pages[0];
        let healthy_marks = &mark_pages[1..];
        assert!(!healthy_marks.is_empty());

        let unlinked = pc.unlink_snapshots_referencing_pages(&fake, &[bad_mark]);
        assert_eq!(unlinked, 1);
        assert_eq!(pc.retained_entry_count(), 0);
        assert_eq!(
            pc.pool().refs(bad_mark),
            1,
            "quarantined mark page must stay permanently referenced"
        );
        for &kp in &kv_pages {
            assert_eq!(pc.pool().refs(kp), 0, "healthy KV page {kp} must return to free list");
        }
        for &hm in healthy_marks {
            assert_eq!(
                pc.pool().refs(hm),
                0,
                "Review #5389 #5: healthy mark page {hm} must return to free list instead of leaking"
            );
        }
        assert_eq!(
            pc.pool().free(),
            pc.pool().capacity() - 1,
            "Review #5389 #5: ONLY the single quarantined mark page may stay allocated"
        );
    }
}

/// `#1521` PR 7: verifies `PrefixCache` arena staging mark slot helpers (`snapshot_entry_mark_slot`,
/// `mark_arena_free`, `take_staging_mark_slot` including LRU eviction on a full arena,
/// `release_staging_mark_slot`, `quarantine_staging_mark_slot`) and `validate_family_kv_tier_spec`
/// for mark-bearing + `OpenPageRows::CarriedByMark` layouts.
#[test]
fn staging_mark_slot_lifecycle_and_mark_bearing_kv_tier_spec_contract() {
    use super::family::validate_family_kv_tier_spec;
    use cuteafd_core::prefix::{FamilyKvTierSpec, KvTierPageKind};

    let fake = Fake::new(32, 4, 2);
    let mut pc = cache(&fake, 8, 0);
    assert_eq!(pc.mark_arena_slots(), 2);
    assert_eq!(pc.mark_arena_free(), 2);

    let p1_tokens = seq(100, 2 * ROWS);
    let (_, _, p1) = serve(&mut pc, &fake, 0, &p1_tokens, &[], 16);
    pc.release(&fake, &p1.pages).unwrap();
    let p2_tokens = seq(200, 2 * ROWS);
    let (_, _, p2) = serve(&mut pc, &fake, 1, &p2_tokens, &[], 16);
    pc.release(&fake, &p2.pages).unwrap();
    assert_eq!(pc.mark_arena_free(), 0, "both arena mark slots held by retained snapshots");

    let victim = pc.freeing_victim_snapshot(None).expect("victim exists");
    assert!(
        pc.snapshot_entry_mark_slot(victim.id).is_some(),
        "retained mark-bearing snapshot must expose its live MarkSlot"
    );
    assert_eq!(
        pc.evictable_snapshot_by_id(victim.id).map(|s| s.id),
        Some(victim.id),
        "evictable_snapshot_by_id returns exact selected victim"
    );

    // Protecting `keep = Some(victim.id)` prevents `take_staging_mark_slot` from clobbering an
    // active eviction entry, evicting the other entry instead (Review #5437 #1).
    let slot = pc
        .take_staging_mark_slot(&fake, Some(victim.id))
        .unwrap()
        .expect("staging slot acquired while protecting keep entry");
    assert!(
        pc.snapshot_entry_mark_slot(victim.id).is_some(),
        "protected `keep` entry and its MarkSlot must stay intact"
    );
    assert_eq!(pc.mark_arena_free(), 0);
    pc.release_staging_mark_slot(&fake, slot).unwrap();
    assert_eq!(pc.mark_arena_free(), 1, "released staging slot returns to MarkArena");

    // Quarantining a staging slot permanently removes it from MarkArena reuse.
    let bad_slot = pc.take_staging_mark_slot(&fake, Some(victim.id)).unwrap().expect("staging slot");
    assert_eq!(pc.mark_arena_free(), 0);
    let q_before = pc.stats().quarantined;
    pc.quarantine_staging_mark_slot(bad_slot);
    assert_eq!(pc.stats().quarantined, q_before + 1);
    assert_eq!(pc.mark_arena_free(), 0, "quarantined staging slot never returns to free list");
    // With only `victim.id` left and protected by `keep`, `take_staging_mark_slot` refuses to drop it.
    assert_eq!(pc.take_staging_mark_slot(&fake, Some(victim.id)).unwrap(), None);
    assert!(pc.snapshot_entry_mark_slot(victim.id).is_some());

    // `validate_family_kv_tier_spec` contract for mark-bearing specs (`glm54` / `nemochonk`).
    let mut layout = fake.layout();
    layout.page_rows = 64;
    let spec = FamilyKvTierSpec::supported_with_marks_spark_and_host_ddr5(
        "glm54",
        KvTierPageKind::MlaHybridWithMarks,
        64,
        false,
        false,
    );
    assert!(validate_family_kv_tier_spec(&spec, layout).is_ok());
    layout.open_page = OpenPageRows::CarriedByMark;
    assert!(validate_family_kv_tier_spec(&spec, layout).is_ok());

    let mut not_carried = layout;
    not_carried.open_page = OpenPageRows::NotCarried;
    assert!(validate_family_kv_tier_spec(&spec, not_carried).is_err());

    let mut pool_marks = layout;
    pool_marks.mark_store = MarkStore::Pool { pages: 1, reserved: 1 };
    assert!(validate_family_kv_tier_spec(&spec, pool_marks).is_err());

    let mut no_marks = layout;
    no_marks.mark_bytes = 0;
    assert!(validate_family_kv_tier_spec(&spec, no_marks).is_err());

    let mut with_draft = layout;
    with_draft.draft_page_bytes = 1024;
    assert!(validate_family_kv_tier_spec(&spec, with_draft).is_err());
}

/// `#53410` `[IMPORTANT] #2, #3, #5` + `[NIT] #9` + `#53988` `[IMPORTANT] #2`:
/// - `eviction_count()` matches `stats().evictions` in O(1); `note_capture_skip()` increments `capture_skips`.
/// - `is_sole_entry_owner_at` handles `held_dma_pages`, missing DMA refs, prefix forks, and bounds.
/// - `is_sole_owner_of_pages` rejects any Turn sharing pages with a retained Prompt under EVERY
///   `ReuseRule` (`EXACT`, `V41`, and `paged(ROWS)`), preserving Prompts that the vault cannot serve,
///   and accepts the Turn once it is the sole owner of its pages.
/// - `set_kv_tier_active_eviction` / `set_kv_tier_defer_card_eviction` mark `settled() == false`
///   and prevent `make_room_for` from evicting the in-flight eviction victim (or any snapshot while
///   deferring card eviction).
#[test]
fn kv_tier_cache_helpers_ownership_superseded_rules_and_eviction_protection() {
    // 1. `eviction_count()`, `note_capture_skip()`, and `is_sole_entry_owner_at` (including `held_dma_pages`).
    {
        let fake = Fake::new(16, 4, 8);
        let mut pc = cache(&fake, 4, 0);
        assert_eq!(pc.eviction_count(), 0);
        let t1 = seq(10, 2 * ROWS);
        let (_, _, p1) = serve(&mut pc, &fake, 0, &t1, &[], 4 * ROWS);
        pc.release(&fake, &p1.pages).unwrap();
        let victim = pc.freeing_victim_snapshot(None).expect("victim");
        assert!(pc.is_sole_entry_owner_at(victim.id, &victim.pages, 0..2, &[]));
        assert!(!pc.is_sole_entry_owner_at(victim.id, &victim.pages, 0..3, &[]));
        assert!(!pc.is_sole_entry_owner_at(victim.id + 99, &victim.pages, 0..1, &[]));

        // Retaining page 0 for live DMA adds 1 pool ref: `is_sole_entry_owner_at` MUST reject
        // when `held_dma_pages` omits it and accept when `held_dma_pages` accounts for it!
        pc.retain_pages_for_dma(&[victim.pages[0]]).unwrap();
        assert!(
            !pc.is_sole_entry_owner_at(victim.id, &victim.pages, 0..2, &[]),
            "unaccounted DMA ref must fail sole-owner check"
        );
        assert!(
            pc.is_sole_entry_owner_at(victim.id, &victim.pages, 0..2, &[victim.pages[0]]),
            "explicitly accounted held_dma_pages must pass sole-owner check"
        );

        // A live request forking `victim` adds a third-party ref on page 0 -> MUST fail even with DMA accounted!
        let mut t1_ext = t1.clone();
        t1_ext.push(999);
        let fork = pc
            .admit(&fake, &t1_ext, 3 * ROWS, false, |pages| Placement {
                pages,
                ring: 1,
                len: 0,
                ring_from: 0,
            })
            .unwrap();
        assert_eq!(fork.resume, 2 * ROWS);
        assert!(
            !pc.is_sole_entry_owner_at(victim.id, &victim.pages, 0..1, &[victim.pages[0]]),
            "live fork ref on unit 0 must immediately fail sole-owner check"
        );
        pc.release(&fake, &fork.placement.pages).unwrap();
        pc.release_dma_pages(&fake, &[victim.pages[0]]).unwrap();
        assert!(pc.is_sole_entry_owner_at(victim.id, &victim.pages, 0..2, &[]));

        pc.note_capture_skip();
        assert_eq!(pc.stats().capture_skips, 1);
        assert!(pc.evict_snapshot(&fake, victim.id).unwrap());
        assert_eq!(pc.eviction_count(), 1);
        assert_eq!(pc.eviction_count(), pc.stats().evictions);
    }

    // 2. `is_sole_owner_of_pages`: EVERY `ReuseRule` (`EXACT`, `V41`, AND `paged(ROWS)`) must
    //    keep Prompts intact — a Turn sharing pages with its Prompt is NOT sole owner until the
    //    Prompt is no longer sharing those pages!
    for (rule, markless) in [
        (ReuseRule::EXACT, false),
        (ReuseRule::V41, false),
        (ReuseRule::paged(ROWS), true),
    ] {
        let mut fake = Fake::new(24, 4, if markless { 0 } else { 8 });
        fake.rule = rule;
        fake.markless = markless;
        let mut pc = cache(&fake, 4, 0);
        let prompt = seq(20, 2 * ROWS);
        let reply = seq(21, ROWS);
        let (_, _, p) = serve(&mut pc, &fake, 0, &prompt, &reply, 4 * ROWS);
        pc.release(&fake, &p.pages).unwrap();
        let turn_v = pc
            .freeing_victim_snapshot_in_bank(SnapshotKind::Turn, None)
            .expect("turn victim");
        assert!(
            !pc.is_sole_owner_of_pages(&turn_v, &turn_v.pages),
            "rule {rule:?}: Turn sharing pages with retained Prompt must NOT claim sole ownership"
        );
        let prompt_v = pc
            .freeing_victim_snapshot_in_bank(SnapshotKind::Prompt, None)
            .expect("prompt victim");
        assert!(pc.evict_snapshot(&fake, prompt_v.id).unwrap());
        let turn_sole = pc
            .freeing_victim_snapshot_in_bank(SnapshotKind::Turn, None)
            .expect("sole turn victim");
        assert!(
            pc.is_sole_owner_of_pages(&turn_sole, &turn_sole.pages),
            "rule {rule:?}: once Prompt is gone, Turn is sole owner of all its pages"
        );
        assert!(!pc.is_sole_owner_of_pages(&turn_sole, &[]));
    }

    // 4. Active-eviction protection and `kv_tier_defer_card_eviction` in `make_room_for` + `settled()`.
    {
        let fake = Fake::new(4, 4, 8);
        let mut pc = cache(&fake, 4, 0);
        let t1 = seq(60, 2 * ROWS);
        let t2 = seq(70, 2 * ROWS);
        let (_, _, p1) = serve(&mut pc, &fake, 0, &t1, &[], 2 * ROWS);
        pc.release(&fake, &p1.pages).unwrap();
        let (_, _, p2) = serve(&mut pc, &fake, 1, &t2, &[], 2 * ROWS);
        pc.release(&fake, &p2.pages).unwrap();
        assert_eq!(pc.pool().free(), 0);
        assert!(pc.settled());

        let oldest = pc.freeing_victim_snapshot(None).expect("oldest");
        pc.set_kv_tier_active_eviction(Some(oldest.id));
        assert!(!pc.settled(), "active KV-tier eviction marks cache non-settled");

        // `make_room_for(2)` MUST skip `oldest` (evicting `t2` instead)!
        assert!(pc.make_room(&fake, 2, None).unwrap());
        assert!(
            pc.evictable_snapshot_by_id(oldest.id).is_some(),
            "protected active-eviction entry must stay intact when another victim frees room"
        );
        // Asking for 4 pages (more than free=2) MUST NOT evict `oldest` -> returns `Ok(false)`!
        assert!(!pc.make_room(&fake, 4, None).unwrap());
        assert!(pc.evictable_snapshot_by_id(oldest.id).is_some());

        // With `kv_tier_defer_card_eviction = true`, `make_room` never evicts ANY entry.
        pc.set_kv_tier_active_eviction(None);
        assert!(pc.settled());
        pc.set_kv_tier_defer_card_eviction(true);
        assert!(!pc.settled());
        assert!(pc.make_room(&fake, 2, None).unwrap(), "already-free pages still succeed");
        assert!(!pc.make_room(&fake, 4, None).unwrap(), "short pages defer without evicting");
        assert!(pc.evictable_snapshot_by_id(oldest.id).is_some());
        pc.set_kv_tier_defer_card_eviction(false);
        assert!(pc.settled());
    }
}

#[test]
fn vault_prefix_rebind_accepts_the_last_physical_page_with_reserved_ids() {
    let fake = Fake::pooled(MARK_PAGES + 1, 2);
    let mut pc = cache(&fake, 4, 0);
    // Hold the low IDs until the prompt gets the highest one, then free them for its mark.
    let build = |pages| Placement { pages, ring: 0, len: 0, ring_from: 0 };
    let held = pc.admit_cold(&fake, MARK_PAGES * ROWS, MARK_PAGES * ROWS, build).unwrap().placement;
    let mut prompt = pc.admit_cold(&fake, ROWS, ROWS, build).unwrap().placement;
    pc.release(&fake, &held.pages).unwrap();
    let page = prompt.pages[0];
    assert_eq!(page as usize, pc.pool().total_pages() - 1);
    assert!(page as usize >= pc.pool().capacity());
    let tokens = seq(100, ROWS);
    fake.forward(&mut prompt, &tokens).unwrap();
    assert!(pc.capture(&fake, SnapshotKind::Prompt, &tokens, &prompt, After::default()).unwrap());
    pc.release(&fake, &prompt.pages).unwrap();
    let owner = pc.oldest_entry_in_bank(SnapshotKind::Prompt, None).unwrap();
    assert_eq!(pc.find_vault_prefix(&[DevicePageId { compressor: 0, page, generation: pc.pool().generation(page) }]), Some(owner));
    assert_eq!(pc.find_vault_prefix(&[DevicePageId { compressor: 0, page: pc.pool().total_pages() as u32, generation: 0 }]), None);
    pc.clear(&fake).unwrap();
}

#[test]
fn shared_system_prompt_move_requires_retained_owner_and_whole_private_suffix() {
    let mut fake = Fake::new(24, 4, 0);
    fake.rule = ReuseRule::paged(ROWS);
    fake.markless = true;
    let mut pc = cache(&fake, 8, 0);
    let root = seq(10, 2 * ROWS);
    let a = [root.clone(), seq(100, 2 * ROWS)].concat();
    let b = [root, seq(200, 2 * ROWS)].concat();
    let (_, _, pa) = serve(&mut pc, &fake, 0, &a, &[], a.len());
    pc.release(&fake, &pa.pages).unwrap();
    let owner = pc.oldest_entry_in_bank(SnapshotKind::Prompt, None).unwrap();
    let (resume, _, pb) = serve(&mut pc, &fake, 1, &b, &[], b.len());
    assert_eq!(resume, 2 * ROWS);
    let sibling = pc.oldest_entry_in_bank(SnapshotKind::Prompt, Some(owner)).unwrap();
    let victim = pc.evictable_snapshot_by_id(owner).unwrap();
    let plan = |pc: &PrefixCache<Shared>, width| {
        let v = pc.evictable_snapshot_by_id(owner).unwrap();
        pc.vault_move_plan(&v, &v.pages, width)
    };
    assert_eq!(&victim.pages[..2], &pb.pages[..2]);
    assert_eq!(plan(&pc, 2), Some(Some((sibling, 2))));
    assert!(plan(&pc, 4).is_none(), "cannot split a native unit");
    pc.retain_pages_for_dma(&victim.pages[3..4]).unwrap();
    assert!(plan(&pc, 2).is_none(), "DMA pins the private suffix");
    pc.release_dma_pages(&fake, &victim.pages[3..4]).unwrap();
    // Protect against an exact recapture during a store, even with spare bank slots.
    pc.set_kv_tier_active_eviction(Some(owner));
    pc.set_kv_tier_eviction_anchor(Some(sibling));
    assert!(!pc.capture(&fake, SnapshotKind::Prompt, &b, &pb, After::default()).unwrap());
    assert!(pc.has_vault_prefix(sibling, 2));
    pc.set_kv_tier_active_eviction(None);
    let prefix = pc.resident_prefix(sibling, 2).unwrap();
    let shorter = pc.resident_prefix(sibling, 1).unwrap();
    assert_eq!(prefix.pages().as_ptr(), shorter.pages().as_ptr());
    assert_eq!(shorter.pages().len(), 1);
    assert_eq!(pc.resolve_resident_prefix(&prefix), Some(sibling));
    let frames = prefix.pages().to_vec();
    assert!(pc.find_vault_prefix(&frames).is_some());
    let mut stale = frames.clone();
    stale[1].compressor = 1;
    assert_eq!(pc.find_vault_prefix(&stale), None, "draft pages cannot anchor target KV");
    stale = frames.clone();
    stale[1].generation = stale[1].generation.wrapping_add(1);
    assert_eq!(pc.find_vault_prefix(&stale), None, "every generation must match");
    stale = frames.clone();
    stale.reverse();
    assert_eq!(pc.find_vault_prefix(&stale), None, "page order must match");
    // Equal-sized siblings compete by recency, including traffic through the vault.
    let third = [a[..2 * ROWS].to_vec(), seq(300, 2 * ROWS)].concat();
    let (_, _, third_p) = serve(&mut pc, &fake, 2, &third, &[], third.len());
    pc.release(&fake, &third_p.pages).unwrap();
    let third_id = pc.retained_entry_ids().find(|&id| id != sibling && id != owner).unwrap();
    assert_eq!(plan(&pc, 2), Some(Some((third_id, 2))));
    assert!(!pc.has_vault_prefix(third_id, 5));
    let restored = pc.admit_vault_restore(&fake, a.len(), a.len(), Some((sibling, 2)), |pages| Placement {
        pages, ring: 3, len: 0, ring_from: 0,
    }).unwrap().placement;
    pc.release(&fake, &restored.pages).unwrap();
    assert_eq!(plan(&pc, 2), Some(Some((sibling, 2))));
    assert!(pc.evict_snapshot(&fake, third_id).unwrap());
    assert!(pc.evict_snapshot(&fake, sibling).unwrap());
    assert_eq!(pc.resolve_resident_prefix(&prefix), Some(owner));
    assert!(plan(&pc, 2).is_none(), "a running placement alone cannot anchor a restore");
    pc.release(&fake, &pb.pages).unwrap();
    assert_eq!(plan(&pc, 2), Some(None));
}
