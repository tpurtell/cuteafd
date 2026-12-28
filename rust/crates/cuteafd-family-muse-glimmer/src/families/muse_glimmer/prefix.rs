//! Full pages are reference-shared. Sliding marks hold the committed
//! chronological window, independent of slot and physical wrap point.
use super::engine::{view, Engine, Kv};
use crate::shared::{
    memory::{
        device::{Allocation, Stream},
        Tag,
    },
    prefix::{PrefixCopies, Reader},
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{prefix::AppendRing, KvRecords, PrefixIdentity};
use cuteafd_engine::prefix::{
    BoxError, FamilyLayout, MarkSlot, MarkStore, PrefixFamily, ReuseRule, TailCopy,
};
use cuteafd_hostcache::copy::DeviceRange;
use cuteafd_loader_muse_glimmer::families::muse_glimmer::PAGE_ROWS;
use std::rc::Rc;

#[derive(Debug, Clone, Default)]
pub struct Placement {
    pub slot: usize,
    pub pages: Vec<u32>,
    pub len: usize,
    pub media: Option<cuteafd_engine::media::RequestMedia>,
}
impl crate::shared::qwen::scheduler::Placement for Placement {
    fn len(&self) -> usize {
        self.len
    }
    fn set_len(&mut self, len: usize) {
        self.len = len;
    }
    fn units(&self) -> &[u32] {
        &self.pages
    }
    fn slot(&self) -> i32 {
        self.slot as i32
    }
    fn spans(&self) -> &[cuteafd_core::MediaSpan] {
        self.media.as_ref().map_or(&[], |m| m.spans())
    }
}

pub struct Prefix<'a> {
    copies: PrefixCopies<'a>,
    _readers: Vec<Rc<Stream<'a>>>,
    kv: Vec<Rc<Kv<'a>>>,
    marks: Vec<Rc<Allocation<'a>>>,
    slots: usize,
    mark: usize,
    identity: PrefixIdentity,
}

fn runs(
    ring: AppendRing,
    len: usize,
    slot: usize,
    slots: usize,
    layer: usize,
    record: usize,
) -> impl Iterator<Item = (usize, usize, usize)> {
    ring.visible(len as u64).into_iter().map(move |r| {
        let row = (layer * slots + slot) * ring.rows as usize + r.slot as usize;
        let mark = layer * ring.window as usize + r.offset as usize;
        (row * record, mark * record, r.rows as usize * record)
    })
}

impl<'a> Prefix<'a> {
    pub fn new(lanes: &[Engine<'a>], slots: usize) -> Result<Self> {
        let first = lanes
            .first()
            .context("Glimmer prefix needs a reader lane")?;
        let kv = first
            .ranks()
            .iter()
            .map(|r| r.kv.clone())
            .collect::<Vec<_>>();
        let cache = &kv[0];
        let full = KvRecords::gqa_serving_rows(cache.formats.full, 2, 128);
        let sliding = KvRecords::gqa_serving_rows(cache.formats.sliding, 2, 128);
        let mut identity = PrefixIdentity::new("muse_glimmer_swa_windows_v1", full)
            .with_split(cache.layout.geometry.kv_split())
            .with_rht128_digest(cache.layout.digest);
        if full != sliding {
            identity = identity.with_swa(sliding);
        }
        let mark = usize::try_from(cache.layout.geometry.ranks[0].retained_mark_bytes)?;
        let mut marks = Vec::new();
        let mut readers = vec![Vec::new(); kv.len()];
        let mut streams = Vec::new();
        for lane in lanes {
            ensure!(
                lane.ranks().len() == kv.len(),
                "Glimmer lane rank count mismatch"
            );
            for (i, r) in lane.ranks().iter().enumerate() {
                ensure!(
                    Rc::ptr_eq(&r.kv, &kv[i]),
                    "Glimmer lanes must share the prefix pool"
                );
                readers[i].push(Reader {
                    device: r.stream.device.id,
                    stream: r.stream.raw,
                });
                streams.push(r.stream.clone());
            }
        }
        if slots > 0 {
            let bytes = slots
                .checked_mul(mark)
                .context("Glimmer mark arena overflow")?;
            for rank in &kv {
                let d = rank.pool.device;
                let arena = Allocation::new(d, bytes, Tag::prefix("glimmer/marks"))?;
                d.run(|| d.library.cuda_zero_bytes(arena.buffer, bytes))?;
                marks.push(Rc::new(arena));
            }
        }
        let copies = PrefixCopies::new(cache.pool.device.library, readers)?;
        Ok(Self {
            copies,
            _readers: streams,
            kv,
            marks,
            slots,
            mark,
            identity,
        })
    }
    pub fn snapshot_owners(&self) -> Vec<Rc<Allocation<'a>>> {
        self.kv
            .iter()
            .map(|r| r.pool.clone())
            .chain(self.marks.iter().cloned())
            .collect()
    }
    fn move_mark(&self, slot: MarkSlot, p: &Placement, len: usize, capture: bool) -> Result<()> {
        ensure!(
            (slot.0 as usize) < self.slots && p.slot < self.kv[0].slots,
            "invalid Glimmer prefix slot"
        );
        let mut copies = Vec::new();
        for (i, kv) in self.kv.iter().enumerate() {
            let ring = kv.layout.ring;
            let record = kv.layout.sliding_record_bytes as usize;
            let mut windows = self.mark;
            if let Some(segment) = kv.layout.open_page {
                let bytes = segment.bytes();
                windows -= bytes;
                let staged = view(
                    kv.staging
                        .as_ref()
                        .context("missing Glimmer staging")?
                        .buffer,
                    p.slot * bytes,
                    bytes,
                )?;
                let marked = view(
                    self.marks[i].buffer,
                    slot.0 as usize * self.mark + windows,
                    bytes,
                )?;
                // SAFETY: both slot views belong to this rank, and Prefix
                // owns the staging, mark and fenced streams until drain.
                unsafe {
                    crate::shared::bms_kernels::copy_open_page(
                        &self.copies,
                        kv.pool.device.library,
                        i,
                        segment,
                        staged,
                        marked,
                        len,
                        capture,
                    )?;
                }
            }
            let layers = windows / (ring.window as usize * record);
            for layer in 0..layers {
                for (from, to, n) in runs(ring, len, p.slot, kv.slots, layer, record) {
                    let a = view(kv.rings.buffer, from, n)?;
                    let b = view(self.marks[i].buffer, slot.0 as usize * self.mark + to, n)?;
                    copies.push(if capture { (i, b, a) } else { (i, a, b) });
                }
            }
        }
        // SAFETY: prefix owner pins both allocations and all registered
        // streams until the fenced copies have retired.
        unsafe { self.copies.copy_d2d(&copies) }
    }
}
impl PrefixFamily for Prefix<'_> {
    type Placement = Placement;
    fn record_format(&self) -> PrefixIdentity {
        self.identity
    }
    fn kv_tier_spec(&self) -> cuteafd_engine::prefix::FamilyKvTierSpec {
        let layout = self.layout();
        cuteafd_engine::prefix::FamilyKvTierSpec::unsupported(
            "muse_glimmer",
            cuteafd_engine::prefix::KvTierPageKind::GqaHybridWithMarks,
            true,
            layout.mark_bytes > 0,
            layout.page_owners == cuteafd_engine::prefix::PageOwners::Parity,
            layout.draft_bytes > 0 || layout.draft_page_bytes > 0,
            "muse_glimmer carries positional sliding-window marks (and optional BMS open-page marks); vaulted mark payloads are not yet implemented (#1521)",
        )
    }
    fn layout(&self) -> FamilyLayout {
        FamilyLayout {
            open_page: cuteafd_core::prefix::OpenPageRows::of(self.kv[0].layout.open_page.is_some(), true),
            page_rows: PAGE_ROWS as usize,
            pages: self.kv[0].pages,
            page_bytes: self
                .kv
                .iter()
                .map(|k| k.pool.logical_bytes() / k.pages)
                .sum(),
            mark_bytes: self.mark * self.kv.len(),
            draft_bytes: 0,
            rule: ReuseRule::EXACT,
            mark_store: MarkStore::Arena,
            page_owners: Default::default(),
            draft_page_bytes: 0,
        }
    }
    fn write_frontier(&self, len: usize) -> usize {
        if self.kv[0].layout.open_page.is_some() {
            cuteafd_core::bms_write_frontier(len)
        } else {
            len
        }
    }
    fn capture_reach(&self) -> usize {
        0
    }
    fn pages<'p>(&self, p: &'p Placement) -> &'p [u32] {
        &p.pages
    }
    fn extend_pages(&self, p: &mut Placement, pages: &[u32]) -> Result<(), BoxError> {
        if pages.iter().any(|&v| v as usize >= self.kv[0].pages) {
            return Err("Glimmer page out of bounds".into());
        }
        p.pages.extend_from_slice(pages);
        Ok(())
    }
    fn commit_point(&self, p: &Placement) -> usize {
        p.len
    }
    fn capture(&self, slot: MarkSlot, p: &Placement, len: usize) -> Result<(), BoxError> {
        if p.len != len {
            return Err("Glimmer marks require the committed frontier".into());
        }
        Ok(self.move_mark(slot, p, len, true)?)
    }
    fn restore(
        &self,
        slot: Option<MarkSlot>,
        p: &mut Placement,
        len: usize,
    ) -> Result<(), BoxError> {
        if len.div_ceil(PAGE_ROWS as usize) > p.pages.len() {
            return Err("Glimmer restore exceeds page extent".into());
        }
        if len > 0 {
            self.move_mark(slot.ok_or("missing Glimmer mark")?, p, len, false)?;
        }
        p.len = len;
        Ok(())
    }
    fn copy_rows(&self, c: TailCopy) -> Result<(), BoxError> {
        if c.rows > PAGE_ROWS as usize
            || c.from as usize >= self.kv[0].pages
            || c.to as usize >= self.kv[0].pages
        {
            return Err("Glimmer page tail outside pool".into());
        }
        let mut copies = Vec::new();
        for (i, k) in self.kv.iter().enumerate() {
            let bytes = k.layout.page_bytes as usize;
            for base in (0..k.pool.logical_bytes()).step_by(k.pages * bytes) {
                let record = k.layout.record_bytes as usize;
                let payload = record * PAGE_ROWS as usize;
                // A BMS tail carries the four headers after its records.
                for (offset, n) in [(0, c.rows * record), (payload, bytes - payload)] {
                    if n == 0 {
                        continue;
                    }
                    let at = |id: u32| view(k.pool.buffer, base + id as usize * bytes + offset, n);
                    copies.push((i, at(c.to)?, at(c.from)?));
                }
            }
        }
        // SAFETY: live source and destination pages retained by the prefix cache.
        Ok(unsafe { self.copies.copy_d2d(&copies) }?)
    }
    fn drain(&self) -> Result<(), BoxError> {
        Ok(self.copies.drain()?)
    }
    fn page_segments(&self, page: u32) -> Vec<DeviceRange> {
        self.kv
            .iter()
            .flat_map(|k| {
                let bytes = k.layout.page_bytes as usize;
                (0..k.pool.logical_bytes())
                    .step_by(k.pages * bytes)
                    .map(move |base| DeviceRange {
                        addr: k.pool.buffer.ptr as u64 + (base + page as usize * bytes) as u64,
                        bytes,
                    })
            })
            .collect()
    }
    fn mark_segments(&self, slot: MarkSlot) -> Vec<DeviceRange> {
        self.marks
            .iter()
            .map(|m| DeviceRange {
                addr: m.buffer.ptr as u64 + slot.0 as u64 * self.mark as u64,
                bytes: self.mark,
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn wrapped_mark_matches_visible_rows_after_rejected_verify() {
        for width in [64, 128] {
            let ring = AppendRing::new(2048, width, 64).unwrap();
            let stride = (2048 + width) as usize;
            for len in [1, 2048, 2112, 2176, 2201, 8191, 1048448] {
                let visible = len.min(2048);
                let expected = (len - visible..len).map(|p| p % stride).collect::<Vec<_>>();
                for slot in [0, 2] {
                    let mut observed = Vec::new();
                    for (a, b, n) in runs(ring, len, slot, 3, 38, 272) {
                        assert_eq!(b, (38 * 2048 + observed.len()) * 272);
                        let start = a / 272 - (38 * 3 + slot) * stride;
                        observed.extend(start..start + n / 272);
                    }
                    assert_eq!(observed, expected);
                    assert!((len..len + width as usize).all(|p| !observed.contains(&(p % stride))));
                }
            }
        }
    }
}
