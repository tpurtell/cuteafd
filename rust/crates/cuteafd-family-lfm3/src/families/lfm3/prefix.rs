//! Recurrent snapshots occur at the exact committed token frontier on every rank.
use super::storage::{Cache, Plane};
use crate::shared::{
    bms_kernels::copy_open_page,
    memory::device::Stream,
    prefix::{view, PrefixCopies, Reader},
    qwen::scheduler,
};
use anyhow::{ensure, Context, Result};
use cuteafd_engine::prefix::{
    BoxError, FamilyLayout, MarkSlot, MarkStore, PrefixFamily, ReuseRule, TailCopy,
};
use cuteafd_ffi::CuteafdDeviceBuffer as Buffer;
use cuteafd_hostcache::copy::DeviceRange;
use cuteafd_loader_lfm3::families::lfm3::cache::PAGE_ROWS;
use std::rc::Rc;

#[derive(Clone, Default)]
pub struct Placement {
    pub pages: Vec<u32>,
    pub slot: usize,
    pub len: usize,
}
impl scheduler::Placement for Placement {
    fn len(&self) -> usize {
        self.len
    }
    fn set_len(&mut self, len: usize) {
        self.len = len
    }
    fn units(&self) -> &[u32] {
        &self.pages
    }
    fn slot(&self) -> i32 {
        self.slot as i32
    }
    fn spans(&self) -> &[cuteafd_core::MediaSpan] {
        &[]
    }
}

pub struct Prefix<'a> {
    // Fences and streams retire while the allocations they reference are live.
    copies: PrefixCopies<'a>,
    readers: Vec<Vec<Rc<Stream<'a>>>>,
    caches: Vec<Rc<Cache<'a>>>,
    layout: FamilyLayout,
}
impl<'a> Prefix<'a> {
    pub fn new(caches: Vec<Rc<Cache<'a>>>, readers: Vec<Vec<Rc<Stream<'a>>>>) -> Result<Self> {
        ensure!(
            matches!(caches.len(), 1 | 2) && caches.len() == readers.len(),
            "invalid LFM3 prefix rank count"
        );
        let first = &caches[0];
        let library = first.live.device.library;
        let mut groups = Vec::new();
        for (cache, group) in caches.iter().zip(&readers) {
            ensure!(
                cache.layout.identity == first.layout.identity
                    && cache.layout.pages == first.layout.pages
                    && cache.layout.slots == first.layout.slots
                    && cache.mark_slots == first.mark_slots
                    && !group.is_empty()
                    && group.iter().all(|s| s.device.id == cache.live.device.id
                        && std::ptr::eq(library, s.device.library)),
                "inconsistent LFM3 cache readers or rank layout"
            );
            groups.push(
                group
                    .iter()
                    .map(|s| Reader {
                        device: s.device.id,
                        stream: s.raw,
                    })
                    .collect(),
            );
        }
        let copies = PrefixCopies::new(library, groups)?;
        let layout = FamilyLayout { open_page: cuteafd_core::prefix::OpenPageRows::of(first.layout.bms.is_some(), true),
            page_rows: PAGE_ROWS as usize,
            pages: first.layout.pages,
            page_bytes: caches.iter().map(|c| c.layout.page_bytes).sum(),
            mark_bytes: caches.iter().map(|c| c.layout.mark_bytes).sum(),
            draft_bytes: 0,
            draft_page_bytes: 0,
            rule: ReuseRule::EXACT,
            mark_store: MarkStore::Arena,
            page_owners: Default::default(),
        };
        Ok(Self {
            copies,
            caches,
            readers,
            layout,
        })
    }

    fn clear_conv(&self, slot: usize) -> Result<()> {
        for (rank, cache) in self.caches.iter().enumerate() {
            ensure!(
                slot < cache.layout.slots,
                "LFM3 recurrent slot exceeds admission"
            );
            self.copies.ordered(rank, |stream| {
                for plane in &cache.layout.layers {
                    if let Plane::Conv { start, bytes, .. } = *plane {
                        let state = view(cache.live.buffer, start + slot * bytes, bytes)?;
                        // SAFETY: this rank retains its live slot allocation and fences each reader.
                        unsafe {
                            self.readers[rank][0]
                                .device
                                .library
                                .cuda_zero_bytes_async(state, bytes, stream)?
                        };
                    }
                }
                if let Some(plan) = &cache.layout.bms {
                    let bms = cache.bms.as_ref().context("missing LFM3 staging owner")?;
                    let (range, _) = plan.mark_copy(slot)?;
                    let dst = view(bms.staging.buffer, range.start, range.len())?;
                    // SAFETY: same stream fences as conv reset; this slot belongs to the fresh placement.
                    unsafe {
                        self.readers[rank][0]
                            .device
                            .library
                            .cuda_zero_bytes_async(dst, dst.bytes, stream)?
                    };
                }
                Ok(())
            })?;
        }
        Ok(())
    }

    fn move_mark(&self, slot: MarkSlot, p: &Placement, len: usize, capture: bool) -> Result<()> {
        for (rank, cache) in self.caches.iter().enumerate() {
            let mark = cache.mark(slot.0 as usize)?;
            let spans = cache.layout.mark_copies(p.slot, len)?;
            let library = self.readers[rank][0].device.library;
            self.copies.ordered(rank, |stream| {
                if capture && len < (cache.layout.ring.window as usize) {
                    // An early frontier has fewer visible SWA records than the fixed host slab.
                    // SAFETY: no reader uses this private destination until publication after drain.
                    unsafe { library.cuda_zero_bytes_async(mark, mark.bytes, stream)? };
                }
                for (live, saved) in spans {
                    let live = view(cache.live.buffer, live.start, live.len())?;
                    let saved = view(mark, saved.start, saved.len())?;
                    let (source, destination) = if capture {
                        (live, saved)
                    } else {
                        (saved, live)
                    };
                    // SAFETY: the live and retained backings are separate, bounds-checked and fenced.
                    unsafe { library.copy_d2d_async(destination, source, source.bytes, stream)? };
                }
                Ok(())
            })?;
            if let Some(plan) = &cache.layout.bms {
                let bms = cache.bms.as_ref().context("missing LFM3 staging owner")?;
                let (live, saved) = plan.mark_copy(p.slot)?;
                // SAFETY: cache and mark allocations are retained by Prefix; the shared
                // helper fences all reader streams and zeroes stale bytes on capture only.
                unsafe {
                    copy_open_page(
                        &self.copies,
                        library,
                        rank,
                        plan.staging().mark_segment(),
                        view(bms.staging.buffer, live.start, live.len())?,
                        view(mark, saved.start, saved.len())?,
                        len,
                        capture,
                    )?
                };
            }
        }
        Ok(())
    }

    fn page_slices(&self, page: u32, rows: usize) -> Result<Vec<(usize, Buffer)>> {
        ensure!(
            (page as usize) < self.layout.pages && rows <= self.layout.page_rows,
            "LFM3 page copy exceeds pool"
        );
        let mut out = Vec::new();
        for (rank, cache) in self.caches.iter().enumerate() {
            for (layer, plane) in cache.layout.layers.iter().enumerate() {
                if matches!(plane, Plane::Paged { .. }) {
                    for range in cache.layout.page_ranges(layer, page as usize, rows)? {
                        out.push((rank, view(cache.paged.buffer, range.start, range.len())?));
                    }
                }
            }
        }
        Ok(out)
    }
}

impl PrefixFamily for Prefix<'_> {
    type Placement = Placement;
    fn write_frontier(&self, len: usize) -> usize {
        if self.caches[0].layout.bms.is_some() {
            cuteafd_core::bms_write_frontier(len)
        } else {
            len
        }
    }
    fn record_format(&self) -> cuteafd_core::PrefixIdentity {
        self.caches[0].layout.identity
    }
    fn layout(&self) -> FamilyLayout {
        self.layout.clone()
    }
    fn kv_tier_spec(&self) -> cuteafd_engine::prefix::FamilyKvTierSpec {
        let layout = self.layout();
        cuteafd_engine::prefix::FamilyKvTierSpec::unsupported(
            "lfm3",
            cuteafd_engine::prefix::KvTierPageKind::GqaHybridWithMarks,
            true,
            layout.mark_bytes > 0,
            layout.page_owners == cuteafd_engine::prefix::PageOwners::Parity,
            layout.draft_bytes > 0 || layout.draft_page_bytes > 0,
            "lfm3 carries positional short-conv recurrent marks (and optional BMS open-page marks); vaulted mark payloads are not yet implemented (#1521)",
        )
    }
    fn pages<'p>(&self, p: &'p Placement) -> &'p [u32] {
        &p.pages
    }
    fn extend_pages(&self, p: &mut Placement, pages: &[u32]) -> Result<(), BoxError> {
        p.pages.extend_from_slice(pages);
        Ok(())
    }
    fn commit_point(&self, p: &Placement) -> usize {
        p.len
    }
    fn bind(&self, p: &mut Placement) -> Result<(), BoxError> {
        Ok(self.clear_conv(p.slot)?)
    }
    fn capture(&self, slot: MarkSlot, p: &Placement, len: usize) -> Result<(), BoxError> {
        if p.len != len {
            return Err("LFM3 convolution state requires the exact committed frontier".into());
        }
        Ok(self.move_mark(slot, p, len, true)?)
    }
    fn restore(
        &self,
        mark: Option<MarkSlot>,
        p: &mut Placement,
        len: usize,
    ) -> Result<(), BoxError> {
        if len.div_ceil(self.layout.page_rows) > p.pages.len() {
            return Err("LFM3 restore exceeds the admitted page list".into());
        }
        if let Some(slot) = mark {
            self.move_mark(slot, p, len, false)?
        } else if len == 0 {
            self.clear_conv(p.slot)?
        } else {
            return Err("LFM3 restore requires a recurrent mark".into());
        }
        p.len = len;
        Ok(())
    }
    fn copy_rows(&self, copy: TailCopy) -> Result<(), BoxError> {
        let from = self.page_slices(copy.from, copy.rows)?;
        let to = self.page_slices(copy.to, copy.rows)?;
        let batch = to
            .into_iter()
            .zip(from)
            .map(|((rank, dst), (_, src))| (rank, dst, src))
            .collect::<Vec<_>>();
        // SAFETY: the shared pool allocated a private destination and retains both pages through drain.
        Ok(unsafe { self.copies.copy_d2d(&batch) }?)
    }
    fn drain(&self) -> Result<(), BoxError> {
        Ok(self.copies.drain()?)
    }
    fn page_segments(&self, page: u32) -> Vec<DeviceRange> {
        self.page_slices(page, self.layout.page_rows)
            .expect("shared pool supplied an admitted LFM3 page")
            .into_iter()
            .map(|(_, b)| DeviceRange {
                addr: b.ptr as u64,
                bytes: b.bytes,
            })
            .collect()
    }
    fn mark_segments(&self, slot: MarkSlot) -> Vec<DeviceRange> {
        self.caches
            .iter()
            .map(|c| {
                let b = c
                    .mark(slot.0 as usize)
                    .expect("shared pool supplied an admitted LFM3 mark");
                DeviceRange {
                    addr: b.ptr as u64,
                    bytes: b.bytes,
                }
            })
            .collect()
    }
}
