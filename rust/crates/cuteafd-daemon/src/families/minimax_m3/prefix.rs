//! Exact page-reference snapshots: no recurrent state, private marks or replay.
use super::cache::{view, PageBank, Placement, PAGE_ROWS};
#[cfg(test)]
use super::cache::PAGE_PLANES;
use crate::shared::{memory::device::Allocation, prefix::{cuda_copy::range, PrefixCopies, Reader}};
use anyhow::{ensure, Result};
use cuteafd_engine::prefix::{BoxError, FamilyLayout, MarkSlot, MarkStore, PrefixFamily,
    ReuseRule, TailCopy};
use cuteafd_hostcache::copy::DeviceRange;
use std::rc::Rc;
use crate::shared::bms_kernels::copy_open_page;

/// One exact mark: the drafter's window (`draft` bytes) then, under BMS, every rank's open-page
/// segment in rank order; paged snapshots (`exact` false) carry no segment.
fn mark_bytes(draft: usize, banks: &[Rc<PageBank<'_>>], exact: bool) -> Result<usize> {
    if !exact { return Ok(draft); }
    banks.iter().filter_map(|bank| bank.bms.as_ref()).try_fold(draft, |bytes, bms| {
        // The host geometry's layout (HostCacheGeometry::with_bms_marks); the segments
        // follow the window unpadded, as mark_segments lists them.
        let (offset, end) = bms.plan.segment()?.extend(bytes).ok_or_else(|| anyhow::anyhow!("MiniMax BMS mark overflow"))?;
        ensure!(offset == bytes, "MiniMax BMS mark segment would need padding after {bytes} B");
        Ok(end)
    })
}

struct Inner<'a> {
    // Copy streams drain before the retained page planes or their readers retire.
    copies: PrefixCopies<'a>,
    banks: Vec<Rc<PageBank<'a>>>,
    /// The first prefill unit's residual plane, fully overwritten by embedding
    /// at begin_unit before arithmetic reads it. Not a table, length or KV byte.
    scratch: Rc<Allocation<'a>>,
    layout: FamilyLayout,
    identity: cuteafd_core::PrefixIdentity,
    draft: Option<Rc<DraftPrefix<'a>>>,
    /// BMS pages: the open page rewrites when it seals (RFC C6).
    bms: bool,
}

pub(crate) struct DraftPrefix<'a> {
    pub drafter: Rc<crate::shared::speculation::block_dspark::DsparkDrafter<'a>>,
    pub marks: crate::shared::speculation::block_dspark::WindowSnapshots<'a>,
    pub frontiers: std::cell::RefCell<Vec<usize>>,
    pub prompt_ends: std::cell::RefCell<Vec<usize>>,
    pub points: std::cell::RefCell<Vec<Vec<usize>>>,
    pub skipped_ends: std::cell::RefCell<Vec<usize>>,
    pub slots: usize,
}
impl DraftPrefix<'_> {
    pub fn frontier(&self,slot:usize) -> Result<usize> {
        self.frontiers.borrow().get(slot).copied().ok_or_else(|| anyhow::anyhow!("MiniMax draft slot outside admission"))
    }
    pub fn ingest_end(&self, slot: usize, start: usize, fallback: usize) -> Result<usize> {
        let prompt_ends = self.prompt_ends.borrow();
        let points = self.points.borrow();
        let end = prompt_ends.get(slot).copied().ok_or_else(|| anyhow::anyhow!("MiniMax draft slot outside admission"))?;
        let points = points.get(slot).ok_or_else(|| anyhow::anyhow!("MiniMax draft slot outside admission"))?;
        Ok(crate::shared::speculation::next_context_frontier(end.max(fallback), points, start))
    }
    pub fn complete(&self, slot: usize, frontier: usize) -> Result<bool> {
        let skipped = self.skipped_ends.borrow().get(slot).copied()
            .ok_or_else(|| anyhow::anyhow!("MiniMax draft slot outside admission"))?;
        Ok(self.drafter.cfg.window.is_none_or(|window| crate::shared::speculation::context_window_complete(
            window, skipped, frontier)))
    }
    pub fn bind_prompt(&self, slot: usize, end: usize) -> Result<()> {
        bind_prompt_state(&mut self.prompt_ends.borrow_mut(), &mut self.points.borrow_mut(), slot, end)
    }
    pub fn advance(&self,slot:usize,start:usize,rows:usize) -> Result<()> {
        let mut frontiers=self.frontiers.borrow_mut();
        let frontier=frontiers.get_mut(slot).ok_or_else(|| anyhow::anyhow!("MiniMax draft slot outside admission"))?;
        ensure!(*frontier == start,"MiniMax draft frontier differs from target commit");
        *frontier=start.checked_add(rows).ok_or_else(|| anyhow::anyhow!("MiniMax draft frontier overflow"))?;
        Ok(())
    }
}

fn bind_prompt_state(prompt_ends: &mut [usize], points: &mut [Vec<usize>], slot: usize, end: usize) -> Result<()> {
    let prompt = prompt_ends.get_mut(slot).ok_or_else(|| anyhow::anyhow!("MiniMax draft slot outside admission"))?;
    let points = points.get_mut(slot).ok_or_else(|| anyhow::anyhow!("MiniMax draft slot outside admission"))?;
    *prompt = end;
    // Probe scoring returns before plan_draft_context; a reused slot must not
    // inherit the previous request's intermediate frontiers.
    points.clear();
    Ok(())
}

#[derive(Clone)]
pub(crate) struct MiniMaxPrefix<'a>(Rc<Inner<'a>>);

impl<'a> MiniMaxPrefix<'a> {
    pub fn new(banks: Vec<Rc<PageBank<'a>>>, residual_scratch: Rc<Allocation<'a>>) -> Result<Self> {
        Self::with_draft(banks,residual_scratch,None)
    }
    pub fn with_draft(banks: Vec<Rc<PageBank<'a>>>, residual_scratch: Rc<Allocation<'a>>,
        draft:Option<Rc<DraftPrefix<'a>>>) -> Result<Self> {
        ensure!(matches!(banks.len(), 1 | 2), "MiniMax prefix requires one or two physical ranks");
        let first = &banks[0];
        let library = first.stream.device.library;
        let mut devices = std::collections::BTreeSet::new();
        let heads = banks.len() == 2 && banks.iter().all(|bank| bank.layout.kv_heads() == 2);
        let mut layers = std::collections::BTreeSet::new();
        let mut page_bytes = 0usize;
        for bank in &banks {
            ensure!(devices.insert(bank.stream.device.id)
                && std::ptr::eq(library, bank.stream.device.library)
                && bank.layout.kv_layout == first.layout.kv_layout
                && bank.layout.pool_pages == first.layout.pool_pages
                && bank.layout.requests == first.layout.requests && bank.rope == first.rope
                && bank.model_layers == first.model_layers,
                "MiniMax prefix rank geometry or device differs");
            if heads {
                ensure!(bank.layers == (0..first.model_layers), "MiniMax Heads prefix rank omits model layers");
                layers.extend(bank.layers.clone());
            } else {
                ensure!(bank.layout.kv_heads() == 4 && bank.layers.clone().all(|layer| layers.insert(layer)),
                    "MiniMax prefix ranks replicate whole KV or mix layouts");
            }
            let stride = bank.layout.page_planes().into_iter().map(|(_, bytes)| usize::try_from(bytes))
                .collect::<std::result::Result<Vec<_>, _>>()?.into_iter().sum::<usize>();
            page_bytes = page_bytes.checked_add(bank.layers.len().checked_mul(stride)
                .ok_or_else(|| anyhow::anyhow!("MiniMax prefix rank page extent overflow"))?)
                .ok_or_else(|| anyhow::anyhow!("MiniMax prefix page extent overflow"))?;
        }
        ensure!(layers.iter().copied().eq(0..first.model_layers),
            "MiniMax prefix rank ranges do not cover the complete model");
        ensure!(residual_scratch.buffer.bytes >= 1
            && residual_scratch.buffer.device_id == first.stream.device.id
            && std::ptr::eq(residual_scratch.device.library, library),
            "MiniMax host-tail scratch differs from rank zero");
        let bms = first.layout.kv_layout.bms().is_some();
        ensure!(banks.iter().all(|bank| bank.bms.is_some() == bms
            && bank.bms.as_ref().is_none_or(|owners| (owners.plan.marks as usize) == draft.as_ref().map_or(0, |draft| draft.slots))),
            "MiniMax BMS mark segments differ from the exact marks");
        let layout = FamilyLayout { open_page: cuteafd_core::prefix::OpenPageRows::of(bms, draft.is_some()), page_rows: PAGE_ROWS, pages: first.layout.pool_pages as usize,
            page_bytes, mark_bytes: mark_bytes(draft.as_ref().map_or(0, |draft| draft.marks.mark_bytes()), &banks, draft.is_some())?,
            draft_bytes: 0, rule: if draft.is_some() { ReuseRule::EXACT } else { ReuseRule::paged(PAGE_ROWS) },
            mark_store: MarkStore::Arena, page_owners: Default::default(), draft_page_bytes: 0 };
        let copies = PrefixCopies::new(library, banks.iter().map(|bank| bank.readers().iter()
            .map(|reader| Reader { device: reader.device.id, stream: reader.raw }).collect()).collect())?;
        for (rank, bank) in banks.iter().enumerate() {
            copies.ordered(rank, |stream| bank.reserve_tables(stream))?;
        }
        // MSA K and V planes plus each page's index keys; a heads split keeps half the KV heads
        // of every layer on each rank (and both index planes), a layers split whole layers.
        let kv_heads = if heads { banks.iter().map(|bank| bank.layout.kv_heads() as usize).sum() }
            else { first.layout.kv_heads() as usize };
        let identity = cuteafd_core::PrefixIdentity::new("minimax_msa_index_v1", first.layout.kv_layout.records(kv_heads))
            .with_draft(draft.as_ref().map(|draft| draft.drafter.draft_records()))
            .with_split(if heads { cuteafd_core::KvSplit::Heads { ranks: 2 } } else { cuteafd_core::KvSplit::layers(banks.len()) });
        Ok(Self(Rc::new(Inner { copies, banks, scratch: residual_scratch, layout, identity, draft, bms })))
    }

    /// Queue every BMS rank's open-page segment of `mark` (a capture or a restore of `slot`).
    fn copy_open_pages(&self, mark: MarkSlot, slot: usize, len: usize, capture: bool) -> Result<()> {
        for (rank, bank) in self.0.banks.iter().enumerate() {
            let Some(bms) = &bank.bms else { continue };
            // SAFETY: both views lie inside this rank's retained BMS owners, which outlive the
            // copy streams' next drain.
            unsafe { copy_open_page(&self.0.copies, bank.stream.device.library, rank, bms.plan.segment()?,
                bms.slot(slot)?, bms.mark(mark.0 as usize)?, len, capture)? };
        }
        Ok(())
    }

    pub fn snapshot_owners(&self) -> Vec<Rc<Allocation<'a>>> {
        self.0.banks.iter().flat_map(|bank| bank.owners()).chain([Rc::clone(&self.0.scratch)])
            .chain(self.0.draft.iter().map(|draft| draft.marks.backing())).collect()
    }

    pub fn mark_slots(&self) -> usize { self.0.draft.as_ref().map_or(0,|draft| draft.slots) }
    pub fn draft(&self) -> Option<&Rc<DraftPrefix<'a>>> { self.0.draft.as_ref() }

    pub fn upload_inventory(&self, inventory: &mut crate::shared::memory::receipts::Inventory<'_>) -> Result<()> {
        for (rank, bank) in self.0.banks.iter().enumerate() {
            let gpu = match inventory.location(bank.stream.device.id)?.device {
                cuteafd_loader::placement::planner::Device::Coordinator(gpu) => gpu,
                _ => anyhow::bail!("MiniMax prefix bank is not coordinator-owned"),
            };
            self.0.copies.ordered(rank, |stream| bank.prefix_upload_inventory(inventory, gpu, stream))?;
        }
        Ok(())
    }

    fn validate(&self, placement: &Placement, len: usize) -> Result<()> {
        for bank in &self.0.banks { bank.validate(placement, len)?; }
        Ok(())
    }

    fn install(&self, placement: &Placement) -> Result<()> {
        self.validate(placement, placement.len)?;
        for (rank, bank) in self.0.banks.iter().enumerate() {
            self.0.copies.ordered(rank, |stream| bank.install(placement, stream))?;
        }
        Ok(())
    }
}

impl PrefixFamily for MiniMaxPrefix<'_> {
    type Placement = Placement;

    fn layout(&self) -> FamilyLayout { self.0.layout }
    fn write_frontier(&self, len: usize) -> usize {
        if self.0.bms { cuteafd_core::bms_write_frontier(len) } else { len }
    }
    fn record_format(&self) -> cuteafd_core::PrefixIdentity { self.0.identity }
    fn pages<'p>(&self, placement: &'p Placement) -> &'p [u32] { &placement.units }
    fn commit_point(&self, placement: &Placement) -> usize { placement.len }
    fn bind(&self, placement: &mut Placement) -> Result<(), BoxError> {
        if placement.len == 0 {
            if let Some(draft)=&self.0.draft {
                draft.drafter.reset_context(placement.slot,0)?;
                draft.frontiers.borrow_mut()[placement.slot]=0;
                draft.skipped_ends.borrow_mut()[placement.slot]=0;
            }
        }
        Ok(self.install(placement)?)
    }
    fn discard(&self, placement: &mut Placement) -> Result<(), BoxError> {
        self.restore(None, placement, 0)
    }
    fn extend_pages(&self, placement: &mut Placement, pages: &[u32]) -> Result<(), BoxError> {
        let mut next = placement.clone();
        next.units.extend_from_slice(pages);
        self.install(&next)?;
        *placement = next;
        Ok(())
    }
    fn capture_meta(&self, placement: &Placement, len: usize) -> Result<(), BoxError> {
        // Reject before the cache reserves mark/pages or evicts an older entry.
        // BMS open-page rows live in the request's staging (RFC #402 C6); only an exact mark
        // (with a drafter) carries them, so without one a snapshot ends on a sealed page.
        if !self.0.layout.open_page.restores_at(len, true) {
            return Err("MiniMax BMS snapshots without a positional mark end on a sealed page".into());
        }
        if let Some(draft) = &self.0.draft {
            if !draft.complete(placement.slot, len)? {
                return Err("MiniMax incomplete draft window cannot be snapshotted".into());
            }
        }
        Ok(())
    }
    fn capture(&self, mark: MarkSlot, placement: &Placement, len: usize) -> Result<(), BoxError> {
        self.validate(placement, len)?;
        if len != placement.len { return Err("MiniMax capture is not at the committed frontier".into()); }
        if let Some(draft) = &self.0.draft {
            if draft.frontier(placement.slot)? != len { return Err("MiniMax draft snapshot frontier differs".into()); }
            if !draft.complete(placement.slot, len)? { return Err("MiniMax incomplete draft window cannot be snapshotted".into()); }
            let planes=draft.drafter.window_planes(placement.slot)?;
            // SAFETY: retained drafter owns the planes and both producer/copy streams.
            unsafe { draft.marks.capture(mark.0 as usize,&planes,0,len)?; }
            self.copy_open_pages(mark, placement.slot, len, true)?;
        }
        Ok(())
    }
    fn restore(&self, mark: Option<MarkSlot>, placement: &mut Placement, len: usize) -> Result<(), BoxError> {
        if let Some(draft) = &self.0.draft {
            match mark {
                Some(mark) => {
                    let planes=draft.drafter.window_planes(placement.slot)?;
                    // SAFETY: initialized mark and retained canonical planes survive the copies.
                    let (origin,end)=unsafe { draft.marks.restore(mark.0 as usize,&planes,len)? };
                    if origin != 0 { return Err("MiniMax draft snapshot has a cold reconstructed origin".into()); }
                    self.copy_open_pages(mark, placement.slot, len, false)?;
                    draft.frontiers.borrow_mut()[placement.slot]=end;
                    draft.skipped_ends.borrow_mut()[placement.slot]=0;
                }
                None => {
                    if len != 0 { return Err("MiniMax speculative prefix restore requires an exact window mark".into()); }
                    draft.frontiers.borrow_mut()[placement.slot]=0;
                    draft.skipped_ends.borrow_mut()[placement.slot]=0;
                    draft.drafter.reset_context(placement.slot,0)?;
                }
            }
        } else if mark.is_some() { return Err("MiniMax paged snapshots have no positional mark".into()); }
        if !self.0.layout.open_page.restores_at(len, mark.is_some()) {
            return Err("MiniMax BMS restore inside an open page without its staged rows".into());
        }
        self.validate(placement, len)?;
        let next = Placement { len, ..placement.clone() };
        self.install(&next)?;
        placement.len = len;
        Ok(())
    }
    fn copy_rows(&self, copy: TailCopy) -> Result<(), BoxError> {
        if !(copy.rows > 0 && copy.rows <= PAGE_ROWS && copy.owner.is_none() && copy.from != copy.to) {
            return Err("MiniMax invalid uniform-pool tail copy".into());
        }
        let mut copies = Vec::new();
        for (rank, bank) in self.0.banks.iter().enumerate() {
            for layer in bank.layers.clone() {
                for (plane, _) in bank.layout.page_planes() {
                    // Copy the entire physical page, including its tail and
                    // page-scoped FP8 or row-local integer metadata.
                    copies.push((rank, bank.page(layer, plane, copy.to)?,
                        bank.page(layer, plane, copy.from)?));
                }
            }
        }
        // SAFETY: distinct pool page IDs give disjoint destinations. The banks
        // are retained and copy streams fence every registered reader.
        unsafe { self.0.copies.copy_d2d(&copies)?; }
        Ok(())
    }
    fn drain(&self) -> Result<(), BoxError> {
        self.0.copies.drain()?;
        if let Some(draft)=&self.0.draft { draft.marks.drain()?; }
        Ok(())
    }
    fn page_segments(&self, page: u32) -> Vec<DeviceRange> {
        if page as usize >= self.0.layout.pages { return Vec::new(); }
        self.0.banks.iter().flat_map(|bank| bank.layers.clone().flat_map(move |layer|
            bank.layout.page_planes().into_iter().map(move |(plane, _)|
                range(bank.page(layer, plane, page).expect("validated MiniMax page"))))).collect()
    }
    fn mark_segments(&self, mark: MarkSlot) -> Vec<DeviceRange> {
        self.0.draft.as_ref().map(|draft| std::iter::once(range(draft.marks.mark(mark.0 as usize)
            .expect("admitted MiniMax draft mark"))).chain(self.0.banks.iter().filter_map(|bank| bank.bms.as_ref())
            .map(|bms| range(bms.mark(mark.0 as usize).expect("admitted MiniMax BMS mark segment")))).collect())
            .unwrap_or_default()
    }
    fn host_tail(&self) -> Vec<DeviceRange> {
        vec![range(view(self.0.scratch.buffer, 0, 1).expect("validated MiniMax scratch"))]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Without a drafter a MiniMax BMS snapshot has no positional mark for the open page's
    /// staged rows: a 65-token snapshot restored exactly at 65 would seal page 1 from stale
    /// staging. It refuses before the cache reserves anything, and restores refuse an open
    /// page; page boundaries, exact marks and K1 records snapshot anywhere.
    #[test]
    fn bms_snapshots_without_marks_end_on_sealed_pages() {
        use cuteafd_core::prefix::OpenPageRows;
        for len in [1, 63, 65, 127, 200] {
            assert!(!OpenPageRows::of(true, false).restores_at(len, true), "{len}");
            assert!(OpenPageRows::of(true, true).restores_at(len, true), "{len}: exact marks carry the open page");
            assert!(!OpenPageRows::of(true, true).restores_at(len, false), "{len}: only a restored mark carries it");
            assert!(OpenPageRows::of(false, false).restores_at(len, false), "{len}: K1 records");
        }
        for len in [0, 64, 128, 4096] { assert!(OpenPageRows::of(true, false).restores_at(len, false), "{len}"); }
        let source = include_str!("prefix.rs").split("\n#[cfg(test)]\nmod tests").next().unwrap();
        // The layout declares the drafter's exact marks as carrying the open page.
        assert!(source.contains("open_page: cuteafd_core::prefix::OpenPageRows::of(bms, draft.is_some())"));
        let meta = source.split_once("fn capture_meta(").unwrap().1.split_once("\n    }\n").unwrap().0;
        assert!(meta.contains("self.0.layout.open_page.restores_at(len, true)"));
        let restore = source.split_once("    fn restore(&self").unwrap().1.split_once("\n    }\n").unwrap().0;
        let check = restore.find("self.0.layout.open_page.restores_at(len, mark.is_some())").unwrap();
        assert!(check < restore.find("self.install(&next)").unwrap(), "refused before the install");
    }

    #[test]
    fn scored_request_reusing_slot_discards_previous_intermediate_points() -> Result<()> {
        let mut ends = vec![0; 4];
        let mut points = vec![Vec::new(); 4];
        bind_prompt_state(&mut ends, &mut points, 3, 16384)?;
        points[3] = vec![8192, 12288];
        bind_prompt_state(&mut ends, &mut points, 3, 8192)?;
        assert!(points[3].is_empty());
        let (mut full, mut candidate) = (vec![0usize; 4096], vec![0usize; 4096]);
        for start in (0..ends[3]).step_by(128) {
            let end = crate::shared::speculation::next_context_frontier(ends[3], &points[3], start);
            let keep = crate::shared::speculation::retain_context_chunk(Some(4096), start..start + 128, end);
            for position in start..start + 128 {
                full[position % 4096] = position + 1;
                if keep { candidate[position % 4096] = position + 1; }
            }
        }
        assert_eq!(full, candidate, "scored request ingests its entire live window");
        assert!(bind_prompt_state(&mut ends, &mut points, 4, 8192).is_err());
        Ok(())
    }

    use crate::shared::{memory::device::{Device, Stream}, prefix::CudaCopyEngine};
    use cuteafd_core::memory_layout::Tag;
    use cuteafd_engine::prefix::{After, PrefixCache, PrefixConfig, SnapshotKind};
    use cuteafd_ffi::{native_library_lifetime_fixture::Fixture, NativeLibrary};
    use cuteafd_loader::{families::minimax_m3::{MiniMaxM3Config, execution::{MsaCache, MsaRope}},
        placement::families::minimax_m3::RequestCapacity};
    use cuteafd_hostcache::copy::{CopyEngine, Stream as CopyStream};

    fn cfg() -> MiniMaxM3Config {
        let mut cfg = MiniMaxM3Config::from_hf(&serde_json::from_str(include_str!(
            "../../../../cuteafd-loader/src/families/minimax_m3/fixtures/config.json")).unwrap()).unwrap();
        cfg.layers = 2;
        cfg
    }
    fn family(library: &NativeLibrary, pages: u32) -> Result<MiniMaxPrefix<'_>> {
        let cfg = cfg();
        let mut banks = Vec::new();
        for rank in 0..2 {
            let stream = Rc::new(Stream::new(Device { library, id: rank })?);
            banks.push(Rc::new(PageBank::new(vec![stream], &cfg, RequestCapacity::new(4, 16)?,
                MsaCache::new(1, pages, 4, 256)?, MsaRope::new(&cfg, 256)?,
                rank as usize..rank as usize + 1)?));
        }
        let scratch = Rc::new(Allocation::new(banks[0].stream.device, 256, Tag::workspace("minimax/unit"))?);
        MiniMaxPrefix::new(banks, scratch)
    }
    fn heads_family(library: &NativeLibrary, pages: u32) -> Result<MiniMaxPrefix<'_>> {
        use cuteafd_loader::families::minimax_m3::execution::HeadsLayout;
        let cfg = MiniMaxM3Config::from_hf(&serde_json::from_str(include_str!(
            "../../../../cuteafd-loader/src/families/minimax_m3/fixtures/config.json"))?)?;
        let mut banks = Vec::new();
        for rank in 0..2 {
            let stream = Rc::new(Stream::new(Device { library, id: rank })?);
            let layout = MsaCache::for_heads(&HeadsLayout::new(&cfg, rank as u8, 16)?, pages, 4, 256)?;
            banks.push(Rc::new(PageBank::new(vec![stream], &cfg, RequestCapacity::new(4, 16)?,
                layout, MsaRope::new(&cfg, 256)?, 0..cfg.layers)?));
        }
        let scratch = Rc::new(Allocation::new(banks[0].stream.device, 256, Tag::workspace("minimax/unit"))?);
        MiniMaxPrefix::new(banks, scratch)
    }
    fn build(units: Vec<u32>, slot: usize) -> Placement { Placement { media_spans: Vec::new(), units, slot, len: 0 } }
    fn read_page(family: &MiniMaxPrefix<'_>, page: u32) -> Result<Vec<Vec<u8>>> {
        family.0.copies.drain()?;
        let mut out = Vec::new();
        for bank in &family.0.banks {
            for layer in bank.layers.clone() {
                for (plane, _) in PAGE_PLANES {
                    let buffer = bank.page(layer, plane, page)?;
                    let mut bytes = vec![0; buffer.bytes];
                    bank.stream.copy_d2h(&mut bytes, buffer)?;
                    out.push(bytes);
                }
            }
        }
        Ok(out)
    }
    fn write_page(family: &MiniMaxPrefix<'_>, page: u32, salt: usize) -> Result<()> {
        family.0.copies.drain()?;
        for (rank, bank) in family.0.banks.iter().enumerate() {
            for layer in bank.layers.clone() {
                for (plane, stride) in bank.layout.page_planes() {
                    let bytes = (0..stride as usize).map(|i| ((i * 31 + salt * 13 + layer * 7 + rank * 17) % 251) as u8).collect::<Vec<_>>();
                    bank.stream.device.run(|| bank.stream.device.library.copy_h2d(
                        bank.page(layer, plane, page)?, &bytes))?;
                }
            }
        }
        Ok(())
    }
    fn check_binding(family: &MiniMaxPrefix<'_>, placement: &Placement) -> Result<()> {
        family.0.copies.drain()?;
        for bank in &family.0.banks {
            let width = bank.layout.table_width as usize;
            let table = view(bank.plane("page_table")?, placement.slot * width * 4, width * 4)?;
            let length = view(bank.plane("lengths")?, placement.slot * 4, 4)?;
            let mut bytes = vec![0; table.bytes];
            let mut frontier = [0; 4];
            bank.stream.copy_d2h(&mut bytes, table)?;
            bank.stream.copy_d2h(&mut frontier, length)?;
            let ids = bytes.chunks_exact(4).map(|entry| i32::from_le_bytes(entry.try_into().unwrap()))
                .collect::<Vec<_>>();
            assert_eq!(&ids[..placement.units.len()], placement.units.iter().map(|&id| id as i32)
                .collect::<Vec<_>>());
            assert!(ids[placement.units.len()..].iter().all(|&id| id == 0));
            assert_eq!(i32::from_le_bytes(frontier), placement.len as i32);
        }
        Ok(())
    }
    fn cache(family: &MiniMaxPrefix<'_>) -> Result<PrefixCache<CudaCopyEngine<'static>>> {
        Ok(PrefixCache::new(family.layout(), PrefixConfig {
            entries: 8, mark_slots: 0, keep_logits: true, min_tokens: 1 }, None)?)
    }

    #[test]
    fn heads_snapshots_include_native_half_kv_and_both_independent_index_copies() -> Result<()> {
        use cuteafd_loader::families::minimax_m3::execution::HeadsLayout;
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        let cfg = MiniMaxM3Config::from_hf(&serde_json::from_str(include_str!(
            "../../../../cuteafd-loader/src/families/minimax_m3/fixtures/config.json"))?)?;
        let mut banks = Vec::new();
        for rank in 0..2 {
            let stream = Rc::new(Stream::new(Device { library: &library, id: rank })?);
            let layout = MsaCache::for_heads(&HeadsLayout::new(&cfg, rank as u8, 16)?, 4, 4, 256)?;
            banks.push(Rc::new(PageBank::new(vec![stream], &cfg, RequestCapacity::new(4, 16)?,
                layout, MsaRope::new(&cfg, 256)?, 0..cfg.layers)?));
        }
        let scratch = Rc::new(Allocation::new(banks[0].stream.device, 256, Tag::workspace("minimax/unit"))?);
        let family = MiniMaxPrefix::new(banks, scratch)?;
        assert_eq!(family.layout().page_bytes, cfg.layers * 2 * (17408 + 17408 + 8448));
        use cuteafd_core::{GqaPagePlaneKvLayout, KvRecords, KvSplit};
        let heads = family.record_format();
        assert_eq!((heads.kv, heads.split, heads.draft), (KvRecords::gqa_page_planes(GqaPagePlaneKvLayout::Fp8, 4, 128),
            KvSplit::Heads { ranks: 2 }, None));
        assert_eq!(heads.to_string(), "minimax_msa_index_v1/kv=gqa_page_planes-fp8-v1[4x128]/draft=cold/tp=heads2");
        let layers = self::family(&library, 4)?;
        assert_eq!(layers.record_format().split, KvSplit::Layers { ranks: 2 });
        assert_eq!(layers.record_format().kv, heads.kv);
        assert_ne!(heads, layers.record_format(), "host snapshots cannot cross layout namespaces");
        for (rank, bank) in family.0.banks.iter().enumerate() {
            for (plane, bytes) in bank.layout.page_planes() {
                assert_eq!(bank.page(0, plane, 0)?.bytes, bytes as usize);
                let buffer = bank.page(0, plane, 0)?;
                bank.stream.device.run(|| library.copy_h2d(buffer, &vec![0x31 + rank as u8; buffer.bytes]))?;
            }
        }
        let expected = read_page(&family, 0)?;
        let segments = family.page_segments(0);
        assert_eq!(segments.len(), cfg.layers * 2 * 3);
        assert_eq!(segments.iter().map(|segment| segment.bytes).sum::<usize>(), family.layout().page_bytes);
        family.copy_rows(TailCopy { from: 0, to: 1, rows: 1, owner: None })
            .map_err(|error| anyhow::anyhow!(error.to_string()))?;
        family.drain().map_err(|error| anyhow::anyhow!(error.to_string()))?;
        assert_eq!(read_page(&family, 1)?, expected, "partial tail copies every native backing byte");
        assert_ne!(expected[2], expected[cfg.layers * 3 + 2], "both index copies retain independent bytes");
        let mut cache = cache(&family)?;
        let tokens = (0..65).collect::<Vec<u32>>();
        let mut placement = cache.admit(&family, &tokens, 128, false, |pages| build(pages, 0))?.placement;
        for (index, &page) in placement.units.iter().enumerate() { write_page(&family, page, index + 51)?; }
        let cold = placement.units.iter().map(|&page| read_page(&family, page)).collect::<Result<Vec<_>>>()?;
        placement.len = tokens.len();
        assert!(cache.capture(&family, SnapshotKind::Prompt, &tokens, &placement,
            After::from_logits(&[0.0, 1.0], true))?);
        cache.release(&family, &placement.units)?;
        let restored = cache.admit(&family, &tokens, 128, false, |pages| build(pages, 1))?;
        assert_eq!(restored.resume, tokens.len());
        let observed = restored.placement.units.iter().map(|&page| read_page(&family, page)).collect::<Result<Vec<_>>>()?;
        assert_eq!(observed, cold, "Heads prompt snapshot must restore every cold Heads state byte");
        check_binding(&family, &restored.placement)?;
        cache.release(&family, &restored.placement.units)?;
        Ok(())
    }

    #[test]
    fn request_bindings_reuse_reserved_staging_and_reject_invalid_page_lists() -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        let family = family(&library, 12)?;
        for (rank, bank) in family.0.banks.iter().enumerate() {
            family.0.copies.ordered(rank, |stream| {
                let width = bank.layout.table_width as usize;
                for slot in 0..bank.layout.requests as usize {
                    for destination in [view(bank.plane("page_table")?, slot * width * 4, width * 4)?,
                        view(bank.plane("lengths")?, slot * 4, 4)?] {
                        let staging = library.ordered_h2d_staging_buffer(destination, stream)?.unwrap();
                        assert_eq!(staging.bytes, destination.bytes);
                        for len in [0, 1, 64, 65, 128] {
                            bank.install(&Placement { media_spans: Vec::new(), units: vec![0, 1], slot, len }, stream)?;
                        }
                        assert_eq!(library.ordered_h2d_staging_buffer(destination, stream)?.unwrap().ptr,
                            staging.ptr);
                    }
                }
                Ok(())
            })?;
        }
        for placement in [Placement { media_spans: Vec::new(), units: vec![0, 0], slot: 0, len: 65 },
            Placement { media_spans: Vec::new(), units: vec![12], slot: 0, len: 1 },
            Placement { media_spans: Vec::new(), units: vec![0], slot: 4, len: 1 },
            Placement { media_spans: Vec::new(), units: vec![0], slot: 0, len: 65 },
            Placement { media_spans: Vec::new(), units: vec![], slot: 0, len: 0 }] {
            assert!(family.install(&placement).is_err());
        }
        family.0.copies.drain()?;
        Ok(())
    }

    #[test]
    fn host_promotion_restores_both_ranks_and_only_clobbers_rewritten_scratch() -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        let family = family(&library, 12)?;
        let engine = CudaCopyEngine::registered_owned(&library, family.snapshot_owners())?;
        let host = cuteafd_hostcache::config::Config { bytes: 4 << 20, chunk_bytes: 1 << 20,
            min_tokens: 1, ..Default::default() };
        let mut cache = PrefixCache::new(family.layout(), PrefixConfig {
            entries: 8, mark_slots: 0, keep_logits: true, min_tokens: 1 }, Some((host, engine)))?;
        let tokens: Vec<u32> = (0..65).collect();
        let mut p = cache.admit(&family, &tokens, 128, false, |pages| build(pages, 0))?.placement;
        for (i, &page) in p.units.iter().enumerate() { write_page(&family, page, i + 41)?; }
        let expected = p.units.iter().map(|&page| read_page(&family, page)).collect::<Result<Vec<_>>>()?;
        p.len = tokens.len();
        let scratch = &family.0.scratch;
        scratch.device.run(|| library.copy_h2d(scratch.buffer, &vec![0x5a; scratch.buffer.bytes]))?;
        assert!(cache.capture(&family, SnapshotKind::Prompt, &tokens, &p,
            After::from_logits(&[0.0, 1.0], true))?);
        cache.host_engine_mut().unwrap().synchronize(CopyStream::Store)?;
        cache.tick();
        cache.release(&family, &p.units)?;
        cache.clear(&family)?;
        scratch.device.run(|| library.copy_h2d(scratch.buffer, &vec![0xb3; scratch.buffer.bytes]))?;
        let hit = cache.admit(&family, &tokens, 128, false, |pages| build(pages, 1))?;
        assert_eq!(hit.resume, tokens.len());
        assert!(hit.source.as_ref().unwrap().host);
        check_binding(&family, &hit.placement)?;
        for (&page, bytes) in hit.placement.units.iter().zip(expected) {
            assert_eq!(read_page(&family, page)?, bytes);
        }
        let mut bytes = vec![0; scratch.buffer.bytes];
        scratch.device.run(|| library.copy_d2h_quiescent(&mut bytes, scratch.buffer))?;
        assert_eq!(bytes[0], 0x5a);
        assert!(bytes[1..].iter().all(|&byte| byte == 0xb3));
        // begin_unit's full residual copy replaces host_tail's byte before the
        // first layer sees it; no permanent model state aliases this scratch.
        scratch.device.run(|| library.copy_h2d(scratch.buffer, &vec![0x61; scratch.buffer.bytes]))?;
        scratch.device.run(|| library.copy_d2h_quiescent(&mut bytes, scratch.buffer))?;
        assert!(bytes.iter().all(|&byte| byte == 0x61));
        cache.release(&family, &hit.placement.units)?;
        cache.clear(&family)?;
        Ok(())
    }

    #[test]
    fn prompt_and_turn_restore_partial_pages_byte_identically_on_both_ranks() -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        fixture.strict_device_free(&library, true)?;
        fixture.configure_memory(&library, 0, 32 << 20)?;
        fixture.configure_memory(&library, 1, 32 << 20)?;
        let family = family(&library, 20)?;
        prompt_and_turn_restore(&family)?;
        drop(family);
        assert_eq!(fixture.device_free_mismatch(&library)?, (0, -1, -1));
        for id in [0, 1] {
            assert_eq!(Device { library: &library, id }.run(|| library.cuda_physical_memory_info())?.0, 32 << 20);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires two RTX GPUs and the sealed native library through golden-run"]
    fn native_heads_prompt_and_turn_snapshot_bytes_are_exact() -> Result<()> {
        // SAFETY: all CUDA banks, streams and snapshots retire before the library.
        let library = unsafe { NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
        let family = heads_family(&library, 20)?;
        assert_eq!(family.record_format().split, cuteafd_core::KvSplit::Heads { ranks: 2 });
        assert!(family.0.banks.iter().all(|bank| bank.model_layers == 60 && bank.layers == (0..60)
            && bank.layout.kv_heads() == 2));
        prompt_and_turn_restore(&family)?;
        eprintln!("MiniMax native Heads prompt65/turn129 snapshot bytes exact across all60 layers, both index copies, sibling isolation and partial128");
        Ok(())
    }

    fn prompt_and_turn_restore(family: &MiniMaxPrefix<'_>) -> Result<()> {
        let mut cache = cache(family)?;
        let prompt: Vec<u32> = (0..65).collect();
        let turn: Vec<u32> = (0..129).collect();
        let mut original = cache.admit(family, &prompt, 192, false, |pages| build(pages, 0))?.placement;
        for (i, &page) in original.units.iter().enumerate() { write_page(family, page, i)?; }
        original.len = 65;
        let first = read_page(family, original.units[0])?;
        let prompt_tail = read_page(family, original.units[1])?;
        assert!(cache.capture(family, SnapshotKind::Prompt, &prompt, &original,
            After::from_logits(&[0.0, 1.0], true))?);
        // A turn changes every byte of the live tail, including head 3 and the
        // separate index scales, after the prompt snapshot privately copied it.
        write_page(family, original.units[1], 91)?;
        original.len = 129;
        let turn_middle = read_page(family, original.units[1])?;
        let turn_tail = read_page(family, original.units[2])?;
        assert!(cache.capture(family, SnapshotKind::Turn, &turn, &original,
            After::from_logits(&[2.0, 1.0], true))?);
        write_page(family, original.units[2], 93)?;
        cache.release(family, &original.units)?;

        let hit = cache.admit(family, &prompt, 192, false, |pages| build(pages, 1))?;
        assert_eq!(hit.resume, 65);
        assert_eq!(hit.source.as_ref().unwrap().kind, SnapshotKind::Prompt);
        assert!(hit.source.as_ref().unwrap().plan.exact());
        check_binding(family, &hit.placement)?;
        assert_eq!(read_page(family, hit.placement.units[0])?, first);
        assert_eq!(read_page(family, hit.placement.units[1])?, prompt_tail);
        let sibling = cache.admit(family, &prompt, 192, false, |pages| build(pages, 2))?;
        assert_ne!(hit.placement.units[1], sibling.placement.units[1]);
        write_page(family, hit.placement.units[1], 121)?;
        assert_eq!(read_page(family, sibling.placement.units[1])?, prompt_tail);
        cache.release(family, &hit.placement.units)?;
        cache.release(family, &sibling.placement.units)?;

        let hit = cache.admit(family, &turn, 192, false, |pages| build(pages, 1))?;
        assert_eq!(hit.resume, 129);
        assert_eq!(hit.source.as_ref().unwrap().kind, SnapshotKind::Turn);
        check_binding(family, &hit.placement)?;
        assert_eq!(read_page(family, hit.placement.units[1])?, turn_middle);
        assert_eq!(read_page(family, hit.placement.units[2])?, turn_tail);
        cache.release(family, &hit.placement.units)?;
        let mut branch = turn.clone(); branch[128] = 9999;
        let partial = cache.admit(family, &branch, 192, false, |pages| build(pages, 3))?;
        assert_eq!(partial.resume, 128);
        assert_eq!(read_page(family, partial.placement.units[1])?, turn_middle);
        cache.release(family, &partial.placement.units)?;
        cache.clear(family)?;
        assert_eq!(cache.pool().used(), 0);
        Ok(())
    }

    /// #2342: a restore that fails after the engine bound the placement falls back
    /// to a cold admission whose pages match a plain cold prefill row for row.
    #[test]
    fn failed_restore_fallback_matches_a_plain_cold_prefill() -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        let family = family(&library, 12)?;
        let mut cache = cache(&family)?;
        let tokens = (0..65).collect::<Vec<u32>>();
        let mut source = cache.admit(&family, &tokens, 128, false, |pages| build(pages, 0))?.placement;
        for (index, &page) in source.units.iter().enumerate() { fill_page(&family, page, index)?; }
        source.len = tokens.len();
        assert!(cache.capture(&family, SnapshotKind::Prompt, &tokens, &source,
            After::from_logits(&[0.0, 1.0], true))?);
        cache.release(&family, &source.units)?;

        // The restore attempt binds slot 1 one unit short, so the family's restore
        // rejects the frontier after the engine already installed the placement.
        let builds = std::cell::Cell::new(0);
        let mut fallback = cache.admit(&family, &tokens, 128, false, |mut units| {
            if builds.replace(builds.get() + 1) == 0 { units.truncate(1); }
            build(units, 1)
        })?;
        assert_eq!((fallback.resume, cache.stats().restore_failures, builds.get()), (0, 1, 2));
        assert_eq!(fallback.placement.len, 0);
        let mut cold = cache.admit_cold(&family, tokens.len(), 128, |pages| build(pages, 2))?;
        prefill(&family, &mut fallback.placement, &tokens)?;
        prefill(&family, &mut cold.placement, &tokens)?;
        for index in 0..tokens.len().div_ceil(64) {
            assert_eq!(read_page(&family, fallback.placement.units[index])?,
                read_page(&family, cold.placement.units[index])?,
                "page {index} differs from a plain cold prefill");
        }
        cache.release(&family, &fallback.placement.units)?;
        cache.release(&family, &cold.placement.units)?;
        Ok(())
    }

    /// Writes the pages a prefill would reach from `placement.len` onward; pages
    /// the fallback would resume past stay untouched and differ from a cold arm.
    fn prefill(family: &MiniMaxPrefix<'_>, placement: &mut Placement, tokens: &[u32]) -> Result<()> {
        for (index, &page) in placement.units.iter().enumerate() {
            if index * PAGE_ROWS >= tokens.len() || (index + 1) * PAGE_ROWS <= placement.len {
                continue;
            }
            if index * PAGE_ROWS < placement.len { continue; }
            fill_page(family, page, index)?;
        }
        placement.len = tokens.len();
        Ok(())
    }

    /// The page bytes a prefill of the page at logical `index` writes, keyed by
    /// logical position so two placements with different physical pages compare.
    fn fill_page(family: &MiniMaxPrefix<'_>, page: u32, index: usize) -> Result<()> {
        family.0.copies.drain()?;
        for (rank, bank) in family.0.banks.iter().enumerate() {
            for layer in bank.layers.clone() {
                for (plane, stride) in bank.layout.page_planes() {
                    let bytes = (0..stride as usize).map(|i|
                        ((i * 31 + index * 101 + layer * 7 + rank * 17) % 251) as u8).collect::<Vec<_>>();
                    bank.stream.device.run(|| bank.stream.device.library.copy_h2d(
                        bank.page(layer, plane, page)?, &bytes))?;
                }
            }
        }
        Ok(())
    }
}
