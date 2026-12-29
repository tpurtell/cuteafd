//! Exact KDA frontiers and placement-owned MLA pages for the shared prefix cache.
use super::{mla::{CacheBank, PREFIX_REUSE}, state::KdaBank};
use crate::shared::{memory::device::Allocation, prefix::{cuda_copy::range, PrefixCopies, Reader}};
use anyhow::{ensure, Context, Result};
use cuteafd_engine::prefix::{BoxError, FamilyLayout, MarkSlot, MarkStore, PrefixFamily, TailCopy};
use cuteafd_ffi::{CuteafdDeviceBuffer, MLA_PAGE_ROWS};
use cuteafd_hostcache::copy::DeviceRange;
use cuteafd_loader_kimi_k3::{families::kimi_k3::config::KimiAttention, families::kimi_k3::config::KimiK3Config};
use std::{cell::RefCell, rc::Rc};

pub(super) fn diagnostic_pool(layout: FamilyLayout) -> cuteafd_engine::prefix::RefPagePool {
    use cuteafd_engine::prefix::{PageOwners, RefPagePool};
    match layout.page_owners {
        PageOwners::Uniform => RefPagePool::with_reserved(layout.pages, layout.page_rows, layout.mark_store.reserved()),
        PageOwners::Parity => RefPagePool::parity(layout.pages, layout.page_rows, 0),
    }
}

#[derive(Clone)]
pub struct Placement {
    pub media_spans: Vec<cuteafd_core::MediaSpan>,
    pub units: Vec<u32>,
    pub slot: usize,
    pub len: usize,
    pub state_len: usize,
}

impl crate::shared::qwen::scheduler::Placement for Placement {
    fn len(&self) -> usize { self.len }
    fn set_len(&mut self, len: usize) { self.len = len; }
    fn units(&self) -> &[u32] { &self.units }
    fn slot(&self) -> i32 { self.slot as i32 }
    fn spans(&self) -> &[cuteafd_core::MediaSpan] { &self.media_spans }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SnapshotMeta {
    pub draft: Option<(usize, usize)>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Frontier { units: Vec<u32>, len: usize }

struct Inner<'a> {
    kda: Vec<Rc<KdaBank<'a>>>,
    mla: Vec<Rc<CacheBank<'a>>>,
    cfg: KimiK3Config,
    context: usize,
    layout: FamilyLayout,
    /// How ranks split the snapshot: KDA state is always head-split; MLA pages are parity-split,
    /// replicated beside head-split KDA, or owned by whole layers.
    split: cuteafd_core::KvSplit,
    /// Per rank: the prefix copy stream, fenced against that rank's lane streams.
    copies: PrefixCopies<'a>,
    live: RefCell<Vec<Option<Frontier>>>,
    draft: Option<Rc<super::draft::NativeDraft<'a>>>,
}

impl Drop for Inner<'_> {
    fn drop(&mut self) {
        // The copy streams drain in `PrefixCopies`' own drop; the readers before the banks go.
        for bank in &self.kda {
            for stream in bank.readers() { stream.drain_or_abort("Kimi prefix reader teardown"); }
        }
    }
}

#[derive(Clone)]
pub struct KimiPrefix<'a>(Rc<Inner<'a>>);

impl<'a> KimiPrefix<'a> {
    pub fn new(cfg: &KimiK3Config, context: usize,
        kda: [Rc<KdaBank<'a>>; 2], mla: [Rc<CacheBank<'a>>; 2]) -> Result<Self> {
        Self::from_ranks(cfg, context, kda.into(), mla.into())
    }

    pub fn from_ranks(cfg: &KimiK3Config, context: usize,
        kda: Vec<Rc<KdaBank<'a>>>, mla: Vec<Rc<CacheBank<'a>>>) -> Result<Self> {
        ensure!(matches!(kda.len(), 1 | 2) && mla.len() == kda.len(), "Kimi prefix physical rank count");
        ensure!((1..=1_048_576).contains(&context) && kda.iter().all(|bank|
            bank.slots() == kda[0].slots() && bank.marks() == kda[0].marks()
                && bank.heads() == cfg.kda_heads / kda.len())
            && mla.iter().all(|bank| bank.pages() == mla[0].pages() && bank.format() == mla[0].format()),
            "Kimi prefix bank/context extents differ");
        let mut devices = std::collections::BTreeSet::new();
        ensure!(kda.iter().all(|bank| devices.insert(bank.stream.device.id)
            && std::ptr::eq(bank.stream.device.library, kda[0].stream.device.library)),
            "Kimi prefix requires distinct physical native owners");
        let mut resident = vec![0; kda.len()];
        for rank in 0..kda.len() {
            ensure!(kda[rank].stream.device.id == mla[rank].stream.device.id
                && std::ptr::eq(kda[rank].stream.device.library, mla[rank].stream.device.library),
                "Kimi prefix KDA/MLA device owners differ");
            for (lane, reader) in kda[rank].readers().iter().enumerate() { mla[rank].check_reader(lane, reader)?; }
            for (layer, kind) in cfg.attention.iter().enumerate() {
                if *kind == KimiAttention::Kda { kda[rank].slot(layer, 0)?; }
                else if mla[rank].layer(layer).is_ok() { resident[rank] += 1; }
            }
        }
        let parity = mla[0].parity();
        let ranks = kda.len();
        let split = if ranks == 1 { cuteafd_core::KvSplit::Whole } else if parity { cuteafd_core::KvSplit::Tokens { ranks } }
            else if resident.iter().all(|&layers| layers == cfg.mla_layers()) { cuteafd_core::KvSplit::Heads { ranks } }
            else { cuteafd_core::KvSplit::Layers { ranks } };
        ensure!(mla.iter().all(|bank| bank.parity() == parity), "Kimi prefix page ownership differs between ranks");
        let geometry = cuteafd_loader_kimi_k3::families::kimi_k3::kda::cache_geometry_for_ranks(
            cfg, &resident, mla[0].format(), parity)?;
        let page_bytes: usize = geometry.ranks.iter().map(|rank| rank.persistent_unit_bytes as usize).sum();
        let mark_bytes = geometry.ranks.iter().map(|rank| rank.retained_mark_bytes as usize).sum();
        for (rank, bank) in mla.iter().enumerate() {
            ensure!(!parity || bank.owns_page(rank as u32), "Kimi prefix parity rank mismatch");
            let mut bytes = kda[rank].mark_bytes();
            if let Some(open) = &bank.open {
                ensure!(open.layout.slots == kda[rank].slots() && open.count == kda[rank].marks(),
                    "Kimi prefix staging and KDA capacities differ");
                let (offset, total) = open.layout.mark_segment().extend(bytes).context("Kimi prefix mark overflow")?;
                ensure!(offset == bytes, "Kimi prefix KDA mark requires uncharged padding");
                bytes = total;
            }
            ensure!(bytes == geometry.ranks[rank].retained_mark_bytes as usize,
                "Kimi prefix rank {rank} mark geometry differs");
        }
        ensure!(page_bytes > 0, "Kimi prefix has no resident MLA pages");
        let copies = PrefixCopies::new(kda[0].stream.device.library, kda.iter().map(|bank| bank.readers().iter()
            .map(|reader| Reader { device: reader.device.id, stream: reader.raw }).collect()).collect())?;
        if parity { PrefixCopies::pair([(&copies, 0, &[]), (&copies, 1, &[])])?; }
        let layout = FamilyLayout { open_page: cuteafd_core::prefix::OpenPageRows::of(mla[0].format().is_bms(), kda[0].marks() > 0),
            page_rows: MLA_PAGE_ROWS, pages: mla[0].pages(), page_bytes,
            mark_bytes, draft_bytes: 0,
            rule: PREFIX_REUSE, mark_store: MarkStore::Arena,
            page_owners: if parity { cuteafd_engine::prefix::PageOwners::Parity } else { Default::default() }, draft_page_bytes: 0 };
        copies.check_layout(&layout)?;
        let live = RefCell::new(vec![None; kda[0].slots()]);
        Ok(Self(Rc::new(Inner { kda, mla, cfg: cfg.clone(), context, layout, split, copies, live, draft: None })))
    }

    pub fn with_draft(mut self, draft: Option<Rc<super::draft::NativeDraft<'a>>>) -> Result<Self> {
        let inner = Rc::get_mut(&mut self.0).context("Kimi prefix drafter must bind before publication")?;
        if let Some(draft) = &draft {
            // Draft marks inventory their own physical records independently
            // of the target cache dtype.
            let bytes = draft.mark_bytes();
            inner.layout.mark_bytes = inner.layout.mark_bytes.checked_add(bytes).context("Kimi complete mark overflow")?;
        }
        inner.draft = draft;
        Ok(self)
    }
    pub fn snapshot_retained(&self) -> Vec<Rc<dyn crate::shared::prefix::cuda_copy::SnapshotOwner + 'a>> {
        self.0.draft.iter().cloned().map(|draft| draft as Rc<dyn crate::shared::prefix::cuda_copy::SnapshotOwner + 'a>).collect()
    }

    pub fn slots(&self) -> usize { self.0.kda[0].marks() }

    pub fn snapshot_owners(&self) -> Vec<Rc<Allocation<'a>>> {
        self.0.mla.iter().flat_map(|bank| bank.owners())
            .chain(self.0.mla.iter().filter_map(|bank| bank.open.as_ref()?.marks.clone()))
            .chain(self.0.kda.iter().filter_map(|bank| bank.mark_owner()))
            .chain(self.0.draft.iter().flat_map(|draft| draft.mark_owners())).collect()
    }

    fn validate(&self, placement: &Placement, len: usize) -> Result<()> {
        ensure!(placement.slot < self.0.kda[0].slots() && len <= self.0.context
            && len.div_ceil(MLA_PAGE_ROWS) <= placement.units.len(), "Kimi prefix slot/context/pages");
        let mut unique = std::collections::BTreeSet::new();
        ensure!(placement.units.iter().enumerate().all(|(index, &page)| (page as usize) < self.0.layout.pages
            && unique.insert(page) && (!self.0.mla[0].parity() || page as usize % 2 == index % 2)),
            "Kimi prefix pages outside pool, repeated or of the wrong parity");
        Ok(())
    }

    pub fn check_append(&self, placement: &Placement, rows: usize) -> Result<()> {
        let end = placement.len.checked_add(rows).context("Kimi prefix frontier overflow")?;
        self.validate(placement, end)?;
        let live = self.0.live.borrow();
        let frontier = live[placement.slot].as_ref().context("Kimi prefix slot is not bound")?;
        ensure!(rows > 0 && frontier.len == placement.len && placement.state_len == placement.len
            && frontier.units == placement.units, "Kimi submission differs from bound frontier");
        Ok(())
    }

    /// Accept observes the original state frontier, not the scheduler's emitted
    /// token length. Validate all members before any accepted replay is queued.
    pub fn check_provisional(&self, placement: &Placement, start: usize, rows: usize) -> Result<()> {
        let original = Placement { len: start, ..placement.clone() };
        self.check_append(&original, rows)
    }

    /// Publish only after a complete non-speculative pass or exact accepted-state commit.
    pub fn commit(&self, placement: &mut Placement, start: usize, rows: usize) -> Result<()> {
        let end = start.checked_add(rows).context("Kimi prefix frontier overflow")?;
        self.validate(placement, end)?;
        let mut live = self.0.live.borrow_mut();
        let frontier = live[placement.slot].as_mut().context("Kimi prefix slot is not bound")?;
        ensure!(rows > 0 && frontier.len == start && frontier.units == placement.units,
            "Kimi prefix commit differs from bound frontier");
        frontier.len = end;
        placement.len = end;
        placement.state_len = end;
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn live_digest(&self, placement: &Placement) -> Result<String> {
        use sha2::{Digest, Sha256};
        self.drain().map_err(|error| anyhow::anyhow!(error.to_string()))?;
        let mut digest = Sha256::new();
        for rank in 0..self.0.kda.len() {
            let stream = &self.0.kda[rank].stream;
            let mut buffers = self.state_buffers(rank, placement.slot)?;
            let bank = &self.0.mla[rank];
            if let Some(open) = &bank.open {
                // Mark capture clears stale rows. Only live BF16 staging participates in equality.
                let rows = super::bms::rank_mark_live_len(placement.len, rank, bank.parity()) % MLA_PAGE_ROWS;
                if rows > 0 {
                    let slot = open.slot(placement.slot)?;
                    let stride = open.layout.layer_bytes()?;
                    for layer in 0..open.layout.layers {
                        buffers.push(crate::shared::prefix::view(slot, layer * stride, rows * (stride / MLA_PAGE_ROWS))?);
                    }
                }
            }
            for (index, &page) in placement.units.iter().enumerate() {
                let rows = placement.len.saturating_sub(index * MLA_PAGE_ROWS).min(MLA_PAGE_ROWS);
                if rows > 0 { buffers.extend(self.page_buffers(rank, page, rows)?); }
            }
            for buffer in buffers {
                let mut bytes = vec![0; buffer.bytes];
                stream.copy_d2h(&mut bytes, buffer)?;
                digest.update(bytes);
            }
        }
        Ok(format!("{:x}", digest.finalize()))
    }

    #[cfg(test)]
    pub(super) fn poison_open_slot(&self, slot: usize) -> Result<()> {
        self.drain().map_err(|error| anyhow::anyhow!(error.to_string()))?;
        for bank in &self.0.mla {
            let device = bank.stream.device;
            let live = bank.open.as_ref().context("BMS open slot")?.slot(slot)?;
            device.run(|| device.library.copy_h2d(live, &vec![0xa5; live.bytes]))?;
        }
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn poison_mla_and_index_pages(&self) -> Result<()> {
        self.drain().map_err(|error| anyhow::anyhow!(error.to_string()))?;
        for bank in &self.0.mla {
            let device = bank.stream.device;
            for owner in bank.owners() {
                device.run(|| device.library.copy_h2d(owner.buffer, &vec![0xa5; owner.buffer.bytes]))?;
            }
        }
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn page_images(&self, placement: &Placement) -> Result<Vec<Vec<Vec<u8>>>> {
        self.drain().map_err(|error| anyhow::anyhow!(error.to_string()))?;
        (0..self.0.kda.len()).map(|rank| {
            let mut images = Vec::new();
            for (index, &page) in placement.units.iter().enumerate() {
                let rows = placement.len.saturating_sub(index * MLA_PAGE_ROWS).min(MLA_PAGE_ROWS);
                if rows == 0 { continue; }
                for buffer in self.page_buffers(rank, page, rows)? {
                    let mut bytes = vec![0; buffer.bytes];
                    self.0.kda[rank].stream.copy_d2h(&mut bytes, buffer)?;
                    images.push(bytes);
                }
            }
            Ok(images)
        }).collect()
    }

    fn live_buffers(&self, rank: usize, slot: usize) -> Result<Vec<CuteafdDeviceBuffer>> {
        let mut buffers = self.state_buffers(rank, slot)?;
        if let Some(open) = &self.0.mla[rank].open { buffers.push(open.slot(slot)?); }
        Ok(buffers)
    }

    fn state_buffers(&self, rank: usize, slot: usize) -> Result<Vec<CuteafdDeviceBuffer>> {
        self.0.cfg.attention.iter().enumerate().filter(|(_, kind)| **kind == KimiAttention::Kda)
            .map(|(layer, _)| self.0.kda[rank].slot(layer, slot)).collect::<Result<Vec<_>>>()
            .map(|pairs| pairs.into_iter().flatten().collect())
    }

    fn mark_buffers(&self, rank: usize, mark: MarkSlot) -> Result<Vec<CuteafdDeviceBuffer>> {
        self.0.cfg.attention.iter().enumerate().filter(|(_, kind)| **kind == KimiAttention::Kda)
            .map(|(layer, _)| self.0.kda[rank].mark(layer, mark.0 as usize)).collect::<Result<Vec<_>>>()
            .map(|pairs| pairs.into_iter().flatten().collect())
    }

    fn page_buffers(&self, rank: usize, page: u32, rows: usize) -> Result<Vec<CuteafdDeviceBuffer>> {
        ensure!((page as usize) < self.0.layout.pages && (1..=MLA_PAGE_ROWS).contains(&rows),
            "Kimi prefix page copy outside admission");
        let mut segments = Vec::new();
        for (layer, kind) in self.0.cfg.attention.iter().enumerate() {
            if *kind == KimiAttention::Mla && self.0.mla[rank].layer(layer).is_ok() {
                segments.extend(self.0.mla[rank].page_segments(layer, page as usize, rows)?);
            }
        }
        Ok(segments)
    }

    fn move_mark(&self, mark: MarkSlot, slot: usize, len: usize, capture: bool) -> Result<()> {
        let plans = (0..self.0.kda.len()).map(|rank| Ok((self.state_buffers(rank, slot)?, self.mark_buffers(rank, mark)?)))
            .collect::<Result<Vec<_>>>()?;
        let copies: Vec<_> = plans.into_iter().enumerate().flat_map(|(rank, (state, marks))| state.into_iter()
            .zip(marks).map(move |(live, saved)| if capture { (rank, saved, live) } else { (rank, live, saved) }))
            .collect();
        // SAFETY: both exact views are retained by this prefix owner through drain.
        unsafe { self.0.copies.copy_d2d(&copies)?; }
        for (rank, bank) in self.0.mla.iter().enumerate() {
            if let Some(open) = &bank.open {
                let live = super::bms::rank_mark_live_len(len, rank, bank.parity());
                // SAFETY: the bank retains both views through drain. PrefixCopies
                // fences every lane before and after each rank's staging copy.
                unsafe { crate::shared::bms_kernels::copy_open_page(&self.0.copies, bank.stream.device.library,
                    rank, open.layout.mark_segment(), open.slot(slot)?, open.mark(mark.0 as usize)?, live, capture)?; }
            }
        }
        if let Some(draft) = &self.0.draft { draft.move_mark(mark.0 as usize, slot, capture)?; }
        Ok(())
    }
}

impl PrefixFamily<SnapshotMeta> for KimiPrefix<'_> {
    type Placement = Placement;
    fn kv_tier_spec(&self) -> cuteafd_engine::prefix::FamilyKvTierSpec {
        let layout = self.layout();
        cuteafd_engine::prefix::FamilyKvTierSpec::unsupported(
            "kimi_k3",
            cuteafd_engine::prefix::KvTierPageKind::MlaHybridWithMarks,
            true,
            layout.mark_bytes > 0,
            layout.page_owners == cuteafd_engine::prefix::PageOwners::Parity,
            layout.draft_bytes > 0 || layout.draft_page_bytes > 0,
            "kimi_k3 carries positional KDA recurrent marks, SnapshotMeta, and optional pooled draft pages / BMS marks; vaulted mark and draft payloads are not yet implemented (#1521)",
        )
    }
    fn draft_demand(&self, placement: &Placement) -> Option<cuteafd_engine::reserve::DraftDemand> {
        self.0.draft.as_ref()?.common().mla_reservation(placement.slot)
    }
    fn draft_reservable(&self) -> Option<usize> { self.0.draft.as_ref()?.common().mla_reservable() }
    fn draft_lifetime_rows(&self) -> Option<usize> { self.0.draft.as_ref()?.common().mla_lifetime_rows() }
    fn draft_admission(&self, origin: usize) -> Option<cuteafd_engine::reserve::DraftDemand> {
        self.0.draft.as_ref()?.common().mla_admission(origin)
    }
    fn admit_draft_pages(&self, placement: &mut Placement, capacity: usize) -> Result<(), BoxError> {
        if let Some(draft) = &self.0.draft {
            let _scope = draft.device().enter()?;
            draft.common().admit_mla_pages(placement.slot, capacity)?;
        }
        Ok(())
    }
    fn draft_pages_valid(&self, attachment: &cuteafd_engine::prefix::DraftPageAttachment) -> bool {
        self.0.draft.as_ref().is_some_and(|draft| draft.common().mla_pages_valid(attachment))
    }
    fn draft_pages_revocable(&self, attachment: &cuteafd_engine::prefix::DraftPageAttachment) -> bool {
        self.0.draft.as_ref().is_some_and(|draft| draft.common().mla_pages_revocable(attachment))
    }
    fn retain_draft_pages(&self, attachment: &cuteafd_engine::prefix::DraftPageAttachment) -> Result<(), BoxError> {
        let draft = self.0.draft.as_ref().context("Kimi draft attachment without executor")?;
        Ok(draft.common().retain_mla_pages(attachment)?)
    }
    fn quarantine_draft_pages(&self, placement: &Placement) {
        if let Some(draft) = &self.0.draft { draft.common().quarantine_mla_pages(placement.slot); }
    }
    fn capture_draft_pages(&self, placement: &Placement, len: usize)
        -> Result<Option<cuteafd_engine::prefix::DraftPageAttachment>, BoxError> {
        let Some(draft) = &self.0.draft else { return Ok(None) };
        // Window-only MLA state lives entirely in the positional mark, not in
        // pooled pages whose committed frontier intentionally does not advance.
        if draft.common().is_windowed_block() || draft.common().mla_windows_only()
            || draft.frontier(placement.slot)? != (0, len) { return Ok(None); }
        let _scope = draft.device().enter()?;
        draft.common().capture_mla_pages(placement.slot, len, len).map(Some)
    }
    fn release_draft_pages(&self, attachment: &cuteafd_engine::prefix::DraftPageAttachment) -> Result<(), BoxError> {
        let draft = self.0.draft.as_ref().context("Kimi draft attachment without executor")?;
        let _scope = draft.device().enter()?;
        Ok(draft.common().release_mla_pages(attachment)?)
    }
    fn promote_draft_pages(&self, saved: &cuteafd_engine::prefix::DraftPageAttachment)
        -> Result<cuteafd_engine::prefix::DraftPageAttachment, BoxError> {
        self.0.draft.as_ref().context("Kimi draft attachment without executor")?.common().promote_mla_pages(saved)
    }
    fn draft_page_segments(&self, page: cuteafd_engine::prefix::DraftPageId) -> Vec<DeviceRange> {
        self.0.draft.as_ref().and_then(|draft| draft.common().mla_page_segments(page).ok()).unwrap_or_default()
    }
    fn restore_draft_pages(&self, attachment: Option<&cuteafd_engine::prefix::DraftPageAttachment>,
        placement: &mut Placement, frontier: usize) -> Result<(), BoxError> {
        let Some(draft) = &self.0.draft else { return Ok(()) };
        if draft.common().is_windowed_block() {
            if attachment.is_some() { return Err("window draft cannot restore page attachment".into()); }
            if draft.frontier(placement.slot)?.1 != frontier { draft.reset(placement.slot,frontier)?; }
            return Ok(());
        }
        if draft.common().mla_windows_only() {
            if attachment.is_some() { return Err("window-only MLA cannot restore pooled page attachment".into()); }
            // restore() already copied the exact saved ring bytes on the mark stream.
            // Retire that copy before rebinding producers to the saved frontier.
            draft.drain()?;
            let _scope = draft.device().enter()?;
            return Ok(draft.common().restore_mla_windows(placement.slot, frontier)?);
        }
        if let Some(attachment) = attachment {
            if attachment.origin != 0 || attachment.frontier != frontier { return Err("Kimi noncanonical draft snapshot".into()); }
            draft.drain()?;
            let _scope = draft.device().enter()?;
            draft.common().restore_mla_pages(placement.slot, attachment, frontier)
        } else { Ok(draft.reset(placement.slot, frontier)?) }
    }
    fn capture_meta(&self, placement: &Placement, len: usize) -> Result<SnapshotMeta, BoxError> {
        let draft = self.0.draft.as_ref().map(|draft| draft.frontier(placement.slot)).transpose()?;
        Ok(SnapshotMeta { draft: draft.filter(|frontier| *frontier == (0, len)) })
    }

    /// The MLA records (K3.1: with its E4M3 pow2 DSA index keys) beside FP32 KDA state, and the
    /// drafter records its marks and pooled pages retain.
    fn record_format(&self) -> cuteafd_core::PrefixIdentity {
        let cfg = &self.0.cfg;
        let schema = if cfg.dsa.is_some() { "kimi_k31_kda_f32_index_e4m3_pow2_v1" } else { "kimi_k3_kda_f32_v1" };
        cuteafd_core::PrefixIdentity::new(schema, cuteafd_core::KvRecords::Mla { layout: self.0.mla[0].format(),
                latent: cfg.kv_lora_rank, rope: cfg.qk_rope_dim })
            .with_draft(self.0.draft.as_ref().map(|draft| draft.common().draft_records()))
            .with_split(self.0.split)
    }
    fn layout(&self) -> FamilyLayout {
        FamilyLayout { draft_page_bytes: self.0.draft.as_ref().map_or(0, |draft| draft.common().mla_draft_page_bytes()),
            ..self.0.layout }
    }
    fn pages<'p>(&self, placement: &'p Placement) -> &'p [u32] { &placement.units }
    /// The bound frontier carries the unit list every submission and commit compares.
    fn extend_pages(&self, placement: &mut Placement, pages: &[u32]) -> Result<(), BoxError> {
        let mut live = self.0.live.borrow_mut();
        let frontier = live.get_mut(placement.slot).and_then(Option::as_mut).ok_or("Kimi prefix slot is not bound")?;
        if frontier.units != placement.units || frontier.len != placement.len {
            return Err("Kimi growth differs from the bound frontier".into());
        }
        let mut units = placement.units.clone();
        units.extend_from_slice(pages);
        self.validate(&Placement { units: units.clone(), ..placement.clone() }, placement.len)?;
        frontier.units.clone_from(&units);
        placement.units = units;
        Ok(())
    }
    fn commit_point(&self, placement: &Placement) -> usize {
        self.0.live.borrow().get(placement.slot).and_then(Option::as_ref)
            .filter(|frontier| frontier.units == placement.units && frontier.len == placement.len
                && frontier.len == placement.state_len)
            .map_or(0, |frontier| frontier.len)
    }
    fn bind(&self, placement: &mut Placement) -> Result<(), BoxError> {
        self.validate(placement, 0)?;
        // The scheduler recycles slots only after releasing/draining their pages.
        for rank in 0..self.0.kda.len() {
            let regions = self.live_buffers(rank, placement.slot)?;
            let library = self.0.kda[rank].stream.device.library;
            self.0.copies.ordered(rank, |stream| {
                for region in regions {
                    // SAFETY: this slot is private, and all readers join this initialization.
                    unsafe { library.cuda_zero_bytes_async(region, region.bytes, stream)?; }
                }
                Ok(())
            })?;
        }
        if let Some(draft) = &self.0.draft { draft.reset(placement.slot, 0)?; }
        self.0.live.borrow_mut()[placement.slot] = Some(Frontier { units: placement.units.clone(), len: 0 });
        placement.len = 0;
        placement.state_len = 0;
        Ok(())
    }
    fn discard(&self, placement: &mut Placement) -> Result<(), BoxError> {
        if placement.slot >= self.0.kda[0].slots() { return Err("Kimi prefix discard slot".into()); }
        if let Some(draft) = &self.0.draft { draft.discard(placement.slot)?; }
        self.0.live.borrow_mut()[placement.slot] = None;
        placement.len = 0;
        placement.state_len = 0;
        Ok(())
    }
    fn capture(&self, mark: MarkSlot, placement: &Placement, len: usize) -> Result<(), BoxError> {
        self.validate(placement, len)?;
        if !(len > 0 && len == placement.len && len == placement.state_len
            && self.commit_point(placement) == len) {
            return Err("Kimi prefix capture requires exact committed frontier".into());
        }
        Ok(self.move_mark(mark, placement.slot, len, true)?)
    }
    fn restore(&self, mark: Option<MarkSlot>, placement: &mut Placement, len: usize) -> Result<(), BoxError> {
        self.validate(placement, len)?;
        let mark = mark.context("Kimi prefix requires exact KDA marks; partial replay is unsupported")?;
        if !(len > 0 && self.0.live.borrow()[placement.slot].as_ref()
            .is_some_and(|frontier| frontier.units == placement.units && frontier.len == 0)) {
            return Err("Kimi prefix restore requires a fresh bound placement".into());
        }
        self.move_mark(mark, placement.slot, len, false)?;
        self.0.live.borrow_mut()[placement.slot] = Some(Frontier { units: placement.units.clone(), len });
        placement.len = len;
        placement.state_len = len;
        Ok(())
    }
    fn copy_rows(&self, copy: TailCopy) -> Result<(), BoxError> {
        let owner = self.page_device(copy.from);
        if copy.owner != owner || self.page_device(copy.to) != owner || copy.from == copy.to {
            return Err("Kimi prefix COW requires distinct pages with the same admitted owner".into());
        }
        let plans = (0..self.0.kda.len()).map(|rank| Ok((self.page_buffers(rank, copy.from, copy.rows)?,
            self.page_buffers(rank, copy.to, copy.rows)?))).collect::<Result<Vec<_>>>()?;
        let copies: Vec<_> = plans.into_iter().enumerate().flat_map(|(rank, (source, destination))|
            source.into_iter().zip(destination).map(move |(src, dst)| (rank, dst, src))).collect();
        // SAFETY: the shared page pool retains source and private destination through drain.
        Ok(unsafe { self.0.copies.copy_d2d(&copies) }?)
    }
    fn drain(&self) -> Result<(), BoxError> {
        if let Some(draft) = &self.0.draft { draft.drain()?; }
        Ok(self.0.copies.drain()?)
    }
    fn page_device(&self, page: u32) -> Option<u8> {
        self.0.mla[0].parity().then_some((page & 1) as u8)
    }
    fn page_segments(&self, page: u32) -> Vec<DeviceRange> {
        (0..self.0.kda.len()).flat_map(|rank| self.page_buffers(rank, page, MLA_PAGE_ROWS).unwrap_or_default()).map(range).collect()
    }
    fn mark_segments(&self, mark: MarkSlot) -> Vec<DeviceRange> {
        if mark.0 as usize >= self.slots() { return Vec::new(); }
        (0..self.0.kda.len()).flat_map(|rank| {
            let mut buffers = self.mark_buffers(rank, mark).expect("validated Kimi KDA mark");
            if let Some(open) = &self.0.mla[rank].open {
                buffers.push(open.mark(mark.0 as usize).expect("validated Kimi open-page mark"));
            }
            buffers
        })
            .chain(self.0.draft.iter().flat_map(|draft| draft.mark_segments(mark.0 as usize).unwrap_or_default()))
            .map(range).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::memory::device::{Device, Stream};
    use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
    use cuteafd_loader_placement::placement::AttentionPlacement;

    #[test]
    fn diagnostic_pool_matches_prefix_cache_ownership_and_reservations() -> Result<()> {
        use cuteafd_engine::prefix::PageOwners;
        for (page_owners, mark_store) in [(PageOwners::Uniform, MarkStore::Arena),
            (PageOwners::Uniform, MarkStore::Pool { pages: 2, reserved: 2 }),
            (PageOwners::Parity, MarkStore::Arena)] {
            let layout = FamilyLayout { open_page: cuteafd_core::prefix::OpenPageRows::NoBmsPages, pages: 16, page_rows: MLA_PAGE_ROWS, page_bytes: 128,
                mark_bytes: 64, draft_bytes: 0, rule: PREFIX_REUSE, mark_store, page_owners, draft_page_bytes: 0 };
            let mut pool = diagnostic_pool(layout);
            assert_eq!(pool.is_parity(), page_owners == PageOwners::Parity);
            assert_eq!(pool.page_rows(), layout.page_rows);
            let units = pool.alloc(5)?;
            assert!(units.iter().all(|&id| id as usize >= mark_store.reserved()));
            if pool.is_parity() {
                assert!(units.iter().enumerate().all(|(logical, &id)| id as usize % 2 == logical % 2));
            }
            pool.release(&units);
            let reused = pool.alloc(5)?;
            assert!(reused.iter().all(|id| units.contains(id)));
            if pool.is_parity() {
                assert!(reused.iter().enumerate().all(|(logical, &id)| id as usize % 2 == logical % 2));
            }
        }
        Ok(())
    }

    /// The planner's host unit (`cache_geometry`), the admitted MLA cache layout per unit and the
    /// admission's host-tier page bytes agree for owned, head-split and parity-owned Context MLA,
    /// in every MLA record (BF16, FP8 and the K1 integer records).
    #[test]
    fn planner_equals_daemon_owned_head_split_and_context_host_layout() -> Result<()> {
        use cuteafd_loader_placement::{plan::checkpoint::Checkpoint, serving_capacity::CacheOptions, serving_capacity::KvPlacement};
        use cuteafd_loader_plan::plan::family;
        let checkpoint = Checkpoint { view: None, snapshot: Default::default(),
            config: cuteafd_loader_placement::plan::testing::kimi_k3_config(), quantize_config: None,
            weight_map: cuteafd_loader_placement::plan::testing::kimi_k3_tensors(false).into_iter()
                .map(|(name, ..)| (name, "fixture.safetensors".into())).collect(),
            tensors: vec![], missing_shards: vec![], shard_bytes: 0 };
        let model = cuteafd_loader_kimi_k3::FAMILIES.iter().copied().find(|f| f.detect(&checkpoint)).context("Kimi family")?.open(&checkpoint)?;
        let cfg = KimiK3Config::from_hf(&checkpoint.config)?;
        for (attention, cache_format) in [AttentionPlacement::Layers, AttentionPlacement::Heads, AttentionPlacement::Context]
            .into_iter().flat_map(|attention| <cuteafd_core::MlaKvLayout as cuteafd_core::PhysicalKvLayout>::ALL.iter().map(move |&format| (attention, format))) {
            let context = attention == AttentionPlacement::Context;
            let planned = model.cache_geometry(CacheOptions { coordinator_ranks: 2, mla_kv: cache_format,
                attention_placement: Some(attention), ..Default::default() })?.context("host layout")?;
            let mut input = super::super::admission::tests::inputs(&cfg);
            input.attention = Some(attention);
            input.cache_format = cache_format;
            if context {
                input.lanes = 1;
                input.lane_layouts.truncate(1);
                input.context = Some(super::super::admission::tests::context_layout(cache_format)?);
                input.requested_pool = Some(1_048_576);
                let initial = super::super::graphs::owned_inventory(&cfg, 1, 2048, input.state_slots, 0)?;
                input.startup = (0..2).map(|rank| super::super::graphs::demand(&initial.inventory, rank)).collect();
            }
            let admitted = super::super::admission::admit(input)?;
            if !context {
                let executor = cuteafd_loader_placement::placement::executor_modes::executor("kimi_k3")
                    .context("Kimi serve executor registry entry")?;
                executor.check(&admitted.placement)?;
                assert_eq!(executor.attention, AttentionPlacement::Layers);
            }
            assert_eq!(planned.logical_unit_rows, MLA_PAGE_ROWS as u64);
            assert_eq!(planned.placement, if context { KvPlacement::PartitionedContext } else { KvPlacement::PartitionedLayers },
                "host copies every physical owner, including both head-split MLA copies; Context owns parity pages");
            for rank in 0..2 {
                let mla = super::super::mla::CacheLayout::new(&cfg, &admitted.placement, rank, cache_format)?;
                let kda = super::super::state::KdaLayout::new(&cfg, 2, 2, 2)?;
                let units = admitted.placement.pool_tokens / MLA_PAGE_ROWS as u64;
                assert_eq!(planned.ranks[rank].persistent_unit_bytes, mla.bytes() as u64 / units);
                assert_eq!(planned.ranks[rank].retained_mark_bytes, kda.mark_bytes() as u64);
                assert_eq!(planned.ranks[rank].active_state_per_sequence_bytes, kda.mark_bytes() as u64);
            }
            let pages = planned.ranks.iter().map(|r| r.persistent_unit_bytes).sum::<u64>();
            assert_eq!(pages, (24 * 64 * cache_format.record_bytes()) as u64 * if attention == AttentionPlacement::Heads { 2 } else { 1 },
                "{attention:?} {cache_format}");
            // Admission's host tier, from the modes it admitted.
            let modes = admitted.placement.layers.iter().map(|assignment| assignment.mode).collect::<Vec<_>>();
            let host = super::super::admission::host_geometry(&cfg, &modes, 2, cache_format, context, None)?;
            assert_eq!(host.page_bytes, pages, "{attention:?} {cache_format}: admission host units");
            assert_eq!(host.unit_rows, planned.logical_unit_rows);
            assert_eq!(planned.ranks.iter().map(|r| r.retained_mark_bytes).sum::<u64>(), 449_372_160);
        }
        Ok(())
    }

    #[test]
    fn host_spill_restores_exact_prompt_turn_and_resident_page_frontiers() -> Result<()> {
        host_spill_roundtrip(false)
    }

    #[test]
    fn k31_host_spill_restores_both_parity_index_halves_and_mla_bytes() -> Result<()> {
        host_spill_roundtrip(true)
    }

    /// One row of integer test data, different for each case, rank, page, segment (layer and part) and row.
    fn integer_row(case: &str, rank: usize, page: usize, segment: usize, row: usize, bytes: usize) -> Vec<u8> {
        use sha2::{Digest, Sha256};
        use std::fmt::Write;
        let mut base = Sha256::new();
        let prefix = format!("{case}/{rank}/{page}/{segment}/{row}/");
        base.update(prefix.as_bytes());
        let mut out = Vec::with_capacity(bytes);
        let mut block_str = String::with_capacity(12);
        for block in 0..bytes.div_ceil(32) {
            block_str.clear();
            let _ = write!(&mut block_str, "{block}");
            let mut hasher = base.clone();
            hasher.update(block_str.as_bytes());
            let digest = hasher.finalize();
            let take = (bytes - out.len()).min(digest.len());
            out.extend_from_slice(&digest[..take]);
        }
        out
    }

    fn host_spill_roundtrip(indexer: bool) -> Result<()> {
        use crate::shared::prefix::CudaCopyEngine;
        use cuteafd_engine::prefix::{After, PrefixCache, PrefixConfig, SnapshotKind};
        use cuteafd_hostcache::{config::Config, copy::Stream as CopyStream};

        use cuteafd_core::{KvRecords, KvSplit, MlaKvLayout, PrefixIdentity};

        const INTEGER: [MlaKvLayout; 4] = [MlaKvLayout::I8, MlaKvLayout::I8RopeI8, MlaKvLayout::I4, MlaKvLayout::I4RopeI8];
        let fixture = Fixture::build_for_tests()?;
        let base_cfg = KimiK3Config::from_hf(&cuteafd_loader_placement::plan::testing::kimi_k3_config())?;
        // The first 128 bytes of every integer record and index key row, over all cases.
        let mut all_rows = std::collections::BTreeSet::<Vec<u8>>::new();
        for (ranks, attention, context, cache_format) in [
            (1, AttentionPlacement::Layers, 262_144), (2, AttentionPlacement::Layers, 262_144),
            (2, AttentionPlacement::Heads, 524_288), (2, AttentionPlacement::Context, 1_048_576)].into_iter()
            .flat_map(|(ranks, attention, context)| [MlaKvLayout::Bf16, MlaKvLayout::Fp8].into_iter().chain(INTEGER)
                .map(move |format| (ranks, attention, context, format))) {
            // Bytes in one integer row, written out here rather than read from the cache under test:
            // codes + RoPE key + latent scales + RoPE scale and offset + zero points + padding
            // (docs/architecture/kv-int-record-layout.md, scripts/fixtures/kv-int-records.json and
            // the kernels' frozen sizes). A K3.1 index row is a 128-byte key and an FP32 scale.
            let record = match cache_format {
                MlaKvLayout::Bf16 | MlaKvLayout::Fp8 => None,
                MlaKvLayout::I8 => Some(512 + 128 + 16 + 8 + 8),
                MlaKvLayout::I8RopeI8 => Some(512 + 64 + 16 + 8 + 8),
                MlaKvLayout::I4 => Some(256 + 128 + 16 + 4 + 12),
                MlaKvLayout::I4RopeI8 => Some(256 + 64 + 16 + 8 + 4 + 4),
                MlaKvLayout::I4m | MlaKvLayout::I4mRopeI8 => unreachable!("Kimi refuses BMS pages"),
            };
            let sizes = record.map(|record| if indexer { vec![record, 128, 4] } else { vec![record] });
            let case = format!("{cache_format}/{indexer}/{ranks}/{attention:?}");
            let library = fixture.load()?;
            fixture.immediate_copies(&library)?;
            let mut cfg = base_cfg.clone();
            cfg.layers = 4;
            cfg.attention = vec![KimiAttention::Kda, KimiAttention::Mla, KimiAttention::Mla, KimiAttention::Mla];
            cfg.dense.truncate(4);
            let mut inputs = super::super::admission::tests::inputs(&cfg);
            inputs.attention = Some(if attention == AttentionPlacement::Heads {
                AttentionPlacement::Heads
            } else { AttentionPlacement::Layers });
            inputs.cache_format = cache_format;
            inputs.serving_context = cuteafd_loader_placement::placement::planner::Context::pinned(context as u64);
            let unit = cuteafd_loader_kimi_k3::families::kimi_k3::allocation::prefill_shape_with(
                inputs.rows, inputs.waves, inputs.unit_rows)?.unit_rows as usize;
            for layouts in &mut inputs.lane_layouts {
                for layout in layouts {
                    *layout = super::super::device::LaneLayout::new(
                        &base_cfg, inputs.rows, unit, context,
                        super::super::device::NativeScratch { kda: 1024, mla: [512, 0, 1024] })?;
                }
            }
            let mut placement = super::super::admission::admit(inputs)?.placement;
            placement.pool_tokens = 512;
            if attention == AttentionPlacement::Context {
                for (kind, assignment) in cfg.attention.iter().zip(&mut placement.layers) {
                    if *kind == KimiAttention::Mla {
                        assignment.mode = cuteafd_loader_placement::placement::LayerMode::ContextSplit;
                    }
                }
            }
            if ranks == 1 {
                for layer in &mut placement.layers {
                    layer.mode = cuteafd_loader_placement::placement::LayerMode::Whole {
                        gpu: 0, ffn: cuteafd_loader_placement::placement::FfnMode::Owner };
                }
            }
            if indexer {
                cfg.dsa = Some(cuteafd_loader_kimi_k3::families::kimi_k3::config::KimiDsaConfig {
                    heads: 32, head_dim: 128, topk: 2048 });
            }
            if sizes.is_some() && ranks == 1 {
                // The cache layout only, not a full launch.
                for (name, mode) in [("heads", cuteafd_loader_placement::placement::LayerMode::HeadSplit),
                    ("context", cuteafd_loader_placement::placement::LayerMode::ContextSplit)] {
                    let mut refused = placement.clone();
                    for (kind, layer) in cfg.attention.iter().zip(&mut refused.layers) {
                        if *kind == KimiAttention::Mla { layer.mode = mode; }
                    }
                    let error = super::super::mla::CacheLayout::for_ranks(&cfg, &refused, 0, cache_format, 1)
                        .map(|_| ()).expect_err(name).to_string();
                    assert_eq!(error, "Kimi MLA cache placement has no executable attention mode", "{case} {name}");
                }
            }
            let bank = |rank| -> Result<_> {
                let device = Device { library: &library, id: rank as i32 };
                let readers = (0..2).map(|_| Stream::new(device).map(Rc::new)).collect::<Result<Vec<_>>>()?;
                let kda = super::super::state::KdaLayout::for_ranks(&cfg, 2, 1, 2, ranks)?.allocate(device, readers.clone())?;
                let mla = super::super::mla::CacheLayout::for_ranks(&cfg, &placement, rank, cache_format, ranks)?.allocate(device, readers)?;
                Ok((Rc::new(kda), Rc::new(mla)))
            };
            let (kda, mla) = (0..ranks).map(bank).collect::<Result<Vec<_>>>()?
                .into_iter().unzip();
            let family = KimiPrefix::from_ranks(&cfg, context, kda, mla)?;
            if let Some(sizes) = &sizes {
                let schema = if indexer { "kimi_k31_kda_f32_index_e4m3_pow2_v1" } else { "kimi_k3_kda_f32_v1" };
                let split = match (ranks, attention) {
                    (1, _) => KvSplit::Whole,
                    (_, AttentionPlacement::Layers) => KvSplit::Layers { ranks },
                    (_, AttentionPlacement::Heads) => KvSplit::Heads { ranks },
                    _ => KvSplit::Tokens { ranks },
                };
                let identity = |layout| PrefixIdentity::new(schema, KvRecords::Mla { layout, latent: 512, rope: 64 })
                    .with_split(split);
                assert_eq!(family.record_format(), identity(cache_format), "{case}");
                for other in INTEGER.into_iter().filter(|other| *other != cache_format) {
                    assert_ne!(family.record_format(), identity(other), "{case} as {other}");
                }
                // One row, a whole page, and the distance to this rank's next page (so any padding).
                let (count, step) = (family.layout().pages as u32, if attention == AttentionPlacement::Context { 2 } else { 1 });
                let mut segments = 0;
                for (rank, page) in (0..ranks).flat_map(|rank| (0..count).map(move |page| (rank, page))) {
                    let bytes = |rows| -> Result<Vec<usize>> {
                        Ok(family.page_buffers(rank, page, rows)?.iter().map(|buffer| buffer.bytes).collect())
                    };
                    let full = family.page_buffers(rank, page, 64)?;
                    let expected = |rows: usize| (0..full.len()).map(|i| rows * sizes[i % sizes.len()]).collect::<Vec<_>>();
                    assert_eq!(full.len() % sizes.len(), 0, "{case} rank {rank} page {page}");
                    assert_eq!(bytes(1)?, expected(1), "{case} rank {rank} page {page}: one row");
                    assert_eq!(bytes(64)?, expected(64), "{case} rank {rank} page {page}: whole page");
                    if page + step < count {
                        for (i, (this, next)) in full.iter().zip(family.page_buffers(rank, page + step, 64)?).enumerate() {
                            let stride = if i % sizes.len() == 0 { 64 * sizes[0] } else { 64 * (128 + 4) };
                            assert_eq!(next.ptr as usize - this.ptr as usize, stride, "{case} rank {rank} page {page} segment {i}");
                        }
                    }
                    segments += full.len();
                }
                // Three MLA layers on each page: on both ranks with split heads, otherwise on one.
                assert_eq!(segments, 3 * count as usize * sizes.len()
                    * if attention == AttentionPlacement::Heads { 2 } else { 1 }, "{case}");
            }
            let boxed = |error: BoxError| anyhow::anyhow!("Kimi host fixture: {error}");
            let read = |buffer: CuteafdDeviceBuffer| -> Result<Vec<u8>> {
                let mut bytes = vec![0; buffer.bytes];
                library.copy_d2h_quiescent(&mut bytes, buffer)?;
                Ok(bytes)
            };
            let fill = |buffer: CuteafdDeviceBuffer, seed: usize| -> Result<Vec<u8>> {
                let mut bytes = vec![0u8; buffer.bytes];
                let mut value = seed as u8;
                for byte in &mut bytes {
                    *byte = value;
                    value = value.wrapping_add(31);
                }
                library.copy_h2d(buffer, &bytes)?;
                Ok(bytes)
            };
            let state = |slot| -> Result<Vec<Vec<u8>>> {
                (0..ranks).flat_map(|rank| family.state_buffers(rank, slot).unwrap()).map(read).collect()
            };
            let pages = |p: &Placement| -> Result<Vec<Vec<u8>>> {
                let mut result = Vec::new();
                for rank in 0..ranks {
                    for (index, &page) in p.units.iter().take(p.len.div_ceil(64)).enumerate() {
                        let rows = (p.len - index * 64).min(64);
                        for buffer in family.page_buffers(rank, page, rows)? { result.push(read(buffer)?); }
                    }
                }
                Ok(result)
            };
            let make_cache = || -> Result<PrefixCache<CudaCopyEngine<'_>, SnapshotMeta>> {
                let layout = family.layout();
                let chunk = layout.mark_bytes.max(layout.page_bytes) as u64;
                let copy = CudaCopyEngine::registered_owned(&library, family.snapshot_owners())?;
                Ok(PrefixCache::new(layout, PrefixConfig { entries: 8, mark_slots: family.slots(),
                    keep_logits: true, min_tokens: 1 }, Some((Config { bytes: chunk * 6, chunk_bytes: chunk,
                        min_tokens: 1, ..Default::default() }, copy)))?)
            };
            let finish_store = |cache: &mut PrefixCache<CudaCopyEngine<'_>, SnapshotMeta>| -> Result<()> {
                cache.host_engine_mut().context("host tier missing")?.synchronize(CopyStream::Store)?;
                cache.tick();
                Ok(())
            };
            let build = |slot| move |units| Placement { media_spans: Vec::new(), units, slot, len: 0, state_len: 0 };
            let mut cache = make_cache()?;
            let tokens = (100..230).collect::<Vec<u32>>();
            let mut original = cache.admit(&family, &tokens[..65], 131, false, build(0))?.placement;
            let mut expected = Vec::new();
            let mut written = std::collections::BTreeMap::<(usize, usize, usize), Vec<u8>>::new();
            for (end, kind) in [(65, SnapshotKind::Prompt), (130, SnapshotKind::Turn)] {
                let start = original.len;
                for rank in 0..ranks {
                    for (i, buffer) in family.state_buffers(rank, 0)?.into_iter().enumerate() {
                        fill(buffer, end + rank * 47 + i)?;
                    }
                    // Do not rewrite shared full pages while the prompt snapshot
                    // is retained: only the newly appended rows change at turn end.
                    for (index, &page) in original.units.iter().enumerate() {
                        for (segment, buffer) in family.page_buffers(rank, page, 64)?.into_iter().enumerate() {
                            let first = start.saturating_sub(index * 64).min(64);
                            let last = end.saturating_sub(index * 64).min(64);
                            if first < last {
                                let row_bytes = buffer.bytes / 64;
                                let offset = first * row_bytes;
                                let bytes = (last - first) * row_bytes;
                                let view = crate::shared::prefix::view(buffer, offset, bytes)?;
                                let bytes = if let Some(sizes) = &sizes {
                                    let bytes = (first..last).flat_map(|row| integer_row(&case, rank, index, segment, row,
                                        sizes[segment % sizes.len()])).collect::<Vec<_>>();
                                    library.copy_h2d(view, &bytes)?;
                                    bytes
                                } else { fill(view, end + rank * 71 + index * 17 + segment * 13)? };
                                let image = written.entry((rank, index, segment)).or_default();
                                assert_eq!(image.len(), offset);
                                image.extend(bytes);
                            }
                        }
                    }
                }
                family.commit(&mut original, start, end - start)?;
                // Keep the independent write images. Reading the source after all writes
                // would silently bless overlapping layers that overwrote each other.
                let expected_pages = written.values().cloned().collect::<Vec<_>>();
                assert_eq!(pages(&original)?, expected_pages, "independent page segment writes at {end}");
                expected.push((end, state(0)?, expected_pages));
                assert!(cache.capture(&family, kind, &tokens[..end], &original,
                    After::from_logits(&[1.0, 2.0], true))?);
                finish_store(&mut cache)?;
            }
            if let Some(sizes) = &sizes {
                // No two rows match, so a row from another format, rank, layer, page or row can't pass.
                let mut case_rows = std::collections::BTreeSet::new();
                for (&(rank, index, segment), image) in &written {
                    let rows = image.chunks_exact(sizes[segment % sizes.len()]).collect::<Vec<_>>();
                    for apart in [1, 2, 8] {
                        assert!(rows.iter().zip(rows.iter().skip(apart)).all(|(a, b)| a != b),
                            "{case} rank {rank} page {index} segment {segment}: rows {apart} apart match");
                    }
                    for row in rows {
                        assert!(case_rows.insert(row.to_vec()), "{case} rank {rank} page {index} segment {segment}");
                        if row.len() >= 128 { assert!(all_rows.insert(row[..128].to_vec()), "{case}: a row of another case"); }
                    }
                }
            }
            cache.release(&family, &original.units)?;
            cache.clear(&family)?;
            // Every former device byte is poisoned before either host restore.
            for rank in 0..ranks {
                for buffer in family.state_buffers(rank, 0)?.into_iter()
                    .chain(family.mark_buffers(rank, MarkSlot(0))?) { fill(buffer, 249)?; }
                for page in 0..family.layout().pages as u32 {
                    for buffer in family.page_buffers(rank, page, 64)? { fill(buffer, 251)?; }
                }
            }
            if sizes.is_some() {
                let (poisoned, saved) = (pages(&original)?, &expected[1].2);
                assert_eq!(poisoned.len(), saved.len(), "{case}");
                assert!(poisoned.iter().zip(saved).all(|(now, saved)| now.len() == saved.len() && now != saved),
                    "{case}: a restore that does nothing would pass");
            }
            for (end, expected_state, expected_pages) in expected {
                let hit = cache.admit(&family, &tokens[..end], end + 1, false, build(1))?;
                assert_eq!(hit.resume, end);
                assert!(hit.source.as_ref().is_some_and(|source| source.host));
                let mut restored = hit.placement;
                family.drain().map_err(boxed)?;
                assert_eq!(state(1)?, expected_state, "all {ranks} physical state/conv owners at {end}");
                assert_eq!(pages(&restored)?, expected_pages, "owned/split MLA prefix and partial tail at {end}");
                family.check_append(&restored, 1)?;
                for rank in 0..ranks {
                    for buffer in family.state_buffers(rank, 1)? { fill(buffer, 243)?; }
                    for buffer in family.page_buffers(rank, restored.units[end / 64], 64)? {
                        let row_bytes = buffer.bytes / 64;
                        fill(crate::shared::prefix::view(buffer, (end % 64) * row_bytes, row_bytes)?, 241)?;
                    }
                }
                family.commit(&mut restored, end, 1)?;
                assert_eq!(family.commit_point(&restored), end + 1);
                // Appending mutates the fork's tail and recurrent state, never
                // the snapshot's exact frontier or its private partial page.
                let again = cache.admit(&family, &tokens[..end], end + 1, false, build(0))?;
                assert_eq!(again.resume, end);
                family.drain().map_err(boxed)?;
                assert_eq!(state(0)?, expected_state);
                assert_eq!(pages(&again.placement)?, expected_pages);
                cache.release(&family, &again.placement.units)?;
                cache.release(&family, &restored.units)?;
                cache.clear(&family)?;
            }
            drop(cache);

            // Keep a full-page snapshot resident. The shared working-set policy
            // can spill only its mark; the page lease must remain identical.
            let mut cache = make_cache()?;
            let tokens = (500..564).collect::<Vec<u32>>();
            let mut original = cache.admit(&family, &tokens, 65, false, build(0))?.placement;
            for rank in 0..ranks {
                for buffer in family.state_buffers(rank, 0)? { fill(buffer, rank + 41)?; }
                for buffer in family.page_buffers(rank, original.units[0], 64)? { fill(buffer, rank + 81)?; }
            }
            family.commit(&mut original, 0, 64)?;
            let expected_state = state(0)?;
            let expected_pages = pages(&original)?;
            assert!(cache.capture(&family, SnapshotKind::Prompt, &tokens, &original,
                After::from_logits(&[3.0, 1.0], true))?);
            finish_store(&mut cache)?;
            for rank in 0..ranks {
                for buffer in family.state_buffers(rank, 0)? { fill(buffer, 247)?; }
            }
            let hit = cache.admit(&family, &tokens, 65, false, build(1))?;
            assert_eq!(hit.resume, 64);
            assert_eq!(hit.placement.units[0], original.units[0], "resident full page must not be replaced");
            family.drain().map_err(boxed)?;
            assert_eq!(state(1)?, expected_state);
            assert_eq!(pages(&hit.placement)?, expected_pages);
            family.check_append(&hit.placement, 1)?;
            cache.release(&family, &hit.placement.units)?;
            cache.release(&family, &original.units)?;
            cache.clear(&family)?;
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUTEAFD_NATIVE_LIFETIME_FIXTURE_DIR; CPU-only fake DSO"]
    fn exact_adapter_restores_both_kda_shards_and_full_partial_mla_pages() -> Result<()> {
        exact_page_adapter(false)
    }

    #[test]
    fn k31_prefix_restores_native_index_keys_scales_and_both_context_copies() -> Result<()> {
        exact_page_adapter(true)
    }

    fn exact_page_adapter(indexer: bool) -> Result<()> {
        for (attention, cache_format) in [AttentionPlacement::Layers, AttentionPlacement::Heads,
            AttentionPlacement::Context].into_iter()
            .flat_map(|attention| [cuteafd_core::MlaKvLayout::Bf16, cuteafd_core::MlaKvLayout::Fp8]
                .map(|format| (attention, format)))
            .chain([cuteafd_core::MlaKvLayout::I4m, cuteafd_core::MlaKvLayout::I4mRopeI8]
                .map(|format| (AttentionPlacement::Context, format))) {
            let fixture = if indexer { Fixture::build_for_tests()? } else { Fixture::build()? };
            let library = fixture.load()?;
            fixture.immediate_copies(&library)?;
            let mut cfg = KimiK3Config::from_hf(&cuteafd_loader_placement::plan::testing::kimi_k3_config())?;
            cfg.layers = 3;
            cfg.attention = vec![KimiAttention::Kda, KimiAttention::Mla, KimiAttention::Mla];
            cfg.dense.truncate(3);
            let mut inputs = super::super::admission::tests::inputs(&cfg);
            inputs.attention = Some(AttentionPlacement::Heads);
            if !cache_format.is_bms() { inputs.cache_format = cache_format; }
            let mut placement = super::super::admission::admit(inputs)?.placement;
            placement.pool_tokens = 256;
            placement.attention_placement = attention;
            for (layer, assignment) in placement.layers.iter_mut().enumerate() {
                if cfg.attention[layer] == KimiAttention::Mla {
                    assignment.mode = match attention {
                        AttentionPlacement::Heads => cuteafd_loader_placement::placement::LayerMode::HeadSplit,
                        AttentionPlacement::Context => cuteafd_loader_placement::placement::LayerMode::ContextSplit,
                        AttentionPlacement::Layers => cuteafd_loader_placement::placement::LayerMode::Whole {
                            gpu: (layer - 1) as u8, ffn: cuteafd_loader_placement::placement::FfnMode::Split },
                    };
                }
            }
            if indexer {
                cfg.dsa = Some(cuteafd_loader_kimi_k3::families::kimi_k3::config::KimiDsaConfig {
                    heads: 32, head_dim: 128, topk: 2048 });
            }
            let bank = |rank| -> Result<_> {
                let device = Device { library: &library, id: rank as i32 };
                let readers = (0..2).map(|_| Stream::new(device).map(Rc::new)).collect::<Result<Vec<_>>>()?;
                let kda = super::super::state::KdaLayout::new(&cfg, 2, 1, 2)?.allocate(device, readers.clone())?;
                let layout = super::super::mla::CacheLayout::new(&cfg, &placement, rank, cache_format)?;
                let mla = if let Some(plan) = layout.bms_owners(2, 1, 64, 4096, 2)? {
                    assert!(layout.allocate(device, readers.clone()).is_err());
                    layout.allocate_planned(device, readers, Some(&plan))?
                } else { layout.allocate(device, readers)? };
                Ok((Rc::new(kda), Rc::new(mla)))
            };
            let (k0, m0) = bank(0)?;
            let (k1, m1) = bank(1)?;
            let family = KimiPrefix::new(&cfg, 256, [k0, k1], [m0, m1])?;
            let read = |buffer: CuteafdDeviceBuffer| -> Result<Vec<u8>> {
                let mut bytes = vec![0; buffer.bytes];
                library.copy_d2h_quiescent(&mut bytes, buffer)?;
                Ok(bytes)
            };
            let fill = |buffer: CuteafdDeviceBuffer, seed: usize| -> Result<Vec<u8>> {
                let mut bytes = vec![0u8; buffer.bytes];
                let mut value = seed as u8;
                for byte in &mut bytes {
                    *byte = value;
                    value = value.wrapping_add(31);
                }
                library.copy_h2d(buffer, &bytes)?;
                Ok(bytes)
            };
            let boxed = |error: BoxError| anyhow::anyhow!("Kimi prefix fixture: {error}");
            let mut original = Placement { media_spans: Vec::new(), units: vec![0, 1], slot: 0, len: 0, state_len: 0 };
            if cache_format.is_bms() {
                assert_eq!(family.layout().open_page, cuteafd_core::prefix::OpenPageRows::CarriedByMark);
                assert_eq!(family.mark_segments(MarkSlot(0)).iter().map(|s| s.bytes).sum::<usize>(), family.layout().mark_bytes);
                let registered = family.snapshot_owners();
                for len in [13, 77, 128] {
                    family.bind(&mut original).map_err(boxed)?;
                    let mut restored = Placement { slot: 1, units: vec![2, 3], ..original.clone() };
                    family.bind(&mut restored).map_err(boxed)?;
                    let mut expected = Vec::new();
                    for (rank, bank) in family.0.mla.iter().enumerate() {
                        let open = bank.open.as_ref().unwrap();
                        assert_eq!(registered.iter().filter(|owner| Rc::ptr_eq(owner, open.marks.as_ref().unwrap())).count(), 1);
                        assert!(read(open.slot(0)?)?.iter().all(|&byte| byte == 0));
                        let mut bytes = fill(open.slot(0)?, rank + 3)?;
                        fill(open.slot(1)?, 222)?;
                        let rows = if rank == len / 64 % 2 { len % 64 } else { 0 };
                        for layer in bytes.chunks_exact_mut(65536) { layer[rows * 1024..].fill(0); }
                        expected.push(bytes);
                    }
                    family.commit(&mut original, 0, len)?;
                    family.capture(MarkSlot(0), &original, len).map_err(boxed)?;
                    family.restore(Some(MarkSlot(0)), &mut restored, len).map_err(boxed)?;
                    family.drain().map_err(boxed)?;
                    for (rank, bank) in family.0.mla.iter().enumerate() {
                        let open = bank.open.as_ref().unwrap();
                        assert_eq!(read(open.mark(0)?)?, expected[rank]);
                        assert_eq!(read(open.slot(1)?)?, expected[rank]);
                    }
                    family.discard(&mut restored).map_err(boxed)?;
                    family.discard(&mut original).map_err(boxed)?;
                }
                for (rank, bank) in family.0.mla.iter().enumerate() {
                    let from = rank as u32;
                    let to = from + 2;
                    for src in family.page_buffers(rank, from, 64)? { fill(src, 11)?; }
                    for dst in family.page_buffers(rank, to, 64)? { fill(dst, 199)?; }
                    family.copy_rows(TailCopy { from, to, rows: 13, owner: Some(rank as u8) }).map_err(boxed)?;
                    family.drain().map_err(boxed)?;
                    for layer in [1, 2] {
                        let src = read(bank.page(layer, rank, 64)?)?;
                        let dst = read(bank.page(layer, rank + 2, 64)?)?;
                        let stride = cache_format.record_bytes();
                        assert_eq!(src[..13 * stride], dst[..13 * stride]);
                        assert_ne!(src[13 * stride], dst[13 * stride]);
                        assert_eq!(src[64 * stride..], dst[64 * stride..]);
                        if indexer {
                            let parts = bank.page_segments(layer, rank + 2, 13)?;
                            assert_eq!((parts[2].bytes, parts[3].bytes), (13 * 128, 13 * 4));
                            for (src, dst) in bank.page_segments(layer, rank, 13)?.into_iter().zip(parts) {
                                assert_eq!(read(src)?, read(dst)?);
                            }
                        }
                    }
                }
                continue;
            }
            family.bind(&mut original).map_err(boxed)?;
            family.check_append(&original, 65)?;
            assert!(family.check_append(&original, 0).is_err());
            let mut wrong = original.clone();
            wrong.state_len = 1;
            assert!(family.check_append(&wrong, 1).is_err());
            wrong = original.clone();
            wrong.units.reverse();
            assert!(family.check_append(&wrong, 1).is_err());
            let mut expected = Vec::new();
            for rank in 0..2 {
                for (i, region) in family.state_buffers(rank, 0)?.into_iter().enumerate() {
                    expected.push(fill(region, rank * 47 + i + 11)?);
                }
                for page in 0..2 {
                    for (i, region) in family.page_buffers(rank, page, 64)?.into_iter().enumerate() {
                        fill(region, rank * 71 + i + page as usize * 17)?;
                    }
                }
            }
            family.commit(&mut original, 0, 65)?;
            assert_eq!(family.commit_point(&original), 65);
            let mut stale = original.clone();
            stale.len = 64;
            stale.state_len = 64;
            assert_eq!(family.commit_point(&stale), 0, "a later KDA frontier cannot certify an earlier prefix");
            assert!(family.capture(MarkSlot(0), &stale, 64).is_err());
            assert!(family.commit(&mut stale, 64, 1).is_err());
            assert!(family.check_append(&stale, 1).is_err());
            family.check_append(&original, 1)?;
            let before = fixture.events()?.len();
            family.capture(MarkSlot(0), &original, 65).map_err(boxed)?;
            let events = fixture.events()?;
            assert!(!events[before..].contains('S'), "capture must use event joins, not compute drains");
            // Per rank, one wait before and one after the copies for each reader: two lanes, on both GPUs for split pages (#1231).
            let joins = if family.layout().page_owners == cuteafd_engine::prefix::PageOwners::Parity { 16 } else { 8 };
            assert_eq!(events[before..].matches('W').count(), joins);
            assert!(family.capture(MarkSlot(0), &original, 64).is_err());
            assert!(family.capture(MarkSlot(1), &original, 65).is_err());
            for rank in 0..2 {
                for region in family.state_buffers(rank, 0)? { fill(region, 222)?; }
                for page in 2..4 {
                    for region in family.page_buffers(rank, page, 64)? { fill(region, 199)?; }
                }
            }
            for (from, to, rows) in [(0, 2, 64), (1, 3, 1)] {
                family.copy_rows(TailCopy { from, to, rows, owner: family.page_device(from) }).map_err(boxed)?;
                for rank in 0..2 {
                    let partial = family.page_buffers(rank, to, rows)?;
                    for ((src, dst), live) in family.page_buffers(rank, from, 64)?.into_iter()
                        .zip(family.page_buffers(rank, to, 64)?).zip(partial) {
                        let source = read(src)?;
                        let destination = read(dst)?;
                        let copied = live.bytes;
                        assert_eq!(source[..copied], destination[..copied]);
                        if rows == 1 {
                            let sentinel = (0..dst.bytes).map(|i| (i.wrapping_mul(31) + 199) as u8).collect::<Vec<_>>();
                            assert_eq!(destination[copied..], sentinel[copied..]);
                        }
                    }
                }
            }
            let mut restored = Placement { media_spans: Vec::new(), units: vec![2, 3], slot: 1, len: 0, state_len: 0 };
            family.bind(&mut restored).map_err(boxed)?;
            assert!(family.restore(None, &mut restored, 65).is_err());
            family.restore(Some(MarkSlot(0)), &mut restored, 65).map_err(boxed)?;
            let before = fixture.events()?.len();
            family.drain().map_err(boxed)?;
            let events = fixture.events()?;
            assert_eq!(events[before..].matches('W').count(), joins,
                "page release must join every exact reader even without a pending capture");
            assert_eq!(events[before..].matches('S').count(), 2);
            let actual = (0..2).flat_map(|rank| family.state_buffers(rank, 1).unwrap()).map(read).collect::<Result<Vec<_>>>()?;
            assert_eq!(actual, expected, "both KDA state and convolution shards must restore byte-exactly");
            assert_eq!(family.commit_point(&restored), 65);
            for rank in 0..2 {
                for (from, to, rows) in [(0, 2, 64), (1, 3, 1)] {
                    let original = family.page_buffers(rank, from, rows)?;
                    let restored = family.page_buffers(rank, to, rows)?;
                    assert_eq!(original.len(), restored.len());
                    for (expected, actual) in original.into_iter().zip(restored) {
                        assert_eq!(read(expected)?, read(actual)?, "rank {rank}: restored MLA/index keys/scales");
                    }
                    if attention == AttentionPlacement::Context && from as usize % 2 != rank {
                        assert!(family.page_buffers(rank, from, rows)?.is_empty(), "peer index half must not be restored here");
                    }
                }
            }
            assert_eq!(family.page_segments(0).iter().map(|range| range.bytes).sum::<usize>(), family.layout().page_bytes);
            assert_eq!(family.mark_segments(MarkSlot(0)).iter().map(|range| range.bytes).sum::<usize>(), family.layout().mark_bytes);
            let copies = if attention == AttentionPlacement::Heads { 4 } else { 2 };
            let index_copies = copies;
            assert_eq!(family.layout().page_bytes, copies * 64 * cache_format.record_bytes()
                + if indexer { index_copies * 8448 } else { 0 });
            let identity = family.record_format();
            assert_eq!(identity.split, match attention {
                AttentionPlacement::Heads => cuteafd_core::KvSplit::Heads { ranks: 2 },
                AttentionPlacement::Context => cuteafd_core::KvSplit::Tokens { ranks: 2 },
                _ => cuteafd_core::KvSplit::Layers { ranks: 2 },
            });
            assert_eq!(identity.kv.record_bytes(), Some(cache_format.record_bytes()));
            if indexer {
                assert!(identity.schema.starts_with("kimi_k31_"));
                for rank in 0..2 {
                    let segments = family.page_buffers(rank, 0, 1)?;
                    let index_layers = match attention {
                        AttentionPlacement::Layers => 1,
                        AttentionPlacement::Context if rank == 1 => 0,
                        _ => 2,
                    };
                    assert_eq!(segments.iter().filter(|segment| segment.bytes == 128).count(), index_layers);
                    assert_eq!(segments.iter().filter(|segment| segment.bytes == 4).count(), index_layers);
                }
            }
            fixture.configure_pack(&library, 1, 0)?;
            let before = fixture.events()?.len();
            assert!(family.capture(MarkSlot(0), &original, 65).is_err());
            let events = fixture.events()?;
            assert!(!events[before..].contains('S'));
            assert_eq!(events[before..].matches('W').count(), joins / 2,
                "a failed copy must still order its queued work before every consumer");
            fixture.configure_pack(&library, 0, 0)?;
            family.drain().map_err(boxed)?;
            // Shared scheduler releases pages before recycling its recurrent slot.
            family.bind(&mut original).map_err(boxed)?;
            assert_eq!(family.commit_point(&original), 0);
            family.discard(&mut restored).map_err(boxed)?;
            assert_eq!(family.commit_point(&restored), 0);
        }
        Ok(())
    }

    /// #2342: a restore that fails after the engine bound the placement rolls the
    /// slot back and cold-binds; the fallback's state and page rows then match a
    /// plain cold prefill of the same prompt byte for byte.
    #[test]
    fn failed_restore_fallback_matches_a_plain_cold_prefill() -> Result<()> {
        use crate::shared::prefix::CudaCopyEngine;
        use cuteafd_engine::prefix::{After, PrefixCache, PrefixConfig, SnapshotKind};
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        let context = 8192usize;
        let mut cfg = KimiK3Config::from_hf(&cuteafd_loader_placement::plan::testing::kimi_k3_config())?;
        cfg.layers = 3;
        cfg.attention = vec![KimiAttention::Kda, KimiAttention::Mla, KimiAttention::Mla];
        cfg.dense.truncate(3);
        let mut inputs = super::super::admission::tests::inputs(&cfg);
        inputs.attention = Some(AttentionPlacement::Layers);
        inputs.cache_format = cuteafd_core::MlaKvLayout::Bf16;
        inputs.serving_context = cuteafd_loader_placement::placement::planner::Context::pinned(context as u64);
        let unit = cuteafd_loader_kimi_k3::families::kimi_k3::allocation::prefill_shape_with(
            inputs.rows, inputs.waves, inputs.unit_rows)?.unit_rows as usize;
        for layouts in &mut inputs.lane_layouts {
            for layout in layouts {
                *layout = super::super::device::LaneLayout::new(
                    &KimiK3Config::from_hf(&cuteafd_loader_placement::plan::testing::kimi_k3_config())?,
                    inputs.rows, unit, context, super::super::device::NativeScratch { kda: 1024, mla: [512, 0, 1024] })?;
            }
        }
        let mut placement = super::super::admission::admit(inputs)?.placement;
        placement.pool_tokens = 512;
        for layer in &mut placement.layers {
            layer.mode = cuteafd_loader_placement::placement::LayerMode::Whole { gpu: 0,
                ffn: cuteafd_loader_placement::placement::FfnMode::Owner };
        }
        let device = Device { library: &library, id: 0 };
        let readers = (0..2).map(|_| Stream::new(device).map(Rc::new)).collect::<Result<Vec<_>>>()?;
        let kda = super::super::state::KdaLayout::for_ranks(&cfg, 3, 1, 2, 1)?
            .allocate(device, readers.clone())?;
        let mla = super::super::mla::CacheLayout::for_ranks(&cfg, &placement, 0,
            cuteafd_core::MlaKvLayout::Bf16, 1)?.allocate(device, readers)?;
        let family = KimiPrefix::from_ranks(&cfg, context, vec![Rc::new(kda)], vec![Rc::new(mla)])?;
        let mut cache = PrefixCache::<CudaCopyEngine<'_>, SnapshotMeta>::new(family.layout(),
            PrefixConfig { entries: 8, mark_slots: family.slots(), keep_logits: true, min_tokens: 1 },
            None)?;
        let tokens = (100..165).collect::<Vec<u32>>();
        let build = |slot: usize| move |units| Placement { media_spans: Vec::new(), units, slot, len: 0, state_len: 0 };
        let mut source = cache.admit(&family, &tokens, 192, false, build(0))?.placement;
        prefill(&library, &family, &mut source, &tokens, 0x37)?;
        assert!(cache.capture(&family, SnapshotKind::Prompt, &tokens, &source,
            After::from_logits(&[1.0, 2.0], true))?);
        cache.release(&family, &source.units)?;

        // The restore attempt binds slot 1 with one unit short, so the family's
        // restore rejects the frontier after the engine already bound the slot.
        let builds = std::cell::Cell::new(0);
        let mut fallback = cache.admit(&family, &tokens, 192, false, |mut units| {
            if builds.replace(builds.get() + 1) == 0 { units.truncate(1); }
            Placement { media_spans: Vec::new(), units, slot: 1, len: 0, state_len: 0 }
        })?;
        assert_eq!((fallback.resume, cache.stats().restore_failures, builds.get()), (0, 1, 2));
        assert_eq!((fallback.placement.len, fallback.placement.state_len), (0, 0));
        let mut cold = cache.admit_cold(&family, tokens.len(), 192, build(2))?;
        prefill(&library, &family, &mut fallback.placement, &tokens, 0x37)?;
        prefill(&library, &family, &mut cold.placement, &tokens, 0x37)?;
        assert_eq!(family.live_digest(&fallback.placement)?, family.live_digest(&cold.placement)?,
            "the cold fallback must reach the state and rows of a plain cold prefill");
        cache.release(&family, &fallback.placement.units)?;
        cache.release(&family, &cold.placement.units)?;
        Ok(())
    }

    /// The prefill a family would run from `placement.len`: rows from that frontier
    /// onward, then the recurrent state the whole prompt reaches.
    fn prefill(library: &cuteafd_ffi::NativeLibrary, family: &KimiPrefix<'_>,
        placement: &mut Placement, tokens: &[u32], seed: u8) -> Result<()> {
        let start = placement.len;
        for (index, &page) in placement.units.iter().enumerate() {
            let first = index * cuteafd_ffi::MLA_PAGE_ROWS;
            if first >= tokens.len() || first + cuteafd_ffi::MLA_PAGE_ROWS <= start { continue; }
            let row_first = start.saturating_sub(first);
            let rows = (first + cuteafd_ffi::MLA_PAGE_ROWS).min(tokens.len()) - first - row_first;
            if rows == 0 { continue; }
            for buffer in family.page_buffers(0, page, cuteafd_ffi::MLA_PAGE_ROWS)? {
                let row_bytes = buffer.bytes / cuteafd_ffi::MLA_PAGE_ROWS;
                let bytes = (0..rows * row_bytes).map(|i|
                    seed.wrapping_add(((first + row_first) * 31 + i) as u8)).collect::<Vec<_>>();
                library.copy_h2d(crate::shared::prefix::view(buffer, row_first * row_bytes,
                    rows * row_bytes)?, &bytes)?;
            }
        }
        for (layer, buffer) in family.state_buffers(0, placement.slot)?.into_iter().enumerate() {
            library.copy_h2d(buffer, &vec![seed.wrapping_add(layer as u8); buffer.bytes])?;
        }
        family.commit(placement, start, tokens.len() - start)?;
        Ok(())
    }
}
