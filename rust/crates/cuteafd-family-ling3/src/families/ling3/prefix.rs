//! Exact KDA frontiers and placement-owned MLA pages on the shared prefix cache.
//!
//! A snapshot is every rank's KDA recurrent state and three conv tails of the
//! request slot plus the committed BF16 rows of each open BMS page (a
//! positional mark), alongside the MLA pages. KDA state belongs to
//! its exact frontier, so reuse is exact ([`ReuseRule::EXACT`]): no partial
//! replay. On a pair the KDA mark is head-split and every MLA layer's pages
//! live only on its `cache::mla_owner`; the byte geometry is the loader's
//! `cache::rank_geometry`, checked at construction.
use super::{media::Positions, mtp::MtpPages, state::{KdaBank, MlaBank, PageLayout, StateLayout}};
use crate::shared::{
    memory::device::Allocation,
    prefix::{cuda_copy::range, view, HostCopyEngine, PrefixArgs, PrefixCopies, Reader, Toggle},
    qwen::scheduler,
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{prefix::OpenPageRows, KvRecords, KvSplit, PrefixIdentity};
use cuteafd_engine::media::{RequestMedia, round_frontier};
use cuteafd_engine::prefix::{BoxError, DraftPageAttachment, DraftPageId, FamilyLayout, MarkSlot, MarkStore, PrefixCache,
    PrefixConfig, PrefixFamily, ReuseRule, TailCopy};
use cuteafd_ffi::CuteafdDeviceBuffer;
use cuteafd_hostcache::copy::DeviceRange;
use cuteafd_loader_ling3::{families::ling3::cache, families::ling3::cache::KdaState, families::ling3::Ling3Config};
use std::rc::Rc;

const PAGE_ROWS: usize = cache::PAGE_ROWS as usize;

/// One request's pages, committed rows, KDA state slot and media spans.
#[derive(Debug, Clone, Default)]
pub struct Placement {
    pub slot: usize,
    pub pages: Vec<u32>,
    pub len: usize,
    pub(super) images: Option<Box<BoundImages>>,
}

/// The shared prefix cache restores pages, never image coordinates. Rebind
/// the complete request after restore so skipped images still shift decode.
#[derive(Clone, Debug)]
pub(super) struct BoundImages {
    pub positions: Positions,
    pub media: RequestMedia,
}

impl Placement {
    pub(super) fn bind(&mut self, positions: Positions, media: RequestMedia, prompt: usize, resume: usize)
        -> Result<()> {
        ensure!(self.len == resume && resume <= prompt && prompt == media.prompt_len()
            && round_frontier(resume, media.spans()) == resume && media.ready(resume, prompt)
            && positions.matches(&media), "Ling prefix bind frontier or media mismatch");
        self.images = (!media.spans().is_empty()).then(|| Box::new(BoundImages { positions, media }));
        Ok(())
    }
}

impl scheduler::Placement for Placement {
    fn len(&self) -> usize { self.len }
    fn set_len(&mut self, len: usize) { self.len = len; }
    fn units(&self) -> &[u32] { &self.pages }
    fn slot(&self) -> i32 { self.slot as i32 }
    fn spans(&self) -> &[cuteafd_core::MediaSpan] { self.images.as_ref().map_or(&[], |i| i.media.spans()) }
}

/// The snapshot geometry of one launch's rank layouts, checked against the loader.
/// `rope` is [`super::rope::Rope::identity`]: YaRN snapshots name their `(factor, mscale)`.
pub fn family_layout(cfg: &Ling3Config, state: KdaState, rope: Option<[u64; 2]>,
    ranks: &[(&StateLayout, &PageLayout)]) -> Result<(FamilyLayout, PrefixIdentity)> {
    let (first_state, first_pages) = *ranks.first().context("Ling prefix has no rank owners")?;
    let (record, pages, marks) = (first_pages.record(), first_pages.pages(), first_state.marks());
    ensure!(matches!(ranks.len(), 1 | 2) && ranks.iter().all(|(s, p)| p.record() == record && p.pages() == pages
        && s.marks() == marks && s.slots() == first_state.slots() && s.kda().state == state),
        "Ling prefix rank owners differ in records, pages, marks, slots or state precision");
    let (mut page_bytes, mut mark_bytes) = (0, 0);
    for (rank, (kda, mla)) in ranks.iter().enumerate() {
        let planned = cache::rank_geometry(cfg, rank, ranks.len(), record, state, kda.decode_rows() as u64)?;
        let retained = kda.mark_bytes()?.checked_add(mla.open_mark_bytes()?).context("Ling prefix mark overflow")?;
        ensure!(mla.page_bytes() as u64 == planned.persistent_unit_bytes
            && retained as u64 == planned.retained_mark_bytes,
            "Ling rank {rank} prefix owners differ from the planned cache geometry");
        page_bytes += mla.page_bytes();
        mark_bytes += retained;
    }
    let layout = FamilyLayout { open_page: OpenPageRows::of(record.is_bms(), marks > 0), page_rows: PAGE_ROWS, pages,
        page_bytes, mark_bytes, draft_bytes: 0, draft_page_bytes: 0, rule: ReuseRule::EXACT,
        mark_store: MarkStore::Arena, page_owners: Default::default() };
    let schema = match state { KdaState::F32 => "ling3_kda_f32_v1", KdaState::Bf16 => "ling3_kda_bf16_v1" };
    let split = if ranks.len() == 1 { KvSplit::Whole } else { KvSplit::Layers { ranks: ranks.len() } };
    let identity = PrefixIdentity::new(schema, KvRecords::Mla { layout: record, latent: cfg.kv_lora_rank,
        rope: cfg.qk_rope_dim }).with_split(split);
    let identity = match rope { Some(parts) => identity.with_geometry(&parts), None => identity };
    Ok((layout, identity))
}

/// Validate the complete cache geometry before binding CUDA copy streams.
/// Even with retention off, the scheduler needs the MLA pool and its identity.
struct PrefixPlan {
    layout: FamilyLayout,
    identity: PrefixIdentity,
    config: PrefixConfig,
}

impl PrefixPlan {
    fn new(cfg: &Ling3Config, context: usize, rope: Option<[u64; 2]>, ranks: &[(&StateLayout, &PageLayout)],
        readers: usize, args: &PrefixArgs) -> Result<Self> {
        ensure!(args.prefix_partial == Toggle::Off, "Ling restores exact KDA frontiers only");
        ensure!(readers == ranks.len() && context > 0, "Ling prefix rank owners and readers differ");
        let state = ranks.first().context("Ling prefix has no rank owners")?.0;
        let (layout, identity) = family_layout(cfg, state.kda().state, rope, ranks)?;
        let entries = args.prefix_cache_entries;
        let mark_slots = state.marks();
        ensure!(entries == 0 || (layout.mark_bytes > 0 && mark_slots > 0), "Ling prefix needs retained marks");
        let config = PrefixConfig { entries, mark_slots, keep_logits: true, min_tokens: args.prefix_cache_min_tokens };
        Ok(Self { layout, identity, config })
    }
}

/// Every rank's KDA and MLA owners; the copy streams fence each rank's readers.
pub struct LingPrefix<'a> {
    kda_layers: Vec<usize>,
    /// The native NextN drafter's pages, captured and restored beside the target's.
    mtp: Option<Rc<MtpPages<'a>>>,
    kda: Vec<Rc<KdaBank<'a>>>,
    mla: Vec<Rc<MlaBank<'a>>>,
    context: usize,
    layout: FamilyLayout,
    identity: PrefixIdentity,
    copies: PrefixCopies<'a>,
}

impl<'a> LingPrefix<'a> {
    fn mtp(&self) -> Result<&MtpPages<'a>, BoxError> { Ok(self.mtp.as_deref().ok_or("Ling prefix has no NextN drafter")?) }

    pub fn mark_slots(&self) -> usize { self.kda[0].layout().marks() }

    /// The shared cache over these owners (Ergo's flow): exact frontiers only.
    #[allow(clippy::too_many_arguments)]
    pub fn create_cache(cfg: &Ling3Config, context: usize, rope: Option<[u64; 2]>, kda: Vec<Rc<KdaBank<'a>>>,
        mla: Vec<Rc<MlaBank<'a>>>, readers: Vec<Vec<Reader>>, mtp: Option<Rc<MtpPages<'a>>>, args: &PrefixArgs,
        lanes: usize, admitted_host_bytes: u64) -> Result<(Self, PrefixCache<HostCopyEngine<'a>, ()>)> {
        ensure!(kda.len() == mla.len(), "Ling prefix KDA and MLA rank counts differ");
        let layouts = kda.iter().zip(&mla).map(|(k, m)| (k.layout(), m.layout())).collect::<Vec<_>>();
        let PrefixPlan { mut layout, mut identity, config } =
            PrefixPlan::new(cfg, context, rope, &layouts, readers.len(), args)?;
        if kda[0].layout().marks() > 0 {
            for bank in &mla {
                if bank.layout().open_mark_bytes()? > 0 {
                    bank.open_mark(kda[0].layout().marks() - 1)?;
                }
            }
        }
        if let Some(mtp) = &mtp {
            ensure!(!mla[0].layout().record().is_bms(), "Ling BMS does not support NextN");
            ensure!(mtp.pages() == layout.pages, "Ling MTP pages differ from the target pool");
            layout.draft_page_bytes = mtp.page_bytes();
            identity = identity.with_draft(Some(mtp.draft_records(cfg)));
        }
        let library = kda[0].stream.device.library;
        let copies = PrefixCopies::new(library, readers)?;
        let family = Self { kda_layers: cfg.kda_layers(), mtp, kda, mla, context, layout, identity, copies };
        let mut admitted = args.clone();
        admitted.host_cache_bytes = crate::shared::prefix::HostBudget::Bytes(admitted_host_bytes);
        let host = admitted.resolve_host_config(family.layout, context, lanes)?
            .map(|config| HostCopyEngine::registered_owned(library, family.snapshot_owners()).map(|copy| (config, copy)))
            .transpose()?;
        let host_bytes = host.as_ref().map_or(0, |(config, _)| config.bytes);
        let cache = PrefixCache::new(family.layout, config, host)?;
        let tokens = (family.layout.pages * family.layout.page_rows) as u64;
        cuteafd_bench::context::set_kv(tokens, Some(tokens), family.layout.pages as u64, &family.identity.to_string(),
            host_bytes);
        Ok((family, cache))
    }

    fn snapshot_owners(&self) -> Vec<Rc<Allocation<'a>>> {
        self.mla.iter().flat_map(|bank| bank.owners()).chain(self.kda.iter().filter_map(|bank| bank.mark_owner()))
            .chain(self.mtp.iter().map(|mtp| mtp.owner())).collect()
    }

    fn validate(&self, placement: &Placement, len: usize) -> Result<()> {
        ensure!(placement.slot < self.kda[0].layout().slots() && len <= self.context
            && len.div_ceil(PAGE_ROWS) <= placement.pages.len(), "Ling prefix slot, context or pages");
        let mut unique = std::collections::BTreeSet::new();
        ensure!(placement.pages.iter().all(|&page| (page as usize) < self.layout.pages && unique.insert(page)),
            "Ling prefix pages outside the pool or repeated");
        Ok(())
    }

    fn state_buffers(&self, rank: usize, slot: usize) -> Result<Vec<CuteafdDeviceBuffer>> {
        let mut buffers = Vec::with_capacity(2 * self.kda_layers.len());
        for &layer in &self.kda_layers { buffers.extend(self.kda[rank].slot(layer, slot)?); }
        Ok(buffers)
    }

    fn kda_mark_buffers(&self, rank: usize, mark: MarkSlot) -> Result<Vec<CuteafdDeviceBuffer>> {
        let mut buffers = Vec::with_capacity(2 * self.kda_layers.len());
        for &layer in &self.kda_layers { buffers.extend(self.kda[rank].mark(layer, mark.0 as usize)?); }
        Ok(buffers)
    }

    fn mark_buffers(&self, rank: usize, mark: MarkSlot) -> Result<Vec<CuteafdDeviceBuffer>> {
        let mut buffers = self.kda_mark_buffers(rank, mark)?;
        if self.mla[rank].layout().open_mark_bytes()? > 0 {
            buffers.push(self.mla[rank].open_mark(mark.0 as usize)?);
        }
        Ok(buffers)
    }

    /// The header plane follows all records even when a fork copies a short tail.
    fn page_buffers(&self, rank: usize, page: u32, rows: usize) -> Result<Vec<CuteafdDeviceBuffer>> {
        let bank = &self.mla[rank];
        let record = bank.layout().record();
        if rows == PAGE_ROWS || !record.is_bms() {
            return bank.layout().owned_layers().map(|layer| bank.page(layer, page as usize, rows)).collect();
        }
        let mut buffers = Vec::new();
        for layer in bank.layout().owned_layers() {
            buffers.extend(bank.open_records(layer, page as usize, rows)?);
        }
        Ok(buffers)
    }

    fn move_mark(&self, mark: MarkSlot, slot: usize, len: usize, capture: bool) -> Result<()> {
        ensure!((mark.0 as usize) < self.mark_slots(), "Ling prefix mark outside the arena");
        let mut copies = Vec::new();
        for rank in 0..self.kda.len() {
            for (live, saved) in self.state_buffers(rank, slot)?.into_iter().zip(self.kda_mark_buffers(rank, mark)?) {
                copies.push(if capture { (rank, saved, live) } else { (rank, live, saved) });
            }
        }
        // SAFETY: both views are retained by these banks through drain, and the
        // copy streams are ordered against every reader of each rank.
        unsafe { self.copies.copy_d2d(&copies)? };
        // Staging is layer-major, marks are mark-major. Copy one layer at a time
        // so stale rows are cleared in the saved mark, never in the live request.
        for (rank, bank) in self.mla.iter().enumerate() {
            if bank.layout().open_mark_bytes()? == 0 { continue; }
            let saved = bank.open_mark(mark.0 as usize)?;
            let segment = cuteafd_core::BmsMarkSegment { layers: 1, channels: cuteafd_core::KV_BMS_MLA_CHANNELS };
            let bytes = segment.bytes();
            for (ordinal, layer) in bank.layout().owned_layers().enumerate() {
                let binding = bank.bms_binding(layer, None)?;
                ensure!(slot < binding.slots && binding.slot_stride == (bytes / 2) as i64,
                    "Ling BMS staging differs from prefix mark");
                let live = view(binding.staging, slot * bytes, bytes)?;
                let retained = view(saved, ordinal * bytes, bytes)?;
                // SAFETY: the rank bank owns both views through drain. PrefixCopies
                // orders the capture or restore against every lane reader.
                unsafe { crate::shared::bms_kernels::copy_open_page(&self.copies,
                    self.kda[rank].stream.device.library, rank, segment, live, retained, len, capture)? };
            }
        }
        Ok(())
    }
}

impl PrefixFamily for LingPrefix<'_> {
    type Placement = Placement;
    fn record_format(&self) -> PrefixIdentity { self.identity }
    fn layout(&self) -> FamilyLayout { self.layout }
    fn kv_tier_spec(&self) -> cuteafd_engine::prefix::FamilyKvTierSpec {
        cuteafd_engine::prefix::FamilyKvTierSpec::unsupported(
            "ling3",
            cuteafd_engine::prefix::KvTierPageKind::MlaHybridWithMarks,
            true,
            self.layout.mark_bytes > 0,
            self.layout.page_owners == cuteafd_engine::prefix::PageOwners::Parity,
            self.layout.draft_bytes > 0 || self.layout.draft_page_bytes > 0,
            "ling3 carries positional KDA recurrent and conv-tail marks (and optional pooled draft pages / BMS marks); vaulted mark and draft payloads are not yet implemented (#1521)",
        )
    }
    fn draft_demand(&self, placement: &Placement) -> Option<cuteafd_engine::reserve::DraftDemand> {
        self.mtp.as_ref()?.table().reservation(placement.slot)
    }
    fn draft_reservable(&self) -> Option<usize> { self.mtp.as_ref().map(|mtp| mtp.table().reservable()) }
    fn draft_lifetime_rows(&self) -> Option<usize> { self.mtp.as_ref().map(|mtp| mtp.table().lifetime_rows()) }
    fn draft_admission(&self, origin: usize) -> Option<cuteafd_engine::reserve::DraftDemand> {
        self.mtp.as_ref().map(|mtp| mtp.table().admission(origin))
    }
    fn quarantine_draft_pages(&self, placement: &Placement) {
        if let Some(mtp) = &self.mtp {
            // A slot without a binding has no pages to keep.
            let _ = mtp.table().quarantine(placement.slot);
        }
    }
    fn admit_draft_pages(&self, placement: &mut Placement, capacity: usize) -> Result<(), BoxError> {
        if let Some(mtp) = &self.mtp { mtp.table().admit(placement.slot, capacity)?; }
        Ok(())
    }
    fn draft_pages_valid(&self, attachment: &DraftPageAttachment) -> bool {
        self.mtp.as_ref().is_some_and(|mtp| mtp.table().valid(attachment))
    }
    fn draft_pages_revocable(&self, attachment: &DraftPageAttachment) -> bool {
        self.mtp.as_ref().is_some_and(|mtp| mtp.table().revocable(attachment))
    }
    fn retain_draft_pages(&self, attachment: &DraftPageAttachment) -> Result<(), BoxError> {
        Ok(self.mtp()?.table().retain(attachment)?)
    }
    /// The NextN cache at the exact frontier: its pending row's page is copied, since the row's
    /// record is written after the capture, once its next token exists.
    fn capture_draft_pages(&self, placement: &Placement, len: usize) -> Result<Option<DraftPageAttachment>, BoxError> {
        match &self.mtp {
            Some(mtp) => Ok(Some(mtp.capture(placement.slot, len)?)),
            None => Ok(None),
        }
    }
    fn release_draft_pages(&self, attachment: &DraftPageAttachment) -> Result<(), BoxError> {
        Ok(self.mtp()?.release(attachment)?)
    }
    fn restore_draft_pages(&self, attachment: Option<&DraftPageAttachment>, placement: &mut Placement,
        frontier: usize) -> Result<(), BoxError> {
        let Some(mtp) = &self.mtp else {
            return if attachment.is_some() { Err("Ling prefix has no NextN drafter".into()) } else { Ok(()) };
        };
        match attachment {
            Some(saved) => mtp.restore(placement.slot, saved, frontier)?,
            None if frontier == 0 => mtp.reset(placement.slot)?,
            None => return Err("Ling native MTP restores exact NextN attachments only".into()),
        }
        Ok(())
    }
    fn promote_draft_pages(&self, saved: &DraftPageAttachment) -> Result<DraftPageAttachment, BoxError> {
        Ok(self.mtp()?.table().promote(saved)?)
    }
    fn draft_page_segments(&self, page: DraftPageId) -> Vec<DeviceRange> {
        self.mtp.as_ref().and_then(|mtp| mtp.segments(page).ok()).unwrap_or_default()
    }
    fn pages<'p>(&self, placement: &'p Placement) -> &'p [u32] { &placement.pages }
    fn extend_pages(&self, placement: &mut Placement, pages: &[u32]) -> Result<(), BoxError> {
        let mut grown = placement.clone();
        grown.pages.extend_from_slice(pages);
        self.validate(&grown, placement.len)?;
        placement.pages = grown.pages;
        Ok(())
    }
    fn commit_point(&self, placement: &Placement) -> usize { placement.len }
    fn placement_slot(&self, placement: &Placement) -> Option<usize> { Some(placement.slot) }
    /// NextN must be empty before admission reserves growth. KDA is initialized later:
    /// restore overwrites the entire slot, or the first upload at frontier zero clears
    /// it on each rank's lane stream before any layer reads it. Empty slots cannot be captured.
    fn bind(&self, placement: &mut Placement) -> Result<(), BoxError> {
        self.validate(placement, 0)?;
        if let Some(mtp) = &self.mtp { mtp.reset(placement.slot)?; }
        placement.len = 0;
        Ok(())
    }
    fn discard(&self, placement: &mut Placement) -> Result<(), BoxError> {
        // A failed admission rolls back here without the scheduler's cancel: the NextN binding
        // a restore or reset installed is released (after its drain) with the target frontier.
        if let Some(mtp) = &self.mtp { mtp.discard(placement.slot)?; }
        placement.len = 0;
        Ok(())
    }
    fn capture(&self, mark: MarkSlot, placement: &Placement, len: usize) -> Result<(), BoxError> {
        self.validate(placement, len)?;
        if len == 0 || len != placement.len {
            return Err("Ling prefix capture requires the exact committed frontier".into());
        }
        Ok(self.move_mark(mark, placement.slot, len, true)?)
    }
    fn restore(&self, mark: Option<MarkSlot>, placement: &mut Placement, len: usize) -> Result<(), BoxError> {
        self.validate(placement, len)?;
        match mark {
            Some(mark) => self.move_mark(mark, placement.slot, len, false)?,
            None if len == 0 => {}
            None => return Err("Ling prefix restores exact KDA marks only".into()),
        }
        placement.len = len;
        Ok(())
    }
    fn copy_rows(&self, copy: TailCopy) -> Result<(), BoxError> {
        if copy.from == copy.to || copy.owner.is_some() {
            return Err("Ling prefix copies rows between distinct uniform pages".into());
        }
        let mut copies = Vec::new();
        for rank in 0..self.mla.len() {
            let pairs = self.page_buffers(rank, copy.from, copy.rows)?.into_iter()
                .zip(self.page_buffers(rank, copy.to, copy.rows)?);
            copies.extend(pairs.map(|(source, destination)| (rank, destination, source)));
        }
        // SAFETY: the shared pool retains the source and private destination through drain.
        Ok(unsafe { self.copies.copy_d2d(&copies) }?)
    }
    fn drain(&self) -> Result<(), BoxError> { Ok(self.copies.drain()?) }
    fn page_segments(&self, page: u32) -> Vec<DeviceRange> {
        (0..self.mla.len()).flat_map(|rank| self.page_buffers(rank, page, PAGE_ROWS).unwrap_or_default())
            .map(range).collect()
    }
    fn mark_segments(&self, mark: MarkSlot) -> Vec<DeviceRange> {
        (0..self.kda.len()).flat_map(|rank| self.mark_buffers(rank, mark).unwrap_or_default()).map(range).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_core::MlaKvLayout;

    fn cfg() -> Ling3Config { super::super::options::tests::config() }

    /// The cache's rollback of a failed admission reaches only `discard` (the scheduler frees
    /// the slot without `cancel`): it must release the NextN binding a restore or reset
    /// installed, through the drained `MtpPages::discard`, not only the target frontier.
    #[test]
    fn rollback_discard_releases_the_nextn_binding() {
        let source = include_str!("prefix.rs");
        let discard = source.split("    fn discard(&self, placement: &mut Placement)").nth(1).unwrap()
            .split("\n    fn ").next().unwrap();
        let release = discard.find("mtp.discard(placement.slot)").expect("discard releases the NextN binding");
        assert!(release < discard.find("placement.len = 0").unwrap());
        let pages = include_str!("mtp.rs");
        let mtp_discard = pages.split("pub fn discard(&self, slot: usize)").nth(1).unwrap().lines().next().unwrap();
        assert!(mtp_discard.contains("self.cache.discard(slot)"), "the drained, quarantining discard: {mtp_discard}");
    }

    /// The cache reserves a cold request's NextN growth right after `bind`, so `bind` must have
    /// given the slot its empty NextN cache.
    #[test]
    fn bind_starts_an_empty_nextn_cache() {
        let source = include_str!("prefix.rs");
        let bind = source.split("    fn bind(&self, placement: &mut Placement)").nth(1).unwrap()
            .split("\n    }\n").next().unwrap();
        assert!(bind.contains("mtp.reset(placement.slot)"), "{bind}");
    }

    fn layouts(cfg: &Ling3Config, ranks: usize, record: MlaKvLayout, state: KdaState, rows: usize)
        -> Result<Vec<(StateLayout, PageLayout)>> {
        (0..ranks).map(|rank| Ok((StateLayout::new(cfg, ranks, state, 16, 4, rows, true)?,
            PageLayout::new(cfg, rank, ranks, record, 32)?))).collect()
    }

    #[test]
    fn bms_marks_restore_only_committed_rows_across_slots_and_fork_tail_headers() -> Result<()> {
        use super::super::scheduler::Shape;
        use crate::shared::memory::device::{Device, Stream};
        let mut cfg = cfg();
        cfg.layers = 16;
        cfg.heads = 2;
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        let device = Device { library: &library, id: 0 };
        let stream = Rc::new(Stream::new(device)?);
        let state = StateLayout::new(&cfg, 1, KdaState::F32, 2, 2, 64, false)?;
        let kda = Rc::new(state.allocate(0, device, vec![stream.clone()])?);
        for record in [MlaKvLayout::I4m, MlaKvLayout::I4mRopeI8] {
            let shape = Shape { bms_restore: None, record, unit_rows: 64, waves: 1, slots: 2, context: 192,
                decode_rows: 64, mtp: 0, host_prefix_bytes: 0, kda_state: KdaState::F32, rope: None };
            let plan = PageLayout::new(&cfg, 0, 1, record, 3)?;
            let (layout, identity) = family_layout(&cfg, KdaState::F32, None, &[(&state, &plan)])?;
            let bank = Rc::new(plan.allocate(0, device, shape, state.marks())?);
            let family = LingPrefix { kda_layers: cfg.kda_layers(), mtp: None, kda: vec![kda.clone()],
                mla: vec![bank.clone()], context: 192, layout, identity,
                copies: PrefixCopies::new(&library, vec![vec![Reader { device: 0, stream: stream.raw }]])? };
            assert_eq!(layout.open_page, OpenPageRows::CarriedByMark);
            assert_eq!(family.mark_segments(MarkSlot(1)).iter().map(|v| v.bytes).sum::<usize>(), layout.mark_bytes);
            assert!(bank.open_mark(2).is_err());
            let layers = plan.owned_layers().collect::<Vec<_>>();
            assert_eq!(layers.len(), 2);
            let bytes = 64 * 512 * 2;
            for &layer in &layers {
                let staging = bank.bms_binding(layer, None)?.staging;
                let data = (0..bytes).map(|i| ((i + layer) % 251 + 1) as u8).collect::<Vec<_>>();
                // SAFETY: immediate fixture copies into both live slots on the reader stream.
                unsafe { library.copy_h2d_async(staging, &data.repeat(2), stream.raw)? };
            }
            for len in [77, 127, 128] {
                let source = Placement { slot: 0, pages: vec![0, 1], len, ..Default::default() };
                let mut resumed = Placement { slot: 1, pages: vec![0, 2], ..Default::default() };
                family.capture(MarkSlot(1), &source, len).unwrap();
                family.restore(Some(MarkSlot(1)), &mut resumed, len).unwrap();
                family.copies.drain()?;
                assert_eq!(resumed.len, len);
                for &layer in &layers {
                    let staging = bank.bms_binding(layer, None)?.staging;
                    let mut got = vec![0; staging.bytes];
                    // SAFETY: both staged slots remain live beyond the drained read.
                    unsafe { library.copy_d2h(&mut got, staging, stream.raw)? };
                    let live = (len % PAGE_ROWS) * 512 * 2;
                    assert!(got[..bytes].iter().all(|&v| v != 0));
                    assert_eq!(&got[bytes..bytes + live], &got[..live]);
                    assert!(got[bytes + live..].iter().all(|&v| v == 0));
                }
            }
            let page = bank.page(layers[0], 1, PAGE_ROWS)?;
            let data = (0..page.bytes).map(|i| (i % 251 + 1) as u8).collect::<Vec<_>>();
            // SAFETY: the fixture retains both whole pages through the tail copy and read.
            unsafe {
                library.copy_h2d_async(page, &data, stream.raw)?;
                let dst = bank.page(layers[0], 2, PAGE_ROWS)?;
                library.cuda_zero_bytes_async(dst, dst.bytes, stream.raw)?;
                family.copy_rows(TailCopy { from: 1, to: 2, rows: 13, owner: None }).unwrap();
                family.copies.drain()?;
                let mut got = vec![0; dst.bytes];
                library.copy_d2h(&mut got, dst, stream.raw)?;
                let (end, header) = (13 * record.record_bytes(), PAGE_ROWS * record.record_bytes());
                assert_eq!(&got[..end], &data[..end]);
                assert!(got[end..header].iter().all(|&v| v == 0));
                assert_eq!(&got[header..], &data[header..]);
            }
        }
        Ok(())
    }

    #[test]
    fn zero_marks_are_valid_only_without_retention() -> Result<()> {
        use clap::Parser;
        #[derive(Parser)]
        struct Cli {
            #[command(flatten)]
            prefix: PrefixArgs,
        }
        let cfg = cfg();
        let state = StateLayout::new(&cfg, 1, KdaState::F32, 16, 0, 64, false)?;
        let pages = PageLayout::new(&cfg, 0, 1, MlaKvLayout::Fp8, 32)?;
        let mut args = Cli::try_parse_from(["ling3", "--prefix-cache-entries", "0"])?.prefix;
        let build = |args: &PrefixArgs| PrefixPlan::new(&cfg, 2048, None, &[(&state, &pages)], 1, args);
        let plan = build(&args)?;
        assert_eq!(plan.layout.pages, 32);
        let cache = PrefixCache::<HostCopyEngine<'_>, ()>::new(plan.layout, plan.config, None)?;
        assert_eq!(cache.stats().mark_slots, 0);
        args.prefix_cache_entries = 1;
        assert!(build(&args).is_err());
        Ok(())
    }

    #[test]
    fn snapshot_geometry_is_the_planned_rank_geometry() -> Result<()> {
        let cfg = cfg();
        for ranks in [1, 2] {
            for record in <MlaKvLayout as cuteafd_core::PhysicalKvLayout>::ALL.iter().copied() {
                for state in [KdaState::F32, KdaState::Bf16] {
                    let rows = if record.is_bms() { 64 } else { 128 };
                    let owned = layouts(&cfg, ranks, record, state, rows)?;
                    let refs = owned.iter().map(|(s, p)| (s, p)).collect::<Vec<_>>();
                    let (layout, identity) = family_layout(&cfg, state, None, &refs)?;
                    let planned = (0..ranks).map(|rank| cache::rank_geometry(&cfg, rank, ranks, record, state, rows as u64))
                        .collect::<Result<Vec<_>>>()?;
                    assert_eq!(layout.page_bytes as u64, planned.iter().map(|g| g.persistent_unit_bytes).sum::<u64>());
                    assert_eq!(layout.mark_bytes as u64, planned.iter().map(|g| g.retained_mark_bytes).sum::<u64>());
                    // Nine whole MLA layers per page index, whichever rank owns each.
                    assert_eq!(layout.page_bytes, 9 * cuteafd_ffi::ling3::kv_page_stride_bytes(record));
                    // The head-split mark of a pair adds up to the one-GPU mark.
                    let whole = StateLayout::new(&cfg, 1, state, 16, 4, rows, true)?.mark_bytes()?;
                    assert_eq!(layout.mark_bytes, whole + if record.is_bms() { 9 * 64 * 512 * 2 } else { 0 });
                    assert_eq!((layout.pages, layout.page_rows, layout.rule), (32, 64, ReuseRule::EXACT));
                    assert_eq!(layout.open_page, OpenPageRows::of(record.is_bms(), true));
                    assert_eq!(identity.kv, KvRecords::Mla { layout: record, latent: 512, rope: 64 });
                    assert_eq!(identity.split, if ranks == 1 { KvSplit::Whole } else { KvSplit::Layers { ranks: 2 } });
                    assert_eq!(identity.schema, if state == KdaState::F32 { "ling3_kda_f32_v1" } else { "ling3_kda_bf16_v1" });
                    assert_eq!(identity.geometry, 0);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn mismatched_rank_owners_are_refused() -> Result<()> {
        let cfg = cfg();
        let owned = layouts(&cfg, 2, MlaKvLayout::Fp8, KdaState::F32, 64)?;
        let other_record = PageLayout::new(&cfg, 1, 2, MlaKvLayout::Bf16, 32)?;
        let other_pages = PageLayout::new(&cfg, 1, 2, MlaKvLayout::Fp8, 16)?;
        let one_gpu_state = StateLayout::new(&cfg, 1, KdaState::F32, 16, 4, 64, true)?;
        for (state, pages) in [(&owned[1].0, &other_record), (&owned[1].0, &other_pages), (&one_gpu_state, &owned[1].1)] {
            assert!(family_layout(&cfg, KdaState::F32, None, &[(&owned[0].0, &owned[0].1), (state, pages)]).is_err());
        }
        assert!(family_layout(&cfg, KdaState::Bf16, None, &[(&owned[0].0, &owned[0].1)]).is_err());
        assert!(family_layout(&cfg, KdaState::F32, None, &[]).is_err());
        Ok(())
    }

    #[test]
    fn yarn_snapshots_never_match_another_rope() -> Result<()> {
        use super::super::rope::{Rope, Yarn};
        let cfg = cfg();
        let owned = layouts(&cfg, 1, MlaKvLayout::Fp8, KdaState::F32, 64)?;
        let refs = [(&owned[0].0, &owned[0].1)];
        let identity = |rope: Rope| -> Result<PrefixIdentity> {
            Ok(family_layout(&cfg, KdaState::F32, rope.identity()?, &refs)?.1)
        };
        let yarn = Yarn::ling3(&cfg);
        let (native, long) = (identity(Rope::Native)?, identity(Rope::Yarn(yarn))?);
        let other = identity(Rope::Yarn(Yarn { attention_factor: 1.0, ..yarn }))?;
        assert_eq!(native.geometry, 0);
        assert!(native != long && long != other && native != other);
        assert_eq!(long.geometry, cuteafd_core::geometry_fingerprint(&Rope::Yarn(yarn).identity()?.unwrap()));
        assert!(long.to_string().contains("/geometry="), "{long}");
        Ok(())
    }
}
