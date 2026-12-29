//! Exact Rank-3 GDP frontiers, DSA KV + planar FP8 indexer pages, and native MTP pages
//! on the shared prefix cache (`ReuseRule::EXACT`).
use super::{
    mtp::MtpPages,
    state::{DsaBank, DsaPageLayout, GdpBank, GdpStateLayout},
};
use crate::shared::{
    memory::device::Allocation,
    prefix::{cuda_copy::range, HostCopyEngine, PrefixArgs, PrefixCopies, Reader, Toggle},
    qwen::scheduler,
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{
    prefix::OpenPageRows, KvRecords, KvSplit, PrefixIdentity,
};
use cuteafd_engine::prefix::{
    BoxError, DraftPageAttachment, DraftPageId, FamilyLayout, MarkSlot, MarkStore, PrefixCache,
    PrefixConfig, PrefixFamily, ReuseRule, TailCopy,
};
use cuteafd_ffi::CuteafdDeviceBuffer;
use cuteafd_hostcache::copy::DeviceRange;
use cuteafd_loader_nemochonk::families::nemochonk::{
    cache,
    config::{CoreNumericsMode, NemoChonkConfig},
};
use cuteafd_loader_placement::family_options::NemoChonkKvFormats;
use std::rc::Rc;

const PAGE_ROWS: usize = cache::PAGE_ROWS as usize;

/// One request's admitted pages, committed frontier length, and GDP state slot.
#[derive(Debug, Clone, Default)]
pub struct Placement {
    pub slot: usize,
    pub pages: Vec<u32>,
    pub len: usize,
    pub media_spans: Vec<cuteafd_core::MediaSpan>,
}

impl scheduler::Placement for Placement {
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
        &self.media_spans
    }
}

/// Snapshot geometry checked against `cuteafd_loader_nemochonk::cache::rank_geometry`.
pub fn family_layout(
    cfg: &NemoChonkConfig,
    core_mode: CoreNumericsMode,
    kv: NemoChonkKvFormats,
    ranks: &[(&GdpStateLayout, &DsaPageLayout)],
) -> Result<(FamilyLayout, PrefixIdentity)> {
    let (first_state, first_pages) = *ranks
        .first()
        .context("NemoChonk prefix requires at least one rank owner")?;
    let (dsa_kv, pages, marks) = (
        first_pages.dsa_kv(),
        first_pages.pages(),
        first_state.marks(),
    );
    ensure!(
        matches!(ranks.len(), 1 | 2)
            && dsa_kv == kv.dsa
            && ranks.iter().all(|(s, p)| {
                p.dsa_kv() == dsa_kv
                    && p.pages() == pages
                    && s.marks() == marks
                    && s.slots() == first_state.slots()
            }),
        "NemoChonk prefix rank owners disagree on KV format, pages, marks, or slots"
    );
    let (mut page_bytes, mut mark_bytes) = (0usize, 0usize);
    for (rank, (gdp, dsa)) in ranks.iter().enumerate() {
        let planned = cache::rank_geometry(
            cfg,
            rank,
            ranks.len(),
            kv,
            false,
            gdp.decode_rows() as u64,
        )?;
        let open = dsa.staging(gdp)?.map(|s| s.slot_bytes()).transpose()?.unwrap_or(0);
        let rank_mark = gdp.mark_bytes()?.checked_add(open).context("NemoChonk rank mark overflow")?;
        ensure!(
            dsa.page_bytes() as u64 == planned.persistent_unit_bytes
                && rank_mark as u64 == planned.retained_mark_bytes,
            "NemoChonk rank {rank} prefix owners differ from planned cache geometry"
        );
        page_bytes += dsa.page_bytes();
        mark_bytes += rank_mark;
    }
    let layout = FamilyLayout {
        open_page: OpenPageRows::of(dsa_kv.bms_layout().is_some(), true),
        page_rows: PAGE_ROWS,
        pages,
        page_bytes,
        mark_bytes,
        draft_bytes: 0,
        draft_page_bytes: 0,
        rule: ReuseRule::EXACT,
        mark_store: MarkStore::Arena,
        page_owners: Default::default(),
    };
    let split = if ranks.len() == 1 {
        KvSplit::Whole
    } else {
        KvSplit::Layers { ranks: ranks.len() }
    };
    let mode_tag = match core_mode {
        CoreNumericsMode::Bf16 => 0u64,
        CoreNumericsMode::Mxfp8W8A8 => 1u64,
        CoreNumericsMode::Fp8Block128 => 2u64,
        CoreNumericsMode::Exl3Compact { bits } => 0x100u64 | u64::from(bits),
        CoreNumericsMode::Fitq2Native { uniform_width } => 0x200u64 + uniform_width.unwrap_or(0) as u64,
    };
    let identity = PrefixIdentity::new(
        "nemochonk_gdp_f32_v1",
        KvRecords::gqa_serving_rows(dsa_kv, cfg.n_kv_heads, cfg.head_dim),
    )
    .with_split(split)
    .with_geometry(&[mode_tag, cfg.dsa.topk as u64]);
    Ok((layout, identity))
}

struct PrefixPlan {
    layout: FamilyLayout,
    identity: PrefixIdentity,
    config: PrefixConfig,
}

impl PrefixPlan {
    fn new(
        cfg: &NemoChonkConfig,
        core_mode: CoreNumericsMode,
        kv: NemoChonkKvFormats,
        context: usize,
        ranks: &[(&GdpStateLayout, &DsaPageLayout)],
        readers: usize,
        args: &PrefixArgs,
    ) -> Result<Self> {
        ensure!(
            args.prefix_partial == Toggle::Off,
            "NemoChonk restores exact GDP frontiers only (--prefix-partial off)"
        );
        ensure!(
            readers == ranks.len() && context > 0,
            "NemoChonk prefix rank owners and readers differ"
        );
        let state = ranks
            .first()
            .context("NemoChonk prefix has no rank owners")?
            .0;
        let (layout, identity) = family_layout(cfg, core_mode, kv, ranks)?;
        let entries = args.prefix_cache_entries;
        let mark_slots = state.marks();
        ensure!(
            entries == 0 || (layout.mark_bytes > 0 && mark_slots > 0),
            "NemoChonk prefix retention requires retained GDP marks"
        );
        let config = PrefixConfig {
            entries,
            mark_slots,
            keep_logits: true,
            min_tokens: args.prefix_cache_min_tokens,
        };
        Ok(Self {
            layout,
            identity,
            config,
        })
    }
}

/// Shared-cache prefix family over NemoChonk GDP state banks, DSA KV+indexer banks, and MTP pages.
pub struct NemoChonkPrefix<'a> {
    gdp_blocks: Vec<usize>,
    mtp: Option<Rc<MtpPages<'a>>>,
    gdp: Vec<Rc<GdpBank<'a>>>,
    dsa: Vec<Rc<DsaBank<'a>>>,
    context: usize,
    layout: FamilyLayout,
    identity: PrefixIdentity,
    copies: PrefixCopies<'a>,
}

impl<'a> NemoChonkPrefix<'a> {
    fn mtp(&self) -> Result<&MtpPages<'a>, BoxError> {
        Ok(self
            .mtp
            .as_deref()
            .ok_or("NemoChonk prefix has no MTP drafter")?)
    }

    pub fn mark_slots(&self) -> usize {
        self.gdp[0].layout().marks()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn create_cache(
        cfg: &NemoChonkConfig,
        core_mode: CoreNumericsMode,
        kv: NemoChonkKvFormats,
        context: usize,
        gdp: Vec<Rc<GdpBank<'a>>>,
        dsa: Vec<Rc<DsaBank<'a>>>,
        readers: Vec<Vec<Reader>>,
        mtp: Option<Rc<MtpPages<'a>>>,
        args: &PrefixArgs,
        lanes: usize,
        admitted_host_bytes: u64,
    ) -> Result<(Self, PrefixCache<HostCopyEngine<'a>, ()>)> {
        ensure!(
            gdp.len() == dsa.len(),
            "NemoChonk prefix GDP and DSA rank counts differ"
        );
        for (g, d) in gdp.iter().zip(&dsa) {
            if let Some(open) = &d.open {
                ensure!(
                    open.layout.slots == g.layout().slots() && open.mark_count == g.layout().marks(),
                    "NemoChonk BMS and GDP slot or mark counts differ"
                );
            }
        }
        let layouts: Vec<_> = gdp
            .iter()
            .zip(&dsa)
            .map(|(g, d)| (g.layout(), d.layout()))
            .collect();
        let PrefixPlan {
            mut layout,
            mut identity,
            config,
        } = PrefixPlan::new(cfg, core_mode, kv, context, &layouts, readers.len(), args)?;
        if let Some(mtp) = &mtp {
            ensure!(
                mtp.pages() == layout.pages,
                "NemoChonk MTP pages differ from target DSA pool"
            );
            ensure!(
                mtp.draft_records() == super::mtp::draft_records_for(cfg, kv.draft),
                "NemoChonk draft page records differ from the selected KV format"
            );
            layout.draft_page_bytes = mtp.page_bytes();
            identity = identity.with_draft(Some(mtp.draft_records()));
        }
        let library = gdp[0].stream.device.library;
        let copies = PrefixCopies::new(library, readers)?;
        let family = Self {
            gdp_blocks: cfg.gdp_blocks(),
            mtp,
            gdp,
            dsa,
            context,
            layout,
            identity,
            copies,
        };
        let rule = args.mark_rule_with_host(lanes, admitted_host_bytes > 0);
        let explicit_nonzero = matches!(
            args.host_cache_bytes,
            crate::shared::prefix::HostBudget::Bytes(bytes) if bytes > 0
        );
        ensure!(
            (admitted_host_bytes == 0 || (rule.entries > 0 && args.host_cache_bytes.enabled()))
                && (!explicit_nonzero || rule.entries == 0 || admitted_host_bytes > 0)
                && config.mark_slots == rule.slots(family.layout.mark_bytes),
            "NemoChonk prefix owners differ from the requested host tier or GDP mark count"
        );
        let host = if admitted_host_bytes > 0 {
            let cfg = args.host_config_for(family.layout, context, admitted_host_bytes)?;
            let copy = HostCopyEngine::registered_owned(library, family.snapshot_owners())?;
            Some((cfg, copy))
        } else {
            None
        };
        let cache = PrefixCache::new(family.layout, config, host)?;
        let tokens = (family.layout.pages * family.layout.page_rows) as u64;
        cuteafd_bench::context::set_kv(
            tokens,
            Some(tokens),
            family.layout.pages as u64,
            &family.identity.to_string(),
            admitted_host_bytes,
        );
        Ok((family, cache))
    }

    fn snapshot_owners(&self) -> Vec<Rc<Allocation<'a>>> {
        self.dsa
            .iter()
            .flat_map(|bank| bank.owners())
            .chain(self.gdp.iter().filter_map(|bank| bank.mark_owner()))
            .chain(self.mtp.iter().map(|mtp| mtp.owner()))
            .collect()
    }

    fn validate(&self, placement: &Placement, len: usize) -> Result<()> {
        ensure!(
            placement.slot < self.gdp[0].layout().slots()
                && len <= self.context
                && len.div_ceil(PAGE_ROWS) <= placement.pages.len(),
            "NemoChonk prefix slot, context, or pages invalid"
        );
        let mut unique = std::collections::BTreeSet::new();
        ensure!(
            placement
                .pages
                .iter()
                .all(|&page| (page as usize) < self.layout.pages && unique.insert(page)),
            "NemoChonk prefix pages outside pool or repeated"
        );
        Ok(())
    }

    fn state_buffers(&self, rank: usize, slot: usize) -> Result<Vec<CuteafdDeviceBuffer>> {
        let mut buffers = Vec::with_capacity(2 * self.gdp_blocks.len());
        for &block in &self.gdp_blocks {
            buffers.extend(self.gdp[rank].slot(block, slot)?);
        }
        Ok(buffers)
    }

    fn mark_buffers(&self, rank: usize, mark: MarkSlot) -> Result<Vec<CuteafdDeviceBuffer>> {
        let mut buffers = Vec::with_capacity(2 * self.gdp_blocks.len());
        for &block in &self.gdp_blocks {
            buffers.extend(self.gdp[rank].mark(block, mark.0 as usize)?);
        }
        Ok(buffers)
    }

    fn move_mark(&self, mark: MarkSlot, slot: usize, len: usize, capture: bool) -> Result<()> {
        ensure!(
            (mark.0 as usize) < self.mark_slots(),
            "NemoChonk prefix mark outside arena"
        );
        let mut copies = Vec::new();
        for rank in 0..self.gdp.len() {
            for (live, saved) in self
                .state_buffers(rank, slot)?
                .into_iter()
                .zip(self.mark_buffers(rank, mark)?)
            {
                copies.push(if capture {
                    (rank, saved, live)
                } else {
                    (rank, live, saved)
                });
            }
        }
        // SAFETY: live and mark views are retained by `GdpBank` through drain; copy stream
        // fences every reader on each rank.
        unsafe { self.copies.copy_d2d(&copies) }?;
        for (rank, bank) in self.dsa.iter().enumerate() {
            if let Some(open) = &bank.open {
                // SAFETY: the bank retains both slot-sized views through drain on this rank.
                unsafe {
                    crate::shared::bms_kernels::copy_open_page(
                        &self.copies, self.gdp[rank].stream.device.library, rank,
                        open.layout.mark_segment(), open.slot(slot)?, open.mark(mark.0 as usize)?, len, capture,
                    )?;
                }
            }
        }
        Ok(())
    }
}

impl PrefixFamily for NemoChonkPrefix<'_> {
    type Placement = Placement;
    fn record_format(&self) -> PrefixIdentity {
        self.identity
    }
    fn host_pages_by_tokens(&self) -> bool {
        // A separate prefill of the same tokens can produce different sealed KV
        // and indexer bytes. Keep them paired with their own GDP and open mark.
        self.layout.open_page == OpenPageRows::NoBmsPages
    }
    fn layout(&self) -> FamilyLayout {
        self.layout
    }
    fn kv_tier_spec(&self) -> cuteafd_engine::prefix::FamilyKvTierSpec {
        cuteafd_engine::prefix::FamilyKvTierSpec::unsupported(
            "nemochonk",
            cuteafd_engine::prefix::KvTierPageKind::MlaHybridWithMarks,
            true,
            self.layout.mark_bytes > 0,
            self.layout.page_owners == cuteafd_engine::prefix::PageOwners::Parity,
            self.layout.draft_bytes > 0 || self.layout.draft_page_bytes > 0,
            "nemochonk carries positional Rank-3 GDP recurrent marks (and optional pooled draft pages / BMS marks); vaulted mark and draft payloads are not yet implemented (#1521)",
        )
    }
    fn draft_demand(&self, placement: &Placement) -> Option<cuteafd_engine::reserve::DraftDemand> {
        self.mtp.as_ref()?.table().reservation(placement.slot)
    }
    fn draft_reservable(&self) -> Option<usize> {
        self.mtp.as_ref().map(|mtp| mtp.table().reservable())
    }
    fn draft_lifetime_rows(&self) -> Option<usize> {
        self.mtp.as_ref().map(|mtp| mtp.table().lifetime_rows())
    }
    fn draft_admission(&self, origin: usize) -> Option<cuteafd_engine::reserve::DraftDemand> {
        self.mtp.as_ref().map(|mtp| mtp.table().admission(origin))
    }
    fn quarantine_draft_pages(&self, placement: &Placement) {
        if let Some(mtp) = &self.mtp {
            let _ = mtp.table().quarantine(placement.slot);
        }
    }
    fn admit_draft_pages(&self, placement: &mut Placement, capacity: usize) -> Result<(), BoxError> {
        if let Some(mtp) = &self.mtp {
            mtp.table().admit(placement.slot, capacity)?;
        }
        Ok(())
    }
    fn draft_pages_valid(&self, attachment: &DraftPageAttachment) -> bool {
        self.mtp
            .as_ref()
            .is_some_and(|mtp| mtp.table().valid(attachment))
    }
    fn draft_pages_revocable(&self, attachment: &DraftPageAttachment) -> bool {
        self.mtp
            .as_ref()
            .is_some_and(|mtp| mtp.table().revocable(attachment))
    }
    fn retain_draft_pages(&self, attachment: &DraftPageAttachment) -> Result<(), BoxError> {
        Ok(self.mtp()?.table().retain(attachment)?)
    }
    fn capture_draft_pages(
        &self,
        placement: &Placement,
        len: usize,
    ) -> Result<Option<DraftPageAttachment>, BoxError> {
        match &self.mtp {
            Some(mtp) => Ok(Some(mtp.capture(placement.slot, len)?)),
            None => Ok(None),
        }
    }
    fn release_draft_pages(&self, attachment: &DraftPageAttachment) -> Result<(), BoxError> {
        Ok(self.mtp()?.release(attachment)?)
    }
    fn restore_draft_pages(
        &self,
        attachment: Option<&DraftPageAttachment>,
        placement: &mut Placement,
        frontier: usize,
    ) -> Result<(), BoxError> {
        let Some(mtp) = &self.mtp else {
            return if attachment.is_some() {
                Err("NemoChonk prefix has no MTP drafter".into())
            } else {
                Ok(())
            };
        };
        match attachment {
            Some(saved) => mtp.restore(placement.slot, saved, frontier)?,
            None if frontier == 0 => mtp.reset(placement.slot)?,
            None => return Err("NemoChonk native MTP restores exact attachments only".into()),
        }
        Ok(())
    }
    fn promote_draft_pages(&self, saved: &DraftPageAttachment) -> Result<DraftPageAttachment, BoxError> {
        Ok(self.mtp()?.table().promote(saved)?)
    }
    fn draft_page_segments(&self, page: DraftPageId) -> Vec<DeviceRange> {
        self.mtp
            .as_ref()
            .and_then(|mtp| mtp.segments(page).ok())
            .unwrap_or_default()
    }
    fn pages<'p>(&self, placement: &'p Placement) -> &'p [u32] {
        &placement.pages
    }
    fn extend_pages(&self, placement: &mut Placement, pages: &[u32]) -> Result<(), BoxError> {
        let mut grown = placement.clone();
        grown.pages.extend_from_slice(pages);
        self.validate(&grown, placement.len)?;
        placement.pages = grown.pages;
        Ok(())
    }
    fn commit_point(&self, placement: &Placement) -> usize {
        placement.len
    }
    fn placement_slot(&self, placement: &Placement) -> Option<usize> {
        Some(placement.slot)
    }
    fn bind(&self, placement: &mut Placement) -> Result<(), BoxError> {
        self.validate(placement, 0)?;
        if let Some(mtp) = &self.mtp {
            mtp.reset(placement.slot)?;
        }
        for rank in 0..self.gdp.len() {
            let mut regions = self.state_buffers(rank, placement.slot)?;
            if let Some(open) = &self.dsa[rank].open {
                regions.push(open.slot(placement.slot)?);
            }
            let library = self.gdp[rank].stream.device.library;
            self.copies.ordered(rank, |stream| {
                for region in regions {
                    // SAFETY: slot is private to this placement; lane stream fences copy stream.
                    unsafe { library.cuda_zero_bytes_async(region, region.bytes, stream)? };
                }
                Ok(())
            })?;
        }
        placement.len = 0;
        Ok(())
    }
    fn discard(&self, placement: &mut Placement) -> Result<(), BoxError> {
        if let Some(mtp) = &self.mtp {
            mtp.discard(placement.slot)?;
        }
        placement.len = 0;
        Ok(())
    }
    fn capture(&self, mark: MarkSlot, placement: &Placement, len: usize) -> Result<(), BoxError> {
        self.validate(placement, len)?;
        if len == 0 || len != placement.len {
            return Err("NemoChonk prefix capture requires exact committed frontier".into());
        }
        Ok(self.move_mark(mark, placement.slot, len, true)?)
    }
    fn restore(
        &self,
        mark: Option<MarkSlot>,
        placement: &mut Placement,
        len: usize,
    ) -> Result<(), BoxError> {
        self.validate(placement, len)?;
        match mark {
            Some(mark) => self.move_mark(mark, placement.slot, len, false)?,
            None if len == 0 => {}
            None => return Err("NemoChonk prefix restores exact GDP marks only".into()),
        }
        placement.len = len;
        Ok(())
    }
    fn copy_rows(&self, copy: TailCopy) -> Result<(), BoxError> {
        if copy.from == copy.to || copy.owner.is_some() {
            return Err("NemoChonk prefix copies rows between distinct uniform pages".into());
        }
        let mut copies = Vec::new();
        for rank in 0..self.dsa.len() {
            let src = self.dsa[rank].page_copy_views(copy.from as usize, copy.rows)?;
            let dst = self.dsa[rank].page_copy_views(copy.to as usize, copy.rows)?;
            copies.extend(src.into_iter().zip(dst).map(|(s, d)| (rank, d, s)));
        }
        // SAFETY: shared pool retains source and destination pages through drain.
        Ok(unsafe { self.copies.copy_d2d(&copies) }?)
    }
    fn drain(&self) -> Result<(), BoxError> {
        Ok(self.copies.drain()?)
    }
    fn page_segments(&self, page: u32) -> Vec<DeviceRange> {
        (0..self.dsa.len())
            .flat_map(|rank| {
                self.dsa[rank]
                    .page_copy_views(page as usize, PAGE_ROWS)
                    .unwrap_or_default()
            })
            .map(range)
            .collect()
    }
    fn mark_segments(&self, mark: MarkSlot) -> Vec<DeviceRange> {
        // PrefixFamily supplies an admitted slot and has no error channel.
        // A partial range list would publish an unrestorable snapshot.
        let mut segments = Vec::new();
        for rank in 0..self.gdp.len() {
            let buffers = self.mark_buffers(rank, mark).expect("admitted NemoChonk GDP mark");
            segments.extend(buffers.into_iter().map(range));
            if let Some(open) = &self.dsa[rank].open {
                let buffer = open.mark(mark.0 as usize).expect("admitted NemoChonk BMS mark");
                segments.push(range(buffer));
            }
        }
        segments
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families::nemochonk::options::tests::nano_config;
    use cuteafd_core::{GqaPlaneKvLayout, GqaRowServingLayout};

    #[test]
    fn bms_prefix_carries_committed_rows_across_slots_and_clears_uncommitted_rows() -> Result<()> {
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        check_bms_restore(&library, nano_config())
    }

    #[test]
    #[ignore = "requires CUDA, CUTEAFD_NATIVE_LIB and NEMOCHONK_NANO_PARAMS (official params.json)"]
    fn device_bms_exact_restore() -> Result<()> {
        let params = std::fs::read(std::env::var("NEMOCHONK_NANO_PARAMS")?)?;
        let cfg = NemoChonkConfig::from_params(&serde_json::from_slice(&params)?)?;
        // SAFETY: this opt-in device test requires a trusted local native build.
        let library = unsafe { cuteafd_ffi::NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
        check_bms_restore(&library, cfg)
    }

    fn check_bms_restore(library: &cuteafd_ffi::NativeLibrary, cfg: NemoChonkConfig) -> Result<()> {
        use crate::shared::memory::device::Device;
        let device = Device { library, id: 0 };
        device.run(|| check_bms_restore_on_device(device, &cfg))
    }

    fn check_bms_restore_on_device(
        device: crate::shared::memory::device::Device<'_>,
        cfg: &NemoChonkConfig,
    ) -> Result<()> {
        use crate::shared::memory::device::Stream;
        let library = device.library;
        let stream = Rc::new(Stream::new(device)?);
        let state = GdpStateLayout::new(cfg, 1, 2, 1, 64, false)?;
        let gdp = Rc::new(state.allocate(0, device, vec![stream.clone()])?);
        for (format, record, channels) in [
            (GqaRowServingLayout::I8I4m, 416, 256),
            (GqaRowServingLayout::I4m, 288, 512),
        ] {
            let kv = NemoChonkKvFormats { dsa: format, draft: GqaPlaneKvLayout::Bf16 };
            let plan = DsaPageLayout::new(cfg, 0, 1, format, 3)?;
            let (layout, identity) = family_layout(cfg, CoreNumericsMode::Bf16, kv, &[(&state, &plan)])?;
            assert_eq!(layout.open_page, OpenPageRows::CarriedByMark);
            assert_eq!(layout.mark_bytes, state.mark_bytes()? + 8 * 64 * channels * 2);
            assert!(cache::rank_geometry(cfg, 0, 1, kv, true, 128).is_err());
            let pool = Rc::new(plan.allocate(0, device, &state)?);
            assert!(pool.layer(plan.owned_kv_blocks().next().unwrap()).is_err());
            let tail = pool.page_copy_views(1, 13)?;
            assert_eq!(tail[0].bytes, 13 * record);
            assert_eq!(tail[1].ptr as usize, tail[0].ptr as usize + 64 * record);
            assert_eq!(tail[1].bytes, plan.kv_page_bytes() - 64 * record);
            assert!(tail[1].bytes > 0);
            let family = NemoChonkPrefix {
                gdp_blocks: cfg.gdp_blocks(), mtp: None, gdp: vec![gdp.clone()], dsa: vec![pool.clone()],
                context: 192, layout, identity,
                copies: PrefixCopies::new(library, vec![vec![Reader { device: 0, stream: stream.raw }]])?,
            };
            assert_eq!(family.page_segments(1).iter().map(|v| v.bytes).sum::<usize>(), layout.page_bytes);
            assert!(!family.host_pages_by_tokens());
            assert_eq!(family.mark_segments(MarkSlot(0)).iter().map(|v| v.bytes).sum::<usize>(), layout.mark_bytes);
            let open = pool.open.as_ref().unwrap();
            assert!(open.slot(2).is_err());
            assert!(open.mark(1).is_err());
            let src = open.slot(0)?;
            let dst = open.slot(1)?;
            let data: Vec<u8> = (0..src.bytes).map(|i| (i % 251 + 1) as u8).collect();
            let upload = |buf: CuteafdDeviceBuffer, bytes: &[u8]| -> Result<()> {
                ensure!(buf.bytes == bytes.len());
                // SAFETY: both operands remain live through the stream drain.
                unsafe { library.copy_h2d_async(buf, bytes, stream.raw)? };
                stream.drain_or_abort("NemoChonk BMS restore test upload");
                Ok(())
            };
            let read = |buf: CuteafdDeviceBuffer| -> Result<Vec<u8>> {
                let mut got = vec![0; buf.bytes];
                stream.copy_d2h(&mut got, buf)?;
                Ok(got)
            };
            let from = pool.page_copy_views(1, PAGE_ROWS)?;
            let to = pool.page_copy_views(2, PAGE_ROWS)?;
            let kv_layers = plan.owned_kv_blocks().count();
            assert!(from.len() > kv_layers);
            assert_eq!(from.len(), to.len());
            upload(src, &data)?;
            for len in [77, 127, 128] {
                let rows = len % PAGE_ROWS;
                // Poison the destination anew so a previous restore cannot mask a missed copy.
                upload(dst, &vec![0xff; dst.bytes])?;
                for (i, (&s, &d)) in from.iter().zip(&to).enumerate() {
                    upload(s, &data[i..i + s.bytes])?;
                    upload(d, &vec![0xff; d.bytes])?;
                }
                let source = Placement { slot: 0, pages: vec![0, 1], len, ..Default::default() };
                let mut resumed = Placement { slot: 1, pages: vec![0, 2], ..Default::default() };
                family.capture(MarkSlot(0), &source, len).unwrap();
                if rows > 0 {
                    family.copy_rows(TailCopy { from: 1, to: 2, rows, owner: None }).unwrap();
                } else {
                    resumed.pages[1] = 1; // Full pages stay shared.
                }
                family.restore(Some(MarkSlot(0)), &mut resumed, len).unwrap();
                assert_eq!(resumed.len, len);
                family.copies.drain()?;
                for (i, &d) in to.iter().enumerate() {
                    let got = read(d)?;
                    // Inspect whole pages independently of the partial-view helper used by copy_rows.
                    let (prefix, metadata) = if i < kv_layers {
                        (rows * record, PAGE_ROWS * record..d.bytes)
                    } else {
                        let scales = PAGE_ROWS * 128;
                        (rows * 128, scales..scales + rows * 4)
                    };
                    for (offset, &byte) in got.iter().enumerate() {
                        let copied = rows > 0 && (offset < prefix || metadata.contains(&offset));
                        let expected = if copied { data[i + offset] } else { 0xff };
                        assert_eq!(byte, expected, "{format:?} len={len} backing={i} offset={offset}");
                    }
                }
                let got = read(dst)?;
                let live = rows * channels * 2;
                for (row, source) in got.chunks_exact(64 * channels * 2).zip(data.chunks_exact(64 * channels * 2)) {
                    assert_eq!(&row[..live], &source[..live]);
                    assert!(row[live..].iter().all(|&v| v == 0));
                }
            }
        }
        Ok(())
    }

    #[test]
    fn family_layout_matches_planned_rank_geometry() -> Result<()> {
        let cfg = nano_config();
        for dsa_kv in [
            GqaRowServingLayout::Fp8, GqaRowServingLayout::Bf16, GqaRowServingLayout::I8,
            GqaRowServingLayout::I8I4, GqaRowServingLayout::I4,
            GqaRowServingLayout::I8I4m, GqaRowServingLayout::I4m,
        ] {
            let kv = NemoChonkKvFormats {
                dsa: dsa_kv,
                draft: GqaPlaneKvLayout::Bf16,
            };
            let gdp = GdpStateLayout::new(&cfg, 1, 16, 4, 64, true)?;
            let dsa = DsaPageLayout::new(&cfg, 0, 1, dsa_kv, 64)?;
            let (layout, id_orig) = family_layout(&cfg, CoreNumericsMode::Bf16, kv, &[(&gdp, &dsa)])?;
            let (_, id_fp8) = family_layout(&cfg, CoreNumericsMode::Mxfp8W8A8, kv, &[(&gdp, &dsa)])?;
            assert_eq!(layout.rule, ReuseRule::EXACT);
            assert_eq!(layout.page_rows, 64);
            assert_eq!(layout.pages, 64);
            assert_ne!(id_orig, id_fp8, "original vs fp8-compact snapshots must never alias");

            let with_bf16_draft = id_orig.with_draft(Some(super::super::mtp::draft_records_for(
                &cfg,
                GqaPlaneKvLayout::Bf16,
            )));
            let with_fp8_draft = id_orig.with_draft(Some(super::super::mtp::draft_records_for(
                &cfg,
                GqaPlaneKvLayout::Fp8,
            )));
            let with_i8_draft = id_orig.with_draft(Some(super::super::mtp::draft_records_for(
                &cfg,
                GqaPlaneKvLayout::I8,
            )));
            assert!(id_orig.to_string().contains(&format!("gqa_rows-{}-v1[1x256]", dsa_kv.label())));
            assert_ne!(with_i8_draft, with_bf16_draft);
            assert_ne!(with_i8_draft, with_fp8_draft);
            assert_ne!(id_orig, with_bf16_draft);
            assert_ne!(with_bf16_draft, with_fp8_draft);
            assert!(
                with_bf16_draft.to_string().contains("draft=native_mtp:gqa_rows-bf16-v1[1x256]")
                    && with_fp8_draft.to_string().contains("draft=native_mtp:gqa_rows-fp8-v1[1x256]")
                    && !with_bf16_draft.to_string().contains("gqa_planes"),
                "published prefix identity must describe row-packed draft KV: {with_bf16_draft}"
            );
        }
        Ok(())
    }
}
