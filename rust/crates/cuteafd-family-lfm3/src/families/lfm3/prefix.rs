//! Recurrent snapshots occur at the exact committed token frontier on every rank.
//!
//! With `--prefix-draft` a mark ends with the DFlash2 drafter's rings of the request, and the snapshot's metadata says
//! which rows they hold ([`RingSpan`]). They hold none if the drafter has not read up to the mark: the request did not
//! draft, goes on past the drafter's last position, or has rows that the drafter still has to read. Such a mark leaves
//! the rings' place as it is, and a request that goes on from it drafts cold.
use super::storage::{Cache, Plane};
use crate::shared::{
    bms_kernels::copy_open_page,
    draft::glm_drafter::GlmDrafter,
    memory::device::Stream,
    prefix::{view, HostCopyEngine, PrefixCopies, Reader},
    qwen::scheduler,
    speculation::dflash::RingSpan,
};
use anyhow::{ensure, Context, Result};
use cuteafd_engine::prefix::{
    BoxError, FamilyLayout, Mark, MarkSlot, MarkStore, PrefixCache, PrefixFamily, RestoreContext, RestorePlan,
    ReuseRule, TailCopy,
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

/// Snapshots with what the drafter's rings in their marks hold.
pub type Snapshots<'a> = PrefixCache<HostCopyEngine<'a>, RingSpan>;

pub struct Prefix<'a> {
    // Fences and streams retire while the allocations they reference are live.
    pub(super) copies: PrefixCopies<'a>,
    /// The drafter beside the target. It hears of every slot that changes hands, whether marks hold its rings or not.
    pub(super) drafter: Option<Rc<GlmDrafter<'a>>>,
    readers: Vec<Vec<Rc<Stream<'a>>>>,
    caches: Vec<Rc<Cache<'a>>>,
    layout: FamilyLayout,
    identity: cuteafd_core::PrefixIdentity,
}
impl<'a> Prefix<'a> {
    pub fn new(caches: Vec<Rc<Cache<'a>>>, readers: Vec<Vec<Rc<Stream<'a>>>>, drafter: Option<Rc<GlmDrafter<'a>>>)
        -> Result<Self> {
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
        let mut identity = first.layout.identity;
        if first.layout.mark_rings > 0 {
            let drafter = drafter.as_ref().context("LFM3 marks reserve rings without a drafter")?;
            let (planes, stream) = (drafter.gqa_window_planes(0)?, &readers[0][0]);
            ensure!(
                caches.len() == 1
                    && planes.iter().all(|plane| plane.device_id == first.live.device.id)
                    && planes.iter().map(|plane| plane.bytes).sum::<usize>() == first.layout.mark_rings
                    && drafter.context_readers()?.iter().all(|r| (r.device, r.stream) == (stream.device.id, stream.raw)),
                "LFM3 marks differ from the drafter's rings"
            );
            identity = identity.with_draft(Some(drafter.draft_records()));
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
            drafter,
            caches,
            readers,
            layout,
            identity,
        })
    }

    /// What the drafter's rings of `p` hold, for a mark of its first `len` rows. `None` where marks hold no rings.
    pub fn ring_span(&self, p: &Placement, len: usize) -> Result<RingSpan> {
        match self.drafter.as_ref().filter(|_| self.caches[0].layout.mark_rings > 0) {
            Some(drafter) => drafter.context_span(p.slot, len),
            None => Ok(None),
        }
    }

    /// `p` goes on at `len` from `mark`, whose rings hold the rows of `span`; without any its drafter starts cold.
    pub(super) fn restore_mark(&self, mark: Option<MarkSlot>, span: RingSpan, p: &mut Placement, len: usize) -> Result<()> {
        ensure!(len.div_ceil(self.layout.page_rows) <= p.pages.len(), "LFM3 restore exceeds the admitted page list");
        ensure!(
            span.is_none_or(|(first, end)| first < end && end == len && self.caches[0].layout.mark_rings > 0),
            "LFM3 mark at {len} with drafter rows {span:?}"
        );
        let copy = || match mark {
            Some(slot) => self.move_mark(slot, p, len, span.is_some(), false),
            None if len == 0 => self.clear_conv(p.slot),
            None => anyhow::bail!("LFM3 restore requires a recurrent mark"),
        };
        match &self.drafter {
            Some(drafter) => drafter.restore_context(p.slot, span, copy)?,
            None => copy()?,
        }
        p.len = len;
        Ok(())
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

    /// Copies the state of `p` at `len` into mark `slot` or back, with the drafter's rings of the request if `rings`.
    fn move_mark(&self, slot: MarkSlot, p: &Placement, len: usize, rings: bool, capture: bool) -> Result<()> {
        for (rank, cache) in self.caches.iter().enumerate() {
            let whole = cache.mark(slot.0 as usize)?;
            let target = cache.layout.mark_bytes - cache.layout.mark_rings;
            let mark = view(whole, 0, target)?;
            let spans = cache.layout.mark_copies(p.slot, len)?;
            let planes = match &self.drafter {
                Some(drafter) if rings => drafter.gqa_window_planes(p.slot)?,
                _ => Vec::new(),
            };
            let library = self.readers[rank][0].device.library;
            self.copies.ordered(rank, |stream| {
                if capture && len < (cache.layout.ring.window as usize) {
                    // An early frontier has fewer visible SWA records than the fixed host slab.
                    // SAFETY: no reader uses this private destination until publication after drain.
                    unsafe { library.cuda_zero_bytes_async(mark, mark.bytes, stream)? };
                }
                let state = spans.into_iter().map(|(live, saved)| -> Result<(Buffer, Buffer)> {
                    Ok((view(cache.live.buffer, live.start, live.len())?, view(mark, saved.start, saved.len())?))
                });
                let mut at = target;
                let rings = planes.into_iter().map(|plane| {
                    at += plane.bytes;
                    Ok((plane, view(whole, at - plane.bytes, plane.bytes)?))
                });
                for pair in state.chain(rings) {
                    let (live, saved) = pair?;
                    let (source, destination) = if capture {
                        (live, saved)
                    } else {
                        (saved, live)
                    };
                    // SAFETY: the live and retained backings are separate, bounds-checked and fenced. The drafter's
                    // rings are written and read on the one reader stream of this rank (`new`).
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

impl PrefixFamily<RingSpan> for Prefix<'_> {
    type Placement = Placement;
    fn write_frontier(&self, len: usize) -> usize {
        if self.caches[0].layout.bms.is_some() {
            cuteafd_core::bms_write_frontier(len)
        } else {
            len
        }
    }
    fn record_format(&self) -> cuteafd_core::PrefixIdentity {
        self.identity
    }
    fn layout(&self) -> FamilyLayout {
        self.layout.clone()
    }
    fn kv_tier_spec(&self) -> cuteafd_engine::prefix::FamilyKvTierSpec {
        let layout = self.layout();
        let has_parity = layout.page_owners == cuteafd_engine::prefix::PageOwners::Parity;
        let has_draft = layout.draft_bytes > 0 || layout.draft_page_bytes > 0;
        if layout.mark_bytes == 0 || has_draft {
            return cuteafd_engine::prefix::FamilyKvTierSpec::unsupported(
                "lfm3",
                cuteafd_engine::prefix::KvTierPageKind::GqaHybridWithMarks,
                true,
                layout.mark_bytes > 0,
                has_parity,
                has_draft,
                cuteafd_engine::prefix::family_kv_tier_summary_reason("lfm3"),
            );
        }
        cuteafd_engine::prefix::FamilyKvTierSpec::supported_with_marks_host_ddr5(
            "lfm3",
            cuteafd_engine::prefix::KvTierPageKind::GqaHybridWithMarks,
            PAGE_ROWS as u16,
            has_parity,
            false,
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
        if let Some(drafter) = &self.drafter {
            drafter.reset_context(p.slot, 0)?;
        }
        Ok(self.clear_conv(p.slot)?)
    }
    fn capture_meta(&self, p: &Placement, len: usize) -> Result<RingSpan, BoxError> {
        Ok(self.ring_span(p, len)?)
    }
    fn capture(&self, slot: MarkSlot, p: &Placement, len: usize) -> Result<(), BoxError> {
        if p.len != len {
            return Err("LFM3 convolution state requires the exact committed frontier".into());
        }
        Ok(self.move_mark(slot, p, len, self.ring_span(p, len)?.is_some(), true)?)
    }
    fn restore(
        &self,
        mark: Option<MarkSlot>,
        p: &mut Placement,
        len: usize,
    ) -> Result<(), BoxError> {
        Ok(self.restore_mark(mark, None, p, len)?)
    }
    fn restore_with(
        &self,
        mark: Option<&Mark>,
        saved: Option<&RingSpan>,
        p: &mut Placement,
        plan: &RestorePlan,
        _: &RestoreContext<'_>,
    ) -> Result<(), BoxError> {
        let slot = match mark {
            Some(Mark::Slot(slot)) => Some(*slot),
            None => None,
            Some(Mark::Pages(_)) => return Err("LFM3 marks live in the device arena".into()),
        };
        Ok(self.restore_mark(slot, saved.copied().flatten(), p, plan.resume())?)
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
    // NOTE(#1583): if LFM3 adds drafter rings into its prefix marks (growing `layout.mark_bytes`),
    // `mark_segments` must cover every ring segment so the summed byte length matches
    // `layout.mark_bytes` (validated fail-closed at KV_TIER startup), or `kv_tier_spec` must
    // refuse `KV_TIER` when drafter rings are carried in marks.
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

#[cfg(test)]
mod kv_tier_tests {
    use super::*;
    use crate::families::lfm3::storage::CacheLayout;
    use crate::shared::kv_paging::{
        build_shared_kv_tier_runtime, BeginRestoreOutcome, EvictStepResult, InMemoryMarkSideVault,
        KvPagingError, MarkSideVault, MarkVaultFault, RestoreCompletion, TierHealth,
    };
    use crate::shared::memory::device::Device;
    use crate::shared::prefix::{HostCopyEngine, KvTierModeArg, PrefixArgs};
    use cuteafd_core::prefix::{KvTierEligibility, KvTierPageKind};
    use cuteafd_core::unqualified_work::{UNQUALIFIED_WORK_MARKER, UNQUALIFIED_WORK_TARGET};
    use cuteafd_core::{GqaKvFormat, KvPrecision};
    use cuteafd_engine::reserve::{KvReserve, ReserveConfig};
    use cuteafd_engine::prefix::{
        validate_family_kv_tier_spec, After, PrefixCache, PrefixConfig, RestoreCandidate,
        RestoreContext, RestorePlan, SnapshotKind,
    };
    use cuteafd_loader_lfm3::families::lfm3::cache::KvFormats;
    use cuteafd_loader_lfm3::families::lfm3::Config;
    use std::sync::{Arc, Mutex};

    fn synthetic_lfm3_config() -> Result<Config> {
        let json = serde_json::json!({
            "architectures": ["Lfm3ForCausalLM"],
            "model_type": "lfm3",
            "vocab_size": 128000,
            "hidden_size": 512,
            "intermediate_size": 1024,
            "num_hidden_layers": 4,
            "num_attention_heads": 8,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "conv_L_cache": 7,
            "conv_bias": false,
            "use_sandwich_norm": true,
            "norm_eps": 1e-5,
            "tie_word_embeddings": true,
            "max_position_embeddings": 8192,
            "sliding_window": 256,
            "layer_types": ["conv", "sliding_attention", "full_attention", "conv"],
            "rope_parameters": {
                "full_attention": {"rope_theta": 1000000.0, "partial_rotary_factor": 0.5, "rope_type": "default"},
                "sliding_attention": {"rope_theta": 100000.0, "partial_rotary_factor": 1.0, "rope_type": "default"}
            }
        });
        Ok(serde_json::from_value(json)?)
    }

    #[test]
    fn lfm3_kv_tier_host_ddr5_vaulted_marks_round_trip_and_corruption_fail_closed() -> Result<()> {
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        let cfg = synthetic_lfm3_config()?;

        struct Capture(Arc<Mutex<Vec<String>>>);
        impl tracing::Subscriber for Capture {
            fn enabled(&self, _: &tracing::Metadata<'_>) -> bool { true }
            fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id { tracing::span::Id::from_u64(1) }
            fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
            fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
            fn event(&self, event: &tracing::Event<'_>) {
                if event.metadata().target() == UNQUALIFIED_WORK_TARGET {
                    self.0.lock().unwrap().push(format!("{event:?}"));
                }
            }
            fn enter(&self, _: &tracing::span::Id) {}
            fn exit(&self, _: &tracing::span::Id) {}
        }

        // Test both 1-GPU and 2-GPU, and both non-BMS (fp8) and BMS (i4m)!
        for (ranks, full, swa) in [
            (1usize, "fp8", KvPrecision::Fp8),
            (1usize, "i4m", KvPrecision::I8),
            (2usize, "fp8", KvPrecision::Fp8),
            (2usize, "i4m", KvPrecision::I8),
        ] {
            let full_fmt: GqaKvFormat = full.parse()?;
            let formats = KvFormats::resolve(Some(full_fmt), Some(swa))?;
            let mut caches = Vec::with_capacity(ranks);
            let mut readers = Vec::with_capacity(ranks);
            for _ in 0..ranks {
                let dev = Device { library: &library, id: 0 };
                let stream = Rc::new(Stream::new(dev)?);
                let layout = CacheLayout::new(&cfg, formats, ranks, 64, 6, 2)?;
                let cache = Rc::new(Cache::new(dev, layout, 3)?);
                caches.push(cache);
                readers.push(vec![stream]);
            }
            let family = Prefix::new(caches.clone(), readers, None)?;

            // 1. Declarative FamilyKvTierSpec contract: Host DDR5 ONLY (spark_rdma == false).
            let spec = family.kv_tier_spec();
            assert_eq!(spec.family, "lfm3");
            assert_eq!(spec.page_kind, KvTierPageKind::GqaHybridWithMarks);
            assert!(matches!(
                spec.eligibility,
                KvTierEligibility::Supported {
                    backing: cuteafd_core::prefix::KvTierBackingSupport::HOST_DDR5_ONLY,
                    hardware_verified: false,
                    ..
                }
            ));
            validate_family_kv_tier_spec(&spec, family.layout())
                .map_err(|e| anyhow::anyhow!("{e}"))?;

            // 2. HostCopyEngine + PrefixCache + KvTierRuntime setup.
            let owners = caches
                .iter()
                .flat_map(|c| std::iter::once(c.paged.clone()).chain(c.marks.iter().map(Rc::clone)))
                .collect();
            let mut args = PrefixArgs::sidecar_device_only(1);
            args.kv_tier = KvTierModeArg::HostDdr5;
            let mut host_cfg = cuteafd_hostcache::config::Config::default();
            host_cfg.bytes = 64 << 20;
            let host_engine = HostCopyEngine::registered_owned(&library, owners)?;
            let host = HostCopyEngine::prepare_for_kv_tier(args.kv_tier, Some((host_cfg, host_engine)))?;
            let mut cache: Snapshots<'_> = PrefixCache::new(
                family.layout(),
                PrefixConfig { entries: 4, mark_slots: 3, keep_logits: true, min_tokens: 1 },
                host,
            )?;

            // Off emits 0 warnings; spark/spark-ddr5 fail closed; host-ddr5 emits 1 [UNQUALIFIED_WORK].
            let mut off_args = PrefixArgs::sidecar_device_only(1);
            off_args.kv_tier = KvTierModeArg::Off;
            let off_events = Arc::new(Mutex::new(Vec::new()));
            let off_rt = cuteafd_core::test_tracing::with_default(Capture(Arc::clone(&off_events)), || {
                build_shared_kv_tier_runtime(&off_args, &family, &mut cache)
            })?;
            assert!(off_rt.is_none() && off_events.lock().unwrap().is_empty());

            for bad_mode in [KvTierModeArg::Spark, KvTierModeArg::SparkDdr5] {
                let mut bad_args = PrefixArgs::sidecar_device_only(1);
                bad_args.kv_tier = bad_mode;
                assert!(build_shared_kv_tier_runtime(&bad_args, &family, &mut cache).is_err());
            }

            let on_events = Arc::new(Mutex::new(Vec::new()));
            let mut rt = cuteafd_core::test_tracing::with_default(Capture(Arc::clone(&on_events)), || {
                build_shared_kv_tier_runtime(&args, &family, &mut cache)
            })?
            .expect("LFM3 HostDdr5 KvTierRuntime");
            assert_eq!(on_events.lock().unwrap().len(), 1);
            assert!(on_events.lock().unwrap()[0].contains(UNQUALIFIED_WORK_MARKER));

            // 3. End-to-end vaulted round-trip: populate 75 tokens (1 full 64-row page + 11 open rows)
            //    covering full-attention KV, short-conv states, SWA rings, AND BMS open-page staging!
            let len = PAGE_ROWS as usize + 11;
            let tokens: Vec<u32> = (1000..1000 + len as u32).collect();
            let src = cache
                .admit_cold(&family, len, 256, |pages| Placement { pages, slot: 0, len })?
                .placement;
            let mut expected_paged = Vec::new();
            let mut expected_live = Vec::new();
            let mut expected_bms = Vec::new();
            let causal_rows = family.write_frontier(len);
            for (rank, c) in caches.iter().enumerate() {
                for (pi, &pg) in src.pages.iter().enumerate() {
                    let rows = causal_rows
                        .saturating_sub(pi * PAGE_ROWS as usize)
                        .min(PAGE_ROWS as usize);
                    if rows == 0 {
                        continue;
                    }
                    for (layer, plane) in c.layout.layers.iter().enumerate() {
                        if matches!(plane, Plane::Paged { .. }) {
                            for range in c.layout.page_ranges(layer, pg as usize, rows)? {
                                let data: Vec<u8> = (0..range.len())
                                    .map(|i| ((i * 3 + rank * 19 + pi * 7 + layer * 11) % 251) as u8 + 1)
                                    .collect();
                                library.copy_h2d(view(c.paged.buffer, range.start, range.len())?, &data)?;
                                expected_paged.push(data);
                            }
                        }
                    }
                }
                let spans = c.layout.mark_copies(0, len)?;
                let mut rank_live = Vec::new();
                for (si, (live_r, _)) in spans.iter().enumerate() {
                    let data: Vec<u8> = (0..live_r.len())
                        .map(|i| ((i * 5 + rank * 13 + si * 17) % 251) as u8 + 1)
                        .collect();
                    library.copy_h2d(view(c.live.buffer, live_r.start, live_r.len())?, &data)?;
                    rank_live.push(data);
                }
                expected_live.push(rank_live);
                if let (Some(plan), Some(bms)) = (&c.layout.bms, &c.bms) {
                    let (live_r, _) = plan.mark_copy(0)?;
                    let data: Vec<u8> = (0..live_r.len())
                        .map(|i| ((i * 7 + rank * 23 + 3) % 251) as u8 + 1)
                        .collect();
                    library.copy_h2d(view(bms.staging.buffer, live_r.start, live_r.len())?, &data)?;
                    expected_bms.push(Some(data));
                } else {
                    expected_bms.push(None);
                }
            }
            assert!(cache.capture(&family, SnapshotKind::Prompt, &tokens, &src, After::from_logits(&[1.0, 0.0], true))?);
            cache.release(&family, &src.pages)?;

            // Evict ALL 6 GPU pages -> snapshot + short-conv/SWA/BMS mark vaulted to Host DDR5!
            assert_eq!(rt.ensure_free_pages(&mut cache, &family, 6, None)?, EvictStepResult::Sufficient);
            assert_eq!(rt.coordinator().vaulted_snapshots().len(), 1);
            assert_eq!(cache.stats().entries_prompt + cache.stats().entries_turn, 0);

            // Poison ALL GPU buffers (paged KV, live conv+SWA, BMS staging, mark arenas).
            for c in &caches {
                library.copy_h2d(c.paged.buffer, &vec![0xAAu8; c.paged.buffer.bytes])?;
                library.copy_h2d(c.live.buffer, &vec![0xBBu8; c.live.buffer.bytes])?;
                if let Some(bms) = &c.bms {
                    library.copy_h2d(bms.staging.buffer, &vec![0xCCu8; bms.staging.buffer.bytes])?;
                }
                if let Some(marks) = &c.marks {
                    library.copy_h2d(marks.buffer, &vec![0xDDu8; marks.buffer.bytes])?;
                }
            }

            // Restore from Host DDR5 vault into slot 1 -> verify bit-identical causal state & BMS open page!
            let mut query = tokens.clone();
            query.push(42);
            let hit = rt
                .match_vaulted_prefix(&query, &[], true, &family.record_format(), None)
                .expect("LFM3 vaulted snapshot match");
            let mut reserve = KvReserve::new(ReserveConfig::new(PAGE_ROWS as usize, 0, -1, 256).unwrap(), PAGE_ROWS as usize);
            let lease = reserve.lease(query.len(), 16, 1, 256).unwrap();
            let BeginRestoreOutcome::Admitted {
                conversation_id,
                mut placement,
                ..
            } = rt.begin_vaulted_restore(
                &mut cache,
                &family,
                &mut reserve,
                &[],
                &lease,
                None,
                false,
                hit.snapshot_id,
                |card_pages| Placement { pages: card_pages, slot: 1, len: 0 },
            )?
            else {
                anyhow::bail!("expected Admitted restore");
            };
            let mut ready = None;
            for _ in 0..8 {
                let rep = rt.poll_and_step(&mut cache, &family)?;
                if let Some(c) = rep.completions.into_iter().next() {
                    ready = Some(c);
                    break;
                }
            }
            let Some(RestoreCompletion::Ready { conversation_id: done_id, resume, meta, .. }) = ready
            else {
                anyhow::bail!("expected Ready completion");
            };
            assert_eq!((done_id, resume), (conversation_id, len));
            let plan = RestorePlan::under(
                cache.layout().reuse(),
                RestoreCandidate {
                    common: resume,
                    snapshot_end: resume,
                    target_end: query.len(),
                    resume,
                    media: &[],
                    saved_media: &[],
                },
            );
            let ctx = RestoreContext {
                native_tokens: &query,
                media: &[],
                approximate_from: None,
            };
            rt.apply_ready_restore(
                conversation_id,
                &mut cache,
                &family,
                &mut placement,
                meta.as_ref(),
                &plan,
                &ctx,
            )?;
            let dst = placement;
            assert_eq!((resume, dst.len), (len, len));

            let mut paged_idx = 0usize;
            for (rank, c) in caches.iter().enumerate() {
                for (pi, &pg) in dst.pages.iter().enumerate() {
                    let rows = causal_rows
                        .saturating_sub(pi * PAGE_ROWS as usize)
                        .min(PAGE_ROWS as usize);
                    if rows == 0 {
                        continue;
                    }
                    for (layer, plane) in c.layout.layers.iter().enumerate() {
                        if matches!(plane, Plane::Paged { .. }) {
                            for range in c.layout.page_ranges(layer, pg as usize, rows)? {
                                let mut got = vec![0u8; range.len()];
                                library.copy_d2h_quiescent(&mut got, view(c.paged.buffer, range.start, range.len())?)?;
                                assert_eq!(got, expected_paged[paged_idx], "ranks={ranks} full={full:?}: paged KV mismatch");
                                paged_idx += 1;
                            }
                        }
                    }
                }
                let spans = c.layout.mark_copies(1, len)?;
                for ((live_r, _), expected) in spans.iter().zip(&expected_live[rank]) {
                    let mut got = vec![0u8; live_r.len()];
                    library.copy_d2h_quiescent(&mut got, view(c.live.buffer, live_r.start, live_r.len())?)?;
                    assert_eq!(&got, expected, "ranks={ranks} full={full:?}: conv/SWA mark mismatch");
                }
                if let (Some(plan), Some(bms), Some(expected)) = (&c.layout.bms, &c.bms, &expected_bms[rank]) {
                    let (live_r, _) = plan.mark_copy(1)?;
                    let mut got = vec![0u8; live_r.len()];
                    library.copy_d2h_quiescent(&mut got, view(bms.staging.buffer, live_r.start, live_r.len())?)?;
                    let seg = plan.staging().mark_segment();
                    let live_rows = len % (PAGE_ROWS as usize);
                    let row_bytes = seg.channels * 2;
                    let layer_stride = (PAGE_ROWS as usize) * row_bytes;
                    for layer in 0..seg.layers {
                        let base = layer * layer_stride;
                        assert_eq!(
                            &got[base..base + live_rows * row_bytes],
                            &expected[base..base + live_rows * row_bytes],
                            "ranks={ranks} full={full:?} layer={layer}: BMS open-page live rows mismatch"
                        );
                    }
                }
            }
            cache.release(&family, &dst.pages)?;

            // 4. Corruption / truncation / length-mismatch / non-quiescent fault fail-closed checks
            //    on `InMemoryMarkSideVault` over LFM3's real `mark_segments`.
            let segs = family.mark_segments(MarkSlot(0));
            let mark_bytes = family.layout().mark_bytes;
            let mut vault = InMemoryMarkSideVault::new(
                mark_bytes,
                (mark_bytes * 2) as u64,
                |r| Ok(vec![0x3Cu8; r.bytes]),
                |_, _| Ok(()),
            )?;
            let handle = vault.capture_mark(&mut cache, &segs)?;
            assert!(matches!(vault.capture_mark(&mut cache, &[]), Err(KvPagingError::Rejected(_))));
            let mut trunc = segs.clone();
            trunc[0].bytes -= 1;
            assert!(matches!(vault.capture_mark(&mut cache, &trunc), Err(KvPagingError::Rejected(_))));
            let mut over = segs.clone();
            over[0].bytes += 1;
            assert!(matches!(vault.capture_mark(&mut cache, &over), Err(KvPagingError::Rejected(_))));
            let mut bad_len = handle;
            bad_len.bytes -= 1;
            assert!(matches!(vault.restore_mark(&mut cache, bad_len, &segs), Err(KvPagingError::Rejected(_))));
            let mut stale = handle;
            stale.generation = stale.generation.wrapping_add(1);
            assert!(matches!(vault.restore_mark(&mut cache, stale, &segs), Err(KvPagingError::Rejected(_))));
            assert!(matches!(vault.restore_mark(&mut cache, handle, &trunc), Err(KvPagingError::Rejected(_))));
            *vault.fault_handle().lock().unwrap() = Some(MarkVaultFault::FailNextRestore {
                quiescent: false,
                reason: "injected LFM3 mark DMA fault".into(),
            });
            assert!(matches!(
                vault.restore_mark(&mut cache, handle, &segs),
                Err(KvPagingError::Transport { quiescent: false, .. })
            ));
            assert!(matches!(
                <InMemoryMarkSideVault as MarkSideVault<HostCopyEngine<'_>>>::health(&vault),
                TierHealth::Down { quiescent: false, .. }
            ));
            assert_eq!(
                <InMemoryMarkSideVault as MarkSideVault<HostCopyEngine<'_>>>::stats(&vault).quarantined_slots,
                1
            );
        }
        Ok(())
    }
}
