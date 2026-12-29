//! Exact dense Qwen frontiers: plain 64-row GQA pages plus FP32 GDN state.
use super::*;
use crate::shared::{prefix::view, qwen::MarkLayout};
use cuteafd_engine::prefix::{BoxError, FamilyLayout, MarkSlot, MarkStore, PrefixFamily, ReuseRule, TailCopy};
use cuteafd_hostcache::copy::DeviceRange;
use std::{cell::RefCell, rc::Rc};

#[derive(Clone)]
pub struct Placement {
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
    fn spans(&self) -> &[cuteafd_core::MediaSpan] { &[] }
}

pub struct DensePrefix<'e, 'a> {
    engine: &'e RefCell<DenseEngine<'a>>,
    layout: FamilyLayout,
    mark: MarkLayout,
    gdn_region_count: usize,
    drafter: Option<Rc<crate::shared::speculation::block_dspark::DsparkDrafter<'a>>>,
    mtp: Option<Rc<super::mtp::MtpCache<'a>>>,
    /// The prefix copy stream, fenced against the target stream (the drafter's and the MTP
    /// chain's copies run on that stream too).
    copies: crate::shared::prefix::PrefixCopies<'a>,
}

impl<'e, 'a> DensePrefix<'e, 'a> {
    pub fn new(engine: &'e RefCell<DenseEngine<'a>>) -> Result<Self> {
        Self::with_draft(engine, None)
    }

    pub fn with_draft(engine: &'e RefCell<DenseEngine<'a>>,
        drafter: Option<Rc<crate::shared::speculation::block_dspark::DsparkDrafter<'a>>>) -> Result<Self> {
        let target = engine.borrow();
        let gdn_regions = Self::state(&target, 0);
        let gdn_region_count = gdn_regions.len();
        let bms_regions = target.bms_mark_regions(0)?;
        let mark_sizes: Vec<(i32, usize)> = gdn_regions.iter().map(|r| (r.device_id, r.bytes))
            .chain(bms_regions.iter().map(|(r, _)| (r.device_id, r.bytes)))
            .collect();
        let mark = MarkLayout::new(&mark_sizes)?;
        ensure!(mark.bytes > 0 && !target.kv.iter().flatten().collect::<Vec<_>>().is_empty(),
            "dense prefix requires recurrent and full-attention layers");
        ensure!(target.prefix_arena.as_ref().map_or(0, |arena| arena.buffer.bytes)
            + target.peer.as_ref().and_then(|peer| peer.prefix.as_ref()).map_or(0, |arena| arena.buffer.bytes)
            == target.prefix_marks * mark.bytes, "dense prefix marks differ from admission");
        let layout = FamilyLayout { open_page: cuteafd_core::prefix::OpenPageRows::of(target.kv_format.bms_layout().is_some(), true), page_rows: 64, pages: target.pool_tokens / 64,
            page_bytes: target.cfg.full_kv_page_bytes(target.kv_format, 64),
            mark_bytes: mark.bytes, draft_bytes: 0, rule: ReuseRule::EXACT,
            mark_store: MarkStore::Arena, page_owners: Default::default(), draft_page_bytes: 0 };
        let readers = (0..target.homes.gdn_layers.len()).map(|rank| {
            let stream = target.owner_stream(rank);
            vec![crate::shared::prefix::Reader { device: stream.device.id, stream: stream.raw }]
        }).collect();
        let copies = crate::shared::prefix::PrefixCopies::new(target.stream.device.library, readers)?;
        drop(target);
        Ok(Self { engine, layout, mark, gdn_region_count, drafter, mtp: None, copies })
    }

    pub fn with_mtp(engine: &'e RefCell<DenseEngine<'a>>, mtp: Rc<super::mtp::MtpCache<'a>>) -> Result<Self> {
        let mut family = Self::new(engine)?;
        family.mtp = Some(mtp);
        Ok(family)
    }

    pub fn slots(&self) -> usize { self.engine.borrow().prefix_marks }

    pub fn snapshot_owners(&self) -> Vec<Rc<Allocation<'a>>> {
        let target = self.engine.borrow();
        target.kv.iter().flatten().cloned()
            .chain(target.prefix_arena.iter().cloned())
            .chain(target.peer.iter().flat_map(|peer| peer.prefix.iter().cloned()))
            .collect()
    }

    fn state(target: &DenseEngine<'_>, slot: usize) -> Vec<CuteafdDeviceBuffer> {
        target.state_regions(slot)
    }

    fn mark_buffers(&self, slot: MarkSlot) -> Result<Vec<CuteafdDeviceBuffer>> {
        let target = self.engine.borrow();
        ensure!((slot.0 as usize) < target.prefix_marks, "dense prefix mark outside admitted arena");
        self.mark.regions.iter().map(|&(owner, offset, bytes)| {
            let (device, stride) = self.mark.owners[owner];
            let arena = if device == target.stream.device.id { target.prefix_arena.as_ref() }
                else { target.peer.as_ref().and_then(|peer| peer.prefix.as_ref()) }
                .context("dense prefix arena disabled")?;
            view(arena.buffer, slot.0 as usize * stride + offset, bytes)
        }).collect()
    }

    fn move_mark(&self, mark: MarkSlot, state: usize, capture: bool) -> Result<()> {
        let marks = self.mark_buffers(mark)?;
        let target = self.engine.borrow();
        ensure!(state < target.slots.len(), "dense prefix state outside admitted slots");
        let (gdn_marks, bms_marks) = marks.split_at(self.gdn_region_count);
        let copies: Vec<_> = Self::state(&target, state).into_iter().zip(gdn_marks.iter().copied())
            .map(|(live, saved)| {
                let rank = usize::from(live.device_id != target.stream.device.id);
                if capture { (rank, saved, live) } else { (rank, live, saved) }
            }).collect();
        // SAFETY: admitted arena and live bank outlive the shared prefix cache's drain.
        unsafe { self.copies.copy_d2d(&copies)? };
        let bms_regions = target.bms_mark_regions(state)?;
        ensure!(bms_regions.len() == bms_marks.len(), "dense BMS mark region count differs");
        let len = target.slots[state].position;
        for ((live, layout), &saved) in bms_regions.into_iter().zip(bms_marks) {
            let rank = usize::from(live.device_id != target.stream.device.id);
            // SAFETY: admitted mark arena and open-page staging outlive the prefix cache's drain.
            unsafe {
                crate::shared::bms_kernels::copy_open_page(
                    &self.copies, target.stream.device.library, rank, layout, live, saved, len, capture,
                )?;
            }
        }
        Ok(())
    }

    fn page_buffers(&self, page: u32, rows: usize) -> Result<Vec<CuteafdDeviceBuffer>> {
        ensure!((page as usize) < self.layout.pages && rows <= 64, "dense prefix page/rows outside admitted pool");
        let target = self.engine.borrow();
        let record = target.kv_format.record_bytes(target.cfg.kv_heads, target.cfg.head_dim);
        let page_bytes = target.kv_format.page_bytes(target.cfg.kv_heads, target.cfg.head_dim, 64);
        let bytes = if rows == 64 { page_bytes } else { rows * record };
        target.kv.iter().flatten().map(|pool| view(pool.buffer, page as usize * page_bytes, bytes)).collect()
    }
}

pub fn packed_state(engine: &RefCell<DenseEngine<'_>>, placement: &Placement) -> Result<Vec<u8>> {
    let target = engine.borrow();
    target.drain()?;
    let mut regions = DensePrefix::state(&target, placement.slot);
    let record = target.kv_format.record_bytes(target.cfg.kv_heads, target.cfg.head_dim);
    let page_bytes = target.kv_format.page_bytes(target.cfg.kv_heads, target.cfg.head_dim, 64);
    for (i, &page) in placement.units.iter().enumerate().take(placement.len.div_ceil(64)) {
        let rows = (placement.len - i * 64).min(64);
        let bytes = if rows == 64 { page_bytes } else { rows * record };
        for pool in target.kv.iter().flatten() {
            regions.push(view(pool.buffer, page as usize * page_bytes, bytes)?);
        }
    }
    let mut bytes = Vec::new();
    for region in regions {
        let mut data = vec![0; region.bytes];
        let stream = if region.device_id == target.stream.device.id { &target.stream }
            else { &target.peer.as_ref().expect("admitted peer").stream };
        stream.copy_d2h(&mut data, region)?;
        bytes.extend(data);
    }
    Ok(bytes)
}

/// Qualification through the real prefix adapter, including a partial-page
/// copy-on-write tail and a restored frontier on different physical KV pages.
pub fn check(engine: &RefCell<DenseEngine<'_>>, tokens: &[u32]) -> Result<()> {
    ensure!(!tokens.is_empty(), "dense prefix check requires tokens");
    let family = DensePrefix::new(engine)?;
    ensure!(family.slots() > 0 && family.layout.pages >= 6, "dense prefix check requires admitted marks and six pages");
    let continuation = tokens.iter().copied().cycle().take(3).collect::<Vec<_>>();
    let state = || -> Result<Vec<Vec<u8>>> {
        let target = engine.borrow();
        target.drain()?;
        DensePrefix::state(&target, 0).into_iter().map(|region| {
            let mut bytes = vec![0; region.bytes];
            let stream = if region.device_id == target.stream.device.id { &target.stream }
                else { &target.peer.as_ref().expect("admitted peer").stream };
            stream.copy_d2h(&mut bytes, region)?;
            Ok(bytes)
        }).collect()
    };
    let boxed = |error: BoxError| anyhow::anyhow!("dense prefix check: {error}");
    for len in [63usize, 64, 65, 127, 128, 129] {
        let prompt = tokens.iter().copied().cycle().take(len).collect::<Vec<_>>();
        let mut original = Placement { units: vec![0, 1, 2], slot: 0, len: 0, state_len: 0 };
        family.bind(&mut original).map_err(boxed)?;
        engine.borrow_mut().prefill_device(0, &prompt, 1)?;
        original.len = len;
        original.state_len = len;
        family.capture(MarkSlot(0), &original, len).map_err(boxed)?;
        family.drain().map_err(boxed)?;
        let saved = state()?;
        let library = engine.borrow().stream.device.library;
        let expected = engine.borrow_mut().prefill_device(0, &continuation, 3)?.to_host(library)?;
        let expected_state = state()?;
        family.discard(&mut original).map_err(boxed)?;
        for page in 0..len.div_ceil(64) {
            family.copy_rows(TailCopy { from: page as u32, to: page as u32 + 3,
                rows: (len - page * 64).min(64), owner: None }).map_err(boxed)?;
        }
        let mut restored = Placement { units: vec![3, 4, 5], slot: 0, len: 0, state_len: 0 };
        family.restore(Some(MarkSlot(0)), &mut restored, len).map_err(boxed)?;
        ensure!(state()? == saved, "dense cached prefix at {len} changed recurrence/convolution bytes");
        let actual = engine.borrow_mut().prefill_device(0, &continuation, 3)?.to_host(library)?;
        ensure!(actual.iter().map(|v| v.to_bits()).eq(expected.iter().map(|v| v.to_bits()))
            && state()? == expected_state, "dense cached prefix at {len} changed continuation logits or state");
        family.discard(&mut restored).map_err(boxed)?;
        family.drain().map_err(boxed)?;
        println!("dense prefix adapter: exact {len}-row state and continuation on copied full/partial KV pages byte-exact");
    }
    check_direct_frontiers(engine, tokens)?;
    Ok(())
}

fn check_direct_frontiers(engine: &RefCell<DenseEngine<'_>>, tokens: &[u32]) -> Result<()> {
    let family = DensePrefix::new(engine)?;
    ensure!(family.slots() >= 2, "dense direct prefix check requires prompt and turn marks");
    let library = engine.borrow().stream.device.library;
    let backend = super::super::serve::DenseBackend::new(engine, library);
    check_backend_frontiers(engine, tokens, &backend, family, false)
}

pub fn check_backend_frontiers(engine: &RefCell<DenseEngine<'_>>, tokens: &[u32],
    backend: &super::super::serve::DenseBackend<'_, '_>, family: DensePrefix<'_, '_>, speculative: bool) -> Result<()> {
    use crate::shared::qwen::scheduler::{Backend, Verified};
    let library = engine.borrow().stream.device.library;
    let pool = cuteafd_engine::prefix::RefPagePool::new(family.layout.pages, 64);
    let boxed = |error: BoxError| anyhow::anyhow!("dense direct prefix check: {error}");
    let snapshot = |placement: &Placement| -> Result<Vec<Vec<u8>>> {
        let target = engine.borrow();
        target.drain()?;
        let mut regions = DensePrefix::state(&target, placement.slot);
        drop(target);
        for (index, &page) in placement.units.iter().enumerate().take(placement.len.div_ceil(64)) {
            regions.extend(family.page_buffers(page, (placement.len - index * 64).min(64))?);
        }
        let mut bytes = regions.into_iter().map(|region| {
            let mut bytes = vec![0; region.bytes];
            let target = engine.borrow();
            let stream = if region.device_id == target.stream.device.id { &target.stream }
                else { &target.peer.as_ref().expect("admitted peer").stream };
            stream.copy_d2h(&mut bytes, region)?;
            Ok(bytes)
        }).collect::<Result<Vec<_>>>()?;
        if let Some(saved) = family.capture_draft_pages(placement, placement.len).map_err(boxed)? {
            for (index, &page) in saved.pages.iter().enumerate() {
                let initialized = saved.frontier - usize::from(family.mtp.is_some());
                let rows = initialized.saturating_sub(index * 64).min(64);
                for (part, segment) in family.draft_page_segments(page).into_iter().enumerate() {
                    // Native MTP owns only the final page's pending-hidden sidecar.
                    if family.mtp.is_some() && part > 0 && index + 1 != saved.pages.len() { continue; }
                    let segment_bytes = if family.mtp.is_some() && part > 0 { segment.bytes }
                        else { segment.bytes / 64 * rows };
                    let mut data = vec![0; segment_bytes];
                    engine.borrow().stream.copy_d2h(&mut data, CuteafdDeviceBuffer { ptr: segment.addr as *mut _,
                        bytes: segment_bytes, device_id: library.cuda_get_device()?, ..Default::default() })?;
                    bytes.push(data);
                }
            }
            family.release_draft_pages(&saved).map_err(boxed)?;
        }
        Ok(bytes)
    };
    let mut selector = crate::shared::token_io::TokenSelector::new(library,
        crate::shared::token_io::SelectPlacement::Device, engine.borrow().cfg.vocab, 1)?;
    let mut decode = |placement: &mut Placement, inputs: &[u32]| -> Result<Vec<f32>> {
        if family.mtp.is_some() {
            use crate::shared::qwen::scheduler::{DraftSeq, DraftState, DraftTiming};
            let mut state = super::super::serve::DraftState::default();
            state.close(inputs[0]);
            let mut previous = Vec::new();
            for depth in 1..=3 {
                let proposed = backend.draft(&mut [DraftSeq { placement, seq: &mut state, depth }],
                    &mut DraftTiming::default(), &mut selector)?;
                ensure!(proposed.len() == 1 && proposed[0].len() == depth
                    && proposed[0].starts_with(&previous), "native serving recursive draft differs by depth");
                previous = proposed[0].clone();
            }
        }
        let base = placement.len;
        let mut all_logits = Vec::new();
        for piece in crate::shared::bms_seal::append_pieces(base..base + inputs.len(), backend.bms_sealer().is_some()) {
            let chunk = &inputs[piece.start - base..piece.end - base];
            let start = placement.len;
            let logits = backend.verify_device(&mut [(placement, chunk)], speculative, &pool)?
                .context("dense direct prefix check requires logits")?.to_host(library)?;
            let mut draft = super::super::serve::DraftState::default();
            if speculative { placement.len = start + chunk.len(); }
            backend.accept(&mut [Verified { placement, seq: &mut draft, start, history: (), rows: chunk,
                first_row: 0, kept: Some((chunk.len(), 42)), finished: false, neural: speculative }], speculative)?;
            if let Some(sealer) = backend.bms_sealer() {
                let seals = crate::shared::bms_seal::commit_seals(
                    i32::try_from(placement.slot)?, &placement.units, 64, start, placement.len,
                )?;
                crate::shared::bms_seal::seal_commits(sealer, &seals)?;
            }
            all_logits.extend_from_slice(&logits);
        }
        Ok(all_logits)
    };
    let continuation = tokens.iter().copied().cycle().take(3).collect::<Vec<_>>();
    for len in [63usize, 65, 129] {
        let prompt = tokens.iter().copied().cycle().take(len).collect::<Vec<_>>();
        let mut placement = Placement { units: vec![0, 1, 2], slot: 0, len: 0, state_len: 0 };
        family.bind(&mut placement).map_err(boxed)?;
        family.admit_draft_pages(&mut placement, len + 2 * continuation.len()).map_err(boxed)?;
        backend.prefill_device(&mut placement, &prompt, 1, &pool)?;
        family.capture(MarkSlot(0), &placement, len).map_err(boxed)?;
        let prompt_draft = family.capture_draft_pages(&placement, len).map_err(boxed)?;
        family.drain().map_err(boxed)?;
        let prompt_bytes = snapshot(&placement)?;
        let first = decode(&mut placement, &continuation)?;
        let turn_len = placement.len;
        family.capture(MarkSlot(1), &placement, turn_len).map_err(boxed)?;
        let turn_draft = family.capture_draft_pages(&placement, turn_len).map_err(boxed)?;
        family.drain().map_err(boxed)?;
        let turn_bytes = snapshot(&placement)?;
        let second = decode(&mut placement, &continuation)?;
        for (mark, frontier, saved, expected, draft) in [(MarkSlot(0), len, &prompt_bytes, &first, prompt_draft.as_ref()),
            (MarkSlot(1), turn_len, &turn_bytes, &second, turn_draft.as_ref())] {
            family.discard(&mut placement).map_err(boxed)?;
            family.restore(Some(mark), &mut placement, frontier).map_err(boxed)?;
            family.restore_draft_pages(draft, &mut placement, frontier).map_err(boxed)?;
            family.admit_draft_pages(&mut placement, frontier + continuation.len()).map_err(boxed)?;
            ensure!(snapshot(&placement)? == *saved,
                "dense direct decode changed retained frontier {frontier} state/KV bytes");
            let actual = decode(&mut placement, &continuation)?;
            ensure!(actual.iter().map(|v| v.to_bits()).eq(expected.iter().map(|v| v.to_bits())),
                "dense direct decode changed retained frontier {frontier} continuation logits");
        }
        family.discard(&mut placement).map_err(boxed)?;
        for saved in [prompt_draft, turn_draft].into_iter().flatten() {
            family.release_draft_pages(&saved).map_err(boxed)?;
        }
        println!("dense prefix adapter: retained prompt {len} and turn {turn_len} target/draft state/KV/logits byte-exact (speculative={speculative})");
    }
    Ok(())
}

impl PrefixFamily for DensePrefix<'_, '_> {
    type Placement = Placement;

    fn kv_tier_spec(&self) -> cuteafd_engine::prefix::FamilyKvTierSpec {
        let layout = self.layout();
        cuteafd_engine::prefix::FamilyKvTierSpec::unsupported(
            "qwen3_5",
            cuteafd_engine::prefix::KvTierPageKind::GqaHybridWithMarks,
            true,
            layout.mark_bytes > 0,
            layout.page_owners == cuteafd_engine::prefix::PageOwners::Parity,
            layout.draft_bytes > 0 || layout.draft_page_bytes > 0,
            "qwen3_5 carries positional FP32 GDN recurrent marks (and optional pooled draft pages / BMS marks); vaulted mark and draft payloads are not yet implemented (#1521)",
        )
    }

    fn draft_demand(&self, placement: &Placement) -> Option<cuteafd_engine::reserve::DraftDemand> {
        match (&self.mtp, &self.drafter) {
            (Some(mtp), _) => mtp.reservation(placement.slot),
            (None, Some(draft)) => draft.reservation(placement.slot),
            (None, None) => None,
        }
    }
    fn draft_reservable(&self) -> Option<usize> {
        self.mtp.as_ref().map(|mtp| mtp.reservable()).or_else(|| self.drafter.as_ref().and_then(|d| d.reservable()))
    }
    fn draft_lifetime_rows(&self) -> Option<usize> {
        self.mtp.as_ref().map(|mtp| mtp.lifetime_rows()).or_else(|| self.drafter.as_ref().and_then(|d| d.lifetime_rows()))
    }
    fn draft_admission(&self, origin: usize) -> Option<cuteafd_engine::reserve::DraftDemand> {
        match (&self.mtp, &self.drafter) {
            (Some(_), _) => Some(cuteafd_engine::reserve::DraftDemand { origin, headroom: 2usize.div_ceil(64) + 1, held: 0 }),
            (None, Some(draft)) => draft.admission(origin),
            (None, None) => None,
        }
    }
    fn quarantine_draft_pages(&self, placement: &Placement) {
        if let Some(mtp) = &self.mtp { mtp.quarantine_pages(placement.slot); }
        if let Some(draft) = &self.drafter { draft.quarantine_pages(placement.slot); }
    }
    fn admit_draft_pages(&self, placement: &mut Placement, capacity: usize) -> Result<(), BoxError> {
        if let Some(mtp) = &self.mtp { mtp.admit_pages(placement.slot, capacity)?; }
        if let Some(draft) = &self.drafter { draft.admit_pages(placement.slot, capacity)?; }
        Ok(())
    }
    fn draft_pages_valid(&self, attachment: &cuteafd_engine::prefix::DraftPageAttachment) -> bool {
        self.mtp.as_ref().is_some_and(|mtp| mtp.pages_valid(attachment))
            || self.drafter.as_ref().is_some_and(|draft| draft.pages_valid(attachment))
    }
    fn draft_pages_revocable(&self, attachment: &cuteafd_engine::prefix::DraftPageAttachment) -> bool {
        self.mtp.as_ref().is_some_and(|mtp| mtp.pages_revocable(attachment))
            || self.drafter.as_ref().is_some_and(|draft| draft.pages_revocable(attachment))
    }
    fn retain_draft_pages(&self, attachment: &cuteafd_engine::prefix::DraftPageAttachment) -> Result<(), BoxError> {
        if let Some(mtp) = &self.mtp { mtp.retain_pages(attachment)?; return Ok(()); }
        self.drafter.as_ref().context("dense prefix has no drafter")?.retain_pages(attachment)?;
        Ok(())
    }
    fn capture_draft_pages(&self, placement: &Placement, len: usize)
        -> Result<Option<cuteafd_engine::prefix::DraftPageAttachment>, BoxError> {
        if let Some(mtp) = &self.mtp { return Ok(Some(mtp.capture_pages(placement.slot, len)?)); }
        self.drafter.as_ref().map(|draft| draft.capture_pages(placement.slot, len, len))
            .transpose().map_err(Into::into)
    }
    fn release_draft_pages(&self, attachment: &cuteafd_engine::prefix::DraftPageAttachment) -> Result<(), BoxError> {
        if let Some(mtp) = &self.mtp { mtp.release_pages(attachment)?; return Ok(()); }
        self.drafter.as_ref().context("dense prefix has no drafter")?.release_pages(attachment)?;
        Ok(())
    }
    fn restore_draft_pages(&self, attachment: Option<&cuteafd_engine::prefix::DraftPageAttachment>,
        placement: &mut Placement, frontier: usize) -> Result<(), BoxError> {
        if let Some(mtp) = &self.mtp {
            if let Some(attachment) = attachment { mtp.restore_pages(placement.slot, attachment, frontier)?; }
            else {
                if frontier != 0 { return Err("dense MTP requires an exact prefix attachment".into()); }
                mtp.reset_context(placement.slot)?;
            }
        }
        if let Some(draft) = &self.drafter {
            if let Some(attachment) = attachment {
                if attachment.origin != 0 || attachment.frontier != frontier {
                    return Err("dense draft prefix differs from target".into());
                }
                draft.restore_pages(placement.slot, attachment, frontier)?;
            } else {
                if frontier != 0 { return Err("dense draft requires an exact full-context prefix attachment".into()); }
                draft.reset_context(placement.slot, 0)?;
            }
        }
        Ok(())
    }
    fn promote_draft_pages(&self, saved: &cuteafd_engine::prefix::DraftPageAttachment)
        -> Result<cuteafd_engine::prefix::DraftPageAttachment, BoxError> {
        if let Some(mtp) = &self.mtp { return Ok(mtp.promote_pages(saved)?); }
        Ok(self.drafter.as_ref().context("dense prefix has no drafter")?.promote_pages(saved)?)
    }
    fn draft_page_segments(&self, page: cuteafd_engine::prefix::DraftPageId) -> Vec<DeviceRange> {
        if let Some(mtp) = &self.mtp { return mtp.page_segments(page).expect("admitted dense MTP page"); }
        self.drafter.as_ref().map_or_else(Vec::new, |draft| draft.page_segments(page).expect("admitted dense draft page"))
    }

    /// The full-attention K|V rows beside FP32 GDN state in the marks, owned by whole
    /// layers across the ranks, and the native MTP's or dSpark drafter's pages.
    fn record_format(&self) -> cuteafd_core::PrefixIdentity {
        let target = self.engine.borrow();
        let draft = self.mtp.as_ref().map(|mtp| mtp.draft_records())
            .or_else(|| self.drafter.as_ref().map(|draft| draft.draft_records()));
        let rht128 = target.bms.as_ref().and_then(|bms| bms.rht128_digest);
        identity(
            target.kv_format,
            target.cfg.kv_heads,
            target.cfg.head_dim,
            draft,
            target.homes.gdn_layers.len(),
            rht128,
        )
    }
    fn layout(&self) -> FamilyLayout {
        FamilyLayout { draft_page_bytes: self.mtp.as_ref()
            .map_or_else(|| self.drafter.as_ref().map_or(0, |draft| draft.page_bytes()), |mtp| mtp.page_bytes()),
            ..self.layout }
    }
    fn pages<'p>(&self, placement: &'p Placement) -> &'p [u32] { &placement.units }
    /// Each pass rebinds the slot's page list; rebind now so captures see the same list.
    fn extend_pages(&self, placement: &mut Placement, pages: &[u32]) -> Result<(), BoxError> {
        placement.units.extend_from_slice(pages);
        self.engine.borrow_mut().bind_slot(placement.slot, &placement.units)?;
        Ok(())
    }
    fn commit_point(&self, placement: &Placement) -> usize { placement.len.min(placement.state_len) }

    fn write_frontier(&self, len: usize) -> usize {
        if self.engine.borrow().kv_format.bms_layout().is_some() {
            cuteafd_core::bms_write_frontier(len)
        } else {
            len
        }
    }

    fn bind(&self, placement: &mut Placement) -> Result<(), BoxError> {
        let mut target = self.engine.borrow_mut();
        target.reset_slot(placement.slot)?;
        target.bind_slot(placement.slot, &placement.units)?;
        if let Some(mtp) = &self.mtp { mtp.reset_context(placement.slot)?; }
        if let Some(draft) = &self.drafter { draft.reset_context(placement.slot, 0)?; }
        placement.state_len = 0;
        Ok(())
    }

    fn discard(&self, placement: &mut Placement) -> Result<(), BoxError> {
        self.engine.borrow_mut().reset_slot(placement.slot)?;
        if let Some(mtp) = &self.mtp { mtp.discard_context(placement.slot)?; }
        if let Some(draft) = &self.drafter { draft.discard_context(placement.slot)?; }
        placement.len = 0;
        placement.state_len = 0;
        Ok(())
    }

    fn capture(&self, slot: MarkSlot, placement: &Placement, len: usize) -> Result<(), BoxError> {
        let target = self.engine.borrow();
        if !(placement.slot < target.slots.len() && len == placement.len && len == placement.state_len
            && len == target.slots[placement.slot].position && placement.units == target.slots[placement.slot].pages) {
            return Err("dense prefix capture requires exact committed frontier".into());
        }
        if !target.healthy || target.verification.pending.is_some() {
            return Err("dense prefix capture during uncommitted verify".into());
        }
        drop(target);
        self.move_mark(slot, placement.slot, true)?;
        Ok(())
    }

    fn restore(&self, mark: Option<MarkSlot>, placement: &mut Placement, len: usize) -> Result<(), BoxError> {
        let mark = mark.context("dense prefix restores require exact GDN marks")?;
        if len == 0 || len > self.engine.borrow().cfg.max_context || len.div_ceil(64) > placement.units.len() {
            return Err("dense prefix restore outside assigned pages/context".into());
        }
        // Validate the mark before changing any live state.
        self.mark_buffers(mark)?;
        {
            let mut target = self.engine.borrow_mut();
            target.bind_slot(placement.slot, &placement.units)?;
            target.healthy = false;
        }
        self.move_mark(mark, placement.slot, false)?;
        let mut target = self.engine.borrow_mut();
        // The restored state is ordered before the target stream's next pass by the copy fence.
        target.slots[placement.slot].position = len;
        target.position = target.slots[0].position;
        target.healthy = true;
        placement.len = len;
        placement.state_len = len;
        Ok(())
    }

    fn copy_rows(&self, copy: TailCopy) -> Result<(), BoxError> {
        let source = self.page_buffers(copy.from, copy.rows)?;
        let destination = self.page_buffers(copy.to, copy.rows)?;
        let target = self.engine.borrow();
        let primary = target.stream.device.id;
        let mut copies: Vec<_> = destination.into_iter().zip(source)
            .map(|(dst, src)| (usize::from(dst.device_id != primary), dst, src)).collect();
        // For a partial BMS page copy (0 < rows < 64), also copy the zeroed/open block headers
        // trailing the 64 records so the destination page stays clean without stale headers.
        if target.kv_format.bms_layout().is_some() && copy.rows > 0 && copy.rows < 64 {
            let record = target.kv_format.record_bytes(target.cfg.kv_heads, target.cfg.head_dim);
            let page_bytes = target.kv_format.page_bytes(target.cfg.kv_heads, target.cfg.head_dim, 64);
            let records_bytes = 64 * record;
            let header_bytes = page_bytes - records_bytes;
            for pool in target.kv.iter().flatten() {
                let src = view(pool.buffer, copy.from as usize * page_bytes + records_bytes, header_bytes)?;
                let dst = view(pool.buffer, copy.to as usize * page_bytes + records_bytes, header_bytes)?;
                copies.push((usize::from(dst.device_id != primary), dst, src));
            }
        }
        drop(target);
        // SAFETY: shared pool owns both page views until this family drains.
        Ok(unsafe { self.copies.copy_d2d(&copies) }?)
    }

    fn drain(&self) -> Result<(), BoxError> { Ok(self.copies.drain()?) }
    fn page_segments(&self, page: u32) -> Vec<DeviceRange> {
        self.page_buffers(page, 64).unwrap_or_default().into_iter()
            .map(|buffer| DeviceRange { addr: buffer.ptr as u64, bytes: buffer.bytes }).collect()
    }
    fn mark_segments(&self, slot: MarkSlot) -> Vec<DeviceRange> {
        self.mark_buffers(slot).unwrap_or_default().into_iter()
            .map(|buffer| DeviceRange { addr: buffer.ptr as u64, bytes: buffer.bytes }).collect()
    }
}

fn identity(
    kv_format: cuteafd_core::GqaRowServingLayout,
    kv_heads: usize,
    head_dim: usize,
    draft: Option<cuteafd_core::DraftRecords>,
    ranks: usize,
    rht128: Option<[u8; 32]>,
) -> cuteafd_core::PrefixIdentity {
    cuteafd_core::PrefixIdentity::new(
        "qwen_dense_gdn_f32_v1",
        cuteafd_core::KvRecords::gqa_serving_rows(kv_format, kv_heads, head_dim),
    )
    .with_draft(draft)
    .with_split(cuteafd_core::KvSplit::layers(ranks))
    .with_rht128_digest(rht128)
}

/// #2342: Qwen3.5's engine state is GPU-only, so the rollback contract is
/// checked on the source: a restore validates before it writes, and the
/// engine's abandon path resets the bound slot before the cold bind.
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
    fn a_failed_restore_is_reset_by_discard_before_the_cold_bind() {
        let source = production();
        let restore = body(source, "fn restore(&self, mark: Option<MarkSlot>");
        let validate = restore.find("self.mark_buffers(mark)?")
            .expect("Qwen3.5 restore must validate the mark before it writes state");
        let write = restore.find("self.move_mark(mark, placement.slot, false)?")
            .expect("restore installs the mark");
        assert!(validate < write, "a rejected mark must not leave partial state");
        let discard = body(source, "fn discard(&self, placement: &mut Placement)");
        assert!(discard.contains("reset_slot(placement.slot)"),
            "discard resets the engine slot a partial restore touched");
        assert!(discard.contains("placement.len = 0") && discard.contains("placement.state_len = 0"));
        let bind = body(source, "fn bind(&self, placement: &mut Placement)");
        assert!(bind.contains("reset_slot(placement.slot)"));
        assert!(bind.contains("bind_slot(placement.slot, &placement.units)"));
    }

    #[test]
    fn dense_prefix_identity_attaches_rht128_digest_preserving_global_2rtx_layer_indices() {
        use cuteafd_core::GqaRowServingLayout;
        use cuteafd_loader_io::{qwen::GdnGeometry, qwen::GdnOutputGate, qwen::HybridAttention};
        use cuteafd_loader_qwen3_5::families::qwen3_5::Qwen35Config;
        use cuteafd_loader_qwen3_5::placement::families::qwen3_5::rht128_prefix_digest;
        let cfg = Qwen35Config {
            hidden: 5120, intermediate: 17408, vocab: 248320,
            attention: (0..64).map(|l| if l % 4 == 3 { HybridAttention::Full } else { HybridAttention::Gdn }).collect(),
            heads: 24, kv_heads: 4, head_dim: 256,
            gdn: GdnGeometry { key_heads: 16, value_heads: 48, key_dim: 128, value_dim: 128,
                conv_kernel: 4, output_gate: GdnOutputGate::Silu },
            rope_dim: 64, rope_theta: 1e7, rms_norm_eps: 1e-6, max_context: 262144, mtp_layers: 0, tied_embeddings: false,
        };
        let all0 = vec![0usize; 64];
        let dual: Vec<usize> = (0..64).map(|l| usize::from(l >= 32)).collect();

        // Unrotated layouts have None digest and zero /rht128= tag.
        for layout in [GqaRowServingLayout::Bf16, GqaRowServingLayout::I8, GqaRowServingLayout::I4m] {
            let d = rht128_prefix_digest(&cfg, &all0, 1, layout).unwrap();
            assert_eq!(d, None);
            let id = super::identity(layout, cfg.kv_heads, cfg.head_dim, None, 1, d);
            assert_eq!(id.rht128, None);
            assert!(!id.to_string().contains("/rht128="));
        }

        // Rotated i4mr isolates 1-RTX vs 2-RTX (and keeps global HF layer indices intact across ranks).
        let d1 = rht128_prefix_digest(&cfg, &all0, 1, GqaRowServingLayout::I4mr).unwrap().unwrap();
        let d2 = rht128_prefix_digest(&cfg, &dual, 2, GqaRowServingLayout::I4mr).unwrap().unwrap();
        let id1 = super::identity(GqaRowServingLayout::I4mr, cfg.kv_heads, cfg.head_dim, None, 1, Some(d1));
        let id2 = super::identity(GqaRowServingLayout::I4mr, cfg.kv_heads, cfg.head_dim, None, 2, Some(d2));
        assert_eq!(id1.rht128, Some(d1));
        assert_eq!(id2.rht128, Some(d2));
        assert_ne!(id1, id2);
        assert!(id1.to_string().contains("/rht128="));
        assert!(id2.to_string().contains("/rht128="));
    }
}
