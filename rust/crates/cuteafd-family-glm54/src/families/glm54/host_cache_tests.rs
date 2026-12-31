//! Snapshots of GLM-5.4 in main memory, through the prefix cache that the server makes: from the cards into its pinned memory and
//! back into other pages. Here on the CPU fixture, whose copies move real bytes; `small_tests.rs` does the same on cards and goes on
//! from the snapshot.
use super::{
    engine::{poison, Engine},
    fixture_tests::{on_fixture, Deployment},
    prefix::{Placement, Prefix},
    window::WindowPool,
};
use crate::shared::prefix::{budget::HostBudget, HostCopyEngine, PrefixArgs};
use anyhow::{ensure, Context, Result};
use cuteafd_engine::prefix::{After, BoxError, FamilyLayout, MarkSlot, PrefixCache, PrefixFamily, SnapshotKind, TailCopy};
use cuteafd_core::PrefixIdentity;
use cuteafd_ffi::CuteafdDeviceBuffer as Buffer;
use cuteafd_hostcache::copy::{CopyEngine, DeviceRange, Stream};
use cuteafd_loader_plan::plan::MediaMode;
use std::{cell::{Cell, RefCell}, ffi::c_void, rc::Rc};

pub(super) type Cache<'a> = PrefixCache<HostCopyEngine<'a>, ()>;

/// What a request takes from main memory when it goes on from a snapshot.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum From {
    /// The cards have given the snapshot up.
    All,
    /// Its pages are still on the cards. The window isn't: once its copy is complete, the cards never keep one.
    Window,
}

/// Leaves of all snapshots in `cache` only what `from` doesn't take from main memory, and `value` in all other memory of the cards
/// that a request reads. Nobody may have pages but the snapshots.
pub(super) fn leave<F: PrefixFamily<Placement = Placement>>(from: From, family: &F, prefix: &Prefix<'_>, cache: &mut Cache<'_>, engine: &Engine<'_>, value: u8) -> Result<()> {
    match from {
        From::All => cache.clear(family)?,
        From::Window => {
            cache.host_engine_mut().context("no host cache")?.release_barrier(Stream::Store)?;
            cache.tick();
        }
    }
    let marks = cache.arena().slots();
    ensure!(cache.arena().free() == marks, "a window is still on the card");
    let kept = (0..prefix.layout().pages as u32).filter(|&page| cache.pool().refs(page) > 0).collect::<Vec<_>>();
    ensure!(kept.is_empty() == (from == From::All), "{} pages are still in use", kept.len());
    let parts = kept.into_iter().flat_map(|page| prefix.page_segments(page).into_iter().map(move |part| (page as usize % engine.gpus.len(), part)));
    let kept = parts.map(|(gpu, part)| {
        let (buffer, mut bytes) = (on_card(engine, gpu, part), vec![0; part.bytes]);
        engine.gpus[gpu].stream.copy_d2h(&mut bytes, buffer)?;
        Ok((gpu, buffer, bytes))
    }).collect::<Result<Vec<_>>>()?;
    engine.poison(value)?;
    if let Some(mtp) = &prefix.mtp {
        for bank in mtp.banks.iter().flatten().chain([&mtp.pending]).chain(mtp.open.iter().map(|open| open.allocation())) {
            poison(bank.device, bank.buffer, value)?;
        }
    }
    for (gpu, part) in (0..marks).flat_map(|slot| prefix.mark_segments(MarkSlot(slot as u32)).into_iter().take(engine.gpus.len()).enumerate()) {
        poison(engine.gpus[gpu].stream.device, on_card(engine, gpu, part), value)?;
    }
    for (gpu, buffer, bytes) in kept {
        let device = engine.gpus[gpu].stream.device;
        device.run(|| device.library.copy_h2d(buffer, &bytes))?;
    }
    Ok(())
}

/// Whether the last request that went on from a snapshot took from main memory what `from` says.
pub(super) fn came_from(from: From, cache: &Cache<'_>) -> Result<()> {
    let stats = cache.stats();
    let wanted = if from == From::All { (1, 0) } else { (0, 1) };
    ensure!((stats.host_promotions, stats.mark_promotions) == wanted && (stats.host_store_skips, stats.host_evict_uncached, stats.restore_failures) == (0, 0, 0), "not {from:?} from main memory: {stats:?}");
    Ok(())
}

/// What a snapshot in main memory is missing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Lost {
    /// This page of the request, up to the last of its places. A page without any place isn't kept at all.
    Page(usize),
    /// The index keys of the pages on this card.
    Keys(usize),
    /// The window on this card, up to 64 bytes.
    Window(usize),
    /// The rows of the page in which the snapshot ends, with BMS records.
    OpenPage,
}

/// The prefix family with a mistake: it does not name every place that a snapshot consists of, so the copies in both directions
/// leave these out.
pub(super) struct Forgetful<'p, 'a> {
    pub prefix: &'p Prefix<'a>,
    pub lost: Lost,
    pub gpus: usize,
    /// Of the snapshot.
    pub pages: usize,
    /// Of a page, before those of the index keys.
    pub banks: usize,
    /// Bytes of the open page's rows, at the end of a snapshot's own memory.
    pub open: usize,
    /// The cache asks for the pages of a snapshot in their order, once for each direction.
    pub asked: Cell<usize>,
}

impl PrefixFamily for Forgetful<'_, '_> {
    type Placement = Placement;
    fn layout(&self) -> FamilyLayout { self.prefix.layout() }
    fn kv_tier_spec(&self) -> cuteafd_engine::prefix::FamilyKvTierSpec { self.prefix.kv_tier_spec() }
    fn record_format(&self) -> PrefixIdentity { self.prefix.record_format() }
    fn capture_reach(&self) -> usize { self.prefix.capture_reach() }
    fn pages<'p>(&self, placement: &'p Placement) -> &'p [u32] { self.prefix.pages(placement) }
    fn extend_pages(&self, placement: &mut Placement, pages: &[u32]) -> Result<(), BoxError> { self.prefix.extend_pages(placement, pages) }
    fn commit_point(&self, placement: &Placement) -> usize { self.prefix.commit_point(placement) }
    fn host_pages_by_tokens(&self) -> bool { self.prefix.host_pages_by_tokens() }
    fn write_frontier(&self, len: usize) -> usize { self.prefix.write_frontier(len) }
    fn capture(&self, mark: MarkSlot, placement: &Placement, len: usize) -> Result<(), BoxError> { self.prefix.capture(mark, placement, len) }
    fn restore(&self, mark: Option<MarkSlot>, placement: &mut Placement, len: usize) -> Result<(), BoxError> { self.prefix.restore(mark, placement, len) }
    fn copy_rows(&self, copy: TailCopy) -> Result<(), BoxError> { self.prefix.copy_rows(copy) }
    fn drain(&self) -> Result<(), BoxError> { self.prefix.drain() }
    fn page_device(&self, page: u32) -> Option<u8> { self.prefix.page_device(page) }

    fn page_segments(&self, page: u32) -> Vec<DeviceRange> {
        let n = self.asked.replace(self.asked.get() + 1) % self.pages;
        let mut places = self.prefix.page_segments(page);
        match self.lost {
            Lost::Page(lost) if n == lost => places.split_off(places.len() - 1),
            Lost::Keys(gpu) if n % self.gpus == gpu => { places.truncate(self.banks); places }
            _ => places,
        }
    }

    fn mark_segments(&self, slot: MarkSlot) -> Vec<DeviceRange> {
        self.prefix.mark_segments(slot).into_iter().enumerate().map(|(gpu, part)| match self.lost {
            Lost::Window(lost) if gpu == lost => {
                let kept = self.open.max(64);
                DeviceRange { addr: part.addr + (part.bytes - kept) as u64, bytes: kept }
            }
            Lost::OpenPage => DeviceRange { bytes: part.bytes - self.open, ..part },
            _ => part,
        }).collect()
    }
}

pub(super) fn on_card(engine: &Engine<'_>, gpu: usize, part: DeviceRange) -> Buffer {
    Buffer { ptr: part.addr as *mut c_void, bytes: part.bytes, ..engine.gpus[gpu].cache.records() }
}

/// The parts of a snapshot at row `at` that have other bytes after the way through main memory.
fn changed<F: PrefixFamily<Placement = Placement>>(family: &F, prefix: &Prefix<'_>, cache: &mut Cache<'_>, window: &RefCell<WindowPool>, engine: &Engine<'_>,
    from: From, at: usize) -> Result<Vec<String>> {
    let tokens = (0..at as u32 + 70).collect::<Vec<_>>();
    let place = |slot| move |pages| {
        window.borrow_mut().release(slot).expect("a slot of the pool");
        Placement { slot, pages, ..Placement::default() }
    };
    let mut source = cache.admit(family, &tokens[..at], tokens.len(), true, place(1))?.placement;
    for start in (0..at).step_by(64) {
        window.borrow_mut().reserve(1, start, 64.min(at - start))?;
        window.borrow_mut().commit(1, at.min(start + 64))?;
    }
    source.len = at;
    let mut state = at as u64 | 1 << 40;
    let mut written = Vec::new();
    for (name, buffers) in prefix.rows(&source)? {
        for (gpu, buffer) in buffers {
            let bytes = (0..buffer.bytes).map(|_| { state ^= state << 13; state ^= state >> 7; state ^= state << 17; state as u8 }).collect::<Vec<_>>();
            let device = engine.gpus[gpu].stream.device;
            device.run(|| device.library.copy_h2d(buffer, &bytes))?;
            written.push((name.clone(), gpu, bytes));
        }
    }
    ensure!(cache.capture(family, SnapshotKind::Prompt, &tokens[..at], &source, After::from_logits(&[1.0], true))?, "no snapshot at row {at}");
    cache.release(family, &source.pages)?;
    leave(from, family, prefix, cache, engine, 0x5a)?;

    let restored = cache.admit(family, &tokens, tokens.len(), true, place(3))?;
    came_from(from, cache)?;
    let source = restored.source.context("no snapshot found")?;
    ensure!(source.host && !source.partial && (source.frontier, restored.resume, restored.placement.len) == (at, at, at), "{source:?}, then row {}", restored.resume);
    let found = prefix.rows(&restored.placement)?.into_iter().flat_map(|(name, buffers)| buffers.into_iter().map(move |part| (name.clone(), part))).collect::<Vec<_>>();
    ensure!(found.len() == written.len() && written.len() > 20, "{} parts instead of {}", found.len(), written.len());
    let mut other = Vec::new();
    for ((name, (gpu, buffer)), (wanted, on, bytes)) in found.into_iter().zip(written) {
        let mut read = vec![0; buffer.bytes];
        engine.gpus[gpu].stream.copy_d2h(&mut read, buffer)?;
        ensure!((&name, gpu) == (&wanted, on), "{name} on card {gpu} instead of {wanted} on card {on}");
        if read != bytes && other.last() != Some(&name) { other.push(name); }
    }
    cache.release(family, &restored.placement.pages)?;
    Ok(other)
}

/// A decoded turn and a later prefill can agree through a full page but produce different KV bytes.
/// Keep the turn in host storage while the independent prompt is captured and promoted.
#[test]
fn promoted_prompt_keeps_its_own_page_when_a_turn_has_the_same_tokens() -> Result<()> {
    let deployment = Deployment::with(2, MediaMode::Off, |_| false, &["--mla-kv-cache", "fp8"])?;
    on_fixture(&deployment, true, |_, _, engine, _| {
        let planned = &deployment.planned;
        let args = PrefixArgs { host_cache_bytes: HostBudget::Bytes(512 << 20), host_cache_min_tokens: 1, ..planned.prefix(&deployment.args.prefix) };
        let window = Rc::new(RefCell::new(engine.window_pool(4)?));
        let prefix = Prefix::new(&engine.cfg, engine.gpus.iter().map(|gpu| (gpu.cache.clone(), gpu.stream.clone())).collect(), window.clone(), planned.inputs.mark_slots)?;
        let mut cache = prefix.cache(&args, planned.sizes()?.context, 4)?;
        let mut turn = (0..65).collect::<Vec<u32>>();
        turn[64] += 1;
        let mut prior = cache.admit(&prefix, &turn, turn.len(), true, |pages| Placement { slot: 0, pages, ..Placement::default() })?.placement;
        engine.poison(0x37)?;
        for (start, rows) in [(0, 64), (64, 1)] {
            window.borrow_mut().reserve(0, start, rows)?;
            window.borrow_mut().commit(0, start + rows)?;
        }
        prior.len = turn.len();
        ensure!(cache.capture(&prefix, SnapshotKind::Turn, &turn, &prior, After::from_logits(&[1.0], true))?);
        cache.release(&prefix, &prior.pages)?;
        leave(From::All, &prefix, &prefix, &mut cache, &engine, 0x91)?;
        let other = changed(&prefix, &prefix, &mut cache, &window, &engine, From::All, 100)?;
        ensure!(other.is_empty(), "promoted prompt inherited the turn's bytes in {other:?}");
        Ok(())
    })
}

/// Every row that a snapshot has comes back from main memory with its bytes, also into other pages, and what isn't copied is missing.
#[test]
fn a_snapshot_comes_back_from_main_memory_byte_for_byte() -> Result<()> {
    for (gpus, kv) in [(1, "fp8"), (1, "i4:i8"), (1, "i4m"), (2, "fp8")] {
        let deployment = Deployment::with(gpus, MediaMode::Off, |_| false, &["--mla-kv-cache", kv])?;
        on_fixture(&deployment, true, |_, _, engine, _| {
            let planned = &deployment.planned;
            let args = PrefixArgs { host_cache_bytes: HostBudget::Bytes(512 << 20), host_cache_min_tokens: 1, ..planned.prefix(&deployment.args.prefix) };
            let layout = &engine.gpus[0].cache.layout;
            let open = engine.gpus[0].cache.open.as_ref().map_or(0, |open| open.segment().bytes());
            for (from, at) in [(From::All, 64), (From::Window, 100), (From::All, 1000)] {
                let run = |lost: Option<Lost>| -> Result<Vec<String>> {
                    let window = Rc::new(RefCell::new(engine.window_pool(4)?));
                    let prefix = Prefix::new(&engine.cfg, engine.gpus.iter().map(|gpu| (gpu.cache.clone(), gpu.stream.clone())).collect(), window.clone(), planned.inputs.mark_slots)?;
                    let mut cache = prefix.cache(&args, planned.sizes()?.context, 4)?;
                    let Some(lost) = lost else { return changed(&prefix, &prefix, &mut cache, &window, &engine, from, at) };
                    let family = Forgetful { prefix: &prefix, lost, gpus, pages: at.div_ceil(64), banks: layout.banks, open, asked: Cell::new(0) };
                    changed(&family, &prefix, &mut cache, &window, &engine, from, at)
                };
                let other = run(None)?;
                ensure!(other.is_empty(), "{kv} KV on {gpus} cards, {from:?} of {at} rows: other bytes in {other:?}");
                let mut faults = Vec::new();
                // The second card has nothing of the first 64 rows.
                for gpu in (0..gpus).filter(|&gpu| gpu == 0 || at > 64) {
                    faults.push((Lost::Window(gpu), "cycle 2"));
                    if from == From::All { faults.extend([(Lost::Page(gpu), "cycle 1"), (Lost::Keys(gpu), "index")]); }
                }
                if open > 0 && at % 64 > 0 { faults.push((Lost::OpenPage, "open page")); }
                for (lost, part) in faults {
                    let other = run(Some(lost))?;
                    ensure!(!other.is_empty() && other.iter().all(|name| name.starts_with(part) || matches!(lost, Lost::Page(_)) && name.starts_with("index")),
                        "{kv} KV on {gpus} cards, {from:?} of {at} rows without {lost:?}: other bytes in {other:?}");
                }
            }
            Ok(())
        }).with_context(|| format!("{kv} KV on {gpus} cards"))?;
    }
    Ok(())
}

/// Use the existing byte-copy fixture to exercise both host promotion paths, including
/// a full last page on rank one and a partial page with non-contiguous index scales.
#[test]
fn native_mtp_full_and_partial_prefixes_restore_the_pending_hidden_and_both_banks() -> Result<()> {
    use super::engine::mtp::MtpCache;
    use crate::shared::memory::{device::Allocation, TEST};
    for (gpus, options) in [(1, &[][..]), (2, &[][..]), (1, &["--mla-kv-cache", "i4m"][..])] {
        let deployment = Deployment::with(gpus, MediaMode::Off, |_| false, options)?;
        super::fixture_tests::with_programs(&deployment, true, &[], |fixture, library, programs, engine, _| {
            let planned = &deployment.planned;
            let args = PrefixArgs { host_cache_bytes: HostBudget::Bytes(512 << 20), host_cache_min_tokens: 1, ..planned.prefix(&deployment.args.prefix) };
            let (slots, marks, pitch) = (4, planned.inputs.mark_slots, engine.cfg.hidden * 2);
            let pending = Rc::new(Allocation::new(engine.lead().stream.device, (slots + marks)*pitch, TEST)?);
            let banks: Vec<_> = engine.gpus.iter().map(|gpu| {
                let layout = &gpu.cache.layout;
                let allocate = |bytes| Allocation::new(gpu.stream.device, bytes, TEST).map(Rc::new);
                Ok([allocate(layout.bank(0).len())?, allocate(layout.index_bank(0).len())?])
            }).collect::<Result<_>>()?;
            let open = if let Some(target) = &engine.lead().bms {
                let staging = cuteafd_core::BmsStaging::new(slots + marks, 1, cuteafd_core::KV_BMS_MLA_CHANNELS, 64)
                    .map_err(|error| anyhow::anyhow!("{error:?}"))?;
                let draft = super::bms::Draft::bind(target, &engine.lead().stream, programs, &engine.cfg, &engine.lead().cache.layout,
                    engine.prefill_rows, staging, banks[0][0].clone())?;
                fixture.record_program_launches(library)?;
                draft.seal(&crate::shared::bms_seal::commit_seals(1, &[0, 1], 64, 63, 64)?)?;
                engine.drain()?;
                let launches = fixture.program_launches(library)?;
                ensure!(launches.len() == 1 && launches[0].ptrs.contains(&(banks[0][0].buffer.ptr as usize))
                    && launches[0].ptrs.contains(&(draft.open.allocation().buffer.ptr as usize)), "native seal points outside the draft bank");
                Some(draft.open.clone())
            } else { None };
            let state = MtpCache { pending, slots, pitch, banks, open };
            for (from, at) in [(From::All, 128), (From::Window, 128), (From::All, 151), (From::All, 129)] {
                let window = Rc::new(RefCell::new(engine.window_pool(slots)?));
                let prefix = Prefix::new(&engine.cfg, engine.gpus.iter().map(|gpu| (gpu.cache.clone(), gpu.stream.clone())).collect(),
                    window.clone(), marks)?.with_mtp(Some(state.clone()))?;
                use crate::shared::prefix::KvTierModeArg;
                let spec = prefix.kv_tier_spec();
                ensure!(spec.supports_host_ddr5() && !spec.supports_spark_rdma());
                for kv_tier in [KvTierModeArg::Spark, KvTierModeArg::SparkDdr5] {
                    let spark = PrefixArgs { kv_tier, ..planned.prefix(&deployment.args.prefix) };
                    let err = prefix.cache_with_spark(&spark, 1024, 1, None).err().context("accepted native Spark KV")?;
                    ensure!(err.to_string().contains("native MTP banks"), "{err}");
                }
                // The final draft row needs the next token. BMS shares only complete 64-row pages.
                let ready = at - 1;
                let frontier = if engine.cfg.kv_cache.is_bms() { ready / 64 * 64 } else { ready };
                ensure!(prefix.record_format().draft.is_some() && !prefix.host_pages_by_tokens() && prefix.write_frontier(at) == frontier);
                let mut cache = prefix.cache(&args, planned.sizes()?.context, slots)?;
                let other = changed(&prefix, &prefix, &mut cache, &window, &engine, from, at)?;
                ensure!(other.is_empty(), "native MTP {gpus} cards, {from:?} of {at} rows: other bytes in {other:?}");
            }
            Ok(())
        })?;
    }
    Ok(())
}
