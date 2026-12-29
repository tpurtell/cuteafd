//! Qwen hybrid prefix-cache records and exact frontier marks.
//!
//! Each 256-row allocation unit holds four KV pages and the corresponding pooled
//! block keys for every full-attention layer (including MTP when enabled). Refcounted
//! units below the earliest writable row are shared. The remaining units are copied,
//! including the last full unit when MTP must consume hidden(P-1) at an aligned frontier.
//!
//! A mark copies each GDN layer's FP32 recurrent matrix and three previous convolution
//! inputs, the PLE convolution state and every full-attention layer's index tail (the raw index
//! keys of the block the frontier leaves open), into compact per-owner arenas. The
//! PLE n-gram context is a pure function of the token ids: the caller recomputes it
//! (`engine::history_of`). The capture point must be where the state is: `state_len` (a
//! speculative verify leaves the state behind the placement until its kept rows are committed),
//! so `capture_reach` is 0.
//!
//! Restores are exact frontiers only (`ReuseRule::EXACT`): recurrent state exists at the points
//! it was captured and nowhere else. Drafting marks retain canonical MTP KV through P-2
//! and that layer's index tail with hidden(P-1) in the mark. Shared lookup rejects predictor-incomplete marks only for
//! drafting requests. The next prompt token or sampled token closes the restored pending pair.
//!
//! Each logical mark preserves global-layer ordering across owner-local arenas. Copies enqueue
//! on the owning execution stream; drain retires work on every owner.
use super::engine::{history_of, Allocator, PagedCache, Qwen4Engine, Qwen4Placement, BLOCK, INDEX_DIM, PAGE_ROWS,
    UNIT_PAGES, UNIT_ROWS};
use crate::shared::memory::device::{Allocation, Device};
use crate::shared::memory::Tag;
use std::rc::Rc;
use crate::shared::prefix::view;
use anyhow::{ensure, Context, Result};
use cuteafd_engine::prefix::{BoxError, FamilyLayout, MarkSlot, MarkStore, PrefixFamily, ReuseRule, TailCopy, Mark, RestoreContext, RestorePlan};
use cuteafd_ffi::CuteafdDeviceBuffer;
use cuteafd_hostcache::copy::DeviceRange;
use cuteafd_loader_qwen4::{families::qwen4::draft_prefix::CombinedMarks, families::qwen4::draft_prefix::CommittedInterval, families::qwen4::draft_prefix::WarmDflashContext, families::qwen4::draft_prefix::WarmRingLayout};

/// Pooled block key bytes (BF16, 128 wide), and a pool page of 64 of them.
const BLOCK_KEY_BYTES: usize = INDEX_DIM * 2;
const POOL_PAGE_BYTES: usize = PAGE_ROWS * BLOCK_KEY_BYTES;

/// One unit's device ranges, per paged layer in global order (the MTP layer last): its records,
/// then its pooled block keys.
fn unit_ranges_of(paged: &[PagedCache], unit: usize) -> Result<Vec<[CuteafdDeviceBuffer; 2]>> {
    paged.iter().map(|&PagedCache { width, planes: [records, pools] }| {
        let unit_kv_bytes = UNIT_PAGES * width.page;
        Ok([view(records, unit * unit_kv_bytes, unit_kv_bytes)?, view(pools, unit * POOL_PAGE_BYTES, POOL_PAGE_BYTES)?])
    }).collect()
}

/// The last paged layer's (with `--mtp`, the MTP layer's) records and pooled block keys of one unit.
fn last_layer(ranges: &[[CuteafdDeviceBuffer; 2]]) -> Result<[CuteafdDeviceBuffer; 2]> {
    ranges.last().copied().context("unit without a paged layer")
}

use crate::shared::qwen::MarkLayout;

pub struct Qwen4Prefix<'e, 'a> {
    engine: &'e Qwen4Engine<'a>,
    /// Per paged layer: records, pooled block keys.
    paged: Vec<PagedCache>,
    mark_bytes: usize,
    mark_layout: MarkLayout,
    record: cuteafd_core::PrefixIdentity,
    arenas: Vec<Rc<Allocation<'a>>>,
    slots: usize,
    /// Per execution owner: the prefix copy stream, fenced against that owner's stream; and
    /// the owner index of each device.
    copies: crate::shared::prefix::PrefixCopies<'a>,
    owners: Vec<i32>,
}

/// All ring operations are validated before queueing. Capture copies raw
/// modulo spans and zeros their complement in the mark, not the live ring.
#[derive(Debug, Clone, Copy)]
enum RingOp {
    Copy { dst: CuteafdDeviceBuffer, src: CuteafdDeviceBuffer },
    Zero(CuteafdDeviceBuffer),
}

fn ring_ops(layout: WarmRingLayout, live: &[CuteafdDeviceBuffer], marks: &[CuteafdDeviceBuffer],
    valid: Option<CommittedInterval>, capture: bool) -> Result<Vec<RingOp>> {
    ensure!(live.len() == layout.planes() && marks.len() == layout.planes(), "Qwen warm ring plane count mismatch");
    let plan = layout.copy_plan(valid);
    let mut ops = Vec::new();
    for (&live, &mark) in live.iter().zip(marks) {
        ensure!(live.bytes == layout.plane_bytes() && mark.bytes == live.bytes && live.device_id == mark.device_id,
            "Qwen warm ring plane extent or owner mismatch");
        for range in &plan.copy {
            let from = view(live, range.start, range.len())?;
            let to = view(mark, range.start, range.len())?;
            let (dst, src) = if capture { (to, from) } else { (from, to) };
            ops.push(RingOp::Copy { dst, src });
        }
        if capture {
            for range in &plan.zero {
                ops.push(RingOp::Zero(view(mark, range.start, range.len())?));
            }
        }
    }
    Ok(ops)
}

/// The actual MarkLayout shared by device and host marks. The source plane
/// extents must match the typed witness, and all live on the target owner.
fn append_warm_regions(mut regions: Vec<(i32, usize)>, target: MarkLayout, planes: &[CuteafdDeviceBuffer],
    layout: WarmRingLayout, marks: CombinedMarks) -> Result<MarkLayout> {
    let [(device, _)] = target.owners.as_slice() else {
        anyhow::bail!("Qwen4 warm DFlash2 requires one target mark owner");
    };
    ensure!(planes.len() == layout.planes()
        && planes.iter().all(|p| p.device_id == *device && p.bytes == layout.plane_bytes()),
        "Qwen4 warm DFlash2 plane extent or owner differs from layout");
    regions.extend(planes.iter().map(|p| (p.device_id, p.bytes)));
    let combined = MarkLayout::new(&regions)?;
    ensure!(combined.owners.len() == 1 && combined.bytes as u64 == marks.mark_bytes
        && (target.bytes as u64).checked_add(layout.mark_bytes()) == Some(marks.mark_bytes),
        "Qwen4 warm DFlash2 runtime mark geometry differs from admitted owner");
    Ok(combined)
}

/// Device copies `(owner, destination, source)` queued as one batch.
type Copies = Vec<(usize, CuteafdDeviceBuffer, CuteafdDeviceBuffer)>;

/// One allocation unit of every paged cache.
fn unit_bytes(paged: &[PagedCache]) -> usize {
    paged.iter().map(|cache| UNIT_PAGES * cache.width.page + POOL_PAGE_BYTES).sum()
}

impl<'e, 'a> Qwen4Prefix<'e, 'a> {
    fn label(engine: &Qwen4Engine<'_>) -> &'static str {
        match engine.cfg.architecture {
            cuteafd_loader_qwen4::families::qwen4::config::Qwen4Architecture::Moe => "Qwen4 MoE",
            cuteafd_loader_qwen4::families::qwen4::config::Qwen4Architecture::FlashNext => "Qwen 3.8 Flash Next",
        }
    }

    /// The ordinary target format remains authoritative. A warm mark has an
    /// additional typed draft record format; its full identity lives in Meta.
    fn target_record(engine: &Qwen4Engine<'_>, owners: usize) -> cuteafd_core::PrefixIdentity {
        let cfg = &engine.cfg;
        let target = identity(cfg.architecture, engine.kv_format, cfg.kv_heads, cfg.head_dim, engine.weights.mtp.is_some(), owners)
            .with_rht128_digest(engine.rht128_digest());
        if engine.head_split_kv() { target.with_split(cuteafd_core::KvSplit::Heads { ranks: owners }) } else { target }
    }

    /// One existing positional arena owner, target regions followed by the
    /// drafter's physical planes. Refuse any mismatch before allocation.
    fn combined_mark_layout(engine: &Qwen4Engine<'_>, regions: Vec<(i32, usize)>) -> Result<MarkLayout> {
        let target = MarkLayout::new(&regions)?;
        let Some(draft) = engine.dflash() else { return Ok(target); };
        let Some(warm) = draft.warm_mark() else { return Ok(target); };
        ensure!(engine.weights.mtp.is_none() && engine.kv_format.bms_layout().is_none()
            && engine.owner_streams().len() == 1, "Qwen4 warm DFlash2 requires one non-BMS target without MTP");
        let planes = draft.warm_planes(0)?;
        let combined = append_warm_regions(regions, target, &planes, warm.layout(), warm.marks)?;
        engine.state_stream(combined.owners[0].0)?;
        ensure!(warm.identity.target_records() == Self::target_record(engine, 1),
            "Qwen4 warm DFlash2 target record identity differs from actual runtime");
        Ok(combined)
    }

    /// Resolve the real owner geometry without allocating the mark arenas.
    pub(super) fn geometry(engine: &Qwen4Engine<'_>) -> Result<FamilyLayout> {
        let label = Self::label(engine);
        let paged = engine.paged_buffers();
        ensure!(!paged.is_empty(), "{label} without a full-attention layer");
        let regions = engine.snapshot_regions(0);
        let bms_regions = engine.bms_mark_regions(0)?;
        let all_regions: Vec<_> = regions.iter().map(|r| (r.device_id, r.bytes))
            .chain(bms_regions.iter().map(|(r, _)| (r.device_id, r.bytes))).collect();
        let mark = Self::combined_mark_layout(engine, all_regions)?;
        ensure!(mark.bytes > 0, "{label} without GDN state");
        Ok(FamilyLayout { open_page: cuteafd_core::prefix::OpenPageRows::of(engine.kv_format.bms_layout().is_some(), true), page_rows: UNIT_ROWS, pages: engine.pool_pages,
            page_bytes: unit_bytes(&paged),
            mark_bytes: mark.bytes, draft_bytes: 0, rule: ReuseRule::EXACT,
            mark_store: MarkStore::Arena, page_owners: Default::default(), draft_page_bytes: 0 })
    }

    /// The family over `engine`'s buffers with a device arena of `slots(mark_bytes)` marks.
    pub fn new(engine: &'e Qwen4Engine<'a>, slots: impl FnOnce(usize) -> usize) -> Result<Self> {
        let _memory_scope = cuteafd_ffi::memory_ledger::scope("prefix");
        let label = Self::label(engine);
        let paged = engine.paged_buffers();
        ensure!(!paged.is_empty(), "{label} without a full-attention layer");
        let state_regions = engine.snapshot_regions(0);
        let bms_regions = engine.bms_mark_regions(0)?;
        for buffer in paged.iter().flat_map(|cache| &cache.planes).chain(&state_regions).chain(bms_regions.iter().map(|(b, _)| b)) {
            engine.state_stream(buffer.device_id)?;
        }
        for PagedCache { width, planes: [records, pools] } in &paged {
            ensure!(records.bytes >= engine.pages * width.page
                && pools.bytes >= engine.pool_pages * POOL_PAGE_BYTES, "attention cache buffers smaller than the units");
        }
        let all_regions: Vec<_> = state_regions.iter().map(|r| (r.device_id, r.bytes))
            .chain(bms_regions.iter().map(|(r, _)| (r.device_id, r.bytes))).collect();
        let mark_layout = Self::combined_mark_layout(engine, all_regions)?;
        let mark_bytes = mark_layout.bytes;
        ensure!(mark_bytes > 0, "{label} without GDN state");
        let slots = slots(mark_bytes);
        let target_record = Self::target_record(engine, engine.owner_streams().len());
        let record = if let Some(warm) = engine.dflash().and_then(|draft| draft.warm_mark()) {
            ensure!(slots as u64 == warm.marks.slots
                && (mark_bytes as u64).checked_mul(slots as u64) == Some(warm.marks.owner_bytes),
                "Qwen4 warm DFlash2 runtime mark slots differ from admitted owner");
            warm.layout().prefix_identity(target_record)?
        } else { target_record };
        let arenas = if slots == 0 { Vec::new() } else {
            mark_layout.owners.iter().map(|&(id, bytes)| {
                let bytes = slots.checked_mul(bytes).context("Qwen mark arena overflow")?;
                Allocation::new(Device { library: engine.library, id }, bytes, Tag::prefix("qwen4/prefix-marks")).map(Rc::new)
            }).collect::<Result<Vec<_>>>()?
        };
        let streams = engine.owner_streams();
        let copies = crate::shared::prefix::PrefixCopies::new(engine.library, streams.iter()
            .map(|&(device, stream)| vec![crate::shared::prefix::Reader { device, stream }]).collect())?;
        let owners = streams.into_iter().map(|(device, _)| device).collect();
        Ok(Self { engine, paged, mark_bytes, mark_layout, record, arenas, slots, copies, owners })
    }

    pub fn mark_bytes(&self) -> usize {
        self.mark_bytes
    }

    pub fn page_bytes(&self) -> usize {
        unit_bytes(&self.paged)
    }

    pub fn slots(&self) -> usize {
        self.slots
    }

    /// Adds a copy to `copies` on its device's owner.
    fn copy(&self, copies: &mut Copies, dst: CuteafdDeviceBuffer, src: CuteafdDeviceBuffer) -> Result<()> {
        ensure!(dst.bytes == src.bytes && dst.device_id == src.device_id, "Qwen snapshot region mismatch");
        let owner = self.owners.iter().position(|&device| device == dst.device_id)
            .context("Qwen snapshot device without an execution owner")?;
        copies.push((owner, dst, src));
        Ok(())
    }

    /// Queues `copies` on their owners' prefix copy streams.
    fn submit(&self, copies: &Copies) -> Result<()> {
        // SAFETY: views belong to retained allocations of their owner's device (checked by
        // `view`); the cache drains the copy streams before it hands that storage to anyone.
        unsafe { self.copies.copy_d2d(copies) }
    }

    /// The device ranges of one unit, per paged layer: records, pooled keys.
    fn unit_ranges(&self, unit: u32) -> Result<Vec<[CuteafdDeviceBuffer; 2]>> {
        unit_ranges_of(&self.paged, unit as usize)
    }

    /// Root full-attention KV arenas (`dmabuf_exportable_exact_raw` when `KV_TIER=spark|spark-ddr5`).
    pub fn kv_owners(&self) -> Vec<Rc<Allocation<'a>>> {
        self.engine.kv_owners()
    }

    /// Positional-mark device arenas (GDN/PLE/index-tail/BMS open-page marks) registered for
    /// host DDR5 vaulted-mark transfers under `KV_TIER=spark`.
    pub fn mark_owners(&self) -> Vec<Rc<Allocation<'a>>> {
        self.arenas.clone()
    }

    pub fn snapshot_owners(&self) -> Vec<Rc<Allocation<'a>>> {
        let mut owners = self.engine.snapshot_owners();
        owners.extend(self.arenas.iter().cloned());
        owners
    }

    fn mark_buffers(&self, slot: MarkSlot) -> Result<Vec<CuteafdDeviceBuffer>> {
        ensure!((slot.0 as usize) < self.slots, "mark slot {} of {}", slot.0, self.slots);
        self.mark_layout.regions.iter().map(|&(owner, offset, bytes)| {
            let stride = self.mark_layout.owners[owner].1;
            let arena = self.arenas.get(owner).context("no mark arena")?;
            view(arena.buffer, slot.0 as usize * stride + offset, bytes)
        }).collect()
    }

    /// Copy global state-region order (plus any BMS open-page staging segments) without
    /// inter-device copies or approximation.
    fn move_mark(&self, slot: MarkSlot, state: i32, capture: bool) -> Result<()> {
        self.move_mark_at(slot, state, 0, capture)
    }

    fn move_mark_at(&self, slot: MarkSlot, state: i32, len: usize, capture: bool) -> Result<()> {
        ensure!(state >= 0 && (state as usize) < self.engine.slots, "state slot {state} of {}", self.engine.slots);
        let state_idx = state as usize;
        let regions = self.engine.snapshot_regions(state_idx);
        let bms_regions = self.engine.bms_mark_regions(state_idx)?;
        let marks = self.mark_buffers(slot)?;
        let ring_planes = self.engine.dflash().and_then(|draft| draft.warm_mark()).map_or(0, |warm| warm.layout().planes());
        let target_count = regions.len() + bms_regions.len();
        ensure!(target_count + ring_planes == marks.len(), "Qwen snapshot region count changed");
        let (target_marks, _) = marks.split_at(target_count);
        let (state_marks, bms_marks) = target_marks.split_at(regions.len());
        let mut copies = Copies::new();
        for (region, &mark) in regions.into_iter().zip(state_marks) {
            if capture { self.copy(&mut copies, mark, region)?; } else { self.copy(&mut copies, region, mark)?; }
        }
        self.submit(&copies)?;
        for ((slot_buf, segment), &mark_buf) in bms_regions.into_iter().zip(bms_marks) {
            let owner = self.owners.iter().position(|&device| device == slot_buf.device_id)
                .context("Qwen BMS snapshot device without an execution owner")?;
            // SAFETY: `slot_buf` and `mark_buf` are checked views of live rank staging and mark
            // arenas, drained before callers reuse either buffer.
            unsafe {
                crate::shared::bms_kernels::copy_open_page(
                    &self.copies, self.engine.library, owner, segment, slot_buf, mark_buf, len, capture,
                )?;
            }
        }
        Ok(())
    }

    /// Same owner and copy stream as the target mark. The landed fence is
    /// queued before a restored interval is published to the drafter.
    fn move_warm_ring(&self, slot: MarkSlot, state: i32, frontier: usize, capture: bool,
        saved: Option<WarmDflashContext>) -> Result<()> {
        let Some(draft) = self.engine.dflash() else { return Ok(()); };
        let Some(warm) = draft.warm_mark() else { return Ok(()); };
        let state_idx = usize::try_from(state)?;
        if !capture { draft.invalidate_binding(state); }
        let valid = draft.restored_interval(saved, frontier);
        if !capture && valid.is_none() { return Ok(()); }
        let live = draft.warm_planes(state_idx)?;
        let marks = self.mark_buffers(slot)?;
        let first = marks.len().checked_sub(warm.layout().planes()).context("missing Qwen warm mark planes")?;
        let ops = ring_ops(warm.layout(), &live, &marks[first..], valid, capture)?;
        ensure!(self.owners.len() == 1 && live.iter().all(|p| p.device_id == self.owners[0]),
            "Qwen4 warm mark copies require the single coordinator owner");
        self.copies.ordered(0, |stream| {
            for op in ops {
                // SAFETY: checked views belong to separate retained allocations
                // of this device. PrefixCopies::ordered fences producer/readers;
                // the PrefixFamily::drain and PrefixCopies::copy_d2d lifetime
                // contracts keep these views live through queued copies.
                match op {
                    RingOp::Copy { dst, src } => unsafe { self.engine.library.copy_d2d_async(dst, src, src.bytes, stream)? },
                    RingOp::Zero(dst) => unsafe { self.engine.library.cuda_zero_bytes_async(dst, dst.bytes, stream)? },
                }
            }
            Ok(())
        })?;
        if !capture {
            draft.install_restored_interval(state_idx, frontier, valid.context("missing restored DFlash2 interval")?)?;
        }
        Ok(())
    }

}

#[derive(Debug, Clone, Default)]
pub struct Frontier {
    pub target: usize,
    pub predictors: Vec<usize>,
    pub pending: bool,
    pub warm: Option<WarmDflashContext>,
}

impl Frontier {
    fn valid_predictors(&self, mtp: bool) -> bool {
        match (mtp, self.predictors.as_slice()) {
            (false, []) => !self.pending,
            (true, [frontier]) => *frontier <= self.target && (!self.pending || self.supports_predictors(self.target)),
            _ => false,
        }
    }

    pub fn supports_predictors(&self, frontier: usize) -> bool {
        // Row P-1 consumes token(P), which is outside the retained prefix.
        // Only the unconsumed hidden row is valid for arbitrary continuations.
        self.target == frontier && frontier > 0 && self.pending
            && self.predictors.as_slice() == [frontier - 1]
    }
}

impl PrefixFamily<Frontier> for Qwen4Prefix<'_, '_> {
    type Placement = Qwen4Placement;

    fn write_frontier(&self, len: usize) -> usize {
        if self.engine.kv_format.bms_layout().is_some() {
            cuteafd_core::bms_write_frontier(len)
        } else if self.engine.weights.mtp.is_some() {
            len.saturating_sub(1)
        } else {
            len
        }
    }

    fn record_format(&self) -> cuteafd_core::PrefixIdentity {
        self.record
    }

    fn kv_tier_spec(&self) -> cuteafd_engine::prefix::FamilyKvTierSpec {
        let layout = self.layout();
        let has_parity = layout.page_owners == cuteafd_engine::prefix::PageOwners::Parity;
        let has_draft_pages = layout.draft_bytes > 0 || layout.draft_page_bytes > 0;
        if self.engine.weights.mtp.is_some() {
            return cuteafd_engine::prefix::FamilyKvTierSpec::unsupported(
                "qwen4",
                cuteafd_engine::prefix::KvTierPageKind::GqaHybridWithMarks,
                true,
                layout.mark_bytes > 0,
                has_parity,
                true,
                "Qwen4 KV_TIER does not support native MTP (MTP drafter KV arena & lagging frontier are not yet vaulted; set SPECULATOR=off or dflash2; #1521)",
            );
        }
        if self.engine.dflash().and_then(|draft| draft.warm_mark()).is_some() {
            return cuteafd_engine::prefix::FamilyKvTierSpec::unsupported(
                "qwen4",
                cuteafd_engine::prefix::KvTierPageKind::GqaHybridWithMarks,
                true,
                layout.mark_bytes > 0,
                has_parity,
                true,
                "Qwen4 KV_TIER does not support warm DFlash2 (--qwen4-moe-prefix-draft ring marks are not yet vaulted; use cold DFlash2 or SPECULATOR=off; #1521)",
            );
        }
        if self.engine.elastic_vmm().is_some() {
            return cuteafd_engine::prefix::FamilyKvTierSpec::unsupported(
                "qwen4",
                cuteafd_engine::prefix::KvTierPageKind::GqaHybridWithMarks,
                true,
                layout.mark_bytes > 0,
                has_parity,
                has_draft_pages,
                "Qwen4 KV_TIER does not support ELASTIC_VMM=on (use ELASTIC_VMM=off or KV_TIER=off; #1521)",
            );
        }
        if layout.mark_bytes == 0 || has_draft_pages {
            return cuteafd_engine::prefix::FamilyKvTierSpec::unsupported(
                "qwen4",
                cuteafd_engine::prefix::KvTierPageKind::GqaHybridWithMarks,
                true,
                layout.mark_bytes > 0,
                has_parity,
                has_draft_pages,
                cuteafd_engine::prefix::family_kv_tier_summary_reason("qwen4"),
            );
        }
        cuteafd_engine::prefix::FamilyKvTierSpec::supported_with_marks_spark_and_host_ddr5(
            "qwen4",
            cuteafd_engine::prefix::KvTierPageKind::GqaHybridWithMarks,
            UNIT_ROWS as u16,
            has_parity,
            false,
        )
    }

    fn layout(&self) -> FamilyLayout {
        FamilyLayout { open_page: cuteafd_core::prefix::OpenPageRows::of(self.engine.kv_format.bms_layout().is_some(), true),
            page_rows: UNIT_ROWS,
            pages: self.engine.pool_pages,
            page_bytes: self.page_bytes(),
            mark_bytes: self.mark_bytes,
            draft_bytes: 0,
            rule: ReuseRule::EXACT,
            mark_store: MarkStore::Arena,
            page_owners: Default::default(), draft_page_bytes: 0,
        }
    }

    fn pages<'p>(&self, placement: &'p Qwen4Placement) -> &'p [u32] {
        &placement.units
    }

    /// Step tables are rebuilt from the expanded pages; the unit count picks a captured graph.
    fn extend_pages(&self, placement: &mut Qwen4Placement, units: &[u32]) -> Result<(), BoxError> {
        placement.extend(units);
        Ok(())
    }

    fn commit_point(&self, placement: &Qwen4Placement) -> usize {
        placement.state_len.min(placement.len)
    }

    fn capture_meta(&self, placement: &Qwen4Placement, len: usize) -> Result<Frontier, BoxError> {
        if len != placement.len || len != placement.state_len {
            return Err("Qwen snapshot target frontier mismatch".into());
        }
        let state = usize::try_from(placement.slot)?;
        Ok(Frontier { target: len, predictors: self.engine.weights.mtp.as_ref()
            .map(|_| vec![placement.mtp_frontier.get()]).unwrap_or_default(),
            pending: self.engine.weights.mtp.is_some() && len > 0 && placement.mtp_snapshot_pending.get()
                && placement.mtp_frontier.get() == len - 1,
            warm: self.engine.dflash().and_then(|draft| draft.capture_warm(state, len)) })
    }

    fn restore_with(&self, mark: Option<&Mark>, saved: Option<&Frontier>, placement: &mut Qwen4Placement,
        plan: &RestorePlan, _context: &RestoreContext<'_>) -> Result<(), BoxError> {
        let saved = saved.ok_or("Qwen snapshot predictor metadata absent")?;
        if saved.target != plan.resume() || !saved.valid_predictors(self.engine.weights.mtp.is_some()) {
            return Err("Qwen snapshot frontier metadata mismatch".into());
        }
        let Some(Mark::Slot(slot)) = mark else { return Err("Qwen snapshot mark absent".into()); };
        self.restore(Some(*slot), placement, plan.resume())?;
        placement.mtp_frontier.set(saved.predictors.first().copied().unwrap_or(0));
        placement.mtp_snapshot_pending.set(saved.pending);
        self.move_warm_ring(*slot, placement.slot, plan.resume(), false, saved.warm)?;
        Ok(())
    }

    fn capture(&self, slot: MarkSlot, placement: &Qwen4Placement, len: usize) -> Result<(), BoxError> {
        if len != placement.len || len != placement.state_len {
            return Err(format!("capture at {len}: the placement holds {} rows, its state {}", placement.len,
                placement.state_len).into());
        }
        let state = usize::try_from(placement.slot)?;
        self.move_mark_at(slot, placement.slot, len, true)?;
        let warm = self.engine.dflash().and_then(|draft| draft.capture_warm(state, len));
        Ok(self.move_warm_ring(slot, placement.slot, len, true, warm)?)
    }

    fn restore(&self, mark: Option<MarkSlot>, placement: &mut Qwen4Placement, len: usize) -> Result<(), BoxError> {
        let Some(slot) = mark else {
            let label = Self::label(self.engine);
            return Err(format!("{label} restores exact snapshots with their GDN state").into());
        };
        if len == 0 || len.div_ceil(UNIT_ROWS) > placement.units.len() {
            return Err(format!("restore of {len} rows into {} units", placement.units.len()).into());
        }
        // Low-level direct mark restore restores target state only.
        if let Some(draft) = self.engine.dflash() { draft.invalidate_binding(placement.slot); }
        self.move_mark(slot, placement.slot, false)?;
        placement.len = len;
        placement.state_len = len;
        Ok(())
    }

    fn copy_rows(&self, copy: TailCopy) -> Result<(), BoxError> {
        let blocks = copy.rows / BLOCK;
        let bms = self.engine.kv_format.bms_layout().is_some();
        let mut copies = Copies::new();
        for &PagedCache { width, planes: [records, pools] } in &self.paged {
            let unit_kv_bytes = UNIT_PAGES * width.page;
            if bms {
                let full_pages = copy.rows / PAGE_ROWS;
                let rem = copy.rows % PAGE_ROWS;
                let from_base = copy.from as usize * unit_kv_bytes;
                let to_base = copy.to as usize * unit_kv_bytes;
                if full_pages > 0 {
                    let bytes = full_pages * width.page;
                    self.copy(&mut copies, view(records, to_base, bytes)?, view(records, from_base, bytes)?)?;
                }
                if rem > 0 {
                    let sub_offset = full_pages * width.page;
                    let rec_bytes = rem * width.record;
                    self.copy(&mut copies, view(records, to_base + sub_offset, rec_bytes)?,
                        view(records, from_base + sub_offset, rec_bytes)?)?;
                    let hdr_offset = PAGE_ROWS * width.record;
                    let hdr_bytes = width.page - hdr_offset;
                    if hdr_bytes > 0 {
                        self.copy(&mut copies, view(records, to_base + sub_offset + hdr_offset, hdr_bytes)?,
                            view(records, from_base + sub_offset + hdr_offset, hdr_bytes)?)?;
                    }
                }
            } else {
                let row = width.record;
                self.copy(&mut copies, view(records, copy.to as usize * UNIT_ROWS * row, copy.rows * row)?,
                    view(records, copy.from as usize * UNIT_ROWS * row, copy.rows * row)?)?;
            }
            // The complete blocks' pooled keys.
            if blocks > 0 {
                let (from, to) = (copy.from as usize * POOL_PAGE_BYTES, copy.to as usize * POOL_PAGE_BYTES);
                self.copy(&mut copies, view(pools, to, blocks * BLOCK_KEY_BYTES)?,
                    view(pools, from, blocks * BLOCK_KEY_BYTES)?)?;
            }
        }
        Ok(self.submit(&copies)?)
    }

    fn drain(&self) -> Result<(), BoxError> {
        Ok(self.copies.drain()?)
    }

    fn page_segments(&self, page: u32) -> Vec<DeviceRange> {
        self.unit_ranges(page).unwrap_or_default().into_iter().flatten()
            .map(|b| DeviceRange { addr: b.ptr as u64, bytes: b.bytes }).collect()
    }

    fn mark_segments(&self, slot: MarkSlot) -> Vec<DeviceRange> {
        self.mark_buffers(slot).unwrap_or_default().into_iter()
            .map(|buffer| DeviceRange { addr: buffer.ptr as u64, bytes: buffer.bytes }).collect()
    }
}

/// One continued prefill: every layer's output digest, every row's logits digest and argmax,
/// and the last row.
pub struct SuffixRun {
    pub layers: Vec<u64>,
    pub logits: u64,
    pub argmax: Vec<usize>,
    pub last: Vec<f32>,
}

/// Prefill `tokens` into `placement` in chunks of `chunk` rows, digesting each layer's streams
/// and (with `logits`) every row's logits.
pub fn prefill_digest(engine: &Qwen4Engine<'_>, placement: &mut Qwen4Placement, tokens: &[u32], chunk: usize,
    logits: bool) -> Result<SuffixRun> {
    use std::hash::{Hash, Hasher};
    let vocab = engine.cfg.vocab_size;
    let mut hashers: Vec<std::collections::hash_map::DefaultHasher> = Vec::new();
    let mut logit_hash = std::collections::hash_map::DefaultHasher::new();
    let (mut argmax, mut last) = (Vec::new(), Vec::new());
    for part in tokens.chunks(chunk) {
        let mut on_layer = |layer: usize, rows: &[u8]| -> Result<()> {
            if hashers.len() <= layer {
                hashers.resize_with(layer + 1, Default::default);
            }
            rows.hash(&mut hashers[layer]);
            Ok(())
        };
        if logits {
            let consumer = crate::shared::probe::CallbackRows::new(|_position, values: &[f32]| {
                ensure!(values.len() == vocab, "resume logits vocabulary differs");
                values.iter().for_each(|v| v.to_bits().hash(&mut logit_hash));
                argmax.push(values.iter().enumerate().max_by(|x, y| x.1.total_cmp(y.1)).map_or(0, |(i, _)| i));
                last.clear();
                last.extend_from_slice(values);
                Ok(())
            });
            let position = placement.len + 1;
            engine.prefill_consumer(placement, part, Some(&mut on_layer), None, part.len(),
                crate::shared::probe::ScoringRows { consumer: &consumer, position })?
                .context("the resume check needs every layer")?;
        } else {
            engine.prefill_forced(placement, part, Some(&mut on_layer), None, 1)?
                .context("the resume check needs every layer")?;
        }
    }
    Ok(SuffixRun { layers: hashers.iter().map(Hasher::finish).collect(), logits: logit_hash.finish(), argmax, last })
}

fn download(engine: &Qwen4Engine<'_>, range: CuteafdDeviceBuffer) -> Result<Vec<u8>> {
    let stream = engine.stream_for_device(range.device_id)?;
    stream.drain()?;
    let mut bytes = vec![0u8; range.bytes];
    stream.copy_d2h(&mut bytes, range)?;
    Ok(bytes)
}

/// Every byte of state slot `slot` (GDN conv and recurrent state per layer, PLE conv state, index tails).
fn slot_state(engine: &Qwen4Engine<'_>, slot: i32) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    for region in engine.slot_regions(usize::try_from(slot)?) {
        out.extend(download(engine, region)?);
    }
    Ok(out)
}

/// Every paged byte of `placement`'s first `len` rows (the records of each row, pooled
/// keys of each complete block), layer by layer, in position order. Without the MTP layer's
/// pages: a restored sequence's MTP history is the writer's (drafts only).
fn paged_rows(family: &Qwen4Prefix<'_, '_>, placement: &Qwen4Placement, len: usize) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let blocks = len / BLOCK;
    let layers = family.paged.len() - usize::from(family.engine.weights.mtp.is_some());
    for (u, &unit) in placement.units.iter().enumerate().take(len.div_ceil(UNIT_ROWS)) {
        let rows = (len - u * UNIT_ROWS).min(UNIT_ROWS);
        let unit_blocks = (blocks.saturating_sub(u * PAGE_ROWS)).min(PAGE_ROWS);
        for (ranges, cache) in family.unit_ranges(unit)?.iter().zip(&family.paged).take(layers) {
            if family.engine.kv_format.bms_layout().is_some() {
                let raw = download(family.engine, ranges[0])?;
                let full_pages = rows / PAGE_ROWS;
                let rem = rows % PAGE_ROWS;
                let page_bytes = cache.width.page;
                out.extend_from_slice(&raw[..full_pages * page_bytes]);
                if rem > 0 {
                    let sub = full_pages * page_bytes;
                    out.extend_from_slice(&raw[sub..sub + rem * cache.width.record]);
                    let hdr = sub + PAGE_ROWS * cache.width.record;
                    out.extend_from_slice(&raw[hdr..sub + page_bytes]);
                }
            } else {
                out.extend_from_slice(&download(family.engine, ranges[0])?[..rows * cache.width.record]);
            }
            out.extend_from_slice(&download(family.engine, ranges[1])?[..unit_blocks * BLOCK_KEY_BYTES]);
        }
    }
    Ok(out)
}

pub fn packed_state(engine: &Qwen4Engine<'_>, placement: &Qwen4Placement) -> Result<Vec<u8>> {
    let family = Qwen4Prefix::new(engine, |_| 0)?;
    let mut bytes = slot_state(engine, placement.slot)?;
    bytes.extend(paged_rows(&family, placement, placement.len)?);
    if engine.weights.mtp.is_some() {
        let frontier = placement.mtp_frontier.get();
        bytes.extend(frontier.to_le_bytes());
        bytes.push(u8::from(placement.mtp_snapshot_pending.get()));
        let slot = usize::try_from(placement.slot)?;
        bytes.extend(download(engine, engine.mtp_tail_region(slot).context("Qwen MTP index tail")?)?);
        if placement.mtp_snapshot_pending.get() {
            let pending = engine.snapshot_regions(slot).last().copied().context("Qwen MTP pending snapshot region")?;
            bytes.extend(download(engine, pending)?);
        }
        for (u, &unit) in placement.units.iter().enumerate().take(frontier.div_ceil(UNIT_ROWS)) {
            let rows = (frontier - u * UNIT_ROWS).min(UNIT_ROWS);
            let blocks = (frontier / BLOCK).saturating_sub(u * PAGE_ROWS).min(PAGE_ROWS);
            let mtp = last_layer(&family.unit_ranges(unit)?)?;
            bytes.extend_from_slice(&download(engine, mtp[0])?[..rows * engine.mtp_kv_width.record]);
            bytes.extend_from_slice(&download(engine, mtp[1])?[..blocks * BLOCK_KEY_BYTES]);
        }
    }
    Ok(bytes)
}

/// One `--resume-at` case.
pub struct ResumeCase {
    pub at: usize,
    pub n: usize,
    pub chunk: usize,
}

/// qwen4-golden --resume-at P: prefill `tokens[..P]` into sequence A, capture its snapshot
/// (shared units, the copied tail unit, the state mark), restore it into sequence B (its own
/// state slot, pool-page mapping and recomputed n-gram history), continue both with the same
/// chunks and `decode` greedy single-row steps, and compare every layer's rows, every logit,
/// every paged row, the state slot and the mark round trip byte for byte (a restore must be
/// exact). A straight prefill without the boundary at P is reported too (informational:
/// chunking changes may round differently). With `cold`, B is prefilled from scratch on its own
/// units instead (no restore): the floor of what the kernels themselves vary. Each case runs
/// `repeat` times on fresh sequences. Returns whether every case passed.
pub fn resume_check(engine: &Qwen4Engine<'_>, tokens: &[u32], cases: &[ResumeCase], decode: usize, cold: bool,
    repeat: usize) -> Result<bool> {
    ensure!(engine.weights.layers.len() == engine.cfg.layers, "--resume-at needs every layer");
    let family = Qwen4Prefix::new(engine, |_| 2)?;
    let mut allocator = Allocator::new(engine.pages, engine.slots, &engine.cfg);
    let mut passed = true;
    for case in cases {
        if engine.weights.mtp.is_some() && case.at >= 3 {
            drafting_resume_check(engine, &family, &mut allocator, tokens, case.at)?;
        }
        match resume_case(engine, &family, &mut allocator, tokens, case, decode, cold, repeat) {
            Ok(ok) => passed &= ok,
            Err(error) => {
                println!("resume at {} of {} (chunks of {}): FAILED: {error:#}", case.at, case.n, case.chunk);
                passed = false;
            }
        }
    }
    Ok(passed)
}

/// Native byte oracle: a two-row accepted turn must execute its first pending
/// pair and retain only its final hidden row, just like a cold canonical prefix.
fn drafting_resume_check(engine: &Qwen4Engine<'_>, family: &Qwen4Prefix<'_, '_>, allocator: &mut Allocator,
    tokens: &[u32], at: usize) -> Result<()> {
    use super::speculate::{self, MtpSeq};
    ensure!(at >= 3 && at < tokens.len(), "MTP resume needs at least three target rows");
    let err = |error: BoxError| anyhow::anyhow!("{error}");
    let mut writer = allocator.admit(at + 1)?;
    let mut cold = allocator.admit(at + 1)?;
    let mut writer_seq = MtpSeq::default();
    let mut cold_seq = MtpSeq::default();
    let writer_slot = writer.slot;
    for (placement, seq) in [(&mut writer, &mut writer_seq), (&mut cold, &mut cold_seq)] {
        for start in (0..at - 2).step_by(64) {
            let end = (start + 64).min(at - 2);
            engine.prefill(placement, &tokens[start..end])?;
            speculate::prefill_chunk(engine, placement, start, &tokens[start..end], Some(tokens[end]), seq)?;
        }
        engine.verify(&mut [(placement, &tokens[at - 2..at])], None)?;
        if placement.slot == writer_slot {
            // Production accept stashes two rows, then executes all but the
            // last before the turn snapshot is published.
            speculate::accept(engine, &mut [speculate::Verified { placement, seq,
                start: at - 2, history: history_of(&engine.cfg, &tokens[..at - 2]),
                rows: &tokens[at - 2..at], first_row: 0, kept: Some((2, tokens[at])),
                finished: true, neural: true }], false)?;
        } else {
            // Cold oracle writes canonical row P-2 directly from the target,
            // and preserves hidden(P-1), without normalization or accept.
            engine.mtp_stash(true, &[(placement.slot, 1, 1, 0)])?;
            let rows = vec![super::engine::MtpRow { position: at - 2, token: tokens[at - 1], source: 0 }];
            engine.mtp_step(true, &[super::engine::MtpGroup { placement, rows }], super::engine::MtpSource::Target,
                &[], super::engine::MtpTokens::Host(&tokens[at - 1..at]),
                super::engine::MtpOut::Download { logits: false })?;
            placement.mtp_frontier.set(at - 1);
            placement.mtp_snapshot_pending.set(true);
        }
    }
    let saved = family.capture_meta(&writer, at).map_err(err)?;
    ensure!(saved.supports_predictors(at), "drafting writer did not publish complete MTP state");
    family.capture(MarkSlot(0), &writer, at).map_err(err)?;
    // Compare only canonical live rows, not padding/proposal bytes beyond P-1.
    let canonical = |placement: &Qwen4Placement| -> Result<Vec<u8>> {
        let mut out = Vec::new();
        for region in engine.snapshot_regions(placement.slot as usize) { out.extend(download(engine, region)?); }
        for (index, &unit) in placement.units.iter().enumerate().take(at.div_ceil(UNIT_ROWS)) {
            let rows = (at - 1).saturating_sub(index * UNIT_ROWS).min(UNIT_ROWS);
            let blocks = ((at - 1) / BLOCK).saturating_sub(index * PAGE_ROWS).min(PAGE_ROWS);
            let mtp = last_layer(&family.unit_ranges(unit)?)?;
            for (range, len) in [(mtp[0], rows * engine.mtp_kv_width.record), (mtp[1], blocks * BLOCK_KEY_BYTES)] {
                out.extend_from_slice(&download(engine, range)?[..len]);
            }
        }
        Ok(out)
    };
    let expected = canonical(&cold)?;
    ensure!(canonical(&writer)? == expected, "two-row turn normalization differs from cold MTP state");
    allocator.release(cold);
    let (mut reader, copy) = allocator.fork(&writer, &tokens[..at], at + 1)?;
    if let Some(copy) = copy { family.copy_rows(copy).map_err(err)?; }
    let plan = RestorePlan { snapshot_end: at, target_end: at, lag: cuteafd_engine::prefix::LaggedState {
        source_end: at, replay_start: at }, fidelity: cuteafd_engine::prefix::RestoreFidelity::Exact };
    family.restore_with(Some(&Mark::Slot(MarkSlot(0))), Some(&saved), &mut reader, &plan,
        &RestoreContext { native_tokens: tokens, media: &[], approximate_from: None }).map_err(err)?;
    ensure!(canonical(&reader)? == expected, "drafting reader differs byte-exactly from cold MTP state");
    let mut resumed = MtpSeq::default();
    speculate::restore_pending(engine, &reader, at, None, &mut resumed)?;
    ensure!(resumed.pending == vec![(at - 1, 0)] && resumed.open, "restored MTP stash bookkeeping differs");
    allocator.release(reader);
    allocator.release(writer);
    // Exercise the production shared lookup, not just the metadata helper:
    // a no-spec writer has target bytes but no canonical predictor history.
    let mut cache = cuteafd_engine::prefix::PrefixCache::<crate::shared::prefix::CudaCopyEngine<'_>, Frontier>::new(
        family.layout(), cuteafd_engine::prefix::PrefixConfig { entries: 2, mark_slots: 2,
            keep_logits: false, min_tokens: 1 }, None)?;
    let place = |units| Qwen4Placement::new(units, 0, history_of(&engine.cfg, &[]));
    let mut target_only = cache.admit_cold(family, at, at + 1, place)?.placement;
    for part in tokens[..at].chunks(64) { engine.prefill(&mut target_only, part)?; }
    ensure!(cache.capture(family, cuteafd_engine::prefix::SnapshotKind::Turn, &tokens[..at],
        &target_only, cuteafd_engine::prefix::After::default())?, "Qwen target-only mark not retained");
    cache.release(family, &target_only.units)?;
    let compatible = |saved: &Frontier, frontier| saved.supports_predictors(frontier);
    let mut drafting = cache.admit_native_compatible(family, &tokens[..at + 1], &tokens[..at + 1], &[],
        at + 1, false, Some(&compatible), place)?;
    ensure!(drafting.resume == 0, "Qwen drafting reader restored target-only MTP pages");
    let mut draft_state = MtpSeq::default();
    for start in (0..at - 2).step_by(64) {
        let end = (start + 64).min(at - 2);
        engine.prefill(&mut drafting.placement, &tokens[start..end])?;
        speculate::prefill_chunk(engine, &drafting.placement, start, &tokens[start..end], Some(tokens[end]), &mut draft_state)?;
    }
    engine.verify(&mut [(&mut drafting.placement, &tokens[at - 2..at])], None)?;
    speculate::accept(engine, &mut [speculate::Verified { placement: &mut drafting.placement, seq: &mut draft_state,
        start: at - 2, history: history_of(&engine.cfg, &tokens[..at - 2]), rows: &tokens[at - 2..at],
        first_row: 0, kept: Some((2, tokens[at])), finished: true, neural: true }], false)?;
    ensure!(canonical(&drafting.placement)? == expected, "Qwen no-spec writer/drafting miss differs from cold MTP state");
    ensure!(cache.capture(family, cuteafd_engine::prefix::SnapshotKind::Turn, &tokens[..at],
        &drafting.placement, cuteafd_engine::prefix::After::default())?, "Qwen drafting turn not retained");
    cache.release(family, &drafting.placement.units)?;
    let restored = cache.admit_native_compatible(family, &tokens[..at + 1], &tokens[..at + 1], &[],
        at + 1, false, Some(&compatible), place)?;
    ensure!(restored.resume == at, "Qwen drafting reader missed its predictor-complete turn");
    ensure!(canonical(&restored.placement)? == expected, "Qwen shared drafting cache hit differs from cold MTP state");
    let pending_row = |placement: &Qwen4Placement| -> Result<Vec<u8>> {
        let [records, _] = last_layer(&family.unit_ranges(placement.units[(at - 1) / UNIT_ROWS])?)?;
        let offset = (at - 1) % UNIT_ROWS * engine.mtp_kv_width.record;
        download(engine, view(records, offset, engine.mtp_kv_width.record)?)
    };
    let retained_pending = pending_row(&restored.placement)?;
    let mut hit_seq = MtpSeq::default();
    speculate::restore_pending(engine, &restored.placement, at, Some(tokens[at]), &mut hit_seq)?;
    ensure!(restored.placement.mtp_frontier.get() == at && hit_seq.pending.is_empty(),
        "Qwen continuation did not consume its restored final hidden row");
    let peer_place = |units| Qwen4Placement::new(units, 1, history_of(&engine.cfg, &[]));
    let mut different = tokens[..at + 1].to_vec();
    different[at] = (different[at] + 1) % engine.cfg.vocab_size as u32;
    let peer = cache.admit_native_compatible(family, &different, &different, &[],
        at + 1, false, Some(&compatible), peer_place)?;
    ensure!(peer.resume == at && pending_row(&peer.placement)? == retained_pending,
        "Qwen first continuation mutated retained predictor row");
    let first_pending = pending_row(&restored.placement)?;
    let mut peer_seq = MtpSeq::default();
    speculate::restore_pending(engine, &peer.placement, at, Some(different[at]), &mut peer_seq)?;
    let check_place = |units| Qwen4Placement::new(units, 2, history_of(&engine.cfg, &[]));
    let check = cache.admit_native_compatible(family, &tokens[..at + 1], &tokens[..at + 1], &[],
        at + 1, false, Some(&compatible), check_place)?;
    ensure!(check.resume == at && pending_row(&check.placement)? == retained_pending,
        "Qwen interleaved continuation mutated retained predictor row");
    ensure!(canonical(&check.placement)? == expected && pending_row(&restored.placement)? == first_pending,
        "Qwen continuations do not own independent canonical predictor state");
    for placement in [&restored.placement, &peer.placement, &check.placement] {
        cache.release(family, &placement.units)?;
    }
    cache.clear(family)?;
    println!("Qwen MTP drafting turn restore at={at} stashed_rows=2 canonical_kv=true hidden_stash=true byte_exact=true");
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn resume_case(engine: &Qwen4Engine<'_>, family: &Qwen4Prefix<'_, '_>, allocator: &mut Allocator, tokens: &[u32],
    case: &ResumeCase, decode: usize, cold: bool, repeat: usize) -> Result<bool> {
    let &ResumeCase { at, n, chunk } = case;
    ensure!(at > 0 && at < n && n <= tokens.len(), "--resume-at {at} must lie inside the {n} prefilled tokens");
    let chunk = chunk.clamp(1, engine.prefill_rows);
    let embed = &tokens[..n];
    let err = |e: BoxError| anyhow::anyhow!("{e}");
    let repeat = repeat.max(1);
    let (mut identical, mut marks_identical, mut last) = (0, 0, None);
    for _ in 0..repeat {
        // A: prefill [0, P), capture, continue in place.
        let mut a = allocator.admit(n + decode)?;
        prefill_digest(engine, &mut a, &embed[..at], chunk, false)?;
        family.drain().map_err(err)?;
        let started = std::time::Instant::now();
        family.capture(MarkSlot(0), &a, at).map_err(err)?;
        // B: a second sequence restored from the snapshot (shared full units, its own tail and slot).
        let mut b = if cold {
            let mut b = allocator.admit(n + decode)?;
            prefill_digest(engine, &mut b, &embed[..at], chunk, false)?;
            family.capture(MarkSlot(1), &b, at).map_err(err)?;
            family.restore(Some(MarkSlot(1)), &mut b, at).map_err(err)?;
            b
        } else {
            let (mut b, copy) = allocator.fork(&a, &embed[..at], n + decode)?;
            if let Some(copy) = copy {
                family.copy_rows(copy).map_err(err)?;
            }
            family.restore(Some(MarkSlot(0)), &mut b, at).map_err(err)?;
            b
        };
        family.drain().map_err(err)?;
        let restore_ms = started.elapsed().as_secs_f64() * 1e3;
        ensure!(b.history == history_of(&engine.cfg, &embed[..at]) && b.history == a.history,
            "the recomputed n-gram history differs from the prefilled one");
        // The restored state reads back exactly as the captured one.
        family.capture(MarkSlot(1), &b, at).map_err(err)?;
        let mark = |slot: u32| -> Result<Vec<u8>> {
            let mut bytes = Vec::new();
            for region in family.mark_buffers(MarkSlot(slot))? {
                bytes.extend(download(engine, region)?);
            }
            Ok(bytes)
        };
        let mark_equal = mark(0)? == mark(1)?;
        // The state at P (every paged row and the state slot): what a restore must reproduce.
        let state_at = paged_rows(family, &a, at)? == paged_rows(family, &b, at)?
            && slot_state(engine, a.slot)? == slot_state(engine, b.slot)?;
        let straight = prefill_digest(engine, &mut a, &embed[at..], chunk, true)?;
        let restored = prefill_digest(engine, &mut b, &embed[at..], chunk, true)?;
        println!("resume suffix digest at {at} of {n} (chunks of {chunk}): logits straight {:016x}, restored {:016x}; layers straight {:016x?}, restored {:016x?}",
            straight.logits, restored.logits, straight.layers, restored.layers);
        let first_layer = straight.layers.iter().zip(&restored.layers).position(|(x, y)| x != y);
        let logits_equal = straight.logits == restored.logits;
        let max_diff = straight.last.iter().zip(&restored.last).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        // Greedy single-row decode steps from both (decode graphs, the restored pool mapping).
        let argmax = |l: &[f32]| l.iter().enumerate().max_by(|x, y| x.1.total_cmp(y.1)).map_or(0, |(i, _)| i as u32);
        let (mut next_a, mut next_b) = (argmax(&straight.last), argmax(&restored.last));
        let mut decode_equal = next_a == next_b;
        for _ in 0..decode {
            let before_a = a.len;
            let la = engine.verify(&mut [(&mut a, &[next_a][..])], None)?.context("decode logits")?;
            let before_b = b.len;
            let lb = engine.verify(&mut [(&mut b, &[next_b][..])], None)?.context("decode logits")?;
            if let Some(sealer) = engine.bms_sealer() {
                let mut seals = crate::shared::bms_seal::commit_seals(a.slot, &a.units, UNIT_ROWS, before_a, a.len)?;
                seals.extend(crate::shared::bms_seal::commit_seals(b.slot, &b.units, UNIT_ROWS, before_b, b.len)?);
                crate::shared::bms_seal::seal_commits(sealer, &seals)?;
            }
            decode_equal &= la.iter().zip(&lb).all(|(x, y)| x.to_bits() == y.to_bits());
            (next_a, next_b) = (argmax(&la), argmax(&lb));
        }
        let len = a.len;
        let paged_equal = paged_rows(family, &a, len)? == paged_rows(family, &b, len)?;
        let state_equal = slot_state(engine, a.slot)? == slot_state(engine, b.slot)?;
        println!("resume at {at} of {n} (chunks of {chunk}, {decode} decode steps): state at {at} {} | layers {} | \
            logits {} (last row max |diff| {max_diff:.3e}) | decode {} | paged rows 0..{len} {} | GDN/PLE state {} | \
            mark round trip {} ({} B), capture+restore {restore_ms:.1} ms", if state_at { "identical" } else { "DIFFERS" },
            first_layer.map_or("identical".to_string(), |l| format!("differ from layer {l}")),
            if logits_equal { "identical" } else { "DIFFER" }, if decode_equal { "identical" } else { "DIFFERS" },
            if paged_equal { "identical" } else { "DIFFER" }, if state_equal { "identical" } else { "DIFFERS" },
            if mark_equal { "identical" } else { "DIFFERS" }, family.mark_bytes());
        allocator.release(b);
        allocator.release(a);
        identical += usize::from(first_layer.is_none() && logits_equal && decode_equal && paged_equal && state_equal
            && mark_equal);
        marks_identical += usize::from(mark_equal && state_at);
        last = Some(restored);
    }
    let restored = last.context("no attempt")?;
    // C: one prefill with no boundary at P (chunking changes may round differently; informational).
    let mut c = allocator.admit(n)?;
    let whole = prefill_digest(engine, &mut c, embed, chunk, true)?;
    allocator.release(c);
    let x = &whole.argmax[at..];
    let agree = x.iter().zip(&restored.argmax).filter(|(p, q)| p == q).count();
    let last_equal = whole.last.iter().zip(&restored.last).all(|(p, q)| p.to_bits() == q.to_bits());
    println!("vs one straight prefill without the boundary at {at}: suffix top-1 agreement {agree}/{}, last row logits {}",
        x.len(), if last_equal { "identical" } else { "differ" });
    println!("resume at {at} of {n} (chunks of {chunk}): {identical}/{repeat} attempts byte-identical, mark round trip \
        and state at {at} identical in {marks_identical}/{repeat}{}", if cold { " [cold floor: B prefilled, not restored]" } else { "" });
    Ok(marks_identical == repeat && identical == repeat)
}

/// The full-attention K|V rows with their BF16 pooled block keys, the GDN and PLE state and the raw
/// index keys of the open block in the marks,
/// owned by whole layers across `owners` attention owners; with `--mtp` the MTP layer's pages
/// ride in the same rows.
fn identity(architecture: cuteafd_loader_qwen4::families::qwen4::config::Qwen4Architecture, kv: cuteafd_core::GqaRowServingLayout, kv_heads: usize, head_dim: usize, mtp: bool, owners: usize)
    -> cuteafd_core::PrefixIdentity {
    let records = cuteafd_core::KvRecords::gqa_serving_rows(kv, kv_heads, head_dim);
    cuteafd_core::PrefixIdentity::new(architecture.prefix_schema(), records)
        .with_draft(mtp.then_some(cuteafd_core::DraftRecords::new(cuteafd_core::DraftSpecies::NativeMtp, records)))
        .with_split(cuteafd_core::KvSplit::layers(owners))
}

#[cfg(test)]
mod identity_tests {
    #[test]
    fn predictor_metadata_matches_the_physical_mark() {
        use super::Frontier;
        let mark = |predictors: &[usize], pending| Frontier { target: 256, predictors: predictors.to_vec(), pending, warm: None };
        assert!(mark(&[], false).valid_predictors(false));
        assert!(mark(&[255], true).valid_predictors(true));
        assert!(mark(&[250], false).valid_predictors(true));
        for bad in [mark(&[], false), mark(&[255, 255], true), mark(&[254], true), mark(&[257], false)] {
            assert!(!bad.valid_predictors(true));
        }
        assert!(!mark(&[255], true).valid_predictors(false));
    }

    /// A snapshot that still pages its raw index keys has no tails: its name is refused.
    #[test]
    fn snapshots_with_paged_raw_index_keys_have_another_name() {
        use cuteafd_loader_qwen4::families::qwen4::config::Qwen4Architecture::{FlashNext, Moe};
        for (arch, old) in [(FlashNext, "qwen4_index_bf16_gdn_ple_v1"), (Moe, "qwen4_moe_index_bf16_gdn_ple_v1")] {
            let now = super::identity(arch, cuteafd_core::GqaRowServingLayout::Fp8, 2, 256, true, 1);
            let stored = cuteafd_core::PrefixIdentity { schema: old, ..now };
            assert_ne!(stored, now);
            assert!(now.to_string().contains("index_compact"), "{now}");
        }
    }

    /// The loader's warm DFlash2 target records are the runtime's own Qwen4 MoE identity
    /// (combined_mark_layout refuses any other at start), for every unrotated format.
    #[test]
    fn warm_dflash2_target_records_match_the_runtime_identity() {
        use cuteafd_core::GqaRowServingLayout::{Bf16, Fp8, I8, I8I4, I4};
        use cuteafd_loader_qwen4::families::qwen4::{config::Qwen4Architecture::Moe, draft_prefix::warm_target_records};
        for format in [Bf16, Fp8, I8, I8I4, I4] {
            assert_eq!(warm_target_records(format, 2, 256), super::identity(Moe, format, 2, 256, false, 1), "{format:?}");
        }
    }

    #[test]
    fn owner_split_mtp_and_layout_name_distinct_identities() {
        use cuteafd_core::{GqaRowServingLayout::{Bf16, Fp8, I8, I8I4, I4}, KvSplit};
        use cuteafd_loader_qwen4::{families::qwen4::config::Qwen4Architecture::FlashNext, families::qwen4::config::Qwen4Architecture::Moe};
        let one = super::identity(FlashNext, Fp8, 2, 256, false, 1);
        assert_eq!(one, super::identity(FlashNext, Fp8, 2, 256, false, 1));
        assert_ne!(one, super::identity(Moe, Fp8, 2, 256, false, 1));
        assert_eq!(one.split, KvSplit::Whole);
        let two = super::identity(FlashNext, Fp8, 2, 256, false, 2);
        assert_eq!(two.split, KvSplit::Layers { ranks: 2 });
        for other in [two, super::identity(FlashNext, Fp8, 2, 256, true, 1), super::identity(FlashNext, Bf16, 2, 256, false, 1)] {
            assert_ne!(other, one);
        }
        assert_eq!(one.kv.record_bytes(), Some(1040));
        let mut identities = Vec::new();
        for format in [Bf16, Fp8, I8, I8I4, I4] {
            let id = super::identity(FlashNext, format, 2, 256, true, 2);
            assert!(!identities.contains(&id));
            assert_eq!(id.kv.record_bytes(), Some(format.record_bytes(2, 256)));
            identities.push(id);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::engine::Qwen4Placement;
    use cuteafd_loader_qwen4::families::qwen4::NgramHistory;

    /// The resume checks read the MTP layer's records of the unit holding row P-1, the last of a unit's
    /// per-layer ranges (fn-b1 of #945 took the layer before it, a 16 KiB pool page, at P = 2048).
    #[test]
    fn last_layer_is_the_mtp_layers_records_and_pooled_keys() -> anyhow::Result<()> {
        use super::{last_layer, unit_ranges_of, view, CuteafdDeviceBuffer, PagedCache, PAGE_ROWS, POOL_PAGE_BYTES, UNIT_ROWS};
        use super::super::engine::KvWidth;
        // Flash Next fp8 rows (2 x 256 K|V + scales), 12 target layers and the MTP layer, 2752-row
        // prefill chunks over a 32768-token pool.
        let (record, layers, units) = (1040, 13, 32768 / UNIT_ROWS);
        let unit_kv_bytes = UNIT_ROWS * record;
        let paged: Vec<PagedCache> = (0..layers).map(|layer| {
            let at = |base: usize, bytes: usize| CuteafdDeviceBuffer {
                ptr: ((layer + 1) << 40 | base << 36) as *mut std::ffi::c_void, bytes, device_id: 0, ..Default::default() };
            PagedCache { width: KvWidth { record, page: PAGE_ROWS * record },
                planes: [at(1, units * unit_kv_bytes), at(2, units * POOL_PAGE_BYTES)] }
        }).collect();
        for frontier in [2048, 2049, 2050, 2051, 2752, 2753, 3263, 4096, 5504, 8192, 32768] {
            let unit = (frontier - 1) / UNIT_ROWS;
            let ranges = unit_ranges_of(&paged, unit)?;
            assert_eq!(ranges.len(), layers);
            let [records, pools] = last_layer(&ranges)?;
            let mtp = paged[layers - 1].planes;
            assert_eq!((records.ptr as usize, records.bytes), (mtp[0].ptr as usize + unit * unit_kv_bytes, unit_kv_bytes));
            assert_eq!((pools.ptr as usize, pools.bytes), (mtp[1].ptr as usize + unit * POOL_PAGE_BYTES, POOL_PAGE_BYTES));
            let row = view(records, (frontier - 1) % UNIT_ROWS * record, record)?;
            assert_eq!(row.ptr as usize, mtp[0].ptr as usize + (frontier - 1) * record);
        }
        Ok(())
    }

    #[test]
    fn dflash2_runtime_mark_regions_follow_target_in_one_owner() -> anyhow::Result<()> {
        use super::{append_warm_regions, MarkLayout, WarmRingLayout, CuteafdDeviceBuffer};
        use cuteafd_loader_qwen4::{families::qwen4::draft_prefix::ParsedDrafter, families::qwen4::Qwen4Config, placement::families::qwen4::host::prefix_geometry};
        let cfg = Qwen4Config::from_moe_hf(&serde_json::from_str(include_str!(
            "../../../../cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json"))?)?;
        let parsed = ParsedDrafter::from_value(&serde_json::from_str(include_str!(
            "../../../../cuteafd-loader/tests/fixtures/qwen4_dflash2_config.json"))?)?;
        let target = prefix_geometry(&cfg, cfg.layers, false, cuteafd_core::GqaRowServingLayout::Fp8)?;
        for kv in [cuteafd_core::GqaPlaneKvLayout::Fp8, cuteafd_core::GqaPlaneKvLayout::I8, cuteafd_core::GqaPlaneKvLayout::Bf16] {
            let layout = WarmRingLayout::new(parsed.config(), kv)?;
            let marks = layout.combined_marks(target.mark_bytes, 4, 32, 2048 << 20, true, None)?;
            // Real aggregate target stride, represented by two compact target regions.
            let target_bytes = usize::try_from(target.mark_bytes)?;
            let regions = vec![(7, 16), (7, target_bytes - 16)];
            let planes = vec![CuteafdDeviceBuffer { bytes: layout.plane_bytes(), device_id: 7, ..Default::default() }; layout.planes()];
            let actual = append_warm_regions(regions.clone(), MarkLayout::new(&regions)?, &planes, layout, marks)?;
            assert_eq!(actual.owners, [(7, usize::try_from(marks.mark_bytes)?)]);
            assert_eq!(actual.regions[..2], [(0, 0, 16), (0, 16, target_bytes - 16)]);
            for (i, region) in actual.regions[2..].iter().enumerate() {
                assert_eq!(*region, (0, target_bytes + i * layout.plane_bytes(), layout.plane_bytes()));
            }
            assert_eq!(actual.bytes as u64, layout.host_geometry(target)?.mark_bytes);
            let mut bad = marks;
            bad.mark_bytes += 1;
            assert!(append_warm_regions(regions.clone(), MarkLayout::new(&regions)?, &planes, layout, bad).is_err());
            let dual = vec![(7, 16), (8, target_bytes - 16)];
            assert!(append_warm_regions(dual.clone(), MarkLayout::new(&dual)?, &planes, layout, marks).is_err());
        }
        Ok(())
    }

    #[test]
    fn dflash2_ring_operations_preserve_raw_modulo_bytes_and_zero_only_invalid_mark_spans() -> anyhow::Result<()> {
        use super::{ring_ops, RingOp, WarmRingLayout, CommittedInterval, CuteafdDeviceBuffer};
        use cuteafd_core::GqaPlaneKvLayout::{Fp8, I8, Bf16};
        use cuteafd_loader_qwen4::families::qwen4::draft_prefix::ParsedDrafter;
        let parsed = ParsedDrafter::from_value(&serde_json::from_str(include_str!(
            "../../../../cuteafd-loader/tests/fixtures/qwen4_dflash2_config.json"))?)?;
        for kv in [Fp8, I8, Bf16] {
            let layout = WarmRingLayout::new(parsed.config(), kv)?;
            let bytes = layout.plane_bytes();
            let step = bytes + 64;
            // Geometry-only views; never dereferenced. Distinct logical arenas,
            // matching the actual D2D path's retained owner and plane ordering.
            let live_base = 0x1000usize;
            let mark_base = live_base + step * layout.planes();
            let planes = |base| (0..layout.planes()).map(|i| CuteafdDeviceBuffer {
                ptr: (base + i * step) as *mut std::ffi::c_void, bytes, device_id: 7, flags: 0,
            }).collect::<Vec<_>>();
            let live = planes(live_base);
            let marks = planes(mark_base);
            let span = |buffer: CuteafdDeviceBuffer, base: usize| {
                let addr = buffer.ptr as usize - base;
                (addr / step, addr % step..addr % step + buffer.bytes)
            };
            for (first, count) in [(0, 0), (10, 1), (2040, 24), (2048, 2048), (0, 4096)] {
                let valid = CommittedInterval::append(None, first, count)?;
                let expected = layout.copy_plan(valid);
                let cap = ring_ops(layout, &live, &marks, valid, true)?;
                let rest = ring_ops(layout, &live, &marks, valid, false)?;
                let mut captured = vec![(Vec::new(), Vec::new()); layout.planes()];
                for op in cap {
                    match op {
                        RingOp::Copy { dst, src } => {
                            assert_eq!(span(dst, mark_base), span(src, live_base));
                            let (plane, range) = span(dst, mark_base);
                            captured[plane].0.push(range);
                        }
                        RingOp::Zero(dst) => {
                            let (plane, range) = span(dst, mark_base);
                            captured[plane].1.push(range);
                        }
                    }
                }
                let mut restored = vec![Vec::new(); layout.planes()];
                for op in rest {
                    let RingOp::Copy { dst, src } = op else { panic!("restore must never zero or read invalid bytes"); };
                    assert_eq!(span(dst, live_base), span(src, mark_base));
                    let (plane, range) = span(dst, live_base);
                    restored[plane].push(range);
                }
                for (cap, rest) in captured.into_iter().zip(restored) {
                    assert_eq!(cap.0, expected.copy);
                    assert_eq!(cap.1, expected.zero);
                    assert_eq!(rest, expected.copy);
                    let mut whole = cap.0;
                    whole.extend(cap.1);
                    whole.sort_by_key(|r| r.start);
                    let mut end = 0;
                    for range in whole {
                        assert_eq!(range.start, end);
                        end = range.end;
                    }
                    assert_eq!(end, bytes);
                }
            }
            let mut bad = marks.clone();
            bad[3].device_id = 9;
            assert!(ring_ops(layout, &live, &bad, None, true).is_err());
            bad = marks.clone();
            bad[3].bytes -= 1;
            assert!(ring_ops(layout, &live, &bad, None, true).is_err());
            assert!(ring_ops(layout, &live, &marks[..9], None, true).is_err());
        }
        Ok(())
    }

    #[test]
    fn logical_marks_keep_global_order_with_compact_owner_arenas() {
        let layout = super::MarkLayout::new(&[(1, 8), (0, 16), (1, 32), (0, 4)]).unwrap();
        assert_eq!(layout.owners, [(1, 40), (0, 20)]);
        assert_eq!(layout.regions, [(0, 0, 8), (1, 0, 16), (0, 8, 32), (1, 16, 4)]);
        assert_eq!(layout.bytes, 60);
        let single = super::MarkLayout::new(&[(0, 8), (0, 16)]).unwrap();
        assert_eq!(single.owners, [(0, 24)]);
        assert_eq!(single.regions, [(0, 0, 8), (0, 8, 16)]);
        assert!(super::MarkLayout::new(&[(0, usize::MAX), (1, 1)]).is_err());
        assert!(super::MarkLayout::new(&[(0, usize::MAX), (0, 1)]).is_err());
    }

    #[test]
    fn units_expand_to_record_and_pool_pages() {
        let p = Qwen4Placement::new(vec![2, 0], 1, NgramHistory(vec![]));
        assert_eq!(p.pages, vec![8, 9, 10, 11, 0, 1, 2, 3]);
        assert_eq!(p.pool_pages, vec![2, 0]);
        // Position 300: the second unit (index 0), its record page 0 (page 0), row 44; block 74
        // (row 10 of pool page 0) completes at 299.
        assert_eq!(p.record(300).unwrap(), 44);
        assert_eq!(p.pool_slot(299).unwrap(), 10);
        assert_eq!(p.pool_slot(300).unwrap(), -1);
        assert_eq!(p.pool_slot(255).unwrap(), 2 * 64 + 63);
    }
}

#[cfg(test)]
mod frontier_tests {
    use super::Frontier;

    #[test]
    fn target_only_marks_do_not_restore_predictors_but_canonical_stashes_do() {
        for target in [1usize, 63, 64, 65, 255, 256, 257, 511, 512, 513, 1492] {
            let mut mark = Frontier { target, predictors: vec![0], pending: false, warm: None };
            assert!(!mark.supports_predictors(target));
            mark.predictors[0] = target - 1;
            assert!(!mark.supports_predictors(target));
            mark.pending = true;
            assert!(mark.supports_predictors(target));
            assert!(!mark.supports_predictors(target + 1));
            mark.predictors[0] = target;
            mark.pending = false;
            assert!(!mark.supports_predictors(target), "known-next-token state is not prefix-independent");
        }
    }
}

/// #2342: Qwen4 keeps no family discard: the cache releases the failed fork and
/// the cold admission builds a fresh placement at len 0, which the prefill then
/// overwrites row by row. The state is GPU-only, so this is a source contract.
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
    fn a_failed_restore_cannot_leave_a_bound_partial_placement() {
        let source = production();
        let restore = body(source, "fn restore(&self, mark: Option<MarkSlot>");
        let missing = restore.find("restores exact snapshots with their GDN state")
            .expect("restore requires the exact mark");
        let units = restore.find("len.div_ceil(UNIT_ROWS) > placement.units.len()")
            .expect("restore validates the destination extent");
        let write = restore.find("self.move_mark(slot, placement.slot, false)?")
            .expect("restore installs the mark");
        assert!(missing < write && units < write, "restore must validate before writing state");
        let restore_with = body(source, "fn restore_with(");
        let metadata = restore_with.find("saved.target != plan.resume()")
            .expect("restore_with validates the saved frontier");
        let delegate = restore_with.find("self.restore(Some(*slot), placement, plan.resume())?")
            .expect("restore_with delegates after validation");
        assert!(metadata < delegate);
        assert!(!source.contains("fn discard("), "Qwen4 relies on the fresh cold placement, not a discard");
        let engine = include_str!("engine.rs");
        assert!(body(engine, "pub fn new(units: Vec<u32>, slot: i32, history: NgramHistory)")
            .contains("len: 0, state_len: 0"), "the cold build starts every request at zero rows");
    }

    #[test]
    fn qwen4_prefix_identity_attaches_rht128_digest_non_destructively_and_keeps_unrotated_identical() {
        use cuteafd_core::GqaRowServingLayout;
        use cuteafd_loader_qwen4::{families::qwen4::config::Qwen4Architecture, families::qwen4::rht128_prefix_digest, families::qwen4::Qwen4Config};
        let hf: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json"
        )).unwrap();
        let cfg = Qwen4Config::from_moe_hf(&hf).unwrap();
        let all0 = vec![0usize; 40];
        let dual: Vec<usize> = (0..40).map(|l| usize::from(l >= 12)).collect();

        // Unrotated layouts produce None digest and bit-identical PrefixIdentity.
        for layout in [GqaRowServingLayout::Fp8, GqaRowServingLayout::I4m, GqaRowServingLayout::I8I4m] {
            let d = rht128_prefix_digest(&cfg, &all0, 1, layout).unwrap();
            assert_eq!(d, None);
            let base = super::identity(Qwen4Architecture::Moe, layout, cfg.kv_heads, cfg.head_dim, false, 1);
            assert_eq!(base.with_rht128_digest(d), base);
            assert!(!base.to_string().contains("/rht128="));
        }

        // Rotated i4mr attaches exact digest for 1-RTX and distinct digest for 2-RTX.
        let d1 = rht128_prefix_digest(&cfg, &all0, 1, GqaRowServingLayout::I4mr).unwrap().unwrap();
        let d2 = rht128_prefix_digest(&cfg, &dual, 2, GqaRowServingLayout::I4mr).unwrap().unwrap();
        let id1 = super::identity(Qwen4Architecture::Moe, GqaRowServingLayout::I4mr, cfg.kv_heads, cfg.head_dim, false, 1)
            .with_rht128_digest(Some(d1));
        let id2 = super::identity(Qwen4Architecture::Moe, GqaRowServingLayout::I4mr, cfg.kv_heads, cfg.head_dim, false, 2)
            .with_rht128_digest(Some(d2));
        assert_eq!(id1.rht128, Some(d1));
        assert_eq!(id2.rht128, Some(d2));
        assert_ne!(id1, id2);
        assert!(id1.to_string().contains("/rht128="));
        assert!(id2.to_string().contains("/rht128="));
    }

    #[test]
    fn qwen4_kv_tier_spark_mapper_parity_vaulted_marks_frontier_and_corruption_fail_closed()
    -> anyhow::Result<()> {
        use super::{Frontier, MarkLayout, BLOCK_KEY_BYTES, POOL_PAGE_BYTES};
        use crate::families::qwen4::engine::{PAGE_ROWS, UNIT_PAGES, UNIT_ROWS};
        use crate::shared::kv_paging::{
            build_shared_kv_tier_runtime, BeginRestoreOutcome, EvictStepResult,
            InMemoryMarkSideVault, KvPagingError, MarkSideVault, MarkVaultFault,
            PrefixFamilyPageMapper, RestoreCompletion, TierHealth,
        };
        use crate::shared::memory::device::{Allocation, Device};
        use crate::shared::memory::Tag;
        use crate::shared::prefix::{HostCopyEngine, KvTierModeArg, PrefixArgs};
        use cuteafd_core::prefix::{
            FamilyKvTierSpec, KvTierPageKind, OpenPageRows, ReuseRule,
        };
        use cuteafd_core::remote_arena::{
            DMABUF_AFFINE_OVERALLOC_BYTES, REMOTE_ARENA_DMABUF_ALIGN,
        };
        use cuteafd_core::unqualified_work::{UNQUALIFIED_WORK_MARKER, UNQUALIFIED_WORK_TARGET};
        use cuteafd_core::GqaRowServingLayout;
        use cuteafd_engine::reserve::{KvReserve, ReserveConfig};
        use cuteafd_engine::prefix::{
            validate_family_kv_tier_spec, After, BoxError, FamilyLayout, Mark, MarkSlot,
            MarkStore, PrefixCache, PrefixConfig, PrefixFamily, RestoreCandidate, RestoreContext,
            RestorePlan, SnapshotKind, TailCopy,
        };
        use cuteafd_hostcache::copy::DeviceRange;
        use cuteafd_loader_qwen4::{
            families::qwen4::Qwen4Attention,
            families::qwen4::Qwen4Config,
            placement::families::qwen4::{dual_owners, qwen4_spark_kv_components},
        };
        use std::cell::RefCell;
        use std::rc::Rc;
        use std::sync::{Arc, Mutex};

        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;

        // Tiny Qwen4 config (8 layers -> 2 full layers + 6 GDN layers across 2 GPUs).
        let cfg = Qwen4Config::from_hf(&cuteafd_loader_placement::plan::testing::qwen4_config(8))?;

        // Synthetic Qwen4Prefix harness using the EXACT `Allocation::dmabuf_exportable_exact_raw`
        // root KV arena + `Allocation::view` records/pools layout, `MarkLayout` multi-owner mark
        // arenas, `Frontier` metadata, and `Qwen4Prefix::kv_tier_spec` contract!
        struct Qwen4KvHarness<'a> {
            library: &'a cuteafd_ffi::NativeLibrary,
            kv_arenas: Vec<Rc<Allocation<'a>>>,
            /// Per full layer: (owner_gpu, kv_view, pool_view, unit_kv_bytes).
            paged: Vec<(usize, Rc<Allocation<'a>>, Rc<Allocation<'a>>, usize)>,
            mark_arenas: Vec<Rc<Allocation<'a>>>,
            live_state: Vec<Rc<Allocation<'a>>>,
            mark_layout: MarkLayout,
            pages: usize,
            slots: usize,
            bms: bool,
            kv_format: GqaRowServingLayout,
        }

        impl<'a> Qwen4KvHarness<'a> {
            fn new(
                library: &'a cuteafd_ffi::NativeLibrary,
                cfg: &Qwen4Config,
                owners: &[usize],
                heads: bool,
                kv_format: GqaRowServingLayout,
                pages: usize,
                slots: usize,
                dmabuf_kv: bool,
            ) -> anyhow::Result<Self> {
                let rank_cfg = if heads { cfg.tp2_half()? } else { cfg.clone() };
                let kv_page_bytes = rank_cfg.kv_page_bytes(kv_format);
                let unit_kv_bytes = UNIT_PAGES * kv_page_bytes;
                let records = pages * unit_kv_bytes;
                let pooled = pages * POOL_PAGE_BYTES;
                let logical = records + pooled;
                let mut kv_arenas = Vec::new();
                let mut paged = Vec::new();
                let dev0 = Device { library, id: 0 };

                let layer_entries: Vec<usize> = if heads {
                    let full_count = cfg
                        .attention
                        .iter()
                        .filter(|&&a| a == Qwen4Attention::Full)
                        .count();
                    let mut v = vec![0usize; full_count];
                    v.extend(std::iter::repeat_n(1usize, full_count));
                    v
                } else {
                    cfg.attention
                        .iter()
                        .enumerate()
                        .filter_map(|(i, &a)| (a == Qwen4Attention::Full).then_some(owners[i]))
                        .collect()
                };
                for gpu in layer_entries {
                    let arena = if dmabuf_kv {
                        let raw = logical + DMABUF_AFFINE_OVERALLOC_BYTES;
                        let alloc = Rc::new(Allocation::dmabuf_exportable_exact_raw(
                            dev0,
                            logical,
                            raw,
                            Tag::kv("qwen4/kv-arena"),
                        )?);
                        assert_eq!(alloc.buffer.ptr as usize % REMOTE_ARENA_DMABUF_ALIGN, 0);
                        assert_eq!(alloc.raw_buffer().bytes, raw);
                        library.cuda_zero_bytes(alloc.buffer, alloc.buffer.bytes)?;
                        alloc
                    } else {
                        let alloc = Rc::new(Allocation::new(dev0, logical, Tag::kv("qwen4/kv-arena"))?);
                        library.cuda_zero_bytes(alloc.buffer, alloc.buffer.bytes)?;
                        alloc
                    };
                    let kv_view = Rc::new(Allocation::view(&arena, 0, records)?);
                    let pool_view = Rc::new(Allocation::view(&arena, records, pooled)?);
                    kv_arenas.push(arena);
                    paged.push((gpu, kv_view, pool_view, unit_kv_bytes));
                }

                // Mark regions: GDN state + PLE conv + index tail (+ BMS open page when BMS).
                let bms = kv_format.bms_layout().is_some();
                let mut regions = vec![(0i32, 4096usize), (0i32, 1024usize), (0i32, 2048usize)];
                if bms {
                    regions.push((0i32, PAGE_ROWS * BLOCK_KEY_BYTES));
                }
                let mark_layout = MarkLayout::new(&regions)?;
                let mut mark_arenas = Vec::new();
                let mut live_state = Vec::new();
                for &(_, stride) in &mark_layout.owners {
                    let a = Rc::new(Allocation::new(dev0, slots * stride, Tag::prefix("qwen4/prefix-marks"))?);
                    library.cuda_zero_bytes(a.buffer, a.buffer.bytes)?;
                    mark_arenas.push(a);
                    // 2 active sequence slots (slot 0 src, slot 1 dst).
                    let l = Rc::new(Allocation::new(dev0, 2 * stride, Tag::kv("qwen4/live-state"))?);
                    library.cuda_zero_bytes(l.buffer, l.buffer.bytes)?;
                    live_state.push(l);
                }
                Ok(Self {
                    library,
                    kv_arenas,
                    paged,
                    mark_arenas,
                    live_state,
                    mark_layout,
                    pages,
                    slots,
                    bms,
                    kv_format,
                })
            }

            fn snapshot_owners(&self) -> Vec<Rc<Allocation<'a>>> {
                let mut out = self.kv_arenas.clone();
                out.extend(self.mark_arenas.iter().cloned());
                out
            }

            fn live_buf(&self, seq_slot: usize) -> anyhow::Result<cuteafd_ffi::CuteafdDeviceBuffer> {
                let stride = self.mark_layout.owners[0].1;
                crate::shared::prefix::view(self.live_state[0].buffer, seq_slot * stride, stride)
            }

            fn mark_buf(&self, slot: MarkSlot) -> anyhow::Result<cuteafd_ffi::CuteafdDeviceBuffer> {
                let stride = self.mark_layout.owners[0].1;
                crate::shared::prefix::view(
                    self.mark_arenas[0].buffer,
                    slot.0 as usize * stride,
                    stride,
                )
            }
        }

        #[derive(Clone)]
        struct HarnessPlacement {
            units: Vec<u32>,
            slot: usize,
            len: usize,
            restored_frontier: RefCell<Option<Frontier>>,
        }

        impl PrefixFamily<Frontier> for Qwen4KvHarness<'_> {
            type Placement = HarnessPlacement;
            fn write_frontier(&self, len: usize) -> usize {
                if self.bms {
                    cuteafd_core::bms_write_frontier(len)
                } else {
                    len
                }
            }
            fn kv_tier_spec(&self) -> FamilyKvTierSpec {
                FamilyKvTierSpec::supported_with_marks_spark_and_host_ddr5(
                    "qwen4",
                    KvTierPageKind::GqaHybridWithMarks,
                    UNIT_ROWS as u16,
                    false,
                    false,
                )
            }
            fn layout(&self) -> FamilyLayout {
                let page_bytes: usize = self
                    .paged
                    .iter()
                    .map(|(_, _, _, uk)| uk + POOL_PAGE_BYTES)
                    .sum();
                FamilyLayout {
                    open_page: OpenPageRows::of(self.bms, true),
                    page_rows: UNIT_ROWS,
                    pages: self.pages,
                    page_bytes,
                    mark_bytes: self.mark_layout.bytes,
                    draft_bytes: 0,
                    draft_page_bytes: 0,
                    rule: ReuseRule::EXACT,
                    mark_store: MarkStore::Arena,
                    page_owners: Default::default(),
                }
            }
            fn pages<'p>(&self, p: &'p HarnessPlacement) -> &'p [u32] {
                &p.units
            }
            fn extend_pages(&self, p: &mut HarnessPlacement, units: &[u32]) -> Result<(), BoxError> {
                p.units.extend_from_slice(units);
                Ok(())
            }
            fn commit_point(&self, p: &HarnessPlacement) -> usize {
                p.len
            }
            fn capture_meta(&self, _p: &HarnessPlacement, len: usize) -> Result<Frontier, BoxError> {
                Ok(Frontier { target: len, predictors: Vec::new(), pending: false, warm: None })
            }
            fn restore_with(
                &self,
                mark: Option<&Mark>,
                saved: Option<&Frontier>,
                p: &mut HarnessPlacement,
                plan: &RestorePlan,
                _ctx: &RestoreContext<'_>,
            ) -> Result<(), BoxError> {
                let saved = saved.ok_or("Qwen snapshot frontier metadata absent")?;
                if saved.target != plan.resume() || !saved.valid_predictors(false) {
                    return Err("Qwen snapshot frontier metadata mismatch".into());
                }
                let Some(Mark::Slot(slot)) = mark else {
                    return Err("Qwen snapshot mark absent".into());
                };
                self.restore(Some(*slot), p, plan.resume())?;
                *p.restored_frontier.borrow_mut() = Some(saved.clone());
                Ok(())
            }
            fn capture(&self, slot: MarkSlot, p: &HarnessPlacement, _len: usize) -> Result<(), BoxError> {
                let src = self.live_buf(p.slot)?;
                let dst = self.mark_buf(slot)?;
                let mut host = vec![0u8; src.bytes];
                self.library.copy_d2h_quiescent(&mut host, src)?;
                self.library.copy_h2d(dst, &host)?;
                Ok(())
            }
            fn restore(&self, mark: Option<MarkSlot>, p: &mut HarnessPlacement, len: usize) -> Result<(), BoxError> {
                let slot = mark.ok_or("missing mark")?;
                let src = self.mark_buf(slot)?;
                let dst = self.live_buf(p.slot)?;
                let mut host = vec![0u8; src.bytes];
                self.library.copy_d2h_quiescent(&mut host, src)?;
                self.library.copy_h2d(dst, &host)?;
                p.len = len;
                Ok(())
            }
            fn copy_rows(&self, copy: TailCopy) -> Result<(), BoxError> {
                for &(_, ref kv, ref pool, uk) in &self.paged {
                    let from_k = crate::shared::prefix::view(kv.buffer, copy.from as usize * uk, uk)?;
                    let to_k = crate::shared::prefix::view(kv.buffer, copy.to as usize * uk, uk)?;
                    let mut buf = vec![0u8; uk];
                    self.library.copy_d2h_quiescent(&mut buf, from_k)?;
                    self.library.copy_h2d(to_k, &buf)?;
                    let from_p = crate::shared::prefix::view(pool.buffer, copy.from as usize * POOL_PAGE_BYTES, POOL_PAGE_BYTES)?;
                    let to_p = crate::shared::prefix::view(pool.buffer, copy.to as usize * POOL_PAGE_BYTES, POOL_PAGE_BYTES)?;
                    let mut pbuf = vec![0u8; POOL_PAGE_BYTES];
                    self.library.copy_d2h_quiescent(&mut pbuf, from_p)?;
                    self.library.copy_h2d(to_p, &pbuf)?;
                }
                Ok(())
            }
            fn drain(&self) -> Result<(), BoxError> {
                Ok(())
            }
            fn page_segments(&self, page: u32) -> Vec<DeviceRange> {
                self.paged
                    .iter()
                    .flat_map(|(_, kv, pool, uk)| {
                        let k = crate::shared::prefix::view(kv.buffer, page as usize * uk, *uk).unwrap();
                        let p = crate::shared::prefix::view(
                            pool.buffer,
                            page as usize * POOL_PAGE_BYTES,
                            POOL_PAGE_BYTES,
                        )
                        .unwrap();
                        [
                            DeviceRange { addr: k.ptr as u64, bytes: k.bytes },
                            DeviceRange { addr: p.ptr as u64, bytes: p.bytes },
                        ]
                    })
                    .collect()
            }
            fn mark_segments(&self, slot: MarkSlot) -> Vec<DeviceRange> {
                let stride = self.mark_layout.owners[0].1;
                self.mark_layout
                    .regions
                    .iter()
                    .map(|&(owner, off, bytes)| {
                        let b = crate::shared::prefix::view(
                            self.mark_arenas[owner].buffer,
                            slot.0 as usize * stride + off,
                            bytes,
                        )
                        .unwrap();
                        DeviceRange { addr: b.ptr as u64, bytes: b.bytes }
                    })
                    .collect()
            }
        }

        // 1. 1:1 `PrefixFamilyPageMapper::from_family_with_devices` parity with
        //    `qwen4_spark_kv_components` across 1-GPU Whole, 2-GPU Layers, and 2-GPU Heads
        //    for BOTH non-BMS (Fp8) and BMS (I4m)!
        for (owners, heads, kv_format) in [
            (vec![0; cfg.layers], false, GqaRowServingLayout::Fp8),
            (vec![0; cfg.layers], false, GqaRowServingLayout::I4m),
            (dual_owners(cfg.layers), false, GqaRowServingLayout::Fp8),
            (vec![0; cfg.layers], true, GqaRowServingLayout::Fp8),
            (vec![0; cfg.layers], true, GqaRowServingLayout::I4m),
        ] {
            let h = Qwen4KvHarness::new(&library, &cfg, &owners, heads, kv_format, 4, 3, true)?;
            validate_family_kv_tier_spec(&h.kv_tier_spec(), h.layout())
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            let ranges: Vec<(i32, u64, u64)> = h
                .paged
                .iter()
                .flat_map(|&(gpu, ref kv, ref pool, _)| {
                    let g = gpu as i32;
                    [
                        (g, kv.buffer.ptr as u64, kv.buffer.ptr as u64 + kv.buffer.bytes as u64),
                        (g, pool.buffer.ptr as u64, pool.buffer.ptr as u64 + pool.buffer.bytes as u64),
                    ]
                })
                .collect();
            let mapper = PrefixFamilyPageMapper::from_family_with_devices(&h, |r| {
                ranges
                    .iter()
                    .find(|&&(_, s, e)| r.addr >= s && r.addr + r.bytes as u64 <= e)
                    .map(|&(d, _, _)| d)
                    .ok_or_else(|| KvPagingError::Rejected("unmapped".into()))
            })?;
            let expected = qwen4_spark_kv_components(&cfg, &owners, heads, kv_format)?;
            assert_eq!(
                mapper.component_specs(),
                expected,
                "heads={heads} kv_format={kv_format:?}: live mapper must match qwen4_spark_kv_components 1:1"
            );
        }

        // 2. End-to-end `KvTierRuntime` (HostDdr5) vaulted positional-mark + `Frontier` metadata
        //    round-trip (non-BMS Fp8 & BMS I4m) + [UNQUALIFIED_WORK] + corruption/truncation/
        //    length-mismatch fail-closed checks!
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

        for kv_format in [GqaRowServingLayout::Fp8, GqaRowServingLayout::I4m] {
            let h = Qwen4KvHarness::new(&library, &cfg, &vec![0; cfg.layers], false, kv_format, 4, 3, false)?;
            let mut prefix_args = PrefixArgs::sidecar_device_only(1);
            prefix_args.kv_tier = KvTierModeArg::HostDdr5;
            let mut host_cfg = cuteafd_hostcache::config::Config::default();
            host_cfg.bytes = 64 << 20;
            let host_engine = HostCopyEngine::registered_owned(&library, h.snapshot_owners())?;
            let host = HostCopyEngine::prepare_for_kv_tier(prefix_args.kv_tier, Some((host_cfg, host_engine)))?;
            let mut cache: PrefixCache<HostCopyEngine<'_>, Frontier> = PrefixCache::new(
                h.layout(),
                PrefixConfig { entries: 4, mark_slots: 3, keep_logits: true, min_tokens: 1 },
                host,
            )?;

            // Off emits 0 warnings; HostDdr5 emits exactly 1 [UNQUALIFIED_WORK].
            let mut off_args = PrefixArgs::sidecar_device_only(1);
            off_args.kv_tier = KvTierModeArg::Off;
            let off_events = Arc::new(Mutex::new(Vec::new()));
            let off_rt = cuteafd_core::test_tracing::with_default(Capture(Arc::clone(&off_events)), || {
                build_shared_kv_tier_runtime(&off_args, &h, &mut cache)
            })?;
            assert!(off_rt.is_none() && off_events.lock().unwrap().is_empty());

            let on_events = Arc::new(Mutex::new(Vec::new()));
            let mut rt = cuteafd_core::test_tracing::with_default(Capture(Arc::clone(&on_events)), || {
                build_shared_kv_tier_runtime(&prefix_args, &h, &mut cache)
            })?
            .expect("Qwen4 HostDdr5 KvTierRuntime");
            assert_eq!(on_events.lock().unwrap().len(), 1);
            assert!(on_events.lock().unwrap()[0].contains(UNQUALIFIED_WORK_MARKER));

            // Populate 340 tokens (1 full 256-row unit + 1 sealed 64-row BMS page + 20 open rows) + distinct GDN/PLE/BMS mark bytes.
            let len = UNIT_ROWS + PAGE_ROWS + 20;
            let tokens: Vec<u32> = (500..500 + len as u32).collect();
            let src = cache
                .admit_cold(&h, len, len, |units| HarnessPlacement {
                    units,
                    slot: 0,
                    len,
                    restored_frontier: RefCell::new(None),
                })?
                .placement;
            let mut expected_kv = Vec::new();
            for (li, &(_, ref kv, ref pool, uk)) in h.paged.iter().enumerate() {
                for (ui, &u) in src.units.iter().enumerate() {
                    let kdata: Vec<u8> = (0..uk).map(|i| ((i * 3 + li * 11 + ui * 7) % 251) as u8 + 1).collect();
                    let pdata: Vec<u8> = (0..POOL_PAGE_BYTES).map(|i| ((i * 5 + li * 13 + ui * 9) % 251) as u8 + 1).collect();
                    library.copy_h2d(crate::shared::prefix::view(kv.buffer, u as usize * uk, uk)?, &kdata)?;
                    library.copy_h2d(crate::shared::prefix::view(pool.buffer, u as usize * POOL_PAGE_BYTES, POOL_PAGE_BYTES)?, &pdata)?;
                    expected_kv.push((kdata, pdata));
                }
            }
            let expected_mark: Vec<u8> = (0..h.mark_layout.bytes)
                .map(|i| ((i * 17 + 19) % 251) as u8 + 1)
                .collect();
            library.copy_h2d(h.live_buf(0)?, &expected_mark)?;
            assert!(cache.capture(&h, SnapshotKind::Prompt, &tokens, &src, After::from_logits(&[1.0, 0.0], true))?);
            cache.release(&h, &src.units)?;

            // Evict ALL 4 device units -> snapshot + mark + Frontier vaulted to Host DDR5!
            assert_eq!(rt.ensure_free_pages(&mut cache, &h, 4, None)?, EvictStepResult::Sufficient);
            assert_eq!(rt.coordinator().vaulted_snapshots().len(), 1);
            assert_eq!(cache.stats().entries_prompt + cache.stats().entries_turn, 0);

            // Poison ALL GPU buffers (KV arenas, live state, mark arenas).
            for arena in &h.kv_arenas {
                library.copy_h2d(arena.buffer, &vec![0xCCu8; arena.buffer.bytes])?;
            }
            for live in &h.live_state {
                library.copy_h2d(live.buffer, &vec![0xDDu8; live.buffer.bytes])?;
            }
            for ma in &h.mark_arenas {
                library.copy_h2d(ma.buffer, &vec![0xEEu8; ma.buffer.bytes])?;
            }

            // Restore from Host DDR5 vault -> verify bit-identical KV, mark, AND Frontier metadata!
            let mut query = tokens.clone();
            query.push(999);
            let hit = rt
                .match_vaulted_prefix(&query, &[], true, &h.record_format(), None)
                .expect("Qwen4 vaulted snapshot match");
            let mut reserve = KvReserve::new(ReserveConfig::new(UNIT_ROWS, 0, -1, 1024).unwrap(), UNIT_ROWS);
            let lease = reserve.lease(query.len(), 16, 1, 1024).unwrap();
            let BeginRestoreOutcome::Admitted {
                conversation_id,
                mut placement,
                ..
            } = rt.begin_vaulted_restore(
                &mut cache,
                &h,
                &mut reserve,
                &[],
                &lease,
                None,
                false,
                hit.snapshot_id,
                |card_pages| HarnessPlacement {
                    units: card_pages,
                    slot: 1,
                    len: 0,
                    restored_frontier: RefCell::new(None),
                },
            )?
            else {
                anyhow::bail!("expected Admitted restore");
            };
            let mut ready = None;
            for _ in 0..8 {
                let rep = rt.poll_and_step(&mut cache, &h)?;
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
                &h,
                &mut placement,
                meta.as_ref(),
                &plan,
                &ctx,
            )?;
            let dst = placement;
            assert_eq!((resume, dst.len), (len, len));
            let frontier = dst.restored_frontier.borrow().clone().expect("restored Frontier metadata");
            assert_eq!(frontier.target, len);
            assert!(frontier.predictors.is_empty() && !frontier.pending && frontier.warm.is_none());

            let mut restored_mark = vec![0u8; h.mark_layout.bytes];
            library.copy_d2h_quiescent(&mut restored_mark, h.live_buf(1)?)?;
            assert_eq!(restored_mark, expected_mark, "kv_format={kv_format:?}: vaulted mark mismatch");
            let mut idx = 0usize;
            for &(_, ref kv, ref pool, uk) in &h.paged {
                for &u in &dst.units {
                    let mut got_k = vec![0u8; uk];
                    let mut got_p = vec![0u8; POOL_PAGE_BYTES];
                    library.copy_d2h_quiescent(&mut got_k, crate::shared::prefix::view(kv.buffer, u as usize * uk, uk)?)?;
                    library.copy_d2h_quiescent(&mut got_p, crate::shared::prefix::view(pool.buffer, u as usize * POOL_PAGE_BYTES, POOL_PAGE_BYTES)?)?;
                    assert_eq!(got_k, expected_kv[idx].0);
                    assert_eq!(got_p, expected_kv[idx].1);
                    idx += 1;
                }
            }
            cache.release(&h, &dst.units)?;

            // 3. Corruption / truncation / length-mismatch / non-quiescent fault fail-closed checks
            //    on `InMemoryMarkSideVault` over Qwen4's exact `mark_segments`.
            let segs = h.mark_segments(MarkSlot(0));
            let mark_bytes = h.mark_layout.bytes;
            let mut vault = InMemoryMarkSideVault::new(
                mark_bytes,
                (mark_bytes * 2) as u64,
                |r| Ok(vec![0x5Au8; r.bytes]),
                |_, _| Ok(()),
            )?;
            let handle = vault.capture_mark(&mut cache, &segs)?;
            // Empty / truncated / oversized capture segments fail closed.
            assert!(matches!(vault.capture_mark(&mut cache, &[]), Err(KvPagingError::Rejected(_))));
            let mut trunc = segs.clone();
            trunc[0].bytes -= 1;
            assert!(matches!(vault.capture_mark(&mut cache, &trunc), Err(KvPagingError::Rejected(_))));
            let mut over = segs.clone();
            over[0].bytes += 1;
            assert!(matches!(vault.capture_mark(&mut cache, &over), Err(KvPagingError::Rejected(_))));
            // Truncated handle bytes, corrupted/stale generation, and length-mismatched restore fail closed.
            let mut bad_len = handle;
            bad_len.bytes -= 1;
            assert!(matches!(vault.restore_mark(&mut cache, bad_len, &segs), Err(KvPagingError::Rejected(_))));
            let mut stale_gen = handle;
            stale_gen.generation = stale_gen.generation.wrapping_add(1);
            assert!(matches!(vault.restore_mark(&mut cache, stale_gen, &segs), Err(KvPagingError::Rejected(_))));
            assert!(matches!(vault.restore_mark(&mut cache, handle, &trunc), Err(KvPagingError::Rejected(_))));
            // Non-quiescent restore fault quarantines slot and marks tier Down fail-closed.
            *vault.fault_handle().lock().unwrap() = Some(MarkVaultFault::FailNextRestore {
                quiescent: false,
                reason: "injected Qwen4 mark DMA fault".into(),
            });
            assert!(matches!(
                vault.restore_mark(&mut cache, handle, &segs),
                Err(KvPagingError::Transport { quiescent: false, .. })
            ));
            assert!(matches!(
                <InMemoryMarkSideVault as MarkSideVault<HostCopyEngine<'_>, Frontier>>::health(&vault),
                TierHealth::Down { quiescent: false, .. }
            ));
            assert_eq!(
                <InMemoryMarkSideVault as MarkSideVault<HostCopyEngine<'_>, Frontier>>::stats(&vault).quarantined_slots,
                1
            );
        }
        Ok(())
    }
}
