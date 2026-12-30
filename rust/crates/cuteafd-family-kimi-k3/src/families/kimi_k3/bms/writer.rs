//! Native packed and split rank-norm writer and shared MLA seal dispatch for parity prefill.
use super::*;
use std::{cell::Cell, rc::Rc};
use crate::shared::bms_kernels::SplitPageSync;
use crate::shared::{bms_kernels::{MlaSealLayer, ProgramSealer, RankSealer, staging_slot_stride, writer_scalars},
    memory::device::{Event, Stream}, prefix::view};
use cuteafd_ffi::{CuteafdDeviceBuffer as Buffer, programs::Scalar};

/// Direct producer views. Split KV rows retain their checkpoint stride.
#[derive(Clone, Copy)]
pub enum WriterProjection {
    Packed(Buffer),
    Split { q_a: Buffer, kv_a: Buffer, kv_stride: usize, scratch: Buffer },
}

impl WriterProjection {
    fn stride(self) -> Option<usize> {
        match self {
            Self::Packed(_) => None,
            Self::Split { kv_stride, .. } => Some(kv_stride),
        }
    }
}

/// One rank's lane-local views. Commit tables are [logical, physical].
#[derive(Clone, Copy)]
pub struct WriterInputs {
    pub projection: WriterProjection,
    pub q_norm: Buffer,
    pub kv_norm: Buffer,
    pub slots: Buffer,
    pub q_resid: Buffer,
    pub gathered: Buffer,
    pub staging_slots: Buffer,
    pub before: [Buffer; 2],
    pub after: [Buffer; 2],
}

/// A mid-page unit cannot straddle its first page. The owner's seal
/// enqueues that single compact page for publication. The paired executor
/// consumes the notification immediately but launches the copies only
/// after both writers enqueue, so the peer cannot overwrite the result.
#[derive(Clone, Default)]
struct ResumeQueue(Rc<Cell<Option<(usize, i32)>>>);

impl SplitPageSync for ResumeQueue {
    fn sync(&self, layer: usize, pages: &[i32]) -> Result<()> {
        ensure!(pages.len() == 1 && pages[0] >= 0 && self.0.get().is_none(),
            "Kimi BMS expected one outstanding resumed page");
        self.0.set(Some((layer, pages[0])));
        Ok(())
    }
}

impl ResumeQueue {
    fn take(&self, layer: usize, expected: &[i32]) -> Result<Option<usize>> {
        match (self.0.take(), expected) {
            (None, []) => Ok(None),
            (Some((sealed, page)), [physical]) if sealed == layer && page == *physical => Ok(Some(usize::try_from(page)?)),
            _ => anyhow::bail!("Kimi BMS resumed page publication differs from the staged seal"),
        }
    }
}

pub struct ContextWriter<'a> {
    resumed: ResumeQueue,
    programs: ParityPrograms<'a>,
    sealer: ProgramSealer<'a>,
    stream: *mut std::ffi::c_void,
    rank: usize,
    staging: cuteafd_core::BmsStaging,
    launch: Buffer,
    capacity: usize,
    // Resident model layer, slot-zero staging pointer, compact parity bank.
    layers: Vec<(usize, MlaSealLayer)>,
}

impl<'a> ContextWriter<'a> {
    pub(in crate::families::kimi_k3) fn reader(&self) -> &cuteafd_ffi::programs::BoundProgram<'a> {
        &self.programs.reader
    }

    pub(in crate::families::kimi_k3) fn seal_commit(&self, seals: &[BmsSeal]) -> Result<()> {
        crate::shared::bms_seal::seal_commits(&self.sealer, seals)
    }

    pub fn gather(&self) -> &cuteafd_ffi::programs::BoundProgram<'a> { &self.programs.gather }
}

fn check(device: i32, buffer: Buffer, bytes: usize) -> Result<()> {
    ensure!(buffer.device_id == device && !buffer.ptr.is_null() && buffer.bytes >= bytes
        && (buffer.ptr as usize).checked_add(buffer.bytes).is_some(), "Kimi BMS writer buffer device/extent");
    Ok(())
}

impl<'a> ParityBinding<'a> {
    /// Bind a lane to the bank's entire slot-major staging owner and resident
    /// compact layers, sharing one launch-row scratch and ordered seal list.
    ///
    /// # Safety
    /// All storage and the stream belong to this admitted lane and outlive
    /// the writer and its queued work. No other stream may reuse the list.
    pub unsafe fn attach(self, stream: &Stream<'a>, owner: &KimiBmsOwners,
        staging: Buffer, launch: Buffer, list: Buffer, banks: &[(usize, Buffer)]) -> Result<ContextWriter<'a>> {
        let device = self.programs.device;
        ensure!(stream.device.id == device.id && std::ptr::eq(stream.device.library, device.library)
            && owner.layout == self.programs.format && owner.rank < 2 && owner.commit_entries > 0
            && owner.seals == cuteafd_core::BmsSealList::new(owner.staging.slots, owner.launch_rows.rows)?
            && owner.staging.slots > 0 && owner.staging.layers == banks.len() && !banks.is_empty()
            && owner.layers.iter().copied().eq(banks.iter().map(|&(layer, _)| layer))
            && owner.layers.windows(2).all(|w| w[0] < w[1])
            && owner.staging.channels == cuteafd_core::KV_BMS_MLA_CHANNELS
            && owner.launch_rows.channels == owner.staging.channels && (PAGE..=4096).contains(&owner.launch_rows.rows),
            "Kimi BMS writer differs from parity admission");
        for (buffer, bytes) in [(staging, owner.staging.bytes()?), (launch, owner.launch_rows.bytes()?),
            (list, owner.seals.bytes()?)] {
            check(device.id, buffer, usize::try_from(bytes)?)?;
            ensure!(buffer.bytes as u64 == bytes, "Kimi BMS owner extent differs");
        }
        let layers = banks.iter().map(|&(layer, bank)| {
            let ordinal = owner.layer_ordinal(layer).context("Kimi BMS layer ordinal")?;
            let offset = owner.staging.offset(0, ordinal).context("Kimi BMS layer offset")?;
            let base = view(staging, offset, owner.staging.layer_bytes()?)?;
            check(device.id, bank, owner.layout.page_bytes(64, PAGE))?;
            Ok((layer, MlaSealLayer { staging: base.ptr, rows: launch.ptr, bank }))
        }).collect::<Result<Vec<_>>>()?;
        let resumed = ResumeQueue::default();
        let mapping = SealPages::Parity { pool_rows: PAGE, rank: owner.rank, ranks: 2,
            family: "kimi_k3", layout: owner.layout, sync: Some(Box::new(resumed.clone())) };
        // SAFETY: owner views above span every slot and resident layer. The
        // caller retains their storage and stream for this sealer's lifetime.
        let rank = unsafe { RankSealer::mla(device, stream.raw, self.seals, list,
            staging_slot_stride(owner.staging)?, layers.iter().map(|&(_, layer)| Some(layer)).collect(), mapping)? }
            .with_launch_rows(owner.launch_rows.rows)?;
        Ok(ContextWriter { resumed, programs: self.programs, sealer: ProgramSealer::new(vec![rank]),
            stream: stream.raw, rank: owner.rank, staging: owner.staging, launch,
            capacity: owner.launch_rows.rows, layers })
    }
}

impl ContextUnit {
    pub(super) fn check_inputs(&self, rank: usize, device: i32, bank: Buffer, inputs: WriterInputs) -> Result<()> {
        let rows = self.rows.len();
        let unit = self.rank(rank)?;
        let stride = self.format.page_bytes(64, PAGE);
        ensure!(bank.bytes == self.pool_pages_per_rank.checked_mul(stride).context("Kimi BMS pool bytes")?
            && inputs.gathered.bytes % stride == 0, "Kimi BMS layer page geometry");
        let gathered = self.rows.end.div_ceil(PAGE).checked_mul(stride).context("Kimi BMS gathered extent")?;
        match inputs.projection {
            WriterProjection::Packed(qkv) => check(device, qkv, rows*2112*2)?,
            WriterProjection::Split { q_a, kv_a, kv_stride, scratch } => {
                cuteafd_ffi::KimiMlaRankBatch {
                    rows, cache_pages: inputs.gathered.bytes / stride, q_a, kv_a, scratch,
                    q_norm: inputs.q_norm, kv_norm: inputs.kv_norm, slots: inputs.slots,
                    q_resid: inputs.q_resid, cache: inputs.gathered,
                }.validate_bms(kv_stride, self.format)?;
            }
        }
        for (buffer, bytes) in [(inputs.q_norm, 1536*2), (inputs.kv_norm, 512*2),
            (inputs.slots, rows*8), (inputs.q_resid, rows*1536*2), (inputs.gathered, gathered),
            (inputs.staging_slots, rows*4)] {
            check(device, buffer, bytes)?;
        }
        for (views, count) in [(inputs.before, unit.commit_before.len()), (inputs.after, unit.commit_after.len())] {
            if count > 0 { for view in views { check(device, view, count*4)?; } }
        }
        check(device, bank, stride)
    }

    fn check_writer(&self, rank: usize, writer: &ContextWriter<'_>, stream: &Stream<'_>,
        layer: usize, inputs: WriterInputs) -> Result<(usize, MlaSealLayer)> {
        let device = writer.programs.device;
        let rows = self.rows.len();
        ensure!(writer.rank == rank && writer.programs.format == self.format && self.staging == writer.staging
            && writer.stream == stream.raw && device.id == stream.device.id
            && std::ptr::eq(device.library, stream.device.library) && rows <= writer.capacity,
            "Kimi BMS writer unit differs from lane");
        let ordinal = writer.layers.binary_search_by_key(&layer, |&(id, _)| id)
            .map_err(|_| anyhow::anyhow!("Kimi BMS nonresident writer layer"))?;
        let target = writer.layers[ordinal].1;
        self.check_inputs(rank, device.id, target.bank, inputs)?;
        Ok((ordinal, target))
    }

    /// Run one prefill layer around the caller's already-bound attention.
    ///
    /// # Safety
    /// Both ranks own distinct live storage with peer access enabled. Sealed
    /// history has been gathered and new pages initialized. A resumed slot
    /// holds its restored staging and private tail on the owner, ordered on
    /// the supplied streams. Slots point to the unit's
    /// consecutive gathered rows. The stage and commit tables are immutable
    /// uploads from this plan. The reader queues on the given rank's stream.
    /// Retain all views and distinct events until both streams drain, including
    /// on failure. On failure discard the unit without advancing its frontier.
    pub unsafe fn execute_layer<'a>(&self, layer: usize, writers: [&ContextWriter<'a>; 2],
        streams: [&Stream<'a>; 2], inputs: [WriterInputs; 2], sealed: &mut [Event<'a>; 2],
        published: &mut [Event<'a>; 2], speculative: bool, mut attend: impl FnMut(usize) -> Result<()>) -> Result<()> {
        ensure!(!speculative || (self.before.is_empty() && self.rows.len() <= cuteafd_core::max_verify_drafts(self.rows.start) + 1
            && self.ranks.iter().all(|rank| rank.commit_before.is_empty())),
            "Kimi BMS verify cannot publish pages before acceptance");
        let validate = |r: usize| self.check_writer(r, writers[r], streams[r], layer, inputs[r]);
        let layers = [validate(0)?, validate(1)?];
        ensure!(inputs[0].projection.stride() == inputs[1].projection.stride(),
            "Kimi BMS producer layout differs between ranks");
        let banks = layers.map(|(_, target)| target.bank);
        let gathered = inputs.map(|input| input.gathered);
        ensure!(writers[0].programs.sparse == writers[1].programs.sparse, "Kimi BMS writer family differs between ranks");
        let spans = self.check_publication(streams, banks, gathered, sealed, published)?;
        let resumed = self.resumed_span(gathered[0].bytes)?;
        if let Some(span) = resumed {
            // SAFETY: matching checked compact and gathered extents. The
            // paired join protects the owner page until its peer finishes
            // reading the original bytes, before the owner's new commit.
            unsafe { self.copy_pages(&[span], streams, banks, gathered, sealed, published)?; }
        }
        for r in 0..2 {
            let (ordinal, target) = layers[r];
            let (w, i, stream) = (writers[r], inputs[r], streams[r]);
            let [stage, launch] = writer_scalars(w.staging, true)?;
            let scalars = [Scalar::I32(i32::try_from(self.rows.len())?), stage, launch];
            // SAFETY: both ranks' extents and split strides checked above.
            // Caller retains non-aliasing staging, metadata and projection
            // buffers until completion, including the split pack scratch.
            stream.device.run(|| unsafe {
                match i.projection {
                    WriterProjection::Packed(qkv) => w.programs.writer.launch(
                        &[qkv.ptr, i.q_norm.ptr, i.kv_norm.ptr, i.slots.ptr, i.q_resid.ptr, i.gathered.ptr,
                            target.staging, i.staging_slots.ptr, w.launch.ptr], &scalars, stream.raw),
                    WriterProjection::Split { q_a, kv_a, kv_stride, scratch } =>
                        w.programs.split[usize::from(kv_stride == 640)].launch(
                            &[q_a.ptr, kv_a.ptr, i.q_norm.ptr, i.kv_norm.ptr, i.slots.ptr,
                                i.q_resid.ptr, i.gathered.ptr, scratch.ptr, target.staging,
                                i.staging_slots.ptr, w.launch.ptr], &scalars, stream.raw),
                }
            })?;
            unsafe { w.programs.commit(stream, i.gathered, target.bank, i.before[0], i.before[1],
                &self.ranks[r].commit_before)?; }
            if !self.before.is_empty() {
                w.sealer.seal(SealSite::PrefillBefore { layer: ordinal }, &self.before)?;
            }
            // Consume immediately so a later peer launch failure cannot leave
            // a stale transfer pending on the successful owner.
            if let Some(physical) = w.resumed.take(ordinal, &self.ranks[r].before.staged)? {
                let span = resumed.context("Kimi BMS staged seal on an aligned unit")?;
                ensure!(span.0 == r && span.1 == physical * span.3 && spans == [span],
                    "Kimi BMS staged seal lacks exact paired transfer");
            }
        }
        // SAFETY: both commits and every staged or direct seal precede
        // these events. Each peer waits for both full-page copies.
        unsafe { self.copy_pages(&spans, streams, banks, gathered, sealed, published)?; }
        for r in 0..2 { attend(r)?; }
        // The caller saves the owner's gathered page before the next layer.
        // Staged BF16 rows past the frontier stay invisible until acceptance.
        if speculative { return Ok(()); }
        for r in 0..2 {
            let (ordinal, target) = layers[r];
            let (w, i, stream) = (writers[r], inputs[r], streams[r]);
            let unit = &self.ranks[r];
            if let Some((page, tail)) = &unit.zero_open_tail {
                let offset = usize::try_from(*page)? * self.format.page_bytes(64, PAGE) + tail.start;
                let dst = view(i.gathered, offset, tail.len())?;
                // SAFETY: this rank's attention has consumed the private plane.
                stream.device.run(|| unsafe { stream.device.library.cuda_zero_bytes_async(dst, dst.bytes, stream.raw) })?;
            }
            // SAFETY: caller retains the final page and its immutable table
            // through this stream's commit and subsequent staged seal.
            unsafe { w.programs.commit(stream, i.gathered, target.bank, i.after[0], i.after[1], &unit.commit_after)?; }
            if !self.after.is_empty() {
                w.sealer.seal(SealSite::PrefillAfter { layer: ordinal }, &self.after)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::memory::{device::{Allocation, Device}, Tag};
    use cuteafd_core::PhysicalKvLayout;

    #[test]
    fn resumed_seal_requires_the_matching_owner_page_and_layer() -> Result<()> {
        let queue = ResumeQueue::default();
        assert!(queue.take(3, &[2]).is_err());
        assert!(queue.sync(3, &[2, 4]).is_err());
        queue.sync(3, &[2])?;
        assert!(queue.sync(3, &[2]).is_err());
        assert!(queue.take(4, &[2]).is_err());
        queue.sync(3, &[2])?;
        assert!(queue.take(3, &[1]).is_err());
        queue.sync(3, &[2])?;
        assert_eq!(queue.take(3, &[2])?, Some(2));
        assert_eq!(queue.take(3, &[])?, None);
        Ok(())
    }

    #[test]
    fn resumed_parity_copies_whole_owner_pages_before_write_and_after_seal() -> Result<()> {
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.peer_ordering_model(&library)?;
        let devices = [0, 1].map(|id| Device { library: &library, id });
        let streams = [Stream::new(devices[0])?, Stream::new(devices[1])?];
        let streams = [&streams[0], &streams[1]];
        let mut ready = [Event::new(devices[0])?, Event::new(devices[1])?];
        let mut done = [Event::new(devices[0])?, Event::new(devices[1])?];
        let mut pool = RefPagePool::parity(8, PAGE, 0);
        pool.alloc_for(0..8)?;
        let pages = [6, 5, 0];
        for &format in MlaKvLayout::BMS {
            let owner = |rank| KimiBmsOwners::new(format, rank, vec![1], 2, 1, 64, 64, 2, true)?
                .context("Kimi BMS test rank owner");
            let owners = [owner(0)?, owner(1)?];
            let stride = format.page_bytes(64, PAGE);
            let allocate = |device| -> Result<_> {
                Ok((Allocation::new(device, 4 * stride, Tag::kv("kimi/mla-pages"))?,
                    Allocation::new(device, 2 * stride, Tag::workspace("kimi/gathered"))?))
            };
            let storage = [allocate(devices[0])?, allocate(devices[1])?];
            let banks = storage.each_ref().map(|(bank, _)| bank.buffer);
            let gathered = storage.each_ref().map(|(_, plane)| plane.buffer);
            for rank in 0..2 {
                let start = rank * PAGE + 13;
                let end = (rank + 1) * PAGE;
                let plan = |unit, call_end| ContextUnit::plan(format, [&owners[0], &owners[1]],
                    1, &pages, &pool, unit, call_end);
                let sequence = SequenceRows {
                    slot: 1, start, rows: end + 1 - start, pages: &pages };
                let call = ContextUnit::plan_call(format, [&owners[0], &owners[1]], &sequence, &pool, 1, 2)?;
                assert_eq!(call.len(), 2);
                assert_eq!(call[1].1.rows, end..end+1);
                let unit = &call[0].1;
                let page = pages[rank] as usize / 2;
                assert_eq!(unit.ranks[rank].before.staged, [page as i32]);
                assert_eq!(unit.ranks[rank].staging_slots, [1; 51]);
                assert_eq!(unit.ranks[1-rank].staging_slots, [-1; 51]);
                let spans = unit.check_publication(streams, banks, gathered, &ready, &done)?;
                let source = unit.resumed_span(gathered[0].bytes)?.unwrap();
                assert_eq!(source, (rank, page * stride, rank * stride, stride));
                assert_eq!(spans, [source]);
                let last = plan(start..end, end)?;
                assert!(last.ranks[rank].before.staged.is_empty());
                assert_eq!(last.ranks[rank].after.staged, [page as i32]);
                let partial = plan(start..start+1, start+1)?;
                assert!(partial.before.is_empty() && partial.after.is_empty());
                assert_eq!(partial.resumed_span(2 * stride)?, Some(source));
                assert!(plan(start..end+1, end+1).is_err());
                for (phase, transfers) in [[source].as_slice(), spans.as_slice()].into_iter().enumerate() {
                    // Opaque byte patterns exercise the complete transfer,
                    // including all four headers, without simulating sealing.
                    let bytes = (0..stride).map(|i| (i * 31 + rank * 17 + phase) as u8).collect::<Vec<_>>();
                    let src = view(banks[rank], page * stride, stride)?;
                    devices[rank].run(|| library.copy_h2d(src, &bytes))?;
                    let before = fixture.events()?.len();
                    // SAFETY: full checked fixture views survive both drains.
                    unsafe { unit.copy_pages(transfers, streams, banks, gathered, &mut ready, &mut done)?; }
                    for stream in streams { stream.drain()?; }
                    let events = fixture.events()?;
                    assert_eq!(events[before..].matches('W').count(), 8);
                    for (device, plane) in devices.into_iter().zip(gathered) {
                        let dst = view(plane, rank * stride, stride)?;
                        let mut actual = vec![0; stride];
                        device.run(|| library.copy_d2h_quiescent(&mut actual, dst))?;
                        assert_eq!(actual, bytes);
                    }
                }
            }
        }
        Ok(())
    }
}
