//! Native packed rank-norm writer and shared MLA seal dispatch for parity prefill.
use super::*;
use crate::shared::{bms_kernels::{MlaSealLayer, ProgramSealer, RankSealer, staging_slot_stride, writer_scalars},
    memory::device::{Event, Stream}, prefix::view};
use cuteafd_ffi::{CuteafdDeviceBuffer as Buffer, programs::Scalar};

/// One rank's lane-local views. Commit tables are [logical, physical].
#[derive(Clone, Copy)]
pub struct WriterInputs {
    pub qkv: Buffer,
    pub q_norm: Buffer,
    pub kv_norm: Buffer,
    pub slots: Buffer,
    pub q_resid: Buffer,
    pub gathered: Buffer,
    pub staging_slots: Buffer,
    pub before: [Buffer; 2],
    pub after: [Buffer; 2],
}

pub struct ContextWriter<'a> {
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
        let mapping = SealPages::Parity { pool_rows: PAGE, rank: owner.rank, ranks: 2,
            family: "kimi_k3", layout: owner.layout, sync: None };
        // SAFETY: owner views above span every slot and resident layer. The
        // caller retains their storage and stream for this sealer's lifetime.
        let rank = unsafe { RankSealer::mla(device, stream.raw, self.seals, list,
            staging_slot_stride(owner.staging)?, layers.iter().map(|&(_, layer)| Some(layer)).collect(), mapping)? }
            .with_launch_rows(owner.launch_rows.rows)?;
        Ok(ContextWriter { programs: self.programs, sealer: ProgramSealer::new(vec![rank]),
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
        for (buffer, bytes) in [(inputs.qkv, rows*2112*2), (inputs.q_norm, 1536*2), (inputs.kv_norm, 512*2),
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
    /// Both ranks own distinct live storage with peer access enabled. History
    /// has been gathered, new pages initialized, and slots point to the unit's
    /// consecutive gathered rows. The stage and commit tables are immutable
    /// uploads from this plan. The reader queues on the given rank's stream.
    /// Retain all views and distinct events until both streams drain, including
    /// on failure. On failure discard the unit without advancing its frontier.
    pub unsafe fn execute_layer<'a>(&self, layer: usize, writers: [&ContextWriter<'a>; 2],
        streams: [&Stream<'a>; 2], inputs: [WriterInputs; 2], sealed: &mut [Event<'a>; 2],
        published: &mut [Event<'a>; 2], mut attend: impl FnMut(usize) -> Result<()>) -> Result<()> {
        let validate = |r: usize| self.check_writer(r, writers[r], streams[r], layer, inputs[r]);
        let layers = [validate(0)?, validate(1)?];
        let banks = layers.map(|(_, target)| target.bank);
        let gathered = inputs.map(|input| input.gathered);
        ensure!(writers[0].programs.sparse == writers[1].programs.sparse, "Kimi BMS writer family differs between ranks");
        self.check_publication(streams, banks, gathered, sealed, published)?;
        for r in 0..2 {
            let (ordinal, target) = layers[r];
            let (w, i, stream) = (writers[r], inputs[r], streams[r]);
            let [stage, launch] = writer_scalars(w.staging, true)?;
            let ptrs = [i.qkv.ptr, i.q_norm.ptr, i.kv_norm.ptr, i.slots.ptr, i.q_resid.ptr, i.gathered.ptr,
                target.staging, i.staging_slots.ptr, w.launch.ptr];
            // SAFETY: both ranks' extents checked above. Immutable slot and
            // commit tables and gathered history are the caller's contract.
            stream.device.run(|| unsafe { w.programs.writer.launch(&ptrs,
                &[Scalar::I32(i32::try_from(self.rows.len())?), stage, launch], stream.raw) })?;
            unsafe { w.programs.commit(stream, i.gathered, target.bank, i.before[0], i.before[1],
                &self.ranks[r].commit_before)?; }
            if !self.before.is_empty() {
                w.sealer.seal(SealSite::PrefillBefore { layer: ordinal }, &self.before)?;
            }
        }
        // SAFETY: both compact owners' commits and direct seals precede the
        // publication events. The reader runs only after both stream joins.
        unsafe { self.publish_before(streams, banks, gathered, sealed, published)?; }
        for r in 0..2 { attend(r)?; }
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
