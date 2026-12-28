//! Unit-owned Engram row windows, serial layer gathers and H2D source fences.
pub mod layer;
pub mod placement;
use crate::shared::memory::Tag;
use crate::shared::memory::{DeviceAllocation, LoadStream};
use crate::shared::memory::row_window::{RowWindow, ScratchGuard, MAX_RESERVE_ROWS};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary};
use cuteafd_loader_placement::{EngramGatherLease, EngramGatherPoll, EngramGatherTicket, EngramGatherView, EngramPipeline, EngramWave};
use std::rc::Rc;

#[cfg(test)]
thread_local! {
    static SKIP_ACQUIRE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Every buffer persists across the upload and gate hooks: these are row planes,
/// not shared scratch. Slots select disjoint windows for the whole unit.
pub struct EngramRowsStorage<'a> {
    stream: LoadStream<'a>,
    weights: DeviceAllocation<'a>,
    scales: DeviceAllocation<'a>,
    embeddings: DeviceAllocation<'a>,
    text_mask: DeviceAllocation<'a>,
    rows: usize,
    unit: usize,
}
pub struct EngramDeviceRows<'a> {
    storage: Rc<EngramRowsStorage<'a>>,
    stream: LoadStream<'a>,
    consume_stream: LoadStream<'a>,
    /// Per unit, never shared between units. Protects L1 -> L14 and slot reuse.
    guard: ScratchGuard<'a>,
    post_gate: *mut std::ffi::c_void,
    gate_recorded: std::cell::Cell<bool>,
    completed: [*mut std::ffi::c_void; 2],
    staged: [Option<usize>; 2],
    window: RowWindow,
    /// Only borrowed fixture uploads need a copy; production gathers are pinned.
    staging: Option<crate::shared::memory::LayerStaging<'a>>,
    library: &'a NativeLibrary,
    capacity: usize,
    ready: Option<(usize, usize)>,
}
pub struct EngramDeviceView {
    pub embeddings: CuteafdDeviceBuffer,
    pub text_mask: CuteafdDeviceBuffer,
    pub rows: usize,
    pub layer_index: usize,
}
pub enum EngramUploadPoll { Pending, Cancelled, Ready(EngramDeviceView) }
impl<'a> EngramDeviceRows<'a> {
    pub fn library(&self) -> &'a NativeLibrary { self.library }
    pub fn device_bytes(rows: usize) -> Result<usize> {
        ensure!((1..=MAX_RESERVE_ROWS).contains(&rows), "invalid Engram device rows");
        Ok(rows * cuteafd_loader_placement::ENGRAM_DEVICE_ROW_BYTES)
    }
    pub fn new(library: &'a NativeLibrary, capacity: usize, available_bytes: usize) -> Result<Self> {
        ensure!(Self::device_bytes(capacity)? <= available_bytes, "Engram rows exceed device budget");
        Self::on_storage(Self::storage(library, capacity, capacity)?)
    }
    pub fn storage(library: &'a NativeLibrary, rows: usize, unit: usize) -> Result<Rc<EngramRowsStorage<'a>>> {
        ensure!((1..=MAX_RESERVE_ROWS).contains(&rows) && (1..=4096).contains(&unit) && unit <= rows,
            "invalid Engram row storage dimensions");
        Ok(Rc::new(EngramRowsStorage {
            stream: LoadStream { library, raw: library.cuda_stream_create()? },
            weights: DeviceAllocation::new(library, rows * 24 * 256, Tag::staging("v41/engram-gather"))?,
            scales: DeviceAllocation::new(library, rows * 24 * 8, Tag::staging("v41/engram-gather"))?,
            embeddings: DeviceAllocation::new(library, rows * 24 * 512, Tag::workspace("v41/engram-gather"))?,
            text_mask: DeviceAllocation::new(library, rows, Tag::workspace("v41/engram-gather"))?, rows, unit,
        }))
    }
    pub fn on_storage(storage: Rc<EngramRowsStorage<'a>>) -> Result<Self> {
        let library = storage.stream.library;
        let capacity = storage.unit;
        Ok(Self { storage, library, capacity, window: RowWindow::NONE, ready: None,
            stream: LoadStream { library, raw: library.cuda_stream_create()? },
            consume_stream: LoadStream { library, raw: library.cuda_stream_create()? },
            guard: ScratchGuard::new(library, &[library.cuda_get_device()?])?,
            post_gate: library.cuda_event_create_ordering()?, gate_recorded: std::cell::Cell::new(false),
            completed: [library.cuda_event_create_ordering()?, library.cuda_event_create_ordering()?],
            staged: [None; 2], staging: None })
    }
    /// Caller drained the previous occupant's entire chain before selecting rows.
    pub fn select_window(&mut self, window: RowWindow) -> Result<()> {
        if let Some(range) = window.range() {
            ensure!(range.start < range.end && range.end <= self.storage.rows && range.len() <= self.capacity,
                "Engram row window outside storage or unit");
        }
        self.reset()?;
        self.window = window;
        Ok(())
    }
    pub fn reset(&mut self) -> Result<()> {
        self.synchronize()?;
        self.staged = [None; 2]; self.ready = None; self.gate_recorded.set(false);
        Ok(())
    }
    /// Record immediately after the gate joined this unit's chain. Never park
    /// copy-engine work behind this event: four parked L14 copies block a fresh
    /// L1 copy across streams at the real 2048-row k4 shape. Existing layer polls
    /// observe completion before taking the ready gather lease from its wave.
    pub fn release_scratch(&self) -> Result<()> {
        self.guard.release()?;
        // SAFETY: own event on this gate's GPU; the chain retains its producer.
        self.gate_recorded.set(unsafe { crate::shared::memory::chain::record_into(self.library, self.post_gate)? });
        Ok(())
    }
    pub fn can_enqueue(&self, layer: usize) -> Result<bool> {
        ensure!(layer < 2, "invalid Engram layer");
        if !self.gate_recorded.get() { return Ok(true); }
        // SAFETY: own event; recording and querying stay on the CUDA thread.
        Ok(unsafe { self.library.cuda_event_query(self.post_gate)? })
    }
    pub async fn wait_enqueue(&self, layer: usize, timeout: std::time::Duration) -> Result<()> {
        tokio::time::timeout(timeout, async {
            let mut backoff = cuteafd_transport::wait_policy::Backoff::new();
            while !self.can_enqueue(layer)? { tokio::task::yield_now().await; backoff.pause(); }
            anyhow::Ok(())
        }).await.context("Engram post-gate completion timed out")?
    }
    #[cfg(test)]
    pub fn test_writer(&self, skip: bool) -> *mut std::ffi::c_void {
        SKIP_ACQUIRE.with(|value| value.set(skip)); self.stream.raw
    }
    unsafe fn acquire_scratch(&self) -> Result<()> {
        #[cfg(test)]
        if SKIP_ACQUIRE.with(|skip| skip.get()) { return Ok(()); }
        // SAFETY: the stream is this unit's live upload stream.
        unsafe { self.guard.acquire(self.stream.raw) }
    }
    fn plane(&self, buffer: CuteafdDeviceBuffer, stride: usize) -> CuteafdDeviceBuffer {
        self.window.apply(buffer, stride)
    }
    fn gathered_buffers(&self, gathered: &EngramGatherView<'_>) -> (CuteafdDeviceBuffer, CuteafdDeviceBuffer) {
        let mut weights = self.plane(self.storage.weights.buffer, 24 * 256);
        let mut scales = self.plane(self.storage.scales.buffer, 24 * 8);
        if gathered.encoding.scales_in_weight_plane() {
            scales = weights;
            scales.ptr = scales.ptr.cast::<u8>().wrapping_add(gathered.weights.len()).cast();
        }
        weights.bytes = gathered.weights.len(); scales.bytes = gathered.scales.len();
        (weights, scales)
    }
    fn validate(&self, gathered: &EngramGatherView<'_>) -> Result<()> {
        ensure!(gathered.rows > 0 && gathered.rows <= self.capacity && self.window.admits(gathered.rows)
            && gathered.layer_index < 2, "invalid gathered Engram dimensions");
        ensure!(gathered.weights.len() == gathered.rows * 24 * gathered.encoding.weight_bytes()
            && gathered.scales.len() == gathered.rows * 24 * gathered.encoding.scale_bytes()
            && gathered.text_mask.len() == gathered.rows, "invalid gathered Engram storage");
        if matches!(
            gathered.encoding,
            cuteafd_loader_placement::EngramEncoding::Nvfp4
                | cuteafd_loader_placement::EngramEncoding::PackedRowFq6
        ) {
            ensure!(
                gathered.global_scale.is_finite() && gathered.global_scale > 0.0,
                "invalid scalar scale/unit ({}) for {:?} Engram gather",
                gathered.global_scale,
                gathered.encoding
            );
        }
        Ok(())
    }
    /// Queue copies only: the source's event is recorded before dequantization.
    unsafe fn enqueue_copies(&self, gathered: &EngramGatherView<'_>, staging: cuteafd_ffi::CuteafdHostBuffer) -> Result<()> {
        let (weights, scales) = self.gathered_buffers(gathered);
        let mask = self.plane(self.storage.text_mask.buffer, 1);
        let base = staging.bytes / (24 * (256 + 8) + 1);
        // Staging stores fixed-capacity planes; NVFP4 packs scales in the weight plane.
        let scale_offset = gathered.encoding.staging_scale_offset(base);
        let planes = [(weights, 0, gathered.weights.len()),
            (scales, scale_offset, gathered.scales.len()), (mask, base * 24 * (256 + 8), gathered.rows)]
            .map(|(destination, offset, bytes)| crate::shared::token_table::CopyPlane { destination, offset, bytes });
        // SAFETY: the unit owns its destination window and retains the source lease.
        unsafe { crate::shared::token_table::enqueue(self.library, staging, &planes, self.stream.raw)?; }
        Ok(())
    }
    unsafe fn dequantize(&self, gathered: &EngramGatherView<'_>) -> Result<()> {
        let (weights, scales) = self.gathered_buffers(gathered);
        let mut embeddings = self.plane(self.storage.embeddings.buffer, 24 * 512);
        embeddings.bytes = gathered.rows * 24 * 512;
        let mut text_mask = self.plane(self.storage.text_mask.buffer, 1);
        text_mask.bytes = gathered.rows;
        let rows = i32::try_from(gathered.rows * 24)?;
        // SAFETY: all input copies (weights, scales, text_mask) precede this kernel on the unit's stream.
        unsafe { match gathered.encoding {
            cuteafd_loader_placement::EngramEncoding::Fp8 => self.library.cuda_engram_dequant_bf16_async(weights, scales, embeddings, rows, self.stream.raw),
            cuteafd_loader_placement::EngramEncoding::Nvfp4 => self.library.cuda_engram_nvfp4_dequant_bf16_async(weights, scales, gathered.global_scale, embeddings, rows, self.stream.raw),
            cuteafd_loader_placement::EngramEncoding::Int8Row => self.library.cuda_engram_int8row_dequant_bf16_async(
                weights,
                scales,
                Some(text_mask),
                embeddings,
                rows,
                self.stream.raw,
            ),
            cuteafd_loader_placement::EngramEncoding::PackedRowFq6 => self.library.cuda_engram_fq6_dequant_bf16_async(
                weights,
                scales,
                gathered.global_scale,
                Some(text_mask),
                embeddings,
                rows,
                self.stream.raw,
            ),
        } }
    }
    /// Early upload does not join/publish the unit chain. Only its matching
    /// gate waits for this event, so L14 cannot serialize layers 2..13.
    pub fn enqueue_lease(&mut self, mut lease: EngramGatherLease, wave: &EngramWave) -> Result<()> {
        let result = self.enqueue_source(&mut lease);
        wave.retain_copy(lease);
        result
    }
    fn enqueue_source(&mut self, lease: &mut EngramGatherLease) -> Result<()> {
        let result = (|| -> Result<()> {
            let gathered = lease.view()?;
            self.validate(&gathered)?;
            ensure!(self.can_enqueue(gathered.layer_index)?, "Engram copy cannot precede post-gate completion");
            let staging = lease.host_buffer().context("production Engram gather must be pinned")?;
            // SAFETY: post-gate event is unit-owned; the lease is retained below.
            unsafe { self.acquire_scratch()?; }
            // SAFETY: retained source and unit-owned disjoint destination.
            let copied = unsafe { self.enqueue_copies(&gathered, staging) };
            let (rows, layer) = (gathered.rows, gathered.layer_index);
            // SAFETY: record even after a partial-copy error: earlier reads
            // may have been queued and must not lose their source fence.
            unsafe { lease.copied_on(self.stream.raw)?; }
            copied?;
            // SAFETY: input and output windows remain owned by this slot.
            unsafe { self.dequantize(&lease.view()?)?; self.library.cuda_event_record(self.completed[layer], self.stream.raw)?; }
            self.staged[layer] = Some(rows);
            Ok(())
        })();
        if result.is_err() { crate::shared::decode_graph::fatal_drain(self.synchronize(), "failed Engram upload"); }
        result
    }
    pub fn staged(&self, layer: usize) -> bool { self.staged[layer].is_some() }
    pub fn consume(&mut self, layer: usize) -> Result<EngramDeviceView> {
        let rows = self.staged[layer].context("Engram layer upload absent")?;
        // SAFETY: event belongs to this slot and includes its dequantization.
        unsafe {
            crate::shared::memory::chain::join(self.library, self.consume_stream.raw)?;
            self.library.cuda_stream_wait_event(self.consume_stream.raw, self.completed[layer])?;
            crate::shared::memory::chain::finish(self.library, self.consume_stream.raw)?;
        }
        self.ready = Some((rows, layer)); self.view()
    }
    pub fn poll_wave(&mut self, pipeline: &EngramPipeline, wave: &mut EngramWave,
        histories: &[&cuteafd_core::EngramHistory], layer: usize) -> Result<EngramUploadPoll> {
        wave.reclaim_copies()?;
        if self.staged(layer) { return Ok(EngramUploadPoll::Ready(self.consume(layer)?)); }
        if !self.can_enqueue(layer)? { return Ok(EngramUploadPoll::Pending); }
        Ok(match pipeline.poll(wave, histories, layer)? {
            EngramGatherPoll::Pending => EngramUploadPoll::Pending,
            EngramGatherPoll::Cancelled => EngramUploadPoll::Cancelled,
            EngramGatherPoll::Ready(lease) => {
                self.enqueue_lease(lease, wave)?;
                EngramUploadPoll::Ready(self.consume(layer)?)
            }
        })
    }
    pub fn poll_upload(&mut self, ticket: &mut EngramGatherTicket) -> Result<EngramUploadPoll> {
        Ok(match ticket.poll()? {
            EngramGatherPoll::Pending => EngramUploadPoll::Pending,
            EngramGatherPoll::Cancelled => EngramUploadPoll::Cancelled,
            EngramGatherPoll::Ready(lease) => EngramUploadPoll::Ready(self.upload(&lease.view()?)?),
        })
    }
    /// Borrowed fixture/reference path; production directly uploads the pinned lease.
    pub fn upload(&mut self, gathered: &EngramGatherView<'_>) -> Result<EngramDeviceView> {
        self.validate(gathered)?;
        if self.staging.is_none() { self.staging = Some(crate::shared::memory::LayerStaging::new(
            self.library, cuteafd_loader_placement::EngramBatchStaging::payload_bytes(self.capacity), 2, "v41/engram-upload")?); }
        let (host, bytes) = self.staging.as_mut().unwrap().region(gathered.layer_index);
        let scale = gathered.encoding.staging_scale_offset(self.capacity);
        bytes[..gathered.weights.len()].copy_from_slice(gathered.weights);
        bytes[scale..scale + gathered.scales.len()].copy_from_slice(gathered.scales);
        let mask = self.capacity * 24 * (256 + 8);
        bytes[mask..mask + gathered.rows].copy_from_slice(gathered.text_mask);
        // SAFETY: borrowed source is copied to slot-owned staging retained until drain.
        unsafe {
            crate::shared::memory::chain::join(self.library, self.stream.raw)?;
            self.acquire_scratch()?; self.enqueue_copies(gathered, host)?; self.dequantize(gathered)?;
            self.library.cuda_event_record(self.completed[gathered.layer_index], self.stream.raw)?;
        }
        self.staged[gathered.layer_index] = Some(gathered.rows);
        self.consume(gathered.layer_index)
    }
    pub async fn upload_cooperative(&mut self, gathered: &EngramGatherView<'_>) -> Result<EngramDeviceView> {
        let view = self.upload(gathered)?;
        if !crate::shared::memory::chain::deferred() { self.stream.wait().await?; }
        Ok(view)
    }
    #[cfg(test)]
    pub async fn check_cooperative(&mut self, gathered: &EngramGatherView<'_>) -> Result<()> {
        let view = self.upload_cooperative(gathered).await?;
        ensure!(view.rows == gathered.rows, "Engram row mismatch"); Ok(())
    }
    pub fn view(&self) -> Result<EngramDeviceView> {
        let (rows, layer_index) = self.ready.context("Engram device rows are not complete")?;
        let mut embeddings = self.plane(self.storage.embeddings.buffer, 24 * 512); embeddings.bytes = rows * 24 * 512;
        let mut text_mask = self.plane(self.storage.text_mask.buffer, 1); text_mask.bytes = rows;
        Ok(EngramDeviceView { embeddings, text_mask, rows, layer_index })
    }
    pub fn synchronize(&self) -> Result<()> {
        // SAFETY: this owner retains the stream.
        unsafe {
            self.library.cuda_stream_synchronize(self.stream.raw)?;
            self.library.cuda_stream_synchronize(self.consume_stream.raw)
        }
    }
}
impl Drop for EngramDeviceRows<'_> {
    fn drop(&mut self) {
        crate::shared::decode_graph::fatal_drain(self.synchronize(), "Engram unit upload");
        for event in self.completed.into_iter().chain(std::iter::once(self.post_gate)) {
            // SAFETY: own events and all producers have drained.
            unsafe { let _ = self.library.cuda_event_destroy(event); }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gathered<'b>(weights: &'b [u8], scales: &'b [u8], layer: usize) -> EngramGatherView<'b> {
        EngramGatherView { weights, scales, text_mask: &[1], rows: 1,
            layer_index: layer, encoding: cuteafd_loader_placement::EngramEncoding::Fp8, global_scale: 1.0 }
    }
    fn queue_layer(owner: &mut EngramDeviceRows<'_>, source: &mut cuteafd_ffi::PinnedBytes, layer: usize) -> Result<()> {
        let rows = source.bytes().len() / cuteafd_loader_placement::EngramBatchStaging::payload_bytes(1);
        source.bytes_mut()[..rows * 24 * 256].fill(if layer == 0 { 0x38 } else { 0x40 });
        source.bytes_mut()[rows * 24 * 256..rows * 24 * (256 + 8)].fill(127);
        source.bytes_mut()[rows * 24 * (256 + 8)..].fill(1);
        let weights = vec![if layer == 0 { 0x38 } else { 0x40 }; rows * 24 * 256];
        let scales = vec![127; rows * 24 * 8];
        let text_mask = vec![1; rows];
        let view = EngramGatherView { weights: &weights, scales: &scales, text_mask: &text_mask, rows,
            layer_index: layer, encoding: cuteafd_loader_placement::EngramEncoding::Fp8, global_scale: 1.0 };
        owner.validate(&view)?;
        // SAFETY: test owns source/streams/windows until every chain drains.
        unsafe {
            owner.acquire_scratch()?;
            owner.enqueue_copies(&view, source.buffer())?;
            source.copied_on(owner.stream.raw)?;
            owner.dequantize(&view)?;
            owner.library.cuda_event_record(owner.completed[layer], owner.stream.raw)?;
        }
        owner.staged[layer] = Some(rows);
        Ok(())
    }
    fn wait_event(lib: &NativeLibrary, event: *mut std::ffi::c_void, timeout: std::time::Duration) -> Result<bool> {
        let deadline = std::time::Instant::now() + timeout;
        loop {
            // SAFETY: caller retains the event throughout this bounded wait.
            if unsafe { lib.cuda_event_query(event)? } { return Ok(true); }
            if std::time::Instant::now() >= deadline { return Ok(false); }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }
    fn layer14_ordering(lib: &NativeLibrary, guarded: bool, held: bool) -> Result<()> {
        use crate::shared::memory::chain::StageChain;
        let mut owner = EngramDeviceRows::new(lib, 1, EngramDeviceRows::device_bytes(1)?)?;
        let mut source = lib.pinned_bytes(cuteafd_loader_placement::EngramBatchStaging::payload_bytes(1), crate::shared::memory::TEST)?;
        queue_layer(&mut owner, &mut source, 0)?;
        owner.synchronize()?;
        assert!(source.copy_ready()?);
        let read = LoadStream { library: lib, raw: lib.cuda_stream_create()? };
        let observed = DeviceAllocation::new(lib, 24 * 512, crate::shared::memory::TEST)?;
        let chain = StageChain::new(lib)?;
        chain.set_device_order(true);
        let runtime = tokio::runtime::Builder::new_current_thread().build()?;
        // Declared after every stream owner so assertion unwinding releases it first.
        // SAFETY: read stream remains live through gate drop.
        let gate = if held { Some(unsafe { cuteafd_ffi::test_support::CudaStreamGate::new(lib, read.raw)? }) } else { None };
        runtime.block_on(chain.handle().scope(async {
            let view = owner.consume(0)?;
            // This read is the gate's buffer consumer, behind the controlled hold.
            // SAFETY: all owners remain live through chain and copy drains.
            unsafe {
                crate::shared::memory::chain::join(lib, read.raw)?;
                lib.copy_d2d_async(observed.buffer, view.embeddings, observed.buffer.bytes, read.raw)?;
                crate::shared::memory::chain::finish(lib, read.raw)?;
            }
            owner.release_scratch()
        }))?;
        owner.test_writer(!guarded);
        let queued = queue_layer(&mut owner, &mut source, 1);
        owner.test_writer(false);
        queued?;
        let done = wait_event(lib, owner.completed[1], std::time::Duration::from_millis(if held && guarded { 100 } else { 3000 }))?;
        if held { assert_eq!(done, !guarded, "L14 completion while L1 gate held, guarded={guarded}"); }
        else { assert!(done, "ungated exact-call warmup"); }
        drop(gate);
        chain.drain()?; owner.synchronize()?;
        assert!(source.copy_ready()?);
        let mut bytes = vec![0; observed.buffer.bytes];
        lib.copy_d2h_quiescent(&mut bytes, observed.buffer)?;
        let expected = [0x80, 0x3f].repeat(24 * 256);
        if guarded || !held { assert_eq!(bytes, expected, "L1 gate read clobbered"); }
        else { assert_ne!(bytes, expected, "skip-wait control failed to clobber"); }
        Ok(())
    }
    fn consume_does_not_join_copy(lib: &NativeLibrary, wrong_stream: bool, held: bool) -> Result<()> {
        use crate::shared::memory::chain::StageChain;
        let mut owner = EngramDeviceRows::new(lib, 1, EngramDeviceRows::device_bytes(1)?)?;
        let mut source = lib.pinned_bytes(cuteafd_loader_placement::EngramBatchStaging::payload_bytes(1), crate::shared::memory::TEST)?;
        queue_layer(&mut owner, &mut source, 0)?;
        owner.synchronize()?; assert!(source.copy_ready()?);
        let hold = LoadStream { library: lib, raw: lib.cuda_stream_create()? };
        let read = LoadStream { library: lib, raw: lib.cuda_stream_create()? };
        let observed = DeviceAllocation::new(lib, 24 * 512, crate::shared::memory::TEST)?;
        let fence = lib.cuda_event_create_ordering()?;
        let done = lib.cuda_event_create_ordering()?;
        let chain = StageChain::new(lib)?; chain.set_device_order(true);
        let runtime = tokio::runtime::Builder::new_current_thread().build()?;
        // SAFETY: hold stream remains live, and gate drop always releases pending work.
        let gate = if held { Some(unsafe { cuteafd_ffi::test_support::CudaStreamGate::new(lib, hold.raw)? }) } else { None };
        // SAFETY: the recorded-but-pending event deliberately holds L14's copy.
        unsafe { lib.cuda_event_record(fence, hold.raw)?; lib.cuda_stream_wait_event(owner.stream.raw, fence)?; }
        queue_layer(&mut owner, &mut source, 1)?;
        runtime.block_on(chain.handle().scope(async {
            if wrong_stream {
                // Negative control: the L1 consume join queues behind held L14.
                // SAFETY: deliberate ordering defect, all storage remains retained.
                unsafe {
                    crate::shared::memory::chain::join(lib, owner.stream.raw)?;
                    lib.cuda_stream_wait_event(owner.stream.raw, owner.completed[0])?;
                    crate::shared::memory::chain::finish(lib, owner.stream.raw)?;
                }
            } else { owner.consume(0)?; }
            // SAFETY: read is a unit-chain consumer with retained output storage.
            unsafe {
                crate::shared::memory::chain::join(lib, read.raw)?;
                lib.copy_d2d_async(observed.buffer,
                    owner.plane(owner.storage.embeddings.buffer, 24 * 512), observed.buffer.bytes, read.raw)?;
                lib.cuda_event_record(done, read.raw)?;
                crate::shared::memory::chain::finish(lib, read.raw)?;
            }
            anyhow::Ok(())
        }))?;
        let completed = wait_event(lib, done, std::time::Duration::from_millis(if held && wrong_stream { 100 } else { 3000 }))?;
        assert_eq!(completed, !held || !wrong_stream, "L1 consume join, wrong_stream={wrong_stream}");
        if held {
            // SAFETY: live event recorded on the held upload stream.
            assert!(!unsafe { lib.cuda_event_query(owner.completed[1])? }, "L14 must remain pending");
            if !wrong_stream {
                let mut bytes = vec![0; observed.buffer.bytes];
                lib.copy_d2h_quiescent(&mut bytes, observed.buffer)?;
                assert_eq!(bytes, [0x80, 0x3f].repeat(24 * 256), "L1 gate must read its own rows");
            }
        }
        drop(gate); chain.drain()?; owner.synchronize()?;
        assert!(source.copy_ready()?);
        // SAFETY: every event producer and waiter has completed.
        unsafe { lib.cuda_event_destroy(fence)?; lib.cuda_event_destroy(done)?; }
        drop(observed);
        Ok(())
    }
    #[test]
    #[ignore = "requires CUDA native library, runs via golden-run --native-test"]
    fn engram_serial_upload_gate_and_consume_stream_controls() -> Result<()> {
        // SAFETY: golden-run supplies the sealed matching native library.
        let lib = unsafe { NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
        for device in 0..2 {
            lib.cuda_set_device(device)?;
            layer14_ordering(&lib, true, false)?;
            consume_does_not_join_copy(&lib, false, false)?;
            for repeat in 0..3 {
                layer14_ordering(&lib, true, true)?;
                layer14_ordering(&lib, false, true)?;
                consume_does_not_join_copy(&lib, false, true)?;
                consume_does_not_join_copy(&lib, true, true)?;
                eprintln!("PASS Engram GPU {device} repeat {repeat}: L14 event guard, skip-wait clobber, independent L1 consume, copy-stream join blocks");
            }
        }
        Ok(())
    }

    fn parked_l14_probe(lib: &NativeLibrary, k: usize, held: bool) -> Result<bool> {
        let rows = 8192usize.div_ceil(k).div_ceil(64) * 64;
        let mut owners = (0..k + 1).map(|_| EngramDeviceRows::new(lib, rows,
            EngramDeviceRows::device_bytes(rows)?)).collect::<Result<Vec<_>>>()?;
        let mut sources = (0..k + 1).map(|_| lib.pinned_bytes(
            cuteafd_loader_placement::EngramBatchStaging::payload_bytes(rows), crate::shared::memory::TEST)).collect::<Result<Vec<_>>>()?;
        let hold = LoadStream { library: lib, raw: lib.cuda_stream_create()? };
        let fence = lib.cuda_event_create_ordering()?;
        // The watchdog also covers a driver blocking inside cudaMemcpyAsync.
        // SAFETY: hold and all copy destinations outlive the controlled gate.
        let gate = if held { Some(unsafe { cuteafd_ffi::test_support::CudaStreamGate::new(lib, hold.raw)? }) } else { None };
        let (stop, stopped) = std::sync::mpsc::channel();
        let released = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let watchdog = gate.as_ref().map(|gate| {
            let release = gate.release_handle(); let fired = released.clone();
            std::thread::spawn(move || {
                if stopped.recv_timeout(std::time::Duration::from_secs(30)).is_err() {
                    fired.store(true, std::sync::atomic::Ordering::Release);
                    release.store(true, std::sync::atomic::Ordering::Release);
                }
            })
        });
        // SAFETY: all producers, waiters, sources and destinations remain live.
        unsafe {
            lib.cuda_event_record(fence, hold.raw)?;
            for (owner, source) in owners.iter_mut().zip(&mut sources).take(k) {
                lib.cuda_stream_wait_event(owner.stream.raw, fence)?;
                queue_layer(owner, source, 1)?;
            }
        }
        queue_layer(&mut owners[k], &mut sources[k], 0)?;
        let fresh_done = wait_event(lib, owners[k].completed[0], std::time::Duration::from_millis(300))?;
        let before_release = !released.load(std::sync::atomic::Ordering::Acquire);
        let mut all_parked = held;
        for owner in owners.iter().take(k) {
            // SAFETY: live event on a held upload stream.
            all_parked &= !unsafe { lib.cuda_event_query(owner.completed[1])? };
        }
        let _ = stop.send(());
        drop(gate);
        if let Some(watchdog) = watchdog { watchdog.join().expect("copy probe watchdog"); }
        for owner in &owners { owner.synchronize()?; }
        // SAFETY: all producers and consumers drained.
        unsafe { lib.cuda_event_destroy(fence)?; }
        Ok(fresh_done && before_release && (!held || all_parked))
    }
    fn host_triggered_l14(lib: &NativeLibrary, k: usize, held: bool) -> Result<()> {
        use std::os::unix::fs::FileExt;
        let rows = 8192usize.div_ceil(k).div_ceil(64) * 64;
        let batch = std::sync::Arc::new(cuteafd_core::EngramHistory::new(0)?
            .prepare(0, &vec![Some(7); rows], rows)?);
        let weights = tempfile::NamedTempFile::new()?;
        let scales = tempfile::NamedTempFile::new()?;
        let count = cuteafd_core::ENGRAM_ROWS[1];
        weights.as_file().set_len(count * 256)?; scales.as_file().set_len(count * 8)?;
        let addresses = batch.hashes().iter().flat_map(|hashes| hashes[1]).collect::<std::collections::BTreeSet<_>>();
        for address in addresses {
            weights.as_file().write_all_at(&[0x40; 256], address * 256)?;
            scales.as_file().write_all_at(&[127; 8], address * 8)?;
        }
        let map = |file: &tempfile::NamedTempFile, width| {
            // SAFETY: private immutable sparse fixture files outlive every gather.
            unsafe { cuteafd_loader_io::MappedTable::single(file.path(), 0, count,
                cuteafd_loader_io::RowFormat { dtype: cuteafd_core::DType::U8, width, row_bytes: width }) }
        };
        let table = std::sync::Arc::new(cuteafd_loader_placement::EngramTable::new(map(&weights, 256)?, map(&scales, 8)?)?);
        let gatherer = cuteafd_loader_placement::EngramGatherer::new_pinned(lib,
            cuteafd_loader_placement::EngramStagingShape::new(rows, k, 1)?)?;
        let runtime = tokio::runtime::Builder::new_current_thread().enable_time().build()?;
        let mut leases = Vec::new();
        for _ in 0..k {
            let mut ticket = gatherer.try_submit(table.clone(), std::slice::from_ref(&batch), 1)?.context("gather admission")?;
            match runtime.block_on(ticket.wait())? {
                EngramGatherPoll::Ready(lease) => leases.push(lease),
                _ => anyhow::bail!("gather fixture cancelled"),
            }
        }
        let mut owners = (0..k + 1).map(|_| EngramDeviceRows::new(lib, rows,
            EngramDeviceRows::device_bytes(rows)?)).collect::<Result<Vec<_>>>()?;
        let mut source = lib.pinned_bytes(cuteafd_loader_placement::EngramBatchStaging::payload_bytes(rows), crate::shared::memory::TEST)?;
        let holds = (0..k).map(|_| Ok(LoadStream { library: lib, raw: lib.cuda_stream_create()? }))
            .collect::<Result<Vec<_>>>()?;
        let mut gates = Vec::new();
        for (owner, hold) in owners.iter().zip(&holds) {
            // SAFETY: each held producer and its post-gate event survive all copies.
            if held { gates.push(unsafe { cuteafd_ffi::test_support::CudaStreamGate::new(lib, hold.raw)? }); }
            // This is the production post-L1-gate event; no copy has been queued.
            unsafe { lib.cuda_event_record(owner.post_gate, hold.raw)?; }
            owner.gate_recorded.set(true);
            if !held {
                // SAFETY: this warmup producer has no controlled hold.
                unsafe { lib.cuda_stream_synchronize(hold.raw)?; }
            }
        }
        for owner in owners.iter().take(k) { assert_eq!(owner.can_enqueue(1)?, !held); }
        queue_layer(&mut owners[k], &mut source, 0)?;
        assert!(wait_event(lib, owners[k].completed[0], std::time::Duration::from_secs(3))?,
            "fresh L1 must complete while every L14 lease is held on the host");
        let mut bytes = vec![0; rows * 24 * 512];
        lib.copy_d2h_quiescent(&mut bytes, owners[k].storage.embeddings.buffer)?;
        assert_eq!(bytes, [0x80, 0x3f].repeat(rows * 24 * 256), "fresh L1 bytes");
        for index in 0..k {
            if held {
                assert!(!owners[index].can_enqueue(1)?);
                // Release exactly this unit; other L14 leases remain host-only.
                gates[index].release_handle().store(true, std::sync::atomic::Ordering::Release);
            }
            runtime.block_on(owners[index].wait_enqueue(1, std::time::Duration::from_secs(3)))?;
            owners[index].enqueue_source(&mut leases[index])?;
            owners[index].synchronize()?;
            lib.copy_d2h_quiescent(&mut bytes, owners[index].storage.embeddings.buffer)?;
            assert_eq!(bytes, [0, 0x40].repeat(rows * 24 * 256), "L14 bytes unit {index}");
            for pending in index + 1..k { assert_eq!(owners[pending].can_enqueue(1)?, !held); }
        }
        drop(gates);
        Ok(())
    }
    #[test]
    #[ignore = "requires CUDA native library, runs via golden-run --native-test"]
    fn engram_host_triggered_l14_avoids_parked_copy_stall() -> Result<()> {
        // SAFETY: golden-run supplies the sealed matching native library.
        let lib = unsafe { NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
        for device in 0..2 {
            lib.cuda_set_device(device)?;
            for k in 2..=4 {
                assert!(parked_l14_probe(&lib, k, false)?, "ungated exact-call warmup");
                host_triggered_l14(&lib, k, false)?;
                for repeat in 0..3 {
                    let progress = parked_l14_probe(&lib, k, true)?;
                    assert_eq!(progress, k < 4, "parked-copy negative control GPU {device} k={k}");
                    host_triggered_l14(&lib, k, true)?;
                    eprintln!("PASS Engram host-triggered GPU {device} k={k} repeat={repeat}: fresh L1, host-held L14 leases, exact L14 bytes; parked control fresh L1={progress}");
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA native library and real packed PLE fixture with CPU reference"]
    fn nvfp4_ple_upload_matches_cpu_reference() -> Result<()> {
        let library = unsafe { NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
        let root = std::path::PathBuf::from(std::env::var("CUTEAFD_PLE_FIXTURE")?);
        let fixtures: serde_json::Value = serde_json::from_slice(&std::fs::read(root.join("manifest.json"))?)?;
        let runtime = tokio::runtime::Builder::new_current_thread().build()?;
        for device in 0..2 {
            library.cuda_set_device(device)?;
            let mut owner = EngramDeviceRows::new(&library, 16, EngramDeviceRows::device_bytes(16)?)?;
            let pointers = (owner.storage.weights.buffer.ptr, owner.storage.scales.buffer.ptr, owner.storage.embeddings.buffer.ptr);
            for _ in 0..2 {
                for (index, fixture) in fixtures.as_array().context("fixture array")?.iter().enumerate() {
                    let layer = fixture["layer"].as_u64().context("layer")?;
                    let weights = std::fs::read(root.join(format!("layer{layer}-weights.bin")))?;
                    let scales = std::fs::read(root.join(format!("layer{layer}-scales.bin")))?;
                    let expected = std::fs::read(root.join(format!("layer{layer}-expected.bin")))?;
                    let mask: Vec<u8> = fixture["text_mask"].as_array().context("mask")?.iter()
                        .map(|v| v.as_u64().unwrap() as u8).collect();
                    // Reuse the owner at smaller and larger live sizes; FP4 scale
                    // placement depends on live rows, not allocation capacity.
                    for rows in [1, mask.len(), 3, mask.len()] {
                        let gathered = EngramGatherView {
                            weights: &weights[..rows*24*128], scales: &scales[..rows*24*16],
                            text_mask: &mask[..rows], rows, layer_index: index,
                            encoding: cuteafd_loader_placement::EngramEncoding::Nvfp4,
                            global_scale: fixture["global_scale"].as_f64().context("global scale")? as f32,
                        };
                        for cooperative in [false, true] {
                            let view = if cooperative { runtime.block_on(owner.upload_cooperative(&gathered))? }
                                else { owner.upload(&gathered)? };
                            let mut actual = vec![0; view.embeddings.bytes];
                            library.copy_d2h_quiescent(&mut actual, view.embeddings)?;
                            assert_eq!(actual, expected[..rows*24*512], "GPU {device}, layer {layer}, rows {rows}");
                            let mut actual_mask = vec![0; rows];
                            library.copy_d2h_quiescent(&mut actual_mask, view.text_mask)?;
                            assert_eq!(actual_mask, mask[..rows]);
                        }
                        runtime.block_on(owner.check_cooperative(&gathered))?;
                        assert_eq!(pointers, (owner.storage.weights.buffer.ptr, owner.storage.scales.buffer.ptr, owner.storage.embeddings.buffer.ptr));
                    }
                    // Reuse the same allocation with the original FP8 format.
                    let weights = vec![0x38; 24*256];
                    let scales = vec![127; 24*8];
                    let gathered = EngramGatherView {
                        weights: &weights, scales: &scales, text_mask: &[1], rows: 1,
                        layer_index: index, encoding: cuteafd_loader_placement::EngramEncoding::Fp8,
                        global_scale: 1.0,
                    };
                    let view = runtime.block_on(owner.upload_cooperative(&gathered))?;
                    let mut actual = vec![0; view.embeddings.bytes];
                    library.copy_d2h_quiescent(&mut actual, view.embeddings)?;
                    assert!(actual.chunks_exact(2).all(|v| v == [0x80, 0x3f]));
                }
            }
        }
        Ok(())
    }

    fn decode_hex(hex: &str) -> Vec<u8> {
        assert_eq!(hex.len() % 2, 0);
        (0..hex.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
            .collect()
    }

    fn sha256_hex(bytes: &[u8]) -> String {
        use sha2::{Digest, Sha256};
        let digest = Sha256::digest(bytes);
        digest.iter().map(|b| format!("{b:02x}")).collect()
    }

    fn load_fitq2_golden_cases() -> Result<Vec<serde_json::Value>> {
        let golden_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../cuteafd-loader-io/tests/fixtures/fitq2_mapped_tables_golden.json");
        let parsed: serde_json::Value = serde_json::from_slice(&std::fs::read(&golden_path)?)?;
        Ok(parsed["cases"].as_array().context("golden cases array")?.clone())
    }

    fn gpu_oracle_devices() -> Vec<i32> {
        if let Ok(raw) = std::env::var("CUTEAFD_TEST_GPU_DEVICES") {
            let parsed: Vec<i32> = raw
                .split(',')
                .filter_map(|s| s.trim().parse::<i32>().ok())
                .collect();
            if !parsed.is_empty() {
                return parsed;
            }
        }
        vec![0]
    }

    /// 0-bit exact GPU numerical oracle against upstream `fitq 2.0` golden fixtures
    /// (`fitq2_mapped_tables_golden.json`), verifying:
    /// - `int8row_engram_256` and `packedrow_fq6_engram_256` match upstream BF16 bit-for-bit
    ///   (including positive F16 subnormals `0x0080`/`0x01fa`, `SCALE_FLOOR = 0x0400`, and large scales).
    /// - Guard canaries before/after output slice are untouched (no OOB writes).
    /// - Both 8-byte aligned and odd 2-byte aligned output slices match bit-for-bit (`fq6` fallback branch).
    /// - Runtime `unit` argument is genuinely multiplied (non-canonical `unit = 0.5` matches independent oracle).
    /// - Invalid arguments (null, short, misaligned, `hash_rows <= 0`, `hash_rows % 24 != 0` with mask,
    ///   non-positive/NaN/Inf `unit`) fail closed.
    #[test]
    #[ignore = "requires CUDA native library and GPU"]
    fn fitq2_engram_gpu_dequant_matches_upstream_golden_and_unit_contract() -> Result<()> {
        use cuteafd_core::reply_ref::to_bf16;
        use cuteafd_loader_io::formats::fitq2::{
            decode_packedrow_fq6_qvalues, FITQ2_FQ6_UNIT_BITS,
        };
        // SAFETY: test loads the matching CUDA native library supplied via CUTEAFD_NATIVE_LIB.
        let lib = unsafe { NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
        let cases = load_fitq2_golden_cases()?;

        for device in gpu_oracle_devices() {
            lib.cuda_set_device(device)?;
            let stream = LoadStream { library: &lib, raw: lib.cuda_stream_create()? };

            for case in &cases {
                let name = case["name"].as_str().context("case name")?;
                let shape = case["shape"].as_array().context("shape")?;
                let rows = shape[0].as_u64().context("rows")? as usize;
                let cols = shape[1].as_u64().context("cols")? as usize;
                if cols != 256 {
                    continue;
                }
                let kind = case["kind"].as_str().context("kind")?;
                let scales_u16: Vec<u16> = case["scales_f16_bits"]
                    .as_array()
                    .context("scales")?
                    .iter()
                    .map(|v| v.as_u64().unwrap() as u16)
                    .collect();
                let mut scales_le = Vec::with_capacity(scales_u16.len() * 2);
                for &s in &scales_u16 {
                    scales_le.extend_from_slice(&s.to_le_bytes());
                }
                let data = decode_hex(case["data_hex"].as_str().context("data_hex")?);
                let expected_bf16 = decode_hex(case["bf16_hex"].as_str().context("bf16_hex")?);
                let expected_sha = case["bf16_sha256"].as_str().context("bf16_sha256")?;
                assert_eq!(sha256_hex(&expected_bf16), expected_sha);

                let d_data = DeviceAllocation::new(&lib, data.len(), crate::shared::memory::TEST)?;
                let d_scales = DeviceAllocation::new(&lib, scales_le.len(), crate::shared::memory::TEST)?;
                lib.copy_h2d(d_data.buffer, &data)?;
                lib.copy_h2d(d_scales.buffer, &scales_le)?;

                // Test both 8-byte aligned offset (32 B guard) and 2-byte-only aligned offset (2 B guard).
                for guard_u16 in [16usize, 1usize] {
                    let guard_bytes = guard_u16 * 2;
                    let total_out_bytes = expected_bf16.len() + 2 * guard_bytes;
                    let d_out_full = DeviceAllocation::new(&lib, total_out_bytes, crate::shared::memory::TEST)?;
                    let sentinel_bytes: Vec<u8> = [0xefu8, 0xbeu8].repeat(total_out_bytes / 2);
                    lib.copy_h2d(d_out_full.buffer, &sentinel_bytes)?;

                    let out_slice = CuteafdDeviceBuffer {
                        ptr: d_out_full.buffer.ptr.cast::<u8>().wrapping_add(guard_bytes).cast(),
                        bytes: expected_bf16.len(),
                        ..d_out_full.buffer
                    };
                    match kind {
                        "int8row" => unsafe {
                            lib.cuda_engram_int8row_dequant_bf16_async(
                                d_data.buffer,
                                d_scales.buffer,
                                None,
                                out_slice,
                                rows as i32,
                                stream.raw,
                            )?;
                        },
                        "packedrow" => {
                            let unit_bits = case["unit_f32_bits"].as_u64().context("unit_f32_bits")? as u32;
                            assert_eq!(unit_bits, FITQ2_FQ6_UNIT_BITS);
                            unsafe {
                                lib.cuda_engram_fq6_dequant_bf16_async(
                                    d_data.buffer,
                                    d_scales.buffer,
                                    f32::from_bits(unit_bits),
                                    None,
                                    out_slice,
                                    rows as i32,
                                    stream.raw,
                                )?;
                            }
                        }
                        other => anyhow::bail!("unexpected golden kind {other}"),
                    }
                    unsafe { lib.cuda_stream_synchronize(stream.raw)?; }
                    let mut full_actual = vec![0u8; total_out_bytes];
                    lib.copy_d2h_quiescent(&mut full_actual, d_out_full.buffer)?;
                    assert_eq!(&full_actual[..guard_bytes], &sentinel_bytes[..guard_bytes], "{name} leading guard clobbered");
                    assert_eq!(&full_actual[total_out_bytes - guard_bytes..], &sentinel_bytes[..guard_bytes], "{name} trailing guard clobbered");
                    let actual_bf16 = &full_actual[guard_bytes..guard_bytes + expected_bf16.len()];
                    assert_eq!(actual_bf16, expected_bf16.as_slice(), "GPU {device} {name} guard_u16={guard_u16} BF16 mismatch");
                    assert_eq!(sha256_hex(actual_bf16), expected_sha);
                }

                // For packedrow fq6, prove runtime `unit` is actually used (NOT hardcoded!).
                if kind == "packedrow" {
                    let custom_unit = 0.5f32;
                    let d_out = DeviceAllocation::new(&lib, expected_bf16.len(), crate::shared::memory::TEST)?;
                    unsafe {
                        lib.cuda_engram_fq6_dequant_bf16_async(
                            d_data.buffer,
                            d_scales.buffer,
                            custom_unit,
                            None,
                            d_out.buffer,
                            rows as i32,
                            stream.raw,
                        )?;
                        lib.cuda_stream_synchronize(stream.raw)?;
                    }
                    let mut actual = vec![0u8; expected_bf16.len()];
                    lib.copy_d2h_quiescent(&mut actual, d_out.buffer)?;
                    let mut expected_custom = Vec::with_capacity(expected_bf16.len());
                    for r in 0..rows {
                        let mut q_buf = [0u8; 256];
                        decode_packedrow_fq6_qvalues(&data[r * 192..(r + 1) * 192], &mut q_buf)?;
                        let sb = scales_u16[r];
                        let exp = (u32::from(sb >> 10) & 31) as i32;
                        let mant = u32::from(sb) & 1023;
                        let scale = if exp == 0 {
                            (mant as f32) * 2f32.powi(-24)
                        } else {
                            f32::from_bits(((exp + 112) as u32) << 23 | (mant << 13))
                        };
                        for &q in &q_buf {
                            let val = ((f32::from(q) - 120.0) * custom_unit) * scale;
                            expected_custom.extend_from_slice(&to_bf16(val).to_le_bytes());
                        }
                    }
                    assert_eq!(actual, expected_custom, "GPU {device} fq6 runtime unit=0.5 mismatch");
                    assert_ne!(actual, expected_bf16, "fq6 kernel ignored custom unit argument");
                }
                eprintln!("PASS GPU {device} golden `{name}` ({rows}x256, 0-bit exact BF16, sha256={expected_sha})");
            }

            // Isolated FFI descriptor & argument rejection matrix at hash_rows = 24 (1 token,
            // divisible by 24) so every guard in both `int8row` and `fq6` is individually
            // observable without earlier checks shadowing later ones (OCR #5279 I1).
            let rej_rows: i32 = 24;
            let i8_bytes = (rej_rows as usize) * 256;
            let fq6_bytes = (rej_rows as usize) * 192;
            let scale_bytes = (rej_rows as usize) * 2;
            let out_bytes = (rej_rows as usize) * 512;
            let unit = f32::from_bits(FITQ2_FQ6_UNIT_BITS);

            // Oversized backing allocations (+4 B / +1 row where needed) let alignment and
            // divisibility checks fail solely on their own invariant, never on byte length.
            let d_w_i8 = DeviceAllocation::new(&lib, i8_bytes + 256, crate::shared::memory::TEST)?;
            let d_w_fq6 = DeviceAllocation::new(&lib, fq6_bytes + 192, crate::shared::memory::TEST)?;
            let d_s = DeviceAllocation::new(&lib, scale_bytes + 4, crate::shared::memory::TEST)?;
            let d_out = DeviceAllocation::new(&lib, out_bytes + 512, crate::shared::memory::TEST)?;
            let d_mask = DeviceAllocation::new(&lib, 2, crate::shared::memory::TEST)?;
            lib.copy_h2d(d_w_i8.buffer, &vec![0u8; i8_bytes + 256])?;
            lib.copy_h2d(d_w_fq6.buffer, &vec![0u8; fq6_bytes + 192])?;
            lib.copy_h2d(d_s.buffer, &vec![0u8; scale_bytes + 4])?;
            lib.copy_h2d(d_mask.buffer, &[1u8, 1u8])?;

            let w_i8_ok = CuteafdDeviceBuffer { ptr: d_w_i8.buffer.ptr, bytes: i8_bytes, ..d_w_i8.buffer };
            let w_fq6_ok = CuteafdDeviceBuffer { ptr: d_w_fq6.buffer.ptr, bytes: fq6_bytes, ..d_w_fq6.buffer };
            let s_ok = CuteafdDeviceBuffer { ptr: d_s.buffer.ptr, bytes: scale_bytes, ..d_s.buffer };
            let out_ok = CuteafdDeviceBuffer { ptr: d_out.buffer.ptr, bytes: out_bytes, ..d_out.buffer };
            let mask_ok = CuteafdDeviceBuffer { ptr: d_mask.buffer.ptr, bytes: 1, ..d_mask.buffer };

            let null_buf = |bytes: usize| CuteafdDeviceBuffer {
                ptr: std::ptr::null_mut(),
                bytes,
                ..d_out.buffer
            };
            let shrunk = |buf: CuteafdDeviceBuffer| CuteafdDeviceBuffer {
                bytes: buf.bytes - 1,
                ..buf
            };
            let shifted = |buf: CuteafdDeviceBuffer, delta: usize, bytes: usize| CuteafdDeviceBuffer {
                ptr: buf.ptr.cast::<u8>().wrapping_add(delta).cast(),
                bytes,
                ..buf
            };

            // Baseline: valid 24-row masked calls succeed for both formats.
            unsafe {
                lib.cuda_engram_int8row_dequant_bf16_async(
                    w_i8_ok, s_ok, Some(mask_ok), out_ok, rej_rows, stream.raw,
                )?;
                lib.cuda_engram_fq6_dequant_bf16_async(
                    w_fq6_ok, s_ok, unit, Some(mask_ok), out_ok, rej_rows, stream.raw,
                )?;
                lib.cuda_stream_synchronize(stream.raw)?;
            }

            let zero_len_mask = CuteafdDeviceBuffer { ptr: d_mask.buffer.ptr, bytes: 0, ..d_mask.buffer };
            let null_mask = null_buf(1);
            let s_unaligned = shifted(d_s.buffer, 1, scale_bytes);
            let out_unaligned = shifted(d_out.buffer, 1, out_bytes);
            let fq6_unaligned = shifted(d_w_fq6.buffer, 2, fq6_bytes);

            // Int8Row isolated single-field rejections (hash_rows = 24 unless testing row count).
            let i8_rejections: [(&str, CuteafdDeviceBuffer, CuteafdDeviceBuffer, Option<CuteafdDeviceBuffer>, CuteafdDeviceBuffer, i32); 13] = [
                ("null weights", null_buf(i8_bytes), s_ok, Some(mask_ok), out_ok, rej_rows),
                ("null scales", w_i8_ok, null_buf(scale_bytes), Some(mask_ok), out_ok, rej_rows),
                ("null out", w_i8_ok, s_ok, Some(mask_ok), null_buf(out_bytes), rej_rows),
                ("undersized weights", shrunk(w_i8_ok), s_ok, Some(mask_ok), out_ok, rej_rows),
                ("undersized scales", w_i8_ok, shrunk(s_ok), Some(mask_ok), out_ok, rej_rows),
                ("undersized out", w_i8_ok, s_ok, Some(mask_ok), shrunk(out_ok), rej_rows),
                ("null mask ptr", w_i8_ok, s_ok, Some(null_mask), out_ok, rej_rows),
                ("zero-byte mask", w_i8_ok, s_ok, Some(zero_len_mask), out_ok, rej_rows),
                ("misaligned scales (+1B)", w_i8_ok, s_unaligned, Some(mask_ok), out_ok, rej_rows),
                ("misaligned out (+1B)", w_i8_ok, s_ok, Some(mask_ok), out_unaligned, rej_rows),
                ("non-divisible mask rows=25", d_w_i8.buffer, d_s.buffer, Some(d_mask.buffer), d_out.buffer, 25),
                ("zero hash_rows", w_i8_ok, s_ok, None, out_ok, 0),
                ("negative hash_rows", w_i8_ok, s_ok, None, out_ok, -24),
            ];
            for (case, w, s, m, o, r) in i8_rejections {
                assert!(
                    unsafe { lib.cuda_engram_int8row_dequant_bf16_async(w, s, m, o, r, stream.raw) }.is_err(),
                    "GPU {device} int8row failed to reject `{case}`"
                );
            }

            // PackedRow (fq6) isolated single-field rejections.
            let fq6_rejections: [(&str, CuteafdDeviceBuffer, CuteafdDeviceBuffer, f32, Option<CuteafdDeviceBuffer>, CuteafdDeviceBuffer, i32); 19] = [
                ("null streams", null_buf(fq6_bytes), s_ok, unit, Some(mask_ok), out_ok, rej_rows),
                ("null scales", w_fq6_ok, null_buf(scale_bytes), unit, Some(mask_ok), out_ok, rej_rows),
                ("null out", w_fq6_ok, s_ok, unit, Some(mask_ok), null_buf(out_bytes), rej_rows),
                ("undersized streams", shrunk(w_fq6_ok), s_ok, unit, Some(mask_ok), out_ok, rej_rows),
                ("undersized scales", w_fq6_ok, shrunk(s_ok), unit, Some(mask_ok), out_ok, rej_rows),
                ("undersized out", w_fq6_ok, s_ok, unit, Some(mask_ok), shrunk(out_ok), rej_rows),
                ("null mask ptr", w_fq6_ok, s_ok, unit, Some(null_mask), out_ok, rej_rows),
                ("zero-byte mask", w_fq6_ok, s_ok, unit, Some(zero_len_mask), out_ok, rej_rows),
                ("misaligned streams (+2B)", fq6_unaligned, s_ok, unit, Some(mask_ok), out_ok, rej_rows),
                ("misaligned scales (+1B)", w_fq6_ok, s_unaligned, unit, Some(mask_ok), out_ok, rej_rows),
                ("misaligned out (+1B)", w_fq6_ok, s_ok, unit, Some(mask_ok), out_unaligned, rej_rows),
                ("non-divisible mask rows=25", d_w_fq6.buffer, d_s.buffer, unit, Some(d_mask.buffer), d_out.buffer, 25),
                ("zero hash_rows", w_fq6_ok, s_ok, unit, None, out_ok, 0),
                ("negative hash_rows", w_fq6_ok, s_ok, unit, None, out_ok, -24),
                ("unit == 0.0", w_fq6_ok, s_ok, 0.0, Some(mask_ok), out_ok, rej_rows),
                ("unit < 0.0", w_fq6_ok, s_ok, -0.035, Some(mask_ok), out_ok, rej_rows),
                ("unit == NaN", w_fq6_ok, s_ok, f32::NAN, Some(mask_ok), out_ok, rej_rows),
                ("unit == +Inf", w_fq6_ok, s_ok, f32::INFINITY, Some(mask_ok), out_ok, rej_rows),
                ("unit == -Inf", w_fq6_ok, s_ok, f32::NEG_INFINITY, Some(mask_ok), out_ok, rej_rows),
            ];
            for (case, w, s, u, m, o, r) in fq6_rejections {
                assert!(
                    unsafe { lib.cuda_engram_fq6_dequant_bf16_async(w, s, u, m, o, r, stream.raw) }.is_err(),
                    "GPU {device} fq6 failed to reject `{case}`"
                );
            }
            eprintln!("PASS GPU {device} FFI 24-row rejection matrix (13 int8row + 19 fq6 isolated cases)");
        }
        Ok(())
    }

    /// End-to-end GPU test of `EngramBatchStaging` -> `EngramDeviceRows` + `#5268` mask poison +
    /// CUDA graph capture/replay with mutated inputs + strict `m=1 == m=4 == m=17 == m=64 == m=512`
    /// batch-width invariance + optional real downloaded `3.25bpw` / `2.60bpw` Engram shard spot-check.
    #[test]
    #[ignore = "requires CUDA native library and GPU"]
    fn fitq2_engram_gpu_pipeline_mask_poison_graph_and_batch_invariance() -> Result<()> {
        use cuteafd_core::{DType, EngramHistory, ENGRAM_ROWS};
        use cuteafd_loader_io::formats::fitq2::{
            decode_int8row_row, decode_packedrow_fq6_row, FITQ2_FQ6_UNIT_BITS,
        };
        use cuteafd_loader_io::{MappedFitq2Table, MappedTable, RowFormat};
        use cuteafd_loader_placement::{EngramBatchStaging, EngramEncoding, EngramTable};
        use std::collections::BTreeSet;
        use std::os::unix::fs::FileExt;

        // SAFETY: test loads the matching CUDA native library supplied via CUTEAFD_NATIVE_LIB.
        let lib = unsafe { NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
        let runtime = tokio::runtime::Builder::new_current_thread().build()?;

        // Prepare a 512-token mixed sequence: text tokens, masked image slots (None), and duplicates.
        let history = EngramHistory::new(0)?;
        let full_tokens: Vec<Option<u32>> = (0..512usize)
            .map(|i| {
                if i % 7 == 1 || i % 13 == 0 {
                    None
                } else {
                    Some(((i % 19) * 37 + 100) as u32)
                }
            })
            .collect();
        let batch_widths = [1usize, 4, 17, 64, 512];
        let batches: Vec<_> = batch_widths
            .iter()
            .map(|&m| history.prepare(0, &full_tokens[..m], m))
            .collect::<Result<Vec<_>, _>>()?;
        let all_addrs: BTreeSet<u64> = batches
            .iter()
            .flat_map(|b| {
                b.hashes()
                    .iter()
                    .enumerate()
                    .filter(|&(i, _)| b.is_image(i) == Some(false))
                    .flat_map(|(_, h)| h[0].iter().copied())
            })
            .collect();

        // Build realistic sparse 384M-row files for both Int8Row and PackedRowFq6.
        let valid_scales = [0x3c00u16, 0x0400, 0x0080, 0x0001, 0x4200, 0x3555, 0x5234];
        let build_sparse_table = |encoding: EngramEncoding| -> Result<(tempfile::NamedTempFile, tempfile::NamedTempFile, EngramTable)> {
            let wb = encoding.weight_bytes();
            let wf = tempfile::NamedTempFile::new()?;
            let sf = tempfile::NamedTempFile::new()?;
            wf.as_file().set_len(ENGRAM_ROWS[0] * wb as u64)?;
            sf.as_file().set_len(ENGRAM_ROWS[0] * 2)?;
            for &addr in &all_addrs {
                let mut x = addr.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_1234_5678_9ABC;
                let payload: Vec<u8> = (0..wb)
                    .map(|_| {
                        x ^= x << 13;
                        x ^= x >> 7;
                        x ^= x << 17;
                        (x & 0xff) as u8
                    })
                    .collect();
                let sc = valid_scales[(addr as usize) % valid_scales.len()];
                wf.as_file().write_all_at(&payload, addr * wb as u64)?;
                sf.as_file().write_all_at(&sc.to_le_bytes(), addr * 2)?;
            }
            // SAFETY: immutable temp files outlive the returned EngramTable.
            let wm = unsafe { MappedTable::single(wf.path(), 0, ENGRAM_ROWS[0], RowFormat::of(DType::U8, wb)?)? };
            // SAFETY: immutable temp files outlive the returned EngramTable.
            let sm = unsafe { MappedTable::single(sf.path(), 0, ENGRAM_ROWS[0], RowFormat::of(DType::F16, 1)?)? };
            let tbl = match encoding {
                EngramEncoding::Int8Row => EngramTable::new_int8row(wm, sm)?,
                EngramEncoding::PackedRowFq6 => EngramTable::new_packedrow_fq6(wm, sm, FITQ2_FQ6_UNIT_BITS)?,
                _ => unreachable!(),
            };
            Ok((wf, sf, tbl))
        };

        let (_wf_i8, _sf_i8, table_i8) = build_sparse_table(EngramEncoding::Int8Row)?;
        let (_wf_fq6, _sf_fq6, table_fq6) = build_sparse_table(EngramEncoding::PackedRowFq6)?;

        let cpu_oracle_view = |view: &EngramGatherView<'_>| -> Result<Vec<u8>> {
            let wb = view.encoding.weight_bytes();
            let sb = view.encoding.scale_bytes();
            let mut expected = vec![0u8; view.rows * 24 * 512];
            for tok in 0..view.rows {
                for head in 0..24 {
                    let slot = tok * 24 + head;
                    let dst = &mut expected[slot * 512..(slot + 1) * 512];
                    if view.text_mask[tok] == 0 {
                        dst.fill(0);
                    } else {
                        let w = &view.weights[slot * wb..(slot + 1) * wb];
                        let s = &view.scales[slot * sb..(slot + 1) * sb];
                        match view.encoding {
                            EngramEncoding::Int8Row => decode_int8row_row("oracle", slot as u64, s, w, dst)?,
                            EngramEncoding::PackedRowFq6 => decode_packedrow_fq6_row(
                                "oracle",
                                slot as u64,
                                view.global_scale.to_bits(),
                                s,
                                w,
                                dst,
                            )?,
                            _ => unreachable!(),
                        }
                    }
                }
            }
            Ok(expected)
        };

        for device in gpu_oracle_devices() {
            lib.cuda_set_device(device)?;
            let mut owner = EngramDeviceRows::new(&lib, 512, EngramDeviceRows::device_bytes(512)?)?;
            let ptrs_before = (
                owner.storage.weights.buffer.ptr,
                owner.storage.scales.buffer.ptr,
                owner.storage.embeddings.buffer.ptr,
                owner.storage.text_mask.buffer.ptr,
            );
            let mut staging = EngramBatchStaging::new(512)?;

            // 1. Full staging -> GPU pipeline across m = 1, 4, 17, 64, 512 for BOTH encodings.
            for (encoding, table) in [
                (EngramEncoding::Int8Row, &table_i8),
                (EngramEncoding::PackedRowFq6, &table_fq6),
            ] {
                let mut ref_m512: Option<Vec<u8>> = None;
                // Run descending first so m=512 is reference, then verify every smaller width matches bitwise.
                for (b_idx, &m) in batch_widths.iter().enumerate().rev() {
                    let gathered = staging.gather(table, &[&batches[b_idx]], 0)?;
                    let expected = cpu_oracle_view(&gathered)?;
                    for cooperative in [false, true] {
                        let view = if cooperative {
                            runtime.block_on(owner.upload_cooperative(&gathered))?
                        } else {
                            owner.upload(&gathered)?
                        };
                        let mut actual = vec![0u8; view.embeddings.bytes];
                        lib.copy_d2h_quiescent(&mut actual, view.embeddings)?;
                        assert_eq!(actual, expected, "GPU {device} {encoding:?} m={m} coop={cooperative} oracle mismatch");
                        let mut actual_mask = vec![0u8; m];
                        lib.copy_d2h_quiescent(&mut actual_mask, view.text_mask)?;
                        assert_eq!(actual_mask, gathered.text_mask);
                        if m == 512 {
                            ref_m512 = Some(actual);
                        } else {
                            let big = ref_m512.as_ref().unwrap();
                            assert_eq!(
                                actual.as_slice(),
                                &big[..m * 24 * 512],
                                "GPU {device} {encoding:?} m={m} != m=512 prefix (batch-width invariance violated!)"
                            );
                        }
                    }
                    assert_eq!(
                        ptrs_before,
                        (
                            owner.storage.weights.buffer.ptr,
                            owner.storage.scales.buffer.ptr,
                            owner.storage.embeddings.buffer.ptr,
                            owner.storage.text_mask.buffer.ptr,
                        ),
                        "EngramDeviceRows pointers changed (unexpected reallocation)"
                    );
                }
                eprintln!("PASS GPU {device} {encoding:?}: 0-bit exact pipeline + m={{1,4,17,64,512}} bitwise invariance + 0B VRAM growth");
            }

            // 2. #5268 CRITICAL POISON TEST + CUDA GRAPH CAPTURE/REPLAY WITH MUTATED INPUTS.
            let stream = LoadStream { library: &lib, raw: lib.cuda_stream_create()? };
            for encoding in [EngramEncoding::Int8Row, EngramEncoding::PackedRowFq6] {
                let wb = encoding.weight_bytes();
                let m = 64usize;
                let hash_rows = m * 24;
                let d_w = DeviceAllocation::new(&lib, hash_rows * wb, crate::shared::memory::TEST)?;
                let d_s = DeviceAllocation::new(&lib, hash_rows * 2, crate::shared::memory::TEST)?;
                let d_mask = DeviceAllocation::new(&lib, m, crate::shared::memory::TEST)?;
                let d_out = DeviceAllocation::new(&lib, hash_rows * 512, crate::shared::memory::TEST)?;

                // Build pass-0 inputs: odd tokens masked (text_mask = 0) with POISON non-zero weights
                // AND NaN/Inf/negative F16 scales (0x7e00, 0xfc00, 0xbc00) to prove kernel emits literal 0x0000!
                let build_inputs = |invert_mask: bool| -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
                    let mut w = vec![0u8; hash_rows * wb];
                    let mut s = vec![0u8; hash_rows * 2];
                    let mut mask = vec![0u8; m];
                    let mut expected = vec![0u8; hash_rows * 512];
                    let poison_scales = [0x7e00u16, 0xfc00, 0x7c00, 0xbc00, 0x8000, 0x0000];
                    for tok in 0..m {
                        let is_text = if invert_mask { tok % 3 == 0 } else { tok % 2 == 0 };
                        mask[tok] = u8::from(is_text);
                        for head in 0..24 {
                            let slot = tok * 24 + head;
                            let w_dst = &mut w[slot * wb..(slot + 1) * wb];
                            let s_dst = &mut s[slot * 2..(slot + 1) * 2];
                            let e_dst = &mut expected[slot * 512..(slot + 1) * 512];
                            if !is_text {
                                // Poison non-zero bytes + NaN/Inf/negative/zero F16 scales!
                                for (j, b) in w_dst.iter_mut().enumerate() {
                                    *b = (((slot * 19 + j * 37 + 13) % 253) + 1) as u8;
                                }
                                let bad_sc = poison_scales[slot % poison_scales.len()];
                                s_dst.copy_from_slice(&bad_sc.to_le_bytes());
                                // #5268 invariant: MUST be literal BF16 +0.0 (0x0000)!
                                e_dst.fill(0);
                            } else {
                                for (j, b) in w_dst.iter_mut().enumerate() {
                                    *b = ((slot * 41 + j * 17 + usize::from(invert_mask) * 73) & 0xff) as u8;
                                }
                                let good_sc = valid_scales[(slot + usize::from(invert_mask) * 3) % valid_scales.len()];
                                s_dst.copy_from_slice(&good_sc.to_le_bytes());
                                match encoding {
                                    EngramEncoding::Int8Row => {
                                        decode_int8row_row("poison", slot as u64, s_dst, w_dst, e_dst).unwrap();
                                    }
                                    EngramEncoding::PackedRowFq6 => {
                                        decode_packedrow_fq6_row(
                                            "poison",
                                            slot as u64,
                                            FITQ2_FQ6_UNIT_BITS,
                                            s_dst,
                                            w_dst,
                                            e_dst,
                                        )
                                        .unwrap();
                                    }
                                    _ => unreachable!(),
                                }
                            }
                        }
                    }
                    (w, s, mask, expected)
                };

                let (w0, s0, mask0, exp0) = build_inputs(false);
                lib.copy_h2d(d_w.buffer, &w0)?;
                lib.copy_h2d(d_s.buffer, &s0)?;
                lib.copy_h2d(d_mask.buffer, &mask0)?;
                // Fill output with non-zero sentinel so skipped writes would be caught immediately.
                lib.copy_h2d(d_out.buffer, &[0xefu8, 0xbeu8].repeat(hash_rows * 256))?;

                // Capture inside CUDA graph on stream.
                let graph_exec = unsafe {
                    lib.cuda_graph_begin_capture(stream.raw)?;
                    let launch_res = match encoding {
                        EngramEncoding::Int8Row => lib.cuda_engram_int8row_dequant_bf16_async(
                            d_w.buffer, d_s.buffer, Some(d_mask.buffer), d_out.buffer, hash_rows as i32, stream.raw,
                        ),
                        EngramEncoding::PackedRowFq6 => lib.cuda_engram_fq6_dequant_bf16_async(
                            d_w.buffer, d_s.buffer, f32::from_bits(FITQ2_FQ6_UNIT_BITS),
                            Some(d_mask.buffer), d_out.buffer, hash_rows as i32, stream.raw,
                        ),
                        _ => unreachable!(),
                    };
                    let end_res = lib.cuda_graph_end_capture_for_test(stream.raw);
                    launch_res?;
                    end_res?
                };

                // Replay #1 on pass-0 poisoned inputs.
                unsafe {
                    lib.cuda_graph_launch(graph_exec, stream.raw)?;
                    lib.cuda_stream_synchronize(stream.raw)?;
                }
                let mut act0 = vec![0u8; hash_rows * 512];
                lib.copy_d2h_quiescent(&mut act0, d_out.buffer)?;
                assert_eq!(act0, exp0, "GPU {device} {encoding:?} graph replay #1 poison/mask mismatch");

                // Mutate ALL inputs in-place (inverted mask + new poisoned rows) and replay #2.
                let (w1, s1, mask1, exp1) = build_inputs(true);
                lib.copy_h2d(d_w.buffer, &w1)?;
                lib.copy_h2d(d_s.buffer, &s1)?;
                lib.copy_h2d(d_mask.buffer, &mask1)?;
                lib.copy_h2d(d_out.buffer, &[0xadu8, 0xdeu8].repeat(hash_rows * 256))?;
                unsafe {
                    lib.cuda_graph_launch(graph_exec, stream.raw)?;
                    lib.cuda_stream_synchronize(stream.raw)?;
                    lib.cuda_graph_exec_destroy(graph_exec)?;
                }
                let mut act1 = vec![0u8; hash_rows * 512];
                lib.copy_d2h_quiescent(&mut act1, d_out.buffer)?;
                assert_eq!(act1, exp1, "GPU {device} {encoding:?} graph replay #2 mutated-inputs mismatch");
                eprintln!("PASS GPU {device} {encoding:?}: #5268 poison masked rows == literal 0x0000 + CUDA graph capture/replay (2 mutated passes)");
            }

            // 3. Optional real downloaded checkpoint shard spot-check (BOTH Layer 1 and Layer 14, 0-bit exact!).
            for (env_var, expected_kind) in [
                ("CUTEAFD_FITQ2_INT8ROW_SNAPSHOT", EngramEncoding::Int8Row),
                ("CUTEAFD_FITQ2_FQ6_SNAPSHOT", EngramEncoding::PackedRowFq6),
            ] {
                let Ok(snap_str) = std::env::var(env_var) else { continue };
                let snap = std::path::Path::new(&snap_str);
                let manifest_json: serde_json::Value =
                    serde_json::from_slice(&std::fs::read(snap.join("fitq_manifest.json"))?)?;
                for layer in [1i64, 14i64] {
                    let rec_name = format!("layers.{layer}.engram.embed.weight");
                    let rec_json = &manifest_json["tensors"][&rec_name];
                    let shard_idx = rec_json["shard"].as_u64().context("shard index")? as usize;
                    let shard_file = manifest_json["meta"]["shards"][shard_idx]["file"]
                        .as_str()
                        .context("shard file")?
                        .to_owned();
                    let shard_path = snap.join(&shard_file);
                    if !shard_path.is_file() {
                        eprintln!("SKIP real shard `{env_var}` {rec_name}: {shard_file} not yet downloaded");
                        continue;
                    }
                    let header_metas = cuteafd_loader_io::read_safetensors_metadata(&shard_path)?;
                    let mut parts = std::collections::BTreeMap::new();
                    for (field, phys_val) in rec_json["parts"].as_object().context("parts")?.iter() {
                        let phys = phys_val.as_str().context("part physical name")?;
                        let meta = header_metas
                            .iter()
                            .find(|m| m.name == phys)
                            .with_context(|| format!("missing shard tensor {phys} in {shard_file}"))?
                            .clone();
                        parts.insert(field.clone(), meta);
                    }
                    let shape: Vec<usize> = rec_json["shape"]
                        .as_array()
                        .context("shape")?
                        .iter()
                        .map(|v| v.as_u64().unwrap() as usize)
                        .collect();
                    let kind = match rec_json["kind"].as_str().context("kind")? {
                        "int8row" => cuteafd_loader_io::formats::fitq2::Kind::Int8Row,
                        "packedrow" => cuteafd_loader_io::formats::fitq2::Kind::PackedRow {
                            marker: cuteafd_loader_io::formats::fitq2::FITQ2_FQ6_MARKER,
                            unit_bits: (rec_json["unit"].as_f64().context("unit")? as f32).to_bits(),
                        },
                        other => anyhow::bail!("unexpected real shard kind {other}"),
                    };
                    let rec = cuteafd_loader_io::formats::fitq2::Record {
                        kind,
                        shape,
                        layer,
                        role: "table".into(),
                        shard: shard_file,
                        parts,
                    };
                    // SAFETY: downloaded checkpoint shard is immutable during test.
                    let mapped = unsafe { MappedFitq2Table::open_record(snap, &rec_name, &rec)? };
                    let total_rows = mapped.rows();
                    // Sample low, mid, and >2^31-byte-offset tail rows (24 rows = 1 token).
                    let sample_rows: Vec<u64> = (0..8)
                        .chain((total_rows / 2)..(total_rows / 2 + 8))
                        .chain((total_rows - 8)..total_rows)
                        .collect();
                    let mut expected_bf16 = vec![0u8; sample_rows.len() * 512];
                    mapped.gather_bf16_into(&sample_rows, &mut expected_bf16)?;
                    let wb = mapped.encoding().data_row_bytes();
                    let mut raw_data = vec![0u8; sample_rows.len() * wb];
                    let mut raw_scales = vec![0u8; sample_rows.len() * 2];
                    mapped.gather_raw_into(&sample_rows, &mut raw_data, &mut raw_scales)?;

                    let d_w = DeviceAllocation::new(&lib, raw_data.len(), crate::shared::memory::TEST)?;
                    let d_s = DeviceAllocation::new(&lib, raw_scales.len(), crate::shared::memory::TEST)?;
                    let d_out = DeviceAllocation::new(&lib, expected_bf16.len(), crate::shared::memory::TEST)?;
                    lib.copy_h2d(d_w.buffer, &raw_data)?;
                    lib.copy_h2d(d_s.buffer, &raw_scales)?;
                    match expected_kind {
                        EngramEncoding::Int8Row => unsafe {
                            lib.cuda_engram_int8row_dequant_bf16_async(
                                d_w.buffer, d_s.buffer, None, d_out.buffer, sample_rows.len() as i32, stream.raw,
                            )?;
                        },
                        EngramEncoding::PackedRowFq6 => {
                            let cuteafd_loader_io::Fitq2MappedTableEncoding::PackedRowFq6 { unit_bits, .. } = mapped.encoding() else {
                                anyhow::bail!("expected PackedRowFq6");
                            };
                            unsafe {
                                lib.cuda_engram_fq6_dequant_bf16_async(
                                    d_w.buffer, d_s.buffer, f32::from_bits(unit_bits),
                                    None, d_out.buffer, sample_rows.len() as i32, stream.raw,
                                )?;
                            }
                        }
                        _ => unreachable!(),
                    }
                    unsafe { lib.cuda_stream_synchronize(stream.raw)?; }
                    let mut actual = vec![0u8; expected_bf16.len()];
                    lib.copy_d2h_quiescent(&mut actual, d_out.buffer)?;
                    assert_eq!(actual, expected_bf16, "GPU {device} real shard `{env_var}` {rec_name} BF16 mismatch");
                    eprintln!(
                        "PASS GPU {device} real checkpoint shard `{env_var}` {rec_name} ({expected_kind:?}): {} sampled rows (0..{}, tail {}) 0-bit exact BF16!",
                        sample_rows.len(),
                        total_rows,
                        sample_rows.last().unwrap()
                    );
                }
            }
        }
        Ok(())
    }

    /// Warmed CUDA-event latency microbench for `int8row` and `packedrow (fq6)` Engram dequant
    /// kernels across decode (`m=1, 64`) and prefill (`m=512, 2752, 4096`) shapes.
    #[test]
    #[ignore = "requires CUDA native library and GPU"]
    fn fitq2_engram_gpu_dequant_latency_microbench() -> Result<()> {
        use cuteafd_loader_io::formats::fitq2::FITQ2_FQ6_UNIT_BITS;
        use cuteafd_loader_placement::EngramEncoding;

        // SAFETY: test loads the matching CUDA native library supplied via CUTEAFD_NATIVE_LIB.
        let lib = unsafe { NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
        let warmup = 50usize;
        let iters = 300usize;
        let shapes = [1usize, 64, 512, 2752, 4096];

        for device in gpu_oracle_devices() {
            lib.cuda_set_device(device)?;
            let stream = LoadStream { library: &lib, raw: lib.cuda_stream_create()? };
            let start = lib.cuda_event_create()?;
            let stop = lib.cuda_event_create()?;
            let max_m = *shapes.last().unwrap();
            let max_rows = max_m * 24;
            let d_w = DeviceAllocation::new(&lib, max_rows * 256, crate::shared::memory::TEST)?;
            let d_s = DeviceAllocation::new(&lib, max_rows * 2, crate::shared::memory::TEST)?;
            let d_mask = DeviceAllocation::new(&lib, max_m, crate::shared::memory::TEST)?;
            let d_out = DeviceAllocation::new(&lib, max_rows * 512, crate::shared::memory::TEST)?;

            let w_host: Vec<u8> = (0..max_rows * 256).map(|i| ((i * 29 + 7) & 0xff) as u8).collect();
            let s_host: Vec<u8> = [0x00u8, 0x3cu8].repeat(max_rows);
            let mask_host = vec![1u8; max_m];
            lib.copy_h2d(d_w.buffer, &w_host)?;
            lib.copy_h2d(d_s.buffer, &s_host)?;
            lib.copy_h2d(d_mask.buffer, &mask_host)?;

            for encoding in [EngramEncoding::Int8Row, EngramEncoding::PackedRowFq6] {
                let wb = encoding.weight_bytes();
                for &m in &shapes {
                    let hash_rows = (m * 24) as i32;
                    let w_buf = CuteafdDeviceBuffer { bytes: m * 24 * wb, ..d_w.buffer };
                    let s_buf = CuteafdDeviceBuffer { bytes: m * 24 * 2, ..d_s.buffer };
                    let mask_buf = CuteafdDeviceBuffer { bytes: m, ..d_mask.buffer };
                    let out_buf = CuteafdDeviceBuffer { bytes: m * 24 * 512, ..d_out.buffer };

                    let launch = || -> Result<()> {
                        unsafe {
                            match encoding {
                                EngramEncoding::Int8Row => lib.cuda_engram_int8row_dequant_bf16_async(
                                    w_buf, s_buf, Some(mask_buf), out_buf, hash_rows, stream.raw,
                                ),
                                EngramEncoding::PackedRowFq6 => lib.cuda_engram_fq6_dequant_bf16_async(
                                    w_buf, s_buf, f32::from_bits(FITQ2_FQ6_UNIT_BITS),
                                    Some(mask_buf), out_buf, hash_rows, stream.raw,
                                ),
                                _ => unreachable!(),
                            }
                        }
                    };
                    for _ in 0..warmup {
                        launch()?;
                    }
                    unsafe { lib.cuda_stream_synchronize(stream.raw)?; }

                    let mut samples_us = Vec::with_capacity(iters);
                    for _ in 0..iters {
                        unsafe {
                            lib.cuda_event_record(start, stream.raw)?;
                            launch()?;
                            lib.cuda_event_record(stop, stream.raw)?;
                            lib.cuda_event_synchronize(stop)?;
                            let ms = lib.cuda_event_elapsed_ms(start, stop)?;
                            samples_us.push(f64::from(ms) * 1e3);
                        }
                    }
                    samples_us.sort_by(f64::total_cmp);
                    let min_us = samples_us[0];
                    let med_us = samples_us[samples_us.len() / 2];
                    let p95_us = samples_us[(samples_us.len() * 95) / 100];
                    let io_bytes = (m * 24 * (wb + 2 + 512) + m) as f64;
                    let bw_gbs = io_bytes / (med_us * 1e3);
                    eprintln!(
                        "BENCH GPU {device} {encoding:?} m={m:4} (hash_rows={hash_rows:5}): median={med_us:7.2} us  min={min_us:7.2} us  p95={p95_us:7.2} us  eff_bw={bw_gbs:7.1} GB/s"
                    );
                }
            }
            unsafe {
                lib.cuda_event_destroy(start)?;
                lib.cuda_event_destroy(stop)?;
            }
        }
        Ok(())
    }
}
