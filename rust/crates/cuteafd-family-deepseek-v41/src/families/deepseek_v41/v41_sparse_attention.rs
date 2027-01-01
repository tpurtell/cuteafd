//! Captured sparse attention bound to live window/source/selection proposals.
use crate::families::deepseek_v41::v41_core_matrix::Step;
use crate::families::deepseek_v41::v41_attention_binding::QueryBinding;
use crate::families::deepseek_v41::v41_attention_query::AttentionQueryOutput;
use crate::families::deepseek_v41::v41_compressor::IndexProposal;
use crate::families::deepseek_v41::v41_index_selection::IndexSelectionOutput;
use crate::shared::memory::Tag;
use crate::shared::memory::{DeviceAllocation, LayerStaging, LoadStream};
#[cfg(test)]
use crate::shared::memory::HostAllocation;
use crate::families::deepseek_v41::v41_window::WindowProposal;
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{
    CuteafdDeviceBuffer, NativeLibrary, V41SparseAttention, V41SparseBatch, V41SparseSource, V41SparseWindow, V41Kv, V41PeerCopy,
};
use std::{ffi::c_void, marker::PhantomData};
use crate::shared::decode_graph::{CaptureTicket, GraphBank, GraphOwner};
pub mod dual;

pub struct AttentionRequest<'a> {
    pub window: &'a WindowProposal<'a>,
    pub source: Option<&'a IndexProposal<'a>>,
    pub positions: &'a [u64],
}
pub struct SparseAttentionOutput<'a> {
    query: Option<QueryBinding>,
    tokens: Option<&'a [u64]>,
    pub values: CuteafdDeviceBuffer,
    pub layer: usize,
    pub rows: usize,
    _inputs: PhantomData<&'a ()>,
}
impl SparseAttentionOutput<'_> {
    pub fn binding(&self) -> Result<QueryBinding> {
        self.tokens()?;
        self.query.context("attention query missing")
    }

    pub fn tokens(&self) -> Result<&[u64]> {
        let query = self.query.context("attention has no query origin")?;
        ensure!(query.layer() == self.layer, "attention query layer differs");
        self.tokens.context("attention tokens missing")
    }
}
/// Internal view: producer is queued on the supplied stream, not host-ready.
pub struct QueuedSparseAttention {
    pub values: CuteafdDeviceBuffer,
    pub layer: usize,
    pub rows: usize,
}

/// The containing lane retains captured consumer storage and immutable weights
/// until sparse graphs are destroyed. No callback may suspend during capture.
pub trait AttentionGraphTail {
    fn identity(&self) -> Vec<usize>;
    // Projection enqueues are host-stateless. Checkpoint the block and both mHC
    // boundaries, the only host state a tail record can mutate, even partially.
    fn checkpoint(&self) -> Option<super::v41_block::FfnGraphState>;
    fn rollback(&mut self, checkpoint: Option<super::v41_block::FfnGraphState>);
    unsafe fn prepare(&mut self, stream: *mut c_void) -> Result<()>;
    unsafe fn enqueue(&mut self, attention: &QueuedSparseAttention, stream: *mut c_void) -> Result<()>;
    fn supports_grouped_prefill(&self) -> bool { false }
    /// Queue both attention (including its BF16 destination) and the projection.
    /// False leaves the entire ordinary chain pending. Never read attention.values
    /// before the fused producer has written it on this stream.
    unsafe fn try_grouped_prefill(&mut self, _attention: &QueuedSparseAttention,
        _prefill: &cuteafd_ffi::V41GroupedPrefill<'_>, _stream: *mut c_void) -> Result<bool> { Ok(false) }
    unsafe fn restore_warmup(&mut self) -> Result<()>;
    unsafe fn replay_state(&mut self) -> Result<()>;
}
pub type SparseAttentionWave<'a> = LocalSparseAttentionWave<'a,64>;
pub type CompactSparseAttentionWave<'a> = LocalSparseAttentionWave<'a,32>;
/// Query/output are guarded unit scratch: fork readers on either GPU consume
/// them inside the attention hook. Other device buffers are plain unit scratch
/// on this storage's one stream. Pinned LayerStaging, graphs and cold plans are
/// per slot. release_scratch must follow the hook's final reader join.
#[cfg(test)]
thread_local! { static SKIP_STORAGE_ACQUIRE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }
pub struct SparseAttentionStorage<'a, const HEADS: usize> {
    stream: LoadStream<'a>,
    kernel: V41SparseAttention<'a>,
    query: DeviceAllocation<'a>,
    output: DeviceAllocation<'a>,
    split_scratch: DeviceAllocation<'a>,
    descriptors: DeviceAllocation<'a>,
    replay_begins: DeviceAllocation<'a>,
    metadata: DeviceAllocation<'a>,
    guard: crate::shared::memory::row_window::ScratchGuard<'a>,
    unit: usize,
    batch_rows: usize,
}
impl<'a, const HEADS: usize> SparseAttentionStorage<'a, HEADS> {
    fn allocation_sizes(unit: usize) -> Result<[usize; 6]> {
        ensure!((1..=4096).contains(&unit) && matches!(HEADS, 32 | 64), "invalid sparse storage unit/heads");
        let batch = unit.min(super::graph_policy::max_decode_rows() as usize);
        Ok([unit * HEADS * 1024, unit * HEADS * 1024,
            V41SparseAttention::split_scratch_bytes(batch, 10)? / 64 * HEADS,
            V41SparseAttention::batch_descriptor_bytes(batch)?, unit * 8, unit * 80])
    }
    pub fn storage_bytes(unit: usize) -> Result<usize> {
        Ok(Self::allocation_sizes(unit)?.into_iter().sum())
    }
    pub fn new(library: &'a NativeLibrary, unit: usize, readers: &[i32]) -> Result<std::rc::Rc<Self>> {
        let [query, output, split, descriptors, replay, metadata] = Self::allocation_sizes(unit)?;
        let batch_rows = unit.min(super::graph_policy::max_decode_rows() as usize);
        Ok(std::rc::Rc::new(Self {
            stream: LoadStream { library, raw: library.cuda_stream_create()? },
            kernel: if HEADS == 64 { library.v41_sparse_attention()? } else { library.v41_sparse_attention_heads32()? },
            query: DeviceAllocation::new(library, query, Tag::workspace("v41/sparse-attention"))?, output: DeviceAllocation::new(library, output, Tag::workspace("v41/sparse-attention"))?,
            split_scratch: DeviceAllocation::new(library, split, Tag::workspace("v41/sparse-attention"))?, descriptors: DeviceAllocation::new(library, descriptors, Tag::workspace("v41/sparse-attention"))?,
            replay_begins: DeviceAllocation::new(library, replay, Tag::workspace("v41/sparse-attention"))?, metadata: DeviceAllocation::new(library, metadata, Tag::workspace("v41/sparse-attention"))?,
            guard: crate::shared::memory::row_window::ScratchGuard::new(library, readers)?, unit, batch_rows,
        }))
    }
}
impl<const HEADS: usize> Drop for SparseAttentionStorage<'_, HEADS> {
    fn drop(&mut self) {
        // SAFETY: the shared stream is owned here and drains before its buffers.
        crate::shared::decode_graph::fatal_drain(unsafe {
            self.stream.library.cuda_stream_synchronize(self.stream.raw)
        }, "sparse attention storage");
    }
}
pub struct LocalSparseAttentionWave<'a,const HEADS:usize> {
    storage: std::rc::Rc<SparseAttentionStorage<'a, HEADS>>,
    window: crate::shared::memory::row_window::RowWindow,
    /// Per-layer pinned staging (see `LayerStaging`): metadata, descriptors
    /// and replay begins differ by layer and may still be queued.
    descriptor_staging: LayerStaging<'a>,
    staging: LayerStaging<'a>,
    replay_staging: LayerStaging<'a>,
    capacity: usize,
    batch_rows: usize,
    attention_plan: Option<cuteafd_core::coordinator_programs::AttentionReductionPlan>,
    step: Step,
    // Batched keys retain row count and stable wave/selection/sink storage;
    // current descriptors are validated and uploaded before EVERY replay.
    // For other paths, complete external-pointer and launch-geometry fingerprints are checked
    // against live proposals before every replay. Inactive graphs never launch.
    graphs: GraphBank<(usize, Vec<usize>), GraphOwner<'a, ()>>,
    warmed_kernels: u16,
    cold: Option<ColdSparse>,
}
struct RequestLaunch {
    window: V41SparseWindow,
    source: Option<V41SparseSource>,
    rows: usize,
    width: usize,
}
// Owned launch description; the containing lane guard retains all referenced
// query/cache/selection allocations until warmup, replay and consumers finish.
struct ColdSparse {
    layer: usize,
    rows: usize,
    sink: CuteafdDeviceBuffer,
    launches: Vec<RequestLaunch>,
    selected: Option<CuteafdDeviceBuffer>,
    batch: Option<V41SparseBatch>,
    fingerprint: Vec<usize>,
    needed: u16,
    tail_identity: Option<Vec<usize>>,
    ticket: CaptureTicket,
}
fn validate_plan_installation(installed: bool, graph_count: usize, pending: bool,
    batch_rows: usize, capacity_rows: usize) -> Result<()> {
    ensure!(!installed && graph_count == 0 && !pending,
        "attention reduction plan is immutable after load");
    ensure!(batch_rows >= capacity_rows, "attention scratch must cover full execution capacity");
    Ok(())
}

// Bits 0..7 cover split, one-, two- and four-group launches for each cache
// format. Descriptor batches use 8..9. Wide 64-head FP4 prefill launches
// select the register-Q kernel (bit 10).
fn sparse_warmup_bit<const HEADS: usize>(rows: usize, source: bool, batched: bool) -> u16 {
    if batched {
        return 1 << (8 + usize::from(source));
    }
    if HEADS == 64 && source && rows > cuteafd_core::V41_VOCAB_ROWS {
        return 1 << 10;
    }
    let recipe = match rows {
        0..=16 => 0,
        17..=127 => 1,
        128..=255 => 2,
        _ => 3,
    };
    1 << (recipe + 4 * usize::from(source))
}

// Only decode lanes own compact half and tail graphs. A prefill slot can
// run without a row window, even at a width that is also a decode key.
fn sparse_graph_allowed(step: Step, heads: usize, windowed: bool) -> bool {
    !windowed && (heads != 32 || step == Step::Decode)
}

#[test]
fn compact_prefill_stays_eager_without_a_row_window() {
    assert!(!sparse_graph_allowed(Step::Prefill, 32, false));
    assert!(sparse_graph_allowed(Step::Decode, 32, false));
    assert!(sparse_graph_allowed(Step::Prefill, 64, false));
    assert!(sparse_graph_allowed(Step::Decode, 64, false));
    for heads in [32, 64] {
        for step in [Step::Prefill, Step::Decode] {
            assert!(!sparse_graph_allowed(step, heads, true));
        }
    }
}

// Only the selected FP4-source layers of the encoder have a qualifying
// producer. Keep replay, decode, packed units and compact TP2 on their own paths.
fn grouped_prefill_shape(step: Step, heads: usize, layer: usize, rows: usize,
    requests: usize, batch: bool, selected: bool) -> bool {
    step == Step::Prefill && heads == 64 && (2..20).contains(&layer)
        && rows > cuteafd_core::V41_VOCAB_ROWS
        && rows <= cuteafd_core::coordinator_programs::V41_PREFILL_MAX_ROWS as usize
        && requests == 1 && !batch && selected
}

#[test]
fn grouped_prefill_excludes_decode_and_packed_prefill() {
    let cap = cuteafd_core::V41_VOCAB_ROWS;
    for rows in [1, cuteafd_core::V41_VERIFY_ROWS, cap, cap + 1, 2752, 2688, 4096, 4097] {
        for layer in [0, 1, 2, 19, 20, 39] {
            let eligible = (2..20).contains(&layer) && rows > cap && rows <= 4096;
            assert_eq!(grouped_prefill_shape(Step::Prefill, 64, layer, rows, 1, false, true), eligible);
            assert!(!grouped_prefill_shape(Step::Decode, 64, layer, rows, 1, false, true));
            assert!(!grouped_prefill_shape(Step::Prefill, 32, layer, rows, 1, false, true));
            assert!(!grouped_prefill_shape(Step::Prefill, 64, layer, rows, 2, false, true));
            assert!(!grouped_prefill_shape(Step::Prefill, 64, layer, rows, 1, true, true));
            assert!(!grouped_prefill_shape(Step::Prefill, 64, layer, rows, 1, false, false));
        }
    }
}

/// Exact-pointer (non-descriptor) keys at decode-band rows come only from short
/// prefill and replay passes: they embed one request's cache and proposal
/// addresses and never repeat. Capturing them filled the per-layer bank and
/// evicted warmed descriptor keys, so every new request recaptured decode
/// graphs (#500). They execute eagerly; the bank stays decode-only below the
/// full-chunk and decoder-replay shapes, which graph_policy still captures.
fn exact_small_shape(batched: bool, rows: usize, batch_rows: usize) -> bool {
    !batched && rows <= batch_rows
}
fn slice(mut b: CuteafdDeviceBuffer, offset: usize, bytes: usize) -> CuteafdDeviceBuffer {
    debug_assert!(offset + bytes <= b.bytes);
    b.ptr = unsafe { b.ptr.cast::<u8>().add(offset).cast() };
    b.bytes = bytes;
    b
}
impl<'a,const HEADS:usize> LocalSparseAttentionWave<'a,HEADS> {
    pub fn device_bytes(capacity: usize) -> Result<usize> {
        SparseAttentionStorage::<'_, HEADS>::storage_bytes(capacity)
    }
    pub fn new(library: &'a NativeLibrary, capacity: usize, budget: usize) -> Result<Self> {
        ensure!(Self::device_bytes(capacity)? <= budget, "sparse attention exceeds budget");
        Self::on_storage(SparseAttentionStorage::new(library, capacity, &[library.cuda_get_device()?])?)
    }
    pub fn on_storage(storage: std::rc::Rc<SparseAttentionStorage<'a, HEADS>>) -> Result<Self> {
        let library = storage.stream.library;
        let capacity = storage.unit;
        let batch = storage.batch_rows;
        Ok(Self {
            descriptor_staging: LayerStaging::new(library, V41SparseAttention::batch_descriptor_bytes(batch)?, 40, "v41/sparse-descriptors")?,
            staging: LayerStaging::new(library, capacity * 80, 40, "v41/sparse-attention")?,
            replay_staging: LayerStaging::new(library, capacity * 8, 40, "v41/sparse-replay")?,
            storage, window: crate::shared::memory::row_window::RowWindow::NONE,
            capacity, batch_rows: batch, attention_plan: None, step: Step::Prefill,
            graphs: GraphBank::new(), warmed_kernels: 0, cold: None,
        })
    }
    pub fn select_window(&mut self, window: crate::shared::memory::row_window::RowWindow) -> Result<()> {
        crate::shared::memory::row_window::require_rest(self.cold.is_some(), "sparse attention", "cold preparation is pending")?;
        if let Some(range) = window.range() {
            ensure!(range.start < range.end && range.len() <= self.capacity, "sparse window exceeds unit");
        }
        self.window = window; Ok(())
    }
    pub fn release_scratch(&self) -> Result<()> { self.storage.guard.release() }
    fn acquire_scratch(&self) -> Result<()> {
        #[cfg(test)]
        if SKIP_STORAGE_ACQUIRE.with(|skip| skip.get()) { return Ok(()); }
        // SAFETY: writer is this storage's live stream on the current device.
        unsafe { self.storage.guard.acquire(self.storage.stream.raw) }
    }
    pub fn install_attention_plan(&mut self,
        plan: cuteafd_core::coordinator_programs::AttentionReductionPlan) -> Result<()> {
        validate_plan_installation(self.attention_plan.is_some(), self.graphs.len(), self.cold.is_some(),
            self.batch_rows, plan.capacity_rows())?;
        self.storage.kernel.validate_plan(plan, &[self.storage.query.buffer, self.storage.output.buffer, self.storage.split_scratch.buffer,
            self.storage.descriptors.buffer, self.storage.replay_begins.buffer, self.storage.metadata.buffer])?;
        self.attention_plan = Some(plan);
        Ok(())
    }
    pub fn set_step(&mut self, step: Step) { self.step = step; }
    /// Reserve wider decode batching before any execution and before KV sizing.
    /// Serving allocates the full verifier extent regardless of neural width.
    pub fn reserve_decode_rows(&mut self, rows: usize) -> Result<()> {
        ensure!(rows > 0 && rows <= self.capacity && rows <= cuteafd_core::V41_VOCAB_ROWS,
            "invalid sparse decode reservation");
        ensure!(self.cold.is_none() && self.graphs.len() == 0,
            "sparse decode reservation requires an unused wave");
        if rows <= self.batch_rows { return Ok(()); }
        ensure!(self.attention_plan.is_none(), "attention workspace is immutable after plan admission");
        let library = self.storage.stream.library;
        let scratch = DeviceAllocation::new(library, V41SparseAttention::split_scratch_bytes(rows, 10)?/64*HEADS, Tag::workspace("v41/sparse-attention"))?;
        let bytes = V41SparseAttention::batch_descriptor_bytes(rows)?;
        let descriptors = DeviceAllocation::new(library, bytes, Tag::workspace("v41/sparse-attention"))?;
        let staging = LayerStaging::new(library, bytes, 40, "v41/sparse-decode-rows")?;
        let additional_device_bytes = scratch.buffer.bytes + descriptors.buffer.bytes
            - self.storage.split_scratch.buffer.bytes - self.storage.descriptors.buffer.bytes;
        let storage = std::rc::Rc::get_mut(&mut self.storage).context("cannot resize shared sparse storage")?;
        storage.split_scratch = scratch;
        storage.descriptors = descriptors;
        self.descriptor_staging = staging;
        self.batch_rows = rows;
        tracing::info!(device=self.storage.query.buffer.device_id, rows, additional_device_bytes,
            "sparse decode batch reservation before KV sizing");
        Ok(())
    }
    pub fn input(&self) -> CuteafdDeviceBuffer {
        self.storage.query.buffer
    }
    fn synchronize(&self) -> Result<()> {
        unsafe { self.storage.stream.library.cuda_stream_synchronize(self.storage.stream.raw) }
    }
    pub fn clear_graph(&mut self) -> Result<()> {
        self.drain_chain()?;
        self.graphs.cache_clear_drained();
        Ok(())
    }
    fn graph_count(&self, layer: usize) -> usize { self.graphs.count(|(l, _)| *l == layer) }
    pub fn startup_key(&self, layer: usize, rows: usize, sink: CuteafdDeviceBuffer,
        selected: Option<CuteafdDeviceBuffer>, aligned: bool, tail: Option<&dyn AttentionGraphTail>) -> Result<(usize, Vec<usize>)> {
        ensure!(layer < 40 && rows <= self.batch_rows && self.window.admits(rows),
            "sparse startup shape exceeds owned storage");
        let plan = self.attention_plan.context("sparse startup requires an admitted reduction plan")?;
        let recipe = self.storage.kernel.startup_batch_recipe(plan, rows, layer >= 2, aligned)?;
        ensure!(selected.is_some() == (layer >= 2), "sparse startup selection differs from layer");
        for (buffer, bytes) in std::iter::once((sink, HEADS * 4))
            .chain(selected.map(|buffer| (buffer, rows * 2048))) {
            ensure!(!buffer.ptr.is_null() && buffer.bytes >= bytes
                && buffer.device_id == self.storage.query.buffer.device_id,
                "sparse startup binding device or capacity differs");
        }
        let mut fingerprint = vec![usize::MAX, layer, rows, sink.ptr as usize,
            selected.map_or(0, |buffer| buffer.ptr as usize), recipe.backend_key()];
        if let Some(tail) = tail {
            fingerprint.push(usize::MAX - 1);
            fingerprint.extend(tail.identity());
        }
        Ok((layer, fingerprint))
    }

    /// # Safety
    /// Stable selection, sink, tail weights and tail buffers must outlive this
    /// bank. The tail must already have capture-only host phase prepared; it must
    /// not upload request data or publish/commit state. Restore that host phase
    /// after this call, including errors. No recorded device work executes here.
    pub unsafe fn capture_startup(&mut self, layer: usize, rows: usize,
        sink: CuteafdDeviceBuffer, selected: Option<CuteafdDeviceBuffer>, aligned: bool,
        mut tail: Option<&mut dyn AttentionGraphTail>) -> Result<()> {
        ensure!(self.step == Step::Decode && !self.window.is_windowed() && self.cold.is_none(),
            "sparse startup requires an idle full decode owner");
        self.storage.stream.require_complete()?;
        let key = self.startup_key(layer, rows, sink, selected, aligned,
            tail.as_ref().map(|tail| &**tail as &dyn AttentionGraphTail))?;
        if self.graphs.contains(&key) { return Ok(()); }
        let Some(mut ticket) = self.graphs.cache_ticket(&key, super::graph_policy::pinned_shape(self.storage.query.buffer.device_id, rows as u32), None) else {
            return Ok(());
        };
        let plan = self.attention_plan.context("sparse startup reduction plan absent")?;
        let recipe = self.storage.kernel.startup_batch_recipe(plan, rows, layer >= 2, aligned)?;
        // SAFETY: this owner is drained and the caller retains every bound plane.
        let captured = unsafe { crate::shared::decode_graph::capture(self.storage.stream.library, self.storage.stream.raw, &mut ticket, || {
            if HEADS == 32 { self.upload_replay_begins(layer, rows)?; }
            self.storage.kernel.record_startup_batch(&recipe, self.storage.query.buffer, sink,
                self.storage.metadata.buffer, selected, self.storage.output.buffer, self.storage.descriptors.buffer,
                self.storage.replay_begins.buffer, self.storage.split_scratch.buffer, self.storage.stream.raw)?;
            if let Some(tail) = tail.as_deref_mut() {
                tail.enqueue(&QueuedSparseAttention { values: slice(self.storage.output.buffer, 0, rows * HEADS * 1024),
                    layer, rows }, self.storage.stream.raw)?;
            }
            Ok(())
        }) }?;
        let Some((graph, nodes, width, spans, inspection)) = captured else { return Ok(()) };
        if let Some(error) = inspection { tracing::warn!(%error, "sparse graph topology inspection failed"); }
        if let Err(error) = self.insert_graph(key, graph, ticket, nodes, width, spans) {
            unsafe { self.storage.stream.library.cuda_graph_exec_destroy(graph)?; }
            return Err(error);
        }
        Ok(())
    }
    fn insert_graph(&mut self, key: (usize, Vec<usize>), graph: *mut c_void,
        ticket: CaptureTicket, nodes: usize, width: usize, spans: bool) -> Result<()> {
        let device = self.storage.query.buffer.device_id;
        #[cfg(test)]
        if HEADS == 32 { eprintln!("compact graph device={device} layer={} nodes={nodes}", key.0); }
        // SAFETY: the lane guard retains all captured cache/selection/tail storage.
        let owner = unsafe { GraphOwner::new(self.storage.stream.library, device, graph, ())? };
        self.graphs.census_capture_device_key("sparse_attention", device, &key, graph);
        self.graphs.cache_commit(key, owner, ticket, nodes as u64, width, spans);
        Ok(())
    }
    pub fn visit_graph_banks(&mut self,
        f: &mut dyn FnMut(i32, &'static str, bool, &mut dyn crate::shared::decode_graph::CacheAttached) -> Result<()>,
    ) -> Result<()> {
        f(self.storage.query.buffer.device_id, "sparse_attention", false, &mut self.graphs)
    }
    fn grouped_prefill_eligible(&self, queued: &QueuedSparseAttention, launches: &[RequestLaunch],
        selected: Option<CuteafdDeviceBuffer>, batch: Option<&V41SparseBatch>,
        tail: &Option<&mut dyn AttentionGraphTail>) -> bool {
        self.storage.kernel.supports_grouped_prefill()
            && grouped_prefill_shape(self.step, HEADS, queued.layer, queued.rows, launches.len(),
                batch.is_some(), selected.is_some())
            && tail.as_ref().is_some_and(|t| t.supports_grouped_prefill())
    }

    // The compact batched operation has only two kernels. Keep its existing
    // bounds copy in the same graph so it clears the native small-graph cutoff.
    // The key fixes layer and rows. Each lane owns its pinned per-layer region
    // through drain and graph destruction, and refills it before each replay.
    unsafe fn upload_replay_begins(&self, layer: usize, rows: usize) -> Result<()> {
        unsafe {
            self.storage.stream.library.copy_host_buffer_h2d_async(
                self.storage.replay_begins.buffer, self.replay_staging.region_buffer(layer),
                rows * 8, self.storage.stream.raw,
            )
        }
    }

    unsafe fn enqueue_chain(&self, sink: CuteafdDeviceBuffer, launches: &[RequestLaunch],
        selected: Option<CuteafdDeviceBuffer>, batch: Option<&V41SparseBatch>,
        queued: &QueuedSparseAttention, tail: &mut Option<&mut dyn AttentionGraphTail>) -> Result<()> {
        let stream = self.storage.stream.raw;
        if HEADS == 32 && batch.is_some() {
            // SAFETY: the same per-layer staging is used on eager and captured paths.
            unsafe { self.upload_replay_begins(queued.layer, queued.rows)?; }
        }
        if self.grouped_prefill_eligible(queued, launches, selected, batch, tail) {
            let tail = tail.as_deref_mut().context("grouped projection absent")?;
            let l = &launches[0];
            ensure!(l.width == 0 && l.rows == queued.rows, "grouped prefill launch geometry differs");
            let prefill = self.storage.kernel.grouped_prefill(self.storage.query.buffer, sink,
                self.storage.metadata.buffer, selected.context("grouped selection absent")?, &l.window,
                l.source.as_ref().context("grouped source absent")?, queued.values, queued.rows)?;
            // SAFETY: metadata, query, selection and cache owners are still held on this same stream.
            if unsafe { tail.try_grouped_prefill(queued, &prefill, stream)? } { return Ok(()); }
        }
        // No eligible or accepting fused consumer. Preserve the ordinary
        // producer and optional tail, including standalone BF16 callers.
        unsafe { self.enqueue(sink, launches, selected, batch)?; }
        if let Some(tail) = tail.as_deref_mut() { unsafe { tail.enqueue(queued, stream)?; } }
        Ok(())
    }

    unsafe fn enqueue(
        &self,
        sink: CuteafdDeviceBuffer,
        launches: &[RequestLaunch],
        selected: Option<CuteafdDeviceBuffer>,
        batch: Option<&V41SparseBatch>,
    ) -> Result<()> {
        if let Some(batch) = batch {
            return unsafe { self.storage.kernel.launch_batch(batch, self.storage.query.buffer, sink,
                self.storage.metadata.buffer, selected, self.storage.output.buffer, self.storage.descriptors.buffer,
                self.storage.replay_begins.buffer, self.storage.split_scratch.buffer, self.storage.stream.raw) };
        }
        let mut offset = 0;
        for l in launches {
            unsafe {
                self.storage.kernel.launch(
                    slice(self.storage.query.buffer, offset * (HEADS*1024), l.rows * (HEADS*1024)),
                    sink,
                    slice(self.storage.metadata.buffer, offset * 80, l.rows * 80),
                    selected.map(|b| slice(b, offset * 2048, l.rows * 2048)),
                    &l.window,
                    l.source.as_ref(),
                    slice(self.storage.output.buffer, offset * (HEADS*1024), l.rows * (HEADS*1024)),
                    l.rows,
                    l.width,
                    // All request launches share this arena on one stream;
                    // each merge finishes before the next partial write.
                    (l.rows <= 16).then_some((
                        self.storage.split_scratch.buffer,
                        if l.source.is_some() { 10 } else { 2 },
                    )),
                    self.storage.stream.raw,
                )?;
            }
            offset += l.rows;
        }
        Ok(())
    }
    /// # Safety
    /// No external writes race query, cache/selection views or this wave. Sink
    /// is the matching layer's finite checkpoint sink on this device.
    pub unsafe fn execute_query<'s>(
        &'s mut self,
        query: &'s AttentionQueryOutput<'s>,
        sink: CuteafdDeviceBuffer,
        requests: &'s [AttentionRequest<'s>],
        selection: Option<&'s IndexSelectionOutput<'s>>,
    ) -> Result<SparseAttentionOutput<'s>> {
        let binding = query.binding()?;
        let tokens = query.tokens()?;
        ensure!(
            query.rows == tokens.len()
                && query.rows <= self.capacity && self.window.admits(query.rows)
                && query.rotated.bytes == query.rows*(HEADS*1024)
            && query.rotated.device_id == self.storage.query.buffer.device_id
                && requests
                    .iter()
                    .flat_map(|r| r.positions.iter().copied())
                    .eq(tokens.iter().copied()),
            "attention query token order or device differs"
        );
        if let Some(s) = selection {
            s.validate_query(binding)?;
        }
        self.acquire_scratch()?;
        let copied = unsafe {
            self.storage.stream.library.copy_d2d_async(
                self.storage.query.buffer, query.rotated, query.rotated.bytes, self.storage.stream.raw,
            )
        };
        if let Err(error) = copied {
            self.synchronize()?;
            return Err(error);
        }
        let mut out = unsafe { self.execute(query.layer, sink, requests, selection)? };
        out.query = Some(binding);
        out.tokens = Some(tokens);
        Ok(out)
    }
    /// # Safety
    /// Input contains finite, rotated BF16 attention queries in request/token
    /// order, with producer writes drained. Sink is this layer's finite FP32
    /// checkpoint tensor on the initialized device. No external writes race
    /// inputs or cache owners. Output retains proposal/selection borrows until
    /// its consumers finish, preventing accepted commits or producer reuse.
    pub unsafe fn execute<'s>(
        &'s mut self,
        layer: usize,
        sink: CuteafdDeviceBuffer,
        requests: &'s [AttentionRequest<'s>],
        selection: Option<&'s IndexSelectionOutput<'s>>,
    ) -> Result<SparseAttentionOutput<'s>> {
        let library = self.storage.stream.library;
        let stream = self.storage.stream.raw;
        let result = unsafe { self.execute_staged(layer, sink, requests, selection) };
        let drained = unsafe { library.cuda_stream_synchronize(stream) };
        let queued = result.and_then(|v| drained.map(|()| v))?;
        Ok(SparseAttentionOutput { query: None, tokens: None, values: queued.values,
            layer: queued.layer, rows: queued.rows, _inputs: PhantomData })
    }
    /// # Safety
    /// Same completed query/cache inputs as execute_query. The continuation may
    /// enqueue consumers only on the supplied stream, retaining every allocation
    /// until this method returns. Returned values must not publish GPU results
    /// until the successful drain performed here. No asynchronous suspension.
    pub unsafe fn execute_query_then<T>(
        &mut self, query: &AttentionQueryOutput<'_>, sink: CuteafdDeviceBuffer,
        requests: &[AttentionRequest<'_>], selection: Option<&IndexSelectionOutput<'_>>,
        consume: impl FnOnce(QueuedSparseAttention, *mut c_void) -> Result<T>,
    ) -> Result<T> {
        unsafe { self.query_then(query, sink, requests, selection, consume) }
    }
    /// Complete the queued attention chain: ordered inside a stage chain,
    /// otherwise awaited on the host.
    pub async fn wait_chain(&self) -> Result<()> {
        unsafe { crate::shared::memory::chain::finish_cooperative(&self.storage.stream).await }
    }
    pub fn drain_chain(&mut self) -> Result<()> {
        let drained = self.synchronize(); self.cold = None; drained
    }
    pub fn chain_stream(&self) -> *mut c_void { self.storage.stream.raw }
    /// # Safety
    /// Retain query/cache/selection buffers until warmup and downstream consumers
    /// complete or drain. No new submission may reuse this owner while pending.
    pub unsafe fn enqueue_query_prepared(&mut self, query: &AttentionQueryOutput<'_>,
        sink: CuteafdDeviceBuffer, requests: &[AttentionRequest<'_>],
        selection: Option<&IndexSelectionOutput<'_>>, defer_warmup: bool,
        tail: Option<&mut dyn AttentionGraphTail>) -> Result<Option<QueuedSparseAttention>> {
        ensure!(self.cold.is_none(), "cold attention preparation already pending");
        let binding = query.binding()?;
        let tokens = query.tokens()?;
        ensure!(query.rows == tokens.len() && query.rows <= self.capacity && self.window.admits(query.rows)
            && query.rotated.bytes == query.rows*(HEADS*1024)
            && query.rotated.device_id == self.storage.query.buffer.device_id
            && requests.iter().flat_map(|r| r.positions.iter().copied()).eq(tokens.iter().copied()),
            "attention query token order or device differs");
        if let Some(s) = selection { s.validate_query(binding)?; }
        let result = (|| unsafe {
            self.acquire_scratch()?;
            crate::shared::memory::chain::join(self.storage.stream.library, self.storage.stream.raw)?;
            self.storage.stream.library.copy_d2d_async(self.storage.query.buffer, query.rotated, query.rotated.bytes, self.storage.stream.raw)?;
            self.execute_staged_inner(query.layer, sink, requests, selection, defer_warmup, tail)
        })();
        if result.is_err() { self.drain_chain()?; }
        result
    }
    /// # Safety
    /// The caller retains the external inputs represented by the owned cold plan.
    /// Returned attention is queued, ready for consumers on chain_stream().
    pub async unsafe fn finish_prepare(&mut self, mut tail: Option<&mut dyn AttentionGraphTail>) -> Result<QueuedSparseAttention> {
        let mut plan = self.cold.take().context("cold attention preparation absent")?;
        #[cfg(test)]
        eprintln!("queued sparse warmup layer={} rows={} batched={}", plan.layer, plan.rows, plan.batch.is_some());
        self.storage.stream.wait().await?;
        ensure!(plan.tail_identity == tail.as_ref().map(|t| t.identity()), "cold attention tail identity changed");
        if let Some(tail) = tail.as_deref_mut() { unsafe { tail.restore_warmup()?; } }
        self.warmed_kernels |= plan.needed;
        let graph = match unsafe { self.capture_plan(&mut plan, &mut tail) } {
            Ok(graph) => graph,
            Err(error) if cuteafd_ffi::is_small_graph(&error) => {
                // SAFETY: the cold plan and tail retain the exact recorded backing.
                unsafe {
                    self.enqueue_chain(plan.sink, &plan.launches, plan.selected, plan.batch.as_ref(), &QueuedSparseAttention {
                        values: slice(self.storage.output.buffer, 0, plan.rows * (HEADS*1024)),
                        layer: plan.layer, rows: plan.rows }, &mut tail)?;
                }
                return Ok(QueuedSparseAttention { values: slice(self.storage.output.buffer, 0, plan.rows * (HEADS*1024)),
                    layer: plan.layer, rows: plan.rows });
            }
            Err(error) => return Err(error),
        };
        self.insert_graph((plan.layer, plan.fingerprint), graph.0, plan.ticket, graph.1, graph.2, graph.3)?;
        let graph = graph.0;
        let launched = unsafe { crate::shared::decode_graph::launch(&self.storage.stream.library, graph, self.storage.stream.raw, self.graphs.launch_tally()) };
        if let Err(error) = launched { self.synchronize()?; return Err(error); }
        Ok(QueuedSparseAttention { values: slice(self.storage.output.buffer, 0, plan.rows * (HEADS*1024)),
            layer: plan.layer, rows: plan.rows })
    }
    unsafe fn capture_plan(&self, plan: &mut ColdSparse, tail: &mut Option<&mut dyn AttentionGraphTail>) -> Result<(*mut c_void, usize, usize, bool)> {
        let checkpoint = tail.as_ref().and_then(|tail| tail.checkpoint());
        crate::shared::decode_graph::capture_transaction(tail, checkpoint,
            // SAFETY: forwarded cold-plan and tail storage contract.
            |tail| unsafe { self.record_plan(plan, tail) },
            |tail, checkpoint| { if let Some(tail) = tail { tail.rollback(checkpoint); } })
    }
    unsafe fn record_plan(&self, plan: &mut ColdSparse, tail: &mut Option<&mut dyn AttentionGraphTail>) -> Result<(*mut c_void, usize, usize, bool)> {
        let ColdSparse { sink, launches, selected, batch, layer, rows, ticket, .. } = plan;
        let captured = unsafe { crate::shared::decode_graph::capture(self.storage.stream.library, self.storage.stream.raw, ticket, || {
            self.enqueue_chain(*sink, launches, *selected, batch.as_ref(), &QueuedSparseAttention {
                values: slice(self.storage.output.buffer, 0, *rows * (HEADS*1024)), layer: *layer, rows: *rows }, tail)?;
            Ok(())
        }) }?;
        // The transaction around this recording rolls the tail back only on an error.
        let (graph, nodes, width, spans, inspection) = captured.ok_or(cuteafd_ffi::GraphCacheEager)?;
        if let Some(error) = inspection { tracing::warn!(%error, "sparse graph topology inspection failed"); }
        Ok((graph, nodes, width, spans))
    }
    /// # Safety
    /// Retain all query/cache/selection and tail owners through this direct drain.
    pub unsafe fn execute_query_graph(&mut self, query: &AttentionQueryOutput<'_>,
        sink: CuteafdDeviceBuffer, requests: &[AttentionRequest<'_>], selection: Option<&IndexSelectionOutput<'_>>,
        tail: &mut dyn AttentionGraphTail) -> Result<()> {
        struct Drain<'a>(&'a NativeLibrary, *mut c_void, bool);
        impl Drop for Drain<'_> {
            fn drop(&mut self) { if !self.2 {
                if let Err(error) = unsafe { self.0.cuda_stream_synchronize(self.1) } {
                    crate::shared::decode_graph::fatal_drain(Err(error), "direct attention unwind");
                }
            } }
        }
        let mut drain = Drain(self.storage.stream.library, self.storage.stream.raw, false);
        let queued = unsafe { self.enqueue_query_prepared(query, sink, requests, selection, false, Some(tail)) };
        let drained = if queued.is_err() { self.synchronize() }
            else { unsafe { crate::shared::memory::chain::finish(self.storage.stream.library, self.storage.stream.raw) } };
        drain.2 = true;
        queued.and_then(|value| value.context("direct graph unexpectedly deferred")).and(drained)
    }
    unsafe fn query_then<T>(&mut self, query: &AttentionQueryOutput<'_>, sink: CuteafdDeviceBuffer,
        requests: &[AttentionRequest<'_>], selection: Option<&IndexSelectionOutput<'_>>,
        consume: impl FnOnce(QueuedSparseAttention, *mut c_void) -> Result<T>) -> Result<T> {
        let binding = query.binding()?;
        let tokens = query.tokens()?;
        ensure!(query.rows == tokens.len() && query.rows <= self.capacity && self.window.admits(query.rows)
            && query.rotated.bytes == query.rows*(HEADS*1024)
            && query.rotated.device_id == self.storage.query.buffer.device_id
            && requests.iter().flat_map(|r| r.positions.iter().copied()).eq(tokens.iter().copied()),
            "attention query token order or device differs");
        if let Some(s) = selection { s.validate_query(binding)?; }
        let library = self.storage.stream.library;
        let stream = self.storage.stream.raw;
        // Also drain on unwinding before the caller can release consumer owners.
        struct Drain<'a>(&'a NativeLibrary, *mut c_void, bool);
        impl Drop for Drain<'_> {
            fn drop(&mut self) { if !self.2 {
                if let Err(error) = unsafe { self.0.cuda_stream_synchronize(self.1) } {
                    crate::shared::decode_graph::fatal_drain(Err(error), "attention continuation unwind");
                }
            }}
        }
        let mut drain = Drain(library, stream, false);
        let result = (|| unsafe {
            self.acquire_scratch()?;
            library.copy_d2d_async(self.storage.query.buffer, query.rotated, query.rotated.bytes, stream)?;
            let queued = self.execute_staged(query.layer, sink, requests, selection)?;
            consume(queued, stream)
        })();
        let drained = unsafe { library.cuda_stream_synchronize(stream) };
        drain.2 = true;
        result.and_then(|v| drained.map(|()| v))
    }
    unsafe fn execute_staged<'s>(
        &'s mut self,
        layer: usize,
        sink: CuteafdDeviceBuffer,
        requests: &'s [AttentionRequest<'s>],
        selection: Option<&'s IndexSelectionOutput<'s>>,
    ) -> Result<QueuedSparseAttention> {
        unsafe { self.execute_staged_inner(layer, sink, requests, selection, false, None)? }
            .context("direct attention unexpectedly deferred")
    }
    unsafe fn execute_staged_inner(&mut self, layer: usize, sink: CuteafdDeviceBuffer,
        requests: &[AttentionRequest<'_>], selection: Option<&IndexSelectionOutput<'_>>,
        defer_warmup: bool, mut tail: Option<&mut dyn AttentionGraphTail>) -> Result<Option<QueuedSparseAttention>> {
        self.acquire_scratch()?;
        ensure!(self.cold.is_none(), "attention warmup is pending");
        ensure!(
            layer < 40 && !requests.is_empty() && requests.len() <= cuteafd_core::V41_MAX_REQUESTS,
            "invalid attention layer or request count"
        );
        let rows: usize = requests.iter().map(|r| r.positions.len()).sum();
        ensure!(
            rows > 0 && rows <= self.capacity && self.window.admits(rows),
            "attention rows exceed capacity or differ from slot window"
        );
        ensure!(
            sink.bytes >= HEADS*4
                && !sink.ptr.is_null()
                && sink.device_id == self.storage.query.buffer.device_id,
            "attention sink differs"
        );
        ensure!(
            selection.is_some() == (layer >= 2),
            "attention selection presence differs"
        );
        let source_layer = if layer >= 20 {
            20
        } else if layer >= 14 {
            14
        } else if layer >= 8 {
            8
        } else {
            2
        };
        let mut bindings = Vec::with_capacity(rows);
        let mut launches = Vec::with_capacity(requests.len());
        let mut metadata = Vec::with_capacity(rows * 10);
        let mut fingerprint = vec![layer, rows, sink.ptr as usize];
        for (i, r) in requests.iter().enumerate() {
            let w = r.window;
            ensure!(
                w.layer == layer && w.binding.same_pool(requests[0].window.binding),
                "attention window layer or owner differs"
            );
            ensure!(
                !r.positions.is_empty() && r.positions.windows(2).all(|p| p[0] < p[1]),
                "empty or unordered attention request"
            );
            ensure!(
                requests[..i].iter().all(|p| p.window.request != w.request),
                "duplicate attention request"
            );
            ensure!(
                r.source.is_some() == (layer >= 2),
                "attention source presence differs"
            );
            // Device metadata supplies each query's causal width on replay,
            // independent of the selected draft suffix and its row count.
            let width = 0;
            for &position in r.positions {
                let wm = w.metadata(position)?;
                metadata.extend(wm);
                if let Some(s) = r.source {
                    ensure!(
                        s.request_id() == w.request
                            && s.source_layer == source_layer
                            && s.first_token() == wm[0],
                        "attention source request, layer or committed position differs"
                    );
                    ensure!(
                        s.binding()
                            .same_pool(requests[0].source.context("source absent")?.binding()),
                        "attention source owner differs"
                    );
                    metadata.extend(s.metadata(position)?);
                    bindings.push((s.binding(), position));
                } else {
                    metadata.extend([0; 6]);
                }
            }
            let window = V41SparseWindow {
                values: w.cache.values,
                scales: w.cache.scales,
                proposals: w.values,
                proposal_scales: w.scales,
                end: w.cache.device_end,
                proposal_capacity: w.capacity,
                replay_begins: (HEADS==32 || w.cache.begin != 0).then(|| slice(self.storage.replay_begins.buffer,
                    (metadata.len() / 10 - r.positions.len()) * 8, r.positions.len() * 8)),
            };
            let source = r.source.map(|s| V41SparseSource {
                values: s.kv_cache.values,
                scales: s.kv_cache.scales,
                proposals: s.kv_values,
                proposal_scales: s.kv_scales,
                pages: s.kv_cache.device_pages,
                end: s.kv_cache.device_rows,
                capacity: s.kv_cache.values.bytes / V41Kv::COMPRESSED_VALUE_BYTES,
                proposal_capacity: s.capacity,
                page_stride: s.kv_cache.device_pages.bytes / 4,
            });
            fingerprint.extend([r.positions.len(), width, window.proposal_capacity]);
            let mut buffers = vec![
                window.values,
                window.scales,
                window.proposals,
                window.proposal_scales,
                window.end,
            ];
            fingerprint.push(usize::from(window.replay_begins.is_some()));
            if let Some(bounds) = window.replay_begins { buffers.push(bounds); }
            if let Some(s) = &source {
                fingerprint.extend([s.capacity, s.proposal_capacity, s.page_stride]);
                buffers.extend([
                    s.values,
                    s.scales,
                    s.proposals,
                    s.proposal_scales,
                    s.pages,
                    s.end,
                ]);
            }
            for b in buffers {
                ensure!(
                    b.device_id == self.storage.query.buffer.device_id && !b.ptr.is_null(),
                    "attention proposal device differs"
                );
                fingerprint.extend([b.ptr as usize, b.bytes]);
            }
            launches.push(RequestLaunch {
                window,
                source,
                rows: r.positions.len(),
                width,
            });
        }
        let selected = if let Some(s) = selection {
            s.validate_attention(layer, &bindings)?;
            ensure!(
                s.selected.device_id == self.storage.query.buffer.device_id
                    && s.selected.bytes == rows * 2048,
                "attention selection device or size differs"
            );
            fingerprint.push(s.selected.ptr as usize);
            Some(s.selected)
        } else {
            None
        };
        let fixed_plan = (self.step == Step::Decode).then_some(self.attention_plan).flatten();
        ensure!(fixed_plan.is_none() || rows <= self.batch_rows,
            "decode rows exceed admitted attention execution capacity");
        // Decode always uses descriptors, including C1; prefill remains explicit legacy dispatch.
        let batch = if fixed_plan.is_some() || (self.storage.kernel.supports_batch() && launches.len() > 1
            && rows <= self.batch_rows && launches.iter().all(|launch| launch.rows <= 16)) {
            let bindings: Vec<_> = launches.iter()
                .map(|launch| (&launch.window, launch.source.as_ref(), launch.rows)).collect();
            let batch = if let Some(plan) = fixed_plan {
                self.storage.kernel.prepare_batch_planned(self.storage.query.buffer, sink, self.storage.metadata.buffer,
                    selected, &bindings, self.storage.output.buffer, self.storage.descriptors.buffer,
                    self.storage.replay_begins.buffer, self.storage.split_scratch.buffer, plan)?
            } else { self.storage.kernel.prepare_batch(self.storage.query.buffer, sink, self.storage.metadata.buffer,
                selected, &bindings, self.storage.output.buffer, self.storage.descriptors.buffer,
                self.storage.replay_begins.buffer, self.storage.split_scratch.buffer)? };
            let (host, bytes) = self.descriptor_staging.region(layer);
            bytes[..batch.bytes().len()].copy_from_slice(batch.bytes());
            unsafe { self.storage.stream.library.copy_host_buffer_h2d_async(self.storage.descriptors.buffer,
                host, batch.bytes().len(), self.storage.stream.raw)?; }
            // The kernel reads current descriptors rather than capturing external
            // cache pointers or request row counts. Selection is lane-owned and
            // stable; still include its address to guard any future owner change.
            fingerprint = vec![usize::MAX, layer, rows, sink.ptr as usize,
                selected.map_or(0, |buffer| buffer.ptr as usize), batch.backend_key()];
            Some(batch)
        } else { None };
        let (host, bytes) = self.staging.region(layer);
        for (i, m) in metadata.into_iter().enumerate() {
            bytes[i * 8..i * 8 + 8].copy_from_slice(&m.to_ne_bytes());
        }
        unsafe {
            self.storage.stream.library.copy_host_buffer_h2d_async(
                self.storage.metadata.buffer, host, rows * 80, self.storage.stream.raw,
            )?;
        }
        if HEADS==32 || batch.is_some() || requests.iter().any(|r| r.window.cache.begin != 0) {
            let mut row = 0;
            let (_, bytes) = self.replay_staging.region(layer);
            for request in requests {
                for _ in request.positions {
                    bytes[row * 8..row * 8 + 8]
                        .copy_from_slice(&request.window.cache.begin.to_ne_bytes());
                    row += 1;
                }
            }
            if HEADS != 32 || batch.is_none() {
                // SAFETY: staging remains live and unchanged through completion.
                unsafe { self.upload_replay_begins(layer, rows)?; }
            }
        }
        let queued = QueuedSparseAttention { values: slice(self.storage.output.buffer, 0, rows * (HEADS*1024)), layer, rows };
        let tail_identity = tail.as_ref().map(|t| t.identity());
        if let Some(identity) = &tail_identity {
            fingerprint.push(usize::MAX - 1); fingerprint.extend(identity);
            unsafe { tail.as_deref_mut().unwrap().prepare(self.storage.stream.raw)?; }
        }
        let grouped = self.grouped_prefill_eligible(&queued, &launches, selected, batch.as_ref(), &tail);
        if grouped {
            fingerprint.push(usize::MAX - 2);
        }
        let key = (layer, fingerprint.clone());
        let allow_graph = sparse_graph_allowed(self.step, HEADS, self.window.is_windowed());
        let cached = if !allow_graph { None } else { self.graphs.cached_launch(&key).map(|owner| owner.raw) };
        if crate::shared::decode_graph::census::eager("sparse") {
            // Retain every executable; only dispatch changes between census arms.
            unsafe {
                self.storage.stream.library.cuda_graph_census_call(self.storage.stream.raw, c"sparse", rows, false,
                    crate::shared::decode_graph::census::arm(), || {
                        self.enqueue_chain(sink, &launches, selected, batch.as_ref(), &queued, &mut tail)?;
                        Ok(())
                    })?;
            }
            return Ok(Some(queued));
        }
        let ticket = if cached.is_none() && allow_graph
            && super::graph_policy::captures_shape(rows as u32)
            && !exact_small_shape(batch.is_some(), rows, self.batch_rows) {
            self.graphs.cache_ticket(&key, super::graph_policy::pinned_shape(self.storage.query.buffer.device_id, rows as u32), None)
        } else { None };
        if cached.is_none() && ticket.is_none() {
            tracing::debug!(target: "cuteafd::target_step", layer, rows,
                retained=self.graph_count(layer), "V4.1 sparse attention eager binding");
            unsafe {
                self.enqueue_chain(sink, &launches, selected, batch.as_ref(), &queued, &mut tail)?;
            }
            return Ok(Some(queued));
        }
        let graph = if let Some(graph) = cached {
            if let Some(tail) = tail.as_deref_mut() { unsafe { tail.replay_state()?; } }
            if crate::shared::decode_graph::census::enabled() {
                unsafe {
                    self.storage.stream.library.cuda_graph_census_call(self.storage.stream.raw, c"sparse", rows, true,
                        crate::shared::decode_graph::census::arm(), || crate::shared::decode_graph::launch(&self.storage.stream.library, graph, self.storage.stream.raw, self.graphs.launch_tally()))?;
                }
                return Ok(Some(queued));
            }
            graph
        } else {
            tracing::debug!(target: "cuteafd::graph_capture", site="sparse_attention", layer, rows,
                retained=self.graph_count(layer), key=?fingerprint,
                "graph cache miss");
            tracing::debug!(target: "cuteafd::timing", layer, rows, batched = batch.is_some(), "sparse graph capture");
            // Tails always warm eagerly. The fused launch gives no warmup
            // credit to the ordinary register-Q producer (bit 10).
            let needed = if grouped {
                0
            } else if batch.is_some() {
                sparse_warmup_bit::<HEADS>(rows, selected.is_some(), true)
            } else {
                launches.iter().fold(0u16, |mask, launch| {
                    mask | sparse_warmup_bit::<HEADS>(launch.rows, launch.source.is_some(), false)
                })
            };
            let needs_warmup = tail.is_some() || self.warmed_kernels & needed != needed;
            let mut plan = ColdSparse { layer, rows, sink, launches, selected, batch, fingerprint, needed, tail_identity,
                ticket: ticket.expect("capture miss reserved a ticket") };
            if needs_warmup {
                let launched = (|| unsafe {
                    self.enqueue_chain(plan.sink, &plan.launches, plan.selected, plan.batch.as_ref(), &queued, &mut tail)?;
                    Ok(())
                })();
                if defer_warmup {
                    launched?;
                    self.cold = Some(plan);
                    return Ok(None);
                }
                launched.and(self.synchronize())?;
                if let Some(tail) = tail.as_deref_mut() { unsafe { tail.restore_warmup()?; } }
                self.warmed_kernels |= needed;
            }
            // Metadata uploads remain ordered on this stream; capture itself
            // contains no await. Evictions are drained at the enclosing completed-step boundary.
            let graph = match unsafe { self.capture_plan(&mut plan, &mut tail) } {
                Ok(graph) => graph,
                Err(error) if cuteafd_ffi::is_small_graph(&error) => {
                    // SAFETY: same persistent plan and tail as the rejected recording.
                    unsafe {
                        self.enqueue_chain(plan.sink, &plan.launches, plan.selected, plan.batch.as_ref(), &queued, &mut tail)?;
                    }
                    return Ok(Some(queued));
                }
                Err(error) => return Err(error),
            };
            self.insert_graph((layer, plan.fingerprint), graph.0, plan.ticket, graph.1, graph.2, graph.3)?;
            graph.0
        };
        let launched = unsafe {
            crate::shared::decode_graph::launch(&self.storage.stream.library, graph, self.storage.stream.raw, self.graphs.launch_tally())
        };
        launched?;
        Ok(Some(QueuedSparseAttention {
            values: slice(self.storage.output.buffer, 0, rows * (HEADS*1024)), layer, rows,
        }))
    }
}
impl LocalSparseAttentionWave<'_,32> {
    /// Split the live producer's full-width query directly into this wave's
    /// compact input. Keep the original query identity for selection validation;
    /// its other tensors remain on their producer device.
    ///
    /// # Safety
    /// The current device and copy kernel must match this wave. Peer access must
    /// be enabled when needed. Producer completion and replica publication must
    /// precede this stream's work through lane-local events. Retain the original
    /// query and all proposal/selection/tail owners through warmup and consumers,
    /// including error paths. Sink contains the corresponding 32 checkpoint heads.
    pub unsafe fn enqueue_split_query_prepared(&mut self,
        query: &AttentionQueryOutput<'_>, first_head: usize, copy: &V41PeerCopy<'_>,
        sink: CuteafdDeviceBuffer, requests: &[AttentionRequest<'_>],
        selection: Option<&IndexSelectionOutput<'_>>, defer_warmup: bool,
        tail: Option<&mut dyn AttentionGraphTail>) -> Result<Option<QueuedSparseAttention>> {
        ensure!(self.cold.is_none(), "cold attention preparation already pending");
        ensure!(first_head == 0 || first_head == 32, "invalid compact attention head half");
        let binding = query.binding()?;
        let tokens = query.tokens()?;
        ensure!(binding.layer() == query.layer && query.rows > 0
            && query.rows == tokens.len() && query.rows <= self.capacity && self.window.admits(query.rows)
            && query.rows.checked_mul(64*1024) == Some(query.rotated.bytes)
            && requests.iter().flat_map(|r| r.positions.iter().copied()).eq(tokens.iter().copied()),
            "split attention query layer, extent or token order differs");
        if let Some(s) = selection { s.validate_query(binding)?; }
        let offset = first_head*1024;
        let input = slice(query.rotated, offset, query.rotated.bytes-offset);
        let result = (|| unsafe {
            self.acquire_scratch()?;
            copy.launch_rows(self.storage.query.buffer, input, 32*1024, query.rows,
                32*1024, 64*1024, self.storage.stream.raw)?;
            self.execute_staged_inner(query.layer, sink, requests, selection, defer_warmup, tail)
        })();
        if result.is_err() { self.drain_chain()?; }
        result
    }
}
impl<const HEADS:usize> Drop for LocalSparseAttentionWave<'_,HEADS> {
    fn drop(&mut self) {
        if let Err(e) = self.clear_graph() {
            crate::shared::decode_graph::fatal_drain(Err(e), "sparse attention");
        }
    }
}

#[cfg(test)]
#[path = "v41_sparse_attention/prefix_tests.rs"]
mod prefix_tests;

#[cfg(test)]
mod plan_installation_tests {
    use super::validate_plan_installation;
    #[test]
    fn plan_is_load_only_and_reserves_full_execution_capacity() {
        assert!(validate_plan_installation(false, 0, false, 64, 64).is_ok());
        assert!(validate_plan_installation(true, 0, false, 64, 64).is_err());
        assert!(validate_plan_installation(false, 1, false, 64, 64).is_err());
        assert!(validate_plan_installation(false, 0, true, 64, 64).is_err());
        assert!(validate_plan_installation(false, 0, false, 6, 64).is_err());
    }
}

#[cfg(test)]
mod sparse_warmup_tests {
    use super::sparse_warmup_bit;

    #[test]
    fn register_q_has_a_distinct_warmup_before_capture() {
        let limit = cuteafd_core::V41_VOCAB_ROWS;
        let wide = sparse_warmup_bit::<64>(limit + 1, true, false);
        assert_eq!(wide.count_ones(), 1);
        assert_eq!(wide, sparse_warmup_bit::<64>(2752, true, false));
        let mut prior = 0u16;
        for source in [false, true] {
            for rows in [16, 17, 128, limit] {
                prior |= sparse_warmup_bit::<64>(rows, source, false);
            }
            prior |= sparse_warmup_bit::<64>(limit, source, true);
            assert_eq!(sparse_warmup_bit::<32>(limit, source, false),
                sparse_warmup_bit::<32>(limit + 1, source, false));
        }
        assert_eq!(prior.count_ones(), 10);
        assert_eq!(prior & wide, 0);
        assert_eq!(sparse_warmup_bit::<64>(limit, false, false),
            sparse_warmup_bit::<64>(limit + 1, false, false));
    }
}

#[cfg(test)]
mod exact_small_shape_tests {
    use super::exact_small_shape;
    #[test]
    fn prefill_exact_keys_never_enter_the_decode_bank() {
        for rows in [1, 6, 52, 57, 64] {
            assert!(exact_small_shape(false, rows, 64), "exact prefill rows {rows} must run eagerly");
            assert!(!exact_small_shape(true, rows, 64), "descriptor decode rows {rows} must stay capturable");
        }
        // Full prefill chunks and the decoder replay keep their own retained graphs.
        for rows in [128, 2048] { assert!(!exact_small_shape(false, rows, 64)); }
    }
}

#[cfg(test)]
mod storage_bytes_tests {
    use super::*;
    #[test]
    fn sparse_storage_bytes_equal_planned_allocations() -> Result<()> {
        for unit in [4096, 2752, 2048] {
            assert_eq!(SparseAttentionStorage::<64>::storage_bytes(unit)?,
                SparseAttentionStorage::<64>::allocation_sizes(unit)?.into_iter().sum::<usize>());
            assert_eq!(SparseAttentionStorage::<32>::storage_bytes(unit)?,
                SparseAttentionStorage::<32>::allocation_sizes(unit)?.into_iter().sum::<usize>());
        }
        Ok(())
    }
}

#[cfg(test)]
mod shared_storage_tests {
    use super::*;
    use crate::shared::memory::{chain::StageChain, device::{Allocation, Device, Stream}};
    fn run<const HEADS: usize>(guarded: bool) -> Result<()> {
        let lib = unsafe { NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
        lib.cuda_set_device(0)?;
        let device = Device { library: &lib, id: 0 };
        let storage = SparseAttentionStorage::<HEADS>::new(&lib, 4, &[0,1])?;
        let mut slots = [LocalSparseAttentionWave::on_storage(storage.clone())?, LocalSparseAttentionWave::on_storage(storage.clone())?];
        for (i,slot) in slots.iter_mut().enumerate() { slot.select_window(crate::shared::memory::row_window::RowWindow::within(i*4..i*4+4,8)?)?; }
        let scales=Allocation::new(device,128*16, crate::shared::memory::TEST)?; let end=Allocation::new(device,8, crate::shared::memory::TEST)?;
        let sink=Allocation::new(device,HEADS*4, crate::shared::memory::TEST)?;
        let sources=[Allocation::new(device,128*512, crate::shared::memory::TEST)?,Allocation::new(device,128*512, crate::shared::memory::TEST)?];
        lib.copy_h2d(sources[0].buffer,&vec![0x38;128*512])?;
        lib.copy_h2d(sources[1].buffer,&vec![0x40;128*512])?;
        lib.copy_h2d(scales.buffer,&vec![127;128*16])?;lib.copy_h2d(end.buffer,&[0;8])?;
        lib.copy_h2d(sink.buffer,&vec![0;HEADS*4])?;
        let metadata:Vec<u8>=(0..4).flat_map(|pos| [0u64,0,4,pos,0,0,0,0,0,0].into_iter().flat_map(u64::to_ne_bytes)).collect();
        lib.copy_h2d(storage.metadata.buffer,&metadata)?;
        lib.copy_h2d(storage.replay_begins.buffer,&[0;32])?;
        lib.copy_h2d(storage.query.buffer,&vec![0;4*HEADS*1024])?;
        let enqueue=|slot: &LocalSparseAttentionWave<'_, HEADS>, seed: usize| -> Result<()> {
            slot.acquire_scratch()?;
            let window=V41SparseWindow { values:sources[seed].buffer,scales:scales.buffer,
                proposals:sources[seed].buffer,proposal_scales:scales.buffer,end:end.buffer,
                proposal_capacity:128,replay_begins:Some(storage.replay_begins.buffer) };
            unsafe { storage.kernel.launch(storage.query.buffer,sink.buffer,storage.metadata.buffer,None,
                &window,None,storage.output.buffer,4,0,None,storage.stream.raw) }
        };
        let output_bytes=4*HEADS*1024;
        // Private reference storage launches the identical native kernel.
        let private=SparseAttentionStorage::<HEADS>::new(&lib,4,&[0])?;
        lib.copy_h2d(private.metadata.buffer,&metadata)?;lib.copy_h2d(private.replay_begins.buffer,&[0;32])?;
        lib.copy_h2d(private.query.buffer,&vec![0;output_bytes])?;
        let window=V41SparseWindow { values:sources[0].buffer,scales:scales.buffer,
            proposals:sources[0].buffer,proposal_scales:scales.buffer,end:end.buffer,
            proposal_capacity:128,replay_begins:Some(private.replay_begins.buffer) };
        unsafe { private.kernel.launch(private.query.buffer,sink.buffer,private.metadata.buffer,None,
            &window,None,private.output.buffer,4,0,None,private.stream.raw)?;
            lib.cuda_stream_synchronize(private.stream.raw)?; }
        let mut want=vec![0;output_bytes];lib.copy_d2h_quiescent(&mut want,private.output.buffer)?;
        for seed in 0..2 { enqueue(&slots[seed],seed)?; unsafe { lib.cuda_stream_synchronize(storage.stream.raw)?; } }
        let reader=Stream::new(device)?;let saved=Allocation::new(device,output_bytes, crate::shared::memory::TEST)?;
        unsafe { lib.copy_d2d_async(saved.buffer,storage.output.buffer,output_bytes,reader.raw)?; }
        reader.drain()?;
        let chains=[StageChain::on_devices(&lib,&[0,1])?,StageChain::on_devices(&lib,&[0,1])?];
        let runtime=tokio::runtime::Builder::new_current_thread().build()?;
        let gate=unsafe { cuteafd_ffi::test_support::CudaStreamGate::new(&lib,reader.raw)? };
        runtime.block_on(chains[0].handle().scope(async {
            enqueue(&slots[0],0)?;
            unsafe { crate::shared::memory::chain::finish(&lib,storage.stream.raw)?;
                crate::shared::memory::chain::join(&lib,reader.raw)?;
                lib.copy_d2d_async(saved.buffer,storage.output.buffer,output_bytes,reader.raw)?;
                crate::shared::memory::chain::finish(&lib,reader.raw)?; }
            slots[0].release_scratch()
        }))?;
        SKIP_STORAGE_ACQUIRE.with(|flag|flag.set(!guarded));
        let queued=runtime.block_on(chains[1].handle().scope(async {
            enqueue(&slots[1],1)?;
            unsafe { crate::shared::memory::chain::finish(&lib,storage.stream.raw) }
        }));
        SKIP_STORAGE_ACQUIRE.with(|flag|flag.set(false)); queued?;
        let deadline=std::time::Instant::now()+std::time::Duration::from_secs(if guarded {2} else {30});
        let mut done=false;
        while std::time::Instant::now()<deadline {
            if unsafe { lib.cuda_stream_query(storage.stream.raw)? } { done=true;break; }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        drop(gate); for chain in &chains {chain.drain()?;} reader.drain()?;
        assert_eq!(done,!guarded,"sparse B completion before releasing A reader");
        let mut got=vec![0;output_bytes];lib.copy_d2h_quiescent(&mut got,saved.buffer)?;
        if guarded {assert_eq!(got,want);} else {assert_ne!(got,want,"negative control did not clobber");}
        Ok(())
    }
    #[test]
    #[ignore = "requires native sparse CUDA kernels"]
    fn sparse_shared_scratch_preserves_gated_reader() -> Result<()> { for _ in 0..3 {run::<64>(true)?;} Ok(()) }
    #[test]
    #[ignore = "requires native sparse CUDA kernels"]
    fn sparse_without_guard_clobbers_gated_reader() -> Result<()> { for _ in 0..3 {run::<64>(false)?;} Ok(()) }
}

#[cfg(test)]
mod bounded_cache_tests {
    use super::*;
    use crate::shared::decode_graph::device::{Basis, Cycle, Preference, Site};

    fn site(spans_devices: bool) -> Site {
        Site { name: "sparse_attention", cycle: Cycle::Wave,
            preference: Preference::Capture, bootstrap: 100, basis: Basis::Bytes, spans_devices }
    }

    #[test]
    fn sparse_full_reserve_miss_runs_eager_without_refusal() -> Result<()> {
        let mut bank = GraphBank::<(usize, Vec<usize>), usize>::new();
        bank.attach_device_for_test(-164_411, 200, site(false))?;
        let hot = (0, vec![1]);
        let cold = (0, vec![7]);
        let ticket = bank.cache_ticket(&hot, true, None).expect("initial capture fits");
        bank.cache_commit(hot.clone(), 17, ticket, 1, 1, false);
        bank.cache_measured(200);
        let mut eager = 0;
        for _ in 0..3 {
            assert!(bank.cached_launch(&cold).is_none());
            assert!(bank.cache_ticket(&cold, false, None).is_none());
            eager += 1;
        }
        assert_eq!(eager, 3);
        assert_eq!(bank.cached_launch(&hot), Some(&17));
        bank.cache_clear_drained();
        Ok(())
    }

    #[test]
    fn sparse_failed_capture_cancels_ticket() -> Result<()> {
        let mut bank = GraphBank::<(usize, Vec<usize>), usize>::new();
        bank.attach_device_for_test(-164_412, 200, site(true))?;
        let key = (0, vec![7]);
        let ticket = bank.cache_ticket(&key, false, None).expect("initial capture fits");
        let capture = || -> Result<()> { let _ticket = ticket; anyhow::bail!("capture failed") };
        assert!(capture().is_err());
        bank.cache_measured(0);
        assert!(bank.cached_launch(&key).is_none());
        assert!(bank.cache_ticket(&key, false, None).is_some());
        Ok(())
    }
}
