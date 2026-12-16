//! Learned index-query projections and fused rotary/FP4 preparation on the RTX.
use crate::families::deepseek_v41::v41_attention_binding::QueryBinding;
use crate::families::deepseek_v41::v41_attention_query::AttentionQueryOutput;
use crate::shared::decode_graph::{CacheAttached, LayerGraphs};
use crate::shared::memory::Tag;
use crate::shared::memory::{DeviceAllocation, LoadStream};
use crate::families::deepseek_v41::v41_tensors::NativeRtxTensors;
use crate::families::deepseek_v41::v41_trellis_core;
use crate::shared::dense_trellis::{CoreWeights, Projection, ProjectionScratch};
use crate::shared::memory::device::Device;
use anyhow::{ensure, Context, Result};
use cuteafd_core::memory_layout::ArenaTag;
use cuteafd_ffi::dense_trellis::TrellisDType;
use cuteafd_ffi::programs::Programs;
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary, V41AttentionOps, V41Compressor, V41Fp8Plan};
use cuteafd_loader_placement::formats::trellis_core::CoreSplit;
use cuteafd_loader_placement::OfficialV41Catalog;
use std::{marker::PhantomData, rc::Rc};
use crate::shared::memory::row_window::{RowWindow, ScratchGuard};

#[cfg(test)]
thread_local! {
    pub(super) static SKIP_ACQUIRE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

enum IndexQueryWeightsBackend<'a> {
    Fp8 {
        scales: DeviceAllocation<'a>,
    },
    Trellis {
        programs: &'a Programs<'a>,
        wq_b: CoreWeights<'a>,
    },
}

pub struct IndexQueryWeights<'a> {
    library: &'a NativeLibrary,
    layer: usize,
    names: [String; 3],
    tensors: NativeRtxTensors<'a>,
    backend: IndexQueryWeightsBackend<'a>,
}
impl<'a> IndexQueryWeights<'a> {
    pub fn inventory(&self, inventory: &mut crate::shared::memory::receipts::Inventory<'_>) -> Result<()> {
        self.tensors.inventory(inventory)?;
        match &self.backend {
            IndexQueryWeightsBackend::Fp8 { scales } => {
                scales.inventory(inventory, &super::weight_layout::packed_scale_name(&self.names[0]))
            }
            IndexQueryWeightsBackend::Trellis { wq_b, .. } => {
                v41_trellis_core::weights_inventory(
                    wq_b,
                    &format!("layers.{}.attn.indexer.wq_b", self.layer),
                    inventory,
                )
            }
        }
    }
    pub(super) fn names(layer: usize) -> Result<[String; 3]> {
        ensure!(
            [2, 8, 14, 20, 24, 28, 32, 36].contains(&layer),
            "layer has no learned index query producer"
        );
        Ok([
            format!("layers.{layer}.attn.indexer.wq_b.weight"),
            format!("layers.{layer}.attn.indexer.wq_b.scale"),
            format!("layers.{layer}.attn.indexer.weights_proj.weight"),
        ])
    }
    fn is_exl3(catalog: &OfficialV41Catalog, layer: usize) -> bool {
        v41_trellis_core::has_module(catalog, &format!("layers.{layer}.attn.indexer.wq_b"))
    }
    fn device_id(&self) -> Result<i32> {
        Ok(self.tensors.get(&self.names[2])?.device_id)
    }
    pub fn device_bytes(
        library: &NativeLibrary,
        catalog: &OfficialV41Catalog,
        layer: usize,
    ) -> Result<usize> {
        let names = Self::names(layer)?;
        if Self::is_exl3(catalog, layer) {
            let weights_proj = NativeRtxTensors::plan(catalog, &[names[2].clone()])?;
            let wq_b = v41_trellis_core::module_bytes_from_catalog(
                catalog, &format!("layers.{layer}.attn.indexer.wq_b"), CoreSplit::Whole, 0, 1,
            )?;
            return weights_proj.checked_add(wq_b).context("EXL3 index query weight bytes overflow");
        }
        let resident = NativeRtxTensors::plan(catalog, &names)?;
        ensure!(
            resident == 5_575_680,
            "unexpected native index query tensor sizes"
        );
        Ok(resident
            + library
                .v41_fp8_matrix_info(1, 1280, 4096)?
                .packed_weight_scale_bytes as usize)
    }
    #[cfg(test)]
    pub fn load(
        library: &'a NativeLibrary,
        catalog: &OfficialV41Catalog,
        layer: usize,
        budget: usize,
        staging_bytes: usize,
    ) -> Result<Self> {
        Self::load_in(library, catalog, layer, budget, staging_bytes, None)
    }
    pub fn load_in(library: &'a NativeLibrary, catalog: &OfficialV41Catalog, layer: usize,
        budget: usize, staging_bytes: usize, arena: Option<&crate::shared::memory::weight_arena::DeviceWeightArena<'a>>) -> Result<Self> {
        Self::load_in_with_programs(library, catalog, layer, budget, staging_bytes, arena, None)
    }
    pub fn load_in_with_programs(library: &'a NativeLibrary, catalog: &OfficialV41Catalog, layer: usize,
        budget: usize, staging_bytes: usize, arena: Option<&crate::shared::memory::weight_arena::DeviceWeightArena<'a>>,
        programs: Option<&'a Programs<'a>>) -> Result<Self> {
        ensure!(
            Self::device_bytes(library, catalog, layer)? <= budget,
            "index query weights exceed budget"
        );
        let names = Self::names(layer)?;
        if Self::is_exl3(catalog, layer) {
            let programs = programs.context("V4.1 EXL3 index query requires dense-trellis Programs")?;
            let device = Device { library, id: library.cuda_get_device()? };
            let tensors = NativeRtxTensors::load_in(library, catalog, &[names[2].clone()], budget, staging_bytes, arena)?;
            let wq_b = v41_trellis_core::load_module_in(
                device, catalog, &format!("layers.{layer}.attn.indexer.wq_b"), CoreSplit::Whole, 0, 1, arena,
                ArenaTag::weights("v41/target"),
            )?;
            ensure!(wq_b.shape == [4096, 1280], "layers.{layer}.attn.indexer.wq_b EXL3 shape differs: {:?}", wq_b.shape);
            return Ok(Self {
                library,
                layer,
                names,
                tensors,
                backend: IndexQueryWeightsBackend::Trellis { programs, wq_b },
            });
        }
        let tensors = NativeRtxTensors::load_in(library, catalog, &names, budget, staging_bytes, arena)?;
        let kernel = library.v41_fp8_matrix_kernel(1, 1280, 4096)?;
        let scales = super::weight_layout::allocation(library, arena,
            &super::weight_layout::packed_scale_name(&names[0]), kernel.info().packed_weight_scale_bytes as usize)?;
        let stream = LoadStream {
            library,
            raw: library.cuda_stream_create()?,
        };
        let launched =
            unsafe { crate::shared::experts::rtx::dense::v41_pack_scales(&kernel, tensors.get(&names[1])?, scales.buffer, stream.raw) };
        let drained = unsafe { library.cuda_stream_synchronize(stream.raw) };
        launched.and(drained)?;
        Ok(Self {
            library,
            layer,
            names,
            tensors,
            backend: IndexQueryWeightsBackend::Fp8 { scales },
        })
    }
    pub fn wave_bytes(&self, capacity: u32) -> Result<usize> {
        match &self.backend {
            IndexQueryWeightsBackend::Fp8 { .. } => IndexQueryWave::device_bytes(self.library, capacity),
            IndexQueryWeightsBackend::Trellis { programs, wq_b } => {
                let device = Device { library: self.library, id: self.device_id()? };
                let scratch = v41_trellis_core::scratch_bytes_for_weights(
                    device, programs, wq_b, capacity as usize, TrellisDType::Bf16,
                )?;
                Ok(V41Compressor::WORKSPACE_BYTES + scratch + capacity as usize * 23560)
            }
        }
    }
    pub fn wave(&self, capacity: u32, budget: usize) -> Result<IndexQueryWave<'_, 'a>> {
        ensure!(
            self.wave_bytes(capacity)? <= budget,
            "index query wave exceeds budget"
        );
        self.on_storage(self.storage(capacity, capacity, &[self.library.cuda_get_device()?])?)
    }
    pub fn storage(&self, rows: u32, unit: u32, readers: &[i32]) -> Result<Rc<IndexQueryStorage<'a>>> {
        ensure!(unit > 0 && unit <= rows, "index query unit outside reserve");
        let stream = LoadStream { library: self.library, raw: self.library.cuda_stream_create()? };
        let workspace = DeviceAllocation::new(self.library, V41Compressor::WORKSPACE_BYTES, Tag::workspace("v41/index-query"))?;
        ensure!(workspace.buffer.device_id == self.device_id()?,
            "index query weight device differs");
        // SAFETY: workspace is retained by storage until its stream drains.
        let dense = unsafe { self.library.v41_compressor(workspace.buffer)? };
        let backend = match &self.backend {
            IndexQueryWeightsBackend::Fp8 { .. } => {
                let fp8 = self.library.v41_fp8_matrix_plan(unit, 1280, 4096)?;
                let scratch = DeviceAllocation::new(self.library, fp8.info().scratch_bytes as usize, Tag::workspace("v41/index-query"))?;
                let alpha = DeviceAllocation::new(self.library, 4, Tag::workspace("v41/index-query"))?;
                // SAFETY: scratch and alpha belong to this stream and outlive initialization.
                let initialized = unsafe { fp8.initialize_scratch(scratch.buffer, alpha.buffer, stream.raw) };
                let drained = unsafe { self.library.cuda_stream_synchronize(stream.raw) };
                initialized.and(drained)?;
                IndexQueryStorageBackend::Fp8 { fp8, scratch, alpha }
            }
            IndexQueryWeightsBackend::Trellis { programs, wq_b } => {
                let device = Device { library: self.library, id: self.library.cuda_get_device()? };
                let proj = v41_trellis_core::load_projection(device, programs, wq_b, unit as usize, TrellisDType::Bf16)?;
                let scratch = v41_trellis_core::allocate_packed_scratch(
                    device, &proj, unit as usize, Tag::workspace("v41/index-query"),
                )?;
                IndexQueryStorageBackend::Trellis { proj, scratch }
            }
        };
        let storage = IndexQueryStorage {
            stream,
            backend, dense, _workspace: workspace,
            qr: DeviceAllocation::new(self.library, unit as usize * 2560, Tag::workspace("v41/index-query"))?,
            hidden: DeviceAllocation::new(self.library, unit as usize * 10240, Tag::workspace("v41/index-query"))?,
            positions: DeviceAllocation::new(self.library, unit as usize * 8, Tag::workspace("v41/index-query"))?,
            frequencies: DeviceAllocation::new(self.library, unit as usize * 256, Tag::workspace("v41/index-query"))?,
            projected: DeviceAllocation::new(self.library, unit as usize * 8192, Tag::workspace("v41/index-query"))?,
            head_projected: DeviceAllocation::new(self.library, unit as usize * 64, Tag::workspace("v41/index-query"))?,
            packed: DeviceAllocation::new(self.library, unit as usize * 2048, Tag::workspace("v41/index-query"))?,
            scales: DeviceAllocation::new(self.library, unit as usize * 128, Tag::workspace("v41/index-query"))?,
            head_weights: DeviceAllocation::new(self.library, unit as usize * 64, Tag::workspace("v41/index-query"))?,
            guard: ScratchGuard::new(self.library, readers)?, rows, unit,
        };
        Ok(Rc::new(storage))
    }
    pub fn on_storage(&self, storage: Rc<IndexQueryStorage<'a>>) -> Result<IndexQueryWave<'_, 'a>> {
        ensure!(
            matches!(
                (&storage.backend, &self.backend),
                (IndexQueryStorageBackend::Fp8 { .. }, IndexQueryWeightsBackend::Fp8 { .. })
                    | (IndexQueryStorageBackend::Trellis { .. }, IndexQueryWeightsBackend::Trellis { .. })
            ),
            "index query storage backend differs from weights"
        );
        ensure!(std::ptr::eq(storage.stream.library, self.library)
            && storage.hidden.buffer.device_id == self.device_id()?,
            "index query storage library or device differs");
        Ok(IndexQueryWave {
            capacity: storage.unit, storage, window: RowWindow::NONE,
            norm: self.library.v41_attention_ops()?, weights: self,
            graphs: LayerGraphs::new(self.library, super::graph_policy::max_decode_rows(), "deepseek_v41"),
            ready: None, pending: None, origin: None, tokens: Vec::new(),
        })
    }
}
/// Index-query storage shared by all slots. Packed/scales/head_weights are
/// guarded unit-cap scratch: selection and sparse attention read them on fork
/// streams within the attention hook. Release after its last reader joins.
/// Plain unit-cap scratch: qr, hidden, positions, frequencies, projected,
/// head_projected, GEMM scratch, alpha and compressor workspace; one stream
/// consumes these within the projection hook. No cross-hook planes here.
/// Bindings, phase and graphs remain per slot; no host-staged metadata here.
enum IndexQueryStorageBackend<'a> {
    Fp8 {
        fp8: V41Fp8Plan<'a>,
        scratch: DeviceAllocation<'a>,
        alpha: DeviceAllocation<'a>,
    },
    Trellis {
        proj: Projection<'a>,
        scratch: ProjectionScratch<'a>,
    },
}

pub struct IndexQueryStorage<'a> {
    guard: ScratchGuard<'a>,
    stream: LoadStream<'a>,
    backend: IndexQueryStorageBackend<'a>,
    dense: V41Compressor<'a>,
    _workspace: DeviceAllocation<'a>,
    qr: DeviceAllocation<'a>,
    hidden: DeviceAllocation<'a>,
    positions: DeviceAllocation<'a>,
    frequencies: DeviceAllocation<'a>,
    projected: DeviceAllocation<'a>,
    head_projected: DeviceAllocation<'a>,
    packed: DeviceAllocation<'a>,
    scales: DeviceAllocation<'a>,
    head_weights: DeviceAllocation<'a>,
    rows: u32,
    unit: u32,
}
impl Drop for IndexQueryStorage<'_> {
    fn drop(&mut self) {
        // SAFETY: owned stream; all its allocations are still live.
        crate::shared::decode_graph::fatal_drain(unsafe {
            self.stream.library.cuda_stream_synchronize(self.stream.raw)
        }.map_err(Into::into), "index query storage");
    }
}

#[derive(Clone, Copy)]
pub struct IndexQueryGeometry {
    pub layer: usize,
    pub packed: CuteafdDeviceBuffer,
    pub scales: CuteafdDeviceBuffer,
    pub head_weights: CuteafdDeviceBuffer,
}
pub struct IndexQueryOutput<'a> {
    origin: Option<QueryBinding>,
    tokens: &'a [u64],
    pub layer: usize,
    pub packed: CuteafdDeviceBuffer,
    pub scales: CuteafdDeviceBuffer,
    pub head_weights: CuteafdDeviceBuffer,
    _owner: PhantomData<&'a ()>,
}
impl IndexQueryOutput<'_> {
    pub fn geometry(&self) -> IndexQueryGeometry {
        IndexQueryGeometry { layer: self.layer, packed: self.packed, scales: self.scales,
            head_weights: self.head_weights }
    }
    pub fn origin(&self) -> Option<QueryBinding> {
        self.origin
    }
    pub fn bound_tokens(&self) -> Result<&[u64]> {
        ensure!(self.origin.is_some(), "index query has no origin");
        Ok(self.tokens)
    }
}
pub struct IndexQueryWave<'w, 'a> {
    storage: Rc<IndexQueryStorage<'a>>,
    window: RowWindow,
    norm: V41AttentionOps<'a>,
    weights: &'w IndexQueryWeights<'a>,
    capacity: u32,
    graphs: LayerGraphs<'w, 'a, IndexQueryWeights<'a>>,
    ready: Option<u32>,
    pending: Option<(u32, QueryBinding, bool)>,
    origin: Option<QueryBinding>,
    tokens: Vec<u64>,
}
impl<'w, 'a> IndexQueryWave<'w, 'a> {
    pub fn visit_graph_banks(&mut self, f: &mut dyn FnMut(i32, &'static str, bool, &mut dyn CacheAttached) -> Result<()>) -> Result<()> {
        let device = self.storage.hidden.buffer.device_id;
        f(device, "v41.index.query", false, &mut self.graphs)
    }

    /// Retain captured weight owners while reusing this lane's fixed buffers.
    pub fn rebind(&mut self, weights: &'w IndexQueryWeights<'a>) -> Result<()> {
        ensure!(self.pending.is_none(), "index query pending");
        self.ready = None;
        self.origin = None;
        self.tokens.clear();
        ensure!(
            std::ptr::eq(self.storage.stream.library, weights.library)
                && weights.device_id()?
                    == self.storage.hidden.buffer.device_id,
            "index query rebound library or device differs"
        );
        match (&self.storage.backend, &self.weights.backend, &weights.backend) {
            (IndexQueryStorageBackend::Fp8 { .. }, IndexQueryWeightsBackend::Fp8 { .. }, IndexQueryWeightsBackend::Fp8 { .. }) => {}
            (
                IndexQueryStorageBackend::Trellis { .. },
                IndexQueryWeightsBackend::Trellis { wq_b: old, .. },
                IndexQueryWeightsBackend::Trellis { wq_b, .. },
            ) => v41_trellis_core::ensure_compatible_weights(old, wq_b, "indexer wq_b")?,
            _ => anyhow::bail!("index query rebound weight format differs from storage"),
        }
        if !crate::shared::memory::chain::active() { self.storage.stream.require_complete()?; }
        self.weights = weights;
        Ok(())
    }
}
impl IndexQueryWave<'_, '_> {
    pub fn startup_geometry(&self, rows: usize) -> Result<IndexQueryGeometry> {
        ensure!(rows > 0 && rows <= self.capacity as usize && !self.window.is_windowed()
            && self.pending.is_none() && self.ready.is_none(), "startup index query geometry requires idle full owner");
        let sized = |mut b: CuteafdDeviceBuffer, stride| { b.bytes = rows * stride; b };
        Ok(IndexQueryGeometry { layer: self.weights.layer,
            packed: sized(self.storage.packed.buffer, 2048),
            scales: sized(self.storage.scales.buffer, 128),
            head_weights: sized(self.storage.head_weights.buffer, 64) })
    }
    #[cfg(test)]
    pub(super) fn scratch_stream(&self) -> *mut std::ffi::c_void { self.storage.stream.raw }
    pub fn release_scratch(&self) -> Result<()> { self.storage.guard.release() }
    fn acquire_scratch(&self) -> Result<()> {
        #[cfg(test)]
        if SKIP_ACQUIRE.with(|skip| skip.get()) { return Ok(()); }
        // SAFETY: the owned writer stream is live on the current device.
        unsafe { self.storage.guard.acquire(self.storage.stream.raw) }
    }
    pub fn select_window(&mut self, window: RowWindow) -> Result<()> {
        crate::shared::memory::row_window::require_rest(self.pending.is_some() || self.ready.is_some(), "index query", "a query is pending or unconsumed")?;
        if let Some(range) = window.range() {
            ensure!(range.start < range.end && range.end <= self.storage.rows as usize
                && range.len() <= self.capacity as usize, "index query window outside reserve or unit");
        }
        self.window = window;
        Ok(())
    }
    pub fn storage_bytes(library: &NativeLibrary, rows: u32, unit: u32) -> Result<usize> {
        ensure!(unit > 0 && unit <= rows, "index query unit outside reserve");
        Self::device_bytes(library, unit)
    }
    pub fn device_bytes(library: &NativeLibrary, capacity: u32) -> Result<usize> {
        let info = library.v41_fp8_matrix_plan_info(capacity, 1280, 4096)?;
        Ok(V41Compressor::WORKSPACE_BYTES
            + info.scratch_bytes as usize
            + 4
            + capacity as usize * 23560)
    }
    /// Hook-local BF16 query-rank staging [unit,1280]; attention is copied on our stream.
    pub fn query_rank(&self) -> CuteafdDeviceBuffer {
        self.storage.qr.buffer
    }
    /// BF16 attention-input hidden states [capacity,5120], in the same row order.
    pub fn hidden(&self) -> CuteafdDeviceBuffer {
        self.storage.hidden.buffer
    }
    /// U64 token positions below the official context limit, in the same row order.
    pub fn positions(&self) -> CuteafdDeviceBuffer {
        self.storage.positions.buffer
    }
    fn synchronize(&self) -> Result<()> {
        unsafe { self.storage.stream.library.cuda_stream_synchronize(self.storage.stream.raw) }
    }
    fn validate(&mut self, rows: u32) -> Result<()> {
        ensure!(self.pending.is_none(), "index query pending");
        self.ready = None;
        self.origin = None;
        self.tokens.clear();
        ensure!(
            rows > 0 && rows <= self.capacity && self.window.admits(rows as usize),
            "index query rows exceed capacity"
        );
        Ok(())
    }
    unsafe fn enqueue(&self, rows: u32) -> Result<()> {
        unsafe {
            self.norm.backbone_frequencies(
                self.storage.positions.buffer,
                self.storage.frequencies.buffer,
                rows,
                self.weights.layer as u32,
                self.storage.stream.raw,
            )?;
            match (&self.storage.backend, &self.weights.backend) {
                (
                    IndexQueryStorageBackend::Fp8 { fp8, scratch, alpha },
                    IndexQueryWeightsBackend::Fp8 { scales },
                ) => {
                    fp8.launch(
                        self.storage.qr.buffer,
                        self.weights.tensors.get(&self.weights.names[0])?,
                        scales.buffer,
                        scratch.buffer,
                        alpha.buffer,
                        self.storage.projected.buffer,
                        rows,
                        self.storage.stream.raw,
                    )?;
                }
                (
                    IndexQueryStorageBackend::Trellis { proj, scratch },
                    IndexQueryWeightsBackend::Trellis { wq_b, .. },
                ) => {
                    proj.local(
                        rows as usize,
                        self.storage.qr.buffer,
                        wq_b,
                        scratch,
                        self.storage.projected.buffer,
                        self.storage.stream.raw,
                    )?;
                }
                _ => anyhow::bail!("index query storage and weight backends differ"),
            }
            self.storage.dense.weights_project(
                self.storage.hidden.buffer,
                self.weights.tensors.get(&self.weights.names[2])?,
                self.storage.head_projected.buffer,
                rows as usize,
                self.storage.stream.raw,
            )?;
            self.storage.dense.query_prepare(
                self.storage.projected.buffer,
                self.storage.frequencies.buffer,
                self.storage.head_projected.buffer,
                self.storage.packed.buffer,
                self.storage.scales.buffer,
                self.storage.head_weights.buffer,
                rows as usize,
                self.storage.stream.raw,
            )?;
        }
        Ok(())
    }
    /// # Safety
    /// Inputs are finite, initialized in matching row order on this device, with
    /// producer writes complete. Positions are below 1048576. No writes may race
    /// this wave; callers bind outputs to the matching request/query snapshot.
    pub unsafe fn execute(&mut self, rows: u32) -> Result<IndexQueryOutput<'_>> {
        self.validate(rows)?;
        // SAFETY: the caller retains inputs through the queued projection.
        unsafe { crate::shared::memory::chain::join(self.storage.stream.library, self.storage.stream.raw)?; }
        self.acquire_scratch()?;
        let launched = unsafe { self.enqueue(rows) };
        let completed = if self.window.is_windowed() {
            // SAFETY: publication retains this stream and its output planes.
            unsafe { crate::shared::memory::chain::finish(self.storage.stream.library, self.storage.stream.raw) }
        } else { self.synchronize() };
        launched.and(completed)?;
        self.ready = Some(rows);
        self.output()
    }
    /// # Safety
    /// Same inputs as execute. Warmup is drained but not published after capture.
    pub unsafe fn capture(&mut self, rows: u32) -> Result<()> {
        ensure!(!self.window.is_windowed(), "windowed index query cannot capture");
        self.ready = None;
        self.origin = None;
        self.tokens.clear();
        let key = self.graph_rows(rows);
        ensure!(
            self.graphs.get_shape(self.weights.layer, self.weights, key).is_none(),
            "index query graph already captured"
        );
        unsafe {
            self.execute(rows)?;
        }
        self.ready = None;
        self.origin = None;
        self.tokens.clear();
        unsafe { self.capture_ready(key) }
    }
    /// Graph key for `rows` live rows (its bucket when bucketed decode graphs
    /// are active). Padded rows prepare stale rows into this wave's planes;
    /// `output` exposes the live rows only.
    fn graph_rows(&self, rows: u32) -> u32 {
        super::graph_policy::graph_rows(rows, self.capacity)
    }
    pub fn capture_startup(&mut self, rows: u32) -> Result<()> {
        self.validate(rows)?;
        self.storage.stream.require_complete()?;
        let capacity = self.capacity;
        super::graph_policy::startup_capture(self, rows, capacity,
            |this, key| this.graphs.get_shape(this.weights.layer, this.weights, key).is_some(),
            // SAFETY: capture records only owned addresses and the rebound weight
            // owner, without executing or publishing a query/proposal snapshot.
            |this, key| unsafe { this.capture_ready(key) })
    }
    unsafe fn capture_ready(&mut self, rows: u32) -> Result<()> {
        let Some(mut ticket) = self.graphs.cache_ticket(&(self.weights.layer, rows), super::graph_policy::pinned_shape(self.storage.hidden.buffer.device_id, rows), None) else {
            super::graph_policy::note_miss(format!("index_query rows={rows} layer={}", self.weights.layer), self.graphs.miss_site(), || "graph cache selected eager".into());
            return Ok(());
        };
        unsafe {
            ticket.capture_result(crate::shared::decode_graph::begin_capture(&self.storage.stream.library, self.storage.stream.raw, &ticket))?;
        }
        let launched = unsafe { self.enqueue(rows) };
        let captured = unsafe { let captured = crate::shared::decode_graph::end_capture(&self.storage.stream.library, self.storage.stream.raw, &mut ticket); ticket.capture_result(captured) };
        match (launched, captured) {
            (Ok(()), Ok((graph, nodes, width, spans, _))) => {
                if let Err(error) = unsafe {
                    self.graphs.cache_insert(self.weights.layer, self.weights, rows, graph, ticket, nodes as u64, width, spans)
                } {
                    unsafe {
                        self.storage.stream.library.cuda_graph_exec_destroy(graph)?;
                    }
                    return Err(error);
                }
                Ok(())
            }
            (Err(e), Ok((graph, _, _, _, _))) => {
                unsafe {
                    self.storage.stream.library.cuda_graph_exec_destroy(graph)?;
                }
                Err(e)
            }
            (Ok(()), Err(error)) if cuteafd_ffi::is_small_graph(&error) => Ok(()),
            (Err(e), Err(_)) | (Ok(()), Err(e)) => Err(e),
        }
    }
    /// # Safety
    /// Same matching initialized inputs as execute. Captured live row count is fixed.
    pub unsafe fn replay(&mut self, rows: u32) -> Result<IndexQueryOutput<'_>> {
        ensure!(!self.window.is_windowed(), "windowed index query cannot replay");
        self.validate(rows)?;
        let key = self.graph_rows(rows);
        let Some((graph, count)) = self.graphs.cached_launch(self.weights.layer, self.weights, key) else {
            return unsafe { self.execute(rows) };
        };
        ensure!(count == key, "index query capture row count differs");
        let launched = unsafe {
            crate::shared::decode_graph::launch(&self.storage.stream.library, graph, self.storage.stream.raw, self.graphs.launch_tally())
        };
        launched.and(self.synchronize())?;
        self.ready = Some(rows);
        self.output()
    }
    /// # Safety
    /// No external writes race the completed query or this index wave.
    pub unsafe fn execute_attention(
        &mut self,
        query: &AttentionQueryOutput<'_>,
    ) -> Result<IndexQueryOutput<'_>> {
        if self.window.is_windowed() {
            // SAFETY: same input lifetime contract; finish publishes onto a chain
            // or drains outside one, without legacy-stream copies.
            unsafe { self.enqueue_attention(query)?;
                crate::shared::memory::chain::finish(self.storage.stream.library, self.storage.stream.raw)?; }
            self.poll_pending()?;
            return self.output();
        }
        self.ready = None;
        self.origin = None;
        self.tokens.clear();
        let binding = query.binding()?;
        let tokens = query.tokens()?;
        ensure!(
            binding.layer() == self.weights.layer
                && query.layer == self.weights.layer
                && query.rows == tokens.len()
                && query.rows <= self.capacity as usize
                && query.hidden.device_id == self.storage.hidden.buffer.device_id,
            "index query origin differs"
        );
        for (dst, src) in [
            (self.storage.qr.buffer, query.normalized_rank),
            (self.storage.hidden.buffer, query.hidden),
            (self.storage.positions.buffer, query.positions),
        ] {
            self.storage.stream.library.copy_d2d(dst, src, src.bytes)?;
        }
        let rows = query.rows as u32;
        if !super::graph_policy::captures_shape(rows) {
            unsafe { self.execute(rows)?; }
            self.origin = Some(binding);
            self.tokens.extend_from_slice(tokens);
            return self.output();
        }
        if self
            .graphs
            .get_shape(self.weights.layer, self.weights, self.graph_rows(rows))
            .is_none()
        {
            unsafe {
                self.capture(rows)?;
            }
        }
        unsafe {
            self.replay(rows)?;
        }
        self.origin = Some(binding);
        self.tokens.extend_from_slice(tokens);
        self.output()
    }
    /// # Safety
    /// Retain the main query and this wave until polling completes or abort drains.
    pub unsafe fn enqueue_attention(&mut self, query: &AttentionQueryOutput<'_>) -> Result<()> {
        self.validate(query.rows as u32)?;
        let binding = query.binding()?;
        let tokens = query.tokens()?;
        ensure!(query.rows <= self.capacity as usize && query.rows == tokens.len()
            && binding.layer() == self.weights.layer && query.layer == self.weights.layer
            && query.hidden.device_id == self.storage.hidden.buffer.device_id, "queued index origin differs");
        self.tokens.extend_from_slice(tokens);
        let rows = query.rows as u32;
        let graph = if self.window.is_windowed() { None } else { self.graphs.cached_launch(self.weights.layer, self.weights, self.graph_rows(rows)) };
        self.pending = Some((rows, binding, !self.window.is_windowed() && graph.is_none() && super::graph_policy::captures_shape(rows)
            && !crate::shared::decode_graph::census::eager("layer_row")));
        let result = (|| -> Result<()> { unsafe {
            crate::shared::memory::chain::join(self.storage.stream.library, self.storage.stream.raw)?;
            self.acquire_scratch()?;
            for (dst, src) in [(self.storage.qr.buffer, query.normalized_rank),
                (self.storage.hidden.buffer, query.hidden), (self.storage.positions.buffer, query.positions)] {
                self.storage.stream.library.copy_d2d_async(dst, src, src.bytes, self.storage.stream.raw)?;
            }
            if crate::shared::decode_graph::census::dispatch(self.storage.stream.library, self.storage.stream.raw, c"layer_row",
                rows as usize, graph.map(|(raw,_)|raw), || self.enqueue(rows))? { self.graphs.record_launch(); }
            Ok(())
        }})();
        if result.is_err() { self.abort_pending()?; }
        result
    }
    pub fn poll_pending(&mut self) -> Result<bool> {
        let result = (|| -> Result<bool> {
            let (rows, binding, capture) = self.pending.context("no pending index query")?;
            let chained = crate::shared::memory::chain::active();
            if !chained && !unsafe { self.storage.stream.library.cuda_stream_query(self.storage.stream.raw)? } { return Ok(false); }
            if capture {
                // The cold shape already ran eagerly (enqueue_query): record
                // the graph for later calls without launching it again
                // (hunt C #3; as the window and attention query do).
                unsafe { self.capture_ready(self.graph_rows(rows))?; }
                self.pending.as_mut().unwrap().2 = false;
            }
            if chained { unsafe { crate::shared::memory::chain::finish(self.storage.stream.library, self.storage.stream.raw)?; } }
            self.pending = None;
            self.ready = Some(rows);
            self.origin = Some(binding);
            Ok(true)
        })();
        if result.is_err() { self.abort_pending()?; }
        result
    }
    pub fn abort_pending(&mut self) -> Result<()> {
        if self.pending.is_some() { self.synchronize()?; }
        self.pending = None; self.ready = None; self.origin = None; self.tokens.clear();
        Ok(())
    }
    pub fn output(&self) -> Result<IndexQueryOutput<'_>> {
        let rows = self.ready.context("index query output unpublished")? as usize;
        let sized = |mut b: CuteafdDeviceBuffer, n: usize| {
            b.bytes = rows * n;
            b
        };
        Ok(IndexQueryOutput {
            origin: self.origin,
            tokens: &self.tokens,
            layer: self.weights.layer,
            packed: sized(self.storage.packed.buffer, 2048),
            scales: sized(self.storage.scales.buffer, 128),
            head_weights: sized(self.storage.head_weights.buffer, 64),
            _owner: PhantomData,
        })
    }
    pub fn clear_graph(&mut self) -> Result<()> {
        self.ready = None;
        self.origin = None;
        self.tokens.clear();
        self.synchronize()?;
        unsafe { self.graphs.remove(self.weights.layer) }
    }
}
impl Drop for IndexQueryWave<'_, '_> {
    fn drop(&mut self) {
        if let Err(error) = self
            .synchronize()
            .and_then(|_| unsafe { self.graphs.clear() })
        {
            crate::shared::decode_graph::fatal_drain(Err(error), "index query");
        }
    }
}

#[cfg(test)]
mod reuse_tests {
    use super::*;
    fn download(library: &NativeLibrary, buffer: CuteafdDeviceBuffer) -> Result<Vec<u8>> {
        let mut bytes = vec![0; buffer.bytes];
        library.copy_d2h_quiescent(&mut bytes, buffer)?;
        Ok(bytes)
    }
    /// Bucketed decode graphs (FP8 plan, cuBLASLt projection, prepare): a rung's
    /// graph replayed for a smaller live count is bit-identical on the live rows
    /// to an exact-row eager run, with poisoned padded input rows.
    #[test]
    fn bucketed_index_query_graphs_match_exact_rows_bitwise() -> Result<()> {
        let Some(path) = std::env::var_os("CUTEAFD_INDEX_REUSE_LIBRARY") else {
            eprintln!("skip bucketed index query GPU test: CUTEAFD_INDEX_REUSE_LIBRARY unset");
            return Ok(());
        };
        let model = std::env::var_os("CUTEAFD_INDEX_REUSE_MODEL").context("CUTEAFD_INDEX_REUSE_MODEL required")?;
        let library = unsafe { NativeLibrary::load(path)? };
        let catalog = cuteafd_loader_placement::read_official_v41_catalog(std::path::Path::new(&model))?;
        let capacity = crate::families::deepseek_v41::graph_policy::max_decode_rows();
        let mut compared = 0;
        for layer in [2, 24] {
            let weight = IndexQueryWeights::load(&library, &catalog, layer, 5_739_520, 1024 * 1024)?;
            let _buckets = crate::families::deepseek_v41::graph_policy::buckets_for_test(true);
            let mut bucketed = weight.wave(capacity, IndexQueryWave::device_bytes(&library, capacity)?)?;
            bucketed.visit_graph_banks(&mut |device, name, spans, bank| bank.attach(&library, device, 8 << 30,
                crate::shared::decode_graph::device::Site { name,
                    cycle: crate::shared::decode_graph::device::Cycle::Other,
                    preference: crate::shared::decode_graph::device::Preference::Capture,
                    bootstrap: 2 << 20, basis: crate::shared::decode_graph::device::Basis::Bytes,
                    spans_devices: spans }))?;
            for pass in 0..2usize {
                for rows in [1u32, 2, 5, 15, 16, 17, 40, 48, 49, capacity] {
                    let bucket = crate::families::deepseek_v41::graph_policy::graph_rows(rows, capacity);
                    let mut fresh = weight.wave(rows, IndexQueryWave::device_bytes(&library, rows)?)?;
                    for (a, b, width) in [(fresh.query_rank(), bucketed.query_rank(), 1280),
                        (fresh.hidden(), bucketed.hidden(), 5120)] {
                        library.copy_h2d(b, &vec![0x7fu8; capacity as usize * width * 2])?;
                        let bytes: Vec<u8> = (0..rows as usize * width).flat_map(|i| {
                            let x = (((i * 13 + layer + pass * 7) % 211) as f32 - 105.0) / 256.0;
                            ((x.to_bits() >> 16) as u16).to_ne_bytes()
                        }).collect();
                        library.copy_h2d(a, &bytes)?;
                        library.copy_h2d(b, &bytes)?;
                    }
                    let positions: Vec<u8> = (0..rows as u64).flat_map(|i| (i + 4096 * pass as u64).to_ne_bytes()).collect();
                    library.copy_h2d(fresh.positions(), &positions)?;
                    library.copy_h2d(bucketed.positions(), &positions)?;
                    if bucketed.graphs.get_shape(weight.layer, &weight, bucket).is_none() {
                        unsafe { bucketed.capture(rows)?; }
                    }
                    assert!(bucket == rows || bucketed.graphs.get_shape(weight.layer, &weight, rows).is_none());
                    let expected = unsafe { fresh.execute(rows)? };
                    let actual = unsafe { bucketed.replay(rows)? };
                    assert_eq!(actual.packed.bytes, rows as usize * 2048);
                    for (a, b) in [(expected.packed, actual.packed), (expected.scales, actual.scales),
                        (expected.head_weights, actual.head_weights)] {
                        assert_eq!(download(&library, a)?, download(&library, b)?,
                            "layer={layer} rows={rows} bucket={bucket} pass={pass}");
                    }
                    compared += 1;
                }
            }
        }
        eprintln!("PASS {compared} bucketed index-query replays bit-identical to exact-row eager output");
        Ok(())
    }

    #[test]
    fn real_index_queries_rebind_like_fresh_owners() -> Result<()> {
        let Some(path) = std::env::var_os("CUTEAFD_INDEX_REUSE_LIBRARY") else {
            eprintln!("skip index reuse GPU test: CUTEAFD_INDEX_REUSE_LIBRARY unset");
            return Ok(());
        };
        let model = std::env::var_os("CUTEAFD_INDEX_REUSE_MODEL")
            .context("CUTEAFD_INDEX_REUSE_MODEL required")?;
        let library = unsafe { NativeLibrary::load(path)? };
        let catalog = cuteafd_loader_placement::read_official_v41_catalog(std::path::Path::new(&model),
        )?;
        let weights = [2, 8, 14, 20, 24, 28, 32, 36]
            .into_iter()
            .map(|layer| IndexQueryWeights::load(&library, &catalog, layer, 5_739_520, 1024 * 1024))
            .collect::<Result<Vec<_>>>()?;
        let budget = IndexQueryWave::device_bytes(&library, 4096)?;
        let mut reused = weights[0].wave(4096, budget)?;
        reused.visit_graph_banks(&mut |device, name, spans, bank| bank.attach(&library, device, 8 << 30,
            crate::shared::decode_graph::device::Site { name,
                cycle: crate::shared::decode_graph::device::Cycle::Other,
                preference: crate::shared::decode_graph::device::Preference::Capture,
                bootstrap: 2 << 20, basis: crate::shared::decode_graph::device::Basis::Bytes,
                spans_devices: spans }))?;
        let pointers = [
            reused.query_rank().ptr,
            reused.hidden().ptr,
            reused.positions().ptr,
        ];
        let mut comparisons = 0;
        for rows in [1u32, 80, 4096] {
            for cycle in 0..2usize {
                for (index, weight) in weights.iter().enumerate() {
                    let mut fresh = weight.wave(4096, budget)?;
                    reused.rebind(weight)?;
                    assert!(reused.output().is_err());
                    assert_eq!(
                        pointers,
                        [
                            reused.query_rank().ptr,
                            reused.hidden().ptr,
                            reused.positions().ptr
                        ]
                    );
                    for (a, b, width) in [
                        (fresh.query_rank(), reused.query_rank(), 1280),
                        (fresh.hidden(), reused.hidden(), 5120),
                    ] {
                        let bytes = (0..rows as usize * width)
                            .flat_map(|i| {
                                let x = (((i * 17 + index * 31 + cycle * 13) % 257) as f32 - 128.0)
                                    / 256.0;
                                ((x.to_bits() >> 16) as u16).to_ne_bytes()
                            })
                            .collect::<Vec<_>>();
                        library.copy_h2d(a, &bytes)?;
                        library.copy_h2d(b, &bytes)?;
                    }
                    let positions = (0..rows as u64)
                        .flat_map(|i| (i + 8192 * cycle as u64).to_ne_bytes())
                        .collect::<Vec<_>>();
                    library.copy_h2d(fresh.positions(), &positions)?;
                    library.copy_h2d(reused.positions(), &positions)?;
                    let previous = reused.graphs.get(weight.layer, weight);
                    if previous.is_none_or(|(_, n)| n != rows) {
                        reused.clear_graph()?;
                        unsafe {
                            reused.capture(rows)?;
                        }
                    }
                    let handle = reused.graphs.get(weight.layer, weight).unwrap().0;
                    if cycle == 1 {
                        assert_eq!(Some((handle, rows)), previous);
                    }
                    let expected = unsafe { fresh.execute(rows)? };
                    let actual = unsafe { reused.replay(rows)? };
                    for (a, b) in [
                        (expected.packed, actual.packed),
                        (expected.scales, actual.scales),
                        (expected.head_weights, actual.head_weights),
                    ] {
                        assert_eq!(
                            download(&library, a)?,
                            download(&library, b)?,
                            "index layer={} rows={rows} cycle={cycle}",
                            weight.layer
                        );
                    }
                    let head = download(&library, actual.head_weights)?;
                    assert!(head
                        .chunks_exact(4)
                        .all(|b| f32::from_ne_bytes(b.try_into().unwrap()).is_finite()));
                    comparisons += 1;
                }
            }
        }
        assert!(unsafe { reused.replay(0) }.is_err());
        assert!(reused.output().is_err());
        reused.rebind(&weights[0])?;
        unsafe {
            reused.replay(4096)?;
        }
        assert_eq!(comparisons, 48);
        eprintln!("PASS 48 real index-query fresh/rebound comparisons, all eight layers, rows 1/80/4096, changed inputs, cached handles and invalid-row recovery");
        Ok(())
    }
}

#[cfg(test)]
impl IndexQueryWeights<'_> {
    pub fn visit(&self, prefix: &str, f: &mut dyn FnMut(String, cuteafd_ffi::CuteafdDeviceBuffer)) {
        self.tensors.visit(prefix, f);
        match &self.backend {
            IndexQueryWeightsBackend::Fp8 { scales } => f(format!("{prefix}packed_scale"), scales.buffer),
            IndexQueryWeightsBackend::Trellis { wq_b, .. } => {
                f(format!("{prefix}wq_b.trellis"), wq_b.payload.buffer);
                f(format!("{prefix}wq_b.suh"), wq_b.suh.buffer);
                f(format!("{prefix}wq_b.svh"), wq_b.svh.buffer);
            }
        }
    }
}
