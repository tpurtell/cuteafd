//! Native engram projection carriers and fused residual gate ownership.
use super::EngramDeviceView;
use std::rc::Rc;
use crate::shared::memory::{chain, device::Device, row_window::{RowWindow, ScratchGuard, MAX_RESERVE_ROWS}};
use crate::shared::memory::{DeviceAllocation, LoadStream};
use crate::shared::dense_trellis::{CoreWeights, Projection, ProjectionLayout, ProjectionScratch};
use crate::families::deepseek_v41::v41_core_matrix::Step;
use crate::families::deepseek_v41::v41_tensors::NativeRtxTensors;
use crate::families::deepseek_v41::v41_trellis_core;
use crate::shared::decode_graph::{CacheAttached, RowGraphs};
use anyhow::{ensure, Context, Result};
use cuteafd_core::memory_layout::ArenaTag;
use cuteafd_ffi::dense_trellis::TrellisDType;
use cuteafd_ffi::programs::Programs;
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary, V41Fp8Plan};
use crate::families::deepseek_v41::v41_core_matrix::fitq_decode;
use cuteafd_loader_placement::formats::trellis_core::{CoreSplit, CoreWeightLayout};
use cuteafd_loader_placement::OfficialV41Catalog;
#[cfg(test)]
thread_local! {
    static SKIP_ACQUIRE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

enum EngramWkvBackend<'a> {
    Fp8 {
        packed_scales: DeviceAllocation<'a>,
    },
    Trellis {
        programs: &'a Programs<'a>,
        wkv: CoreWeights<'a>,
    },
    #[cfg(test)]
    TrellisBudgetOnly(CoreWeightLayout),
}

pub struct EngramLayerWeights<'a> {
    tensors: NativeRtxTensors<'a>,
    backend: EngramWkvBackend<'a>,
    library: &'a NativeLibrary,
    layer_index: usize,
    names: [String; 4],
}
impl<'a> EngramLayerWeights<'a> {
    fn is_wkv_trellis(catalog: &OfficialV41Catalog, layer_index: usize) -> Result<bool> {
        let layer = *cuteafd_core::ENGRAM_LAYERS
            .get(layer_index)
            .context("invalid engram layer index")?;
        Ok(v41_trellis_core::has_module(
            catalog,
            &format!("layers.{layer}.engram.wkv"),
        ))
    }
    fn device_id(&self) -> Result<i32> {
        Ok(self.tensors.get(&self.names[2])?.device_id)
    }
    fn trellis_layout(&self) -> Option<CoreWeightLayout> {
        match &self.backend {
            EngramWkvBackend::Trellis { wkv, .. } => {
                let layer = cuteafd_core::ENGRAM_LAYERS[self.layer_index];
                Some(CoreWeightLayout {
                    stem: format!("layers.{layer}.engram.wkv"),
                    side: wkv.side,
                    rank: 0,
                    ranks: 1,
                    shape: wkv.shape,
                    bytes: v41_trellis_core::weights_bytes(wkv),
                    bits: wkv.bits,
                    codebook: wkv.codebook,
                })
            }
            #[cfg(test)]
            EngramWkvBackend::TrellisBudgetOnly(layout) => Some(layout.clone()),
            EngramWkvBackend::Fp8 { .. } => None,
        }
    }
    #[cfg(test)]
    pub(super) fn mock_fitq2_for_budget_test(
        library: &'a NativeLibrary,
        layer_index: usize,
        bits: usize,
    ) -> Self {
        use cuteafd_loader_io::formats::{dense_trellis::TrellisSide, exl3_storage::Exl3Codebook};
        let layer = cuteafd_core::ENGRAM_LAYERS[layer_index];
        let names = ["wkv.weight", "wkv.scale", "q_weight", "k_weight"]
            .map(|suffix| format!("layers.{layer}.engram.{suffix}"));
        let layout = CoreWeightLayout {
            stem: format!("layers.{layer}.engram.wkv"),
            side: TrellisSide::Output,
            rank: 0,
            ranks: 1,
            shape: [25600, 6144],
            bytes: 0,
            bits,
            codebook: Exl3Codebook::FitqF32,
        };
        Self {
            tensors: NativeRtxTensors::empty_for_tests(),
            backend: EngramWkvBackend::TrellisBudgetOnly(layout),
            library,
            layer_index,
            names,
        }
    }
    pub fn inventory(&self, inventory: &mut crate::shared::memory::receipts::Inventory<'_>) -> Result<()> {
        self.tensors.inventory(inventory)?;
        match &self.backend {
            EngramWkvBackend::Fp8 { packed_scales } => packed_scales.inventory(
                inventory,
                &crate::families::deepseek_v41::weight_layout::packed_scale_name(&self.names[0]),
            ),
            EngramWkvBackend::Trellis { wkv, .. } => {
                let layer = cuteafd_core::ENGRAM_LAYERS[self.layer_index];
                v41_trellis_core::weights_inventory(
                    wkv,
                    &format!("layers.{layer}.engram.wkv"),
                    inventory,
                )
            }
            #[cfg(test)]
            EngramWkvBackend::TrellisBudgetOnly(_) => Ok(()),
        }
    }
    pub fn device_bytes(library: &NativeLibrary, catalog: &OfficialV41Catalog, layer_index: usize) -> Result<usize> {
        let layer = *cuteafd_core::ENGRAM_LAYERS.get(layer_index).context("invalid engram layer index")?;
        let names = ["wkv.weight", "wkv.scale", "q_weight", "k_weight"]
            .map(|suffix| format!("layers.{layer}.engram.{suffix}"));
        if Self::is_wkv_trellis(catalog, layer_index)? {
            let norms = NativeRtxTensors::plan(catalog, &names[2..4])?;
            let wkv = v41_trellis_core::module_bytes_from_catalog(
                catalog,
                &format!("layers.{layer}.engram.wkv"),
                CoreSplit::Whole,
                0,
                1,
            )?;
            return norms.checked_add(wkv).context("FITQ 2.0 engram resident budget overflow");
        }
        NativeRtxTensors::plan(catalog, &names)?
            .checked_add(library.v41_fp8_kernel(16)?.info().packed_weight_scale_bytes as usize)
            .context("engram resident budget overflow")
    }
    #[cfg(test)]
    pub fn load(
        library: &'a NativeLibrary,
        catalog: &OfficialV41Catalog,
        layer_index: usize,
        device_budget: usize,
        staging_bytes: usize,
    ) -> Result<Self> {
        Self::load_in(library, catalog, layer_index, device_budget, staging_bytes, None)
    }
    pub fn load_in(
        library: &'a NativeLibrary,
        catalog: &OfficialV41Catalog,
        layer_index: usize,
        device_budget: usize,
        staging_bytes: usize,
        arena: Option<&crate::shared::memory::weight_arena::DeviceWeightArena<'a>>,
    ) -> Result<Self> {
        Self::load_in_with_programs(library, catalog, layer_index, device_budget, staging_bytes, arena, None)
    }
    pub fn load_in_with_programs(
        library: &'a NativeLibrary,
        catalog: &OfficialV41Catalog,
        layer_index: usize,
        device_budget: usize,
        staging_bytes: usize,
        arena: Option<&crate::shared::memory::weight_arena::DeviceWeightArena<'a>>,
        programs: Option<&'a Programs<'a>>,
    ) -> Result<Self> {
        let layer = *cuteafd_core::ENGRAM_LAYERS
            .get(layer_index)
            .context("invalid engram layer index")?;
        let names = ["wkv.weight", "wkv.scale", "q_weight", "k_weight"]
            .map(|suffix| format!("layers.{layer}.engram.{suffix}"));
        if Self::is_wkv_trellis(catalog, layer_index)? {
            let programs = programs.context("V4.1 FITQ 2.0 engram.wkv requires dense-trellis Programs")?;
            let required = Self::device_bytes(library, catalog, layer_index)?;
            ensure!(required <= device_budget, "FITQ 2.0 engram weights exceed device budget");
            let tensors = NativeRtxTensors::load_in(
                library, catalog, &names[2..4], device_budget, staging_bytes, arena,
            )?;
            let device = Device { library, id: library.cuda_get_device()? };
            let wkv = v41_trellis_core::load_module_in(
                device,
                catalog,
                &format!("layers.{layer}.engram.wkv"),
                CoreSplit::Whole,
                0,
                1,
                arena,
                ArenaTag::weights("v41/target"),
            )?;
            ensure!(
                wkv.shape == [25600, 6144],
                "layers.{layer}.engram.wkv FITQ 2.0 shape differs: {:?}",
                wkv.shape
            );
            return Ok(Self {
                tensors,
                backend: EngramWkvBackend::Trellis { programs, wkv },
                library,
                layer_index,
                names,
            });
        }
        let kernel = library.v41_fp8_kernel(16)?;
        let packed_bytes = usize::try_from(kernel.info().packed_weight_scale_bytes)?;
        let required = NativeRtxTensors::plan(catalog, &names)?
            .checked_add(packed_bytes)
            .context("engram resident budget overflow")?;
        ensure!(
            required <= device_budget,
            "engram weights and packed scales exceed device budget"
        );
        let tensors = NativeRtxTensors::load_in(
            library, catalog, &names, device_budget - packed_bytes, staging_bytes, arena,
        )?;
        let packed_scales = crate::families::deepseek_v41::weight_layout::allocation(
            library, arena,
            &crate::families::deepseek_v41::weight_layout::packed_scale_name(&names[0]),
            packed_bytes,
        )?;
        let stream = LoadStream {
            library,
            raw: library.cuda_stream_create()?,
        };
        unsafe {
            crate::shared::experts::rtx::dense::v41_pack_scales(&kernel, tensors.get(&names[1])?, packed_scales.buffer, stream.raw)?;
            library.cuda_stream_synchronize(stream.raw)?;
        }
        Ok(Self {
            tensors,
            backend: EngramWkvBackend::Fp8 { packed_scales },
            library,
            layer_index,
            names,
        })
    }
    pub fn resident_bytes(&self) -> usize {
        self.tensors.resident_bytes()
            + match &self.backend {
                EngramWkvBackend::Fp8 { packed_scales } => packed_scales.buffer.bytes,
                EngramWkvBackend::Trellis { wkv, .. } => v41_trellis_core::weights_bytes(wkv),
                #[cfg(test)]
                EngramWkvBackend::TrellisBudgetOnly(layout) => layout.bytes,
            }
    }
}

enum EngramGateBackend<'a> {
    Fp8 {
        kernel: V41Fp8Plan<'a>,
        scratch: DeviceAllocation<'a>,
        alpha: DeviceAllocation<'a>,
    },
    Trellis {
        projection: Projection<'a>,
        scratch: ProjectionScratch<'a>,
        step: Step,
    },
}

/// Unit-cap gate scratch: residual/embeddings/mask, projected, GEMM workspace
/// and alpha are consumed on the gate stream within the input hook. Output is
/// guarded scratch: the block copies it on its attention stream in that hook.
/// Release after that reader joins. Weight bindings/graphs/ready are per slot.
pub struct EngramGateStorage<'a> {
    stream: LoadStream<'a>,
    guard: ScratchGuard<'a>,
    output: DeviceAllocation<'a>,
    residual: DeviceAllocation<'a>,
    embeddings: DeviceAllocation<'a>,
    text_mask: DeviceAllocation<'a>,
    projected: DeviceAllocation<'a>,
    backend: EngramGateBackend<'a>,
    rows: usize,
    unit: usize,
}
impl Drop for EngramGateStorage<'_> {
    fn drop(&mut self) {
        // SAFETY: owned stream; all scratch users precede its drain.
        crate::shared::decode_graph::fatal_drain(unsafe {
            self.stream.library.cuda_stream_synchronize(self.stream.raw)
        }, "Engram gate storage");
    }
}
pub struct EngramGate<'weights, 'library> {
    storage: Rc<EngramGateStorage<'library>>,
    window: RowWindow,
    graphs: RowGraphs<'library>,
    weights: &'weights EngramLayerWeights<'library>,
    capacity: usize,
    ready_rows: Option<usize>,
}
impl<'weights, 'library> EngramGate<'weights, 'library> {
    pub fn visit_graph_banks(&mut self, f: &mut dyn FnMut(i32, &'static str, bool, &mut dyn CacheAttached) -> Result<()>) -> Result<()> {
        f(self.storage.output.buffer.device_id, "v41.engram.gate", false, &mut self.graphs)
    }

    pub fn layer(&self) -> usize {
        cuteafd_core::ENGRAM_LAYERS[self.weights.layer_index] as usize
    }
    /// # Safety
    /// Same input ownership and row-order contract as execute. Captures only
    /// this gate's owned buffers and retains the finite decode shape set.
    pub unsafe fn execute_captured(
        &mut self,
        residual: CuteafdDeviceBuffer,
        gathered: &EngramDeviceView,
    ) -> Result<CuteafdDeviceBuffer> {
        self.ready_rows = None;
        if self.window.is_windowed() || !crate::families::deepseek_v41::graph_policy::captures_shape(gathered.rows as u32) {
            return unsafe { self.execute(residual, gathered) };
        }
        if self.graphs.get(self.graph_rows(gathered.rows)).is_none() {
            unsafe { self.capture(residual, gathered)?; }
        }
        unsafe { self.replay(residual, gathered) }
    }
    pub fn device_bytes(library: &NativeLibrary, capacity: usize) -> Result<usize> {
        ensure!(capacity > 0 && capacity <= 4096, "invalid engram gate capacity");
        let scratch = library.v41_fp8_matrix_plan(capacity as u32, 6144, 25600)?.info().scratch_bytes as usize;
        Ok(cuteafd_loader_deepseek::serving_capacity::v41_workspace::engram(capacity, scratch)?.bytes())
    }
    pub fn device_bytes_for(weights: &EngramLayerWeights<'_>, capacity: usize, step: Step) -> Result<usize> {
        ensure!(capacity > 0 && capacity <= 4096, "invalid engram gate capacity");
        if let Some(layout) = weights.trellis_layout() {
            let scratch = fitq_decode().merged_scratch(&[&layout], capacity, step)?
                .packed_rotated_first_bytes()?;
            return Ok(cuteafd_loader_deepseek::serving_capacity::v41_workspace::engram(capacity, scratch)?.bytes());
        }
        Self::device_bytes(weights.library, capacity)
    }
    pub fn new(
        weights: &'weights EngramLayerWeights<'library>,
        capacity: usize,
        device_budget: usize,
    ) -> Result<Self> {
        ensure!(
            Self::device_bytes_for(weights, capacity, Step::Decode)? <= device_budget,
            "engram execution exceeds device budget"
        );
        Self::on_storage(weights, Self::storage_for(weights, capacity, capacity, Step::Decode)?)
    }
    pub fn storage(library: &'library NativeLibrary, rows: usize, unit: usize)
        -> Result<Rc<EngramGateStorage<'library>>> {
        ensure!((1..=MAX_RESERVE_ROWS).contains(&rows) && (1..=4096).contains(&unit)
            && unit <= rows, "invalid Engram gate storage dimensions");
        let kernel = library.v41_fp8_matrix_plan(unit as u32, 6144, 25600)?;
        let scratch_bytes = kernel.info().scratch_bytes as usize;
        let arena = crate::shared::memory::weight_arena::workspace_arena(library,
            cuteafd_loader_deepseek::serving_capacity::v41_workspace::engram(unit, scratch_bytes)?,
            cuteafd_core::memory_layout::ArenaTag::workspace("v41/engram-layer"))?;
        let plane = |name| -> Result<_> {
            let bytes = arena.layout().view(name).context("Engram plane")?.bytes();
            Ok(DeviceAllocation::from_allocation(arena.view(name, bytes)?))
        };
        let scratch = plane("scratch")?;
        let alpha = plane("alpha")?;
        let stream = LoadStream { library, raw: library.cuda_stream_create()? };
        // SAFETY: workspace is owned by storage and initialization drains here.
        unsafe {
            kernel.initialize_scratch(scratch.buffer, alpha.buffer, stream.raw)?;
            library.cuda_stream_synchronize(stream.raw)?;
        }
        Ok(Rc::new(EngramGateStorage {
            stream,
            guard: ScratchGuard::new(library, &[library.cuda_get_device()?])?,
            output: plane("output")?,
            residual: plane("residual")?,
            embeddings: plane("embeddings")?,
            text_mask: plane("text_mask")?,
            projected: plane("projected")?,
            backend: EngramGateBackend::Fp8 { kernel, scratch, alpha },
            rows,
            unit,
        }))
    }
    pub fn storage_for(
        weights: &EngramLayerWeights<'library>,
        rows: usize,
        unit: usize,
        step: Step,
    ) -> Result<Rc<EngramGateStorage<'library>>> {
        let EngramWkvBackend::Trellis { programs, wkv } = &weights.backend else {
            return Self::storage(weights.library, rows, unit);
        };
        ensure!(
            (1..=MAX_RESERVE_ROWS).contains(&rows) && (1..=4096).contains(&unit) && unit <= rows,
            "invalid Engram gate storage dimensions"
        );
        let library = weights.library;
        let layout = weights.trellis_layout().context("missing FITQ 2.0 engram layout")?;
        let merged = fitq_decode().merged_scratch(&[&layout], unit, step)?;
        let scratch_bytes = merged.packed_rotated_first_bytes()?;
        let arena = crate::shared::memory::weight_arena::workspace_arena(
            library,
            cuteafd_loader_deepseek::serving_capacity::v41_workspace::engram(unit, scratch_bytes)?,
            ArenaTag::workspace("v41/engram-layer"),
        )?;
        let plane = |name| -> Result<_> {
            let bytes = arena.layout().view(name).context("Engram plane")?.bytes();
            Ok(DeviceAllocation::from_allocation(arena.view(name, bytes)?))
        };
        let device = Device { library, id: library.cuda_get_device()? };
        let scratch_alloc = arena.view("scratch", scratch_bytes)?;
        let scratch = ProjectionLayout { extents: merged.extents, rows: merged.rows }
            .bind_packed_aligned_64k(device, scratch_alloc)?;
        let projection = v41_trellis_core::load_projection(device, programs, wkv, merged.rows, TrellisDType::Bf16,
            scratch.buffers.get("a8").map(|b| b.bytes), scratch.buffers.get("a8_decode").map(|b| b.bytes))?;
        Ok(Rc::new(EngramGateStorage {
            stream: LoadStream { library, raw: library.cuda_stream_create()? },
            guard: ScratchGuard::new(library, &[device.id])?,
            output: plane("output")?,
            residual: plane("residual")?,
            embeddings: plane("embeddings")?,
            text_mask: plane("text_mask")?,
            projected: plane("projected")?,
            backend: EngramGateBackend::Trellis { projection, scratch, step },
            rows,
            unit,
        }))
    }
    pub fn on_storage(weights: &'weights EngramLayerWeights<'library>,
        storage: Rc<EngramGateStorage<'library>>) -> Result<Self> {
        ensure!(weights.device_id()? == storage.output.buffer.device_id,
            "Engram weights and storage devices differ");
        ensure!(
            matches!(
                (&storage.backend, &weights.backend),
                (EngramGateBackend::Fp8 { .. }, EngramWkvBackend::Fp8 { .. })
                    | (EngramGateBackend::Trellis { .. }, EngramWkvBackend::Trellis { .. })
            ),
            "Engram gate storage backend differs from weights"
        );
        Ok(Self { capacity: storage.unit, storage, weights, window: RowWindow::NONE,
            graphs: RowGraphs::new(weights.library, "engram", crate::families::deepseek_v41::graph_policy::max_decode_rows() as usize, "deepseek_v41"), ready_rows: None })
    }
    /// Slot reuse, including all cross-stream readers, is drained by the caller.
    pub fn select_window(&mut self, window: RowWindow) -> Result<()> {
        if let Some(range) = window.range() {
            ensure!(range.start < range.end && range.end <= self.storage.rows
                && range.len() <= self.capacity, "Engram gate window outside storage or unit");
        }
        self.ready_rows = None;
        self.window = window;
        Ok(())
    }
    /// Release after the block copied the output and joined the unit chain.
    pub fn release_scratch(&self) -> Result<()> { self.storage.guard.release() }
    #[cfg(test)]
    pub fn test_writer(&self, skip: bool) -> *mut std::ffi::c_void {
        SKIP_ACQUIRE.with(|value| value.set(skip));
        self.storage.stream.raw
    }
    fn acquire_scratch(&self) -> Result<()> {
        #[cfg(test)]
        if SKIP_ACQUIRE.with(|skip| skip.get()) { return Ok(()); }
        // SAFETY: this storage owns the live writer stream.
        unsafe { self.storage.guard.acquire(self.storage.stream.raw) }
    }
    /// Quantize gathered rows by K32, project with native FP8 weights, then gate.
    ///
    /// # Safety
    /// Residual BF16 [rows,4,5120], gathered BF16 [rows,24,256] and text mask
    /// must belong to this device and remain valid through this call; producer
    /// writes must be complete. Inputs may use their corresponding `inputs()`
    /// destination; otherwise they must not alias owned workspace.
    pub unsafe fn execute(
        &mut self,
        residual: CuteafdDeviceBuffer,
        gathered: &EngramDeviceView,
    ) -> Result<CuteafdDeviceBuffer> {
        self.ready_rows = None;
        let launched = unsafe {
            chain::join(self.weights.library, self.storage.stream.raw)?;
            self.acquire_scratch()?;
            self.enqueue_inputs(residual, gathered)?;
            self.enqueue(gathered.rows)
        };
        if let Err(error) = launched { self.synchronize()?; return Err(error); }
        // SAFETY: the gate output is produced before the chain head is recorded.
        unsafe { chain::finish(self.weights.library, self.storage.stream.raw)?; }
        self.ready_rows = Some(gathered.rows);
        self.output()
    }
    /// Stable input destinations: residual BF16, embeddings BF16, text-mask bytes.
    /// Never free or retain after this owner drops; finish writes before execution.
    pub fn inputs(&self) -> [CuteafdDeviceBuffer; 3] {
        [
            self.storage.residual.buffer,
            self.storage.embeddings.buffer,
            self.storage.text_mask.buffer,
        ]
    }
    unsafe fn stage_inputs(
        &self,
        residual: CuteafdDeviceBuffer,
        gathered: &EngramDeviceView,
    ) -> Result<()> {
        self.synchronize()?;
        // SAFETY: a block handoff may still be queued on its non-blocking
        // attention stream, even for a private decode gate inside a chain.
        unsafe { chain::join(self.weights.library, self.storage.stream.raw)?;
            self.acquire_scratch()?;
            self.enqueue_inputs(residual, gathered)?; }
        self.synchronize()
    }
    unsafe fn enqueue_inputs(&self, residual: CuteafdDeviceBuffer, gathered: &EngramDeviceView) -> Result<()> {
        ensure!(
            gathered.layer_index == self.weights.layer_index,
            "engram gate layer mismatch"
        );
        ensure!(
            gathered.rows > 0 && gathered.rows <= self.capacity && self.window.admits(gathered.rows),
            "engram gate exceeds capacity"
        );
        let sources = [residual, gathered.embeddings, gathered.text_mask];
        let destinations = self.inputs();
        let sizes = [
            gathered.rows * 4 * 5120 * 2,
            gathered.rows * 24 * 512,
            gathered.rows,
        ];
        // Validate all views and cross-copy hazards before enqueuing any work.
        for (index, source) in sources.iter().enumerate() {
            ensure!(
                !source.ptr.is_null() && source.bytes >= sizes[index],
                "engram input is null or too small"
            );
            let start = source.ptr as usize;
            let end = start
                .checked_add(sizes[index])
                .context("engram input extent overflow")?;
            for (slot, destination) in destinations.iter().enumerate() {
                let dst = destination.ptr as usize;
                let dst_end = dst
                    .checked_add(destination.bytes)
                    .context("engram destination extent overflow")?;
                ensure!(
                    (slot == index && start == dst) || end <= dst || start >= dst_end,
                    "engram input overlaps another owned input destination"
                );
            }
        }
        let copies = (|| -> Result<()> {
            for index in 0..3 {
                if sources[index].ptr != destinations[index].ptr {
                    unsafe {
                        self.weights.library.copy_d2d_async(
                            destinations[index],
                            sources[index],
                            sizes[index],
                            self.storage.stream.raw,
                        )?;
                    }
                }
            }
            Ok(())
        })();
        if let Err(error) = copies { self.synchronize()?; return Err(error); }
        Ok(())
    }
    unsafe fn enqueue(&self, rows: usize) -> Result<()> {
        match (&self.storage.backend, &self.weights.backend) {
            (
                EngramGateBackend::Fp8 { kernel, scratch, alpha },
                EngramWkvBackend::Fp8 { packed_scales },
            ) => unsafe {
                kernel.launch(
                    self.storage.embeddings.buffer,
                    self.weights.tensors.get(&self.weights.names[0])?,
                    packed_scales.buffer,
                    scratch.buffer,
                    alpha.buffer,
                    self.storage.projected.buffer,
                    u32::try_from(rows)?,
                    self.storage.stream.raw,
                )?;
            },
            (
                EngramGateBackend::Trellis { projection, scratch, step },
                EngramWkvBackend::Trellis { wkv, .. },
            ) => {
                if *step == Step::Decode {
                    let widest = cuteafd_loader_deepseek::serving_capacity::v41_routes::DECODE_ROWS;
                    for first in (0..rows).step_by(widest) {
                        let count = widest.min(rows - first);
                        let input = crate::shared::prefix::view(
                            self.storage.embeddings.buffer,
                            first * 6144 * 2,
                            count * 6144 * 2,
                        )?;
                        let output = crate::shared::prefix::view(
                            self.storage.projected.buffer,
                            first * 25600 * 2,
                            count * 25600 * 2,
                        )?;
                        if projection.has_a8_decode() {
                            projection.local_a8_decode(count, input, wkv, scratch, output, self.storage.stream.raw)?;
                        } else {
                            projection.local(count, input, wkv, scratch, output, self.storage.stream.raw)?;
                        }
                    }
                } else if projection.has_a8() {
                    projection.local_a8(rows, self.storage.embeddings.buffer, wkv, scratch,
                        self.storage.projected.buffer, self.storage.stream.raw)?;
                } else {
                    projection.local_prefill(
                        rows,
                        self.storage.embeddings.buffer,
                        wkv,
                        scratch,
                        self.storage.projected.buffer,
                        self.storage.stream.raw,
                    )?;
                }
            }
            _ => anyhow::bail!("Engram gate storage and weight backends differ"),
        }
        unsafe {
            self.weights.library.cuda_engram_gate_bf16_async(
                self.storage.residual.buffer,
                self.storage.projected.buffer,
                self.weights.tensors.get(&self.weights.names[2])?,
                self.weights.tensors.get(&self.weights.names[3])?,
                Some(self.storage.text_mask.buffer),
                self.storage.output.buffer,
                i32::try_from(rows)?,
                self.storage.stream.raw,
            )?;
        }
        Ok(())
    }
    /// # Safety
    /// Same initialized-input contract as execute. Captures only owned addresses;
    /// the supplied external views need not remain alive after this call returns.
    pub unsafe fn capture(
        &mut self,
        residual: CuteafdDeviceBuffer,
        gathered: &EngramDeviceView,
    ) -> Result<()> {
        ensure!(!self.window.is_windowed(), "windowed gate cannot capture");
        let key = self.graph_rows(gathered.rows);
        ensure!(self.graphs.get(key).is_none(), "engram graph is already captured");
        unsafe {
            self.execute(residual, gathered)?;
        }
        // Decode graph warmup must drain even inside a device-ordered chain.
        self.synchronize()?;
        unsafe { self.capture_ready(key) }
    }
    /// Graph key for `rows` live rows (its bucket when bucketed decode graphs
    /// are active). Padded rows gate stale rows into this owner's planes; the
    /// residual write-back copies the live rows only.
    fn graph_rows(&self, rows: usize) -> usize {
        crate::families::deepseek_v41::graph_policy::graph_rows(rows as u32, self.capacity as u32) as usize
    }
    pub fn capture_startup(&mut self, rows: &[usize]) -> Result<()> {
        ensure!(self.ready_rows.is_none() && !self.window.is_windowed(), "Engram startup requires an idle owner");
        self.storage.stream.require_complete()?;
        for &row in rows {
            ensure!(row <= self.capacity, "Engram startup row exceeds capacity");
            let capacity = self.capacity as u32;
            crate::families::deepseek_v41::graph_policy::startup_capture(self, row as u32, capacity,
                |this, key| this.graphs.get(key as usize).is_some(), |this, key| {
                    // SAFETY: recording owned gate buffers does not execute kernels,
                    // gather table rows, or publish residuals or request state.
                    unsafe { this.capture_ready(key as usize)?; }
                    crate::shared::decode_graph::device::observe_device(this.storage.stream.library,
                        this.storage.output.buffer.device_id)
                })?;
        }
        Ok(())
    }
    unsafe fn capture_ready(&mut self, rows: usize) -> Result<()> {
        let Some(mut ticket) = self.graphs.cache_ticket(&rows, crate::families::deepseek_v41::graph_policy::pinned_shape(self.storage.output.buffer.device_id, rows as u32), None) else {
            crate::families::deepseek_v41::graph_policy::note_miss(format!("engram_gate rows={rows} layer={}", self.layer()), self.graphs.miss_site(), || "graph cache selected eager".into());
            return Ok(());
        };
        self.ready_rows = None;
        ensure!(!self.window.is_windowed(), "windowed gate cannot capture");
        // SAFETY: recording queues this gate's own work on its stream and runs nothing.
        let captured = unsafe { crate::shared::decode_graph::capture(self.weights.library, self.storage.stream.raw, &mut ticket,
            || self.enqueue(rows)) }?;
        let Some((graph, nodes, width, spans, _)) = captured else { return Ok(()) };
        // SAFETY: this executable has not launched; the containing gate
        // retains its buffers until the completed-step consumer drain.
        if let Err(error) = unsafe { self.graphs.cache_insert(rows, graph, ticket, nodes as u64, width, spans) } {
            // SAFETY: the rejected graph has no queued launches.
            unsafe { self.weights.library.cuda_graph_exec_destroy(graph)?; }
            return Err(error);
        }
        Ok(())
    }
    /// # Safety
    /// Same initialized-input contract as execute; row count must match capture.
    pub unsafe fn replay(
        &mut self,
        residual: CuteafdDeviceBuffer,
        gathered: &EngramDeviceView,
    ) -> Result<CuteafdDeviceBuffer> {
        self.ready_rows = None;
        let rows = gathered.rows;
        ensure!(!self.window.is_windowed(), "windowed gate cannot replay");
        let Some(graph) = self.graphs.cached_launch(self.graph_rows(rows)) else {
            return unsafe { self.execute(residual, gathered) };
        };
        let launched = unsafe {
            self.stage_inputs(residual, gathered)?;
            crate::shared::decode_graph::launch(&self.weights.library, graph, self.storage.stream.raw, self.graphs.launch_tally())
        };
        launched.and(self.synchronize())?;
        self.ready_rows = Some(rows);
        self.output()
    }
    /// # Safety
    /// Retain gathered storage and exclusive residual ownership through completion
    /// or cancellation drain. The final residual copy is queued after the gate.
    pub async unsafe fn execute_into_cooperative(&mut self, residual: CuteafdDeviceBuffer,
        gathered: &EngramDeviceView) -> Result<()> {
        self.ready_rows = None;
        let key = self.graph_rows(gathered.rows);
        let graph = if self.window.is_windowed() { None } else { self.graphs.cached_launch(key) };
        let cold = graph.is_none();
        let launched = (|| unsafe {
            crate::shared::memory::chain::join(self.weights.library, self.storage.stream.raw)?;
            self.acquire_scratch()?;
            self.enqueue_inputs(residual, gathered)?;
            if crate::shared::decode_graph::census::dispatch(self.weights.library, self.storage.stream.raw, c"layer_row",
                gathered.rows, graph, || self.enqueue(gathered.rows))? { self.graphs.record_launch(); }
            Ok(())
        })();
        if let Err(error) = launched { self.synchronize()?; return Err(error); }
        if cold && !self.window.is_windowed() && crate::families::deepseek_v41::graph_policy::captures_shape(gathered.rows as u32)
            && !crate::shared::decode_graph::census::eager("layer_row") {
            // The cold shape already ran eagerly above: record the graph for
            // later calls without a second launch. Eviction is drained at the
            // enclosing completed-step boundary, never inside this segment.
            if let Err(error) = unsafe { self.capture_ready(key) } { self.synchronize()?; return Err(error); }
        }
        let copied = unsafe { self.weights.library.copy_d2d_async(residual, self.storage.output.buffer,
            gathered.rows * 40960, self.storage.stream.raw) };
        if let Err(error) = copied { self.synchronize()?; return Err(error); }
        unsafe { crate::shared::memory::chain::finish_cooperative(&self.storage.stream).await?; }
        self.ready_rows = Some(gathered.rows);
        Ok(())
    }
    #[cfg(test)]
    pub async unsafe fn check_cooperative(&mut self, residual: CuteafdDeviceBuffer,
        gathered: &EngramDeviceView) -> Result<()> {
        use std::{future::Future, task::Poll};
        let lib = self.weights.library;
        let mut residual = residual; residual.bytes = gathered.rows * 40960;
        let read = |buffer: CuteafdDeviceBuffer| -> Result<Vec<u8>> {
            let mut bytes = vec![0; buffer.bytes]; lib.copy_d2h_quiescent(&mut bytes, buffer)?; Ok(bytes)
        };
        let original = read(residual)?;
        let expected = read(unsafe { self.execute_captured(residual, gathered)? })?;
        self.clear_graph()?;
        let cancelled = {
            let mut work = std::pin::pin!(unsafe { self.execute_into_cooperative(residual, gathered) });
            std::future::poll_fn(|cx| Poll::Ready(work.as_mut().poll(cx).is_pending())).await
        };
        if cancelled { assert!(self.output().is_err()); }
        for _ in 0..2 {
            lib.copy_h2d(residual, &original)?;
            unsafe { self.execute_into_cooperative(residual, gathered).await?; }
            assert_eq!(read(residual)?, expected);
        }
        lib.copy_h2d(residual, &original)?;
        eprintln!("PASS queued Engram gate {}: exact gate/residual parity, pending cancellation={cancelled}, reuse", self.layer());
        Ok(())
    }
    pub fn clear_graph(&mut self) -> Result<()> {
        self.ready_rows = None;
        self.synchronize()?;
        // SAFETY: explicit synchronization drains all queued graph/storage uses.
        unsafe { self.graphs.clear() }
    }
    /// Borrowed BF16 residual; never free or retain across reuse/drop.
    pub fn output(&self) -> Result<CuteafdDeviceBuffer> {
        let rows = self
            .ready_rows
            .context("engram gate output is not complete")?;
        let mut output = self.storage.output.buffer;
        output.bytes = rows * 4 * 5120 * 2;
        Ok(output)
    }
    fn synchronize(&self) -> Result<()> {
        unsafe {
            self.weights
                .library
                .cuda_stream_synchronize(self.storage.stream.raw)
        }
    }
}
impl Drop for EngramGate<'_, '_> {
    fn drop(&mut self) {
        if let Err(error) = self.synchronize() {
            crate::shared::decode_graph::fatal_drain(Err(error), "Engram gate");
        }
        // SAFETY: destruction follows the containing stream's drain.
        if let Err(error) = unsafe { self.graphs.clear() } {
            tracing::error!(%error, "destroying native engram graphs");
        }
    }
}

#[cfg(test)]
impl EngramLayerWeights<'_> {
    pub fn visit(&self, prefix: &str, f: &mut dyn FnMut(String, cuteafd_ffi::CuteafdDeviceBuffer)) {
        self.tensors.visit(prefix, f);
        match &self.backend {
            EngramWkvBackend::Fp8 { packed_scales } => {
                f(format!("{prefix}packed_scale"), packed_scales.buffer);
            }
            EngramWkvBackend::Trellis { wkv, .. } => {
                f(format!("{prefix}wkv.trellis"), wkv.payload.buffer);
                f(format!("{prefix}wkv.suh"), wkv.suh.buffer);
                f(format!("{prefix}wkv.svh"), wkv.svh.buffer);
            }
            EngramWkvBackend::TrellisBudgetOnly(_) => {}
        }
    }
}
