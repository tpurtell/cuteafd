//! Device-owned TP2 shared-expert weights and one rank's lane workspace.
use crate::families::deepseek_v41::v41_trellis_core;
use crate::shared::dense_trellis::{CoreWeights, Projection, ProjectionScratch};
use crate::shared::memory::Tag;
use crate::shared::memory::device::{Allocation, Device, Event, PeerTransfer, Stream};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::dense_trellis::TrellisDType;
use cuteafd_ffi::programs::Programs;
use cuteafd_ffi::{CuteafdDeviceBuffer, Bf16Add, V41Fp8Plan, V41SharedSwiGlu};
use cuteafd_loader_placement::formats::trellis_core::CoreSplit;
use cuteafd_loader_placement::OfficialV41Catalog;
use std::rc::Rc;
use cuteafd_core::memory_layout::ArenaTag;

/// The packed weight and scales (or EXL3 trellis planes); raw FP8 scales live
/// until their pack ran (a push lands them and packs at Done), then [`Weights::release_raw_scales`].
enum Matrix<'a> {
    Fp8 {
        weight: Allocation<'a>,
        scales: Allocation<'a>,
        source_scales: Option<Allocation<'a>>,
    },
    Trellis(CoreWeights<'a>),
}

/// Shared TP2 storage. Final outputs are reserve planes read by a later
/// Spark reduction hook. Rank GEMM arenas and peer staging are unit scratch;
/// rank_released orders next writers after both rank readers join. The 1E
/// per-destination released guards remain on the output-add transfer. Launch
/// bookkeeping is shared under the submission mutex and GPU guarded, never
/// presumed idle merely because its Rust future returned under device ordering.
#[cfg(test)]
thread_local! { static SKIP_RANK_ACQUIRE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }
pub struct Storage<'a> {
    execution: tokio::sync::Mutex<Execution<'a>>,
    rows: u32,
    unit: u32,
    layers: usize,
}
impl<'a> Storage<'a> {
    pub fn storage_bytes(library: &cuteafd_ffi::NativeLibrary, rows: u32, unit: u32) -> Result<usize> {
        ensure!(unit > 0 && unit <= 4096 && unit <= rows
            && rows as usize <= crate::shared::memory::row_window::MAX_RESERVE_ROWS, "invalid shared TP2 storage geometry");
        Ok(RankWave::device_bytes(library, unit)? + unit as usize * 10240 + rows as usize * 10240)
    }
    pub fn storage_bytes_for(weights: &Weights<'_>, rows: u32, unit: u32) -> Result<usize> {
        ensure!(unit > 0 && unit <= 4096 && unit <= rows
            && rows as usize <= crate::shared::memory::row_window::MAX_RESERVE_ROWS, "invalid shared TP2 storage geometry");
        Ok(RankWave::device_bytes_for(weights, unit)? + unit as usize * 10240 + rows as usize * 10240)
    }
    /// Price shared TP2 storage directly from `catalog` (trellis packed scratch for EXL3,
    /// FP8 scratch otherwise) before weights are resident, matching [`Self::storage_bytes_for`].
    #[cfg(test)]
    fn storage_bytes_for_catalog(
        library: &cuteafd_ffi::NativeLibrary,
        catalog: &OfficialV41Catalog,
        rows: u32,
        unit: u32,
    ) -> Result<usize> {
        ensure!(unit > 0 && unit <= 4096 && unit <= rows
            && rows as usize <= crate::shared::memory::row_window::MAX_RESERVE_ROWS, "invalid shared TP2 storage geometry");
        Ok(RankWave::device_bytes_for_catalog(library, catalog, unit)? + unit as usize * 10240 + rows as usize * 10240)
    }
    pub fn new(weights: [Rc<Vec<Weights<'a>>>; 2], rows: u32, unit: u32) -> Result<Rc<Self>> {
        let first = weights[0].first().context("shared TP2 weights absent")?;
        Self::storage_bytes_for(first, rows, unit)?;
        let layers = weights[0].len();
        Ok(Rc::new(Self { execution: tokio::sync::Mutex::new(Execution::new(weights, rows, unit)?), rows, unit, layers }))
    }
}
pub struct Wave<'a> {
    storage: Rc<Storage<'a>>,
    window: crate::shared::memory::row_window::RowWindow,
}
impl<'a> Wave<'a> {
    pub fn device_bytes(library: &cuteafd_ffi::NativeLibrary, capacity: u32) -> Result<usize> {
        Storage::storage_bytes(library, capacity, capacity)
    }
    pub fn new(weights: [Rc<Vec<Weights<'a>>>; 2], capacity: u32) -> Result<Self> {
        Ok(Self::on_storage(Storage::new(weights, capacity, capacity)?))
    }
    pub fn on_storage(storage: Rc<Storage<'a>>) -> Self {
        Self { storage, window: crate::shared::memory::row_window::RowWindow::NONE }
    }
    pub fn select_window(&mut self, window: crate::shared::memory::row_window::RowWindow) -> Result<()> {
        if let Some(range) = window.range() {
            ensure!(range.start < range.end && range.end <= self.storage.rows as usize
                && range.len() <= self.storage.unit as usize, "shared TP2 window exceeds reserve/unit");
        }
        self.window = window; Ok(())
    }
    pub fn contains(&self, layer: usize) -> bool { layer < self.storage.layers }
    pub fn release_output(&self, destination: usize) -> Result<()> {
        self.storage.execution.try_lock().context("shared TP2 submission still borrowed")?.release_output(destination)
    }
    pub fn release_scratch(&self) -> Result<()> {
        self.storage.execution.try_lock().context("shared TP2 submission still borrowed")?.rank_released.release()
    }
    /// # Safety
    /// Inputs remain live and immutable until the enclosing chain drains; the
    /// caller consumes the returned plane before reusing this slot's window.
    pub async unsafe fn execute(&mut self, layer: usize, rows: u32, destination: usize,
        inputs: [CuteafdDeviceBuffer; 2], producers: [&Stream<'a>; 2]) -> Result<CuteafdDeviceBuffer> {
        ensure!(self.window.admits(rows as usize), "shared TP2 rows differ from window");
        let mut execution = self.storage.execution.lock().await;
        execution.window = self.window.clone();
        unsafe { execution.execute(layer, rows, destination, inputs, producers).await }
    }
}

/// Complete shared TP2 operation for one lane, with either GPU as destination.
struct Execution<'a> {
    transfers: [PeerTransfer<'a>; 2],
    ready: [Event<'a>; 2],
    staging: [Allocation<'a>; 2],
    output: [Allocation<'a>; 2],
    /// Per destination: the release of `output`'s last reader (the Spark
    /// reduce on another stream), which the next `add` acquires instead of
    /// joining the whole chain head (hunt A 1E).
    released: [crate::shared::memory::row_window::ScratchGuard<'a>; 2],
    ranks: [RankWave<'a>; 2],
    add: Bf16Add<'a>,
    capacity: u32,
    window: crate::shared::memory::row_window::RowWindow,
    rank_released: crate::shared::memory::row_window::ScratchGuard<'a>,
}
impl<'a> Execution<'a> {
    /// The reader of `destination`'s output (the reduce) finished on the
    /// unit's chain: the next `add` there may overwrite it.
    pub fn release_output(&self, destination: usize) -> Result<()> {
        ensure!(destination < 2, "invalid shared TP2 destination");
        self.released[destination].release()
    }
    pub fn contains(&self, layer: usize) -> bool {
        self.ranks.iter().all(|rank| rank.weights.get(layer).is_some_and(|w| w.layer == layer))
    }
    fn new(weights: [Rc<Vec<Weights<'a>>>; 2], rows: u32, capacity: u32) -> Result<Self> {
        ensure!(!weights[0].is_empty() && weights[0].len() == weights[1].len(), "shared TP2 rank layers differ");
        let d0 = weights[0][0].device;
        let d1 = weights[1][0].device;
        ensure!(d0.id == 0 && d1.id == 1 && std::ptr::eq(d0.library, d1.library), "shared TP2 rank devices differ");
        let ranks = [RankWave::new(weights[0].clone(), capacity)?, RankWave::new(weights[1].clone(), capacity)?];
        let bytes = capacity as usize * 5120 * 2;
        Ok(Self {
            transfers: [PeerTransfer::new(d1,d0)?, PeerTransfer::new(d0,d1)?],
            ready: [Event::new(d0)?, Event::new(d1)?],
            staging: [Allocation::new(d0,bytes,Tag::staging("v41/shared-tp2"))?, Allocation::new(d1,bytes,Tag::staging("v41/shared-tp2"))?],
            output: [Allocation::new(d0,rows as usize*10240,Tag::workspace("v41/shared-tp2"))?, Allocation::new(d1,rows as usize*10240,Tag::workspace("v41/shared-tp2"))?],
            released: [crate::shared::memory::row_window::ScratchGuard::new(d0.library, &[0, 1])?,
                crate::shared::memory::row_window::ScratchGuard::new(d0.library, &[0, 1])?],
            ranks, add: d0.library.bf16_add()?, capacity,
            window: crate::shared::memory::row_window::RowWindow::NONE,
            rank_released: crate::shared::memory::row_window::ScratchGuard::new(d0.library, &[0, 1])?,
        })
    }
    /// # Safety
    /// Inputs are produced on the supplied streams and remain unchanged through
    /// completion. Each lane owns a separate Wave. Returned output remains valid
    /// only until the next execute or destruction of this owner.
    pub async unsafe fn execute(&mut self, layer: usize, rows: u32, destination: usize,
        inputs: [CuteafdDeviceBuffer; 2], producers: [&Stream<'a>; 2]) -> Result<CuteafdDeviceBuffer> {
        ensure!(destination < 2 && rows > 0 && rows <= self.capacity, "invalid shared TP2 destination/rows");
        struct Drain<'s, 'a> { ranks: &'s mut [RankWave<'a>; 2], complete: bool }
        impl Drop for Drain<'_, '_> {
            fn drop(&mut self) {
                if !self.complete {
                    for rank in self.ranks.iter() {
                        rank.stream.drain_or_abort("shared TP2 rank");
                    }
                }
            }
        }
        #[cfg(test)]
        let skip = SKIP_RANK_ACQUIRE.with(|s|s.get());
        #[cfg(not(test))]
        let skip = false;
        if !skip { for rank in &self.ranks {
            rank.stream.device.run(|| unsafe { self.rank_released.acquire(rank.stream.raw) })?;
        }}
        let mut drain = Drain { ranks: &mut self.ranks, complete: false };
        for rank in 0..2 {
            unsafe { drain.ranks[rank].enqueue(layer, rows, inputs[rank], producers[rank])?; }
        }
        let local = &drain.ranks[destination];
        let remote = &drain.ranks[1-destination];
        if !crate::shared::memory::chain::deferred() {
            remote.stream.wait().await?;
        }
        self.ready[destination].record(&local.stream)?;
        let ready = &self.ready[destination];
        let output = &self.output[destination];
        let output_buffer = self.window.apply(output.buffer, 10240);
        let add = &self.add;
        let count = rows as usize * 5120;
        unsafe { self.transfers[destination].copy_then_ordered(&remote.output, &mut self.staging[destination],
            &remote.stream, count*2, Some(&self.released[destination]), |peer, stream| {
                output.device.library.cuda_stream_wait_event(stream, ready.raw)?;
                add.launch(local.output.buffer, peer, output_buffer, count, stream)
            }).await?; }
        drain.complete = true;
        self.rank_released.release()?;
        let mut result = output_buffer;
        result.bytes = count*2;
        Ok(result)
    }
}

pub struct Weights<'a> {
    device: Device<'a>,
    layer: usize,
    programs: Option<&'a Programs<'a>>,
    matrices: [Matrix<'a>; 3],
}
impl<'a> Weights<'a> {
    pub fn inventory(&self, inventory: &mut crate::shared::memory::receipts::Inventory<'_>) -> Result<()> {
        for (stem, matrix) in ["w1", "w3", "w2"].into_iter().zip(&self.matrices) {
            match matrix {
                Matrix::Fp8 { weight, scales, source_scales } => {
                    let name = format!("gpu{}.layers.{}.ffn.shared_experts.{stem}.weight", self.device.id, self.layer);
                    weight.inventory(inventory, &name)?;
                    scales.inventory(inventory,
                        &crate::families::deepseek_v41::weight_layout::packed_scale_name(&name))?;
                    if let Some(raw) = source_scales { raw.inventory(inventory, &format!("{name}.transient_scales"))?; }
                }
                Matrix::Trellis(weights) => {
                    let name = format!("gpu{}.layers.{}.ffn.shared_experts.{stem}", self.device.id, self.layer);
                    v41_trellis_core::weights_inventory(weights, &name, inventory)?;
                }
            }
        }
        Ok(())
    }
    pub fn device(&self) -> Device<'a> { self.device }
    /// Frees raw scales kept for a recorded scale pack (after it ran).
    pub fn release_raw_scales(&mut self) {
        for m in &mut self.matrices {
            if let Matrix::Fp8 { source_scales, .. } = m {
                drop(source_scales.take());
            }
        }
    }
    pub fn device_bytes() -> usize { 3 * (5120 * 1152 + 5120 * 1152 / 32) }
    /// Including every matrix's raw scales (resident until their pack ran).
    pub fn load_peak_device_bytes() -> usize { Self::device_bytes() + 3 * (5120 * 1152 / 1024) }
    fn is_exl3(catalog: &OfficialV41Catalog, layer: usize) -> bool {
        v41_trellis_core::has_module(catalog, &format!("layers.{layer}.ffn.shared_experts.w1"))
    }
    fn exl3_split_for(name: &str) -> CoreSplit {
        if name == "w2" { CoreSplit::Input } else { CoreSplit::Output }
    }
    fn exl3_layout_for(
        catalog: &OfficialV41Catalog,
        layer: usize,
        name: &str,
        rank: usize,
    ) -> Result<crate::shared::dense_trellis::CoreWeightLayout> {
        v41_trellis_core::layout_from_catalog(
            catalog,
            &format!("layers.{layer}.ffn.shared_experts.{name}"),
            Self::exl3_split_for(name),
            rank,
            2,
        )
    }
    pub fn device_bytes_for(catalog: &OfficialV41Catalog, layer: usize, rank: usize) -> Result<usize> {
        ensure!(layer < 40 && rank < 2, "invalid TP2 shared weight layer or rank");
        if Self::is_exl3(catalog, layer) {
            let mut total = 0usize;
            for name in ["w1", "w3", "w2"] {
                total = total
                    .checked_add(Self::exl3_layout_for(catalog, layer, name, rank)?.bytes)
                    .context("EXL3 TP2 shared weight budget overflow")?;
            }
            return Ok(total);
        }
        Ok(Self::device_bytes())
    }
    pub fn load_peak_device_bytes_for(catalog: &OfficialV41Catalog, layer: usize, rank: usize) -> Result<usize> {
        if Self::is_exl3(catalog, layer) {
            return Self::device_bytes_for(catalog, layer, rank);
        }
        Ok(Self::load_peak_device_bytes())
    }
    #[cfg(test)]
    pub fn load(device: Device<'a>, catalog: &OfficialV41Catalog, layer: usize, budget: usize) -> Result<Self> {
        Self::load_in(device, catalog, layer, budget, None)
    }
    pub fn load_in(device: Device<'a>, catalog: &OfficialV41Catalog, layer: usize, budget: usize,
        arena: Option<&crate::shared::memory::weight_arena::DeviceWeightArena<'a>>) -> Result<Self> {
        Self::load_in_with_programs(device, catalog, layer, budget, arena, None)
    }
    pub fn load_in_with_programs(device: Device<'a>, catalog: &OfficialV41Catalog, layer: usize, budget: usize,
        arena: Option<&crate::shared::memory::weight_arena::DeviceWeightArena<'a>>,
        programs: Option<&'a Programs<'a>>) -> Result<Self> {
        ensure!(layer < 40 && matches!(device.id, 0 | 1), "invalid TP2 shared weight layer or rank");
        let rank = device.id as usize;
        let peak = Self::load_peak_device_bytes_for(catalog, layer, rank)?;
        ensure!(budget >= peak, "invalid TP2 shared weight budget ({budget} < {peak})");
        if Self::is_exl3(catalog, layer) {
            let programs = programs.context("V4.1 EXL3 TP2 shared experts require dense-trellis Programs")?;
            let tag = ArenaTag::weights("v41/target");
            let loader = v41_trellis_core::ModuleLoader::new(device)?;
            let w1 = loader.load_module_in(
                catalog, &format!("layers.{layer}.ffn.shared_experts.w1"), Self::exl3_split_for("w1"), rank, 2, arena, tag,
            )?;
            let w3 = loader.load_module_in(
                catalog, &format!("layers.{layer}.ffn.shared_experts.w3"), Self::exl3_split_for("w3"), rank, 2, arena, tag,
            )?;
            // TP2 w2 is K-split (TrellisSide::Input) and runs via `local_partial` -> BF16 partial.
            let w2 = loader.load_module_in(
                catalog, &format!("layers.{layer}.ffn.shared_experts.w2"), Self::exl3_split_for("w2"), rank, 2, arena, tag,
            )?;
            loader.finish()?;
            ensure!(
                w1.shape == [1152, 5120]
                    && w3.shape == [1152, 5120]
                    && w2.shape == [5120, 1152]
                    && w1.side == cuteafd_loader_io::formats::dense_trellis::TrellisSide::Output
                    && w3.side == cuteafd_loader_io::formats::dense_trellis::TrellisSide::Output
                    && w2.side == cuteafd_loader_io::formats::dense_trellis::TrellisSide::Input,
                "layers.{layer}.ffn.shared_experts TP2 EXL3 shapes or sides differ"
            );
            return Ok(Self {
                device,
                layer,
                programs: Some(programs),
                matrices: [Matrix::Trellis(w1), Matrix::Trellis(w3), Matrix::Trellis(w2)],
            });
        }
        let stream = Stream::new(device)?;
        let dense = crate::shared::experts::rtx::dense::DenseLoad::mount(device.library);
        let mut matrices = Vec::with_capacity(3);
        for name in ["w1", "w3", "w2"] {
            let (axis, k, n) = if name == "w2" { (1, 1152, 5120) } else { (0, 5120, 1152) };
            let kernel = device.run(|| device.library.v41_fp8_matrix_kernel(1, k, n))?;
            let prefix = format!("layers.{layer}.ffn.shared_experts.{name}");
            let weight_name = format!("{prefix}.weight");
            let weight = crate::shared::memory::weight_arena::weight_allocation(
                device, arena, &weight_name, (k*n) as usize, ArenaTag::weights("v41/target"))?;
            let scales = crate::shared::memory::weight_arena::weight_allocation(
                device, arena, &crate::families::deepseek_v41::weight_layout::packed_scale_name(&weight_name),
                (k*n/32) as usize, ArenaTag::weights("v41/target"))?;
            let source_scales = Allocation::new(device, (k*n/1024) as usize, Tag::staging("v41/shared-tp2-load"))?;
            for (suffix, target) in [("weight", &weight), ("scale", &source_scales)] {
                let rect = super::super::v41_tensors::half(catalog, &format!("{prefix}.{suffix}"), axis, device.id as usize)?;
                ensure!(rect.bytes() == target.buffer.bytes, "shared TP2 tensor has unexpected size");
                dense.operand(crate::shared::experts::rtx::dense::Operand { device: device.id, buffer: target.buffer,
                    lands: vec![(rect, 0)], bytes: target.buffer.bytes })?;
            }
            let packed = device.run(|| unsafe { crate::shared::experts::rtx::dense::v41_pack_scales(&kernel,
                source_scales.buffer, scales.buffer, stream.raw) });
            let drained = stream.drain();
            packed.and(drained)?;
            // Through the mount the pack already drained: release the raw scales now.
            let source_scales = crate::shared::experts::rtx::dense::is_recording().then_some(source_scales);
            matrices.push(Matrix::Fp8 { weight, scales, source_scales });
        }
        Ok(Self { device, layer, programs: None, matrices: matrices.try_into().ok().unwrap() })
    }
}

enum RankWaveBackend<'a> {
    Fp8 {
        up_kernel: V41Fp8Plan<'a>,
        down_kernel: V41Fp8Plan<'a>,
        up_scratch: Allocation<'a>,
        down_scratch: Allocation<'a>,
        alpha: Allocation<'a>,
    },
    Trellis {
        up_proj: Projection<'a>,
        down_proj: Projection<'a>,
        up_scratch: ProjectionScratch<'a>,
        down_scratch: ProjectionScratch<'a>,
    },
}

pub struct RankWave<'a> {
    pub stream: Stream<'a>,
    ready: Event<'a>,
    weights: Rc<Vec<Weights<'a>>>,
    backend: RankWaveBackend<'a>,
    activation: V41SharedSwiGlu<'a>,
    gate: Allocation<'a>,
    up: Allocation<'a>,
    intermediate: Allocation<'a>,
    pub output: Allocation<'a>,
    capacity: u32,
}
impl<'a> RankWave<'a> {
    fn allocation_sizes(up: usize, down: usize, unit: u32) -> [usize;7] {
        [up, down, 16, unit as usize*2304, unit as usize*2304, unit as usize*2304, unit as usize*10240]
    }
    pub fn device_bytes(library: &cuteafd_ffi::NativeLibrary, capacity: u32) -> Result<usize> {
        ensure!((1..=4096).contains(&capacity), "invalid shared TP2 capacity");
        let up = library.v41_fp8_matrix_plan_info(capacity,5120,1152)?;
        let down = library.v41_fp8_matrix_plan_info(capacity,1152,5120)?;
        Ok(Self::allocation_sizes(up.scratch_bytes as usize, down.scratch_bytes as usize, capacity).into_iter().sum::<usize>()
            + cuteafd_core::aligned_device::DEVICE_ALIGN_64K_PAD)
    }
    pub fn device_bytes_for(weights: &Weights<'_>, capacity: u32) -> Result<usize> {
        ensure!((1..=4096).contains(&capacity), "invalid shared TP2 capacity");
        match (&weights.matrices[0], &weights.matrices[2]) {
            (Matrix::Fp8 { .. }, Matrix::Fp8 { .. }) => Self::device_bytes(weights.device.library, capacity),
            (Matrix::Trellis(w1), Matrix::Trellis(w2)) => {
                let programs = weights.programs.context("EXL3 TP2 shared rank wave missing Programs")?;
                let up = v41_trellis_core::scratch_bytes_for_weights(
                    weights.device, programs, w1, capacity as usize, TrellisDType::Bf16,
                )?;
                let down = v41_trellis_core::scratch_bytes_for_weights(
                    weights.device, programs, w2, capacity as usize, TrellisDType::Bf16,
                )?;
                Ok(up + down + capacity as usize * (2304 * 3 + 10240)
                    + cuteafd_core::aligned_device::DEVICE_ALIGN_64K_PAD)
            }
            _ => anyhow::bail!("mixed FP8/EXL3 matrices in shared TP2 weights"),
        }
    }
    /// Exact per-rank workspace bytes derived from `catalog` headers (offline-safe for admission
    /// and startup `verify_expert_charges`, matching [`Self::device_bytes_for`] byte-for-byte).
    #[cfg(test)]
    fn device_bytes_for_catalog(
        library: &cuteafd_ffi::NativeLibrary,
        catalog: &OfficialV41Catalog,
        capacity: u32,
    ) -> Result<usize> {
        ensure!((1..=4096).contains(&capacity), "invalid shared TP2 capacity");
        if Weights::is_exl3(catalog, 0) {
            let up_layout = Weights::exl3_layout_for(catalog, 0, "w1", 0)?;
            let down_layout = Weights::exl3_layout_for(catalog, 0, "w2", 0)?;
            ensure!(
                up_layout.shape == [1152, 5120]
                    && down_layout.shape == [5120, 1152]
                    && down_layout.side == cuteafd_loader_io::formats::dense_trellis::TrellisSide::Input,
                "unexpected EXL3 TP2 shared layout for catalog workspace sizing"
            );
            let up = v41_trellis_core::scratch_bytes_for_layout(&up_layout, capacity as usize)?;
            let down = v41_trellis_core::scratch_bytes_for_layout(&down_layout, capacity as usize)?;
            return Ok(up + down + capacity as usize * (2304 * 3 + 10240)
                + cuteafd_core::aligned_device::DEVICE_ALIGN_64K_PAD);
        }
        Self::device_bytes(library, capacity)
    }
    pub fn new(weights: Rc<Vec<Weights<'a>>>, capacity: u32) -> Result<Self> {
        ensure!(!weights.is_empty() && weights.len() <= 40, "shared TP2 needs resident layers");
        let device = weights[0].device;
        ensure!(weights.iter().enumerate().all(|(layer,w)| w.layer == layer && w.device.id == device.id
            && std::ptr::eq(w.device.library, device.library)), "shared TP2 weight owners differ");
        let stream = Stream::new(device)?;
        let [_, _, _, gate, u, intermediate, output] = Self::allocation_sizes(0, 0, capacity);
        let backend = match (&weights[0].matrices[0], &weights[0].matrices[2]) {
            (Matrix::Fp8 { .. }, Matrix::Fp8 { .. }) => {
                let up_kernel = device.run(|| device.library.v41_fp8_matrix_plan(capacity, 5120, 1152))?;
                let down_kernel = device.run(|| device.library.v41_fp8_matrix_plan(capacity, 1152, 5120))?;
                let [up, down, a, ..] = Self::allocation_sizes(
                    up_kernel.info().scratch_bytes as usize, down_kernel.info().scratch_bytes as usize, capacity);
                let up_scratch = Allocation::new(device, up, Tag::workspace("v41/shared-tp2"))?;
                let down_scratch = Allocation::new(device, down, Tag::workspace("v41/shared-tp2"))?;
                let alpha = Allocation::new(device, a, Tag::workspace("v41/shared-tp2"))?;
                let initialized = device.run(|| unsafe {
                    up_kernel.initialize_scratch(up_scratch.buffer, alpha.buffer, stream.raw)?;
                    down_kernel.initialize_scratch(down_scratch.buffer, alpha.buffer, stream.raw)
                });
                let drained = stream.drain();
                initialized.and(drained)?;
                RankWaveBackend::Fp8 { up_kernel, down_kernel, up_scratch, down_scratch, alpha }
            }
            (Matrix::Trellis(w1), Matrix::Trellis(w2)) => {
                let programs = weights[0].programs.context("EXL3 TP2 shared rank wave missing Programs")?;
                let up_proj = v41_trellis_core::load_projection(device, programs, w1, capacity as usize, TrellisDType::Bf16)?;
                let down_proj = v41_trellis_core::load_projection(device, programs, w2, capacity as usize, TrellisDType::Bf16)?;
                let up_scratch = v41_trellis_core::allocate_packed_scratch(
                    device, &up_proj, capacity as usize, Tag::workspace("v41/shared-tp2"),
                )?;
                let down_scratch = v41_trellis_core::allocate_packed_scratch(
                    device, &down_proj, capacity as usize, Tag::workspace("v41/shared-tp2"),
                )?;
                RankWaveBackend::Trellis { up_proj, down_proj, up_scratch, down_scratch }
            }
            _ => anyhow::bail!("mixed FP8/EXL3 matrices in shared TP2 weights"),
        };
        Ok(Self { stream, ready: Event::new(device)?, weights, backend,
            activation: device.library.v41_shared_tp2_swiglu()?,
            gate: Allocation::new(device, gate, Tag::workspace("v41/shared-tp2"))?,
            up: Allocation::new(device, u, Tag::workspace("v41/shared-tp2"))?,
            intermediate: Allocation::aligned_64k(device, intermediate, Tag::workspace("v41/shared-tp2"))?,
            output: Allocation::new(device, output, Tag::workspace("v41/shared-tp2"))?, capacity })
    }
    /// # Safety
    /// Previous use has completed. Input writes are ordered on producer, and
    /// input storage stays live/unchanged until this stream finishes.
    pub unsafe fn enqueue(&mut self, layer: usize, rows: u32, input: CuteafdDeviceBuffer,
        producer: &Stream<'a>) -> Result<()> {
        let device = self.output.device;
        ensure!(rows > 0 && rows <= self.capacity && layer < self.weights.len()
            && input.device_id == device.id && input.bytes >= rows as usize * 5120 * 2,
            "invalid shared TP2 input or layer");
        self.ready.record(producer)?;
        let matrices = &self.weights[layer].matrices;
        let queued = device.run(|| unsafe {
            device.library.cuda_stream_wait_event(self.stream.raw, self.ready.raw)?;
            match (&self.backend, &matrices[0], &matrices[1], &matrices[2]) {
                (
                    RankWaveBackend::Fp8 { up_kernel, down_kernel, up_scratch, down_scratch, alpha },
                    Matrix::Fp8 { weight: w1, scales: s1, .. },
                    Matrix::Fp8 { weight: w3, scales: s3, .. },
                    Matrix::Fp8 { weight: w2, scales: s2, .. },
                ) => {
                    for ((weight, scales), output) in [((w1, s1), &self.gate), ((w3, s3), &self.up)] {
                        up_kernel.launch(input, weight.buffer, scales.buffer,
                            up_scratch.buffer, alpha.buffer, output.buffer, rows, self.stream.raw)
                            .with_context(|| format!("shared TP2 up/gate on GPU {}", device.id))?;
                    }
                    self.activation.launch(self.gate.buffer, self.up.buffer, self.intermediate.buffer, rows, self.stream.raw)?;
                    down_kernel.launch(self.intermediate.buffer, w2.buffer, s2.buffer,
                        down_scratch.buffer, alpha.buffer, self.output.buffer, rows, self.stream.raw)
                        .with_context(|| format!("shared TP2 down on GPU {}", device.id))
                }
                (
                    RankWaveBackend::Trellis { up_proj, down_proj, up_scratch, down_scratch },
                    Matrix::Trellis(w1),
                    Matrix::Trellis(w3),
                    Matrix::Trellis(w2),
                ) => {
                    up_proj.local(rows as usize, input, w1, up_scratch, self.gate.buffer, self.stream.raw)
                        .with_context(|| format!("EXL3 shared TP2 gate on GPU {}", device.id))?;
                    up_proj.local(rows as usize, input, w3, up_scratch, self.up.buffer, self.stream.raw)
                        .with_context(|| format!("EXL3 shared TP2 up on GPU {}", device.id))?;
                    self.activation.launch(self.gate.buffer, self.up.buffer, self.intermediate.buffer, rows, self.stream.raw)?;
                    // Rank-local K-split core + H128/svh egress -> BF16 partial summed via PeerTransfer + Bf16Add.
                    down_proj.local_partial(rows as usize, self.intermediate.buffer, w2, down_scratch, self.output.buffer, self.stream.raw)
                        .with_context(|| format!("EXL3 shared TP2 down partial on GPU {}", device.id))
                }
                _ => anyhow::bail!("shared TP2 rank wave storage and weight backends differ"),
            }
        });
        if let Err(error) = queued { self.stream.drain()?; return Err(error); }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires shared TP2 CUTEAFD_NATIVE_LIB, CUTEAFD_SNAPSHOT, two GPUs"]
    fn real_shared_tp2_complete_independent_lanes() -> Result<()> {
        let capacity: u32 = std::env::var("CUTEAFD_TP2_TEST_CAPACITY").unwrap_or_else(|_| "16".into()).parse()?;
        ensure!((1..=4096).contains(&capacity), "invalid fixture capacity");
        let lib = unsafe { cuteafd_ffi::NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
        let catalog = cuteafd_loader_placement::read_official_v41_catalog(std::path::Path::new(&std::env::var("CUTEAFD_SNAPSHOT")?))?;
        lib.cuda_set_device(0)?;
        let devices = [Device { library: &lib, id: 0 }, Device { library: &lib, id: 1 }];
        let weights = [
            Rc::new(vec![Weights::load(devices[0], &catalog, 0, Weights::load_peak_device_bytes())?]),
            Rc::new(vec![Weights::load(devices[1], &catalog, 0, Weights::load_peak_device_bytes())?]),
        ];
        let mut lanes = [Wave::new(weights.clone(), capacity)?, Wave::new(weights, capacity)?];
        let inputs = [Allocation::new(devices[0], capacity as usize*5120*2, crate::shared::memory::TEST)?, Allocation::new(devices[1], capacity as usize*5120*2, crate::shared::memory::TEST)?];
        let producers = [Stream::new(devices[0])?, Stream::new(devices[1])?];
        let runtime = tokio::runtime::Builder::new_current_thread().build()?;
        for (rows, nonzero) in [(1, false), (capacity, true), (1, true), (capacity, false)] {
            let host: Vec<u8> = (0..capacity as usize*5120).flat_map(|i| {
                let value = if nonzero { (i % 31) as f32 / 32.0 - 0.5 } else { 0.0 };
                ((value.to_bits() >> 16) as u16).to_ne_bytes()
            }).collect();
            for input in &inputs { input.device.run(|| lib.copy_h2d(input.buffer, &host))?; }
            let [left, right] = &mut lanes;
            let (a,b) = runtime.block_on(async { tokio::join!(
                unsafe { left.execute(0, rows, 0, [inputs[0].buffer, inputs[1].buffer], [&producers[0], &producers[1]]) },
                unsafe { right.execute(0, rows, 1, [inputs[0].buffer, inputs[1].buffer], [&producers[0], &producers[1]]) }
            ) });
            let outputs = [a?,b?];
            let mut actual = [vec![0; rows as usize*5120*2], vec![0; rows as usize*5120*2]];
            for rank in 0..2 { devices[rank].run(|| lib.copy_d2h_quiescent(&mut actual[rank], outputs[rank]))?; }
            assert_eq!(actual[0], actual[1], "destination changed shared output");
            let mut partials = [vec![0; actual[0].len()], vec![0; actual[0].len()]];
            for rank in 0..2 {
                let mut buffer = lanes[0].storage.execution.try_lock()?.ranks[rank].output.buffer;
                buffer.bytes = partials[rank].len();
                devices[rank].run(|| lib.copy_d2h_quiescent(&mut partials[rank], buffer))?;
            }
            for ((a,b),actual) in partials[0].chunks_exact(2).zip(partials[1].chunks_exact(2)).zip(actual[0].chunks_exact(2)) {
                let decode = |v: &[u8]| f32::from_bits((u16::from_ne_bytes([v[0],v[1]]) as u32) << 16);
                let sum = decode(a) + decode(b);
                assert!(sum.is_finite());
                let bits = sum.to_bits();
                let rounded = ((bits.wrapping_add(0x7fff + ((bits >> 16) & 1))) >> 16) as u16;
                assert_eq!(u16::from_ne_bytes([actual[0],actual[1]]), rounded);
            }
            assert_eq!(actual[0].chunks_exact(2).any(|v| u16::from_ne_bytes([v[0],v[1]]) & 0x7fff != 0), nonzero);
            assert_eq!(lib.cuda_get_device()?, 0);
        }
        Ok(())
    }
    #[test]
    #[ignore = "requires shared TP2 CUTEAFD_NATIVE_LIB, CUTEAFD_SNAPSHOT, two GPUs"]
    fn real_shared_tp2_rank_loading_and_execution() -> Result<()> {
        let lib = unsafe { cuteafd_ffi::NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
        let catalog = cuteafd_loader_placement::read_official_v41_catalog(std::path::Path::new(&std::env::var("CUTEAFD_SNAPSHOT")?))?;
        lib.cuda_set_device(0)?;
        let mut ranks = Vec::new();
        for id in 0..2 {
            let device = Device { library: &lib, id };
            let weights = Rc::new(vec![Weights::load(device, &catalog, 0, Weights::load_peak_device_bytes())?]);
            ranks.push((RankWave::new(weights.clone(), 16)?, RankWave::new(weights, 16)?,
                Allocation::new(device, 16*5120*2, crate::shared::memory::TEST)?, Stream::new(device)?));
        }
        for nonzero in [false, true] {
            for (first, second, input, producer) in &mut ranks {
                let value = if nonzero { 0x3f00u16 } else { 0 };
                let host: Vec<u8> = value.to_ne_bytes().into_iter().cycle().take(input.buffer.bytes).collect();
                input.device.run(|| lib.copy_h2d(input.buffer, &host))?;
                unsafe {
                    first.enqueue(0, 16, input.buffer, producer)?;
                    second.enqueue(0, 16, input.buffer, producer)?;
                }
            }
            for (first, second, input, _) in &ranks {
                first.stream.drain()?;
                second.stream.drain()?;
                let mut a = vec![0; first.output.buffer.bytes];
                let mut b = vec![0; second.output.buffer.bytes];
                input.device.run(|| {
                    lib.copy_d2h_quiescent(&mut a, first.output.buffer)?;
                    lib.copy_d2h_quiescent(&mut b, second.output.buffer)
                })?;
                assert_eq!(a,b);
                assert!(a.chunks_exact(2).all(|v| u16::from_ne_bytes([v[0],v[1]]) & 0x7f80 != 0x7f80));
                assert_eq!(a.chunks_exact(2).any(|v| u16::from_ne_bytes([v[0],v[1]]) & 0x7fff != 0), nonzero);
            }
            assert_eq!(lib.cuda_get_device()?, 0);
        }
        Ok(())
    }
}

#[cfg(test)]
impl Weights<'_> {
    pub fn visit(&self, f: &mut dyn FnMut(String, cuteafd_ffi::CuteafdDeviceBuffer)) {
        for (name, m) in ["w1", "w3", "w2"].iter().zip(&self.matrices) {
            let p = format!("gpu{}.shared_tp2.layers.{}.{name}.", self.device.id, self.layer);
            match m {
                Matrix::Fp8 { weight, scales, .. } => {
                    f(format!("{p}weight"), weight.buffer);
                    f(format!("{p}packed_scale"), scales.buffer);
                }
                Matrix::Trellis(w) => {
                    f(format!("{p}trellis"), w.payload.buffer);
                    f(format!("{p}suh"), w.suh.buffer);
                    f(format!("{p}svh"), w.svh.buffer);
                }
            }
        }
    }
}

#[cfg(test)]
mod shared_storage_tests {
    use super::*;
    use crate::shared::memory::{chain::StageChain,row_window::RowWindow};
    fn run(guarded: bool)->Result<()> {
        let lib=unsafe {cuteafd_ffi::NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)?};
        lib.cuda_set_device(0)?;
        let catalog=cuteafd_loader_placement::read_official_v41_catalog(std::path::Path::new(&std::env::var("CUTEAFD_SNAPSHOT")?))?;
        let devices=[Device {library:&lib,id:0},Device {library:&lib,id:1}];
        let weights=[Rc::new(vec![Weights::load(devices[0],&catalog,0,Weights::load_peak_device_bytes())?]),
            Rc::new(vec![Weights::load(devices[1],&catalog,0,Weights::load_peak_device_bytes())?])];
        let runtime=tokio::runtime::Builder::new_current_thread().build()?;
        let inputs=[ [Allocation::new(devices[0],16*10240, crate::shared::memory::TEST)?,Allocation::new(devices[1],16*10240, crate::shared::memory::TEST)?],
            [Allocation::new(devices[0],16*10240, crate::shared::memory::TEST)?,Allocation::new(devices[1],16*10240, crate::shared::memory::TEST)?] ];
        for (seed,pair) in inputs.iter().enumerate() {for input in pair {
            input.device.run(||lib.copy_h2d(input.buffer,&(if seed==0 {0x3e80u16}else {0xbe80u16}).to_ne_bytes().repeat(16*5120)))?;
        }}
        let producers=[Stream::new(devices[0])?,Stream::new(devices[1])?];
        let mut private=Wave::new(weights.clone(),16)?;
        runtime.block_on(unsafe {private.execute(0,16,0,inputs[0].each_ref().map(|a|a.buffer),[&producers[0],&producers[1]])})?;
        let private_rank=private.storage.execution.try_lock().unwrap().ranks[0].output.buffer;
        let mut want=vec![0;16*10240];lib.copy_d2h_quiescent(&mut want,private_rank)?;
        let storage=Storage::new(weights,48,16)?;
        let mut slots=[Wave::on_storage(storage.clone()),Wave::on_storage(storage.clone())];
        for (i,slot) in slots.iter_mut().enumerate() {
            slot.select_window(RowWindow::within(i*16..i*16+16,48)?)?;
            runtime.block_on(unsafe {slot.execute(0,16,i,inputs[i].each_ref().map(|a|a.buffer),[&producers[0],&producers[1]])})?;
        }
        let rank=storage.execution.try_lock().unwrap().ranks[0].output.buffer;
        let reader=Stream::new(devices[1])?;let saved=Allocation::new(devices[1],want.len(), crate::shared::memory::TEST)?;
        devices[1].run(||unsafe {lib.copy_peer_async(saved.buffer,rank,want.len(),reader.raw)})?;reader.drain()?;
        let chains=[StageChain::on_devices(&lib,&[0,1])?,StageChain::on_devices(&lib,&[0,1])?];
        let gate=devices[1].run(||unsafe {cuteafd_ffi::test_support::CudaStreamGate::new(&lib,reader.raw)})?;
        runtime.block_on(chains[0].handle().scope(async {
            unsafe {slots[0].execute(0,16,0,inputs[0].each_ref().map(|a|a.buffer),[&producers[0],&producers[1]]).await?;}
            devices[1].run(||unsafe {crate::shared::memory::chain::join(&lib,reader.raw)?;
                lib.copy_peer_async(saved.buffer,rank,want.len(),reader.raw)?;
                crate::shared::memory::chain::finish(&lib,reader.raw)})?;
            slots[0].release_scratch()
        }))?;
        SKIP_RANK_ACQUIRE.with(|s|s.set(!guarded));
        let queued=runtime.block_on(chains[1].handle().scope(async {
            unsafe {slots[1].execute(0,16,1,inputs[1].each_ref().map(|a|a.buffer),[&producers[0],&producers[1]]).await?;}
            anyhow::Ok(())
        }));SKIP_RANK_ACQUIRE.with(|s|s.set(false));queued?;
        let deadline=std::time::Instant::now()+std::time::Duration::from_secs(if guarded {2}else {30});let mut done=false;
        while std::time::Instant::now()<deadline {
            let execution=storage.execution.try_lock().unwrap();let stream=&execution.ranks[0].stream;
            if stream.device.run(||unsafe {lib.cuda_stream_query(stream.raw)})? {done=true;break;}
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        devices[1].run(|| {drop(gate);Ok(())})?;for chain in &chains {chain.drain()?;}reader.drain()?;
        assert_eq!(done,!guarded,"shared TP2 rank B completion before reader release");
        let mut got=vec![0;want.len()];devices[1].run(||lib.copy_d2h_quiescent(&mut got,saved.buffer))?;
        if guarded {assert_eq!(got,want);}else {assert_ne!(got,want,"shared rank negative did not clobber");}
        Ok(())
    }
    #[test]
    #[ignore = "requires shared TP2 native kernels, snapshot and two GPUs"]
    fn shared_tp2_rank_scratch_preserves_gated_peer_reader()->Result<()> {for _ in 0..3 {run(true)?;} Ok(())}
    #[test]
    #[ignore = "requires shared TP2 native kernels, snapshot and two GPUs"]
    fn shared_tp2_without_rank_guard_clobbers_gated_peer_reader()->Result<()> {for _ in 0..3 {run(false)?;} Ok(())}
    #[test]
    fn shared_tp2_storage_bytes_equal_planned_allocations() {
        for unit in [4096,2752,2048] {
            let rank=RankWave::allocation_sizes(123,456,unit).into_iter().sum::<usize>();
            assert_eq!(rank+unit as usize*10240+8192*10240,123+456+16+unit as usize*27392+8192*10240);
        }
    }

    #[test]
    fn tp2_shared_loader_requests_input_side_on_w2_and_prices_trellis_scratch() -> Result<()> {
        use cuteafd_core::{DType, ExpertActivation};
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        use cuteafd_loader_io::formats::dense_trellis::TrellisSide;
        use cuteafd_loader_io::formats::exl3_storage::trellis_width;
        use cuteafd_loader_io::{RoutedExpertShape, SafetensorsTensorMetadata};
        use cuteafd_loader_placement::families::deepseek_v41::v41_catalog::deepseek_v4_exl3_catalog_input;
        use cuteafd_loader_placement::plan::checkpoint::CheckpointTensor;
        use cuteafd_loader_placement::plan::Checkpoint;
        use std::collections::BTreeMap;

        let dir = tempfile::tempdir()?;
        let config = serde_json::json!({
            "num_hidden_layers": 1,
            "quantization_config": { "quant_method": "exl3", "bits": 2, "codebook": "mul1" },
        });
        std::fs::write(dir.path().join("config.json"), serde_json::to_vec(&config)?)?;

        // Build real safetensors bytes for layer 0 TP2 shared experts (K5 MUL1) + 1 routed expert.
        let mut raw_specs: Vec<(String, DType, Vec<usize>, Vec<u8>)> = Vec::new();
        let mut push_exl3 = |stem: &str, k: usize, n: usize, bits: usize| {
            let tw = trellis_width(bits);
            raw_specs.push((format!("{stem}.trellis"), DType::I16, vec![k / 16, n / 16, tw], vec![0u8; (k / 16) * (n / 16) * tw * 2]));
            raw_specs.push((format!("{stem}.suh"), DType::F16, vec![k], 0x3c00u16.to_le_bytes().repeat(k)));
            raw_specs.push((format!("{stem}.svh"), DType::F16, vec![n], 0x3c00u16.to_le_bytes().repeat(n)));
            raw_specs.push((format!("{stem}.mul1"), DType::I32, vec![1], 0x83dc_d12du32.to_le_bytes().to_vec()));
        };
        push_exl3("layers.0.ffn.shared_experts.w1", 5120, 2304, 5);
        push_exl3("layers.0.ffn.shared_experts.w3", 5120, 2304, 5);
        push_exl3("layers.0.ffn.shared_experts.w2", 2304, 5120, 5);
        push_exl3("model.layers.0.mlp.experts.0.gate_proj", 256, 384, 2);
        push_exl3("model.layers.0.mlp.experts.0.up_proj", 256, 384, 2);
        push_exl3("model.layers.0.mlp.experts.0.down_proj", 384, 256, 2);

        // Write a real single-shard safetensors file so `Weights::load_in_with_programs` reads real bytes.
        let shard_name = "model-00001-of-00001.safetensors";
        let mut header_map = serde_json::Map::new();
        let mut data_offset = 0usize;
        let mut data = Vec::new();
        for (name, dtype, shape, bytes) in &raw_specs {
            let dtype_str = match dtype {
                DType::I16 => "I16",
                DType::F16 => "F16",
                DType::I32 => "I32",
                other => anyhow::bail!("unexpected dtype {other:?}"),
            };
            let end = data_offset + bytes.len();
            header_map.insert(
                name.clone(),
                serde_json::json!({ "dtype": dtype_str, "shape": shape, "data_offsets": [data_offset, end] }),
            );
            data.extend_from_slice(bytes);
            data_offset = end;
        }
        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header_map))?;
        let data_base = 8 + header_bytes.len();
        let mut file_bytes = Vec::with_capacity(data_base + data.len());
        file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&header_bytes);
        file_bytes.extend_from_slice(&data);
        std::fs::write(dir.path().join(shard_name), &file_bytes)?;

        let mut weight_map = BTreeMap::new();
        let mut tensors = Vec::with_capacity(raw_specs.len());
        let mut cursor = data_base as u64;
        for (name, dtype, shape, bytes) in raw_specs {
            weight_map.insert(name.clone(), shard_name.to_owned());
            let len = bytes.len() as u64;
            tensors.push(CheckpointTensor {
                shard: shard_name.to_owned(),
                meta: SafetensorsTensorMetadata { name, dtype, shape, byte_offset: cursor, byte_length: len },
            });
            cursor += len;
        }
        let shape = RoutedExpertShape {
            layers: 1, first_layer: 0, experts: 1, topk: 1, hidden: 256, intermediate: 384,
            draft_stages: 0, draft_experts: 0, activation: ExpertActivation::SiluUnclamped,
        };
        let checkpoint = Checkpoint {
            view: None, snapshot: dir.path().to_path_buf(), config, quantize_config: None,
            weight_map: weight_map.clone(), tensors, missing_shards: Vec::new(), shard_bytes: 0,
        };
        let catalog = deepseek_v4_exl3_catalog_input(dir.path(), &weight_map, shape, &[2], Some(&checkpoint))?;

        // 1. Verify layout helper requests Output for w1/w3 and Input for w2 across both ranks.
        for rank in 0..2 {
            let l_w1 = Weights::exl3_layout_for(&catalog, 0, "w1", rank)?;
            let l_w3 = Weights::exl3_layout_for(&catalog, 0, "w3", rank)?;
            let l_w2 = Weights::exl3_layout_for(&catalog, 0, "w2", rank)?;
            assert_eq!((l_w1.shape, l_w1.side), ([1152, 5120], TrellisSide::Output));
            assert_eq!((l_w3.shape, l_w3.side), ([1152, 5120], TrellisSide::Output));
            assert_eq!((l_w2.shape, l_w2.side), ([5120, 1152], TrellisSide::Input));
            // Negative control: loading w2 with CoreSplit::Output would produce [2560, 2304] / Output (wrong!).
            let wrong_w2 = v41_trellis_core::layout_from_catalog(
                &catalog, "layers.0.ffn.shared_experts.w2", CoreSplit::Output, rank, 2,
            )?;
            assert_ne!(wrong_w2.side, TrellisSide::Input);
            assert_ne!(wrong_w2.shape, [5120, 1152]);
        }

        // 2. Drive the actual TP2 loader `Weights::load_in_with_programs` on CPU fake DSO for both ranks.
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        for gpu in 0..2 {
            fixture.configure_memory(&library, gpu, 256 << 20)?;
        }
        let programs = library.programs()?;
        for rank in 0..2 {
            let device = Device { library: &library, id: rank as i32 };
            let budget = Weights::load_peak_device_bytes_for(&catalog, 0, rank)?;
            let loaded = Weights::load_in_with_programs(device, &catalog, 0, budget, None, Some(&programs))?;
            match &loaded.matrices {
                [Matrix::Trellis(w1), Matrix::Trellis(w3), Matrix::Trellis(w2)] => {
                    assert_eq!((w1.shape, w1.side), ([1152, 5120], TrellisSide::Output));
                    assert_eq!((w3.shape, w3.side), ([1152, 5120], TrellisSide::Output));
                    assert_eq!((w2.shape, w2.side), ([5120, 1152], TrellisSide::Input));
                }
                _ => anyhow::bail!("expected EXL3 trellis matrices for TP2 shared experts"),
            }
        }

        // 3. Verify EXL3 TP2 shared workspace sizing prices exact trellis scratch (not FP8):
        //    at 64 rows ~6.5 MB (vs ~0.44 MB FP8), at 4096 rows ~162 MB (vs ~27 MB FP8).
        let bytes_64 = Storage::storage_bytes_for_catalog(&library, &catalog, 64, 64)?;
        let bytes_4096 = Storage::storage_bytes_for_catalog(&library, &catalog, 4096, 4096)?;
        let pad = cuteafd_core::aligned_device::DEVICE_ALIGN_64K_PAD;
        let planes_64 = 64 * (2304 * 3 + 10240 * 3) + pad;
        let planes_4096 = 4096 * (2304 * 3 + 10240 * 3) + pad;
        let scratch_64 = v41_trellis_core::scratch_bytes_for_layout(&Weights::exl3_layout_for(&catalog, 0, "w1", 0)?, 64)?
            + v41_trellis_core::scratch_bytes_for_layout(&Weights::exl3_layout_for(&catalog, 0, "w2", 0)?, 64)?;
        let scratch_4096 = v41_trellis_core::scratch_bytes_for_layout(&Weights::exl3_layout_for(&catalog, 0, "w1", 0)?, 4096)?
            + v41_trellis_core::scratch_bytes_for_layout(&Weights::exl3_layout_for(&catalog, 0, "w2", 0)?, 4096)?;
        assert_eq!(bytes_64, scratch_64 + planes_64);
        assert_eq!(bytes_4096, scratch_4096 + planes_4096);
        assert!(scratch_64 > 6_000_000 && scratch_64 < 7_000_000, "unexpected 64-row EXL3 TP2 shared trellis scratch: {scratch_64}");
        assert!(scratch_4096 > 150_000_000 && scratch_4096 < 170_000_000, "unexpected 4096-row EXL3 TP2 shared trellis scratch: {scratch_4096}");
        Ok(())
    }
}
