//! Native dSpark main/attention FP8 matrix ownership.
use crate::shared::decode_graph::{fatal_drain, BindingGraphs};
use super::DsparkWeights;
use crate::families::deepseek_v41::v41_tensors::NativeRtxTensors;
use crate::families::deepseek_v41::v41_core_matrix::{CoreMatrix, CoreScratch};
use crate::families::deepseek_v41::v41_trellis_core::DsparkDenseTrellisWeights;
use crate::shared::dense_trellis::CoreWeights;
use crate::shared::memory::{DeviceAllocation, LoadStream};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary, V41Fp8Plan};
use std::ffi::c_void;
use std::rc::Rc;

#[derive(Clone, Copy, Debug)]
pub enum ProjectionKind {
    Main,
    QueryA(usize),
    QueryB(usize),
    Kv(usize),
    OutputB(usize),
}
impl ProjectionKind {
    pub(super) fn binding(self) -> Result<(usize, String, u32, u32)> {
        let (stage, offset, suffix, k, n) = match self {
            Self::Main => return Ok((0, "mtp.0.main_proj".into(), 15360, 5120)),
            Self::QueryA(s) => (s, 0, "wq_a", 5120, 1280),
            Self::QueryB(s) => (s, 1, "wq_b", 1280, 32768),
            Self::Kv(s) => (s, 2, "wkv", 5120, 512),
            Self::OutputB(s) => (s, 3, "wo_b", 8192, 5120),
        };
        ensure!(stage < 3, "invalid dSpark projection stage");
        Ok((
            1 + stage * 4 + offset,
            format!("mtp.{stage}.attn.{suffix}"),
            k,
            n,
        ))
    }
}
const KINDS: [ProjectionKind; 13] = [
    ProjectionKind::Main,
    ProjectionKind::QueryA(0),
    ProjectionKind::QueryB(0),
    ProjectionKind::Kv(0),
    ProjectionKind::OutputB(0),
    ProjectionKind::QueryA(1),
    ProjectionKind::QueryB(1),
    ProjectionKind::Kv(1),
    ProjectionKind::OutputB(1),
    ProjectionKind::QueryA(2),
    ProjectionKind::QueryB(2),
    ProjectionKind::Kv(2),
    ProjectionKind::OutputB(2),
];
pub(super) fn packed_bytes(library: &NativeLibrary) -> Result<usize> {
    KINDS.iter().try_fold(0usize, |bytes, kind| {
        let (_, _, k, n) = kind.binding()?;
        bytes
            .checked_add(
                library
                    .v41_fp8_matrix_info(16, k, n)?
                    .packed_weight_scale_bytes as usize,
            )
            .context("dSpark projection scale budget overflow")
    })
}
pub(super) fn wave_bytes(library: &NativeLibrary, capacity: u32) -> Result<usize> {
    KINDS.iter().try_fold(0usize, |bytes, kind| {
        bytes
            .checked_add(DsparkProjection::device_bytes(library, *kind, capacity)?)
            .context("dSpark projection wave budget overflow")
    })
}
pub(super) fn pack_scales<'a>(
    library: &'a NativeLibrary,
    tensors: &NativeRtxTensors<'a>,
    arena: &crate::shared::memory::weight_arena::DeviceWeightArena<'a>,
) -> Result<[DeviceAllocation<'a>; 13]> {
    let mut scales = Vec::with_capacity(13);
    // On error the stream drains before the vector releases pending destinations.
    let stream = LoadStream {
        library,
        raw: library.cuda_stream_create()?,
    };
    for kind in KINDS {
        let (_, name, k, n) = kind.binding()?;
        let kernel = library.v41_fp8_matrix_kernel(16, k, n)?;
        scales.push(crate::families::deepseek_v41::weight_layout::allocation(
            library, Some(arena),
            &crate::families::deepseek_v41::weight_layout::packed_scale_name(&format!("{name}.weight")),
            kernel.info().packed_weight_scale_bytes as usize,
        )?);
        unsafe {
            crate::shared::experts::rtx::dense::v41_pack_scales(&kernel, 
                tensors.get(&format!("{name}.scale"))?,
                scales.last().unwrap().buffer,
                stream.raw,
            )?;
        }
    }
    unsafe {
        library.cuda_stream_synchronize(stream.raw)?;
    }
    scales
        .try_into()
        .ok()
        .context("expected thirteen dSpark projection scales")
}
enum ProjectionBackend<'weights, 'library> {
    Fp8 {
        kernel: V41Fp8Plan<'library>,
        weight: CuteafdDeviceBuffer,
        scales: CuteafdDeviceBuffer,
        scratch: DeviceAllocation<'library>,
        alpha: DeviceAllocation<'library>,
    },
    Trellis {
        matrix: CoreMatrix<'library>,
        weights: &'weights CoreWeights<'library>,
    },
}

pub struct DsparkProjection<'weights, 'library> {
    standalone: &'weights crate::shared::memory::StandaloneStream<'library>,
    backend: ProjectionBackend<'weights, 'library>,
    _weights: &'weights DsparkWeights<'library>,
    input: CuteafdDeviceBuffer,
    _owned_input: Option<DeviceAllocation<'library>>,
    output: DeviceAllocation<'library>,
    graph: BindingGraphs<'library, u32>,
    ready: Option<u32>,
}
impl<'library> DsparkWeights<'library> {
    pub fn projection(
        &self,
        kind: ProjectionKind,
        capacity: u32,
        shared: Option<&Rc<CoreScratch<'library>>>,
        budget: usize,
    ) -> Result<DsparkProjection<'_, 'library>> {
        unsafe { self.projection_input(kind, capacity, None, shared, budget) }
    }
    /// Borrow an existing producer buffer instead of allocating unused private input.
    /// # Safety
    /// Input remains on this device and live through this projection's destruction;
    /// the containing owner serializes producer writes and projection reads.
    pub unsafe fn projection_from(
        &self, kind: ProjectionKind, capacity: u32, input: CuteafdDeviceBuffer, shared: Option<&Rc<CoreScratch<'library>>>, budget: usize,
    ) -> Result<DsparkProjection<'_, 'library>> {
        unsafe { self.projection_input(kind, capacity, Some(input), shared, budget) }
    }
    unsafe fn projection_input(
        &self, kind: ProjectionKind, capacity: u32, external: Option<CuteafdDeviceBuffer>,
        shared: Option<&Rc<CoreScratch<'library>>>, budget: usize,
    ) -> Result<DsparkProjection<'_, 'library>> {
        if let Some(trellis) = &self.trellis {
            // SAFETY: the caller's contract for `external` is the trellis owner's.
            let shared = shared.context("EXL3 dSpark projection without its owner's scratch")?;
            return unsafe { DsparkProjection::new_trellis(self, trellis, kind, capacity, external, shared, budget) };
        }
        let library = self.library;
        ensure!(
            (if external.is_some() { DsparkProjection::external_input_bytes(library, kind, capacity)? }
                else { DsparkProjection::device_bytes(library, kind, capacity)? }) <= budget,
            "dSpark projection exceeds budget"
        );
        let (index, name, k, n) = kind.binding()?;
        let kernel = library.v41_fp8_matrix_plan(capacity, k, n)?;
        let arena = crate::shared::memory::weight_arena::workspace_arena(library,
            cuteafd_loader_deepseek::serving_capacity::v41_workspace::projection(capacity as usize, k as usize,
                n as usize, Some(kernel.info().scratch_bytes as usize), external.is_none())?,
            cuteafd_core::memory_layout::ArenaTag::drafter_workspace("v41/draft-projection"))?;
        let plane = |name| -> Result<_> {
            let bytes = arena.layout().view(name).context("draft projection plane")?.bytes();
            Ok(DeviceAllocation::from_allocation(arena.view(name, bytes)?))
        };
        let owned_input = if external.is_none() { Some(plane("input")?) } else { None };
        let input = external.unwrap_or_else(|| owned_input.as_ref().unwrap().buffer);
        ensure!(!input.ptr.is_null() && input.bytes >= capacity as usize*k as usize*2
            && input.device_id == self.tensor(&format!("{name}.weight"))?.device_id,
            "projection input extent or device differs");
        let scratch = plane("scratch")?;
        let alpha = plane("alpha")?;
        let stream = LoadStream { library, raw: library.cuda_stream_create()? };
        // SAFETY: load-only stream drains before projection scratch can be released.
        unsafe {
            kernel.initialize_scratch(
                scratch.buffer,
                alpha.buffer,
                stream.raw,
            )?;
        }
        // SAFETY: initialization and its storage belong to this load scope.
        unsafe { library.cuda_stream_synchronize(stream.raw)?; }
        Ok(DsparkProjection {
            standalone: &self.standalone,
            backend: ProjectionBackend::Fp8 {
                kernel,
                weight: self.tensor(&format!("{name}.weight"))?,
                scales: self.projection_scales[index].buffer,
                scratch,
                alpha,
            },
            _weights: self,
            input,
            _owned_input: owned_input,
            output: plane("output")?,
            graph: BindingGraphs::new(library, "dspark_projection")?,
            ready: None,
        })
    }
}
impl<'weights, 'library> DsparkProjection<'weights, 'library> {
    /// A projection of an EXL3 drafter, over the scratch `shared` of the owner that runs it.
    ///
    /// # Safety
    /// If `external` is `Some`, it remains on this device and live through this
    /// projection's destruction; the containing owner serializes producer writes and reads.
    unsafe fn new_trellis(
        weights: &'weights DsparkWeights<'library>,
        trellis: &'weights DsparkDenseTrellisWeights<'library>,
        kind: ProjectionKind,
        capacity: u32,
        external: Option<CuteafdDeviceBuffer>,
        shared: &Rc<CoreScratch<'library>>,
        budget: usize,
    ) -> Result<Self> {
        let library = weights.library;
        let (_, name, k, n) = kind.binding()?;
        let layout = cuteafd_loader_deepseek::serving_capacity::v41_workspace::projection(
            capacity as usize, k as usize, n as usize, None, external.is_none())?;
        ensure!(layout.bytes() <= budget, "EXL3 dSpark projection exceeds budget");
        let core = trellis.projection(kind)?;
        let arena = crate::shared::memory::weight_arena::workspace_arena(library, layout,
            cuteafd_core::memory_layout::ArenaTag::drafter_workspace("v41/draft-projection"))?;
        let plane = |name| -> Result<_> {
            let bytes = arena.layout().view(name).context("draft projection plane")?.bytes();
            Ok(DeviceAllocation::from_allocation(arena.view(name, bytes)?))
        };
        let owned_input = if external.is_none() { Some(plane("input")?) } else { None };
        let input = external.unwrap_or_else(|| owned_input.as_ref().unwrap().buffer);
        ensure!(
            !input.ptr.is_null()
                && input.bytes >= capacity as usize * k as usize * 2
                && input.device_id == core.payload.buffer.device_id,
            "EXL3 projection input extent or device differs"
        );
        Ok(Self {
            standalone: &weights.standalone,
            backend: ProjectionBackend::Trellis { matrix: CoreMatrix::new(trellis.programs, &name, core, shared)?, weights: core },
            _weights: weights,
            input,
            _owned_input: owned_input,
            output: plane("output")?,
            graph: BindingGraphs::new(library, "dspark_projection")?,
            ready: None,
        })
    }
}
impl DsparkProjection<'_, '_> {
    pub fn device_bytes(
        library: &NativeLibrary,
        kind: ProjectionKind,
        capacity: u32,
    ) -> Result<usize> {
        let (_, _, k, n) = kind.binding()?;
        let info = library.v41_fp8_matrix_plan_info(capacity, k, n)?;
        Ok(cuteafd_loader_deepseek::serving_capacity::v41_workspace::projection(capacity as usize,
            k as usize, n as usize, Some(info.scratch_bytes as usize), true)?.bytes())
    }
    pub fn external_input_bytes(library: &NativeLibrary, kind: ProjectionKind, capacity: u32) -> Result<usize> {
        let (_, _, k, n) = kind.binding()?;
        let info = library.v41_fp8_matrix_plan_info(capacity, k, n)?;
        Ok(cuteafd_loader_deepseek::serving_capacity::v41_workspace::projection(capacity as usize,
            k as usize, n as usize, Some(info.scratch_bytes as usize), false)?.bytes())
    }
    // Storage access for an exclusive containing owner that tracks completion itself.
    pub(super) fn output_storage(&self) -> CuteafdDeviceBuffer {
        self.output.buffer
    }
    pub fn input(&self) -> CuteafdDeviceBuffer {
        self.input
    }
    fn synchronize(&self) -> Result<()> {
        self.standalone.drain()
    }
    /// A step of the owner of this projection's scratch starts on `stream` ([`CoreScratch::begin`]); FP8 kernels need none.
    pub(super) fn begin(&self, stream: *mut c_void) {
        if let ProjectionBackend::Trellis { matrix, .. } = &self.backend { matrix.begin(stream); }
    }
    pub(super) fn begin_decode(&self, stream: *mut c_void) {
        if let ProjectionBackend::Trellis { matrix, .. } = &self.backend { matrix.begin_decode(stream); }
    }
    /// For a containing attention owner: supplied views must be distinct initialized
    /// buffers on the stream device; drain before releasing this exclusive borrow.
    pub(super) unsafe fn enqueue(
        &mut self,
        input: CuteafdDeviceBuffer,
        output: CuteafdDeviceBuffer,
        rows: u32,
        stream: *mut c_void,
    ) -> Result<()> {
        self.ready = None;
        match &self.backend {
            ProjectionBackend::Fp8 { kernel, weight, scales, scratch, alpha } => unsafe {
                kernel.launch(
                    input,
                    *weight,
                    *scales,
                    scratch.buffer,
                    alpha.buffer,
                    output,
                    rows,
                    stream,
                )
            },
            ProjectionBackend::Trellis { matrix, weights } => unsafe { matrix.launch(rows as usize, input, weights, output, stream) },
        }
    }
    /// # Safety
    /// Initialize finite BF16 input rows and finish producer writes; serialize view reuse.
    pub unsafe fn execute(&mut self, rows: u32) -> Result<CuteafdDeviceBuffer> {
        let stream = self.standalone.get()?.raw;
        self.begin(stream);
        let launched = unsafe { self.enqueue(self.input, self.output.buffer, rows, stream) };
        let drained = self.synchronize();
        launched.and(drained)?;
        self.ready = Some(rows);
        self.output()
    }
    /// # Safety
    /// Same input contract as execute, with the captured row count.
    pub unsafe fn replay(&mut self, rows: u32) -> Result<CuteafdDeviceBuffer> {
        self.ready = None;
        let Some(graph) = self.graph.cached_launch(&rows) else {
            // SAFETY: replay and eager execution have the same input contract.
            return unsafe { self.execute(rows) };
        };
        let launched = unsafe {
            crate::shared::decode_graph::launch(&self.standalone.device.library, graph, self.standalone.get()?.raw, self.graph.launch_tally())
        };
        let drained = self.synchronize();
        launched.and(drained)?;
        self.ready = Some(rows);
        self.output()
    }
    fn output_dim(&self) -> usize {
        match &self.backend {
            ProjectionBackend::Fp8 { kernel, .. } => kernel.info().output_dim as usize,
            ProjectionBackend::Trellis { weights, .. } => weights.shape[0],
        }
    }
    pub fn output(&self) -> Result<CuteafdDeviceBuffer> {
        let rows = self
            .ready
            .context("dSpark projection output is incomplete")?;
        let mut output = self.output.buffer;
        output.bytes = rows as usize * self.output_dim() * 2;
        Ok(output)
    }
}
impl Drop for DsparkProjection<'_, '_> {
    fn drop(&mut self) {
        fatal_drain(self.synchronize(), "dSpark projection");
        // SAFETY: owning stream has drained before executable retirement.
        fatal_drain(unsafe { self.graph.clear() }, "dSpark projection graphs");
    }
}

impl DsparkProjection<'_, '_> {
    pub fn visit_graph_banks(&mut self, f: &mut super::chain::GraphVisitor<'_>) -> Result<()> {
        f(self.standalone.device.id, "dspark_projection", false, &mut self.graph)?;
        Ok(())
    }
}
