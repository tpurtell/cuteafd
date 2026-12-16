//! Inverse RoPE -> grouped FP8 wo_a -> native FP8 wo_b in caller stream order.
use crate::shared::decode_graph::{fatal_drain, BindingGraphs};
use super::{DsparkProjection, DsparkWeights, ProjectionKind};
use crate::families::deepseek_v41::v41_trellis_core::{self, DsparkDenseTrellisWeights};
use crate::shared::dense_trellis::{CoreWeights, Projection, ProjectionScratch};
use crate::shared::memory::device::Device;
use crate::shared::memory::Tag;
use crate::shared::memory::{DeviceAllocation, LoadStream};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::dense_trellis::TrellisDType;
use cuteafd_ffi::{
    CuteafdDeviceBuffer, NativeLibrary, V41AttentionOps, V41Fp8Plan, V41PeerCopy,
};
use std::ffi::c_void;

enum GroupedOutputBackend<'weights, 'library> {
    Fp8 {
        grouped: V41Fp8Plan<'library>,
        grouped_scratch: DeviceAllocation<'library>,
        alpha: DeviceAllocation<'library>,
        scales: CuteafdDeviceBuffer,
        weight: CuteafdDeviceBuffer,
    },
    Trellis {
        wo_a_proj: Projection<'library>,
        wo_a_scratch: ProjectionScratch<'library>,
        wo_a: &'weights [CoreWeights<'library>; v41_trellis_core::WO_A_SLICES],
        norm: V41AttentionOps<'library>,
        row_copy: V41PeerCopy<'library>,
        rope_rotated: DeviceAllocation<'library>,
        slice_in: DeviceAllocation<'library>,
        slice_out: DeviceAllocation<'library>,
    },
}

pub struct DsparkAttentionOutput<'weights, 'library> {
    standalone: &'weights crate::shared::memory::StandaloneStream<'library>,
    backend: GroupedOutputBackend<'weights, 'library>,
    projection: DsparkProjection<'weights, 'library>,
    input: DeviceAllocation<'library>,
    frequencies: DeviceAllocation<'library>,
    capacity: u32,
    graph: BindingGraphs<'library, u32>,
    ready: Option<u32>,
}
impl<'library> DsparkWeights<'library> {
    pub fn attention_output(
        &self,
        stage: usize,
        capacity: u32,
        budget: usize,
    ) -> Result<DsparkAttentionOutput<'_, 'library>> {
        if let Some(trellis) = &self.trellis { return DsparkAttentionOutput::new_trellis(self, trellis, stage, capacity, budget); }
        ensure!(stage < 3, "invalid dSpark attention output stage");
        let library = self.library;
        ensure!(
            DsparkAttentionOutput::device_bytes(library, capacity)? <= budget,
            "dSpark attention output exceeds budget"
        );
        let grouped = library.v41_fp8_matrix_plan(capacity, 32768, 8192)?;
        let grouped_scratch = DeviceAllocation::new(library, grouped.info().scratch_bytes as usize, Tag::drafter_workspace("v41/draft-attention-output"))?;
        let alpha = DeviceAllocation::new(library, 4, Tag::drafter_workspace("v41/draft-attention-output"))?;
        let stream = LoadStream { library, raw: library.cuda_stream_create()? };
        let initialized = unsafe { grouped.initialize_scratch(grouped_scratch.buffer, alpha.buffer, stream.raw) };
        initialized.and(unsafe { library.cuda_stream_synchronize(stream.raw) })?;
        let projection = self.projection(
            ProjectionKind::OutputB(stage),
            capacity,
            DsparkProjection::device_bytes(library, ProjectionKind::OutputB(stage), capacity)?,
        )?;
        Ok(DsparkAttentionOutput {
            standalone: &self.standalone,
            backend: GroupedOutputBackend::Fp8 {
                grouped,
                grouped_scratch,
                alpha,
                scales: self.grouped_output_scales[stage].buffer,
                weight: self.auxiliary.get(&format!("mtp.{stage}.attn.wo_a.weight"))?,
            },
            projection,
            input: DeviceAllocation::aligned_64k(library, capacity as usize * 65536, Tag::drafter_workspace("v41/draft-attention-output"))?,
            frequencies: DeviceAllocation::new(library, capacity as usize * 256, Tag::drafter_workspace("v41/draft-attention-output"))?,
            capacity,
            graph: BindingGraphs::new(library, "dspark_attention_output")?,
            ready: None,
        })
    }
}
impl<'weights, 'library> DsparkAttentionOutput<'weights, 'library> {
    pub fn trellis_additional_bytes(
        library: &NativeLibrary,
        trellis: &DsparkDenseTrellisWeights<'_>,
        stage: usize,
        capacity: u32,
    ) -> Result<usize> {
        ensure!((1..=4096).contains(&capacity), "invalid dSpark attention output capacity");
        let wo_a = &trellis.stage(stage)?.wo_a[0];
        let device = Device { library, id: wo_a.payload.buffer.device_id };
        let scratch = v41_trellis_core::scratch_bytes_for_weights(
            device,
            trellis.programs,
            wo_a,
            capacity as usize,
            TrellisDType::Bf16,
        )?;
        Ok(scratch
            + capacity as usize * (65536 + 256 + v41_trellis_core::WO_A_SLICE_STAGING_ROW_BYTES)
            + 2 * cuteafd_core::aligned_device::DEVICE_ALIGN_64K_PAD)
    }

    pub fn trellis_device_bytes(
        library: &NativeLibrary,
        trellis: &DsparkDenseTrellisWeights<'_>,
        stage: usize,
        capacity: u32,
    ) -> Result<usize> {
        DsparkProjection::trellis_device_bytes(library, trellis, ProjectionKind::OutputB(stage), capacity, false)?
            .checked_add(Self::trellis_additional_bytes(library, trellis, stage, capacity)?)
            .context("EXL3 dSpark attention output storage overflow")
    }

    pub fn new_trellis(
        weights: &'weights DsparkWeights<'library>,
        trellis: &'weights DsparkDenseTrellisWeights<'library>,
        stage: usize,
        capacity: u32,
        budget: usize,
    ) -> Result<Self> {
        ensure!(stage < 3, "invalid dSpark attention output stage");
        let library = weights.library;
        ensure!(
            Self::trellis_device_bytes(library, trellis, stage, capacity)? <= budget,
            "EXL3 dSpark attention output exceeds budget"
        );
        let stage_weights = trellis.stage(stage)?;
        let device = Device { library, id: library.cuda_get_device()? };
        let tag = Tag::drafter_workspace("v41/draft-attention-output");
        let wo_a_proj = v41_trellis_core::load_projection(
            device, trellis.programs, &stage_weights.wo_a[0], capacity as usize, TrellisDType::Bf16,
        )?;
        let wo_a_scratch = v41_trellis_core::allocate_packed_scratch(device, &wo_a_proj, capacity as usize, tag)?;
        let wo_b_budget = DsparkProjection::trellis_device_bytes(
            library, trellis, ProjectionKind::OutputB(stage), capacity, false,
        )?;
        // SAFETY: `external` is `None`; projection owns its input buffer.
        let projection = unsafe {
            DsparkProjection::new_trellis(weights, trellis, ProjectionKind::OutputB(stage), capacity, None, wo_b_budget)?
        };
        Ok(Self {
            standalone: &weights.standalone,
            backend: GroupedOutputBackend::Trellis {
                wo_a_proj,
                wo_a_scratch,
                wo_a: &stage_weights.wo_a,
                norm: library.v41_attention_ops()?,
                row_copy: library.v41_peer_copy()?,
                rope_rotated: DeviceAllocation::new(library, capacity as usize * v41_trellis_core::WO_A_FULL_IN_ROW_BYTES, tag)?,
                slice_in: DeviceAllocation::aligned_64k(library, capacity as usize * v41_trellis_core::WO_A_SLICE_IN_ROW_BYTES, tag)?,
                slice_out: DeviceAllocation::new(library, capacity as usize * v41_trellis_core::WO_A_SLICE_OUT_ROW_BYTES, tag)?,
            },
            projection,
            input: DeviceAllocation::aligned_64k(library, capacity as usize * 65536, tag)?,
            frequencies: DeviceAllocation::new(library, capacity as usize * 256, tag)?,
            capacity,
            graph: BindingGraphs::new(library, "dspark_attention_output")?,
            ready: None,
        })
    }
}
impl DsparkAttentionOutput<'_, '_> {
    // Extra storage beyond the already-budgeted OutputB projection owner.
    pub fn additional_bytes(library: &NativeLibrary, capacity: u32) -> Result<usize> {
        ensure!(
            (1..=4096).contains(&capacity),
            "invalid dSpark attention output capacity"
        );
        Ok(library.v41_fp8_matrix_plan_info(capacity, 32768, 8192)?.scratch_bytes as usize
            + 4
            + capacity as usize * (65536 + 256)
            + cuteafd_core::aligned_device::DEVICE_ALIGN_64K_PAD)
    }
    pub fn device_bytes(library: &NativeLibrary, capacity: u32) -> Result<usize> {
        DsparkProjection::device_bytes(library, ProjectionKind::OutputB(0), capacity)?
            .checked_add(Self::additional_bytes(library, capacity)?)
            .context("dSpark attention output storage overflow")
    }
    pub(super) fn output_storage(&self)->CuteafdDeviceBuffer {self.projection.output_storage()}
    pub fn input(&self) -> CuteafdDeviceBuffer {
        self.input.buffer
    }
    pub fn frequencies(&self) -> CuteafdDeviceBuffer {
        self.frequencies.buffer
    }
    fn synchronize(&self) -> Result<()> {
        self.standalone.drain()
    }
    /// # Safety
    /// Inputs/frequencies must be initialized on this device. A containing owner
    /// must drain the supplied stream before ending the exclusive borrow.
    pub(super) unsafe fn enqueue(&mut self, rows: u32, stream: *mut c_void) -> Result<()> {
        self.ready = None;
        ensure!(
            (1..=self.capacity).contains(&rows),
            "invalid dSpark attention output rows"
        );
        unsafe {
            match &self.backend {
                GroupedOutputBackend::Fp8 { grouped, grouped_scratch, alpha, scales, weight } => {
                    grouped.launch_rope(
                        self.input.buffer,
                        self.frequencies.buffer,
                        *weight,
                        *scales,
                        grouped_scratch.buffer,
                        alpha.buffer,
                        self.projection.input(),
                        rows,
                        stream,
                    )?;
                }
                GroupedOutputBackend::Trellis {
                    wo_a_proj,
                    wo_a_scratch,
                    wo_a,
                    norm,
                    row_copy,
                    rope_rotated,
                    slice_in,
                    slice_out,
                } => {
                    v41_trellis_core::enqueue_grouped_wo_a(
                        norm,
                        row_copy,
                        wo_a_proj,
                        wo_a_scratch,
                        wo_a,
                        self.input.buffer,
                        self.frequencies.buffer,
                        rope_rotated.buffer,
                        slice_in.buffer,
                        slice_out.buffer,
                        self.projection.input(),
                        rows,
                        stream,
                    )?;
                }
            }
            self.projection.enqueue(
                self.projection.input(),
                self.projection.output_storage(),
                rows,
                stream,
            )
        }
    }
    /// # Safety
    /// Initialize finite BF16 attention outputs and per-row FP32 complex frequencies,
    /// finish producer writes, and serialize raw view reuse through completion.
    pub unsafe fn execute(&mut self, rows: u32) -> Result<CuteafdDeviceBuffer> {
        let launched = unsafe { self.enqueue(rows, self.standalone.get()?.raw) };
        let drained = self.synchronize();
        launched.and(drained)?;
        self.ready = Some(rows);
        self.output()
    }
    /// # Safety
    /// Same input contract as execute, using the captured row count.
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
    pub fn output(&self) -> Result<CuteafdDeviceBuffer> {
        let rows = self
            .ready
            .context("dSpark attention output is incomplete")?;
        let mut output = self.projection.output_storage();
        output.bytes = rows as usize * 10240;
        Ok(output)
    }
}
impl Drop for DsparkAttentionOutput<'_, '_> {
    fn drop(&mut self) {
        fatal_drain(self.synchronize(), "dSpark attention_output");
        // SAFETY: owning stream has drained before executable retirement.
        fatal_drain(unsafe { self.graph.clear() }, "dSpark attention_output graphs");
    }
}

pub(super) fn pack_grouped_scales<'a>(
    library: &'a NativeLibrary,
    tensors: &crate::families::deepseek_v41::v41_tensors::NativeRtxTensors<'a>,
    arena: &crate::shared::memory::weight_arena::DeviceWeightArena<'a>,
) -> Result<[DeviceAllocation<'a>; 3]> {
    let mut output = Vec::with_capacity(3);
    // Drain before destinations are released on any failed load.
    let stream = LoadStream {
        library,
        raw: library.cuda_stream_create()?,
    };
    for stage in 0..3 {
        output.push(crate::families::deepseek_v41::weight_layout::allocation(library, Some(arena),
            &crate::families::deepseek_v41::weight_layout::packed_scale_name(
                &format!("mtp.{stage}.attn.wo_a.weight")), 1048576)?);
        unsafe {
            crate::shared::experts::rtx::dense::v41_pack_scales(&library.v41_fp8_matrix_kernel(1, 32768, 8192)?,
                tensors.get(&format!("mtp.{stage}.attn.wo_a.scale"))?,
                output.last().unwrap().buffer,
                stream.raw,
            )?;
        }
    }
    unsafe {
        library.cuda_stream_synchronize(stream.raw)?;
    }
    output
        .try_into()
        .ok()
        .context("expected three grouped output scale allocations")
}

impl DsparkAttentionOutput<'_, '_> {
    pub fn visit_graph_banks(&mut self, f: &mut super::chain::GraphVisitor<'_>) -> Result<()> {
        f(self.standalone.device.id, "dspark_attention_output", false, &mut self.graph)?;
        self.projection.visit_graph_banks(f)?;
        Ok(())
    }
}
