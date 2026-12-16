//! Native shared-expert projections, packed scales and exclusive per-wave scratch.
use super::DsparkWeights;
use crate::families::deepseek_v41::v41_shared_ffn::{SharedFfn, SharedFfnStorage};
use crate::families::deepseek_v41::v41_tensors::NativeRtxTensors;
use crate::families::deepseek_v41::v41_trellis_core::DsparkDenseTrellisWeights;
use crate::shared::memory::Tag;
use crate::shared::memory::{DeviceAllocation, LoadStream};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary};
use std::ffi::c_void;

pub(super) fn packed_scale_bytes(library: &NativeLibrary) -> Result<usize> {
    let up = library.v41_fp8_matrix_info(16, 5120, 2304)?;
    let down = library.v41_fp8_matrix_info(16, 2304, 5120)?;
    usize::try_from((2 * up.packed_weight_scale_bytes + down.packed_weight_scale_bytes) * 3)
        .context("shared FFN packed scale budget overflow")
}
pub(super) fn pack_scales<'a>(
    library: &'a NativeLibrary,
    tensors: &NativeRtxTensors<'a>,
    arena: &crate::shared::memory::weight_arena::DeviceWeightArena<'a>,
) -> Result<[DeviceAllocation<'a>; 9]> {
    let up = library.v41_fp8_matrix_kernel(16, 5120, 2304)?;
    let down = library.v41_fp8_matrix_kernel(16, 2304, 5120)?;
    // The stream is declared after storage so error unwinding drains before free.
    let mut packed = Vec::with_capacity(9);
    let stream = LoadStream {
        library,
        raw: library.cuda_stream_create()?,
    };
    for stage in 0..3 {
        for (name, kernel) in [("w1", &up), ("w3", &up), ("w2", &down)] {
            packed.push(crate::families::deepseek_v41::weight_layout::allocation(
                library, Some(arena),
                &crate::families::deepseek_v41::weight_layout::packed_scale_name(
                    &format!("mtp.{stage}.ffn.shared_experts.{name}.weight")),
                kernel.info().packed_weight_scale_bytes as usize,
            )?);
            unsafe {
                crate::shared::experts::rtx::dense::v41_pack_scales(&kernel, 
                    tensors.get(&format!("mtp.{stage}.ffn.shared_experts.{name}.scale"))?,
                    packed.last().unwrap().buffer,
                    stream.raw,
                )?;
            }
        }
    }
    unsafe {
        library.cuda_stream_synchronize(stream.raw)?;
    }
    packed
        .try_into()
        .ok()
        .context("expected nine shared FFN scale buffers")
}

pub struct DsparkSharedFfn<'weights, 'library> {
    weights: &'weights DsparkWeights<'library>,
    stage: usize,
    inner: crate::families::deepseek_v41::v41_shared_ffn::SharedFfn<'weights, 'library>,
}
impl<'library> DsparkWeights<'library> {
    pub fn shared_ffn(
        &self,
        stage: usize,
        capacity: u32,
        budget: usize,
    ) -> Result<DsparkSharedFfn<'_, 'library>> {
        if let Some(trellis) = &self.trellis { return DsparkSharedFfn::new_trellis(self, trellis, stage, capacity, budget); }
        ensure!(stage < 3, "invalid shared FFN stage");
        Ok(DsparkSharedFfn {
            weights: self,
            stage,
            inner: crate::families::deepseek_v41::v41_shared_ffn::SharedFfn::new(
                self.library,
                &self.auxiliary,
                &format!("mtp.{stage}.ffn.shared_experts"),
                &self.shared_scales[stage * 3..stage * 3 + 3],
                capacity,
                budget,
            )?,
        })
    }
}
impl<'weights, 'library> DsparkSharedFfn<'weights, 'library> {
    pub fn trellis_device_bytes(
        library: &NativeLibrary,
        trellis: &DsparkDenseTrellisWeights<'_>,
        stage: usize,
        capacity: u32,
    ) -> Result<usize> {
        let s = trellis.stage(stage)?;
        SharedFfnStorage::trellis_storage_bytes(
            library,
            trellis.programs,
            [&s.shared[0], &s.shared[1], &s.shared[2]],
            capacity,
        )
    }

    pub fn new_trellis(
        weights: &'weights DsparkWeights<'library>,
        trellis: &'weights DsparkDenseTrellisWeights<'library>,
        stage: usize,
        capacity: u32,
        budget: usize,
    ) -> Result<Self> {
        ensure!(stage < 3, "invalid shared FFN stage");
        let s = trellis.stage(stage)?;
        Ok(Self {
            weights,
            stage,
            inner: SharedFfn::new_trellis(
                weights.library,
                trellis.programs,
                [&s.shared[0], &s.shared[1], &s.shared[2]],
                capacity,
                budget,
                Tag::drafter_workspace("v41/draft-shared-ffn"),
            )?,
        })
    }
}
impl DsparkSharedFfn<'_, '_> {
    pub fn device_bytes(library: &NativeLibrary, capacity: u32) -> Result<usize> {
        crate::families::deepseek_v41::v41_shared_ffn::SharedFfn::device_bytes(library, capacity)
    }
    pub(super) fn matches_stage(&self, weights: &DsparkWeights<'_>, stage: usize) -> bool {
        self.stage == stage && std::ptr::addr_eq(self.weights, weights)
    }
    pub(in crate::families::deepseek_v41::v41_experts) fn matches(
        &self,
        weights: &crate::families::deepseek_v41::v41_experts::ExpertWeights<'_>,
    ) -> bool {
        self.weights.full_expert(self.stage).is_some_and(|stage| std::ptr::eq(stage, weights))
    }
    /// Caller drains the stream before releasing the exclusive scratch borrow.
    pub(in crate::families::deepseek_v41::v41_experts) unsafe fn enqueue(
        &mut self,
        input: CuteafdDeviceBuffer,
        output: CuteafdDeviceBuffer,
        rows: u32,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe { self.inner.enqueue(input, output, rows, stream) }
    }
}
