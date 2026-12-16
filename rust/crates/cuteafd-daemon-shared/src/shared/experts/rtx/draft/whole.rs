//! Complete EXL3 draft experts on the drafter's own RTX.
use super::Layout;
use crate::shared::experts::{
    exl3::execution::Exl3Modules,
    rtx::{exl3::{Exl3Tp2, Exl3Tp2Weights}, ExpertInput, Routes, RtxExpertLayer, RtxShard},
};
use crate::shared::memory::{device::{Allocation, Device}, Tag};
use anyhow::{ensure, Result};
use cuteafd_ffi::{CuteafdDeviceBuffer, V41ExpertInputQuantizer, V41LocalExpertReducer};
use std::ffi::c_void;

/// One lane's draft experts. Quantizes the same FP8 K32 rows the rank pair runs, so one
/// and two cards share one input contract. The containing chain owns the stream.
pub struct Whole<'a> {
    experts: Exl3Tp2<'a>,
    wire: Allocation<'a>,
    output: Allocation<'a>,
    quantizer: V41ExpertInputQuantizer<'a>,
    reducer: V41LocalExpertReducer<'a>,
    device: Device<'a>,
    capacity: u32,
    layout: Layout,
}
impl<'a> Whole<'a> {
    /// `experts` is the EXL3 workspace with its FP32 token sums at `capacity` rows.
    pub fn device_bytes(experts: usize, capacity: u32, layout: Layout) -> Result<usize> {
        layout.validate()?;
        Ok(experts
            + capacity as usize * (layout.input_bytes()[0] + layout.geometry.row_bytes() as usize)
            + cuteafd_core::aligned_device::DEVICE_ALIGN_64K_PAD)
    }
    pub fn new(weights: &Exl3Tp2Weights<'a>, modules: Option<Vec<Exl3Modules<'a>>>, capacity: u32,
        layout: Layout) -> Result<Self> {
        layout.validate()?;
        ensure!(weights.layers().iter().copied().eq(0..layout.stages), "invalid draft EXL3 weights/layout");
        let device = weights.device();
        let experts = weights.with_max_rows(capacity as usize)?.execution_with_modules(modules)?;
        ensure!(experts.shard() == RtxShard::Whole && experts.uses_fp8_input(),
            "draft EXL3 experts hold another shard or input contract");
        let rows = capacity as usize;
        Ok(Self {
            experts,
            wire: Allocation::aligned_64k(device, rows * layout.input_bytes()[0], Tag::drafter_workspace("experts/draft-whole"))?,
            output: Allocation::new(device, rows * layout.geometry.row_bytes() as usize,
                Tag::drafter_workspace("experts/draft-whole"))?,
            quantizer: device.run(|| device.library.v41_expert_input_quantizer())?,
            reducer: device.library.v41_local_expert_reducer()?,
            device,
            capacity,
            layout,
        })
    }
    pub fn output(&self) -> CuteafdDeviceBuffer {
        self.output.buffer
    }
    /// # Safety
    /// Inputs (BF16 rows, route ids and weights), `shared` and the stream belong to this
    /// device and live through completion and graph lifetime. Prior use of this owner
    /// precedes this enqueue; the caller drains the stream before releasing anything.
    pub unsafe fn enqueue(&mut self, stage: usize, rows: u32, inputs: [CuteafdDeviceBuffer; 3],
        shared: CuteafdDeviceBuffer, stream: *mut c_void) -> Result<()> {
        ensure!(stage < self.layout.stages && rows > 0 && rows <= self.capacity, "invalid draft EXL3 stage/rows");
        let (row, routes) = (self.layout.geometry.row_bytes() as usize, self.layout.geometry.topk as usize * 4);
        for (buffer, width) in inputs.iter().zip([row, routes, routes]).chain([(&shared, row)]) {
            ensure!(buffer.device_id == self.device.id && buffer.bytes >= rows as usize * width,
                "draft EXL3 input device or size differs");
        }
        self.device.run(|| unsafe {
            self.quantizer.launch(inputs[0], self.wire.buffer, rows, stream)?;
            self.experts.enqueue(stage, rows as usize, ExpertInput::Fp8K32(self.wire.buffer.ptr),
                Routes { ids: inputs[1].ptr, weights: inputs[2].ptr }, stream, &mut || {})?;
            self.reducer.finish(self.experts.output().cast(), shared.ptr.cast(), self.output.buffer.ptr.cast(),
                rows, true, stream)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_card_adds_wire_and_finished_rows_to_the_expert_workspace() {
        let layout = Layout {
            geometry: cuteafd_core::ExpertGeometry { experts: 128, topk: 3, layers: 3,
                ..cuteafd_core::ExpertGeometry::DEEPSEEK_V41 },
            stages: 3,
            owner: 1,
        };
        for capacity in [16, 80, 256] {
            assert_eq!(
                Whole::device_bytes(1000, capacity, layout).unwrap(),
                1000 + capacity as usize * (5280 + 10240)
                    + cuteafd_core::aligned_device::DEVICE_ALIGN_64K_PAD
            );
        }
        assert!(Whole::device_bytes(1000, 16, Layout { stages: 2, ..layout }).is_err());
    }
}
