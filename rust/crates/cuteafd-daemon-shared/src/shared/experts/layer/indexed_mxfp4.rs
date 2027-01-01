//! Indexed, ordered V4.1 MXFP4 launches. Both V41RoutePlan (decode) and
//! V4StreamPipeline/MoePrep (prefill) group by input ID and zero masked route
//! planes. Translate once before grouping so W13/S13/W2/S2 all use the same
//! physical slot. The inverse scatter still addresses the original top-k order.
//! The logical IDs remain intact for transport, accounting and the next epoch.
use super::{ExpertFormat, ExpertWeights};
use crate::shared::memory::device::Stream;
use anyhow::{ensure, Context, Result};
use cuteafd_core::ExpertGeometry;
use cuteafd_ffi::{
    expert_slots::{ExpertSlotMapper, SlotRoutes},
    CuteafdDeviceBuffer, V41ExpertInfo, V41ExpertKernel, V41ExpertLaunchArgs, V41ExpertOutputKind,
    V41_EXPERT_POINTER_COUNT,
};
use cuteafd_loader_io::formats::scale_codes::expert_planes;
use std::ffi::c_void;

fn check_planes(
    info: &V41ExpertInfo,
    width: usize,
    slots: usize,
    device: i32,
    planes: [(CuteafdDeviceBuffer, usize); 4],
) -> Result<()> {
    let geometry = ExpertGeometry::DEEPSEEK_V41;
    ensure!(
        device >= 0
            && info.hidden_size == geometry.hidden
            && info.experts == geometry.experts
            && info.topk == geometry.topk
            && (1..=info.experts as usize).contains(&slots)
            && info.logical_intermediate as usize == width
            && info.kernel_intermediate as usize == width,
        "indexed MXFP4 requires unpadded V4.1 backbone geometry"
    );
    let strides = expert_planes(info.hidden_size as usize, width, width)
        .context("invalid coded MXFP4 slot geometry")?;
    for ((buffer, stride), expected) in planes.into_iter().zip(strides) {
        ensure!(
            stride == expected
                && expected.checked_mul(slots) == Some(buffer.bytes)
                && buffer.device_id == device
                && !buffer.ptr.is_null()
                && (buffer.ptr as usize) % 16 == 0
                && (buffer.ptr as usize).checked_add(buffer.bytes).is_some(),
            "indexed MXFP4 plane does not match device, slot count or coded stride"
        );
    }
    Ok(())
}

impl ExpertWeights<'_> {
    /// Enqueue one decode or prefill launch into the kernel's FP32 route planes
    /// (tensor 41). Scratch, hidden (0) and routing weights (2) are already
    /// bound. The physical route workspace is private to this lane.
    ///
    /// # Safety
    /// Use a V4.1 ordered native kernel initialized on this stream's device.
    /// Obey the scratch/input contract of V41ExpertKernel::launch and keep
    /// weights, scratch, inputs, stream, map epoch and both libraries alive
    /// until completion, including failed submissions and captured replays.
    /// The route workspace and status must not alias weights, scratch or other
    /// inputs. Zero the sticky status before first use and reject all outputs
    /// on error. An intentional skip must be -1 in logical, never a map miss.
    pub unsafe fn launch_indexed_mxfp4(
        &self,
        kernel: &V41ExpertKernel<'_>,
        mapper: &ExpertSlotMapper<'_>,
        routes: SlotRoutes,
        mut tensors: [*mut c_void; V41_EXPERT_POINTER_COUNT],
        rows: u32,
        stream: &Stream<'_>,
    ) -> Result<()> {
        let info = kernel.info();
        ensure!(
            cuteafd_core::expert_geometry() == ExpertGeometry::DEEPSEEK_V41
                && self.format == ExpertFormat::Native
                && self.nvfp4.is_none()
                && kernel.output_kind() == V41ExpertOutputKind::Fp32Routes
                && routes.logical.device_id == stream.device.id
                && routes.slots == self.experts,
            "indexed MXFP4 requires matching native weights, routes and stream"
        );
        let (_, planes) = self.export_planes().context("expected flat MXFP4 planes")?;
        check_planes(
            info,
            self.layer.native_shard()?.width,
            self.experts,
            stream.device.id,
            planes,
        )?;
        self.bind_planes(kernel, &mut tensors)?;
        ensure!(
            (routes.physical.ptr as usize) % 16 == 0,
            "AOT route IDs require 16-byte alignment"
        );
        tensors[1] = routes.physical.ptr;
        let args = V41ExpertLaunchArgs::new(info, tensors, rows, stream.raw)?;
        stream.device.run(|| {
            // SAFETY: the pinned epoch and disjoint views are caller-owned.
            // Every emitted ID is -1 or below the physical count checked above.
            // Both programs read only slots referenced by valid grouped IDs.
            unsafe {
                mapper.enqueue(
                    routes,
                    rows as usize,
                    info.topk as usize,
                    info.experts as usize,
                    stream.raw,
                )?;
                kernel.launch(&args)
            }
        })
    }
}

#[cfg(test)]
#[path = "indexed_mxfp4_tests.rs"]
mod tests;
