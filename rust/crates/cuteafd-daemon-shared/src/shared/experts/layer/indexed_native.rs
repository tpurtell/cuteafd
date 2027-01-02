//! Translate IDs before either direct decode or grouped prefill. MXFP4 and
//! NVFP4 use the same ordered route ABI. W4A4 uses the translated ID for
//! both packed matrix pairs and all four per-expert calibration vectors.
//! The logical IDs remain intact for transport, accounting and the next epoch.
use super::super::cache::nvfp4_repack::{executor::resident_width, sizes, Nvfp4Planes};
use super::{ExpertFormat, ExpertWeights};
use crate::shared::memory::device::{Device, Stream};
use anyhow::{ensure, Context, Result};
use cuteafd_core::ExpertGeometry;
use cuteafd_ffi::{
    expert_slots::{ExpertSlotMapper, SlotRoutes},
    CuteafdDeviceBuffer, V41ExpertInfo, V41ExpertKernel, V41ExpertLaunchArgs, V41ExpertOutputKind,
    V41_EXPERT_POINTER_COUNT,
};
use cuteafd_loader_io::formats::scale_codes::expert_planes;
use std::ffi::c_void;

fn check_geometry(info: &V41ExpertInfo, width: usize, slots: usize, device: i32) -> Result<()> {
    let geometry = ExpertGeometry::DEEPSEEK_V41;
    ensure!(
        device >= 0
            && info.hidden_size == geometry.hidden
            && info.experts == geometry.experts
            && info.topk == geometry.topk
            && (1..=info.experts as usize).contains(&slots)
            && info.logical_intermediate as usize == width
            && info.kernel_intermediate as usize == width,
        "indexed native experts require unpadded V4.1 backbone geometry"
    );
    Ok(())
}

fn check_buffer(
    buffer: CuteafdDeviceBuffer,
    expected: usize,
    slots: usize,
    device: i32,
) -> Result<()> {
    // AOT assumes 16-byte bases even for scalar FP32 calibration vectors.
    // The per-slot stride remains four bytes for those vectors.
    ensure!(
        expected.checked_mul(slots) == Some(buffer.bytes)
            && buffer.device_id == device
            && !buffer.ptr.is_null()
            && (buffer.ptr as usize) % 16 == 0
            && (buffer.ptr as usize).checked_add(buffer.bytes).is_some(),
        "indexed expert plane does not match device, slot count or stride"
    );
    Ok(())
}

fn check_planes(
    info: &V41ExpertInfo,
    width: usize,
    slots: usize,
    device: i32,
    planes: [(CuteafdDeviceBuffer, usize); 4],
) -> Result<()> {
    check_geometry(info, width, slots, device)?;
    ensure!(
        info.input_dtype == 7,
        "indexed MXFP4 requires K32 FP8 input"
    );
    let strides = expert_planes(info.hidden_size as usize, width, width)
        .context("invalid coded MXFP4 slot geometry")?;
    for ((buffer, stride), expected) in planes.into_iter().zip(strides) {
        ensure!(stride == expected, "invalid MXFP4 coded stride");
        check_buffer(buffer, expected, slots, device)?;
    }
    Ok(())
}

fn check_nvfp4(
    info: &V41ExpertInfo,
    width: usize,
    slots: usize,
    device: i32,
    planes: Nvfp4Planes,
) -> Result<()> {
    check_geometry(info, width, slots, device)?;
    ensure!(info.input_dtype == 1, "indexed W4A4 requires BF16 input");
    for (buffer, stride) in planes
        .into_iter()
        .zip(sizes(info.hidden_size as usize, width)?)
    {
        check_buffer(buffer, stride, slots, device)?;
    }
    Ok(())
}

impl ExpertWeights<'_> {
    /// Export the eight native slices for a transfer. Retain the resident
    /// owner and its read epoch until all reads are fenced.
    pub fn nvfp4_slot(&self, device: Device<'_>, slot: usize) -> Result<Nvfp4Planes> {
        let geometry = ExpertGeometry::DEEPSEEK_V41;
        let (planes, slots) = self.nvfp4_planes()?;
        ensure!(
            device.id >= 0 && slot < slots && slots <= geometry.experts as usize,
            "invalid NVFP4 slot"
        );
        let strides = sizes(geometry.hidden as usize, resident_width(self.layer)?)?;
        for (p, stride) in planes.iter().zip(strides) {
            ensure!(
                std::ptr::eq(p.library, device.library),
                "wrong NVFP4 library"
            );
            check_buffer(p.buffer, stride, slots, device.id)?;
        }
        Ok(std::array::from_fn(|i| {
            let b = planes[i].buffer;
            CuteafdDeviceBuffer {
                ptr: b.ptr.wrapping_byte_add(slot * strides[i]),
                bytes: strides[i],
                ..b
            }
        }))
    }

    fn nvfp4_planes(&self) -> Result<([&super::ResidentPlane<'_>; 8], usize)> {
        ensure!(
            self.format == ExpertFormat::Nvfp4,
            "expected NVFP4 resident weights"
        );
        let side = self.nvfp4.as_ref().context("missing NVFP4 calibration")?;
        let [w13, s13, w2, s2] = &self.buffers;
        Ok((
            [
                w13,
                s13,
                w2,
                s2,
                &side.alphas,
                &side.down_alphas,
                &side.input_scales,
                &side.down_input_scales,
            ],
            self.experts,
        ))
    }

    /// Enqueue one decode or prefill launch into the kernel's ordered routes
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
    pub unsafe fn launch_indexed_native(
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
                && routes.logical.device_id == stream.device.id
                && routes.slots == self.experts,
            "indexed native experts require matching weights, routes and stream"
        );
        routes.validate(rows as usize, info.topk as usize, info.experts as usize)?;
        let width = self.layer.native_shard()?.width;
        match (self.format, &self.nvfp4, kernel.output_kind()) {
            (ExpertFormat::Native, None, V41ExpertOutputKind::Fp32Routes) => {
                let (_, planes) = self.export_planes().context("expected flat MXFP4 planes")?;
                check_planes(info, width, self.experts, stream.device.id, planes)?;
            }
            (ExpertFormat::Nvfp4, Some(_), V41ExpertOutputKind::Bf16Routes) => {
                ensure!(
                    !kernel.nvfp4_shared_input()?,
                    "indexed W4A4 requires per-expert input scales"
                );
                let (planes, slots) = self.nvfp4_planes()?;
                check_nvfp4(
                    info,
                    width,
                    slots,
                    stream.device.id,
                    planes.map(|p| p.buffer),
                )?;
            }
            _ => anyhow::bail!("incompatible indexed native weights or output kind"),
        }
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
#[path = "indexed_native_tests.rs"]
mod tests;
