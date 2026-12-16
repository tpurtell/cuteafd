//! Shared native FP8 SwiGLU execution for backbone and dSpark weights.
use crate::shared::memory::Tag;
use crate::shared::memory::{DeviceAllocation, LoadStream};
use crate::families::deepseek_v41::v41_tensors::NativeRtxTensors;
use crate::families::deepseek_v41::v41_trellis_core;
use crate::shared::dense_trellis::{CoreWeights, Projection, ProjectionScratch};
use crate::shared::memory::device::Device;
use anyhow::{ensure, Result};
use cuteafd_ffi::dense_trellis::TrellisDType;
use cuteafd_ffi::programs::Programs;
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary, V41Fp8Plan, V41SharedSwiGlu};
use std::ffi::c_void;
use std::rc::Rc;

enum SharedFfnWeights<'weights, 'library> {
    Fp8 {
        _weights: &'weights NativeRtxTensors<'library>,
        scales: &'weights [DeviceAllocation<'library>],
        tensors: [CuteafdDeviceBuffer; 3],
    },
    Trellis([&'weights CoreWeights<'library>; 3]),
}

pub struct SharedFfn<'weights, 'library> {
    weights: SharedFfnWeights<'weights, 'library>,
    storage: Rc<SharedFfnStorage<'library>>,
}

enum SharedFfnStorageBackend<'library> {
    Fp8 {
        up_kernel: V41Fp8Plan<'library>,
        down_kernel: V41Fp8Plan<'library>,
        up_scratch: DeviceAllocation<'library>,
        down_scratch: DeviceAllocation<'library>,
        alpha: DeviceAllocation<'library>,
    },
    Trellis {
        up_proj: Projection<'library>,
        down_proj: Projection<'library>,
        up_scratch: ProjectionScratch<'library>,
        down_scratch: ProjectionScratch<'library>,
    },
}

/// Plain unit-cap scratch, used entirely on the containing shared wave's
/// single shared stream. No intermediate survives the FFN hook. Standalone
/// dSpark owners retain private storage and their existing external stream.
pub struct SharedFfnStorage<'library> {
    backend: SharedFfnStorageBackend<'library>,
    activation: V41SharedSwiGlu<'library>,
    gate: DeviceAllocation<'library>,
    up: DeviceAllocation<'library>,
    intermediate: DeviceAllocation<'library>,
    capacity: u32,
}
impl<'library> SharedFfnStorage<'library> {
    fn allocation_sizes(up: usize, down: usize, unit: u32) -> [usize; 6] {
        [up, down, 4, unit as usize * 4608, unit as usize * 4608, unit as usize * 4608]
    }
    pub fn storage_bytes(library: &NativeLibrary, unit: u32) -> Result<usize> {
        ensure!((1..=4096).contains(&unit), "invalid shared FFN unit");
        Ok(Self::allocation_sizes(
            library.v41_fp8_matrix_plan_info(unit, 5120, 2304)?.scratch_bytes as usize,
            library.v41_fp8_matrix_plan_info(unit, 2304, 5120)?.scratch_bytes as usize, unit)
            .into_iter().sum::<usize>() + cuteafd_core::aligned_device::DEVICE_ALIGN_64K_PAD)
    }
    pub fn trellis_storage_bytes(
        library: &NativeLibrary,
        programs: &Programs<'_>,
        weights: [&CoreWeights<'_>; 3],
        unit: u32,
    ) -> Result<usize> {
        ensure!((1..=4096).contains(&unit), "invalid shared FFN unit");
        let device = Device { library, id: weights[0].payload.buffer.device_id };
        let up = v41_trellis_core::scratch_bytes_for_weights(device, programs, weights[0], unit as usize, TrellisDType::Bf16)?;
        let down = v41_trellis_core::scratch_bytes_for_weights(device, programs, weights[2], unit as usize, TrellisDType::Bf16)?;
        Ok(up + down + unit as usize * 4608 * 3 + cuteafd_core::aligned_device::DEVICE_ALIGN_64K_PAD)
    }
    pub fn new(library: &'library NativeLibrary, unit: u32) -> Result<Rc<Self>> {
        Self::storage_bytes(library, unit)?;
        let up_kernel = library.v41_fp8_matrix_plan(unit, 5120, 2304)?;
        let down_kernel = library.v41_fp8_matrix_plan(unit, 2304, 5120)?;
        let [up, down, alpha, gate, intermediate_up, intermediate] = Self::allocation_sizes(
            up_kernel.info().scratch_bytes as usize, down_kernel.info().scratch_bytes as usize, unit);
        let up_scratch = DeviceAllocation::new(library, up, Tag::workspace("v41/shared-ffn"))?;
        let down_scratch = DeviceAllocation::new(library, down, Tag::workspace("v41/shared-ffn"))?;
        let alpha_alloc = DeviceAllocation::new(library, alpha, Tag::workspace("v41/shared-ffn"))?;
        let stream = LoadStream { library, raw: library.cuda_stream_create()? };
        // SAFETY: initialization only touches owned buffers; drain on failure too.
        let initialized = unsafe {
            up_kernel.initialize_scratch(up_scratch.buffer, alpha_alloc.buffer, stream.raw)
                .and_then(|()| down_kernel.initialize_scratch(down_scratch.buffer, alpha_alloc.buffer, stream.raw))
        };
        initialized.and(unsafe { library.cuda_stream_synchronize(stream.raw) })?;
        Ok(Rc::new(Self {
            backend: SharedFfnStorageBackend::Fp8 {
                up_kernel,
                down_kernel,
                up_scratch,
                down_scratch,
                alpha: alpha_alloc,
            },
            activation: library.v41_shared_swiglu()?,
            gate: DeviceAllocation::new(library, gate, Tag::workspace("v41/shared-ffn"))?,
            up: DeviceAllocation::new(library, intermediate_up, Tag::workspace("v41/shared-ffn"))?,
            intermediate: DeviceAllocation::aligned_64k(library, intermediate, Tag::workspace("v41/shared-ffn"))?,
            capacity: unit,
        }))
    }
    pub fn new_trellis(
        library: &'library NativeLibrary,
        programs: &'library Programs<'library>,
        weights: [&CoreWeights<'_>; 3],
        unit: u32,
        tag: Tag,
    ) -> Result<Rc<Self>> {
        ensure!((1..=4096).contains(&unit), "invalid shared FFN unit");
        let device = Device { library, id: library.cuda_get_device()? };
        let up_proj = v41_trellis_core::load_projection(device, programs, weights[0], unit as usize, TrellisDType::Bf16)?;
        let down_proj = v41_trellis_core::load_projection(device, programs, weights[2], unit as usize, TrellisDType::Bf16)?;
        let up_scratch = v41_trellis_core::allocate_packed_scratch(device, &up_proj, unit as usize, tag)?;
        let down_scratch = v41_trellis_core::allocate_packed_scratch(device, &down_proj, unit as usize, tag)?;
        let plane = unit as usize * 4608;
        Ok(Rc::new(Self {
            backend: SharedFfnStorageBackend::Trellis {
                up_proj,
                down_proj,
                up_scratch,
                down_scratch,
            },
            activation: library.v41_shared_swiglu()?,
            gate: DeviceAllocation::new(library, plane, tag)?,
            up: DeviceAllocation::new(library, plane, tag)?,
            intermediate: DeviceAllocation::aligned_64k(library, plane, tag)?,
            capacity: unit,
        }))
    }
}
impl<'weights, 'library> SharedFfn<'weights, 'library> {
    /// # Safety
    /// All consumers of this workspace are drained. Any cached external graphs
    /// retain their original weights/scales and are selected by that binding.
    pub unsafe fn rebind(
        &mut self,
        weights: &'weights NativeRtxTensors<'library>,
        prefix: &str,
        scales: &'weights [DeviceAllocation<'library>],
    ) -> Result<()> {
        ensure!(scales.len() == 3, "shared FFN requires three packed scales");
        let SharedFfnWeights::Fp8 { tensors: current_tensors, scales: current_scales, .. } = &self.weights else {
            anyhow::bail!("cannot rebind EXL3 shared FFN to FP8 weights");
        };
        let tensors = [
            weights.get(&format!("{prefix}.w1.weight"))?,
            weights.get(&format!("{prefix}.w3.weight"))?,
            weights.get(&format!("{prefix}.w2.weight"))?,
        ];
        for i in 0..3 {
            ensure!(
                tensors[i].bytes == current_tensors[i].bytes
                    && tensors[i].device_id == self.storage.gate.buffer.device_id
                    && scales[i].buffer.bytes == current_scales[i].buffer.bytes
                    && scales[i].buffer.device_id == self.storage.gate.buffer.device_id,
                "shared FFN rebound weight extent or device differs"
            );
        }
        self.weights = SharedFfnWeights::Fp8 { _weights: weights, scales, tensors };
        Ok(())
    }
    /// # Safety
    /// All consumers of this workspace are drained. Cached graphs retain their original weights.
    pub unsafe fn rebind_trellis(&mut self, weights: [&'weights CoreWeights<'library>; 3]) -> Result<()> {
        let SharedFfnWeights::Trellis(current) = &self.weights else {
            anyhow::bail!("cannot rebind FP8 shared FFN to EXL3 weights");
        };
        for i in 0..3 {
            v41_trellis_core::ensure_compatible_weights(current[i], weights[i], "shared FFN")?;
            ensure!(
                weights[i].payload.buffer.device_id == self.storage.gate.buffer.device_id,
                "shared FFN rebound EXL3 weight device differs"
            );
        }
        self.weights = SharedFfnWeights::Trellis(weights);
        Ok(())
    }
    pub fn new(
        library: &'library NativeLibrary,
        weights: &'weights NativeRtxTensors<'library>,
        prefix: &str,
        scales: &'weights [DeviceAllocation<'library>],
        capacity: u32,
        budget: usize,
    ) -> Result<Self> {
        ensure!(scales.len() == 3, "shared FFN requires three packed scales");
        ensure!(
            Self::device_bytes(library, capacity)? <= budget,
            "shared FFN exceeds budget"
        );
        Self::on_storage(library, weights, prefix, scales, SharedFfnStorage::new(library, capacity)?)
    }
    pub fn new_trellis(
        library: &'library NativeLibrary,
        programs: &'library Programs<'library>,
        weights: [&'weights CoreWeights<'library>; 3],
        capacity: u32,
        budget: usize,
        tag: Tag,
    ) -> Result<Self> {
        ensure!(
            SharedFfnStorage::trellis_storage_bytes(library, programs, weights, capacity)? <= budget,
            "EXL3 shared FFN exceeds budget"
        );
        Self::on_storage_trellis(
            weights,
            SharedFfnStorage::new_trellis(library, programs, weights, capacity, tag)?,
        )
    }
    pub fn on_storage(
        _library: &'library NativeLibrary,
        weights: &'weights NativeRtxTensors<'library>,
        prefix: &str,
        scales: &'weights [DeviceAllocation<'library>],
        storage: Rc<SharedFfnStorage<'library>>,
    ) -> Result<Self> {
        ensure!(scales.len() == 3, "shared FFN requires three packed scales");
        ensure!(
            matches!(storage.backend, SharedFfnStorageBackend::Fp8 { .. }),
            "shared FFN storage backend differs from FP8 weights"
        );
        Ok(Self {
            weights: SharedFfnWeights::Fp8 {
                _weights: weights,
                scales,
                tensors: [
                    weights.get(&format!("{prefix}.w1.weight"))?,
                    weights.get(&format!("{prefix}.w3.weight"))?,
                    weights.get(&format!("{prefix}.w2.weight"))?,
                ],
            },
            storage,
        })
    }
    pub fn on_storage_trellis(
        weights: [&'weights CoreWeights<'library>; 3],
        storage: Rc<SharedFfnStorage<'library>>,
    ) -> Result<Self> {
        ensure!(
            matches!(storage.backend, SharedFfnStorageBackend::Trellis { .. }),
            "shared FFN storage backend differs from EXL3 weights"
        );
        for w in weights {
            ensure!(
                w.payload.buffer.device_id == storage.gate.buffer.device_id,
                "shared FFN EXL3 weight device differs"
            );
        }
        Ok(Self {
            weights: SharedFfnWeights::Trellis(weights),
            storage,
        })
    }
}
impl SharedFfn<'_, '_> {
    pub fn device_bytes(library: &NativeLibrary, capacity: u32) -> Result<usize> {
        SharedFfnStorage::storage_bytes(library, capacity)
    }
    pub fn intermediates(&self) -> [CuteafdDeviceBuffer; 3] {
        [self.storage.gate.buffer, self.storage.up.buffer, self.storage.intermediate.buffer]
    }
    /// Enqueue on the owning expert wave stream; the caller must drain even on
    /// failure before releasing this exclusive borrow of scratch.
    pub unsafe fn enqueue(
        &mut self,
        input: CuteafdDeviceBuffer,
        output: CuteafdDeviceBuffer,
        rows: u32,
        stream: *mut c_void,
    ) -> Result<()> {
        ensure!(
            rows > 0 && rows <= self.storage.capacity,
            "shared FFN rows exceed capacity"
        );
        unsafe { self.enqueue_up(input, rows, stream)?; self.enqueue_down(output, rows, stream) }
    }
    pub unsafe fn enqueue_up(&self, input: CuteafdDeviceBuffer, rows: u32, stream: *mut c_void) -> Result<()> {
        ensure!(rows > 0 && rows <= self.storage.capacity, "shared FFN rows exceed capacity");
        match (&self.storage.backend, &self.weights) {
            (
                SharedFfnStorageBackend::Fp8 { up_kernel, up_scratch, alpha, .. },
                SharedFfnWeights::Fp8 { scales, tensors, .. },
            ) => unsafe {
                up_kernel.launch(
                    input,
                    tensors[0],
                    scales[0].buffer,
                    up_scratch.buffer,
                    alpha.buffer,
                    self.storage.gate.buffer,
                    rows,
                    stream,
                )?;
                up_kernel.launch(
                    input,
                    tensors[1],
                    scales[1].buffer,
                    up_scratch.buffer,
                    alpha.buffer,
                    self.storage.up.buffer,
                    rows,
                    stream,
                )?;
            },
            (
                SharedFfnStorageBackend::Trellis { up_proj, up_scratch, .. },
                SharedFfnWeights::Trellis(weights),
            ) => {
                up_proj.local(rows as usize, input, weights[0], up_scratch, self.storage.gate.buffer, stream)?;
                up_proj.local(rows as usize, input, weights[1], up_scratch, self.storage.up.buffer, stream)?;
            }
            _ => anyhow::bail!("shared FFN storage and weight backends differ"),
        }
        unsafe {
            self.storage.activation.launch(
                self.storage.gate.buffer,
                self.storage.up.buffer,
                self.storage.intermediate.buffer,
                rows,
                stream,
            )
        }
    }
    pub unsafe fn enqueue_down(&self, output: CuteafdDeviceBuffer, rows: u32, stream: *mut c_void) -> Result<()> {
        ensure!(rows > 0 && rows <= self.storage.capacity, "shared FFN rows exceed capacity");
        match (&self.storage.backend, &self.weights) {
            (
                SharedFfnStorageBackend::Fp8 { down_kernel, down_scratch, alpha, .. },
                SharedFfnWeights::Fp8 { scales, tensors, .. },
            ) => unsafe {
                down_kernel.launch(
                    self.storage.intermediate.buffer,
                    tensors[2],
                    scales[2].buffer,
                    down_scratch.buffer,
                    alpha.buffer,
                    output,
                    rows,
                    stream,
                )
            },
            (
                SharedFfnStorageBackend::Trellis { down_proj, down_scratch, .. },
                SharedFfnWeights::Trellis(weights),
            ) => down_proj.local(
                rows as usize,
                self.storage.intermediate.buffer,
                weights[2],
                down_scratch,
                output,
                stream,
            ),
            _ => anyhow::bail!("shared FFN storage and weight backends differ"),
        }
    }
}

#[cfg(test)]
mod storage_bytes_tests {
    use super::*;
    #[test]
    fn shared_ffn_storage_bytes_equal_planned_allocations() {
        for unit in [4096, 2752, 2048] {
            let sizes = SharedFfnStorage::allocation_sizes(123, 456, unit);
            assert_eq!(sizes.into_iter().sum::<usize>(), 123 + 456 + 4 + unit as usize * 13824);
        }
    }
}
