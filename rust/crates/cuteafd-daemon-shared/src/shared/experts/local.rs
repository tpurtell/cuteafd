//! One lane's local routed-expert scratch; both lanes share immutable weights.
use super::exl3::execution::{Exl3Modules, Exl3Prefill};
use super::layer::{ExpertLayer, ExpertWeights};
use super::rtx::{
    exl3::{Exl3Tp2, Exl3Tp2Weights},
    ExpertInput, Routes, RtxExpertLayer, RtxSelectionPolicy, RtxShard,
};
use super::ExpertReductionPlan;
use crate::shared::memory::{DeviceAllocation, LoadStream};
use anyhow::{ensure, Context, Result};
use cuteafd_core::ExpertGeometry;
use cuteafd_ffi::{
    CuteafdDeviceBuffer, NativeLibrary, V41ExpertKernel, V41ExpertLaunchArgs, V41LocalExpertReducer,
};
use std::{ffi::c_void, path::Path, rc::Rc};
use crate::shared::memory::Tag;

/// Activation contract of the resident kernel, independent of remote wire format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LocalInputFormat {
    Fp8K32,
    Bf16,
}
impl LocalInputFormat {
    fn for_nvfp4(nvfp4: bool) -> Self {
        if nvfp4 {
            Self::Bf16
        } else {
            Self::Fp8K32
        }
    }
    fn row_bytes(self, geometry: ExpertGeometry) -> usize {
        match self {
            Self::Fp8K32 => geometry.hidden as usize + geometry.hidden as usize / 32,
            Self::Bf16 => geometry.row_bytes() as usize,
        }
    }
    fn select(
        self,
        rows: u32,
        bf16: CuteafdDeviceBuffer,
        fp8: CuteafdDeviceBuffer,
        geometry: ExpertGeometry,
    ) -> Result<CuteafdDeviceBuffer> {
        let input = match self {
            Self::Bf16 => bf16,
            Self::Fp8K32 => fp8,
        };
        ensure!(
            input.bytes == rows as usize * self.row_bytes(geometry),
            "local expert activation extent differs from {self:?} kernel input"
        );
        Ok(input)
    }
}

struct State<'a> {
    kernel: V41ExpertKernel<'a>,
    slots: [*mut c_void; 44],
}
enum Backend<'a> {
    Full {
        states: Vec<State<'a>>,
        reduction_plan: Option<ExpertReductionPlan>,
        _scratch: DeviceAllocation<'a>,
        weights: Rc<Vec<ExpertWeights<'a>>>,
    },
    /// The shared whole-layer owner: its package ladder, scratch and FP32 token sums.
    /// Present until this wave's Drop.
    Exl3(Option<Exl3Tp2<'a>>),
}
pub struct LocalExpertWave<'a> {
    // Drain before scratch, weights or output can be released on any exit.
    stream: LoadStream<'a>,
    backend: Backend<'a>,
    output: DeviceAllocation<'a>,
    reducer: V41LocalExpertReducer<'a>,
    capacity: u32,
    input_format: LocalInputFormat,
    geometry: ExpertGeometry,
}
impl Drop for LocalExpertWave<'_> {
    fn drop(&mut self) {
        // Native lanes retire by field order alone. An EXL3 owner that failed to record its
        // completion drains this stream itself, so it retires while the stream still exists,
        // after the reduction reading its output.
        if let Backend::Exl3(execution) = &mut self.backend {
            let library = self.stream.library;
            if library.is_quarantined_after_failed_drain() { return; }
            // SAFETY: this owner retains the stream and every buffer its work names.
            crate::shared::decode_graph::fatal_drain(
                unsafe { library.cuda_stream_synchronize(self.stream.raw) }.map_err(anyhow::Error::from),
                "local EXL3 expert wave Drop");
            drop(execution.take());
        }
    }
}
impl<'a> LocalExpertWave<'a> {
    fn require_geometry(geometry: ExpertGeometry) -> Result<()> {
        ensure!(
            geometry.same_shape(&ExpertGeometry::DEEPSEEK_V41) && geometry.layers > 0,
            "native local expert ABI does not support geometry {}",
            geometry.key()
        );
        ensure!(
            geometry.same_shape(&cuteafd_core::expert_geometry()),
            "local expert geometry differs from installed kernels"
        );
        Ok(())
    }
    fn capacities(capacity: u32) -> Result<Vec<u32>> {
        ensure!(
            cuteafd_core::V41_TARGET_CAPACITIES.contains(&u64::from(capacity)),
            "invalid local expert capacity"
        );
        let mut capacities: Vec<_> = cuteafd_core::V41_DECODE_CAPACITIES.map(|n| n as u32).into_iter().filter(|&c| c < capacity).collect();
        capacities.push(capacity);
        Ok(capacities)
    }
    pub fn device_bytes(
        library: &NativeLibrary,
        capacity: u32,
        geometry: ExpertGeometry,
    ) -> Result<usize> {
        Self::device_bytes_for(library, capacity, false, geometry)
    }
    /// The W4A4 family reports its own scratch plan and uses its own kernels.
    pub fn device_bytes_for(
        library: &NativeLibrary,
        capacity: u32,
        nvfp4: bool,
        geometry: ExpertGeometry,
    ) -> Result<usize> {
        Self::require_geometry(geometry)?;
        let infos = if nvfp4 { library.nvfp4_expert_exports(2)? } else { library.native_expert_exports(2)? }
            .covering(capacity as usize).map_err(anyhow::Error::msg)?
            .into_iter()
            .map(|c| {
                if nvfp4 {
                    library.v41_nvfp4_local_expert_info(c)
                } else {
                    library.v41_local_expert_info(c)
                }
            })
            .collect::<Result<Vec<_>>>()?;
        if !nvfp4 {
            ExpertReductionPlan::native(library, infos.iter().copied())?;
        }
        let arena = infos.iter().try_fold(0usize, |largest, info| {
            Ok::<_, anyhow::Error>(largest.max(usize::try_from(info.scratch_bytes)?))
        })?;
        Ok(usize::try_from(
            cuteafd_loader_deepseek::placement::families::deepseek_v41::NativeWorkspace {
                scratch_bytes: arena as u64,
                kernel_intermediate: 0,
            }
            .lane_requests(
                capacity as u64,
                geometry.hidden as u64,
                geometry.topk as u64,
                false,
                nvfp4,
            )?
            .iter()
            .sum::<u64>(),
        )?)
    }
    pub fn new(
        library: &'a NativeLibrary,
        weights: Rc<Vec<ExpertWeights<'a>>>,
        capacity: u32,
        budget: usize,
        geometry: ExpertGeometry,
    ) -> Result<Self> {
        Self::require_geometry(geometry)?;
        ensure!(
            !weights.is_empty() && weights.len() <= geometry.layers as usize,
            "local experts require complete resident layers"
        );
        for (layer, weight) in weights.iter().enumerate() {
            ensure!(
                weight.layer == ExpertLayer::BackboneFull { layer }
                    && std::ptr::eq(weight.buffers[0].library, library),
                "local layer ownership differs"
            );
        }
        let nvfp4 = weights.first().is_some_and(|weight| weight.is_nvfp4());
        ensure!(
            weights.iter().all(|weight| weight.is_nvfp4() == nvfp4),
            "local expert layers mix activation formats"
        );
        let workspace = Self::device_bytes_for(library, capacity, nvfp4, geometry)?;
        ensure!(workspace <= budget, "local expert workspace exceeds budget");
        let reduction_plan = if nvfp4 {
            None
        } else {
            Some(ExpertReductionPlan::native(
                library,
                library.native_expert_exports(2)?.covering(capacity as usize).map_err(anyhow::Error::msg)?
                    .into_iter()
                    .map(|c| library.v41_local_expert_info(c))
                    .collect::<Result<Vec<_>>>()?,
            )?)
        };
        let stream = LoadStream {
            library,
            raw: library.cuda_stream_create()?,
        };
        let scratch = DeviceAllocation::new(
            library,
            workspace - capacity as usize * geometry.row_bytes() as usize, Tag::workspace("experts/local-scratch")
        )?;
        let mut states = Vec::new();
        for c in if nvfp4 { library.nvfp4_expert_exports(2)? } else { library.native_expert_exports(2)? }
            .covering(capacity as usize).map_err(anyhow::Error::msg)? {
            let kernel = if nvfp4 {
                library.v41_nvfp4_local_expert_kernel(c)?
            } else {
                library.v41_local_expert_kernel(c)?
            };
            ensure!(
                kernel.info().input_row_bytes()?
                    == LocalInputFormat::for_nvfp4(nvfp4).row_bytes(geometry),
                "local expert kernel activation format differs from resident weights"
            );
            let mut slots = [std::ptr::null_mut(); 44];
            unsafe {
                kernel.bind_scratch(scratch.buffer.ptr, scratch.buffer.bytes as u64, &mut slots)?;
            }
            let initialized = unsafe {
                kernel.initialize_scratch(
                    scratch.buffer.ptr,
                    scratch.buffer.bytes as u64,
                    stream.raw,
                )
            };
            let drained = unsafe { library.cuda_stream_synchronize(stream.raw) };
            initialized.and(drained)?;
            states.push(State { kernel, slots });
        }
        Ok(Self {
            stream,
            backend: Backend::Full {
                states,
                reduction_plan,
                _scratch: scratch,
                weights,
            },
            input_format: LocalInputFormat::for_nvfp4(nvfp4),
            output: DeviceAllocation::new(
                library,
                capacity as usize * geometry.row_bytes() as usize, Tag::workspace("experts/local-output")
            )?,
            reducer: library.v41_local_expert_reducer()?,
            capacity,
            geometry,
        })
    }
    /// The package's workspace and FP32 token sums ([`Exl3Tp2::whole_workspace_bytes`], the
    /// planner's `exl3_workspace`) of the exports `prefill` selects, then this lane's finished BF16 rows.
    pub fn exl3_device_bytes(package: &Path, capacity: u32, geometry: ExpertGeometry, prefill: Exl3Prefill) -> Result<usize> {
        Self::exl3_selected_bytes(package, capacity, geometry, RtxSelectionPolicy::CanonicalDecode, prefill)
    }
    pub fn exl3_selected_bytes(package: &Path, capacity: u32, geometry: ExpertGeometry,
        selection: RtxSelectionPolicy, prefill: Exl3Prefill) -> Result<usize> {
        Self::require_geometry(geometry)?;
        Exl3Tp2::whole_workspace_bytes_with_prefill(package, capacity as usize, geometry, selection, prefill)?
            .checked_add(capacity as usize * geometry.row_bytes() as usize)
            .context("local EXL3 workspace overflow")
    }
    /// One serialized lane of complete EXL3 experts on the weights' device, which must be
    /// current. It runs the routed prefill the weights were admitted with. `modules` were loaded by [`Exl3Tp2::preload_whole_modules`] for `capacity`.
    pub fn new_exl3(
        weights: &Exl3Tp2Weights<'a>,
        package: &Path,
        capacity: u32,
        budget: usize,
        geometry: ExpertGeometry,
        modules: Option<Vec<Exl3Modules<'a>>>,
    ) -> Result<Self> {
        let workspace = Self::exl3_selected_bytes(package, capacity, geometry, weights.selection(), weights.prefill())?;
        ensure!(workspace <= budget, "local EXL3 workspace exceeds budget");
        let device = weights.device();
        let library = device.library;
        ensure!(library.cuda_get_device()? == device.id, "local EXL3 lane is built off its weights' device");
        Self::validate_exl3_layers(weights.layers(), geometry.layers as usize)?;
        let stream = LoadStream {
            library,
            raw: library.cuda_stream_create()?,
        };
        let execution = weights.with_max_rows(capacity as usize)?.execution_with_modules(modules)?;
        let output = capacity as usize * geometry.row_bytes() as usize;
        ensure!(
            execution.shard() == RtxShard::Whole && execution.workspace_bytes() + output == workspace,
            "local EXL3 lane differs from its admitted workspace"
        );
        Ok(Self {
            stream,
            backend: Backend::Exl3(Some(execution)),
            input_format: LocalInputFormat::Fp8K32,
            output: DeviceAllocation::new(library, output, Tag::workspace("experts/local-output"))?,
            reducer: library.v41_local_expert_reducer()?,
            capacity,
            geometry,
        })
    }
    fn validate_exl3_layers(layers: &[usize], total_layers: usize) -> Result<()> {
        ensure!(
            !layers.is_empty()
                && layers.len() <= total_layers
                && layers.windows(2).all(|pair| pair[0] < pair[1])
                && layers.last().is_some_and(|&last| last < total_layers),
            "local EXL3 requires strictly ascending resident layers within model geometry"
        );
        Ok(())
    }

    pub fn contains(&self, layer: usize) -> bool {
        match &self.backend {
            Backend::Full { weights, .. } => layer < weights.len(),
            Backend::Exl3(execution) => execution
                .as_ref()
                .is_some_and(|execution| execution.layers().binary_search(&layer).is_ok()),
        }
    }

    pub fn fitq2_swap_target(
        &self,
        layer: usize,
    ) -> Result<Option<crate::shared::experts::cache::Fitq2LayerDeviceTarget>> {
        match &self.backend {
            Backend::Exl3(Some(execution)) => execution.fitq2_swap_target(layer),
            _ => Ok(None),
        }
    }

    pub fn immutable_exl3_weights(&self) -> Result<Exl3Tp2Weights<'a>> {
        match &self.backend {
            Backend::Exl3(Some(execution)) => Ok(execution.immutable_weights()),
            _ => anyhow::bail!("local expert lane does not own EXL3/FITQ weights"),
        }
    }

    /// Enqueue masked FITQ 2.0 hot local experts and sum them with `shared` into
    /// `hot_plus_shared` directly on `stream` (no host drain).
    ///
    /// # Safety
    /// `stream` must be a live CUDA stream on `self.output.buffer.device_id`. All input
    /// buffers (`fp8_input`, `rtx_ids`, `weights`, `shared`) and `hot_plus_shared` must
    /// stay live and unmodified until `stream` completes or drains, with `rtx_ids` already
    /// written in `stream` order before this call.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn enqueue_masked_on_stream(
        &mut self,
        phase: cuteafd_ffi::expert_usage::UsagePhase,
        layer: usize,
        rows: u32,
        fp8_input: CuteafdDeviceBuffer,
        rtx_ids: CuteafdDeviceBuffer,
        weights: CuteafdDeviceBuffer,
        shared: CuteafdDeviceBuffer,
        hot_plus_shared: CuteafdDeviceBuffer,
        stream: *mut c_void,
    ) -> Result<()> {
        ensure!(
            self.contains(layer) && rows > 0 && rows <= self.capacity,
            "masked local expert layer/rows are not resident or exceed capacity"
        );
        ensure!(
            self.input_format == LocalInputFormat::Fp8K32,
            "masked FITQ 2.0 local experts require FP8 K32 input format"
        );
        for (buffer, bytes) in [
            (fp8_input, rows as usize * self.input_format.row_bytes(self.geometry)),
            (rtx_ids, rows as usize * self.geometry.topk as usize * 4),
            (weights, rows as usize * self.geometry.topk as usize * 4),
            (shared, rows as usize * self.geometry.row_bytes() as usize),
            (hot_plus_shared, rows as usize * self.geometry.row_bytes() as usize),
        ] {
            ensure!(
                buffer.bytes == bytes && buffer.device_id == self.output.buffer.device_id,
                "masked local expert buffer extent or device differs"
            );
        }
        let Backend::Exl3(Some(execution)) = &mut self.backend else {
            anyhow::bail!("masked local expert execution requires an active EXL3/FITQ lane");
        };
        // SAFETY: caller guarantees `stream` ordering for `rtx_ids` and buffer lifetimes through
        // completion/drain; `chain::join` orders `shared` before `reducer.finish`.
        unsafe {
            execution.enqueue_phase(
                phase,
                layer,
                rows as usize,
                ExpertInput::Fp8K32(fp8_input.ptr),
                Routes {
                    ids: rtx_ids.ptr,
                    weights: weights.ptr,
                },
                stream,
                &mut || {},
            )?;
            crate::shared::memory::chain::join(self.stream.library, stream)?;
            self.reducer.finish(
                execution.output().cast(),
                shared.ptr.cast(),
                hot_plus_shared.ptr.cast(),
                rows,
                true,
                stream,
            )
        }
    }

    /// Whether the experts read BF16 rows rather than the router's FP8 K32 rows.
    pub fn uses_bf16_input(&self) -> bool { self.input_format == LocalInputFormat::Bf16 }
    pub fn select_input(
        &self,
        rows: u32,
        bf16: CuteafdDeviceBuffer,
        fp8: CuteafdDeviceBuffer,
    ) -> Result<CuteafdDeviceBuffer> {
        self.input_format.select(rows, bf16, fp8, self.geometry)
    }

    /// # Safety
    /// Complete rank-local inputs and shared output remain immutable through
    /// completion or failure drainage. The caller checks family provenance.
    pub unsafe fn execute_buffers(
        &mut self,
        phase: cuteafd_ffi::expert_usage::UsagePhase,
        layer: usize,
        rows: u32,
        inputs: [CuteafdDeviceBuffer; 3],
        shared: CuteafdDeviceBuffer,
    ) -> Result<CuteafdDeviceBuffer> {
        // SAFETY: the caller retains complete buffers until finish drains them.
        unsafe {
            self.enqueue_buffers(phase, layer, rows, inputs, shared)?;
            crate::shared::memory::chain::finish(self.stream.library, self.stream.raw)?;
        }
        Ok(self.output_rows(rows))
    }

    /// # Safety
    /// Same retained input contract as execute_buffers; cancellation drains.
    pub async unsafe fn execute_buffers_cooperative(
        &mut self,
        phase: cuteafd_ffi::expert_usage::UsagePhase,
        layer: usize,
        rows: u32,
        inputs: [CuteafdDeviceBuffer; 3],
        shared: CuteafdDeviceBuffer,
    ) -> Result<CuteafdDeviceBuffer> {
        // SAFETY: the caller retains complete buffers until finish or cancellation drainage.
        unsafe {
            self.enqueue_buffers(phase, layer, rows, inputs, shared)?;
            crate::shared::memory::chain::finish_cooperative(&self.stream).await?;
        }
        Ok(self.output_rows(rows))
    }

    fn output_rows(&self, rows: u32) -> CuteafdDeviceBuffer {
        let mut output = self.output.buffer;
        output.bytes = rows as usize * self.geometry.row_bytes() as usize;
        output
    }

    // Caller checks block provenance and retains input owners through the drain.
    unsafe fn enqueue_buffers(
        &mut self,
        phase: cuteafd_ffi::expert_usage::UsagePhase,
        layer: usize,
        rows: u32,
        inputs: [CuteafdDeviceBuffer; 3],
        shared: CuteafdDeviceBuffer,
    ) -> Result<()> {
        ensure!(
            self.contains(layer) && rows > 0 && rows <= self.capacity,
            "local expert layer/rows are not resident or exceed capacity"
        );
        for (buffer, bytes) in [
            (
                inputs[0],
                rows as usize * self.input_format.row_bytes(self.geometry),
            ),
            (inputs[1], rows as usize * self.geometry.topk as usize * 4),
            (inputs[2], rows as usize * self.geometry.topk as usize * 4),
            (shared, rows as usize * self.geometry.row_bytes() as usize),
        ] {
            ensure!(
                buffer.bytes == bytes && buffer.device_id == self.output.buffer.device_id,
                "local expert input extent or device differs"
            );
        }
        // Router outputs were drained on the host before routing, so the routed
        // kernels start immediately and overlap the chained shared expert; only
        // the final reduction, which adds the shared contribution, joins it.
        let launched = (|| -> Result<()> {
            if crate::shared::memory::chain::deferred() {
                // Device-ordered passes do not drain the router on the host:
                // the routed kernels follow it (and the shared expert) in the chain.
                unsafe {
                    crate::shared::memory::chain::join(self.stream.library, self.stream.raw)?;
                }
            }
            match &mut self.backend {
                Backend::Exl3(execution) => {
                    let execution = execution.as_mut().context("local EXL3 owner is retired")?;
                    // SAFETY: the caller retains complete inputs; this lane's stream has no peer
                    // exchange to abort, and the rank output is reduced on it before its next use.
                    unsafe {
                        execution.enqueue_phase(
                            phase, layer,
                            rows as usize,
                            ExpertInput::Fp8K32(inputs[0].ptr),
                            Routes { ids: inputs[1].ptr, weights: inputs[2].ptr },
                            self.stream.raw,
                            &mut || {},
                        )?;
                        crate::shared::memory::chain::join(self.stream.library, self.stream.raw)?;
                        self.reducer.finish(
                            execution.output().cast(),
                            shared.ptr.cast(),
                            self.output.buffer.ptr.cast(),
                            rows,
                            true,
                            self.stream.raw,
                        )
                    }
                }
                Backend::Full {
                    states,
                    weights,
                    reduction_plan,
                    ..
                } => {
                    let capacities = states
                        .iter()
                        .map(|s| s.kernel.info().capacity_rows as usize);
                    let index = if let Some(plan) = reduction_plan {
                        plan.execution_index(rows as usize, rows as usize, capacities)?
                    } else {
                        capacities
                            .enumerate()
                            .find(|&(_, c)| c >= rows as usize)
                            .map(|(index, _)| index)
                            .context("local expert capacity state missing")?
                    };
                    let state = &mut states[index];
                    weights[layer].bind(&state.kernel, &mut state.slots)?;
                    state.slots[0] = inputs[0].ptr;
                    state.slots[1] = inputs[1].ptr;
                    state.slots[2] = inputs[2].ptr;
                    let info = state.kernel.info();
                    let args = V41ExpertLaunchArgs {
                        tensors: state.slots,
                        num_tokens: rows as i32,
                        max_rows: info.max_rows,
                        scatter_rows: rows as i32 * self.geometry.topk as i32,
                        rows_padded: info.rows_padded,
                        max_tasks: info.max_tasks,
                        max_phys_tiles: info.max_phys_tiles,
                        max_active_clusters: info.max_active_clusters,
                        stream: self.stream.raw,
                    };
                    // Shared arena remains exclusive through this drain, including failure.

                    unsafe {
                        state.kernel.launch(&args)?;
                    }
                    unsafe {
                        crate::shared::memory::chain::join(self.stream.library, self.stream.raw)?;
                    }
                    unsafe {
                        match state.kernel.output_kind() {
                            cuteafd_ffi::V41ExpertOutputKind::Bf16Routes => {
                                self.reducer.finish_bf16_routes(
                                    state.slots[41].cast(),
                                    shared.ptr.cast(),
                                    self.output.buffer.ptr.cast(),
                                    rows,
                                    self.stream.raw,
                                )
                            }
                            cuteafd_ffi::V41ExpertOutputKind::Fp32Routes
                            | cuteafd_ffi::V41ExpertOutputKind::Fp32Tokens => self.reducer.finish(
                                state.slots[41].cast(),
                                shared.ptr.cast(),
                                self.output.buffer.ptr.cast(),
                                rows,
                                state.kernel.accumulates_tokens(),
                                self.stream.raw,
                            ),
                        }
                    }
                }
            }
        })();
        if let Err(error) = launched {
            unsafe {
                self.stream
                    .library
                    .cuda_stream_synchronize(self.stream.raw)?;
            }
            return Err(error);
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "local/tests.rs"]
mod tests;
