//! Per-wave stable expert I/O, scratch, stream and graph ownership.
use super::layer::{ExpertLayer, ExpertWeights};
use crate::shared::memory::{DeviceAllocation, LoadStream};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{
    CuteafdDeviceBuffer, NativeLibrary, V41CompactReducer, V41ExpertKernel, V41ExpertLaunchArgs,
    V41RouteReducer,
};
use std::ffi::c_void;
pub mod timing;
pub mod waves;
mod native_waves;
mod grouping;
pub use grouping::{ExpertGroupingError, InstalledExpertGrouping};
use timing::ExpertTiming;

#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum NativeExpertCapacityError {
    #[error("native expert live capacity {live} must be positive and no greater than compiled capacity {compiled} (maximum 4096)")]
    InvalidExtent { compiled: u32, live: u32 },
    #[error("native expert rows {rows} exceed live capacity {live}")]
    RowsExceedLive { rows: usize, live: u32 },
    #[error("native expert execution requires positive rows")]
    EmptyRows,
}

fn validate_capacity(compiled: u32, live: u32) -> std::result::Result<(), NativeExpertCapacityError> {
    if live == 0 || compiled < live || compiled > 4096 {
        return Err(NativeExpertCapacityError::InvalidExtent { compiled, live });
    }
    Ok(())
}

fn validate_live_rows(rows: usize, live: u32) -> std::result::Result<(), NativeExpertCapacityError> {
    if rows == 0 { return Err(NativeExpertCapacityError::EmptyRows); }
    if rows > live as usize { return Err(NativeExpertCapacityError::RowsExceedLive { rows, live }); }
    Ok(())
}

/// Native roles that publish token-major FP32 routed partials and therefore
/// need the compact output buffer plus the compact reducer: legacy grouped
/// Spark TP4 (role 1) and the Spark shard families TP2/TP3/TP6/TP8 (roles
/// 5/6/7/8). The full-width RTX backbone (role 2) owns its separate local reducer
/// and never enters this execution.
pub(super) fn compact_output_role(role: u32) -> bool {
    matches!(role, 1 | 5 | 6 | 7 | 8) || cuteafd_core::tp_units::native_role_width(role).is_some()
}

pub(super) fn grouped_decode_rows(layer: ExpertLayer, library: &NativeLibrary, capacity: u32,
    nvfp4: bool) -> Result<u32> {
    let exports = if nvfp4 { library.nvfp4_expert_exports(layer.role())? }
        else { library.native_expert_exports(layer.role())? };
    exports.grouped_decode(capacity).map_err(anyhow::Error::msg)
}

/// Admit the exact states owned by this wave before allocating their scratch.
/// Draft roles retain their separate dispatch contracts.
fn native_reduction_plan(layer: ExpertLayer, library: &NativeLibrary, capacity: u32,
    nvfp4: bool) -> Result<Option<super::ExpertReductionPlan>> {
    if !compact_output_role(layer.role()) { return Ok(None); }
    let grouped = grouped_decode_rows(layer, library, capacity, nvfp4)?;
    let mut capacities = vec![capacity]; // execution_state index 0: main
    if capacity > 1 { capacities.push(1); } // index 1: serial
    if capacity > grouped { capacities.push(grouped); } // index 2: grouped decode
    let infos = capacities.into_iter().map(|rows| layer.select_info(library, rows, nvfp4))
        .collect::<Result<Vec<_>>>()?;
    Ok(Some(super::ExpertReductionPlan::native_for_format(library, infos, nvfp4)?))
}

#[derive(Debug, Clone, Copy)]
pub struct ExpertExecutionBudget {
    pub scratch_bytes: usize,
    pub decode_scratch_bytes: usize,
    pub small_scratch_bytes: usize,
    pub hidden_bytes: usize,
    pub routing_bytes: usize,
    pub output_and_shared_bytes: usize,
}
impl ExpertExecutionBudget {
    fn from_info(info: cuteafd_ffi::V41ExpertInfo, live: u32, decode: usize, small: usize) -> Result<Self> {
        validate_capacity(info.capacity_rows, live)?;
        Ok(Self {
            scratch_bytes: usize::try_from(info.scratch_bytes)?,
            decode_scratch_bytes: decode,
            small_scratch_bytes: small,
            hidden_bytes: (live as usize).checked_mul(info.input_row_bytes()?).context("hidden buffer overflow")?,
            routing_bytes: (live as usize).checked_mul(info.topk as usize * 8).context("routing buffer overflow")?,
            output_and_shared_bytes: (live as usize)
                .checked_mul(cuteafd_core::expert_geometry().row_bytes() as usize * if info.role == 0 { 2 } else { 1 })
                .context("output buffer overflow")?,
        })
    }

    pub fn total(self) -> Result<usize> {
        [
            self.scratch_bytes,
            self.decode_scratch_bytes,
            self.small_scratch_bytes,
            self.hidden_bytes,
            self.routing_bytes,
            self.output_and_shared_bytes,
        ]
        .into_iter()
        .try_fold(0usize, |sum, n| {
            sum.checked_add(n)
                .context("expert execution budget overflow")
        })
    }
}

/// Dedicated decode state shares the wave's immutable weights and input buffers.
/// Its arena and kernel are initialized before serving or graph capture.
struct DecodeExecution<'library> {
    kernel: V41ExpertKernel<'library>,
    scratch: DeviceAllocation<'library>,
    slots: [*mut c_void; 44],
}

struct NativeWidthState<'library> {
    kernel: V41ExpertKernel<'library>,
    scratch: DeviceAllocation<'library>,
    decode: Option<DecodeExecution<'library>>,
    small: Option<DecodeExecution<'library>>,
    reduction_plan: Option<super::ExpertReductionPlan>,
    slots: [*mut c_void; 44],
}

/// One exclusive wave's buffers and graph borrow immutable resident weights.
/// Upstream producers and transport must obey this owner's stream/lifetime contract.
pub struct ExpertExecution<'weights, 'library> {
    // Destroy stream before allocations; Drop drains and destroys the graph first.
    pub stream: Option<LoadStream<'library>>,
    pub _weights: &'weights ExpertWeights<'library>,
    library: &'library NativeLibrary,
    pub kernel: V41ExpertKernel<'library>,
    decode: Option<DecodeExecution<'library>>,
    small: Option<DecodeExecution<'library>>,
    reduction_plan: Option<super::ExpertReductionPlan>,
    reducer: V41RouteReducer<'library>,
    timing: Option<ExpertTiming<'library>>,
    worker_timing: Option<timing::WorkerTiming<'library>>,
    scratch: DeviceAllocation<'library>,
    pub hidden: DeviceAllocation<'library>,
    ids: DeviceAllocation<'library>,
    routing: DeviceAllocation<'library>,
    /// Pinned route ids then weights, uploaded asynchronously per request. The
    /// unit fence protects each staging slot until its own response is emitted.
    route_staging: super::service::routes::RouteStaging<'library>,
    compact_reducer: Option<V41CompactReducer<'library>>,
    compact_output: Option<DeviceAllocation<'library>>,
    native_reply: Option<super::reply::NativeReply<'library>>,
    output: Option<DeviceAllocation<'library>>,
    pub shared: Option<DeviceAllocation<'library>>,
    slots: [*mut c_void; 44],
    alternate_widths: Vec<NativeWidthState<'library>>,
    /// Mapped requests return queued; the owner emits each reply after its unit fence.
    deferred: bool,
    pending: timing::PendingUnits<'library>,
    live_capacity: u32,
    budget: ExpertExecutionBudget,
    waves: Option<waves::WaveStaging<'library>>,
    segments: Option<native_waves::NativeSegments<'library>>,
    staged_plane: Option<DeviceAllocation<'library>>,
    timing_units: std::collections::VecDeque<bool>,
    staged_recipe: Option<(u32, cuteafd_ffi::V41ExpertReduction)>,
}
impl<'library> ExpertWeights<'library> {
    pub fn execution_budget(&self, compiled: u32, live: u32) -> Result<ExpertExecutionBudget> {
        let library = self.buffers[0].library;
        Self::plan_execution(self.layer, library, compiled, live, self.is_nvfp4())
    }
    pub fn plan_execution(
        layer: ExpertLayer,
        library: &NativeLibrary,
        compiled: u32,
        live: u32,
        nvfp4: bool,
    ) -> Result<ExpertExecutionBudget> {
        validate_capacity(compiled, live)?;
        let _ = native_reduction_plan(layer, library, compiled, nvfp4)?;
        let info = layer.select_info(library, compiled, nvfp4)?;
        let decode = if compact_output_role(info.role) && compiled > 1 {
            usize::try_from(layer.select_info(library, 1, nvfp4)?.scratch_bytes)?
        } else { 0 };
        let grouped = if compact_output_role(info.role) { grouped_decode_rows(layer, library, compiled, nvfp4)? } else { compiled };
        let small = if compact_output_role(info.role) && compiled > grouped {
            usize::try_from(layer.select_info(library, grouped, nvfp4)?.scratch_bytes)?
        } else { 0 };
        ExpertExecutionBudget::from_info(info, live, decode, small)
    }
    pub fn plan_execution_layers(layers: impl IntoIterator<Item = ExpertLayer>,
        library: &NativeLibrary, compiled: u32, live: u32, nvfp4: bool) -> Result<ExpertExecutionBudget> {
        let mut roles = Vec::new();
        let mut budgets = Vec::new();
        for layer in layers {
            if roles.contains(&layer.role()) { continue; }
            roles.push(layer.role());
            budgets.push(Self::plan_execution(layer, library, compiled, live, nvfp4)?);
        }
        ensure!(!budgets.is_empty() && budgets.len() <= 2,
            "native owner needs one or two adjacent width states");
        let mut budget = budgets[0];
        for other in &budgets[1..] {
            budget.scratch_bytes = budget.scratch_bytes.checked_add(other.scratch_bytes)
                .context("native width scratch overflow")?;
            budget.decode_scratch_bytes = budget.decode_scratch_bytes.checked_add(other.decode_scratch_bytes)
                .context("native width decode scratch overflow")?;
            budget.small_scratch_bytes = budget.small_scratch_bytes.checked_add(other.small_scratch_bytes)
                .context("native width grouped scratch overflow")?;
            ensure!(budget.hidden_bytes == other.hidden_bytes && budget.routing_bytes == other.routing_bytes
                && budget.output_and_shared_bytes == other.output_and_shared_bytes,
                "native width states cannot share their I/O geometry");
        }
        Ok(budget)
    }

    pub fn execution_layers(layers: &[Self], compiled: u32, live: u32,
        available: usize) -> Result<ExpertExecution<'_, 'library>> {
        let first = layers.first().context("native execution has no resident layers")?;
        let library = first.buffers[0].library;
        let budget = Self::plan_execution_layers(layers.iter().map(|weight| weight.layer),
            library, compiled, live, first.is_nvfp4())?;
        ensure!(budget.total()? <= available, "native width execution exceeds device budget");
        let mut execution = first.execution(compiled, live, available)?;
        for weight in layers {
            if weight.layer.role() == execution.kernel.info().role
                || execution.alternate_widths.iter().any(|state| state.kernel.info().role == weight.layer.role()) {
                continue;
            }
            ensure!(execution.alternate_widths.is_empty(), "more than two native width states");
            execution.add_width(weight, compiled)?;
        }
        execution.budget = budget;
        Ok(execution)
    }
    pub fn execution(
        &self,
        compiled: u32,
        live: u32,
        available_device_bytes: usize,
    ) -> Result<ExpertExecution<'_, 'library>> {
        self.execution_mode(compiled, live, available_device_bytes, true)
    }
    /// Composed execution uses only its caller's stream; scratch initialization
    /// drains a load-only stream before returning any workspace.
    pub fn execution_external(&self, compiled: u32, live: u32, available: usize)
        -> Result<ExpertExecution<'_, 'library>> {
        self.execution_mode(compiled, live, available, false)
    }
    fn execution_mode(&self, compiled: u32, live: u32, available_device_bytes: usize,
        own_stream: bool) -> Result<ExpertExecution<'_, 'library>> {
        validate_capacity(compiled, live)?;
        let library = self.buffers[0].library;
        let reduction_plan = native_reduction_plan(self.layer, library, compiled, self.is_nvfp4())?;
        let budget = self.execution_budget(compiled, live)?;
        ensure!(
            budget.total()? <= available_device_bytes,
            "expert execution buffers exceed device budget"
        );
        let kernel = self.layer.select_kernel(library, compiled, self.is_nvfp4())?;
        let reducer = library.v41_route_reducer()?;
        // Role-gated, DEBUG-only diagnostics. The same routed breakdown is
        // available for the Spark TP2/TP3 shards (roles 5/6), whose compact
        // output and reducer buffers are already allocated.
        let timing = if compact_output_role(kernel.info().role)
            && tracing::enabled!(target: "cuteafd::expert_timing", tracing::Level::DEBUG)
        {
            Some(ExpertTiming::new(library)?)
        } else {
            None
        };
        let scratch = DeviceAllocation::new(library, budget.scratch_bytes, crate::shared::memory::tag(crate::shared::memory::MemoryKind::Workspace, "experts/workspace/main_scratch"))?;
        let hidden = DeviceAllocation::new(library, budget.hidden_bytes, crate::shared::memory::tag(crate::shared::memory::MemoryKind::Workspace, "experts/workspace/hidden"))?;
        let ids = DeviceAllocation::new(library, budget.routing_bytes / 2, crate::shared::memory::tag(crate::shared::memory::MemoryKind::Workspace, "experts/workspace/routes"))?;
        let routing = DeviceAllocation::new(library, budget.routing_bytes / 2, crate::shared::memory::tag(crate::shared::memory::MemoryKind::Workspace, "experts/workspace/routes"))?;
        let output = if kernel.info().role == 0 {
            Some(DeviceAllocation::new(library, budget.hidden_bytes, crate::shared::memory::tag(crate::shared::memory::MemoryKind::Workspace, "experts/workspace/hidden"))?)
        } else {
            None
        };
        let compact_output = if compact_output_role(kernel.info().role) {
            Some(DeviceAllocation::new(
                library,
                budget.output_and_shared_bytes,
                crate::shared::memory::Tag::workspace("experts/workspace/compact_output"),
            )?)
        } else {
            None
        };
        let compact_reducer = if compact_output_role(kernel.info().role) {
            Some(library.v41_compact_reducer()?)
        } else {
            None
        };
        let shared = if kernel.info().role == 0 {
            Some(DeviceAllocation::new(library, budget.hidden_bytes, crate::shared::memory::tag(crate::shared::memory::MemoryKind::Workspace, "experts/workspace/hidden"))?)
        } else {
            None
        };
        let mut slots = [std::ptr::null_mut(); 44];
        unsafe {
            kernel.bind_scratch(scratch.buffer.ptr, scratch.buffer.bytes as u64, &mut slots)?;
        }
        self.bind(&kernel, &mut slots)?;
        slots[0] = hidden.buffer.ptr;
        slots[1] = ids.buffer.ptr;
        slots[2] = routing.buffer.ptr;
        let stream = LoadStream {
            library,
            raw: library.cuda_stream_create()?,
        };
        unsafe {
            kernel.initialize_scratch(
                scratch.buffer.ptr,
                scratch.buffer.bytes as u64,
                stream.raw,
            )?;
            library.cuda_stream_synchronize(stream.raw)?;
        }
        let prepare_small = |planned_capacity, scratch_bytes| -> Result<Option<DecodeExecution<'library>>> {
            if scratch_bytes == 0 { return Ok(None); }
            let decode_kernel =
                self.layer.select_kernel(library, planned_capacity, self.is_nvfp4())?;
            ensure!(
                decode_kernel.info().input_dtype == kernel.info().input_dtype,
                "decode and grouped expert input formats differ"
            );
            let decode_scratch = DeviceAllocation::new(library, scratch_bytes, crate::shared::memory::Tag::workspace(if planned_capacity == 1 {
                "experts/workspace/serial_scratch"
            } else { "experts/workspace/grouped_decode_scratch" }))?;
            let mut decode_slots = slots;
            unsafe {
                decode_kernel.bind_scratch(
                    decode_scratch.buffer.ptr,
                    decode_scratch.buffer.bytes as u64,
                    &mut decode_slots,
                )?;
            }
            self.bind(&decode_kernel, &mut decode_slots)?;
            unsafe {
                let initialized = decode_kernel.initialize_scratch(
                    decode_scratch.buffer.ptr,
                    decode_scratch.buffer.bytes as u64,
                    stream.raw,
                );
                // Drain even on initialization failure before releasing its arena.
                let drained = library.cuda_stream_synchronize(stream.raw);
                initialized.and(drained)?;
            }
            Ok(Some(DecodeExecution {
                kernel: decode_kernel,
                scratch: decode_scratch,
                slots: decode_slots,
            }))
        };
        let decode = prepare_small(1, budget.decode_scratch_bytes)?;
        let grouped = if budget.small_scratch_bytes > 0 { grouped_decode_rows(self.layer, library, compiled, self.is_nvfp4())? } else { compiled };
        let small = prepare_small(grouped, budget.small_scratch_bytes)?;
        let route_staging = super::service::routes::RouteStaging::new(library, 1, live as usize)?;
        let native_reply = if compact_output_role(kernel.info().role) { Some(super::reply::NativeReply::load(library)?) } else { None };
        let stream = if own_stream { Some(stream) } else { drop(stream); None };
        Ok(ExpertExecution {
            stream,
            _weights: self,
            library,
            route_staging,
            kernel,
            decode,
            small,
            reduction_plan,
            reducer,
            timing,
            worker_timing: None,
            compact_reducer,
            compact_output,
            native_reply,
            scratch,
            hidden,
            ids,
            routing,
            output,
            shared,
            slots,
            deferred: false,
            pending: timing::PendingUnits::new(library, 1)?,
            alternate_widths: Vec::new(),
            live_capacity: live,
            budget,
            waves: None, segments: None, staged_plane: None, timing_units: Default::default(), staged_recipe: None,
        })
    }
}
impl<'weights, 'library> ExpertExecution<'weights, 'library> {
    pub fn install_worker_timing(&mut self, rank: usize) -> Result<()> {
        self.worker_timing = timing::WorkerTiming::from_env(self.library, rank)?;
        Ok(())
    }

    fn add_width(&mut self, weights: &'weights ExpertWeights<'library>, compiled: u32) -> Result<()> {
        let prepare = |rows, name| -> Result<DecodeExecution<'library>> {
            let kernel = weights.layer.select_kernel(self.library, rows, weights.is_nvfp4())?;
            ensure!(kernel.info().input_dtype == self.kernel.info().input_dtype,
                "native width states have different input formats");
            let scratch = DeviceAllocation::new(self.library,
                usize::try_from(kernel.info().scratch_bytes)?, crate::shared::memory::Tag::workspace(name))?;
            let mut slots = self.slots;
            // SAFETY: the new state owns its scratch; all retained states share
            // the same admitted I/O and execute serially on this owner's stream.
            unsafe {
                kernel.bind_scratch(scratch.buffer.ptr, scratch.buffer.bytes as u64, &mut slots)?;
            }
            weights.bind(&kernel, &mut slots)?;
            // SAFETY: initialization is drained before publishing this state.
            let initialized = unsafe { kernel.initialize_scratch(scratch.buffer.ptr,
                scratch.buffer.bytes as u64, self.stream()) };
            let drained = unsafe { self.library.cuda_stream_synchronize(self.stream()) };
            if drained.is_err() { self.library.quarantine_module_after_failed_drain(); }
            initialized.and(drained)?;
            Ok(DecodeExecution { kernel, scratch, slots })
        };
        let reduction_plan = native_reduction_plan(weights.layer, self.library, compiled, weights.is_nvfp4())?;
        let main = prepare(compiled, "experts/workspace/alternate_main_scratch")?;
        let decode = if compiled > 1 { Some(prepare(1, "experts/workspace/alternate_serial_scratch")?) } else { None };
        let grouped = grouped_decode_rows(weights.layer, self.library, compiled, weights.is_nvfp4())?;
        let small = if compiled > grouped { Some(prepare(grouped, "experts/workspace/alternate_grouped_scratch")?) } else { None };
        self.alternate_widths.push(NativeWidthState { kernel: main.kernel, scratch: main.scratch,
            slots: main.slots, decode, small, reduction_plan });
        Ok(())
    }

    /// Rebind uncaptured launch arguments; the stream orders shared workspace use.
    /// Captured graphs retain weight addresses and cannot be rebound.
    pub fn bind_layer(&mut self, weights: &'weights ExpertWeights<'library>) -> Result<()> {
        if self._weights.layer != weights.layer { self.flush_staged()?; }
        ensure!(
            std::ptr::eq(self.library, weights.buffers[0].library),
            "expert layer belongs to a different native library"
        );
        ensure!(self._weights.is_nvfp4() == weights.is_nvfp4(),
            "cannot rebind expert workspace across quantization families");
        if self.kernel.info().role != weights.layer.role() {
            let state = self.alternate_widths.iter_mut()
                .find(|state| state.kernel.info().role == weights.layer.role())
                .context("native width state was not initialized before readiness")?;
            std::mem::swap(&mut self.kernel, &mut state.kernel);
            std::mem::swap(&mut self.scratch, &mut state.scratch);
            std::mem::swap(&mut self.decode, &mut state.decode);
            std::mem::swap(&mut self.small, &mut state.small);
            std::mem::swap(&mut self.reduction_plan, &mut state.reduction_plan);
            std::mem::swap(&mut self.slots, &mut state.slots);
        }
        // Launch copies its pointer arguments; rebinding uncaptured arguments
        // cannot mutate earlier work, and stream order protects shared scratch.
        let mut slots = self.slots;
        weights.bind(&self.kernel, &mut slots)?;
        for decode in [&mut self.decode, &mut self.small].into_iter().flatten() {
            let mut decode_slots = decode.slots;
            weights.bind(&decode.kernel, &mut decode_slots)?;
            decode.slots = decode_slots;
        }
        self.slots = slots;
        self._weights = weights;
        Ok(())
    }

    pub fn budget(&self) -> ExpertExecutionBudget {
        self.budget
    }
    pub fn stream(&self) -> *mut c_void {
        self.stream.as_ref().expect("expert worker owns its execution stream").raw
    }
    /// Borrowed hidden in the native kernel's input format, I32 route IDs and
    /// FP32 route weights; never free these views. dSpark always uses BF16.
    /// Enqueue producers on stream() or provide event ordering before launch/replay.
    pub fn inputs(&self) -> [CuteafdDeviceBuffer; 3] {
        [self.hidden.buffer, self.ids.buffer, self.routing.buffer]
    }

    /// Retained device views only. Width switches swap kernel state, while
    /// inputs, compact replies and wave storage belong to the execution.
    pub(super) fn census_views(&self) -> Vec<(String, CuteafdDeviceBuffer)> {
        let [hidden, ids, routing] = self.inputs();
        let mut views = vec![
            ("input.hidden".into(), hidden),
            ("input.route_ids".into(), ids),
            ("input.route_weights".into(), routing),
        ];
        for (name, buffer) in [("output", &self.output), ("shared", &self.shared),
            ("compact_output", &self.compact_output), ("workspace.staged_units", &self.staged_plane)] {
            if let Some(buffer) = buffer { views.push((name.into(), buffer.buffer)); }
        }

        let active = (&self.kernel, &self.scratch, &self.decode, &self.small);
        let others = self.alternate_widths.iter().map(|s| (&s.kernel, &s.scratch, &s.decode, &s.small));
        for (kernel, scratch, decode, small) in std::iter::once(active).chain(others) {
            let role = kernel.info().role;
            views.push((format!("workspace.role.{role}.main_scratch"), scratch.buffer));
            for (name, state) in [("serial_scratch", decode), ("grouped_decode_scratch", small)] {
                if let Some(state) = state {
                    views.push((format!("workspace.role.{role}.{name}"), state.scratch.buffer));
                }
            }
        }
        if let Some(waves) = &self.waves {
            // The wave borrows its hidden plane from staged_units.
            views.push(("wave.hidden".into(), waves.plane()));
            let names = ["input_addresses", "route_ids", "route_weights", "output_addresses"];
            views.extend(names.into_iter().zip(waves.device_tables())
                .map(|(name, view)| (format!("wave.{name}"), view)));
        }
        if let Some(segments) = &self.segments {
            views.extend(segments.census_views());
        }
        views
    }

    pub fn shared(&self) -> Option<CuteafdDeviceBuffer> {
        self.shared.as_ref().map(|b| b.buffer)
    }
    pub fn output(&self) -> Option<CuteafdDeviceBuffer> {
        self.output.as_ref().map(|b| b.buffer)
    }
    /// Borrow the output state selected for a launch of exactly `rows` rows.
    /// A one-row view is not a prefix of the multi-row state's output.
    pub fn route_partials(&self, rows: u32) -> Result<CuteafdDeviceBuffer> {
        validate_live_rows(rows as usize, self.live_capacity)?;
        let (kernel, slots, scratch) = self.execution_state(rows)?;
        ensure!(kernel.output_kind() == cuteafd_ffi::V41ExpertOutputKind::Fp32Routes,
            "expert output is not FP32 route planes");
        Ok(CuteafdDeviceBuffer {
            ptr: slots[41],
            bytes: rows as usize * kernel.info().topk as usize * cuteafd_core::expert_geometry().hidden as usize * 4,
            device_id: scratch.buffer.device_id,
            flags: 0,
        })
    }
    fn execution_state(
        &self,
        rows: u32,
    ) -> Result<(
        &V41ExpertKernel<'library>,
        &[*mut c_void; 44],
        &DeviceAllocation<'library>,
    )> {
        validate_live_rows(rows as usize, self.live_capacity)?;
        Self::select_state(rows, &self.kernel, &self.slots, &self.scratch, &self.decode, &self.small, &self.reduction_plan)
    }

    fn select_state<'s>(rows: u32, kernel: &'s V41ExpertKernel<'library>, slots: &'s [*mut c_void; 44],
        scratch: &'s DeviceAllocation<'library>, decode: &'s Option<DecodeExecution<'library>>,
        small: &'s Option<DecodeExecution<'library>>, reduction_plan: &Option<super::ExpertReductionPlan>)
        -> Result<(&'s V41ExpertKernel<'library>, &'s [*mut c_void; 44], &'s DeviceAllocation<'library>)> {
        if let Some(plan) = reduction_plan {
            let capacities = [Some(kernel.info().capacity_rows),
                decode.as_ref().map(|s| s.kernel.info().capacity_rows),
                small.as_ref().map(|s| s.kernel.info().capacity_rows)];
            let index = plan.execution_index(rows as usize, rows as usize,
                capacities.into_iter().flatten().map(|c| c as usize))?;
            return match index {
                0 => Ok((kernel, slots, scratch)),
                1 => decode.as_ref().map(|s| (&s.kernel, &s.slots, &s.scratch))
                    .context("admitted native expert decode state missing"),
                2 => small.as_ref().map(|s| (&s.kernel, &s.slots, &s.scratch))
                    .context("admitted native expert grouped state missing"),
                _ => anyhow::bail!("invalid fixed native expert state index"),
            };
        }
        if rows == 1 {
            if let Some(decode) = &decode {
                return Ok((&decode.kernel, &decode.slots, &decode.scratch));
            }
        }
        if let Some(small) = &small {
            if rows <= small.kernel.info().capacity_rows {
                return Ok((&small.kernel, &small.slots, &small.scratch));
            }
        }
        Ok((kernel, slots, scratch))
    }

    /// Zero queries the main compiled tile; positive rows follow the launch selector.
    pub fn group_rows(&self, rows: usize) -> Result<usize> {
        if rows == 0 { return Ok(self.kernel.group_rows()); }
        validate_live_rows(rows, self.live_capacity)?;
        self.execution_state(u32::try_from(rows)?)?.0.group_rows_for(rows)
    }

    pub fn installed_grouping(&self, loaded: cuteafd_transport::worker_selection::WorkerSelection,
        rank: usize) -> Result<cuteafd_transport::worker_selection::InstalledExpertGrouping> {
        use cuteafd_transport::worker_selection::{ExpertGroupingSelector, InstalledExpertGrouping, InstalledExpertVariant};
        let mut kernels = vec![&self.kernel];
        kernels.extend([&self.decode, &self.small].into_iter().flatten().map(|state| &state.kernel));
        for state in &self.alternate_widths {
            ensure!(state.kernel.group_rows() == self.kernel.group_rows(),
                "native width states disagree on main grouping");
            let alternate = [&state.kernel, state.decode.as_ref().map_or(&state.kernel, |s| &s.kernel),
                state.small.as_ref().map_or(&state.kernel, |s| &s.kernel)];
            for (left, right) in kernels.iter().zip(alternate) {
                ensure!(left.info().capacity_rows == right.info().capacity_rows,
                    "native width states disagree on compiled capacities");
                for rows in 1..=left.info().capacity_rows as usize {
                    ensure!(left.group_rows_for(rows)? == right.group_rows_for(rows)?,
                        "native width states disagree on grouping at rows {rows}");
                }
            }
        }
        let variants = kernels.into_iter().map(|kernel| InstalledExpertVariant::from_queries(
            kernel.info().capacity_rows as usize, |rows| kernel.group_rows_for(rows))).collect::<Result<Vec<_>>>()?;
        let role = self._weights.layer.role();
        let exports = if self._weights.is_nvfp4() {
            self.library.nvfp4_expert_exports(role)?
        } else {
            self.library.native_expert_exports(role)?
        };
        let report = InstalledExpertGrouping::new(loaded, rank, self.live_capacity as usize,
            ExpertGroupingSelector::Native { exports }, variants)?;
        for rows in 0..=self.live_capacity as usize {
            ensure!(report.group_rows(rows)? == self.group_rows(rows)?,
                "native installed grouping differs from actual selector at rows {rows}");
        }
        Ok(report)
    }

    pub fn prepare_segments(&mut self, path: &std::path::Path, extent: cuteafd_core::OwnerExtent,
        widths: impl Iterator<Item = usize>) -> Result<()> {
        if !self._weights.is_nvfp4() && extent.segment_rows().is_some() {
            self.segments = Some(native_waves::NativeSegments::load(self.library, path, widths)?);
        }
        Ok(())
    }

    pub fn prepare_waves(&mut self, extent: cuteafd_core::OwnerExtent) -> Result<()> {
        if self._weights.is_nvfp4() { return Ok(()); }
        let geometry = cuteafd_core::expert_geometry();
        let row = self.kernel.info().input_row_bytes()?;
        let layout = cuteafd_loader_placement::serving_capacity::spark_waves::staging_for_input(extent, geometry, row.try_into()?)?;
        if layout.rows == 0 { return Ok(()); }
        let plane = DeviceAllocation::new(self.library, layout.plane_bytes.try_into()?,
            crate::shared::memory::Tag::workspace("experts/workspace/staged_units"))?;
        self.waves = waves::WaveStaging::with_max_units(self.library, extent, plane.buffer, row, 1, cuteafd_core::spark_executions::MAX_MERGED_UNITS)?;
        self.staged_plane = Some(plane);
        self.timing_units = std::collections::VecDeque::with_capacity(extent.buffered_units as usize);
        Ok(())
    }

    pub fn has_staged(&self) -> bool { self.waves.as_ref().is_some_and(waves::WaveStaging::has_staged) }

    pub fn cancel_staged(&mut self, address: usize) -> Result<bool> {
        match &mut self.waves { Some(waves) => waves.cancel(&mut self.pending, address), None => Ok(false) }
    }

    pub fn flush_staged(&mut self) -> Result<()> {
        self.dispatch_waves(None, false)?;
        self.staged_recipe = None;
        Ok(())
    }

    fn stage(&mut self, request: &cuteafd_transport::expert::BackboneRequest<'_>, input: CuteafdDeviceBuffer,
        output: CuteafdDeviceBuffer, executor_id: u64) -> Result<bool> {
        if self.waves.is_none() { return Ok(false); }
        if request.partial_plan()?.is_some() {
            self.flush_staged()?;
            self.waves.as_mut().unwrap().bypass(request.rows(), waves::Bypass::PartialReply);
            return Ok(false);
        }
        let compressed = request.output_dtype() != cuteafd_transport::ExpertV2Dtype::Bf16;
        if compressed && !self.native_reply.as_ref().is_some_and(|reply| reply.produces(request.output_dtype())) {
            self.flush_staged()?;
            self.waves.as_mut().unwrap().bypass(request.rows(), waves::Bypass::CompressedReply);
            return Ok(false);
        }
        let (kernel, _, _) = self.execution_state(request.rows())?;
        let capacity = kernel.info().capacity_rows;
        let recipe = self.reduction_plan.as_ref().and_then(|plan| plan.stream_recipe(capacity as usize));
        let width = self.kernel.info().logical_intermediate as usize;
        let eligible = native_waves::merge_eligible(recipe,
            self.segments.as_ref().map(|segments| segments.has_core(width)), compressed, kernel.output_kind());
        let identity = recipe.map(|recipe| (capacity, recipe));
        if self.has_staged() && !native_waves::same_recipe(self.staged_recipe, identity) { self.flush_staged()?; }
        self.staged_recipe = identity;
        self.dispatch_waves(Some(waves::Arrival { request, input, output,
            layer: request.layer() as usize, executor_id }), eligible)
    }

    fn dispatch_waves(&mut self, arrival: Option<waves::Arrival<'_, '_>>, merge: bool) -> Result<bool> {
        let stream = self.stream();
        let Some(waves) = &mut self.waves else { return Ok(false); };
        let mut launch = native_waves::NativeWaveLaunch {
            kernel: &self.kernel, slots: &self.slots, scratch: &self.scratch, decode: &self.decode,
            small: &self.small, reduction: &self.reduction_plan,
            reducer: self.compact_reducer.as_ref().context("native staged worker needs compact output")?,
            reply: &self.native_reply, segments: &self.segments, timing: &self.worker_timing, timing_units: &mut self.timing_units,
            stream, width: self.kernel.info().logical_intermediate as usize, weights: self._weights.buffers.each_ref().map(|w| w.buffer.ptr),
        };
        if let Some(arrival) = arrival {
            waves.stage_with_merge(arrival, &mut self.pending, &mut self.route_staging, stream,
                &mut |wave| launch.launch(wave), merge)
        } else {
            waves.flush(&mut self.pending, &self.route_staging, stream, &mut |wave| launch.launch(wave))?;
            Ok(false)
        }
    }

    /// Leave mapped requests queued at return (see `deferred`).
    pub fn defer(&mut self, units: usize, staging_rows: usize, owner: cuteafd_core::ExecutionOwner) -> Result<()> {
        ensure!(self.pending.is_empty(), "cannot resize an active expert queue");
        ensure!(staging_rows > 0 && staging_rows <= self.live_capacity as usize, "native staging exceeds owner rows");
        self.pending = timing::PendingUnits::for_owner(self.library, units, owner)?;
        self.route_staging.resize(self.library, units, staging_rows)?;
        self.deferred = true;
        Ok(())
    }

    /// Publish deferred diagnostics after the owner's existing completion check.
    /// Returns the completed unit's measured pace.
    pub fn complete(&mut self) -> Result<Option<timing::UnitPace>> {
        let Some(((request_id, layer, rows, executor_id), pace)) = self.pending.pop()? else { return Ok(None) };
        let publish = if self.waves.is_some() { self.timing_units.pop_front().context("missing native wave timing identity")? } else { true };
        if let Some(timing) = self.worker_timing.as_mut().filter(|_| publish) {
            // SAFETY: the caller observed this stream drained after both records.
            unsafe { timing.publish(request_id, layer, rows, executor_id, "native")?; }
        }
        Ok(Some(pace))
    }

    pub fn unit_ready(&self) -> Result<bool> { self.pending.ready() }

    /// Whether every request queued on this execution's stream has completed.
    pub fn stream_idle(&self) -> Result<bool> {
        // SAFETY: the owned stream is live for the worker's lifetime.
        unsafe { self.library.cuda_stream_query(self.stream()) }
    }

    pub fn synchronize(&self) -> Result<()> {
        match &self.stream {
            // SAFETY: the worker retains its stream through completion.
            Some(stream) => unsafe { self.library.cuda_stream_synchronize(stream.raw) },
            None => Ok(()),
        }
    }

    /// # Safety
    /// Initialize hidden in the kernel-advertised input format, in-range I32
    /// expert IDs and finite nonnegative
    /// FP32 routing weights for `rows` before this operation, with stream ordering.
    /// Initialize shared BF16 output too if requested. External readers/writers must
    /// finish before storage is reused; all operations belong to this GPU worker.
    pub unsafe fn launch(&mut self, rows: u32, include_shared: bool) -> Result<()> {
        unsafe { self.launch_on(rows, include_shared, self.stream()) }
    }
    pub unsafe fn launch_on(
        &mut self,
        rows: u32,
        include_shared: bool,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe { self.launch_hidden_on(rows, include_shared, stream, None) }
    }
    /// Launch with the rows already in the transport's mapped request frame
    /// instead of this execution's resident input buffer.
    /// # Safety
    /// Same contract as `launch`: `hidden` addresses `rows * row_bytes`
    /// initialized wire rows on this execution's device, and the transport
    /// retains that storage until the stream work that reads it completes.
    pub unsafe fn launch_hidden(&mut self, rows: u32, hidden: *mut c_void) -> Result<()> {
        unsafe { self.launch_hidden_on(rows, false, self.stream(), Some(hidden)) }
    }
    unsafe fn launch_hidden_on(
        &mut self,
        rows: u32,
        include_shared: bool,
        stream: *mut c_void,
        hidden: Option<*mut c_void>,
    ) -> Result<()> {
        ensure!(
            !include_shared || self.shared.is_some(),
            "shared output belongs on coordinator RTX"
        );
        let (kernel, slots, _) = self.execution_state(rows)?;
        let mut pointers = *slots;
        if let Some(hidden) = hidden {
            pointers[0] = hidden;
        }
        let args = V41ExpertLaunchArgs::new(kernel.info(), pointers, rows, stream)?;
        unsafe {
            kernel.launch(&args)?;
        }
        if let Some(output) = &self.output {
            unsafe {
                self.reducer.launch(
                    [
                        slots[41].cast(),
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null(),
                    ],
                    if include_shared {
                        self.shared.as_ref().unwrap().buffer.ptr.cast()
                    } else {
                        std::ptr::null()
                    },
                    output.buffer.ptr.cast(),
                    rows,
                    1,
                    3,
                    stream,
                )?;
            }
        }
        Ok(())
    }

}
impl Drop for ExpertExecution<'_, '_> {
    fn drop(&mut self) {
        if let Err(error) = self.synchronize() {
            tracing::error!(%error,"draining V4.1 expert execution");
        }

    }
}

/// Reusable host exchange for the TCP fallback; RDMA can consume device route views.
pub struct HostExpertExchange {
    pub ids: Vec<i32>,
    pub routing: Vec<f32>,
    pub partials: Vec<u8>,
}
impl HostExpertExchange {
    /// Exact bytes owned by the reusable exchange at its admitted capacity.
    pub fn bytes_for(capacity: u32) -> Result<usize> {
        ensure!((1..=4096).contains(&capacity), "unsupported native host exchange capacity");
        let geometry = cuteafd_core::expert_geometry();
        let routes = capacity as usize * geometry.topk as usize;
        let row_bytes = geometry.reply_row_bytes().context("Spark reply row overflow")?;
        routes.checked_mul(8)
            .and_then(|routes| routes.checked_add(capacity as usize * row_bytes))
            .context("native host exchange size overflow")
    }
    pub fn new(capacity: u32) -> Result<Self> {
        let bytes = Self::bytes_for(capacity)?;
        let routes = capacity as usize * cuteafd_core::expert_geometry().topk as usize;
        Ok(Self {
            ids: vec![0; routes],
            routing: vec![0.0; routes],
            partials: vec![0; bytes - routes * 8],
        })
    }
}
impl ExpertExecution<'_, '_> {
    /// Execute once and deliver bounded frames using caller-owned index scratch.
    /// The sink must finish consuming each borrowed chunk before returning.
    /// A send failure aborts the wave; callers must not retry it on the same
    /// partially delivered response stream without resetting receiver state.
    pub fn execute_host_chunks<F>(
        &mut self,
        request: &cuteafd_transport::expert::BackboneRequest<'_>,
        executor_id: u64,
        exchange: &mut HostExpertExchange,
        row_indices: &mut [u32],
        max_frame_bytes: usize,
        mut sink: F,
    ) -> Result<()>
    where
        F: FnMut(cuteafd_transport::ExpertProtocolV2ResponseRef<'_>) -> Result<()>,
    {
        let chunk_rows = request.response_chunk_rows(max_frame_bytes)?;
        ensure!(
            row_indices.len() >= chunk_rows as usize,
            "response row-index scratch is too short"
        );
        let response = self.execute_host_request(request, executor_id, exchange)?;
        let stride = cuteafd_core::expert_geometry().row_bytes() as usize;
        for start in (0..request.rows()).step_by(chunk_rows as usize) {
            let end = start.saturating_add(chunk_rows).min(request.rows());
            let payload =
                &response.partial_output_payload[start as usize * stride..end as usize * stride];
            sink(request.response_chunk(
                executor_id,
                start,
                payload,
                row_indices,
                max_frame_bytes,
            )?)?;
        }
        Ok(())
    }

    /// Write the complete rank plane into the transport's registered send slot.
    /// Return None before execution when bounded frames or checksums need fallback.
    /// # Safety
    /// The slot is GPU-accessible on this device and exclusively owned until the
    /// caller emits the returned response; the transport retains it through send completion.
    pub unsafe fn execute_mapped_request(&mut self,
        request: &cuteafd_transport::expert::BackboneRequest<'_>, executor_id: u64,
        exchange: &mut HostExpertExchange, slot: CuteafdDeviceBuffer,
        hidden: Option<CuteafdDeviceBuffer>,
    ) -> Result<Option<cuteafd_transport::ExpertProtocolV2DeviceResponseRef<'static>>> {
        let prefix = cuteafd_transport::EXPERT_PROTOCOL_V2_RESPONSE_HEADER_LEN;
        let bytes = request.plane_bytes()?;
        if !request.permits_device_response() || slot.bytes < prefix + bytes { return Ok(None); }
        let output = CuteafdDeviceBuffer {
            ptr: unsafe { slot.ptr.cast::<u8>().add(prefix).cast() }, bytes, ..slot
        };
        // Validate the destination descriptor before launching any GPU work.
        let response = request.response_device(executor_id, output)?;
        self.execute_request_output(request, executor_id, exchange, Some(output), hidden)?;
        Ok(Some(response))
    }

    /// # Safety
    /// Transport retains mapped request/reply frames until this unit's fence and send complete.
    pub unsafe fn execute_mapped_payload(&mut self,
        request: &cuteafd_transport::expert::BackboneRequest<'_>, executor_id: u64,
        exchange: &mut HostExpertExchange, mapped: cuteafd_transport::ProtocolV2RequestDevicePayload)
        -> Result<Option<cuteafd_transport::ExpertProtocolV2DeviceResponseRef<'static>>> {
        let Some(slot) = mapped.response_slot else { return Ok(None) };
        let prefix = cuteafd_transport::EXPERT_PROTOCOL_V2_RESPONSE_HEADER_LEN;
        let bytes = request.plane_bytes()?;
        if !request.permits_device_response() || slot.bytes < prefix + bytes { return Ok(None); }
        // SAFETY: validated output range is inside the exclusively retained frame.
        let output = CuteafdDeviceBuffer { ptr: unsafe { slot.ptr.cast::<u8>().add(prefix).cast() }, bytes, ..slot };
        let response = request.response_device(executor_id, output)?;
        self.execute_request_output(request, executor_id, exchange, Some(output), Some(mapped.hidden_payload))?;
        Ok(Some(response))
    }

    /// Host fallback from a validated wire request to a compact BF16 rank response.
    /// The borrowed response prevents reuse of exchange storage until encoding/send ends.
    pub fn execute_host_request<'a>(
        &mut self,
        request: &cuteafd_transport::expert::BackboneRequest<'_>,
        executor_id: u64,
        exchange: &'a mut HostExpertExchange,
    ) -> Result<cuteafd_transport::ExpertProtocolV2ResponseRef<'a>> {
        self.execute_request_output(request, executor_id, exchange, None, None)?;
        request.response(executor_id, &exchange.partials[..request.plane_bytes()?])
    }

    fn execute_request_output(&mut self,
        request: &cuteafd_transport::expert::BackboneRequest<'_>, executor_id: u64,
        exchange: &mut HostExpertExchange, destination: Option<CuteafdDeviceBuffer>,
        hidden_view: Option<CuteafdDeviceBuffer>,
    ) -> Result<()> {
        let layer = match self._weights.layer {
            ExpertLayer::Backbone { layer, .. }
            | ExpertLayer::BackboneSparkTp { layer, .. } => layer,
            _ => anyhow::bail!("backbone requests cannot execute on RTX dSpark weights"),
        };
        ensure!(
            request.layer() as usize == layer,
            "request does not match resident expert layer"
        );
        ensure!(executor_id != 0, "native response needs executor identity");
        validate_live_rows(request.rows() as usize, self.live_capacity)?;
        request.require_input_dtype(self.kernel.info().input_dtype)?;
        if self.deferred {
            if let (Some(input), Some(output)) = (hidden_view, destination) {
                if self.stage(request, input, output, executor_id)? { return Ok(()); }
            }
        }
        let stage = self.pending.next_slot()?;
        let routes = request.rows() as usize * cuteafd_core::expert_geometry().topk as usize;
        let bytes = request.plane_bytes()?;
        ensure!(
            exchange.partials.len() >= bytes,
            "host exchange is too small"
        );
        request.copy_routes_into(&mut exchange.ids, &mut exchange.routing)?;
        let started = self.timing.as_ref().map(|_| std::time::Instant::now());
        // Supported hosts and CUDA use the checkpoint/wire little-endian byte order.
        ensure!(
            cfg!(target_endian = "little"),
            "native host exchange requires little-endian storage"
        );
        // Every copy follows the preceding unit's consumers on this stream.
        // Mapped sources stay transport-owned; converted routes stay in this
        // unit's pinned staging until its own completion fence.
        let hidden_bytes = request.hidden().len();
        ensure!(hidden_bytes <= self.hidden.buffer.bytes, "native request staging is too small");
        self.route_staging.pack(stage, request)?;
        let device = self.hidden.buffer.device_id;
        let mut in_frame = None;
        let uploaded = (|| -> Result<()> { unsafe {
            // The unit's pace starts before its input copies (#762).
            self.pending.arrive(self.stream())?;
            match hidden_view.filter(|view| view.bytes >= hidden_bytes) {
                // The kernel reads the rows from its input pointer exactly as
                // it would read the resident copy, and the transport retains
                // the frame until this unit's fence, so an aligned same-device
                // view is input storage: read it where it landed and skip the
                // LPDDR-to-LPDDR copy pass.
                Some(view) if view.ptr as usize % 16 == 0 && view.device_id == device =>
                    in_frame = Some(view.ptr),
                Some(view) => self.library.copy_d2d_async(self.hidden.buffer,
                    CuteafdDeviceBuffer { bytes: hidden_bytes, ..view }, hidden_bytes, self.stream())?,
                None => self.library.copy_h2d_async(self.hidden.buffer, request.hidden(), self.stream())?,
            }
            self.route_staging.upload(stage, 0, routes, self.ids.buffer, self.routing.buffer, self.stream())?;
            Ok(())
        } })();
        if let Err(error) = uploaded { self.synchronize()?; return Err(error); }
        let uploaded_us = started.map(|t| t.elapsed().as_micros() as u64);
        if let Some(timing) = &self.timing {
            unsafe {
                timing.record(0, self.stream())?;
            }
        }
        // SAFETY: this worker retains events, inputs and stream through the barrier below.
        unsafe {
            if let Some(timing) = &self.worker_timing { timing.record(0, self.stream())?; }
            match in_frame {
                Some(hidden) => self.launch_hidden(request.rows(), hidden)?,
                None => self.launch(request.rows(), false)?,
            }
        }
        if let Some(timing) = &self.timing {
            unsafe {
                timing.record(1, self.stream())?;
            }
        }
        let compressed = request.output_dtype() != cuteafd_transport::ExpertV2Dtype::Bf16;
        ensure!(!compressed || destination.is_some(), "compressed replies require a mapped response slot");
        let output = destination.filter(|_| !compressed).unwrap_or(self
            .compact_output
            .as_ref()
            .context("missing compact output")?
            .buffer);
        if compressed {
            let (kernel, slots, scratch) = self.execution_state(request.rows())?;
            let kind = kernel.output_kind();
            let source = native_waves::route_plane(kind, slots[41], request.rows() as usize, scratch.buffer.device_id)?;
            // SAFETY: raw native output and mapped destination remain live through
            // this unit's fence. The fused launch replaces compact+quantize only.
            unsafe { self.native_reply.as_ref().context("missing native reply")?.launch(request.output_dtype(),
                kind, source, destination.context("missing compressed destination")?, request.rows() as usize,
                self.stream())?; }
        } else {
            // SAFETY: existing BF16 default keeps the original reducer and rounding.
            unsafe {
                let reducer = self.compact_reducer.as_ref().context("missing compact reducer")?;
                let (kernel, slots, _) = self.execution_state(request.rows())?;
                match kernel.output_kind() {
                    cuteafd_ffi::V41ExpertOutputKind::Fp32Tokens =>
                        reducer.compact_tokens(slots[41].cast(), output.ptr.cast(), request.rows(), self.stream())?,
                    cuteafd_ffi::V41ExpertOutputKind::Bf16Routes =>
                        reducer.compact_bf16_routes(slots[41].cast(), output.ptr.cast(), request.rows(), self.stream())?,
                    cuteafd_ffi::V41ExpertOutputKind::Fp32Routes =>
                        reducer.compact(self.route_partials(request.rows())?.ptr.cast(),
                            output.ptr.cast(), request.rows(), self.stream())?,
                }
            }
        }
        if let Some(timing) = &self.timing {
            unsafe {
                timing.record(2, self.stream())?;
            }
        }
        // SAFETY: the reducer and kernel precede this end event on the owned stream.
        unsafe {
            if let Some(timing) = &self.worker_timing { timing.record(1, self.stream())?; }
        }
        // This unit's fence releases its mapped I/O independently of later
        // requests already queued on the same stream.
        if self.deferred && destination.is_some() {
            // SAFETY: all copies, math and output writes precede this unit fence.
            unsafe { self.pending.record((request.request_id(), request.layer(), request.rows(), executor_id), self.stream())?; }
            if self.waves.is_some() { self.timing_units.push_back(true); }
            return Ok(());
        }
        self.synchronize()?;
        if let Some(timing) = &mut self.worker_timing {
            // SAFETY: synchronize completed both event records.
            unsafe { timing.publish(request.request_id(), request.layer(), request.rows(), executor_id, "native")?; }
        }
        let executed_us = started.map(|t| t.elapsed().as_micros() as u64);
        if destination.is_none() {
            self.stream
                .as_ref()
                .context("expert execution stream missing")?
                .copy_d2h(&mut exchange.partials[..bytes], CuteafdDeviceBuffer { bytes, ..output })?;
        }
        if let (Some(timing), Some(started)) = (&self.timing, started) {
            let total_us = started.elapsed().as_micros() as u64;
            let (kernel_us, compact_us) = unsafe { timing.elapsed_us()? };
            let mut histogram = vec![0u32; cuteafd_core::expert_geometry().experts as usize];
            for &expert in &exchange.ids[..routes] {
                if let Some(slot) = histogram.get_mut(expert as usize) {
                    *slot += 1;
                }
            }
            let active_experts = histogram.iter().filter(|&&count| count != 0).count();
            // Exact expert-local M=1..16; final bin is M>=17. These counts
            // describe routed rows before the kernel pads them to its M tile.
            let mut expert_rows_histogram = [0u32; 17];
            let mut expert_rows_tail_routes = 0u32;
            for &count in &histogram {
                if count > 0 {
                    expert_rows_histogram[count.min(17) as usize - 1] += 1;
                    if count > 16 {
                        expert_rows_tail_routes += count;
                    }
                }
            }
            let unique_expert_weight_bytes =
                self._weights.budget().resident_bytes / histogram.len() * active_experts;
            tracing::debug!(target: "cuteafd::expert_timing",
                layer, executor_id, rows=request.rows(), active_experts, direct_registered_output=destination.is_some(),
                kernel_capacity=self.execution_state(request.rows())?.0.info().capacity_rows,
                max_expert_rows=histogram.iter().copied().max().unwrap_or(0),
                ?expert_rows_histogram, expert_rows_tail_routes,
                unique_expert_weight_bytes, output_bytes=bytes,
                upload_us=uploaded_us.unwrap(), kernel_us, compact_us,
                execution_host_us=executed_us.unwrap()-uploaded_us.unwrap(),
                download_us=total_us-executed_us.unwrap(), total_us,
                "native expert execution");
        }
        Ok(())
    }
}

#[cfg(test)]
mod mapped_tests;

#[cfg(test)]
mod native_wave_tests;

#[cfg(test)]
mod capacity_tests {
    use super::*;

    #[test]
    fn rows_above_live_are_refused_even_when_the_compiled_export_covers_them() {
        validate_capacity(4096, 2048).unwrap();
        validate_live_rows(2048, 2048).unwrap();
        let error = validate_live_rows(2049, 2048).unwrap_err();
        assert_eq!(error, NativeExpertCapacityError::RowsExceedLive { rows: 2049, live: 2048 });
        let error = anyhow::Error::from(error);
        assert!(error.downcast_ref::<NativeExpertCapacityError>().is_some());
        assert_eq!(error.to_string(), "native expert rows 2049 exceed live capacity 2048");
        assert!(validate_capacity(1024, 2048).is_err());
        assert!(validate_capacity(4096, 0).is_err());
        assert!(validate_capacity(4097, 2048).is_err());
    }

    #[test]
    fn compiled_scratch_is_retained_but_row_storage_uses_live_extent() {
        let info = cuteafd_ffi::V41ExpertInfo { role: 1, capacity_rows: 4096,
            hidden_size: 5120, topk: 8, input_dtype: 7, scratch_bytes: 1 << 30,
            ..Default::default() };
        let compiled = ExpertExecutionBudget::from_info(info, 4096, 128, 256).unwrap();
        let live = ExpertExecutionBudget::from_info(info, 2048, 128, 256).unwrap();
        assert_eq!(live.scratch_bytes, compiled.scratch_bytes);
        assert_eq!(live.decode_scratch_bytes, compiled.decode_scratch_bytes);
        assert_eq!(live.small_scratch_bytes, compiled.small_scratch_bytes);
        assert_eq!(live.hidden_bytes * 2, compiled.hidden_bytes);
        assert_eq!(live.routing_bytes * 2, compiled.routing_bytes);
        assert_eq!(live.output_and_shared_bytes * 2, compiled.output_and_shared_bytes);
    }
}

#[cfg(test)]
mod timing_role_tests {
    /// The timing gate is the same predicate that selects the compact output
    /// and reducer, so the Spark shard families (roles 5/6/7/8) and the legacy
    /// grouped Spark TP4 (role 1) all publish the routed breakdown; the dSpark,
    /// full-width RTX and RTX TP2 roles do not.
    #[test]
    fn routed_timing_is_enabled_for_the_compact_output_roles() {
        for role in [1u32, 5, 6, 7, 8] {
            assert!(super::compact_output_role(role), "role {role} must be timed");
        }
        for role in [0u32, 2, 3, 4, 9, u32::MAX] {
            assert!(!super::compact_output_role(role), "role {role} must not be timed");
        }
    }

    /// A TP6 worker must allocate the compact output buffer and load
    /// the compact reducer exactly like the other Spark shard families; a
    /// missing role 7 would silently fall back to the uncompacted path.
    #[test]
    fn pure_tp6_role_selects_the_compact_output_path() {
        assert!(super::compact_output_role(
            crate::shared::spark_topology::SPARK_TP6_ROLE
        ));
        assert_eq!(crate::shared::spark_topology::SPARK_TP6_ROLE, 7);
    }
}

#[cfg(test)]
mod exchange_tests {
    use super::HostExpertExchange;
    #[test]
    fn exchange_charges_bf16_rows_and_route_extents() {
        let geometry = cuteafd_core::expert_geometry();
        for capacity in [1, 16, 64, 65, 4096] {
            let exchange = HostExpertExchange::new(capacity).unwrap();
            assert_eq!(exchange.ids.len(), capacity as usize * geometry.topk as usize);
            assert_eq!(exchange.routing.len(), exchange.ids.len());
            assert_eq!(exchange.partials.len(), capacity as usize * geometry.hidden as usize * 2);
            assert_eq!(HostExpertExchange::bytes_for(capacity).unwrap(),
                exchange.ids.len() * 4 + exchange.routing.len() * 4 + exchange.partials.len());
        }
        for capacity in [0, 4097, u32::MAX] {
            assert!(HostExpertExchange::new(capacity).is_err());
            assert!(HostExpertExchange::bytes_for(capacity).is_err());
        }
    }
}
