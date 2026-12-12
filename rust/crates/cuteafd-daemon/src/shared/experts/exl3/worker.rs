//! Spark request adapter: preserve the compact BF16 wire response and write
//! directly into registered send storage when the transport permits it.
use super::{
    execution::{Exl3Epilogue, Exl3Execution, Exl3Exports, Exl3InputFormat, Exl3Modules, Exl3ReductionPlan, Exl3RowPolicy, Exl3Workspace},
    Exl3Weights,
};
use crate::shared::experts::execution::HostExpertExchange;
use crate::shared::experts::execution::waves::Wave;
use crate::shared::memory::{DeviceAllocation, HostAllocation, LoadStream};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{CuteafdDeviceBuffer, CuteafdHostBuffer, NativeLibrary};
use cuteafd_transport::{
    expert::BackboneRequest, ExpertProtocolV2DeviceResponseRef, ExpertProtocolV2ResponseRef,
    ExpertV2Dtype, EXPERT_PROTOCOL_V2_RESPONSE_HEADER_LEN,
};
use std::{io::Write, path::Path, rc::Rc};

/// How a call uploads its routes and waits for its GPU work
/// (`CUTEAFD_EXL3_WORKER_PATH`, read once when the worker is built).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HostPath {
    /// `async` (default): the routes are written straight into pinned
    /// staging and uploaded with one batched asynchronous copy, so the host
    /// goes on to launch while the copy runs; the wire decode reads the
    /// hidden rows in the mapped request frame instead of a copy of them; the
    /// worker thread then polls the stream, which returns within a query of
    /// the top-k sum's completion.
    Async,
    /// `blocking`: the hidden rows copied on the stream, two synchronous route
    /// copies, then a blocking stream synchronize.
    Blocking,
}

impl HostPath {
    fn parse(value: Option<&str>) -> Result<Self> {
        match value {
            None | Some("") | Some("async") => Ok(Self::Async),
            Some("blocking") => Ok(Self::Blocking),
            Some(other) => anyhow::bail!("CUTEAFD_EXL3_WORKER_PATH must be async or blocking, not {other:?}"),
        }
    }

    fn from_env() -> Result<Self> {
        Self::parse(std::env::var("CUTEAFD_EXL3_WORKER_PATH").ok().as_deref())
    }
}

/// Opt-in capture of every call's routes for kernel benchmarks
/// (`CUTEAFD_EXL3_ROUTE_DUMP=<path prefix>`, written to
/// `<prefix>.<executor id>.bin`). Records: four little-endian u32 (magic
/// 0x31455452, layer, rows, top-k), then the int32 expert ids and the FP32
/// gate weights of the call's `rows * top-k` routes, in request order. At most
/// `CUTEAFD_EXL3_ROUTE_DUMP_CALLS` calls (default 200,000) are kept.
struct RouteDump {
    writer: std::io::BufWriter<std::fs::File>,
    remaining: u64,
}

impl RouteDump {
    const MAGIC: u32 = 0x3145_5452;

    fn from_env(executor_id: u64) -> Result<Option<Self>> {
        let Some(prefix) = std::env::var_os("CUTEAFD_EXL3_ROUTE_DUMP").filter(|p| !p.is_empty()) else {
            return Ok(None);
        };
        let remaining = match std::env::var("CUTEAFD_EXL3_ROUTE_DUMP_CALLS") {
            Ok(value) => value.parse().context("CUTEAFD_EXL3_ROUTE_DUMP_CALLS must be a call count")?,
            Err(_) => 200_000,
        };
        let mut path = prefix;
        path.push(format!(".{executor_id}.bin"));
        let path = std::path::PathBuf::from(path);
        tracing::info!(path = %path.display(), calls = remaining, "EXL3 worker route dump");
        Self::open(&path, remaining).map(Some)
    }

    fn open(path: &Path, calls: u64) -> Result<Self> {
        let file = std::fs::OpenOptions::new().create(true).append(true).open(path)
            .with_context(|| format!("opening the EXL3 route dump {}", path.display()))?;
        Ok(Self { writer: std::io::BufWriter::with_capacity(1 << 20, file), remaining: calls })
    }

    fn record(&mut self, layer: u32, rows: u32, topk: u32, ids: &[i32], weights: &[f32]) -> Result<()> {
        if self.remaining == 0 {
            return Ok(());
        }
        self.remaining -= 1;
        for word in [Self::MAGIC, layer, rows, topk] {
            self.writer.write_all(&word.to_le_bytes())?;
        }
        for id in ids {
            self.writer.write_all(&id.to_le_bytes())?;
        }
        for weight in weights {
            self.writer.write_all(&weight.to_le_bytes())?;
        }
        if self.remaining == 0 {
            self.writer.flush()?;
        }
        Ok(())
    }
}

impl Drop for RouteDump {
    fn drop(&mut self) {
        if let Err(error) = self.writer.flush() {
            tracing::warn!(%error, "flushing the EXL3 route dump");
        }
    }
}

pub(crate) struct Exl3Worker<'a> {
    // Drain the stream before dropping kernels, weights or input allocations.
    stream: LoadStream<'a>,
    // Opt-in diagnostics: allocate events once; the default path never records them.
    timing: Option<[crate::shared::memory::device::Event<'a>; 2]>,
    worker_timing: Option<super::super::execution::timing::WorkerTiming<'a>>,
    executions: Vec<Exl3Execution<'a>>,
    row_policy: Exl3RowPolicy,
    input_format: Exl3InputFormat,
    reduction_plan: Exl3ReductionPlan,
    capacity: usize,
    inputs: [DeviceAllocation<'a>; 3],
    /// Pinned staging of a call's routes, laid out as `inputs[1]` and
    /// `inputs[2]` receive them: int32 ids
    /// from the start, FP32 gate weights from `weights_offset`. Every
    /// queued unit keeps its own staging until its completion fence permits reuse.
    staging: Vec<HostAllocation<'a>>,
    weights_offset: usize,
    host_path: HostPath,
    route_dump: Option<RouteDump>,
    library: &'a NativeLibrary,
    layer_ids: Vec<usize>,
    layer: usize,
    executor_id: u64,
    /// Mapped requests return queued; the owner emits each reply after its unit fence.
    deferred: bool,
    /// A deferred request whose expert timing publishes at [`Self::complete`]:
    /// (request id, layer, rows, executor id).
    pending: super::super::execution::timing::PendingUnits<'a>,
    /// The owner's epilogue: partial-reply owners merge only partial requests.
    epilogue: Exl3Epilogue,
    /// Per-expert partial replies (models with a per-expert output norm): the
    /// epilogue that replaces the weighted top-k sum for flagged requests.
    partial: Option<super::partial::PartialEpilogue<'a>>,
    reply_fused: Option<super::super::reply::Exl3Reply<'a>>,
    /// The layer set and `<layout>/m8192-segments`, for a prefill owner's
    /// merged-wave program (`prepare_waves`).
    weights: Rc<Vec<Exl3Weights<'a>>>,
    segments_directory: Option<std::path::PathBuf>,
    /// Merged-wave staging and its row-addressed program (prefill owner only).
    waves: Option<super::super::execution::waves::WaveStaging<'a>>,
    segments: Option<Exl3Execution<'a>>,
    /// Staged wire rows of every buffered unit (owner of `waves`' plane).
    staged_plane: Option<DeviceAllocation<'a>>,
    /// Per queued unit while waves are prepared: whether it publishes a
    /// worker timing span (a merged wave records one span for all members).
    timing_units: std::collections::VecDeque<bool>,
}

/// EXL3's pinned per-unit route staging as wave-staging route planes.
struct Exl3Routes<'s, 'a> { staging: &'s [HostAllocation<'a>], weights_offset: usize, library: &'a NativeLibrary }
impl<'a> super::super::execution::waves::UnitRoutes<'a> for Exl3Routes<'_, 'a> {
    fn pack(&mut self, slot: usize, request: &BackboneRequest<'_>) -> Result<()> {
        let routes = request.rows() as usize * cuteafd_core::expert_geometry().topk as usize;
        ensure!(routes * 4 <= self.weights_offset, "EXL3 staged routes exceed capacity");
        let base = self.staging.get(slot).context("EXL3 route staging slot")?.buffer.ptr.cast::<u8>();
        // SAFETY: two disjoint typed planes inside the exclusively owned pinned slot.
        unsafe {
            request.copy_routes_into(std::slice::from_raw_parts_mut(base.cast::<i32>(), routes),
                std::slice::from_raw_parts_mut(base.add(self.weights_offset).cast::<f32>(), routes))
        }
    }
    unsafe fn upload(&self, slot: usize, count: usize, ids: CuteafdDeviceBuffer, weights: CuteafdDeviceBuffer,
        stream: *mut std::ffi::c_void) -> Result<()> {
        ensure!(count * 4 <= self.weights_offset, "EXL3 staged route upload exceeds the slot");
        let staged = self.staging.get(slot).context("EXL3 route staging slot")?.buffer;
        let ids_source = CuteafdHostBuffer { bytes: count * 4, ..staged };
        // SAFETY: the weights plane starts inside the pinned slot.
        let weight_source = CuteafdHostBuffer { ptr: unsafe { staged.ptr.cast::<u8>().add(self.weights_offset) }.cast(),
            bytes: count * 4, ..staged };
        // SAFETY: caller retains the slot and both destinations through the unit fence.
        unsafe { self.library.copy_host_buffers_h2d_batch_async(&[ids, weights], &[ids_source, weight_source],
            &[count * 4, count * 4], stream) }
    }
}

/// Queue one EXL3 wave's expert math (no copies or fences): a lone member
/// runs the ordinary program on its staged slice, a merged wave the
/// row-addressed program. Partial-reply and compressed (FP8/NVFP4) members
/// run the core, then each member's own epilogue (the singleton unit's) over
/// its rows of the wave's FC2 into its own reply payload.
#[allow(clippy::too_many_arguments)]
fn launch_exl3_wave<'a>(executions: &mut [Exl3Execution<'a>], segments: &mut Option<Exl3Execution<'a>>,
    partial: &mut Option<super::partial::PartialEpilogue<'a>>, reply: &Option<super::super::reply::Exl3Reply<'a>>,
    reduction: &Exl3ReductionPlan, row_policy: Exl3RowPolicy, stream: *mut std::ffi::c_void,
    worker_timing: &Option<super::super::execution::timing::WorkerTiming<'a>>,
    timing_units: &mut std::collections::VecDeque<bool>,
    wave: &Wave<'_>) -> Result<()> {
    // SAFETY: every member's slice and reply, the routes and tables stay
    // retained through the member fences recorded after this launch.
    unsafe {
        if let Some(timing) = worker_timing { timing.record(0, stream)?; }
        if wave.members.first().is_some_and(|member| member.partial.is_some()) {
            let epilogue = partial.as_mut().filter(|epilogue| epilogue.merges_waves())
                .context("EXL3 partial-reply wave without a merging partial epilogue")?;
            let inputs = [wave.input, wave.ids, wave.weights];
            let sources = if wave.segmented {
                segments.as_mut().context("EXL3 merged wave without its row-addressed program")?
                    .launch_layer_segments_core(wave.layer, inputs, wave.rows, stream)?
            } else {
                let required = row_policy.required_capacity(wave.rows);
                let index = reduction.execution_index(wave.rows, required, executions.iter().map(|e| e.capacity()))?;
                executions[index].launch_layer_core(wave.layer, inputs, wave.rows, stream)?
            };
            let geometry = cuteafd_core::expert_geometry();
            let mut first = 0;
            for member in wave.members {
                let plan = member.partial.as_ref().context("EXL3 wave mixes partial and combined replies")?;
                let rows = member.identity.2 as usize;
                epilogue.launch_member(member.slot, plan, rows, first, wave.rows, geometry.topk as usize,
                    geometry.hidden as usize, sources, wave.ids, member.output, stream)?;
                first += rows;
            }
        } else if wave.output_dtype != ExpertV2Dtype::Bf16 {
            let reply = reply.as_ref().filter(|reply| reply.produces(wave.output_dtype))
                .context("compressed EXL3 wave without its reply producer")?;
            let inputs = [wave.input, wave.ids, wave.weights];
            let sources = if wave.segmented {
                segments.as_mut().context("EXL3 merged wave without its row-addressed program")?
                    .launch_layer_segments_core(wave.layer, inputs, wave.rows, stream)?
            } else {
                let required = row_policy.required_capacity(wave.rows);
                let index = reduction.execution_index(wave.rows, required, executions.iter().map(|e| e.capacity()))?;
                executions[index].launch_layer_core(wave.layer, inputs, wave.rows, stream)?
            };
            let geometry = cuteafd_core::expert_geometry();
            let (topk, hidden) = (geometry.topk as usize, geometry.hidden as usize);
            for (member, first, rows) in wave.member_rows() {
                reply.launch(member.output_dtype, sources.rows(first, rows, topk, hidden)?,
                    Wave::member_routes(wave.ids, first, rows, topk)?, Wave::member_routes(wave.weights, first, rows, topk)?,
                    member.output, rows, stream)?;
            }
        } else if wave.segmented {
            segments.as_mut().context("EXL3 merged wave without its row-addressed program")?
                .launch_layer_segments(wave.layer, [wave.input, wave.ids, wave.weights], wave.output, wave.rows, stream)?;
        } else {
            let required = row_policy.required_capacity(wave.rows);
            let index = reduction.execution_index(wave.rows, required, executions.iter().map(|e| e.capacity()))?;
            executions[index].launch_layer_into(wave.layer, [wave.input, wave.ids, wave.weights], wave.rows,
                stream, wave.output)?;
        }
        if let Some(timing) = worker_timing { timing.record(1, stream)?; }
    }
    // One timing span per wave: its first member publishes it, the rest skip.
    timing_units.extend((0..wave.members.len()).map(|index| index == 0));
    Ok(())
}

fn mapped_reply_fits(dtype: ExpertV2Dtype, device_response: bool, capacity: Option<usize>,
    payload: usize) -> Result<bool> {
    let required = EXPERT_PROTOCOL_V2_RESPONSE_HEADER_LEN.checked_add(payload).context("EXL3 reply size overflow")?;
    let fits = device_response && capacity.is_some_and(|bytes| bytes >= required);
    ensure!(fits || dtype != ExpertV2Dtype::F32,
        "native FP32 reply requires a complete mapped send slot without checksum");
    Ok(fits)
}

impl<'a> Exl3Worker<'a> {
    /// Serve flagged partial-reply requests with `epilogue` (resolved at startup).
    pub(crate) fn install_partial_epilogue(&mut self, epilogue: super::partial::PartialEpilogue<'a>) -> Result<()> {
        ensure!(
            epilogue.slots() == self.pending.slots(),
            "partial epilogue slot count ({}) differs from worker queue ({})",
            epilogue.slots(),
            self.pending.slots()
        );
        self.partial = Some(epilogue);
        Ok(())
    }

    fn capacities(capacity: u32) -> Result<Vec<u32>> {
        Ok(Exl3RowPolicy::active().capacities(capacity as usize)?)
    }

    /// Validate every capacity before allocating or reading resident weights,
    /// including that each export carries the requested decode schedule.
    pub(crate) fn validate_exports(directory: &Path, capacity: u32, rank: usize, exports: Exl3Exports)
        -> Result<()> {
        ensure!(rank < 8, "EXL3 worker rank must be 0..7");
        exports.validate(Exl3RowPolicy::active())?;
        for c in Self::capacities(capacity)? {
            exports.check_export(directory, c)?;
            Exl3Execution::validate_artifact(&exports.directory(directory, c))?;
        }
        Ok(())
    }

    pub(crate) fn validate_planned_residency(directory: &Path, capacity: u32,
        exports: Exl3Exports, layout: &cuteafd_loader::V41Exl3Residency,
        geometry: cuteafd_core::ExpertGeometry) -> Result<()> {
        for c in Self::capacities(capacity)? {
            Exl3Execution::validate_planned_residency(&exports.directory(directory, c), layout, geometry)?;
        }
        Ok(())
    }

    /// All endpoints of an EXL3 owner use one input representation. A
    /// BF16 endpoint loads BF16-input exports directly, not FP8 wire decoders.
    pub(crate) fn input_format(model: Option<&cuteafd_transport::worker_selection::ModelAdmission>)
        -> Result<Exl3InputFormat> {
        use cuteafd_core::SparkIngress;
        let Some(model) = model else { return Ok(Exl3InputFormat::Fp8K32); };
        ensure!(!model.endpoints.is_empty(), "EXL3 needs a sealed input endpoint");
        if model.endpoints.iter().all(|e| e.ingress == SparkIngress::Bf16) {
            Ok(Exl3InputFormat::Bf16)
        } else {
            ensure!(model.endpoints.iter().all(|e| e.ingress == SparkIngress::Fp8K32),
                "EXL3 endpoints must agree on BF16 or FP8 K32 ingress");
            Ok(Exl3InputFormat::Fp8K32)
        }
    }

    fn wire_row_bytes(format: Exl3InputFormat) -> usize {
        let hidden = cuteafd_core::expert_geometry().hidden as usize;
        match format {
            Exl3InputFormat::Bf16 => hidden * 2,
            Exl3InputFormat::Fp8K32 => hidden + hidden / 32,
        }
    }

    fn topk() -> usize {
        cuteafd_core::expert_geometry().topk as usize
    }

    pub(crate) fn plan(directory: &Path, capacity: u32, exports: Exl3Exports,
        epilogue: Exl3Epilogue) -> Result<usize> {
        Self::plan_for_input(directory, capacity, exports, epilogue, Exl3InputFormat::Fp8K32)
    }

    pub(crate) fn plan_for_input(directory: &Path, capacity: u32, exports: Exl3Exports,
        epilogue: Exl3Epilogue, format: Exl3InputFormat) -> Result<usize> {
        let directories: Vec<_> = Self::capacities(capacity)?.into_iter()
            .map(|c| exports.directory(directory, c)).collect();
        Exl3ReductionPlan::new(&directories)?;
        Exl3Workspace::plan(&directories, format, epilogue)?
            .checked_add(capacity as usize * (Self::wire_row_bytes(format) + Self::topk() * 8))
            .context("EXL3 worker workspace budget overflow")
    }

    fn validate_rank(world: usize, rank: usize) -> Result<()> {
        ensure!((1..=8).contains(&world) && rank < world,
            "EXL3 worker requires declared Spark TP1..8 weights and rank below world");
        Ok(())
    }

    fn resident_layers<'w>(layouts: impl IntoIterator<Item = &'w cuteafd_loader::V41Exl3Residency>)
        -> Result<Vec<usize>> {
        let mut layouts = layouts.into_iter();
        let first = layouts.next().context("EXL3 worker has no layers")?;
        Self::validate_rank(first.world, first.rank)?;
        let mut ids = Vec::new();
        for layout in std::iter::once(first).chain(layouts) {
            let cuteafd_loader::V41Exl3Layer::Backbone(layer) = layout.layer else {
                anyhow::bail!("EXL3 Spark worker requires backbone layers");
            };
            ensure!(ids.last().is_none_or(|previous| *previous < layer),
                "EXL3 worker layer IDs must be sorted and unique");
            ensure!(layout.world == first.world && layout.rank == first.rank
                && layout.intermediate_start == first.intermediate_start
                && layout.intermediate == first.intermediate && layout.experts == first.experts
                && layout.tiers == first.tiers,
                "EXL3 worker layers must share TP rank and storage geometry");
            ids.push(layer);
        }
        Ok(ids)
    }

    fn validate_layer(layer_ids: &[usize], index: usize, requested: usize) -> Result<()> {
        let selected = layer_ids.get(index).context("requested EXL3 layer is not resident")?;
        ensure!(*selected == requested, "request does not match selected EXL3 layer");
        Ok(())
    }

    pub(crate) fn new(
        library: &'a NativeLibrary,
        weights: Rc<Vec<Exl3Weights<'a>>>,
        directory: &Path,
        capacity: u32,
        available_bytes: usize,
        exports: Exl3Exports,
        epilogue: Exl3Epilogue,
    ) -> Result<Self> {
        Self::with_modules(library, weights, directory, capacity, available_bytes, exports, epilogue, None, Exl3InputFormat::Fp8K32)
    }

    pub(crate) fn with_modules(
        library: &'a NativeLibrary, weights: Rc<Vec<Exl3Weights<'a>>>, directory: &Path,
        capacity: u32, available_bytes: usize, exports: Exl3Exports, epilogue: Exl3Epilogue,
        modules: Option<Vec<Exl3Modules<'a>>>,
        input_format: Exl3InputFormat,
    ) -> Result<Self> {
        let first = weights.first().context("EXL3 worker has no layers")?;
        let layer_ids = Self::resident_layers(weights.iter().map(|weight| &weight.layout))?;
        let rank = first.layout.rank;
        let budget = Self::plan_for_input(directory, capacity, exports, epilogue, input_format)?;
        ensure!(
            budget <= available_bytes,
            "EXL3 worker workspace exceeds device budget"
        );
        let mut executions = Vec::new();
        let row_policy = Exl3RowPolicy::active();
        let capacities = Self::capacities(capacity)?;
        let directories: Vec<_> = capacities.iter().map(|&c| exports.directory(directory, c)).collect();
        let reduction_plan = Exl3ReductionPlan::new(&directories)?;
        let arena = Exl3Workspace::new(library, &directories, epilogue)?;
        let mut modules = modules.map(Vec::into_iter);
        if let Some(modules) = &modules {
            ensure!(modules.len() == capacities.len(), "EXL3 warmed capacity count mismatch");
        }
        for c in capacities {
            let module = match modules.as_mut() {
                Some(modules) => modules.next().context("missing warmed EXL3 capacity")?,
                // SAFETY: validated trusted packages on the current owner device.
                None => unsafe { Exl3Modules::load(library, &exports.directory(directory, c), input_format)? },
            };
            // SAFETY: this worker serializes all executions sharing the arena.
            let execution = unsafe {
                Exl3Execution::with_modules(library, weights.clone(), module, epilogue, Some(arena.clone()))?
            };
            ensure!(
                execution.capacity() == c as usize && execution.output_element_bytes() == if cuteafd_core::expert_geometry().fp32_combined_reply() { 4 } else { 2 },
                "EXL3 Spark export must match planned capacity and admitted response precision"
            );
            executions.push(execution);
        }
        let topk = Self::topk();
        let weights_offset = capacity as usize * topk * 4;
        let staging = (0..1).map(|_| HostAllocation::new(library,
            weights_offset + capacity as usize * topk * 4, crate::shared::memory::tag(crate::shared::memory::MemoryKind::Workspace, "experts/workspace/route_staging")))
            .collect::<Result<Vec<_>>>()?;
        let host_path = HostPath::from_env()?;
        let executor_id = cuteafd_transport::expert::SparkWorld::canonical(first.layout.world)?.topology().executor_id(rank)?;
        let route_dump = RouteDump::from_env(executor_id)?;
        let inputs = [
            DeviceAllocation::new(library, capacity as usize * Self::wire_row_bytes(input_format), crate::shared::memory::tag(crate::shared::memory::MemoryKind::Workspace, "experts/workspace/hidden"))?,
            DeviceAllocation::new(library, capacity as usize * topk * 4, crate::shared::memory::tag(crate::shared::memory::MemoryKind::Workspace, "experts/workspace/routes"))?,
            DeviceAllocation::new(library, capacity as usize * topk * 4, crate::shared::memory::tag(crate::shared::memory::MemoryKind::Workspace, "experts/workspace/routes"))?,
        ];
        ensure!(
            executions
                .iter()
                .map(|e| e.workspace_bytes())
                .sum::<usize>()
                + inputs.iter().map(|b| b.buffer.bytes).sum::<usize>()
                + arena.bytes()
                == budget,
            "EXL3 worker workspace plan mismatch"
        );
        let stream = LoadStream {
            library,
            raw: library.cuda_stream_create()?,
        };
        let timing = if std::env::var_os("CUTEAFD_EXL3_WORKER_TIMING").is_some() {
            let device = crate::shared::memory::device::Device {
                library,
                id: library.cuda_get_device()?,
            };
            Some([
                crate::shared::memory::device::Event::timing(device)?,
                crate::shared::memory::device::Event::timing(device)?,
            ])
        } else {
            None
        };
        Ok(Self {
            row_policy,
            input_format,
            reduction_plan,
            stream,
            timing,
            worker_timing: super::super::execution::timing::WorkerTiming::from_env(library, rank)?,
            executions,
            capacity: capacity as usize,
            inputs,
            staging,
            weights_offset,
            host_path,
            route_dump,
            library,
            layer_ids,
            layer: 0,
            executor_id,
            deferred: false,
            pending: super::super::execution::timing::PendingUnits::new(library, 1)?,
            epilogue,
            partial: None,
            reply_fused: (epilogue == Exl3Epilogue::Sum && !cuteafd_core::expert_geometry().fp32_combined_reply()).then(|| super::super::reply::Exl3Reply::load(library)).transpose()?,
            segments_directory: Self::segments_directory_for_input(directory, input_format),
            weights,
            waves: None,
            segments: None,
            staged_plane: None,
            timing_units: Default::default(),
        })
    }

    /// Leave mapped requests queued at return (see `deferred`).
    pub(crate) fn defer(&mut self, units: usize, staging_rows: usize, owner: cuteafd_core::ExecutionOwner) -> Result<()> {
        ensure!(self.pending.is_empty(), "cannot resize an active EXL3 queue");
        ensure!(staging_rows > 0 && staging_rows <= self.capacity, "EXL3 staging exceeds owner rows");
        if let Some(slots) = self.partial.as_ref().map(|p| p.slots()) {
            ensure!(
                slots == units,
                "EXL3 deferred queue depth ({units}) differs from partial epilogue slots ({slots})"
            );
        }
        self.pending = super::super::execution::timing::PendingUnits::for_owner(self.library, units, owner)?;
        self.weights_offset = staging_rows.checked_mul(Self::topk() * 4)
            .context("EXL3 route staging overflow")?;
        self.staging.clear();
        for _ in 0..units {
            self.staging.push(HostAllocation::new(self.library,
                self.weights_offset * 2, crate::shared::memory::tag(crate::shared::memory::MemoryKind::Workspace, "experts/workspace/route_staging"))?);
        }
        self.deferred = true;
        Ok(())
    }

    /// Publish the oldest unit's timing after its own fence completes, even
    /// while later units remain queued on the same stream. Checked Ergo partial
    /// epilogues inspect this slot's readback status here and fail closed before
    /// the service publishes the reply.
    pub(crate) fn complete(&mut self) -> Result<Option<super::super::execution::timing::UnitPace>> {
        let Some((slot, (request_id, layer, rows, executor_id), pace)) = self.pending.pop_with_slot()? else { return Ok(None) };
        if let Some(epilogue) = &mut self.partial {
            epilogue.check_completed_slot(slot, request_id, layer, rows)?;
        }
        let timed = self.timing_units.pop_front().unwrap_or(true);
        if let Some(timing) = self.worker_timing.as_mut().filter(|_| timed) {
            // SAFETY: the unit's completed fence follows both timing records.
            unsafe { timing.publish(request_id, layer, rows, executor_id, "exl3")?; }
        }
        Ok(Some(pace))
    }

    pub(crate) fn unit_ready(&self) -> Result<bool> { self.pending.ready() }

    pub(crate) fn synchronize(&self) -> Result<()> {
        // SAFETY: this owner retains its stream and every queued buffer.
        unsafe {
            if let Some(waves) = &self.waves { self.library.cuda_stream_synchronize(waves.copy_stream())?; }
            self.library.cuda_stream_synchronize(self.stream.raw)?;
        }
        Ok(())
    }

    /// The layout's row-addressed merged-wave program, when its package ships
    /// one. A partial-reply owner runs only its core, then each member's own
    /// epilogue; `prepare_waves` refuses one on an unqualified layout.
    pub(crate) fn segments_directory(directory: &Path) -> Option<std::path::PathBuf> {
        Some(directory.join(format!("m{}-segments", cuteafd_core::spark_executions::SEGMENT_MAX_ROWS)))
            .filter(|path| path.join("v41_exl3.json").is_file())
    }

    pub(crate) fn segments_directory_for_input(directory: &Path, format: Exl3InputFormat)
        -> Option<std::path::PathBuf> {
        // Current row-addressed segment exports consume FP8 K32 wire rows.
        // BF16 units use their own ordinary scalar-row package, never requantize.
        if format == Exl3InputFormat::Bf16 { None } else { Self::segments_directory(directory) }
    }

    /// Device bytes a prefill owner's merged waves add (planner and worker
    /// share it): the row-addressed program's arena at the widest merged
    /// wave, the staged wire slices of every buffered unit, and the address
    /// and route tables. Zero when the package ships no segments program.
    pub(crate) fn wave_bytes(segments: Option<&Path>, extent: cuteafd_core::OwnerExtent) -> Result<usize> {
        let (Some(directory), Some(rows), Some(staged)) = (segments, extent.segment_rows(), extent.staged_rows())
            else { return Ok(0) };
        let geometry = Exl3Execution::segment_geometry(directory)?;
        let arena = geometry.layout(rows).context("EXL3 merged rows exceed the segments program")?.1;
        let tables = super::super::execution::waves::WaveStaging::table_bytes(extent, Self::topk())
            .context("EXL3 wave table overflow")?;
        Ok(usize::try_from(arena + cuteafd_core::spark_executions::Exl3SegmentGeometry::LUT_BYTES)?
            + staged as usize * Self::wire_row_bytes(Exl3InputFormat::Fp8K32) + tables)
    }

    /// Allocate a prefill owner's merged-wave program and staging (after
    /// `defer`); a decode owner, one buffered unit or a package without a
    /// segments program keeps every unit a singleton.
    pub(crate) fn prepare_waves(&mut self, extent: cuteafd_core::OwnerExtent) -> Result<()> {
        let (Some(rows), Some(staged)) = (extent.segment_rows(), extent.staged_rows()) else { return Ok(()) };
        let layout = &self.weights.first().context("EXL3 worker has no layers")?.layout;
        if self.epilogue == Exl3Epilogue::PartialReplies {
            // Partial replies merge only on qualified noncompact FP8 K32 layouts.
            let qualified = layout.unit_map.is_none() && self.input_format == Exl3InputFormat::Fp8K32
                && cuteafd_core::spark_executions::Exl3SegmentGeometry::qualified_partial(
                    cuteafd_core::expert_geometry(), layout.world, layout.intermediate);
            ensure!(self.segments_directory.is_some() == qualified,
                "partial-reply EXL3 TP{} width{} segments program disagrees with admission (expected={qualified}); rebuild the Spark package",
                layout.world, layout.intermediate);
        } else if self.input_format == Exl3InputFormat::Fp8K32 && layout.unit_map.is_some() {
            let qualified = cuteafd_core::spark_executions::Exl3SegmentGeometry::qualified_compact(
                cuteafd_core::expert_geometry(), layout.world, layout.intermediate);
            ensure!(self.segments_directory.is_some() == qualified,
                "compact EXL3 TP{} width{} segments program disagrees with admission (expected={qualified}); rebuild the Spark package",
                layout.world, layout.intermediate);
        }
        let Some(directory) = self.segments_directory.clone() else { return Ok(()) };
        // SAFETY: the trusted package sits beside the worker's ordinary exports on this device.
        let modules = unsafe { Exl3Modules::load(self.library, &directory, Exl3InputFormat::Fp8K32)? };
        // SAFETY: this worker serializes the segments program on its own stream.
        let segments = unsafe { Exl3Execution::with_segment_arena(self.library, self.weights.clone(),
            modules, rows as usize)? };
        // Merged members run the same partial epilogue over the segments core's FC2.
        ensure!(self.epilogue == Exl3Epilogue::Sum
            || self.executions.iter().all(|execution| execution.fc2_dtype() == segments.fc2_dtype()),
            "partial-reply EXL3 segments FC2 dtype differs from the singleton exports");
        self.segments = Some(segments);
        let row = Self::wire_row_bytes(Exl3InputFormat::Fp8K32);
        let plane = DeviceAllocation::new(self.library, staged as usize * row,
            crate::shared::memory::tag(crate::shared::memory::MemoryKind::Workspace, "experts/workspace/staged_units"))?;
        // EXL3 has no recipe floor: any prefill unit may join a wave.
        self.waves = super::super::execution::waves::WaveStaging::new(self.library, extent, plane.buffer, row, 1)?;
        self.staged_plane = Some(plane);
        self.timing_units = std::collections::VecDeque::with_capacity(extent.buffered_units as usize);
        Ok(())
    }

    pub(crate) fn has_staged(&self) -> bool {
        self.waves.as_ref().is_some_and(super::super::execution::waves::WaveStaging::has_staged)
    }

    pub(crate) fn cancel_staged(&mut self, input_address: usize) -> Result<bool> {
        let Some(waves) = &mut self.waves else { return Ok(false) };
        waves.cancel(&mut self.pending, input_address)
    }

    pub(crate) fn flush_staged(&mut self) -> Result<()> {
        let Some(waves) = &mut self.waves else { return Ok(()) };
        let routes = Exl3Routes { staging: &self.staging, weights_offset: self.weights_offset, library: self.library };
        let (executions, segments, partial, reply, reduction, policy, timing, timing_units) = (&mut self.executions,
            &mut self.segments, &mut self.partial, &self.reply_fused, &self.reduction_plan, self.row_policy,
            &self.worker_timing, &mut self.timing_units);
        let stream = self.stream.raw;
        waves.flush(&mut self.pending, &routes, stream, &mut |wave| launch_exl3_wave(executions, segments, partial,
            reply, reduction, policy, stream, timing, timing_units, wave))
    }

    /// Stage a mapped FP8 K32 prefill unit with a BF16 or compressed combined
    /// reply, or on a partial-reply owner a per-expert partial reply (validated
    /// here, before any copy); other replies run alone, counted by bypass reason.
    fn stage(&mut self, request: &BackboneRequest<'_>, input: CuteafdDeviceBuffer, output: CuteafdDeviceBuffer,
        executor_id: u64) -> Result<bool> {
        use super::super::execution::waves::{Arrival, Bypass};
        let compressed_alone = request.output_dtype() != ExpertV2Dtype::Bf16
            && !self.merges_compressed(request.output_dtype());
        let Some(waves) = &mut self.waves else { return Ok(false) };
        let merging = (self.epilogue == Exl3Epilogue::PartialReplies)
            .then_some(self.partial.as_ref()).flatten().filter(|epilogue| epilogue.merges_waves());
        match (request.partial_plan()?, merging, &self.segments) {
            (Some(plan), Some(epilogue), Some(segments)) => epilogue.validate_request_before_launch(
                &plan, request.rows() as usize, request.partial_reference(), segments.fc2_dtype())?,
            (None, None, _) if self.epilogue == Exl3Epilogue::Sum => {}
            _ => { waves.bypass(request.rows(), Bypass::PartialReply); return Ok(false) }
        }
        if compressed_alone {
            waves.bypass(request.rows(), Bypass::CompressedReply);
            return Ok(false)
        }
        if request.input_dtype() != ExpertV2Dtype::Fp8E4m3Ue8m0K32 {
            waves.bypass(request.rows(), Bypass::Ingress);
            return Ok(false)
        }
        let mut routes = Exl3Routes { staging: &self.staging, weights_offset: self.weights_offset, library: self.library };
        let (executions, segments, partial, reply, reduction, policy, timing, timing_units) = (&mut self.executions,
            &mut self.segments, &mut self.partial, &self.reply_fused, &self.reduction_plan, self.row_policy,
            &self.worker_timing, &mut self.timing_units);
        let stream = self.stream.raw;
        waves.stage(Arrival { request, input, output, layer: self.layer, executor_id }, &mut self.pending,
            &mut routes, stream, &mut |wave| launch_exl3_wave(executions, segments, partial, reply, reduction, policy,
                stream, timing, timing_units, wave))
    }

    /// A compressed (FP8/NVFP4) combined reply joins a wave when the singleton
    /// unit's fused producer can write it: merged members run the segments
    /// core, then that producer over their own FC2 rows. FITQ routed int8
    /// prefill writes BF16 sums only, so it keeps its singleton refusal.
    fn merges_compressed(&self, dtype: ExpertV2Dtype) -> bool {
        self.epilogue == Exl3Epilogue::Sum
            && self.reply_fused.as_ref().is_some_and(|reply| reply.produces(dtype))
            && self.segments.as_ref().is_some_and(|segments| !segments.fitq_ws_a8())
            && !self.executions.iter().any(Exl3Execution::fitq_ws_a8)
    }

    /// Whether every request queued on this execution's stream has completed.
    pub(crate) fn stream_idle(&self) -> Result<bool> {
        // SAFETY: the owned stream is live for the worker's lifetime.
        unsafe { self.library.cuda_stream_query(self.stream.raw) }
    }

    pub(crate) fn installed_grouping(&self, loaded: cuteafd_transport::worker_selection::WorkerSelection,
        rank: usize) -> Result<cuteafd_transport::worker_selection::InstalledExpertGrouping> {
        use cuteafd_transport::worker_selection::{ExpertGroupingSelector, InstalledExpertGrouping, InstalledExpertVariant};
        let variants = self.executions.iter().map(|execution| InstalledExpertVariant::from_queries(
            execution.capacity(), |_| Ok(execution.group_rows()))).collect::<Result<Vec<_>>>()?;
        let selector = match self.row_policy {
            Exl3RowPolicy::Nearest => ExpertGroupingSelector::Exl3Nearest,
            Exl3RowPolicy::GlmFlashK64 => ExpertGroupingSelector::Exl3GlmFlashK64,
        };
        let report = InstalledExpertGrouping::new(loaded, rank, self.capacity, selector, variants)?;
        for rows in 1..=self.capacity {
            let execution = self.executions.iter().find(|execution|
                execution.capacity() >= self.row_policy.required_capacity(rows))
                .context("missing installed EXL3 grouping capacity")?;
            ensure!(report.group_rows(rows)? == execution.group_rows(),
                "EXL3 installed grouping differs from actual selector at rows {rows}");
        }
        Ok(report)
    }

    /// The staged ids and weights of a call of `routes` routes.
    fn staged(&mut self, slot: usize, routes: usize) -> (&mut [i32], &mut [f32]) {
        assert!(routes * 4 <= self.weights_offset,
            "EXL3 staged routes exceed capacity");
        let base = self.staging[slot].buffer.ptr.cast::<u8>();
        // SAFETY: the two ranges are disjoint, inside the pinned allocation
        // (ids end at or before `weights_offset`, the weights
        // region holds capacity * top-k floats), 4-byte aligned, and
        // exclusively borrowed through `self`.
        unsafe {
            (
                std::slice::from_raw_parts_mut(base.cast::<i32>(), routes),
                std::slice::from_raw_parts_mut(base.add(self.weights_offset).cast::<f32>(), routes),
            )
        }
    }

    /// Read-only view of the staged ids and weights of a call of `routes` routes.
    fn staged_view(&self, slot: usize, routes: usize) -> (&[i32], &[f32]) {
        assert!(routes * 4 <= self.weights_offset,
            "EXL3 staged routes exceed capacity");
        let base = self.staging[slot].buffer.ptr.cast::<u8>();
        // SAFETY: as in `staged`; shared borrows of `self` exclude writers.
        unsafe {
            (
                std::slice::from_raw_parts(base.cast::<i32>(), routes),
                std::slice::from_raw_parts(base.add(self.weights_offset).cast::<f32>(), routes),
            )
        }
    }

    pub(crate) fn bind_layer(&mut self, layer: usize) -> Result<()> {
        ensure!(
            layer < self.layer_ids.len(),
            "requested EXL3 layer is not resident"
        );
        self.layer = layer;
        Ok(())
    }

    fn validate_output_capacity(bytes: usize, host_bytes: usize, destination_bytes: Option<usize>) -> Result<()> {
        match destination_bytes {
            // Mapped entrypoints reserve the response header before exposing this payload.
            Some(capacity) => ensure!(capacity >= bytes, "EXL3 mapped response payload is too small"),
            None => ensure!(host_bytes >= bytes, "EXL3 host exchange is too small"),
        }
        Ok(())
    }

    /// The two native reply planes and the two admitted compressed epilogues
    /// are the only reply precisions EXL3 can write. Reject anything else
    /// before staging or enqueueing device work.
    fn validate_reply_dtype(dtype: ExpertV2Dtype) -> Result<()> {
        ensure!(matches!(dtype, ExpertV2Dtype::Bf16 | ExpertV2Dtype::F32
            | ExpertV2Dtype::Fp8E4m3Ue8m0K32 | ExpertV2Dtype::Nvfp4E2m1Fp8E4m3),
            "unsupported EXL3 reply dtype {dtype:?}");
        Ok(())
    }

    fn execute(
        &mut self,
        request: &BackboneRequest<'_>,
        executor_id: u64,
        exchange: &mut HostExpertExchange,
        destination: Option<CuteafdDeviceBuffer>,
        hidden_view: Option<CuteafdDeviceBuffer>,
    ) -> Result<()> {
        Self::validate_layer(&self.layer_ids, self.layer, request.layer() as usize)?;
        ensure!(
            executor_id == self.executor_id,
            "EXL3 response executor identity mismatch"
        );
        ensure!(
            request.rows() > 0 && request.rows() as usize <= self.capacity,
            "EXL3 request exceeds capacity"
        );
        request.require_input_dtype(match self.input_format {
            Exl3InputFormat::Bf16 => ExpertV2Dtype::Bf16,
            Exl3InputFormat::Fp8K32 => ExpertV2Dtype::Fp8E4m3Ue8m0K32,
        } as u32)?;
        Self::validate_reply_dtype(request.output_dtype())?;
        if self.deferred {
            if let (Some(input), Some(output)) = (hidden_view, destination) {
                if self.stage(request, input, output, executor_id)? { return Ok(()) }
            }
        }
        // A singleton queues behind any staged predecessor on this stream.
        self.flush_staged()?;
        let bytes = request.plane_bytes()?;
        Self::validate_output_capacity(bytes, exchange.partials.len(), destination.map(|output| output.bytes))?;
        let started = self.timing.as_ref().map(|_| std::time::Instant::now());
        let slot = self.pending.next_slot()?;
        let routes = request.rows() as usize * Self::topk();
        {
            let (ids, weights) = self.staged(slot, routes);
            request.copy_routes_into(ids, weights)?;
        }
        ensure!(
            cfg!(target_endian = "little"),
            "native exchange requires little-endian storage"
        );
        // Every previous response completed this stream before returning. The
        // hidden rows come from the mapped request frame when the transport
        // exposes one (it outlives this request's stream wait below), else as
        // a host upload. On the asynchronous path, an execution whose own
        // decode pass is the rows' only reader reads them in the frame (when
        // aligned for it); otherwise they are first copied on the stream.
        let hidden_bytes = request.hidden().len();
        ensure!(hidden_bytes <= self.inputs[0].buffer.bytes, "EXL3 request hidden rows exceed the input buffer");
        let required = self.row_policy.required_capacity(request.rows() as usize);
        let selected = self.reduction_plan.execution_index(request.rows() as usize, required,
            self.executions.iter().map(|e| e.capacity()))?;
        let partial = request.partial_plan()?;
        let partial_reference = request.partial_reference();
        // Refused before any copy, arrive, or launch is staged on the stream.
        if self.executions[selected].fitq_ws_a8() {
            fitq_ws_a8_reply(request.output_dtype(), partial.is_some())?;
        }
        if let Some(plan) = &partial {
            ensure!(destination.is_some(), "partial-reply requests are served into a mapped reply slot only");
            let epilogue = self.partial.as_ref()
                .context("partial-reply request reached a worker without the epilogue")?;
            epilogue.validate_request_before_launch(
                plan,
                request.rows() as usize,
                partial_reference,
                self.executions[selected].fc2_dtype(),
            )?;
        } else if self.partial.as_ref().is_some_and(|epilogue| epilogue.requires_partial_requests()) {
            anyhow::bail!("Ergo checked rotated partial worker serves partial-reply requests only");
        }
        let decodes = self.executions[selected].decodes_wire_rows();
        let device = self.inputs[0].buffer.device_id;
        let mut hidden = self.inputs[0].buffer;
        // SAFETY: the owner stream outlives every queued unit (#762 pace).
        unsafe { self.pending.arrive(self.stream.raw)?; }
        match hidden_view.filter(|view| view.bytes >= hidden_bytes) {
            Some(view) if self.host_path == HostPath::Async && decodes && view.ptr as usize % 16 == 0
                && view.device_id == device => hidden = CuteafdDeviceBuffer { bytes: hidden_bytes, ..view },
            // SAFETY: the view is device-visible request storage of at least
            // `hidden_bytes`, retained by the transport until this request's
            // response is emitted, which follows the stream wait below.
            Some(view) => unsafe {
                self.library.copy_d2d_async(self.inputs[0].buffer,
                    CuteafdDeviceBuffer { bytes: hidden_bytes, ..view }, hidden_bytes, self.stream.raw)?
            },
            None => self.library.copy_h2d(self.inputs[0].buffer, request.hidden())?,
        }
        let id_bytes = routes * 4;
        let staged = self.staging[slot].buffer;
        let id_source = CuteafdHostBuffer { bytes: id_bytes, ..staged };
        let weight_source = CuteafdHostBuffer {
            // SAFETY: the weights region starts inside the pinned allocation.
            ptr: unsafe { staged.ptr.cast::<u8>().add(self.weights_offset) }.cast(),
            bytes: routes * 4,
            ..staged
        };
        // Packed pinned planes avoid a strided mapped-host copy per route.
        match if self.deferred { HostPath::Async } else { self.host_path } {
            // SAFETY: both sources are pinned staging written above and left
            // untouched until this call's stream completes (below); both
            // destinations are this worker's input allocations.
            HostPath::Async => unsafe {
                self.library.copy_host_buffers_h2d_batch_async(
                    &[self.inputs[1].buffer, self.inputs[2].buffer],
                    &[id_source, weight_source],
                    &[id_bytes, routes * 4],
                    self.stream.raw,
                )?
            },
            HostPath::Blocking => unsafe {
                self.library.copy_h2d(self.inputs[1].buffer,
                    std::slice::from_raw_parts(id_source.ptr.cast::<u8>(), id_bytes))?;
                self.library.copy_h2d(self.inputs[2].buffer,
                    std::slice::from_raw_parts(weight_source.ptr.cast::<u8>(), routes * 4))?;
            },
        }
        let uploaded_us = started.map(|t| t.elapsed().as_micros() as u64).unwrap_or(0);
        if let Some([start, _]) = &self.timing {
            unsafe { self.library.cuda_event_record(start.raw, self.stream.raw)?; }
        }
        let inputs = [hidden, self.inputs[1].buffer, self.inputs[2].buffer];
        // Modules and storage are resolved before accepting requests. This
        // bounded selection performs no allocation, loading or compilation.
        let execution = &mut self.executions[selected];
        // SAFETY: worker events and stream stay live through the existing completion below.
        if let Some(timing) = &self.worker_timing {
            unsafe { timing.record(0, self.stream.raw)?; }
        }
        let compressed = partial.is_none() && matches!(request.output_dtype(),
            ExpertV2Dtype::Fp8E4m3Ue8m0K32 | ExpertV2Dtype::Nvfp4E2m1Fp8E4m3);
        ensure!(request.output_dtype() != ExpertV2Dtype::F32 || destination.is_some(),
            "native FP32 reply requires a mapped output");
        ensure!(!compressed || destination.is_some(), "compressed replies require a mapped response slot");
        let output = unsafe {
            match (destination, partial.as_ref()) {
                (Some(output), None) if compressed => {
                    let sources = execution.launch_layer_core(self.layer, inputs, request.rows() as usize, self.stream.raw)?;
                    self.reply_fused.as_ref().context("combined reply reached a partial-only worker")?.launch(
                        request.output_dtype(), sources, inputs[1], inputs[2], output, request.rows() as usize, self.stream.raw)?;
                    output
                }
                // Partial replies: the core, then the per-region epilogue into the reply slot.
                (Some(output), Some(plan)) => {
                    let epilogue = self.partial.as_mut()
                        .context("partial-reply request reached a worker without the epilogue")?;
                    let sources = execution.launch_layer_core(self.layer, inputs, request.rows() as usize, self.stream.raw)?;
                    let geometry = cuteafd_core::expert_geometry();
                    epilogue.launch_slot(
                        slot,
                        plan,
                        request.rows() as usize,
                        geometry.topk as usize,
                        geometry.hidden as usize,
                        partial_reference,
                        sources,
                        inputs[1],
                        output,
                        self.stream.raw,
                    )?;
                    output
                }
                (None, Some(_)) => anyhow::bail!("partial-reply requests are served into a mapped reply slot only"),
                (Some(output), None) => execution.launch_layer_into(
                    self.layer,
                    inputs,
                    request.rows() as usize,
                    self.stream.raw,
                    output,
                )?,
                (None, None) => execution.launch_layer(
                    self.layer,
                    inputs,
                    request.rows() as usize,
                    self.stream.raw,
                )?,
            }
        };
        let enqueued_us = started.map(|t| t.elapsed().as_micros() as u64).unwrap_or(0);
        if let Some([_, end]) = &self.timing {
            unsafe { self.library.cuda_event_record(end.raw, self.stream.raw)?; }
        }
        // SAFETY: expert work precedes this event on the owned stream.
        if let Some(timing) = &self.worker_timing {
            unsafe { timing.record(1, self.stream.raw)?; }
        }
        // Retain this mapped request/reply until its unit fence completes;
        // later units may remain queued when its timing publishes at `complete`.
        if self.deferred && destination.is_some() {
            // SAFETY: all input copies, math and output writes precede this unit fence.
            unsafe { self.pending.record((request.request_id(), request.layer(), request.rows(), executor_id), self.stream.raw)?; }
            if self.waves.is_some() { self.timing_units.push_back(true); }
            return Ok(());
        }
        match self.host_path {
            // Poll instead of sleeping in the driver: a blocking synchronize
            // returned about 8 us after the GPU finished (nsys of a GB10
            // worker in service), and the worker thread has nothing else to do
            // until the response is out.
            HostPath::Async => while !unsafe { self.library.cuda_stream_query(self.stream.raw)? } {
                std::hint::spin_loop();
            },
            HostPath::Blocking => unsafe { self.library.cuda_stream_synchronize(self.stream.raw)? },
        }
        if partial.is_some() {
            if let Some(epilogue) = &mut self.partial {
                epilogue.check_completed_slot(slot, request.request_id(), request.layer(), request.rows())?;
            }
        }
        if let Some(timing) = &mut self.worker_timing {
            // SAFETY: the existing worker completion finished both event records.
            unsafe { timing.publish(request.request_id(), request.layer(), request.rows(), executor_id, "exl3")?; }
        }
        let completed_us = started.map(|t| t.elapsed().as_micros() as u64).unwrap_or(0);
        if destination.is_none() {
            self.stream.copy_d2h(&mut exchange.partials[..bytes], output)?;
        }
        if let (Some(started), Some([start, end])) = (started, &self.timing) {
            // This interval overlaps host enqueue/wait and includes all stream work,
            // including routing and output reduction, not just the expert kernel.
            let gpu_us = unsafe { self.library.cuda_event_elapsed_ms(start.raw, end.raw)? } * 1000.;
            let mut seen = vec![false; cuteafd_core::expert_geometry().experts as usize];
            let (ids, _) = self.staged_view(slot, routes);
            for &id in ids {
                if let Some(value) = seen.get_mut(id as usize) { *value = true; }
            }
            tracing::info!(target: "cuteafd::worker_timing", executor_id, layer=request.layer(), rows=request.rows(),
                distinct_experts=seen.iter().filter(|&&v| v).count(), mapped=destination.is_some(),
                upload_us=uploaded_us, enqueue_us=enqueued_us-uploaded_us,
                wait_us=completed_us-enqueued_us, gpu_us, total_us=started.elapsed().as_micros() as u64,
                "EXL3 worker execution");
        }
        if self.route_dump.is_some() {
            let (layer, rows, topk) = (request.layer(), request.rows(), Self::topk() as u32);
            let mut dump = self.route_dump.take();
            let (ids, weights) = self.staged_view(slot, routes);
            if let Some(writer) = &mut dump {
                if let Err(error) = writer.record(layer, rows, topk, ids, weights) {
                    // A debug capture never fails a request: stop capturing.
                    tracing::warn!(%error, "EXL3 route dump stopped");
                    dump = None;
                }
            }
            self.route_dump = dump;
        }
        Ok(())
    }

    /// # Safety
    /// The transport exclusively owns a GPU-accessible send slot on this device
    /// and retains it through the response send completion.
    pub(crate) unsafe fn execute_mapped_request(
        &mut self,
        request: &BackboneRequest<'_>,
        executor_id: u64,
        exchange: &mut HostExpertExchange,
        slot: CuteafdDeviceBuffer,
        hidden: Option<CuteafdDeviceBuffer>,
    ) -> Result<Option<ExpertProtocolV2DeviceResponseRef<'static>>> {
        let prefix = EXPERT_PROTOCOL_V2_RESPONSE_HEADER_LEN;
        let bytes = request.plane_bytes()?;
        if !mapped_reply_fits(request.output_dtype(), request.permits_device_response(), Some(slot.bytes), bytes)? {
            return Ok(None);
        }
        ensure!(!slot.ptr.is_null(), "null EXL3 response slot");
        let output = CuteafdDeviceBuffer {
            ptr: slot.ptr.cast::<u8>().add(prefix).cast(),
            bytes,
            ..slot
        };
        let response = request.response_device(executor_id, output)?;
        self.execute(request, executor_id, exchange, Some(output), hidden)?;
        Ok(Some(response))
    }

    /// # Safety
    /// Transport retains all mapped frames until this unit's completion and send.
    pub(crate) unsafe fn execute_mapped_payload(&mut self, request: &BackboneRequest<'_>, executor_id: u64,
        exchange: &mut HostExpertExchange, mapped: cuteafd_transport::ProtocolV2RequestDevicePayload)
        -> Result<Option<ExpertProtocolV2DeviceResponseRef<'static>>> {
        let Some(slot) = mapped.response_slot else {
            mapped_reply_fits(request.output_dtype(), request.permits_device_response(), None, request.plane_bytes()?)?;
            return Ok(None);
        };
        // SAFETY: transport retains the mapped request and reply through completion.
        unsafe { self.execute_mapped_request(request, executor_id, exchange, slot, Some(mapped.hidden_payload)) }
    }

    pub(crate) fn execute_host_chunks<F>(
        &mut self,
        request: &BackboneRequest<'_>,
        executor_id: u64,
        exchange: &mut HostExpertExchange,
        row_indices: &mut [u32],
        max_frame_bytes: usize,
        mut sink: F,
    ) -> Result<()>
    where
        F: FnMut(ExpertProtocolV2ResponseRef<'_>) -> Result<()>,
    {
        ensure!(request.output_dtype() != ExpertV2Dtype::F32, "native FP32 replies require a mapped whole-plane response");
        ensure!(request.partial_plan()?.is_none(), "EXL3 per-expert partial replies require a mapped whole-plane response; host/debug-checksum fallback is unsupported");
        let chunk_rows = request.response_chunk_rows(max_frame_bytes)?;
        ensure!(
            row_indices.len() >= chunk_rows as usize,
            "response row-index scratch is too short"
        );
        self.execute(request, executor_id, exchange, None, None)?;
        let stride = cuteafd_core::expert_geometry().row_bytes() as usize;
        for start in (0..request.rows()).step_by(chunk_rows as usize) {
            let end = start.saturating_add(chunk_rows).min(request.rows());
            sink(request.response_chunk(
                executor_id,
                start,
                &exchange.partials[start as usize * stride..end as usize * stride],
                row_indices,
                max_frame_bytes,
            )?)?;
        }
        Ok(())
    }
}

/// The Spark FITQ WS A8 fused direct-reduce binds the reply buffer itself and writes BF16
/// token sums: it leaves no rotated FC2 rows for a per-expert partial or a fused compressed
/// reply, and has no FP32 conversion for a mapped FP32 reply. Checked before any device work.
fn fitq_ws_a8_reply(output: ExpertV2Dtype, partial: bool) -> Result<()> {
    ensure!(output == ExpertV2Dtype::Bf16 && !partial,
        "FITQ routed int8 prefill replies BF16 sums only (requested {output:?}{}); set FITQ_PREFILL=exact \
         for partial, compressed or FP32 Spark replies", if partial { ", partial" } else { "" });
    Ok(())
}

#[cfg(test)]
mod tests;
