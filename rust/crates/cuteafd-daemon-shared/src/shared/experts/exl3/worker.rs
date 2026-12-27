//! Spark request adapter: preserve the compact BF16 wire response and write
//! directly into registered send storage when the transport permits it.
use super::{
    execution::{plane_rows, Exl3Epilogue, Exl3Execution, Exl3Exports, Exl3InputFormat, Exl3Modules, Exl3ReductionPlan, Exl3RowPolicy, Exl3Workspace, Exl3WorkspaceAlign},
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
use cuteafd_loader_placement::plan::{fitq_decode::RoutedPrograms, fitq_prefill::Policy};
use std::{io::Write, ops::Range, path::Path, rc::Rc};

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
        // A stopped worker container is killed without dropping this writer.
        self.writer.flush()?;
        Ok(())
    }

    /// Records `request`'s routes before the worker merges, defers or runs it, so
    /// every path a unit can take is captured, in request order. A debug capture
    /// never fails a request: an error ends the capture.
    fn capture(dump: &mut Option<Self>, request: &BackboneRequest<'_>, topk: usize) {
        let Some(writer) = dump.as_mut().filter(|writer| writer.remaining > 0) else { return };
        let routes = request.rows() as usize * topk;
        let (mut ids, mut weights) = (vec![0i32; routes], vec![0f32; routes]);
        if let Err(error) = request.copy_routes_into(&mut ids, &mut weights)
            .and_then(|()| writer.record(request.layer(), request.rows(), topk as u32, &ids, &weights)) {
            tracing::warn!(%error, "EXL3 route dump stopped");
            *dump = None;
        }
    }
}

impl Drop for RouteDump {
    fn drop(&mut self) {
        if let Err(error) = self.writer.flush() {
            tracing::warn!(%error, "flushing the EXL3 route dump");
        }
    }
}

pub struct Exl3Worker<'a> {
    // Drain compute and copy streams before dropping kernels, weights, arena, or input allocations.
    stream: LoadStream<'a>,
    /// Merged-wave staging and its row-addressed program (prefill owner only).
    /// Drops before `inputs`, `arena`, `segment_slab`, and `staged_plane` so
    /// `copy_stream` finishes before any plane backing it is freed.
    waves: Option<super::super::execution::waves::WaveStaging<'a>>,
    singleton_input_done: Option<crate::shared::memory::device::Event<'a>>,
    // Opt-in diagnostics: allocate events once; the default path never records them.
    timing: Option<[crate::shared::memory::device::Event<'a>; 2]>,
    worker_timing: Option<super::super::execution::timing::WorkerTiming<'a>>,
    executions: Vec<Exl3Execution<'a>>,
    segments: Option<Exl3Execution<'a>>,
    selection: Exl3Selection,
    input_format: Exl3InputFormat,
    capacity: usize,
    inputs: [DeviceAllocation<'a>; 3],
    /// Shared singleton scratch (or shared singleton+segment slab when merged waves are prepared).
    arena: Rc<Exl3Workspace<'a>>,
    /// Pre-allocated shared slab handed to `Exl3Execution::with_shared_segment_arena` in `prepare_waves`.
    segment_slab: Option<(Rc<DeviceAllocation<'a>>, u32)>,
    /// Total planned device workspace bytes across startup and `prepare_waves`.
    planned_budget: usize,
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
    /// The first of the model's experts that this worker's group holds (`Self::for_rank`).
    first_expert: i32,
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
    /// Staged wire rows of every buffered unit (owner of `waves`' plane when
    /// constructed without shared extent planning).
    staged_plane: Option<DeviceAllocation<'a>>,
    /// Per queued unit while waves are prepared: whether it publishes a
    /// worker timing span (a merged wave records one span for all members).
    timing_units: std::collections::VecDeque<bool>,
}

/// How a call selects its execution and that execution's layer binding.
enum Exl3Selection {
    /// One homogeneous package's capacity ladder, frozen to the m1 reduction. `prefill`: the owner runs prefill units.
    Ladder { row_policy: Exl3RowPolicy, reduction_plan: Exl3ReductionPlan, programs: RoutedPrograms, prefill: bool,
        exact_prefill: bool },
    /// One or more FITQ 2.0 activation packages sharing one arena and capacity ladder (e.g. Ling-3.3-flash
    /// `Unclamped` + `Clamp10`): `executions` are stored package-major (`capacities_per_package` per active package),
    /// and `bindings[resident]` selects `(package_index, local_layer_index)`.
    Packages {
        row_policy: Exl3RowPolicy,
        reduction_plans: Vec<Exl3ReductionPlan>,
        capacities_per_package: usize,
        bindings: Vec<(usize, usize)>,
        programs: RoutedPrograms,
        prefill: bool,
        exact_prefill: bool,
    },
    /// Ling class banks: the layer's bank at the smallest installed program that covers the rows.
    Banks(Exl3Banks),
}

impl Exl3Selection {
    /// The rows of each launch of a request ([`RoutedPrograms::launches`]).
    fn launches(&self, rows: usize) -> impl Iterator<Item = Range<usize>> + Clone {
        let (programs, prefill) = match self {
            Self::Ladder { programs, prefill, .. } | Self::Packages { programs, prefill, .. } => (*programs, *prefill),
            Self::Banks(_) => (Policy::Exact.into(), false),
        };
        programs.launches(prefill, rows)
    }

    /// `(execution, layer binding inside it)` for `rows` rows of resident layer `resident`.
    fn select(&self, resident: usize, rows: usize, capacities: impl Iterator<Item = usize>) -> Result<(usize, usize)> {
        match self {
            Self::Ladder { row_policy, reduction_plan, exact_prefill, .. } => {
                if *exact_prefill {
                    ensure!(rows > 0, "EXL3 exact prefill requires at least one row");
                    // On the prefill owner even a one-row prompt must use a 16-bit prefill program.
                    let index = capacities.enumerate().find(|&(_, cap)| cap > super::execution::Exl3Prefill::DECODE_ROWS as usize
                        && cap >= rows).context("missing exact prefill capacity")?.0;
                    return Ok((index, resident));
                }
                let required = row_policy.required_capacity(rows);
                Ok((reduction_plan.execution_index(rows, required, capacities)?, resident))
            }
            Self::Packages {
                row_policy,
                reduction_plans,
                capacities_per_package,
                bindings,
                exact_prefill,
                ..
            } => {
                let &(pkg, local) = bindings.get(resident).context("requested EXL3 layer is not resident")?;
                let offset = pkg * *capacities_per_package;
                let pkg_caps = capacities.skip(offset).take(*capacities_per_package);
                let index = if *exact_prefill {
                    ensure!(rows > 0, "EXL3 exact prefill requires at least one row");
                    pkg_caps
                        .enumerate()
                        .find(|&(_, cap)| cap > super::execution::Exl3Prefill::DECODE_ROWS as usize && cap >= rows)
                        .context("missing exact prefill capacity")?
                        .0
                } else {
                    let required = row_policy.required_capacity(rows);
                    reduction_plans[pkg].execution_index(rows, required, pkg_caps)?
                };
                Ok((offset + index, local))
            }
            Self::Banks(banks) => banks.select(resident, rows),
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum Exl3BankError {
    #[error("Ling EXL3 class banks run at most m{capacity} in this owner; {rows} rows are refused before enqueue")]
    Rows { rows: usize, capacity: usize },
    #[error("Ling EXL3 bank groups must bind every resident layer exactly once: {0}")]
    Bindings(String),
    #[error("Ling EXL3 class banks reply BF16 token sums only (requested {0:?})")]
    Reply(ExpertV2Dtype),
    #[error("Ling EXL3 resident layer {layer} does not match its checked explicit slice: {detail}")]
    Slice { layer: usize, detail: String },
}

/// The decode program every Ling class bank must provide.
const BANK_CAPACITY: usize = cuteafd_core::expert_geometry::LingFixed64::EXL3_CAPACITY;

/// Each rank-local bank owns immutable handles for each authenticated capacity.
pub(crate) type BankModules<'a> = Vec<std::collections::BTreeMap<u32, Rc<Exl3Modules<'a>>>>;

/// One Ling rank's opened class banks, the manifests sizing their shared arena,
/// and the whole worker's device workspace bytes.
pub struct BankPlan<'s> {
    exports: Vec<&'s cuteafd_loader_ling3::families::ling3::kit::LingBank>,
    shared: Vec<serde_json::Value>,
    pub budget: usize,
}

/// Ling class banks: the resident layer selects its bank and local binding, the
/// live rows the bank's smallest covering program. Every program of a bank writes
/// the same reply bytes, so the row count never changes a result (#755).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Exl3Banks {
    /// Installed programs of every bank, ascending; executions are capacity-major.
    capacities: Vec<usize>,
    banks: usize,
    /// Per resident layer (absolute order): `(bank, local index in its bank)`.
    bindings: Vec<(usize, usize)>,
}

impl Exl3Banks {
    /// `groups[bank]` lists the bank's resident layer indices, ascending.
    pub fn new(capacities: Vec<usize>, resident: usize, groups: &[Vec<usize>]) -> Result<Self> {
        let mut bindings = vec![None; resident];
        for (bank, members) in groups.iter().enumerate() {
            if members.is_empty() || !members.windows(2).all(|pair| pair[0] < pair[1]) {
                anyhow::bail!(Exl3BankError::Bindings(format!("bank {bank} members {members:?}")));
            }
            for (local, &index) in members.iter().enumerate() {
                match bindings.get_mut(index) {
                    Some(slot @ None) => *slot = Some((bank, local)),
                    _ => anyhow::bail!(Exl3BankError::Bindings(format!("resident layer {index} of bank {bank}"))),
                }
            }
        }
        let bindings = bindings.into_iter().enumerate().map(|(index, binding)| binding.ok_or_else(||
            Exl3BankError::Bindings(format!("resident layer {index} has no bank")).into())).collect::<Result<Vec<_>>>()?;
        ensure!(resident > 0 && capacities.first().is_some_and(|&rows| rows > 0)
            && capacities.windows(2).all(|pair| pair[0] < pair[1]),
            Exl3BankError::Bindings(format!("{resident} layers on programs {capacities:?}")));
        Ok(Self { capacities, banks: groups.len(), bindings })
    }

    fn select(&self, resident: usize, rows: usize) -> Result<(usize, usize)> {
        let program = self.capacities.iter().position(|&capacity| (1..=capacity).contains(&rows))
            .ok_or(Exl3BankError::Rows { rows, capacity: *self.capacities.last().expect("checked programs") })?;
        let &(bank, local) = self.bindings.get(resident).context("requested EXL3 layer is not resident")?;
        Ok((program * self.banks + bank, local))
    }

    /// The handshake report: `rows` live rows admitted on the installed programs, and the route
    /// group (`groups`, one per execution) the banks of each program must share.
    pub fn installed_grouping(&self, loaded: cuteafd_transport::worker_selection::WorkerSelection, rank: usize,
        rows: usize, groups: &[usize]) -> Result<cuteafd_transport::worker_selection::InstalledExpertGrouping> {
        use cuteafd_transport::worker_selection::{ExpertGroupingSelector, InstalledExpertGrouping, InstalledExpertVariant};
        ensure!(groups.len() == self.capacities.len() * self.banks, "Ling EXL3 worker reports {} groups for {} \
            programs of {} banks", groups.len(), self.capacities.len(), self.banks);
        let variants = self.capacities.iter().zip(groups.chunks(self.banks)).map(|(&capacity, groups)| {
            ensure!(groups.iter().all(|&group| group == groups[0]), "Ling EXL3 class banks group routes differently");
            InstalledExpertVariant::from_queries(capacity, |_| Ok(groups[0]))
        }).collect::<Result<Vec<_>>>()?;
        let capacities = self.capacities.iter().map(|&rows| Ok(u32::try_from(rows)?)).collect::<Result<_>>()?;
        InstalledExpertGrouping::new(loaded, rank, rows, ExpertGroupingSelector::Exl3Banks { capacities }, variants)
    }
}

/// EXL3's pinned per-unit route staging as wave-staging route planes.
struct Exl3Routes<'s, 'a> { staging: &'s [HostAllocation<'a>], weights_offset: usize, first_expert: i32,
    library: &'a NativeLibrary }
/// `request`'s routes for the programs of a group whose experts start at `first_expert`: they count the group's own experts
/// from 0 and skip every number outside their range, so the routes of the other groups' experts add nothing here.
fn copy_group_routes(request: &BackboneRequest<'_>, first_expert: i32, ids: &mut [i32], weights: &mut [f32]) -> Result<()> {
    request.copy_routes_into(ids, weights)?;
    if first_expert != 0 { ids.iter_mut().for_each(|id| *id -= first_expert); }
    Ok(())
}
impl<'a> super::super::execution::waves::UnitRoutes<'a> for Exl3Routes<'_, 'a> {
    fn pack(&mut self, slot: usize, request: &BackboneRequest<'_>) -> Result<()> {
        let routes = request.rows() as usize * cuteafd_core::expert_geometry().topk as usize;
        ensure!(routes * 4 <= self.weights_offset, "EXL3 staged routes exceed capacity");
        let base = self.staging.get(slot).context("EXL3 route staging slot")?.buffer.ptr.cast::<u8>();
        // SAFETY: two disjoint typed planes inside the exclusively owned pinned slot.
        unsafe {
            copy_group_routes(request, self.first_expert, std::slice::from_raw_parts_mut(base.cast::<i32>(), routes),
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
    selection: &Exl3Selection, stream: *mut std::ffi::c_void,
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
                let program = segments.as_mut().context("EXL3 merged wave without its row-addressed program")?;
                if program.decoded_plane().is_some() {
                    for member in wave.members {
                        program.decode_member(member.input, member.plane_row, member.identity.2 as usize, stream)?;
                    }
                }
                program.launch_layer_segments_core(wave.layer, inputs, wave.rows, stream)?
            } else {
                let (index, layer) = selection.select(wave.layer, wave.rows, executions.iter().map(|e| e.capacity()))?;
                executions[index].launch_layer_core(layer, inputs, wave.rows, stream)?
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
        } else if matches!(wave.output_dtype, ExpertV2Dtype::Fp8E4m3Ue8m0K32 | ExpertV2Dtype::Nvfp4E2m1Fp8E4m3) {
            let reply = reply.as_ref().filter(|reply| reply.produces(wave.output_dtype))
                .context("compressed EXL3 wave without its reply producer")?;
            let inputs = [wave.input, wave.ids, wave.weights];
            let sources = if wave.segmented {
                let program = segments.as_mut().context("EXL3 merged wave without its row-addressed program")?;
                if program.decoded_plane().is_some() {
                    for member in wave.members {
                        program.decode_member(member.input, member.plane_row, member.identity.2 as usize, stream)?;
                    }
                }
                program.launch_layer_segments_core(wave.layer, inputs, wave.rows, stream)?
            } else {
                let (index, layer) = selection.select(wave.layer, wave.rows, executions.iter().map(|e| e.capacity()))?;
                executions[index].launch_layer_core(layer, inputs, wave.rows, stream)?
            };
            let geometry = cuteafd_core::expert_geometry();
            let (topk, hidden) = (geometry.topk as usize, geometry.hidden as usize);
            for (member, first, rows) in wave.member_rows() {
                reply.launch(member.output_dtype, sources.rows(first, rows, topk, hidden)?,
                    Wave::member_routes(wave.ids, first, rows, topk)?, Wave::member_routes(wave.weights, first, rows, topk)?,
                    member.output, rows, stream)?;
            }
        } else if wave.segmented {
            let program = segments.as_mut().context("EXL3 merged wave without its row-addressed program")?;
            if program.decoded_plane().is_some() {
                // FITQ (#659): each member's FP8 K32 rows decode to the BF16 rows its
                // singleton launch reads, at the plane rows its addresses name.
                for member in wave.members {
                    program.decode_member(member.input, member.plane_row, member.identity.2 as usize, stream)?;
                }
            }
            program.launch_layer_segments(wave.layer, [wave.input, wave.ids, wave.weights], wave.output, wave.rows, stream)?;
        } else {
            let (index, layer) = selection.select(wave.layer, wave.rows, executions.iter().map(|e| e.capacity()))?;
            executions[index].launch_layer_into(layer, [wave.input, wave.ids, wave.weights], wave.rows,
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
    /// Retained device views, including aliases. Their lengths are not additive.
    pub(in crate::shared::experts) fn census_views(&self) -> Vec<(String, CuteafdDeviceBuffer)> {
        let mut views = vec![
            ("input.hidden".into(), self.inputs[0].buffer),
            ("input.route_ids".into(), self.inputs[1].buffer),
            ("input.route_weights".into(), self.inputs[2].buffer),
        ];
        views.extend(self.arena.views().map(|(name, view)| (format!("workspace.{name}"), view)));
        for (index, execution) in self.executions.iter().enumerate() {
            execution.append_census_views(&format!("program.{index}"), &mut views);
        }
        if let Some(segments) = &self.segments {
            segments.append_census_views("segments", &mut views);
        }
        if let Some(plane) = &self.staged_plane {
            views.push(("workspace.staged_units".into(), plane.buffer));
        }
        if let Some(partial) = &self.partial {
            partial.append_census_views(&mut views);
        }
        if let Some(waves) = &self.waves {
            views.push(("wave.hidden".into(), waves.plane()));
            let names = ["input_addresses", "route_ids", "route_weights", "output_addresses"];
            views.extend(names.into_iter().zip(waves.device_tables())
                .map(|(name, view)| (format!("wave.{name}"), view)));
        }
        views
    }

    /// Serve flagged partial-reply requests with `epilogue` (resolved at startup).
    pub fn install_partial_epilogue(&mut self, epilogue: super::partial::PartialEpilogue<'a>) -> Result<()> {
        ensure!(
            epilogue.slots() == self.pending.slots(),
            "partial epilogue slot count ({}) differs from worker queue ({})",
            epilogue.slots(),
            self.pending.slots()
        );
        epilogue.validate_layers(&self.layer_ids)?;
        self.partial = Some(epilogue);
        Ok(())
    }

    /// Validate every capacity before allocating or reading resident weights,
    /// including that each export carries the requested decode schedule.
    pub fn validate_exports(directory: &Path, capacity: u32, rank: usize, exports: Exl3Exports)
        -> Result<()> {
        ensure!(rank < 8, "EXL3 worker rank must be 0..7");
        exports.validate(Exl3RowPolicy::active())?;
        for c in exports.capacities(capacity)? {
            exports.check_export(directory, c)?;
            Exl3Execution::validate_artifact(&exports.directory(directory, c))?;
        }
        Ok(())
    }

    pub fn validate_planned_residency(directory: &Path, capacity: u32,
        exports: Exl3Exports, layout: &cuteafd_loader_placement::V41Exl3Residency,
        geometry: cuteafd_core::ExpertGeometry) -> Result<()> {
        for c in exports.capacities(capacity)? {
            Exl3Execution::validate_planned_residency(&exports.directory(directory, c), layout, geometry)?;
        }
        Ok(())
    }

    /// All endpoints of an EXL3 owner use one input representation. A
    /// BF16 endpoint loads BF16-input exports directly, not FP8 wire decoders.
    pub fn input_format(model: Option<&cuteafd_transport::worker_selection::ModelAdmission>)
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

    fn wire_row_bytes_for(geometry: cuteafd_core::ExpertGeometry, format: Exl3InputFormat) -> usize {
        let hidden = geometry.hidden as usize;
        match format {
            Exl3InputFormat::Bf16 => hidden * 2,
            Exl3InputFormat::Fp8K32 => hidden + hidden / 32,
        }
    }

    fn wire_row_bytes(format: Exl3InputFormat) -> usize {
        Self::wire_row_bytes_for(cuteafd_core::expert_geometry(), format)
    }

    fn topk() -> usize {
        cuteafd_core::expert_geometry().topk as usize
    }

    /// Device workspace bytes for one or more FITQ 2.0 activation packages bound on one lane
    /// (`packages` must be non-empty active packages): shared scratch once (widest package) +
    /// private allocations of every bound package + one set of input/route buffers.
    pub fn plan_for_packages_with_geometry(
        packages: &[&cuteafd_core::ExpertPackage],
        geometry: cuteafd_core::ExpertGeometry,
        capacity: u32,
        exports: Exl3Exports,
        epilogue: Exl3Epilogue,
        format: Exl3InputFormat,
    ) -> Result<usize> {
        ensure!(!packages.is_empty(), "EXL3 worker requires at least one active expert package");
        let capacities = exports.capacities(capacity)?;
        let mut paths = Vec::with_capacity(packages.len());
        for entry in packages {
            ensure!(
                Self::segments_directory_for_input(&entry.package, epilogue, format, exports.prefill).is_none(),
                "FITQ 2.0 package {} contains unsupported row-addressed segments",
                entry.package.display()
            );
            let directories: Vec<_> = capacities.iter().map(|&c| exports.directory(&entry.package, c)).collect();
            Exl3ReductionPlan::new(&directories)?;
            paths.push(directories);
        }
        Exl3Workspace::plan_packages(&paths, format, epilogue, Exl3WorkspaceAlign::Standard)?
            .checked_add(
                capacity as usize * (Self::wire_row_bytes_for(geometry, format) + geometry.topk as usize * 8),
            )
            .context("EXL3 multi-package worker workspace budget overflow")
    }

    pub fn plan(directory: &Path, capacity: u32, exports: Exl3Exports,
        epilogue: Exl3Epilogue) -> Result<usize> {
        Self::plan_for_input(directory, capacity, exports, epilogue, Exl3InputFormat::Fp8K32)
    }

    pub fn plan_for_input(directory: &Path, capacity: u32, exports: Exl3Exports,
        epilogue: Exl3Epilogue, format: Exl3InputFormat) -> Result<usize> {
        let directories: Vec<_> = exports.capacities(capacity)?.into_iter()
            .map(|c| exports.directory(directory, c)).collect();
        Exl3ReductionPlan::new(&directories)?;
        Exl3Workspace::plan(&directories, format, epilogue)?
            .checked_add(capacity as usize * (Self::wire_row_bytes(format) + Self::topk() * 8))
            .context("EXL3 worker workspace budget overflow")
    }

    /// Total device workspace bytes of one owner at `extent`, sharing one slab
    /// between singleton scratch (including `shared.wire`) and the merged-wave
    /// segment arena and aliasing `inputs[0]` onto the staged input plane when
    /// merged waves are active.
    pub fn plan_for_extent(directory: &Path, capacity: u32, exports: Exl3Exports,
        epilogue: Exl3Epilogue, format: Exl3InputFormat, extent: Option<cuteafd_core::OwnerExtent>) -> Result<usize> {
        let segments = extent
            .and_then(|ext| Some((ext, ext.segment_rows()?, ext.staged_rows()?)))
            .and_then(|(ext, seg_rows, staged)| {
                Self::segments_directory_for_input(directory, epilogue, format, exports.prefill)
                    .map(|dir| (dir, ext, seg_rows, staged))
            });
        let Some((seg_dir, ext, seg_rows, staged)) = segments else {
            return Self::plan_for_input(directory, capacity, exports, epilogue, format);
        };
        let directories: Vec<_> = exports.capacities(capacity)?.into_iter()
            .map(|c| exports.directory(directory, c)).collect();
        Exl3ReductionPlan::new(&directories)?;
        let combined = Exl3Workspace::plan_with_segment(&directories, format, epilogue, &seg_dir, seg_rows)?;
        let (_, ingress, decoded_bf16) = Exl3Execution::segment_program(&seg_dir)?;
        ensure!(ingress == format, "EXL3 segments ingress format mismatch");
        let input_rows = staged.max(capacity) as usize;
        let inputs = input_rows.checked_mul(Self::wire_row_bytes(format))
            .and_then(|v| v.checked_add(capacity as usize * Self::topk() * 8))
            .context("EXL3 worker input workspace overflow")?;
        let tables = super::super::execution::waves::WaveStaging::table_bytes(ext, Self::topk())
            .context("EXL3 wave table overflow")?;
        let decoded = if decoded_bf16 {
            (seg_rows as usize).checked_mul(Self::wire_row_bytes(Exl3InputFormat::Bf16))
                .context("EXL3 decoded plane overflow")?
        } else { 0 };
        let lut = usize::try_from(cuteafd_core::spark_executions::Exl3SegmentGeometry::LUT_BYTES)?;
        combined
            .checked_add(lut)
            .and_then(|v| v.checked_add(inputs))
            .and_then(|v| v.checked_add(tables))
            .and_then(|v| v.checked_add(decoded))
            .context("EXL3 worker combined workspace budget overflow")
    }

    fn validate_segments_qualification(
        layout: &cuteafd_loader_placement::V41Exl3Residency,
        epilogue: Exl3Epilogue,
        input_format: Exl3InputFormat,
        has_segments: bool,
    ) -> Result<()> {
        let geometry = cuteafd_core::expert_geometry();
        if epilogue == Exl3Epilogue::PartialReplies {
            // Partial replies merge only on qualified noncompact FP8 K32 layouts.
            let qualified = layout.unit_map.is_none() && input_format == Exl3InputFormat::Fp8K32
                && cuteafd_core::spark_executions::Exl3SegmentGeometry::qualified_partial(
                    geometry, layout.world, layout.intermediate);
            ensure!(has_segments == qualified,
                "partial-reply EXL3 TP{} width{} segments program disagrees with admission (expected={qualified}); rebuild the Spark package",
                layout.world, layout.intermediate);
        } else if geometry.fp32_combined_reply() {
            // FP32 replies merge only on qualified noncompact BF16-ingress layouts.
            let qualified = layout.unit_map.is_none() && input_format == Exl3InputFormat::Bf16
                && cuteafd_core::spark_executions::Exl3SegmentGeometry::qualified_fp32(
                    geometry, layout.world, layout.intermediate);
            ensure!(has_segments == qualified,
                "FP32-reply EXL3 TP{} width{} segments program disagrees with admission (expected={qualified}); rebuild the Spark package",
                layout.world, layout.intermediate);
        } else if input_format == Exl3InputFormat::Fp8K32 && layout.unit_map.is_some() {
            let qualified = cuteafd_core::spark_executions::Exl3SegmentGeometry::qualified_compact(
                geometry, layout.world, layout.intermediate);
            ensure!(has_segments == qualified,
                "compact EXL3 TP{} width{} segments program disagrees with admission (expected={qualified}); rebuild the Spark package",
                layout.world, layout.intermediate);
        }
        Ok(())
    }

    fn validate_rank(world: usize, rank: usize) -> Result<()> {
        ensure!((1..=8).contains(&world) && rank < world,
            "EXL3 worker requires declared Spark TP1..8 weights and rank below world");
        Ok(())
    }

    fn resident_layers<'w>(layouts: impl IntoIterator<Item = &'w cuteafd_loader_placement::V41Exl3Residency>)
        -> Result<Vec<usize>> {
        Self::resident_layers_for(layouts, false)
    }

    /// Every resident layer shares TP rank and storage geometry. Ling class
    /// banks (`ling`) keep each layer's own rotated window instead of one
    /// intermediate offset and width: each is rechecked against its layer
    /// shard. Legacy owners refuse Ling layouts; Ling owners refuse others.
    fn resident_layers_for<'w>(layouts: impl IntoIterator<Item = &'w cuteafd_loader_placement::V41Exl3Residency>,
        ling: bool) -> Result<Vec<usize>> {
        let mut layouts = layouts.into_iter();
        let first = layouts.next().context("EXL3 worker has no layers")?;
        Self::validate_rank(first.world, first.rank)?;
        let mut ids = Vec::new();
        for layout in std::iter::once(first).chain(layouts) {
            let cuteafd_loader_placement::V41Exl3Layer::Backbone(layer) = layout.layer else {
                anyhow::bail!("EXL3 Spark worker requires backbone layers");
            };
            ensure!(ids.last().is_none_or(|previous| *previous < layer),
                "EXL3 worker layer IDs must be sorted and unique");
            ensure!(ling || layout.ling_slice.is_none(),
                "Ling EXL3 class layouts bind through Exl3Worker::with_banks, never one capacity ladder");
            let window = if ling { Self::ling_window(layout, layer)?; true } else {
                layout.intermediate_start == first.intermediate_start
                    && layout.intermediate == first.intermediate
            };
            // Slot-ABI layers bind their own codes (one class binary serves them all, checked at
            // bind); legacy layers share the export's tiers.
            let slots = layout.fitq2_abi == cuteafd_loader_placement::formats::fitq2::Fitq2RoutedAbi::Slots;
            ensure!(window && layout.world == first.world && layout.rank == first.rank
                && layout.experts == first.experts && layout.fitq2_abi == first.fitq2_abi
                && (slots || layout.tiers == first.tiers),
                "EXL3 worker layers must share TP rank and storage geometry");
            ids.push(layer);
        }
        Ok(ids)
    }

    /// A Ling layer's stored window is exactly its checked layer shard.
    fn ling_window(layout: &cuteafd_loader_placement::V41Exl3Residency, layer: usize) -> Result<()> {
        let detail = |what: &str| Exl3BankError::Slice { layer, detail: format!("{what}: {layout:?}") };
        let slice = layout.ling_slice.ok_or_else(|| detail("no explicit slice"))?;
        let shard = cuteafd_core::tp_units::LayerShard::new(slice.class.expert_geometry().intermediate as usize, 128,
            layer, slice.world, slice.rank).map_err(|_| detail("no layer shard"))?;
        ensure!(slice.layer == layer && (slice.world, slice.rank) == (layout.world, layout.rank)
            && (slice.first, slice.width) == (shard.first, shard.width)
            && (layout.intermediate_start, layout.intermediate) == (slice.first, slice.width)
            && layout.unit_map.is_none(), detail("window"));
        Ok(())
    }

    fn validate_layer(layer_ids: &[usize], index: usize, requested: usize) -> Result<()> {
        let selected = layer_ids.get(index).context("requested EXL3 layer is not resident")?;
        ensure!(*selected == requested, "request does not match selected EXL3 layer");
        Ok(())
    }

    pub fn new(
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

    pub fn with_modules(
        library: &'a NativeLibrary, weights: Rc<Vec<Exl3Weights<'a>>>, directory: &Path,
        capacity: u32, available_bytes: usize, exports: Exl3Exports, epilogue: Exl3Epilogue,
        modules: Option<Vec<Exl3Modules<'a>>>,
        input_format: Exl3InputFormat,
    ) -> Result<Self> {
        Self::with_modules_and_extent(
            library, weights, directory, capacity, available_bytes, exports, epilogue, modules, input_format, None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn with_modules_and_extent(
        library: &'a NativeLibrary, weights: Rc<Vec<Exl3Weights<'a>>>, directory: &Path,
        capacity: u32, available_bytes: usize, exports: Exl3Exports, epilogue: Exl3Epilogue,
        modules: Option<Vec<Exl3Modules<'a>>>,
        input_format: Exl3InputFormat,
        extent: Option<cuteafd_core::OwnerExtent>,
    ) -> Result<Self> {
        let layer_ids = Self::resident_layers(weights.iter().map(|weight| &weight.layout))?;
        let budget = Self::plan_for_extent(directory, capacity, exports, epilogue, input_format, extent)?;
        ensure!(
            budget <= available_bytes,
            "EXL3 worker workspace exceeds device budget"
        );
        let mut executions = Vec::new();
        let row_policy = if exports.int8_decode { Exl3RowPolicy::Nearest } else { Exl3RowPolicy::active() };
        let capacities = exports.capacities(capacity)?;
        let programs = exports.programs();
        let prefill = extent.is_some_and(|e| e.owner == cuteafd_core::ExecutionOwner::Prefill);
        let exact_prefill = prefill && programs.short_prefill_capacity(1).is_some_and(|floor|
                capacities.iter().any(|&c| c as usize >= floor));
        let directories: Vec<_> = capacities.iter().map(|&c| exports.directory(directory, c)).collect();
        let reduction_plan = Exl3ReductionPlan::new(&directories)?;
        let segments_directory = Self::segments_directory_for_input(directory, epilogue, input_format, exports.prefill);
        if extent.is_some_and(|ext| ext.segment_rows().is_some() && ext.staged_rows().is_some()) {
            let layout = &weights.first().context("EXL3 worker has no layers")?.layout;
            Self::validate_segments_qualification(layout, epilogue, input_format, segments_directory.is_some())?;
        }
        let shared_wave = extent
            .and_then(|ext| Some((ext, ext.segment_rows()?, ext.staged_rows()?)))
            .and_then(|(ext, seg_rows, staged)| segments_directory.as_ref().map(|dir| (dir, ext, seg_rows, staged)));
        let (arena, segment_slab, input_rows, post_wave_bytes) = if let Some((seg_dir, ext, seg_rows, staged)) = shared_wave {
            let (arena, slab) = Exl3Workspace::with_segment_slab(
                library, &directories, input_format, epilogue, seg_dir, seg_rows)?;
            let (_, ingress, decoded_bf16) = Exl3Execution::segment_program(seg_dir)?;
            ensure!(ingress == input_format, "EXL3 segments ingress format mismatch");
            let tables = super::super::execution::waves::WaveStaging::table_bytes(ext, Self::topk())
                .context("EXL3 wave table overflow")?;
            let decoded = if decoded_bf16 {
                (seg_rows as usize).checked_mul(Self::wire_row_bytes(Exl3InputFormat::Bf16))
                    .context("EXL3 decoded plane overflow")?
            } else { 0 };
            let lut = usize::try_from(cuteafd_core::spark_executions::Exl3SegmentGeometry::LUT_BYTES)?;
            (arena, Some((slab, seg_rows)), staged.max(capacity), lut + tables + decoded)
        } else {
            let arena = Exl3Workspace::new(library, &directories, input_format, epilogue)?;
            (arena, None, capacity, 0)
        };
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
        let fused_replies = epilogue == Exl3Epilogue::Sum && !cuteafd_core::expert_geometry().fp32_combined_reply();
        Self::assemble(library, weights, layer_ids, executions, Exl3Selection::Ladder { row_policy, reduction_plan, programs, prefill, exact_prefill },
            arena, segment_slab, budget, post_wave_bytes, capacity, input_rows, input_format, epilogue, fused_replies, segments_directory)
    }

    /// Multi-package FITQ 2.0 Spark worker over one rank weight arena and one shared workspace:
    /// binds only the entries of `packages` that cover at least one resident layer in `weights`,
    /// validating each layer against its own entry's geometry (`ExpertPackage::of`), never the
    /// process-global activation. Single-package families pass 1 entry and behave identically.
    #[allow(clippy::too_many_arguments)]
    pub fn with_packages_and_extent(
        library: &'a NativeLibrary,
        weights: Rc<Vec<Exl3Weights<'a>>>,
        packages: &[cuteafd_core::ExpertPackage],
        capacity: u32,
        available_bytes: usize,
        exports: Exl3Exports,
        epilogue: Exl3Epilogue,
        modules: Option<Vec<Vec<Exl3Modules<'a>>>>,
        input_format: Exl3InputFormat,
        extent: Option<cuteafd_core::OwnerExtent>,
    ) -> Result<Self> {
        use cuteafd_core::ExpertPackage;

        let layer_ids = Self::resident_layers(weights.iter().map(|weight| &weight.layout))?;
        ExpertPackage::check_cover(packages, &layer_ids)?;

        // Only the packages with a resident layer on this rank are bound.
        let active = ExpertPackage::held(packages, &layer_ids);
        let mut bindings = vec![(0usize, 0usize); layer_ids.len()];
        for (package, (_, members)) in active.iter().enumerate() {
            for (local, &resident) in members.iter().enumerate() {
                bindings[resident] = (package, local);
            }
        }
        let active_entries: Vec<&ExpertPackage> = active.iter().map(|(e, _)| *e).collect();
        let lead_geometry = packages[0].geometry;
        let budget = Self::plan_for_packages_with_geometry(
            &active_entries,
            lead_geometry,
            capacity,
            exports,
            epilogue,
            input_format,
        )?;
        ensure!(
            budget <= available_bytes,
            "EXL3 worker workspace exceeds device budget"
        );
        ExpertPackage::check_process(packages, cuteafd_core::expert_geometry())?;

        let row_policy = if exports.int8_decode { Exl3RowPolicy::Nearest } else { Exl3RowPolicy::active() };
        let capacities = exports.capacities(capacity)?;
        let programs = exports.programs();
        let prefill = extent.is_some_and(|e| e.owner == cuteafd_core::ExecutionOwner::Prefill);
        let exact_prefill = prefill && programs.short_prefill_capacity(1).is_some_and(|floor|
            capacities.iter().any(|&c| c as usize >= floor));

        let mut reduction_plans = Vec::with_capacity(active.len());
        let mut paths = Vec::with_capacity(active.len());
        for (entry, _) in &active {
            let directories: Vec<_> = capacities.iter().map(|&c| exports.directory(&entry.package, c)).collect();
            reduction_plans.push(Exl3ReductionPlan::new(&directories)?);
            paths.push(directories);
        }
        let arena = Exl3Workspace::for_packages(library, &paths, input_format, epilogue, Exl3WorkspaceAlign::Standard)?;

        let mut warmed = modules.map(Vec::into_iter);
        if let Some(warmed) = &warmed {
            ensure!(
                warmed.len() == active.len(),
                "EXL3 warmed package count mismatch (expected {}, got {})",
                active.len(),
                warmed.len()
            );
        }
        let expected_output_bytes = if lead_geometry.fp32_combined_reply() { 4 } else { 2 };
        let mut executions = Vec::with_capacity(active.len() * capacities.len());
        for (entry, members) in &active {
            let mut pkg_modules = warmed.as_mut().map(|iter| {
                iter.next().context("missing warmed EXL3 package modules")
            }).transpose()?.map(Vec::into_iter);
            if let Some(pm) = &pkg_modules {
                ensure!(pm.len() == capacities.len(), "EXL3 warmed capacity count mismatch");
            }
            for &c in &capacities {
                let module = match pkg_modules.as_mut() {
                    Some(pm) => pm.next().context("missing warmed EXL3 capacity")?,
                    // SAFETY: validated trusted packages on the current owner device.
                    None => unsafe { Exl3Modules::load(library, &exports.directory(&entry.package, c), input_format)? },
                };
                // SAFETY: this worker serializes all executions sharing the arena.
                let execution = unsafe {
                    Exl3Execution::with_package(
                        library,
                        weights.clone(),
                        members.clone(),
                        entry.geometry,
                        module,
                        epilogue,
                        arena.clone(),
                    )?
                };
                ensure!(
                    execution.capacity() == c as usize && execution.output_element_bytes() == expected_output_bytes,
                    "EXL3 Spark export must match planned capacity and admitted response precision"
                );
                executions.push(execution);
            }
        }
        let fused_replies = epilogue == Exl3Epilogue::Sum && !lead_geometry.fp32_combined_reply();
        Self::assemble(
            library,
            weights,
            layer_ids,
            executions,
            Exl3Selection::Packages {
                row_policy,
                reduction_plans,
                capacities_per_package: capacities.len(),
                bindings,
                programs,
                prefill,
                exact_prefill,
            },
            arena,
            None,
            budget,
            0,
            capacity,
            capacity,
            input_format,
            epilogue,
            fused_replies,
            None,
        )
    }

    /// This worker as `rank` of all the Sparks in `world`. They may be several groups that hold different experts, with the
    /// layout's TP ranks in each (Ling-3.3-flash on 4 Sparks: two groups of two). A new worker counts as its group alone.
    pub fn for_rank(mut self, world: cuteafd_transport::expert::SparkWorld, rank: usize) -> Result<Self> {
        let layout = &self.weights.first().context("EXL3 worker has no layers")?.layout;
        let (sparks, experts) = (world.topology().world_size(), cuteafd_core::expert_geometry().experts as usize);
        ensure!(rank < sparks && sparks % layout.world == 0 && rank % layout.world == layout.rank,
            "Spark rank {rank} of {sparks} doesn't hold rank {} of a group of {}", layout.rank, layout.world);
        let (groups, group) = (sparks / layout.world, rank / layout.world);
        if groups == 1 { return Ok(self) }
        ensure!(layout.experts * groups == experts,
            "{groups} Spark groups with {} experts each don't hold the model's {experts}", layout.experts);
        self.first_expert = i32::try_from(group * layout.experts)?;
        self.executor_id = world.topology().executor_id(rank)?;
        self.route_dump = RouteDump::from_env(self.executor_id)?;
        self.worker_timing = super::super::execution::timing::WorkerTiming::from_env(self.library, rank)?;
        Ok(self)
    }

    /// Load once at rank inventory, before any execution workspace is charged.
    pub fn warm_banks(library: &'a NativeLibrary, banks: &cuteafd_loader_ling3::plan::experts::ling::LingRankBanks,
        store: &crate::shared::experts::ling_banks::LingBankStore) -> Result<BankModules<'a>> {
        use crate::shared::experts::ling_banks;
        banks.required().iter().map(|&key| {
            store.kit().programs(key)?.iter().map(|(&capacity, export)| {
                let manifest = ling_banks::exl3_manifest(export)?;
                ensure!(ling_banks::exl3_bank_key(&manifest, key.world(), capacity as usize)? == key,
                    "Ling EXL3 m{capacity} manifest does not implement {key:?}");
                // SAFETY: the store authenticated this program on the current owner device.
                let module = unsafe { Exl3Modules::load_sealed(library, export, Self::BANK_INPUT)? };
                Ok((capacity, Rc::new(module)))
            }).collect()
        }).collect()
    }

    /// Ling class banks over one rank arena: every required bank's programs up to
    /// `compiled` rows, each execution binding only its bank's layers. All share this
    /// worker's stream, inputs and one workspace. A decode owner binds m80 alone; a
    /// wide prefill owner keeps m80 for its short units. The owner admits `rows` live rows.
    pub fn with_banks(library: &'a NativeLibrary, weights: Rc<Vec<Exl3Weights<'a>>>,
        banks: &cuteafd_loader_ling3::plan::experts::ling::LingRankBanks, store: &crate::shared::experts::ling_banks::LingBankStore,
        rows: usize, compiled: u32, available_bytes: usize, modules: &BankModules<'a>) -> Result<Self> {
        let capacity = compiled as usize;
        ensure!((1..=capacity).contains(&rows), Exl3BankError::Rows { rows, capacity });
        let layer_ids = Self::resident_layers_for(weights.iter().map(|weight| &weight.layout), true)?;
        let groups = Self::bank_groups(banks, &weights, &layer_ids)?;
        let world = weights[0].layout.world;
        let BankPlan { exports, shared, budget } = Self::plan_banks(banks, store, world, compiled)?;
        let mut capacities: Vec<_> = exports.iter().map(|export| export.capacity() as usize).collect();
        capacities.dedup();
        let selection = Exl3Banks::new(capacities, layer_ids.len(), &groups)?;
        let (epilogue, input_format) = (Self::BANK_EPILOGUE, Self::BANK_INPUT);
        ensure!(budget <= available_bytes, "Ling EXL3 worker workspace exceeds device budget");
        let arena = Exl3Workspace::with_manifests(library, &shared, input_format, epilogue)?;
        ensure!(modules.len() == groups.len(), "Ling EXL3 warmed bank count mismatch");
        let mut executions = Vec::with_capacity(exports.len());
        // Capacity-major, as `plan_banks` lists the exports and `Exl3Banks` selects them.
        let bound = banks.required().iter().zip(&groups).zip(modules).cycle();
        for (export, ((key, members), module)) in exports.iter().zip(bound) {
            let module = module.get(&export.capacity()).context("missing warmed Ling program")?;
            ensure!(module.sealed_export() == Some(export.directory()),
                "warmed Ling EXL3 module for {key:?} was not loaded from its authenticated bank");
            // SAFETY: this worker serializes every bank execution sharing the arena.
            let execution = unsafe { Exl3Execution::with_bank(library, weights.clone(), members.clone(), module.clone(),
                arena.clone())? };
            ensure!(execution.capacity() == export.capacity() as usize && execution.output_element_bytes() == 2,
                "Ling EXL3 bank {key:?} is not the m{} BF16-output export", export.capacity());
            executions.push(execution);
        }
        let mut worker = Self::assemble(library, weights, layer_ids, executions, Exl3Selection::Banks(selection), arena,
            None, budget, 0, compiled, compiled, input_format, epilogue, false, None)?;
        worker.capacity = rows;
        Ok(worker)
    }

    const BANK_EPILOGUE: Exl3Epilogue = Exl3Epilogue::Sum;
    const BANK_INPUT: Exl3InputFormat = Exl3InputFormat::Bf16;

    /// Check `banks` against their opened exports and size one worker over them,
    /// before any device allocation. Startup admission and [`Self::with_banks`] share it.
    pub fn plan_banks<'s>(banks: &cuteafd_loader_ling3::plan::experts::ling::LingRankBanks,
        store: &'s crate::shared::experts::ling_banks::LingBankStore, world: usize, compiled: u32) -> Result<BankPlan<'s>> {
        use crate::shared::experts::ling_banks;
        use cuteafd_loader_ling3::families::ling3::kit::SPARK_PREFILL_CAPACITY;
        let decode = BANK_CAPACITY as u32;
        ensure!(compiled == decode || compiled == SPARK_PREFILL_CAPACITY, "unsupported Ling capacity m{compiled}");
        let mut exports = Vec::new();
        let mut manifests = Vec::new();
        let mut shared = Vec::new();
        let process = cuteafd_core::expert_geometry();
        // Capacity-major order keeps every group in the resident bank table's
        // order. Merge widths first; aliases may differ between capacities.
        for capacity in [decode, SPARK_PREFILL_CAPACITY].into_iter().filter(|&rows| rows <= compiled) {
            let mut bound = Vec::new();
            let start = manifests.len();
            for &key in banks.required() {
                let export = store.kit().programs(key)?.get(&capacity)
                    .with_context(|| format!("missing Ling EXL3 m{capacity} for {key:?}"))?;
                let bank = export.geometry();
                ensure!((bank.hidden, bank.experts, bank.topk) == (process.hidden, process.experts, process.topk),
                    "Ling EXL3 bank {key:?} geometry {bank:?} differs from the process expert geometry {process:?}");
                let manifest = ling_banks::exl3_manifest(export)?;
                bound.push(ling_banks::exl3_bank_key(&manifest, world, capacity as usize)?);
                exports.push(export);
                manifests.push(manifest);
            }
            banks.verify_bound(&bound)?;
            shared.push(Self::bank_workspace(&manifests[start..])?);
        }
        let budget = Exl3Workspace::plan_banks(&manifests, Self::BANK_INPUT, Self::BANK_EPILOGUE)?
            .checked_add(compiled as usize * (Self::wire_row_bytes(Self::BANK_INPUT) + Self::topk() * 8))
            .context("Ling EXL3 worker workspace overflow")?;
        Ok(BankPlan { exports, shared, budget })
    }

    /// Class banks of one fixed capacity share one workspace: the first export's
    /// manifest with every shared buffer at its widest bank's bytes. A rank whose
    /// rotated windows have two widths (TP4: 256 and 384) sizes its FC1 planes by
    /// the wider; names, dtypes, aliases and zeroing must agree across banks.
    pub(crate) fn bank_workspace(manifests: &[serde_json::Value]) -> Result<serde_json::Value> {
        const LAYOUT: [&str; 3] = ["dtype", "allocation", "zero_on_create"];
        let mut shared = manifests.first().context("Ling EXL3 worker has no banks")?.clone();
        for manifest in &manifests[1..] {
            let buffers = manifest["buffers"].as_object().context("Ling EXL3 bank has no workspace buffers")?;
            let capacity = shared["capacity"].clone();
            let union = shared["buffers"].as_object_mut().context("Ling EXL3 bank has no workspace buffers")?;
            ensure!(manifest["capacity"] == capacity && buffers.len() == union.len()
                && buffers.iter().all(|(name, spec)| union.get(name)
                    .is_some_and(|first| LAYOUT.iter().all(|&key| spec[key] == first[key]))),
                "Ling EXL3 class banks lay out different workspace buffers; one shared workspace cannot serve both");
            for (name, spec) in buffers {
                let bytes = |spec: &serde_json::Value| spec["bytes"].as_u64()
                    .with_context(|| format!("Ling EXL3 bank buffer {name} has no byte extent"));
                if bytes(spec)? > bytes(&union[name])? { union[name] = spec.clone(); }
            }
        }
        Ok(shared)
    }

    /// Each required bank's resident layer indices, from the rank's bank table.
    /// The table must bind exactly the resident layers, at their stored slices.
    fn bank_groups(banks: &cuteafd_loader_ling3::plan::experts::ling::LingRankBanks, weights: &[Exl3Weights<'_>],
        layer_ids: &[usize]) -> Result<Vec<Vec<usize>>> {
        use cuteafd_loader_ling3::{families::ling3::routed::LingRoutedFormat, families::ling3::routed::LingRoutedRole};
        ensure!(banks.layers().map(|(layer, _)| layer).eq(layer_ids.iter().copied()),
            Exl3BankError::Bindings(format!("bank table layers differ from resident {layer_ids:?}")));
        let mut groups = vec![Vec::new(); banks.required().len()];
        for (index, (weight, &layer)) in weights.iter().zip(layer_ids).enumerate() {
            let binding = banks.layer(layer).context("Ling resident layer has no bank")?;
            ensure!(Some(binding.slice) == weight.layout.ling_slice
                && (binding.key.role(), binding.key.format()) == (LingRoutedRole::Spark, LingRoutedFormat::Exl3K45Mul1)
                && banks.required().get(binding.bank_index) == Some(&binding.key),
                Exl3BankError::Slice { layer, detail: format!("bank {binding:?}") });
            groups[binding.bank_index].push(index);
        }
        Ok(groups)
    }

    /// The worker's shared owners around its executions: routes staging, inputs,
    /// stream and queue. Planned bytes must equal the allocated payload.
    #[allow(clippy::too_many_arguments)]
    fn assemble(library: &'a NativeLibrary, weights: Rc<Vec<Exl3Weights<'a>>>, layer_ids: Vec<usize>,
        executions: Vec<Exl3Execution<'a>>, selection: Exl3Selection, arena: Rc<Exl3Workspace<'a>>,
        segment_slab: Option<(Rc<DeviceAllocation<'a>>, u32)>, budget: usize, post_wave_bytes: usize,
        capacity: u32, input_rows: u32, input_format: Exl3InputFormat, epilogue: Exl3Epilogue, fused_replies: bool,
        segments_directory: Option<std::path::PathBuf>) -> Result<Self> {
        let first = weights.first().context("EXL3 worker has no layers")?;
        let rank = first.layout.rank;
        let topk = Self::topk();
        let weights_offset = capacity as usize * topk * 4;
        let staging = (0..1).map(|_| HostAllocation::new(library,
            weights_offset + capacity as usize * topk * 4, crate::shared::memory::tag(crate::shared::memory::MemoryKind::Workspace, "experts/workspace/route_staging")))
            .collect::<Result<Vec<_>>>()?;
        let host_path = HostPath::from_env()?;
        let executor_id = cuteafd_transport::expert::SparkWorld::canonical(first.layout.world)?.topology().executor_id(rank)?;
        let route_dump = RouteDump::from_env(executor_id)?;
        let inputs = [
            DeviceAllocation::new(library, input_rows as usize * Self::wire_row_bytes(input_format), crate::shared::memory::tag(crate::shared::memory::MemoryKind::Workspace, "experts/workspace/hidden"))?,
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
                + post_wave_bytes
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
            selection,
            input_format,
            stream,
            waves: None,
            singleton_input_done: None,
            timing,
            worker_timing: super::super::execution::timing::WorkerTiming::from_env(library, rank)?,
            executions,
            segments: None,
            capacity: capacity as usize,
            inputs,
            arena,
            segment_slab,
            planned_budget: budget,
            staging,
            weights_offset,
            host_path,
            route_dump,
            library,
            layer_ids,
            layer: 0,
            executor_id,
            first_expert: 0,
            deferred: false,
            pending: super::super::execution::timing::PendingUnits::new(library, 1)?,
            epilogue,
            partial: None,
            reply_fused: fused_replies.then(|| super::super::reply::Exl3Reply::load(library)).transpose()?,
            segments_directory,
            weights,
            staged_plane: None,
            timing_units: Default::default(),
        })
    }

    /// Leave mapped requests queued at return (see `deferred`).
    pub fn defer(&mut self, units: usize, staging_rows: usize, owner: cuteafd_core::ExecutionOwner) -> Result<()> {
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
    pub fn complete(&mut self) -> Result<Option<super::super::execution::timing::UnitPace>> {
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

    pub fn unit_ready(&self) -> Result<bool> { self.pending.ready() }

    pub fn synchronize(&self) -> Result<()> {
        // SAFETY: this owner retains its stream and every queued buffer.
        unsafe {
            if let Some(waves) = &self.waves { self.library.cuda_stream_synchronize(waves.copy_stream())?; }
            self.library.cuda_stream_synchronize(self.stream.raw)?;
        }
        Ok(())
    }

    /// The layout's row-addressed merged-wave program, when its package ships
    /// one. An EXL3_PREFILL=int8 worker merges through the A8 twin
    /// `m8192-segments-a8` (#659; weighted-sum epilogue only), so merged
    /// members run the activations of their singleton exports. A partial-reply
    /// owner runs only its core, then each member's own epilogue;
    /// `prepare_waves` refuses one on an unqualified layout (#663).
    pub fn segments_directory(directory: &Path, epilogue: Exl3Epilogue, prefill: super::execution::Exl3Prefill)
        -> Option<std::path::PathBuf> {
        let rows = cuteafd_core::spark_executions::SEGMENT_MAX_ROWS;
        let a8 = prefill.a8(rows);
        if a8 && epilogue != Exl3Epilogue::Sum { return None; }
        Some(directory.join(if a8 { format!("m{rows}-segments-a8") } else { format!("m{rows}-segments") }))
            .filter(|path| path.join("v41_exl3.json").is_file())
    }

    pub fn segments_directory_for_input(directory: &Path, epilogue: Exl3Epilogue,
        format: Exl3InputFormat, prefill: super::execution::Exl3Prefill) -> Option<std::path::PathBuf> {
        // A row-addressed program serves its owner's ingress: FP8 K32 wire rows
        // (read by MCG/MUL1 cores and partial-reply owners, or decoded per member
        // for FITQ, #659), or BF16 rows for FP32-reply families (#662). BF16 units
        // of a wire, partial-reply, or FITQ A8 package use their own ordinary
        // scalar-row exports, never requantize. An unreadable program stays
        // selected, so loading it fails loudly.
        if format == Exl3InputFormat::Bf16
            && (epilogue == Exl3Epilogue::PartialReplies
                || prefill.a8(cuteafd_core::spark_executions::SEGMENT_MAX_ROWS)) {
            return None;
        }
        Self::segments_directory(directory, epilogue, prefill).filter(|program|
            Exl3Execution::segment_input_format(program).map_or(true, |ingress| ingress == format))
    }

    /// Allocate a prefill owner's merged-wave program and staging (after
    /// `defer`); a decode owner, one buffered unit or a package without a
    /// segments program keeps every unit a singleton.
    pub fn prepare_waves(&mut self, extent: cuteafd_core::OwnerExtent) -> Result<()> {
        let (Some(rows), Some(staged)) = (extent.segment_rows(), extent.staged_rows()) else { return Ok(()) };
        let layout = &self.weights.first().context("EXL3 worker has no layers")?.layout;
        Self::validate_segments_qualification(layout, self.epilogue, self.input_format, self.segments_directory.is_some())?;
        let Some(directory) = self.segments_directory.clone() else { return Ok(()) };
        // SAFETY: the trusted package sits beside the worker's ordinary exports on this device.
        let modules = unsafe { Exl3Modules::load(self.library, &directory, self.input_format)? };
        let row = Self::wire_row_bytes(self.input_format);
        let (segments, owned_plane, plane_buf, shared_slab) = if let Some((slab, seg_rows)) = self.segment_slab.take() {
            ensure!(seg_rows == rows,
                "EXL3 prepared merged-wave rows ({rows}) differ from shared slab rows ({seg_rows})");
            // SAFETY: this worker serializes singletons and merged waves on its own stream.
            let segments = unsafe { Exl3Execution::with_shared_segment_arena(
                self.library, self.weights.clone(), modules, rows as usize, slab)? };
            let staged_bytes = (staged as usize).checked_mul(row).context("EXL3 staged plane overflow")?;
            ensure!(self.inputs[0].buffer.bytes >= staged_bytes,
                "EXL3 shared input buffer is smaller than the staged wave plane");
            let plane_buf = CuteafdDeviceBuffer { bytes: staged_bytes, ..self.inputs[0].buffer };
            let device = crate::shared::memory::device::Device {
                library: self.library,
                id: self.library.cuda_get_device()?,
            };
            self.singleton_input_done = Some(crate::shared::memory::device::Event::new(device)?);
            (segments, None, plane_buf, true)
        } else {
            // SAFETY: this worker serializes the segments program on its own stream.
            let segments = unsafe { Exl3Execution::with_segment_arena(self.library, self.weights.clone(),
                modules, rows as usize)? };
            let plane = DeviceAllocation::new(self.library, staged as usize * row,
                crate::shared::memory::tag(crate::shared::memory::MemoryKind::Workspace, "experts/workspace/staged_units"))?;
            let plane_buf = plane.buffer;
            (segments, Some(plane), plane_buf, false)
        };
        // A merged wave writes every member's reply rows at the singleton exports' precision.
        ensure!(self.executions.iter().all(|execution| execution.output_element_bytes() == segments.output_element_bytes()),
            "EXL3 segments reply precision differs from the singleton exports");
        // Merged members run the same partial epilogue over the segments core's FC2.
        ensure!(self.epilogue == Exl3Epilogue::Sum
            || self.executions.iter().all(|execution| execution.fc2_dtype() == segments.fc2_dtype()),
            "partial-reply EXL3 segments FC2 dtype differs from the singleton exports");
        self.segments = Some(segments);
        // EXL3 has no recipe floor: any prefill unit may join a wave.
        self.waves = super::super::execution::waves::WaveStaging::new(self.library, extent, plane_buf, row, 1)?;
        if let (Some(waves), Some(segments)) = (&mut self.waves, &self.segments) {
            // FITQ (#659): members' addresses name their decoded BF16 rows, and an A8
            // wave stays within its single FC2 pass.
            let decoded = segments.decoded_plane().map(|plane| super::super::execution::waves::DecodedPlane {
                plane, row_bytes: Self::wire_row_bytes(Exl3InputFormat::Bf16) });
            waves.decode_into(decoded, segments.merged_rows().min(waves.rows()))?;
            if shared_slab {
                let total = self.executions.iter().map(|e| e.workspace_bytes()).sum::<usize>()
                    + self.inputs.iter().map(|b| b.buffer.bytes).sum::<usize>()
                    + self.arena.bytes()
                    + segments.workspace_bytes()
                    + waves.table_bytes_allocated();
                ensure!(total == self.planned_budget,
                    "EXL3 worker combined workspace mismatch: allocated {total}, planned {}", self.planned_budget);
            }
        }
        self.staged_plane = owned_plane;
        self.timing_units = std::collections::VecDeque::with_capacity(extent.buffered_units as usize);
        Ok(())
    }

    pub fn has_staged(&self) -> bool {
        self.waves.as_ref().is_some_and(super::super::execution::waves::WaveStaging::has_staged)
    }

    pub fn cancel_staged(&mut self, input_address: usize) -> Result<bool> {
        let Some(waves) = &mut self.waves else { return Ok(false) };
        waves.cancel(&mut self.pending, input_address)
    }

    pub fn flush_staged(&mut self) -> Result<()> {
        let Some(waves) = &mut self.waves else { return Ok(()) };
        let routes = Exl3Routes { staging: &self.staging, weights_offset: self.weights_offset,
            first_expert: self.first_expert, library: self.library };
        let (executions, segments, partial, reply, selection, timing, timing_units) = (&mut self.executions,
            &mut self.segments, &mut self.partial, &self.reply_fused, &self.selection,
            &self.worker_timing, &mut self.timing_units);
        let stream = self.stream.raw;
        waves.flush(&mut self.pending, &routes, stream, &mut |wave| launch_exl3_wave(executions, segments, partial,
            reply, selection, stream, timing, timing_units, wave))
    }

    /// Stage a mapped prefill unit whose ingress and reply match the
    /// row-addressed program (FP8 K32 in with BF16 or compressed combined reply,
    /// BF16 in with FP32 combined reply for FP32-reply families, or on a
    /// partial-reply owner a per-expert partial reply validated before any
    /// copy); other replies run alone, counted by bypass reason.
    fn stage(&mut self, request: &BackboneRequest<'_>, input: CuteafdDeviceBuffer, output: CuteafdDeviceBuffer,
        executor_id: u64) -> Result<bool> {
        use super::super::execution::waves::{Arrival, Bypass};
        if self.waves.is_none() { return Ok(false) }
        let program = self.segments.as_ref().context("EXL3 wave staging without its row-addressed program")?;
        let (reply, ingress) = Self::segment_dtypes(program.output_element_bytes(), self.input_format)?;
        let compressed_alone = request.output_dtype() != reply && !self.merges_compressed(request.output_dtype());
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
        if request.input_dtype() != ingress {
            waves.bypass(request.rows(), Bypass::Ingress);
            return Ok(false)
        }
        let mut routes = Exl3Routes { staging: &self.staging, weights_offset: self.weights_offset,
            first_expert: self.first_expert, library: self.library };
        let (executions, segments, partial, reply, selection, timing, timing_units) = (&mut self.executions,
            &mut self.segments, &mut self.partial, &self.reply_fused, &self.selection,
            &self.worker_timing, &mut self.timing_units);
        let stream = self.stream.raw;
        waves.stage(Arrival { request, input, output, layer: self.layer, executor_id }, &mut self.pending,
            &mut routes, stream, &mut |wave| launch_exl3_wave(executions, segments, partial, reply, selection,
                stream, timing, timing_units, wave))
    }

    /// A compressed (FP8/NVFP4) combined reply joins a wave when the singleton
    /// unit's fused producer can write it: merged members run the segments
    /// core, then that producer over their own FC2 rows. FITQ routed int8
    /// prefill and fused-sum cores write BF16 sums only, so they keep their
    /// singleton refusal.
    fn merges_compressed(&self, dtype: ExpertV2Dtype) -> bool {
        self.epilogue == Exl3Epilogue::Sum
            && self.reply_fused.as_ref().is_some_and(|reply| reply.produces(dtype))
            && self.segments.as_ref().is_some_and(|segments| !segments.fitq_ws_a8() && !segments.fused_sum())
            && !self.executions.iter().any(|execution| execution.fitq_ws_a8() || execution.fused_sum())
    }

    /// The combined reply and ingress dtypes the prepared row-addressed
    /// program writes and reads: BF16 sums from FP8 K32 wire rows, or native
    /// FP32 sums from BF16 rows (FP32-reply families).
    fn segment_dtypes(reply_bytes: usize, input: Exl3InputFormat) -> Result<(ExpertV2Dtype, ExpertV2Dtype)> {
        Ok(match (reply_bytes, input) {
            (2, Exl3InputFormat::Fp8K32) => (ExpertV2Dtype::Bf16, ExpertV2Dtype::Fp8E4m3Ue8m0K32),
            (4, Exl3InputFormat::Bf16) => (ExpertV2Dtype::F32, ExpertV2Dtype::Bf16),
            (bytes, _) => anyhow::bail!("unsupported EXL3 segments contract ({bytes}-byte replies)"),
        })
    }

    /// Whether every request queued on this execution's stream has completed.
    pub fn stream_idle(&self) -> Result<bool> {
        // SAFETY: the owned stream is live for the worker's lifetime.
        unsafe { self.library.cuda_stream_query(self.stream.raw) }
    }

    pub fn installed_grouping(&self, loaded: cuteafd_transport::worker_selection::WorkerSelection,
        rank: usize) -> Result<cuteafd_transport::worker_selection::InstalledExpertGrouping> {
        use cuteafd_transport::worker_selection::{ExpertGroupingSelector, InstalledExpertGrouping, InstalledExpertVariant};
        let (row_policy, ladder_execs): (Exl3RowPolicy, &[Exl3Execution<'a>]) = match &self.selection {
            Exl3Selection::Ladder { row_policy, .. } => (*row_policy, self.executions.as_slice()),
            Exl3Selection::Packages { row_policy, capacities_per_package, .. } => {
                let stride = *capacities_per_package;
                ensure!(stride > 0 && self.executions.len() % stride == 0, "EXL3 package execution stride mismatch");
                let first = &self.executions[..stride];
                for chunk in self.executions.chunks_exact(stride).skip(1) {
                    for (a, b) in first.iter().zip(chunk) {
                        ensure!(
                            a.capacity() == b.capacity() && a.group_rows() == b.group_rows(),
                            "EXL3 packages bound on one rank disagree on capacity/route grouping"
                        );
                    }
                }
                (*row_policy, first)
            }
            Exl3Selection::Banks(banks) => return banks.installed_grouping(loaded, rank, self.capacity,
                &self.executions.iter().map(Exl3Execution::group_rows).collect::<Vec<_>>()),
        };
        let variants = ladder_execs.iter().map(|execution| InstalledExpertVariant::from_queries(
            execution.capacity(), |_| Ok(execution.group_rows()))).collect::<Result<Vec<_>>>()?;
        let selector = match row_policy {
            Exl3RowPolicy::Nearest => ExpertGroupingSelector::Exl3Nearest,
            Exl3RowPolicy::GlmFlashK64 => ExpertGroupingSelector::Exl3GlmFlashK64,
        };
        let report = InstalledExpertGrouping::new(loaded, rank, self.capacity, selector, variants)?;
        for rows in 1..=self.capacity {
            let execution = ladder_execs.iter().find(|execution|
                execution.capacity() >= row_policy.required_capacity(rows))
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

    pub fn bind_layer(&mut self, layer: usize) -> Result<()> {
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

    /// Populate `inputs[0]` (or return a direct zero-copy mapped device view) for
    /// a singleton launch, synchronizing against `waves.copy_stream()` whenever
    /// `inputs[0]` aliases `WaveStaging::plane`. Returns `(hidden, used_shared_input)`.
    fn upload_singleton_hidden(
        &self,
        request: &BackboneRequest<'_>,
        hidden_view: Option<CuteafdDeviceBuffer>,
        decodes: bool,
    ) -> Result<(CuteafdDeviceBuffer, bool)> {
        let hidden_bytes = request.hidden().len();
        ensure!(hidden_bytes <= self.inputs[0].buffer.bytes, "EXL3 request hidden rows exceed the input buffer");
        let device = self.inputs[0].buffer.device_id;
        let mut hidden = self.inputs[0].buffer;
        let shares_staged_plane = self.waves.is_some() && self.staged_plane.is_none();
        match hidden_view.filter(|view| view.bytes >= hidden_bytes) {
            Some(view) if self.host_path == HostPath::Async && decodes && view.ptr as usize % 16 == 0
                && view.device_id == device => hidden = CuteafdDeviceBuffer { bytes: hidden_bytes, ..view },
            // SAFETY: the view is device-visible request storage of at least
            // `hidden_bytes`, retained by the transport until this request's
            // response is emitted, which follows the stream wait below.
            Some(view) => unsafe {
                if shares_staged_plane {
                    let waves = self.waves.as_ref().context("EXL3 shared-plane worker missing wave staging")?;
                    let done = self.singleton_input_done.as_ref()
                        .context("EXL3 shared-plane worker missing singleton handoff event")?;
                    // Drain any prior cancelled copy on `copy_stream` before writing `inputs[0]`.
                    self.library.cuda_event_record(done.raw, waves.copy_stream())?;
                    self.library.cuda_stream_wait_event(self.stream.raw, done.raw)?;
                }
                self.library.copy_d2d_async(self.inputs[0].buffer,
                    CuteafdDeviceBuffer { bytes: hidden_bytes, ..view }, hidden_bytes, self.stream.raw)?
            },
            None => {
                if shares_staged_plane { self.synchronize()?; }
                self.library.copy_h2d(self.inputs[0].buffer, request.hidden())?;
            }
        }
        let used_shared_input = shares_staged_plane && hidden.ptr == self.inputs[0].buffer.ptr;
        Ok((hidden, used_shared_input))
    }

    /// Gate `waves.copy_stream()` on `self.stream.raw` via `singleton_input_done`
    /// whenever a deferred singleton read from aliased `inputs[0]`.
    fn release_shared_input_to_waves(&self, used_shared_input: bool) -> Result<()> {
        if used_shared_input {
            let waves = self.waves.as_ref().context("EXL3 shared-plane worker missing wave staging")?;
            let done = self.singleton_input_done.as_ref()
                .context("EXL3 shared-plane worker missing singleton handoff event")?;
            // SAFETY: both streams and the event belong to this worker;
            // prevent `copy_stream` from overwriting `inputs[0]` before
            // this singleton finishes reading it on `self.stream.raw`.
            unsafe {
                self.library.cuda_event_record(done.raw, self.stream.raw)?;
                self.library.cuda_stream_wait_event(waves.copy_stream(), done.raw)?;
            }
        }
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
        self.execute_inner(request, executor_id, exchange, destination, hidden_view, true)
    }

    fn execute_inner(
        &mut self,
        request: &BackboneRequest<'_>,
        executor_id: u64,
        exchange: &mut HostExpertExchange,
        destination: Option<CuteafdDeviceBuffer>,
        hidden_view: Option<CuteafdDeviceBuffer>,
        allow_stage: bool,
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
        if matches!(self.selection, Exl3Selection::Banks(_)) {
            ensure!(request.output_dtype() == ExpertV2Dtype::Bf16 && request.partial_plan()?.is_none(),
                Exl3BankError::Reply(request.output_dtype()));
        }
        RouteDump::capture(&mut self.route_dump, request, Self::topk());
        if allow_stage && self.deferred {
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
            let first_expert = self.first_expert;
            let (ids, weights) = self.staged(slot, routes);
            copy_group_routes(request, first_expert, ids, weights)?;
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
        let rows = request.rows() as usize;
        let launches = self.selection.launches(rows);
        let select = |rows| self.selection.select(self.layer, rows, self.executions.iter().map(|e| e.capacity()));
        // The program that holds all rows; its workspace output has room for every launch's sums.
        let (covering, _) = select(rows)?;
        let partial = request.partial_plan()?;
        let partial_reference = request.partial_reference();
        // Refused before any copy, arrive, or launch is staged on the stream.
        let mut decodes = true;
        for launch in launches.clone() {
            let execution = &self.executions[select(launch.len())?.0];
            decodes &= execution.decodes_wire_rows();
            if execution.fitq_ws_a8() {
                fitq_ws_a8_reply(request.output_dtype(), partial.is_some())?;
            } else if execution.fused_sum() {
                fused_sum_reply(request.output_dtype(), partial.is_some())?;
            }
        }
        ensure!(partial.is_none() || launches.clone().count() == 1, "partial replies are written by one launch");
        if let Some(plan) = &partial {
            ensure!(destination.is_some(), "partial-reply requests are served into a mapped reply slot only");
            let epilogue = self.partial.as_ref()
                .context("partial-reply request reached a worker without the epilogue")?;
            epilogue.validate_request_before_launch(
                plan,
                rows,
                partial_reference,
                self.executions[covering].fc2_dtype(),
            )?;
        } else if self.partial.as_ref().is_some_and(|epilogue| epilogue.requires_partial_requests()) {
            anyhow::bail!("Ergo checked rotated partial worker serves partial-reply requests only");
        }
        // SAFETY: the owner stream outlives every queued unit (#762 pace).
        unsafe { self.pending.arrive(self.stream.raw)?; }
        let (hidden, used_shared_input) = self.upload_singleton_hidden(request, hidden_view, decodes)?;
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
        // SAFETY: worker events and stream stay live through the existing completion below.
        if let Some(timing) = &self.worker_timing {
            unsafe { timing.record(0, self.stream.raw)?; }
        }
        let compressed = partial.is_none() && matches!(request.output_dtype(),
            ExpertV2Dtype::Fp8E4m3Ue8m0K32 | ExpertV2Dtype::Nvfp4E2m1Fp8E4m3);
        ensure!(request.output_dtype() != ExpertV2Dtype::F32 || destination.is_some(),
            "native FP32 reply requires a mapped output");
        ensure!(!compressed || destination.is_some(), "compressed replies require a mapped response slot");
        let output = match destination {
            Some(output) => output,
            None => self.executions[covering].output().context("EXL3 execution has no weighted token output")?,
        };
        let input_row = hidden_bytes / rows;
        let route_row = Self::topk() * 4;
        // Modules and storage are resolved before accepting requests. This
        // bounded selection performs no allocation, loading or compilation.
        for launch in launches {
            let count = launch.len();
            let (selected, local) = self.selection.select(self.layer, count, self.executions.iter().map(|e| e.capacity()))?;
            let execution = &mut self.executions[selected];
            let inputs = [plane_rows(hidden, &launch, input_row), plane_rows(self.inputs[1].buffer, &launch, route_row),
                plane_rows(self.inputs[2].buffer, &launch, route_row)];
            // SAFETY: the staged request, the reply slot and the workspace live through the unit's completion. Launches
            // follow each other on the owner's stream, so they may share the workspace.
            unsafe {
                if let Some(plan) = &partial {
                    // Partial replies: the core, then the per-region epilogue into the reply slot.
                    let epilogue = self.partial.as_mut()
                        .context("partial-reply request reached a worker without the epilogue")?;
                    let sources = execution.launch_layer_core(local, inputs, count, self.stream.raw)?;
                    let geometry = cuteafd_core::expert_geometry();
                    epilogue.launch_slot(
                        slot,
                        self.layer,
                        plan,
                        count,
                        geometry.topk as usize,
                        geometry.hidden as usize,
                        partial_reference,
                        sources,
                        inputs[1],
                        output,
                        self.stream.raw,
                    )?;
                    continue;
                }
                let output = plane_rows(output, &launch, bytes / rows);
                if compressed {
                    let sources = execution.launch_layer_core(local, inputs, count, self.stream.raw)?;
                    self.reply_fused.as_ref().context("combined reply reached a partial-only worker")?.launch(
                        request.output_dtype(), sources, inputs[1], inputs[2], output, count, self.stream.raw)?;
                } else {
                    execution.launch_layer_into(local, inputs, count, self.stream.raw, output)?;
                }
            }
        }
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
            self.release_shared_input_to_waves(used_shared_input)?;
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
            // The staged numbers count this group's experts; those of other groups lie outside.
            let mut seen = vec![false; self.weights.first().map_or(0, |weights| weights.layout.experts)];
            let (ids, _) = self.staged_view(slot, routes);
            for &id in ids {
                if let Some(value) = usize::try_from(id).ok().and_then(|id| seen.get_mut(id)) { *value = true; }
            }
            tracing::info!(target: "cuteafd::worker_timing", executor_id, layer=request.layer(), rows=request.rows(),
                distinct_experts=seen.iter().filter(|&&v| v).count(), mapped=destination.is_some(),
                upload_us=uploaded_us, enqueue_us=enqueued_us-uploaded_us,
                wait_us=completed_us-enqueued_us, gpu_us, total_us=started.elapsed().as_micros() as u64,
                "EXL3 worker execution");
        }
        Ok(())
    }

    unsafe fn execute_mapped_with_staging(
        &mut self,
        request: &BackboneRequest<'_>,
        executor_id: u64,
        exchange: &mut HostExpertExchange,
        slot: CuteafdDeviceBuffer,
        hidden: Option<CuteafdDeviceBuffer>,
        allow_stage: bool,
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
        self.execute_inner(request, executor_id, exchange, Some(output), hidden, allow_stage)?;
        Ok(Some(response))
    }

    /// # Safety
    /// The transport exclusively owns a GPU-accessible send slot on this device
    /// and retains it through the response send completion.
    pub unsafe fn execute_mapped_request(
        &mut self,
        request: &BackboneRequest<'_>,
        executor_id: u64,
        exchange: &mut HostExpertExchange,
        slot: CuteafdDeviceBuffer,
        hidden: Option<CuteafdDeviceBuffer>,
    ) -> Result<Option<ExpertProtocolV2DeviceResponseRef<'static>>> {
        // SAFETY: forwarded caller contract.
        unsafe { self.execute_mapped_with_staging(request, executor_id, exchange, slot, hidden, true) }
    }

    /// # Safety
    /// Same safety contract as [`Self::execute_mapped_request`]; bypasses wave
    /// staging so tests can exercise the device-copy singleton path directly.
    #[cfg(test)]
    unsafe fn execute_mapped_singleton(
        &mut self,
        request: &BackboneRequest<'_>,
        executor_id: u64,
        exchange: &mut HostExpertExchange,
        slot: CuteafdDeviceBuffer,
        hidden: Option<CuteafdDeviceBuffer>,
    ) -> Result<Option<ExpertProtocolV2DeviceResponseRef<'static>>> {
        // SAFETY: forwarded caller contract.
        unsafe { self.execute_mapped_with_staging(request, executor_id, exchange, slot, hidden, false) }
    }

    /// # Safety
    /// Transport retains all mapped frames until this unit's completion and send.
    pub unsafe fn execute_mapped_payload(&mut self, request: &BackboneRequest<'_>, executor_id: u64,
        exchange: &mut HostExpertExchange, mapped: cuteafd_transport::ProtocolV2RequestDevicePayload)
        -> Result<Option<ExpertProtocolV2DeviceResponseRef<'static>>> {
        let Some(slot) = mapped.response_slot else {
            mapped_reply_fits(request.output_dtype(), request.permits_device_response(), None, request.plane_bytes()?)?;
            return Ok(None);
        };
        // SAFETY: transport retains the mapped request and reply through completion.
        unsafe { self.execute_mapped_request(request, executor_id, exchange, slot, Some(mapped.hidden_payload)) }
    }

    pub fn execute_host_chunks<F>(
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
        "FITQ routed int8 prefill replies BF16 sums only (requested {output:?}{}); set EXL3_PREFILL=exact \
         for partial, compressed or FP32 Spark replies", if partial { ", partial" } else { "" });
    Ok(())
}

/// An SM121 FITQ WS A16 unit whose FC2 finalizes the top-k sum (#647) writes token sums in
/// the core and keeps no FC2 rows: partial and fused compressed replies are refused before
/// device work, like the A8 direct-reduce.
fn fused_sum_reply(output: ExpertV2Dtype, partial: bool) -> Result<()> {
    ensure!(!partial && !matches!(output, ExpertV2Dtype::Fp8E4m3Ue8m0K32 | ExpertV2Dtype::Nvfp4E2m1Fp8E4m3),
        "FITQ routed A16 prefill on this unit finalizes the top-k sum in FC2 and keeps no FC2 rows, so it \
         replies token sums only (requested {output:?}{}); leave SPARK_PREFILL_REPLY_FORMAT unset",
        if partial { ", partial" } else { "" });
    Ok(())
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod ling_hw_tests;
