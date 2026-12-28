//! Qwen4 MoE Spark ranks: the unit-major FP8 arena of the coordinator-selected layers,
//! bound to the linked role table by static rank geometry and served over the BF16
//! combined exchange. The routed inventory replaces the expert catalog.
use super::*;
use crate::shared::memory::weight_arena::ExpectedCoverage;
use crate::shared::experts::execution::timing::{PaceClock, PendingUnits, UnitPace};
use crate::shared::experts::execution::waves::{Arrival, Bypass, Wave, WaveStaging};
use crate::shared::experts::qwen4_moe::{ExpertSlot, Registry, ResidentExperts, SlotPlanes};
use crate::shared::memory::{device::{Allocation, Device, Event}, receipts::Inventory, LoadStream, Tag};
use cuteafd_ffi::{programs::Programs, CuteafdDeviceBuffer};
use cuteafd_loader_qwen4::{placement::families::qwen4::moe_experts::mount::ExpertSources, placement::families::qwen4::moe_experts::mount::SOURCE_STAGING_BYTES, placement::families::qwen4::moe_experts::mount::UNIT_STAGING_BYTES, placement::families::qwen4::moe_experts::ExpertArena, placement::families::qwen4::moe_experts::ExpertHome};
use cuteafd_transport::{ExpertProtocolV2DeviceResponseRef, ExpertProtocolV2ResponseRef, ExpertV2Dtype,
    EXPERT_PROTOCOL_V2_RESPONSE_HEADER_LEN};

/// Rows one linked Qwen4 MoE program launch accepts at most.
pub(super) const LAUNCH_ROWS: usize = cuteafd_loader_placement::serving_capacity::spark_waves::QWEN4_MOE_LAUNCH_ROWS as usize;
// The worker and the arena reject any geometry outside this linked program.
#[cfg(test)]
const GEOMETRY: cuteafd_core::ExpertGeometry = cuteafd_core::ExpertGeometry::QWEN4_MOE;
#[cfg(test)]
const ROW_BYTES: usize = GEOMETRY.row_bytes() as usize;

/// Maximum units one staged Qwen4 MoE prefill wave merges: `#844` merged waves
/// when `buffered_units > 1` and the merged segment fits in the bound program
/// capacity; otherwise per-slot copy-stream staging across all `buffered_units`.
pub(super) fn wave_max_units(extent: cuteafd_core::OwnerExtent) -> u32 {
    cuteafd_loader_placement::serving_capacity::spark_waves::qwen4_moe_wave_max_units(extent)
}

/// Shared BF16 wave staging layout for one Qwen4 MoE Spark execution owner.
pub(super) fn wave_layout(extent: cuteafd_core::OwnerExtent, geometry: cuteafd_core::ExpertGeometry)
    -> Result<cuteafd_core::spark_executions::WaveStagingLayout> {
    cuteafd_loader_placement::serving_capacity::spark_waves::qwen4_moe_wave_layout(extent, geometry)
}

/// Contiguous device gather/scatter planes for merged multi-unit waves (`#844`),
/// allocated only when a merged wave fits inside the bound program launch capacity.
pub(super) fn merged_io_bytes(extent: cuteafd_core::OwnerExtent, geometry: cuteafd_core::ExpertGeometry) -> Result<usize> {
    Ok(usize::try_from(cuteafd_loader_placement::serving_capacity::spark_waves::qwen4_moe_merged_io_bytes(extent, geometry)?)?)
}

/// The program capacity one execution owner binds: its own compiled export, at most one
/// launch. Each owner's capacity is static, so no live row count enters program selection
/// (decode and verify rows stay bitwise invariant), and `Decode(0)` sizes its scratch and
/// routes at its own 64 rows rather than at the prefill owner's capacity.
pub(super) fn owner_program_rows(extent: cuteafd_core::OwnerExtent) -> usize {
    (extent.compiled as usize).min(LAUNCH_ROWS)
}

/// Every owner capacity of this worker, ascending: the capacities its one resident set binds.
fn owner_capacities(config: &NativeExpertServiceConfig) -> Result<Vec<usize>> {
    let executions = &config.model_admission.as_ref()
        .context("Spark capacities require typed execution admission")?.executions;
    executions.validate()?;
    let capacities = executions.owners().map(owner_program_rows).collect::<std::collections::BTreeSet<_>>();
    ensure!(!capacities.is_empty(), "Qwen4 MoE Spark rank admits no execution owner");
    Ok(capacities.into_iter().collect())
}

/// The one target set of this Spark rank and the plan it was loaded from.
pub(in crate::shared::experts) struct Qwen4MoeWeights<'a> {
    resident: ResidentExperts<'a, 'a>,
    plan: ExpertArena,
    /// Delivered by the shared push rather than mounted.
    pushed: bool,
}

/// The coordinator's selection as this rank's arena: Spark ranks hold one contiguous
/// target range (the suffix past the onboarded prefix) and never the MTP layer.
fn rank_plan(sources: &ExpertSources, config: &NativeExpertServiceConfig) -> Result<ExpertArena> {
    let geometry = &sources.inventory().geometry;
    let layers = config.resident_layers(geometry.layers)?;
    let first = *layers.first().context("Qwen4 MoE Spark rank has no selected layers")?;
    let range = first..first + layers.len();
    ensure!(layers.iter().copied().eq(range.clone()), "Qwen4 MoE Spark ranks hold one contiguous target range");
    let mut plans = ExpertArena::assigned(geometry, ExpertHome::Spark { world: config.world, rank: config.rank },
        range, false)?;
    ensure!(plans.len() == 1, "Qwen4 MoE Spark rank plans one target set");
    plans.pop().context("Qwen4 MoE Spark target set missing")
}

/// Device scratch, stream-ordered device I/O and pinned route staging of one owner
/// without optional prefill wave-staging planes. `scratch` is the bound programs' scratch
/// at the owner's own `program_rows`.
fn owner_bytes(geometry: cuteafd_core::ExpertGeometry, capacity: usize, staging_rows: usize, scratch: usize, program_rows: usize)
    -> Result<(usize, usize, usize)> {
    let slot = SlotPlanes::received(scratch, program_rows)?.bytes()?;
    let route_row = geometry.topk as usize * (size_of::<i32>() + size_of::<f32>());
    let hidden = capacity.checked_mul(geometry.row_bytes() as usize).context("Qwen4 MoE input plane overflow")?;
    let routes = capacity.checked_mul(route_row).context("Qwen4 MoE route planes overflow")?;
    let io = hidden.checked_mul(2).and_then(|planes| planes.checked_add(routes))
        .context("Qwen4 MoE owner I/O overflow")?;
    let pinned = staging_rows.checked_mul(route_row).context("Qwen4 MoE route staging overflow")?;
    Ok((slot, io, pinned))
}

/// Complete owner accounting including `#844` copy-stream wave staging and merged I/O.
fn owner_bytes_for_extent(
    geometry: cuteafd_core::ExpertGeometry,
    capacity: usize,
    staging_rows: usize,
    extent: cuteafd_core::OwnerExtent,
    scratch: usize,
    program_rows: usize,
) -> Result<(usize, usize, usize)> {
    let (slot, base_io, base_pinned) = owner_bytes(geometry, capacity, staging_rows, scratch, program_rows)?;
    let waves = wave_layout(extent, geometry)?;
    let merged = merged_io_bytes(extent, geometry)?;
    let wave_io = usize::try_from(
        waves.plane_bytes
            .checked_add(waves.table_bytes)
            .context("Qwen4 MoE wave staging I/O overflow")?,
    )?;
    let io = base_io
        .checked_add(wave_io)
        .and_then(|bytes| bytes.checked_add(merged))
        .context("Qwen4 MoE owner I/O overflow")?;
    let pinned = base_pinned
        .checked_add(usize::try_from(waves.pinned_per_unit)?)
        .context("Qwen4 MoE owner pinned staging overflow")?;
    Ok((slot, io, pinned))
}

pub(super) fn load<'a>(
    library: &'a NativeLibrary,
    sources: &ExpertSources,
    config: &NativeExpertServiceConfig,
    linked: &'a Programs<'a>,
    push: Option<&mut std::net::TcpStream>,
) -> Result<(backend::Weights<'a>, usize)> {
    ensure!(cuteafd_core::expert_geometry() == cuteafd_core::ExpertGeometry::QWEN4_MOE,
        "Qwen4 MoE Spark rank needs the process Qwen4 MoE expert geometry");
    let plan = rank_plan(sources, config)?;
    let device = Device { library, id: library.cuda_get_device()? };
    let capacities = owner_capacities(config)?;
    let scratch = capacities.iter().map(|&rows| Ok((rows,
        ResidentExperts::scratch_bytes(device, &plan, Registry::Linked, linked, rows)?)))
        .collect::<Result<std::collections::BTreeMap<_, _>>>()?;
    let workspace = spark_execution_workspace(config, |capacity, _, staging_rows, extent| {
        let rows = owner_program_rows(extent);
        owner_bytes_for_extent(plan.geometry(), capacity as usize, staging_rows as usize, extent,
            *scratch.get(&rows).context("Qwen4 MoE owner capacity is not bound")?, rows)
    })?;
    let workspace = usize::try_from(workspace.total().context("Qwen4 MoE owner workspace overflow")?)?;
    let resident = plan.layout.bytes();
    let peak = spark_admission_budget(config, resident, 0, UNIT_STAGING_BYTES, SOURCE_STAGING_BYTES, workspace)?;
    let remaining = config.device_budget.checked_sub(resident).context("Qwen4 MoE arena exceeds the device budget")?;
    if let Some(stream) = push {
        if let Some(resident) = load_push(library, sources, config, &plan, linked, &capacities, &peak, stream)? {
            return Ok((backend::Weights::Qwen4Moe(Qwen4MoeWeights { resident, plan, pushed: true }), remaining));
        }
    }
    super::check_worker_peaks(config.rank, super::LoadPath::Mount, peak.load_peak, peak.serve_peak, config.device_budget)?;
    admit_worker_peak(library, config.rank, super::LoadPath::Mount, peak.load_peak, peak.serve_peak)?;
    tracing::info!(rank = config.rank, world = config.world, layers = plan.layers.len(), resident_bytes = resident,
        workspace_bytes = workspace, program_rows = ?capacities, "Qwen4 MoE Spark rank admitted before mount");
    let resident_set = ResidentExperts::mount(device, sources, &plan, Registry::Linked, linked, &capacities)?;
    Ok((backend::Weights::Qwen4Moe(Qwen4MoeWeights { resident: resident_set, plan, pushed: false }), remaining))
}

/// One first_unit lookup (i16 per expert), generated beside the delivered arena.
fn lookup_bytes(plan: &ExpertArena) -> usize {
    // Every rank plan has a nonempty target set and one i16 per global expert.
    std::mem::size_of_val(plan.layers[0].first_unit())
}

fn push_peak(resident: usize, headroom: usize, coverage: usize, lookup: usize) -> Result<usize> {
    super::push::load_peak(resident, 0, 0, headroom)?
        .checked_add(coverage).and_then(|bytes| bytes.checked_add(lookup))
        .context("Qwen4 MoE Spark receiver peak overflow")
}

/// Namespace-required push of this rank's arena, planned exactly as the coordinator plans
/// the group (`push_qwen4moe::RankPlan`). `None` when the snapshot is outside a SparkNest
/// namespace, or when the whole group drained before startup fails.
#[allow(clippy::too_many_arguments)]
fn load_push<'a>(library: &'a NativeLibrary, sources: &ExpertSources, config: &NativeExpertServiceConfig,
    plan: &ExpertArena, linked: &'a Programs<'a>, rows: &[usize], admitted: &super::SparkAdmissionBudget,
    stream: &mut std::net::TcpStream) -> Result<Option<ResidentExperts<'a, 'a>>> {
    use crate::shared::memory::push_qwen4moe::RankPlan;
    use cuteafd_ffi::push_ring::{DEFAULT_SLOTS, DEFAULT_SLOT_BYTES};
    let first = plan.layers.first().context("Qwen4 MoE Spark rank has no layers")?.map().layer;
    let layers = first..first + plan.layers.len();
    let Some(((pushed, expected), credentials)) = super::push::plan_offer(&config.snapshot, stream, |root, host| {
        let pushed = RankPlan::new(&sources.inventory().geometry, layers, config.world, config.rank)?;
        let checked = pushed.checked(sources, root, config.world, config.rank)?;
        ensure!(checked.plan.files.iter().all(|file| cuteafd_loader_placement::push_load::is_push_shard(&root.join(file))),
            "Qwen4 MoE push source is not a SparkNest shard");
        let expected = ExpectedCoverage::from_plan(&checked, u32::try_from(config.rank)?)?;
        drop(checked);
        let headroom = spark_runtime_headroom(config, plan.geometry(), pushed.layout.bytes())?;
        // Delivery validates nothing on the host: the lookups are generated, not received.
        let lookup = lookup_bytes(&pushed.arena);
        let peak = push_peak(pushed.layout.bytes(), headroom, expected.heap_bytes(), lookup)?;
        let live = super::push::live_load_peak(config.rank, peak, admitted.serve_peak_for(pushed.layout.bytes(), headroom)?,
            config.device_budget, expected.heap_bytes())?;
        let available = super::push::admit(library, config.rank, admitted, pushed.layout.bytes(), headroom, live)?;
        tracing::info!(rank = config.rank, resident_bytes = pushed.layout.bytes(),
            ring_bytes = DEFAULT_SLOTS * DEFAULT_SLOT_BYTES, headroom_bytes = headroom, load_peak_bytes = peak,
            coverage_bytes = expected.heap_bytes(), lookup_bytes = lookup, available_bytes = available, "Qwen4 MoE Spark push admitted");
        let offer = cuteafd_transport::worker_selection::push::Offer { rank: config.rank, host: host.into(),
            arena_bytes: pushed.layout.logical_bytes() as u64, placement: pushed.placement.clone() };
        Ok(((pushed, expected), offer))
    })? else { return Ok(None) };
    super::push::required_receive(receive(library, &pushed, expected, linked, rows, config.rank, stream, credentials))
}

#[allow(clippy::too_many_arguments)]
fn receive<'a>(library: &'a NativeLibrary, plan: &crate::shared::memory::push_qwen4moe::RankPlan,
    expected: ExpectedCoverage, linked: &'a Programs<'a>, rows: &[usize],
    rank_id: usize, stream: &mut std::net::TcpStream, credentials: cuteafd_loader_placement::push_load::Credentials) -> Result<Option<ResidentExperts<'a, 'a>>> {
    let cuteafd_loader_placement::push_load::Credentials { group, token, rank: member } = credentials;
    use crate::shared::memory::{push_consumer, weight_arena::LoadingArena, HostAllocation};
    use cuteafd_ffi::push_ring::{RegisteredRing, DEFAULT_SLOTS, DEFAULT_SLOT_BYTES};
    use cuteafd_transport::worker_selection::push;
    use std::os::fd::AsRawFd;
    tracing::info!(group, rank = rank_id, "Qwen4 MoE Spark push rank joining load group");
    let device = Device { library, id: library.cuda_get_device()? };
    let joined = (|| -> Result<_> {
        let arena = LoadingArena::new(device, plan.layout.clone(), expected,
            cuteafd_core::memory_layout::ArenaTag::experts("experts/spark-qwen4moe-push"))?;
        let ring = RegisteredRing::new(library, DEFAULT_SLOTS, DEFAULT_SLOT_BYTES, Tag::staging("experts/spark-push-ring"))?;
        let window = device.run(|| HostAllocation::new(library, lookup_bytes(&plan.arena), Tag::staging("qwen4moe/push/first_unit")))?;
        let rank = cuteafd_loader_placement::push_load::PushClient::default().join(cuteafd_loader_placement::push_load::JoinArgs {
            group, token, rank: member, ring_fd: ring.fd().as_raw_fd(),
            slots: u32::try_from(ring.slots())?, slot_bytes: u32::try_from(ring.slot_bytes())? })?;
        Ok((arena, ring, window, rank))
    })();
    push::joined_with(stream, joined.as_ref().map(|_| ()).map_err(|error| format!("{error:#}")))?;
    let candidate = joined.and_then(|(arena, ring, mut window, rank)| {
        let delivered = push_consumer::consume(device, arena, ring, rank, DEFAULT_SLOTS)?;
        ResidentExperts::adopt(delivered, &mut window, &plan.arena, Registry::Linked, linked, rows)
    });
    if let Err(error) = &candidate { tracing::warn!(group, rank = rank_id, error = %super::push::candidate_diagnostic(error), "Qwen4 MoE Spark push candidate rejected"); }
    if push::completed_with(stream, candidate.as_ref().map(|_| ()).map_err(|error| format!("{error:#}")))? {
        let resident = candidate?;
        tracing::info!(group, rank = rank_id, layers = plan.arena.layers.len(), "Qwen4 MoE Spark push committed");
        return Ok(Some(resident));
    }
    // Drop every rank-arena reference before the drained acknowledgment.
    drop(candidate);
    ensure!(!library.is_quarantined_after_failed_drain(), "failed push drain prevents safe startup cleanup");
    push::drained(stream)?;
    tracing::info!(group, rank = rank_id, "whole Qwen4 MoE Spark push group discarded before startup failure");
    Ok(None)
}

impl<'a> Qwen4MoeWeights<'a> {
    pub(super) fn geometry(&self) -> cuteafd_core::ExpertGeometry {
        self.plan.geometry()
    }

    pub(super) fn len(&self) -> usize {
        self.plan.layers.len()
    }

    pub(super) fn layer_ids(&self) -> Vec<usize> {
        self.resident.layers()
    }

    /// The loader's own transients: the push ring and lookup window, or the mount's pinned
    /// unit window and host source read bank.
    pub(super) fn load_inventory(&self) -> Vec<cuteafd_core::expert_geometry::SparkAllocationTerm> {
        let (terms, method) = if self.pushed {
            (vec![("pinned", "expert_load_staging",
                cuteafd_ffi::push_ring::DEFAULT_SLOTS * cuteafd_ffi::push_ring::DEFAULT_SLOT_BYTES + lookup_bytes(&self.plan))],
                "push receive ring and first_unit window; transient, not retained; allocation count not sampled")
        } else {
            (vec![("pinned", "expert_load_staging", UNIT_STAGING_BYTES), ("host", "expert_load_read_scratch", SOURCE_STAGING_BYTES)],
                "direct mount unit window and source bank; transient, not retained; allocation count not sampled")
        };
        terms.into_iter().map(|(space, scope, bytes)| cuteafd_core::expert_geometry::SparkAllocationTerm {
            space: space.into(), scope: scope.into(), tensor: None, format: Some("qwen4moe".into()),
            bytes: bytes as u64, allocations: 0, method: method.into(),
        }).collect()
    }

    /// Physical roots of the one arena, and each layer's sealed unit-map slice.
    pub(super) fn loaded_residency(&self, library: &NativeLibrary) -> Result<(u64, Vec<cuteafd_core::SparkSlice>)> {
        let physical = [library.cuda_get_device()?];
        let mut inventory = Inventory::new(
            cuteafd_loader_placement::placement::planner::CoordinatorDevices::new(&physical)?, "spark",
            cuteafd_loader_placement::placement::planner::Lifetime::RESIDENT,
            cuteafd_core::memory_layout::Category::Experts, "expert weights");
        self.resident.inventory(&mut inventory)?;
        let bytes = crate::shared::experts::weight_layout::backing_bytes(&inventory.receipts)?;
        ensure!(bytes >= self.plan.layout.bytes() as u64, "Spark physical roots undercount the Qwen4 MoE arena");
        let slices = self.plan.layers.iter().map(|layer| layer.spark_slice().map(Into::into).map_err(Into::into))
            .collect::<Result<Vec<_>>>()?;
        Ok((bytes, slices))
    }

    /// Every sealed endpoint must carry BF16 rows: the rank reply is the BF16 combined sum.
    pub(super) fn validate_ingress(model: &cuteafd_transport::worker_selection::ModelAdmission) -> Result<()> {
        ensure!(model.endpoints.iter().all(|endpoint| endpoint.ingress == cuteafd_core::SparkIngress::Bf16),
            "Qwen4 MoE Spark ranks require BF16 ingress on every endpoint");
        Ok(())
    }

    pub(super) fn worker<'w>(&'w self, library: &'a NativeLibrary, config: &NativeExpertServiceConfig,
        extent: cuteafd_core::OwnerExtent, remaining: usize) -> Result<Worker<'w, 'a>> {
        Worker::new(library, &self.resident, config, extent, remaining)
    }
}

/// One execution owner: its own compute and copy streams, unit fences, route staging,
/// `#844` prefill wave staging, device input/output planes, and a receiving slot over
/// the shared resident set. Streams are first so queued work drains before any plane
/// or the slot retires.
pub(in crate::shared::experts) struct Worker<'w, 'a> {
    stream: LoadStream<'a>,
    /// Dedicated copy stream so non-staged / decode mapped RDMA frames copy off the
    /// mapped ring into device memory rather than reading mapped host memory in FC1.
    copy_stream: LoadStream<'a>,
    hidden_copied: Event<'a>,
    hidden_consumed: Event<'a>,
    hidden_in_use: bool,
    pending: PendingUnits<'a>,
    clock: PaceClock<'a>,
    routes: super::routes::RouteStaging<'a>,
    waves: Option<WaveStaging<'a>>,
    staged_plane: Option<Allocation<'a>>,
    merged_hidden: Option<Allocation<'a>>,
    merged_output: Option<Allocation<'a>>,
    slot: ExpertSlot<'a>,
    /// Device-resident BF16 rows staged off mapped RDMA frames or host fallback.
    hidden: Allocation<'a>,
    ids: Allocation<'a>,
    weights: Allocation<'a>,
    /// The host fallback's result plane; mapped units write into their reply slot.
    output: Allocation<'a>,
    resident: &'w ResidentExperts<'a, 'a>,
    /// The resident set's ordered absolute layers, indexed by `bind_layer`.
    layers: Vec<usize>,
    library: &'a NativeLibrary,
    capacity: usize,
    layer_index: usize,
    layer: usize,
    executor_id: u64,
    deferred: bool,
}

impl Drop for Worker<'_, '_> {
    fn drop(&mut self) {
        crate::shared::decode_graph::fatal_drain(self.synchronize(), "Qwen4 MoE Spark worker");
    }
}

impl<'w, 'a> Worker<'w, 'a> {
    fn new(library: &'a NativeLibrary, resident: &'w ResidentExperts<'a, 'a>, config: &NativeExpertServiceConfig,
        extent: cuteafd_core::OwnerExtent, remaining: usize) -> Result<Self> {
        let executor_id = config.spark_world()?.topology().executor_id(config.rank)?;
        Self::with_executor_id(library, resident, extent, remaining, executor_id)
    }

    fn with_executor_id(library: &'a NativeLibrary, resident: &'w ResidentExperts<'a, 'a>,
        extent: cuteafd_core::OwnerExtent, remaining: usize, executor_id: u64) -> Result<Self> {
        let capacity = extent.capacity as usize;
        let geometry = resident.geometry();
        let slot = ExpertSlot::received(&[resident], owner_program_rows(extent))?;
        let (_, io, _) = owner_bytes(resident.geometry(), capacity, extent.staging_rows as usize, 0, slot.capacity())?;
        ensure!(slot.workspace_bytes().checked_add(io).is_some_and(|bytes| bytes <= remaining),
            "Qwen4 MoE owner workspace exceeds the device budget");
        let device = resident.device();
        let plane = |bytes, name| Allocation::new(device, bytes, Tag::workspace(name));
        Ok(Self {
            stream: LoadStream { library, raw: library.cuda_stream_create()? },
            copy_stream: LoadStream { library, raw: library.cuda_stream_create()? },
            hidden_copied: Event::new(device)?,
            hidden_consumed: Event::new(device)?,
            hidden_in_use: false,
            pending: PendingUnits::new(library, 1)?,
            clock: Default::default(),
            routes: super::routes::RouteStaging::new(library, 1, capacity)?,
            waves: None,
            staged_plane: None,
            merged_hidden: None,
            merged_output: None,
            slot,
            hidden: plane(capacity * geometry.row_bytes() as usize, "qwen4moe/spark/hidden")?,
            ids: plane(capacity * geometry.topk as usize * size_of::<i32>(), "qwen4moe/spark/ids")?,
            weights: plane(capacity * geometry.topk as usize * size_of::<f32>(), "qwen4moe/spark/weights_f32")?,
            output: plane(capacity * geometry.row_bytes() as usize, "qwen4moe/spark/output")?,
            resident,
            layers: resident.layers(),
            library,
            capacity,
            layer_index: 0,
            layer: 0,
            executor_id,
            deferred: false,
        })
    }

    pub(super) fn installed_grouping(&self, loaded: cuteafd_transport::worker_selection::WorkerSelection,
        rank: usize) -> Result<cuteafd_transport::worker_selection::InstalledExpertGrouping> {
        super::backend::conservative_grouping(loaded, rank, self.capacity, self.resident.layer_read_bytes())
    }

    /// Leave mapped requests queued at return; each reply waits for its own unit fence.
    pub(super) fn defer(&mut self, units: usize, staging_rows: usize, owner: cuteafd_core::ExecutionOwner) -> Result<()> {
        ensure!(self.pending.is_empty(), "cannot resize an active Qwen4 MoE queue");
        ensure!(staging_rows > 0 && staging_rows <= self.capacity, "Qwen4 MoE staging exceeds owner rows");
        self.pending = PendingUnits::with_clock(self.library, units, owner, self.clock.clone())?;
        self.routes.resize(self.library, units, staging_rows)?;
        self.deferred = true;
        Ok(())
    }

    /// Allocate per-slot copy-stream staging (and contiguous gather/scatter planes for
    /// `#844` multi-unit merging when `buffered_units > 1`) after `defer`.
    pub(super) fn prepare_waves(&mut self, extent: cuteafd_core::OwnerExtent) -> Result<()> {
        let row_bytes = self.resident.geometry().row_bytes() as usize;
        let layout = wave_layout(extent, self.resident.geometry())?;
        if layout.rows == 0 {
            return Ok(());
        }
        let device = self.resident.device();
        let plane = Allocation::new(
            device,
            usize::try_from(layout.plane_bytes)?,
            Tag::workspace("qwen4moe/spark/staged_units"),
        )?;
        let staging = WaveStaging::with_max_units(
            self.library,
            extent,
            plane.buffer,
            row_bytes,
            1,
            wave_max_units(extent),
        )?;
        if wave_max_units(extent) > 1 {
            let bytes = usize::try_from(layout.rows)?
                .checked_mul(row_bytes)
                .context("Qwen4 MoE merged wave plane overflow")?;
            self.merged_hidden = Some(Allocation::new(device, bytes, Tag::workspace("qwen4moe/spark/merged_hidden"))?);
            self.merged_output = Some(Allocation::new(device, bytes, Tag::workspace("qwen4moe/spark/merged_output"))?);
        }
        self.waves = staging;
        self.staged_plane = Some(plane);
        Ok(())
    }

    pub(super) fn has_staged(&self) -> bool {
        self.waves.as_ref().is_some_and(WaveStaging::has_staged)
    }

    pub(super) fn cancel_staged(&mut self, input_address: usize) -> Result<bool> {
        match &mut self.waves {
            Some(waves) => waves.cancel(&mut self.pending, input_address),
            None => Ok(false),
        }
    }

    pub(super) fn flush_staged(&mut self) -> Result<()> {
        self.dispatch_waves(None)?;
        Ok(())
    }

    fn stage(
        &mut self,
        request: &BackboneRequest<'_>,
        input: CuteafdDeviceBuffer,
        output: CuteafdDeviceBuffer,
        executor_id: u64,
    ) -> Result<bool> {
        if self.waves.is_none() {
            return Ok(false);
        }
        let bypass = if request.partial_plan()?.is_some() {
            Some(Bypass::PartialReply)
        } else if request.output_dtype() != ExpertV2Dtype::Bf16 {
            Some(Bypass::CompressedReply)
        } else {
            None
        };
        if let Some(reason) = bypass {
            self.flush_staged()?;
            self.waves.as_mut().unwrap().bypass(request.rows(), reason);
            return Ok(false);
        }
        self.dispatch_waves(Some(Arrival {
            request,
            input,
            output,
            layer: self.layer_index,
            executor_id,
        }))
    }

    fn dispatch_waves(&mut self, arrival: Option<Arrival<'_, '_>>) -> Result<bool> {
        let Some(waves) = &mut self.waves else { return Ok(false); };
        let (library, resident, layers, slot, stream) = (
            self.library,
            self.resident,
            &self.layers,
            &mut self.slot,
            self.stream.raw,
        );
        let (merged_hidden, merged_output) = (
            self.merged_hidden.as_ref().map(|a| a.buffer),
            self.merged_output.as_ref().map(|a| a.buffer),
        );
        let can_merge = merged_hidden.is_some() && merged_output.is_some();
        let mut launch = |wave: &Wave<'_>| -> Result<()> {
            let layer_id = *layers.get(wave.layer).context("staged Qwen4 MoE layer missing")?;
            let geometry = resident.geometry();
            let row_bytes = geometry.row_bytes() as usize;
            let routes_bytes = wave.rows.checked_mul(geometry.topk as usize * size_of::<i32>()).context("Qwen4 MoE wave route bytes overflow")?;
            let ids = CuteafdDeviceBuffer { bytes: routes_bytes, ..wave.ids };
            let weights = CuteafdDeviceBuffer { bytes: routes_bytes, ..wave.weights };
            if wave.segmented {
                let hidden_buf = merged_hidden.context("Qwen4 MoE merged input plane missing")?;
                let output_buf = merged_output.context("Qwen4 MoE merged output plane missing")?;
                let total_bytes = wave.rows.checked_mul(row_bytes).context("Qwen4 MoE merged rows overflow")?;
                ensure!(hidden_buf.bytes >= total_bytes && output_buf.bytes >= total_bytes,
                    "Qwen4 MoE merged wave exceeds admitted plane");
                let mut offset = 0usize;
                for unit in wave.members {
                    let bytes = (unit.identity.2 as usize) * row_bytes;
                    let dst = CuteafdDeviceBuffer {
                        ptr: hidden_buf.ptr.cast::<u8>().wrapping_add(offset).cast(),
                        bytes,
                        ..hidden_buf
                    };
                    // SAFETY: each member's staged device slice was copied off the mapped
                    // ring and synchronized by `WaveStaging::flush` before `launch`.
                    unsafe { library.copy_d2d_async(dst, unit.input, bytes, stream)?; }
                    offset += bytes;
                }
                let merged_x = CuteafdDeviceBuffer { bytes: total_bytes, ..hidden_buf };
                let merged_y = CuteafdDeviceBuffer { bytes: total_bytes, ..output_buf };
                // SAFETY: merged device planes, routes and resident weights outlive all member fences.
                unsafe {
                    slot.launch_received_rows(resident, layer_id, wave.rows, merged_x, ids, weights, merged_y, stream)?;
                }
                let mut offset = 0usize;
                for unit in wave.members {
                    let bytes = (unit.identity.2 as usize) * row_bytes;
                    let src = CuteafdDeviceBuffer {
                        ptr: output_buf.ptr.cast::<u8>().wrapping_add(offset).cast(),
                        bytes,
                        ..output_buf
                    };
                    // SAFETY: each member retains its mapped reply slot until its completion fence.
                    unsafe { library.copy_d2d_async(unit.output, src, bytes, stream)?; }
                    offset += bytes;
                }
            } else {
                // SAFETY: `wave.input` is the singleton's device-staged slice (never the
                // mapped RDMA ring), awaited by `WaveStaging::flush` via `cuda_stream_wait_event`.
                unsafe {
                    slot.launch_received_rows(resident, layer_id, wave.rows, wave.input, ids, weights, wave.output, stream)?;
                }
            }
            Ok(())
        };
        if let Some(arrival) = arrival {
            waves.stage_with_merge(arrival, &mut self.pending, &mut self.routes, stream, &mut launch, can_merge)
        } else {
            waves.flush(&mut self.pending, &self.routes, stream, &mut launch)?;
            Ok(false)
        }
    }

    pub(super) fn complete(&mut self) -> Result<Option<UnitPace>> {
        Ok(self.pending.pop()?.map(|(_, pace)| pace))
    }

    pub(super) fn unit_ready(&self) -> Result<bool> {
        self.pending.ready()
    }

    pub(super) fn synchronize(&self) -> Result<()> {
        // SAFETY: this owner retains its streams and every queued buffer.
        unsafe {
            self.library.cuda_stream_synchronize(self.copy_stream.raw)?;
            if let Some(waves) = &self.waves {
                self.library.cuda_stream_synchronize(waves.copy_stream())?;
            }
            self.library.cuda_stream_synchronize(self.stream.raw)
        }
    }

    pub(super) fn stream_idle(&self) -> Result<bool> {
        // SAFETY: the owned stream is live for the worker's lifetime.
        unsafe { self.library.cuda_stream_query(self.stream.raw) }
    }

    /// `index` is the position in the worker's ordered resident layers.
    pub(super) fn bind_layer(&mut self, index: usize) -> Result<()> {
        let layer = *self.layers.get(index).context("requested Qwen4 MoE layer is not resident")?;
        if self.layer_index != index || self.layer != layer {
            self.flush_staged()?;
        }
        self.layer_index = index;
        self.layer = layer;
        Ok(())
    }

    fn execute(&mut self, request: &BackboneRequest<'_>, executor_id: u64, exchange: &mut HostExpertExchange,
        destination: Option<CuteafdDeviceBuffer>, hidden_view: Option<CuteafdDeviceBuffer>) -> Result<CuteafdDeviceBuffer> {
        ensure!(request.layer() as usize == self.layer, "request does not match the bound Qwen4 MoE layer");
        ensure!(executor_id == self.executor_id, "Qwen4 MoE response executor identity mismatch");
        let rows = request.rows() as usize;
        ensure!(rows > 0 && rows <= self.capacity, "Qwen4 MoE request exceeds the owner capacity");
        request.require_input_dtype(ExpertV2Dtype::Bf16 as u32)?;
        let hidden_bytes = request.hidden().len();
        let bytes = request.plane_bytes()?;
        ensure!(rows.checked_mul(self.resident.geometry().row_bytes() as usize) == Some(hidden_bytes) && bytes == hidden_bytes, "Qwen4 MoE request planes differ from admitted BF16 hidden extent");
        if self.deferred {
            if let (Some(view), Some(output)) = (hidden_view.filter(|view| view.bytes >= hidden_bytes), destination) {
                if self.stage(request, CuteafdDeviceBuffer { bytes: hidden_bytes, ..view }, output, executor_id)? {
                    return Ok(output);
                }
            }
        }
        // Any non-staged or fallback unit (e.g. `Bypass::Extent` from `stage`,
        // unmapped input, or host reply) queues behind any staged predecessor on
        // this stream so `pending` preserves strict `OwnerQueues` FIFO order.
        self.flush_staged()?;
        let stage = self.pending.next_slot()?;
        self.routes.pack(stage, request)?;
        let stream = self.stream.raw;
        // SAFETY: the owner stream outlives every queued unit.
        unsafe { self.pending.arrive(stream)?; }
        let x = match hidden_view.filter(|view| view.bytes >= hidden_bytes) {
            // GB10 lacks GPUDirect RDMA: reading mapped RDMA frames in place makes FC1
            // 4.9x slower (docs/architecture/shared-engine.md). Always copy mapped
            // hidden rows into device memory on the dedicated copy stream first.
            // SAFETY: transport retains the mapped frame through this unit's fence;
            // `hidden_consumed` orders reuse of `self.hidden` after prior compute.
            Some(view) => unsafe {
                if self.hidden_in_use {
                    self.library.cuda_stream_wait_event(self.copy_stream.raw, self.hidden_consumed.raw)?;
                }
                self.library.copy_d2d_async(
                    self.hidden.buffer,
                    CuteafdDeviceBuffer { bytes: hidden_bytes, ..view },
                    hidden_bytes,
                    self.copy_stream.raw,
                )?;
                self.library.cuda_event_record(self.hidden_copied.raw, self.copy_stream.raw)?;
                self.library.cuda_stream_wait_event(stream, self.hidden_copied.raw)?;
                CuteafdDeviceBuffer { bytes: hidden_bytes, ..self.hidden.buffer }
            },
            None => {
                if self.hidden_in_use {
                    // SAFETY: `hidden_consumed` was recorded on `self.stream` after the
                    // previous consumer of `self.hidden`; blocking `copy_h2d` does not
                    // join nonblocking streams on its own.
                    unsafe { self.library.cuda_event_synchronize(self.hidden_consumed.raw)?; }
                    self.hidden_in_use = false;
                }
                self.library.copy_h2d(self.hidden.buffer, request.hidden())?;
                CuteafdDeviceBuffer { bytes: hidden_bytes, ..self.hidden.buffer }
            }
        };
        let output = destination.unwrap_or(self.output.buffer);
        let routes = rows.checked_mul(self.resident.geometry().topk as usize).context("Qwen4 MoE route count overflow")?;
        // SAFETY: the packed slot, route planes, inputs and output stay owned through the
        // unit fence; the slot validates every extent before narrowing and launching.
        unsafe {
            self.routes.upload(stage, 0, routes, self.ids.buffer, self.weights.buffer, stream)?;
            self.slot.launch_received(self.resident, request,
                x, CuteafdDeviceBuffer { bytes: routes * size_of::<i32>(), ..self.ids.buffer },
                CuteafdDeviceBuffer { bytes: routes * size_of::<f32>(), ..self.weights.buffer }, output, stream)?;
            self.library.cuda_event_record(self.hidden_consumed.raw, stream)?;
            self.hidden_in_use = true;
            if self.deferred && destination.is_some() {
                self.pending.record((request.request_id(), request.layer(), request.rows(), executor_id), stream)?;
                return Ok(output);
            }
        }
        self.synchronize()?;
        self.hidden_in_use = false;
        if destination.is_none() {
            ensure!(exchange.partials.len() >= bytes, "Qwen4 MoE host exchange is too small");
            self.stream.copy_d2h(&mut exchange.partials[..bytes], output)?;
        }
        Ok(output)
    }

    /// # Safety
    /// The transport exclusively owns a GPU-accessible send slot on this device and
    /// retains it through the response send completion.
    pub(super) unsafe fn execute_mapped_request(&mut self, request: &BackboneRequest<'_>, executor_id: u64,
        exchange: &mut HostExpertExchange, slot: CuteafdDeviceBuffer, hidden: Option<CuteafdDeviceBuffer>)
        -> Result<Option<ExpertProtocolV2DeviceResponseRef<'static>>> {
        let Some(output) = reply_plane(request, slot)? else { return Ok(None) };
        let response = request.response_device(executor_id, output)?;
        self.execute(request, executor_id, exchange, Some(output), hidden)?;
        Ok(Some(response))
    }

    /// # Safety
    /// The transport retains all mapped frames through this unit's completion and send.
    pub(super) unsafe fn execute_mapped_payload(&mut self, request: &BackboneRequest<'_>, executor_id: u64,
        exchange: &mut HostExpertExchange, mapped: cuteafd_transport::ProtocolV2RequestDevicePayload)
        -> Result<Option<ExpertProtocolV2DeviceResponseRef<'static>>> {
        let Some(slot) = mapped.response_slot else { return Ok(None) };
        // SAFETY: forwarded from this function's contract.
        unsafe { self.execute_mapped_request(request, executor_id, exchange, slot, Some(mapped.hidden_payload)) }
    }

    pub(super) fn execute_host_chunks<F>(&mut self, request: &BackboneRequest<'_>, executor_id: u64,
        exchange: &mut HostExpertExchange, row_indices: &mut [u32], max_frame_bytes: usize, mut sink: F) -> Result<()>
    where
        F: FnMut(ExpertProtocolV2ResponseRef<'_>) -> Result<()>,
    {
        let chunk_rows = request.response_chunk_rows(max_frame_bytes)?;
        ensure!(row_indices.len() >= chunk_rows as usize, "response row-index scratch is too short");
        self.execute(request, executor_id, exchange, None, None)?;
        let stride = self.resident.geometry().row_bytes() as usize;
        for start in (0..request.rows()).step_by(chunk_rows as usize) {
            let end = start.saturating_add(chunk_rows).min(request.rows());
            sink(request.response_chunk(executor_id, start,
                &exchange.partials[start as usize * stride..end as usize * stride], row_indices, max_frame_bytes)
                .context("Qwen4 MoE response chunk")?)?;
        }
        Ok(())
    }
}

/// The BF16 plane of a device reply inside its send slot, when the request permits one.
fn reply_plane(request: &BackboneRequest<'_>, slot: CuteafdDeviceBuffer) -> Result<Option<CuteafdDeviceBuffer>> {
    let prefix = EXPERT_PROTOCOL_V2_RESPONSE_HEADER_LEN;
    let bytes = request.plane_bytes()?;
    if !request.permits_device_response() || slot.bytes < prefix + bytes {
        return Ok(None);
    }
    ensure!(!slot.ptr.is_null(), "null Qwen4 MoE response slot");
    Ok(Some(CuteafdDeviceBuffer { ptr: slot.ptr.cast::<u8>().wrapping_add(prefix).cast(), bytes, ..slot }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn push_budget_counts_coverage_once_and_keeps_lookup_in_live_peak() -> Result<()> {
        use super::super::push::live_load_peak;
        let peak = push_peak(1000, 400, 50, 200)?;
        assert_eq!(peak, super::super::push::load_peak(1000, 0, 0, 400)? + 250);
        assert!(live_load_peak(0, peak, 1400, peak - 1, 50).is_err());
        assert_eq!(live_load_peak(0, peak, 1400, peak, 50)?, peak - 50);
        assert!(live_load_peak(0, peak, peak + 1, peak, 50).is_err());
        Ok(())
    }

    #[test]
    fn owner_workspace_charges_slot_planes_and_route_staging_once() -> Result<()> {
        let (slot, io, pinned) = owner_bytes(GEOMETRY, 8192, 2752, 1 << 20, LAUNCH_ROWS)?;
        assert_eq!(slot, (1 << 20) + LAUNCH_ROWS * 8 * 2);
        assert_eq!(io, 2 * 8192 * 2048 * 2 + 2 * 8192 * 8 * 4);
        assert_eq!(pinned, 2752 * 8 * 8);
        // The route destination is bounded by the wire route range, never the owner rows.
        assert!(owner_bytes(GEOMETRY, 64, 64, 0, 8193).is_err());
        assert!(owner_bytes(GEOMETRY, usize::MAX, 1, 0, 64).is_err());
        Ok(())
    }

    /// The Decode(0) leak: every owner binds its own compiled capacity, so the decode
    /// worker's retained slot is the 64-row scratch and routes the planner admitted, not the
    /// prefill export's (2048 rows: about 78 MiB more per rank).
    #[test]
    fn decode_owner_admits_exactly_the_slot_it_retains_on_a_spark_rank() -> Result<()> {
        use cuteafd_core::{ExecutionOwner, OwnerExtent};
        // SM121 u1 fixture scratch of the bound programs at each capacity.
        let scratch = std::collections::BTreeMap::from([(64usize, 2_572_880usize), (2048, 82_206_672), (4096, 164_409_296)]);
        let decode = OwnerExtent { owner: ExecutionOwner::Decode(0), capacity: 64, compiled: 64, staging_rows: 64,
            buffered_units: 1 };
        for (unit, waves) in [(2048u32, 1u8), (4096, 1), (2048, 4)] {
            let prefill = OwnerExtent { owner: ExecutionOwner::Prefill, capacity: unit * u32::from(waves),
                compiled: unit, staging_rows: unit, buffered_units: waves };
            assert_eq!(owner_program_rows(prefill), unit as usize);
            let rows = owner_program_rows(decode);
            assert_eq!(rows, 64);
            let (admitted, _, _) = owner_bytes_for_extent(GEOMETRY, 64, 64, decode, scratch[&rows], rows)?;
            // `ExpertSlot::received(&[resident], 64)` allocates exactly these planes.
            let retained = SlotPlanes::received(scratch[&rows], rows)?.bytes()?;
            assert_eq!(admitted, retained);
            assert_eq!(retained, 2_572_880 + cuteafd_loader_qwen4::placement::families::qwen4::moe_experts::mount::wire_route_bytes(64)?);
            let leaked = SlotPlanes::received(scratch[&(unit as usize)], unit as usize)?.bytes()? - retained;
            assert!(leaked > 70 << 20, "the prior binding retained {leaked} more bytes");
        }
        Ok(())
    }

    #[test]
    fn wave_staging_and_merged_io_accounting_cover_decode_wave1_and_multiwave() -> Result<()> {
        use cuteafd_core::{ExecutionOwner, OwnerExtent};
        let decode = OwnerExtent {
            owner: ExecutionOwner::Decode(0),
            capacity: 64,
            compiled: 64,
            staging_rows: 64,
            buffered_units: 1,
        };
        assert_eq!(wave_max_units(decode), 1);
        assert_eq!(wave_layout(decode, GEOMETRY)?, Default::default());
        assert_eq!(merged_io_bytes(decode, GEOMETRY)?, 0);
        assert_eq!(
            owner_bytes_for_extent(GEOMETRY, 64, 64, decode, 1 << 20, 64)?,
            owner_bytes(GEOMETRY, 64, 64, 1 << 20, 64)?
        );

        let wave1 = OwnerExtent {
            owner: ExecutionOwner::Prefill,
            capacity: 4096,
            compiled: 4096,
            staging_rows: 4096,
            buffered_units: 1,
        };
        assert_eq!(wave_max_units(wave1), 1);
        let l1 = wave_layout(wave1, GEOMETRY)?;
        assert_eq!(l1.rows, 4096);
        assert_eq!(l1.plane_bytes, (4096 * ROW_BYTES) as u64);
        assert_eq!(merged_io_bytes(wave1, GEOMETRY)?, 0);
        let (_, base_io1, base_pin1) = owner_bytes(GEOMETRY, 4096, 4096, 1 << 20, LAUNCH_ROWS)?;
        let (_, full_io1, full_pin1) = owner_bytes_for_extent(GEOMETRY, 4096, 4096, wave1, 1 << 20, LAUNCH_ROWS)?;
        assert_eq!(full_io1 - base_io1, (l1.plane_bytes + l1.table_bytes) as usize);
        assert_eq!(full_pin1 - base_pin1, l1.pinned_per_unit as usize);

        let wave2 = OwnerExtent {
            owner: ExecutionOwner::Prefill,
            capacity: 4096,
            compiled: 4096,
            staging_rows: 2048,
            buffered_units: 2,
        };
        assert_eq!(wave_max_units(wave2), cuteafd_core::spark_executions::MAX_MERGED_UNITS);
        let l2 = wave_layout(wave2, GEOMETRY)?;
        assert_eq!(l2.rows, 4096);
        assert_eq!(l2.plane_bytes, (2 * 2048 * ROW_BYTES) as u64);
        assert_eq!(merged_io_bytes(wave2, GEOMETRY)?, 2 * 4096 * ROW_BYTES);
        let (_, base_io2, base_pin2) = owner_bytes(GEOMETRY, 4096, 2048, 1 << 20, LAUNCH_ROWS)?;
        let (_, full_io2, full_pin2) = owner_bytes_for_extent(GEOMETRY, 4096, 2048, wave2, 1 << 20, LAUNCH_ROWS)?;
        assert_eq!(
            full_io2 - base_io2,
            (l2.plane_bytes + l2.table_bytes) as usize + 2 * 4096 * ROW_BYTES
        );
        assert_eq!(full_pin2 - base_pin2, l2.pinned_per_unit as usize);

        // Native 4x2048, 3x2752, and 2x4096 extents stage all buffered waves on copy_stream
        // without over-launching past the bound program capacity.
        for (unit, waves) in [(2048u32, 4u8), (2752, 3), (4096, 2)] {
            let native = OwnerExtent {
                owner: ExecutionOwner::Prefill,
                capacity: unit,
                compiled: unit,
                staging_rows: unit,
                buffered_units: waves,
            };
            assert_eq!(wave_max_units(native), 1);
            assert_eq!(merged_io_bytes(native, GEOMETRY)?, 0);
            let layout = wave_layout(native, GEOMETRY)?;
            assert_eq!(layout.rows, unit);
            assert_eq!(layout.plane_bytes, u64::from(waves) * u64::from(unit) * ROW_BYTES as u64);
            let (_, base_io, base_pin) = owner_bytes(GEOMETRY, unit as usize, unit as usize, 1 << 20, unit as usize)?;
            let (_, full_io, full_pin) = owner_bytes_for_extent(GEOMETRY, unit as usize, unit as usize, native, 1 << 20, unit as usize)?;
            assert_eq!(full_io - base_io, (layout.plane_bytes + layout.table_bytes) as usize);
            assert_eq!(full_pin - base_pin, layout.pinned_per_unit as usize);
        }
        Ok(())
    }

    #[test]
    fn gb10_mapped_ring_never_reads_in_place_and_backend_wires_wave_staging() {
        let source = include_str!("qwen4_moe.rs");
        let execute = source.split("    fn execute(").nth(1).unwrap().split("    /// # Safety").next().unwrap();
        // Never bypass copy-stream staging for aligned same-device mapped views (4.9x GB10 FC1 trap).
        assert!(!execute.contains("is_multiple_of(16)"), "in-place mapped-ring read must be removed");
        let stage_call = execute.find("self.stage(").expect("deferred prefill staging call");
        let flush_staged = execute.find("self.flush_staged()?").expect("fallback must flush staged waves");
        let next_slot = execute.find("self.pending.next_slot()?").expect("fallback slot reservation");
        let wait_consumed = execute.find("cuda_stream_wait_event(self.copy_stream.raw, self.hidden_consumed.raw)")
            .expect("copy_stream must wait for prior compute consumption before overwriting self.hidden");
        let copy = execute.find("self.library.copy_d2d_async(\n                    self.hidden.buffer")
            .expect("mapped hidden_view must copy into device memory on copy_stream");
        let copied = execute.find("cuda_event_record(self.hidden_copied.raw, self.copy_stream.raw)")
            .expect("copy_stream must record hidden_copied");
        let wait_copied = execute.find("cuda_stream_wait_event(stream, self.hidden_copied.raw)")
            .expect("compute stream must wait on hidden_copied");
        let launch = execute.find("self.slot.launch_received(").expect("launch_received");
        let consumed = execute.find("cuda_event_record(self.hidden_consumed.raw, stream)")
            .expect("compute stream must record hidden_consumed after launch");
        assert!(stage_call < flush_staged && flush_staged < next_slot && next_slot < wait_consumed
            && wait_consumed < copy && copy < copied && copied < wait_copied && wait_copied < launch
            && launch < consumed);

        let bind = source.split("    pub(super) fn bind_layer(").nth(1).unwrap().split("    fn execute(").next().unwrap();
        assert!(bind.contains("self.flush_staged()?"), "layer change must flush staged waves");

        let backend = include_str!("backend.rs");
        assert!(backend.contains("Self::Qwen4Moe(_) => true"));
        assert!(backend.contains("Self::Qwen4Moe(execution) => execution.prepare_waves(extent)"));
        assert!(backend.contains("Self::Qwen4Moe(execution) => execution.flush_staged()"));
        assert!(backend.contains("Self::Qwen4Moe(execution) => execution.has_staged()"));
        assert!(backend.contains("Self::Qwen4Moe(execution) => execution.cancel_staged(input_address)"));
    }

    #[test]
    fn fallback_flushes_staged_wave_before_next_slot_preserving_fifo() -> Result<()> {
        const CHILD: &str = "CUTEAFD_TEST_QWEN4_MOE_SERVICE_FIFO";
        if std::env::var_os(CHILD).is_none() {
            let test_name = format!(
                "{}::fallback_flushes_staged_wave_before_next_slot_preserving_fifo",
                module_path!().split_once("::").expect("crate-qualified module path").1
            );
            let output = std::process::Command::new(std::env::current_exe()?)
                .args(["--exact", &test_name, "--nocapture"])
                .env(CHILD, "1")
                .output()?;
            ensure!(
                output.status.success(),
                "Qwen4 MoE worker FIFO child failed ({}):\nstdout:\n{}\nstderr:\n{}",
                output.status,
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            return Ok(());
        }

        use crate::shared::memory::HostAllocation;
        use cuteafd_core::{ExecutionOwner, ExpertGeometry, OwnerExtent};
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        use cuteafd_transport::{
            expert::EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16, ExpertProtocolV2Request,
            ExpertProtocolV2RequestView, ExpertProtocolV2RouteEntry, ExpertProtocolV2RowDescriptor,
            ExpertV2SourceKind, ProtocolV2RequestDevicePayload,
        };

        cuteafd_core::set_expert_geometry(ExpertGeometry::QWEN4_MOE)
            .map_err(|prev| anyhow::anyhow!("Qwen4 MoE FIFO test requires clean geometry, found {prev:?}"))?;
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        library.cuda_set_device(0)?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        fixture.immediate_copies(&library)?;

        let record: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../cuteafd-ffi/tests/fixtures/qwen4moe_sm120_r64_u1_n205.json"
        ))?;
        let manifest = serde_json::json!({"programs": [record.clone()]});
        fixture.register_programs(&library, std::slice::from_ref(&record))?;
        const READY_MAGIC: u32 = 0x1166;
        fixture.register_reply(&library, 0, READY_MAGIC, b'M')?;
        let manifest_dir = tempfile::tempdir()?;
        let manifest_path = manifest_dir.path().join("PROGRAMS.json");
        std::fs::write(&manifest_path, serde_json::to_vec(&manifest)?)?;
        let programs = library.programs()?.with_manifest(&manifest_path)?;

        let device = Device { library: &library, id: 0 };
        let resident = ResidentExperts::test_resident_layer(device, &programs, 0, &[64], 1, 205, (1, 0))?;
        let extent = OwnerExtent {
            owner: ExecutionOwner::Prefill,
            capacity: 64,
            compiled: 64,
            staging_rows: 32,
            buffered_units: 2,
        };
        assert_eq!(wave_max_units(extent), cuteafd_core::spark_executions::MAX_MERGED_UNITS);
        let executor_id = 0x42u64;

        let build_request = |request_id: u64, rows: u32| -> Result<(HostAllocation<'_>, HostAllocation<'_>)> {
            let mut hidden = vec![0u8; rows as usize * ROW_BYTES];
            hidden[..4].copy_from_slice(&READY_MAGIC.to_le_bytes());
            let mut owned = ExpertProtocolV2Request::new(
                request_id,
                1,
                0,
                ExpertGeometry::QWEN4_MOE.hidden,
                ExpertV2Dtype::Bf16,
                (0..rows)
                    .map(|row| ExpertProtocolV2RowDescriptor {
                        row_id: u64::from(row),
                        source_kind: ExpertV2SourceKind::Prefill,
                        source_request_id: request_id,
                        token_position: u64::from(row),
                        route_offset: row * 8,
                        route_count: 8,
                    })
                    .collect(),
                (0..rows as usize * 8)
                    .map(|route| ExpertProtocolV2RouteEntry {
                        row_index: (route / 8) as u32,
                        expert_id: (route % 256) as u32,
                        gate_weight: 0.125,
                    })
                    .collect(),
                hidden,
            )?;
            owned.header.flags |= EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
            let encoded = owned.encode()?;
            let mut frame = HostAllocation::new(&library, encoded.len(), crate::shared::memory::TEST)?;
            frame.bytes_mut().copy_from_slice(&encoded);
            let reply = HostAllocation::new(
                &library,
                EXPERT_PROTOCOL_V2_RESPONSE_HEADER_LEN + rows as usize * ROW_BYTES,
                crate::shared::memory::TEST,
            )?;
            Ok((frame, reply))
        };

        let make_mapped = |frame: &HostAllocation<'_>, reply: &HostAllocation<'_>|
            -> Result<ProtocolV2RequestDevicePayload> {
            let view = ExpertProtocolV2RequestView::parse(frame.bytes())?;
            let frame_alias = library.cuda_host_buffer_device_alias(frame.buffer)?;
            let reply_alias = library.cuda_host_buffer_device_alias(reply.buffer)?;
            Ok(ProtocolV2RequestDevicePayload {
                hidden_payload: CuteafdDeviceBuffer {
                    ptr: view.hidden_payload().as_ptr().cast_mut().cast(),
                    bytes: view.hidden_payload().len(),
                    ..frame_alias
                },
                execution_lane: 0,
                response_slot: Some(reply_alias),
            })
        };

        let mut exchange = HostExpertExchange::new(64)?;

        // 1) Staged wave (16 rows) followed by `Bypass::Extent` fallback (48 rows > staging_rows=32):
        //    the staged wave MUST flush and launch BEFORE the fallback request copies/launches,
        //    preserving strict `OwnerQueues` FIFO completion order [101, 102].
        {
            let mut worker = Worker::with_executor_id(&library, &resident, extent, 1 << 28, executor_id)?;
            // The retained slot is the owner's admitted slot (no result plane on a receiving slot).
            let rows = owner_program_rows(extent);
            assert_eq!(worker.slot.workspace_bytes(),
                owner_bytes(GEOMETRY, extent.capacity as usize, extent.staging_rows as usize, resident.bound_scratch(rows)?, rows)?.0);
            worker.defer(2, 64, ExecutionOwner::Prefill)?;
            worker.prepare_waves(extent)?;
            worker.bind_layer(0)?;

            let (frame_a, reply_a) = build_request(101, 16)?;
            let (frame_b, reply_b) = build_request(102, 48)?;
            let req_a = BackboneRequest::parse(frame_a.bytes(), 64)?;
            let req_b = BackboneRequest::parse(frame_b.bytes(), 64)?;
            let mapped_a = make_mapped(&frame_a, &reply_a)?;
            let mapped_b = make_mapped(&frame_b, &reply_b)?;

            // SAFETY: frames and replies outlive every stream launch and pop below.
            unsafe {
                worker.execute_mapped_payload(&req_a, executor_id, &mut exchange, mapped_a)?
                    .context("staged request A rejected")?;
            }
            assert!(worker.has_staged(), "unit A should remain staged waiting to merge");
            assert_eq!(worker.waves.as_ref().unwrap().flushes, 0);
            assert_eq!(worker.pending.len(), 0);

            let events_before_b = fixture.events()?;
            assert_eq!(events_before_b.matches('M').count(), 0, "staged unit A must not have launched yet");

            // SAFETY: frames and replies outlive every stream launch and pop below.
            unsafe {
                worker.execute_mapped_payload(&req_b, executor_id, &mut exchange, mapped_b)?
                    .context("fallback request B rejected")?;
            }
            assert!(!worker.has_staged(), "Bypass::Extent fallback must flush staged unit A first");
            assert_eq!(worker.waves.as_ref().unwrap().flushes, 1);
            assert_eq!(worker.waves.as_ref().unwrap().bypassed, 1);
            assert_eq!(worker.pending.len(), 2);

            let events_b = &fixture.events()?[events_before_b.len()..];
            let first_launch = events_b.find('M').context("staged wave A did not launch")?;
            let fallback_copy = events_b.find('C').context("fallback unit B did not copy to device")?;
            let second_launch = events_b.rfind('M').context("fallback unit B did not launch")?;
            assert_eq!(events_b.matches('M').count(), 2);
            assert!(
                first_launch < fallback_copy && fallback_copy < second_launch,
                "staged wave A must launch before fallback B copies/launches; events={events_b}"
            );

            worker.synchronize()?;
            let (first_id, _) = worker.pending.pop()?.context("missing first FIFO completion")?;
            let (second_id, _) = worker.pending.pop()?.context("missing second FIFO completion")?;
            assert_eq!(first_id, (101, 0, 16, executor_id), "staged unit A must complete first (FIFO)");
            assert_eq!(second_id, (102, 0, 48, executor_id), "fallback unit B must complete second (FIFO)");
            assert!(worker.pending.is_empty());
        }

        // 2) Production `defer(buffered_units, extent.staging_rows, Prefill)` setup: verify ALL
        //    remaining non-staged / fallback transitions flush staged waves before `next_slot()`:
        //    (a) `Bypass::Extent` even when oversized routes fail `routes.pack`
        //    (b) `execute_mapped_request(..., hidden = None)`
        //    (c) truncated `hidden_view` (`view.bytes < hidden_bytes`)
        //    (d) `execute_host_chunks` (`destination = None, hidden_view = None`)
        {
            let mut worker = Worker::with_executor_id(&library, &resident, extent, 1 << 28, executor_id)?;
            worker.defer(2, extent.staging_rows as usize, ExecutionOwner::Prefill)?;
            worker.prepare_waves(extent)?;
            worker.bind_layer(0)?;

            // (a) `Bypass::Extent` with `routes` sized to `staging_rows=32`: A still flushes before pack errors.
            let (frame_a, reply_a) = build_request(151, 16)?;
            let (frame_big, reply_big) = build_request(152, 48)?;
            let req_a = BackboneRequest::parse(frame_a.bytes(), 64)?;
            let req_big = BackboneRequest::parse(frame_big.bytes(), 64)?;
            let mapped_a = make_mapped(&frame_a, &reply_a)?;
            let mapped_big = make_mapped(&frame_big, &reply_big)?;
            // SAFETY: buffers outlive synchronize + pop below.
            unsafe {
                worker.execute_mapped_payload(&req_a, executor_id, &mut exchange, mapped_a)?
                    .context("staged request 151 rejected")?;
                assert!(worker.has_staged());
                assert!(worker.execute_mapped_payload(&req_big, executor_id, &mut exchange, mapped_big).is_err());
            }
            assert!(!worker.has_staged(), "staged wave must already be flushed before routes.pack fails");
            assert_eq!(worker.waves.as_ref().unwrap().flushes, 1);
            assert_eq!(worker.waves.as_ref().unwrap().bypassed, 1);
            worker.synchronize()?;
            assert_eq!(worker.pending.pop()?.unwrap().0, (151, 0, 16, executor_id));
            assert!(worker.pending.is_empty());

            // (b) Mapped reply with `hidden = None` (skips `stage`).
            let (frame_c, reply_c) = build_request(201, 16)?;
            let (frame_d, reply_d) = build_request(202, 16)?;
            let req_c = BackboneRequest::parse(frame_c.bytes(), 64)?;
            let req_d = BackboneRequest::parse(frame_d.bytes(), 64)?;
            let mapped_c = make_mapped(&frame_c, &reply_c)?;
            let slot_d = library.cuda_host_buffer_device_alias(reply_d.buffer)?;
            // SAFETY: buffers outlive synchronize + pop below.
            unsafe {
                worker.execute_mapped_payload(&req_c, executor_id, &mut exchange, mapped_c)?
                    .context("staged request 201 rejected")?;
                assert!(worker.has_staged());
                worker.execute_mapped_request(&req_d, executor_id, &mut exchange, slot_d, None)?
                    .context("unmapped-input request 202 rejected")?;
            }
            assert!(!worker.has_staged(), "unmapped-input request must flush staged wave first");
            assert_eq!(worker.waves.as_ref().unwrap().flushes, 2);
            worker.synchronize()?;
            assert_eq!(worker.pending.pop()?.unwrap().0, (201, 0, 16, executor_id));
            assert_eq!(worker.pending.pop()?.unwrap().0, (202, 0, 16, executor_id));
            assert!(worker.pending.is_empty());

            // (c) Truncated `hidden_view` (`bytes < hidden_bytes`, fails filter and skips `stage`).
            let (frame_e, reply_e) = build_request(301, 16)?;
            let (frame_f, reply_f) = build_request(302, 16)?;
            let req_e = BackboneRequest::parse(frame_e.bytes(), 64)?;
            let req_f = BackboneRequest::parse(frame_f.bytes(), 64)?;
            let mapped_e = make_mapped(&frame_e, &reply_e)?;
            let mut mapped_f = make_mapped(&frame_f, &reply_f)?;
            mapped_f.hidden_payload.bytes -= 16;
            // SAFETY: buffers outlive synchronize + pop below.
            unsafe {
                worker.execute_mapped_payload(&req_e, executor_id, &mut exchange, mapped_e)?
                    .context("staged request 301 rejected")?;
                assert!(worker.has_staged());
                worker.execute_mapped_payload(&req_f, executor_id, &mut exchange, mapped_f)?
                    .context("short-view fallback request 302 rejected")?;
            }
            assert!(!worker.has_staged(), "short-view fallback must flush staged wave first");
            assert_eq!(worker.waves.as_ref().unwrap().flushes, 3);
            worker.synchronize()?;
            assert_eq!(worker.pending.pop()?.unwrap().0, (301, 0, 16, executor_id));
            assert_eq!(worker.pending.pop()?.unwrap().0, (302, 0, 16, executor_id));
            assert!(worker.pending.is_empty());

            // (d) Host-chunks fallback (`destination = None, hidden_view = None`).
            let (frame_g, reply_g) = build_request(401, 16)?;
            let (frame_h, _) = build_request(402, 8)?;
            let req_g = BackboneRequest::parse(frame_g.bytes(), 64)?;
            let req_h = BackboneRequest::parse(frame_h.bytes(), 64)?;
            let mapped_g = make_mapped(&frame_g, &reply_g)?;
            // SAFETY: buffers outlive synchronize + pop below.
            unsafe {
                worker.execute_mapped_payload(&req_g, executor_id, &mut exchange, mapped_g)?
                    .context("staged request 401 rejected")?;
            }
            assert!(worker.has_staged());
            let mut row_indices = vec![0u32; 64];
            let mut chunks = 0usize;
            worker.execute_host_chunks(&req_h, executor_id, &mut exchange, &mut row_indices, 1 << 20, |_| {
                chunks += 1;
                Ok(())
            })?;
            assert!(chunks > 0);
            assert!(!worker.has_staged(), "host-chunks fallback must flush staged wave first");
            assert_eq!(worker.waves.as_ref().unwrap().flushes, 4);
            assert_eq!(worker.pending.pop()?.unwrap().0, (401, 0, 16, executor_id));
            assert!(worker.pending.is_empty());
        }

        Ok(())
    }
}
