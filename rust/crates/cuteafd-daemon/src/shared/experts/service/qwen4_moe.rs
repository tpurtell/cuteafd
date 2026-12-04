//! Qwen4 MoE Spark ranks: the unit-major FP8 arena of the coordinator-selected layers,
//! bound to the linked role table by static rank geometry and served over the BF16
//! combined exchange. The routed inventory replaces the expert catalog.
use super::*;
use crate::shared::experts::execution::timing::{PaceClock, PendingUnits, UnitPace};
use crate::shared::experts::qwen4_moe::{ExpertSlot, Registry, ResidentExperts};
use crate::shared::memory::{device::{Allocation, Device}, receipts::Inventory, LoadStream, Tag};
use cuteafd_ffi::{programs::Programs, CuteafdDeviceBuffer};
use cuteafd_loader::placement::families::qwen4::moe_experts::{
    mount::{ExpertSources, SOURCE_STAGING_BYTES, UNIT_STAGING_BYTES},
    ExpertArena, ExpertHome,
};
use cuteafd_transport::{ExpertProtocolV2DeviceResponseRef, ExpertProtocolV2ResponseRef, ExpertV2Dtype,
    EXPERT_PROTOCOL_V2_RESPONSE_HEADER_LEN};

/// Rows one linked Qwen4 MoE program launch accepts at most.
pub(super) const LAUNCH_ROWS: usize = 4096;

/// The program capacity every owner of this worker binds: one static capacity, so no live
/// row count enters program selection (decode and verify rows stay bitwise invariant).
fn program_rows(config: &NativeExpertServiceConfig) -> Result<usize> {
    Ok(usize::try_from(config.compiled_capacity()?)?.min(LAUNCH_ROWS))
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

/// Device scratch, stream-ordered device I/O and pinned route staging of one owner.
fn owner_bytes(capacity: usize, staging_rows: usize, scratch: usize, program_rows: usize)
    -> Result<(usize, usize, usize)> {
    let slot = ExpertSlot::received_bytes(scratch, program_rows)?;
    let hidden = capacity.checked_mul(2048 * 2).context("Qwen4 MoE input plane overflow")?;
    let routes = capacity.checked_mul(8 * 4 * 2).context("Qwen4 MoE route planes overflow")?;
    let io = hidden.checked_mul(2).and_then(|planes| planes.checked_add(routes))
        .context("Qwen4 MoE owner I/O overflow")?;
    let pinned = staging_rows.checked_mul(8 * 8).context("Qwen4 MoE route staging overflow")?;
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
    let rows = program_rows(config)?;
    let scratch = ResidentExperts::scratch_bytes(device, &plan, Registry::Linked, linked, rows)?;
    let workspace = spark_execution_workspace(config, |capacity, _, staging_rows, _| {
        owner_bytes(capacity as usize, staging_rows as usize, scratch, rows)
    })?;
    let workspace = usize::try_from(workspace.total().context("Qwen4 MoE owner workspace overflow")?)?;
    let resident = plan.layout.bytes();
    let peak = spark_admission_budget(config, resident, 0, UNIT_STAGING_BYTES, SOURCE_STAGING_BYTES, workspace)?;
    ensure!(peak.load_peak <= config.device_budget && peak.serve_peak <= config.device_budget,
        "Qwen4 MoE Spark arena and workspace exceed the device budget: load {} serve {} budget {}",
        peak.load_peak, peak.serve_peak, config.device_budget);
    let remaining = config.device_budget.checked_sub(resident).context("Qwen4 MoE arena exceeds the device budget")?;
    if let Some(stream) = push {
        if let Some(resident) = load_push(library, sources, config, &plan, linked, rows, stream)? {
            return Ok((backend::Weights::Qwen4Moe(Qwen4MoeWeights { resident, plan, pushed: true }), remaining));
        }
    }
    admit_worker_peak(library, config.rank, peak.load_peak, peak.serve_peak)?;
    tracing::info!(rank = config.rank, world = config.world, layers = plan.layers.len(), resident_bytes = resident,
        workspace_bytes = workspace, program_rows = rows, "Qwen4 MoE Spark rank admitted before mount");
    let resident_set = ResidentExperts::mount(device, sources, &plan, Registry::Linked, linked, rows)?;
    Ok((backend::Weights::Qwen4Moe(Qwen4MoeWeights { resident: resident_set, plan, pushed: false }), remaining))
}

/// One first_unit lookup (i16 per expert), generated beside the delivered arena.
const LOOKUP_BYTES: usize = 256 * std::mem::size_of::<i16>();

/// Namespace-required push of this rank's arena, planned exactly as the coordinator plans
/// the group (`push_qwen4moe::RankPlan`). `None` when the snapshot is outside a SparkNest
/// namespace, or when the whole group drained before startup fails.
fn load_push<'a>(library: &'a NativeLibrary, sources: &ExpertSources, config: &NativeExpertServiceConfig,
    plan: &ExpertArena, linked: &'a Programs<'a>, rows: usize, stream: &mut std::net::TcpStream)
    -> Result<Option<ResidentExperts<'a, 'a>>> {
    use crate::shared::memory::push_qwen4moe::RankPlan;
    use cuteafd_ffi::push_ring::{DEFAULT_SLOTS, DEFAULT_SLOT_BYTES};
    let first = plan.layers.first().context("Qwen4 MoE Spark rank has no layers")?.map().layer;
    let layers = first..first + plan.layers.len();
    let Some(((pushed, checked), (group, token))) = super::push::plan_offer(&config.snapshot, stream, |root, host| {
        let pushed = RankPlan::new(&sources.inventory().geometry, layers, config.world, config.rank)?;
        let checked = pushed.checked(sources, root, config.world, config.rank)?;
        ensure!(checked.plan.files.iter().all(|file| cuteafd_loader::push_load::is_push_shard(&root.join(file))),
            "Qwen4 MoE push source is not a SparkNest shard");
        let available = library.cuda_allocatable_memory_info()
            .context("query Spark push allocatable memory for admission")?.0;
        let headroom = spark_runtime_headroom(config, cuteafd_core::expert_geometry(), pushed.layout.bytes())?;
        // Delivery validates nothing on the host: the lookups are generated, not received.
        let peak = super::push::admit_peak(pushed.layout.bytes(), 0, 0, headroom, available)?;
        tracing::info!(rank = config.rank, resident_bytes = pushed.layout.bytes(),
            ring_bytes = DEFAULT_SLOTS * DEFAULT_SLOT_BYTES, headroom_bytes = headroom, load_peak_bytes = peak,
            available_bytes = available, "Qwen4 MoE Spark push admitted");
        let offer = cuteafd_transport::worker_selection::push::Offer { rank: config.rank, host: host.into(),
            arena_bytes: pushed.layout.logical_bytes() as u64, placement: pushed.placement.clone() };
        Ok(((pushed, checked), offer))
    })? else { return Ok(None) };
    super::push::required_receive(receive(library, &pushed, &checked, linked, rows, config.rank, stream, group, token))
}

#[allow(clippy::too_many_arguments)]
fn receive<'a>(library: &'a NativeLibrary, plan: &crate::shared::memory::push_qwen4moe::RankPlan,
    checked: &cuteafd_loader::push_load::builder::CheckedPlan, linked: &'a Programs<'a>, rows: usize,
    rank_id: usize, stream: &mut std::net::TcpStream, group: u64, token: u64) -> Result<Option<ResidentExperts<'a, 'a>>> {
    use crate::shared::memory::{push_consumer, weight_arena::{ExpectedCoverage, LoadingArena}, HostAllocation};
    use cuteafd_ffi::push_ring::{RegisteredRing, DEFAULT_SLOTS, DEFAULT_SLOT_BYTES};
    use cuteafd_transport::worker_selection::push;
    use std::os::fd::AsRawFd;
    tracing::info!(group, rank = rank_id, "Qwen4 MoE Spark push rank joining load group");
    let device = Device { library, id: library.cuda_get_device()? };
    let joined = (|| -> Result<_> {
        let expected = ExpectedCoverage::from_plan(checked, u32::try_from(rank_id)?)?;
        let arena = LoadingArena::new(device, plan.layout.clone(), expected,
            cuteafd_core::memory_layout::ArenaTag::experts("qwen4moe/spark-push"))?;
        let ring = RegisteredRing::new(library, DEFAULT_SLOTS, DEFAULT_SLOT_BYTES, Tag::staging("experts/spark-push-ring"))?;
        let window = device.run(|| HostAllocation::new(library, LOOKUP_BYTES, Tag::staging("qwen4moe/push/first_unit")))?;
        let rank = cuteafd_loader::push_load::PushClient::default().join(cuteafd_loader::push_load::JoinArgs {
            group, token, rank: u32::try_from(rank_id)?, ring_fd: ring.fd().as_raw_fd(),
            slots: u32::try_from(ring.slots())?, slot_bytes: u32::try_from(ring.slot_bytes())? })?;
        Ok((arena, ring, window, rank))
    })();
    push::joined_with(stream, joined.as_ref().map(|_| ()).map_err(|error| format!("{error:#}")))?;
    let candidate = joined.and_then(|(arena, ring, mut window, rank)| {
        let delivered = push_consumer::consume(device, arena, ring, rank, DEFAULT_SLOTS)?;
        ResidentExperts::adopt(delivered, &mut window, &plan.arena, Registry::Linked, linked, rows)
    });
    if let Err(error) = &candidate { tracing::warn!(group, rank = rank_id, %error, "Qwen4 MoE Spark push candidate rejected"); }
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
                cuteafd_ffi::push_ring::DEFAULT_SLOTS * cuteafd_ffi::push_ring::DEFAULT_SLOT_BYTES + LOOKUP_BYTES)],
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
            cuteafd_loader::placement::planner::CoordinatorDevices::new(&physical)?, "spark",
            cuteafd_loader::placement::planner::Lifetime::RESIDENT,
            cuteafd_core::memory_layout::Category::Experts, "expert weights");
        self.resident.inventory(&mut inventory)?;
        let bytes = crate::shared::experts::weight_layout::backing_bytes(&inventory.receipts)?;
        ensure!(bytes >= self.plan.layout.bytes() as u64, "Spark physical roots undercount the Qwen4 MoE arena");
        let slices = self.plan.layers.iter().map(|layer| layer.spark_slice().map_err(Into::into))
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

/// One execution owner: its own stream, unit fences, route staging, input and fallback
/// planes, and a receiving slot over the shared resident set. The stream is the first
/// field so queued work drains before any plane or the slot retires.
pub(in crate::shared::experts) struct Worker<'w, 'a> {
    stream: LoadStream<'a>,
    pending: PendingUnits<'a>,
    clock: PaceClock<'a>,
    routes: super::routes::RouteStaging<'a>,
    slot: ExpertSlot<'a>,
    /// BF16 rows of a request whose mapped view cannot be read in place.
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
        let capacity = extent.capacity as usize;
        let slot = ExpertSlot::received(&[resident])?;
        let (_, io, _) = owner_bytes(capacity, extent.staging_rows as usize, 0, slot.capacity())?;
        ensure!(slot.workspace_bytes().checked_add(io).is_some_and(|bytes| bytes <= remaining),
            "Qwen4 MoE owner workspace exceeds the device budget");
        let device = resident.device();
        let plane = |bytes, name| Allocation::new(device, bytes, Tag::workspace(name));
        let executor_id = config.spark_world()?.topology().executor_id(config.rank)?;
        Ok(Self {
            stream: LoadStream { library, raw: library.cuda_stream_create()? },
            pending: PendingUnits::new(library, 1)?,
            clock: Default::default(),
            routes: super::routes::RouteStaging::new(library, 1, capacity)?,
            slot,
            hidden: plane(capacity * 2048 * 2, "qwen4moe/spark/hidden")?,
            ids: plane(capacity * 8 * 4, "qwen4moe/spark/ids")?,
            weights: plane(capacity * 8 * 4, "qwen4moe/spark/weights_f32")?,
            output: plane(capacity * 2048 * 2, "qwen4moe/spark/output")?,
            resident,
            layers: resident.layers(),
            library,
            capacity,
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

    pub(super) fn complete(&mut self) -> Result<Option<UnitPace>> {
        Ok(self.pending.pop()?.map(|(_, pace)| pace))
    }

    pub(super) fn unit_ready(&self) -> Result<bool> {
        self.pending.ready()
    }

    pub(super) fn synchronize(&self) -> Result<()> {
        // SAFETY: this owner retains its stream and every queued buffer.
        unsafe { self.library.cuda_stream_synchronize(self.stream.raw) }
    }

    pub(super) fn stream_idle(&self) -> Result<bool> {
        // SAFETY: the owned stream is live for the worker's lifetime.
        unsafe { self.library.cuda_stream_query(self.stream.raw) }
    }

    /// `index` is the position in the worker's ordered resident layers.
    pub(super) fn bind_layer(&mut self, index: usize) -> Result<()> {
        self.layer = *self.layers.get(index).context("requested Qwen4 MoE layer is not resident")?;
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
        ensure!(hidden_bytes == rows * 2048 * 2 && bytes == hidden_bytes, "Qwen4 MoE request planes differ from H2048 BF16");
        let stage = self.pending.next_slot()?;
        self.routes.pack(stage, request)?;
        let stream = self.stream.raw;
        // SAFETY: the owner stream outlives every queued unit.
        unsafe { self.pending.arrive(stream)?; }
        let device = self.hidden.buffer.device_id;
        let x = match hidden_view.filter(|view| view.bytes >= hidden_bytes) {
            // The transport retains the mapped frame until this unit's fence, so an aligned
            // same-device view is read where it landed.
            Some(view) if (view.ptr as usize).is_multiple_of(16) && view.device_id == device =>
                CuteafdDeviceBuffer { bytes: hidden_bytes, ..view },
            // SAFETY: device-visible request storage retained by the transport through this unit.
            Some(view) => unsafe {
                self.library.copy_d2d_async(self.hidden.buffer, CuteafdDeviceBuffer { bytes: hidden_bytes, ..view },
                    hidden_bytes, stream)?;
                CuteafdDeviceBuffer { bytes: hidden_bytes, ..self.hidden.buffer }
            },
            None => {
                self.library.copy_h2d(self.hidden.buffer, request.hidden())?;
                CuteafdDeviceBuffer { bytes: hidden_bytes, ..self.hidden.buffer }
            }
        };
        let output = destination.unwrap_or(self.output.buffer);
        let routes = rows * 8;
        // SAFETY: the packed slot, route planes, inputs and output stay owned through the
        // unit fence; the slot validates every extent before narrowing and launching.
        unsafe {
            self.routes.upload(stage, 0, routes, self.ids.buffer, self.weights.buffer, stream)?;
            self.slot.launch_received(self.resident, request,
                x, CuteafdDeviceBuffer { bytes: routes * 4, ..self.ids.buffer },
                CuteafdDeviceBuffer { bytes: routes * 4, ..self.weights.buffer }, output, stream)?;
            if self.deferred && destination.is_some() {
                self.pending.record((request.request_id(), request.layer(), request.rows(), executor_id), stream)?;
                return Ok(output);
            }
        }
        self.synchronize()?;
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
        let stride = cuteafd_core::expert_geometry().row_bytes() as usize;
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
    fn owner_workspace_charges_slot_planes_and_route_staging_once() -> Result<()> {
        let (slot, io, pinned) = owner_bytes(8192, 2752, 1 << 20, LAUNCH_ROWS)?;
        assert_eq!(slot, (1 << 20) + LAUNCH_ROWS * 8 * 2);
        assert_eq!(io, 2 * 8192 * 2048 * 2 + 2 * 8192 * 8 * 4);
        assert_eq!(pinned, 2752 * 8 * 8);
        // The route destination is bounded by the wire route range, never the owner rows.
        assert!(owner_bytes(64, 64, 0, 8193).is_err());
        assert!(owner_bytes(usize::MAX, 1, 0, 64).is_err());
        Ok(())
    }
}
