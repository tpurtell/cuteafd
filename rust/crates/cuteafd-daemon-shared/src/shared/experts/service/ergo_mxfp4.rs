//! Ergo's native MXFP4 Spark owner (W4A8 default, W4A4 opt-in). Uses the rank's
//! whole unweighted partial plane and the shared unit fence; route weights are
//! exclusively the coordinator's responsibility. Prefill owners running A8 merge
//! up to two buffered units through the shared [`WaveStaging`] and capacity-8192
//! row-addressed segments programs (#709).
use super::*;
use crate::shared::{
    experts::{
        ergo_operators::{Mxfp4Rank, RankRows, Reply},
        execution::{
            timing::{PendingUnits, UnitPace},
            waves::{Arrival, Bypass, UnitRoutes, Wave, WaveStaging},
        },
        fp8::Fp8Layer,
    },
    memory::{DeviceAllocation, HostAllocation, LoadStream, Tag},
};
use cuteafd_ffi::{
    CuteafdDeviceBuffer as Buffer,
    ergo::{EXPERTS, ExpertActivations, HIDDEN, INTERMEDIATE, Mxfp4InputFormat, TOPK},
    programs::Programs,
};
use cuteafd_loader_ergo::families::ergo::replies::ErgoPhases;
use cuteafd_loader_placement::{
    OfficialV41Catalog,
    formats::fp8_experts::{ExpertFormat, Slicing},
};
use std::collections::BTreeMap;

pub(super) fn is_checkpoint(catalog: &OfficialV41Catalog) -> Result<bool> {
    Ok(catalog
        .fp8()
        .is_some_and(|t| t.format() == ExpertFormat::Mxfp4)
        && catalog.routed_experts().geometry()?.family() == Some("ergo"))
}

/// Whole K32 slices; only actual widths from the sealed E1 geometry.
fn widths(world: usize) -> Result<Vec<usize>> {
    ensure!((1..=8).contains(&world), "Ergo MXFP4 world outside 1..=8");
    let units = INTERMEDIATE / 32;
    let narrow = units / world * 32;
    let wide = units.div_ceil(world) * 32;
    Ok(if narrow == wide {
        vec![wide]
    } else {
        vec![narrow, wide]
    })
}

pub(super) fn validate_exports<'a>(
    programs: &'a Programs<'a>,
    phases: ErgoPhases,
    world: usize,
    capacity: usize,
    merged_wave_rows: Option<usize>,
) -> Result<()> {
    let native = cuteafd_loader_ergo::families::ergo::NativeSparkFormat::Mxfp4;
    ensure!(native.supports(world), "{}", native.refusal(world));
    let activations = cuteafd_ffi::ergo::expert_activations();
    for width in widths(world)? {
        for prefill in [false, true] {
            Mxfp4Rank::load(
                programs,
                width,
                Mxfp4InputFormat::Fp8,
                Reply::spark(phases, prefill),
                capacity,
            )?;
        }
        if activations == ExpertActivations::A8 {
            if let Some(wave_rows) = merged_wave_rows {
                Mxfp4Rank::load_segments(
                    programs,
                    width,
                    Mxfp4InputFormat::Fp8,
                    Reply::spark(phases, true),
                    wave_rows.max(capacity),
                )?;
            }
        }
    }
    Ok(())
}

pub(super) fn load<'a>(
    library: &'a NativeLibrary,
    catalog: &OfficialV41Catalog,
    config: &NativeExpertServiceConfig,
    push: Option<&mut std::net::TcpStream>,
) -> Result<(super::backend::Weights<'a>, usize)> {
    let tensors = catalog
        .fp8()
        .context("Ergo MXFP4 catalog lacks expert tensors")?;
    let layers = config.resident_layers(catalog.routed_experts().layers)?;
    ensure!(
        !layers.is_empty(),
        "Ergo MXFP4 worker has no resident layers"
    );
    // E1 exact-storage policy, not a directory-dependent legacy fallback.
    let slicing = Slicing::Blocks(32);
    let mut host = 0;
    let mut pinned = 0;
    for &layer in &layers {
        let t = tensors.for_layer(layer)?;
        ensure!(
            t.format() == ExpertFormat::Mxfp4
                && !t.is_gated()
                && t.shape().hidden == HIDDEN
                && t.shape().intermediate == INTERMEDIATE
                && t.shape().experts == EXPERTS,
            "Ergo native MXFP4 checkpoint geometry mismatch"
        );
        let (_, width) = t.rank_range_with(config.world, config.rank, slicing)?;
        ensure!(
            width == t.rank_width(config.world, config.rank, slicing)?
                && widths(config.world)?.contains(&width),
            "Ergo MXFP4 requires exact K32 resident width"
        );
        let load = t.layer_load(layer, config.world, config.rank, slicing)?;
        host = host.max(load.host);
        pinned = pinned.max(load.pinned);
    }
    let regions = cuteafd_loader_placement::serving_capacity::fp8_expert_regions(
        tensors,
        &layers,
        config.world,
        config.rank,
        slicing,
    )?;
    let device = crate::shared::memory::device::Device {
        library,
        id: library.cuda_get_device()?,
    };
    let layout = crate::shared::experts::weight_layout::layout(device.id, "fp8", regions)?;
    let resident = layout.bytes();
    let workspace = spark_execution_workspace(config, |_, _, _, extent| {
        let b =
            cuteafd_loader_ergo::placement::families::ergo::owner_bytes(false, config.world, extent)?;
        Ok((b.scratch as usize, b.io as usize, b.pinned_staging as usize))
    })?
    .total()
    .context("Ergo MXFP4 owner workspace overflow")?;
    let peak = spark_admission_budget(
        config,
        resident,
        0,
        pinned,
        host,
        usize::try_from(workspace)?,
    )?;
    ensure!(
        peak.load_peak <= config.device_budget && peak.serve_peak <= config.device_budget,
        "Ergo MXFP4 exceeds budget: load {} serve {} budget {}",
        peak.load_peak,
        peak.serve_peak,
        config.device_budget
    );
    let selections = layers
        .iter()
        .map(|&layer| (layer, slicing))
        .collect::<Vec<_>>();
    let pushed = push
        .map(|stream| {
            super::push_fp8::load_layers(library, catalog, config, &selections, resident, host, &peak, stream)
        })
        .transpose()?
        .flatten();
    let loaded = if let Some(loaded) = pushed {
        loaded
    } else {
        admit_worker_peak(library, config.rank, super::LoadPath::Mount, peak.load_peak, peak.serve_peak)?;
        let arena = crate::shared::memory::weight_arena::DeviceWeightArena::new(
            device,
            layout,
            cuteafd_core::memory_layout::ArenaTag::experts("experts/spark-mount"),
        )?;
        let mut scratch = crate::shared::experts::fp8::Fp8LoadScratch::new();
        crate::shared::experts::load_in_rank_order(&layers, config.rank, |_, layer| {
            Fp8Layer::load_into_with_scratch(
                library,
                tensors,
                layer,
                config.world,
                config.rank,
                slicing,
                &arena,
                &mut scratch,
            )
        })?
    };
    ensure!(
        loaded.iter().map(|l| l.layer).eq(layers.iter().copied()),
        "Ergo mounted/pushed layer order differs"
    );
    Ok((
        super::backend::Weights::ErgoMxfp4(loaded),
        config.device_budget - resident,
    ))
}

fn sub(parent: Buffer, offset: usize, bytes: usize) -> Result<Buffer> {
    ensure!(
        offset
            .checked_add(bytes)
            .is_some_and(|end| end <= parent.bytes),
        "Ergo MXFP4 view outside owner"
    );
    // SAFETY: range checked against the retained allocation.
    Ok(Buffer {
        ptr: unsafe { parent.ptr.cast::<u8>().add(offset).cast() },
        bytes,
        ..parent
    })
}

fn validate_partial_request(
    reply: Reply,
    partial_reference: bool,
    plan: Option<&cuteafd_transport::PartialReplyPlan>,
    rows: usize,
) -> Result<()> {
    ensure!(
        !partial_reference,
        "Ergo MXFP4 does not support referenced partial replies (PARTIAL_REFERENCE)"
    );
    reply.validate_wire(
        plan.context("Ergo MXFP4 needs per-expert partial reply")?,
        rows,
        partial_reference,
    )
}

fn validate_ids(ids: &[i32], rows: usize) -> Result<()> {
    ensure!(ids.len() == rows * TOPK, "Ergo MXFP4 route extent differs");
    for chunk in ids.chunks_exact(TOPK) {
        for (slot, &expert) in chunk.iter().enumerate() {
            ensure!(
                (0..EXPERTS as i32).contains(&expert) && !chunk[..slot].contains(&expert),
                "Ergo requires unique in-range slots per row"
            );
        }
    }
    Ok(())
}

struct Mxfp4Routes<'r, 'a> {
    library: &'a NativeLibrary,
    staging: &'r mut [HostAllocation<'a>],
    scratch: Option<(&'r mut Vec<i32>, &'r mut Vec<f32>)>,
}

impl<'a> UnitRoutes<'a> for Mxfp4Routes<'_, 'a> {
    fn pack(&mut self, slot: usize, request: &BackboneRequest<'_>) -> Result<()> {
        let (ids, routing) = self
            .scratch
            .as_mut()
            .context("Ergo MXFP4 route pack requires host exchange buffers")?;
        let rows = request.rows() as usize;
        let n = rows * TOPK;
        request.copy_routes_into(ids, routing)?;
        validate_ids(&ids[..n], rows)?;
        let stage = self
            .staging
            .get_mut(slot)
            .context("Ergo MXFP4 staging slot out of range")?;
        let route_bytes = n * 4;
        ensure!(
            stage.buffer.bytes >= route_bytes,
            "Ergo MXFP4 route staging too small"
        );
        for (dst, value) in stage.bytes_mut()[..route_bytes]
            .chunks_exact_mut(4)
            .zip(&ids[..n])
        {
            dst.copy_from_slice(&value.to_le_bytes());
        }
        Ok(())
    }

    unsafe fn upload(
        &self,
        slot: usize,
        count: usize,
        ids: Buffer,
        _weights: Buffer,
        stream: *mut std::ffi::c_void,
    ) -> Result<()> {
        let stage = self
            .staging
            .get(slot)
            .context("Ergo MXFP4 staging slot out of range")?;
        let route_bytes = count
            .checked_mul(4)
            .context("Ergo MXFP4 route upload overflow")?;
        ensure!(
            stage.buffer.bytes >= route_bytes && ids.bytes >= route_bytes,
            "Ergo MXFP4 route upload exceeds buffer extent"
        );
        // SAFETY: forwarded caller contract — slot and destination remain owned until the unit fence.
        unsafe {
            self.library
                .copy_host_buffer_h2d_async(ids, stage.buffer, route_bytes, stream)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn launch_mxfp4_wave(
    kernels: &BTreeMap<usize, Mxfp4Rank<'_>>,
    segment_kernels: &BTreeMap<usize, Mxfp4Rank<'_>>,
    layers: &[Fp8Layer<'_>],
    identity: Buffer,
    scratch: Buffer,
    stream: *mut std::ffi::c_void,
    wave: &Wave<'_>,
) -> Result<()> {
    let layer = layers
        .get(wave.layer)
        .context("Ergo MXFP4 wave layer out of range")?;
    let width = layer.slice.width as usize;
    let kernel = if wave.segmented {
        segment_kernels
            .get(&width)
            .context("Ergo MXFP4 segments rank width not bound")?
    } else {
        kernels
            .get(&width)
            .context("Ergo MXFP4 rank width not bound")?
    };
    // SAFETY: WaveStaging waited on every member's input copy, uploaded every
    // member's route IDs and row-address tables on `stream`, and retains all
    // member buffers until each member's recorded completion fence.
    unsafe {
        kernel.launch(
            layer,
            &RankRows {
                rows: wave.rows,
                x: wave.input,
                ids: wave.ids,
                identity_map: identity,
                partials: wave.output,
                scratch,
            },
            stream,
        )
    }
}

pub(super) struct Worker<'w, 'a> {
    stream: LoadStream<'a>,
    waves: Option<WaveStaging<'a>>,
    staged_plane: Option<DeviceAllocation<'a>>,
    pending: PendingUnits<'a>,
    kernels: BTreeMap<usize, Mxfp4Rank<'a>>,
    segment_kernels: BTreeMap<usize, Mxfp4Rank<'a>>,
    wave_rows: usize,
    layers: &'w [Fp8Layer<'a>],
    layer: usize,
    scratch: DeviceAllocation<'a>,
    ids: DeviceAllocation<'a>,
    identity: DeviceAllocation<'a>,
    input: DeviceAllocation<'a>,
    staging: Vec<HostAllocation<'a>>,
    extent: cuteafd_core::OwnerExtent,
    reply: Reply,
}

impl<'w, 'a> Worker<'w, 'a> {
    pub(super) fn new(
        programs: &'a Programs<'a>,
        library: &'a NativeLibrary,
        layers: &'w [Fp8Layer<'a>],
        phases: ErgoPhases,
        world: usize,
        extent: cuteafd_core::OwnerExtent,
        budget: usize,
    ) -> Result<Self> {
        ensure!(!layers.is_empty(), "Ergo MXFP4 owner lacks resident layers");
        let reply = Reply::spark(phases, matches!(
            extent.owner,
            cuteafd_core::ExecutionOwner::Prefill
        ));
        let capacity = extent.capacity as usize;
        let waves_plan = cuteafd_loader_ergo::placement::families::ergo::mxfp4_waves(extent)?;
        let wave_rows = usize::try_from(waves_plan.rows)?;
        let merging = waves_plan.io > 0;
        let widths = widths(world)?;
        let kernels = widths
            .iter()
            .map(|&width| {
                Ok((
                    width,
                    Mxfp4Rank::load(programs, width, Mxfp4InputFormat::Fp8, reply, capacity)?,
                ))
            })
            .collect::<Result<BTreeMap<_, _>>>()?;
        let segment_kernels = if merging {
            widths
                .iter()
                .map(|&width| {
                    Ok((
                        width,
                        Mxfp4Rank::load_segments(
                            programs,
                            width,
                            Mxfp4InputFormat::Fp8,
                            reply,
                            wave_rows,
                        )?,
                    ))
                })
                .collect::<Result<BTreeMap<_, _>>>()?
        } else {
            BTreeMap::new()
        };
        for layer in layers {
            ensure!(
                layer.slice.stored_width == layer.slice.width
                    && kernels.contains_key(&(layer.slice.width as usize)),
                "Ergo MXFP4 resident width not native"
            );
            layer.up_down_planes()?;
        }
        let scratch_bytes = if merging {
            segment_kernels
                .values()
                .map(Mxfp4Rank::scratch_bytes)
                .max()
                .context("no segment rank kernels")?
        } else {
            kernels
                .values()
                .map(Mxfp4Rank::scratch_bytes)
                .max()
                .context("no rank kernels")?
        };
        let base_io = capacity * (Mxfp4InputFormat::Fp8.row_bytes() + (TOPK + 1) * 4);
        let io = base_io
            .checked_add(usize::try_from(waves_plan.io)?)
            .context("Ergo MXFP4 owner I/O overflow")?;
        let planned = cuteafd_loader_ergo::placement::families::ergo::owner_bytes(false, world, extent)?;
        ensure!(
            planned.scratch == scratch_bytes as u64
                && planned.io == io as u64
                && planned.pinned_staging
                    == (extent.staging_rows as usize * TOPK * 4) as u64
                        + waves_plan.pinned_per_unit,
            "Ergo MXFP4 runtime/placement owner bytes differ"
        );
        ensure!(
            scratch_bytes + io <= budget,
            "Ergo MXFP4 owner exceeds device budget"
        );
        let scratch = DeviceAllocation::new(
            library,
            scratch_bytes,
            Tag::workspace("experts/ergo-mxfp4-scratch"),
        )?;
        let ids = DeviceAllocation::new(
            library,
            capacity * TOPK * 4,
            Tag::workspace("experts/ergo-mxfp4-ids"),
        )?;
        let identity = DeviceAllocation::new(
            library,
            wave_rows * 4,
            Tag::workspace("experts/ergo-mxfp4-identity"),
        )?;
        let table = (0..wave_rows as u32)
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>();
        library.copy_h2d(identity.buffer, &table)?;
        let input = DeviceAllocation::new(
            library,
            capacity * Mxfp4InputFormat::Fp8.row_bytes(),
            Tag::workspace("experts/ergo-mxfp4-input"),
        )?;
        let staging = (0..extent.buffered_units)
            .map(|_| {
                HostAllocation::new(
                    library,
                    extent.staging_rows as usize * TOPK * 4,
                    Tag::staging("experts/ergo-mxfp4-routes"),
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let pending =
            PendingUnits::for_owner(library, extent.buffered_units as usize, extent.owner)?;
        let stream = LoadStream {
            library,
            raw: library.cuda_stream_create()?,
        };
        Ok(Self {
            stream,
            waves: None,
            staged_plane: None,
            pending,
            kernels,
            segment_kernels,
            wave_rows,
            layers,
            layer: 0,
            scratch,
            ids,
            identity,
            input,
            staging,
            extent,
            reply,
        })
    }

    pub(super) fn defer(
        &self,
        units: usize,
        rows: usize,
        owner: cuteafd_core::ExecutionOwner,
    ) -> Result<()> {
        ensure!(
            units == self.extent.buffered_units as usize
                && rows == self.extent.staging_rows as usize
                && owner == self.extent.owner,
            "Ergo MXFP4 deferred owner differs from sealed extent"
        );
        Ok(())
    }

    /// Allocate a prefill owner's merged-wave staging after `defer` (#709).
    pub(super) fn prepare_waves(&mut self, extent: cuteafd_core::OwnerExtent) -> Result<()> {
        ensure!(
            extent == self.extent,
            "Ergo MXFP4 wave extent differs from sealed extent"
        );
        if self.segment_kernels.is_empty() {
            return Ok(());
        }
        let Some(staged) = extent.staged_rows() else {
            return Ok(());
        };
        let row_bytes = Mxfp4InputFormat::Fp8.row_bytes();
        let library = self.stream.library;
        let plane = DeviceAllocation::new(
            library,
            staged as usize * row_bytes,
            Tag::workspace("experts/workspace/staged_units"),
        )?;
        let waves = WaveStaging::new(library, extent, plane.buffer, row_bytes, 1)?
            .context("Ergo MXFP4 prefill owner with staged rows has no wave layout")?
            .with_row_addressed_partials();
        ensure!(
            waves.rows() <= self.wave_rows,
            "Ergo MXFP4 wave table rows exceed admitted merged capacity"
        );
        self.waves = Some(waves);
        self.staged_plane = Some(plane);
        Ok(())
    }

    pub(super) fn has_staged(&self) -> bool {
        self.waves.as_ref().is_some_and(WaveStaging::has_staged)
    }

    pub(super) fn cancel_staged(&mut self, input_address: usize) -> Result<bool> {
        let Some(waves) = &mut self.waves else {
            return Ok(false);
        };
        waves.cancel(&mut self.pending, input_address)
    }

    fn drain_on_error<T>(&self, result: Result<T>) -> Result<T> {
        if result.is_err() {
            crate::shared::decode_graph::fatal_drain(
                self.synchronize(),
                "Ergo MXFP4 Spark rank submission",
            );
        }
        result
    }

    /// Launch every staged unit on `self.stream` (shared wave staging).
    pub(super) fn flush_staged(&mut self) -> Result<()> {
        let Some(waves) = &mut self.waves else {
            return Ok(());
        };
        let (kernels, segment_kernels, layers, identity, scratch, stream, library) = (
            &self.kernels,
            &self.segment_kernels,
            self.layers,
            self.identity.buffer,
            self.scratch.buffer,
            self.stream.raw,
            self.stream.library,
        );
        let routes = Mxfp4Routes {
            library,
            staging: &mut self.staging,
            scratch: None,
        };
        let flushed = waves.flush(&mut self.pending, &routes, stream, &mut |wave| {
            launch_mxfp4_wave(kernels, segment_kernels, layers, identity, scratch, stream, wave)
        });
        self.drain_on_error(flushed)
    }

    pub(super) fn bind_layer(&mut self, index: usize) -> Result<()> {
        ensure!(index < self.layers.len(), "Ergo MXFP4 layer not resident");
        if self.layer != index {
            self.flush_staged()?;
        }
        self.layer = index;
        Ok(())
    }
    pub(super) fn unit_ready(&self) -> Result<bool> {
        self.pending.ready()
    }
    pub(super) fn complete(&mut self) -> Result<Option<UnitPace>> {
        Ok(self.pending.pop()?.map(|(_, pace)| pace))
    }
    pub(super) fn stream_idle(&self) -> Result<bool> {
        // SAFETY: the stream owner is live.
        unsafe { self.stream.library.cuda_stream_query(self.stream.raw) }
    }
    pub(super) fn synchronize(&self) -> Result<()> {
        // SAFETY: the stream owners are live.
        unsafe {
            if let Some(waves) = &self.waves {
                self.stream
                    .library
                    .cuda_stream_synchronize(waves.copy_stream())?;
            }
            self.stream.library.cuda_stream_synchronize(self.stream.raw)
        }
    }

    /// SAFETY: the shared service retains the mapped request/response and
    /// each slot-pinned ID buffer until this unit's event completes.
    pub(super) unsafe fn execute_mapped_request(
        &mut self,
        request: &BackboneRequest<'_>,
        executor_id: u64,
        exchange: &mut HostExpertExchange,
        slot: Buffer,
        hidden: Option<Buffer>,
    ) -> Result<Option<cuteafd_transport::ExpertProtocolV2DeviceResponseRef<'static>>> {
        let Some(input) = hidden else {
            self.flush_staged()?;
            return Ok(None);
        };
        if !request.permits_device_response() {
            self.flush_staged()?;
            return Ok(None);
        }
        let layer = &self.layers[self.layer];
        ensure!(
            layer.layer == request.layer() as usize,
            "Ergo MXFP4 request layer mismatch"
        );
        request.require_input_dtype(cuteafd_transport::ExpertV2Dtype::Fp8E4m3Ue8m0K32 as u32)?;
        let rows = request.rows() as usize;
        ensure!(
            (1..=self.extent.capacity as usize).contains(&rows)
                && rows <= self.extent.staging_rows as usize,
            "Ergo MXFP4 request exceeds sealed owner extent"
        );
        let partial_plan = request.partial_plan()?;
        validate_partial_request(self.reply, request.partial_reference(), partial_plan.as_ref(), rows)?;
        let bytes = request.plane_bytes()?;
        let prefix = cuteafd_transport::EXPERT_PROTOCOL_V2_RESPONSE_HEADER_LEN;
        if !prefix.checked_add(bytes).is_some_and(|n| n <= slot.bytes) {
            self.flush_staged()?;
            return Ok(None);
        }
        let output = sub(slot, prefix, bytes)?;
        let input_bytes = rows * Mxfp4InputFormat::Fp8.row_bytes();
        let input = sub(input, 0, input_bytes)?;
        let legal = |b: Buffer| {
            b.device_id == self.ids.buffer.device_id
                && !b.ptr.is_null()
                && matches!(
                    b.flags,
                    0 | cuteafd_ffi::CUTEAFD_DEVICE_BUFFER_FLAG_MAPPED_HOST
                )
        };
        ensure!(
            legal(input) && legal(output) && output.ptr as usize % 16 == 0,
            "Ergo MXFP4 mapped plane device/flags/extent mismatch"
        );
        let response = request.response_device(executor_id, output)?;
        if self.waves.is_some() {
            if input.ptr as usize % 16 == 0 {
                let arrival = Arrival {
                    request,
                    input,
                    output,
                    layer: self.layer,
                    executor_id,
                };
                let (kernels, segment_kernels, layers, identity, scratch, stream, library) = (
                    &self.kernels,
                    &self.segment_kernels,
                    self.layers,
                    self.identity.buffer,
                    self.scratch.buffer,
                    self.stream.raw,
                    self.stream.library,
                );
                let mut routes = Mxfp4Routes {
                    library,
                    staging: &mut self.staging,
                    scratch: Some((&mut exchange.ids, &mut exchange.routing)),
                };
                let staged = self
                    .waves
                    .as_mut()
                    .context("Ergo MXFP4 wave staging")?
                    .stage(arrival, &mut self.pending, &mut routes, stream, &mut |wave| {
                        launch_mxfp4_wave(
                            kernels,
                            segment_kernels,
                            layers,
                            identity,
                            scratch,
                            stream,
                            wave,
                        )
                    });
                if self.drain_on_error(staged)? {
                    return Ok(Some(response));
                }
            } else if let Some(waves) = &mut self.waves {
                waves.bypass(request.rows(), Bypass::Extent);
            }
        }
        // A singleton (decode, A4, or unaligned mapped payload) queues behind any staged predecessor.
        self.flush_staged()?;
        let n = rows * TOPK;
        request.copy_routes_into(&mut exchange.ids, &mut exchange.routing)?;
        validate_ids(&exchange.ids[..n], rows)?;
        let index = self.pending.next_slot()?;
        let stage = &mut self.staging[index];
        let route_bytes = n * 4;
        for (dst, value) in stage.bytes_mut()[..route_bytes]
            .chunks_exact_mut(4)
            .zip(&exchange.ids[..n])
        {
            dst.copy_from_slice(&value.to_le_bytes());
        }
        let kernel = self
            .kernels
            .get(&(layer.slice.width as usize))
            .context("Ergo rank width not bound")?;
        let stream = self.stream.raw;
        let library = self.stream.library;
        // SAFETY: all owners retained by the service until the recorded event.
        let submitted = unsafe {
            (|| {
                self.pending.arrive(stream)?;
                library.copy_host_buffer_h2d_async(
                    self.ids.buffer,
                    stage.buffer,
                    route_bytes,
                    stream,
                )?;
                let x = if input.ptr as usize % 16 == 0 {
                    input
                } else {
                    library.copy_d2d_async(self.input.buffer, input, input_bytes, stream)?;
                    self.input.buffer
                };
                kernel.launch(
                    layer,
                    &RankRows {
                        rows,
                        x,
                        ids: self.ids.buffer,
                        identity_map: self.identity.buffer,
                        partials: output,
                        scratch: self.scratch.buffer,
                    },
                    stream,
                )?;
                self.pending.record(
                    (
                        request.request_id(),
                        request.layer(),
                        request.rows(),
                        executor_id,
                    ),
                    stream,
                )
            })()
        };
        if let Err(error) = submitted {
            crate::shared::decode_graph::fatal_drain(
                self.synchronize(),
                "Ergo MXFP4 Spark rank submission",
            );
            return Err(error);
        }
        Ok(Some(response))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn native_owner_bytes_charge_live_rows_and_per_unit_ids() {
        let activations = cuteafd_ffi::ergo::expert_activations();
        for world in 1..=8 {
            let extent = cuteafd_core::OwnerExtent {
                owner: cuteafd_core::ExecutionOwner::Prefill,
                capacity: 2752,
                compiled: 4096,
                staging_rows: 2752,
                buffered_units: 3,
            };
            let single = cuteafd_core::OwnerExtent {
                buffered_units: 1,
                ..extent
            };
            let bytes =
                cuteafd_loader_ergo::placement::families::ergo::owner_bytes(false, world, extent)
                    .unwrap();
            let alone =
                cuteafd_loader_ergo::placement::families::ergo::owner_bytes(false, world, single)
                    .unwrap();
            let widest = *widths(world).unwrap().last().unwrap();
            let waves = cuteafd_loader_ergo::placement::families::ergo::mxfp4_waves(extent).unwrap();
            let base_io = 2752 * (HIDDEN * 33 / 32 + (TOPK + 1) * 4) as u64;
            assert_eq!(
                alone.scratch,
                cuteafd_ffi::ergo::mxfp4_partials_scratch_bytes(widest, 2752, activations).unwrap()
                    as u64
            );
            assert_eq!(alone.io, base_io);
            assert_eq!(alone.pinned_staging, 2752 * TOPK as u64 * 4);
            assert_eq!(
                bytes.scratch,
                cuteafd_ffi::ergo::mxfp4_partials_scratch_bytes(
                    widest,
                    waves.rows as usize,
                    activations,
                )
                .unwrap() as u64
            );
            assert_eq!(bytes.io, base_io + waves.io);
            assert_eq!(
                bytes.pinned_staging,
                2752 * TOPK as u64 * 4 + waves.pinned_per_unit
            );
            if activations == ExpertActivations::A8 {
                assert_eq!(waves.rows, 5504);
                assert_eq!(
                    waves.io,
                    3 * 2752 * 8448 + 5504 * (16 + TOPK as u64 * 8) + (5504 - 2752) * 4
                );
                assert_eq!(waves.pinned_per_unit, 2752 * 16);
            }
        }
    }
    #[test]
    fn exact_k32_widths_and_ids() {
        assert_eq!(widths(1).unwrap(), [4096]);
        assert_eq!(widths(6).unwrap(), [672, 704]);
        assert_eq!(widths(8).unwrap(), [512]);
        assert!(widths(0).is_err());
        let valid = [0, 1, 2, 3, 4, 5, 6, 255];
        assert!(validate_ids(&valid, 1).is_ok());
        assert!(validate_ids(&[0, 1, 2, 3, 4, 5, 6, 6], 1).is_err());
        assert!(validate_ids(&[0, 1, 2, 3, 4, 5, 6, 256], 1).is_err());
    }

    /// Runs the real Ergo MXFP4 `Worker` on the CPU stub `Fixture` in an isolated
    /// subprocess (clean process-global `ExpertGeometry::ERGO`), verifying:
    /// - exact device & pinned memory reconciliation against `owner_bytes(false, ...)`
    ///   (`other_bytes == 0`);
    /// - merged 2-member wave auto-flush into the capacity-8192 segments program
    ///   with exact 64-bit input/output row addresses and merged route IDs;
    /// - lone tail fallback to the singleton program on `flush_staged()`;
    /// - `cancel_staged()` retirement; and
    /// - unaligned mapped input bypass flushing staged predecessors first.
    #[test]
    fn worker_merges_waves_populates_addresses_handles_tails_and_reconciles_memory() -> Result<()> {
        const CHILD: &str = "CUTEAFD_ERGO_MXFP4_WAVE_TEST_CHILD";
        if std::env::var(CHILD).is_err() {
            let test = std::thread::current().name().context("test name")?.to_owned();
            let output = std::process::Command::new(std::env::current_exe()?)
                .args(["--exact", &test, "--nocapture"])
                .env(CHILD, "1")
                .env_remove("CUTEAFD_SPARK_REPLY_FORMAT")
                .env_remove("CUTEAFD_SPARK_PREFILL_REPLY_FORMAT")
                .env_remove("CUTEAFD_SPARK_DECODE_REPLY_FORMAT")
                .output()?;
            let logs = format!(
                "{}{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            ensure!(
                output.status.success(),
                "Ergo MXFP4 wave child failed ({}):\n{logs}",
                output.status
            );
            return Ok(());
        }
        use cuteafd_ffi::{
            ergo::{PartialFormat, SEGMENT_MAX_ROWS, mxfp4_partials_scratch_bytes},
            native_library_lifetime_fixture::Fixture,
        };
        use cuteafd_transport::{
            EXPERT_PROTOCOL_V2_RESPONSE_HEADER_LEN as PREFIX, ExpertProtocolV2Request,
            ExpertProtocolV2RouteEntry, ExpertProtocolV2RowDescriptor, ExpertV2Dtype,
            ExpertV2SourceKind,
        };
        cuteafd_core::set_expert_geometry(cuteafd_core::ExpertGeometry::ERGO)
            .map_err(|old| anyhow::anyhow!("geometry already {old:?}"))?;
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_device_flags(&library, 0)?;
        fixture.immediate_copies(&library)?;
        let activations = cuteafd_ffi::ergo::expert_activations();
        assert_eq!(activations, ExpertActivations::A8);
        let pointers = [
            "x", "ids", "up", "up_scale", "down", "down_scale", "row_map", "out", "scratch",
        ]
        .map(|name| serde_json::json!({"name": name}));
        let mut entries = Vec::new();
        for width in [672usize, 704] {
            for format in [PartialFormat::Bf16, PartialFormat::Fp8, PartialFormat::I8] {
                entries.push(serde_json::json!({
                    "name": activations.program_name(Mxfp4InputFormat::Fp8, width, format),
                    "family": "ergo_mxfp4", "op": "ergo_mxfp4_partials",
                    "geometry": {
                        "hidden": HIDDEN, "intermediate": INTERMEDIATE, "slice": width,
                        "experts": EXPERTS, "top_k": TOPK, "max_rows": 4096,
                        "weights": "mxfp4", "activations": "a8", "activation": "relu2",
                        "input_format": "fp8", "partial_format": format.label(),
                        "row_bytes": format.row_bytes(),
                    },
                    "pointers": pointers,
                    "scalars": [{"name": "region_rows", "type": "int32"}, {"name": "rows", "type": "int32"}],
                    "scratch_bytes_at_capacity": {
                        "scratch": mxfp4_partials_scratch_bytes(width, 4096, activations)?,
                    },
                    "capacity_rows": 4096,
                }));
                entries.push(serde_json::json!({
                    "name": activations.segments_program_name(Mxfp4InputFormat::Fp8, width, format),
                    "family": "ergo_mxfp4", "op": "ergo_mxfp4_partials",
                    "geometry": {
                        "hidden": HIDDEN, "intermediate": INTERMEDIATE, "slice": width,
                        "experts": EXPERTS, "top_k": TOPK, "max_rows": SEGMENT_MAX_ROWS,
                        "weights": "mxfp4", "activations": "a8", "activation": "relu2",
                        "input_format": "fp8", "partial_format": format.label(),
                        "row_bytes": format.row_bytes(), "row_addresses": true,
                    },
                    "pointers": pointers,
                    "scalars": [{"name": "region_rows", "type": "int32"}, {"name": "rows", "type": "int32"}],
                    "scratch_bytes_at_capacity": {
                        "scratch": mxfp4_partials_scratch_bytes(width, SEGMENT_MAX_ROWS, activations)?,
                    },
                    "capacity_rows": SEGMENT_MAX_ROWS,
                }));
            }
        }
        fixture.register_programs(&library, &entries)?;
        let manifest_path = fixture.directory().join("PROGRAMS.json");
        std::fs::write(
            &manifest_path,
            serde_json::to_vec(&serde_json::json!({"programs": entries}))?,
        )?;
        let programs = library.programs()?.with_manifest(&manifest_path)?;

        // validate_exports admits TP6 with merged_wave_rows = Some(128).
        let phases = cuteafd_loader_ergo::families::ergo::replies::ErgoPartialPolicy::resolve(
            cuteafd_loader_ergo::families::ergo::replies::ReplyInputs {
                formats: cuteafd_core::spark_reply::SparkReplyFormats { prefill: None, decode: None },
                transform: None,
                experts: cuteafd_loader_ergo::families::ergo::NativeSparkFormat::Mxfp4,
                sidecar: cuteafd_loader_ergo::families::ergo::replies::SidecarState::Absent,
                spark_exl3: cuteafd_core::ErgoSparkExl3Mode::Rank,
            },
        )?;
        validate_exports(&programs, phases, 6, 64, Some(128))?;

        let width = 704usize;
        let alloc_plane = |bytes: usize| {
            DeviceAllocation::new(&library, bytes, Tag::workspace("ergo/test-weights"))
        };
        // Fixture uses lazy MAP_NORESERVE anonymous pages for large planes so host RSS stays tiny
        // while keeping full read/write host-backed memory for worker/wave tables.
        let layers = [Fp8Layer::from_test_up_down(
            1,
            width as u32,
            [
                alloc_plane(EXPERTS * width * (HIDDEN / 2))?,
                alloc_plane(EXPERTS * width * (HIDDEN / 32))?,
                alloc_plane(EXPERTS * HIDDEN * (width / 2))?,
                alloc_plane(EXPERTS * HIDDEN * (width / 32))?,
            ],
        )];

        let extent = cuteafd_core::OwnerExtent {
            owner: cuteafd_core::ExecutionOwner::Prefill,
            capacity: 64,
            compiled: 4096,
            staging_rows: 64,
            buffered_units: 3,
        };
        let planned = cuteafd_loader_ergo::placement::families::ergo::owner_bytes(false, 6, extent)?;
        let mut worker = Worker::new(&programs, &library, &layers, phases, 6, extent, 1usize << 32)?;
        worker.defer(3, 64, extent.owner)?;
        worker.prepare_waves(extent)?;
        worker.bind_layer(0)?;

        // Exact memory reconciliation: every device and pinned byte equals owner_bytes (other_bytes == 0).
        let waves = worker.waves.as_ref().context("waves prepared")?;
        let staged_plane = worker.staged_plane.as_ref().context("staged plane")?;
        let wave_tables = waves.device_tables();
        let staged_plane_ptr = staged_plane.buffer.ptr as usize;
        let measured_device = worker.scratch.buffer.bytes
            + worker.ids.buffer.bytes
            + worker.identity.buffer.bytes
            + worker.input.buffer.bytes
            + staged_plane.buffer.bytes
            + waves.table_bytes_allocated();
        let measured_pinned: usize = worker
            .staging
            .iter()
            .map(|a| a.buffer.bytes)
            .sum::<usize>()
            + waves.descriptor_bytes_allocated();
        assert_eq!(measured_device as u64, planned.scratch + planned.io);
        assert_eq!(
            measured_pinned as u64,
            planned.pinned_staging * u64::from(extent.buffered_units)
        );

        let reply_policy = worker.reply;
        let fmt = reply_policy.native_format()?;
        let rec_bytes = fmt.row_bytes();
        let out_row_stride = TOPK * rec_bytes;
        let in_row_stride = Mxfp4InputFormat::Fp8.row_bytes();
        let singleton_name = activations.program_name(Mxfp4InputFormat::Fp8, width, fmt);
        let segments_name = activations.segments_program_name(Mxfp4InputFormat::Fp8, width, fmt);
        let singleton_idx = entries
            .iter()
            .position(|e| e["name"].as_str() == Some(singleton_name.as_str()))
            .context("singleton program")? as u32;
        let segments_idx = entries
            .iter()
            .position(|e| e["name"].as_str() == Some(segments_name.as_str()))
            .context("segments program")? as u32;
        assert_ne!(singleton_idx, segments_idx);
        const READY_MAGIC: u32 = 0x1166;
        // Singleton launches read the copied input payload at ptrs[0] (`READY_MAGIC`);
        // segments launches read the uploaded 64-bit input-address table at ptrs[0],
        // whose first word is the low 32 bits of member 0's staged slice (`staged_plane_ptr`).
        let seg_magic = staged_plane_ptr as u32;
        assert_ne!(seg_magic, 0);
        fixture.register_reply(&library, singleton_idx, READY_MAGIC, b'M')?;
        fixture.register_reply(&library, segments_idx, seg_magic, b'S')?;

        let route_id = |id_base: i32, r: usize, k: usize| (id_base + r as i32 + k as i32) % EXPERTS as i32;
        let make_request = |req_id: u64, rows: usize, id_base: i32| -> Result<Vec<u8>> {
            let descriptors = (0..rows)
                .map(|r| ExpertProtocolV2RowDescriptor {
                    row_id: r as u64,
                    source_request_id: req_id,
                    token_position: r as u64,
                    source_kind: ExpertV2SourceKind::Prefill,
                    route_offset: (r * TOPK) as u32,
                    route_count: TOPK as u32,
                })
                .collect();
            let mut routes = Vec::with_capacity(rows * TOPK);
            for r in 0..rows {
                for k in 0..TOPK {
                    routes.push(ExpertProtocolV2RouteEntry {
                        row_index: r as u32,
                        expert_id: route_id(id_base, r, k) as u32,
                        gate_weight: 0.125,
                    });
                }
            }
            ExpertProtocolV2Request::new_bytes(
                req_id,
                1,
                1,
                HIDDEN as u32,
                ExpertV2Dtype::Fp8E4m3Ue8m0K32,
                descriptors,
                routes,
                vec![0u8; rows * in_row_stride].into(),
            )?
            .with_partial_replies(reply_policy.wire(rows)?)?
            .encode()
        };

        let mut exchange = HostExpertExchange::new(64)?;
        let alloc_slot = |rows: usize| -> Result<(DeviceAllocation<'_>, DeviceAllocation<'_>)> {
            let inp = DeviceAllocation::new(&library, rows * in_row_stride, Tag::workspace("test/in"))?;
            library.copy_h2d(inp.buffer, &READY_MAGIC.to_le_bytes())?;
            let out = DeviceAllocation::new(&library, PREFIX + rows * out_row_stride, Tag::workspace("test/out"))?;
            Ok((inp, out))
        };

        // 1. Two-member merged wave: 17 rows + 29 rows auto-flushes at max_units = 2
        //    into the capacity-8192 segments program with exact 64-bit address tables and route IDs.
        fixture.record_program_launches(&library)?;
        let raw0 = make_request(10, 17, 0)?;
        let raw1 = make_request(11, 29, 32)?;
        let (in0, slot0) = alloc_slot(17)?;
        let (in1, slot1) = alloc_slot(29)?;
        let req0 = BackboneRequest::parse(&raw0, 64)?;
        // SAFETY: test allocations remain live past flush/drain.
        let resp0 = unsafe {
            worker.execute_mapped_request(&req0, 1, &mut exchange, slot0.buffer, Some(in0.buffer))?
        };
        assert!(resp0.is_some());
        assert!(worker.has_staged());
        assert_eq!(worker.waves.as_ref().unwrap().merged, 0);
        assert!(fixture.program_launches(&library)?.is_empty());

        let req1 = BackboneRequest::parse(&raw1, 64)?;
        // SAFETY: test allocations remain live past flush/drain.
        let resp1 = unsafe {
            worker.execute_mapped_request(&req1, 2, &mut exchange, slot1.buffer, Some(in1.buffer))?
        };
        assert!(resp1.is_some());
        assert!(!worker.has_staged(), "two-unit wave auto-flushes");
        assert_eq!(worker.waves.as_ref().unwrap().flushes, 1);
        assert_eq!(worker.waves.as_ref().unwrap().merged, 1);
        assert_eq!(worker.waves.as_ref().unwrap().staged_units, 2);
        let launches = fixture.program_launches(&library)?;
        assert_eq!(launches.len(), 1);
        assert_eq!(launches[0].index, segments_idx, "merged wave must invoke _segments program");
        assert_eq!(launches[0].scalars, vec![46, 46]);
        assert_eq!(launches[0].ptrs[0], wave_tables[0].ptr as usize);
        assert_eq!(launches[0].ptrs[1], wave_tables[1].ptr as usize);
        assert_eq!(launches[0].ptrs[6], worker.identity.buffer.ptr as usize);
        assert_eq!(launches[0].ptrs[7], wave_tables[3].ptr as usize);
        assert_eq!(launches[0].ptrs[8], worker.scratch.buffer.ptr as usize);

        // Complete both pending slots (which flushes fixture queued H2D copies into wave tables).
        assert!(worker.complete()?.is_some());
        assert!(worker.complete()?.is_some());
        assert!(worker.complete()?.is_none());

        // Inspect uploaded 64-bit input/output address tables and merged route IDs byte-for-byte.
        let (x_addrs, out_addrs, merged_ids) = unsafe {
            (
                std::slice::from_raw_parts(wave_tables[0].ptr.cast::<u64>(), 46),
                std::slice::from_raw_parts(wave_tables[3].ptr.cast::<u64>(), 46),
                std::slice::from_raw_parts(wave_tables[1].ptr.cast::<i32>(), 46 * TOPK),
            )
        };
        let mut expected_x = Vec::with_capacity(46);
        let mut expected_out = Vec::with_capacity(46);
        let mut expected_ids = Vec::with_capacity(46 * TOPK);
        for r in 0..17 {
            expected_x.push((staged_plane_ptr + r * in_row_stride) as u64);
            expected_out.push((slot0.buffer.ptr as usize + PREFIX + r * out_row_stride) as u64);
            for k in 0..TOPK {
                expected_ids.push(route_id(0, r, k));
            }
        }
        for r in 0..29 {
            expected_x.push((staged_plane_ptr + 64 * in_row_stride + r * in_row_stride) as u64);
            expected_out.push((slot1.buffer.ptr as usize + PREFIX + r * out_row_stride) as u64);
            for k in 0..TOPK {
                expected_ids.push(route_id(32, r, k));
            }
        }
        assert_eq!(x_addrs, expected_x.as_slice(), "uploaded 64-bit input row addresses mismatch");
        assert_eq!(out_addrs, expected_out.as_slice(), "uploaded 64-bit output row addresses mismatch");
        assert_eq!(merged_ids, expected_ids.as_slice(), "uploaded merged route IDs mismatch");

        // 2. Lone tail member falls back to singleton on flush_staged().
        fixture.record_program_launches(&library)?;
        let raw2 = make_request(12, 5, 64)?;
        let (in2, slot2) = alloc_slot(5)?;
        let req2 = BackboneRequest::parse(&raw2, 64)?;
        // SAFETY: test allocations remain live past flush.
        assert!(unsafe {
            worker.execute_mapped_request(&req2, 3, &mut exchange, slot2.buffer, Some(in2.buffer))?
        }
        .is_some());
        assert!(worker.has_staged());
        worker.flush_staged()?;
        assert!(!worker.has_staged());
        assert_eq!(worker.waves.as_ref().unwrap().flushes, 2);
        assert_eq!(worker.waves.as_ref().unwrap().merged, 1, "lone tail uses singleton");
        let launches = fixture.program_launches(&library)?;
        assert_eq!(launches.len(), 1);
        assert_eq!(launches[0].index, singleton_idx, "lone tail must invoke singleton program");
        assert_eq!(launches[0].scalars, vec![5, 5]);
        assert_eq!(launches[0].ptrs[7], slot2.buffer.ptr as usize + PREFIX);
        assert!(worker.complete()?.is_some());

        // 3. Cancel staged unit cleanly retires it without launching.
        fixture.record_program_launches(&library)?;
        let raw3 = make_request(13, 9, 96)?;
        let (in3, slot3) = alloc_slot(9)?;
        let req3 = BackboneRequest::parse(&raw3, 64)?;
        // SAFETY: test allocations remain live through cancel.
        assert!(unsafe {
            worker.execute_mapped_request(&req3, 4, &mut exchange, slot3.buffer, Some(in3.buffer))?
        }
        .is_some());
        assert!(worker.has_staged());
        assert!(worker.cancel_staged(in3.buffer.ptr as usize)?);
        assert!(!worker.has_staged());
        assert_eq!(worker.waves.as_ref().unwrap().flushes, 2);
        assert!(fixture.program_launches(&library)?.is_empty());

        // 4. Unaligned mapped input flushes any staged predecessor, bypasses staging,
        //    and launches through the singleton path.
        fixture.record_program_launches(&library)?;
        let raw4 = make_request(14, 7, 128)?;
        let (in4, slot4) = alloc_slot(7)?;
        let req4 = BackboneRequest::parse(&raw4, 64)?;
        // SAFETY: test allocations remain live.
        assert!(unsafe {
            worker.execute_mapped_request(&req4, 5, &mut exchange, slot4.buffer, Some(in4.buffer))?
        }
        .is_some());
        assert!(worker.has_staged());

        let raw5 = make_request(15, 3, 160)?;
        let (in5_backing, slot5) = alloc_slot(4)?;
        let unaligned_in5 = sub(in5_backing.buffer, 8, 3 * in_row_stride)?;
        library.copy_h2d(unaligned_in5, &READY_MAGIC.to_le_bytes())?;
        assert_ne!(unaligned_in5.ptr as usize % 16, 0);
        let req5 = BackboneRequest::parse(&raw5, 64)?;
        // SAFETY: test allocations remain live.
        assert!(unsafe {
            worker.execute_mapped_request(&req5, 6, &mut exchange, slot5.buffer, Some(unaligned_in5))?
        }
        .is_some());
        assert!(!worker.has_staged(), "bypass flushed staged predecessor");
        assert_eq!(worker.waves.as_ref().unwrap().flushes, 3);
        assert_eq!(worker.waves.as_ref().unwrap().merged, 1);
        assert_eq!(worker.waves.as_ref().unwrap().bypassed, 1);
        let launches = fixture.program_launches(&library)?;
        assert_eq!(launches.len(), 2);
        assert_eq!(launches[0].index, singleton_idx);
        assert_eq!(launches[0].scalars, vec![7, 7]);
        assert_eq!(launches[0].ptrs[7], slot4.buffer.ptr as usize + PREFIX);
        assert_eq!(launches[1].index, singleton_idx);
        assert_eq!(launches[1].scalars, vec![3, 3]);
        assert_eq!(launches[1].ptrs[0], worker.input.buffer.ptr as usize);
        assert_eq!(launches[1].ptrs[7], slot5.buffer.ptr as usize + PREFIX);
        assert!(worker.complete()?.is_some());
        assert!(worker.complete()?.is_some());

        // 5. Referenced partial replies (PARTIAL_REFERENCE) are valid on the wire (Ergo EXL3 sends them, #573);
        //    this worker has no referenced writer and refuses them before staging anything.
        fixture.record_program_launches(&library)?;
        let ref_rows = 4;
        let ref_descriptors = (0..ref_rows)
            .map(|r| ExpertProtocolV2RowDescriptor {
                row_id: r as u64,
                source_request_id: 16,
                token_position: r as u64,
                source_kind: ExpertV2SourceKind::Prefill,
                route_offset: (r * TOPK) as u32,
                route_count: TOPK as u32,
            })
            .collect();
        let mut ref_routes = Vec::with_capacity(ref_rows * TOPK);
        for r in 0..ref_rows {
            for k in 0..TOPK {
                ref_routes.push(ExpertProtocolV2RouteEntry {
                    row_index: r as u32,
                    expert_id: route_id(192, r, k) as u32,
                    gate_weight: 0.125,
                });
            }
        }
        let ref_plan = reply_policy.wire(ref_rows)?;
        let raw_ref = ExpertProtocolV2Request::new_bytes(
            16,
            1,
            1,
            HIDDEN as u32,
            ExpertV2Dtype::Fp8E4m3Ue8m0K32,
            ref_descriptors,
            ref_routes,
            vec![0u8; ref_rows * in_row_stride].into(),
        )?
        .with_partial_replies(ref_plan.clone())?
        .with_partial_reference()?
        .encode()?;
        let parsed_ref = BackboneRequest::parse(&raw_ref, 64)?;
        assert!(parsed_ref.partial_reference());
        let worker_err = validate_partial_request(worker.reply, true, Some(&ref_plan), ref_rows)
            .unwrap_err();
        // SAFETY: the request is refused before any buffer is read.
        let refused = unsafe {
            worker.execute_mapped_request(&parsed_ref, 7, &mut exchange, slot5.buffer, Some(in2.buffer))
        };
        assert!(refused.is_err(), "the MXFP4 worker executed a referenced request");
        assert!(
            worker_err.to_string().contains("PARTIAL_REFERENCE"),
            "unexpected error for referenced partial reply: {worker_err:#}"
        );
        assert!(!worker.has_staged(), "rejected referenced request must not stage");
        assert!(
            fixture.program_launches(&library)?.is_empty(),
            "rejected referenced request must not launch"
        );
        Ok(())
    }
}
