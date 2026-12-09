//! Ergo's native W4A4 MXFP4 Spark owner. Use the existing rank's whole
//! unweighted partial plane and the shared unit fence; route weights are
//! exclusively the coordinator's responsibility.
use super::*;
use crate::{
    families::ergo::operators::{Mxfp4Rank, RankRows, Reply},
    shared::{
        experts::{
            execution::timing::{PendingUnits, UnitPace},
            fp8::Fp8Layer,
        },
        memory::{DeviceAllocation, HostAllocation, LoadStream, Tag},
    },
};
use cuteafd_ffi::{
    CuteafdDeviceBuffer as Buffer,
    ergo::{EXPERTS, HIDDEN, INTERMEDIATE, Mxfp4InputFormat, TOPK},
    programs::Programs,
};
use cuteafd_loader::{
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

fn reply(prefill: bool) -> Reply {
    Reply::spark(
        cuteafd_loader::families::ergo::replies::ErgoPartialPolicy::from_formats(
            cuteafd_core::spark_reply::requested(),
            cuteafd_loader::families::ergo::NativeSparkFormat::Mxfp4,
        ),
        prefill,
    )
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
    world: usize,
    capacity: usize,
) -> Result<()> {
    let native = cuteafd_loader::families::ergo::NativeSparkFormat::Mxfp4;
    ensure!(native.supports(world), "{}", native.refusal(world));
    for width in widths(world)? {
        for prefill in [false, true] {
            Mxfp4Rank::load(
                programs,
                width,
                Mxfp4InputFormat::Fp8,
                reply(prefill),
                capacity,
            )?;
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
    let regions = cuteafd_loader::serving_capacity::fp8_expert_regions(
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
            cuteafd_loader::placement::families::ergo::owner_bytes(false, config.world, extent)?;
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
        crate::shared::experts::load_in_rank_order(&layers, config.rank, |_, layer| {
            Fp8Layer::load_into(
                library,
                tensors,
                layer,
                config.world,
                config.rank,
                slicing,
                &arena,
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

pub(super) struct Worker<'w, 'a> {
    stream: LoadStream<'a>,
    pending: PendingUnits<'a>,
    kernels: BTreeMap<usize, Mxfp4Rank<'a>>,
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
        world: usize,
        extent: cuteafd_core::OwnerExtent,
        budget: usize,
    ) -> Result<Self> {
        ensure!(!layers.is_empty(), "Ergo MXFP4 owner lacks resident layers");
        let reply = reply(matches!(
            extent.owner,
            cuteafd_core::ExecutionOwner::Prefill
        ));
        let capacity = extent.capacity as usize;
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
        for layer in layers {
            ensure!(
                layer.slice.stored_width == layer.slice.width
                    && kernels.contains_key(&(layer.slice.width as usize)),
                "Ergo MXFP4 resident width not native"
            );
            layer.up_down_planes()?;
        }
        let scratch_bytes = kernels
            .values()
            .map(Mxfp4Rank::scratch_bytes)
            .max()
            .context("no rank kernels")?;
        let io = capacity * (Mxfp4InputFormat::Fp8.row_bytes() + (TOPK + 1) * 4);
        let planned = cuteafd_loader::placement::families::ergo::owner_bytes(false, world, extent)?;
        ensure!(
            planned.scratch == scratch_bytes as u64
                && planned.io == io as u64
                && planned.pinned_staging == (extent.staging_rows as usize * TOPK * 4) as u64,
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
            capacity * 4,
            Tag::workspace("experts/ergo-mxfp4-identity"),
        )?;
        let table = (0..capacity as u32)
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
            pending,
            kernels,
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
    pub(super) fn bind_layer(&mut self, index: usize) -> Result<()> {
        ensure!(index < self.layers.len(), "Ergo MXFP4 layer not resident");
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
        // SAFETY: the stream owner is live.
        unsafe { self.stream.library.cuda_stream_synchronize(self.stream.raw) }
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
            return Ok(None);
        };
        if !request.permits_device_response() {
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
        self.reply.validate_wire(
            &request
                .partial_plan()?
                .context("Ergo MXFP4 needs per-expert partial reply")?,
            rows,
        )?;
        let bytes = request.plane_bytes()?;
        let prefix = cuteafd_transport::EXPERT_PROTOCOL_V2_RESPONSE_HEADER_LEN;
        if !prefix.checked_add(bytes).is_some_and(|n| n <= slot.bytes) {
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
        for world in 1..=8 {
            let extent = cuteafd_core::OwnerExtent {
                owner: cuteafd_core::ExecutionOwner::Prefill,
                capacity: 512,
                compiled: 4096,
                staging_rows: 256,
                buffered_units: 3,
            };
            let bytes =
                cuteafd_loader::placement::families::ergo::owner_bytes(false, world, extent)
                    .unwrap();
            let widest = *widths(world).unwrap().last().unwrap();
            assert_eq!(
                bytes.scratch,
                cuteafd_ffi::ergo::mxfp4_partials_scratch_bytes(widest, 512, cuteafd_ffi::ergo::ExpertActivations::A4).unwrap() as u64
            );
            assert_eq!(bytes.io, 512 * (HIDDEN * 33 / 32 + (TOPK + 1) * 4) as u64);
            assert_eq!(bytes.pinned_staging, 256 * TOPK as u64 * 4);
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
}
