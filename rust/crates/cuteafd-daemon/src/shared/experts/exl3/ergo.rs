//! Exact non-gated K4 MUL1 rank execution for Ergo's two-projection experts.
//!
//! The published protocol requests already contain the router's ordered slots.
//! Group only those slots, never renumber the expert IDs or apply gate weights.
//! The local-device router cannot use this host-grouped entry in a graph: a
//! device-resident grouped dispatch specialization is required for that path.
use super::Exl3Weights;
use crate::shared::memory::{DeviceAllocation, HostAllocation, Tag};
use anyhow::{Context, Result, ensure};
use cuteafd_core::SparkIngress;
use cuteafd_ffi::{
    CuteafdDeviceBuffer as Buffer, CuteafdHostBuffer, NativeLibrary, V41Exl3Wire,
    ergo::{
        EXL3_WIDTHS, EXPERTS, Exl3Partial, Exl3PartialBatch, Exl3Rank, Exl3RankBatch, Exl3Route,
        Exl3RouteBatch, Exl3RouteKind, HIDDEN, MAX_ROWS, PartialFormat, TOPK,
        exl3_rank_scratch_extents,
    },
    programs::Programs,
};
use std::{ffi::c_void, ops::Range};

fn sub(parent: Buffer, offset: usize, bytes: usize) -> Result<Buffer> {
    ensure!(
        offset
            .checked_add(bytes)
            .is_some_and(|end| end <= parent.bytes),
        "Ergo EXL3 view outside owner"
    );
    // SAFETY: pointer arithmetic is bounded by the caller's live owner.
    Ok(Buffer {
        ptr: unsafe { parent.ptr.cast::<u8>().add(offset).cast() },
        bytes,
        ..parent
    })
}

fn host_sub(parent: CuteafdHostBuffer, offset: usize, bytes: usize) -> Result<CuteafdHostBuffer> {
    ensure!(
        offset
            .checked_add(bytes)
            .is_some_and(|end| end <= parent.bytes),
        "Ergo route staging view outside owner"
    );
    // SAFETY: pointer arithmetic is bounded by the retained pinned owner.
    Ok(CuteafdHostBuffer {
        ptr: unsafe { parent.ptr.cast::<u8>().add(offset).cast() },
        bytes,
        ..parent
    })
}

/// The admitted rank's real adjacent H128 widths. Uneven worlds bind every
/// width independently (TP6: 640/768); no padded MAX-width projection.
pub(crate) fn widths(world: usize) -> Result<Vec<usize>> {
    ensure!((1..=8).contains(&world), "invalid Ergo EXL3 world {world}");
    let narrow = (32 / world) * 128;
    let wide = 32usize.div_ceil(world) * 128;
    let widths = if narrow == wide {
        vec![wide]
    } else {
        vec![narrow, wide]
    };
    ensure!(
        widths.iter().all(|w| EXL3_WIDTHS.contains(w)),
        "Ergo TP{world} lacks an exact exported EXL3 width: {widths:?}"
    );
    Ok(widths)
}

/// Stable grouping of the original flattened row × top-k slots. No sort by
/// weight, no row duplication and no gaps in the scatter destination.
pub(crate) struct RouteGroups {
    rows: usize,
    ids: Vec<i32>,
    slots: Vec<i32>,
    offsets: [usize; EXPERTS + 1],
}

impl RouteGroups {
    pub(crate) fn from_ids(ids: &[i32], rows: usize) -> Result<Self> {
        ensure!(
            (1..=MAX_ROWS).contains(&rows) && ids.len() == rows * TOPK,
            "Ergo route table extent mismatch"
        );
        let mut counts = [0usize; EXPERTS];
        for chunk in ids.chunks_exact(TOPK) {
            for (slot, &expert) in chunk.iter().enumerate() {
                ensure!(
                    (0..EXPERTS as i32).contains(&expert) && !chunk[..slot].contains(&expert),
                    "Ergo expects unique in-range expert IDs in each row"
                );
                counts[expert as usize] += 1;
            }
        }
        let mut offsets = [0usize; EXPERTS + 1];
        for expert in 0..EXPERTS {
            offsets[expert + 1] = offsets[expert] + counts[expert];
        }
        let mut cursor = offsets;
        let mut slots = vec![0i32; ids.len()];
        for (slot, &expert) in ids.iter().enumerate() {
            let e = expert as usize;
            slots[cursor[e]] = slot as i32;
            cursor[e] += 1;
        }
        Ok(Self {
            rows,
            ids: ids.to_vec(),
            slots,
            offsets,
        })
    }

    pub(crate) fn from_request(
        request: &cuteafd_transport::expert::BackboneRequest<'_>,
    ) -> Result<Self> {
        let rows = request.rows() as usize;
        ensure!(
            (1..=MAX_ROWS).contains(&rows),
            "invalid Ergo request row count"
        );
        let mut ids = vec![0; rows * TOPK];
        let mut gate_weights = vec![0.; rows * TOPK];
        request.copy_routes_into(&mut ids, &mut gate_weights)?;
        // The route weights belong exclusively to CoordinatorCombine.
        Self::from_ids(&ids, rows)
    }

    pub(crate) fn rows(&self) -> usize {
        self.rows
    }
    fn group(&self, expert: usize) -> Range<usize> {
        self.offsets[expert]..self.offsets[expert + 1]
    }
}

/// Retained, per-in-flight-unit pinned route source. The shared worker fence
/// holds this slot until the upload and all rank launches have retired. Slot
/// storage is never overwritten while an asynchronous copy is queued.
pub(crate) struct RouteStaging<'a> {
    bytes: HostAllocation<'a>,
    capacity: usize,
}

impl<'a> RouteStaging<'a> {
    pub(crate) fn bytes(capacity: usize) -> usize {
        capacity * (2 * TOPK + 1) * 4
    }
    pub(crate) fn new(library: &'a NativeLibrary, capacity: usize) -> Result<Self> {
        ensure!(
            (1..=MAX_ROWS).contains(&capacity),
            "invalid Ergo staging capacity"
        );
        Ok(Self {
            bytes: HostAllocation::new(
                library,
                Self::bytes(capacity),
                Tag::staging("experts/ergo-exl3-routes"),
            )?,
            capacity,
        })
    }
    /// # Safety
    /// The caller's shared pending-unit queue must own this slot exclusively
    /// until the unit fence; this function neither waits nor makes allocations.
    unsafe fn upload(
        &mut self,
        groups: &RouteGroups,
        device: Buffer,
        stream: *mut c_void,
    ) -> Result<(Buffer, Buffer, Buffer)> {
        ensure!(groups.rows <= self.capacity, "Ergo route staging too small");
        let route_bytes = self.capacity * TOPK * 4;
        let route_live = groups.ids.len() * 4;
        let dest = [
            sub(device, 0, route_live)?,
            sub(device, route_bytes, route_live)?,
            sub(device, 2 * route_bytes, groups.rows * 4)?,
        ];
        {
            let bytes = self.bytes.bytes_mut();
            for (dst, value) in bytes[..route_live].chunks_exact_mut(4).zip(&groups.ids) {
                dst.copy_from_slice(&value.to_le_bytes());
            }
            for (dst, value) in bytes[route_bytes..route_bytes + route_live]
                .chunks_exact_mut(4)
                .zip(&groups.slots)
            {
                dst.copy_from_slice(&value.to_le_bytes());
            }
            for (row, dst) in bytes[2 * route_bytes..2 * route_bytes + groups.rows * 4]
                .chunks_exact_mut(4)
                .enumerate()
            {
                dst.copy_from_slice(&(row as u32).to_le_bytes());
            }
        }
        let source = [
            host_sub(self.bytes.buffer, 0, route_live)?,
            host_sub(self.bytes.buffer, route_bytes, route_live)?,
            host_sub(self.bytes.buffer, 2 * route_bytes, groups.rows * 4)?,
        ];
        // SAFETY: the worker retains the three disjoint pinned sources until
        // its unit fence; device destinations are reused on one stream.
        unsafe {
            self.bytes.library.copy_host_buffers_h2d_batch_async(
                &dest,
                &source,
                &[route_live, route_live, groups.rows * 4],
                stream,
            )?;
        }
        Ok((dest[0], dest[1], dest[2]))
    }
}

#[derive(Clone, Copy)]
struct ExpertPlanes<T = Buffer> {
    width: usize,
    up_trellis: T,
    up_suh: T,
    up_svh: T,
    down_trellis: T,
    down_suh: T,
    down_svh: T,
}

/// Bind the exact two-projection geometry before exposing resident pointers.
/// The caller supplies views backed by its arena; CPU tests exercise this same
/// path with logical byte ranges, never a fabricated device allocation.
fn bind_plane_geometry<T>(
    layout: &cuteafd_loader::V41Exl3Residency,
    mut view: impl FnMut(usize, usize, usize) -> Result<T>,
) -> Result<Vec<ExpertPlanes<T>>> {
    ensure!(
        layout.ergo_unit_major
            && layout.experts == EXPERTS
            && layout.tiers == [4]
            && layout.projection_counts == [[0, EXPERTS, EXPERTS]]
            && layout.buffers.iter().all(|b| b.name != "gate_suh"),
        "Ergo needs a single-tier native two-projection packed layer"
    );
    ensure!(
        layout.unit_map.as_ref().is_none_or(|map| map.experts.len() == EXPERTS),
        "Ergo rank unit map differs from the expert inventory"
    );
    layout.packing_jobs()?;
    let mut plane = |load: &cuteafd_loader::V41Exl3Load, owner: &str, suffix: &str, bytes: usize| {
        // The balanced loader retains fixed maximum-width intermediate
        // rotation slots (zero-filled tail); the rank kernel sees only the
        // actual H128-unit width. Trellis and hidden rotations are exact.
        let stored_bytes = if owner == "intermediate_rotations" {
            layout.intermediate * 2
        } else { bytes };
        ensure!(
            load.tensor.ends_with(suffix) && load.destinations.len() == 1
                && load.bytes == stored_bytes && bytes <= stored_bytes,
            "Ergo projection has unexpected storage tier copies, order or extent"
        );
        let (idx, at) = load.destinations[0];
        ensure!(
            layout.buffers.get(idx).is_some_and(|b|
                b.name == owner && at.checked_add(stored_bytes).is_some_and(|end| end <= b.bytes)),
            "Ergo projection differs from its resident owner"
        );
        view(idx, at, bytes)
    };
    let widths = widths(layout.world)?;
    let mut planes = Vec::with_capacity(EXPERTS);
    for (expert, loads) in layout.loads.chunks_exact(6).enumerate() {
        let width = layout
            .unit_map
            .as_ref()
            .map_or(layout.intermediate, |map| map.experts[expert].len() * 128);
        ensure!(
            widths.contains(&width),
            "Ergo expert rank width does not match ownership/world"
        );
        let packed = HIDDEN * width / 2;
        planes.push(ExpertPlanes {
            width,
            up_trellis: plane(&loads[0], "tier0_w13", ".trellis", packed)?,
            up_suh: plane(&loads[1], "up_suh", ".suh", HIDDEN * 2)?,
            up_svh: plane(&loads[2], "intermediate_rotations", ".svh", width * 2)?,
            down_trellis: plane(&loads[3], "tier0_w2", ".trellis", packed)?,
            down_suh: plane(&loads[4], "intermediate_rotations", ".suh", width * 2)?,
            down_svh: plane(&loads[5], "down_svh", ".svh", HIDDEN * 2)?,
        });
    }
    Ok(planes)
}

/// One immutable checkpoint-derived resident layer, with exact projection
/// views. The borrow pins its weight arena through launch/graph retirement.
pub(crate) struct PackedLayer<'w, 'a> {
    weights: &'w Exl3Weights<'a>,
    planes: Vec<ExpertPlanes>,
    svh: Buffer,
    expert_map: Buffer,
}

impl<'w, 'a> PackedLayer<'w, 'a> {
    pub(crate) fn bind(weights: &'w Exl3Weights<'a>) -> Result<Self> {
        let layout = &weights.layout;
        let planes = bind_plane_geometry(layout, |idx, at, bytes| {
            sub(weights.buffer(&layout.buffers[idx].name)?, at, bytes)
        })?;
        Ok(Self {
            weights,
            planes,
            svh: weights.buffer("down_svh")?,
            expert_map: weights.buffer("global_to_combined")?,
        })
    }
    /// Serialize sealed local TP1/2 device addresses in native grouped ABI
    /// order. This never reads tensor contents or routes from the device.
    pub(crate) fn grouped_addresses(&self, width: usize, device: i32) -> Result<Vec<u8>> {
        ensure!(matches!(self.weights.layout.world, 1 | 2) && width == 4096/self.weights.layout.world,
            "Ergo grouped EXL3 requires uniform local TP1/2");
        let mut output = Vec::with_capacity(cuteafd_ffi::ergo::EXL3_GROUPED_ADDRESS_BYTES);
        for p in &self.planes {
            ensure!(p.width == width, "Ergo local grouped width differs from packed plane");
            for plane in [p.up_trellis,p.up_suh,p.up_svh,p.down_trellis,p.down_suh,p.down_svh] {
                ensure!(plane.device_id == device && plane.flags == 0 && !plane.ptr.is_null()
                    && plane.ptr as usize % 16 == 0, "Ergo grouped address not a local aligned resident plane");
                output.extend_from_slice(&(plane.ptr as usize as u64).to_le_bytes());
            }
        }
        ensure!(output.len() == cuteafd_ffi::ergo::EXL3_GROUPED_ADDRESS_BYTES,
            "Ergo grouped descriptor table extent differs");
        Ok(output)
    }

}

/// One rank's SCRATCH owners, charged only for the shared serial stream, not
/// for every expert or width class. Route partials and the full decoded input
/// are independent of the gather and restored per-expert result.
pub(crate) struct ErgoRank<'a> {
    library: &'a NativeLibrary,
    kernels: Vec<Exl3Rank<'a>>,
    gather: Exl3Route<'a>,
    scatter: Exl3Route<'a>,
    partials: Vec<(PartialFormat, Exl3Partial<'a>)>,
    wire: Option<V41Exl3Wire<'a>>,
    scratch: Vec<DeviceAllocation<'a>>,
    route_tables: DeviceAllocation<'a>,
    input: Option<DeviceAllocation<'a>>,
    decoded: Option<DeviceAllocation<'a>>,
    gathered: DeviceAllocation<'a>,
    restored: DeviceAllocation<'a>,
    fc2: DeviceAllocation<'a>,
    capacity: usize,
    world: usize,
    cta_limit: usize,
}

impl<'a> ErgoRank<'a> {
    pub(crate) fn validate_exports(
        programs: &'a Programs<'a>,
        world: usize,
        capacity: usize,
        formats: &[PartialFormat],
    ) -> Result<()> {
        let native = cuteafd_loader::families::ergo::NativeSparkFormat::Exl3;
        ensure!(native.supports(world), "{}", native.refusal(world));
        let exported = |name: &str| -> Result<usize> {
            let rows = programs.spec(name)?.capacity_rows as usize;
            ensure!(
                rows >= capacity,
                "Ergo {name} compiled capacity {rows} < admitted {capacity}"
            );
            Ok(rows)
        };
        for width in widths(world)? {
            let name = Exl3Rank::program_name(width);
            Exl3Rank::load(programs, width, exported(&name)?)?;
        }
        for kind in [Exl3RouteKind::Gather, Exl3RouteKind::Scatter] {
            Exl3Route::load(programs, kind, exported(kind.program_name())?)?;
        }
        for &format in formats {
            let name = Exl3Partial::program_name(format);
            Exl3Partial::load(programs, format, exported(&name)?)?;
        }
        Ok(())
    }

    pub(crate) fn load(
        programs: &'a Programs<'a>,
        library: &'a NativeLibrary,
        world: usize,
        capacity: usize,
        ingress: SparkIngress,
        formats: &[PartialFormat],
        cta_limit: usize,
        budget: usize,
    ) -> Result<Self> {
        ensure!(
            (1..=MAX_ROWS).contains(&capacity) && (1..=i32::MAX as usize).contains(&cta_limit),
            "Ergo rank capacity/device limit invalid"
        );
        ensure!(
            !formats.is_empty(),
            "Ergo rank needs admitted phase reply formats"
        );
        ensure!(
            matches!(ingress, SparkIngress::Bf16 | SparkIngress::Fp8K32),
            "Ergo EXL3 supports explicit BF16 or FP8 K32 ingress"
        );
        let widths = widths(world)?;
        let read_capacity = |name: &str| -> Result<usize> {
            let compiled = programs.spec(name)?.capacity_rows as usize;
            ensure!(
                compiled >= capacity,
                "Ergo {name} compiled capacity {compiled} < admitted {capacity}"
            );
            Ok(compiled)
        };
        let kernels = widths
            .iter()
            .map(|&width| {
                let compiled = read_capacity(&Exl3Rank::program_name(width))?;
                Exl3Rank::load(programs, width, compiled)
            })
            .collect::<Result<Vec<_>>>()?;
        let gather = Exl3Route::load(
            programs,
            Exl3RouteKind::Gather,
            read_capacity(Exl3RouteKind::Gather.program_name())?,
        )?;
        let scatter = Exl3Route::load(
            programs,
            Exl3RouteKind::Scatter,
            read_capacity(Exl3RouteKind::Scatter.program_name())?,
        )?;
        let mut partials = Vec::new();
        for &format in formats {
            if partials.iter().any(|(f, _)| *f == format) {
                continue;
            }
            let compiled = read_capacity(&Exl3Partial::program_name(format))?;
            partials.push((format, Exl3Partial::load(programs, format, compiled)?));
        }
        let largest = *widths.last().context("Ergo rank widths empty")?;
        let extents = exl3_rank_scratch_extents(largest, capacity)?;
        let fp8 = ingress == SparkIngress::Fp8K32;
        let bytes =
            extents.iter().sum::<usize>() + cuteafd_ffi::ergo::exl3_rank_io_bytes(capacity, fp8)?;
        ensure!(
            bytes <= budget,
            "Ergo EXL3 rank scratch {bytes} exceeds admitted {budget}"
        );
        let names = [
            "up-rotated",
            "down-rotated",
            "rotation-table",
            "up-scales",
            "down-scales",
            "split-partial",
            "up-accum",
            "activation",
            "down-accum",
        ];
        // Static named allocations: one owner for each native scratch key.
        let tags = [
            Tag::workspace("experts/ergo-exl3-up-rotated"),
            Tag::workspace("experts/ergo-exl3-down-rotated"),
            Tag::workspace("experts/ergo-exl3-rotation-table"),
            Tag::workspace("experts/ergo-exl3-up-scales"),
            Tag::workspace("experts/ergo-exl3-down-scales"),
            Tag::workspace("experts/ergo-exl3-split-partial"),
            Tag::workspace("experts/ergo-exl3-up-accum"),
            Tag::workspace("experts/ergo-exl3-activation"),
            Tag::workspace("experts/ergo-exl3-down-accum"),
        ];
        let scratch = extents
            .into_iter()
            .zip(tags)
            .zip(names)
            .map(|((bytes, tag), name)| {
                DeviceAllocation::new(library, bytes, tag)
                    .with_context(|| format!("allocating Ergo {name}"))
            })
            .collect::<Result<Vec<_>>>()?;
        let route_tables = DeviceAllocation::new(
            library,
            RouteStaging::bytes(capacity),
            Tag::workspace("experts/ergo-exl3-route-tables"),
        )?;
        let (wire, input, decoded) = if fp8 {
            (
                Some(library.v41_exl3_wire()?),
                Some(DeviceAllocation::new(
                    library,
                    capacity * HIDDEN * 33 / 32,
                    Tag::workspace("experts/ergo-exl3-wire-input"),
                )?),
                Some(DeviceAllocation::new(
                    library,
                    capacity * HIDDEN * 2,
                    Tag::workspace("experts/ergo-exl3-decoded"),
                )?),
            )
        } else {
            (None, None, None)
        };
        Ok(Self {
            library,
            kernels,
            gather,
            scatter,
            partials,
            wire,
            scratch,
            route_tables,
            input,
            decoded,
            gathered: DeviceAllocation::new(
                library,
                capacity * HIDDEN * 2,
                Tag::workspace("experts/ergo-exl3-gather"),
            )?,
            restored: DeviceAllocation::new(
                library,
                capacity * HIDDEN * 4,
                Tag::workspace("experts/ergo-exl3-restored"),
            )?,
            fc2: DeviceAllocation::new(
                library,
                capacity * TOPK * HIDDEN * 4,
                Tag::workspace("experts/ergo-exl3-fc2"),
            )?,
            capacity,
            world,
            cta_limit,
        })
    }

    /// Submit the entire rank on the caller's shared owner stream.
    ///
    /// # Safety
    /// The program, packed weights, slot-pinned staging and both input/output
    /// views remain live until the unit fence.
    ///
    /// In normal serving (`audit.is_none()`, i.e. `SparkWorker::tap_audit.is_none()`),
    /// all scratch consumers are ordered on `stream` with zero host waits and zero
    /// device allocations.
    ///
    /// In opt-in diagnostic mode (`PROFILE=ergo-tap-audit`, `CUTEAFD_ERGO_TAP_AUDIT=1`,
    /// `audit.is_some()`), `ErgoTapAudit::capture_expert` intentionally issues
    /// stream-ordered synchronous `NativeLibrary::copy_d2h` (`cudaMemcpyAsync(..., stream)`
    /// followed by `cudaStreamSynchronize(stream)` on the owner stream only, never
    /// device-wide) immediately after each expert launch. That guarantees the reused
    /// scratch buffers (`up_accum`, `activation`, `down_rotated`, `down_accum`) are
    /// completely copied into host `Vec`s before `copy_d2h` returns and before the next
    /// expert iteration or any subsequent wave launches on `stream` (zero extra GPU
    /// allocations, zero scratch overwrite race).
    ///
    /// Host-known routes only (e.g. Spark wire requests or explicit device
    /// qualification panels), not a captured local router.
    pub(crate) unsafe fn enqueue(
        &self,
        layer: &PackedLayer<'_, 'a>,
        groups: &RouteGroups,
        staging: &mut RouteStaging<'a>,
        input: Buffer,
        output: Buffer,
        format: PartialFormat,
        stream: *mut c_void,
        mut audit: Option<&mut super::ergo_tap_audit::WaveAuditContext<'_>>,
    ) -> Result<()> {
        let rows = groups.rows();
        ensure!(
            layer.weights.layout.world == self.world && rows <= self.capacity,
            "Ergo rank layer/world/live extent mismatch"
        );
        ensure!(
            input.device_id == self.route_tables.buffer.device_id
                && output.device_id == input.device_id
                && matches!(
                    output.flags,
                    0 | cuteafd_ffi::CUTEAFD_DEVICE_BUFFER_FLAG_MAPPED_HOST
                )
                && output.bytes >= rows * TOPK * format.row_bytes(),
            "Ergo rank output/input device/extent contract violated"
        );
        let partial = self
            .partials
            .iter()
            .find(|(f, _)| *f == format)
            .context("Ergo reply format not admitted")?;
        let x = if let Some(wire) = &self.wire {
            let bytes = rows * HIDDEN * 33 / 32;
            ensure!(
                input.bytes >= bytes,
                "Ergo FP8 input shorter than request extent"
            );
            let wire_input = self
                .input
                .as_ref()
                .context("Ergo wire owner missing")?
                .buffer;
            let decoded = self
                .decoded
                .as_ref()
                .context("Ergo decoded owner missing")?
                .buffer;
            // Prefer a direct native device input. A mapped request's flags
            // or alignment can require a stream-ordered device copy.
            let native = if input.flags == 0 && input.ptr as usize % 16 == 0 {
                input
            } else {
                unsafe {
                    self.library
                        .copy_d2d_async(wire_input, input, bytes, stream)?;
                }
                wire_input
            };
            unsafe {
                wire.decode(native, decoded, rows, stream)?;
            }
            decoded
        } else {
            input
        };

        let (ids, slots, row_map) =
            unsafe { staging.upload(groups, self.route_tables.buffer, stream)? };
        // Every slot is uniquely initialized through scatter; no masked
        // routing slots are legal in the canonical protocol.
        for (expert, p) in layer.planes.iter().enumerate() {
            let group = groups.group(expert);
            if group.is_empty() {
                continue;
            }
            let n = group.len();
            let slots = sub(slots, group.start * 4, n * 4)?;
            let kernel = self
                .kernels
                .iter()
                .find(|k| k.width() == p.width)
                .context("Ergo packed expert width not admitted")?;
            unsafe {
                self.gather.launch(
                    &Exl3RouteBatch {
                        rows: n,
                        region_rows: rows,
                        cta_limit: self.cta_limit,
                        source: x,
                        slots,
                        output: self.gathered.buffer,
                    },
                    stream,
                )?;
                let s = |i: usize| self.scratch[i].buffer;
                kernel.launch(
                    &Exl3RankBatch {
                        rows: n,
                        cta_limit: self.cta_limit,
                        x: self.gathered.buffer,
                        up_trellis: p.up_trellis,
                        up_suh: p.up_suh,
                        up_svh: p.up_svh,
                        down_trellis: p.down_trellis,
                        down_suh: p.down_suh,
                        down_svh: p.down_svh,
                        up_rotated: s(0),
                        down_rotated: s(1),
                        rotation_table: s(2),
                        up_scales: s(3),
                        down_scales: s(4),
                        partial: s(5),
                        up_accum: s(6),
                        activation: s(7),
                        down_accum: s(8),
                        output: self.restored.buffer,
                    },
                    stream,
                )?;
                self.scatter.launch(
                    &Exl3RouteBatch {
                        rows: n,
                        region_rows: rows,
                        cta_limit: self.cta_limit,
                        source: self.restored.buffer,
                        slots,
                        output: self.fc2.buffer,
                    },
                    stream,
                )?;
                // Opt-in diagnostic capture (`PROFILE=ergo-tap-audit`, `tap_audit.is_some()`):
                // skipped completely in normal serving (`audit.is_none()` -> zero host waits).
                // `capture_expert` uses stream-ordered synchronous `NativeLibrary::copy_d2h`
                // (`cudaMemcpyAsync` + `cudaStreamSynchronize(stream)`), so the reused scratch
                // buffers are fully snapshotted before the next expert kernel or wave launches
                // on `stream`.
                if let Some(ctx) = audit.as_deref_mut() {
                    let row_metas = groups.slots[group.clone()]
                        .iter()
                        .map(|&slot| ctx.row_metas[(slot as usize) / TOPK])
                        .collect();
                    ctx.audit.capture_expert(
                        self.library,
                        ctx.layer,
                        expert,
                        p.width,
                        n,
                        row_metas,
                        p.up_svh,
                        p.down_suh,
                        p.down_svh,
                        s(6), // up_accum (F32)
                        s(7), // activation (BF16)
                        s(1), // down_rotated (FP16)
                        s(8), // down_accum (F32)
                        stream,
                    )?;
                }
            }
        }
        // Restored F32 rank output: Exl3Partial's rotated=false program writes
        // only the selected phase's unweighted wire records. No double rotation.
        unsafe {
            partial.1.launch(
                &Exl3PartialBatch {
                    region_rows: rows,
                    rows,
                    local_experts: EXPERTS,
                    fc2: self.fc2.buffer,
                    svh: layer.svh,
                    ids,
                    expert_map: layer.expert_map,
                    row_map,
                    out: output,
                },
                stream,
            )
        }
    }
}

/// Spark's EXL3 adapter reuses the worker service's pending-unit FIFO and
/// phase owner. Units queue separately (no invented row-addressed merged
/// export), retaining each request/send slot until its own shared fence.
pub(crate) struct SparkWorker<'w, 'a> {
    // Stream first: cancellation drains before any borrowed weight or staging
    // owner is released.
    stream: crate::shared::memory::LoadStream<'a>,
    rank: ErgoRank<'a>,
    pending: super::super::execution::timing::PendingUnits<'a>,
    staging: Vec<RouteStaging<'a>>,
    layers: Vec<PackedLayer<'w, 'a>>,
    layer: usize,
    extent: cuteafd_core::OwnerExtent,
    reply: crate::families::ergo::operators::Reply,
    format: PartialFormat,
    tap_audit: Option<super::ergo_tap_audit::ErgoTapAudit>,
}

impl<'w, 'a> SparkWorker<'w, 'a> {
    pub(crate) fn new(
        programs: &'a Programs<'a>,
        library: &'a NativeLibrary,
        weights: &'w [Exl3Weights<'a>],
        world: usize,
        extent: cuteafd_core::OwnerExtent,
        admitted: usize,
    ) -> Result<Self> {
        ensure!(
            !weights.is_empty(),
            "Ergo Spark owner lacks resident layers"
        );
        let policy = cuteafd_loader::families::ergo::replies::ErgoPartialPolicy::from_formats(
            cuteafd_core::spark_reply::requested(),
            cuteafd_loader::families::ergo::NativeSparkFormat::Exl3,
        );
        let prefill = matches!(extent.owner, cuteafd_core::ExecutionOwner::Prefill);
        let reply = crate::families::ergo::operators::Reply::spark(policy, prefill);
        let format = PartialFormat::from_reply_format(policy.phase_format(prefill).into())?;
        let rank = ErgoRank::load(
            programs,
            library,
            world,
            extent.capacity as usize,
            SparkIngress::Fp8K32,
            &[format],
            library
                .sm_count()?
                .checked_mul(4)
                .context("Ergo CTA limit overflow")?,
            admitted,
        )?;
        let layers = weights
            .iter()
            .map(PackedLayer::bind)
            .collect::<Result<Vec<_>>>()?;
        let staging = (0..extent.buffered_units as usize)
            .map(|_| RouteStaging::new(library, extent.staging_rows as usize))
            .collect::<Result<Vec<_>>>()?;
        let pending = super::super::execution::timing::PendingUnits::for_owner(
            library,
            extent.buffered_units as usize,
            extent.owner,
        )?;
        let stream = crate::shared::memory::LoadStream {
            library,
            raw: library.cuda_stream_create()?,
        };
        let resident_layers: Vec<usize> = weights
            .iter()
            .filter_map(|w| match w.layout.layer {
                cuteafd_loader::V41Exl3Layer::Backbone(layer) => Some(layer),
                cuteafd_loader::V41Exl3Layer::Dspark(_) => None,
            })
            .collect();
        let tap_audit = super::ergo_tap_audit::ErgoTapAudit::from_env(
            weights[0].layout.rank,
            world,
            extent.owner,
            &resident_layers,
        )?;
        Ok(Self {
            stream,
            rank,
            pending,
            staging,
            layers,
            layer: 0,
            extent,
            reply,
            format,
            tap_audit,
        })
    }

    pub(crate) fn defer(
        &self,
        units: usize,
        rows: usize,
        owner: cuteafd_core::ExecutionOwner,
    ) -> Result<()> {
        ensure!(
            units == self.extent.buffered_units as usize
                && rows == self.extent.staging_rows as usize
                && owner == self.extent.owner,
            "Ergo Spark deferred owner differs from sealed extent"
        );
        Ok(())
    }
    pub(crate) fn bind_layer(&mut self, index: usize) -> Result<()> {
        ensure!(
            index < self.layers.len(),
            "Ergo Spark layer is not resident"
        );
        self.layer = index;
        Ok(())
    }
    pub(crate) fn unit_ready(&self) -> Result<bool> {
        self.pending.ready()
    }
    pub(crate) fn complete(&mut self) -> Result<Option<super::super::execution::timing::UnitPace>> {
        Ok(self.pending.pop()?.map(|(_, pace)| pace))
    }
    pub(crate) fn stream_idle(&self) -> Result<bool> {
        // SAFETY: the owned stream is live.
        unsafe { self.stream.library.cuda_stream_query(self.stream.raw) }
    }
    pub(crate) fn synchronize(&self) -> Result<()> {
        // SAFETY: the owned stream and scratch are live.
        unsafe { self.stream.library.cuda_stream_synchronize(self.stream.raw) }
    }
    /// All partial replies need a retained device-visible mapped response; no
    /// host-copy fallback (identical contract to shared EXL3 partial replies).
    ///
    /// # Safety
    /// The transport owns input and output until this unit's shared fence.
    pub(crate) unsafe fn execute_mapped_request(
        &mut self,
        request: &cuteafd_transport::expert::BackboneRequest<'_>,
        executor_id: u64,
        slot: Buffer,
        hidden: Option<Buffer>,
    ) -> Result<Option<cuteafd_transport::ExpertProtocolV2DeviceResponseRef<'static>>> {
        let Some(input) = hidden else {
            return Ok(None);
        };
        if !request.permits_device_response() {
            return Ok(None);
        }
        let expected = self.layers[self.layer].weights.layout.layer;
        ensure!(
            matches!(expected, cuteafd_loader::V41Exl3Layer::Backbone(layer)
            if layer == request.layer() as usize),
            "Ergo request layer/weight mismatch"
        );
        request.require_input_dtype(cuteafd_transport::ExpertV2Dtype::Fp8E4m3Ue8m0K32 as u32)?;
        let rows = request.rows() as usize;
        ensure!(
            rows <= self.extent.capacity as usize && rows <= self.extent.staging_rows as usize,
            "Ergo request exceeds sealed owner/staging rows"
        );
        let plan = request
            .partial_plan()?
            .context("Ergo needs per-expert partial reply plan")?;
        self.reply.validate_wire(&plan, rows)?;
        let bytes = request.plane_bytes()?;
        let prefix = cuteafd_transport::EXPERT_PROTOCOL_V2_RESPONSE_HEADER_LEN;
        if !prefix.checked_add(bytes).is_some_and(|n| n <= slot.bytes) {
            return Ok(None);
        }
        let output = sub(slot, prefix, bytes)?;
        let response = request.response_device(executor_id, output)?;
        let groups = RouteGroups::from_request(request)?;
        let index = self.pending.next_slot()?;
        let mut wave_audit = match self.tap_audit.as_mut() {
            Some(audit) => super::ergo_tap_audit::WaveAuditContext::from_request(audit, request)?,
            None => None,
        };
        // SAFETY: the shared service retains input, response slot and pinned
        // staging through the pending-unit event. Every scratch consumer is
        // ordered on the same owner stream (zero host wait when `tap_audit` is
        // `None`; stream-ordered synchronous `copy_d2h` on `self.stream.raw`
        // only when opt-in `PROFILE=ergo-tap-audit` is enabled).
        let submitted = unsafe {
            self.pending
                .arrive(self.stream.raw)
                .and_then(|()| {
                    self.rank.enqueue(
                        &self.layers[self.layer],
                        &groups,
                        &mut self.staging[index],
                        input,
                        output,
                        self.format,
                        self.stream.raw,
                        wave_audit.as_mut(),
                    )
                })
                .and_then(|()| {
                    self.pending.record(
                        (
                            request.request_id(),
                            request.layer(),
                            request.rows(),
                            executor_id,
                        ),
                        self.stream.raw,
                    )
                })
        };
        if let Err(error) = submitted {
            // Once any work may have queued, do not let its caller release
            // borrowed transport buffers until all readers/writers retire.
            crate::shared::decode_graph::fatal_drain(
                self.synchronize(),
                "Ergo Spark rank submission",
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
    fn single_tier_ergo_exl3_binds_exact_ungated_planes_and_rejects_mismatches() -> Result<()> {
        use cuteafd_loader::{
            plan::testing::write_ergo_mc_snapshot, Exl3Codebook, V41Exl3Layer,
            V41Exl3ResidentBuffer,
        };
        let dir = tempfile::tempdir()?;
        write_ergo_mc_snapshot(dir.path());
        let catalog = cuteafd_loader::read_expert_catalog(dir.path())?;
        let manifest = catalog.exl3().context("Ergo EXL3 fixture lacks manifest")?;
        let layer = V41Exl3Layer::Backbone(1);
        for world in [1, 2, 4, 6, 8] {
            for rank in 0..world {
                let layout = manifest.balanced_residency(layer, world, rank)?;
                assert_eq!(layout.codebook, Exl3Codebook::Mul1);
                assert_eq!(layout.tiers, [4]);
                assert_eq!(layout.projection_counts, [[0, EXPERTS, EXPERTS]]);
                let descriptor = layout.buffers.iter().find(|b| b.name == "descriptor_map").unwrap();
                let rows = if world == 6 { 7 } else { 3 };
                assert_eq!(descriptor.bytes, rows * EXPERTS * 4);
                assert_eq!(descriptor.initial_words.len(), rows * EXPERTS);
                assert!(descriptor.initial_words[..EXPERTS].iter().all(|&word| word == -1));
                let bound = bind_plane_geometry(&layout, |owner, offset, bytes| Ok((owner, offset, bytes)))?;
                assert_eq!(bound.len(), EXPERTS);
                let mut counts = std::collections::BTreeMap::new();
                for (expert, p) in bound.iter().enumerate() {
                    *counts.entry(p.width).or_insert(0) += 1;
                    for (i, (owner, offset, bytes)) in [p.up_trellis, p.up_suh, p.up_svh,
                        p.down_trellis, p.down_suh, p.down_svh].into_iter().enumerate()
                    {
                        let load = &layout.loads[expert * 6 + i];
                        assert_eq!(load.destinations, [(owner, offset)]);
                        let stored_bytes = if i == 2 || i == 4 { layout.intermediate * 2 } else { bytes };
                        assert_eq!(load.bytes, stored_bytes);
                        assert!(bytes <= stored_bytes && offset + stored_bytes <= layout.buffers[owner].bytes);
                    }
                    assert_eq!(p.up_trellis.2, HIDDEN * p.width / 2);
                    assert_eq!(p.down_trellis.2, HIDDEN * p.width / 2);
                    assert_eq!(p.up_suh.2, HIDDEN * 2);
                    assert_eq!(p.down_svh.2, HIDDEN * 2);
                    assert_eq!(p.up_svh.2, p.width * 2);
                    assert_eq!(p.down_suh.2, p.width * 2);
                }
                assert_eq!(counts.keys().copied().collect::<Vec<_>>(), widths(world)?);
            }
        }

        let mut layout = manifest.balanced_residency(layer, 6, 0)?;
        let rejected = |layout: &cuteafd_loader::V41Exl3Residency| {
            bind_plane_geometry(layout, |_, _, _| Ok(())).is_err()
        };
        layout.ergo_unit_major = false;
        assert!(rejected(&layout));
        layout.ergo_unit_major = true;
        layout.tiers.push(3);
        assert!(rejected(&layout));
        layout.tiers.pop();
        layout.projection_counts[0][0] = 1;
        assert!(rejected(&layout));
        layout.projection_counts[0][0] = 0;
        layout.buffers.push(V41Exl3ResidentBuffer {
            name: "gate_suh".into(), bytes: HIDDEN * 2, initial_words: vec![],
        });
        assert!(rejected(&layout));
        layout.buffers.pop();
        // Up-scale extent and owner are validated before actual device views.
        layout.loads[1].bytes += 2;
        assert!(rejected(&layout));
        layout.loads[1].bytes -= 2;
        let (owner, offset) = layout.loads[1].destinations[0];
        layout.loads[1].destinations[0] = (owner, layout.buffers[owner].bytes);
        assert!(rejected(&layout));
        layout.loads[1].destinations[0] = layout.loads[5].destinations[0];
        assert!(rejected(&layout));
        layout.loads[1].destinations[0] = (owner, offset);
        layout.loads[2].bytes += 2;
        assert!(rejected(&layout));
        layout.loads[2].bytes -= 4;
        assert!(rejected(&layout));
        layout.loads[2].bytes += 2;
        assert!(!rejected(&layout));
        Ok(())
    }

    #[test]
    fn tp6_widths_are_actual_owned_h128_blocks_not_max_width_padding() -> Result<()> {
        use cuteafd_core::tp_units::{RankUnits, UnitRule};
        assert_eq!(widths(6)?, [640, 768]);
        for layer in [1, 63] {
            let maps = (0..6)
                .map(|rank| RankUnits::new(UnitRule::Rotated, EXPERTS, 4096, 128, layer, 6, rank))
                .collect::<Result<Vec<_>, _>>()?;
            for expert in 0..EXPERTS {
                let mut all = vec![];
                for map in &maps {
                    assert!(widths(6)?.contains(&(map.experts[expert].len() * 128)));
                    all.extend_from_slice(&map.experts[expert]);
                }
                all.sort_unstable();
                assert_eq!(all, (0..32).collect::<Vec<_>>());
            }
        }
        assert!(widths(3).is_err());
        assert!(widths(5).is_err());
        Ok(())
    }
    #[test]
    fn grouping_covers_exact_slots_and_rejects_duplicates() -> Result<()> {
        // Exhaustive canonical route-slot geometry, not a numerical fixture.
        let rows = EXPERTS;
        let ids = (0..rows)
            .flat_map(|row| (0..TOPK).map(move |slot| ((row + slot) % EXPERTS) as i32))
            .collect::<Vec<_>>();
        let groups = RouteGroups::from_ids(&ids, rows)?;
        let mut visited = groups.slots.clone();
        visited.sort_unstable();
        assert_eq!(
            visited,
            (0..rows * TOPK).map(|n| n as i32).collect::<Vec<_>>()
        );
        for expert in 0..EXPERTS {
            let slots = &groups.slots[groups.group(expert)];
            assert!(slots.windows(2).all(|w| w[0] < w[1]));
            assert!(
                slots
                    .iter()
                    .all(|&slot| ids[slot as usize] == expert as i32)
            );
        }
        let mut duplicate = ids;
        duplicate[1] = duplicate[0];
        assert!(RouteGroups::from_ids(&duplicate, rows).is_err());
        Ok(())
    }
}
