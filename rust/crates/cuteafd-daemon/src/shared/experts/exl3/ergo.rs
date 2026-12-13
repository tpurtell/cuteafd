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
    /// Pack `groups` into this slot's pinned tables (ids, grouped slots, row
    /// map). The caller's shared pending-unit queue owns the slot exclusively
    /// until its unit fence, so no queued copy still reads these bytes.
    pub(crate) fn pack(&mut self, groups: &RouteGroups) -> Result<()> {
        ensure!(groups.rows <= self.capacity, "Ergo route staging too small");
        let route_bytes = self.capacity * TOPK * 4;
        let route_live = groups.ids.len() * 4;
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
        Ok(())
    }

    /// Queue the upload of the packed tables of `rows` rows into the rank's
    /// device tables (planes of `plane_rows` rows) at wave row `first`.
    ///
    /// # Safety
    /// The slot stays owned until its unit fence; device destinations are
    /// reused on one stream. This function neither waits nor allocates.
    unsafe fn upload(
        &self,
        rows: usize,
        device: Buffer,
        plane_rows: usize,
        first: usize,
        stream: *mut c_void,
    ) -> Result<(Buffer, Buffer, Buffer)> {
        ensure!(
            rows <= self.capacity && first.checked_add(rows).is_some_and(|end| end <= plane_rows),
            "Ergo route staging outside its member rows"
        );
        let route_bytes = self.capacity * TOPK * 4;
        let plane = plane_rows * TOPK * 4;
        let route_live = rows * TOPK * 4;
        let dest = [
            sub(device, first * TOPK * 4, route_live)?,
            sub(device, plane + first * TOPK * 4, route_live)?,
            sub(device, 2 * plane + first * 4, rows * 4)?,
        ];
        let source = [
            host_sub(self.bytes.buffer, 0, route_live)?,
            host_sub(self.bytes.buffer, route_bytes, route_live)?,
            host_sub(self.bytes.buffer, 2 * route_bytes, rows * 4)?,
        ];
        // SAFETY: the worker retains the three disjoint pinned sources until
        // its unit fence; device destinations are reused on one stream.
        unsafe {
            self.bytes.library.copy_host_buffers_h2d_batch_async(
                &dest,
                &source,
                &[route_live, route_live, rows * 4],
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

/// One expert's rank launches over a wave's members: each launch holds at
/// most `capacity` rows, listed as `(member, group start, rows, gathered
/// row)` parts in member order, then its total rows. A lone member whose
/// group fits is exactly its singleton launch; a group above the capacity
/// splits (the rank arithmetic is per row, independent of the row count).
pub(crate) fn expert_chunks(groups: &[&RouteGroups], expert: usize, capacity: usize)
    -> Vec<(Vec<(usize, usize, usize, usize)>, usize)> {
    let mut chunks = Vec::new();
    let (mut parts, mut filled) = (Vec::new(), 0);
    for (member, groups) in groups.iter().enumerate() {
        let group = groups.group(expert);
        let mut start = group.start;
        while start < group.end {
            let take = (group.end - start).min(capacity - filled);
            parts.push((member, start, take, filled));
            (start, filled) = (start + take, filled + take);
            if filled == capacity {
                chunks.push((std::mem::take(&mut parts), filled));
                filled = 0;
            }
        }
    }
    if filled > 0 {
        chunks.push((parts, filled));
    }
    chunks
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
    /// Rows of one launch: the gather, rank and restored planes.
    capacity: usize,
    /// Rows of the widest wave (at least `capacity`): the route tables, the
    /// decoded input and the FC2 plane every member's reply reads.
    wave_rows: usize,
    world: usize,
    cta_limit: usize,
}

/// One unit of a rank wave: its host-grouped routes and packed pinned tables,
/// its own input rows (K32 wire or BF16) and reply payload, and its first wave
/// row. Members occupy consecutive wave rows in staging order.
pub(crate) struct RankMember<'s, 'a> {
    pub(crate) groups: &'s RouteGroups,
    pub(crate) staging: &'s RouteStaging<'a>,
    pub(crate) input: Buffer,
    pub(crate) output: Buffer,
    pub(crate) first: usize,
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
        wave_rows: usize,
        ingress: SparkIngress,
        formats: &[PartialFormat],
        cta_limit: usize,
        budget: usize,
    ) -> Result<Self> {
        ensure!(
            (1..=MAX_ROWS).contains(&capacity) && (1..=i32::MAX as usize).contains(&cta_limit)
                && wave_rows >= capacity,
            "Ergo rank capacity/wave rows/device limit invalid"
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
        let bytes = extents.iter().sum::<usize>()
            + cuteafd_ffi::ergo::exl3_rank_io_bytes(capacity, fp8)?
            + (wave_rows - capacity) * cuteafd_ffi::ergo::exl3_rank_wave_row_bytes(fp8);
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
            RouteStaging::bytes(wave_rows),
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
                    wave_rows * HIDDEN * 2,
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
                wave_rows * TOPK * HIDDEN * 4,
                Tag::workspace("experts/ergo-exl3-fc2"),
            )?,
            capacity,
            wave_rows,
            world,
            cta_limit,
        })
    }

    /// The decoded BF16 plane of the widest wave (wire ingress only): merged
    /// members decode into their own consecutive rows of it.
    pub(crate) fn decoded_plane(&self) -> Option<Buffer> {
        self.decoded.as_ref().map(|plane| plane.buffer)
    }

    /// Submit one wave of `members` on the caller's shared owner stream: each
    /// member's input is decoded into its own wave rows and gathered by its
    /// own region and slots; every expert's rank runs once over the members'
    /// concatenated rows (in chunks of at most the per-launch capacity) and
    /// scatters back into each member's own FC2 rows; then each member's
    /// reply epilogue writes its own payload. The rank arithmetic is one fixed
    /// M16 route at every row count, so a member's reply equals its singleton
    /// launch byte for byte (a lone member is exactly the singleton launch).
    ///
    /// # Safety
    /// The program, packed weights, every member's slot-pinned staging and
    /// input/output views remain live until the members' unit fences. All
    /// scratch consumers are ordered on this stream; no host wait or device
    /// allocation occurs here. Host-known routes only (e.g. Spark wire
    /// requests or explicit device qualification panels), not a captured
    /// local router.
    pub(crate) unsafe fn enqueue(
        &self,
        layer: &PackedLayer<'_, 'a>,
        members: &[RankMember<'_, 'a>],
        format: PartialFormat,
        stream: *mut c_void,
    ) -> Result<()> {
        ensure!(
            layer.weights.layout.world == self.world && !members.is_empty(),
            "Ergo rank layer/world mismatch or empty wave"
        );
        let partial = self
            .partials
            .iter()
            .find(|(f, _)| *f == format)
            .context("Ergo reply format not admitted")?;
        let mut sources = Vec::with_capacity(members.len());
        let mut next = 0;
        for member in members {
            let (rows, input, output) = (member.groups.rows(), member.input, member.output);
            ensure!(
                member.first == next && rows <= self.capacity
                    && member.first.checked_add(rows).is_some_and(|end| end <= self.wave_rows),
                "Ergo rank members must take consecutive wave rows within the admitted extent"
            );
            next += rows;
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
                let decoded = sub(
                    self.decoded.as_ref().context("Ergo decoded owner missing")?.buffer,
                    member.first * HIDDEN * 2,
                    rows * HIDDEN * 2,
                )?;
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
            let (ids, slots, row_map) = unsafe {
                member.staging.upload(rows, self.route_tables.buffer, self.wave_rows, member.first, stream)?
            };
            let fc2 = sub(self.fc2.buffer, member.first * TOPK * HIDDEN * 4, rows * TOPK * HIDDEN * 4)?;
            sources.push((x, ids, slots, row_map, fc2));
        }
        // Every slot is uniquely initialized through scatter; no masked
        // routing slots are legal in the canonical protocol.
        let groups = members.iter().map(|member| member.groups).collect::<Vec<_>>();
        for (expert, p) in layer.planes.iter().enumerate() {
            let kernel = self
                .kernels
                .iter()
                .find(|k| k.width() == p.width)
                .context("Ergo packed expert width not admitted")?;
            for (parts, rows) in expert_chunks(&groups, expert, self.capacity) {
                unsafe { self.launch_chunk(kernel, p, members, &sources, &parts, rows, stream)? };
            }
        }
        // Restored F32 rank output: Exl3Partial's rotated=false program writes
        // only the selected phase's unweighted wire records. No double rotation.
        for (member, &(_, ids, _, row_map, fc2)) in members.iter().zip(&sources) {
            let rows = member.groups.rows();
            unsafe {
                partial.1.launch(
                    &Exl3PartialBatch {
                        region_rows: rows,
                        rows,
                        local_experts: EXPERTS,
                        fc2,
                        svh: layer.svh,
                        ids,
                        expert_map: layer.expert_map,
                        row_map,
                        out: member.output,
                    },
                    stream,
                )?;
            }
        }
        Ok(())
    }

    /// One expert's rank over `rows` gathered rows: each `(member, group
    /// start, rows, gathered row)` part gathers from its member's region and
    /// scatters back into its member's FC2.
    ///
    /// # Safety
    /// As [`Self::enqueue`].
    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_chunk(
        &self,
        kernel: &Exl3Rank<'a>,
        p: &ExpertPlanes,
        members: &[RankMember<'_, 'a>],
        sources: &[(Buffer, Buffer, Buffer, Buffer, Buffer)],
        parts: &[(usize, usize, usize, usize)],
        rows: usize,
        stream: *mut c_void,
    ) -> Result<()> {
        for &(member, start, n, at) in parts {
            let (x, _, slots, _, _) = sources[member];
            unsafe {
                self.gather.launch(
                    &Exl3RouteBatch {
                        rows: n,
                        region_rows: members[member].groups.rows(),
                        cta_limit: self.cta_limit,
                        source: x,
                        slots: sub(slots, start * 4, n * 4)?,
                        output: sub(self.gathered.buffer, at * HIDDEN * 2, n * HIDDEN * 2)?,
                    },
                    stream,
                )?;
            }
        }
        let s = |i: usize| self.scratch[i].buffer;
        unsafe {
            kernel.launch(
                &Exl3RankBatch {
                    rows,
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
        }
        for &(member, start, n, at) in parts {
            let (_, _, slots, _, fc2) = sources[member];
            unsafe {
                self.scatter.launch(
                    &Exl3RouteBatch {
                        rows: n,
                        region_rows: members[member].groups.rows(),
                        cta_limit: self.cta_limit,
                        source: sub(self.restored.buffer, at * HIDDEN * 4, n * HIDDEN * 4)?,
                        slots: sub(slots, start * 4, n * 4)?,
                        output: fc2,
                    },
                    stream,
                )?;
            }
        }
        Ok(())
    }
}

/// One queued unit's pinned route tables and its host grouping (read again
/// by a merged wave's per-expert launches).
pub(crate) struct RouteSlot<'a> {
    staging: RouteStaging<'a>,
    groups: Option<RouteGroups>,
}

/// Ergo's per-slot host grouping as shared wave-staging routes: `pack`
/// groups and packs each staged unit's routes into its own pinned slot. The
/// rank launch uploads each member's grouped tables at its own wave rows, and
/// route weights belong exclusively to CoordinatorCombine, so the shared
/// id/weight planes carry nothing for Ergo.
struct ErgoRoutes<'s, 'a> {
    slots: &'s std::cell::RefCell<Vec<RouteSlot<'a>>>,
}

impl<'a> super::super::execution::waves::UnitRoutes<'a> for ErgoRoutes<'_, 'a> {
    fn pack(&mut self, slot: usize, request: &cuteafd_transport::expert::BackboneRequest<'_>) -> Result<()> {
        let groups = RouteGroups::from_request(request)?;
        let mut slots = self.slots.borrow_mut();
        let entry = slots.get_mut(slot).context("Ergo route staging slot")?;
        entry.staging.pack(&groups)?;
        entry.groups = Some(groups);
        Ok(())
    }
    unsafe fn upload(&self, slot: usize, count: usize, _ids: Buffer, _weights: Buffer,
        _stream: *mut c_void) -> Result<()> {
        let slots = self.slots.borrow();
        let groups = slots.get(slot).and_then(|entry| entry.groups.as_ref()).context("Ergo staged slot has no routes")?;
        ensure!(groups.rows() * TOPK == count, "Ergo staged routes differ from the packed slot");
        Ok(())
    }
}

/// Queue one Ergo wave: every member's rows run through the shared rank
/// launch, a lone member exactly as its singleton unit.
fn launch_ergo_wave<'a>(rank: &ErgoRank<'a>, layers: &[PackedLayer<'_, 'a>],
    slots: &std::cell::RefCell<Vec<RouteSlot<'a>>>, format: PartialFormat, stream: *mut c_void,
    wave: &super::super::execution::waves::Wave<'_>) -> Result<()> {
    let slots = slots.borrow();
    let members = wave.member_rows().map(|(member, first, rows)| {
        let entry = slots.get(member.slot).context("Ergo wave member slot")?;
        let groups = entry.groups.as_ref().context("Ergo wave member has no packed routes")?;
        ensure!(groups.rows() == rows && member.partial.is_some(),
            "Ergo wave member rows or reply mode differ from its staged unit");
        Ok(RankMember { groups, staging: &entry.staging, input: member.input, output: member.output, first })
    }).collect::<Result<Vec<_>>>()?;
    let layer = layers.get(wave.layer).context("Ergo wave layer is not resident")?;
    // SAFETY: every member's staged slice, reply and pinned slot stay retained
    // through the member fences the shared staging records after this launch.
    unsafe { rank.enqueue(layer, &members, format, stream) }
}

/// Spark's EXL3 adapter reuses the worker service's pending-unit FIFO and
/// phase owner, retaining each request/send slot until its own shared fence.
/// A prefill owner stages units in the shared wave staging (#664): a merged
/// wave reads every expert's weights once for both members.
pub(crate) struct SparkWorker<'w, 'a> {
    // Stream first: cancellation drains before any borrowed weight or staging
    // owner is released.
    stream: crate::shared::memory::LoadStream<'a>,
    /// Merged-wave staging (prefill owner only); its copy stream drains with it.
    waves: Option<super::super::execution::waves::WaveStaging<'a>>,
    /// Staged wire rows of every buffered unit (owner of `waves`' plane).
    staged_plane: Option<DeviceAllocation<'a>>,
    rank: ErgoRank<'a>,
    pending: super::super::execution::timing::PendingUnits<'a>,
    slots: std::cell::RefCell<Vec<RouteSlot<'a>>>,
    layers: Vec<PackedLayer<'w, 'a>>,
    layer: usize,
    extent: cuteafd_core::OwnerExtent,
    reply: crate::families::ergo::operators::Reply,
    format: PartialFormat,
}

impl<'w, 'a> SparkWorker<'w, 'a> {
    /// K32 wire bytes of one staged row.
    const WIRE_ROW: usize = HIDDEN * 33 / 32;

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
        // The planner's own merged-wave terms: staging is allocated at
        // `prepare_waves`, the rank's wave planes here.
        let waves = cuteafd_loader::placement::families::ergo::exl3_rank_waves(extent)?;
        let rank = ErgoRank::load(
            programs,
            library,
            world,
            extent.capacity as usize,
            usize::try_from(waves.rows)?,
            SparkIngress::Fp8K32,
            &[format],
            library
                .sm_count()?
                .checked_mul(4)
                .context("Ergo CTA limit overflow")?,
            admitted
                .checked_sub(Self::staging_bytes(extent)?)
                .context("Ergo EXL3 wave staging exceeds the admitted budget")?,
        )?;
        let layers = weights
            .iter()
            .map(PackedLayer::bind)
            .collect::<Result<Vec<_>>>()?;
        let slots = (0..extent.buffered_units as usize)
            .map(|_| Ok(RouteSlot { staging: RouteStaging::new(library, extent.staging_rows as usize)?, groups: None }))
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
        Ok(Self {
            stream,
            waves: None,
            staged_plane: None,
            rank,
            pending,
            slots: std::cell::RefCell::new(slots),
            layers,
            layer: 0,
            extent,
            reply,
            format,
        })
    }

    /// Device bytes of the shared wave staging (staged wire slices and the
    /// address/route tables); zero for an owner that never merges.
    fn staging_bytes(extent: cuteafd_core::OwnerExtent) -> Result<usize> {
        let layout = cuteafd_core::spark_executions::wave_staging_layout(extent, u32::try_from(Self::WIRE_ROW)?,
            TOPK as u32, cuteafd_core::spark_executions::MAX_MERGED_UNITS).context("Ergo EXL3 wave staging layout")?;
        Ok(usize::try_from(layout.plane_bytes + layout.table_bytes)?)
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

    /// Allocate a prefill owner's merged-wave staging (after `defer`). Members
    /// decode into consecutive rows of the rank's decoded plane, and a merged
    /// wave holds at most the rank's wave rows.
    pub(crate) fn prepare_waves(&mut self, extent: cuteafd_core::OwnerExtent) -> Result<()> {
        ensure!(extent == self.extent, "Ergo Spark wave extent differs from sealed extent");
        let Some(staged) = extent.staged_rows() else { return Ok(()) };
        let library = self.stream.library;
        let plane = DeviceAllocation::new(library, staged as usize * Self::WIRE_ROW,
            Tag::workspace("experts/workspace/staged_units"))?;
        // Ergo has no recipe floor: any prefill unit may join a wave.
        let mut waves = super::super::execution::waves::WaveStaging::new(library, extent, plane.buffer,
            Self::WIRE_ROW, 1)?.context("Ergo prefill owner with staged rows has no wave layout")?;
        let decoded = self.rank.decoded_plane().context("Ergo wire owner has no decoded plane")?;
        waves.decode_into(Some(super::super::execution::waves::DecodedPlane { plane: decoded, row_bytes: HIDDEN * 2 }),
            waves.rows().min(self.rank.wave_rows))?;
        self.waves = Some(waves);
        self.staged_plane = Some(plane);
        Ok(())
    }

    pub(crate) fn has_staged(&self) -> bool {
        self.waves.as_ref().is_some_and(super::super::execution::waves::WaveStaging::has_staged)
    }

    pub(crate) fn cancel_staged(&mut self, input_address: usize) -> Result<bool> {
        let Some(waves) = &mut self.waves else { return Ok(false) };
        waves.cancel(&mut self.pending, input_address)
    }

    /// Launch every staged unit (shared wave staging, `execution::waves`).
    pub(crate) fn flush_staged(&mut self) -> Result<()> {
        let Some(waves) = &mut self.waves else { return Ok(()) };
        let (rank, layers, slots, format, stream) = (&self.rank, &self.layers, &self.slots, self.format, self.stream.raw);
        waves.flush(&mut self.pending, &ErgoRoutes { slots }, stream,
            &mut |wave| launch_ergo_wave(rank, layers, slots, format, stream, wave))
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
        // SAFETY: the owned streams and scratch are live.
        unsafe {
            if let Some(waves) = &self.waves {
                self.stream.library.cuda_stream_synchronize(waves.copy_stream())?;
            }
            self.stream.library.cuda_stream_synchronize(self.stream.raw)
        }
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
        if self.waves.is_some() && input.ptr as usize % 16 == 0 && output.ptr as usize % 16 == 0 {
            let arrival = super::super::execution::waves::Arrival { request, input, output, layer: self.layer,
                executor_id };
            let (rank, layers, slots, format, stream) = (&self.rank, &self.layers, &self.slots, self.format,
                self.stream.raw);
            let waves = self.waves.as_mut().context("Ergo wave staging")?;
            if waves.stage(arrival, &mut self.pending, &mut ErgoRoutes { slots }, stream,
                &mut |wave| launch_ergo_wave(rank, layers, slots, format, stream, wave))? {
                return Ok(Some(response));
            }
        }
        // A singleton queues behind any staged predecessor on this stream.
        self.flush_staged()?;
        let groups = RouteGroups::from_request(request)?;
        let index = self.pending.next_slot()?;
        // SAFETY: the shared service retains input, response slot and pinned
        // staging through the pending-unit event. Every scratch consumer is
        // ordered on the same owner stream.
        let submitted = unsafe {
            self.pending
                .arrive(self.stream.raw)
                .and_then(|()| {
                    let mut slots = self.slots.borrow_mut();
                    let entry = slots.get_mut(index).context("Ergo route staging slot")?;
                    entry.staging.pack(&groups)?;
                    entry.groups = None;
                    let member = RankMember { groups: &groups, staging: &entry.staging, input, output, first: 0 };
                    self.rank.enqueue(&self.layers[self.layer], &[member], self.format, self.stream.raw)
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
    fn merged_wave_chunks_keep_member_order_and_split_only_above_capacity() -> Result<()> {
        // Member A routes rows 0..3 to experts {0..8}, row 3 also to 9..; B
        // sends every row to expert 0 (a hot expert above the capacity).
        let a = RouteGroups::from_ids(&(0..4).flat_map(|row| (0..TOPK).map(move |k| (row + k) as i32)).collect::<Vec<_>>(), 4)?;
        let b = RouteGroups::from_ids(&(0..6).flat_map(|_| (0..TOPK).map(|k| k as i32)).collect::<Vec<_>>(), 6)?;
        // A lone member whose group fits is its singleton launch.
        assert_eq!(expert_chunks(&[&a], 3, 4), vec![(vec![(0, a.group(3).start, 4, 0)], 4)]);
        assert!(expert_chunks(&[&a], 200, 4).is_empty());
        // Both members of expert 0: A's row then B's six, at capacity 4.
        let chunks = expert_chunks(&[&a, &b], 0, 4);
        let b0 = b.group(0).start;
        assert_eq!(chunks, vec![
            (vec![(0, a.group(0).start, 1, 0), (1, b0, 3, 1)], 4),
            (vec![(1, b0 + 3, 3, 0)], 3),
        ]);
        // At a capacity covering the wave, one launch reads the expert once.
        assert_eq!(expert_chunks(&[&a, &b], 0, 4096), vec![(vec![(0, a.group(0).start, 1, 0), (1, b0, 6, 1)], 7)]);
        // Every member slot of every expert is covered exactly once.
        for capacity in [1, 3, 4096] {
            for expert in 0..EXPERTS {
                let covered: usize = expert_chunks(&[&a, &b], expert, capacity).iter()
                    .inspect(|(parts, rows)| assert!(*rows <= capacity && parts.iter().map(|p| p.2).sum::<usize>() == *rows))
                    .map(|(_, rows)| rows).sum();
                assert_eq!(covered, a.group(expert).len() + b.group(expert).len());
            }
        }
        Ok(())
    }

    #[test]
    fn worker_wave_bytes_equal_the_planner_owner_terms() -> Result<()> {
        use cuteafd_core::{ExecutionOwner, OwnerExtent};
        let prefill = OwnerExtent { owner: ExecutionOwner::Prefill, capacity: 2752, compiled: 4096,
            staging_rows: 2752, buffered_units: 3 };
        let waves = cuteafd_loader::placement::families::ergo::exl3_rank_waves(prefill)?;
        assert_eq!(waves.rows, 5504);
        let planes = (5504 - 2752) * cuteafd_ffi::ergo::exl3_rank_wave_row_bytes(true);
        assert_eq!(waves.device as usize, SparkWorker::staging_bytes(prefill)? + planes);
        // Every buffered unit's wire slice plus the address/route tables of the widest wave.
        assert_eq!(SparkWorker::staging_bytes(prefill)?, 3 * 2752 * 8448 + 5504 * (16 + TOPK * 8));
        assert_eq!(waves.pinned_per_unit, 2752 * 16);
        // Decode owners and single-unit prefill owners never merge.
        for extent in [OwnerExtent { buffered_units: 1, ..prefill },
            OwnerExtent { owner: ExecutionOwner::Decode(0), capacity: 64, compiled: 80, staging_rows: 64, buffered_units: 3 }] {
            let none = cuteafd_loader::placement::families::ergo::exl3_rank_waves(extent)?;
            assert_eq!((none.rows, none.device, none.pinned_per_unit), (u64::from(extent.capacity), 0, 0));
            assert_eq!(SparkWorker::staging_bytes(extent)?, 0);
        }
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
