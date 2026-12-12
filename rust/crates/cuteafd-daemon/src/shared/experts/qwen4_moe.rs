//! Resident Qwen4 W8A8 rank partials for the RTX caller and BF16 Spark exchange.
use crate::shared::memory::{
    device::{Allocation, Device},
    receipts::Inventory,
    weight_arena::{ArenaLayout, DeliveredArena, DeviceWeightArena, ReadyArena},
    HostAllocation,
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::memory_layout::{ArenaTag, Tag};
use cuteafd_ffi::{
    programs::Programs,
    qwen4_moe::{ExpertProgram, Operands},
    CuteafdDeviceBuffer,
};
use cuteafd_loader::placement::families::qwen4::moe_experts::{
    mount::{wire_route_bytes, ExpertSources, UNIT_STAGING_BYTES},
    programs::{OfflinePrograms, SlotWorkspace},
    ExpertArena,
};
use cuteafd_transport::{expert::BackboneRequest, ExpertV2Dtype};
use std::{collections::BTreeMap, ffi::c_void, ops::Range, rc::Rc};

/// Where a rank's static programs and scratch extents come from.
#[derive(Clone, Copy)]
pub(crate) enum Registry<'r> {
    /// Offline receipts, which also prove each rank map against its export binding.
    Offline(&'r OfflinePrograms),
    /// The linked role table alone, selected by static rank geometry.
    Linked,
}

const PLANES: [&str; 7] = ["first_unit", "gate", "gate_scale", "up", "up_scale", "down", "down_scale"];

/// Inputs may be ordinary rank buffers or direct registered device views. Weights are
/// the selected BF16 router scores; the device-side wire conversion is explicit below.
pub(crate) struct RoutedRows {
    pub x_bf16: CuteafdDeviceBuffer,
    pub ids_i32: CuteafdDeviceBuffer,
    pub weights_bf16: CuteafdDeviceBuffer,
}

/// One layer's resident planes with the owner that keeps their single backing alive.
enum Planes<'a> {
    /// Views of a directly mounted arena retain it through their Rc owners.
    Mounted([Allocation<'a>; 7]),
    /// Regions of the rank arena the shared push delivered.
    Pushed { buffers: [CuteafdDeviceBuffer; 7], rank: Rc<ReadyArena<'a>> },
}

impl Planes<'_> {
    fn buffers(&self) -> [CuteafdDeviceBuffer; 7] {
        match self {
            Self::Mounted(views) => views.each_ref().map(|view| view.buffer),
            Self::Pushed { buffers, .. } => *buffers,
        }
    }
}

/// One resident layer and its program bound at each owner capacity of this rank.
struct Layer<'a, 'p> {
    /// Bound capacity -> (program, scratch bytes).
    programs: BTreeMap<usize, (ExpertProgram<'p>, usize)>,
    weights: Planes<'a>,
}

/// Each layer's programs, bound at every requested capacity.
type Bound<'p> = BTreeMap<usize, BTreeMap<usize, (ExpertProgram<'p>, usize)>>;

/// Arena byte ranges of the per-layer first_unit lookups, which each rank generates
/// from its verified unit map instead of receiving.
fn first_unit_ranges(plan: &ExpertArena) -> Result<Vec<Range<usize>>> {
    let mut ranges = Vec::with_capacity(plan.layers.len());
    plan.write_first_units(|start, lookup| {
        ranges.push(start..start + lookup.len());
        Ok(())
    })?;
    Ok(ranges)
}

/// The arena a receiving rank allocates for the shared push of one expert set: the
/// plan's one named backing as a single region, with only the lookups generated locally.
pub(crate) fn push_layout(plan: &ExpertArena) -> Result<ArenaLayout> {
    plan.validate_mount()?;
    let bytes = plan.layout.bytes();
    ArenaLayout::new([bytes], bytes)?
        .with_weights(plan.layout.clone())?
        .with_generated(first_unit_ranges(plan)?)
}

/// One independently retired target or MTP set. A serialized slot can serve either set.
/// Its one weight backing is bound at every capacity an owner of this rank launches at,
/// so each slot sizes its scratch and routes for its own capacity, never a wider owner's.
pub(crate) struct ResidentExperts<'a, 'p> {
    geometry: cuteafd_core::ExpertGeometry,
    device: Device<'a>,
    /// Ascending bound capacities.
    capacities: Vec<usize>,
    rank: (usize, usize),
    layers: BTreeMap<usize, Layer<'a, 'p>>,
}

fn arch(device: Device<'_>) -> Result<u32> {
    let info = device.library.cuda_device_info(device.id)?;
    Ok(u32::try_from(
        info.compute_capability_major * 10 + info.compute_capability_minor,
    )?)
}

impl<'a, 'p> ResidentExperts<'a, 'p> {
    pub(crate) fn geometry(&self) -> cuteafd_core::ExpertGeometry { self.geometry }

    /// The narrowest bound capacity: a coordinator rank's decode/verify program when it binds one.
    pub(crate) fn narrowest_capacity(&self) -> usize {
        self.capacities[0]
    }

    pub(crate) fn mount_arena_tag(
        plan: &ExpertArena,
        mtp: bool,
    ) -> ArenaTag<cuteafd_core::memory_layout::arena_class::Immutable> {
        if mtp {
            ArenaTag::drafter_weights("qwen4moe/mtp")
        } else if plan.is_spark() {
            ArenaTag::experts("experts/spark-qwen4moe")
        } else {
            ArenaTag::experts("qwen4moe/target")
        }
    }

    /// Bind every layer's offline receipt against the linked callable, at each of
    /// `capacities`, before a backing exists.
    fn bind(
        device: Device<'a>,
        plan: &ExpertArena,
        registry: Registry<'_>,
        linked: &'p Programs<'a>,
        capacities: &[usize],
    ) -> Result<Bound<'p>> {
        ensure!(
            std::ptr::eq(device.library, linked.library()),
            "expert programs and buffers use different libraries"
        );
        ensure!(!capacities.is_empty() && capacities.windows(2).all(|pair| pair[0] < pair[1]),
            "expert capacities must be nonempty, ascending and unique");
        plan.validate_mount()?;
        let sm = arch(device)?;
        let mut bound = Bound::new();
        for &capacity in capacities {
            if let Registry::Offline(offline) = registry {
                SlotWorkspace::for_arenas(offline, std::slice::from_ref(plan), sm, capacity)?;
            }
            for layer in &plan.layers {
                let map = layer.map();
                let (program, scratch) = match registry {
                    Registry::Offline(offline) => {
                        let receipt = offline.bind(layer, sm, capacity)?;
                        (device.run(|| receipt.declaration().bind(linked))?, receipt.scratch_bytes())
                    }
                    Registry::Linked => {
                        let units = map.experts.iter().map(Vec::len).max().unwrap_or_default();
                        let owned = map.resident_units();
                        device.run(|| cuteafd_ffi::qwen4_moe::select(linked, sm, u32::try_from(capacity)?, units, owned))?
                    }
                };
                ensure!(
                    bound.entry(map.layer).or_default().insert(capacity, (program, usize::try_from(scratch)?)).is_none(),
                    "repeated expert layer"
                );
            }
        }
        Ok(bound)
    }

    fn resident(
        device: Device<'a>,
        plan: &ExpertArena,
        capacities: &[usize],
        layers: BTreeMap<usize, Layer<'a, 'p>>,
    ) -> Self {
        let map = plan.layers[0].map();
        Self {
            device,
            geometry: plan.geometry(),
            capacities: capacities.to_vec(),
            rank: (map.world, map.rank),
            layers,
        }
    }

    /// Adopt the rank arena the shared push delivered for `plan` under [`push_layout`]
    /// (`ExpertSources::append_push`). The lookups are generated through the caller's
    /// budgeted pinned window before any execution view of the arena exists.
    pub(crate) fn adopt(
        delivered: DeliveredArena<'a>,
        window: &mut HostAllocation<'_>,
        plan: &ExpertArena,
        registry: Registry<'_>,
        linked: &'p Programs<'a>,
        capacities: &[usize],
    ) -> Result<Self> {
        let device = delivered.device();
        ensure!(std::ptr::eq(window.library, device.library), "foreign upload window");
        let bound = Self::bind(device, plan, registry, linked, capacities)?;
        let pinned = window.buffer;
        let ready = delivered.initialize(|arena| {
            device.run(|| {
                plan.write_first_units(|start, lookup| {
                    window
                        .bytes_mut()
                        .get_mut(..lookup.len())
                        .context("first_unit lookup exceeds the upload window")?
                        .copy_from_slice(lookup);
                    device.library.copy_host_buffer_h2d(
                        arena.buffer(start..start + lookup.len())?,
                        pinned,
                        lookup.len(),
                    )
                })
            })
        })?;
        let rank = Rc::new(ready);
        let mut layers = BTreeMap::new();
        for (layer, programs) in bound {
            let whole = rank.region(0)?;
            let mut buffers = [whole.buffer(); 7];
            for (buffer, label) in buffers.iter_mut().zip(PLANES) {
                let view = plan
                    .layout
                    .view(&format!("{layer}.{label}"))
                    .context("missing packed expert view")?;
                *buffer = whole.subregion(view.offset(), view.bytes())?.buffer();
            }
            layers.insert(
                layer,
                Layer {
                    programs,
                    weights: Planes::Pushed {
                        buffers,
                        rank: rank.clone(),
                    },
                },
            );
        }
        Ok(Self::resident(device, plan, capacities, layers))
    }

    pub(crate) fn mount(
        device: Device<'a>,
        sources: &ExpertSources,
        plan: &ExpertArena,
        registry: Registry<'_>,
        linked: &'p Programs<'a>,
        capacities: &[usize],
    ) -> Result<Self> {
        let _operation = cuteafd_ffi::memory_ledger::load_diagnostic::operation("expert-direct-mount");
        let bound = Self::bind(device, plan, registry, linked, capacities)?;
        let mtp = bound.contains_key(&sources.inventory().geometry.layers);
        ensure!(
            !mtp || bound.len() == 1,
            "target and MTP experts require separate weight owners"
        );
        let tag = Self::mount_arena_tag(plan, mtp);
        let mut arena = DeviceWeightArena::new(device, plan.layout.clone(), tag)?;
        {
            let mut unit = device.run(|| {
                HostAllocation::new(
                    device.library,
                    UNIT_STAGING_BYTES,
                    Tag::staging("qwen4moe/mount/unit"),
                )
            })?;
            arena.populate(&mut unit, |bytes, write| sources.materialize(plan, bytes, write))?;
        }
        let mut layers = BTreeMap::new();
        for (layer, programs) in bound {
            let view = |label| {
                let key = format!("{layer}.{label}");
                let bytes = arena
                    .layout()
                    .view(&key)
                    .context("missing packed expert view")?
                    .bytes();
                arena.view(&key, bytes)
            };
            let weights = [
                view("first_unit")?,
                view("gate")?,
                view("gate_scale")?,
                view("up")?,
                view("up_scale")?,
                view("down")?,
                view("down_scale")?,
            ];
            layers.insert(
                layer,
                Layer {
                    programs,
                    weights: Planes::Mounted(weights),
                },
            );
        }
        Ok(Self::resident(device, plan, capacities, layers))
    }

    /// The scratch a slot needs for `plan` at `capacity`: binding alone, before any backing.
    pub(crate) fn scratch_bytes(
        device: Device<'a>,
        plan: &ExpertArena,
        registry: Registry<'_>,
        linked: &'p Programs<'a>,
        capacity: usize,
    ) -> Result<usize> {
        Self::bind(device, plan, registry, linked, &[capacity])?
            .into_values()
            .flat_map(BTreeMap::into_values)
            .map(|(_, scratch)| scratch)
            .max()
            .context("expert set has no layers")
    }

    pub(crate) fn device(&self) -> Device<'a> {
        self.device
    }

    /// The largest scratch any layer's program bound at `capacity` launches with: the
    /// scratch one slot at that capacity allocates.
    pub(crate) fn bound_scratch(&self, capacity: usize) -> Result<usize> {
        self.layers.values()
            .map(|layer| layer.programs.get(&capacity).map(|(_, scratch)| *scratch)
                .with_context(|| format!("expert layer is not bound at capacity {capacity}")))
            .collect::<Result<Vec<_>>>()?
            .into_iter().max().context("expert set has no bound layers")
    }

    /// The most resident weight bytes one layer's launch reads.
    pub(crate) fn layer_read_bytes(&self) -> usize {
        self.layers
            .values()
            .map(|layer| layer.weights.buffers()[1..].iter().map(|plane| plane.bytes).sum::<usize>())
            .max()
            .unwrap_or(0)
    }

    /// `(world, rank)` of this set's tensor-parallel shard.
    pub(crate) fn rank(&self) -> (usize, usize) {
        self.rank
    }

    /// Strictly increasing absolute layer IDs.
    pub(crate) fn layers(&self) -> Vec<usize> {
        self.layers.keys().copied().collect()
    }

    pub(crate) fn inventory(&self, inventory: &mut Inventory<'_>) -> Result<()> {
        for (layer, weight) in &self.layers {
            match &weight.weights {
                Planes::Mounted(views) => {
                    for (name, plane) in PLANES.iter().zip(views) {
                        plane.inventory(inventory, &format!("{layer}.{name}"))?;
                    }
                }
                Planes::Pushed { buffers, rank } => {
                    for (name, buffer) in PLANES.iter().zip(buffers) {
                        rank.inventory_view(inventory, &format!("{layer}.{name}"), *buffer)?;
                    }
                }
            }
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn test_resident_layer(
        device: Device<'a>,
        linked: &'p Programs<'a>,
        layer_id: usize,
        capacities: &[usize],
        units: usize,
        owned: usize,
    ) -> Result<Self> {
        let sm = arch(device)?;
        ensure!(!capacities.is_empty() && capacities.windows(2).all(|pair| pair[0] < pair[1]),
            "expert capacities must be nonempty, ascending and unique");
        let programs = capacities.iter().map(|&capacity| {
            let (program, scratch) =
                device.run(|| cuteafd_ffi::qwen4_moe::select(linked, sm, u32::try_from(capacity)?, units, owned))?;
            Ok((capacity, (program, usize::try_from(scratch)?)))
        }).collect::<Result<BTreeMap<_, _>>>()?;
        let alloc = || Allocation::new(device, 64, Tag::workspace("qwen4moe/test/weight"));
        let weights = [alloc()?, alloc()?, alloc()?, alloc()?, alloc()?, alloc()?, alloc()?];
        let mut layers = BTreeMap::new();
        layers.insert(layer_id, Layer { programs, weights: Planes::Mounted(weights) });
        Ok(Self {
            device,
            geometry: cuteafd_core::ExpertGeometry::QWEN4_MOE,
            capacities: capacities.to_vec(),
            rank: (1, 0),
            layers,
        })
    }
}

/// Exactly one scratch and one BF16 result owner per simultaneously live slot. Keep
/// the slot and resident sets through the last stream use and every graph replay.
pub(crate) struct ExpertSlot<'a> {
    device: Device<'a>,
    capacity: usize,
    scratch: Allocation<'a>,
    /// Absent on a receiving slot, whose launches write into caller-owned planes.
    output: Option<Allocation<'a>>,
    rank: (usize, usize),
    wire_routes: Option<Allocation<'a>>,
}

fn check(buffer: CuteafdDeviceBuffer, device: i32, bytes: usize, align: usize) -> Result<()> {
    ensure!(
        buffer.device_id == device
            && !buffer.ptr.is_null()
            && buffer.bytes >= bytes
            && (buffer.ptr as usize).is_multiple_of(align),
        "invalid rank {device} buffer ({bytes} bytes aligned {align})"
    );
    Ok(())
}

/// The device planes one [`ExpertSlot`] allocates: the bound programs' scratch, the BF16
/// result plane (absent on a receiving slot) and the BF16 route destination.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SlotPlanes {
    pub scratch: usize,
    pub output: Option<usize>,
    pub wire_routes: Option<usize>,
}

impl SlotPlanes {
    fn new(geometry: cuteafd_core::ExpertGeometry, scratch: usize, capacity: usize, f32_routes: bool, output: bool) -> Result<Self> {
        Ok(Self {
            scratch,
            output: output.then(|| capacity.checked_mul(geometry.row_bytes() as usize).context("expert slot output overflow")).transpose()?,
            wire_routes: f32_routes.then(|| wire_route_bytes(capacity)).transpose()?,
        })
    }

    /// The planes of a [`ExpertSlot::received`] slot bound at `capacity`.
    pub(crate) fn received(scratch: usize, capacity: usize) -> Result<Self> {
        Self::new(cuteafd_core::ExpertGeometry::QWEN4_MOE, scratch, capacity, true, false)
    }

    pub(crate) fn bytes(self) -> Result<usize> {
        self.scratch.checked_add(self.output.unwrap_or(0))
            .and_then(|bytes| bytes.checked_add(self.wire_routes.unwrap_or(0)))
            .context("expert slot extent overflow")
    }
}

impl<'a> ExpertSlot<'a> {
    /// One slot for the resident sets a serialized stream alternates between (target and MTP),
    /// at their widest bound capacity. `f32_routes` adds the BF16 destination of selected
    /// weights that arrive as F32: the shared router's on an RTX rank, the shared exchange's
    /// on a Spark.
    pub(crate) fn allocate(sets: &[&ResidentExperts<'a, '_>], f32_routes: bool) -> Result<Self> {
        let capacity = *sets.first().context("empty expert slot")?.capacities.last()
            .context("expert set has no bound capacity")?;
        Self::new(sets, capacity, f32_routes, true)
    }

    /// A Spark worker slot bound at its owner's `capacity`: F32 wire routes in, each launch's
    /// rank-combined BF16 rows written into the caller's destination (a reply slot or the
    /// worker's own plane).
    pub(crate) fn received(sets: &[&ResidentExperts<'a, '_>], capacity: usize) -> Result<Self> {
        Self::new(sets, capacity, true, false)
    }

    fn new(sets: &[&ResidentExperts<'a, '_>], capacity: usize, f32_routes: bool, output: bool) -> Result<Self> {
        let first = sets.first().context("empty expert slot")?;
        let (device, rank) = (first.device, first.rank);
        ensure!(
            sets.iter().all(|set| set.device.id == device.id
                && std::ptr::eq(set.device.library, device.library)
                && set.capacities.contains(&capacity)
                && set.rank == rank),
            "mixed device, unbound capacity {capacity} or tensor-parallel rank in expert slot"
        );
        let scratch = sets.iter().map(|set| set.bound_scratch(capacity)).collect::<Result<Vec<_>>>()?
            .into_iter().max().context("empty expert slot")?;
        let planes = SlotPlanes::new(first.geometry(), scratch, capacity, f32_routes, output)?;
        let scratch = Allocation::new(device, planes.scratch, Tag::workspace("qwen4moe/slot/scratch"))?;
        let output = planes.output
            .map(|bytes| Allocation::new(device, bytes, Tag::workspace("qwen4moe/slot/output")))
            .transpose()?;
        let wire_routes = planes.wire_routes
            .map(|bytes| Allocation::new(device, bytes, Tag::workspace("qwen4moe/slot/wire_routes_bf16")))
            .transpose()?;
        Ok(Self {
            device,
            capacity,
            rank,
            scratch,
            output,
            wire_routes,
        })
    }

    /// Rows one launch accepts: the capacity every resident program was bound at.
    pub(crate) fn capacity(&self) -> usize {
        self.capacity
    }

    pub(crate) fn workspace_bytes(&self) -> usize {
        self.scratch.buffer.bytes
            + self.output.as_ref().map_or(0, |output| output.buffer.bytes)
            + self.wire_routes.as_ref().map_or(0, |routes| routes.buffer.bytes)
    }

    pub(crate) fn inventory(&self, inventory: &mut Inventory<'_>, slot: &str) -> Result<()> {
        let id = format!("qwen4moe:fp8.{slot}");
        self.scratch.inventory(inventory, &format!("{id}.scratch"))?;
        if let Some(output) = &self.output {
            output.inventory(inventory, &format!("{id}.out"))?;
        }
        if let Some(w) = &self.wire_routes {
            w.inventory(inventory, &format!("{id}.wire_routes_bf16"))?;
        }
        Ok(())
    }

    /// # Safety
    /// Inputs and stream are live on this GPU through completion, including after an enqueue error.
    /// IDs are valid global expert indices or -1. Inputs must not
    /// alias slot storage; serialize uses of this slot, or retain a separate slot.
    /// With graphs, retain these exact input, weight, slot and stream owners for every replay.
    pub(crate) unsafe fn launch(
        &mut self,
        resident: &ResidentExperts<'a, '_>,
        layer: usize,
        rows: usize,
        inputs: &RoutedRows,
        stream: *mut c_void,
    ) -> Result<CuteafdDeviceBuffer> {
        let output = self.output()?;
        // SAFETY: launch obligations are forwarded to the same-device native operation.
        unsafe { self.enqueue(resident, self.capacity, layer, rows, inputs, None, output, stream) }
    }

    /// The rank-combined BF16 result plane of an allocated (non-receiving) slot.
    pub(crate) fn output(&self) -> Result<CuteafdDeviceBuffer> {
        Ok(self.output.as_ref().context("a receiving expert slot has no result plane")?.buffer)
    }

    #[allow(clippy::too_many_arguments)]
    /// Launches `layer`'s program bound at `program` (at most the slot's capacity: the slot's
    /// planes are sized for its widest program, so they serve every narrower one).
    unsafe fn enqueue(
        &mut self,
        resident: &ResidentExperts<'a, '_>,
        program: usize,
        layer: usize,
        rows: usize,
        inputs: &RoutedRows,
        wire_weights: Option<CuteafdDeviceBuffer>,
        output: CuteafdDeviceBuffer,
        stream: *mut c_void,
    ) -> Result<CuteafdDeviceBuffer> {
        ensure!(
            self.device.id == resident.device.id
                && std::ptr::eq(self.device.library, resident.device.library)
                && self.rank == resident.rank
                && program <= self.capacity
                && (1..=program).contains(&rows),
            "expert set, program capacity or rows outside slot"
        );
        let layer = resident
            .layers
            .get(&layer)
            .context("rank does not own this target/MTP layer")?;
        let (program, scratch) = layer.programs.get(&program)
            .with_context(|| format!("expert layer is not bound at capacity {program}"))?;
        let geometry = resident.geometry();
        let hidden_bytes = rows.checked_mul(geometry.row_bytes() as usize).context("expert hidden extent overflow")?;
        let routes = rows.checked_mul(geometry.topk as usize).context("expert route count overflow")?;
        let ids_bytes = routes.checked_mul(size_of::<i32>()).context("expert route ID extent overflow")?;
        let bf16_bytes = routes.checked_mul(size_of::<u16>()).context("expert BF16 route extent overflow")?;
        for (buffer, bytes, align) in [
            (inputs.x_bf16, hidden_bytes, 16),
            (inputs.ids_i32, ids_bytes, 4),
            (inputs.weights_bf16, bf16_bytes, 2),
            (self.scratch.buffer, *scratch, 16),
            (output, hidden_bytes, 16),
        ] {
            check(buffer, self.device.id, bytes, align)?;
        }
        let [first, gate, gs, up, us, down, ds] = layer.weights.buffers();
        let operands = Operands {
            x: inputs.x_bf16.ptr.cast(),
            ids: inputs.ids_i32.ptr.cast(),
            weights: inputs.weights_bf16.ptr.cast(),
            first_unit: first.ptr.cast(),
            gate: gate.ptr.cast(),
            gate_scale: gs.ptr.cast(),
            up: up.ptr.cast(),
            up_scale: us.ptr.cast(),
            down: down.ptr.cast(),
            down_scale: ds.ptr.cast(),
            out: output.ptr.cast(),
            scratch: self.scratch.buffer.ptr.cast(),
        };
        if let Some(src) = wire_weights {
            let wire_weight_bytes = routes.checked_mul(size_of::<f32>()).context("expert wire weight extent overflow")?;
            check(src, self.device.id, wire_weight_bytes, align_of::<f32>())?;
        }
        self.device.run(|| {
            if let Some(src) = wire_weights {
                // SAFETY: the caller retains disjoint F32 and BF16 routes through stream completion.
                unsafe {
                    self.device
                        .library
                        .cuda_f32_to_bf16_async(src, inputs.weights_bf16, routes, stream)
                }?;
            }
            // SAFETY: binding fixes the seven resident extents; input and slot extents are checked above.
            unsafe { program.launch(&operands, i32::try_from(rows)?, stream) }
        })?;
        Ok(CuteafdDeviceBuffer {
            bytes: hidden_bytes,
            ..output
        })
    }

    /// Consume one received unit of the shared BF16 exchange: BF16 rows, global IDs, and the
    /// F32 representations of the selected BF16 scores, narrowed on the same stream, on
    /// `layer`'s program bound at `program` (at most the slot's capacity). Rows above that
    /// capacity run as consecutive launches over disjoint row ranges of every plane; rows
    /// are independent, so the split is exact. Each launch writes its rank-combined BF16
    /// rows into `output` at the same rows.
    ///
    /// # Safety
    /// All buffers respect launch's lifetime and aliasing requirements, F32 routes and
    /// `output` are disjoint from the slot, and the slot owns the BF16 routes until its
    /// last execution completes. The caller fences `output` before transport.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn launch_received(
        &mut self,
        resident: &ResidentExperts<'a, '_>,
        program: usize,
        request: &BackboneRequest<'_>,
        x_bf16: CuteafdDeviceBuffer,
        ids_i32: CuteafdDeviceBuffer,
        wire_weights_f32: CuteafdDeviceBuffer,
        output: CuteafdDeviceBuffer,
        stream: *mut c_void,
    ) -> Result<CuteafdDeviceBuffer> {
        ensure!(
            request.input_dtype() == ExpertV2Dtype::Bf16
                && request.output_dtype() == ExpertV2Dtype::Bf16
                && request.partial_plan()?.is_none(),
            "Qwen4 rank reply requires BF16 combined exchange"
        );
        let geometry = cuteafd_core::expert_geometry();
        ensure!(
            geometry == resident.geometry(),
            "wire selected different expert geometry"
        );
        let rows = request.rows() as usize;
        ensure!(
            rows > 0 && rows.checked_mul(geometry.row_bytes() as usize) == Some(request.hidden().len()),
            "wire hidden byte count differs from admitted geometry"
        );
        // SAFETY: forwarded from caller contract; extents checked inside `launch_received_rows`.
        unsafe {
            self.launch_received_rows(
                resident,
                program,
                request.layer() as usize,
                rows,
                x_bf16,
                ids_i32,
                wire_weights_f32,
                output,
                stream,
            )
        }
    }

    /// Launch pre-validated staged or merged BF16 rows over `resident` on `layer`'s program
    /// bound at `program` (at most the slot's capacity), splitting across `program`-row
    /// launches when `rows > program`.
    ///
    /// # Safety
    /// All device buffers must live on `self.device`, be disjoint from the slot's internal
    /// scratch and route destination, and remain valid until `stream` completes.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn launch_received_rows(
        &mut self,
        resident: &ResidentExperts<'a, '_>,
        program: usize,
        layer: usize,
        rows: usize,
        x_bf16: CuteafdDeviceBuffer,
        ids_i32: CuteafdDeviceBuffer,
        wire_weights_f32: CuteafdDeviceBuffer,
        output: CuteafdDeviceBuffer,
        stream: *mut c_void,
    ) -> Result<CuteafdDeviceBuffer> {
        ensure!(rows > 0 && (1..=self.capacity).contains(&program),
            "Qwen4 MoE received launch requires nonzero rows on a program within the slot");
        let geometry = resident.geometry();
        let hidden_row = geometry.row_bytes() as usize;
        let id_row = geometry.topk as usize * size_of::<i32>();
        let weight_row = geometry.topk as usize * size_of::<f32>();
        let hidden_bytes = rows.checked_mul(hidden_row).context("expert hidden extent overflow")?;
        let id_bytes = rows.checked_mul(id_row).context("expert ID extent overflow")?;
        let weight_bytes = rows.checked_mul(weight_row).context("expert weight extent overflow")?;
        for (buffer, bytes) in [(x_bf16, hidden_bytes), (ids_i32, id_bytes),
            (wire_weights_f32, weight_bytes), (output, hidden_bytes)] {
            check(buffer, self.device.id, bytes, 4)?;
        }
        let part = |buffer: CuteafdDeviceBuffer, first: usize, count: usize, row: usize| CuteafdDeviceBuffer {
            ptr: buffer.ptr.cast::<u8>().wrapping_add(first * row).cast(),
            bytes: count * row,
            ..buffer
        };
        for (first, count) in crate::shared::spark_waves::row_launches(rows, program) {
            let inputs = RoutedRows {
                x_bf16: part(x_bf16, first, count, hidden_row),
                ids_i32: part(ids_i32, first, count, id_row),
                weights_bf16: self
                    .wire_routes
                    .as_ref()
                    .context("received rows require a slot with a BF16 route destination")?
                    .buffer,
            };
            // SAFETY: every part is a checked, disjoint row range of a caller-retained plane;
            // launches on one stream reuse the slot's scratch and route destination in order.
            unsafe {
                self.enqueue(resident, program, layer, count, &inputs, Some(part(wire_weights_f32, first, count, weight_row)),
                    part(output, first, count, hidden_row), stream)?;
            }
        }
        Ok(CuteafdDeviceBuffer { bytes: hidden_bytes, ..output })
    }

    /// Launch rows whose selected weights are F32 on `layer`'s program bound at `program`.
    /// They narrow to the checkpoint's BF16 selected weights on the same stream, into the
    /// slot's route destination.
    ///
    /// # Safety
    /// All buffers respect launch's lifetime and aliasing requirements, and the F32 routes
    /// are disjoint from the slot. The slot owns the BF16 routes until its last execution
    /// completes.
    pub(crate) unsafe fn launch_f32_routes(
        &mut self,
        resident: &ResidentExperts<'a, '_>,
        program: usize,
        layer: usize,
        rows: usize,
        x_bf16: CuteafdDeviceBuffer,
        ids_i32: CuteafdDeviceBuffer,
        weights_f32: CuteafdDeviceBuffer,
        stream: *mut c_void,
    ) -> Result<CuteafdDeviceBuffer> {
        let inputs = RoutedRows {
            x_bf16,
            ids_i32,
            weights_bf16: self
                .wire_routes
                .as_ref()
                .context("F32 routes require a slot with a BF16 route destination")?
                .buffer,
        };
        let output = self.output()?;
        // SAFETY: enqueue validates every view before narrowing routes and launching on this stream.
        unsafe { self.enqueue(resident, program, layer, rows, &inputs, Some(weights_f32), output, stream) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader::families::qwen4::Qwen4Config;
    use cuteafd_loader::placement::families::qwen4::moe_experts::ExpertHome;

    #[test]
    fn push_arena_is_the_planned_backing_with_only_lookups_generated() -> Result<()> {
        let cfg = Qwen4Config::from_moe_hf(&serde_json::from_str(include_str!(
            "../../../../cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json"
        ))?)?;
        for (home, target, mtp, sets) in [
            (ExpertHome::Spark { world: 8, rank: 2 }, 0..40, false, 1),
            (ExpertHome::Spark { world: 3, rank: 0 }, 37..40, true, 2),
            (ExpertHome::Rtx { world: 2, rank: 1 }, 0..5, true, 2),
            (ExpertHome::Rtx { world: 1, rank: 0 }, 0..0, true, 1),
        ] {
            let plans = ExpertArena::assigned(&cfg, home, target, mtp)?;
            assert_eq!(plans.len(), sets);
            for plan in &plans {
                let layout = push_layout(plan)?;
                assert_eq!(layout.bytes(), plan.layout.bytes());
                assert_eq!(layout.region(0)?, 0..plan.layout.bytes());
                assert!(layout.region(1).is_err());
                let lookups = first_unit_ranges(plan)?;
                assert_eq!(lookups.len(), plan.layers.len());
                for (range, layer) in lookups.iter().zip(&plan.layers) {
                    let view = plan.layout.view(&format!("{}.first_unit", layer.map().layer)).unwrap();
                    assert_eq!(*range, view.offset()..view.offset() + 256 * size_of::<i16>());
                }
            }
        }
        Ok(())
    }
}
