//! Resident Qwen4 W8A8 rank partials for the RTX caller and BF16 Spark exchange.
use crate::shared::memory::{
    device::{Allocation, Device},
    receipts::Inventory,
    weight_arena::DeviceWeightArena,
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
use std::{collections::BTreeMap, ffi::c_void};

/// Inputs may be ordinary rank buffers or direct registered device views. Weights are
/// the selected BF16 router scores; the device-side wire conversion is explicit below.
pub(crate) struct RoutedRows {
    pub x_bf16: CuteafdDeviceBuffer,
    pub ids_i32: CuteafdDeviceBuffer,
    pub weights_bf16: CuteafdDeviceBuffer,
}

struct Layer<'a, 'p> {
    program: ExpertProgram<'p>,
    // Views retain the single independent weight backing through their Rc owners.
    weights: [Allocation<'a>; 7],
    scratch: usize,
}

/// One independently retired target or MTP set. A serialized slot can serve either set.
pub(crate) struct ResidentExperts<'a, 'p> {
    device: Device<'a>,
    capacity: usize,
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
    pub(crate) fn mount(
        device: Device<'a>,
        sources: &ExpertSources,
        plan: &ExpertArena,
        offline: &OfflinePrograms,
        linked: &'p Programs<'a>,
        capacity: usize,
    ) -> Result<Self> {
        ensure!(
            std::ptr::eq(device.library, linked.library()),
            "expert programs and buffers use different libraries"
        );
        plan.validate_mount()?;
        let sm = arch(device)?;
        SlotWorkspace::for_arenas(offline, std::slice::from_ref(plan), sm, capacity)?;
        let mut bound = BTreeMap::new();
        for layer in &plan.layers {
            let receipt = offline.bind(layer, sm, capacity)?;
            let program = device.run(|| receipt.declaration().bind(linked))?;
            ensure!(
                bound
                    .insert(
                        layer.map().layer,
                        (program, usize::try_from(receipt.scratch_bytes())?)
                    )
                    .is_none(),
                "repeated expert layer"
            );
        }
        let mtp = bound.contains_key(&sources.inventory().geometry.layers);
        ensure!(
            !mtp || bound.len() == 1,
            "target and MTP experts require separate weight owners"
        );
        let tag = if mtp {
            ArenaTag::drafter_weights("qwen4moe/mtp")
        } else {
            ArenaTag::experts("qwen4moe/target")
        };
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
        for (layer, (program, scratch)) in bound {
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
                    program,
                    weights,
                    scratch,
                },
            );
        }
        let map = plan.layers[0].map();
        Ok(Self {
            device,
            capacity,
            rank: (map.world, map.rank),
            layers,
        })
    }

    pub(crate) fn inventory(&self, inventory: &mut Inventory<'_>) -> Result<()> {
        for (layer, weight) in &self.layers {
            for (name, plane) in [
                "first_unit",
                "gate",
                "gate_scale",
                "up",
                "up_scale",
                "down",
                "down_scale",
            ]
            .iter()
            .zip(&weight.weights)
            {
                plane.inventory(inventory, &format!("{layer}.{name}"))?;
            }
        }
        Ok(())
    }
}

/// Exactly one scratch and one BF16 result owner per simultaneously live slot. Keep
/// the slot and resident sets through the last stream use and every graph replay.
pub(crate) struct ExpertSlot<'a> {
    device: Device<'a>,
    capacity: usize,
    scratch: Allocation<'a>,
    output: Allocation<'a>,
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

impl<'a> ExpertSlot<'a> {
    pub(crate) fn allocate(
        device: Device<'a>,
        plans: &[ExpertArena],
        offline: &OfflinePrograms,
        capacity: usize,
    ) -> Result<Self> {
        let size = SlotWorkspace::for_arenas(offline, plans, arch(device)?, capacity)?;
        let map = plans
            .first()
            .and_then(|p| p.layers.first())
            .context("empty expert slot")?
            .map();
        let rank = (map.world, map.rank);
        for plan in plans {
            plan.validate_mount()?;
            ensure!(
                plan.layers.iter().all(|l| (l.map().world, l.map().rank) == rank),
                "mixed tensor-parallel rank in expert slot"
            );
        }
        let scratch = Allocation::new(
            device,
            usize::try_from(size.scratch_bytes)?,
            Tag::workspace("qwen4moe/slot/scratch"),
        )?;
        let output = Allocation::new(
            device,
            usize::try_from(size.output_bytes)?,
            Tag::workspace("qwen4moe/slot/output"),
        )?;
        Ok(Self {
            device,
            capacity,
            rank,
            scratch,
            output,
            wire_routes: None,
        })
    }

    /// Called only for the F32 ingress route agreed by the shared Spark exchange.
    pub(crate) fn allocate_wire(
        device: Device<'a>,
        plans: &[ExpertArena],
        offline: &OfflinePrograms,
        capacity: usize,
    ) -> Result<Self> {
        ensure!(arch(device)? == 121, "wire route slot requires a serving Spark");
        let mut slot = Self::allocate(device, plans, offline, capacity)?;
        slot.wire_routes = Some(Allocation::new(
            device,
            wire_route_bytes(capacity)?,
            Tag::workspace("qwen4moe/slot/wire_routes_bf16"),
        )?);
        Ok(slot)
    }

    pub(crate) fn inventory(&self, inventory: &mut Inventory<'_>, slot: &str) -> Result<()> {
        let id = format!("qwen4moe:fp8.{slot}");
        self.scratch.inventory(inventory, &format!("{id}.scratch"))?;
        self.output.inventory(inventory, &format!("{id}.out"))?;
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
        // SAFETY: launch obligations are forwarded to the same-device native operation.
        unsafe { self.enqueue(resident, layer, rows, inputs, None, stream) }
    }

    unsafe fn enqueue(
        &mut self,
        resident: &ResidentExperts<'a, '_>,
        layer: usize,
        rows: usize,
        inputs: &RoutedRows,
        wire_weights: Option<CuteafdDeviceBuffer>,
        stream: *mut c_void,
    ) -> Result<CuteafdDeviceBuffer> {
        ensure!(
            self.device.id == resident.device.id
                && std::ptr::eq(self.device.library, resident.device.library)
                && self.rank == resident.rank
                && self.capacity == resident.capacity
                && (1..=self.capacity).contains(&rows),
            "expert set or rows outside slot"
        );
        let layer = resident
            .layers
            .get(&layer)
            .context("rank does not own this target/MTP layer")?;
        let (hidden, routes) = (rows * 2048, rows * 8);
        for (buffer, bytes, align) in [
            (inputs.x_bf16, 2 * hidden, 16),
            (inputs.ids_i32, 4 * routes, 4),
            (inputs.weights_bf16, 2 * routes, 2),
            (self.scratch.buffer, layer.scratch, 16),
            (self.output.buffer, 2 * hidden, 16),
        ] {
            check(buffer, self.device.id, bytes, align)?;
        }
        let [first, gate, gs, up, us, down, ds] = &layer.weights;
        let operands = Operands {
            x: inputs.x_bf16.ptr.cast(),
            ids: inputs.ids_i32.ptr.cast(),
            weights: inputs.weights_bf16.ptr.cast(),
            first_unit: first.buffer.ptr.cast(),
            gate: gate.buffer.ptr.cast(),
            gate_scale: gs.buffer.ptr.cast(),
            up: up.buffer.ptr.cast(),
            up_scale: us.buffer.ptr.cast(),
            down: down.buffer.ptr.cast(),
            down_scale: ds.buffer.ptr.cast(),
            out: self.output.buffer.ptr.cast(),
            scratch: self.scratch.buffer.ptr.cast(),
        };
        if let Some(src) = wire_weights {
            check(src, self.device.id, routes * 4, 4)?;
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
            unsafe { layer.program.launch(&operands, i32::try_from(rows)?, stream) }
        })?;
        Ok(CuteafdDeviceBuffer {
            bytes: 2 * hidden,
            ..self.output.buffer
        })
    }

    /// Consume previously staged shared-exchange routes. Existing wire weights are
    /// F32 representations of selected BF16 scores; narrow on the same CUDA stream.
    /// The wire slot owns the BF16 route destination until its last execution completes.
    ///
    /// # Safety
    /// All buffers must respect launch's lifetime and aliasing requirements. F32 route
    /// input and BF16 route destination are disjoint. The exchange fences the returned
    /// rank-combined BF16 plane before transport and consumes rank planes in fixed order.
    pub(crate) unsafe fn launch_received(
        &mut self,
        resident: &ResidentExperts<'a, '_>,
        request: &BackboneRequest<'_>,
        x_bf16: CuteafdDeviceBuffer,
        ids_i32: CuteafdDeviceBuffer,
        wire_weights_f32: CuteafdDeviceBuffer,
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
            (geometry.hidden, geometry.topk, geometry.experts) == (2048, 8, 256),
            "wire selected different expert geometry"
        );
        let rows = request.rows() as usize;
        let inputs = RoutedRows {
            x_bf16,
            ids_i32,
            weights_bf16: self
                .wire_routes
                .as_ref()
                .context("F32 wire routes require a wire slot")?
                .buffer,
        };
        ensure!(
            request.hidden().len() == rows * 2048 * 2,
            "wire hidden geometry differs from H2048"
        );
        // SAFETY: enqueue validates every view before narrowing routes and launching on this stream.
        unsafe {
            self.enqueue(
                resident,
                request.layer() as usize,
                rows,
                &inputs,
                Some(wire_weights_f32),
                stream,
            )
        }
    }
}
