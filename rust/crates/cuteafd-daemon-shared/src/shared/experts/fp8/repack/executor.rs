//! Spark-to-card copies share the cache's staging leases and event fences.
use super::{Direction, Endpoint, Fp8Layer, RepackPlan};
use crate::shared::{
    experts::{
        cache::{CardRepack, GpuCardRepackSpec, GpuRepackExecutor},
        fp8::Fp8Storage,
    },
    memory::device::Device,
};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary};
use std::{collections::BTreeMap, ffi::c_void, rc::Rc};

/// One admitted card shard. The executor keeps the backing allocations live
/// through shutdown, including quarantine after a failed drain.
pub struct Fp8Target<'a> {
    pub layer: Rc<Fp8Layer<'a>>,
    pub plan: Rc<RepackPlan>,
    pub slots: usize,
}

pub struct Fp8Card<'a> {
    pub layers: BTreeMap<usize, Fp8Target<'a>>,
}

/// Use the target's plan and reserve the unpublished physical destination
/// until its fence completes. The staging ring index is independent.
pub struct Fp8Move {
    pub plan: Rc<RepackPlan>,
    pub destination: usize,
}

impl RepackPlan {
    fn check_card(&self, rank: usize, world: usize) -> Result<()> {
        ensure!(
            self.world == world && matches!(self.endpoint, Endpoint::Card(r) if r == rank),
            "FP8 repack plan disagrees with card {rank}/{world}"
        );
        Ok(())
    }
}

fn address_range(buffer: CuteafdDeviceBuffer) -> Result<std::ops::Range<usize>> {
    let start = buffer.ptr.addr();
    ensure!(start != 0 && buffer.bytes > 0, "invalid FP8 buffer");
    let end = start
        .checked_add(buffer.bytes)
        .context("FP8 buffer address overflow")?;
    Ok(start..end)
}

impl<'a> GpuRepackExecutor<'a, Fp8Card<'a>> {
    pub fn new_fp8(
        library: &'a NativeLibrary,
        specs: Vec<GpuCardRepackSpec<'a, Fp8Card<'a>>>,
        slot_count: usize,
    ) -> Result<Self> {
        // A lease retains the pull memory but does not guarantee a separate
        // allocation. Check the whole ring against every slot on its device.
        let mut rings = Vec::new();
        for spec in &specs {
            if let Some(area) = &spec.area {
                let buffer = area.buffer();
                ensure!(
                    buffer.device_id == spec.device_id,
                    "FP8 pull area device mismatch"
                );
                rings.push((buffer.device_id, address_range(buffer)?));
            }
        }
        for (rank, spec) in specs.iter().enumerate() {
            for (&id, target) in &spec.targets.layers {
                let Fp8Target { layer, plan, slots } = target;
                plan.check_card(rank, specs.len())?;
                ensure!(
                    *slots > 0
                        && layer.layer == id
                        && plan.slice.layer as usize == id
                        && layer.slice == plan.slice
                        && layer.regions.len() == plan.strides.len(),
                    "invalid FP8 target for layer {id}"
                );
                for (region, stride) in layer.regions.iter().zip(&plan.strides) {
                    let region = region.as_ref().context("missing FP8 target plane")?;
                    let owner = match &region._storage {
                        Fp8Storage::Owned { _allocation } => _allocation.library,
                        Fp8Storage::Shared { _arena } => _arena.device().library,
                    };
                    ensure!(
                        std::ptr::eq(owner, library)
                            && region.buffer.device_id == spec.device_id
                            && stride.checked_mul(*slots) == Some(region.buffer.bytes),
                        "FP8 target plane disagrees with device or capacity for layer {id}"
                    );
                    let plane = address_range(region.buffer)?;
                    for (device, ring) in &rings {
                        ensure!(
                            *device != spec.device_id
                                || ring.end <= plane.start
                                || plane.end <= ring.start,
                            "FP8 pull area overlaps target plane for layer {id}"
                        );
                    }
                }
            }
        }
        Self::from_cards(library, specs, slot_count)
    }
}

impl CardRepack for Fp8Card<'_> {
    type Plan = Fp8Move;

    fn pull_bytes(request: &Self::Plan, rank: usize, world: usize) -> Result<usize> {
        request.plan.check_card(rank, world)?;
        Ok(request.plan.staging_bytes())
    }

    fn prepare<'b>(
        &'b mut self,
        device: Device<'b>,
        staging: CuteafdDeviceBuffer,
        _slot: usize,
        request: &'b Self::Plan,
    ) -> Result<impl FnOnce(*mut c_void) -> Result<()> + 'b> {
        let plan = &request.plan;
        let target = self
            .layers
            .get(&(plan.slice.layer as usize))
            .context("missing FP8 target")?;
        // Identical destination slices can have different Spark wire orders.
        ensure!(Rc::ptr_eq(plan, &target.plan), "unbound FP8 wire plan");
        let planes = plan.slot_planes(&target.layer, request.destination, staging)?;
        // SAFETY: the executor owns both the staging lease and target through
        // the fence, and launches on this device's dedicated repack stream.
        Ok(move |stream| unsafe {
            plan.enqueue_planes(device.library, &planes, staging, Direction::Unpack, stream)
        })
    }

    fn complete(&self, _slot: usize) -> Result<()> {
        // E4M3 and FP32 scales are copied verbatim. There is no device-side
        // conversion that could refuse a row after the event signals.
        Ok(())
    }
}
