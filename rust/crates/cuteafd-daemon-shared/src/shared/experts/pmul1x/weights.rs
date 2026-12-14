//! Immutable per-layer views of the rank's checked native K1.5 weight arena.
use crate::shared::{
    experts::{
        exlr8::{upload_units, view},
        layer::ExpertLoadBudget,
        weight_layout,
    },
    memory::{
        DeviceAllocation, HostAllocation,
        device::Device,
        receipts::Inventory,
        weight_arena::{DeviceWeightArena, ReadyArena},
    },
};
use anyhow::{Context, Result, ensure};
use cuteafd_core::{
    expert_geometry::Pmul1xSlice,
    memory_layout::{arena_class, ArenaTag, Tag},
};
use cuteafd_ffi::{
    CuteafdDeviceBuffer, NativeLibrary,
    pmul1x::{Role, RolePrograms},
};
use cuteafd_loader::plan::exlr8::{
    pmul1x::{HIDDEN, Pmul1xCatalog},
    residency::pmul1x::{PmulRankData, PmulRankTables, UNIT_STAGING_BYTES},
};
use std::{ops::Range, rc::Rc};

pub fn arena_tag(role: Role) -> ArenaTag<arena_class::Immutable> {
    ArenaTag::experts(match role {
        Role::Spark => "experts/spark-pmul1x",
        Role::Rtx => "experts/pmul1x",
    })
}

enum Owner<'a> {
    Mount(DeviceAllocation<'a>),
    Push(Rc<ReadyArena<'a>>),
}

pub struct PmulWeights<'a> {
    buffer: CuteafdDeviceBuffer,
    owner: Owner<'a>,
    layer: usize,
    world: usize,
    rank: usize,
    unit_limit: usize,
    operands: [CuteafdDeviceBuffer; 5],
    role: Role,
    seal: String,
    slice: Option<Pmul1xSlice>,
    pub budget: ExpertLoadBudget,
}

fn region(buffer: CuteafdDeviceBuffer, range: Range<usize>) -> Result<CuteafdDeviceBuffer> {
    view(buffer, range.start, range.len())
}

/// Pointers are rebased only after the final device arena address is known.
/// The synchronous window is released before the banked unit uploader starts.
pub fn initialize_tables(
    library: &NativeLibrary,
    buffer: CuteafdDeviceBuffer,
    plan: &PmulRankTables,
) -> Result<()> {
    ensure!(
        buffer.bytes == plan.layout.resident_bytes(),
        "PMUL weight region differs from checked rank layout"
    );
    let layout = &plan.layout;
    let tables = plan.descriptors(buffer.ptr as u64)?;
    let mut staging = HostAllocation::new(
        library,
        layout.pointers().len(),
        Tag::staging("experts/pmul1x-descriptors"),
    )?;
    for (offset, values) in layout.signs_offsets().into_iter().zip(&plan.signs) {
        ensure!(values.len() == HIDDEN, "invalid PMUL sign vector");
        staging.bytes_mut()[..HIDDEN].copy_from_slice(values);
        library.copy_host_buffer_h2d(view(buffer, offset, HIDDEN)?, staging.buffer, HIDDEN)?;
    }
    let pointers = layout.pointers();
    ensure!(
        tables.pointers.len() * 8 == pointers.len(),
        "PMUL pointer table extent differs"
    );
    for (dst, ptr) in staging
        .bytes_mut()
        .chunks_exact_mut(8)
        .zip(&tables.pointers)
    {
        dst.copy_from_slice(&ptr.to_le_bytes());
    }
    library.copy_host_buffer_h2d(
        region(buffer, pointers.clone())?,
        staging.buffer,
        pointers.len(),
    )?;
    for (range, values) in [
        (layout.counts(), tables.counts),
        (layout.mapping(), tables.mapping),
    ] {
        ensure!(
            values.len() * 4 == range.len() && range.len() <= staging.buffer.bytes,
            "PMUL rank table extent differs"
        );
        for (dst, value) in staging.bytes_mut().chunks_exact_mut(4).zip(values) {
            dst.copy_from_slice(&value.to_le_bytes());
        }
        library.copy_host_buffer_h2d(
            region(buffer, range.clone())?,
            staging.buffer,
            range.len(),
        )?;
    }
    Ok(())
}

impl<'a> PmulWeights<'a> {
    fn mount_receipt(plan: &PmulRankData) -> Result<ExpertLoadBudget> {
        let budget = plan.mount_budget();
        Ok(ExpertLoadBudget {
            resident_bytes: plan.layout.resident_bytes(),
            device_staging_bytes: 0,
            pinned_host_bytes: budget.pinned_peak(),
            read_scratch_bytes: budget
                .host_peak()?
                .checked_sub(budget.pinned_peak())
                .context("invalid PMUL host allocation census")?,
        })
    }

    pub fn device(&self) -> i32 {
        self.buffer.device_id
    }
    pub fn world(&self) -> usize {
        self.world
    }
    pub fn rank(&self) -> usize {
        self.rank
    }
    pub fn host_bytes(&self) -> usize {
        self.seal.capacity()
            + self.slice.as_ref().map_or(0, |s| {
                s.source_sha256.capacity() + s.program_sha256.capacity() + s.unit_map.capacity()
            })
    }
    pub fn role(&self) -> Role {
        self.role
    }
    pub fn program_seal(&self) -> &str {
        &self.seal
    }
    pub fn layer(&self) -> usize {
        self.layer
    }
    pub fn unit_limit(&self) -> usize {
        self.unit_limit
    }
    pub fn resident_bytes(&self) -> usize {
        self.buffer.bytes
    }
    pub fn backing(&self) -> Result<CuteafdDeviceBuffer> {
        match &self.owner {
            Owner::Push(rank) => Ok(rank.allocation_buffer()),
            Owner::Mount(view) => Ok(view.backing.as_ref().and_then(|a| a.weight_backing())
                .context("missing PMUL mounted weight arena")?.buffer),
        }
    }
    pub fn spark_slice(&self) -> Result<&Pmul1xSlice> {
        self.slice
            .as_ref()
            .context("cannot publish an RTX local rank as a Spark owner")
    }
    pub fn static_operands(&self) -> Result<[CuteafdDeviceBuffer; 5]> {
        Ok(self.operands)
    }

    pub fn allocation_receipts(
        &self,
        inventory: &mut Inventory<'_>,
        name: &str,
    ) -> Result<()> {
        match &self.owner {
            Owner::Mount(allocation) => allocation.inventory(inventory, name),
            Owner::Push(rank) => rank.inventory_view(inventory, name, self.buffer),
        }
    }

    fn ready(
        buffer: CuteafdDeviceBuffer,
        owner: Owner<'a>,
        plan: &PmulRankTables,
        programs: &RolePrograms,
        budget: ExpertLoadBudget,
    ) -> Result<Rc<Self>> {
        ensure!(
            buffer.bytes == plan.layout.resident_bytes() && !buffer.ptr.is_null(),
            "invalid PMUL resident backing"
        );
        let layout = &plan.layout;
        let [sign_in, sign_out] = layout.signs_offsets();
        let operands = [
            region(buffer, layout.pointers())?,
            region(buffer, layout.counts())?,
            region(buffer, layout.mapping())?,
            view(buffer, sign_in, HIDDEN)?,
            view(buffer, sign_out, HIDDEN)?,
        ];
        let slice = if programs.role() == Role::Spark {
            Some(plan.spark_slice(programs)?)
        } else {
            None
        };
        Ok(Rc::new(Self {
            buffer,
            owner,
            operands,
            slice,
            unit_limit: layout.unit_limit(),
            layer: layout.unit_map().layer,
            world: layout.unit_map().world,
            rank: layout.unit_map().rank,
            role: programs.role(),
            seal: programs.seal().to_owned(),
            budget,
        }))
    }

    pub fn from_push(
        rank: Rc<ReadyArena<'a>>,
        region_index: usize,
        plan: PmulRankTables,
        programs: &RolePrograms,
    ) -> Result<Rc<Self>> {
        programs
            .role()
            .require_device(rank.device().library, rank.device().id)?;
        let buffer = rank.region(region_index)?.buffer();
        let budget = ExpertLoadBudget {
            resident_bytes: plan.layout.resident_bytes(),
            device_staging_bytes: 0,
            pinned_host_bytes: plan.layout.pointers().len(),
            read_scratch_bytes: plan.layout.descriptor_host_bytes()?,
        };
        Self::ready(buffer, Owner::Push(rank), &plan, programs, budget)
    }

    pub fn mount(
        library: &'a NativeLibrary,
        device: i32,
        catalog: &Pmul1xCatalog,
        layers: &[usize],
        world: usize,
        rank: usize,
        programs: &RolePrograms,
    ) -> Result<Vec<Rc<Self>>> {
        ensure!(
            layers.windows(2).all(|pair| pair[0] < pair[1]),
            "PMUL layers must be ordered and unique"
        );
        if layers.is_empty() {
            return Ok(Vec::new());
        }
        let device = Device {
            library,
            id: device,
        };
        programs.role().require_device(library, device.id)?;
        device.run(|| {
            let mut regions = Vec::with_capacity(layers.len());
            for &layer in layers {
                let layout = PmulRankData::layout(layer, world, rank)?;
                regions.push((format!("layer.{layer}"), layout.resident_bytes()));
            }
            let layout = weight_layout::layout(device.id, "pmul1x-k1p5", regions)?;
            let layout = if programs.role() == Role::Spark { layout.with_spark_carveout()? } else { layout };
            let arena =
                DeviceWeightArena::new(device, layout, arena_tag(programs.role()))?;
            super::super::load_in_rank_order(layers, rank, |_, layer| {
                let plan = catalog.rank_data(layer, world, rank)?;
                let allocation = DeviceAllocation::from_allocation(
                    arena.view(&format!("layer.{layer}"), plan.layout.resident_bytes())?,
                );
                let buffer = allocation.buffer;
                initialize_tables(library, buffer, &plan)?;
                upload_units(library, buffer, &plan.loads, UNIT_STAGING_BYTES)?;
                Self::ready(
                    buffer,
                    Owner::Mount(allocation),
                    &plan,
                    programs,
                    Self::mount_receipt(&plan)?,
                )
            })
        })
    }
}
