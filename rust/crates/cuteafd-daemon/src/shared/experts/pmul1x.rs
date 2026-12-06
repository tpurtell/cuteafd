//! Kimi's fixed group and A16 launch on a role-qualified physical device.
pub(crate) mod weights;

use crate::shared::memory::{
    Tag,
    device::{Allocation, Device},
    receipts::Inventory,
};
use anyhow::{Result, ensure};
use cuteafd_ffi::{
    CuteafdDeviceBuffer as Buffer,
    pmul1x::{KernelPair, Role, Schedule, Workspace},
    programs::Programs,
};
use std::{ffi::c_void, ops::Range};
use weights::PmulWeights;

/// One retained compute workspace. Inputs, outputs and immutable descriptors
/// belong to the caller and are bound directly on its ordered stream.
pub(crate) struct Arena<'a> {
    role: Role,
    program_seal: String,
    pair: KernelPair<'a>,
    layout: Workspace,
    storage: Allocation<'a>,
    unit_limit: usize,
}

impl<'a> Arena<'a> {
    pub(crate) fn new(
        device: Device<'a>,
        programs: &'a Programs<'a>,
        role: Role,
        schedule: Schedule,
        unit_limit: usize,
    ) -> Result<Self> {
        let program_seal = programs.pmul1x_role(role)?.seal().to_owned();
        let pair = device.run(|| KernelPair::bind(programs, role, schedule))?;
        let layout = Workspace::new(schedule, unit_limit)?;
        let owner = match schedule {
            Schedule::Decode => "experts/workspace/kimi_pmul1x_decode",
            Schedule::Prefill => "experts/workspace/kimi_pmul1x_prefill",
            Schedule::Segments => "experts/workspace/kimi_pmul1x_segments",
        };
        let storage = Allocation::new(device, layout.bytes, Tag::workspace(owner))?;
        Ok(Self {
            role,
            program_seal,
            pair,
            layout,
            storage,
            unit_limit,
        })
    }

    pub(crate) fn allocation_receipts(
        &self,
        inventory: &mut Inventory<'_>,
        name: &str,
    ) -> Result<()> {
        self.storage.inventory(inventory, name)
    }

    /// The caller keeps the rank image, workspace, all operands (including
    /// pointed-to segment rows) and the stream live through completion.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn launch(
        &self,
        weight: &PmulWeights<'a>,
        rows: usize,
        ids: Buffer,
        input: Buffer,
        route_weights: Buffer,
        output: Buffer,
        stream: *mut c_void,
    ) -> Result<()> {
        ensure!(
            weight.device() == self.storage.buffer.device_id
                && weight.unit_limit() <= self.unit_limit
                && weight.role() == self.role
                && weight.program_seal() == self.program_seal,
            "Kimi PMUL1x rank descriptors differ from execution workspace"
        );
        let component = |range: &Range<usize>| {
            crate::shared::prefix::view(self.storage.buffer, range.start, range.len())
        };
        let [pointers, unit_count, unit_map, signs_in, signs_out] = weight.static_operands()?;
        let group_expert = component(&self.layout.group_expert)?;
        let slots = component(&self.layout.route_slots)?;
        let count = component(&self.layout.group_count)?;
        let activation = component(&self.layout.activation)?;
        let group = [ids, input, signs_in, group_expert, slots, count, activation];
        let a16 = [
            activation,
            pointers,
            group_expert,
            slots,
            count,
            unit_count,
            unit_map,
            route_weights,
            component(&self.layout.intermediate)?,
            component(&self.layout.fc2)?,
            signs_out,
            output,
        ];
        // SAFETY: both programs run on the caller's stream in producer order.
        // The typed binding checks device, role, shape, alignment and extent.
        unsafe {
            self.pair
                .launch(rows, weight.unit_limit(), group, a16, stream)
        }?;
        Ok(())
    }
}
