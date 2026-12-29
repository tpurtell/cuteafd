//! Family provenance adapter for the shared coordinator-local expert executor.
use super::ExpertWeights;
use crate::families::deepseek_v41::{
    v41_backbone_router::RouterOutput, v41_backbone_shared::SharedOutput,
};
use crate::shared::experts::{
    exl3::execution::Exl3Modules,
    local::LocalExpertWave as Execution,
    rtx::exl3::{Exl3Tp2, Exl3Tp2Weights},
};
use crate::shared::memory::device::Device;
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary};
use std::{path::Path, rc::Rc};

pub struct LocalExpertWave<'a>(Execution<'a>);
impl<'a> LocalExpertWave<'a> {
    pub fn device_bytes(library: &NativeLibrary, capacity: u32) -> Result<usize> {
        Execution::device_bytes(
            library,
            capacity,
            cuteafd_core::ExpertGeometry::DEEPSEEK_V41,
        )
    }
    pub fn device_bytes_for(library: &NativeLibrary, capacity: u32, nvfp4: bool) -> Result<usize> {
        Execution::device_bytes_for(
            library,
            capacity,
            nvfp4,
            cuteafd_core::ExpertGeometry::DEEPSEEK_V41,
        )
    }
    pub fn new(
        library: &'a NativeLibrary,
        weights: Rc<Vec<ExpertWeights<'a>>>,
        capacity: u32,
        budget: usize,
    ) -> Result<Self> {
        Ok(Self(Execution::new(
            library,
            weights,
            capacity,
            budget,
            cuteafd_core::ExpertGeometry::DEEPSEEK_V41,
        )?))
    }
    /// Complete EXL3 experts of the leading `layers` on one RTX, loaded once for every lane.
    /// `budget` is for the weights alone; the lanes' workspaces are admitted separately.
    pub fn load_exl3_weights(
        device: Device<'a>,
        catalog: &cuteafd_loader_placement::OfficialV41Catalog,
        package: &Path,
        layers: usize,
        capacity: u32,
        budget: usize,
        programs: impl Into<super::RoutedPrograms>,
    ) -> Result<Exl3Tp2Weights<'a>> {
        let programs = programs.into();
        let selection = super::selection(programs);
        let prefill = programs.prefill.into();
        let workspace = Exl3Tp2::whole_workspace_bytes_with_prefill(package, capacity as usize,
            cuteafd_core::ExpertGeometry::DEEPSEEK_V41, selection, prefill)?;
        Exl3Tp2::load_whole_weights_with_prefill(device, catalog, package, (0..layers).collect(), capacity as usize,
            budget.checked_add(workspace).context("local EXL3 load budget overflow")?, selection, prefill)
    }
    pub fn exl3_device_bytes(package: &Path, capacity: u32, programs: impl Into<super::RoutedPrograms>) -> Result<usize> {
        let programs = programs.into();
        Execution::exl3_selected_bytes(package, capacity, cuteafd_core::ExpertGeometry::DEEPSEEK_V41,
            super::selection(programs), programs.prefill.into())
    }
    pub fn new_exl3(
        weights: &Exl3Tp2Weights<'a>,
        package: &Path,
        capacity: u32,
        budget: usize,
        modules: Option<Vec<Exl3Modules<'a>>>,
    ) -> Result<Self> {
        Ok(Self(Execution::new_exl3(weights, package, capacity, budget,
            cuteafd_core::ExpertGeometry::DEEPSEEK_V41, modules)?))
    }
    pub fn contains(&self, layer: usize) -> bool {
        self.0.contains(layer)
    }
    fn inputs(
        &self,
        routed: &RouterOutput<'_>,
        shared: &SharedOutput<'_>,
    ) -> Result<[CuteafdDeviceBuffer; 3]> {
        ensure!(
            routed.binding()? == shared.binding()?
                && routed.layer == shared.layer
                && routed.rows == shared.rows,
            "local router and shared expert binding differ"
        );
        super::check_router_rows(routed.request_nvfp4(), self.0.uses_bf16_input())?;
        Ok([
            self.0
                .select_input(routed.rows, routed.input, routed.expert_input)?,
            routed.ids,
            routed.routing,
        ])
    }
    /// # Safety
    /// Router/shared outputs remain immutable until completion or failure drainage.
    pub unsafe fn execute(
        &mut self,
        phase: cuteafd_ffi::expert_usage::UsagePhase,
        routed: &RouterOutput<'_>,
        shared: &SharedOutput<'_>,
    ) -> Result<CuteafdDeviceBuffer> {
        let inputs = self.inputs(routed, shared)?;
        // SAFETY: provenance was checked; the caller retains both family outputs.
        unsafe {
            self.0
                .execute_buffers(phase, routed.layer, routed.rows, inputs, shared.values)
        }
    }
    /// # Safety
    /// Same retained input contract as execute, including cancellation drainage.
    pub async unsafe fn execute_cooperative(
        &mut self,
        phase: cuteafd_ffi::expert_usage::UsagePhase,
        routed: &RouterOutput<'_>,
        shared: &SharedOutput<'_>,
    ) -> Result<CuteafdDeviceBuffer> {
        let inputs = self.inputs(routed, shared)?;
        // SAFETY: provenance was checked; the caller retains both family outputs.
        unsafe {
            self.0
                .execute_buffers_cooperative(phase, routed.layer, routed.rows, inputs, shared.values)
                .await
        }
    }
}
