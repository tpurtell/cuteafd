//! Multi-family test wrappers for Layer-3 coordinator tests (`cuteafd-loader`).
use cuteafd_loader_placement::plan::checkpoint::{Checkpoint, CheckpointView};
use cuteafd_loader_plan::plan::{PlanError, PlanOptions, PlanReport};
use std::path::Path;

pub use cuteafd_loader_placement::plan::testing::*;
pub use cuteafd_loader_plan::plan::testing::{
    env, injected_host_memory, plan_with_families, write_glm5_dflash2_drafter, SimCluster,
    SimulatedHost, FULL_PLAN_CPU_LIMIT,
};
pub use cuteafd_loader_deepseek::plan::testing::{
    write_v4_pro_exl3_snapshot, write_v4_pro_mxfp4_snapshot, write_v4_snapshot,
    write_v4_snapshot_with_dspark,
};
pub use cuteafd_loader_ergo::plan::testing::{
    add_ergo_reply_ref, publish_ergo_reply_ref, write_ergo_mc_snapshot,
};
pub use cuteafd_loader_glm5::plan::testing::{glm5_native_programs, glm_k6_programs};
pub use cuteafd_loader_glm5_flash::plan::testing::{glm5_flash_tensors, glm5_flash_vision_tensors};
pub use cuteafd_loader_glm54::families::glm54::testing::{write_planner_inputs as write_glm54_planner_inputs, PlannerInputs as Glm54PlannerInputs};
pub use cuteafd_loader_ling33::families::ling33::testing::{
    dense_code_4bpw as ling33_dense_code_4bpw, expert_code_2bpw as ling33_expert_code_2bpw,
    expert_code_4bpw as ling33_expert_code_4bpw, full_dense_ladder_code as ling33_full_dense_ladder_code,
    write_official_programs as write_ling33_official_programs, write_official_snapshot as write_ling33_official_snapshot, write_planner_inputs as write_ling33_planner_inputs, write_stock_package as write_ling33_stock_package,
};
pub use cuteafd_loader_kimi_k3::plan::testing::{
    kimi_record_manifests, write_kimi_complete_headers, write_kimi_core_snapshot,
    write_kimi_installed_inventory, write_kimi_snapshot,
};
pub use cuteafd_loader_muse_glimmer::families::muse_glimmer::testing::{
    config as muse_glimmer_config, fixture as write_muse_glimmer_fixture,
};
pub use cuteafd_loader_qwen4::plan::testing::{
    qwen4_coordinator, write_qwen4_moe_fixture, write_qwen4_moe_mc_snapshot,
    write_qwen4_moe_mc_snapshot_with_drafter,
};

/// Multi-family wrapper around `cuteafd_loader_plan::plan::testing::BudgetedPlanInput`
/// using the complete workspace family registry.
pub struct BudgetedPlanInput(cuteafd_loader_plan::plan::testing::BudgetedPlanInput);

impl BudgetedPlanInput {
    pub fn open(snapshot: &Path) -> anyhow::Result<Self> {
        Ok(Self(cuteafd_loader_plan::plan::testing::BudgetedPlanInput::open_with_families(
            snapshot, super::family_registry::registry(),
        )?))
    }

    pub fn open_on(snapshot: &Path, host: SimulatedHost) -> anyhow::Result<Self> {
        Ok(Self(cuteafd_loader_plan::plan::testing::BudgetedPlanInput::open_on_with_families(
            snapshot, host, super::family_registry::registry(),
        )?))
    }

    pub fn open_view(view: &CheckpointView) -> anyhow::Result<Self> {
        Ok(Self(cuteafd_loader_plan::plan::testing::BudgetedPlanInput::open_view_with_families(
            view, super::family_registry::registry(),
        )?))
    }

    pub fn from_checkpoint(checkpoint: Checkpoint) -> Self {
        Self(cuteafd_loader_plan::plan::testing::BudgetedPlanInput::from_checkpoint_with_families(
            checkpoint, super::family_registry::registry(),
        ))
    }

    pub fn raw(&self) -> &cuteafd_loader_plan::plan::PlanInput {
        self.0.raw()
    }
}

impl std::ops::Deref for BudgetedPlanInput {
    type Target = cuteafd_loader_plan::plan::testing::BudgetedPlanInput;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

pub fn plan(snapshot: &Path, options: &PlanOptions) -> Result<PlanReport, PlanError> {
    BudgetedPlanInput::open(snapshot)?.plan(options)
}
