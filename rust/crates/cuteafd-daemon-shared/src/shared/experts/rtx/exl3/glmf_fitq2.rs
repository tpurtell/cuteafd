//! Native GLM Flash FITQ 2.0 coordinator rank. The caller supplies the admitted
//! rank and explicit routed policy. Public launch selection is unchanged.
//!
//! Builds GLM Flash paired `fq2+fq3` or 3–4 code slot plans once and delegates
//! manifest validation, aligned workspace sizing, residency building, and
//! rank-wide arena mounting straight into [`super::fitq2`].
pub mod draft;
use super::{Exl3Tp2Weights, RtxShard, validate_layers};
use crate::shared::{experts::exl3::glmf_fitq2 as staging, memory::device::Device};
use anyhow::{Context, Result, ensure};
use cuteafd_core::{ExpertGeometry, expert_geometry};
use crate::shared::memory::{push_fitq2::RtxSet, weight_arena::ReadyArena};
use super::fitq2::RtxRoutedPreflight;
use cuteafd_loader_placement::{
    V41Exl3Layer,
    formats::fitq2::{ExpertTileOrder, RoutedLayerStaging, RtxWorkspace},
    plan::{checkpoint::CheckpointView, fitq_decode::RoutedPrograms, fitq_prefill::Policy},
};
use std::path::Path;

fn rank_layers(
    view: &CheckpointView,
    shard: RtxShard,
    layers: &[usize],
    workspace: RtxWorkspace,
) -> Result<Vec<(usize, RoutedLayerStaging)>> {
    super::fitq2::check_activation_blocks(view, workspace.policy)?;
    let geometry = ExpertGeometry::GLM5_FLASH;
    ensure!(
        geometry == expert_geometry(),
        "native GLM Flash expert geometry required"
    );
    let (world, rank) = match shard {
        RtxShard::Whole => (1, 0),
        RtxShard::Tp2 { rank } => (2, rank),
    };
    validate_layers(layers, rank)?;
    let (programs, plans) = staging::plans(
        view, layers, world, rank as usize, workspace.policy.prefill, false,
    )?;
    let expected_policy = programs.rtx(workspace.policy.prefill, workspace.policy.decode);
    ensure!(
        workspace.policy == expected_policy,
        "GLM Flash FITQ 2.0 routed program selection {:?} disagrees with checkpoint policy {:?}",
        workspace.policy,
        expected_policy
    );
    Ok(layers.iter().copied().zip(plans).collect())
}

/// The same physical layers drive both the delivery recipe and the execution
/// owner. Only the shared receiver can commit the arena used by `adopt`.
pub struct RoutedDelivery<'v> {
    view: &'v CheckpointView,
    device: i32,
    check: RtxRoutedPreflight,
    layers: Vec<(usize, RoutedLayerStaging)>,
}

impl<'v> RoutedDelivery<'v> {
    pub fn prepare(
        view: &'v CheckpointView,
        device: i32,
        package: &Path,
        shard: RtxShard,
        layers: &[usize],
        workspace: RtxWorkspace,
        budget: usize,
    ) -> Result<Self> {
        let layers = rank_layers(view, shard, layers, workspace)?;
        Self::prepare_plans(view, device, package, layers, workspace, budget)
    }

    /// Like [`Self::prepare`], using preplanned [`RoutedLayerStaging`] descriptors (supporting
    /// partial-residency `#1520` static expert cache layers alongside whole-pinned layers).
    pub fn prepare_plans(
        view: &'v CheckpointView,
        device: i32,
        package: &Path,
        layers: Vec<(usize, RoutedLayerStaging)>,
        workspace: RtxWorkspace,
        budget: usize,
    ) -> Result<Self> {
        let first = &layers.first().context("empty GLM Flash delivery")?.1;
        let check = RtxRoutedPreflight::check(
            view, ExpertGeometry::GLM5_FLASH, [first.rank, first.world], device,
            package.to_owned(), workspace.rows, workspace.policy, ExpertTileOrder::InputMajor,
            &layers, budget,
        )?;
        ensure!(check.workspace.requests == workspace.requests, "GLM Flash FITQ workspace changed after admission");
        Ok(Self { view, device, check, layers })
    }

    pub fn layers(&self) -> Vec<&RoutedLayerStaging> {
        self.layers.iter().map(|(_, plan)| plan).collect()
    }

    pub fn set(&self, tail_bytes: usize, pinned_bytes: usize) -> Result<RtxSet> {
        RtxSet::new(
            self.view.snapshot(),
            self.layers.iter().map(|(_, layer)| layer.clone()).collect(),
            self.check.arena_bytes,
            tail_bytes,
            pinned_bytes,
        )
    }

    pub fn adopt<'a>(self, device: Device<'a>, owner: ReadyArena<'a>) -> Result<Exl3Tp2Weights<'a>> {
        ensure!(device.id == self.device, "GLM Flash delivery changed device");
        Exl3Tp2Weights::adopt_fitq2(
            device, ExpertGeometry::GLM5_FLASH, self.view, &self.check, &self.layers, owner,
        )
    }
}

impl<'a> Exl3Tp2Weights<'a> {
    /// Load a selected rank directly from the manifest. The returned owner uses
    /// the ordinary canonical decode lane and certifies the FC2 bound and SUH
    /// uniformity from the staged buffers on the first A8 execution bind.
    pub fn load_glmf_fitq2(
        device: Device<'a>,
        view: &CheckpointView,
        package: &Path,
        shard: RtxShard,
        layers: Vec<usize>,
        workspace: RtxWorkspace,
        budget: usize,
    ) -> Result<Self> {
        let plans = rank_layers(view, shard, &layers, workspace)?;
        Self::load_glmf_fitq2_plans(device, view, package, shard, plans, workspace, budget)
    }

    /// Like [`Self::load_glmf_fitq2`], loading preplanned whole or partial-residency
    /// [`RoutedLayerStaging`] descriptors into one unified device arena (`#1520` Step 2b).
    pub fn load_glmf_fitq2_plans(
        device: Device<'a>,
        view: &CheckpointView,
        package: &Path,
        shard: RtxShard,
        layers: Vec<(usize, RoutedLayerStaging)>,
        workspace: RtxWorkspace,
        budget: usize,
    ) -> Result<Self> {
        let plans = layers
            .into_iter()
            .map(|(id, plan)| (V41Exl3Layer::Backbone(id), plan))
            .collect();
        Self::load_fitq2(
            device, ExpertGeometry::GLM5_FLASH, view, package, shard, plans, workspace, budget,
        )
    }
}

/// Validate the GLM Flash paired Q2/Q3 or slot-class contract as well as the shared Option-C ABI.
pub fn workspace_requests(
    package: &Path,
    tp: usize,
    rows: usize,
    policy: impl Into<RoutedPrograms>,
) -> Result<[usize; 2]> {
    let geometry = ExpertGeometry::GLM5_FLASH;
    super::fitq2::fitq2_rtx_workspace_requests(
        geometry,
        package,
        tp,
        rows,
        policy,
        ExpertTileOrder::InputMajor,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::experts::exl3::execution::Exl3Execution;
    use cuteafd_loader_io::Exl3Codebook;
    use cuteafd_loader_placement::{
        placement::rtx_onboard::routed_capacity_manifest,
        plan::fitq_prefill::Policy,
    };

    fn workspace(package: &Path, tp: usize, rows: usize, policy: Policy) -> Result<usize> {
        let [scratch, output] = workspace_requests(package, tp, rows, policy)?;
        assert_eq!(output, rows * 4096 * 4);
        assert!(scratch > 0);
        Ok(scratch)
    }

    #[test]
    #[ignore = "requires a real native GLM Flash C6 Q2/Q3 coordinator package"]
    fn glmf_fitq2_sm120_package() -> Result<()> {
        let root = std::path::PathBuf::from(std::env::var("CUTEAFD_TEST_GLMF_FITQ2_PACKAGE")?);
        for tp in [1, 2] {
            let rank = root.join(format!("rtx-tp{tp}"));
            assert_eq!(
                workspace(&rank, tp, 128, Policy::Exact)?,
                workspace(&rank, tp, 128, Policy::Int8)?
            );
            for policy in [Policy::Exact, Policy::Int8] {
                assert!(workspace(&rank, tp, 1024, policy)? > 0);
                assert!(workspace(&rank, 3 - tp, 1024, policy).is_err());
                // A pre-C6 manifest can otherwise have identical tier IDs and scale width.
                let mut unmarked =
                    routed_capacity_manifest(&rank, Exl3Codebook::FitqF32, 1024, policy)?;
                unmarked
                    .as_object_mut()
                    .unwrap()
                    .remove("fitq2_routed_layout");
                assert!(
                    Exl3Execution::validate_glmf_fitq2(unmarked, 1024, tp)
                        .unwrap_err()
                        .to_string()
                        .contains("Option-C")
                );
            }
        }
        Ok(())
    }
}
