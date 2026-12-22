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
use cuteafd_loader_glm5_flash::plan::families::glm5_flash::fitq2::routed_programs;
use cuteafd_loader_placement::{
    V41Exl3Layer,
    formats::fitq2::RtxWorkspace,
    plan::{checkpoint::CheckpointView, fitq_decode::RoutedPrograms, fitq_prefill::Policy},
};
use std::path::Path;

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
        let geometry = ExpertGeometry::GLM5_FLASH;
        ensure!(
            geometry == expert_geometry(),
            "native GLM Flash expert geometry required"
        );
        let (world, rank) = match shard {
            RtxShard::Whole => (1, 0),
            RtxShard::Tp2 { rank } => (2, rank),
        };
        validate_layers(&layers, rank)?;
        let programs = routed_programs(view)?
            .context("missing GLM Flash FITQ 2.0 routed layers")?;
        if workspace.policy.decode == Policy::Int8 {
            ensure!(
                programs.abi().is_paired(),
                "GLM Flash FITQ 2.0 slot-package INT8 decode is not supported"
            );
        }
        let expected_policy = programs.rtx(workspace.policy.prefill, workspace.policy.decode);
        ensure!(
            workspace.policy == expected_policy,
            "GLM Flash FITQ 2.0 routed program selection {:?} disagrees with checkpoint policy {:?}",
            workspace.policy,
            expected_policy
        );
        let plans = layers
            .iter()
            .map(|&layer| {
                let plan =
                    staging::plan(view, layer, world, rank as usize, workspace.policy.prefill, false)?;
                Ok((V41Exl3Layer::Backbone(layer), plan))
            })
            .collect::<Result<Vec<_>>>()?;
        Self::load_fitq2(
            device, geometry, view, package, shard, plans, workspace, budget,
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
    use cuteafd_loader_placement::formats::fitq2::ExpertTileOrder;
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
