//! Native GLM Flash FITQ 2.0 coordinator rank. The caller supplies the admitted
//! rank and explicit routed policy. Public launch selection is unchanged.
//!
//! Delegates manifest validation, aligned workspace sizing, and rank-wide arena
//! mounting through the generalized [`super::fitq2`] loader.
use super::{Exl3Tp2Weights, RtxShard, fitq2, validate_layers};
use crate::shared::{
    experts::exl3::{
        execution::{Exl3Execution, Exl3RowPolicy},
        glmf_fitq2 as staging,
    },
    memory::device::Device,
};
use anyhow::{Result, ensure};
use cuteafd_core::{ExpertGeometry, expert_geometry};
use cuteafd_loader_io::Exl3Codebook;
use cuteafd_loader_placement::{
    V41Exl3Layer,
    formats::fitq2::ExpertTileOrder,
    placement::rtx_onboard::routed_capacity_manifest,
    plan::{checkpoint::CheckpointView, fitq_prefill::Policy},
};
use std::path::Path;

fn workspace(package: &Path, tp: usize, rows: usize, policy: Policy) -> Result<usize> {
    let geometry = ExpertGeometry::GLM5_FLASH;
    let row_policy = Exl3RowPolicy::for_geometry(geometry);
    for capacity in row_policy.capacities(rows)? {
        let meta = routed_capacity_manifest(package, Exl3Codebook::FitqF32, capacity, policy)?;
        Exl3Execution::validate_glmf_fitq2(meta, capacity, tp)?;
    }
    fitq2::fitq2_rtx_workspace_bytes(
        geometry,
        package,
        tp,
        rows,
        policy,
        ExpertTileOrder::InputMajor,
    )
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
        max_rows: usize,
        budget: usize,
        policy: Policy,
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
        // Enforce GLM Flash's Q2/Q3 tier restriction before delegating to the
        // generalized FITQ 2.0 RTX loader.
        let _ = workspace(package, world, max_rows, policy)?;
        let plans = layers
            .iter()
            .map(|&layer| {
                let (plan, _) = staging::plan(view, layer, world, rank as usize, policy.routed())?;
                Ok((V41Exl3Layer::Backbone(layer), plan))
            })
            .collect::<Result<Vec<_>>>()?;
        Self::load_fitq2(
            device,
            geometry,
            view,
            package,
            shard,
            plans,
            max_rows,
            budget,
            policy,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
                let mut unmarked = routed_capacity_manifest(&rank, Exl3Codebook::FitqF32, 1024, policy)?;
                unmarked.as_object_mut().unwrap().remove("fitq2_routed_layout");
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
