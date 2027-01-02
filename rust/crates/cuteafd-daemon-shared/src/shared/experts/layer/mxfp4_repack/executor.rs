//! Spark-to-card repack on the shared online executor.
use super::{ExpertLayer, ExpertWeights, Mxfp4RepackPlan};
use crate::shared::{
    experts::cache::{CardRepack, GpuCardRepackSpec, GpuRepackExecutor},
    memory::{
        device::{Allocation, Device},
        HostAllocation,
    },
};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary};
use std::{collections::BTreeMap, ffi::c_void, rc::Rc};

/// The destination is an unpublished resident slot, independent of the
/// staging slot passed to the executor. Keep it reserved until completion.
pub struct Mxfp4Move {
    pub plan: Rc<Mxfp4RepackPlan>,
    pub destination: usize,
}

/// Supply admission-owned status words, one device and one pinned word per
/// staging slot. All layers on a card share the same staging ring.
pub struct Mxfp4Card<'a> {
    pub layers: BTreeMap<usize, Rc<ExpertWeights<'a>>>,
    pub status: Vec<(Allocation<'a>, HostAllocation<'a>)>,
}

fn check_card(target: ExpertLayer, rank: usize, world: usize) -> Result<()> {
    ensure!(
        match target {
            ExpertLayer::BackboneFull { .. } => world == 1 && rank == 0,
            ExpertLayer::BackboneTp2 { rank: r, .. } => world == 2 && r == rank,
            _ => false,
        },
        "MXFP4 target {target:?} disagrees with card {rank}/{world}"
    );
    Ok(())
}

impl<'a> GpuRepackExecutor<'a, Mxfp4Card<'a>> {
    pub fn new_mxfp4(
        library: &'a NativeLibrary,
        specs: Vec<GpuCardRepackSpec<'a, Mxfp4Card<'a>>>,
        slot_count: usize,
    ) -> Result<Self> {
        for (rank, spec) in specs.iter().enumerate() {
            ensure!(
                spec.targets.status.len() == slot_count,
                "MXFP4 staging status count mismatch"
            );
            for (&layer, weights) in &spec.targets.layers {
                check_card(weights.layer, rank, specs.len())?;
                ensure!(
                    weights.layer.layer() == layer
                        && weights
                            .buffers
                            .iter()
                            .all(|p| p.buffer.device_id == spec.device_id
                                && std::ptr::eq(p.library, library)),
                    "MXFP4 layer or device mismatch"
                );
            }
        }
        Self::from_cards(library, specs, slot_count)
    }
}

impl CardRepack for Mxfp4Card<'_> {
    type Plan = Mxfp4Move;

    fn pull_bytes(request: &Self::Plan, rank: usize, world: usize) -> Result<usize> {
        check_card(request.plan.target, rank, world)?;
        Ok(request.plan.staging_bytes())
    }

    fn prepare<'b>(
        &'b mut self,
        device: Device<'b>,
        staging: CuteafdDeviceBuffer,
        slot: usize,
        request: &'b Self::Plan,
    ) -> Result<impl FnOnce(*mut c_void) -> Result<()> + 'b> {
        let weights = self
            .layers
            .get(&request.plan.target.layer())
            .context("missing MXFP4 layer")?;
        let (error, host) = &mut self.status[slot];
        request
            .plan
            .prepare(device, staging, weights, request.destination, error, host)
    }

    fn complete(&self, slot: usize) -> Result<()> {
        Mxfp4RepackPlan::complete(&self.status[slot].1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_accept_matching_card_shards() {
        let full = ExpertLayer::BackboneFull { layer: 7 };
        assert!(check_card(full, 0, 1).is_ok());
        assert!(check_card(full, 0, 2).is_err());
        for rank in 0..2 {
            let tp = ExpertLayer::BackboneTp2 { layer: 7, rank };
            assert!(check_card(tp, rank, 2).is_ok());
            assert!(check_card(tp, 1 - rank, 2).is_err());
            assert!(check_card(tp, 0, 1).is_err());
            let spark = ExpertLayer::BackboneSparkTp {
                layer: 7,
                world: 2,
                rank,
            };
            assert!(check_card(spark, rank, 2).is_err());
        }
    }
}
