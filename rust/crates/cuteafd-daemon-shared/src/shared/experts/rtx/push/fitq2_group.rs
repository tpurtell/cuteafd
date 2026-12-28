//! One admission and delivery contract for FITQ groups with a dense core and routed sets.
use super::load_fitq2_alone;
use crate::shared::{
    memory::{
        device::{Allocation, Device},
        push_fitq2::RtxSet,
        push_fitq2_dense::{self, DenseContract, DenseHostDemand, Selection},
        weight_arena::{DeviceWeightArena, ReadyArena},
    },
    placement::SparkAdmission,
};
use anyhow::{ensure, Result};
use cuteafd_loader_placement::{
    formats::fitq2::{DenseProjectionStaging, ExpertTileOrder},
    plan::checkpoint::CheckpointView,
    serving_capacity::WeightArenaLayout,
};
use std::{collections::BTreeMap, net::SocketAddr};

pub enum Peers<'p> {
    Sparks { admission: SparkAdmission, peers: &'p [SocketAddr], tile_order: ExpertTileOrder },
    None,
}

pub struct Delivered<'d, W> {
    pub weights: W,
    pub routed: Vec<ReadyArena<'d>>,
}

pub type Selector<'c> = dyn Fn(&CheckpointView, usize, &[DenseProjectionStaging]) -> Result<BTreeMap<String, Selection>> + 'c;

/// The family supplies the per-card plan and binds the committed views into typed weights.
pub trait Fitq2Group<const N: usize> {
    type Weights<'d>;
    fn view(&self) -> &CheckpointView;
    fn layout(&self, rank: usize) -> &WeightArenaLayout;
    fn selection(&self, view: &CheckpointView, rank: usize, staging: &[DenseProjectionStaging]) -> Result<BTreeMap<String, Selection>>;
    fn contract<'c>(&'c self, selection: &'c Selector<'c>) -> DenseContract<'c>;
    fn bind<'d>(&self, rank: usize, views: BTreeMap<String, Allocation<'d>>) -> Result<Self::Weights<'d>>;

    fn layouts(&self) -> [WeightArenaLayout; N] {
        std::array::from_fn(|rank| self.layout(rank).clone())
    }

    /// Per-card host staging excluding the ring.
    fn demand(&self) -> Result<[DenseHostDemand; N]> {
        push_fitq2_dense::host_demand(self.view(), &self.layouts(),
            Some(&self.contract(&|view, rank, staging| self.selection(view, rank, staging))))
    }

    fn deliver<'d>(&self, peers: Peers, devices: [Device<'d>; N], admitted: [usize; N], sets: Vec<[RtxSet; N]>)
        -> Result<Vec<Delivered<'d, Self::Weights<'d>>>> {
        let count = sets.len();
        let selection = |view: &CheckpointView, rank: usize, staging: &[DenseProjectionStaging]| self.selection(view, rank, staging);
        let contract = self.contract(&selection);
        let owners = match peers {
            Peers::Sparks { admission, peers, tile_order } =>
                admission.load_fitq2_core_routed(peers, devices, self.layouts(), Some(contract), None, admitted, sets, tile_order)?,
            Peers::None => load_fitq2_alone(self.view(), devices, self.layouts(), contract, admitted, sets)?,
        };
        ensure!(owners.len() == N, "FITQ push group: {} of {N} cards", owners.len());
        owners.into_iter().enumerate().map(|(rank, owners)| {
            ensure!(owners.exact.is_none() && owners.routed.len() == count && owners.core.allocation().device.id == devices[rank].id,
                "FITQ push group: card {rank} received other weights than planned");
            let views = committed_views(rank, self.layout(rank), &owners.core)?;
            Ok(Delivered { weights: self.bind(rank, views)?, routed: owners.routed })
        }).collect()
    }
}

/// Each view retains the backing allocation after the arena handle drops.
pub fn committed_views<'d>(rank: usize, layout: &WeightArenaLayout, arena: &DeviceWeightArena<'d>)
    -> Result<BTreeMap<String, Allocation<'d>>> {
    ensure!(arena.layout() == layout, "FITQ push group: card {rank}'s arena differs from its plan");
    layout.views().iter().map(|(name, extent)| Ok((name.clone(), arena.view(name, extent.bytes())?))).collect()
}
