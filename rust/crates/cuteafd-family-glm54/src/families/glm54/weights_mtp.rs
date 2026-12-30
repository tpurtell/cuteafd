//! Independently retired native drafter weights. No target embedding or head is duplicated.
use super::*;
use crate::shared::fitq2_staging::{stage_routed_layer, StagedRoutedLayer};
use cuteafd_core::memory_layout::{ArenaTag, MemoryKind};
use cuteafd_loader_glm54::families::glm54::{mtp::MtpStaging, Glm54Inputs, Launch};
use cuteafd_loader_placement::placement::planner::{
    CoordinatorDevices, Lifetime, Location, ResolvedPlan,
};

pub struct MtpWeights<'a> {
    pub core: Weights<'a>,
    pub experts: StagedRoutedLayer<'a>,
}

pub(super) fn sources(
    catalog: &Catalog,
    view: &CheckpointView,
    rank: &MtpStaging,
) -> Result<Vec<Fill>> {
    let packed = rank
        .dense
        .iter()
        .flat_map(|matrix| matrix.arena_regions())
        .chain(rank.experts.arena_regions.iter().cloned())
        .map(|(name, _)| name)
        .collect::<std::collections::BTreeSet<_>>();
    exact_fills(
        catalog,
        view,
        rank.experts.rank,
        rank.experts.world,
        rank.arena
            .views()
            .iter()
            .filter(|(name, _)| !packed.contains(*name))
            .map(|(name, extent)| (name, extent.bytes())),
    )
}

impl<'a> MtpWeights<'a> {
    /// Stage one rank at a time to share the admitted host staging budget.
    pub fn load(
        devices: &[Device<'a>],
        launch: &Launch,
        inputs: &Glm54Inputs,
        solved: &ResolvedPlan,
    ) -> Result<Vec<Self>> {
        let ranks = inputs.mtp().context("native MTP was not planned")?;
        let ids = devices.iter().map(|device| device.id).collect::<Vec<_>>();
        CoordinatorDevices::new(&ids)?;
        ensure!(
            devices.len() == ranks.len()
                && launch.bank.cards == ranks.len()
                && launch.catalog.cfg == inputs.cfg,
            "native MTP rank mismatch"
        );
        for (gpu, rank) in ranks.iter().enumerate() {
            ensure!(
                rank.snapshot == launch.view.snapshot()
                    && rank.experts.tile_order == launch.bank.tile_order,
                "native MTP staging belongs to another launch"
            );
            ensure!(
                solved
                    .facts
                    .allocations
                    .iter()
                    .any(|a| a.id == rank.arena.id()
                        && a.location == Location::coordinator(gpu as u8)
                        && a.bytes == rank.arena.bytes() as u64
                        && a.category == MemoryKind::DrafterWeights.category()
                        && a.view.is_none()
                        && a.lifetime == Lifetime::RESIDENT),
                "native MTP rank {gpu} was not admitted"
            );
        }
        devices
            .iter()
            .zip(ranks)
            .map(|(&device, rank)| {
                device.run(|| {
                    let fills = sources(&launch.catalog, &launch.view, rank)?;
                    let arena = DeviceWeightArena::new(
                        device,
                        rank.arena.clone(),
                        ArenaTag::drafter_weights("glm54/mtp"),
                    )?;
                    let mut sink = DeviceWeightArenaSink::new(device, &arena)?;
                    stage_window(
                        &launch.view,
                        &inputs.cfg,
                        &fills,
                        0,
                        &mut sink,
                        Vec::with_capacity(WINDOW),
                    )?;
                    stage_dense_projections(launch.view.snapshot(), &rank.dense, &mut sink)?;
                    let stats =
                        stage_routed_layer(launch.view.snapshot(), &rank.experts, &mut sink)?;
                    let mut exact = sink.into_allocations()?;
                    let encoded = take_dense_weights(&rank.dense, &mut exact)?;
                    let mut buffers = BTreeMap::new();
                    for (name, _) in &rank.experts.arena_regions {
                        buffers.insert(
                            name.clone(),
                            exact
                                .remove(name)
                                .with_context(|| format!("missing MTP expert view {name}"))?,
                        );
                    }
                    let experts = StagedRoutedLayer {
                        layer_prefix: rank.experts.layer_prefix.clone(),
                        buffers,
                        stats,
                    };
                    let core = Weights {
                        cfg: inputs.cfg.clone(),
                        exact,
                        encoded,
                        plain8_rot64: BTreeMap::new(),
                        embedding: None,
                    };
                    let owner = core.owner()?;
                    ensure!(
                        owner.id == rank.arena.id()
                            && owner.bytes == rank.arena.bytes() as u64
                            && owner.card == Some(device.id),
                        "native MTP backing differs from admission"
                    );
                    Ok(Self { core, experts })
                })
            })
            .collect()
    }

    /// One receipt covers the core and every routed view.
    pub fn owner(&self) -> Result<Owner> {
        self.core.owner()
    }
}
