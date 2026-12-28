//! The experts of a FITQ 2.0 package: onto the cards, and the admission of the Sparks that hold the rest.
//!
//! [`RoutedBank`] decides which programs run. Everything here is checked against it before a byte is allocated, and
//! the mounted experts are the same [`Exl3Tp2`] lanes the engine takes for every other Hy4-flash checkpoint.
use anyhow::{bail, ensure, Context, Result};
use cuteafd_loader_hy4::families::hy4_flash::fitq2::{
    routed::{RoutedBank, GEOMETRY},
    Catalog,
};
use cuteafd_loader_placement::{
    formats::fitq2::{Fitq2RoutedPrograms, RoutedLayerStaging}, placement::SparkWorkingSet, plan::checkpoint::{CheckpointView, CoreView},
    push_load::fitq2_spark_load, V41Exl3Layer,
};
use cuteafd_transport::worker_selection::ModelAdmission;

use crate::shared::{
    experts::rtx::{
        exl3::{fitq2::RtxRoutedPreflight, Exl3Tp2, Exl3Tp2Weights},
        push::PushPolicy, RtxShard,
    },
    memory::device::Device,
    placement::{Fitq2RemoteSparkRankInput, Fitq2SparkRankInput, SparkAdmission},
};

/// The checked experts of one card.
#[derive(Debug, Clone)]
pub struct CardExperts {
    pub layers: Vec<(usize, RoutedLayerStaging)>,
    pub check: RtxRoutedPreflight,
}

/// Check `layers` on every card, whose experts may take `budgets` bytes.
pub fn check_cards(view: &CheckpointView, catalog: &Catalog, bank: &RoutedBank, layers: &[usize], devices: &[i32],
    budgets: &[usize]) -> Result<Vec<CardExperts>> {
    ensure!(devices.len() == bank.cards && budgets.len() == bank.cards,
        "{} cards and {} budgets for expert programs of {} cards", devices.len(), budgets.len(), bank.cards);
    if layers.is_empty() { return Ok(Vec::new()); }
    let planned = bank.card_workspace()?;
    devices.iter().zip(budgets).enumerate().map(|(rank, (&device, &budget))| {
        let layers = bank.card_layers(view, catalog, rank, layers)?;
        let check = RtxRoutedPreflight::check(view, GEOMETRY, [rank, bank.cards], device, bank.card_dir(), bank.rows,
            bank.programs, bank.tile_order, &layers, budget)?;
        ensure!(check.workspace.requests == planned,
            "card {rank} binds a workspace of {:?} bytes, and the plan counted {planned:?}", check.workspace.requests);
        Ok(CardExperts { layers, check })
    }).collect()
}

/// Mount the checked experts, one lane per card; no lanes when the Sparks hold every layer.
pub fn mount_cards<'a>(devices: &[Device<'a>], view: &CheckpointView, bank: &RoutedBank, cards: Vec<CardExperts>)
    -> Result<Vec<Option<Exl3Tp2<'a>>>> {
    ensure!(devices.len() == bank.cards, "{} cards for expert programs of {}", devices.len(), bank.cards);
    if cards.is_empty() { return Ok(devices.iter().map(|_| None).collect()); }
    ensure!(cards.len() == bank.cards, "{} checked cards of {}", cards.len(), bank.cards);
    devices.iter().zip(cards).enumerate().map(|(rank, (&device, CardExperts { layers, check }))| {
        let ids: Vec<usize> = layers.iter().map(|(layer, _)| *layer).collect();
        check.verify_mount(rank, bank.rows, bank.programs, &ids)?;
        let plans = layers.into_iter().map(|(layer, plan)| (V41Exl3Layer::Backbone(layer), plan)).collect();
        let weights = Exl3Tp2Weights::load_fitq2(device, GEOMETRY, view, check.package()?, shard(bank.cards, rank), plans,
            check.workspace, check.required_budget_bytes)?;
        Ok(Some(weights.execution()?))
    }).collect()
}

/// Check preplanned `#1572` unified whole-pinned + partial-cached layers on single GPU 0 against
/// the admitted `workspace_rows` and `budget`.
pub fn check_card_partial(
    view: &CheckpointView,
    bank: &RoutedBank,
    cache: &cuteafd_loader_placement::placement::expert_cache::Fitq2PartialCacheAdmission,
    device: i32,
    budget: usize,
) -> Result<CardExperts> {
    ensure!(
        bank.cards == 1 && !cache.rtx_layers.is_empty(),
        "Hy4-flash partial expert cache requires 1 coordinator GPU and nonempty RTX layers"
    );
    let planned = [
        usize::try_from(cache.card_workspace[0])?,
        usize::try_from(cache.card_workspace[1])?,
    ];
    let layers = cache.rtx_layers.clone();
    let check = RtxRoutedPreflight::check(
        view,
        GEOMETRY,
        [0, 1],
        device,
        bank.card_dir(),
        cache.workspace_rows,
        bank.programs,
        bank.tile_order,
        &layers,
        budget,
    )?;
    ensure!(
        check.workspace.requests == planned,
        "card 0 partial cache binds a workspace of {:?} bytes, and the plan counted {planned:?}",
        check.workspace.requests
    );
    Ok(CardExperts { layers, check })
}

/// Mount the checked `#1572` unified whole-pinned + partial-cached layers on single GPU 0.
pub fn mount_card_partial<'a>(
    device: Device<'a>,
    view: &CheckpointView,
    bank: &RoutedBank,
    card: CardExperts,
    workspace_rows: usize,
) -> Result<Exl3Tp2<'a>> {
    ensure!(bank.cards == 1, "Hy4-flash partial expert cache requires 1 coordinator GPU");
    let CardExperts { layers, check } = card;
    let ids: Vec<usize> = layers.iter().map(|(layer, _)| *layer).collect();
    check.verify_mount(0, workspace_rows, bank.programs, &ids)?;
    let plans = layers
        .into_iter()
        .map(|(layer, plan)| (V41Exl3Layer::Backbone(layer), plan))
        .collect();
    let weights = Exl3Tp2Weights::load_fitq2(
        device,
        GEOMETRY,
        view,
        check.package()?,
        RtxShard::Whole,
        plans,
        check.workspace,
        check.required_budget_bytes,
    )?;
    weights.execution()
}

fn shard(cards: usize, rank: usize) -> RtxShard {
    if cards == 1 { RtxShard::Whole } else { RtxShard::Tp2 { rank: rank as u8 } }
}

/// Admit Spark workers. Expert ranks derive the package, sizes and layers from their own copy of
/// the checkpoint. Only the coordinator knows a second source for Engram tables or vision.
/// For expert ranks, `loading` is the planned cost of the SparkNest push or mounted reader.
pub fn admit_sparks(view: &CheckpointView, catalog: &Catalog, bank: &RoutedBank, working: &SparkWorkingSet,
    model: ModelAdmission, budgets: &[usize], loading: &[u64]) -> Result<SparkAdmission> {
    ensure!(model.executions.capacity() as usize == bank.rows,
        "the Sparks run batches of {} rows, and the programs were checked for {}", model.executions.capacity(), bank.rows);
    // Table-only ranks have already been budgeted by the Engram probe. Bind their identities and
    // empty assignments to the table peers, even when the cards-only bank has no Spark programs.
    if working.spark_layers.is_empty() {
        ensure!(working.spark_ranks > 0 && budgets.len() == working.spark_ranks && loading.is_empty(),
            "{} Spark table peers, {} budgets and {} expert loading charges",
            working.spark_ranks, budgets.len(), loading.len());
        return SparkAdmission::plan_view(view, GEOMETRY, None, working, working.spark_ranks, model);
    }
    let world = bank.sparks;
    ensure!(world > 0 && working.spark_ranks == world && budgets.len() == world && loading.len() == world,
        "{} Sparks and {} budgets for expert programs of {world}", working.spark_ranks, budgets.len());
    bank.check_spark_layers(working.spark_layers.len())?;
    let plans = (0..world).map(|rank| {
        let layers = bank.spark_layers(view, catalog, rank, &working.spark_layers)?;
        Ok(layers.into_iter().map(|(_, plan)| plan).collect())
    }).collect::<Result<Vec<Vec<RoutedLayerStaging>>>>()?;
    for (rank, (plans, &planned)) in plans.iter().zip(loading).enumerate() {
        let bytes = fitq2_spark_load(view.snapshot(), &plans.iter().collect::<Vec<_>>())?.bytes();
        ensure!(bytes == planned, "Spark {rank} takes {bytes} bytes to load its experts, and the plan counted {planned}");
    }
    let own = CheckpointView::select(view.snapshot(), CoreView::Original)?;
    let packages: Vec<_> = (0..world).map(|rank| bank.spark_dir(rank)).collect();
    let Fitq2RoutedPrograms::Slots(slots) = bank.routed else { bail!("Hy4-flash has slot programs only") };
    let push = !working.spark_layers.is_empty() && PushPolicy::for_snapshot(view.snapshot())? == PushPolicy::Required;
    let seal = |admission: SparkAdmission| {
        let admission = admission.with_fitq_slot_class(slots.class);
        if push { admission.push_fitq2(bank.tile_order) } else { Ok(admission) }
    };
    if bank.sparks_installed {
        let ranks: Vec<_> = (0..world).map(|rank| Fitq2SparkRankInput {
            plans: &plans[rank], package: &packages[rank], device_budget: budgets[rank],
        }).collect();
        return SparkAdmission::plan_fitq2(&own, GEOMETRY, working, world, model, bank.spark_programs(), &ranks)
            .and_then(seal).context("Hy4-flash FITQ 2.0 experts on Sparks");
    }
    let ranks = (0..world).map(|rank| Ok(Fitq2RemoteSparkRankInput {
        plans: &plans[rank],
        workspace_bound: bank.spark_workspace(rank, &model.executions)?,
        device_budget: budgets[rank],
    })).collect::<Result<Vec<_>>>()?;
    SparkAdmission::plan_fitq2_remote_workers(&own, GEOMETRY, working, world, model, bank.spark_programs(), &ranks)
        .and_then(seal).context("Hy4-flash FITQ 2.0 experts on Sparks")
}

#[cfg(test)]
pub(in crate::families::hy4_flash) mod tests;
