//! The routed experts on the cards, and the admission of the Sparks that hold the rest. [`RoutedBank`] decides which
//! programs run; everything here is checked against it before a byte is allocated. Experts are held once per physical layer, whichever cycle calls them.
use anyhow::{ensure, Context, Result};
use cuteafd_loader_glm54::families::glm54::{routed::{calls, RoutedBank, GEOMETRY, PROGRAMS}, LayerPlan};
use cuteafd_loader_placement::{
    formats::fitq2::RoutedLayerStaging, placement::SparkWorkingSet, plan::checkpoint::CheckpointView, V41Exl3Layer,
};
use cuteafd_transport::worker_selection::ModelAdmission;

use crate::shared::{
    experts::rtx::{
        exl3::{fitq2::RtxRoutedPreflight, Exl3Tp2, Exl3Tp2Weights},
        RtxShard,
    },
    memory::device::Device,
    placement::{Fitq2RemoteSparkRankInput, Fitq2SparkRankInput, SparkAdmission},
    prefill_pipeline::FfnRoute,
};

/// The checked experts of one card.
pub use crate::shared::experts::rtx::exl3::fitq2::CardExperts;

/// Check physical `layers` on every card, whose experts may take `budgets` bytes.
pub fn check_cards(view: &CheckpointView, bank: &RoutedBank, layers: &[usize], devices: &[i32], budgets: &[usize])
    -> Result<Vec<CardExperts>> {
    ensure!(devices.len() == bank.cards && budgets.len() == bank.cards,
        "{} cards and {} budgets for expert programs of {} cards", devices.len(), budgets.len(), bank.cards);
    if layers.is_empty() { return Ok(Vec::new()); }
    let planned = bank.card_workspace()?;
    devices.iter().zip(budgets).enumerate().map(|(rank, (&device, &budget))| {
        let layers = bank.card_layers(view, rank, layers)?;
        let check = RtxRoutedPreflight::check(view, GEOMETRY, [rank, bank.cards], device, bank.card_dir(), bank.rows,
            PROGRAMS, bank.tile_order, &layers, budget)?;
        let card = CardExperts { layers, check };
        card.check_workspace(rank, planned)?;
        Ok(card)
    }).collect()
}

/// Mount the checked experts, one lane per card; no lanes when the Sparks hold every layer.
pub fn mount_cards<'a>(devices: &[Device<'a>], view: &CheckpointView, bank: &RoutedBank, cards: Vec<CardExperts>)
    -> Result<Vec<Option<Exl3Tp2<'a>>>> {
    ensure!(devices.len() == bank.cards, "{} cards for expert programs of {}", devices.len(), bank.cards);
    if cards.is_empty() { return Ok(devices.iter().map(|_| None).collect()); }
    ensure!(cards.len() == bank.cards, "{} checked cards of {}", cards.len(), bank.cards);
    devices.iter().zip(cards).enumerate().map(|(rank, (&device, card))| {
        card.verify_mount(rank, bank.rows, PROGRAMS)?;
        let CardExperts { layers, check } = card;
        let plans = layers.into_iter().map(|(layer, plan)| (V41Exl3Layer::Backbone(layer), plan)).collect();
        let shard = if bank.cards == 1 { RtxShard::Whole } else { RtxShard::Tp2 { rank: rank as u8 } };
        let weights = Exl3Tp2Weights::load_fitq2(device, GEOMETRY, view, check.package()?, shard, plans, check.workspace,
            check.required_budget_bytes)?;
        Ok(Some(weights.execution()?))
    }).collect()
}

/// Check preplanned `#1567` unified whole-pinned + partial-cached layers on single GPU 0 against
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
        "GLM-5.4 partial expert cache requires 1 coordinator GPU and nonempty RTX layers"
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
        PROGRAMS,
        bank.tile_order,
        &layers,
        budget,
    )?;
    let card = CardExperts { layers, check };
    card.check_workspace(0, planned)?;
    Ok(card)
}

/// Mount the checked `#1567` unified whole-pinned + partial-cached layers on single GPU 0.
pub fn mount_card_partial<'a>(
    device: Device<'a>,
    view: &CheckpointView,
    bank: &RoutedBank,
    card: CardExperts,
    workspace_rows: usize,
) -> Result<Exl3Tp2<'a>> {
    ensure!(bank.cards == 1, "GLM-5.4 partial expert cache requires 1 coordinator GPU");
    card.verify_mount(0, workspace_rows, PROGRAMS)?;
    let CardExperts { layers, check } = card;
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

/// The admission of the Sparks that hold physical `working.spark_layers`, each inside its budget. Every Spark derives
/// the same package, sizes and layers from its own copy of the checkpoint.
pub fn admit_sparks(view: &CheckpointView, bank: &RoutedBank, working: &SparkWorkingSet, model: ModelAdmission,
    budgets: &[usize]) -> Result<SparkAdmission> {
    let world = bank.sparks;
    ensure!(world > 0 && working.spark_ranks == world && budgets.len() == world,
        "{} Sparks and {} budgets for expert programs of {world}", working.spark_ranks, budgets.len());
    ensure!(model.executions.capacity() as usize == bank.rows,
        "the Sparks run batches of {} rows, and the programs were checked for {}", model.executions.capacity(), bank.rows);
    let plans = (0..world).map(|rank| {
        Ok(bank.spark_layers(view, rank, &working.spark_layers)?.into_iter().map(|(_, plan)| plan).collect())
    }).collect::<Result<Vec<Vec<RoutedLayerStaging>>>>()?;
    let packages: Vec<_> = (0..world).map(|rank| bank.spark_dir(rank)).collect();
    if bank.sparks_installed {
        let ranks: Vec<_> = (0..world).map(|rank| Fitq2SparkRankInput {
            plans: &plans[rank], package: &packages[rank], device_budget: budgets[rank],
        }).collect();
        return SparkAdmission::plan_fitq2(view, GEOMETRY, working, world, model, PROGRAMS, &ranks)
            .context("GLM-5.4 experts on Sparks");
    }
    let ranks = (0..world).map(|rank| Ok(Fitq2RemoteSparkRankInput {
        plans: &plans[rank],
        workspace_bound: bank.spark_workspace(rank, &model.executions)?,
        device_budget: budgets[rank],
    })).collect::<Result<Vec<_>>>()?;
    SparkAdmission::plan_fitq2_remote_workers(view, GEOMETRY, working, world, model, PROGRAMS, &ranks)
        .context("GLM-5.4 experts on Sparks")
}

/// Where each logical layer runs its FFN: on the cards if it is dense or if its physical layer is one of `cards`.
pub fn routes(plan: &LayerPlan, moe: impl Fn(usize) -> bool, cards: &[usize]) -> Vec<FfnRoute> {
    plan.layers.iter().map(|layer| if moe(layer.physical) && !cards.contains(&layer.physical) { FfnRoute::Spark }
        else { FfnRoute::Local }).collect()
}

/// How often a step calls each of the `layers` that two cards share, for `Pair::set_calls` and for the bytes of
/// `CUTEAFD_ROUTE_CHECK`, which keeps the routes of every call.
pub fn calls_per_layer(plan: &LayerPlan) -> impl Fn(usize) -> usize + '_ {
    move |layer| calls(plan, layer)
}

#[cfg(test)]
mod card_tests;
#[cfg(test)]
mod tests;
