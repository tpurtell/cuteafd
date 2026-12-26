//! The routed experts on the cards, and the admission of the Sparks that hold the rest. [`RoutedBank`] decides which
//! programs run; everything here is checked against it before a byte is allocated. Layers 4 to 63 and 64 to 71 differ
//! in their activation and so in their package: a card loads its layers of both into one arena and runs each layer on
//! the programs of its own package.
use anyhow::{bail, ensure, Context, Result};
use cuteafd_core::ExpertPackage;
use cuteafd_loader_ling33::families::ling33::{routed::{ActivationClass, RoutedBank, GEOMETRY}, Ling33Config};
use cuteafd_loader_placement::{
    formats::fitq2::RoutedLayerStaging, placement::SparkWorkingSet, plan::checkpoint::CheckpointView, V41Exl3Layer,
};
use cuteafd_transport::worker_selection::ModelAdmission;

use crate::shared::{
    experts::rtx::{
        exl3::{fitq2::RtxRoutedPreflight, Exl3Tp2, Exl3Tp2Weights},
        RtxShard,
    },
    memory::{device::Device, weight_arena::ReadyArena},
    placement::{Fitq2RemoteSparkRankInput, Fitq2SparkRankInput, SparkAdmission},
    prefill_pipeline::FfnRoute,
};

/// The checked experts of one card.
#[derive(Debug, Clone)]
pub struct CardExperts {
    pub layers: Vec<(usize, RoutedLayerStaging)>,
    pub check: RtxRoutedPreflight,
}

fn class_layers(cfg: &Ling33Config, class: ActivationClass) -> Vec<usize> {
    cfg.routed_layers().into_iter().filter(|&layer| ActivationClass::for_layer(cfg, layer) == Some(class)).collect()
}

/// The card programs of both activations, each with all layers of the model that run them, wherever those are.
pub fn card_packages(cfg: &Ling33Config, bank: &RoutedBank) -> Vec<ExpertPackage> {
    ActivationClass::ALL.into_iter().map(|class| ExpertPackage { geometry: class.geometry(), package: bank.card_dir(class),
        layers: class_layers(cfg, class) }).collect()
}

/// Check `layers` on every card against the programs, each inside its budget. What the plan counted is not compared.
fn preflight(view: &CheckpointView, cfg: &Ling33Config, bank: &RoutedBank, layers: &[usize], devices: &[i32], budgets: &[usize])
    -> Result<Vec<CardExperts>> {
    ensure!(devices.len() == bank.cards && budgets.len() == bank.cards,
        "{} cards and {} budgets for expert programs of {} cards", devices.len(), budgets.len(), bank.cards);
    if layers.is_empty() { return Ok(Vec::new()); }
    let packages = card_packages(cfg, bank);
    devices.iter().zip(budgets).enumerate().map(|(rank, (&device, &budget))| {
        let layers = bank.card_layers(view, rank, layers)?;
        let check = RtxRoutedPreflight::check_packages(view, &packages, [rank, bank.cards], device, bank.rows, bank.programs,
            bank.tile_order, &layers, budget)?;
        Ok(CardExperts { layers, check })
    }).collect()
}

/// Check `layers` on every card, whose experts may take `budgets` bytes, and that they bind the workspace the plan counted.
pub fn check_cards(view: &CheckpointView, cfg: &Ling33Config, bank: &RoutedBank, layers: &[usize], devices: &[i32], budgets: &[usize])
    -> Result<Vec<CardExperts>> {
    let cards = preflight(view, cfg, bank, layers, devices, budgets)?;
    if cards.is_empty() { return Ok(cards); }
    let planned = bank.card_workspace()?;
    for (rank, card) in cards.iter().enumerate() {
        ensure!(card.check.workspace.requests == planned,
            "card {rank} binds a workspace of {:?} bytes, and the plan counted {planned:?}", card.check.workspace.requests);
    }
    Ok(cards)
}

/// Mount the checked experts, one lane per card with the layers of both activations; no lanes when the Sparks hold
/// every layer.
pub fn mount_cards<'a>(devices: &[Device<'a>], view: &CheckpointView, bank: &RoutedBank, cards: Vec<CardExperts>)
    -> Result<Vec<Option<Exl3Tp2<'a>>>> {
    ensure!(devices.len() == bank.cards, "{} cards for expert programs of {}", devices.len(), bank.cards);
    if cards.is_empty() { return Ok(devices.iter().map(|_| None).collect()); }
    ensure!(cards.len() == bank.cards, "{} checked cards of {}", cards.len(), bank.cards);
    devices.iter().zip(cards).enumerate().map(|(rank, (&device, CardExperts { layers, check }))| {
        let ids: Vec<usize> = layers.iter().map(|(layer, _)| *layer).collect();
        check.verify_mount(rank, bank.rows, bank.programs, &ids)?;
        let plans = layers.into_iter().map(|(layer, plan)| (V41Exl3Layer::Backbone(layer), plan)).collect();
        let shard = if bank.cards == 1 { RtxShard::Whole } else { RtxShard::Tp2 { rank: rank as u8 } };
        let weights = Exl3Tp2Weights::load_fitq2_packages(device, view, &check.packages, shard, plans, check.workspace,
            check.required_budget_bytes)?;
        Ok(Some(weights.execution()?))
    }).collect()
}

/// As [`mount_cards`] for weights that were pushed: `arenas[rank]` is the committed expert arena of card `rank`, which
/// goes through the same checks as a mounted one.
pub fn adopt_cards<'a>(devices: &[Device<'a>], view: &CheckpointView, bank: &RoutedBank, cards: Vec<CardExperts>,
    arenas: Vec<ReadyArena<'a>>) -> Result<Vec<Option<Exl3Tp2<'a>>>> {
    ensure!(devices.len() == bank.cards, "{} cards for expert programs of {}", devices.len(), bank.cards);
    ensure!(cards.len() == arenas.len(), "{} pushed expert arenas for {} cards with experts", arenas.len(), cards.len());
    if cards.is_empty() { return Ok(devices.iter().map(|_| None).collect()); }
    ensure!(cards.len() == bank.cards, "{} checked cards of {}", cards.len(), bank.cards);
    devices.iter().zip(cards).zip(arenas).enumerate().map(|(rank, ((&device, CardExperts { layers, check }), arena))| {
        let ids: Vec<usize> = layers.iter().map(|(layer, _)| *layer).collect();
        check.verify_mount(rank, bank.rows, bank.programs, &ids)?;
        ensure!(arena.device().id == device.id && std::ptr::eq(arena.device().library, device.library),
            "the pushed expert arena of card {rank} belongs to another device");
        Ok(Some(Exl3Tp2Weights::adopt_fitq2(device, GEOMETRY, view, &check, &layers, arena)?.execution()?))
    }).collect()
}

/// The admission of the Sparks that hold `working.spark_layers`, each inside its budget. Every Spark derives the same
/// package, sizes and layers from its own copy of the checkpoint.
///
/// The Sparks' admission takes one package, so it is refused by name while they hold layers of both activations
/// (#1398: the worker gets the entries the cards have). It runs when the cards hold every layer up to 63.
pub fn admit_sparks(view: &CheckpointView, cfg: &Ling33Config, bank: &RoutedBank, working: &SparkWorkingSet, model: ModelAdmission,
    budgets: &[usize]) -> Result<SparkAdmission> {
    let world = bank.sparks;
    ensure!(world > 0 && working.spark_ranks == world && budgets.len() == world,
        "{} Sparks and {} budgets for expert programs of {world}", working.spark_ranks, budgets.len());
    ensure!(model.executions.capacity() as usize == bank.rows,
        "the Sparks run batches of {} rows, and the programs were checked for {}", model.executions.capacity(), bank.rows);
    let held: Vec<ActivationClass> = ActivationClass::ALL.into_iter()
        .filter(|&class| class_layers(cfg, class).iter().any(|layer| working.spark_layers.contains(layer))).collect();
    let class = match held[..] {
        [class] => class,
        [] => bail!("the Sparks hold none of Ling-3.3's expert layers"),
        _ => bail!("the Sparks hold Ling-3.3 expert layers of both activations ({:?}), and their admission takes one package \
            (#1398)", working.spark_layers),
    };
    let plans = (0..world).map(|rank| {
        Ok(bank.spark_layers(view, rank, &working.spark_layers)?.into_iter().map(|(_, plan)| plan).collect())
    }).collect::<Result<Vec<Vec<RoutedLayerStaging>>>>()?;
    let packages: Vec<_> = (0..world).map(|rank| bank.spark_dir(class, rank)).collect();
    if bank.sparks_installed {
        let ranks: Vec<_> = (0..world).map(|rank| Fitq2SparkRankInput {
            plans: &plans[rank], package: &packages[rank], device_budget: budgets[rank],
        }).collect();
        return SparkAdmission::plan_fitq2(view, class.geometry(), working, world, model, bank.programs, &ranks)
            .context("Ling-3.3 experts on Sparks");
    }
    let ranks = (0..world).map(|rank| Ok(Fitq2RemoteSparkRankInput {
        plans: &plans[rank],
        workspace_bound: bank.spark_workspace(rank, &model.executions)?,
        device_budget: budgets[rank],
    })).collect::<Result<Vec<_>>>()?;
    SparkAdmission::plan_fitq2_remote_workers(view, class.geometry(), working, world, model, bank.programs, &ranks)
        .context("Ling-3.3 experts on Sparks")
}

/// Where each layer runs its FFN: on the cards if it is dense or if it is one of `cards`.
pub fn routes(cfg: &Ling33Config, cards: &[usize]) -> Vec<FfnRoute> {
    (0..cfg.layers).map(|layer| if cfg.is_moe(layer) && !cards.contains(&layer) { FfnRoute::Spark } else { FfnRoute::Local }).collect()
}

#[cfg(test)]
mod tests;
