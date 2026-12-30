//! The routed experts on the cards, and the admission of the Sparks that hold the rest. [`RoutedBank`] decides which
//! programs run; everything here is checked against it before a byte is allocated. Layers 4 to 63 and 64 to 71 differ
//! in their activation and so in their package: a card loads its layers of both into one arena and runs each layer on
//! the programs of its own package.
use anyhow::{bail, ensure, Context, Result};
use cuteafd_core::ExpertPackage;
use cuteafd_loader_ling33::families::ling33::{launch::Bank, routed::{classes_for_layers, RoutedBank, GEOMETRY, GEOMETRY_CLAMP10}, routed_fp8::Fp8Bank, Ling33Config};
use cuteafd_loader_placement::{
    formats::fitq2::RoutedLayerStaging, placement::SparkWorkingSet, plan::checkpoint::CheckpointView, V41Exl3Layer,
};
use cuteafd_transport::worker_selection::ModelAdmission;

use crate::shared::{
    experts::rtx::{
        exl3::{fitq2::RtxRoutedPreflight, Exl3Tp2, Exl3Tp2Weights},
        RtxExpertLayer, RtxShard,
    },
    memory::{device::Device, weight_arena::ReadyArena},
    placement::{Fitq2RemoteSparkRankInput, Fitq2SparkPackagesRankInput, SparkAdmission},
    prefill_pipeline::FfnRoute,
};

use super::weights_push::Routed;

pub mod fp8;

/// The checked experts of the cards, in the form the checkpoint has them.
#[derive(Debug, Clone)]
pub enum Checked {
    Fitq(Vec<CardExperts>),
    Fp8(Option<fp8::Cards>),
}

/// The loaded experts by card, or none on any.
pub enum OnCards<'a> {
    /// They read the FP8 rows that go to the Sparks as well.
    Fitq(Vec<Exl3Tp2<'a>>),
    /// They read the step's BF16 rows.
    Fp8(Vec<Box<dyn RtxExpertLayer + 'a>>),
}

/// [`check_cards`] and [`fp8::check`], whichever `bank` needs.
pub fn check(view: &CheckpointView, cfg: &Ling33Config, bank: &Bank, layers: &[usize], devices: &[i32], budgets: &[usize]) -> Result<Checked> {
    Ok(match bank {
        Bank::Fitq(bank) => Checked::Fitq(check_cards(view, cfg, bank, layers, devices, budgets)?),
        Bank::Fp8(bank) => Checked::Fp8(fp8::check(cfg, bank, layers, devices, budgets)?),
    })
}

/// Load what was checked through the mount.
pub fn mount<'a>(devices: &[Device<'a>], view: &CheckpointView, bank: &Bank, checked: Checked) -> Result<OnCards<'a>> {
    Ok(match (bank, checked) {
        (Bank::Fitq(bank), Checked::Fitq(cards)) => OnCards::Fitq(mount_cards(devices, view, bank, cards)?.into_iter().flatten().collect()),
        (Bank::Fp8(bank), Checked::Fp8(cards)) => OnCards::Fp8(fp8::mount(devices, bank, cards)?),
        _ => bail!("Ling-3.3's experts were checked for another checkpoint"),
    })
}

/// As [`mount`] for weights that were pushed: `routed[rank]` arrived on card `rank`.
pub fn adopt<'a>(devices: &[Device<'a>], view: &CheckpointView, bank: &Bank, checked: Checked, routed: Vec<Routed<'a>>) -> Result<OnCards<'a>> {
    let (mut arenas, mut layers) = (Vec::new(), Vec::new());
    for card in routed {
        match card {
            // One set of experts a card, or none on any.
            Routed::Fitq(sets) => arenas.extend(sets),
            Routed::Fp8(experts) => layers.push(experts),
        }
    }
    Ok(match (bank, checked) {
        (Bank::Fitq(bank), Checked::Fitq(cards)) if layers.is_empty() =>
            OnCards::Fitq(adopt_cards(devices, view, bank, cards, arenas)?.into_iter().flatten().collect()),
        (Bank::Fp8(bank), Checked::Fp8(cards)) if arenas.is_empty() => OnCards::Fp8(fp8::adopt(devices, bank, cards, layers)?),
        _ => bail!("Ling-3.3's experts were checked for another checkpoint than arrived"),
    })
}

/// The checked experts of one card.
pub use crate::shared::experts::rtx::exl3::fitq2::CardExperts;

/// Check the staged `layers` of card `rank` against the programs, inside `budget`.
fn check_card(view: &CheckpointView, bank: &RoutedBank, packages: &[ExpertPackage], rank: usize, device: i32,
    layers: Vec<(usize, RoutedLayerStaging)>, budget: usize) -> Result<CardExperts> {
    let check = RtxRoutedPreflight::check_packages(view, packages, [rank, bank.cards], device, bank.rows, bank.programs,
        bank.tile_order, &layers, budget)?;
    Ok(CardExperts { layers, check })
}

/// Refuses a card that binds another workspace than the plan counted for the packages with a layer on it.
fn check_planned(cfg: &Ling33Config, bank: &RoutedBank, rank: usize, card: &CardExperts) -> Result<()> {
    let planned = bank.card_workspace_for(&classes_for_layers(cfg, &card.check.layer_ids))?;
    card.check_workspace(rank, planned)
}

/// Check `layers` on every card against the programs, each inside its budget. What the plan counted is not compared.
fn preflight(view: &CheckpointView, cfg: &Ling33Config, bank: &RoutedBank, layers: &[usize], devices: &[i32], budgets: &[usize])
    -> Result<Vec<CardExperts>> {
    ensure!(devices.len() == bank.cards && budgets.len() == bank.cards,
        "{} cards and {} budgets for expert programs of {} cards", devices.len(), budgets.len(), bank.cards);
    if layers.is_empty() { return Ok(Vec::new()); }
    let packages = bank.card_packages(cfg);
    devices.iter().zip(budgets).enumerate().map(|(rank, (&device, &budget))|
        check_card(view, bank, &packages, rank, device, bank.card_layers(view, rank, layers)?, budget)).collect()
}

/// Check `layers` on every card, whose experts may take `budgets` bytes, and that they bind the workspace the plan counted.
pub fn check_cards(view: &CheckpointView, cfg: &Ling33Config, bank: &RoutedBank, layers: &[usize], devices: &[i32], budgets: &[usize])
    -> Result<Vec<CardExperts>> {
    let cards = preflight(view, cfg, bank, layers, devices, budgets)?;
    for (rank, card) in cards.iter().enumerate() { check_planned(cfg, bank, rank, card)?; }
    Ok(cards)
}

/// Mount the checked experts, one lane per card with the layers of both activations; no lanes when the Sparks hold
/// every layer.
pub fn mount_cards<'a>(devices: &[Device<'a>], view: &CheckpointView, bank: &RoutedBank, cards: Vec<CardExperts>)
    -> Result<Vec<Option<Exl3Tp2<'a>>>> {
    ensure!(devices.len() == bank.cards, "{} cards for expert programs of {}", devices.len(), bank.cards);
    if cards.is_empty() { return Ok(devices.iter().map(|_| None).collect()); }
    ensure!(cards.len() == bank.cards, "{} checked cards of {}", cards.len(), bank.cards);
    devices.iter().zip(cards).enumerate().map(|(rank, (&device, card))| {
        card.verify_mount(rank, bank.rows, bank.programs)?;
        let CardExperts { layers, check } = card;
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
    devices.iter().zip(cards).zip(arenas).enumerate().map(|(rank, ((&device, card), arena))| {
        card.verify_mount(rank, bank.rows, bank.programs)?;
        let CardExperts { layers, check } = card;
        ensure!(arena.device().id == device.id && std::ptr::eq(arena.device().library, device.library),
            "the pushed expert arena of card {rank} belongs to another device");
        Ok(Some(Exl3Tp2Weights::adopt_fitq2(device, GEOMETRY, view, &check, &layers, arena)?.execution()?))
    }).collect()
}

/// Check preplanned `#1570` unified whole-pinned + partial-cached layers on single GPU 0 against
/// the admitted `workspace_rows`, bound activation-class packages, and `budget`.
pub fn check_card_partial(
    view: &CheckpointView,
    cfg: &Ling33Config,
    bank: &RoutedBank,
    cache: &cuteafd_loader_placement::placement::expert_cache::Fitq2PartialCacheAdmission,
    device: i32,
    budget: usize,
) -> Result<CardExperts> {
    ensure!(
        bank.cards == 1 && !cache.rtx_layers.is_empty(),
        "Ling-3.3 partial expert cache requires 1 coordinator GPU and nonempty RTX layers"
    );
    let planned = [
        usize::try_from(cache.card_workspace[0])?,
        usize::try_from(cache.card_workspace[1])?,
    ];
    let layers = cache.rtx_layers.clone();
    let packages = bank.cache_packages(cfg, &layers);
    let check = RtxRoutedPreflight::check_packages(
        view,
        &packages,
        [0, 1],
        device,
        cache.workspace_rows,
        bank.programs,
        bank.tile_order,
        &layers,
        budget,
    )?;
    let card = CardExperts { layers, check };
    card.check_workspace(0, planned)?;
    Ok(card)
}

/// Mount the checked `#1570` unified whole-pinned + partial-cached layers on single GPU 0.
pub fn mount_card_partial<'a>(
    device: Device<'a>,
    view: &CheckpointView,
    bank: &RoutedBank,
    card: CardExperts,
    workspace_rows: usize,
) -> Result<Exl3Tp2<'a>> {
    ensure!(bank.cards == 1, "Ling-3.3 partial expert cache requires 1 coordinator GPU");
    card.verify_mount(0, workspace_rows, bank.programs)?;
    let CardExperts { layers, check } = card;
    let plans = layers
        .into_iter()
        .map(|(layer, plan)| (V41Exl3Layer::Backbone(layer), plan))
        .collect();
    let weights = Exl3Tp2Weights::load_fitq2_packages(
        device,
        view,
        &check.packages,
        RtxShard::Whole,
        plans,
        check.workspace,
        check.required_budget_bytes,
    )?;
    weights.execution()
}

/// Adopt a pushed `#1570` unified whole-pinned + partial-cached arena on single GPU 0.
pub fn adopt_card_partial<'a>(
    device: Device<'a>,
    view: &CheckpointView,
    bank: &RoutedBank,
    card: CardExperts,
    arena: ReadyArena<'a>,
    workspace_rows: usize,
) -> Result<Exl3Tp2<'a>> {
    ensure!(bank.cards == 1, "Ling-3.3 partial expert cache requires 1 coordinator GPU");
    card.verify_mount(0, workspace_rows, bank.programs)?;
    let CardExperts { layers, check } = card;
    ensure!(
        arena.device().id == device.id && std::ptr::eq(arena.device().library, device.library),
        "the pushed partial expert arena of card 0 belongs to another device"
    );
    let geometry = check
        .packages
        .first()
        .map(|package| package.geometry)
        .filter(|&geometry| geometry == GEOMETRY || geometry == GEOMETRY_CLAMP10)
        .context("Ling-3.3 partial expert cache preflight has no Ling-3.3 geometry package")?;
    Exl3Tp2Weights::adopt_fitq2(device, geometry, view, &check, &layers, arena)?.execution()
}

/// The admission of the Sparks that hold `working.spark_layers`, each inside its budget. Every Spark derives the same
/// packages, sizes and layers from its own copy of the checkpoint, and binds the packages with a layer among those it
/// holds: both while the cards hold fewer than 60 layers, the clamped one alone from then on.
pub fn admit_sparks(view: &CheckpointView, cfg: &Ling33Config, bank: &RoutedBank, working: &SparkWorkingSet, model: ModelAdmission,
    budgets: &[usize]) -> Result<SparkAdmission> {
    let world = bank.sparks;
    ensure!(world > 0 && working.spark_ranks == world && budgets.len() == world,
        "{} Sparks and {} budgets for expert programs of {world}", working.spark_ranks, budgets.len());
    ensure!(model.executions.capacity() as usize == bank.rows,
        "the Sparks run batches of {} rows, and the programs were checked for {}", model.executions.capacity(), bank.rows);
    let held = classes_for_layers(cfg, &working.spark_layers);
    ensure!(!held.is_empty(), "the Sparks hold none of Ling-3.3's expert layers");
    let plans = (0..world).map(|rank| {
        Ok(bank.spark_layers(view, rank, &working.spark_layers)?.into_iter().map(|(_, plan)| plan).collect())
    }).collect::<Result<Vec<Vec<RoutedLayerStaging>>>>()?;
    // Always the deployment's full list: the admission picks the packages of the layers held.
    let packages: Vec<_> = (0..world).map(|rank| bank.spark_packages(cfg, rank)).collect();
    if bank.sparks_installed {
        let ranks: Vec<_> = (0..world).map(|rank| Fitq2SparkPackagesRankInput {
            plans: &plans[rank], packages: &packages[rank], device_budget: budgets[rank],
        }).collect();
        return SparkAdmission::plan_fitq2_packages(view, &packages[0], working, world, model, bank.programs, &ranks)
            .context("Ling-3.3 experts on Sparks");
    }
    let ranks = (0..world).map(|rank| Ok(Fitq2RemoteSparkRankInput {
        plans: &plans[rank],
        workspace_bound: bank.spark_workspace_for(rank, &model.executions, &held)?,
        device_budget: budgets[rank],
    })).collect::<Result<Vec<_>>>()?;
    SparkAdmission::plan_fitq2_remote_workers_packages(view, &packages[0], working, world, model, bank.programs, &ranks)
        .context("Ling-3.3 experts on Sparks")
}

/// Where each layer runs its FFN: on the cards if it is dense or if it is one of `cards`.
pub fn routes(cfg: &Ling33Config, cards: &[usize]) -> Vec<FfnRoute> {
    (0..cfg.layers).map(|layer| if cfg.is_moe(layer) && !cards.contains(&layer) { FfnRoute::Spark } else { FfnRoute::Local }).collect()
}

#[cfg(test)]
pub(super) mod tests;
#[cfg(test)]
mod plan_dev_tests;
#[cfg(test)]
mod first_start_dev_tests;
