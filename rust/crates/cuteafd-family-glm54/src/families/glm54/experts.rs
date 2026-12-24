//! The routed experts on the cards. [`RoutedBank`] decides which programs run; everything here is checked against it
//! before a byte is allocated. Experts are held once per physical layer, whichever cycle calls them.
use anyhow::{ensure, Result};
use cuteafd_loader_glm54::families::glm54::{routed::{calls, RoutedBank, GEOMETRY, PROGRAMS}, LayerPlan};
use cuteafd_loader_placement::{formats::fitq2::RoutedLayerStaging, plan::checkpoint::CheckpointView, V41Exl3Layer};

use crate::shared::{
    experts::rtx::{
        exl3::{fitq2::RtxRoutedPreflight, Exl3Tp2, Exl3Tp2Weights},
        RtxShard,
    },
    memory::device::Device,
    prefill_pipeline::FfnRoute,
};

/// The checked experts of one card.
#[derive(Debug, Clone)]
pub struct CardExperts {
    pub layers: Vec<(usize, RoutedLayerStaging)>,
    pub check: RtxRoutedPreflight,
}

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
        check.verify_mount(rank, bank.rows, PROGRAMS, &ids)?;
        let plans = layers.into_iter().map(|(layer, plan)| (V41Exl3Layer::Backbone(layer), plan)).collect();
        let shard = if bank.cards == 1 { RtxShard::Whole } else { RtxShard::Tp2 { rank: rank as u8 } };
        let weights = Exl3Tp2Weights::load_fitq2(device, GEOMETRY, view, &check.package, shard, plans, check.workspace,
            check.required_budget_bytes)?;
        Ok(Some(weights.execution()?))
    }).collect()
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
mod tests;
