//! The routed experts of the vendor's FP8 checkpoint on the cards, and the admission of the Sparks with the rest. The
//! cards run the shared FP8 expert owners on BF16 rows, which are the step's own; the Sparks get the FP8 rows.
use super::{Fp8Bank, SparkAdmission};
use crate::shared::{
    experts::{fp8::Fp8Layer, rtx::{fp8moe::Fp8MoeTp2, whole::Whole, RtxExpertLayer}, weight_layout},
    memory::device::Device,
};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_core::expert_geometry::SparkWorkspaceBytes;
use cuteafd_loader_ling33::families::ling33::{routed::{classes_for_layers, GEOMETRY}, Ling33Config};
use cuteafd_loader_placement::{placement::SparkWorkingSet, plan::checkpoint::CheckpointView, serving_capacity::fp8_expert_regions};
use cuteafd_transport::worker_selection::ModelAdmission;
use std::path::PathBuf;

/// The checked experts of every card: the same layers on each, whole on one and halves on two.
#[derive(Debug, Clone)]
pub struct Cards {
    /// Rising.
    pub layers: Vec<usize>,
    /// The programs of these layers.
    pub package: PathBuf,
    /// Bytes that each card's experts may take.
    pub budgets: Vec<usize>,
}

/// Check `layers` on every card, from the headers and the programs: whether they fit `budgets` and take the workspace
/// that the plan counted. `None` without layers.
pub fn check(cfg: &Ling33Config, bank: &Fp8Bank, layers: &[usize], devices: &[i32], budgets: &[usize]) -> Result<Option<Cards>> {
    ensure!(devices.len() == bank.cards && budgets.len() == bank.cards,
        "{} cards and {} budgets for expert programs of {} cards", devices.len(), budgets.len(), bank.cards);
    if layers.is_empty() { return Ok(None); }
    let class = match classes_for_layers(cfg, layers)[..] {
        [class] => class,
        _ => bail!("the cards would hold FP8 experts of both activations of Ling-3.3 (layers 4 to 63 and 64 to 71), and run one \
            package of them: give them fewer layers with --rtx-expert-layers"),
    };
    let package = bank.card_package(class)?;
    let planned = bank.card_workspace(&[class])?;
    for (rank, (&device, &budget)) in devices.iter().zip(budgets).enumerate() {
        let (weights, workspace) = if bank.cards == 1 {
            let plan = Whole::plan(device, &bank.tensors, &package, layers, bank.rows)?;
            (plan.arena.bytes(), [plan.scratch_bytes, plan.output_bytes])
        } else {
            let plan = Fp8MoeTp2::plan(&bank.tensors, &package, layers, rank, bank.rows)?;
            // The arena as it is laid out, not a sum of layers: it pads every plane.
            let regions = fp8_expert_regions(&bank.tensors.for_coordinator(), layers, bank.cards, rank, plan.slicing)?;
            (weight_layout::layout(device, "fp8", regions)?.bytes(), [plan.scratch_bytes, plan.output_bytes])
        };
        ensure!(workspace.map(|bytes| bytes as u64) == planned,
            "card {rank} binds a workspace of {workspace:?} bytes, and the plan counted {planned:?}");
        let needed = weights + workspace.iter().sum::<usize>();
        ensure!(needed <= budget, "the FP8 experts of {} layers take {needed} bytes on card {rank}, and the plan has {budget} for them", layers.len());
    }
    Ok(Some(Cards { layers: layers.to_vec(), package, budgets: budgets.to_vec() }))
}

/// Mount the checked experts, one owner per card.
pub fn mount<'a>(devices: &[Device<'a>], bank: &Fp8Bank, cards: Option<Cards>) -> Result<Vec<Box<dyn RtxExpertLayer + 'a>>> {
    let Some(Cards { layers, package, budgets }) = cards else { return Ok(Vec::new()) };
    ensure!(devices.len() == bank.cards, "{} cards for expert programs of {}", devices.len(), bank.cards);
    Ok(match (devices, &budgets[..]) {
        (&[device], &[budget]) => vec![Box::new(Whole::load(device, &bank.tensors, &package, layers, bank.rows, budget)?)],
        // One read of every projection for both halves.
        (&[first, second], &[left, right]) => Fp8MoeTp2::load_pair([first, second], &bank.tensors, &package, layers, bank.rows, [left, right])?
            .into_iter().map(|half| Box::new(half) as Box<dyn RtxExpertLayer + 'a>).collect(),
        _ => bail!("{} budgets for {} cards", budgets.len(), devices.len()),
    })
}

/// As [`mount`] for experts that were pushed: `layers[rank]` arrived on card `rank`.
pub fn adopt<'a>(devices: &[Device<'a>], bank: &Fp8Bank, cards: Option<Cards>, layers: Vec<Vec<Fp8Layer<'a>>>) -> Result<Vec<Box<dyn RtxExpertLayer + 'a>>> {
    ensure!(devices.len() == bank.cards && layers.len() == bank.cards, "FP8 experts for {} cards arrived on {} of {}", bank.cards, layers.len(), devices.len());
    let Some(Cards { layers: ids, package, budgets }) = cards else {
        ensure!(layers.iter().all(Vec::is_empty), "FP8 experts arrived on cards that hold none");
        return Ok(Vec::new());
    };
    let mut layers = layers.into_iter();
    let mut next = || layers.next().context("a card has no FP8 experts");
    Ok(match (devices, &budgets[..]) {
        (&[device], &[budget]) => vec![Box::new(Whole::from_pushed(device, &bank.tensors, &package, ids, bank.rows, budget, next()?)?)],
        (&[first, second], &[left, right]) => Fp8MoeTp2::pushed_pair([first, second], &bank.tensors, &package, ids, bank.rows, [left, right],
            [next()?, next()?])?.into_iter().map(|half| Box::new(half) as Box<dyn RtxExpertLayer + 'a>).collect(),
        _ => bail!("{} budgets for {} cards", budgets.len(), devices.len()),
    })
}

/// The admission of the Sparks that hold `working.spark_layers`, each inside its budget. Their programs need not be
/// installed here: every worker reports what it allocated, which may not be more than the plan charged for it.
pub fn admit_sparks(view: &CheckpointView, bank: &Fp8Bank, working: &SparkWorkingSet, model: ModelAdmission, budgets: &[usize])
    -> Result<SparkAdmission> {
    let world = bank.sparks;
    ensure!(world > 0 && working.spark_ranks == world && budgets.len() == world,
        "{} Sparks and {} budgets for expert programs of {world}", working.spark_ranks, budgets.len());
    ensure!(model.executions.capacity() as usize == bank.rows,
        "the Sparks run batches of {} rows, and the programs were checked for {}", model.executions.capacity(), bank.rows);
    let owners = (0..world).map(|rank| {
        let owners = bank.spark_workspace(&model.executions, bank.spark_packages(rank, &working.spark_layers)?)?;
        let weights = working.spark_layers.iter().map(|&layer| bank.regions(layer, world, rank)).collect::<Result<Vec<_>>>()?;
        let needed = Fp8Bank::arena(0, &weights)?.bytes() as u64 + owners.total().context("Spark workspace overflow")?;
        ensure!(needed <= budgets[rank] as u64, "the FP8 experts of {} layers take {needed} bytes on Spark {rank}, and the plan has {} for them",
            working.spark_layers.len(), budgets[rank]);
        Ok(owners)
    }).collect::<Result<Vec<SparkWorkspaceBytes>>>()?;
    let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_view_with_families(view, cuteafd_loader_ling33::FAMILIES)?;
    SparkAdmission::plan_view(view, GEOMETRY, Some(&catalog), working, world, model, None)
        .and_then(|admission| admission.with_execution_owner_bounds(owners)).context("Ling-3.3's FP8 experts on Sparks")
}

#[cfg(test)]
pub(in crate::families::ling33) mod tests;
