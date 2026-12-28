//! Encoded target and routed experts share a group. Plain operands follow in the
//! same target arena. Temporary matrices are pushed singly to reuse decode scratch.
use super::experts::CardExperts;
use crate::shared::{
    experts::rtx::exl3::{Exl3Tp2, Exl3Tp2Weights},
    memory::{
        device::Device, weight_arena::DeviceWeightArena,
        push_fitq2::{RoutedPush, RtxSet}, push_fitq2_dense::{EncodedRank, load_encoded},
    },
};
use anyhow::{ensure, Context, Result};
use cuteafd_loader_hy4::families::hy4_flash::{
    fitq2::{dense::DensePrograms, launch::{Launch, register_card_price}, routed::GEOMETRY, EMBEDDING},
    weight_layout::CoordinatorWeights,
};
use cuteafd_loader_placement::{
    formats::fitq2::{dense_staging_arena_layout, DenseProjectionStaging, RoutedLayerStaging},
    plan::checkpoint::CheckpointView,
    serving_capacity::WeightArenaLayout,
};

fn target<'a>(view: &CheckpointView, dense: &'a DensePrograms, target: &'a CoordinatorWeights) -> Result<EncodedRank<'a>> {
    let rank = target.rank;
    let mut rows = std::collections::BTreeMap::new();
    for name in &dense.host_rows {
        if name == EMBEDDING && rank != 0 && target.arena.view(name).is_none() { continue; }
        let record = view.fitq2().context("FITQ manifest")?.records.get(name).context("missing vocabulary matrix")?;
        let &[n, _] = record.shape.as_slice() else { anyhow::bail!("invalid vocabulary matrix {name}") };
        let (part, parts) = if name == EMBEDDING { (0, 1) } else { (rank, dense.cards.len()) };
        ensure!(n % parts == 0, "{name}: uneven vocabulary");
        let share = n / parts;
        rows.insert(name.clone(), part * share..(part + 1) * share);
    }
    Ok(EncodedRank { layout: &target.arena, projections: &dense.cards[rank].staging.native, rows })
}

pub(super) fn transient<'a>(layout: &'a WeightArenaLayout, source: &'a DenseProjectionStaging) -> EncodedRank<'a> {
    EncodedRank { layout, projections: std::slice::from_ref(source), rows: Default::default() }
}

fn price(view: &CheckpointView, dense: &DensePrograms, targets: &[CoordinatorWeights],
    layers: &[Vec<&RoutedLayerStaging>]) -> Result<u64> {
    ensure!(dense.cards.len() == targets.len() && (layers.is_empty() || layers.len() == targets.len()), "Hy4 receiver ranks");
    let mut group = 0usize;
    let mut scratch = 0usize;
    for (rank, weights) in targets.iter().enumerate() {
        ensure!(rank == weights.rank, "Hy4 card order changed");
        let demand = target(view, dense, weights)?.demand(view)?;
        let (pinned, tail, coverage) = if layers.is_empty() { (0, 0, 0) } else {
            let push = RoutedPush::new(&layers[rank], 0)?;
            (push.pinned_bytes(), push.tail_bytes(), push.coverage_bytes(view.snapshot())?)
        };
        for bytes in [demand.coordinator_pinned_peak(pinned)?, demand.staging.table_bytes, tail, coverage] {
            group = group.checked_add(bytes).context("FITQ card load overflow")?;
        }
        for matrix in &dense.cards[rank].staging.decoded {
            let layout = dense_staging_arena_layout("hy4_flash/decoded", std::slice::from_ref(&matrix.source))?;
            let temp = transient(&layout, &matrix.source).demand(view)?;
            scratch = scratch.max(temp.coordinator_pinned_peak(0)?.checked_add(temp.staging.table_bytes)
                .context("FITQ transient load overflow")?);
        }
    }
    Ok(group.max(scratch) as u64)
}

pub fn register_push_pricer() {
    register_card_price(|launch: &Launch, targets| {
        let routed = launch.catalog.cfg.routed_layers();
        let cards = (0..targets.len()).map(|rank| launch.bank.card_layers(&launch.view, &launch.catalog, rank, &routed))
            .collect::<Result<Vec<_>>>()?;
        let layers: Vec<_> = cards.iter().map(|card| card.iter().map(|(_, p)| p).collect()).collect();
        price(&launch.view, &launch.dense, targets, &layers)
    });
}

pub(super) type Arenas<'d> = Vec<DeviceWeightArena<'d>>;

pub(in crate::families::hy4_flash) fn cards<'d>(devices: &[Device<'d>], launch: &Launch,
    targets: &[CoordinatorWeights], checked: Vec<CardExperts>, budget: u64)
    -> Result<(Vec<Option<Exl3Tp2<'d>>>, Arenas<'d>)> {
    let view = &launch.view;
    let layers: Vec<Vec<_>> = checked.iter().map(|card| card.layers.iter().map(|(_, p)| p).collect()).collect();
    ensure!(price(view, &launch.dense, targets, &layers)? <= budget, "FITQ card receivers exceed admission");
    let mut sets = Vec::new();
    for (card, plans) in checked.iter().zip(&layers) {
        let push = RoutedPush::new(plans, 0)?;
        sets.push(RtxSet::new(view.snapshot(), plans.iter().map(|p| (*p).clone()).collect(),
            card.check.arena_bytes, push.tail_bytes(), push.pinned_bytes())?);
    }
    let plan = |rank: usize| target(view, &launch.dense, &targets[rank]);
    ensure!(targets.len() == devices.len(), "FITQ target count");
    let owners = match devices {
        &[a] => load_encoded(view, [a], [plan(0)?], if sets.is_empty() { vec![] } else { vec![[sets.remove(0)]] })?,
        &[a,b] => load_encoded(view, [a,b], [plan(0)?,plan(1)?], if sets.is_empty() { vec![] } else {
            vec![sets.try_into().map_err(|_| anyhow::anyhow!("missing FITQ card"))?]
        })?,
        _ => anyhow::bail!("Hy4-flash requires one or two cards"),
    };
    let mut arenas = Vec::new();
    let mut experts = Vec::new();
    for (rank, mut owner) in owners.into_iter().enumerate() {
        arenas.push(owner.core);
        experts.push(if let Some(card) = checked.get(rank) {
            let ready = owner.routed.pop().context("missing FITQ card experts")?;
            Some(Exl3Tp2Weights::adopt_fitq2(devices[rank], GEOMETRY, view, &card.check, &card.layers, ready)?.execution()?)
        } else { None });
        ensure!(owner.routed.is_empty(), "unexpected FITQ experts");
    }
    Ok((experts, arenas))
}
