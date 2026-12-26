//! How a launch's weights arrive: through the mount, or in one push group of the cards and the Sparks. The snapshot
//! decides ([`route`]) and an error never changes it: a push that can't run ends the start.
//!
//! The dSpark drafter is another snapshot, with a route of its own (#1396). A vision tower on a card lands in a group of
//! its own after the engine's weights ([`land_tower`]), so the plan charges the larger of the two groups ([`admit_transfer`]).
use crate::families::ling33::weights_push::{Delivered, Group, Peers};
use crate::shared::{
    experts::rtx::{dense::HostStaging, push::{load_alone_with_media, ring_bytes, PushPolicy}},
    memory::{device::Device, push_fitq2::{RoutedPush, RtxSet}},
    vision::push::Contribution,
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::memory_layout::Category;
use cuteafd_loader_ling33::families::ling33::{admission, launch::Launch, placement::{spark_location, Admitted, Ling33Inputs}};
use cuteafd_loader_placement::{
    formats::fitq2::RoutedLayerStaging,
    placement::planner::{Allocation, Lifetime, Location, Phase},
};
use cuteafd_loader_plan::plan::encoder::{EncoderKind, EncoderPlacement};
use std::path::Path;

/// The path of `snapshot`'s weights.
pub fn route(snapshot: &Path, cards: usize) -> Result<PushPolicy> {
    let policy = PushPolicy::for_snapshot(snapshot)?;
    ensure!(policy == PushPolicy::Mount || matches!(cards, 1 | 2),
        "Ling-3.3 pushes to one or two RTX cards, not {cards}: {}", snapshot.display());
    Ok(policy)
}

/// The routed layers of a placement, by card and by Spark, each in ascending order.
pub struct Experts<const N: usize> {
    pub cards: [Vec<RoutedLayerStaging>; N],
    /// The plan's bytes for each card's experts.
    pub admitted: [usize; N],
    pub sparks: Vec<Vec<RoutedLayerStaging>>,
}

impl<const N: usize> Experts<N> {
    /// The first `held` routed layers of the launch's order are on the cards.
    pub fn of(launch: &Launch, inputs: &Ling33Inputs, held: usize) -> Result<Self> {
        let (cards, remote) = inputs.routed.split_at_checked(held).context("Ling-3.3 holds more layers than it has")?;
        let rising = |layers: &[usize]| { let mut layers = layers.to_vec(); layers.sort_unstable(); layers };
        let layers = |staged: Vec<(usize, RoutedLayerStaging)>| staged.into_iter().map(|(_, layer)| layer).collect::<Vec<_>>();
        let (mut on_cards, mut admitted) = (Vec::new(), [0; N]);
        for (gpu, admitted) in admitted.iter_mut().enumerate() {
            on_cards.push(layers(launch.bank.card_layers(&launch.view, gpu, &rising(cards))?));
            if held > 0 { *admitted = inputs.card_experts.arenas[gpu][held - 1].bytes(); }
        }
        let sparks = (0..inputs.sparks).map(|rank| Ok(layers(launch.bank.spark_layers(&launch.view, rank, &rising(remote))?))).collect::<Result<_>>()?;
        Ok(Self { cards: on_cards.try_into().expect("one per card"), admitted, sparks })
    }
}

/// The receivers of a push group: what the plan has to charge for them, and what they were admitted for.
pub struct Receivers<const N: usize> {
    pub charges: Vec<Allocation>,
    dense: [usize; N],
    sets: Vec<[RtxSet; N]>,
}

impl<const N: usize> Receivers<N> {
    /// From the package's headers only.
    pub fn plan(group: &Group<N>, experts: &Experts<N>) -> Result<Self> {
        let snapshot = group.cards[0].view.snapshot();
        let mut charges = Vec::new();
        let mut charge = |rank: usize, name: &str, location, bytes: usize| if bytes > 0 {
            charges.push(Allocation::buffer(format!("ling33.push.{rank}.{name}"), location, bytes as u64,
                Lifetime { first: Phase::Load, last: Phase::Load }, Category::Staging, "Ling-3.3 push receiver"));
        };
        let mut dense = [0; N];
        for (rank, demand) in group.demand()?.iter().enumerate() {
            charge(rank, "ring", Location::PINNED, ring_bytes()?);
            charge(rank, "transform", Location::PINNED, demand.staging.staging_bytes);
            charge(rank, "tables", Location::HOST, demand.staging.table_bytes);
            dense[rank] = demand.staging.bytes()?;
        }

        let held = experts.cards.iter().filter(|layers| !layers.is_empty()).count();
        ensure!(held == 0 || held == N, "Ling-3.3 push group: {held} of {N} cards hold experts");
        let mut sets = Vec::new();
        for (rank, layers) in experts.cards.iter().enumerate().filter(|(_, layers)| !layers.is_empty()) {
            let plans = layers.iter().collect::<Vec<_>>();
            let push = RoutedPush::new(&plans, 0)?;
            charge(rank, "routed_tail", Location::HOST, push.tail_bytes());
            charge(rank, "routed_coverage", Location::HOST, push.coverage_bytes(snapshot)?);
            charge(rank, "routed_transform", Location::PINNED, push.pinned_bytes());
            sets.push(RtxSet::new(snapshot, layers.clone().into(), experts.admitted[rank], push.tail_bytes(), push.pinned_bytes())
                .with_context(|| format!("experts of card {rank}"))?);
        }
        for (rank, layers) in experts.sparks.iter().enumerate() {
            let plans = layers.iter().collect::<Vec<_>>();
            let push = RoutedPush::new(&plans, 0)?;
            charge(rank, "spark_pinned", spark_location(rank), push.spark_pinned_peak()?);
            charge(rank, "spark_signs", spark_location(rank), push.tail_bytes());
            charge(rank, "spark_coverage", spark_location(rank), push.coverage_bytes(snapshot)?);
        }
        let sets = if held == 0 { vec![] } else { vec![sets.try_into().map_err(|_| anyhow::anyhow!("a card has no experts"))?] };
        Ok(Self { charges, dense, sets })
    }

    pub fn deliver<'d>(self, launch: &Launch, peers: Peers, devices: [Device<'d>; N]) -> Result<Vec<Delivered<'d>>> {
        Group::<N>::of(launch)?.deliver(peers, devices, self.dense, self.sets)
    }
}

/// The host memory of [`land_tower`]: the ring of its one rank, which `HostStaging` never counts, and what fills from it.
fn tower_host_bytes(staging: HostStaging) -> Result<u64> { Ok(u64::try_from(ring_bytes()? + staging.bytes()?)?) }

/// For a plan without `TowerSpec::push_host_staging` (#1401): the steps never stage more than the whole tower.
fn stored_tower(launch: &Launch, inputs: &Ling33Inputs) -> Result<HostStaging> {
    let records = &launch.view.fitq2().context("Ling-3.3 pushes FITQ 2.0 packages")?.records;
    let staging_bytes = launch.catalog.vision().filter_map(|(name, _)| records.get(name))
        .flat_map(|record| record.parts.values()).map(|part| part.byte_length as usize).sum();
    let table_bytes = inputs.vision.as_ref().map_or(0, |vision| vision.decoded_host_bytes as usize);
    Ok(HostStaging { staging_bytes, table_bytes, ..Default::default() })
}

/// The receivers of one card or two.
pub enum Transfer {
    Single(Receivers<1>),
    Pair(Receivers<2>),
}

/// A plan whose weights are pushed.
pub struct Pushed {
    pub inputs: Ling33Inputs,
    pub admitted: Admitted,
    pub transfer: Transfer,
}

/// Solves the plan again with the receivers of a push in place of the mounted reader. `None` for a mounted snapshot.
/// `tower` is `TowerSpec::push_host_staging`; a plan with the vision tower on a card needs it.
pub fn admit_transfer(policy: PushPolicy, launch: &Launch, inputs: &Ling33Inputs, prior: &Admitted, tower: Option<HostStaging>) -> Result<Option<Pushed>> {
    Ok(policy.plan(|| match launch.shape.gpus {
        1 => price(launch, inputs, prior, tower, Transfer::Single),
        2 => price(launch, inputs, prior, tower, Transfer::Pair),
        cards => anyhow::bail!("Ling-3.3 pushes to one or two RTX cards, not {cards}"),
    })?)
}

fn price<const N: usize>(launch: &Launch, inputs: &Ling33Inputs, prior: &Admitted, tower: Option<HostStaging>,
    transfer: fn(Receivers<N>) -> Transfer) -> Result<Pushed> {
    let receivers = Receivers::plan(&Group::<N>::of(launch)?, &Experts::of(launch, inputs, prior.placement.onboard_layers)?)?;
    let mut inputs = Ling33Inputs { weight_load: receivers.charges.clone(), ..inputs.clone() };
    if let Some(vision) = &mut inputs.vision {
        if matches!(vision.admitted(&prior.solved), Some(EncoderPlacement { kind: EncoderKind::Rtx { .. }, .. })) {
            let tower = tower_host_bytes(tower.context("Ling-3.3's plan has the vision tower on a card, and its push receiver is not known")?)?;
            let engine = receivers.charges.iter().filter(|owner| [Location::HOST, Location::PINNED].contains(&owner.location))
                .map(|owner| owner.bytes).sum::<u64>();
            if tower > engine {
                inputs.weight_load.push(Allocation::buffer("ling33.push.tower", Location::PINNED, tower - engine,
                    Lifetime { first: Phase::Load, last: Phase::Load }, Category::Staging, "what the vision tower's push takes beyond the engine's"));
            }
            vision.decoded_host_bytes = 0;
        }
    }
    let admitted = inputs.admit(prior.solved.request.clone()).context(
        "Ling-3.3's push staging does not fit. Check Spark capacity, free host memory or reduce HOST_CACHE_BYTES")?;
    ensure!(admitted.solved.decisions == prior.solved.decisions && admitted.solved.pool_tokens == prior.solved.pool_tokens,
        "Ling-3.3's push staging changed the placement (expert layers on the cards {} -> {}, pool tokens {} -> {}). Check Spark capacity, \
         free host memory or reduce HOST_CACHE_BYTES, then plan again before loading", prior.placement.onboard_layers,
        admitted.placement.onboard_layers, prior.solved.pool_tokens, admitted.solved.pool_tokens);
    Ok(Pushed { inputs, admitted, transfer: transfer(receivers) })
}

/// For `cuteafd plan --layout`, so that it charges a pushed launch as the server does.
pub fn register_push_planner() {
    admission::register_push_planner(|launch, inputs, prior| {
        let tower = stored_tower(launch, inputs)?;
        Ok(admit_transfer(PushPolicy::Required, launch, inputs, prior, Some(tower))?.context("a required push was not planned")?.admitted)
    });
}

/// Fills the tower's arena by the snapshot's route and releases its owner. With a mounted snapshot the owner has read it.
pub fn land_tower(snapshot: &Path, device: Device<'_>, tower: Contribution) -> Result<()> {
    load_alone_with_media(snapshot, &[device], tower, || Ok(())).context("Ling-3.3's vision tower")
}

#[cfg(test)]
#[path = "group_tests.rs"]
mod tests;
