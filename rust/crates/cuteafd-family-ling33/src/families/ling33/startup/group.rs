//! How a launch's weights arrive: through the mount, or in one push group of the cards and the Sparks. The snapshot
//! decides ([`route`]) and an error never changes it: a push that can't run ends the start.
//!
//! The dSpark drafter is another snapshot, with a route of its own (#1396). A vision tower on a card lands in a group of
//! its own before the engine's weights, so the plan charges the larger of the two groups ([`admit_transfer`]).
use crate::families::ling33::weights_push::{Delivered, Group, Peers, Sets};
use crate::shared::{
    experts::{layer::ExpertLayer, rtx::{dense::HostStaging, push::{ring_bytes, CoordinatorExperts, PushPolicy, WholeOwner}}},
    memory::{device::Device, push_fitq2::{RoutedPush, RtxSet}, push_fp8::RankPlan},
    vision::TowerSpec,
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::memory_layout::Category;
use cuteafd_loader_ling33::families::ling33::{admission, catalog::VISION_MAX_MERGED_ROWS, launch::{Bank, Launch}, routed::RoutedBank, placement::{Admitted, Ling33Inputs},
    routed_fp8::{Fp8Bank, SLICING}};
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

/// The routed layers of a placement of a FITQ package, by card and by Spark, each in ascending order.
pub struct Experts<const N: usize> {
    pub cards: [Vec<RoutedLayerStaging>; N],
    /// The plan's bytes for each card's experts.
    pub admitted: [usize; N],
    pub sparks: Vec<Vec<RoutedLayerStaging>>,
}

impl<const N: usize> Experts<N> {
    /// The first `held` routed layers of the launch's order are on the cards.
    pub fn of(launch: &Launch, bank: &RoutedBank, inputs: &Ling33Inputs, held: usize) -> Result<Self> {
        let (cards, remote) = inputs.routed.split_at_checked(held).context("Ling-3.3 holds more layers than it has")?;
        let layers = |staged: Vec<(usize, RoutedLayerStaging)>| staged.into_iter().map(|(_, layer)| layer).collect::<Vec<_>>();
        let (mut on_cards, mut admitted) = (Vec::new(), [0; N]);
        for (gpu, admitted) in admitted.iter_mut().enumerate() {
            on_cards.push(layers(bank.card_layers(&launch.view, gpu, &rising(cards))?));
            if held > 0 { *admitted = inputs.card_experts.arenas[gpu][held - 1].bytes(); }
        }
        let sparks = (0..inputs.sparks).map(|rank| Ok(layers(bank.spark_layers(&launch.view, rank, &rising(remote))?))).collect::<Result<_>>()?;
        Ok(Self { cards: on_cards.try_into().expect("one per card"), admitted, sparks })
    }
}

fn rising(layers: &[usize]) -> Vec<usize> {
    let mut layers = layers.to_vec();
    layers.sort_unstable();
    layers
}

/// The routed layers of a placement of the vendor's checkpoint, each rising.
pub struct Fp8Experts<'b, const N: usize> {
    pub bank: &'b Fp8Bank,
    pub cards: Vec<usize>,
    /// The plan's bytes for each card's experts.
    pub admitted: [usize; N],
    pub sparks: Vec<usize>,
}

/// The receivers of a push group: what the plan has to charge for them, and what they were admitted for.
pub struct Receivers<const N: usize> {
    pub charges: Vec<Allocation>,
    /// Host bytes of each Spark's receiver, which are gone before the Spark allocates what it serves with.
    pub sparks: Vec<u64>,
    /// Host bytes of each card's dense receiver.
    pub dense: [usize; N],
    pub sets: Sets<N>,
}

#[derive(Default)]
struct Charges(Vec<Allocation>);

impl Charges {
    fn add(&mut self, rank: usize, name: &str, location: Location, bytes: usize) {
        if bytes > 0 {
            self.0.push(Allocation::buffer(format!("ling33.push.{rank}.{name}"), location, bytes as u64,
                Lifetime { first: Phase::Load, last: Phase::Load }, Category::Staging, "Ling-3.3 push receiver"));
        }
    }

    /// Each card's ring and what its dense weights take on the host, which is returned.
    fn dense<const N: usize>(&mut self, group: &Group<N>) -> Result<[usize; N]> {
        let mut dense = [0; N];
        for (rank, demand) in group.demand()?.iter().enumerate() {
            self.add(rank, "ring", Location::PINNED, ring_bytes()?);
            self.add(rank, "transform", Location::PINNED, demand.staging.staging_bytes);
            self.add(rank, "tables", Location::HOST, demand.staging.table_bytes);
            dense[rank] = demand.staging.bytes()?;
        }
        Ok(dense)
    }
}

impl<const N: usize> Receivers<N> {
    /// From the package's headers only.
    pub fn plan(group: &Group<N>, experts: &Experts<N>) -> Result<Self> {
        let snapshot = group.cards[0].view.snapshot();
        let mut charges = Charges::default();
        let dense = charges.dense(group)?;
        let mut charge = |rank, name, location, bytes| charges.add(rank, name, location, bytes);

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
        let sparks = experts.sparks.iter().filter(|layers| !layers.is_empty()).map(|layers| {
            let plans = layers.iter().collect::<Vec<_>>();
            let push = RoutedPush::new(&plans, 0)?;
            Ok(u64::try_from(push.spark_pinned_peak()? + push.tail_bytes() + push.coverage_bytes(snapshot)?)?)
        }).collect::<Result<_>>()?;
        let sets = if held == 0 { vec![] } else { vec![sets.try_into().map_err(|_| anyhow::anyhow!("a card has no experts"))?] };
        Ok(Self { charges: charges.0, sparks, dense, sets: Sets::Fitq(sets) })
    }

    /// As [`Self::plan`] for the vendor's checkpoint, whose experts land as they are stored.
    pub fn plan_fp8(group: &Group<N>, experts: &Fp8Experts<N>) -> Result<Self> {
        let Fp8Experts { bank, cards, admitted, sparks } = experts;
        let snapshot = group.cards[0].view.snapshot();
        let mut charges = Charges::default();
        let dense = charges.dense(group)?;
        let sliced = |layers: &[usize]| layers.iter().map(|&layer| (layer, SLICING)).collect::<Vec<_>>();

        let mut owners = Vec::new();
        for (rank, &budget) in admitted.iter().enumerate().filter(|_| !cards.is_empty()) {
            let tensors = bank.tensors.for_coordinator();
            let plan = RankPlan::from_tensors(&tensors, &sliced(cards), N, rank, budget).with_context(|| format!("experts of card {rank}"))?;
            charges.add(rank, "routed_tables", Location::HOST, plan.receiver_host_bytes(&tensors, snapshot, N, rank)?);
            let selection = |&layer: &usize| if N == 1 { ExpertLayer::BackboneFull { layer } } else { ExpertLayer::BackboneTp2 { layer, rank } };
            owners.push(WholeOwner { rank, selections: cards.iter().map(selection).collect(), budget });
        }

        let received = (0..bank.sparks).filter(|_| !sparks.is_empty()).map(|rank| {
            let plan = RankPlan::from_tensors(&bank.tensors, &sliced(sparks), bank.sparks, rank, usize::MAX)
                .with_context(|| format!("experts of Spark {rank}"))?;
            Ok(u64::try_from(ring_bytes()? + plan.receiver_host_bytes(&bank.tensors, snapshot, bank.sparks, rank)?)?)
        }).collect::<Result<_>>()?;
        let experts = (!owners.is_empty()).then_some(CoordinatorExperts::Native { owners });
        Ok(Self { charges: charges.0, sparks: received, dense, sets: Sets::Fp8(experts) })
    }

    /// The receivers of what the plan `inputs` has with `held` routed layers on the cards.
    fn of(launch: &Launch, inputs: &Ling33Inputs, held: usize) -> Result<Self> {
        let group = Group::<N>::of(launch)?;
        match &launch.bank {
            Bank::Fitq(bank) => Self::plan(&group, &Experts::of(launch, bank, inputs, held)?),
            Bank::Fp8(bank) => {
                let (cards, sparks) = inputs.routed.split_at_checked(held).context("Ling-3.3 holds more layers than it has")?;
                let admitted = std::array::from_fn(|gpu| if held == 0 { 0 } else { inputs.card_experts.arenas[gpu][held - 1].bytes() });
                Self::plan_fp8(&group, &Fp8Experts { bank, cards: rising(cards), admitted, sparks: rising(sparks) })
            }
        }
    }

    pub fn deliver<'d>(self, launch: &Launch, peers: Peers, devices: [Device<'d>; N]) -> Result<Vec<Delivered<'d>>> {
        Group::<N>::of(launch)?.deliver(peers, devices, self.dense, self.sets)
    }
}

/// The coordinator push registers one ring per card even if only one card holds the tower.
fn tower_host_bytes(cards: usize, staging: HostStaging) -> Result<u64> {
    let payload = staging.bytes()?;
    Ok(ring_bytes()?.checked_mul(cards).and_then(|rings| rings.checked_add(payload))
        .context("Ling-3.3 tower push staging overflow")?.try_into()?)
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

/// Solves the plan again with the receivers of a push, which take the place of the mounted reader. `prior` need not have room
/// for that reader. `None` for a mounted snapshot.
pub fn admit_transfer(policy: PushPolicy, launch: &Launch, inputs: &Ling33Inputs, prior: &Admitted) -> Result<Option<Pushed>> {
    // Only the RTX tower uses a push receiver. Spark replicas always decode their own mounted snapshot.
    let tower = || TowerSpec::ling_still(launch.view.snapshot(), VISION_MAX_MERGED_ROWS)?.push_host_staging();
    Ok(policy.plan(|| match launch.shape.gpus {
        1 => price(launch, inputs, prior, tower, Transfer::Single),
        2 => price(launch, inputs, prior, tower, Transfer::Pair),
        cards => anyhow::bail!("Ling-3.3 pushes to one or two RTX cards, not {cards}"),
    })?)
}

fn price<const N: usize>(launch: &Launch, inputs: &Ling33Inputs, prior: &Admitted, tower: impl Fn() -> Result<HostStaging>,
    transfer: fn(Receivers<N>) -> Transfer) -> Result<Pushed> {
    let (mut base, mut prior) = (inputs.without_reader(), prior.clone());
    // The receivers belong to one placement. If they move it, those of the new one are priced.
    for _ in 0..4 {
        let held = prior.placement.onboard_layers;
        let receivers = Receivers::<N>::of(launch, &base, held)?;
        for (charge, &bytes) in base.spark_experts[held].iter_mut().zip(&receivers.sparks) { charge.load = bytes; }
        let mut inputs = Ling33Inputs { weight_load: receivers.charges.clone(), ..base.clone() };
        if let Some(vision) = &mut inputs.vision {
            if matches!(vision.admitted(&prior.solved), Some(EncoderPlacement { kind: EncoderKind::Rtx { .. }, .. })) {
                let tower = tower_host_bytes(N, tower().context("Ling-3.3's plan has the vision tower on a card, and its push could not be priced")?)?;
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
        if admitted.solved.decisions == prior.solved.decisions { return Ok(Pushed { inputs, admitted, transfer: transfer(receivers) }); }
        prior = admitted;
    }
    anyhow::bail!("Ling-3.3's push staging keeps moving the placement (now {} expert layers on the cards). Pin it with RTX_EXPERT_LAYERS, \
        or check Spark capacity, free host memory and HOST_CACHE_BYTES", prior.placement.onboard_layers)
}

/// For `cuteafd plan --layout`, so that it charges a pushed launch as the server does.
pub fn register_push_planner() {
    admission::register_push_planner(|launch, inputs, prior| {
        Ok(admit_transfer(PushPolicy::Required, launch, inputs, prior)?.context("a required push was not planned")?.admitted)
    });
}

#[cfg(test)]
#[path = "group_tests.rs"]
mod tests;
