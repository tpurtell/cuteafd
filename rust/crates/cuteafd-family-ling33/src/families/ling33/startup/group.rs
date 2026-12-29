//! How a launch's weights arrive: through the mount, or in one push group of the cards and the Sparks. The snapshot
//! decides ([`route`]) and an error never changes it: a push that can't run ends the start.
//!
//! The dSpark drafter is another snapshot, with a route of its own (#1396). A vision tower on a card lands in a group of
//! its own before the engine's weights, so the plan charges the larger of the two groups ([`admit_transfer`]).
use crate::shared::experts::rtx::push::fitq2_group::Fitq2Group;
use crate::families::ling33::weights_push::{Delivered, Group, Peers, Sets};
use crate::shared::{
    experts::{layer::ExpertLayer, rtx::{dense::HostStaging, push::{alone_host_bytes, CoordinatorExperts, PushPolicy, WholeOwner}}},
    memory::{device::Device, push_fitq2::{RoutedPush, RtxSet}, push_fitq2_dense::DenseHostDemand, push_fp8::RankPlan},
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
use std::{collections::BTreeMap, path::Path};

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
    /// The first `held` routed layers of the launch's order are on the cards (or, when `#1570`
    /// partial expert caching is active on 1 GPU, the unified whole-pinned + partial-cached layers
    /// on card 0 while Sparks still hold all `held..` remote layers).
    pub fn of(
        launch: &Launch,
        bank: &RoutedBank,
        inputs: &Ling33Inputs,
        held: usize,
        partial: Option<&cuteafd_loader_placement::placement::expert_cache::Fitq2PartialCacheAdmission>,
    ) -> Result<Self> {
        let (cards, remote) = inputs.routed.split_at_checked(held).context("Ling-3.3 holds more layers than it has")?;
        let layers = |staged: Vec<(usize, RoutedLayerStaging)>| staged.into_iter().map(|(_, layer)| layer).collect::<Vec<_>>();
        let (on_cards, admitted) = if let Some(cache) = partial {
            ensure!(N == 1, "Ling-3.3 partial expert cache push requires 1 coordinator GPU");
            let mut admitted = [0; N];
            admitted[0] = cache.arena_layout.bytes();
            let card0: Vec<RoutedLayerStaging> = cache.rtx_layers.iter().map(|(_, plan)| plan.clone()).collect();
            (vec![card0], admitted)
        } else {
            let (mut on_cards, mut admitted) = (Vec::new(), [0; N]);
            for (gpu, admitted) in admitted.iter_mut().enumerate() {
                on_cards.push(layers(bank.card_layers(&launch.view, gpu, &rising(cards))?));
                if held > 0 { *admitted = inputs.card_experts.arenas[gpu][held - 1].bytes(); }
            }
            (on_cards, admitted)
        };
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
    /// Each card's ring and dense weights, the same with every placement.
    pub charges: Vec<Allocation>,
    /// What the cards' experts add.
    pub expert_charges: Vec<Allocation>,
    /// Host bytes of each Spark's receiver, by rank and 0 without experts, which are gone before the Spark allocates what it serves with.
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

    /// What each card takes for its dense weights: the ring or the transforms, whichever is larger, because the ring goes before
    /// they run, and the tables. Returns the host bytes of each receiver without its ring, and their parts.
    fn dense<const N: usize>(&mut self, group: &Group<N>) -> Result<([usize; N], [DenseHostDemand; N])> {
        let (mut dense, demands) = ([0; N], group.demand()?);
        for (rank, demand) in demands.iter().enumerate() {
            self.add(rank, "pinned_peak", Location::PINNED, demand.coordinator_pinned_peak(0)?);
            self.add(rank, "tables", Location::HOST, demand.staging.table_bytes);
            dense[rank] = demand.staging.bytes()?;
        }
        Ok((dense, demands))
    }
}

impl<const N: usize> Receivers<N> {
    /// From the package's headers only.
    pub fn plan(group: &Group<N>, experts: &Experts<N>) -> Result<Self> {
        let snapshot = group.cards[0].view.snapshot();
        let mut charges = Charges::default();
        let (dense, demands) = charges.dense(group)?;
        let mut routed = Charges::default();
        let held = experts.cards.iter().filter(|layers| !layers.is_empty()).count();
        ensure!(held == 0 || held == N, "Ling-3.3 push group: {held} of {N} cards hold experts");
        let mut sets = Vec::new();
        for (rank, layers) in experts.cards.iter().enumerate().filter(|(_, layers)| !layers.is_empty()) {
            let plans = layers.iter().collect::<Vec<_>>();
            let push = RoutedPush::new(&plans, 0)?;
            routed.add(rank, "routed_tail", Location::HOST, push.tail_bytes());
            routed.add(rank, "routed_coverage", Location::HOST, push.coverage_bytes(snapshot)?);
            // The ring, the dense and the routed transforms never hold pinned memory together, so only the largest counts.
            let demand = &demands[rank];
            routed.add(rank, "routed_pinned", Location::PINNED,
                demand.coordinator_pinned_peak(push.pinned_bytes())? - demand.coordinator_pinned_peak(0)?);
            sets.push(RtxSet::new(snapshot, layers.clone().into(), experts.admitted[rank], push.tail_bytes(), push.pinned_bytes())
                .with_context(|| format!("experts of card {rank}"))?);
        }
        let sparks = experts.sparks.iter().map(|layers| {
            if layers.is_empty() { return Ok(0); }     // one entry for each Spark, as the plan counts them
            let plans = layers.iter().collect::<Vec<_>>();
            let push = RoutedPush::new(&plans, 0)?;
            Ok(u64::try_from(push.spark_pinned_peak()? + push.tail_bytes() + push.coverage_bytes(snapshot)?)?)
        }).collect::<Result<_>>()?;
        let sets = if held == 0 { vec![] } else { vec![sets.try_into().map_err(|_| anyhow::anyhow!("a card has no experts"))?] };
        Ok(Self { charges: charges.0, expert_charges: routed.0, sparks, dense, sets: Sets::Fitq(sets) })
    }

    /// As [`Self::plan`] for the vendor's checkpoint, whose experts land as they are stored.
    pub fn plan_fp8(group: &Group<N>, experts: &Fp8Experts<N>) -> Result<Self> {
        let Fp8Experts { bank, cards, admitted, sparks } = experts;
        let snapshot = group.cards[0].view.snapshot();
        let mut charges = Charges::default();
        let (dense, _) = charges.dense(group)?;
        let sliced = |layers: &[usize]| layers.iter().map(|&layer| (layer, SLICING)).collect::<Vec<_>>();

        let (mut routed, mut owners) = (Charges::default(), Vec::new());
        for (rank, &budget) in admitted.iter().enumerate().filter(|_| !cards.is_empty()) {
            let tensors = bank.tensors.for_coordinator();
            let plan = RankPlan::from_tensors(&tensors, &sliced(cards), N, rank, budget).with_context(|| format!("experts of card {rank}"))?;
            routed.add(rank, "routed_tables", Location::HOST, plan.receiver_bytes(&plan.coverage(&tensors, snapshot, N, rank)?)?);
            let selection = |&layer: &usize| if N == 1 { ExpertLayer::BackboneFull { layer } } else { ExpertLayer::BackboneTp2 { layer, rank } };
            owners.push(WholeOwner { rank, selections: cards.iter().map(selection).collect(), budget });
        }

        let received = (0..bank.sparks).filter(|_| !sparks.is_empty()).map(|rank| {
            let plan = RankPlan::from_tensors(&bank.tensors, &sliced(sparks), bank.sparks, rank, usize::MAX)
                .with_context(|| format!("experts of Spark {rank}"))?;
            Ok(u64::try_from(plan.spark_receiver_bytes(&plan.coverage(&bank.tensors, snapshot, bank.sparks, rank)?)?)?)
        }).collect::<Result<_>>()?;
        let experts = (!owners.is_empty()).then_some(CoordinatorExperts::Native { owners });
        Ok(Self { charges: charges.0, expert_charges: routed.0, sparks: received, dense, sets: Sets::Fp8(experts) })
    }

    /// The receivers of what the plan `inputs` has with `held` routed layers on the cards.
    fn of(
        launch: &Launch,
        inputs: &Ling33Inputs,
        held: usize,
        partial: Option<&cuteafd_loader_placement::placement::expert_cache::Fitq2PartialCacheAdmission>,
    ) -> Result<Self> {
        let group = Group::<N>::of(launch)?;
        match &launch.bank {
            Bank::Fitq(bank) => Self::plan(&group, &Experts::of(launch, bank, inputs, held, partial)?),
            Bank::Fp8(bank) => {
                ensure!(partial.is_none(), "Ling-3.3 partial expert cache requires a FITQ 2.0 checkpoint");
                let (cards, sparks) = inputs.routed.split_at_checked(held).context("Ling-3.3 holds more layers than it has")?;
                let admitted = std::array::from_fn(|gpu| if held == 0 { 0 } else { inputs.card_experts.arenas[gpu][held - 1].bytes() });
                Self::plan_fp8(&group, &Fp8Experts { bank, cards: rising(cards), admitted, sparks: rising(sparks) })
            }
        }
    }

    pub fn deliver<'d>(self, launch: &Launch, peers: Peers, devices: [Device<'d>; N]) -> Result<Vec<Delivered<'d>>> {
        Group::<N>::of(launch)?.deliver_sets(peers, devices, self.dense, self.sets)
    }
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
    let (mut inputs, mut admitted) = (inputs.without_reader(), prior.clone());
    let (mut priced, mut tower_bytes) = (BTreeMap::new(), None);
    let partial = prior.partial_expert_cache.as_ref();
    let partial_held = partial.map(|_| prior.placement.onboard_layers);
    // The receivers belong to one placement, and those of a placement that isn't priced yet are charged too low. So the best
    // placement is final once it was priced itself, and each round before that prices one more.
    loop {
        let (held, on_card) = (admitted.placement.onboard_layers, tower_on_card(&inputs, &admitted));
        if on_card && tower_bytes.is_none() {
            tower_bytes = Some(alone_host_bytes(N, tower().context("Ling-3.3's plan has the vision tower on a card, and its push could not be priced")?)?);
        }
        if !priced.contains_key(&held) {
            let receivers = Receivers::<N>::of(launch, &inputs, held, partial.filter(|_| partial_held == Some(held)))?;
            for (charge, &bytes) in inputs.spark_experts[held].iter_mut().zip(&receivers.sparks) { charge.load = bytes; }
            inputs.weight_load = receivers.charges.clone();
            inputs.push.get_or_insert_default().experts.insert(held, receivers.expert_charges.clone());
            priced.insert(held, receivers);
        }
        inputs.push.get_or_insert_default().tower = tower_bytes;
        admitted = inputs.admit(admitted.solved.request.clone()).context(
            "Ling-3.3's push staging does not fit. Check Spark capacity, free host memory or reduce HOST_CACHE_BYTES")?;
        if tower_bytes.is_none() && tower_on_card(&inputs, &admitted) { continue; }
        if let Some(receivers) = priced.remove(&admitted.placement.onboard_layers) {
            if partial.is_some() {
                ensure!(admitted.solved.decisions == prior.solved.decisions && admitted.solved.pool_tokens == prior.solved.pool_tokens,
                    "Ling-3.3's push staging changed the placement (expert layers on the cards {} -> {}, pool tokens {} -> {}). Check Spark capacity, \
                     free host memory or reduce HOST_CACHE_BYTES, then plan again before loading", prior.placement.onboard_layers,
                    admitted.placement.onboard_layers, prior.solved.pool_tokens, admitted.solved.pool_tokens);
                admitted.partial_expert_cache = prior.partial_expert_cache.clone();
                admitted.partial_cache_fallback = prior.partial_cache_fallback.clone();
            }
            return Ok(Pushed { inputs, admitted, transfer: transfer(receivers) });
        }
    }
}

fn tower_on_card(inputs: &Ling33Inputs, admitted: &Admitted) -> bool {
    let home = inputs.vision.as_ref().and_then(|vision| vision.admitted(&admitted.solved));
    matches!(home, Some(EncoderPlacement { kind: EncoderKind::Rtx { .. }, .. }))
}

/// For `cuteafd plan --layout`, so that it charges a pushed launch as the server does.
pub fn register_push_planner() {
    admission::register_draft_push(|drafter, cards| alone_host_bytes(cards, crate::families::ling33::draft::push_staging(drafter)
        .context("the push of Ling-3.3's drafter could not be priced")?));
    admission::register_push_planner(|launch, inputs, prior| {
        Ok(admit_transfer(PushPolicy::Required, launch, inputs, prior)?.context("a required push was not planned")?.admitted)
    });
}

#[cfg(test)]
#[path = "group_tests.rs"]
mod tests;
