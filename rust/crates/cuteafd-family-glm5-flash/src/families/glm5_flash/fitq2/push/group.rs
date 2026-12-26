//! The complete local TP2 group. All owners are checked before any card joins.
use super::*;
use crate::shared::{
    experts::rtx::{
        exl3::{Exl3Tp2, glmf_fitq2::RoutedDelivery},
        push::{load_fitq2_alone, ring_bytes},
    },
    memory::push_fitq2::{RoutedPush, RtxSet},
};
use cuteafd_core::memory_layout::Category;
use cuteafd_loader_glm5_flash::placement::families::glm5_flash::admission::fitq2::PushPricing;
use cuteafd_loader_placement::{formats::fitq2::RoutedLayerStaging, placement::planner as p};

pub(crate) struct Price<'v>(pub(crate) &'v CheckpointView);

const GROUP: &str = "GLM Flash FITQ push receiver";

fn charge(rank: usize, name: &str, location: p::Location, bytes: usize) -> p::Allocation {
    p::Allocation::buffer(
        format!("glmf.fitq2.push.{rank}.{name}"),
        location,
        bytes as u64,
        p::Lifetime {
            first: p::Phase::Load,
            last: p::Phase::Load,
        },
        Category::Staging,
        GROUP,
    )
}

fn dense_charges(demand: [DenseHostDemand; 2]) -> Result<Vec<p::Allocation>> {
    let ring = ring_bytes()?;
    Ok(demand
        .into_iter()
        .enumerate()
        .flat_map(|(rank, d)| {
            [
                charge(rank, "ring", p::Location::PINNED, ring),
                charge(
                    rank,
                    "transform",
                    p::Location::PINNED,
                    d.staging.staging_bytes,
                ),
                charge(rank, "tables", p::Location::HOST, d.staging.table_bytes),
            ]
        })
        .filter(|a| a.bytes != 0)
        .collect())
}

fn routed_charges(
    rank: usize,
    push: &RoutedPush<'_>,
    view: &CheckpointView,
) -> Result<Vec<p::Allocation>> {
    Ok([
        charge(rank, "routed_tail", p::Location::HOST, push.tail_bytes()),
        charge(
            rank,
            "routed_coverage",
            p::Location::HOST,
            push.coverage_bytes(view.snapshot())?,
        ),
        charge(
            rank,
            "routed_transform",
            p::Location::PINNED,
            push.pinned_bytes(),
        ),
    ]
    .into_iter()
    .filter(|a| a.bytes != 0)
    .collect())
}

impl PushPricing for Price<'_> {
    fn dense(
        &self,
        attention: AttentionPlacement,
        plans: &[DenseRank<'_>],
    ) -> Result<Vec<p::Allocation>> {
        planned(self.0, attention, plans.try_into()?, |_, demand| {
            dense_charges(demand)
        })
    }

    fn routed(&self, rank: usize, layers: &[&RoutedLayerStaging]) -> Result<Vec<p::Allocation>> {
        routed_charges(rank, &RoutedPush::new(layers, 0)?, self.0)
    }
}

fn adopt<'d>(
    plan: &DenseRank<'_>,
    device: Device<'d>,
    arena: &DeviceWeightArena<'d>,
) -> Result<DenseWeights<'d>> {
    let owner = arena.allocation().device;
    ensure!(
        owner.id == device.id
            && std::ptr::eq(owner.library, device.library)
            && arena.layout() == plan.layout()
            && plan.mtp_routed().is_none(),
        "GLM Flash pushed target differs from admitted rank"
    );
    let views = arena
        .layout()
        .views()
        .iter()
        .map(|(name, extent)| Ok((name.clone(), arena.view(name, extent.bytes())?)))
        .collect::<Result<_>>()?;
    // All transforms have committed. Binding allocates no mount scratch.
    bind_dense(
        plan,
        views,
        None,
        None,
        StagingStats {
            peak_transient_bytes: 0,
        },
    )
}

pub(crate) struct Group<'v> {
    view: &'v CheckpointView,
    attention: AttentionPlacement,
    specs: Vec<routed::Rank>,
    deliveries: Vec<RoutedDelivery<'v>>,
    sets: [RtxSet; 2],
    charges: Vec<p::Allocation>,
}

pub(crate) fn prepare<'v>(
    view: &'v CheckpointView,
    admitted: &AdmittedGlmf,
    ordinals: [i32; 2],
    package: &std::path::Path,
    plans: &[DenseRank<'_>],
    attention: AttentionPlacement,
) -> Result<Group<'v>> {
    let plans: &[DenseRank<'_>; 2] = plans.try_into()?;
    let (workspace, specs) = routed::prepare(admitted, &ordinals, package)?;
    ensure!(
        specs.len() == 2
            && admitted.working.spark_layers.is_empty()
            && admitted.solved.decisions.draft_home.is_none(),
        "unexpected GLM Flash push participants"
    );
    let mut expected = Price(view).dense(attention, plans)?;
    let mut deliveries = Vec::new();
    let mut sets = Vec::new();
    for (rank, spec) in specs.iter().enumerate() {
        let delivery = spec.delivery(
            view,
            ordinals[rank],
            package,
            &admitted.working.rtx_layers,
            workspace,
        )?;
        let layers = delivery.layers();
        let push = RoutedPush::new(&layers, 0)?;
        expected.extend(routed_charges(rank, &push, view)?);
        sets.push(delivery.set(push.tail_bytes(), push.pinned_bytes())?);
        deliveries.push(delivery);
    }
    let ledger = &admitted.solved.facts.allocations;
    ensure!(
        ledger.iter().filter(|a| a.group == GROUP).count() == expected.len()
            && expected.iter().all(|owner| ledger.contains(owner)),
        "GLM Flash receiver demand differs from admission"
    );
    let sets = sets
        .try_into()
        .map_err(|_| anyhow::anyhow!("missing GLM Flash TP2 expert set"))?;
    Ok(Group {
        view,
        attention,
        specs,
        deliveries,
        sets,
        charges: expected,
    })
}

impl Group<'_> {
    pub(crate) fn deliver<'d>(
        self,
        devices: &[Device<'d>],
        plans: &[DenseRank<'_>],
    ) -> Result<(Vec<Exl3Tp2<'d>>, Vec<DenseWeights<'d>>)> {
        let Self {
            view,
            attention,
            specs,
            deliveries,
            sets,
            charges,
        } = self;
        let devices: [Device<'d>; 2] = devices.try_into()?;
        let plans: &[DenseRank<'_>; 2] = plans.try_into()?;
        let ordinals = devices.map(|d| d.id);
        let mapping = p::CoordinatorDevices::new(&ordinals)?;
        planned(view, attention, plans, |contract, demand| {
            ensure!(
                dense_charges(demand)?.iter().all(|a| charges.contains(a)),
                "GLM Flash dense receivers changed after admission"
            );
            let layouts = plans.each_ref().map(|p| p.layout().clone());
            let budgets = [demand[0].staging.bytes()?, demand[1].staging.bytes()?];
            let owners = load_fitq2_alone(view, devices, layouts, contract, budgets, vec![sets])?;
            ensure!(owners.len() == 2, "missing GLM Flash push rank");
            let mut routed = Vec::new();
            let mut target = Vec::new();
            for (rank, (delivery, mut owner)) in deliveries.into_iter().zip(owners).enumerate() {
                ensure!(
                    owner.exact.is_none() && owner.routed.len() == 1,
                    "unexpected GLM Flash pushed owners"
                );
                target.push(adopt(&plans[rank], devices[rank], &owner.core)?);
                let ready = owner
                    .routed
                    .pop()
                    .context("missing GLM Flash expert arena")?;
                let weights = delivery.adopt(devices[rank], ready)?;
                routed.push(specs[rank].bind(weights, mapping, rank)?);
            }
            Ok((routed, target))
        })
    }
}
