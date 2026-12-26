//! The complete local TP2 group. All owners are checked before any card joins.
use super::*;
use crate::shared::{
    experts::rtx::{
        exl3::{Exl3Tp2, glmf_fitq2::RoutedDelivery},
        push::{load_fitq2_alone, ring_bytes},
    },
    memory::push_fitq2::{RoutedPush, RtxSet},
};
use cuteafd_loader_glm5_flash::placement::families::glm5_flash::admission::fitq2::{
    DenseReceiver, PushPricing, RECEIVER_GROUP, RoutedReceiver, receiver_charges,
};
use cuteafd_loader_placement::{formats::fitq2::RoutedLayerStaging, placement::planner as p};

pub(crate) struct Price<'v>(pub(crate) &'v CheckpointView);

fn dense_cost(demand: [DenseHostDemand; 2]) -> Result<[DenseReceiver; 2]> {
    let ring = ring_bytes()?;
    Ok(demand.map(|d| DenseReceiver {
        ring,
        pinned: d.staging.staging_bytes,
        tables: d.staging.table_bytes,
    }))
}

impl PushPricing for Price<'_> {
    fn dense(
        &self,
        attention: AttentionPlacement,
        plans: &[DenseRank<'_>],
    ) -> Result<[DenseReceiver; 2]> {
        planned(self.0, attention, plans.try_into()?, |_, demand| {
            dense_cost(demand)
        })
    }

    fn routed(&self, layers: &[&RoutedLayerStaging]) -> Result<RoutedReceiver> {
        let push = RoutedPush::new(layers, 0)?;
        Ok(RoutedReceiver {
            tail: push.tail_bytes(),
            coverage: push.coverage_bytes(self.0.snapshot())?,
            pinned: push.pinned_bytes(),
        })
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
    dense: [DenseReceiver; 2],
    routed: [RoutedReceiver; 2],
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
    let dense = Price(view).dense(attention, plans)?;
    let mut routed = Vec::new();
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
        let cost = Price(view).routed(&delivery.layers())?;
        sets.push(delivery.set(cost.tail, cost.pinned)?);
        routed.push(cost);
        deliveries.push(delivery);
    }
    let routed = routed
        .try_into()
        .map_err(|_| anyhow::anyhow!("missing GLM Flash routed demand"))?;
    let mut expected = receiver_charges(&dense, &routed);
    let mut ledger: Vec<_> = admitted
        .solved
        .facts
        .allocations
        .iter()
        .filter(|a| a.group == RECEIVER_GROUP)
        .cloned()
        .collect();
    for owners in [&mut ledger, &mut expected] {
        owners.sort_unstable_by(|a, b| a.id.cmp(&b.id));
    }
    ensure!(
        ledger == expected,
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
        dense,
        routed,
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
            dense,
            routed,
        } = self;
        let devices: [Device<'d>; 2] = devices.try_into()?;
        let plans: &[DenseRank<'_>; 2] = plans.try_into()?;
        let ordinals = devices.map(|d| d.id);
        let mapping = p::CoordinatorDevices::new(&ordinals)?;
        planned(view, attention, plans, |contract, demand| {
            ensure!(
                dense_cost(demand)? == dense && deliveries.len() == routed.len(),
                "GLM Flash dense receivers changed after admission"
            );
            for (rank, delivery) in deliveries.iter().enumerate() {
                ensure!(
                    Price(view).routed(&delivery.layers())? == routed[rank],
                    "GLM Flash routed receiver {rank} changed after admission"
                );
            }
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
