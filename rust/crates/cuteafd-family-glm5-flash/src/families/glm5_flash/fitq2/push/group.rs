//! The complete local TP2 group. All owners are checked before any card joins.
use super::*;
use crate::shared::{
    experts::rtx::{
        dense::Records,
        exl3::{Exl3Tp2, glmf_fitq2::RoutedDelivery},
        push::load_fitq2_alone,
    },
    memory::push_fitq2::{RoutedPush, RtxSet},
};
use cuteafd_loader_glm5_flash::placement::families::glm5_flash::admission::fitq2::{
    self as admission, PushPricing, RoutedReceiver,
};
use cuteafd_loader_placement::{formats::fitq2::RoutedLayerStaging, placement::planner as p};

use cuteafd_core::memory_layout::Category;
use cuteafd_loader_plan::plan::encoder::EncoderPlacement;

mod tower;
use tower::Tower;

const RECEIVER_GROUP: &str = "GLM Flash FITQ push receiver";

pub(crate) struct Price<'v> {
    view: &'v CheckpointView,
    tower: Option<Tower>,
}

impl<'v> Price<'v> {
    pub(crate) fn new(view: &'v CheckpointView, encoders: &[EncoderPlacement]) -> Result<Self> {
        Ok(Self {
            view,
            tower: Tower::plan(view, encoders)?,
        })
    }

    fn charges(
        &self,
        dense: &[DenseHostDemand; 2],
        routed: &[RoutedReceiver; 2],
    ) -> Result<Vec<p::Allocation>> {
        let mut owners = Vec::new();
        let mut charge = |rank, name: &str, location, bytes: usize| {
            if bytes > 0 {
                owners.push(p::Allocation::buffer(
                    format!("glmf.fitq2.push.{rank}.{name}"),
                    location,
                    bytes as u64,
                    p::Lifetime {
                        first: p::Phase::Load,
                        last: p::Phase::Load,
                    },
                    Category::Staging,
                    RECEIVER_GROUP,
                ));
            }
        };
        let mut total = 0usize;
        for (rank, (d, r)) in dense.iter().zip(routed).enumerate() {
            let pinned = d.coordinator_pinned_peak(r.pinned)?;
            charge(rank, "pinned_peak", p::Location::PINNED, pinned);
            charge(rank, "tables", p::Location::HOST, d.staging.table_bytes);
            charge(rank, "routed_tail", p::Location::HOST, r.tail);
            charge(rank, "routed_coverage", p::Location::HOST, r.coverage);
            for bytes in [pinned, d.staging.table_bytes, r.tail, r.coverage] {
                total = total
                    .checked_add(bytes)
                    .context("GLM Flash receiver charge overflow")?;
            }
        }
        if let Some(tower) = self.tower {
            // The single-card tower starts after both target receivers retire.
            charge(
                tower.rank,
                "tower_extra",
                p::Location::PINNED,
                tower.host_bytes()?.saturating_sub(total),
            );
        }
        Ok(owners)
    }
}

/// Installs [`Price`] for `cuteafd plan`, once per process.
pub fn register_push_pricer() {
    admission::register_push_pricer(|view, encoders| Ok(Box::new(Price::new(view, encoders)?)));
}

impl PushPricing for Price<'_> {
    fn receivers(
        &self,
        attention: AttentionPlacement,
        plans: &[DenseRank<'_>],
        routed: &[RoutedReceiver; 2],
    ) -> Result<Vec<p::Allocation>> {
        planned(self.view, attention, plans.try_into()?, |_, demand| {
            self.charges(&demand, routed)
        })
    }

    fn routed(&self, layers: &[&RoutedLayerStaging]) -> Result<RoutedReceiver> {
        let push = RoutedPush::new(layers, 0)?;
        Ok(RoutedReceiver {
            tail: push.tail_bytes(),
            coverage: push.coverage_bytes(self.view.snapshot())?,
            pinned: push.pinned_bytes(),
        })
    }
}

pub(super) fn adopt<'d>(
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
    dense: [DenseHostDemand; 2],
    tower: Option<Tower>,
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
        specs.len() == 2 && admitted.working.spark_layers.is_empty(),
        "GLM Flash FITQ push loading takes two cards, without Sparks"
    );
    let price = Price::new(view, admitted.encoder.as_slice())?;
    let dense = planned(view, attention, plans, |_, d| Ok(d))?;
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
        let cost = price.routed(&delivery.layers())?;
        sets.push(delivery.set(cost.tail, cost.pinned)?);
        routed.push(cost);
        deliveries.push(delivery);
    }
    let routed = routed
        .try_into()
        .map_err(|_| anyhow::anyhow!("missing GLM Flash routed demand"))?;
    let mut expected = price.charges(&dense, &routed)?;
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
        tower: price.tower,
        routed,
    })
}

impl Group<'_> {
    pub(crate) fn deliver<'d>(
        self,
        devices: &[Device<'d>],
        media: Records,
        plans: &[DenseRank<'_>],
    ) -> Result<(Vec<Exl3Tp2<'d>>, Vec<DenseWeights<'d>>)> {
        let Self {
            view,
            attention,
            specs,
            deliveries,
            sets,
            dense,
            tower,
            routed,
        } = self;
        let devices: [Device<'d>; 2] = devices.try_into()?;
        let plans: &[DenseRank<'_>; 2] = plans.try_into()?;
        let ordinals = devices.map(|d| d.id);
        let mapping = p::CoordinatorDevices::new(&ordinals)?;
        planned(view, attention, plans, |contract, demand| {
            ensure!(
                demand == dense && deliveries.len() == routed.len(),
                "GLM Flash dense receivers changed after admission"
            );
            for (rank, delivery) in deliveries.iter().enumerate() {
                ensure!(
                    (Price { view, tower }).routed(&delivery.layers())? == routed[rank],
                    "GLM Flash routed receiver {rank} changed after admission"
                );
            }
            let layouts = plans.each_ref().map(|p| p.layout().clone());
            let budgets = [demand[0].staging.bytes()?, demand[1].staging.bytes()?];
            Tower::validate(tower, &devices, &media)?;
            let owners = load_fitq2_alone(view, devices, layouts, contract, budgets, vec![sets])?;
            ensure!(owners.len() == 2, "missing GLM Flash push rank");
            if let Some(tower) = tower {
                tower.land(view, devices[tower.rank], media)?;
            }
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

#[cfg(test)]
impl Group<'_> {
    pub(crate) fn check_refusals(
        mut self,
        admitted: &mut AdmittedGlmf,
        devices: &[Device<'_>; 2],
        package: &std::path::Path,
        plans: &[DenseRank<'_>],
        spec: &crate::shared::vision::TowerSpec,
    ) -> Result<()> {
        let tower = self.tower.context("missing RTX tower")?;
        assert_eq!(tower.rank, 1);
        let records = crate::shared::vision::push::tests::vision_records(devices[1].id, spec)?;
        Tower::validate(Some(tower), devices, &records)?;
        assert!(Tower::validate(None, devices, &records).is_err());
        assert!(Tower::validate(Some(tower), devices, &Records::default()).is_err());
        assert!(Tower::validate(Some(tower), &[devices[1], devices[0]], &records).is_err());
        let layout = crate::shared::experts::rtx::dense::RankLayout::new(
            records.operands,
            records.steps,
            devices[1].id,
        )?;
        assert_eq!(layout.host_staging, tower.staging);
        assert_eq!(
            tower.host_bytes()?,
            crate::shared::experts::rtx::push::ring_bytes()? + layout.host_staging.bytes()?
        );

        let ledger = &mut admitted.solved.facts.allocations;
        let idx = ledger
            .iter()
            .position(|a| a.id == "glmf.fitq2.push.0.tables")
            .context("table charge")?;
        ledger[idx].bytes -= 1;
        let err = prepare(
            self.view,
            admitted,
            devices.map(|d| d.id),
            package,
            plans,
            self.attention,
        )
        .err()
        .context("accepted an underpriced group")?;
        ensure!(
            err.to_string().contains("receiver demand differs"),
            "{err:#}"
        );
        admitted.solved.facts.allocations[idx].bytes += 1;

        // The delivery demand would shrink by one byte relative to the recorded plan.
        self.dense[0].staging.table_bytes += 1;
        let err = self
            .deliver(devices, Records::default(), plans)
            .err()
            .context("accepted changed dense demand")?;
        ensure!(
            err.to_string().contains("dense receivers changed"),
            "{err:#}"
        );
        Ok(())
    }
}
