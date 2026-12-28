//! The one group of the cards and the Sparks. All owners are checked before any card joins.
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
        dense: &[DenseHostDemand],
        routed: &[RoutedReceiver],
    ) -> Result<Vec<p::Allocation>> {
        ensure!(dense.len() == routed.len() && self.tower.is_none_or(|tower| tower.rank < dense.len()),
            "GLM Flash push receivers differ from the launch's cards");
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
            // The tower, on one card, starts after every target receiver has retired.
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
        routed: &[RoutedReceiver],
    ) -> Result<Vec<p::Allocation>> {
        self.charges(&host_demand(self.view, attention, plans)?, routed)
    }

    fn spark(&self, layers: &[&RoutedLayerStaging]) -> Result<u64> {
        let push = RoutedPush::new(layers, 0)?;
        Ok((push.spark_pinned_peak()? + push.tail_bytes() + push.coverage_bytes(self.view.snapshot())?).try_into()?)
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
    /// One per card, or none if the Sparks hold every expert layer.
    sets: Vec<RtxSet>,
    dense: Vec<DenseHostDemand>,
    tower: Option<Tower>,
    routed: Vec<RoutedReceiver>,
}

pub(crate) fn prepare<'v>(
    view: &'v CheckpointView,
    admitted: &AdmittedGlmf,
    ordinals: &[i32],
    package: &std::path::Path,
    plans: &[DenseRank<'_>],
    attention: AttentionPlacement,
) -> Result<Group<'v>> {
    ensure!(plans.len() == ordinals.len(), "GLM Flash push ranks differ from the launch's cards");
    let price = Price::new(view, admitted.encoder.as_slice())?;
    let dense = host_demand(view, attention, plans)?;
    let mut routed = Vec::new();
    let mut deliveries = Vec::new();
    let mut sets = Vec::new();
    let has_rtx = !admitted.working.rtx_layers.is_empty()
        || admitted
            .static_expert_cache
            .as_ref()
            .is_some_and(|c| !c.rtx_layers.is_empty());
    let (workspace, specs) = if !has_rtx { (None, Vec::new()) } else {
        let (workspace, specs) = routed::prepare(admitted, ordinals, package)?;
        (Some(workspace), specs)
    };
    for (rank, spec) in specs.iter().enumerate() {
        let ws = workspace.context("missing GLM Flash expert workspace")?;
        let delivery = if let Some(cache) = &admitted.static_expert_cache {
            spec.delivery_plans(view, ordinals[rank], package, cache.rtx_layers.clone(), ws)?
        } else {
            spec.delivery(view, ordinals[rank], package, &admitted.working.rtx_layers, ws)?
        };
        let cost = price.routed(&delivery.layers())?;
        sets.push(delivery.set(cost.tail, cost.pinned)?);
        routed.push(cost);
        deliveries.push(delivery);
    }
    if specs.is_empty() { routed = vec![RoutedReceiver::default(); plans.len()]; }
    let expected = price.charges(&dense, &routed)?;
    let ledger: Vec<_> = admitted
        .solved
        .facts
        .allocations
        .iter()
        .filter(|a| a.group == RECEIVER_GROUP)
        .collect();
    // An open split with the Sparks is charged for the most layers the cards may take. Without Sparks it is exact.
    let open = !admitted.working.spark_layers.is_empty();
    ensure!(
        (open || ledger.len() == expected.len()) && expected.iter().all(|owner| ledger.iter().any(|charged|
            charged.id == owner.id && charged.location == owner.location
                && if open { charged.bytes >= owner.bytes } else { charged.bytes == owner.bytes })),
        "GLM Flash receiver demand differs from admission"
    );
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

type Sparks = (crate::shared::placement::SparkAdmission, Vec<std::net::SocketAddr>);
/// The expert lanes, one per card or none, and the dense ranks.
type Delivered<'d> = (Vec<Exl3Tp2<'d>>, Vec<DenseWeights<'d>>);

impl Group<'_> {
    pub(crate) fn deliver<'d>(
        self,
        devices: &[Device<'d>],
        media: Records,
        plans: &[DenseRank<'_>],
        sparks: Option<Sparks>,
    ) -> Result<Delivered<'d>> {
        match devices {
            &[card] => self.deliver_to([card], media, plans.try_into()?, sparks),
            &[first, second] => self.deliver_to([first, second], media, plans.try_into()?, sparks),
            _ => anyhow::bail!("GLM Flash pushes to one or two cards, not {}", devices.len()),
        }
    }

    fn deliver_to<'d, const N: usize>(
        self,
        devices: [Device<'d>; N],
        media: Records,
        plans: &[DenseRank<'_>; N],
        sparks: Option<Sparks>,
    ) -> Result<Delivered<'d>> {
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
        let ordinals = devices.map(|d| d.id);
        let mapping = p::CoordinatorDevices::new(&ordinals)?;
        planned(view, attention, plans, |contract, demand| {
            ensure!(
                demand[..] == dense[..] && deliveries.len() == sets.len(),
                "GLM Flash dense receivers changed after admission"
            );
            for (rank, delivery) in deliveries.iter().enumerate() {
                ensure!(
                    (Price { view, tower }).routed(&delivery.layers())? == routed[rank],
                    "GLM Flash routed receiver {rank} changed after admission"
                );
            }
            let layouts = plans.each_ref().map(|p| p.layout().clone());
            let mut budgets = [0; N];
            for (budget, demand) in budgets.iter_mut().zip(&demand) { *budget = demand.staging.bytes()?; }
            Tower::validate(tower, &devices, &media)?;
            let sets: Vec<[RtxSet; N]> = if sets.is_empty() { Vec::new() } else {
                vec![sets.try_into().map_err(|_| anyhow::anyhow!("a GLM Flash card has no expert set"))?]
            };
            let count = sets.len();
            let owners = match sparks {
                Some((admission, peers)) => admission.load_fitq2_core_routed(&peers, devices, layouts, Some(contract), None,
                    budgets, sets, cuteafd_loader_placement::formats::fitq2::ExpertTileOrder::InputMajor)?,
                None => load_fitq2_alone(view, devices, layouts, contract, budgets, sets)?,
            };
            ensure!(owners.len() == N, "missing GLM Flash push rank");
            if let Some(tower) = tower {
                tower.land(view, devices[tower.rank], media)?;
            }
            let mut routed = Vec::new();
            let mut target = Vec::new();
            let mut deliveries = deliveries.into_iter();
            for (rank, mut owner) in owners.into_iter().enumerate() {
                ensure!(
                    owner.exact.is_none() && owner.routed.len() == count,
                    "unexpected GLM Flash pushed owners"
                );
                target.push(adopt(&plans[rank], devices[rank], &owner.core)?);
                let Some(delivery) = deliveries.next() else { continue };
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
        devices: &[Device<'_>],
        package: &std::path::Path,
        plans: &[DenseRank<'_>],
        spec: &crate::shared::vision::TowerSpec,
    ) -> Result<()> {
        let tower = self.tower.context("missing RTX tower")?;
        let last = devices.last().context("no card")?;
        assert_eq!(tower.rank, devices.len() - 1);
        let records = crate::shared::vision::push::tests::vision_records(last.id, spec)?;
        Tower::validate(Some(tower), devices, &records)?;
        assert!(Tower::validate(None, devices, &records).is_err());
        assert!(Tower::validate(Some(tower), devices, &Records::default()).is_err());
        let others: Vec<_> = devices.iter().map(|device| Device { id: device.id ^ 1, ..*device }).collect();
        assert!(Tower::validate(Some(tower), &others, &records).is_err());
        let layout = crate::shared::experts::rtx::dense::RankLayout::new(
            records.operands,
            records.steps,
            last.id,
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
            &devices.iter().map(|d| d.id).collect::<Vec<_>>(),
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
            .deliver(devices, Records::default(), plans, None)
            .err()
            .context("accepted changed dense demand")?;
        ensure!(
            err.to_string().contains("dense receivers changed"),
            "{err:#}"
        );
        Ok(())
    }
}
