//! Required-push admission and adoption for a mixed TP2 launch.
//! Keep disconnected from startup until the Spark worker accepts GLM-5.4.
use super::*;
use crate::families::glm54::weights::push::Group;
use crate::shared::{
    experts::rtx::exl3::{Exl3Tp2, Exl3Tp2Weights},
    memory::push_fitq2::{RoutedPush, RtxSet},
};
use cuteafd_core::memory_layout::Category;
use cuteafd_ffi::push_ring::{DEFAULT_SLOT_BYTES, DEFAULT_SLOTS};
use cuteafd_loader_placement::placement::planner::{Allocation, Lifetime, Location, Phase};

struct Transfer {
    dense: [usize; 2],
    sets: Vec<[RtxSet; 2]>,
    cards: Vec<experts::CardExperts>,
}

// Each card has exactly one committed set for all its physical layers,
// or none when the entire routed bank lives on Sparks.
fn routed_target<'a>(
    rank: usize,
    layers: &[usize],
    cards: &'a [experts::CardExperts],
    owners: usize,
) -> Result<Option<&'a experts::CardExperts>> {
    ensure!(
        rank < 2
            && cards.len() == if layers.is_empty() { 0 } else { 2 }
            && owners == usize::from(!layers.is_empty()),
        "GLM-5.4 rank {rank} received {owners} routed arenas for {} physical layers and {} checked cards",
        layers.len(),
        cards.len()
    );
    let card = cards.get(rank);
    if let Some(card) = card {
        ensure!(
            card.check.rank == rank
                && card.check.layer_ids == layers
                && card
                    .layers
                    .iter()
                    .map(|(id, _)| *id)
                    .eq(layers.iter().copied()),
            "GLM-5.4 routed rank {rank} differs from the admitted layer set"
        );
    }
    Ok(card)
}

impl Planned {
    // Replay the solver with both concurrent receivers in place of the mount reader.
    // A different placement would invalidate the physical layers just preflighted.
    fn admit_transfer(&mut self, ids: [i32; 2]) -> Result<Transfer> {
        let launch = &self.launch;
        let dense = Group::new(launch)?.demand()?;
        let layers = self.on_cards();
        let cards = experts::check_cards(
            &launch.view,
            &launch.bank,
            &layers,
            &ids,
            &self.budgets("rtx", 2)?,
        )?;
        let mut inputs = self.inputs.clone();
        inputs.weight_load.clear();
        let mut charge = |rank, name, location, bytes: usize| {
            if bytes > 0 {
                inputs.weight_load.push(Allocation::buffer(
                    format!("glm54.push.{rank}.{name}"),
                    location,
                    bytes as u64,
                    Lifetime {
                        first: Phase::Load,
                        last: Phase::Load,
                    },
                    Category::Staging,
                    "GLM-5.4 FITQ group receiver",
                ));
            }
        };
        for (rank, demand) in dense.iter().enumerate() {
            charge(
                rank,
                "ring",
                Location::PINNED,
                DEFAULT_SLOTS * DEFAULT_SLOT_BYTES,
            );
            charge(
                rank,
                "transform",
                Location::PINNED,
                demand.staging.staging_bytes,
            );
            charge(rank, "tables", Location::HOST, demand.staging.table_bytes);
        }
        let mut set = |rank: usize, card: &experts::CardExperts| -> Result<RtxSet> {
            card.check
                .verify_mount(rank, launch.bank.rows, routed::PROGRAMS, &layers)?;
            let plans = card.layers.iter().map(|(_, p)| p).collect::<Vec<_>>();
            let push = RoutedPush::new(&plans, 0)?;
            charge(rank, "routed_tail", Location::HOST, push.tail_bytes());
            charge(
                rank,
                "routed_transform",
                Location::PINNED,
                push.pinned_bytes(),
            );
            RtxSet::new(
                launch.view.snapshot(),
                plans.iter().copied().cloned().collect(),
                card.check.arena_bytes,
                push.tail_bytes(),
                push.pinned_bytes(),
            )
        };
        let sets = match cards.as_slice() {
            [] if layers.is_empty() => vec![],
            [a, b] => vec![[set(0, a)?, set(1, b)?]],
            _ => anyhow::bail!("GLM-5.4 requires both routed ranks"),
        };
        let dense = [dense[0].staging.bytes()?, dense[1].staging.bytes()?];
        let prior = &self.admitted.solved;
        let admitted = inputs.admit(prior.request.clone())?;
        ensure!(
            admitted.solved.decisions == prior.decisions
                && admitted.solved.pool_tokens == prior.pool_tokens,
            "GLM-5.4 push staging changed placement"
        );
        self.inputs = inputs;
        self.admitted = admitted;
        Ok(Transfer { dense, sets, cards })
    }

    #[allow(dead_code)]
    fn push_engine<'d>(
        &mut self,
        programs: &'d cuteafd_ffi::programs::Programs<'d>,
        devices: [Device<'d>; 2],
        peers: &[std::net::SocketAddr],
    ) -> Result<(Engine<'d>, Vec<Option<Exl3Tp2<'d>>>)> {
        let working = SparkWorkingSet {
            rtx_layers: self.on_cards(),
            spark_layers: self.on_sparks(),
            spark_ranks: peers.len(),
            prefill_lanes: 1,
        };
        ensure!(
            !working.spark_layers.is_empty(),
            "GLM-5.4 group needs active Sparks"
        );
        let Transfer { dense, sets, cards } = self.admit_transfer(devices.map(|d| d.id))?;
        let launch = &self.launch;
        let admission = experts::admit_sparks(
            &launch.view,
            &launch.bank,
            &working,
            self.spark_model()?,
            &self.budgets("spark", peers.len())?,
        )?;
        let delivered = Group::new(launch)?.deliver(admission, peers, devices, dense, sets)?;
        let mut mounted = Vec::new();
        let mut ranks = delivered.into_iter();
        let engine = Engine::open_with(
            programs,
            &devices,
            launch,
            self.pages()?,
            self.taps(),
            |rank, device, _| {
                let delivered = ranks.next().context("missing GLM-5.4 rank")?;
                let target =
                    routed_target(rank, &working.rtx_layers, &cards, delivered.routed.len())?;
                mounted.push(if let Some(card) = target {
                    let owner = delivered
                        .routed
                        .into_iter()
                        .next()
                        .context("missing GLM-5.4 routed arena")?;
                    ensure!(
                        owner.device().id == device.id
                            && std::ptr::eq(owner.device().library, device.library),
                        "GLM-5.4 routed arena for rank {rank} belongs to another device"
                    );
                    Some(
                        Exl3Tp2Weights::adopt_fitq2(
                            device,
                            routed::GEOMETRY,
                            &launch.view,
                            &card.check,
                            &card.layers,
                            owner,
                        )?
                        .execution()?,
                    )
                } else {
                    None
                });
                Ok(delivered.weights)
            },
        )?;
        Ok((engine, mounted))
    }
}

#[test]
fn group_charges_both_receivers_during_load() -> Result<()> {
    use crate::families::glm54::fixture_tests::Deployment;
    use crate::shared::experts::rtx::exl3::fitq2::fixture::write_slot_programs;
    use cuteafd_loader_placement::formats::fitq2::Fitq2RoutedPrograms;
    use cuteafd_loader_plan::plan::MediaMode;
    use rustix::fs::{XattrFlags, setxattr};
    let mut deployment = Deployment::new(2, MediaMode::Off)?;
    let planned = &mut deployment.planned;
    let snapshot = planned.launch.view.snapshot();
    setxattr(
        snapshot,
        "user.sparknest.cluster",
        br#"{"me":"test"}"#,
        XattrFlags::empty(),
    )?;
    setxattr(
        snapshot.join("model.safetensors"),
        "user.sparknest.hosts",
        br#"["test"]"#,
        XattrFlags::empty(),
    )?;
    let bank = &planned.launch.bank;
    let Fitq2RoutedPrograms::Slots(slots) = bank.routed else {
        unreachable!()
    };
    write_slot_programs(
        &bank.card_dir(),
        routed::GEOMETRY,
        2,
        slots.class,
        bank.tile_order,
        routed::PROGRAMS,
        false,
        bank.rows,
    )?;
    let original = planned.inputs.clone();
    let prior = planned.admitted.clone();
    let transfer = planned.admit_transfer([0, 1])?;
    assert_eq!(transfer.sets.len(), 1);
    let layers = planned.on_cards();
    for rank in 0..2 {
        assert!(routed_target(rank, &[], &[], 0)?.is_none());
        assert!(routed_target(rank, &[], &[], 1).is_err());
        assert!(routed_target(rank, &layers, &transfer.cards, 1)?.is_some());
        assert!(routed_target(rank, &layers, &transfer.cards, 0).is_err());
        assert!(routed_target(rank, &layers, &transfer.cards, 2).is_err());
        assert!(routed_target(rank, &layers, &transfer.cards[..1], 1).is_err());
        assert!(routed_target(rank, &layers[1..], &transfer.cards, 1).is_err());
    }
    let swapped = [transfer.cards[1].clone(), transfer.cards[0].clone()];
    assert!(routed_target(0, &layers, &swapped, 1).is_err());
    let load = &planned.inputs.weight_load;
    for rank in 0..2 {
        let bytes = |name| {
            load.iter()
                .find(|a| a.id == format!("glm54.push.{rank}.{name}"))
                .unwrap()
                .bytes as usize
        };
        assert_eq!(bytes("ring"), DEFAULT_SLOTS * DEFAULT_SLOT_BYTES);
        assert_eq!(bytes("tables") + bytes("transform"), transfer.dense[rank]);
        assert!(bytes("routed_tail") > 0 && bytes("routed_transform") > 0);
    }
    let mut constrained = original;
    let budget = constrained
        .budgets
        .iter_mut()
        .find(|b| b.locations.contains(&Location::HOST))
        .unwrap();
    let remaining = |plan: &Admitted| plan.solved.remaining(&budget.id, Phase::Load).unwrap();
    let total = |owners: &[Allocation]| owners.iter().map(|o| o.bytes).sum::<u64>();
    assert_eq!(
        remaining(&prior) + total(&constrained.weight_load),
        remaining(&planned.admitted) + total(load)
    );
    // One byte short at load. The failed replay must not publish the new owners.
    budget.headroom += remaining(&planned.admitted) + 1;
    planned.inputs = constrained;
    planned.admitted = prior;
    assert!(planned.admit_transfer([0, 1]).is_err());
    assert!(
        planned
            .inputs
            .weight_load
            .iter()
            .all(|o| o.id.starts_with("glm54.mount."))
    );
    Ok(())
}
