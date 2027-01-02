//! Required-push admission and adoption for a mixed RTX and Spark launch.
use crate::shared::experts::rtx::push::fitq2_group::{Fitq2Group, Peers};
use super::*;
use crate::families::glm54::weights::push::Group;
use crate::shared::{
    experts::rtx::exl3::{Exl3Tp2, Exl3Tp2Weights},
    memory::push_fitq2::{RoutedPush, RtxSet},
    vision::TowerSpec,
};
use cuteafd_core::memory_layout::Category;
use cuteafd_ffi::push_ring::{DEFAULT_SLOT_BYTES, DEFAULT_SLOTS};
#[cfg(test)]
use cuteafd_loader_glm54::families::glm54::placement::spark_location;
use cuteafd_loader_io::media::GLM54_MAX_IMAGE_TOKENS;
use cuteafd_loader_placement::placement::planner::{Allocation, Lifetime, Location, Phase};
use cuteafd_loader_plan::plan::encoder::{EncoderKind, EncoderPlacement};

pub(super) enum Transfer {
    Single(Receivers<1>),
    Pair(Receivers<2>),
}

pub(in crate::families::glm54) struct Receivers<const N: usize> {
    dense: [usize; N],
    sets: Vec<[RtxSet; N]>,
    cards: Vec<experts::CardExperts>,
}

// Each card has exactly one committed set for all its physical layers,
// or none when the entire routed bank lives on Sparks.
fn routed_target<'a, const N: usize>(
    rank: usize,
    layers: &[usize],
    cards: &'a [experts::CardExperts],
    owners: usize,
) -> Result<Option<&'a experts::CardExperts>> {
    ensure!(
        rank < N
            && cards.len() == if layers.is_empty() { 0 } else { N }
            && owners == usize::from(!layers.is_empty()),
        "GLM-5.4 rank {rank} received {owners} routed arenas for {} physical layers and {} checked cards",
        layers.len(),
        cards.len()
    );
    let card = cards.get(rank);
    if let Some(card) = card {
        ensure!(
            card.check.tp == N
                && card.check.rank == rank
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

pub fn register_push_planner() {
    static REGISTER: std::sync::Once = std::sync::Once::new();
    REGISTER.call_once(|| {
        admission::register_push_planner(|launch, inputs, prior| {
            let mut layers = if let Some(cache) = &prior.partial_expert_cache {
                cache.rtx_layers.iter().map(|(id, _)| *id).collect()
            } else {
                inputs.routed[..prior.placement.onboard_layers].to_vec()
            };
            layers.sort_unstable();
            match launch.shape.gpus {
                1 => Ok(price::<1>(launch, inputs, prior, &layers, None)?.admitted),
                2 => Ok(price::<2>(launch, inputs, prior, &layers, None)?.admitted),
                _ => anyhow::bail!("GLM-5.4 push requires one or two coordinator ranks"),
            }
        });
    });
}

struct Priced<const N: usize> {
    inputs: Glm54Inputs,
    admitted: Admitted,
    dense: [usize; N],
    sets: Vec<[RtxSet; N]>,
}

// The planner uses only the checkpoint headers and file metadata. Runtime
// already checked the physical layers against installed slot programs and
// retains the corresponding delivery sets.
fn price<const N: usize>(
    launch: &Launch,
    original: &Glm54Inputs,
    prior: &Admitted,
    layers: &[usize],
    cards: Option<&[experts::CardExperts]>,
) -> Result<Priced<N>> {
    let dense = Group::<N>::new(launch)?.demand()?;
    let mut inputs = original.clone();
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

    let mut ranks = Vec::new();
    let mut bytes = [0; N];
    let workspace_rows = prior
        .partial_expert_cache
        .as_ref()
        .map_or(launch.bank.rows, |cache| cache.workspace_rows);
    for (rank, demand) in dense.iter().enumerate() {
        let mut routed_pinned = 0;
        if !layers.is_empty() {
            let staged;
            let card = cards
                .map(|cards| cards.get(rank).context("missing routed rank"))
                .transpose()?;
            let entries = if let Some(card) = card {
                card.check
                    .verify_mount(rank, workspace_rows, routed::PROGRAMS, layers)?;
                &card.layers
            } else if let Some(cache) = prior.partial_expert_cache.as_ref().filter(|_| rank == 0) {
                &cache.rtx_layers
            } else {
                staged = launch.bank.card_layers(&launch.view, rank, layers)?;
                &staged
            };
            let plans = entries.iter().map(|(_, p)| p).collect::<Vec<_>>();
            let push = RoutedPush::new(&plans, 0)?;
            charge(rank, "routed_tail", Location::HOST, push.tail_bytes());
            charge(
                rank,
                "routed_coverage",
                Location::HOST,
                push.coverage_bytes(launch.view.snapshot())?,
            );
            routed_pinned = push.pinned_bytes();
            if let Some(card) = card {
                ranks.push(RtxSet::new(
                    launch.view.snapshot(),
                    plans.iter().copied().cloned().collect(),
                    card.check.arena_bytes,
                    push.tail_bytes(),
                    routed_pinned,
                )?);
            }
        }
        charge(
            rank,
            "pinned_peak",
            Location::PINNED,
            demand.coordinator_pinned_peak(routed_pinned)?,
        );
        charge(rank, "tables", Location::HOST, demand.staging.table_bytes);
        bytes[rank] = demand.staging.bytes()?;
    }
    let sets = if ranks.is_empty() {
        vec![]
    } else {
        vec![
            ranks
                .try_into()
                .map_err(|_| anyhow::anyhow!("GLM-5.4 missing routed rank"))?,
        ]
    };
    // An RTX vision tower lands in its own push group before the engine's weights, so charge the
    // peak of the two groups and drop mounted host Bf16Rows decode on the coordinator. Spark vision
    // replicas decode from their own mounted snapshot and keep their Spark-side decode charge.
    if let Some(vision) = &mut inputs.vision {
        if matches!(
            vision.admitted(&prior.solved),
            Some(EncoderPlacement { kind: EncoderKind::Rtx { .. }, .. })
        ) {
            let payload = TowerSpec::glm54_view(&launch.view, GLM54_MAX_IMAGE_TOKENS)
                .context("GLM-5.4's plan has the vision tower on a card, and its push could not be opened")?
                .push_host_staging()
                .context("GLM-5.4's plan has the vision tower on a card, and its push could not be priced")?
                .bytes()?;
            let tower = (DEFAULT_SLOTS * DEFAULT_SLOT_BYTES)
                .checked_mul(N)
                .and_then(|rings| rings.checked_add(payload))
                .context("GLM-5.4 tower push staging overflow")? as u64;
            let engine = inputs
                .weight_load
                .iter()
                .filter(|owner| [Location::HOST, Location::PINNED].contains(&owner.location))
                .map(|owner| owner.bytes)
                .sum::<u64>();
            if tower > engine {
                inputs.weight_load.push(Allocation::buffer(
                    "glm54.push.tower",
                    Location::PINNED,
                    tower - engine,
                    Lifetime {
                        first: Phase::Load,
                        last: Phase::Load,
                    },
                    Category::Staging,
                    "what the vision tower's push takes beyond the engine's",
                ));
            }
            vision.rtx_mount_decode = false;
        }
    }
    let mut admitted = inputs.admit(prior.solved.request.clone()).context(
        "GLM-5.4 push staging does not fit. Check Spark capacity, free host memory or reduce HOST_CACHE_BYTES",
    )?;
    check_placement(prior, &admitted)?;
    admitted.partial_expert_cache = prior.partial_expert_cache.clone();
    admitted.partial_cache_fallback = prior.partial_cache_fallback.clone();

    Ok(Priced {
        inputs,
        admitted,
        dense: bytes,
        sets,
    })
}

fn check_placement(prior: &Admitted, admitted: &Admitted) -> Result<()> {
    ensure!(
        admitted.solved.decisions == prior.solved.decisions
            && admitted.solved.pool_tokens == prior.solved.pool_tokens,
        "GLM-5.4 push staging changed placement (RTX expert layers {} -> {}, encoder {:?} -> {:?}, pool tokens {} -> {}). \
         Check Spark capacity, free host memory or reduce HOST_CACHE_BYTES, then rerun the plan before loading",
        prior.placement.onboard_layers,
        admitted.placement.onboard_layers,
        prior.solved.decisions.encoder,
        admitted.solved.decisions.encoder,
        prior.solved.pool_tokens,
        admitted.solved.pool_tokens
    );
    Ok(())
}

impl Planned {
    // Replay the solver with the selected receivers in place of the mount reader.
    // A different placement would invalidate the physical layers just preflighted.
    pub(in crate::families::glm54) fn admit_transfer<const N: usize>(&mut self, ids: [i32; N]) -> Result<Receivers<N>> {
        let launch = &self.launch;
        let (layers, cards) = if let Some(cache) = &self.admitted.partial_expert_cache {
            ensure!(N == 1, "GLM-5.4 partial expert cache push requires 1 coordinator GPU");
            let layers: Vec<usize> = cache.rtx_layers.iter().map(|(id, _)| *id).collect();
            let card = experts::check_card_partial(
                &launch.view,
                &launch.bank,
                cache,
                ids[0],
                self.budgets("rtx", 1)?[0],
            )?;
            (layers, vec![card])
        } else {
            let layers = self.on_cards();
            let cards = experts::check_cards(
                &launch.view,
                &launch.bank,
                &layers,
                &ids,
                &self.budgets("rtx", N)?,
            )?;
            (layers, cards)
        };

        let Priced {
            inputs,
            admitted,
            dense,
            sets,
        } = price::<N>(launch, &self.inputs, &self.admitted, &layers, Some(&cards))?;
        self.inputs = inputs;
        self.admitted = admitted;
        Ok(Receivers { dense, sets, cards })
    }

    pub(super) fn push_engine<'d, const N: usize>(
        &self,
        transfer: Receivers<N>,
        admission: crate::shared::placement::SparkAdmission,
        programs: &'d cuteafd_ffi::programs::Programs<'d>,
        devices: [Device<'d>; N],
        peers: &[std::net::SocketAddr],
    ) -> Result<(Engine<'d>, Vec<Option<Exl3Tp2<'d>>>)> {
        let layers = if let Some(cache) = &self.admitted.partial_expert_cache {
            cache.rtx_layers.iter().map(|(id, _)| *id).collect()
        } else {
            self.on_cards()
        };
        let Receivers { dense, sets, cards } = transfer;
        let launch = &self.launch;
        let peers = Peers::Sparks { admission, peers, tile_order: launch.bank.tile_order };
        let delivered = Group::<N>::new(launch)?.deliver(peers, devices, dense, sets)?;
        let mut mounted = Vec::new();
        let mut ranks = delivered.into_iter();
        let engine = Engine::open_with_loader(
            programs,
            &devices,
            launch,
            self.pages()?,
            self.taps(),
            self.inputs.dmabuf_kv,
            |rank, device, _| {
                let delivered = ranks.next().context("missing GLM-5.4 rank")?;
                let target = routed_target::<N>(rank, &layers, &cards, delivered.routed.len())?;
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
        Ok((self.provision_record_scratch(engine)?, mounted))
    }
}

#[cfg(test)]
fn install_group(planned: &mut Planned) -> Result<Admitted> {
    static REGISTER: std::sync::Once = std::sync::Once::new();
    REGISTER.call_once(register_push_planner);
    let mounted =
        admission::plan_transfer(&planned.launch, &planned.inputs, planned.admitted.clone())?;

    use crate::shared::experts::rtx::exl3::fitq2::fixture::write_slot_programs;
    use rustix::fs::{XattrFlags, setxattr};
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
    // The fixture became a push snapshot after the mounted plan was built.
    crate::shared::memory::push_fitq2::register_spark_receiver();
    let held = mounted.placement.onboard_layers;
    let before = planned.inputs.spark_experts[held].clone();
    planned.inputs.spark_experts = planned.launch.spark_charges()?;
    let forecast = admission::plan_transfer(&planned.launch, &planned.inputs, mounted.clone())?;
    for rank in 0..planned.inputs.sparks {
        let staged =
            planned
                .launch
                .bank
                .spark_layers(&planned.launch.view, rank, &planned.on_sparks())?;
        let plans = staged.iter().map(|(_, p)| p).collect::<Vec<_>>();
        let worker = RoutedPush::new(&plans, 0)?;
        let extra = worker.spark_pinned_peak()?
            + worker.tail_bytes()
            + worker.coverage_bytes(planned.launch.view.snapshot())?;
        let owners = before[rank].owners;
        let reader = *before[rank].load.as_ref().unwrap();
        let receiver = extra as u64;
        assert_eq!(planned.inputs.spark_experts[held][rank].load, Ok(receiver));
        let id = format!("spark{rank}");
        for phase in [
            Phase::Load,
            Phase::PostTargetKv,
            Phase::DraftLoad,
            Phase::Warmup,
            Phase::Ready,
            Phase::Growth,
        ] {
            let loading = phase == Phase::Load;
            assert_eq!(
                mounted.solved.remaining(&id, phase).unwrap() + if loading { reader.saturating_sub(owners) } else { 0 },
                forecast.solved.remaining(&id, phase).unwrap() + if loading { receiver.saturating_sub(owners) } else { 0 },
                "{id} during {phase}"
            );
        }
    }
    let bank = &planned.launch.bank;
    let slots = bank.routed;
    write_slot_programs(
        &bank.card_dir(),
        routed::GEOMETRY,
        bank.cards,
        slots.class,
        bank.tile_order,
        routed::PROGRAMS,
        false,
        bank.rows,
    )?;
    Ok(forecast)
}

#[cfg(test)]
fn check_forecast(forecast: &Admitted, planned: &Planned) {
    for budget in &forecast.solved.budgets {
        assert_eq!(
            forecast.solved.remaining(&budget.id, Phase::Load),
            planned.admitted.solved.remaining(&budget.id, Phase::Load)
        );
    }
}

#[cfg(test)]
fn assert_push_host_load_shortfall(err: &anyhow::Error, host_budget_id: &str) {
    use cuteafd_loader_placement::placement::planner::Refusal;

    let outer = err.to_string();
    assert!(
        outer.contains("GLM-5.4 push staging does not fit"),
        "expected push-staging admission refusal, got: {err:#}"
    );
    assert!(
        !outer.contains("changed placement"),
        "expected push-staging admission refusal, not check_placement: {err:#}"
    );
    let refusal = err
        .chain()
        .find_map(|cause| cause.downcast_ref::<Refusal>())
        .unwrap_or_else(|| panic!("expected planner Refusal cause, got: {err:#}"));
    let limiting = match refusal {
        Refusal::FullContextShortfall { limiting, .. } => limiting.as_ref(),
        other => other,
    };
    assert!(
        matches!(
            limiting,
            Refusal::Capacity {
                budget,
                phase: Phase::Load,
                required,
                available,
                ..
            } if budget == host_budget_id && *required == available.saturating_add(1)
        ),
        "expected 1-byte '{host_budget_id}' Load capacity shortfall, got {refusal:?} ({err:#})"
    );
}

#[test]
fn single_receiver_with_drafter_and_sparks() -> Result<()> {
    use crate::families::glm54::fixture_tests::Deployment;
    use cuteafd_loader_plan::plan::MediaMode;
    for (peers, layers) in [
        ("127.0.0.1:19441,127.0.0.1:19442", "1"),
        (
            "127.0.0.1:19441,127.0.0.1:19442,127.0.0.1:19443,127.0.0.1:19444",
            "0",
        ),
    ] {
        let mut deployment = Deployment::with(
            1,
            MediaMode::Off,
            |_| false,
            &[
                "--peers",
                peers,
                "--rtx-expert-layers",
                layers,
                "--draft",
                "drafter",
            ],
        )?;
        let planned = &mut deployment.planned;
        let forecast = install_group(planned)?;
        let policy = main_snapshot(
            planned.launch.view.snapshot(),
            &[0],
            planned.launch.bank.sparks,
        )?;
        let Some(Transfer::Single(rx)) = planned.prepare_transfer(&deployment.args, policy, &[0])? else {
            anyhow::bail!("missing single RTX group")
        };
        assert_eq!(
            planned.inputs.draft.as_ref().unwrap().drafter.home,
            DraftHome::Gpu0
        );
        check_forecast(&forecast, planned);
        let count = usize::from(layers == "1");
        assert_eq!(rx.sets.len(), count);
        assert_eq!(rx.cards.len(), count);
        let target = routed_target::<1>(0, &planned.on_cards(), &rx.cards, count)?;
        if let Some(card) = target {
            assert!(
                card.layers
                    .iter()
                    .all(|(_, p)| p.world == 1 && p.local_intermediate == p.global_intermediate)
            );
        }
        let load = &planned.inputs.weight_load;
        assert!(
            load.iter()
                .filter(|a| [Location::HOST, Location::PINNED].contains(&a.location))
                .all(|a| a.id.starts_with("glm54.push.0."))
        );
        let pinned = load
            .iter()
            .filter(|a| a.location == Location::PINNED)
            .collect::<Vec<_>>();
        assert_eq!(pinned.len(), 1);
        assert_eq!(pinned[0].id, "glm54.push.0.pinned_peak");
        assert_eq!(
            pinned[0].bytes as usize,
            crate::shared::experts::rtx::push::ring_bytes()?
        );
        assert_eq!(
            load.iter()
                .filter(|a| a.id.ends_with(".routed_tail"))
                .count(),
            count
        );
        assert_eq!(
            load.iter()
                .filter(|a| a.id.ends_with(".routed_coverage") && a.bytes > 0)
                .count(),
            count
        );
        assert!(rx.dense[0] > 0);
    }
    Ok(())
}

#[test]
fn group_charges_both_receivers_during_load() -> Result<()> {
    use crate::families::glm54::fixture_tests::Deployment;
    use cuteafd_loader_plan::plan::MediaMode;
    let mut deployment = Deployment::with(
        2,
        MediaMode::Off,
        |_| false,
        &[
            "--peers",
            "127.0.0.1:19441,127.0.0.1:19442",
            "--rtx-expert-layers",
            "4",
        ],
    )?;
    let planned = &mut deployment.planned;
    let forecast = install_group(planned)?;
    let original = planned.inputs.clone();
    let prior = planned.admitted.clone();
    // Through the mount, the dense reader and the FITQ staging lanes are both charged, in the plan that was solved as well.
    let lanes = planned.launch.card_staging_bytes()?;
    let mounted = |owners: &[Allocation]| {
        owners
            .iter()
            .filter(|o| o.id.starts_with("glm54.mount."))
            .map(|o| (o.id.clone(), o.bytes))
            .collect::<std::collections::BTreeMap<_, _>>()
    };
    let charged = mounted(&original.weight_load);
    assert!(lanes > 0 && charged["glm54.mount.fitq2-lanes"] == lanes);
    assert!(charged["glm54.mount.source"] > 0 && charged["glm54.mount.rows"] > 0);
    assert_eq!(mounted(&prior.solved.facts.allocations), charged);
    let transfer = planned.admit_transfer([0, 1])?;
    // A push has neither: its own receivers, checked below, take their place.
    assert!(mounted(&planned.inputs.weight_load).is_empty());
    assert!(mounted(&planned.admitted.solved.facts.allocations).is_empty());
    check_forecast(&forecast, planned);
    assert_eq!(transfer.sets.len(), 1);
    let layers = planned.on_cards();
    for rank in 0..2 {
        assert!(routed_target::<2>(rank, &[], &[], 0)?.is_none());
        assert!(routed_target::<2>(rank, &[], &[], 1).is_err());
        assert!(routed_target::<2>(rank, &layers, &transfer.cards, 1)?.is_some());
        assert!(routed_target::<2>(rank, &layers, &transfer.cards, 0).is_err());
        assert!(routed_target::<2>(rank, &layers, &transfer.cards, 2).is_err());
        assert!(routed_target::<2>(rank, &layers, &transfer.cards[..1], 1).is_err());
        assert!(routed_target::<2>(rank, &layers[1..], &transfer.cards, 1).is_err());
    }
    let swapped = [transfer.cards[1].clone(), transfer.cards[0].clone()];
    assert!(routed_target::<2>(0, &layers, &swapped, 1).is_err());
    let load = &planned.inputs.weight_load;
    let ring = crate::shared::experts::rtx::push::ring_bytes()?;
    let dense = Group::<2>::new(&planned.launch)?.demand()?;
    assert_eq!(
        load.iter()
            .filter(|a| a.location == Location::PINNED)
            .count(),
        2
    );
    for (rank, demand) in dense.iter().enumerate() {
        let bytes = |name| {
            load.iter()
                .find(|a| a.id == format!("glm54.push.{rank}.{name}"))
                .unwrap()
                .bytes as usize
        };
        let plans = transfer.cards[rank]
            .layers
            .iter()
            .map(|(_, p)| p)
            .collect::<Vec<_>>();
        let routed = RoutedPush::new(&plans, 0)?;
        assert_eq!(
            bytes("pinned_peak"),
            ring.max(demand.staging.staging_bytes)
                .max(routed.pinned_bytes())
        );
        assert_eq!(bytes("tables"), demand.staging.table_bytes);
        assert_eq!(transfer.dense[rank], demand.staging.bytes()?);
        assert_eq!(
            bytes("routed_coverage"),
            routed.coverage_bytes(planned.launch.view.snapshot())?
        );
        assert_eq!(bytes("routed_tail"), routed.tail_bytes());
    }
    let mut changed = forecast.clone();
    changed.solved.pool_tokens -= changed.solved.pool_page_rows;
    let message = check_placement(&prior, &changed).unwrap_err().to_string();
    assert!(
        message.contains("pool tokens") && message.contains("HOST_CACHE_BYTES"),
        "{message}"
    );
    let mut constrained = original;
    let budget = constrained
        .budgets
        .iter_mut()
        .find(|b| b.locations.contains(&Location::HOST))
        .unwrap();
    let remaining = |plan: &Admitted| plan.solved.remaining(&budget.id, Phase::Load).unwrap();
    let total = |owners: &[Allocation]| {
        owners
            .iter()
            .filter(|o| budget.locations.contains(&o.location))
            .map(|o| o.bytes)
            .sum::<u64>()
    };
    assert_eq!(
        remaining(&prior) + total(&constrained.weight_load),
        remaining(&planned.admitted) + total(load)
    );
    // One byte short at load. The failed replay must not publish the new owners.
    let host_id = budget.id.clone();
    budget.headroom += remaining(&planned.admitted) + 1;
    let forecast_err =
        admission::plan_transfer(&planned.launch, &constrained, prior.clone()).unwrap_err();
    assert_push_host_load_shortfall(&forecast_err, &host_id);
    planned.inputs = constrained;
    planned.admitted = prior;
    let Err(transfer_err) = planned.admit_transfer([0, 1]) else {
        panic!("expected admit_transfer to reject 1-byte host Load shortfall");
    };
    assert_push_host_load_shortfall(&transfer_err, &host_id);
    assert!(
        planned
            .inputs
            .weight_load
            .iter()
            .all(|o| o.id.starts_with("glm54.mount."))
    );
    Ok(())
}

#[test]
fn stock_fitq2_vision_push_pricing_handles_rtx_and_spark_placement() -> Result<()> {
    use crate::families::glm54::fixture_tests::Deployment;
    use cuteafd_loader_plan::plan::MediaMode;

    for (gpus, vision_arg, expected_kind) in [
        (1usize, "rtx", EncoderKind::Rtx { gpu: 0 }),
        // Card 0 carries embed_tokens + lm_head on TP2, so unpinned RTX vision lands on card 1.
        (2usize, "rtx", EncoderKind::Rtx { gpu: 1 }),
        (1usize, "spark", EncoderKind::Spark { rank: 0 }),
        (2usize, "spark", EncoderKind::Spark { rank: 0 }),
    ] {
        let mut deployment = Deployment::stock_fitq2(
            gpus,
            MediaMode::Auto,
            &[
                "--vision",
                vision_arg,
                "--peers",
                "127.0.0.1:19441,127.0.0.1:19442",
                "--rtx-expert-layers",
                "1",
            ],
            true,
        )?;
        let planned = &mut deployment.planned;
        let vision = planned.inputs.vision.as_ref().context("missing vision")?;
        assert_eq!(vision.admitted(&planned.admitted.solved).unwrap().kind, expected_kind);
        assert!(vision.inventory.decoded_host_bytes > 0);
        // Before push (mount): vision decode is on HOST for RTX, on Spark(0) for Spark.
        let decode_allocs = |solved: &cuteafd_loader_placement::placement::planner::ResolvedPlan| {
            solved
                .facts
                .allocations
                .iter()
                .filter(|a| a.group == "vision Bf16Rows host decode")
                .map(|a| (a.location, a.bytes))
                .collect::<Vec<_>>()
        };
        let mounted_decode = decode_allocs(&planned.admitted.solved);
        assert_eq!(mounted_decode.len(), 1);
        let expected_mount_loc = match expected_kind {
            EncoderKind::Rtx { .. } => Location::HOST,
            EncoderKind::Spark { rank } => spark_location(rank),
            _ => unreachable!(),
        };
        assert_eq!(mounted_decode[0].0, expected_mount_loc);

        let forecast = install_group(planned)?;
        let _transfer = match gpus {
            1 => {
                let _ = planned.admit_transfer([0])?;
            }
            _ => {
                let _ = planned.admit_transfer([0, 1])?;
            }
        };
        check_forecast(&forecast, planned);

        let pushed_decode = decode_allocs(&planned.admitted.solved);
        let vision = planned.inputs.vision.as_ref().unwrap();
        assert!(
            vision.inventory.decoded_host_bytes > 0,
            "immutable vision inventory decode peak must stay intact for Spark candidates"
        );
        match expected_kind {
            EncoderKind::Rtx { .. } => {
                assert!(!vision.rtx_mount_decode, "RTX push must disable coordinator mount decode");
                assert!(pushed_decode.is_empty(), "RTX push must drop mounted host vision decode");
            }
            EncoderKind::Spark { rank } => {
                assert!(vision.rtx_mount_decode);
                assert_eq!(pushed_decode, vec![(spark_location(rank), mounted_decode[0].1)]);
            }
            _ => unreachable!(),
        }
    }
    Ok(())
}

/// Regression for #1601: on tight 2-Spark layouts (`1x2` and `2x2`) where `VISION=auto` places the
/// `fq6` vision tower on RTX because Spark `Phase::Load` headroom fits `arena + scratch` but NOT
/// `arena + scratch + decoded_host_bytes`, SparkNest push replay must drop ONLY the RTX coordinator
/// host mount decode while keeping Spark-side `decoded_host_bytes` intact.
#[test]
fn stock_fitq2_auto_vision_push_replay_preserves_spark_decode_charge_under_tight_sparks() -> Result<()> {
    use crate::families::glm54::fixture_tests::Deployment;
    use crate::shared::experts::rtx::exl3::fitq2::fixture::write_slot_programs;
    use cuteafd_loader_placement::placement::{planner::evaluate, Onboard};
    use cuteafd_loader_plan::plan::MediaMode;
    use rustix::fs::{XattrFlags, setxattr};

    static REGISTER: std::sync::Once = std::sync::Once::new();
    REGISTER.call_once(register_push_planner);
    crate::shared::memory::push_fitq2::register_spark_receiver();

    for (gpus, expected_rtx_gpu) in [(1usize, 0usize), (2usize, 1usize)] {
        let mut deployment = Deployment::stock_fitq2(
            gpus,
            MediaMode::Auto,
            &[
                "--vision",
                "auto",
                "--peers",
                "127.0.0.1:19441,127.0.0.1:19442",
                "--rtx-expert-layers",
                "1",
                "--pool-tokens",
                "0",
            ],
            true,
        )?;
        let planned = &mut deployment.planned;
        let snapshot = planned.launch.view.snapshot();
        setxattr(snapshot, "user.sparknest.cluster", br#"{"me":"test"}"#, XattrFlags::empty())?;
        setxattr(snapshot.join("model.safetensors"), "user.sparknest.hosts", br#"["test"]"#, XattrFlags::empty())?;
        let bank = &planned.launch.bank;
        write_slot_programs(
            &bank.card_dir(),
            routed::GEOMETRY,
            bank.cards,
            bank.routed.class,
            bank.tile_order,
            routed::PROGRAMS,
            false,
            bank.rows,
        )?;

        // Refresh Spark charges for the push snapshot before solving `prior`, matching production
        // `cuteafd plan --layout` and `serve` on a SparkNest snapshot.
        planned.inputs.spark_experts = planned.launch.spark_charges()?;
        let decode_bytes = planned
            .inputs
            .vision
            .as_ref()
            .context("missing vision")?
            .inventory
            .decoded_host_bytes;
        assert!(decode_bytes > 0);

        // Measure each Spark's exact `Phase::Load` slack when vision is pinned to that Spark, then
        // tighten both Sparks by `slack + decode_bytes / 2`: enough for `vision.arena + scratch`,
        // NOT enough for `vision.arena + scratch + decoded_host_bytes` during `Phase::Load`.
        let replies = cuteafd_core::spark_reply::SparkReplyFormats::default();
        let mut tight_inputs = planned.inputs.clone();
        for rank in 0..2 {
            let mut probe = planned.inputs.clone();
            probe
                .vision
                .as_mut()
                .unwrap()
                .candidates
                .retain(|home| home.kind == EncoderKind::Spark { rank });
            let with_spark_vision = admission::admit(&planned.launch, &probe, Onboard::Layers(1), replies)?;
            let slack = with_spark_vision
                .solved
                .remaining(&format!("spark{rank}"), Phase::Load)
                .unwrap();
            let budget = tight_inputs
                .budgets
                .iter_mut()
                .find(|b| b.id == format!("spark{rank}"))
                .unwrap();
            budget.headroom += slack + decode_bytes / 2;
        }

        // Solve `prior` under tight Sparks: `VISION=auto` must fall back to RTX because neither
        // Spark fits `vision + decoded_host_bytes` during `Phase::Load`.
        let prior = admission::admit(&planned.launch, &tight_inputs, Onboard::Layers(1), replies)?;
        let prior_encoder = tight_inputs
            .vision
            .as_ref()
            .unwrap()
            .admitted(&prior.solved)
            .context("missing prior encoder")?;
        assert_eq!(
            prior_encoder.kind,
            EncoderKind::Rtx { gpu: expected_rtx_gpu },
            "gpus={gpus}: tight Sparks must place auto vision on RTX"
        );
        planned.inputs = tight_inputs.clone();
        planned.admitted = prior.clone();

        // Both standalone `plan_transfer` (`cuteafd plan --layout`) and runtime `admit_transfer`
        // (`serve`) must keep the exact placement (`onboard_layers`, `encoder`, `pool_tokens`).
        let forecast = admission::plan_transfer(&planned.launch, &planned.inputs, planned.admitted.clone())?;
        let _transfer = match gpus {
            1 => {
                let _ = planned.admit_transfer([0])?;
            }
            _ => {
                let _ = planned.admit_transfer([0, 1])?;
            }
        };
        assert_eq!(forecast.solved.decisions, prior.solved.decisions, "gpus={gpus}");
        assert_eq!(forecast.solved.pool_tokens, prior.solved.pool_tokens, "gpus={gpus}");
        assert_eq!(planned.admitted.solved.decisions, prior.solved.decisions, "gpus={gpus}");
        assert_eq!(planned.admitted.solved.pool_tokens, prior.solved.pool_tokens, "gpus={gpus}");
        check_forecast(&forecast, planned);

        // Exact accounting invariants: Spark decode peak preserved in inventory, RTX mount decode
        // disabled and absent from solved allocations, mount staging replaced by push receivers,
        // and phase evaluator reproduces exact admitted phases.
        let vision = planned.inputs.vision.as_ref().unwrap();
        assert_eq!(vision.inventory.decoded_host_bytes, decode_bytes);
        assert!(!vision.rtx_mount_decode);
        assert!(
            planned
                .admitted
                .solved
                .facts
                .allocations
                .iter()
                .all(|a| !a.id.starts_with("glm54.mount.") && a.group != "vision Bf16Rows host decode"),
            "gpus={gpus}: push replay must drop mount staging and RTX mount vision decode"
        );
        assert!(
            planned
                .admitted
                .solved
                .facts
                .allocations
                .iter()
                .any(|a| a.id == "glm54.push.0.pinned_peak"),
            "gpus={gpus}: push replay must charge push receivers"
        );
        assert_eq!(
            evaluate(&planned.admitted.solved.facts, &planned.admitted.solved.budgets)?,
            planned.admitted.solved.phases
        );

        // Genuine placement divergences and host shortfalls must still fail closed.
        let mut flipped_encoder = forecast.clone();
        flipped_encoder.solved.decisions.encoder = Some(0);
        assert_ne!(flipped_encoder.solved.decisions.encoder, prior.solved.decisions.encoder);
        let encoder_err = check_placement(&prior, &flipped_encoder).unwrap_err().to_string();
        assert!(
            encoder_err.contains("GLM-5.4 push staging changed placement")
                && encoder_err.contains(&format!(
                    "encoder {:?} -> Some(0)",
                    prior.solved.decisions.encoder
                )),
            "{encoder_err}"
        );

        let mut shrunk_pool = forecast.clone();
        shrunk_pool.solved.pool_tokens -= shrunk_pool.solved.pool_page_rows;
        let pool_err = check_placement(&prior, &shrunk_pool).unwrap_err().to_string();
        assert!(
            pool_err.contains("GLM-5.4 push staging changed placement")
                && pool_err.contains(&format!(
                    "pool tokens {} -> {}",
                    prior.solved.pool_tokens, shrunk_pool.solved.pool_tokens
                )),
            "{pool_err}"
        );

        let mut host_short = tight_inputs;
        let host = host_short
            .budgets
            .iter_mut()
            .find(|b| b.locations.contains(&Location::HOST))
            .unwrap();
        let host_id = host.id.clone();
        let host_rem = planned.admitted.solved.remaining(&host_id, Phase::Load).unwrap();
        host.headroom += host_rem + 1;
        let host_err =
            admission::plan_transfer(&planned.launch, &host_short, prior.clone()).unwrap_err();
        assert_push_host_load_shortfall(&host_err, &host_id);
    }
    Ok(())
}
