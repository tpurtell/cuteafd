use super::*;
use crate::shared::experts::rtx::push::ring_bytes;
use crate::families::ling33::weights::tests::{package, plan, Package, Planned, BPW2, BPW4};
use cuteafd_loader_ling33::families::ling33::placement::spark_location;
use cuteafd_loader_placement::placement::planner::{evaluate, Baseline, Budget, Device as Place, Facts, PhaseOrder};
use crate::families::ling33::weights::{mount_host_bytes, Card};
use cuteafd_core::{spark_reply::SparkReplyFormats, MlaKvLayout};
use cuteafd_loader_ling33::families::ling33::{cache::KdaState, launch::LaunchRequest, programs::Purpose, testing, catalog::Catalog};
use cuteafd_loader_placement::{placement::Onboard, plan::{checkpoint::{CheckpointView, CoreView}, fitq_decode, fitq_prefill, Checkpoint}};
use cuteafd_loader_plan::plan::MediaMode;
use rustix::fs::{setxattr, XattrFlags};

const LAYERS: &[usize] = &[1, 2, 3];

/// `on_cards` layers of experts on the cards, the others on `sparks` Sparks.
fn experts<const N: usize>(package: &Package, on_cards: usize, sparks: usize) -> Experts<N> {
    let (cards, remote) = LAYERS.split_at(on_cards);
    let cards = std::array::from_fn(|gpu| package.experts(cards, gpu, [1, N], false));
    Experts {
        admitted: std::array::from_fn(|gpu| if on_cards == 0 { 0 } else {
            RoutedPush::new(&cards[gpu].iter().collect::<Vec<_>>(), 0).unwrap().device_bytes() }),
        cards,
        sparks: (0..sparks).map(|rank| package.experts(remote, rank, [sparks / 2, 2], true)).collect(),
    }
}

/// The plan accepts the charges with exactly their sum in every budget, and refuses one byte less in any of them.
fn check_budgets(charges: &[Allocation]) {
    let mut places = std::collections::BTreeMap::<String, (Vec<Location>, u64)>::new();
    for owner in charges {
        let host = [Location::HOST, Location::PINNED];
        let (id, locations) = if host.contains(&owner.location) { ("host".to_owned(), host.to_vec()) }
            else { (format!("{:?}", owner.location.device), vec![owner.location]) };
        places.entry(id).or_insert((locations, 0)).1 += owner.bytes;
    }
    let facts = Facts { phase_order: PhaseOrder::TARGET_THEN_DRAFT, resident_weights: vec![], allocations: charges.to_vec(), deferred: vec![],
        sequential: vec![], reservations: vec![], allowances: vec![], driver_page_tables: vec![], allocation_granularity: vec![] };
    let budgets = |short: Option<&str>| places.iter().map(|(id, (locations, bytes))| {
        let bytes = bytes - u64::from(short == Some(id));
        Budget { id: id.clone(), locations: locations.clone(), physical_bytes: bytes, logical_bytes: bytes,
            baseline: Baseline::Forecast { occupied: 0, source: "test".into(), assumed: false }, headroom: 0 }
    }).collect::<Vec<_>>();
    evaluate(&facts, &budgets(None)).unwrap();
    for id in places.keys() { assert!(evaluate(&facts, &budgets(Some(id))).is_err(), "{id}"); }
}

fn check<const N: usize>(package: &Package, on_cards: usize, sparks: usize) -> Result<()> {
    let planned: [Planned; N] = std::array::from_fn(|gpu| plan(package, gpu, N));
    let group = Group::new(std::array::from_fn(|gpu| planned[gpu].card(package)), package.expected.clone());
    let experts = experts::<N>(package, on_cards, sparks);
    let receivers = Receivers::plan(&group, &experts)?;
    let charges = [&receivers.charges[..], &receivers.expert_charges[..]].concat();
    let bytes = |id: &str| charges.iter().find(|owner| owner.id == format!("ling33.push.{id}")).map_or(0, |owner| owner.bytes as usize);
    let total = |place: fn(&Allocation) -> bool| charges.iter().filter(|owner| place(owner)).map(|owner| owner.bytes as usize).sum::<usize>();
    // Everything that the receivers allocate, counted again from their own plans.
    let mut host = 0;
    for (rank, demand) in group.demand()?.iter().enumerate() {
        let mut peak = ring_bytes()?.max(demand.staging.staging_bytes);
        if on_cards > 0 {
            let refs = experts.cards[rank].iter().collect::<Vec<_>>();
            let push = RoutedPush::new(&refs, 0)?;
            peak = peak.max(push.pinned_bytes());
            host += push.tail_bytes() + push.coverage_bytes(package.view.snapshot())?;
        }
        // The cards' experts add only what their transforms take beyond the ring and the dense ones.
        assert_eq!(bytes(&format!("{rank}.pinned_peak")), demand.coordinator_pinned_peak(0)?);
        assert_eq!(bytes(&format!("{rank}.pinned_peak")) + bytes(&format!("{rank}.routed_pinned")), peak);
        assert_eq!(receivers.dense[rank], demand.staging.bytes()?);
        host += demand.staging.table_bytes + peak;
    }
    assert_eq!(total(|owner| [Location::HOST, Location::PINNED].contains(&owner.location)), host);
    let remote = experts.sparks.iter().map(|layers| {
        let refs = layers.iter().collect::<Vec<_>>();
        let push = RoutedPush::new(&refs, 0)?;
        assert!(push.tail_bytes() > 0 && push.coverage_bytes(package.view.snapshot())? > 0);
        Ok((push.spark_pinned_peak()? + push.tail_bytes() + push.coverage_bytes(package.view.snapshot())?) as u64)
    }).collect::<Result<Vec<_>>>()?;
    assert_eq!((receivers.sparks.len(), &receivers.sparks), (sparks, &remote));
    assert_eq!(total(|owner| matches!(owner.location.device, Place::Spark(_))), 0);
    assert!(matches!(&receivers.sets, Sets::Fitq(sets) if sets.len() == usize::from(on_cards > 0)));
    check_budgets(&charges);
    Ok(())
}

#[test]
fn every_receiver_is_charged_and_one_byte_less_is_refused() -> Result<()> {
    let package = package(BPW4, |_| false);
    package.mark();
    check::<1>(&package, 0, 2)?;
    check::<1>(&package, 1, 2)?;
    check::<2>(&package, 1, 2)?;
    check::<2>(&package, 0, 4)?;
    check::<2>(&package, 2, 4)?;
    let two_bits = self::package(BPW2, |_| false);
    two_bits.mark();
    check::<2>(&two_bits, LAYERS.len(), 0)
}

#[test]
fn one_card_with_experts_and_one_without_is_refused() -> Result<()> {
    let package = package(BPW2, |_| false);
    package.mark();
    let planned = [0, 1].map(|gpu| plan(&package, gpu, 2));
    let group = Group::new([0, 1].map(|gpu| planned[gpu].card(&package)), package.expected.clone());
    let mut experts = experts::<2>(&package, 1, 2);
    experts.cards[1].clear();
    let error = Receivers::plan(&group, &experts).err().unwrap().to_string();
    assert!(error.contains("1 of 2 cards hold experts"), "{error}");
    Ok(())
}

/// The plan has one charge for each Spark, by rank. No bank leaves a Spark empty today.
#[test]
fn a_spark_without_experts_keeps_its_place() -> Result<()> {
    let package = package(BPW4, |_| false);
    package.mark();
    let planned = [plan(&package, 0, 1)];
    let group = Group::new([planned[0].card(&package)], package.expected.clone());
    let sparks = |empty: Option<usize>| -> Result<Vec<u64>> {
        let mut experts = experts::<1>(&package, 0, 4);
        if let Some(rank) = empty { experts.sparks[rank].clear(); }
        Ok(Receivers::plan(&group, &experts)?.sparks)
    };
    let full = sparks(None)?;
    assert!(full.len() == 4 && full.iter().all(|&bytes| bytes > 0), "{full:?}");
    for empty in 0..4 {
        let mut expected = full.clone();
        expected[empty] = 0;
        assert_eq!(sparks(Some(empty))?, expected);
    }
    Ok(())
}

/// SparkNest's namespace decides, and nothing that goes wrong in it leads back to the mount.
#[test]
fn a_push_that_cannot_run_is_refused_by_name() -> Result<()> {
    let package = package(BPW4, |_| false);
    let snapshot = package.view.snapshot();
    let planned = [plan(&package, 0, 1)];
    let group = Group::new([planned[0].card(&package)], package.expected.clone());
    let experts = || experts::<1>(&package, 0, 2);
    // An ordinary folder is mounted, for any layout.
    for cards in [1, 2] { assert_eq!(route(snapshot, cards)?, PushPolicy::Mount); }

    setxattr(snapshot, "user.sparknest.cluster", br#"{"me":"test"}"#, XattrFlags::empty())?;
    for cards in [1, 2] { assert_eq!(route(snapshot, cards)?, PushPolicy::Required); }
    let error = route(snapshot, 3).unwrap_err().to_string();
    assert!(error.contains("one or two RTX cards, not 3"), "{error}");
    // A shard that SparkNest does not have.
    let error = format!("{:#}", Receivers::plan(&group, &experts()).err().unwrap());
    assert!(error.contains("model.safetensors"), "{error}");
    let lost = route(snapshot, 1)?.plan(|| Receivers::plan(&group, &experts()));
    assert!(matches!(lost, Err(crate::shared::experts::rtx::push::PushStartupError::Planning(_))));

    package.mark();
    Receivers::plan(&group, &experts())?;
    setxattr(snapshot, "user.sparknest.cluster", b"broken", XattrFlags::empty())?;
    assert!(route(snapshot, 1).is_err());
    Ok(())
}

/// A package with the official names and sizes but no data, planned as `cuteafd plan --layout` does, without caches.
struct Full { _dir: tempfile::TempDir, launch: Launch, inputs: Ling33Inputs, admitted: Admitted }

fn launch(view: &CheckpointView, programs: &Path, gpus: usize, sparks: usize) -> Result<Launch> {
    Launch::open(view, Catalog::open(view)?.into(), &LaunchRequest { purpose: Purpose::Plan, programs, sms: &[188, 188][..gpus],
        sparks, drafts: false, decode_rows: 64, prefill_rows: 2752, waves: 1, context: 1 << 17, sequences: 4, kv_cache: MlaKvLayout::Fp8,
        kda_state: KdaState::F32, prefill: fitq_prefill::Request::Auto, decode: fitq_decode::Request::AUTO })
}

fn full(expert_code: fn(usize) -> &'static str, sparks: usize, vision: MediaMode) -> Result<Full> {
    let dir = tempfile::tempdir()?;
    let programs = testing::write_planner_inputs(dir.path(), testing::dense_code_4bpw, expert_code);
    let view = CheckpointView::select(dir.path(), CoreView::Original)?;
    let replies = SparkReplyFormats::default();
    let launch = launch(&view, &programs, 2, sparks)?;
    let inputs = admission::gather(&admission::FactsRequest { checkpoint: &Checkpoint::inventory_view(&view)?, launch: &launch,
        cards: admission::Cards::Planned(vec![96 << 30; 2]), sparks: vec![115 << 30; sparks], explicit_context: true, pool_tokens: None,
        target_pool_tokens: None, vision, vision_replicas: 1, media_cache_bytes: Some(0), host: (256 << 30, 240 << 30),
        host_cache_bytes: Some(0), prefix_entries: 16, prefix_mark_budget: 0, prefix_slots: None, prefix_min_tokens: None, replies, decode_graphs: false,
        expert_usage: false, resident_weight_limit: None, draft: None, kv_tier: Default::default() })?;
    let admitted = admission::admit(&launch, &inputs, Onboard::Auto, replies)?;
    Ok(Full { _dir: dir, launch, inputs, admitted })
}

/// What a push takes on the coordinator's host in the plan that was admitted.
fn on_host(pushed: &Pushed) -> u64 {
    pushed.admitted.solved.facts.allocations.iter().filter(|owner| owner.id.starts_with("ling33.push.")
        && [Location::HOST, Location::PINNED].contains(&owner.location)).map(|owner| owner.bytes).sum()
}

/// The first of these layouts has experts on cards and Sparks and the vision tower on a card, the second only experts on cards.
fn check_full(expert_code: fn(usize) -> &'static str, sparks: usize, vision: MediaMode) -> Result<()> {
    let plan = full(expert_code, sparks, vision)?;
    let held = plan.admitted.placement.onboard_layers;
    assert!(held > 0 && (held == plan.inputs.routed.len()) == (sparks == 0), "{held} layers on the cards");

    let snapshot = plan.launch.view.snapshot();
    setxattr(snapshot, "user.sparknest.cluster", br#"{"me":"test"}"#, XattrFlags::empty())?;
    setxattr(snapshot.join("model.safetensors"), "user.sparknest.hosts", br#"["test"]"#, XattrFlags::empty())?;
    let pushed = admit_transfer(route(snapshot, 2)?, &plan.launch, &plan.inputs, &plan.admitted)?.context("not pushed")?;
    if vision == MediaMode::Off {
        assert!(matches!(pushed.transfer, Transfer::Pair(_)));
        assert!(pushed.inputs.weight_load.iter().all(|owner| owner.id.starts_with("ling33.push.")));
        return Ok(());
    }
    let mounted = plan.inputs.vision.as_ref().unwrap().decoded_host_bytes;
    assert!(mounted > 0);
    let mut decode = pushed.admitted.solved.facts.allocations.iter().filter(|a| a.group == "vision Bf16Rows host decode");
    if vision == MediaMode::Auto {
        let owner = decode.next().context("missing Spark decode")?;
        assert_eq!(owner.location, spark_location(0));
        assert_eq!(owner.bytes, mounted);
        assert!(decode.next().is_none());
        assert!(pushed.admitted.solved.facts.allocations.iter().all(|owner| !owner.id.starts_with("ling33.push.tower")));
        return Ok(());
    }
    assert!(decode.next().is_none());
    let spec = TowerSpec::ling_still(snapshot, VISION_MAX_MERGED_ROWS)?;
    assert_eq!(spec.decoded_host_bytes(false) as u64, mounted);
    let actual = spec.push_host_staging()?;
    assert_eq!(actual.table_bytes, spec.decoded_host_bytes(true));
    assert!(actual.staging_bytes > 0 && actual.table_bytes > 0);
    let admit = |inputs: &Ling33Inputs, tower: HostStaging| price(&plan.launch, inputs, &plan.admitted, || Ok(tower), Transfer::Pair);
    let tower = |staging_bytes| HostStaging { staging_bytes, table_bytes: 5 << 20, ..Default::default() };
    let mut loads = Vec::new();
    // The tower's group is smaller than the engine's, then larger.
    for tower in [tower(1 << 20), tower(8 << 30)] {
        let pushed = admit(&plan.inputs, tower)?;
        assert!(pushed.inputs.spark_experts[held].len() == sparks && pushed.inputs.spark_experts[held].iter().all(|charge| charge.load > ring_bytes().unwrap() as u64));
        loads.push((on_host(&pushed), 2 * ring_bytes()? as u64 + tower.staging_bytes as u64 + (5 << 20)));

        // Later phases take more of the host than the engine's group does.
        if tower.staging_bytes == 1 << 20 { continue; }
        // Exactly the memory that the host needs while loading, and one byte less.
        let mut inputs = plan.inputs.clone();
        let host = inputs.budgets.iter_mut().find(|budget| budget.locations.contains(&Location::HOST)).unwrap();
        host.headroom += pushed.admitted.solved.remaining(&host.id, Phase::Load).unwrap();
        admit(&inputs, tower)?;
        inputs.budgets.iter_mut().find(|budget| budget.locations.contains(&Location::HOST)).unwrap().headroom += 1;
        let error = format!("{:#}", admit(&inputs, tower).err().context("admitted without the memory")?);
        assert!(error.contains("push staging does not fit") && error.contains("'host' during checkpoint loading"), "{error}");
    }
    let [(engine, small), (charged, large)] = loads[..] else { unreachable!() };
    assert!(small < engine && engine < large && charged == large, "{loads:?}");
    assert_eq!(on_host(&pushed), engine.max(alone_host_bytes(2, actual)?));
    Ok(())
}

/// Sparks one byte short of the tower's decoder leave the tower on a card. A Spark reads the mount and decodes with a push too,
/// so the choice stays through every round.
#[test]
fn a_push_leaves_the_tower_on_a_card_when_the_sparks_cannot_decode_it() -> Result<()> {
    let Full { _dir, launch, inputs, admitted } = full(testing::expert_code_4bpw, 4, MediaMode::Auto)?;
    let snapshot = launch.view.snapshot();
    setxattr(snapshot, "user.sparknest.cluster", br#"{"me":"test"}"#, XattrFlags::empty())?;
    setxattr(snapshot.join("model.safetensors"), "user.sparknest.hosts", br#"["test"]"#, XattrFlags::empty())?;
    let home = |admitted: &Admitted| inputs.vision.as_ref().and_then(|vision| vision.admitted(&admitted.solved)).map(|home| home.kind);
    assert!(matches!(home(&admitted), Some(EncoderKind::Spark { .. })), "{:?}", home(&admitted));
    // Layers and pool are pinned, and only the Sparks' memory changes.
    let mut pinned = inputs.clone();
    pinned.pool_facts.requested = Some(admitted.solved.pool_tokens);
    pinned.pool = cuteafd_loader_placement::placement::prepare_pool(pinned.pool_facts.clone()).map_err(|error| anyhow::anyhow!("{error}"))?;
    let admit = |inputs: &Ling33Inputs| admission::admit(&launch, inputs, Onboard::Layers(admitted.placement.onboard_layers), SparkReplyFormats::default());
    // Each Spark's memory is what it takes with the tower at the mounted peak, which is while it loads.
    let mut exact = pinned.clone();
    for rank in 0..4 {
        let mut only = pinned.clone();
        only.vision.as_mut().unwrap().candidates.retain(|home| home.kind == EncoderKind::Spark { rank });
        let solved = admit(&only)?.solved;
        let left = |phase| solved.remaining(&format!("spark{rank}"), phase).unwrap();
        assert!(left(Phase::Load) < left(Phase::Ready), "Spark {rank}");
        exact.budgets.iter_mut().find(|budget| budget.id == format!("spark{rank}")).unwrap().headroom += left(Phase::Load);
    }
    let mut short = exact.clone();
    for budget in short.budgets.iter_mut().filter(|budget| budget.id.starts_with("spark")) { budget.headroom += 1; }
    for (inputs, on_card) in [(exact, false), (short, true)] {
        let prior = admit(&inputs)?;
        assert_eq!(matches!(home(&prior), Some(EncoderKind::Rtx { .. })), on_card, "{:?}", home(&prior));
        let pushed = admit_transfer(route(snapshot, 2)?, &launch, &inputs, &prior)?.context("not pushed")?;
        assert_eq!(pushed.admitted.solved.decisions, prior.solved.decisions);
        assert_eq!(pushed.inputs.push.unwrap().experts.len(), 1);
    }
    Ok(())
}

/// Receivers are charged to their own number of layers on the cards. If they are too large for the host, a placement with other
/// layers is taken, and one that isn't priced yet is priced before it is final.
#[test]
fn the_receivers_of_one_placement_rule_out_no_other() -> Result<()> {
    let plan = full(testing::expert_code_4bpw, 4, MediaMode::Off)?;
    let snapshot = plan.launch.view.snapshot();
    setxattr(snapshot, "user.sparknest.cluster", br#"{"me":"test"}"#, XattrFlags::empty())?;
    setxattr(snapshot.join("model.safetensors"), "user.sparknest.hosts", br#"["test"]"#, XattrFlags::empty())?;
    let push = |prior: &Admitted| price(&plan.launch, &plan.inputs, prior, || anyhow::bail!("no tower"), Transfer::Pair);
    let priced = |pushed: &Pushed| pushed.inputs.push.as_ref().unwrap().experts.keys().copied().collect::<Vec<_>>();
    let pushed = push(&plan.admitted)?;
    let held = pushed.admitted.placement.onboard_layers;
    assert_eq!((held, priced(&pushed)), (plan.admitted.placement.onboard_layers, vec![held]));

    let mut elsewhere = plan.admitted.clone();
    elsewhere.placement.onboard_layers = held - 1;
    let again = push(&elsewhere)?;
    assert_eq!(priced(&again), [held - 1, held]);
    assert_eq!(again.admitted.solved.decisions, pushed.admitted.solved.decisions);

    let mut large = again.inputs;
    for owner in large.push.as_mut().unwrap().experts.get_mut(&held).unwrap() { owner.bytes = 1 << 40; }
    let moved = large.admit(pushed.admitted.solved.request.clone())?;
    assert_eq!(moved.placement.onboard_layers, held - 1);
    Ok(())
}

#[test]
fn a_full_package_is_planned_for_a_push_with_sparks() -> Result<()> { check_full(testing::expert_code_4bpw, 4, MediaMode::Rtx(Some(0))) }

#[test]
fn pushed_cards_leave_spark_vision_on_the_mount() -> Result<()> { check_full(testing::expert_code_4bpw, 4, MediaMode::Auto) }

#[test]
fn a_full_package_is_planned_for_a_push_without_sparks() -> Result<()> { check_full(testing::expert_code_2bpw, 0, MediaMode::Off) }

/// The plan's charge for the mount is what `Weights::load` is admitted for.
#[test]
fn a_mounted_plan_covers_what_loading_takes() -> Result<()> {
    for (expert_code, layouts) in [(testing::expert_code_4bpw as fn(usize) -> &'static str, &[(1, 2), (1, 4), (2, 2), (2, 4)][..]),
        (testing::expert_code_2bpw, &[(1, 0), (2, 0), (1, 2), (2, 2)])] {
        let dir = tempfile::tempdir()?;
        let programs = testing::write_planner_inputs(dir.path(), testing::dense_code_4bpw, expert_code);
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        for &(gpus, sparks) in layouts {
            let launch = launch(&view, &programs, gpus, sparks)?;
            let charged = launch.card_staging_bytes()?;
            for gpu in 0..gpus {
                let needed = mount_host_bytes(&Card::of(&launch, gpu))?;
                assert!(needed <= charged, "card {gpu} of {gpus} with {sparks} Sparks takes {needed} bytes, {charged} are charged");
            }
        }
    }
    Ok(())
}
