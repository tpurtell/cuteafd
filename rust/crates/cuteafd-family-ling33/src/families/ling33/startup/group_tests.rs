use super::*;
use crate::families::ling33::weights::tests::{package, plan, Package, Planned, BPW2, BPW4};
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
    let bytes = |id: &str| receivers.charges.iter().find(|owner| owner.id == format!("ling33.push.{id}")).map_or(0, |owner| owner.bytes as usize);
    let total = |place: fn(&Allocation) -> bool| receivers.charges.iter().filter(|owner| place(owner)).map(|owner| owner.bytes as usize).sum::<usize>();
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
        assert_eq!(bytes(&format!("{rank}.pinned_peak")), peak);
        assert_eq!(receivers.dense[rank], demand.staging.bytes()?);
        host += demand.staging.table_bytes + peak;
    }
    assert_eq!(total(|owner| [Location::HOST, Location::PINNED].contains(&owner.location)), host);
    let mut remote = 0;
    for (rank, layers) in experts.sparks.iter().enumerate() {
        assert!(bytes(&format!("{rank}.spark_signs")) > 0 && bytes(&format!("{rank}.spark_coverage")) > 0);
        let refs = layers.iter().collect::<Vec<_>>();
        let push = RoutedPush::new(&refs, 0)?;
        remote += push.spark_pinned_peak()? + push.tail_bytes() + push.coverage_bytes(package.view.snapshot())?;
    }
    assert_eq!(total(|owner| matches!(owner.location.device, Place::Spark(_))), remote);
    assert_eq!(receivers.sets.len(), usize::from(on_cards > 0));
    check_budgets(&receivers.charges);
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
        host_cache_bytes: Some(0), prefix_entries: 16, prefix_mark_budget: 0, prefix_slots: None, replies, decode_graphs: false,
        expert_usage: false, resident_weight_limit: None, draft: None, kv_tier: Default::default() })?;
    let admitted = admission::admit(&launch, &inputs, Onboard::Auto, replies)?;
    Ok(Full { _dir: dir, launch, inputs, admitted })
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
        assert!(pushed.inputs.weight_load.iter().all(|a| a.id != "ling33.push.tower"));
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
        assert_eq!(pushed.inputs.weight_load.iter().filter(|owner| matches!(owner.location.device, Place::Spark(_))).count(), 3 * sparks);
        let host = pushed.inputs.weight_load.iter().filter(|owner| [Location::HOST, Location::PINNED].contains(&owner.location));
        loads.push((host.map(|owner| owner.bytes).sum::<u64>(), 2 * ring_bytes()? as u64 + tower.staging_bytes as u64 + (5 << 20)));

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
    let charged = pushed.inputs.weight_load.iter().filter(|a| [Location::HOST, Location::PINNED].contains(&a.location))
        .map(|a| a.bytes).sum::<u64>();
    assert_eq!(charged, engine.max(alone_host_bytes(2, actual)?));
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
