use super::*;
use cuteafd_loader_placement::V41Exl3Layer;
use crate::shared::experts::rtx::exl3::fitq2::fixture::{install_cpu_slot_modules, write_slot_programs};
use cuteafd_loader_io::formats::fitq2::slots::SlotClass;
use cuteafd_loader_ling33::families::ling33::{catalog::Catalog, routed::{ActivationClass, RoutedRequest}, testing};
use cuteafd_loader_placement::formats::fitq2::SlotPrograms;
use cuteafd_loader_placement::plan::{checkpoint::CoreView, fitq_decode::{self, RoutedPrograms}, fitq_prefill::{Policy, Request}};
use std::sync::OnceLock;

const ROWS: usize = 256;

struct Package { dir: tempfile::TempDir, view: CheckpointView, catalog: Catalog }

fn package() -> &'static Package {
    static PACKAGE: OnceLock<Package> = OnceLock::new();
    PACKAGE.get_or_init(|| {
        let dir = tempfile::tempdir().unwrap();
        testing::write_stock_package(dir.path(), testing::dense_code_4bpw, testing::expert_code_2bpw, |_| {});
        let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
        let catalog = Catalog::open(&view).unwrap();
        Package { dir, view, catalog }
    })
}

pub(in crate::families::ling33) fn class(routed: SlotPrograms) -> SlotClass {
    routed.class
}

/// The programs of both activations for `cards` cards in `build`, with the buffers the exporter writes.
fn bank(package: &Package, build: &std::path::Path, cards: usize, sparks: usize) -> Result<RoutedBank> {
    let routed = package.catalog.routed_programs(&package.view)?;
    let programs = testing::write_routed_packages(build, routed, &[cards], &[sparks.max(2)], true);
    let bank = RoutedBank::open(&package.view, &package.catalog, &RoutedRequest { programs: &programs, cards, sparks, rows: ROWS,
        decode_rows: 64, prefill: Request::Auto, decode: fitq_decode::Request::AUTO })?;
    write_exported_buffers(&bank)?;
    Ok(bank)
}

/// Replaces the card programs' records of both activations with ones that list the buffers the exporter writes.
fn write_exported_buffers(bank: &RoutedBank) -> Result<()> {
    ActivationClass::ALL.into_iter().try_for_each(|held| write_exported(&bank.card_dir(held), held, bank.cards, false,
        class(bank.routed), bank.programs, bank.rows))
}

/// Programs for the cards of `bank` that compute nothing, with the buffers the exporter writes: by activation, then by the
/// rows they take. They have to outlive the experts that run them.
pub(in crate::families::ling33) fn install_card_programs(bank: &RoutedBank) -> Result<[Vec<cuteafd_ffi::NativeLibrary>; 2]> {
    write_exported_buffers(bank)?;
    let capacities = bank.programs.capacities(cuteafd_core::Exl3RowPolicy::for_geometry(GEOMETRY), bank.rows)?;
    let install = |held: ActivationClass| {
        let directories: Vec<_> = capacities.iter().map(|&capacity| bank.card_dir(held).join(bank.programs.export(capacity))).collect();
        install_cpu_slot_modules(&directories, held.geometry(), bank.cards, class(bank.routed), 4)
    };
    let [first, second] = ActivationClass::ALL;
    Ok([install(first)?, install(second)?])
}

/// The records of `programs` for one activation on one of `world` cards or Sparks, with the buffers the exporter writes.
fn write_exported(directory: &std::path::Path, held: ActivationClass, world: usize, spark: bool, class: SlotClass,
    programs: RoutedPrograms, rows: usize) -> Result<()> {
    write_programs(directory, held, held.geometry(), world, spark, class, programs, rows)
}

/// [`write_exported`] for the `geometry` of a rank that may hold only some of the experts.
#[allow(clippy::too_many_arguments)]
fn write_programs(directory: &std::path::Path, held: ActivationClass, geometry: cuteafd_core::ExpertGeometry, world: usize, spark: bool,
    class: SlotClass, programs: RoutedPrograms, rows: usize) -> Result<()> {
    write_slot_programs(directory, geometry, world, class, Default::default(), programs, spark, rows)?;
    // The fixture writes every gated activation as plain SiLU.
    if held == ActivationClass::Clamp10 {
        for capacity in programs.capacities(cuteafd_core::Exl3RowPolicy::for_geometry(GEOMETRY), rows)? {
            let record = directory.join(programs.export(capacity)).join("v41_exl3.json");
            let mut manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(&record)?)?;
            manifest["activation"] = "silu_post_clamp".into();
            std::fs::write(&record, serde_json::to_vec(&manifest)?)?;
        }
    }
    Ok(())
}

#[test]
fn the_packages_cover_every_expert_layer_by_its_activation() -> Result<()> {
    let Package { view, catalog, .. } = package();
    let build = tempfile::tempdir()?;
    let bank = bank(package(), build.path(), 1, 0)?;
    let packages = bank.card_packages(&catalog.cfg);
    ExpertPackage::check_cover(&packages, &catalog.cfg.routed_layers())?;
    assert_eq!(packages.iter().map(|package| (package.geometry, package.layers.clone())).collect::<Vec<_>>(),
        [(cuteafd_core::ExpertGeometry::LING33_UNCLAMPED, (4..64).collect::<Vec<_>>()),
            (cuteafd_core::ExpertGeometry::LING33_CLAMP10, (64..72).collect())]);
    assert_eq!(packages.iter().map(|package| package.package.clone()).collect::<Vec<_>>(), ActivationClass::ALL.map(|held| bank.card_dir(held)));
    // Dense layers and the expert layers on the cards run here, the rest on the Sparks.
    let routes = routes(&catalog.cfg, &[4, 5, 64]);
    assert_eq!(routes.len(), 72);
    for (layer, route) in routes.into_iter().enumerate() {
        assert_eq!(route == FfnRoute::Local, layer < 6 || layer == 64, "layer {layer}");
    }
    let _ = view;
    Ok(())
}

/// Up to layer 63 a card binds the programs of one package, and the bytes the plan counts.
#[test]
fn cards_with_layers_of_one_activation_bind_the_planned_bytes() -> Result<()> {
    let Package { view, catalog, .. } = package();
    for cards in [1usize, 2] {
        let build = tempfile::tempdir()?;
        let bank = bank(package(), build.path(), cards, 0)?;
        let devices: Vec<i32> = (0..cards as i32).collect();
        let check = |layers: &[usize], budget: usize| check_cards(view, &catalog.cfg, &bank, layers, &devices, &vec![budget; cards]);
        let workspace: usize = bank.card_workspace_for(&[ActivationClass::Unclamped])?.iter().sum();
        let arena = check(&[4, 63], usize::MAX)?[0].check.arena_bytes;
        let checked = check(&[4, 63], arena + workspace)?;
        assert_eq!(checked.len(), cards);
        for (rank, card) in checked.iter().enumerate() {
            assert_eq!((card.check.rank, card.check.required_budget_bytes), (rank, arena + workspace));
            assert_eq!((card.check.workspace.policy, &card.check.packages), (bank.programs, &bank.card_packages(&catalog.cfg)));
        }
        let error = format!("{:#}", check(&[4, 63], arena + workspace - 1).unwrap_err());
        assert!(error.contains("exceeds admitted budget"), "{error}");
        assert!(check(&[], 0)?.is_empty());
        assert!(mount_cards(&[], view, &bank, checked).is_err());
        // A dense layer has no experts.
        let error = format!("{:#}", check(&[3, 4], usize::MAX).unwrap_err());
        assert!(error.contains("model.layers.3"), "{error}");
    }
    Ok(())
}

/// From layer 64 on a card binds the programs of both packages: their scratch once, the private storage of each.
#[test]
fn cards_with_layers_of_both_activations_bind_both_packages() -> Result<()> {
    let Package { view, catalog, .. } = package();
    for cards in [1usize, 2] {
        let build = tempfile::tempdir()?;
        let bank = bank(package(), build.path(), cards, 0)?;
        let devices: Vec<i32> = (0..cards as i32).collect();
        let check = |layers: &[usize]| preflight(view, &catalog.cfg, &bank, layers, &devices, &vec![usize::MAX; cards]);
        let (one, other, both) = (check(&[4, 63])?, check(&[64, 71])?, check(&[63, 64])?);
        for rank in 0..cards {
            let requests = |cards: &[CardExperts]| cards[rank].check.workspace.requests;
            let ([scratch, output], [alone, _]) = (requests(&one), requests(&other));
            let [bound, replies] = requests(&both);
            assert_eq!(replies, output);
            assert!(bound > scratch.max(alone) && bound < scratch + alone, "{cards} cards: {bound} for {scratch} and {alone}");
            assert_eq!(both[rank].check.layer_ids, [63, 64]);
        }
    }
    Ok(())
}

/// The plan counts the workspace of both packages once a card holds a layer of each.
#[test]
fn cards_with_layers_of_both_activations_bind_the_planned_bytes() -> Result<()> {
    let Package { view, catalog, .. } = package();
    for cards in [1usize, 2] {
        let build = tempfile::tempdir()?;
        let bank = bank(package(), build.path(), cards, 0)?;
        let devices: Vec<i32> = (0..cards as i32).collect();
        check_cards(view, &catalog.cfg, &bank, &[63, 64], &devices, &vec![usize::MAX; cards])?;
    }
    Ok(())
}

/// What the plan charges a card for its experts is what the card's check binds, with the first `held` layers on the
/// cards for every `held` in `counts`, on one card and on two, at each of `decode_rows`, with INT8 throughout, 16-bit
/// decode and 16-bit throughout.
pub(super) fn plan_against_cards(counts: &[usize], decode_rows: &[usize]) -> Result<()> {
    use cuteafd_core::MlaKvLayout;
    use cuteafd_loader_ling33::families::ling33::{cache::KdaState, launch::{Launch, LaunchRequest}, programs::Purpose, routed::package_name};
    let dir = tempfile::tempdir()?;
    let programs = testing::write_planner_inputs(dir.path(), testing::dense_code_4bpw, testing::expert_code_2bpw);
    let view = CheckpointView::select(dir.path(), CoreView::Original)?;
    let catalog = std::sync::Arc::new(Catalog::open(&view)?);
    let (cfg, routed) = (&catalog.cfg, catalog.routed_programs(&view)?);
    for cards in [1usize, 2] {
        // The planner's fixture has no 16-bit prefill programs.
        let exact = RoutedPrograms { prefill: Policy::Exact, decode: Policy::Exact, c6_decode: false };
        for held in ActivationClass::ALL {
            let directory = programs.parent().context("programs")?.join("exl3").join(package_name(held, routed)).join(format!("rtx-tp{cards}"));
            write_exported(&directory, held, cards, false, class(routed), exact, ROWS)?;
        }
        let devices: Vec<i32> = (0..cards as i32).collect();
        for (prefill, decode) in [(Request::Auto, fitq_decode::Request::AUTO), (Request::Auto, fitq_decode::Request::EXACT),
            (Request::Exact, fitq_decode::Request::EXACT)] {
            let int8 = [prefill != Request::Exact, decode != fitq_decode::Request::EXACT];
            // A layer's staging does not depend on the decode rows: staged once for all of them.
            let mut staged: Option<Vec<Vec<(usize, RoutedLayerStaging)>>> = None;
            for &decode_rows in decode_rows {
                let case = format!("{cards} cards, {decode_rows} decode rows, INT8 in prefill and decode {int8:?}");
                let launch = Launch::open(&view, catalog.clone(), &LaunchRequest { purpose: Purpose::Plan, programs: &programs,
                    sms: &[188, 188][..cards], sparks: 0, drafts: false, decode_rows, prefill_rows: ROWS, waves: 1, context: 1 << 17, sequences: 4,
                    kv_cache: MlaKvLayout::Fp8, kda_state: KdaState::F32, prefill, decode })?;
                let bank = launch.bank.fitq().unwrap();
                assert_eq!(([bank.programs.prefill == Policy::Int8, bank.programs.decode == Policy::Int8], bank.rows), (int8, ROWS), "{case}");
                write_exported_buffers(bank)?;
                let (planned, order, packages) = (launch.card_experts()?, launch.order(), bank.card_packages(cfg));
                assert_eq!(order, (4..72).collect::<Vec<_>>());
                if staged.is_none() { staged = Some((0..cards).map(|rank| bank.card_layers(&view, rank, &order)).collect::<Result<_>>()?); }
                let staged = staged.as_ref().context("staged")?;
                let mut scratches = std::collections::BTreeMap::new();
                for &held in counts.iter().filter(|&&held| held > 0) {
                    let [scratch, output] = planned.workspace[held - 1];
                    assert_eq!(planned.scratch[held - 1].iter().sum::<u64>(), scratch, "{case}, {held} layers");
                    for rank in 0..cards {
                        let card = check_card(&view, bank, &packages, rank, devices[rank], staged[rank][..held].to_vec(), usize::MAX)?;
                        check_planned(cfg, bank, rank, &card).with_context(|| format!("{case}, {held} layers"))?;
                        assert_eq!(card.check.workspace.requests.map(|bytes| bytes as u64), [scratch, output], "{case}, {held} layers, card {rank}");
                        assert_eq!(card.check.arena_bytes, planned.arenas[rank][held - 1].bytes(), "{case}, {held} layers, card {rank}");
                        // The budget the card needs is the plan's charge.
                        assert_eq!(card.check.required_budget_bytes, card.check.arena_bytes + (scratch + output) as usize,
                            "{case}, {held} layers, card {rank}");
                    }
                    scratches.insert(held, scratch);
                }
                // One scratch up to 60 layers and a larger one from the 61st on, where the second package comes in.
                let (one, both): (Vec<_>, Vec<_>) = scratches.iter().partition(|(&held, _)| held <= 60);
                for group in [&one, &both] { assert!(group.windows(2).all(|pair| pair[0].1 == pair[1].1), "{case}: {scratches:?}"); }
                if let (Some(one), Some(both)) = (one.first(), both.first()) { assert!(one.1 < both.1, "{case}: {scratches:?}"); }
                // The whole check as a start runs it. No layer binds nothing, and the plan charges nothing for it.
                if counts.contains(&0) { assert!(check_cards(&view, cfg, bank, &[], &devices, &vec![0; cards])?.is_empty(), "{case}"); }
                let held = *counts.iter().max().context("no count")?;
                if held > 0 {
                    let checked = check_cards(&view, cfg, bank, &order[..held], &devices, &vec![usize::MAX; cards])?;
                    assert_eq!(checked.iter().map(|card| card.check.workspace.requests.map(|bytes| bytes as u64)).collect::<Vec<_>>(),
                        vec![planned.workspace[held - 1]; cards], "{case}, {held} layers");
                }
            }
        }
    }
    Ok(())
}

/// Plan and cards agree on both sides of the 61st layer, where the second package comes in. Every count from 0 to 68 at
/// 16 and 64 decode rows is the dev-tier `plan_dev_tests`.
#[test]
fn the_plan_counts_what_a_card_binds_around_the_second_package() -> Result<()> {
    plan_against_cards(&[0, 1, 60, 61, 68], &[64])
}

/// One mounted card with a layer of each activation: each layer runs the programs of its own package. The modules
/// compute nothing and record what they launch.
#[test]
fn a_card_runs_each_layer_on_the_programs_of_its_activation() -> Result<()> {
    use crate::shared::{experts::rtx::{ExpertInput, Routes, RtxExpertLayer}, memory::{device::{Allocation, Stream}, TEST}};
    use cuteafd_ffi::{expert_usage::UsagePhase, native_library_lifetime_fixture::Fixture};
    if let Err(set) = cuteafd_core::set_expert_geometry(GEOMETRY) { ensure!(set == GEOMETRY, "geometry {set:?}"); }
    let Package { dir, view, catalog } = package();
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.immediate_copies(&library)?;
    fixture.configure_memory(&library, 0, 96 << 30)?;
    let build = tempfile::tempdir_in(fixture.directory())?;
    let bank = bank(package(), build.path(), 1, 0)?;
    let capacities = bank.programs.capacities(cuteafd_core::Exl3RowPolicy::for_geometry(GEOMETRY), ROWS)?;
    let modules = install_card_programs(&bank)?;
    let device = Device { library: &library, id: 0 };
    let checked = preflight(view, &catalog.cfg, &bank, &[63, 64], &[0], &[usize::MAX])?;
    assert!(matches!(mount_cards(&[device], view, &bank, Vec::new())?.as_slice(), [None]));
    let error = mount_card_partial(device, view, &bank, checked[0].clone(), bank.rows + 1)
        .err().context("partial mount accepted a different workspace")?;
    assert!(error.to_string().contains("mount differs from preflight"));
    let mut lane = mount_cards(&[device], view, &bank, checked)?.pop().flatten().context("a card without experts")?;
    assert_eq!((lane.layers(), lane.prime_layers()), (&[63, 64][..], vec![63, 64]));
    let stream = Stream::new(device)?;
    let plane = |bytes: usize| Allocation::new(device, ROWS * bytes, TEST);
    let (wire, ids, weights) = (plane(GEOMETRY.hidden as usize * 33 / 32)?, plane(32)?, plane(32)?);
    for module in modules.iter().flatten() { Fixture::take_exl3_launches(module)?; }
    for (phase, rows) in [(UsagePhase::Decode, 1usize), (UsagePhase::Decode, 64), (UsagePhase::Prefill, 65), (UsagePhase::Prefill, ROWS)] {
        for (layer, held) in [(63usize, 0usize), (64, 1)] {
            let routes = Routes { ids: ids.buffer.ptr, weights: weights.buffer.ptr };
            // SAFETY: the planes hold `rows` rows and stay until the stream drains; no peer waits exist.
            device.run(|| unsafe { lane.enqueue_phase(phase, layer, rows, ExpertInput::Fp8K32(wire.buffer.ptr), routes, stream.raw, &mut || ()) })?;
            stream.drain()?;
            let expected = *capacities.iter().find(|&&capacity| capacity as usize >= rows).unwrap();
            for (package, modules) in modules.iter().enumerate() {
                let ran: Vec<u32> = capacities.iter().zip(modules).filter_map(|(&capacity, module)|
                    Fixture::take_exl3_launches(module).unwrap().iter().any(|launch| launch.kind == 'c').then_some(capacity)).collect();
                assert_eq!(ran, if package == held { vec![expected] } else { Vec::new() },
                    "layer {layer}, {rows} rows in {phase:?}, package {package}");
            }
        }
    }
    let _ = dir;
    Ok(())
}

/// One Spark's worker with a layer of each activation: each layer runs the programs of its own package, as a decode
/// owner and as a prefill owner. The modules compute nothing and record what they launch.
#[test]
fn a_spark_runs_each_layer_on_the_programs_of_its_activation() -> Result<()> {
    use crate::shared::experts::{execution::HostExpertExchange, exl3::{
        execution::{Exl3Epilogue, Exl3Exports, Exl3InputFormat}, fitq2::{mount_fitq2_spark_layers, residency_for_fitq2_layer},
        worker::Exl3Worker}};
    use cuteafd_core::{ExecutionOwner, OwnerExtent};
    use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
    use cuteafd_transport::{expert::{BackboneRequest, SparkWorld, EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16}, ExpertProtocolV2Request,
        ExpertProtocolV2RouteEntry, ExpertProtocolV2RowDescriptor, ExpertV2Dtype, ExpertV2SourceKind};
    if let Err(set) = cuteafd_core::set_expert_geometry(GEOMETRY) { ensure!(set == GEOMETRY, "geometry {set:?}"); }
    let Package { view, catalog, .. } = package();
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.immediate_copies(&library)?;
    fixture.configure_memory(&library, 0, 96 << 30)?;
    // A Spark: the worker binds its weights on SM121 only.
    fixture.configure_device_identity(&library, 48, 12, 1, "fixture")?;
    library.cuda_set_device(0)?;
    let build = tempfile::tempdir_in(fixture.directory())?;
    let bank = bank(package(), build.path(), 1, 2)?;
    let exports = Exl3Exports { prefill: bank.programs.prefill.into(), int8_decode: bank.programs.decode == Policy::Int8, ..Default::default() };
    let capacities = exports.capacities(ROWS as u32)?;
    let modules = ActivationClass::ALL.map(|held| {
        let directory = bank.spark_dir(held, 0);
        write_exported(&directory, held, 2, true, class(bank.routed), bank.programs, bank.rows).unwrap();
        let directories: Vec<_> = capacities.iter().map(|&capacity| exports.directory(&directory, capacity)).collect();
        install_cpu_slot_modules(&directories, held.geometry(), 2, class(bank.routed), 2).unwrap()
    });
    let packages = bank.spark_packages(&catalog.cfg, 0);
    let workspace = Exl3Worker::plan_for_packages_with_geometry(&packages.iter().collect::<Vec<_>>(), GEOMETRY, ROWS as u32, exports,
        Exl3Epilogue::Sum, Exl3InputFormat::Fp8K32)?;
    let plans = bank.spark_layers(view, 0, &[63, 64])?.into_iter()
        .map(|(layer, plan)| Ok((residency_for_fitq2_layer(V41Exl3Layer::Backbone(layer), &plan)?, plan)))
        .map(|staged: Result<_>| staged.map(|(residency, plan)| (plan, residency))).collect::<Result<Vec<_>>>()?;
    let weights = std::rc::Rc::new(mount_fitq2_spark_layers(Device { library: &library, id: 0 }, view, plans, workspace, usize::MAX)?);
    let executor = SparkWorld::canonical(2)?.topology().executor_id(0)?;
    let wire = GEOMETRY.hidden as usize * 33 / 32;
    let request = |layer: usize, rows: usize| -> Result<Vec<u8>> {
        let topk = GEOMETRY.topk;
        let mut request = ExpertProtocolV2Request::new(layer as u64, 1, layer as u32, GEOMETRY.hidden, ExpertV2Dtype::Fp8E4m3Ue8m0K32,
            (0..rows as u32).map(|row| ExpertProtocolV2RowDescriptor { row_id: row.into(), source_kind: ExpertV2SourceKind::Prefill,
                source_request_id: layer as u64, token_position: row.into(), route_offset: row * topk, route_count: topk }).collect(),
            (0..rows as u32 * topk).map(|route| ExpertProtocolV2RouteEntry { row_index: route / topk, expert_id: route % topk,
                gate_weight: 0.125 }).collect(),
            vec![0; rows * wire])?;
        request.header.flags |= EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
        Ok(request.encode()?)
    };
    let prefill = OwnerExtent { owner: ExecutionOwner::Prefill, capacity: ROWS as u32, compiled: ROWS as u32, staging_rows: ROWS as u32,
        buffered_units: 1 };
    for extent in [None, Some(prefill)] {
        let mut worker = Exl3Worker::with_packages_and_extent(&library, weights.clone(), &packages, ROWS as u32, usize::MAX, exports,
            Exl3Epilogue::Sum, None, Exl3InputFormat::Fp8K32, extent)?;
        let mut exchange = HostExpertExchange::new(ROWS as u32)?;
        let mut indices = vec![0u32; ROWS];
        for module in modules.iter().flatten() { Fixture::take_exl3_launches(module)?; }
        for rows in [1usize, 64, 65, ROWS] {
            for (resident, (layer, held)) in [(63usize, 0usize), (64, 1)].into_iter().enumerate() {
                let frame = request(layer, rows)?;
                worker.bind_layer(resident)?;
                worker.execute_host_chunks(&BackboneRequest::parse(&frame, ROWS as u32)?, executor, &mut exchange, &mut indices, 64 << 20,
                    |_| Ok(()))?;
                worker.synchronize()?;
                // As a decode owner the programs are known: the smallest that holds each launch of the request.
                let expected: std::collections::BTreeSet<u32> = bank.programs.launches(false, rows)
                    .map(|launch| *capacities.iter().find(|&&capacity| capacity as usize >= launch.len()).unwrap()).collect();
                for (package, modules) in modules.iter().enumerate() {
                    let ran: std::collections::BTreeSet<u32> = capacities.iter().zip(modules).filter_map(|(&capacity, module)|
                        Fixture::take_exl3_launches(module).unwrap().iter().any(|launch| launch.kind == 'c').then_some(capacity)).collect();
                    let case = format!("layer {layer}, {rows} rows, prefill owner {}, package {package}", extent.is_some());
                    if package != held { assert!(ran.is_empty(), "{case}: {ran:?}"); }
                    else if extent.is_none() { assert_eq!(ran, expected, "{case}"); }
                    else { assert!(!ran.is_empty(), "{case}"); }
                }
            }
        }
    }
    Ok(())
}

/// Two pairs of Sparks, each pair with half of the experts: every Spark answers under its own name among the four, and
/// its programs get the numbers of its own half. Experts of the other half have to be out of their range: they skip those.
/// Also a call that has no expert for one pair, and replies into a mapped slot, as the service asks for them.
#[test]
fn each_pair_of_four_sparks_runs_its_half_of_the_experts() -> Result<()> {
    use crate::shared::experts::{execution::HostExpertExchange, exl3::{
        execution::{Exl3Epilogue, Exl3Exports, Exl3InputFormat}, fitq2::{mount_fitq2_spark_layers, residency_for_fitq2_layer},
        worker::Exl3Worker}};
    use cuteafd_core::{ExecutionOwner, ExpertGeometry, OwnerExtent};
    use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
    use cuteafd_transport::{expert::{BackboneRequest, SparkWorld, EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16}, ExpertProtocolV2Request,
        ExpertProtocolV2RouteEntry, ExpertProtocolV2RowDescriptor, ExpertV2Dtype, ExpertV2SourceKind};
    const SPARKS: usize = 4;
    const HALF: u32 = GEOMETRY.experts / 2;
    if let Err(set) = cuteafd_core::set_expert_geometry(GEOMETRY) { ensure!(set == GEOMETRY, "geometry {set:?}"); }
    let Package { view, catalog, .. } = package();
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.immediate_copies(&library)?;
    fixture.configure_memory(&library, 0, 96 << 30)?;
    fixture.configure_device_identity(&library, 48, 12, 1, "fixture")?;
    library.cuda_set_device(0)?;
    let build = tempfile::tempdir_in(fixture.directory())?;
    let bank = bank(package(), build.path(), 1, SPARKS)?;
    let exports = Exl3Exports { prefill: bank.programs.prefill.into(), int8_decode: bank.programs.decode == Policy::Int8, ..Default::default() };
    let capacities = exports.capacities(ROWS as u32)?;
    const TOPK: u32 = GEOMETRY.topk;
    // Rows whose routes go through all experts, or strictly through contiguous EP0 (0..HALF) / EP1 (HALF..E).
    let spread = |route: u32| (route * 67) % GEOMETRY.experts;
    let first = |route: u32| (route * 67) % HALF;
    let second = |route: u32| HALF + (route * 67) % HALF;
    let weight_for = |route: u32| 0.125f32 + 0.001 * (route % 17) as f32;
    let request = |layer: usize, rows: u32, expert: &dyn Fn(u32) -> u32| -> Result<Vec<u8>> {
        let mut request = ExpertProtocolV2Request::new(layer as u64, 1, layer as u32, GEOMETRY.hidden, ExpertV2Dtype::Fp8E4m3Ue8m0K32,
            (0..rows).map(|row| ExpertProtocolV2RowDescriptor { row_id: row.into(), source_kind: ExpertV2SourceKind::Prefill,
                source_request_id: layer as u64, token_position: row.into(), route_offset: row * TOPK, route_count: TOPK }).collect(),
            (0..rows * TOPK).map(|route| ExpertProtocolV2RouteEntry { row_index: route / TOPK, expert_id: expert(route),
                gate_weight: weight_for(route) }).collect(),
            vec![0; rows as usize * GEOMETRY.hidden as usize * 33 / 32])?;
        request.header.flags |= EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
        Ok(request.encode()?)
    };
    let world = SparkWorld::canonical(SPARKS)?;
    let mut served = vec![0; GEOMETRY.experts as usize];
    let mut splits = 0;
    for rank in 0..SPARKS {
        let modules = ActivationClass::ALL.map(|held| {
            let directory = bank.spark_dir(held, rank);
            let half = ExpertGeometry { experts: HALF, ..held.geometry() };
            write_programs(&directory, held, half, 2, true, class(bank.routed), bank.programs, bank.rows).unwrap();
            let directories: Vec<_> = capacities.iter().map(|&capacity| exports.directory(&directory, capacity)).collect();
            install_cpu_slot_modules(&directories, half, 2, class(bank.routed), 2).unwrap()
        });
        let packages = bank.spark_packages(&catalog.cfg, rank);
        let workspace = Exl3Worker::plan_for_packages_with_geometry(&packages.iter().collect::<Vec<_>>(), GEOMETRY, ROWS as u32, exports,
            Exl3Epilogue::Sum, Exl3InputFormat::Fp8K32)?;
        let plans = bank.spark_layers(view, rank, &[63, 64])?.into_iter()
            .map(|(layer, plan)| Ok((residency_for_fitq2_layer(V41Exl3Layer::Backbone(layer), &plan)?, plan)))
            .map(|staged: Result<_>| staged.map(|(residency, plan)| (plan, residency))).collect::<Result<Vec<_>>>()?;
        let weights = std::rc::Rc::new(mount_fitq2_spark_layers(Device { library: &library, id: 0 }, view, plans, workspace, usize::MAX)?);
        let prefill = OwnerExtent { owner: ExecutionOwner::Prefill, capacity: ROWS as u32, compiled: ROWS as u32,
            staging_rows: ROWS as u32, buffered_units: 1 };
        for extent in [None, Some(prefill)] {
            let mut worker = Exl3Worker::with_packages_and_extent(&library, weights.clone(), &packages, ROWS as u32, usize::MAX, exports,
                Exl3Epilogue::Sum, None, Exl3InputFormat::Fp8K32, extent)?.for_rank(world, rank)?;
            let mut exchange = HostExpertExchange::new(ROWS as u32)?;
            let mut indices = vec![0u32; ROWS];
            let slot = crate::shared::memory::DeviceAllocation::new(&library, 4096 + 100 * GEOMETRY.hidden as usize * 2, crate::shared::memory::TEST)?;
            let calls: [(&str, u32, &dyn Fn(u32) -> u32, bool); 8] = [("all", 64, &spread, false), ("all", 64, &spread, true),
                ("first half", 1, &first, false), ("first half", 1, &first, true), ("second half", 1, &second, false), ("second half", 1, &second, true),
                ("first half", 100, &first, true), ("second half", 100, &second, true)];
            for ((resident, (layer, held)), (name, rows, expert, mapped)) in [(63usize, 0usize), (64, 1)].into_iter().enumerate()
                .flat_map(|layer| calls.map(|call| (layer, call))) {
                for module in modules.iter().flatten() { Fixture::take_exl3_launches(module)?; }
                let frame = request(layer, rows, expert)?;
                let request = BackboneRequest::parse(&frame, ROWS as u32)?;
                let executor = world.topology().executor_id(rank)?;
                worker.bind_layer(resident)?;
                let case = format!("rank {rank}, layer {layer}, prefill owner {}, experts {name}, mapped {mapped}", extent.is_some());
                if mapped {
                    // SAFETY: the slot and the request live through `synchronize`.
                    let reply = unsafe { worker.execute_mapped_request(&request, executor, &mut exchange, slot.buffer, None)? };
                    assert!(reply.is_some(), "{case}: no reply in the slot");
                } else {
                    worker.execute_host_chunks(&request, executor, &mut exchange, &mut indices, 64 << 20, |_| Ok(()))?;
                }
                worker.synchronize()?;
                let launches: Vec<_> = modules[held].iter().flat_map(|module| Fixture::take_exl3_launches(module).unwrap()).collect();
                let routed: Vec<_> = launches.iter().filter(|launch| launch.kind == 'r').collect();
                assert_eq!(routed.iter().map(|launch| launch.rows).sum::<usize>(), rows as usize, "{case}: {routed:?}");
                if extent.is_none() && rows == 100 {
                    // Both launches use the same m64 module, so the fixture records them in execution order.
                    let [head, tail] = routed.as_slice() else { anyhow::bail!("{case}: expected two launches, got {routed:?}") };
                    assert_eq!((head.rows, tail.rows), (64, 36), "{case}");
                    let id_bytes = head.rows * TOPK as usize * std::mem::size_of::<i32>();
                    assert_eq!(tail.ptrs[0], head.ptrs[0] + id_bytes, "{case}: second launch expert IDs");
                    splits += 1;
                }
                // SAFETY: the stand-in's device memory is host memory; the worker keeps these numbers until its next request.
                let ids = unsafe { std::slice::from_raw_parts(routed[0].ptrs[0] as *const i32, (rows * TOPK) as usize) };
                let (_, weights_buf) = worker.census_views().into_iter().find(|(n, _)| n == "input.route_weights")
                    .context("missing input.route_weights view")?;
                let mut weight_bytes = vec![0u8; (rows * TOPK) as usize * std::mem::size_of::<f32>()];
                library.copy_d2h_quiescent(&mut weight_bytes, weights_buf)?;
                let ep_rank = rank / 2;
                for (route, (&id, raw_w)) in ids.iter().zip(weight_bytes.chunks_exact(4)).enumerate() {
                    let asked = expert(route as u32);
                    let expected = cuteafd_core::tp_units::fitq_ep_translate_route(
                        asked as i32, GEOMETRY.experts as usize, 2, ep_rank,
                    );
                    assert_eq!(id, expected, "{case}: expert {asked} arrives as {id}");
                    if id >= 0 { served[asked as usize] += 1; }
                    // Gate weights stay bit-for-bit untouched even for foreign (-1) routes (#1505 DESIGN §8c).
                    let got_w = f32::from_ne_bytes(raw_w.try_into().unwrap());
                    assert_eq!(got_w.to_bits(), weight_for(route as u32).to_bits(), "{case}: route {route} weight mutated");
                }
            }
        }
    }
    // Decode runs 100 rows as 64 and 36: two calls in two layers on every Spark.
    assert_eq!(splits, 2 * 2 * SPARKS);
    // Two owners, two layers, the two Sparks of a pair and both kinds of reply: every route was run 16 times.
    let mut asked = vec![0; GEOMETRY.experts as usize];
    for route in 0..64 * TOPK { asked[spread(route) as usize] += 16; }
    for route in 0..TOPK { for expert in [first(route), second(route)] { asked[expert as usize] += 16; } }
    // The calls of 100 rows only asked for replies in the slot.
    for route in 0..100 * TOPK { for expert in [first(route), second(route)] { asked[expert as usize] += 8; } }
    assert_eq!(served, asked);
    Ok(())
}

/// #1505 DESIGN §6 (b), (g), (h), (i): uneven EP Spark worlds (3 = EP3xTP1: 171/171/170, 5 = EP1xTP5: 512,
/// 6 = EP3xTP2: 171/171/170, 7 = EP7xTP1: 74 + 6x73) bind short groups with Method C (real descriptor/rotation
/// count, trailing -1 in global_to_combined, no repeated descriptor entry), drop foreign routes on group 0 and
/// short groups while preserving gate weights bit-for-bit, and run whole waves with zero local routes cleanly.
#[test]
fn uneven_ep_worlds_3_5_6_7_short_groups_foreign_routes_and_empty_waves() -> Result<()> {
    use crate::shared::experts::{execution::HostExpertExchange, exl3::{
        execution::{Exl3Epilogue, Exl3Exports, Exl3InputFormat}, fitq2::{mount_fitq2_spark_layers, residency_for_fitq2_layer},
        worker::Exl3Worker}};
    use cuteafd_core::{tp_units, ExecutionOwner, ExpertGeometry, OwnerExtent};
    use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
    use cuteafd_transport::{expert::{BackboneRequest, SparkWorld, EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16}, ExpertProtocolV2Request,
        ExpertProtocolV2RouteEntry, ExpertProtocolV2RowDescriptor, ExpertV2Dtype, ExpertV2SourceKind};

    if let Err(set) = cuteafd_core::set_expert_geometry(GEOMETRY) { ensure!(set == GEOMETRY, "geometry {set:?}"); }
    let Package { view, catalog, .. } = package();
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.immediate_copies(&library)?;
    fixture.configure_memory(&library, 0, 96 << 30)?;
    fixture.configure_device_identity(&library, 48, 12, 1, "fixture")?;
    library.cuda_set_device(0)?;
    const TOPK: u32 = GEOMETRY.topk;
    let total_experts = GEOMETRY.experts as usize;
    let weight_for = |route: u32| 0.0625f32 + 0.003 * (route % 23) as f32;
    let build_request = |layer: usize, rows: u32, kind: ExpertV2SourceKind, expert: &dyn Fn(u32) -> u32| -> Result<Vec<u8>> {
        let mut request = ExpertProtocolV2Request::new(layer as u64, 1, layer as u32, GEOMETRY.hidden, ExpertV2Dtype::Fp8E4m3Ue8m0K32,
            (0..rows).map(|row| ExpertProtocolV2RowDescriptor { row_id: row.into(), source_kind: kind,
                source_request_id: layer as u64, token_position: row.into(), route_offset: row * TOPK, route_count: TOPK }).collect(),
            (0..rows * TOPK).map(|route| ExpertProtocolV2RouteEntry { row_index: route / TOPK, expert_id: expert(route),
                gate_weight: weight_for(route) }).collect(),
            vec![0; rows as usize * GEOMETRY.hidden as usize * 33 / 32])?;
        request.header.flags |= EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
        Ok(request.encode()?)
    };

    for (sparks, want_ep, want_tp) in [(3usize, 3usize, 1usize), (5, 1, 5), (6, 3, 2), (7, 7, 1)] {
        let split = tp_units::fitq_spark_split(sparks, GEOMETRY.intermediate as usize)?;
        assert_eq!((split.ep, split.tp), (want_ep, want_tp), "{sparks} Sparks split");
        let compiled_experts = tp_units::fitq_ep_compiled_experts(total_experts, split.ep)?;
        let build = tempfile::tempdir_in(fixture.directory())?;
        let bank = bank(package(), build.path(), 1, sparks)?;
        let exports = Exl3Exports { prefill: bank.programs.prefill.into(), int8_decode: bank.programs.decode == Policy::Int8, ..Default::default() };
        let capacities = exports.capacities(ROWS as u32)?;
        let world = SparkWorld::canonical(sparks)?;

        let spread = |route: u32| (route * 73) % GEOMETRY.experts;
        let only_group0 = |route: u32| ((route * 13) % (GEOMETRY.experts / split.ep as u32)) * split.ep as u32;
        let only_last_group = |route: u32| {
            let last_count = tp_units::fitq_ep_group_size(total_experts, split.ep, split.ep - 1).unwrap() as u32;
            ((route * 13) % last_count) * split.ep as u32 + (split.ep - 1) as u32
        };

        let mut served_spread = vec![0usize; total_experts];
        let mut saw_short_group = false;
        let mut saw_empty_wave_group0 = false;
        let mut saw_empty_wave_short = false;

        for rank in 0..sparks {
            let (ep_rank, _) = split.rank_coords(rank)?;
            let real_experts = tp_units::fitq_ep_group_size(total_experts, split.ep, ep_rank)?;
            let is_short = real_experts < compiled_experts;
            if is_short { saw_short_group = true; }

            let modules = ActivationClass::ALL.map(|held| {
                let directory = bank.spark_dir(held, rank);
                let compiled_geom = ExpertGeometry { experts: compiled_experts as u32, ..held.geometry() };
                write_programs(&directory, held, compiled_geom, split.tp, true, class(bank.routed), bank.programs, bank.rows).unwrap();
                let directories: Vec<_> = capacities.iter().map(|&capacity| exports.directory(&directory, capacity)).collect();
                install_cpu_slot_modules(&directories, compiled_geom, split.tp, class(bank.routed), 2).unwrap()
            });
            let packages = bank.spark_packages(&catalog.cfg, rank);
            let workspace = Exl3Worker::plan_for_packages_with_geometry(&packages.iter().collect::<Vec<_>>(), GEOMETRY, ROWS as u32, exports,
                Exl3Epilogue::Sum, Exl3InputFormat::Fp8K32)?;
            let staged_layers = bank.spark_layers(view, rank, &[63, 64])?;
            for (_, plan) in &staged_layers {
                // Method C (#1505 DESIGN §8b): real descriptor count (NO repeated descriptor entry),
                // compiled-length global_to_combined ending in -1 for short groups.
                assert_eq!(plan.experts, real_experts, "{sparks} Sparks rank {rank}");
                assert_eq!(plan.descriptor_map.len(), 3 * real_experts, "{sparks} Sparks rank {rank}");
                assert_eq!(plan.global_to_combined.len(), compiled_experts, "{sparks} Sparks rank {rank}");
                assert_eq!(plan.global_to_combined[..real_experts].iter().copied().collect::<Vec<_>>(),
                    (0..real_experts as i32).collect::<Vec<_>>());
                assert!(plan.global_to_combined[real_experts..].iter().all(|&v| v == -1));
                if is_short {
                    assert_eq!(plan.global_to_combined.last().copied(), Some(-1));
                }
            }
            let plans = staged_layers.into_iter()
                .map(|(layer, plan)| Ok((residency_for_fitq2_layer(V41Exl3Layer::Backbone(layer), &plan)?, plan)))
                .map(|staged: Result<_>| staged.map(|(residency, plan)| (plan, residency))).collect::<Result<Vec<_>>>()?;
            let weights = std::rc::Rc::new(mount_fitq2_spark_layers(Device { library: &library, id: 0 }, view, plans, workspace, usize::MAX)?);
            let prefill = OwnerExtent { owner: ExecutionOwner::Prefill, capacity: ROWS as u32, compiled: ROWS as u32,
                staging_rows: ROWS as u32, buffered_units: 1 };
            for (extent, kind, rows) in [(None, ExpertV2SourceKind::Decode, 1u32), (Some(prefill), ExpertV2SourceKind::Prefill, 16u32)] {
                let mut worker = Exl3Worker::with_packages_and_extent(&library, weights.clone(), &packages, ROWS as u32, usize::MAX, exports,
                    Exl3Epilogue::Sum, None, Exl3InputFormat::Fp8K32, extent)?.for_rank(world, rank)?;
                let mut exchange = HostExpertExchange::new(ROWS as u32)?;
                let mut indices = vec![0u32; ROWS];
                let calls: [(&str, &dyn Fn(u32) -> u32); 3] = [
                    ("spread", &spread), ("only_group0", &only_group0), ("only_last_group", &only_last_group),
                ];
                for (name, expert) in calls {
                    for module in modules.iter().flatten() { Fixture::take_exl3_launches(module)?; }
                    let frame = build_request(63, rows, kind, expert)?;
                    let req = BackboneRequest::parse(&frame, ROWS as u32)?;
                    let executor = world.topology().executor_id(rank)?;
                    worker.bind_layer(0)?;
                    worker.execute_host_chunks(&req, executor, &mut exchange, &mut indices, 64 << 20, |_| Ok(()))?;
                    worker.synchronize()?;
                    let launches: Vec<_> = modules[0].iter().flat_map(|m| Fixture::take_exl3_launches(m).unwrap()).collect();
                    let routed: Vec<_> = launches.iter().filter(|l| l.kind == 'r').collect();
                    assert_eq!(routed.iter().map(|l| l.rows).sum::<usize>(), rows as usize,
                        "{sparks} Sparks rank {rank} {kind:?} {name}");
                    let ids = unsafe { std::slice::from_raw_parts(routed[0].ptrs[0] as *const i32, (rows * TOPK) as usize) };
                    let (_, weights_buf) = worker.census_views().into_iter().find(|(n, _)| n == "input.route_weights")
                        .context("missing input.route_weights view")?;
                    let mut weight_bytes = vec![0u8; (rows * TOPK) as usize * std::mem::size_of::<f32>()];
                    library.copy_d2h_quiescent(&mut weight_bytes, weights_buf)?;
                    let mut local_hits = 0usize;
                    for (route, (&id, raw_w)) in ids.iter().zip(weight_bytes.chunks_exact(4)).enumerate() {
                        let asked = expert(route as u32) as usize;
                        let expected = tp_units::fitq_ep_translate_route(asked as i32, total_experts, split.ep, ep_rank);
                        assert_eq!(id, expected, "{sparks} Sparks rank {rank} {kind:?} {name} route {route} expert {asked}");
                        if id >= 0 {
                            assert!((id as usize) < real_experts);
                            local_hits += 1;
                            if name == "spread" && kind == ExpertV2SourceKind::Prefill {
                                served_spread[asked] += 1;
                            }
                        }
                        let got_w = f32::from_ne_bytes(raw_w.try_into().unwrap());
                        assert_eq!(got_w.to_bits(), weight_for(route as u32).to_bits(),
                            "{sparks} Sparks rank {rank} {kind:?} {name} route {route} weight mutated");
                    }
                    // Whole wave with zero local routes must arrive as all -1 and complete cleanly!
                    if split.ep > 1 && name == "only_last_group" && ep_rank == 0 {
                        assert_eq!(local_hits, 0, "group 0 must see 0 local routes on only_last_group");
                        saw_empty_wave_group0 = true;
                    }
                    if is_short && name == "only_group0" {
                        assert_eq!(local_hits, 0, "short group {ep_rank} must see 0 local routes on only_group0");
                        saw_empty_wave_short = true;
                    }
                }
            }
        }
        // Union of local routes across all ranks hits every requested expert exactly `tp` times!
        let mut expected_spread = vec![0usize; total_experts];
        for route in 0..16 * TOPK { expected_spread[spread(route) as usize] += split.tp; }
        assert_eq!(served_spread, expected_spread, "{sparks} Sparks union of local routes");
        if split.ep > 1 {
            assert!(saw_short_group, "{sparks} Sparks (512 % {} != 0) must exercise short group", split.ep);
            assert!(saw_empty_wave_group0, "{sparks} Sparks must exercise empty wave on group 0");
            assert!(saw_empty_wave_short, "{sparks} Sparks must exercise empty wave on short group");
        }
    }
    Ok(())
}

/// The Sparks are admitted with the workspace of the packages whose layers they hold, whether their programs are
/// installed here or only on the Sparks: both packages for layers 60 to 71, the clamped one alone for 64 to 71.
#[test]
fn sparks_are_admitted_with_the_packages_of_the_layers_they_hold() -> Result<()> {
    use cuteafd_core::{SparkEndpoint, SparkIngress};
    use cuteafd_loader_ling33::families::ling33::routed::spark_executions;
    let Package { view, catalog, .. } = package();
    let build = tempfile::tempdir()?;
    let installed = bank(package(), build.path(), 1, 2)?;
    assert!(installed.sparks_installed);
    for rank in 0..2 {
        for held in ActivationClass::ALL {
            write_exported(&installed.spark_dir(held, rank), held, 2, true, class(installed.routed), installed.programs, installed.rows)?;
        }
    }
    let model = ModelAdmission::for_clients(GEOMETRY, SparkEndpoint { ring_depth: None, capacity: ROWS as u32,
        ingress: SparkIngress::Fp8K32, partial_reply_bytes: None }, cuteafd_loader_plan::plan::layout::configured_spark_rings()?, 1,
        spark_executions(ROWS, 64, 1, installed.programs)?)?;
    for bank in [installed.clone(), RoutedBank { sparks_installed: false, ..installed }] {
        let admit = |first: usize| -> Result<Vec<u64>> {
            let working = SparkWorkingSet { rtx_layers: (4..first).collect(), spark_layers: (first..72).collect(), spark_ranks: 2,
                ..Default::default() };
            let admitted = admit_sparks(view, &catalog.cfg, &bank, &working, model.clone(), &[110 << 30; 2])?;
            assert_eq!(admitted.execution_owners_are_upper_bounds(), !bank.sparks_installed);
            let owners = admitted.execution_owners().context("the admission keeps no workspace")?;
            let held = classes_for_layers(&catalog.cfg, &working.spark_layers);
            (0..2).map(|rank| {
                let planned = bank.spark_workspace_for(rank, &model.executions, &held)?.total().context("overflow")?;
                assert_eq!(owners[rank].total(), Some(planned), "rank {rank}, layers from {first}");
                Ok(planned)
            }).collect()
        };
        let (both, clamped, plain_too) = (admit(60)?, admit(64)?, admit(63)?);
        for rank in 0..2 {
            assert!(both[rank] > clamped[rank], "rank {rank}: {} for both packages, {} for one", both[rank], clamped[rank]);
            assert_eq!(plain_too[rank], both[rank], "rank {rank}");
        }
        // No layer left for the Sparks is not an admission.
        let none = SparkWorkingSet { rtx_layers: (4..72).collect(), spark_ranks: 2, ..Default::default() };
        let error = format!("{:#}", admit_sparks(view, &catalog.cfg, &bank, &none, model.clone(), &[110 << 30; 2]).err().context("admitted")?);
        assert!(error.contains("none of Ling-3.3's expert layers"), "{error}");
    }
    Ok(())
}
