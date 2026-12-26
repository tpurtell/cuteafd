use super::*;
use crate::shared::experts::rtx::exl3::fitq2::fixture::{install_cpu_slot_modules, write_slot_programs};
use cuteafd_loader_io::formats::fitq2::slots::SlotClass;
use cuteafd_loader_ling33::families::ling33::{catalog::Catalog, routed::{RoutedRequest, GEOMETRY}, testing};
use cuteafd_loader_placement::formats::fitq2::Fitq2RoutedPrograms;
use cuteafd_loader_placement::plan::{checkpoint::CoreView, fitq_decode, fitq_prefill::Request};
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

fn class(routed: Fitq2RoutedPrograms) -> SlotClass {
    let Fitq2RoutedPrograms::Slots(slots) = routed else { panic!("Ling-3.3 has slot programs only") };
    slots.class
}

/// The programs of both activations for `cards` cards in `build`, with the buffers the exporter writes.
fn bank(package: &Package, build: &std::path::Path, cards: usize, sparks: usize) -> Result<RoutedBank> {
    let routed = package.catalog.routed_programs(&package.view)?;
    let programs = testing::write_routed_packages(build, routed, &[cards], &[2], true);
    let bank = RoutedBank::open(&package.view, &package.catalog, &RoutedRequest { programs: &programs, cards, sparks, rows: ROWS,
        decode_rows: 64, prefill: Request::Auto, decode: fitq_decode::Request::AUTO })?;
    for held in ActivationClass::ALL {
        let directory = bank.card_dir(held);
        write_slot_programs(&directory, held.geometry(), cards, class(routed), bank.tile_order, bank.programs, false, ROWS)?;
        // The fixture writes every gated activation as plain SiLU.
        if held == ActivationClass::Clamp10 {
            for capacity in bank.programs.capacities(cuteafd_core::Exl3RowPolicy::for_geometry(GEOMETRY), ROWS)? {
                let record = directory.join(bank.programs.export(capacity)).join("v41_exl3.json");
                let mut manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(&record)?)?;
                manifest["activation"] = "silu_post_clamp".into();
                std::fs::write(&record, serde_json::to_vec(&manifest)?)?;
            }
        }
    }
    Ok(bank)
}

#[test]
fn the_packages_cover_every_expert_layer_by_its_activation() -> Result<()> {
    let Package { view, catalog, .. } = package();
    let build = tempfile::tempdir()?;
    let bank = bank(package(), build.path(), 1, 0)?;
    let packages = card_packages(&catalog.cfg, &bank);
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
        let workspace: usize = bank.card_workspace()?.iter().sum();
        let arena = check(&[4, 63], usize::MAX)?[0].check.arena_bytes;
        let checked = check(&[4, 63], arena + workspace)?;
        assert_eq!(checked.len(), cards);
        for (rank, card) in checked.iter().enumerate() {
            assert_eq!((card.check.rank, card.check.required_budget_bytes), (rank, arena + workspace));
            assert_eq!((card.check.workspace.policy, &card.check.packages), (bank.programs, &card_packages(&catalog.cfg, &bank)));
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
#[ignore = "#1394: T4 counts one package's workspace at every onboarded count; from layer 64 on a card binds both (#1398)"]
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
    let routed = catalog.routed_programs(view)?;
    let capacities = bank.programs.capacities(cuteafd_core::Exl3RowPolicy::for_geometry(GEOMETRY), ROWS)?;
    let modules = ActivationClass::ALL.map(|held| {
        let directories: Vec<_> = capacities.iter().map(|&capacity| bank.card_dir(held).join(bank.programs.export(capacity))).collect();
        install_cpu_slot_modules(&directories, held.geometry(), 1, class(routed), 4).unwrap()
    });
    let device = Device { library: &library, id: 0 };
    let checked = preflight(view, &catalog.cfg, &bank, &[63, 64], &[0], &[usize::MAX])?;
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

/// The Sparks' admission takes one package. While they hold layers of both activations it is refused by name.
#[test]
fn sparks_with_layers_of_both_activations_are_refused_by_name() -> Result<()> {
    use cuteafd_core::{SparkEndpoint, SparkIngress};
    use cuteafd_loader_ling33::families::ling33::routed::spark_executions;
    let Package { view, catalog, .. } = package();
    let build = tempfile::tempdir()?;
    let bank = bank(package(), build.path(), 1, 2)?;
    let model = ModelAdmission::for_clients(GEOMETRY, SparkEndpoint { ring_depth: None, capacity: ROWS as u32,
        ingress: SparkIngress::Fp8K32, partial_reply_bytes: None }, cuteafd_loader_plan::plan::layout::configured_spark_rings()?, 1,
        spark_executions(ROWS, 64, 1, bank.programs)?);
    let working = SparkWorkingSet { rtx_layers: (4..60).collect(), spark_layers: (60..72).collect(), spark_ranks: 2, ..Default::default() };
    let error = format!("{:#}", admit_sparks(view, &catalog.cfg, &bank, &working, model?, &[110 << 30; 2]).err().context("admitted")?);
    assert!(error.contains("both activations") && error.contains("#1398"), "{error}");
    Ok(())
}
