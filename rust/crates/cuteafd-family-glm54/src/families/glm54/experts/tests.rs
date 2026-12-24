use super::*;
use crate::families::glm54::schedule::{Op, Schedule};
use crate::shared::prefill_pipeline::{prefill_schedule, Step, Unit};
use cuteafd_loader_glm54::families::glm54::{routed::{onboard_order, RoutedRequest}, testing, Catalog};
use crate::shared::experts::rtx::exl3::fitq2::fixture::write_slot_programs;
use cuteafd_loader_io::formats::fitq2::slots::SlotClass;
use cuteafd_loader_placement::formats::fitq2::Fitq2RoutedPrograms;
use cuteafd_loader_placement::plan::{checkpoint::CoreView, fitq_decode, fitq_prefill::Request};
use std::collections::BTreeMap;
use std::sync::OnceLock;

fn class(routed: Fitq2RoutedPrograms) -> SlotClass {
    let Fitq2RoutedPrograms::Slots(slots) = routed else { panic!("GLM-5.4 has slot programs only") };
    slots.class
}

struct Package { dir: tempfile::TempDir, view: CheckpointView, catalog: Catalog, plan: LayerPlan }

fn package() -> &'static Package {
    static PACKAGE: OnceLock<Package> = OnceLock::new();
    PACKAGE.get_or_init(|| {
        let dir = tempfile::tempdir().unwrap();
        testing::write(dir.path(), |_| {});
        let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
        let catalog = Catalog::open(&view).unwrap();
        let plan = LayerPlan::new(&catalog.cfg);
        Package { dir, view, catalog, plan }
    })
}

#[test]
fn cards_hold_a_looped_layer_once_and_bind_the_planned_bytes() -> Result<()> {
    let Package { dir, view, catalog, plan } = package();
    let programs = testing::write_programs(dir.path(), catalog.routed_programs(view)?, &[1, 2], &[]);
    for cards in [1usize, 2] {
        let bank = RoutedBank::open(view, catalog, &RoutedRequest { programs: &programs, cards, sparks: 0, rows: 4096,
            decode_rows: 64, prefill: Request::Auto, decode: fitq_decode::Request::AUTO })?;
        write_slot_programs(&bank.card_dir(), GEOMETRY, cards, class(bank.routed), bank.tile_order, PROGRAMS, false, 4096)?;
        let devices: Vec<i32> = (0..cards as i32).collect();
        let check = |layers: &[usize], budget: usize| check_cards(view, &bank, layers, &devices, &vec![budget; cards]);
        let workspace: usize = bank.card_workspace()?.iter().sum();
        let arena = |layers: &[usize]| -> Result<usize> { Ok(check(layers, usize::MAX)?[0].check.arena_bytes) };
        // Physical 26 and 53 run twice per step, 25 and 54 once.
        let (looped, single) = (arena(&[26, 53])?, arena(&[25, 54])?);
        assert_eq!(looped, single);
        assert_eq!([26, 53, 25, 54].map(calls_per_layer(plan)), [2, 2, 1, 1]);
        let checked = check(&[26, 53], looped + workspace)?;
        assert_eq!(checked.len(), cards);
        for (rank, card) in checked.iter().enumerate() {
            assert_eq!((card.check.rank, card.check.required_budget_bytes), (rank, looped + workspace));
            assert_eq!(card.check.workspace.policy, PROGRAMS);
        }
        let error = format!("{:#}", check(&[26, 53], looped + workspace - 1).unwrap_err());
        assert!(error.contains("exceeds admitted budget"), "{error}");
        assert!(check(&[], 0)?.is_empty());
        assert!(mount_cards(&[], view, &bank, checked).is_err());
    }
    Ok(())
}

fn units(count: usize, waves: usize, layers: usize) -> Vec<Unit> {
    (0..count).map(|index| Unit { index, sequence: 0, segments: Vec::new(), rows: index * 4096..(index + 1) * 4096,
        layers: 0..layers, slot: index % waves, barrier: false }).collect()
}

/// Runs a prefill and answers every wave with the routes and rows it was sent. `key` names what the engine keeps per
/// call while the wave is out; two calls under one key overwrite each other. Returns the calls of every unit in order.
fn run<K: Ord>(plan: &LayerPlan, routes: &[FfnRoute], waves: usize, key: impl Fn(usize, usize) -> K)
    -> Result<Vec<Vec<usize>>> {
    let units = units(4, waves, plan.layers.len());
    let mut kept = BTreeMap::new();
    let mut calls = vec![Vec::new(); units.len()];
    let (mut sent, mut landed) = (0usize, 0usize);
    for step in prefill_schedule(routes, &units, waves)? {
        match step {
            Step::Send { layer, unit } => {
                sent += 1;
                ensure!(sent - landed <= waves, "{} waves are out", sent - landed);
                ensure!(kept.insert(key(units[unit].slot, layer), (unit, layer)).is_none(), "a wave overwrote another");
            }
            Step::Land { layer, unit } => {
                landed += 1;
                ensure!(kept.remove(&key(units[unit].slot, layer)) == Some((unit, layer)), "another wave's reply");
                calls[unit].push(layer);
            }
            Step::Local { layer, unit } => calls[unit].push(layer),
            _ => {}
        }
    }
    ensure!(sent == landed && kept.is_empty(), "waves left over");
    Ok(calls)
}

#[test]
fn every_unit_calls_every_layer_in_logical_order_wherever_its_experts_are() -> Result<()> {
    let Package { catalog, plan, .. } = package();
    let order = onboard_order(catalog, plan);
    let moe = |layer: usize| catalog.cfg.is_moe(layer);
    for onboarded in [0, 1, 27, 28, 40, 75] {
        let routes = routes(plan, moe, &order[..onboarded]);
        // Both calls of a looped layer go to the same place, and every expert layer has one.
        for layer in 26..54 { assert_eq!(routes[layer], routes[layer + 28], "layer {layer}"); }
        let remote = routes.iter().filter(|route| **route == FfnRoute::Spark).count();
        assert_eq!(remote, 103 - order[..onboarded].iter().map(|&layer| calls_per_layer(plan)(layer)).sum::<usize>());
        for waves in 1..=4 {
            let calls = run(plan, &routes, waves, |slot, layer| (slot, layer))?;
            assert!(calls.iter().all(|unit| unit.iter().copied().eq(0..106)), "{onboarded} layers, {waves} waves");
        }
    }
    // Routes by physical layer have no entry for the second cycle's end or the coda.
    let physical = vec![FfnRoute::Spark; 78];
    assert!(run(plan, &physical, 2, |slot, layer| (slot, layer)).is_err());
    // Waves of units in flight need the unit in their key.
    let all = routes(plan, moe, &[]);
    assert!(run(plan, &all, 2, |_, _| ()).unwrap_err().to_string().contains("overwrote"));
    Ok(())
}

/// The engine's own list calls the same layers in the same order.
#[test]
fn a_step_sends_each_expert_call_once() {
    let Package { catalog, plan, .. } = package();
    let schedule = Schedule::new(&catalog.cfg, plan, &[]);
    let mut waiting = None;
    let mut calls = Vec::new();
    for op in &schedule.ops {
        match *op {
            Op::SendExperts { logical, physical } => assert!(waiting.replace((logical, physical)).is_none()),
            Op::LandExperts { logical, physical } => {
                assert_eq!(waiting.take(), Some((logical, physical)));
                calls.push((logical, physical));
            }
            _ => {}
        }
    }
    let expected = plan.layers.iter().filter(|layer| catalog.cfg.is_moe(layer.physical))
        .map(|layer| (layer.logical, layer.physical)).collect::<Vec<_>>();
    assert_eq!(calls, expected);
    assert_eq!(calls.len(), 103);
}

#[test]
fn sparks_are_admitted_with_int8_decode_within_their_budget() -> Result<()> {
    use cuteafd_core::{SparkEndpoint, SparkIngress};
    use cuteafd_loader_glm54::families::glm54::routed::spark_executions;
    let Package { view, catalog, .. } = package();
    let build = tempfile::tempdir()?;
    // This build has the first package's Spark programs, and none for four Sparks.
    let programs = testing::write_programs(build.path(), catalog.routed_programs(view)?, &[1], &[2]);
    let model = |rows: usize, decode_rows: usize| ModelAdmission::for_clients(GEOMETRY, SparkEndpoint { ring_depth: None,
        capacity: rows as u32, ingress: SparkIngress::Fp8K32, partial_reply_bytes: None },
        cuteafd_loader_plan::plan::layout::configured_spark_rings()?, 1, spark_executions(rows, decode_rows, 1)?);
    for sparks in [2usize, 4] {
        let bank = RoutedBank::open(view, catalog, &RoutedRequest { programs: &programs, cards: 1, sparks, rows: 4096,
            decode_rows: 64, prefill: Request::Auto, decode: fitq_decode::Request::AUTO })?;
        assert_eq!(bank.sparks_installed, sparks == 2);
        for rank in (0..sparks).filter(|_| bank.sparks_installed) {
            write_slot_programs(&bank.spark_dir(rank), GEOMETRY, sparks, class(bank.routed), bank.tile_order, PROGRAMS, true, 4096)?;
        }
        // The looped layers are on the card, so the Sparks hold two separate ranges.
        let working = SparkWorkingSet { rtx_layers: vec![26, 53], spark_layers: vec![3, 25, 54, 77], spark_ranks: sparks,
            ..Default::default() };
        let admit = |working: &SparkWorkingSet, model: ModelAdmission, budget: usize|
            admit_sparks(view, &bank, working, model, &vec![budget; sparks]);
        admit(&working, model(4096, 64)?, 110 << 30)?;
        assert!(admit(&working, model(4096, 64)?, 1 << 30).is_err(), "a budget the experts do not fit in");
        assert!(admit(&working, model(1024, 64)?, 110 << 30).is_err(), "programs checked for other batches");
        let unsorted = SparkWorkingSet { spark_layers: vec![54, 3], ..working.clone() };
        assert!(admit(&unsorted, model(4096, 64)?, 110 << 30).is_err(), "layers out of order");
        assert!(admit_sparks(view, &bank, &working, model(4096, 64)?, &[110 << 30]).is_err(), "one budget");
    }
    Ok(())
}
