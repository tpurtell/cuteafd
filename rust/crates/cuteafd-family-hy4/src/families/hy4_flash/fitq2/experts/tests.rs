use super::*;
use crate::shared::{
    experts::rtx::exl3::fitq2::fixture::{write_rtx_slot_package, write_slot_a8_decode},
    placement::fitq2_fixture::write_spark_fitq2_slot_package,
};
use cuteafd_core::{Exl3RowPolicy, SparkReplyFormat};
use cuteafd_loader_io::formats::fitq2::slots::SlotClass;
use cuteafd_loader_hy4::families::hy4_flash::fitq2::{fixture, routed::{package_name, RoutedRequest}};
use cuteafd_loader_placement::{
    formats::fitq2::{ExpertTileOrder, Fitq2RoutedPrograms},
    plan::{checkpoint::CoreView, fitq_prefill::{Policy, Request}},
};
use std::path::{Path, PathBuf};

const ORDER: ExpertTileOrder = ExpertTileOrder::InputMajor;
const LAYERS: [usize; 2] = [1, 41];

struct Package {
    dir: tempfile::TempDir,
    view: CheckpointView,
    catalog: Catalog,
}

fn package(code: impl Fn(&str) -> Option<&'static str>) -> Package {
    let dir = tempfile::tempdir().unwrap();
    fixture::write_with(dir.path(), code, |_| {});
    let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
    let catalog = Catalog::open(&view).unwrap();
    Package { dir, view, catalog }
}

impl Package {
    /// Install this package's programs for one and two cards and, if asked, for every number of Sparks.
    fn install(&self, name: &str, sparks: bool, rows: usize) -> PathBuf {
        let root = self.dir.path().join(name);
        write_expert_programs(&root, self.catalog.routed_programs().unwrap(), sparks, rows);
        let programs = root.join("PROGRAMS.json");
        std::fs::write(&programs, b"{}").unwrap();
        programs
    }

    fn bank(&self, programs: &Path, cards: usize, sparks: usize, rows: usize, prefill: Request) -> RoutedBank {
        self.bank_decoding(programs, cards, sparks, rows, prefill, Policy::Exact)
    }

    fn bank_decoding(&self, programs: &Path, cards: usize, sparks: usize, rows: usize, prefill: Request, decode: Policy)
        -> RoutedBank {
        RoutedBank::open(&self.view, &self.catalog, &RoutedRequest { programs, cards, sparks, rows, decode_rows: 64,
            prefill, decode, prefill_reply: SparkReplyFormat::Bf16 }).unwrap()
    }
}

/// The experts' programs beside `root/PROGRAMS.json`, as an export writes them.
pub(in crate::families::hy4_flash::fitq2) fn write_expert_programs(root: &Path, routed: Fitq2RoutedPrograms, sparks: bool, rows: usize) {
    let Fitq2RoutedPrograms::Slots(slots) = routed else { panic!("Hy4-flash has slot programs only") };
    let package = root.join("exl3").join(package_name(routed));
    let caps = Exl3RowPolicy::for_geometry(GEOMETRY).capacities(rows).unwrap();
    // The INT8 decode of a class H package is class X's.
    let classes = [slots.class, if slots.class == SlotClass::H { SlotClass::X } else { slots.class }];
    for cards in [1, 2] {
        let layout = package.join(format!("rtx-tp{cards}"));
        write_rtx_slot_package(&layout, GEOMETRY, cards, slots.class, ORDER, [12, 0], "fp32", &caps, true, true).unwrap();
        write_slot_a8_decode(&layout, GEOMETRY, cards, classes, ORDER, false).unwrap();
    }
    for (world, rank) in [1, 2, 4].into_iter().filter(|_| sparks).flat_map(|world| (0..world).map(move |rank| (world, rank))) {
        let layout = package.join(format!("tp{world}-rank{rank}"));
        write_spark_fitq2_slot_package(&layout, GEOMETRY, world, 1, slots.class, ORDER, &caps, "bf16", true).unwrap();
        write_slot_a8_decode(&layout, GEOMETRY, world, classes, ORDER, true).unwrap();
    }
}

fn fq4(name: &str) -> Option<&'static str> {
    name.contains(".mlp.experts.").then_some("fq4")
}

fn half(name: &str) -> Option<&'static str> {
    let (_, tail) = name.split_once(".mlp.experts.")?;
    Some(if tail.split('.').next()?.parse::<usize>().ok()? % 3 == 0 { "fq3p5" } else { "fq3" })
}

/// Arena of layers 1 and 41 on one of `world` ranks: matrices, scales, signs and tables, summed outside this code.
fn arena(world: usize) -> usize {
    match world { 1 => 2_755_460_368, 2 => 1_385_606_416, 4 => 700_679_440, _ => unreachable!() }
}

#[test]
fn cards_bind_the_planned_programs_and_bytes() -> Result<()> {
    let package = package(|_| None);
    let programs = package.install("programs", false, 4096);
    for (cards, scratch) in [(1, 263_822_948), (2, 204_054_116)] {
        let bank = package.bank(&programs, cards, 0, 4096, Request::Auto);
        let requests = [scratch, 4096 * 1536 * 4];
        let need = arena(cards) + requests[0] + requests[1];
        let devices: Vec<i32> = (0..cards as i32).collect();
        let check = |budget: usize| check_cards(&package.view, &package.catalog, &bank, &LAYERS, &devices, &vec![budget; cards]);
        let checked = check(need)?;
        assert_eq!(checked.len(), cards);
        for (rank, card) in checked.iter().enumerate() {
            assert_eq!((card.check.rank, card.check.package()?), (rank, bank.package.join(format!("rtx-tp{cards}")).as_path()));
            assert_eq!((card.check.arena_bytes, card.check.workspace.requests), (arena(cards), requests));
            assert_eq!(card.check.required_budget_bytes, need);
            assert_eq!((card.check.workspace.rows, card.check.workspace.policy), (4096, bank.programs));
            for (layer, plan) in &card.layers {
                assert_eq!((plan.rank, plan.world, plan.spark), (rank, cards, false), "layer {layer}");
                assert_eq!(plan.intermediate_start, rank * 1536 / cards);
            }
            assert_eq!(card.check.layer_ids, LAYERS);
        }
        let error = format!("{:#}", check(need - 1).unwrap_err());
        assert!(error.contains("exceeds admitted budget"), "{error}");
        assert!(check_cards(&package.view, &package.catalog, &bank, &LAYERS, &devices[1..], &vec![need; cards]).is_err());
        assert!(check_cards(&package.view, &package.catalog, &bank, &LAYERS, &devices, &vec![need; cards + 1]).is_err());
        assert!(check_cards(&package.view, &package.catalog, &bank, &[], &devices, &vec![0; cards])?.is_empty());
        assert!(mount_cards(&[], &package.view, &bank, checked).is_err());
    }
    assert_eq!([shard(1, 0), shard(2, 0), shard(2, 1)], [RtxShard::Whole, RtxShard::Tp2 { rank: 0 }, RtxShard::Tp2 { rank: 1 }]);
    Ok(())
}

/// The server checks the INT8 decode programs again before it loads, also when prefill runs in 16 bits.
#[test]
fn cards_bind_int8_decode_beside_16_bit_prefill() -> Result<()> {
    let package = package(|_| None);
    for (prefill, runs) in [(Request::Exact, Policy::Exact), (Request::Auto, Policy::Int8)] {
        for cards in [1, 2] {
            let programs = package.install(&format!("{runs:?}{cards}"), false, 4096);
            let bank = RoutedBank::open(&package.view, &package.catalog, &RoutedRequest { programs: &programs, cards, sparks: 0,
                rows: 4096, decode_rows: 64, prefill, decode: Policy::Int8, prefill_reply: SparkReplyFormat::Bf16 })?;
            assert_eq!((bank.programs.prefill, bank.programs.decode), (runs, Policy::Int8));
            let devices: Vec<i32> = (0..cards as i32).collect();
            let check = || check_cards(&package.view, &package.catalog, &bank, &LAYERS, &devices, &vec![96 << 30; cards]);
            assert!(check()?.iter().all(|card| card.check.workspace.policy == bank.programs));
            for capacity in [1, 16, 64] {
                let (export, away) = (bank.card_dir().join(format!("m{capacity}-a8-decode")), bank.card_dir().join("away"));
                std::fs::rename(&export, &away)?;
                let error = format!("{:#}", check().unwrap_err());
                assert!(error.contains(&format!("m{capacity}-a8-decode")), "{runs:?}, {cards} cards: {error}");
                std::fs::rename(&away, &export)?;
            }
            check()?;
        }
    }
    Ok(())
}

/// Packages of one or two codes bind the slot programs on cards and Sparks: in INT8 on the Sparks when their INT8 programs
/// are shipped, in 16 bits under `auto` when they are not (#1194).
#[test]
fn a_package_of_few_codes_runs_on_cards_and_sparks() -> Result<()> {
    for (code, codes) in [(half as fn(&str) -> Option<&'static str>, 2), (fq4, 1)] {
        let package = package(code);
        let (with_a8, a16_only) = (package.install("programs-a8", true, 1024), package.install("programs-a16", true, 1024));
        let installed = a16_only.with_file_name("exl3").join(package_name(package.catalog.routed_programs()?));
        for (world, rank) in [1, 2, 4].into_iter().flat_map(|world| (0..world).map(move |rank| (world, rank))) {
            for cap in Exl3RowPolicy::for_geometry(GEOMETRY).capacities(1024)?.into_iter().filter(|&cap| cap > 128) {
                std::fs::remove_dir_all(installed.join(format!("tp{world}-rank{rank}/m{cap}-a8")))?;
            }
        }
        for (programs, want_spark) in [(&with_a8, Policy::Int8), (&a16_only, Policy::Exact)] {
            for (cards, sparks) in [(1, 1), (2, 2), (1, 4)] {
                let bank = package.bank(programs, cards, sparks, 1024, Request::Auto);
                assert_eq!((bank.programs.prefill, bank.spark_prefill), (Policy::Int8, want_spark));
                let devices: Vec<i32> = (0..cards as i32).collect();
                let checked = check_cards(&package.view, &package.catalog, &bank, &LAYERS, &devices, &vec![96 << 30; cards])?;
                assert!(checked.iter().all(|card| card.layers.iter().all(|(_, plan)| plan.tiers.len() == codes)));
                let Fitq2RoutedPrograms::Slots(slots) = bank.routed else { unreachable!() };
                // The second batch lies between two compiled sizes.
                for rows in [1024, 1000] {
                    let bank = package.bank(programs, cards, sparks, rows, Request::Auto);
                    assert_eq!(bank.spark_prefill, want_spark);
                    let admission = admit_sparks(&package.view, &package.catalog, &bank, &working(sparks), model(&bank, rows)?,
                        &vec![110 << 30; sparks], &loading(&package, &bank)?)?;
                    assert_eq!(admission.selection_for_test().fitq_prefill(), Some(want_spark));
                    assert_eq!(admission.selection_for_test().fitq_slot_class(), Some(slots.class));
                }
            }
        }
    }
    Ok(())
}

fn working(sparks: usize) -> SparkWorkingSet {
    SparkWorkingSet { rtx_layers: vec![2, 3], spark_layers: LAYERS.to_vec(), spark_ranks: sparks, prefill_lanes: 1 }
}

fn model(bank: &RoutedBank, rows: usize) -> Result<ModelAdmission> {
    crate::families::hy4_flash::serve::spark_model(&bank.spark_exports()?, rows, 64, rows as u64, 1)
}

/// What each Spark takes to load [`LAYERS`], as the plan counts it.
fn loading(package: &Package, bank: &RoutedBank) -> Result<Vec<u64>> {
    (0..bank.sparks).map(|rank| {
        let layers = bank.spark_layers(&package.view, &package.catalog, rank, &LAYERS)?;
        Ok(fitq2_spark_load(package.view.snapshot(), &layers.iter().map(|(_, plan)| plan).collect::<Vec<_>>())?.bytes())
    }).collect()
}

/// The admission is the same with the Sparks' layouts in this build and without them.
#[test]
fn sparks_are_admitted_with_hand_computed_bytes() -> Result<()> {
    let package = package(|_| None);
    let (installed, remote) = (package.install("installed", true, 4096), package.install("remote", false, 4096));
    for sparks in [1, 2, 4] {
        let mut by_prefill = Vec::new();
        for (prefill, expected) in [(Request::Auto, Policy::Int8), (Request::Int8, Policy::Int8), (Request::Exact, Policy::Exact)] {
            let mut owners = Vec::new();
            for (programs, here) in [(&installed, true), (&remote, false)] {
                let bank = package.bank(programs, 1, sparks, 4096, prefill);
                assert_eq!(bank.sparks_installed, here);
                assert_eq!(bank.spark_prefill, expected, "{sparks} Sparks, {prefill}");
                let loading = loading(&package, &bank)?;
                let admit = |working: &SparkWorkingSet, rows, budgets: &[usize]|
                    admit_sparks(&package.view, &package.catalog, &bank, working, model(&bank, rows)?, budgets, &loading);
                let budgets = vec![110 << 30; sparks];
                let admission = admit(&working(sparks), 4096, &budgets)?;
                assert_eq!(admission.selection_for_test().fitq_prefill(), Some(expected), "{sparks} Sparks, {prefill}");
                let Fitq2RoutedPrograms::Slots(slots) = bank.routed else { unreachable!() };
                assert_eq!(admission.selection_for_test().fitq_slot_class(), Some(slots.class));
                assert_eq!(admission.execution_owners_are_upper_bounds(), !here);
                assert_eq!(admission.assignments_for_test().len(), sparks);
                for assignment in admission.assignments_for_test() {
                    assert_eq!(assignment.resident_bytes, arena(sparks) as u64, "rank {} of {sparks}", assignment.rank);
                }
                owners.push(admission.execution_owners().unwrap().to_vec());
                // The wrong Sparks, rows or memory.
                assert!(admit(&working(sparks + 1), 4096, &budgets).is_err());
                assert!(admit(&working(sparks), 2752, &budgets).is_err());
                assert!(admit(&working(sparks), 4096, &budgets[1..]).is_err());
                assert!(admit(&working(sparks), 4096, &vec![arena(sparks); sparks]).is_err());
            }
            assert_eq!(owners[0], owners[1], "{sparks} Sparks, {prefill}");
            by_prefill.push(owners.remove(0));
        }
        assert_eq!(by_prefill[0], by_prefill[1], "{sparks} Sparks: auto matches int8");
        assert_ne!(by_prefill[0], by_prefill[2], "{sparks} Sparks: auto differs from exact");
    }
    Ok(())
}

/// The Sparks decode with class X's INT8 programs (#1246), for a mixed package and for one of a single code, beside either
/// prefill. The admission seals both phases, and counts the same bytes with the Sparks' layouts here and without them.
#[test]
fn sparks_are_admitted_for_int8_decode() -> Result<()> {
    for (name, code) in [("mixed", (|_| None) as fn(&str) -> Option<&'static str>), ("one code", fq4)] {
        let package = package(code);
        let (installed, remote) = (package.install("installed", true, 4096), package.install("remote", false, 4096));
        for (sparks, prefill) in [1, 2, 4].into_iter().flat_map(|sparks| [(sparks, Request::Auto), (sparks, Request::Exact)]) {
            let at = format!("{name}, {sparks} Sparks, prefill {prefill}");
            let mut owners = Vec::new();
            for (programs, decode) in [(&installed, Policy::Int8), (&remote, Policy::Int8), (&installed, Policy::Exact)] {
                let bank = package.bank_decoding(programs, 1, sparks, 4096, prefill, decode);
                let admission = admit_sparks(&package.view, &package.catalog, &bank, &working(sparks), model(&bank, 4096)?,
                    &vec![110 << 30; sparks], &loading(&package, &bank)?).with_context(|| at.clone())?;
                assert_eq!(admission.selection_for_test().fitq_programs(), Some(bank.spark_programs()), "{at}");
                assert_eq!(bank.spark_programs(), cuteafd_loader_placement::plan::fitq_decode::RoutedPrograms {
                    prefill: bank.spark_prefill, decode, c6_decode: false }, "{at}");
                owners.push(admission.execution_owners().unwrap().to_vec());
            }
            assert_eq!(owners[0], owners[1], "{at}");
            assert_ne!(owners[0], owners[2], "{at}: m64 replaces m80 for decode");
            // Programs sized for 16 bits don't take INT8 decode lanes.
            let (exact, int8) = (package.bank(&installed, 1, sparks, 4096, prefill),
                package.bank_decoding(&installed, 1, sparks, 4096, prefill, Policy::Int8));
            let error = admit_sparks(&package.view, &package.catalog, &int8, &working(sparks), model(&exact, 4096)?,
                &vec![110 << 30; sparks], &loading(&package, &int8)?).err().context("m80 lanes were admitted")?;
            assert!(format!("{error:#}").contains("has the wrong covering export m80"), "{at}: {error:#}");
        }
        // A build from before the Sparks had these programs: the server starts with every expert on the cards only.
        let exports = installed.with_file_name("exl3").join(package_name(package.catalog.routed_programs()?));
        std::fs::remove_dir_all(exports.join("tp2-rank1/m16-a8-decode"))?;
        let bank = package.bank_decoding(&installed, 1, 2, 4096, Request::Auto, Policy::Int8);
        let admit = |layers: &[usize]| admit_sparks(&package.view, &package.catalog, &bank,
            &SparkWorkingSet { spark_layers: layers.to_vec(), ..working(2) }, model(&bank, 4096)?, &[110 << 30; 2], &[0; 2]);
        let error = format!("{:#}", admit(&LAYERS).err().context("a build without m16 was admitted")?);
        assert!(error.contains("tp2-rank1/m16-a8-decode") && error.contains("Rebuild the Sparks' package"), "{name}: {error}");
        assert!(!check_cards(&package.view, &package.catalog, &bank, &LAYERS, &[0], &[96 << 30])?.is_empty());
    }
    Ok(())
}
