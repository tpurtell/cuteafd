use super::*;
use crate::families::glm54::{testing, GlmLoopConfig};
use cuteafd_loader_placement::plan::checkpoint::CoreView;
use serde_json::Value;
use std::sync::OnceLock;

struct Package { _dir: tempfile::TempDir, view: CheckpointView, catalog: Catalog, plan: LayerPlan }

fn package() -> &'static Package {
    static PACKAGE: OnceLock<Package> = OnceLock::new();
    PACKAGE.get_or_init(|| {
        let dir = tempfile::tempdir().unwrap();
        testing::write(dir.path(), |_| {});
        let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
        let catalog = Catalog::open(&view).unwrap();
        let plan = LayerPlan::new(&catalog.cfg);
        Package { _dir: dir, view, catalog, plan }
    })
}

fn launch(programs: &Path) -> RoutedRequest<'_> {
    RoutedRequest { programs, cards: 1, sparks: 0, rows: 4096, decode_rows: 64, prefill: Request::Auto,
        decode: fitq_decode::Request::AUTO }
}

fn open(launch: &RoutedRequest<'_>) -> Result<RoutedBank> {
    RoutedBank::open(&package().view, &package().catalog, launch)
}

#[test]
fn every_step_runs_int8_programs() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let programs = testing::write_programs(dir.path(), package().catalog.routed_programs(&package().view)?, &[1, 2], &[]);
    let mut workspaces = Vec::new();
    for cards in [1, 2] {
        let bank = open(&RoutedRequest { cards, ..launch(&programs) })?;
        assert!(bank.package.ends_with("exl3/exl3-glm-kfq0p5fq0p75fq1fq1p25fq1p5fq1p75fq2q3k2p5fq3q2k3p54q3k4p5q3k5q3k5p5q4k6-fitq"),
            "{}", bank.package.display());
        let [scratch, replies] = bank.card_workspace()?;
        assert_eq!(replies, 4096 * 6144 * 4);
        workspaces.push(scratch);
    }
    assert!(workspaces[0] > workspaces[1], "half as wide experts need less scratch: {workspaces:?}");
    for (rows, kernel) in [(1, SlotKernel::A8Decode), (64, SlotKernel::A8Decode), (256, SlotKernel::A8Prefill), (4096, SlotKernel::A8Prefill)] {
        assert_eq!(PROGRAMS.slot_kernel(rows), kernel);
    }
    Ok(())
}

#[test]
fn what_has_no_int8_program_is_refused_by_name() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let programs = testing::write_programs(dir.path(), package().catalog.routed_programs(&package().view)?, &[1], &[]);
    let refused = |change: &dyn Fn(&mut RoutedRequest<'_>)| {
        let mut launch = launch(&programs);
        change(&mut launch);
        format!("{:#}", open(&launch).unwrap_err())
    };
    for (change, says) in [
        (&(|l: &mut RoutedRequest<'_>| l.prefill = Request::Exact) as &dyn Fn(&mut RoutedRequest<'_>), "EXL3_PREFILL=exact asks for 16-bit"),
        (&|l| l.decode = fitq_decode::Request::EXACT, "EXL3_DECODE=exact asks for 16-bit"),
        (&|l| l.decode = fitq_decode::Request::CORE_INT8, "asks for 16-bit experts"),
        (&|l| l.decode_rows = 129, "stops at 128"),
        (&|l| l.cards = 3, "1 or 2 cards"),
        (&|l| l.cards = 2, "rtx-tp2"),
        (&|l| l.sparks = 9, "not on 9"),
    ] {
        let error = refused(change);
        assert!(error.contains(says), "{says}: {error}");
    }
    // Every Spark count 1..=8 opens cleanly under the universal gcd(N, U) split (#1505).
    for sparks in SPARK_WORLDS {
        let bank = open(&RoutedRequest { sparks, ..launch(&programs) })?;
        assert_eq!(bank.sparks, sparks);
    }
    // Asked for 16 bits, a build without any expert programs still names INT8, and no missing program.
    for change in [&(|l: &mut RoutedRequest<'_>| l.prefill = Request::Exact) as &dyn Fn(&mut RoutedRequest<'_>),
        &|l| l.decode = fitq_decode::Request::EXACT] {
        let nowhere = dir.path().join("nowhere/PROGRAMS.json");
        let mut launch = launch(&nowhere);
        assert!(format!("{:#}", open(&launch).unwrap_err()).contains("nowhere"));
        change(&mut launch);
        let error = format!("{:#}", open(&launch).unwrap_err());
        assert!(error.contains("INT8 is the only choice") && !error.contains("nowhere") && !error.contains("missing"), "{error}");
    }
    // Neither asking for INT8 nor leaving it at auto takes a 16-bit program in place of a missing INT8 one.
    let package = open(&launch(&programs))?.card_dir();
    for export in ["m64-a8-decode", "m1024-a8"] {
        let dir = package.join(export);
        let kept = std::fs::read(dir.join("v41_exl3.json"))?;
        let edit = |change: &dyn Fn(&mut Value)| {
            let mut manifest: Value = serde_json::from_slice(&kept).unwrap();
            change(&mut manifest);
            std::fs::write(dir.join("v41_exl3.json"), manifest.to_string()).unwrap();
        };
        edit(&|manifest| { manifest["activations"] = "a16".into(); });
        assert!(refused(&|_| {}).contains(export));
        edit(&|manifest| { manifest["experts"] = 512.into(); });
        assert!(refused(&|_| {}).contains("geometry mismatch"));
        std::fs::remove_dir_all(&dir)?;
        for request in [Request::Auto, Request::Int8] {
            assert!(refused(&|l| l.prefill = request).contains(export));
        }
        std::fs::create_dir_all(&dir)?;
        std::fs::write(dir.join("v41_exl3.json"), &kept)?;
    }
    open(&launch(&programs))?;
    Ok(())
}

/// GLM-5.4's experts run in INT8 only, so every expert code needs an INT8 decode and an INT8 prefill body in the class
/// that a package with it gets.
#[test]
fn every_expert_code_has_int8_programs_in_its_class() -> Result<()> {
    use cuteafd_loader_io::formats::fitq2::slots::{SlotClass, SlotKernel, FITQ2_CODE_LADDER};
    assert_eq!(FITQ2_CODE_LADDER.len(), 15);
    for (name, code) in FITQ2_CODE_LADDER {
        let class = SlotClass::for_codes([code])?;
        for kernel in [SlotKernel::A8Decode, SlotKernel::A8Prefill] {
            assert!(kernel.menu(class).contains(&code), "{name} in {kernel:?} of class {class:?}");
        }
    }
    Ok(())
}

#[test]
fn a_layer_takes_the_same_room_whether_it_runs_once_or_twice() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let programs = testing::write_programs(dir.path(), package().catalog.routed_programs(&package().view)?, &[1, 2], &[]);
    // Half the experts at 4 bits, half at 3.5: three matrices of 6144 x 2048 each.
    let tiles = 256 * 3 * 6144 * 2048 / 8 * 15 / 4;
    for cards in [1, 2] {
        let bank = RoutedBank { sparks: 4, ..open(&RoutedRequest { cards, ..launch(&programs) })? };
        for (world, spark) in [(cards, false), (4, true)] {
            let mut held = 0;
            for rank in 0..world {
                let layers = if spark { bank.spark_layers(&package().view, rank, &[3, 30])? }
                    else { bank.card_layers(&package().view, rank, &[3, 30])? };
                let [(3, once), (30, twice)] = &layers[..] else { panic!("the layers asked for, in order") };
                assert_eq!(once.arena_regions, twice.arena_regions);
                assert_eq!((once.local_intermediate, once.experts, once.spark), (2048 / world, 256, spark));
                held += twice.matrix_bytes.tiles;
            }
            assert_eq!(held, tiles, "{world} ranks, Sparks {spark}");
        }
    }
    Ok(())
}

#[test]
fn looped_layers_go_to_the_card_first() {
    let Package { catalog, plan, .. } = package();
    let order = onboard_order(catalog, plan);
    assert_eq!(order, (26..54).chain(3..26).chain(54..78).collect::<Vec<_>>());
    // What the first n layers of an order take off the Sparks, in calls per step.
    let saved = |order: &[usize], n: usize| order[..n].iter().map(|&layer| calls(plan, layer)).sum::<usize>();
    let by_number = (3..78).collect::<Vec<_>>();
    for n in 1..=75 {
        // The first 51 layers by number are the prelude's and the whole loop.
        let (first, plain) = (saved(&order, n), saved(&by_number, n));
        assert!(if n < 51 { first > plain } else { first == plain }, "{n} layers: {first} and {plain} calls");
    }
    assert_eq!(saved(&order, 75), 103);
}

/// What a wrong turn does: a call that finds its buffer still in use by the call before it.
#[test]
fn calls_in_a_row_take_different_buffers() {
    let Package { catalog, plan, .. } = package();
    check_buffer_turns(catalog, plan).unwrap();
    let mut odd = GlmLoopConfig::from_hf(&testing::config()).unwrap();
    odd.loops.layers = 27;
    let error = check_buffer_turns(catalog, &LayerPlan::new(&odd)).unwrap_err().to_string();
    assert!(error.contains("logical layers 52 and 53 call the experts of layers 52 and 26 in a row"), "{error}");
}

/// The same launch with the Sparks' layouts in this build and without them, where the bound must cover the layouts.
#[test]
fn sparks_run_the_same_int8_programs_for_both_calls_of_a_layer() -> Result<()> {
    let [with, without] = [tempfile::tempdir()?, tempfile::tempdir()?];
    let routed = package().catalog.routed_programs(&package().view)?;
    let installed = testing::write_programs(with.path(), routed, &[1], &SPARK_WORLDS);
    let bare = testing::write_programs(without.path(), routed, &[1], &[]);
    let executions = spark_executions(4096, 64, 2)?;
    assert!(executions.decode.iter().all(|lane| lane.compiled_capacity == 64), "{executions:?}");
    for sparks in SPARK_WORLDS {
        let here = open(&RoutedRequest { sparks, ..launch(&installed) })?;
        let there = open(&RoutedRequest { sparks, ..launch(&bare) })?;
        assert!(here.sparks_installed && !there.sparks_installed);
        for rank in 0..sparks {
            assert_eq!(here.spark_dir(rank), here.package.join(format!("tp{sparks}-rank{rank}")));
            assert_eq!(here.spark_workspace(rank, &executions)?, there.spark_workspace(rank, &executions)?);
        }
        assert!(here.spark_workspace(sparks, &executions).is_err());
    }
    // A lane of 65 to 128 rows runs two launches in the scratch of the prefill program that covers it.
    for rows in [65, 128] {
        let wide = spark_executions(4096, rows, 1)?;
        assert!(wide.decode.iter().all(|lane| (lane.capacity as usize, lane.compiled_capacity) == (rows, 256)), "{wide:?}");
        let bank = open(&RoutedRequest { sparks: 2, decode_rows: rows, ..launch(&installed) })?;
        let [wide, narrow] = [wide, spark_executions(4096, 64, 1)?].map(|executions| bank.spark_workspace(0, &executions));
        assert!(wide?.device_bytes > narrow?.device_bytes);
    }
    assert!(spark_executions(4096, 129, 1).is_err());
    let refused = |sparks| format!("{:#}", open(&RoutedRequest { sparks, ..launch(&installed) }).unwrap_err());
    let package = with.path().join("exl3").join(package_name(routed));
    std::fs::remove_dir_all(package.join("tp4-rank3/m64-a8-decode"))?;
    assert!(refused(4).contains("missing Spark A8 program") && refused(4).contains("tp4-rank3/m64-a8-decode"), "{}", refused(4));
    open(&RoutedRequest { sparks: 2, ..launch(&installed) })?;
    std::fs::remove_dir_all(package.join("tp2-rank1"))?;
    assert!(refused(2).contains("tp2-rank1"));
    Ok(())
}

/// The package for one card and two Sparks has 3 bits everywhere: one code, class M.
#[test]
fn a_package_with_one_expert_code_opens() -> Result<()> {
    let dir = tempfile::tempdir()?;
    testing::write_experts(dir.path(), |_| "fq3");
    let view = CheckpointView::select(dir.path(), CoreView::Original)?;
    let catalog = Catalog::open(&view)?;
    let routed = catalog.routed_programs(&view)?;
    assert_eq!(routed.class.name(), "M");
    let programs = testing::write_programs(dir.path(), routed, &[1], &[2]);
    let bank = RoutedBank::open(&view, &catalog, &RoutedRequest { sparks: 2, ..launch(&programs) })?;
    assert!(bank.sparks_installed);
    // The package of the 4-bit experts has class X, so its programs are others.
    let wider = package().catalog.routed_programs(&package().view)?;
    assert_ne!(package_name(routed), package_name(wider));
    for (world, spark) in [(1, false), (2, true)] {
        let mut held = 0u64;
        for rank in 0..world {
            let layers = if spark { bank.spark_layers(&view, rank, &[3, 77])? } else { bank.card_layers(&view, rank, &[3, 77])? };
            held += layers.iter().map(|(_, layer)| layer.matrix_bytes.tiles).sum::<u64>();
        }
        assert_eq!(held, 2 * 256 * 3 * 6144 * 2048 / 8 * 3, "Sparks {spark}");
    }
    bank.spark_workspace(1, &spark_executions(4096, 64, 1)?)?;
    Ok(())
}
