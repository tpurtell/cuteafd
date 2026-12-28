use super::super::fixture::{recorded_exports, write_programs, write_with};
use super::*;
use cuteafd_core::ExecutionOwner;
use cuteafd_loader_io::formats::fitq2::slots::{SlotClass, SlotKernel, SlotPrograms};
use cuteafd_loader_placement::plan::checkpoint::CoreView;
use cuteafd_loader_plan::plan::spark_executions::admit_family;
use std::sync::OnceLock;

struct Package {
    _dir: tempfile::TempDir,
    view: CheckpointView,
    catalog: Catalog,
}

/// A package whose expert matrices `code` names.
fn package(code: impl Fn(&str) -> Option<&'static str>) -> Package {
    let dir = tempfile::tempdir().unwrap();
    write_with(dir.path(), code, |_| {});
    let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
    let catalog = Catalog::open(&view).unwrap();
    Package { _dir: dir, view, catalog }
}

/// Every expert's gate/up and down matrix has one of two codes, the second one in every third expert.
fn pair(codes: [&'static str; 2]) -> impl Fn(&str) -> Option<&'static str> {
    move |name| {
        let (_, tail) = name.split_once(".mlp.experts.")?;
        let expert: usize = tail.split('.').next()?.parse().ok()?;
        Some(codes[usize::from((expert + usize::from(tail.ends_with(".down"))) % 3 == 0)])
    }
}

/// Every matrix has the same code, as in a package with one width for all experts.
fn uniform(code: &'static str) -> impl Fn(&str) -> Option<&'static str> {
    move |name| name.contains(".mlp.experts.").then_some(code)
}

/// Every code a program decodes: class X without the C6 decode.
fn mixed() -> &'static Package {
    static PACKAGE: OnceLock<Package> = OnceLock::new();
    PACKAGE.get_or_init(|| package(|_| None))
}

/// Two codes that a pair program would decode too.
fn two_codes() -> &'static Package {
    static PACKAGE: OnceLock<Package> = OnceLock::new();
    PACKAGE.get_or_init(|| package(pair(["fq3", "fq3p5"])))
}

/// The slot programs of one class.
fn class(class: SlotClass, c6_decode: bool) -> Fitq2RoutedPrograms {
    Fitq2RoutedPrograms::Slots(SlotPrograms { class, c6_decode })
}

fn launch(programs: &Path) -> RoutedRequest<'_> {
    RoutedRequest { programs, cards: 1, sparks: 0, rows: 4096, decode_rows: 64, prefill: Request::Auto,
        decode: Policy::Exact, prefill_reply: SparkReplyFormat::Bf16 }
}

fn refusal(package: &Package, launch: RoutedRequest<'_>) -> String {
    format!("{:#}", RoutedBank::open(&package.view, &package.catalog, &launch).unwrap_err())
}

/// The size recipes against the buffers of the real exports, on both chips and in every width, capacity and path.
#[test]
fn recipes_give_the_buffers_of_every_recorded_export() {
    let recorded = recorded_exports();
    let mut seen = std::collections::BTreeMap::new();
    for row in &recorded.programs {
        let recipe = match (row.package.as_str(), row.spark) {
            ("slots", spark) => OfflineRecipe::Slots { spark },
            ("pair", true) => OfflineRecipe::SparkPair,
            (package, false) => OfflineRecipe::RtxPair { k4: package == "k4" },
            other => panic!("{other:?}"),
        };
        let label = format!("{} spark {} width {} m{} {}", row.package, row.spark, row.width, row.capacity, row.path);
        let made = offline_capacity_manifest(GEOMETRY, recipe, row.width, 512, row.capacity, row.path == "a8_prefill");
        let buffers = made["buffers"].as_object().unwrap();
        assert_eq!(buffers.len(), recorded.buffers.len(), "{label}");
        let bytes: Vec<_> = recorded.buffers.iter().map(|name| buffers[name]["bytes"].as_u64().unwrap()).collect();
        assert_eq!(bytes, row.bytes, "{label}: {:?}", recorded.buffers);
        let aliased: Vec<_> = recorded.buffers.iter().filter(|name| buffers[*name]["allocation"] != ***name).cloned().collect();
        assert_eq!(aliased, row.aliased, "{label}");
        *seen.entry((row.package.as_str(), row.spark)).or_insert(0) += 1;
    }
    assert_eq!(seen.into_iter().collect::<Vec<_>>(),
        [(("k4", false), 28), (("pair", false), 28), (("pair", true), 42), (("slots", false), 28), (("slots", true), 51)]);
}

/// The totals are sums over the exported files, made outside this code.
#[test]
fn cards_allocate_what_the_exports_record() -> Result<()> {
    let dir = tempfile::tempdir()?;
    write_programs(dir.path(), mixed().catalog.routed_programs()?, &[1, 2], &[]);
    let programs = dir.path().join("PROGRAMS.json");
    // The uniform package runs the same programs: only class X is installed.
    let k4 = package(uniform("fq4"));
    for (package, cards, rows, prefill, scratch) in [
        (mixed(), 1, 4096, Request::Auto, 263_822_948), (mixed(), 1, 4096, Request::Exact, 992_418_876),
        (mixed(), 2, 4096, Request::Auto, 204_054_116), (mixed(), 2, 4096, Request::Exact, 690_428_988),
        (mixed(), 1, 2752, Request::Auto, 187_025_444), (mixed(), 2, 2752, Request::Auto, 144_803_876),
        (&k4, 1, 4096, Request::Auto, 263_822_948), (&k4, 2, 4096, Request::Exact, 690_428_988),
    ] {
        let bank = RoutedBank::open(&package.view, &package.catalog,
            &RoutedRequest { cards, rows, prefill, ..launch(&programs) })?;
        assert_eq!(bank.programs.prefill, if prefill == Request::Auto { Policy::Int8 } else { Policy::Exact });
        assert_eq!(bank.card_workspace()?, [scratch, rows * 1536 * 4], "{cards} cards, {rows} rows, {prefill}");
        assert_eq!(bank.card_scratch()?.iter().sum::<u64>(), scratch as u64);
    }
    Ok(())
}

fn executions(bank: &RoutedBank, rows: u64, waves: u64) -> SparkExecutions {
    admit_family("hy4_flash", &bank.spark_exports().unwrap(), Some(64), rows, waves).unwrap()
}

/// Scratch of a Spark's executions, by [decode, prefill of up to 4096 rows], summed outside this code from the exported
/// files. With INT8 decode the first binds m64 instead of m80, and the second neither m80 nor m128, whose 16-bit programs
/// need more of some buffers than the INT8 prefill.
fn spark_scratch(sparks: usize, prefill: Policy, decode: Policy) -> [u64; 2] {
    match (sparks, prefill, decode) {
        (1, Policy::Exact, Policy::Exact) => [26_488_044, 862_375_292], (1, Policy::Int8, Policy::Exact) => [26_488_044, 184_908_644],
        (2, Policy::Exact, Policy::Exact) => [20_589_804, 560_385_404], (2, Policy::Int8, Policy::Exact) => [20_589_804, 125_139_812],
        (4, Policy::Exact, Policy::Exact) => [17_640_684, 409_390_460], (4, Policy::Int8, Policy::Exact) => [17_640_684, 95_779_684],
        (1, Policy::Exact, Policy::Int8) => [22_452_972, 859_224_628], (1, Policy::Int8, Policy::Int8) => [22_452_972, 175_466_524],
        (2, Policy::Exact, Policy::Int8) => [17_734_380, 557_234_740], (2, Policy::Int8, Policy::Int8) => [17_734_380, 118_843_420],
        (4, Policy::Exact, Policy::Int8) => [15_375_084, 406_239_796], (4, Policy::Int8, Policy::Int8) => [15_375_084, 91_056_156],
        other => panic!("no recorded total for {other:?}"),
    }
}

/// The same bytes with the Sparks' layouts in this build and without them.
#[test]
fn sparks_allocate_what_the_exports_record_with_and_without_their_layouts() -> Result<()> {
    let [with, without] = [tempfile::tempdir()?, tempfile::tempdir()?];
    for (package, decode) in [mixed(), two_codes()].into_iter().flat_map(|package| [(package, Policy::Exact), (package, Policy::Int8)]) {
        let routed = package.catalog.routed_programs()?;
        write_programs(with.path(), routed, &[1], &SPARK_WORLDS);
        write_programs(without.path(), routed, &[1], &[]);
        for sparks in SPARK_WORLDS {
            for prefill in [
                Request::Auto,
                Request::Int8,
                Request::Exact,
                "sparks:int8".parse().unwrap(),
                "sparks:exact".parse().unwrap(),
                "core:int8,sparks:exact".parse().unwrap(),
            ] {
                let int8 = prefill.routed() != Request::Exact;
                for dir in [&with, &without] {
                    let programs = dir.path().join("PROGRAMS.json");
                    let bank = RoutedBank::open(&package.view, &package.catalog,
                        &RoutedRequest { sparks, prefill, decode, ..launch(&programs) })?;
                    let executions = executions(&bank, 4096, 1);
                    // One owner per phase, and each one's scratch once.
                    assert_eq!(executions.owners().map(|owner| owner.owner).collect::<Vec<_>>(),
                        [ExecutionOwner::Decode(0), ExecutionOwner::Prefill]);
                    let mut expected = SparkWorkspaceBytes::default();
                    let scratch = spark_scratch(sparks, bank.spark_prefill, decode);
                    for (owner, scratch) in executions.owners().zip(scratch) {
                        let compiled = if owner.owner == ExecutionOwner::Prefill { 4096 }
                            else if decode == Policy::Int8 { 64 } else { 80 };
                        assert_eq!((owner.compiled, owner.capacity), (compiled, if compiled == 4096 { 4096 } else { 64 }));
                        // A row is 1536 values and 48 scales in FP8 and 16 routes of 8 bytes.
                        expected.device_bytes += scratch + u64::from(owner.capacity) * (1584 + 128);
                        expected.pinned_bytes += u64::from(owner.staging_rows) * 128 * u64::from(owner.buffered_units);
                    }
                    assert_eq!(bank.sparks_installed, std::ptr::eq(dir, &with));
                    assert_eq!(bank.spark_prefill, if int8 { Policy::Int8 } else { Policy::Exact });
                    for rank in 0..sparks {
                        assert_eq!(bank.spark_workspace(rank, &executions)?, expected, "{sparks} Sparks, rank {rank}, {prefill}");
                    }
                    assert!(bank.spark_workspace(sparks, &executions).is_err());
                }
            }
        }
    }
    Ok(())
}

/// Cards and Sparks prefill in INT8 unless told otherwise, for packages of one, two
/// and more codes; the decode asked for here is 16 bits, with the C6 kernel where
/// it knows every code.
#[test]
fn each_launch_runs_the_programs_of_its_package() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let c6 = package(pair(["fq2", "fq1p5"]));
    let slots = Fitq2RoutedPrograms::Slots(SlotPrograms { class: SlotClass::L, c6_decode: true });
    assert_eq!(c6.catalog.routed_programs()?, slots);
    assert_eq!(mixed().catalog.routed_programs()?,
        Fitq2RoutedPrograms::Slots(SlotPrograms { class: SlotClass::X, c6_decode: false }));
    // One or two codes get slot programs as well, not the pair program that would decode them.
    let k4 = package(uniform("fq4"));
    assert_eq!(two_codes().catalog.routed_programs()?, class(SlotClass::M, false));
    assert_eq!(k4.catalog.routed_programs()?, class(SlotClass::H, true));
    for (package, name, decode) in [
        (&c6, "exl3-hy4f-kfq0p5fq0p75fq1fq1p25fq1p5fq1p75fq2q3k2p5-fitq", SlotKernel::C6Decode),
        (mixed(), "exl3-hy4f-kfq0p5fq0p75fq1fq1p25fq1p5fq1p75fq2q3k2p5fq3q2k3p54q3k4p5q3k5q3k5p5q4k6-fitq", SlotKernel::A16Decode),
        (two_codes(), "exl3-hy4f-kfq0p5fq0p75fq1fq1p25fq1p5fq1p75fq2q3k2p5fq3q2k3p5-fitq", SlotKernel::A16Decode),
        (&k4, "exl3-hy4f-kfq0p5fq0p75fq1fq1p25fq1p5fq1p75fq2q3k2p5fq3q2k3p54q3k4p5q4k6-fitq", SlotKernel::C6Decode),
    ] {
        let programs = write_programs(dir.path(), package.catalog.routed_programs()?, &[1, 2], &[2]);
        for (cards, sparks) in [(1, 0), (2, 0), (1, 2), (2, 2)] {
            let bank = RoutedBank::open(&package.view, &package.catalog, &RoutedRequest { cards, sparks, ..launch(&programs) })?;
            assert_eq!(bank.package, dir.path().join("exl3").join(name));
            assert_eq!(bank.card_dir(), bank.package.join(format!("rtx-tp{cards}")));
            assert_eq!(bank.spark_dir(1), bank.package.join(format!("tp{sparks}-rank1")));
            let expected_spark = if sparks > 0 { Policy::Int8 } else { Policy::Exact };
            assert_eq!((bank.programs.prefill, bank.programs.decode, bank.spark_prefill), (Policy::Int8, Policy::Exact, expected_spark));
            assert_eq!(bank.tile_order, ExpertTileOrder::InputMajor);
            assert_eq!([1, 80, 128, 256].map(|rows| bank.programs.slot_kernel(rows)),
                [decode, decode, SlotKernel::A16Decode, SlotKernel::A8Prefill]);
        }
        let wide = RoutedRequest { decode_rows: 128, sparks: 2, ..launch(&programs) };
        let bank = RoutedBank::open(&package.view, &package.catalog, &wide)?;
        assert_eq!((bank.programs.prefill, bank.spark_prefill), (Policy::Int8, Policy::Int8));
        // With no prefill capacity above m128, neither rank needs INT8 prefill programs.
        let short = RoutedBank::open(&package.view, &package.catalog, &RoutedRequest { rows: 128, ..wide })?;
        assert_eq!((short.programs.prefill, short.spark_prefill, short.missing_card_a8),
            (Policy::Exact, Policy::Exact, None));
        for prefill in [Request::Auto, Request::Int8, Request::Exact] {
            let error = refusal(package, RoutedRequest { prefill, decode_rows: 129, ..wide });
            assert!(error.contains("DECODE_ROWS=129") && error.contains("split-K") && error.contains("128"), "{error}");
        }
    }
    Ok(())
}

/// The experts decode in INT8 with the programs the package holds for it. Which codes those decode is theirs to say:
/// a class H package decodes fq5 with class X's program and refuses it by name with the class's own.
#[test]
fn experts_decode_in_int8_where_the_installed_programs_have_their_codes() -> Result<()> {
    fn int8(programs: &Path) -> RoutedRequest<'_> { RoutedRequest { decode: Policy::Int8, ..launch(programs) } }
    let (h, h5) = (package(pair(["fq2", "fq4"])), package(pair(["fq2", "fq5"])));
    let (low, k4) = (package(pair(["fq2", "fq1p5"])), package(uniform("fq4")));
    for (package, class) in [(&low, SlotClass::L), (two_codes(), SlotClass::M), (&h, SlotClass::H), (&k4, SlotClass::H),
        (&h5, SlotClass::H), (mixed(), SlotClass::X)] {
        let dir = tempfile::tempdir()?;
        let routed = package.catalog.routed_programs()?;
        assert!(matches!(routed, Fitq2RoutedPrograms::Slots(slots) if slots.class == class), "{routed:?}");
        let programs = write_programs(dir.path(), routed, &[1, 2], &[2]);
        for cards in [1, 2] {
            let bank = RoutedBank::open(&package.view, &package.catalog, &RoutedRequest { cards, ..int8(&programs) })?;
            let exact = RoutedBank::open(&package.view, &package.catalog, &RoutedRequest { cards, ..launch(&programs) })?;
            assert_eq!((bank.programs.decode, exact.programs.decode), (Policy::Int8, Policy::Exact));
            assert_eq!([1, 16, 64, 256].map(|rows| bank.programs.slot_kernel(rows)),
                [SlotKernel::A8Decode, SlotKernel::A8Decode, SlotKernel::A8Decode, SlotKernel::A8Prefill]);
            // An INT8 launch binds neither m80 nor m128: launches above 64 rows run the prefill programs.
            let [[int8, output], [exact, exact_output]] = [bank.card_workspace()?, exact.card_workspace()?];
            assert!(int8 < exact && output == exact_output, "{int8} {exact}");
        }
        // 65 to 128 rows are two launches; wider steps have no INT8 decode, and nothing falls back to 16 bits.
        for (sparks, decode_rows) in [(0, 65), (0, 128), (2, 65), (2, 128)] {
            let bank = RoutedBank::open(&package.view, &package.catalog,
                &RoutedRequest { sparks, decode_rows, ..int8(&programs) })?;
            assert_eq!(bank.programs.decode, Policy::Int8);
        }
        for (sparks, decode_rows) in [(0, 129), (2, 129)] {
            let error = refusal(package, RoutedRequest { sparks, decode_rows, ..int8(&programs) });
            assert!(error.contains("DECODE_ROWS=129") && error.contains("split-K") && error.contains("128"), "{error}");
        }
        // A build whose class H packages hold class H's own program: as before #1193.
        let layouts = dir.path().join("exl3").join(package_name(routed));
        let card = layouts.join("rtx-tp1");
        if class == SlotClass::H {
            // Only the Sparks' first: the cards alone start, and experts on the Sparks are refused if they need fq5.
            for rank in 0..2 { hold_class_h_decode(&layouts.join(format!("tp2-rank{rank}")))?; }
            let bank = RoutedBank::open(&package.view, &package.catalog, &RoutedRequest { sparks: 2, ..int8(&programs) })?;
            bank.check_spark_layers(0)?;
            let checked = bank.check_spark_layers(3);
            if !std::ptr::eq(package, &h5) { checked?; } else {
                let error = format!("{:#}", checked.unwrap_err());
                assert!(error.contains("m1-a8-decode") && error.contains("slot class H") && error.contains("fq5"), "{error}");
            }
            hold_class_h_decode(&card)?;
            let opened = RoutedBank::open(&package.view, &package.catalog, &int8(&programs));
            if !std::ptr::eq(package, &h5) { opened?; } else {
                let error = format!("{:#}", opened.unwrap_err());
                assert!(error.contains("m1-a8-decode") && error.contains("slot class H") && error.contains("fq5")
                    && error.contains("EXL3_DECODE=exact"), "{error}");
            }
        }
        std::fs::remove_dir_all(card.join("m64-a8-decode"))?;
        assert!(refusal(package, int8(&programs)).contains("m64-a8-decode"));
        RoutedBank::open(&package.view, &package.catalog, &launch(&programs))?;
    }
    Ok(())
}

/// Put class H's own INT8 decode into the layout of a class H package.
fn hold_class_h_decode(layout: &Path) -> Result<()> {
    for capacity in [1, 16, 64] {
        let path = layout.join(format!("m{capacity}-a8-decode/v41_exl3.json"));
        let mut manifest: Value = serde_json::from_slice(&std::fs::read(&path)?)?;
        let (kernel, class) = (SlotKernel::A8Decode, SlotClass::H);
        for (key, value) in [("slot_class", class.name().into()), ("menu", serde_json::json!(kernel.menu(class))),
            ("fitq_code_menu", kernel.menu_mask(class).into())] { manifest["fitq2_slots"][key] = value; }
        std::fs::write(&path, serde_json::to_vec(&manifest)?)?;
    }
    Ok(())
}

/// The Sparks decode in INT8 as the cards do (#1246). Builds from before have the programs for the cards alone: they
/// start with every expert there, and refuse layers on the Sparks by name, as they do with a part of the programs.
#[test]
fn a_build_without_the_sparks_int8_decode_runs_on_the_cards_alone() -> Result<()> {
    let k4 = package(uniform("fq4"));
    for package in [mixed(), &k4] {
        for sparks in SPARK_WORLDS {
            let dir = tempfile::tempdir()?;
            let routed = package.catalog.routed_programs()?;
            let programs = write_programs(dir.path(), routed, &[1], &[sparks]);
            let request = RoutedRequest { sparks, decode: Policy::Int8, ..launch(&programs) };
            let open = |request: &RoutedRequest<'_>| RoutedBank::open(&package.view, &package.catalog, request);
            let whole = open(&request)?;
            assert_eq!(whole.spark_programs(), RoutedPrograms { prefill: Policy::Int8, decode: Policy::Int8, c6_decode: false });
            assert_eq!(whole.spark_exports()?, [1, 16, 64, 256, 1024, 2048, 2752, 4096]);
            whole.check_spark_layers(41)?;
            assert_eq!(whole.cards_only_reason(Onboard::Auto, 41)?, None);
            for capacity in [64, 16, 1] {
                for rank in 0..sparks {
                    std::fs::remove_dir_all(whole.spark_dir(rank).join(format!("m{capacity}-a8-decode")))?;
                    let bank = open(&request)?;
                    assert_eq!(bank.programs, whole.programs, "the cards run what they did");
                    bank.check_spark_layers(0)?;
                    let why = bank.cards_only_reason(Onboard::Auto, 41)?.context("expected a local solve")?;
                    assert!(why.contains("-a8-decode") && why.contains("every expert layer"), "{why}");
                    let error = format!("{:#}", bank.cards_only_reason(Onboard::Layers(34), 41).unwrap_err());
                    for part in ["7 expert layers are on Sparks", "only some of the INT8 decode programs", "-a8-decode",
                        "Rebuild the Sparks' package exl3-hy4f-k", "CUTEAFD_FITQ_A8_DECODE", "RTX_EXPERT_LAYERS=all",
                        "EXL3_DECODE=core:int8,rtx:exact"] { assert!(error.contains(part), "{error:?} lacks {part:?}"); }
                    // The offline workspace bound remains available without installed decode programs.
                    let executions = executions(&whole, 4096, 1);
                    bank.spark_workspace(rank, &executions)?;
                }
            }
            // In 16 bits nothing asks for them.
            let exact = open(&RoutedRequest { decode: Policy::Exact, ..request })?;
            exact.check_spark_layers(41)?;
            // Without any layout here, the launcher and each Spark check the Sparks' own build.
            for rank in 0..sparks { std::fs::remove_dir_all(whole.spark_dir(rank))?; }
            let remote = open(&request)?;
            assert!(!remote.sparks_installed);
            remote.check_spark_layers(41)?;
            assert_eq!(remote.cards_only_reason(Onboard::Auto, 41)?, None);
        }
    }
    Ok(())
}

/// Of the installed classes the smallest that decodes every code runs, with the memory its own files record.
#[test]
fn the_smallest_installed_class_runs() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let low = package(pair(["fq2", "fq1p5"]));
    let of = |class, c6_decode| Fitq2RoutedPrograms::Slots(SlotPrograms { class, c6_decode });
    let open = |package: &Package| RoutedBank::open(&package.view, &package.catalog,
        &RoutedRequest { sparks: 2, ..launch(&dir.path().join("PROGRAMS.json")) });
    let mut scratch = None;
    // From the widest class down, so each one is installed beside the wider ones. X has no C6 decode.
    for (class, c6) in [(SlotClass::X, false), (SlotClass::H, true), (SlotClass::L, true)] {
        write_programs(dir.path(), of(class, c6), &[1], &[2]);
        let bank = open(&low)?;
        assert_eq!((bank.routed, bank.programs.c6_decode), (of(class, c6), c6));
        assert!(bank.card_dir().starts_with(dir.path().join("exl3").join(package_name(of(class, c6)))));
        let recorded = bank.card_workspace()?[0];
        assert_eq!(*scratch.get_or_insert(recorded), recorded, "{class:?}");
        let int8 = RoutedBank::open(&low.view, &low.catalog, &RoutedRequest { decode: Policy::Int8, ..launch(&dir.path().join("PROGRAMS.json")) })?;
        assert_eq!((int8.routed, int8.programs.decode), (of(class, c6), Policy::Int8));
        // This class alone gets larger buffers: the plan charges them, and the next class doesn't.
        let path = bank.card_dir().join("m4096-a8/v41_exl3.json");
        let mut manifest: Value = serde_json::from_slice(&std::fs::read(&path)?)?;
        for buffer in manifest["buffers"].as_object_mut().unwrap().values_mut() {
            buffer["bytes"] = (buffer["bytes"].as_u64().unwrap() + (1 << 20)).into();
        }
        std::fs::write(&path, serde_json::to_vec(&manifest)?)?;
        assert!(open(&low)?.card_workspace()?[0] > recorded, "{class:?}");
        // A package that needs X never takes a narrower class.
        assert_eq!(open(mixed())?.routed, of(SlotClass::X, false));
    }
    std::fs::remove_dir_all(dir.path().join("exl3").join(package_name(of(SlotClass::X, false))))?;
    let error = refusal(mixed(), launch(&dir.path().join("PROGRAMS.json")));
    assert!(error.contains("no expert programs exl3-hy4f-k") && error.contains("q3k5p5"), "{error}");
    Ok(())
}

/// What a launch cannot run is refused from files alone.
#[test]
fn missing_programs_and_layouts_are_refused_by_name() -> Result<()> {
    let refused = |package: &Package, change: &dyn Fn(&Path), launched: &dyn Fn(RoutedRequest<'_>) -> String, says: &[&str]| {
        let dir = tempfile::tempdir().unwrap();
        let routed = package.catalog.routed_programs().unwrap();
        let programs = write_programs(dir.path(), routed, &[1, 2], &[1, 2, 4]);
        change(&dir.path().join("exl3").join(package_name(routed)));
        let error = launched(launch(&programs));
        for part in says { assert!(error.contains(part), "{error:?} lacks {part:?}"); }
    };
    let remove = |path: &'static str| move |package: &Path| std::fs::remove_dir_all(package.join(path)).unwrap();
    let edit = |path: &'static str, key: &'static str, value: Value| move |package: &Path| {
        let path = package.join(path).join("v41_exl3.json");
        let mut manifest: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        manifest[key] = value.clone();
        std::fs::write(path, serde_json::to_vec(&manifest).unwrap()).unwrap();
    };
    let on = |package: &'static Package, cards: usize, sparks: usize, prefill: Request| move |launch: RoutedRequest<'_>|
        refusal(package, RoutedRequest { cards, sparks, prefill, ..launch });
    let (auto, int8) = (Request::Auto, Request::Int8);
    let keep = |_: &Path| {};

    refused(mixed(), &|package| std::fs::remove_dir_all(package).unwrap(), &on(mixed(), 1, 0, auto),
        &["no expert programs exl3-hy4f-k", "is missing"]);
    refused(mixed(), &remove("rtx-tp2"), &on(mixed(), 2, 0, auto), &["2 cards", "rtx-tp2"]);
    refused(mixed(), &remove("rtx-tp1/m2048"), &on(mixed(), 1, 0, auto), &["rtx-tp1/m2048"]);
    refused(mixed(), &remove("rtx-tp1/m16"), &on(mixed(), 1, 4, auto), &["rtx-tp1/m16"]);
    refused(mixed(), &remove("tp4-rank3"), &on(mixed(), 1, 4, auto), &["one of 4 Sparks", "tp4-rank3"]);
    refused(mixed(), &remove("tp4-rank2/m80"), &on(mixed(), 1, 4, auto), &["Spark program", "tp4-rank2/m80"]);
    for sparks in [3, 5, 8] {
        refused(mixed(), &keep, &on(mixed(), 1, sparks, auto), &["[1, 2, 4] Sparks", &format!("not on {sparks}")]);
    }
    for cards in [0, 3] { refused(mixed(), &keep, &on(mixed(), cards, 0, auto), &["1 or 2 cards"]); }

    // The C6 programs a package decodes with are needed too, and no other kernel takes their place.
    let c6 = package(pair(["fq2", "fq1p5"]));
    let on_c6 = |launch: RoutedRequest<'_>| refusal(&c6, launch);
    refused(&c6, &remove("rtx-tp1/m80-c6"), &on_c6, &["RTX program", "rtx-tp1/m80-c6"]);
    refused(&c6, &|package| {
        std::fs::copy(package.join("rtx-tp1/m80/v41_exl3.json"), package.join("rtx-tp1/m80-c6/v41_exl3.json")).unwrap();
    }, &on_c6, &["rtx-tp1/m80-c6"]);

    // INT8 that is asked for never becomes 16 bits.
    let remove_int8 = |layouts: &'static [&'static str]| move |package: &Path| for layout in layouts {
        for capacity in [256, 1024, 2048, 2752, 4096] {
            std::fs::remove_dir_all(package.join(layout).join(format!("m{capacity}-a8"))).unwrap();
        }
    };
    refused(mixed(), &remove_int8(&["rtx-tp1"]), &on(mixed(), 1, 0, int8), &["EXL3_PREFILL=int8", "has none"]);
    refused(mixed(), &remove_int8(&["tp2-rank0", "tp2-rank1"]), &on(mixed(), 1, 2, int8), &["EXL3_PREFILL=int8", "slot package"]);
    // Nor does a build that lacks some of them, whether they are asked for or not.
    for prefill in [auto, int8] {
        for (path, sparks) in [("rtx-tp1/m1024-a8", 0), ("tp2-rank1/m4096-a8", 2)] {
            refused(mixed(), &remove(path), &on(mixed(), 1, sparks, prefill), &["only some", path, "EXL3_PREFILL=exact"]);
        }
        refused(mixed(), &remove_int8(&["tp2-rank1"]), &on(mixed(), 1, 2, prefill), &["only some", "tp2-rank1/m256-a8"]);
    }

    // Programs of another shape, chip, code set or capacity.
    for (path, key, value, says) in [
        ("rtx-tp2/m80", "intermediate", 1536.into(), "geometry mismatch"),
        ("rtx-tp2/m80", "capacity", 128.into(), "capacity mismatch"),
        ("rtx-tp2/m80", "swiglu_limit", Value::Null, "SwiGLU limit"),
        ("rtx-tp2/m80", "compute", serde_json::json!([12, 1]), "compute target"),
        ("rtx-tp2/m80", "output_dtype", "bf16".into(), "output_dtype"),
        ("rtx-tp2/m80", "bits", serde_json::json!([4, 5]), "class X"),
        ("tp2-rank1/m80", "fitq2_routed_layout", "option_c_n64_major".into(), "tile order"),
        ("tp2-rank1/m256", "row_addresses", true.into(), "row_addresses"),
    ] {
        refused(mixed(), &edit(path, key, value), &on(mixed(), 2, 2, auto), &[path, says]);
    }
    // The INT8 programs of a Spark read one FC1 row for both matrices.
    refused(mixed(), &edit("tp2-rank1/m256-a8", "fitq_ws_a8", serde_json::json!({"shared_fc1_rotation":false})),
        &on(mixed(), 1, 2, int8), &["tp2-rank1/m256-a8", "shared_fc1_rotation"]);
    // Row-addressed programs cannot read a FITQ 2.0 package.
    for (layout, suffix) in [("rtx-tp1", "segments"), ("tp2-rank1", "segments-a8")] {
        refused(mixed(), &|package| {
            let segments = package.join(layout).join(format!("m{}-{suffix}", cuteafd_core::spark_executions::SEGMENT_MAX_ROWS));
            std::fs::create_dir_all(&segments).unwrap();
            std::fs::write(segments.join("v41_exl3.json"), "{}").unwrap();
        }, &on(mixed(), 1, 2, auto), &[layout, "row-addressed", suffix]);
    }

    // A Spark's prefill replies hold sums, so no format that needs the experts' rows.
    refused(mixed(), &keep, &|launch| refusal(mixed(), RoutedRequest { sparks: 2, prefill_reply: SparkReplyFormat::Nvfp4, ..launch }),
        &["SPARK_PREFILL_REPLY_FORMAT"]);
    refused(mixed(), &keep, &|launch| refusal(mixed(), RoutedRequest { rows: 64, decode_rows: 80, ..launch }), &["80 decode rows"]);
    Ok(())
}

/// Without any INT8 programs auto prefills in 16 bits, and `exact` / `sparks:exact` does not ask for them.
#[test]
fn a_build_without_int8_programs_prefills_in_16_bits() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let programs = write_programs(dir.path(), mixed().catalog.routed_programs()?, &[1], &[2]);
    let package = dir.path().join("exl3").join(package_name(mixed().catalog.routed_programs()?));
    let open = |prefill| -> Result<_> {
        let bank = RoutedBank::open(&mixed().view, &mixed().catalog, &RoutedRequest { sparks: 2, prefill, ..launch(&programs) })?;
        Ok((bank.programs.prefill, bank.spark_prefill))
    };
    assert_eq!(open(Request::Auto)?, (Policy::Int8, Policy::Int8));
    assert_eq!(open("sparks:exact".parse().unwrap())?, (Policy::Exact, Policy::Exact));
    // Partial Spark A8 fails closed under auto and int8, while exact / sparks:exact still open.
    std::fs::remove_dir_all(package.join("tp2-rank1/m1024-a8"))?;
    assert!(open(Request::Auto).unwrap_err().to_string().contains("tp2-rank1/m1024-a8"));
    assert_eq!(open(Request::Exact)?, (Policy::Exact, Policy::Exact));
    assert_eq!(open("sparks:exact".parse().unwrap())?, (Policy::Exact, Policy::Exact));
    // Removing all Spark A8 falls back to Spark A16 under auto while keeping RTX INT8, and refuses forced int8.
    for capacity in [256, 1024, 2048, 2752, 4096] {
        for rank in 0..2 {
            let path = package.join(format!("tp2-rank{rank}/m{capacity}-a8"));
            if path.exists() { std::fs::remove_dir_all(path)?; }
        }
    }
    assert_eq!(open(Request::Auto)?, (Policy::Int8, Policy::Exact));
    assert!(open(Request::Int8).unwrap_err().to_string().contains("slot package"));
    assert!(open("sparks:int8".parse().unwrap()).unwrap_err().to_string().contains("slot package"));
    // Removing RTX A8 too puts both cards and Sparks at 16 bits under auto.
    std::fs::remove_dir_all(package.join("rtx-tp1/m1024-a8"))?;
    assert_eq!(open(Request::Exact)?, (Policy::Exact, Policy::Exact));
    for capacity in [256, 2048, 2752, 4096] { std::fs::remove_dir_all(package.join(format!("rtx-tp1/m{capacity}-a8")))?; }
    assert_eq!(open(Request::Auto)?, (Policy::Exact, Policy::Exact));
    Ok(())
}

/// A package made for other activation blocks prefills in 16 bits, and INT8 that is asked for is refused.
#[test]
fn activations_that_rule_out_int8_are_respected() -> Result<()> {
    for (block, allowed) in [(128.into(), true), (64.into(), false), (Value::Null, false)] {
        let dir = tempfile::tempdir()?;
        super::super::fixture::write(dir.path(), |manifest| manifest["meta"]["a8_block_size"] = block.clone());
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let catalog = Catalog::open(&view)?;
        let programs = write_programs(dir.path(), catalog.routed_programs()?, &[1], &[]);
        let bank = |prefill| RoutedBank::open(&view, &catalog, &RoutedRequest { sparks: 2, prefill, ..launch(&programs) });
        let auto = bank(Request::Auto)?;
        let expected = if allowed { Policy::Int8 } else { Policy::Exact };
        assert_eq!((auto.programs.prefill, auto.spark_prefill, auto.missing_card_a8),
            (expected, expected, None), "{block}");
        match bank(Request::Int8) {
            Ok(bank) => assert!(allowed && (bank.programs.prefill, bank.spark_prefill) == (Policy::Int8, Policy::Int8), "{block}"),
            Err(error) => assert!(!allowed && format!("{error:#}").contains("a8_block_size=128"), "{block}: {error:#}"),
        }
        // INT8 decode on cards alone, with all its programs installed, whatever prefill runs in.
        for prefill in [Request::Auto, Request::Exact] {
            let request = RoutedRequest { prefill, decode: Policy::Int8, ..launch(&programs) };
            match RoutedBank::open(&view, &catalog, &request) {
                Ok(bank) => assert!(allowed && bank.programs.decode == Policy::Int8, "{block} {prefill:?}"),
                Err(error) => assert!(!allowed && error.is::<NoInt8>() && error.to_string().contains("a8_block_size=128"),
                    "{block} {prefill:?}: {error:#}"),
            }
            let mut exact = RoutedBank::open(&view, &catalog, &RoutedRequest { decode: Policy::Exact, ..request })?;
            assert_eq!(exact.programs.decode, Policy::Exact, "{block} {prefill:?}");
            // The layers' own check asks about decode too, not only about prefill.
            exact.card_layers(&view, &catalog, 0, &[1])?;
            exact.programs.decode = Policy::Int8;
            assert_eq!(exact.card_layers(&view, &catalog, 0, &[1]).is_ok(), allowed, "{block} {prefill:?}");
        }
    }
    Ok(())
}

/// INT8 decode needs all of its programs, checked, in whatever prefill runs.
#[test]
fn int8_decode_beside_16_bit_prefill_checks_its_programs() -> Result<()> {
    let package = mixed();
    let routed = package.catalog.routed_programs()?;
    for (prefill, runs, kernel) in [(Request::Exact, Policy::Exact, SlotKernel::A16Prefill), (Request::Auto, Policy::Int8, SlotKernel::A8Prefill)] {
        for cards in [1, 2] {
            let dir = tempfile::tempdir()?;
            let programs = write_programs(dir.path(), routed, &[cards], &[]);
            let request = RoutedRequest { cards, prefill, decode: Policy::Int8, ..launch(&programs) };
            let bank = RoutedBank::open(&package.view, &package.catalog, &request)?;
            assert_eq!((bank.programs.prefill, bank.programs.decode), (runs, Policy::Int8));
            assert_eq!([1, 16, 64, 256].map(|rows| bank.programs.slot_kernel(rows)),
                [SlotKernel::A8Decode, SlotKernel::A8Decode, SlotKernel::A8Decode, kernel]);
            for rank in 0..cards { bank.card_layers(&package.view, &package.catalog, rank, &[1, 41])?; }
            for capacity in [1, 16, 64] {
                let export = bank.card_dir().join(format!("m{capacity}-a8-decode"));
                let path = export.join("v41_exl3.json");
                let good = std::fs::read(&path)?;
                // Another kernel's program under this name, and none.
                let mut manifest: Value = serde_json::from_slice(&good)?;
                manifest["fitq2_slots"]["path"] = "a16_decode".into();
                std::fs::write(&path, serde_json::to_vec(&manifest)?)?;
                let error = refusal(package, request);
                assert!(error.contains(&format!("m{capacity}-a8-decode")), "{prefill:?}, {cards} cards: {error}");
                std::fs::remove_file(&path)?;
                let error = refusal(package, request);
                assert!(error.contains(&format!("m{capacity}-a8-decode")) && error.contains("only some"), "{prefill:?}, {cards} cards: {error}");
                std::fs::write(&path, &good)?;
            }
            RoutedBank::open(&package.view, &package.catalog, &request)?;
        }
    }
    Ok(())
}

/// Two-code packages prefill in INT8 on Sparks when A8 programs are present, fall back to
/// A16 under `auto` when absent, and refuse forced `int8` without them (#1194).
#[test]
fn an_fq2_fq3_package_prefills_in_int8_on_sparks_and_falls_back_when_absent() -> Result<()> {
    let k2 = package(pair(["fq2", "fq3"]));
    let routed = k2.catalog.routed_programs()?;
    assert_eq!(routed, class(SlotClass::M, true));
    let dir = tempfile::tempdir()?;
    let programs = write_programs(dir.path(), routed, &[1], &[2]);
    let launch = RoutedRequest { sparks: 2, ..launch(&programs) };
    let bank = RoutedBank::open(&k2.view, &k2.catalog, &launch)?;
    assert_eq!((bank.programs.prefill, bank.spark_prefill), (Policy::Int8, Policy::Int8));
    let int8_bank = RoutedBank::open(&k2.view, &k2.catalog, &RoutedRequest { prefill: Request::Int8, ..launch })?;
    assert_eq!((int8_bank.programs.prefill, int8_bank.spark_prefill), (Policy::Int8, Policy::Int8));
    let exact_bank = RoutedBank::open(&k2.view, &k2.catalog, &RoutedRequest { prefill: Request::Exact, ..launch })?;
    assert_eq!((exact_bank.programs.prefill, exact_bank.spark_prefill), (Policy::Exact, Policy::Exact));
    for rank in 0..2 {
        for capacity in [256, 1024, 2048, 2752, 4096] {
            std::fs::remove_dir_all(
                dir.path().join("exl3").join(package_name(routed)).join(format!("tp2-rank{rank}/m{capacity}-a8")),
            )?;
        }
    }
    let fallback = RoutedBank::open(&k2.view, &k2.catalog, &launch)?;
    assert_eq!((fallback.programs.prefill, fallback.spark_prefill), (Policy::Int8, Policy::Exact));
    assert!(refusal(&k2, RoutedRequest { prefill: Request::Int8, ..launch }).contains("EXL3_PREFILL=int8"));
    Ok(())
}

/// Without Spark programs in this build a Spark checks its own, so it must be told what was asked for.
#[test]
fn sparks_without_layouts_here_get_the_prefill_that_was_asked_for() -> Result<()> {
    for pkg in [mixed(), two_codes()] {
        let dir = tempfile::tempdir()?;
        let programs = write_programs(dir.path(), pkg.catalog.routed_programs()?, &[1], &[]);
        for sparks in [1, 2, 4] {
            for (prefill, card, spark) in [
                (Request::Int8, Policy::Int8, Policy::Int8),
                (Request::Auto, Policy::Int8, Policy::Int8),
                ("sparks:auto".parse().unwrap(), Policy::Int8, Policy::Int8),
                ("sparks:int8".parse().unwrap(), Policy::Int8, Policy::Int8),
                (Request::Exact, Policy::Exact, Policy::Exact),
                ("sparks:exact".parse().unwrap(), Policy::Exact, Policy::Exact),
                ("core:int8,sparks:exact".parse().unwrap(), Policy::Exact, Policy::Exact),
            ] {
                let bank = RoutedBank::open(&pkg.view, &pkg.catalog, &RoutedRequest { sparks, prefill, ..launch(&programs) })?;
                assert_eq!((bank.programs.prefill, bank.spark_prefill), (card, spark), "{sparks} Sparks, {prefill:?}");
            }
        }
    }
    Ok(())
}

/// A package with one width for all experts runs the class X programs that a mixed package has installed: in INT8 for
/// prefill and decode on the cards, and with the experts on Sparks.
#[test]
fn one_code_runs_the_programs_of_a_mixed_package() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let programs = write_programs(dir.path(), mixed().catalog.routed_programs()?, &[1, 2], &SPARK_WORLDS);
    for code in ["fq3", "fq4", "fq6"] {
        let package = package(uniform(code));
        for cards in [1, 2] {
            let bank = RoutedBank::open(&package.view, &package.catalog,
                &RoutedRequest { cards, decode: Policy::Int8, ..launch(&programs) })?;
            assert_eq!((bank.routed, bank.programs.prefill, bank.programs.decode),
                (class(SlotClass::X, false), Policy::Int8, Policy::Int8), "{code}");
            assert_eq!(bank.card_layers(&package.view, &package.catalog, 0, &[1])?.len(), 1);
            for sparks in SPARK_WORLDS {
                let bank = RoutedBank::open(&package.view, &package.catalog,
                    &RoutedRequest { cards, sparks, decode: Policy::Int8, ..launch(&programs) })?;
                assert_eq!((bank.routed, bank.spark_prefill), (class(SlotClass::X, false), Policy::Int8), "{code}");
                assert_eq!(bank.spark_programs().decode, Policy::Int8, "{code}");
                bank.check_spark_layers(41)?;
                assert_eq!(bank.spark_layers(&package.view, &package.catalog, sparks - 1, &[1])?.len(), 1);
            }
        }
    }
    Ok(())
}

/// The codes of one layer and how often each is a gate/up and a down matrix, by the fixture's rule or by `code`.
fn uses(layer: usize, code: impl Fn(&str) -> Option<&'static str>) -> std::collections::BTreeMap<&'static str, [u64; 2]> {
    let mut uses = std::collections::BTreeMap::<_, [u64; 2]>::new();
    for expert in 0..512 {
        for (down, matrix) in [(false, "gate_up"), (true, "down")] {
            let name = format!("model.layers.{layer}.mlp.experts.{expert}.{matrix}");
            let code = code(&name).unwrap_or(super::super::fixture::expert_code(layer, expert, down));
            uses.entry(code).or_default()[usize::from(down)] += 1;
        }
    }
    uses
}

/// Bytes of a layer on one of `world` ranks, from the format: 1536 x 1536 / `world` weights per matrix, an F32 scale per
/// output row, F16 signs, an expert table; every region starts at a multiple of 256, and the scales come last.
fn layer_bytes(uses: &std::collections::BTreeMap<&'static str, [u64; 2]>, world: u64) -> u64 {
    let quarter_bits = |code: &str| match code {
        "fq0p5" => 2, "fq0p75" => 3, "fq1" => 4, "fq1p25" => 5, "fq1p5" => 6, "fq1p75" => 7, "fq2" => 8, "fq2p5" => 10,
        "fq3" => 12, "fq3p5" => 14, "fq4" => 16, "fq4p5" => 18, "fq5" => 20, "fq5p5" => 22, "fq6" => 24, other => panic!("{other}"),
    };
    let (weights, rows) = (1536 * 1536 / world, 1536 / world);
    let (mut regions, mut scales) = (Vec::new(), Vec::new());
    for (code, &[gate_up, down]) in uses {
        let matrix = weights * quarter_bits(code) / 32;
        // fq4 and fq6 have their unit in the scales; every other code has it in 16 bytes before them.
        let header = if matches!(*code, "fq4" | "fq6") { 0 } else { 16 };
        // A code without a matrix of one kind keeps 16 bytes in their place.
        regions.extend([2 * gate_up * matrix, down * matrix].map(|bytes| bytes.max(16)));
        scales.extend([2 * gate_up * rows * 4, down * 1536 * 4].map(|bytes| header + bytes.max(16)));
    }
    // Signs of gate, up and down inputs and outputs; then the table of three matrices per expert, the expert map, one
    // empty scale and the unit scales.
    regions.extend([512 * 1536 * 2; 3]);
    regions.extend([512 * rows * 3 * 2, 512 * 3 * 4, 512 * 4, 4, 512 * 4]);
    let last = scales.pop().unwrap();
    regions.into_iter().chain(scales).map(|bytes: u64| bytes.next_multiple_of(256)).sum::<u64>() + last
}

/// Every rank holds its share of every expert in that expert's code, and nothing else.
#[test]
fn ranks_hold_hand_computed_bytes_in_the_codes_of_their_experts() -> Result<()> {
    // Layer 7 has one expert in fq6 and one with only its down matrix in fq5; every other matrix is fq1p5.
    let rare = |name: &str| -> Option<&'static str> {
        let (layer, tail) = name.split_once(".mlp.experts.")?;
        Some(match (layer, tail) {
            ("model.layers.7", "300.gate_up" | "300.down") => "fq6",
            ("model.layers.7", "511.down") => "fq5",
            ("model.layers.7", _) => "fq1p5",
            _ => return None,
        })
    };
    let package = package(rare);
    let dir = tempfile::tempdir()?;
    let programs = write_programs(dir.path(), package.catalog.routed_programs()?, &[1, 2], &[]);
    let markers = |codes: &[&str]| -> Vec<u32> {
        codes.iter().map(|code| cuteafd_loader_io::formats::fitq2::slots::FITQ2_CODE_LADDER.iter()
            .find(|(name, _)| name == code).unwrap().1 as u32).collect()
    };
    for (cards, sparks) in [(1, 1), (2, 2), (1, 4)] {
        let bank = RoutedBank::open(&package.view, &package.catalog, &RoutedRequest { cards, sparks, ..launch(&programs) })?;
        for (world, spark) in [(cards, false), (sparks, true)] {
            for rank in 0..world {
                let layers = if spark { bank.spark_layers(&package.view, &package.catalog, rank, &[1, 7, 41])? }
                    else { bank.card_layers(&package.view, &package.catalog, rank, &[1, 7, 41])? };
                for ((layer, staged), codes) in layers.iter().zip([&["fq0p75", "fq1", "fq1p25"][..], &["fq1p5", "fq5", "fq6"],
                    &["fq4p5", "fq5", "fq5p5"]]) {
                    let label = format!("layer {layer} rank {rank} of {world} spark {spark}");
                    assert_eq!((staged.rank, staged.world, staged.spark), (rank, world, spark), "{label}");
                    assert_eq!((staged.local_intermediate, staged.intermediate_start), (1536 / world, rank * 1536 / world), "{label}");
                    assert_eq!(staged.arena_bytes, layer_bytes(&uses(*layer, rare), world as u64), "{label}");
                    let tiers: Vec<_> = staged.tiers.iter().map(|tier| tier.marker).collect();
                    assert_eq!(tiers, markers(codes), "{label}");
                    // The table the program reads: gate, up and down of every expert as slot and place in it.
                    let mut placed = vec![[0; 3]; tiers.len()];
                    for expert in 0..512 {
                        for (matrix, suffix) in [(0, "gate_up"), (1, "gate_up"), (2, "down")] {
                            let name = format!("model.layers.{layer}.mlp.experts.{expert}.{suffix}");
                            let code = rare(&name).unwrap_or(super::super::fixture::expert_code(*layer, expert, matrix == 2));
                            let slot = codes.iter().position(|slot| *slot == code).unwrap();
                            assert_eq!(staged.descriptor_map[matrix * 512 + expert], (slot << 9 | placed[slot][matrix]) as i32,
                                "{label} expert {expert} {suffix}");
                            placed[slot][matrix] += 1;
                        }
                    }
                }
                assert!(bank.card_layers(&package.view, &package.catalog, cards, &[1]).is_err());
                assert!(bank.spark_layers(&package.view, &package.catalog, sparks, &[1]).is_err());
                assert!(bank.card_layers(&package.view, &package.catalog, 0, &[0]).is_err(), "layer 0 has no experts");
            }
        }
    }
    Ok(())
}
