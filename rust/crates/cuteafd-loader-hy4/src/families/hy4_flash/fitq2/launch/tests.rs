use super::super::fixture::{install, package_with_source, with_own_tables, write_programs, write_with, Installed};
use super::*;
use crate::families::hy4_flash::admission::{self, Coordinator, Experts, FactsRequest};
use crate::families::hy4_flash::fitq2::routed::package_name;
use crate::placement::families::hy4_flash as place;
use cuteafd_core::{remote_arena::EngramPlacementMode, MlaKvLayout};
use cuteafd_loader_placement::placement::{planner::{Operation, PrefillShape}, ArchContext, Onboard};
use cuteafd_loader_plan::plan::deployment::{DeploymentOptions, DeploymentSpec};
use cuteafd_loader_plan::plan::{layout::LayoutOptions, spec::DraftOwnership, testing::SimulatedHost, ExpertPlacement,
    MediaMode, PlanInput, PlanOptions, PlanReport, RuntimeStatus};
use std::{collections::BTreeMap, sync::OnceLock};

/// The first and last expert layers have two codes that no pair program runs together, the others three.
fn codes(name: &str) -> Option<&'static str> {
    let (layer, tail) = name.strip_prefix("model.layers.")?.split_once(".mlp.experts.")?;
    let expert: usize = tail.split('.').next()?.parse().ok()?;
    Some(if matches!(layer, "1" | "41") { ["fq2", "fq6"][expert % 2] } else { ["fq2", "fq4", "fq6"][expert % 3] })
}

fn installed() -> &'static Installed {
    static INSTALLED: OnceLock<(tempfile::TempDir, Installed)> = OnceLock::new();
    &INSTALLED.get_or_init(|| {
        let dir = tempfile::tempdir().unwrap();
        let installed = install(dir.path(), codes);
        (dir, installed)
    }).1
}

/// `cuteafd plan --layout` on raptor's cards; `edit` changes the options.
fn plan(view: &CheckpointView, layout: [usize; 2], edit: impl Fn(&mut PlanOptions, &mut LayoutOptions)) -> Result<PlanReport> {
    Ok(PlanInput::open_view_with_families(view, crate::FAMILIES)?.plan(&options(layout, edit))?)
}

fn options([gpus, sparks]: [usize; 2], edit: impl Fn(&mut PlanOptions, &mut LayoutOptions)) -> PlanOptions {
    let mut host = SimulatedHost::raptor();
    host.gpu_count = gpus;
    let mut layout = host.layout();
    layout.workspace_manifest = Some(installed().programs.clone());
    let mut options = PlanOptions { coordinator_budget_bytes: host.gpu_bytes, placement: ExpertPlacement::from_spark_ranks(sparks),
        draft_ownership: Some(DraftOwnership::BundledDfly2), decode_rows: Some(64), vision: MediaMode::Auto, ..Default::default() };
    layout.tp2_dflash = gpus == 2;
    edit(&mut options, &mut layout);
    options.layout = Some(layout);
    options
}

/// Why a launch is refused, from the error or from the hints of a plan that does not start.
#[track_caller]
fn why(plan: Result<PlanReport>) -> String {
    match plan {
        Ok(report) => {
            assert!(!report.fits && !report.executable(), "{:?}", report.hints);
            report.hints.iter().map(|hint| format!("{} {}", hint.what, hint.how)).collect::<Vec<_>>().join("\n")
        }
        Err(error) => format!("{error:#}"),
    }
}

#[test]
fn every_layout_has_a_plan_that_starts() -> Result<()> {
    let view = &installed().view;
    for layout in [[1, 0], [1, 1], [1, 2], [1, 4], [2, 0], [2, 2]] {
        let mut workspace = Vec::new();
        for prefill in [Request::Auto, Request::Exact] {
            let report = plan(view, layout, |_, options| options.fitq_prefill = prefill)?;
            assert!(report.fits && report.executable(), "{layout:?} {prefill}: {:?}", report.hints);
            assert_ne!(report.runtime, Some(RuntimeStatus::Planned));
            assert!(report.onboard_layers.is_some() && report.memory_layout.as_ref().unwrap().pool_tokens >= 1 << 18, "{layout:?} {prefill}");
            report.fitq2.as_ref().unwrap().resident_accounting.as_ref().unwrap().validate()?;
            // What the launcher reads.
            let options = DeploymentOptions { rtx_gpus: layout[0], speculator: "dfly2".into(), ..Default::default() };
            let deployment = DeploymentSpec::from_report(&report, &options)?;
            let sparks = if layout[0] == 2 { 0 } else { layout[1] };
            assert_eq!((deployment.family, deployment.executable, deployment.spark_expert_world, deployment.decode_rows),
                ("hy4_flash", true, sparks, 64), "{layout:?}");
            let package = format!("exl3/{}", package_name(Catalog::open(view)?.routed_programs()?));
            let layouts: Vec<_> = (0..sparks).flat_map(|rank| [1, 16, 64].map(|rows| format!("tp{sparks}-rank{rank}/m{rows}-a8-decode")))
                .collect();
            assert!(layouts.iter().all(|layout| installed().programs.with_file_name(&package).join(layout).is_dir()), "{package} {layouts:?}");
            let want = if sparks == 0 { Default::default() } else { BTreeMap::from([(package, layouts)]) };
            assert_eq!(deployment.artifact_requirements.spark_packages, want);
            let layout_report = report.memory_layout.as_ref().unwrap();
            let spark_ws: u64 = if sparks > 0 {
                layout_report.devices[layout[0]].items.iter()
                    .filter(|item| item.category == cuteafd_core::memory_layout::Category::Workspace)
                    .map(|item| item.bytes)
                    .sum()
            } else { 0 };
            workspace.push([
                layout_report.devices[0].items.iter().filter(|item| item.group.contains("RTX expert workspace")).map(|item| item.bytes).sum::<u64>(),
                layout_report.devices[0].items.iter().filter(|item| item.group.contains("native compact-core scratch")).map(|item| item.bytes).sum::<u64>(),
                spark_ws,
            ]);
        }
        // INT8 prefill needs less scratch, for the experts (RTX and Sparks) and for the core.
        assert!(workspace[0][0] < workspace[1][0] && workspace[0][1] < workspace[1][1], "{layout:?}: {workspace:?}");
        if layout[0] == 1 && layout[1] > 0 {
            assert!(workspace[0][2] < workspace[1][2], "{layout:?} Spark workspace should shrink under auto INT8: {workspace:?}");
        }
    }
    Ok(())
}

/// A build with class X alone runs a package that needs less, and the plan names the programs it takes.
#[test]
fn the_plan_names_the_wider_class_it_takes() -> Result<()> {
    takes_the_wider_class(|expert| ["fq3", "fq4", "fq4p5"][expert % 3], false)
}

/// The same for a package with one width for all experts.
#[test]
fn a_package_of_one_code_plans_with_the_programs_of_a_mixed_one() -> Result<()> {
    takes_the_wider_class(|_| "fq4", true)
}

fn takes_the_wider_class(code: impl Fn(usize) -> &'static str, c6_decode: bool) -> Result<()> {
    use cuteafd_loader_io::formats::fitq2::slots::{SlotClass, SlotPrograms};
    use cuteafd_loader_placement::formats::fitq2::Fitq2RoutedPrograms;
    let dir = tempfile::tempdir()?;
    let low = install(dir.path(), |name| {
        let (_, tail) = name.split_once(".mlp.experts.")?;
        Some(code(tail.split('.').next()?.parse().ok()?))
    });
    let needed = Catalog::open(&low.view)?.routed_programs()?;
    let wider = Fitq2RoutedPrograms::Slots(SlotPrograms { class: SlotClass::X, c6_decode: false });
    assert_eq!(needed, Fitq2RoutedPrograms::Slots(SlotPrograms { class: SlotClass::H, c6_decode }));
    let exl3 = low.programs.with_file_name("exl3");
    for (installed, noted) in [(needed, false), (wider, true)] {
        if noted {
            let build = tempfile::tempdir_in(dir.path())?;
            write_programs(build.path(), wider, &[1], &[2]);
            std::fs::remove_dir_all(exl3.join(package_name(needed)))?;
            std::fs::rename(build.path().join("exl3").join(package_name(wider)), exl3.join(package_name(wider)))?;
        }
        let report = PlanInput::open_view_with_families(&low.view, crate::FAMILIES)?.plan(&options([1, 2], |_, options| {
            options.workspace_manifest = Some(low.programs.clone());
            options.onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0));
        }))?;
        assert!(report.fits && report.executable(), "{:?}", report.hints);
        assert_eq!(serde_json::to_value(&report)?["fitq2"]["routed_abi"], "slots");
        let name = package_name(installed);
        assert_eq!(report.experts.as_ref().unwrap().package, name.replacen("exl3-hy4f-", "hy4f:exl3-", 1));
        let notes = &report.memory_layout.as_ref().unwrap().notes;
        assert_eq!(notes.iter().any(|note| note.contains("of a wider class run it")), noted, "{notes:?}");
        // The launcher asks the Sparks for the same package.
        let options = DeploymentOptions { rtx_gpus: 1, speculator: "dfly2".into(), ..Default::default() };
        let deployment = DeploymentSpec::from_report(&report, &options)?;
        assert_eq!(deployment.artifact_requirements.spark_packages.into_keys().collect::<Vec<_>>(), [format!("exl3/{name}")]);
    }
    Ok(())
}

/// Two-code packages also default to Spark INT8 prefill and shrink Spark workspace accordingly (#1194).
#[test]
fn a_two_code_package_shrinks_spark_workspace_under_auto_int8() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let pair = install(dir.path(), |name| {
        let (_, tail) = name.split_once(".mlp.experts.")?;
        Some(if tail.split('.').next()?.parse::<usize>().ok()? % 2 == 0 { "fq3" } else { "fq3p5" })
    });
    assert!(matches!(Catalog::open(&pair.view)?.routed_programs()?,
        cuteafd_loader_placement::formats::fitq2::Fitq2RoutedPrograms::Slots(_)));
    for layout in [[1, 1], [1, 2], [1, 4]] {
        let mut spark_ws = Vec::new();
        for prefill in [Request::Auto, Request::Int8, Request::Exact] {
            let report = PlanInput::open_view_with_families(&pair.view, crate::FAMILIES)?.plan(&options(
                layout,
                |_, opts| {
                    opts.workspace_manifest = Some(pair.programs.clone());
                    opts.fitq_prefill = prefill;
                    // Keep routed layers on Sparks so the 3.25-bit package does not onboard all 41 layers onto 1x RTX.
                    opts.onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0));
                },
            ))?;
            assert!(report.fits && report.executable(), "{layout:?} {prefill}: {:?}", report.hints);
            assert_eq!(report.spark_ranks, layout[1], "{layout:?} {prefill}");
            assert_eq!(serde_json::to_value(&report)?["fitq2"]["routed_abi"], "slots");
            let layout_report = report.memory_layout.as_ref().unwrap();
            let ws: u64 = layout_report.devices[layout[0]].items.iter()
                .filter(|item| item.category == cuteafd_core::memory_layout::Category::Workspace)
                .map(|item| item.bytes)
                .sum();
            spark_ws.push(ws);
        }
        assert_eq!(spark_ws[0], spark_ws[1], "{layout:?}: paired auto matches int8: {spark_ws:?}");
        assert!(spark_ws[0] < spark_ws[2], "{layout:?}: paired Spark workspace shrinks under auto INT8: {spark_ws:?}");
    }
    Ok(())
}

/// Copies the experts' programs without the INT8 decode of `capacities`, and counts what it leaves out.
fn without_int8_experts(from: &std::path::Path, to: &std::path::Path, capacities: &[&str]) -> Result<usize> {
    std::fs::create_dir_all(to)?;
    let mut left_out = 0;
    for entry in std::fs::read_dir(from)? {
        let (path, name) = { let entry = entry?; (entry.path(), entry.file_name().into_string().unwrap()) };
        if name.strip_suffix("-a8-decode").is_some_and(|capacity| capacities.contains(&capacity)) { left_out += 1; }
        else if path.is_dir() { left_out += without_int8_experts(&path, &to.join(name), capacities)?; }
        else { std::fs::copy(&path, to.join(name))?; }
    }
    Ok(left_out)
}

/// `EXL3_DECODE`: `auto` decodes the core and the experts in INT8, and takes 16 bits, for each of them alone, only where the
/// launch or the whole build has no INT8 decode for it. What is asked by name and can't run is refused, and so is a build with
/// a part of the programs.
#[test]
fn the_core_and_the_experts_decode_in_int8_where_each_has_the_programs() -> Result<()> {
    use cuteafd_loader_placement::plan::{fitq_decode::{Decision, Decode}, fitq_prefill::Policy};
    let view = &installed().view;
    let ask = |value: &'static str| move |_: &mut PlanOptions, options: &mut LayoutOptions| options.fitq_decode = value.parse().unwrap();
    let core = Decode { core: Policy::Int8, routed: Policy::Exact };
    let on_sparks = Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(1));
    for layout in [[1, 0], [1, 2], [2, 0]] {
        let scratch = |report: &PlanReport| report.memory_layout.as_ref().unwrap().devices[..layout[0]].iter().map(|card| card.items.iter()
            .filter(|item| item.group.contains("native compact-core scratch")).map(|item| item.bytes).sum::<u64>()).collect::<Vec<_>>();
        let [auto, exact, int8] = ["auto", "exact", "core:int8"].map(|value| plan(view, layout, ask(value)));
        let (auto, exact, int8) = (auto?, exact?, int8?);
        let best = Decision { decode: Decode::INT8, why_exact: None };
        for (report, decision) in [(&auto, best.clone()), (&exact, Decision { decode: Decode::EXACT, why_exact: None }),
            (&int8, Decision { decode: core, why_exact: None })] {
            assert!(report.fits && report.executable(), "{layout:?}: {:?}", report.hints);
            assert_eq!(report.exl3_decode, Some(decision), "{layout:?}");
        }
        assert_eq!(scratch(&auto), scratch(&int8));
        let launch = Launch::open(&Checkpoint::open_view(view)?, Arc::new(Catalog::open(view)?), &LaunchRequest {
            programs: &installed().programs, gpus: layout[0], attention: AttentionPlacement::Heads, sparks: layout[1],
            rows: DenseRows { prefill: int8.prefill_unit_rows.context("no unit")? as usize, decode: 64 }, prefill: Request::Auto,
            decode: "auto".parse().unwrap(), buckets: Default::default(), prefill_reply: SparkReplyFormat::Bf16 })?;
        assert_eq!(launch.decode, best);
        assert_eq!(launch.bank.programs.decode, best.decode.routed);
        let bound: Vec<_> = launch.dense.cards.iter().map(|card| card.scratch.as_ref().unwrap().packed_bytes().unwrap() as u64).collect();
        assert_eq!(scratch(&int8), bound, "{layout:?}");
        assert_ne!(scratch(&int8), scratch(&exact), "{layout:?}");
    }
    // The experts too, or alone, on cards and on Sparks.
    for (value, decode) in [("int8", Decode::INT8), ("rtx:int8", Decode { routed: Policy::Int8, ..Decode::EXACT })] {
        for layout in [[1, 0], [2, 0]] {
            let report = plan(view, layout, ask(value))?;
            assert!(report.fits && report.executable(), "{value} {layout:?}: {:?}", report.hints);
            assert_eq!(report.exl3_decode, Some(Decision { decode, why_exact: None }), "{value} {layout:?}");
        }
        for sparks in [1, 2, 4] {
            let report = plan(view, [1, sparks], |options, layout| { ask(value)(options, layout); layout.onboard = on_sparks; })?;
            assert!(report.executable() && report.spark_expert_world() == sparks, "{value}: {:?}", report.hints);
            assert_eq!(report.exl3_decode, Some(Decision { decode, why_exact: None }), "{value}, {sparks} Sparks");
        }
        for (sparks, rows) in [(0, 65), (0, 128), (2, 65), (2, 128)] {
            let report = plan(view, [1, sparks], |options, layout| {
                ask(value)(options, layout);
                (options.decode_rows, layout.decode_rows) = (Some(rows), rows);
                if sparks > 0 { layout.onboard = on_sparks; }
            })?;
            assert!(report.fits && report.executable(), "{value}, {sparks} Sparks, {rows} rows: {:?}", report.hints);
            assert_eq!(report.exl3_decode, Some(Decision { decode, why_exact: None }), "{value}, {sparks} Sparks, {rows} rows");
        }
    }
    use cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode;
    let buckets = |value: &'static str| plan(view, [1, 0], move |plan, options| {
        ask(value)(plan, options);
        options.decode_graph_buckets = BucketsMode::On;
    });
    let error = why(buckets("core:int8"));
    assert!(error.contains("DECODE_GRAPH_BUCKETS=on needs live-row decode programs"), "{error}");
    assert!(buckets("exact")?.executable());
    // Where INT8 can't run, auto takes 16 bits and says why; what is asked by name is refused.
    let runs = |report: PlanReport, decode: Decode, says: &str| {
        let decision = report.exl3_decode.clone().unwrap();
        let why = decision.why_exact.unwrap_or_default();
        assert!(report.executable() && decision.decode == decode && why.matches(says).count() == 1, "{} {why}", decision.decode);
    };
    runs(buckets("auto")?, Decode::EXACT, "DECODE_GRAPH_BUCKETS=on needs live-row decode programs");
    // The core and the experts take 128 rows in two launches.
    let wide = plan(view, [1, 0], |options, layout| (options.decode_rows, layout.decode_rows) = (Some(128), 128))?;
    assert_eq!(wide.exl3_decode, Some(Decision { decode: Decode::INT8, why_exact: None }));
    let dir = tempfile::tempdir()?;
    let mut manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(&installed().programs)?)?;
    let dense = &mut manifest["families"]["dense_trellis_k6"];
    dense["a8_decode_stacks"] = serde_json::json!([]);
    for policy in dense["row_policies"].as_array_mut().unwrap() {
        policy.as_object_mut().unwrap().retain(|key, _| !key.starts_with("a8_decode"));
    }
    manifest["programs"].as_array_mut().unwrap().retain(|program| !program["name"].as_str().unwrap().contains("_a8_decode"));
    std::fs::write(dir.path().join("PROGRAMS.json"), manifest.to_string())?;
    std::os::unix::fs::symlink(installed().programs.with_file_name("exl3"), dir.path().join("exl3"))?;
    let with = |value: &'static str, file: &str| plan(view, [1, 0], |plan, options| {
        ask(value)(plan, options);
        options.workspace_manifest = Some(dir.path().join(file));
    });
    let other = |value| with(value, "PROGRAMS.json");
    let error = why(other("core:int8"));
    assert!(error.contains("INT8 decode program for") && error.contains("CUTEAFD_FITQ_A8_DECODE"), "{error}");
    runs(other("auto")?, Decode { routed: Policy::Int8, ..Decode::EXACT }, "CUTEAFD_FITQ_A8_DECODE");
    // A build with the core's programs and none of the experts', and one with only some of the experts'.
    let bare = tempfile::tempdir()?;
    let names = without_int8_experts(&installed().programs.with_file_name("exl3"), &bare.path().join("exl3"), &["m1", "m16", "m64"])?;
    assert_eq!(names % 3, 0);
    std::fs::copy(&installed().programs, bare.path().join("PROGRAMS.json"))?;
    let part = tempfile::tempdir()?;
    assert!(without_int8_experts(&installed().programs.with_file_name("exl3"), &part.path().join("exl3"), &["m16"])? > 0);
    std::fs::copy(&installed().programs, part.path().join("PROGRAMS.json"))?;
    let at = |dir: &std::path::Path, value: &'static str| {
        let programs = dir.join("PROGRAMS.json");
        plan(view, [1, 0], move |plan, options| {
            ask(value)(plan, options);
            options.workspace_manifest = Some(programs.clone());
        })
    };
    runs(at(bare.path(), "auto")?, core, "no INT8 decode program for the experts");
    let error = why(at(bare.path(), "rtx:int8"));
    assert!(error.contains("m1-a8-decode") && error.contains("CUTEAFD_FITQ_A8_DECODE"), "{error}");
    for value in ["auto", "int8"] {
        let error = why(at(part.path(), value));
        assert!(error.contains("only some of the INT8 decode programs") && error.contains("m16-a8-decode"), "{value}: {error}");
    }
    assert!(at(part.path(), "core:int8")?.executable());
    // One matrix without INT8 programs in a build that has the others.
    let mut part: serde_json::Value = serde_json::from_slice(&std::fs::read(&installed().programs)?)?;
    for policy in part["families"]["dense_trellis_k6"]["row_policies"].as_array_mut().unwrap() {
        if policy["shape"] == "hy4f_gate_swa" { policy.as_object_mut().unwrap().retain(|key, _| !key.starts_with("a8_decode")); }
    }
    std::fs::write(dir.path().join("PART.json"), part.to_string())?;
    for value in ["auto", "core:int8"] {
        let error = why(with(value, "PART.json"));
        assert!(error.contains("linear_gate.weight: no INT8 decode program for") && error.contains("only some of the INT8 decode programs"), "{value}: {error}");
    }
    assert!(with("exact", "PART.json")?.executable());
    Ok(())
}

/// Builds from before #1246 have the INT8 decode programs of the cards but not of the Sparks. They start in INT8 with
/// every expert on the cards, and refuse a layout that keeps some on the Sparks.
#[test]
fn a_build_without_the_sparks_int8_decode_plans_on_the_cards() -> Result<()> {
    use cuteafd_loader_placement::{placement::OnboardSetting::{self, All, Layers}, plan::fitq_decode::{Decision, Decode}};
    let view = &installed().view;
    let dir = tempfile::tempdir()?;
    let package = package_name(Catalog::open(view)?.routed_programs()?);
    let exl3 = installed().programs.with_file_name("exl3").join(&package);
    for entry in std::fs::read_dir(&exl3)? {
        let entry = entry?;
        let name = entry.file_name().into_string().unwrap();
        let left_out: &[&str] = if name.starts_with("rtx-") { &[] } else { &["m1", "m16", "m64"] };
        assert_eq!(without_int8_experts(&entry.path(), &dir.path().join("exl3").join(&package).join(&name), left_out)?, left_out.len());
    }
    std::fs::copy(&installed().programs, dir.path().join("PROGRAMS.json"))?;
    // The Spark pass cannot onboard all layers. Local fallback must preserve explicitly requested waves.
    let with_waves = |cap| plan(view, [1, 2], |_, options| {
        options.fitq_decode = "int8".parse().unwrap();
        options.prefill_lanes = 2;
        options.rtx_bytes[0] = cap;
        options.workspace_manifest = Some(dir.path().join("PROGRAMS.json"));
    });
    let local = with_waves(SimulatedHost::raptor().gpu_bytes)?;
    assert!(local.fits && local.executable(), "{:?}", local.hints);
    assert_eq!((local.spark_expert_world(), local.prefill_waves), (0, Some(2)));
    let error = why(with_waves(1 << 30));
    assert!(error.contains("every expert layer has to go on the cards") && error.contains("-a8-decode"), "{error}");
    let plan = |sparks, value: &'static str, onboard: Option<OnboardSetting>| plan(view, [1, sparks], |_, options| {
        options.fitq_decode = value.parse().unwrap();
        options.onboard = onboard;
        options.workspace_manifest = Some(dir.path().join("PROGRAMS.json"));
    });
    let int8 = Some(Decision { decode: Decode::INT8, why_exact: None });
    for value in ["auto", "int8"] {
        for (sparks, onboard) in [(0, None), (2, Some(All)), (1, None), (2, None), (4, None)] {
            let report = plan(sparks, value, onboard)?;
            assert!(report.fits && report.executable(), "{value} {sparks}: {:?}", report.hints);
            assert_eq!((report.spark_expert_world(), &report.exl3_decode), (0, &int8), "{value} {sparks}");
            // The plan says so where it leaves out Sparks that were offered.
            let notes = &report.memory_layout.as_ref().unwrap().notes;
            let told = notes.iter().any(|note| note.contains("the layout with Sparks is refused") && note.contains("-a8-decode"));
            assert!(told || sparks == 0 || onboard.is_some(), "{value} {sparks}: {notes:?}");
        }
        for sparks in [1, 2, 4] {
            let error = why(plan(sparks, value, Some(Layers(1))));
            assert!(error.contains("expert layers are on Sparks") && error.contains(&format!("tp{sparks}-rank0/m1-a8-decode"))
                && error.contains("Rebuild the Sparks' package"), "{value} {sparks}: {error}");
        }
    }
    let report = plan(2, "core:int8,rtx:exact", Some(Layers(1)))?;
    assert!(report.executable() && report.spark_expert_world() == 2, "{:?}", report.hints);
    Ok(())
}

/// INT8 decode changes one item of a Spark's plan, that of its executions, by what the exported files say: m64 for m80 in
/// the decode lane, and no m80 or m128 in the prefill lane of 2752 rows. The sums were made outside this code.
#[test]
fn a_sparks_int8_decode_scratch_is_charged_once() -> Result<()> {
    let view = &installed().view;
    for (sparks, exact, int8) in [(1, [26_488_044, 133_145_892], [22_452_972, 121_639_388]),
        (2, [20_589_804, 90_924_324], [17_734_380, 82_563_548]), (4, [17_640_684, 70_165_796], [15_375_084, 63_377_884])] {
        let scratch = int8.iter().sum::<u64>();
        let less = exact.iter().sum::<u64>() - scratch;
        let charges = |decode: &'static str| -> Result<Vec<Vec<(String, u64)>>> {
            let report = plan(view, [1, sparks], |_, options| {
                options.fitq_decode = decode.parse().unwrap();
                options.prefill_waves = 3;
                options.onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(1));
            })?;
            assert!(report.executable() && report.spark_expert_world() == sparks, "{:?}", report.hints);
            assert_eq!((report.prefill_unit_rows, report.decode_rows), (Some(2752), 64));
            Ok(report.memory_layout.as_ref().unwrap().devices[1..].iter()
                .map(|spark| spark.items.iter().map(|item| (item.group.clone(), item.bytes)).collect()).collect())
        };
        let (int8, exact) = (charges("auto")?, charges("core:int8,rtx:exact")?);
        assert_eq!((int8.len(), exact.len()), (sparks, sparks));
        let working = cuteafd_loader_placement::placement::SparkWorkingSet {
            rtx_layers: vec![1], spark_layers: (2..42).collect(), spark_ranks: sparks, prefill_lanes: place::LANES,
        };
        let endpoint = cuteafd_core::SparkEndpoint { capacity: 2752, ingress: cuteafd_core::SparkIngress::Fp8K32,
            ring_depth: None, partial_reply_bytes: None };
        let rings = cuteafd_loader_plan::plan::layout::spark_rings_for_ranks(sparks)?;
        for (rank, (int8, exact)) in int8.iter().zip(&exact).enumerate() {
            let changed: Vec<_> = int8.iter().zip(exact).filter(|(int8, exact)| int8 != exact).collect();
            assert_eq!(changed.len(), 1, "{sparks} Sparks: {changed:?}");
            let ((name, int8), (_, exact)) = changed[0];
            assert!(name.contains("execution owners"), "{name}");
            assert_eq!(exact - int8, less, "{sparks} Sparks");
            // Worker ledger: K32 inputs and 16 routes per row, plus pinned route staging.
            // The scratch totals above already contain the BF16 output.
            let workspace = scratch + (64 + 2752) * (1584 + 16 * 8) + 1_064_960;
            let io = working.rank_endpoints_io(rank, cuteafd_core::ExpertGeometry::HY4_FLASH, &[endpoint], rings)?;
            assert_eq!(io.intake, 13_165_568);
            assert_eq!(*int8, workspace + io.host_exchange + io.row_indices + io.mapped_rings + io.endpoint_staging,
                "{sparks} Sparks, rank {rank}");
        }
    }
    Ok(())
}

/// Without SPARK_COUNT the launcher offers every configured Spark, and the plan takes the most the package runs on.
#[test]
fn the_plan_takes_a_number_of_sparks_that_runs() -> Result<()> {
    let input = PlanInput::open_view_with_families(&installed().view, crate::FAMILIES)?;
    let options = options([1, 0], |_, _| {});
    let deployment = DeploymentOptions { rtx_gpus: 1, speculator: "dfly2".into(), ..Default::default() };
    for (available, want) in [(6, 4), (5, 4), (4, 4), (3, 2), (1, 1)] {
        let report = input.plan_spark_count(&options, available, None)?;
        assert!(report.executable(), "{available}: {:?}", report.hints);
        assert_eq!((report.spark_ranks, report.spark_expert_world()), (want, want), "{available}");
        assert_eq!(report.spark_count_warning.is_some(), available != want, "{available}");
        assert_eq!(DeploymentSpec::from_report(&report, &deployment)?.spark_expert_world, want);
    }
    // A number that is asked for stays, and the launcher says which ones run.
    for sparks in [3, 6] {
        let report = input.plan_spark_count(&options, 6, Some(sparks))?;
        assert!(!report.executable() && report.hints.iter().any(|hint| hint.what.contains("1, 2 or 4 Sparks")), "{:?}", report.hints);
        let error = format!("{:#}", DeploymentSpec::from_report(&report, &deployment).err().context("it has no programs")?);
        assert!(error.contains(&format!("does not support {sparks} Spark ranks")) && error.contains("[1, 2, 4]"), "{error}");
    }
    Ok(())
}

#[test]
fn a_launch_that_cannot_run_is_refused_by_name() -> Result<()> {
    let view = &installed().view;
    let same = |_: &mut PlanOptions, _: &mut LayoutOptions| {};
    // The layout.
    for (layout, want) in [([1, 3], "on 1, 2 or 4 Sparks, not on 3"), ([3, 0], "one or two local RTX devices")] {
        let error = why(plan(view, layout, same));
        assert!(error.contains(want), "{layout:?}: {error}");
    }
    // A code experts cannot have, and five codes in one layer.
    let dir = tempfile::tempdir()?;
    let view = package_with_source(dir.path(), |name| if name.contains(".3.mlp.experts.7.") { Some("plain8") } else { codes(name) }, true);
    let error = why(plan(&view, [1, 0], same));
    assert!(error.contains("model.layers.3.mlp.experts.7.") && error.contains("an expert must be packed"), "{error}");
    let dir = tempfile::tempdir()?;
    let view = package_with_source(dir.path(), |name| {
        let (_, tail) = name.split_once(".5.mlp.experts.").or_else(|| return None)?;
        Some(["fq2", "fq2p5", "fq3", "fq4", "fq6"][tail.split('.').next()?.parse::<usize>().ok()? % 5])
    }, true);
    let error = why(plan(&view, [1, 0], same));
    assert!(error.contains("model.layers.5.mlp") && error.contains("5"), "{error}");
    Ok(())
}

#[test]
fn activation_blocks_limit_prefill_of_the_core_and_experts() -> Result<()> {
    use cuteafd_loader_placement::plan::{checkpoint::CoreView, fitq_prefill::Policy};
    for (block, allowed) in [(128.into(), true), (64.into(), false), (serde_json::Value::Null, false)] {
        let dir = tempfile::tempdir()?;
        super::super::fixture::write_with(dir.path(), codes, |m| m["meta"]["a8_block_size"] = block.clone());
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let checkpoint = Checkpoint::open_view(&view)?;
        let catalog = Arc::new(Catalog::open(&view)?);
        let open = |prefill: &str| Launch::open(&checkpoint, catalog.clone(), &LaunchRequest {
            programs: &installed().programs, gpus: 1, attention: AttentionPlacement::Heads, sparks: 0,
            rows: DenseRows { prefill: 4096, decode: 64 }, prefill: prefill.parse().unwrap(),
            decode: fitq_decode::Request::EXACT, buckets: Default::default(), prefill_reply: SparkReplyFormat::Bf16 });
        let auto = open("auto")?;
        let expected = if allowed { Policy::Int8 } else { Policy::Exact };
        assert_eq!(auto.dense.modes.prefill, expected, "{block}");
        assert_eq!(auto.bank.programs.prefill, expected, "{block}");
        let exact = open("exact")?;
        assert_eq!(exact.dense.modes.prefill, Policy::Exact);
        if !allowed {
            assert_eq!(auto.dense.cards[0].scratch, exact.dense.cards[0].scratch);
            assert_eq!(auto.dense.programs, exact.dense.programs);
        }
        for request in ["int8", "core:int8", "core:int8,rtx:exact", "rtx:int8"] {
            match open(request) {
                Ok(_) => assert!(allowed, "{block} {request}"),
                Err(error) => assert!(!allowed && error.to_string().contains("a8_block_size=128"), "{block} {request}: {error:#}"),
            }
        }
    }
    Ok(())
}

/// Missing programs are found before anything is loaded: the experts', the dense part's, and the list itself.
#[test]
fn missing_programs_are_named() -> Result<()> {
    let view = &installed().view;
    let dir = tempfile::tempdir()?;
    let with = |programs: Option<std::path::PathBuf>| why(plan(view, [1, 0], |_, options| options.workspace_manifest = programs.clone()));
    // The dense programs are there, the experts' are not.
    let alone = dir.path().join("PROGRAMS.json");
    std::fs::copy(&installed().programs, &alone)?;
    let error = with(Some(alone.clone()));
    assert!(error.contains("exl3") && error.contains("--manifest"), "{error}");
    // The other way around.
    let build = dir.path().join("build");
    std::fs::create_dir(&build)?;
    std::os::unix::fs::symlink(installed().programs.with_file_name("exl3"), build.join("exl3"))?;
    let mut manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(&installed().programs)?)?;
    let launch = Launch::open(&Checkpoint::open_view(view)?, Arc::new(Catalog::open(view)?), &LaunchRequest {
        programs: &installed().programs, gpus: 1, attention: AttentionPlacement::Heads, sparks: 0,
        rows: DenseRows { prefill: 4096, decode: 64 }, prefill: Request::Auto, decode: Default::default(), buckets: Default::default(), prefill_reply: SparkReplyFormat::Bf16 })?;
    let gone = launch.dense.programs.iter().next().context("no dense program")?;
    manifest["programs"].as_array_mut().unwrap().retain(|program| program["name"] != **gone);
    std::fs::write(build.join("PROGRAMS.json"), manifest.to_string())?;
    let error = with(Some(build.join("PROGRAMS.json")));
    assert!(error.contains("FITQ 2.0 package refused") && error.contains("--manifest"), "{error}");
    Ok(())
}

/// A package made for other activation blocks decodes in 16 bits throughout, and INT8 that is asked for is refused.
#[test]
fn activation_blocks_that_rule_out_int8_decode_are_respected() -> Result<()> {
    use cuteafd_loader_placement::plan::{checkpoint::CoreView, fitq_decode::{Decision, Decode, NoInt8}};
    for (block, allowed) in [(128.into(), true), (64.into(), false), (serde_json::Value::Null, false)] {
        let dir = tempfile::tempdir()?;
        write_with(dir.path(), codes, |manifest| manifest["meta"]["a8_block_size"] = block.clone());
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let (checkpoint, catalog) = (Checkpoint::open_view(&view)?, Arc::new(Catalog::open(&view)?));
        let open = |decode: &str| Launch::open(&checkpoint, catalog.clone(), &LaunchRequest { programs: &installed().programs,
            gpus: 1, attention: AttentionPlacement::Heads, sparks: 0, rows: DenseRows { prefill: 4096, decode: 64 },
            prefill: Request::Exact, decode: decode.parse().unwrap(), buckets: Default::default(),
            prefill_reply: SparkReplyFormat::Bf16 });
        let auto = open("auto")?;
        let why = "the checkpoint's activation blocks rule it out (A8 requires a8_block_size=128)";
        assert_eq!(auto.decode, if allowed { Decision { decode: Decode::INT8, why_exact: None } }
            else { Decision { decode: Decode::EXACT, why_exact: Some(why.into()) } }, "{block}");
        assert_eq!(auto.bank.programs.decode, auto.decode.decode.routed, "{block}");
        for value in ["int8", "core:int8", "rtx:int8"] {
            match open(value) {
                Ok(launch) => assert!(allowed && launch.decode.decode.int8(), "{block} {value}"),
                Err(error) => assert!(!allowed && error.is::<NoInt8>() && error.to_string().contains(why), "{block} {value}: {error:#}"),
            }
        }
        assert_eq!(open("exact")?.decode.decode, Decode::EXACT, "{block}");
    }
    Ok(())
}

/// Without a tower in the second checkpoint `VISION=auto` serves text, and asking for images is refused.
#[test]
fn a_missing_vision_tower_leaves_text() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let view = package_with_source(dir.path(), codes, false);
    let report = plan(&view, [1, 0], |_, _| {})?;
    assert!(report.fits && report.executable(), "{:?}", report.hints);
    let vision = |report: &PlanReport| report.memory_layout.as_ref().unwrap().devices[0].items.iter()
        .filter(|item| item.group.contains("vision ")).map(|item| item.bytes).sum::<u64>();
    assert_eq!(vision(&report), 0);
    assert!(vision(&plan(&installed().view, [1, 0], |_, _| {})?) > 0);
    let error = why(plan(&view, [1, 0], |options, _| options.vision = MediaMode::Rtx(None)));
    assert!(error.to_lowercase().contains("vision"), "{error}");
    Ok(())
}

/// FP8 tables in the package itself cost what those of a second checkpoint do, and its BF16 ones nothing. The Sparks
/// can read them too.
#[test]
fn own_tables_plan_like_a_second_checkpoints() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let theirs = package_with_source(dir.path(), codes, false);
    let own = with_own_tables(dir.path());
    assert!(theirs.companion().is_some() && own.companion().is_none());
    let memory = |view, layout, placement| -> Result<_> {
        let report = plan(view, layout, |_, options| options.engram_placement = placement)?;
        assert!(report.fits && report.executable(), "{layout:?}: {:?}", report.hints);
        let mut memory = report.memory_layout.context("no layout")?;
        // They name where the tables come from.
        memory.notes.clear();
        Ok(serde_json::to_value(memory)?)
    };
    for layout in [[1, 0], [1, 2], [2, 0]] {
        assert_eq!(memory(&theirs, layout, EngramPlacementMode::Local)?, memory(&own, layout, EngramPlacementMode::Local)?, "{layout:?}");
    }
    memory(&own, [1, 2], EngramPlacementMode::Spark)?;
    assert!(why(plan(&theirs, [1, 2], |_, options| options.engram_placement = EngramPlacementMode::Spark)).contains("ENGRAM_PLACEMENT=spark"));
    Ok(())
}

/// The server measures its cards, the plan forecasts them. Both admit the same, and both count what only loading needs.
#[test]
fn a_measured_start_admits_the_plan() -> Result<()> {
    let view = &installed().view;
    let checkpoint = Checkpoint::open_view(view)?;
    let model = crate::plan::families::hy4_flash::Model::open(&checkpoint)?;
    let catalog = model.fitq2.clone().context("no catalog")?;
    let replies = cuteafd_core::spark_reply::SparkReplyFormats::default();
    let card = SimulatedHost::raptor().gpu_bytes;
    let arch = ArchContext::for_device("sm_120", card);
    let prefill = PrefillShape { rows: 4096, waves: 1 };
    for [gpus, sparks] in [[1, 0], [1, 2], [2, 0]] {
        let attention = if gpus == 2 { AttentionPlacement::Context } else { AttentionPlacement::Heads };
        let launch = Launch::open(&checkpoint, catalog.clone(), &LaunchRequest { programs: &installed().programs, gpus, attention,
            sparks, rows: DenseRows { prefill: 4096, decode: 64 }, prefill: Request::Auto, decode: Default::default(), buckets: Default::default(), prefill_reply: replies.prefill(false) })?;
        let facts = |launch, coordinator| admission::gather(&FactsRequest {
            bf16_target_head: cuteafd_loader_placement::placement::planner::serving::BlasHead::TensorLt,
            checkpoint: &checkpoint, experts: Experts::Fitq2(launch), cfg: &model.cfg, model_core: &model.core,
            kv_format: MlaKvLayout::Fp8, swa_format: MlaKvLayout::Fp8, dfly2: true, tp2_dflash: gpus == 2,
            manifest_path: Some(&installed().programs), coordinator, attention, spark_ranks: sparks,
            spark_bytes: vec![110 << 30; sparks], prefill, decode_rows: 64, context_tokens: 0, pool_tokens: None,
            target_pool_tokens: None, sequences: 16, host: (512 << 30, 400 << 30), host_cache_bytes: None, prefix_entries: 64,
            prefix_mark_budget: 2 << 30, prefix_slots: None, replies, decode_graphs: true, decode_graph_buckets: Default::default(),
            expert_usage: false, resident_weight_limit: None, vision: MediaMode::Auto, vision_replicas: 1, media_cache_bytes: None,
        }).map_err(anyhow::Error::from);
        let code = |gpu| cuteafd_loader_placement::placement::inventory::loaded_code_allowance("hy4_flash", "exl3", gpus == 2, gpu,
            arch, None).bytes;
        let measured = || Coordinator::Measured { samples: vec![(card, card, card - arch.context_bytes); gpus],
            loaded_code: (0..gpus as u8).map(code).collect() };
        let planned = facts(&launch, Coordinator::Planned { rtx_bytes: vec![card; gpus] })?;
        let request = place::request(planned.context, None, Onboard::Auto, prefill, Operation::Serving, None, replies);
        let planned = planned.admit(request.clone())?;
        let started = facts(&launch, measured())?.admit(request)?;
        assert_eq!((planned.onboard, planned.solved.pool_tokens), (started.onboard, started.solved.pool_tokens), "{gpus}, {sparks}");
        for gpu in 0..gpus {
            let id = format!("hy4_flash.target.{gpu}.decode");
            let bytes: Vec<u64> = started.solved.facts.allocations.iter().filter(|owner| owner.id == id).map(|owner| owner.bytes).collect();
            assert_eq!(bytes, [launch.dense.cards[gpu].load_bytes as u64], "{gpus}, {sparks}");
            // Each allocation of the experts' scratch is an owner of its own, and the driver rounds each of them.
            let prefix = format!("hy4_flash.expert_workspace.{gpu}.");
            let scratch: Vec<_> = started.solved.facts.allocations.iter()
                .filter(|owner| owner.id.starts_with(&prefix) && owner.id.contains(".scratch.")).collect();
            if !scratch.is_empty() {
                assert_eq!(scratch.iter().map(|owner| owner.bytes).collect::<Vec<_>>(), launch.bank.card_scratch()?);
            }
            assert!(!scratch.is_empty() || sparks > 0, "{gpus} cards hold every expert");
            for owner in scratch.iter().filter(|owner| owner.bytes % (2 << 20) != 0 && owner.bytes > 1 << 20) {
                assert!(started.solved.facts.allocation_granularity.iter().any(|tail| tail.id == format!("{}.tail", owner.id)), "{}", owner.id);
            }
        }
        // The staging lanes are host memory of the load, once for all cards.
        let lanes: Vec<_> = started.solved.facts.allocations.iter().filter(|owner| owner.id.ends_with(".fitq2-lanes"))
            .map(|owner| (owner.location, owner.bytes)).collect();
        assert_eq!(lanes, [(cuteafd_loader_placement::placement::planner::Location::HOST, launch.card_staging_bytes()?)], "{gpus}, {sparks}");
        // A launch for other cards, Sparks or rows is not taken.
        let mut other = launch.clone();
        other.dense.rows.decode = 128;
        assert!(facts(&other, measured()).is_err());
        let mut other = launch.clone();
        other.bank.sparks += 1;
        assert!(facts(&other, measured()).is_err());
    }
    Ok(())
}

/// A report without a layout opens the launch and solves the memory too, and is refused without the programs.
#[test]
fn a_report_without_a_layout_is_checked_as_well() -> Result<()> {
    let input = PlanInput::open_view_with_families(&installed().view, crate::FAMILIES)?;
    let report = |programs: &std::path::Path| {
        let host = SimulatedHost::raptor();
        input.plan(&PlanOptions { coordinator_budget_bytes: host.gpu_bytes, coordinator_gpu_budget_bytes: host.gpu_bytes,
            placement: ExpertPlacement::from_spark_ranks(0), draft_ownership: Some(DraftOwnership::BundledDfly2),
            inventory_host_memory: host.layout().host_memory, inventory_workspace_manifest: Some(programs.to_owned()), ..Default::default() })
    };
    let checked = report(&installed().programs)?;
    assert!(checked.memory_layout.is_none() && checked.executable(), "{:?}", checked.hints);
    assert!(checked.fitq2.as_ref().unwrap().resident_accounting.is_some());

    // A build without the experts' programs, and no build at all.
    let other = tempfile::tempdir()?;
    let alone = other.path().join("PROGRAMS.json");
    std::fs::copy(&installed().programs, &alone)?;
    for (programs, says) in [(alone, "no expert programs"), (other.path().join("missing.json"), "missing.json")] {
        let refused = report(&programs)?;
        assert!(!refused.fits && !refused.placement_supported && !refused.executable() && !refused.wip_launchable());
        assert!(refused.fitq2.as_ref().unwrap().resident_accounting.is_none());
        assert!(refused.hints.iter().any(|hint| hint.what.contains(says)), "{says}: {:?}", refused.hints);
    }
    Ok(())
}

/// #1507: what only loading takes on a Spark is counted while the weights load, and a Spark without room for it is refused
/// by name. A package in SparkNest has no plan without the daemon, which knows the receiver.
#[test]
fn a_spark_needs_room_to_load() -> Result<()> {
    use cuteafd_loader_placement::placement::planner::Phase;
    let dir = tempfile::tempdir()?;
    let view = package_with_source(dir.path(), codes, true);
    let report = plan(&view, [1, 2], |_, _| {})?;
    let ledger = report.phase_ledger.as_ref().context("no ledger")?;
    let owned = |phase| ledger.phases.iter().find(|row| row.budget == "spark1" && row.phase == phase).unwrap().owned;
    assert!(owned(Phase::Load) < owned(Phase::Ready), "the execution buffers come after the load");

    let checkpoint = Checkpoint::open_view(&view)?;
    let model = crate::plan::families::hy4_flash::Model::open(&checkpoint)?;
    let replies = cuteafd_core::spark_reply::SparkReplyFormats::default();
    let launch = Launch::open(&checkpoint, model.fitq2.clone().context("no catalog")?, &LaunchRequest { programs: &installed().programs,
        gpus: 1, attention: AttentionPlacement::Heads, sparks: 2, rows: DenseRows { prefill: 4096, decode: 64 },
        prefill: Request::Auto, decode: Default::default(), buckets: Default::default(), prefill_reply: replies.prefill(false) })?;
    let prefill = PrefillShape { rows: 4096, waves: 1 };
    let mut inputs = admission::gather(&FactsRequest {
        bf16_target_head: cuteafd_loader_placement::placement::planner::serving::BlasHead::TensorLt,
        checkpoint: &checkpoint, experts: Experts::Fitq2(&launch), cfg: &model.cfg, model_core: &model.core,
        kv_format: MlaKvLayout::Fp8, swa_format: MlaKvLayout::Fp8, dfly2: true, tp2_dflash: false,
        manifest_path: Some(&installed().programs), coordinator: Coordinator::Planned { rtx_bytes: vec![SimulatedHost::raptor().gpu_bytes] },
        attention: AttentionPlacement::Heads, spark_ranks: 2, spark_bytes: vec![110 << 30; 2], prefill, decode_rows: 64,
        context_tokens: 0, pool_tokens: None, target_pool_tokens: None, sequences: 16, host: (512 << 30, 400 << 30),
        host_cache_bytes: None, prefix_entries: 64, prefix_mark_budget: 2 << 30, prefix_slots: None, replies, decode_graphs: true,
        decode_graph_buckets: Default::default(), expert_usage: false, resident_weight_limit: None, vision: MediaMode::Auto,
        vision_replicas: 1, media_cache_bytes: None,
    })?;
    let request = place::request(inputs.context, None, Onboard::Layers(20), prefill, Operation::Serving, None, replies);
    let row = inputs.admit(request.clone())?.solved.phases.iter().find(|row| row.budget == "spark1" && row.phase == Phase::Load)
        .cloned().context("no row")?;
    let left = row.available - row.owned - row.opaque;
    let load = inputs.spark[20][1].load.clone().map_err(anyhow::Error::msg)?;
    inputs.spark[20][1].load = Ok(load + left);
    inputs.admit(request.clone())?;
    inputs.spark[20][1].load = Ok(load + left + 1);
    let error = inputs.admit(request.clone()).err().context("one byte too many was admitted")?.to_string();
    assert!(error.contains("spark1") && error.contains("checkpoint loading"), "{error}");

    // Layer 21 can't be loaded on a Spark: every split that puts it there is out, by name, and no other.
    assert_eq!(inputs.unloadable(), None);
    for spark in inputs.spark[..=20].iter_mut().flatten() { spark.load = Err("model.layers.21: no such shard".into()); }
    assert_eq!(inputs.unloadable().as_deref(), Some("Sparks can't load model.layers.21: no such shard"));
    let error = inputs.admit(request.clone()).err().context("a layer that can't be loaded was admitted")?.to_string();
    assert!(error.contains("Sparks can't load model.layers.21: no such shard"), "{error}");
    let request = place::request(inputs.context, None, Onboard::Layers(21), prefill, Operation::Serving, None, replies);
    assert_eq!(inputs.admit(request)?.onboard, 21);

    rustix::fs::setxattr(view.snapshot(), "user.sparknest.cluster", br#"{"me":"test"}"#, rustix::fs::XattrFlags::empty())?;
    // The cards also require a receiver, including when the solver is free to take every layer.
    for (sparks, held) in [(2, Some(20)), (2, None), (0, None)] {
        let error = why(plan(&view, [1, sparks], |_, options| {
            options.onboard = held.map(cuteafd_loader_placement::placement::OnboardSetting::Layers);
        }));
        assert!(error.contains("needs the daemon's card receiver"), "{error}");
    }
    Ok(())
}
