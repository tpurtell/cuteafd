//! What `cuteafd plan` counts for a FITQ 2.0 package is what the server binds.
use super::experts::{admit_sparks, check_cards};
use crate::families::hy4_flash::serve::spark_model;
use crate::shared::{placement::SparkAdmission, spark_topology};
use anyhow::{Context, Result};
use cuteafd_core::{memory_layout::{Category, DeviceLayout}, ExpertGeometry};
use cuteafd_loader_hy4::families::hy4_flash::fitq2::{dense::DenseRows, fixture::{self, Installed}, launch::{Launch, LaunchRequest}, Catalog};
use cuteafd_loader_hy4::families::hy4_flash::weight_layout::target_arenas;
use cuteafd_loader_hy4::placement::families::hy4_flash::layer_modes;
use cuteafd_loader_placement::{placement::{planner::Phase, AttentionPlacement, OnboardSetting, SparkWorkingSet}, plan::{checkpoint::{Checkpoint, CheckpointView, CoreView},
    fitq_decode, fitq_prefill::Request}};
use cuteafd_loader_plan::plan::{layout::LayoutOptions, spec::DraftOwnership, testing::SimulatedHost,
    ExpertPlacement, MediaMode, PlanInput, PlanOptions, PlanReport};
use cuteafd_transport::worker_selection::WorkerIdentity;
use std::sync::Arc;

fn plan(installed: &Installed, [gpus, sparks]: [usize; 2], decode: fitq_decode::Request,
    edit: impl FnOnce(&mut LayoutOptions)) -> Result<PlanReport> {
    let mut host = SimulatedHost::raptor();
    host.gpu_count = gpus;
    let mut layout = LayoutOptions { workspace_manifest: Some(installed.programs.clone()), tp2_dflash: gpus == 2, fitq_decode: decode, ..host.layout() };
    edit(&mut layout);
    Ok(PlanInput::open_view_with_families(&installed.view, cuteafd_loader_hy4::FAMILIES)?.plan(&PlanOptions {
        coordinator_budget_bytes: host.gpu_bytes, placement: ExpertPlacement::from_spark_ranks(sparks),
        draft_ownership: Some(DraftOwnership::BundledDfly2), decode_rows: Some(64), vision: MediaMode::Auto, layout: Some(layout),
        ..Default::default() })?)
}

/// Bytes of the items of `category` whose group contains `group`.
fn bytes(device: &DeviceLayout, category: Category, group: &str) -> u64 {
    device.items.iter().filter(|item| item.category == category && item.group.contains(group)).map(|item| item.bytes).sum()
}

/// Three codes per layer, and layers of different sizes: the cards take the first, the Sparks the last.
fn three(name: &str) -> Option<&'static str> {
    let (layer, tail) = name.strip_prefix("model.layers.")?.split_once(".mlp.experts.")?;
    let low = if layer.parse::<usize>().ok()? < 39 { "fq3" } else { "fq2" };
    Some([low, "fq4", "fq6"][tail.split('.').next()?.parse::<usize>().ok()? % 3])
}

/// What each Spark takes to load the last `layers` expert layers.
fn loading(launch: &Launch, layers: usize) -> Result<Vec<u64>> {
    (0..launch.bank.sparks).map(|rank| launch.spark_experts(rank)?[layers].1.clone().map_err(anyhow::Error::msg)).collect()
}

#[test]
fn the_server_binds_what_the_plan_counts() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let installed = fixture::install(dir.path(), three);
    let checkpoint = Checkpoint::open_view(&installed.view)?;
    let catalog = Arc::new(Catalog::open(&installed.view)?);
    // The engine opens the programs themselves, so it needs the whole export.
    let root = installed.programs.parent().unwrap();
    std::fs::remove_dir_all(root.join("exl3"))?;
    super::experts::tests::write_expert_programs(root, catalog.routed_programs()?, true, 4096);
    // A Spark opens the package alone; the server's view also names the source of its tables and tower.
    let alone = CheckpointView::select(installed.view.snapshot(), CoreView::Original)?;
    assert!(installed.view.companion().is_some() && alone.fingerprint() != installed.view.fingerprint());
    let worker = |sparks| WorkerIdentity::from_view(&alone, ExpertGeometry::HY4_FLASH, spark_topology::world(sparks)?);
    let layouts = [[1, 0], [1, 1], [1, 2], [1, 4], [2, 0], [2, 2]].map(|layout| (layout, fitq_decode::Request::AUTO));
    let int8 = [[1, 0], [1, 2], [2, 0]].map(|layout| (layout, fitq_decode::Request::CORE_INT8));
    let both = [[1, 0], [1, 2], [2, 0]].map(|layout| (layout, fitq_decode::Request::INT8));
    for ([gpus, sparks], decode) in layouts.into_iter().chain(int8).chain(both) {
        let at = format!("{gpus} RTX, {sparks} Sparks, decode {decode}");
        let report = plan(&installed, [gpus, sparks], decode, |_| {})?;
        assert!(report.fits && report.executable(), "{at}: {:?}", report.hints);
        let memory = report.memory_layout.as_ref().context("no memory layout")?;
        let (cards, spark_devices) = memory.devices.split_at(gpus);
        let unit = report.prefill_unit_rows.context("no prefill unit")? as usize;
        let onboard = report.onboard_layers.context("no onboard count")? as usize;
        let attention = if gpus == 2 { AttentionPlacement::Context } else { AttentionPlacement::Heads };
        let rows = DenseRows { prefill: unit, decode: 64 };
        // As `serve-hy4f` opens it: with the Sparks that hold experts, none if every layer is on the cards.
        let launch = Launch::open(&checkpoint, catalog.clone(), &LaunchRequest { programs: &installed.programs, gpus, attention,
            sparks: report.spark_expert_world(), rows, prefill: Request::Auto, decode, buckets: Default::default(), prefill_reply: cuteafd_core::spark_reply::requested().prefill(false) })?;

        let routed = catalog.cfg.routed_layers();
        let devices: Vec<i32> = (0..gpus as i32).collect();
        // The rest of the last 2 MiB chunk of an arena is an item of its own.
        let rounding = |device: &DeviceLayout, category| {
            let bytes = bytes(device, category, "allocation granularity");
            assert!(bytes < 2 << 20, "{at}: {bytes}");
            bytes
        };
        let planned: Vec<usize> = cards.iter().map(|card| (bytes(card, Category::Experts, "") - rounding(card, Category::Experts)
            + bytes(card, Category::Workspace, "RTX expert workspace")) as usize).collect();
        let checked = check_cards(&launch.view, &launch.catalog, &launch.bank, &routed[..onboard], &devices, &planned)
            .with_context(|| at.clone())?;
        assert_eq!(checked.iter().map(|card| card.check.required_budget_bytes).collect::<Vec<_>>(), planned, "{at}");

        let modes = layer_modes(&catalog.cfg, gpus, attention);
        let targets = target_arenas(&checkpoint, &catalog.cfg, &launch.dense.core, &modes, gpus)?;
        for (gpu, card) in cards.iter().enumerate() {
            let other = bytes(card, Category::Weights, "vision") + rounding(card, Category::Weights);
            assert_eq!(bytes(card, Category::Weights, "") - other, targets[gpu].arena.bytes() as u64, "{at}, card {gpu}");
            assert_eq!(bytes(card, Category::Workspace, "native compact-core scratch"),
                launch.dense.cards[gpu].scratch.as_ref().unwrap().packed_bytes()? as u64, "{at}, card {gpu}");
        }

        assert_eq!(report.exl3_decode.as_ref(), Some(&launch.decode), "{at}");
        // Two cards hold every layer, so the plan starts no Spark.
        assert_eq!(spark_devices.len(), if gpus == 2 { 0 } else { sparks }, "{at}");
        assert_eq!(onboard == routed.len(), spark_devices.is_empty(), "{at}");
        if spark_devices.is_empty() { continue; }
        let waves = report.prefill_waves.context("no waves")?;
        let model = || spark_model(&launch.bank.spark_exports()?, unit.max(64), 64, unit as u64, waves);
        let working = SparkWorkingSet { rtx_layers: routed[..onboard].to_vec(), spark_layers: routed[onboard..].to_vec(),
            spark_ranks: sparks, prefill_lanes: 1 };
        // All that the plan counts on a Spark.
        let budgets: Vec<usize> = spark_devices.iter().map(|spark| spark.used_bytes() as usize).collect();
        let admission = admit_sparks(&launch.view, &launch.catalog, &launch.bank, &working, model()?, &budgets,
            &loading(&launch, routed.len() - onboard)?).with_context(|| at.clone())?;
        admission.selection_for_test().validate_for(&worker(sparks)?).with_context(|| at.clone())?;
        let refused = SparkAdmission::plan_view(&launch.view, ExpertGeometry::HY4_FLASH, None, &working, sparks, model()?);
        assert!(format!("{:#}", refused.err().context("admitted with a second checkpoint")?).contains("as its workers open it"), "{at}");
        for (spark, assignment) in spark_devices.iter().zip(admission.assignments_for_test()) {
            assert_eq!(assignment.resident_bytes, bytes(spark, Category::Experts, ""), "{at}, Spark {}", assignment.rank);
            let executions = model()?.executions;
            let rank = assignment.rank as usize;
            let workspace = admission.execution_owners().context("missing Spark execution owners")?[rank];
            assert_eq!(workspace, launch.bank.spark_workspace(rank, &executions)?, "{at}, Spark {rank}");
            let io = assignment.io;
            assert!(io.intake > 0 && workspace.device_bytes >= io.intake);
            assert_eq!(bytes(spark, Category::Workspace, "Spark rank I/O and execution owners"),
                workspace.device_bytes + workspace.pinned_bytes + io.host_exchange + io.row_indices
                    + io.mapped_rings + io.endpoint_staging, "{at}, Spark {rank}");
        }
    }
    Ok(())
}

/// #1507: a package in SparkNest is pushed to 1, 2 and 4 Sparks beside one card or two. The plan counts the receiver in
/// place of the mounted reader, for the loading alone, and the server starts the push with exactly that.
#[test]
fn a_package_in_sparknest_is_pushed_to_the_sparks() -> Result<()> {
    use crate::shared::{memory::push_fitq2::{register_spark_receiver, RoutedPush}, placement::fitq2_fixture::mark_namespace};
    register_spark_receiver();
    super::push::register_push_pricer();
    let dir = tempfile::tempdir()?;
    let installed = fixture::install(dir.path(), three);
    let checkpoint = Checkpoint::open_view(&installed.view)?;
    let catalog = Arc::new(Catalog::open(&installed.view)?);
    let root = installed.programs.parent().unwrap();
    std::fs::remove_dir_all(root.join("exl3"))?;
    super::experts::tests::write_expert_programs(root, catalog.routed_programs()?, true, 4096);
    let routed = catalog.cfg.routed_layers();
    // Two cards would hold every layer.
    let layouts: Vec<_> = [1, 2, 4].into_iter().flat_map(|sparks| [([1, sparks], None), ([2, sparks], Some(30))]).collect();
    let mut mounted = Vec::new();
    for pushed in [false, true] {
        if pushed { mark_namespace(installed.view.snapshot())?; }
        for (n, &([gpus, sparks], held)) in layouts.iter().enumerate() {
            let at = format!("{gpus} RTX, {sparks} Sparks, pushed {pushed}");
            let report = plan(&installed, [gpus, sparks], fitq_decode::Request::AUTO, |layout| layout.onboard = held.map(OnboardSetting::Layers))?;
            assert!(report.fits && report.executable(), "{at}: {:?}", report.hints);
            let onboard = report.onboard_layers.context("no onboard count")? as usize;
            assert!(onboard < routed.len() && held.is_none_or(|held| held == onboard), "{at}: {onboard}");
            let (unit, waves) = (report.prefill_unit_rows.context("no unit")? as usize, report.prefill_waves.context("no waves")?);
            let launch = Launch::open(&checkpoint, catalog.clone(), &LaunchRequest { programs: &installed.programs, gpus,
                attention: if gpus == 2 { AttentionPlacement::Context } else { AttentionPlacement::Heads }, sparks,
                rows: DenseRows { prefill: unit, decode: 64 }, prefill: Request::Auto, decode: fitq_decode::Request::AUTO,
                buckets: Default::default(), prefill_reply: cuteafd_core::spark_reply::requested().prefill(false) })?;
            let loading = loading(&launch, routed.len() - onboard)?;
            let ledger = report.phase_ledger.as_ref().context("no ledger")?;
            let held_by = |phase| (0..sparks).map(|rank| ledger.phases.iter()
                .find(|row| row.budget == format!("spark{rank}") && row.phase == phase).unwrap().owned).collect::<Vec<_>>();
            for rank in 0..sparks {
                let staged = launch.bank.spark_layers(&launch.view, &catalog, rank, &routed[onboard..])?;
                let layers: Vec<_> = staged.iter().map(|(_, plan)| plan).collect();
                let takes = if pushed { RoutedPush::new(&layers, 0)?.spark_load(launch.view.snapshot())?.bytes() }
                    else { layers.iter().map(|plan| plan.transient_expert_staging_bytes).max().unwrap() };
                assert_eq!(loading[rank], takes, "{at}, Spark {rank}");
            }
            let memory = serde_json::to_value(report.memory_layout.as_ref().context("no layout")?)?;
            // The matrices that the cards decode: a pushed package brings the records of all of them at once. The KV pool, a
            // part of the memory layout, stays the same.
            let cards: Vec<_> = (0..gpus).map(|gpu| ledger.phases.iter()
                .find(|row| row.budget == format!("rtx{gpu}") && row.phase == Phase::Load).unwrap().owned).collect();
            let decoding = launch.card_decode_bytes()?;
            for (gpu, card) in launch.dense.cards.iter().enumerate() {
                let records: usize = card.staging.decoded.iter().map(|matrix| matrix.source.payload_bytes
                    + matrix.source.input_signs_bytes + matrix.source.output_signs_bytes).sum();
                assert_eq!(card.staging.decoded.len(), 62);
                assert!(if pushed { decoding[gpu] as usize >= records + card.decode_bytes } else { decoding[gpu] as usize == card.load_bytes },
                    "{at}, card {gpu}");
            }
            let cards: Vec<_> = cards.iter().zip(&decoding).map(|(all, load)| all - load).collect();
            let kept = (onboard, cards, ledger.served_context_tokens, held_by(Phase::Ready), memory);
            let base: Vec<_> = held_by(Phase::Load).iter().zip(&loading).map(|(all, load)| all - load).collect();
            if !pushed { mounted.push((base.clone(), kept.clone())); }
            assert_eq!((base, kept), mounted[n], "{at}: only the loading may differ");

            let working = SparkWorkingSet { rtx_layers: routed[..onboard].to_vec(), spark_layers: routed[onboard..].to_vec(),
                spark_ranks: sparks, prefill_lanes: 1 };
            let admit = |loading: &[u64]| admit_sparks(&launch.view, &launch.catalog, &launch.bank, &working,
                spark_model(&launch.bank.spark_exports()?, unit.max(64), 64, unit as u64, waves)?, &vec![110 << 30; sparks], loading);
            assert_eq!(admit(&loading).with_context(|| at.clone())?.pushes(), pushed, "{at}");
            let mut other = loading.clone();
            other[sparks - 1] -= 1;
            let error = format!("{:#}", admit(&other).err().context("another figure than the plan's was taken")?);
            assert!(error.contains(&format!("Spark {}", sparks - 1)) && error.contains("the plan counted"), "{at}: {error}");
        }
    }
    Ok(())
}

/// No Spark INT8 programs are needed when the cards run every expert and Sparks hold only FP8 tables.
#[test]
fn cards_only_experts_keep_spark_engram() -> Result<()> {
    use crate::families::hy4_flash::engram::resolve_runtime_engram_plan_with;
    use clap::Parser;
    use cuteafd_loader_hy4::families::hy4_flash::fitq2::routed::package_name;
    use cuteafd_loader_plan::plan::deployment::{DeploymentOptions, DeploymentSpec};

    let dir = tempfile::tempdir()?;
    let mut installed = fixture::install(dir.path(), three);
    installed.view = fixture::with_own_tables(dir.path());
    let checkpoint = Checkpoint::open_view(&installed.view)?;
    let catalog = Arc::new(Catalog::open(&installed.view)?);
    let package = package_name(catalog.routed_programs()?);
    std::fs::remove_dir_all(installed.programs.with_file_name("exl3").join(package).join("tp2-rank1/m16-a8-decode"))?;
    // Six ranks can share the tables even though the expert programs cannot shard six ways.
    for (placement, onboard, ranks) in [("auto", None, 2), ("spark", Some(OnboardSetting::All), 6)] {
        let worker = WorkerIdentity::from_view(&installed.view, ExpertGeometry::HY4_FLASH, spark_topology::world(ranks)?)?;
        let peers = (0..ranks).map(|rank| format!("127.0.0.1:{}", 19441 + rank)).collect::<Vec<_>>().join(",");
        let cli = crate::cli::Cli::try_parse_from(["cuteafd", "serve-hy4f", "--snapshot", installed.view.snapshot().to_str().unwrap(),
            "--native-lib", "unused", "--engram-peers", &peers, "--engram-placement", placement])?;
        let crate::cli::Commands::ServeHy4f(args) = cli.command else { unreachable!() };
        let report = plan(&installed, [2, ranks], fitq_decode::Request::INT8, |layout| {
            layout.onboard = onboard;
            layout.engram_placement = args.engram_placement.into_mode();
        })?;
        assert!(report.fits && report.executable(), "{:?}", report.hints);
        assert_eq!(report.spark_expert_world(), 0);
        let deployment = DeploymentOptions { rtx_gpus: 2, speculator: "dfly2".into(), ..Default::default() };
        let spec = DeploymentSpec::from_report(&report, &deployment)?;
        assert_eq!(spec.spark_roles.len(), ranks);
        assert!(spec.spark_roles.iter().all(|role| role.engram && !role.experts));
        let sparks = &report.memory_layout.as_ref().context("no layout")?.devices[2..];
        assert_eq!(sparks.len(), ranks);
        let unit = report.prefill_unit_rows.context("no unit")?;
        let launch = Launch::open(&checkpoint, catalog.clone(), &LaunchRequest {
            programs: &installed.programs, gpus: 2, attention: AttentionPlacement::Context, sparks: report.spark_expert_world(),
            rows: DenseRows { prefill: unit as usize, decode: 64 }, prefill: Request::Auto, decode: fitq_decode::Request::INT8,
            buckets: Default::default(), prefill_reply: cuteafd_core::spark_reply::requested().prefill(false),
        })?;
        let sessions = (1..=ranks as u64).collect::<Vec<_>>();
        let resolve = |leftovers: &[u64]| resolve_runtime_engram_plan_with(&args, &checkpoint, &catalog.cfg, 2,
            Some(leftovers), Some(sessions.clone()), None, |_| Ok(()));
        let mut leftovers = vec![64 << 30; ranks];
        let tables = resolve(&leftovers)?;
        assert!(tables.table_only && tables.is_spark());
        let load = tables.coordinator_plan.context("no table load")?;
        for spark in sparks {
            assert_eq!(bytes(spark, Category::Tables, ""), load.column_map.per_rank_arena_bytes() as u64);
            assert_eq!(bytes(spark, Category::Experts, ""), 0);
        }
        let working = SparkWorkingSet { rtx_layers: catalog.cfg.routed_layers(), spark_layers: vec![],
            spark_ranks: tables.engram_peers.len(), prefill_lanes: 1 };
        let model = spark_model(&launch.bank.spark_exports()?, unit as usize, 64, unit, report.prefill_waves.unwrap())?;
        let budgets = leftovers.iter().map(|&bytes| bytes as usize).collect::<Vec<_>>();
        let admit = |bank: &_, working: &SparkWorkingSet, budgets: &[usize], loading: &[u64]| {
            admit_sparks(&launch.view, &catalog, bank, working, model.clone(), budgets, loading)
        };
        let empty = SparkWorkingSet { spark_ranks: 0, ..working.clone() };
        assert!(admit(&launch.bank, &empty, &[], &[]).is_err());
        assert!(admit(&launch.bank, &working, &budgets[1..], &[]).is_err());
        assert!(admit(&launch.bank, &working, &budgets, &[1]).is_err());
        let mut wrong_capacity = launch.bank.clone();
        wrong_capacity.rows += 1;
        assert!(admit(&wrong_capacity, &working, &budgets, &[]).is_err());
        let admission = admit(&launch.bank, &working, &budgets, &[])?
            .with_expected_worker_sessions(tables.engram_sessions.unwrap())?.with_remote_engram(load)?;
        let selection = admission.selection_for_test();
        selection.validate_for(&worker)?;
        assert_eq!(selection.expected_worker_sessions(), Some(sessions.as_slice()));
        assert!(selection.remote_engram().is_some() && selection.ranges().is_empty());
        assert!(selection.fitq_programs().is_none() && selection.fitq_slot_class().is_none());
        assert_eq!(admission.assignments_for_test().len(), sparks.len());
        assert!(admission.assignments_for_test().iter().all(|rank| rank.resident_bytes == 0 && rank.slices.is_empty()));
        leftovers[ranks - 1] = 0;
        let tight = resolve(&leftovers);
        if placement == "auto" { assert!(!tight?.is_spark()); } else { assert!(tight.is_err()); }
    }
    Ok(())
}
