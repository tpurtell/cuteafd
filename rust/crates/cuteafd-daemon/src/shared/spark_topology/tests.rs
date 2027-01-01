use crate::shared::spark_topology::*;
use anyhow::{Result, ensure};
use cuteafd_daemon_shared::shared::spark_topology::tests::{
    ERNIE_ROUTED_BYTES, check_ernie_native_layout, check_ernie_serving_report,
    check_ernie_topology_negative_controls, expand_eight_rank_fixture,
    run_fail_fast_parallel, write_ernie55_exl3_snapshot, write_hy4_exl3_snapshot,
    write_inkling_release_text_snapshot, write_minimax_release_text_snapshot,
};

    #[test]
    fn eight_rank_user_launch_chain_has_no_hidden_count_caps() -> Result<()> {
        use clap::Parser;
        use cuteafd_loader::plan::testing;
        use cuteafd_loader_plan::{plan::ExpertPlacement, plan::PlanOptions, plan::deployment::DeploymentOptions, plan::deployment::DeploymentSpec, plan::layout::LayoutOptions};
        let source = cuteafd_core::paths::repo_root();
        let data: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../../scripts/build/spark-package-ranges.json"))?;
        let python = std::env::var_os("CUTEAFD_TEST_PYTHON").map(std::path::PathBuf::from)
            .unwrap_or_else(|| cuteafd_core::paths::cache_root().expect("HOME")
                .join("gate-venv/bin/python"));
        ensure!(python.is_file(), "CUTEAFD_TEST_PYTHON must name the gate Python");
        let mut spark_rank_bytes = cuteafd_loader_placement::serving_capacity::spark_memory::serving_bytes();
        // The two simulated ranks repeat the first measured serving host.
        spark_rank_bytes.extend([spark_rank_bytes[0]; 2]);
        let mut entries: Vec<String> = data["entries"].as_object().unwrap().keys().filter(|key| {
            let (family, format) = key.split_once(':').unwrap();
            let worlds = cuteafd_core::tp_units::spark_package_worlds(family, format);
            if !worlds.iter().any(|n| *n >= 7) { return false; }
            assert!(worlds.contains(&8), "{key}: add N7 contract if N8 is genuinely unavailable");
            true
        }).cloned().collect();
        // LPT ordering: start the heaviest multi-hundred-thousand-tensor checkpoints first
        // so they do not form a tail straggler across the bounded worker pool.
        entries.sort_by_key(|key| {
            let family = key.split_once(':').map_or(key.as_str(), |(f, _)| f);
            let rank = match family {
                "ling33_post10" | "ling33" => 0,
                "ergo" => 1,
                "ml4" => 2,
                "ernie55f" => 3,
                "muse" => 4,
                "v41" | "kimik3" => 5,
                "dsv4p" | "dsv4f" => 6,
                "glm" | "glmf" => 7,
                _ => 8,
            };
            (rank, key.clone())
        });
        let workers = std::env::var("RUST_TEST_THREADS")
            .ok()
            .and_then(|raw| raw.trim().parse::<usize>().ok())
            .filter(|&n| n > 0)
            .map(|n| n.min(8))
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get().clamp(1, 8)))
            .min(entries.len().max(1));
        let tested = std::sync::Mutex::new(Vec::new());
        run_fail_fast_parallel(&entries, workers, |key, stop| {
            let (family, format) = key.split_once(':').unwrap();
            eprintln!("N8 launch-chain: {key}");
            let root = tempfile::tempdir()?;
            let snapshot = root.path().join("snapshot");
            std::fs::create_dir(&snapshot)?;
            match (family, format) {
                ("v41", _) => testing::write_v41_snapshot(&snapshot),
                ("dsv4f", _) => testing::write_v4_snapshot(&snapshot),
                ("dsv4p", "mxfp4") => testing::write_v4_pro_mxfp4_snapshot(&snapshot),
                ("dsv4p", "exl3") => testing::write_v4_pro_exl3_snapshot(&snapshot),
                ("kimik3", _) => testing::write_kimi_snapshot(&snapshot, true),
                ("minimax", "nvfp4") => write_minimax_release_text_snapshot(&snapshot, &source)?,
                ("inkling2", _) => write_inkling_release_text_snapshot(&snapshot, format, &source)?,
                ("muse", _) => testing::write_muse_spark_snapshot(&snapshot, &(0..62).collect::<Vec<_>>()),
                ("mimo", _) => testing::write_snapshot(&snapshot, &testing::mimo_flash_config(), &testing::mimo_flash_tensors(), None),
                ("mimof", _) => testing::write_snapshot(&snapshot, &testing::mimo_flash_mopd_config(), &testing::mimo_flash_mopd_tensors(), Some(4)),
                ("mimop", _) => testing::write_snapshot(&snapshot, &testing::mimo_pro_config(), &testing::mimo_pro_tensors(), Some(8)),
                ("glm", _) => {
                    let mut config = testing::glm5_config();
                    if format == "exl3" { config["quantization_config"] = testing::exl3_compact(4); }
                    testing::write_snapshot(&snapshot, &config,
                        &testing::glm5_tensors(|name, n, k| if format == "exl3" {
                            testing::exl3(name, n, k, 4)
                        } else { testing::fp8(name, n, k, None) }), None);
                }
                ("glmf", _) => {
                    let mut config = testing::glm5_flash_config(3);
                    let mut tensors = testing::glm5_flash_tensors(&config);
                    if format == "exl3" {
                        tensors.retain(|(name, ..)| !name.contains(".mlp.experts."));
                        for layer in 1..3 { for expert in 0..288 {
                            for (proj, n, k) in [("gate_proj", 2048, 4096), ("up_proj", 2048, 4096), ("down_proj", 4096, 2048)] {
                                tensors.extend(testing::exl3(&format!("model.language_model.layers.{layer}.mlp.experts.{expert}.{proj}"), n, k, 3 + expert % 2));
                            }
                        } }
                        config["quantization_config"] = testing::exl3_compact(3);
                    }
                    testing::write_snapshot(&snapshot, &config, &tensors, None);
                }
                // The full release header inventory (every expert layer), EXL3 K4 + Core-K6.
                ("ml4", _) => testing::write_mistral_large4_snapshot(&snapshot, None, true),
                ("hy4", _) => write_hy4_exl3_snapshot(&snapshot)?,
                ("ernie55f", "exl3") => write_ernie55_exl3_snapshot(&snapshot, &source)?,
                ("ergo", "exl3") => testing::write_ergo_mc_snapshot(&snapshot),
                ("nemochonk_nano", "mxfp4") => cuteafd_loader_nemochonk::plan::families::nemochonk::tests::write_consolidated_snapshot(
                    &snapshot, &cuteafd_loader_nemochonk::plan::families::nemochonk::tests::nano_params_json()),
                ("nemochonk_flash", "mxfp4") => cuteafd_loader_nemochonk::plan::families::nemochonk::tests::write_consolidated_snapshot(
                    &snapshot, &cuteafd_loader_nemochonk::plan::families::nemochonk::tests::flash_params_json()),
                ("ling33" | "ling33_post10", "fp8") => testing::write_ling33_official_snapshot(&snapshot),
                _ => anyhow::bail!("missing full launch fixture for covered {key}"),
            }
            if matches!(family, "ling33" | "ling33_post10") {
                let recipe = cuteafd_loader_placement::plan::experts_core::spark_serving_recipe(key, 1280, 8)?;
                assert_eq!(recipe.widths, [256, 256, 128, 128, 128, 128, 128, 128], "{key}");
            }
            if !matches!(family, "ling33" | "ling33_post10" | "v41" | "kimik3" | "muse" | "ml4" | "minimax" | "inkling2" | "hy4" | "ernie55f" | "ergo" | "nemochonk_nano" | "nemochonk_flash") {
                expand_eight_rank_fixture(&snapshot)?;
            }
            // Open the checkpoint once and share its cached headers and expert catalog across
            // family manifest generation, planning, and topology/intake checks.
            let plan_input = testing::BudgetedPlanInput::open(&snapshot)?;
            let catalog = plan_input.expert_catalog()?;
            let gpus = if family == "kimik3" { 2 } else { 1 };
            let manifest = if family == "v41" { Some(testing::write_v41_workspaces(&snapshot)) }
                else if family == "kimik3" { Some(testing::write_kimi_installed_inventory(root.path(), false)) }
                else if family == "ml4" {
                    // Its K6 core plans against the native programs of its own geometry.
                    let checkpoint = plan_input.checkpoint();
                    let cfg = cuteafd_loader_glm5::families::glm5::GlmDsaConfig::from_hf(&checkpoint.config)?;
                    let core = cuteafd_loader_glm5::families::glm5::core::CoreInventory::from_checkpoint(&cfg, checkpoint)?;
                    let path = root.path().join("PROGRAMS.json");
                    std::fs::write(&path, testing::glm_k6_programs(&cfg, &core)?.to_string())?;
                    Some(path)
                }
                else if family == "ernie55f" {
                    // The header-only fixture needs the same real coordinator
                    // program inventory as the allocating planner. The CPU
                    // gate supplies the attested union; never use live /opt.
                    Some(std::path::PathBuf::from(std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS")
                        .ok_or_else(|| anyhow::anyhow!("ERNIE N8 test requires gate placement PROGRAMS.json"))?))
                }
                else if family == "ergo" { Some(testing::write_ergo_installed_inventory(root.path())) }
                else if matches!(family, "ling33" | "ling33_post10") {
                    Some(testing::write_ling33_official_programs(root.path()))
                }
                else { None };
            let options = PlanOptions {
                // This topology fixture publishes owned-MLA programs, not Context kernels.
                attention_placement: (family == "kimik3").then_some(cuteafd_loader_placement::placement::AttentionPlacement::Layers),
                placement: ExpertPlacement::from_spark_ranks(8),
                draft_ownership: Some(cuteafd_loader_plan::plan::spec::DraftOwnership::None),
                vision: cuteafd_loader_plan::plan::MediaMode::Off, audio: cuteafd_loader_plan::plan::MediaMode::Off,
                mapped_scale_host_budget_bytes: Some(64 << 30),
                layout: Some(LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
                    rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; gpus], host_cache_bytes: Some(0), pool_tokens: Some(262_144),
                    spark_rank_bytes: spark_rank_bytes.clone(),
                    // Nano fits entirely on RTX. Keep its experts remote to exercise its admitted workers.
                    onboard: (family == "nemochonk_nano").then_some(
                        cuteafd_loader_placement::placement::OnboardSetting::Layers(0)),
                    context_tokens: 262_144, prefill_rows: 4096, prefill_lanes: 1,
                    workspace_manifest: manifest, glm5_drafter_disabled: true, glmf_drafter_disabled: true,
                    decode_graphs: family != "ernie55f",
                    ..Default::default() }), ..Default::default()
            };
            let report = plan_input.plan(&options)?;
            if key == "inkling2:nvfp4" {
                // The mixed checkpoint's MXFP8 and NVFP4 rows use incompatible TP8 ownership.
                assert!(!report.placement_supported && !report.executable(), "{key}: TP8 must be refused");
                assert!(report.hints.iter().any(|hint| hint.what ==
                    "mixed Spark packages inkling2:mxfp8 + inkling2:nvfp4a4 require incompatible row ownership at TP8"),
                    "{key}: wrong refusal: {:?}", report.hints);
                tested.lock().unwrap().push(key.clone());
                return Ok(());
            }
            if key == "minimax:nvfp4" {
                // When MiniMax becomes servable, replace this refusal witness with the
                // complete N8 launch/count-cap chain below rather than silently accepting it.
                assert_eq!(report.runtime, Some(cuteafd_loader_plan::plan::RuntimeStatus::Planned), "{key}: qualify the real launch chain");
                assert!(!report.wip_launchable(), "{key}: qualify the real launch chain");
                assert!(report.hints.iter().any(|hint| hint.what
                    == "planned family has no executable serving admission in this build"),
                    "{key}: wrong refusal: {:?}", report.hints);
            }
            // Nano exports eight widths but its routed byte count caps serving at four.
            // Check the exact refusal, then exercise the whole launch chain at that ceiling.
            let (report, ranks) = if key == "nemochonk_nano:mxfp4" {
                use cuteafd_loader_plan::plan::spark_range::{BindingCap, RangeRefusal};
                assert!(!report.placement_supported && !report.executable(), "{key}");
                assert!(matches!(&report.spark_range_refusal,
                    Some(RangeRefusal::Unsupported { requested: 8, maximum: 4, binding, .. })
                        if binding.as_slice() == [BindingCap::Size]), "{key}: {:?}", report.hints);
                let mut four = options.clone();
                four.placement = ExpertPlacement::from_spark_ranks(4);
                four.layout.as_mut().unwrap().spark_rank_bytes.truncate(4);
                (plan_input.plan(&four)?, 4)
            } else { (report, 8) };
            if matches!(family, "nemochonk_nano" | "nemochonk_flash") {
                assert!(report.executable(), "{key}: {:?}", report.hints);
                assert_eq!(report.spark_expert_world(), ranks, "{key}");
            }
            if matches!(family, "ling33" | "ling33_post10") {
                assert!(report.fits && report.placement_supported, "{key}: {:?}", report.hints);
            }
            if key == "ernie55f:exl3" {
                // ERNIE serving explicitly enables all packaged serving worlds.
                // The published K4 inventory still derives its exact fit from headers.
                let published = &data["entries"][key]["checkpoints"][0];
                assert_eq!(published["revision"], "09ff8d43b2f40f687082bb4b6e5eb316bc7ee423");
                assert_eq!(published["routed_expert_bytes"], ERNIE_ROUTED_BYTES);
                check_ernie_native_layout(&report, &spark_rank_bytes)?;
                check_ernie_serving_report(&report, &spark_rank_bytes)?;
                let mut seven = options.clone();
                seven.placement = ExpertPlacement::from_spark_ranks(7);
                seven.layout.as_mut().unwrap().spark_rank_bytes.truncate(7);
                let report7 = plan_input.plan(&seven)?;
                check_ernie_serving_report(&report7, &spark_rank_bytes[..7])?;
                check_ernie_topology_negative_controls(&report, &report7, &spark_rank_bytes);
                // Keep the shipping two-Spark layout as a control.
                let mut two = options.clone();
                two.placement = ExpertPlacement::from_spark_ranks(2);
                two.layout.as_mut().unwrap().spark_rank_bytes.truncate(2);
                let report2 = plan_input.plan(&two)?;
                check_ernie_native_layout(&report2, &spark_rank_bytes[..2])?;
                assert!(report2.fits && report2.placement_supported, "{:?}", report2.hints);
                for (projected, count) in [(&report, 8), (&report7, 7)] {
                    let deployment = DeploymentOptions { rtx_gpus: 1,
                        peers: (0..count).map(|rank| format!("192.0.2.{}:9100", rank + 1)).collect(),
                        speculator: "off".into(), ..Default::default() };
                    assert!(DeploymentSpec::from_report(projected, &deployment)?.executable);
                }
                tested.lock().unwrap().push(key.clone());
                return Ok(());
            }
            // Coverage follows each family's own runtime status: a Planned family must
            // be refused at deployment until it serves; flipping it to Serving puts it
            // through the whole chain below (and requires its launch dispatch).
            if report.runtime == Some(cuteafd_loader_plan::plan::RuntimeStatus::Planned) {
                let refused = DeploymentOptions { rtx_gpus: gpus,
                    peers: (0..8).map(|rank| format!("192.0.2.{}:9100", rank + 1)).collect(),
                    speculator: "off".into(), ..Default::default() };
                let deployment = DeploymentSpec::from_report(&report, &refused)?;
                assert!(!report.executable() && !deployment.executable, "{key}: a planned family must be refused at deployment");
                eprintln!("N8 launch-chain: {key} planned; refused at deployment");
                tested.lock().unwrap().push(key.clone());
                return Ok(());
            }
            assert!(report.fits && report.placement_supported, "{key}: {:?}", report.hints);
            let deployment_options = DeploymentOptions { rtx_gpus: gpus,
                peers: (0..ranks).map(|rank| format!("192.0.2.{}:9100", rank + 1)).collect(),
                speculator: "off".into(), ..Default::default() };
            let deployment = DeploymentSpec::from_report(&report, &deployment_options)?;
            assert!(deployment.executable, "{key}: {:?}", report.hints);
            let spark_devices = deployment.memory_layout.devices.iter()
                .filter(|device| device.kind == cuteafd_core::memory_layout::DeviceKind::Spark).collect::<Vec<_>>();
            assert_eq!(spark_devices.len(), ranks, "{key}");
            for device in spark_devices {
                assert_eq!(device.worker_budget_bytes, spark_rank_bytes[device.index as usize], "{key} rank {}", device.index);
                assert!(device.worker_budget_bytes <= device.capacity_bytes && device.worker_budget_bytes <= 121 << 30,
                    "{key}: worker ceiling exceeds device capacity");
            }
            let deployment_path = root.path().join("deployment.json");
            std::fs::write(&deployment_path, serde_json::to_vec(&deployment)?)?;
            let temporary = root.path().join("launch");
            std::fs::create_dir(&temporary)?;
            let private = tempfile::tempdir()?;
            if stop.load(std::sync::atomic::Ordering::Acquire) { return Ok(()); }
            let output = testing::process::launcher_process(&python, private.path())?.args(["-I", "-c", r#"
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]) / 'scripts/tests'))
from test_run_family_dispatch import capture_real_rank_launch
print(json.dumps(capture_real_rank_launch(*map(Path, sys.argv[2:5]), int(sys.argv[5]))))
"#]).arg(&source).arg(&snapshot).arg(&deployment_path).arg(&temporary).arg(ranks.to_string()).output()?;
            assert!(output.status.success(), "{key}: {}", String::from_utf8_lossy(&output.stderr));
            let captured: serde_json::Value = serde_json::from_slice(&output.stdout)?;
            let argv = captured["argv"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect::<Vec<_>>();
            let cli = crate::cli::Cli::try_parse_from(&argv)?;
            use crate::cli::Commands;
            let peers = match cli.command {
                Commands::ServeNative(a) => a.peers.len(),
                Commands::ServeDsv4(a) => a.engine.peers.split(',').count(),
                Commands::ServeGlm(a) => a.engine.peers.as_deref().unwrap().split(',').count(),
                Commands::ServeGlmf(a) => a.engine.peers.as_deref().unwrap().split(',').count(),
                Commands::ServeMimo(a) => a.engine.peers.as_deref().unwrap().split(',').count(),
                Commands::ServeKimi(a) => a.peers.len(),
                Commands::ServeHy4(a) => {
                    assert_eq!(family, "hy4", "{key}: wrong Hy4 dispatch");
                    assert_eq!(a.prefill_waves, Some(deployment.prefill_waves as _),
                        "{key}: launch must preserve the admitted prefill wave count");
                    a.peers.len()
                }
                Commands::ServeInkling2(a) => {
                    assert_eq!(family, "inkling2", "{key}: wrong Inkling dispatch");
                    assert_eq!(a.prefill_waves, Some(deployment.prefill_waves as _),
                        "{key}: launch must preserve the admitted prefill wave count");
                    a.peers.len()
                }
                Commands::ServeMuse(a) => {
                    assert_eq!(family, "muse", "{key}: wrong Muse dispatch");
                    assert_eq!(a.prefill_waves, Some(deployment.prefill_waves as _),
                        "{key}: launch must preserve the admitted prefill wave count");
                    assert_eq!(a.prefill_waves, Some(1), "{key}: fixture requests one prefill lane");
                    a.peers.len()
                }
                Commands::ServeErgo(a) => {
                    assert_eq!(family, "ergo", "{key}: wrong Ergo dispatch");
                    assert_eq!(a.prefill_waves, Some(deployment.prefill_waves as _),
                        "{key}: launch must preserve the admitted prefill wave count");
                    a.peers.len()
                }
                Commands::ServeNemoChonk(a) => {
                    assert!(matches!(family, "nemochonk_nano" | "nemochonk_flash"), "{key}: wrong NemoChonk dispatch");
                    assert_eq!(a.engine.prefill_waves, Some(deployment.prefill_waves as _),
                        "{key}: launch must preserve the admitted prefill wave count");
                    a.peers.len()
                }
                Commands::ServeLing33(a) => {
                    assert!(matches!(family, "ling33" | "ling33_post10"), "{key}: wrong Ling-3.3 dispatch");
                    assert_eq!(a.engine.prefill_waves, Some(deployment.prefill_waves as _),
                        "{key}: launch must preserve the admitted prefill wave count");
                    a.engine.peers.len()
                }
                other => anyhow::bail!("{key}: wrong dispatch {other:?}"),
            };
            assert_eq!(peers, ranks, "{key}: lost peers in launch/parse");
            // Consolidated checkpoints can interleave routed and dense sublayers.
            let hosted_layers = report.spark_expert_layers().into_iter().map(|layer| layer as usize).collect::<Vec<_>>();
            require_world(world(peers)?, catalog, &hosted_layers)?;
            if family == "v41" {
                // TP8 retains logical/stored S288: payloads plus coded K32 scales.
                let (hidden, width, experts) = (5120u64, 288u64, 384u64);
                let payloads = hidden * width * 3 / 2;
                let scales = 2 * width * (1 + 2 * (hidden / 128))
                    + hidden * (1 + 2 * (width / 32).div_ceil(4));
                assert_eq!(captured["layer_bytes"], experts * (payloads + scales));
            }
            let hidden = catalog.routed_experts().geometry()?.hidden as u64;
            let rows = deployment.prefill_unit_rows;
            let waves = deployment.prefill_waves;
            let intake = cuteafd_loader_placement::serving_capacity::prefill_return_bytes(waves, rows, peers as u64, hidden);
            assert_eq!(intake, ranks as u64 * cuteafd_core::serving_capacity::spark_intake_allocation_bytes(waves * rows * hidden * 2)?, "{key}");
            if family == "v41" {
                use cuteafd_loader_deepseek::placement::families::deepseek_v41::owners;
                let charged = owners::transports(64, 2, rows, peers, waves as usize, cuteafd_core::SparkReplyFormat::Bf16)?;
                assert_eq!(charged.iter().sum::<u64>(), 2 * (8 * cuteafd_core::serving_capacity::spark_intake_allocation_bytes(64 * 5120 * 2)?
                    + 64 * 5120 * 2) + rows * waves * 5120 * 2
                    + 8 * cuteafd_core::serving_capacity::spark_intake_allocation_bytes(rows * waves * 5120 * 2)?);
            }
            if family == "v41" {
                // Intake is an explicitly estimated PINNED allocation in the
                // joint contract, not an exact item in the old host ledger.
                let ledger = report.phase_ledger.as_ref().expect("joint V4.1 physical ledger");
                let host = ledger.budgets.iter().find(|budget|
                    budget.locations.contains(&cuteafd_loader_placement::placement::planner::Location::HOST))
                    .expect("shared host budget");
                let intake = rows * waves * hidden * 4 * peers as u64 * 3;
                let router = (rows + 64) * (hidden * 2 + 8 * 8);
                let staging = (rows + 64) * hidden * 8 + (2 << 20);
                let ready = ledger.phases.iter().find(|phase| phase.budget == host.id
                    && phase.phase == cuteafd_loader_placement::placement::planner::Phase::Ready)
                    .expect("ready host phase");
                assert_eq!(ready.opaque, intake + router + staging,
                    "{key}: shared PINNED intake estimate omits a rank or wave");
                assert!(ledger.phases.iter().all(|phase| phase.owned + phase.opaque <= phase.available));
            } else if matches!(family, "glm" | "ml4" | "glmf") {
                // GLM's unified physical ledger admits GPU return reserves;
                // the deleted ordinary-host ledger is not an allocation owner.
                // Candidate-invariant coordinator-device intake planes are
                // named Transport owners; only probe-selected pinned/host
                // storage stays an allowance envelope.
                let placement = report.solver_placement.as_ref().expect("shared GLM placement");
                let planes: Vec<_> = placement.items[0].iter().filter(|item|
                    item.group == "Spark intake"
                        && item.category == cuteafd_core::memory_layout::Category::Transport).collect();
                assert_eq!(planes.len(), 1, "{key}: one admitted prefill endpoint");
                assert!(planes[0].bytes >= intake, "{key}: device intake omits ranks");
                let ledger = report.phase_ledger.as_ref().expect("joint physical ledger");
                assert!(ledger.phases.iter().all(|phase| phase.owned + phase.opaque <= phase.available));
            } else if matches!(family, "dsv4f" | "dsv4p") {
                // V4's contract owns its host tier: the eight ranks' pinned link
                // storage is a host-budget owner in the one solved ledger.
                let ledger = report.phase_ledger.as_ref().expect("V4 joint physical ledger");
                assert!(report.host_ledger.is_none(), "{key}: no generic host ledger beside the contract");
                assert!(ledger.budgets.iter().any(|budget| budget.id == "coordinator host RAM"), "{key}");
                assert!(ledger.phases.iter().any(|row| row.budget == "coordinator host RAM" && row.owned > 0), "{key}");
                assert!(ledger.phases.iter().all(|phase| phase.owned + phase.opaque <= phase.available));
            } else if family == "inkling2" {
                // The joint ledger owns coordinator device planes, not a generic host intake.
                assert!(report.host_ledger.is_none(), "{key}: unexpected generic host ledger");
                let planes = deployment.memory_layout.devices.iter()
                    .filter(|device| device.kind == cuteafd_core::memory_layout::DeviceKind::Rtx)
                    .flat_map(|device| &device.items)
                    .filter(|item| item.group == "Spark intake"
                        && item.category == cuteafd_core::memory_layout::Category::Transport)
                    .map(|item| item.bytes).sum::<u64>();
                assert_eq!(planes, intake, "{key}: one admitted intake plane per rank");
                let ledger = report.phase_ledger.as_ref().expect("Inkling joint physical ledger");
                assert!(ledger.phases.iter().all(|phase| phase.owned + phase.opaque <= phase.available));
            } else if matches!(family, "hy4" | "ergo" | "ling33" | "ling33_post10"
                | "nemochonk_nano" | "nemochonk_flash") {
                // The shared endpoint owns one retained device intake plane per rank.
                // The host ledger projects host/pinned owners only.
                let intake = if family == "ergo" {
                    // Ergo returns one record per routed expert; a package without a reply reference sends i8.
                    let record = cuteafd_loader_ergo::families::ergo::replies::PartialFormat::I8.row_bytes(hidden as usize) as u64;
                    let topk = catalog.routed_experts().geometry()?.topk as u64;
                    8 * cuteafd_core::serving_capacity::spark_intake_allocation_bytes(waves * rows * topk * record)?
                } else { intake };
                let planes = deployment.memory_layout.devices.iter()
                    .filter(|device| device.kind == cuteafd_core::memory_layout::DeviceKind::Rtx)
                    .flat_map(|device| &device.items)
                    .filter(|item| item.group == "Spark intake"
                        && item.category == cuteafd_core::memory_layout::Category::Transport)
                    .map(|item| item.bytes).sum::<u64>();
                assert_eq!(planes, intake, "{key}: one admitted intake plane per rank");
                let ledger = report.phase_ledger.as_ref().expect("joint physical ledger");
                assert!(ledger.phases.iter().all(|phase| phase.owned + phase.opaque <= phase.available));
            } else if family != "kimik3" {
                let host = report.host_ledger.as_ref().expect("full host intake ledger");
                let (group, expected) = if matches!(family, "mimo" | "mimof" | "mimop") {
                    ("mimo/spark-intake-upper-bound", (rows * waves + 64) * hidden * 2 * 8)
                } else if family == "muse" {
                    use cuteafd_loader_muse_spark::{families::muse_spark::MuseSparkConfig, families::muse_spark::replies::Cutoff};
                    let checkpoint = plan_input.checkpoint();
                    let cfg = MuseSparkConfig::from_hf(&checkpoint.config)?;
                    let layout = options.layout.as_ref().unwrap();
                    let prefill = cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillPlan {
                        unit_rows: rows, waves, span_rows: rows * waves,
                    };
                    let cutoff = Cutoff::with_formats(layout.muse_partial_bf16_max_rows,
                        cuteafd_loader_muse_spark::families::muse_spark::replies::DEFAULT_BF16_MAX_ROWS,
                        layout.spark_reply_formats)?;
                    let transport = cuteafd_loader_muse_spark::placement::families::muse_spark::host_transport(
                        &cfg, prefill, cutoff, layout.resolved_state_slots("muse_spark") as usize, peers)?;
                    ("spark-intake", transport.intake)
                } else {
                    let endpoints = cuteafd_loader_plan::plan::layout::spark_endpoints(
                        report.family.as_deref().unwrap(), report.prefill_transports.unwrap()) as u64;
                    ("spark-intake", rows * waves * hidden * 2 * 8 * endpoints)
                };
                let charge = host.items.iter().filter(|item| item.group == group).collect::<Vec<_>>();
                assert_eq!(charge.len(), 1, "{key}: missing/duplicate {group}");
                assert_eq!(charge[0].bytes, expected, "{key}: host intake omits a rank");
            }
            if family == "kimik3" {
                let demand = crate::families::kimi_k3::spark::admitted_demand(waves as usize, rows as usize, 0, peers, cuteafd_core::SparkReplyFormat::Bf16)?;
                assert_eq!(demand.bytes, intake);
                let charged = report.memory_layout.as_ref().unwrap().devices.iter().flat_map(|d| &d.items)
                    .filter(|item| item.group == demand.group).collect::<Vec<_>>();
                assert_eq!(charged.len(), 1);
                assert_eq!(charged[0].bytes, demand.bytes);
            }
            tested.lock().unwrap().push(key.clone());
            Ok(())
        })?;
        let mut tested = tested.into_inner().unwrap();
        tested.sort();
        assert!(!tested.is_empty());
        eprintln!("N8 real config -> launch -> clap -> topology -> intake: {}", tested.join(", "));
        Ok(())
    }
