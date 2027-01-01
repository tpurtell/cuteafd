use super::*;
use cuteafd_loader_placement::{plan::checkpoint::Checkpoint, plan::format};
use cuteafd_loader_plan::{plan, plan::*};
use crate::{plan::testing, plan::testing::t, plan::testing::kimi_k3_tensors as tensors};
use anyhow::Context;
use serde_json::Value;
use crate::families::kimi_k3::validate_expert_inventory;

fn config() -> Value { crate::families::kimi_k3::config::tests::release_config() }

/// One shard per layer, as the release (a single 990k-entry header would
/// exceed the 64 MiB safetensors header bound).
fn snapshot(all: bool) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    testing::write_kimi_snapshot(dir.path(), all);
    dir
}

fn with_layout(ranks: usize, budget: Option<u64>) -> PlanOptions {
    PlanOptions { attention_placement: Some(cuteafd_loader_placement::placement::AttentionPlacement::Layers), placement: ExpertPlacement::from_spark_ranks(ranks), spark_budget_bytes: budget,
        layout: Some(layout::LayoutOptions { host_memory: Some(crate::plan::testing::SimulatedHost::raptor().host_ram), rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; 2],
            // The text card retains device snapshots; host spilling is disabled.
            host_cache_bytes: Some(0), spark_allocation_budget_bytes: budget, ..Default::default() }), ..Default::default() }
}

fn installed_inventory(root: &std::path::Path, spark: bool) -> std::path::PathBuf {
    testing::write_kimi_installed_inventory(root, spark)
}

#[test]
fn shared_catalog_rejects_the_same_missing_indexed_headers_as_standalone() {
    let dir = snapshot(false);
    let path = dir.path().join("model-00000.safetensors");
    testing::write_safetensors(&path, &[t("unindexed.weight", "BF16", &[2])]);
    let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    let cached = format!("{:#}", input.expert_catalog().unwrap_err());
    let standalone = format!("{:#}", cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(dir.path(), crate::FAMILIES).unwrap_err());
    assert!(cached.contains("missing from shard"), "{cached}");
    assert_eq!(cached, standalone);
}

#[test]
fn planner_publishes_kimi_runtime_default_and_explicit_units() {
    let dir = snapshot(false);
    let input = testing::BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    for (unit, waves, expected) in [(0, 0, (2752, 3, 8256)), (1024, 2, (1024, 2, 2048)),
        (4096, 1, (4096, 1, 4096)), (0, 4, (2048, 4, 8192)), (4096, 2, (4096, 2, 8192))] {
        let mut options = with_layout(6, None);
        let layout = options.layout.as_mut().unwrap();
        layout.prefill_rows = unit;
        layout.prefill_lanes = waves;
        layout.host_memory = Some(crate::plan::testing::SimulatedHost::raptor().host_ram);
        let report = input.plan(&options).unwrap();
        assert_eq!((report.prefill_unit_rows.unwrap(), report.prefill_waves.unwrap(), report.prefill_span_rows.unwrap()), expected);
        assert_eq!(report.prefill_transports, Some(1));
    }
}

#[test]
fn planner_resolves_every_spark_count_before_recipe_refusal() {
    let dir = snapshot(false);
    let input = testing::BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    for ranks in 0..=8 {
        let report = input.plan(&with_layout(ranks, None)).unwrap();
        let daemon = cuteafd_loader_placement::serving_capacity::prefill_waves::prefill_shape(ranks,
            cuteafd_loader_plan::plan::Family::prefill_limits(&super::KIMI_K3), Default::default()).unwrap();
        assert_eq!((report.prefill_unit_rows, report.prefill_waves, report.prefill_span_rows),
            (Some(daemon.unit_rows), Some(daemon.waves), Some(daemon.span_rows)), "ranks={ranks}: {:?}", report.hints);
        assert!(!report.fits && !report.placement_supported && !report.wip_launchable());
        assert!(report.hints.iter().any(|hint| hint.what.contains("Kimi header inventory refused: missing projection")),
            "ranks={ranks}: {:?}", report.hints);
        assert!(report.memory_layout.unwrap().devices.is_empty());
    }
}

// All cases below describe the same complete immutable BF16 checkpoint.
// Reuse one real validated PlanInput (model, expert catalog, census, parsed
// manifests) rather than repeatedly building identical million-header inputs.
// Each case still resolves fresh options and independently checks its report.
#[test]
fn complete_kimi_bf16_planner_contracts_share_immutable_inventory() -> Result<()> {
    let fixture = snapshot(true);
    let input = testing::BudgetedPlanInput::open_with_families(fixture.path(), crate::FAMILIES)?;
    eprintln!("complete_checkpoint_preserves_recipe_refusals_at_boundary_spark_counts");
    complete_checkpoint_preserves_recipe_refusals_at_boundary_spark_counts(&input);
    eprintln!("zero_spark_reports_the_missing_local_executor_without_slicing_world_zero");
    zero_spark_reports_the_missing_local_executor_without_slicing_world_zero(&input);
    eprintln!("single_owner_header_plan_never_synthesizes_a_peer_or_half_experts");
    single_owner_header_plan_never_synthesizes_a_peer_or_half_experts(&input);
    eprintln!("header_and_installed_min_plans_share_one_arena_backing_and_tail");
    header_and_installed_min_plans_share_one_arena_backing_and_tail(&input)?;
    eprintln!("single_owner_header_plan_refuses_mandatory_weights_above_default_cap");
    single_owner_header_plan_refuses_mandatory_weights_above_default_cap(&input);
    eprintln!("max_card_jointly_selects_tp2_layers_marks_and_complete_spark_budget");
    max_card_jointly_selects_tp2_layers_marks_and_complete_spark_budget(&input);
    eprintln!("mark reservation overflow");
    mark_reservation_overflow_refuses_without_admission(&input);
    eprintln!("decode graphs default and disabled");
    check_decode_graphs_default_and_off(&input)?;
    Ok(())
}

fn mark_reservation_overflow_refuses_without_admission(input: &testing::BudgetedPlanInput) {
    let mut options = with_layout(6, None);
    options.layout.as_mut().unwrap().prefix_slots = Some(u64::MAX);
    let report = input.plan(&options).unwrap();
    assert!(!report.fits && !report.executable() && !report.wip_launchable());
    assert!(report.hints.iter().any(|hint| hint.what == "Kimi mark reservation overflow"
        && hint.how == "Reduce prefix retention."), "{:?}", report.hints);
}

fn check_decode_graphs_default_and_off(input: &testing::BudgetedPlanInput) -> Result<()> {
    let package = tempfile::tempdir()?;
    let path = installed_inventory(package.path(), false);
    let mut options = with_layout(6, None);
    options.layout.as_mut().unwrap().workspace_manifest = Some(path);
    let mut layouts = Vec::new();
    for enabled in [true, false] {
        options.layout.as_mut().unwrap().decode_graphs = enabled;
        let report = input.plan(&options)?;
        assert!(report.placement_supported, "{:?}", report.hints);
        let memory = report.memory_layout.context("graph reserve layout")?;
        let actual = memory.devices.iter()
            .filter(|d| d.kind == cuteafd_core::memory_layout::DeviceKind::Rtx)
            .map(|d| d.items.iter().filter(|i| i.group.starts_with("graph reserve")).map(|i| i.bytes).sum::<u64>())
            .collect::<Vec<_>>();
        let expected = crate::families::kimi_k3::allocation::graph_reserve_policies(
            crate::serving_capacity::kimi_prewarm::KimiCoreFormat::Bf16, 2, enabled)?
            .into_iter().map(|p| p.bytes).collect::<Vec<_>>();
        assert_eq!(actual, expected);
        if enabled { assert!(actual.iter().all(|&bytes| bytes > 0)); }
        else { assert_eq!(actual, [0, 0]); }
        layouts.push(memory);
    }
    assert_ne!(layouts[0], layouts[1]);
    Ok(())
}

fn complete_checkpoint_preserves_recipe_refusals_at_boundary_spark_counts(input: &testing::BudgetedPlanInput) {
    for ranks in [4, 6] {
        let report = input.plan(&with_layout(ranks, Some(108 << 30))).unwrap();
        let expected = cuteafd_loader_placement::plan::experts_core::spark_recipe("kimik3:exl3-k23", 3072, ranks);
        assert!(!report.hints.iter().any(|hint| hint.what.contains("missing projection")), "{:?}", report.hints);
        if expected.is_err() {
            assert!(!report.fits && !report.placement_supported);
            assert!(report.hints.iter().any(|hint| hint.what.contains("memory budget 'spark")
                && hint.what.contains("115964116992")),
                "TP{ranks}: {:?}", report.hints);
        } else {
            assert!(!report.hints.iter().any(|hint| hint.what.contains("no exported width class")),
                "TP{ranks}: {:?}", report.hints);
        }
    }
    let refusal = cuteafd_loader_placement::plan::experts_core::spark_recipe("kimik3:exl3-k23", 3072, 5).unwrap_err();
    let report = input.plan(&with_layout(5, Some(256 << 30))).unwrap();
    assert!(!report.placement_supported);
    assert!(report.hints.iter().any(|hint| hint.what.contains(&refusal.to_string())),
        "{:?}", report.hints);
}

fn zero_spark_reports_the_missing_local_executor_without_slicing_world_zero(input: &testing::BudgetedPlanInput) {
    let report = input.plan(&with_layout(0, None)).unwrap();
    assert!(!report.executable() && !report.wip_launchable());
    assert!(report.solver_placement.is_none());
    let refusal = crate::placement::families::kimi::LOCAL_ONLY_REFUSAL.to_string();
    assert!(report.hints.iter().any(|hint| hint.what.contains(&refusal)), "{:?}", report.hints);
    assert!(!report.hints.iter().any(|hint| hint.what.contains("geometry-invalid")), "{:?}", report.hints);
}

fn single_owner_header_plan_never_synthesizes_a_peer_or_half_experts(input: &testing::BudgetedPlanInput) {
    use cuteafd_loader_placement::{placement::ExpertHome, placement::FfnMode, placement::LayerMode};
    let mut options = with_layout(6, Some(110 << 30));
    // One owner runs whole MLA layers; an explicit `layers` pin needs the pair.
    options.attention_placement = None;
    // This BF16 geometry fixture needs an explicit weight cap above the native text owners.
    options.coordinator_budget_bytes = 192 << 30;
    let layout = options.layout.as_mut().unwrap();
    layout.rtx_bytes = vec![192 << 30];
    layout.head_split = false;
    let report = input.plan(&options).unwrap();
    let placed = report.solver_placement.as_ref().unwrap_or_else(|| panic!("{:?}", report.hints));
    assert_eq!(placed.items.len(), 1);
    assert!(placed.items[0].iter().any(|item| item.group == cuteafd_loader_placement::placement::planner::ALLOCATION_GRANULARITY_GROUP
        && item.bytes > 0 && item.basis == cuteafd_core::memory_layout::Basis::Estimated));
    assert!(placed.layers.iter().all(|layer| layer.mode == LayerMode::Whole { gpu: 0, ffn: FfnMode::Owner }));
    assert!(placed.layers.iter().all(|layer| matches!(layer.experts,
        ExpertHome::Dense | ExpertHome::Spark | ExpertHome::RtxWhole { gpu: 0 })));
    assert!(placed.tp2.is_none());
    assert_eq!(report.memory_layout.as_ref().unwrap().devices.iter()
        .filter(|device| device.kind == cuteafd_core::memory_layout::DeviceKind::Rtx).count(), 1);
}

fn header_and_installed_min_plans_share_one_arena_backing_and_tail(input: &testing::BudgetedPlanInput) -> Result<()> {
    use cuteafd_loader_placement::{placement::planner::allocation_granularity_forecast, placement::planner::ALLOCATION_GRANULARITY_GROUP, placement::FfnMode, placement::LayerMode, placement::OnboardSetting};
    use crate::{families::kimi_k3::weight_layout::coordinator_arena, families::kimi_k3::weight_layout::GlobalLayout, families::kimi_k3::weight_layout::LayerLayout};
    use cuteafd_core::memory_layout::Basis;
    let model = Model::open(input.checkpoint())?;
    let globals = GlobalLayout::ranks_with_core(model.cfg(), &model.core, 1)?;
    let layers = (0..model.cfg().layers).map(|layer| LayerLayout::ranks_with_core(model.cfg(), layer,
        LayerMode::Whole { gpu: 0, ffn: FfnMode::Owner }, &model.core, 1)).collect::<Result<Vec<_>>>()?;
    let arena = coordinator_arena(0, &globals[0], &layers.iter().map(|pair| &pair[0]).collect::<Vec<_>>())?;
    assert_eq!(arena.payload_bytes(), 113_509_532_032);
    assert_eq!(arena.padding_bytes(), 8832);
    let expected = allocation_granularity_forecast(&[arena.bytes() as u64])?;
    assert!(expected > 0);
    let package = tempfile::tempdir()?;
    let manifest = installed_inventory(package.path(), false);
    let mut options = with_layout(6, Some(192 << 30));
    options.attention_placement = None;
    options.coordinator_budget_bytes = 192 << 30;
    let layout = options.layout.as_mut().unwrap();
    layout.rtx_bytes = vec![192 << 30];
    layout.head_split = false;
    layout.context_tokens = 262_144;
    layout.pool_tokens = Some(262_144);
    layout.prefix_slots = Some(1);
    layout.onboard = Some(OnboardSetting::Layers(0));
    let mut charges = Vec::new();
    for installed in [false, true] {
        options.layout.as_mut().unwrap().workspace_manifest = installed.then(|| manifest.clone());
        let report = input.plan(&options)?;
        let placed = report.solver_placement.as_ref().unwrap_or_else(|| panic!("installed={installed}: {:?}", report.hints));
        // The transport geometry is known even when native workspace metadata is absent.
        let intake = placed.items[0].iter().filter(|item| item.group == "Kimi Spark lane 0 latent intake")
            .map(|item| item.bytes).collect::<Vec<_>>();
        let plane = cuteafd_core::serving_capacity::spark_intake_allocation_bytes(
            report.prefill_span_rows.unwrap() * 3584 * 2)?;
        assert_eq!(intake, [6 * plane], "installed={installed}");
        let intake_tail = allocation_granularity_forecast(&[plane; 6])?;
        let owners = placed.items[0].iter().filter(|item| item.group == ALLOCATION_GRANULARITY_GROUP).collect::<Vec<_>>();
        // The installed plan lists token IO requests even when their independent
        // tail is zero. IDs use the small pool and the large buffers are aligned.
        let token_io = "Kimi lane 0 token IO.0.tail ";
        assert_eq!(owners.iter().filter(|item| item.format.starts_with(token_io)).count(),
            usize::from(installed), "installed={installed}");
        for item in &owners {
            assert_eq!(item.basis, Basis::Estimated);
            assert_eq!(item.bytes == 0, item.format.starts_with(token_io),
                "installed={installed}: {} ({} B)", item.format, item.bytes);
        }
        let tails = owners.iter().filter(|item| item.format.starts_with("Kimi Spark lane 0 latent intake.0.tail "))
            .map(|item| item.bytes).collect::<Vec<_>>();
        assert_eq!(tails, [intake_tail], "installed={installed}");
        let tail = owners.iter().find(|item| item.bytes == expected)
            .unwrap_or_else(|| panic!("installed={installed}: missing weight arena tail {expected}"));
        let roots = placed.items[0].iter().filter(|item| item.group == "weight arena").collect::<Vec<_>>();
        assert_eq!(roots.len(), 1);
        assert_eq!(roots[0].bytes, arena.bytes() as u64);
        assert!(!placed.items[0].iter().any(|item| item.group == "kimi arena padding"
            || item.group == "Kimi global weights" || item.group == "layers" || item.group.starts_with("Kimi layer ")));
        charges.push((roots[0].bytes, tail.bytes));
    }
    assert_eq!(charges[0], charges[1], "the arena request inventory must not depend on PROGRAMS.json");
    Ok(())
}

fn single_owner_header_plan_refuses_mandatory_weights_above_default_cap(input: &testing::BudgetedPlanInput) {
    use cuteafd_loader_placement::{placement::PlacementError, placement::ResidentWeights};
    let mut options = with_layout(6, Some(110 << 30));
    // One owner runs whole MLA layers; an explicit `layers` pin needs the pair.
    options.attention_placement = None;
    assert_eq!(options.coordinator_budget_bytes, ResidentWeights::DEFAULT_LIMIT.0);
    let layout = options.layout.as_mut().unwrap();
    layout.rtx_bytes = vec![192 << 30];
    layout.head_split = false;
    let report = input.plan(&options).unwrap();
    // The resident-weight cap charges B, including exact inter-view padding, but not its driver tail.
    let refusal = PlacementError::ResidentWeightLimit { gpu: 0, required: 113_509_532_032 + 8832,
        limit: ResidentWeights::DEFAULT_LIMIT.0 };
    assert!(!report.fits && !report.placement_supported);
    assert!(report.solver_placement.is_none());
    assert!(report.hints.iter().any(|hint| hint.what == format!("Kimi K3 coordinator admission refused: {refusal}")),
        "{:?}", report.hints);
    assert!(report.memory_layout.unwrap().devices.is_empty());
}

#[test]
fn planner_refuses_shapes_outside_shared_live_reserve() {
    let dir = snapshot(false);
    let input = testing::BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    for (unit, waves, span) in [(4096, 4, None), (4096, 3, None), (2753, 3, None),
        (2752, 3, Some(8192)), (2752, 3, Some(16384))] {
        let mut options = with_layout(6, None);
        let layout = options.layout.as_mut().unwrap();
        layout.prefill_rows = unit;
        layout.prefill_lanes = waves;
        layout.prefill_span_rows = span;
        let report = input.plan(&options).unwrap();
        assert!(!report.fits && !report.placement_supported);
        assert!(report.hints.iter().any(|hint| hint.what.contains("prefill unsupported")), "{:?}", report.hints);
        assert!(report.memory_layout.unwrap().devices.is_empty());
    }
}

#[test]
fn coordinator_inventory_requires_exact_tp2_exports() {
    use serde_json::json;
    for corruption in ["missing-layout", "missing-capacity", "missing-object", "width", "dtype", "capacity", "hidden", "activation"] {
        let dir = tempfile::tempdir().unwrap();
        let path = installed_inventory(dir.path(), false);
        let package = dir.path().join("lib/exl3/exl3-kimik3-k23");
        validate_expert_inventory(&path, &package).unwrap();
        let manifest = package.join("manifest.json");
        let mut inventory: Value = serde_json::from_slice(&std::fs::read(&manifest).unwrap()).unwrap();
        match corruption {
            "missing-layout" | "missing-capacity" => {
                inventory["variants"].as_array_mut().unwrap().retain(|entry| {
                    let name = entry["directory"].as_str().unwrap();
                    if corruption == "missing-layout" { !name.starts_with("rtx-tp2/") }
                    else { name != "rtx-tp2/m80" }
                });
                std::fs::write(&manifest, inventory.to_string()).unwrap();
            }
            "missing-object" => std::fs::remove_file(package.join("rtx-tp2/m80/libcuteafd_exl3.so")).unwrap(),
            _ => {
                let meta_path = package.join("rtx-tp2/m80/v41_exl3.json");
                let mut meta: Value = serde_json::from_slice(&std::fs::read(&meta_path).unwrap()).unwrap();
                let (key, value) = match corruption {
                    "width" => ("intermediate", json!(3072)),
                    "dtype" => ("output_dtype", json!("bf16")),
                    "capacity" => ("capacity", json!(16)),
                    "hidden" => ("hidden", json!(7168)),
                    "activation" => ("activation", json!("silu")),
                    _ => unreachable!(),
                };
                meta[key] = value;
                std::fs::write(meta_path, meta.to_string()).unwrap();
            }
        }
        assert!(validate_expert_inventory(&path, &package).is_err(), "accepted {corruption}");
    }
}

#[test]
fn scoped_spark_inventory_requires_every_rank_of_each_declared_world() {
    for world in [6, 7, 8] {
        let dir = tempfile::tempdir().unwrap();
        let path = installed_inventory(dir.path(), true);
        let package = dir.path().join("lib/exl3/exl3-kimik3-k23");
        let manifest = package.join("manifest.json");
        let mut inventory: Value = serde_json::from_slice(&std::fs::read(&manifest).unwrap()).unwrap();
        let prefix = format!("tp{world}-");
        inventory["variants"].as_array_mut().unwrap().retain(|entry|
            entry["directory"].as_str().unwrap().starts_with(&prefix));
        std::fs::write(&manifest, inventory.to_string()).unwrap();
        validate_expert_inventory(&path, &package).unwrap();
        let recipe = cuteafd_loader_placement::plan::experts_core::spark_recipe("kimik3:exl3-k23", 3072, world).unwrap();
        let missing = format!("{}/m80", recipe.required_layouts[world - 1]);
        inventory["variants"].as_array_mut().unwrap().retain(|entry| entry["directory"] != missing);
        std::fs::write(&manifest, inventory.to_string()).unwrap();
        assert!(validate_expert_inventory(&path, &package).is_err(), "accepted incomplete TP{world}");
    }
}

#[test]
fn header_acceptance_is_independent_of_runtime_inventory() {
    let snapshot = snapshot(false);
    let checkpoint = Checkpoint::open(snapshot.path()).unwrap();
    let trellis = checkpoint.tensors.iter().filter(|t| t.meta.name.contains(".experts.0.w1.")).cloned().collect::<Vec<_>>();
    let mut operand = format::detect(format::group_by_stem(&trellis).values().next().unwrap()).unwrap();
    let stem = format!("{TEXT}layers.1.block_sparse_moe.experts.0.w1");
    let role = TensorRole::layer(Component::RoutedExpert, 1);
    let model = Model::open(&checkpoint).unwrap();
    model.accepts(&role, &stem, &mut operand).unwrap();
    assert_eq!(model.experts(&operand).unwrap().package, PACKAGE);
    let mut malformed = operand.clone();
    malformed.logical[0] += 128;
    assert!(model.accepts(&role, &stem, &mut malformed).is_err());
    let mut unsupported = operand.clone();
    unsupported.encoding = format::Encoding::Exl3 { bits: 3 };
    assert!(model.accepts(&role, &stem, &mut unsupported).is_err());
    assert!(model.experts(&unsupported).is_none());
    for spark in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let path = installed_inventory(dir.path(), spark);
        let package = dir.path().join("lib/exl3/exl3-kimik3-k23");
        assert!(!path.parent().unwrap().join("exl3").exists());
        validate_expert_inventory(&path, &package).unwrap();
        assert!(validate_expert_inventory(&path, &dir.path().join("absent-package")).is_err());
        model.accepts(&role, &stem, &mut operand).unwrap();
        if spark {
            let meta_path = dir.path().join("lib/exl3/exl3-kimik3-k23/tp6-rank5/m4096/v41_exl3.json");
            let mut meta: Value = serde_json::from_slice(&std::fs::read(&meta_path).unwrap()).unwrap();
            meta["descriptor_bits"] = serde_json::json!(9);
            std::fs::write(&meta_path, meta.to_string()).unwrap();
        } else {
            std::fs::remove_file(dir.path().join("lib/exl3/exl3-kimik3-k23/rtx-tp1/m80/libcuteafd_exl3.so")).unwrap();
        }
        assert!(validate_expert_inventory(&path, &package).is_err());
        model.accepts(&role, &stem, &mut operand).unwrap();
        assert_eq!(model.experts(&operand).unwrap().package, PACKAGE);
    }
    let dir = tempfile::tempdir().unwrap();
    let path = installed_inventory(dir.path(), false);
    let mut inventory: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    // PROGRAMS.json must have the package's version: by path, and by the contents an integer launch checks.
    let exl3 = dir.path().join("lib/exl3");
    let check = |inventory: &Value| {
        std::fs::write(&path, inventory.to_string()).unwrap();
        [validate_expert_inventory(&path, &exl3.join("exl3-kimik3-k23")),
            crate::families::kimi_k3::validate_selected_expert_inventory_in(inventory, &exl3, cuteafd_loader_io::Exl3Codebook::Mcg)]
            .map(|checked| checked.map_err(|error| error.to_string()))
    };
    assert_eq!(check(&inventory), [Ok(()), Ok(())]);
    let mut other = inventory.clone();
    other["sparkinfer_revision"] = "1".repeat(40).into();
    assert_ne!(other["sparkinfer_revision"], inventory["sparkinfer_revision"]);
    let refused = || Err("Kimi K3 program/package revision mismatch".to_string());
    assert_eq!(check(&other), [refused(), refused()]);
    inventory["programs"] = serde_json::json!([]);
    std::fs::write(&path, inventory.to_string()).unwrap();
    let package = dir.path().join("lib/exl3/exl3-kimik3-k23");
    assert!(validate_expert_inventory(&path, &package).unwrap_err().to_string().contains("kimik3_router_scores"));
    assert!(validate_expert_inventory(&dir.path().join("absent.json"), &package).is_err());

    // Selected-codebook validation ignores an installed stale sibling and faults on an invalid selected sibling.
    let sibling_dir = tempfile::tempdir().unwrap();
    let manifest_path = installed_inventory(sibling_dir.path(), false);
    let exl3_root = sibling_dir.path().join("lib/exl3");
    let stale_mul1 = exl3_root.join("exl3-kimik3-k23-mul1");
    std::fs::create_dir_all(&stale_mul1).unwrap();
    std::fs::write(
        stale_mul1.join("manifest.json"),
        r#"{"schema":"cuteafd.exl3-package.v1","geometry":"kimik3","codebook":"mul1","sparkinfer_revision":"0000000000000000000000000000000000000000"}"#,
    ).unwrap();
    crate::families::kimi_k3::validate_selected_expert_inventory(
        &manifest_path, &exl3_root, cuteafd_loader_io::Exl3Codebook::Mcg,
    ).unwrap();
    assert!(crate::families::kimi_k3::validate_selected_expert_inventory(
        &manifest_path, &exl3_root, cuteafd_loader_io::Exl3Codebook::Mul1,
    ).is_err());
    std::fs::remove_file(exl3_root.join("exl3-kimik3-k23/rtx-tp1/m1/libcuteafd_exl3.so")).unwrap();
    assert!(crate::families::kimi_k3::validate_selected_expert_inventory(
        &manifest_path, &exl3_root, cuteafd_loader_io::Exl3Codebook::Mcg,
    ).is_err());
}

#[test]
fn release_headers_classify_native_text_without_installed_artifacts() {
    let dir = snapshot(false);
    let report = cuteafd_loader_plan::plan::testing::plan_with_families(dir.path(), &PlanOptions::default(), crate::FAMILIES).unwrap();
    assert_eq!(report.family.as_deref(), Some("kimi_k3"));
    assert_eq!(report.runtime, Some(RuntimeStatus::Serving));
    assert!(report.unclassified.is_empty(), "{:?}", &report.unclassified[..report.unclassified.len().min(5)]);
    assert!(report.config_error.is_none(), "{:?}", report.config_error);
    let spec = report.spec.as_ref().unwrap();
    assert_eq!(spec.layers.iter().filter(|l| matches!(l.attention, AttentionKind::Mla { rope: false, output_gate: true })).count(), 24);
    assert_eq!(spec.moe_layers(), 92);
    for component in [Component::Attention, Component::ResidualMix, Component::LatentProjection, Component::Router,
        Component::RoutedExpert, Component::SharedExpert, Component::DenseFfn] {
        let plan = report.components.iter().find(|c| c.component == component).unwrap_or_else(|| panic!("{component:?}"));
        assert_eq!(plan.status, Status::Ready, "{component:?}");
    }
    let experts = report.components.iter().find(|c| c.component == Component::RoutedExpert).unwrap();
    assert_eq!(experts.formats.keys().collect::<Vec<_>>(), vec!["exl3-k2"]);
    let checkpoint = Checkpoint::open(dir.path()).unwrap();
    let model = KIMI_K3.open(&checkpoint).unwrap();
    let trellis = checkpoint.tensors.iter().filter(|t| t.meta.name.contains(".experts.0.w1.")).cloned().collect::<Vec<_>>();
    let operand = format::detect(format::group_by_stem(&trellis).values().next().unwrap()).unwrap();
    let contract = model.experts(&operand).unwrap();
    assert_eq!((contract.package.as_str(), contract.block, contract.spark_worlds.clone()), (PACKAGE, 128, vec![6, 7, 8]));
    assert_eq!(experts.rejected, 0);
    assert_eq!(report.experts.as_ref().unwrap().package, PACKAGE);
    assert!(report.components.iter().filter(|c| c.component != Component::Vision).all(|c| c.rejected == 0));
    assert!(!report.hints.iter().any(|h| h.what.contains("W9") || h.what.contains("Kimi K3 attention")));
    // The family's own Spark budget, shown in the report and its rendering.
    assert_eq!(report.spark_budget_bytes, cuteafd_loader_placement::serving_capacity::spark_memory::serving_bytes().into_iter().max().unwrap());
    // Serving status does not make the default single-GPU header plan fit.
    assert!(!report.executable());
    assert!(report.hints.iter().any(|hint| hint.what.contains("Kimi header inventory refused: missing projection")),
        "{:?}", report.hints);
    assert_eq!(model.vision_mode(MediaMode::Auto), MediaMode::Auto);
    let vision=report.components.iter().find(|c|c.component==Component::Vision).unwrap();
    assert_eq!(vision.status,Status::Ready,"Auto vision is structural, never qualification-Planned");
    assert_eq!(vision.rejected,0);
    assert!(!report.hints.iter().any(|h|h.what.contains("vision")&&h.what.contains("qualification")));
    let vision_report = cuteafd_loader_plan::plan::testing::plan_with_families(dir.path(), &PlanOptions { vision: MediaMode::Rtx(None), ..Default::default() }, crate::FAMILIES).unwrap();
    assert!(!vision_report.wip_launchable());
    assert!(!vision_report.hints.iter().any(|h| h.what.contains("production qualification remains pending")));
}

#[test]
fn planned_headers_supply_range_geometry_without_claiming_fit() {
    let dir = snapshot(false);
    let columns = PlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap().spark_ranges(&PlanOptions { layout: Some(layout::LayoutOptions { host_memory: Some(crate::plan::testing::SimulatedHost::raptor().host_ram), ..Default::default() }), ..Default::default() }).unwrap();
    assert_eq!(columns.len(), 2);
    for column in columns {
        assert_eq!(column.package, PACKAGE);
        assert_eq!((column.intermediate, column.unit_columns, column.policy.width_cap), (3072, 128, 12));
        assert!(column.routed_expert_bytes > 0);
        assert!(column.range.is_none() && column.executable_minimum.is_none());
    }
}

#[test]
fn auto_pair_requires_context_programs_but_explicit_layers_does_not() {
    let dir = snapshot(false);
    let mut options = with_layout(6, None);
    options.attention_placement = Some(cuteafd_loader_placement::placement::AttentionPlacement::Context);
    let report = cuteafd_loader_plan::plan::testing::plan_with_families(dir.path(), &options, crate::FAMILIES).unwrap();
    assert!(!report.placement_supported && !report.fits && !report.executable());
    assert!(report.hints.iter().any(|h| h.what.contains("Kimi context program admission refused")
        && h.how.contains("kimik3_mla_partial") && h.how.contains("kimik3_lse_combine2")), "{:?}", report.hints);
    options.attention_placement = None;
    let report = cuteafd_loader_plan::plan::testing::plan_with_families(dir.path(), &options, crate::FAMILIES).unwrap();
    assert_eq!(report.attention_placement, cuteafd_loader_placement::placement::AttentionPlacement::Context);
    assert!(report.hints.iter().any(|h| h.what.contains("context program")));
    options.attention_placement = Some(cuteafd_loader_placement::placement::AttentionPlacement::Layers);
    let report = cuteafd_loader_plan::plan::testing::plan_with_families(dir.path(), &options, crate::FAMILIES).unwrap();
    assert_eq!(report.attention_placement, cuteafd_loader_placement::placement::AttentionPlacement::Layers);
    assert!(!report.hints.iter().any(|h| h.what.contains("context program")));
}

#[test]
fn mla_headers_leave_fixed_tp2_residency_exactly_once() {
    let dir = snapshot(false);
    let checkpoint = Checkpoint::open(dir.path()).unwrap();
    let model = Model::open(&checkpoint).unwrap();
    let mut mla_layers = 0;
    for (layer, r) in model.mla.iter().enumerate() {
        if model.cfg.attention[layer] == KimiAttention::Mla {
            mla_layers += 1;
            assert_eq!(r.replicated, 30_281_728);
            assert_eq!(r.split + r.replicated, 464_392_192);
        } else { assert_eq!((r.split, r.replicated), (0, 0)); }
    }
    assert_eq!(mla_layers, 24);
    let components: u64 = model.bytes.iter().filter(|(c, _)| !matches!(c,
        Component::Embedding | Component::LmHead | Component::RoutedExpert | Component::Vision)).map(|(_, n)| n).sum();
    assert_eq!(model.coordinator.split + model.coordinator.replicated
        + model.mla.iter().map(|r| r.split + r.replicated).sum::<u64>(), components);
}

#[test]
fn header_contract_refuses_other_shapes_and_dtypes() {
    for (name, dtype, shape) in [("self_attn.A_log", "F32", vec![96usize]), ("self_attn.o_norm.weight", "BF16", vec![128])] {
        let dir = tempfile::tempdir().unwrap();
        let mut tensors: Vec<_> = tensors(false).into_iter().filter(|(n, ..)| !n.contains(".experts.")).collect();
        let full = format!("{TEXT}layers.1.{name}");
        let entry = tensors.iter_mut().find(|(n, ..)| *n == full).unwrap();
        *entry = t(full.clone(), dtype, &shape);
        testing::write_snapshot(dir.path(), &config(), &tensors, None);
        let report = cuteafd_loader_plan::plan::testing::plan_with_families(dir.path(), &PlanOptions::default(), crate::FAMILIES).unwrap();
        let error = report.config_error.unwrap_or_default();
        assert!(error.contains(&full) && error.contains("release contract"), "{error}");
    }
}

fn device<'m>(memory: &'m cuteafd_core::memory_layout::MemoryLayout, kind: cuteafd_core::memory_layout::DeviceKind)
    -> Vec<&'m cuteafd_core::memory_layout::DeviceLayout> { memory.devices.iter().filter(|d| d.kind == kind).collect() }

fn category(d: &cuteafd_core::memory_layout::DeviceLayout, c: cuteafd_core::memory_layout::Category) -> u64 {
    d.items.iter().filter(|i| i.category == c).map(|i| i.bytes).sum()
}

#[test]
fn direct_layout_uses_shared_host_mark_rule_and_preserves_overrides() {
    use cuteafd_core::memory_layout::{Category, DeviceKind};
    let dir = snapshot(true);
    let input = testing::BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    let mark_bytes = 449_372_160;
    for (host, entries, explicit) in [
        (Some(0), 20, None), (None, 20, None), (Some(32 << 30), 20, None),
        (None, 0, None), (None, 20, Some(4)),
    ] {
        let mut options = with_layout(6, Some(108 << 30));
        let layout = options.layout.as_mut().unwrap();
        layout.rtx_bytes = vec![256 << 30; 2];
        layout.context_tokens = 262_144;
        layout.pool_tokens = Some(524_288);
        layout.concurrency = 8;
        layout.host_cache_bytes = host;
        layout.host_memory = Some(crate::plan::testing::SimulatedHost::raptor().host_ram);
        layout.mimo_prefix_entries = entries;
        layout.prefix_slots = explicit;
        let expected = explicit.unwrap_or_else(|| cuteafd_core::prefix::mark_slots_with_host(
            layout.concurrency, entries, mark_bytes, layout.mimo_prefix_mark_bytes, host != Some(0)));
        let report = input.plan(&options).unwrap();
        assert!(report.fits, "host={host:?} entries={entries} explicit={explicit:?}: {:?}", report.hints);
        let reserved = device(report.memory_layout.as_ref().unwrap(), DeviceKind::Rtx)
            .into_iter().map(|gpu| category(gpu, Category::Prefix)).sum::<u64>();
        assert_eq!(reserved, expected * mark_bytes,
            "host={host:?} entries={entries} explicit={explicit:?}");
    }
}

/// The planner refuses an integer launch if any program is repeated, used or not, as a start does.
/// An FP8 launch is still not refused for one.
// Both K3 core representations are complete checkpoints. Keep the two
// immutable inventories open for the entire option/manifest/refusal matrix,
// with unique package paths for each different registry.
#[test]
fn complete_kimi_k6_planner_contracts_share_immutable_inventory() -> Result<()> {
    let plain = snapshot(true);
    let split = tempfile::tempdir()?;
    testing::write_kimi_core_snapshot(split.path(), true);
    let plain_input = testing::BudgetedPlanInput::open_with_families(plain.path(), crate::FAMILIES)?;
    let split_input = testing::BudgetedPlanInput::open_with_families(split.path(), crate::FAMILIES)?;
    eprintln!("integer duplicate manifest refusal");
    an_integer_plan_refuses_a_repeated_program_it_does_not_use(&split_input);
    eprintln!("integer planner refusal matrix");
    kimi_integer_kv_plan_enforces_all_four_refusals_and_preserves_float_kv(&plain_input, &split_input);
    let split_model = Model::open(split_input.checkpoint())?;
    eprintln!("K6 context and physical owner parity");
    k6_max_context_plan_charges_parity_pool_and_each_shared_allocation(&split_input, &split_model)?;
    eprintln!("plain/K6 view and installed code contracts");
    plain_k3_views_and_installed_planner_charge_match_option_b_split_contract(
        plain.path(), split.path(), &plain_input, &split_input, &split_model)?;
    Ok(())
}

fn an_integer_plan_refuses_a_repeated_program_it_does_not_use(input: &testing::BudgetedPlanInput) {
    use crate::{families::kimi_k3::records::DraftKv, families::kimi_k3::records::KvFormats};
    use cuteafd_core::MlaKvLayout;
    let package = tempfile::tempdir().unwrap();
    let installed = installed_inventory(package.path(), false);
    let mut complete: Value = serde_json::from_slice(&std::fs::read(&installed).unwrap()).unwrap();
    let own = KvFormats::new(MlaKvLayout::I8, DraftKv::Absent).unwrap().programs();
    let programs = complete["programs"].as_array_mut().unwrap();
    programs.retain(|entry| !own.contains_key(entry["name"].as_str().unwrap()));
    let unused = programs[0].clone();
    programs.extend(own.iter().map(|(name, record)| serde_json::json!({"name": name,
        "geometry": if name.contains("_gather") { serde_json::json!({"row_bytes": record.record_bytes()}) }
            else { serde_json::json!({"kv_cache": record.kernel_kv_cache(true)}) }})));
    let mut repeated = complete.clone();
    repeated["programs"].as_array_mut().unwrap().push(unused.clone());
    // Manifest paths are immutable and distinct, so the input's manifest cache
    // cannot hide a changed registry between the three witnesses.
    let complete_path = installed;
    let repeated_path = complete_path.with_file_name("REPEATED-PROGRAMS.json");
    std::fs::write(&complete_path, complete.to_string()).unwrap();
    std::fs::write(&repeated_path, repeated.to_string()).unwrap();
    let refusal = |record, manifest: &std::path::Path| {
        let mut options = with_layout(6, None);
        options.attention_placement = Some(cuteafd_loader_placement::placement::AttentionPlacement::Context);
        let layout = options.layout.as_mut().unwrap();
        (layout.workspace_manifest, layout.mla_kv) = (Some(manifest.to_path_buf()), record);
        let hints = input.plan(&options).unwrap().hints;
        hints.into_iter().map(|hint| hint.what).find(|what| what.starts_with("Kimi KV programs refused"))
    };
    assert_eq!(refusal(MlaKvLayout::I8, &complete_path), None);
    assert_eq!(refusal(MlaKvLayout::I8, &repeated_path), Some(format!(
        "Kimi KV programs refused: program {} is listed more than once", unused["name"].as_str().unwrap())));
    assert_eq!(refusal(MlaKvLayout::Fp8, &repeated_path), None);
}

fn kimi_integer_kv_plan_enforces_all_four_refusals_and_preserves_float_kv(
    bf16_input: &testing::BudgetedPlanInput, k6_input: &testing::BudgetedPlanInput) {
    use cuteafd_loader_placement::{placement::AttentionPlacement::Context, placement::AttentionPlacement::Heads, placement::AttentionPlacement::Layers};
    use cuteafd_core::MlaKvLayout::{Bf16, Fp8, I4RopeI8, I8};

    let package = tempfile::tempdir().unwrap();
    let installed = installed_inventory(package.path(), false);
    let dflash_dir = tempfile::tempdir().unwrap();
    std::fs::write(dflash_dir.path().join("config.json"), serde_json::json!({
        "architectures": ["DFlash2DraftModel"],
        "hidden_size": 7168, "intermediate_size": 14336,
        "num_hidden_layers": 5, "num_attention_heads": 64, "num_key_value_heads": 64,
        "q_lora_rank": 1536, "kv_lora_rank": 512, "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64, "v_head_dim": 128, "rms_norm_eps": 1e-5,
        "vocab_size": 163840, "draft_vocab_size": 163840, "max_position_embeddings": 1048576,
        "num_target_layers": 93,
        "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
        "sliding_window": 4096, "use_sliding_window": true, "is_causal": false,
        "mla_use_output_gate": false, "attention_bias": false, "hidden_act": "silu", "fc_norm": false,
        "rope_parameters": {
            "rope_type": "yarn", "rope_theta": 50000.0, "factor": 32.0,
            "original_max_position_embeddings": 32768, "beta_fast": 32, "beta_slow": 1,
            "mscale": 1.0, "mscale_all_dim": 1.0
        },
        "dflash_config": {
            "attention_mode": "mla", "block_size": 8, "conv_kernel_size": 2, "conv_group_size": 16,
            "selector_rank": 256, "selector_top_k": 16, "target_layer_ids": [0, 1], "mask_token_id": 163592
        }
    }).to_string()).unwrap();
    let dspark_dir = tempfile::tempdir().unwrap();
    std::fs::write(dspark_dir.path().join("config.json"), serde_json::json!({
        "speculators_model_type": "dspark"
    }).to_string()).unwrap();
    let missing_manifest = package.path().join("absent-PROGRAMS.json");

    let plan_with = |input: &testing::BudgetedPlanInput, gpus: usize, attention: Option<cuteafd_loader_placement::placement::AttentionPlacement>,
                     decode_rows: u32, mla_kv: cuteafd_core::MlaKvLayout, draft_kv: cuteafd_core::MlaKvLayout,
                     drafter_snapshot: Option<&std::path::Path>, manifest: &std::path::Path| {
        let mut options = with_layout(6, None);
        options.attention_placement = attention;
        let layout = options.layout.as_mut().unwrap();
        layout.rtx_bytes = vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; gpus];
        layout.decode_rows = decode_rows;
        layout.mla_kv = mla_kv;
        layout.kimi_mla_draft_kv = draft_kv;
        layout.kimi_drafter_snapshot = drafter_snapshot.map(std::path::Path::to_path_buf);
        layout.workspace_manifest = Some(manifest.to_path_buf());
        input.plan(&options).unwrap()
    };

    // Each integer format uses the shared refusal wording before checking an explicit
    // missing manifest; exercise all four setup axes across representative target
    // (byte + sub-byte) and active draft integer witnesses (the direct record
    // validator already covers every format x setup).
    let integer_cases: [(cuteafd_core::MlaKvLayout, cuteafd_core::MlaKvLayout, Option<&std::path::Path>, &str); 3] = [
        (I8, Fp8, None, "MLA_KV_CACHE=i8"),
        (I4RopeI8, Fp8, None, "MLA_KV_CACHE=i4:i8"),
        (Fp8, I8, Some(dflash_dir.path()), "DRAFT_KV_CACHE=i8"),
    ];
    for (case, (mla_kv, draft_kv, drafter, kv_marker)) in integer_cases.into_iter().enumerate() {
        if matches!(case, 0 | 2) {
            // 1. DECODE_ROWS > 64 (even with auto attention on qualified K3 compact core and missing manifest).
            let report = plan_with(k6_input, 2, None, 128, mla_kv, draft_kv, drafter, &missing_manifest);
            assert!(!report.placement_supported, "{kv_marker} decode_rows=128");
            let cache = report.cache_requirements.as_ref().unwrap();
            if mla_kv == I8 {
                assert!(cache.target_only_layouts.is_empty());
                assert_eq!(cache.unavailable_layouts.len(), 2);
                assert!(cache.unavailable_layouts.iter().all(|failure| failure.reason.contains("DECODE_ROWS=128")));
            } else {
                // The target cache does not include an active integer drafter.
                assert_eq!(cache.target_only_layouts.len(), 2);
            }
            let text = report.hints.iter().map(|h| h.what.as_str()).collect::<Vec<_>>().join(" | ");
            assert!(text.contains("has not been tested") && text.contains("DECODE_ROWS=128")
                && text.contains(kv_marker) && !text.contains("missing"), "{text}");
        }

        if matches!(case, 0 | 2) {
            // 2. 2-RTX heads and layers.
            for (att, marker) in [(Heads, "ATTENTION_PLACEMENT=heads"), (Layers, "ATTENTION_PLACEMENT=layers")] {
                let report = plan_with(k6_input, 2, Some(att), 64, mla_kv, draft_kv, drafter, &installed);
                assert!(!report.placement_supported, "{kv_marker} {marker}");
                if mla_kv == I8 {
                    let cache = report.cache_requirements.as_ref().unwrap();
                    assert!(cache.unavailable_layouts.iter().any(|failure|
                        failure.coordinator_ranks == 2 && failure.reason.contains(marker)));
                }
                let text = report.hints.iter().map(|h| h.what.as_str()).collect::<Vec<_>>().join(" | ");
                assert!(text.contains("has not been tested") && text.contains(marker)
                    && text.contains(kv_marker) && !text.contains("missing"), "{text}");
            }
        }

        // 3. 1-RTX K3 dense (covers I8, sub-byte I4:I8, and active draft I8).
        let report = plan_with(k6_input, 1, None, 64, mla_kv, draft_kv, drafter, &installed);
        assert!(!report.placement_supported, "{kv_marker} 1-rtx k3");
        if mla_kv != Fp8 {
            let cache = report.cache_requirements.as_ref().unwrap();
            assert_eq!(cache.target_only_layouts.len(), 1);
            let layout = &cache.target_only_layouts[0];
            assert_eq!(layout.ranks.len(), 2);
            assert_eq!(layout.ranks[0].persistent_unit_bytes, (24 * 64 * mla_kv.record_bytes() / 2) as u64);
            assert!(cache.unavailable_layouts.iter().any(|failure|
                failure.coordinator_ranks == 1 && failure.reason.contains("RTX_GPUS=1")));
        }
        let text = report.hints.iter().map(|h| h.what.as_str()).collect::<Vec<_>>().join(" | ");
        assert!(text.contains("has not been tested") && text.contains("RTX_GPUS=1")
            && text.contains(kv_marker) && !text.contains("missing"), "{text}");

        // 4. K3 original BF16 core (2-RTX Context / auto).
        if matches!(case, 0 | 2) {
            let att = if case == 0 { None } else { Some(Context) };
            let report = plan_with(bf16_input, 2, att, 64, mla_kv, draft_kv, drafter, &installed);
            assert!(!report.placement_supported, "{kv_marker} k3 original bf16 core");
            let text = report.hints.iter().map(|h| h.what.as_str()).collect::<Vec<_>>().join(" | ");
            assert!(text.contains("has not been tested") && text.contains("original BF16 core")
                && text.contains(kv_marker) && !text.contains("missing"), "{text}");
        }
    }

    // Actual block dSpark snapshot + DRAFT_KV_CACHE=i8 refuses mismatched ring format before manifest.
    let report = plan_with(k6_input, 2, None, 64, Fp8, I8, Some(dspark_dir.path()), &missing_manifest);
    assert!(!report.placement_supported);
    let text = report.hints.iter().map(|h| h.what.as_str()).collect::<Vec<_>>().join(" | ");
    assert!(text.contains("block dSpark") && text.contains("DRAFT_KV_CACHE=i8"), "{text}");

    // Drafter OFF (no drafter snapshot) ignores supported DRAFT_KV_CACHE=i8 (no setup refusal).
    let report = plan_with(bf16_input, 2, Some(Layers), 128, Fp8, I8, None, &installed);
    assert!(!report.hints.iter().any(|h| h.what.contains("has not been tested")),
        "inactive DRAFT_KV_CACHE=i8 must be ignored when drafter is off: {:?}", report.hints);

    // Float formats (FP8 and BF16) are never refused by the integer-KV setup contract across the 4 setups.
    for (float_kv, input, gpus, att, rows) in [
        (Fp8, k6_input, 1, None, 64),
        (Bf16, k6_input, 2, Some(Heads), 128),
        (Bf16, bf16_input, 2, Some(Layers), 64),
    ] {
        let report = plan_with(input, gpus, att, rows, float_kv, Fp8, None, &installed);
        assert!(!report.hints.iter().any(|h| h.what.contains("has not been tested")),
            "{float_kv} gpus={gpus} att={att:?} rows={rows}: {:?}", report.hints);
    }
}

fn max_card_jointly_selects_tp2_layers_marks_and_complete_spark_budget(input: &testing::BudgetedPlanInput) {
    use cuteafd_core::memory_layout::{Category, DeviceKind};
    let mut options = with_layout(6, Some(108 << 30));
    let layout = options.layout.as_mut().unwrap();
    layout.host_cache_bytes = None;
    layout.host_memory = Some(crate::plan::testing::SimulatedHost::raptor().host_ram);
    layout.concurrency = 8;
    layout.pool_tokens = Some(1_048_576);
    layout.prefix_slots = Some(2);
    layout.context_tokens = 262144;
    let report = input.plan(&options).unwrap();
    assert!(report.fits && report.placement_supported, "{:#?}", report.hints);
    let memory = report.memory_layout.as_ref().unwrap();
    assert_eq!(memory.pool_tokens, 1_048_576);
    assert!(memory.notes.iter().any(|note| note.contains("API max context: 262144")
        && note.contains("compiled max context: 1048576")), "{:?}", memory.notes);
    assert!(memory.notes.iter().any(|note| note.contains("selected RTX expert layers:")
        && note.contains("retained marks:")), "{:?}", memory.notes);
    assert!(memory.notes.iter().any(|note| note.contains("runtime residual")
        && note.contains("typed execution owners")), "{:?}", memory.notes);
    let sparks = device(memory, DeviceKind::Spark);
    assert_eq!(sparks.len(), 6);
    for spark in &sparks {
        assert!(spark.used_bytes() <= 108 << 30);
        assert!(category(spark, Category::Runtime) > 0 && category(spark, Category::Transport) > 0);
    }
    let rtx = device(memory, DeviceKind::Rtx);
    assert_eq!(rtx.len(), 2);
    for gpu in &rtx {
        assert!(category(gpu, Category::Experts) > 0);
        // The Kimi family reserve constant is 0: no reserved item.
        assert_eq!(category(gpu, Category::Reserved), cuteafd_loader_placement::placement::reserve::gpu("kimi_k3"));
    }
    assert_eq!(category(rtx[0], Category::Experts), category(rtx[1], Category::Experts));
    // Numeric overrides are strict, never silently increased to satisfy the workers.
    options.layout.as_mut().unwrap().onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0));
    let refused = input.plan(&options).unwrap();
    assert!(!refused.fits);
    // The shared planner names the budget the pin cannot fit instead of the old
    // minimum-layers message: an explicit 0 still refuses rather than clamping.
    assert!(refused.hints.iter().any(|hint| hint.what.contains("memory budget 'spark0'")
        && hint.what.contains("available")), "{:#?}", refused.hints);
    // An impossible Spark ceiling must refuse instead of shrinking the 1M extent.
    options.layout.as_mut().unwrap().onboard = None;
    options.spark_budget_bytes = Some(1);
    let refused = input.plan(&options).unwrap();
    assert!(!refused.fits);
    // Other card columns are refused by name.
    let refused = input.plan(&with_layout(4, None)).unwrap();
    assert!(!refused.fits);
    assert!(refused.hints.iter().any(|h| h.what.contains("budget")), "{:?}", refused.hints);
}

// Match the max config's automatic pool and RTX expert onboarding under a fixed Spark cap.
fn release_text_options() -> PlanOptions {
    let mut options = with_layout(6, Some(108 << 30));
    options.vision = MediaMode::Off;
    options.audio = MediaMode::Off;
    options.draft_ownership = Some(spec::DraftOwnership::None);
    options
}

#[test]
#[ignore = "requires CUTEAFD_KIMI_EXL3_SNAPSHOT; reads real headers only in a manifest-free process"]
fn mounted_release_plan_is_manifest_independent_and_serving() -> anyhow::Result<()> {
    let snapshot = std::env::var_os("CUTEAFD_KIMI_EXL3_SNAPSHOT").context("Kimi snapshot required")?;
    ensure!(std::env::var_os("CUTEAFD_PROGRAM_MANIFEST").is_none(), "run with no installed manifest environment");
    let input = testing::BudgetedPlanInput::open_with_families(std::path::Path::new(&snapshot), crate::FAMILIES)?;
    let checkpoint = input.checkpoint();
    let stem = format!("{TEXT}layers.1.block_sparse_moe.experts.0.w1");
    let members = checkpoint.tensors.iter().filter(|t| t.meta.name.starts_with(&format!("{stem}.")))
        .cloned().collect::<Vec<_>>();
    let mut operand = format::detect(format::group_by_stem(&members).values().next().context("real routed header")?)
        .map_err(|e| anyhow::anyhow!("{e:?}"))?;
    assert_eq!(operand.exl3_bits(), Some(2));
    assert_eq!(operand.logical, [3072, 3584]);
    let model = Model::open(checkpoint)?;
    model.accepts(&TensorRole::expert(Component::RoutedExpert, 1, 0), &stem, &mut operand)
        .map_err(anyhow::Error::msg)?;
    assert_eq!(model.experts(&operand).context("K2 package")?.package, PACKAGE);
    drop(model);
    let options = release_text_options();
    let report = input.plan(&options)?;
    assert_eq!(report.experts.as_ref().context("deployment expert package")?.package, PACKAGE);
    assert!(report.fits && report.placement_supported && report.wip_launchable(), "{:#?}", report.hints);
    assert!(report.executable(), "{:#?}", report.hints);
    let deployment_options = cuteafd_loader_plan::plan::deployment::DeploymentOptions { rtx_gpus: 2, speculator: "off".into(), ..Default::default() };
    let deployment = cuteafd_loader_plan::plan::deployment::DeploymentSpec::from_report(&report, &deployment_options);
    assert!(deployment.is_ok(), "{deployment:?}");
    Ok(())
}

#[test]
fn cache_geometry_preserves_actual_physical_owners_and_mla_copies() {
    use cuteafd_loader_placement::{placement::AttentionPlacement, serving_capacity::CacheOptions, serving_capacity::KvPlacement};
    let dir = snapshot(false);
    let checkpoint = Checkpoint::open(dir.path()).unwrap();
    let model = KIMI_K3.open(&checkpoint).unwrap();
    let single = model.cache_geometry(CacheOptions { coordinator_ranks: 1, ..Default::default() }).unwrap().unwrap();
    assert_eq!(single.ranks.len(), 1);
    assert_eq!(single.ranks[0].retained_mark_bytes, 2 * 224_686_080);
    assert_eq!(single.ranks[0].persistent_unit_bytes,
        (24 * 64 * CacheOptions::default().mla_kv.record_bytes()) as u64);
    assert!(model.cache_geometry(CacheOptions { coordinator_ranks: 3, ..Default::default() }).is_err());
    // Every MLA record, the K1 integer ones included (672/608/416/352 B against FP8's 656 B).
    for (attention, format) in [AttentionPlacement::Layers, AttentionPlacement::Heads].into_iter()
        .flat_map(|attention| <cuteafd_core::MlaKvLayout as cuteafd_core::PhysicalKvLayout>::ALL.iter()
            .map(move |&format| (attention, format))) {
        let cache = model.cache_geometry(CacheOptions { coordinator_ranks: 2, mla_kv: format,
            attention_placement: Some(attention), ..Default::default() }).unwrap().unwrap();
        assert_eq!(cache.placement, KvPlacement::PartitionedLayers);
        assert_eq!(cache.logical_unit_rows, 64);
        assert_eq!(cache.ranks.len(), 2);
        assert_eq!(cache.ranks[0].persistent_unit_bytes,
            (12 * 64 * format.record_bytes()) as u64 * if attention == AttentionPlacement::Heads { 2 } else { 1 });
        assert_eq!(cache.ranks[0], cache.ranks[1]);
        assert_eq!(cache.ranks[0].retained_mark_bytes, 224_686_080);
    }
    let context = model.cache_geometry(CacheOptions { coordinator_ranks: 2,
        attention_placement: Some(AttentionPlacement::Context), ..Default::default() }).unwrap().unwrap();
    let auto = model.cache_geometry(CacheOptions { coordinator_ranks: 2, ..Default::default() }).unwrap().unwrap();
    assert_eq!(auto, context);
    assert_eq!(context.placement, KvPlacement::PartitionedContext);
    assert_eq!(context.ranks[0].persistent_unit_bytes, single.ranks[0].persistent_unit_bytes / 2);
    assert_eq!(context.ranks[0], context.ranks[1]);
    for &format in <cuteafd_core::MlaKvLayout as cuteafd_core::PhysicalKvLayout>::ALL {
        let context = model.cache_geometry(CacheOptions { coordinator_ranks: 2, mla_kv: format,
            attention_placement: Some(AttentionPlacement::Context), ..Default::default() }).unwrap().unwrap();
        // Parity-owned pages: half of every logical unit on each rank.
        assert_eq!(context.ranks.iter().map(|rank| rank.persistent_unit_bytes).collect::<Vec<_>>(),
            vec![(24 * 64 * format.record_bytes() / 2) as u64; 2], "{format}");
    }
    assert!(model.cache_geometry(CacheOptions { coordinator_ranks: 1,
        attention_placement: Some(AttentionPlacement::Context), ..Default::default() }).is_err());
}

#[test]
fn core_k6_headers_charge_native_bytes_and_admit_native_operands() {
    let dir = tempfile::tempdir().unwrap();
    testing::write_kimi_core_snapshot(dir.path(), false);
    let checkpoint = Checkpoint::open(dir.path()).unwrap();
    let model = Model::open(&checkpoint).unwrap();
    assert_eq!(model.core.projections.len(), 926);
    assert!(model.native_serving_admission());
    assert!(!dir.path().join("quantize_config.json").exists());
    let source: u64 = model.core.projections.values().map(|p| p.source_bytes).sum();
    assert_eq!(source, 40_323_110_520);
    let kv_a = &model.core.projections[&format!("{TEXT}layers.3.self_attn.kv_a_proj_with_mqa")];
    assert_eq!(kv_a.shape, [576, 7168]);
    assert_eq!(kv_a.stored_outputs, 640);
    let original = snapshot(false);
    let bf16 = Model::open(&Checkpoint::open(original.path()).unwrap()).unwrap();
    let weights = |model: &Model, gpu: usize| {
        model.coordinator.split / 2 + model.coordinator.replicated - model.frontends[1 - gpu]
            + model.mla.iter().enumerate().filter(|(layer, _)| model.cfg.attention[*layer] == KimiAttention::Mla)
                .enumerate().filter(|(ordinal, _)| ordinal % 2 == gpu).map(|(_, (_, r))| r.split + r.replicated).sum::<u64>()
            + if gpu == 0 { model.bytes[&Component::Embedding] } else {
                model.core.projections.get("language_model.lm_head").map_or(model.bytes[&Component::LmHead],
                    |p| p.resident_bytes(1).unwrap()) }
    };
    let freed = [weights(&bf16, 0) - weights(&model, 0), weights(&bf16, 1) - weights(&model, 1)];
    assert_eq!(freed, [32_815_041_536, 34_282_705_920]);
    for (stem, projection) in &model.core.projections {
        let members = checkpoint.tensors.iter().filter(|t| format::split_stem(&t.meta.name).0 == stem)
            .cloned().collect::<Vec<_>>();
        let mut operand = format::detect(format::group_by_stem(&members).values().next().unwrap()).unwrap();
        assert_eq!(operand.exl3_bits(), Some(6));
        assert_eq!(operand.logical, [projection.stored_outputs, projection.shape[1]]);
        let role = KIMI_K3.classify(&model.spec, &format!("{stem}.trellis")).unwrap();
        model.accepts(&role, stem, &mut operand).unwrap();
    }
}

#[test]
fn core_index_only_native_inventory_reads_headers_and_admits_native_core() {
    let dir = tempfile::tempdir().unwrap();
    testing::write_kimi_core_snapshot(dir.path(), false);
    let checkpoint = Checkpoint::inventory(dir.path()).unwrap();
    assert!(checkpoint.tensors.is_empty());
    let model = Model::open(&checkpoint).unwrap();
    assert_eq!(model.core.projections.len(), 926);
    assert!(model.native_serving_admission());
    assert_eq!(model.core.projections.values().map(|p| p.source_bytes).sum::<u64>(), 40_323_110_520);
    model.core.validate_runtime_groups(&model.cfg).unwrap();
    let names = files::required_tensors_with_families(crate::FAMILIES, &checkpoint,
        files::ReadRole::Coordinator { local_experts: false, speculator: false }).unwrap();
    assert!(names.contains("language_model.lm_head.trellis"));
    assert!(!names.contains("language_model.lm_head.weight"));
    // Already-loaded core headers must not reopen a shard on the readiness path.
    let loaded = Checkpoint::open(dir.path()).unwrap();
    for shard in loaded.weight_map.values().collect::<std::collections::BTreeSet<_>>() {
        std::fs::remove_file(dir.path().join(shard)).unwrap();
    }
    assert_eq!(Model::open(&loaded).unwrap().core.projections.len(), 926);
}

#[test]
fn core_index_only_mixed_inventory_keeps_bf16_kda_and_opens_spark_role() {
    let dir = tempfile::tempdir().unwrap();
    let mut mixed = Vec::new();
    for tensor in tensors(false) {
        let native = tensor.0.starts_with("language_model.model.layers.1.block_sparse_moe.shared_experts.")
            || tensor.0.starts_with("language_model.model.layers.1.block_sparse_moe.routed_expert_")
                && !tensor.0.contains("routed_expert_norm");
        if native {
            let stem = tensor.0.strip_suffix(".weight").unwrap();
            mixed.extend(testing::exl3(stem, tensor.2[0], tensor.2[1], 6));
        } else { mixed.push(tensor); }
    }
    testing::write_snapshot(dir.path(), &config(), &mixed, None);
    let checkpoint = Checkpoint::inventory(dir.path()).unwrap();
    assert!(checkpoint.tensors.is_empty());
    let model = Model::open(&checkpoint).unwrap();
    assert_eq!(model.core.projections.len(), 5);
    model.core.validate_runtime_groups(&model.cfg).unwrap();
    assert!(model.core.get_weight("language_model.model.layers.1.self_attn.q_proj.weight").is_none());
    let role = files::ReadRole::Spark { rank: 0, world: 6 };
    let spark = files::open_role_with_families(crate::FAMILIES, dir.path(), role).unwrap();
    assert!(spark.tensors.iter().all(|tensor| tensor.meta.name.contains(".experts.")));
    assert!(!spark.tensors.is_empty());
    // Spark-only headers still discover core formats from the authoritative index.
    assert_eq!(Model::open(&spark).unwrap().core.projections.len(), 5);
}

#[test]
fn core_header_validation_rejects_wrong_bits_keep_list_and_duplicate_bf16() {
    let dir = tempfile::tempdir().unwrap();
    testing::write_kimi_core_snapshot(dir.path(), false);
    let checkpoint = Checkpoint::open(dir.path()).unwrap();
    for corruption in ["bits", "duplicate", "keep-list", "missing-scale", "shape", "codebook"] {
        let mut changed = Checkpoint::open(dir.path()).unwrap();
        let stem = format!("{TEXT}layers.0.self_attn.q_proj");
        let trellis = changed.tensors.iter_mut().find(|t| t.meta.name == format!("{stem}.trellis")).unwrap();
        match corruption {
            "bits" => { trellis.meta.shape[2] = 80; trellis.meta.byte_length = trellis.meta.byte_length / 6 * 5; }
            "duplicate" => {
                let mut tensor = checkpoint.tensors[0].clone();
                tensor.meta.name = format!("{stem}.weight");
                changed.weight_map.insert(tensor.meta.name.clone(), tensor.shard.clone());
                changed.tensors.push(tensor);
            }
            "keep-list" => {
                for tensor in &mut changed.tensors {
                    if tensor.meta.name.starts_with(&format!("{stem}.")) {
                        tensor.meta.name = tensor.meta.name.replace("self_attn.q_proj", "self_attn.f_a_proj");
                    }
                }
            }
            "missing-scale" => changed.tensors.retain(|t| t.meta.name != format!("{stem}.svh")),
            "shape" => trellis.meta.shape[0] -= 1,
            "codebook" => {
                let mut marker = changed.tensors.iter().find(|t| t.meta.name == format!("{stem}.mcg")).unwrap().clone();
                marker.meta.name = format!("{stem}.mul1");
                changed.tensors.push(marker);
            }
            _ => unreachable!(),
        }
        assert!(Model::open(&changed).is_err(), "accepted {corruption}");
    }
}

#[test]
fn header_native_k4_k6_k8_core_is_admitted_by_default() -> Result<()> {
    let dir=tempfile::tempdir()?;
    testing::write_kimi_core_snapshot(dir.path(),false);
    for bits in [4, 6, 8] {
    let mut checkpoint=Checkpoint::open(dir.path())?;
    for tensor in &mut checkpoint.tensors {
        if tensor.meta.name.ends_with(".trellis") && !tensor.meta.name.contains(".experts.") {
            tensor.meta.shape[2] = 16 * bits;
            tensor.meta.byte_length = tensor.meta.byte_length / 6 * bits as u64;
        }
    }
    let mut model=Model::open(&checkpoint)?;
    model.configure().map_err(anyhow::Error::msg)?;
    assert!(model.native_serving_admission());
    assert_eq!(KIMI_K3.runtime(), cuteafd_loader_plan::plan::RuntimeStatus::Serving);
    assert!(model.core.projections.values().all(|p| p.bits == bits));
    for (stem,projection) in &model.core.projections {
        let members=checkpoint.tensors.iter().filter(|t|format::split_stem(&t.meta.name).0==stem)
            .cloned().collect::<Vec<_>>();
        let mut operand=format::detect(format::group_by_stem(&members).values().next().unwrap())
            .map_err(|error|anyhow::anyhow!("{error:?}"))?;
        let role=KIMI_K3.classify(&model.spec,&format!("{stem}.trellis")).unwrap();
        model.accepts(&role,stem,&mut operand).map_err(anyhow::Error::msg)?;
        assert_eq!(operand.logical,[projection.stored_outputs,projection.shape[1]]);
    }
    }
    Ok(())
}

#[test]
fn automatic_context_uses_model_maximum_for_every_core() -> Result<()> {
    let k6 = tempfile::tempdir()?;
    testing::write_kimi_core_snapshot(k6.path(), false);
    let bf16 = snapshot(false);
    for dir in [k6.path(), bf16.path()] {
        let checkpoint = Checkpoint::open(dir)?;
        let expected = Model::open(&checkpoint)?.cfg.max_position;
        // The planner's unset context selects the same extent; an explicit one wins.
        let report = cuteafd_loader_plan::plan::testing::plan_with_families(dir, &PlanOptions { placement: ExpertPlacement::Sparks { ranks: 6 },
            layout: Some(plan::layout::LayoutOptions { host_memory: Some(crate::plan::testing::SimulatedHost::raptor().host_ram), rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; 2], ..Default::default() }), ..Default::default() }, crate::FAMILIES)?;
        let notes = report.memory_layout.as_ref().map(|m| m.notes.join("\n")).unwrap_or_default();
        assert!(notes.contains(&format!("Kimi API max context: {expected} tokens")), "{notes}");
        let explicit = cuteafd_loader_plan::plan::testing::plan_with_families(dir, &PlanOptions { placement: ExpertPlacement::Sparks { ranks: 6 },
            layout: Some(plan::layout::LayoutOptions { host_memory: Some(crate::plan::testing::SimulatedHost::raptor().host_ram), rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; 2], context_tokens: 262_144, ..Default::default() }),
            ..Default::default() }, crate::FAMILIES)?;
        let notes = explicit.memory_layout.as_ref().map(|m| m.notes.join("\n")).unwrap_or_default();
        assert!(notes.contains("Kimi API max context: 262144 tokens"), "{notes}");
    }
    Ok(())
}

fn add_k6_program_inventory(model: &Model, manifest: &mut Value) {
    use crate::families::kimi_k3::core::CoreSplit;
    let mut policies = std::collections::BTreeMap::new();
    for p in model.core.projections.values() {
        for world in [1, 2] {
            let (mut n, mut k) = (p.stored_outputs, p.shape[1]);
            let side = if world == 1 || p.split != CoreSplit::Input { 1 } else { 2 };
            if world == 2 && p.split != CoreSplit::Whole {
                if side == 1 { n /= 2; } else { k /= 2; }
            }
            let book = p.codebook.marker();
            policies.insert((k, n, side, book), serde_json::json!({"input_features":k,
                "output_features":n,"sharded_side":side,"codebook":book}));
        }
    }
    manifest["families"] = serde_json::json!({"dense_trellis_k6":{"abi_version":1,
        "row_policies":policies.into_values().collect::<Vec<_>>()}});
    for heads in [48, 96] {
        for capacity in [64, 4096] {
            manifest["programs"].as_array_mut().unwrap().push(
                serde_json::json!({"name":format!("kda_core_h{heads}_m{capacity}"),"scratch_bytes_at_capacity":{"scratch":256}}));
            for op in ["query", "gate_output"] {
                manifest["programs"].as_array_mut().unwrap().push(
                    serde_json::json!({"name":format!("mla_{op}_h{heads}_m{capacity}"),"scratch_bytes_at_capacity":{}}));
            }
        }
    }
    for stride in [576, 640] { for cache in ["", "_fp8"] {
        manifest["programs"].as_array_mut().unwrap().push(serde_json::json!({
            "name":format!("mla_rank_norm_kv{stride}{cache}_m4096"),"scratch_bytes_at_capacity":{"scratch":256}}));
    }}
}

fn k6_max_context_plan_charges_parity_pool_and_each_shared_allocation(
    input: &testing::BudgetedPlanInput, model: &Model) -> Result<()> {
    use cuteafd_loader_placement::{placement::AttentionPlacement, placement::LayerMode};
    use crate::{families::kimi_k3::context, families::kimi_k3::context::ContextLayout, families::kimi_k3::core::CoreSplit};
    use cuteafd_core::{memory_layout::{Category, DeviceKind}};
    use cuteafd_core::MlaKvLayout;
    let package = tempfile::tempdir()?;
    let path = installed_inventory(package.path(), false);
    let mut manifest: Value = serde_json::from_slice(&std::fs::read(&path)?)?;
    context::add_manifest_programs(&mut manifest);
    add_k6_program_inventory(model, &mut manifest);
    std::fs::write(&path, manifest.to_string())?;
    let mut options = with_layout(6, Some(110 << 30));
    let layout = options.layout.as_mut().unwrap();
    layout.workspace_manifest = Some(path);
    layout.context_tokens = 262_144;
    layout.pool_tokens = Some(2_097_152);
    layout.target_pool_tokens = Some(2_097_152);
    layout.mla_kv = MlaKvLayout::Fp8;
    layout.prefix_slots = Some(1);
    options.attention_placement = None;
    let auto = input.plan(&options)?;
    assert_eq!(auto.attention_placement, AttentionPlacement::Context);
    options.attention_placement = Some(AttentionPlacement::Layers);
    let layers = input.plan(&options)?;
    assert_eq!(layers.attention_placement, AttentionPlacement::Layers);
    options.attention_placement = Some(AttentionPlacement::Context);
    let report = input.plan(&options)?;
    let placed = report.solver_placement.as_ref().unwrap_or_else(|| panic!("{:?}", report.hints));
    assert_eq!(report.attention_placement, AttentionPlacement::Context);
    assert_eq!(report.memory_layout, auto.memory_layout);
    assert_eq!(report.solver_placement, auto.solver_placement);
    assert_eq!(placed.pool_tokens, layers.solver_placement.as_ref().unwrap().pool_tokens);
    assert_eq!(placed.pool_tokens, 2_097_152);
    assert!(placed.onboard_layers > 0);
    for (layer, assignment) in placed.layers.iter().enumerate() {
        assert_eq!(assignment.mode, if model.cfg.attention[layer] == KimiAttention::Mla {
            LayerMode::ContextSplit } else { LayerMode::HeadSplit });
    }
    let expected = ContextLayout::from_manifest(&manifest, MlaKvLayout::Fp8, 262_144,
        report.prefill_unit_rows.unwrap() as usize, report.prefill_waves.unwrap() as usize)?.buffers();
    let demands = expected.demands()?;
    let memory = report.memory_layout.as_ref().unwrap();
    for device in memory.devices.iter().filter(|d| d.kind == DeviceKind::Rtx) {
        for demand in demands.iter().filter(|d| u32::from(d.gpu) == device.index) {
            assert_eq!(device.items.iter().filter(|i| i.group == demand.group).map(|i| i.bytes).sum::<u64>(), demand.bytes);
        }
        let kv = device.items.iter().filter(|i| i.category == Category::Kv && i.group == "records")
            .map(|i| i.bytes).sum::<u64>();
        assert_eq!(kv, placed.pool_tokens * model.cfg.mla_layers() as u64 * MlaKvLayout::Fp8.record_bytes() as u64 / 2);
    }
    assert!(memory.notes.iter().any(|n| n.contains("configured 262144 tokens = 343932928 B")
        && n.contains("compiled cap 1048576 tokens = 1375731712 B")), "{:?}", memory.notes);
    Ok(())
}

#[test]
fn k31_native_indexer_headers_are_required_and_never_core_quantized() -> Result<()> {
    use crate::{families::kimi_k3::config::tests::k31_config, families::kimi_k3::config::KimiK3Config, families::kimi_k3::weight_layout::LayerLayout};
    let dir = snapshot(false);
    let cfg = k31_config();
    std::fs::write(dir.path().join("config.json"), cfg.to_string())?;
    let path = dir.path().join("model.safetensors.index.json");
    let mut index: Value = serde_json::from_slice(&std::fs::read(&path)?)?;
    let parsed = KimiK3Config::from_hf(&cfg)?;
    let mut headers = Vec::new();
    for (layer, kind) in parsed.attention.iter().enumerate() {
        if *kind != KimiAttention::Mla { continue; }
        let root = format!("language_model.model.layers.{layer}.self_attn.indexer");
        for (leaf,shape) in [("wq_b.weight",vec![4096,1536]),("wk.weight",vec![128,7168]),
            ("weights_proj.weight",vec![32,7168]),("k_norm.weight",vec![128]),("k_norm.bias",vec![128])] {
            let name = format!("{root}.{leaf}");
            index["weight_map"][&name] = serde_json::json!("indexers.safetensors");
            headers.push(t(name, "BF16", &shape));
        }
    }
    testing::write_safetensors(&dir.path().join("indexers.safetensors"), &headers);
    std::fs::write(&path,index.to_string())?;
    let checkpoint = Checkpoint::open(dir.path())?;
    assert!(KIMI_K3.detect(&checkpoint));
    let model = Model::open(&checkpoint)?;
    assert!(model.native_serving_admission());
    assert_eq!(model.spec.layers.iter().filter(|layer| matches!(layer.attention, AttentionKind::MlaDsa { indexer: true })).count(), 24);
    assert!(model.core.projections.is_empty());
    let index_bytes = 24 * (4096*1536 + 128*7168 + 32*7168 + 2*128) * 2;
    assert_eq!(model.bytes.get(&Component::Indexer), Some(&(index_bytes as u64)));
    assert_eq!(model.mla[3].replicated - 30_281_728, (index_bytes / 24) as u64);

    let base = KimiK3Config::from_hf(&config())?;
    for mode in [cuteafd_loader_placement::placement::LayerMode::HeadSplit, cuteafd_loader_placement::placement::LayerMode::ContextSplit] {
        let layouts = LayerLayout::pair(&parsed, 3, mode)?;
        let original = LayerLayout::pair(&base, 3, mode)?;
        let bytes = (4096*1536 + 128*7168 + 32*7168 + 2*128)*2;
        for rank in 0..2 {
            assert_eq!(layouts[rank].bytes()? - original[rank].bytes()?, bytes);
            let arena = cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new("indexer fixture",
                layouts[rank].arena_tensors("layers.3")?)?;
            assert!(arena.view("layers.3.mla.indexer.q").is_some());
        }
    }
    let options = cuteafd_loader_placement::serving_capacity::CacheOptions {
        coordinator_ranks: 2, attention_placement: Some(cuteafd_loader_placement::placement::AttentionPlacement::Context),
        mla_kv: cuteafd_core::MlaKvLayout::Bf16, ..Default::default() };
    let cache = model.cache_geometry(options)?.unwrap();
    for rank in &cache.ranks { assert_eq!(rank.persistent_unit_bytes, (24*64*(576*2+128+4)/2) as u64); }
    assert_eq!(cache.ranks.iter().map(|rank| rank.persistent_unit_bytes).sum::<u64>(),
        (24 * 64 * (576 * 2 + 128 + 4)) as u64, "host snapshot stores each parity half once");
    headers.pop();
    testing::write_safetensors(&dir.path().join("indexers.safetensors"), &headers);
    assert!(Checkpoint::open(dir.path()).is_err());
    Ok(())
}

fn installed_k31_mc_snapshot() -> Result<std::path::PathBuf> {
    let hf = std::path::PathBuf::from(std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_HF_HOME")
        .context("Kimi installed check requires CUTEAFD_DEPLOYMENT_TEST_HF_HOME")?);
    Ok(cuteafd_loader_io::model_cache_dir(&hf, "wrldsuksgo2mars/Kimi-K3.1-Pro-EXL3-K2-MC")
        .join("snapshots/1455b31b0acc53f36df916864fb541d9f536b3f8"))
}

#[test]
#[ignore = "requires the published Kimi K3.1 MC checkpoint headers"]
fn installed_k31_mc_spark_role_classifies_every_core_view() -> Result<()> {
    use cuteafd_loader_placement::{plan::checkpoint::CheckpointView, plan::checkpoint::CoreView};
    use cuteafd_loader_plan::{plan::files, plan::files::ReadRole};
    let snapshot = installed_k31_mc_snapshot()?;
    let role = ReadRole::Spark { rank: 0, world: 6 };
    let mut original = None;
    for mode in [CoreView::Original, CoreView::K6Compact, CoreView::K8Compact, CoreView::Fp8Compact] {
        let view = CheckpointView::select(&snapshot, mode)?;
        let inventory = Checkpoint::inventory_view(&view)?;
        let names = files::required_tensors_with_families(crate::FAMILIES, &inventory, role).with_context(|| format!("{mode} Spark metadata classifier"))?;
        assert!(!names.is_empty());
        assert!(names.iter().all(|name| name.contains(".block_sparse_moe.experts.")));
        if let Some(original) = &original { assert!(original == &names, "{mode} changed Spark payloads"); }
        else { original = Some(names); }
        let worker = files::open_role_view_with_families(crate::FAMILIES, &view, role).with_context(|| format!("{mode} Spark role headers"))?;
        assert!(worker.tensors.iter().all(|tensor| tensor.meta.name.contains(".block_sparse_moe.experts.")));
        assert_eq!(cuteafd_loader_plan::plan::expert_catalog::checkpoint_spark_recipe_with_family(&worker, crate::FAMILIES[0], 6, &[1])?,
            cuteafd_loader_placement::plan::experts_core::spark_recipe(super::PACKAGE, 3072, 6)?);
    }
    Ok(())
}

#[test]
#[ignore = "requires the published Kimi K3.1 MC and candidate FP8 placement inputs"]
fn installed_k31_fp8_compact_exports_cover_tp1_and_tp2() -> Result<()> {
    use cuteafd_loader_placement::{plan::checkpoint::CheckpointView, plan::checkpoint::CoreView};
    use cuteafd_loader_placement::placement::inventory::ProgramsManifest;
    use crate::{families::kimi_k3::weight_layout::coordinator_arena, families::kimi_k3::weight_layout::GlobalLayout, families::kimi_k3::weight_layout::LayerLayout};
    use cuteafd_loader_placement::{placement::FfnMode, placement::LayerMode};
    let snapshot = installed_k31_mc_snapshot()?;
    let path = std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS")
        .context("Kimi FP8 check requires CUTEAFD_DEPLOYMENT_TEST_PROGRAMS")?;
    let package: Value = serde_json::from_slice(&std::fs::read(path)?)?;
    let programs = ProgramsManifest::from_manifest(&package)?;
    let view = CheckpointView::select(&snapshot, CoreView::Fp8Compact)?;
    let checkpoint = Checkpoint::open_view(&view)?;
    let model = Model::open(&checkpoint)?;
    let cfg = model.cfg();
    let compact = &model.core;
    assert_eq!(view.fp8_tensors().len(), 926);
    assert_eq!(compact.native.len(), view.fp8_tensors().len());
    assert!(compact.projections.is_empty());
    assert!(compact.native.keys().all(|stem| !stem.contains(".indexer.") && !stem.contains(".mlp.")));
    for ranks in [1, 2] {
        for unit in [64, 2752] { compact.native_programs(unit, 64, ranks, Some(&programs))?; }
        let globals = GlobalLayout::ranks_with_core(cfg, compact, ranks)?;
        let mode = if ranks == 1 { LayerMode::Whole { gpu: 0, ffn: FfnMode::Owner } }
            else { LayerMode::HeadSplit };
        let layers = (0..cfg.layers).map(|layer| LayerLayout::ranks_with_core(cfg, layer, mode, compact, ranks))
            .collect::<Result<Vec<_>>>()?;
        for (rank, global) in globals.iter().enumerate() {
            let bodies = layers.iter().map(|layer| &layer[rank]).collect::<Vec<_>>();
            let arena = coordinator_arena(rank, global, &bodies)?;
            assert_eq!(arena.view("global.head.values").is_some(), rank == ranks - 1);
            assert_eq!(arena.view("global.head.scales").is_some(), rank == ranks - 1);
            assert!(arena.view("global.head").is_none());
            assert!(bodies[0].operands.contains_key("ffn.gate_up"));
            assert!(bodies[1].native.contains_key("ffn.down"));
            let mla = cfg.attention.iter().position(|&kind| kind == KimiAttention::Mla).unwrap();
            assert_eq!(bodies[mla].native["mla.kv_a"].shape, [640, cfg.hidden]);
            assert!(bodies[mla].operands.contains_key("mla.indexer.kw"));
            assert_eq!(bodies[1].allocation_extents(None)?.iter().sum::<u64>(), bodies[1].bytes()? as u64);
        }
    }
    Ok(())
}

fn k31_complete_snapshot(k6: bool) -> Result<tempfile::TempDir> {
    use crate::families::kimi_k3::config::KimiK3Config;
    let dir = if k6 {
        let root = tempfile::tempdir()?;
        testing::write_kimi_core_snapshot(root.path(), true);
        root
    } else { snapshot(true) };
    let mut cfg = testing::kimi_k3_config();
    cfg["model_type"] = serde_json::json!("kimi_k31");
    cfg["architectures"] = serde_json::json!(["KimiK31ForConditionalGeneration"]);
    cfg["text_config"]["dsa_config"] = serde_json::json!({
        "dsa_layers": cfg["text_config"]["linear_attn_config"]["full_attn_layers"],
        "index_num_heads": 32, "index_head_dim": 128, "index_topk": 2048,
        "index_rope_dim": 0, "index_k_norm_type": "layernorm",
        "index_topk_freq": 1, "index_skip_topk_offset": 1,
    });
    std::fs::write(dir.path().join("config.json"), cfg.to_string())?;
    let path = dir.path().join("model.safetensors.index.json");
    let mut index: Value = serde_json::from_slice(&std::fs::read(&path)?)?;
    let parsed = KimiK3Config::from_hf(&cfg)?;
    let mut headers = Vec::new();
    for (layer, kind) in parsed.attention.iter().enumerate() {
        if *kind != KimiAttention::Mla { continue; }
        let root = format!("language_model.model.layers.{layer}.self_attn.indexer");
        for (leaf, shape) in [("wq_b.weight", vec![4096, 1536]), ("wk.weight", vec![128, 7168]),
            ("weights_proj.weight", vec![32, 7168]), ("k_norm.weight", vec![128]), ("k_norm.bias", vec![128])] {
            let name = format!("{root}.{leaf}");
            index["weight_map"][&name] = serde_json::json!("indexers.safetensors");
            headers.push(t(name, "BF16", &shape));
        }
    }
    testing::write_safetensors(&dir.path().join("indexers.safetensors"), &headers);
    std::fs::write(&path, index.to_string())?;

    Ok(dir)
}

#[test]
fn k31_bf16_header_plan_charges_index_records_once() -> Result<()> {
    let dir = k31_complete_snapshot(false)?;
    let input = testing::BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
    let options = with_layout(6, Some(115 << 30));
    let report = input.plan(&options)?;
    assert!(report.native_serving_admitted);
    assert_eq!(report.runtime, Some(cuteafd_loader_plan::plan::RuntimeStatus::Serving));
    check_k31_index_records(&report)?;

    check_k31_spark_cap(&input, release_text_options())
}

#[test]
#[ignore = "requires published Kimi K3.1 MC headers and CUTEAFD_DEPLOYMENT_TEST_PROGRAMS"]
fn installed_k31_original_spark_cap() -> Result<()> {
    let input = testing::BudgetedPlanInput::open_with_families(&installed_k31_mc_snapshot()?, crate::FAMILIES)?;
    let mut options = release_text_options();
    options.layout.as_mut().unwrap().workspace_manifest = Some(std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS")
        .context("Kimi installed check requires CUTEAFD_DEPLOYMENT_TEST_PROGRAMS")?.into());
    check_k31_spark_cap(&input, options)
}

fn check_k31_spark_cap(input: &testing::BudgetedPlanInput, mut options: PlanOptions) -> Result<()> {
    // Four RTX layers leave too many routed weights on each Spark at this cap.
    // Auto onboarding must move enough layers without relaxing the worker budget.
    let auto = input.plan(&options)?;
    let placed = auto.solver_placement.as_ref().unwrap_or_else(|| panic!("{:?}", auto.hints));
    assert!(auto.fits && placed.onboard_layers >= 5, "{:?}", auto.hints);
    let sparks = device(auto.memory_layout.as_ref().unwrap(), cuteafd_core::memory_layout::DeviceKind::Spark);
    assert_eq!(sparks.len(), 6);
    for spark in sparks {
        assert_eq!(spark.worker_budget_bytes, 108 << 30);
        assert!(spark.used_bytes() <= spark.worker_budget_bytes);
    }
    options.layout.as_mut().unwrap().onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(4));
    let pinned = input.plan(&options)?;
    assert!(!pinned.fits);
    assert!(pinned.hints.iter().any(|hint| hint.what.contains("memory budget 'spark0' during checkpoint loading")
        && hint.what.contains("115964116992 bytes available")), "{:?}", pinned.hints);
    Ok(())
}

fn check_k31_index_records(report: &plan::PlanReport) -> Result<()> {
    use cuteafd_core::memory_layout::{Category, DeviceKind};
    let placed = report.solver_placement.as_ref().unwrap_or_else(|| panic!("{:?}", report.hints));
    let memory = report.memory_layout.as_ref().unwrap();
    for dev in memory.devices.iter().filter(|d| d.kind == DeviceKind::Rtx) {
        let index_items: Vec<_> = dev.items.iter()
            .filter(|i| i.category == Category::Kv && i.group == "index records")
            .collect();
        assert_eq!(index_items.len(), 1, "index records must be charged once per rank: {:?}", dev.items);
        assert!(index_items[0].bytes > 0);
    }
    assert!(placed.pool_tokens > 0);

    Ok(())
}

#[test]
fn k31_qualified_cores_charge_index_records_once_and_unlock_serve() -> Result<()> {
    let k6_dir = k31_complete_snapshot(true)?;
    let package = tempfile::tempdir()?;
    let programs_path = installed_inventory(package.path(), false);
    let mut manifest: Value = serde_json::from_slice(&std::fs::read(&programs_path)?)?;
    let k6_input = testing::BudgetedPlanInput::open_with_families(k6_dir.path(), crate::FAMILIES)?;
    let compact = Model::open(k6_input.checkpoint())?;
    add_k6_program_inventory(&compact, &mut manifest);
    let split_programs = manifest["programs"].as_array().unwrap().iter().filter_map(|program| {
        let name = program["name"].as_str()?;
        name.starts_with("mla_rank_norm_").then(|| {
            let mut program = program.clone();
            program["name"] = serde_json::json!(format!("kimik31_{name}"));
            program
        })
    }).collect::<Vec<_>>();
    manifest["programs"].as_array_mut().unwrap().extend(split_programs);
    for rows in [64usize, 4096] {
        let mode = if rows == 64 { "decode" } else { "prefill" };
        for (name, bytes) in [
            (format!("kimik31_kda_m{rows}"), if rows == 64 { 8_673_280 } else { 629_464_064 }),
            (format!("kimik31_index_producer_m{rows}"), rows * 8512),
            (format!("kimik31_index_topk_{mode}_m{rows}"), rows * 256),
            (format!("kimik31_scored_index_topk_{mode}_m{rows}"), rows * 256),
        ] {
            manifest["programs"].as_array_mut().unwrap().push(serde_json::json!({"name":name,
                "capacity_rows":rows,"scratch_bytes_at_capacity":{"scratch":bytes}}));
        }
        for (suffix, heads) in [("", 48), ("_h96", 96)] {
            for cache in ["", "_fp8"] {
                manifest["programs"].as_array_mut().unwrap().push(serde_json::json!({
                    "name":format!("kimik31_sparse_mla{suffix}{cache}_m{rows}"),"capacity_rows":rows,
                    "scratch_bytes_at_capacity":{"scratch":cuteafd_ffi::KimiSparseMla::scratch_bytes_for(rows, heads, false)?}}));
            }
            manifest["programs"].as_array_mut().unwrap().push(serde_json::json!({
                "name":format!("kimik31_mla_output{suffix}_m{rows}"),"capacity_rows":rows,
                "scratch_bytes_at_capacity":{"scratch":cuteafd_ffi::KimiMlaProjection::scratch_bytes_for(rows, heads)?[1]}}));
        }
        for cache in ["", "_fp8"] { for begin in [0, 48] {
            manifest["programs"].as_array_mut().unwrap().push(serde_json::json!({
                "name":format!("kimik31_sparse_mla_partial{cache}_h{begin}_m{rows}"),"capacity_rows":rows,
                "scratch_bytes_at_capacity":{"scratch":cuteafd_ffi::KimiSparseMla::scratch_bytes_for(rows, 96, true)?}}));
        }}
    }
    for program in manifest["programs"].as_array_mut().unwrap() {
        let name = program["name"].as_str().unwrap_or("").to_owned();
        if name.starts_with("kimik31_index_producer_") {
            program["geometry"]["sparse_mla_row_chunk_size"] = serde_json::json!(64);
        }
        if name.starts_with("kimik3_mla_stock_query_h") {
            let rows = name.rsplit_once("_m").unwrap().1.parse::<usize>()?;
            let heads = if name.contains("_h96_") {96} else {48};
            program["capacity_rows"] = serde_json::json!(rows);
            program["scratch_bytes_at_capacity"]["scratch"] = serde_json::json!(
                cuteafd_ffi::KimiMlaProjection::scratch_bytes_for(rows, heads)?[0]);
        }
        if name.starts_with("kimik31_sparse_mla") {
            let heads = if name.contains("_h96_") || name.contains("_partial") { 96 } else { 48 };
            program["geometry"]["row_chunk_size"] = serde_json::json!(64);
            program["scratch_bytes_at_capacity"]["scratch"] = serde_json::json!(
                cuteafd_ffi::KimiSparseMla::scratch_bytes_for(64, heads, name.contains("_partial"))?);
        }
    }
    std::fs::write(&programs_path, manifest.to_string())?;
    let mut options = with_layout(6, Some(115 << 30));
    options.layout.as_mut().unwrap().workspace_manifest = Some(programs_path);
    options.attention_placement = Some(cuteafd_loader_placement::placement::AttentionPlacement::Layers);
    options.vision = MediaMode::Off;
    let k6_report = k6_input.plan(&options)?;
    assert!(k6_report.placement_supported, "{:?}", k6_report.hints);
    assert!(k6_report.memory_layout.as_ref().is_some_and(|memory| memory.pool_tokens > 0));
    assert!(k6_report.fits);
    assert_eq!(k6_report.runtime, Some(cuteafd_loader_plan::plan::RuntimeStatus::Serving));
    assert!(k6_report.wip_launchable());
    check_k31_index_records(&k6_report)?;
    Ok(())
}

#[test]
fn kimi_decode_graphs_on_matches_default_and_off_matches_zero_reserve_plan() {
    const CHILD: &str = "CUTEAFD_TEST_KIMI_DECODE_GRAPHS_CHILD";
    if let Ok(mode) = std::env::var(CHILD) {
        let dir = snapshot(true);
        let manifest = installed_inventory(dir.path(), false);
        let input = testing::BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
        // The unoverridden on/off arms share one checkpoint inventory;
        // a separate process still isolates the explicit environment override.
        for mode in if mode == "on_off" { vec!["on", "off"] } else { vec![mode.as_str()] } {
            let mut options = with_layout(6, None);
            options.layout.as_mut().unwrap().workspace_manifest = Some(manifest.clone());
            options.layout.as_mut().unwrap().decode_graphs = mode != "off";
            let report = input.plan(&options).unwrap();
            assert!(report.placement_supported, "{:?}", report.hints);
            let memory = report.memory_layout.unwrap();
            let reserves: Vec<u64> = memory.devices.iter()
                .filter(|d| d.kind == cuteafd_core::memory_layout::DeviceKind::Rtx)
                .map(|d| d.items.iter().filter(|i| i.group.starts_with("graph reserve")).map(|i| i.bytes).sum())
                .collect();
            if mode == "on" {
                let expected: Vec<u64> = crate::families::kimi_k3::allocation::graph_reserve_policies(
                    crate::serving_capacity::kimi_prewarm::KimiCoreFormat::Bf16, 2, true).unwrap()
                    .into_iter().map(|p| p.bytes).collect();
                assert_eq!(reserves, expected);
                assert!(reserves.iter().all(|&b| b > 0));
            } else {
                assert_eq!(reserves, vec![0, 0]);
            }
            println!("LAYOUT_{mode}={}", serde_json::to_string(&memory).unwrap());
        }
        return;
    }
    let run = |mode: &str, reserve_env: Option<&str>| {
        let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
        cmd.args(["plan::families::kimi::tests::kimi_decode_graphs_on_matches_default_and_off_matches_zero_reserve_plan", "--exact", "--nocapture"])
            .args(["--format", "terse"])
            .env(CHILD, mode)
            .env_remove("CUTEAFD_GPU_GRAPH_RESERVE")
            .env_remove("CUTEAFD_GPU_GRAPH_RESERVE_EXTRA")
            .env_remove("CUTEAFD_GPU_GRAPH_RESERVE_EXTRA_CAP");
        if let Some(value) = reserve_env { cmd.env("CUTEAFD_GPU_GRAPH_RESERVE", value); }
        let out = cmd.output().unwrap();
        assert!(out.status.success(), "{mode} failed: {}", String::from_utf8_lossy(&out.stderr));
        let output = String::from_utf8(out.stdout).unwrap();
        let layouts = output.lines().filter_map(|line| line.strip_prefix("LAYOUT_")
            .and_then(|line| line.split_once('='))).map(|(mode, layout)| (mode.to_owned(), layout.to_owned()))
            .collect::<std::collections::BTreeMap<_, _>>();
        layouts
    };
    let mut unoverridden = run("on_off", None);
    let on_layout = unoverridden.remove("on").expect("child on layout");
    let off_layout = unoverridden.remove("off").expect("child off layout");
    let zero_reserve_layout = run("zero_reserve", Some("0")).remove("zero_reserve").expect("child zero-reserve layout");
    assert_ne!(on_layout, off_layout);
    assert_eq!(off_layout, zero_reserve_layout, "Kimi K3 decode_graphs=off must match GPU_GRAPH_RESERVE=0 plan");
}


fn plain_k3_views_and_installed_planner_charge_match_option_b_split_contract(
    plain: &std::path::Path, split: &std::path::Path, plain_input: &testing::BudgetedPlanInput,
    split_input: &testing::BudgetedPlanInput, split_model: &Model) -> Result<()> {
    use crate::families::kimi_k3::allocation::CODE_OWNER;
    use cuteafd_loader_placement::{placement::AttentionPlacement, placement::OnboardSetting};
    use cuteafd_loader_placement::{plan::checkpoint::CheckpointView, plan::checkpoint::CoreView};
    use cuteafd_core::{memory_layout::DeviceKind, MlaKvLayout};
    const MIB: u64 = 1 << 20;

    let path = cuteafd_core::paths::placement_inputs_manifest().context("CuteAFD builds root unavailable")?;

    // Both plain K3 original and plain K3 Core-K6 open with CoreView::Original and refuse explicit
    // compact views; only Core-K6 carries split core projections.
    let plain_view = CheckpointView::select(plain, CoreView::Original)?;
    let split_view = CheckpointView::select(split, CoreView::Original)?;
    let plain_model = Model::open(plain_input.checkpoint())?;
    for (label, dir, view, model, expected_split) in [
        ("K3 original", plain, &plain_view, &plain_model, false),
        ("K3 Core-K6", split, &split_view, split_model, true),
    ] {
        assert_eq!(crate::families::kimi_k3::core::CoreInventory::view_has_split_core(view)?, expected_split, "{label}");
        assert_eq!(model.core.has_split_core(), expected_split, "{label}");
        for compact in [CoreView::K6Compact, CoreView::K8Compact, CoreView::Fp8Compact] {
            assert!(CheckpointView::select(dir, compact).is_err(),
                "{label} must refuse explicit {compact} on a plain checkpoint");
        }
    }

    drop(plain_model);

    let dflash_dir = tempfile::tempdir()?;
    std::fs::write(dflash_dir.path().join("config.json"), serde_json::json!({
        "architectures": ["DFlash2DraftModel"],
        "hidden_size": 7168, "intermediate_size": 14336,
        "num_hidden_layers": 5, "num_attention_heads": 64, "num_key_value_heads": 64,
        "q_lora_rank": 1536, "kv_lora_rank": 512, "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64, "v_head_dim": 128, "rms_norm_eps": 1e-5,
        "vocab_size": 163840, "draft_vocab_size": 163840, "max_position_embeddings": 1048576,
        "num_target_layers": 93,
        "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
        "sliding_window": 4096, "use_sliding_window": true, "is_causal": false,
        "mla_use_output_gate": false, "attention_bias": false, "hidden_act": "silu", "fc_norm": false,
        "rope_parameters": {
            "rope_type": "yarn", "rope_theta": 50000.0, "factor": 32.0,
            "original_max_position_embeddings": 32768, "beta_fast": 32, "beta_slow": 1,
            "mscale": 1.0, "mscale_all_dim": 1.0
        },
        "dflash_config": {
            "attention_mode": "mla", "block_size": 8, "conv_kernel_size": 2, "conv_group_size": 16,
            "selector_rank": 256, "selector_top_k": 16, "target_layer_ids": [0, 1], "mask_token_id": 163592
        }
    }).to_string())?;

    let code_bytes = |input: &testing::BudgetedPlanInput, mla_kv: MlaKvLayout, draft: Option<&std::path::Path>,
                      draft_kv: MlaKvLayout| -> Result<Vec<u64>> {
        let mut options = with_layout(6, Some(192 << 30));
        options.attention_placement = Some(AttentionPlacement::Context);
        let layout = options.layout.as_mut().unwrap();
        layout.pool_tokens = Some(262_144);
        // With the host tier off, two KDA-only marks fit exactly. Even one
        // draft window per mark must reduce the retained count to one.
        const KDA: u64 = 449_372_160;
        layout.prefix_slots = None;
        layout.host_cache_bytes = Some(0);
        layout.mimo_prefix_entries = 20;
        layout.mimo_prefix_mark_bytes = 2 * KDA;
        layout.workspace_manifest = Some(path.clone());
        layout.mla_kv = mla_kv;
        layout.kimi_drafter_snapshot = draft.map(std::path::Path::to_path_buf);
        layout.kimi_mla_draft_kv = draft_kv;
        layout.context_tokens = 262_144;
        layout.onboard = Some(OnboardSetting::Layers(0));
        let report = input.plan(&options)?;
        assert!(report.solver_placement.is_some(), "{:?}", report.hints);
        let memory = report.memory_layout.as_ref().context("memory layout")?;
        let reserved = device(memory, DeviceKind::Rtx).into_iter()
            .map(|gpu| category(gpu, cuteafd_core::memory_layout::Category::Prefix)).sum::<u64>();
        if draft.is_some() {
            // Four 4096-row rings plus one append page each. The fifth layer
            // uses full-context pages and contributes no bytes to a mark.
            let windows = 4 * (4096 + 64) * draft_kv.record_bytes() as u64;
            assert_eq!(reserved, KDA + windows, "one complete draft mark");
        } else {
            assert_eq!(reserved, 2 * KDA);
        }
        Ok(memory.devices.iter().filter(|d| d.kind == DeviceKind::Rtx)
            .map(|gpu| gpu.items.iter().filter(|item| item.group == CODE_OWNER).map(|i| i.bytes).sum())
            .collect())
    };

    // 2-RTX K3 plain original: 138 names -> 50 MiB; 2-RTX K3 Core-K6 split: 150 names -> 52 MiB.
    for kv in [MlaKvLayout::Fp8] {
        assert_eq!(code_bytes(plain_input, kv, None, MlaKvLayout::Fp8)?, vec![50 * MIB, 50 * MIB], "plain {kv}");
        assert_eq!(code_bytes(split_input, kv, None, MlaKvLayout::Fp8)?, vec![52 * MIB, 52 * MIB], "split {kv}");
        // Absent with requested i8 draft behaves identically to absent with fp8 draft.
        assert_eq!(code_bytes(split_input, kv, None, MlaKvLayout::I8)?, vec![52 * MIB, 52 * MIB], "split {kv} absent i8");
        // Mixed float target + active MLA i8 draft on split K3: 124 names -> 48 MiB.
        assert_eq!(code_bytes(split_input, kv, Some(dflash_dir.path()), MlaKvLayout::I8)?,
            vec![48 * MIB, 48 * MIB], "split {kv} + MLA i8");
    }

    // Removing a required 1-GPU split export (kda_output_h96) from an otherwise valid manifest
    // must fail closed in the offline planner rather than charging a missing export and reporting fit.
    let mut trimmed: Value = serde_json::from_slice(&std::fs::read(&path)?)?;
    trimmed["programs"].as_array_mut().unwrap()
        .retain(|entry| entry["name"].as_str() != Some("kda_output_h96"));
    let trimmed_dir = tempfile::tempdir()?;
    let trimmed_path = trimmed_dir.path().join("PROGRAMS.json");
    std::fs::write(&trimmed_path, trimmed.to_string())?;
    let mut options = with_layout(6, Some(192 << 30));
    options.attention_placement = None;
    let layout = options.layout.as_mut().unwrap();
    layout.rtx_bytes = vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES];
    layout.pool_tokens = Some(262_144);
    layout.prefix_slots = Some(1);
    layout.workspace_manifest = Some(trimmed_path);
    layout.mla_kv = MlaKvLayout::Bf16;
    layout.context_tokens = 262_144;
    layout.onboard = Some(OnboardSetting::Layers(0));
    let refused = split_input.plan(&options)?;
    assert!(!refused.placement_supported, "1-GPU plan without kda_output_h96 must refuse");
    let hints = refused.hints.iter().map(|h| h.what.as_str()).collect::<Vec<_>>().join(" | ");
    assert!(hints.contains("missing required split program") && hints.contains("kda_output_h96"), "{hints}");
    Ok(())
}

#[test]
fn unavailable_shard_diagnostics_use_kimi_trellis_index() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    testing::write_kimi_core_snapshot(dir.path(), false);
    let shard = "model-00012.safetensors";
    let path = dir.path().join(shard);
    std::fs::remove_file(&path)?;
    std::fs::write(path, b"TRUNCATED")?;
    assert_kimi_shard_hint(dir.path(), shard, ".trellis", "header exceeds")
}

#[test]
fn unavailable_shard_diagnostics_precede_kimi_latent_group_validation() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    testing::write_kimi_core_snapshot(dir.path(), false);
    let index = dir.path().join("model.safetensors.index.json");
    let mut document: Value = serde_json::from_slice(&std::fs::read(&index)?)?;
    let map = document["weight_map"].as_object_mut().unwrap();
    let prefix = "language_model.model.layers.11.block_sparse_moe.routed_expert_";
    let down = format!("{prefix}down_proj.");
    let shard = "latent-down.safetensors";
    for (name, file) in map.iter_mut() {
        if name.starts_with(&down) { *file = Value::from(shard); }
    }
    let tensor = format!("{down}trellis");
    assert_eq!(map[&tensor], shard);
    assert_eq!(map[&format!("{prefix}up_proj.trellis")], "model-00012.safetensors");
    std::fs::remove_file(&index)?;
    std::fs::write(index, serde_json::to_vec(&document)?)?;
    assert_kimi_shard_hint(dir.path(), shard, &tensor, "absent")?;
    std::fs::write(dir.path().join(shard), b"TRUNCATED")?;
    assert_kimi_shard_hint(dir.path(), shard, &tensor, "header exceeds")
}

fn assert_kimi_shard_hint(root: &std::path::Path, shard: &str, tensor: &str, reason: &str) -> anyhow::Result<()> {
    let input = testing::BudgetedPlanInput::open_with_families(root, crate::FAMILIES)?;
    assert_kimi_input_hint(&input, shard, tensor, reason)
}

fn assert_kimi_input_hint(input: &testing::BudgetedPlanInput, shard: &str, tensor: &str, reason: &str) -> anyhow::Result<()> {
    let report = input.plan(&PlanOptions::default())?;
    let error = report.config_error.unwrap();
    for part in [shard, reason, tensor] {
        assert!(error.contains(part), "{error}");
    }
    assert!(report.hints.iter().any(|hint| hint.what == error && hint.how.contains("readable snapshot")),
        "{:?}", report.hints);
    assert!(report.hints.iter().all(|hint| !hint.how.contains("extend it")));
    Ok(())
}

#[test]
fn unavailable_shard_diagnostics_require_fp8_source_but_allow_partial_bf16() -> anyhow::Result<()> {
    use cuteafd_loader_placement::plan::checkpoint::{CheckpointView, CoreView};
    let dir = tempfile::tempdir()?;
    let weights = tensors(false);
    let name = "language_model.model.layers.11.self_attn.o_proj.weight";
    let shapes = weights.iter().filter(|(n, ..)| n == name)
        .map(|(n, _, shape)| (n.clone(), shape.clone())).collect();
    testing::write_mc_snapshot(dir.path(), &testing::kimi_k3_config(), &weights, &shapes);
    let shard = "core.safetensors";
    std::fs::remove_file(dir.path().join(shard))?;
    let original = testing::BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
    assert!(!Model::open(original.checkpoint())?.complete);
    let report = original.plan(&PlanOptions::default())?;
    assert!(report.config_error.is_none(), "{:?}", report.hints);
    assert!(report.missing_shards.iter().any(|file| file == shard));
    let view = CheckpointView::select(dir.path(), CoreView::Fp8Compact)?;
    let input = testing::BudgetedPlanInput::open_view_with_families(&view, crate::FAMILIES)?;
    assert_kimi_input_hint(&input, shard, name, "absent")?;
    std::fs::write(dir.path().join(shard), b"TRUNCATED")?;
    let input = testing::BudgetedPlanInput::open_view_with_families(&view, crate::FAMILIES)?;
    assert_kimi_input_hint(&input, shard, name, "header exceeds")
}

#[test]
fn unavailable_shard_diagnostics_name_native_attention_beside_k6() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    testing::write_kimi_core_snapshot(dir.path(), false);
    let index = dir.path().join("model.safetensors.index.json");
    let mut document: Value = serde_json::from_slice(&std::fs::read(&index)?)?;
    let map = document["weight_map"].as_object_mut().unwrap();
    let stem = "language_model.model.layers.11.self_attn.o_proj.";
    let shard = "native-attention.safetensors";
    let name = format!("{stem}weight");
    map.retain(|key, _| !key.starts_with(stem));
    map.insert(name.clone(), Value::from(shard));
    std::fs::remove_file(&index)?;
    std::fs::write(index, serde_json::to_vec(&document)?)?;
    assert_kimi_shard_hint(dir.path(), shard, &name, "absent")?;
    std::fs::write(dir.path().join(shard), b"TRUNCATED")?;
    assert_kimi_shard_hint(dir.path(), shard, &name, "header exceeds")
}
