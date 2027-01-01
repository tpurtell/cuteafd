use cuteafd_loader_plan::{plan, plan::testing, plan::*};

const GIB: u64 = 1 << 30;

#[test]
fn muse_media_explicit_refusal_and_auto_fallback() {
    let dir = tempfile::tempdir().unwrap();
    testing::write_muse_media_snapshot(dir.path(), &all_layers());
    let input = testing::BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    media_auto_off_disables_component_bytes(&input);
}

// One immutable complete checkpoint and cached expert catalog for related
// integration witnesses; each helper independently builds its own request.
#[test]
fn muse_host_transport_kv_and_reply_ownership_full_matrix() {
    let dir = snapshot(&all_layers());
    let input = testing::BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    host_contract_admits_all_phases_and_preserves_host_refusal(&input);
    spark_rings_carry_the_worst_partial_reply_frame(&input);
    host_transport_uses_resolved_small_and_large_card_slots_only(&input, &[(32 << 30, 8), (cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES, 16)]);
    kv_formats_price_exact_pool_ring_marks_and_lane_without_duplicate_scales(&input);
    decode_rows_over_128_refuses(&input);
}

// One immutable complete checkpoint and cached expert catalog for related
// integration witnesses; each helper independently builds its own request.
#[test]
fn muse_automatic_pool_context_and_package_admission_full_matrix() {
    let dir = snapshot(&all_layers());
    let input = testing::BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    automatic_context_fits_one_rtx_and_full_context_pin_reports_shortfall(&input);
    muse_auto_pool_and_count_admission_preserve_one_recipe(&input, true);
    onboarding_follows_the_installed_package(&input);
    missing_package_is_harmless_only_when_memory_onboards_nothing(&input);
}

// One immutable complete checkpoint and cached expert catalog for related
// integration witnesses; each helper independently builds its own request.
#[test]
fn muse_placement_refusals_and_weight_arena_full_matrix() {
    let dir = snapshot(&all_layers());
    let input = testing::BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    zero_spark_is_a_typed_planner_result_not_a_launcher_restriction(&input);
    check_target_arena_admission(&input);
    rotated_tp_ranks_balance_the_routed_bytes(&input);
}

#[test]
fn muse_merge_admission_and_owner_witnesses() {
    let dir = snapshot(&all_layers());
    let input = testing::BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    automatic_context_fits_one_rtx_and_full_context_pin_reports_shortfall(&input);
    muse_auto_pool_and_count_admission_preserve_one_recipe(&input, false);
    zero_spark_is_a_typed_planner_result_not_a_launcher_restriction(&input);
    let report = host_contract_admits_all_phases_and_preserves_host_refusal(&input);
    check_target_arena_report(&input, &report, 2);
    check_rotated_routed_bytes(&report, 6);
    check_spark_rings(&report);
    let placement = report.solver_placement.as_ref().unwrap();
    assert_eq!(placement.onboard_layers, 0);
    // Missing packages may support an actual selected zero-onboard placement.
    use crate::placement::families::muse_spark::LocalPackage;
    LocalPackage::Missing("exl3-muse-k45/rtx-tp2".into()).check(placement).unwrap();
    // Real host contract above charges all three transport owners; verify
    // small/large card state slots without another full catalog solve.
    let cfg = crate::families::muse_spark::MuseSparkConfig::from_hf(&testing::muse_spark_config()).unwrap();
    let shape = cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillPlan { unit_rows: 2752, waves: 3, span_rows: 8256 };
    let cutoff = crate::families::muse_spark::replies::Cutoff::new(64, 1).unwrap();
    for (bytes, slots) in [(32 << 30, 8), (cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES, 16)] {
        let mut options = with_layout(1, 6);
        options.layout.as_mut().unwrap().rtx_bytes = vec![bytes];
        let resolved = options.layout.as_ref().unwrap().resolved_state_slots("muse_spark");
        assert_eq!(resolved, slots);
        let expected = crate::placement::families::muse_spark::host_transport(&cfg, shape, cutoff, slots as usize, 6).unwrap();
        if slots == 16 {
            let ledger = report.host_ledger.as_ref().unwrap();
            for (name, bytes) in [("transport/rdma-rings", expected.rings), ("transport/egress", expected.egress), ("spark-intake", expected.intake)] {
                assert_eq!(ledger.items.iter().find(|item| item.group == name).unwrap().bytes, bytes, "{name}");
            }
            assert!(ledger.items.iter().all(|item| !matches!(item.group.as_str(), "workspace/router" | "staging/tables-and-sync")));
        }
    }
    // The 8-slot small card has a separate actual ledger seam. Reuse this
    // inventory to catch hard-coded 16-slot transport ownership.
    host_transport_uses_resolved_small_and_large_card_slots_only(&input, &[(32 << 30, 8)]);
    decode_rows_over_128_refuses(&input);
}

/// Header-only EXL3 K4 + Core-K6 fixture. Every layer's experts are written so
/// the Spark ledger is exact; the payloads are holes.
fn snapshot(expert_layers: &[usize]) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    testing::write_muse_spark_snapshot(dir.path(), expert_layers);
    dir
}

fn all_layers() -> Vec<usize> { (0..62).collect() }

#[test]
fn core_contract_follows_header_width_and_charges_native_payload() {
    use super::Model;
    use crate::{families::muse_spark::weight_layout::GlobalLayout, families::muse_spark::weight_layout::LayerLayout, families::muse_spark::weight_layout::projection_key};
    use cuteafd_loader_placement::{plan::format::Encoding, plan::format::QuantOperand};
    use cuteafd_loader_plan::plan::family::FamilyModel;
    let mut resident = Vec::new();
    for bits in [6, 8] {
        let dir = tempfile::tempdir().unwrap();
        let (mut tensors, mut projections) = testing::muse_spark_tensors(&[]);
        for (name, _, shape) in &mut tensors {
            if name.ends_with(".trellis") { shape[2] = 16 * bits; }
        }
        for (_, width, _, _) in &mut projections { *width = bits; }
        let compact = testing::exl3_compact(bits);
        testing::write_quantize_config(dir.path(), &testing::exl3_manifest(&compact, &projections));
        testing::write_snapshot(dir.path(), &testing::muse_spark_config(), &tensors, None);
        let checkpoint = Checkpoint::open(dir.path()).unwrap();
        let mut model = Model::open(&checkpoint).unwrap();
        assert_eq!(model.core.projections.len(), 373);
        let operand = |width, logical: Vec<usize>| QuantOperand {
            encoding: Encoding::Exl3 { bits: width }, container: "I16".into(), logical,
            stored: vec![], scale: None, global_scale: None, input_scale: None, companions: vec![], expert_scale: None,
        };
        for (stem, projection) in &model.core.projections {
            assert_eq!(projection.bits, bits, "{stem}");
            let role = TensorRole::new(if stem == "lm_head" { Component::LmHead } else { Component::Attention });
            let shape = vec![projection.stored_outputs, projection.shape[1]];
            let mut op = operand(bits, shape.clone());
            model.accepts(&role, stem, &mut op).unwrap();
            assert_eq!(op.logical, projection.shape, "head padding is logical-only");
            for unsupported in [4, 5, 7, if bits == 6 { 8 } else { 6 }] {
                assert!(model.accepts(&role, stem, &mut operand(unsupported, shape.clone())).is_err(), "{stem} K{unsupported}");
            }
            let mut wrong_shape = shape;
            wrong_shape[1] += 128;
            assert!(model.accepts(&role, stem, &mut operand(bits, wrong_shape)).is_err(), "{stem}");
        }
        let global = GlobalLayout::new(&model.cfg, &model.core).unwrap();
        let mut bytes = global.head_bytes();
        for layer in 0..model.cfg.layers {
            for layout in LayerLayout::ranks(&model.cfg, layer, 2, &model.core).unwrap() {
                for projection in layout.core.values() {
                    assert_eq!(projection_key(projection).4, bits);
                    let [n, k] = projection.shape;
                    assert_eq!(projection.bytes, n * k * bits / 8 + 2 * (n + k));
                    bytes += projection.bytes;
                }
            }
        }
        resident.push(bytes);
        model.core.projections.get_mut("lm_head").unwrap().bits = 4;
        assert!(model.accepts(&TensorRole::new(Component::LmHead), "lm_head",
            &mut operand(4, vec![202112, 8192])).is_err());
    }
    let payload_elements = 202112usize * 8192 + 62 * (2 * 8192 * 8192 + 2 * 1024 * 8192 + 2 * 4096 * 8192);
    assert_eq!(resident[1] - resident[0], payload_elements / 4);
}

/// The retired Core-K6 min card's declared serving context (its config left with the checkpoint, #637):
/// one RTX PRO 6000 cannot hold the checkpoint's compiled 1M pool together
/// with DFlash2 and the onboarding needed to keep both bundled towers on Sparks.
const MIN_CARD_CONTEXT: u64 = 634_304;

fn with_layout(rtx: usize, ranks: usize) -> PlanOptions {
    let mut options = testing::SimCluster::rtx_pro(rtx, ranks).host_gib(256, 256).plan_options();
    options.layout.as_mut().unwrap().host_cache_bytes = Some(0);
    options.layout.as_mut().unwrap().concurrency = 0;
    options
}

/// [`with_layout`] with the coordinator EXL3 package installed beside the
/// manifest (onboarding available, its executor workspace charged).
fn with_package(rtx: usize, ranks: usize, dir: &std::path::Path) -> PlanOptions {
    let mut options = with_layout(rtx, ranks);
    options.layout.as_mut().unwrap().workspace_manifest = Some(testing::write_muse_exl3_capacities(dir));
    options
}

#[test]
fn selected_head_views_charge_one_native_workspace_with_or_without_drafter() {
    check_selected_head_views(&[None]);
}

#[test]
fn selected_k6_head_view_charges_one_native_workspace() {
    check_selected_head_views(&[Some(6)]);
}

// The core contract independently checks K8 headers/geometry. Repeat the
// full planner integration on this additional head view at release time.
#[test]
fn selected_k8_head_view_charges_one_native_workspace() {
    check_selected_head_views(&[Some(8)]);
}

fn check_selected_head_views(widths: &[Option<usize>]) {
    use crate::{families::muse_spark::core::CoreInventory, families::muse_spark::MuseSparkConfig};
    use cuteafd_loader_placement::placement::planner::serving::BlasHead;
    let cfg = MuseSparkConfig::from_hf(&testing::muse_spark_config()).unwrap();
    let drafter = tempfile::tempdir().unwrap();
    std::fs::write(drafter.path().join("config.json"),
        include_str!("../../../../../cuteafd-family-muse-spark/src/families/muse_spark/fixtures/drafters/nvidia.json")).unwrap();
    for &width in widths {
        let dir = tempfile::tempdir().unwrap();
        let (mut tensors, _) = testing::muse_spark_tensors(&all_layers());
        if let Some(bits) = width {
            for (name, _, shape) in &mut tensors {
                if name.starts_with("lm_head.") && name.ends_with(".trellis") { shape[2] = 16 * bits; }
            }
        } else {
            tensors.retain(|(name, _, _)| !name.starts_with("lm_head."));
            tensors.push(testing::t("lm_head.weight", "BF16", &[cfg.vocab_size, cfg.hidden]));
        }
        let mut config = testing::muse_spark_config();
        if let Some(bits) = width { config["quantization_config"]["head_bits"] = serde_json::json!(bits); }
        else { for key in ["head_bits", "lm_head"] { config["quantization_config"].as_object_mut().unwrap().remove(key); } }
        for key in ["audio_config", "vision_config"] { config.as_object_mut().unwrap().remove(key); }
        tensors.retain(|(name, _, _)| !name.starts_with("model.audio_tower.")
            && !cuteafd_loader_io::media::muse_vision::is_tensor(name));
        testing::write_snapshot(dir.path(), &config, &tensors, None);
        let input = testing::BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
        let inventory = CoreInventory::from_checkpoint(&cfg, input.checkpoint()).unwrap();
        assert_eq!(inventory.head_outputs(&cfg), if width.is_none() { cfg.vocab_size } else { 202112 });
        let head_cases = if width.is_none() {
            vec![(BlasHead::Gemm, true)]
        } else { vec![(BlasHead::TensorLt, width == Some(6))] };
        for (backend, draft) in head_cases {
            {
                let mut options = with_layout(2, 6);
                let layout = options.layout.as_mut().unwrap();
                layout.bf16_target_head = backend;
                layout.onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0));
                layout.context_tokens = 262_144;
                layout.pool_tokens = Some(262_144);
                if draft { layout.muse_drafter_snapshot = Some(drafter.path().to_path_buf()); }
                let report = input.plan(&options).unwrap();
                assert!(report.fits, "{width:?} {backend:?} draft={draft}: {:?}", report.hints);
                let placed = report.solver_placement.unwrap();
                let workspace = |gpu: usize| placed.items[gpu].iter().filter(|item|
                    item.group == "Muse native target/drafter head workspace").map(|item| item.bytes).sum::<u64>();
                assert_eq!(workspace(0), 0);
                assert_eq!(workspace(1), if width.is_none() { cuteafd_loader_placement::serving_capacity::GLMF_HEAD_WORKSPACE } else { 0 });
                let init = placed.items[1].iter().filter(|item|
                    item.group.starts_with("BLAS device initialization")).map(|item| item.bytes).sum::<u64>();
                assert_eq!(init, if width.is_none() { 2 << 20 } else { 0 });
            }
        }
    }
}

#[test]
fn graph_reserve_matches_the_chosen_onboarding_candidate() {
    check_graph_reserve_override("graph_reserve_matches_the_chosen_onboarding_candidate", &[(2,6)]);
}

#[test]
fn graph_reserve_matches_single_rtx_onboarding_candidate() {
    check_graph_reserve_override("graph_reserve_matches_single_rtx_onboarding_candidate", &[(1,4)]);
}

fn check_graph_reserve_override(name: &str, cases: &[(usize, usize)]) {
    const CHILD: &str = "CUTEAFD_MUSE_GRAPH_RESERVE_TEST";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", &format!("plan::families::muse_spark::tests::{name}"), "--nocapture"])
            .env(CHILD, "1").env("CUTEAFD_GPU_GRAPH_RESERVE", "gpu0=128MiB,gpu1=192MiB")
            .env_remove("CUTEAFD_GPU_GRAPH_RESERVE_EXTRA").env_remove("CUTEAFD_GPU_GRAPH_RESERVE_EXTRA_CAP")
            .output().unwrap();
        assert!(output.status.success(), "{}\n{}", String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr));
        return;
    }
    let dir = snapshot(&all_layers());
    let input = testing::BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    let package = tempfile::tempdir().unwrap();
    for &(gpus, sparks) in cases {
        let report = input.plan(&with_package(gpus, sparks, package.path())).unwrap();
        let placement = report.solver_placement.as_ref().unwrap_or_else(|| panic!("{:?}", report.hints));
        assert!(report.fits);
        assert_eq!(report.onboard_layers, Some(placement.onboard_layers));
        for gpu in 0..gpus {
            let policy = crate::serving_capacity::muse_graphs::policy(gpus, placement.onboard_layers, gpu, true, false).unwrap();
            let breakdown = cuteafd_loader_placement::placement::reserve::breakdown(format!("gpu{gpu}"),
                cuteafd_core::memory_policy::DeviceKind::Gpu, cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES,
                0, &placement.items[gpu]);
            let owners = breakdown.reserve.iter().filter(|owner| owner.name == "graph reserve").collect::<Vec<_>>();
            assert_eq!(owners.len(), 1, "{gpus} RTX/{sparks} Sparks, onboard {}", placement.onboard_layers);
            assert_eq!(owners[0].bytes, policy.bytes);
            assert_eq!(policy.bytes, [128 << 20, 192 << 20][gpu]);
        }
    }
}

fn zero_spark_is_a_typed_planner_result_not_a_launcher_restriction(input: &testing::BudgetedPlanInput) {
    let package = tempfile::tempdir().unwrap();
    let report = input.plan(&with_package(2, 0, package.path())).unwrap();
    assert!(!report.executable() && !report.wip_launchable());
    assert!(report.solver_placement.is_none());
    assert!(report.hints.iter().any(|hint| hint.what.contains("joint admission refused")), "{:?}", report.hints);
}

fn check_target_arena_admission(input: &testing::BudgetedPlanInput) {
    for gpus in [1, 2] {
        let report = input.plan(&with_layout(gpus, 6)).unwrap();
        check_target_arena_report(input, &report, gpus);
    }
}

fn check_target_arena_report(input: &testing::BudgetedPlanInput, report: &PlanReport, gpus: usize) {
    use crate::{families::muse_spark::core::CoreInventory, families::muse_spark::weight_layout::coordinator_arena, families::muse_spark::weight_layout::GlobalLayout, families::muse_spark::weight_layout::LayerLayout, families::muse_spark::MuseSparkConfig};
    use cuteafd_core::memory_layout::DeviceKind;
    let checkpoint = input.checkpoint();
    let cfg = MuseSparkConfig::from_hf(&checkpoint.config).unwrap();
    let core = CoreInventory::from_checkpoint(&cfg, checkpoint).unwrap();
    let global = GlobalLayout::new(&cfg, &core).unwrap();
    {
        let placement = report.solver_placement.as_ref().unwrap_or_else(|| panic!("{:?}", report.hints));
        let layouts = (0..cfg.layers).map(|layer| LayerLayout::ranks(&cfg, layer, gpus, &core).unwrap())
            .collect::<Vec<_>>();
        let devices = report.memory_layout.as_ref().unwrap().devices.iter()
            .filter(|device| device.kind == DeviceKind::Rtx).collect::<Vec<_>>();
        assert_eq!(devices.len(), gpus);
        for (gpu, device) in devices.iter().enumerate() {
            let local = layouts.iter().map(|ranks| &ranks[gpu]).collect::<Vec<_>>();
            let arena = coordinator_arena(gpu, gpus, &global, &local).unwrap();
            let bytes = arena.bytes() as u64;
            let tail = bytes.div_ceil(2 << 20) * (2 << 20) - bytes;
            let roots = device.items.iter().filter(|item| item.group == "weight arena").collect::<Vec<_>>();
            assert_eq!(roots.len(), 1, "one target root per physical GPU");
            assert_eq!(roots[0].bytes, bytes);
            assert_eq!(device.items.iter().filter(|item| item.group == "allocation granularity"
                && item.category == roots[0].category).map(|item| item.bytes).sum::<u64>(), tail);
            assert!(!placement.items[gpu].iter().any(|item| matches!(item.group.as_str(),
                "token embedding" | "lm head (K6)" | "final norm" |
                "Muse native attention values and block scales") || item.group.starts_with("layer weights (")),
                "the old immutable tensor charge must not survive beside its arena");
        }
    }
}

#[test]
#[ignore = "reads the installed Muse checkpoint headers"]
fn installed_target_admission_matches_runtime_arenas() {
    let hub = std::env::var_os("HF_HOME").map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from("/mnt/sparknest/hf-home"));
    // The retired standalone Core-K6 checkpoint is the MC checkpoint's k6-compact view.
    let snapshot = hub.join("hub/models--wrldsuksgo2mars--Muse-Spark-Open-EXL3-K4-MC/snapshots/cc5dc2537083177e3f02ea0b2d9dfc179d40425c");
    let view = cuteafd_loader_placement::plan::checkpoint::CheckpointView::select(&snapshot, cuteafd_loader_placement::plan::checkpoint::CoreView::K6Compact).unwrap();
    let input = testing::BudgetedPlanInput::open_view_with_families(&view, crate::FAMILIES).unwrap();
    check_target_arena_admission(&input);
}

#[test]
fn detects_the_checkpoint_and_classifies_every_text_tensor() {
    let dir = snapshot(&[0]);
    let input = testing::BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    let checkpoint = input.checkpoint();
    let family = crate::FAMILIES.iter().copied().find(|f| f.detect(checkpoint)).unwrap();
    assert_eq!(family.id(), "muse_spark");
    let model = family.open(checkpoint).unwrap();
    let spec = model.spec();
    assert_eq!((spec.hidden, spec.vocab, spec.layers.len()), (8192, 202048, 62));
    assert!(matches!(spec.layers[1].attention, AttentionKind::Gqa { heads: 128, kv_heads: 16, head_dim: 64 }));
    assert!(spec.layers[1].rope.is_none(), "full layers are NoPE");
    assert!(matches!(spec.layers[0].attention, AttentionKind::SlidingGqa { window: 2048, .. }));
    assert_eq!(spec.layers[0].rope.unwrap().theta, 500000.0);
    for (name, component) in [
        ("model.language_model.layers.3.mlp.experts.17.down_proj.trellis", Component::RoutedExpert),
        ("model.language_model.layers.3.mlp.experts.post_expert_norm.weight", Component::Norm),
        ("model.language_model.layers.3.mlp.pre_expert_proj.trellis", Component::LatentProjection),
        ("model.language_model.layers.3.mlp.gate.e_score_correction_bias", Component::Router),
        ("model.language_model.layers.3.self_attn.gate_proj.weight", Component::Attention),
        ("model.language_model.layers.3.post_feedforward_residual_gate.gate", Component::ResidualMix),
        ("model.language_model.layers.3.post_feedforward_layernorm.weight", Component::Norm),
        ("model.vision_projection.weight", Component::Vision),
        ("model.audio_tower.proj.weight", Component::Audio),
        ("lm_head.trellis", Component::LmHead),
    ] {
        assert_eq!(family.classify(spec, name).map(|role| role.component), Some(component), "{name}");
    }
    let expert = family.classify(spec, "model.language_model.layers.3.mlp.experts.17.down_proj.trellis").unwrap();
    assert_eq!((expert.layer, expert.expert), (Some(3), Some(17)));
}

/// Check the coordinator's header view, not index membership: the latter also
/// contains the Spark-only payload and cannot catch ownership mistakes.
fn check_coordinator_startup_inventory(snapshot: &std::path::Path) -> anyhow::Result<Checkpoint> {
    let inventory = Checkpoint::inventory(snapshot)?;
    let model = super::Model::open(&inventory)?;
    let coordinator = cuteafd_loader_plan::plan::files::open_coordinator_with_families(crate::FAMILIES, snapshot, false, false)?;
    let headers = coordinator.tensors.iter().map(|t| t.meta.name.as_str())
        .collect::<std::collections::BTreeSet<_>>();
    for name in model.tensors.keys() {
        if let Some(core) = model.core.get_weight(name) {
            for suffix in ["trellis", "suh", "svh", "mcg"] {
                let member = format!("{}.{suffix}", core.stem);
                anyhow::ensure!(headers.contains(member.as_str()), "coordinator startup lacks {member}");
            }
        } else {
            anyhow::ensure!(headers.contains(name.as_str()), "coordinator startup lacks {name}");
        }
    }
    for layer in 0..model.cfg.layers {
        let name = format!("model.language_model.layers.{layer}.mlp.experts.post_expert_norm.weight");
        anyhow::ensure!(headers.contains(name.as_str()), "coordinator combine lacks {name}");
    }
    Ok(coordinator)
}

#[test]
fn published_native_norms_belong_to_coordinator_not_sparks() -> anyhow::Result<()> {
    let fixture: serde_json::Value = serde_json::from_slice(include_bytes!(
        "../../../../../cuteafd-loader/tests/fixtures/muse-89998fb1.json"))?;
    // Expand the miniature's layer pattern and router extents to the release
    // geometry required by Model::open; other projection/native classes stay as-is.
    let config = testing::muse_spark_config();
    let cfg = crate::families::muse_spark::MuseSparkConfig::from_hf(&config)?;
    let miniature = crate::families::muse_spark::MuseSparkConfig::from_hf(&fixture["config"])?;
    let mut tensors = Vec::new();
    for (name, header) in fixture["headers"].as_object().unwrap() {
        let dtype = match header["dtype"].as_str().unwrap() {
            "BF16" => "BF16", "F16" => "F16", "F32" => "F32", "I16" => "I16", "I32" => "I32",
            other => anyhow::bail!("unexpected published dtype {other}"),
        };
        let mut shape: Vec<usize> = serde_json::from_value(header["shape"].clone())?;
        if let Some(rest) = name.strip_prefix("model.language_model.layers.") {
            let (source, leaf) = rest.split_once('.').unwrap();
            if matches!(leaf, "mlp.gate.weight" | "mlp.gate.e_score_correction_bias") {
                assert_eq!(shape[0], miniature.experts);
                shape[0] = cfg.experts;
            }
            for layer in (source.parse::<usize>()?..cfg.layers).step_by(miniature.layers) {
                tensors.push(testing::t(format!("model.language_model.layers.{layer}.{leaf}"), dtype, &shape));
            }
        } else { tensors.push(testing::t(name, dtype, &shape)); }
    }
    let dir = tempfile::tempdir()?;
    testing::write_snapshot(dir.path(), &config, &tensors, None);
    let coordinator = check_coordinator_startup_inventory(dir.path())?;
    let inventory = Checkpoint::inventory(dir.path())?;
    let spark = plan::files::required_tensors_with_families(crate::FAMILIES, &inventory, plan::files::ReadRole::Spark { rank: 0, world: 4 })?;
    for layer in 0..62 {
        let norm = format!("model.language_model.layers.{layer}.mlp.experts.post_expert_norm.weight");
        assert!(coordinator.tensors.iter().any(|t| t.meta.name == norm));
        assert!(!spark.contains(&norm), "Spark must not own coordinator combine norm {norm}");
        assert!(spark.contains(&format!("model.language_model.layers.{layer}.mlp.experts.0.down_proj.trellis")));
    }
    assert!(!coordinator.tensors.iter().any(|t| t.meta.name.contains(".experts.0.")));
    Ok(())
}

#[test]
#[ignore = "requires explicit installed-checkpoint input"]
fn mounted_published_coordinator_contains_every_startup_tensor() -> anyhow::Result<()> {
    let snapshot = std::env::var_os("CUTEAFD_MUSE_PUBLICATION_SNAPSHOT").expect("set CUTEAFD_MUSE_PUBLICATION_SNAPSHOT for this installed test");
    let coordinator = check_coordinator_startup_inventory(std::path::Path::new(&snapshot))?;
    eprintln!("Muse full publication coordinator: {} selected headers, {} indexed tensors; all startup tensors present",
        coordinator.tensors.len(), coordinator.weight_map.len());
    Ok(())
}

#[test]
fn header_inventory_accepts_k6_core_and_k4_experts_and_reports_bytes() {
    let dir = tempfile::tempdir().unwrap();
    testing::write_muse_media_snapshot(dir.path(), &all_layers());
    let input = testing::BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    let report = input.plan(&PlanOptions { placement: ExpertPlacement::from_spark_ranks(6), ..Default::default() }).unwrap();
    assert_eq!(report.family.as_deref(), Some("muse_spark"));
    assert!(report.config_error.is_none(), "{:?}", report.config_error);
    assert!(report.unclassified.is_empty(), "{:?}", report.unclassified);
    for component in report.components.iter().filter(|c| c.status != Status::Disabled) {
        assert_eq!(component.rejected, 0, "{:?}: {:?}", component.component, component.rejections);
    }
    assert_eq!(report.vision, MediaMode::Auto, "vision auto is not family-disabled");
    assert_eq!(report.audio, MediaMode::Auto, "bundled PCM audio is not family-disabled");
    assert!(!report.hints.iter().any(|h| h.what.contains("EXL3 publication")), "{:?}", report.hints);
    let routed = report.components.iter().find(|c| c.component == Component::RoutedExpert).unwrap();
    // 62 x 256 x 3 projections of 4096 x 4096 at 4 bits, plus vectors, norms and markers.
    let trellis = 62u64 * 256 * 3 * 4096 * 4096 / 2;
    assert!(routed.bytes > trellis && routed.bytes < trellis + 2 * GIB, "{}", routed.bytes);
    assert!(routed.formats.contains_key("exl3-k4"), "{:?}", routed.formats);
    let experts = report.experts.as_ref().unwrap();
    assert_eq!(experts.package, super::PACKAGE);
    // The K6 head: stored at 202,112 rows (N128), logical 202,048.
    let checkpoint = input.checkpoint();
    let model = crate::families::muse_spark::core::CoreInventory::from_checkpoint(
        &crate::families::muse_spark::MuseSparkConfig::from_hf(&checkpoint.config).unwrap(), checkpoint).unwrap();
    let head = model.get_weight("lm_head").unwrap();
    assert_eq!((head.shape, head.stored_outputs), ([202048, 8192], 202112));
    let o = model.get_weight("model.language_model.layers.0.self_attn.o_proj").unwrap();
    assert_eq!(o.split, crate::families::muse_spark::core::CoreSplit::Input, "o_proj splits its input on TP2");
    assert!(experts.spark_worlds.contains(&4) && experts.spark_worlds.contains(&6));
}

#[test]
fn bundled_media_inventory_is_header_exact_and_never_hides_declared_errors() {
    use crate::placement::families::muse_spark::MediaOptions;
    let dir = tempfile::tempdir().unwrap();
    testing::write_muse_media_snapshot(dir.path(), &[0]);
    let open = || Checkpoint::open(dir.path()).unwrap();
    let inventory = MediaOptions::from_checkpoint(&open(), MediaMode::Auto, MediaMode::Auto, 2).unwrap();
    assert_eq!(inventory.vision_bytes.0 + inventory.vision_bytes.1, 4_860_356_960);
    assert_eq!(inventory.audio_bytes, (235_680_768, 10_905_600));
    assert_eq!(inventory.replicas, 2);
    let path = dir.path().join("config.json");
    let original: serde_json::Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    for (tower, field, invalid) in [("vision_config", "patch_size", serde_json::json!(16)),
        ("audio_config", "conv_kernel_size", serde_json::json!(9))] {
        let mut config = original.clone();
        config[tower][field] = invalid;
        std::fs::write(&path, config.to_string()).unwrap();
        assert!(MediaOptions::from_checkpoint(&open(), MediaMode::Auto, MediaMode::Auto, 1).is_err(), "{tower}");
        let disabled = MediaOptions::from_checkpoint(&open(), MediaMode::Off, MediaMode::Off, 1).unwrap();
        assert_eq!((disabled.vision_bytes, disabled.audio_bytes), ((0, 0), (0, 0)));
    }
    let mut config = original;
    config.as_object_mut().unwrap().remove("vision_config");
    config.as_object_mut().unwrap().remove("audio_config");
    std::fs::write(&path, config.to_string()).unwrap();
    let missing = MediaOptions::from_checkpoint(&open(), MediaMode::Auto, MediaMode::Auto, 1).unwrap();
    assert_eq!((missing.vision_bytes, missing.audio_bytes), ((0, 0), (0, 0)));
    assert!(MediaOptions::from_checkpoint(&open(), MediaMode::Rtx(None), MediaMode::Off, 1).is_err());
    assert!(MediaOptions::from_checkpoint(&open(), MediaMode::Off, MediaMode::Spark(None), 1).is_err());
}

fn rotated_tp_ranks_balance_the_routed_bytes(input: &testing::BudgetedPlanInput) {
    for ranks in [4, 6] {
        let mut options = with_layout(2, ranks);
        options.layout.as_mut().unwrap().onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0));
        options.layout.as_mut().unwrap().pool_tokens = Some(262_144);
        options.layout.as_mut().unwrap().context_tokens = 262_144;
        let report = input.plan(&options).unwrap();
        check_rotated_routed_bytes(&report, ranks);
    }
}

fn check_rotated_routed_bytes(report: &PlanReport, ranks: usize) {
    {
        let memory = report.memory_layout.as_ref().unwrap();
        let spark: Vec<u64> = memory.devices.iter().filter(|d| d.kind == cuteafd_core::memory_layout::DeviceKind::Spark)
            .map(|d| d.items.iter().filter(|i| i.category == cuteafd_core::memory_layout::Category::Experts)
                .map(|i| i.bytes).sum()).collect();
        assert_eq!(spark.len(), ranks, "{:?}", report.hints);
        let (max, min) = (*spark.iter().max().unwrap(), *spark.iter().min().unwrap());
        // Staggered ownership: ranks differ by at most the rotated remainder.
        assert!(max - min < max / 20, "TP{ranks} expert bytes {spark:?}");
        eprintln!("muse TP{ranks} expert GiB/rank {:?}; onboard {:?}; pool {}", spark.iter()
            .map(|b| format!("{:.1}", *b as f64 / GIB as f64)).collect::<Vec<_>>(), report.onboard_layers, memory.pool_tokens);
    }
}

#[test]
fn layout_picks_its_spark_range_and_onboards_by_default() { plan_matrix(2); }

#[test]
fn layout_plans_every_spark_world_on_one_rtx() { plan_matrix(1); }

/// Automatic context follows the admitted pool (default `i8` reaches 1M on one
/// RTX); an explicit 1M pin under BF16 still reports the typed capacity shortfall.
fn automatic_context_fits_one_rtx_and_full_context_pin_reports_shortfall(input: &testing::BudgetedPlanInput) {
    let package = tempfile::tempdir().unwrap();
    let mut options = with_package(1, 4, package.path());
    let report = input.plan(&options).unwrap();
    assert!(report.fits && report.wip_launchable(), "{:?}", report.hints);
    let pool = report.memory_layout.as_ref().unwrap().pool_tokens;
    assert!(pool >= 1 << 20, "default i8 pool on 1 RTX + 4 Sparks: {pool}");
    assert_eq!(report.phase_ledger.as_ref().unwrap().served_context_tokens, 1 << 20);
    check_target_arena_report(input, &report, 1);
    check_rotated_routed_bytes(&report, 4);
    // BF16 on one RTX is fit-capped below 1M: automatic context clamps to the pool
    // and an explicit 1M pin reports the typed shortfall.
    options.layout.as_mut().unwrap().muse_kv = cuteafd_core::GqaRowKvLayout::Bf16.into();
    let bf16_report = input.plan(&options).unwrap();
    assert!(bf16_report.fits && bf16_report.wip_launchable(), "{:?}", bf16_report.hints);
    let bf16_pool = bf16_report.memory_layout.as_ref().unwrap().pool_tokens;
    assert!((262144..1 << 20).contains(&bf16_pool));
    assert_eq!(bf16_report.phase_ledger.as_ref().unwrap().served_context_tokens, bf16_pool);
    options.layout.as_mut().unwrap().context_tokens = 1 << 20;
    let report = input.plan(&options).unwrap();
    assert!(!report.fits && !report.wip_launchable(), "{:?}", report.hints);
    let hint = report.hints.iter().map(|hint| &hint.what).find(|what|
        what.contains("selected context 1048576 cannot fit")).expect("the typed shortfall");
    assert!(hint.contains("maximum feasible pool is"), "{hint}");
    assert!(hint.contains("pass a lower explicit context"), "{hint}");
}

/// The plan matrix (#923): every one-RTX Spark world for the full gate; a
/// qualified two-RTX witness in the merge gate. Every Spark world the
/// shared range data gives the width; each packages (no 'no layout' hint),
/// and the worlds at or above the minimum fit.
fn plan_matrix(column: usize) {
    let dir = snapshot(&all_layers());
    let input = testing::BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    let worlds = cuteafd_loader_placement::plan::experts_core::spark_worlds(super::PACKAGE, 4096);
    assert_eq!(worlds, [2, 3, 4, 5, 6, 7, 8], "range data for muse:exl3-k45");
    let package = tempfile::tempdir().unwrap();
    for (rtx, ranks) in worlds.iter().copied().filter(|ranks| column == 1 || *ranks == 6).map(|ranks| (column, ranks)) {
        let mut options = with_package(rtx, ranks, package.path());
        if column == 1 { options.layout.as_mut().unwrap().context_tokens = MIN_CARD_CONTEXT; }
        let report = input.plan(&options).unwrap();
        eprintln!("muse {rtx} RTX + {ranks} Sparks: fits {} onboard {:?} pool {:?} hints {:?}", report.fits,
            report.onboard_layers, report.memory_layout.as_ref().map(|m| m.pool_tokens),
            report.hints.iter().map(|h| &h.what).collect::<Vec<_>>());
        assert!(!report.hints.iter().any(|h| h.what.contains("no muse:exl3-k45 layout")), "{rtx} RTX + {ranks}: {:?}",
            report.hints.iter().map(|h| &h.what).collect::<Vec<_>>());
        if ranks >= 4 { assert!(report.fits, "{rtx} RTX + {ranks} must fit (minimum 4): {:?}", report.hints); }
        if matches!((rtx, ranks), (1, 4) | (2, 6)) {
            let memory = report.memory_layout.as_ref().unwrap();
            let spark = memory.devices.iter().find(|device|
                device.kind == cuteafd_core::memory_layout::DeviceKind::Spark).unwrap();
            let owners: u64 = spark.items.iter().filter(|item|
                matches!(item.group.as_str(), "execution owners" | "execution staging"))
                .map(|item| item.bytes).sum();
            eprintln!("muse census {rtx}+{ranks}: owners={owners} free={} pool={} onboard={:?}",
                spark.free_bytes(), memory.pool_tokens, report.onboard_layers);
            let cfg = crate::families::muse_spark::MuseSparkConfig::from_hf(&testing::muse_spark_config()).unwrap();
            let mark_bytes = crate::placement::families::muse_spark::mark_bytes(&cfg, 1);
            let budget = layout::LayoutOptions::default().mimo_prefix_mark_bytes;
            let marks = budget / mark_bytes;
            let mark_bytes_per_rank = crate::placement::families::muse_spark::mark_bytes(&cfg, rtx);
            let expected_prefix_bytes = rtx as u64
                * cuteafd_core::remote_arena::dmabuf_overalloc_bytes(
                    (marks * mark_bytes_per_rank).max(256) as usize,
                    cuteafd_core::remote_arena::REMOTE_ARENA_DMABUF_ALIGN,
                )
                .unwrap() as u64;
            let devices: Vec<_> = memory.devices.iter().filter(|device|
                device.kind == cuteafd_core::memory_layout::DeviceKind::Rtx).collect();
            let prefix_bytes: u64 = devices.iter().flat_map(|device| &device.items).filter(|item|
                item.category == cuteafd_core::memory_layout::Category::Prefix).map(|item| item.bytes).sum();
            assert_eq!(prefix_bytes, expected_prefix_bytes, "host-off marks obey the aggregate byte budget plus dma-buf slack");
            assert!(memory.notes.iter().any(|note|
                note.contains(&format!("host prefix tier off: retains {marks} exact prefix marks"))));
            // The shared pool policy is the only pool rule: a 2M target, never
            // below the declared serving context, and the unbounded default
            // grows into the memory the admitted layout leaves.
            assert!(memory.pool_tokens >= if rtx == 1 { MIN_CARD_CONTEXT } else { 2 << 20 });
            if rtx == 2 { assert!(memory.pool_tokens >= 2 << 20, "the pool grows beyond the target into memory"); }
            else { assert!(memory.pool_tokens >= 1 << 20 && memory.pool_tokens < 2 << 20,
                "one RTX with default i8 KV exceeds 1M context and stays below the 2M target: {}", memory.pool_tokens); }
        }
        if (rtx, ranks) == (2, 6) {
            assert!(report.fits && report.placement_supported, "{:?}", report.hints);
            let placed = report.solver_placement.as_ref().unwrap();
            assert!(placed.onboard_layers > 0, "automatic onboarding with installed package");
            let manifest = options.layout.as_ref().unwrap().workspace_manifest.as_ref().unwrap();
            let (_, workspace) = crate::placement::families::muse_spark::local_package(input.expert_catalog().unwrap(), manifest, 2, 2752).unwrap();
            let cfg = crate::families::muse_spark::MuseSparkConfig::from_hf(&testing::muse_spark_config()).unwrap();
            let partials = crate::placement::families::muse_spark::tp2_partial_bytes(&cfg, 2752) as u64;
            assert!(placed.tp2.as_ref().unwrap().peak_bytes.iter().all(|&bytes| bytes >= partials + workspace));
            let mut all = options.clone();
            all.layout.as_mut().unwrap().onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::All);
            let routed = input.expert_catalog().unwrap().routed_experts().routed_layers();
            assert_eq!(routed, all_layers().len());
            assert_eq!(all.layout.as_ref().unwrap().resolve_onboard(routed), Some(cuteafd_loader_placement::placement::Onboard::Layers(routed)));
            let memory = report.memory_layout.as_ref().unwrap();
            assert!(memory.pool_tokens >= 1 << 20, "pool {}", memory.pool_tokens);
            // Onboarding stays automatic; pool first decides the count.
            assert!(report.onboard_layers.is_some());
        }
    }
    // The installed inventory supports the serving path at the qualified width.
    let mut serving = with_layout(column, 6);
    if column == 1 { serving.layout.as_mut().unwrap().context_tokens = MIN_CARD_CONTEXT; }
    let report = input.plan(&serving).unwrap();
    assert_eq!(report.runtime, Some(RuntimeStatus::Serving));
    assert_eq!(report.spark_ranks, 6, "the serving plan preserves the requested Spark width");
    assert!(report.executable() && report.fits && report.placement_supported, "{:?}", report.hints);
    assert!(report.memory_layout.as_ref().unwrap().pool_tokens >= 256 << 10,
        "the executable layout must preserve the agentic context floor");
}

/// Zero and unset pool select one recipe (the same request, the same prefill
/// shape), and a pool the checkpoint cannot hold is a typed refusal on both
/// the direct and the count-admission edges, never a silently clamped plan.
fn muse_auto_pool_and_count_admission_preserve_one_recipe(input: &testing::BudgetedPlanInput, full: bool) {
    let package = tempfile::tempdir().unwrap();
    let options = with_package(2, 6, package.path());
    let mut zero = options.clone();
    if full {
        let unset = input.plan(&options).unwrap();
        zero.layout.as_mut().unwrap().pool_tokens = Some(0);
        let automatic = input.plan(&zero).unwrap();
        assert!(automatic.wip_launchable(), "{}", render(&automatic));
        assert_eq!(automatic.memory_layout.as_ref().unwrap().pool_tokens,
            unset.memory_layout.as_ref().unwrap().pool_tokens);
        assert_eq!(automatic.prefill_unit_rows, unset.prefill_unit_rows);
    } else {
        use cuteafd_loader_placement::{placement::Onboard, placement::planner::Operation, placement::planner::PrefillShape};
        use crate::placement::families::muse_spark::production_request;
        let request = |pool| production_request(262_144, pool, Onboard::Auto,
            PrefillShape { rows: 2752, waves: 3 }, Operation::Serving, None, Default::default());
        assert_eq!(request(None), request(Some(0)));
    }
    zero.layout.as_mut().unwrap().pool_tokens = Some(64);
    let direct = input.plan(&zero).unwrap();
    let counted = input.plan_spark_count(&zero, 6, Some(6)).unwrap();
    assert!(!counted.wip_launchable());
    assert_eq!(direct.prefill_unit_rows, counted.prefill_unit_rows);
    for hint in &direct.hints {
        assert!(counted.hints.iter().any(|other| other.what == hint.what));
    }
    assert!(!counted.hints.iter().any(|hint| hint.what.contains("reserve does not fit")), "{:?}", counted.hints);
}

/// HOST and PINNED share one sampled contract, including lazy retention and
/// Load-only push owners. A failed host contract is never retried generically.
fn host_contract_admits_all_phases_and_preserves_host_refusal(input: &testing::BudgetedPlanInput) -> PlanReport {
    use cuteafd_loader_placement::{placement::planner::Location, placement::planner::Phase};
    let package = tempfile::tempdir().unwrap();
    let mut options = with_package(2, 6, package.path());
    // Isolate host phases; the automatic onboarding policy has its own test.
    options.layout.as_mut().unwrap().onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0));
    options.layout.as_mut().unwrap().host_cache_bytes = Some((1 << 30) + 123);
    let report = input.plan(&options).unwrap();
    assert!(report.fits, "{:?}", report.hints);
    assert_eq!(report.host_budget_bytes, (1 << 30) + 123);
    let host = report.host_ledger.as_ref().unwrap();
    let cfg = crate::families::muse_spark::MuseSparkConfig::from_hf(&input.checkpoint().config).unwrap();
    let chunk = (256u64 << 20).max(crate::placement::families::muse_spark::mark_bytes(&cfg, 1));
    assert_eq!(host.host_budget_bytes, ((1u64 << 30) + 123) / chunk * chunk,
        "only whole retained chunks allocate");
    for group in ["transport/rdma-rings", "transport/egress", "spark-intake", "token selector"] {
        assert!(host.items.iter().any(|item| item.group == group), "missing {group}");
    }
    let ledger = report.phase_ledger.as_ref().unwrap();
    let budget = ledger.budgets.iter().find(|budget| budget.id == "host").unwrap();
    assert_eq!(budget.locations, [Location::HOST, Location::PINNED]);
    let load = ledger.phases.iter().find(|row| row.budget == "host" && row.phase == Phase::Load).unwrap();
    assert!(load.owned > 0);
    assert_eq!(load.opaque, 1536 << 20, "ordinary host allowance, without push staging");
    let ready = ledger.phases.iter().find(|row| row.budget == "host" && row.phase == Phase::Ready).unwrap();
    assert_eq!(ready.owned + ready.opaque, host.deferred_bytes + host.host_budget_bytes);
    assert_eq!(ready.opaque, 1536 << 20, "census-rounded ordinary host allowance");
    use cuteafd_loader_placement::{placement::planner::Allocation, placement::planner::Lifetime, placement::planner::PhaseOrder, placement::planner::driver_page_table_bytes};
    use cuteafd_loader_placement::{placement::planner::serving::ServingOwners, placement::planner::serving::SelectorOwners, placement::planner::serving::HostPrefixOwners};
    use crate::{families::muse_spark::core::CoreInventory, families::muse_spark::weight_layout::LayerLayout, families::muse_spark::weight_layout::native_mount_load};
    use cuteafd_core::memory_layout::Category;
    let opts = options.layout.as_ref().unwrap();
    let slots = opts.resolved_state_slots("muse_spark");
    let prefill = cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillPlan {
        unit_rows: report.prefill_unit_rows.unwrap(), waves: report.prefill_waves.unwrap(),
        span_rows: report.prefill_span_rows.unwrap() };
    let placement = report.solver_placement.as_ref().unwrap();
    let serving = ServingOwners {
        selector: SelectorOwners { location: Location::coordinator(1),
            capacity: crate::families::muse_spark::lane::HEAD_ROWS, vocab: cfg.vocab_size, device_sampling: true },
        prefix: HostPrefixOwners { quota_bytes: host.host_budget_bytes, chunk_bytes: chunk },
    }.allocations().unwrap();
    let mut pinned = serving.iter().filter(|owner| owner.location == Location::PINNED).cloned().collect::<Vec<_>>();
    let cutoff = crate::families::muse_spark::replies::Cutoff::with_formats(opts.muse_partial_bf16_max_rows,
        crate::families::muse_spark::replies::DEFAULT_BF16_MAX_ROWS, opts.spark_reply_formats).unwrap();
    let transport = crate::placement::families::muse_spark::host_transport(&cfg, prefill, cutoff, slots as usize, 6).unwrap();
    for (id, bytes) in [("rings", transport.rings), ("egress", transport.egress), ("intake", transport.intake)] {
        pinned.push(Allocation::buffer(id, Location::PINNED, bytes, Lifetime::RESIDENT, Category::Staging, id));
    }
    let core = CoreInventory::from_checkpoint(&cfg, input.checkpoint()).unwrap();
    let layouts = (0..cfg.layers).map(|layer| LayerLayout::ranks(&cfg, layer, 2, &core).unwrap()).collect::<Vec<_>>();
    for gpu in 0..2 {
        let mount = native_mount_load(layouts.iter().flat_map(|ranks| ranks[gpu].native.values())).unwrap();
        pinned.extend(mount.allocations(&format!("muse.native.load.{gpu}")).into_iter()
            .filter(|owner| owner.location == Location::PINNED));
    }
    for gpu in 0..2 {
        let id = format!("rtx{gpu}");
        let tails = placement.items[gpu].iter().filter(|item| item.group == "allocation granularity")
            .map(|item| item.bytes).sum::<u64>();
        use cuteafd_loader_placement::placement::planner::{SUB_MIB_POOL_GROUP, SM120_SHARED_REQUEST_BYTES,
            SM120_ALLOCATION_GRANULARITY_BYTES};
        let ready_pool = placement.items[gpu].iter().filter(|item| item.group.starts_with(SUB_MIB_POOL_GROUP))
            .map(|item| item.bytes).sum::<u64>();
        for row in ledger.phases.iter().filter(|row| row.budget == id) {
            // Before Warmup, the selector's small requests have not joined the resident pool.
            let absent = serving.iter().filter(|owner| owner.location == Location::coordinator(gpu as u8)
                && owner.bytes <= SM120_SHARED_REQUEST_BYTES
                && !owner.lifetime.contains(row.phase, PhaseOrder::TARGET_THEN_DRAFT)).map(|a| a.bytes).sum::<u64>();
            let pool = (ready_pool + absent) % SM120_ALLOCATION_GRANULARITY_BYTES;
            let mappings = pinned.iter().filter(|owner| owner.lifetime.contains(row.phase, PhaseOrder::TARGET_THEN_DRAFT))
                .map(|owner| driver_page_table_bytes(owner.bytes)).sum::<u64>().next_multiple_of(2 << 20);
            // The retired opaque runtime constant is replaced by the measured
            // driver stream slabs (`muse/driver-stream-slabs/gpuN`): the model
            // stream, the push loader's copy streams and the transient rotary
            // table builder, four live streams per 2 MiB slab (#1561).
            let peak_live = 1 + cuteafd_loader_placement::push_load::COPY_STREAMS as u64 + 1;
            let slabs = cuteafd_loader_placement::placement::planner::cuda_stream_slab_bytes(peak_live).unwrap();
            // The resident graph reserve (an untraced onboarding count charges the Muse x ranks envelope).
            let graphs = crate::serving_capacity::muse_graphs::policy(2, placement.onboard_layers, gpu, true, false).unwrap().bytes;
            assert_eq!(row.opaque, slabs + tails + pool + mappings + graphs,
                "stream slabs, allocation tails, small pool, pinned mappings and graphs on {id} at {:?}", row.phase);
        }
        let ready_mappings = pinned.iter().filter(|owner| owner.lifetime.contains(Phase::Ready, PhaseOrder::TARGET_THEN_DRAFT))
            .map(|owner| driver_page_table_bytes(owner.bytes)).sum::<u64>().next_multiple_of(2 << 20);
        assert_eq!(placement.items[gpu].iter().filter(|item|
            item.group == cuteafd_core::memory_layout::DRIVER_PAGE_TABLES_GROUP).map(|item| item.bytes).sum::<u64>(), ready_mappings);
    }
    options.layout.as_mut().unwrap().host_memory = Some((256 << 30, 26 << 30));
    let direct = input.plan(&options).unwrap();
    assert!(!direct.fits);
    assert!(direct.hints.iter().any(|hint| hint.what.contains("host")));
    assert!(!direct.hints.iter().any(|hint| hint.what.contains("reserve does not fit")));
    report
}

/// Each Spark's rings carry the shared Muse endpoint: the worst partial reply
/// per frame (one SEND), depth = prefill waves + the decode step, exactly the
/// bytes the endpoint seals; the frame stays under the NIC message limit.
fn spark_rings_carry_the_worst_partial_reply_frame(input: &testing::BudgetedPlanInput) {
    let mut options = with_layout(2, 6);
    options.layout.as_mut().unwrap().onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0));
    options.layout.as_mut().unwrap().pool_tokens = Some(262_144);
    options.layout.as_mut().unwrap().context_tokens = 262_144;
    let report = input.plan(&options).unwrap();
    check_spark_rings(&report);
}

fn check_spark_rings(report: &PlanReport) {
    use crate::{families::muse_spark::replies::max_rank_bytes, families::muse_spark::replies::Cutoff, families::muse_spark::replies::WideFormat};
    use crate::{placement::families::muse_spark::spark_endpoint, placement::families::muse_spark::NIC_MAX_MESSAGE_BYTES};
    let memory = report.memory_layout.as_ref().unwrap();
    let spark = memory.devices.iter().find(|d| d.kind == cuteafd_core::memory_layout::DeviceKind::Spark).unwrap();
    let rings = spark.items.iter().find(|item| item.group == "rdma rings").unwrap().bytes;
    let prefill = cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillPlan { unit_rows: 2752, waves: 3, span_rows: 8256 };
    let (endpoint, base) = spark_endpoint(prefill, Cutoff::new(64, 1).unwrap(), 16).unwrap();
    let geometry = cuteafd_core::ExpertGeometry::MUSE_SPARK;
    assert_eq!(rings, endpoint.ring_bytes(geometry, base).unwrap() as u64, "planner charges the sealed endpoint");
    let reply = max_rank_bytes(Cutoff::new(64, 1).unwrap(), 2752, 16, 8, 4096);
    assert_eq!(endpoint.partial_reply_bytes, Some(reply as u64));
    assert_eq!(endpoint.ring_depth, Some(4));
    let frame = endpoint.frame_bytes(geometry, base).unwrap();
    assert!(frame > 64 << 20 && frame < 100 << 20, "NVFP4 worst mix at 16 sequences: {frame}");
    // FP8 above the cutoff: the widest release mix still fits one RC message.
    let fp8 = spark_endpoint(prefill, Cutoff::with_wide(64, 1, WideFormat::Fp8).unwrap(), 16).unwrap().0;
    let fp8_frame = fp8.frame_bytes(geometry, base).unwrap();
    assert!(fp8_frame > frame && fp8_frame < NIC_MAX_MESSAGE_BYTES, "{fp8_frame}");
    eprintln!("muse Spark endpoint: NVFP4 frame {:.1} MiB, FP8 {:.1} MiB, rings {:.0} MiB per Spark",
        frame as f64 / 1048576.0, fp8_frame as f64 / 1048576.0, rings as f64 / 1048576.0);
}

#[test]
fn fused_bf16_experts_name_the_publication_to_serve() {
    // The BF16 release fuses each layer's experts into [256, ...] stacks.
    let dir = tempfile::tempdir().unwrap();
    let mut config = testing::muse_spark_config();
    config.as_object_mut().unwrap().remove("quantization_config");
    config.as_object_mut().unwrap().remove("audio_config");
    let (mut tensors, _) = testing::muse_spark_tensors(&[]);
    tensors.retain(|t| !t.0.ends_with(".trellis") && !t.0.ends_with(".suh") && !t.0.ends_with(".svh") && !t.0.ends_with(".mcg"));
    for layer in 0..62 {
        let p = format!("model.language_model.layers.{layer}");
        for (name, shape) in [("self_attn.q_proj", [8192, 8192]), ("self_attn.k_proj", [1024, 8192]),
            ("self_attn.v_proj", [1024, 8192]), ("self_attn.o_proj", [8192, 8192]),
            ("mlp.pre_expert_proj", [4096, 8192]), ("mlp.post_expert_proj", [8192, 4096])] {
            tensors.push(testing::t(format!("{p}.{name}.weight"), "BF16", &shape));
        }
    }
    tensors.push(testing::t("lm_head.weight", "BF16", &[202048, 8192]));
    let p = "model.language_model.layers.0";
    tensors.push(testing::t(format!("{p}.mlp.experts.gate_up_proj"), "BF16", &[256, 8192, 4096]));
    tensors.push(testing::t(format!("{p}.mlp.experts.down_proj"), "BF16", &[256, 4096, 4096]));
    testing::write_snapshot(dir.path(), &config, &tensors, None);
    let report = cuteafd_loader_plan::plan::testing::plan_with_families(dir.path(), &PlanOptions::default(), crate::FAMILIES).unwrap();
    let routed = report.components.iter().find(|c| c.component == Component::RoutedExpert).unwrap();
    assert!(routed.rejected > 0);
    assert!(report.hints.iter().any(|h| h.what.contains("EXL3 publication")), "{:?}", report.hints);
}

/// Onboarding needs the coordinator EXL3 package: without it automatic
/// placement keeps every layer on the Sparks and an explicit count is refused;
/// with it, a pair's TP2 workspace charges the package's executor workspace
/// beside the partial planes.
fn onboarding_follows_the_installed_package(input: &testing::BudgetedPlanInput) {
    let mut auto = with_layout(2, 6);
    auto.layout.as_mut().unwrap().host_cache_bytes = None;
    // An image whose manifest lacks the package beside it: the automatic placement
    // onboards (memory says it fits), so the plan refuses rather than going Spark-only.
    let broken = tempfile::tempdir().unwrap();
    let manifest = broken.path().join("PROGRAMS.json");
    std::fs::write(&manifest, b"{}").unwrap();
    let mut missing = auto.clone();
    missing.layout.as_mut().unwrap().workspace_manifest = Some(manifest);
    let refused = input.plan(&missing).unwrap();
    assert!(refused.solver_placement.is_none(), "a missing package must refuse, not degrade");
    assert!(refused.hints.iter().any(|h| h.what.contains("image lacks exl3-muse-k45/rtx-tp2; rebuild with the Muse \
        coordinator scope")), "{:?}", refused.hints);
    let mut all = missing.clone();
    all.layout.as_mut().unwrap().onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::All);
    let routed = input.expert_catalog().unwrap().routed_experts().routed_layers();
    assert_eq!(routed, all_layers().len());
    assert_eq!(all.layout.as_ref().unwrap().resolve_onboard(routed), Some(cuteafd_loader_placement::placement::Onboard::Layers(routed)));
    // Explicit 0 is a labelled measurement arm; it needs no package.
    let mut zero = missing.clone();
    zero.layout.as_mut().unwrap().onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0));
    assert_eq!(input.plan(&zero).unwrap().onboard_layers, Some(0));
    let package = tempfile::tempdir().unwrap();
    let manifest = testing::write_muse_exl3_capacities(package.path());
    let mut installed = auto.clone();
    installed.layout.as_mut().unwrap().workspace_manifest = Some(manifest.clone());
    let report = input.plan(&installed).unwrap();
    assert!(report.onboard_layers.is_some_and(|n| n > 0), "{:?}", report.hints);
    let catalog = input.expert_catalog().unwrap();
    let (_, workspace) = crate::placement::families::muse_spark::local_package(catalog, &manifest, 2, 2752).unwrap();
    let placed = report.solver_placement.as_ref().unwrap();
    let cfg = crate::families::muse_spark::MuseSparkConfig::from_hf(&testing::muse_spark_config()).unwrap();
    let partials = crate::placement::families::muse_spark::tp2_partial_bytes(&cfg, 2752) as u64;
    let tp2 = placed.tp2.as_ref().unwrap();
    assert!(tp2.peak_bytes.iter().all(|&bytes| bytes >= partials + workspace), "{:?} vs {}", tp2.peak_bytes, partials + workspace);
}

/// Automatic placement lands on 0 RTX layers only when memory says 0: with
/// no room for an onboarded layer, an image without the package still plans
/// (all-Spark), because the package was never the reason.
fn missing_package_is_harmless_only_when_memory_onboards_nothing(input: &testing::BudgetedPlanInput) {
    let broken = tempfile::tempdir().unwrap();
    let manifest = broken.path().join("PROGRAMS.json");
    std::fs::write(&manifest, b"{}").unwrap();
    // One RTX at the min card's declared context: the pool takes the GPU (onboarding 0).
    let mut one = with_layout(1, 6);
    one.layout.as_mut().unwrap().context_tokens = MIN_CARD_CONTEXT;
    one.layout.as_mut().unwrap().workspace_manifest = Some(manifest);
    let unpackaged = input.plan(&one).unwrap();
    let mut plain = with_layout(1, 6);
    plain.layout.as_mut().unwrap().context_tokens = MIN_CARD_CONTEXT;
    let bare = input.plan(&plain).unwrap();
    assert_eq!(bare.onboard_layers, Some(0), "{:?}", bare.hints);
    assert_eq!(unpackaged.onboard_layers, Some(0), "{:?}", unpackaged.hints);
    // It plans (the manifest only adds the image's loaded-code demand).
    assert!(unpackaged.solver_placement.as_ref().is_some_and(|p| p.pool_tokens > 0), "{:?}", unpackaged.hints);
}

/// The DFlash2 drafter is charged on the head GPU (it borrows the target head
/// there): its shared DFlash2 inventory plus the head scratch its target-head
/// launch owns. A drafter whose head softcap or multiplier differs from the
/// target's is refused by name (its logits would not be the target head's).
#[test]
fn drafter_is_charged_on_the_head_gpu_and_must_match_the_target_head() {
    check_drafter_admission(false);
}

#[test]
fn drafter_admission_full_rank_and_refusal_matrix() {
    check_drafter_admission(true);
}

fn check_drafter_admission(full: bool) {
    let dir = snapshot(&all_layers());
    let input = testing::BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    let radixark = include_str!("../../../../../cuteafd-family-muse-spark/src/families/muse_spark/fixtures/drafters/radixark.json");
    let drafter = tempfile::tempdir().unwrap();
    std::fs::write(drafter.path().join("config.json"), radixark).unwrap();
    let cfg = crate::families::muse_spark::MuseSparkConfig::from_hf(&testing::muse_spark_config()).unwrap();
    let config: serde_json::Value = serde_json::from_str(radixark).unwrap();
    let sms = cuteafd_loader_placement::placement::ArchContext::for_device("sm_120", cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES).sms;
    let expected = crate::placement::families::muse_spark::drafter_inventory(&cfg, &config, 16, 16, 202_112,
        u64::from(sms), cuteafd_core::GqaPlaneKvLayout::Fp8).unwrap();
    let nonweights = expected.owned - expected.weights.0 + expected.scratch + expected.head_scratch + expected.runtime;
    let arena = expected.arena(0, 1).unwrap();
    let arena_bytes = arena.bytes() as u64;
    let tail = arena_bytes.div_ceil(2 << 20) * (2 << 20) - arena_bytes;
    // RadixArk BF16, FP8 rings, 188 SMs, padded head. Ten ring tails,
    // activation, QKV, scratch and three logits planes round independently.
    assert_eq!(nonweights, 1_045_408_448);
    let tail = tail + 17_825_792;
    assert_eq!(expected.runtime, (16 * 8 * 4) as u64, "draft ids");
    assert_eq!(expected.head_scratch, (16 * 8 * (202_112 + 202_048) * 4) as u64);
    if full {
        let base = with_layout(2, 6);
        let mut with_draft = base.clone();
        with_draft.layout.as_mut().unwrap().muse_drafter_snapshot = Some(drafter.path().to_path_buf());
        let plain = input.plan(&base).unwrap();
        let drafted = input.plan(&with_draft).unwrap();
        let placed = drafted.solver_placement.as_ref().unwrap_or_else(|| panic!("{:?}", drafted.hints));
        let group = |gpu: usize| placed.items[gpu].iter().filter(|item| item.group == "Drafter").map(|item| item.bytes).sum::<u64>();
        assert_eq!(group(0), 0, "the drafter lives beside the head (GPU1)");
        assert_eq!(group(1), nonweights);
        let root_bytes = |placement: &cuteafd_loader_placement::placement::Placement, gpu: usize|
            placement.items[gpu].iter().filter(|item| item.group == "weight arena").map(|item| item.bytes).sum::<u64>();
        let plain_placed = plain.solver_placement.as_ref().unwrap();
        assert_eq!(root_bytes(placed, 0), root_bytes(plain_placed, 0));
        assert_eq!(root_bytes(placed, 1) - root_bytes(plain_placed, 1), arena_bytes);
        let tails = |placement: &cuteafd_loader_placement::placement::Placement, gpu: usize|
            placement.items[gpu].iter().filter(|item| item.group == "allocation granularity").map(|item| item.bytes).sum::<u64>();
        assert_eq!(tails(placed, 1) - tails(plain_placed, 1), tail);
        // The drafter's charge displaces KV pages or routed-layer onboarding, never neither:
        // with every onboarding count charging the same graph reserve, the solver may trade
        // onboarded layers for pool once the drafter takes its bytes.
        assert!(placed.onboard_layers <= plain_placed.onboard_layers);
        if placed.onboard_layers == plain_placed.onboard_layers {
            assert!(placed.pool_tokens <= plain_placed.pool_tokens);
        }
    }
    // One RTX cannot reach the pool cap: the exact drafter charge must displace KV pages.
    let mut single = with_layout(1, 6);
    single.layout.as_mut().unwrap().context_tokens = MIN_CARD_CONTEXT;
    let mut single_draft = single.clone();
    single_draft.layout.as_mut().unwrap().muse_drafter_snapshot = Some(drafter.path().to_path_buf());
    let single_plain = input.plan(&single).unwrap();
    let single_drafted = input.plan(&single_draft).unwrap();
    assert!(single_plain.fits && single_drafted.fits, "{:?}", single_drafted.hints);
    let memory = single_plain.memory_layout.as_ref().unwrap();
    let device = memory.devices.iter().find(|device|
        device.kind == cuteafd_core::memory_layout::DeviceKind::Rtx).unwrap();

    let draft_device = single_drafted.memory_layout.as_ref().unwrap().devices.iter().find(|device|
        device.kind == cuteafd_core::memory_layout::DeviceKind::Rtx).unwrap();
    assert_eq!(draft_device.items.iter().filter(|item| item.group == "Drafter").map(|item| item.bytes).sum::<u64>(), nonweights);
    let fixed = |device: &cuteafd_core::memory_layout::DeviceLayout| device.items.iter()
        .filter(|item| item.group != "full-layer KV (paged K+V records)").map(|item| item.bytes).sum::<u64>();
    use cuteafd_loader_placement::placement::planner::{SUB_MIB_POOL_GROUP, SM120_SHARED_REQUEST_BYTES};
    let pool = |device: &cuteafd_core::memory_layout::DeviceLayout| device.items.iter()
        .filter(|item| item.group.starts_with(SUB_MIB_POOL_GROUP)).map(|item| item.bytes).sum::<u64>();
    let combine = device.items.iter().find(|item| item.group == "Muse Spark combine tables").unwrap().bytes;
    // #20091 measured one combine allocation. The planner also reserves the
    // 64-row selector output and device sampler from Warmup onward.
    assert_eq!(combine, 99_648);
    let sampler = cuteafd_core::target_sampler_allocations(64, cfg.vocab_size).unwrap().into_iter()
        .filter(|owner| !owner.pinned && owner.bytes as u64 <= SM120_SHARED_REQUEST_BYTES)
        .map(|owner| owner.bytes as u64).sum::<u64>();
    let small = combine + 64 * 12 + sampler;
    assert_eq!(pool(device), (2 << 20) - small);
    assert_eq!(pool(draft_device), (4 << 20) - small - 2_075_328);
    let charged = nonweights + arena_bytes + tail + pool(draft_device) - pool(device);
    assert_eq!(fixed(draft_device) - fixed(device), charged);
    let page_rows = crate::families::muse_spark::cache::PAGE_ROWS;
    let record_bytes = crate::families::muse_spark::cache::DEFAULT_KV.record_bytes(cfg.kv_heads, cfg.head_dim);
    let page_bytes = (record_bytes * cfg.full_layers()) as u64 * page_rows;
    let context = cuteafd_loader_placement::placement::ArchContext::for_device("sm_120", device.capacity_bytes).context_bytes;
    let available = device.capacity_bytes - context - fixed(device);
    assert_eq!(memory.pool_tokens, available / page_bytes * page_rows);
    let displaced_pages = available / page_bytes - (available - charged) / page_bytes;
    assert!(displaced_pages > 0);
    assert_eq!(memory.pool_tokens - single_drafted.memory_layout.as_ref().unwrap().pool_tokens,
        displaced_pages * page_rows, "drafter bytes displace exactly the whole-page KV difference");
    // Direct production validation of the exact head/window contract; the
    // full tier also checks both CLI planner diagnostics.
    let mut with_draft = with_layout(2, 6);
    with_draft.layout.as_mut().unwrap().muse_drafter_snapshot = Some(drafter.path().to_path_buf());
    let assert_refuses = |other: serde_json::Value, message: &str| {
        let error = crate::placement::families::muse_spark::drafter_inventory(&cfg, &other, 16, 16, 202_112,
            u64::from(sms), cuteafd_core::GqaPlaneKvLayout::Fp8).err().unwrap().to_string();
        assert!(error.contains(message), "{error}");
        if full {
            std::fs::write(drafter.path().join("config.json"), other.to_string()).unwrap();
            let refused = input.plan(&with_draft).unwrap();
            assert!(refused.hints.iter().any(|h| h.what.contains(message)), "{:?}", refused.hints);
        }
    };
    let mut other: serde_json::Value = config.clone();
    other["dflash_config"]["output_multiplier"] = serde_json::json!(0.125);
    assert_refuses(other, "softcap/output_multiplier differ");
    for window in [serde_json::json!(1024), serde_json::Value::Null] {
        let mut other = config.clone();
        other["sliding_window"] = window;
        assert_refuses(other, "ring holds 2048");
    }
    for report in [&single_plain, &single_drafted] {
        let placed = report.solver_placement.as_ref().unwrap();
        assert!(placed.items[0].iter().all(|item| item.group != "Muse native target/drafter head workspace"));
        assert!(placed.items[0].iter().all(|item| !item.group.starts_with("BLAS device initialization")));
    }
}

/// An explicitly requested tower with no executable device is a first typed
/// refusal that names the tower and the requested placement. Auto never lands
/// here: its domain always closes with the Off option.
#[test]
fn muse_media_explicit_refusal_full_matrix() {
    let dir = tempfile::tempdir().unwrap();
    testing::write_muse_media_snapshot(dir.path(), &all_layers());
    let input = testing::BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    explicit_unplaceable_tower_is_refused_by_name(&input);
}

fn explicit_unplaceable_tower_is_refused_by_name(input: &testing::BudgetedPlanInput) {
    let case = |vision: MediaMode, audio: MediaMode| {
        let mut options = with_layout(1, 6);
        let layout = options.layout.as_mut().unwrap();
        layout.context_tokens = 4096;
        layout.pool_tokens = Some(4096);
        options.vision = vision;
        options.audio = audio;
        input.plan(&options).unwrap()
    };
    // Eight vision replicas cannot exist on one RTX; a rank-8 audio copy cannot
    // exist across six Sparks.
    let refused = case(MediaMode::Rtx(Some(8)), MediaMode::Off);
    assert!(!refused.fits && !refused.placement_supported, "{:?}", refused.hints);
    assert!(refused.encoder.as_ref().unwrap().reason.contains("not admitted"));
    assert!(refused.audio_encoder.as_ref().unwrap().reason.contains("not admitted"));
    assert!(refused.hints.iter().any(|hint| hint.what
        .contains("requested vision tower (Rtx(Some(8))) has no executable device")), "{:?}", refused.hints);
    let refused = case(MediaMode::Off, MediaMode::Spark(Some(8)));
    assert!(!refused.fits && !refused.placement_supported, "{:?}", refused.hints);
    assert!(refused.hints.iter().any(|hint| hint.what
        .contains("requested audio tower (Spark(Some(8))) has no executable device")), "{:?}", refused.hints);
}

fn media_auto_off_disables_component_bytes(input: &testing::BudgetedPlanInput) {
    // Force Auto through Off without changing the text inventory: impossible
    // replica count eliminates Sparks; a capacity just above the text-only
    // layout leaves no room for either tower.
    let mut options = with_layout(1, 6);
    options.vision = MediaMode::Off;
    options.audio = MediaMode::Off;
    let opts = options.layout.as_mut().unwrap();
    opts.concurrency = 16;
    opts.context_tokens = 4096;
    opts.pool_tokens = Some(4096);
    opts.onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0));
    let text = input.plan(&options).unwrap();
    let used = text.memory_layout.as_ref().unwrap().devices[0].used_bytes();
    options.vision = MediaMode::Auto;
    options.audio = MediaMode::Auto;
    // The ledger excludes the baseline CUDA context deducted by GpuBudget.
    let context = cuteafd_loader_placement::placement::ArchContext::for_device("sm_120", used).context_bytes;
    options.layout.as_mut().unwrap().rtx_bytes = vec![used + context + 1024];
    options.layout.as_mut().unwrap().vision_replicas = 9;
    // Audio has one copy, so remove its Spark candidate by retaining only the
    // text's exact Spark allocation budget.
    let spark_used = text.memory_layout.as_ref().unwrap().devices.iter()
        .filter(|d| d.kind == cuteafd_core::memory_layout::DeviceKind::Spark)
        .map(|d| d.used_bytes()).max().unwrap();
    options.layout.as_mut().unwrap().spark_allocation_budget_bytes = Some(spark_used);
    let off = input.plan(&options).unwrap();
    assert!(off.fits, "{:?}", off.hints);
    assert_eq!(off.encoder.as_ref().unwrap().kind, cuteafd_loader_plan::plan::encoder::EncoderKind::Off);
    assert_eq!(off.audio_encoder.as_ref().unwrap().kind, cuteafd_loader_plan::plan::encoder::EncoderKind::Off);
    assert_eq!(off.memory_layout.as_ref().unwrap().pool_tokens, 4096);
    for option in ["VISION", "AUDIO"] {
        assert_eq!(off.hints.iter().filter(|hint| hint.what.starts_with(&format!("{option}=auto turned the tower off"))).count(), 1,
            "{:?}", off.hints);
    }
    assert!(plan::render(&off).contains("Muse axial/window attention"));
    assert!(off.disabled_media_bytes > 0, "{:?}", off.hints);
    for component in [Component::Vision, Component::Audio] {
        let component = off.components.iter().find(|c| c.component == component).unwrap();
        assert_eq!(component.status, Status::Disabled);
        assert_eq!(component.bytes, 0);
    }
}

#[test]
fn coordinator_media_hash_includes_vision_and_pcm_tensor_headers() {
    let dir = tempfile::tempdir().unwrap();
    testing::write_muse_media_snapshot(dir.path(), &[0]);
    let hash = || {
        let checkpoint = cuteafd_loader_plan::plan::files::open_coordinator_with_families(crate::FAMILIES, dir.path(), false, false).unwrap();
        assert!(checkpoint.tensors.iter().all(|t| !t.meta.name.starts_with("model.audio_tower.")
            && !cuteafd_loader_io::media::muse_vision::is_tensor(&t.meta.name)));
        testing::BudgetedPlanInput::from_checkpoint_with_families(checkpoint, crate::FAMILIES).plan(&PlanOptions {
            vision: MediaMode::Off, audio: MediaMode::Off,
            placement: ExpertPlacement::from_spark_ranks(6), ..Default::default()
        }).unwrap().encoder_plan_hash
    };
    let mut previous = hash();
    let path = dir.path().join("model-00000.safetensors");
    // Change only a tower header, not config or text tensors. F16 has the same
    // storage extent as BF16; disabled towers do not require runnable numerics.
    for prefix in ["model.vision", "model.audio_tower."] {
        use std::io::{Read, Seek, Write};
        let mut file = std::fs::OpenOptions::new().read(true).write(true).open(&path).unwrap();
        let mut length = [0; 8];
        file.read_exact(&mut length).unwrap();
        let mut bytes = vec![0; u64::from_le_bytes(length) as usize];
        file.read_exact(&mut bytes).unwrap();
        let mut header: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        let name = header.as_object().unwrap().keys().find(|name| name.starts_with(prefix)).unwrap().clone();
        header[&name]["dtype"] = serde_json::json!("F16");
        let mut updated = serde_json::to_vec(&header).unwrap();
        assert!(updated.len() <= bytes.len());
        updated.resize(bytes.len(), b' ');
        file.seek(std::io::SeekFrom::Start(8)).unwrap();
        file.write_all(&updated).unwrap();
        let next = hash();
        assert_ne!(previous, next, "{prefix}");
        previous = next;
    }
}

fn host_transport_uses_resolved_small_and_large_card_slots_only(input: &testing::BudgetedPlanInput, cards: &[(u64, u64)]) {
    let cfg = crate::families::muse_spark::MuseSparkConfig::from_hf(&testing::muse_spark_config()).unwrap();
    for &(bytes, slots) in cards {
        let mut options = with_layout(1, 6);
        options.layout.as_mut().unwrap().rtx_bytes = vec![bytes];
        options.layout.as_mut().unwrap().context_tokens = 1024;
        options.layout.as_mut().unwrap().pool_tokens = Some(1024);
        options.layout.as_mut().unwrap().onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0));
        let report = input.plan(&options).unwrap();
        let opts = options.layout.as_ref().unwrap();
        assert_eq!(opts.resolved_state_slots("muse_spark"), slots);
        let unit_rows = report.prefill_unit_rows.unwrap();
        let waves = report.prefill_waves.unwrap();
        let shape = cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillPlan { unit_rows, waves, span_rows: unit_rows * waves };
        let cutoff = crate::families::muse_spark::replies::Cutoff::with_formats(opts.muse_partial_bf16_max_rows,
            crate::families::muse_spark::replies::DEFAULT_BF16_MAX_ROWS, opts.spark_reply_formats).unwrap();
        let expected = crate::placement::families::muse_spark::host_transport(&cfg, shape, cutoff, slots as usize, 6).unwrap();
        let host = report.host_ledger.as_ref().unwrap_or_else(|| panic!("{bytes} B card: {:?}", report.hints));
        for (name, bytes) in [("transport/rdma-rings", expected.rings), ("transport/egress", expected.egress),
            ("spark-intake", expected.intake)] {
            assert_eq!(host.items.iter().find(|item| item.group == name).unwrap().bytes, bytes, "{name}");
        }
        assert!(host.items.iter().all(|item| !matches!(item.group.as_str(),
            "workspace/router" | "staging/tables-and-sync")));
    }
}

/// The family's epilogue declaration is what sizes the Spark workspace: Muse
/// Spark replies per-expert partials, so its executors never allocate the
/// weighted sum's token output, while every sum-epilogue family still does.
#[test]
fn routed_experts_declare_the_partial_reply_epilogue() {
    use cuteafd_loader_placement::serving_capacity::Exl3Epilogue;
    let dir = snapshot(&all_layers());
    let input = testing::BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    let catalog = input.expert_catalog().unwrap();
    assert!(catalog.exl3().is_some());
    let first = catalog.routed_experts().first_layer;
    assert_eq!(first, all_layers()[0]);
    assert!(catalog.per_expert_output_norm());
    assert_eq!(Exl3Epilogue::for_catalog(catalog), Exl3Epilogue::PartialReplies);
    assert!(!Exl3Epilogue::PartialReplies.allocates("output"));
    assert!(Exl3Epilogue::Sum.allocates("output"));
}

fn kv_formats_price_exact_pool_ring_marks_and_lane_without_duplicate_scales(input: &testing::BudgetedPlanInput) {
    use crate::families::muse_spark::cache::PAGE_ROWS;
    use cuteafd_core::GqaRowKvLayout;
    let package = tempfile::tempdir().unwrap();
    for (gpus, sparks, format) in [(1usize, 4, GqaRowKvLayout::Bf16), (2, 6, GqaRowKvLayout::Fp8)] {
        let mut options = with_package(gpus, sparks, package.path());
        let layout = options.layout.as_mut().unwrap();
        layout.pool_tokens = Some(262144);
        layout.context_tokens = 131072;
        layout.concurrency = 16;
        layout.onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0));
        layout.host_cache_bytes = Some(0);
        layout.prefix_slots = Some(1);
        options.layout.as_mut().unwrap().muse_kv = format.into();
        let report = input.plan(&options).unwrap();
        assert!(report.fits, "{gpus} {format:?}: {:?}", report.hints);
        let placed = report.solver_placement.as_ref().unwrap();
        assert_eq!(placed.pool_tokens, 262144);
        let planes = placed.items[0].iter().find(|item| item.group == "Muse Spark partial reply planes").unwrap();
        let plane = planes.bytes / sparks as u64;
        let expected = (plane.div_ceil(2 << 20) * (2 << 20) - plane) * sparks as u64;
        assert!(expected > 0);
        for (rank, items) in placed.items.iter().enumerate() {
            let tails = items.iter().filter(|item| item.format.starts_with("muse.partial_planes.tail "))
                .map(|item| item.bytes).collect::<Vec<_>>();
            assert_eq!(tails, if rank == 0 { vec![expected] } else { vec![] });
        }
        let record = format.record_bytes(16 / gpus, 64) as u64;
        for rank in 0..gpus {
            let group = |prefix: &str| placed.items[rank].iter().filter(|item| item.group.starts_with(prefix))
                .map(|item| item.bytes).sum::<u64>();
            assert_eq!(group("full-layer KV"), 262144 * 16 * record);
            assert_eq!(group("sliding rings"), 46 * 2112 * 16 * record);
            let expected_marks = cuteafd_core::remote_arena::dmabuf_overalloc_bytes(
                (46 * 2048 * record).max(256) as usize,
                cuteafd_core::remote_arena::REMOTE_ARENA_DMABUF_ALIGN,
            )
            .unwrap() as u64;
            assert_eq!(group("Muse exact sliding marks"), expected_marks);
            assert_eq!(group("Muse KV FP32 scale plane"), 0, "aliases never add a charge");
            let cfg = crate::families::muse_spark::MuseSparkConfig::from_hf(&testing::muse_spark_config()).unwrap();
            let shape = report.prefill_unit_rows.unwrap() as usize;
            let waves = report.prefill_waves.unwrap() as usize;
            let lane = crate::families::muse_spark::lane::LanePlanes::with_format(&cfg, gpus, shape, waves, format).unwrap();
            assert_eq!(group("Muse lane planes"), lane.bytes().unwrap() as u64);
            let tail = |bytes: u64| if bytes > 1 << 20 { bytes.next_multiple_of(2 << 20) - bytes } else { 0 };
            let check = |id: &str, expected: u64| {
                let charges = placed.items[rank].iter().filter(|item| item.format.starts_with(&format!("{id}.tail ")))
                    .map(|item| item.bytes).collect::<Vec<_>>();
                assert_eq!(charges, if expected > 0 { vec![expected] } else { vec![] }, "{id} rank {rank}");
            };
            for (name, label) in [("rings", "sliding rings"), ("marks", "Muse exact sliding marks"),
                ("lane_planes", "Muse lane planes"), ("attention_scratch", "Muse attention split scratch"),
                ("step_tables", "Muse step metadata")] {
                check(&format!("muse.{name}.{rank}"), tail(group(label)));
            }
            let trimmed = report.decode_rows as u64 * cfg.vocab_size as u64 * 4;
            check("muse.head_logits", if rank + 1 == gpus {
                tail(group("Muse head logits") - trimmed) + tail(trimmed)
            } else { 0 });
        }
        assert_eq!(record * PAGE_ROWS % 16, 0);
    }
}

// The daemon's merge gate compares 128-row plan/startup placement exactly.
// Retain the full 64-to-128 differential integration on the release gate.
#[test]
fn decode_rows_128_prices_wider_head_selector_and_spark_decode_owner() {
    let dir = snapshot(&all_layers());
    let input = testing::BudgetedPlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    let package = tempfile::tempdir().unwrap();
    for (gpus, sparks) in [(2usize, 6)] {
        let mut opt64 = with_package(gpus, sparks, package.path());
        opt64.layout.as_mut().unwrap().concurrency = 16;
        opt64.layout.as_mut().unwrap().onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0));
        opt64.layout.as_mut().unwrap().pool_tokens = Some(262_144);
        opt64.layout.as_mut().unwrap().context_tokens = 262_144;
        if gpus == 1 { opt64.layout.as_mut().unwrap().context_tokens = MIN_CARD_CONTEXT; }
        let mut opt128 = opt64.clone();
        opt128.decode_rows = Some(128);
        let r64 = input.plan(&opt64).unwrap();
        let r128 = input.plan(&opt128).unwrap();
        assert!(r64.fits && r128.fits, "{gpus}+{sparks}: {:?} / {:?}", r64.hints, r128.hints);
        assert_eq!((r64.decode_rows, r128.decode_rows), (64, 128));
        let p64 = r64.solver_placement.as_ref().unwrap();
        let p128 = r128.solver_placement.as_ref().unwrap();
        let head = gpus - 1;
        let head_bytes = |p: &cuteafd_loader_placement::placement::Placement| p.items[head].iter()
            .find(|item| item.group == "Muse head logits").unwrap().bytes;
        assert_eq!(head_bytes(p128), head_bytes(p64) * 2, "{gpus}+{sparks}: head logits double at 128");
        let cfg = crate::families::muse_spark::MuseSparkConfig::from_hf(&testing::muse_spark_config()).unwrap();
        for rank in 0..gpus {
            let attn_bytes = |p: &cuteafd_loader_placement::placement::Placement| p.items[rank].iter()
                .find(|item| item.group == "Muse attention split scratch").unwrap().bytes;
            let expected64 = crate::families::muse_spark::lane::attention_scratch_for_formats(
                &cfg, gpus, 64, crate::families::muse_spark::cache::DEFAULT_KV,
                crate::families::muse_spark::cache::DEFAULT_KV).unwrap() as u64;
            assert_eq!(attn_bytes(p64), expected64, "{gpus}+{sparks} rank {rank}: 64-row split scratch");
            assert_eq!(attn_bytes(p128), expected64 * 2, "{gpus}+{sparks} rank {rank}: 128-row split scratch doubles");
        }
        let spark_owners = |r: &PlanReport| r.memory_layout.as_ref().unwrap().devices.iter()
            .find(|d| d.kind == cuteafd_core::memory_layout::DeviceKind::Spark).unwrap()
            .items.iter().filter(|i| i.group == "execution owners").map(|i| i.bytes).sum::<u64>();
        assert!(spark_owners(&r128) > spark_owners(&r64), "{gpus}+{sparks}: Spark decode owner grows 80->256");
    }
}


fn decode_rows_over_128_refuses(input: &testing::BudgetedPlanInput) {
    let package = tempfile::tempdir().unwrap();
    let mut options = with_package(2, 6, package.path());
    let layout = options.layout.as_mut().unwrap();
    layout.concurrency = 32;
    layout.onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0));
    layout.pool_tokens = Some(262_144);
    layout.context_tokens = 262_144;
    options.decode_rows = Some(256);
    assert!(input.plan(&options).is_err());
}
