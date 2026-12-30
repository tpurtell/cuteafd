use super::*;
use cuteafd_loader_placement::plan::format::QuantOperand;

/// The official config.json at 96ea0a85: text configuration plus its vision and quantization sections.
fn official() -> serde_json::Value {
    let mut config: serde_json::Value =
        serde_json::from_str(include_str!("../../../../../cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json")).unwrap();
    let excerpt: serde_json::Value =
        serde_json::from_str(include_str!("../../../../../cuteafd-loader/tests/fixtures/qwen4_moe_fp8_first_expert.json")).unwrap();
    config["vision_config"] = excerpt["vision_config"].clone();
    config["quantization_config"] = excerpt["quantization_config"].clone();
    config
}

fn checkpoint(config: serde_json::Value) -> Checkpoint {
    Checkpoint { view: None, snapshot: "/model".into(), config, quantize_config: None,
        weight_map: Default::default(), tensors: Vec::new(), missing_shards: Vec::new(), shard_bytes: 0 }
}

fn bf16(logical: &[usize]) -> QuantOperand {
    QuantOperand { encoding: Encoding::Bf16, container: "BF16".into(), logical: logical.to_vec(),
        stored: logical.to_vec(), scale: None, global_scale: None, input_scale: None, companions: Vec::new(),
        expert_scale: None }
}

#[test]
fn qwen4_moe_descriptor_is_registered_and_detected_alone() {
    let family = crate::FAMILIES.iter().copied().find(|f| f.id() == "qwen4_moe")
        .expect("qwen4_moe is registered");
    let moe = checkpoint(official());
    assert_eq!(crate::FAMILIES.iter().copied().find(|f| f.detect(&moe)).map(|f| f.id()), Some("qwen4_moe"));
    assert_eq!(crate::FAMILIES.iter().filter(|f| f.detect(&moe)).count(), 1);
    let flash = checkpoint(crate::plan::testing::qwen4_config(48));
    assert_eq!(crate::FAMILIES.iter().copied().find(|f| f.detect(&flash)).map(|f| f.id()), Some("qwen4"));
    assert!(!family.detect(&flash));
    assert_eq!(family.runtime(), RuntimeStatus::Serving);
    assert!(matches!(family.decode_lanes(), cuteafd_loader_plan::plan::decode_lanes::LaneSupport::One { reason } if reason.contains("#744")));
    assert_eq!(family.decode_rows().max_for_gpus(1), 64);
    assert_eq!(family.decode_rows().max_for_gpus(2), 64);
    assert_eq!(family.spark_decode(), Some(cuteafd_loader_plan::plan::spark_executions::SparkDecode { rows: 64 }));
    let limits = family.prefill_limits();
    assert_eq!((limits.max_waves, limits.max_unit_rows, limits.capacities), (4, 4096, &CAPACITIES[..]));
    assert_eq!(CAPACITIES, [64, 128, 2048, 2752, 4096]);
    let local_limits = prefill_limits(true);
    assert_eq!((local_limits.max_waves, local_limits.max_unit_rows, local_limits.capacities), (1, 4096, &CAPACITIES[..]));
    assert!(family.optional(Component::Speculator) && family.optional(Component::Vision));
    assert!(!family.optional(Component::RoutedExpert));
    // Shared QwenEncoders plan admission + host media cache headroom are wired together.
    assert!(family.media_cache_headroom());
}

#[test]
fn cache_geometry_covers_1rtx_2rtx_mtp_and_all_five_kv_formats() {
    use cuteafd_loader_placement::{serving_capacity::CacheOptions, serving_capacity::KvPlacement};
    use cuteafd_core::{GqaRowServingLayout, PhysicalKvLayout};
    let model = QWEN4_MOE.open(&checkpoint(official())).unwrap();
    for &kv in GqaRowServingLayout::ALL {
        for mtp in [0usize, 1] {
            let mut opts = CacheOptions::default();
            opts.coordinator_ranks = 1;
            opts.native_mtp_layers = mtp;
            opts.qwen_kv = kv;
            let single = model.cache_geometry(opts).unwrap().expect("1-RTX cache geometry");
            assert_eq!(single.ranks.len(), 1);
            assert!(single.ranks[0].persistent_unit_bytes > 0);

            opts.coordinator_ranks = 2;
            let dual = model.cache_geometry(opts).unwrap().expect("2-RTX cache geometry");
            assert_eq!(dual.ranks.len(), 2);
            assert_eq!(dual.placement, KvPlacement::PartitionedLayers);
            assert_eq!(
                dual.ranks.iter().map(|r| r.persistent_unit_bytes).sum::<u64>(),
                single.ranks[0].persistent_unit_bytes
            );
            assert_eq!(
                dual.ranks.iter().map(|r| r.active_state_per_sequence_bytes).sum::<u64>(),
                single.ranks[0].active_state_per_sequence_bytes
            );
            assert_eq!(
                dual.ranks.iter().map(|r| r.retained_mark_bytes).sum::<u64>(),
                single.ranks[0].retained_mark_bytes
            );
        }
    }
    // Dual-rank `cache_geometry` reports an illustrative balanced midpoint cut;
    // any solver-selected contiguous cut preserves the exact same aggregate totals.
    let cfg = Qwen4MoeFp8::configuration(&official()).unwrap();
    let mut opts = CacheOptions::default();
    opts.coordinator_ranks = 2;
    opts.native_mtp_layers = 1;
    let midpoint = model.cache_geometry(opts).unwrap().expect("2-RTX midpoint");
    for cut in [1usize, 13, 27, 39] {
        let owners: Vec<_> = (0..cfg.layers).map(|layer| usize::from(layer >= cut)).collect();
        let solved = crate::serving_capacity::qwen_graphs::qwen_cache_geometry_placed_rows(
            &cfg, &owners, true, opts.qwen_kv, 64,
        )
        .unwrap();
        assert_eq!(
            solved.ranks.iter().map(|r| r.persistent_unit_bytes).sum::<u64>(),
            midpoint.ranks.iter().map(|r| r.persistent_unit_bytes).sum::<u64>()
        );
        assert_eq!(
            solved.ranks.iter().map(|r| r.active_state_per_sequence_bytes).sum::<u64>(),
            midpoint.ranks.iter().map(|r| r.active_state_per_sequence_bytes).sum::<u64>()
        );
        assert_eq!(
            solved.ranks.iter().map(|r| r.retained_mark_bytes).sum::<u64>(),
            midpoint.ranks.iter().map(|r| r.retained_mark_bytes).sum::<u64>()
        );
        // Individual per-rank splits differ for asymmetric solved cuts.
        assert_ne!(solved.ranks[0].persistent_unit_bytes, midpoint.ranks[0].persistent_unit_bytes);
    }
    let mut bad_ranks = CacheOptions::default();
    bad_ranks.coordinator_ranks = 3;
    assert!(model.cache_geometry(bad_ranks).is_err());
    let mut bad_mtp = CacheOptions::default();
    bad_mtp.native_mtp_layers = 2;
    assert!(model.cache_geometry(bad_mtp).is_err());
}

#[test]
fn open_parses_the_official_geometry_and_refuses_other_publications() {
    let model = QWEN4_MOE.open(&checkpoint(official())).unwrap();
    let spec = model.spec();
    assert_eq!((spec.family, spec.hidden, spec.vocab, spec.layers.len()), ("qwen4_moe", 2048, 248320, 40));
    let moe = spec.moe.as_ref().unwrap();
    assert_eq!((moe.experts, moe.top_k, moe.intermediate, moe.shared_intermediate), (256, 8, 512, 512));
    assert_eq!(spec.layers.iter().filter(|l| l.attention == AttentionKind::GatedDeltaNet).count(), 30);
    assert!(matches!(spec.speculator, Some(SpeculatorSpec::NativeMtp { layers: 1 })));
    assert_eq!(spec.tables[0].layers, [1]);
    assert!(model.contract_admission());
    assert!(model.accepts(&TensorRole::new(Component::Speculator), "mtp.fc_hidden", &mut bf16(&[2048, 2048])).is_ok());
    assert!(model.accepts(&TensorRole::new(Component::Speculator), "mtp.layers.1.self_attn.q_proj", &mut bf16(&[8192, 2048])).is_err());
    let mut norm = bf16(&[8192]);
    assert!(model.accepts(&TensorRole::layer(Component::Norm, 0), "model.language_model.layers.0.input_layernorm",
        &mut norm).is_ok());
    let mut merger = bf16(&[2048, 4608]);
    assert!(model.accepts(&TensorRole::new(Component::Vision), "model.visual.merger.linear_fc2", &mut merger).is_ok());
    let mut merger = bf16(&[2560, 4608]);
    assert!(model.accepts(&TensorRole::new(Component::Vision), "model.visual.merger.linear_fc2", &mut merger).is_err());
    assert!(model.experts(&bf16(&[512, 2048])).is_none());
    // The descriptor reads the same strict configuration as the header inventory.
    let mut other = official();
    other["quantization_config"]["weight_block_size"] = serde_json::json!([64, 64]);
    assert!(QWEN4_MOE.open(&checkpoint(other)).is_err());
    let mut other = official();
    other["text_config"]["num_experts"] = 512.into();
    assert!(QWEN4_MOE.open(&checkpoint(other)).is_err());
}

#[test]
fn routed_tensors_classify_per_expert() {
    let spec = QWEN4_MOE.open(&checkpoint(official())).unwrap().spec().clone();
    for (name, component, layer) in [
        ("model.language_model.layers.7.mlp.experts.255.down_proj.weight", Component::RoutedExpert, Some(7)),
        ("model.language_model.layers.7.mlp.shared_expert_gate.weight", Component::SharedExpert, Some(7)),
        ("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_3.weight", Component::MappedTable, Some(1)),
        ("mtp.layers.0.mlp.experts.3.gate_proj.weight", Component::SpeculatorExpert, None),
        ("model.visual.blocks.0.attn.qkv.bias", Component::Vision, None),
    ] {
        let role = QWEN4_MOE.classify(&spec, name).unwrap();
        assert_eq!((role.component, role.layer), (component, layer), "{name}");
    }
}

#[test]
fn placement_needs_the_sealed_kit_beside_the_manifest() {
    let dir = tempfile::tempdir().unwrap();
    let manifest = dir.path().join("PROGRAMS.json");
    assert_eq!(placement::program_kit(Some(&manifest)).err(), Some(dir.path().join("qwen4moe")));
    std::fs::create_dir(dir.path().join("qwen4moe")).unwrap();
    let kit = placement::program_kit(Some(&manifest)).unwrap();
    assert_eq!(kit.root(), dir.path().join("qwen4moe"));
    // An empty kit refuses: every role and core receipt is digest-pinned.
    assert!(kit.open(false).is_err());
}

#[test]
fn offline_layout_threads_all_five_kv_formats_and_keeps_forecast_budgets() {
    use cuteafd_loader_placement::placement::planner::Baseline;
    use cuteafd_loader_plan::plan::layout::LayoutOptions;
    use cuteafd_core::{GqaRowServingLayout, PhysicalKvLayout};
    let cfg = Qwen4MoeFp8::configuration(&official()).unwrap();
    for &kv in GqaRowServingLayout::ALL {
        let mut opts = LayoutOptions::default();
        opts.qwen_kv = kv;
        opts.rtx_bytes = vec![96 << 30, 96 << 30];
        let shape = placement::build_shape(&cfg, &opts, 4, 2752, 3, cuteafd_loader_placement::placement::AttentionPlacement::Layers);
        assert_eq!(shape.kv_format, kv);
        assert_eq!(shape.decode_rows, 64);
        assert!(shape.separate_prefill_slot);
        let narrow = placement::build_shape(&cfg, &opts, 4, 64, 1, cuteafd_loader_placement::placement::AttentionPlacement::Layers);
        assert_eq!(narrow.prefill_rows, narrow.decode_rows);
        assert_eq!(narrow.prefill_waves, 1);
        assert!(narrow.separate_prefill_slot);
        assert_eq!((shape.rtx, shape.sparks, shape.prefill_rows, shape.prefill_waves), (2, 4, 2752, 3));
        assert_eq!(u64::from(shape.sequences), opts.resolved_state_slots("qwen4_moe"));
        let budgets = placement::forecast_budgets(&opts, 4, 256 << 30, 220 << 30);
        assert_eq!(budgets.len(), 1 + 2 + 4);
        for b in &budgets {
            assert!(
                matches!(b.baseline, Baseline::Forecast { assumed: true, .. }),
                "offline --layout budget {} must stay Baseline::Forecast, got {:?}",
                b.id,
                b.baseline
            );
        }
    }
}


#[test]
fn planned_concurrency_matrix_preserves_qwen_owner_state_slots() {
    use cuteafd_loader_plan::plan::layout::LayoutOptions;
    let cfg = Qwen4MoeFp8::configuration(&official()).unwrap();
    for c in [16, 17, 64] {
        assert!(cuteafd_core::concurrency::validate("qwen4_moe", c).is_ok());
        let mut opts = LayoutOptions::default();
        opts.rtx_bytes = vec![96 << 30];
        opts.concurrency = c;
        opts.state_slots = None;
        opts.native_mtp_layers = 0;
        let shape = placement::build_shape(&cfg, &opts, 0, 128, 1, cuteafd_loader_placement::placement::AttentionPlacement::Layers);
        assert_eq!(u64::from(shape.sequences), cuteafd_core::concurrency::state_slots(c));
        assert_eq!((shape.rtx, shape.sparks, shape.prefill_rows, shape.prefill_waves, shape.decode_rows), (1, 0, 128, 1, 64));
        assert!(shape.separate_prefill_slot && !shape.mtp);
    }
    assert!(cuteafd_core::concurrency::validate("qwen4_moe", 65).is_err());
}

#[test]
fn multiwave_prefill_unit_capacity_selection_matches_shared_contract() {
    use cuteafd_loader_placement::{serving_capacity::prefill_waves::prefill_shape, serving_capacity::prefill_waves::PrefillError, serving_capacity::prefill_waves::PrefillOverrides};
    // All-local: 1 x 4096 default; waves > 1 refused via ExecutorCapacity.
    let local = prefill_shape(0, prefill_limits(true), PrefillOverrides::default()).unwrap();
    assert_eq!((local.unit_rows, local.waves, local.span_rows), (4096, 1, 4096));
    let local_err = prefill_shape(0, prefill_limits(true), PrefillOverrides {
        waves: Some(2), ..Default::default()
    }).unwrap_err();
    assert!(matches!(local_err, PrefillError::ExecutorCapacity { max_waves: 1, .. }));
    // Explicit local unit pins across all linked capacities work at waves == 1.
    for unit in CAPACITIES {
        let pinned = prefill_shape(0, prefill_limits(true), PrefillOverrides {
            unit_rows: Some(u64::from(unit)), ..Default::default()
        }).unwrap();
        assert_eq!((pinned.unit_rows, pinned.waves, pinned.span_rows), (u64::from(unit), 1, u64::from(unit)));
    }
    // With Sparks: default 3 x 2752 (span 8256), explicit waves 1..=4 select 4096 / 4096 / 2752 / 2048.
    let spark_limits = QWEN4_MOE.prefill_limits();
    for ranks in 1..=8 {
        let default = prefill_shape(ranks, spark_limits, PrefillOverrides::default()).unwrap();
        assert_eq!((default.unit_rows, default.waves, default.span_rows), (2752, 3, 8256));
    }
    for (waves, expected_unit, expected_span) in [(1, 4096, 4096), (2, 4096, 8192), (3, 2752, 8256), (4, 2048, 8192)] {
        let resolved = prefill_shape(6, spark_limits, PrefillOverrides {
            waves: Some(waves), ..Default::default()
        }).unwrap();
        assert_eq!((resolved.unit_rows, resolved.waves, resolved.span_rows), (expected_unit, waves, expected_span));
    }
    // 3 x 4096 exceeds the 8192/8256 live-slot reserve.
    let over = prefill_shape(6, spark_limits, PrefillOverrides {
        unit_rows: Some(4096), waves: Some(3), ..Default::default()
    }).unwrap_err();
    assert!(matches!(over, PrefillError::ReserveExceeded { unit_rows: 4096, waves: 3, .. }));
}

#[test]
fn serving_admission_needs_a_solved_layout_and_the_sealed_kit() {
    use crate::{placement::families::qwen4::moe_plan::tests::build_union_program_kit, placement::families::qwen4::moe_plan::tests::synthetic_qwen4_moe_checkpoint};
    use cuteafd_loader_plan::{plan::layout::LayoutOptions, plan::MediaMode, plan::PlanInput, plan::PlanOptions};
    use crate::plan::testing;
    use cuteafd_core::DType;

    let ckpt = synthetic_qwen4_moe_checkpoint().unwrap();
    let tensors: Vec<_> = ckpt
        .tensors
        .iter()
        .map(|entry| {
            let dtype = match &entry.meta.dtype {
                DType::Bf16 => "BF16",
                DType::F32 => "F32",
                DType::F8E4M3 => "F8_E4M3",
                DType::I64 => "I64",
                other => panic!("unexpected Qwen4 MoE dtype {other:?}"),
            };
            testing::t(entry.meta.name.clone(), dtype, &entry.meta.shape)
        })
        .collect();
    let snap_dir = tempfile::tempdir().unwrap();
    testing::write_snapshot(snap_dir.path(), &ckpt.config, &tensors, None);

    let kit_dir = tempfile::tempdir().unwrap();
    let (manifest_path, _lib_path) = build_union_program_kit(kit_dir.path(), false).unwrap();

    let input = PlanInput::open_with_families(snap_dir.path(), crate::FAMILIES).unwrap();

    // 1. Inventory-only plan (no --layout) must stay un-admitted.
    let inv = input.plan(&PlanOptions::default()).unwrap();
    assert_eq!(inv.family.as_deref(), Some("qwen4_moe"));
    assert_eq!(inv.runtime, Some(RuntimeStatus::Serving));
    assert!(!inv.native_serving_admitted && !inv.wip_launchable() && !inv.executable());

    let make_options = |rtx_gpus: usize, decode_graphs: bool, manifest: Option<std::path::PathBuf>, vision: MediaMode| {
        let mut opts = PlanOptions {
            placement: cuteafd_loader_plan::plan::ExpertPlacement::Local,
            vision,
            audio: MediaMode::Off,
            draft_ownership: Some(cuteafd_loader_plan::plan::spec::DraftOwnership::None),
            ..Default::default()
        };
        let mut layout = LayoutOptions::default();
        layout.rtx_bytes = vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; rtx_gpus];
        layout.head_split = rtx_gpus == 2;
        layout.host_memory = Some(testing::SimulatedHost::raptor().host_ram);
        layout.native_mtp_layers = 0;
        layout.concurrency = 16;
        layout.prefill_rows = 128;
        layout.decode_graphs = decode_graphs;
        layout.workspace_manifest = manifest;
        opts.layout = Some(layout);
        opts
    };

    // 2. Layout plan without a sealed ProgramKit fails closed.
    let no_kit_dir = tempfile::tempdir().unwrap();
    let no_kit_manifest = no_kit_dir.path().join("PROGRAMS.json");
    std::fs::write(&no_kit_manifest, b"{}").unwrap();
    let no_kit = input.plan(&make_options(1, true, Some(no_kit_manifest), MediaMode::Off)).unwrap();
    assert!(!no_kit.fits && !no_kit.placement_supported);
    assert!(!no_kit.native_serving_admitted && !no_kit.wip_launchable() && !no_kit.executable());

    // 3. Sealed ProgramKit + calibrated Single0Spark (graphs ON and OFF):
    //    a release launch is executable without `--wip`.
    for decode_graphs in [true, false] {
        let report = input
            .plan(&make_options(1, decode_graphs, Some(manifest_path.clone()), MediaMode::Off))
            .unwrap();
        assert!(
            report.fits && report.placement_supported && report.native_serving_admitted,
            "Single0Spark graphs={decode_graphs} should admit serving: {:?}",
            report.hints
        );
        assert!(report.executable(), "Single0Spark graphs={decode_graphs}");
        // FP8 without speculation is measured on one RTX, so nothing warns.
        assert!(report.unqualified_work_warnings.is_empty(), "{:?}", report.unqualified_work_warnings);
    }

    // 4. Calibrated Dual0Spark (graphs ON and OFF) is executable too.
    for decode_graphs in [true, false] {
        let dual_report = input
            .plan(&make_options(2, decode_graphs, Some(manifest_path.clone()), MediaMode::Off))
            .unwrap();
        assert!(
            dual_report.fits && dual_report.placement_supported && dual_report.native_serving_admitted,
            "Dual0Spark graphs={decode_graphs} should admit serving: {:?}",
            dual_report.hints
        );
        assert!(dual_report.executable(), "Dual0Spark graphs={decode_graphs}");
    }

    // FP8 experts have no int8 prefill programs: asking for them names the checkpoint and is refused.
    let mut asked = make_options(1, true, Some(manifest_path.clone()), MediaMode::Off);
    asked.layout.as_mut().unwrap().fitq_prefill = cuteafd_loader_placement::plan::fitq_prefill::Request::Int8;
    let asked = input.plan(&asked).unwrap();
    assert!(!asked.native_serving_admitted && asked.hints.iter().any(|hint| hint.what.contains(&format!(
        "{}: EXL3_PREFILL=int8 needs int8 prefill programs, and this launch runs no EXL3 experts",
        snap_dir.path().display()))), "{:?}", asked.hints);

    // 5. Calibrated SingleSparks and DualSparks solve QwenMoe placement cleanly on a
    //    Spark-attached ProgramKit for both decode_graphs=true and decode_graphs=false
    //    (charging exact calibrated RTX reserves and zero Spark graph reserve when ON).
    //    With Spark-resident experts (`onboard=Layers(0)`), the typed unit-lookup Spark
    //    recipe admits serving and deploys all 4 Spark ranks at one and two prefill
    //    waves, and names the missing fidelity and prefix-cache results; with default auto
    //    onboarding on 96 GiB PRO 6000 GPUs, all 40 layers onboard onto RTX so
    //    `solver_placement` retires unused Sparks (`spark_expert_world == 0`).
    let spark_kit_dir = tempfile::tempdir().unwrap();
    let (spark_manifest_path, _spark_lib_path) = build_union_program_kit(spark_kit_dir.path(), true).unwrap();
    cuteafd_core::memory_policy::MemoryPolicy::default().scoped(|| {
        for (label, rtx_gpus, expected_rtx_graph_bytes) in [
            ("SingleSparks", 1usize, 138u64 << 20),
            ("DualSparks", 2usize, 142u64 << 20),
        ] {
            for (decode_graphs, waves) in [(true, 1), (false, 1), (true, 2)] {
                let mut opts = make_options(rtx_gpus, decode_graphs, Some(spark_manifest_path.clone()), MediaMode::Off);
                opts.placement = cuteafd_loader_plan::plan::ExpertPlacement::Sparks { ranks: 4 };
                opts.layout.as_mut().unwrap().spark_bytes = 128 << 30;
                opts.layout.as_mut().unwrap().prefill_rows = 2048;
                opts.layout.as_mut().unwrap().prefill_waves = waves;
                opts.layout.as_mut().unwrap().onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0));
                let report = input.plan(&opts).unwrap();
                assert!(
                    report.native_serving_admitted,
                    "{label} decode_graphs={decode_graphs} should solve QwenMoe placement cleanly: {:?}",
                    report.hints,
                );
                assert!(
                    !report.hints.iter().any(|h| {
                        h.what.contains("Qwen4 MoE placement refused")
                            || h.what.contains("decode-graph working set is uncalibrated")
                    }),
                    "{label} decode_graphs={decode_graphs} must not hit QwenMoe placement or graph refusal: {:?}",
                    report.hints,
                );
                assert!(report.fits && report.placement_supported, "{label} graphs={decode_graphs}: {:?}", report.hints);
                assert_eq!(report.onboard_layers, Some(0), "{label} graphs={decode_graphs}");
                assert_eq!(report.spark_expert_layers().len(), 40, "{label} graphs={decode_graphs}");
                if waves > 1 {
                    assert_eq!((report.prefill_waves, report.prefill_unit_rows), (Some(waves), Some(2048)), "{label}");
                }
                assert_eq!(report.experts.as_ref().unwrap().spark_worlds, cuteafd_loader_placement::plan::experts_core::TRANSPORT_WORLDS);
                assert!(report.executable(), "{label} graphs={decode_graphs}");
                assert_eq!(report.unqualified_work_warnings.iter().map(|w| w.area).collect::<Vec<_>>(),
                    ["engram_placement", "fidelity", "prefix_cache"], "{label}");
                assert!(report.memory_layout.as_ref().unwrap().notes.iter().any(|note|
                    note.starts_with("[UNQUALIFIED_WORK] area=fidelity family=qwen4_moe")), "{label}");
                let options = cuteafd_loader_plan::plan::deployment::DeploymentOptions { rtx_gpus,
                    peers: (0..4).map(|rank| format!("worker-{rank}:9200")).collect(), ..Default::default() };
                let deployment = cuteafd_loader_plan::plan::deployment::DeploymentSpec::from_report(&report, &options).unwrap();
                assert_eq!((deployment.spark_expert_world, Some(deployment.prefill_waves)), (4, report.prefill_waves));
                assert_eq!(deployment.spark_roles.len(), 4, "{label}");
                assert!(deployment.spark_roles.iter().all(|r| r.experts && r.engram), "{label}");
                // Unit-lookup ranks bind the sealed kit's programs, not an fp8/ package tree.
                assert!(deployment.artifact_requirements.spark_packages.is_empty(), "{label}");
                let layout = report.memory_layout.as_ref().expect("solved Spark memory layout");
                for device in &layout.devices {
                    let graph_items: Vec<_> = device
                        .items
                        .iter()
                        .filter(|item| item.group.starts_with("graph reserve: "))
                        .collect();
                    if device.kind == cuteafd_core::memory_layout::DeviceKind::Rtx && decode_graphs {
                        assert_eq!(graph_items.len(), 1, "{label} rtx{} graphs=true: {graph_items:?}", device.index);
                        assert_eq!(
                            graph_items[0].group,
                            format!("graph reserve: qwen4moe.graphs.rtx{}", device.index),
                            "{label}",
                        );
                        assert_eq!(graph_items[0].bytes, expected_rtx_graph_bytes, "{label} rtx{}", device.index);
                    } else {
                        assert!(
                            graph_items.is_empty(),
                            "{label} {:?}{} graphs={decode_graphs} must carry zero graph reserve: {graph_items:?}",
                            device.kind,
                            device.index,
                        );
                    }
                }
            }

            // Default auto onboarding on 96 GiB RTX PRO 6000 fits all 40 layers on RTX,
            // so solved `solver_placement` retires unused Spark expert ranks and re-admits
            // the local single-wave prefill shape (Plan == Engine).
            let mut auto_opts = make_options(rtx_gpus, true, Some(spark_manifest_path.clone()), MediaMode::Off);
            auto_opts.placement = cuteafd_loader_plan::plan::ExpertPlacement::Sparks { ranks: 4 };
            auto_opts.layout.as_mut().unwrap().spark_bytes = 128 << 30;
            auto_opts.layout.as_mut().unwrap().prefill_rows = 2048;
            let auto_report = input.plan(&auto_opts).unwrap();
            assert!(auto_report.fits && auto_report.placement_supported && auto_report.executable(), "{label} auto");
            assert_eq!(auto_report.onboard_layers, Some(40), "{label} auto onboards all 40 layers");
            assert!(auto_report.spark_expert_layers().is_empty(), "{label} auto retires Spark layers");
            assert_eq!(
                (auto_report.prefill_unit_rows, auto_report.prefill_waves, auto_report.prefill_span_rows, auto_report.prefill_transports),
                (Some(2048), Some(1), Some(2048), Some(0)),
                "{label} auto must re-admit 1-wave local prefill"
            );
            let auto_deploy_opts = cuteafd_loader_plan::plan::deployment::DeploymentOptions { rtx_gpus,
                peers: (0..4).map(|rank| format!("worker-{rank}:9200")).collect(), ..Default::default() };
            let auto_deploy = cuteafd_loader_plan::plan::deployment::DeploymentSpec::from_report(&auto_report, &auto_deploy_opts).unwrap();
            // Item #954 PR 2: with default `ENGRAM_PLACEMENT=auto` and 4 Sparks configured,
            // routed experts still onboard 100% locally (`spark_expert_world == 0`, 1-wave local
            // prefill) while the 4 Sparks are retained as table-only Remote Engram ranks.
            assert_eq!((auto_deploy.spark_ranks, auto_deploy.spark_expert_world), (4, 0), "{label} auto");
            assert_eq!((auto_deploy.prefill_unit_rows, auto_deploy.prefill_waves, auto_deploy.prefill_span_rows), (2048, 1, 2048), "{label} auto");
            assert_eq!(auto_deploy.spark_roles.len(), 4, "{label} auto");
            assert!(auto_deploy.spark_roles.iter().all(|r| !r.experts && r.engram), "{label} auto table-only engram");
            assert!(auto_deploy.peers.is_empty(), "{label} auto table-only keeps expert peers empty");

            // With `ENGRAM_PLACEMENT=local`, unused Sparks are retired completely (`spark_ranks == 0`).
            let mut local_engram_opts = auto_opts.clone();
            local_engram_opts.layout.as_mut().unwrap().engram_placement =
                cuteafd_core::remote_arena::EngramPlacementMode::Local;
            let local_engram_report = input.plan(&local_engram_opts).unwrap();
            let local_engram_deploy = cuteafd_loader_plan::plan::deployment::DeploymentSpec::from_report(
                &local_engram_report,
                &auto_deploy_opts,
            ).unwrap();
            assert_eq!((local_engram_deploy.spark_ranks, local_engram_deploy.spark_expert_world), (0, 0), "{label} local engram");
            assert!(local_engram_deploy.spark_roles.is_empty(), "{label} local engram");

            // Auto + explicit PREFILL_WAVES=3 with Sparks is a feasible cell: shared admission
            // retains remote Spark experts (`onboard_layers == 39`, `spark_expert_world == 4`).
            let mut auto_3w = auto_opts.clone();
            auto_3w.layout.as_mut().unwrap().prefill_rows = 0;
            auto_3w.layout.as_mut().unwrap().prefill_lanes = 3;
            auto_3w.layout.as_mut().unwrap().prefill_waves = 3;
            let auto_3w_report = input.plan(&auto_3w).unwrap();
            assert!(auto_3w_report.fits && auto_3w_report.placement_supported && auto_3w_report.wip_launchable(),
                "{label} auto+3w: {:?}", auto_3w_report.hints);
            assert_eq!(auto_3w_report.onboard_layers, Some(39), "{label} auto+3w must keep >=1 layer on Sparks");
            assert_eq!(auto_3w_report.spark_expert_world(), 4, "{label} auto+3w");
            assert_eq!(
                (auto_3w_report.prefill_unit_rows, auto_3w_report.prefill_waves, auto_3w_report.prefill_span_rows),
                (Some(2752), Some(3), Some(8256)),
                "{label} auto+3w"
            );

            // Verify engine-side shared `QwenMoe::new` agrees with planner on Auto + 3 waves
            // (resolves 39 onboarded layers, never 40) and refuses explicit all-onboard + 3 waves.
            let moe_model = crate::placement::families::qwen4::moe_plan::Model::open_view(
                &input.checkpoint().snapshot, cuteafd_loader_placement::plan::checkpoint::CoreView::Original).unwrap();
            let (moe_expert, moe_core) = crate::placement::families::qwen4::moe_plan::ProgramKit::beside(&spark_manifest_path)
                .unwrap().open(true).unwrap();
            let auto_engine_shape = crate::placement::families::qwen4::moe_plan::Shape {
                embedding_home: cuteafd_loader_placement::placement::planner::EmbeddingHome::Device(0),
                attention: cuteafd_loader_placement::placement::AttentionPlacement::Layers,
                rtx: rtx_gpus, sparks: 4, onboard: None, mtp: false, mtp_on_sparks: false,
                graphs: true, live_core: false, prefill_rows: 2752, prefill_waves: 3,
                decode_rows: 64, separate_prefill_slot: true, context_pin: None,
                sequences: 8, retained_marks: 0, mark_ring_bytes: 0, pool_pin: None, resident_weight_limit: None,
                host_cache_bytes: Some(0),
                mount_mode: crate::placement::families::qwen4::moe_plan::MountMode::DirectMount,
                kv_format: cuteafd_core::GqaRowServingLayout::Fp8,
                decode_reserve_chunk: cuteafd_core::prefix::DEFAULT_KV_DECODE_RESERVE_CHUNK as u64,
            };
            let moe_budgets = || {
                use cuteafd_loader_placement::placement::planner::{Baseline, Budget, Device, Domain, Location, Phase};
                let mut b = vec![Budget { id: "host".into(), locations: vec![Location::HOST, Location::PINNED],
                    physical_bytes: 512 << 30, logical_bytes: 512 << 30,
                    baseline: Baseline::Sampled { free: 480 << 30, phase: Phase::Load, source: "test".into() },
                    headroom: 8 << 30 }];
                for gpu in 0..rtx_gpus {
                    let phys = cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES;
                    b.push(Budget { id: format!("rtx{gpu}"), locations: vec![Location::coordinator(gpu as u8)],
                        physical_bytes: phys, logical_bytes: phys,
                        baseline: Baseline::Sampled { free: phys - (300 << 20), phase: Phase::Load, source: "test".into() },
                        headroom: cuteafd_loader_placement::placement::reserve::gpu("qwen4_moe") });
                }
                for rank in 0..4u8 {
                    let phys = 128u64 << 30;
                    b.push(Budget { id: format!("spark{rank}"),
                        locations: vec![Location { device: Device::Spark(rank), domain: Domain::Managed }],
                        physical_bytes: phys, logical_bytes: phys,
                        baseline: Baseline::Sampled { free: phys - (2 << 30), phase: Phase::Load, source: "test".into() },
                        headroom: cuteafd_loader_placement::placement::reserve::spark() });
                }
                b
            };
            let moe_recipe = crate::placement::families::qwen4::moe_plan::QwenMoe::new(
                &moe_model, &auto_engine_shape, moe_budgets(), &moe_expert, &moe_core,
                vec![0; rtx_gpus], cuteafd_loader_placement::placement::planner::serving::BlasHead::TensorLt,
            ).unwrap();
            let moe_solved = moe_recipe.admit().unwrap();
            let moe_exec = moe_recipe.execution(&moe_solved).unwrap();
            assert_eq!(moe_exec.onboard_layers.len(), 39, "{label} engine QwenMoe Auto+3w must match planner");

            let bad_engine_shape = crate::placement::families::qwen4::moe_plan::Shape {
                onboard: Some(40), ..auto_engine_shape.clone()
            };
            let engine_err = crate::placement::families::qwen4::moe_plan::QwenMoe::new(
                &moe_model, &bad_engine_shape, moe_budgets(), &moe_expert, &moe_core,
                vec![0; rtx_gpus], cuteafd_loader_placement::placement::planner::serving::BlasHead::TensorLt,
            ).err().unwrap().to_string();
            assert!(engine_err.contains("unsupported prefill shape: 3 waves")
                && engine_err.contains("all 40 routed layers are onboarded")
                && engine_err.contains("RTX_EXPERT_LAYERS"), "{label} engine all+3w: {engine_err}");

            // Explicit PREFILL_WAVES=3 when spark_expert_world == 0 (explicit All or 0 Sparks) refuses by name with cause & remedy.
            let mut bad_all = auto_opts.clone();
            bad_all.layout.as_mut().unwrap().onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::All);
            bad_all.layout.as_mut().unwrap().prefill_lanes = 3;
            bad_all.layout.as_mut().unwrap().prefill_waves = 3;
            let refused_all = input.plan(&bad_all).unwrap();
            assert!(!refused_all.placement_supported && !refused_all.wip_launchable(), "{label} all+3w: {:?}", refused_all.hints);
            assert!(
                refused_all.hints.iter().any(|h| h.what.contains("unsupported prefill shape: 3 waves")
                    && h.what.contains("executor supports at most 1 waves")
                    && h.what.contains("all 40 routed layers are onboarded")
                    && h.how.contains("RTX_EXPERT_LAYERS") && h.how.contains("PREFILL_WAVES=1")),
                "{label} all+3w: {:?}", refused_all.hints
            );

            let mut bad_local = auto_opts.clone();
            bad_local.placement = cuteafd_loader_plan::plan::ExpertPlacement::Local;
            bad_local.layout.as_mut().unwrap().prefill_lanes = 3;
            bad_local.layout.as_mut().unwrap().prefill_waves = 3;
            let refused_local = input.plan(&bad_local).unwrap();
            assert!(!refused_local.placement_supported && !refused_local.wip_launchable(), "{label} local+3w: {:?}", refused_local.hints);
            assert!(
                refused_local.hints.iter().any(|h| h.what.contains("unsupported prefill shape: 3 waves")
                    && h.what.contains("executor supports at most 1 waves")),
                "{label} local+3w: {:?}", refused_local.hints
            );

            // Control: RTX_EXPERT_LAYERS=0 with unset PREFILL_WAVES still resolves 3 waves with 4 Spark ranks.
            let mut remote_auto_waves = auto_opts.clone();
            remote_auto_waves.layout.as_mut().unwrap().prefill_rows = 0;
            remote_auto_waves.layout.as_mut().unwrap().onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0));
            let remote_auto = input.plan(&remote_auto_waves).unwrap();
            assert!(remote_auto.fits && remote_auto.placement_supported && remote_auto.wip_launchable(), "{label} remote 3w: {:?}", remote_auto.hints);
            assert_eq!(remote_auto.spark_expert_world(), 4, "{label} remote 3w");
            assert_eq!((remote_auto.prefill_unit_rows, remote_auto.prefill_waves, remote_auto.prefill_span_rows),
                (Some(2752), Some(3), Some(8256)), "{label} remote 3w");

            // Review #3070 [IMPORTANT]: When the Spark pass fails under Auto + Sparks + unset PREFILL_WAVES
            // (kit lacking SM121 Spark role OR tight valid SPARK_MEMORY_CAP), planner falls back to local 1 x 4096.
            let mut no_spark_role = make_options(rtx_gpus, rtx_gpus == 2, Some(manifest_path.clone()), MediaMode::Off);
            no_spark_role.placement = cuteafd_loader_plan::plan::ExpertPlacement::Sparks { ranks: 4 };
            no_spark_role.layout.as_mut().unwrap().prefill_rows = 0;
            let no_spark_role_report = input.plan(&no_spark_role).unwrap();
            assert!(no_spark_role_report.fits && no_spark_role_report.placement_supported && no_spark_role_report.wip_launchable(),
                "{label} kit without SM121 Spark role must fall back local: {:?}", no_spark_role_report.hints);
            assert_eq!((no_spark_role_report.onboard_layers, no_spark_role_report.spark_expert_world()), (Some(40), 0));
            assert_eq!((no_spark_role_report.prefill_unit_rows, no_spark_role_report.prefill_waves, no_spark_role_report.prefill_span_rows),
                (Some(4096), Some(1), Some(4096)));

            let tight_spark = cuteafd_core::memory_policy::MemoryPolicy {
                spark_cap: Some(512 << 20),
                ..Default::default()
            };
            tight_spark.scoped(|| {
                let mut tight_opts = auto_opts.clone();
                tight_opts.layout.as_mut().unwrap().prefill_rows = 0;
                tight_opts.layout.as_mut().unwrap().spark_bytes = 128 << 30;
                let tight_report = input.plan(&tight_opts).unwrap();
                assert!(tight_report.fits && tight_report.placement_supported && tight_report.wip_launchable(),
                    "{label} tight SPARK_MEMORY_CAP must fall back local: {:?}", tight_report.hints);
                assert_eq!((tight_report.onboard_layers, tight_report.spark_expert_world()), (Some(40), 0));
                assert_eq!((tight_report.prefill_unit_rows, tight_report.prefill_waves, tight_report.prefill_span_rows),
                    (Some(4096), Some(1), Some(4096)));

                // Confirm engine-side QwenMoe remote pass fails spark0 under 512 MiB cap while
                // the local (sparks = 0, 1 x 4096) QwenMoe pass succeeds with all 40 layers onboarded.
                let mut tight_remote_budgets = moe_budgets();
                for b in &mut tight_remote_budgets[1 + rtx_gpus..] {
                    b.logical_bytes = 512 << 20;
                    b.baseline = cuteafd_loader_placement::placement::planner::Baseline::Sampled {
                        free: 448 << 20, phase: cuteafd_loader_placement::placement::planner::Phase::Load, source: "tight".into(),
                    };
                }
                let remote_fail = crate::placement::families::qwen4::moe_plan::QwenMoe::new(
                    &moe_model, &auto_engine_shape, tight_remote_budgets, &moe_expert, &moe_core,
                    vec![0; rtx_gpus], cuteafd_loader_placement::placement::planner::serving::BlasHead::TensorLt,
                ).unwrap().admit().unwrap_err().to_string();
                assert!(remote_fail.contains("spark0"), "{label} tight remote QwenMoe: {remote_fail}");
                let local_shape = crate::placement::families::qwen4::moe_plan::Shape {
                    sparks: 0, prefill_rows: 4096, prefill_waves: 1, ..auto_engine_shape.clone()
                };
                let local_recipe = crate::placement::families::qwen4::moe_plan::QwenMoe::new(
                    &moe_model, &local_shape, moe_budgets()[..=rtx_gpus].to_vec(), &moe_expert, &moe_core,
                    vec![0; rtx_gpus], cuteafd_loader_placement::placement::planner::serving::BlasHead::TensorLt,
                ).unwrap();
                let local_solved = local_recipe.admit().unwrap();
                let local_exec = local_recipe.execution(&local_solved).unwrap();
                assert_eq!(local_exec.onboard_layers.len(), 40, "{label} tight local QwenMoe fallback");
            });
        }
    });

    // 6. Bundled vision uses shared `QwenEncoders` admission across 0-Spark 1RTX/2RTX
    //    and Spark-attached plans, publishes `report.encoder`, `report.max_image_tokens = 1024`,
    //    `report.host_ledger`, and never admits a vision-only Spark when Auto onboards all 40 layers.
    use cuteafd_loader_plan::plan::encoder::EncoderKind;
    let vision_1rtx = input
        .plan(&make_options(1, false, Some(manifest_path.clone()), MediaMode::Auto))
        .unwrap();
    assert_eq!(vision_1rtx.max_image_tokens, Some(1024));
    assert!(vision_1rtx.fits && vision_1rtx.placement_supported && vision_1rtx.native_serving_admitted);
    let enc_1rtx = vision_1rtx.encoder.as_ref().expect("1-RTX admitted encoder");
    assert_eq!(enc_1rtx.kind, EncoderKind::Rtx { gpu: 0 });
    assert_eq!(enc_1rtx.weights, 893_960_264);
    assert_eq!(enc_1rtx.scratch, 438_340_864);

    let vision_2rtx = input
        .plan(&make_options(2, false, Some(manifest_path.clone()), MediaMode::Auto))
        .unwrap();
    assert!(vision_2rtx.fits && vision_2rtx.placement_supported && vision_2rtx.native_serving_admitted);
    assert!(matches!(
        vision_2rtx.encoder.as_ref().map(|e| &e.kind),
        Some(EncoderKind::Rtx { gpu: 0 | 1 })
    ));

    // Spark-attached plans: explicit partial onboarding selects Spark-first (and honors explicit
    // nonzero rank), while Auto all-40-onboard falls back to RTX (no vision-only Spark).
    cuteafd_core::memory_policy::MemoryPolicy::default().scoped(|| {
        let mut opts = make_options(1, false, Some(spark_manifest_path.clone()), MediaMode::Spark(Some(2)));
        opts.placement = cuteafd_loader_plan::plan::ExpertPlacement::Sparks { ranks: 4 };
        opts.layout.as_mut().unwrap().spark_bytes = 128 << 30;
        opts.layout.as_mut().unwrap().prefill_rows = 2048;
        opts.layout.as_mut().unwrap().onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0));
        let spark2 = input.plan(&opts).unwrap();
        assert!(spark2.native_serving_admitted, "{:?}", spark2.hints);
        assert_eq!(spark2.encoder.as_ref().map(|e| &e.kind), Some(&EncoderKind::Spark { rank: 2 }));
        // Verify Spark 2 carries exactly one vision weight item and one scratch item (zero duplicates).
        let spark2_dev = spark2.memory_layout.as_ref().unwrap().devices.iter()
            .find(|d| d.kind == cuteafd_core::memory_layout::DeviceKind::Spark && d.index == 2)
            .expect("spark2 layout");
        assert_eq!(
            spark2_dev.items.iter().filter(|i| i.group == cuteafd_loader_placement::media::still_tower::vision_weight_arena_label()).count(),
            1
        );
        assert_eq!(spark2_dev.items.iter().filter(|i| i.group == "vision scratch").count(), 1);

        let mut auto_all = make_options(1, false, Some(spark_manifest_path.clone()), MediaMode::Auto);
        auto_all.placement = cuteafd_loader_plan::plan::ExpertPlacement::Sparks { ranks: 4 };
        auto_all.layout.as_mut().unwrap().spark_bytes = 128 << 30;
        auto_all.layout.as_mut().unwrap().prefill_rows = 2048;
        let auto_report = input.plan(&auto_all).unwrap();
        assert!(auto_report.native_serving_admitted, "{:?}", auto_report.hints);
        assert_eq!(auto_report.onboard_layers, Some(40));
        assert_eq!(auto_report.prefill_waves, Some(1));
        assert_eq!(auto_report.prefill_unit_rows, Some(2048));
        assert_eq!(auto_report.encoder.as_ref().map(|e| &e.kind), Some(&EncoderKind::Rtx { gpu: 0 }));
    });

    // 7. Invalid Spark headroom (`SPARK_RESERVE > spark_bytes`) must fail closed with
    //    the Spark budget refusal rather than substituting 0 headroom (no silent Auto
    //    fallback to RTX, no misleading VISION=spark "no headroom" error).
    let oversized_reserve = cuteafd_core::memory_policy::MemoryPolicy {
        spark_reserve: Some(200 << 30),
        ..Default::default()
    };
    oversized_reserve.scoped(|| {
        for vision in [MediaMode::Auto, MediaMode::Spark(Some(2))] {
            let mut opts = make_options(1, false, Some(spark_manifest_path.clone()), vision);
            opts.placement = cuteafd_loader_plan::plan::ExpertPlacement::Sparks { ranks: 4 };
            opts.layout.as_mut().unwrap().spark_bytes = 128 << 30;
            opts.layout.as_mut().unwrap().prefill_rows = 2048;
            let report = input.plan(&opts).unwrap();
            assert!(!report.fits && !report.placement_supported && !report.native_serving_admitted,
                "vision={vision:?} must refuse oversized SPARK_RESERVE");
            assert!(
                report.encoder.is_none(),
                "vision={vision:?} must refuse before encoder fallback; got {:?}",
                report.encoder
            );
            assert!(
                report.hints.iter().any(|h| h.what.contains("Qwen4 MoE placement refused") && h.what.contains("spark0")),
                "vision={vision:?} must surface spark0 budget refusal, got {:?}",
                report.hints
            );
            assert!(
                !report.hints.iter().any(|h| h.what.contains("Qwen4 MoE vision:")),
                "vision={vision:?} must not mask a Spark budget error as a vision error: {:?}",
                report.hints
            );
        }
    });

    // 8. Explicit `VISION=spark` refusal when `qwen_encoders` itself fails must publish the
    //    truthful error reason in `report.encoder` rather than the generic fallback message.
    let no_spark_vision = input
        .plan(&make_options(1, false, Some(manifest_path), MediaMode::Spark(None)))
        .unwrap();
    assert!(!no_spark_vision.fits && !no_spark_vision.placement_supported && !no_spark_vision.native_serving_admitted);
    let no_spark_enc = no_spark_vision.encoder.as_ref().expect("refused encoder report");
    assert_eq!(no_spark_enc.kind, EncoderKind::Off);
    assert!(
        no_spark_enc.reason.contains("vision-only Spark workers are not supported"),
        "unexpected encoder refusal reason: {}",
        no_spark_enc.reason
    );
    assert!(!no_spark_enc.reason.contains("admission refused before an encoder was chosen"));

    cuteafd_core::memory_policy::MemoryPolicy::default().scoped(|| {
        let mut bad_rank = make_options(1, false, Some(spark_manifest_path), MediaMode::Spark(Some(5)));
        bad_rank.placement = cuteafd_loader_plan::plan::ExpertPlacement::Sparks { ranks: 4 };
        bad_rank.layout.as_mut().unwrap().spark_bytes = 128 << 30;
        bad_rank.layout.as_mut().unwrap().prefill_rows = 2048;
        let report = input.plan(&bad_rank).unwrap();
        assert!(!report.fits && !report.placement_supported && !report.native_serving_admitted);
        let enc = report.encoder.as_ref().expect("refused out-of-range Spark encoder report");
        assert_eq!(enc.kind, EncoderKind::Off);
        assert!(
            enc.reason.contains("no executable device"),
            "unexpected out-of-range encoder refusal reason: {}",
            enc.reason
        );
        assert!(!enc.reason.contains("admission refused before an encoder was chosen"));
    });
}

#[test]
fn spark_encoder_layouts_propagate_invalid_baseline_and_headroom_errors() {
    use cuteafd_loader_placement::{placement::planner::Baseline, placement::planner::Budget, placement::planner::Device, placement::planner::Domain, placement::planner::Location, placement::planner::Phase, placement::planner::Refusal};

    let loc = |rank: u8| vec![Location { device: Device::Spark(rank), domain: Domain::Managed }];

    let valid = Budget {
        id: "spark0".into(),
        locations: loc(0),
        physical_bytes: 128 << 30,
        logical_bytes: 128 << 30,
        headroom: 2 << 30,
        baseline: Baseline::Forecast { occupied: 10 << 30, source: "test".into(), assumed: true },
    };
    let ok = placement::spark_encoder_layouts(&[valid.clone()]).expect("valid Spark budget");
    assert_eq!(ok.len(), 1);
    assert_eq!(ok[0].capacity_bytes, 116 << 30);
    assert_eq!(ok[0].worker_budget_bytes, 116 << 30);

    // Invalid sampled baseline (`free > physical_bytes`) must return Refusal::InvalidFact, never 0 headroom.
    let bad_sample = Budget {
        id: "spark1".into(),
        locations: loc(1),
        physical_bytes: 128 << 30,
        logical_bytes: 128 << 30,
        headroom: 0,
        baseline: Baseline::Sampled { free: (128 << 30) + 1, phase: Phase::Load, source: "bad".into() },
    };
    let err = placement::spark_encoder_layouts(&[valid.clone(), bad_sample]).unwrap_err();
    assert!(matches!(err, Refusal::InvalidFact(ref msg) if msg.contains("spark1")), "unexpected err: {err}");

    // Oversized headroom (`occupied + headroom > logical_bytes`) must return Refusal::Capacity, never 0 headroom.
    let bad_headroom = Budget {
        id: "spark1".into(),
        locations: loc(1),
        physical_bytes: 128 << 30,
        logical_bytes: 100 << 30,
        headroom: 101 << 30,
        baseline: Baseline::Forecast { occupied: 0, source: "test".into(), assumed: true },
    };
    let err = placement::spark_encoder_layouts(&[valid, bad_headroom]).unwrap_err();
    assert!(matches!(err, Refusal::Capacity { ref budget, .. } if budget == "spark1"), "unexpected err: {err}");
}

#[test]
fn spark_unit_lookup_recipe_matches_every_runtime_rank_arena() {
    use crate::{placement::families::qwen4::moe_experts::ExpertArena, placement::families::qwen4::moe_experts::ExpertHome};
    use cuteafd_loader_placement::plan::experts_core::{spark_package_recipe, spark_recipe, spark_serving_recipe, SparkPackageRecipe,
        SparkRecipeRefusal, TRANSPORT_WORLDS};
    let cfg = Qwen4MoeFp8::configuration(&official()).unwrap();
    let mut geometries = std::collections::BTreeSet::new();
    for world in TRANSPORT_WORLDS {
        // The fixed-width recipes stay refused: they cannot describe the first-unit lookup.
        assert!(matches!(spark_recipe(PACKAGE, 512, world), Err(SparkRecipeRefusal::MissingPackage { .. })));
        assert!(spark_serving_recipe(PACKAGE, 512, world).is_err());
        let Ok(SparkPackageRecipe::UnitLookup(recipe)) = spark_package_recipe(PACKAGE, 512, world) else {
            panic!("TP{world} has no unit-lookup recipe");
        };
        assert_eq!((recipe.package, recipe.world, recipe.experts, recipe.unit_columns, recipe.units_per_expert),
            (PACKAGE, world, 256, 128, 4));
        let mut owned = vec![0usize; world];
        for layer in 0..=cfg.layers {
            for rank in 0..world {
                let home = ExpertHome::Spark { world, rank };
                let mtp = layer == cfg.layers;
                let range = if mtp { 0..0 } else { layer..layer + 1 };
                let arena = ExpertArena::assigned(&cfg, home, range, mtp).unwrap();
                let runtime = &arena[0].layers[0];
                let (map, compact) = recipe.rank_layer(rank, layer).unwrap();
                assert_eq!(&map, runtime.map(), "TP{world} rank {rank} layer {layer}");
                assert_eq!(compact.first_unit, runtime.first_unit().to_vec(), "TP{world} rank {rank} layer {layer}");
                assert_eq!(runtime.program(), format!("qwen4moe_w8a8_h2048_i512_u{}", compact.units_per_present));
                assert!(recipe.rank_geometries.contains(&(compact.units_per_present, compact.owned_units())));
                owned[rank] += compact.owned_units();
            }
        }
        // Every source unit of all 41 routed layers has exactly one owner.
        assert_eq!(owned.iter().sum::<usize>(), 41 * 256 * 4, "TP{world}");
        let widest = recipe.rank_geometries.iter().map(|&(_, units)| units).max().unwrap();
        assert_eq!(recipe.widest_share(), widest as f64 / 1024.0);
        geometries.extend(recipe.rank_geometries);
    }
    // Exactly the ten static rank slices the sealed qwen4moe ProgramKit links per capacity.
    assert_eq!(geometries.into_iter().collect::<Vec<_>>(), [(1, 128), (1, 146), (1, 147), (1, 170), (1, 171),
        (1, 204), (1, 205), (1, 256), (2, 512), (4, 1024)]);
    for (intermediate, world) in [(640, 4), (512, 0), (512, 9)] {
        assert!(matches!(spark_package_recipe(PACKAGE, intermediate, world),
            Err(SparkRecipeRefusal::GeometryInvalid { .. })), "{intermediate} TP{world}");
    }
    // Other packages keep their fixed-width recipe; a mix with the unit-lookup package refuses.
    assert!(matches!(spark_package_recipe("mimop:fp8", 2048, 6), Ok(SparkPackageRecipe::FixedWidth(_))));
    assert!(spark_package_recipe(&format!("{PACKAGE} + qwen4:fp8"), 512, 4).is_err());
}

fn fp8_block_f32(logical: &[usize]) -> QuantOperand {
    QuantOperand {
        encoding: Encoding::E4m3,
        container: "F8_E4M3".into(),
        logical: logical.to_vec(),
        stored: logical.to_vec(),
        scale: Some(cuteafd_loader_placement::plan::format::BlockScale {
            tensor: "weight_scale_inv".into(),
            encoding: ScaleEncoding::F32,
            direction: cuteafd_loader_placement::plan::format::ScaleDirection::Multiply,
            rows: cuteafd_loader_placement::plan::format::RowTiling::Uniform { rows: 128 },
            cols: 128,
            grid: vec![logical[0].div_ceil(128), logical[1].div_ceil(128)],
        }),
        global_scale: None,
        input_scale: None,
        companions: Vec::new(),
        expert_scale: None,
    }
}

#[test]
fn native_mtp_descriptor_validates_all_1565_tensors_and_rejects_mutations() {
    let model = QWEN4_MOE.open(&checkpoint(official())).unwrap();
    let dense_tensors: &[(&str, &[usize])] = &[
        ("mtp.pre_fc_norm_hidden", &[8192]),
        ("mtp.pre_fc_norm_embedding", &[2048]),
        ("mtp.fc_hidden", &[2048, 2048]),
        ("mtp.fc_embedding", &[2048, 2048]),
        ("mtp.hyper_connection_mixer.hc_norm", &[8192]),
        ("mtp.hyper_connection_mixer.input_mix_weight_down", &[256, 8192]),
        ("mtp.hyper_connection_mixer.input_mix_weight_up", &[8192, 256]),
        ("mtp.layers.0.attn_hyper_connection.hc_norm", &[8192]),
        ("mtp.layers.0.attn_hyper_connection.input_mix_weight_down", &[256, 8192]),
        ("mtp.layers.0.attn_hyper_connection.block_inject_weight", &[4, 8192]),
        ("mtp.layers.0.attn_hyper_connection.input_mix_weight_up", &[8192, 256]),
        ("mtp.layers.0.mlp_hyper_connection.hc_norm", &[8192]),
        ("mtp.layers.0.mlp_hyper_connection.input_mix_weight_down", &[256, 8192]),
        ("mtp.layers.0.mlp_hyper_connection.block_inject_weight", &[4, 8192]),
        ("mtp.layers.0.mlp_hyper_connection.input_mix_weight_up", &[8192, 256]),
        ("mtp.layers.0.self_attn.q_norm", &[256]),
        ("mtp.layers.0.self_attn.k_norm", &[256]),
        ("mtp.layers.0.self_attn.indexer.q_layernorm", &[128]),
        ("mtp.layers.0.self_attn.indexer.k_layernorm", &[128]),
        ("mtp.layers.0.self_attn.q_proj", &[8192, 2048]),
        ("mtp.layers.0.self_attn.k_proj", &[512, 2048]),
        ("mtp.layers.0.self_attn.v_proj", &[512, 2048]),
        ("mtp.layers.0.self_attn.indexer.index_qk_proj", &[640, 2048]),
        ("mtp.layers.0.self_attn.o_proj", &[2048, 4096]),
        ("mtp.layers.0.mlp.gate", &[256, 2048]),
        ("mtp.layers.0.mlp.shared_expert.gate_proj", &[512, 2048]),
        ("mtp.layers.0.mlp.shared_expert.up_proj", &[512, 2048]),
        ("mtp.layers.0.mlp.shared_expert_gate", &[1, 2048]),
        ("mtp.layers.0.mlp.shared_expert.down_proj", &[2048, 512]),
    ];
    assert_eq!(dense_tensors.len(), 29);
    for &(stem, shape) in dense_tensors {
        let mut op = bf16(shape);
        assert!(
            model.accepts(&TensorRole::new(Component::Speculator), stem, &mut op).is_ok(),
            "{stem} {shape:?} should be accepted"
        );
        // Mutating shape or dtype must fail closed.
        let mut wrong_shape = bf16(&[shape[0] + 1]);
        assert!(model.accepts(&TensorRole::new(Component::Speculator), stem, &mut wrong_shape).is_err());
        let mut wrong_dtype = bf16(shape);
        wrong_dtype.encoding = Encoding::F32;
        assert!(model.accepts(&TensorRole::new(Component::Speculator), stem, &mut wrong_dtype).is_err());
    }
    // All 256 routed experts x 3 projections = 768 weight+scale pairs (1,536 checkpoint tensors; 29 + 1,536 = 1,565).
    let mut routed_pairs = 0usize;
    for expert in 0..256 {
        for (proj, shape) in [
            ("gate_proj", &[512usize, 2048][..]),
            ("up_proj", &[512, 2048]),
            ("down_proj", &[2048, 512]),
        ] {
            let stem = format!("mtp.layers.0.mlp.experts.{expert}.{proj}");
            let mut op = fp8_block_f32(shape);
            assert!(
                model.accepts(&TensorRole::new(Component::SpeculatorExpert), &stem, &mut op).is_ok(),
                "{stem} should be accepted"
            );
            routed_pairs += 1;
        }
    }
    assert_eq!(dense_tensors.len() + routed_pairs * 2, 1565);

    // Negative cases: extra MTP layer, out-of-range expert, wrong scale dtype/block, unknown stem.
    for (component, stem, mut op) in [
        (Component::Speculator, "mtp.layers.1.self_attn.q_proj", bf16(&[8192, 2048])),
        (Component::Speculator, "mtp.unknown_tensor", bf16(&[2048])),
        (Component::SpeculatorExpert, "mtp.layers.1.mlp.experts.0.gate_proj", fp8_block_f32(&[512, 2048])),
        (Component::SpeculatorExpert, "mtp.layers.0.mlp.experts.256.gate_proj", fp8_block_f32(&[512, 2048])),
        (Component::SpeculatorExpert, "mtp.layers.0.mlp.experts.bad.gate_proj", fp8_block_f32(&[512, 2048])),
        (Component::SpeculatorExpert, "mtp.layers.0.mlp.experts.0.other_proj", fp8_block_f32(&[512, 2048])),
        (Component::SpeculatorExpert, "mtp.layers.0.mlp.experts.0.gate_proj", bf16(&[512, 2048])),
        (Component::SpeculatorExpert, "mtp.layers.0.mlp.experts.0.gate_proj", fp8_block_f32(&[1024, 2048])),
    ] {
        assert!(
            model.accepts(&TensorRole::new(component), stem, &mut op).is_err(),
            "expected refusal for {component:?} {stem}"
        );
    }
    let mut bf16_scale = fp8_block_f32(&[512, 2048]);
    bf16_scale.scale.as_mut().unwrap().encoding = ScaleEncoding::Bf16;
    assert!(model
        .accepts(&TensorRole::new(Component::SpeculatorExpert), "mtp.layers.0.mlp.experts.0.gate_proj", &mut bf16_scale)
        .is_err());
    let mut wrong_block = fp8_block_f32(&[512, 2048]);
    wrong_block.scale.as_mut().unwrap().rows = cuteafd_loader_placement::plan::format::RowTiling::Uniform { rows: 64 };
    assert!(model
        .accepts(&TensorRole::new(Component::SpeculatorExpert), "mtp.layers.0.mlp.experts.0.gate_proj", &mut wrong_block)
        .is_err());
}

#[test]
fn native_mtp_draft_ownership_manifest_counts_and_host_cache_geometry() {
    use cuteafd_loader_plan::{plan::files::required_tensors_with_families, plan::files::ReadRole, plan::layout::LayoutOptions, plan::spec::DraftOwnership, plan::PlanInput, plan::PlanOptions, plan::Status};
    use crate::{plan::testing::t, plan::testing::write_snapshot};
    use cuteafd_core::{GqaRowServingLayout, PhysicalKvLayout};

    assert_eq!(DraftOwnership::selected("qwen4_moe", "mtp"), DraftOwnership::NativeMtp);
    assert_eq!(DraftOwnership::selected("qwen4_moe", "off"), DraftOwnership::None);
    assert_eq!(DraftOwnership::selected("qwen4_moe", "dspark"), DraftOwnership::None);

    let dir = tempfile::tempdir().unwrap();
    let tensors = vec![
        t("lm_head.weight", "BF16", &[248320, 2048]),
        t("model.language_model.embed_tokens.weight", "BF16", &[248320, 2048]),
        t("mtp.fc_hidden.weight", "BF16", &[2048, 2048]),
        t("mtp.pre_fc_norm_embedding.weight", "BF16", &[2048]),
        t("mtp.layers.0.mlp.experts.0.gate_proj.weight", "F8_E4M3", &[512, 2048]),
        t("mtp.layers.0.mlp.experts.0.gate_proj.weight_scale_inv", "F32", &[4, 16]),
    ];
    write_snapshot(dir.path(), &official(), &tensors, None);
    let checkpoint = Checkpoint::open(dir.path()).unwrap();

    // Role inventories include MTP tensors when speculator=true and exclude them when false or Spark.
    let with_mtp = required_tensors_with_families(crate::FAMILIES, &checkpoint, ReadRole::Coordinator { local_experts: false, speculator: true }).unwrap();
    assert!(with_mtp.contains("mtp.fc_hidden.weight"));
    assert!(with_mtp.contains("mtp.layers.0.mlp.experts.0.gate_proj.weight"));
    assert!(with_mtp.contains("mtp.layers.0.mlp.experts.0.gate_proj.weight_scale_inv"));
    for role in [
        ReadRole::Coordinator { local_experts: true, speculator: false },
        ReadRole::Spark { rank: 0, world: 4 },
    ] {
        let req = required_tensors_with_families(crate::FAMILIES, &checkpoint, role).unwrap();
        assert!(!req.iter().any(|name| name.starts_with("mtp.")), "{role:?} must omit mtp.*");
    }

    // Plan components: Ready with rejected == 0 and bytes > 0 when NativeMtp, Disabled with bytes == 0 when None.
    let input = PlanInput::open_with_families(dir.path(), crate::FAMILIES).unwrap();
    let on = input.plan(&PlanOptions { draft_ownership: Some(DraftOwnership::NativeMtp), ..Default::default() }).unwrap();
    let off = input.plan(&PlanOptions { draft_ownership: Some(DraftOwnership::None), ..Default::default() }).unwrap();
    for which in [Component::Speculator, Component::SpeculatorExpert] {
        let c_on = on.components.iter().find(|c| c.component == which).unwrap();
        let c_off = off.components.iter().find(|c| c.component == which).unwrap();
        assert_eq!(c_on.status, Status::Ready, "{which:?} on");
        assert_eq!(c_on.rejected, 0, "{which:?} on rejected");
        assert!(c_on.bytes > 0, "{which:?} on bytes");
        assert_eq!(c_off.status, Status::Disabled, "{which:?} off");
        assert_eq!(c_off.bytes, 0, "{which:?} off bytes");
    }

    // Host-cache geometry includes MTP KV and mark deltas across all 5 KV formats without widening 1 layer into depth.
    let model = QWEN4_MOE.open(&checkpoint).unwrap();
    for &kv in GqaRowServingLayout::ALL {
        let mut opts_off = LayoutOptions::default();
        opts_off.qwen_kv = kv;
        opts_off.native_mtp_layers = 0;
        let mut opts_on = opts_off.clone();
        opts_on.native_mtp_layers = 3; // recursive depth 3 still maps to 1 stored native MTP layer
        let mut report_off = off.clone();
        let mut report_on = on.clone();
        let (geom_off, _, _) = cuteafd_loader_plan::plan::layout::selected_host_geometry(&mut report_off, &opts_off, &checkpoint, model.as_ref(), &input).unwrap();
        let (geom_on, _, _) = cuteafd_loader_plan::plan::layout::selected_host_geometry(&mut report_on, &opts_on, &checkpoint, model.as_ref(), &input).unwrap();
        assert!(geom_on.page_bytes > geom_off.page_bytes, "{kv}: MTP adds full-attention KV unit bytes");
        assert_eq!(geom_on.mark_bytes - geom_off.mark_bytes, 8192 * 2 + 784, "{kv}: MTP adds 1 pending stream row and index tail");
    }
}

/// Explicit CPU replay using real checkpoint headers and installed program
/// manifest, not a live GPU/host capacity query or native model execution.
#[test]
#[ignore = "requires the separately supplied Qwen4/DFlash2 snapshots and PROGRAMS manifest"]
fn qwen4_moe_dflash_real_headers_fixed_budget() -> anyhow::Result<()> {
    use cuteafd_loader_placement::{placement::planner::serving::BlasHead, placement::planner::serving::BLAS_INITIALIZATION_OWNER, placement::planner::serving::CUBLAS_HANDLE_OWNER};
    use cuteafd_loader_plan::{plan::ExpertPlacement, plan::PlanInput, plan::PlanOptions};
    use cuteafd_core::{GqaPlaneKvLayout, GqaRowServingLayout};
    use std::path::PathBuf;
    let target = PathBuf::from(std::env::var("CUTEAFD_QWEN579_TARGET")?);
    let draft = PathBuf::from(std::env::var("CUTEAFD_QWEN579_DFLASH")?);
    let manifest = PathBuf::from(std::env::var("CUTEAFD_QWEN579_PROGRAMS")?);
    // Recorded fixed inputs from #560 cold plan, not current host availability.
    let gpu_bytes = 101_970_345_984;
    let host = (197_356_064_768, 95_845_646_336);
    let input = PlanInput::open_with_families(&target, crate::FAMILIES)?;
    for (head, external) in [(BlasHead::TensorLt, false), (BlasHead::TensorLt, true), (BlasHead::Gemm, true)] {
        let mut opts = PlanOptions::default();
        opts.placement = ExpertPlacement::Local;
        opts.vision = cuteafd_loader_plan::plan::MediaMode::Off;
        opts.audio = cuteafd_loader_plan::plan::MediaMode::Off;
        opts.decode_rows = Some(64);
        opts.coordinator_gpu_budget_bytes = gpu_bytes;
        opts.coordinator_budget_bytes = gpu_bytes;
        opts.inventory_host_memory = Some(host);
        opts.inventory_workspace_manifest = Some(manifest.clone());
        opts.mapped_scale_host_budget_bytes = Some(host.1);
        let mut layout = cuteafd_loader_plan::plan::layout::LayoutOptions::default();
        layout.rtx_bytes = vec![gpu_bytes];
        layout.physical_sms = Some(188);
        layout.host_memory = Some(host);
        layout.concurrency = 4;
        layout.decode_rows = 64;
        layout.prefill_rows = 4096;
        layout.prefill_unit_rows = Some(4096);
        layout.prefill_waves = 1;
        layout.context_tokens = 32_768;
        layout.pool_tokens = Some(32_768);
        layout.qwen_kv = GqaRowServingLayout::Fp8;
        layout.draft_kv_cache = GqaPlaneKvLayout::Fp8;
        layout.native_mtp_layers = 0;
        layout.qwen4_moe_drafter_snapshot = external.then(|| draft.clone());
        layout.decode_graphs = false;
        layout.mimo_prefix_entries = 32;
        layout.mimo_prefix_mark_bytes = 2 << 30;
        layout.workspace_manifest = Some(manifest.clone());
        layout.bf16_target_head = head;
        layout.weight_budget_bytes = gpu_bytes;
        opts.layout = Some(layout);
        let report = input.plan(&opts)?;
        assert!(report.fits && report.placement_supported, "{head:?} {external}: {:?}", report.hints);
        let layout = report.memory_layout.as_ref().expect("local planner layout");
        let ledger = report.phase_ledger.as_ref().expect("solved phase ledger");
        assert_eq!(layout.devices.len(), 1);
        assert_eq!(layout.pool_tokens, 32_768);
        let items = &layout.devices[0].items;
        let owner_bytes = |prefix: &str| items.iter().filter(|i| i.group.starts_with(prefix)).map(|i| i.bytes).collect::<Vec<_>>();
        assert_eq!(owner_bytes(BLAS_INITIALIZATION_OWNER), vec![2 << 20]);
        assert_eq!(owner_bytes(CUBLAS_HANDLE_OWNER), if external { vec![64 << 20] } else { vec![] });
        for phase in &ledger.phases {
            assert!(phase.owned + phase.opaque <= phase.available, "{phase:?}");
        }
        println!("CPU_SIMULATED_CAPACITY head={head:?} external={external} pool={} context={} host={} init={} handles={} min_margin={}",
            layout.pool_tokens, ledger.served_context_tokens, report.host_budget_bytes,
            owner_bytes(BLAS_INITIALIZATION_OWNER).iter().sum::<u64>(),
            owner_bytes(CUBLAS_HANDLE_OWNER).iter().sum::<u64>(),
            ledger.phases.iter().map(|p| p.available - p.owned - p.opaque).min().unwrap());
    }
    Ok(())
}

#[test]
fn cache_geometry_admits_1_and_2rtx_bms_and_i4mr_and_refuses_mtp_and_i8_i4mr() {
    use cuteafd_loader_placement::{serving_capacity::CacheOptions, serving_capacity::KvPlacement};
    use cuteafd_core::GqaRowServingLayout;
    let model = QWEN4_MOE.open(&checkpoint(official())).unwrap();
    for kv in [GqaRowServingLayout::I4m, GqaRowServingLayout::I8I4m, GqaRowServingLayout::I4mr] {
        let single = model
            .cache_geometry(CacheOptions {
                coordinator_ranks: 1,
                native_mtp_layers: 0,
                qwen_kv: kv,
                ..Default::default()
            })
            .unwrap_or_else(|e| panic!("1-RTX {kv:?} failed: {e}"))
            .expect("1-RTX BMS geometry");
        assert_eq!(single.ranks.len(), 1);
        assert!(single.ranks[0].persistent_unit_bytes > 0 && single.ranks[0].retained_mark_bytes > 0);

        let dual = model
            .cache_geometry(CacheOptions {
                coordinator_ranks: 2,
                native_mtp_layers: 0,
                qwen_kv: kv,
                ..Default::default()
            })
            .unwrap_or_else(|e| panic!("2-RTX {kv:?} failed: {e}"))
            .expect("2-RTX BMS geometry");
        assert_eq!(dual.ranks.len(), 2);
        assert_eq!(dual.placement, KvPlacement::PartitionedLayers);
        assert_eq!(
            dual.ranks.iter().map(|r| r.persistent_unit_bytes).sum::<u64>(),
            single.ranks[0].persistent_unit_bytes
        );
        assert_eq!(
            dual.ranks.iter().map(|r| r.retained_mark_bytes).sum::<u64>(),
            single.ranks[0].retained_mark_bytes
        );

        for ranks in [1usize, 2] {
            assert!(
                model
                    .cache_geometry(CacheOptions {
                        coordinator_ranks: ranks,
                        native_mtp_layers: 1,
                        qwen_kv: kv,
                        ..Default::default()
                    })
                    .is_err(),
                "ranks={ranks} {kv:?} must refuse native MTP"
            );
        }
    }
    for ranks in [1usize, 2] {
        assert!(
            model
                .cache_geometry(CacheOptions {
                    coordinator_ranks: ranks,
                    native_mtp_layers: 0,
                    qwen_kv: GqaRowServingLayout::I8I4mr,
                    ..Default::default()
                })
                .is_err(),
            "ranks={ranks} must refuse i8:i4mr"
        );
    }
}

#[test]
fn fitq2_native_plan_reports_stored_weights_without_authorizing_launch() -> anyhow::Result<()> {
    use cuteafd_loader_io::formats::fitq2::{fixture::generate, MANIFEST};
    use cuteafd_loader_placement::plan::fitq_prefill::{declared_codebook, Request};
    use cuteafd_loader_plan::plan::{PlanInput, PlanOptions};
    use std::fs;

    for split in [false, true] {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let mut manifest = generate(root, split);
        // The physical names in this generator have no module suffixes.
        let records = manifest["tensors"].as_object_mut().unwrap();
        for (from, to) in [
            ("model.layers.0.q_proj.weight", "model.layers.0.mlp.experts.0.down_proj.weight"),
            ("model.layers.0.k_proj.weight", "mtp.layers.0.mlp.experts.0.up_proj.weight"),
        ] {
            let weight = records.remove(from).unwrap();
            records.insert(to.into(), weight);
        }
        manifest["meta"]["a8_block_size"] = serde_json::Value::Null;
        fs::write(root.join(MANIFEST), serde_json::to_vec(&manifest)?)?;
        let path = root.join("config.json");
        let generated: serde_json::Value = serde_json::from_slice(&fs::read(&path)?)?;
        let mut config = official();
        config["quantization_config"] = generated["quantization_config"].clone();
        assert_eq!(declared_codebook(&config), Some(cuteafd_loader_io::Exl3Codebook::FitqF32));
        fs::write(path, serde_json::to_vec(&config)?)?;

        let input = PlanInput::open_with_families(root, crate::FAMILIES)?;
        let mut options = PlanOptions {
            spark_budget_bytes: Some(1 << 30),
            inventory_host_memory: Some((16 << 30, 8 << 30)),
            ..Default::default()
        };
        let report = input.plan_spark_count(&options, 6, Some(2))?;
        assert_eq!(report.family.as_deref(), Some("qwen4_moe"));
        assert_eq!(report.runtime, Some(RuntimeStatus::Planned));
        assert!(!report.fits && !report.executable() && !report.wip_launchable());
        assert!(report.config_error.is_none() && report.memory_layout.is_none());
        assert!(report.hints.iter().any(|h| h.what.contains("FITQ 2.0")));
        let summary = report.fitq2.as_ref().unwrap();
        assert_eq!(summary.routed_codes["model.layers.0.mlp"], [1046]);
        assert_eq!(summary.routed_tp, 2);
        let local_down = &summary.routed_per_rank["model.layers.0.mlp"];
        assert_eq!((local_down.tiles, local_down.row_scales), (12288, 512));
        assert_eq!((local_down.input_signs, local_down.output_signs), (256, 256));
        assert_eq!(summary.routed_bytes, 24576 + 512 + 16);
        assert_eq!(summary.dense_bytes, 0);
        assert_eq!(summary.input_sign_bytes, 32);
        assert_eq!(summary.exact_bytes, 512);
        assert_eq!(summary.inactive_bytes, 32768 + 512 + 16);
        assert_eq!(summary.stored_bytes, input.checkpoint().tensors.iter().map(|t| t.meta.byte_length).sum::<u64>());
        assert_eq!(serde_json::to_value(&report)?["fitq2"]["stored_bytes"], summary.stored_bytes);
        assert!(cuteafd_loader_plan::plan::render(&report).contains("native FITQ inventory only"));
        assert!(input.plan_spark_count(&options, 6, Some(3)).is_err());
        let mut layout = cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().layout();
        layout.fitq_prefill = Request::Exact;
        options.layout = Some(layout);
        let local = input.plan_spark_count(&options, 6, Some(0))?;
        assert!(!local.executable() && local.memory_layout.is_none());
        let local = local.fitq2.unwrap();
        assert_eq!(local.stored_bytes, summary.stored_bytes);
        assert_eq!(local.routed_tp, 2);
        assert_eq!(local.routed_per_rank, summary.routed_per_rank);
        options.layout.as_mut().unwrap().rtx_bytes.truncate(1);
        let single = input.plan_spark_count(&options, 6, Some(0))?.fitq2.unwrap();
        assert_eq!(single.routed_tp, 1);
        let whole = &single.routed_per_rank["model.layers.0.mlp"];
        assert_eq!((whole.tiles, whole.row_scales), (24576, 512));
        assert_eq!((whole.input_signs, whole.output_signs), (512, 256));
        options.layout.as_mut().unwrap().fitq_prefill = Request::Int8;
        assert!(input.plan_spark_count(&options, 6, Some(2)).unwrap_err().to_string().contains("a8_block_size"));
    }
    Ok(())
}

#[test]
fn qwen4_moe_plan_input_attention_placement_heads_admits_with_qwen4moe2_and_refuses_without() -> anyhow::Result<()> {
    use crate::placement::families::qwen4::moe_plan::tests::{
        build_union_program_kit, build_union_program_kit_with_head_split, synthetic_qwen4_moe_checkpoint,
    };
    use crate::plan::testing;
    use cuteafd_core::DType;
    use cuteafd_loader_placement::{
        placement::AttentionPlacement,
        serving_capacity::{CacheOptions, KvPlacement},
    };
    use cuteafd_loader_plan::plan::{layout::LayoutOptions, spec::DraftOwnership, ExpertPlacement, MediaMode, PlanInput, PlanOptions};

    // 1. Model::cache_geometry keeps PartitionedLayers by default and switches to PartitionedHeads only on Heads.
    let model = QWEN4_MOE.open(&checkpoint(official()))?;
    let default_geom = model
        .cache_geometry(CacheOptions { coordinator_ranks: 2, ..Default::default() })?
        .expect("2-RTX default geometry");
    assert_eq!(default_geom.placement, KvPlacement::PartitionedLayers);
    let heads_geom = model
        .cache_geometry(CacheOptions {
            coordinator_ranks: 2,
            attention_placement: Some(AttentionPlacement::Heads),
            ..Default::default()
        })?
        .expect("2-RTX heads geometry");
    assert_eq!(heads_geom.placement, KvPlacement::PartitionedHeads);

    // 2. Build the official snapshot once and test PlanInput::plan with and without qwen4moe2 exports.
    let ckpt = synthetic_qwen4_moe_checkpoint()?;
    let tensors: Vec<_> = ckpt
        .tensors
        .iter()
        .map(|entry| {
            let dtype = match &entry.meta.dtype {
                DType::Bf16 => "BF16",
                DType::F32 => "F32",
                DType::F8E4M3 => "F8_E4M3",
                DType::I64 => "I64",
                other => panic!("unexpected Qwen4 MoE dtype {other:?}"),
            };
            testing::t(entry.meta.name.clone(), dtype, &entry.meta.shape)
        })
        .collect();
    let snap_dir = tempfile::tempdir()?;
    testing::write_snapshot(snap_dir.path(), &ckpt.config, &tensors, None);
    let input = PlanInput::open_with_families(snap_dir.path(), crate::FAMILIES)?;

    let base_kit_dir = tempfile::tempdir()?;
    let (base_manifest, _) = build_union_program_kit(base_kit_dir.path(), true)?;
    let heads_kit_dir = tempfile::tempdir()?;
    let (heads_manifest, _) = build_union_program_kit_with_head_split(heads_kit_dir.path(), true, true)?;

    let make_opts = |manifest: std::path::PathBuf, placement: ExpertPlacement, attention: Option<AttentionPlacement>| {
        let mut layout = LayoutOptions::default();
        layout.rtx_bytes = vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; 2];
        layout.head_split = true;
        layout.host_memory = Some(testing::SimulatedHost::raptor().host_ram);
        layout.native_mtp_layers = 0;
        layout.concurrency = 16;
        layout.prefill_rows = 2048;
        layout.decode_graphs = true;
        layout.workspace_manifest = Some(manifest);
        PlanOptions {
            placement,
            vision: MediaMode::Off,
            audio: MediaMode::Off,
            draft_ownership: Some(DraftOwnership::None),
            attention_placement: attention,
            layout: Some(layout),
            ..Default::default()
        }
    };

    // Without qwen4moe2 in PROGRAMS.json: default (None -> Layers) admits, explicit Heads fails closed naming qwen4moe2_*.
    let default_report = input.plan(&make_opts(base_manifest.clone(), ExpertPlacement::Local, None))?;
    assert!(default_report.fits && default_report.placement_supported && default_report.native_serving_admitted);
    let missing_report = input.plan(&make_opts(base_manifest, ExpertPlacement::Local, Some(AttentionPlacement::Heads)))?;
    assert!(!missing_report.native_serving_admitted);
    assert!(
        missing_report.hints.iter().any(|h| h.what.contains("qwen4moe2_")),
        "expected missing qwen4moe2_* refusal hint, got: {:?}",
        missing_report.hints
    );

    // With qwen4moe2 in PROGRAMS.json: admits 2x RTX-only AND 2x RTX + 4 Sparks (onboard=0 and onboard=20).
    let local_heads = input.plan(&make_opts(heads_manifest.clone(), ExpertPlacement::Local, Some(AttentionPlacement::Heads)))?;
    assert!(
        local_heads.fits && local_heads.placement_supported && local_heads.native_serving_admitted,
        "2x RTX local heads should admit: {:?}",
        local_heads.hints
    );
    let local_layout = local_heads.memory_layout.as_ref().expect("2x RTX local heads layout");
    assert_eq!(local_layout.devices.len(), 2);
    // `auto` context exceeds the measured 4,096-token census -> emits `[UNQUALIFIED_WORK]`;
    // pinning context <= 4,096 at C <= 16 stays inside the measured regime (silent).
    assert!(
        local_heads.unqualified_work_warnings.iter().any(|w| w.area == "decode_graph_reserve" && w.family == "qwen4_moe"),
        "heads exact-row plan with auto (>4096) context must emit decode_graph_reserve warning: {:?}",
        local_heads.unqualified_work_warnings
    );
    let mut measured_opts = make_opts(heads_manifest.clone(), ExpertPlacement::Local, Some(AttentionPlacement::Heads));
    measured_opts.layout.as_mut().unwrap().context_tokens = 4_096;
    let measured_heads = input.plan(&measured_opts)?;
    assert!(
        measured_heads.fits && measured_heads.native_serving_admitted
            && measured_heads.unqualified_work_warnings.iter().all(|w| w.area != "decode_graph_reserve"),
        "heads exact-row plan at C=16, ctx=4096 must not emit decode_graph_reserve warning: {:?}",
        measured_heads.unqualified_work_warnings
    );

    // Custom `KV_DECODE_RESERVE_CHUNK` propagates through `LayoutOptions -> build_shape -> QwenMoe`
    // and changes the admitted heads exact-row graph reserve at 64K context (`chunk=1024 < 16384 < 32768`).
    let heads_graph_bytes = |chunk: u64| -> anyhow::Result<[u64; 2]> {
        let mut opts = make_opts(heads_manifest.clone(), ExpertPlacement::Local, Some(AttentionPlacement::Heads));
        let layout = opts.layout.as_mut().unwrap();
        layout.native_mtp_layers = 1;
        layout.context_tokens = 65_536;
        layout.kv_decode_reserve_chunk = chunk;
        opts.draft_ownership = None;
        let rep = input.plan(&opts)?;
        assert!(rep.fits && rep.native_serving_admitted, "chunk={chunk}: {:?}", rep.hints);
        let mem = rep.memory_layout.as_ref().expect("heads memory layout");
        let graph_for = |gpu: u32| -> u64 {
            mem.devices
                .iter()
                .find(|d| d.kind == cuteafd_core::memory_layout::DeviceKind::Rtx && d.index == gpu)
                .expect("rtx device")
                .items
                .iter()
                .filter(|item| item.group.contains("graph"))
                .map(|item| item.bytes)
                .sum()
        };
        Ok([graph_for(0), graph_for(1)])
    };
    let g_small = heads_graph_bytes(1_024)?;
    let g_default = heads_graph_bytes(16_384)?;
    let g_large = heads_graph_bytes(32_768)?;
    assert!(
        g_small[0] < g_default[0] && g_default[0] < g_large[0]
            && g_small[1] < g_default[1] && g_default[1] < g_large[1],
        "expected heads exact graph reserve to grow with KV_DECODE_RESERVE_CHUNK at 64K: small={g_small:?} default={g_default:?} large={g_large:?}"
    );
    // Explicit `DECODE_GRAPH_BUCKETS=on` on `heads` scales across 4K -> 32K -> 1M (while
    // `auto` remains byte-identical to `off` at exact-row reserves).
    let heads_graph_for_mode = |mode: cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode, ctx: u64, chunk: u64| -> anyhow::Result<[u64; 2]> {
        let mut opts = make_opts(heads_manifest.clone(), ExpertPlacement::Local, Some(AttentionPlacement::Heads));
        let layout = opts.layout.as_mut().unwrap();
        layout.decode_graph_buckets = mode;
        layout.native_mtp_layers = 1;
        layout.context_tokens = ctx;
        layout.kv_decode_reserve_chunk = chunk;
        opts.draft_ownership = None;
        let rep = input.plan(&opts)?;
        assert!(rep.fits && rep.native_serving_admitted, "mode={mode:?} ctx={ctx} chunk={chunk}: {:?}", rep.hints);
        let mem = rep.memory_layout.as_ref().expect("heads memory layout");
        let graph_for = |gpu: u32| -> u64 {
            mem.devices
                .iter()
                .find(|d| d.kind == cuteafd_core::memory_layout::DeviceKind::Rtx && d.index == gpu)
                .expect("rtx device")
                .items
                .iter()
                .filter(|item| item.group.contains("graph"))
                .map(|item| item.bytes)
                .sum()
        };
        Ok([graph_for(0), graph_for(1)])
    };
    use cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode;
    assert_eq!(
        heads_graph_for_mode(BucketsMode::Auto, 32_768, 16_384)?,
        heads_graph_for_mode(BucketsMode::Off, 32_768, 16_384)?,
        "heads auto must stay byte-identical to off until Step 4 live GPU A/B promotion"
    );
    assert_eq!(heads_graph_for_mode(BucketsMode::Auto, 32_768, 16_384)?, [670 << 20, 656 << 20]);
    assert_eq!(heads_graph_for_mode(BucketsMode::On, 4_096, 16_384)?, [156 << 20, 156 << 20]);
    assert_eq!(heads_graph_for_mode(BucketsMode::On, 32_768, 16_384)?, [212 << 20, 216 << 20]);
    assert_eq!(heads_graph_for_mode(BucketsMode::On, 1_048_576, 16_384)?, [280 << 20, 284 << 20]);
    let live_small = heads_graph_for_mode(BucketsMode::On, 32_768, 1_024)?;
    let live_default = heads_graph_for_mode(BucketsMode::On, 32_768, 16_384)?;
    assert_eq!(live_small, [172 << 20, 174 << 20]);
    assert!(live_small[0] < live_default[0] && live_small[1] < live_default[1]);

    for onboard in [0usize, 20] {
        let mut opts = make_opts(heads_manifest.clone(), ExpertPlacement::Sparks { ranks: 4 }, Some(AttentionPlacement::Heads));
        opts.layout.as_mut().unwrap().spark_bytes = 128 << 30;
        opts.layout.as_mut().unwrap().prefill_waves = 2;
        opts.layout.as_mut().unwrap().onboard = Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(onboard));
        let hybrid = input.plan(&opts)?;
        assert!(
            hybrid.fits && hybrid.placement_supported && hybrid.native_serving_admitted,
            "2x RTX + 4 Sparks onboard={onboard} heads should admit: {:?}",
            hybrid.hints
        );
        assert_eq!(hybrid.onboard_layers, Some(onboard));
    }

    // 3. Explicit DECODE_ROWS=32 normalizes through decode_capacity() to 64 in build_shape and
    //    admits identically to DECODE_ROWS=64 under ATTENTION_PLACEMENT=heads (matching serving).
    let cfg = Qwen4MoeFp8::configuration(&ckpt.config)?;
    for attention in [AttentionPlacement::Layers, AttentionPlacement::Heads] {
        let mut narrow_layout = cuteafd_loader_plan::plan::layout::LayoutOptions::default();
        narrow_layout.rtx_bytes = vec![96 << 30, 96 << 30];
        narrow_layout.decode_rows = 32;
        let shape = placement::build_shape(&cfg, &narrow_layout, 0, 2048, 1, attention);
        assert_eq!(shape.decode_rows, 64, "DECODE_ROWS=32 must normalize to decode_capacity 64 ({attention})");

        narrow_layout.decode_rows = 128;
        let wide_shape = placement::build_shape(&cfg, &narrow_layout, 0, 2048, 1, attention);
        assert_eq!(wide_shape.decode_rows, 128, "DECODE_ROWS=128 must remain 128 for fail-closed refusal ({attention})");
    }
    let mut narrow_opts = make_opts(heads_manifest.clone(), ExpertPlacement::Local, Some(AttentionPlacement::Heads));
    narrow_opts.decode_rows = Some(32);
    let narrow_heads = input.plan(&narrow_opts)?;
    assert!(
        narrow_heads.fits && narrow_heads.placement_supported && narrow_heads.native_serving_admitted,
        "2x RTX local heads with DECODE_ROWS=32 should admit via decode_capacity(32)==64: {:?}",
        narrow_heads.hints
    );
    assert_eq!(
        narrow_heads.memory_layout.as_ref().map(|m| m.pool_tokens),
        local_heads.memory_layout.as_ref().map(|m| m.pool_tokens),
        "DECODE_ROWS=32 must price the same 64-row decode capacity as DECODE_ROWS=64"
    );

    // 4. DECODE_ROWS=128 with ATTENTION_PLACEMENT=heads refuses cleanly via PlanInput::plan
    //    AND when passed directly into placement::layout (no unreachable dead check).
    let mut wide_opts = make_opts(heads_manifest.clone(), ExpertPlacement::Local, Some(AttentionPlacement::Heads));
    wide_opts.decode_rows = Some(128);
    let wide_err = input.plan(&wide_opts).unwrap_err();
    let wide_msg = wide_err.to_string();
    assert!(
        wide_msg.contains("--decode-rows=128") && wide_msg.contains("supported up to 64")
            && !wide_msg.contains("Step 2") && !wide_msg.contains("#1595"),
        "expected clear 128-row plan refusal, got: {wide_msg}"
    );

    let mut direct_layout = wide_opts.layout.unwrap();
    direct_layout.decode_rows = 128;
    let mut direct_report = local_heads.clone();
    direct_report.hints.clear();
    direct_report.placement_supported = true;
    direct_report.requested_attention = Some(AttentionPlacement::Heads);
    let _ = placement::layout(&cfg, &input, &mut direct_report, &mut direct_layout, ExpertPlacement::Local);
    assert!(
        !direct_report.placement_supported
            && direct_report.hints.iter().any(|h| h.what.contains("ATTENTION_PLACEMENT=heads")
                && h.what.contains("DECODE_ROWS > 64")
                && !h.what.contains("Step 2")
                && !h.what.contains("#1595")),
        "expected MoeLaunch DECODE_ROWS=128 refusal from placement::layout, got: {:?}",
        direct_report.hints
    );
    Ok(())
}
