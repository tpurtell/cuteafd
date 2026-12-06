use super::*;
use crate::plan::format::QuantOperand;

/// The official config.json at 7e689cc8: text configuration plus its vision and quantization sections.
fn official() -> serde_json::Value {
    let mut config: serde_json::Value =
        serde_json::from_str(include_str!("../../../../tests/fixtures/qwen4_moe_text_config.json")).unwrap();
    let excerpt: serde_json::Value =
        serde_json::from_str(include_str!("../../../../tests/fixtures/qwen4_moe_fp8_first_expert.json")).unwrap();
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
    let family = crate::plan::family::registry().iter().copied().find(|f| f.id() == "qwen4_moe")
        .expect("qwen4_moe is registered");
    let moe = checkpoint(official());
    assert_eq!(crate::plan::family::detect(&moe).map(|f| f.id()), Some("qwen4_moe"));
    assert_eq!(crate::plan::family::registry().iter().filter(|f| f.detect(&moe)).count(), 1);
    let flash = checkpoint(crate::plan::testing::qwen4_config(48));
    assert_eq!(crate::plan::family::detect(&flash).map(|f| f.id()), Some("qwen4"));
    assert!(!family.detect(&flash));
    // Serving stays Planned until the shared admission is qualified on hardware.
    assert_eq!(family.runtime(), RuntimeStatus::Planned);
    assert!(matches!(family.decode_lanes(), crate::plan::decode_lanes::LaneSupport::One { reason } if reason.contains("#744")));
    assert_eq!(family.decode_rows().max_for_gpus(1), 64);
    assert_eq!(family.decode_rows().max_for_gpus(2), 64);
    assert_eq!(family.spark_decode(), Some(crate::plan::spark_executions::SparkDecode { rows: 64 }));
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
    use crate::serving_capacity::{CacheOptions, KvPlacement};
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
    assert!(model.accepts(&TensorRole::new(Component::Speculator), "mtp.fc_hidden", &mut bf16(&[2048, 2048])).is_err());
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
    use crate::placement::planner::Baseline;
    use crate::plan::layout::LayoutOptions;
    use cuteafd_core::{GqaRowServingLayout, PhysicalKvLayout};
    let cfg = Qwen4MoeFp8::configuration(&official()).unwrap();
    for &kv in GqaRowServingLayout::ALL {
        let mut opts = LayoutOptions::default();
        opts.qwen_kv = kv;
        opts.rtx_bytes = vec![96 << 30, 96 << 30];
        let shape = placement::build_shape(&cfg, &opts, 4, 2752, 3);
        assert_eq!(shape.kv_format, kv);
        assert_eq!(shape.decode_rows, 64);
        assert!(shape.separate_prefill_slot);
        let narrow = placement::build_shape(&cfg, &opts, 4, 64, 1);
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
    use crate::plan::layout::LayoutOptions;
    let cfg = Qwen4MoeFp8::configuration(&official()).unwrap();
    for c in [16, 17, 64] {
        assert!(cuteafd_core::concurrency::validate("qwen4_moe", c).is_ok());
        let mut opts = LayoutOptions::default();
        opts.rtx_bytes = vec![96 << 30];
        opts.concurrency = c;
        opts.state_slots = None;
        opts.native_mtp_layers = 0;
        let shape = placement::build_shape(&cfg, &opts, 0, 128, 1);
        assert_eq!(u64::from(shape.sequences), cuteafd_core::concurrency::state_slots(c));
        assert_eq!((shape.rtx, shape.sparks, shape.prefill_rows, shape.prefill_waves, shape.decode_rows), (1, 0, 128, 1, 64));
        assert!(shape.separate_prefill_slot && !shape.mtp);
    }
    assert!(cuteafd_core::concurrency::validate("qwen4_moe", 65).is_err());
    assert_eq!(QWEN4_MOE.runtime(), RuntimeStatus::Planned);
}

#[test]
fn multiwave_prefill_unit_capacity_selection_matches_shared_contract() {
    use crate::serving_capacity::prefill_waves::{prefill_shape, PrefillError, PrefillOverrides};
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
fn wip_serving_admission_admits_calibrated_single0spark_and_fails_closed_otherwise() {
    use crate::placement::families::qwen4::moe_plan::tests::{
        build_union_program_kit, synthetic_qwen4_moe_checkpoint,
    };
    use crate::plan::{layout::LayoutOptions, testing, MediaMode, PlanInput, PlanOptions};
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

    let input = PlanInput::open(snap_dir.path()).unwrap();

    // 1. Inventory-only plan (no --layout) must stay un-admitted.
    let inv = input.plan(&PlanOptions::default()).unwrap();
    assert_eq!(inv.family.as_deref(), Some("qwen4_moe"));
    assert_eq!(inv.runtime, Some(RuntimeStatus::Planned));
    assert!(!inv.native_serving_admitted && !inv.wip_launchable() && !inv.executable());

    let make_options = |rtx_gpus: usize, decode_graphs: bool, manifest: Option<std::path::PathBuf>, vision: MediaMode| {
        let mut opts = PlanOptions {
            placement: crate::plan::ExpertPlacement::Local,
            vision,
            audio: MediaMode::Off,
            draft_ownership: Some(crate::plan::spec::DraftOwnership::None),
            ..Default::default()
        };
        let mut layout = LayoutOptions::default();
        layout.rtx_bytes = vec![crate::placement::inventory::PRO_TOTAL_BYTES; rtx_gpus];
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
    //    admits WIP serving (`wip_launchable = true`) while keeping `RuntimeStatus::Planned` (`executable = false`).
    for decode_graphs in [true, false] {
        let report = input
            .plan(&make_options(1, decode_graphs, Some(manifest_path.clone()), MediaMode::Off))
            .unwrap();
        assert_eq!(report.runtime, Some(RuntimeStatus::Planned));
        assert!(
            report.fits && report.placement_supported && report.native_serving_admitted,
            "Single0Spark graphs={decode_graphs} should admit WIP serving: {:?}",
            report.hints
        );
        assert!(report.wip_launchable(), "Single0Spark graphs={decode_graphs} must be wip_launchable");
        assert!(!report.executable(), "Planned qwen4_moe must never be release-executable yet");
    }

    // 4. Calibrated Dual0Spark (graphs ON and OFF) admits WIP serving while staying Planned.
    for decode_graphs in [true, false] {
        let dual_report = input
            .plan(&make_options(2, decode_graphs, Some(manifest_path.clone()), MediaMode::Off))
            .unwrap();
        assert_eq!(dual_report.runtime, Some(RuntimeStatus::Planned));
        assert!(
            dual_report.fits && dual_report.placement_supported && dual_report.native_serving_admitted,
            "Dual0Spark graphs={decode_graphs} should admit WIP serving: {:?}",
            dual_report.hints
        );
        assert!(dual_report.wip_launchable(), "Dual0Spark graphs={decode_graphs} must be wip_launchable");
        assert!(!dual_report.executable(), "Planned qwen4_moe must never be release-executable yet");
    }

    // 5. Calibrated SingleSparks and DualSparks solve QwenMoe placement cleanly on a
    //    Spark-attached ProgramKit for both decode_graphs=true and decode_graphs=false
    //    (charging exact calibrated RTX reserves and zero Spark graph reserve when ON),
    //    while preserving the unrelated qwen4moe:fp8 Spark-recipe refusal
    //    (`placement_supported=false`) and Planned status (`executable=false`).
    let spark_kit_dir = tempfile::tempdir().unwrap();
    let (spark_manifest_path, _spark_lib_path) = build_union_program_kit(spark_kit_dir.path(), true).unwrap();
    cuteafd_core::memory_policy::MemoryPolicy::default().scoped(|| {
        for (label, rtx_gpus, expected_rtx_graph_bytes) in [
            ("SingleSparks", 1usize, 138u64 << 20),
            ("DualSparks", 2usize, 142u64 << 20),
        ] {
            for decode_graphs in [true, false] {
                let mut opts = make_options(rtx_gpus, decode_graphs, Some(spark_manifest_path.clone()), MediaMode::Off);
                opts.placement = crate::plan::ExpertPlacement::Sparks { ranks: 4 };
                opts.layout.as_mut().unwrap().spark_bytes = 128 << 30;
                opts.layout.as_mut().unwrap().prefill_rows = 2048;
                let report = input.plan(&opts).unwrap();
                assert_eq!(report.runtime, Some(RuntimeStatus::Planned), "{label} graphs={decode_graphs}");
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
                // Preserve the unrelated qwen4moe:fp8 Spark-recipe refusal (not weakened by graph calibration).
                assert!(!report.placement_supported, "{label} graphs={decode_graphs} preserves qwen4moe:fp8 Spark-recipe refusal");
                assert!(!report.wip_launchable() && !report.executable(), "{label} graphs={decode_graphs}");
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
        }
    });

    // 6. Bundled vision uses shared `QwenEncoders` admission across 0-Spark 1RTX/2RTX
    //    and Spark-attached plans, publishes `report.encoder`, `report.max_image_tokens = 1024`,
    //    `report.host_ledger`, and never admits a vision-only Spark when Auto onboards all 40 layers.
    use crate::plan::encoder::EncoderKind;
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
        opts.placement = crate::plan::ExpertPlacement::Sparks { ranks: 4 };
        opts.layout.as_mut().unwrap().spark_bytes = 128 << 30;
        opts.layout.as_mut().unwrap().prefill_rows = 2048;
        opts.layout.as_mut().unwrap().onboard = Some(crate::placement::OnboardSetting::Layers(0));
        let spark2 = input.plan(&opts).unwrap();
        assert!(spark2.native_serving_admitted, "{:?}", spark2.hints);
        assert_eq!(spark2.encoder.as_ref().map(|e| &e.kind), Some(&EncoderKind::Spark { rank: 2 }));
        // Verify Spark 2 carries exactly one vision weight item and one scratch item (zero duplicates).
        let spark2_dev = spark2.memory_layout.as_ref().unwrap().devices.iter()
            .find(|d| d.kind == cuteafd_core::memory_layout::DeviceKind::Spark && d.index == 2)
            .expect("spark2 layout");
        assert_eq!(
            spark2_dev.items.iter().filter(|i| i.group == crate::media::still_tower::vision_weight_arena_label()).count(),
            1
        );
        assert_eq!(spark2_dev.items.iter().filter(|i| i.group == "vision scratch").count(), 1);

        let mut auto_all = make_options(1, false, Some(spark_manifest_path.clone()), MediaMode::Auto);
        auto_all.placement = crate::plan::ExpertPlacement::Sparks { ranks: 4 };
        auto_all.layout.as_mut().unwrap().spark_bytes = 128 << 30;
        auto_all.layout.as_mut().unwrap().prefill_rows = 2048;
        let auto_report = input.plan(&auto_all).unwrap();
        assert!(auto_report.native_serving_admitted, "{:?}", auto_report.hints);
        assert_eq!(auto_report.onboard_layers, Some(40));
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
            opts.placement = crate::plan::ExpertPlacement::Sparks { ranks: 4 };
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
        bad_rank.placement = crate::plan::ExpertPlacement::Sparks { ranks: 4 };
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
    use crate::placement::planner::{Baseline, Budget, Device, Domain, Location, Phase, Refusal};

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
