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
    // Serving stays refused until the recipe's device-measured owners qualify.
    assert_eq!(family.runtime(), RuntimeStatus::Planned);
    assert!(matches!(family.decode_lanes(), crate::plan::decode_lanes::LaneSupport::One { reason } if reason.contains("#744")));
    assert_eq!(family.decode_rows().max_for_gpus(1), 64);
    assert_eq!(family.decode_rows().max_for_gpus(2), 64);
    assert_eq!(family.spark_decode(), Some(crate::plan::spark_executions::SparkDecode { rows: 64 }));
    let limits = family.prefill_limits();
    assert_eq!((limits.max_waves, limits.max_unit_rows, limits.capacities), (1, 4096, &CAPACITIES[..]));
    assert!(family.optional(Component::Speculator) && family.optional(Component::Vision));
    assert!(!family.optional(Component::RoutedExpert));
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
    use crate::plan::{layout::LayoutOptions, MediaMode};
    use cuteafd_core::{GqaRowServingLayout, PhysicalKvLayout};
    let cfg = Qwen4MoeFp8::configuration(&official()).unwrap();
    for &kv in GqaRowServingLayout::ALL {
        let mut opts = LayoutOptions::default();
        opts.qwen_kv = kv;
        opts.rtx_bytes = vec![96 << 30, 96 << 30];
        let shape = placement::build_shape(&cfg, &opts, 4, 4096, MediaMode::Off);
        assert_eq!(shape.kv_format, kv);
        assert_eq!(shape.decode_rows, 64);
        assert!(shape.separate_prefill_slot);
        let narrow = placement::build_shape(&cfg, &opts, 4, 64, MediaMode::Off);
        assert_eq!(narrow.prefill_rows, narrow.decode_rows);
        assert!(narrow.separate_prefill_slot);
        assert_eq!((shape.rtx, shape.sparks, shape.prefill_rows), (2, 4, 4096));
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
