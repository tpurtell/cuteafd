#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader_placement::plan::format::TrellisCodebook;
    use cuteafd_loader_placement::plan::format::Encoding;
    use serde_json::Value;
    use std::collections::BTreeSet;
    use std::fs::File;
    use std::path::Path;
    use serde_json::json;
    use std::io::Write;

    #[test]
    fn suffix_candidate_costs_equal_independent_suffix_censuses() -> Result<()> {
        use cuteafd_loader_placement::plan::testing::exlr8;
        use cuteafd_loader_plan::{plan::spark_executions::admit_family, plan::spark_executions::SparkBackend};
        let root = tempfile::tempdir()?;
        cuteafd_loader_glm5::plan::testing::exlr8::glm_admission_snapshot(root.path());
        let metadata = residency::MetadataInput::open(root.path(), "k4")?;
        let programs = cuteafd_loader_glm5::plan::testing::exlr8::glm_admission_programs();
        let geometry = cuteafd_core::ExpertGeometry { hidden: 6144, intermediate: 2048,
            experts: 256, topk: 8, layers: 2, activation: cuteafd_core::ExpertActivation::SiluUnclamped };
        for world in [1, 4, 6, 8] {
            for activations in [PrefillActivations::A16, PrefillActivations::A8] {
                let executions = admit_family("glm5", &SparkBackend::Exlr8.exports(), None, 2752, 3)?;
                // Repeated layer IDs exercise nonempty suffixes without a second
                // checkpoint; the baseline independently sums every suffix.
                let layers = [1, 1, 1];
                let costs = spark_candidate_bytes(&metadata, &programs, geometry, &executions,
                    world, &layers, activations)?;
                for count in 0..=layers.len() {
                    for rank in 0..world {
                        let expected = if count == layers.len() { 0 } else {
                            let facts = layers[count..].iter().map(|&layer|
                                metadata.admission_geometry(layer, world, rank, residency::ExpertSet::Routed))
                                .collect::<std::result::Result<Vec<_>, _>>()?;
                            let weights = facts.iter().map(|(bytes, _)| *bytes as u64).sum::<u64>();
                            let units = facts.iter().map(|(_, units)| *units).max().unwrap();
                            weights + cuteafd_loader_placement::serving_capacity::spark_waves::exlr8_worker_bytes(
                                &programs, &executions, geometry, units, activations)?
                                + cuteafd_core::memory_layout::spark_runtime_reserve_bytes(weights).unwrap()
                        };
                        assert_eq!(costs[count][rank], expected, "world={world} count={count} rank={rank}");
                    }
                }
                assert_eq!(spark_candidate_bytes(&metadata, &programs, geometry, &executions,
                    world, &[], activations)?, vec![vec![0; world]]);
            }
        }
        Ok(())
    }

    #[test]
    fn native_min_max_worker_devices_preserve_residents_and_rtx_layout() {
        use cuteafd_core::memory_layout::{DeviceKind, DeviceLayout, MemoryLayout};
        for (gpus, ranks) in [(1, 4), (2, 6)] {
            for budget in [108u64 << 30, 104u64 << 30] {
                let layout = cuteafd_loader_plan::plan::layout::LayoutOptions { spark_bytes: budget, ..Default::default() };
                let mut memory = MemoryLayout { devices: (0..gpus).map(|index| DeviceLayout {
                    kind: DeviceKind::Rtx, index, capacity_bytes: 96 << 30, worker_budget_bytes: 0,
                    items: Vec::new(), kv_tokens: 262144,
                }).collect(), pool_tokens: 262144, waste: Vec::new(), notes: Vec::new() };
                let rtx = memory.devices.clone();
                let residents = (0..ranks).map(|rank| (80 << 30) + rank as u64).collect::<Vec<_>>();
                append_spark_devices(&mut memory, &layout, &residents).unwrap();
                assert_eq!(&memory.devices[..gpus as usize], rtx.as_slice());
                assert_eq!(memory.pool_tokens, 262144);
                for (rank, device) in memory.devices[gpus as usize..].iter().enumerate() {
                    assert_eq!(device.index, rank as u32);
                    assert_eq!(device.worker_budget_bytes, budget);
                    assert_eq!(device.capacity_bytes, budget);
                    assert_eq!(device.items.len(), 3);
                    assert_eq!(device.used_bytes(), residents[rank]
                        + cuteafd_core::memory_layout::spark_runtime_reserve_bytes(residents[rank]).unwrap());
                    assert_eq!(device.items[0].bytes, residents[rank]);
                }
                let with_sparks = memory.clone();
                append_spark_devices(&mut memory, &layout, &[]).unwrap();
                assert_eq!(memory, with_sparks);
            }
        }
        let body = include_str!("../plan/exlr8_dispatch.rs").split("pub fn native_plan_of(").nth(1).unwrap();
        assert!(body.contains("append_spark_devices(&mut memory, layout, &residents)"));
    }

    #[test]
    fn native_min_vision_weights_and_scratch_are_on_spark_zero() {
        use cuteafd_core::memory_layout::{Category, DeviceKind, MemoryLayout};
        let mut memory = MemoryLayout { devices: Vec::new(), pool_tokens: 2097152,
            waste: Vec::new(), notes: Vec::new() };
        let encoder = cuteafd_loader_plan::plan::encoder::EncoderPlacement {
            kind: cuteafd_loader_plan::plan::encoder::EncoderKind::Spark { rank: 0 },
            weights: 1_128_026_176, scratch: 791_907_584, replicas: Vec::new(),
            reason: "bundled tower".into(), shortfall: 0,
        };
        append_spark_devices(&mut memory, &Default::default(), &[105_213_559_040]).unwrap();
        append_spark_encoder(&mut memory, Some(&encoder)).unwrap();
        let device = &memory.devices[0];
        assert_eq!((device.kind, device.index), (DeviceKind::Spark, 0));
        assert_eq!(device.items.len(), 5);
        assert_eq!((device.items[3].category, device.items[3].bytes), (Category::Weights, encoder.weights));
        assert_eq!((device.items[4].category, device.items[4].bytes), (Category::Workspace, encoder.scratch));
        assert_eq!(device.items.iter().map(|item| item.bytes).sum::<u64>(), 107_133_492_800
            + cuteafd_core::memory_layout::spark_runtime_reserve_bytes(105_213_559_040).unwrap());
        assert_eq!(memory.pool_tokens, 2097152);
    }

    #[test]
    fn native_flash_k4_min_merges_tower_and_experts_on_spark_zero() {
        use cuteafd_core::memory_layout::{Basis, Category, DeviceKind, DeviceLayout, Item, MemoryLayout};
        let layout = cuteafd_loader_plan::plan::layout::LayoutOptions::default();
        let encoder = cuteafd_loader_plan::plan::encoder::EncoderPlacement {
            kind: cuteafd_loader_plan::plan::encoder::EncoderKind::Spark { rank: 0 },
            weights: 1_128_026_176, scratch: 791_907_584, replicas: Vec::new(),
            reason: "bundled tower".into(), shortfall: 0,
        };
        // The Flash native adapter returns the admitted tower before EXLR8's
        // shared finalization adds exact routed-expert residency.
        let runtime = 512 << 20;
        let experts = 105_213_559_040;
        let mut memory = MemoryLayout { devices: vec![DeviceLayout {
            kind: DeviceKind::Spark, index: 0, capacity_bytes: layout.spark_capacity(0),
            worker_budget_bytes: layout.spark_capacity(0), kv_tokens: 0,
            items: vec![Item::new(Category::Runtime, "context+modules", "tower only", runtime, Basis::Calibrated),
                Item::new(Category::Weights, cuteafd_loader_placement::media::still_tower::vision_weight_arena_label(), "bundled encoder", encoder.weights, Basis::Exact),
                Item::new(Category::Workspace, "vision scratch", "bundled encoder", encoder.scratch, Basis::Formula)],
        }], pool_tokens: 2097152, waste: Vec::new(), notes: Vec::new() };
        append_spark_devices(&mut memory, &layout, &[experts]).unwrap();
        append_spark_encoder(&mut memory, Some(&encoder)).unwrap();
        assert_eq!(memory.devices.len(), 1);
        let device = &memory.devices[0];
        assert_eq!((device.kind, device.index), (DeviceKind::Spark, 0));
        assert_eq!(device.worker_budget_bytes, layout.spark_capacity(0));
        assert_eq!(device.items.len(), 6);
        assert_eq!(device.items.iter().filter(|item| item.category == Category::Experts)
            .map(|item| item.bytes).sum::<u64>(), experts);
        assert_eq!(device.items.iter().map(|item| item.bytes).sum::<u64>(),
            runtime + encoder.weights + encoder.scratch + experts
            + cuteafd_core::memory_layout::spark_runtime_reserve_bytes(experts).unwrap());
        assert_eq!(memory.pool_tokens, 2097152);
    }

    fn write(path: &Path, metadata: Value, tensors: Vec<(&str, &str, Vec<usize>, Vec<u8>)>) {
        let mut header = serde_json::Map::new();
        header.insert("__metadata__".into(), metadata);
        let mut offset = 0;
        for (name, dtype, shape, bytes) in &tensors {
            header.insert(
                (*name).into(),
                json!({"dtype":dtype,"shape":shape,"data_offsets":[offset,offset+bytes.len()]}),
            );
            offset += bytes.len();
        }
        let data = serde_json::to_vec(&header).unwrap();
        let mut file = File::create(path).unwrap();
        file.write_all(&(data.len() as u64).to_le_bytes()).unwrap();
        file.write_all(&data).unwrap();
        for (_, _, _, bytes) in tensors {
            file.write_all(&bytes).unwrap();
        }
    }
    fn metadata() -> Value {
        json!({"format":FORMAT,"scheme":SCHEME})
    }

    #[test]
    fn native_refuses_int8_prefill_by_model_name() {
        use cuteafd_loader_placement::plan::fitq_prefill::Request;
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("config.json"), crate::plan::testing::glm5_flash_config(4).to_string()).unwrap();
        for file in ["dense/exlr8-dense-000.safetensors", "experts/exlr8-layer-003.index.safetensors"] {
            std::fs::create_dir(dir.path().join(file).parent().unwrap()).unwrap();
            write(&dir.path().join(file), metadata(), vec![]);
        }
        for request in [Request::Auto, Request::Exact, Request::Int8] {
            let options = super::super::PlanOptions { placement: cuteafd_loader_plan::plan::ExpertPlacement::Sparks { ranks: 4 },
                layout: Some(cuteafd_loader_plan::plan::layout::LayoutOptions { fitq_prefill: request,
                    rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES], ..Default::default() }),
                ..Default::default() };
            // The checkpoint has no tensors, so the others fail later.
            let error = super::super::exlr8_dispatch::native_plan(dir.path(), "k4", &options, "off").err().unwrap().to_string();
            assert_eq!(error.contains(": EXL3_PREFILL=int8 needs int8 prefill programs"), request == Request::Int8, "{request}: {error}");
        }
    }

    #[test]
    fn native_refuses_unqualified_combinations_before_checkpoint_reads() {
        let mut options = super::super::PlanOptions { placement: cuteafd_loader_plan::plan::ExpertPlacement::Sparks { ranks: 4 },
            layout: Some(cuteafd_loader_plan::plan::layout::LayoutOptions { host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
                rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; 2], ..Default::default() }), ..Default::default() };
        let missing = Path::new("/no-native-checkpoint");
        let error = |o: &super::super::PlanOptions, manifest, draft| super::super::exlr8_dispatch::native_plan(missing, manifest, o, draft)
            .err().unwrap().to_string();
        for concurrency in [1, 4, 16, 17, 32, 64, 65, 128] {
            options.layout.as_mut().unwrap().concurrency = concurrency;
            if concurrency <= 64 {
                for family in ["glm5", "glm5_flash"] {
                    let (_, _, _, layout) = native_options("up1", &options, "off", family).unwrap();
                    assert_eq!(layout.mimo_prefix_entries, cuteafd_core::concurrency::prefix_entries(concurrency));
                }
            } else {
                assert!(error(&options, "up1", "off").contains("capacity 64"));
            }
        }
        options.layout.as_mut().unwrap().concurrency = 0;
        assert!(!error(&options, "k4", "off").contains("published name"));
        assert!(error(&options, "../bad", "off").contains("manifest"));
        assert!(error(&options, "up1", "mtp").contains("off or dflash2"));
        for gpus in 0..=3 {
            options.layout.as_mut().unwrap().rtx_bytes = vec![96 << 30; gpus];
            assert_eq!(error(&options, "up1", "off").contains("1..=2 RTX"), !(1..=2).contains(&gpus));
            if !(1..=2).contains(&gpus) { continue; }
            for attention in [None, Some(cuteafd_loader_placement::placement::AttentionPlacement::Heads),
                Some(cuteafd_loader_placement::placement::AttentionPlacement::Context), Some(cuteafd_loader_placement::placement::AttentionPlacement::Layers)] {
                options.attention_placement = attention;
                // Explicit Heads and Layers leave the two-GPU Context default unchanged.
                assert_eq!(native_options("up1", &options, "off", "glm5").is_ok(),
                    attention.is_none_or(|a| a == cuteafd_loader_placement::placement::AttentionPlacement::Heads
                        || (gpus == 2 && matches!(a, cuteafd_loader_placement::placement::AttentionPlacement::Context | cuteafd_loader_placement::placement::AttentionPlacement::Layers))));
                assert_eq!(native_options("k4", &options, "off", "glm5_flash").is_ok(),
                    gpus == 2 || attention.is_none_or(|a| a == cuteafd_loader_placement::placement::AttentionPlacement::Heads));
            }
            options.attention_placement = None;
        }
        options.layout.as_mut().unwrap().rtx_bytes = vec![32 << 30; 2];
        options.placement = cuteafd_loader_plan::plan::ExpertPlacement::Local;
        assert!(native_options("up1", &options, "off", "glm5").is_err());
        let (world, _, _, flash) = native_options("k4", &options, "dflash2", "glm5_flash").unwrap();
        assert_eq!(world, 0);
        assert!(flash.force_gpu_embedding && !flash.glmf_drafter_disabled);
    }

    #[test]
    fn dense_record_encodings_and_rotations_are_native() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        std::fs::create_dir(root.join("dense")).unwrap();
        let mut metadata = metadata();
        metadata["layer"] = json!("0");
        let record = [1i64, 128, 128, 4, 1, 128, 2, 1]
            .into_iter()
            .flat_map(i64::to_le_bytes)
            .collect();
        write(
            &root.join("dense/exlr8-dense-000.safetensors"),
            metadata,
            vec![
                ("self_attn.q_b_proj.record", "I64", vec![8], record),
                (
                    "self_attn.q_b_proj.trellis",
                    "U8",
                    vec![1, 8192],
                    vec![0; 8192],
                ),
                ("self_attn.q_b_proj.suh", "F16", vec![128], vec![0; 256]),
                ("self_attn.q_b_proj.svh", "F16", vec![128], vec![0; 256]),
            ],
        );
        let operands = dense_operands(root, 1).unwrap();
        assert_eq!(operands.len(), 1);
        let operand = &operands[0];
        assert_eq!(operand.tensor, "model.layers.0.self_attn.q_b_proj.weight");
        assert_eq!(
            operand.encoding,
            Encoding::Trellis {
                k: 4,
                codebook: TrellisCodebook::E4M3,
                rotation: 2
            }
        );
        assert_eq!(operand.rotation.as_deref(), Some("q_resid"));
        assert_eq!(operand.bytes, 8192 + 512);
        assert!(operand
            .kernel
            .as_deref()
            .unwrap()
            .contains("trellis_linear"));
    }

    fn fixture_manifest(root: &Path, name: &str, gate: Value) {
        std::fs::create_dir_all(root.join("manifests")).unwrap();
        std::fs::write(
            root.join(format!("manifests/exlr8-manifest-{name}.json")),
            json!({
                "format":"exlr8-v2-manifest","name":name,"version":"test","set_id":"a".repeat(64),
                "layers":{"3":{"gate":gate,"up":[[3,3,3,3]],"down":[4],
                    "shared":{"gate":[3,3,3,3],"up":[3,3,3,3],"down":4}}}
            })
            .to_string(),
        )
        .unwrap();
    }
    fn layer() -> Layer {
        Layer {
            id: 3,
            widths: BTreeSet::from([2, 3, 4]),
            shared_widths: BTreeSet::from([3, 4]),
        }
    }

    #[test]
    fn manifest_mixed_units_count_bytes_and_deduplicate_blocks() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        fixture_manifest(root, "mixed", json!([[2, 3, 4, 2]]));
        let plan = manifest(root, "mixed", 128, 4, 1, &[layer()]).unwrap();
        assert_eq!(plan.routed_bpw, 39.0 / 12.0);
        for n in 1..=7 {
            assert_eq!(
                plan.ranks[&n].iter().map(|r| r.trellis).sum::<u64>(),
                128 * 16 * 39
            );
            assert_eq!(
                plan.ranks[&n].iter().map(|r| r.channels).sum::<u64>(),
                12 * 128 * 2
            );
            assert_eq!(
                plan.ranks[&n].iter().map(|r| r.signs).sum::<u64>(),
                n as u64 * 128 * 2
            );
        }
        // One rank: gate's three tiers + up's K3 + down's K4, each one block scale.
        assert_eq!(plan.ranks[&1][0].blocks, 5 * 2);
        assert_eq!(plan.ranks[&1][0].total, 128 * 16 * 39 + 12 * 256 + 10 + 256);
    }

    #[test]
    fn manifest_rejects_wrong_shapes_absent_widths_and_path_traversal() {
        let tmp = tempfile::tempdir().unwrap();
        fixture_manifest(tmp.path(), "bad", json!([[2, 3, 4]]));
        assert!(manifest(tmp.path(), "bad", 128, 4, 1, &[layer()])
            .unwrap_err()
            .to_string()
            .contains("unit count"));
        fixture_manifest(tmp.path(), "bad", json!([[2, 3, 4, 5]]));
        assert!(manifest(tmp.path(), "bad", 128, 4, 1, &[layer()])
            .unwrap_err()
            .to_string()
            .contains("absent K5"));
        assert!(manifest(tmp.path(), "../bad", 128, 4, 1, &[layer()])
            .unwrap_err()
            .to_string()
            .contains("published name"));
    }

    #[test]
    fn unknown_scheme_has_precise_refusal() {
        let temp = tempfile::tempdir().unwrap();
        std::fs::create_dir(temp.path().join("experts")).unwrap();
        let path = temp
            .path()
            .join("experts/exlr8-layer-003.index.safetensors");
        let mut meta = metadata();
        meta["scheme"] = json!("future-scheme");
        write(&path, meta, vec![]);
        assert!(recognizes(temp.path()).unwrap());
        let error = Header::open(&path)
            .unwrap()
            .validate()
            .unwrap_err()
            .to_string();
        assert!(error.contains("future-scheme") && error.contains("decoder"));
    }

    #[test]
    fn family_geometry_uses_nested_flash_reader_and_mtp_extent() {
        let mut config = crate::plan::testing::glm5_flash_config(4);
        config["text_config"]["num_nextn_predict_layers"] = json!(1);
        let cfg = ExpertGeometry::from_hf(&config).unwrap();
        assert_eq!((cfg.hidden, cfg.intermediate, cfg.experts, cfg.layers, cfg.first, cfg.mtp_layers),
            (4096, 2048, 288, 4, 1, 1));
        config["text_config"]["layer_types"] = json!([]);
        assert!(ExpertGeometry::from_hf(&config).is_err());
        let glm = crate::plan::testing::glm5_config();
        let cfg = ExpertGeometry::from_hf(&glm).unwrap();
        assert_eq!(cfg.hidden, 6144);
    }

    #[test]
    fn manifest_discovery_uses_published_names_without_aliases() {
        let root = tempfile::tempdir().unwrap();
        for name in ["k2", "k4", "future-profile"] {
            fixture_manifest(root.path(), name, json!([[3,3,3,3]]));
        }
        assert_eq!(manifest_names(root.path()).unwrap(), ["future-profile", "k2", "k4"]);
        let path = root.path().join("manifests/exlr8-manifest-k4.json");
        let mut value: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        value["name"] = json!("up1");
        std::fs::write(path, value.to_string()).unwrap();
        assert!(manifest_names(root.path()).is_err());
    }

    #[test]
    fn dense_source_names_preserve_flash_vocab_and_qualified_vision_names() {
        let metadata = json!({"source_names": json!({
            "embed_tokens": "model.language_model.embed_tokens.weight",
            "norm.weight": "model.language_model.norm.weight"
        }).to_string()});
        let sources = source_names(&metadata).unwrap().unwrap();
        assert_eq!(logical_name(&metadata, Some(&sources), None, "embed_tokens", true).unwrap(),
            "model.language_model.embed_tokens.weight");
        assert_eq!(logical_name(&metadata, Some(&sources), None, "norm.weight", false).unwrap(),
            "model.language_model.norm.weight");
        assert!(logical_name(&metadata, Some(&sources), None, "missing", true).is_err());
        assert_eq!(logical_name(&json!({}), None, None, "model.visual.blocks.0.norm.weight", false).unwrap(),
            "model.visual.blocks.0.norm.weight");
    }

    #[test]
    fn ownership_rotates_every_layer_and_balances_all_units() {
        for n in 3..=7 {
            for layer in [3, 40, 77] {
                let mut counts = vec![0usize; n];
                for e in 0..257 {
                    for u in 0..16 {
                        counts[owner(16, e, u, layer, n)] += 1;
                    }
                }
                assert_eq!(counts.iter().sum::<usize>(), 257 * 16);
                assert!(counts.iter().max().unwrap() - counts.iter().min().unwrap() <= 1);
            }
        }
        assert_eq!(
            (0..16)
                .filter(|u| owner(16, 256, *u, 40, 6) == 1)
                .collect::<Vec<_>>(),
            vec![5, 11]
        );
    }
}

#[cfg(test)]
std::thread_local! { static UNCACHED_CENSUS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }

#[cfg(test)]
pub fn uncached_census_enabled() -> bool { UNCACHED_CENSUS.with(|enabled| enabled.get()) }

#[cfg(test)]
mod mounted_tests {
    #[test]
    #[ignore = "requires installed GLM EXLR8 snapshot, published PROGRAMS and parity output directory"]
    fn memoized_census_preserves_current_min_max_plan_json_bytes() {
        use cuteafd_loader_plan::{plan::ExpertPlacement, plan::PlanInput, plan::PlanOptions, plan::layout::LayoutOptions};
        let snapshot = std::path::PathBuf::from(std::env::var_os("CUTEAFD_EXLR8_TEST_SNAPSHOT").expect("CUTEAFD_EXLR8_TEST_SNAPSHOT"));
        let programs = std::path::PathBuf::from(std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS").expect("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS"));
        cuteafd_loader_placement::plan::inputs::validate_placement_inputs(&programs).unwrap();
        let output = std::path::PathBuf::from(std::env::var_os("CUTEAFD_EXLR8_PARITY_OUTPUT").expect("CUTEAFD_EXLR8_PARITY_OUTPUT"));
        std::fs::create_dir_all(&output).unwrap();
        struct Reset;
        impl Drop for Reset { fn drop(&mut self) { super::UNCACHED_CENSUS.with(|flag| flag.set(false)); } }
        let _reset = Reset;
        for name in ["exlr8-min", "exlr8-max"] {
            let gpus = if name.ends_with("max") { 2 } else { 1 };
            let options = PlanOptions {
                placement: ExpertPlacement::Sparks { ranks: if gpus == 2 { 6 } else { 4 } },
                attention_placement: Some(if gpus == 2 { cuteafd_loader_placement::placement::AttentionPlacement::Context }
                    else { cuteafd_loader_placement::placement::AttentionPlacement::Heads }),
                layout: Some(LayoutOptions { rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES; gpus],
                    host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost { host_ram: (256 << 30, 256 << 30), ..cuteafd_loader_plan::plan::testing::SimulatedHost::raptor() }.host_ram), host_cache_bytes: Some(32 << 30),
                    workspace_manifest: Some(programs.clone()), glm5_drafter_disabled: true, ..Default::default() }),
                ..Default::default()
            };
            let plan = |uncached| {
                super::UNCACHED_CENSUS.with(|flag| flag.set(uncached));
                let start = std::time::Instant::now();
                let input = crate::plan::open(&snapshot).unwrap();
                let native = crate::plan::exlr8_native_plan(&input, "up1", &options, "off").unwrap();
                let elapsed = start.elapsed();
                assert!(elapsed < std::time::Duration::from_secs(30), "{name}: {elapsed:?}");
                println!("{name} uncached={uncached} wall_seconds={:.6}", elapsed.as_secs_f64());
                // Match the complete `cuteafd plan --json` payload, not a layout projection.
                let bytes = serde_json::to_vec_pretty(&native.report).unwrap();
                let deployment_options = cuteafd_loader_plan::plan::deployment::DeploymentOptions {
                    rtx_gpus: gpus, speculator: "off".into(), ..Default::default()
                };
                let deployment = cuteafd_loader_plan::plan::deployment::DeploymentSpec::from_exlr8(&native, &deployment_options).unwrap();
                let deployment_bytes = serde_json::to_vec_pretty(&deployment).unwrap();
                let arm = if uncached { "uncached" } else { "memoized" };
                std::fs::write(output.join(format!("{name}-{arm}.json")), &bytes).unwrap();
                std::fs::write(output.join(format!("{name}-{arm}-deployment.json")), &deployment_bytes).unwrap();
                (bytes, deployment_bytes)
            };
            let cached = plan(false);
            let uncached = plan(true);
            assert!(cached.0 == uncached.0, "{name}: complete native plan JSON bytes differ");
            assert!(cached.1 == uncached.1, "{name}: complete launcher deployment JSON bytes differ");
        }
    }

    #[test]
    #[ignore = "requires explicit installed-checkpoint input"]
    fn inspect_checkpoint_when_explicitly_supplied() {
        let snapshot = std::env::var_os("CUTEAFD_EXLR8_TEST_SNAPSHOT").expect("set CUTEAFD_EXLR8_TEST_SNAPSHOT for this installed test");
        let root = std::path::Path::new(&snapshot);
        assert!(super::recognizes(root).unwrap());
        let report = super::inspect(root, "bit325", 6, 2, &[100 << 30; 6], 80 << 30).unwrap();
        assert!(!report.supported);
        assert!(report.selected_weights_fit);
        assert_eq!(report.fit.len(), report.manifests.len() * 18);
        assert!(report.dense.iter().any(|d| d.tensor == "lm_head.weight"));
        assert!(report
            .dense
            .iter()
            .any(|d| matches!(d.encoding, cuteafd_loader_placement::plan::format::Encoding::Int4 { group: 32 })));
        for manifest in &report.manifests {
            let total = manifest.ranks[&1][0].trellis;
            for n in 3..=7 {
                assert_eq!(
                    manifest.ranks[&n].iter().map(|r| r.trellis).sum::<u64>(),
                    total
                );
            }
        }
        if let Some(out) = std::env::var_os("CUTEAFD_EXLR8_TEST_REPORT") {
            std::fs::write(&out, serde_json::to_vec_pretty(&report).unwrap()).unwrap();
            std::fs::write(
                std::path::Path::new(&out).with_extension("txt"),
                report.render(),
            )
            .unwrap();
        }
    }
}
