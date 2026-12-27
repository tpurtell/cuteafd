
    #[test]
    fn header_assignment_uses_installed_native_width_and_rejects_missing_headers() {
        use cuteafd_loader_placement::{plan::testing::write_v41_snapshot, plan::testing::write_v41_nvfp4_snapshot};
        use cuteafd_core::{SparkEndpoint, SparkIngress, SparkRings};
        for nvfp4 in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            if nvfp4 { write_v41_nvfp4_snapshot(dir.path()); } else { write_v41_snapshot(dir.path()); }
            let catalog = crate::read_expert_catalog(dir.path()).unwrap();
            let working = SparkWorkingSet { spark_layers: vec![0], spark_ranks: 4,
                prefill_lanes: 1, ..Default::default() };
            let endpoints = [SparkEndpoint { ring_depth: None, capacity: 80, ingress: SparkIngress::Fp8K32, partial_reply_bytes: None }];
            let rings = SparkRings { max_frame_bytes: 64 << 20, depth: 8, slot_bytes: 8 << 20, alignment: 4096 };
            let native_stored = cuteafd_core::mxfp4_layouts::stored_width(5120, 576).unwrap();
            for stored_width in if nvfp4 { vec![576, 640] } else { vec![native_stored] } {
                let layout = if nvfp4 { SparkResidentLayout::Nvfp4 { world: 4, rank: 3, stored_width } }
                    else { SparkResidentLayout::Native { world: 4, rank: 3 } };
                let assignment = SparkAssignment::from_catalog(&catalog, &working, 3,
                    layout, &endpoints, rings).unwrap();
                assert_eq!((assignment.slices[0].first, assignment.slices[0].width, assignment.slices[0].stored_width),
                    (1728, 576, stored_width as u32));
                let expected = if nvfp4 {
                    cuteafd_loader_deepseek::placement::families::deepseek_v41::resident_bytes(
                        5120, stored_width as u64, 384, true).unwrap()
                } else {
                    // Independent coded-plane arithmetic; only storage comes from policy.
                    let (hidden, logical, stored, experts) = (5120u64, 576u64, native_stored as u64, 384u64);
                    let payloads = hidden * stored + hidden * stored / 2;
                    let gate_up = 2 * stored * (1 + 2 * (hidden / 128));
                    let down = hidden * (1 + 2 * logical.div_ceil(128));
                    experts * (payloads + gate_up + down)
                };
                assert_eq!(assignment.resident_bytes, expected);
                let resident = SparkAssignment::resident_from_catalog(&catalog, &working, 3, layout).unwrap();
                assert_eq!(resident.resident_bytes, assignment.resident_bytes);
                assert_eq!(resident.slices, assignment.slices);
                assert_eq!(resident.io, SparkIoBytes::default());
                assert!(SparkAssignment::from_catalog(&catalog, &working, 3, layout, &[], rings).is_err(),
                    "residency-only planning must not bypass runtime endpoint admission");
            }
            for stored_width in [544, 577] {
                assert!(SparkAssignment::from_catalog(&catalog, &working, 3,
                    SparkResidentLayout::Nvfp4 { world: 4, rank: 3, stored_width }, &endpoints, rings).is_err());
            }
            // Config geometry alone must not admit an expert with a missing projection.
            let index_path = dir.path().join("model.safetensors.index.json");
            let mut index: serde_json::Value = serde_json::from_slice(&std::fs::read(&index_path).unwrap()).unwrap();
            let weights = index["weight_map"].as_object_mut().unwrap();
            let name = weights.keys().find(|key| key.starts_with("layers.0.ffn.experts.383.w2.")).unwrap().clone();
            weights.remove(&name);
            std::fs::write(&index_path, serde_json::to_vec(&index).unwrap()).unwrap();
            let result = crate::read_expert_catalog(dir.path()).and_then(|catalog| SparkAssignment::from_catalog(
                &catalog, &working, 3, if nvfp4 { SparkResidentLayout::Nvfp4 { world: 4, rank: 3, stored_width: 640 } }
                    else { SparkResidentLayout::Native { world: 4, rank: 3 } }, &endpoints, rings));
            assert!(result.is_err());
        }
    }

    #[test]
    fn header_assignment_uses_exl3_projection_counts_and_padded_arena() {
        use cuteafd_loader_placement::{plan::testing::qwen4_config, plan::testing::qwen4_exl3, plan::testing::write_snapshot};
        use cuteafd_core::{SparkEndpoint, SparkIngress, SparkRings};
        let dir = tempfile::tempdir().unwrap();
        let (tensors, _) = qwen4_exl3(1, 4);
        write_snapshot(dir.path(), &qwen4_config(1), &tensors, None);
        let catalog = crate::read_expert_catalog(dir.path()).unwrap();
        let working = SparkWorkingSet { spark_layers: vec![0], spark_ranks: 4,
            prefill_lanes: 1, ..Default::default() };
        let endpoints = [SparkEndpoint { ring_depth: None, capacity: 80, ingress: SparkIngress::Fp8K32, partial_reply_bytes: None }];
        let rings = SparkRings { max_frame_bytes: 64 << 20, depth: 8, slot_bytes: 8 << 20, alignment: 4096 };
        let assignment = SparkAssignment::from_catalog(&catalog, &working, 3,
            SparkResidentLayout::Exl3 { world: 4, rank: 3 },
            &endpoints, rings).unwrap();
        let plan = catalog.exl3().unwrap().balanced_residency(cuteafd_loader_placement::V41Exl3Layer::Backbone(0), 4, 3).unwrap();
        assert_eq!(assignment.resident_bytes, plan.device_arena_layout().unwrap().1 as u64);
        assert!(assignment.resident_bytes > plan.bytes() as u64);
        assert_eq!(assignment.slices[0].unit_map, plan.unit_map.as_ref().map(|map| map.fingerprint()));
        assert_eq!(assignment.slices[0].width, plan.intermediate as u32);
        assert_eq!(assignment.slices[0].tiers, plan.tiers.iter().map(|&tier| tier as u32).collect::<Vec<_>>());
        assert_eq!(assignment.slices[0].projection_counts,
            plan.projection_counts.iter().map(|row| row.map(|count| count as u32)).collect::<Vec<_>>());
    }

    #[test]
    fn header_assignment_preserves_exact_and_padded_fp8_family_slices() {
        use cuteafd_loader_placement::formats::fp8_experts::Slicing;
        use cuteafd_loader_placement::{plan::testing::fp8, plan::testing::mxfp4, plan::testing::mimo_flash_config, plan::testing::write_snapshot};
        use cuteafd_core::{SparkEndpoint, SparkIngress, SparkRings};
        for packed in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let mut config = mimo_flash_config();
            config["n_routed_experts"] = 2.into();
            config["num_experts_per_tok"] = 1.into();
            let mut tensors = Vec::new();
            for expert in 0..2 {
                for (name, rows, cols) in [("gate", 2048, 4096), ("up", 2048, 4096), ("down", 4096, 2048)] {
                    let prefix = format!("model.layers.1.mlp.experts.{expert}.{name}_proj");
                    tensors.extend(if packed { mxfp4(&prefix, rows, cols) } else { fp8(&prefix, rows, cols, None) });
                }
            }
            write_snapshot(dir.path(), &config, &tensors, None);
            let catalog = crate::read_expert_catalog(dir.path()).unwrap();
            let working = SparkWorkingSet { spark_layers: vec![1], spark_ranks: 6,
                prefill_lanes: 1, ..Default::default() };
            let endpoints = [SparkEndpoint { ring_depth: None, capacity: 4096, ingress: SparkIngress::Fp8K32, partial_reply_bytes: None }];
            let rings = SparkRings { max_frame_bytes: 64 << 20, depth: 8, slot_bytes: 8 << 20, alignment: 4096 };
            let exact = SparkAssignment::from_catalog(&catalog, &working, 5,
                SparkResidentLayout::Fp8 { world: 6, rank: 5, slicing: Slicing::Blocks(128) }, &endpoints, rings).unwrap();
            let padded = SparkAssignment::from_catalog(&catalog, &working, 5,
                SparkResidentLayout::Fp8 { world: 6, rank: 5, slicing: Slicing::Padded }, &endpoints, rings).unwrap();
            assert_eq!((exact.slices[0].first, exact.slices[0].width, exact.slices[0].stored_width), (1536, 256, 256));
            assert_eq!(padded.slices[0].stored_width, 384);
            assert!(exact.resident_bytes < padded.resident_bytes);
            assert_eq!(exact.io, padded.io);
            let empty = SparkAssignment::from_catalog(&catalog, &working, 6,
                SparkResidentLayout::Fp8 { world: 6, rank: 6, slicing: Slicing::Padded }, &[], rings).unwrap();
            assert_eq!(empty.resident_bytes, 0);
            assert!(empty.slices.is_empty());
            assert_eq!(empty.io, SparkIoBytes::default());
        }
    }

    #[test]
    fn header_assignment_uses_each_layers_native_storage_format() {
        use cuteafd_loader_placement::formats::fp8_experts::Slicing;
        use cuteafd_loader_placement::{plan::testing::fp8, plan::testing::t, plan::testing::mimo_flash_config, plan::testing::write_snapshot};
        use cuteafd_core::{SparkEndpoint, SparkIngress, SparkRings};
        let dir = tempfile::tempdir().unwrap();
        let mut config = mimo_flash_config();
        config["num_hidden_layers"] = 3.into();
        config["hybrid_layer_pattern"] = serde_json::json!([0, 1, 1]);
        config["moe_layer_freq"] = serde_json::json!([0, 1, 1]);
        config["n_routed_experts"] = 2.into();
        config["num_experts_per_tok"] = 1.into();
        let mut tensors = Vec::new();
        for layer in [1, 2] {
            for expert in 0..2 {
                for (name, rows, cols) in [("gate", 2048, 4096), ("up", 2048, 4096), ("down", 4096, 2048)] {
                    let prefix = format!("model.layers.{layer}.mlp.experts.{expert}.{name}_proj");
                    if layer == 1 { tensors.extend(fp8(&prefix, rows, cols, None)); }
                    else { tensors.push(t(format!("{prefix}.weight"), "BF16", &[rows, cols])); }
                }
            }
        }
        write_snapshot(dir.path(), &config, &tensors, None);
        let catalog = crate::read_expert_catalog(dir.path()).unwrap();
        let endpoints = [SparkEndpoint { ring_depth: None, capacity: 64, ingress: SparkIngress::Bf16, partial_reply_bytes: None }];
        let rings = SparkRings { max_frame_bytes: 64 << 20, depth: 8, slot_bytes: 8 << 20, alignment: 4096 };
        for world in [4, 6] {
            for rank in 0..world {
                let layout = SparkResidentLayout::Fp8 { world, rank, slicing: Slicing::Blocks(128) };
                let assign = |layers| SparkAssignment::from_catalog(&catalog,
                    &SparkWorkingSet { spark_layers: layers, spark_ranks: world,
                        prefill_lanes: 1, ..Default::default() }, rank, layout, &endpoints, rings).unwrap();
                let fp8 = assign(vec![1]);
                let original = catalog.fp8().unwrap();
                original.validate_layer(1).unwrap();
                assert_eq!(fp8.resident_bytes,
                    (original.weight_read_bytes_with(world, rank, Slicing::Blocks(128)).unwrap()
                        * original.shape().experts) as u64);
                let bf16 = assign(vec![2]);
                let mixed = assign(vec![1, 2]);
                let slice = &bf16.slices[0];
                assert_eq!(bf16.resident_bytes, 3 * 4096 * u64::from(slice.stored_width) * 2 * 2);
                assert_eq!(mixed.resident_bytes, fp8.resident_bytes + bf16.resident_bytes);
                assert_eq!(mixed.slices, [fp8.slices[0].clone(), bf16.slices[0].clone()]);
                let view = original.for_layer(2).unwrap();
                let (first, width) = view.rank_range_with(world, rank, Slicing::Blocks(128)).unwrap();
                assert_eq!((slice.first, slice.width, slice.stored_width),
                    (first as u32, width as u32, width as u32));
                assert_eq!(mixed.io, bf16.io);
            }
        }
    }

