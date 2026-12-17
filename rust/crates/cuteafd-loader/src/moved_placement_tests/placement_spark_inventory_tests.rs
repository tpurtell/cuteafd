use serde_json::Value;
    fn load() -> SparkLoadInventory { SparkLoadInventory { device_staging_bytes: 100, pinned_staging_bytes: 200, host_read_scratch_bytes: 300, source: "test checkpoint staging plans".into() } }


    #[test]
    fn ernie55_flash_inventory_requires_native_decoder_contract() -> anyhow::Result<()> {
        let geometry = cuteafd_core::ExpertGeometry::ERNIE55_FLASH;
        let census = cuteafd_loader_plan::plan::layout::spark_slots::exl3_census();
        for row in census.iter().filter(|r| r["family"] == "ernie55_flash") {
            let manifests = row["manifests"].as_array().unwrap();
            let retained = cuteafd_core::Exl3RowPolicy::for_geometry(geometry).capacities(4096)?;
            let make = |m: &[Value]| SparkExecutionInventory::exl3(m, geometry, 48, 4096, 4096, &retained, load());
            let inventory = make(manifests)?;
            let owners = inventory.retained().device();
            assert_eq!(owners.iter().find(|i| i.group == "expert_hidden").unwrap().bytes, 4096 * 2048 * 2);
            let mut explicit = manifests.clone();
            explicit[0]["input_format"] = "bf16".into();
            assert_eq!(make(&explicit)?.retained().device(), owners);
            for (key, value) in [
                ("output_dtype", json!("bf16")), ("activation", json!("silu")),
                ("bits", json!([4])), ("codebook", json!("mcg")),
                ("input_format", json!("e4m3_k32")), ("input_format", json!(null)),
            ] {
                let mut wrong = manifests.clone();
                wrong[0][key] = value;
                assert!(make(&wrong).is_err(), "{key}");
            }
        }
        Ok(())
    }

    #[test]
    fn ergo_spark_grouped_load_and_execution_inventory_match_partial_contract() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        cuteafd_loader_ergo::plan::testing::write_ergo_mc_snapshot(dir.path());
        let catalog = crate::read_expert_catalog(dir.path())?;
        let exl3 = catalog.exl3().expect("Ergo EXL3 catalog");
        let plan = exl3.balanced_residency_with_mode(
            cuteafd_loader_placement::V41Exl3Layer::Backbone(1), 6, 0, cuteafd_core::ErgoSparkExl3Mode::Grouped,
        )?;
        let load_inv = SparkLoadInventory::exl3(&catalog, std::slice::from_ref(&plan))?;
        assert!(load_inv.source.contains("6 jobs per expert"), "{}", load_inv.source);
        assert_eq!(load_inv.device_staging_bytes, 0);

        let geometry = cuteafd_core::ExpertGeometry::ERGO;
        let retained = cuteafd_core::Exl3RowPolicy::for_geometry(geometry).capacities(64)?;
        assert_eq!(retained, vec![1, 16, 80]);
        let make_manifest = |cap: u32| {
            let rot = u64::from(cap) * 8 * 8192 * 2;
            json!({
                "schema": "cuteafd.v41-exl3-aot.v1",
                "output_dtype": "bf16",
                "sparkinfer_revision": "test",
                "hidden": 8192,
                "intermediate": 768,
                "experts": 256,
                "capacity": cap,
                "top_k": 8,
                "bits": [4, 5],
                "codebook": "mul1",
                "activation": "relu2",
                "fc2_dtype": "bf16",
                "direct": false,
                "sms": 48,
                "blocks_per_sm": 2,
                "descriptor_rows": 7,
                "native_info_version": 3,
                "trellis_lut": {"bytes": 16},
                "buffers": {
                    "rotation_gate": {"bytes": rot, "allocation": "rotation_gate", "dtype": "torch.float16", "zero_on_create": false},
                    "fc2": {"bytes": rot, "allocation": "rotation_gate", "dtype": "torch.bfloat16", "zero_on_create": false},
                    "output": {"bytes": u64::from(cap) * 8192 * 2, "allocation": "output", "dtype": "torch.bfloat16", "zero_on_create": false}
                }
            })
        };
        let manifests: Vec<_> = retained.iter().map(|&c| make_manifest(c)).collect();
        let inv = SparkExecutionInventory::exl3_with_units(&manifests, geometry, 48, 80, 64, &retained, 2, load_inv.clone())?;
        let partial = cuteafd_loader_placement::serving_capacity::ErgoPartialOwners::new(64, 2)?;
        // Named partial owners present, output omitted, fc2 not double-charged.
        let dev = inv.retained().device();
        let pin = inv.retained().pinned();
        assert_eq!(dev.iter().find(|i| i.group == "partial_row_maps").unwrap().bytes, partial.row_maps_bytes);
        assert_eq!(dev.iter().find(|i| i.group == "partial_nonfinite_flags").unwrap().bytes, partial.nonfinite_flags_bytes);
        assert_eq!(dev.iter().find(|i| i.group == "partial_nonfinite_zero").unwrap().bytes, partial.nonfinite_zero_bytes);
        assert_eq!(pin.iter().find(|i| i.group == "partial_row_map_staging").unwrap().bytes, partial.row_map_staging_total_bytes()?);
        assert_eq!(pin.iter().find(|i| i.group == "partial_nonfinite_status").unwrap().bytes, partial.nonfinite_status_total_bytes()?);
        let expected_arena = 80 * 8 * 8192 * 2 + 3 * 16 + 80 * 8192 * 2;
        assert_eq!(dev.iter().find(|i| i.group == "exl3_retained_capacity_arenas").unwrap().bytes, expected_arena);

        // Reject malformed Ergo manifests.
        for (key, value) in [
            ("fc2_dtype", json!("fp16")),
            ("activation", json!("silu")),
            ("codebook", json!("mcg")),
            ("bits", json!([4])),
            ("direct", json!(true)),
            ("descriptor_rows", json!(3)),
        ] {
            let mut wrong = manifests.clone();
            wrong[0][key] = value;
            assert!(SparkExecutionInventory::exl3_with_units(&wrong, geometry, 48, 80, 64, &retained, 2, load_inv.clone()).is_err(), "{key}");
        }
        Ok(())
    }

    #[test]
    fn native_load_inventory_matches_checkpoint_staging_not_resident_size() {
        for nvfp4 in [false,true] {
            let dir=tempfile::tempdir().unwrap();
            if nvfp4 { cuteafd_loader_placement::plan::testing::write_v41_nvfp4_snapshot(dir.path()); }
            else { cuteafd_loader_placement::plan::testing::write_v41_snapshot(dir.path()); }
            let catalog=crate::read_expert_catalog(dir.path()).unwrap();
            let selection=cuteafd_loader_placement::V41ExpertSelection::BackboneTp { layer:3,expert:0,rank:1,world:3 };
            let inventory=SparkLoadInventory::native(&catalog,&[selection]).unwrap();
            let (staging,scratch)=if nvfp4 {
                let plan=catalog.nvfp4_expert_staging(selection).unwrap();
                (plan.staging_bytes() as u64,plan.minimum_read_scratch_bytes() as u64)
            } else {
                let plan=catalog.expert_staging(selection).unwrap();
                (plan.staging_bytes() as u64,plan.minimum_read_scratch_bytes() as u64)
            };
            assert_eq!(inventory.device_staging_bytes,staging);
            assert_eq!(inventory.pinned_staging_bytes,staging*16);
            assert_eq!(inventory.host_read_scratch_bytes,scratch*64*16);
            assert!(SparkLoadInventory::native(&catalog,&[]).is_err());
        }
    }

    #[test]
    fn exl3_load_inventory_matches_simultaneous_banks_not_all_layers() {
        let dir=tempfile::tempdir().unwrap();
        cuteafd_loader_deepseek::plan::testing::write_v4_pro_exl3_snapshot(dir.path());
        let catalog=crate::read_expert_catalog(dir.path()).unwrap();
        let manifest=catalog.exl3().unwrap();
        let plans=[1,3].into_iter().map(|layer|manifest.residency(cuteafd_loader_placement::V41Exl3Layer::Backbone(layer),3,1).unwrap()).collect::<Vec<_>>();
        let result=SparkLoadInventory::exl3(&catalog,&plans).unwrap();
        let staging=plans.iter().map(|p|p.loads.chunks(9).map(|jobs|jobs.iter().map(|j|j.bytes as u64).sum::<u64>()).max().unwrap()).max().unwrap();
        let init=plans.iter().flat_map(|p|&p.buffers).map(|b|b.initial_words.len() as u64*4).max().unwrap();
        let scratch=plans.iter().map(|p|p.scratch_bytes(&catalog).unwrap() as u64).max().unwrap();
        assert_eq!(result.device_staging_bytes,0);
        assert_eq!(result.pinned_staging_bytes,staging.max(init)*16*2);
        assert_eq!(result.host_read_scratch_bytes,scratch*64*16*2);
    }

