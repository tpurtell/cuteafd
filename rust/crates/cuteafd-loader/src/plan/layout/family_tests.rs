use cuteafd_core::memory_layout::{DeviceKind, DeviceLayout};
use cuteafd_loader_plan::plan::layout::*;
use crate::plan::testing;
use cuteafd_loader_placement::serving_capacity::Exl3Epilogue;
use cuteafd_loader_plan::plan::layout::spark_slots::charge_owners;
use cuteafd_core::ExpertGeometry;
use cuteafd_loader_placement::placement::SparkWorkingSet;

    #[test]
    fn kimi_slot_and_admission_reserve_cover_retained_manifest_owners() {
        use serde_json::json;
        let arenas = [("rotation_gate", 469_762_048), ("rotation_up", 29_360_128),
            ("fc1", 134_217_728), ("activated", 67_108_864), ("output", 29_360_128),
            ("packed_route_indices", 487_936), ("block_expert_ids", 7_624),
            ("packed_route_count", 16), ("expert_offsets", 3_588), ("expert_counts", 3_584),
            ("fc1_scratch", 12_582_912), ("fc2_scratch", 12_582_912)];
        let capacities = cuteafd_core::Exl3RowPolicy::GlmFlashK64.capacities(4096).unwrap();
        assert_eq!(capacities, [1, 80, 128, 256, 1024, 2048, 2752, 4096]);
        let manifests = capacities.into_iter().map(|rows| {
            let mut buffers = serde_json::Map::new();
            for (name, bytes) in arenas {
                buffers.insert(name.into(), json!({"allocation": name, "bytes": bytes,
                    "dtype": "census", "zero_on_create": false}));
            }
            buffers.insert("workspace".into(), json!({"allocation": "workspace", "bytes": 776,
                "dtype": "i32", "zero_on_create": true}));
            json!({"capacity": rows, "hidden": 3584, "trellis_lut": {"bytes": 4096}, "buffers": buffers})
        }).collect::<Vec<_>>();
        let retained = cuteafd_loader_placement::serving_capacity::exl3_workspace_bytes(&manifests, true, Exl3Epilogue::Sum).unwrap();
        let slot = retained + 4096 * (3584 + 3584 / 32 + 8 * 16);
        assert_eq!(slot, 800_539_676);
        assert_eq!(cuteafd_loader_placement::family_options::KIMI_SPARK_SLOT_BYTES, slot);
        assert_eq!(cuteafd_loader_kimi_k3::families::kimi_k3::SPARK_SLOT_BYTES, slot);
        for (unit, waves) in [(4096, 1), (4096, 2), (2752, 3), (2048, 4)] {
            assert_eq!(spark_slot_bytes("kimi_k3", unit), slot);
            let reserve = cuteafd_loader_kimi_k3::families::kimi_k3::spark_reserve_bytes(waves, unit).unwrap();
            // The conservative census scratch plus selected-unit device I/O,
            // the m80 decode owner and per-unit route staging; never a slot per wave.
            let row_bytes = 3584 + 3584 / 32 + 8 * 16;
            let prefill = slot - (4096 - unit) * row_bytes;
            let decode = 51 * (1 << 20) + 64 * row_bytes + 64 * 16 * 8;
            assert_eq!(reserve, prefill + decode + unit * waves * 16 * 8
                + cuteafd_core::memory_layout::SPARK_WORKER_PROCESS_RESIDENT_BYTES);
            let working = SparkWorkingSet { spark_layers: vec![1], spark_ranks: 6,
                prefill_lanes: 1, ..Default::default() };
            let rings = spark_ring_geometry(1);
            let io = working.rank_io(0, ExpertGeometry::KIMI_K3, unit as u32, false, rings).unwrap();
            let expected = reserve + io.intake + io.host_exchange + io.row_indices
                + io.endpoint_staging + io.mapped_rings;
            let mut device = DeviceLayout { kind: DeviceKind::Spark, index: 0,
                capacity_bytes: 121 * GIB, worker_budget_bytes: 108 * GIB, items: vec![], kv_tokens: 0 };
            for _ in 0..2 {
                charge_spark_io(&mut device, &working, ExpertGeometry::KIMI_K3, unit as u32,
                    false, rings, 0).unwrap();
                spark_slots::charge_owners(&mut device, &cuteafd_loader_kimi_k3::families::kimi_k3::spark_executions(waves, unit).unwrap(),
                    cuteafd_loader_kimi_k3::families::kimi_k3::spark_owner_bytes).unwrap();
                assert_eq!(device.items.iter().map(|item| item.bytes).sum::<u64>(), expected,
                    "pre-solver Spark overhead and the final ledger must count each owner once");
            }
        }
    }

    #[test]
    fn mimo_decode_endpoint_has_one_small_ring_slot() {
        let working = SparkWorkingSet { spark_layers: vec![3], spark_ranks: 6,
            prefill_lanes: 2, ..Default::default() };
        let endpoints = cuteafd_loader_mimo_v2::families::mimo_v2::admission::spark_endpoints(4096,
            cuteafd_loader_mimo_v2::families::mimo_v2::MimoExpertInput::Fp8, Default::default()).unwrap();
        let io = working.rank_endpoints_io(0, ExpertGeometry::MIMO_V26_PRO, &endpoints,
            cuteafd_core::SparkRings { max_frame_bytes: 64 << 20, depth: 8,
                slot_bytes: 8 << 20, alignment: 4096 }).unwrap();
        assert_eq!(io.mapped_rings, 614924288 + (16 << 20));
        assert_eq!(io.endpoint_staging, (4096 * 4 + 128) + (64 * 4 + 128));
    }

    #[test]
    fn shared_shape_preserves_admitted_span_instead_of_unit_width() -> anyhow::Result<()> {
        use crate::plan::testing;
        use cuteafd_loader_placement::plan::Checkpoint;
        use cuteafd_loader_plan::{plan::empty_report, plan::Family, plan::PlanOptions};
        let checkpoint = Checkpoint { view: None, snapshot: std::path::PathBuf::new(),
            config: testing::glm5_flash_config(2), quantize_config: None,
            weight_map: Default::default(), tensors: Vec::new(), missing_shards: Vec::new(), shard_bytes: 0 };
        let model = cuteafd_loader_glm5_flash::plan::families::glm5_flash::GLM5_FLASH.open(&checkpoint)?;
        let input = crate::plan::from_checkpoint(checkpoint);
        let mut report = empty_report(&input, &PlanOptions::default())?;
        let mut options = LayoutOptions { rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES], prefill_rows: 2752,
            prefill_unit_rows: Some(2752), prefill_waves: 3, ..Default::default() };
        report.prefill_span_rows = Some(8256);
        let shape = Shape::resolve(&input, &mut report, model.as_ref(), &mut options, ShapePolicy::manifest_bounded());
        assert_eq!(shape.prefill_rows, 2752);
        assert_eq!(report.prefill_span_rows, Some(8256));
        report.prefill_span_rows = None;
        options.prefill_rows = 4096;
        Shape::resolve(&input, &mut report, model.as_ref(), &mut options, ShapePolicy::manifest_bounded());
        assert_eq!(report.prefill_span_rows, Some(4096));
        Ok(())
    }
