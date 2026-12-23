use cuteafd_loader_plan::plan::layout::spark_slots::*;
#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Context;
    use cuteafd_core::memory_layout::{Basis, Category, DeviceKind, DeviceLayout, Item};
    use cuteafd_loader_placement::formats::fp8_experts::ExpertFormat;
    use cuteafd_loader_placement::placement::SparkWorkingSet;
    use cuteafd_loader_placement::serving_capacity::Exl3Epilogue;
    use cuteafd_loader_plan::plan::layout::{LayoutOptions, GIB};


    #[test]
    fn pmul_rank_owners_replace_legacy_residual_and_charge_each_plane_once() -> anyhow::Result<()> {
        let working = SparkWorkingSet { rtx_layers: vec![], spark_layers: vec![1, 7], spark_ranks: 5, prefill_lanes: 1 };
        let limit = pmul_unit_limit(&working, 4)?;
        assert_eq!(limit, 5);
        let idle = SparkWorkingSet { spark_layers: vec![], ..working.clone() };
        assert!(pmul_unit_limit(&idle, 0).is_err());
        let options = LayoutOptions { decode_lanes: 2, ..Default::default() };
        let backend = cuteafd_loader_plan::plan::spark_executions::SparkBackend::Pmul1xF16K1p5;
        assert!(cuteafd_loader_plan::plan::layout::planned_spark_executions("kimi_k3", backend, None, &options).is_err());
        assert!(pmul_unit_limit(&working, 5).is_err());
        let exec = pmul_executions(3, 384, 128)?;
        let expected = exec.workspace_bytes(|extent| cuteafd_loader_placement::placement::shared_helpers::pmul_owner_bytes(extent, limit))?.unwrap();
        let mut device = DeviceLayout { kind: DeviceKind::Spark, index: 4, capacity_bytes: 128 << 30,
            worker_budget_bytes: 120 << 30, kv_tokens: 0, items: vec![
                Item::new(Category::Workspace, "expert waves", "", 1 << 20, Basis::Calibrated),
                Item::new(Category::Staging, "Kimi synchronous upload staging", "", 4096, Basis::Calibrated),
            ] };
        for _ in 0..2 {
            charge_pmul_owners(&mut device, &exec, limit)?;
            let named = |group: &str| device.items.iter().filter(|item| item.group == group).map(|item| item.bytes).collect::<Vec<_>>();
            assert_eq!(named("execution owners"), vec![expected.device_bytes]);
            assert_eq!(named("execution staging"), vec![expected.pinned_bytes]);
            assert!(named("expert waves").is_empty() && named("Kimi synchronous upload staging").is_empty());
        }
        Ok(())
    }

    fn extent(capacity: u32, compiled: u32) -> cuteafd_core::OwnerExtent {
        cuteafd_core::OwnerExtent { owner: cuteafd_core::ExecutionOwner::Prefill, capacity, compiled,
            staging_rows: capacity, buffered_units: 1 }
    }

    #[test]
    fn suffix_group_order_preserves_distinct_activations_and_first_occurrence() {
        use cuteafd_core::FfnActivation;
        let a = (ExpertFormat::Fp8Block128, Some(FfnActivation::SiluBf16Product { limit: None }), 384);
        let b = (ExpertFormat::Bf16, None, 256);
        let c = (ExpertFormat::Fp8Block128, Some(FfnActivation::SiluBf16Product { limit: Some(10.0) }), 384);
        let keys = [Some(a), Some(b), None, Some(a), Some(c), Some(b), Some(a)];
        let suffixes = suffix_groups(&keys);
        for count in 0..=keys.len() {
            let mut keys_first_seen = Vec::new();
            for key in keys[count..].iter().flatten() {
                if !keys_first_seen.contains(key) { keys_first_seen.push(*key); }
            }
            let expected = keys_first_seen.into_iter().map(|(format, _, width)| (format, width)).collect::<Vec<_>>();
            assert_eq!(suffixes[count], expected);
        }
    }

    #[test]
    fn step5_native_suffix_owner_bytes_match_individual_catalog_scans() -> anyhow::Result<()> {
        use crate::plan::testing;
        // Official generator: native FP8 checkpoint header layout, including
        // every routed layer, without dependence on any installed model/host.
        let root = tempfile::tempdir()?;
        let (config, tensors) = testing::step5_fixture("fp8");
        testing::write_snapshot(root.path(), &config, &tensors, None);
        let catalog = crate::read_expert_catalog(root.path())?;
        let shape = catalog.routed_experts();
        let mut working = SparkWorkingSet { rtx_layers: vec![],
            spark_layers: (shape.first_layer..shape.layers).collect(), spark_ranks: 4,
            prefill_lanes: 2 };
        let routed = working.spark_layers.clone();
        let mut prefill = extent(4096, 4096);
        prefill.buffered_units = 2;
        let extents = [extent(64, 80), prefill];
        for rank in 0..working.spark_ranks {
            working.spark_layers.clone_from(&routed);
            let cached = native_catalog_suffix_groups(&catalog, "step5", &working, rank)?;
            for count in [0, 1, routed.len() / 2, routed.len() - 1] {
                working.spark_layers = routed[count..].to_vec();
                for extent in extents {
                    assert_eq!(cached.owner_bytes("step5", count, extent)?,
                        native_catalog_owner_bytes(&catalog, "step5", &working, rank, extent)?,
                        "rank {rank}, prefix {count}");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn inkling_native_census_uses_exporter_bytes_and_shared_mixed_owner_sum() -> anyhow::Result<()> {
        let geometry = cuteafd_core::ExpertGeometry::INKLING2;
        for (format, scratch) in [(ExpertFormat::Mxfp8, 400_695_296), (ExpertFormat::Nvfp4, 780_804_096)] {
            assert_eq!(group_scratch("inkling2", format, 1152, 4096)?, scratch);
            let one = fp8_owner_bytes("inkling2", geometry, &[(format, 1152)], extent(2752, 4096))?;
            assert_eq!(one.scratch, scratch);
            let mut queued = extent(2752, 4096);
            queued.buffered_units = 3;
            let merged = fp8_owner_bytes("inkling2", geometry, &[(format, 1152)], queued)?;
            if format == ExpertFormat::Mxfp8 {
                // MXFP8 merges two units into its m8192 segments program (1152-wide act rows of 1200 bytes).
                let segment = cuteafd_core::spark_executions::segment_scratch_bytes(geometry.hidden, geometry.experts,
                    geometry.topk, cuteafd_core::spark_executions::SegmentArithmetic::Mxfp8 { act_row_bytes: 1200 },
                    5504, 8192).unwrap();
                assert_eq!(merged.scratch, one.scratch.max(segment));
            } else {
                // Dynamic-amax NVFP4 has no row-addressed program: buffering charges nothing more.
                assert_eq!(merged, one);
            }
        }
        let both = fp8_owner_bytes("inkling2", geometry,
            &[(ExpertFormat::Mxfp8, 1152), (ExpertFormat::Nvfp4, 1152)], extent(2752, 4096))?;
        assert_eq!(both.scratch, 780_804_096);
        assert_eq!(both.io, group_io_bytes("inkling2", ExpertFormat::Mxfp8, geometry, 2752)
            + group_io_bytes("inkling2", ExpertFormat::Nvfp4, geometry, 2752));
        assert_eq!(both.pinned_staging, 2752 * 8 * 8 * 2);
        for format in [ExpertFormat::Mxfp8, ExpertFormat::Nvfp4] {
            let narrow = group_scratch("inkling2", format, 256, 4096)?;
            let wide = group_scratch("inkling2", format, 1152, 4096)?;
            assert!(narrow < wide, "narrow owner must not borrow widest scratch");
            let exact = group_scratch("inkling2", format, 576, 4096)?;
            assert_eq!(exact, if format == ExpertFormat::Mxfp8 { 352_198_656 } else { 648_093_696 });
            assert!(narrow < exact && exact < wide);
            assert!(group_scratch("inkling2", format, 320, 4096).is_err(),
                "an unrecorded width cannot borrow a neighbour or a margin");
        }
        Ok(())
    }

    #[test]
    fn recorded_exl3_widths_keep_aliases_and_private_capacity_owners_exact() -> anyhow::Result<()> {
        let rows: Vec<serde_json::Value> = serde_json::from_str(include_str!("../plan/layout/spark_slot_census.json"))?;
        let geometry = cuteafd_core::ExpertGeometry::INKLING2;
        for (world, width, expected) in [(8, 256, 462_700_356), (6, 384, 487_866_180), (5, 512, 513_032_004),
            (4, 640, 538_197_828), (3, 768, 563_363_652), (2, 1152, 638_861_124), (1, 2304, 865_353_540)] {
            let owner = recorded_exl3_owner_bytes(&rows, "inkling2", geometry, width, world, false, extent(4096,4096))?;
            assert_eq!(owner.scratch, expected);
            assert_eq!(owner.io, 4096*(4608+144+64));
        }
        for (world, width, expected) in [(7, 384, 487_866_180), (5, 512, 513_032_004), (4, 640, 538_197_828)] {
            assert_eq!(recorded_exl3_owner_bytes(&rows, "inkling2", geometry, width, world, true,
                extent(4096,4096))?.scratch, expected);
        }
        assert!(recorded_exl3_owner_bytes(&rows, "inkling2", geometry, 256, 8, true, extent(4096,4096)).is_err(),
            "same width's noncompact export is not compact ABI evidence");
        assert!(recorded_exl3_owner_bytes(&rows, "inkling2", geometry, 320, 7, false, extent(4096,4096)).is_err());
        Ok(())
    }

    #[test]
    fn native_width_states_sum_scratch_but_share_io_and_route_staging() -> anyhow::Result<()> {
        use cuteafd_core::tp_units::native_spark_artifacts;
        for (geometry, coded) in [(cuteafd_core::ExpertGeometry::DEEPSEEK_V41, true),
            (cuteafd_core::ExpertGeometry::DEEPSEEK_V4_FLASH, false),
            (cuteafd_core::ExpertGeometry::DEEPSEEK_V4_PRO, false)] {
            for world in 2..=8 {
                let artifacts = native_spark_artifacts(geometry.hidden as usize,
                    geometry.intermediate as usize, world)?;
                let exports = cuteafd_core::mxfp4_layouts::native_export_capacities(geometry.family().unwrap(), &artifacts[0].name);
                let decode = *exports.decode.last().unwrap();
                for compiled in exports.capacities {
                    let live = compiled.min(decode);
                    let shape = extent(live, compiled);
                    let total = mxfp4_owner_bytes(geometry, &artifacts, coded, shape)?;
                    let singles = artifacts.iter().map(|artifact|
                        mxfp4_owner_bytes(geometry, std::slice::from_ref(artifact), coded, shape))
                        .collect::<anyhow::Result<Vec<_>>>()?;
                    assert_eq!(total.scratch, singles.iter().map(|owner| owner.scratch).sum::<u64>());
                    assert_eq!(total.io, singles[0].io);
                    assert_eq!(total.pinned_staging, singles[0].pinned_staging);
                    // Each artifact owns its package's grouped decode (wide V4.1 roles cover m128).
                    let expected = artifacts.iter().map(|a| {
                        let grouped = cuteafd_core::mxfp4_layouts::native_export_capacities(
                            geometry.family().unwrap(), &a.name).grouped_decode(compiled).unwrap();
                        (a, [Some(compiled), (compiled > 1).then_some(1), (compiled > grouped).then_some(grouped)])
                    }).map(|(a, capacities)| capacities.into_iter().flatten().map(|rows|
                        cuteafd_core::mxfp4_layouts::native_scratch_bytes(geometry.hidden as usize,
                            geometry.experts as usize, geometry.topk as usize, a.logical, a.role, rows, coded).unwrap())
                        .sum::<u64>()).sum::<u64>();
                    assert_eq!(total.scratch, expected);
                    let waves = cuteafd_loader_placement::serving_capacity::spark_waves::staging(shape, geometry).unwrap();
                    assert_eq!(total.io, u64::from(live) * (u64::from(geometry.hidden) * 97 / 32 + u64::from(geometry.topk) * 8)
                        + waves.plane_bytes + waves.table_bytes);
                    let buffered = mxfp4_owner_bytes(geometry, &artifacts, coded,
                        cuteafd_core::OwnerExtent { buffered_units: 3, ..shape })?;
                    assert_eq!(buffered.scratch, total.scratch);
                    let extra = cuteafd_loader_placement::serving_capacity::spark_waves::staging(
                        cuteafd_core::OwnerExtent { buffered_units: 3, ..shape }, geometry).unwrap();
                    assert_eq!(buffered.io, total.io + extra.plane_bytes + extra.table_bytes - waves.plane_bytes - waves.table_bytes);
                    assert_eq!(buffered.pinned_staging, total.pinned_staging + extra.pinned_per_unit - waves.pinned_per_unit);
                }
            }
        }
        assert!(mxfp4_owner_bytes(cuteafd_core::ExpertGeometry::DEEPSEEK_V41, &[], true, extent(80, 80)).is_err());
        Ok(())
    }

    #[test]
    fn planner_charges_every_shipped_native_package_census_at_its_export() {
        let census: serde_json::Value = serde_json::from_str(include_str!("../plan/layout/spark_slot_census.json")).unwrap();
        for row in census.as_array().unwrap().iter().filter(|row| row["format"] != "exl3") {
            let package = row["package"].as_str().unwrap();
            let family = row["family"].as_str().unwrap();
            let format = match row["format"].as_str().unwrap() {
                "fp8" => ExpertFormat::Fp8Block128, "mxfp4" => ExpertFormat::Mxfp4,
                "nvfp4" => ExpertFormat::Nvfp4, "bf16" => ExpertFormat::Bf16,
                "mxfp8" => ExpertFormat::Mxfp8, _ => unreachable!(),
            };
            let hidden = row["hidden"].as_u64().unwrap();
            let topk = row["topk"].as_u64().unwrap();
            let input = if row["bf16"].as_bool().unwrap() { 2 * hidden } else { hidden + hidden / 32 };
            let geometry = cuteafd_core::ExpertGeometry::from_wire_dims(hidden as u32, 1, topk as u32, 1, 1);
            for (index, compiled) in CENSUS_CAPACITIES.into_iter().enumerate() {
                let rows = u64::from(compiled);
                let exact = row["scratch"][index].as_u64().unwrap() + rows * (input + 8 * topk + 2 * hidden);
                let width = row["width"].as_u64().unwrap_or(128) as u32;
                let owner = fp8_owner_bytes(family, geometry, &[(format, width)], extent(compiled, compiled)).unwrap();
                if row["width"].is_number() {
                    assert_eq!(owner.scratch + owner.io, exact, "{package} m{compiled}: width-qualified owner differs");
                } else {
                    assert!(owner.scratch + owner.io >= exact, "{package} m{compiled}: planner < census {exact}");
                }
                assert_eq!(owner.pinned_staging, rows * topk * 8, "each unit retains packed route planes");
            }
        }
    }

    #[test]
    fn ml4_census_charges_each_worlds_retained_capacity_set() -> anyhow::Result<()> {
        let census: Vec<serde_json::Value> = serde_json::from_str(include_str!("../plan/layout/spark_slot_census.json"))?;
        let rows: Vec<_> = census.iter().filter(|row| row["family"] == "mistral_large4"
            && row["format"] == "exl3").collect();
        assert_eq!(rows.iter().map(|row| row["world"].as_u64().unwrap()).collect::<Vec<_>>(), [5, 6, 7, 8]);
        for (row, (decode, prefill, maximum)) in rows.into_iter().zip([
            (18_601_452, 319_037_516, 485_503_828),
            (18_109_932, 302_129_228, 460_338_004),
            (17_864_172, 293_675_084, 447_755_092),
            (17_618_412, 285_220_940, 435_172_180),
        ]) {
            let world = row["world"].as_u64().unwrap() as usize;
            let width = (48usize.div_ceil(world) * 128) as u64;
            let dynamic: &[u32] = match world {
                5 => &[256, 2752, 4096],
                6 => &[256, 2048, 2752],
                7 => &[256, 1024, 2752],
                8 => &[256, 2048, 2752, 4096],
                _ => unreachable!(),
            };
            assert_eq!(row["dynamic_capacities"], serde_json::json!(dynamic));
            assert_eq!(ml4_owner_bytes(world, extent(64, 80))?.scratch, decode);
            assert_eq!(ml4_owner_bytes(world, extent(2752, 2752))?.scratch, prefill);
            let largest = ml4_owner_bytes(world, extent(4096, 4096))?;
            assert_eq!(largest.scratch + largest.io, maximum, "TP{world} full retained bound");
            let manifests = row["manifests"].as_array().unwrap();
            assert_eq!(manifests.len(), CENSUS_CAPACITIES.len());
            for (index, capacity) in CENSUS_CAPACITIES.into_iter().enumerate() {
                assert_eq!(manifests[index]["capacity"], capacity);
                assert_eq!(manifests[index]["intermediate"], width);
                let retained_set = cuteafd_core::Exl3RowPolicy::Nearest.capacities(capacity as usize)?;
                let compiled = *retained_set.last().unwrap();
                let selected = manifests.iter().filter(|manifest| retained_set.contains(
                    &(manifest["capacity"].as_u64().unwrap() as u32))).cloned().collect::<Vec<_>>();
                let retained = cuteafd_loader_placement::serving_capacity::exl3_workspace_bytes(&selected, true, Exl3Epilogue::Sum)?;
                let without_wire = cuteafd_loader_placement::serving_capacity::exl3_workspace_bytes(&selected, false, Exl3Epilogue::Sum)?;
                assert_eq!(retained - without_wire, u64::from(compiled) * 6144 * 2);
                let owner = ml4_owner_bytes(world, extent(capacity, compiled))?;
                assert_eq!(owner.scratch, retained, "TP{world} m{compiled}");
                assert_eq!(owner.io, u64::from(capacity) * (6144 + 192 + 32));
                assert_eq!(owner.pinned_staging, u64::from(capacity) * 32);
                let buffered_extent = cuteafd_core::OwnerExtent { buffered_units: 3, ..extent(capacity, compiled) };
                let buffered = ml4_owner_bytes(world, buffered_extent)?;
                let geometry = cuteafd_core::ExpertGeometry::MISTRAL_LARGE4;
                if let (Some(seg_width), Some(seg_rows), Some(staged)) = (
                    exl3_segment_width(geometry, world),
                    buffered_extent.segment_rows(),
                    buffered_extent.staged_rows(),
                ) {
                    let layout = cuteafd_loader_placement::serving_capacity::Exl3WorkspaceLayout::from_manifests(
                        &selected, true, Exl3Epilogue::Sum)?;
                    let (seg_layout, seg_total) = cuteafd_core::spark_executions::Exl3SegmentGeometry::for_spark(
                        geometry.hidden, seg_width, geometry.topk, geometry.experts).named_layout(seg_rows).unwrap();
                    assert_eq!(buffered.scratch, layout.combined_with_segment(&seg_layout, seg_total)?
                        + cuteafd_core::spark_executions::Exl3SegmentGeometry::LUT_BYTES);
                    let expected_io = u64::from(staged.max(capacity)) * (6144 + 192)
                        + u64::from(capacity) * 32
                        + u64::from(seg_rows) * (16 + 4 * 8);
                    assert_eq!(buffered.io, expected_io);
                    assert_eq!(buffered.pinned_staging, owner.pinned_staging + u64::from(capacity) * 16);
                } else {
                    assert_eq!(buffered.scratch, owner.scratch);
                    assert_eq!(buffered.io, owner.io);
                    assert_eq!(buffered.pinned_staging, owner.pinned_staging);
                }
            }
            let decode = ml4_owner_bytes(world, extent(64, 80))?;
            for capacity in [2, 16, 32, 64, 80] {
                let owner = ml4_owner_bytes(world, extent(capacity, 80))?;
                assert_eq!(owner.scratch, decode.scratch, "canonical m80 floor at TP{world}/{capacity}");
                assert_eq!(owner.io, u64::from(capacity) * (6144 + 192 + 32));
            }
            assert!(decode.scratch < ml4_owner_bytes(world, extent(2752, 2752))?.scratch);
        }
        assert!(ml4_owner_bytes(4, extent(64, 80)).is_err());
        assert!(ml4_owner_bytes(9, extent(64, 80)).is_err());
        assert!(ml4_owner_bytes(5, extent(64, 256)).is_err());
        Ok(())
    }

    #[test]
    fn ml4_catalog_uses_world_census_for_every_selected_rank() -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        cuteafd_loader_placement::plan::testing::write_mistral_large4_snapshot(root.path(), None, true);
        let input = crate::plan::open(root.path())?;
        for world in 5..=8 {
            let working = SparkWorkingSet { spark_layers: vec![1], spark_ranks: world,
                prefill_lanes: 1, ..Default::default() };
            for rank in 0..world {
                for (capacity, compiled) in [(64, 80), (2752, 2752)] {
                    let expected = ml4_owner_bytes(world, extent(capacity, compiled))?;
                    assert_eq!(owner_bytes(&input, &working, "mistral_large4", rank)?(
                        extent(capacity, compiled))?, expected, "TP{world} rank{rank}");
                }
                let executions = cuteafd_loader_plan::plan::spark_executions::admit_family("mistral_large4",
                    &cuteafd_core::EXL3_CAPACITIES, None, 2752, 3)?;
                let total = executions.workspace_bytes(|extent| ml4_owner_bytes(world, extent))?.unwrap();
                let prefill = ml4_owner_bytes(world, executions.owners().last().unwrap())?;
                for residual in [0, prefill.scratch + prefill.io + 1] {
                    let mut device = DeviceLayout { kind: DeviceKind::Spark, index: rank as u32,
                        capacity_bytes: 121 * GIB, worker_budget_bytes: 108 * GIB, kv_tokens: 0,
                        items: vec![Item::new(Category::Workspace, "expert waves", "", residual, Basis::Calibrated)] };
                    // Recharging replaces the owner entries, never doubles them.
                    for _ in 0..2 {
                        charge_executions(&mut device, &input, &working, "mistral_large4", &executions)?;
                        assert_eq!(device.items.iter().filter(|item| item.group == "execution owners")
                            .map(|item| item.bytes).collect::<Vec<_>>(),
                            [total.device_bytes - residual.min(prefill.scratch + prefill.io)]);
                        assert_eq!(device.items.iter().filter(|item| item.group == "execution staging")
                            .map(|item| item.bytes).collect::<Vec<_>>(), [total.pinned_bytes]);
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn minimax_scratch_follows_the_stored_rank_width() -> anyhow::Result<()> {
        use cuteafd_loader_placement::plan::experts_core::spark_recipe;
        use cuteafd_loader_plan::plan::spark_executions::SparkBackend;

        // SM121 package_fp8_moe_aot capacity_scratch for both inputs. TP7 shares TP6's
        // padded 512-column program. The 2048 and 2752 census slots use the 4096 export.
        let exports = SparkBackend::Fp8.exports();
        for (world, width, m80, m128, m4096) in [
            (2, 1536, 76_377_088, 79_289_344, 343_018_496),
            (3, 1024, 71_547_904, 74_423_296, 333_581_312),
            (4, 768, 69_133_312, 71_990_272, 328_862_720),
            (5, 640, 67_926_016, 70_773_760, 326_503_424),
            (6, 512, 66_718_720, 69_557_248, 324_144_128),
            (7, 512, 66_718_720, 69_557_248, 324_144_128),
            (8, 384, 65_511_424, 68_340_736, 321_784_832),
        ] {
            let recipe = spark_recipe("minimax:nvfp4", 3072, world)?;
            assert_eq!(recipe.stored_widths, vec![width; world]);
            let scratch = |c| group_scratch("minimax_m3", ExpertFormat::Nvfp4, width as u32, c);
            for rows in CENSUS_CAPACITIES {
                let compiled = *exports.iter().find(|&&c| c >= rows).unwrap();
                assert_eq!(scratch(rows)?, scratch(compiled)?);
            }
            assert_eq!(scratch(4096)?, m4096);
            for (rows, compiled, expected) in [(64, 80, m80), (81, 128, m128)] {
                let decode = cuteafd_core::OwnerExtent {
                    owner: cuteafd_core::ExecutionOwner::Decode(0), ..extent(rows, compiled)
                };
                for wire in [false, true] {
                    let owner = nvfp4_owner_bytes_for("minimax_m3", cuteafd_core::ExpertGeometry::MINIMAX_M3,
                        width as u32, decode, wire)?;
                    assert_eq!(owner.scratch, expected, "TP{world} m{compiled} wire={wire}");
                }
            }
        }
        assert!(group_scratch("minimax_m3", ExpertFormat::Nvfp4, 896, 80).is_err());
        Ok(())
    }

    #[test]
    fn nvfp4_wire_owner_charges_wire_rows_for_the_plane_and_staged_slices() -> anyhow::Result<()> {
        let geometry = cuteafd_core::ExpertGeometry::MINIMAX_M3;
        let hidden = u64::from(geometry.hidden);
        let delta = 2 * hidden - cuteafd_core::nvfp4_wire_row_bytes(geometry.hidden as usize) as u64;
        let unit = cuteafd_core::OwnerExtent { owner: cuteafd_core::ExecutionOwner::Prefill, capacity: 2752,
            compiled: 4096, staging_rows: 2752, buffered_units: 3 };
        let decode = cuteafd_core::OwnerExtent { owner: cuteafd_core::ExecutionOwner::Decode(0), capacity: 80,
            compiled: 80, staging_rows: 80, buffered_units: 1 };
        for (extent, rows) in [(unit, u64::from(unit.staged_rows().unwrap())), (decode, 80)] {
            let bf16 = nvfp4_owner_bytes_for("minimax_m3", geometry, 768, extent, false)?;
            let wire = nvfp4_owner_bytes_for("minimax_m3", geometry, 768, extent, true)?;
            // The worker sizes the ordinary plane and every staged unit's slice
            // from the package's input row (fp8 worker `input_row_bytes`).
            assert_eq!(bf16.io - wire.io, rows * delta, "{extent:?}");
            assert_eq!((bf16.scratch, bf16.pinned_staging), (wire.scratch, wire.pinned_staging));
        }
        Ok(())
    }

    #[test]
    fn decode_owner_scratch_is_its_own_export_not_the_prefill_maximum() {
        let geometry = cuteafd_core::ExpertGeometry::GLM5;
        let decode = fp8_owner_bytes("glm5", geometry, &[(ExpertFormat::Nvfp4, 1024)], extent(64, 80)).unwrap();
        let prefill = fp8_owner_bytes("glm5", geometry, &[(ExpertFormat::Nvfp4, 1024)], extent(4096, 4096)).unwrap();
        assert_eq!((decode.scratch, prefill.scratch), (142_576_640, 667_162_624));
        // Live rows below the export never shrink compiled scratch, only I/O.
        let partial = fp8_owner_bytes("glm5", geometry, &[(ExpertFormat::Nvfp4, 1024)], extent(2752, 4096)).unwrap();
        assert_eq!(partial.scratch, prefill.scratch);
        assert_eq!(prefill.io - partial.io, (4096 - 2752) * (4 * 6144 + 8 * 8));
        assert!(group_scratch("glm5", ExpertFormat::Nvfp4, 1024, 64).is_err());
    }

    #[test]
    fn fp8_moe_m128_decode_shrinks_scratch_below_m256_across_families() -> anyhow::Result<()> {
        for (family, format, width) in [
            ("glm5_flash", ExpertFormat::Fp8Block128, 1024),
            ("glm5_flash", ExpertFormat::Nvfp4, 1024),
            ("inkling2", ExpertFormat::Mxfp8, 1152),
            ("inkling2", ExpertFormat::Nvfp4, 1152),
            ("qwen4", ExpertFormat::Nvfp4, 128),
            ("minimax_m3", ExpertFormat::Nvfp4, 768),
        ] {
            let s80 = group_scratch(family, format, width, 80)?;
            let s128 = group_scratch(family, format, width, 128)?;
            let s256 = group_scratch(family, format, width, 256)?;
            assert!(s80 <= s128 && s128 < s256, "{family}/{format:?}: m80={s80} m128={s128} m256={s256}");
        }
        Ok(())
    }

    #[test]
    fn static_prefill_owner_charges_the_selected_export_and_live_io() -> anyhow::Result<()> {
        use cuteafd_loader_plan::{plan::spark_executions::admit_family, plan::spark_executions::SparkBackend};
        let geometry = cuteafd_core::ExpertGeometry::STEP5;
        let formats = [(ExpertFormat::Fp8Block128, 384), (ExpertFormat::Bf16, 384)];
        let maximum = fp8_owner_bytes("step5", geometry, &formats, extent(4096, 4096))?;
        let mut scratch = Vec::new();
        for (unit, waves, compiled) in [(4096, 1, 4096), (2752, 1, 4096), (256, 3, 256)] {
            let executions = admit_family("step5", &SparkBackend::Fp8.exports(), None, unit, waves)?;
            let prefill = executions.owners().last().unwrap();
            let actual = fp8_owner_bytes("step5", geometry, &formats, prefill)?;
            assert_eq!(actual.scratch, group_scratch("step5", ExpertFormat::Fp8Block128, 384, compiled)?
                .max(group_scratch("step5", ExpertFormat::Bf16, 384, compiled)?));
            assert_eq!(actual.io, maximum.io / 4096 * unit);
            scratch.push(actual.scratch);
        }
        assert_eq!(scratch[0], scratch[1], "default shapes still cover the 4096 export");
        assert!(scratch[2] < scratch[0], "narrow pin must not retain maximum-unit scratch");
        Ok(())
    }

    #[test]
    fn segmented_prefill_charges_merged_waves_staged_units_and_each_actual_rank_width() -> anyhow::Result<()> {
        use cuteafd_core::spark_executions::{segment_input_bytes, segment_scratch_bytes, SegmentArithmetic};
        let geometry = cuteafd_core::ExpertGeometry::STEP5;
        let singleton = extent(2752, 4096);
        let grouped = cuteafd_core::OwnerExtent { buffered_units: 3, ..singleton };
        let hidden = u64::from(geometry.hidden);
        for format in [ExpertFormat::Fp8Block128, ExpertFormat::Mxfp4, ExpertFormat::Nvfp4] {
            for width in [320, 384, 1024] {
                let family = match format { ExpertFormat::Mxfp4 => "mimo_v2", _ => "step5" };
                let formats = [(format, width)];
                let one = fp8_owner_bytes(family, geometry, &formats, singleton)?;
                let three = fp8_owner_bytes(family, geometry, &formats, grouped)?;
                let arithmetic = if format == ExpertFormat::Nvfp4 { SegmentArithmetic::Nvfp4A4 { slice: width } }
                    else { SegmentArithmetic::Stream { act_row_bytes: width * 2 } };
                // One merged launch holds two units (5504); all three stage (8256).
                let exact = segment_scratch_bytes(geometry.hidden, geometry.experts, geometry.topk, arithmetic,
                    5504, 8192).unwrap();
                assert_eq!(three.scratch, one.scratch.max(exact));
                let row = if format == ExpertFormat::Nvfp4 { 2 * hidden } else { hidden * 33 / 32 };
                let sibling = (format == ExpertFormat::Fp8Block128).then_some(2 * hidden);
                let old_input = u64::from(singleton.capacity) * sibling.unwrap_or(row);
                let input_delta = segment_input_bytes(singleton.capacity, 8256, row as u32,
                    sibling.map(|b| b as u32)).unwrap() - old_input;
                assert_eq!(three.io - one.io, 5504 * (16 + 8 * u64::from(geometry.topk)) + input_delta);
                assert_eq!(three.pinned_staging - one.pinned_staging, 2752 * 16);
                // Negative controls: neither every buffered unit nor the code
                // bound is one launch's allocation.
                for rows in [8192] {
                    assert!(exact < segment_scratch_bytes(geometry.hidden, geometry.experts, geometry.topk,
                        arithmetic, rows, 8192).unwrap());
                }
                let decode = cuteafd_core::OwnerExtent { owner: cuteafd_core::ExecutionOwner::Decode(0), ..grouped };
                assert_eq!(fp8_owner_bytes(family, geometry, &formats, decode)?, one);
            }
        }
        {
            let format = ExpertFormat::Bf16;
            let formats = [(format, 384)];
            assert_eq!(fp8_owner_bytes("step5", geometry, &formats, singleton)?,
                fp8_owner_bytes("step5", geometry, &formats, grouped)?);
        }
        // Step's BF16 group retains its existing scratch, but no row tables.
        let fp8 = fp8_owner_bytes("step5", geometry, &[(ExpertFormat::Fp8Block128, 384)], grouped)?;
        let bf16 = fp8_owner_bytes("step5", geometry, &[(ExpertFormat::Bf16, 384)], grouped)?;
        let both = fp8_owner_bytes("step5", geometry,
            &[(ExpertFormat::Fp8Block128, 384), (ExpertFormat::Bf16, 384)], grouped)?;
        assert_eq!(both.scratch, fp8.scratch.max(bf16.scratch));
        assert_eq!(both.io, fp8.io + bf16.io);
        assert_eq!(both.pinned_staging, fp8.pinned_staging + bf16.pinned_staging);
        Ok(())
    }

    #[test]
    fn inkling_mxfp8_prefill_charges_merged_waves_but_dynamic_nvfp4_stays_singleton() -> anyhow::Result<()> {
        use cuteafd_core::spark_executions::{segment_input_bytes, segment_scratch_bytes, SegmentArithmetic};
        let geometry = cuteafd_core::ExpertGeometry::INKLING2;
        let singleton = extent(2752, 4096);
        let grouped = cuteafd_core::OwnerExtent { buffered_units: 3, ..singleton };
        let hidden = u64::from(geometry.hidden);
        let formats = [(ExpertFormat::Mxfp8, 384)];
        let one = fp8_owner_bytes("inkling2", geometry, &formats, singleton)?;
        let three = fp8_owner_bytes("inkling2", geometry, &formats, grouped)?;
        // TP6 slice 384: 400-byte MXFP8 act rows plus the route-weight plane, at 2 x 2752.
        let exact = segment_scratch_bytes(geometry.hidden, geometry.experts, geometry.topk,
            SegmentArithmetic::Mxfp8 { act_row_bytes: 400 }, 5504, 8192).unwrap();
        assert_eq!(exact, 443_610_112, "fork stream regions at 5504 rows");
        assert_eq!(three.scratch, one.scratch.max(exact));
        let row = hidden * 33 / 32;
        let input_delta = segment_input_bytes(singleton.capacity, 8256, row as u32, None).unwrap()
            - u64::from(singleton.capacity) * row;
        assert_eq!(three.io - one.io, 5504 * (16 + 8 * u64::from(geometry.topk)) + input_delta);
        assert_eq!(three.pinned_staging - one.pinned_staging, 2752 * 16);
        // Every unit size joins (one W8A8 program at all row counts).
        let short = cuteafd_core::OwnerExtent { staging_rows: 16, buffered_units: 2, ..extent(16, 16) };
        assert!(fp8_owner_bytes("inkling2", geometry, &formats, short)?.scratch
            > fp8_owner_bytes("inkling2", geometry, &formats, extent(16, 16))?.scratch);
        // Inkling's dynamic-amax NVFP4 has no row-addressed program.
        let nvfp4 = [(ExpertFormat::Nvfp4, 384)];
        assert_eq!(fp8_owner_bytes("inkling2", geometry, &nvfp4, singleton)?,
            fp8_owner_bytes("inkling2", geometry, &nvfp4, grouped)?);
        Ok(())
    }

    #[test]
    fn rotated_widths_sum_worker_owners_but_repeated_layers_do_not() -> anyhow::Result<()> {
        use crate::plan::testing;
        let root = tempfile::tempdir()?;
        let mut cfg = testing::mimo_pro_config();
        cfg["num_hidden_layers"] = serde_json::json!(7);
        cfg["hybrid_layer_pattern"] = serde_json::json!([0, 1, 1, 1, 1, 1, 1]);
        cfg["moe_layer_freq"] = serde_json::json!([0, 1, 1, 1, 1, 1, 1]);
        let mut tensors = testing::mimo_pro_tensors();
        let layer = tensors.iter().filter(|(name, ..)| name.starts_with("model.layers.1."))
            .cloned().collect::<Vec<_>>();
        for index in 2..7 {
            tensors.extend(layer.iter().map(|(name, dtype, shape)|
                (name.replacen("model.layers.1.", &format!("model.layers.{index}."), 1), *dtype, shape.clone())));
        }
        testing::write_snapshot(root.path(), &cfg, &tensors, None);
        let input = crate::plan::open(root.path())?;
        let mut working = SparkWorkingSet { spark_layers: vec![1], spark_ranks: 6,
            prefill_lanes: 2, ..Default::default() };
        let prefill = extent(4096, 4096);
        let one = owner_bytes(&input, &working, "mimo_v2", 0)?(prefill)?;
        working.spark_layers = (1..7).collect();
        let two = owner_bytes(&input, &working, "mimo_v2", 0)?(prefill)?;
        // w352 and w320 retain distinct groups (not six layers): one shared
        // scratch at the larger group's package, each group's own I/O planes.
        assert_eq!((two.scratch, two.io), (one.scratch, 2 * one.io));
        assert!(two.scratch >= 472_126_464 && two.io >= 2 * 76_546_048);
        Ok(())
    }

    #[test]
    fn exl3_bounds_include_private_capacities_and_low_row_alias_owners() {
        use serde_json::json;
        // v3.0.1 SM121 TP2 maxima. rotation_up aliases rotation_gate at
        // m4096, but smaller capacities retain a separate owner of that name.
        // V4.1 has no calibrated number: its owners are sized from the package itself.
        for (family, hidden, topk, arenas, expected) in [
            ("glm5_flash", 4096, 8, vec![("rotation_gate", 268_435_456), ("rotation_up", 8_388_608),
                ("fc1", 134_217_728), ("activated", 67_108_864), ("output", 33_554_432),
                ("packed_route_indices", 203_648), ("block_expert_ids", 3_184), ("packed_route_count", 16),
                ("expert_offsets", 1_156), ("expert_counts", 1_152),
                ("fc1_scratch", 12_582_912), ("fc2_scratch", 12_582_912)], 588_241_996),
            ("deepseek_v4", 7168, 6, vec![("rotation_gate", 352_321_536), ("rotation_up", 11_010_048),
                ("fc1", 150_994_944), ("activated", 75_497_472), ("output", 58_720_256),
                ("packed_route_indices", 195_072), ("block_expert_ids", 3_048), ("packed_route_count", 16),
                ("expert_offsets", 1_540), ("expert_counts", 1_536),
                ("fc1_scratch", 12_582_912), ("fc2_scratch", 12_582_912)], 763_149_636),
        ] {
            let manifests = cuteafd_core::EXL3_CAPACITIES.into_iter().map(|rows| {
                let mut buffers = serde_json::Map::new();
                for &(name, bytes) in &arenas {
                    buffers.insert(name.into(), json!({"allocation": name, "bytes": bytes,
                        "dtype": "census", "zero_on_create": false}));
                }
                buffers.insert("workspace".into(), json!({"allocation": "workspace", "bytes": 776,
                    "dtype": "i32", "zero_on_create": true}));
                json!({"capacity": rows, "hidden": hidden, "trellis_lut": {"bytes": 4096}, "buffers": buffers})
            }).collect::<Vec<_>>();
            let retained = cuteafd_loader_placement::serving_capacity::exl3_workspace_bytes(&manifests, true, Exl3Epilogue::Sum).unwrap();
            let wire_routes = 4096 * (hidden + hidden / 32 + 8 * topk);
            assert_eq!(retained + wire_routes, expected, "{family}");
            let geometry = cuteafd_core::ExpertGeometry::from_wire_dims(hidden as u32, 1, topk as u32, 1, 1);
            let owner = exl3_owner_bytes(family, geometry, extent(4096, 4096), None).unwrap();
            assert!(owner.scratch + owner.io >= expected, "{family}");
        }
    }

    #[test]
    fn exl3_decode_owner_covers_every_installed_narrow_export_set() {
        // Largest retained m1/m16/m80 and m1/m16/m80/m128 sets among installed SM121 exports.
        let geometry = cuteafd_core::ExpertGeometry::GLM5;
        let decode = exl3_owner_bytes("glm5_flash", geometry, extent(64, 80), Some(1024)).unwrap();
        assert!(decode.scratch >= 50_445_548);
        assert_eq!(decode.pinned_staging, 64 * 8 * 8);
        let decode128 = exl3_owner_bytes("glm5_flash", geometry, extent(128, 128), Some(1024)).unwrap();
        assert_eq!(decode128.scratch, 76 * (1 << 20));
        let prefill = exl3_owner_bytes("glm5_flash", geometry, extent(4096, 4096), Some(1024)).unwrap();
        assert!(decode128.scratch < prefill.scratch, "m128 decode must not pay prefill scratch");
    }

    #[test]
    fn native_v41_catalog_charges_one_prefill_owner_and_two_decode_owners() -> anyhow::Result<()> {
        for nvfp4 in [false, true] {
            let root = tempfile::tempdir()?;
            if nvfp4 { cuteafd_loader_placement::plan::testing::write_v41_nvfp4_snapshot(root.path()); }
            else { cuteafd_loader_placement::plan::testing::write_v41_snapshot(root.path()); }
            let input = crate::plan::open(root.path())?;
            if !nvfp4 {
                let catalog = input.expert_catalog()?;
                for world in 2..=8 {
                    for rank in 0..world {
                        let mut selected = SparkWorkingSet { spark_layers: vec![3], spark_ranks: world,
                            prefill_lanes: 2, ..Default::default() };
                        assert_eq!(mxfp4_rank_artifacts(catalog, &selected, rank)?.len(), 1);
                        selected.spark_layers = (3..3 + world).collect();
                        let retained = mxfp4_rank_artifacts(catalog, &selected, rank)?;
                        assert_eq!(retained.len(), if 72 % world == 0 { 1 } else { 2 });
                        selected.spark_layers.extend(3 + world..3 + 2 * world);
                        assert_eq!(mxfp4_rank_artifacts(catalog, &selected, rank)?, retained);
                    }
                }
            }
            let working = SparkWorkingSet { spark_layers: vec![3], spark_ranks: 4,
                prefill_lanes: 2, ..Default::default() };
            let mut device = DeviceLayout { kind: DeviceKind::Spark, index: 0, capacity_bytes: 121 * GIB, worker_budget_bytes: 108 * GIB,
                items: vec![], kv_tokens: 0 };
            let exports = cuteafd_loader_plan::plan::spark_executions::SparkBackend::for_catalog(input.expert_catalog()?)?.exports();
            for (unit, waves) in [(4096, 1), (4096, 2), (2752, 3), (2048, 4), (256, 3)] {
                let executions = cuteafd_loader_plan::plan::spark_executions::admit_family_lanes("deepseek_v41", &exports, None, unit, waves, 2)?;
                assert_eq!(executions.decode.len(), 2);
                let bytes = owner_bytes(&input, &working, "deepseek_v41", 0)?;
                let prefill = bytes(executions.owners().last().unwrap())?;
                let decode = bytes(executions.owners().next().unwrap())?;
                charge_executions(&mut device, &input, &working, "deepseek_v41", &executions)?;
                let find = |group| device.items.iter().find(|item| item.group == group).unwrap().bytes;
                assert_eq!(find("execution owners"), prefill.scratch + prefill.io + 2 * (decode.scratch + decode.io));
                assert_eq!(find("execution staging"), 2 * decode.pinned_staging + waves * prefill.pinned_staging);
            }
        }
        Ok(())
    }

    #[test]
    fn exl3_pro_catalog_charges_one_prefill_owner_and_one_decode_owner() -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        cuteafd_loader_deepseek::plan::testing::write_v4_pro_exl3_snapshot(root.path());
        let input = crate::plan::open(root.path())?;
        let working = SparkWorkingSet { spark_layers: vec![3], spark_ranks: 4,
            prefill_lanes: 2, ..Default::default() };
        let mut device = DeviceLayout { kind: DeviceKind::Spark, index: 0, capacity_bytes: 121 * GIB, worker_budget_bytes: 108 * GIB,
            items: vec![], kv_tokens: 0 };
        let exports = cuteafd_loader_plan::plan::spark_executions::SparkBackend::for_catalog(input.expert_catalog()?)?.exports();
        let row = 7168 + 7168 / 32 + 6 * 8;
        let decode = 51 * (1 << 20) + 64 * row;
        let geometry = cuteafd_core::ExpertGeometry::DEEPSEEK_V4_PRO;
        for (unit, waves) in [(4096, 1), (4096, 2), (2752, 3), (2048, 4), (256, 3)] {
            let executions = cuteafd_loader_plan::plan::spark_executions::admit_family("deepseek_v4", &exports, None, unit, waves)?;
            assert_eq!(executions.decode.len(), 1);
            charge_executions(&mut device, &input, &working, "deepseek_v4", &executions)?;
            let prefill = executions.owners().last().unwrap();
            let prefill_owner = exl3_owner_bytes("deepseek_v4", geometry, prefill, Some(768))?;
            let find = |group| device.items.iter().find(|item| item.group == group).unwrap().bytes;
            assert_eq!(find("execution owners"), prefill_owner.scratch + prefill_owner.io + decode);
            assert_eq!(find("execution staging"), 64 * 6 * 8 + waves * prefill_owner.pinned_staging);
        }
        Ok(())
    }

    #[test]
    fn owners_credit_only_the_existing_prefill_residual() {
        let executions = cuteafd_core::SparkExecutions::admit(&[64], 4096, 2048, 4, &cuteafd_core::EXL3_CAPACITIES).unwrap();
        let bytes = |extent: cuteafd_core::OwnerExtent| Ok(cuteafd_core::OwnerBytes {
            scratch: if extent.compiled == 4096 { 200 } else { 50 }, io: 0, pinned_staging: 1 });
        for residual in [0, 100, 1000] {
            let mut device = DeviceLayout { kind: DeviceKind::Spark, index: 0, capacity_bytes: GIB, worker_budget_bytes: GIB,
                kv_tokens: 0, items: vec![Item::new(Category::Workspace, "expert waves", "", residual, Basis::Calibrated)] };
            charge_owners(&mut device, &executions, bytes).unwrap();
            let charged = device.items.iter().find(|item| item.group == "execution owners").unwrap().bytes;
            assert_eq!(charged, 250 - residual.min(200));
            assert_eq!(device.items.iter().find(|item| item.group == "execution staging").unwrap().bytes, 1 + 4);
        }
    }
    #[test]
    fn muse_census_keeps_each_worlds_own_retained_capacity_set() -> anyhow::Result<()> {
        // SM121 allocation witnesses, K4/K5 with the empty K5 tier. TP2/TP3
        // remain honest while refused; admitted worlds never pay their widths.
        // Muse replies per-expert partials, so these are the witnesses without
        // the weighted sum's output owner (m80 -655,360 B, m2752 -22,544,384 B).
        for (world, decode, prefill) in [(2, 25_326_252, 507_226_180),
            (3, 22_868_652, 422_684_740), (4, 21_394_092, 371_959_876),
            (5, 20_902_572, 355_051_588), (6, 20_411_052, 338_143_300),
            (7, 19_919_532, 321_235_012), (8, 19_428_012, 304_326_724)] {
            for (capacity, compiled, retained) in [(64, 80, decode), (2752, 2752, prefill)] {
                let owner = muse_owner_bytes(world, extent(capacity, compiled))?;
                assert_eq!(owner.scratch, retained + u64::from(capacity) * 12, "TP{world} m{compiled}");
                assert_eq!(owner.io, u64::from(capacity) * (4096 + 128 + 64));
                assert_eq!(owner.pinned_staging, u64::from(capacity) * (64 + 12));
            }
            let one = muse_owner_bytes(world, extent(2752, 2752))?;
            let buffered_extent = cuteafd_core::OwnerExtent { buffered_units: 3, ..extent(2752, 2752) };
            let three = muse_owner_bytes(world, buffered_extent)?;
            // Only the qualified TP4 prefill owner merges waves (sharing one slab with
            // singleton scratch and aliasing inputs[0] onto the staged plane); per-unit
            // pinned row maps multiply by buffered units through `pinned_staging`.
            let wave_pin = if world == 4 { 2752 * 16 } else { 0 };
            if world == 4 {
                let unshared = exl3_wave_bytes(cuteafd_core::ExpertGeometry::MUSE_SPARK, 1024, buffered_extent).unwrap().0;
                let extra_io = (buffered_extent.staged_rows().unwrap() - 2752) as u64 * (4096 + 128)
                    + buffered_extent.segment_rows().unwrap() as u64 * (16 + 8 * 8);
                assert_eq!(three.io - one.io, extra_io, "TP4 staged plane + wave tables");
                assert!(three.scratch + three.io < one.scratch + one.io + unshared, "TP4 shares slab + plane");
            } else {
                assert_eq!(one.scratch, three.scratch, "TP{world} non-merging buffering keeps scratch");
                assert_eq!(one.io, three.io, "TP{world} non-merging buffering keeps io");
            }
            assert_eq!(three.pinned_staging - one.pinned_staging, wave_pin, "TP{world}");
            // End to end (the planner/worker sum): device row maps once, pinned row
            // maps once per queued unit, as PartialEpilogue::load(capacity, units) allocates.
            let sum = |owner: cuteafd_core::OwnerBytes, units| cuteafd_core::expert_geometry::spark_owner_workspace_bytes(
                [cuteafd_core::expert_geometry::SparkOwnerWorkspace { scratch_bytes: owner.scratch, io_bytes: owner.io,
                    pinned_staging_bytes: owner.pinned_staging, buffered_units: units }]).unwrap();
            let maps = 2752 * 12;
            assert_eq!(sum(three, 3).pinned_bytes, 3 * (2752 * 64 + maps + wave_pin), "TP{world} pinned maps per unit");
            assert_eq!(sum(three, 3).device_bytes, three.scratch + three.io, "TP{world} device maps once");
            for capacity in CENSUS_CAPACITIES {
                let compiled = *cuteafd_core::Exl3RowPolicy::Nearest.capacities(capacity as usize)?.last().unwrap();
                let owner = muse_owner_bytes(world, extent(capacity, compiled))?;
                assert!(owner.scratch > u64::from(capacity) * 16);
            }
        }
        assert!(muse_owner_bytes(1, extent(64, 80)).is_err());
        assert!(muse_owner_bytes(9, extent(64, 80)).is_err());
        assert!(muse_owner_bytes(4, extent(64, 256)).is_err());
        Ok(())
    }

    #[test]
    fn muse_census_preserves_private_state_aliases_and_wire_decode() -> anyhow::Result<()> {
        let census: Vec<serde_json::Value> = serde_json::from_str(include_str!("../plan/layout/spark_slot_census.json"))?;
        for row in census.iter().filter(|row| row["family"] == "muse_spark" && row["format"] == "exl3") {
            let world = row["world"].as_u64().unwrap() as usize;
            let manifests = row["manifests"].as_array().unwrap();
            assert_eq!(manifests.len(), CENSUS_CAPACITIES.len());
            for (index, &capacity) in CENSUS_CAPACITIES.iter().enumerate() {
                assert_eq!(manifests[index]["capacity"], capacity);
                let capacities = cuteafd_core::Exl3RowPolicy::Nearest.capacities(capacity as usize)?;
                let compiled = *capacities.last().unwrap();
                let retained_index = CENSUS_CAPACITIES.iter().position(|&rows| rows == compiled).unwrap();
                let retained = cuteafd_loader_placement::serving_capacity::exl3_workspace_bytes(&manifests[..=retained_index], true,
                    Exl3Epilogue::PartialReplies)?;
                assert_eq!(muse_owner_bytes(world, extent(capacity, compiled))?.scratch,
                    retained + u64::from(capacity) * 12);
                let without_wire = cuteafd_loader_placement::serving_capacity::exl3_workspace_bytes(&manifests[..=retained_index], false,
                    Exl3Epilogue::PartialReplies)?;
                assert_eq!(retained - without_wire, u64::from(compiled) * 4096 * 2);
            }
        }
        Ok(())
    }

    #[test]
    fn exl3_merged_waves_charge_only_qualified_layouts() -> anyhow::Result<()> {
        use cuteafd_core::{ExecutionOwner, ExpertGeometry, OwnerExtent};
        let prefill = OwnerExtent { owner: ExecutionOwner::Prefill, capacity: 2752, compiled: 2752,
            staging_rows: 2752, buffered_units: 3 };
        let singleton = OwnerExtent { buffered_units: 1, ..prefill };
        let decode = OwnerExtent { owner: ExecutionOwner::Decode(0), capacity: 64, compiled: 80,
            staging_rows: 64, buffered_units: 1 };
        let rows: Vec<serde_json::Value> = serde_json::from_str(include_str!("../plan/layout/spark_slot_census.json"))?;

        for (family, geometry, noncompact_world, compact_world) in [
            ("glm5", ExpertGeometry::GLM5, 4usize, 6usize),
            ("glm5_flash", ExpertGeometry::GLM5_FLASH, 4, 3),
            ("deepseek_v4", ExpertGeometry::DEEPSEEK_V4_PRO, 4, 5),
            ("qwen4", ExpertGeometry::QWEN4, 1, 2),
            ("kimi_k3", ExpertGeometry::KIMI_K3, 6, 7),
            ("mistral_large4", ExpertGeometry::MISTRAL_LARGE4, 6, 5),
            ("step5", ExpertGeometry::STEP5, 4, 5),
            ("inkling2", ExpertGeometry::INKLING2, 6, 4),
            ("hy4_flash", ExpertGeometry::HY4_FLASH, 4, 5),
            ("hy4", ExpertGeometry::HY4, 4, 6),
        ] {
            let width = exl3_segment_width(geometry, noncompact_world)
                .with_context(|| format!("{family} TP{noncompact_world} should ship segments"))?;
            assert_eq!(width, geometry.intermediate / noncompact_world as u32);
            let compact_width = (geometry.intermediate / 128).div_ceil(compact_world as u32) * 128;
            let qualified = matches!(family, "glm5" | "hy4" | "inkling2" | "mistral_large4");
            assert_eq!(exl3_segment_width(geometry, compact_world), qualified.then_some(compact_width),
                "{family} TP{compact_world} compact qualification");
            let (dev, pin) = exl3_wave_bytes(geometry, width, prefill).unwrap();
            assert!(dev > 0 && pin == 2752 * 16, "{family}: positive merged-wave charge");
            assert_eq!(exl3_wave_bytes(geometry, width, singleton), Some((0, 0)));
            assert_eq!(exl3_wave_bytes(geometry, width, decode), Some((0, 0)));
            if matches!(family, "inkling2" | "hy4_flash") {
                let extra_io = (prefill.staged_rows().unwrap() - prefill.capacity) as u64 * exl3_staged_row_bytes(geometry)
                    + prefill.segment_rows().unwrap() as u64 * (16 + 8 * u64::from(geometry.topk));
                let nc_single = recorded_exl3_owner_bytes(&rows, family, geometry, width, noncompact_world, false, singleton)?;
                let nc_waves = recorded_exl3_owner_bytes(&rows, family, geometry, width, noncompact_world, false, prefill)?;
                assert_eq!(nc_waves.io - nc_single.io, extra_io);
                assert!(nc_waves.scratch + nc_waves.io < nc_single.scratch + nc_single.io + dev);
                assert_eq!(nc_waves.pinned_staging - nc_single.pinned_staging, pin);
                let c_single = recorded_exl3_owner_bytes(&rows, family, geometry, compact_width, compact_world, true, singleton)?;
                let c_waves = recorded_exl3_owner_bytes(&rows, family, geometry, compact_width, compact_world, true, prefill)?;
                if qualified {
                    let (c_dev, c_pin) = exl3_wave_bytes(geometry, compact_width, prefill).unwrap();
                    assert_eq!(c_waves.io - c_single.io, extra_io);
                    assert!(c_waves.scratch + c_waves.io < c_single.scratch + c_single.io + c_dev);
                    assert_eq!(c_waves.pinned_staging - c_single.pinned_staging, c_pin);
                } else {
                    assert_eq!(c_waves.scratch, c_single.scratch);
                    assert_eq!(c_waves.io, c_single.io);
                    assert_eq!(c_waves.pinned_staging, c_single.pinned_staging);
                }
            }
        }
        assert_eq!(exl3_segment_width(ExpertGeometry::GLM5, 3), None);
        assert_eq!(exl3_segment_width(ExpertGeometry::INKLING2, 5), None);
        for geometry in [ExpertGeometry::GLM5, ExpertGeometry::HY4] {
            assert_eq!(exl3_segment_width(geometry, 7), None, "unmeasured TP7 shares TP6 pitch");
            assert!(!exl3_has_segments(geometry, 512, Some(6), 6), "wrong pitch for TP6");
        }
        // ERNIE replies FP32 sums from BF16 ingress: only its qualified TP2
        // layout merges, staging BF16 rows (never the K32 wire).
        for world in 1..=8 {
            assert_eq!(exl3_segment_width(ExpertGeometry::ERNIE55_FLASH, world), (world == 2).then_some(1024),
                "ERNIE TP{world}");
        }
        assert!(!exl3_has_segments(ExpertGeometry::ERNIE55_FLASH, 1024, Some(2), 2), "compact FP32 layouts never merge");
        assert!(!exl3_has_segments(ExpertGeometry::ERNIE55_FLASH, 1024, None, 4), "qualification keys the world");
        let (dev, pin) = exl3_wave_bytes(ExpertGeometry::ERNIE55_FLASH, 1024, prefill).unwrap();
        let arena = cuteafd_core::spark_executions::Exl3SegmentGeometry::for_spark(2048, 1024, 10, 512)
            .layout(2752 * 2).unwrap().1 + cuteafd_core::spark_executions::Exl3SegmentGeometry::LUT_BYTES;
        assert_eq!((dev, pin), (arena + 2752 * 3 * 4096 + 2752 * 2 * (16 + 80), 2752 * 16));
        // Muse Spark replies per-expert partials: only its qualified TP4 layout
        // merges (core, then each member's own epilogue); Ergo never does.
        assert_eq!(exl3_segment_width(ExpertGeometry::MUSE_SPARK, 4), Some(1024));
        for world in [2, 3, 6, 8] {
            assert_eq!(exl3_segment_width(ExpertGeometry::MUSE_SPARK, world), None, "Muse TP{world}");
        }
        assert_eq!(exl3_segment_width(ExpertGeometry::ERGO, 4), None);
        // Qwen4 MoE Spark ranks use BF16 ingress with BF16 replies; none merge waves.
        for world in 1..=8 {
            assert_eq!(exl3_segment_width(ExpertGeometry::QWEN4_MOE, world), None, "Qwen4 MoE TP{world}");
        }
        Ok(())
    }

    /// The half-rate tier has no row-addressed program in any codebook, so its owners never charge merged waves
    /// on a layout where other tiers do.
    #[test]
    fn half_rate_exl3_packages_charge_no_merged_waves() -> anyhow::Result<()> {
        use cuteafd_core::{ExecutionOwner, ExpertGeometry, OwnerExtent};
        use cuteafd_loader_io::Exl3Codebook;
        use cuteafd_loader_placement::plan::fitq_prefill::Request;
        use cuteafd_loader_plan::plan::spark_executions::SparkBackend;
        use serde_json::json;
        for (tiers, segments) in [([25, 3], false), ([2, 3], true), ([3, 4], true), ([4, 6], true)] {
            assert_eq!(exl3_tiers_have_segments(&tiers), segments, "{tiers:?}");
        }
        let geometry = ExpertGeometry::DEEPSEEK_V41;
        assert_eq!(exl3_segment_width(geometry, 2), Some(1152), "the layout itself allows merged waves");
        let row = |tiers: [usize; 2]| json!({"family": "deepseek_v41", "format": "exl3", "codebook": "mul1", "width": 1152,
            "compact": false, "manifests": cuteafd_core::EXL3_CAPACITIES.map(|capacity| json!({"compute": [12, 1], "sms": 48,
                "capacity": capacity, "hidden": 5120, "intermediate": 1152, "experts": 384, "top_k": 6, "bits": tiers,
                "codebook": "mul1", "output_dtype": "bf16", "trellis_lut": {"bytes": 4096}, "buffers": {
                    "fc1": {"allocation": "fc1", "dtype": "f16", "bytes": 1 << 20, "zero_on_create": false}}}))});
        let waves = OwnerExtent { owner: ExecutionOwner::Prefill, capacity: 2752, compiled: 2752, staging_rows: 2752, buffered_units: 3 };
        let single = OwnerExtent { buffered_units: 1, ..waves };
        let bytes = |tiers: [usize; 2], extent| recorded_exl3_owner_bytes_for(&[row(tiers)], "deepseek_v41", geometry, 1152, 2,
            false, Some(Exl3Codebook::Mul1), Some(&tiers), Request::Exact, extent);
        assert_eq!(bytes([25, 3], waves)?, bytes([25, 3], single)?);
        // Requests arrive as FP8 K32 rows and the core reads BF16: capacities share one widest decoded plane.
        let retained_count = cuteafd_core::EXL3_CAPACITIES.into_iter().filter(|&capacity| capacity <= 2752).count() as u64;
        assert_eq!(bytes([25, 3], single)?.scratch, (1 << 20) + retained_count * 4096 + 2752 * 10_240);
        assert_eq!(bytes([25, 3], single)?.io, 2752 * (5280 + 6 * 8));
        assert!(bytes([3, 4], waves)?.io > bytes([3, 4], single)?.io);
        // Another package's manifests are refused, and no calibrated number stands in for a missing one.
        let error = recorded_exl3_owner_bytes_for(&[row([3, 4])], "deepseek_v41", geometry, 1152, 2, false,
            Some(Exl3Codebook::Mul1), Some(&[25, 3]), Request::Exact, single).unwrap_err().to_string();
        assert!(error.contains("invalid DeepSeek V4.1 SM121 EXL3 manifest for width1152/m1"), "{error}");
        // A compact package names its seven descriptor rows; neither kind stands in for the other.
        for (compact, descriptor_rows, valid) in [(false, 3, true), (false, 7, false), (true, 7, true), (true, 3, false)] {
            let mut row = row([25, 3]);
            row["compact"] = compact.into();
            for manifest in row["manifests"].as_array_mut().unwrap() { manifest["descriptor_rows"] = descriptor_rows.into(); }
            let owner = recorded_exl3_owner_bytes_for(&[row], "deepseek_v41", geometry, 1152, 2, compact,
                Some(Exl3Codebook::Mul1), Some(&[25, 3]), Request::Exact, single);
            assert_eq!(owner.is_ok(), valid, "compact {compact}, {descriptor_rows} rows: {owner:?}");
        }
        // The owner holds every plane of the separate intake charge, which therefore goes, with the old allowance.
        let working = SparkWorkingSet { spark_layers: vec![0], spark_ranks: 2, prefill_lanes: 1, ..Default::default() };
        let mut device = DeviceLayout { kind: DeviceKind::Spark, index: 0, capacity_bytes: 121 * GIB, worker_budget_bytes: 108 * GIB,
            items: vec![], kv_tokens: 0 };
        cuteafd_loader_plan::plan::layout::charge_spark_io(&mut device, &working, geometry, 2752, false,
            cuteafd_loader_plan::plan::layout::spark_ring_geometry(1), 2 * GIB)?;
        let find = |device: &DeviceLayout, group: &str| device.items.iter().find(|item| item.group == group).map(|item| item.bytes);
        let intake = find(&device, "expert intake").unwrap();
        assert!(intake <= bytes([25, 3], single)?.io + 2752 * 10_240, "{intake}");
        let (exchange, rings) = (find(&device, "host expert exchange"), find(&device, "rdma rings"));
        let policy = cuteafd_core::Exl3RowPolicy::for_geometry(geometry);
        let compiled_capacity = *policy.capacities(64)?.last().unwrap();
        let executions = cuteafd_core::SparkExecutions {
            decode: vec![cuteafd_core::DecodeExecution { capacity: 64, compiled_capacity }],
            prefill: cuteafd_core::PrefillExecution { capacity: 2752, compiled_capacity: 2752, unit_rows: 2752, buffered_units: 3 } };
        charge_package_owners(&mut device, &executions, |extent| bytes([25, 3], extent))?;
        let total = executions.workspace_bytes(|extent| bytes([25, 3], extent))?.unwrap();
        assert_eq!((find(&device, "expert waves"), find(&device, "expert intake")), (None, None));
        assert_eq!(find(&device, "execution owners"), Some(total.device_bytes), "no credit for a charge that is gone");
        assert_eq!((find(&device, "host expert exchange"), find(&device, "rdma rings")), (exchange, rings));
        let exl3 = SparkBackend::Exl3(policy);
        for (family, backend, sized) in [("deepseek_v41", exl3, true), ("deepseek_v41", SparkBackend::V41, false),
            ("deepseek_v4", exl3, false), ("glm5_flash", exl3, false), ("muse_spark", exl3, false), ("mistral_large4", exl3, false)] {
            assert_eq!(sized_from_package(family, backend), sized, "{family} {backend:?}");
            assert_eq!(owners_hold_intake(family, backend), sized, "{family} {backend:?}");
        }
        // Sized from their package as well, but their separate rows have not been checked against the worker.
        for family in ["qwen4_moe", "ernie55_flash", "ling3", "hy4_flash"] {
            assert!(sized_from_package(family, exl3) && !owners_hold_intake(family, exl3), "{family}");
        }
        let error = exl3_owner_bytes("deepseek_v41", geometry, single, None).unwrap_err().to_string();
        assert!(error.contains("no calibrated Spark EXL3 scratch for deepseek_v41"), "{error}");
        Ok(())
    }

    /// V4.1's MUL1 Spark package (#898): `auto` stays at 16 bits even where the census row lists int8 programs,
    /// `int8` prices them and is refused without them, and only the form the engine runs is accepted.
    #[test]
    fn v41_spark_int8_prefill_is_priced_from_its_own_programs_or_refused() -> anyhow::Result<()> {
        use cuteafd_core::{ExecutionOwner, ExpertGeometry, OwnerExtent};
        use cuteafd_loader_io::Exl3Codebook;
        use cuteafd_loader_placement::plan::fitq_prefill::{Policy, Request};
        use serde_json::json;
        let geometry = ExpertGeometry::DEEPSEEK_V41;
        let manifests = |width: u32, compact: bool, int8: bool| cuteafd_core::EXL3_CAPACITIES.into_iter()
            .filter(|&capacity| !int8 || capacity > 128).map(|capacity| {
                let mut manifest = json!({"compute": [12, 1], "sms": 48, "capacity": capacity, "hidden": 5120,
                    "intermediate": width, "experts": 384, "top_k": 6, "bits": [25, 3], "codebook": "mul1",
                    "output_dtype": "bf16", "descriptor_rows": if compact { 7 } else { 3 }, "trellis_lut": {"bytes": 4096},
                    "buffers": {"fc1": {"allocation": "fc1", "dtype": "f16", "zero_on_create": false,
                        "bytes": capacity * if int8 { 1024 } else { 2048 }}}});
                if int8 { manifest["activations"] = "a8".into(); manifest["a8_form"] = "fc2_rows".into(); }
                manifest
            }).collect::<Vec<_>>();
        let row = |width: u32, compact: bool, int8: bool| {
            let mut row = json!({"family": "deepseek_v41", "format": "exl3", "codebook": "mul1", "width": width,
                "compact": compact, "manifests": manifests(width, compact, false)});
            if int8 { row["a8_manifests"] = manifests(width, compact, true).into(); }
            row
        };
        let extent = |owner, capacity| OwnerExtent { owner, capacity, compiled: capacity, staging_rows: capacity, buffered_units: 1 };
        let (prefill, decode) = (extent(ExecutionOwner::Prefill, 2752), extent(ExecutionOwner::Decode(0), 128));
        let owner = |row: &serde_json::Value, request, extent| recorded_exl3_owner(std::slice::from_ref(row), "deepseek_v41",
            geometry, 1152, 2, false, Some(Exl3Codebook::Mul1), Some(&[25, 3]), request, extent);
        let (plain, int8) = (row(1152, false, false), row(1152, false, true));
        let exact = owner(&plain, Request::Auto, prefill)?;
        assert_eq!(exact.1, Policy::Exact);
        // `auto` on a launch with Sparks.
        assert_eq!(owner(&int8, Request::Auto.for_v41_sparks(2)?, prefill)?, exact);
        let asked = owner(&int8, Request::Int8, prefill)?;
        assert_eq!(asked.1, Policy::Int8);
        // The scratch is shared at the widest program: half of it here.
        assert_eq!(exact.0.scratch - asked.0.scratch, 2752 * 1024);
        assert_eq!(asked.0.io, exact.0.io);
        assert_eq!(owner(&int8, Request::Int8, decode)?.0, owner(&int8, Request::Exact, decode)?.0, "decode stays at 16 bits");
        // Rows without int8 programs, which the uneven compact layouts of 4 Sparks never have.
        let error = format!("{:#}", owner(&plain, Request::Int8, prefill).unwrap_err());
        assert!(error.contains("EXL3_PREFILL=int8 needs int8 prefill programs"), "{error}");
        let error = format!("{:#}", recorded_exl3_owner(&[row(640, true, false)], "deepseek_v41", geometry, 640, 4, true,
            Some(Exl3Codebook::Mul1), Some(&[25, 3]), Request::Int8, prefill).unwrap_err());
        assert!(error.contains("EXL3_PREFILL=int8 needs int8 prefill programs"), "{error}");
        // A mislabelled program, or one of a form the engine does not run.
        for (key, value, refusal) in [("activations", json!("a16"), "differ from expected a8"), ("a8_form", json!("fused"), "fc2_rows only"),
            ("a8_form", json!(null), "names none")] {
            let mut bad = int8.clone();
            for manifest in bad["a8_manifests"].as_array_mut().unwrap() { manifest[key] = value.clone(); }
            let error = format!("{:#}", owner(&bad, Request::Int8, prefill).unwrap_err());
            assert!(error.contains(refusal), "{key}={value}: {error}");
        }
        Ok(())
    }

    /// The census decides which Spark counts can run int8 prefill of V4.1's experts, and the refusal names the same.
    #[test]
    fn v41_int8_spark_counts_are_those_whose_every_slice_has_programs() -> anyhow::Result<()> {
        use cuteafd_core::tp_units::UnitRule;
        for world in 2..=8 {
            let recipe = cuteafd_loader_placement::plan::experts_core::spark_recipe("v41:exl3-k2p53-mul1", 2304, world)?;
            let compact = recipe.rule == UnitRule::Rotated;
            let able = recipe.stored_widths.iter().all(|width| {
                let row = exl3_census().iter().find(|row| row["family"] == "deepseek_v41" && row["format"] == "exl3"
                    && row["width"] == *width && row["compact"] == compact).unwrap_or_else(|| panic!("{world} Sparks: no row {width}"));
                row.get("a8_manifests").is_some()
            });
            assert_eq!(able, cuteafd_loader_placement::plan::fitq_prefill::V41_INT8_SPARKS.contains(&world), "{world} Sparks");
        }
        Ok(())
    }

    #[test]
    fn qwen4_moe_shared_catalog_owner_bytes_matches_live_gb10_ostrich_and_selects_codebook_and_a8() -> anyhow::Result<()> {
        use crate::plan::testing;
        use cuteafd_loader_io::Exl3Codebook;
        use cuteafd_loader_placement::{plan::checkpoint::CheckpointView, plan::checkpoint::CoreView, plan::fitq_prefill::{Policy, Request}};
        use cuteafd_core::{ExecutionOwner, ExpertGeometry, OwnerExtent};
        // Live GB10 #614 ostrich.log (MCG K4, TP2 width 256, 3 x 2752 prefill, 64 decode):
        // decode scratch=12_874_412 + io=266_240; prefill scratch=164_866_116 + io=11_448_320;
        // total device=189_455_088, pinned=4_096 + 528_384 = 532_480.
        let decode = OwnerExtent { owner: ExecutionOwner::Decode(0), capacity: 64, compiled: 80,
            staging_rows: 64, buffered_units: 1 };
        let prefill = OwnerExtent { owner: ExecutionOwner::Prefill, capacity: 2752, compiled: 2752,
            staging_rows: 2752, buffered_units: 3 };
        let rows = exl3_census();
        let geom = ExpertGeometry::QWEN4_MOE;

        // Shared `recorded_exl3_owner_bytes` without a codebook fails closed on codebook-keyed families.
        assert!(recorded_exl3_owner_bytes(rows, "qwen4_moe", geom, 256, 2, false, prefill).is_err());

        let dec_b = recorded_exl3_owner_bytes_for(rows, "qwen4_moe", geom, 256, 2, false,
            Some(Exl3Codebook::Mcg), Some(&[4, 5]), Request::Exact, decode)?;
        let pref_b = recorded_exl3_owner_bytes_for(rows, "qwen4_moe", geom, 256, 2, false,
            Some(Exl3Codebook::Mcg), Some(&[4, 5]), Request::Exact, prefill)?;
        assert_eq!((dec_b.scratch, dec_b.io, dec_b.pinned_staging), (12_874_412, 266_240, 4_096));
        assert_eq!((pref_b.scratch, pref_b.io, pref_b.pinned_staging), (164_866_116, 11_448_320, 176_128));
        assert_eq!(dec_b.scratch + dec_b.io + pref_b.scratch + pref_b.io, 189_455_088);
        assert_eq!(dec_b.pinned_staging + 3 * pref_b.pinned_staging, 532_480);

        // Shared `catalog_owner_bytes` and `catalog_owner_bytes_with` resolve the exact codebook row,
        // BF16 ingress and A16 workspace for MCG and MUL1.
        let expected_io_2752 = 2752u64 * (2 * 2048 + 8 * 8);
        let expected_io_64 = 64u64 * (2 * 2048 + 8 * 8);
        for codebook in ["mcg", "mul1"] {
            let snap = tempfile::tempdir()?;
            testing::write_qwen4_moe_mc_snapshot(snap.path(), codebook, 4);
            let catalog = crate::read_expert_catalog_view(&CheckpointView::select(snap.path(), CoreView::Original)?)?;
            for (world, exact_scratch) in [(1usize, 198_682_692u64), (2, 164_866_116), (4, 147_957_828)] {
                let working = SparkWorkingSet { rtx_layers: vec![], spark_layers: vec![0],
                    spark_ranks: world, prefill_lanes: 1 };
                let default_pref = catalog_owner_bytes(&catalog, "qwen4_moe", &working, 0, prefill)?;
                assert_eq!((default_pref.scratch, default_pref.io), (exact_scratch, expected_io_2752),
                    "{codebook} TP{world} default");
                let (exact_pref, _) = catalog_owner_bytes_with(&catalog, "qwen4_moe", &working, 0, prefill,
                    Request::Exact, None)?;
                assert_eq!((exact_pref.scratch, exact_pref.io), (exact_scratch, expected_io_2752),
                    "{codebook} TP{world} exact");
                // Decode stays A16 under both policies with BF16 ingress I/O.
                let dec_default = catalog_owner_bytes(&catalog, "qwen4_moe", &working, 0, decode)?;
                let (dec_exact, _) = catalog_owner_bytes_with(&catalog, "qwen4_moe", &working, 0, decode,
                    Request::Exact, None)?;
                assert_eq!(dec_default, dec_exact, "{codebook} TP{world} decode");
                assert_eq!(dec_default.io, expected_io_64, "{codebook} TP{world} decode BF16 io");
            }
        }
        // [4, 1046] recorded BF16-ingress owners, summing the retained LUTs,
        // private buffers and per-name shared maxima from spark_slot_census.json.
        for (world, decode_bytes, auto_bytes, exact_bytes) in [
            (1, 13_857_452, 54_186_804, 198_722_628),
            (2, 12_874_412, 47_149_876, 164_971_076),
            (4, 12_382_892, 43_807_540, 148_344_900),
        ] {
            for (extent, policy, scratch, io, pinned) in [
                (decode, Request::Exact, decode_bytes, expected_io_64, 4_096),
                (prefill, Request::Auto, auto_bytes, expected_io_2752, 176_128),
                (prefill, Request::Exact, exact_bytes, expected_io_2752, 176_128),
            ] {
                let price = recorded_exl3_owner_bytes_for(rows, "qwen4_moe", geom, 512 / world as u32,
                    world, false, Some(Exl3Codebook::FitqF32), Some(&[4, 1046]), policy, extent)?;
                assert_eq!((price.scratch, price.io, price.pinned_staging), (scratch, io, pinned),
                    "FITQ TP{world} {policy:?} m{}", extent.compiled);
            }
        }
        // Missing or retired FITQ tiers and MCG/MUL1 K2/K3 all fail closed.
        assert!(recorded_exl3_owner_bytes_for(rows, "qwen4_moe", geom, 256, 2, false,
            Some(Exl3Codebook::FitqF32), None, Request::Auto, prefill).is_err());
        assert!(recorded_exl3_owner_bytes_for(rows, "qwen4_moe", geom, 256, 2, false,
            Some(Exl3Codebook::FitqF32), Some(&[25, 3]), Request::Exact, prefill).is_err());
        assert!(recorded_exl3_owner_bytes_for(rows, "qwen4_moe", geom, 256, 2, false,
            Some(Exl3Codebook::Mcg), Some(&[2, 3]), Request::Exact, prefill).is_err());
        assert!(recorded_exl3_owner_bytes_for(rows, "qwen4_moe", geom, 256, 2, false,
            Some(Exl3Codebook::Mul1), Some(&[2, 3]), Request::Exact, prefill).is_err());
        Ok(())
    }

    #[test]
    fn exl3_resident_tracks_selected_layers_across_recharges() -> anyhow::Result<()> {
        use cuteafd_loader_plan::plan::spark_executions::admit_family;
        for family in ["deepseek_v4", "mistral_large4"] {
            let dir = tempfile::tempdir()?;
            if family == "deepseek_v4" {
                cuteafd_loader_deepseek::plan::testing::write_v4_pro_exl3_snapshot(dir.path());
            } else {
                cuteafd_loader_placement::plan::testing::write_mistral_large4_snapshot(dir.path(), None, true);
            }
            let input = crate::plan::open(dir.path())?;
            let catalog = input.expert_catalog()?;
            let shape = catalog.routed_experts();
            let first = shape.first_layer;
            let last = shape.layers - 1;
            let exec = admit_family(family, &cuteafd_core::EXL3_CAPACITIES, Some(64), 64, 1)?;
            let mut working = SparkWorkingSet { spark_ranks: 5, prefill_lanes: 1, ..Default::default() };
            let mut device = DeviceLayout { kind: DeviceKind::Spark, index: 4,
                capacity_bytes: 121 * GIB, worker_budget_bytes: 108 * GIB, kv_tokens: 0,
                items: vec![Item::new(Category::Experts, "routed_expert", "", 0, Basis::Formula)] };
            let charge = |device: &mut DeviceLayout, working: &SparkWorkingSet|
                charge_installed_executions(device, &input, working, family, &exec, &LayoutOptions::default());
            let arena = |layer| -> anyhow::Result<u64> {
                let plan = catalog.exl3_spark_residency(cuteafd_loader_placement::V41Exl3Layer::Backbone(layer), 5, 4)?;
                Ok(plan.device_arena_layout()?.1 as u64)
            };
            let both = arena(first)? + arena(last)?;
            for (layers, expected) in [(vec![first, last], both), (vec![last], arena(last)?), (vec![first, last], both)] {
                working.spark_layers = layers;
                charge(&mut device, &working)?;
                let mut peaks = [0u64; 3];
                for &layer in &working.spark_layers {
                    for (peak, size) in peaks.iter_mut().zip(catalog.exl3_spark_mount_bytes(layer, 5, 4)?) {
                        *peak = (*peak).max(size);
                    }
                }
                let serving = device.items.iter().filter(|i| matches!(i.group.as_str(),
                    "execution owners" | "execution staging")).map(|i| i.bytes).sum::<u64>();
                let excess = peaks.iter().sum::<u64>().saturating_sub(serving);
                let charged = device.items.iter().filter(|i| i.group == "EXL3 mount staging above serve")
                    .map(|i| i.bytes).collect::<Vec<_>>();
                assert_eq!(charged, if excess == 0 { vec![] } else { vec![excess] });
                assert_eq!(device.items[0].bytes, expected);
                assert_eq!(device.items[0].basis, Basis::Exact);
                assert_eq!(device.items.iter().filter(|i| i.group == "routed_expert").count(), 1);
            }
            for layers in [vec![first, first], vec![last, first], vec![first, shape.layers]] {
                working.spark_layers = layers;
                assert!(charge(&mut device, &working).is_err());
                assert_eq!(device.items[0].bytes, both);
            }
            working.spark_layers = vec![last];
            device.items.push(device.items[0].clone());
            assert!(charge(&mut device, &working).unwrap_err().to_string().contains("duplicate Spark expert"));
            device.items.clear();
            assert!(charge(&mut device, &working).unwrap_err().to_string().contains("missing Spark expert"));
        }
        Ok(())
    }

    #[test]
    fn v4_pro_and_ml4_exl3_drop_duplicate_intake_while_preserving_waves_and_controls() -> anyhow::Result<()> {
        use cuteafd_core::{ExpertGeometry, SparkEndpoint, SparkIngress};
        use cuteafd_loader_plan::plan::layout::{charge_spark_io, charge_spark_links, configured_spark_rings, spark_ring_geometry, LayoutOptions};
        use cuteafd_loader_plan::plan::spark_executions::{admit_family, SparkBackend};
        use cuteafd_loader_plan::plan::{ExpertPlacement, MediaMode, PlanOptions};

        let sum = |device: &DeviceLayout, group: &str| device.items.iter()
            .filter(|i| i.group == group).map(|i| i.bytes).sum::<u64>();
        let rings = configured_spark_rings()?;

        // 1. DeepSeek V4 Pro EXL3: owners already hold K32 input, routes, and Sum BF16 output.
        let v4_exl3 = tempfile::tempdir()?;
        cuteafd_loader_deepseek::plan::testing::write_v4_pro_exl3_snapshot(v4_exl3.path());
        let v4_input = crate::plan::open(v4_exl3.path())?;
        let v4_geom = ExpertGeometry::DEEPSEEK_V4_PRO;
        let v4_row = 7168 + 7168 / 32 + 6 * 8 + 7168 * 2;
        assert_eq!(2752 * v4_row, 59_927_552);
        for world in [4usize, 5, 6, 7, 8] {
            let working = SparkWorkingSet { spark_layers: vec![1], spark_ranks: world,
                prefill_lanes: 1, ..Default::default() };
            let rank = world - 1;
            for (unit, waves, decode) in [(2752u32, 3u64, 64u32), (2752, 3, 128), (4096, 1, 64), (64, 1, 64), (64, 1, 128)] {
                let executions = admit_family("deepseek_v4", &cuteafd_core::EXL3_CAPACITIES, Some(decode), u64::from(unit), waves)?;
                let owner_fn = owner_bytes(&v4_input, &working, "deepseek_v4", rank)?;
                let total = executions.workspace_bytes(&owner_fn)?.unwrap();
                let prefill = owner_fn(executions.owners().last().unwrap())?;
                for bf16 in [false, true] {
                    let mut device = DeviceLayout { kind: DeviceKind::Spark, index: rank as u32,
                        capacity_bytes: 121 * GIB, worker_budget_bytes: 108 * GIB, items: vec![], kv_tokens: 0 };
                    charge_spark_io(&mut device, &working, v4_geom, unit, bf16, spark_ring_geometry(1),
                        (35 * GIB / 100) * u64::from(unit) / 4096)?;
                    let intake = sum(&device, "expert intake");
                    let residual = sum(&device, "expert waves");
                    let exchange = sum(&device, "host expert exchange");
                    let indices = sum(&device, "expert row indices");
                    let rdma = sum(&device, "rdma rings");
                    assert!(residual > 0);
                    if !bf16 { assert_eq!(intake, u64::from(unit) * v4_row); }
                    let covered = u64::from(executions.capacity()) * v4_row;
                    let expect_intake = if intake > covered { intake } else { 0 };
                    for _ in 0..2 {
                        charge_executions(&mut device, &v4_input, &working, "deepseek_v4", &executions)?;
                        assert_eq!(sum(&device, "expert intake"), expect_intake,
                            "v4p TP{world} {unit}x{waves}/d{decode} bf16={bf16}");
                        assert_eq!(sum(&device, "expert waves"), residual);
                        assert_eq!(sum(&device, "execution owners"),
                            total.device_bytes - residual.min(prefill.scratch + prefill.io));
                        assert_eq!(sum(&device, "execution staging"), total.pinned_bytes);
                        assert!(sum(&device, "expert waves") + sum(&device, "execution owners") >= total.device_bytes);
                        assert!(total.device_bytes >= u64::from(unit) * v4_row);
                        assert_eq!((sum(&device, "host expert exchange"), sum(&device, "expert row indices"),
                            sum(&device, "rdma rings")), (exchange, indices, rdma));
                        assert!(device.items.iter().all(|i| i.group != "other"));
                    }
                }
            }
        }

        // 2. Negative control: DeepSeek V4 Pro MXFP4 (SparkBackend::Native) retains expert intake.
        let v4_mxfp4 = tempfile::tempdir()?;
        cuteafd_loader_deepseek::plan::testing::write_v4_pro_mxfp4_snapshot(v4_mxfp4.path());
        let mxfp4_input = crate::plan::open(v4_mxfp4.path())?;
        let mxfp4_working = SparkWorkingSet { spark_layers: vec![1], spark_ranks: 6, prefill_lanes: 1, ..Default::default() };
        let mxfp4_exec = admit_family("deepseek_v4", &SparkBackend::Native.exports(), Some(64), 2752, 3)?;
        let mut mxfp4_dev = DeviceLayout { kind: DeviceKind::Spark, index: 0,
            capacity_bytes: 121 * GIB, worker_budget_bytes: 108 * GIB, items: vec![], kv_tokens: 0 };
        charge_spark_io(&mut mxfp4_dev, &mxfp4_working, v4_geom, 2752, false, spark_ring_geometry(1),
            (35 * GIB / 100) * 2752 / 4096)?;
        assert_eq!(sum(&mxfp4_dev, "expert intake"), 59_927_552);
        charge_executions(&mut mxfp4_dev, &mxfp4_input, &mxfp4_working, "deepseek_v4", &mxfp4_exec)?;
        assert_eq!(sum(&mxfp4_dev, "expert intake"), 59_927_552);

        // 3. Mistral Large 4 EXL3: census owners match worker byte-for-byte and hold K32 input, routes, and Sum output.
        let ml4_exl3 = tempfile::tempdir()?;
        cuteafd_loader_placement::plan::testing::write_mistral_large4_snapshot(ml4_exl3.path(), None, true);
        let ml4_input = crate::plan::open(ml4_exl3.path())?;
        let ml4_geom = ExpertGeometry::MISTRAL_LARGE4;
        let ml4_row = 6144 + 6144 / 32 + 4 * 8 + 6144 * 2;
        assert_eq!(2752 * ml4_row, 51_341_312);
        for world in 5..=8usize {
            let working = SparkWorkingSet { spark_layers: vec![1], spark_ranks: world,
                prefill_lanes: 1, ..Default::default() };
            let rank = world - 1;
            for (unit, waves, decode) in [(2752u32, 3u64, 64u32), (2752, 3, 128), (4096, 1, 64), (64, 1, 64), (64, 1, 128)] {
                let executions = admit_family("mistral_large4", &cuteafd_core::EXL3_CAPACITIES, Some(decode), u64::from(unit), waves)?;
                let total = executions.workspace_bytes(|ext| ml4_owner_bytes(world, ext))?.unwrap();
                let prefill = ml4_owner_bytes(world, executions.owners().last().unwrap())?;
                for ingress in [SparkIngress::Fp8K32, SparkIngress::Bf16] {
                    let links = [decode, unit].map(|capacity| SparkEndpoint {
                        capacity, ingress, ring_depth: None, partial_reply_bytes: None,
                    });
                    let mut device = DeviceLayout { kind: DeviceKind::Spark, index: rank as u32,
                        capacity_bytes: 121 * GIB, worker_budget_bytes: 108 * GIB, items: vec![], kv_tokens: 0 };
                    charge_spark_links(&mut device, &working, ml4_geom, unit, &links, rings,
                        (190 * GIB / 100) * u64::from(unit) / 4096)?;
                    let intake = sum(&device, "expert intake");
                    let residual = sum(&device, "expert waves");
                    let exchange = sum(&device, "host expert exchange");
                    let indices = sum(&device, "expert row indices");
                    let rdma = sum(&device, "rdma rings");
                    let prefixes = sum(&device, "endpoint response prefixes");
                    assert!(residual > 0);
                    if ingress == SparkIngress::Fp8K32 {
                        assert_eq!(intake, u64::from(unit.max(decode)) * ml4_row);
                    }
                    let covered = u64::from(executions.capacity()) * ml4_row;
                    let expect_intake = if intake > covered { intake } else { 0 };
                    for _ in 0..2 {
                        charge_executions(&mut device, &ml4_input, &working, "mistral_large4", &executions)?;
                        assert_eq!(sum(&device, "expert intake"), expect_intake,
                            "ml4 TP{world} {unit}x{waves}/d{decode} {ingress:?}");
                        assert_eq!(sum(&device, "expert waves"), residual);
                        assert_eq!(sum(&device, "execution owners"),
                            total.device_bytes - residual.min(prefill.scratch + prefill.io));
                        assert_eq!(sum(&device, "execution staging"), total.pinned_bytes);
                        assert!(sum(&device, "expert waves") + sum(&device, "execution owners") >= total.device_bytes);
                        assert!(total.device_bytes >= u64::from(unit.max(decode)) * ml4_row);
                        assert_eq!((sum(&device, "host expert exchange"), sum(&device, "expert row indices"),
                            sum(&device, "rdma rings"), sum(&device, "endpoint response prefixes")),
                            (exchange, indices, rdma, prefixes));
                        assert!(device.items.iter().all(|i| i.group != "other"));
                    }
                }
            }
        }

        // 4. Fail-closed negative controls: ML4 unsupported world and ML4 FP8 never drop intake on error.
        let ml4_fp8 = tempfile::tempdir()?;
        cuteafd_loader_placement::plan::testing::write_mistral_large4_snapshot(ml4_fp8.path(), None, false);
        let ml4_fp8_input = crate::plan::open(ml4_fp8.path())?;
        for (input, world, backend) in [(&ml4_input, 4usize, SparkBackend::Exl3(cuteafd_core::Exl3RowPolicy::Nearest)),
            (&ml4_fp8_input, 6usize, SparkBackend::Fp8)] {
            let working = SparkWorkingSet { spark_layers: vec![1], spark_ranks: world, prefill_lanes: 1, ..Default::default() };
            let exec = admit_family("mistral_large4", &backend.exports(), Some(64), 2752, 3)?;
            let links = [64, 2752].map(|capacity| SparkEndpoint {
                capacity, ingress: SparkIngress::Fp8K32, ring_depth: None, partial_reply_bytes: None,
            });
            let mut device = DeviceLayout { kind: DeviceKind::Spark, index: 0,
                capacity_bytes: 121 * GIB, worker_budget_bytes: 108 * GIB, items: vec![], kv_tokens: 0 };
            charge_spark_links(&mut device, &working, ml4_geom, 2752, &links, rings,
                (190 * GIB / 100) * 2752 / 4096)?;
            assert_eq!(sum(&device, "expert intake"), 51_341_312);
            assert!(charge_executions(&mut device, input, &working, "mistral_large4", &exec).is_err());
            assert_eq!(sum(&device, "expert intake"), 51_341_312);
        }

        // 5. End-to-end plan() check on V4 Pro EXL3 TP6 confirms no expert intake, retained expert waves, and no "other".
        let report = crate::plan::plan(v4_exl3.path(), &PlanOptions {
            placement: ExpertPlacement::Sparks { ranks: 6 },
            vision: MediaMode::Off,
            audio: MediaMode::Off,
            layout: Some(LayoutOptions {
                host_memory: Some(cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram),
                host_cache_bytes: Some(0),
                rtx_bytes: vec![cuteafd_loader_placement::placement::inventory::PRO_TOTAL_BYTES],
                spark_rank_bytes: vec![121 * GIB; 6],
                pool_tokens: Some(262_144),
                context_tokens: 262_144,
                prefill_rows: 2752,
                prefill_waves: 3,
                ..Default::default()
            }),
            ..Default::default()
        })?;
        assert!(report.executable(), "{:?}", report.hints);
        let layout = report.memory_layout.as_ref().unwrap();
        let sparks: Vec<_> = layout.devices.iter().filter(|d| d.kind == DeviceKind::Spark).collect();
        assert_eq!(sparks.len(), 6);
        for spark in sparks {
            assert_eq!(sum(spark, "expert intake"), 0, "{}", spark.name());
            assert!(sum(spark, "expert waves") > 0, "{}", spark.name());
            assert!(sum(spark, "execution owners") > 0, "{}", spark.name());
            assert!(sum(spark, "execution staging") > 0, "{}", spark.name());
            assert!(spark.items.iter().all(|i| i.group != "other"), "{}", spark.name());
        }
        Ok(())
    }

}
