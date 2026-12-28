use super::*;
use super::super::execution::Exl3Schedule;

#[test]
fn exl3_worker_checks_the_selected_response_destination() -> Result<()> {
    let host_bytes = 2752 * 4096 * 2;
    // Muse returns eight per-expert BF16 rows rather than a compact reduced row.
    let partial_bytes = 512 * 8 * 4096 * 2;
    assert!(partial_bytes > host_bytes);
    let slot_bytes = EXPERT_PROTOCOL_V2_RESPONSE_HEADER_LEN + partial_bytes;
    let payload_bytes = slot_bytes - EXPERT_PROTOCOL_V2_RESPONSE_HEADER_LEN;
    Exl3Worker::validate_output_capacity(partial_bytes, host_bytes, Some(payload_bytes))?;
    assert!(Exl3Worker::validate_output_capacity(partial_bytes, host_bytes, Some(payload_bytes - 1)).is_err());
    assert!(Exl3Worker::validate_output_capacity(partial_bytes, host_bytes, None).is_err());
    // A large host fallback cannot make an undersized mapped destination safe.
    assert!(Exl3Worker::validate_output_capacity(partial_bytes, partial_bytes, Some(payload_bytes - 1)).is_err());
    Exl3Worker::validate_output_capacity(host_bytes, host_bytes, None)?;
    Exl3Worker::validate_output_capacity(host_bytes, 0, Some(host_bytes))?;
    Ok(())
}

#[test]
fn exl3_worker_rank_bounds_include_tp1() -> Result<()> {
    for world in 1..=8 {
        for rank in 0..world {
            Exl3Worker::validate_rank(world, rank)?;
        }
        assert!(Exl3Worker::validate_rank(world, world).is_err());
    }
    for world in [0, 9] {
        assert!(Exl3Worker::validate_rank(world, 0).is_err());
    }
    Ok(())
}

fn sparse_layout(layer: cuteafd_loader_placement::V41Exl3Layer) -> cuteafd_loader_placement::V41Exl3Residency {
    cuteafd_loader_placement::V41Exl3Residency {
        layer, world: 4, rank: 3, ep_groups: 1, ep_rank: 0, codebook: cuteafd_loader_io::Exl3Codebook::Mcg, ergo_unit_major:false, ergo_spark_grouped:false, fitq2_abi:Default::default(),
        partial_residency: false, resident_bitset: None,
        ling_slice: None, intermediate_start: 1536, experts: 256, intermediate: 512, tiers: vec![4],
        projection_counts: vec![[256; 3]], unit_map: None, buffers: vec![], loads: vec![],
    }
}

#[test]
fn exl3_worker_sparse_owner_ids_preserve_absolute_request_mapping() -> Result<()> {
    use cuteafd_loader_placement::V41Exl3Layer::Backbone;
    let layouts = [sparse_layout(Backbone(13)), sparse_layout(Backbone(15))];
    let ids = Exl3Worker::resident_layers(&layouts)?;
    assert_eq!(ids, [13, 15]);
    Exl3Worker::validate_layer(&ids, 0, 13)?;
    Exl3Worker::validate_layer(&ids, 1, 15)?;
    for (index, requested) in [(0, 14), (1, 14), (1, 13), (2, 15)] {
        assert!(Exl3Worker::validate_layer(&ids, index, requested).is_err());
    }
    Ok(())
}

#[test]
fn exl3_worker_sparse_owners_reject_invalid_ids_and_geometry() {
    use cuteafd_loader_placement::{V41Exl3Layer::Backbone, V41Exl3Layer::Dspark};
    assert!(Exl3Worker::resident_layers(std::iter::empty()).is_err());
    for layers in [[Backbone(13), Backbone(13)], [Backbone(15), Backbone(13)],
        [Backbone(13), Dspark(0)]] {
        assert!(Exl3Worker::resident_layers(&layers.map(sparse_layout)).is_err());
    }
    for change in 0..6 {
        let mut layouts = [sparse_layout(Backbone(13)), sparse_layout(Backbone(15))];
        let second = &mut layouts[1];
        match change {
            0 => second.rank = 2,
            1 => second.world = 6,
            2 => second.intermediate_start = 1024,
            3 => second.intermediate = 384,
            4 => second.experts = 128,
            _ => second.tiers = vec![3, 4],
        }
        assert!(Exl3Worker::resident_layers(&layouts).is_err());
    }
}

/// #1053 (a3): slot-ABI layers keep their own codes on one worker (one class binary binds each
/// layer's slots); a worker never mixes slot and paired layers.
#[test]
fn exl3_worker_slot_layers_keep_their_own_codes_but_never_mix_abis() -> Result<()> {
    use cuteafd_loader_io::formats::exl3_storage::{FITQ_FQ1P25, FITQ_FQ1P75, FITQ_FQ2};
    use cuteafd_loader_placement::{formats::fitq2::Fitq2RoutedAbi, V41Exl3Layer::Backbone};
    let slot = |layer, tiers: Vec<usize>| {
        let mut layout = sparse_layout(Backbone(layer));
        layout.codebook = cuteafd_loader_io::Exl3Codebook::FitqF32;
        layout.fitq2_abi = Fitq2RoutedAbi::Slots;
        layout.projection_counts = vec![[1; 3]; tiers.len()];
        layout.tiers = tiers;
        layout
    };
    let layouts = || [slot(1, vec![FITQ_FQ1P25, FITQ_FQ1P75, FITQ_FQ2]), slot(2, vec![FITQ_FQ1P25, FITQ_FQ2]),
        slot(3, vec![FITQ_FQ1P25])];
    assert_eq!(Exl3Worker::resident_layers(&layouts())?, [1, 2, 3]);
    let mut mixed = layouts();
    mixed[2].fitq2_abi = Fitq2RoutedAbi::Paired;
    assert!(Exl3Worker::resident_layers(&mixed).is_err());
    let mut moved = layouts();
    moved[1].rank = 2;
    assert!(Exl3Worker::resident_layers(&moved).is_err());
    Ok(())
}

#[test]
fn exl3_worker_host_path_switch() -> Result<()> {
    assert_eq!(HostPath::parse(None)?, HostPath::Async);
    assert_eq!(HostPath::parse(Some(""))?, HostPath::Async);
    assert_eq!(HostPath::parse(Some("async"))?, HostPath::Async);
    assert_eq!(HostPath::parse(Some("blocking"))?, HostPath::Blocking);
    assert!(HostPath::parse(Some("spin")).is_err());
    Ok(())
}

#[test]
fn exl3_route_dump_records_match_the_benchmark_format() -> Result<()> {
    let root = tempfile::tempdir()?;
    let path = root.path().join("routes.3.bin");
    {
        let mut dump = RouteDump::open(&path, 2)?;
        dump.record(7, 1, 8, &[0, 1, 2, 3, 4, 5, 6, 287], &[0.5; 8])?;
        dump.record(8, 2, 8, &[9; 16], &[0.25; 16])?;
        // Past the call limit: dropped.
        dump.record(9, 1, 8, &[1; 8], &[1.0; 8])?;
    }
    let bytes = std::fs::read(&path)?;
    let words: Vec<u32> = bytes.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
    assert_eq!(words.len(), (4 + 16) + (4 + 32));
    assert_eq!(&words[..4], &[0x3145_5452, 7, 1, 8]);
    assert_eq!(words[4 + 7], 287);
    assert_eq!(f32::from_bits(words[4 + 8]), 0.5);
    assert_eq!(&words[20..24], &[0x3145_5452, 8, 2, 8]);
    assert_eq!(f32::from_bits(words[24 + 16]), 0.25);
    Ok(())
}

#[test]
fn spark_int8_decode_programs_price_and_dispatch_the_same_exports() -> Result<()> {
    use crate::shared::{experts::rtx::exl3::fitq2::fixture::slot_export_manifest,
        placement::{SparkAdmission, fitq2_fixture::write_spark_fitq2_package}};
    use cuteafd_core::{ExpertGeometry, SparkEndpoint, SparkExecutions, SparkIngress, SparkRings};
    use cuteafd_loader_io::formats::{exl3_storage::{FITQ_Q3K2P5, FITQ_Q2K3P5}, fitq2::slots::SlotClass};
    use cuteafd_loader_placement::formats::fitq2::ExpertTileOrder;
    use cuteafd_transport::worker_selection::ModelAdmission;

    let exports = Exl3Exports { int8_decode: true, ..Default::default() };
    let programs = exports.programs();
    let caps = exports.capacities(128)?;
    assert_eq!(caps, [1, 16, 64, 256]);
    assert!(Exl3Exports { schedule: Exl3Schedule::Gb10, ..exports }.validate(Exl3RowPolicy::GlmFlashK64).is_err());
    let order = ExpertTileOrder::InputMajor;
    for (geometry, slots) in [(ExpertGeometry::QWEN4_MOE, true), (ExpertGeometry::NEMOCHONK_FLASH, false)] {
        let tmp = tempfile::tempdir()?;
        let root = tmp.path().join("tp2-rank0");
        if !slots {
            write_spark_fitq2_package(&root, geometry, 2, 1, [FITQ_Q3K2P5, FITQ_Q2K3P5],
                order, &caps, "bf16", None, None)?;
        }
        let model = ModelAdmission::new(vec![SparkEndpoint { ring_depth: None, capacity: 128,
            ingress: SparkIngress::Bf16, partial_reply_bytes: None }],
            SparkRings { max_frame_bytes: 64 << 20, depth: 2, slot_bytes: 2 << 20, alignment: 4096 },
            SparkExecutions::admit(&[16, 64], 128, 128, 1, &caps)?)?;
        let quote = || SparkAdmission::fitq2_tp_workspace(&model, geometry, 2, 0, &root, programs, order);
        assert!(quote().is_err());
        let mut dirs = vec![];
        for &cap in &caps {
            let dir = exports.directory(&root, cap);
            let doc = if slots {
                slot_export_manifest(geometry, 2, 1, SlotClass::L, programs.slot_kernel(cap), order, [12, 1], "bf16", cap)
            } else {
                let mut doc: serde_json::Value = serde_json::from_slice(&std::fs::read(
                    root.join(format!("m{cap}/v41_exl3.json")))?)?;
                if programs.a8_decode(cap) {
                    doc["a8_decode"] = true.into();
                    doc["activations"] = "a8".into();
                    doc.as_object_mut().unwrap().remove("route_block");
                }
                doc
            };
            std::fs::create_dir_all(&dir)?;
            std::fs::write(dir.join("v41_exl3.json"), serde_json::to_vec(&doc)?)?;
            exports.check_export(&root, cap)?;
            dirs.push(dir);
        }
        let workspace = quote()?;
        if slots {
            use cuteafd_loader_plan::plan::fitq_bank::{offline_capacity_manifest, OfflineRecipe, spark_program_workspace_bound};
            let offline = spark_program_workspace_bound(geometry, &model.executions, programs, |caps| {
                Ok(caps.iter().map(|&cap| offline_capacity_manifest(geometry, OfflineRecipe::Slots { spark: true },
                    geometry.intermediate as usize / 2, geometry.experts as usize, cap, false)).collect())
            })?;
            assert_eq!(workspace, offline);
        }
        let mut device = 0;
        for extent in model.executions.owners() {
            let owner = &dirs[..exports.capacities(extent.capacity)?.len()];
            let bytes = Exl3Workspace::plan(owner, Exl3InputFormat::Bf16, Exl3Epilogue::Sum)?;
            device += bytes as u64 + u64::from(extent.capacity) * u64::from(geometry.hidden * 2 + geometry.topk * 8);
        }
        assert_eq!(workspace.device_bytes, device);
        assert_eq!(workspace.pinned_bytes, (16 + 64 + 128) * u64::from(geometry.topk * 8));
        for exact_prefill in [false, true] {
            let selection = Exl3Selection::Ladder { row_policy: Exl3RowPolicy::Nearest,
                reduction_plan: Exl3ReductionPlan::new(&dirs)?, programs, prefill: exact_prefill, exact_prefill };
            assert!(selection.select(0, 0, caps.iter().map(|&c| c as usize)).is_err());
            for rows in 1..=128 {
                let (idx, _) = selection.select(0, rows, caps.iter().map(|&c| c as usize))?;
                assert_eq!(caps[idx], if exact_prefill || rows > 64 { 256 }
                    else if rows == 1 { 1 } else if rows <= 16 { 16 } else { 64 });
                let launches: Vec<_> = selection.launches(rows).collect();
                assert_eq!(launches, if exact_prefill || rows <= 64 { vec![0..rows] } else { vec![0..64, 64..rows] });
            }
        }
        let file = dirs[2].join("v41_exl3.json");
        let mut doc: serde_json::Value = serde_json::from_slice(&std::fs::read(&file)?)?;
        doc.as_object_mut().unwrap().remove("a8_decode");
        std::fs::write(file, serde_json::to_vec(&doc)?)?;
        assert!(quote().is_err() && exports.check_export(&root, 64).is_err());
    }
    Ok(())
}

#[test]
fn spark_int8_decode_and_prefill_check_distinct_slot_contracts_and_package_labels() -> Result<()> {
    use crate::shared::experts::rtx::exl3::fitq2::fixture::slot_export_manifest;
    use cuteafd_loader_io::formats::fitq2::slots::{SlotClass, SlotKernel, SlotPrograms};
    use cuteafd_loader_placement::{formats::fitq2::{ExpertTileOrder, Fitq2RoutedPrograms}, plan::fitq_prefill::Policy};
    use cuteafd_loader_plan::plan::fitq_bank::RoutedLayout;
    use serde_json::json;

    let package = tempfile::tempdir()?;
    let root = package.path().join("tp2-rank0");
    let exports = Exl3Exports { int8_decode: true, prefill: Policy::Int8.into(), ..Default::default() };
    let geometry = cuteafd_core::ExpertGeometry::QWEN4_MOE;
    let class = SlotClass::L;
    let order = ExpertTileOrder::InputMajor;
    let layout = RoutedLayout { geometry, spark: true, width: geometry.intermediate as usize / 2,
        experts: geometry.experts as usize, routed: Fitq2RoutedPrograms::Slots(SlotPrograms { class, c6_decode: false }) };
    let mut variants = vec![];
    let mut dirs = vec![];
    let caps = exports.capacities(128)?;
    assert!(exports.check_export(&root, 64).unwrap_err().to_string().contains("--fitq-a8-decode"));
    for &cap in &caps {
        let (kernel, label) = if cap <= 64 { (SlotKernel::A8Decode, "a8-decode") } else { (SlotKernel::A8Prefill, "a8") };
        let mut doc = slot_export_manifest(geometry, 2, 1, class, kernel, order, [12, 1], "bf16", cap);
        let directory = exports.directory(&root, cap);
        let path = directory.join("v41_exl3.json");
        std::fs::create_dir_all(&directory)?;
        std::fs::write(&path, serde_json::to_vec(&doc)?)?;
        assert_eq!(layout.check_manifest(&doc, &path, cap, kernel)?, order);
        if kernel == SlotKernel::A8Prefill {
            doc["fitq_ws_a8"]["shared_fc1_rotation"] = false.into();
            assert!(layout.check_manifest(&doc, &path, cap, kernel).unwrap_err().to_string().contains("shared_fc1_rotation"));
        } else {
            assert!(doc.get("fitq_ws_a8").is_none());
        }
        variants.push(json!({"directory": directory.strip_prefix(package.path())?, "schedule": label}));
        dirs.push(directory);
    }
    let publish = |variants: &[serde_json::Value]| std::fs::write(package.path().join("manifest.json"),
        json!({"schema":"cuteafd.exl3-package.v1", "variants":variants}).to_string());
    publish(&variants)?;
    for &cap in &caps { exports.check_export(&root, cap)?; }
    let selection = Exl3Selection::Ladder { row_policy: Exl3RowPolicy::Nearest,
        reduction_plan: Exl3ReductionPlan::new(&dirs)?, programs: exports.programs(), prefill: true, exact_prefill: false };
    for rows in 65..=128 {
        let (idx, _) = selection.select(0, rows, caps.iter().map(|&c| c as usize))?;
        assert!(dirs[idx].ends_with("m256-a8"));
    }
    variants[2]["schedule"] = "a8".into();
    publish(&variants)?;
    assert!(exports.check_export(&root, 64).unwrap_err().to_string().contains("packaged decode schedule"));
    Ok(())
}

#[test]
fn exl3_worker_capacity_bounds() -> Result<()> {
    assert_eq!(Exl3Exports::default().capacities(1)?, vec![1]);
    assert_eq!(Exl3Exports::default().capacities(16)?, vec![1, 16, 80]);
    assert_eq!(Exl3Exports::default().capacities(40)?, vec![1, 16, 80]);
    assert_eq!(Exl3Exports::default().capacities(128)?, vec![1, 16, 80, 128]);
    assert_eq!(
        Exl3Exports::default().capacities(4096)?,
        vec![1, 16, 80, 128, 256, 1024, 2048, 2752, 4096]
    );
    assert_eq!(Exl3Exports::default().capacities(2752)?, vec![1, 16, 80, 128, 256, 1024, 2048, 2752]);
    assert!(Exl3Exports::default().capacities(0).is_err());
    assert!(Exl3Exports::default().capacities(4097).is_err());
    Ok(())
}

#[test]
fn gb10_schedule_runs_the_glm_flash_decode_exports_and_refuses_mislabels() -> Result<()> {
    let root = tempfile::tempdir()?;
    let (gb10, default) = (Exl3Schedule::Gb10, Exl3Schedule::Default);
    for capacity in [1, 80] {
        assert_eq!(gb10.directory(root.path(), capacity), root.path().join(format!("m{capacity}-gb10")));
    }
    for capacity in [1, 16, 80, 256, 1024, 4096] {
        assert_eq!(default.directory(root.path(), capacity), root.path().join(format!("m{capacity}")));
        if ![1, 80].contains(&capacity) {
            // Prefill capacities (and the unused m16) run their default export.
            assert_eq!(gb10.directory(root.path(), capacity), root.path().join(format!("m{capacity}")));
        }
    }
    // GB10 exports exist for GLM 5.3 Flash only.
    gb10.validate(Exl3RowPolicy::GlmFlashK64)?;
    assert!(gb10.validate(Exl3RowPolicy::Nearest).is_err());
    default.validate(Exl3RowPolicy::Nearest)?;
    let write = |name: &str, schedule: Option<&str>| -> Result<()> {
        let directory = root.path().join(name);
        std::fs::create_dir_all(&directory)?;
        let mut meta = serde_json::json!({"schema": "cuteafd.v41-exl3-aot.v1", "capacity": 80});
        if let Some(schedule) = schedule { meta["decode_schedule"] = schedule.into(); }
        std::fs::write(directory.join("v41_exl3.json"), serde_json::to_vec(&meta)?)?;
        Ok(())
    };
    let canonical = "l2=2,pf1=4,pf2=8,pdl=2";
    for capacity in [1, 80] {
        write(&format!("m{capacity}"), None)?;
        write(&format!("m{capacity}-gb10"), Some(canonical))?;
    }
    for capacity in [1, 80] {
        default.check_export(root.path(), capacity)?;
        gb10.check_export(root.path(), capacity)?;
    }
    // A scheduled directory without its schedule, a default one with one, a missing one.
    write("m80-gb10", None)?;
    assert!(gb10.check_export(root.path(), 80).is_err());
    write("m1", Some(canonical))?;
    assert!(default.check_export(root.path(), 1).is_err());
    std::fs::remove_dir_all(root.path().join("m1-gb10"))?;
    assert!(gb10.check_export(root.path(), 1).is_err());
    Ok(())
}

/// A FITQ worker merges through the merged-wave twin of its prefill activations (#659):
/// `m8192-segments-a8` under EXL3_PREFILL=int8, `m8192-segments` under exact, and
/// none when the package lacks it or the ingress is BF16.
#[test]
fn fitq_merged_waves_take_the_segments_twin_of_the_prefill_activations() -> Result<()> {
    use super::super::execution::{Exl3InputFormat, Exl3Prefill};
    let package = tempfile::tempdir()?;
    let root = package.path().join("tp2-rank0");
    let sum = Exl3Epilogue::Sum;
    assert_eq!(Exl3Worker::segments_directory(&root, sum, Exl3Prefill::A8), None);
    for name in ["m8192-segments", "m8192-segments-a8"] {
        std::fs::create_dir_all(root.join(name))?;
        std::fs::write(root.join(name).join("v41_exl3.json"), "{}")?;
    }
    assert_eq!(Exl3Worker::segments_directory(&root, sum, Exl3Prefill::A8), Some(root.join("m8192-segments-a8")));
    assert_eq!(Exl3Worker::segments_directory(&root, sum, Exl3Prefill::A16), Some(root.join("m8192-segments")));
    assert_eq!(Exl3Worker::segments_directory_for_input(&root, sum, Exl3InputFormat::Fp8K32, Exl3Prefill::A8),
        Some(root.join("m8192-segments-a8")));
    assert_eq!(Exl3Worker::segments_directory_for_input(&root, sum, Exl3InputFormat::Bf16, Exl3Prefill::A8), None);
    assert_eq!(Exl3Worker::segments_directory(&root, Exl3Epilogue::PartialReplies, Exl3Prefill::A8), None);
    std::fs::remove_file(root.join("m8192-segments-a8/v41_exl3.json"))?;
    assert_eq!(Exl3Worker::segments_directory(&root, sum, Exl3Prefill::A8), None,
        "an int8 worker never merges through the A16 program");
    Ok(())
}

/// Sealed `int8` routed prefill (#587, #830): a FITQ worker runs the `m<capacity>-a8` FITQ WS A8
/// siblings of its prefill capacities and the default (or gb10) decode exports, and
/// refuses a missing or mislabeled sibling before any weight read.
#[test]
fn fitq_prefill_runs_the_a8_prefill_siblings_and_refuses_mislabels() -> Result<()> {
    use super::super::execution::Exl3Exports;
    use cuteafd_loader_placement::plan::fitq_prefill::Policy;
    let package = tempfile::tempdir()?;
    let root = package.path().join("tp2-rank0");
    let a8 = Exl3Exports { int8_decode: false, schedule: Exl3Schedule::Default, prefill: Policy::Int8.into() };
    let exact = Exl3Exports { int8_decode: false, schedule: Exl3Schedule::Default, prefill: Policy::Exact.into() };
    assert_eq!(exact, Exl3Exports::from(Exl3Schedule::Default));
    let capacities = Exl3RowPolicy::GlmFlashK64.capacities(4096)?;
    assert_eq!(capacities.iter().map(|&c| a8.directory(&root, c).file_name().unwrap().to_str().unwrap().to_owned())
        .collect::<Vec<_>>(), ["m1", "m80", "m128", "m256-a8", "m1024-a8", "m2048-a8", "m2752-a8", "m4096-a8"]);
    for &capacity in &capacities {
        assert_eq!(exact.directory(&root, capacity), root.join(format!("m{capacity}")));
    }
    // The gb10 decode schedule and A8 prefill name disjoint capacities.
    let both = Exl3Exports { schedule: Exl3Schedule::Gb10, ..a8 };
    assert_eq!(both.directory(&root, 80), root.join("m80-gb10"));
    assert_eq!(both.directory(&root, 4096), root.join("m4096-a8"));
    let write = |name: &str, activations: Option<&str>, label: Option<&str>, variants: &mut Vec<serde_json::Value>| -> Result<()> {
        let directory = root.join(name);
        std::fs::create_dir_all(&directory)?;
        let mut meta = serde_json::json!({"schema": "cuteafd.v41-exl3-aot.v1"});
        if let Some(activations) = activations { meta["activations"] = activations.into(); }
        std::fs::write(directory.join("v41_exl3.json"), serde_json::to_vec(&meta)?)?;
        variants.push(serde_json::json!({"directory": format!("tp2-rank0/{name}"), "schedule": label, "decode_schedule": null}));
        Ok(())
    };
    let publish = |variants: &[serde_json::Value]| -> Result<()> {
        Ok(std::fs::write(package.path().join("manifest.json"), serde_json::to_vec(&serde_json::json!({
            "schema": "cuteafd.exl3-package.v1", "variants": variants}))?)?)
    };
    let mut variants = Vec::new();
    for &capacity in &capacities {
        write(&format!("m{capacity}"), None, None, &mut variants)?;
        if capacity > 128 { write(&format!("m{capacity}-a8"), Some("a8"), Some("a8"), &mut variants)?; }
    }
    publish(&variants)?;
    for &capacity in &capacities {
        a8.check_export(&root, capacity)?;
        exact.check_export(&root, capacity)?;
    }
    // An A8 sibling that is an A16 export, an unlabeled one, and a missing one.
    let mut broken = variants.clone();
    write("m256-a8", None, Some("a8"), &mut broken)?;
    assert!(format!("{:#}", a8.check_export(&root, 256).unwrap_err()).contains("activations"));
    write("m256-a8", Some("a8"), Some("a8"), &mut broken)?;
    let unlabeled = variants.iter().cloned().map(|mut variant| {
        if variant["directory"] == "tp2-rank0/m256-a8" { variant["schedule"] = serde_json::Value::Null; }
        variant
    }).collect::<Vec<_>>();
    publish(&unlabeled)?;
    assert!(a8.check_export(&root, 256).is_err());
    publish(&variants)?;
    a8.check_export(&root, 256)?;
    // An A16 directory that carries A8 activations is refused under `exact`.
    write("m1024", Some("a8"), None, &mut broken)?;
    assert!(exact.check_export(&root, 1024).is_err());
    std::fs::remove_dir_all(root.join("m4096-a8"))?;
    let missing = format!("{:#}", a8.check_export(&root, 4096).unwrap_err());
    assert!(missing.contains("EXL3_PREFILL=exact"), "{missing}");
    exact.check_export(&root, 4096)?;
    Ok(())
}

#[test]
fn fitq_prefill_binds_packaged_k4_a8_siblings_and_names_absent_ones() -> Result<()> {
    use super::super::execution::{Exl3Exports, Exl3Prefill};
    let a8 = Exl3Exports { int8_decode: false, schedule: Exl3Schedule::Default, prefill: Exl3Prefill::A8 };
    let exact = Exl3Exports::from(Exl3Schedule::Default);
    for (tiers, with_a8) in [([4, 1046], true), ([4, 1046], false)] {
        let package = tempfile::tempdir()?;
        let root = package.path().join("rtx-tp1");
        let mut variants = Vec::new();
        for capacity in [1u32, 128, 1024, 4096] {
            let mut exports = vec![(format!("m{capacity}"), None)];
            if with_a8 && capacity > 128 { exports.push((format!("m{capacity}-a8"), Some("a8"))); }
            for (name, activations) in exports {
                std::fs::create_dir_all(root.join(&name))?;
                let mut meta = serde_json::json!({"schema": "cuteafd.v41-exl3-aot.v1", "bits": tiers, "codebook": "fitq", "fitq_abi": 1});
                if let Some(activations) = activations { meta["activations"] = activations.into(); }
                std::fs::write(root.join(&name).join("v41_exl3.json"), serde_json::to_vec(&meta)?)?;
                variants.push(serde_json::json!({"directory": format!("rtx-tp1/{name}"), "schedule": activations,
                    "decode_schedule": null, "bits": tiers}));
            }
        }
        std::fs::write(package.path().join("manifest.json"), serde_json::to_vec(&serde_json::json!({
            "schema": "cuteafd.exl3-package.v1", "variants": variants}))?)?;
        for capacity in [1, 128, 1024, 4096] {
            exact.check_export(&root, capacity)?;
            let result = a8.check_export(&root, capacity);
            if with_a8 || capacity <= 128 {
                result?;
            } else {
                let error = format!("{:#}", result.unwrap_err());
                assert!(error.contains(&format!("m{capacity}-a8")) && error.contains("does not ship it")
                    && error.contains("decodes tiers [4,1046]") && error.contains("EXL3_PREFILL=exact"), "{error}");
            }
        }
    }
    Ok(())
}

/// A Spark FITQ WS A8 unit replies BF16 token sums only: partial, fused compressed and
/// mapped FP32 replies are refused before device work (review #1866).
#[test]
fn fitq_ws_a8_units_reply_bf16_sums_only() {
    fitq_ws_a8_reply(ExpertV2Dtype::Bf16, false).unwrap();
    for output in [ExpertV2Dtype::F32, ExpertV2Dtype::F16, ExpertV2Dtype::Fp8Debug, ExpertV2Dtype::Fp8E4m3RowScaled,
        ExpertV2Dtype::Fp8E4m3Ue8m0K32, ExpertV2Dtype::Nvfp4E2m1Fp8E4m3] {
        let error = fitq_ws_a8_reply(output, false).unwrap_err().to_string();
        assert!(error.contains("BF16 sums only") && error.contains("EXL3_PREFILL=exact"), "{error}");
    }
    assert!(fitq_ws_a8_reply(ExpertV2Dtype::Bf16, true).unwrap_err().to_string().contains("partial"));
}

/// A fused top-k sum unit (SM121 FITQ WS A16, #647) serves its token sums but refuses the
/// partial and fused compressed replies that would read its dead FC2 rows.
#[test]
fn fused_sum_units_refuse_partial_and_compressed_replies() {
    fused_sum_reply(ExpertV2Dtype::Bf16, false).unwrap();
    for output in [ExpertV2Dtype::Fp8E4m3Ue8m0K32, ExpertV2Dtype::Nvfp4E2m1Fp8E4m3] {
        let error = fused_sum_reply(output, false).unwrap_err().to_string();
        assert!(error.contains("keeps no FC2 rows") && error.contains("SPARK_PREFILL_REPLY_FORMAT"), "{error}");
    }
    assert!(fused_sum_reply(ExpertV2Dtype::Bf16, true).unwrap_err().to_string().contains("partial"));
}

/// An A8 prefill sibling never carries a decode schedule, even when the package record and
/// the export agree on one; unknown activation labels are refused on both paths (#1866).
#[test]
fn a8_siblings_refuse_decode_schedules_and_unknown_activation_labels() -> Result<()> {
    use super::super::execution::{Exl3Exports, Exl3Prefill};
    let package = tempfile::tempdir()?;
    let root = package.path().join("tp2-rank0");
    let a8 = Exl3Exports { int8_decode: false, schedule: Exl3Schedule::Default, prefill: Exl3Prefill::A8 };
    let write = |name: &str, meta: serde_json::Value, recorded: Option<&str>, label: Option<&str>| -> Result<()> {
        let directory = root.join(name);
        std::fs::create_dir_all(&directory)?;
        std::fs::write(directory.join("v41_exl3.json"), serde_json::to_vec(&meta)?)?;
        Ok(std::fs::write(package.path().join("manifest.json"), serde_json::to_vec(&serde_json::json!({
            "schema": "cuteafd.exl3-package.v1", "variants": [{"directory": format!("tp2-rank0/{name}"),
                "schedule": label, "decode_schedule": recorded}]}))?)?)
    };
    let schedule = "l2=2,pf1=4,pf2=8,pdl=2";
    write("m256-a8", serde_json::json!({"activations": "a8"}), None, Some("a8"))?;
    a8.check_export(&root, 256)?;
    write("m256-a8", serde_json::json!({"activations": "a8", "decode_schedule": schedule}), Some(schedule), Some("a8"))?;
    let error = format!("{:#}", a8.check_export(&root, 256).unwrap_err());
    assert!(error.contains("decode schedule"), "{error}");
    // Without a package manifest the standalone rule refuses it too.
    std::fs::remove_file(package.path().join("manifest.json"))?;
    assert!(a8.check_export(&root, 256).is_err());
    for label in [serde_json::json!("A8"), serde_json::json!("int8"), serde_json::json!(8)] {
        assert!(Exl3Prefill::A8.check_export(256, &serde_json::json!({"activations": label})).is_err());
        assert!(Exl3Prefill::A16.check_export(256, &serde_json::json!({"activations": label})).is_err());
        assert!(Exl3Prefill::A8.check_export(128, &serde_json::json!({"activations": label})).is_err());
    }
    for label in [serde_json::Value::Null, serde_json::json!("a16")] {
        Exl3Prefill::A16.check_export(256, &serde_json::json!({"activations": label}))?;
        Exl3Prefill::A8.check_export(128, &serde_json::json!({"activations": label}))?;
        assert!(Exl3Prefill::A8.check_export(256, &serde_json::json!({"activations": label})).is_err());
    }
    Ok(())
}

#[test]
fn packaged_schedule_identity_matches_exact_variant_without_a_policy_allowlist() -> Result<()> {
    let package = tempfile::tempdir()?;
    let root = package.path().join("tp6-compact-rank0");
    let directory = root.join("m80");
    std::fs::create_dir_all(&directory)?;
    let manifest = package.path().join("manifest.json");
    let export = directory.join("v41_exl3.json");
    let write = |recorded: Option<&str>, actual: Option<&str>, label: Option<&str>| -> Result<()> {
        std::fs::write(&manifest, serde_json::to_vec(&serde_json::json!({
            "schema": "cuteafd.exl3-package.v1",
            "variants": [{"directory": "tp6-compact-rank0/m80",
                "schedule": label, "decode_schedule": recorded}]
        }))?)?;
        std::fs::write(&export, serde_json::to_vec(&serde_json::json!({
            "decode_schedule": actual
        }))?)?;
        Ok(())
    };
    let schedule = Exl3Exports::default();
    for identity in [None, Some("l2=2,pf1=0,pf2=0,pdl=1"), Some("other-package-policy")] {
        write(identity, identity, None)?;
        schedule.check_export(&root, 80)?;
    }
    for (recorded, actual) in [(None, Some("hint")), (Some("hint"), None),
        (Some("hint"), Some("different"))] {
        write(recorded, actual, None)?;
        assert!(schedule.check_export(&root, 80).is_err());
    }
    write(Some("hint"), Some("hint"), Some("gb10"))?;
    assert!(schedule.check_export(&root, 80).is_err());
    write(Some("hint"), Some("hint"), None)?;
    let mut duplicate: serde_json::Value = serde_json::from_slice(&std::fs::read(&manifest)?)?;
    let variant = duplicate["variants"][0].clone();
    duplicate["variants"].as_array_mut().unwrap().push(variant);
    std::fs::write(&manifest, serde_json::to_vec(&duplicate)?)?;
    assert!(schedule.check_export(&root, 80).is_err());
    std::fs::write(&manifest, br#"{"schema":"cuteafd.exl3-package.v1","variants":[]}"#)?;
    assert!(schedule.check_export(&root, 80).is_err());
    // Explicit standalone roots still reject a labelled default export.
    std::fs::remove_file(manifest)?;
    assert!(schedule.check_export(&root, 80).is_err());
    Ok(())
}

/// #762: a deferred mapped request (the async exchange's lane-owned slots)
/// keeps its expert timing pending and publishes it at `complete`, after the
/// owner saw that unit's fence complete, so later units can remain queued.
#[test]
fn deferred_exl3_requests_publish_their_timing_at_completion() {
    let source = include_str!("../worker.rs");
    let deferred = &source[source.find("if self.deferred && destination.is_some() {").unwrap()..];
    let early = &deferred[..deferred.find("return Ok(());").unwrap()];
    assert!(early.contains("self.pending.record((request.request_id(), request.layer(), request.rows(), executor_id), self.stream.raw)?"));
    let complete = &source[source.find("pub fn complete(&mut self)").unwrap()..];
    let complete = &complete[..complete.find("\n    }\n").unwrap()];
    assert!(
        complete.contains("self.pending.pop_with_slot()?")
            && complete.contains("epilogue.check_completed_slot(slot, request_id, layer, rows)?")
            && complete.contains("timing.publish(")
    );
    assert!(source.contains("pub fn unit_ready(&self) -> Result<bool> { self.pending.ready() }"));
    let backend = include_str!("../../service/backend.rs");
    assert!(backend.contains("Self::Exl3(execution) => execution.complete(),"));
}

/// The route dump captures a request before any path can return: a merged or
/// deferred unit returns from `execute` long before its GPU work completes, and
/// serving runs nothing else (#750: a whole capture run wrote an empty file).
#[test]
fn route_dump_captures_merged_and_deferred_units_and_survives_a_kill() -> Result<()> {
    use cuteafd_transport::{expert::EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16, ExpertProtocolV2Request,
        ExpertProtocolV2RouteEntry, ExpertProtocolV2RowDescriptor, ExpertV2SourceKind};
    let source = include_str!("../worker.rs");
    let execute = &source[source.find("    fn execute(\n").unwrap()..];
    let capture = execute.find("RouteDump::capture(&mut self.route_dump, request, Self::topk());").unwrap();
    for exit in ["if self.stage(request, input, output, executor_id)? { return Ok(()) }",
        "if self.deferred && destination.is_some() {"] {
        assert!(capture < execute.find(exit).unwrap(), "the dump misses units that leave at {exit}");
    }
    let geometry = cuteafd_core::expert_geometry();
    let (topk, rows) = (geometry.topk, 3u32);
    let id = |route: u32| (route * 5 + 1) % geometry.experts;
    let mut request = ExpertProtocolV2Request::new(9, 17, 21, geometry.hidden, ExpertV2Dtype::Fp8E4m3Ue8m0K32,
        (0..rows).map(|row| ExpertProtocolV2RowDescriptor { row_id: u64::from(row), source_kind: ExpertV2SourceKind::Prefill,
            source_request_id: 1, token_position: u64::from(row), route_offset: row * topk, route_count: topk }).collect(),
        (0..rows * topk).map(|route| ExpertProtocolV2RouteEntry { row_index: route / topk, expert_id: id(route),
            gate_weight: (route + 1) as f32 / 64.0 }).collect(),
        vec![0u8; rows as usize * (geometry.hidden + geometry.hidden / 32) as usize])?;
    request.header.flags |= EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
    let encoded = request.encode()?;
    let root = tempfile::tempdir()?;
    let path = root.path().join("routes.1.bin");
    let mut dump = Some(RouteDump::open(&path, 1)?);
    RouteDump::capture(&mut dump, &BackboneRequest::parse(&encoded, rows)?, topk as usize);
    RouteDump::capture(&mut dump, &BackboneRequest::parse(&encoded, rows)?, topk as usize);
    // Read while the writer is still open, as after a killed container: one call, complete.
    let words: Vec<u32> = std::fs::read(&path)?.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
    let routes = (rows * topk) as usize;
    assert_eq!(words.len(), 4 + 2 * routes);
    assert_eq!(words[..4], [RouteDump::MAGIC, 21, rows, topk]);
    assert_eq!(words[4..4 + routes], (0..rows * topk).map(id).collect::<Vec<_>>());
    assert_eq!(words[4 + routes..], (0..rows * topk).map(|route| ((route + 1) as f32 / 64.0).to_bits()).collect::<Vec<_>>());
    drop(dump);
    Ok(())
}

/// A merged wave records one worker timing span for all its members: only the
/// first member publishes it, so later members never read unrecorded events.
#[test]
fn merged_exl3_waves_publish_one_timing_span() {
    let source = include_str!("../worker.rs");
    let launch = &source[source.find("fn launch_exl3_wave").unwrap()..];
    let launch = &launch[..launch.find("\n}\n").unwrap()];
    assert!(launch.contains("timing_units.extend((0..wave.members.len()).map(|index| index == 0));"));
    let complete = &source[source.find("pub fn complete(&mut self)").unwrap()..];
    let complete = &complete[..complete.find("\n    }\n").unwrap()];
    assert!(complete.contains("self.timing_units.pop_front().unwrap_or(true)") && complete.contains(".filter(|_| timed)"));
    assert!(source.contains("if self.waves.is_some() { self.timing_units.push_back(true); }"));
}

/// Merged-wave correctness of EXL3 staging over a real installed Spark
/// layout and its row-addressed segments program (#2191 EXL3): one layer of
/// real checkpoint weights for this TP rank; mapped frames staged and flushed
/// as one wave must write every member's reply byte-identical to that unit
/// run alone through the same worker. FP8 K32 frames with BF16 replies, or
/// for an FP32-reply family (ERNIE, #662) BF16 frames with native FP32
/// replies. One Spark.
///
/// `CUTEAFD_EXL3_REPLY=fp8|nvfp4` (#667, a release native library) runs
/// compressed replies: the segments core, then each member's own
/// `expert_reply_exl3` producer over its FC2 rows; the singletons then also
/// run unstaged, through the shipped singleton path.
#[test]
#[ignore = "requires an SM121 Spark, CUTEAFD_NATIVE_LIB (release for CUTEAFD_EXL3_REPLY=fp8|nvfp4), CUTEAFD_EXL3_SNAPSHOT, CUTEAFD_EXL3_LAYOUT (a Spark package layout directory with m8192-segments), CUTEAFD_EXL3_WORLD and CUTEAFD_EXL3_LAYER; CUTEAFD_EXL3_PREFILL=int8 runs a FITQ checkpoint's m<c>-a8 and m8192-segments-a8 exports"]
fn exl3_merged_waves_are_byte_identical_to_singleton_units() -> Result<()> {
    use crate::shared::experts::layer::ExpertLayer;
    use cuteafd_transport::{expert::EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16, ExpertProtocolV2Request,
        ExpertProtocolV2RequestView, ExpertProtocolV2RowDescriptor, ExpertProtocolV2RouteEntry,
        ExpertV2SourceKind, ProtocolV2RequestDevicePayload, EXPERT_PROTOCOL_V2_FLAG_RESPONSE_FP8_E4M3_UE8M0_K32,
        EXPERT_PROTOCOL_V2_FLAG_RESPONSE_NVFP4_E2M1_FP8_E4M3};
    let catalog = cuteafd_loader::read_expert_catalog(Path::new(&std::env::var("CUTEAFD_EXL3_SNAPSHOT")?))?;
    let geometry = catalog.routed_experts().geometry()?;
    let fp32 = geometry.fp32_combined_reply();
    let (dtype, flag) = match std::env::var("CUTEAFD_EXL3_REPLY").as_deref() {
        Err(_) if fp32 => (ExpertV2Dtype::F32, 0),
        Ok("fp32") if fp32 => (ExpertV2Dtype::F32, 0),
        Ok("bf16") | Err(_) => (ExpertV2Dtype::Bf16, 0),
        Ok("fp8") if !fp32 => (ExpertV2Dtype::Fp8E4m3Ue8m0K32, EXPERT_PROTOCOL_V2_FLAG_RESPONSE_FP8_E4M3_UE8M0_K32),
        Ok("nvfp4") if !fp32 => (ExpertV2Dtype::Nvfp4E2m1Fp8E4m3, EXPERT_PROTOCOL_V2_FLAG_RESPONSE_NVFP4_E2M1_FP8_E4M3),
        Ok(other) => anyhow::bail!("CUTEAFD_EXL3_REPLY={other} is incompatible with fp32_combined_reply={fp32}"),
    };
    let compressed = matches!(dtype, ExpertV2Dtype::Fp8E4m3Ue8m0K32 | ExpertV2Dtype::Nvfp4E2m1Fp8E4m3);
    cuteafd_core::set_expert_geometry(geometry)
        .map_err(|set| anyhow::anyhow!("process geometry already {set:?}; run this test alone"))?;
    // SAFETY: this opt-in test accepts only operator-selected trusted build artifacts.
    let library = unsafe { NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
    library.cuda_set_device(0)?;
    let directory = std::path::PathBuf::from(std::env::var("CUTEAFD_EXL3_LAYOUT")?);
    let world: usize = std::env::var("CUTEAFD_EXL3_WORLD")?.parse()?;
    let layer: usize = std::env::var("CUTEAFD_EXL3_LAYER")?.parse()?;
    let rank: usize = std::env::var("CUTEAFD_EXL3_RANK").unwrap_or_else(|_| "0".into()).parse()?;
    let unit: u32 = std::env::var("CUTEAFD_EXL3_UNIT").unwrap_or_else(|_| "2752".into()).parse()?;
    ensure!(rank < world && matches!(unit, 2752 | 4096), "invalid wave test rank or unit");
    // FITQ (#659): A16 or the EXL3_PREFILL=int8 A8 exports, merged through BF16 rows
    // decoded per member from the same FP8 K32 frames.
    let exports = Exl3Exports { prefill: match std::env::var("CUTEAFD_EXL3_PREFILL").as_deref() {
        Ok("int8") => super::super::execution::Exl3Prefill::A8,
        Ok("exact") | Err(_) => super::super::execution::Exl3Prefill::A16,
        Ok(other) => anyhow::bail!("CUTEAFD_EXL3_PREFILL must be int8 or exact, got {other}"),
    }, ..Exl3Exports::default() };
    ensure!(Exl3Worker::segments_directory(&directory, Exl3Epilogue::Sum, exports.prefill).is_some(),
        "layout {} ships no {:?} m8192-segments program", directory.display(), exports.prefill);
    let weights = Rc::new(vec![Exl3Weights::load(&library, &catalog,
        ExpertLayer::BackboneExl3Tp { layer, rank, world }, usize::MAX)?]);
    // Expert timing on (as the expert-timing card profile runs it): a merged
    // wave records one span, published once, never from unrecorded events.
    let timing_dir = std::env::temp_dir().join(format!("exl3-wave-timing-{}", std::process::id()));
    std::fs::create_dir_all(&timing_dir)?;
    std::env::set_var("CUTEAFD_EXPERT_TIMING", "1");
    std::env::set_var("CUTEAFD_PROFILE_DIR", &timing_dir);
    std::env::set_var("CUTEAFD_PROFILE_HOST", "oracle");
    let extent = cuteafd_core::OwnerExtent { owner: cuteafd_core::ExecutionOwner::Prefill,
        capacity: unit, compiled: unit, staging_rows: unit, buffered_units: 3 };
    // FP32-reply families stage BF16 ingress rows and write FP32 reply rows.
    let format = if fp32 { Exl3InputFormat::Bf16 } else { Exl3InputFormat::Fp8K32 };
    let mut worker = Exl3Worker::with_modules(&library, weights.clone(), &directory, unit, usize::MAX,
        exports, Exl3Epilogue::Sum, None, format)?;
    worker.defer(3, unit as usize, cuteafd_core::ExecutionOwner::Prefill)?;
    if worker.weights[0].layout.unit_map.is_some() {
        let program = worker.segments_directory.take();
        let error = worker.prepare_waves(extent).expect_err("compact package without its admitted segment program");
        ensure!(error.to_string().contains("disagrees with admission"), "{error}");
        worker.segments_directory = program;
    }
    worker.prepare_waves(extent)?;
    ensure!(worker.waves.is_some() && worker.segments.is_some(), "prefill owner did not prepare merged waves");
    let views = worker.census_views().into_iter().collect::<std::collections::BTreeMap<_, _>>();
    assert_eq!(views["workspace.staged_units"].ptr, views["wave.hidden"].ptr);
    assert_ne!(views["input.hidden"].ptr, views["wave.hidden"].ptr);
    assert!(views.keys().any(|name| name.starts_with("segments.storage.")));
    assert!(!views.contains_key("segments.shared_slab"));
    ensure!(worker.segments.as_ref().unwrap().output_element_bytes() == if fp32 { 4 } else { 2 },
        "segments program replies at the wrong precision");
    worker.bind_layer(0)?;
    ensure!(!compressed || worker.merges_compressed(dtype),
        "this worker cannot merge {dtype:?} replies; CUTEAFD_NATIVE_LIB needs the release expert_reply_exl3 producers");
    let executor = worker.executor_id;
    let (hidden, topk, experts) = (geometry.hidden as usize, geometry.topk as usize, geometry.experts as usize);
    let pitch = if fp32 { hidden * 2 } else { hidden + hidden / 32 };
    let prefix = EXPERT_PROTOCOL_V2_RESPONSE_HEADER_LEN;
    let reply_row = dtype.row_bytes(hidden)?;
    let rows = [unit, unit, 2487, 1900, 333];
    let mut frames = Vec::new();
    let mut replies = Vec::new();
    for (index, &count) in rows.iter().enumerate() {
        // Slots 0/1 on two hot experts (multi-block groups shared by every
        // member); the rest distinct experts per row.
        let ids = (0..count as usize * topk).map(|route| {
            let (row, slot) = (route / topk, route % topk);
            if slot < 2 { slot as u32 } else {
                (2 + (row * 13 + index * 29 + (slot - 2) * ((experts - 2) / topk).max(1)) % (experts - 2)) as u32 }
        }).collect::<Vec<_>>();
        let mut wire = vec![0u8; count as usize * pitch];
        for (row, bytes) in wire.chunks_exact_mut(pitch).enumerate() {
            if fp32 {
                // Finite BF16 values of mixed sign across eight binades (2^-4..2^3).
                for (column, value) in bytes.chunks_exact_mut(2).enumerate() {
                    let mantissa = ((row * 31 + column * 7 + index * 977) % 128) as u16;
                    let exponent = 123 + ((row + column / 32 + index) % 8) as u16;
                    let sign = if (row + column) % 3 == 0 { 0x8000 } else { 0 };
                    value.copy_from_slice(&(sign | exponent << 7 | mantissa).to_le_bytes());
                }
                continue;
            }
            // FP8 E4M3 values with in-range UE8M0 scales (2^-8..2^-1).
            for (column, value) in bytes[..hidden].iter_mut().enumerate() {
                let code = ((row * 31 + column * 7 + index * 977) % 110) as u8 + 8;
                *value = if (row + column) % 3 == 0 { code | 0x80 } else { code };
            }
            for (group, scale) in bytes[hidden..].iter_mut().enumerate() { *scale = 119 + ((row + group + index) % 8) as u8; }
        }
        let mut owned = ExpertProtocolV2Request::new(700 + index as u64, 17, layer as u32, geometry.hidden,
            if fp32 { ExpertV2Dtype::Bf16 } else { ExpertV2Dtype::Fp8E4m3Ue8m0K32 },
            (0..count).map(|row| ExpertProtocolV2RowDescriptor { row_id: u64::from(row),
                source_kind: ExpertV2SourceKind::Prefill, source_request_id: index as u64,
                token_position: u64::from(row), route_offset: row * topk as u32, route_count: topk as u32 }).collect(),
            ids.iter().enumerate().map(|(route, &expert_id)| ExpertProtocolV2RouteEntry {
                row_index: (route / topk) as u32, expert_id,
                gate_weight: ((route % topk + 1 + index) as f32) / 32.0 }).collect(), wire)?;
        owned.header.flags |= EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16 | flag;
        let encoded = owned.encode()?;
        let mut frame = HostAllocation::new(&library, encoded.len(), crate::shared::memory::TEST)?;
        frame.bytes_mut().copy_from_slice(&encoded);
        frames.push(frame);
        replies.push(HostAllocation::new(&library, prefix + count as usize * reply_row + 64, crate::shared::memory::TEST)?);
    }
    let mut exchange = HostExpertExchange::new(unit)?;
    let mut run = |members: &[usize], worker: &mut Exl3Worker<'_>| -> Result<Vec<Vec<u8>>> {
        for &member in members {
            replies[member].bytes_mut().fill(0xa5);
            let view = ExpertProtocolV2RequestView::parse(frames[member].bytes())?;
            let request = BackboneRequest::parse(frames[member].bytes(), unit)?;
            let alias = library.cuda_host_buffer_device_alias(frames[member].buffer)?;
            let mapped = ProtocolV2RequestDevicePayload {
                hidden_payload: CuteafdDeviceBuffer { ptr: view.hidden_payload().as_ptr().cast_mut().cast(),
                    bytes: view.hidden_payload().len(), ..alias }, execution_lane: 0,
                response_slot: Some(library.cuda_host_buffer_device_alias(replies[member].buffer)?) };
            // SAFETY: every frame and reply outlives the drain below.
            unsafe { worker.execute_mapped_payload(&request, executor, &mut exchange, mapped)?; }
        }
        worker.flush_staged()?;
        worker.synchronize()?;
        while !worker.pending.is_empty() { ensure!(worker.unit_ready()?, "drained unit not ready"); worker.complete()?; }
        members.iter().map(|&member| {
            let end = prefix + rows[member] as usize * reply_row;
            let bytes = replies[member].bytes();
            ensure!(bytes[..prefix].iter().all(|&b| b == 0xa5) && bytes[end..].iter().all(|&b| b == 0xa5),
                "reply guard overwritten");
            Ok(bytes[prefix..end].to_vec())
        }).collect()
    };
    // Compressed: the shipped singleton path (no staging) is the reference,
    // and each staged lone member must reproduce it.
    let staging = if compressed { Some(worker.waves.take()) } else { None };
    let singles = (0..rows.len()).map(|member| run(&[member], &mut worker).map(|mut out| out.remove(0)))
        .collect::<Result<Vec<_>>>()?;
    if let Some(staging) = staging {
        worker.waves = staging;
        for (member, shipped) in singles.iter().enumerate() {
            ensure!(&run(&[member], &mut worker)?[0] == shipped, "staged lone member {member} differs from its shipped singleton");
        }
    }
    for single in &singles {
        ensure!(single.chunks_exact(2).any(|w| w != [0, 0]), "zero singleton reply");
        if fp32 {
            ensure!(single.chunks_exact(4).all(|w| f32::from_le_bytes(w.try_into().unwrap()).is_finite()),
                "non-finite FP32 singleton reply");
        }
    }
    let merged_before = worker.waves.as_ref().unwrap().merged;
    let pairs = [[0usize, 1], [1, 2], [2, 3], [3, 0], [0, 4], [4, 2]];
    let dump = timing_dir.join("routes.bin");
    worker.route_dump = Some(RouteDump::open(&dump, 200)?);
    for pair in pairs {
        let merged = run(&pair, &mut worker)?;
        for (position, &member) in pair.iter().enumerate() {
            let different = merged[position].iter().zip(&singles[member]).filter(|(a, b)| a != b).count();
            ensure!(different == 0, "members {pair:?}: member {member} differs in {different} bytes from its singleton");
        }
        eprintln!("EXL3 {dtype:?} merged wave {:?} ({} rows): byte-identical to singletons", pair,
            pair.iter().map(|&m| rows[m]).sum::<u32>());
    }
    ensure!(worker.waves.as_ref().unwrap().merged - merged_before == 6, "every pair must flush as one merged launch");
    // Read before the worker (and its writer) drops: every merged, deferred member is on disk.
    let words = std::fs::read(&dump)?.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect::<Vec<_>>();
    let (mut at, mut dumped) = (0, Vec::new());
    while at < words.len() {
        ensure!(words[at] == RouteDump::MAGIC && words[at + 1] as usize == layer && words[at + 3] as usize == topk, "route dump record");
        dumped.push(words[at + 2]);
        at += 4 + 2 * words[at + 2] as usize * topk;
    }
    ensure!(at == words.len() && dumped == pairs.iter().flatten().map(|&m| rows[m]).collect::<Vec<_>>(),
        "the route dump missed merged or deferred units: {dumped:?}");
    drop(worker);
    let samples = std::fs::read_to_string(timing_dir.join(format!("expert-timing-oracle-rank{rank}.jsonl")))?;
    let samples = samples.lines().map(serde_json::from_str::<serde_json::Value>).collect::<Result<Vec<_>, _>>()?;
    let published = samples.iter().map(|sample| sample["request_id"].as_u64().unwrap_or(u64::MAX)).collect::<Vec<_>>();
    let mut expected = if compressed { vec![700, 701, 702, 703, 704] } else { vec![] };
    expected.extend([700, 701, 702, 703, 704, 700, 701, 702, 703, 700, 704]);
    ensure!(published == expected, "expected one timing span per singleton and per merged wave, got {published:?}");
    ensure!(samples.iter().all(|sample| sample["compute_us"].as_f64().is_some_and(|us| us > 0.0)),
        "timing span without measured compute");
    std::fs::remove_dir_all(&timing_dir)?;
    eprintln!("EXL3 merged waves with expert timing: {} spans for 5 singletons + 6 waves", samples.len());

    // Production shared-slab + aliased-input path (`Exl3Worker::with_modules_and_extent` ->
    // `Exl3Workspace::with_segment_slab` -> `Exl3Execution::with_shared_segment_arena`):
    // exercise singleton -> staged -> merged -> singleton + cancel + merged bitwise against
    // the separate-buffer singletons above.
    std::env::remove_var("CUTEAFD_EXPERT_TIMING");
    let mut shared_worker = Exl3Worker::with_modules_and_extent(&library, weights, &directory, unit, usize::MAX,
        exports, Exl3Epilogue::Sum, None, format, Some(extent))?;
    ensure!(shared_worker.segment_slab.is_some(), "shared-extent worker must pre-allocate segment slab");
    shared_worker.defer(3, unit as usize, cuteafd_core::ExecutionOwner::Prefill)?;
    let slab = shared_worker.segment_slab.as_ref().unwrap().0.buffer;
    shared_worker.prepare_waves(extent)?;
    let views = shared_worker.census_views().into_iter().collect::<std::collections::BTreeMap<_, _>>();
    assert_eq!(views["segments.shared_slab"].ptr, slab.ptr);
    assert_eq!(views["input.hidden"].ptr, views["wave.hidden"].ptr);
    assert!(!views.contains_key("workspace.staged_units"));
    if let Some(plane) = shared_worker.segments.as_ref().unwrap().decoded_plane() {
        assert_eq!(views["segments.decoded"].ptr, plane.ptr);
    }
    ensure!(shared_worker.segment_slab.is_none() && shared_worker.staged_plane.is_none()
        && shared_worker.singleton_input_done.is_some()
        && shared_worker.waves.is_some() && shared_worker.segments.is_some(),
        "shared-extent worker must alias staged_plane onto inputs[0] and bind shared segment slab");
    shared_worker.bind_layer(0)?;

    let submit_singleton_host = |member: usize, w: &mut Exl3Worker<'_>, replies: &mut [HostAllocation<'_>],
        exchange: &mut HostExpertExchange| -> Result<()> {
        replies[member].bytes_mut().fill(0xa5);
        let request = BackboneRequest::parse(frames[member].bytes(), unit)?;
        let slot = library.cuda_host_buffer_device_alias(replies[member].buffer)?;
        // `hidden = None` bypasses wave staging, synchronizes shared `inputs[0]`,
        // uploads via `copy_h2d`, and records the `self.stream -> copy_stream`
        // `singleton_input_done` handoff while deferred.
        // SAFETY: frame and reply outlive the drain below.
        ensure!(unsafe { w.execute_mapped_request(&request, executor, exchange, slot, None)? }.is_some(),
            "shared-slab host singleton was not served into its mapped slot");
        Ok(())
    };
    let submit_singleton_device = |member: usize, w: &mut Exl3Worker<'_>, replies: &mut [HostAllocation<'_>],
        exchange: &mut HostExpertExchange| -> Result<()> {
        replies[member].bytes_mut().fill(0xa5);
        let view = ExpertProtocolV2RequestView::parse(frames[member].bytes())?;
        let request = BackboneRequest::parse(frames[member].bytes(), unit)?;
        let alias = library.cuda_host_buffer_device_alias(frames[member].buffer)?;
        let hidden_payload = CuteafdDeviceBuffer { ptr: view.hidden_payload().as_ptr().cast_mut().cast(),
            bytes: view.hidden_payload().len(), ..alias };
        let slot = library.cuda_host_buffer_device_alias(replies[member].buffer)?;
        // Exercise the device-copy singleton path (`copy_stream -> self.stream`
        // `singleton_input_done` wait + `copy_d2d_async` into shared `inputs[0]`,
        // followed by deferred `self.stream -> copy_stream` release). Whenever a
        // package decodes wire rows (`decodes_wire_rows() == true`, including
        // shipped FITQ and MUL1 singletons), `HostPath::Async` reads aligned mapped
        // frames directly without touching `inputs[0]`, so temporarily switch to
        // `HostPath::Blocking` to force the `copy_d2d_async` path into `inputs[0]`.
        let saved_host_path = w.host_path;
        if w.executions.iter().any(Exl3Execution::decodes_wire_rows) {
            w.host_path = HostPath::Blocking;
        }
        // SAFETY: frame and reply outlive the drain below.
        let res = unsafe { w.execute_mapped_singleton(&request, executor, exchange, slot, Some(hidden_payload)) };
        w.host_path = saved_host_path;
        ensure!(res?.is_some(), "shared-slab device-copy singleton was not served into its mapped slot");
        Ok(())
    };
    let submit_staged = |member: usize, w: &mut Exl3Worker<'_>, replies: &mut [HostAllocation<'_>],
        exchange: &mut HostExpertExchange| -> Result<usize> {
        replies[member].bytes_mut().fill(0xa5);
        let view = ExpertProtocolV2RequestView::parse(frames[member].bytes())?;
        let request = BackboneRequest::parse(frames[member].bytes(), unit)?;
        let alias = library.cuda_host_buffer_device_alias(frames[member].buffer)?;
        let hidden_payload = CuteafdDeviceBuffer { ptr: view.hidden_payload().as_ptr().cast_mut().cast(),
            bytes: view.hidden_payload().len(), ..alias };
        let source_addr = hidden_payload.ptr as usize;
        let mapped = ProtocolV2RequestDevicePayload {
            hidden_payload, execution_lane: 0,
            response_slot: Some(library.cuda_host_buffer_device_alias(replies[member].buffer)?) };
        // SAFETY: frame and reply outlive the drain below.
        ensure!(unsafe { w.execute_mapped_payload(&request, executor, exchange, mapped)? }.is_some(),
            "shared-slab staged unit was not served into its mapped slot");
        Ok(source_addr)
    };
    let drain_and_verify = |label: &str, members: &[usize], w: &mut Exl3Worker<'_>,
        replies: &[HostAllocation<'_>]| -> Result<()> {
        w.flush_staged()?;
        w.synchronize()?;
        while !w.pending.is_empty() { ensure!(w.unit_ready()?, "{label}: drained unit not ready"); w.complete()?; }
        for &member in members {
            let end = prefix + rows[member] as usize * reply_row;
            let bytes = replies[member].bytes();
            ensure!(bytes[..prefix].iter().all(|&b| b == 0xa5) && bytes[end..].iter().all(|&b| b == 0xa5),
                "{label}: reply guard overwritten for member {member}");
            let different = bytes[prefix..end].iter().zip(&singles[member]).filter(|(a, b)| a != b).count();
            ensure!(different == 0, "{label}: shared-slab member {member} differs in {different} bytes from separate-buffer singleton");
        }
        Ok(())
    };

    let shared_merged_before = shared_worker.waves.as_ref().unwrap().merged;
    // 1. Singleton (slot 0) -> staged lone member (slot 1); advances free FIFO to [2, 0, 1].
    submit_singleton_host(0, &mut shared_worker, &mut replies, &mut exchange)?;
    submit_staged(1, &mut shared_worker, &mut replies, &mut exchange)?;
    drain_and_verify("singleton->staged", &[0, 1], &mut shared_worker, &replies)?;
    // 2. Full-unit host singleton (slot 2, all `unit` rows in inputs[0]) immediately followed by
    //    a full-unit staged copy into slot 0 (100% overlap on inputs[0][0..unit]) + merged [1, 4].
    ensure!(shared_worker.pending.next_slot()? == 2, "expected FIFO front slot 2 before step 2");
    submit_singleton_host(0, &mut shared_worker, &mut replies, &mut exchange)?;
    ensure!(shared_worker.pending.next_slot()? == 0, "first staged unit must target slot 0 of aliased inputs[0]");
    submit_staged(1, &mut shared_worker, &mut replies, &mut exchange)?;
    submit_staged(4, &mut shared_worker, &mut replies, &mut exchange)?;
    drain_and_verify("singleton->merged(slot0)", &[0, 1, 4], &mut shared_worker, &replies)?;
    // 3. Merged wave ([4, 0], with full-unit member 0 in slot 0) -> host singleton (2)
    //    overwriting inputs[0][0..2487] via synchronous `copy_h2d` (requires `synchronize()`
    //    before overwriting slot 0 while the merged wave is still in flight).
    submit_staged(4, &mut shared_worker, &mut replies, &mut exchange)?;
    submit_staged(0, &mut shared_worker, &mut replies, &mut exchange)?;
    submit_singleton_host(2, &mut shared_worker, &mut replies, &mut exchange)?;
    drain_and_verify("merged->host-singleton", &[4, 0, 2], &mut shared_worker, &replies)?;
    // 4. Advance FIFO by one device-copy singleton so free = [0, 1, 2], stage a full-unit copy
    //    into slot 0, cancel it, then immediately run a full-unit device-copy singleton (0)
    //    followed by merged wave ([2, 3]) whose second member overwrites slot 0 behind singleton (0).
    submit_singleton_device(3, &mut shared_worker, &mut replies, &mut exchange)?;
    drain_and_verify("device-singleton", &[3], &mut shared_worker, &replies)?;
    ensure!(shared_worker.pending.next_slot()? == 0, "cancelled unit must stage into slot 0 of aliased inputs[0]");
    let cancelled_addr = submit_staged(1, &mut shared_worker, &mut replies, &mut exchange)?;
    ensure!(shared_worker.has_staged(), "expected staged unit before cancel");
    ensure!(shared_worker.cancel_staged(cancelled_addr)?, "expected cancel_staged to retire staged unit");
    ensure!(!shared_worker.has_staged(), "expected empty staging queue after cancel");
    submit_singleton_device(0, &mut shared_worker, &mut replies, &mut exchange)?;
    submit_staged(2, &mut shared_worker, &mut replies, &mut exchange)?;
    ensure!(shared_worker.pending.next_slot()? == 0, "second staged unit must target slot 0 behind device-copy singleton");
    submit_staged(3, &mut shared_worker, &mut replies, &mut exchange)?;
    drain_and_verify("cancel(slot0)->device-singleton->merged", &[0, 2, 3], &mut shared_worker, &replies)?;
    ensure!(shared_worker.waves.as_ref().unwrap().merged - shared_merged_before == 3,
        "shared-slab sequence must execute 3 merged waves");
    eprintln!("EXL3 shared-slab {dtype:?} sequence (full-unit slot-0 overlap + device-copy singleton + slot-0 cancel): bitwise identical to separate buffers");
    Ok(())
}

/// Muse partial replies (#663): units staged and flushed as one merged wave
/// run the row-addressed core once, then each member's own partial epilogue
/// into its own reply payload. Every member's payload must be byte-identical
/// to that unit run alone through the shipped singleton path, for the full
/// 8192-row wave in both orders, uneven members and mixed BF16/NVFP4/FP8
/// regions. One Spark; run for the first and the last TP rank.
#[test]
#[ignore = "requires an SM121 Spark, CUTEAFD_NATIVE_LIB, CUTEAFD_PROGRAMS (expert_partial_*), CUTEAFD_EXL3_SNAPSHOT (Muse), CUTEAFD_EXL3_LAYOUT (a qualified Muse Spark layout with m8192-segments), CUTEAFD_EXL3_WORLD, CUTEAFD_EXL3_LAYER, CUTEAFD_EXL3_RANK and CUTEAFD_EXL3_UNIT"]
fn exl3_partial_reply_merged_waves_are_byte_identical_to_singleton_units() -> Result<()> {
    use crate::shared::experts::layer::ExpertLayer;
    use cuteafd_transport::{ExpertProtocolV2Request, ExpertProtocolV2RequestView, ExpertProtocolV2RowDescriptor,
        ExpertProtocolV2RouteEntry, ExpertV2SourceKind, PartialReplyPlan, PartialWire, ProtocolV2RequestDevicePayload};
    let catalog = cuteafd_loader::read_expert_catalog(Path::new(&std::env::var("CUTEAFD_EXL3_SNAPSHOT")?))?;
    let geometry = catalog.routed_experts().geometry()?;
    ensure!(geometry.partial_replies(), "this test serves a per-expert partial-reply checkpoint");
    cuteafd_core::set_expert_geometry(geometry)
        .map_err(|set| anyhow::anyhow!("process geometry already {set:?}; run this test alone"))?;
    // SAFETY: this opt-in test accepts only operator-selected trusted build artifacts.
    let library = unsafe { NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
    library.cuda_set_device(0)?;
    let programs = library.programs()?.with_manifest(Path::new(&std::env::var("CUTEAFD_PROGRAMS")?))?;
    let directory = std::path::PathBuf::from(std::env::var("CUTEAFD_EXL3_LAYOUT")?);
    let world: usize = std::env::var("CUTEAFD_EXL3_WORLD")?.parse()?;
    let layer: usize = std::env::var("CUTEAFD_EXL3_LAYER")?.parse()?;
    let rank: usize = std::env::var("CUTEAFD_EXL3_RANK")?.parse()?;
    let unit: u32 = std::env::var("CUTEAFD_EXL3_UNIT")?.parse()?;
    ensure!(rank < world && matches!(unit, 2752 | 4096), "invalid wave test rank or unit");
    ensure!(Exl3Worker::segments_directory(&directory, Exl3Epilogue::PartialReplies,
        super::super::execution::Exl3Prefill::A16).is_some(),
        "layout {} ships no m8192-segments program", directory.display());
    let weights = Rc::new(vec![Exl3Weights::load(&library, &catalog,
        ExpertLayer::BackboneExl3Tp { layer, rank, world }, usize::MAX)?]);
    let timing_dir = std::env::temp_dir().join(format!("exl3-partial-wave-timing-{}", std::process::id()));
    std::fs::create_dir_all(&timing_dir)?;
    std::env::set_var("CUTEAFD_EXPERT_TIMING", "1");
    std::env::set_var("CUTEAFD_PROFILE_DIR", &timing_dir);
    std::env::set_var("CUTEAFD_PROFILE_HOST", "oracle");
    let extent = cuteafd_core::OwnerExtent { owner: cuteafd_core::ExecutionOwner::Prefill,
        capacity: unit, compiled: unit, staging_rows: unit, buffered_units: 3 };
    let mut worker = Exl3Worker::new(&library, weights.clone(), &directory, unit, usize::MAX,
        Exl3Exports::default(), Exl3Epilogue::PartialReplies)?;
    worker.defer(3, unit as usize, cuteafd_core::ExecutionOwner::Prefill)?;
    // A qualified layout whose package lacks the program is refused, never silently singleton.
    let program = worker.segments_directory.take();
    let error = worker.prepare_waves(extent).expect_err("qualified partial layout without its segments program");
    ensure!(error.to_string().contains("disagrees with admission"), "{error}");
    worker.segments_directory = program;
    worker.prepare_waves(extent)?;
    ensure!(worker.waves.is_some() && worker.segments.is_some(), "prefill owner did not prepare merged waves");
    worker.install_partial_epilogue(crate::shared::experts::exl3::partial::PartialEpilogue::load(&library, &programs, unit as usize, 3)?)?;
    assert!(worker.census_views().iter().any(|(name, _)| name == "partial.row_maps"));
    worker.bind_layer(0)?;
    let executor = worker.executor_id;
    let (hidden, topk, experts) = (geometry.hidden as usize, geometry.topk as usize, geometry.experts as usize);
    let pitch = hidden + hidden / 32;
    let prefix = EXPERT_PROTOCOL_V2_RESPONSE_HEADER_LEN;
    // Members: two full units (one all wide, one a packed unit of short BF16
    // sequences around a wide one), uneven FP8-wide members mixing all three
    // regions, and a short all-BF16 member.
    let rows = [unit, unit, 2487, 1900, 333];
    let plans = rows.iter().enumerate().map(|(index, &count)| {
        let count = count as usize;
        let (wide, regions): (_, Vec<u8>) = match index {
            0 => (PartialWire::Nvfp4, vec![1; count]),
            1 => (PartialWire::Nvfp4, (0..count).map(|row| u8::from(row >= 40 && row + 64 < count)).collect()),
            2 => (PartialWire::Fp8, vec![1; count]),
            3 => (PartialWire::Fp8, (0..count).map(|row| if row < 33 { 0 } else if row < 533 { 2 } else { 1 }).collect()),
            _ => (PartialWire::Nvfp4, vec![0; count]),
        };
        PartialReplyPlan { wide, regions }
    }).collect::<Vec<_>>();
    let mut frames = Vec::new();
    let mut replies = Vec::new();
    let mut payloads = Vec::new();
    for (index, &count) in rows.iter().enumerate() {
        let ids = (0..count as usize * topk).map(|route| {
            let (row, slot) = (route / topk, route % topk);
            if slot < 2 { slot as u32 } else {
                (2 + (row * 13 + index * 29 + (slot - 2) * ((experts - 2) / topk).max(1)) % (experts - 2)) as u32 }
        }).collect::<Vec<_>>();
        let mut wire = vec![0u8; count as usize * pitch];
        for (row, bytes) in wire.chunks_exact_mut(pitch).enumerate() {
            for (column, value) in bytes[..hidden].iter_mut().enumerate() {
                let code = ((row * 31 + column * 7 + index * 977) % 110) as u8 + 8;
                *value = if (row + column) % 3 == 0 { code | 0x80 } else { code };
            }
            for (group, scale) in bytes[hidden..].iter_mut().enumerate() { *scale = 119 + ((row + group + index) % 8) as u8; }
        }
        let owned = ExpertProtocolV2Request::new(700 + index as u64, 17, layer as u32, geometry.hidden,
            ExpertV2Dtype::Fp8E4m3Ue8m0K32,
            (0..count).map(|row| ExpertProtocolV2RowDescriptor { row_id: u64::from(row),
                source_kind: ExpertV2SourceKind::Prefill, source_request_id: index as u64,
                token_position: u64::from(row), route_offset: row * topk as u32, route_count: topk as u32 }).collect(),
            ids.iter().enumerate().map(|(route, &expert_id)| ExpertProtocolV2RouteEntry {
                row_index: (route / topk) as u32, expert_id,
                gate_weight: ((route % topk + 1 + index) as f32) / 32.0 }).collect(), wire)?
            .with_partial_replies(plans[index].clone())?;
        let encoded = owned.encode()?;
        let payload = BackboneRequest::parse(&encoded, unit)?.plane_bytes()?;
        let mut frame = HostAllocation::new(&library, encoded.len(), crate::shared::memory::TEST)?;
        frame.bytes_mut().copy_from_slice(&encoded);
        frames.push(frame);
        replies.push(HostAllocation::new(&library, prefix + payload + 64, crate::shared::memory::TEST)?);
        payloads.push(payload);
    }
    let mut exchange = HostExpertExchange::new(unit)?;
    let mut run = |members: &[usize], worker: &mut Exl3Worker<'_>| -> Result<Vec<Vec<u8>>> {
        for &member in members {
            replies[member].bytes_mut().fill(0xa5);
            let view = ExpertProtocolV2RequestView::parse(frames[member].bytes())?;
            let request = BackboneRequest::parse(frames[member].bytes(), unit)?;
            let alias = library.cuda_host_buffer_device_alias(frames[member].buffer)?;
            let mapped = ProtocolV2RequestDevicePayload {
                hidden_payload: CuteafdDeviceBuffer { ptr: view.hidden_payload().as_ptr().cast_mut().cast(),
                    bytes: view.hidden_payload().len(), ..alias }, execution_lane: 0,
                response_slot: Some(library.cuda_host_buffer_device_alias(replies[member].buffer)?) };
            // SAFETY: every frame and reply outlives the drain below.
            ensure!(unsafe { worker.execute_mapped_payload(&request, executor, &mut exchange, mapped)? }.is_some(),
                "partial reply was not served into its mapped slot");
        }
        worker.flush_staged()?;
        worker.synchronize()?;
        while !worker.pending.is_empty() { ensure!(worker.unit_ready()?, "drained unit not ready"); worker.complete()?; }
        members.iter().map(|&member| {
            let end = prefix + payloads[member];
            let bytes = replies[member].bytes();
            ensure!(bytes[..prefix].iter().all(|&b| b == 0xa5) && bytes[end..].iter().all(|&b| b == 0xa5),
                "reply guard overwritten");
            Ok(bytes[prefix..end].to_vec())
        }).collect()
    };
    // The shipped singleton path: without wave staging, every partial unit
    // runs the ordinary core and epilogue on its own mapped frame.
    let staging = worker.waves.take();
    let singles = (0..rows.len()).map(|member| run(&[member], &mut worker).map(|mut out| out.remove(0)))
        .collect::<Result<Vec<_>>>()?;
    worker.waves = staging;
    // A lone staged member flushes through the wave's singleton branch.
    for member in 0..rows.len() {
        ensure!(run(&[member], &mut worker)?[0] == singles[member], "staged lone member {member} differs");
    }
    for (member, single) in singles.iter().enumerate() {
        // Region alignment padding stays 0xa5; every written record has data.
        let layout = plans[member].layout(topk, hidden)?;
        for region in 0..3 {
            let bytes = &single[layout.offsets[region]..][..layout.bytes[region]];
            ensure!(layout.bytes[region] == 0 || bytes.iter().any(|&b| b != 0 && b != 0xa5),
                "member {member} region {region} has no singleton data");
        }
    }
    let merged_before = worker.waves.as_ref().unwrap().merged;
    let pairs = [[0usize, 1], [1, 0], [1, 2], [2, 3], [3, 0], [0, 4], [4, 2]];
    for pair in pairs {
        let merged = run(&pair, &mut worker)?;
        for (position, &member) in pair.iter().enumerate() {
            let different = merged[position].iter().zip(&singles[member]).filter(|(a, b)| a != b).count();
            ensure!(different == 0, "members {pair:?}: member {member} differs in {different} bytes from its singleton");
        }
        eprintln!("EXL3 partial-reply merged wave {:?} ({} rows): byte-identical to singletons", pair,
            pair.iter().map(|&m| rows[m]).sum::<u32>());
    }
    ensure!(worker.waves.as_ref().unwrap().merged - merged_before == pairs.len() as u64,
        "every pair must flush as one merged launch");
    drop(worker);
    let samples = std::fs::read_to_string(timing_dir.join(format!("expert-timing-oracle-rank{rank}.jsonl")))?;
    let samples = samples.lines().map(serde_json::from_str::<serde_json::Value>).collect::<Result<Vec<_>, _>>()?;
    let published = samples.iter().map(|sample| sample["request_id"].as_u64().unwrap_or(u64::MAX)).collect::<Vec<_>>();
    ensure!(published == [700, 701, 702, 703, 704, 700, 701, 702, 703, 704, 700, 701, 701, 702, 703, 700, 704],
        "expected one timing span per singleton and per merged wave, got {published:?}");
    std::fs::remove_dir_all(&timing_dir)?;
    eprintln!("EXL3 partial-reply merged waves: rank {rank}/{world}, unit {unit}, 5 singletons, 5 staged singletons + {} waves",
        pairs.len());

    // Production shared-slab + aliased-input path (`Exl3Worker::with_modules_and_extent` ->
    // `Exl3Workspace::with_segment_slab` -> `Exl3Execution::with_shared_segment_arena`) for
    // partial replies: singleton -> staged -> merged -> singleton + cancel + merged bitwise
    // against separate-buffer singletons.
    std::env::remove_var("CUTEAFD_EXPERT_TIMING");
    let mut shared_worker = Exl3Worker::with_modules_and_extent(&library, weights, &directory, unit, usize::MAX,
        Exl3Exports::default(), Exl3Epilogue::PartialReplies, None, Exl3InputFormat::Fp8K32, Some(extent))?;
    ensure!(shared_worker.segment_slab.is_some(), "shared-extent partial worker must pre-allocate segment slab");
    shared_worker.defer(3, unit as usize, cuteafd_core::ExecutionOwner::Prefill)?;
    shared_worker.prepare_waves(extent)?;
    ensure!(shared_worker.segment_slab.is_none() && shared_worker.staged_plane.is_none()
        && shared_worker.singleton_input_done.is_some()
        && shared_worker.waves.is_some() && shared_worker.segments.is_some(),
        "shared-extent partial worker must alias staged_plane onto inputs[0] and bind shared segment slab");
    shared_worker.install_partial_epilogue(
        crate::shared::experts::exl3::partial::PartialEpilogue::load(&library, &programs, unit as usize, 3)?)?;
    shared_worker.bind_layer(0)?;

    let submit_singleton_host = |member: usize, w: &mut Exl3Worker<'_>, replies: &mut [HostAllocation<'_>],
        exchange: &mut HostExpertExchange| -> Result<()> {
        replies[member].bytes_mut().fill(0xa5);
        let request = BackboneRequest::parse(frames[member].bytes(), unit)?;
        let slot = library.cuda_host_buffer_device_alias(replies[member].buffer)?;
        // SAFETY: frame and reply outlive the drain below.
        ensure!(unsafe { w.execute_mapped_request(&request, executor, exchange, slot, None)? }.is_some(),
            "shared-slab partial host singleton was not served into its mapped slot");
        Ok(())
    };
    let submit_singleton_device = |member: usize, w: &mut Exl3Worker<'_>, replies: &mut [HostAllocation<'_>],
        exchange: &mut HostExpertExchange| -> Result<()> {
        replies[member].bytes_mut().fill(0xa5);
        let view = ExpertProtocolV2RequestView::parse(frames[member].bytes())?;
        let request = BackboneRequest::parse(frames[member].bytes(), unit)?;
        let alias = library.cuda_host_buffer_device_alias(frames[member].buffer)?;
        let hidden_payload = CuteafdDeviceBuffer { ptr: view.hidden_payload().as_ptr().cast_mut().cast(),
            bytes: view.hidden_payload().len(), ..alias };
        let slot = library.cuda_host_buffer_device_alias(replies[member].buffer)?;
        let saved_host_path = w.host_path;
        if w.executions.iter().any(Exl3Execution::decodes_wire_rows) {
            w.host_path = HostPath::Blocking;
        }
        // SAFETY: frame and reply outlive the drain below.
        let res = unsafe { w.execute_mapped_singleton(&request, executor, exchange, slot, Some(hidden_payload)) };
        w.host_path = saved_host_path;
        ensure!(res?.is_some(), "shared-slab partial device-copy singleton was not served into its mapped slot");
        Ok(())
    };
    let submit_staged = |member: usize, w: &mut Exl3Worker<'_>, replies: &mut [HostAllocation<'_>],
        exchange: &mut HostExpertExchange| -> Result<usize> {
        replies[member].bytes_mut().fill(0xa5);
        let view = ExpertProtocolV2RequestView::parse(frames[member].bytes())?;
        let request = BackboneRequest::parse(frames[member].bytes(), unit)?;
        let alias = library.cuda_host_buffer_device_alias(frames[member].buffer)?;
        let hidden_payload = CuteafdDeviceBuffer { ptr: view.hidden_payload().as_ptr().cast_mut().cast(),
            bytes: view.hidden_payload().len(), ..alias };
        let source_addr = hidden_payload.ptr as usize;
        let mapped = ProtocolV2RequestDevicePayload {
            hidden_payload, execution_lane: 0,
            response_slot: Some(library.cuda_host_buffer_device_alias(replies[member].buffer)?) };
        // SAFETY: frame and reply outlive the drain below.
        ensure!(unsafe { w.execute_mapped_payload(&request, executor, exchange, mapped)? }.is_some(),
            "shared-slab partial staged unit was not served into its mapped slot");
        Ok(source_addr)
    };
    let drain_and_verify = |label: &str, members: &[usize], w: &mut Exl3Worker<'_>,
        replies: &[HostAllocation<'_>]| -> Result<()> {
        w.flush_staged()?;
        w.synchronize()?;
        while !w.pending.is_empty() { ensure!(w.unit_ready()?, "{label}: drained unit not ready"); w.complete()?; }
        for &member in members {
            let end = prefix + payloads[member];
            let bytes = replies[member].bytes();
            ensure!(bytes[..prefix].iter().all(|&b| b == 0xa5) && bytes[end..].iter().all(|&b| b == 0xa5),
                "{label}: reply guard overwritten for member {member}");
            let different = bytes[prefix..end].iter().zip(&singles[member]).filter(|(a, b)| a != b).count();
            ensure!(different == 0, "{label}: shared-slab partial member {member} differs in {different} bytes from separate-buffer singleton");
        }
        Ok(())
    };

    let shared_merged_before = shared_worker.waves.as_ref().unwrap().merged;
    // 1. Singleton (slot 0) -> staged lone member (slot 1); advances free FIFO to [2, 0, 1].
    submit_singleton_host(0, &mut shared_worker, &mut replies, &mut exchange)?;
    submit_staged(1, &mut shared_worker, &mut replies, &mut exchange)?;
    drain_and_verify("partial singleton->staged", &[0, 1], &mut shared_worker, &replies)?;
    // 2. Full-unit host singleton (slot 2) -> full-unit staged copy into slot 0 + merged Nvfp4 [1, 4].
    ensure!(shared_worker.pending.next_slot()? == 2, "expected FIFO front slot 2 before partial step 2");
    submit_singleton_host(0, &mut shared_worker, &mut replies, &mut exchange)?;
    ensure!(shared_worker.pending.next_slot()? == 0, "first partial staged unit must target slot 0 of aliased inputs[0]");
    submit_staged(1, &mut shared_worker, &mut replies, &mut exchange)?;
    submit_staged(4, &mut shared_worker, &mut replies, &mut exchange)?;
    drain_and_verify("partial singleton->merged(slot0)", &[0, 1, 4], &mut shared_worker, &replies)?;
    // 3. Merged Nvfp4 wave ([4, 0], full-unit member 0 in slot 0) -> host singleton (2)
    //    via synchronous `copy_h2d` (requires `synchronize()` before overwriting slot 0).
    submit_staged(4, &mut shared_worker, &mut replies, &mut exchange)?;
    submit_staged(0, &mut shared_worker, &mut replies, &mut exchange)?;
    submit_singleton_host(2, &mut shared_worker, &mut replies, &mut exchange)?;
    drain_and_verify("partial merged->host-singleton", &[4, 0, 2], &mut shared_worker, &replies)?;
    // 4. Advance FIFO by one device-copy singleton so free = [0, 1, 2], stage full-unit (1) into
    //    slot 0, cancel it, then run full-unit device-copy singleton (0) -> merged Fp8 [2, 3] (3 in slot 0).
    submit_singleton_device(3, &mut shared_worker, &mut replies, &mut exchange)?;
    drain_and_verify("partial device-singleton", &[3], &mut shared_worker, &replies)?;
    ensure!(shared_worker.pending.next_slot()? == 0, "cancelled partial unit must stage into slot 0 of aliased inputs[0]");
    let cancelled_addr = submit_staged(1, &mut shared_worker, &mut replies, &mut exchange)?;
    ensure!(shared_worker.has_staged(), "expected staged partial unit before cancel");
    ensure!(shared_worker.cancel_staged(cancelled_addr)?, "expected cancel_staged to retire partial unit");
    ensure!(!shared_worker.has_staged(), "expected empty partial staging queue after cancel");
    submit_singleton_device(0, &mut shared_worker, &mut replies, &mut exchange)?;
    submit_staged(2, &mut shared_worker, &mut replies, &mut exchange)?;
    ensure!(shared_worker.pending.next_slot()? == 0, "second partial staged unit must target slot 0 behind device-copy singleton");
    submit_staged(3, &mut shared_worker, &mut replies, &mut exchange)?;
    drain_and_verify("partial cancel(slot0)->device-singleton->merged", &[0, 2, 3], &mut shared_worker, &replies)?;
    ensure!(shared_worker.waves.as_ref().unwrap().merged - shared_merged_before == 3,
        "shared-slab partial sequence must execute 3 merged waves");
    eprintln!("EXL3 partial-reply shared-slab sequence (full-unit slot-0 overlap + device-copy singleton + slot-0 cancel): bitwise identical to separate buffers");
    Ok(())
}

#[test]
fn native_fp32_worker_requires_the_complete_mapped_frame() {
    let payload = 8192 * 4096;
    let frame = EXPERT_PROTOCOL_V2_RESPONSE_HEADER_LEN + payload;
    assert!(mapped_reply_fits(ExpertV2Dtype::F32, true, Some(frame), payload).unwrap());
    for (device, capacity) in [(true, None), (true, Some(frame - 1)), (false, Some(frame))] {
        assert!(mapped_reply_fits(ExpertV2Dtype::F32, device, capacity, payload).is_err());
        assert!(!mapped_reply_fits(ExpertV2Dtype::Bf16, device, capacity, payload).unwrap());
    }
    assert!(mapped_reply_fits(ExpertV2Dtype::F32, true, Some(usize::MAX), usize::MAX).is_err());
}

#[test]
fn exl3_worker_reply_dtype_matches_native_or_compressed_plane() -> Result<()> {
    use cuteafd_transport::ExpertV2Dtype::*;
    for dtype in [Bf16, F32, Fp8E4m3Ue8m0K32, Nvfp4E2m1Fp8E4m3] {
        Exl3Worker::validate_reply_dtype(dtype)?;
    }
    for dtype in [F16, Fp8Debug, Fp8E4m3RowScaled, Nvfp4E2m1E4m3K16Amax] {
        assert!(Exl3Worker::validate_reply_dtype(dtype).is_err(), "{dtype:?}");
    }
    Ok(())
}

#[test]
fn install_partial_epilogue_honors_configured_queue_depth_for_decode_and_shallow_prefill() -> Result<()> {
    use crate::shared::experts::exl3::partial::PartialEpilogue;
    use cuteafd_core::{
        spark_reply::{SparkReplyFormat, SparkReplyFormats},
        ExecutionOwner,
    };
    use cuteafd_ffi::{
        ergo::{Exl3RotPartial, PartialFormat, HIDDEN as ERGO_HIDDEN, TOPK as ERGO_TOPK},
        native_library_lifetime_fixture::Fixture,
    };
    use cuteafd_loader_ergo::families::ergo::{replies::{ErgoPartialPolicy, ReplyInputs}, NativeSparkFormat};

    let make_entry = |format: PartialFormat| {
        let out_dtype = if format == PartialFormat::Bf16 { "bfloat16" } else { "uint8" };
        let out_shape = format!(
            "[region_rows,{ERGO_TOPK},{}]",
            if format == PartialFormat::Bf16 { ERGO_HIDDEN } else { format.row_bytes() }
        );
        serde_json::json!({
            "name": Exl3RotPartial::program_name(format),
            "op": "ergo_exl3_rot_partial",
            "pointers": [
                {"name": "fc2", "dtype": "bfloat16", "shape": format!("[rows,{ERGO_TOPK},{ERGO_HIDDEN}]"), "role": "in"},
                {"name": "svh", "dtype": "float16", "shape": format!("[local_experts,{ERGO_HIDDEN}]"), "role": "in"},
                {"name": "ids", "dtype": "int32", "shape": format!("[rows,{ERGO_TOPK}]"), "role": "in"},
                {"name": "expert_map", "dtype": "int32", "shape": "[experts]", "role": "in"},
                {"name": "row_map", "dtype": "uint32", "shape": "[region_rows]", "role": "in"},
                {"name": "out", "dtype": out_dtype, "shape": out_shape, "role": "out"},
                {"name": "nonfinite_flag", "dtype": "uint32", "shape": "[1]", "role": "inout"},
            ],
            "scalars": [
                {"name": "region_rows", "type": "int32"},
                {"name": "rows", "type": "int32"},
                {"name": "local_experts", "type": "int32"},
                {"name": "experts", "type": "int32"},
            ],
            "scratch_bytes_at_capacity": {},
            "capacity_rows": 64,
            "geometry": {
                "width": ERGO_HIDDEN,
                "topk": ERGO_TOPK,
                "format": format.record(),
                "rotated": true,
                "row_bytes": format.row_bytes(),
                "fc2_dtype": "bf16",
                "check_nonfinite": true,
                "max_region_rows": 64,
            },
        })
    };

    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.configure_memory(&library, 0, 256 << 20)?;
    fixture.configure_device_flags(&library, 0)?;
    fixture.immediate_copies(&library)?;
    library.cuda_set_device(0)?;
    let entries: Vec<_> = PartialFormat::ALL.into_iter().map(make_entry).collect();
    fixture.register_programs(&library, &entries)?;
    let programs = library.programs()?.with_manifest_value(serde_json::json!({
        "programs": entries,
    }))?;

    let plan_dir = tempfile::tempdir()?;
    let m1 = plan_dir.path().join("m1");
    std::fs::create_dir_all(&m1)?;
    std::fs::write(
        m1.join("v41_exl3.json"),
        serde_json::to_vec(&serde_json::json!({
            "capacity": 1,
            "decode_capacity": true,
            "tile": [64, 128, 64, 128],
            "direct": false,
        }))?,
    )?;
    let make_worker = |units: usize, owner: ExecutionOwner| -> Result<Exl3Worker<'_>> {
        let mut worker = Exl3Worker {
            stream: LoadStream { library: &library, raw: library.cuda_stream_create()? },
            waves: None,
            singleton_input_done: None,
            timing: None,
            worker_timing: None,
            executions: Vec::new(),
            segments: None,
            selection: Exl3Selection::Ladder { programs: Exl3Exports::default().programs(), prefill: false, exact_prefill: false,
                row_policy: Exl3RowPolicy::Nearest,
                reduction_plan: Exl3ReductionPlan::new(std::slice::from_ref(&m1))? },
            input_format: Exl3InputFormat::Fp8K32,
            capacity: 16,
            inputs: [
                DeviceAllocation::new(&library, 64, crate::shared::memory::TEST)?,
                DeviceAllocation::new(&library, 64, crate::shared::memory::TEST)?,
                DeviceAllocation::new(&library, 64, crate::shared::memory::TEST)?,
            ],
            arena: Exl3Workspace::empty(),
            segment_slab: None,
            planned_budget: 0,
            staging: vec![HostAllocation::new(&library, 128, crate::shared::memory::TEST)?],
            weights_offset: 64,
            host_path: HostPath::Async,
            route_dump: None,
            library: &library,
            layer_ids: vec![1],
            layer: 0,
            executor_id: 1,
            first_expert: 0,
            deferred: false,
            pending: crate::shared::experts::execution::timing::PendingUnits::new(&library, 1)?,
            epilogue: Exl3Epilogue::PartialReplies,
            partial: None,
            reply_fused: None,
            weights: Rc::new(Vec::new()),
            segments_directory: None,
            staged_plane: None,
            timing_units: Default::default(),
        };
        worker.defer(units, 16, owner)?;
        Ok(worker)
    };

    let policy = ErgoPartialPolicy::resolve(ReplyInputs {
        formats: SparkReplyFormats {
            prefill: Some(SparkReplyFormat::I8),
            decode: Some(SparkReplyFormat::Bf16),
        },
        transform: Some(cuteafd_core::spark_reply::SparkReplyTransform::Off),
        experts: NativeSparkFormat::Exl3,
        sidecar: cuteafd_loader_ergo::families::ergo::replies::SidecarState::Absent,
        spark_exl3: cuteafd_core::ErgoSparkExl3Mode::Rank,
    })?;
    let decode_reply = crate::shared::experts::exl3::ergo::Reply::spark(policy, false);
    let prefill_reply = crate::shared::experts::exl3::ergo::Reply::spark(policy, true);

    // Decode-depth (capacity 1) worker installs a 1-slot checked epilogue and rejects mismatched depths.
    let mut decode_worker = make_worker(1, ExecutionOwner::Decode(0))?;
    assert_eq!(decode_worker.pending.slots(), 1);
    let wrong_decode = PartialEpilogue::load_ergo(&library, &programs, 16, 4, decode_reply, None)?;
    assert!(decode_worker.install_partial_epilogue(wrong_decode).is_err());
    let ok_decode = PartialEpilogue::load_ergo(&library, &programs, 16, 1, decode_reply, None)?;
    decode_worker.install_partial_epilogue(ok_decode)?;
    assert!(decode_worker.defer(2, 16, ExecutionOwner::Prefill).is_err());

    // Shallower prefill (capacity 2) and full prefill (capacity 4) queues accept only exact matches.
    for (depth, wrong_depth) in [(2usize, 4usize), (4usize, 2usize)] {
        let mut prefill_worker = make_worker(depth, ExecutionOwner::Prefill)?;
        assert_eq!(prefill_worker.pending.slots(), depth);
        let wrong = PartialEpilogue::load_ergo(&library, &programs, 16, wrong_depth, prefill_reply, None)?;
        assert!(prefill_worker.install_partial_epilogue(wrong).is_err());
        let ok = PartialEpilogue::load_ergo(&library, &programs, 16, depth, prefill_reply, None)?;
        prefill_worker.install_partial_epilogue(ok)?;
    }
    Ok(())
}

#[test]
fn merged_waves_stage_only_the_programs_own_ingress_and_reply_precision() -> Result<()> {
    use cuteafd_transport::ExpertV2Dtype::*;
    // BF16 sums from FP8 K32 wire rows, or native FP32 sums from BF16 rows (#662).
    assert_eq!(Exl3Worker::segment_dtypes(2, Exl3InputFormat::Fp8K32)?, (Bf16, Fp8E4m3Ue8m0K32));
    assert_eq!(Exl3Worker::segment_dtypes(4, Exl3InputFormat::Bf16)?, (F32, Bf16));
    for (bytes, format) in [(2, Exl3InputFormat::Bf16), (4, Exl3InputFormat::Fp8K32), (1, Exl3InputFormat::Bf16)] {
        assert!(Exl3Worker::segment_dtypes(bytes, format).is_err(), "{bytes}-byte replies");
    }
    let source = include_str!("../worker.rs");
    let stage = &source[source.find("    fn stage(&mut self").unwrap()..];
    let stage = &stage[..stage.find("\n    }\n").unwrap()];
    assert!(stage.contains("Self::segment_dtypes(program.output_element_bytes(), self.input_format)?"));
    assert!(stage.find("request.output_dtype() != reply").unwrap() < stage.find("waves.stage(").unwrap());
    assert!(stage.find("request.input_dtype() != ingress").unwrap() < stage.find("waves.stage(").unwrap());
    // The staged plane and the segments modules use the worker's own ingress.
    let prepare = &source[source.find("pub fn prepare_waves(").unwrap()..];
    let prepare = &prepare[..prepare.find("\n    }\n").unwrap()];
    assert!(prepare.contains("Exl3Modules::load(self.library, &directory, self.input_format)?"));
    assert!(prepare.contains("let row = Self::wire_row_bytes(self.input_format);"));
    assert!(prepare.contains("Self::validate_segments_qualification("));
    let validate = &source[source.find("fn validate_segments_qualification(").unwrap()..];
    let validate = &validate[..validate.find("\n    }\n").unwrap()];
    assert!(validate.contains("qualified_fp32("));
    Ok(())
}

#[test]
fn segments_program_follows_the_workers_ingress() -> Result<()> {
    let root = tempfile::tempdir()?;
    let program = root.path().join(format!("m{}-segments", cuteafd_core::spark_executions::SEGMENT_MAX_ROWS));
    std::fs::create_dir_all(&program)?;
    let write = |input: &str, output: &str| -> Result<()> {
        let geometry = cuteafd_core::ExpertGeometry::ERNIE55_FLASH;
        let spec = cuteafd_core::spark_executions::Exl3SegmentGeometry::for_spark(geometry.hidden, 1024,
            geometry.topk, geometry.experts);
        let (offsets, _) = spec.layout(spec.maximum).unwrap();
        let regions: Vec<_> = cuteafd_core::spark_executions::EXL3_SEGMENT_REGIONS.into_iter().zip(offsets)
            .zip(spec.regions(spec.maximum).unwrap())
            .map(|((name, offset), bytes)| serde_json::json!({"name":name, "offset":offset, "bytes":bytes})).collect();
        std::fs::write(program.join("v41_exl3.json"), serde_json::to_vec(&serde_json::json!({
            "schema":"cuteafd.v41-exl3-aot.v1", "output_dtype":output, "sparkinfer_revision":"test",
            "hidden":geometry.hidden, "intermediate":1024, "experts":geometry.experts, "capacity":spec.maximum,
            "top_k":geometry.topk, "bits":[4,5], "swiglu_limit":null, "direct":false, "sms":48, "blocks_per_sm":1,
            "buffers":{}, "objects":[], "route_block":spec.block, "row_addresses":true, "input_format":input,
            "segment_geometry":spec, "segment_scratch_regions":regions,
            "trellis_lut":{"file":"lut","bytes":cuteafd_core::spark_executions::Exl3SegmentGeometry::LUT_BYTES,"sha256":"test"}
        }))?)?;
        Ok(())
    };
    let selected = |format| Exl3Worker::segments_directory_for_input(root.path(), Exl3Epilogue::Sum, format,
        super::super::execution::Exl3Prefill::A16);
    write("bf16", "fp32")?;
    assert_eq!(selected(Exl3InputFormat::Bf16), Some(program.clone()));
    assert_eq!(selected(Exl3InputFormat::Fp8K32), None, "a wire worker never stages BF16 rows");
    assert!(Exl3Worker::segments_directory_for_input(root.path(), Exl3Epilogue::PartialReplies,
        Exl3InputFormat::Bf16, super::super::execution::Exl3Prefill::A16).is_none());
    write("e4m3_k32", "bf16")?;
    assert_eq!(selected(Exl3InputFormat::Fp8K32), Some(program.clone()));
    assert_eq!(selected(Exl3InputFormat::Bf16), None, "BF16 units never requantize into a wire program");
    // An unreadable program stays selected so loading it fails loudly.
    write("e4m3_k32", "fp32")?;
    assert_eq!(selected(Exl3InputFormat::Bf16), Some(program.clone()));
    Ok(())
}

fn ling_layout(layer: usize, world: usize, rank: usize) -> cuteafd_loader_placement::V41Exl3Residency {
    let slice = cuteafd_loader_ling3::families::ling3::routed::layer_slice(
        &crate::shared::experts::ling_banks::tests::official(), layer, world, rank).unwrap();
    cuteafd_loader_placement::V41Exl3Residency {
        layer: cuteafd_loader_placement::V41Exl3Layer::Backbone(layer), world, rank, ep_groups: 1, ep_rank: 0,
        codebook: cuteafd_loader_io::Exl3Codebook::Mul1, ergo_unit_major: false, ergo_spark_grouped: false, fitq2_abi: Default::default(),
        partial_residency: false, resident_bitset: None,
        ling_slice: Some(slice), intermediate_start: slice.first, experts: 512, intermediate: slice.width,
        tiers: vec![4], projection_counts: vec![[512; 3]], unit_map: None, buffers: vec![], loads: vec![],
    }
}

#[test]
fn ling_banks_keep_each_rotated_window_and_refuse_unchecked_slices() -> Result<()> {
    // TP3 rotates 384/512 windows across layers; each stays its own checked shard.
    let make = || (62..=66).map(|layer| ling_layout(layer, 3, 1)).collect::<Vec<_>>();
    let layouts = make();
    assert!(layouts.windows(2).any(|pair| pair[0].intermediate_start != pair[1].intermediate_start
        || pair[0].intermediate != pair[1].intermediate));
    assert_eq!(Exl3Worker::resident_layers_for(&layouts, true)?, (62..=66).collect::<Vec<_>>());
    // A legacy ladder owner never binds Ling layouts.
    assert!(Exl3Worker::resident_layers(&layouts).is_err());
    for change in 0..6 {
        let mut layouts = make();
        let second = &mut layouts[1];
        match change {
            0 => second.intermediate_start += 128,
            1 => second.intermediate += 128,
            2 => second.ling_slice = None,
            3 => second.ling_slice.as_mut().unwrap().layer += 1,
            4 => second.rank = 2,
            _ => second.tiers = vec![4, 5],
        }
        assert!(Exl3Worker::resident_layers_for(&layouts, true).is_err(), "{change}");
    }
    // Ordinary layouts are not Ling class banks.
    let legacy = [sparse_layout(cuteafd_loader_placement::V41Exl3Layer::Backbone(13))];
    assert!(Exl3Worker::resident_layers_for(&legacy, true).is_err());
    Ok(())
}

#[test]
fn ling_banks_select_the_layers_bank_and_the_smallest_covering_program() -> Result<()> {
    // Layers 60..=67 on one rank: once0 below 64, post10 from it.
    let banks = Exl3Banks::new(vec![80], 8, &[vec![0, 1, 2, 3], vec![4, 5, 6, 7]])?;
    let selection = Exl3Selection::Banks(banks);
    for rows in [1, 16, 64, 65, 80] {
        assert_eq!(selection.select(3, rows, std::iter::empty())?, (0, 3), "{rows}");
        assert_eq!(selection.select(4, rows, std::iter::empty())?, (1, 0), "{rows}");
        assert_eq!(selection.select(7, rows, std::iter::empty())?, (1, 3), "{rows}");
    }
    for rows in [0, 81, 128] {
        let error = selection.select(3, rows, std::iter::empty()).unwrap_err();
        assert!(matches!(error.downcast_ref(), Some(Exl3BankError::Rows { .. })), "{rows}: {error:#}");
    }
    assert!(selection.select(8, 1, std::iter::empty()).is_err());
    // A wide prefill owner keeps m80 for units it covers; its executions are capacity-major.
    let wide = Exl3Banks::new(vec![80, 2752], 8, &[vec![0, 1, 2, 3], vec![4, 5, 6, 7]])?;
    for (rows, once, post) in [(1, 0, 1), (80, 0, 1), (81, 2, 3), (1024, 2, 3), (2752, 2, 3)] {
        assert_eq!((wide.select(3, rows)?, wide.select(4, rows)?), ((once, 3), (post, 0)), "{rows}");
    }
    assert!(wide.select(3, 2753).is_err() && wide.select(3, 0).is_err());
    for capacities in [vec![], vec![0], vec![2752, 80], vec![80, 80]] {
        assert!(Exl3Banks::new(capacities.clone(), 1, &[vec![0]]).is_err(), "{capacities:?}");
    }
    // Interleaved rotated banks keep absolute order and local positions.
    let interleaved = Exl3Banks::new(vec![80], 5, &[vec![0, 2, 4], vec![1, 3]])?;
    assert_eq!(interleaved.bindings, [(0, 0), (1, 0), (0, 1), (1, 1), (0, 2)]);
    for groups in [vec![vec![0, 1], vec![1, 2]], vec![vec![0, 1]], vec![vec![0, 1, 2], vec![]],
        vec![vec![1, 0], vec![2]], vec![vec![0, 1], vec![2, 3]]] {
        assert!(Exl3Banks::new(vec![80], 3, &groups).is_err(), "{groups:?}");
    }
    Ok(())
}

#[test]
fn ling_class_banks_share_one_workspace_at_their_widest_buffers() -> Result<()> {
    // The TP4 m80 exports: FC1 planes scale with the bank's width, the output does not.
    let manifest = |width: u64, activation: &str| serde_json::json!({"capacity": 80, "activation": activation,
        "hidden": 4096, "trellis_lut": {"bytes": 1024}, "buffers": {
            "output": {"bytes": 655360, "dtype": "torch.bfloat16", "allocation": "output", "zero_on_create": false},
            "fc1": {"bytes": 640 * width * 4, "dtype": "torch.float16", "allocation": "fc1", "zero_on_create": false},
            "workspace": {"bytes": 776, "dtype": "torch.int32", "allocation": "workspace", "zero_on_create": true}}});
    let same = [manifest(256, "silu"), manifest(256, "silu_post_clamp")];
    assert_eq!(Exl3Worker::bank_workspace(&same)?, same[0]);
    let banks = [manifest(256, "silu"), manifest(256, "silu_post_clamp"), manifest(384, "silu"),
        manifest(384, "silu_post_clamp")];
    let shared = Exl3Worker::bank_workspace(&banks)?;
    assert_eq!(shared["buffers"], banks[2]["buffers"]);
    // The arena counts once at the widest width; every bank keeps its zeroed counters and LUT.
    let plan = |banks: &[serde_json::Value]| -> Result<usize> {
        Exl3Worker::bank_workspace(banks)?;
        Exl3Workspace::plan_banks(banks, Exl3InputFormat::Bf16, Exl3Epilogue::Sum)
    };
    let (arena, private) = (655360 + 640 * 384 * 4, 776 + 1024);
    assert_eq!(plan(&banks)?, arena + 4 * private);
    let wide = banks.iter().map(|bank| {
        let mut program = bank.clone();
        program["capacity"] = 2752.into();
        program["buffers"]["output"]["bytes"] = (2752 * 4096 * 2).into();
        program
    }).collect::<Vec<_>>();
    Exl3Worker::bank_workspace(&wide)?;
    let programs = [&banks[..], &wide[..]].concat();
    assert_eq!(Exl3Workspace::plan_banks(&programs, Exl3InputFormat::Bf16, Exl3Epilogue::Sum)?,
        2752 * 4096 * 2 + 640 * 384 * 4 + 8 * private);
    let reversed: Vec<_> = banks.iter().rev().cloned().collect();
    assert_eq!(plan(&reversed)?, plan(&banks)?);
    let changed = |name: &str, key: &str, value: serde_json::Value| {
        let mut other = banks[1].clone();
        other["buffers"][name][key] = value;
        other
    };
    let mut capacity = banks[1].clone();
    capacity["capacity"] = 64.into();
    let mut extra = banks[1].clone();
    extra["buffers"]["fc3"] = extra["buffers"]["fc1"].clone();
    for other in [changed("fc1", "dtype", "torch.bfloat16".into()), changed("fc1", "allocation", "output".into()),
        changed("workspace", "zero_on_create", false.into()), changed("fc1", "bytes", serde_json::Value::Null),
        capacity, extra] {
        assert!(Exl3Worker::bank_workspace(&[banks[0].clone(), other]).is_err());
    }
    assert!(Exl3Worker::bank_workspace(&[]).is_err());
    Ok(())
}

/// The worker's own sizing of both owners, on the exporter's buffer tables (#755 job 15359, every
/// 2-, 3- and 4-Spark width), equals the coordinator's charge. Boot refuses any difference.
#[test]
fn ling_owner_plans_match_the_coordinator_charge() -> Result<()> {
    use crate::shared::experts::ling_banks::{tests as fixtures, LingBankStore};
    use cuteafd_loader_ling3::{families::ling3::{routed::{LingRoutedFormat, LingRoutedRole}, workspace},
        plan::families::ling3::spark_executions};
    const CHILD: &str = "CUTEAFD_TEST_LING_OWNER_PLANS";
    if std::env::var_os(CHILD).is_none() {
        // The plan reads the process expert geometry, so it runs in its own process.
        let output = std::process::Command::new(std::env::current_exe()?).env(CHILD, "1")
            .args(["--exact", "shared::experts::exl3::worker::tests::ling_owner_plans_match_the_coordinator_charge"])
            .output()?;
        let text = String::from_utf8_lossy(&output.stdout);
        assert!(output.status.success() && text.contains("1 passed"), "{text}{}", String::from_utf8_lossy(&output.stderr));
        return Ok(());
    }
    let geometry = cuteafd_core::ExpertGeometry::ling3("once0-v1").map_err(anyhow::Error::msg)?;
    cuteafd_core::set_expert_geometry(geometry).map_err(|previous| anyhow::anyhow!("geometry {previous:?}"))?;
    let buffers = serde_json::from_str(include_str!("ling_bank_buffers.json"))?;
    for (world, decode, wide) in [(2, 20_585_252, 340_857_876), (3, 20_103_476, 323_969_076),
        (4, 19_611_956, 307_060_788)] {
        let banks = fixtures::all_layers(LingRoutedRole::Spark, LingRoutedFormat::Exl3K45Mul1, world);
        let kit = fixtures::write_spark_programs(&banks, &buffers);
        let store = LingBankStore::open(&kit.manifest, LingRoutedRole::Spark, &banks)?;
        let plan = |compiled| Ok::<_, anyhow::Error>(Exl3Worker::plan_banks(&banks, &store, world, compiled)?.budget);
        assert_eq!((plan(80)?, plan(2752)?), (decode, wide), "TP{world}");
        assert!(plan(1024).is_err(), "no such program");
        for (unit, prefill) in [(64, decode), (1024, wide), (2752, wide)] {
            let charged = workspace::spark_k4_workspace(&banks, &spark_executions(64, unit, 3)?)?;
            assert_eq!(charged.device_bytes, (decode + prefill) as u64, "TP{world} unit {unit}");
        }
    }
    Ok(())
}

/// Validate the single-tier storage against the actual K45 export and compare
/// its private/shared workspace plan with the coordinator's SM121 census.
#[test]
#[ignore = "needs CUTEAFD_LING3_K4_SNAPSHOT and CUTEAFD_LING3_BANK_TP{2,4} linked roots"]
fn installed_ling_k4_class_banks_match_residency_and_workspace() -> Result<()> {
    use cuteafd_loader_ling3::{families::ling3::Ling3Config, families::ling3::workspace};
    use cuteafd_loader_placement::V41Exl3Layer;
    use cuteafd_loader_plan::plan::PlanInput;
    let input = cuteafd_loader::plan::open(Path::new(&std::env::var("CUTEAFD_LING3_K4_SNAPSHOT")?))?;
    let cfg = Ling3Config::from_hf(&input.checkpoint().config)?;
    let catalog = input.expert_catalog()?;
    let executions = cuteafd_loader_ling3::plan::families::ling3::spark_executions(64, 64, 3)?;
    for world in [2, 4] {
        let root = std::env::var(format!("CUTEAFD_LING3_BANK_TP{world}"))?;
        let ranks = cuteafd_loader_ling3::plan::experts::ling::LingRoutedCatalog::from_catalog(catalog)
            .context("Ling Spark banks")?.spark_banks(world, &cfg.routed_layers())?;
        for (rank, banks) in ranks.iter().enumerate() {
            let mut manifests = Vec::new();
            for key in banks.required() {
                let dir = Path::new(&root).join(key.artifact_directory());
                let (layer, _) = banks.layers().find(|(_, binding)| binding.key == *key).context("bank layer")?;
                let layout = catalog.exl3_spark_residency(V41Exl3Layer::Backbone(layer), world, rank)?;
                Exl3Execution::validate_planned_residency(&dir, &layout, key.class().expert_geometry())?;
                manifests.push(serde_json::from_slice(&std::fs::read(dir.join("v41_exl3.json"))?)?);
            }
            Exl3Worker::bank_workspace(&manifests)?;
            let bytes = Exl3Workspace::plan_banks(&manifests, Exl3InputFormat::Bf16, Exl3Epilogue::Sum)?;
            let charged = workspace::spark_k4_workspace(banks, &executions)?;
            assert_eq!(charged.device_bytes, 2 * (bytes as u64 + 80 * (4096 * 2 + 8 * 8)));
            assert_eq!(charged.pinned_bytes, 4 * 64 * 8 * 8);
        }
    }
    Ok(())
}

/// Exporter-only gate: Ling's m80 and m2752 raw A16 manifest inventories.
/// No dynamic libraries, CUDA context or checkpoint required.
#[test]
#[ignore = "needs CUTEAFD_LING3_TP4_MANIFESTS containing #755 exported manifests"]
fn ling_tp4_prefill_and_decode_manifest_owners_match() -> Result<()> {
    use crate::shared::experts::ling_banks;
    use cuteafd_loader_ling3::families::ling3::{routed::{LingRoutedFormat, LingRoutedRole}, workspace};
    let root = std::env::var("CUTEAFD_LING3_TP4_MANIFESTS")?;
    let banks = ling_banks::tests::all_layers(LingRoutedRole::Spark, LingRoutedFormat::Exl3K45Mul1, 4);
    let mut programs = Vec::new();
    let mut total = 0;
    for rows in [80, 2752] {
        let start = programs.len();
        for &key in banks.required() {
            let class = key.class().tag();
            let width = key.width();
            let name = if rows == 80 { format!("tp4-w{width}-{class}-m80.json") }
                else { format!("w{width}-{}-m2752.json", class.trim_end_matches("-v1")) };
            let meta = serde_json::from_slice(&std::fs::read(Path::new(&root).join(name))?)?;
            assert_eq!(ling_banks::exl3_bank_key(&meta, 4, rows)?, key);
            programs.push(meta);
        }
        Exl3Worker::bank_workspace(&programs[start..])?;
        let scratch = Exl3Workspace::plan_banks(&programs, Exl3InputFormat::Bf16, Exl3Epilogue::Sum)?;
        let device = scratch + rows * (4096 * 2 + 8 * 8);
        assert_eq!(device, if rows == 80 { 19_611_956 } else { 307_060_788 });
        total += device as u64;
    }
    let mut owners = cuteafd_loader_ling3::plan::families::ling3::spark_executions(64, 64, 3)?;
    owners.prefill.compiled_capacity = 2752;
    owners.prefill.capacity = 2752;
    owners.prefill.unit_rows = 2752;
    assert_eq!(workspace::spark_k4_workspace(&banks, &owners)?.device_bytes, total);
    Ok(())
}

/// Pure-CPU regression for #910: ML4 TP5 prefill (`m2752`, 3 waves) shares one
/// backing slab between singleton scratch (+ `shared.wire`) and `m8192-segments`
/// and aliases `inputs[0]` onto `staged_units`, matching `ml4_owner_bytes`
/// byte-for-byte and reclaiming >380 MB/Spark vs additive allocation.
#[test]
fn plan_for_extent_shares_segment_slab_and_matches_ml4_tp5_planner_exact() -> Result<()> {
    use cuteafd_core::{spark_executions::{Exl3SegmentGeometry, EXL3_SEGMENT_REGIONS}, ExecutionOwner, ExpertGeometry, OwnerExtent};
    let rows = cuteafd_loader_plan::plan::layout::spark_slots::exl3_census();
    let row = rows.iter().find(|r| r["family"] == "mistral_large4" && r["world"] == 5)
        .context("ML4 TP5 census row")?;
    let root = tempfile::tempdir()?;
    let capacities = cuteafd_core::Exl3RowPolicy::Nearest.capacities(2752)?;
    let mut dirs = Vec::new();
    for &cap in &capacities {
        let mut meta = row["manifests"].as_array().unwrap().iter()
            .find(|m| m["capacity"].as_u64() == Some(u64::from(cap))).unwrap().clone();
        meta["decode_capacity"] = serde_json::json!(cap <= 80);
        meta["tile"] = serde_json::json!([64, 128, 64, 128]);
        meta["direct"] = serde_json::json!(false);
        let dir = root.path().join(format!("m{cap}"));
        std::fs::create_dir(&dir)?;
        std::fs::write(dir.join("v41_exl3.json"), serde_json::to_vec(&meta)?)?;
        dirs.push(dir);
    }
    let ml4 = ExpertGeometry::MISTRAL_LARGE4;
    let seg_spec = Exl3SegmentGeometry::for_spark(ml4.hidden, 1280, ml4.topk, ml4.experts);
    let (offsets, _) = seg_spec.layout(seg_spec.maximum).unwrap();
    let regions: Vec<_> = EXL3_SEGMENT_REGIONS.into_iter().zip(offsets)
        .zip(seg_spec.regions(seg_spec.maximum).unwrap())
        .map(|((name, offset), bytes)| serde_json::json!({"name": name, "offset": offset, "bytes": bytes}))
        .collect();
    let seg_dir = root.path().join(format!("m{}-segments", seg_spec.maximum));
    std::fs::create_dir(&seg_dir)?;
    std::fs::write(seg_dir.join("v41_exl3.json"), serde_json::to_vec(&serde_json::json!({
        "schema": "cuteafd.v41-exl3-aot.v1", "output_dtype": "bf16", "sparkinfer_revision": "test",
        "hidden": ml4.hidden, "intermediate": 1280, "experts": ml4.experts, "capacity": seg_spec.maximum,
        "top_k": ml4.topk, "bits": [3, 4], "swiglu_limit": null, "direct": false, "sms": 48, "blocks_per_sm": 1,
        "buffers": {}, "objects": [], "route_block": seg_spec.block, "row_addresses": true,
        "input_format": "e4m3_k32", "segment_geometry": seg_spec, "segment_scratch_regions": regions,
        "trellis_lut": {"file": "lut", "bytes": Exl3SegmentGeometry::LUT_BYTES, "sha256": "test"}
    }))?)?;

    let prefill = OwnerExtent {
        owner: ExecutionOwner::Prefill, capacity: 2752, compiled: 2752, staging_rows: 2752, buffered_units: 3,
    };
    let decode = OwnerExtent {
        owner: ExecutionOwner::Decode(0), capacity: 64, compiled: 80, staging_rows: 64, buffered_units: 1,
    };
    let combined = Exl3Workspace::plan_with_segment(
        &dirs, Exl3InputFormat::Fp8K32, Exl3Epilogue::Sum, &seg_dir, prefill.segment_rows().unwrap())?;
    let planned_prefill = cuteafd_loader_plan::plan::layout::spark_slots::ml4_owner_bytes(5, prefill)?;
    let planned_decode = cuteafd_loader_plan::plan::layout::spark_slots::ml4_owner_bytes(5, decode)?;
    assert_eq!(combined as u64 + Exl3SegmentGeometry::LUT_BYTES, planned_prefill.scratch);
    let total_device = planned_prefill.scratch + planned_prefill.io + planned_decode.scratch + planned_decode.io;
    assert_eq!(total_device, 511_542_828, "exact ML4 TP5 3-wave Spark workspace bytes");
    // Unshared baseline was 891,846,200 B; shared slab + shared wire + aliased plane saves 380.30 MB/Spark.
    assert_eq!(891_846_200 - total_device, 380_303_372);
    Ok(())
}

/// Pure-CPU runtime verification of `Exl3Workspace::with_segment_slab` over the
/// CPU `NativeLibrary` fixture: proves every singleton buffer view is 256-byte
/// aligned, pairwise disjoint, in-bounds of the shared slab, strictly disjoint
/// from `"workspace"` (both when everything fits before `"workspace"` and when
/// large buffers overflow after `"workspace"` on Kimi TP6 576/1088 rows and
/// FITQ A8), and fails closed if a segments manifest declares any other
/// `zero_on_create` buffer.
#[test]
fn shared_segment_slab_disjoint_from_workspace_and_refuses_extra_zeroed_regions() -> Result<()> {
    use cuteafd_core::spark_executions::{Exl3SegmentGeometry, FitqA8SegmentExtents};
    use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
    use cuteafd_loader_placement::serving_capacity::Exl3WorkspaceLayout;

    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.configure_memory(&library, 0, 2 << 30)?;
    fixture.extent_only(&library)?;
    library.cuda_set_device(0)?;

    let census = cuteafd_loader_plan::plan::layout::spark_slots::exl3_census();
    let check_case = |family: &str, world: u64, geometry: cuteafd_core::ExpertGeometry, seg_width: u32,
                      unit: u32, seg_rows: u32, fitq_a8: Option<FitqA8SegmentExtents>| -> Result<(usize, usize)> {
        let row = census.iter().find(|r| r["family"] == family && r["world"] == world)
            .with_context(|| format!("missing census row for {family} TP{world}"))?;
        let capacities = cuteafd_core::Exl3RowPolicy::for_geometry(geometry).capacities(unit as usize)?;
        let root = tempfile::tempdir()?;
        let mut dirs = Vec::new();
        let mut manifests = Vec::new();
        for &cap in &capacities {
            let mut meta = row["manifests"].as_array().unwrap().iter()
                .find(|m| m["capacity"].as_u64() == Some(u64::from(cap))).unwrap().clone();
            meta["decode_capacity"] = serde_json::json!(cap <= 80);
            meta["tile"] = serde_json::json!([64, 128, 64, 128]);
            meta["direct"] = serde_json::json!(false);
            let dir = root.path().join(format!("m{cap}"));
            std::fs::create_dir(&dir)?;
            std::fs::write(dir.join("v41_exl3.json"), serde_json::to_vec(&meta)?)?;
            dirs.push(dir);
            manifests.push(meta);
        }
        let mut seg_spec = Exl3SegmentGeometry::for_spark(geometry.hidden, seg_width, geometry.topk, geometry.experts);
        seg_spec.fitq_a8 = fitq_a8;
        let (seg_layout_max, _) = seg_spec.named_layout(seg_spec.maximum).unwrap();
        let regions: Vec<_> = seg_layout_max.iter()
            .map(|&(name, offset, bytes)| serde_json::json!({"name": name, "offset": offset, "bytes": bytes}))
            .collect();
        let ws_max_bytes = seg_layout_max.iter().find(|&&(n, _, _)| n == "workspace").unwrap().2;
        let mut seg_json = serde_json::json!({
            "schema": "cuteafd.v41-exl3-aot.v1", "output_dtype": "bf16", "sparkinfer_revision": "test",
            "hidden": geometry.hidden, "intermediate": seg_width, "experts": geometry.experts,
            "capacity": seg_spec.maximum, "top_k": geometry.topk,
            "bits": if fitq_a8.is_some() { serde_json::json!([4, 1046]) } else { serde_json::json!([3, 4]) },
            "swiglu_limit": null, "direct": false, "sms": 48, "blocks_per_sm": 1,
            "buffers": {
                "workspace": {"bytes": ws_max_bytes, "dtype": "torch.int32", "allocation": "workspace", "zero_on_create": true}
            },
            "objects": [], "route_block": seg_spec.block, "row_addresses": true,
            "input_format": if fitq_a8.is_some() { "bf16" } else { "e4m3_k32" },
            "segment_geometry": seg_spec, "segment_scratch_regions": regions,
            "trellis_lut": {"file": "lut", "bytes": Exl3SegmentGeometry::LUT_BYTES, "sha256": "test"}
        });
        if let Some(a8) = fitq_a8 {
            seg_json["codebook"] = serde_json::json!("fitq");
            seg_json["fitq_abi"] = 1.into();
            seg_json["activations"] = serde_json::json!("a8");
            seg_json["fitq_ws_a8"] = serde_json::json!({
                "abi_version": super::super::fitq_ws_a8::ABI_VERSION,
                "schedule": "fused", "accum_bits": 32, "workspace_words": ws_max_bytes / 4,
                "tok_exp_off": 16_778_752, "in_kernel_finalize": true, "activated_stride_bytes": a8.activated_stride_bytes,
                "sum_input": {"buffer": "fc2", "offset_bytes": 0}, "zero_initialized": true,
                "exclusive_owner": true, "prefill_only": true, "shared_fc1_rotation": true, "fc2_split_rows": 6144
            });
        }
        let seg_dir = root.path().join(format!("m{}-segments", seg_spec.maximum));
        std::fs::create_dir(&seg_dir)?;
        std::fs::write(seg_dir.join("v41_exl3.json"), serde_json::to_vec(&seg_json)?)?;

        let planned = Exl3Workspace::plan_with_segment(&dirs, Exl3InputFormat::Fp8K32, Exl3Epilogue::Sum, &seg_dir, seg_rows)?;
        let (workspace, slab) = Exl3Workspace::with_segment_slab(
            &library, &dirs, Exl3InputFormat::Fp8K32, Exl3Epilogue::Sum, &seg_dir, seg_rows)?;
        let layout = Exl3WorkspaceLayout::from_manifests(&manifests, true, Exl3Epilogue::Sum)?;
        let (seg_layout_live, seg_total_live) = seg_spec.named_layout(seg_rows).unwrap();
        assert_eq!(planned as u64, layout.combined_with_segment(&seg_layout_live, seg_total_live)?);
        assert_eq!(workspace.bytes(), slab.buffer.bytes);
        assert_eq!(layout.private_bytes()? + slab.buffer.bytes as u64, planned as u64);

        let slab_base = slab.buffer.ptr as usize;
        let slab_end = slab_base + slab.buffer.bytes;
        let ws_live = seg_layout_live.iter().find(|&&(n, _, _)| n == "workspace").unwrap();
        let ws_start = slab_base + usize::try_from(ws_live.1)?;
        let ws_end = ws_start + usize::try_from(ws_live.2.div_ceil(256) * 256)?;
        let mut ranges = Vec::new();
        for (name, bytes, _) in layout.shared_owners() {
            let buf = workspace.buffer(name).with_context(|| format!("missing shared view {name}"))?;
            let start = buf.ptr as usize;
            let end = start + buf.bytes;
            assert_eq!(buf.bytes, usize::try_from(bytes)?, "{name} byte length");
            assert_eq!(start % 256, 0, "{name} must be 256-byte aligned");
            assert!(start >= slab_base && end <= slab_end, "{name} escaped shared slab");
            assert!(end <= ws_start || start >= ws_end,
                "{name} [{start:#x}..{end:#x}) overlaps segment workspace [{ws_start:#x}..{ws_end:#x})");
            ranges.push((start, end, name.to_owned()));
        }
        ranges.sort_unstable();
        for pair in ranges.windows(2) {
            assert!(pair[0].1 <= pair[1].0, "shared views {} and {} overlap", pair[0].2, pair[1].2);
        }

        // Adding any extra zero_on_create buffer must fail closed on both plan and allocation paths.
        seg_json["buffers"]["fc1_scratch"] = serde_json::json!({
            "bytes": 4, "dtype": "torch.int32", "allocation": "fc1_scratch", "zero_on_create": true
        });
        std::fs::write(seg_dir.join("v41_exl3.json"), serde_json::to_vec(&seg_json)?)?;
        assert!(Exl3Workspace::plan_with_segment(&dirs, Exl3InputFormat::Fp8K32, Exl3Epilogue::Sum, &seg_dir, seg_rows).is_err());
        assert!(Exl3Workspace::with_segment_slab(&library, &dirs, Exl3InputFormat::Fp8K32, Exl3Epilogue::Sum, &seg_dir, seg_rows).is_err());
        Ok((planned, slab.buffer.bytes))
    };

    // 1. ML4 TP5 (2752 x 2 = 5504): all singleton views fit cleanly before workspace.
    let (_, ml4_slab) = check_case("mistral_large4", 5, cuteafd_core::ExpertGeometry::MISTRAL_LARGE4, 1280, 2752, 5504, None)?;
    assert_eq!(ml4_slab, 439_828_480);
    // 2. Kimi TP6 at 576 rows (1152 merged) and 1088 rows (2176 merged): overflow past workspace stays disjoint and compact.
    let (_, kimi_576_slab) = check_case("kimi_k3", 6, cuteafd_core::ExpertGeometry::KIMI_K3, 512, 576, 1152, None)?;
    assert_eq!(kimi_576_slab, 229_369_856);
    let (_, kimi_1088_slab) = check_case("kimi_k3", 6, cuteafd_core::ExpertGeometry::KIMI_K3, 512, 1088, 2176, None)?;
    assert_eq!(kimi_1088_slab, 411_830_272);
    // 3. FITQ A8 layout (16.8 MB workspace followed by fc2): singleton views skip [ws_start..ws_end) cleanly.
    let a8 = FitqA8SegmentExtents {
        rotation_row_bytes: 6144, rotation_per_token: true,
        activated_stride_bytes: 1360, workspace_words: 4_202_880, fc2_bytes: 414_720,
    };
    let (_, a8_slab) = check_case("mistral_large4", 5, cuteafd_core::ExpertGeometry::MISTRAL_LARGE4, 1280, 256, 512, Some(a8))?;
    assert!(a8_slab > 16_811_520);
    Ok(())
}

/// Pure-CPU verification of `Exl3Worker`'s shared-input aliasing, drop order,
/// host-path `synchronize()`, and GPU event-handoff helpers driven directly on
/// a live `Exl3Worker` over the CPU `NativeLibrary` fixture.
#[test]
fn shared_slab_worker_drop_order_and_event_handoff_invariants() -> Result<()> {
    use crate::shared::experts::execution::{timing::PendingUnits, waves::{Arrival, UnitRoutes, WaveStaging}};
    use cuteafd_core::{ExecutionOwner, OwnerExtent};
    use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
    use cuteafd_transport::{expert::EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16, ExpertProtocolV2Request,
        ExpertProtocolV2RouteEntry, ExpertProtocolV2RowDescriptor, ExpertV2SourceKind};

    // 1. Struct drop-order invariant: `stream` and `waves` must drop before `inputs`,
    //    `arena`, `segment_slab`, and `staged_plane` so copy_stream drains before freeing backing slabs.
    let source = include_str!("../worker.rs");
    let worker_struct = source.split_once("pub struct Exl3Worker<'a> {").unwrap().1
        .split_once("\n}\n").unwrap().0;
    let field_pos = |name: &str| worker_struct.find(&format!("\n    {name}:"))
        .unwrap_or_else(|| panic!("missing field {name} in Exl3Worker"));
    for stream_field in ["stream", "waves"] {
        for backing_field in ["inputs", "arena", "segment_slab", "staged_plane"] {
            assert!(field_pos(stream_field) < field_pos(backing_field),
                "Exl3Worker must drop `{stream_field}` before `{backing_field}`");
        }
    }
    // 2. Wiring invariant in `execute_inner`: calls `upload_singleton_hidden` (which synchronizes
    //    before host `copy_h2d` and gates `copy_d2d_async` on `copy_stream`) before launch, and
    //    calls `release_shared_input_to_waves(used_shared_input)` before `pending.record`.
    let execute_inner = source.split_once("    fn execute_inner(\n").unwrap().1;
    let upload_call = execute_inner.find("self.upload_singleton_hidden(request, hidden_view, decodes)?").unwrap();
    let launch_call = execute_inner.find("execution.launch_layer_into(").unwrap();
    assert!(upload_call < launch_call, "execute_inner must upload/synchronize shared hidden rows before launch");
    let deferred_return = execute_inner.split_once("if self.deferred && destination.is_some() {").unwrap().1
        .split_once("return Ok(());").unwrap().0;
    let release_call = deferred_return.find("self.release_shared_input_to_waves(used_shared_input)?").unwrap();
    let pending_rec = deferred_return.find("self.pending.record(").unwrap();
    assert!(release_call < pending_rec,
        "deferred singleton using shared inputs[0] must release to waves.copy_stream() before pending.record");

    // 3. Live CPU fixture exercise directly through `Exl3Worker`'s real production methods
    //    (`upload_singleton_hidden`, `release_shared_input_to_waves`, `WaveStaging::stage/cancel`,
    //    and `Drop`): removing any synchronize, record, or wait inside `worker.rs` fails this test.
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.configure_memory(&library, 0, 256 << 20)?;
    fixture.configure_device_flags(&library, 0)?;
    fixture.immediate_copies(&library)?;
    library.cuda_set_device(0)?;

    let geometry = cuteafd_core::expert_geometry();
    let hidden = geometry.hidden as usize;
    let row_bytes = hidden + hidden / 32;
    let unit_rows = 4u32;
    let extent = OwnerExtent {
        owner: ExecutionOwner::Prefill,
        capacity: unit_rows,
        compiled: 80,
        staging_rows: unit_rows,
        buffered_units: 3,
    };
    let slice_bytes = unit_rows as usize * row_bytes;
    let inputs0 = DeviceAllocation::new(&library, extent.staged_rows().unwrap() as usize * row_bytes,
        crate::shared::memory::TEST)?;
    let inputs1 = DeviceAllocation::new(&library, unit_rows as usize * geometry.topk as usize * 4,
        crate::shared::memory::TEST)?;
    let inputs2 = DeviceAllocation::new(&library, unit_rows as usize * geometry.topk as usize * 4,
        crate::shared::memory::TEST)?;
    let device = crate::shared::memory::device::Device { library: &library, id: 0 };
    let compute_stream = LoadStream { library: &library, raw: library.cuda_stream_create()? };
    let singleton_done = crate::shared::memory::device::Event::new(device)?;
    let waves = WaveStaging::new(&library, extent, inputs0.buffer, row_bytes, 1)?.unwrap();
    let pending = PendingUnits::for_owner(&library, 3, ExecutionOwner::Prefill)?;
    let base = inputs0.buffer.ptr as usize;
    let mut worker = Exl3Worker {
        stream: compute_stream,
        waves: Some(waves),
        singleton_input_done: Some(singleton_done),
        timing: None,
        worker_timing: None,
        executions: Vec::new(),
        segments: None,
        selection: Exl3Selection::Banks(Exl3Banks::new(vec![unit_rows as usize], 1, &[vec![0]])?),
        input_format: Exl3InputFormat::Fp8K32,
        capacity: unit_rows as usize,
        inputs: [inputs0, inputs1, inputs2],
        arena: Exl3Workspace::empty(),
        segment_slab: None,
        planned_budget: 0,
        staging: Vec::new(),
        weights_offset: 0,
        host_path: HostPath::Async,
        route_dump: None,
        library: &library,
        layer_ids: vec![0],
        layer: 0,
        executor_id: 1,
        first_expert: 0,
        deferred: true,
        pending,
        epilogue: Exl3Epilogue::Sum,
        partial: None,
        reply_fused: None,
        weights: Rc::new(Vec::new()),
        segments_directory: None,
        staged_plane: None,
        timing_units: std::collections::VecDeque::new(),
    };

    struct DummyRoutes;
    impl<'a> UnitRoutes<'a> for DummyRoutes {
        fn pack(&mut self, _slot: usize, _request: &BackboneRequest<'_>) -> Result<()> { Ok(()) }
        unsafe fn upload(&self, _slot: usize, _count: usize, _ids: CuteafdDeviceBuffer,
            _weights: CuteafdDeviceBuffer, _stream: *mut std::ffi::c_void) -> Result<()> { Ok(()) }
    }
    let mut routes = DummyRoutes;

    let make_req = |id: u64, fill: u8| -> Result<(Vec<u8>, DeviceAllocation<'_>, DeviceAllocation<'_>)> {
        let mut req = ExpertProtocolV2Request::new(id, 1, 0, geometry.hidden, ExpertV2Dtype::Fp8E4m3Ue8m0K32,
            (0..unit_rows).map(|r| ExpertProtocolV2RowDescriptor {
                row_id: u64::from(r), source_kind: ExpertV2SourceKind::Prefill, source_request_id: id,
                token_position: u64::from(r), route_offset: r * geometry.topk, route_count: geometry.topk,
            }).collect(),
            (0..unit_rows * geometry.topk).map(|i| ExpertProtocolV2RouteEntry {
                row_index: i / geometry.topk, expert_id: i % geometry.experts, gate_weight: 0.25,
            }).collect(),
            vec![fill; slice_bytes])?;
        req.header.flags |= EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
        let encoded = req.encode()?;
        let src = DeviceAllocation::new(&library, slice_bytes, crate::shared::memory::TEST)?;
        library.copy_h2d(src.buffer, &vec![fill; slice_bytes])?;
        let dst = DeviceAllocation::new(&library, unit_rows as usize * hidden * 2, crate::shared::memory::TEST)?;
        Ok((encoded, src, dst))
    };

    let (enc_a, src_a, dst_a) = make_req(10, 0x11)?;
    let (enc_b, src_b, dst_b) = make_req(11, 0x22)?;
    let (enc_c, src_c, dst_c) = make_req(12, 0x33)?;
    let req_a = BackboneRequest::parse(&enc_a, unit_rows)?;
    let req_b = BackboneRequest::parse(&enc_b, unit_rows)?;
    let req_c = BackboneRequest::parse(&enc_c, unit_rows)?;
    let mut readback = vec![0u8; slice_bytes];

    // (a) Host upload singleton (`hidden_view = None`) must synchronize BOTH copy_stream and
    //     self.stream ("SS") before `copy_h2d` ("H") into aliased `inputs[0]`, then release via "RW".
    let before_host = fixture.events()?.len();
    let (hidden_host, used_host) = worker.upload_singleton_hidden(&req_a, None, false)?;
    worker.release_shared_input_to_waves(used_host)?;
    let host_events = fixture.events()?;
    assert!(used_host && hidden_host.ptr as usize == base);
    assert_eq!(&host_events[before_host..], "SSHRW",
        "host singleton on aliased inputs[0] must emit synchronize(copy+compute)->copy_h2d->record->wait");
    worker.stream.copy_d2h(&mut readback, CuteafdDeviceBuffer { bytes: slice_bytes, ..worker.inputs[0].buffer })?;
    assert!(readback.iter().all(|&b| b == 0x11), "host singleton upload into aliased inputs[0] corrupted");

    // (b) Stage two units -> auto-flushes as one merged wave in disjoint slots [0, 1] of aliased `inputs[0]`.
    let mut observed = Vec::new();
    {
        let mut capture_wave = |wave: &crate::shared::experts::execution::waves::Wave<'_>| -> Result<()> {
            observed.push((wave.segmented, wave.rows, wave.members.iter().map(|m| m.input.ptr as usize).collect::<Vec<_>>()));
            Ok(())
        };
        let stream_raw = worker.stream.raw;
        let waves = worker.waves.as_mut().unwrap();
        assert!(waves.stage(Arrival { request: &req_a, input: src_a.buffer, output: dst_a.buffer, layer: 0, executor_id: 1 },
            &mut worker.pending, &mut routes, stream_raw, &mut capture_wave)?);
        assert!(waves.stage(Arrival { request: &req_b, input: src_b.buffer, output: dst_b.buffer, layer: 0, executor_id: 1 },
            &mut worker.pending, &mut routes, stream_raw, &mut capture_wave)?);
    }
    assert_eq!(observed.len(), 1);
    assert!(observed[0].0 && observed[0].1 == 2 * unit_rows as usize);
    assert_eq!(observed[0].2, vec![base, base + slice_bytes], "staged slices must live in disjoint slots of inputs[0]");
    while !worker.pending.is_empty() { let _ = worker.pending.pop_with_slot()?; }

    // Advance FIFO from [2, 0, 1] -> [0, 1, 2] via one reserved/cancelled slot so the next staged
    // unit lands directly in slot 0 (overlapping `inputs[0][0..slice_bytes]`).
    let slot2 = worker.pending.reserve()?;
    assert_eq!(slot2, 2);
    worker.pending.cancel_reserved(slot2)?;
    assert_eq!(worker.pending.next_slot()?, 0);

    // (c) Stage a unit into slot 0, cancel it, then exercise the real device-copy singleton path
    //     (`upload_singleton_hidden(..., Some(view), false)` -> "RWC", `release_shared_input_to_waves` -> "RW").
    {
        let stream_raw = worker.stream.raw;
        let waves = worker.waves.as_mut().unwrap();
        assert!(waves.stage(Arrival { request: &req_c, input: src_c.buffer, output: dst_c.buffer, layer: 0, executor_id: 1 },
            &mut worker.pending, &mut routes, stream_raw, &mut |_| anyhow::bail!("single staged unit must not auto-flush"))?);
        assert!(waves.has_staged());
        assert!(waves.cancel(&mut worker.pending, src_c.buffer.ptr as usize)?);
        assert!(!waves.has_staged());
    }
    let before_dev = fixture.events()?.len();
    let (hidden_dev, used_dev) = worker.upload_singleton_hidden(&req_b, Some(src_b.buffer), false)?;
    worker.release_shared_input_to_waves(used_dev)?;
    let dev_events = fixture.events()?;
    assert!(used_dev && hidden_dev.ptr as usize == base);
    assert_eq!(&dev_events[before_dev..], "RWCRW",
        "device-copy singleton on aliased inputs[0] must emit record(copy)->wait(compute)->d2d->record(compute)->wait(copy)");
    worker.stream.copy_d2h(&mut readback, CuteafdDeviceBuffer { bytes: slice_bytes, ..worker.inputs[0].buffer })?;
    assert!(readback.iter().all(|&b| b == 0x22), "singleton overwrite of aliased inputs[0] corrupted");

    // (d) FITQ zero-copy (`decodes = true`, `HostPath::Async`) skips `inputs[0]` and emits zero
    //     handoff events; `HostPath::Blocking` falls back to the device-copy path ("RWCRW").
    let before_zc = fixture.events()?.len();
    let (hidden_zc, used_zc) = worker.upload_singleton_hidden(&req_a, Some(src_a.buffer), true)?;
    worker.release_shared_input_to_waves(used_zc)?;
    assert!(!used_zc && hidden_zc.ptr == src_a.buffer.ptr);
    assert_eq!(&fixture.events()?[before_zc..], "",
        "zero-copy FITQ singleton must neither touch inputs[0] nor emit handoff events");

    worker.host_path = HostPath::Blocking;
    let before_blk = fixture.events()?.len();
    let (hidden_blk, used_blk) = worker.upload_singleton_hidden(&req_a, Some(src_a.buffer), true)?;
    worker.release_shared_input_to_waves(used_blk)?;
    assert!(used_blk && hidden_blk.ptr as usize == base);
    assert_eq!(&fixture.events()?[before_blk..], "RWCRW");
    worker.host_path = HostPath::Async;

    // (d2) Missing handoff event on a shared-plane worker must fail closed instead of skipping.
    let saved_done = worker.singleton_input_done.take();
    assert!(worker.upload_singleton_hidden(&req_b, Some(src_b.buffer), false).is_err(),
        "shared-plane device-copy singleton must fail closed without handoff event");
    assert!(worker.release_shared_input_to_waves(true).is_err(),
        "shared-plane release must fail closed without handoff event");
    worker.singleton_input_done = saved_done;

    // (e) Negative control: when `staged_plane` is separate (`Some`), neither `synchronize()` nor
    //     `singleton_input_done` events run on host or device-copy singletons.
    worker.staged_plane = Some(DeviceAllocation::new(&library, slice_bytes, crate::shared::memory::TEST)?);
    let before_sep = fixture.events()?.len();
    let (_, used_sep_h) = worker.upload_singleton_hidden(&req_a, None, false)?;
    worker.release_shared_input_to_waves(used_sep_h)?;
    let (_, used_sep_d) = worker.upload_singleton_hidden(&req_b, Some(src_b.buffer), false)?;
    worker.release_shared_input_to_waves(used_sep_d)?;
    assert!(!used_sep_h && !used_sep_d);
    assert_eq!(&fixture.events()?[before_sep..], "HC",
        "unshared staged_plane must skip extra synchronize/event handoffs");

    // (f) Runtime drop order: both compute and copy streams ('T') destroy before any device buffer ('d') frees.
    let before_drop = fixture.events()?.len();
    drop(worker);
    let drop_all = fixture.events()?;
    let drop_events = &drop_all[before_drop..];
    assert_eq!(drop_events.matches('T').count(), 2,
        "expected both compute_stream and copy_stream to destroy on drop, got {drop_events:?}");
    let last_stream_destroy = drop_events.rfind('T').unwrap();
    let first_device_free = drop_events.find('d').unwrap();
    assert!(last_stream_destroy < first_device_free,
        "streams must destroy before backing device allocations free: {drop_events:?}");
    Ok(())
}
