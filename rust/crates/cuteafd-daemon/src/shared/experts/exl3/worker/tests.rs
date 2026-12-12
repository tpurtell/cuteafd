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

fn sparse_layout(layer: cuteafd_loader::V41Exl3Layer) -> cuteafd_loader::V41Exl3Residency {
    cuteafd_loader::V41Exl3Residency {
        layer, world: 4, rank: 3, codebook: cuteafd_loader::Exl3Codebook::Mcg, ergo_unit_major:false, ergo_spark_grouped:false,
        ling_slice: None, intermediate_start: 1536, experts: 256, intermediate: 512, tiers: vec![4],
        projection_counts: vec![[256; 3]], unit_map: None, buffers: vec![], loads: vec![],
    }
}

#[test]
fn exl3_worker_sparse_owner_ids_preserve_absolute_request_mapping() -> Result<()> {
    use cuteafd_loader::V41Exl3Layer::Backbone;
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
    use cuteafd_loader::V41Exl3Layer::{Backbone, Dspark};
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
fn exl3_worker_capacity_bounds() -> Result<()> {
    assert_eq!(Exl3Worker::capacities(1)?, vec![1]);
    assert_eq!(Exl3Worker::capacities(16)?, vec![1, 16, 80]);
    assert_eq!(Exl3Worker::capacities(40)?, vec![1, 16, 80]);
    assert_eq!(Exl3Worker::capacities(128)?, vec![1, 16, 80, 128]);
    assert_eq!(
        Exl3Worker::capacities(4096)?,
        vec![1, 16, 80, 128, 256, 1024, 2048, 2752, 4096]
    );
    assert_eq!(Exl3Worker::capacities(2752)?, vec![1, 16, 80, 128, 256, 1024, 2048, 2752]);
    assert!(Exl3Worker::capacities(0).is_err());
    assert!(Exl3Worker::capacities(4097).is_err());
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

/// `--fitq-prefill int8` (#587): a FITQ worker runs the `m<capacity>-a8` FITQ WS A8
/// siblings of its prefill capacities and the default (or gb10) decode exports, and
/// refuses a missing or mislabeled sibling before any weight read.
#[test]
fn fitq_prefill_runs_the_a8_prefill_siblings_and_refuses_mislabels() -> Result<()> {
    use super::super::execution::{Exl3Exports, Exl3Prefill};
    use cuteafd_loader::{plan::fitq_prefill::Policy, Exl3Codebook};
    let package = tempfile::tempdir()?;
    let root = package.path().join("tp2-rank0");
    let a8 = Exl3Exports { schedule: Exl3Schedule::Default, prefill: Exl3Prefill::for_checkpoint(Policy::Int8, Exl3Codebook::Fitq) };
    let exact = Exl3Exports { schedule: Exl3Schedule::Default, prefill: Exl3Prefill::for_checkpoint(Policy::Exact, Exl3Codebook::Fitq) };
    assert_eq!(exact, Exl3Exports::from(Exl3Schedule::Default));
    // MCG and MUL1 checkpoints never select A8, whatever the policy.
    for codebook in [Exl3Codebook::Mcg, Exl3Codebook::Mul1] {
        assert_eq!(Exl3Prefill::for_checkpoint(Policy::Int8, codebook), Exl3Prefill::A16);
    }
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
    assert!(missing.contains("FITQ_PREFILL=exact"), "{missing}");
    exact.check_export(&root, 4096)?;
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
        assert!(error.contains("BF16 sums only") && error.contains("FITQ_PREFILL=exact"), "{error}");
    }
    assert!(fitq_ws_a8_reply(ExpertV2Dtype::Bf16, true).unwrap_err().to_string().contains("partial"));
}

/// An A8 prefill sibling never carries a decode schedule, even when the package record and
/// the export agree on one; unknown activation labels are refused on both paths (#1866).
#[test]
fn a8_siblings_refuse_decode_schedules_and_unknown_activation_labels() -> Result<()> {
    use super::super::execution::{Exl3Exports, Exl3Prefill};
    let package = tempfile::tempdir()?;
    let root = package.path().join("tp2-rank0");
    let a8 = Exl3Exports { schedule: Exl3Schedule::Default, prefill: Exl3Prefill::A8 };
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
    let complete = &source[source.find("pub(crate) fn complete(&mut self)").unwrap()..];
    let complete = &complete[..complete.find("\n    }\n").unwrap()];
    assert!(
        complete.contains("self.pending.pop_with_slot()?")
            && complete.contains("epilogue.check_completed_slot(slot, request_id, layer, rows)?")
            && complete.contains("timing.publish(")
    );
    assert!(source.contains("pub(crate) fn unit_ready(&self) -> Result<bool> { self.pending.ready() }"));
    let backend = include_str!("../../service/backend.rs");
    assert!(backend.contains("Self::Exl3(execution) => execution.complete(),"));
}

/// A merged wave records one worker timing span for all its members: only the
/// first member publishes it, so later members never read unrecorded events.
#[test]
fn merged_exl3_waves_publish_one_timing_span() {
    let source = include_str!("../worker.rs");
    let launch = &source[source.find("fn launch_exl3_wave").unwrap()..];
    let launch = &launch[..launch.find("\n}\n").unwrap()];
    assert!(launch.contains("timing_units.extend((0..wave.members.len()).map(|index| index == 0));"));
    let complete = &source[source.find("pub(crate) fn complete(&mut self)").unwrap()..];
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
#[test]
#[ignore = "requires an SM121 Spark, CUTEAFD_NATIVE_LIB, CUTEAFD_EXL3_SNAPSHOT, CUTEAFD_EXL3_LAYOUT (a Spark package layout directory with m8192-segments), CUTEAFD_EXL3_WORLD and CUTEAFD_EXL3_LAYER"]
fn exl3_merged_waves_are_byte_identical_to_singleton_units() -> Result<()> {
    use crate::shared::experts::layer::ExpertLayer;
    use cuteafd_transport::{expert::EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16, ExpertProtocolV2Request,
        ExpertProtocolV2RequestView, ExpertProtocolV2RowDescriptor, ExpertProtocolV2RouteEntry,
        ExpertV2SourceKind, ProtocolV2RequestDevicePayload};
    let catalog = cuteafd_loader::read_expert_catalog(Path::new(&std::env::var("CUTEAFD_EXL3_SNAPSHOT")?))?;
    let geometry = catalog.routed_experts().geometry()?;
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
    ensure!(Exl3Worker::segments_directory(&directory, Exl3Epilogue::Sum).is_some(),
        "layout {} ships no m8192-segments program", directory.display());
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
    let fp32 = geometry.fp32_combined_reply();
    let format = if fp32 { Exl3InputFormat::Bf16 } else { Exl3InputFormat::Fp8K32 };
    let mut worker = Exl3Worker::with_modules(&library, weights, &directory, unit, usize::MAX,
        Exl3Exports::default(), Exl3Epilogue::Sum, None, format)?;
    worker.defer(3, unit as usize, cuteafd_core::ExecutionOwner::Prefill)?;
    if worker.weights[0].layout.unit_map.is_some() {
        let program = worker.segments_directory.take();
        let error = worker.prepare_waves(extent).expect_err("compact package without its admitted segment program");
        ensure!(error.to_string().contains("disagrees with admission"), "{error}");
        worker.segments_directory = program;
    }
    worker.prepare_waves(extent)?;
    ensure!(worker.waves.is_some() && worker.segments.is_some(), "prefill owner did not prepare merged waves");
    ensure!(worker.segments.as_ref().unwrap().output_element_bytes() == if fp32 { 4 } else { 2 },
        "segments program replies at the wrong precision");
    worker.bind_layer(0)?;
    let executor = worker.executor_id;
    let (hidden, topk, experts) = (geometry.hidden as usize, geometry.topk as usize, geometry.experts as usize);
    let pitch = if fp32 { hidden * 2 } else { hidden + hidden / 32 };
    let reply_row = geometry.reply_row_bytes().context("reply row bytes")?;
    let prefix = EXPERT_PROTOCOL_V2_RESPONSE_HEADER_LEN;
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
        owned.header.flags |= EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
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
    let singles = (0..rows.len()).map(|member| run(&[member], &mut worker).map(|mut out| out.remove(0)))
        .collect::<Result<Vec<_>>>()?;
    for single in &singles {
        ensure!(single.chunks_exact(2).any(|w| w != [0, 0]), "zero singleton reply");
        if fp32 {
            ensure!(single.chunks_exact(4).all(|w| f32::from_le_bytes(w.try_into().unwrap()).is_finite()),
                "non-finite FP32 singleton reply");
        }
    }
    let merged_before = worker.waves.as_ref().unwrap().merged;
    for pair in [[0usize, 1], [1, 2], [2, 3], [3, 0], [0, 4], [4, 2]] {
        let merged = run(&pair, &mut worker)?;
        for (position, &member) in pair.iter().enumerate() {
            let different = merged[position].iter().zip(&singles[member]).filter(|(a, b)| a != b).count();
            ensure!(different == 0, "members {pair:?}: member {member} differs in {different} bytes from its singleton");
        }
        eprintln!("EXL3 merged wave {:?} ({} rows): byte-identical to singletons", pair,
            pair.iter().map(|&m| rows[m]).sum::<u32>());
    }
    ensure!(worker.waves.as_ref().unwrap().merged - merged_before == 6, "every pair must flush as one merged launch");
    drop(worker);
    let samples = std::fs::read_to_string(timing_dir.join(format!("expert-timing-oracle-rank{rank}.jsonl")))?;
    let samples = samples.lines().map(serde_json::from_str::<serde_json::Value>).collect::<Result<Vec<_>, _>>()?;
    let published = samples.iter().map(|sample| sample["request_id"].as_u64().unwrap_or(u64::MAX)).collect::<Vec<_>>();
    ensure!(published == [700, 701, 702, 703, 704, 700, 701, 702, 703, 700, 704],
        "expected one timing span per singleton and per merged wave, got {published:?}");
    ensure!(samples.iter().all(|sample| sample["compute_us"].as_f64().is_some_and(|us| us > 0.0)),
        "timing span without measured compute");
    std::fs::remove_dir_all(&timing_dir)?;
    eprintln!("EXL3 merged waves with expert timing: {} spans for 5 singletons + 6 waves", samples.len());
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
    use cuteafd_loader::families::ergo::{replies::ErgoPartialPolicy, NativeSparkFormat};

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
            timing: None,
            worker_timing: None,
            executions: Vec::new(),
            row_policy: Exl3RowPolicy::Nearest,
            input_format: Exl3InputFormat::Fp8K32,
            reduction_plan: Exl3ReductionPlan::new(std::slice::from_ref(&m1))?,
            capacity: 16,
            inputs: [
                DeviceAllocation::new(&library, 64, crate::shared::memory::TEST)?,
                DeviceAllocation::new(&library, 64, crate::shared::memory::TEST)?,
                DeviceAllocation::new(&library, 64, crate::shared::memory::TEST)?,
            ],
            staging: vec![HostAllocation::new(&library, 128, crate::shared::memory::TEST)?],
            weights_offset: 64,
            host_path: HostPath::Async,
            route_dump: None,
            library: &library,
            layer_ids: vec![1],
            layer: 0,
            executor_id: 1,
            deferred: false,
            pending: crate::shared::experts::execution::timing::PendingUnits::new(&library, 1)?,
            partial: None,
            reply_fused: None,
            weights: Rc::new(Vec::new()),
            segments_directory: None,
            waves: None,
            segments: None,
            staged_plane: None,
            timing_units: Default::default(),
        };
        worker.defer(units, 16, owner)?;
        Ok(worker)
    };

    let policy = ErgoPartialPolicy::from_formats(
        SparkReplyFormats {
            prefill: Some(SparkReplyFormat::I8),
            decode: Some(SparkReplyFormat::Bf16),
        },
        NativeSparkFormat::Exl3,
    );
    let decode_reply = crate::families::ergo::operators::Reply::spark(policy, false);
    let prefill_reply = crate::families::ergo::operators::Reply::spark(policy, true);

    // Decode-depth (capacity 1) worker installs a 1-slot checked epilogue and rejects mismatched depths.
    let mut decode_worker = make_worker(1, ExecutionOwner::Decode(0))?;
    assert_eq!(decode_worker.pending.slots(), 1);
    let wrong_decode = PartialEpilogue::load_ergo(&library, &programs, 16, 4, decode_reply)?;
    assert!(decode_worker.install_partial_epilogue(wrong_decode).is_err());
    let ok_decode = PartialEpilogue::load_ergo(&library, &programs, 16, 1, decode_reply)?;
    decode_worker.install_partial_epilogue(ok_decode)?;
    assert!(decode_worker.defer(2, 16, ExecutionOwner::Prefill).is_err());

    // Shallower prefill (capacity 2) and full prefill (capacity 4) queues accept only exact matches.
    for (depth, wrong_depth) in [(2usize, 4usize), (4usize, 2usize)] {
        let mut prefill_worker = make_worker(depth, ExecutionOwner::Prefill)?;
        assert_eq!(prefill_worker.pending.slots(), depth);
        let wrong = PartialEpilogue::load_ergo(&library, &programs, 16, wrong_depth, prefill_reply)?;
        assert!(prefill_worker.install_partial_epilogue(wrong).is_err());
        let ok = PartialEpilogue::load_ergo(&library, &programs, 16, depth, prefill_reply)?;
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
    let prepare = &source[source.find("pub(crate) fn prepare_waves(").unwrap()..];
    let prepare = &prepare[..prepare.find("\n    }\n").unwrap()];
    assert!(prepare.contains("Exl3Modules::load(self.library, &directory, self.input_format)?"));
    assert!(prepare.contains("let row = Self::wire_row_bytes(self.input_format);"));
    assert!(prepare.contains("qualified_fp32("));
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
    let selected = |format| Exl3Worker::segments_directory_for_input(root.path(), Exl3Epilogue::Sum, format);
    write("bf16", "fp32")?;
    assert_eq!(selected(Exl3InputFormat::Bf16), Some(program.clone()));
    assert_eq!(selected(Exl3InputFormat::Fp8K32), None, "a wire worker never stages BF16 rows");
    assert!(Exl3Worker::segments_directory_for_input(root.path(), Exl3Epilogue::PartialReplies, Exl3InputFormat::Bf16).is_none());
    write("e4m3_k32", "bf16")?;
    assert_eq!(selected(Exl3InputFormat::Fp8K32), Some(program.clone()));
    assert_eq!(selected(Exl3InputFormat::Bf16), None, "BF16 units never requantize into a wire program");
    // An unreadable program stays selected so loading it fails loudly.
    write("e4m3_k32", "fp32")?;
    assert_eq!(selected(Exl3InputFormat::Bf16), Some(program.clone()));
    Ok(())
}
