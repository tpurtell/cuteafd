//! Zero-waste `*_live` twins of the shared FP8/BF16 projections and trellis chain (#309),
//! loaded through the real program table against the CPU lifetime fixture.
use crate::draft_projection::{DraftProjections, ProjectionOutput};
use crate::native_attention::{Fp8Projections, Fp8Steps};
use crate::native_library_lifetime_fixture::Fixture;
use crate::CuteafdDeviceBuffer;
use serde_json::{json, Value};

fn fp8_entry(name: &str, live: bool, reduction: &str) -> Value {
    let mut pointers = vec!["x", "weight", "scales", "out", "scratch"];
    let mut geometry = json!({"input_features": 4096, "output_features": 8192, "output_dtype": "torch.bfloat16",
        "max_rows": 64, "decode_rows": 64, "scale_block": 128, "storage": "row_major_e4m3",
        "reduction": reduction});
    if live {
        pointers.push("live_rows_ptr");
        geometry["live_rows"] = json!(true);
    }
    json!({"name": name, "capacity_rows": 64, "pointers": pointers.iter().map(|p| json!({"name": p})).collect::<Vec<_>>(),
        "scalars": [{"type": "int32"}], "scratch_bytes_at_capacity": {"scratch": 256}, "geometry": geometry})
}

fn bf16_entry(name: &str, live: bool) -> Value {
    let mut pointers = vec!["x", "w", "out"];
    let mut geometry = json!({"width": 4096, "outputs": 4096, "output_dtype": "torch.bfloat16",
        "reduction": "ordered_k16", "tiles_by_rows": [[16, 1, 4, 16, 64, 6]]});
    if live {
        pointers.push("live_rows_ptr");
        geometry["live_rows"] = json!(true);
    }
    json!({"name": name, "capacity_rows": 4096, "pointers": pointers.iter().map(|p| json!({"name": p})).collect::<Vec<_>>(),
        "scalars": [{"type": "int32"}], "scratch_bytes_at_capacity": {}, "geometry": geometry})
}

fn with_programs<T>(entries: &[Value], test: impl FnOnce(&crate::programs::Programs<'_>) -> T) -> T {
    let fixture = Fixture::build_for_tests().unwrap();
    let library = fixture.load().unwrap();
    fixture.register_programs(&library, entries).unwrap();
    let programs = library.programs().unwrap().with_manifest_value(json!({"programs": entries})).unwrap();
    test(&programs)
}

const FP8: &str = "native_attention_n8192_k4096_m64";
const FP8_LIVE: &str = "native_attention_n8192_k4096_m64_live";
const BF16: &str = "draft_bf16_k4096_n4096";
const BF16_LIVE: &str = "draft_bf16_k4096_n4096_live";

#[test]
fn fp8_projections_load_validated_live_twins_and_never_fall_back() {
    let gemv = "canonical_fp8_gemv64_w8a16";
    let buffer = |ptr: usize, bytes: usize| CuteafdDeviceBuffer { ptr: ptr as *mut _, bytes, device_id: 0, flags: 0 };
    // Without a twin: loads, but a bucketed launch is refused before touching the device.
    with_programs(&[fp8_entry(FP8, false, gemv)], |programs| {
        let p = Fp8Projections::load(programs, &[(4096, 8192)], 64, ProjectionOutput::Bf16).unwrap();
        assert!(!p.has_live());
        assert_eq!(p.missing_live(), vec![FP8_LIVE.to_string()]);
        let live_word = 3u32;
        // SAFETY: the missing twin is rejected before any launch.
        let err = unsafe { p.launch_live(0x1000 as _, 0x2000 as _, 0x3000 as _, buffer(0x4000, 64 * 8192 * 2),
            buffer(0x8000, 256), 8, 4096, 8192, &live_word, std::ptr::null_mut()) }.unwrap_err();
        assert!(err.to_string().contains("_live twin"), "{err}");
    });
    // With a matching twin: admitted.
    with_programs(&[fp8_entry(FP8, false, gemv), fp8_entry(FP8_LIVE, true, gemv)], |programs| {
        let p = Fp8Projections::load(programs, &[(4096, 8192)], 64, ProjectionOutput::Bf16).unwrap();
        assert!(p.has_live());
        assert!(p.missing_live().is_empty());
        assert_eq!(p.program_names().collect::<Vec<_>>(), vec![FP8]);
    });
    // A twin whose route differs from the exact program fails closed at load.
    with_programs(&[fp8_entry(FP8, false, gemv), fp8_entry(FP8_LIVE, true, "w8a8")], |programs| {
        let err = Fp8Projections::load(programs, &[(4096, 8192)], 64, ProjectionOutput::Bf16).err().unwrap();
        assert!(err.to_string().contains("geometry reduction"), "{err}");
    });
    // A twin without the trailing live_rows_ptr fails closed at load.
    let mut no_ptr = fp8_entry(FP8_LIVE, true, gemv);
    no_ptr["pointers"].as_array_mut().unwrap().pop();
    with_programs(&[fp8_entry(FP8, false, gemv), no_ptr], |programs| {
        let err = Fp8Projections::load(programs, &[(4096, 8192)], 64, ProjectionOutput::Bf16).err().unwrap();
        assert!(err.to_string().contains("live_rows_ptr"), "{err}");
    });
}

/// Above 64 decode rows an absent `m128` twin is listed for the bucketed graphs; a broken one says what is broken.
#[test]
fn fp8_steps_tell_an_absent_live_twin_from_a_broken_one() {
    let gemv = "canonical_fp8_gemv128_w8a16";
    let decode = |live, reduction| {
        let mut entry = fp8_entry(if live { "native_attention_n8192_k4096_m128_live" } else { "native_attention_n8192_k4096_m128" },
            live, reduction);
        entry["capacity_rows"] = json!(128);
        entry["geometry"]["max_rows"] = json!(128);
        entry["geometry"]["decode_rows"] = json!(128);
        entry
    };
    let load = |twin: Option<Value>, fail| {
        let entries = [fp8_entry(FP8, false, "canonical_fp8_gemv64_w8a16"), decode(false, gemv)].into_iter().chain(twin)
            .collect::<Vec<_>>();
        let fixture = Fixture::build_for_tests().unwrap();
        let library = fixture.load().unwrap();
        fixture.register_programs(&library, &entries).unwrap();
        if fail { fixture.fail_program_load(&library, &entries, "native_attention_n8192_k4096_m128_live", None, 209).unwrap(); }
        let programs = library.programs().unwrap().with_manifest_value(json!({"programs": entries})).unwrap();
        Fp8Steps::load(&programs, &[(4096, 8192)], 128, 64, ProjectionOutput::Bf16).map(|steps| steps.missing_live())
            .map_err(|error| format!("{error:#}"))
    };
    assert_eq!(load(None, false).unwrap(), ["native_attention_n8192_k4096_m128_live"]);
    assert!(load(Some(decode(true, gemv)), false).unwrap().is_empty());
    let abi = load(Some(decode(true, "w8a8")), false).unwrap_err();
    assert!(abi.contains("geometry reduction"), "{abi}");
    let cuda = load(Some(decode(true, gemv)), true).unwrap_err();
    assert!(cuda.contains("209"), "{cuda}");
}

#[test]
fn draft_projections_load_validated_live_twins_and_never_fall_back() {
    with_programs(&[bf16_entry(BF16, false)], |programs| {
        let p = DraftProjections::load(programs, &[(4096, 4096)], 64).unwrap();
        assert!(!p.has_live());
        assert_eq!(p.missing_live(), vec![BF16_LIVE.to_string()]);
        let live_word = 3u32;
        let out = CuteafdDeviceBuffer { ptr: 0x4000 as *mut _, bytes: 64 * 4096 * 2, device_id: 0, flags: 0 };
        // SAFETY: the missing twin is rejected before any launch.
        let err = unsafe { p.launch_live(0x1000 as _, 0x2000 as _, out, 8, 4096, 4096, &live_word,
            std::ptr::null_mut()) }.err().unwrap();
        assert!(err.to_string().contains("_live twin"), "{err}");
    });
    with_programs(&[bf16_entry(BF16, false), bf16_entry(BF16_LIVE, true)], |programs| {
        let p = DraftProjections::load(programs, &[(4096, 4096)], 64).unwrap();
        assert!(p.has_live() && p.missing_live().is_empty());
    });
    let mut retiled = bf16_entry(BF16_LIVE, true);
    retiled["geometry"]["tiles_by_rows"] = json!([[32, 1, 4, 16, 64, 6]]);
    with_programs(&[bf16_entry(BF16, false), retiled], |programs| {
        let err = DraftProjections::load(programs, &[(4096, 4096)], 64).err().unwrap();
        assert!(err.to_string().contains("tiles_by_rows"), "{err}");
    });
}

#[test]
fn base_only_projection_loaders_skip_live_twins_and_defer_validation_and_cuda_load_to_bind_live() {
    use crate::dense_trellis::{DenseTrellisDispatch, DenseTrellisPolicy, TrellisDType, TrellisRoute, fused_scratch_bytes};
    use std::collections::BTreeSet;

    let gemv = "canonical_fp8_gemv64_w8a16";

    // 1. FP8 base-only succeeds with malformed live twin and loads zero *_live twins;
    //    bind_live reports ABI mismatch and leaves launch_live fail-closed.
    {
        let entries = vec![fp8_entry(FP8, false, gemv), fp8_entry(FP8_LIVE, true, "w8a8")];
        let fixture = Fixture::build_for_tests().unwrap();
        let library = fixture.load().unwrap();
        fixture.register_programs(&library, &entries).unwrap();
        let programs = library.programs().unwrap().with_manifest_value(json!({"programs": entries})).unwrap();
        fixture.record_program_loads(&library).unwrap();
        let mut p = Fp8Projections::load_base_only(&programs, &[(4096, 8192)], 64, ProjectionOutput::Bf16).unwrap();
        assert_eq!(fixture.loaded_programs(&library, &entries).unwrap(), BTreeSet::from([FP8.to_string()]));
        assert!(!p.has_live());
        let issues = p.bind_live(&programs);
        assert_eq!(issues.len(), 1);
        assert!(issues[0].contains(FP8_LIVE) && issues[0].contains("ABI mismatch"), "{issues:?}");
        assert!(!p.has_live());
    }

    // 2. FP8 base-only succeeds when live twin fails CUDA load; bind_live surfaces CUDA status 209.
    {
        let entries = vec![fp8_entry(FP8, false, gemv), fp8_entry(FP8_LIVE, true, gemv)];
        let fixture = Fixture::build_for_tests().unwrap();
        let library = fixture.load().unwrap();
        fixture.register_programs(&library, &entries).unwrap();
        fixture.fail_program_load(&library, &entries, FP8_LIVE, None, 209).unwrap();
        let programs = library.programs().unwrap().with_manifest_value(json!({"programs": entries})).unwrap();
        fixture.record_program_loads(&library).unwrap();
        let mut p = Fp8Projections::load_base_only(&programs, &[(4096, 8192)], 64, ProjectionOutput::Bf16).unwrap();
        assert_eq!(fixture.loaded_programs(&library, &entries).unwrap(), BTreeSet::from([FP8.to_string()]));
        let issues = p.bind_live(&programs);
        assert_eq!(issues.len(), 1);
        assert!(issues[0].contains(FP8_LIVE) && issues[0].contains("load failed") && issues[0].contains("209"), "{issues:?}");
        assert!(!p.has_live());
        // Clearing the fault lets bind_live succeed cleanly.
        fixture.fail_program_load(&library, &entries, FP8_LIVE, None, 0).unwrap();
        assert!(p.bind_live(&programs).is_empty());
        assert!(p.has_live());
    }

    // 3. BF16 base-only succeeds with malformed or unloadable live twin; bind_live reports diagnostics.
    {
        let mut retiled = bf16_entry(BF16_LIVE, true);
        retiled["geometry"]["tiles_by_rows"] = json!([[32, 1, 4, 16, 64, 6]]);
        let entries = vec![bf16_entry(BF16, false), retiled];
        let fixture = Fixture::build_for_tests().unwrap();
        let library = fixture.load().unwrap();
        fixture.register_programs(&library, &entries).unwrap();
        let programs = library.programs().unwrap().with_manifest_value(json!({"programs": entries})).unwrap();
        fixture.record_program_loads(&library).unwrap();
        let mut p = DraftProjections::load_with_output_base_only(&programs, &[(4096, 4096)], 64, ProjectionOutput::Bf16).unwrap();
        assert_eq!(fixture.loaded_programs(&library, &entries).unwrap(), BTreeSet::from([BF16.to_string()]));
        let issues = p.bind_live(&programs);
        assert_eq!(issues.len(), 1);
        assert!(issues[0].contains(BF16_LIVE) && issues[0].contains("ABI mismatch"), "{issues:?}");
        assert!(!p.has_live());
    }

    // 4. DenseTrellisDispatch base-only ignores malformed fused/unfused live twins until bind_live.
    {
        let (k, n) = (128usize, 256usize);
        let mk_input = |name: &str, live: bool| {
            let mut ptrs = vec!["input", "suh", "rotated", "input_block_scales"];
            if live { ptrs.push("live_rows_ptr"); }
            let mut geom = json!({"features": k, "input_dtype": "bf16", "output_dtype": "bf16", "max_rows": 4096});
            if live { geom["live_rows"] = json!(true); }
            json!({"name": name, "capacity_rows": 4096,
                "pointers": ptrs.iter().map(|p| json!({"name": p})).collect::<Vec<_>>(),
                "scalars": [{"type": "int32"}, {"type": "int32"}], "scratch_bytes_at_capacity": {}, "geometry": geom})
        };
        let mk_core = |name: &str, live: bool| {
            let mut ptrs = vec!["rotated_inputs", "payload", "input_block_scales", "partial", "output"];
            if live { ptrs.push("live_rows_ptr"); }
            let cap = if live { 64 } else { 4096 };
            let mut geom = json!({"abi_version": 1, "input_features": k, "output_features": n,
                "bits": 8, "codebook": "mcg", "sharded_side": 2, "rotation_count": 1,
                "max_rows": cap, "split_k_blocks": 8, "splits": 1, "input_dtype": "bf16",
                "ctas_per_sm": 4, "decode_route_thresholds": [8, 16, 32]});
            if live { geom["live_rows"] = json!(true); }
            json!({"name": name, "capacity_rows": cap,
                "pointers": ptrs.iter().map(|p| json!({"name": p})).collect::<Vec<_>>(),
                "scalars": [{"type": "int32"}, {"type": "int32"}, {"type": "int32"}],
                "scratch_bytes_at_capacity": {"partial": cap * n * 4}, "geometry": geom})
        };
        let mk_output = |name: &str, live: bool| {
            let mut ptrs = vec!["input", "svh", "output"];
            if live { ptrs.push("live_rows_ptr"); }
            let mut geom = json!({"features": n, "output_dtype": "bf16", "max_rows": 4096});
            if live { geom["live_rows"] = json!(true); }
            json!({"name": name, "capacity_rows": 4096,
                "pointers": ptrs.iter().map(|p| json!({"name": p})).collect::<Vec<_>>(),
                "scalars": [{"type": "int32"}, {"type": "int32"}], "scratch_bytes_at_capacity": {}, "geometry": geom})
        };
        let mut bad_fused_live = json!({
            "name": "dense_trellis_k6_k8_fused_live", "capacity_rows": 64,
            "pointers": [{"name": "x"}, {"name": "payload"}, {"name": "suh"}, {"name": "scratch"}],
            "scalars": [{"type": "int32"}, {"type": "int32"}],
            "scratch_bytes_at_capacity": {"scratch": fused_scratch_bytes(64, k, n).unwrap()},
            "geometry": {"abi_version": 1, "fused_transform": true, "input_features": k, "output_features": n,
                "bits": 8, "codebook": "mcg", "sharded_side": 2, "max_rows": 64, "split_k_blocks": 8, "splits": 1,
                "input_dtype": "bf16", "output_dtype": "raw_f32", "ctas_per_sm": 4, "exact_row_cap": 64,
                "decode_route_thresholds": [8, 16, 32], "live_rows": true}
        });
        let base_fused = json!({
            "name": "dense_trellis_k6_k8_fused", "capacity_rows": 64,
            "pointers": [{"name": "x"}, {"name": "payload"}, {"name": "suh"}, {"name": "scratch"}, {"name": "output"}],
            "scalars": [{"type": "int32"}, {"type": "int32"}],
            "scratch_bytes_at_capacity": {"scratch": fused_scratch_bytes(64, k, n).unwrap()},
            "geometry": {"abi_version": 1, "fused_transform": true, "input_features": k, "output_features": n,
                "bits": 8, "codebook": "mcg", "sharded_side": 2, "max_rows": 64, "split_k_blocks": 8, "splits": 1,
                "input_dtype": "bf16", "output_dtype": "raw_f32", "ctas_per_sm": 4, "exact_row_cap": 64,
                "decode_route_thresholds": [8, 16, 32]}
        });
        let entries = vec![
            mk_input("dense_trellis_k6_in", false),
            mk_core("dense_trellis_k6_k8", false),
            mk_output("dense_trellis_k6_out", false),
            base_fused.clone(),
            bad_fused_live.clone(),
            mk_output("dense_trellis_k6_out_live", true),
        ];
        let manifest = json!({
            "families": {"dense_trellis_k6": {"abi_version": 1, "row_policies": [
                {"shape": "k8_split", "input_features": k, "output_features": n, "sharded_side": 2,
                 "bits": 8, "codebook": "mcg", "native_input": "in", "native_program": "k8",
                 "output_program": "out", "fused_program": "k8_fused"}
            ]}},
            "programs": entries,
        });
        let fixture = Fixture::build_for_tests().unwrap();
        let library = fixture.load().unwrap();
        fixture.register_programs(&library, &entries).unwrap();
        let programs = library.programs().unwrap().with_manifest_value(manifest).unwrap();
        let policy = DenseTrellisPolicy::from_package_geometry_bits(&programs, k, n, 2, 8, "mcg").unwrap();
        fixture.record_program_loads(&library).unwrap();
        let mut dispatch = DenseTrellisDispatch::load_base_only(&programs, policy, 64, TrellisDType::Bf16).unwrap();
        assert_eq!(fixture.loaded_programs(&library, &entries).unwrap(), BTreeSet::from([
            "dense_trellis_k6_in".to_string(),
            "dense_trellis_k6_k8".to_string(),
            "dense_trellis_k6_out".to_string(),
            "dense_trellis_k6_k8_fused".to_string(),
        ]));
        assert!(!dispatch.has_fused_live() && !dispatch.has_output_live());
        let issues = dispatch.bind_live(&programs, TrellisRoute::Core, &[1, 4, 8, 16, 32, 48, 64], true);
        assert_eq!(issues.len(), 1);
        assert!(issues[0].contains("dense_trellis_k6_k8_fused_live") && issues[0].contains("ABI mismatch"), "{issues:?}");
        assert!(!dispatch.live_covers(TrellisRoute::Core, 64));

        // Now fix fused_live ABI, inject a CUDA load error on output_live, and verify bind_live reports it.
        bad_fused_live["pointers"] = json!([
            {"name": "x"}, {"name": "payload"}, {"name": "suh"}, {"name": "scratch"},
            {"name": "output"}, {"name": "live_rows_ptr"}
        ]);
        let good_entries = vec![
            mk_input("dense_trellis_k6_in", false),
            mk_core("dense_trellis_k6_k8", false),
            mk_output("dense_trellis_k6_out", false),
            base_fused,
            bad_fused_live,
            mk_output("dense_trellis_k6_out_live", true),
        ];
        let good_manifest = json!({
            "families": {"dense_trellis_k6": {"abi_version": 1, "row_policies": [
                {"shape": "k8_split", "input_features": k, "output_features": n, "sharded_side": 2,
                 "bits": 8, "codebook": "mcg", "native_input": "in", "native_program": "k8",
                 "output_program": "out", "fused_program": "k8_fused"}
            ]}},
            "programs": good_entries,
        });
        fixture.register_programs(&library, &good_entries).unwrap();
        fixture.fail_program_load(&library, &good_entries, "dense_trellis_k6_out_live", None, 209).unwrap();
        let programs = library.programs().unwrap().with_manifest_value(good_manifest).unwrap();
        let policy = DenseTrellisPolicy::from_package_geometry_bits(&programs, k, n, 2, 8, "mcg").unwrap();
        let mut dispatch = DenseTrellisDispatch::load_base_only(&programs, policy, 64, TrellisDType::Bf16).unwrap();
        let issues = dispatch.bind_live(&programs, TrellisRoute::Core, &[1, 4, 8, 16, 32, 48, 64], true);
        assert_eq!(issues.len(), 1);
        assert!(issues[0].contains("dense_trellis_k6_out_live") && issues[0].contains("load failed") && issues[0].contains("209"), "{issues:?}");
        assert!(!dispatch.has_output_live());
        fixture.fail_program_load(&library, &good_entries, "dense_trellis_k6_out_live", None, 0).unwrap();
        assert!(dispatch.bind_live(&programs, TrellisRoute::Core, &[1, 4, 8, 16, 32, 48, 64], true).is_empty());
        assert!(dispatch.live_covers(TrellisRoute::Core, 64) && dispatch.has_output_live());
    }
}
