//! Zero-waste `*_live` twins of the shared FP8/BF16 projections and trellis chain (#309),
//! loaded through the real program table against the CPU lifetime fixture.
use crate::draft_projection::{DraftProjections, ProjectionOutput};
use crate::native_attention::Fp8Projections;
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
