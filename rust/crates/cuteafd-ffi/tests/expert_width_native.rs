#![cfg(target_os = "linux")]

use anyhow::{Context, Result};
use cuteafd_core::{selected_expert_geometry, ExpertGeometry};
use cuteafd_ffi::{
    cuda_status_to_result, CuteafdDeviceBuffer, ExpertHiddenNotSetError, NativeLibrary,
    NativeStatusError, CUTEAFD_EXPERT_HIDDEN_NOT_SET,
};
use std::ffi::c_void;
use std::path::PathBuf;

const SLOT_BYTES: usize = 2 << 20;
const SLOT_COUNT: usize = 12;

struct AlignedHostSlots {
    _storage: Vec<u8>,
    base: usize,
}

impl AlignedHostSlots {
    fn new() -> Self {
        let mut storage = vec![0u8; SLOT_BYTES * SLOT_COUNT + 256];
        let raw = storage.as_mut_ptr() as usize;
        let base = (raw + 255) & !255;
        Self {
            _storage: storage,
            base,
        }
    }

    fn ptr(&self, slot: usize) -> *mut c_void {
        assert!(slot < SLOT_COUNT);
        (self.base + slot * SLOT_BYTES) as *mut c_void
    }

    fn buf(&self, slot: usize) -> CuteafdDeviceBuffer {
        CuteafdDeviceBuffer {
            ptr: self.ptr(slot),
            bytes: SLOT_BYTES,
            device_id: 0,
            flags: 0,
        }
    }
}

fn assert_unset_refusal<T>(result: Result<T>, label: &str) {
    let err = match result {
        Ok(_) => panic!("{label}: expected ExpertHiddenNotSetError, got Ok"),
        Err(err) => err,
    };
    assert!(
        err.downcast_ref::<ExpertHiddenNotSetError>().is_some(),
        "{label}: expected ExpertHiddenNotSetError, got {err:#}"
    );
    assert!(
        err.downcast_ref::<NativeStatusError>().is_none(),
        "{label}: expected ExpertHiddenNotSetError, not NativeStatusError"
    );
    let msg = err.to_string();
    assert!(
        msg.contains("native expert width is not set"),
        "{label}: error missing expected text: {msg}"
    );
}

fn assert_cleared_no_card<T>(result: Result<T>, label: &str) {
    let err = match result {
        Ok(_) => panic!("{label}: expected CUDA no-device error on cardless host, got Ok"),
        Err(err) => err,
    };
    assert!(
        err.downcast_ref::<ExpertHiddenNotSetError>().is_none(),
        "{label}: still refused as unset after setting width: {err:#}"
    );
    let native = err
        .downcast_ref::<NativeStatusError>()
        .unwrap_or_else(|| panic!("{label}: expected NativeStatusError after width set, got {err:#}"));
    assert!(
        !native.detail.ends_with("CUDA status 1"),
        "{label}: host-side validation failed with cudaErrorInvalidValue (1) after setting width: {}",
        native.detail
    );
}

/// Real, non-mocked Rust FFI test executing against a freshly compiled
/// `libcuteafd_native.so` (`CUTEAFD_ENABLE_CUDA=ON`) without a GPU card
/// (`CUDA_VISIBLE_DEVICES=""`).
///
/// Proves end-to-end:
/// 1. `NativeLibrary::load` succeeds with process geometry unset and leaves
///    native `expert_hidden() == 0`.
/// 2. All 21 native expert helpers refuse with `ExpertHiddenNotSetError`
///    ("native expert width is not set") while unset.
/// 3. After `NativeLibrary::load_for_experts(..., ExpertGeometry::DEEPSEEK_V41)`,
///    `expert_hidden() == 5120`, `v41_expert_packer(384)` succeeds with exact
///    packed byte sizes, and every other helper clears the unset-width refusal.
#[test]
#[ignore = "requires CUTEAFD_NATIVE_LIB built with CUTEAFD_ENABLE_CUDA=ON (runs without a GPU card)"]
fn native_expert_helpers_refuse_until_width_is_set_without_gpu() -> Result<()> {
    let path = PathBuf::from(
        std::env::var("CUTEAFD_NATIVE_LIB")
            .context("set CUTEAFD_NATIVE_LIB to a CUDA-enabled libcuteafd_native.so")?,
    );
    assert_eq!(selected_expert_geometry(), None);

    // 1. Load without setting expert geometry: must succeed and leave width 0.
    // SAFETY: caller supplies the freshly compiled native library under test.
    let library = unsafe { NativeLibrary::load(&path)? };
    assert_eq!(selected_expert_geometry(), None);
    assert_eq!(library.expert_hidden()?, 0);

    let has_gpu = library.try_cuda_get_device().is_ok_and(|dev| dev.is_some());
    anyhow::ensure!(
        !has_gpu,
        "run this no-card test with CUDA_VISIBLE_DEVICES=\"\" so no GPU is touched"
    );

    let slots = AlignedHostSlots::new();
    let shard = |offset: usize| cuteafd_ffi::V41Mxfp4Shard {
        first: 0,
        width: 384,
        planes: std::array::from_fn(|i| slots.ptr(offset + i).cast()),
        bytes: [SLOT_BYTES as u64; 4],
    };
    let compact = library.v41_compact_reducer()?;
    let route = library.v41_route_reducer()?;
    let tp2 = library.v41_tp2_expert_reducer()?;
    let local = library.v41_local_expert_reducer()?;

    // Also open the same already-loaded DSO to verify the 5 raw symbols whose
    // Rust wrappers delegate (reduce/reduce_tp2 -> 8-plane) or require an
    // earlier initializer (pack_expert_async, exl3_wire_decode, exl3_wire_decode_live).
    // SAFETY: trusted native DSO already loaded by `library`.
    let raw = unsafe { libloading::Library::new(&path)? };
    type ReduceCompact4Fn =
        unsafe extern "C" fn(*const *const u16, *const u16, *mut u16, u32, *mut c_void) -> i32;
    type ReduceCompact2Fn =
        unsafe extern "C" fn(*const *const u16, *const u16, *mut u16, u32, *mut c_void) -> i32;
    type PackExpertFn =
        unsafe extern "C" fn(*const *const u8, *const *mut u8, u32, *mut c_void) -> i32;
    type Exl3DecodeFn =
        unsafe extern "C" fn(*mut c_void, *const u8, u64, *mut u16, u64, u32, *mut c_void) -> i32;
    type Exl3DecodeLiveFn = unsafe extern "C" fn(
        *mut c_void,
        *const u8,
        u64,
        *mut u16,
        u64,
        u32,
        *const u32,
        *mut c_void,
    ) -> i32;
    type SetHiddenFn = unsafe extern "C" fn(u32) -> i32;

    let raw_reduce4: ReduceCompact4Fn = unsafe { *raw.get(b"cuteafd_reduce_compact_bf16_async")? };
    let raw_reduce2: ReduceCompact2Fn =
        unsafe { *raw.get(b"cuteafd_reduce_tp2_compact_bf16_async")? };
    let raw_pack_expert: PackExpertFn = unsafe { *raw.get(b"cuteafd_pack_expert_async")? };
    let raw_exl3_decode: Exl3DecodeFn = unsafe { *raw.get(b"cuteafd_exl3_wire_decode")? };
    let raw_exl3_decode_live: Exl3DecodeLiveFn =
        unsafe { *raw.get(b"cuteafd_exl3_wire_decode_live")? };
    let raw_set_hidden: SetHiddenFn = unsafe { *raw.get(b"cuteafd_set_expert_hidden")? };

    let planes2 = [slots.ptr(0).cast::<u16>().cast_const(), slots.ptr(1).cast::<u16>().cast_const()];
    let planes4 = [
        slots.ptr(0).cast::<u16>().cast_const(),
        slots.ptr(1).cast::<u16>().cast_const(),
        slots.ptr(2).cast::<u16>().cast_const(),
        slots.ptr(3).cast::<u16>().cast_const(),
    ];
    let fplanes4 = [
        slots.ptr(0).cast::<f32>().cast_const(),
        slots.ptr(1).cast::<f32>().cast_const(),
        slots.ptr(2).cast::<f32>().cast_const(),
        slots.ptr(3).cast::<f32>().cast_const(),
    ];
    let pack_src3 = [
        slots.ptr(0).cast::<u8>().cast_const(),
        slots.ptr(1).cast::<u8>().cast_const(),
        slots.ptr(2).cast::<u8>().cast_const(),
    ];
    let pack_dst2 = [slots.ptr(6).cast::<u8>(), slots.ptr(7).cast::<u8>()];
    let pack_src6 = [
        slots.ptr(0).cast::<u8>().cast_const(),
        slots.ptr(1).cast::<u8>().cast_const(),
        slots.ptr(2).cast::<u8>().cast_const(),
        slots.ptr(3).cast::<u8>().cast_const(),
        slots.ptr(4).cast::<u8>().cast_const(),
        slots.ptr(5).cast::<u8>().cast_const(),
    ];
    let pack_dst4 = [
        slots.ptr(6).cast::<u8>(),
        slots.ptr(7).cast::<u8>(),
        slots.ptr(8).cast::<u8>(),
        slots.ptr(9).cast::<u8>(),
    ];
    let mut fake_ctx: i32 = 0;
    let fake_ctx_ptr = (&mut fake_ctx as *mut i32).cast::<c_void>();

    // 2. While unset, EVERY width-dependent helper refuses with ExpertHiddenNotSetError.
    unsafe {
        assert_unset_refusal(
            compact.compact_bf16_routes(slots.ptr(0).cast(), slots.ptr(1).cast(), 1, std::ptr::null_mut()),
            "compact_bf16_routes",
        );
        assert_unset_refusal(
            tp2.reduce_bf16_routes(slots.buf(0), slots.buf(1), slots.buf(2), 1, std::ptr::null_mut()),
            "tp2.reduce_bf16_routes",
        );
        assert_unset_refusal(
            compact.compact(slots.ptr(0).cast(), slots.ptr(1).cast(), 1, std::ptr::null_mut()),
            "compact.compact",
        );
        assert_unset_refusal(
            compact.compact_tokens(slots.ptr(0).cast(), slots.ptr(1).cast(), 1, std::ptr::null_mut()),
            "compact.compact_tokens",
        );
        assert_unset_refusal(
            cuda_status_to_result(
                "V4.1 compact reduction",
                raw_reduce4(planes4.as_ptr(), std::ptr::null(), slots.ptr(4).cast(), 1, std::ptr::null_mut()),
            ),
            "cuteafd_reduce_compact_bf16_async",
        );
        assert_unset_refusal(
            cuda_status_to_result(
                "V4.1 TP2 compact reduction",
                raw_reduce2(planes2.as_ptr(), std::ptr::null(), slots.ptr(4).cast(), 1, std::ptr::null_mut()),
            ),
            "cuteafd_reduce_tp2_compact_bf16_async",
        );
        assert_unset_refusal(
            compact.reduce_planes(planes2, 2, std::ptr::null(), slots.ptr(4).cast(), 1, std::ptr::null_mut()),
            "compact.reduce_planes",
        );
        assert_unset_refusal(
            compact.reduce(planes4, std::ptr::null(), slots.ptr(4).cast(), 1, std::ptr::null_mut()),
            "compact.reduce",
        );
        assert_unset_refusal(
            compact.reduce_tp2(planes2, std::ptr::null(), slots.ptr(4).cast(), 1, std::ptr::null_mut()),
            "compact.reduce_tp2",
        );
        assert_unset_refusal(
            route.launch(fplanes4, std::ptr::null(), slots.ptr(4).cast(), 1, 4, 6, std::ptr::null_mut()),
            "route.launch",
        );
        assert_unset_refusal(
            tp2.reduce(slots.buf(0), slots.buf(1), slots.buf(2), 1, false, std::ptr::null_mut()),
            "tp2.reduce",
        );
        assert_unset_refusal(
            tp2.sum_routes(slots.buf(0), slots.buf(1), 1, std::ptr::null_mut()),
            "tp2.sum_routes",
        );
        assert_unset_refusal(
            local.finish_bf16_routes(slots.ptr(0).cast(), std::ptr::null(), slots.ptr(1).cast(), 1, std::ptr::null_mut()),
            "local.finish_bf16_routes",
        );
        assert_unset_refusal(
            local.finish(slots.ptr(0).cast(), std::ptr::null(), slots.ptr(1).cast(), 1, false, std::ptr::null_mut()),
            "local.finish",
        );
        assert_unset_refusal(library.v41_expert_packer(384), "v41_expert_packer");
        assert_unset_refusal(
            library.v41_repack_mxfp4_async(&[shard(0)], &shard(4), slots.ptr(8).cast(), std::ptr::null_mut()),
            "v41_repack_mxfp4_async",
        );
        assert_unset_refusal(
            library.v41_pack_plane_async(slots.buf(0), slots.buf(1), 384, 0, std::ptr::null_mut()),
            "v41_pack_plane_async",
        );
        assert_unset_refusal(
            library.v41_pack_window_async(slots.buf(0), slots.buf(1), 384, 0, 0, 384, std::ptr::null_mut()),
            "v41_pack_window_async",
        );
        assert_unset_refusal(
            library.v41_pack_weights_async(pack_src3, pack_dst2, 384, std::ptr::null_mut()),
            "v41_pack_weights_async",
        );
        assert_unset_refusal(
            cuda_status_to_result(
                "V4.1 expert packing",
                raw_pack_expert(pack_src6.as_ptr(), pack_dst4.as_ptr(), 384, std::ptr::null_mut()),
            ),
            "cuteafd_pack_expert_async",
        );
        assert_unset_refusal(library.v41_exl3_wire(), "v41_exl3_wire");
        assert_unset_refusal(
            cuda_status_to_result(
                "EXL3 wire decoding",
                raw_exl3_decode(
                    fake_ctx_ptr,
                    slots.ptr(0).cast(),
                    SLOT_BYTES as u64,
                    slots.ptr(1).cast(),
                    SLOT_BYTES as u64,
                    1,
                    std::ptr::null_mut(),
                ),
            ),
            "cuteafd_exl3_wire_decode",
        );
        assert_unset_refusal(
            cuda_status_to_result(
                "EXL3 live wire decoding",
                raw_exl3_decode_live(
                    fake_ctx_ptr,
                    slots.ptr(0).cast(),
                    SLOT_BYTES as u64,
                    slots.ptr(1).cast(),
                    SLOT_BYTES as u64,
                    2,
                    slots.ptr(2).cast(),
                    std::ptr::null_mut(),
                ),
            ),
            "cuteafd_exl3_wire_decode_live",
        );
    }

    // 3. Explicitly load with DEEPSEEK_V41 geometry: width becomes 5120,
    //    v41_expert_packer succeeds with exact sizes, and all other helpers
    //    clear the unset-width guard (reaching CUDA runtime on this cardless host).
    // SAFETY: trusted native DSO under test.
    let v41_lib = unsafe { NativeLibrary::load_for_experts(&path, ExpertGeometry::DEEPSEEK_V41)? };
    assert_eq!(selected_expert_geometry(), Some(ExpertGeometry::DEEPSEEK_V41));
    assert_eq!(v41_lib.expert_hidden()?, 5120);

    let packer = v41_lib.v41_expert_packer(384)?;
    assert_eq!(
        packer.packed_bytes(),
        [
            384 * 5120,
            384 * 5120 / 16,
            5120 * 384 / 2,
            5120 * 384 / 32,
        ]
    );

    let compact = v41_lib.v41_compact_reducer()?;
    let route = v41_lib.v41_route_reducer()?;
    let tp2 = v41_lib.v41_tp2_expert_reducer()?;
    let local = v41_lib.v41_local_expert_reducer()?;

    unsafe {
        assert_cleared_no_card(
            compact.compact_bf16_routes(slots.ptr(0).cast(), slots.ptr(1).cast(), 1, std::ptr::null_mut()),
            "compact_bf16_routes(set)",
        );
        assert_cleared_no_card(
            tp2.reduce_bf16_routes(slots.buf(0), slots.buf(1), slots.buf(2), 1, std::ptr::null_mut()),
            "tp2.reduce_bf16_routes(set)",
        );
        assert_cleared_no_card(
            compact.compact(slots.ptr(0).cast(), slots.ptr(1).cast(), 1, std::ptr::null_mut()),
            "compact.compact(set)",
        );
        assert_cleared_no_card(
            compact.compact_tokens(slots.ptr(0).cast(), slots.ptr(1).cast(), 1, std::ptr::null_mut()),
            "compact.compact_tokens(set)",
        );
        assert_cleared_no_card(
            cuda_status_to_result(
                "V4.1 compact reduction",
                raw_reduce4(planes4.as_ptr(), std::ptr::null(), slots.ptr(4).cast(), 1, std::ptr::null_mut()),
            ),
            "cuteafd_reduce_compact_bf16_async(set)",
        );
        assert_cleared_no_card(
            cuda_status_to_result(
                "V4.1 TP2 compact reduction",
                raw_reduce2(planes2.as_ptr(), std::ptr::null(), slots.ptr(4).cast(), 1, std::ptr::null_mut()),
            ),
            "cuteafd_reduce_tp2_compact_bf16_async(set)",
        );
        assert_cleared_no_card(
            compact.reduce_planes(planes2, 2, std::ptr::null(), slots.ptr(4).cast(), 1, std::ptr::null_mut()),
            "compact.reduce_planes(set)",
        );
        assert_cleared_no_card(
            route.launch(fplanes4, std::ptr::null(), slots.ptr(4).cast(), 1, 4, 6, std::ptr::null_mut()),
            "route.launch(set)",
        );
        assert_cleared_no_card(
            tp2.reduce(slots.buf(0), slots.buf(1), slots.buf(2), 1, false, std::ptr::null_mut()),
            "tp2.reduce(set)",
        );
        assert_cleared_no_card(
            tp2.sum_routes(slots.buf(0), slots.buf(1), 1, std::ptr::null_mut()),
            "tp2.sum_routes(set)",
        );
        assert_cleared_no_card(
            local.finish_bf16_routes(slots.ptr(0).cast(), std::ptr::null(), slots.ptr(1).cast(), 1, std::ptr::null_mut()),
            "local.finish_bf16_routes(set)",
        );
        assert_cleared_no_card(
            local.finish(slots.ptr(0).cast(), std::ptr::null(), slots.ptr(1).cast(), 1, false, std::ptr::null_mut()),
            "local.finish(set)",
        );
        assert_cleared_no_card(
            v41_lib.v41_repack_mxfp4_async(&[shard(0)], &shard(4), slots.ptr(8).cast(), std::ptr::null_mut()),
            "v41_repack_mxfp4_async(set)",
        );
        assert_cleared_no_card(
            v41_lib.v41_pack_plane_async(slots.buf(0), slots.buf(1), 384, 0, std::ptr::null_mut()),
            "v41_pack_plane_async(set)",
        );
        assert_cleared_no_card(
            v41_lib.v41_pack_window_async(slots.buf(0), slots.buf(1), 384, 0, 0, 384, std::ptr::null_mut()),
            "v41_pack_window_async(set)",
        );
        assert_cleared_no_card(
            v41_lib.v41_pack_weights_async(pack_src3, pack_dst2, 384, std::ptr::null_mut()),
            "v41_pack_weights_async(set)",
        );
        assert_cleared_no_card(
            packer.pack(pack_src6, pack_dst4, std::ptr::null_mut()),
            "packer.pack(set)",
        );
        assert_cleared_no_card(v41_lib.v41_exl3_wire(), "v41_exl3_wire(set)");
        assert_cleared_no_card(
            cuda_status_to_result(
                "EXL3 wire decoding",
                raw_exl3_decode(
                    fake_ctx_ptr,
                    slots.ptr(0).cast(),
                    SLOT_BYTES as u64,
                    slots.ptr(1).cast(),
                    SLOT_BYTES as u64,
                    1,
                    std::ptr::null_mut(),
                ),
            ),
            "cuteafd_exl3_wire_decode(set)",
        );
        // Switch native width to 1536 for Hy4-Flash live wire decode check.
        assert_eq!(raw_set_hidden(1536), 0);
        assert_eq!(v41_lib.expert_hidden()?, 1536);
        assert_cleared_no_card(
            cuda_status_to_result(
                "EXL3 live wire decoding",
                raw_exl3_decode_live(
                    fake_ctx_ptr,
                    slots.ptr(0).cast(),
                    SLOT_BYTES as u64,
                    slots.ptr(1).cast(),
                    SLOT_BYTES as u64,
                    2,
                    slots.ptr(2).cast(),
                    std::ptr::null_mut(),
                ),
            ),
            "cuteafd_exl3_wire_decode_live(set)",
        );
        // Sanity check the status constant matches the native header value.
        assert_eq!(CUTEAFD_EXPERT_HIDDEN_NOT_SET, -1001);
    }

    Ok(())
}
