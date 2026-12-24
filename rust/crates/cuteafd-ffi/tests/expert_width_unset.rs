#![cfg(target_os = "linux")]

use anyhow::Result;
use cuteafd_core::{selected_expert_geometry, ExpertGeometry};
use cuteafd_ffi::{
    cuda_status_to_result, native_library_lifetime_fixture::Fixture, ExpertHiddenNotSetError,
    NativeLibrary, NativeStatusError, CUTEAFD_EXPERT_HIDDEN_NOT_SET,
};

/// Isolated integration test proving:
/// - `NativeLibrary::load` succeeds without a geometry set and does NOT invoke
///   the V4.1 fallback width (leaves native `expert_hidden() == 0` and
///   `selected_expert_geometry() == None`);
/// - `cuda_status_to_result` translates `CUTEAFD_EXPERT_HIDDEN_NOT_SET` into
///   `ExpertHiddenNotSetError` with a clear actionable message (not an opaque
///   `NativeStatusError`);
/// - `NativeLibrary::load_for_experts` explicitly sets process geometry and
///   hands its width to the native library, and subsequent `NativeLibrary::load`
///   preserves that explicitly selected width.
#[test]
fn load_without_geometry_leaves_native_width_unset_until_explicitly_selected() -> Result<()> {
    assert_eq!(selected_expert_geometry(), None);
    let fixture = Fixture::build_for_tests()?;

    let unloaded_geom_lib = fixture.load()?;
    let module_path = unloaded_geom_lib.loaded_path().to_path_buf();
    assert_eq!(
        selected_expert_geometry(),
        None,
        "NativeLibrary::load must not claim or fall back to V4.1 expert geometry"
    );
    assert_eq!(
        unloaded_geom_lib.expert_hidden()?,
        0,
        "NativeLibrary::load must leave native expert width unset when geometry was not set"
    );
    drop(unloaded_geom_lib);

    let err = cuda_status_to_result("V4.1 compact reduction", CUTEAFD_EXPERT_HIDDEN_NOT_SET)
        .expect_err("unset width status must return an error");
    let typed = err
        .downcast_ref::<ExpertHiddenNotSetError>()
        .expect("unset width status must map to ExpertHiddenNotSetError");
    assert_eq!(typed.context, "V4.1 compact reduction");
    assert!(
        err.downcast_ref::<NativeStatusError>().is_none(),
        "unset-width refusal is a host configuration error, not a device NativeStatusError"
    );
    let message = err.to_string();
    assert!(
        message.contains("native expert width is not set")
            && message.contains("set_expert_geometry")
            && message.contains("load_for_experts"),
        "unexpected error message: {message}"
    );

    // Non-zero ordinary CUDA status continues to map to NativeStatusError.
    let cuda_err = cuda_status_to_result("V4.1 compact reduction", 1)
        .expect_err("CUDA status 1 must return an error");
    assert!(cuda_err.downcast_ref::<ExpertHiddenNotSetError>().is_none());
    assert!(cuda_err.downcast_ref::<NativeStatusError>().is_some());

    // Explicit load_for_experts sets both Rust process geometry and native width.
    // SAFETY: trusted CPU fixture DSO built by this test.
    let glm_lib =
        unsafe { NativeLibrary::load_for_experts(&module_path, ExpertGeometry::GLM5)? };
    assert_eq!(selected_expert_geometry(), Some(ExpertGeometry::GLM5));
    assert_eq!(glm_lib.expert_hidden()?, ExpertGeometry::GLM5.hidden);

    // Subsequent NativeLibrary::load forwards the explicitly selected width.
    let reloaded = fixture.load()?;
    assert_eq!(reloaded.expert_hidden()?, ExpertGeometry::GLM5.hidden);
    Ok(())
}
