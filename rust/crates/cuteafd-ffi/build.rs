use std::env;
use std::path::PathBuf;
use std::process::Command;

fn run(command: &mut Command) {
    let status = command.status().expect("run native test fixture build command");
    assert!(status.success(), "native test fixture build failed: {command:?}");
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if env::var_os("CARGO_FEATURE_DEV_GATHER1519").is_some() {
        println!("cargo:rerun-if-changed=src/gather1519.cu");
        println!("cargo:rerun-if-changed=../../../scripts/build/assert-build-filesystem.py");
        println!("cargo:rerun-if-env-changed=CUDA_HOME");
        let cuda = PathBuf::from(env::var_os("CUDA_HOME").unwrap_or_else(|| "/usr/local/cuda".into()));
        let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
        run(Command::new("python3").arg("../../../scripts/build/assert-build-filesystem.py").arg(&out));
        run(Command::new(cuda.join("bin/nvcc")).env("TMPDIR", &out)
            .args(["-lib", "-O3", "-std=c++17", "-Xcompiler=-fPIC",
                "-gencode=arch=compute_120,code=sm_120", "-gencode=arch=compute_121,code=sm_121",
                "src/gather1519.cu", "-o"]).arg(out.join("libgather1519.a")));
        println!("cargo:rustc-link-search=native={}", out.display());
        println!("cargo:rustc-link-search=native={}", cuda.join("lib64").display());
        println!("cargo:rustc-link-lib=static=gather1519");
        println!("cargo:rustc-link-lib=dylib=cudart");
        println!("cargo:rustc-link-lib=dylib=stdc++");
    }
    // Only dev-dependencies enable this feature; ordinary serving builds do no
    // fixture work and need neither Python nor a C/C++ compiler for this crate.
    if env::var_os("CARGO_FEATURE_TEST_SUPPORT").is_none() {
        return;
    }
    let manifest = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let repo = manifest.join("../../..");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    for input in [
        "rust/crates/cuteafd-ffi/tests/fixtures/native_library_lifetime.c",
        "rust/crates/cuteafd-ffi/tests/fixtures/native_library_live_rows.c",
        "rust/crates/cuteafd-ffi/tests/fixtures/native_library_kernels.cc",
        "rust/crates/cuteafd-ffi/tests/fixtures/native_library_kernels_fixture.c",
        "native/families/deepseek_v41/include/cuteafd_v41_live_rows.h",
        "native/shared/cuda/expert_pack_layout.h",
        "native/shared/cuda/fp8_load_quant.h",
        "native/shared/cuda/load_scale_gather.h",
        "native/shared/include/memory_failure.h",
        "native/shared/include/cuteafd_memory_kind.h",
        "native/shared/include/cuteafd_rdma_gpu_landing_probe.h",
        "native/shared/src/rdma_pci_topology.h",
        "python/tools/lib/mxfp4_layouts.py",
        "scripts/build/mxfp4-layouts.json",
        "scripts/build/assert-build-filesystem.py",
    ] {
        println!("cargo:rerun-if-changed=../../../{input}");
    }
    run(Command::new("python3")
        .arg(repo.join("scripts/build/assert-build-filesystem.py")).arg(&out));
    run(Command::new("python3")
        .arg(repo.join("python/tools/lib/mxfp4_layouts.py"))
        .arg("--header").arg(out.join("cuteafd_mxfp4_layouts.h")));
    // Cargo's caller already holds the compile slot. Never acquire a nested
    // build slot here, or spawn a compiler from inside a timed test body.
    let compiler = |program: &str| {
        let mut command = Command::new("nice");
        command.args(["-n", "19", program]).env("TMPDIR", &out);
        command
    };
    let fixtures = manifest.join("tests/fixtures");
    // Use relative source names, prefix remapping, and no build-id so
    // liblifetime_fixture.so (embedded via include_bytes!) is byte-identical
    // across different checkout/worktree/jNNNN paths and never busts kache
    // for cuteafd-ffi and its downstream crates (#738).
    let out_canon = std::fs::canonicalize(&out).unwrap_or_else(|_| out.clone());
    let repo_canon = std::fs::canonicalize(&repo).unwrap_or_else(|_| repo.clone());
    let out_remap = format!("-ffile-prefix-map={}={}", out_canon.display(), "OUT_DIR");
    let repo_remap = format!("-ffile-prefix-map={}={}", repo_canon.display(), "REPO_ROOT");
    for (source, object) in [("native_library_lifetime.c", "fixture.o"), ("native_library_live_rows.c", "live_rows.o")] {
        run(compiler("cc")
            .current_dir(&fixtures)
            .args(["-c", "-fPIC", "-O0", "-Wall", "-Wextra", "-Werror", "-frandom-seed=cuteafd-ffi-fixture"])
            .arg(&out_remap)
            .arg(&repo_remap)
            .arg(source)
            .arg("-I").arg(&out).arg("-o").arg(out.join(object)));
    }
    run(compiler("c++")
        .current_dir(&fixtures)
        .args(["-std=c++17", "-c", "-fPIC", "-O1", "-Wall", "-Wextra", "-Werror", "-frandom-seed=cuteafd-ffi-kernels"])
        .arg(&out_remap)
        .arg(&repo_remap)
        .arg("native_library_kernels.cc")
        .arg("-o").arg(out.join("kernels.o")));
    for (module, objects) in [("liblifetime_fixture.so", &["fixture.o", "kernels.o"][..]),
        ("liblifetime_fixture_live.so", &["fixture.o", "kernels.o", "live_rows.o"])] {
        run(compiler("c++").args(["-shared", "-fPIC", "-Wl,--build-id=none"])
            .args(objects.iter().map(|object| out.join(object)))
            .arg("-o").arg(out.join(module)));
    }
    run(compiler("cc")
        .args(["-shared", "-fPIC", "-O0", "-Wall", "-Wextra", "-Werror"])
        .arg(fixtures.join("native_library_kernels_fixture.c"))
        .arg("-o").arg(out.join("libcuteafd_kernels.so")));
}
