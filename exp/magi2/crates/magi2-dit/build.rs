use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=../../native/cuda/magi2_ops.h");
    println!("cargo:rerun-if-changed=../../native/cuda/magi2_ops.cu");

    if env::var_os("CARGO_FEATURE_CUDA_OPS").is_none() {
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let cu_path = manifest_dir.join("../../native/cuda/magi2_ops.cu");
    let obj_path = out_dir.join("magi2_ops.o");
    let lib_path = out_dir.join("libmagi2_ops.a");

    let status = Command::new("nvcc")
        .args([
            "-c",
            "-O3",
            "--std=c++17",
            "-Xcompiler",
            "-fPIC,-Wall,-Wextra",
            "-gencode=arch=compute_120,code=sm_120",
            "-gencode=arch=compute_121,code=sm_121",
            "-o",
        ])
        .arg(&obj_path)
        .arg(&cu_path)
        .status()
        .expect("failed to invoke nvcc for magi2_ops.cu");
    assert!(status.success(), "nvcc failed compiling magi2_ops.cu");

    let ar_status = Command::new("ar")
        .args(["rcs"])
        .arg(&lib_path)
        .arg(&obj_path)
        .status()
        .expect("failed to invoke ar");
    assert!(ar_status.success(), "ar failed archiving libmagi2_ops.a");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=magi2_ops");
    println!("cargo:rustc-link-search=native=/usr/local/cuda/lib64");
    println!("cargo:rustc-link-lib=cudart");
    println!("cargo:rustc-link-lib=stdc++");
}
