use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=../../native/cuda/magi2_ops.h");
    println!("cargo:rerun-if-changed=../../native/cuda/magi2_ops.cu");
    println!("cargo:rerun-if-changed=../../native/cuda/magi2_quant_attn.h");
    println!("cargo:rerun-if-changed=../../native/cuda/magi2_quant_attn.cu");
    println!("cargo:rerun-if-changed=../../native/cuda/magi2_runtime.h");
    println!("cargo:rerun-if-changed=../../native/cuda/magi2_runtime.cu");

    if env::var_os("CARGO_FEATURE_CUDA_OPS").is_none() {
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let cuda_dir = manifest_dir.join("../../native/cuda");

    let sources = [
        ("magi2_ops.cu", "magi2_ops.o"),
        ("magi2_quant_attn.cu", "magi2_quant_attn.o"),
        ("magi2_runtime.cu", "magi2_runtime.o"),
    ];
    let mut objects = Vec::with_capacity(sources.len());

    let nvcc = env::var("NVCC").unwrap_or_else(|_| "/usr/local/cuda/bin/nvcc".to_string());
    let nvcc_bin = if PathBuf::from(&nvcc).exists() {
        nvcc
    } else {
        "nvcc".to_string()
    };

    for (src_name, obj_name) in sources {
        let cu_path = cuda_dir.join(src_name);
        let obj_path = out_dir.join(obj_name);
        let status = Command::new(&nvcc_bin)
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
            .unwrap_or_else(|e| panic!("failed to invoke nvcc for {src_name}: {e}"));
        assert!(status.success(), "nvcc failed compiling {src_name}");
        objects.push(obj_path);
    }

    let lib_path = out_dir.join("libmagi2_ops.a");
    let mut ar_cmd = Command::new("ar");
    ar_cmd.args(["rcs"]).arg(&lib_path);
    for obj in &objects {
        ar_cmd.arg(obj);
    }
    let ar_status = ar_cmd.status().expect("failed to invoke ar");
    assert!(ar_status.success(), "ar failed archiving libmagi2_ops.a");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=magi2_ops");
    println!("cargo:rustc-link-search=native=/usr/local/cuda/lib64");
    println!("cargo:rustc-link-lib=cudart");
    println!("cargo:rustc-link-lib=cublasLt");
    println!("cargo:rustc-link-lib=dl");
    println!("cargo:rustc-link-lib=stdc++");
}
