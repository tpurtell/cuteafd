//! Records the compiler version for ready reports (`CUTEAFD_BUILD_TOOLCHAIN`).
//! Never put a commit or other per-checkout value here: it would recompile the
//! daemon at every commit. `cuteafd_core::build_identity` has the commit.
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=RUSTC");
    let compiler = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    let toolchain = Command::new(compiler).arg("-vV").output().ok()
        .filter(|output| output.status.success())
        .map(|output| String::from_utf8_lossy(&output.stdout).lines()
            .map(str::trim).collect::<Vec<_>>().join("; "))
        .filter(|text| !text.is_empty()).unwrap_or_else(|| "unknown".into());
    println!("cargo:rustc-env=CUTEAFD_BUILD_TOOLCHAIN={toolchain}");
}
