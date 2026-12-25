use std::path::PathBuf;
use std::process::Command;

fn main() {
    let repo = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap()).join("../../..").canonicalize().unwrap();
    let out = PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
    for input in ["native/CMakeLists.txt", "native/shared/src", "native/shared/include", "native/families/deepseek_v41/include",
        "scripts/build/prepare-xgrammar-unicode.py", "scripts/build/verify-xgrammar-source.py", "third_party/xgrammar",
        "third_party/xgrammar.lock.json", "rust/crates/cuteafd-core/src/dspark_verify.rs"] {
        println!("cargo:rerun-if-changed={}", repo.join(input).display());
    }
    // The dev container has no git folder for the submodule; CMake checks the
    // content of a copy without one.
    let source = out.join("xgrammar");
    let _ = std::fs::remove_dir_all(&source);
    let copied = Command::new("cp").arg("-a").arg(repo.join("third_party/xgrammar")).arg(&source).status();
    assert!(copied.is_ok_and(|status| status.success()), "copy third_party/xgrammar");
    std::fs::remove_file(source.join(".git")).expect("third_party/xgrammar is a submodule");
    // Optimized in every profile, and the same bytes from every checkout.
    let remap = |path: &PathBuf, name: &str| format!("-ffile-prefix-map={}={name}", path.display());
    cmake::Config::new(repo.join("native")).profile("Release").build_target("cuteafd_native")
        .cxxflag(remap(&out, "OUT_DIR")).cxxflag(remap(&repo, "REPO_ROOT"))
        .define("CUTEAFD_XGRAMMAR_SOURCE_DIR", &source).build();
}
