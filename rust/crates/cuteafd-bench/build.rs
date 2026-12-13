//! The agentic panel's fixture repository (scripts/fixtures/agentic-repo) compiled in:
//! `$OUT_DIR/agentic_repo.rs` lists (relative path, contents).
use std::path::Path;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let manifest = std::env::var("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR");
    let root = Path::new(&manifest).join("../../../scripts/fixtures/agentic-repo");
    if root.exists() {
        println!("cargo:rerun-if-changed={}", root.display());
    }
    let mut files = Vec::new();
    let mut stack = vec![root.clone()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else { continue };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                if path.file_name().is_some_and(|n| n != "__pycache__") {
                    println!("cargo:rerun-if-changed={}", path.display());
                    stack.push(path);
                }
            } else if path.extension().is_none_or(|e| e != "pyc") {
                println!("cargo:rerun-if-changed={}", path.display());
                files.push(path);
            }
        }
    }
    files.sort();
    let mut out = String::from("pub static AGENTIC_REPO: &[(&str, &str)] = &[\n");
    for file in files {
        let relative = file.strip_prefix(&root).unwrap_or(&file).display().to_string();
        // Generated source must not carry the checkout path into the cache key.
        let contents = std::fs::read_to_string(&file).expect("read agentic fixture");
        out.push_str(&format!("    ({relative:?}, {contents:?}),\n"));
    }
    out.push_str("];\n");
    let target = Path::new(&std::env::var("OUT_DIR").expect("OUT_DIR")).join("agentic_repo.rs");
    if std::fs::read_to_string(&target).ok().as_deref() != Some(out.as_str()) {
        std::fs::write(&target, out).expect("write agentic_repo.rs");
    }
}
