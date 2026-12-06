//! Records the engine source revision for the live console's header:
//! `CUTEAFD_BUILD_COMMIT` and `CUTEAFD_BUILD_DIRTY` (1 when tracked files had
//! uncommitted changes). Git checkouts are asked directly; WIP slot copies
//! (no `.git`) carry `.cuteafd-source-revision` written by `wip.sh`
//! (`<commit> [dirty]`). Release images also set `CUTEAFD_ENGINE_COMMIT` at run time.
use std::path::Path;
use std::process::Command;

fn git(root: &Path, args: &[&str]) -> Option<String> {
    // Never let `git status` rewrite `.git/index` (which invalidates the watched index path
    // right after this build script starts and races on `index.lock` with parallel build scripts).
    let output = Command::new("git").arg("--no-optional-locks").arg("-C").arg(root).args(args).output().ok()?;
    output.status.success().then(|| String::from_utf8_lossy(&output.stdout).trim().to_string())
}

fn rerun_if_changed(path: &Path) {
    // Missing rerun-if-changed paths force Cargo to treat the build script as dirty on every run.
    if path.exists() {
        println!("cargo:rerun-if-changed={}", path.display());
    }
}

fn main() {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR");
    let root = Path::new(&manifest).join("../../..");
    let stamp = root.join(".cuteafd-source-revision");
    rerun_if_changed(&stamp);
    // Any crate source edit can change the dirty state.
    rerun_if_changed(&Path::new(&manifest).join(".."));
    let (commit, dirty) = match git(&root, &["rev-parse", "HEAD"]) {
        Some(commit) => {
            for rel in ["HEAD", "index", "logs/HEAD"] {
                if let Some(path) = git(&root, &["rev-parse", "--path-format=absolute", "--git-path", rel]) {
                    rerun_if_changed(Path::new(&path));
                }
            }
            if let Some(sym) = git(&root, &["rev-parse", "--symbolic-full-name", "HEAD"]) {
                if !sym.is_empty() && sym != "HEAD" {
                    if let Some(path) = git(&root, &["rev-parse", "--path-format=absolute", "--git-path", &sym]) {
                        rerun_if_changed(Path::new(&path));
                    }
                }
            }
            let dirty = git(&root, &["status", "--porcelain", "--untracked-files=no"]).is_some_and(|s| !s.is_empty());
            (commit, dirty)
        }
        None => match std::fs::read_to_string(&stamp) {
            Ok(text) => {
                let mut words = text.split_whitespace();
                (words.next().unwrap_or_default().to_string(), words.next() == Some("dirty"))
            }
            Err(_) => (String::new(), false),
        },
    };
    let commit = if commit.trim().is_empty() { "unknown" } else { &commit };
    println!("cargo:rustc-env=CUTEAFD_BUILD_COMMIT={commit}");
    println!("cargo:rustc-env=CUTEAFD_BUILD_DIRTY={}", u8::from(dirty));
    println!("cargo:rerun-if-env-changed=RUSTC");
    let compiler = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    let toolchain = Command::new(compiler).arg("-vV").output().ok()
        .filter(|output| output.status.success())
        .map(|output| String::from_utf8_lossy(&output.stdout).lines()
            .map(str::trim).collect::<Vec<_>>().join("; "))
        .filter(|text| !text.is_empty()).unwrap_or_else(|| "unknown".into());
    println!("cargo:rustc-env=CUTEAFD_BUILD_TOOLCHAIN={toolchain}");
}
