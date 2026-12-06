//! Bakes the source identity (git remote, commit, dirty) into the binary for
//! report footers. A frozen WIP or release source tree has no `.git`; its
//! `BUILD_IDENTITY.json` (written by `wip.sh`) carries the same facts. At run
//! time release images override all of this with `CUTEAFD_ENGINE_COMMIT` and
//! `CUTEAFD_RELEASE_VERSION`.
use std::path::Path;
use std::process::Command;

fn git(dir: &Path, args: &[&str]) -> Option<String> {
    // Never let `git status` rewrite `.git/index` (which invalidates the watched index path
    // right after this build script starts and races on `index.lock` with parallel build scripts).
    let output = Command::new("git").arg("--no-optional-locks").arg("-C").arg(dir).args(args).output().ok()?;
    output.status.success().then(|| String::from_utf8_lossy(&output.stdout).trim().to_string())
}

fn rerun_if_changed(path: &Path) {
    // Missing rerun-if-changed paths force Cargo to treat the build script as dirty on every run.
    if path.exists() {
        println!("cargo:rerun-if-changed={}", path.display());
    }
}

fn main() {
    let manifest = std::env::var("CARGO_MANIFEST_DIR").unwrap_or_else(|_| ".".into());
    let root = Path::new(&manifest).join("../../..");
    rerun_if_changed(&Path::new(&manifest).join("build.rs"));
    let identity = root.join("BUILD_IDENTITY.json");
    rerun_if_changed(&identity);
    println!("cargo:rerun-if-env-changed=CUTEAFD_BUILD_COMMIT");
    let (mut remote, mut commit, mut dirty) = (String::new(), String::new(), String::new());
    if let Ok(text) = std::fs::read_to_string(&identity) {
        let field = |name: &str| -> String {
            // A flat JSON object of strings and booleans; no JSON crate in build deps.
            let key = format!("\"{name}\"");
            let Some(at) = text.find(&key) else { return String::new() };
            let rest = text[at + key.len()..].trim_start().trim_start_matches(':').trim_start();
            if let Some(rest) = rest.strip_prefix('"') {
                rest.split('"').next().unwrap_or_default().to_string()
            } else {
                rest.split([',', '}', '\n']).next().unwrap_or_default().trim().to_string()
            }
        };
        (remote, commit, dirty) = (field("remote"), field("commit"), field("dirty"));
    }
    // Docker may create an empty bind-mount placeholder for the identity file.
    if commit.is_empty() {
        if let Some(head) = git(&root, &["rev-parse", "HEAD"]) {
            commit = head;
            remote = git(&root, &["config", "--get", "remote.origin.url"]).unwrap_or_default();
            dirty = git(&root, &["status", "--porcelain", "--untracked-files=no"])
                .map(|s| (!s.is_empty()).to_string()).unwrap_or_default();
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
        }
    }
    // The daemon's stamp (wip.sh) when nothing else named the commit.
    let stamp = root.join(".cuteafd-source-revision");
    rerun_if_changed(&stamp);
    if commit.is_empty() {
        if let Ok(text) = std::fs::read_to_string(&stamp) {
            let mut words = text.split_whitespace();
            commit = words.next().unwrap_or_default().to_string();
            dirty = (words.next() == Some("dirty")).to_string();
        }
    }
    if let Ok(value) = std::env::var("CUTEAFD_BUILD_COMMIT") {
        if !value.trim().is_empty() {
            commit = value;
        }
    }
    if commit.trim().is_empty() {
        commit = "unknown".to_string();
    }
    agentic_repo(Path::new(&manifest));
    println!("cargo:rustc-env=CUTEAFD_BUILD_REMOTE={remote}");
    println!("cargo:rustc-env=CUTEAFD_BUILD_COMMIT={commit}");
    println!("cargo:rustc-env=CUTEAFD_BUILD_DIRTY={dirty}");
}

/// The agentic panel's fixture repository (scripts/fixtures/agentic-repo) compiled in:
/// `$OUT_DIR/agentic_repo.rs` lists (relative path, contents).
fn agentic_repo(manifest: &Path) {
    let root = manifest.join("../../../scripts/fixtures/agentic-repo");
    rerun_if_changed(&root);
    let mut files = Vec::new();
    let mut stack = vec![root.clone()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else { continue };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                if path.file_name().is_some_and(|n| n != "__pycache__") {
                    stack.push(path);
                }
            } else if path.extension().is_none_or(|e| e != "pyc") {
                rerun_if_changed(&path);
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
