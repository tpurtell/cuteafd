//! Which source the running program was packaged from. Nothing is compiled in,
//! so a new commit rebuilds nothing: packaging writes the commit, dirty state
//! and remote to one sidecar file (`COMPILER_PROVENANCE.json`) beside the
//! artifacts. Without that file (a bare `cargo build`) all three are unknown;
//! code that publishes results refuses then.
use std::ffi::OsStr;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

const FILE_NAME: &str = "COMPILER_PROVENANCE.json";
/// Container mount path written by `scripts/build/write-compiler-provenance.py`
/// and staged into `/opt/cuteafd/share/` by `run-family.sh` / `golden-run.py`.
const INSTALLED_FILE: &str = "/opt/cuteafd/share/COMPILER_PROVENANCE.json";

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BuildIdentity {
    pub commit: Option<String>,
    pub dirty: Option<bool>,
    pub remote: Option<String>,
}

/// The installed build's identity, read once.
pub fn build_identity() -> &'static BuildIdentity {
    static IDENTITY: OnceLock<BuildIdentity> = OnceLock::new();
    IDENTITY.get_or_init(|| {
        let exe = std::env::current_exe().ok();
        load_from(&candidate_paths(exe.as_deref()))
    })
}

fn candidate_paths(exe: Option<&Path>) -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    let mut push = |path: PathBuf| {
        if !candidates.contains(&path) {
            candidates.push(path);
        }
    };
    if let Some(dir) = exe.and_then(Path::parent) {
        // Direct WIP slot or build output directory: `<dir>/COMPILER_PROVENANCE.json`.
        push(dir.join(FILE_NAME));
        if let Some(parent) = dir.parent() {
            // Staged WIP layout or container: `<prefix>/bin/cuteafd` -> `<prefix>/share/COMPILER_PROVENANCE.json`.
            push(parent.join("share").join(FILE_NAME));
            if let Some(grandparent) = parent.parent() {
                // Host-ISA variant in staged layout or container: `<prefix>/bin/<isa>/cuteafd` -> `<prefix>/share/COMPILER_PROVENANCE.json`.
                if parent.file_name() == Some(OsStr::new("bin")) {
                    push(grandparent.join("share").join(FILE_NAME));
                }
                // Host-ISA variant in WIP slot: `<slot>/.cuteafd-wip/bin-variants/<isa>/cuteafd` -> `<slot>/.cuteafd-wip/COMPILER_PROVENANCE.json`.
                if parent.file_name() == Some(OsStr::new("bin-variants")) {
                    push(grandparent.join(FILE_NAME));
                }
            }
        }
    }
    // Container fallback when a test binary runs outside `/opt/cuteafd/bin` against a mounted slot.
    push(PathBuf::from(INSTALLED_FILE));
    candidates
}

fn load_from(candidates: &[PathBuf]) -> BuildIdentity {
    for path in candidates {
        match std::fs::read(path) {
            Ok(bytes) => return BuildIdentity::parse(&bytes),
            Err(err) if matches!(err.kind(), ErrorKind::NotFound | ErrorKind::NotADirectory) => continue,
            Err(_) => return BuildIdentity::default(),
        }
    }
    BuildIdentity::default()
}

impl BuildIdentity {
    fn parse(file: &[u8]) -> Self {
        let file: serde_json::Value = serde_json::from_slice(file).unwrap_or_default();
        let source = &file["source"];
        let text = |name: &str| source[name].as_str().map(str::trim)
            .filter(|value| !value.is_empty() && *value != "unknown").map(str::to_string);
        let commit = text("commit");
        // A dirty flag says nothing without the commit it is relative to.
        let dirty = commit.as_ref().and_then(|_| source["dirty"].as_bool());
        Self { commit, dirty, remote: text("remote") }
    }

    /// The commit for a report, or `unknown`.
    pub fn commit(&self) -> &str {
        self.commit.as_deref().unwrap_or("unknown")
    }

    /// The `source_dirty` value of a ready report: `0`, `1` or `unknown`.
    pub fn dirty(&self) -> &'static str {
        match self.dirty { Some(false) => "0", Some(true) => "1", None => "unknown" }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let n = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!("cuteafd-build-id-{label}-{}-{n}", std::process::id()));
            std::fs::create_dir_all(&path).unwrap();
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn read(text: &str) -> BuildIdentity {
        BuildIdentity::parse(text.as_bytes())
    }

    #[test]
    fn reads_the_packaged_identity() {
        let identity = read(r#"{"schema":1,"source":{"remote":"r","commit":"abc","dirty":true}}"#);
        assert_eq!((identity.commit(), identity.dirty(), identity.remote.as_deref()), ("abc", "1", Some("r")));
        assert_eq!(read(r#"{"source":{"commit":"abc","dirty":false}}"#).dirty(), "0");
    }

    #[test]
    fn a_missing_or_incomplete_file_is_unknown() {
        for text in [
            "",
            "{}",
            r#"{"source":{"commit":"unknown","dirty":false}}"#,
            r#"{"source":{"commit":"","dirty":false}}"#,
            r#"{"source":{"commit":"   ","dirty":false}}"#,
        ] {
            let identity = read(text);
            assert_eq!((identity.commit(), identity.dirty()), ("unknown", "unknown"), "{text}");
        }
        assert_eq!(read(r#"{"source":{"commit":"abc","dirty":null}}"#).dirty, None);
    }

    #[test]
    fn candidate_paths_cover_wip_slots_staged_layouts_variants_and_containers() {
        // Container base binary deduplicates `/opt/cuteafd/share/COMPILER_PROVENANCE.json`.
        assert_eq!(
            candidate_paths(Some(Path::new("/opt/cuteafd/bin/cuteafd"))),
            vec![
                PathBuf::from("/opt/cuteafd/bin/COMPILER_PROVENANCE.json"),
                PathBuf::from("/opt/cuteafd/share/COMPILER_PROVENANCE.json"),
            ]
        );
        // Container host-ISA variant reaches `/opt/cuteafd/share/COMPILER_PROVENANCE.json`.
        assert_eq!(
            candidate_paths(Some(Path::new("/opt/cuteafd/bin/x86-64-v4/cuteafd"))),
            vec![
                PathBuf::from("/opt/cuteafd/bin/x86-64-v4/COMPILER_PROVENANCE.json"),
                PathBuf::from("/opt/cuteafd/bin/share/COMPILER_PROVENANCE.json"),
                PathBuf::from("/opt/cuteafd/share/COMPILER_PROVENANCE.json"),
            ]
        );
        // Host-staged WIP layout (base and ISA variant).
        assert_eq!(
            candidate_paths(Some(Path::new("/cache/wip-run/slot@1234/bin/cuteafd"))),
            vec![
                PathBuf::from("/cache/wip-run/slot@1234/bin/COMPILER_PROVENANCE.json"),
                PathBuf::from("/cache/wip-run/slot@1234/share/COMPILER_PROVENANCE.json"),
                PathBuf::from(INSTALLED_FILE),
            ]
        );
        assert_eq!(
            candidate_paths(Some(Path::new("/cache/wip-run/slot@1234/bin/x86-64-v4/cuteafd"))),
            vec![
                PathBuf::from("/cache/wip-run/slot@1234/bin/x86-64-v4/COMPILER_PROVENANCE.json"),
                PathBuf::from("/cache/wip-run/slot@1234/bin/share/COMPILER_PROVENANCE.json"),
                PathBuf::from("/cache/wip-run/slot@1234/share/COMPILER_PROVENANCE.json"),
                PathBuf::from(INSTALLED_FILE),
            ]
        );
        // Direct WIP slot (base and bin-variants ISA).
        assert_eq!(
            candidate_paths(Some(Path::new("/wip/slots/s/coordinator/workspace/.cuteafd-wip/cuteafd"))),
            vec![
                PathBuf::from("/wip/slots/s/coordinator/workspace/.cuteafd-wip/COMPILER_PROVENANCE.json"),
                PathBuf::from("/wip/slots/s/coordinator/workspace/share/COMPILER_PROVENANCE.json"),
                PathBuf::from(INSTALLED_FILE),
            ]
        );
        assert_eq!(
            candidate_paths(Some(Path::new("/wip/slots/s/coordinator/workspace/.cuteafd-wip/bin-variants/x86-64-v4/cuteafd"))),
            vec![
                PathBuf::from("/wip/slots/s/coordinator/workspace/.cuteafd-wip/bin-variants/x86-64-v4/COMPILER_PROVENANCE.json"),
                PathBuf::from("/wip/slots/s/coordinator/workspace/.cuteafd-wip/bin-variants/share/COMPILER_PROVENANCE.json"),
                PathBuf::from("/wip/slots/s/coordinator/workspace/.cuteafd-wip/COMPILER_PROVENANCE.json"),
                PathBuf::from(INSTALLED_FILE),
            ]
        );
        // Bare cargo build must not probe grandparent root for an unrelated provenance file.
        assert_eq!(
            candidate_paths(Some(Path::new("/repo/target/release/cuteafd"))),
            vec![
                PathBuf::from("/repo/target/release/COMPILER_PROVENANCE.json"),
                PathBuf::from("/repo/target/share/COMPILER_PROVENANCE.json"),
                PathBuf::from(INSTALLED_FILE),
            ]
        );
    }

    #[test]
    fn load_from_prefers_closest_sidecar_and_fails_closed_on_malformed_closer_file() {
        let root = TempDir::new("lookup");
        let wip_dir = root.path().join(".cuteafd-wip");
        let variant_dir = wip_dir.join("bin-variants/x86-64-v4");
        let staged_bin = root.path().join("staged/bin");
        let staged_v4 = staged_bin.join("x86-64-v4");
        let staged_share = root.path().join("staged/share");
        for dir in [&variant_dir, &staged_v4, &staged_share] {
            std::fs::create_dir_all(dir).unwrap();
        }
        let write_prov = |path: PathBuf, commit: &str, dirty: bool| {
            std::fs::write(
                path,
                format!(r#"{{"schema":1,"source":{{"remote":"https://example/r","commit":"{commit}","dirty":{dirty}}}}}"#),
            ).unwrap();
        };

        // Direct WIP slot and its bin-variants/<isa>/cuteafd find `.cuteafd-wip/COMPILER_PROVENANCE.json`.
        write_prov(wip_dir.join(FILE_NAME), "1111", false);
        let direct = load_from(&candidate_paths(Some(&wip_dir.join("cuteafd")))[..2]);
        assert_eq!((direct.commit(), direct.dirty()), ("1111", "0"));
        let variant = load_from(&candidate_paths(Some(&variant_dir.join("cuteafd")))[..3]);
        assert_eq!((variant.commit(), variant.dirty()), ("1111", "0"));

        // Staged layout `bin/cuteafd` and `bin/x86-64-v4/cuteafd` find `share/COMPILER_PROVENANCE.json`.
        write_prov(staged_share.join(FILE_NAME), "2222", true);
        let staged = load_from(&candidate_paths(Some(&staged_bin.join("cuteafd")))[..2]);
        assert_eq!((staged.commit(), staged.dirty()), ("2222", "1"));
        let staged_isa = load_from(&candidate_paths(Some(&staged_v4.join("cuteafd")))[..3]);
        assert_eq!((staged_isa.commit(), staged_isa.dirty()), ("2222", "1"));

        // A closer malformed sidecar fails closed instead of falling through to a different build's fallback.
        let malformed = staged_bin.join(FILE_NAME);
        std::fs::write(&malformed, b"{not valid json").unwrap();
        let closed = load_from(&[malformed.clone(), staged_share.join(FILE_NAME)]);
        assert_eq!((closed.commit(), closed.dirty()), ("unknown", "unknown"));

        // Missing everywhere yields unknown.
        let absent = load_from(&[root.path().join("missing-a.json"), root.path().join("missing-b.json")]);
        assert_eq!((absent.commit(), absent.dirty(), absent.remote.as_deref()), ("unknown", "unknown", None));
    }
}
