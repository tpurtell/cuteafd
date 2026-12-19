//! Ephemeral cache and build root resolution matching `scripts/lib/cuteafd_paths.py`.
//!
//! Resolution order for the ephemeral cache root (builds, WIP slots, compiler
//! caches, placement inputs, gate venv, git mirrors):
//!
//! 1. `CUTEAFD_CACHE_ROOT` (explicit override),
//! 2. `PEERSWARM_CACHES` (exported by PeerSwarm jobs and sessions),
//! 3. `<swarm root>/peerswarm.state/caches` when the checkout lives inside a
//!    PeerSwarm repository under `$HOME` (nested peer/task worktrees share the
//!    outermost repository's caches),
//! 4. `$HOME/Developer/cuteafd/peerswarm.state/caches` ([`HOME_CACHE_ROOT`]), the
//!    canonical layout every host shares.
//!
//! `builds_root` additionally honors `CUTEAFD_BUILD_ROOT` ahead of `cache_root/builds`.
use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};

/// The cache root relative to `$HOME` when no PeerSwarm repository under `$HOME`
/// owns the checkout (`cuteafd_paths.REMOTE_CACHE_ROOT`).
pub const HOME_CACHE_ROOT: &str = "Developer/cuteafd/peerswarm.state/caches";

fn expand_tilde(raw: &OsStr, home: Option<&Path>) -> PathBuf {
    let path = PathBuf::from(raw);
    let Some(text) = path.to_str() else { return path; };
    if text == "~" {
        return home.map(Path::to_path_buf).unwrap_or(path);
    }
    if let Some(rest) = text.strip_prefix("~/") {
        if let Some(home) = home {
            return home.join(rest);
        }
    }
    path
}

fn resolve_existing(path: &Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

fn non_empty_env(env_get: &impl Fn(&str) -> Option<OsString>, key: &str) -> Option<OsString> {
    env_get(key).filter(|value| !value.is_empty())
}

/// The PeerSwarm repository that owns `start`, matching `cuteafd_paths.swarm_root`.
pub fn swarm_root_from(start: &Path, peerswarm_root: Option<&OsStr>, home: Option<&Path>) -> Option<PathBuf> {
    if let Some(explicit) = peerswarm_root.filter(|value| !value.is_empty()) {
        let candidate = resolve_existing(&expand_tilde(explicit, home));
        if candidate.join("peerswarm.toml").is_file() {
            return Some(candidate);
        }
    }
    let current = resolve_existing(start);
    let candidates: Vec<PathBuf> = current
        .ancestors()
        .filter(|probe| probe.join("peerswarm.toml").is_file())
        .map(Path::to_path_buf)
        .collect();
    if candidates.is_empty() {
        return None;
    }
    // A nested worktree under <outer>/peerswarm.state/ belongs to the outer repository.
    for outer in candidates.iter().rev() {
        if current.starts_with(outer.join("peerswarm.state")) {
            return Some(outer.clone());
        }
    }
    Some(candidates[0].clone())
}

/// Resolve the ephemeral cache root from `start` and an environment lookup function.
pub fn cache_root_with(start: &Path, env_get: impl Fn(&str) -> Option<OsString>) -> Option<PathBuf> {
    let home = non_empty_env(&env_get, "HOME").map(PathBuf::from);
    for key in ["CUTEAFD_CACHE_ROOT", "PEERSWARM_CACHES"] {
        if let Some(val) = non_empty_env(&env_get, key) {
            return Some(expand_tilde(&val, home.as_deref()));
        }
    }
    let home_raw = home?;
    let home_resolved = resolve_existing(&home_raw);
    if let Some(root) = swarm_root_from(start, non_empty_env(&env_get, "PEERSWARM_ROOT").as_deref(), Some(&home_resolved)) {
        if root.starts_with(&home_resolved) {
            return Some(root.join("peerswarm.state").join("caches"));
        }
    }
    Some(home_resolved.join(HOME_CACHE_ROOT))
}

/// Resolve the builds root from `start` and an environment lookup function.
pub fn builds_root_with(start: &Path, env_get: impl Fn(&str) -> Option<OsString>) -> Option<PathBuf> {
    let home = non_empty_env(&env_get, "HOME").map(PathBuf::from);
    if let Some(val) = non_empty_env(&env_get, "CUTEAFD_BUILD_ROOT") {
        return Some(expand_tilde(&val, home.as_deref()));
    }
    cache_root_with(start, env_get).map(|cache| cache.join("builds"))
}

fn default_start_dir() -> PathBuf {
    let mut candidates = Vec::new();
    if let Some(dir) = std::env::var_os("CARGO_MANIFEST_DIR").filter(|value| !value.is_empty()) {
        candidates.push(PathBuf::from(dir));
    }
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd);
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            candidates.push(parent.to_path_buf());
        }
    }
    for candidate in &candidates {
        if resolve_existing(candidate).ancestors().any(|probe| probe.join("peerswarm.toml").is_file()) {
            return candidate.clone();
        }
    }
    candidates.into_iter().next().unwrap_or_else(|| PathBuf::from("."))
}

/// Resolve the repository root containing `rust/Cargo.toml` from `start` without baking a
/// compile-time `CARGO_MANIFEST_DIR` path into compiled artifacts (which busts Cargo
/// fingerprints and kache cache keys across worktrees and remote staging paths; #738).
///
/// Stops ascending at a `peerswarm.state` directory boundary so external `CARGO_TARGET_DIR`
/// executables under `<outer>/peerswarm.state/caches/builds/...` do not falsely resolve to the
/// outer checkout instead of falling through to `cwd`, while nested worktrees under
/// `peerswarm.state/peers/...` resolve their own root before reaching `peerswarm.state`.
pub fn repo_root_from(start: &Path) -> Option<PathBuf> {
    for probe in resolve_existing(start).ancestors() {
        if probe.join("rust/Cargo.toml").is_file() && probe.join("rust/crates").is_dir() {
            return Some(probe.to_path_buf());
        }
        if probe.file_name().is_some_and(|name| name == "peerswarm.state") {
            break;
        }
    }
    None
}

fn candidate_start_dirs(
    manifest_env: Option<&OsStr>,
    exe_dir: Option<&Path>,
    cwd: Option<&Path>,
) -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(dir) = manifest_env.filter(|value| !value.is_empty()) {
        candidates.push(PathBuf::from(dir));
    }
    if let Some(dir) = exe_dir {
        candidates.push(dir.to_path_buf());
    }
    if let Some(dir) = cwd {
        candidates.push(dir.to_path_buf());
    }
    candidates
}

fn format_candidates(candidates: &[PathBuf]) -> String {
    if candidates.is_empty() {
        "<none>".to_string()
    } else {
        candidates
            .iter()
            .map(|path| path.display().to_string())
            .collect::<Vec<_>>()
            .join(", ")
    }
}

/// Resolve the repository root (`<repo>` containing `rust/Cargo.toml` and `rust/crates/`) from
/// runtime candidates in preference order (`manifest_env`, then `exe_dir`, then `cwd`), failing
/// closed when none belongs to a recognizable workspace checkout.
pub fn try_repo_root_with(
    manifest_env: Option<&OsStr>,
    cwd: Option<&Path>,
    exe_dir: Option<&Path>,
) -> Result<PathBuf, String> {
    let candidates = candidate_start_dirs(manifest_env, exe_dir, cwd);
    for start in &candidates {
        if let Some(root) = repo_root_from(start) {
            return Ok(root);
        }
    }
    Err(format!(
        "cannot locate CuteAFD repository root (rust/Cargo.toml and rust/crates/) from [{}]",
        format_candidates(&candidates)
    ))
}

/// Resolve a workspace crate's manifest directory (`<repo>/rust/crates/<crate_name>`) at runtime
/// in preference order (`manifest_env`, then `exe_dir`, then `cwd`).
///
/// Fails closed when none of the candidate paths belongs to a recognizable workspace checkout
/// or when `rust/crates/<crate_name>/Cargo.toml` is absent from the resolved workspace.
pub fn try_crate_manifest_dir_with(
    crate_name: &str,
    manifest_env: Option<&OsStr>,
    cwd: Option<&Path>,
    exe_dir: Option<&Path>,
) -> Result<PathBuf, String> {
    let mut components = Path::new(crate_name).components();
    if !matches!(
        (components.next(), components.next()),
        (Some(std::path::Component::Normal(_)), None)
    ) {
        return Err(format!("invalid workspace crate name '{crate_name}'"));
    }
    if let Some(dir) = manifest_env.filter(|value| !value.is_empty()) {
        let path = PathBuf::from(dir);
        if path.file_name().is_some_and(|name| name == crate_name)
            && path.join("Cargo.toml").is_file()
            && repo_root_from(&path).is_some_and(|root| {
                resolve_existing(&path) == root.join("rust/crates").join(crate_name)
            })
        {
            return Ok(path);
        }
    }
    let candidates = candidate_start_dirs(manifest_env, exe_dir, cwd);
    for start in &candidates {
        if let Some(root) = repo_root_from(start) {
            let candidate = root.join("rust/crates").join(crate_name);
            if candidate.join("Cargo.toml").is_file() {
                return Ok(candidate);
            }
            return Err(format!(
                "workspace root {} (from {}) does not contain crate '{crate_name}' (missing rust/crates/{crate_name}/Cargo.toml)",
                root.display(),
                start.display(),
            ));
        }
    }
    Err(format!(
        "cannot locate workspace crate '{crate_name}' (rust/crates/{crate_name}/Cargo.toml) from [{}]",
        format_candidates(&candidates)
    ))
}

/// Resolve a workspace crate's manifest directory at runtime using `CARGO_MANIFEST_DIR`
/// (set by `cargo test` and `cargo-nextest`), `current_exe`, or `current_dir`.
///
/// Fails closed with a descriptive error when no candidate belongs to a recognizable workspace
/// checkout or the requested crate is absent.
pub fn try_crate_manifest_dir(crate_name: &str) -> Result<PathBuf, String> {
    let manifest_env = std::env::var_os("CARGO_MANIFEST_DIR");
    let cwd = std::env::current_dir().ok();
    let exe_dir = std::env::current_exe().ok().and_then(|exe| exe.parent().map(Path::to_path_buf));
    try_crate_manifest_dir_with(crate_name, manifest_env.as_deref(), cwd.as_deref(), exe_dir.as_deref())
}

/// Resolve a workspace crate's manifest directory at runtime, panicking with a clear message if
/// the workspace or crate cannot be located. Prefer [`try_crate_manifest_dir`] in fallible runtime
/// callers.
pub fn crate_manifest_dir(crate_name: &str) -> PathBuf {
    try_crate_manifest_dir(crate_name).unwrap_or_else(|error| panic!("{error}"))
}

/// Resolve the repository root at runtime using `CARGO_MANIFEST_DIR`, `current_exe`, or
/// `current_dir`, failing closed when none belongs to a recognizable workspace checkout.
pub fn try_repo_root() -> Result<PathBuf, String> {
    let manifest_env = std::env::var_os("CARGO_MANIFEST_DIR");
    let cwd = std::env::current_dir().ok();
    let exe_dir = std::env::current_exe().ok().and_then(|exe| exe.parent().map(Path::to_path_buf));
    try_repo_root_with(manifest_env.as_deref(), cwd.as_deref(), exe_dir.as_deref())
}

/// Resolve the repository root at runtime without baking `CARGO_MANIFEST_DIR` at compile time,
/// panicking with a clear message if the workspace cannot be located. Prefer [`try_repo_root`]
/// in fallible runtime callers.
pub fn repo_root() -> PathBuf {
    try_repo_root().unwrap_or_else(|error| panic!("{error}"))
}

/// Canonical ephemeral cache root for this checkout and process environment.
pub fn cache_root() -> Option<PathBuf> {
    cache_root_with(&default_start_dir(), |key| std::env::var_os(key))
}

/// Canonical builds root for this checkout and process environment.
pub fn builds_root() -> Option<PathBuf> {
    builds_root_with(&default_start_dir(), |key| std::env::var_os(key))
}

const UNSAFE_BUILD_FSTYPES: &[&[u8]] = &[b"ntfs", b"ntfs3", b"fuseblk", b"fuse.ntfs", b"fuse.ntfs-3g"];

fn unescape_mount_path_bytes(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw.len());
    let mut i = 0;
    while i < raw.len() {
        if raw[i] == b'\\' && i + 3 < raw.len() {
            let d0 = raw[i + 1];
            let d1 = raw[i + 2];
            let d2 = raw[i + 3];
            if (b'0'..=b'7').contains(&d0)
                && (b'0'..=b'7').contains(&d1)
                && (b'0'..=b'7').contains(&d2)
            {
                let value = ((d0 - b'0') as u16) * 64 + ((d1 - b'0') as u16) * 8 + ((d2 - b'0') as u16);
                if value <= u8::MAX as u16 {
                    out.push(value as u8);
                    i += 4;
                    continue;
                }
            }
        }
        out.push(raw[i]);
        i += 1;
    }
    out
}

fn contains_ascii_ci(haystack: &[u8], needle_lower: &[u8]) -> bool {
    if needle_lower.is_empty() || haystack.len() < needle_lower.len() {
        return false;
    }
    haystack
        .windows(needle_lower.len())
        .any(|window| window.iter().zip(needle_lower).all(|(&a, &b)| a.to_ascii_lowercase() == b))
}

fn has_ro_option(opts: &[u8]) -> bool {
    opts.split(|&b| b == b',').any(|opt| opt == b"ro")
}

/// Pure-Rust byte-oriented `/proc/self/mountinfo` validator matching
/// `scripts/build/assert-build-filesystem.py`: rejects `/mnt/scratch`,
/// NTFS/fuseblk mounts (including bind mounts), read-only mounts, and fails
/// closed if no mount entry covers `canonical`. Preserves raw mount-point
/// bytes (including non-ASCII UTF-8 and non-UTF-8 paths) via `OsStringExt`.
pub fn assert_safe_build_filesystem_with(canonical: &Path, mountinfo: &[u8]) -> Result<(), String> {
    use std::os::unix::ffi::OsStringExt;
    if canonical == Path::new("/mnt/scratch") || canonical.starts_with("/mnt/scratch") {
        return Err(format!("build path is on prohibited /mnt/scratch: {}", canonical.display()));
    }
    let mut best: Option<(usize, Vec<u8>, bool)> = None;
    for raw_line in mountinfo.split(|&b| b == b'\n') {
        let line = raw_line.strip_suffix(b"\r").unwrap_or(raw_line);
        if line.is_empty() {
            continue;
        }
        let fields: Vec<&[u8]> = line.split(|&b| b == b' ').filter(|f| !f.is_empty()).collect();
        let Some(sep) = fields.iter().position(|&f| f == b"-") else { continue; };
        if sep < 6 || sep + 1 >= fields.len() {
            continue;
        }
        let mount_point = PathBuf::from(OsString::from_vec(unescape_mount_path_bytes(fields[4])));
        if !canonical.starts_with(&mount_point) {
            continue;
        }
        let depth = mount_point.components().count();
        let fstype: Vec<u8> = fields[sep + 1].iter().map(u8::to_ascii_lowercase).collect();
        let mount_ro = has_ro_option(fields[5]);
        let super_ro = fields.get(sep + 3).is_some_and(|opts| has_ro_option(opts));
        if best.as_ref().map_or(true, |(best_depth, _, _)| depth >= *best_depth) {
            best = Some((depth, fstype, mount_ro || super_ro));
        }
    }
    let Some((_, fstype, readonly)) = best else {
        return Err(format!("cannot determine filesystem for {}", canonical.display()));
    };
    if UNSAFE_BUILD_FSTYPES.iter().any(|&bad| fstype.as_slice() == bad)
        || contains_ascii_ci(&fstype, b"ntfs")
    {
        return Err(format!(
            "build path {} uses prohibited filesystem {} (possibly a bind mount)",
            canonical.display(),
            String::from_utf8_lossy(&fstype)
        ));
    }
    if readonly {
        return Err(format!("build path {} is on a read-only filesystem", canonical.display()));
    }
    Ok(())
}

/// Verify `path` (or its nearest existing canonical ancestor) lies on an approved
/// writable non-NTFS build filesystem, never `/mnt/scratch`.
pub fn assert_safe_build_filesystem(path: &Path) -> Result<(), String> {
    if path == Path::new("/mnt/scratch") || path.starts_with("/mnt/scratch") {
        return Err(format!("build path is on prohibited /mnt/scratch: {}", path.display()));
    }
    let existing = path
        .ancestors()
        .find(|probe| probe.exists())
        .ok_or_else(|| format!("cannot locate filesystem for {}", path.display()))?;
    let canonical = std::fs::canonicalize(existing)
        .map_err(|error| format!("cannot resolve {}: {error}", existing.display()))?;
    let mountinfo = std::fs::read("/proc/self/mountinfo")
        .map_err(|error| format!("cannot read /proc/self/mountinfo: {error}"))?;
    assert_safe_build_filesystem_with(&canonical, &mountinfo)
}

/// Resolve existing canonicalized build roots allowed to hold NVMe test fixtures,
/// parameterized for deterministic testing of unsafe explicit overrides.
pub fn allowed_build_roots_with(
    start: &Path,
    env_get: impl Fn(&str) -> Option<OsString>,
    fs_check: impl Fn(&Path) -> Result<(), String>,
) -> Vec<PathBuf> {
    let mut roots = Vec::new();
    let mut push_if_safe = |candidate: PathBuf| {
        if let Ok(canonical) = std::fs::canonicalize(&candidate) {
            if fs_check(&canonical).is_ok() && !roots.contains(&canonical) {
                roots.push(canonical);
            }
        }
    };
    if let Some(canonical_builds) = builds_root_with(start, &env_get) {
        push_if_safe(canonical_builds);
    }
    roots
}

/// Existing canonicalized build roots allowed to hold NVMe test fixtures:
/// the resolved canonical `builds_root()` (e.g. `peerswarm.state/caches/builds`
/// or explicit `CUTEAFD_BUILD_ROOT` / `CUTEAFD_CACHE_ROOT/builds`). A root failing
/// `assert_safe_build_filesystem` (e.g. `/mnt/scratch`, NTFS, read-only) is excluded.
pub fn allowed_build_roots() -> Vec<PathBuf> {
    allowed_build_roots_with(
        &default_start_dir(),
        |key| std::env::var_os(key),
        assert_safe_build_filesystem,
    )
}

/// The paired activation record is never a directory symlink. Once it exists
/// an invalid or interrupted promotion cannot select a legacy publication.
fn placement_view(builds: &Path, view: &str, legacy: &str) -> Option<PathBuf> {
    let store = builds.join("placement-sets");
    let state = store.join("ACTIVE.json");
    let metadata = match state.symlink_metadata() {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Some(builds.join(legacy)),
        result => result,
    };
    let valid = |name: &str| name.len() == 32
        && name.bytes().all(|b| b.is_ascii_digit() || matches!(b, b'a'..=b'f'));
    let resolve = || -> Result<PathBuf, &'static str> {
        if !metadata.map_err(|_| "cannot stat ACTIVE.json")?.is_file() {
            return Err("ACTIVE.json is not a regular file");
        }
        let raw = std::fs::read(&state).map_err(|_| "cannot read ACTIVE.json")?;
        let active: serde_json::Value = serde_json::from_slice(&raw).map_err(|_| "invalid ACTIVE.json")?;
        if active["schema"] != 1 || active["phase"] != "ready" {
            return Err("placement switch incomplete or invalid");
        }
        let id = active["release"].as_str().filter(|id| valid(id)).ok_or("invalid release id")?;
        let path = store.join("releases").join(id);
        if !path.symlink_metadata().map_err(|_| "cannot stat release")?.is_file() {
            return Err("release is not a regular file");
        }
        let raw = std::fs::read(path).map_err(|_| "cannot read release")?;
        let release: serde_json::Value = serde_json::from_slice(&raw).map_err(|_| "invalid release")?;
        let set = release["set"].as_str().filter(|set| valid(set)).ok_or("invalid set id")?;
        Ok(store.join("sets").join(set).join(view))
    };
    resolve().inspect_err(|reason| {
        tracing::error!(store = %store.display(), reason = %reason,
            "cannot resolve grouped placement, refusing legacy fallback");
    }).ok()
}

/// Resolve the published all-family `PROGRAMS.json` manifest path:
/// `CUTEAFD_DEPLOYMENT_TEST_PROGRAMS` if set, else the active all-family view.
pub fn placement_inputs_manifest() -> Option<PathBuf> {
    if let Some(explicit) = std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(explicit));
    }
    placement_view(&builds_root()?, "all", "placement-inputs/current").map(|path| path.join("share/PROGRAMS.json"))
}

/// Resolve the published V4 placement-inputs directory:
/// `CUTEAFD_V4_PLACEMENT_INPUTS` if set, else the active V4 view.
pub fn v4_placement_inputs_root() -> Option<PathBuf> {
    if let Some(explicit) = std::env::var_os("CUTEAFD_V4_PLACEMENT_INPUTS").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(explicit));
    }
    placement_view(&builds_root()?, "v4", "v4-placement-inputs/current")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct TestDir(PathBuf);
    impl TestDir {
        fn new(label: &str) -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            // Use /tmp (never $TMPDIR, which under cpu-gate sits inside the checkout's peerswarm.state).
            let dir = Path::new("/tmp").join(format!(
                "cuteafd-paths-{label}-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
        fn path(&self) -> &Path { &self.0 }
    }
    impl Drop for TestDir {
        fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); }
    }

    fn env_from<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<OsString> + 'a {
        let map: HashMap<&str, OsString> = pairs.iter().map(|(k, v)| (*k, OsString::from(v))).collect();
        move |key| map.get(key).cloned()
    }

    #[test]
    fn placement_view_uses_legacy_only_until_the_first_activation() {
        let dir = TestDir::new("placement");
        let builds = dir.path();
        let store = builds.join("placement-sets");
        let state = store.join("ACTIVE.json");
        let all = || placement_view(builds, "all", "placement-inputs/current");
        let v4 = || placement_view(builds, "v4", "v4-placement-inputs/current");
        assert_eq!(all().unwrap(), builds.join("placement-inputs/current"));
        assert_eq!(v4().unwrap(), builds.join("v4-placement-inputs/current"));

        // The resolver only handles addresses. The grouped reader verifies seals.
        let release = "a".repeat(32);
        let set = "b".repeat(32);
        let record = |phase: &str| serde_json::json!({
            "schema": 1, "phase": phase, "release": release,
        }).to_string();
        std::fs::create_dir_all(store.join("releases")).unwrap();
        std::fs::write(&state, record("ready")).unwrap();
        assert_eq!(all(), None, "missing release must not fall back");
        let path = store.join("releases").join(&release);
        std::fs::write(&path, serde_json::json!({"set": set}).to_string()).unwrap();
        assert_eq!(all().unwrap(), store.join("sets").join(&set).join("all"));
        assert_eq!(v4().unwrap(), store.join("sets").join(&set).join("v4"));
        let uppercase = store.join("releases").join(release.to_ascii_uppercase());
        std::fs::copy(&path, &uppercase).unwrap();
        std::fs::write(&state, record("ready").replace(&release, &release.to_ascii_uppercase())).unwrap();
        assert_eq!(all(), None, "uppercase release id");
        std::fs::write(&state, record("ready")).unwrap();
        std::fs::write(&path, serde_json::json!({"set": set.to_ascii_uppercase()}).to_string()).unwrap();
        assert_eq!(all(), None, "uppercase set id");
        std::fs::remove_file(&path).unwrap();
        std::os::unix::fs::symlink(&uppercase, &path).unwrap();
        assert_eq!(all(), None, "linked release");
        std::fs::rename(&uppercase, &path).unwrap();
        for raw in [record("prepare"), record("commit"), "{".to_owned()] {
            std::fs::write(&state, raw).unwrap();
            assert_eq!((all(), v4()), (None, None));
        }
        std::fs::remove_file(&state).unwrap();
        std::os::unix::fs::symlink("missing", &state).unwrap();
        assert_eq!(all(), None, "dangling ACTIVE is not an absent record");
    }

    #[test]
    fn nested_worktree_resolves_outer_swarm_caches_under_home() {
        let tmp = TestDir::new("nested");
        let home = tmp.path().join("home");
        let outer = home.join("repo");
        let nested = outer.join("peerswarm.state/peers/agy/tasks/demo");
        std::fs::create_dir_all(&nested).unwrap();
        std::fs::write(outer.join("peerswarm.toml"), "[swarm]\n").unwrap();
        std::fs::write(nested.join("peerswarm.toml"), "[swarm]\n").unwrap();
        let home_str = home.to_str().unwrap();

        assert_eq!(
            cache_root_with(&nested, env_from(&[("HOME", home_str)])).unwrap(),
            outer.canonicalize().unwrap().join("peerswarm.state/caches")
        );
        assert_eq!(
            builds_root_with(&nested, env_from(&[("HOME", home_str)])).unwrap(),
            outer.canonicalize().unwrap().join("peerswarm.state/caches/builds")
        );
    }

    #[test]
    fn env_overrides_precede_swarm_discovery_and_relocated_home_uses_dot_cache() {
        let tmp = TestDir::new("overrides");
        let home = tmp.path().join("home");
        let other_home = tmp.path().join("other-home");
        let repo = home.join("repo");
        std::fs::create_dir_all(&repo).unwrap();
        std::fs::create_dir_all(&other_home).unwrap();
        std::fs::write(repo.join("peerswarm.toml"), "[swarm]\n").unwrap();

        let home_str = home.to_str().unwrap();
        let other_str = other_home.to_str().unwrap();

        // Explicit overrides take precedence in order: CUTEAFD_BUILD_ROOT > CUTEAFD_CACHE_ROOT > PEERSWARM_CACHES.
        assert_eq!(
            builds_root_with(&repo, env_from(&[
                ("HOME", home_str),
                ("PEERSWARM_CACHES", "/ps/caches"),
                ("CUTEAFD_CACHE_ROOT", "/ca/caches"),
                ("CUTEAFD_BUILD_ROOT", "/explicit/builds"),
            ])).unwrap(),
            PathBuf::from("/explicit/builds")
        );
        assert_eq!(
            builds_root_with(&repo, env_from(&[
                ("HOME", home_str),
                ("PEERSWARM_CACHES", "/ps/caches"),
                ("CUTEAFD_CACHE_ROOT", "/ca/caches"),
            ])).unwrap(),
            PathBuf::from("/ca/caches/builds")
        );
        assert_eq!(
            builds_root_with(&repo, env_from(&[
                ("HOME", home_str),
                ("PEERSWARM_CACHES", "/ps/caches"),
            ])).unwrap(),
            PathBuf::from("/ps/caches/builds")
        );

        // Relocating HOME outside the checkout isolates caches under that home's canonical root.
        assert_eq!(
            builds_root_with(&repo, env_from(&[("HOME", other_str)])).unwrap(),
            other_home.canonicalize().unwrap().join(HOME_CACHE_ROOT).join("builds")
        );
    }

    #[test]
    fn inner_worktree_under_relocated_home_does_not_override_outer_swarm_owner() {
        // Matches scripts/lib/cuteafd_paths.py: resolve outer swarm owner BEFORE checking HOME.
        // When HOME contains the inner task worktree but excludes its outer repo, the outer
        // owner is outside HOME, so cache_root falls back to $HOME/HOME_CACHE_ROOT.
        let tmp = TestDir::new("outer-owner");
        let outer = tmp.path().join("outer");
        let relocated_home = outer.join("peerswarm.state/peers/agy");
        let nested = relocated_home.join("tasks/demo");
        std::fs::create_dir_all(&nested).unwrap();
        std::fs::write(outer.join("peerswarm.toml"), "[swarm]\n").unwrap();
        std::fs::write(nested.join("peerswarm.toml"), "[swarm]\n").unwrap();

        let home_str = relocated_home.to_str().unwrap();
        assert_eq!(
            swarm_root_from(&nested, None, Some(&relocated_home)).unwrap(),
            outer.canonicalize().unwrap()
        );
        assert_eq!(
            cache_root_with(&nested, env_from(&[("HOME", home_str)])).unwrap(),
            relocated_home.canonicalize().unwrap().join(HOME_CACHE_ROOT)
        );
    }

    #[test]
    fn build_filesystem_guard_rejects_scratch_ntfs_readonly_and_unknown_mounts() {
        use std::os::unix::ffi::OsStringExt;
        let mut mountinfo = Vec::new();
        mountinfo.extend_from_slice(
            b"45 1 0:35 / / rw,noatime shared:1 - btrfs /dev/nvme1n1p2 rw,ssd\n\
              221 45 0:48 /developer /home/tj/Developer rw,noatime shared:185 - btrfs /dev/nvme0n1p1 rw,ssd\n\
              276 45 8:2 / /mnt/scratch rw,relatime shared:241 - ext4 /dev/sda2 rw\n\
              277 45 8:3 / /mnt/win rw,relatime shared:242 - fuseblk /dev/sdb1 rw\n\
              278 45 8:4 / /mnt/win3 rw,relatime shared:243 - ntfs3 /dev/sdb2 rw\n\
              279 45 8:5 / /mnt/ro rw,relatime shared:244 - ext4 /dev/sdc1 ro\n\
              280 45 8:6 / /mnt/win\\040drive rw,relatime shared:245 - fuse.ntfs-3g /dev/sdb3 rw\n"
        );
        // Non-ASCII UTF-8 mount point on NTFS must match exactly (never fall through to `/`).
        mountinfo.extend_from_slice("281 45 8:7 / /mnt/数据 rw,relatime shared:246 - ntfs3 /dev/sdb4 rw\n".as_bytes());
        // Non-UTF-8 raw byte mount point on NTFS must also parse and match without failing UTF-8 decoding.
        mountinfo.extend_from_slice(b"282 45 8:8 / /mnt/raw\xffdir rw,relatime shared:247 - ntfs3 /dev/sdb5 rw\n");

        assert!(assert_safe_build_filesystem_with(Path::new("/home/tj/Developer/cuteafd/peerswarm.state/caches/builds"), &mountinfo).is_ok());
        assert!(assert_safe_build_filesystem_with(Path::new("/mnt/scratch"), &mountinfo).unwrap_err().contains("/mnt/scratch"));
        assert!(assert_safe_build_filesystem_with(Path::new("/mnt/scratch/sub/builds"), &mountinfo).unwrap_err().contains("/mnt/scratch"));
        assert!(assert_safe_build_filesystem_with(Path::new("/mnt/win/builds"), &mountinfo).unwrap_err().contains("fuseblk"));
        assert!(assert_safe_build_filesystem_with(Path::new("/mnt/win3/builds"), &mountinfo).unwrap_err().contains("ntfs3"));
        assert!(assert_safe_build_filesystem_with(Path::new("/mnt/ro/builds"), &mountinfo).unwrap_err().contains("read-only"));
        assert!(assert_safe_build_filesystem_with(Path::new("/mnt/win drive/builds"), &mountinfo).unwrap_err().contains("fuse.ntfs-3g"));
        assert!(assert_safe_build_filesystem_with(Path::new("/mnt/数据/builds"), &mountinfo).unwrap_err().contains("ntfs3"));
        let raw_ntfs_path = PathBuf::from(OsString::from_vec(b"/mnt/raw\xffdir/builds".to_vec()));
        assert!(assert_safe_build_filesystem_with(&raw_ntfs_path, &mountinfo).unwrap_err().contains("ntfs3"));
        assert!(assert_safe_build_filesystem_with(Path::new("/unmatched/path"), b"").unwrap_err().contains("cannot determine filesystem"));
    }

    #[test]
    fn allowed_build_roots_excludes_explicit_unsafe_override() {
        let tmp = TestDir::new("unsafe-override");
        let home = tmp.path().join("home");
        // A pre-PeerSwarm tree is never admitted, even when present and safe.
        let safe_legacy = home.join(".cache/cuteafd/builds");
        let unsafe_override = tmp.path().join("ntfs-builds");
        std::fs::create_dir_all(&safe_legacy).unwrap();
        std::fs::create_dir_all(&unsafe_override).unwrap();

        let unsafe_canon = unsafe_override.canonicalize().unwrap();
        let mountinfo = format!(
            "45 1 0:35 / / rw - btrfs /dev/nvme0n1p1 rw\n\
             280 45 8:6 / {} rw - ntfs3 /dev/sdb1 rw\n",
            unsafe_canon.display()
        );
        let roots = allowed_build_roots_with(
            tmp.path(),
            env_from(&[
                ("HOME", home.to_str().unwrap()),
                ("CUTEAFD_BUILD_ROOT", unsafe_override.to_str().unwrap()),
            ]),
            |path| assert_safe_build_filesystem_with(path, mountinfo.as_bytes()),
        );
        assert!(!roots.contains(&unsafe_canon), "unsafe NTFS override must be excluded: {roots:?}");
        assert!(roots.is_empty(), "no fallback root may replace the refused override: {roots:?}");
    }

    #[test]
    fn crate_manifest_dir_resolves_same_crate_sibling_crate_and_fallback_without_compile_time_env() {
        let tmp = TestDir::new("manifest-dir");
        let repo = tmp.path().join("repo");
        let core_dir = repo.join("rust/crates/cuteafd-core");
        let loader_dir = repo.join("rust/crates/cuteafd-loader");
        std::fs::create_dir_all(&core_dir).unwrap();
        std::fs::create_dir_all(&loader_dir).unwrap();
        std::fs::write(repo.join("rust/Cargo.toml"), "[workspace]\n").unwrap();
        std::fs::write(core_dir.join("Cargo.toml"), "[package]\nname = \"cuteafd-core\"\n").unwrap();
        std::fs::write(loader_dir.join("Cargo.toml"), "[package]\nname = \"cuteafd-loader\"\n").unwrap();

        let repo_canon = repo.canonicalize().unwrap();
        // 1. Direct match when runtime CARGO_MANIFEST_DIR matches the requested crate.
        assert_eq!(
            try_crate_manifest_dir_with("cuteafd-loader", Some(loader_dir.as_os_str()), None, None).unwrap(),
            loader_dir
        );
        // 2. Sibling crate resolution when a daemon/core test invokes a cuteafd-loader helper.
        assert_eq!(
            try_crate_manifest_dir_with("cuteafd-loader", Some(core_dir.as_os_str()), None, None).unwrap(),
            repo_canon.join("rust/crates/cuteafd-loader")
        );
        // 3. Fallback via cwd when CARGO_MANIFEST_DIR is unset (e.g. direct binary invocation).
        assert_eq!(
            try_crate_manifest_dir_with("cuteafd-core", None, Some(&repo.join("rust")), None).unwrap(),
            repo_canon.join("rust/crates/cuteafd-core")
        );
        assert_eq!(
            try_repo_root_with(None, Some(&repo.join("rust")), None).unwrap(),
            repo_canon
        );
        // 4. Live workspace check: crate_manifest_dir and repo_root resolve real paths in this checkout.
        assert!(crate_manifest_dir("cuteafd-core").join("Cargo.toml").is_file());
        assert!(repo_root().join("rust/Cargo.toml").is_file());
    }

    #[test]
    fn crate_manifest_dir_and_repo_root_fail_closed_outside_workspace_or_for_missing_crate() {
        let tmp = TestDir::new("manifest-fail-closed");
        let unrelated = tmp.path().join("launch-dir");
        let fake_crate = unrelated.join("cuteafd-loader");
        std::fs::create_dir_all(&fake_crate).unwrap();
        std::fs::write(fake_crate.join("Cargo.toml"), "[package]\nname = \"cuteafd-loader\"\n").unwrap();

        // 1. Unrelated directory (even one containing a decoy crate Cargo.toml) must fail closed,
        //    never silently returning the launch directory or decoy crate.
        let err = try_crate_manifest_dir_with(
            "cuteafd-loader",
            Some(fake_crate.as_os_str()),
            Some(&unrelated),
            None,
        )
        .unwrap_err();
        assert!(err.contains("cuteafd-loader"), "{err}");

        let root_err = try_repo_root_with(None, Some(&unrelated), None).unwrap_err();
        assert!(root_err.contains("repository root"), "{root_err}");

        // 2. Empty candidate set fails closed cleanly.
        let empty_err = try_crate_manifest_dir_with("cuteafd-core", None, None, None).unwrap_err();
        assert!(empty_err.contains("<none>"), "{empty_err}");
        let empty_root_err = try_repo_root_with(None, None, None).unwrap_err();
        assert!(empty_root_err.contains("<none>"), "{empty_root_err}");

        // 3. Valid workspace with an absent crate name fails closed instead of returning cwd/manifest_env.
        let repo = tmp.path().join("repo");
        let core_dir = repo.join("rust/crates/cuteafd-core");
        std::fs::create_dir_all(&core_dir).unwrap();
        std::fs::write(repo.join("rust/Cargo.toml"), "[workspace]\n").unwrap();
        std::fs::write(core_dir.join("Cargo.toml"), "[package]\nname = \"cuteafd-core\"\n").unwrap();

        let missing_err = try_crate_manifest_dir_with(
            "cuteafd-nonexistent",
            Some(core_dir.as_os_str()),
            Some(&repo),
            None,
        )
        .unwrap_err();
        assert!(missing_err.contains("cuteafd-nonexistent"), "{missing_err}");

        // 4. Path-traversal or multi-segment crate names are rejected.
        let invalid_err = try_crate_manifest_dir_with("../evil", Some(core_dir.as_os_str()), None, None).unwrap_err();
        assert!(invalid_err.contains("invalid workspace crate name"), "{invalid_err}");
    }

    #[test]
    fn repo_root_and_crate_dir_prefer_exe_dir_over_cwd_and_fall_through_for_external_targets() {
        let tmp = TestDir::new("exe-vs-cwd");
        let make_checkout = |path: PathBuf, crates: &[&str]| {
            std::fs::create_dir_all(path.join("rust/crates")).unwrap();
            std::fs::write(path.join("rust/Cargo.toml"), "[workspace]\n").unwrap();
            for name in crates {
                let dir = path.join("rust/crates").join(name);
                std::fs::create_dir_all(&dir).unwrap();
                std::fs::write(dir.join("Cargo.toml"), format!("[package]\nname = \"{name}\"\n")).unwrap();
            }
            path.canonicalize().unwrap()
        };

        let checkout_a = make_checkout(tmp.path().join("checkout-a"), &["cuteafd-core"]);
        let checkout_b = make_checkout(tmp.path().join("checkout-b"), &["cuteafd-core", "cuteafd-extra"]);
        let checkout_c = make_checkout(tmp.path().join("checkout-c"), &["cuteafd-core"]);
        let exe_in_a = checkout_a.join("rust/target/debug");
        let external_exe = tmp.path().join("external-builds/task/target/debug");
        std::fs::create_dir_all(&exe_in_a).unwrap();
        std::fs::create_dir_all(&external_exe).unwrap();

        // 1. When CARGO_MANIFEST_DIR is unset and exe lives in checkout A while cwd is checkout B,
        //    exe_dir wins so placement hashing and native-library discovery match the executable.
        assert_eq!(
            try_repo_root_with(None, Some(&checkout_b), Some(&exe_in_a)).unwrap(),
            checkout_a
        );
        assert_eq!(
            try_crate_manifest_dir_with("cuteafd-core", None, Some(&checkout_b), Some(&exe_in_a)).unwrap(),
            checkout_a.join("rust/crates/cuteafd-core")
        );
        //    Missing crate in exe's checkout fails closed instead of silently borrowing from cwd.
        let missing_in_a = try_crate_manifest_dir_with(
            "cuteafd-extra",
            None,
            Some(&checkout_b),
            Some(&exe_in_a),
        )
        .unwrap_err();
        assert!(missing_in_a.contains("cuteafd-extra"), "{missing_in_a}");

        // 2. When CARGO_TARGET_DIR is external (outside any checkout), exe_dir falls through to cwd.
        assert_eq!(
            try_repo_root_with(None, Some(&checkout_b), Some(&external_exe)).unwrap(),
            checkout_b
        );
        assert_eq!(
            try_crate_manifest_dir_with("cuteafd-core", None, Some(&checkout_b), Some(&external_exe)).unwrap(),
            checkout_b.join("rust/crates/cuteafd-core")
        );

        // 3. Runtime CARGO_MANIFEST_DIR still takes precedence over both exe_dir and cwd.
        let manifest_c = checkout_c.join("rust/crates/cuteafd-core");
        assert_eq!(
            try_repo_root_with(Some(manifest_c.as_os_str()), Some(&checkout_b), Some(&exe_in_a)).unwrap(),
            checkout_c
        );
        assert_eq!(
            try_crate_manifest_dir_with(
                "cuteafd-core",
                Some(manifest_c.as_os_str()),
                Some(&checkout_b),
                Some(&exe_in_a),
            )
            .unwrap(),
            manifest_c
        );

        // 4. PeerSwarm layout: external CARGO_TARGET_DIR inside <outer>/peerswarm.state/caches/builds/...
        //    must NOT escape through peerswarm.state to <outer>; it falls through to cwd (nested task),
        //    while an in-tree exe inside a nested worktree still selects its own worktree ahead of cwd.
        let outer = make_checkout(tmp.path().join("outer-swarm"), &["cuteafd-core"]);
        let nested_a = make_checkout(outer.join("peerswarm.state/peers/agy/tasks/a"), &["cuteafd-core"]);
        let nested_b = make_checkout(outer.join("peerswarm.state/peers/agy/tasks/b"), &["cuteafd-core"]);
        let ps_external_exe = outer.join("peerswarm.state/caches/builds/task-b/target/debug");
        let nested_a_exe = nested_a.join("rust/target/debug");
        std::fs::create_dir_all(&ps_external_exe).unwrap();
        std::fs::create_dir_all(&nested_a_exe).unwrap();

        assert_eq!(repo_root_from(&ps_external_exe), None);
        assert_eq!(
            try_repo_root_with(None, Some(&nested_b), Some(&ps_external_exe)).unwrap(),
            nested_b
        );
        assert_eq!(
            try_crate_manifest_dir_with("cuteafd-core", None, Some(&nested_b), Some(&ps_external_exe)).unwrap(),
            nested_b.join("rust/crates/cuteafd-core")
        );
        assert_eq!(
            try_repo_root_with(None, Some(&nested_b), Some(&nested_a_exe)).unwrap(),
            nested_a
        );
        assert_eq!(
            try_crate_manifest_dir_with("cuteafd-core", None, Some(&nested_b), Some(&nested_a_exe)).unwrap(),
            nested_a.join("rust/crates/cuteafd-core")
        );
    }
}
