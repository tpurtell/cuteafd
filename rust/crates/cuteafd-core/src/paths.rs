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
//! 4. `$HOME/.cache/cuteafd`.
//!
//! `builds_root` additionally honors `CUTEAFD_BUILD_ROOT` ahead of `cache_root/builds`.
use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};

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
    Some(home_resolved.join(".cache/cuteafd"))
}

/// Resolve the builds root from `start` and an environment lookup function.
pub fn builds_root_with(start: &Path, env_get: impl Fn(&str) -> Option<OsString>) -> Option<PathBuf> {
    let home = non_empty_env(&env_get, "HOME").map(PathBuf::from);
    if let Some(val) = non_empty_env(&env_get, "CUTEAFD_BUILD_ROOT") {
        return Some(expand_tilde(&val, home.as_deref()));
    }
    cache_root_with(start, env_get).map(|cache| cache.join("builds"))
}

/// Canonical ephemeral cache root for this checkout and process environment.
pub fn cache_root() -> Option<PathBuf> {
    cache_root_with(Path::new(env!("CARGO_MANIFEST_DIR")), |key| std::env::var_os(key))
}

/// Canonical builds root for this checkout and process environment.
pub fn builds_root() -> Option<PathBuf> {
    builds_root_with(Path::new(env!("CARGO_MANIFEST_DIR")), |key| std::env::var_os(key))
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
    if let Some(home) = non_empty_env(&env_get, "HOME") {
        push_if_safe(PathBuf::from(home).join(".cache/cuteafd/builds"));
    }
    roots
}

/// Existing canonicalized build roots allowed to hold NVMe test fixtures:
/// the resolved canonical `builds_root()` (e.g. `peerswarm.state/caches/builds`
/// or explicit `CUTEAFD_BUILD_ROOT` / `CUTEAFD_CACHE_ROOT/builds`), plus the
/// legacy `$HOME/.cache/cuteafd/builds` root when present. Any root failing
/// `assert_safe_build_filesystem` (e.g. `/mnt/scratch`, NTFS, read-only) is excluded.
pub fn allowed_build_roots() -> Vec<PathBuf> {
    allowed_build_roots_with(
        Path::new(env!("CARGO_MANIFEST_DIR")),
        |key| std::env::var_os(key),
        assert_safe_build_filesystem,
    )
}

/// Resolve the published all-family `PROGRAMS.json` manifest path:
/// `CUTEAFD_DEPLOYMENT_TEST_PROGRAMS` if set, else `<builds_root>/placement-inputs/current/share/PROGRAMS.json`.
pub fn placement_inputs_manifest() -> Option<PathBuf> {
    if let Some(explicit) = std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(explicit));
    }
    builds_root().map(|builds| builds.join("placement-inputs/current/share/PROGRAMS.json"))
}

/// Resolve the published V4 placement-inputs directory:
/// `CUTEAFD_V4_PLACEMENT_INPUTS` if set, else `<builds_root>/v4-placement-inputs/current`.
pub fn v4_placement_inputs_root() -> Option<PathBuf> {
    if let Some(explicit) = std::env::var_os("CUTEAFD_V4_PLACEMENT_INPUTS").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(explicit));
    }
    builds_root().map(|builds| builds.join("v4-placement-inputs/current"))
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

        // Relocating HOME outside the checkout isolates caches under $HOME/.cache/cuteafd.
        assert_eq!(
            builds_root_with(&repo, env_from(&[("HOME", other_str)])).unwrap(),
            other_home.canonicalize().unwrap().join(".cache/cuteafd/builds")
        );
    }

    #[test]
    fn inner_worktree_under_relocated_home_does_not_override_outer_swarm_owner() {
        // Matches scripts/lib/cuteafd_paths.py: resolve outer swarm owner BEFORE checking HOME.
        // When HOME contains the inner task worktree but excludes its outer repo, the outer
        // owner is outside HOME, so cache_root must fall back to $HOME/.cache/cuteafd.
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
            relocated_home.canonicalize().unwrap().join(".cache/cuteafd")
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
        let safe_legacy = home.join(".cache/cuteafd/builds");
        let unsafe_override = tmp.path().join("ntfs-builds");
        std::fs::create_dir_all(&safe_legacy).unwrap();
        std::fs::create_dir_all(&unsafe_override).unwrap();

        let unsafe_canon = unsafe_override.canonicalize().unwrap();
        let safe_canon = safe_legacy.canonicalize().unwrap();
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
        assert_eq!(roots, vec![safe_canon]);
    }
}
