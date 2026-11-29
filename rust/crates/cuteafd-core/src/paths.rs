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
    let home_resolved = home.map(resolve_existing);
    let candidates: Vec<PathBuf> = current
        .ancestors()
        .filter(|probe| {
            home_resolved.as_ref().map_or(true, |h| probe.starts_with(h))
                && probe.join("peerswarm.toml").is_file()
        })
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

/// Existing canonicalized build roots allowed to hold NVMe test fixtures:
/// the resolved canonical `builds_root()` (e.g. `peerswarm.state/caches/builds`
/// or explicit `CUTEAFD_BUILD_ROOT` / `CUTEAFD_CACHE_ROOT/builds`), plus the
/// legacy `$HOME/.cache/cuteafd/builds` root when present.
pub fn allowed_build_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    let mut push_if_exists = |candidate: PathBuf| {
        if let Ok(canonical) = std::fs::canonicalize(&candidate) {
            if !roots.contains(&canonical) {
                roots.push(canonical);
            }
        }
    };
    if let Some(canonical_builds) = builds_root() {
        push_if_exists(canonical_builds);
    }
    if let Some(home) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
        push_if_exists(PathBuf::from(home).join(".cache/cuteafd/builds"));
    }
    roots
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
            let dir = std::env::temp_dir().join(format!(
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
}
