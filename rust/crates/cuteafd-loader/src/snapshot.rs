use anyhow::{Context, Result};
use cuteafd_core::{ModelFacts, TensorCatalog};
use serde::{Deserialize, Serialize};
use std::env;
use std::fs;
use std::io::ErrorKind;
use std::path::{Component, Path, PathBuf};
use std::time::Instant;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SnapshotResolution {
    pub model_id: String,
    pub cache_root: PathBuf,
    pub model_cache: PathBuf,
    pub snapshot_path: Option<PathBuf>,
    pub snapshots: Vec<PathBuf>,
}

pub fn default_hf_home() -> PathBuf {
    env::var_os("HF_HOME")
        .map(PathBuf::from)
        .or_else(|| env::var_os("HOME").map(|home| PathBuf::from(home).join(".cache/huggingface")))
        .unwrap_or_else(|| PathBuf::from("/root/.cache/huggingface"))
}

pub fn model_cache_dir(hf_home: &Path, model_id: &str) -> PathBuf {
    hf_home
        .join("hub")
        .join(format!("models--{}", model_id.replace('/', "--")))
}

pub fn resolve_snapshot(model_id: &str, hf_home: Option<&Path>) -> Result<SnapshotResolution> {
    resolve_snapshot_at_revision(model_id, hf_home, None)
}

pub fn resolve_snapshot_at_revision(
    model_id: &str,
    hf_home: Option<&Path>,
    revision: Option<&str>,
) -> Result<SnapshotResolution> {
    let cache_root = hf_home
        .map(Path::to_path_buf)
        .unwrap_or_else(default_hf_home);
    let model_cache = model_cache_dir(&cache_root, model_id);
    let snapshots_root = model_cache.join("snapshots");
    let mut snapshots = Vec::new();
    // Only absence means "not installed": any other stat failure (EIO, ETIMEDOUT from a
    // network or FUSE mount) is the lookup failing and propagates (#35).
    let snapshots_dir = match fs::metadata(&snapshots_root) {
        Ok(metadata) => metadata.is_dir(),
        Err(error) if error.kind() == ErrorKind::NotFound => false,
        Err(error) => {
            return Err(error).with_context(|| format!("reading {}", snapshots_root.display()))
        }
    };
    if snapshots_dir {
        for entry in fs::read_dir(&snapshots_root)
            .with_context(|| format!("reading {}", snapshots_root.display()))?
        {
            let entry = entry?;
            if entry.file_type()?.is_dir() {
                snapshots.push(entry.path());
            }
        }
    }
    snapshots.sort();
    let validate_revision = |revision: &str, source: &str| -> Result<()> {
        anyhow::ensure!(
            !revision.is_empty()
                && Path::new(revision)
                    .components()
                    .all(|component| matches!(component, Component::Normal(_)))
                && Path::new(revision).components().count() == 1,
            "{source} contains invalid revision {revision:?}",
        );
        Ok(())
    };
    let select_revision = |revision: &str, source: &str| -> Result<PathBuf> {
        validate_revision(revision, source)?;
        let selected = snapshots_root.join(revision);
        anyhow::ensure!(
            snapshots.iter().any(|snapshot| snapshot == &selected),
            "{source} selects missing snapshot {}; present: [{}] (pass one as the model path, or \
             repair the ref)",
            selected.display(),
            snapshots.iter().filter_map(|s| s.file_name()).map(|s| s.to_string_lossy()).collect::<Vec<_>>().join(", "),
        );
        Ok(selected)
    };
    let snapshot_path = if let Some(revision) = revision {
        Some(select_revision(revision, "explicit Hugging Face revision")?)
    } else {
        let main_ref = model_cache.join("refs/main");
        let main_ref_metadata = match fs::symlink_metadata(&main_ref) {
            Ok(metadata) => Some(metadata),
            Err(error) if error.kind() == ErrorKind::NotFound => None,
            Err(error) => {
                return Err(error).with_context(|| format!("reading {}", main_ref.display()))
            }
        };
        if let Some(metadata) = main_ref_metadata {
            anyhow::ensure!(
                metadata.file_type().is_file(),
                "Hugging Face main ref {} is not a regular file",
                main_ref.display()
            );
            let revision = fs::read_to_string(&main_ref)
                .with_context(|| format!("reading {}", main_ref.display()))?;
            let revision = revision.trim();
            Some(select_revision(
                revision,
                &format!("Hugging Face main ref {}", main_ref.display()),
            )?)
        } else {
            snapshots.last().cloned()
        }
    };
    Ok(SnapshotResolution {
        model_id: model_id.to_owned(),
        cache_root,
        model_cache,
        snapshot_path,
        snapshots,
    })
}

/// The cluster-shared Hugging Face home planners fall back to without `HF_HOME`.
pub const SHARED_HF_HOME: &str = "/mnt/sparknest/hf-home";

/// The installed snapshot of a family's default drafter, from `HF_HOME` or else
/// [`SHARED_HF_HOME`], for planners that read its headers.
///
/// Only a lookup that completes and finds no snapshot reports the checkpoint unavailable.
/// A lookup that fails (an I/O error, or a timeout on a network or FUSE mount) is
/// reported as that failure, with the time it took, so it is never mistaken for a
/// missing checkpoint (#35). `remedy` is the caller's way around a missing drafter.
pub fn installed_drafter_snapshot(model_id: &str, remedy: &str) -> Result<PathBuf> {
    let home = env::var_os("HF_HOME").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(SHARED_HF_HOME));
    locate_drafter(model_id, &home, remedy, |home| resolve_snapshot_at_revision(model_id, Some(home), None))
}

fn locate_drafter(model_id: &str, home: &Path, remedy: &str,
    resolve: impl FnOnce(&Path) -> Result<SnapshotResolution>) -> Result<PathBuf> {
    let started = Instant::now();
    let resolved = resolve(home);
    let elapsed = started.elapsed().as_secs_f64();
    match resolved {
        Ok(SnapshotResolution { snapshot_path: Some(path), .. }) => Ok(path),
        Ok(resolution) => anyhow::bail!("drafter checkpoint unavailable: no {model_id} snapshot under {}; {remedy}",
            resolution.model_cache.display()),
        Err(error) => {
            let timed_out = error.chain().filter_map(|cause| cause.downcast_ref::<std::io::Error>())
                .any(|cause| cause.kind() == ErrorKind::TimedOut);
            let outcome = if timed_out { "timed out" } else { "failed" };
            Err(error.context(format!("looking up drafter {model_id} under {} {outcome} after {elapsed:.1} s \
                (the lookup failed; the checkpoint may still be installed); {remedy}", home.display())))
        }
    }
}

pub fn empty_catalog_for_snapshot(model_id: &str, snapshot_path: &Path) -> TensorCatalog {
    TensorCatalog {
        model_id: model_id.to_owned(),
        snapshot_path: snapshot_path.display().to_string(),
        facts: ModelFacts {
            model_id: model_id.to_owned(),
            ..ModelFacts::default()
        },
        tensors: Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const REMEDY: &str = "supply its snapshot or disable speculation";

    fn resolution(home: &Path, snapshot_path: Option<PathBuf>) -> SnapshotResolution {
        SnapshotResolution { model_id: "org/drafter".into(), cache_root: home.into(),
            model_cache: model_cache_dir(home, "org/drafter"), snapshot_path, snapshots: Vec::new() }
    }

    #[test]
    fn drafter_lookup_timeout_says_timeout_not_unavailable() {
        let home = Path::new("/mnt/slow-mount/hf-home");
        let error = locate_drafter("org/drafter", home, REMEDY, |home| {
            std::thread::sleep(std::time::Duration::from_millis(120));
            Err(anyhow::Error::new(std::io::Error::from(ErrorKind::TimedOut))
                .context(format!("reading {}", model_cache_dir(home, "org/drafter").join("refs/main").display())))
        }).unwrap_err();
        let top = error.to_string();
        assert!(top.contains("looking up drafter org/drafter under /mnt/slow-mount/hf-home timed out after"), "{top}");
        let elapsed = top.split("timed out after ").nth(1).and_then(|rest| rest.split(" s").next())
            .and_then(|seconds| seconds.parse::<f64>().ok()).unwrap_or_else(|| panic!("no elapsed seconds: {top}"));
        assert!(elapsed >= 0.1, "{top}");
        assert!(top.contains(REMEDY) && !top.contains("unavailable"), "{top}");
        let full = format!("{error:#}");
        assert!(full.contains("refs/main") && full.contains("timed out"), "{full}");
    }

    #[test]
    fn drafter_lookup_io_failure_is_not_reported_missing() {
        let home = Path::new("/mnt/broken/hf-home");
        let error = locate_drafter("org/drafter", home, REMEDY,
            |_| Err(std::io::Error::other("Input/output error").into())).unwrap_err();
        let top = error.to_string();
        assert!(top.contains("under /mnt/broken/hf-home failed after") && !top.contains("unavailable"), "{top}");
        assert!(format!("{error:#}").contains("Input/output error"));
    }

    #[test]
    fn drafter_lookup_reports_absent_and_present_snapshots() {
        let home = Path::new("/hf");
        let error = locate_drafter("org/drafter", home, REMEDY, |home| Ok(resolution(home, None))).unwrap_err();
        assert_eq!(error.to_string(), format!("drafter checkpoint unavailable: no org/drafter snapshot under \
            /hf/hub/models--org--drafter; {REMEDY}"));
        let snapshot = PathBuf::from("/hf/hub/models--org--drafter/snapshots/abc");
        assert_eq!(locate_drafter("org/drafter", home, REMEDY,
            |home| Ok(resolution(home, Some(snapshot.clone())))).unwrap(), snapshot);
    }

    #[test]
    fn absent_model_cache_resolves_to_no_snapshot() {
        let home = tempfile::tempdir().unwrap();
        let resolved = resolve_snapshot_at_revision("org/drafter", Some(home.path()), None).unwrap();
        assert!(resolved.snapshot_path.is_none() && resolved.snapshots.is_empty());
    }
}
