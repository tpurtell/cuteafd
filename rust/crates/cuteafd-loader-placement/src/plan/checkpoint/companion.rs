//! A second checkpoint that supplies tensors the selected one does not store in a form the engine
//! runs (DeepSeek V4.1's Engram tables beside an EXL3 quantization, Hy4-flash's FP8 Engram tables and
//! vision tower beside a FITQ 2.0 one). The view carries it, so the planner, the catalog and
//! every identity derived from the view see one merged inventory.
use super::{index_path, mc::EngramFp8, unique_map, view::metadata_bytes, CheckpointView};
use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, path::{Path, PathBuf}, sync::Arc};

/// Where a family's quantizations without servable Engram tables take them from: the checkpoint
/// `ENGRAM_MODEL_ID` and `ENGRAM_MODEL_REVISION` name, else the pinned one.
#[derive(Debug)]
pub struct EngramSource {
    /// What it supplies and the settings that name it; leads every error.
    pub purpose: &'static str,
    pub model: &'static str,
    pub revision: &'static str,
}

impl EngramSource {
    /// The downloaded snapshot the settings name. The pinned revision belongs to the default model
    /// only; another model without a revision takes its `main`.
    pub fn resolve(&self, model: Option<&str>, revision: Option<&str>, hf_home: Option<&Path>) -> Result<PathBuf> {
        let model = model.unwrap_or(self.model);
        let revision = revision.or((model == self.model).then_some(self.revision));
        cuteafd_loader_io::resolve_snapshot_at_revision(model, hf_home, revision)
            .and_then(|found| found.snapshot_path.context("no such snapshot"))
            .with_context(|| format!("{}: {model}{} is not downloaded; run `nest hf download {model}{}`", self.purpose,
                revision.map_or(String::new(), |r| format!("@{r}")), revision.map_or(String::new(), |r| format!(" --revision {r}"))))
    }

    /// `explicit`, the snapshot the launcher resolved, else the pinned one in `checkpoint`'s own hub cache.
    pub fn select(&self, checkpoint: &Path, explicit: Option<&Path>) -> Result<PathBuf> {
        if let Some(snapshot) = explicit { return Ok(snapshot.to_path_buf()); }
        // A hub snapshot is HF_HOME/hub/models--ORG--NAME/snapshots/REVISION.
        let home = hub_source(checkpoint).and_then(|_| checkpoint.ancestors().nth(4)).map(Path::to_path_buf);
        self.resolve(None, None, home.as_deref())
    }
}

/// `view` as it is: it takes no second checkpoint, and naming one is an error.
pub fn without_engram_source(view: CheckpointView, explicit: Option<&Path>) -> Result<CheckpointView> {
    ensure!(explicit.is_none(), "{} takes no separate Engram tables; unset ENGRAM_MODEL_ID and ENGRAM_MODEL_REVISION",
        view.snapshot().display());
    Ok(view)
}

#[derive(Debug, Clone)]
pub struct Companion {
    snapshot: PathBuf,
    /// Repository and revision of a Hugging Face cache snapshot.
    source: Option<(String, String)>,
    /// Supplied tensor -> its shard as an absolute path: a checkpoint joins shard names onto its
    /// own snapshot, and joining an absolute path yields that path.
    tensors: BTreeMap<String, String>,
    /// FP8 Engram shards it declares in `cuteafd-mc.json`. No index lists them.
    engram_fp8: Option<Arc<EngramFp8>>,
    /// Every shard file it supplies, as an absolute path.
    shards: Vec<String>,
    digest: [u8; 32],
}

/// What a report says about a [`Companion`].
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, Deserialize)]
pub struct CompanionSource {
    /// `REPOSITORY@REVISION`, else the directory.
    pub source: String,
    pub model_id: Option<String>,
    pub revision: Option<String>,
    /// Every tensor taken from it, the checkpoint's own copy included.
    pub tensors: Vec<String>,
}

/// `(repository, revision)` of `.../models--ORG--NAME/snapshots/REVISION`.
pub fn hub_source(snapshot: &Path) -> Option<(String, String)> {
    let revision = snapshot.file_name()?.to_str()?;
    let snapshots = snapshot.parent()?;
    let model = snapshots.parent()?.file_name()?.to_str()?.strip_prefix("models--")?;
    (snapshots.file_name()? == "snapshots").then(|| (model.replace("--", "/"), revision.to_owned()))
}

/// `REPOSITORY@REVISION` of a hub cache snapshot, else the directory.
pub fn source_label(snapshot: &Path) -> String {
    hub_source(snapshot).map_or_else(|| snapshot.display().to_string(), |(id, revision)| format!("{id}@{revision}"))
}

/// What names a shard's bytes without reading them: the hub cache's content-addressed blob, else
/// the file itself with its length and time.
fn shard_identity(path: &Path) -> Result<String> {
    let file = std::fs::canonicalize(path)?;
    // Only the hub's `models--ORG--NAME/blobs` is named by content.
    let named = |path: Option<&Path>, test: fn(&str) -> bool|
        path.and_then(Path::file_name).and_then(std::ffi::OsStr::to_str).is_some_and(test);
    let blobs = file.parent();
    if named(blobs, |name| name == "blobs") && named(blobs.and_then(Path::parent), |name| name.starts_with("models--")) {
        return Ok(format!("blob:{}", file.file_name().unwrap_or_default().to_string_lossy()));
    }
    let metadata = file.metadata()?;
    Ok(format!("file:{}:{}:{:?}", file.display(), metadata.len(), metadata.modified()?))
}

impl Companion {
    /// Select every tensor of `snapshot` that `wanted` accepts; `purpose` names them in errors.
    pub fn open(snapshot: &Path, purpose: &str, wanted: impl Fn(&str) -> bool) -> Result<Self> {
        let found = Self::collect(snapshot, purpose, None, wanted)?;
        ensure!(!found.tensors.is_empty(), "{purpose}: {} stores none of them", found.label());
        Ok(found)
    }

    /// Select the FP8 Engram shards `engram` declares, and every tensor `wanted` accepts.
    pub fn open_with_engram_fp8(snapshot: &Path, purpose: &str, engram: Arc<EngramFp8>,
        wanted: impl Fn(&str) -> bool) -> Result<Self> {
        Self::collect(snapshot, purpose, Some(engram), wanted)
    }

    fn collect(snapshot: &Path, purpose: &str, engram_fp8: Option<Arc<EngramFp8>>, wanted: impl Fn(&str) -> bool)
        -> Result<Self> {
        #[derive(Deserialize)]
        struct Index { #[serde(deserialize_with = "unique_map")] weight_map: BTreeMap<String, String> }
        let snapshot = std::path::absolute(snapshot)?;
        let source = hub_source(&snapshot);
        let label = source_label(&snapshot);
        let index: Index = index_path(&snapshot).and_then(|path| Ok(serde_json::from_slice(&metadata_bytes(&path)?)?))
            .with_context(|| format!("{purpose}: reading the index of {label}"))?;
        let mut hash = Sha256::new();
        hash.update(b"cuteafd-companion-v1\0");
        let mut bind = |text: &str| { hash.update((text.len() as u64).to_le_bytes()); hash.update(text); };
        bind(&label);
        let mut tensors = BTreeMap::new();
        let mut shards = BTreeMap::new();
        for (name, shard) in index.weight_map.into_iter().filter(|(name, _)| wanted(name)) {
            ensure!(!shard.is_empty() && Path::new(&shard).components().all(|part|
                matches!(part, std::path::Component::Normal(_))), "{purpose}: invalid shard path {shard:?} in {label}");
            let path = snapshot.join(&shard);
            bind(&name);
            bind(&shard);
            let text = path.to_str().with_context(|| format!("{purpose}: {} is not UTF-8", path.display()))?.to_owned();
            shards.entry(shard).or_insert(path);
            tensors.insert(name, text);
        }
        // The manifest that declares these shards allows plain file names only.
        for part in engram_fp8.iter().flat_map(|engram| &engram.layers).flat_map(|layer| &layer.parts) {
            for text in [&part.tensor, &part.file, &part.sha256] { bind(text); }
            bind(&part.rows.to_string());
            shards.insert(part.file.clone(), snapshot.join(&part.file));
        }
        let missing = shards.iter().filter(|(_, path)| !path.is_file()).map(|(shard, _)| shard.as_str()).collect::<Vec<_>>();
        ensure!(missing.is_empty(), "{purpose}: {label} lacks {}{}", missing.join(" and "), source.as_ref().map_or_else(
            || format!(" in {}", snapshot.display()),
            |(id, revision)| format!("; run `nest hf download {id} --revision {revision} {}`", missing.join(" "))));
        for (shard, path) in &shards {
            bind(&shard_identity(path).with_context(|| format!("{purpose}: reading {shard} of {label}"))?);
        }
        let shards = shards.into_values().map(|path| path.into_os_string().into_string()
            .map_err(|path| anyhow::anyhow!("{purpose}: {} is not UTF-8", path.display()))).collect::<Result<_>>()?;
        Ok(Self { snapshot, source, tensors, engram_fp8, shards, digest: hash.finalize().into() })
    }

    pub fn snapshot(&self) -> &Path { &self.snapshot }
    pub fn id(&self) -> Option<&str> { self.source.as_ref().map(|(id, _)| id.as_str()) }
    pub fn revision(&self) -> Option<&str> { self.source.as_ref().map(|(_, revision)| revision.as_str()) }
    /// `REPOSITORY@REVISION`, else the directory.
    pub fn label(&self) -> String { source_label(&self.snapshot) }
    pub fn report(&self) -> CompanionSource {
        CompanionSource { source: self.label(), model_id: self.id().map(str::to_owned),
            revision: self.revision().map(str::to_owned), tensors: self.engram_fp8.iter().flat_map(|engram| &engram.layers)
                .flat_map(|layer| &layer.parts).map(|part| &part.tensor).chain(self.tensors.keys()).cloned().collect() }
    }
    /// The tensors it adds to the inventory; [`Self::engram_fp8`]'s are not among them.
    pub fn tensors(&self) -> &BTreeMap<String, String> { &self.tensors }
    pub fn engram_fp8(&self) -> Option<&Arc<EngramFp8>> { self.engram_fp8.as_ref() }
    /// The shard files it supplies, once each.
    pub fn shards(&self) -> std::collections::BTreeSet<&str> { self.shards.iter().map(String::as_str).collect() }
    /// Names repository, revision, tensors and the shards' stored bytes.
    pub fn digest(&self) -> [u8; 32] { self.digest }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// V4.1's prefix caches are keyed by this digest, so its recipe is spelled out here.
    #[test]
    fn a_companion_without_engram_fp8_keeps_its_digest() {
        let home = tempfile::tempdir().unwrap();
        let repo = home.path().join("hub/models--test--source");
        let snapshot = repo.join("snapshots/abc");
        for dir in [&snapshot, &repo.join("blobs")] { std::fs::create_dir_all(dir).unwrap(); }
        for (name, blob) in [("one.safetensors", "aa11"), ("two.safetensors", "bb22")] {
            std::fs::write(repo.join("blobs").join(blob), blob).unwrap();
            std::os::unix::fs::symlink(format!("../../blobs/{blob}"), snapshot.join(name)).unwrap();
        }
        std::fs::write(snapshot.join("model.safetensors.index.json"),
            r#"{"weight_map":{"a":"two.safetensors","b":"one.safetensors","c":"one.safetensors"}}"#).unwrap();
        let companion = Companion::open(&snapshot, "test", |name| name != "c").unwrap();
        let mut hash = Sha256::new();
        hash.update(b"cuteafd-companion-v1\0");
        for text in ["test/source@abc", "a", "two.safetensors", "b", "one.safetensors", "blob:aa11", "blob:bb22"] {
            hash.update((text.len() as u64).to_le_bytes());
            hash.update(text);
        }
        assert_eq!(companion.digest(), <[u8; 32]>::from(hash.finalize()));
        assert_eq!(companion.shards().into_iter().map(|shard| shard.rsplit('/').next().unwrap()).collect::<Vec<_>>(),
            ["one.safetensors", "two.safetensors"]);
        assert!(Companion::open(&snapshot, "test", |_| false).unwrap_err().to_string().contains("stores none of them"));
    }
}
