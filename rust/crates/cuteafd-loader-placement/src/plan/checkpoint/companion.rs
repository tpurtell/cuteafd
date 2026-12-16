//! A second checkpoint that supplies tensors the selected one does not store (DeepSeek V4.1's
//! Engram tables beside an EXL3 quantization). The view carries it, so the planner, the catalog and
//! every identity derived from the view see one merged inventory.
use super::{index_path, unique_map, view::metadata_bytes};
use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, path::{Path, PathBuf}};

#[derive(Debug, Clone)]
pub struct Companion {
    snapshot: PathBuf,
    /// Repository and revision of a Hugging Face cache snapshot.
    source: Option<(String, String)>,
    /// Supplied tensor -> its shard as an absolute path: a checkpoint joins shard names onto its
    /// own snapshot, and joining an absolute path yields that path.
    tensors: BTreeMap<String, String>,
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
        #[derive(Deserialize)]
        struct Index { #[serde(deserialize_with = "unique_map")] weight_map: BTreeMap<String, String> }
        let snapshot = std::path::absolute(snapshot)?;
        let source = hub_source(&snapshot);
        let label = source.as_ref().map_or_else(|| snapshot.display().to_string(), |(id, revision)| format!("{id}@{revision}"));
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
        ensure!(!tensors.is_empty(), "{purpose}: {label} stores none of them");
        let missing = shards.iter().filter(|(_, path)| !path.is_file()).map(|(shard, _)| shard.as_str()).collect::<Vec<_>>();
        ensure!(missing.is_empty(), "{purpose}: {label} lacks {}{}", missing.join(" and "), source.as_ref().map_or_else(
            || format!(" in {}", snapshot.display()),
            |(id, revision)| format!("; run `nest hf download {id} --revision {revision} {}`", missing.join(" "))));
        for (shard, path) in &shards {
            bind(&shard_identity(path).with_context(|| format!("{purpose}: reading {shard} of {label}"))?);
        }
        Ok(Self { snapshot, source, tensors, digest: hash.finalize().into() })
    }

    pub fn snapshot(&self) -> &Path { &self.snapshot }
    pub fn id(&self) -> Option<&str> { self.source.as_ref().map(|(id, _)| id.as_str()) }
    pub fn revision(&self) -> Option<&str> { self.source.as_ref().map(|(_, revision)| revision.as_str()) }
    /// `REPOSITORY@REVISION`, else the directory.
    pub fn label(&self) -> String {
        self.source.as_ref().map_or_else(|| self.snapshot.display().to_string(), |(id, revision)| format!("{id}@{revision}"))
    }
    pub fn report(&self) -> CompanionSource {
        CompanionSource { source: self.label(), model_id: self.id().map(str::to_owned),
            revision: self.revision().map(str::to_owned), tensors: self.tensors.keys().cloned().collect() }
    }
    pub fn tensors(&self) -> &BTreeMap<String, String> { &self.tensors }
    /// The shard files it supplies, once each.
    pub fn shards(&self) -> std::collections::BTreeSet<&str> { self.tensors.values().map(String::as_str).collect() }
    /// Names repository, revision, tensors and the shards' stored bytes.
    pub fn digest(&self) -> [u8; 32] { self.digest }
}
