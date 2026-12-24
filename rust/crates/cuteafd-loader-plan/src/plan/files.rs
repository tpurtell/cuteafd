//! Index-derived role requirements. File inventories never infer missing headers.
use super::{family, Component, ExpertPlacement};
use cuteafd_loader_placement::plan::checkpoint::{
    companion::hub_source, index_name, mc::MC_MANIFEST, plain_config_name, Checkpoint,
    CheckpointView,
};
use anyhow::{ensure, Context, Result};
use cuteafd_loader_io::formats::fitq2;
use serde::Serialize;
use std::collections::BTreeSet;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReadRole {
    Coordinator { local_experts: bool, speculator: bool },
    Spark { rank: usize, world: usize },
    Vision,
    Audio,
    Drafter,
    /// A drafter with separate weights; no target-checkpoint tensors are read.
    ExternalDrafter,
}

impl ReadRole {
    pub fn parse(value: &str, placement: ExpertPlacement, speculator: bool) -> Result<Self> {
        match value {
            "coordinator" | "rtx0" | "rtx1" => Ok(Self::Coordinator {
                local_experts: placement == ExpertPlacement::Local, speculator }),
            "vision" => Ok(Self::Vision),
            "audio" => Ok(Self::Audio),
            "drafter" => Ok(if speculator { Self::Drafter } else { Self::ExternalDrafter }),
            _ => {
                let rank = value.strip_prefix("spark").context("role must be coordinator, rtx0, rtx1, sparkN, vision, audio or drafter")?
                    .parse::<usize>().context("Spark rank must be an integer")?;
                let world = placement.spark_ranks();
                ensure!(rank < world, "spark{rank} is outside TP{world}");
                Ok(Self::Spark { rank, world })
            }
        }
    }

    pub fn label(self) -> String {
        match self {
            Self::Coordinator { .. } => "coordinator".into(),
            Self::Spark { rank, world } => format!("spark{rank} (TP{world})"),
            Self::Vision => "vision".into(), Self::Audio => "audio".into(),
            Self::Drafter | Self::ExternalDrafter => "drafter".into(),
        }
    }
}

pub fn required_tensors_for_family(family: &dyn family::Family, checkpoint: &Checkpoint, role: ReadRole) -> Result<BTreeSet<String>> {
    let model = family.open(checkpoint)?;
    // Standalone drafter checkpoints (DFlash2, DSpark) have only `Component::Speculator`
    // tensors; every tensor belongs to the model when opened directly.
    if matches!(family.id(), "dflash2" | "dspark") {
        return Ok(match role {
            ReadRole::Coordinator { .. } | ReadRole::Drafter | ReadRole::ExternalDrafter => {
                checkpoint.tensor_names()
                    .filter(|name| family.classify(model.spec(), name).is_some())
                    .map(str::to_owned)
                    .collect()
            }
            _ => BTreeSet::new(),
        });
    }
    let ownership = match role {
        ReadRole::Coordinator { speculator: true, .. } | ReadRole::Drafter =>
            super::spec::DraftOwnership::checkpoint_native(family.id()),
        _ => super::spec::DraftOwnership::None,
    };
    Ok(checkpoint.tensor_names().filter(|name| {
        let Some(tensor) = family.classify(model.spec(), name) else { return false };
        if !ownership.includes(tensor.component) { return false; }
        match role {
            ReadRole::Coordinator { local_experts, speculator } => match tensor.component {
                Component::RoutedExpert => local_experts,
                Component::Speculator | Component::SpeculatorExpert => speculator,
                Component::Vision | Component::Audio => false,
                _ => true,
            },
            // TP slices the intermediate axis; every rank reads each expert's
            // shard, not a disjoint set of experts.
            ReadRole::Spark { .. } => tensor.component == Component::RoutedExpert,
            ReadRole::Vision => tensor.component == Component::Vision,
            ReadRole::Audio => tensor.component == Component::Audio,
            ReadRole::Drafter => matches!(tensor.component, Component::Speculator | Component::SpeculatorExpert),
            ReadRole::ExternalDrafter => false,
        }
    }).map(str::to_owned).collect())
}

pub fn open_coordinator_with_family(family: &dyn family::Family, snapshot: &Path, local_experts: bool, speculator: bool) -> Result<Checkpoint> {
    open_coordinator_view_with_family(family, &cuteafd_loader_placement::plan::checkpoint::CheckpointView::select(
        snapshot, cuteafd_loader_placement::plan::checkpoint::CoreView::Original)?, local_experts, speculator)
}

pub fn open_coordinator_view_with_family(family: &dyn family::Family, view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView,
    local_experts: bool, speculator: bool) -> Result<Checkpoint> {
    open_role_view_with_family(family, view, ReadRole::Coordinator { local_experts, speculator })
}

pub fn required_tensors_with_families(families: &[&'static dyn family::Family], checkpoint: &Checkpoint, role: ReadRole) -> Result<BTreeSet<String>> {
    let family = families.iter().copied().find(|f| f.detect(checkpoint))
        .context("checkpoint family is not supported")?;
    required_tensors_for_family(family, checkpoint, role)
}

pub fn open_role_with_families(families: &[&'static dyn family::Family], snapshot: &Path, role: ReadRole) -> Result<Checkpoint> {
    open_role_view_with_families(families, &cuteafd_loader_placement::plan::checkpoint::CheckpointView::select(
        snapshot, cuteafd_loader_placement::plan::checkpoint::CoreView::Original)?, role)
}

pub fn open_role_view_with_families(families: &[&'static dyn family::Family], view: &CheckpointView, role: ReadRole) -> Result<Checkpoint> {
    let inventory = Checkpoint::inventory_view(view)?;
    let names = required_tensors_with_families(families, &inventory, role)?;
    Checkpoint::open_view_for_role(view, &role.label(), |name| names.contains(name))
}

pub fn open_coordinator_with_families(families: &[&'static dyn family::Family], snapshot: &Path, local_experts: bool, speculator: bool) -> Result<Checkpoint> {
    open_role_with_families(families, snapshot, ReadRole::Coordinator { local_experts, speculator })
}

pub fn open_coordinator_view_with_families(families: &[&'static dyn family::Family], view: &CheckpointView, local_experts: bool, speculator: bool) -> Result<Checkpoint> {
    open_role_view_with_families(families, view, ReadRole::Coordinator { local_experts, speculator })
}

pub fn manifest_with_families(families: &[&'static dyn family::Family], snapshot: &Path, role: ReadRole) -> Result<FileManifest> {
    manifest_roles_with_families(families, snapshot, &[role])
}

pub fn manifest_roles_with_families(families: &[&'static dyn family::Family], snapshot: &Path, roles: &[ReadRole]) -> Result<FileManifest> {
    manifest_roles_view_with_families(families, &cuteafd_loader_placement::plan::checkpoint::CheckpointView::select(
        snapshot, cuteafd_loader_placement::plan::checkpoint::CoreView::Original)?, roles)
}

pub fn manifest_roles_view_with_families(families: &[&'static dyn family::Family], view: &CheckpointView, roles: &[ReadRole]) -> Result<FileManifest> {
    let snapshot = view.snapshot();
    ensure!(!roles.is_empty(), "a file inventory needs at least one role");
    let inventory = Checkpoint::inventory_view(view)?;
    let family = families.iter().copied().find(|f| f.detect(&inventory))
        .context("checkpoint family is not supported")?;
    let mut files: BTreeSet<String> = view.open_required_files().into_iter().collect();
    // `fitq2::Manifest::read` validates every shard in `meta.shards` during view selection,
    // so `view.open_required_files()` already covers all FITQ 2.0 shards without requiring
    // a companion checkpoint to be attached before listing primary package files.
    if view.fitq2().is_none() {
        let mut tensors = BTreeSet::new();
        for role in roles { tensors.extend(required_tensors_for_family(family, &inventory, *role)?); }
        files.extend(tensors.iter().filter_map(|name| inventory.weight_map.get(name).cloned()));
    }
    let coordinator = roles.iter().any(|r| matches!(r, ReadRole::Coordinator { .. }));
    let spark = roles.iter().any(|r| matches!(r, ReadRole::Spark { .. }));
    if coordinator {
        files.extend(view.primary_engram_fp8_files());
    }
    if coordinator || spark {
        if let Some(reply_ref) = view.reply_ref_file() {
            files.insert(reply_ref.to_owned());
        }
    }
    if roles.contains(&ReadRole::Audio) && snapshot.join("audio_tokenizer").is_dir() {
        collect_directory(snapshot, &snapshot.join("audio_tokenizer"), &mut files)?;
    }
    manifest_from_files_view(snapshot, roles.iter().map(|r| r.label()).collect::<Vec<_>>().join(", "), files, Some(view))
}

pub fn open_role_view_with_family(family: &dyn family::Family, view: &CheckpointView, role: ReadRole) -> Result<Checkpoint> {
    let inventory = Checkpoint::inventory_view(view)?;
    let names = required_tensors_for_family(family, &inventory, role)?;
    Checkpoint::open_view_for_role(view, &role.label(), |name| names.contains(name))
}

#[derive(Debug, Serialize)]
pub struct RequiredFile {
    pub path: String,
    pub bytes: Option<u64>,
}

#[derive(Debug, Serialize)]
pub struct FileManifest {
    pub role: String,
    pub snapshot: String,
    pub repo_id: Option<String>,
    pub revision: Option<String>,
    pub files: Vec<RequiredFile>,
    pub total_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub additional_snapshots: Vec<FileManifest>,
}

/// Standalone drafters/encoders have their own config and naming convention;
/// their complete index is required, without pretending they are text families.
pub fn manifest_standalone(snapshot: &Path, role: &str) -> Result<FileManifest> {
    // A standalone model's own loaders may open trained vectors or other
    // auxiliary payloads, not just entries in a safetensors weight map.
    let mut files = BTreeSet::new();
    collect_directory(snapshot, snapshot, &mut files)?;
    manifest_from_files(snapshot, role.into(), files)
}

pub fn include_directory(manifest: &mut FileManifest, snapshot: &Path, directory: &str) -> Result<()> {
    let mut files = BTreeSet::new();
    collect_directory(snapshot, &snapshot.join(directory), &mut files)?;
    include_files(manifest, snapshot, files);
    Ok(())
}

/// Add snapshot-relative paths to `manifest` and recompute its own file byte total.
pub fn include_files(manifest: &mut FileManifest, snapshot: &Path, extra: impl IntoIterator<Item = String>) {
    let mut files: BTreeSet<String> = manifest.files.iter().map(|f| f.path.clone()).collect();
    files.extend(extra);
    manifest.files = files.into_iter().map(|path| {
        let bytes = std::fs::metadata(snapshot.join(&path)).ok().filter(|m| m.is_file()).map(|m| m.len());
        RequiredFile { path, bytes }
    }).collect();
    manifest.total_bytes = manifest.files.iter().try_fold(0u64, |total, file| total.checked_add(file.bytes?));
}

pub fn collect_directory(root: &Path, directory: &Path, files: &mut BTreeSet<String>) -> Result<()> {
    for entry in std::fs::read_dir(directory).with_context(|| format!("inventory {}", directory.display()))? {
        let path = entry?.path();
        if path.is_dir() { collect_directory(root, &path, files)?; }
        else if path.is_file() {
            files.insert(path.strip_prefix(root)?.to_str().context("non-UTF8 inventory path")?.to_owned());
        }
    }
    Ok(())
}

pub fn manifest_from_files(snapshot: &Path, role: String, files: BTreeSet<String>) -> Result<FileManifest> {
    manifest_from_files_view(snapshot, role, files, None)
}

pub fn manifest_from_files_view(snapshot: &Path, role: String, mut files: BTreeSet<String>,
    view: Option<&CheckpointView>) -> Result<FileManifest> {
    // Named inputs opened by checkpoint, tokenizer, template, chat-encoding and processor
    // loaders. Weight shards remain role-filtered by the checkpoint index.
    for name in ["config.json", "params.json", "model.safetensors.index.json",
        "consolidated.safetensors.index.json", "generation_config.json",
        "quantize_config.json", "quantization_config.json", "hf_quant_config.json",
        MC_MANIFEST, fitq2::MANIFEST, fitq2::ADDENDUM,
        "tokenizer.json", "tokenizer_config.json", "tekken.json", "special_tokens_map.json", "added_tokens.json",
        "tokenizer.model", "spiece.model", "tiktoken.model", "merges.txt", "vocab.txt", "vocab.json",
        "tokenization_kimi.py", "tokenization_qwen4.py",
        "encoding_qwen4.py", "encoding_ernie.py", "decoding_ernie.py", "encoding/encoding.py",
        "chat_template.jinja", "chat_template.json",
        "preprocessor_config.json", "processor_config.json", "video_preprocessor_config.json",
        "processing_qwen4.py", "mask_embedding.pt", "inference/config.json", "README.md"] {
        let view_filtered = matches!(name,
            "model.safetensors.index.json" | "consolidated.safetensors.index.json"
            | "quantize_config.json" | "quantization_config.json" | "hf_quant_config.json"
            | MC_MANIFEST | fitq2::MANIFEST | fitq2::ADDENDUM);
        let active = view.is_none_or(|view| !view_filtered
            || view.metadata_files().iter().any(|m| m == name));
        if active && snapshot.join(name).is_file() { files.insert(name.into()); }
    }
    // Every metadata file opened by `CheckpointView::select*` (including selected MC views,
    // `cuteafd-mc.json`, `fitq_manifest.json`, `cuteafd.json`, and native EXLR8 v4 manifests).
    if let Some(view) = view {
        files.extend(view.metadata_files().iter().cloned());
        files.insert(view.config_name().into());
        files.extend(view.quant_names().iter().cloned());
    } else {
        let plain = plain_config_name(snapshot);
        if snapshot.join(plain).is_file() { files.insert(plain.into()); }
    }
    let index = match view { Some(view) => view.index_name().to_owned(), None => index_name(snapshot)? };
    if snapshot.join(&index).is_file() { files.insert(index); }
    let files: Vec<_> = files.into_iter().map(|path| {
        let bytes = std::fs::metadata(snapshot.join(&path)).ok().filter(|m| m.is_file()).map(|m| m.len());
        RequiredFile { path, bytes }
    }).collect();
    let total_bytes = files.iter().try_fold(0u64, |total, file| total.checked_add(file.bytes?));
    let resolved = std::path::absolute(snapshot).unwrap_or_else(|_| snapshot.to_path_buf());
    let (repo_id, revision) = match hub_source(&resolved) {
        Some((repo, rev)) => (Some(repo), Some(rev)),
        None => (None, None),
    };
    Ok(FileManifest { role, snapshot: snapshot.display().to_string(), repo_id, revision, files, total_bytes,
        additional_snapshots: Vec::new() })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn directory_additions_preserve_selected_bundle_and_auxiliary_snapshots() -> Result<()> {
        let root = tempfile::tempdir()?;
        std::fs::write(root.path().join("config.json"), b"{}")?;
        std::fs::write(root.path().join("config.compact-attention.json"), b"compact")?;
        std::fs::create_dir(root.path().join("aux"))?;
        std::fs::write(root.path().join("aux/vector.bin"), b"123")?;
        let mut manifest = FileManifest { role: "coordinator".into(), snapshot: root.path().display().to_string(),
            repo_id: None, revision: None, files: vec![RequiredFile {
                path: "config.compact-attention.json".into(), bytes: Some(7) }], total_bytes: Some(7),
            additional_snapshots: vec![manifest_standalone(root.path(), "drafter")?] };
        include_directory(&mut manifest, root.path(), "aux")?;
        assert_eq!(manifest.files.iter().map(|file| file.path.as_str()).collect::<Vec<_>>(),
            ["aux/vector.bin", "config.compact-attention.json"]);
        assert_eq!(manifest.total_bytes, Some(10));
        assert_eq!(manifest.additional_snapshots.len(), 1);
        Ok(())
    }

}
