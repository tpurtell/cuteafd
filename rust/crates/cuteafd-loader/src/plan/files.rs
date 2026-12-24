//! Multi-family role-inventory and coordinator-checkpoint opening (Layer 3).
use anyhow::{Context, Result};
use cuteafd_loader_placement::plan::checkpoint::{Checkpoint, CheckpointView, CoreView};
pub use cuteafd_loader_plan::plan::files::{
    collect_directory, include_directory, include_files, manifest_from_files,
    manifest_from_files_view, manifest_standalone, open_coordinator_view_with_family,
    open_coordinator_with_family, open_role_view_with_family, required_tensors_for_family,
    FileManifest, ReadRole, RequiredFile,
};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

pub fn required_tensors(checkpoint: &Checkpoint, role: ReadRole) -> Result<BTreeSet<String>> {
    let family = super::family_registry::detect(checkpoint).context("checkpoint family is not supported")?;
    required_tensors_for_family(family, checkpoint, role)
}

pub fn open_role(snapshot: &Path, role: ReadRole) -> Result<Checkpoint> {
    open_role_view(&CheckpointView::select(snapshot, CoreView::Original)?, role)
}

pub fn open_role_view(view: &CheckpointView, role: ReadRole) -> Result<Checkpoint> {
    let inventory = Checkpoint::inventory_view(view)?;
    let names = required_tensors(&inventory, role)?;
    Checkpoint::open_view_for_role(view, &role.label(), |name| names.contains(name))
}

pub fn open_coordinator(snapshot: &Path, local_experts: bool, speculator: bool) -> Result<Checkpoint> {
    open_role(snapshot, ReadRole::Coordinator { local_experts, speculator })
}

pub fn open_coordinator_view(view: &CheckpointView, local_experts: bool, speculator: bool) -> Result<Checkpoint> {
    open_role_view(view, ReadRole::Coordinator { local_experts, speculator })
}

pub fn manifest(snapshot: &Path, role: ReadRole) -> Result<FileManifest> {
    manifest_roles(snapshot, &[role])
}

/// A host's file list is the union of the processes it runs, never a shard split.
pub fn manifest_roles(snapshot: &Path, roles: &[ReadRole]) -> Result<FileManifest> {
    manifest_roles_view(&CheckpointView::select(snapshot, CoreView::Original)?, roles)
}

pub fn manifest_roles_view(view: &CheckpointView, roles: &[ReadRole]) -> Result<FileManifest> {
    cuteafd_loader_plan::plan::files::manifest_roles_view_with_families(
        super::family_registry::registry(),
        view,
        roles,
    )
}

#[cfg(test)]
#[path = "files_tests.rs"]
mod files_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader_placement::{plan::testing::mimo_flash_config, plan::testing::mimo_flash_tensors, plan::testing::write_safetensors};

    #[test]
    fn all_family_loader_inputs_are_in_the_role_inventory() {
        use crate::plan::testing::*;
        let v41: serde_json::Value = serde_json::from_str(include_str!("../../../cuteafd-loader/src/families/deepseek_v41/official-v41-config.json")).unwrap();
        let mut v4 = v41.clone();
        v4["architectures"] = serde_json::json!(["DeepseekV4ForCausalLM"]);
        v4["model_type"] = serde_json::json!("deepseek_v4");
        // Use real family geometry fixtures; each role's filtered loader must
        // open only shards the manifest lists, including native speculation.
        for config in [mimo_flash_config(), glm5_config(), glm5_flash_config(2), qwen4_config(4), v41, v4] {
            let dir = tempfile::tempdir().unwrap();
            write_snapshot(dir.path(), &config, &[t("lm_head.weight", "BF16", &[2]), t("norm.weight", "BF16", &[2])], None);
            if config["model_type"] == "deepseek_v4" {
                std::fs::create_dir(dir.path().join("inference")).unwrap();
                std::fs::write(dir.path().join("inference/config.json"), serde_json::json!({
                    "vocab_size": 64, "dim": 128, "moe_inter_dim": 128, "n_layers": 2,
                    "n_heads": 2, "n_routed_experts": 4, "n_shared_experts": 1,
                    "n_activated_experts": 2, "score_func": "sqrtsoftplus", "route_scale": 1.5,
                    "swiglu_limit": 10.0, "q_lora_rank": 128, "head_dim": 128, "rope_head_dim": 64,
                    "o_groups": 1, "o_lora_rank": 128, "window_size": 128, "compress_ratios": [0,4],
                    "compress_rope_theta": 160000, "original_seq_len": 65536, "rope_theta": 10000,
                    "rope_factor": 16, "beta_fast": 32, "beta_slow": 1,
                    "index_n_heads": 2, "index_head_dim": 128, "index_topk": 512,
                    "hc_mult": 4, "hc_sinkhorn_iters": 20
                }).to_string()).unwrap();
            }
            for name in ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "preprocessor_config.json", "generation_config.json"] {
                std::fs::write(dir.path().join(name), b"{}").unwrap();
            }
            let roles = [ReadRole::Coordinator { local_experts: true, speculator: true }, ReadRole::Vision, ReadRole::Audio];
            let manifest = manifest_roles(dir.path(), &roles).unwrap();
            let listed: BTreeSet<_> = manifest.files.iter().map(|f| f.path.as_str()).collect();
            for role in roles {
                for tensor in open_role(dir.path(), role).unwrap().tensors {
                    assert!(listed.contains(tensor.shard.as_str()), "loader input missing: {}", tensor.shard);
                }
            }
            for name in ["config.json", "model.safetensors.index.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "preprocessor_config.json", "generation_config.json"] {
                assert!(listed.contains(name), "loader input missing: {name}");
            }
        }
    }

    #[test]
    fn standalone_glm_and_glmf_include_all_auxiliary_inputs() {
        for architecture in ["DFlash2DraftModel", "DSparkDraftModel"] {
            let dir = tempfile::tempdir().unwrap();
            std::fs::write(dir.path().join("config.json"), serde_json::json!({"architectures":[architecture]}).to_string()).unwrap();
            std::fs::write(dir.path().join("model.safetensors"), b"fixture").unwrap();
            let manifest = manifest_standalone(dir.path(), "drafter").unwrap();
            for entry in std::fs::read_dir(dir.path()).unwrap() {
                let name = entry.unwrap().file_name().to_string_lossy().into_owned();
                assert!(manifest.files.iter().any(|f| f.path == name), "loader input missing: {name}");
            }
        }
    }

    #[test]
    fn mimo_coordinator_ignores_expert_and_disabled_tower_shards() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("config.json"), serde_json::to_vec(&mimo_flash_config()).unwrap()).unwrap();
        let tensors = mimo_flash_tensors();
        let mut map = BTreeMap::new();
        let mut coordinator = Vec::new();
        let mut experts = Vec::new();
        for tensor in tensors {
            let shard = if tensor.0.contains(".mlp.experts.") {
                experts.push(tensor.clone()); "experts.safetensors"
            } else { coordinator.push(tensor.clone()); "coordinator.safetensors" };
            map.insert(tensor.0, shard);
        }
        map.insert("model.mtp.layers.0.eh_proj.weight".into(), "mtp.safetensors");
        map.insert("model.visual.weight".into(), "vision.safetensors");
        std::fs::write(dir.path().join("model.safetensors.index.json"),
            serde_json::to_vec(&serde_json::json!({"weight_map": map})).unwrap()).unwrap();
        write_safetensors(&dir.path().join("coordinator.safetensors"), &coordinator);
        let role = ReadRole::Coordinator { local_experts: false, speculator: false };
        let opened = open_role(dir.path(), role).unwrap();
        assert!(opened.contains_tensor("model.mtp.layers.0.eh_proj.weight"));
        let manifest = manifest(dir.path(), role).unwrap();
        assert!(manifest.files.iter().any(|f| f.path == "coordinator.safetensors"));
        assert!(!manifest.files.iter().any(|f| f.path == "experts.safetensors" || f.path == "mtp.safetensors"));
        let mtp = open_role(dir.path(), ReadRole::Coordinator { local_experts: false, speculator: true })
            .unwrap_err().to_string();
        assert!(mtp.contains("model.mtp.layers.0.eh_proj.weight") && mtp.contains("mtp.safetensors"));
        write_safetensors(&dir.path().join("experts.safetensors"), &experts);
        let spark_role = ReadRole::Spark { rank: 0, world: 4 };
        let spark = open_role(dir.path(), spark_role).unwrap();
        assert_eq!(spark.tensors.len(), experts.len());
        let union = manifest_roles(dir.path(), &[role, spark_role]).unwrap();
        let listed: BTreeSet<_> = union.files.iter().map(|f| f.path.as_str()).collect();
        assert!(listed.contains("coordinator.safetensors") && listed.contains("experts.safetensors"));
        assert!(!listed.contains("mtp.safetensors") && !listed.contains("vision.safetensors"));
        for tensor in opened.tensors.iter().chain(&spark.tensors) {
            assert!(listed.contains(tensor.shard.as_str()), "loader opened an unlisted shard");
        }
        assert!(listed.contains("config.json") && listed.contains("model.safetensors.index.json"));
        std::fs::remove_file(dir.path().join("coordinator.safetensors")).unwrap();
        assert!(open_role(dir.path(), ReadRole::Spark { rank: 3, world: 4 }).is_ok());
        let error = open_role(dir.path(), role).unwrap_err().to_string();
        assert!(error.contains("coordinator.safetensors") && error.contains("coordinator"));
    }
}

pub fn shards(checkpoint: &Checkpoint, names: &BTreeSet<String>) -> BTreeMap<String, Vec<String>> {
    let mut result: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for name in names {
        if let Some(shard) = checkpoint.weight_map.get(name) {
            result.entry(shard.clone()).or_default().push(name.clone());
        }
    }
    result
}
