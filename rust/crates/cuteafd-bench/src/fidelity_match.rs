//! Offline model-card ancestry and explicit official precision upgrades.
use crate::fidelity_dataset as dataset;
use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::io::Read;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy)]
pub struct Publication {
    pub root: &'static str,
    pub siblings: &'static [&'static str],
    pub revision: &'static str,
    pub config: &'static str,
}

// root_checkpoint.id in the pinned manifests is the logit root; checkpoint is
// only the text-generation source. No third-party or suffix-derived aliases.
pub const PUBLICATIONS: &[Publication] = &[
    Publication { root: "zai-org/GLM-5.3-BF16", siblings: &["zai-org/GLM-5.3", "zai-org/GLM-5.3-BF16"], revision: dataset::GLM_REVISION, config: dataset::GLM_CONFIG },
    Publication { root: "zai-org/GLM-5.3-Flash-BF16", siblings: &["zai-org/GLM-5.3-Flash", "zai-org/GLM-5.3-Flash-BF16"], revision: dataset::GLMF_REVISION, config: dataset::GLMF_CONFIG },
    Publication { root: "Qwen/Qwen3.8-Flash-Next", siblings: &["Qwen/Qwen3.8-Flash-Next", "Qwen/Qwen3.8-Flash-Next-FP8"], revision: dataset::QWEN_REVISION, config: dataset::QWEN_CONFIG },
    Publication { root: "Qwen/Qwen3.5-9B", siblings: &["Qwen/Qwen3.5-9B"], revision: dataset::QWEN35_9B_REVISION, config: dataset::QWEN35_9B_CONFIG },
    Publication { root: "Qwen/Qwen3.8-27B", siblings: &["Qwen/Qwen3.8-27B", "Qwen/Qwen3.8-27B-FP8"], revision: dataset::QWEN38_27B_REVISION, config: dataset::QWEN38_27B_CONFIG },
    Publication { root: dataset::QWEN4_MOE_ROOT, siblings: &[dataset::QWEN4_MOE_ROOT, "Qwen/Qwen4-35B-A3B-FP8"], revision: dataset::QWEN4_MOE_REVISION, config: dataset::QWEN4_MOE_CONFIG },
    Publication { root: "moonshotai/Kimi-K3", siblings: &["moonshotai/Kimi-K3"], revision: dataset::KIMI_K3_REVISION, config: dataset::KIMI_K3_CONFIG },
    Publication { root: "moonshotai/Kimi-K3.1-Pro", siblings: &["moonshotai/Kimi-K3.1-Pro"], revision: dataset::KIMI_K31_REVISION, config: dataset::KIMI_K31_CONFIG },
    Publication { root: "meta-models/Muse-Spark-Open-816B-A42B", siblings: &["meta-models/Muse-Spark-Open-816B-A42B"], revision: dataset::MUSE_SPARK_REVISION, config: dataset::MUSE_SPARK_CONFIG },
    Publication { root: dataset::MUSE_GLIMMER_ROOT, siblings: &[dataset::MUSE_GLIMMER_ROOT], revision: dataset::MUSE_GLIMMER_REVISION, config: dataset::MUSE_GLIMMER_CONFIG },
    // Official native NVFP4/MXFP8 release; MiniMax publishes no BF16 master.
    Publication { root: "MiniMaxAI/MiniMax-M3.1-Flash", siblings: &["MiniMaxAI/MiniMax-M3.1-Flash"], revision: dataset::MINIMAX_M3_REVISION, config: dataset::MINIMAX_M3_CONFIG },
    Publication { root: dataset::HY4_ROOT, siblings: &[dataset::HY4_ROOT], revision: dataset::HY4_REVISION, config: dataset::HY4_CONFIG },
    Publication { root: dataset::HY41_FLASH_ROOT, siblings: &[dataset::HY41_FLASH_ROOT], revision: dataset::HY41_FLASH_REVISION, config: dataset::HY41_FLASH_CONFIG },
    Publication { root: "tencent/Hy4", siblings: &["tencent/Hy4", "tencent/Hy4-FP8"], revision: dataset::HY4_FULL_REVISION, config: dataset::HY4_FULL_CONFIG },
    Publication { root: dataset::ERNIE55_FLASH_ROOT, siblings: &[dataset::ERNIE55_FLASH_ROOT, "baidu/ERNIE-5.5-Flash-Preview-FP8", "baidu/ERNIE-5.5-Flash-Preview"], revision: dataset::ERNIE55_FLASH_REVISION, config: dataset::ERNIE55_FLASH_CONFIG },
    Publication { root: dataset::ERGO_ROOT, siblings: &[dataset::ERGO_ROOT, "Amazon-FMR/Ergo"], revision: dataset::ERGO_REVISION, config: dataset::ERGO_CONFIG },
    Publication { root: dataset::LING33_ROOT, siblings: &[dataset::LING33_ROOT], revision: dataset::LING33_REVISION, config: dataset::LING33_CONFIG },
    Publication { root: dataset::INKLING2_MINI_ROOT, siblings: &[dataset::INKLING2_MINI_ROOT], revision: dataset::INKLING2_MINI_REVISION, config: dataset::INKLING2_MINI_CONFIG },
    Publication { root: "thinkingmachines/Inkling-2-Small-MXFP8", siblings: &["thinkingmachines/Inkling-2-Small-MXFP8", "thinkingmachines/Inkling-2-Small"], revision: dataset::INKLING2_REVISION, config: dataset::INKLING2_CONFIG },
    Publication { root: dataset::NEMOCHONK_ROOT, siblings: &[dataset::NEMOCHONK_ROOT], revision: dataset::NEMOCHONK_REVISION, config: dataset::NEMOCHONK_CONFIG },
    Publication { root: dataset::NEMOCHONK_NANO_ROOT, siblings: &[dataset::NEMOCHONK_NANO_ROOT], revision: dataset::NEMOCHONK_NANO_REVISION, config: dataset::NEMOCHONK_NANO_CONFIG },
    Publication { root: dataset::GLM54_ROOT, siblings: &[dataset::GLM54_ROOT, "zai-org/GLM-5.4"], revision: dataset::GLM54_REVISION, config: dataset::GLM54_CONFIG },
    // Official FP8 block-128 release; Mistral publishes no BF16 master.
    Publication { root: "mistralai/Mistral-Large-4-1T-A52B", siblings: &["mistralai/Mistral-Large-4-1T-A52B"], revision: dataset::MISTRAL_LARGE4_REVISION, config: dataset::MISTRAL_LARGE4_CONFIG },
    Publication { root: "stepfun-ai/Step-5-Preview-BF16", siblings: &["stepfun-ai/Step-5-Preview-BF16", "stepfun-ai/Step-5-Preview", "stepfun-ai/Step-5-Preview-NVFP4"], revision: dataset::STEP5_REVISION, config: dataset::STEP5_CONFIG },
    Publication { root: "deepseek-ai/DeepSeek-V4.1-Flash", siblings: &["deepseek-ai/DeepSeek-V4.1-Flash"], revision: dataset::REVISION, config: dataset::CONFIG },
    Publication { root: "deepseek-ai/DeepSeek-V4.1-Flash-1017", siblings: &["deepseek-ai/DeepSeek-V4.1-Flash-1017"], revision: dataset::V41_1017_REVISION, config: dataset::V41_1017_CONFIG },
    Publication { root: "deepseek-ai/DeepSeek-V4.1-Flash-1214", siblings: &["deepseek-ai/DeepSeek-V4.1-Flash-1214"], revision: dataset::V41_1214_REVISION, config: dataset::V41_1214_CONFIG },
    Publication { root: "deepseek-ai/DeepSeek-V4-Flash-0731", siblings: &["deepseek-ai/DeepSeek-V4-Flash-0731"], revision: dataset::V4FLASH_REVISION, config: dataset::V4FLASH_CONFIG },
    Publication { root: "deepseek-ai/DeepSeek-V4-Pro-0813", siblings: &["deepseek-ai/DeepSeek-V4-Pro-0813"], revision: dataset::V4PRO_REVISION, config: dataset::V4PRO_CONFIG },
    Publication { root: "XiaomiMiMo/MiMo-V2.6-Flash-MOPD", siblings: &["XiaomiMiMo/MiMo-V2.6-Flash-MOPD"], revision: dataset::FLASH_REVISION, config: dataset::FLASH_CONFIG },
    Publication { root: "XiaomiMiMo/MiMo-V2.6-Pro-MOPD", siblings: &["XiaomiMiMo/MiMo-V2.6-Pro-MOPD"], revision: dataset::MIMO_PRO_REVISION, config: dataset::MIMO_PRO_CONFIG },
];

/// Official precision identities can exist before their datasets are published
/// (unpublished roots deliberately have no PUBLICATIONS row).
/// An instruct root's pretraining ancestry is not a precision upgrade.
pub const OFFICIAL_ROOTS: &[(&str, &[&str])] = &[
    ("stepfun-ai/Step-5-Preview-BF16", &["stepfun-ai/Step-5-Preview-BF16", "stepfun-ai/Step-5-Preview", "stepfun-ai/Step-5-Preview-NVFP4"]),
    ("Qwen/Qwen3.5-9B", &["Qwen/Qwen3.5-9B"]),
    (dataset::QWEN4_MOE_ROOT, &[dataset::QWEN4_MOE_ROOT, "Qwen/Qwen4-35B-A3B-FP8"]),
    ("Qwen/Qwen3.8-27B", &["Qwen/Qwen3.8-27B", "Qwen/Qwen3.8-27B-FP8"]),
    ("meta-models/Muse-Spark-Open-816B-A42B", &["meta-models/Muse-Spark-Open-816B-A42B"]),
    (dataset::MUSE_GLIMMER_ROOT, &[dataset::MUSE_GLIMMER_ROOT]),
    (dataset::NEMOCHONK_ROOT, &[dataset::NEMOCHONK_ROOT]),
    (dataset::NEMOCHONK_NANO_ROOT, &[dataset::NEMOCHONK_NANO_ROOT]),
    ("mistralai/Mistral-Large-4-1T-A52B", &["mistralai/Mistral-Large-4-1T-A52B"]),
    ("MiniMaxAI/MiniMax-M3.1-Flash", &["MiniMaxAI/MiniMax-M3.1-Flash"]),
    ("moonshotai/Kimi-K3.1-Pro", &["moonshotai/Kimi-K3.1-Pro"]),
    (dataset::HY4_ROOT, &[dataset::HY4_ROOT]),
    (dataset::HY41_FLASH_ROOT, &[dataset::HY41_FLASH_ROOT]),
    ("tencent/Hy4", &["tencent/Hy4", "tencent/Hy4-FP8"]),
    (dataset::ERNIE55_FLASH_ROOT, &[dataset::ERNIE55_FLASH_ROOT, "baidu/ERNIE-5.5-Flash-Preview-FP8", "baidu/ERNIE-5.5-Flash-Preview"]),
    (dataset::ERGO_ROOT, &[dataset::ERGO_ROOT, "Amazon-FMR/Ergo"]),
    (dataset::LING33_ROOT, &[dataset::LING33_ROOT]),
    (dataset::GLM54_ROOT, &[dataset::GLM54_ROOT, "zai-org/GLM-5.4"]),
    (dataset::INKLING2_MINI_ROOT, &[dataset::INKLING2_MINI_ROOT]),
    ("thinkingmachines/Inkling-2-Small-MXFP8", &["thinkingmachines/Inkling-2-Small-MXFP8", "thinkingmachines/Inkling-2-Small"]),
];

/// Whether a FITQ manifest's `required_features` leave what the fidelity tools read of it, the kinds and codes of the experts
/// and the core, as it is. Whether the engine runs the package is its own check.
pub(crate) fn known_fitq_features(features: &serde_json::Value) -> bool {
    use cuteafd_loader_io::formats::fitq2::{BLOCK_FLOAT_FEATURE, RAGGED_FEATURE};
    features.as_array().is_some_and(|features| {
        features.iter().enumerate().all(|(i, feature)| {
            (feature == BLOCK_FLOAT_FEATURE || feature == RAGGED_FEATURE)
                && !features[..i].contains(feature)
        })
    })
}

pub fn official_root(model: &str) -> Option<&'static str> {
    OFFICIAL_ROOTS.iter().find(|(_, siblings)| siblings.contains(&model)).map(|(root, _)| *root)
        .or_else(|| official(model).map(|p| p.root))
}

pub fn official(model: &str) -> Option<&'static Publication> {
    PUBLICATIONS.iter().find(|p| p.siblings.contains(&model))
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Resolution {
    pub reference_match: String,
    pub reference_root: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text_checkpoint: Option<String>,
    pub resolved_chain: Vec<Vec<String>>,
    pub revision: String,
    pub config: String,
}
impl Resolution {
    fn new(how: &str, p: &Publication, chains: Vec<Vec<String>>) -> Self {
        Self { reference_match: how.into(), reference_root: p.root.into(), text_checkpoint: None,
            resolved_chain: chains, revision: p.revision.into(), config: p.config.into() }
    }
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Parents { One(String), Many(Vec<String>) }
#[derive(Deserialize)]
struct Card {
    base_model: Option<Parents>,
    base_model_relation: Option<String>,
}
fn card(snapshot: &Path) -> Result<Option<Card>> {
    let Ok(file) = std::fs::File::open(snapshot.join("README.md")) else { return Ok(None); };
    let mut text = String::new();
    if file.take(1024 * 1024 + 1).read_to_string(&mut text).is_err() { return Ok(None); }
    ensure!(text.len() <= 1024 * 1024, "model card exceeds 1 MiB");
    let mut lines = text.lines();
    if lines.next() != Some("---") { return Ok(None); }
    let mut yaml = String::new();
    for line in lines {
        if line == "---" {
            return serde_yaml::from_str(&yaml).context("malformed model-card YAML").map(Some);
        }
        yaml.push_str(line); yaml.push('\n');
    }
    bail!("malformed model-card YAML: missing closing front-matter delimiter")
}

pub(crate) struct ModelCard {
    pub parents: Vec<String>,
    pub relation: Option<String>,
}

pub(crate) fn read_card(snapshot: &Path) -> Result<Option<ModelCard>> {
    Ok(card(snapshot)?.map(|c| ModelCard {
        parents: match c.base_model {
            Some(Parents::One(p)) => vec![p],
            Some(Parents::Many(p)) => p,
            None => Vec::new(),
        },
        relation: c.base_model_relation,
    }))
}

fn repo_parts(model: &str) -> Option<(&str, &str)> {
    let (org, name) = model.split_once('/')?;
    let valid = |s: &str| !s.is_empty() && s != "." && s != ".."
        && s.bytes().all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b));
    (valid(org) && valid(name)).then_some((org, name))
}

/// Never fetch cards. Prefer the local main ref; an unambiguous lone snapshot
/// also works for revision-only caches. Ambiguous unpinned revisions fail closed.
pub fn local_snapshot(hub: &Path, model: &str) -> Option<PathBuf> {
    let (org, name) = repo_parts(model)?;
    let repo = hub.join(format!("models--{org}--{name}"));
    if let Ok(revision) = std::fs::read_to_string(repo.join("refs/main")) {
        let revision = revision.trim();
        if !revision.is_empty() && revision.bytes().all(|b| b.is_ascii_hexdigit()) {
            let path = repo.join("snapshots").join(revision);
            if path.is_dir() { return Some(path); }
        }
    }
    let mut paths: Vec<_> = std::fs::read_dir(repo.join("snapshots")).ok()?
        .filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.is_dir()).collect();
    (paths.len() == 1).then(|| paths.remove(0))
}

fn served_snapshot(hub: &Path, model: &str, snapshot: Option<&Path>) -> Option<PathBuf> {
    let Some(snapshot) = snapshot else { return local_snapshot(hub, model); };
    if snapshot.is_dir() { return Some(snapshot.into()); }
    // A remote/container path may differ from the client's mount. Only remap
    // the exact served revision, never substitute the cache's current main.
    if snapshot.parent().and_then(Path::file_name).is_some_and(|name| name == "snapshots") {
        if let Some((org, name)) = repo_parts(model) {
            if let Some(revision) = snapshot.file_name() {
                let local = hub.join(format!("models--{org}--{name}")).join("snapshots").join(revision);
                if local.is_dir() { return Some(local); }
            }
        }
    }
    Some(snapshot.into())
}

pub(crate) fn check_kind(snapshot: &Path) -> Result<()> {
    use cuteafd_loader_placement::{plan::checkpoint::read_json, plan::checkpoint::Checkpoint};
    use cuteafd_loader_plan::plan::family;
    let path = snapshot.join("config.json");
    if !path.exists() { return Ok(()); }
    let checkpoint = Checkpoint { view: None, snapshot: snapshot.into(), config: read_json(&path)?,
        quantize_config: None, weight_map: Default::default(), tensors: Vec::new(), missing_shards: Vec::new(), shard_bytes: 0 };
    ensure!(!cuteafd_loader::plan::family_registry::registry().iter().any(|f| matches!(f.id(), "dflash2" | "dspark") && f.detect(&checkpoint)),
        "drafter checkpoint");
    Ok(())
}

fn walk(model: &str, snapshot: Option<&Path>, hub: &Path, depth: usize,
    visited: &mut BTreeSet<String>) -> Result<(&'static Publication, Vec<Vec<String>>)> {
    ensure!(depth <= 4, "base_model depth cap of 4 exceeded at {model}");
    ensure!(visited.insert(model.into()), "base_model cycle at {model}");
    let local = served_snapshot(hub, model, snapshot);
    let card = if let Some(path) = &local { check_kind(path)?; card(path)? } else { None };
    // A pinned official scoring root terminates ancestry, whether served
    // directly or reached through a quant's parent card. Its own pretraining
    // relation is not the quant's relation to that root.
    if official_root(model) == Some(model) {
        let p = official(model).with_context(|| format!("no published fidelity dataset for official root {model}"))?;
        visited.remove(model);
        return Ok((p, vec![vec![model.into()]]));
    }
    if let Some(relation) = card.as_ref().and_then(|c| c.base_model_relation.as_deref()) {
        ensure!(!matches!(relation, "adapter" | "finetune"), "{relation} relation for {model}");
        ensure!(matches!(relation, "quantized" | "merge"), "unsupported base_model relation {relation} for {model}");
    }
    if let Some(root) = official_root(model) {
        if official(root).is_none() {
            bail!("no published fidelity dataset for official root {root}");
        }
    }
    if let Some(p) = official(model).filter(|_| card.as_ref().is_none_or(|c| c.base_model.is_none())) {
        visited.remove(model);
        let mut chain = vec![model.into()];
        if model != p.root { chain.push(p.root.into()); }
        return Ok((p, vec![chain]));
    }
    let Some(parents) = card.and_then(|c| c.base_model) else {
        bail!("base_model {model} has no pinned publication or local parent card");
    };
    let parents = match parents { Parents::One(p) => vec![p], Parents::Many(p) => p };
    ensure!(!parents.is_empty(), "empty base_model list for {model}");
    let mut publication: Option<&Publication> = None;
    let mut chains = Vec::new();
    for parent in parents {
        ensure!(repo_parts(&parent).is_some(), "invalid base_model repo id {parent}");
        let (p, ancestry) = walk(&parent, None, hub, depth + 1, visited)?;
        ensure!(publication.is_none_or(|previous| previous.root == p.root), "disagreeing base_model parents for {model}");
        publication = Some(p);
        for mut chain in ancestry { chain.insert(0, model.into()); chains.push(chain); }
    }
    let publication = publication.unwrap();
    if let Some((revision, config)) = dataset::named_publication(model) {
        ensure!(revision == publication.revision && config == publication.config,
            "base_model and name match disagree for {model}: {} vs {config}", publication.config);
    }
    visited.remove(model);
    Ok((publication, chains))
}

pub fn resolve_in(model: &str, snapshot: Option<&Path>, hub: &Path) -> Result<Resolution> {
    let local = served_snapshot(hub, model, snapshot);
    if let Some(path) = &local {
        ensure!(path.is_dir(), "base_model unknown for {model}: served snapshot {} is not available locally", path.display());
        check_kind(path)?;
    }
    let card = local.as_deref().map(card).transpose()?.flatten();
    // Explicit scoring roots terminate even when their card names a Base parent.
    if official_root(model) == Some(model) {
        let publication = official(model).with_context(|| format!("no published fidelity dataset for official root {model}"))?;
        return Ok(Resolution::new("name", publication, vec![vec![model.into()]]));
    }
    if let Some(root) = official_root(model) {
        ensure!(official(root).is_some(), "no published fidelity dataset for official root {root}");
    }
    // A malformed/present ancestry must not silently fall back to a name.
    if card.as_ref().is_some_and(|c| c.base_model.is_some() || c.base_model_relation.is_some()) {
        let (p, chains) = walk(model, local.as_deref(), hub, 0, &mut BTreeSet::new())?;
        return Ok(Resolution::new("base_model", p, chains));
    }
    let publication = official(model).or_else(|| {
        let (revision, config) = dataset::named_publication(model)?;
        PUBLICATIONS.iter().find(|p| p.revision == revision && p.config == config)
    }).with_context(|| format!("no verified published fidelity config for {model}; missing base_model card"))?;
    let chain = if model == publication.root { vec![model.into()] } else { vec![model.into(), publication.root.into()] };
    Ok(Resolution::new("name", publication, vec![chain]))
}

/// This host's Hugging Face hub cache: `HF_HUB_CACHE`, else `HF_HOME/hub`,
/// else `~/.cache/huggingface/hub`.
pub fn hub() -> PathBuf {
    std::env::var_os("HF_HUB_CACHE").map(PathBuf::from).unwrap_or_else(|| {
        std::env::var_os("HF_HOME").map(PathBuf::from).unwrap_or_else(||
            PathBuf::from(std::env::var_os("HOME").unwrap_or_default()).join(".cache/huggingface")).join("hub")
    })
}

/// The local snapshot a served checkpoint path resolves to: a path that exists
/// as given, else the same revision in this host's hub (a container path
/// differs from the client's mount).
pub fn served_snapshot_path(model: &str, snapshot: Option<&Path>) -> Option<PathBuf> {
    served_snapshot(&hub(), model, snapshot)
}

pub fn resolve(model: &str, snapshot: Option<&Path>) -> Result<Resolution> {
    resolve_in(model, snapshot, &hub())
}

/// `model` and every `base_model` ancestor its local model cards name, nearest
/// first (the same offline upward walk the fidelity mapping uses; a missing or
/// malformed card ends that branch). Depth-capped and cycle-free.
pub fn lineage_in(model: &str, snapshot: Option<&Path>, hub: &Path) -> Vec<String> {
    let mut seen = vec![model.to_owned()];
    let mut frontier = vec![(model.to_owned(), served_snapshot(hub, model, snapshot), 0usize)];
    while let Some((_, path, depth)) = frontier.pop() {
        if depth >= 4 { continue; }
        let Some(parents) = path.as_deref().and_then(|p| card(p).ok().flatten()).and_then(|c| c.base_model) else { continue };
        for parent in match parents { Parents::One(p) => vec![p], Parents::Many(p) => p } {
            if repo_parts(&parent).is_none() || seen.contains(&parent) { continue; }
            seen.push(parent.clone());
            let local = local_snapshot(hub, &parent);
            frontier.push((parent, local, depth + 1));
        }
    }
    seen
}

/// [`lineage_in`] against this host's hub cache.
pub fn lineage(model: &str, snapshot: Option<&Path>) -> Vec<String> {
    lineage_in(model, snapshot, &hub())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn snapshot(hub: &Path, model: &str, yaml: Option<&str>, config: serde_json::Value) -> PathBuf {
        let repo = hub.join(format!("models--{}", model.replace('/', "--")));
        let path = repo.join("snapshots/abcdef");
        std::fs::create_dir_all(&path).unwrap();
        std::fs::create_dir_all(repo.join("refs")).unwrap();
        std::fs::write(repo.join("refs/main"), "abcdef").unwrap();
        std::fs::write(path.join("config.json"), config.to_string()).unwrap();
        if let Some(yaml) = yaml {
            std::fs::write(path.join("README.md"), format!("---\n{yaml}\n---\n# Model\n")).unwrap();
        }
        path
    }
    fn add(hub: &Path, model: &str, yaml: &str) -> PathBuf {
        snapshot(hub, model, Some(yaml), json!({"architectures":["GlmMoeDsaForCausalLM"]}))
    }

    #[test]
    fn ergo_pinned_publication_maps_only_official_siblings() {
        let tmp = tempfile::tempdir().unwrap();
        for model in [dataset::ERGO_ROOT, "Amazon-FMR/Ergo"] {
            let selection = resolve_in(model, None, tmp.path()).unwrap();
            assert_eq!(selection.reference_root, dataset::ERGO_ROOT);
            assert_eq!(selection.revision, dataset::ERGO_REVISION);
            assert_eq!(selection.config, dataset::ERGO_CONFIG);
            assert_eq!(dataset::named_publication(model), Some((dataset::ERGO_REVISION, dataset::ERGO_CONFIG)));
            assert!(dataset::same_base_checkpoint(dataset::ERGO_ROOT, model));
        }
        // A third-party name is not sufficient; the published MC's actual
        // quantized base_model card must establish ancestry when it exists.
        assert!(resolve_in("wrldsuksgo2mars/Ergo-EXL3-K4-MC", None, tmp.path()).is_err());
        assert!(resolve_in("someone/Ergo-MXFP4", None, tmp.path()).is_err());
    }

    #[test]
    fn ling33_official_root_and_fitq2_resolve_to_published_f32_reference() {
        let tmp = tempfile::tempdir().unwrap();
        let root = dataset::LING33_ROOT;
        let quant = "wrldsuksgo2mars/Ling-3.3-flash-FITQ2-4bpw";
        snapshot(tmp.path(), quant, Some(&format!("base_model: {root}\nbase_model_relation: quantized")),
            json!({"model_type":"bailing_moe_v3_vl","quantization_config":{"quant_method":"fitq","version":"2.0.3"}}));
        assert_eq!(official_root(root), Some(root));
        assert_eq!(official_root(quant), None);
        assert_eq!(official_root("inclusionAI/Ling-3.2-flash"), None);
        assert_eq!(lineage_in(quant, None, tmp.path()), [quant, root]);
        for (id, how) in [(root, "name"), (quant, "base_model")] {
            let resolved = resolve_in(id, None, tmp.path()).unwrap();
            assert_eq!(resolved.reference_match, how);
            assert_eq!((resolved.reference_root.as_str(), resolved.revision.as_str(), resolved.config.as_str()),
                (root, dataset::LING33_REVISION, dataset::LING33_CONFIG));
        }
        assert!(resolve_in("someone/Ling-3.3-flash-FITQ2-4bpw", None, tmp.path()).is_err());
        assert!(resolve_in("inclusionAI/Ling-3.2-flash", None, tmp.path()).is_err());
        let drafter = snapshot(tmp.path(), "inclusionAI/Ling-3.3-flash-dspark",
            Some(&format!("base_model: {root}")),
            json!({"architectures":["DSparkDraftModel"]}));
        assert!(resolve_in("inclusionAI/Ling-3.3-flash-dspark", Some(&drafter), tmp.path())
            .unwrap_err().to_string().contains("drafter checkpoint"));
    }

    #[test]
    #[ignore = "CPU only: requires actual pinned MXFP4 snapshot and sealed BF16 reference"]
    fn prepared_ergo_mxfp4_resolves_actual_bf16_reference() {
        let snapshot = PathBuf::from(std::env::var_os("CUTEAFD_ERGO_MXFP4_SNAPSHOT").unwrap());
        let root = PathBuf::from(std::env::var_os("CUTEAFD_ERGO_REFERENCE_CONFIG").unwrap());
        assert_eq!(snapshot.file_name().unwrap(), "746d7568105afa62f08e88f7632cef007897e1be");
        assert_eq!(snapshot.parent().unwrap().parent().unwrap().file_name().unwrap(), "models--Amazon-FMR--Ergo");
        let hub = snapshot.parent().unwrap().parent().unwrap().parent().unwrap();
        let selection = resolve_in("Amazon-FMR/Ergo", Some(&snapshot), hub).unwrap();
        assert_eq!(selection.reference_match, "base_model");
        assert_eq!(selection.reference_root, dataset::ERGO_ROOT);
        assert_eq!((selection.revision.as_str(), selection.config.as_str()), (dataset::ERGO_REVISION, dataset::ERGO_CONFIG));
        assert_eq!(selection.resolved_chain, vec![vec!["Amazon-FMR/Ergo".to_owned(), dataset::ERGO_ROOT.to_owned()]]);
        let manifest = serde_json::from_slice(&std::fs::read(root.join("manifest.json")).unwrap()).unwrap();
        let reference = dataset::load(&root, &manifest).unwrap();
        assert_eq!(reference.checkpoint, dataset::ERGO_ROOT);
        assert_eq!(reference.windows.len(), 64);
        assert_eq!(reference.windows.iter().map(|w| w.positions.len()).sum::<usize>(), 32768);
        assert_eq!(reference.windows.iter().map(|w| w.positions.iter().filter(|p| w.roles[p.pos] == "gen").count()).sum::<usize>(), 21695);
        let precision = crate::fidelity_precision::resolve("Amazon-FMR/Ergo", Some(&snapshot), &json!([]), dataset::ERGO_ROOT, Some(&selection)).unwrap();
        assert_eq!((precision.expert_bpw, precision.format.as_str()), (4.0, "mxfp4"));
        assert!(!precision.reference_root_format);
    }

    #[test]
    fn lowercase_quant_walks_its_published_bf16_parent() {
        let tmp = tempfile::tempdir().unwrap();
        let model = "kindlingai/glm-5.3-exl3-k2-k3-k4";
        let quant = add(tmp.path(), model, "base_model: zai-org/GLM-5.3-BF16\nbase_model_relation: quantized");
        let result = resolve_in(model, Some(&quant), tmp.path()).unwrap();
        assert_eq!(result.reference_root, "zai-org/GLM-5.3-BF16");
        assert_eq!(result.resolved_chain, vec![vec![model.to_string(), "zai-org/GLM-5.3-BF16".to_string()]]);
    }

    #[test]
    fn scoring_root_does_not_follow_pretraining_base() {
        let tmp = tempfile::tempdir().unwrap();
        let root = "Qwen/Qwen3.8-Flash-Next";
        add(tmp.path(), root, "base_model: Qwen/Qwen3.8-Flash-Next-Base");
        let result = resolve_in(root, None, tmp.path()).unwrap();
        assert_eq!(result.reference_root, root);
        assert_eq!(result.resolved_chain, vec![vec![root.to_string()]]);
        add(tmp.path(), "Qwen/Qwen3.5-9B", "base_model: Qwen/Qwen3.5-9B-Base");
        let r = resolve_in("Qwen/Qwen3.5-9B", None, tmp.path()).unwrap();
        assert_eq!(r.reference_root, "Qwen/Qwen3.5-9B");
        assert_eq!(r.config, dataset::QWEN35_9B_CONFIG);
        assert_eq!(r.revision, dataset::QWEN35_9B_REVISION);
        assert_eq!(r.resolved_chain, vec![vec!["Qwen/Qwen3.5-9B".to_string()]]);
        let r = resolve_in("Qwen/Qwen3.8-27B-FP8", None, tmp.path()).unwrap();
        assert_eq!((r.reference_root.as_str(), r.config.as_str()), ("Qwen/Qwen3.8-27B", dataset::QWEN38_27B_CONFIG));
        for (root, siblings) in OFFICIAL_ROOTS {
            if let Some(p) = official(root) {
                assert_eq!((p.root, p.siblings), (*root, *siblings));
            }
            for sibling in *siblings { assert_eq!(official_root(sibling), Some(*root)); }
        }
        assert_eq!(official_root("Qwen/Qwen3.8-27B-FP8"), Some("Qwen/Qwen3.8-27B"));
        assert_eq!(official_root("Qwen/Qwen3.5-9B-FP8"), None);
    }

    #[test]
    fn qwen4_moe_root_and_fp8_resolve_to_certified_bf16_publication() {
        let tmp = tempfile::tempdir().unwrap();
        for model in [dataset::QWEN4_MOE_ROOT, "Qwen/Qwen4-35B-A3B-FP8"] {
            assert_eq!(official_root(model), Some(dataset::QWEN4_MOE_ROOT));
            let published = official(model).unwrap();
            assert_eq!((published.root,published.revision,published.config),
                (dataset::QWEN4_MOE_ROOT,dataset::QWEN4_MOE_REVISION,dataset::QWEN4_MOE_CONFIG));
            let resolved = resolve_in(model,None,tmp.path()).unwrap();
            assert_eq!((resolved.reference_root.as_str(),resolved.revision.as_str(),resolved.config.as_str()),
                (dataset::QWEN4_MOE_ROOT,dataset::QWEN4_MOE_REVISION,dataset::QWEN4_MOE_CONFIG));
        }
        assert!(official("Qwen/Qwen4-35B-A3B-FP8-speculator").is_none());
        assert!(resolve_in("Qwen/Qwen4-35B-A3B-FP8-speculator",None,tmp.path()).is_err());
    }

    #[test]
    fn kimi_root_and_card_quant_resolve_to_effort_matched_f32_reference() {
        let tmp = tempfile::tempdir().unwrap();
        let root = "moonshotai/Kimi-K3";
        add(tmp.path(), root, "base_model: moonshotai/Kimi-K3-Base");
        let official = resolve_in(root, None, tmp.path()).unwrap();
        assert_eq!(official.reference_root, root);
        assert_eq!((official.revision.as_str(), official.config.as_str()),
            (dataset::KIMI_K3_REVISION, dataset::KIMI_K3_CONFIG));
        assert_eq!(official.resolved_chain, vec![vec![root.to_string()]]);
        let quant = add(tmp.path(), "test/kimi-quant", "base_model: moonshotai/Kimi-K3\nbase_model_relation: quantized");
        let r = resolve_in("test/kimi-quant", Some(&quant), tmp.path()).unwrap();
        assert_eq!(r.reference_match, "base_model");
        assert_eq!((r.reference_root.as_str(), r.revision.as_str(), r.config.as_str()),
            (root, dataset::KIMI_K3_REVISION, dataset::KIMI_K3_CONFIG));
        assert_eq!(r.resolved_chain, vec![vec!["test/kimi-quant".to_string(), root.to_string()]]);
        assert!(resolve_in("someone/Kimi-K3-NVFP4", None, tmp.path()).is_err());
    }

    #[test]
    fn kimi_k31_root_and_quant_resolve_independently_of_kimi_k3() {
        let root = "moonshotai/Kimi-K3.1-Pro";
        assert_eq!(official_root(root), Some(root));
        let tmp = tempfile::tempdir().unwrap();
        add(tmp.path(), root, "base_model: moonshotai/Kimi-K3");
        let reference = resolve_in(root, None, tmp.path()).unwrap();
        assert_eq!((reference.reference_root.as_str(), reference.revision.as_str(), reference.config.as_str()),
            (root, dataset::KIMI_K31_REVISION, dataset::KIMI_K31_CONFIG));
        assert_eq!(reference.resolved_chain, vec![vec![root.to_string()]]);
        let quant = add(tmp.path(), "test/kimi-k31-quant", "base_model: moonshotai/Kimi-K3.1-Pro\nbase_model_relation: quantized");
        let reference = resolve_in("test/kimi-k31-quant", Some(&quant), tmp.path()).unwrap();
        assert_eq!(reference.reference_match, "base_model");
        assert_eq!((reference.reference_root.as_str(), reference.revision.as_str(), reference.config.as_str()),
            (root, dataset::KIMI_K31_REVISION, dataset::KIMI_K31_CONFIG));
        assert_eq!(reference.resolved_chain, vec![vec!["test/kimi-k31-quant".to_string(), root.to_string()]]);
        assert!(resolve_in("someone/Kimi-K3.1-Pro-EXL3", None, tmp.path()).is_err());
        assert_eq!(official("moonshotai/Kimi-K3").unwrap().config, dataset::KIMI_K3_CONFIG);
        assert_ne!(dataset::KIMI_K31_CONFIG, dataset::KIMI_K3_CONFIG);
    }

    #[test]
    fn muse_root_and_card_quant_resolve_to_bf16_root_reference() {
        let tmp = tempfile::tempdir().unwrap();
        let root = "meta-models/Muse-Spark-Open-816B-A42B";
        add(tmp.path(), root, "license: other");
        let official = resolve_in(root, None, tmp.path()).unwrap();
        assert_eq!(official.reference_root, root);
        assert_eq!((official.revision.as_str(), official.config.as_str()),
            (dataset::MUSE_SPARK_REVISION, dataset::MUSE_SPARK_CONFIG));
        let quant = add(tmp.path(), "test/muse-quant", "base_model: meta-models/Muse-Spark-Open-816B-A42B\nbase_model_relation: quantized");
        let r = resolve_in("test/muse-quant", Some(&quant), tmp.path()).unwrap();
        assert_eq!(r.reference_match, "base_model");
        assert_eq!((r.reference_root.as_str(), r.revision.as_str(), r.config.as_str()),
            (root, dataset::MUSE_SPARK_REVISION, dataset::MUSE_SPARK_CONFIG));
        assert!(resolve_in("someone/Muse-Spark-Open-816B-A42B-EXL3", None, tmp.path()).is_err());
    }

    #[test]
    fn muse_glimmer_bf16_and_fitq2_resolve_to_official_f32_reference() {
        let tmp = tempfile::tempdir().unwrap();
        let root = dataset::MUSE_GLIMMER_ROOT;
        let quant = "wrldsuksgo2mars/Muse-Glimmer-1.5-30B-FITQ2-K6";
        // Ancestry fields from the FITQ2-K6 model card at dddc184f6f81.
        snapshot(tmp.path(), quant, Some("base_model: meta-models/Muse-Glimmer-1.5-30B\nbase_model_relation: quantized"),
            json!({"model_type":"muse_glimmer","quantization_config":{"quant_method":"fitq","version":"2.0-dev"}}));
        assert_eq!(official_root(root), Some(root));
        assert_eq!(official_root(quant), None);
        assert!(!dataset::same_base_checkpoint("meta-models/Muse-Spark-Open-816B-A42B", root));
        assert_eq!(lineage_in(quant, None, tmp.path()), [quant, root]);
        for (id, how) in [(root, "name"), (quant, "base_model")] {
            let resolved = resolve_in(id, None, tmp.path()).unwrap();
            assert_eq!(resolved.reference_match, how);
            assert_eq!((resolved.reference_root.as_str(), resolved.revision.as_str(), resolved.config.as_str()),
                (root, dataset::MUSE_GLIMMER_REVISION, dataset::MUSE_GLIMMER_CONFIG));
        }
        assert!(resolve_in("someone/Muse-Glimmer-1.5-30B-FITQ2-K6", None, tmp.path()).is_err());
        let drafter = snapshot(tmp.path(), "meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant",
            Some("base_model: meta-models/Muse-Glimmer-1.5-30B"),
            json!({"architectures":["DFlash2DraftModel"]}));
        assert!(resolve_in("meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant", Some(&drafter), tmp.path())
            .unwrap_err().to_string().contains("drafter checkpoint"));
    }

    #[test]
    fn glm54_checkpoints_and_quants_resolve_to_the_bf16_reference() {
        let tmp = tempfile::tempdir().unwrap();
        for (quant, base) in [("someone/of-bf16", dataset::GLM54_ROOT), ("someone/of-the-release", "zai-org/GLM-5.4")] {
            snapshot(tmp.path(), quant, Some(&format!("base_model: {base}\nbase_model_relation: quantized")),
                json!({"quantization_config":{"quant_method":"fitq","version":"2.0"}}));
            for id in [base, quant] {
                let resolved = resolve_in(id, None, tmp.path()).unwrap();
                assert_eq!((resolved.reference_root.as_str(), resolved.revision.as_str(), resolved.config.as_str()),
                    (dataset::GLM54_ROOT, dataset::GLM54_REVISION, dataset::GLM54_CONFIG), "{id}");
            }
        }
        assert!(resolve_in("someone/GLM-5.4-FITQ2", None, tmp.path()).is_err());
    }

    #[test]
    fn nemochonk_flash_native_and_fitq2_resolve_to_official_reference() {
        let tmp = tempfile::tempdir().unwrap();
        let root = dataset::NEMOCHONK_ROOT;
        let quant = "wrldsuksgo2mars/NemoChonk-Flash-422B-A24B-Preview-FITQ2-2.75bpw";
        // Ancestry fields from the FITQ2 model card at 6a2e33b5684d.
        snapshot(tmp.path(), quant, Some("base_model: mistralai/NemoChonk-Flash-422B-A24B-Preview\nbase_model_relation: quantized"),
            json!({"quantization_config":{"quant_method":"fitq","version":"2.0-dev"}}));
        assert_eq!(official_root(root), Some(root));
        assert_eq!(official_root(quant), None);
        let nano = dataset::NEMOCHONK_NANO_ROOT;
        assert_eq!(official_root(nano), Some(nano));
        let resolved = resolve_in(nano, None, tmp.path()).unwrap();
        assert_eq!((resolved.reference_root.as_str(), resolved.revision.as_str(), resolved.config.as_str()),
            (nano, dataset::NEMOCHONK_NANO_REVISION, dataset::NEMOCHONK_NANO_CONFIG));
        assert_eq!(lineage_in(quant, None, tmp.path()), [quant, root]);
        for (id, how) in [(root, "name"), (quant, "base_model")] {
            let resolved = resolve_in(id, None, tmp.path()).unwrap();
            assert_eq!(resolved.reference_match, how);
            assert_eq!((resolved.reference_root.as_str(), resolved.revision.as_str(), resolved.config.as_str()),
                (root, dataset::NEMOCHONK_REVISION, dataset::NEMOCHONK_CONFIG));
        }
        assert!(resolve_in("someone/NemoChonk-Flash-422B-A24B-Preview-FITQ2", None, tmp.path()).is_err());
    }

    #[test]
    fn mistral_root_and_card_quant_resolve_to_official_fp8_reference() {
        let tmp = tempfile::tempdir().unwrap();
        let root = "mistralai/Mistral-Large-4-1T-A52B";
        add(tmp.path(), root, "license: other");
        let official = resolve_in(root, None, tmp.path()).unwrap();
        assert_eq!(official.reference_root, root);
        assert_eq!((official.revision.as_str(), official.config.as_str()),
            (dataset::MISTRAL_LARGE4_REVISION, dataset::MISTRAL_LARGE4_CONFIG));
        let quant = add(tmp.path(), "test/mistral-quant", "base_model: mistralai/Mistral-Large-4-1T-A52B\nbase_model_relation: quantized");
        let r = resolve_in("test/mistral-quant", Some(&quant), tmp.path()).unwrap();
        assert_eq!(r.reference_match, "base_model");
        assert_eq!((r.reference_root.as_str(), r.revision.as_str(), r.config.as_str()),
            (root, dataset::MISTRAL_LARGE4_REVISION, dataset::MISTRAL_LARGE4_CONFIG));
        assert!(resolve_in("someone/Mistral-Large-4-1T-A52B-EXL3", None, tmp.path()).is_err());
    }

    #[test]
    fn hy4_root_and_declared_quants_resolve_to_the_pinned_reference() {
        let tmp = tempfile::tempdir().unwrap();
        let root = "tencent/Hy4-flash";
        assert_eq!(official_root(root), Some(root));
        let quant = add(tmp.path(), "test/hy4-quant", "base_model: tencent/Hy4-flash\nbase_model_relation: quantized");
        for (model, snapshot, matched_by) in [(root, None, "name"),
            ("test/hy4-quant", Some(quant.as_path()), "base_model")] {
            let reference = resolve_in(model, snapshot, tmp.path()).unwrap();
            assert_eq!(reference.reference_match, matched_by);
            assert_eq!((reference.reference_root.as_str(), reference.revision.as_str(), reference.config.as_str()),
                (root, dataset::HY4_REVISION, dataset::HY4_CONFIG));
        }
        assert!(resolve_in("someone/Hy4-flash-unverified", None, tmp.path()).is_err());
    }

    #[test]
    fn hy41_flash_never_inherits_the_hy4_flash_reference() {
        let tmp = tempfile::tempdir().unwrap();
        let hub = tmp.path();
        let root = dataset::HY41_FLASH_ROOT;
        assert_eq!(official_root(root), Some(root));
        assert!(!dataset::same_base_checkpoint(dataset::HY4_ROOT, root));
        // Even a card naming the previous release must stop at the official root.
        let snapshot = add(hub, root, "base_model: tencent/Hy4-flash");
        let quant = add(hub, "test/hy41-quant", "base_model: tencent/Hy4.1-flash\nbase_model_relation: quantized");
        for (model, path) in [(root, snapshot), ("test/hy41-quant", quant)] {
            let resolved = resolve_in(model, Some(&path), hub).unwrap();
            assert_eq!((resolved.reference_root.as_str(), resolved.revision.as_str(), resolved.config.as_str()),
                (root, dataset::HY41_FLASH_REVISION, dataset::HY41_FLASH_CONFIG));
        }
    }

    #[test]
    fn hy4_full_official_root_maps_fp8_sibling() {
        let tmp = tempfile::tempdir().unwrap();
        let root = "tencent/Hy4";
        let sibling = "tencent/Hy4-FP8";
        for model in [root, sibling] {
            assert_eq!(official_root(model), Some(root));
            let reference = resolve_in(model, None, tmp.path()).unwrap();
            assert_eq!(reference.reference_match, "name");
            assert_eq!((reference.reference_root.as_str(), reference.revision.as_str(), reference.config.as_str()),
                (root, dataset::HY4_FULL_REVISION, dataset::HY4_FULL_CONFIG));
        }
        for (model, parent) in [("test/hy4-bf16-quant", root), ("test/hy4-fp8-quant", sibling)] {
            let quant = add(tmp.path(), model, &format!("base_model: {parent}\nbase_model_relation: quantized"));
            let reference = resolve_in(model, Some(&quant), tmp.path()).unwrap();
            assert_eq!(reference.reference_match, "base_model");
            assert_eq!((reference.reference_root.as_str(), reference.revision.as_str(), reference.config.as_str()),
                (root, dataset::HY4_FULL_REVISION, dataset::HY4_FULL_CONFIG));
            let mut chain = vec![model.to_string(), parent.to_string()];
            if parent != root { chain.push(root.to_string()); }
            assert_eq!(reference.resolved_chain, vec![chain]);
        }
        assert!(official_root("tencent/Hy4-unverified").is_none());
        assert!(resolve_in("someone/Hy4-unverified", None, tmp.path()).is_err());
    }

    #[test]
    fn ernie55_flash_official_root_maps_fp8_and_mxfp4_siblings() {
        let tmp = tempfile::tempdir().unwrap();
        let root = dataset::ERNIE55_FLASH_ROOT;
        let fp8 = "baidu/ERNIE-5.5-Flash-Preview-FP8";
        let mxfp4 = "baidu/ERNIE-5.5-Flash-Preview";
        for model in [root, fp8, mxfp4] {
            assert_eq!(official_root(model), Some(root));
            let reference = resolve_in(model, None, tmp.path()).unwrap();
            assert_eq!(reference.reference_match, "name");
            assert_eq!((reference.reference_root.as_str(), reference.revision.as_str(), reference.config.as_str()),
                (root, dataset::ERNIE55_FLASH_REVISION, dataset::ERNIE55_FLASH_CONFIG));
        }
        for (model, parent) in [("test/ernie55-bf16-quant", root), ("test/ernie55-fp8-quant", fp8), ("test/ernie55-mxfp4-quant", mxfp4)] {
            let quant = add(tmp.path(), model, &format!("base_model: {parent}\nbase_model_relation: quantized"));
            let reference = resolve_in(model, Some(&quant), tmp.path()).unwrap();
            assert_eq!(reference.reference_match, "base_model");
            assert_eq!((reference.reference_root.as_str(), reference.revision.as_str(), reference.config.as_str()),
                (root, dataset::ERNIE55_FLASH_REVISION, dataset::ERNIE55_FLASH_CONFIG));
            let mut chain = vec![model.to_string(), parent.to_string()];
            if parent != root { chain.push(root.to_string()); }
            assert_eq!(reference.resolved_chain, vec![chain]);
        }
        assert!(official_root("baidu/ERNIE-5.5-Flash-Preview-unverified").is_none());
        assert!(resolve_in("someone/ERNIE-5.5-Flash-Preview-unverified", None, tmp.path()).is_err());
    }

    #[test]
    fn ernie_published_quant_stops_at_official_instruct_root_before_finetune_parent() {
        // Pinned published card metadata, not inferred from model names:
        // MC 09ff8d43 README sha256 71cb1b8e... names the BF16 scoring root;
        // root 33a9925b README sha256 a214c8ec... names its pretraining base
        // with relation finetune. Both config.json files name the same
        // Ernie5_5_MoeForCausalLM kind.
        let tmp = tempfile::tempdir().unwrap();
        let hub = tmp.path();
        let root = dataset::ERNIE55_FLASH_ROOT;
        let model = "wrldsuksgo2mars/ERNIE-5.5-Flash-Preview-EXL3-K4-MC";
        let cfg = json!({"architectures":["Ernie5_5_MoeForCausalLM"], "model_type":"ernie5_5_moe"});
        let root_path = snapshot(hub, root,
            Some("base_model:\n- baidu/ERNIE-5.5-Flash-Base\nbase_model_relation: finetune"), cfg.clone());
        let quant = snapshot(hub, model, Some("base_model: baidu/ERNIE-5.5-Flash-Preview-BF16"), cfg.clone());
        let reference = resolve_in(model, Some(&quant), hub).unwrap();
        assert_eq!((reference.reference_match.as_str(), reference.reference_root.as_str(), reference.revision.as_str(), reference.config.as_str()),
            ("base_model", root, dataset::ERNIE55_FLASH_REVISION, dataset::ERNIE55_FLASH_CONFIG));
        assert_eq!(reference.resolved_chain, vec![vec![model.to_string(), root.to_string()]]);
        assert_eq!(resolve_in(root, Some(&root_path), hub).unwrap().resolved_chain, vec![vec![root.to_string()]]);

        // A non-root finetune still cannot claim the root's reference.
        let other = "test/ernie-finetune";
        let tuned = snapshot(hub, other,
            Some("base_model: baidu/ERNIE-5.5-Flash-Preview-BF16\nbase_model_relation: finetune"), cfg);
        assert!(resolve_in(other, Some(&tuned), hub).unwrap_err().to_string().contains("finetune relation"));
        // Even a published official root must have a valid local metadata
        // card; recursive lookup does not skip the existing kind/card check.
        std::fs::write(root_path.join("README.md"), "---\nbase_model: [\n---\n").unwrap();
        assert!(resolve_in(model, Some(&quant), hub).unwrap_err().to_string().contains("malformed model-card YAML"));
    }

    #[test]
    fn inkling2_mini_resolves_to_its_own_publication() {
        let tmp = tempfile::tempdir().unwrap();
        let root = dataset::INKLING2_MINI_ROOT;
        let reference = resolve_in(root, None, tmp.path()).unwrap();
        assert_eq!((reference.reference_root.as_str(), reference.revision.as_str(), reference.config.as_str()),
            (root, dataset::INKLING2_MINI_REVISION, dataset::INKLING2_MINI_CONFIG));
    }

    #[test]
    fn inkling2_official_siblings_and_declared_quants_resolve_to_mxfp8_root() {
        let tmp = tempfile::tempdir().unwrap();
        let root = "thinkingmachines/Inkling-2-Small-MXFP8";
        let sibling = "thinkingmachines/Inkling-2-Small";
        for model in [root, sibling] {
            assert_eq!(official_root(model), Some(root));
            let reference = resolve_in(model, None, tmp.path()).unwrap();
            assert_eq!((reference.reference_root.as_str(), reference.revision.as_str(), reference.config.as_str()),
                (root, dataset::INKLING2_REVISION, dataset::INKLING2_CONFIG));
        }
        for (model, parent) in [("test/inkling-mxfp8-quant", root), ("test/inkling-nvfp4-quant", sibling)] {
            let quant = add(tmp.path(), model, &format!("base_model: {parent}\nbase_model_relation: quantized"));
            let reference = resolve_in(model, Some(&quant), tmp.path()).unwrap();
            assert_eq!(reference.reference_match, "base_model");
            assert_eq!((reference.reference_root.as_str(), reference.revision.as_str(), reference.config.as_str()),
                (root, dataset::INKLING2_REVISION, dataset::INKLING2_CONFIG));
            let mut chain = vec![model.to_string(), parent.to_string()];
            if parent != root { chain.push(root.to_string()); }
            assert_eq!(reference.resolved_chain, vec![chain]);
        }
        assert!(resolve_in("someone/Inkling-2-Small-EXL3", None, tmp.path()).is_err());
        assert!(official_root("thinkingmachines/Inkling-2-Small-BF16").is_none());
    }

    #[test]
    fn minimax_root_and_card_quant_resolve_to_official_native_reference() {
        let tmp = tempfile::tempdir().unwrap();
        let root = "MiniMaxAI/MiniMax-M3.1-Flash";
        add(tmp.path(), root, "license: other");
        assert_eq!(official_root(root), Some(root));
        let official = resolve_in(root, None, tmp.path()).unwrap();
        assert_eq!(official.reference_root, root);
        assert_eq!((official.revision.as_str(), official.config.as_str()),
            (dataset::MINIMAX_M3_REVISION, dataset::MINIMAX_M3_CONFIG));
        let quant = add(tmp.path(), "test/minimax-quant", "base_model: MiniMaxAI/MiniMax-M3.1-Flash\nbase_model_relation: quantized");
        let r = resolve_in("test/minimax-quant", Some(&quant), tmp.path()).unwrap();
        assert_eq!(r.reference_match, "base_model");
        assert_eq!((r.reference_root.as_str(), r.revision.as_str(), r.config.as_str()),
            (root, dataset::MINIMAX_M3_REVISION, dataset::MINIMAX_M3_CONFIG));
        assert!(resolve_in("someone/MiniMax-M3.1-Flash-EXL3", None, tmp.path()).is_err());
        assert!(official_root("MiniMaxAI/MiniMax-M3.1-Flash-BF16").is_none());
    }

    #[test]
    fn v41_1017_and_its_quants_never_score_against_the_original() {
        let tmp = tempfile::tempdir().unwrap(); let hub = tmp.path();
        let root = "deepseek-ai/DeepSeek-V4.1-Flash-1017";
        assert_eq!(official_root(root), Some(root));
        assert_eq!(official(root).map(|p| (p.revision, p.config)), Some((dataset::V41_1017_REVISION, dataset::V41_1017_CONFIG)));
        let quant = add(hub, "org/V41-1017-EXL3", "base_model: deepseek-ai/DeepSeek-V4.1-Flash-1017\nbase_model_relation: quantized");
        assert_eq!(lineage_in("org/V41-1017-EXL3", Some(&quant), hub), ["org/V41-1017-EXL3", root]);
        assert_eq!(lineage_in("deepseek-ai/DeepSeek-V4.1-Flash", None, hub), ["deepseek-ai/DeepSeek-V4.1-Flash"]);
        for model in [root, "org/V41-1017-EXL3", "org/DeepSeek-V4.1-Flash-1017-NVFP4"] {
            let path = local_snapshot(hub, model);
            match (official(root), resolve_in(model, path.as_deref(), hub)) {
                (Some(p), Ok(r)) => assert_eq!((r.reference_root.as_str(), r.config.as_str()), (root, p.config), "{model}"),
                (None, result) => assert!(result.is_err(), "{model} must fail closed before 1017 is published"),
                (Some(_), Err(e)) => panic!("{model}: {e}"),
            }
        }
        // Card-less -FP8/-BF16 1017 names fail closed (never fall through to original V4.1),
        // while a valid 1017 card on such a name is accepted without name-mismatch conflict.
        for excluded in ["org/DeepSeek-V4.1-Flash-1017-FP8", "org/DeepSeek-V4.1-Flash-1017-BF16"] {
            assert!(resolve_in(excluded, None, hub).is_err(), "{excluded} must fail closed without a card");
        }
        let fp8_1017 = add(hub, "org/DeepSeek-V4.1-Flash-1017-FP8", "base_model: deepseek-ai/DeepSeek-V4.1-Flash-1017\nbase_model_relation: quantized");
        let resolved_fp8 = resolve_in("org/DeepSeek-V4.1-Flash-1017-FP8", Some(&fp8_1017), hub).unwrap();
        assert_eq!((resolved_fp8.reference_root.as_str(), resolved_fp8.config.as_str()), (root, dataset::V41_1017_CONFIG));
        let original = resolve_in("deepseek-ai/DeepSeek-V4.1-Flash", None, hub).unwrap();
        assert_eq!((original.reference_root.as_str(), original.config.as_str()), ("deepseek-ai/DeepSeek-V4.1-Flash", dataset::CONFIG));
    }

    #[test]
    fn v41_1214_and_its_quants_never_score_against_earlier_releases() {
        let tmp = tempfile::tempdir().unwrap(); let hub = tmp.path();
        let root = "deepseek-ai/DeepSeek-V4.1-Flash-1214";
        assert_eq!(official_root(root), Some(root));
        assert_eq!(official(root).map(|p| (p.revision, p.config)), Some((dataset::V41_1214_REVISION, dataset::V41_1214_CONFIG)));
        let quant = add(hub, "org/V41-1214-EXL3", "base_model: deepseek-ai/DeepSeek-V4.1-Flash-1214\nbase_model_relation: quantized");
        assert_eq!(lineage_in("org/V41-1214-EXL3", Some(&quant), hub), ["org/V41-1214-EXL3", root]);
        for model in [root, "org/V41-1214-EXL3", "org/DeepSeek-V4.1-Flash-1214-EXL3", "org/DeepSeek-V4.1-Flash-1214-NVFP4"] {
            let path = local_snapshot(hub, model);
            let r = resolve_in(model, path.as_deref(), hub).unwrap_or_else(|e| panic!("{model}: {e}"));
            assert_eq!((r.reference_root.as_str(), r.revision.as_str(), r.config.as_str()),
                (root, dataset::V41_1214_REVISION, dataset::V41_1214_CONFIG), "{model}");
        }
        for excluded in [
            "org/DeepSeek-V4.1-Flash-1214-FP8",
            "org/DeepSeek-V4.1-Flash-1214-BF16",
            "org/DeepSeek-V4.1-Flash-1214-FP8-MC",
        ] {
            assert!(resolve_in(excluded, None, hub).is_err(), "{excluded} must fail closed without a card");
        }
        let fp8_1214 = add(hub, "org/DeepSeek-V4.1-Flash-1214-FP8", "base_model: deepseek-ai/DeepSeek-V4.1-Flash-1214\nbase_model_relation: quantized");
        let resolved_fp8 = resolve_in("org/DeepSeek-V4.1-Flash-1214-FP8", Some(&fp8_1214), hub).unwrap();
        assert_eq!((resolved_fp8.reference_root.as_str(), resolved_fp8.config.as_str()), (root, dataset::V41_1214_CONFIG));
    }

    #[test]
    fn lineage_follows_every_parent_without_cycles() {
        let tmp = tempfile::tempdir().unwrap(); let hub = tmp.path();
        add(hub, "a/merge", "base_model: [b/one, c/two]\nbase_model_relation: merge");
        add(hub, "b/one", "base_model: d/root");
        add(hub, "c/two", "base_model: a/merge");
        let lineage = lineage_in("a/merge", None, hub);
        for id in ["a/merge", "b/one", "c/two", "d/root"] { assert!(lineage.contains(&id.to_string()), "{id}"); }
        assert_eq!(lineage.len(), 4);
    }

    #[test]
    fn step5_official_roots_resolve_to_pinned_provisional_reference() {
        let tmp = tempfile::tempdir().unwrap();
        let root = "stepfun-ai/Step-5-Preview-BF16";
        add(tmp.path(), root, "base_model: stepfun-ai/Step-5-Base");
        for model in [root, "stepfun-ai/Step-5-Preview", "stepfun-ai/Step-5-Preview-NVFP4"] {
            assert_eq!(official_root(model), Some(root));
            let publication = official(model).unwrap();
            assert_eq!((publication.root, publication.revision, publication.config),
                (root, dataset::STEP5_REVISION, dataset::STEP5_CONFIG));
            let r = resolve_in(model, None, tmp.path()).unwrap();
            assert_eq!(r.reference_root, root);
            assert_eq!((r.revision.as_str(), r.config.as_str()), (dataset::STEP5_REVISION, dataset::STEP5_CONFIG));
            assert_eq!(r.resolved_chain[0].last().unwrap(), root);
        }
        for model in ["someone/Step-5-Preview-NVFP4", "stepfun-ai/Step-5-Preview-FP8"] {
            assert_eq!(official_root(model), None);
            assert!(resolve_in(model, None, tmp.path()).is_err());
        }
        let path = add(tmp.path(), "test/step5-quant", "base_model: stepfun-ai/Step-5-Preview-NVFP4\nbase_model_relation: quantized");
        let r = resolve_in("test/step5-quant", Some(&path), tmp.path()).unwrap();
        assert_eq!(r.reference_match, "base_model");
        assert_eq!(r.reference_root, root);
        assert_eq!(r.resolved_chain[0], vec!["test/step5-quant", "stepfun-ai/Step-5-Preview-NVFP4", root]);
    }

    #[test]
    fn card_rows_and_official_precision_upgrades() {
        let tmp = tempfile::tempdir().unwrap(); let hub = tmp.path();
        let rows = [
            ("nvidia/DeepSeek-V4.1-Flash-NVFP4", "base_model: [deepseek-ai/DeepSeek-V4.1-Flash]", dataset::CONFIG),
            ("wrldsuksgo2mars/DeepSeek-V4.1-EXL3-K3.25-v1", "base_model: deepseek-ai/DeepSeek-V4.1-Flash", dataset::CONFIG),
            ("diffbot/DeepSeek-V4.1-Flash-EXL3-2.0bpw-test", "base_model: deepseek-ai/DeepSeek-V4.1-Flash\nbase_model_relation: quantized", dataset::CONFIG),
            ("wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K3.25-Core-FP8", "base_model: zai-org/GLM-5.3-Flash-BF16", dataset::GLMF_CONFIG),
            ("wrldsuksgo2mars/Qwen3.8-Flash-Next-EXL3-K4.25-PLE-FP8-v1", "base_model: [wrldsuksgo2mars/Qwen3.8-Flash-Next-EXL3-K4.25-v1, nvidia/Qwen3.8-Flash-Next-NVFP4]\nbase_model_relation: merge", dataset::QWEN_CONFIG),
        ];
        add(hub, "wrldsuksgo2mars/Qwen3.8-Flash-Next-EXL3-K4.25-v1", "base_model: Qwen/Qwen3.8-Flash-Next-FP8");
        add(hub, "nvidia/Qwen3.8-Flash-Next-NVFP4", "base_model: Qwen/Qwen3.8-Flash-Next");
        for (model, yaml, expected) in rows {
            let path = add(hub, model, yaml);
            let r = resolve_in(model, Some(&path), hub).unwrap();
            assert_eq!(r.reference_match, "base_model"); assert_eq!(r.config, expected);
            assert_eq!(r.resolved_chain[0][0], model);
            assert!(r.resolved_chain.iter().all(|c| c.last() == Some(&r.reference_root)));
            if model.contains("PLE") {
                assert_eq!(r.resolved_chain.len(), 2);
                assert!(r.resolved_chain[0].contains(&"Qwen/Qwen3.8-Flash-Next-FP8".into()));
            }
        }
        for p in PUBLICATIONS {
            for sibling in p.siblings {
                let r = resolve_in(sibling, None, hub).unwrap();
                assert_eq!(r.reference_root, p.root); assert_eq!(r.config, p.config);
                let quant = format!("test/quant-{}", sibling.replace('/', "-"));
                let path = add(hub, &quant, &format!("base_model: {sibling}"));
                let r = resolve_in(&quant, Some(&path), hub).unwrap();
                assert_eq!(r.reference_root, p.root); assert_eq!(r.resolved_chain[0][1], *sibling);
            }
        }
        for model in ["zai-org/GLM-5.3-BF16-Instruct", "someone/GLM-5.3-BF16", "Qwen/Qwen3.8-Flash-Next-FP8-Dynamic"] {
            assert!(resolve_in(model, None, hub).is_err(), "{model}");
        }
        let path = add(hub, "someone/GLM-5.3-BF16", "base_model: zai-org/GLM-5.3");
        assert_eq!(resolve_in("someone/GLM-5.3-BF16", Some(&path), hub).unwrap().reference_root, "zai-org/GLM-5.3-BF16");
    }

    #[test]
    fn drafters_relations_and_conflicting_names_fail_closed() {
        let tmp = tempfile::tempdir().unwrap(); let hub = tmp.path();
        for (model, config) in [
            ("incoai/GLM-5.3-Flash-DFlash2", json!({"architectures":["DFlash2DraftModel"]})),
            ("RedHatAI/GLM-5.3-Flash-speculator.dspark-preview", json!({"architectures":["DSparkDraftModel"]})),
            ("test/innocent-name", json!({"speculators_model_type":"dspark"})),
        ] {
            let path = snapshot(hub, model, Some("base_model: [zai-org/GLM-5.3-Flash]"), config);
            assert!(resolve_in(model, Some(&path), hub).unwrap_err().to_string().contains("drafter checkpoint"));
        }
        let path = add(hub, "nvidia/GLM-5.3-NVFP4", "base_model: zai-org/GLM-5.3");
        let remote = Path::new("/container/hub/models--nvidia--GLM-5.3-NVFP4/snapshots/abcdef");
        assert_eq!(resolve_in("nvidia/GLM-5.3-NVFP4", Some(remote), hub).unwrap().reference_match, "base_model");
        let missing_revision = remote.with_file_name("123456");
        assert!(resolve_in("nvidia/GLM-5.3-NVFP4", Some(&missing_revision), hub)
            .unwrap_err().to_string().contains("base_model unknown"));
        assert!(path.exists());
        for relation in ["finetune", "adapter", "unknown"] {
            let path = add(hub, "test/quant", &format!("base_model: zai-org/GLM-5.3\nbase_model_relation: {relation}"));
            assert!(resolve_in("test/quant", Some(&path), hub).unwrap_err().to_string().contains(relation));
        }
        let path = add(hub, "nvidia/GLM-5.3-NVFP4", "base_model: Qwen/Qwen3.8-Flash-Next");
        assert!(resolve_in("nvidia/GLM-5.3-NVFP4", Some(&path), hub).unwrap_err().to_string().contains("disagree"));
        let path = add(hub, "zai-org/GLM-5.3", "base_model: Qwen/Qwen3.8-Flash-Next");
        assert!(resolve_in("zai-org/GLM-5.3", Some(&path), hub).unwrap_err().to_string().contains("disagree"));
    }

    #[test]
    fn cycles_depth_disagreeing_parents_and_bad_cards() {
        let tmp = tempfile::tempdir().unwrap(); let hub = tmp.path();
        add(hub, "test/a", "base_model: test/b"); add(hub, "test/b", "base_model: test/a");
        assert!(resolve_in("test/a", None, hub).unwrap_err().to_string().contains("cycle"));
        for n in 0..4 { add(hub, &format!("test/d{n}"), &format!("base_model: test/d{}", n+1)); }
        add(hub, "test/d4", "base_model: zai-org/GLM-5.3");
        assert!(resolve_in("test/d0", None, hub).unwrap_err().to_string().contains("depth cap"));
        assert!(resolve_in("test/d1", None, hub).is_ok());
        let path = add(hub, "test/merge", "base_model: [zai-org/GLM-5.3, Qwen/Qwen3.8-Flash-Next]");
        assert!(resolve_in("test/merge", Some(&path), hub).unwrap_err().to_string().contains("disagreeing"));
        let path = snapshot(hub, "nvidia/GLM-5.3-NVFP4", None, json!({}));
        assert_eq!(resolve_in("nvidia/GLM-5.3-NVFP4", Some(&path), hub).unwrap().reference_match, "name");
        for yaml in ["base_model: [broken", "base_model: 12", "base_model: {oops: map}", "base_model: []", "base_model: test/unknown", "base_model: ../../escape"] {
            let path = add(hub, "nvidia/GLM-5.3-NVFP4", yaml);
            assert!(resolve_in("nvidia/GLM-5.3-NVFP4", Some(&path), hub).is_err(), "{yaml}");
        }
        let path = add(hub, "nvidia/GLM-5.3-NVFP4", "license: mit");
        std::fs::write(path.join("README.md"), "---\nbase_model: zai-org/GLM-5.3\n").unwrap();
        assert!(resolve_in("nvidia/GLM-5.3-NVFP4", Some(&path), hub).is_err());
    }

    #[test]
    fn provenance_survives_run_and_panel_serialization() {
        let p = &PUBLICATIONS[0];
        let r = Resolution::new("base_model", p, vec![vec!["test/quant".into(), p.siblings[0].into(), p.root.into()]]);
        let mut run: crate::fidelity::Run = serde_json::from_value(json!({
            "schema":"cuteafd.fidelity.run/2", "arm":"test", "checkpoint":"test/quant", "set_sha256":"x",
            "reference_sha256":"x", "tier":"quick", "path_shape":"decode-shaped", "kl_kind":"compact",
            "verify_rows":null, "engine":"test", "settings":{}, "seconds":0,
            "score":crate::reference::Fidelity::from_records(Vec::new()), "floor_top1":0, "floor_kl":0
        })).unwrap();
        run.reference_selection = Some(r);
        let saved = serde_json::to_value(&run).unwrap();
        assert_eq!(saved["reference_match"], "base_model");
        assert_eq!(saved["resolved_chain"][0][1], "zai-org/GLM-5.3");
        let read: crate::fidelity::Run = serde_json::from_value(saved).unwrap();
        let panel = crate::panels::fidelity::record(&read, None);
        assert_eq!(panel["reference_root"], p.root);
        assert_eq!(panel["reference_match"], "base_model");
    }

    #[test]
    #[ignore = "CPU live cache audit: requires this host's release inventory and cached manifests"]
    fn live_release_models_and_precision_sanity() {
        let hub = Path::new("/mnt/sparknest/hf-home/hub");
        let inventory: serde_json::Value = serde_json::from_slice(&std::fs::read(
            cuteafd_core::paths::builds_root().unwrap().join("release-v2-rc2/kit/models.json")).unwrap()).unwrap();
        for (label, entry) in inventory.as_object().unwrap() {
            let model = entry["settings"]["MODEL_ID"].as_str().unwrap();
            let snapshot = entry["settings"]["MODEL_REVISION"].as_str().map(|revision|
                hub.join(format!("models--{}", model.replace('/', "--"))).join("snapshots").join(revision))
                .or_else(|| local_snapshot(hub, model));
            let r = resolve_in(model, snapshot.as_deref(), hub).unwrap();
            println!("{label}: {model} -> {} -> {} ({}) {:?}", r.reference_root, r.config, r.reference_match, r.resolved_chain);
            if let Some((revision, config)) = dataset::default_publication(model) {
                assert_eq!((&r.revision, &r.config), (&revision.to_owned(), &config.to_owned()));
            }
        }
        for model in ["nvidia/DeepSeek-V4.1-Flash-NVFP4", "wrldsuksgo2mars/DeepSeek-V4.1-EXL3-K3.25-v1"] {
            assert_eq!(resolve_in(model, None, hub).unwrap().config, dataset::CONFIG);
        }
        for p in PUBLICATIONS {
            let hf = hub.join("datasets--wrldsuksgo2mars--cuteafd-fidelity/snapshots").join(p.revision).join(p.config).join("manifest.json");
            let local = Path::new("/home/tj/.cache/cuteafd/fidelity/wrldsuksgo2mars--cuteafd-fidelity").join(p.revision).join(p.config).join("manifest.json");
            let bytes = std::fs::read(&hf).or_else(|_| std::fs::read(&local)).unwrap();
            let manifest: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(manifest["root_checkpoint"]["id"], p.root, "{} logit root", p.config);
            println!("AUDIT {}: text={}, logits={}", p.config, manifest["checkpoint"], p.root);
            let Some(root) = local_snapshot(hub, p.root) else { continue; };
            let root: serde_json::Value = serde_json::from_slice(&std::fs::read(root.join("config.json")).unwrap()).unwrap();
            let root_text = root.get("text_config").unwrap_or(&root);
            assert_eq!(root_text["vocab_size"], manifest["vocab"]);
            for sibling in p.siblings {
                let Some(path) = local_snapshot(hub, sibling) else { continue; };
                let config: serde_json::Value = serde_json::from_slice(&std::fs::read(path.join("config.json")).unwrap()).unwrap();
                let text = config.get("text_config").unwrap_or(&config);
                assert_eq!(config["architectures"], root["architectures"]);
                for key in ["hidden_size", "num_hidden_layers", "vocab_size"] { assert_eq!(text[key], root_text[key], "{sibling}/{key}"); }
            }
        }
    }
}
