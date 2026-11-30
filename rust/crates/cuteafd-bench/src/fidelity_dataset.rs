//! Immutable HF dataset fetches, checksum validation and sealed compact references.
use crate::reference::{CompactPosition, Reference, Top, Window};
use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::path::{Component, Path, PathBuf};

pub const REPOSITORY: &str = "wrldsuksgo2mars/cuteafd-fidelity";
pub const LONGCTX_PROFILE: &str = "longctx-v1";
pub const LONGCTX_DATASET_SCHEMA: &str = "cuteafd.fidelity.dataset/2";
pub const LONGCTX_QUALIFICATION_SCHEMA: &str = "cuteafd.fidelity.qualification/2";
pub const LONGCTX_PREFIX_SCHEMA: &str = "cuteafd.fidelity.prefix/2";
pub const LONGCTX_WINDOWS: usize = 32;
pub const LONGCTX_CELL_WINDOWS: usize = 8;
pub const LONGCTX_SCORED_ROWS: usize = 512;
pub const LONGCTX_MIN_SCORE_FROM: usize = 16_384;
pub const LONGCTX_BAND_SPLIT: usize = 24_576;
pub const LONGCTX_MAX_SCORE_FROM: usize = 32_256;
pub const LONGCTX_MAX_TOKENS: usize = 32_768;
pub const LONGCTX_PROOF_SHIFT: usize = 64;
pub const LONGCTX_BAND1_PROOF_MIN_CANONICAL_SCORE_FROM: usize = 16_448;
pub const LONGCTX_BAND2_PROOF_MIN_CANONICAL_SCORE_FROM: usize = 24_640;
pub const LONGCTX_UPPER_EDGE_SCORE_FROM: usize = 30_720;
pub const LONGCTX_UPPER_EDGE_PER_DOMAIN: usize = 2;
pub const LONGCTX_CEILING_MIN_SCORE_FROM: usize = 32_000;
pub const LONGCTX_MIN_VOCAB: usize = 1_025;
pub const REVISION: &str = "01a0948a62a478a0a9355dd5b57fe4a49bc6cca0";
pub const CONFIG: &str = "deepseek_v41-v2_20261005";
pub const FLASH_REVISION: &str = "a8af5c3fecfa31bfbf4d0558362d9ab79451842f";
pub const FLASH_CONFIG: &str = "mimo_v2-v2_20261007_flash_mopd_qkvfixed";
pub const FLASH_MANIFEST_SHA256: &str = "ef94e9772f8fe227c6b8c12fe741906276920b2dae4518bc4aa02eed6f104758";
pub const MIMO_PRO_REVISION: &str = "52e79096f3bab9f70e821d4599512901c6b84f3e";
pub const MIMO_PRO_CONFIG: &str = "mimo_v2-v2_20261007_pro_mopd_qkvfixed";
pub const MIMO_PRO_MANIFEST_SHA256: &str = "5f43ae32419525e257c56325a64c0faf774a5a44c8742d0131f216f07b39ac2d";
pub const MIMO_PRO_MEDIA_REVISION: &str = MIMO_PRO_REVISION;
pub const MIMO_PRO_MEDIA_CONFIG: &str = "mimo_v2-v2_20261007_pro_mopd_qkvfixed_media";
pub const MIMO_PRO_MEDIA_MANIFEST_SHA256: &str = "c12a621f96ce6b812a00921b98b0f0b064aabf12aa890ff87e6948c53d00ea5e";
pub const RETIRED_FLASH_REVISION: &str = "5db25a78dc2708df991df43b36636562e522a3b0";
pub const RETIRED_FLASH_CONFIG: &str = "mimo_v2-v2_20261005_flash_mopd";
pub const GLMF_REVISION: &str = "a7e7d1b4d82329acebe54ca88dc71d47d0d2056d";
pub const GLMF_CONFIG: &str = "glm5_flash-v2_20261005_bf16root";
pub const QWEN_REVISION: &str = "3e0ccef6cff461baf39ba838627edd93cb687be4";
pub const QWEN_CONFIG: &str = "qwen4-v2_20261005_fp8";
pub const QWEN_MANIFEST_SHA256: &str = "0d544ab679c2ff78383b3915cc453df912f8c5cfe3ffaa4ac245fd75e370a33b";
pub const V4FLASH_REVISION: &str = "de92b14a7dabecd4d5dd4f7c799920842a5c3834";
pub const V4FLASH_CONFIG: &str = "deepseek_v4-v2_20261005_v4flash";
pub const GLM_REVISION: &str = "581cdf3b5ee5a63dd5a7726b9d33ea16cf105b0d";
pub const GLM_CONFIG: &str = "glm5-v2_20261006_exl3k4_bf16root";
pub const V4PRO_REVISION: &str = "5528730649150b8d8753e052f001f203b36ca12f";
pub const V4PRO_CONFIG: &str = "deepseek_v4-v2_20261005_v4pro";
pub const QWEN35_9B_REVISION: &str = "cec5bd5800a814c785d391b62041b7e67c6b21a9";
pub const QWEN38_27B_REVISION: &str = "8dcac4fd5cf00e2189f798cb18e4a50f0bb6b775";
pub const QWEN35_9B_CONFIG: &str = "qwen35-9b-v1_20261018_own-text-bf16";
pub const QWEN35_9B_MANIFEST_SHA256: &str = "5ab4523a069cbdf9f3b25adaec0ef6a08ee2db181cac73dfd5e2be360419da07";
pub const QWEN38_27B_CONFIG: &str = "qwen38-27b-v1_20261018_own-text-bf16";
pub const QWEN38_27B_MANIFEST_SHA256: &str = "aac84d441de74e34759b18aa3ace78f99784842becfa94986b77eac5c2ff8d67";
pub const STEP5_REVISION: &str = "f9cecb776d4e47f05738369e7e157122f3e0b473";
pub const STEP5_CONFIG: &str = "step5-v1_20261017_bf16_provisional";
pub const STEP5_MANIFEST_SHA256: &str = "dd0f964a891e24570bcbf5840f6398a06c9dd037926d7e240a4a2dff29e17af7";
pub const V41_1017_REVISION: &str = "9fc394f9b7e847cedb49578072082e9a56ba8e57";
pub const V41_1017_CONFIG: &str = "deepseek_v41-v2_20261017_1017";
pub const V41_1017_MANIFEST_SHA256: &str = "0eb4afedef4561ac86876d6c8285e2e0ab73a2643eb08d0efc6547fb4a0c65bd";
pub const KIMI_K3_REVISION: &str = "a98e1b9d6b622eec1ccc66fd21b5d48ff11d7c01";
pub const KIMI_K3_CONFIG: &str = "kimi-k3-v2_20261019_own-text-effort-matched-mxfp4-f32";
pub const KIMI_K3_MANIFEST_SHA256: &str = "815442612c25cd1fb5c3b1eb9dde2deb93e395b7d98bcbbdd5a52c829c9fd5cd";
pub const KIMI_K31_REVISION: &str = "777591fb926da184844a9d44fa95017cd9128133";
pub const KIMI_K31_CONFIG: &str = "kimi-k31-v1_20261105_own-text-effort-matched-mxfp4-f32";
pub const KIMI_K31_MANIFEST_SHA256: &str = "59f2c71b10474fb702308fa8b180bc394ef61bc070270fdb6f147a207f5d8fa1";
pub const MUSE_SPARK_REVISION: &str = "d18a3b292cc0a279998123f2ddd16999869bb658";
pub const MUSE_SPARK_CONFIG: &str = "muse-spark-v1_20261031_own-text-bf16";
pub const MUSE_SPARK_MANIFEST_SHA256: &str = "b9ec12b2e008a87d20f88edfe731252b5298d8f4da31cb34a96e5451a92bc717";
pub const MISTRAL_LARGE4_REVISION: &str = "71eb39bd490cfa1af7a32edc94476a35eb475c01";
pub const MISTRAL_LARGE4_CONFIG: &str = "mistral-large4-v1_20261031_own-text-fp8";
pub const MISTRAL_LARGE4_MANIFEST_SHA256: &str = "2b5e0490bf433bf62adeaade9c1d4c782bf39704ba2dd94c9b201cec4c5d38ff";
pub const MINIMAX_M3_REVISION: &str = "87e0e905e8cf787e4471dfb1ae92eb9219c90fbf";
pub const MINIMAX_M3_CONFIG: &str = "minimax-m3_1-flash-v1_20261105_own-text-native";
pub const MINIMAX_M3_MANIFEST_SHA256: &str = "6bb6ea8153f0484aa711ed932573092ea781f955cc34a7e3b48d4ac84b9465da";
pub const INKLING2_REVISION: &str = "a09a542737757710542b2460b5e1334ef6f79853";
pub const INKLING2_CONFIG: &str = "inkling2-small-v1_20261113_own-text-mxfp8-f32";
pub const INKLING2_MANIFEST_SHA256: &str = "68449d10abf27137a7ab805f74cf9f618303d6eaf33a5a1351a81f3a3d5af4ce";
pub const INKLING2_MINI_REVISION: &str = "eabfaec64c7e96206ac1dffbbe51ad6deb73f635";
pub const INKLING2_MINI_CONFIG: &str = "inkling2-mini-v1_20261124_own-text-native";
pub const INKLING2_MINI_MANIFEST_SHA256: &str = "a7276a3e4f10653614bfe8b591acc3b32878d8f88ff1bdf5d9cf22f189ade449";
pub const HY4_REVISION: &str = "0b1a914773c77072e768ee20ea2899806f554476";
pub const HY4_CONFIG: &str = "hy4-flash-v1_20261118_own-text-bf16-f32";
pub const HY4_MANIFEST_SHA256: &str = "9ffaf7dac6afa70d5360b1bc9c54c3ade21c3a26d1d234531fc53b9f44bbef87";
pub const HY4_FULL_REVISION: &str = "ac045b800155a747ac4292a48ea9155728f5863a";
pub const HY4_FULL_CONFIG: &str = "hy4-v1_20261122_own-text-bf16-f32";
pub const HY4_FULL_MANIFEST_SHA256: &str = "5b7a2ab20bb152393566ea23a5a4734c374f4db7ceb356d1527f375883e3ad7c";
pub const ERNIE55_FLASH_REVISION: &str = "9a56c66355e8927559a4f8ffde912ab6354157bf";
pub const ERNIE55_FLASH_CONFIG: &str = "ernie55-flash-v1_20261126_own-text-bf16-f32";
pub const ERNIE55_FLASH_MANIFEST_SHA256: &str = "f428474964b4f33bc25c879b97452dc3a548da810e85169f4e51d216f0fc7560";

/// Sealed bench subset v1: agentic A at three context lengths, human code C,
/// structured/tool D, plain E and the frozen context anchor. Never resample.
pub const QUICK_WINDOWS: [&str; 8] = ["legacy", "a00", "a04", "a08", "a20", "c00", "d00", "e00"];

pub fn quick_windows(reference: &Reference) -> Result<Vec<Window>> {
    reference.validate()?;
    ensure!(!reference.is_longctx_v1(), "longctx-v1 datasets support full tier only; quick subset is refused");
    let selected: Vec<_> = reference.windows.iter().filter(|w| QUICK_WINDOWS.contains(&w.id.as_str())).cloned().collect();
    ensure!(selected.len() == 8, "dataset lacks the sealed 8-window quick subset v1");
    ensure!(selected.iter().all(|w| w.positions.len() == 512), "quick subset row coverage differs");
    ensure!(selected.iter().any(|w| w.block == "A") && selected.iter().any(|w| w.block == "E")
        && ["ctx", "gen"].iter().all(|role| selected.iter().any(|w| w.positions.iter().any(|p| w.roles[p.pos] == *role))), "invalid quick subset");
    Ok(selected)
}

pub const STANDARD_TIER: &str = "standard-v2";
/// sha256 of the sealed 64 ids (decode then prefill, newline-joined); the rule past
/// them is part of the sealed split, so extended sets keep this identity.
pub const STANDARD_SPLIT_SHA256: &str = "2af36f78359d9ce7f37d0d2d4740c57ca11f0a77734bc13e774d37e416eee65b";
pub const STANDARD_FALLBACK: &str = "decode only; prefill not admitted";
// Window ids, positions and blocks are model-independent; buckets/gen rows depend on tokenization/generations.
const STANDARD_BUCKET_DIFF_MAX: i32 = 3;
/// Scored generated rows each standard half needs to load (TJ, 2026-10-20).
/// Every published set clears it; new sets are packaged against 10,000.
pub const STANDARD_GENERATED_MIN: usize = 6_500;
/// One source for Python and Rust: the sealed 64-id split and the continuation rule.
const SPLIT_JSON: &str = include_str!("../../../../python/reference/fidelity_split.json");

pub struct Split { pub decode: Vec<String>, pub prefill: Vec<String>, blocks: Vec<(String, String)>,
                   anchor: String, anchor_block: String }

pub fn split() -> &'static Split {
    static SPLIT: std::sync::OnceLock<Split> = std::sync::OnceLock::new();
    SPLIT.get_or_init(|| {
        let raw: Value = serde_json::from_str(SPLIT_JSON).expect("sealed split JSON");
        let ids = |half: &str| raw["sealed"][half].as_array().expect("sealed half").iter()
            .map(|v| v.as_str().expect("id").to_owned()).collect::<Vec<_>>();
        let blocks = raw["blocks"].as_object().expect("blocks").iter()
            .map(|(block, prefix)| (block.clone(), prefix.as_str().expect("prefix").to_owned())).collect();
        let split = Split { decode: ids("decode"), prefill: ids("prefill"), blocks,
                            anchor: raw["anchor"]["id"].as_str().expect("anchor").to_owned(),
                            anchor_block: raw["anchor"]["block"].as_str().expect("anchor block").to_owned() };
        let joined = split.decode.iter().chain(&split.prefill).cloned().collect::<Vec<_>>().join("\n");
        assert_eq!(digest(joined.as_bytes()), STANDARD_SPLIT_SHA256, "sealed split changed");
        split
    })
}

/// Half of any window id: the sealed table, then decode-first alternation past each
/// block's sealed range (the first new id goes to decode).
pub fn standard_half(id: &str) -> Result<&'static str> {
    let split = split();
    if split.decode.iter().any(|w| w == id) { return Ok("decode"); }
    if split.prefill.iter().any(|w| w == id) { return Ok("prefill"); }
    let (prefix, number) = id.split_at(1.min(id.len()));
    let index: usize = number.parse().ok().filter(|_| number.len() == 2 || number.len() == 3)
        .with_context(|| format!("window id {id} outside the standard split"))?;
    ensure!(split.blocks.iter().any(|(_, p)| p == prefix), "window id {id} outside the standard split");
    let sealed = split.decode.iter().chain(&split.prefill).filter(|w| w.starts_with(prefix) && w.as_str() != split.anchor).count();
    ensure!(index >= sealed, "window id {id} outside the standard split");
    Ok(if (index - sealed) % 2 == 0 { "decode" } else { "prefill" })
}

/// Exact ids a set with these per-block window counts must contain, derived from the
/// windows present (block counts include the anchor in its block).
pub fn standard_layout(reference: &Reference) -> Result<std::collections::BTreeMap<String, usize>> {
    use std::collections::{BTreeMap, BTreeSet};
    let split = split();
    let mut counts = BTreeMap::new();
    for w in &reference.windows { *counts.entry(w.block.clone()).or_insert(0usize) += 1; }
    let mut expected = BTreeSet::new();
    for (block, count) in &counts {
        let prefix = &split.blocks.iter().find(|(b, _)| b == block)
            .with_context(|| format!("block {block} outside the standard split"))?.1;
        let anchored = usize::from(*block == split.anchor_block);
        ensure!(*count >= anchored, "block {block} lacks its anchor");
        for index in 0..count - anchored { expected.insert(format!("{prefix}{index:02}")); }
        if anchored == 1 { expected.insert(split.anchor.clone()); }
    }
    let present: BTreeSet<_> = reference.windows.iter().map(|w| w.id.clone()).collect();
    ensure!(present.len() == reference.windows.len() && present == expected,
        "dataset window ids differ from its declared block counts (gap, duplicate or misnamed window)");
    for w in &reference.windows {
        let prefix = &split.blocks.iter().find(|(b, _)| *b == w.block).unwrap().1;
        ensure!(w.id == split.anchor || w.id.starts_with(prefix.as_str()), "window {} block {} differs", w.id, w.block);
        standard_half(&w.id)?;
    }
    Ok(counts)
}

pub fn standard_ids(reference: &Reference, path: &str) -> Result<Vec<String>> {
    standard_layout(reference)?;
    let mut ids = Vec::new();
    for w in &reference.windows { if standard_half(&w.id)? == path { ids.push(w.id.clone()); } }
    // Sealed order first, then extension ids in window order.
    let sealed = if path == "decode" { &split().decode } else { &split().prefill };
    ids.sort_by_key(|id| sealed.iter().position(|s| s == id).unwrap_or(usize::MAX));
    Ok(ids)
}

pub fn standard_balance(reference: &Reference) -> Value {
    let mut balance = json!({});
    for path in ["decode", "prefill"] {
        let mut buckets = std::collections::BTreeMap::new();
        let mut generated = 0usize;
        for w in reference.windows.iter().filter(|w| standard_half(&w.id).ok() == Some(path)) {
            *buckets.entry(w.bucket.as_str()).or_insert(0usize) += 1;
            generated += w.positions.iter().filter(|p| w.roles[p.pos] == "gen").count();
        }
        balance[path] = json!({"context_buckets":buckets,"generated_positions":generated});
    }
    balance
}

pub fn prefill_admitted(settings: &[crate::report::Setting]) -> bool {
    settings.iter().any(|s| s.name == "prefill-scoring" && s.source == "resolved"
        && s.value.as_deref() == Some("streamed"))
}

/// Fail closed unless the set's windows are exactly its declared block counts under
/// the sealed split rule; then check per-half rows and bucket balance.
pub fn standard_windows(reference: &Reference, path: &str, admitted: bool) -> Result<Vec<Window>> {
    use std::collections::BTreeMap;
    reference.validate()?;
    ensure!(!reference.is_longctx_v1(), "longctx-v1 datasets support full tier only; standard-v2 subset is refused");
    standard_layout(reference)?;
    ensure!(reference.windows.iter().all(|w| w.positions.len() == 512), "dataset differs from 512-row standard windows");
    let halves: Vec<Vec<&Window>> = ["decode", "prefill"].iter().map(|half| {
        let ids = standard_ids(reference, half).unwrap();
        ids.iter().map(|id| reference.windows.iter().find(|w| &w.id == id).unwrap()).collect()
    }).collect();
    let mut buckets = Vec::new();
    for half in &halves {
        let mut counts = BTreeMap::new();
        let mut roles = BTreeMap::new();
        for w in half {
            *counts.entry(w.bucket.as_str()).or_insert(0i32) += 1;
            for p in &w.positions { *roles.entry(w.roles[p.pos].as_str()).or_insert(0usize) += 1; }
        }
        ensure!(roles.get("ctx").copied().unwrap_or(0) > 0,
            "standard-v2 requires context and generated rows in each half");
        let generated = roles.get("gen").copied().unwrap_or(0);
        ensure!(generated >= STANDARD_GENERATED_MIN,
            "standard-v2 half has {generated} scored generated rows, under {STANDARD_GENERATED_MIN}");
        buckets.push(counts);
    }
    ensure!(buckets[0].keys().chain(buckets[1].keys()).all(|k|
        (buckets[0].get(k).copied().unwrap_or(0) - buckets[1].get(k).copied().unwrap_or(0)).abs() <= STANDARD_BUCKET_DIFF_MAX),
        "standard-v2 context buckets are not balanced");
    ensure!(matches!(path, "decode" | "prefill") && (admitted || path == "decode"),
        "standard-v2 prefill scoring not admitted");
    if !admitted { return Ok(reference.windows.clone()); }
    Ok(halves[usize::from(path == "prefill")].iter().map(|w| (*w).clone()).collect())
}

pub fn ensure_valid_publication(repo: &str, commit: &str, config: &str) -> Result<()> {
    ensure!(!(repo == REPOSITORY && config == RETIRED_FLASH_CONFIG),
        "superseded MiMo Flash fidelity reference at {commit}, scores not valid (QKV scale bug); use {FLASH_CONFIG} at {FLASH_REVISION}");
    Ok(())
}

pub fn unavailable(model: &str) -> Option<String> {
    let Some((commit, config)) = default_publication(model) else {
        return Some(format!("no verified published fidelity config for {model}"));
    };
    ensure_valid_publication(REPOSITORY, commit, config).err().map(|e| e.to_string())
}

fn base_model(model: &str) -> Option<&'static str> {
    // Served IDs may retain the HF namespace or its cache-directory spelling.
    let name = model.rsplit('/').next()?.rsplit("--").next()?;
    // Longer bases first: a DeepSeek-V4.1-Flash-1017 quant is not an original-V4.1 quant.
    for base in ["Qwen3.8-Flash-Next", "GLM-5.3-Flash", "DeepSeek-V4.1-Flash-1017", "DeepSeek-V4.1-Flash",
        "DeepSeek-V4-Flash-0731", "DeepSeek-V4-Pro-0813", "GLM-5.3"] {
        if name == base || name.strip_prefix(base).is_some_and(|suffix|
            suffix.starts_with('-') && !suffix.starts_with("-BF16") && !suffix.starts_with("-FP8")
                && !(base == "GLM-5.3" && suffix.starts_with("-Flash")) && !suffix.to_ascii_lowercase().contains("speculator")
                && !suffix.to_ascii_lowercase().contains("dflash")) {
            return Some(base);
        }
    }
    None
}

pub fn same_base_checkpoint(reference: &str, served: &str) -> bool {
    default_publication(reference).is_some_and(|p| default_publication(served) == Some(p))
}

pub fn default_publication(model: &str) -> Option<(&'static str, &'static str)> {
    default_publication_in(model, &crate::fidelity_match::hub())
}

fn default_publication_in(model: &str, hub: &Path) -> Option<(&'static str, &'static str)> {
    named_publication(model).or_else(|| {
        let resolved = crate::fidelity_match::resolve_in(model, None, hub).ok()?;
        let publication = crate::fidelity_match::official(&resolved.reference_root)?;
        Some((publication.revision, publication.config))
    })
}

// Resolver name checks must not recurse into the ancestry fallback.
pub(crate) fn named_publication(model: &str) -> Option<(&'static str, &'static str)> {
    if let Some(p) = crate::fidelity_match::official(model) { return Some((p.revision, p.config)); }
    match base_model(model) {
        Some("Qwen3.8-Flash-Next") => return Some((QWEN_REVISION, QWEN_CONFIG)),
        Some("GLM-5.3-Flash") => return Some((GLMF_REVISION, GLMF_CONFIG)),
        Some("DeepSeek-V4-Flash-0731") => return Some((V4FLASH_REVISION, V4FLASH_CONFIG)),
        Some("DeepSeek-V4-Pro-0813") => return Some((V4PRO_REVISION, V4PRO_CONFIG)),
        Some("GLM-5.3") => return Some((GLM_REVISION, GLM_CONFIG)),
        Some("DeepSeek-V4.1-Flash") => return Some((REVISION, CONFIG)),
        // Its own published reference, once pinned in PUBLICATIONS; never the original's.
        Some("DeepSeek-V4.1-Flash-1017") => return crate::fidelity_match::official("deepseek-ai/DeepSeek-V4.1-Flash-1017")
            .map(|p| (p.revision, p.config)),
        _ => {},
    }
    match model {
        "XiaomiMiMo/MiMo-V2.6-Flash-MOPD" => Some((FLASH_REVISION, FLASH_CONFIG)),
        "XiaomiMiMo/MiMo-V2.6-Pro-MOPD" => Some((MIMO_PRO_REVISION, MIMO_PRO_CONFIG)),
        _ => None,
    }
}

fn component(text: &str) -> bool {
    !text.is_empty() && text != "." && text != ".."
        && text.bytes().all(|c| c.is_ascii_alphanumeric() || b"-_.".contains(&c))
}
fn revision(text: &str) -> bool {
    text.len() == 40 && text.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}
fn digest(bytes: &[u8]) -> String { format!("{:x}", Sha256::digest(bytes)) }
fn safe_path(root: &Path, path: &str) -> Result<PathBuf> {
    let path = Path::new(path);
    ensure!(!path.as_os_str().is_empty() && path.components().all(|c| matches!(c, Component::Normal(_))),
        "unsafe dataset path");
    Ok(root.join(path))
}
fn checked(root: &Path, path: &str, hash: &str) -> Result<Vec<u8>> {
    let bytes = std::fs::read(safe_path(root, path)?)?;
    ensure!(digest(&bytes) == hash, "dataset checksum differs: {path}");
    Ok(bytes)
}

fn fetch(agent: &ureq::Agent, root: &Path, repo: &str, commit: &str, path: &str,
    hash: Option<&str>) -> Result<Vec<u8>> {
    use std::io::Read;
    let local = safe_path(root, path)?;
    if local.exists() {
        let bytes = std::fs::read(&local)?;
        if let Some(hash) = hash { ensure!(digest(&bytes) == hash, "cached dataset checksum differs: {path}"); }
        return Ok(bytes);
    }
    let url = format!("https://huggingface.co/datasets/{repo}/resolve/{commit}/{path}");
    let mut bytes = Vec::new();
    agent.get(&url).call()?.into_reader().take(32 * 1024 * 1024 + 1).read_to_end(&mut bytes)?;
    ensure!(bytes.len() <= 32 * 1024 * 1024, "oversized dataset file");
    if let Some(hash) = hash { ensure!(digest(&bytes) == hash, "download checksum differs: {path}"); }
    store(&local, &bytes)?;
    Ok(bytes)
}

/// Writes one immutable cache file atomically. A concurrent fetch of the same file
/// may land first (parallel smoke entries share the cache): keep its identical copy
/// rather than failing the run on EEXIST.
fn store(local: &Path, bytes: &[u8]) -> Result<()> {
    std::fs::create_dir_all(local.parent().context("dataset parent")?)?;
    // No partially downloaded file can become a valid cache hit.
    let mut file = tempfile::NamedTempFile::new_in(local.parent().unwrap())?;
    std::io::Write::write_all(&mut file, bytes)?;
    if let Err(error) = file.persist_noclobber(local) {
        ensure!(error.error.kind() == std::io::ErrorKind::AlreadyExists, error.error);
        ensure!(std::fs::read(local)? == bytes, "concurrent dataset download differs: {}", local.display());
    }
    Ok(())
}

fn pinned_manifest_sha256(repo: &str, commit: &str, config: &str) -> Option<&'static str> {
    if repo != REPOSITORY { return None; }
    match (commit, config) {
        (FLASH_REVISION, FLASH_CONFIG) => Some(FLASH_MANIFEST_SHA256),
        (MIMO_PRO_REVISION, MIMO_PRO_CONFIG) => Some(MIMO_PRO_MANIFEST_SHA256),
        (QWEN_REVISION, QWEN_CONFIG) => Some(QWEN_MANIFEST_SHA256),
        (QWEN35_9B_REVISION, QWEN35_9B_CONFIG) => Some(QWEN35_9B_MANIFEST_SHA256),
        (QWEN38_27B_REVISION, QWEN38_27B_CONFIG) => Some(QWEN38_27B_MANIFEST_SHA256),
        (STEP5_REVISION, STEP5_CONFIG) => Some(STEP5_MANIFEST_SHA256),
        (V41_1017_REVISION, V41_1017_CONFIG) => Some(V41_1017_MANIFEST_SHA256),
        (KIMI_K3_REVISION, KIMI_K3_CONFIG) => Some(KIMI_K3_MANIFEST_SHA256),
        (KIMI_K31_REVISION, KIMI_K31_CONFIG) => Some(KIMI_K31_MANIFEST_SHA256),
        (MUSE_SPARK_REVISION, MUSE_SPARK_CONFIG) => Some(MUSE_SPARK_MANIFEST_SHA256),
        (MISTRAL_LARGE4_REVISION, MISTRAL_LARGE4_CONFIG) => Some(MISTRAL_LARGE4_MANIFEST_SHA256),
        (MINIMAX_M3_REVISION, MINIMAX_M3_CONFIG) => Some(MINIMAX_M3_MANIFEST_SHA256),
        (INKLING2_REVISION, INKLING2_CONFIG) => Some(INKLING2_MANIFEST_SHA256),
        (INKLING2_MINI_REVISION, INKLING2_MINI_CONFIG) => Some(INKLING2_MINI_MANIFEST_SHA256),
        (HY4_REVISION, HY4_CONFIG) => Some(HY4_MANIFEST_SHA256),
        (HY4_FULL_REVISION, HY4_FULL_CONFIG) => Some(HY4_FULL_MANIFEST_SHA256),
        (ERNIE55_FLASH_REVISION, ERNIE55_FLASH_CONFIG) => Some(ERNIE55_FLASH_MANIFEST_SHA256),
        (MIMO_PRO_MEDIA_REVISION, MIMO_PRO_MEDIA_CONFIG) => Some(MIMO_PRO_MEDIA_MANIFEST_SHA256),
        (GLM_REVISION, GLM_CONFIG) => Some("cc973cec8df82119ccd53367d014c73b271808a561f81d3629b06093de3b00e0"),
        (V4PRO_REVISION, V4PRO_CONFIG) => Some("7b4fd7b51670ff03fbfab6a21b72d999163ddee9bd3eec34c89f1d6c2f83488f"),
        _ => None,
    }
}

fn sha256_hex(v: &Value, len: usize) -> bool {
    v.as_str().is_some_and(|s| s.len() == len && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)))
}

fn sha256_str(s: &str, len: usize) -> bool {
    s.len() == len && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn canonical_tokens_sha256(tokens: &[u32]) -> Result<String> {
    Ok(digest(&serde_json::to_vec(tokens)?))
}

fn dataset_identity_json(repo: &str, commit: &str, config: &str, label: &str, manifest: &Value) -> Value {
    let mut dataset = json!({
        "repository": repo,
        "revision": commit,
        "config": config,
        "qualification": label,
        "root_checkpoint": manifest["root_checkpoint"],
        "text_checkpoint": manifest.get("text_checkpoint").unwrap_or(&manifest["checkpoint"]),
    });
    if manifest["schema"] == LONGCTX_DATASET_SCHEMA {
        dataset["profile"] = manifest["profile"].clone();
        dataset["scope_tokens"] = manifest["scope_tokens"].clone();
        if let Some(status) = manifest.get("publication_status") {
            dataset["publication_status"] = status.clone();
        }
        if manifest.get("non_quality_constructed_fixture") == Some(&json!(true)) {
            dataset["non_quality_constructed_fixture"] = json!(true);
        }
    }
    dataset
}

/// Offline-only loader for an already-cached sealed dataset publication.
/// Returns `Ok(None)` if the manifest is not present in `cache`; never performs network I/O.
pub fn load_cached(cache: &Path, repo: &str, commit: &str, config: &str) -> Result<Option<(Reference, String, Value)>> {
    load_cached_with_pin(cache, repo, commit, config, None)
}

/// Offline-only loader accepting an explicit separately-trusted manifest SHA-256 (required for unpinned `longctx-v1` sets).
pub fn load_cached_with_pin(
    cache: &Path,
    repo: &str,
    commit: &str,
    config: &str,
    expected_manifest_sha256: Option<&str>,
) -> Result<Option<(Reference, String, Value)>> {
    ensure_valid_publication(repo, commit, config)?;
    ensure!(revision(commit), "dataset revision must be an immutable lowercase 40-hex HF commit");
    let parts: Vec<_> = repo.split('/').collect();
    ensure!(parts.len() == 2 && parts.iter().all(|p| component(p)) && component(config), "unsafe dataset identity");
    let base = cache.join(parts.join("--")).join(commit).join(config);
    let manifest_path = base.join("manifest.json");
    if !manifest_path.exists() {
        return Ok(None);
    }
    let bytes = std::fs::read(&manifest_path)?;
    let actual_sha = digest(&bytes);
    let compiled_pin = pinned_manifest_sha256(repo, commit, config);
    if let Some(expected) = compiled_pin {
        ensure!(actual_sha == expected, "pinned manifest checksum differs");
    }
    if let Some(explicit) = expected_manifest_sha256 {
        ensure!(sha256_str(explicit, 64), "invalid explicit manifest sha256");
        ensure!(actual_sha == explicit, "explicit trusted manifest checksum differs");
    }
    let manifest: Value = serde_json::from_slice(&bytes)?;
    ensure!(manifest["config"] == config, "dataset config identity differs");
    if manifest["schema"] == LONGCTX_DATASET_SCHEMA {
        ensure!(compiled_pin.is_some() || expected_manifest_sha256.is_some(),
            "longctx-v1 requires a compiled pin or explicit --dataset-manifest-sha256; refusing self-trust");
    }
    if repo == REPOSITORY {
        if let Some(p) = crate::fidelity_match::PUBLICATIONS.iter()
            .chain(crate::fidelity_match::LONGCTX_PUBLICATIONS.iter())
            .find(|p| p.revision == commit && p.config == config) {
            ensure!(manifest["root_checkpoint"]["id"] == p.root,
                "pinned publication logit root differs from highest official root {}", p.root);
        }
    }
    let reference = load(&base, &manifest)?;
    let qualification: Value = serde_json::from_slice(&checked(&base, "qualification.json",
        manifest["qualification_sha256"].as_str().context("qualification hash")?)?)?;
    let label = if manifest["schema"] == LONGCTX_DATASET_SCHEMA {
        "reference"
    } else {
        qualification_label(&qualification, &manifest)?
    };
    Ok(Some((reference, actual_sha, dataset_identity_json(repo, commit, config, label, &manifest))))
}

pub fn download(agent: &ureq::Agent, cache: &Path, repo: &str, commit: &str, config: &str)
    -> Result<(Reference, String, Value)> {
    download_with_pin(agent, cache, repo, commit, config, None)
}

pub fn download_with_pin(
    agent: &ureq::Agent,
    cache: &Path,
    repo: &str,
    commit: &str,
    config: &str,
    expected_manifest_sha256: Option<&str>,
) -> Result<(Reference, String, Value)> {
    ensure_valid_publication(repo, commit, config)?;
    ensure!(revision(commit), "dataset revision must be an immutable lowercase 40-hex HF commit");
    let parts: Vec<_> = repo.split('/').collect();
    ensure!(parts.len() == 2 && parts.iter().all(|p| component(p)) && component(config), "unsafe dataset identity");
    let root = cache.join(parts.join("--")).join(commit);
    let index: Value = serde_json::from_slice(&fetch(agent, &root, repo, commit, "configs.json", None)?)?;
    ensure!(index["schema"] == "cuteafd.fidelity.configs/1", "unknown dataset index schema");
    let entries = index["configs"].as_array().context("dataset configs")?;
    let matches: Vec<_> = entries.iter().filter(|e| e["name"] == config).collect();
    ensure!(matches.len() == 1, "missing or duplicate dataset config");
    let path = matches[0]["path"].as_str().context("config path")?;
    ensure!(path == format!("{config}/manifest.json"), "unexpected config manifest path");
    let bytes = fetch(agent, &root, repo, commit, path, Some(matches[0]["sha256"].as_str().context("manifest checksum")?))?;
    let actual_sha = digest(&bytes);
    let compiled_pin = pinned_manifest_sha256(repo, commit, config);
    if let Some(expected) = compiled_pin {
        ensure!(actual_sha == expected, "pinned manifest checksum differs");
    }
    if let Some(explicit) = expected_manifest_sha256 {
        ensure!(sha256_str(explicit, 64), "invalid explicit manifest sha256");
        ensure!(actual_sha == explicit, "explicit trusted manifest checksum differs");
    }
    let manifest: Value = serde_json::from_slice(&bytes)?;
    ensure!(manifest["config"] == config, "dataset config identity differs");
    if manifest["schema"] == LONGCTX_DATASET_SCHEMA {
        ensure!(compiled_pin.is_some() || expected_manifest_sha256.is_some(),
            "longctx-v1 requires a compiled pin or explicit --dataset-manifest-sha256; refusing self-trust");
    }
    if repo == REPOSITORY {
        if let Some(p) = crate::fidelity_match::PUBLICATIONS.iter()
            .chain(crate::fidelity_match::LONGCTX_PUBLICATIONS.iter())
            .find(|p| p.revision == commit && p.config == config) {
            ensure!(manifest["root_checkpoint"]["id"] == p.root,
                "pinned publication logit root differs from highest official root {}", p.root);
        }
    }
    let base = root.join(config);
    for (path, hash) in [("windows.json", "windows_sha256"), ("qualification.json", "qualification_sha256")] {
        fetch(agent, &root, repo, commit, &format!("{config}/{path}"), Some(manifest[hash].as_str().context("dataset checksum")?))?;
    }
    for entry in manifest["files"].as_array().context("dataset files")? {
        let path = entry["path"].as_str().context("tensor path")?;
        safe_path(&base, path)?;
        fetch(agent, &root, repo, commit, &format!("{config}/{path}"), Some(entry["sha256"].as_str().context("tensor checksum")?))?;
    }
    let reference = load(&base, &manifest)?;
    let qualification: Value = serde_json::from_slice(&checked(&base, "qualification.json",
        manifest["qualification_sha256"].as_str().context("qualification hash")?)?)?;
    let label = if manifest["schema"] == LONGCTX_DATASET_SCHEMA {
        "reference"
    } else {
        qualification_label(&qualification, &manifest)?
    };
    Ok((reference, actual_sha, dataset_identity_json(repo, commit, config, label, &manifest)))
}

fn tensor<'a>(bytes: &'a [u8], name: &str, dtype: &str, shape: &[usize]) -> Result<&'a [u8]> {
    ensure!(bytes.len() >= 8, "truncated safetensors prefix");
    let n = u64::from_le_bytes(bytes[..8].try_into().unwrap());
    ensure!(n <= 1 << 20 && n as usize <= bytes.len() - 8, "invalid safetensors header size");
    let start = 8 + n as usize;
    let header: Value = serde_json::from_slice(&bytes[8..start])?;
    let t = &header[name];
    ensure!(t["dtype"] == dtype && t["shape"] == json!(shape), "dataset tensor shape/dtype differs: {name}");
    let offsets = t["data_offsets"].as_array().context("tensor offsets")?;
    ensure!(offsets.len() == 2, "invalid tensor offsets");
    let a = offsets[0].as_u64().context("tensor start")?;
    let b = offsets[1].as_u64().context("tensor end")?;
    let width = match dtype { "U32" | "F32" => 4, "F16" => 2, "U8" => 1, _ => unreachable!() };
    let size = shape.iter().try_fold(width, |n: usize, &x| n.checked_mul(x)).context("tensor size overflow")?;
    ensure!(b.checked_sub(a) == Some(size as u64) && b <= (bytes.len() - start) as u64, "invalid tensor extent");
    Ok(&bytes[start + a as usize..start + b as usize])
}
fn u32s(bytes: &[u8]) -> Vec<u32> {
    bytes.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect()
}
fn floats(bytes: &[u8]) -> Vec<f64> {
    bytes.chunks_exact(4).map(|b| f64::from(f32::from_le_bytes(b.try_into().unwrap()))).collect()
}

pub fn load(root: &Path, manifest: &Value) -> Result<Reference> {
    load_inner(root, manifest, false)
}

/// Explicit mock-test-only loader for `non_quality_constructed_fixture: true` `longctx-v1` datasets.
/// Real loaders (`load`, `load_cached`, `download`) always refuse constructed fixtures fail-closed.
pub fn load_constructed_fixture_for_mock_test(root: &Path, manifest: &Value) -> Result<Reference> {
    ensure!(manifest["schema"] == LONGCTX_DATASET_SCHEMA
        && manifest.get("non_quality_constructed_fixture").and_then(Value::as_bool) == Some(true)
        && manifest.get("publication_status").and_then(Value::as_str) == Some("CONSTRUCTED_MOCK_ONLY"),
        "mock-test loader requires a schema/2 longctx-v1 manifest with non_quality_constructed_fixture=true and publication_status=CONSTRUCTED_MOCK_ONLY");
    load_inner(root, manifest, true)
}

fn load_inner(root: &Path, manifest: &Value, allow_constructed_fixture: bool) -> Result<Reference> {
    let schema = manifest["schema"].as_str().unwrap_or("");
    let is_longctx = match schema {
        "cuteafd.fidelity.dataset/1" => {
            ensure!(manifest.get("profile").is_none(), "schema/1 dataset must not carry a profile override");
            ensure!(manifest.get("non_quality_constructed_fixture").is_none(),
                "non_quality_constructed_fixture is refused on schema/1 datasets");
            false
        }
        LONGCTX_DATASET_SCHEMA => true,
        _ => anyhow::bail!("unsupported dataset format"),
    };
    ensure!(manifest["top_k"] == 1024 && manifest["kind"] == "reference-top1024-plus-tail",
        "unsupported dataset format");
    let panel: Value = serde_json::from_slice(&checked(root, "windows.json", manifest["windows_sha256"].as_str().context("windows hash")?)?)?;
    let qualification: Value = serde_json::from_slice(&checked(root, "qualification.json", manifest["qualification_sha256"].as_str().context("qualification hash")?)?)?;
    ensure!(panel["set_sha256"] == manifest["set_sha256"] && qualification["set_sha256"] == manifest["set_sha256"],
        "mismatched dataset set");
    if is_longctx {
        validate_longctx_dataset(manifest, &panel, &qualification, allow_constructed_fixture)?;
    } else {
        ensure!(qualification["qualifies"] == true, "unqualified or mismatched dataset set");
        qualification_label(&qualification, manifest)?;
        if matches!(qualification["kind"].as_str(), Some("reference" | "reference_only")) {
            ensure!(panel["checkpoint"] == manifest["checkpoint"]
                && manifest["checkpoint"] == manifest["root_checkpoint"]["id"],
                "reference-only panel identity differs");
        }
    }
    let mut reference: Reference = serde_json::from_value(json!({
        "name": manifest["config"],
        "models": [manifest["checkpoint"]],
        "vocab": manifest["vocab"],
        "expect": manifest["expect"],
        "schema": "cuteafd.fidelity.reference/2",
        "profile": if is_longctx { json!(LONGCTX_PROFILE) } else { Value::Null },
        "checkpoint": manifest["checkpoint"],
        "set_sha256": manifest["set_sha256"],
        "quick_windows": panel["quick_windows"],
    }))?;
    let files = manifest["files"].as_array().context("tensor files")?;
    let windows = panel["windows"].as_array().context("panel windows")?;
    ensure!(files.len() == windows.len(), "dataset window coverage differs");
    for raw in windows {
        let matches: Vec<_> = files.iter().filter(|e| e["window"] == raw["id"]).collect();
        ensure!(matches.len() == 1, "missing or duplicate tensor window");
        let entry = matches[0];
        let bytes = checked(root, entry["path"].as_str().context("tensor path")?, entry["sha256"].as_str().context("tensor hash")?)?;
        ensure!(entry["bytes"].as_u64() == Some(bytes.len() as u64), "tensor byte length differs");
        let mut value = raw.clone(); value["positions"] = json!([]); value["top_k"] = json!(1024);
        let mut window: Window = serde_json::from_value(value)?;
        let n = window.tokens.len().checked_sub(window.score_from).context("invalid score start")?;
        ensure!(n == 512 && entry["shape"] == json!([n,1024]), "dataset scored row count differs");
        let positions = u32s(tensor(&bytes, "positions", "U32", &[n])?);
        let next = u32s(tensor(&bytes, "next_token_ids", "U32", &[n])?);
        let roles = tensor(&bytes, "roles", "U8", &[n])?;
        let ids = u32s(tensor(&bytes, "top_ids", "U32", &[n,1024])?);
        let lps: Vec<_> = tensor(&bytes, "top_log_probs", "F16", &[n,1024])?.chunks_exact(2)
            .map(|b| crate::fidelity_rows::half(u16::from_le_bytes(b.try_into().unwrap()))).collect();
        let tails = floats(tensor(&bytes, "tail_log_mass", "F32", &[n])?);
        let next_lps = floats(tensor(&bytes, "next_token_log_prob", "F32", &[n])?);
        ensure!(window.roles.len() == window.tokens.len(), "invalid role coverage");
        for i in 0..n {
            let pos = positions[i] as usize;
            ensure!(pos == window.score_from + i && next[i] == window.tokens[pos]
                && roles[i] <= 1 && (roles[i] == 1) == (window.roles[pos] == "gen"), "tensor token/position/role differs");
            if is_longctx {
                ensure!(roles[i] == 1 && window.roles[pos] == "gen",
                    "longctx-v1 scored tensor row must have role == gen");
            }
            let mut mass = lps[i*1024..(i+1)*1024].to_vec(); mass.push(tails[i]);
            crate::fidelity_rows::normalize(&mut mass)?;
            let top = ids[i*1024..(i+1)*1024].iter().zip(&mass).map(|(&id,&lp)| Top {id,lp}).collect();
            window.positions.push(CompactPosition {pos,next:next[i],next_lp:next_lps[i],top,tail_lp:mass[1024]});
        }
        reference.windows.push(window);
    }
    reference.validate()?;
    if !is_longctx && matches!(qualification["kind"].as_str(), Some("reference" | "reference_only")) {
        // Coverage is exactly the set's own block counts under the sealed split rule.
        standard_layout(&reference)?;
    }
    Ok(reference)
}

fn longctx_band_for_score_from(score_from: usize) -> Result<&'static str> {
    if (LONGCTX_MIN_SCORE_FROM..LONGCTX_BAND_SPLIT).contains(&score_from) {
        Ok("16-24K")
    } else if (LONGCTX_BAND_SPLIT..=LONGCTX_MAX_SCORE_FROM).contains(&score_from) {
        Ok("24-32K")
    } else {
        anyhow::bail!("longctx-v1 score_from {score_from} outside 16384..=32256")
    }
}

fn longctx_domain_for_block(block: &str) -> Result<&'static str> {
    match block {
        "A" => Ok("long_reasoning_retrieval"),
        "B" => Ok("long_code"),
        _ => anyhow::bail!("longctx-v1 forbids block {block:?}; only blocks A and B are permitted"),
    }
}

fn validate_longctx_dataset(
    manifest: &Value,
    panel: &Value,
    qualification: &Value,
    allow_constructed_fixture: bool,
) -> Result<()> {
    use std::collections::{BTreeMap, BTreeSet};

    ensure!(manifest["profile"] == LONGCTX_PROFILE, "schema/2 dataset requires profile=longctx-v1");
    ensure!(manifest["scope_tokens"] == json!([LONGCTX_MIN_SCORE_FROM, LONGCTX_MAX_TOKENS]),
        "longctx-v1 manifest must declare scope_tokens=[16384, 32768]");
    let vocab = manifest["vocab"].as_u64().context("manifest vocab")? as usize;
    ensure!(vocab >= LONGCTX_MIN_VOCAB, "longctx-v1 requires vocab > 1024");
    ensure!(panel["family"] == manifest["family"]
        && panel["checkpoint"] == manifest["checkpoint"]
        && manifest["checkpoint"] == manifest["root_checkpoint"]["id"],
        "longctx-v1 panel family/checkpoint identity differs from manifest/root_checkpoint");
    // Fail-closed: strict family policy must recognize the declared family.
    crate::fidelity::ScoringPolicy::for_family_strict(manifest["family"].as_str())?;

    // Constructed-fixture stamp must be absent (real) or literal true across all 4 objects (mock opt-in only).
    let proof = &qualification["prefix_qualification"];
    let flags = [
        manifest.get("non_quality_constructed_fixture"),
        panel.get("non_quality_constructed_fixture"),
        qualification.get("non_quality_constructed_fixture"),
        proof.get("non_quality_constructed_fixture"),
    ];
    for flag in flags.iter().flatten() {
        ensure!(flag.as_bool() == Some(true), "non_quality_constructed_fixture must be literal true when present");
    }
    let any_constructed = flags.iter().any(|f| f.is_some());
    if any_constructed {
        ensure!(allow_constructed_fixture,
            "non_quality_constructed_fixture is refused in real dataset loading and qualification paths");
        ensure!(flags.iter().all(|f| f.and_then(Value::as_bool) == Some(true)),
            "constructed fixture requires non_quality_constructed_fixture=true across manifest, windows, qualification and prefix/2");
        ensure!(qualification.get("qualifies").and_then(Value::as_bool) == Some(false)
            && manifest.get("publication_status").and_then(Value::as_str) == Some("CONSTRUCTED_MOCK_ONLY"),
            "constructed fixture must declare qualifies=false and publication_status=CONSTRUCTED_MOCK_ONLY");
    } else {
        ensure!(qualification.get("qualifies").and_then(Value::as_bool) == Some(true)
            && manifest.get("publication_status").and_then(Value::as_str) == Some("REFERENCE"),
            "real longctx-v1 dataset requires qualifies=true and publication_status=REFERENCE");
    }

    // Explicit POLICY_EXPECT tripwires mandatory (never allow silent None -> 0.98/0.99 fallback).
    let expect: crate::reference::Expect = serde_json::from_value(manifest["expect"].clone())
        .context("invalid longctx-v1 manifest expect")?;
    let tw = expect.tripwires.as_ref().context("longctx-v1 manifest requires explicit expect.tripwires")?;
    ensure!([expect.top1_min, expect.kl_max, tw.confident_top1_min, tw.top3_min].iter().all(|x| x.is_finite())
        && (0.0..=1.0).contains(&tw.confident_top1_min) && (0.0..=1.0).contains(&tw.top3_min)
        && tw.confident_drop_margin == 0.01 && tw.top3_drop_margin == 0.005,
        "invalid longctx-v1 POLICY_EXPECT tripwire bounds");

    // Validate windows.json longctx-v1 panel geometry (W=32, 8 per cell, 100% gen, 0 block C, distinct prompts).
    ensure!(panel["schema"] == "cuteafd.fidelity.set/1" && panel["profile"] == LONGCTX_PROFILE,
        "longctx-v1 windows.json schema or profile mismatch");
    ensure!(panel["quick_windows"] == json!([]), "longctx-v1 windows.json must have empty quick_windows");
    let windows = panel["windows"].as_array().context("longctx-v1 windows")?;
    ensure!(windows.len() == LONGCTX_WINDOWS, "longctx-v1 requires exactly {LONGCTX_WINDOWS} windows");
    let files = manifest["files"].as_array().context("longctx-v1 manifest files")?;
    ensure!(files.len() == LONGCTX_WINDOWS, "longctx-v1 manifest must contain exactly {LONGCTX_WINDOWS} tensor files");

    let mut seen_ids = BTreeSet::new();
    let mut seen_prompt_ids = BTreeSet::new();
    let mut seen_prompt_hashes = BTreeSet::new();
    let mut seen_window_hashes = BTreeSet::new();
    let mut cell_counts: BTreeMap<(&str, &str), usize> = BTreeMap::new();
    let mut upper_edge_counts: BTreeMap<&str, usize> = BTreeMap::new();
    let mut has_ceiling_window = false;
    let mut parsed_windows: BTreeMap<String, (Vec<u32>, usize, &'static str)> = BTreeMap::new();

    for w in windows {
        let id = w["id"].as_str().context("window id")?;
        ensure!(!id.is_empty() && id.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-'),
            "unsafe longctx-v1 window id: {id}");
        ensure!(seen_ids.insert(id.to_owned()), "duplicate longctx-v1 window id: {id}");
        ensure!(w.get("media").is_none_or(|m| m.as_array().is_some_and(Vec::is_empty)),
            "longctx-v1 is text-only and forbids media spans");
        let block = w["block"].as_str().context("window block")?;
        let domain = longctx_domain_for_block(block)?;
        ensure!(w["domain"].as_str() == Some(domain), "longctx-v1 window {id} domain mismatches block {block}");
        let start = w["score_from"].as_u64().context("window score_from")? as usize;
        let band = longctx_band_for_score_from(start)?;
        ensure!(w["bucket"].as_str() == Some(band) && w["length_band"].as_str() == Some(band),
            "longctx-v1 window {id} bucket/length_band mismatch");
        if let Some(prompt_len) = w.get("prompt_len") {
            ensure!(prompt_len.as_u64() == Some(start as u64), "longctx-v1 window {id} prompt_len != score_from");
        }
        let tokens: Vec<u32> = serde_json::from_value(w["tokens"].clone()).context("window tokens")?;
        ensure!(tokens.len() == start + LONGCTX_SCORED_ROWS && tokens.len() <= LONGCTX_MAX_TOKENS,
            "longctx-v1 window {id} violates len(tokens) == score_from + 512 <= 32768");
        ensure!(tokens.iter().all(|&t| (t as usize) < vocab), "longctx-v1 token outside vocabulary");
        let roles = w["roles"].as_array().context("window roles")?;
        ensure!(roles.len() == tokens.len(), "longctx-v1 window {id} roles length mismatch");
        ensure!(roles[..start].iter().all(|r| r.as_str() == Some("ctx")),
            "longctx-v1 window {id} prompt roles must all be ctx");
        ensure!(roles[start..].iter().all(|r| r.as_str() == Some("gen")),
            "longctx-v1 window {id} requires 100% role == gen across all 512 scored rows");
        let prompt_id = w["source_prompt_id"].as_str().filter(|s| !s.trim().is_empty())
            .with_context(|| format!("longctx-v1 window {id} missing source_prompt_id"))?;
        ensure!(seen_prompt_ids.insert(prompt_id.to_owned()), "duplicate longctx-v1 source_prompt_id: {prompt_id}");
        let prompt_sha = canonical_tokens_sha256(&tokens[..start])?;
        if let Some(recorded) = w.get("source_prompt_sha256").and_then(Value::as_str) {
            ensure!(recorded == prompt_sha, "longctx-v1 window {id} source_prompt_sha256 mismatch");
        }
        ensure!(seen_prompt_hashes.insert(prompt_sha), "duplicate longctx-v1 prompt token sequence");
        let win_sha = canonical_tokens_sha256(&tokens)?;
        ensure!(seen_window_hashes.insert(win_sha), "duplicate longctx-v1 window token sequence");
        *cell_counts.entry((block, band)).or_insert(0) += 1;
        if start >= LONGCTX_UPPER_EDGE_SCORE_FROM {
            *upper_edge_counts.entry(block).or_insert(0) += 1;
        }
        if start >= LONGCTX_CEILING_MIN_SCORE_FROM {
            has_ceiling_window = true;
        }
        parsed_windows.insert(id.to_owned(), (tokens, start, band));
    }
    for block in ["A", "B"] {
        for band in ["16-24K", "24-32K"] {
            ensure!(cell_counts.get(&(block, band)).copied().unwrap_or(0) == LONGCTX_CELL_WINDOWS,
                "longctx-v1 requires exactly {LONGCTX_CELL_WINDOWS} windows in cell ({block}, {band})");
        }
        ensure!(upper_edge_counts.get(block).copied().unwrap_or(0) >= LONGCTX_UPPER_EDGE_PER_DOMAIN,
            "longctx-v1 requires at least {LONGCTX_UPPER_EDGE_PER_DOMAIN} upper-edge windows (>=30720) in block {block}");
    }
    ensure!(has_ceiling_window, "longctx-v1 requires at least 1 ceiling window (score_from >= 32000)");

    // Validate qualification.json (strictly distinct qualification kind == "reference") and prefix/2 proof.
    ensure!(qualification["schema"] == LONGCTX_QUALIFICATION_SCHEMA
        && qualification["profile"] == LONGCTX_PROFILE
        && qualification["kind"] == "reference"
        && qualification["engine_parity"] == false
        && qualification["reference_validation"]["passed"] == true
        && qualification["reference_validation"]["engine_parity"] == false
        && qualification["reference_validation"]["set_sha256"] == manifest["set_sha256"]
        && sha256_hex(&qualification["reference_validation"]["golden_seal_sha256"], 64)
        && sha256_hex(&qualification["reference_validation"]["full_seal_sha256"], 64),
        "invalid longctx-v1 qualification.json");
    let expected_scored = (LONGCTX_WINDOWS * LONGCTX_SCORED_ROWS) as u64;
    ensure!(qualification["scored_tokens"].as_u64() == Some(expected_scored)
        && qualification["reference_validation"]["scored_tokens"].as_u64() == Some(expected_scored)
        && qualification["scored_tokens_gen"].as_u64() == Some(expected_scored)
        && qualification["scored_tokens_ctx"].as_u64() == Some(0)
        && qualification["nll_ctx"].is_null(),
        "longctx-v1 qualification requires 16,384 generated rows and 0 context rows");
    ensure!(qualification["nll"].as_f64().zip(qualification["reference_validation"]["nll"].as_f64())
        .is_some_and(|(a, b)| a.is_finite() && a >= 0.0 && b.is_finite() && (a - b).abs() <= 1e-8),
        "invalid longctx-v1 qualification NLL");

    let provenance = &qualification["reference_provenance"];
    ensure!(provenance["tokenizers"].as_str().is_some_and(|s| !s.is_empty())
        && provenance["platform"]["gpu"].as_str().is_some_and(|s| !s.is_empty())
        && provenance["mtp"] == false && provenance["use_cache"] == false
        && provenance["attention"] == "eager"
        && sha256_hex(&provenance["snapshot_identity"]["snapshot_revision"], 40)
        && provenance["snapshot_identity"]["snapshot_revision"] == manifest["root_checkpoint"]["revision"]
        && provenance["snapshot_identity"]["checkpoint"] == manifest["root_checkpoint"]["id"]
        && sha256_hex(&provenance["snapshot_identity"]["config_sha256"], 64)
        && sha256_hex(&provenance["snapshot_identity"]["tokenizer_sha256"], 64)
        && provenance["source_pin"].as_object().is_some_and(|m| !m.is_empty()),
        "incomplete longctx-v1 reference provenance");
    if let Some(panel_snap) = panel.get("reference_snapshot") {
        ensure!(panel_snap == &provenance["snapshot_identity"],
            "longctx-v1 reference_provenance.snapshot_identity differs from panel reference_snapshot");
    }
    if !any_constructed {
        let rv = &qualification["reference_validation"];
        ensure!(rv["schema"] == "cuteafd.fidelity.reference-validation/2"
            && rv["profile"] == LONGCTX_PROFILE
            && rv.get("prefix2_raw_verified").and_then(Value::as_bool) == Some(true)
            && sha256_hex(&rv["prefix2_proof_sha256"], 64),
            "real longctx-v1 qualification requires raw-verified reference-validation/2 prefix/2 metadata");
    }

    validate_longctx_prefix2(proof, manifest, provenance, &parsed_windows, vocab)?;
    Ok(())
}

fn validate_longctx_prefix2(
    proof: &Value,
    manifest: &Value,
    provenance: &Value,
    parsed_windows: &std::collections::BTreeMap<String, (Vec<u32>, usize, &'static str)>,
    vocab: usize,
) -> Result<()> {
    ensure!(proof["schema"] == LONGCTX_PREFIX_SCHEMA
        && proof["profile"] == LONGCTX_PROFILE
        && proof["passed"] == true
        && proof["finite"] == true
        && proof["fixed_rows"] == 128
        && proof["vocab"].as_u64() == Some(vocab as u64)
        && proof["family"] == manifest["family"]
        && proof["set_sha256"] == manifest["set_sha256"]
        && proof["snapshot_identity"] == provenance["snapshot_identity"]
        && proof["source_pin"] == provenance["source_pin"],
        "invalid cuteafd.fidelity.prefix/2 top-level provenance");
    let bands = proof["bands"].as_object().context("prefix/2 missing bands object")?;
    ensure!(bands.len() == 2 && bands.contains_key("16-24K") && bands.contains_key("24-32K"),
        "prefix/2 must cover exact bands 16-24K and 24-32K");
    for (band, min_canonical) in [
        ("16-24K", LONGCTX_BAND1_PROOF_MIN_CANONICAL_SCORE_FROM),
        ("24-32K", LONGCTX_BAND2_PROOF_MIN_CANONICAL_SCORE_FROM),
    ] {
        let entry = &bands[band];
        let src_id = entry["source_window"].as_str().context("prefix/2 band source_window")?;
        let (tokens, canonical_score_from, src_band) = parsed_windows.get(src_id)
            .with_context(|| format!("prefix/2 {band} references unknown window {src_id}"))?;
        ensure!(*src_band == band, "prefix/2 {band} source_window {src_id} is in band {src_band}");
        ensure!(*canonical_score_from >= min_canonical,
            "prefix/2 {band} canonical_score_from {canonical_score_from} below band-contained floor {min_canonical}");
        let l_ext = tokens.len();
        let l_short = l_ext.checked_sub(LONGCTX_PROOF_SHIFT).context("prefix/2 l_short underflow")?;
        let proof_score_from = l_short.checked_sub(LONGCTX_SCORED_ROWS).context("prefix/2 proof_score_from underflow")?;
        ensure!(l_ext <= LONGCTX_MAX_TOKENS && longctx_band_for_score_from(proof_score_from)? == band,
            "prefix/2 {band} proof_score_from escapes band");
        let full_sha = canonical_tokens_sha256(tokens)?;
        let short_sha = canonical_tokens_sha256(&tokens[..l_short])?;
        let ext_sha = canonical_tokens_sha256(&tokens[..l_ext])?;
        ensure!(entry["length_band"] == band
            && entry["source_window_tokens_sha256"] == full_sha
            && entry["canonical_score_from"].as_u64() == Some(*canonical_score_from as u64)
            && entry["proof_score_from"].as_u64() == Some(proof_score_from as u64)
            && entry["lengths"] == json!([l_short, l_ext])
            && entry["slice_tokens_sha256"] == json!([short_sha, ext_sha])
            && entry["rows"].as_u64() == Some(LONGCTX_SCORED_ROWS as u64)
            && entry["vocab"].as_u64() == Some(vocab as u64)
            && entry["fixed_rows"] == 128
            && entry["passed"] == true
            && entry["finite"] == true
            && entry["different_rows"] == json!([])
            && entry["argmax_disagreements"] == 0
            && entry["logits_sha256"].as_array().is_some_and(|a| a.len() == 2 && a.iter().all(|h| sha256_hex(h, 64))),
            "prefix/2 {band} proof failed or mismatched literal prefix slice evidence");
    }
    let lb = &proof["longest_boundary"];
    let max_len = parsed_windows.values().map(|(t, _, _)| t.len()).max().unwrap_or(0);
    let lb_id = lb["source_window"].as_str().context("prefix/2 longest_boundary source_window")?;
    let (lb_tokens, lb_start, _) = parsed_windows.get(lb_id)
        .with_context(|| format!("prefix/2 longest_boundary unknown window {lb_id}"))?;
    ensure!(lb_tokens.len() == max_len && max_len <= LONGCTX_MAX_TOKENS,
        "prefix/2 longest_boundary must reference a longest canonical window (<= 32768)");
    ensure!(lb["source_window_tokens_sha256"] == canonical_tokens_sha256(lb_tokens)?
        && lb["canonical_score_from"].as_u64() == Some(*lb_start as u64)
        && lb["length"].as_u64() == Some(max_len as u64)
        && lb["rows"].as_u64() == Some(LONGCTX_SCORED_ROWS as u64)
        && lb["vocab"].as_u64() == Some(vocab as u64)
        && lb["passed"] == true
        && lb["finite"] == true
        && lb["bit_exact"] == true
        && lb["different_rows"] == json!([])
        && lb["argmax_disagreements"] == 0
        && sha256_hex(&lb["logits_sha256"], 64),
        "prefix/2 longest_boundary proof failed or mismatched provenance");
    Ok(())
}

// Independent MiniMax decoder/harness and upstream arithmetic source pins.
const MINIMAX_SOURCE_DIGESTS: [&str; 7] = ["model_sha256", "golden_sha256", "shape_invariant_sha256",
    "fidelity_windows_sha256", "transformers_sources_sha256", "vllm_sources_sha256", "cache_programs_sha256"];

fn inkling_reference_sources(provenance: &Value, manifest: &Value) -> bool {
    let hash = |v: &Value, n| v.as_str().is_some_and(|s| s.len() == n
        && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)));
    let source = &provenance["source_pin"];
    let identity = &provenance["snapshot_identity"];
    let helper = &provenance["official_forward"];
    let upstreams = [("vllm", "d664cd1e96052857aea2aa844eeba571c24758b4", 13),
        ("sglang", "ec5e7ff575beb33e54509fe01934d6a4483b5830", 8)];
    let upstream_valid = upstreams.iter().all(|(name, revision, count)|
        source[*name]["revision"] == *revision
            && source[*name]["files"].as_object().is_some_and(|files|
                files.len() == *count && files.values().all(|value| hash(value, 64))));
    let helper_sources = ["test_attention.py", "test_core_ops.py", "test_moe.py"];
    let helpers_valid = helper_sources.iter().all(|name| {
        let key = format!("tests/models/inkling2/{name}");
        hash(&source["vllm"]["files"][&key], 64)
            && helper["upstream"]["files"][&key] == source["vllm"]["files"][&key]
    });
    let intermediates_valid = [0, 5].iter().all(|index| {
        let mut names = vec!["static_conv", "l2_clip", "relative_attention_sink_gate",
            "route_choice_scores", "route_gamma", "dequant_4608", "dequant_2304"];
        if *index == 5 { names.push("dynamic_conv"); }
        names.iter().all(|name| {
            let check = &helper["measurements"][format!("layer{index}/{name}")];
            check["calls"].as_u64().is_some_and(|n| n > 0)
                && check["max_abs"].as_f64().is_some_and(|error| error.is_finite()
                    && error >= 0.0 && error <= if *name == "relative_attention_sink_gate" { 2e-5 } else { 0.0 })
        })
    });
    manifest["root_checkpoint"]["id"] == "thinkingmachines/Inkling-2-Small-MXFP8"
        && identity["snapshot_revision"] == "3febc62259ee92ea36e2fb6e8303371c4eb3922c"
        && manifest["vocab"] == 200058
        && provenance["source_identity_provider"] == "families.inkling2.golden"
        && ["reference_adapter_sha256", "reference_runner_sha256", "arithmetic_sources_sha256",
            "shape_invariant_sha256"].iter().all(|key| hash(&source[key], 64))
        && ["config.json", "hf_quant_config.json", "model.safetensors.index.json"].iter()
            .all(|key| hash(&source["snapshot"][key], 64))
        && source["snapshot"]["config.json"] == identity["config_sha256"]
        && upstream_valid && helpers_valid && intermediates_valid
        && hash(&provenance["harness_commit"], 40)
        && helper["passed"] == true && helper["panel_diagnostic_only"] == false
        && helper["panel_set_sha256"] == manifest["set_sha256"]
        && helper["reference_adapter_sha256"] == source["reference_adapter_sha256"]
        && helper["revision"] == identity["snapshot_revision"]
        && helper["upstream"]["revision"] == source["vllm"]["revision"]
        && helper["window"].as_str().is_some_and(|name| !name.is_empty())
        && helper["tokens"].as_u64().is_some_and(|n| (640..=16384).contains(&n))
        && ["window_tokens_sha256", "evidence_sha256", "log_sha256"].iter()
            .all(|key| hash(&helper[key], 64))
        && hash(&helper["helper_harness_commit"], 40)
}

pub(crate) const INKLING2_MINI_ROOT: &str = "thinkingmachines/Inkling-2-Mini";
const INKLING2_MINI_ROOT_REVISION: &str = "7a67ae2314b44ef05c87fd1d4d311c58aaeb18f6";

fn inkling_mini_reference_sources(provenance: &Value, manifest: &Value) -> bool {
    let sha256 = |value: &Value| value.as_str().is_some_and(|s| s.len() == 64
        && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)));
    let source = &provenance["source_pin"];
    let snapshot = &source["snapshot"];
    let identity = &provenance["snapshot_identity"];
    manifest["root_checkpoint"]["id"] == INKLING2_MINI_ROOT
        && manifest["root_checkpoint"]["revision"] == INKLING2_MINI_ROOT_REVISION
        && source["revision"] == INKLING2_MINI_ROOT_REVISION && manifest["vocab"] == 200058
        && provenance["source_identity_provider"] == "families.inkling2_mini.golden"
        && source["transformers"]["revision"] == "89c632fd826f68ecadd176320e9b2c070918f4f2"
        && source["vllm"]["revision"] == "a0c1f162f4ded00f0f40928698b4b5816f4d3bd7"
        && source["sglang"]["revision"] == "daba437630ff7c1e02a9b1d88a7d8414376acff7"
        && ["reference_adapter_sha256", "reference_runner_sha256", "inkling_primitives_sha256",
            "shape_invariant_sha256"].iter().all(|key| sha256(&source[*key]))
        && snapshot["config.json"] == identity["config_sha256"]
        && snapshot["hf_quant_config.json"] == "7c656207d3ce37879c7be209a036b0dde43bf01f78159bff06880b868ed57143"
        && snapshot["model.safetensors.index.json"] == "c1631065b7b00787993522dddc66a68b3abee869192977fb3dcb796e63bc5838"
}

const HY4_ROOT: &str = "tencent/Hy4-flash";
const HY4_ROOT_REVISION: &str = "d88c9dfd96ba4f2e6b92adba0b8e8f1c8696f959";
const HY4_UPSTREAM: &str = "c2ec850510a37978ea83df226589623d5f2be776";
const HY4_SOURCE_FILES: [(&str, &str); 3] = [
    ("models/hy_v4_flash/modeling_hy_v4_flash.py", "43341929e4bec215c224fc837b24b534b4de41954992673a0655a65060e38b9b"),
    ("models/hy_v4_flash/configuration_hy_v4_flash.py", "dc62bd7c6bc8f57375d3f71cf4eb861e3a36887d57cd75f6b11752fcf04256cf"),
    ("conversion_mapping.py", "dcb88ad0abf0859b27e7494c1030271740da863981bffebf19d62e470545fc90"),
];

fn hy4_reference_sources(provenance: &Value, manifest: &Value) -> bool {
    let source = &provenance["source_pin"];
    let evidence = &provenance["gates"]["upstream_preflight"];
    let numeric_check = |value: &Value| value.as_f64().is_some_and(|x| (0.0..=1e-4).contains(&x));
    let three_prompts = |value: &Value| value.as_array().is_some_and(|values|
        values.len() == 3 && values.iter().all(numeric_check));
    let sha256 = |value: &Value| value.as_str().is_some_and(|s| s.len() == 64 &&
        s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)));
    manifest["root_checkpoint"]["id"] == HY4_ROOT
        && manifest["root_checkpoint"]["revision"] == HY4_ROOT_REVISION
        && manifest["vocab"] == 120832
        && provenance["source_identity_provider"] == "families.hy4_flash.golden"
        && source["checkpoint"] == HY4_ROOT && source["revision"] == HY4_ROOT_REVISION
        && source["transformers_revision"] == HY4_UPSTREAM
        && source["config_sha256"] == provenance["snapshot_identity"]["config_sha256"]
        && ["config_sha256", "index_sha256", "model_sha256", "golden_sha256", "sources_sha256", "layer_major_sha256"]
            .iter().all(|key| sha256(&source[*key]))
        && HY4_SOURCE_FILES.iter().all(|(path, digest)| source["transformers_files"][*path] == *digest)
        && evidence["passed"] == true && evidence["source_pin"] == *source
        && three_prompts(&evidence["truncated_logit_relative_l2"])
        && three_prompts(&evidence["full_logit_relative_l2"])
        && evidence["layers"].as_array().is_some_and(|layers| layers.len() == 42
            && layers.iter().enumerate().all(|(i, layer)| layer["layer"] == i
                && three_prompts(&layer["same_input_relative_l2"]))
            && numeric_check(&layers[0]["active_indexer_relative_l2"]))
}

const HY4_FULL_ROOT: &str = "tencent/Hy4";
const HY4_FULL_ROOT_REVISION: &str = "c10c0de5b6f850703fb0a90e65d1c32b558b9167";
const HY4_FULL_UPSTREAM: &str = "2f1bc5e321b9a736200a590d6e7743ccdeb60772";
const HY4_FULL_SOURCE_FILES: [(&str, &str); 3] = [
    ("models/hy_v4/modeling_hy_v4.py", "29673975dbea3d41e64904019926dd3a71d0acfa1e17232423096515247a1fd3"),
    ("models/hy_v4/configuration_hy_v4.py", "d55ed3d35a4faf0c1f7a3f8334a4a97729463f48b0365d2751f8aba767e3cad0"),
    ("conversion_mapping.py", "6e4085f1c941c55b4d12cdddcbb6134a683fe3639af853988bcb1c026ac2d88c"),
];

fn hy4_full_reference_sources(provenance: &Value, manifest: &Value) -> bool {
    let source = &provenance["source_pin"];
    let evidence = &provenance["gates"]["upstream_preflight"];
    let numeric_check = |value: &Value| value.as_f64().is_some_and(|x| (0.0..=1e-4).contains(&x));
    let three_prompts = |value: &Value| value.as_array().is_some_and(|values|
        values.len() == 3 && values.iter().all(numeric_check));
    let sha256 = |value: &Value| value.as_str().is_some_and(|s| s.len() == 64 &&
        s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)));
    manifest["root_checkpoint"]["id"] == HY4_FULL_ROOT
        && manifest["root_checkpoint"]["revision"] == HY4_FULL_ROOT_REVISION
        && manifest["vocab"] == 120832
        && provenance["source_identity_provider"] == "families.hy4.golden"
        && source["checkpoint"] == HY4_FULL_ROOT && source["revision"] == HY4_FULL_ROOT_REVISION
        && source["transformers_revision"] == HY4_FULL_UPSTREAM
        && source["config_sha256"] == provenance["snapshot_identity"]["config_sha256"]
        && ["config_sha256", "index_sha256", "common_sha256", "model_sha256", "golden_sha256",
            "sources_sha256", "layer_major_sha256"].iter().all(|key| sha256(&source[*key]))
        && HY4_FULL_SOURCE_FILES.iter().all(|(path, digest)| source["transformers_files"][*path] == *digest)
        && evidence["passed"] == true && evidence["source_pin"] == *source
        && three_prompts(&evidence["truncated_logit_relative_l2"])
        && three_prompts(&evidence["full_logit_relative_l2"])
        && evidence["layers"].as_array().is_some_and(|layers| layers.len() == 78
            && layers.iter().enumerate().all(|(i, layer)| layer["layer"] == i
                && three_prompts(&layer["same_input_relative_l2"]))
            && numeric_check(&layers[1]["active_indexer_relative_l2"])
            && numeric_check(&layers[2]["active_indexer_relative_l2"]))
}

pub(crate) const ERNIE55_FLASH_ROOT: &str = "baidu/ERNIE-5.5-Flash-Preview-BF16";
const ERNIE55_FLASH_ROOT_REVISION: &str = "33a9925b17506c5ff57accac2b31a6520c951c4e";
const ERNIE55_FLASH_VLLM_ERNIE_FILES: [(&str, &str); 7] = [
    ("src/vllm_ernie/models/ernie5_5/config.py", "f16d057b11bd8b8e920259657b41651d003908f99ff8aff4a94118a4912c343d"),
    ("src/vllm_ernie/models/ernie5_5/mhc.py", "02d9cf6c7789d77e655e0c2aea57e64c72ae03e717543e965a36bb83d3aab9f5"),
    ("src/vllm_ernie/models/ernie5_5/nvidia/model.py", "5ed1b6d243472f75cc13154a84f89a61e8db79ef875f49312812e69f40fe4473"),
    ("src/vllm_ernie/models/ernie5_5/nvidia/attention.py", "c01daadbef2df1263e158d7139f4046d1cbcadc6e7e088249c231fb4362989f5"),
    ("src/vllm_ernie/models/ernie5_5/nvidia/moe.py", "da723ed088ed7ed1552edf7756f5a85dd6989b1bfd41b34d7e4653609d591d74"),
    ("src/vllm_ernie/models/ernie5_5/nvidia/flashindexer.py", "e56618630aaf5d7ecafa7dde2fe405caaaa5a9b54264c323786f16ce7980f1fb"),
    ("src/vllm_ernie/models/ernie5_5/nvidia/dspark.py", "1b962cd4f74f9c48d701bab370b5502f9764aa72a716a4a186b32ecfd124f929"),
];
const ERNIE55_FLASH_SGLANG_FILES: [(&str, &str); 4] = [
    ("python/sglang/srt/configs/ernie55.py", "1f9e2a3cb1cb8f09a8343b96a2381459864ec9592e86a75265abf46069647af9"),
    ("python/sglang/srt/models/ernie55.py", "b68b2b722bf0f2d8ce77955823491a00337d25b1e388ea118e9ed893fa972957"),
    ("python/sglang/srt/models/ernie55_dspark.py", "865b72142d6c4f3da25ba5520f4474f864dc03726c3f331fa3c70123aa225bd8"),
    ("python/sglang/srt/layers/attention/ernie55_backend.py", "01e8beae23aa871f9d606dd51506033f4bf657247d2d7d7bbff538075ae5dc6e"),
];

fn ernie55_flash_reference_sources(provenance: &Value, manifest: &Value) -> bool {
    let source = &provenance["source_pin"];
    let sha256 = |value: &Value| value.as_str().is_some_and(|s| s.len() == 64 &&
        s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)));
    manifest["root_checkpoint"]["id"] == ERNIE55_FLASH_ROOT
        && manifest["root_checkpoint"]["revision"] == ERNIE55_FLASH_ROOT_REVISION
        && manifest["vocab"] == 201216
        && provenance["source_identity_provider"] == "families.ernie55_flash.golden"
        && source["checkpoint"] == ERNIE55_FLASH_ROOT && source["revision"] == ERNIE55_FLASH_ROOT_REVISION
        && source["vllm_ernie_revision"] == "ba322a5634f91d3e6f96ae711df72ddaf3c38b6e"
        && source["vllm_version"] == "0.32.0"
        && source["sglang_revision"] == "5ff04f14f46ac86072e8d2596faa8a734b6f1133"
        && source["config_sha256"] == provenance["snapshot_identity"]["config_sha256"]
        && source["index_sha256"] == "c66d18a9144f65af4ab10c33d40ff2df4720aa2bf58b27a71d2c6340baaf12f2"
        && source["flashindexer_sha256"] == "44fd87744c1546365eded8ca9131d6b4e0e250330a824b4a772daae949013fd2"
        && ["config_sha256", "index_sha256", "flashindexer_sha256", "common_sha256",
            "model_sha256", "golden_sha256", "sources_sha256", "layer_major_sha256"]
            .iter().all(|key| sha256(&source[*key]))
        && ERNIE55_FLASH_VLLM_ERNIE_FILES.iter().all(|(path, digest)| source["vllm_ernie_files"][*path] == *digest)
        && ERNIE55_FLASH_SGLANG_FILES.iter().all(|(path, digest)| source["sglang_files"][*path] == *digest)
}

fn qualification_label(qualification: &Value, manifest: &Value) -> Result<&'static str> {
    ensure!(qualification["set_sha256"] == manifest["set_sha256"] && qualification["qualifies"] == true,
        "unqualified or mismatched dataset set");
    if matches!(qualification["kind"].as_str(), Some("reference" | "reference_only")) {
        let proof = &qualification["prefix_qualification"];
        let provenance = &qualification["reference_provenance"];
        ensure!(qualification["schema"] == "cuteafd.fidelity.qualification/1"
            && qualification["engine_parity"] == false && qualification["reference_validation"]["passed"] == true
            && qualification["reference_validation"]["engine_parity"] == false
            && qualification["reference_validation"]["set_sha256"] == manifest["set_sha256"],
            "invalid reference-only validation");
        ensure!(proof["passed"] == true && proof["finite"] == true && proof["rows"] == 512
            && proof["different_rows"] == json!([]) && proof["argmax_disagreements"] == 0
            && proof["set_sha256"] == manifest["set_sha256"]
            && proof["snapshot_identity"] == provenance["snapshot_identity"]
            && provenance["snapshot_identity"]["checkpoint"] == manifest["root_checkpoint"]["id"],
            "invalid reference-only prefix evidence");
        let hash = |v: &Value, n| v.as_str().is_some_and(|s| s.len() == n && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)));
        let source = &provenance["source_pin"];
        let source_valid = if manifest["family"] == "step5" {
            let launch = &provenance["sparse_attention_launch"];
            manifest["root_checkpoint"]["id"] == "stepfun-ai/Step-5-Preview-BF16"
                && source["revision"] == manifest["root_checkpoint"]["revision"]
                && ["model_sha256", "kernel_sha256", "vision_encoder_sha256", "transformers_source_tree_sha256"]
                    .iter().all(|key| hash(&source[key], 64))
                && hash(&source["transformers_revision"], 40)
                && launch["official_launch_configuration"] == false && launch["num_stages"] == 1
                && launch["block_regions"] == 16 && launch["kernel"] == "_sparse_attn_prefill_kernel"
                && manifest["reference_execution"]["sparse_attention_launch"] == *launch
        } else if manifest["family"] == "hy4_flash" {
            hy4_reference_sources(provenance, manifest)
        } else if manifest["family"] == "hy4" {
            hy4_full_reference_sources(provenance, manifest)
        } else if manifest["family"] == "ernie55_flash" {
            ernie55_flash_reference_sources(provenance, manifest)
        } else if manifest["family"] == "inkling2" {
            inkling_reference_sources(provenance, manifest)
        } else if manifest["family"] == "inkling2_mini" {
            inkling_mini_reference_sources(provenance, manifest)
        } else if manifest["family"] == "deepseek_v41" {
            // The checkpoint's own inference/model.py, the kernel emulation and the harness.
            source["revision"] == manifest["root_checkpoint"]["revision"]
                && ["model_py_sha256", "kernel_torch_sha256", "golden_sha256", "inference_config_sha256"]
                    .iter().all(|key| hash(&source[key], 64))
        } else if manifest["family"] == "kimi_k3" || manifest["family"] == "kimi_k31" {
            let padding = &provenance["gates"]["kda_a_log_zero_padding"];
            // The native 93-layer decoder has 69 KDA layers with 32 unused F32 heads.
            let expected: std::collections::BTreeSet<_> = (0..92).filter(|i| i % 4 != 3)
                .map(|i| format!("language_model.model.layers.{i}.self_attn.A_log")).collect();
            let padding_valid = padding["active_heads"] == 96
                && padding["layers"].as_array().is_some_and(|layers| {
                    let names: std::collections::BTreeSet<_> = layers.iter()
                        .filter_map(|entry| entry["tensor"].as_str().map(str::to_owned)).collect();
                    layers.len() == expected.len() && names == expected && layers.iter().all(|entry|
                        entry["stored_shape"] == json!([128]) && entry["loaded_shape"] == json!([96])
                        && entry["tail_shape"] == json!([32]) && entry["tail_dtype"] == "F32"
                        && entry["tail_bitwise_zero"] == true
                        && entry["tail_sha256"] == digest(&[0u8; 32 * 4]))
                });
            let k31 = manifest["family"] == "kimi_k31";
            let decoder = if k31 { &source["base_decoder"] } else { source };
            let decoder_valid = ["configuration_kimi_k3_sha256", "modeling_kimi_k3_sha256", "modeling_kimi_linear_sha256"]
                .iter().all(|key| hash(&decoder[key], 64));
            let dsa_valid = !k31 || {
                let upstream = &source["upstream"];
                source["checkpoint"] == "moonshotai/Kimi-K3.1-Pro"
                    && source["revision"] == "6d0a0202956796543364d666ab19c6ad1a494ee1"
                    && decoder["checkpoint"] == "moonshotai/Kimi-K3"
                    && decoder["revision"] == "f831ab66814297da540d832a5235f8e904f29d06"
                    && provenance["transformers"] == "4.57.6"
                    && ["dsa_adapter_sha256", "indexer_ops_sha256", "shape_invariant_sha256"]
                        .iter().all(|key| hash(&source[key], 64))
                    && [("vllm", "4414f472fb1dd5722b6468c2057943a8c45f83dc", 2),
                        ("sglang", "1305b1830a1285fdfa9e4f6dbe40f51563d5576e", 3)]
                        .iter().all(|(name, revision, count)| upstream[*name]["revision"] == *revision
                            && upstream[*name]["files"].as_object().is_some_and(|files|
                                files.len() == *count && files.values().all(|value| hash(value, 64))))
            };
            manifest["root_checkpoint"]["id"] == if k31 { "moonshotai/Kimi-K3.1-Pro" } else { "moonshotai/Kimi-K3" }
                && source["revision"] == manifest["root_checkpoint"]["revision"]
                && ["reference_adapter_sha256", "reference_runner_sha256", "fla_source_sha256",
                    "transformers_source_sha256", "compressed_tensors_source_sha256"]
                    .iter().all(|key| hash(&source[key], 64))
                && decoder_valid && dsa_valid && padding_valid
        } else if manifest["family"] == "minimax_m3" {
            manifest["root_checkpoint"]["id"] == "MiniMaxAI/MiniMax-M3.1-Flash"
                && source["revision"] == manifest["root_checkpoint"]["revision"]
                && ["transformers_revision", "vllm_revision"].iter().all(|key| hash(&source[key], 40))
                && MINIMAX_SOURCE_DIGESTS.iter().all(|key| hash(&source[key], 64))
        } else if manifest["family"] == "muse_spark" || manifest["family"] == "mistral_large4" {
            // Official transformers 5.22.1 modeling (pinned file hashes), our adapter and runner.
            let family = manifest["family"].as_str().unwrap_or_default();
            let modeling = format!("modeling_{family}_sha256");
            let configuration = format!("configuration_{family}_sha256");
            source["revision"] == manifest["root_checkpoint"]["revision"]
                && source["checkpoint"] == manifest["root_checkpoint"]["id"]
                && source["transformers"] == "5.22.1"
                && [modeling.as_str(), configuration.as_str(), "masking_utils_sha256", "reference_adapter_sha256",
                    "layer_major_sha256", "golden_sha256"].iter().all(|key| hash(&source[*key], 64))
        } else {
            hash(&source["modeling_sha256"], 64) && hash(&source["source_tree_sha256"], 64)
        };
        // The independent Inkling adapter pins multiple upstream trees, not one model.py revision.
        let source_revision = if manifest["family"] == "inkling2" {
            &provenance["snapshot_identity"]["snapshot_revision"]
        } else { &source["revision"] };
        ensure!(source_valid && hash(source_revision, 40)
            && provenance["tokenizers"].as_str().is_some_and(|s| !s.is_empty())
            && provenance["platform"]["gpu"].as_str().is_some_and(|s| !s.is_empty())
            && provenance["mtp"] == false && provenance["use_cache"] == false
            && provenance["attention"] == "eager"
            && proof["fixed_rows"] == 128 && proof["vocab"] == manifest["vocab"]
            && hash(&provenance["snapshot_identity"]["snapshot_revision"], 40)
            && provenance["snapshot_identity"]["snapshot_revision"] == manifest["root_checkpoint"]["revision"]
            && hash(&provenance["snapshot_identity"]["config_sha256"], 64)
            && hash(&provenance["snapshot_identity"]["tokenizer_sha256"], 64)
            && hash(&qualification["reference_validation"]["golden_seal_sha256"], 64)
            && hash(&qualification["reference_validation"]["full_seal_sha256"], 64)
            && proof["lengths"] == json!([576, 640]) && proof["score_from"] == 64
            && proof["logits_sha256"].as_array().is_some_and(|a| a.len() == 2 && a.iter().all(|h| hash(h, 64)))
            // Every window scores 512 rows; the set's own window count fixes the total.
            && manifest["files"].as_array().is_some_and(|files| files.len() >= 64
                && qualification["scored_tokens"] == json!(512 * files.len()))
            && qualification["reference_validation"]["scored_tokens"] == qualification["scored_tokens"]
            && qualification["reference_validation"]["nll"].as_f64().zip(qualification["nll"].as_f64())
                .is_some_and(|(a, b)| a.is_finite() && (a - b).abs() <= 1e-8)
            && qualification["nll"].as_f64().is_some_and(|x| x.is_finite() && x >= 0.0),
            "incomplete reference-only provenance");
        return Ok(if qualification["kind"] == "reference_only" { "reference-only qualified" } else { "reference" });
    }
    ensure!(qualification["kind"].is_null() || qualification["kind"] == "paired", "unknown qualification kind");
    for shape in ["decode", "prefill"] {
        ensure!(qualification["shapes"][shape]["qualifies"] == true
            && qualification["shapes"][shape]["pass_verdict"] == qualification["shapes"][shape]["original_pass"],
            "dataset lacks paired qualification for {shape}");
        for metric in ["delta_difference", "bound_difference"] {
            let difference = qualification["shapes"][shape][metric].as_f64().context("qualification difference")?;
            ensure!(difference.is_finite() && difference.abs() <= 1e-4,
                "dataset compact qualification exceeds 1e-4 nat for {shape}/{metric}");
        }
    }
    Ok("paired qualified")
}

#[cfg(test)]
mod tests {
    #[test]
    fn qwen4_rejects_index_matching_corrupt_manifest_in_both_loaders() {
        let cache = tempfile::tempdir().unwrap();
        let publication = cache.path().join(REPOSITORY.replace('/', "--")).join(QWEN_REVISION);
        let directory = publication.join(QWEN_CONFIG);
        std::fs::create_dir_all(&directory).unwrap();
        // A truncated manifest and an index that endorses its bytes must still fail the independent pin.
        let truncated = b"{";
        std::fs::write(directory.join("manifest.json"), truncated).unwrap();
        let index = serde_json::json!({"schema": "cuteafd.fidelity.configs/1", "configs": [{
            "name": QWEN_CONFIG, "path": format!("{QWEN_CONFIG}/manifest.json"), "sha256": digest(truncated)
        }]});
        std::fs::write(publication.join("configs.json"), serde_json::to_vec(&index).unwrap()).unwrap();

        assert_eq!(pinned_manifest_sha256(REPOSITORY, QWEN_REVISION, QWEN_CONFIG), Some(QWEN_MANIFEST_SHA256));
        let cached = load_cached(cache.path(), REPOSITORY, QWEN_REVISION, QWEN_CONFIG).unwrap_err();
        let fetched = download(&ureq::Agent::new(), cache.path(), REPOSITORY, QWEN_REVISION, QWEN_CONFIG).unwrap_err();
        for error in [cached, fetched] {
            assert_eq!(error.to_string(), "pinned manifest checksum differs");
        }
    }

    #[test]
    fn concurrent_store_keeps_an_identical_copy_and_refuses_a_different_one() {
        let dir = tempfile::tempdir().unwrap();
        let local = dir.path().join("cfg/windows.json");
        super::store(&local, b"same").unwrap();
        super::store(&local, b"same").unwrap();
        assert_eq!(std::fs::read(&local).unwrap(), b"same");
        assert!(super::store(&local, b"other").unwrap_err().to_string().contains("concurrent dataset download differs"));
    }

    use super::*;

    #[test]
    fn cached_publication_fallback_rejects_speculators_and_invalid_ancestry() {
        let hub = tempfile::tempdir().unwrap();
        let models = [
            ("RedHatAI/GLM-5.3-Flash-speculator.dspark-preview",
                json!({"architectures":["DSparkDraftModel"]}),
                "base_model: zai-org/GLM-5.3-Flash\nbase_model_relation: quantized", false),
            ("test/local-quant", json!({"architectures":["GlmMoeDsaForCausalLM"]}),
                "base_model: zai-org/GLM-5.3-Flash\nbase_model_relation: quantized", true),
            ("test/local-finetune", json!({"architectures":["GlmMoeDsaForCausalLM"]}),
                "base_model: zai-org/GLM-5.3-Flash\nbase_model_relation: finetune", false),
            ("test/local-merge", json!({"architectures":["GlmMoeDsaForCausalLM"]}),
                "base_model: [zai-org/GLM-5.3-Flash, Qwen/Qwen3.8-Flash-Next]\nbase_model_relation: merge", false),
        ];
        for (model, config, card, accepted) in models {
            let path = hub.path().join(format!("models--{}", model.replace('/', "--")))
                .join("snapshots/abcdef");
            std::fs::create_dir_all(&path).unwrap();
            std::fs::write(path.join("config.json"), config.to_string()).unwrap();
            std::fs::write(path.join("README.md"), format!("---\n{card}\n---\n")).unwrap();
            assert!(crate::fidelity_match::lineage_in(model, None, hub.path())
                .iter().any(|ancestor| ancestor == "zai-org/GLM-5.3-Flash"));
            assert_eq!(default_publication_in(model, hub.path()),
                accepted.then_some((GLMF_REVISION, GLMF_CONFIG)), "{model}");
        }
        assert_eq!(default_publication_in("test/not-cached", hub.path()), None);
    }

    fn kimi_reference_qualification() -> (Value, Value) {
        let revision = "a".repeat(40);
        let identity = json!({"checkpoint":"moonshotai/Kimi-K3", "snapshot_revision":revision,
            "config_sha256":"b".repeat(64), "tokenizer_sha256":"c".repeat(64)});
        let mut source = json!({"revision":revision});
        for key in ["configuration_kimi_k3_sha256", "modeling_kimi_k3_sha256", "modeling_kimi_linear_sha256",
            "reference_adapter_sha256", "reference_runner_sha256", "fla_source_sha256",
            "transformers_source_sha256", "compressed_tensors_source_sha256"] {
            source[key] = json!("d".repeat(64));
        }
        let padding: Vec<_> = (0..92).filter(|i| i % 4 != 3).map(|i| json!({
            "tensor":format!("language_model.model.layers.{i}.self_attn.A_log"),
            "stored_shape":[128], "loaded_shape":[96], "tail_shape":[32], "tail_dtype":"F32",
            "tail_bitwise_zero":true, "tail_sha256":digest(&[0u8;128])})).collect();
        let manifest = json!({"family":"kimi_k3", "set_sha256":"sealed", "vocab":163840,
            "root_checkpoint":{"id":"moonshotai/Kimi-K3", "revision":revision}, "files":vec![json!({}); 64]});
        let qualification = json!({"schema":"cuteafd.fidelity.qualification/1", "kind":"reference",
            "set_sha256":"sealed", "qualifies":true, "engine_parity":false, "nll":0.7, "scored_tokens":32768,
            "reference_validation":{"passed":true,"engine_parity":false,"set_sha256":"sealed",
                "scored_tokens":32768,"nll":0.7,"golden_seal_sha256":"e".repeat(64),"full_seal_sha256":"f".repeat(64)},
            "prefix_qualification":{"passed":true,"finite":true,"rows":512,"different_rows":[],
                "argmax_disagreements":0,"set_sha256":"sealed","snapshot_identity":identity,
                "fixed_rows":128,"vocab":163840,"lengths":[576,640],"score_from":64,
                "logits_sha256":["1".repeat(64),"2".repeat(64)]},
            "reference_provenance":{"snapshot_identity":identity,"source_pin":source,
                "tokenizers":"0.22.2","platform":{"gpu":"reference GPU"},"mtp":false,
                "use_cache":false,"attention":"eager",
                "gates":{"kda_a_log_zero_padding":{"active_heads":96,"layers":padding}}}});
        (qualification, manifest)
    }

    #[test]
    fn cached_published_qualifications_and_manifests_load() {
        fn visit(root: &Path, sets: &mut Vec<PathBuf>) {
            for entry in std::fs::read_dir(root).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() { visit(&path, sets); }
                else if path.file_name().is_some_and(|name| name == "qualification.json") {
                    sets.push(path.parent().unwrap().to_path_buf());
                }
            }
        }
        let Some(home) = std::env::var_os("HOME") else { return; };
        let cache = PathBuf::from(home).join(".cache/cuteafd/fidelity");
        if !cache.is_dir() { return; }
        let mut sets = Vec::new();
        visit(&cache, &mut sets);
        sets.sort();
        for root in sets {
            let manifest: Value = serde_json::from_slice(&std::fs::read(root.join("manifest.json")).unwrap()).unwrap();
            let qualification: Value = serde_json::from_slice(&std::fs::read(root.join("qualification.json")).unwrap()).unwrap();
            let label = qualification_label(&qualification, &manifest)
                .unwrap_or_else(|e| panic!("{}: {e}", manifest["config"]));
            let reference = load(&root, &manifest)
                .unwrap_or_else(|e| panic!("{}: {e}", manifest["config"]));
            assert!(!reference.windows.is_empty());
            eprintln!("loaded {}: {label}", manifest["config"]);
        }
    }

    #[test]
    fn hy4_requires_bound_upstream_evidence_through_all_layers() {
        let (mut qualification, mut manifest) = kimi_reference_qualification();
        manifest["family"] = json!("hy4_flash");
        manifest["vocab"] = json!(120832);
        manifest["root_checkpoint"] = json!({"id": HY4_ROOT, "revision": HY4_ROOT_REVISION});
        for path in ["reference_provenance", "prefix_qualification"] {
            qualification[path]["snapshot_identity"]["checkpoint"] = json!(HY4_ROOT);
            qualification[path]["snapshot_identity"]["snapshot_revision"] = json!(HY4_ROOT_REVISION);
        }
        qualification["prefix_qualification"]["vocab"] = json!(120832);
        let provenance = &mut qualification["reference_provenance"];
        provenance["source_identity_provider"] = json!("families.hy4_flash.golden");
        let mut source = json!({"checkpoint": HY4_ROOT, "revision": HY4_ROOT_REVISION,
            "transformers_revision": HY4_UPSTREAM});
        for key in ["index_sha256", "model_sha256", "golden_sha256", "sources_sha256", "layer_major_sha256"] {
            source[key] = json!("d".repeat(64));
        }
        source["config_sha256"] = provenance["snapshot_identity"]["config_sha256"].clone();
        source["transformers_files"] = json!(HY4_SOURCE_FILES.into_iter().collect::<std::collections::BTreeMap<_, _>>());
        let mut layers: Vec<_> = (0..42).map(|i| json!({"layer": i, "same_input_relative_l2": [0.0, 0.0, 0.0]})).collect();
        layers[0]["active_indexer_relative_l2"] = json!(1e-5);
        provenance["source_pin"] = source.clone();
        provenance["gates"] = json!({"upstream_preflight": {"passed": true, "source_pin": source,
            "truncated_logit_relative_l2": [1e-6, 1e-6, 1e-6], "full_logit_relative_l2": [1e-5, 1e-5, 1e-5],
            "layers": layers}});
        assert_eq!(qualification_label(&qualification, &manifest).unwrap(), "reference");
        qualification["reference_provenance"]["gates"]["upstream_preflight"]["layers"][41]["same_input_relative_l2"][2] = json!(0.001);
        assert!(qualification_label(&qualification, &manifest).is_err());
    }

    #[test]
    fn hy4_full_requires_bound_upstream_evidence_through_all_layers() {
        let (mut qualification, mut manifest) = kimi_reference_qualification();
        manifest["family"] = json!("hy4");
        manifest["vocab"] = json!(120832);
        manifest["root_checkpoint"] = json!({"id": HY4_FULL_ROOT, "revision": HY4_FULL_ROOT_REVISION});
        for path in ["reference_provenance", "prefix_qualification"] {
            qualification[path]["snapshot_identity"]["checkpoint"] = json!(HY4_FULL_ROOT);
            qualification[path]["snapshot_identity"]["snapshot_revision"] = json!(HY4_FULL_ROOT_REVISION);
        }
        qualification["prefix_qualification"]["vocab"] = json!(120832);
        let provenance = &mut qualification["reference_provenance"];
        provenance["source_identity_provider"] = json!("families.hy4.golden");
        let mut source = json!({"checkpoint": HY4_FULL_ROOT, "revision": HY4_FULL_ROOT_REVISION,
            "transformers_revision": HY4_FULL_UPSTREAM});
        for key in ["index_sha256", "common_sha256", "model_sha256", "golden_sha256",
            "sources_sha256", "layer_major_sha256"] {
            source[key] = json!("d".repeat(64));
        }
        source["config_sha256"] = provenance["snapshot_identity"]["config_sha256"].clone();
        source["transformers_files"] = json!(HY4_FULL_SOURCE_FILES.into_iter().collect::<std::collections::BTreeMap<_, _>>());
        let mut layers: Vec<_> = (0..78).map(|i| json!({"layer": i, "same_input_relative_l2": [0.0, 0.0, 0.0]})).collect();
        layers[1]["active_indexer_relative_l2"] = json!(1e-6);
        layers[2]["active_indexer_relative_l2"] = json!(1e-6);
        provenance["source_pin"] = source.clone();
        provenance["gates"] = json!({"upstream_preflight": {"passed": true, "source_pin": source,
            "truncated_logit_relative_l2": [1e-6, 1e-6, 1e-6], "full_logit_relative_l2": [3e-6, 3e-6, 3e-6],
            "layers": layers}});
        assert_eq!(qualification_label(&qualification, &manifest).unwrap(), "reference");
        qualification["reference_provenance"]["gates"]["upstream_preflight"]["layers"][77]["same_input_relative_l2"][2] = json!(0.001);
        assert!(qualification_label(&qualification, &manifest).is_err());
    }

    #[test]
    fn inkling_mini_reference_requires_its_own_checkpoint_and_vendor_pins() {
        let (mut qualification, mut manifest) = kimi_reference_qualification();
        manifest["family"] = json!("inkling2_mini");
        manifest["vocab"] = json!(200058);
        manifest["root_checkpoint"] = json!({"id": INKLING2_MINI_ROOT, "revision": INKLING2_MINI_ROOT_REVISION});
        for path in ["reference_provenance", "prefix_qualification"] {
            qualification[path]["snapshot_identity"]["checkpoint"] = json!(INKLING2_MINI_ROOT);
            qualification[path]["snapshot_identity"]["snapshot_revision"] = json!(INKLING2_MINI_ROOT_REVISION);
        }
        qualification["prefix_qualification"]["vocab"] = json!(200058);
        let provenance = &mut qualification["reference_provenance"];
        provenance["source_identity_provider"] = json!("families.inkling2_mini.golden");
        let mut source = json!({"revision": INKLING2_MINI_ROOT_REVISION,
            "transformers": {"revision": "89c632fd826f68ecadd176320e9b2c070918f4f2"},
            "vllm": {"revision": "a0c1f162f4ded00f0f40928698b4b5816f4d3bd7"},
            "sglang": {"revision": "daba437630ff7c1e02a9b1d88a7d8414376acff7"},
            "snapshot": {"config.json": provenance["snapshot_identity"]["config_sha256"],
                "hf_quant_config.json": "7c656207d3ce37879c7be209a036b0dde43bf01f78159bff06880b868ed57143",
                "model.safetensors.index.json": "c1631065b7b00787993522dddc66a68b3abee869192977fb3dcb796e63bc5838"}});
        for key in ["reference_adapter_sha256", "reference_runner_sha256", "inkling_primitives_sha256",
            "shape_invariant_sha256"] { source[key] = json!("d".repeat(64)); }
        provenance["source_pin"] = source;
        assert_eq!(qualification_label(&qualification, &manifest).unwrap(), "reference");
        let mut wrong_family = manifest.clone();
        wrong_family["family"] = json!("inkling2");
        assert!(qualification_label(&qualification, &wrong_family).is_err());
        for key in ["transformers", "sglang", "snapshot", "inkling_primitives_sha256"] {
            let mut changed = qualification.clone();
            changed["reference_provenance"]["source_pin"][key] = Value::Null;
            assert!(qualification_label(&changed, &manifest).is_err(), "{key}");
        }
    }

    #[test]
    fn ernie55_flash_reference_requires_its_own_checkpoint_and_vendor_pins() {
        let (mut qualification, mut manifest) = kimi_reference_qualification();
        manifest["family"] = json!("ernie55_flash");
        manifest["vocab"] = json!(201216);
        manifest["root_checkpoint"] = json!({"id": ERNIE55_FLASH_ROOT, "revision": ERNIE55_FLASH_ROOT_REVISION});
        for path in ["reference_provenance", "prefix_qualification"] {
            qualification[path]["snapshot_identity"]["checkpoint"] = json!(ERNIE55_FLASH_ROOT);
            qualification[path]["snapshot_identity"]["snapshot_revision"] = json!(ERNIE55_FLASH_ROOT_REVISION);
        }
        qualification["prefix_qualification"]["vocab"] = json!(201216);
        let provenance = &mut qualification["reference_provenance"];
        provenance["source_identity_provider"] = json!("families.ernie55_flash.golden");
        let mut source = json!({
            "checkpoint": ERNIE55_FLASH_ROOT,
            "revision": ERNIE55_FLASH_ROOT_REVISION,
            "vllm_ernie_revision": "ba322a5634f91d3e6f96ae711df72ddaf3c38b6e",
            "vllm_version": "0.32.0",
            "sglang_revision": "5ff04f14f46ac86072e8d2596faa8a734b6f1133",
            "config_sha256": provenance["snapshot_identity"]["config_sha256"],
            "index_sha256": "c66d18a9144f65af4ab10c33d40ff2df4720aa2bf58b27a71d2c6340baaf12f2",
            "flashindexer_sha256": "44fd87744c1546365eded8ca9131d6b4e0e250330a824b4a772daae949013fd2",
            "vllm_ernie_files": ERNIE55_FLASH_VLLM_ERNIE_FILES.into_iter().collect::<std::collections::BTreeMap<_, _>>(),
            "sglang_files": ERNIE55_FLASH_SGLANG_FILES.into_iter().collect::<std::collections::BTreeMap<_, _>>(),
        });
        for key in ["common_sha256", "model_sha256", "golden_sha256", "sources_sha256", "layer_major_sha256"] {
            source[key] = json!("d".repeat(64));
        }
        provenance["source_pin"] = source;
        assert_eq!(qualification_label(&qualification, &manifest).unwrap(), "reference");
        for key in ["vllm_ernie_revision", "sglang_revision", "flashindexer_sha256", "model_sha256"] {
            let mut changed = qualification.clone();
            changed["reference_provenance"]["source_pin"][key] = Value::Null;
            assert!(qualification_label(&changed, &manifest).is_err(), "{key}");
        }
    }

    #[test]
    fn inkling_reference_requires_native_root_and_real_pinned_helper_evidence() {
        let (mut qualification, mut manifest) = kimi_reference_qualification();
        let root = "thinkingmachines/Inkling-2-Small-MXFP8";
        let revision = "3febc62259ee92ea36e2fb6e8303371c4eb3922c";
        manifest["family"] = json!("inkling2");
        manifest["vocab"] = json!(200058);
        manifest["root_checkpoint"] = json!({"id": root, "revision": revision});
        for path in ["reference_provenance", "prefix_qualification"] {
            qualification[path]["snapshot_identity"]["checkpoint"] = json!(root);
            qualification[path]["snapshot_identity"]["snapshot_revision"] = json!(revision);
        }
        qualification["prefix_qualification"]["vocab"] = json!(200058);
        let mut source = json!({});
        for key in ["reference_adapter_sha256", "reference_runner_sha256", "arithmetic_sources_sha256",
            "shape_invariant_sha256"] { source[key] = json!("d".repeat(64)); }
        source["snapshot"] = json!({"config.json": "b".repeat(64), "hf_quant_config.json": "d".repeat(64),
            "model.safetensors.index.json": "d".repeat(64)});
        for (name, revision, count) in [("vllm", "d664cd1e96052857aea2aa844eeba571c24758b4", 13),
            ("sglang", "ec5e7ff575beb33e54509fe01934d6a4483b5830", 8)] {
            let files: serde_json::Map<_, _> = (0..count).map(|i| (format!("file{i}"), json!("e".repeat(64)))).collect();
            source[name] = json!({"revision": revision, "files": files});
        }
        for (index, name) in ["test_attention.py", "test_core_ops.py", "test_moe.py"].iter().enumerate() {
            let files = source["vllm"]["files"].as_object_mut().unwrap();
            files.remove(&format!("file{index}"));
            files.insert(format!("tests/models/inkling2/{name}"), json!("e".repeat(64)));
        }
        let mut helper_files = json!({});
        for name in ["test_attention.py", "test_core_ops.py", "test_moe.py"] {
            helper_files[format!("tests/models/inkling2/{name}")] = json!("e".repeat(64));
        }
        let mut measurements = json!({});
        for index in [0, 5] {
            for name in ["static_conv", "l2_clip", "relative_attention_sink_gate", "route_choice_scores",
                "route_gamma", "dequant_4608", "dequant_2304", "dynamic_conv"] {
                measurements[format!("layer{index}/{name}")] = json!({"calls": 1, "max_abs": 0.0});
            }
        }
        let provenance = &mut qualification["reference_provenance"];
        provenance["source_pin"] = source;
        provenance["source_identity_provider"] = json!("families.inkling2.golden");
        provenance["harness_commit"] = json!("f".repeat(40));
        provenance["official_forward"] = json!({"passed": true, "panel_diagnostic_only": false,
            "panel_set_sha256": "sealed", "reference_adapter_sha256": "d".repeat(64), "revision": revision,
            "upstream": {"revision": "d664cd1e96052857aea2aa844eeba571c24758b4", "files": helper_files},
            "window": "a00", "tokens": 2103, "window_tokens_sha256": "e".repeat(64),
            "evidence_sha256": "e".repeat(64), "log_sha256": "e".repeat(64),
            "helper_harness_commit": "f".repeat(40), "measurements": measurements});
        for (kind, label) in [("reference", "reference"), ("reference_only", "reference-only qualified")] {
            qualification["kind"] = json!(kind);
            assert_eq!(qualification_label(&qualification, &manifest).unwrap(), label);
        }
        assert!(qualification["reference_provenance"]["source_pin"]["revision"].is_null());
        for path in ["/reference_provenance/source_pin/vllm/revision",
            "/reference_provenance/source_pin/sglang/revision",
            "/reference_provenance/source_pin/reference_adapter_sha256",
            "/reference_provenance/source_pin/reference_runner_sha256",
            "/reference_provenance/source_pin/shape_invariant_sha256",
            "/reference_provenance/source_pin/arithmetic_sources_sha256",
            "/reference_provenance/source_pin/snapshot/config.json",
            "/reference_provenance/harness_commit",
            "/reference_provenance/official_forward/passed",
            "/reference_provenance/official_forward/panel_set_sha256",
            "/reference_provenance/official_forward/reference_adapter_sha256",
            "/reference_provenance/official_forward/window_tokens_sha256",
            "/reference_provenance/official_forward/evidence_sha256",
            "/reference_provenance/official_forward/log_sha256",
            "/reference_provenance/official_forward/helper_harness_commit",
            "/reference_provenance/official_forward/measurements/layer5~1dynamic_conv"] {
            let mut bad = qualification.clone();
            *bad.pointer_mut(path).unwrap() = Value::Null;
            assert!(qualification_label(&bad, &manifest).is_err(), "{path}");
        }
        for (path, value) in [("/reference_provenance/official_forward/panel_diagnostic_only", json!(true)),
            ("/reference_provenance/official_forward/measurements/layer0~1relative_attention_sink_gate/max_abs", json!(0.001)),
            ("/reference_provenance/official_forward/measurements/layer5~1route_gamma/max_abs", json!(0.000001)),
            ("/reference_provenance/official_forward/upstream/files/tests~1models~1inkling2~1test_moe.py", json!("f".repeat(64)))] {
            let mut bad = qualification.clone();
            *bad.pointer_mut(path).unwrap() = value;
            assert!(qualification_label(&bad, &manifest).is_err(), "{path}");
        }
        for root in ["thinkingmachines/Inkling-2-Small", "someone/Inkling-2-Small-MXFP8"] {
            let mut bad = manifest.clone();
            bad["root_checkpoint"]["id"] = json!(root);
            assert!(qualification_label(&qualification, &bad).is_err());
        }
    }
    #[test]
    fn kimi_k31_qualification_requires_its_root_sources_and_dependencies() {
        let (mut qualification, mut manifest) = kimi_reference_qualification();
        let root = "moonshotai/Kimi-K3.1-Pro";
        let revision = "6d0a0202956796543364d666ab19c6ad1a494ee1";
        manifest["family"] = json!("kimi_k31");
        manifest["root_checkpoint"] = json!({"id":root, "revision":revision});
        for path in ["reference_provenance", "prefix_qualification"] {
            qualification[path]["snapshot_identity"]["checkpoint"] = json!(root);
            qualification[path]["snapshot_identity"]["snapshot_revision"] = json!(revision);
        }
        qualification["reference_provenance"]["transformers"] = json!("4.57.6");
        let source = &mut qualification["reference_provenance"]["source_pin"];
        let mut base = source.clone();
        base["checkpoint"] = json!("moonshotai/Kimi-K3");
        base["revision"] = json!("f831ab66814297da540d832a5235f8e904f29d06");
        source["base_decoder"] = base;
        source["checkpoint"] = json!(root);
        source["revision"] = json!(revision);
        for key in ["dsa_adapter_sha256", "indexer_ops_sha256", "shape_invariant_sha256"] {
            source[key] = json!("d".repeat(64));
        }
        for (name, rev, count) in [("vllm", "4414f472fb1dd5722b6468c2057943a8c45f83dc", 2),
            ("sglang", "1305b1830a1285fdfa9e4f6dbe40f51563d5576e", 3)] {
            let files: serde_json::Map<_, _> = (0..count).map(|i| (format!("file{i}"), json!("e".repeat(64)))).collect();
            source["upstream"][name] = json!({"revision":rev, "files":files});
        }
        assert!(qualification_label(&qualification, &manifest).is_ok());
        for path in ["/reference_provenance/source_pin/dsa_adapter_sha256",
            "/reference_provenance/source_pin/indexer_ops_sha256",
            "/reference_provenance/source_pin/base_decoder/modeling_kimi_linear_sha256",
            "/reference_provenance/source_pin/upstream/vllm/revision",
            "/reference_provenance/transformers"] {
            let mut bad = qualification.clone();
            *bad.pointer_mut(path).unwrap() = json!("invalid");
            assert!(qualification_label(&bad, &manifest).is_err(), "{path}");
        }
        manifest["root_checkpoint"]["id"] = json!("moonshotai/Kimi-K3");
        assert!(qualification_label(&qualification, &manifest).is_err());
    }

    #[test]
    fn published_qualification_kinds_keep_their_labels_and_evidence() {
        let (reference, manifest) = kimi_reference_qualification();
        for (kind, label) in [("reference", "reference"), ("reference_only", "reference-only qualified")] {
            let mut qualification = reference.clone();
            qualification["kind"] = json!(kind);
            assert_eq!(qualification_label(&qualification, &manifest).unwrap(), label);
            qualification["prefix_qualification"]["passed"] = json!(false);
            assert!(qualification_label(&qualification, &manifest).is_err());
        }
        let mut paired = json!({"set_sha256":"sealed", "qualifies":true, "shapes":{}});
        for shape in ["decode", "prefill"] {
            paired["shapes"][shape] = json!({"qualifies":true, "pass_verdict":true,
                "original_pass":true, "delta_difference":0.0, "bound_difference":0.0});
        }
        for kind in [Value::Null, json!("paired")] {
            paired["kind"] = kind;
            assert_eq!(qualification_label(&paired, &manifest).unwrap(), "paired qualified");
        }
        paired["kind"] = json!("unknown");
        assert!(qualification_label(&paired, &manifest).is_err());
    }

    #[test]
    fn kimi_reference_native_source_and_padding_qualify() {
        let (qualification, manifest) = kimi_reference_qualification();
        assert_eq!(qualification_label(&qualification, &manifest).unwrap(), "reference");
    }

    macro_rules! kimi_hash_test {
        ($name:ident, $key:literal) => {
            #[test]
            fn $name() {
                let (qualification, manifest) = kimi_reference_qualification();
                for invalid in [None, Some(json!("a".repeat(40))), Some(json!("g".repeat(64))),
                    Some(json!("A".repeat(64))), Some(json!("a".repeat(63))), Some(json!(64))] {
                    let mut changed = qualification.clone();
                    let source = changed["reference_provenance"]["source_pin"].as_object_mut().unwrap();
                    if let Some(value) = invalid { source.insert($key.into(), value); } else { source.remove($key); }
                    assert!(qualification_label(&changed, &manifest).is_err(), "{}", $key);
                }
            }
        };
    }
    kimi_hash_test!(kimi_configuration_hash_fails_closed, "configuration_kimi_k3_sha256");
    kimi_hash_test!(kimi_modeling_hash_fails_closed, "modeling_kimi_k3_sha256");
    kimi_hash_test!(kimi_linear_hash_fails_closed, "modeling_kimi_linear_sha256");
    kimi_hash_test!(kimi_adapter_hash_fails_closed, "reference_adapter_sha256");
    kimi_hash_test!(kimi_runner_hash_fails_closed, "reference_runner_sha256");
    kimi_hash_test!(kimi_fla_hash_fails_closed, "fla_source_sha256");
    kimi_hash_test!(kimi_transformers_hash_fails_closed, "transformers_source_sha256");
    kimi_hash_test!(kimi_compressed_tensors_hash_fails_closed, "compressed_tensors_source_sha256");

    #[test]
    fn kimi_reference_wrong_root_fails_closed() {
        let (mut qualification, mut manifest) = kimi_reference_qualification();
        manifest["root_checkpoint"]["id"] = json!("other/checkpoint");
        qualification["reference_provenance"]["snapshot_identity"]["checkpoint"] = json!("other/checkpoint");
        qualification["prefix_qualification"]["snapshot_identity"]["checkpoint"] = json!("other/checkpoint");
        assert!(qualification_label(&qualification, &manifest).is_err());
    }

    #[test]
    fn kimi_reference_revision_mismatch_fails_closed() {
        let (qualification, manifest) = kimi_reference_qualification();
        for revision in [Value::Null, json!("b".repeat(40)), json!("g".repeat(40)), json!("a".repeat(64))] {
            let mut changed = qualification.clone();
            changed["reference_provenance"]["source_pin"]["revision"] = revision;
            assert!(qualification_label(&changed, &manifest).is_err());
        }
    }

    #[test]
    fn kimi_reference_padding_fails_closed() {
        let (qualification, manifest) = kimi_reference_qualification();
        for (key, invalid) in [("tail_bitwise_zero", json!(false)), ("tail_dtype",json!("BF16")),
            ("tail_sha256",json!("a".repeat(64))), ("tail_sha256",Value::Null),
            ("stored_shape",json!([129])), ("loaded_shape",json!([95])), ("tail_shape",json!([33])),
            ("tensor",json!("language_model.model.layers.3.self_attn.A_log"))] {
            let mut changed = qualification.clone();
            changed["reference_provenance"]["gates"]["kda_a_log_zero_padding"]["layers"][0][key] = invalid;
            assert!(qualification_label(&changed, &manifest).is_err(), "{key}");
        }
        for mode in ["missing", "duplicate", "heads", "absent"] {
            let mut changed = qualification.clone();
            let padding = &mut changed["reference_provenance"]["gates"]["kda_a_log_zero_padding"];
            match mode {
                "missing" => { padding["layers"].as_array_mut().unwrap().pop(); }
                "duplicate" => { padding["layers"][1] = padding["layers"][0].clone(); }
                "heads" => { padding["active_heads"] = json!(128); }
                _ => { *padding = Value::Null; }
            }
            assert!(qualification_label(&changed, &manifest).is_err(), "{mode}");
        }
    }

    #[test]
    fn publications_and_retired_mimo_fail_closed() {
        assert_eq!(default_publication("wrldsuksgo2mars/GLM-5.3-EXL3-K4-v1"), Some((GLM_REVISION, GLM_CONFIG)));
        assert_eq!(default_publication("wrldsuksgo2mars/DeepSeek-V4-Pro-0813-EXL3-K2-calibrated-v1"), Some((V4PRO_REVISION, V4PRO_CONFIG)));
        assert_eq!(default_publication("XiaomiMiMo/MiMo-V2.6-Flash-MOPD"), Some((FLASH_REVISION, FLASH_CONFIG)));
        assert_eq!(default_publication("XiaomiMiMo/MiMo-V2.6-Pro-MOPD"), Some((MIMO_PRO_REVISION, MIMO_PRO_CONFIG)));
        assert!(unavailable("XiaomiMiMo/MiMo-V2.6-Pro-MOPD").is_none());
        assert!(unavailable("XiaomiMiMo/MiMo-V2.6-Flash-MOPD").is_none());
        assert!(ensure_valid_publication(REPOSITORY, FLASH_REVISION, FLASH_CONFIG).is_ok());
        let retired = ensure_valid_publication(REPOSITORY, RETIRED_FLASH_REVISION, RETIRED_FLASH_CONFIG).unwrap_err();
        assert!(retired.to_string().contains(FLASH_CONFIG));
        // Later dataset commits can still contain the superseded config.
        assert!(ensure_valid_publication(REPOSITORY, FLASH_REVISION, RETIRED_FLASH_CONFIG).is_err());
        assert!(unavailable("XiaomiMiMo/MiMo-V2.6-Pro-RL").is_some());
        assert!(unavailable("zai-org/GLM-5.3-Flashlight").is_some());
        for quant in ["deepseek-ai/DeepSeek-V4.1-Flash", "nvidia/DeepSeek-V4.1-Flash-NVFP4",
            "nvidia--DeepSeek-V4.1-Flash-NVFP4", "wrldsuksgo2mars/DeepSeek-V4.1-Flash-EXL3-K3.25-v1"] {
            assert_eq!(default_publication(quant), Some((REVISION, CONFIG)), "{quant}");
        }
        // 1017 and 1017-named quants map to 1017's own publication, never the original's.
        for quant in ["deepseek-ai/DeepSeek-V4.1-Flash-1017", "org/DeepSeek-V4.1-Flash-1017-EXL3"] {
            assert_eq!(default_publication(quant), crate::fidelity_match::official("deepseek-ai/DeepSeek-V4.1-Flash-1017")
                .map(|p| (p.revision, p.config)), "{quant}");
            assert_ne!(default_publication(quant), Some((REVISION, CONFIG)), "{quant}");
        }
        for other in ["deepseek-ai/DeepSeek-V4.1-Flashlight", "deepseek-ai/DeepSeek-V4.1",
            "other/DeepSeek-V4.1-Flash-speculator", "other/DeepSeek-V4.1-Flash-DFlash2"] {
            assert!(unavailable(other).is_some(), "{other}");
        }
    }

    #[test]
    fn prefill_admission_uses_resolved_launch_setting_only() {
        use crate::report::Setting;
        assert!(!prefill_admitted(&[]));
        for source in ["resolved", "cli", "default"] {
            let setting = Setting { name: "prefill-scoring".into(), value: Some("streamed".into()),
                source: source.into(), ..Default::default() };
            assert_eq!(prefill_admitted(&[setting]), source == "resolved");
        }
        for value in ["", "unknown", "true", "false"] {
            let setting = Setting { name: "prefill-scoring".into(), value: Some(value.into()),
                source: "resolved".into(), ..Default::default() };
            assert!(!prefill_admitted(&[setting]));
        }
    }

    #[test]
    fn sealed_quick_subset_is_eight_balanced_windows_and_fails_closed() {
        use crate::reference::{CompactPosition, Top};
        let mut reference: Reference = serde_json::from_value(json!({"name":"synthetic", "models":[], "vocab":1,
            "schema":"cuteafd.fidelity.reference/2", "checkpoint":"test", "set_sha256":"sealed",
            "expect":{"top1_min":0.9,"kl_max":0.06}})).unwrap();
        for id in QUICK_WINDOWS {
            let role = if id == "legacy" || id == "c00" { "ctx" } else { "gen" };
            reference.windows.push(Window { id: id.into(), block: if id.starts_with('a') { "A" } else { "E" }.into(),
                bucket:"0-2K".into(), tokens:vec![0;513], roles:vec![role.into();513], score_from:1, top_k:1, media:vec![],
                positions:(1..513).map(|pos| CompactPosition {pos,next:0,next_lp:0.0,
                    top:vec![Top{id:0,lp:0.0}],tail_lp:f64::NEG_INFINITY}).collect() });
        }
        let selected = quick_windows(&reference).unwrap();
        assert_eq!(selected.len(),8); assert_eq!(selected.iter().map(|w|w.positions.len()).sum::<usize>(),4096);
        reference.windows.pop(); assert!(quick_windows(&reference).is_err());
    }

    #[test]
    fn standard_split_is_sealed_stratified_and_order_independent() {
        use std::collections::{BTreeMap, BTreeSet};
        let mut reference: Reference = serde_json::from_value(json!({"name":"synthetic", "models":[], "vocab":1,
            "schema":"cuteafd.fidelity.reference/2", "checkpoint":"test", "set_sha256":"sealed",
            "expect":{"top1_min":0.9,"kl_max":0.06}})).unwrap();
        // Real sealed V4.1 metadata tests buckets and role counts without external files/network.
        let panel: Value = serde_json::from_str(include_str!("../../../../set/deepseek_v41/v2_20261005/windows.json")).unwrap();
        for raw in panel["windows"].as_array().unwrap() {
            let mut raw = raw.clone(); raw["tokens"] = json!(vec![0u32; raw["roles"].as_array().unwrap().len()]);
            raw["positions"] = json!([]); raw["top_k"] = json!(1);
            let mut w: Window = serde_json::from_value(raw).unwrap();
            w.positions = (w.score_from..w.tokens.len()).map(|pos| CompactPosition {
                pos, next:0, next_lp:0.0, top:vec![Top{id:0,lp:0.0}], tail_lp:f64::NEG_INFINITY }).collect();
            reference.windows.push(w);
        }
        let seal = split().decode.iter().chain(&split().prefill).cloned().collect::<Vec<_>>().join("\n");
        assert_eq!(digest(seal.as_bytes()),STANDARD_SPLIT_SHA256);
        let decode = standard_windows(&reference,"decode",true).unwrap();
        let prefill = standard_windows(&reference,"prefill",true).unwrap();
        assert_eq!(decode.iter().map(|w| w.id.as_str()).collect::<Vec<_>>(), split().decode);
        assert_eq!(prefill.iter().map(|w| w.id.as_str()).collect::<Vec<_>>(), split().prefill);
        assert_eq!((decode.len(),prefill.len()),(32,32));
        let snapshot = tempfile::tempdir().unwrap();
        std::fs::write(snapshot.path().join("config.json"),
            r#"{"architectures":["DeepseekV41ForCausalLM"]}"#).unwrap();
        let status = json!({"snapshot": snapshot.path(), "prefill_scoring": "streamed"});
        let admitted = crate::fidelity_cli::discovered_prefill_scoring(&status);
        assert_eq!((standard_windows(&reference, "decode", admitted).unwrap().len(),
            standard_windows(&reference, "prefill", admitted).unwrap().len()), (32, 32));
        let ids: BTreeSet<_> = decode.iter().chain(&prefill).map(|w| &w.id).collect();
        assert_eq!(ids.len(),64);
        for half in [&decode,&prefill] {
            let mut blocks = BTreeMap::new();
            for w in half { *blocks.entry(w.block.as_str()).or_insert(0) += 1; }
            assert_eq!(blocks,BTreeMap::from([("A",13),("B",6),("C",5),("D",3),("E",5)]));
        }
        let gen = |half: &[Window]| half.iter().flat_map(|w| w.positions.iter().map(|p| &w.roles[p.pos])).filter(|r| *r == "gen").count();
        assert_eq!((gen(&decode),gen(&prefill)),(8998,8658));
        assert!(prefill.iter().any(|w| w.id == "legacy"));
        reference.windows.reverse();
        assert_eq!(standard_windows(&reference,"decode",true).unwrap().iter().map(|w| w.id.as_str()).collect::<Vec<_>>(), split().decode);
        assert_eq!(standard_windows(&reference,"decode",false).unwrap().len(),64);
        assert!(standard_windows(&reference,"prefill",false).is_err());
        let saved = reference.clone();
        reference.windows[0].block = "A".into();
        assert!(standard_windows(&reference,"decode",true).is_err());
        reference = saved.clone();
        for w in &mut reference.windows {
            if split().decode.contains(&w.id) { w.roles.fill("ctx".into()); }
        }
        assert!(standard_windows(&reference,"decode",true).is_err());
        reference = saved.clone();
        for w in &mut reference.windows {
            if split().decode.contains(&w.id) && w.block != "C" { w.roles.fill("gen".into()); }
        }
        assert!(standard_windows(&reference,"decode",true).is_ok());
        assert!(standard_windows(&reference,"prefill",true).is_ok());
        // The decode half has 8,998 scored generated rows; keep exactly the floor, then one fewer.
        for keep in [STANDARD_GENERATED_MIN, STANDARD_GENERATED_MIN - 1] {
            reference = saved.clone();
            let mut excess = 8998 - keep;
            for w in reference.windows.iter_mut().filter(|w| split().decode.contains(&w.id)) {
                for pos in w.positions.iter().map(|p| p.pos).collect::<Vec<_>>() {
                    if excess > 0 && w.roles[pos] == "gen" { w.roles[pos] = "ctx".into(); excess -= 1; }
                }
            }
            assert_eq!(standard_windows(&reference,"decode",true).is_ok(), keep == STANDARD_GENERATED_MIN, "{keep}");
        }
        reference = saved;
        for w in &mut reference.windows {
            if split().decode.contains(&w.id) { w.bucket = "2-8K".into(); }
        }
        assert!(standard_windows(&reference,"decode",true).is_err());
    }

    fn published_window_metadata() -> Value {
        serde_json::from_str(include_str!("../tests/fixtures/published-text-windows.json")).unwrap()
    }

    #[test]
    fn published_text_tiers_preserve_sealed_windows_and_generated_counts() {
        let publications = [
            (REVISION, CONFIG, 8998, 8658), (FLASH_REVISION, FLASH_CONFIG, 7169, 6838),
            (GLMF_REVISION, GLMF_CONFIG, 7500, 7604), (QWEN_REVISION, QWEN_CONFIG, 8351, 7902),
            (V4FLASH_REVISION, V4FLASH_CONFIG, 9059, 8342), (GLM_REVISION, GLM_CONFIG, 7497, 7962),
            (V4PRO_REVISION, V4PRO_CONFIG, 9406, 8648), (MIMO_PRO_REVISION, MIMO_PRO_CONFIG, 8786, 7832),
        ];
        let metadata = published_window_metadata();
        assert_eq!(metadata.as_array().unwrap().len(), publications.len());
        for (commit, config, decode_gen, prefill_gen) in publications {
            let panel = metadata.as_array().unwrap().iter().find(|p| p["config"] == config).unwrap();
            assert_eq!(panel["revision"], commit);
            let mut reference: Reference = serde_json::from_value(json!({"name":config, "models":[], "vocab":1,
                "schema":"cuteafd.fidelity.reference/2", "checkpoint":"test", "set_sha256":"sealed",
                "expect":{"top1_min":0.9,"kl_max":0.06}})).unwrap();
            // Published id/block/bucket/scored-row/gen-row metadata, without tokens or logits.
            for row in panel["windows"].as_array().unwrap() {
                let n = row[3].as_u64().unwrap() as usize;
                let gen = row[4].as_u64().unwrap() as usize;
                assert_eq!(n, 512);
                let mut roles = vec!["ctx".into(); n + 1];
                roles[n + 1 - gen..].fill("gen".into());
                reference.windows.push(Window { id:row[0].as_str().unwrap().into(), block:row[1].as_str().unwrap().into(),
                    bucket:row[2].as_str().unwrap().into(), tokens:vec![0; n + 1], roles, score_from:1, top_k:1, media:vec![],
                    positions:(1..=n).map(|pos| CompactPosition {pos,next:0,next_lp:0.0,
                        top:vec![Top{id:0,lp:0.0}],tail_lp:f64::NEG_INFINITY}).collect() });
            }
            assert_eq!(reference.selected_windows(true).unwrap().len(), 64);
            assert_eq!(quick_windows(&reference).unwrap().len(), 8);
            let gen = |windows: &[Window]| windows.iter().flat_map(|w| w.positions.iter().map(|p| &w.roles[p.pos]))
                .filter(|role| *role == "gen").count();
            let decode = standard_windows(&reference,"decode",true).unwrap_or_else(|e| panic!("{config}: {e}"));
            let prefill = standard_windows(&reference,"prefill",true).unwrap_or_else(|e| panic!("{config}: {e}"));
            assert_eq!(decode.iter().map(|w| w.id.as_str()).collect::<Vec<_>>(), split().decode);
            assert_eq!(prefill.iter().map(|w| w.id.as_str()).collect::<Vec<_>>(), split().prefill);
            assert_eq!((gen(&decode), gen(&prefill)), (decode_gen, prefill_gen), "{config}");
            let balance = standard_balance(&reference);
            assert_eq!(balance["decode"]["generated_positions"], decode_gen);
            assert_eq!(balance["prefill"]["generated_positions"], prefill_gen);
            let bucket_difference = ["0-2K", "2-8K", "8-16K"].iter().map(|bucket|
                (balance["decode"]["context_buckets"][bucket].as_i64().unwrap()
                    - balance["prefill"]["context_buckets"][bucket].as_i64().unwrap()).abs()).max().unwrap();
            assert!(bucket_difference <= i64::from(STANDARD_BUCKET_DIFF_MAX), "{config}");
            let ratio = decode_gen.max(prefill_gen) as f64 / decode_gen.min(prefill_gen) as f64;
            if config == MIMO_PRO_CONFIG {
                assert_eq!(decode_gen + prefill_gen, 16618);
                assert!((ratio - 1.1218).abs() < 0.0001);
                assert_eq!(balance["decode"]["context_buckets"], json!({"0-2K":13,"2-8K":10,"8-16K":9}));
                assert_eq!(balance["prefill"]["context_buckets"], json!({"0-2K":16,"2-8K":7,"8-16K":9}));
                assert_eq!(standard_windows(&reference,"decode",false).unwrap().len(),64);
            } else {
                assert!(bucket_difference <= 1, "{config}: {bucket_difference}");
            }
        }
    }

    #[test]
    fn manifest_pins_reject_even_self_consistent_cached_indexes() {
        let temporary = tempfile::tempdir().unwrap();
        for (revision, config) in [(MIMO_PRO_REVISION, MIMO_PRO_CONFIG),
            (MIMO_PRO_MEDIA_REVISION, MIMO_PRO_MEDIA_CONFIG), (QWEN35_9B_REVISION, QWEN35_9B_CONFIG),
            (QWEN38_27B_REVISION, QWEN38_27B_CONFIG), (STEP5_REVISION, STEP5_CONFIG),
            (V41_1017_REVISION, V41_1017_CONFIG), (KIMI_K3_REVISION, KIMI_K3_CONFIG),
            (KIMI_K31_REVISION, KIMI_K31_CONFIG),
            (MUSE_SPARK_REVISION, MUSE_SPARK_CONFIG), (MISTRAL_LARGE4_REVISION, MISTRAL_LARGE4_CONFIG),
            (MINIMAX_M3_REVISION, MINIMAX_M3_CONFIG), (INKLING2_REVISION, INKLING2_CONFIG),
            (INKLING2_MINI_REVISION, INKLING2_MINI_CONFIG),
            (HY4_REVISION, HY4_CONFIG), (HY4_FULL_REVISION, HY4_FULL_CONFIG),
            (ERNIE55_FLASH_REVISION, ERNIE55_FLASH_CONFIG)] {
            let root = temporary.path().join("wrldsuksgo2mars--cuteafd-fidelity").join(revision);
            std::fs::create_dir_all(root.join(config)).unwrap();
            let manifest = b"{}";
            std::fs::write(root.join(config).join("manifest.json"), manifest).unwrap();
            let index = json!({"schema":"cuteafd.fidelity.configs/1","configs":[{
                "name":config,"path":format!("{config}/manifest.json"),"sha256":digest(manifest)}]});
            std::fs::write(root.join("configs.json"), serde_json::to_vec(&index).unwrap()).unwrap();
            let error = download(&ureq::Agent::new(),temporary.path(),REPOSITORY,revision,config).unwrap_err();
            assert!(error.to_string().contains("pinned manifest checksum differs"), "{config}: {error}");
        }
    }

    #[test]
    #[ignore = "requires published immutable HF commit and network access"]
    fn published_dataset_fetch_roundtrip() {
        let commit = std::env::var("CUTEAFD_FIDELITY_HF_REVISION").unwrap();
        let config = std::env::var("CUTEAFD_FIDELITY_HF_CONFIG").unwrap_or_else(|_| CONFIG.into());
        let expected_hash = std::env::var("CUTEAFD_FIDELITY_HF_MANIFEST_SHA256")
            .unwrap_or_else(|_| "6f2b22f3ed4882765c759b565baab960f7e1563a7fe2be2bbd05540ac4f2f70c".into());
        let cache = PathBuf::from(std::env::var("CUTEAFD_FIDELITY_HF_CACHE").unwrap());
        let (reference, hash, identity) = download(&ureq::AgentBuilder::new()
            .timeout_read(std::time::Duration::from_secs(120)).build(), &cache, REPOSITORY, &commit, &config).unwrap();
        assert!(reference.windows.len() >= 64);
        assert_eq!(reference.windows.iter().map(|w| w.positions.len()).sum::<usize>(), 512 * reference.windows.len());
        assert_eq!(hash, expected_hash);
        if commit == QWEN35_9B_REVISION && config == QWEN35_9B_CONFIG {
            assert_eq!(reference.checkpoint, "Qwen/Qwen3.5-9B");
            assert_eq!(identity["qualification"], "reference");
            assert_eq!(identity["text_checkpoint"], "Qwen/Qwen3.5-9B");
            assert_eq!((reference.expect.top1_min, reference.expect.kl_max), (0.90, 0.06));
            let balance = standard_balance(&reference);
            assert_eq!(balance["decode"]["generated_positions"], 13824);
            assert_eq!(balance["prefill"]["generated_positions"], 13168);
        }
        if commit == QWEN38_27B_REVISION && config == QWEN38_27B_CONFIG {
            assert_eq!(reference.checkpoint, "Qwen/Qwen3.8-27B");
            assert_eq!(identity["qualification"], "reference");
            assert_eq!(identity["text_checkpoint"], "Qwen/Qwen3.8-27B");
            assert_eq!((reference.expect.top1_min, reference.expect.kl_max), (0.90, 0.06));
            let balance = standard_balance(&reference);
            assert_eq!(balance["decode"]["generated_positions"], 8306);
            assert_eq!(balance["prefill"]["generated_positions"], 7065);
        }
        if commit == STEP5_REVISION && config == STEP5_CONFIG {
            assert_eq!(reference.checkpoint, "stepfun-ai/Step-5-Preview-BF16");
            assert_eq!(identity["qualification"], "reference");
            assert_eq!(identity["text_checkpoint"], "Qwen/Qwen3.8-Flash-Next-FP8");
            assert_eq!((reference.expect.top1_min, reference.expect.kl_max), (0.90, 0.06));
            let balance = standard_balance(&reference);
            assert_eq!(balance["decode"]["generated_positions"], 8089);
            assert_eq!(balance["prefill"]["generated_positions"], 7591);
        }
        if commit == MUSE_SPARK_REVISION && config == MUSE_SPARK_CONFIG {
            assert_eq!(reference.checkpoint, "meta-models/Muse-Spark-Open-816B-A42B");
            assert_eq!(reference.windows.len(), 67);
            assert_eq!(identity["qualification"], "reference");
            assert_eq!(identity["text_checkpoint"], "meta-models/Muse-Spark-Open-816B-A42B");
            assert_eq!((reference.expect.top1_min, reference.expect.kl_max), (0.90, 0.06));
            let balance = standard_balance(&reference);
            assert_eq!(balance["decode"]["generated_positions"], 10629);
            assert_eq!(balance["prefill"]["generated_positions"], 10475);
        }
        if commit == MISTRAL_LARGE4_REVISION && config == MISTRAL_LARGE4_CONFIG {
            assert_eq!(reference.checkpoint, "mistralai/Mistral-Large-4-1T-A52B");
            assert_eq!(reference.windows.len(), 64);
            assert_eq!(identity["qualification"], "reference");
            assert_eq!(identity["text_checkpoint"], "mistralai/Mistral-Large-4-1T-A52B");
            assert_eq!((reference.expect.top1_min, reference.expect.kl_max), (0.90, 0.06));
            let balance = standard_balance(&reference);
            assert_eq!(balance["decode"]["generated_positions"], 11435);
            assert_eq!(balance["prefill"]["generated_positions"], 10678);
        }
        if commit == HY4_REVISION && config == HY4_CONFIG {
            assert_eq!(reference.checkpoint, HY4_ROOT);
            assert_eq!(reference.windows.len(), 70);
            assert_eq!(identity["qualification"], "reference");
            assert_eq!(identity["text_checkpoint"], HY4_ROOT);
            let balance = standard_balance(&reference);
            assert_eq!(balance["decode"]["generated_positions"], 12645);
            assert_eq!(balance["prefill"]["generated_positions"], 11731);
        }
        if commit == HY4_FULL_REVISION && config == HY4_FULL_CONFIG {
            assert_eq!(reference.checkpoint, HY4_FULL_ROOT);
            assert_eq!(reference.windows.len(), 70);
            assert_eq!(identity["qualification"], "reference");
            assert_eq!(identity["text_checkpoint"], HY4_FULL_ROOT);
            let balance = standard_balance(&reference);
            assert_eq!(balance["decode"]["generated_positions"], 13557);
            assert_eq!(balance["prefill"]["generated_positions"], 12634);
        }
        if commit == ERNIE55_FLASH_REVISION && config == ERNIE55_FLASH_CONFIG {
            assert_eq!(reference.checkpoint, ERNIE55_FLASH_ROOT);
            assert_eq!(reference.windows.len(), 64);
            assert_eq!(identity["qualification"], "reference");
            assert_eq!(identity["text_checkpoint"], ERNIE55_FLASH_ROOT);
            assert_eq!((reference.expect.top1_min, reference.expect.kl_max), (0.90, 0.06));
            assert_eq!(quick_windows(&reference).unwrap().len(), 8);
            assert_eq!(standard_windows(&reference, "decode", false).unwrap().len(), 64);
            for (half, generated) in [("decode", 11142), ("prefill", 10200)] {
                assert_eq!(standard_windows(&reference, half, true).unwrap().len(), 32);
                assert_eq!(standard_balance(&reference)[half]["generated_positions"], generated);
            }
        }
        if commit == INKLING2_MINI_REVISION && config == INKLING2_MINI_CONFIG {
            assert_eq!(reference.checkpoint, INKLING2_MINI_ROOT);
            assert_eq!(identity["qualification"], "reference");
            assert_eq!(identity["text_checkpoint"], INKLING2_MINI_ROOT);
            assert_eq!((reference.expect.top1_min, reference.expect.kl_max), (0.93, 0.05));
            assert_eq!(quick_windows(&reference).unwrap().len(), 8);
            assert_eq!(standard_windows(&reference, "decode", false).unwrap().len(), 64);
            for (half, generated) in [("decode", 10618), ("prefill", 11061)] {
                assert_eq!(standard_windows(&reference, half, true).unwrap().len(), 32);
                assert_eq!(standard_balance(&reference)[half]["generated_positions"], generated);
            }
        }
        if commit == INKLING2_REVISION && config == INKLING2_CONFIG {
            assert_eq!(reference.checkpoint, "thinkingmachines/Inkling-2-Small-MXFP8");
            assert_eq!(reference.windows.len(), 64);
            assert_eq!(identity["qualification"], "reference");
            assert_eq!(identity["text_checkpoint"], "thinkingmachines/Inkling-2-Small-MXFP8");
            assert_eq!((reference.expect.top1_min, reference.expect.kl_max), (0.90, 0.06));
            let balance = standard_balance(&reference);
            assert_eq!(balance["decode"]["generated_positions"], 11754);
            assert_eq!(balance["prefill"]["generated_positions"], 11205);
        }
        if commit == MINIMAX_M3_REVISION && config == MINIMAX_M3_CONFIG {
            assert_eq!(reference.checkpoint, "MiniMaxAI/MiniMax-M3.1-Flash");
            assert_eq!(reference.windows.len(), 72);
            assert_eq!(identity["qualification"], "reference");
            assert_eq!(identity["text_checkpoint"], "MiniMaxAI/MiniMax-M3.1-Flash");
            let balance = standard_balance(&reference);
            assert_eq!(balance["decode"]["generated_positions"], 12679);
            assert_eq!(balance["prefill"]["generated_positions"], 12080);
        }
        if commit == KIMI_K31_REVISION && config == KIMI_K31_CONFIG {
            assert_eq!(reference.checkpoint, "moonshotai/Kimi-K3.1-Pro");
            assert_eq!(reference.windows.len(), 72);
            assert_eq!(identity["qualification"], "reference");
            assert_eq!(identity["text_checkpoint"], "moonshotai/Kimi-K3.1-Pro");
            assert_eq!((reference.expect.top1_min, reference.expect.kl_max), (0.90, 0.06));
            let balance = standard_balance(&reference);
            assert_eq!(balance["decode"]["generated_positions"], 12493);
            assert_eq!(balance["prefill"]["generated_positions"], 11848);
        }
        if commit == KIMI_K3_REVISION && config == KIMI_K3_CONFIG {
            assert_eq!(reference.checkpoint, "moonshotai/Kimi-K3");
            assert_eq!(identity["qualification"], "reference");
            assert_eq!(identity["text_checkpoint"], "moonshotai/Kimi-K3");
            assert_eq!((reference.expect.top1_min, reference.expect.kl_max), (0.90, 0.06));
            let balance = standard_balance(&reference);
            assert_eq!(balance["decode"]["generated_positions"], 9371);
            assert_eq!(balance["prefill"]["generated_positions"], 8838);
        }
        if commit == V41_1017_REVISION && config == V41_1017_CONFIG {
            assert_eq!(reference.checkpoint, "deepseek-ai/DeepSeek-V4.1-Flash-1017");
            assert_eq!(identity["qualification"], "reference");
            assert_eq!(identity["text_checkpoint"], "deepseek-ai/DeepSeek-V4.1-Flash");
            assert_eq!((reference.expect.top1_min, reference.expect.kl_max), (0.90, 0.06));
        }
        assert_eq!(quick_windows(&reference).unwrap().len(),8);
        let halves: Vec<usize> = ["decode", "prefill"].iter()
            .map(|half| standard_windows(&reference, half, true).unwrap().len()).collect();
        assert!(halves.iter().all(|&n| n >= 32));
        assert_eq!(halves.iter().sum::<usize>(), reference.windows.len());
        if commit == FLASH_REVISION && config == FLASH_CONFIG {
            assert_eq!((reference.expect.top1_min, reference.expect.kl_max), (0.93, 0.04));
            let tripwires = reference.expect.tripwires.as_ref().unwrap();
            assert_eq!((tripwires.confident_top1_min, tripwires.top3_min), (0.96, 0.97));
            assert_eq!(quick_windows(&reference).unwrap().len(), 8);
        }
        if commit == MIMO_PRO_REVISION && config == MIMO_PRO_CONFIG {
            assert_eq!(reference.checkpoint, "XiaomiMiMo/MiMo-V2.6-Pro-MOPD");
            let metadata = published_window_metadata();
            let panel = metadata.as_array().unwrap().iter().find(|p| p["config"] == config).unwrap();
            for w in &reference.windows {
                let row = panel["windows"].as_array().unwrap().iter().find(|row| row[0] == w.id).unwrap();
                assert_eq!((w.block.as_str(), w.bucket.as_str()), (row[1].as_str().unwrap(), row[2].as_str().unwrap()));
                assert_eq!(w.positions.len() as u64, row[3].as_u64().unwrap());
                assert_eq!(w.positions.iter().filter(|p| w.roles[p.pos] == "gen").count() as u64, row[4].as_u64().unwrap());
            }
        }
        assert_eq!(identity["repository"], REPOSITORY);
        assert_eq!(identity["revision"], commit);
        assert_eq!(identity["config"], config);
        assert!(matches!(identity["qualification"].as_str(), Some("reference" | "paired qualified")));
        assert!(identity["text_checkpoint"].as_str().is_some_and(|s| !s.is_empty()));
        let again = download(&ureq::Agent::new(), &cache, REPOSITORY, &commit, &config).unwrap();
        assert_eq!(identity, again.2);
        assert_eq!(hash, again.1);
        assert_eq!(serde_json::to_value(reference).unwrap(), serde_json::to_value(again.0).unwrap());
    }

    #[test]
    #[ignore = "requires published immutable HF commit and network access"]
    fn published_pro_media_fetch_roundtrip() {
        let cache = PathBuf::from(std::env::var("CUTEAFD_FIDELITY_HF_CACHE").unwrap());
        let (reference, hash, identity) = download(&ureq::AgentBuilder::new()
            .timeout_read(std::time::Duration::from_secs(120)).build(), &cache, REPOSITORY,
            MIMO_PRO_MEDIA_REVISION, MIMO_PRO_MEDIA_CONFIG).unwrap();
        assert_eq!(hash, MIMO_PRO_MEDIA_MANIFEST_SHA256);
        assert_eq!(identity, json!({"repository":REPOSITORY,"revision":MIMO_PRO_MEDIA_REVISION,"config":MIMO_PRO_MEDIA_CONFIG}));
        assert_eq!(reference.checkpoint, "XiaomiMiMo/MiMo-V2.6-Pro-MOPD");
        assert_eq!(reference.selected_windows(true).unwrap().len(), 8);
        assert_eq!(reference.windows.iter().map(|w| w.positions.len()).sum::<usize>(), 4096);
        assert!(reference.windows.iter().all(|w| w.media.len() == 1 && w.media[0].kind == "image"));
    }

    #[test]
    #[ignore = "requires locally prepared sealed dataset"]
    fn prepared_dataset_and_saved_pair() {
        use crate::fidelity::{compare, Run};
        let task = PathBuf::from(std::env::var("CUTEAFD_FIDELITY_TASK_ROOT").unwrap());
        let root = task.join("hf-dataset").join(CONFIG);
        let manifest: Value = serde_json::from_slice(&std::fs::read(root.join("manifest.json")).unwrap()).unwrap();
        let reference = load(&root, &manifest).unwrap();
        assert_eq!(reference.windows.len(), 64);
        assert_eq!(reference.windows.iter().map(|w| w.positions.len()).sum::<usize>(), 32768);
        // Exercise the production compact scorer against a real saved full-row
        // window and the independent Python top1024 validation, not just parsing.
        let original = task.join("calibration/baseline-20261005T092958Z");
        let saved: crate::fidelity::Run = serde_json::from_slice(&std::fs::read(original.join("full-decode.json")).unwrap()).unwrap();
        let expected: crate::fidelity::Run = serde_json::from_slice(&std::fs::read(task.join("top1024-validation/baseline-decode.json")).unwrap()).unwrap();
        for window in &reference.windows {
            let records: std::collections::BTreeMap<_,_> = saved.score.records.iter().filter(|p| p.window == window.id).map(|p| (p.position,p)).collect();
            for p in &window.positions {
                let old = records[&p.pos];
                assert_eq!(old.reference_argmax, p.top[0].id);
                assert_eq!(old.confident, p.top[0].lp.exp() >= 0.5);
                // Old compact NLL came from unsealed logits; the dataset uses
                // the sealed F16 full row (measured max difference 0.01347 nat).
                assert!((old.ref_nll + p.next_lp).abs() < 0.016, "{}:{} NLL {} vs {}", window.id, p.pos, old.ref_nll, -p.next_lp);
            }
        }
        let window = &reference.windows[0];
        let mut scored = crate::reference::Fidelity::from_records(saved.score.records.into_iter().filter(|p| p.window == window.id).collect());
        crate::fidelity_rows::score_compact(reference.vocab, window, &original.join("dump-decode/window-000"), &mut scored).unwrap();
        let expected: Vec<_> = expected.score.records.iter().filter(|p| p.window == window.id).collect();
        assert_eq!(scored.records.len(), expected.len());
        for (got, want) in scored.records.iter().zip(expected) {
            assert!((got.kl - want.kl).abs() < 1e-10);
            assert!((got.nll - want.nll).abs() < 1e-5);
        }
        let mut report = json!({});
        for shape in ["decode", "prefill"] {
            let mut runs = Vec::new();
            for arm in ["baseline", "candidate"] {
                let path = task.join("top1024-validation").join(format!("{arm}-{shape}.json"));
                let mut run: Run = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
                for window in &reference.windows {
                    let positions: std::collections::BTreeMap<_,_> = window.positions.iter().map(|p| (p.pos,p)).collect();
                    for record in run.score.records.iter_mut().filter(|p| p.window == window.id) {
                        let p = positions[&record.position];
                        record.ref_nll = -p.next_lp;
                        record.reference_argmax = p.top[0].id;
                        record.confident = p.top[0].lp.exp() >= 0.5;
                    }
                }
                run.score = crate::reference::Fidelity::from_records(run.score.records);
                run.kl_kind = "qualified-top1024-plus-tail".into();
                run.dataset = Some(json!({"repository":REPOSITORY,"config":CONFIG,"revision":"0".repeat(40)}));
                std::fs::write(path, serde_json::to_vec(&run).unwrap()).unwrap();
                runs.push(run);
            }
            let comparison = compare(&runs[1], &runs[0], 0.005, 0.005, 5000, 20260829).unwrap();
            assert!(comparison.pass && comparison.absolute_pass && comparison.tripwires.is_empty());
            report[shape] = serde_json::to_value(comparison).unwrap();
        }
        std::fs::write(task.join("top1024-validation/rust-verdicts.json"), serde_json::to_vec_pretty(&report).unwrap()).unwrap();
    }

    #[test]
    #[ignore = "requires locally staged reference-only publication configs"]
    fn prepared_reference_publications_load_with_label() {
        let paths = std::env::var_os("CUTEAFD_REFERENCE_ONLY_CONFIGS").unwrap();
        for root in std::env::split_paths(&paths) {
            let manifest_bytes = std::fs::read(root.join("manifest.json")).unwrap();
            let manifest: Value = serde_json::from_slice(&manifest_bytes).unwrap();
            let reference = load(&root, &manifest).unwrap();
            assert!(reference.windows.len() >= 64);
            assert_eq!(quick_windows(&reference).unwrap().len(), 8);
            let mut total = 0;
            for shape in ["decode", "prefill"] {
                let n = standard_windows(&reference, shape, true).unwrap().len();
                assert_eq!(n, standard_ids(&reference, shape).unwrap().len());
                total += n;
            }
            assert_eq!(total, reference.windows.len());
            let qualification: Value = serde_json::from_slice(&std::fs::read(root.join("qualification.json")).unwrap()).unwrap();
            let expected = if qualification["kind"] == "reference_only" { "reference-only qualified" } else { "reference" };
            assert_eq!(qualification_label(&qualification, &manifest).unwrap(), expected);
            let cache = tempfile::tempdir().unwrap();
            let revision = "a".repeat(40);
            let base = cache.path().join("owner--repo").join(&revision);
            std::fs::create_dir_all(&base).unwrap();
            let config = manifest["config"].as_str().unwrap();
            std::os::unix::fs::symlink(&root, base.join(config)).unwrap();
            std::fs::write(base.join("configs.json"), serde_json::to_vec(&json!({
                "schema":"cuteafd.fidelity.configs/1", "configs":[{"name":config,
                "path":format!("{config}/manifest.json"), "sha256":digest(&manifest_bytes)}]})).unwrap()).unwrap();
            let (_, _, identity) = download(&ureq::Agent::new(), cache.path(), "owner/repo", &revision, config).unwrap();
            assert_eq!(identity["qualification"], expected);
        }
    }

    #[test]
    #[ignore = "requires a locally prepared family dataset and saved paired rows"]
    fn prepared_family_dataset_and_saved_pair() {
        use crate::fidelity::{compare, Run};
        let root = PathBuf::from(std::env::var("CUTEAFD_FIDELITY_CONFIG_DIR").unwrap());
        let manifest: Value = serde_json::from_slice(&std::fs::read(root.join("manifest.json")).unwrap()).unwrap();
        if std::env::var_os("CUTEAFD_FIDELITY_EXPECT_DRAFT").is_some() {
            assert!(load(&root, &manifest).unwrap_err().to_string().contains("unqualified"));
            return;
        }
        let reference = load(&root, &manifest).unwrap();
        let panel: Value = serde_json::from_slice(&std::fs::read(root.join("windows.json")).unwrap()).unwrap();
        let windows = panel["windows"].as_array().unwrap();
        let scored_positions: usize = windows.iter().map(|w|
            w["tokens"].as_array().unwrap().len() - w["score_from"].as_u64().unwrap() as usize).sum();
        assert_eq!(reference.windows.len(), windows.len());
        assert_eq!(reference.windows.iter().map(|w| w.positions.len()).sum::<usize>(), scored_positions);
        let validation = PathBuf::from(std::env::var("CUTEAFD_FIDELITY_VALIDATION_DIR").unwrap());
        let arms = PathBuf::from(std::env::var("CUTEAFD_FIDELITY_ARMS_DIR").unwrap());
        let expected: Value = serde_json::from_slice(&std::fs::read(validation.join("report.json")).unwrap()).unwrap();
        for shape in ["decode", "prefill"] {
            let mut runs = Vec::new();
            for arm in 0..2 {
                let path = validation.join(format!("baseline-{arm}-compact-{shape}.json"));
                let mut run: Run = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
                let window = &reference.windows[0];
                let mut actual = crate::reference::Fidelity::from_records(run.score.records.iter()
                    .filter(|p| p.window == window.id).cloned().collect());
                let dump = arms.join(format!("baseline-{arm}/dump-{shape}/window-000"));
                crate::fidelity_rows::score_compact(reference.vocab, window, &dump, &mut actual).unwrap();
                let rows: Vec<_> = run.score.records.iter().filter(|p| p.window == window.id).collect();
                assert_eq!(actual.records.len(), rows.len());
                for (got, want) in actual.records.iter().zip(rows) {
                    assert!((got.kl - want.kl).abs() < 1e-10);
                    assert!((got.nll - want.nll).abs() < 1e-10);
                }
                run.kl_kind = "qualified-top1024-plus-tail".into();
                run.dataset = Some(json!({"repository":REPOSITORY,"config":manifest["config"],"revision":"0".repeat(40)}));
                runs.push(run);
            }
            let got = compare(&runs[1], &runs[0], 0.005, 0.005, 5000, 20260829).unwrap();
            assert_eq!(got.pass, expected["shapes"][shape]["pass_verdict"].as_bool().unwrap());
            assert!(got.pass && got.absolute_pass && got.tripwires.is_empty());
            for (value, field) in [(got.kl_delta, "kl_delta"), (got.kl_upper95, "kl_upper95"),
                (got.top1_upper95, "top1_upper95")] {
                assert!((value - expected["shapes"][shape][field].as_f64().unwrap()).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn reference_requires_complete_non_engine_evidence() {
        let identity = json!({"checkpoint":"Qwen/Qwen3.5-9B", "snapshot_revision":"a".repeat(40),
            "config_sha256":"b".repeat(64), "tokenizer_sha256":"c".repeat(64)});
        let manifest = json!({"set_sha256":"set", "vocab":248320, "root_checkpoint":{"id":"Qwen/Qwen3.5-9B", "revision":"a".repeat(40)},
            "files":vec![json!({}); 64]});
        let qualification = json!({"schema":"cuteafd.fidelity.qualification/1", "kind":"reference", "qualifies":true, "engine_parity":false,
            "set_sha256":"set", "nll":1.2, "scored_tokens":32768,
            "reference_validation":{"passed":true, "engine_parity":false, "set_sha256":"set",
                "scored_tokens":32768,"nll":1.2,"golden_seal_sha256":"d".repeat(64),"full_seal_sha256":"e".repeat(64)},
            "prefix_qualification":{"passed":true,"finite":true,"rows":512,"different_rows":[],
                "argmax_disagreements":0,"set_sha256":"set","snapshot_identity":identity,
                "lengths":[576,640],"score_from":64,"fixed_rows":128,"vocab":248320,"logits_sha256":["f".repeat(64),"0".repeat(64)]},
            "reference_provenance":{"snapshot_identity":identity,
                "source_pin":{"revision":"1".repeat(40),"source_tree_sha256":"2".repeat(64),"modeling_sha256":"3".repeat(64)},
                "tokenizers":"0.23.1","platform":{"gpu":"NVIDIA GB10"},"mtp":false,"use_cache":false,"attention":"eager"}});
        assert_eq!(qualification_label(&qualification, &manifest).unwrap(), "reference");
        let mut incomplete = qualification.clone();
        incomplete["prefix_qualification"]["passed"] = json!(false);
        assert!(qualification_label(&incomplete, &manifest).is_err());
        let mut native_manifest = manifest.clone();
        native_manifest["family"] = json!("step5");
        native_manifest["root_checkpoint"]["id"] = json!("stepfun-ai/Step-5-Preview-BF16");
        let mut native = qualification.clone();
        native["reference_provenance"]["snapshot_identity"]["checkpoint"] = native_manifest["root_checkpoint"]["id"].clone();
        native["prefix_qualification"]["snapshot_identity"] = native["reference_provenance"]["snapshot_identity"].clone();
        native["reference_provenance"]["source_pin"] = json!({"revision":"a".repeat(40),
            "model_sha256":"1".repeat(64),"kernel_sha256":"2".repeat(64),"vision_encoder_sha256":"3".repeat(64),
            "transformers_revision":"4".repeat(40),"transformers_source_tree_sha256":"5".repeat(64)});
        let launch = json!({"official_launch_configuration":false,"num_stages":1,"block_regions":16,
            "kernel":"_sparse_attn_prefill_kernel"});
        native["reference_provenance"]["sparse_attention_launch"] = launch.clone();
        native_manifest["reference_execution"]["sparse_attention_launch"] = launch;
        assert_eq!(qualification_label(&native, &native_manifest).unwrap(), "reference");
        for key in ["revision", "model_sha256", "kernel_sha256", "vision_encoder_sha256",
            "transformers_revision", "transformers_source_tree_sha256"] {
            let mut bad = native.clone(); bad["reference_provenance"]["source_pin"][key] = Value::Null;
            assert!(qualification_label(&bad, &native_manifest).is_err(), "{key}");
        }
        for (key, value) in [("official_launch_configuration", json!(true)), ("num_stages", json!(3)),
            ("block_regions", json!(8)), ("kernel", json!("other"))] {
            let mut bad = native.clone(); bad["reference_provenance"]["sparse_attention_launch"][key] = value;
            assert!(qualification_label(&bad, &native_manifest).is_err(), "{key}");
        }
        let mut bad = native.clone(); bad["reference_provenance"]["source_pin"]["revision"] = json!("9".repeat(40));
        assert!(qualification_label(&bad, &native_manifest).is_err());
        let mut bad = native_manifest.clone(); bad["reference_execution"]["sparse_attention_launch"]["num_stages"] = json!(3);
        assert!(qualification_label(&native, &bad).is_err());
        // V4.1 pins the checkpoint's own model.py, the kernel emulation and the harness.
        let mut v41_manifest = manifest.clone();
        v41_manifest["family"] = json!("deepseek_v41");
        v41_manifest["root_checkpoint"]["id"] = json!("deepseek-ai/DeepSeek-V4.1-Flash-1017");
        let mut v41 = qualification.clone();
        v41["reference_provenance"]["snapshot_identity"]["checkpoint"] = v41_manifest["root_checkpoint"]["id"].clone();
        v41["prefix_qualification"]["snapshot_identity"] = v41["reference_provenance"]["snapshot_identity"].clone();
        v41["reference_provenance"]["source_pin"] = json!({"revision":"a".repeat(40), "model_py_sha256":"1".repeat(64),
            "kernel_torch_sha256":"2".repeat(64), "golden_sha256":"3".repeat(64), "inference_config_sha256":"4".repeat(64)});
        assert_eq!(qualification_label(&v41, &v41_manifest).unwrap(), "reference");
        for key in ["revision", "model_py_sha256", "kernel_torch_sha256", "golden_sha256", "inference_config_sha256"] {
            let mut bad = v41.clone(); bad["reference_provenance"]["source_pin"][key] = Value::Null;
            assert!(qualification_label(&bad, &v41_manifest).is_err(), "{key}");
        }
        let mut bad = v41.clone(); bad["reference_provenance"]["source_pin"]["revision"] = json!("9".repeat(40));
        assert!(qualification_label(&bad, &v41_manifest).is_err(), "pinned source must be the root revision");
        let mut rounded = qualification.clone(); rounded["reference_validation"]["nll"] = json!(1.2 + 1e-15);
        assert!(qualification_label(&rounded, &manifest).is_ok());
        rounded["reference_validation"]["nll"] = json!(1.21);
        assert!(qualification_label(&rounded, &manifest).is_err());
        for path in ["/engine_parity", "/reference_validation/passed", "/prefix_qualification/rows",
            "/prefix_qualification/logits_sha256", "/reference_provenance/source_pin/revision",
            "/reference_provenance/snapshot_identity/snapshot_revision", "/reference_validation/golden_seal_sha256",
            "/reference_provenance/platform/gpu", "/nll", "/scored_tokens"] {
            let mut bad = qualification.clone(); *bad.pointer_mut(path).unwrap() = Value::Null;
            assert!(qualification_label(&bad, &manifest).is_err(), "{path}");
        }
        let mut bad = qualification.clone(); bad["kind"] = json!("other");
        assert!(qualification_label(&bad, &manifest).is_err());
        let mut paired = json!({"qualifies":true,"set_sha256":"set","shapes":{}});
        for shape in ["decode","prefill"] {
            paired["shapes"][shape] = json!({"qualifies":true,"pass_verdict":true,"original_pass":true,
                "delta_difference":0.,"bound_difference":0.});
        }
        assert_eq!(qualification_label(&paired, &manifest).unwrap(), "paired qualified");
        paired["shapes"]["decode"]["delta_difference"] = json!(0.01);
        assert!(qualification_label(&paired, &manifest).is_err());
    }

    #[test]
    fn minimax_reference_pins_its_decoder_sources_at_the_root_revision() {
        let revision = "5".repeat(40);
        let root = "MiniMaxAI/MiniMax-M3.1-Flash";
        let identity = json!({"checkpoint":root, "snapshot_revision":revision,
            "config_sha256":"b".repeat(64), "tokenizer_sha256":"c".repeat(64)});
        let manifest = json!({"family":"minimax_m3", "set_sha256":"set", "vocab":200064,
            "root_checkpoint":{"id":root, "revision":revision}, "files":vec![json!({});64]});
        let mut source = json!({"revision":revision, "transformers_revision":"6".repeat(40),
            "vllm_revision":"7".repeat(40)});
        for key in MINIMAX_SOURCE_DIGESTS { source[key] = json!("d".repeat(64)); }
        let qualification = json!({"schema":"cuteafd.fidelity.qualification/1", "kind":"reference",
            "qualifies":true, "engine_parity":false, "set_sha256":"set", "nll":0.9, "scored_tokens":32768,
            "reference_validation":{"passed":true, "engine_parity":false, "set_sha256":"set",
                "scored_tokens":32768, "nll":0.9, "golden_seal_sha256":"e".repeat(64), "full_seal_sha256":"f".repeat(64)},
            "prefix_qualification":{"passed":true, "finite":true, "rows":512, "different_rows":[],
                "argmax_disagreements":0, "set_sha256":"set", "snapshot_identity":identity, "fixed_rows":128,
                "vocab":200064, "lengths":[576,640], "score_from":64, "logits_sha256":["1".repeat(64),"2".repeat(64)]},
            "reference_provenance":{"snapshot_identity":identity, "source_pin":source, "tokenizers":"0.22.1",
                "platform":{"gpu":"reference GPU"}, "mtp":false, "use_cache":false, "attention":"eager"}});
        assert_eq!(qualification_label(&qualification, &manifest).unwrap(), "reference");
        for key in ["revision", "transformers_revision", "vllm_revision"] {
            for invalid in [Value::Null, json!("g".repeat(40)), json!("a".repeat(39)), json!("a".repeat(64))] {
                let mut bad = qualification.clone();
                bad["reference_provenance"]["source_pin"][key] = invalid;
                assert!(qualification_label(&bad, &manifest).is_err(), "{key}");
            }
        }
        for key in MINIMAX_SOURCE_DIGESTS {
            for invalid in [Value::Null, json!("g".repeat(64)), json!("A".repeat(64)), json!("a".repeat(63))] {
                let mut bad = qualification.clone();
                bad["reference_provenance"]["source_pin"][key] = invalid;
                assert!(qualification_label(&bad, &manifest).is_err(), "{key}");
            }
        }
        let mut bad = qualification.clone();
        bad["reference_provenance"]["source_pin"]["revision"] = json!("9".repeat(40));
        assert!(qualification_label(&bad, &manifest).is_err(), "pinned sources must be the root revision's");
        // A dense Transformers pin does not stand in for the decoder's own sources.
        let mut dense = qualification.clone();
        dense["reference_provenance"]["source_pin"] = json!({"revision":revision,
            "modeling_sha256":"1".repeat(64), "source_tree_sha256":"2".repeat(64)});
        assert!(qualification_label(&dense, &manifest).is_err());
        // Another checkpoint published under the MiniMax family fails closed.
        let other = "someone/MiniMax-M3.1-Flash";
        let (mut changed, mut renamed) = (qualification.clone(), manifest.clone());
        renamed["root_checkpoint"]["id"] = json!(other);
        for path in ["/reference_provenance/snapshot_identity/checkpoint", "/prefix_qualification/snapshot_identity/checkpoint"] {
            *changed.pointer_mut(path).unwrap() = json!(other);
        }
        assert!(qualification_label(&changed, &renamed).is_err());
    }

    #[test]
    fn cache_checksums_and_unqualified_panels_fail_closed() {
        let temporary = tempfile::tempdir().unwrap();
        let commit = "a".repeat(40);
        let root = temporary.path().join("owner--repo").join(&commit);
        std::fs::create_dir_all(root.join("config")).unwrap();
        let manifest = b"{}";
        std::fs::write(root.join("config/manifest.json"), manifest).unwrap();
        let index = json!({"schema":"cuteafd.fidelity.configs/1","configs":[{
            "name":"config","path":"config/manifest.json","sha256":"bad checksum"}]});
        std::fs::write(root.join("configs.json"), serde_json::to_vec(&index).unwrap()).unwrap();
        let error = download(&ureq::Agent::new(),temporary.path(),"owner/repo",&commit,"config").unwrap_err();
        assert!(error.to_string().contains("cached dataset checksum differs"));
        assert!(download(&ureq::Agent::new(),temporary.path(),"owner/repo","main","config").is_err());
        let panel = json!({"set_sha256":"set","windows":[]});
        let qualification = json!({"set_sha256":"set","qualifies":false});
        let p = serde_json::to_vec(&panel).unwrap();
        let q = serde_json::to_vec(&qualification).unwrap();
        std::fs::write(root.join("windows.json"), &p).unwrap();
        std::fs::write(root.join("qualification.json"), &q).unwrap();
        let manifest = json!({"schema":"cuteafd.fidelity.dataset/1","top_k":1024,
            "kind":"reference-top1024-plus-tail","set_sha256":"set",
            "windows_sha256":digest(&p),"qualification_sha256":digest(&q)});
        assert!(load(&root,&manifest).unwrap_err().to_string().contains("unqualified"));
        std::fs::write(root.join("windows.json"), b"corrupt").unwrap();
        assert!(load(&root,&manifest).unwrap_err().to_string().contains("checksum"));
    }

    #[test]
    fn identities_and_tensor_bounds_fail_closed() {
        assert!(revision("0123456789abcdef0123456789abcdef01234567"));
        assert!(!revision("main")); assert!(!revision(&"g".repeat(40)));
        assert!(!component("..")); assert!(!component("a/b"));
        assert!(safe_path(Path::new("/cache"), "../secret").is_err());
        assert!(safe_path(Path::new("/cache"), "/secret").is_err());
        let header = serde_json::to_vec(&json!({"x":{"dtype":"U32","shape":[1],"data_offsets":[0,4]}})).unwrap();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec(); bytes.extend(header); bytes.extend(42u32.to_le_bytes());
        assert_eq!(u32s(tensor(&bytes,"x","U32",&[1]).unwrap()), vec![42]);
        assert!(tensor(&bytes,"x","F32",&[1]).is_err());
        assert!(tensor(&bytes,"x","U32",&[2]).is_err());
        bytes.pop(); assert!(tensor(&bytes,"x","U32",&[1]).is_err());
        assert!(tensor(&[],"x","U32",&[1]).is_err());
    }
}

#[cfg(test)]
mod split_tests {
    use super::*;

    fn layout(blocks: &[(&str, usize)]) -> Reference {
        let mut reference: Reference = serde_json::from_value(json!({"name":"t", "models":[], "vocab":1,
            "schema":"cuteafd.fidelity.reference/2", "checkpoint":"t", "set_sha256":"t",
            "expect":{"top1_min":0.9,"kl_max":0.06}})).unwrap();
        for (block, count) in blocks {
            let prefix = block.to_ascii_lowercase();
            let numbered = count - usize::from(*block == "E");
            let mut ids: Vec<String> = (0..numbered).map(|i| format!("{prefix}{i:02}")).collect();
            if *block == "E" { ids.push("legacy".into()); }
            for id in ids {
                let n = 512;
                reference.windows.push(Window { id, block: (*block).into(), bucket: "8-16K".into(), tokens: vec![0; n + 1],
                    roles: vec!["gen".into(); n + 1], score_from: 1, top_k: 1, media: vec![],
                    positions: (1..=n).map(|pos| CompactPosition { pos, next: 0, next_lp: 0.0,
                        top: vec![Top { id: 0, lp: 0.0 }], tail_lp: f64::NEG_INFINITY }).collect() });
            }
        }
        reference
    }

    #[test]
    fn sealed_allocation_reproduces_the_sealed_halves() {
        let reference = layout(&[("A", 26), ("B", 12), ("C", 10), ("D", 6), ("E", 10)]);
        assert_eq!(standard_ids(&reference, "decode").unwrap(), split().decode);
        assert_eq!(standard_ids(&reference, "prefill").unwrap(), split().prefill);
    }

    #[test]
    fn extended_b_block_continues_decode_first() {
        let reference = layout(&[("A", 26), ("B", 15), ("C", 10), ("D", 6), ("E", 10)]);
        assert_eq!(standard_layout(&reference).unwrap()["B"], 15);
        let decode = standard_ids(&reference, "decode").unwrap();
        let prefill = standard_ids(&reference, "prefill").unwrap();
        assert_eq!((decode.len(), prefill.len()), (34, 33));
        assert_eq!(&decode[32..], ["b12", "b14"]);
        assert_eq!(&prefill[32..], ["b13"]);
        assert_eq!(standard_half("b15").unwrap(), "prefill");
    }

    #[test]
    fn gaps_duplicates_and_foreign_ids_fail_closed() {
        let mut gap = layout(&[("A", 26), ("B", 15), ("C", 10), ("D", 6), ("E", 10)]);
        gap.windows.retain(|w| w.id != "b13");
        assert!(standard_layout(&gap).is_err());
        let mut misnamed = layout(&[("A", 26), ("B", 15), ("C", 10), ("D", 6), ("E", 10)]);
        misnamed.windows.iter_mut().find(|w| w.id == "b14").unwrap().block = "A".into();
        assert!(standard_layout(&misnamed).is_err());
        let mut duplicate = layout(&[("A", 26), ("B", 12), ("C", 10), ("D", 6), ("E", 10)]);
        let copy = duplicate.windows[0].clone();
        duplicate.windows.push(copy);
        assert!(standard_layout(&duplicate).is_err());
        assert!(standard_half("b05x").is_err() && standard_half("z12").is_err() && standard_half("b11").is_ok());
    }

    #[test]
    fn staged_sets_load_with_their_own_counts() {
        // Locally staged Muse (B = 15) and Mistral (64) sets, when present.
        let Some(builds) = cuteafd_core::paths::builds_root() else { return };
        for (path, b) in [("fidelity-muse-mistral/muse/windows-v2.json", 15usize),
                          ("fidelity-muse-mistral/mistral/windows-v2.json", 12)] {
            let path = builds.join(path);
            let Ok(bytes) = std::fs::read(&path) else { continue };
            let panel: Value = serde_json::from_slice(&bytes).unwrap();
            let mut reference = layout(&[]);
            for raw in panel["windows"].as_array().unwrap() {
                let n = raw["tokens"].as_array().unwrap().len();
                let start = raw["score_from"].as_u64().unwrap() as usize;
                reference.windows.push(Window { id: raw["id"].as_str().unwrap().into(), block: raw["block"].as_str().unwrap().into(),
                    bucket: raw["bucket"].as_str().unwrap().into(), tokens: vec![0; n],
                    roles: raw["roles"].as_array().unwrap().iter().map(|r| r.as_str().unwrap().into()).collect(),
                    score_from: start, top_k: 1, media: vec![],
                    positions: (start..n).map(|pos| CompactPosition { pos, next: 0, next_lp: 0.0,
                        top: vec![Top { id: 0, lp: 0.0 }], tail_lp: f64::NEG_INFINITY }).collect() });
            }
            assert_eq!(standard_layout(&reference).unwrap()["B"], b);
            for half in ["decode", "prefill"] {
                let windows = standard_windows(&reference, half, true).unwrap();
                let generated = windows.iter().flat_map(|w| w.positions.iter().map(|p| &w.roles[p.pos])).filter(|r| *r == "gen").count();
                assert!(generated >= 10_000, "{path:?} {half} {generated}");
            }
        }
    }
}
