//! Immutable HF dataset fetches, checksum validation and sealed compact references.
pub mod full;
use crate::reference::{CompactPosition, Reference, Top, Window};
use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::path::{Component, Path, PathBuf};

const MAX_ESTIMATOR_DIFFERENCE: f64 = 1e-4;
pub const REPOSITORY: &str = "wrldsuksgo2mars/cuteafd-fidelity";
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
pub const QWEN4_MOE_REVISION: &str = "9b60ff33e1d232bf1570c1aad53e1d0b2fc4e007";
pub const QWEN4_MOE_CONFIG: &str = "qwen4-35b-a3b-v2_20261211_own-text-bf16-f32";
pub const QWEN4_MOE_MANIFEST_SHA256: &str = "6e429eb9fa64f4b6e658f1206fee570a40c0e355e479e167bee279e297ce9105";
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
pub const V41_1214_REVISION: &str = "11ae471b0ff4220d442b94824f351002aa3978ef";
pub const V41_1214_CONFIG: &str = "deepseek_v41-v2_20261214_1214";
pub const V41_1214_MANIFEST_SHA256: &str = "18dfc2b366116110a80e41cfeb32bc91af7b567b531c89ec1d122322545d613f";
pub const KIMI_K3_REVISION: &str = "a98e1b9d6b622eec1ccc66fd21b5d48ff11d7c01";
pub const KIMI_K3_CONFIG: &str = "kimi-k3-v2_20261019_own-text-effort-matched-mxfp4-f32";
pub const KIMI_K3_MANIFEST_SHA256: &str = "815442612c25cd1fb5c3b1eb9dde2deb93e395b7d98bcbbdd5a52c829c9fd5cd";
pub const KIMI_K31_REVISION: &str = "777591fb926da184844a9d44fa95017cd9128133";
pub const KIMI_K31_CONFIG: &str = "kimi-k31-v1_20261105_own-text-effort-matched-mxfp4-f32";
pub const KIMI_K31_MANIFEST_SHA256: &str = "59f2c71b10474fb702308fa8b180bc394ef61bc070270fdb6f147a207f5d8fa1";
pub const MUSE_SPARK_REVISION: &str = "d18a3b292cc0a279998123f2ddd16999869bb658";
pub const MUSE_SPARK_CONFIG: &str = "muse-spark-v1_20261031_own-text-bf16";
pub const MUSE_SPARK_MANIFEST_SHA256: &str = "b9ec12b2e008a87d20f88edfe731252b5298d8f4da31cb34a96e5451a92bc717";
pub const MUSE_GLIMMER_REVISION: &str = "1510556f3e0c93d982bed5bcd7dcee45ef742ddc";
pub const MUSE_GLIMMER_CONFIG: &str = "muse-glimmer-1.5-30b-v1_20261221_own-text-bf16-f32";
pub const MUSE_GLIMMER_MANIFEST_SHA256: &str = "3796ceeb44bbe50f60b43e593d656eb70ce1e154c7d51c0c3fb6c3fadf469549";
pub const NEMOCHONK_REVISION: &str = "66b91261e0ecf8ca6fd70165ef5657596fb8e43e";
pub const NEMOCHONK_CONFIG: &str = "nemochonk-flash-v2_20261222_own-text-mxfp4-f32";
pub const NEMOCHONK_MANIFEST_SHA256: &str = "1f1132ec0570ea5ef0671c01ffc2071392fa418543a94eae3972625d359f4931";
pub const NEMOCHONK_NANO_REVISION: &str = "e6414089b5373c2cecf4fa58aa7a637b5831d686";
pub const NEMOCHONK_NANO_CONFIG: &str = "nemochonk-nano-v2_20261230_own-text-mxfp4-f32";
pub const NEMOCHONK_NANO_MANIFEST_SHA256: &str = "e788eaba28a82555d3f3ab710e2863aae22ab1a32de93782b81652d0a029e9c7";
pub const GLM54_REVISION: &str = "662d576afa625bb1ba822b8bc27114dcfa8a429b";
pub const GLM54_CONFIG: &str = "glm54-v2_20261224_own-text-bf16-f32";
pub const GLM54_MANIFEST_SHA256: &str = "298ed90913f1c8c447718de1982261391701dd6aaf41864aa9da3c03dce7a9fa";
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
pub const HY41_FLASH_REVISION: &str = "3b04613dc523c2ab28496000f5d1b620e260d16a";
pub const HY41_FLASH_CONFIG: &str = "hy4.1-flash-v1_20261225_own-text-bf16-f32";
pub const HY41_FLASH_MANIFEST_SHA256: &str = "2d05562b3e01277dd7ff56a6ea4a2bf6155a7d9c2d7bff4403b7419fb60b64f7";
pub const HY4_FULL_REVISION: &str = "ac045b800155a747ac4292a48ea9155728f5863a";
pub const HY4_FULL_CONFIG: &str = "hy4-v1_20261122_own-text-bf16-f32";
pub const HY4_FULL_MANIFEST_SHA256: &str = "5b7a2ab20bb152393566ea23a5a4734c374f4db7ceb356d1527f375883e3ad7c";
pub const ERNIE55_FLASH_REVISION: &str = "9a56c66355e8927559a4f8ffde912ab6354157bf";
pub const ERNIE55_FLASH_CONFIG: &str = "ernie55-flash-v1_20261126_own-text-bf16-f32";
pub const ERNIE55_FLASH_MANIFEST_SHA256: &str = "f428474964b4f33bc25c879b97452dc3a548da810e85169f4e51d216f0fc7560";
pub const LFM3_REVISION: &str = "cd191c884b71b2804956a8ac31238dc059a3ea4c";
pub const LFM3_CONFIG: &str = "lfm3-1.7b-v2_20261202_own-text-bf16-full";
pub const LFM3_MANIFEST_SHA256: &str = "4bb17a61e7f05753f36024919eb995cf20fc6c569aa67582d7664345887a1e8c";
pub const ERGO_REVISION: &str = "76bdd92f086c5a1ab1b740d5e28385eb681b2fed";
pub const ERGO_CONFIG: &str = "ergo-bf16-v1_20261202_own-text";
pub const ERGO_MANIFEST_SHA256: &str = "1683c7089de430a5d53afab5f52d6317698e92749b99369e4c5abeae161212cb";
pub const LING33_REVISION: &str = "050aa7a54658173bac5afe672bda524f599d4736";
pub const LING33_CONFIG: &str = "ling33-flash-v2_20261230_own-text-fp8-f32";
pub const LING33_MANIFEST_SHA256: &str = "632993b61a8507fd09d2cd0e991b17569f0598bfb5e6500f8e3424f84285ac7d";
const ERGO_SET_SHA256: &str = "2f794ce3b1a3ecab2a9e72ac373bbb8d49283c5697b38e1b3d1180db49128a63";
const ERGO_QUALIFICATION_SHA256: &str = "67e9fd2e023b62e8055d12be8feb0e52d5a00678c91aa40079fd83f2bab95a1f";
pub const ERGO_ROOT: &str = "Amazon-FMR/Ergo-bf16";

/// Sealed bench subset v1: agentic A at three context lengths, human code C,
/// structured/tool D, plain E and the frozen context anchor. Never resample.
pub const QUICK_WINDOWS: [&str; 8] = ["legacy", "a00", "a04", "a08", "a20", "c00", "d00", "e00"];

pub fn quick_windows(reference: &Reference) -> Result<Vec<Window>> {
    reference.validate()?;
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
fn layout(windows: &[&Window]) -> Result<std::collections::BTreeMap<String, usize>> {
    use std::collections::{BTreeMap, BTreeSet};
    let split = split();
    let mut counts = BTreeMap::new();
    for w in windows { *counts.entry(w.block.clone()).or_insert(0usize) += 1; }
    let mut expected = BTreeSet::new();
    for (block, count) in &counts {
        let prefix = &split.blocks.iter().find(|(b, _)| b == block)
            .with_context(|| format!("block {block} outside the standard split"))?.1;
        let anchored = usize::from(*block == split.anchor_block);
        ensure!(*count >= anchored, "block {block} lacks its anchor");
        for index in 0..count - anchored { expected.insert(format!("{prefix}{index:02}")); }
        if anchored == 1 { expected.insert(split.anchor.clone()); }
    }
    let present: BTreeSet<_> = windows.iter().map(|w| w.id.clone()).collect();
    ensure!(present.len() == windows.len() && present == expected,
        "dataset window ids differ from its declared block counts (gap, duplicate or misnamed window)");
    for w in windows {
        let prefix = &split.blocks.iter().find(|(b, _)| *b == w.block).unwrap().1;
        ensure!(w.id == split.anchor || w.id.starts_with(prefix.as_str()), "window {} block {} differs", w.id, w.block);
        standard_half(&w.id)?;
    }
    Ok(counts)
}

fn split_ids(windows: &[&Window], path: &str) -> Result<Vec<String>> {
    layout(windows)?;
    let mut ids = Vec::new();
    for w in windows { if standard_half(&w.id)? == path { ids.push(w.id.clone()); } }
    // Sealed order first, then extension ids in window order.
    let sealed = if path == "decode" { &split().decode } else { &split().prefill };
    ids.sort_by_key(|id| sealed.iter().position(|s| s == id).unwrap_or(usize::MAX));
    Ok(ids)
}

fn split_balance(windows: &[&Window], positions: impl Fn(&Window) -> Vec<usize>) -> Value {
    let mut balance = json!({});
    for path in ["decode", "prefill"] {
        let mut buckets = std::collections::BTreeMap::new();
        let mut generated = 0usize;
        for w in windows.iter().filter(|w| standard_half(&w.id).ok() == Some(path)) {
            *buckets.entry(w.bucket.as_str()).or_insert(0usize) += 1;
            generated += positions(w).iter().filter(|&&p| w.roles[p] == "gen").count();
        }
        balance[path] = json!({"context_buckets":buckets,"generated_positions":generated});
    }
    balance
}

fn window_refs(reference: &Reference) -> Vec<&Window> { reference.windows.iter().collect() }
fn scored_positions(window: &Window) -> Vec<usize> { window.positions.iter().map(|p| p.pos).collect() }
fn sealed_positions(window: &Window) -> Vec<usize> { (window.score_from..window.tokens.len()).collect() }

pub fn standard_layout(reference: &Reference) -> Result<std::collections::BTreeMap<String, usize>> {
    layout(&window_refs(reference))
}
pub fn standard_ids(reference: &Reference, path: &str) -> Result<Vec<String>> {
    split_ids(&window_refs(reference), path)
}
pub fn standard_balance(reference: &Reference) -> Value {
    split_balance(&window_refs(reference), scored_positions)
}

pub fn prefill_admitted(settings: &[crate::report::Setting]) -> bool {
    settings.iter().any(|s| s.name == "prefill-scoring" && s.source == "resolved"
        && s.value.as_deref() == Some("streamed"))
}

/// Fail closed unless the set's windows are exactly its declared block counts under
/// the sealed split rule; then check per-half rows and bucket balance.
fn validate_standard(windows: &[&Window], positions: impl Fn(&Window) -> Vec<usize>) -> Result<()> {
    use std::collections::BTreeMap;
    layout(windows)?;
    ensure!(windows.iter().all(|w| positions(w).len() == 512), "dataset differs from 512-row standard windows");
    let halves: Vec<Vec<&Window>> = ["decode", "prefill"].iter().map(|half| {
        let ids = split_ids(windows, half).unwrap();
        ids.iter().map(|id| *windows.iter().find(|w| &w.id == id).unwrap()).collect()
    }).collect();
    let mut buckets = Vec::new();
    for half in &halves {
        let mut counts = BTreeMap::new();
        let mut roles = BTreeMap::new();
        for w in half {
            *counts.entry(w.bucket.as_str()).or_insert(0i32) += 1;
            for p in positions(w) { *roles.entry(w.roles[p].as_str()).or_insert(0usize) += 1; }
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
    Ok(())
}

pub fn standard_windows(reference: &Reference, path: &str, admitted: bool) -> Result<Vec<Window>> {
    reference.validate()?;
    let windows = window_refs(reference);
    validate_standard(&windows, scored_positions)?;
    ensure!(matches!(path, "decode" | "prefill") && (admitted || path == "decode"),
        "standard-v2 prefill scoring not admitted");
    if !admitted { return Ok(reference.windows.clone()); }
    let ids = split_ids(&windows, path)?;
    Ok(ids.iter().map(|id| reference.windows.iter().find(|w| &w.id == id).unwrap().clone()).collect())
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
    // Longer bases first: stop at the first matching base so an excluded suffix
    // (`-BF16`, `-FP8`, non-hyphen extensions like `Flashlight` or `_x`, or
    // drafters) returns `None` immediately and never falls through to a shorter
    // prefix such as `DeepSeek-V4.1-Flash` or `GLM-5.3`.
    for base in ["Qwen3.8-Flash-Next", "GLM-5.3-Flash", "DeepSeek-V4.1-Flash-1214", "DeepSeek-V4.1-Flash-1017", "DeepSeek-V4.1-Flash",
        "DeepSeek-V4-Flash-0731", "DeepSeek-V4-Pro-0813", "GLM-5.3"] {
        if let Some(suffix) = name.strip_prefix(base) {
            if suffix.is_empty() {
                return Some(base);
            }
            let lower = suffix.to_ascii_lowercase();
            return (suffix.starts_with('-')
                && !suffix.starts_with("-BF16")
                && !suffix.starts_with("-FP8")
                && !lower.contains("speculator")
                && !lower.contains("dflash"))
                .then_some(base);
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
        Some("DeepSeek-V4.1-Flash-1214") => return crate::fidelity_match::official("deepseek-ai/DeepSeek-V4.1-Flash-1214")
            .map(|p| (p.revision, p.config)),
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
        (QWEN4_MOE_REVISION, QWEN4_MOE_CONFIG) => Some(QWEN4_MOE_MANIFEST_SHA256),
        (QWEN35_9B_REVISION, QWEN35_9B_CONFIG) => Some(QWEN35_9B_MANIFEST_SHA256),
        (QWEN38_27B_REVISION, QWEN38_27B_CONFIG) => Some(QWEN38_27B_MANIFEST_SHA256),
        (STEP5_REVISION, STEP5_CONFIG) => Some(STEP5_MANIFEST_SHA256),
        (V41_1017_REVISION, V41_1017_CONFIG) => Some(V41_1017_MANIFEST_SHA256),
        (V41_1214_REVISION, V41_1214_CONFIG) => Some(V41_1214_MANIFEST_SHA256),
        (KIMI_K3_REVISION, KIMI_K3_CONFIG) => Some(KIMI_K3_MANIFEST_SHA256),
        (KIMI_K31_REVISION, KIMI_K31_CONFIG) => Some(KIMI_K31_MANIFEST_SHA256),
        (MUSE_SPARK_REVISION, MUSE_SPARK_CONFIG) => Some(MUSE_SPARK_MANIFEST_SHA256),
        (MUSE_GLIMMER_REVISION, MUSE_GLIMMER_CONFIG) => Some(MUSE_GLIMMER_MANIFEST_SHA256),
        (NEMOCHONK_REVISION, NEMOCHONK_CONFIG) => Some(NEMOCHONK_MANIFEST_SHA256),
        (NEMOCHONK_NANO_REVISION, NEMOCHONK_NANO_CONFIG) => Some(NEMOCHONK_NANO_MANIFEST_SHA256),
        (GLM54_REVISION, GLM54_CONFIG) => Some(GLM54_MANIFEST_SHA256),
        (MISTRAL_LARGE4_REVISION, MISTRAL_LARGE4_CONFIG) => Some(MISTRAL_LARGE4_MANIFEST_SHA256),
        (MINIMAX_M3_REVISION, MINIMAX_M3_CONFIG) => Some(MINIMAX_M3_MANIFEST_SHA256),
        (INKLING2_REVISION, INKLING2_CONFIG) => Some(INKLING2_MANIFEST_SHA256),
        (INKLING2_MINI_REVISION, INKLING2_MINI_CONFIG) => Some(INKLING2_MINI_MANIFEST_SHA256),
        (HY4_REVISION, HY4_CONFIG) => Some(HY4_MANIFEST_SHA256),
        (HY41_FLASH_REVISION, HY41_FLASH_CONFIG) => Some(HY41_FLASH_MANIFEST_SHA256),
        (HY4_FULL_REVISION, HY4_FULL_CONFIG) => Some(HY4_FULL_MANIFEST_SHA256),
        (ERNIE55_FLASH_REVISION, ERNIE55_FLASH_CONFIG) => Some(ERNIE55_FLASH_MANIFEST_SHA256),
        (LFM3_REVISION, LFM3_CONFIG) => Some(LFM3_MANIFEST_SHA256),
        (ERGO_REVISION, ERGO_CONFIG) => Some(ERGO_MANIFEST_SHA256),
        (LING33_REVISION, LING33_CONFIG) => Some(LING33_MANIFEST_SHA256),
        (MIMO_PRO_MEDIA_REVISION, MIMO_PRO_MEDIA_CONFIG) => Some(MIMO_PRO_MEDIA_MANIFEST_SHA256),
        (GLM_REVISION, GLM_CONFIG) => Some("cc973cec8df82119ccd53367d014c73b271808a561f81d3629b06093de3b00e0"),
        (V4PRO_REVISION, V4PRO_CONFIG) => Some("7b4fd7b51670ff03fbfab6a21b72d999163ddee9bd3eec34c89f1d6c2f83488f"),
        _ => None,
    }
}

fn check_manifest_identity(manifest: &Value, repo: &str, commit: &str, config: &str) -> Result<()> {
    ensure!(manifest["config"] == config, "dataset config identity differs");
    if repo == REPOSITORY {
        if let Some(p) = crate::fidelity_match::PUBLICATIONS.iter().find(|p| p.revision == commit && p.config == config) {
            ensure!(manifest["root_checkpoint"]["id"] == p.root,
                "pinned publication logit root differs from highest official root {}", p.root);
        }
    }
    Ok(())
}

/// Offline-only loader for an already-cached sealed dataset publication.
/// Returns `Ok(None)` if the manifest is not present in `cache`; never performs network I/O.
fn cached_manifest(cache: &Path, repo: &str, commit: &str, config: &str) -> Result<Option<(PathBuf, String, Value)>> {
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
    if let Some(expected) = pinned_manifest_sha256(repo, commit, config) {
        ensure!(digest(&bytes) == expected, "pinned manifest checksum differs");
    }
    let manifest: Value = serde_json::from_slice(&bytes)?;
    check_manifest_identity(&manifest, repo, commit, config)?;
    Ok(Some((base, digest(&bytes), manifest)))
}

fn dataset_identity(qualification: &Value, manifest: &Value, repo: &str, commit: &str, config: &str) -> Result<Value> {
    let label = qualification_label(qualification, manifest)?;
    let mut dataset = json!({
        "repository": repo,
        "revision": commit,
        "config": config,
        "qualification": label,
        "root_checkpoint": manifest["root_checkpoint"],
        "text_checkpoint": manifest.get("text_checkpoint").unwrap_or(&manifest["checkpoint"]),
    });
    if qwen4_hosted_wire_free_schema(&qualification["reference_provenance"]["source_pin"]["generation_identity_schema"]) {
        // load()/panel_documents() already verified the published recipe
        // against the source pin and its two independent canonical hashes.
        dataset["recipe_deviation"] = manifest["recipe_deviation"].clone();
    }
    if manifest["family"] == "qwen4_moe" && manifest["root_checkpoint"]["revision"] == QWEN4_MOE_TARGET_ROOT_REVISION {
        for key in ["scoring_source_revision", "target_root_revision", "root_equivalence_sha256"] {
            dataset[key] = manifest[key].clone();
        }
    }
    Ok(dataset)
}

/// Keep the ordinary reference estimator label; expose the coverage change
/// separately wherever fidelity is displayed, rather than changing verdicts.
pub(crate) fn recipe_deviation_note(dataset: &Value) -> Option<&'static str> {
    (dataset["qualification"] == "reference"
        && dataset["recipe_deviation"]["id"] == QWEN4_WIRE_FREE_DEVIATION_ID
        && dataset["recipe_deviation"]["cross_family_incomparable_blocks"] == json!(["A","D"]))
        .then_some("hosted-wire-tool-free-ad/1 (A/D cross-family non-comparable)")
}

pub fn load_cached(cache: &Path, repo: &str, commit: &str, config: &str) -> Result<Option<(Reference, String, Value)>> {
    load_cached_checked(cache, repo, commit, config, None)
}

/// Like [`load_cached`], but fails fast on a manifest `reference_sha256` mismatch before
/// reading and decoding every window's dense logit tensor file.
pub fn load_cached_checked(
    cache: &Path,
    repo: &str,
    commit: &str,
    config: &str,
    expected_digest: Option<&str>,
) -> Result<Option<(Reference, String, Value)>> {
    let Some((base, digest, manifest)) = cached_manifest(cache, repo, commit, config)? else { return Ok(None); };
    if let Some(expected) = expected_digest {
        ensure!(digest == expected, "reference sha256 ({digest}) differs from full runs ({expected})");
    }
    let (reference, dataset) = load_with_identity(&base, &manifest, repo, commit, config)?;
    Ok(Some((reference, digest, dataset)))
}

/// Golden runners mount a single config directory, without the cache hierarchy.
/// Bind their reports to the same publication identity as the fidelity CLI.
pub fn load_pinned_config(base: &Path, commit: &str, config: &str) -> Result<(Reference, Value)> {
    ensure_valid_publication(REPOSITORY, commit, config)?;
    let hash = pinned_manifest_sha256(REPOSITORY, commit, config).context("unrecognized fidelity publication")?;
    let manifest: Value = serde_json::from_slice(&checked(base, "manifest.json", hash)?)?;
    check_manifest_identity(&manifest, REPOSITORY, commit, config)?;
    load_with_identity(base, &manifest, REPOSITORY, commit, config)
}

fn load_with_identity(base: &Path, manifest: &Value, repo: &str, commit: &str, config: &str) -> Result<(Reference, Value)> {
    let reference = load(base, manifest)?;
    let qualification: Value = serde_json::from_slice(&checked(base, "qualification.json",
        manifest["qualification_sha256"].as_str().context("qualification hash")?)?)?;
    let dataset = dataset_identity(&qualification, manifest, repo, commit, config)?;
    Ok((reference, dataset))
}


/// Authenticated panel metadata only. No scored tensor rows are loaded or synthesized.
pub(crate) struct VerifiedPanel {
    digest: String,
    set_sha256: String,
    dataset: Value,
    expect: crate::reference::Expect,
    windows: Vec<Window>,
}

pub(crate) fn load_cached_panel_metadata(cache: &Path, run: &crate::fidelity::Run) -> Result<Option<VerifiedPanel>> {
    let dataset = run.dataset.as_ref().context("checked dual comparison requires published dataset metadata")?;
    let repo = dataset["repository"].as_str().context("missing dataset repository")?;
    let commit = dataset["revision"].as_str().context("missing dataset revision")?;
    let config = dataset["config"].as_str().context("missing dataset config")?;
    let Some((base, digest, manifest)) = cached_manifest(cache, repo, commit, config)? else { return Ok(None); };
    let (panel, qualification) = panel_documents(&base, &manifest)?;
    let dataset = dataset_identity(&qualification, &manifest, repo, commit, config)?;
    let files = manifest["files"].as_array().context("tensor files")?;
    let raw_windows = panel["windows"].as_array().context("panel windows")?;
    ensure!(!raw_windows.is_empty() && files.len() == raw_windows.len(), "dataset window coverage differs");
    let mut seen = std::collections::BTreeSet::new();
    let mut windows = Vec::new();
    for raw in raw_windows {
        let entry = window_entry(files, raw)?;
        let window = parse_panel_window(raw, &qualification, &manifest)?;
        ensure!(seen.insert(window.id.clone()), "duplicate window {}", window.id);
        ensure!(window.tokens.len() - window.score_from == 512 && entry["shape"] == json!([512,1024]),
            "dataset scored row count differs");
        windows.push(window);
    }
    if manifest["family"] == "qwen4_moe" {
        qwen4_validate_panel(&windows, &qualification)?;
    }
    if matches!(qualification["kind"].as_str(), Some("reference" | "reference_only")) {
        layout(&windows.iter().collect::<Vec<_>>())?;
    }
    ensure!(dataset["root_checkpoint"]["id"].as_str().is_some_and(|s| !s.is_empty())
        && dataset["text_checkpoint"].as_str().is_some_and(|s| !s.is_empty()), "missing panel root/text identity");
    let set_sha256 = manifest["set_sha256"].as_str().context("missing set digest")?.to_owned();
    ensure!(!set_sha256.is_empty(), "empty set digest");
    let expect = serde_json::from_value(manifest["expect"].clone())?;
    let verified = VerifiedPanel { digest, set_sha256, dataset, expect, windows };
    verified.verify(run)?;
    Ok(Some(verified))
}

/// Exact publication identity, with tier-specific metadata removed by the caller.
pub(crate) fn verify_dataset_identity(dataset: &Value, manifest_dataset: &Value) -> Result<()> {
    for field in ["repository", "revision", "config", "qualification", "root_checkpoint", "text_checkpoint"] {
        ensure!(dataset.get(field) == manifest_dataset.get(field),
            "claimed dataset.{field} differs from authentic sealed manifest");
    }
    ensure!(dataset == manifest_dataset, "claimed dataset publication metadata differs from authentic sealed manifest");
    Ok(())
}

impl VerifiedPanel {
    /// Validate exactly the authentic row keys and run identity, not absent reference logits.
    pub(crate) fn verify(&self, run: &crate::fidelity::Run) -> Result<()> {
        ensure!(run.reference_sha256 == self.digest && run.set_sha256 == self.set_sha256,
            "run reference or set digest differs from sealed manifest");
        let mut dataset = run.dataset.clone().context("missing dataset identity")?;
        let object = dataset.as_object_mut().context("dataset must be an object")?;
        let subset = object.remove("standard_subset");
        verify_dataset_identity(&dataset, &self.dataset)?;
        let expected_kind = match dataset["qualification"].as_str() {
            Some("paired qualified") => "qualified-top1024-plus-tail",
            Some("reference") => "reference-top1024-plus-tail",
            Some("reference-only qualified") => "reference-only-top1024-plus-tail",
            _ => anyhow::bail!("unsupported dataset qualification label"),
        };
        ensure!(run.kl_kind == expected_kind, "run KL estimator differs from sealed qualification");
        if let Some(recorded) = &run.reference_selection {
            ensure!(dataset["root_checkpoint"]["id"] == recorded.reference_root
                && dataset["revision"] == recorded.revision && dataset["config"] == recorded.config,
                "recorded reference resolution differs from manifest");
            if let Some(text) = &recorded.text_checkpoint {
                ensure!(dataset["text_checkpoint"] == *text, "recorded text checkpoint differs from manifest");
            }
        }
        ensure!(run.floor_top1 == self.expect.top1_min && run.floor_kl == self.expect.kl_max
            && run.tripwire_expect == self.expect.tripwires, "run expectations differ from sealed manifest");
        let windows: Vec<&Window> = self.windows.iter().collect();
        let path = match run.path_shape.as_str() {
            "decode-shaped" => "decode", "prefill-shaped" => "prefill",
            _ => anyhow::bail!("unknown scoring shape"),
        };
        let ids = match run.tier.as_str() {
            STANDARD_TIER => {
                validate_standard(&windows, sealed_positions)?;
                let decode = split_ids(&windows, "decode")?;
                let prefill = split_ids(&windows, "prefill")?;
                let expected = json!({"version":STANDARD_TIER,"sha256":STANDARD_SPLIT_SHA256,
                    "mode":format!("{} decode / {} prefill", decode.len(), prefill.len()),"decode":decode,"prefill":prefill});
                ensure!(subset.as_ref() == Some(&expected), "standard_subset differs from authentic split");
                if path == "decode" { decode } else { prefill }
            }
            "full" => {
                ensure!(subset.is_none(), "full comparison must not claim a standard_subset");
                windows.iter().map(|w| w.id.clone()).collect()
            }
            _ => anyhow::bail!("checked dual comparison requires Full or Standard-v2"),
        };
        let mut expected = std::collections::BTreeSet::new();
        for w in windows.into_iter().filter(|w| ids.contains(&w.id)) {
            for p in sealed_positions(w) {
                expected.insert((w.id.as_str(), w.block.as_str(), w.bucket.as_str(), w.roles[p].as_str(), p));
            }
        }
        let mut actual = std::collections::BTreeSet::new();
        for row in &run.score.records {
            ensure!(actual.insert((row.window.as_str(),row.block.as_str(),row.bucket.as_str(),row.role.as_str(),row.position)),
                "duplicate scored row");
        }
        ensure!(actual == expected, "run row coverage differs from authentic panel");
        Ok(())
    }
}

pub fn download(agent: &ureq::Agent, cache: &Path, repo: &str, commit: &str, config: &str)
    -> Result<(Reference, String, Value)> {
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
    if let Some(expected) = pinned_manifest_sha256(repo, commit, config) {
        ensure!(digest(&bytes) == expected, "pinned manifest checksum differs");
    }
    let manifest: Value = serde_json::from_slice(&bytes)?;
    check_manifest_identity(&manifest, repo, commit, config)?;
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
    let dataset = dataset_identity(&qualification, &manifest, repo, commit, config)?;
    Ok((reference, digest(&bytes), dataset))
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

fn panel_documents(root: &Path, manifest: &Value) -> Result<(Value, Value)> {
    // Ergo's independent-window proof is qualified for the sealed publication
    // only; even local callers must use its exact immutable manifest.
    if is_ergo_reference(manifest) {
        let pinned: Value = serde_json::from_slice(&checked(root, "manifest.json", ERGO_MANIFEST_SHA256)?)?;
        ensure!(&pinned == manifest, "Ergo pinned manifest identity differs");
    }
    ensure!(manifest["schema"] == "cuteafd.fidelity.dataset/1" && manifest["top_k"] == 1024
        && manifest["kind"] == "reference-top1024-plus-tail", "unsupported dataset format");
    let panel: Value = serde_json::from_slice(&checked(root, "windows.json", manifest["windows_sha256"].as_str().context("windows hash")?)?)?;
    let qualification_bytes = checked(root, "qualification.json", manifest["qualification_sha256"].as_str().context("qualification hash")?)?;
    let qualification: Value = serde_json::from_slice(&qualification_bytes)?;
    ensure!(panel["set_sha256"] == manifest["set_sha256"] && qualification["set_sha256"] == manifest["set_sha256"]
        && qualification["qualifies"] == true, "unqualified or mismatched dataset set");
    if manifest["family"] == "qwen4_moe" {
        ensure!(qwen4_generation_panel_matches(&qualification["reference_provenance"]["source_pin"],
            &panel), "Qwen4 generation panel provenance differs");
    }
    qualification_label(&qualification, manifest)?;
    if manifest["family"] == "qwen4_moe" {
        qwen4_check_proof_bytes(&qualification_bytes, &qualification)?;
        ensure!(panel["publication_provenance"]["source_set_sha256"] == manifest["set_sha256"]
            && panel["reference_snapshot"] == qualification["native_f32_qualification"]["snapshot_identity"]
            && panel["tokenizer_sha256"] == panel["reference_snapshot"]["tokenizer_sha256"],
            "native panel source set or snapshot provenance differs");
        ensure!(qwen4_hosted_recipe_matches(&qualification["reference_provenance"]["source_pin"], &panel),
            "Qwen4 hosted recipe/deviation identity differs");
    }
    if matches!(qualification["kind"].as_str(), Some("reference" | "reference_only")) {
        ensure!(panel["checkpoint"] == manifest["checkpoint"]
            && manifest["checkpoint"] == manifest["root_checkpoint"]["id"],
            "reference-only panel identity differs");
    }
    Ok((panel, qualification))
}

fn window_entry<'a>(files: &'a [Value], raw: &Value) -> Result<&'a Value> {
    let matches: Vec<_> = files.iter().filter(|e| e["window"] == raw["id"]).collect();
    ensure!(matches.len() == 1, "missing or duplicate tensor window");
    Ok(matches[0])
}

fn parse_panel_window(raw: &Value, qualification: &Value, manifest: &Value) -> Result<Window> {
    let mut value = raw.clone(); value["positions"] = json!([]); value["top_k"] = json!(1024);
    let window: Window = serde_json::from_value(value)?;
    if manifest["family"] == "lfm3" {
        // qualification_label has required the official-full reference kind.
        let proof = &qualification["official_full"]["windows"][window.id.as_str()];
        ensure!(proof["tokens"] == json!(window.tokens.len())
            && proof["tokens_sha256"] == digest(&serde_json::to_vec(&window.tokens)?),
            "LFM3 official-full token proof differs: {}", window.id);
    }
    if is_ergo_reference(manifest) {
        let proof = &qualification["independent_windows"]["windows"][window.id.as_str()];
        ensure!(proof["tokens"] == json!(window.tokens.len())
            && proof["tokens_sha256"] == digest(&serde_json::to_vec(&window.tokens)?)
            && proof["query_heads_per_call"] == json!(if window.tokens.len() <= 8448 { 64 } else { 8 }),
            "Ergo independent-window token or attention geometry differs: {}", window.id);
    }
    window.validate_metadata(manifest["vocab"].as_u64().context("missing vocabulary")? as usize)?;
    if manifest["family"] == "qwen4_moe" {
        let proof = &qualification["native_f32_qualification"]["windows"][&window.id];
        ensure!(window.media.is_empty() && proof["input_length"] == window.tokens.len()
            && proof["tokens_sha256"] == digest(&serde_json::to_vec(&window.tokens)?)
            && proof["roles_sha256"] == digest(&serde_json::to_vec(&window.roles)?)
            && proof["score_from"] == window.score_from
            && proof["positions_sha256"] == digest(&serde_json::to_vec(&sealed_positions(&window))?)
            && window.tokens.len() - window.score_from == 512,
            "native window token/role/score geometry differs: {}", window.id);
        ensure!(window.block != "C" || window.roles.iter().all(|r| r == "ctx"),
            "native plain-code rows are context only");
        if window.id == "legacy" {
            ensure!(window.tokens.len() == 513 && window.score_from == 1
                && window.roles.iter().all(|r| r == "ctx")
                && raw["provenance"]["sha256"] == QWEN4_LEGACY_CONTEXT_SHA256
                && raw["provenance"]["sha256"] == qualification["reference_provenance"]["source_pin"]["legacy_context_sha256"],
                "native legacy context differs");
        }
    }
    Ok(window)
}

pub fn load(root: &Path, manifest: &Value) -> Result<Reference> {
    let (panel, qualification) = panel_documents(root, manifest)?;
    let mut reference: Reference = serde_json::from_value(json!({"name":manifest["config"],
        "models":[manifest["checkpoint"]],"vocab":manifest["vocab"],"expect":manifest["expect"],
        "schema":"cuteafd.fidelity.reference/2","checkpoint":manifest["checkpoint"],
        "set_sha256":manifest["set_sha256"],"quick_windows":panel["quick_windows"]}))?;
    let files = manifest["files"].as_array().context("tensor files")?;
    let windows = panel["windows"].as_array().context("panel windows")?;
    ensure!(files.len() == windows.len(), "dataset window coverage differs");
    let load_window = |raw: &Value| -> Result<Window> {
        let entry = window_entry(files, raw)?;
        let mut window = parse_panel_window(raw, &qualification, manifest)?;
        let bytes = checked(root, entry["path"].as_str().context("tensor path")?, entry["sha256"].as_str().context("tensor hash")?)?;
        ensure!(entry["bytes"].as_u64() == Some(bytes.len() as u64), "tensor byte length differs");
        let n = window.tokens.len().checked_sub(window.score_from).context("invalid score start")?;
        ensure!(n == 512 && entry["shape"] == json!([n,1024]), "dataset scored row count differs");
        let positions = u32s(tensor(&bytes, "positions", "U32", &[n])?);
        let next = u32s(tensor(&bytes, "next_token_ids", "U32", &[n])?);
        let roles = tensor(&bytes, "roles", "U8", &[n])?;
        let ids = u32s(tensor(&bytes, "top_ids", "U32", &[n,1024])?);
        let lp_raw = tensor(&bytes, "top_log_probs", "F16", &[n,1024])?;
        let half_lut = crate::fidelity_rows::half_table();
        let tails = floats(tensor(&bytes, "tail_log_mass", "F32", &[n])?);
        let next_lps = floats(tensor(&bytes, "next_token_log_prob", "F32", &[n])?);
        ensure!(window.roles.len() == window.tokens.len(), "invalid role coverage");
        window.positions.reserve(n);
        let mut mass = [0.0f64; 1025];
        for i in 0..n {
            let pos = positions[i] as usize;
            ensure!(pos == window.score_from + i && next[i] == window.tokens[pos]
                && roles[i] <= 1 && (roles[i] == 1) == (window.roles[pos] == "gen"), "tensor token/position/role differs");
            let base = i * 1024;
            let row_bytes = &lp_raw[base * 2..(base + 1024) * 2];
            for j in 0..1024 {
                let bits = u16::from_le_bytes([row_bytes[j * 2], row_bytes[j * 2 + 1]]);
                mass[j] = half_lut[bits as usize];
            }
            mass[1024] = tails[i];
            crate::fidelity_rows::normalize(&mut mass)?;
            let row_ids = &ids[base..base + 1024];
            let mut top = Vec::with_capacity(1024);
            for j in 0..1024 {
                top.push(Top { id: row_ids[j], lp: mass[j] });
            }
            window.positions.push(CompactPosition {pos,next:next[i],next_lp:next_lps[i],top,tail_lp:mass[1024]});
        }
        Ok(window)
    };
    let workers = std::thread::available_parallelism()
        .map(|n| n.get().min(8))
        .unwrap_or(1)
        .min(windows.len());
    if workers <= 1 {
        for raw in windows {
            reference.windows.push(load_window(raw)?);
        }
    } else {
        let chunk_size = windows.len().div_ceil(workers);
        let chunks: Vec<Result<Vec<Window>>> = std::thread::scope(|scope| {
            let handles: Vec<_> = windows
                .chunks(chunk_size)
                .map(|chunk| scope.spawn(|| chunk.iter().map(&load_window).collect::<Result<Vec<_>>>()))
                .collect();
            handles.into_iter().map(|h| h.join().expect("fidelity window loader thread panicked")).collect()
        });
        reference.windows.reserve(windows.len());
        for chunk in chunks {
            reference.windows.extend(chunk?);
        }
    }
    reference.validate()?;
    if manifest["family"] == "qwen4_moe" {
        qwen4_validate_panel(&reference.windows, &qualification)?;
    }
    if matches!(qualification["kind"].as_str(), Some("reference" | "reference_only")) {
        // Coverage is exactly the set's own block counts under the sealed split rule.
        standard_layout(&reference)?;
    }
    Ok(reference)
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

pub(crate) const HY4_ROOT: &str = "tencent/Hy4-flash";
const HY4_ROOT_REVISION: &str = "d88c9dfd96ba4f2e6b92adba0b8e8f1c8696f959";
pub(crate) const HY41_FLASH_ROOT: &str = "tencent/Hy4.1-flash";
const HY41_FLASH_ROOT_REVISION: &str = "0db369642c550cab91645d0c4a6bc1739da2ac0c";
// Mirror families.hy4_flash.sources. The family and Transformers files are shared,
// but the checkpoint pins and Engram arithmetic are specific to each release.
const HY4_CONFIG_SHA256: &str = "a59ea10f98683e83c6515e340c85e24eb2e48c91d75af491ed3d6e88c3bc1b3c";
const HY4_INDEX_SHA256: &str = "0cd31d2ffceb989e4d465d0c80be5731f6941dbf434ad84506e30930fa02e192";
const HY4_ARITHMETIC: &str = "BF16 checkpoint, IEEE F32 forward; per-vector Engram E4M3 QDQ; fixed-M128 projections and query tiles; vision, cache and DFly off.";
const HY41_FLASH_ARITHMETIC: &str = "BF16 checkpoint, IEEE F32 forward; exact BF16 Engram rows; fixed-M128 projections and query tiles; vision, cache and DFly off.";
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
    let root = &manifest["root_checkpoint"];
    let (revision, config, index, arithmetic) = match root["id"].as_str() {
        Some(HY4_ROOT) => (HY4_ROOT_REVISION, HY4_CONFIG_SHA256, HY4_INDEX_SHA256, HY4_ARITHMETIC),
        Some(HY41_FLASH_ROOT) => (HY41_FLASH_ROOT_REVISION,
            "ea28c5a4cd67012f4d5ba4a23f0fe6f7b7032eed2cc5c7cc700bbe721a3abb6f",
            "e1d21bca48e9888666211021ab48d8b1de9d1bf2224e01da24b3218a4d66238a", HY41_FLASH_ARITHMETIC),
        _ => return false,
    };
    root["revision"] == revision
        && provenance["root_arithmetic"]["arithmetic"] == arithmetic
        && source["config_sha256"] == config && source["index_sha256"] == index
        && manifest["vocab"] == 120832
        && provenance["source_identity_provider"] == "families.hy4_flash.golden"
        && source["checkpoint"] == root["id"] && source["revision"] == revision
        && source["transformers_revision"] == HY4_UPSTREAM
        && source["config_sha256"] == provenance["snapshot_identity"]["config_sha256"]
        && ["model_sha256", "golden_sha256", "sources_sha256", "layer_major_sha256"]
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

pub(crate) const NEMOCHONK_ROOT: &str = "mistralai/NemoChonk-Flash-422B-A24B-Preview";
const NEMOCHONK_ROOT_REVISION: &str = "418b84aa0a1f4c912fe220f544f515a44b259389";
pub(crate) const NEMOCHONK_NANO_ROOT: &str = "mistralai/NemoChonk-Nano-95B-A7B-Preview";
const NEMOCHONK_NANO_ROOT_REVISION: &str = "734979ee6f2e51b194a223139ce58b00f7a6dde2";

/// What differs between the published references of the two official checkpoints.
struct NemochonkRoot {
    id: &'static str,
    revision: &'static str,
    params_sha256: &'static str,
    layers: usize,
    harness_commit: &'static str,
    golden_sha256: &'static str,
    layer_major_sha256: &'static str,
}

const NEMOCHONK_ROOTS: [NemochonkRoot; 2] = [
    NemochonkRoot {
        id: NEMOCHONK_ROOT,
        revision: NEMOCHONK_ROOT_REVISION,
        params_sha256: "3221b7d58b504dac6e2761ea38259f5373edddf5edf35be4f7c6245cc1b7fc65",
        layers: 52,
        harness_commit: "a15d08b42a7141836e548e0e3550c6791dcc0b1e",
        golden_sha256: "a538a2f5401ed0ee5524c7b1bd63ce04c5bdfd4afa6615d9b41f413d2c4f264b",
        layer_major_sha256: "2d9d73ba45c87d7dedee31722a1aa252b2d0386627ee6aafb930975bd1518a8d",
    },
    NemochonkRoot {
        id: NEMOCHONK_NANO_ROOT,
        revision: NEMOCHONK_NANO_ROOT_REVISION,
        params_sha256: "71eac6d54e6636845b090254b840e7950992e0be5ff4a0fe0ef5e8fa03b4a297",
        layers: 40,
        harness_commit: "6e083d862e5292971f5f0d23a9460fa08c9f0678",
        golden_sha256: "7d9ce4fada8f74d1907c0ac00bedc6b4ee5a21489dcd575cff56b5b6cc404bc9",
        layer_major_sha256: "c3895c68bb873b1776fb202346cf09519ba26fa49037437217e33a2434b19588",
    },
];

/// The standalone reference runs BF16 core and MXFP4 routed weights in F32.
/// The source config pin names config.py. The snapshot config pin names params.json.
fn nemochonk_reference_sources(provenance: &Value, manifest: &Value) -> bool {
    let Some(root) = NEMOCHONK_ROOTS.iter().find(|root| manifest["root_checkpoint"]["id"] == root.id) else { return false };
    let identity = &provenance["snapshot_identity"];
    let source = &provenance["source_pin"];
    let gates = &provenance["gates"];
    let forward = &provenance["official_forward"];
    let files = [
        ("config_sha256", "cbf5cbffefc5f4a2da0ce7c54ff6f325e19d23b4aa36a028c25d3697aae4cc70"),
        ("golden_sha256", root.golden_sha256),
        ("layer_major_sha256", root.layer_major_sha256),
        ("model_sha256", "eea04ec470493ffba9be978fc979c516b55a16010d9eaa5ee000caf68ec01dd7"),
        ("ops_sha256", "024d238fa163e4f86aadf3b531acc447017c3fdc998712a66d3a3a58027fc710"),
        ("shape_invariant_sha256", "c53d3932e2cb4d1d010c984320dc9f39544923071bf6864db8468f40ea0eaf03"),
    ];
    manifest["root_checkpoint"]["revision"] == root.revision
        && manifest["checkpoint"] == root.id && manifest["vocab"] == 262144
        && identity["tokenizer_kind"] == "tekken"
        && identity["tokenizer_sha256"] == "27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c"
        && identity["config_sha256"] == root.params_sha256
        && source["checkpoint"] == root.id && source["revision"] == root.revision
        && files.iter().all(|(key, digest)| source[*key] == *digest)
        && provenance["harness_commit"] == root.harness_commit
        && gates["fixed_rows"] == 128 && gates["arithmetic"]["dtype"] == "float32"
        && gates["arithmetic"]["matmul_precision"] == "highest"
        && gates["arithmetic"]["torch_matmul_tf32"] == false && gates["arithmetic"]["cudnn_tf32"] == false
        && gates["official_forward"] == *forward && forward["passed"] == true
        && forward["layers"].as_array().is_some_and(|layers| layers.len() == root.layers)
        && forward["top1"].as_f64().is_some_and(|x| (0.99..=1.0).contains(&x))
        && forward["kl"].as_f64().is_some_and(|x| (0.0..=1e-4).contains(&x))
        && forward["relative_logit_l2"].as_f64().is_some_and(|x| (0.0..=0.01).contains(&x))
}

pub(crate) const GLM54_ROOT: &str = "zai-org/GLM-5.4-BF16";
const GLM54_ROOT_REVISION: &str = "a546af7b525aac32187222e5fcff6a67ed960a08";
/// What the reference pins: the checkpoint's index, and the official modeling with all it imports for its arithmetic,
/// huggingface/transformers#52355 at one commit.
const GLM54_SOURCES: [(&str, &str); 8] = [
    ("index_sha256", "a5bf1d80e3bd13d0d3009512c8757010d05adf0cd8573247d2d38d59c5d49b15"),
    ("transformers_revision", "253bd4a79290501c0b8872347e2ce5a15a237566"),
    ("modeling_glm_loop_sha256", "2d5160fcabc47d26b7e97d932111cf12a40b8d9313cbbb87d2f096cf7063b413"),
    ("configuration_glm_loop_sha256", "fd5b9aae0e58d90fd347cfbc15c729f95091c8c93171c1cafdc3942b5aecc5b2"),
    ("masking_utils_sha256", "02b57054f1090f847466869d7e7d4d73b2a43ed7ac36c4d97dd4bc52ac70bce3"),
    ("modeling_rope_utils_sha256", "5b3fbc516d1448db9d8b4bc0539377e07729b4c9c2fd58a1a7dde2a54284bcca"),
    ("activations_sha256", "898ec4040e653ba829a6d7503b165b41355eca51eace036ac22c2e5e8f40e09b"),
    ("latent_attention_sha256", "55c08f929cd85a5f82eff2a0395d2fc87691eef2bccfe8a45e6585b1b4ebd4fb"),
];

fn glm54_reference_sources(provenance: &Value, manifest: &Value) -> bool {
    let source = &provenance["source_pin"];
    manifest["root_checkpoint"]["id"] == GLM54_ROOT
        && manifest["root_checkpoint"]["revision"] == GLM54_ROOT_REVISION
        && source["checkpoint"] == GLM54_ROOT && source["revision"] == GLM54_ROOT_REVISION
        && GLM54_SOURCES.iter().all(|(key, pin)| source[*key] == *pin)
        && ["cast_ledger_sha256", "reference_adapter_sha256", "golden_sha256", "layer_major_sha256",
            "shape_invariant_sha256", "checkpoint_reader_sha256", "fixed_geometry_sha256"]
            .iter().all(|key| source[*key].as_str().is_some_and(cuteafd_api::openai::probe::sha256_hex))
}

pub(crate) const MUSE_GLIMMER_ROOT: &str = "meta-models/Muse-Glimmer-1.5-30B";
const MUSE_GLIMMER_ROOT_REVISION: &str = "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa";
const MUSE_GLIMMER_SOURCES: [(&str, &str); 6] = [
    ("config_sha256", "31b40c168a3f00c9ad4c4c480733b3329a11223fdd50b95d286350b3098cb30e"),
    ("headers_sha256", "e4a52d85d4625c875acc95426d1b713955cf08271ed5df9af98e647b118ff482"),
    ("transformers_revision", "62d7ebd7de4938e072b7aaeb881593b79dc56835"),
    ("modeling_muse_glimmer_sha256", "e69eb21d6efd815a48499d4d0e4180afda2f443beb441a734d50efc2cf83f975"),
    ("configuration_muse_glimmer_sha256", "6b228da707b517685b21b01b2362096c5dbcad7ed4f0b404778e0fc936057eab"),
    ("masking_utils_sha256", "187f37d77576d3f9d2ce7ea702525fa59b588821e606a91837abb51f087b3f59"),
];

fn muse_glimmer_reference_sources(provenance: &Value, manifest: &Value) -> bool {
    let identity = &provenance["snapshot_identity"];
    let source = &provenance["source_pin"];
    let gates = &provenance["gates"];
    let forward = &provenance["official_forward"];
    manifest["root_checkpoint"]["id"] == MUSE_GLIMMER_ROOT
        && manifest["root_checkpoint"]["revision"] == MUSE_GLIMMER_ROOT_REVISION
        && manifest["checkpoint"] == MUSE_GLIMMER_ROOT && manifest["vocab"] == 202048
        && identity["config_sha256"] == source["config_sha256"]
        && identity["tokenizer_sha256"] == "c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d"
        && source["checkpoint"] == MUSE_GLIMMER_ROOT && source["revision"] == MUSE_GLIMMER_ROOT_REVISION
        && source["transformers"] == "5.18.0.dev0"
        && MUSE_GLIMMER_SOURCES.iter().all(|(key, pin)| source[*key] == *pin)
        && ["cast_ledger_sha256", "reference_lock_sha256", "reference_adapter_sha256",
            "golden_sha256", "layer_major_sha256", "shape_invariant_sha256"]
            .iter().all(|key| source[*key].as_str().is_some_and(cuteafd_api::openai::probe::sha256_hex))
        && gates["fixed_rows"] == 128 && gates["arithmetic"]["dtype"] == "float32"
        && gates["arithmetic"]["matmul_precision"] == "highest"
        && gates["arithmetic"]["torch_matmul_tf32"] == false && gates["arithmetic"]["cudnn_tf32"] == false
        && gates["official_forward"] == *forward && forward["passed"] == true
        && forward["layers"].as_array().is_some_and(|layers| layers.len() == 52)
        && forward["top1"].as_f64().is_some_and(|x| x.is_finite() && (0.99..=1.0).contains(&x))
        && forward["kl"].as_f64().is_some_and(|x| x.is_finite() && (0.0..=1e-4).contains(&x))
        && forward["relative_logit_l2"].as_f64().is_some_and(|x| x.is_finite() && (0.0..=0.01).contains(&x))
}

pub(crate) const LING33_ROOT: &str = "inclusionAI/Ling-3.3-flash";

fn ling33_reference_sources(provenance: &Value, manifest: &Value) -> bool {
    const REVISION: &str = "dc830a57e4d00d675978946b7a48f33115a6af6c";
    let source = &provenance["source_pin"];
    let definition = &provenance["reference_definition"];
    let upstream = &source["upstream"];
    manifest["root_checkpoint"]["id"] == LING33_ROOT
        && manifest["root_checkpoint"]["revision"] == REVISION
        && manifest["vocab"] == 157184
        && provenance["source_identity_provider"] == "families.ling33.golden"
        && source["checkpoint"] == LING33_ROOT && source["revision"] == REVISION
        && upstream["config.json"] == provenance["snapshot_identity"]["config_sha256"]
        && upstream["config.json"] == "07e5ab0eed549ee4bb9187ab0abb7e16e205b9ceb536d321abd2f97995095d11"
        && upstream["model.safetensors.index.json"] == "5b10da79a7bea529433bccc164672f62c4e92c66900ded3cbcba74ceb140a7ca"
        && upstream["modeling_bailing_moe_v3_3.py"] == "48b95205f01ce0e95516b6abfc31b387f2d5b99b2d506c8fc0a3f1a4fa10ffa2"
        && ["numerics_source_sha256", "common_sha256", "shape_invariant_sha256", "kda_math_sha256",
            "model_sha256", "vision_sha256", "sources_sha256", "golden_sha256", "layer_major_sha256",
            "ling33_model_sha256", "ling33_golden_sha256"]
            .iter().all(|key| source[*key].as_str().is_some_and(|s| s.len() == 64
                && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))))
        && definition["rounding_points"] == json!({"kda_conv_round": "f32", "kda_qk_round": "f32",
            "mla_gate_round": "f32", "rope_phase_round": "bf16"})
        && definition["bf16_rounding_points"] == json!(["rope_phase_round"])
        && ling_forward_passes(provenance)
}

fn ling_forward_passes(provenance: &Value) -> bool {
    let definition = &provenance["reference_definition"];
    let forward = &provenance["official_forward"];
    definition["tile_geometry"]["linear_rows"] == 128
        && definition["harness_commit"] == provenance["harness_commit"]
        && forward["passed"] == true
        && forward["limits"] == json!({"top1_min": 0.99, "kl_max": 0.0001, "relative_logit_l2_max": 0.01})
        && forward["top1"].as_f64().is_some_and(|x| x.is_finite() && (0.99..=1.0).contains(&x))
        && forward["kl"].as_f64().is_some_and(|x| x.is_finite() && (0.0..=1e-4).contains(&x))
        && forward["relative_logit_l2"].as_f64().is_some_and(|x| x.is_finite() && (0.0..=0.01).contains(&x))
}

/// LFM3's official full-sequence forward is a distinct reference contract,
/// not evidence of fixed-tile prefix invariance. Keep its exact source pins.
fn lfm3_official_full_qualification(qualification: &Value, manifest: &Value) -> Result<()> {
    let provenance = &qualification["reference_provenance"];
    let identity = &provenance["snapshot_identity"];
    let source = &provenance["source_pin"];
    let proof = &qualification["official_full"];
    let validation = &qualification["reference_validation"];
    let runtime = &provenance["runtime"];
    let hash = |v: &Value, n: usize| v.as_str().is_some_and(|s| s.len() == n
        && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)));
    let pins = [
        ("configuration_lfm3.py", "176cced35657aedfea7d7002221360582d1c05fcaca882c21508bc3a73b282e5"),
        ("modeling_lfm3.py", "e8cd5254ea99ce6bd731b57b10908c2e8b5010ce8315341f895a38484885eeab"),
        ("lfm3_conv.py", "80d4a985382a22774212759248a6b4c737bfbf9c2a47b3dd7f797dda748e4bb4"),
        ("config.json", "8c6ae8b8f6d88c87cfb98cf4b5e34e943d0ee07e24215c4121b3159a46e1399d"),
        ("chat_template.jinja", "f45005c50cd2a97329722bf3a2dee9f16c04cdf825a589b280fb7e99e6827818"),
        ("tokenizer_config.json", "bf028f813efc6137bc07ed045cafe71820df9a5e26a38e39954706ed1e30a457"),
        ("generation_config.json", "0095ba7158e938b1e2d3082d412f00d8be85e42cbbd7608b63866f7a081cf270"),
        ("special_tokens_map.json", "7946f864cbfb62a1b041bda937244210a1a87f4a6cab3a48b791131b2cd57f88"),
        ("tokenizer.json", "7e226e34bface23ccf6e495d157bf77186c1c30a7659880e1a8994db528c3701"),
        ("model.safetensors", "135922caef64e81e52af88ede8b7c3ddaa9d6da220a9737fb3065275dbfb4330"),
    ];
    ensure!(manifest["family"] == "lfm3"
        && manifest["checkpoint"] == "LiquidAI/LFM3-1.7B"
        && manifest["root_checkpoint"]["id"] == manifest["checkpoint"]
        && manifest["root_checkpoint"]["revision"] == "1da06bec6a819da10b54c67e5c90972b46d81871"
        && manifest["vocab"] == 128000 && hash(&manifest["set_sha256"], 64)
        && manifest["reference_execution"] == json!({"geometry":"official-full","tiling":false,"head":"full-length"})
        && qualification.get("prefix_qualification").is_none()
        && provenance["geometry"] == "official-full" && provenance["dtype"] == "bf16"
        && provenance["transformers"] == "5.25.0"
        && provenance["attention"] == "eager" && provenance["mtp"] == false && provenance["use_cache"] == false
        && identity["checkpoint"] == manifest["checkpoint"]
        && identity["snapshot_revision"] == manifest["root_checkpoint"]["revision"]
        && identity["config_sha256"] == source["config.json"] && identity["tokenizer_sha256"] == source["tokenizer.json"]
        && source.as_object().is_some_and(|m| m.len() == pins.len())
        && pins.iter().all(|(name, value)| source[*name] == *value)
        && proof["schema"] == "cuteafd.reference.official-full/1" && proof["family"] == manifest["family"]
        && proof["set_sha256"] == manifest["set_sha256"] && proof["snapshot_identity"] == *identity
        && proof["tiling"] == false && proof["head"] == "full-length"
        && proof["layers"] == 24 && proof["completed_layers"] == 24
        && validation["schema"] == "cuteafd.fidelity.reference-validation/1"
        && hash(&validation["golden_seal_sha256"], 64) && hash(&validation["full_seal_sha256"], 64)
        && runtime["schema"] == "cuteafd.fidelity.platform/1"
        && runtime["image"].as_str().is_some_and(|s| !s.is_empty())
        && runtime["compute_capability"].as_array().is_some_and(|v|
            v.len() == 2 && v.iter().all(|n| n.as_u64().is_some()))
        && runtime["tokenizers_hash_kind"] == "sha256 of canonical RECORD-verified installed file inventory"
        && runtime["dependency_install"].as_str().is_some_and(|s| !s.is_empty())
        && ["image_sha256","tokenizers_dist_sha256","tokenizers_native_sha256","tokenizers_record_sha256"]
            .iter().all(|k| hash(&runtime[*k], 64))
        && validation["scored_tokens"] == qualification["scored_tokens"]
        && qualification["scored_tokens"] == 32768
        && qualification["nll"].as_f64().zip(validation["nll"].as_f64())
            .is_some_and(|(a,b)| a.is_finite() && a >= 0.0 && (a-b).abs() <= 1e-8),
        "incomplete LFM3 official-full provenance");
    let files = manifest["files"].as_array().context("LFM3 official-full files")?;
    let windows = proof["windows"].as_object().context("LFM3 official-full window proof")?;
    let ids: Option<std::collections::BTreeSet<_>> =
        files.iter().map(|f| f["window"].as_str()).collect();
    ensure!(files.len() == 64 && windows.len() == files.len()
        && ids.is_some_and(|ids| ids.len() == files.len()
            && ids.iter().all(|id| windows.get(*id).is_some_and(|w|
                w["tokens"].as_u64().is_some_and(|n| n > 512) && hash(&w["tokens_sha256"], 64)))),
        "incomplete LFM3 official-full window coverage");
    Ok(())
}

fn is_ergo_reference(manifest: &Value) -> bool {
    manifest["family"] == "ergo" || manifest["checkpoint"] == ERGO_ROOT
        || manifest["root_checkpoint"]["id"] == ERGO_ROOT || manifest["config"] == ERGO_CONFIG
}

/// Admit the exact publication whose independent windows were qualified by
/// the native head-group and independent full-vocabulary head checks. The
/// pinned manifest binds the qualification, tokens and every tensor file.
fn ergo_independent_qualification(qualification: &Value, manifest: &Value) -> Result<()> {
    let proof = &qualification["independent_windows"];
    let validation = &qualification["reference_validation"];
    let provenance = &qualification["reference_provenance"];
    ensure!(manifest["family"] == "ergo" && manifest["checkpoint"] == ERGO_ROOT
        && manifest["root_checkpoint"] == json!({"id":ERGO_ROOT,"revision":"f47e685ec4b5095a0880e05cc514a4026859f9ed"})
        && manifest["config"] == ERGO_CONFIG && manifest["set_sha256"] == ERGO_SET_SHA256
        && manifest["qualification_sha256"] == ERGO_QUALIFICATION_SHA256
        && manifest["vocab"] == 262144 && manifest["reference_sha256"] == "4ce927e41bdbfa7ce06f082380ff666995f76c78f5c523e6c2efbc39684f3731"
        && qualification["kind"] == "reference" && qualification["schema"] == "cuteafd.fidelity.qualification/1"
        && qualification["engine_parity"] == false && qualification["geometry"] == "independent-windows"
        && qualification.get("prefix_qualification").is_none() && qualification.get("official_full").is_none()
        && qualification["scored_tokens"] == 32768 && qualification["scored_tokens_gen"] == 21695
        && validation["passed"] == true && validation["engine_parity"] == false
        && validation["set_sha256"] == ERGO_SET_SHA256 && validation["scored_tokens"] == 32768
        && validation["full_seal_sha256"] == "e9dfbd937b503b2de53afcebc5cdc35fd31704a88b808017b7e257eb298813b4"
        && validation["golden_seal_sha256"] == "031eddc530ff3939cab4c6c3035e7090a2ed561850f278019c11f46893b4a330",
        "invalid pinned Ergo reference identity or validation");
    ensure!(proof["schema"] == "cuteafd.ergo.independent-windows/1"
        && proof["completed_layers"] == 64 && proof["set_sha256"] == ERGO_SET_SHA256
        && proof["cross_shape_prefix_invariance"] == false && proof["cross_window_state_reuse"] == false
        && proof["native_full_length_head"] == true
        && proof["snapshot_identity"] == provenance["snapshot_identity"]
        && provenance["snapshot_identity"]["checkpoint"] == ERGO_ROOT
        && provenance["snapshot_identity"]["snapshot_revision"] == manifest["root_checkpoint"]["revision"]
        && proof["attention_qualification"]["cpu_smoke"] == false
        && proof["attention_qualification"]["capability"] == json!([12,1])
        && proof["attention_qualification"]["evidence"].as_array().is_some_and(|a| a.len() == 6)
        && proof["attention_qualification"]["source_pin"] == provenance["source_pin"]
        && proof["official_anchor"]["original_hidden_sha256"] == proof["official_anchor"]["actual_hidden_sha256"]
        && proof["official_anchor"]["recomputed_logits_sha256"] == proof["official_anchor"]["actual_logits_sha256"]
        && proof["official_anchor"]["head_rows"] == 512,
        "invalid Ergo independent-window qualification");
    let windows = proof["windows"].as_object().context("Ergo independent-window proof")?;
    let files = manifest["files"].as_array().context("Ergo tensor files")?;
    let ids: Option<std::collections::BTreeSet<_>> = files.iter().map(|f| f["window"].as_str()).collect();
    ensure!(files.len() == 64 && windows.len() == files.len()
        && ids.is_some_and(|ids| ids.len() == files.len() && ids.iter().all(|id| windows.contains_key(*id))),
        "incomplete Ergo independent-window coverage");
    Ok(())
}

pub(crate) const QWEN4_MOE_ROOT: &str = "Qwen/Qwen4-35B-A3B";
// Physical scoring provenance is immutable. The target root is equivalent
// only under the separately reviewed non-MTP byte-equivalence certificate.
const QWEN4_MOE_SCORING_SOURCE_REVISION: &str = "c06f0c19d9411aba77f8d5948f69ae825c7161cb";
const QWEN4_MOE_TARGET_ROOT_REVISION: &str = "c93e56b88723044caa5fb44d752795e41f7a0cc8";
// Fail closed until the actual, independently reviewed fresh proof is bound.
// This is the canonical certificate hash, NOT an HF publication revision.
const QWEN4_ROOT_EQUIVALENCE_SHA256: Option<&str> = Some("d67af92df15421f5be35568db0a43ed9302f62500f70d832525771f8450369cb");
const QWEN4_ROOT_EQUIVALENCE_FIELDS: &[&str] = &[
    "scoring_source_revision", "target_root_revision", "root_equivalence_sha256", "root_equivalence",
];

/// Dormant original BF16/F32 reference contract. No publication pin is
/// registered until a real, independently reviewed immutable package exists.
fn qwen4_moe_has_legacy_pilot(value: &Value) -> bool {
    match value {
        Value::Object(fields) => fields.contains_key("greedy_pilot_sha256")
            || fields.values().any(qwen4_moe_has_legacy_pilot),
        Value::Array(rows) => rows.iter().any(qwen4_moe_has_legacy_pilot),
        _ => false,
    }
}

const QWEN4_HOSTED_SCHEMA: &str = "cuteafd.qwen4_moe.hosted-own-text/1";
const QWEN4_HOSTED_CONTEXT_SCHEMA: &str = "cuteafd.qwen4_moe.hosted-own-text/2";
const QWEN4_HOSTED_NORMALIZED_SCHEMA: &str = "cuteafd.qwen4_moe.hosted-own-text/3";
const QWEN4_HOSTED_WIRE_FREE_SCHEMA: &str = "cuteafd.qwen4_moe.hosted-own-text/4";
pub(crate) const QWEN4_WIRE_FREE_DEVIATION_ID: &str = "hosted-wire-tool-free-ad/1";
const QWEN4_HOSTED_WIRE_FREE_FIELDS: &[&str] = &[
    "hosted_deviation_manifest_sha256", "hosted_recipe_identity_sha256",
];

fn qwen4_hosted_wire_free_schema(value: &Value) -> bool {
    value == QWEN4_HOSTED_WIRE_FREE_SCHEMA
}

const QWEN4_HOSTED_TRIM_FIELDS: &[&str] = &[
    "hosted_trim_rule", "hosted_trim_whitelist_sha256", "hosted_trim_bound",
];
const QWEN4_HOSTED_TRIM_RECEIPTS: &[&str] = &["hosted_trimmed_length_used_count"];
fn qwen4_hosted_context_schema(value: &Value) -> bool {
    matches!(value.as_str(), Some(QWEN4_HOSTED_CONTEXT_SCHEMA | QWEN4_HOSTED_NORMALIZED_SCHEMA))
}
const QWEN4_HOSTED_CONTEXT_FIELDS: &[&str] = &[
    "hosted_fixture_inventory_sha256", "hosted_fixture_adapter_sha256",
    "hosted_fixture_tool_policy", "hosted_context_turn_limit",
];
const QWEN4_HOSTED_CONTEXT_RECEIPTS: &[&str] = &[
    "hosted_context_used_count", "hosted_visible_used_count",
];
fn qwen4_hosted_schema(value: &Value) -> bool {
    value.as_str() == Some(QWEN4_HOSTED_SCHEMA) || qwen4_hosted_context_schema(value)
        || qwen4_hosted_wire_free_schema(value)
}

const QWEN4_HOSTED_FIELDS: &[&str] = &[
    "generation_identity_schema", "generation_route", "hosted_policy_sha256",
    "hosted_adapter_sha256", "hosted_reconstruction", "hosted_usage_matching", "hosted_model",
    "hosted_provider", "hosted_response_model", "hosted_revision", "hosted_precision",
];
const QWEN4_HOSTED_RECEIPTS: &[&str] = &[
    "hosted_policy_file_sha256", "hosted_receipts_sha256", "hosted_receipt_count", "hosted_used_count",
];

fn qwen4_hosted_generation_sources(source: &Value, gates: &Value) -> bool {
    let sha256 = |v: &Value| v.as_str().is_some_and(|s| s.len() == 64
        && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)));
    let wire_free = qwen4_hosted_wire_free_schema(&gates["generation_identity_schema"]);
    let context = qwen4_hosted_context_schema(&gates["generation_identity_schema"]);
    let normalized = gates["generation_identity_schema"] == QWEN4_HOSTED_NORMALIZED_SCHEMA;
    let wire_free_valid = if wire_free {
        QWEN4_HOSTED_WIRE_FREE_FIELDS.iter().all(|k| sha256(&gates[*k]) && source[*k] == gates[*k])
    } else {
        QWEN4_HOSTED_WIRE_FREE_FIELDS.iter().all(|k| source.get(*k).is_none() && gates.get(*k).is_none())
    };
    let trim_fields = QWEN4_HOSTED_TRIM_FIELDS.iter().chain(QWEN4_HOSTED_TRIM_RECEIPTS.iter());
    let trim_valid = if normalized || wire_free {
        trim_fields.clone().all(|k| source.get(*k).is_some() && source[*k] == gates[*k])
            && gates["hosted_trim_rule"] == "proved-native-trailing-ascii-layout-prefix"
            && gates["hosted_trim_whitelist_sha256"] == "899f8d91f6f0d4cc94d434ea46b94aa3d8e46ab4fb6e459bfbbec16236472772"
            && gates["hosted_trim_bound"] == "raw-provider-request-cap-only-nonempty-retained"
            && gates["hosted_trimmed_length_used_count"].as_u64()
                .zip(gates["hosted_visible_used_count"].as_u64()).is_some_and(|(t,v)| t <= v)
            && gates["hosted_used_count"] == gates["hosted_receipt_count"]
    } else {
        trim_fields.clone().all(|k| source.get(*k).is_none() && gates.get(*k).is_none())
    };
    let context_fields = QWEN4_HOSTED_CONTEXT_FIELDS.iter().chain(QWEN4_HOSTED_CONTEXT_RECEIPTS.iter());
    let context_valid = if wire_free {
        // Fixture hashes attest public in-prompt material, never execution.
        context_fields.clone().all(|k| source.get(*k).is_some() && source[*k] == gates[*k])
            && gates["generation_route"] == "openrouter-visible-text-native-local-render-wire-tool-free"
            && gates["hosted_usage_matching"] == "exact-wire-tool-free-visible-native-segments"
            && ["hosted_fixture_inventory_sha256", "hosted_fixture_adapter_sha256"].iter().all(|k| sha256(&gates[*k]))
            && gates["hosted_fixture_tool_policy"] == "none-wire-tool-free"
            && gates["hosted_context_turn_limit"].as_u64() == Some(0)
            && gates["hosted_context_used_count"].as_u64() == Some(0)
            && ["hosted_visible_used_count", "hosted_used_count", "hosted_receipt_count"]
                .iter().all(|k| gates[*k].as_u64() == Some(53))
    } else if context {
        context_fields.clone().all(|k| source.get(*k).is_some() && source[*k] == gates[*k])
            && (if normalized {
                gates["generation_route"] == "openrouter-visible-text-native-local-render-with-public-fixture-context-and-proved-trailing-whitespace-prefix"
                    && gates["hosted_usage_matching"] == "exact-visible-and-structured-public-fixture-context-with-proved-trailing-whitespace-prefix"
            } else {
                gates["generation_route"] == "openrouter-visible-text-native-local-render-with-public-fixture-context"
                    && gates["hosted_usage_matching"] == "exact-visible-and-structured-public-fixture-context-only"
            })
            && ["hosted_fixture_inventory_sha256", "hosted_fixture_adapter_sha256"].iter().all(|k| sha256(&gates[*k]))
            && gates["hosted_fixture_tool_policy"] == "read-file-list-dir-only-single-call"
            && gates["hosted_context_turn_limit"] == 1
            && gates["hosted_context_used_count"].as_u64().zip(gates["hosted_visible_used_count"].as_u64())
                .is_some_and(|(c, v)| v > 0 && c <= v && c.checked_add(v) == gates["hosted_used_count"].as_u64())
    } else {
        context_fields.clone().all(|k| source.get(*k).is_none() && gates.get(*k).is_none())
            && gates["generation_identity_schema"] == QWEN4_HOSTED_SCHEMA
            && gates["generation_route"] == "openrouter-visible-text-native-local-render"
            && matches!(gates["hosted_usage_matching"].as_str(),
                Some("exact-local-prompt-completion-visible-reasoning"
                    | "exact-local-prompt-completion-visible-reasoning-or-structural-length-reasoning-prefix"))
    };
    wire_free_valid && trim_valid && context_valid && QWEN4_HOSTED_FIELDS.iter().chain(QWEN4_HOSTED_RECEIPTS.iter())
        .all(|k| source.get(*k).is_some() && source[*k] == gates[*k])
        && gates["hosted_reconstruction"] == "local-visible-text-only"
        && gates["hosted_precision"] == "unknown" && gates["hosted_revision"] == "unknown"
        && ["hosted_policy_sha256", "hosted_adapter_sha256", "hosted_policy_file_sha256", "hosted_receipts_sha256"]
            .iter().all(|k| sha256(&gates[*k]))
        && ["hosted_model", "hosted_provider", "hosted_response_model"].iter()
            .all(|k| gates[*k].as_str().is_some_and(|v| !v.trim().is_empty()))
        && gates["hosted_receipt_count"].as_u64().is_some_and(|n| n > 0
            && gates["hosted_used_count"].as_u64().is_some_and(|u| u > 0 && u <= n))
        && !qwen4_moe_has_legacy_pilot(source) && !qwen4_moe_has_legacy_pilot(gates)
        && ["generation_identity_sha256", "generation_prompts_sha256", "generation_dtype",
            "generation_adapter_sha256", "native_text_adapter_sha256", "attention_q256_sha256",
            "attention_qtile", "attention_qtile_min_context"]
            .iter().all(|k| source.get(*k).is_none() && gates.get(*k).is_none())
}

fn qwen4_generation_panel_matches(source: &Value, panel: &Value) -> bool {
    let arm = &panel["generation_arm"];
    let wire_free = qwen4_hosted_wire_free_schema(&source["generation_identity_schema"]);
    if qwen4_hosted_schema(&source["generation_identity_schema"]) {
        panel["checkpoint"] == QWEN4_MOE_ROOT && arm["checkpoint"] == QWEN4_MOE_ROOT
            && panel["text_source_declaration"] == json!({
                "scored_checkpoint":QWEN4_MOE_ROOT, "text_checkpoint":QWEN4_MOE_ROOT,
                "source_kind":"official_api","relationship":"hosted_same_model_unverified_revision_precision",
                "evidence":{
                    "hosted_policy_sha256":arm["hosted_policy_sha256"],
                    "hosted_model":arm["hosted_model"],"hosted_provider":arm["hosted_provider"],
                    "hosted_response_model":arm["hosted_response_model"],
                    "hosted_usage_matching":arm["hosted_usage_matching"]}})
            && arm["text_source"] == "api" && arm["endpoint"] == "https://openrouter.ai/api/v1/chat/completions"
            && arm["model_id"] == arm["hosted_model"] && arm["wire_order"] == "request"
            && QWEN4_HOSTED_FIELDS.iter().all(|k| source.get(*k).is_some() && source[*k] == arm[*k])
            && (if wire_free {
                QWEN4_HOSTED_WIRE_FREE_FIELDS.iter().all(|k| qwen4_sha256(&source[*k]) && source[*k] == arm[*k])
                    && QWEN4_HOSTED_RECEIPTS.iter().all(|k| arm.get(*k).is_none())
                    && ["tools","tool_choice","response_format","tool_calls"].iter().all(|k| arm.get(*k).is_none())
            } else {
                QWEN4_HOSTED_WIRE_FREE_FIELDS.iter().all(|k| source.get(*k).is_none() && arm.get(*k).is_none())
            })
            && (if qwen4_hosted_context_schema(&source["generation_identity_schema"]) || wire_free {
                QWEN4_HOSTED_CONTEXT_FIELDS.iter().all(|k| source.get(*k).is_some() && source[*k] == arm[*k])
            } else {
                QWEN4_HOSTED_CONTEXT_FIELDS.iter().all(|k| arm.get(*k).is_none())
            })
            && QWEN4_HOSTED_CONTEXT_RECEIPTS.iter().all(|k| arm.get(*k).is_none())
            && (if source["generation_identity_schema"] == QWEN4_HOSTED_NORMALIZED_SCHEMA || wire_free {
                QWEN4_HOSTED_TRIM_FIELDS.iter().all(|k| source.get(*k).is_some() && source[*k] == arm[*k])
            } else {
                QWEN4_HOSTED_TRIM_FIELDS.iter().all(|k| arm.get(*k).is_none())
            })
            && QWEN4_HOSTED_TRIM_RECEIPTS.iter().all(|k| arm.get(*k).is_none())
            && ["generation_identity_sha256", "dtype", "device", "source_pin", "do_sample",
                "in_request_cache", "attention_q256_sha256", "attention_qtile", "attention_qtile_min_context"]
                .iter().all(|k| arm.get(*k).is_none())
    } else {
        !qwen4_hosted_schema(&arm["generation_identity_schema"])
            && !QWEN4_HOSTED_CONTEXT_FIELDS.iter().chain(QWEN4_HOSTED_CONTEXT_RECEIPTS.iter()).any(|k| arm.get(*k).is_some())
            && !QWEN4_HOSTED_TRIM_FIELDS.iter().chain(QWEN4_HOSTED_TRIM_RECEIPTS.iter()).any(|k| arm.get(*k).is_some())
            && !QWEN4_HOSTED_WIRE_FREE_FIELDS.iter().any(|k| source.get(*k).is_some() || arm.get(*k).is_some())
            && !QWEN4_HOSTED_FIELDS.iter().skip(2).any(|k| arm.get(*k).is_some())
            && !QWEN4_HOSTED_RECEIPTS.iter().any(|k| arm.get(*k).is_some())
            && arm["text_source"] != "api"
    }
}

// The wire-free recipe uses only closed ASCII strings, integers and arrays.
// Python canonical() sorts keys recursively and uses ASCII escapes; validate
// the shape/types first, then sort explicitly (serde_json preserve_order).
fn qwen4_recipe_digest(value: &Value) -> Option<String> {
    let mut sorted = value.clone();
    sorted.sort_all_objects();
    serde_json::to_vec(&sorted).ok().map(|bytes| digest(&bytes))
}

fn qwen4_wire_free_public_deviation(source: &Value) -> Value {
    json!({
        "id":QWEN4_WIRE_FREE_DEVIATION_ID,
        "deviation_manifest_sha256":source["hosted_deviation_manifest_sha256"],
        "recipe_identity_sha256":source["hosted_recipe_identity_sha256"],
        "cross_family_incomparable_blocks":["A","D"]
    })
}

// Frozen canonical recipe_identity("v2") from scripts/bench/fidelity-set.py.
// A standard-id hosted panel cannot borrow the new recipe's hash.
const QWEN4_STANDARD_V2_RECIPE_SHA256: &str = "8bf52f1d7dad587e758bbdf5a021ab2704bb7e5251e4e49dc611c94c059c4d88";

fn qwen4_hosted_recipe_matches(source: &Value, panel: &Value) -> bool {
    let recipe = &panel["recipe"];
    let version = &recipe["version"];
    let version_string = panel["version"].as_str().unwrap_or_default();
    if !qwen4_hosted_wire_free_schema(&source["generation_identity_schema"]) {
        return version["id"] == "own-text-v2" && !version_string.contains("hosted-wire-tool-free-ad-1")
            && (!qwen4_hosted_schema(&source["generation_identity_schema"])
                || version["sha256"] == QWEN4_STANDARD_V2_RECIPE_SHA256)
            && recipe.get("deviation_manifest").is_none()
            && version.get("deviation_manifest_sha256").is_none();
    }
    let deviation = &recipe["deviation_manifest"];
    let expected_rules = json!({
        "id":QWEN4_WIRE_FREE_DEVIATION_ID,"max_turns_per_window":1,
        "wire_tool_policy":"none-wire-tool-free","scored_end":"last-512-native-positions",
        "trailing_context":"standard-v2-exact-context","json_validity":"provenance-only",
        "deviation_manifest_sha256":source["hosted_deviation_manifest_sha256"]
    });
    let mut expected_version = expected_rules.clone();
    expected_version["sha256"] = source["hosted_recipe_identity_sha256"].clone();
    if !version_string.ends_with("-hosted-wire-tool-free-ad-1") || version != &expected_version
        || qwen4_recipe_digest(&expected_rules).as_deref() != version["sha256"].as_str()
        || !qwen4_exact_keys(deviation, &["schema","id","fixture_inventory_sha256","fixture_adapter_sha256",
            "native_tokenizer_sha256","cases"])
        || deviation["schema"] != "cuteafd.qwen4_moe.hosted-wire-tool-free-deviation/1"
        || deviation["id"] != QWEN4_WIRE_FREE_DEVIATION_ID
        || deviation["fixture_inventory_sha256"] != source["hosted_fixture_inventory_sha256"]
        || deviation["fixture_adapter_sha256"] != source["hosted_fixture_adapter_sha256"]
        || deviation["native_tokenizer_sha256"] != panel["tokenizer_sha256"]
        || !["fixture_inventory_sha256","fixture_adapter_sha256","native_tokenizer_sha256"]
            .iter().all(|key| qwen4_sha256(&deviation[*key]))
    {
        return false;
    }
    let Some(cases) = deviation["cases"].as_array() else { return false; };
    let Some(windows) = panel["windows"].as_array() else { return false; };
    let ids = [('a',26),('b',12),('d',6),('e',9)].into_iter()
        .flat_map(|(block,count)| (0..count).map(move |i| format!("{block}{i:02}")));
    cases.len() == 53 && cases.iter().zip(ids).all(|(case,id)| {
        qwen4_exact_keys(case, &["id","body_sha256","ordered_request_sha256","native_prompt_ids_sha256",
            "native_prompt_tokens","bucket"])
            && case["id"] == id
            && ["body_sha256","ordered_request_sha256","native_prompt_ids_sha256"].iter().all(|key| qwen4_sha256(&case[*key]))
            && case["native_prompt_tokens"].as_u64().is_some_and(|n| (1..=16384).contains(&n))
            && matches!(case["bucket"].as_str(), Some("0-2K" | "2-8K" | "8-16K"))
            && windows.iter().any(|w| w["id"] == id && w["bucket"] == case["bucket"])
    })
        && qwen4_recipe_digest(deviation).as_deref() == source["hosted_deviation_manifest_sha256"].as_str()
}

fn qwen4_moe_generation_identity_sources(source: &Value, gates: &Value) -> bool {
    if qwen4_hosted_schema(&gates["generation_identity_schema"]) {
        return qwen4_hosted_generation_sources(source, gates);
    }
    if QWEN4_HOSTED_FIELDS.iter().skip(2).chain(QWEN4_HOSTED_RECEIPTS.iter())
        .chain(QWEN4_HOSTED_CONTEXT_FIELDS.iter()).chain(QWEN4_HOSTED_CONTEXT_RECEIPTS.iter())
        .chain(QWEN4_HOSTED_TRIM_FIELDS.iter()).chain(QWEN4_HOSTED_TRIM_RECEIPTS.iter())
        .chain(QWEN4_HOSTED_WIRE_FREE_FIELDS.iter())
        .any(|k| source.get(*k).is_some() || gates.get(*k).is_some()) {
        return false;
    }
    let sha256 = |v: &Value| v.as_str().is_some_and(|s| s.len() == 64
        && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)));
    let q256_fields = ["attention_q256_sha256", "attention_qtile", "attention_qtile_min_context"];
    ["generation_identity_sha256", "generation_prompts_sha256"].iter().all(|key| {
        sha256(&source[*key]) && sha256(&gates[*key]) && source[*key] == gates[*key]
    })
        && source["generation_identity_schema"] == gates["generation_identity_schema"]
        && source["generation_dtype"] == gates["generation_dtype"]
        && source["generation_route"] == gates["generation_route"]
        && !qwen4_moe_has_legacy_pilot(source)
        && !qwen4_moe_has_legacy_pilot(gates)
        && match gates["generation_identity_schema"].as_str() {
            Some("cuteafd.qwen4_moe.generation-identity/1") =>
                q256_fields.iter().all(|k| source.get(*k).is_none() && gates.get(*k).is_none())
                && match gates["generation_dtype"].as_str() {
                    Some("bfloat16") => gates["generation_route"] == "vendor-eager-native-bf16-resident-text-lazy-ple",
                    Some("float32") => gates["generation_route"] == "vendor-eager-ordered-f32-lazy-text",
                    _ => false,
                },
            Some("cuteafd.qwen4_moe.generation-identity/2") =>
                gates["generation_dtype"] == "bfloat16"
                && gates["generation_route"] == "vendor-eager-native-bf16-resident-text-lazy-ple-q256-v1"
                && q256_fields.iter().all(|k| source[*k] == gates[*k])
                && sha256(&gates["attention_q256_sha256"])
                && gates["attention_qtile"].as_u64() == Some(256)
                && gates["attention_qtile_min_context"].as_u64() == Some(4096),
            _ => false,
        }
}

fn qwen4_equivalence_metadata_present(value: &Value) -> bool {
    QWEN4_ROOT_EQUIVALENCE_FIELDS.iter().any(|key| value.get(*key).is_some())
}

fn qwen4_equivalence_claim(qualification: &Value, manifest: &Value) -> bool {
    qwen4_equivalence_metadata_present(qualification) || qwen4_equivalence_metadata_present(manifest)
        || qwen4_equivalence_metadata_present(&qualification["reference_provenance"])
        || qwen4_equivalence_metadata_present(&qualification["reference_provenance"]["source_pin"])
        || qwen4_equivalence_metadata_present(&qualification["reference_provenance"]["gates"])
}

fn qwen4_target_root_matches(qualification: &Value, manifest: &Value, expected: Option<&str>) -> bool {
    let revision = &manifest["root_checkpoint"]["revision"];
    // The original raw reference remains readable as historical metadata;
    // new packaging is c93-only. A c06 target must not claim equivalence.
    if revision == QWEN4_MOE_SCORING_SOURCE_REVISION {
        return !qwen4_equivalence_claim(qualification,manifest);
    }
    let Some(expected) = expected else { return false; };
    if revision != QWEN4_MOE_TARGET_ROOT_REVISION || manifest.get("root_equivalence").is_some()
        || [qualification,manifest].iter().any(|v| v["scoring_source_revision"] != QWEN4_MOE_SCORING_SOURCE_REVISION
            || v["target_root_revision"] != QWEN4_MOE_TARGET_ROOT_REVISION
            || v["root_equivalence_sha256"] != expected)
    {
        return false;
    }
    let provenance = &qualification["reference_provenance"];
    let identity = &provenance["snapshot_identity"];
    let source = &provenance["source_pin"];
    let proof = &qualification["native_f32_qualification"];
    let cert = &qualification["root_equivalence"];
    // Closed ASCII metadata only. The actual reviewed canonical digest is the
    // trust anchor; a self-declared passing certificate is insufficient.
    qwen4_exact_keys(cert, &[
        "schema","checkpoint","scoring_source_revision","target_root_revision","scorer_source_commit",
        "arithmetic_path_sha256","scoring_source_pin_sha256","scoring_lfs_lock_sha256",
        "config_sha256","tokenizer_sha256","tokenizer_files","tensor_index_sha256",
        "scoring_headers_sha256","target_headers_sha256","scoring_lfs_inventory_sha256",
        "target_lfs_inventory_sha256","read_set_sha256","evidence_manifest_sha256","changed_mtp_names_sha256",
        "counts","passed"
    ])
        && !qwen4_equivalence_metadata_present(provenance) && !qwen4_equivalence_metadata_present(source)
        && !qwen4_equivalence_metadata_present(&provenance["gates"])
        && cert["schema"] == "cuteafd.qwen4_moe.non-mtp-equivalence/1"
        && cert["checkpoint"] == QWEN4_MOE_ROOT && manifest["root_checkpoint"]["id"] == QWEN4_MOE_ROOT
        && cert["scoring_source_revision"] == QWEN4_MOE_SCORING_SOURCE_REVISION && source["revision"] == QWEN4_MOE_SCORING_SOURCE_REVISION
        && identity["snapshot_revision"] == QWEN4_MOE_SCORING_SOURCE_REVISION
        && cert["target_root_revision"] == QWEN4_MOE_TARGET_ROOT_REVISION
        && cert["scorer_source_commit"] == "87e808c09d1a82525981555b92eba2595dc58d82"
        && cert["scorer_source_commit"] == provenance["harness_commit"]
        && cert["arithmetic_path_sha256"] == "81f0c8459819a3bd2a14817a7afdbd85697c197826725197235b17569f00e066"
        && cert["arithmetic_path_sha256"] == source["arithmetic_path_sha256"]
        && cert["scoring_source_pin_sha256"] == proof["longest_window_fit"]["source_pin_sha256"]
        && cert["scoring_source_pin_sha256"] == proof["same_length_replay"]["source_pin_sha256"]
        && cert["scoring_lfs_lock_sha256"] == "50244a27bbac855e7a335b5c2d088cfdd3de0f67359df74c83127b93cc02cc02"
        && cert["scoring_lfs_lock_sha256"] == source["lfs_lock_sha256"]
        && cert["config_sha256"] == source["config_sha256"] && cert["config_sha256"] == identity["config_sha256"]
        && cert["tokenizer_sha256"] == identity["tokenizer_sha256"] && cert["tokenizer_files"] == identity["tokenizer_files"]
        && cert["tensor_index_sha256"] == "0e83dee470bca51ebfd44394ac57cd7136e3ce497660af7c47c171348242e947"
        && cert["scoring_headers_sha256"] == source["headers_sha256"]
        && cert["target_headers_sha256"] == cert["scoring_headers_sha256"]
        && cert["scoring_lfs_inventory_sha256"] == source["payload_inventory_sha256"]
        && cert["target_lfs_inventory_sha256"] == "075acef89cee79f630e43fbce88f036a809d3a46eb81627c244e7dbc2cdb62ec"
        && cert["read_set_sha256"] == "39f5fcf522ee9134948fd94e6d7ef7a967b0028adc7db248fd33342aea44ef0b"
        && cert["changed_mtp_names_sha256"] == "20c1434311dfe591366e00420920a9ff59a5f99be2d2e897796f5a583b902b34"
        && ["arithmetic_path_sha256","scoring_source_pin_sha256","scoring_lfs_lock_sha256","config_sha256",
            "tokenizer_sha256","scoring_headers_sha256","target_headers_sha256","scoring_lfs_inventory_sha256",
            "target_lfs_inventory_sha256","read_set_sha256","evidence_manifest_sha256","changed_mtp_names_sha256"]
            .iter().all(|key| qwen4_sha256(&cert[*key]))
        && cert["counts"] == json!({"total_tensors":1466,"non_mtp_tensors":1435,"checked_changed_shard_non_mtp":1207,
            "identical_blob_non_mtp":228,"scorer_read_tensors":1102,"excluded_mtp_tensors":31,"changed_mtp_tensors":31})
        && cert["passed"] == true
        && qwen4_recipe_digest(cert).as_deref() == Some(expected)
}

fn qwen4_moe_reference_sources(provenance: &Value, manifest: &Value, qualification: &Value,
                               expected_equivalence: Option<&str>) -> bool {
    let source = &provenance["source_pin"];
    let identity = &provenance["snapshot_identity"];
    let gates = &provenance["gates"];
    let sha256 = |v: &Value| v.as_str().is_some_and(|s| s.len() == 64
        && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)));
    !qwen4_moe_has_legacy_pilot(provenance)
        && !qwen4_moe_has_legacy_pilot(qualification)
        && !qwen4_moe_has_legacy_pilot(manifest)
        && manifest["family"] == "qwen4_moe" && manifest["checkpoint"] == QWEN4_MOE_ROOT
        && manifest["text_checkpoint"] == QWEN4_MOE_ROOT
        && manifest["root_checkpoint"]["id"] == QWEN4_MOE_ROOT
        && qwen4_target_root_matches(qualification,manifest,expected_equivalence)
        && manifest["vocab"] == 248320
        && identity["checkpoint"] == QWEN4_MOE_ROOT
        && identity["snapshot_revision"] == QWEN4_MOE_SCORING_SOURCE_REVISION
        && identity["config_sha256"] == "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba"
        && identity["tokenizer_sha256"] == "6f83268fdc3ada3a0d708a1a9547e803aa75ce1c35b1c4736a49f6078f2cf927"
        && identity["tokenizer_kind"] == "checkpoint_python"
        && identity["tokenizer_files"] == json!({
            "encoding_qwen4.py":"65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7",
            "tokenization_qwen4.py":"ce4252e2cbc736892abbb28b20270c3aa72246c42699367d926de1128e6eaa18",
            "tokenizer_config.json":"905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15",
            "tiktoken.model":"0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315"})
        && source["checkpoint"] == QWEN4_MOE_ROOT && source["revision"] == QWEN4_MOE_SCORING_SOURCE_REVISION
        && source["config_sha256"] == identity["config_sha256"]
        && source["headers_sha256"] == "57f173b1d8b84152dc203e0c9b86f095f777a1777fec0c786e1138d1dcba8fbf"
        && source["transformers"] == "5.26.0" && provenance["transformers"] == "5.26.0"
        && source["transformers_revision"] == "29794f6f32e02c53c7ef47e0435fe51e5dd569cb"
        && source["modeling_qwen4_moe_sha256"] == "c9631783e2a1ed9719a325a7a681f19b4e53b3763eaf943bc18d40e5ee0ed164"
        && source["configuration_qwen4_moe_sha256"] == "5d714f2a1eed524da9b0d74daf425641733fb5028efb2868760b60660fd7334a"
        && source["masking_utils_sha256"] == "3166bf68728cd98ef3325eb341bda7e62d1c5d48b99ef64b63b38f4a456c982d"
        && source["legacy_context_sha256"] == QWEN4_LEGACY_CONTEXT_SHA256
        && ["lfs_lock_sha256","runtime_lock_sha256","payload_inventory_sha256","payload_receipt_sha256",
            "arithmetic_path_sha256","evidence_manifest_sha256",
            "qualification_source_sha256","masking_utils_sha256","reference_adapter_sha256","layer_major_sha256",
            "golden_sha256","sources_sha256","shape_invariant_sha256","cast_ledger_sha256"]
            .iter().all(|key| sha256(&source[*key]))
        && provenance["source_identity_provider"] == "families.qwen4_moe.qualification"
        && provenance["reference_precision"] == "BF16 checkpoint (F32 computation)"
        && provenance["root_arithmetic"]["checkpoint_dtype"] == "bfloat16"
        && provenance["root_arithmetic"]["compute_dtype"] == "float32"
        && provenance["root_arithmetic"]["geometry"] == QWEN4_NATIVE_GEOMETRY
        && provenance["root_arithmetic"]["expert_arithmetic"] == "native_f32_index_add"
        && provenance["root_arithmetic"]["ple_arithmetic"] == "exact_bf16_to_f32"
        && provenance["runtime"]["schema"] == "cuteafd.fidelity.platform/1"
        && ["image_sha256","tokenizers_dist_sha256","tokenizers_native_sha256","tokenizers_record_sha256"]
            .iter().all(|key| sha256(&provenance["runtime"][*key]))
        && provenance["runtime"]["tokenizers_hash_kind"] == "sha256 of canonical RECORD-verified installed file inventory"
        && ["image", "dependency_install"].iter().all(|key| provenance["runtime"][*key].as_str().is_some_and(|s| !s.is_empty()))
        && provenance["runtime"]["compute_capability"] == json!([12, 1])
        && provenance["runtime"]["compute_capability"] == provenance["platform"]["capability"]
        && gates["probe_compute_capability"] == provenance["runtime"]["compute_capability"]
        && gates["payload_verified"] == true && gates["payload_shards"] == 33
        && qwen4_hosted_schema(&source["generation_identity_schema"])
        && source["hosted_model"] == "qwen/qwen4-35b-a3b"
        && source["hosted_response_model"] == "qwen/qwen4-35b-a3b"
        && source["hosted_provider"] == "Alibaba"
        && qwen4_moe_generation_identity_sources(source, gates)
        && source.get("legacy_reference_sha256").is_none()
        && source.get("sparse_receipt_sha256").is_none() && source.get("cast_trace_sha256").is_none()
        && provenance.get("official_forward").is_none() && gates.get("official_forward").is_none()
        && gates.get("fixed_rows").is_none() && gates.get("sparse_qsa").is_none() && gates.get("cast_trace").is_none()
        && gates["arithmetic"] == json!({"dtype":"float32","matmul_precision":"highest","torch_matmul_tf32":false,
            "cudnn_tf32":false,"deterministic_algorithms":true,"cudnn_deterministic":true,
            "cudnn_benchmark":false,"cublas_workspace_config":":4096:8"})
}

const QWEN4_NATIVE_GEOMETRY: &str = "qwen4-native-f32-v1";
const QWEN4_NATIVE_SCHEMA: &str = "cuteafd.qwen4_moe.native-f32-qualification/1";
const QWEN4_METRIC_SPEC: &str = "f64-sequential-row-vocab-max-logsumexp-v1";
const QWEN4_VOCAB: u64 = 248320;
const QWEN4_WINDOW_BYTES: u64 = 512 * QWEN4_VOCAB * 4;

const QWEN4_ARCHIVE_SEAL: &str = "57890db6caff9168724e8bd0facea4f97f34646284cddd99244d716f9521c94b";
const QWEN4_ARCHIVE_DESCRIPTOR: &str = "810edf5bf6fe8506776cb3602389fd92782e6b2acd9219382d8eb71103b29ff5";
// Same manifest pin as python/reference/families/qwen4_moe/legacy.py.
const QWEN4_LEGACY_CONTEXT_SHA256: &str = "f979d07664b81ce5b6c54b060d444ca2c46341998366702d4958a6420da8141b";
const QWEN4_CANARY_TOKENS: &str = "2a343dd38f36f6b974ecf8a68b54d2ec3c2f92f12fc42c8642cce9fff7889541";
const QWEN4_CANARY_HIDDEN: &str = "8162ab3de2ef2f28d30a47b2c1b9240201209139c08672bf87ae804f0ddc844a";
const QWEN4_CANARY_LOGITS: &str = "74ef876c17f2741673d2947746a0034737bfc4c33557c72037af14da6a653a9a";
const QWEN4_NATIVE_PROOF_KEYS: &[&str] = &[
    "schema", "family", "checkpoint", "set_sha256", "snapshot_identity",
    "arithmetic_path_sha256", "cast_ledger_sha256", "completed_layers",
    "metric_spec", "limits", "same_length_replay", "cross_length_agreement",
    "native_sparse_qsa", "cast_trace", "longest_window_fit", "windows", "passed",
];
const GEOMETRY_PROOF_KEYS: &[&str] = &[
    "native_f32_qualification", "prefix_qualification", "official_full",
    "independent_windows", "fixed_rows", "official_forward",
];

fn qwen4_sha256(value: &Value) -> bool {
    value.as_str().is_some_and(|s| s.len() == 64
        && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)))
}

fn qwen4_exact_keys(value: &Value, keys: &[&str]) -> bool {
    value.as_object().is_some_and(|object| object.len() == keys.len()
        && keys.iter().all(|key| object.contains_key(*key)))
}

fn exclusive_geometry_proof(qualification: &Value, expected: &str) -> bool {
    GEOMETRY_PROOF_KEYS.iter().all(|&key| key == expected || qualification.get(key).is_none())
}

fn geometry_if_present(qualification: &Value, manifest: &Value, expected: &str) -> bool {
    [qualification, &qualification["reference_provenance"], &manifest["reference_execution"]]
        .iter().all(|value| value.get("geometry").is_none_or(|g| g == expected))
}

fn qwen4_native_claim(qualification: &Value, manifest: &Value) -> bool {
    [QWEN4_MOE_ROOT, "Qwen/Qwen4-35B-A3B-FP8"].iter().any(|m|
        manifest["checkpoint"] == *m || manifest["root_checkpoint"]["id"] == *m
        || manifest["text_checkpoint"] == *m)
        || manifest["family"] == "qwen4_moe"
        || qualification.get("native_f32_qualification").is_some()
        || manifest.get("native_f32_qualification").is_some()
        || qualification["reference_provenance"].get("native_f32_qualification").is_some()
        || qualification["reference_provenance"]["gates"].get("native_f32_qualification").is_some()
        || qualification["reference_provenance"]["root_arithmetic"]["geometry"] == QWEN4_NATIVE_GEOMETRY
        || qualification["geometry"] == QWEN4_NATIVE_GEOMETRY
        || qualification["reference_provenance"]["geometry"] == QWEN4_NATIVE_GEOMETRY
        || manifest["reference_execution"]["geometry"] == QWEN4_NATIVE_GEOMETRY
}

fn qwen4_native_same_length(proof: &Value) -> bool {
    proof["schema"] == "cuteafd.qwen4_moe.native-same-length/1"
        && proof["passed"] == true && proof["finite"] == true
        && proof["input_length"] == 512 && proof["head_rows"] == 512
        && proof["rows"] == 511 && proof["vocab"] == QWEN4_VOCAB
        && proof["tokens_sha256"] == QWEN4_CANARY_TOKENS
        && proof["hidden_sha256"] == QWEN4_CANARY_HIDDEN
        && proof["logits_sha256"] == QWEN4_CANARY_LOGITS
        && proof["argmax_disagreements"] == 0
        && ["kl", "relative_logit_l2"].iter().all(|key|
            proof[*key].as_f64().is_some_and(|v| v == 0. && !v.is_sign_negative()))
        && proof["layer_hidden_sha256"].as_array().is_some_and(|hashes|
            hashes.len() == 40 && hashes.iter().all(qwen4_sha256)
                && hashes.last().is_some_and(|h| h == &proof["hidden_sha256"]))
}

/// The bounded comparison is against one designated, archived pair, not a search
/// for a passing pair. The Python raw verifier reopens *all* its F32 bytes.
fn qwen4_native_cross_length(proof: &Value) -> bool {
    let bounded = |value: &Value, max: f64| value.as_f64().is_some_and(|v|
        v.is_finite() && v >= 0. && !v.is_sign_negative() && v <= max);
    proof["schema"] == "cuteafd.qwen4_moe.native-cross-length/1"
        && proof["passed"] == true && proof["finite"] == true
        && proof["lengths"] == json!([576,640]) && proof["score_from"] == 64
        && proof["rows"] == 512 && proof["extended_rows"] == 576 && proof["vocab"] == QWEN4_VOCAB
        && proof["archive_seal_sha256"] == QWEN4_ARCHIVE_SEAL
        && proof["descriptor_sha256"] == QWEN4_ARCHIVE_DESCRIPTOR
        && proof["tokens_sha256"] == json!([
            "b3043f0fe5d6d4a45b3991c853a3148e538fcd55a6f7edea598e4e5ae8efe613",
            "63e1893c7fa45a4c2810755d791b96f7ba7d4eb87eb7fe88bb8edfe457758ed6"])
        && proof["logits_sha256"] == json!([
            "e240792885c09e517351a28e24536038a38b2e6122c8d6223adb35059c86b994",
            "55704d740c3493ec9cda34638779d6c3dd7aab5f1058f3543dca3c8f17004a3d"])
        && proof["different_rows"] == 512 && proof["different_words"] == 124409082
        && proof["metric_spec"] == QWEN4_METRIC_SPEC && proof["argmax_disagreements"] == 0
        && bounded(&proof["kl"], 1e-6) && bounded(&proof["relative_logit_l2"], 1e-4)
        && proof["raw_min_kl"].as_f64().zip(proof["kl"].as_f64())
            .is_some_and(|(v, kl)| v.is_finite() && v >= -1e-12 && v <= kl)
}

fn qwen4_native_relative_path(value: &Value) -> Option<&str> {
    let path = value.as_str()?;
    // The public proof contains relative names only; the raw verifier checks
    // that each one actually names a sealed regular in-root file.
    (!path.contains('\\') && path.split('/').all(|s| component(s))).then_some(path)
}

fn qwen4_native_raw_descriptor(value: &Value, shape: &[u64], dtype: &str,
                                paths: &mut std::collections::BTreeSet<String>) -> bool {
    let width = match dtype { "<f4" | "<i4" => 4u64, "<f8" => 8u64, _ => return false };
    let bytes = shape.iter().try_fold(width, |n, &x| n.checked_mul(x));
    qwen4_exact_keys(value, &["path", "shape", "dtype", "bytes", "sha256"])
        && value["shape"] == json!(shape) && value["dtype"] == dtype
        && bytes.is_some() && value["bytes"].as_u64() == bytes && qwen4_sha256(&value["sha256"])
        && qwen4_native_relative_path(&value["path"]).is_some_and(|path| paths.insert(path.to_owned()))
}

fn qwen4_native_fit(proof: &Value, windows: &serde_json::Map<String, Value>,
                   paths: &mut std::collections::BTreeSet<String>) -> Result<()> {
    let fit = &proof["longest_window_fit"];
    let fit_id = fit["window_id"].as_str().context("missing native fit window id")?;
    let window = windows.get(fit_id).context("native fit window absent from panel")?;
    let length = fit["input_length"].as_u64().context("missing native fit extent")?;
    ensure!((2052..=16384).contains(&length) && length == window["input_length"]
        && fit["schema"] == "cuteafd.qwen4_moe.native-fit/1" && fit["passed"] == true
        && fit["set_sha256"] == proof["set_sha256"]
        && fit["arithmetic_path_sha256"] == proof["arithmetic_path_sha256"]
        && fit["tokens_sha256"] == window["tokens_sha256"]
        && fit["logits_sha256"] == window["logits_sha256"] && fit["completed_layers"] == 40,
        "native fit identity or geometry differs");
    ensure!(qwen4_sha256(&fit["source_pin_sha256"])
        && qwen4_exact_keys(&fit["artifacts"], &["window_meta","tokens","cast","sparse","cast_observations"])
        && fit["artifacts"].as_object().is_some_and(|files| files.values().all(qwen4_sha256)),
        "native fit source pin or immutable artifact evidence missing");
    // Use the earliest actual ordinal for the maximum-length window, recording
    // every tie in frozen order rather than picking a more convenient window.
    let mut ties: Vec<_> = windows.iter().collect();
    ensure!(ties.iter().all(|(_, row)| row["input_length"].as_u64().is_some_and(|n| n <= length)),
        "native fit omitted longer panel window");
    ties.retain(|(_, row)| row["input_length"] == length);
    ties.sort_by_key(|(_, row)| row["ordinal"].as_u64());
    let tie_ids: Vec<_> = ties.iter().map(|(id, _)| id.as_str()).collect();
    ensure!(tie_ids.first().copied() == Some(fit_id) && fit["tie_ids"] == json!(tie_ids),
        "native fit did not select first frozen longest window");
    let seconds = fit["seconds"].as_f64().context("missing native fit elapsed time")?;
    let rates = fit["seconds_per_input_token"].as_f64().zip(fit["input_tokens_per_second"].as_f64());
    ensure!(seconds.is_finite() && seconds > 0. && rates.is_some_and(|(s, t)|
        s.is_finite() && t.is_finite() && s > 0. && t > 0.
            && (s / (seconds / length as f64) - 1.).abs() <= 1e-9
            && (t / (length as f64 / seconds) - 1.).abs() <= 1e-9),
        "native fit rate/elapsed metadata differs");
    let resources = &fit["resources"];
    ensure!(["peak_allocated_bytes", "peak_reserved_bytes", "peak_rss_bytes", "min_mem_available_kib"]
        .iter().all(|key| resources[*key].as_u64().is_some_and(|v| v > 0))
        && resources["peak_reserved_bytes"].as_u64() >= resources["peak_allocated_bytes"].as_u64()
        && resources["head_seconds"].as_f64().is_some_and(|v| v.is_finite() && v > 0. && v <= seconds)
        && resources["logits_bytes"] == QWEN4_WINDOW_BYTES,
        "native fit resource evidence incomplete");
    let sparse = &proof["native_sparse_qsa"];
    let cast = &proof["cast_trace"];
    for receipt in [sparse, cast] {
        ensure!(receipt["passed"] == true && receipt["window_id"] == fit_id
            && receipt["input_length"] == length && receipt["tokens_sha256"] == window["tokens_sha256"],
            "native fit trace lineage differs");
    }
    let active = length - 2051;
    ensure!(sparse["schema"] == "cuteafd.qwen4_moe.native-sparse-qsa/1"
        && sparse["selector"] == "vendor-topk" && sparse["deterministic_algorithms"] == true,
        "native sparse QSA selector differs");
    let layers = sparse["layers"].as_array().context("missing sparse layer receipts")?;
    ensure!(layers.len() == 10, "incomplete native sparse QSA layer coverage");
    for (layer, index) in layers.iter().zip((3..40).step_by(4)) {
        ensure!(layer["layer"] == index && layer["active_rows"] == active
            && layer["first_position"] == 2051 && layer["optimal"] == true
            && layer["causal"] == true && layer["finite"] == true
            && layer["boundary_tie_rows"].as_u64().is_some_and(|n| n <= active),
            "native sparse QSA layer status differs");
        let files = &layer["files"];
        ensure!(qwen4_exact_keys(files, &["scores", "indices", "attention", "cutoffs"])
            && qwen4_native_raw_descriptor(&files["scores"], &[active, length.div_ceil(4)], "<f4", paths)
            && qwen4_native_raw_descriptor(&files["indices"], &[active,2051], "<i4", paths)
            && qwen4_native_raw_descriptor(&files["attention"], &[active,16,256], "<f4", paths)
            && qwen4_native_raw_descriptor(&files["cutoffs"], &[active,3], "<f8", paths),
            "incomplete or aliased native sparse QSA files");
    }
    ensure!(cast["schema"] == "cuteafd.qwen4_moe.native-cast/1"
        && cast["ledger_sha256"] == proof["cast_ledger_sha256"]
        && cast["layers"].as_array().is_some_and(|layers| layers.len() == 40
            && layers.iter().enumerate().all(|(i, layer)| layer["layer"] == i
                && layer["dtype"] == "float32"
                && layer["float_outputs"].as_u64().is_some_and(|n| n > 0))),
        "incomplete native cast trace");
    Ok(())
}

fn qwen4_native_qualification(qualification: &Value, manifest: &Value, expected_equivalence: Option<&str>) -> Result<()> {
    let provenance = &qualification["reference_provenance"];
    let validation = &qualification["reference_validation"];
    let source = &provenance["source_pin"];
    let proof = &qualification["native_f32_qualification"];
    ensure!(manifest["family"] == "qwen4_moe" && manifest["checkpoint"] == QWEN4_MOE_ROOT
        && manifest["root_checkpoint"]["id"] == QWEN4_MOE_ROOT && qualification["kind"] == "reference"
        && qualification["schema"] == "cuteafd.fidelity.qualification/1"
        && qualification["engine_parity"] == false && qualification["geometry"] == QWEN4_NATIVE_GEOMETRY
        && provenance["geometry"] == QWEN4_NATIVE_GEOMETRY
        && manifest["reference_execution"] == json!({"geometry":QWEN4_NATIVE_GEOMETRY,"tiling":false,"head":"full-length"})
        && exclusive_geometry_proof(qualification, "native_f32_qualification")
        && manifest.get("native_f32_qualification").is_none()
        && provenance.get("native_f32_qualification").is_none()
        && provenance["gates"].get("native_f32_qualification").is_none(),
        "Qwen4 MoE requires genuine original-root exclusive native F32 reference qualification");
    ensure!(qwen4_sha256(&manifest["set_sha256"])
        && validation["passed"] == true && validation["engine_parity"] == false
        && validation["set_sha256"] == manifest["set_sha256"]
        && validation["schema"] == "cuteafd.fidelity.reference-validation/1"
        && validation["geometry"] == QWEN4_NATIVE_GEOMETRY
        && qwen4_sha256(&validation["native_f32_qualification_sha256"])
        && qwen4_sha256(&validation["golden_seal_sha256"]) && qwen4_sha256(&validation["full_seal_sha256"])
        && validation["scored_tokens"] == 32768 && qualification["scored_tokens"] == 32768
        && qualification["nll"].as_f64().zip(validation["nll"].as_f64())
            .is_some_and(|(a,b)| a.is_finite() && b.is_finite() && a >= 0. && (a-b).abs() <= 1e-8)
        && provenance["tokenizers"].as_str().is_some_and(|s| !s.is_empty())
        && provenance["platform"]["gpu"].as_str().is_some_and(|s| !s.is_empty())
        && provenance["mtp"] == false && provenance["use_cache"] == false && provenance["attention"] == "eager"
        && qwen4_moe_reference_sources(provenance, manifest, qualification, expected_equivalence),
        "incomplete Qwen4 native F32 source/validation provenance");
    ensure!(qwen4_exact_keys(proof, QWEN4_NATIVE_PROOF_KEYS)
        && proof["schema"] == QWEN4_NATIVE_SCHEMA && proof["family"] == "qwen4_moe"
        && proof["checkpoint"] == QWEN4_MOE_ROOT && proof["set_sha256"] == manifest["set_sha256"]
        && proof["snapshot_identity"] == provenance["snapshot_identity"]
        && proof["completed_layers"] == 40 && proof["passed"] == true
        && proof["arithmetic_path_sha256"] == source["arithmetic_path_sha256"]
        && proof["cast_ledger_sha256"] == source["cast_ledger_sha256"]
        && proof["metric_spec"] == QWEN4_METRIC_SPEC
        && proof["limits"] == json!({"argmax_disagreements":0,"kl_max":1e-6,"relative_logit_l2_max":1e-4})
        && qwen4_native_same_length(&proof["same_length_replay"])
        && proof["same_length_replay"]["set_sha256"] == manifest["set_sha256"]
        && proof["same_length_replay"]["arithmetic_path_sha256"] == source["arithmetic_path_sha256"]
        && proof["same_length_replay"]["source_pin_sha256"] == proof["longest_window_fit"]["source_pin_sha256"]
        && qwen4_sha256(&proof["same_length_replay"]["router_l22_sha256"])
        && proof["cross_length_agreement"]["archive_source"] == "2397092089010313f2837a68d13721fc440573af"
        && proof["cross_length_agreement"]["archive_packet_sha256"] == "9dde522166dbb1bf48fbdf6c252ce4aa8664bf4850115b60e72fe1db004447a0"
        && proof["cross_length_agreement"]["archive_runner_sha256"] == "01dc6cefc47a3602e95d31c9b3f1600c978e8e3f3eade26de9b6d8533308a1fe"
        && proof["cross_length_agreement"]["metric_runtime"]["rounding"] == "nearest-even"
        && qwen4_sha256(&proof["cross_length_agreement"]["metric_runtime"]["libm_sha256"])
        && qwen4_sha256(&proof["cross_length_agreement"]["metric_runtime"]["numpy_core_sha256"])
        && proof["cross_length_agreement"]["metric_runtime"]["metric_source_sha256"] == source["native_execution_sources"]["native_metrics.py"]
        && qwen4_native_cross_length(&proof["cross_length_agreement"]),
        "invalid native F32 proof, canary or archived cross-length evidence");
    let windows = proof["windows"].as_object().context("missing native window receipts")?;
    let files = manifest["files"].as_array().context("missing native tensor files")?;
    let ids: Option<std::collections::BTreeSet<_>> = files.iter().map(|f| f["window"].as_str()).collect();
    ensure!(files.len() == 64 && windows.len() == 64
        && ids.is_some_and(|ids| ids.len() == 64 && ids.iter().all(|id| windows.contains_key(*id))),
        "native window proof coverage differs");
    let mut ordinals = std::collections::BTreeSet::new();
    let mut paths = std::collections::BTreeSet::new();
    for (id, window) in windows {
        let length = window["input_length"].as_u64().context("missing native window extent")?;
        let ordinal = window["ordinal"].as_u64().context("missing native window ordinal")?;
        ensure!((513..=16384).contains(&length) && ordinal < 64 && ordinals.insert(ordinal)
            && window["id"] == *id && window["head_rows"] == length
            && window["completed_layers"] == 40 && window["score_from"] == length - 512
            && ["tokens_sha256", "roles_sha256", "positions_sha256", "logits_sha256"].iter()
                .all(|key| qwen4_sha256(&window[*key]))
            && window["dtype"] == "<f4" && window["shape"] == json!([512,QWEN4_VOCAB])
            && window["bytes"] == QWEN4_WINDOW_BYTES
            && qwen4_native_relative_path(&window["path"]).is_some_and(|p| paths.insert(p.to_owned())),
            "invalid native window receipt {id}");
    }
    qwen4_native_fit(proof, windows, &mut paths)
}

// The package publishes compact window tensors and sealed proof metadata, not
// the multi-GB raw oracle. Check the precise canonical proof bytes that the
// Python raw verifier named. Do not re-serialize floating-point JSON in Rust
// (the exponent spelling can differ from Python's canonical JSON).
fn qwen4_check_proof_bytes(bytes: &[u8], qualification: &Value) -> Result<()> {
    #[derive(serde::Deserialize)]
    struct NativeProvenanceRaw<'a> {
        #[serde(borrow)]
        source_pin: &'a serde_json::value::RawValue,
    }
    #[derive(serde::Deserialize)]
    struct NativeRaw<'a> {
        #[serde(borrow)]
        native_f32_qualification: &'a serde_json::value::RawValue,
        #[serde(borrow)]
        reference_provenance: NativeProvenanceRaw<'a>,
    }
    let raw: NativeRaw<'_> = serde_json::from_slice(bytes)?;
    ensure!(json!(digest(raw.native_f32_qualification.get().as_bytes()))
        == qualification["reference_validation"]["native_f32_qualification_sha256"],
        "native F32 proof digest differs from reference validation");
    ensure!(json!(digest(raw.reference_provenance.source_pin.get().as_bytes()))
        == qualification["native_f32_qualification"]["longest_window_fit"]["source_pin_sha256"],
        "native fit source pin digest differs from actual source provenance");
    Ok(())
}

fn qwen4_validate_panel(windows: &[Window], qualification: &Value) -> Result<()> {
    let proof = &qualification["native_f32_qualification"];
    ensure!(windows.len() == 64 && windows.first().is_some_and(|w| w.id == "legacy")
        && windows.iter().enumerate().all(|(i,w)| proof["windows"][&w.id]["ordinal"] == i),
        "native panel ordinal or legacy anchor differs");
    let refs = windows.iter().collect::<Vec<_>>();
    let actual_layout = layout(&refs)?;
    ensure!(actual_layout == std::collections::BTreeMap::from([
        ("A".to_owned(),26),("B".to_owned(),12),("C".to_owned(),10),("D".to_owned(),6),("E".to_owned(),10)]),
        "native Standard-v2 block counts differ");
    validate_standard(&refs, sealed_positions)?;
    let balance = split_balance(&refs, sealed_positions);
    let receipt = &qualification["standard_generated_rows"];
    let gates = &qualification["reference_provenance"]["gates"];
    let mut total = 0u64;
    for half in ["decode", "prefill"] {
        ensure!(split_ids(&refs, half)?.len() == 32, "native Standard-v2 half count differs");
        let count = balance[half]["generated_positions"].as_u64().context("native generated row count")?;
        ensure!((10_000..=16_384).contains(&count)
            && receipt[format!("{half}_generated_positions")] == count
            && gates["generated_per_half"][half] == count, "native panel generated row floor or count differs");
        total += count;
    }
    ensure!(qualification["scored_tokens_gen"] == total
        && qualification["scored_tokens_ctx"] == 32768-total
        && qualification["reference_validation"]["scored_tokens_gen"] == total
        && qualification["reference_validation"]["scored_tokens_ctx"] == 32768-total,
        "native reference role counts differ from actual panel");
    Ok(())
}

fn qualification_label(qualification: &Value, manifest: &Value) -> Result<&'static str> {
    qualification_label_with_equivalence(qualification,manifest,QWEN4_ROOT_EQUIVALENCE_SHA256)
}

// The production caller always supplies the compiled reviewed digest (or None).
// Tests can inject a protocol-only digest, never a publication trust anchor.
fn qualification_label_with_equivalence(qualification: &Value, manifest: &Value,
                                         expected_equivalence: Option<&str>) -> Result<&'static str> {
    ensure!(qualification["set_sha256"] == manifest["set_sha256"] && qualification["qualifies"] == true,
        "unqualified or mismatched dataset set");
    ensure!(!qwen4_equivalence_claim(qualification,manifest) || manifest["family"] == "qwen4_moe",
        "Qwen4 root equivalence cannot qualify another family");
    let source = &qualification["reference_provenance"]["source_pin"];
    let gates = &qualification["reference_provenance"]["gates"];
    let wire_free = qwen4_hosted_wire_free_schema(&source["generation_identity_schema"]);
    let wire_free_claim = wire_free || qwen4_hosted_wire_free_schema(&gates["generation_identity_schema"])
        || QWEN4_HOSTED_WIRE_FREE_FIELDS.iter().any(|key| source.get(*key).is_some() || gates.get(*key).is_some())
        || manifest["recipe_deviation"]["id"] == QWEN4_WIRE_FREE_DEVIATION_ID;
    ensure!(!wire_free_claim || (wire_free && manifest["family"] == "qwen4_moe"
        && manifest["recipe_deviation"] == qwen4_wire_free_public_deviation(source)),
        "Qwen4 hosted wire-free deviation provenance differs");
    // Selected geometry is exclusive and checked before any other family
    // branch, so injected Qwen4 evidence cannot fall through to a tiled or
    // unrelated independent-window validator.
    if qwen4_native_claim(qualification, manifest) {
        ensure!(wire_free || manifest.get("recipe_deviation").is_none(),
            "legacy Qwen4 qualification cannot carry a wire-free deviation");
        qwen4_native_qualification(qualification, manifest, expected_equivalence)?;
        return Ok("reference");
    }
    if is_ergo_reference(manifest) {
        ensure!(exclusive_geometry_proof(qualification, "independent_windows")
            && geometry_if_present(qualification, manifest, "independent-windows"),
            "mixed or unknown Ergo reference geometry");
        ergo_independent_qualification(qualification, manifest)?;
        return Ok("reference");
    }
    // This family has only the new official-full reference contract. Refuse
    // the legacy reference_only spelling and paired/null kinds, rather than
    // allowing a second path to skip its per-window token proof.
    if manifest["family"] == "lfm3" || manifest["checkpoint"] == "LiquidAI/LFM3-1.7B"
        || manifest["root_checkpoint"]["id"] == "LiquidAI/LFM3-1.7B" {
        ensure!(qualification["kind"] == "reference", "LFM3 requires official-full reference qualification");
        ensure!(exclusive_geometry_proof(qualification, "official_full")
            && geometry_if_present(qualification, manifest, "official-full"),
            "mixed or unknown LFM3 reference geometry");
        ensure!(qualification["schema"] == "cuteafd.fidelity.qualification/1"
            && qualification["engine_parity"] == false && qualification["reference_validation"]["passed"] == true
            && qualification["reference_validation"]["engine_parity"] == false
            && qualification["reference_validation"]["set_sha256"] == manifest["set_sha256"],
            "invalid LFM3 official-full validation");
        lfm3_official_full_qualification(qualification, manifest)?;
        return Ok("reference");
    }
    // Tiled and historical paired references retain their original gates.
    // Missing geometry is the legacy tiled spelling; an unknown or mixed
    // declaration must not fall back to that proof.
    ensure!(geometry_if_present(qualification, manifest, "tiled")
        && exclusive_geometry_proof(qualification, "prefix_qualification"),
        "mixed or unknown tiled reference geometry");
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
        } else if manifest["family"] == "nemochonk" {
            nemochonk_reference_sources(provenance, manifest)
        } else if manifest["family"] == "glm54" {
            glm54_reference_sources(provenance, manifest)
        } else if manifest["family"] == "muse_glimmer" {
            muse_glimmer_reference_sources(provenance, manifest)
        } else if manifest["family"] == "ling33" {
            ling33_reference_sources(provenance, manifest)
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
            ensure!(difference.is_finite() && difference.abs() <= MAX_ESTIMATOR_DIFFERENCE,
                "dataset compact qualification exceeds 1e-4 nat for {shape}/{metric}");
        }
    }
    Ok("paired qualified")
}

#[cfg(test)]
mod tests {
    #[test]
    fn qwen4_hosted_generation_receipts_are_disjoint() {
        // Metadata protocol shape only, not a reference or native-output proof.
        let hosted = serde_json::json!({
            "generation_identity_schema":super::QWEN4_HOSTED_SCHEMA,
            "generation_route":"openrouter-visible-text-native-local-render",
            "hosted_policy_sha256":"a".repeat(64), "hosted_adapter_sha256":"b".repeat(64),
            "hosted_policy_file_sha256":"c".repeat(64), "hosted_receipts_sha256":"d".repeat(64),
            "hosted_reconstruction":"local-visible-text-only", "hosted_model":"fixture/model",
            "hosted_usage_matching":"exact-local-prompt-completion-visible-reasoning",
            "hosted_provider":"Fixture", "hosted_response_model":"fixture/response",
            "hosted_revision":"unknown", "hosted_precision":"unknown",
            "hosted_receipt_count":53, "hosted_used_count":53
        });
        assert!(super::qwen4_moe_generation_identity_sources(&hosted,&hosted));
        let mut arm = hosted.clone();
        for field in super::QWEN4_HOSTED_RECEIPTS {
            arm.as_object_mut().unwrap().remove(*field);
        }
        arm["text_source"] = serde_json::json!("api");
        arm["endpoint"] = serde_json::json!("https://openrouter.ai/api/v1/chat/completions");
        arm["model_id"] = serde_json::json!("fixture/model");
        arm["wire_order"] = serde_json::json!("request");
        arm["checkpoint"] = json!(QWEN4_MOE_ROOT);
        let mut panel = json!({"checkpoint": QWEN4_MOE_ROOT, "generation_arm":arm,
            "text_source_declaration":{"scored_checkpoint":QWEN4_MOE_ROOT,"text_checkpoint":QWEN4_MOE_ROOT,
                "source_kind":"official_api","relationship":"hosted_same_model_unverified_revision_precision",
                "evidence":{"hosted_policy_sha256":arm["hosted_policy_sha256"],
                    "hosted_model":arm["hosted_model"],"hosted_provider":arm["hosted_provider"],
                    "hosted_response_model":arm["hosted_response_model"],
                    "hosted_usage_matching":arm["hosted_usage_matching"]}}});
        assert!(super::qwen4_generation_panel_matches(&hosted,&panel));
        let mut length = hosted.clone();
        length["hosted_usage_matching"] = json!("exact-local-prompt-completion-visible-reasoning-or-structural-length-reasoning-prefix");
        assert!(super::qwen4_moe_generation_identity_sources(&length,&length));
        assert!(!super::qwen4_moe_generation_identity_sources(&hosted,&length));
        assert!(!super::qwen4_generation_panel_matches(&length,&panel));
        let mut length_panel = panel.clone();
        length_panel["generation_arm"]["hosted_usage_matching"] = length["hosted_usage_matching"].clone();
        length_panel["text_source_declaration"]["evidence"]["hosted_usage_matching"] = length["hosted_usage_matching"].clone();
        assert!(super::qwen4_generation_panel_matches(&length,&length_panel));
        assert!(!super::qwen4_generation_panel_matches(&hosted,&length_panel));
        let mut context = hosted.clone();
        context["generation_identity_schema"] = json!(super::QWEN4_HOSTED_CONTEXT_SCHEMA);
        context["generation_route"] = json!("openrouter-visible-text-native-local-render-with-public-fixture-context");
        context["hosted_usage_matching"] = json!("exact-visible-and-structured-public-fixture-context-only");
        context["hosted_fixture_inventory_sha256"] = json!("e".repeat(64));
        context["hosted_fixture_adapter_sha256"] = json!("f".repeat(64));
        context["hosted_fixture_tool_policy"] = json!("read-file-list-dir-only-single-call");
        context["hosted_context_turn_limit"] = json!(1);
        context["hosted_context_used_count"] = json!(1);
        context["hosted_visible_used_count"] = json!(52);
        assert!(super::qwen4_moe_generation_identity_sources(&context,&context));
        assert!(!super::qwen4_moe_generation_identity_sources(&length,&context));
        assert!(!super::qwen4_generation_panel_matches(&context,&length_panel));
        let mut context_panel = panel.clone();
        for field in ["generation_identity_schema","generation_route","hosted_usage_matching"]
            .iter().chain(super::QWEN4_HOSTED_CONTEXT_FIELDS.iter()) {
            context_panel["generation_arm"][*field] = context[*field].clone();
        }
        context_panel["text_source_declaration"]["evidence"]["hosted_usage_matching"] = context["hosted_usage_matching"].clone();
        assert!(super::qwen4_generation_panel_matches(&context,&context_panel));
        assert!(!super::qwen4_generation_panel_matches(&hosted,&context_panel));
        for (field,value) in [
            ("hosted_visible_used_count",json!(0)), ("hosted_context_used_count",json!(53)),
            ("hosted_context_turn_limit",json!(2)), ("hosted_fixture_adapter_sha256",json!("invalid")),
            ("hosted_usage_matching",length["hosted_usage_matching"].clone()),
            ("generation_route",hosted["generation_route"].clone()),
        ] {
            let mut bad = context.clone();
            bad[field] = value;
            assert!(!super::qwen4_moe_generation_identity_sources(&bad,&bad));
            assert!(!super::qwen4_moe_generation_identity_sources(&context,&bad));
        }
        let mut normalized = context.clone();
        normalized["generation_identity_schema"] = json!(super::QWEN4_HOSTED_NORMALIZED_SCHEMA);
        normalized["generation_route"] = json!("openrouter-visible-text-native-local-render-with-public-fixture-context-and-proved-trailing-whitespace-prefix");
        normalized["hosted_usage_matching"] = json!("exact-visible-and-structured-public-fixture-context-with-proved-trailing-whitespace-prefix");
        normalized["hosted_trim_rule"] = json!("proved-native-trailing-ascii-layout-prefix");
        normalized["hosted_trim_whitelist_sha256"] = json!("899f8d91f6f0d4cc94d434ea46b94aa3d8e46ab4fb6e459bfbbec16236472772");
        normalized["hosted_trim_bound"] = json!("raw-provider-request-cap-only-nonempty-retained");
        normalized["hosted_trimmed_length_used_count"] = json!(1);
        assert!(super::qwen4_moe_generation_identity_sources(&normalized,&normalized));
        assert!(!super::qwen4_moe_generation_identity_sources(&context,&normalized));
        assert!(!super::qwen4_moe_generation_identity_sources(&normalized,&context));
        assert!(!super::qwen4_moe_generation_identity_sources(&normalized,&length));
        assert!(!super::qwen4_moe_generation_identity_sources(&length,&normalized));
        let mut normalized_panel = context_panel.clone();
        for field in ["generation_identity_schema","generation_route","hosted_usage_matching"]
            .iter().chain(super::QWEN4_HOSTED_TRIM_FIELDS.iter()) {
            normalized_panel["generation_arm"][*field] = normalized[*field].clone();
        }
        normalized_panel["text_source_declaration"]["evidence"]["hosted_usage_matching"] = normalized["hosted_usage_matching"].clone();
        assert!(super::qwen4_generation_panel_matches(&normalized,&normalized_panel));
        assert!(!super::qwen4_generation_panel_matches(&normalized,&context_panel));
        assert!(!super::qwen4_generation_panel_matches(&context,&normalized_panel));
        for (field,value) in [
            ("hosted_trim_rule",json!("unproved-trim")),
            ("hosted_trim_whitelist_sha256",json!("f".repeat(64))),
            ("hosted_trim_bound",json!("unbounded")),
            ("hosted_trimmed_length_used_count",json!(53)),
            ("hosted_trimmed_length_used_count",json!(1.5)),
            ("hosted_trimmed_length_used_count",json!(-1)),
            ("hosted_trimmed_length_used_count",json!(true)),
            ("hosted_receipt_count",json!(54)),
            ("hosted_usage_matching",context["hosted_usage_matching"].clone()),
            ("generation_route",context["generation_route"].clone()),
        ] {
            let mut bad = normalized.clone();
            bad[field] = value;
            assert!(!super::qwen4_moe_generation_identity_sources(&bad,&bad), "{field}");
            assert!(!super::qwen4_moe_generation_identity_sources(&normalized,&bad), "{field}");
        }
        for field in super::QWEN4_HOSTED_TRIM_FIELDS.iter().chain(super::QWEN4_HOSTED_TRIM_RECEIPTS.iter()) {
            let mut bad = normalized.clone();
            bad.as_object_mut().unwrap().remove(*field);
            assert!(!super::qwen4_moe_generation_identity_sources(&bad,&bad), "{field}");
            let mut old = context.clone();
            old[*field] = normalized[*field].clone();
            assert!(!super::qwen4_moe_generation_identity_sources(&old,&old), "{field}");
        }
        for previous in [&hosted,&context,&normalized] {
            for field in super::QWEN4_HOSTED_WIRE_FREE_FIELDS {
                let mut mixed = previous.clone();
                mixed[*field] = json!("a".repeat(64));
                assert!(!super::qwen4_moe_generation_identity_sources(&mixed,&mixed), "{field}");
            }
        }
        normalized_panel["generation_arm"]["hosted_trimmed_length_used_count"] = json!(1);
        assert!(!super::qwen4_generation_panel_matches(&normalized,&normalized_panel));
        context_panel["generation_arm"]["hosted_fixture_inventory_sha256"] = json!("0".repeat(64));
        assert!(!super::qwen4_generation_panel_matches(&context,&context_panel));
        for (field, value) in [
            ("hosted_receipts_sha256",serde_json::json!("z".repeat(64))),
            ("hosted_precision",serde_json::json!("bfloat16")),
            ("hosted_revision",serde_json::json!("fake revision")),
            ("generation_identity_sha256",serde_json::json!("f".repeat(64))),
            ("generation_dtype",serde_json::json!("float32")),
            ("hosted_used_count",serde_json::json!(54)),
            ("hosted_provider",serde_json::json!("")),
            ("hosted_usage_matching",serde_json::json!("tolerate-three")),
        ] {
            let mut bad = hosted.clone();
            bad[field] = value;
            assert!(!super::qwen4_moe_generation_identity_sources(&bad,&bad));
            assert!(!super::qwen4_moe_generation_identity_sources(&hosted,&bad));
        }
        panel["generation_arm"]["hosted_provider"] = json!("wrong");
        assert!(!super::qwen4_generation_panel_matches(&hosted,&panel));
        // load() must reject provenance mixing itself, before tensor parsing
        // or any successful qualification. This is a negative schema fixture.
        let dir = tempfile::tempdir().unwrap();
        panel["set_sha256"] = json!("protocol-only");
        let qualification = json!({"set_sha256":"protocol-only","qualifies":true,
            "reference_provenance":{"source_pin":hosted}});
        let panel_bytes = serde_json::to_vec(&panel).unwrap();
        let qual_bytes = serde_json::to_vec(&qualification).unwrap();
        std::fs::write(dir.path().join("windows.json"), &panel_bytes).unwrap();
        std::fs::write(dir.path().join("qualification.json"), &qual_bytes).unwrap();
        let manifest = json!({"schema":"cuteafd.fidelity.dataset/1","family":"qwen4_moe",
            "top_k":1024,"kind":"reference-top1024-plus-tail","set_sha256":"protocol-only",
            "windows_sha256":digest(&panel_bytes), "qualification_sha256":digest(&qual_bytes)});
        assert!(load(dir.path(), &manifest).unwrap_err().to_string().contains("Qwen4 generation panel provenance differs"));
    }

    #[test]
    fn qwen4_moe_generation_q256_version_geometry_is_explicit() {
        let q256 = serde_json::json!({
            "generation_identity_schema":"cuteafd.qwen4_moe.generation-identity/2",
            "generation_identity_sha256":"a".repeat(64),
            "generation_prompts_sha256":"b".repeat(64),
            "generation_dtype":"bfloat16",
            "generation_route":"vendor-eager-native-bf16-resident-text-lazy-ple-q256-v1",
            "attention_q256_sha256":"c".repeat(64), "attention_qtile":256,
            "attention_qtile_min_context":4096
        });
        assert!(super::qwen4_moe_generation_identity_sources(&q256,&q256));
        for (field, value) in [
            ("generation_identity_schema",serde_json::json!("cuteafd.qwen4_moe.generation-identity/1")),
            ("generation_route",serde_json::json!("vendor-eager-native-bf16-resident-text-lazy-ple")),
            ("generation_dtype",serde_json::json!("float32")),
            ("attention_qtile",serde_json::json!(128)),
            ("attention_qtile_min_context",serde_json::json!(2048)),
            ("attention_q256_sha256",serde_json::json!("G".repeat(64))),
            ("attention_qtile",serde_json::json!(true)),
        ] {
            let mut bad = q256.clone();
            bad[field] = value;
            assert!(!super::qwen4_moe_generation_identity_sources(&bad,&bad));
            assert!(!super::qwen4_moe_generation_identity_sources(&q256,&bad));
        }
        let mut old = q256.clone();
        old["generation_identity_schema"] = serde_json::json!("cuteafd.qwen4_moe.generation-identity/1");
        old["generation_route"] = serde_json::json!("vendor-eager-native-bf16-resident-text-lazy-ple");
        assert!(!super::qwen4_moe_generation_identity_sources(&old,&old));
    }

    #[test]
    fn qwen4_moe_generation_identity_metadata_disallows_mix() {
        // Shape-only protocol test, not a passing reference/publication.
        let mut binding = serde_json::json!({
            "generation_identity_schema":"cuteafd.qwen4_moe.generation-identity/1",
            "generation_identity_sha256":"a".repeat(64),
            "generation_prompts_sha256":"b".repeat(64),
            "generation_dtype":"bfloat16",
            "generation_route":"vendor-eager-native-bf16-resident-text-lazy-ple"
        });
        let gates = binding.clone();
        assert!(super::qwen4_moe_generation_identity_sources(&binding,&gates));
        binding["generation_dtype"] = serde_json::json!("float32");
        assert!(!super::qwen4_moe_generation_identity_sources(&binding,&gates));
        let mut binding = gates.clone();
        binding["greedy_pilot_sha256"] = serde_json::json!("c".repeat(64));
        assert!(!super::qwen4_moe_generation_identity_sources(&binding,&gates));
        assert!(!super::qwen4_moe_generation_identity_sources(&serde_json::Value::Null,&gates));
        let mut mixed_gates = gates.clone();
        mixed_gates["greedy_pilot_sha256"] = serde_json::Value::Null;
        assert!(!super::qwen4_moe_generation_identity_sources(&gates,&mixed_gates));
        let mut nested_gates = gates.clone();
        nested_gates["extra"] = serde_json::json!([{"greedy_pilot_sha256":null}]);
        assert!(!super::qwen4_moe_generation_identity_sources(&gates,&nested_gates));
        for field in ["generation_identity_sha256", "generation_prompts_sha256"] {
            for invalid in [serde_json::Value::Null, serde_json::json!("a".repeat(63)),
                serde_json::json!("A".repeat(64)), serde_json::json!("z".repeat(64)),
                serde_json::json!(64)] {
                let mut bad = gates.clone();
                bad[field] = invalid;
                // Identical invalid values must not qualify either arm.
                assert!(!super::qwen4_moe_generation_identity_sources(&bad,&bad));
            }
            let mut different = gates.clone();
            different[field] = serde_json::json!("c".repeat(64));
            assert!(!super::qwen4_moe_generation_identity_sources(&gates,&different));
        }
    }

    #[test]
    fn qwen4_moe_refuses_missing_or_paired_qualification() {
        // Schema rejection only, no fabricated passing oracle or publication.
        let manifest = serde_json::json!({"family":"qwen4_moe","checkpoint":super::QWEN4_MOE_ROOT,
            "root_checkpoint":{"id":super::QWEN4_MOE_ROOT}});
        assert!(!super::qwen4_moe_reference_sources(&serde_json::Value::Null,&manifest,&serde_json::Value::Null,None));
        let qualification = serde_json::json!({"qualifies":true,"kind":"paired"});
        assert!(super::qualification_label(&qualification,&manifest).is_err());
    }

    #[test]
    fn qwen4_native_geometry_is_exclusive_and_cannot_fall_through() {
        use super::*;
        let (ordinary, manifest) = kimi_reference_qualification();
        assert_eq!(qualification_label(&ordinary, &manifest).unwrap(), "reference");
        // Existing valid reference metadata, deliberately mutated. No new
        // reference or logits are constructed.
        for field in ["native_f32_qualification", "official_full", "independent_windows",
                      "fixed_rows", "official_forward"] {
            let mut mixed = ordinary.clone();
            mixed[field] = Value::Null;
            assert!(qualification_label(&mixed, &manifest).is_err(), "{field}");
        }
        for geometry in ["unknown", QWEN4_NATIVE_GEOMETRY, "official-full", "independent-windows"] {
            let mut mixed = ordinary.clone();
            mixed["geometry"] = json!(geometry);
            assert!(qualification_label(&mixed, &manifest).is_err(), "{geometry}");
            let mut manifest = manifest.clone();
            manifest["reference_execution"] = json!({"geometry":geometry});
            assert!(qualification_label(&ordinary, &manifest).is_err(), "{geometry}");
        }
        let mut family = manifest.clone();
        family["family"] = json!("qwen4_moe");
        family["checkpoint"] = json!(QWEN4_MOE_ROOT);
        family["root_checkpoint"] = json!({"id":QWEN4_MOE_ROOT,"revision":QWEN4_MOE_SCORING_SOURCE_REVISION});
        for kind in [json!("reference"), json!("reference_only"), json!("paired"), Value::Null] {
            let mut mixed = ordinary.clone();
            mixed["kind"] = kind;
            assert!(qualification_label(&mixed, &family).is_err(), "missing native proof");
            mixed["geometry"] = json!("official-full");
            assert!(qualification_label(&mixed, &family).is_err());
        }
        // With no Qwen4 checkpoint alias or geometry, the family alone must
        // trigger the native gate. Start from valid generic tiled metadata so
        // deleting that dispatch guard would actually admit this impostor.
        let mut generic = ordinary.clone();
        let mut impostor = manifest.clone();
        impostor["family"] = json!("other");
        generic["reference_provenance"]["source_pin"]["modeling_sha256"] = json!("b".repeat(64));
        generic["reference_provenance"]["source_pin"]["source_tree_sha256"] = json!("c".repeat(64));
        assert_eq!(qualification_label(&generic, &impostor).unwrap(), "reference");
        impostor["family"] = json!("qwen4_moe");
        assert!(qwen4_native_claim(&generic, &impostor));
        assert!(qualification_label(&generic, &impostor).unwrap_err().to_string()
            .contains("requires genuine original-root"));
        family["family"] = json!("other");
        assert!(qualification_label(&ordinary, &family).is_err(), "Qwen4 root with other family");
        family["root_checkpoint"]["id"] = json!("Qwen/Qwen4-35B-A3B-FP8");
        assert!(qualification_label(&ordinary, &family).is_err(), "FP8 alias is not the reference root");
    }

    fn qwen4_native_archived_pair_metadata() -> Value {
        use super::*;
        // Metadata-only predicate for the archived #10616/#10619 pair; this
        // test does not generate logits, certify raw finiteness, or issue a
        // new passing qualification. Actual raw re-verification is Python's
        // responsibility before package construction.
        json!({
            "schema":"cuteafd.qwen4_moe.native-cross-length/1", "passed":true, "finite":true,
            "lengths":[576,640], "score_from":64, "rows":512, "extended_rows":576, "vocab":248320,
            "archive_seal_sha256":QWEN4_ARCHIVE_SEAL, "descriptor_sha256":QWEN4_ARCHIVE_DESCRIPTOR,
            "tokens_sha256":[
                "b3043f0fe5d6d4a45b3991c853a3148e538fcd55a6f7edea598e4e5ae8efe613",
                "63e1893c7fa45a4c2810755d791b96f7ba7d4eb87eb7fe88bb8edfe457758ed6"],
            "logits_sha256":[
                "e240792885c09e517351a28e24536038a38b2e6122c8d6223adb35059c86b994",
                "55704d740c3493ec9cda34638779d6c3dd7aab5f1058f3543dca3c8f17004a3d"],
            "different_rows":512, "different_words":124409082, "argmax_disagreements":0,
            "metric_spec":QWEN4_METRIC_SPEC, "kl":4.270836110476037e-12,
            "relative_logit_l2":1.6988146740448638e-6, "raw_min_kl":-1e-12,
        })
    }

    #[test]
    fn qwen4_native_archived_pair_metadata_and_bounds() {
        use super::*;
        let base = qwen4_native_archived_pair_metadata();
        // Exercise the shape/limit predicate with the real archive identities
        // and explicit boundary values; raw_min_kl here is a boundary value,
        // not a claim about the new sequential replay's measured minimum.
        assert!(qwen4_native_cross_length(&base));
        for (key, value) in [
            ("kl", json!(1e-6)), ("relative_logit_l2", json!(1e-4)),
            ("raw_min_kl", json!(-1e-12)), ("kl", json!(0.0)),
        ] {
            let mut boundary = base.clone();
            boundary[key] = value;
            assert!(qwen4_native_cross_length(&boundary), "{key}");
        }
        for (key, value) in [
            ("kl", json!(1.0000001e-6)), ("relative_logit_l2", json!(1.0000001e-4)),
            ("raw_min_kl", json!(-1.0000001e-12)), ("kl", json!(-0.0)),
            ("kl", json!(-1e-14)), ("relative_logit_l2", json!(-0.0)),
            ("argmax_disagreements", json!(1)), ("extended_rows", json!(512)),
            ("finite", json!(false)), ("passed", json!(false)),
            ("different_words", json!(124409081)),
            ("archive_seal_sha256", json!("0".repeat(64))),
            ("descriptor_sha256", json!("0".repeat(64))),
        ] {
            let mut changed = base.clone();
            changed[key] = value;
            assert!(!qwen4_native_cross_length(&changed), "{key}");
        }
        let mut swapped = base.clone();
        swapped["tokens_sha256"].as_array_mut().unwrap().swap(0, 1);
        assert!(!qwen4_native_cross_length(&swapped));

        // The canonical Python proof bytes (including a two-digit exponent)
        // are bound as bytes, not reserialized by Rust.
        let source = r#"{"arithmetic":"test-metadata-only"}"#;
        let raw = format!(r#"{{"kl":1e-06,"longest_window_fit":{{"source_pin_sha256":"{}"}}}}"#,digest(source.as_bytes()));
        let doc = format!(r#"{{"native_f32_qualification":{raw},"reference_provenance":{{"source_pin":{source}}},"reference_validation":{{"native_f32_qualification_sha256":"{}"}}}}"#,
            digest(raw.as_bytes()));
        let parsed: Value = serde_json::from_str(&doc).unwrap();
        qwen4_check_proof_bytes(doc.as_bytes(), &parsed).unwrap();
        let tampered = doc.replace("1e-06", "1e-6");
        assert!(qwen4_check_proof_bytes(tampered.as_bytes(), &parsed).is_err());
        let tampered = doc.replace("test-metadata-only", "changed-metadata");
        assert!(qwen4_check_proof_bytes(tampered.as_bytes(), &parsed).is_err());
    }

    // Mock only the compact reader's metadata protocol in memory. Opaque
    // fixture digests below are labels, never tensor bytes, numerical
    // reference data, measurements, or a published qualification.
    fn qwen4_native_metadata_fixture() -> (Value, Value) {
        use super::*;
        let hash = |label: &str| digest(format!("metadata-fixture:{label}").as_bytes());
        let identity = json!({
            "checkpoint":QWEN4_MOE_ROOT, "snapshot_revision":QWEN4_MOE_SCORING_SOURCE_REVISION,
            "config_sha256":"14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba",
            "tokenizer_sha256":"6f83268fdc3ada3a0d708a1a9547e803aa75ce1c35b1c4736a49f6078f2cf927",
            "tokenizer_kind":"checkpoint_python",
            "tokenizer_files":{
                "encoding_qwen4.py":"65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7",
                "tokenization_qwen4.py":"ce4252e2cbc736892abbb28b20270c3aa72246c42699367d926de1128e6eaa18",
                "tokenizer_config.json":"905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15",
                "tiktoken.model":"0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315"}
        });
        let hosted = json!({
            "generation_identity_schema":QWEN4_HOSTED_CONTEXT_SCHEMA,
            "generation_route":"openrouter-visible-text-native-local-render-with-public-fixture-context",
            "hosted_policy_sha256":hash("policy"), "hosted_adapter_sha256":hash("adapter"),
            "hosted_policy_file_sha256":hash("policy-file"), "hosted_receipts_sha256":hash("receipts"),
            "hosted_reconstruction":"local-visible-text-only", "hosted_model":"qwen/qwen4-35b-a3b",
            "hosted_usage_matching":"exact-visible-and-structured-public-fixture-context-only",
            "hosted_provider":"Alibaba", "hosted_response_model":"qwen/qwen4-35b-a3b",
            "hosted_revision":"unknown", "hosted_precision":"unknown",
            "hosted_receipt_count":53, "hosted_used_count":53,
            "hosted_fixture_inventory_sha256":hash("fixture-inventory"),
            "hosted_fixture_adapter_sha256":hash("fixture-adapter"),
            "hosted_fixture_tool_policy":"read-file-list-dir-only-single-call", "hosted_context_turn_limit":1,
            "hosted_context_used_count":10, "hosted_visible_used_count":43
        });
        let mut source = hosted.clone();
        source.as_object_mut().unwrap().extend(json!({
            "checkpoint":QWEN4_MOE_ROOT, "revision":QWEN4_MOE_SCORING_SOURCE_REVISION,
            "config_sha256":identity["config_sha256"],
            "headers_sha256":"57f173b1d8b84152dc203e0c9b86f095f777a1777fec0c786e1138d1dcba8fbf",
            "transformers":"5.26.0", "transformers_revision":"29794f6f32e02c53c7ef47e0435fe51e5dd569cb",
            "modeling_qwen4_moe_sha256":"c9631783e2a1ed9719a325a7a681f19b4e53b3763eaf943bc18d40e5ee0ed164",
            "configuration_qwen4_moe_sha256":"5d714f2a1eed524da9b0d74daf425641733fb5028efb2868760b60660fd7334a",
            "masking_utils_sha256":"3166bf68728cd98ef3325eb341bda7e62d1c5d48b99ef64b63b38f4a456c982d",
            "legacy_context_sha256":QWEN4_LEGACY_CONTEXT_SHA256,
            "native_execution_sources":{"native_metrics.py":hash("metrics")}
        }).as_object().unwrap().clone());
        for key in ["lfs_lock_sha256","runtime_lock_sha256","payload_inventory_sha256","payload_receipt_sha256",
            "arithmetic_path_sha256","evidence_manifest_sha256","qualification_source_sha256",
            "reference_adapter_sha256","layer_major_sha256","golden_sha256","sources_sha256",
            "shape_invariant_sha256","cast_ledger_sha256"] {
            source[key] = json!(hash(key));
        }
        let mut gates = hosted;
        gates.as_object_mut().unwrap().extend(json!({
            "probe_compute_capability":[12,1], "payload_verified":true, "payload_shards":33,
            "arithmetic":{"dtype":"float32","matmul_precision":"highest","torch_matmul_tf32":false,
                "cudnn_tf32":false,"deterministic_algorithms":true,"cudnn_deterministic":true,
                "cudnn_benchmark":false,"cublas_workspace_config":":4096:8"}
        }).as_object().unwrap().clone());
        let provenance = json!({
            "geometry":QWEN4_NATIVE_GEOMETRY, "source_pin":source, "snapshot_identity":identity, "gates":gates,
            "source_identity_provider":"families.qwen4_moe.qualification",
            "reference_precision":"BF16 checkpoint (F32 computation)", "transformers":"5.26.0",
            "root_arithmetic":{"checkpoint_dtype":"bfloat16","compute_dtype":"float32",
                "geometry":QWEN4_NATIVE_GEOMETRY,"expert_arithmetic":"native_f32_index_add","ple_arithmetic":"exact_bf16_to_f32"},
            "runtime":{"schema":"cuteafd.fidelity.platform/1","compute_capability":[12,1],
                "image":"metadata-fixture","dependency_install":"metadata-fixture",
                "image_sha256":hash("image"),"tokenizers_dist_sha256":hash("dist"),
                "tokenizers_native_sha256":hash("native"),"tokenizers_record_sha256":hash("record"),
                "tokenizers_hash_kind":"sha256 of canonical RECORD-verified installed file inventory"},
            "tokenizers":"metadata-fixture", "platform":{"gpu":"metadata-fixture","capability":[12,1]},
            "mtp":false, "use_cache":false, "attention":"eager"
        });
        let set = hash("set");
        let source_hash = digest(&serde_json::to_vec(&source).unwrap());
        let mut cross = qwen4_native_archived_pair_metadata();
        cross.as_object_mut().unwrap().extend(json!({
            "archive_source":"2397092089010313f2837a68d13721fc440573af",
            "archive_packet_sha256":"9dde522166dbb1bf48fbdf6c252ce4aa8664bf4850115b60e72fe1db004447a0",
            "archive_runner_sha256":"01dc6cefc47a3602e95d31c9b3f1600c978e8e3f3eade26de9b6d8533308a1fe",
            "metric_runtime":{"rounding":"nearest-even","libm_sha256":hash("libm"),
                "numpy_core_sha256":hash("numpy"),"metric_source_sha256":source["native_execution_sources"]["native_metrics.py"]}
        }).as_object().unwrap().clone());
        let mut hidden: Vec<_> = (0..39).map(|i| hash(&format!("layer-{i}"))).collect();
        hidden.push(QWEN4_CANARY_HIDDEN.to_owned());
        let same = json!({
            "schema":"cuteafd.qwen4_moe.native-same-length/1", "passed":true,"finite":true,
            "input_length":512,"head_rows":512,"rows":511,"vocab":QWEN4_VOCAB,
            "tokens_sha256":QWEN4_CANARY_TOKENS,"hidden_sha256":QWEN4_CANARY_HIDDEN,
            "logits_sha256":QWEN4_CANARY_LOGITS,"layer_hidden_sha256":hidden,
            "argmax_disagreements":0,"kl":0,"relative_logit_l2":0,
            "set_sha256":set,"arithmetic_path_sha256":source["arithmetic_path_sha256"],
            "source_pin_sha256":source_hash,"router_l22_sha256":hash("router")
        });
        // The two longest ids have the reverse lexical order of their actual
        // ordinals: only the first frozen ordinal may be selected.
        let mut windows = serde_json::Map::new();
        let mut files = Vec::new();
        for ordinal in 0..64 {
            let (id, length) = match ordinal {
                0 => ("legacy".to_owned(), 513u64),
                1 => ("z-long".to_owned(), 4096),
                2 => ("a-long".to_owned(), 4096),
                _ => (format!("window-{ordinal}"), 576),
            };
            files.push(json!({"window":id}));
            windows.insert(id.clone(), json!({
                "id":id,"ordinal":ordinal,"input_length":length,"head_rows":length,"completed_layers":40,
                "score_from":length-512,"tokens_sha256":hash(&format!("{id}-tokens")),
                "roles_sha256":hash(&format!("{id}-roles")),"positions_sha256":hash(&format!("{id}-positions")),
                "logits_sha256":hash(&format!("{id}-logits")),"dtype":"<f4","shape":[512,QWEN4_VOCAB],
                "bytes":QWEN4_WINDOW_BYTES,"path":format!("{id}.bin")
            }));
        }
        let w = &windows["z-long"];
        let active = 4096-2051;
        let sparse_layers: Vec<_> = (3..40).step_by(4).map(|layer| {
            let descriptor = |name: &str, shape: &[u64], dtype: &str, width: u64| {
                let path = format!("native-fit/layer{layer}/{name}.bin");
                json!({"path":path,"shape":shape,"dtype":dtype,
                    "bytes":shape.iter().product::<u64>()*width,"sha256":hash(&path)})
            };
            json!({"layer":layer,"active_rows":active,"first_position":2051,"optimal":true,"causal":true,
                "finite":true,"boundary_tie_rows":0,"files":{
                    "scores":descriptor("scores",&[active,1024],"<f4",4),
                    "indices":descriptor("indices",&[active,2051],"<i4",4),
                    "attention":descriptor("attention",&[active,16,256],"<f4",4),
                    "cutoffs":descriptor("cutoffs",&[active,3],"<f8",8)}})
        }).collect();
        let cast_layers: Vec<_> = (0..40).map(|i| json!({"layer":i,"dtype":"float32","float_outputs":1})).collect();
        let fit = json!({
            "schema":"cuteafd.qwen4_moe.native-fit/1","passed":true,"window_id":"z-long","input_length":4096,
            "tie_ids":["z-long","a-long"],"set_sha256":set,"arithmetic_path_sha256":source["arithmetic_path_sha256"],
            "source_pin_sha256":source_hash,"tokens_sha256":w["tokens_sha256"],"logits_sha256":w["logits_sha256"],
            "completed_layers":40,"seconds":4096,"seconds_per_input_token":1,"input_tokens_per_second":1,
            "artifacts":{"window_meta":hash("window-meta"),"tokens":hash("tokens"),"cast":hash("cast"),
                "sparse":hash("sparse"),"cast_observations":hash("cast-observations")},
            "resources":{"peak_allocated_bytes":1,"peak_reserved_bytes":1,"peak_rss_bytes":1,
                "min_mem_available_kib":1,"head_seconds":1,"logits_bytes":QWEN4_WINDOW_BYTES}
        });
        let proof = json!({
            "schema":QWEN4_NATIVE_SCHEMA,"family":"qwen4_moe","checkpoint":QWEN4_MOE_ROOT,"set_sha256":set,
            "snapshot_identity":identity,"arithmetic_path_sha256":source["arithmetic_path_sha256"],
            "cast_ledger_sha256":source["cast_ledger_sha256"],"completed_layers":40,"passed":true,"metric_spec":QWEN4_METRIC_SPEC,
            "limits":{"argmax_disagreements":0,"kl_max":1e-6,"relative_logit_l2_max":1e-4},
            "same_length_replay":same,"cross_length_agreement":cross,"longest_window_fit":fit,
            "native_sparse_qsa":{"schema":"cuteafd.qwen4_moe.native-sparse-qsa/1","passed":true,"window_id":"z-long",
                "input_length":4096,"tokens_sha256":w["tokens_sha256"],"deterministic_algorithms":true,
                "selector":"vendor-topk","layers":sparse_layers},
            "cast_trace":{"schema":"cuteafd.qwen4_moe.native-cast/1","passed":true,"window_id":"z-long","input_length":4096,
                "tokens_sha256":w["tokens_sha256"],"ledger_sha256":source["cast_ledger_sha256"],"layers":cast_layers},
            "windows":windows
        });
        let qualification = json!({
            "schema":"cuteafd.fidelity.qualification/1","kind":"reference","qualifies":true,"engine_parity":false,
            "geometry":QWEN4_NATIVE_GEOMETRY,"set_sha256":set,"scored_tokens":32768,"nll":1,
            "reference_provenance":provenance,"native_f32_qualification":proof,
            "reference_validation":{"schema":"cuteafd.fidelity.reference-validation/1","passed":true,"engine_parity":false,
                "set_sha256":set,"geometry":QWEN4_NATIVE_GEOMETRY,"scored_tokens":32768,"nll":1,
                "native_f32_qualification_sha256":digest(&serde_json::to_vec(&proof).unwrap()),
                "golden_seal_sha256":hash("golden-seal"),"full_seal_sha256":hash("full-seal")}
        });
        let manifest = json!({
            "family":"qwen4_moe","checkpoint":QWEN4_MOE_ROOT,"text_checkpoint":QWEN4_MOE_ROOT,
            "root_checkpoint":{"id":QWEN4_MOE_ROOT,"revision":QWEN4_MOE_SCORING_SOURCE_REVISION},
            "set_sha256":set,"vocab":QWEN4_VOCAB,"files":files,
            "reference_execution":{"geometry":QWEN4_NATIVE_GEOMETRY,"tiling":false,"head":"full-length"}
        });
        (qualification, manifest)
    }

    // In-memory metadata-only counterpart to the /4 own-text package;
    // no hosted receipt, actual request, tensor, or reference publication.
    fn qwen4_wire_free_metadata_fixture() -> (Value, Value, Value) {
        use super::*;
        let (mut qualification, mut manifest) = qwen4_native_metadata_fixture();
        let provenance = &mut qualification["reference_provenance"];
        let mut source = provenance["source_pin"].clone();
        source.as_object_mut().unwrap().extend(json!({
            "generation_identity_schema":QWEN4_HOSTED_WIRE_FREE_SCHEMA,
            "generation_route":"openrouter-visible-text-native-local-render-wire-tool-free",
            "hosted_usage_matching":"exact-wire-tool-free-visible-native-segments",
            "hosted_fixture_tool_policy":"none-wire-tool-free","hosted_context_turn_limit":0,
            "hosted_context_used_count":0,"hosted_visible_used_count":53,"hosted_used_count":53,"hosted_receipt_count":53,
            "hosted_trim_rule":"proved-native-trailing-ascii-layout-prefix",
            "hosted_trim_whitelist_sha256":"899f8d91f6f0d4cc94d434ea46b94aa3d8e46ab4fb6e459bfbbec16236472772",
            "hosted_trim_bound":"raw-provider-request-cap-only-nonempty-retained",
            "hosted_trimmed_length_used_count":0
        }).as_object().unwrap().clone());
        let ids = [('a',26),('b',12),('d',6),('e',9)].into_iter()
            .flat_map(|(block,count)| (0..count).map(move |i| format!("{block}{i:02}")));
        let cases: Vec<_> = ids.map(|id| json!({
            "id":id,"body_sha256":digest(format!("fixture-body-{id}").as_bytes()),
            "ordered_request_sha256":digest(format!("fixture-request-{id}").as_bytes()),
            "native_prompt_ids_sha256":digest(format!("fixture-prompt-{id}").as_bytes()),
            "native_prompt_tokens":1000,"bucket":"0-2K"
        })).collect();
        let deviation = json!({
            "schema":"cuteafd.qwen4_moe.hosted-wire-tool-free-deviation/1","id":QWEN4_WIRE_FREE_DEVIATION_ID,
            "fixture_inventory_sha256":source["hosted_fixture_inventory_sha256"],
            "fixture_adapter_sha256":source["hosted_fixture_adapter_sha256"],
            "native_tokenizer_sha256":provenance["snapshot_identity"]["tokenizer_sha256"],"cases":cases
        });
        let mut version = json!({
            "id":QWEN4_WIRE_FREE_DEVIATION_ID,"max_turns_per_window":1,"wire_tool_policy":"none-wire-tool-free",
            "scored_end":"last-512-native-positions","trailing_context":"standard-v2-exact-context",
            "json_validity":"provenance-only","deviation_manifest_sha256":qwen4_recipe_digest(&deviation).unwrap()
        });
        version["sha256"] = json!(qwen4_recipe_digest(&version).unwrap());
        source["hosted_deviation_manifest_sha256"] = version["deviation_manifest_sha256"].clone();
        source["hosted_recipe_identity_sha256"] = version["sha256"].clone();
        let mut arm = json!({
            "checkpoint":QWEN4_MOE_ROOT,"text_source":"api","endpoint":"https://openrouter.ai/api/v1/chat/completions",
            "model_id":source["hosted_model"],"wire_order":"request"
        });
        for key in QWEN4_HOSTED_FIELDS.iter().chain(QWEN4_HOSTED_CONTEXT_FIELDS)
            .chain(QWEN4_HOSTED_TRIM_FIELDS).chain(QWEN4_HOSTED_WIRE_FREE_FIELDS) {
            arm[*key] = source[*key].clone();
            provenance["gates"][*key] = source[*key].clone();
        }
        for key in QWEN4_HOSTED_RECEIPTS.iter().chain(QWEN4_HOSTED_CONTEXT_RECEIPTS)
            .chain(QWEN4_HOSTED_TRIM_RECEIPTS) {
            provenance["gates"][*key] = source[*key].clone();
        }
        let windows: Vec<_> = cases.iter().map(|v| json!({"id":v["id"],"bucket":v["bucket"]})).collect();
        let panel = json!({
            "checkpoint":QWEN4_MOE_ROOT,"generation_arm":arm,
            "text_source_declaration":{"scored_checkpoint":QWEN4_MOE_ROOT,"text_checkpoint":QWEN4_MOE_ROOT,
                "source_kind":"official_api","relationship":"hosted_same_model_unverified_revision_precision",
                "evidence":{"hosted_policy_sha256":arm["hosted_policy_sha256"],"hosted_model":arm["hosted_model"],
                "hosted_provider":arm["hosted_provider"],"hosted_response_model":arm["hosted_response_model"],
                "hosted_usage_matching":arm["hosted_usage_matching"]}},
            "version":"fixture-hosted-wire-tool-free-ad-1",
            "tokenizer_sha256":deviation["native_tokenizer_sha256"],
            "recipe":{"version":version,"deviation_manifest":deviation},"windows":windows
        });
        manifest["recipe_deviation"] = qwen4_wire_free_public_deviation(&source);
        let source_hash = digest(&serde_json::to_vec(&source).unwrap());
        provenance["source_pin"] = source;
        let proof = &mut qualification["native_f32_qualification"];
        for key in ["same_length_replay","longest_window_fit"] {
            proof[key]["source_pin_sha256"] = json!(source_hash);
        }
        let proof_hash = digest(&serde_json::to_vec(proof).unwrap());
        qualification["reference_validation"]["native_f32_qualification_sha256"] = json!(proof_hash);
        (qualification,manifest,panel)
    }

    #[test]
    fn qwen4_wire_free_generation_and_recipe_identity_are_exclusive() {
        use super::*;
        let (q,m,panel) = qwen4_wire_free_metadata_fixture();
        let source = &q["reference_provenance"]["source_pin"];
        let gates = &q["reference_provenance"]["gates"];
        assert!(qwen4_moe_generation_identity_sources(source,gates));
        assert!(qwen4_generation_panel_matches(source,&panel));
        assert!(qwen4_hosted_recipe_matches(source,&panel));
        assert_eq!(qualification_label(&q,&m).unwrap(),"reference");
        qwen4_check_proof_bytes(&serde_json::to_vec(&q).unwrap(),&q).unwrap();
        let dataset = dataset_identity(&q,&m,"fixture/repo",&"a".repeat(40),"fixture").unwrap();
        assert_eq!(dataset["qualification"],"reference");
        assert_eq!(dataset["recipe_deviation"],m["recipe_deviation"]);
        assert_eq!(recipe_deviation_note(&dataset),Some("hosted-wire-tool-free-ad/1 (A/D cross-family non-comparable)"));
        let (old,old_m) = qwen4_native_metadata_fixture();
        let ordinary = dataset_identity(&old,&old_m,"fixture/repo",&"a".repeat(40),"fixture").unwrap();
        assert!(ordinary.get("recipe_deviation").is_none());
        assert!(recipe_deviation_note(&ordinary).is_none());

        for (key,value) in [
            ("hosted_context_used_count",json!(1)),("hosted_context_turn_limit",json!(1)),
            ("hosted_context_used_count",json!(false)),("hosted_visible_used_count",json!(52)),
            ("hosted_used_count",json!(54)),("hosted_receipt_count",json!(54)),
            ("hosted_trimmed_length_used_count",json!(54)),("hosted_trimmed_length_used_count",json!(-1)),
            ("hosted_fixture_tool_policy",json!("read-file-list-dir-only-single-call")),
            ("hosted_fixture_inventory_sha256",json!("invalid")),("hosted_fixture_adapter_sha256",json!("invalid")),
            ("hosted_deviation_manifest_sha256",json!("invalid")),("hosted_recipe_identity_sha256",json!("invalid")),
            ("hosted_usage_matching",json!("exact-visible-and-structured-public-fixture-context-only")),
            ("generation_route",json!("openrouter-visible-text-native-local-render-with-public-fixture-context")),
        ] {
            let mut changed = source.clone();
            changed[key] = value.clone();
            let mut changed_gates = gates.clone();
            changed_gates[key] = value;
            assert!(!qwen4_moe_generation_identity_sources(&changed,&changed_gates),"{key}");
            assert!(!qwen4_moe_generation_identity_sources(source,&changed_gates),"{key}");
        }
        for key in QWEN4_HOSTED_WIRE_FREE_FIELDS {
            let mut changed = source.clone();
            changed.as_object_mut().unwrap().remove(*key);
            assert!(!qwen4_moe_generation_identity_sources(&changed,gates),"{key}");
            let mut changed = panel.clone();
            changed["generation_arm"][*key] = json!("f".repeat(64));
            assert!(!qwen4_generation_panel_matches(source,&changed),"{key}");
        }
        for key in QWEN4_HOSTED_RECEIPTS.iter().chain(QWEN4_HOSTED_CONTEXT_RECEIPTS).chain(QWEN4_HOSTED_TRIM_RECEIPTS) {
            let mut changed = panel.clone();
            changed["generation_arm"][*key] = json!(0);
            assert!(!qwen4_generation_panel_matches(source,&changed),"{key}");
        }
        for field in ["tools","tool_choice","response_format","tool_calls"] {
            let mut changed = panel.clone();
            changed["generation_arm"][field] = Value::Null;
            assert!(!qwen4_generation_panel_matches(source,&changed),"{field}");
        }
        let mut all_missing = source.clone();
        let mut gates_missing = gates.clone();
        for count in ["hosted_visible_used_count","hosted_used_count","hosted_receipt_count"] {
            all_missing[count]=json!(52); gates_missing[count]=json!(52);
        }
        assert!(!qwen4_moe_generation_identity_sources(&all_missing,&gates_missing));

        // Even if a caller mixes the old Standard-v2 version into the new
        // object (or vice versa), neither schema can accept the other.
        let old_source = &old["reference_provenance"]["source_pin"];
        assert!(!qwen4_generation_panel_matches(old_source,&panel));
        assert!(!qwen4_hosted_recipe_matches(old_source,&panel));
        let mut standard = panel.clone();
        standard["recipe"]["version"] = json!({"id":"own-text-v2","sha256":QWEN4_STANDARD_V2_RECIPE_SHA256});
        standard["recipe"].as_object_mut().unwrap().remove("deviation_manifest");
        standard["version"] = json!("fixture-v2");
        assert!(qwen4_hosted_recipe_matches(old_source,&standard));
        assert!(!qwen4_hosted_recipe_matches(source,&standard));
        let mut reverse = standard.clone();
        reverse["recipe"]["version"]["sha256"] = panel["recipe"]["version"]["sha256"].clone();
        assert!(!qwen4_hosted_recipe_matches(old_source,&reverse));
        // Keep the /4 recipe but replace only its hash by a normal v2 hash.
        let mut changed = panel.clone();
        changed["recipe"]["version"]["sha256"] = standard["recipe"]["version"]["sha256"].clone();
        assert!(!qwen4_hosted_recipe_matches(source,&changed));
        let mut changed = panel.clone();
        changed["version"] = json!("fixture-v2");
        assert!(!qwen4_hosted_recipe_matches(source,&changed));
        let mut changed = panel.clone();
        changed["recipe"]["deviation_manifest"]["cases"][0]["body_sha256"] = json!("d".repeat(64));
        assert!(!qwen4_hosted_recipe_matches(source,&changed));
        let mut changed = m.clone();
        changed["recipe_deviation"]["cross_family_incomparable_blocks"] = json!(["A"]);
        assert!(qualification_label(&q,&changed).is_err());
        let mut changed = m.clone();
        changed["recipe_deviation"]["recipe_identity_sha256"] = json!("b".repeat(64));
        assert!(qualification_label(&q,&changed).is_err());
        let mut changed = m.clone();
        changed.as_object_mut().unwrap().remove("recipe_deviation");
        assert!(qualification_label(&q,&changed).is_err());
        let mut old_m = old_m;
        old_m["recipe_deviation"] = m["recipe_deviation"].clone();
        assert!(qualification_label(&old,&old_m).is_err());
        let mut unrelated = m;
        unrelated["family"] = json!("other");
        assert!(qualification_label(&q,&unrelated).is_err());
    }

    // In-memory protocol metadata only; explicitly *not* the equivalence
    // evidence or a digest the real loader can trust. The fixture's digest
    // is injected only into the test call, never the compiled trust anchor.
    fn qwen4_equivalence_metadata_fixture() -> (Value, Value) {
        let (mut q, m, _) = qwen4_wire_free_metadata_fixture();
        let provenance = &mut q["reference_provenance"];
        provenance["harness_commit"] = json!("87e808c09d1a82525981555b92eba2595dc58d82");
        let source = &mut provenance["source_pin"];
        source["arithmetic_path_sha256"] = json!("81f0c8459819a3bd2a14817a7afdbd85697c197826725197235b17569f00e066");
        source["lfs_lock_sha256"] = json!("50244a27bbac855e7a335b5c2d088cfdd3de0f67359df74c83127b93cc02cc02");
        let arithmetic = source["arithmetic_path_sha256"].clone();
        let source_hash = digest(&serde_json::to_vec(source).unwrap());
        let proof = &mut q["native_f32_qualification"];
        proof["arithmetic_path_sha256"] = arithmetic.clone();
        for key in ["same_length_replay","longest_window_fit"] {
            proof[key]["source_pin_sha256"] = json!(source_hash);
            proof[key]["arithmetic_path_sha256"] = arithmetic.clone();
        }
        let proof_hash = digest(&serde_json::to_vec(proof).unwrap());
        q["reference_validation"]["native_f32_qualification_sha256"] = json!(proof_hash);
        (q,m)
    }

    fn qwen4_protocol_certificate(q: &Value) -> Value {
        use super::*;
        let p = &q["reference_provenance"];
        let s = &p["source_pin"];
        let identity = &p["snapshot_identity"];
        // These opaque fixture labels are not measured hashes.
        let fixture_hash = |name: &str| digest(format!("protocol-only:{name}").as_bytes());
        json!({
            "schema":"cuteafd.qwen4_moe.non-mtp-equivalence/1","checkpoint":QWEN4_MOE_ROOT,
            "scoring_source_revision":QWEN4_MOE_SCORING_SOURCE_REVISION,"target_root_revision":QWEN4_MOE_TARGET_ROOT_REVISION,
            "scorer_source_commit":p["harness_commit"],"arithmetic_path_sha256":s["arithmetic_path_sha256"],
            "scoring_source_pin_sha256":q["native_f32_qualification"]["longest_window_fit"]["source_pin_sha256"],
            "scoring_lfs_lock_sha256":s["lfs_lock_sha256"],"config_sha256":identity["config_sha256"],
            "tokenizer_sha256":identity["tokenizer_sha256"],"tokenizer_files":identity["tokenizer_files"],
            "tensor_index_sha256":"0e83dee470bca51ebfd44394ac57cd7136e3ce497660af7c47c171348242e947",
            "scoring_headers_sha256":s["headers_sha256"],"target_headers_sha256":s["headers_sha256"],
            "scoring_lfs_inventory_sha256":s["payload_inventory_sha256"],
            "target_lfs_inventory_sha256":"075acef89cee79f630e43fbce88f036a809d3a46eb81627c244e7dbc2cdb62ec",
            "read_set_sha256":"39f5fcf522ee9134948fd94e6d7ef7a967b0028adc7db248fd33342aea44ef0b",
            "evidence_manifest_sha256":fixture_hash("evidence-manifest"),
            "changed_mtp_names_sha256":"20c1434311dfe591366e00420920a9ff59a5f99be2d2e897796f5a583b902b34",
            "counts":{"total_tensors":1466,"non_mtp_tensors":1435,"checked_changed_shard_non_mtp":1207,
                "identical_blob_non_mtp":228,"scorer_read_tensors":1102,"excluded_mtp_tensors":31,"changed_mtp_tensors":31},
            "passed":true
        })
    }

    fn qwen4_attach_protocol_certificate(q: &mut Value, m: &mut Value, cert: Value) -> String {
        use super::*;
        let hash = qwen4_recipe_digest(&cert).unwrap();
        for v in [&mut *q,&mut *m] {
            v["scoring_source_revision"] = json!(QWEN4_MOE_SCORING_SOURCE_REVISION);
            v["target_root_revision"] = json!(QWEN4_MOE_TARGET_ROOT_REVISION);
            v["root_equivalence_sha256"] = json!(hash);
        }
        q["root_equivalence"] = cert;
        m["root_checkpoint"]["revision"] = json!(QWEN4_MOE_TARGET_ROOT_REVISION);
        hash
    }

    #[test]
    fn qwen4_c93_certified_target_preserves_c06_scoring_lineage() {
        use super::*;
        let (old, old_m) = qwen4_equivalence_metadata_fixture();
        assert_eq!(qualification_label(&old,&old_m).unwrap(),"reference");
        let old_source_bytes = serde_json::to_vec(&old["reference_provenance"]["source_pin"]).unwrap();
        let old_proof_bytes = serde_json::to_vec(&old["native_f32_qualification"]).unwrap();
        let cert = qwen4_protocol_certificate(&old);
        let mut q=old.clone();
        let mut m=old_m.clone();
        let expected=qwen4_attach_protocol_certificate(&mut q,&mut m,cert.clone());
        // The full old native proof and raw source-pin checks still run.
        assert_eq!(qualification_label_with_equivalence(&q,&m,Some(&expected)).unwrap(),"reference");
        assert!(qualification_label(&q,&m).is_err(),"protocol fixture is not the real pinned certificate");
        qwen4_check_proof_bytes(&serde_json::to_vec(&q).unwrap(),&q).unwrap();
        assert_eq!(serde_json::to_vec(&q["reference_provenance"]["source_pin"]).unwrap(),old_source_bytes);
        assert_eq!(serde_json::to_vec(&q["native_f32_qualification"]).unwrap(),old_proof_bytes);
        assert_eq!(q["reference_validation"],old["reference_validation"]);
        assert_eq!(q["reference_provenance"]["snapshot_identity"]["snapshot_revision"],QWEN4_MOE_SCORING_SOURCE_REVISION);
        assert_eq!(m["root_checkpoint"]["revision"],QWEN4_MOE_TARGET_ROOT_REVISION);

        for key in ["root_equivalence","root_equivalence_sha256","scoring_source_revision","target_root_revision"] {
            let mut changed=q.clone();
            changed.as_object_mut().unwrap().remove(key);
            assert!(qualification_label_with_equivalence(&changed,&m,Some(&expected)).is_err(),"{key}");
        }
        for key in ["root_equivalence_sha256","scoring_source_revision","target_root_revision"] {
            let mut changed=m.clone();
            changed.as_object_mut().unwrap().remove(key);
            assert!(qualification_label_with_equivalence(&q,&changed,Some(&expected)).is_err(),"{key}");
        }
        assert!(qualification_label_with_equivalence(&q,&m,None).is_err());
        assert!(qualification_label_with_equivalence(&q,&m,Some(&"0".repeat(64))).is_err());
        let mut changed_m=m.clone();
        changed_m["root_checkpoint"]["revision"]=json!(QWEN4_MOE_SCORING_SOURCE_REVISION);
        assert!(qualification_label_with_equivalence(&q,&changed_m,Some(&expected)).is_err());
        changed_m["root_checkpoint"]["revision"]=json!("a".repeat(40));
        assert!(qualification_label_with_equivalence(&q,&changed_m,Some(&expected)).is_err());
        let mut changed_m=m.clone();
        changed_m["root_equivalence"]=cert.clone();
        assert!(qualification_label_with_equivalence(&q,&changed_m,Some(&expected)).is_err());
        let mut changed=q.clone();
        changed["reference_provenance"]["source_pin"]["revision"]=json!(QWEN4_MOE_TARGET_ROOT_REVISION);
        assert!(qualification_label_with_equivalence(&changed,&m,Some(&expected)).is_err(),"do not relabel physical source");
        let mut changed=q.clone();
        changed["reference_provenance"]["snapshot_identity"]["snapshot_revision"]=json!(QWEN4_MOE_TARGET_ROOT_REVISION);
        assert!(qualification_label_with_equivalence(&changed,&m,Some(&expected)).is_err(),"do not relabel scoring snapshot");
        let mut changed=q.clone();
        changed["native_f32_qualification"]["snapshot_identity"]["snapshot_revision"]=json!(QWEN4_MOE_TARGET_ROOT_REVISION);
        assert!(qualification_label_with_equivalence(&changed,&m,Some(&expected)).is_err(),"do not relabel native proof");
        for path in ["source_pin","gates"] {
            let mut changed=q.clone();
            changed["reference_provenance"][path]["root_equivalence_sha256"]=json!(expected);
            assert!(qualification_label_with_equivalence(&changed,&m,Some(&expected)).is_err(),"wrong certificate placement");
        }
        let mut changed=q.clone();
        changed["reference_provenance"]["harness_commit"]=json!("b".repeat(40));
        assert!(qualification_label_with_equivalence(&changed,&m,Some(&expected)).is_err(),"wrong scorer");
        let mut mixed=old.clone();
        mixed["root_equivalence"]=cert.clone();
        assert!(qualification_label_with_equivalence(&mixed,&old_m,Some(&expected)).is_err(),"historical mixing");
        let (mut ordinary, ordinary_m)=kimi_reference_qualification();
        ordinary["root_equivalence_sha256"]=json!(expected);
        assert!(qualification_label_with_equivalence(&ordinary,&ordinary_m,Some(&expected)).is_err(),"cross-family mixing");

        // Recompute an injected digest on each semantically invalid metadata
        // object so a mere hash mismatch cannot hide an untested field.
        for (key,value) in [
            ("schema",json!("unknown")),("checkpoint",json!("other/model")),
            ("scoring_source_revision",json!(QWEN4_MOE_TARGET_ROOT_REVISION)),
            ("target_root_revision",json!(QWEN4_MOE_SCORING_SOURCE_REVISION)),
            ("scorer_source_commit",json!("f".repeat(40))),
            ("scoring_source_pin_sha256",json!("a".repeat(64))),
            ("arithmetic_path_sha256",json!("a".repeat(64))),
            ("scoring_lfs_lock_sha256",json!("a".repeat(64))),
            ("config_sha256",json!("a".repeat(64))),("tokenizer_sha256",json!("a".repeat(64))),
            ("tokenizer_files",json!({})),("tensor_index_sha256",json!("a".repeat(64))),
            ("target_headers_sha256",json!("a".repeat(64))),
            ("scoring_headers_sha256",json!("a".repeat(64))),
            ("scoring_lfs_inventory_sha256",json!("a".repeat(64))),
            ("target_lfs_inventory_sha256",json!("a".repeat(64))),
            ("read_set_sha256",json!("a".repeat(64))),
            ("changed_mtp_names_sha256",json!("a".repeat(64))),
            ("evidence_manifest_sha256",json!("invalid")),("counts",json!({})),("passed",json!(false)),
            ("extra_field",Value::Null),
        ] {
            let mut bad=cert.clone(); bad[key]=value;
            let mut changed=old.clone(); let mut changed_m=old_m.clone();
            let resealed=qwen4_attach_protocol_certificate(&mut changed,&mut changed_m,bad);
            assert!(qualification_label_with_equivalence(&changed,&changed_m,Some(&resealed)).is_err(),"{key}");
        }
    }

    #[test]
    fn qwen4_wire_free_recipe_canonical_case_shape_cannot_be_resealed() {
        use super::*;
        // Exercise canonical sorting independently of fixture-generated hashes.
        assert_eq!(qwen4_recipe_digest(&json!({"z":1,"a":{"z":2,"b":3}})).unwrap(),
            digest(br#"{"a":{"b":3,"z":2},"z":1}"#));
        let (q,_,panel) = qwen4_wire_free_metadata_fixture();
        let source = &q["reference_provenance"]["source_pin"];
        for (pointer,value) in [
            ("/cases/0/native_prompt_tokens",json!(0)), ("/cases/0/native_prompt_tokens",json!(true)),
            ("/cases/0/id",json!("a01")),("/cases/0/bucket",json!("8-16K")),
            ("/cases/0/ordered_request_sha256",json!("invalid")),
        ] {
            // Recompute both hashes so these test the case checks, not just
            // the digest comparison. No real evidence is forged/published.
            let mut changed = panel.clone();
            *changed["recipe"]["deviation_manifest"].pointer_mut(pointer).unwrap() = value;
            let digest = qwen4_recipe_digest(&changed["recipe"]["deviation_manifest"]).unwrap();
            let version = &mut changed["recipe"]["version"];
            version["deviation_manifest_sha256"] = json!(digest);
            version.as_object_mut().unwrap().remove("sha256");
            let recipe_hash = qwen4_recipe_digest(version).unwrap();
            version["sha256"] = json!(recipe_hash);
            let mut resealed = source.clone();
            resealed["hosted_deviation_manifest_sha256"] = json!(digest);
            resealed["hosted_recipe_identity_sha256"] = json!(recipe_hash);
            assert!(!qwen4_hosted_recipe_matches(&resealed,&changed),"{pointer}");
        }
    }

    #[test]
    fn qwen4_native_full_metadata_dispatch_and_guards() {
        use super::*;
        let (qualification, manifest) = qwen4_native_metadata_fixture();
        qwen4_native_qualification(&qualification,&manifest,None).unwrap();
        assert_eq!(qualification_label(&qualification,&manifest).unwrap(),"reference");
        qwen4_check_proof_bytes(&serde_json::to_vec(&qualification).unwrap(),&qualification).unwrap();
        let invalid = |q: &Value, expected: &str| {
            let error = qualification_label(q,&manifest).unwrap_err().to_string();
            assert!(error.contains(expected), "{error} not {expected}");
        };
        // Each mutation preserves unrelated metadata and reaches its intended
        // guard instead of being rejected by an earlier missing source pin.
        let proof_key = "native_f32_qualification";
        for (pointer, value, expected) in [
            ("/same_length_replay/tokens_sha256",json!("a".repeat(64)),"invalid native F32 proof"),
            ("/same_length_replay/logits_sha256",json!("a".repeat(64)),"invalid native F32 proof"),
            ("/same_length_replay/layer_hidden_sha256/39",json!("a".repeat(64)),"invalid native F32 proof"),
            ("/same_length_replay/layer_hidden_sha256",json!(vec!["a".repeat(64);39]),"invalid native F32 proof"),
            ("/same_length_replay/argmax_disagreements",json!(1),"invalid native F32 proof"),
            ("/same_length_replay/kl",json!(1e-12),"invalid native F32 proof"),
            ("/limits/kl_max",json!(1e-5),"invalid native F32 proof"),
            ("/limits/relative_logit_l2_max",json!(1e-3),"invalid native F32 proof"),
            ("/limits/argmax_disagreements",json!(1),"invalid native F32 proof"),
            ("/cross_length_agreement/kl",json!(1.000001e-6),"invalid native F32 proof"),
            ("/cross_length_agreement/relative_logit_l2",json!(1.000001e-4),"invalid native F32 proof"),
            ("/completed_layers",json!(39),"invalid native F32 proof"),
            ("/native_sparse_qsa/selector",json!("other"),"native sparse QSA selector differs"),
            ("/native_sparse_qsa/layers/0/layer",json!(4),"native sparse QSA layer status differs"),
            ("/cast_trace/layers/39/dtype",json!("bfloat16"),"incomplete native cast trace"),
            ("/cast_trace/ledger_sha256",json!("a".repeat(64)),"incomplete native cast trace"),
            ("/windows/legacy/ordinal",json!(1),"invalid native window receipt"),
            ("/windows/legacy/shape",json!([511,QWEN4_VOCAB]),"invalid native window receipt"),
            ("/windows/legacy/bytes",json!(QWEN4_WINDOW_BYTES-4),"invalid native window receipt"),
            ("/windows/legacy/path",json!("a-long.bin"),"invalid native window receipt"),
        ] {
            let mut changed = qualification.clone();
            *changed[proof_key].pointer_mut(pointer).unwrap() = value;
            invalid(&changed, expected);
        }
        let mut changed = qualification.clone();
        let same = &mut changed[proof_key]["same_length_replay"];
        // Bind the changed hidden hash to the last layer too, specifically
        // exercising the pinned final canary hash rather than just equality.
        same["hidden_sha256"] = json!("f".repeat(64));
        same["layer_hidden_sha256"][39] = same["hidden_sha256"].clone();
        invalid(&changed,"invalid native F32 proof");
        for (key, expected) in [
            ("native_sparse_qsa","incomplete native sparse QSA layer coverage"),
            ("cast_trace","incomplete native cast trace"),
        ] {
            let mut changed = qualification.clone();
            changed[proof_key][key]["layers"].as_array_mut().unwrap().pop();
            invalid(&changed,expected);
        }
        let mut changed = qualification.clone();
        let p = &mut changed[proof_key];
        let w = p["windows"]["a-long"].clone();
        for receipt in ["longest_window_fit","native_sparse_qsa","cast_trace"] {
            p[receipt]["window_id"] = json!("a-long");
            p[receipt]["tokens_sha256"] = w["tokens_sha256"].clone();
        }
        p["longest_window_fit"]["logits_sha256"] = w["logits_sha256"].clone();
        invalid(&changed,"native fit did not select first frozen longest window");
        let mut changed = qualification.clone();
        changed["reference_provenance"]["source_pin"]["legacy_context_sha256"] = json!("a".repeat(64));
        invalid(&changed,"incomplete Qwen4 native F32 source/validation provenance");
    }

    #[test]
    fn qwen4_native_legacy_context_requires_pinned_manifest_and_window_provenance() {
        use super::*;
        // An authentic checked-in all-context window reused only to exercise
        // the parser; no Qwen4 reference token or tensor data is invented.
        let panel: Value = serde_json::from_str(include_str!("../../../../set/deepseek_v41/v2_20261005/windows.json")).unwrap();
        let mut raw = panel["windows"][0].clone();
        assert_eq!(raw["id"],"legacy");
        raw["tokens"].as_array_mut().unwrap().truncate(513);
        raw["roles"].as_array_mut().unwrap().truncate(513);
        raw["score_from"] = json!(1);
        raw["provenance"]["sha256"] = json!(QWEN4_LEGACY_CONTEXT_SHA256);
        let (mut qual, manifest) = qwen4_native_metadata_fixture();
        let w = &mut qual["native_f32_qualification"]["windows"]["legacy"];
        w["tokens_sha256"] = json!(digest(&serde_json::to_vec(&raw["tokens"]).unwrap()));
        w["roles_sha256"] = json!(digest(&serde_json::to_vec(&raw["roles"]).unwrap()));
        w["positions_sha256"] = json!(digest(&serde_json::to_vec(&(1..513).collect::<Vec<_>>()).unwrap()));
        parse_panel_window(&raw,&qual,&manifest).unwrap();
        let mut wrong = raw.clone();
        wrong["provenance"]["sha256"] = json!("a".repeat(64));
        assert!(parse_panel_window(&wrong,&qual,&manifest).unwrap_err().to_string().contains("legacy context differs"));
        // Both the independent anchor and the link back to source_pin matter.
        qual["reference_provenance"]["source_pin"]["legacy_context_sha256"] = wrong["provenance"]["sha256"].clone();
        for candidate in [&raw,&wrong] {
            assert!(parse_panel_window(candidate,&qual,&manifest).unwrap_err().to_string().contains("legacy context differs"));
        }
    }

    #[test]
    fn qwen4_native_window_token_and_role_digests_are_not_summary_only() {
        use super::*;
        // Reuse an authentic checked-in window solely to exercise metadata
        // parsing/digest checks. This is not Qwen4 text or a qualifying fixture.
        let panel: Value = serde_json::from_str(include_str!("../../../../set/deepseek_v41/v2_20261005/windows.json")).unwrap();
        let raw = panel["windows"].as_array().unwrap().iter()
            .find(|w| w["id"] != "legacy" && w["roles"].as_array().unwrap().iter().any(|r| r == "gen")).unwrap();
        let id = raw["id"].as_str().unwrap();
        let tokens = raw["tokens"].as_array().unwrap();
        let start = raw["score_from"].as_u64().unwrap() as usize;
        let positions: Vec<_> = (start..tokens.len()).collect();
        assert_eq!(positions.len(),512);
        let manifest = json!({"family":"qwen4_moe","vocab":248320});
        let mut qual = json!({"native_f32_qualification":{"windows":{}}});
        qual["native_f32_qualification"]["windows"][id] = json!({
            "input_length":tokens.len(),"score_from":start,
            "tokens_sha256":digest(&serde_json::to_vec(tokens).unwrap()),
            "roles_sha256":digest(&serde_json::to_vec(&raw["roles"]).unwrap()),
            "positions_sha256":digest(&serde_json::to_vec(&positions).unwrap())});
        parse_panel_window(raw,&qual,&manifest).unwrap();
        for field in ["tokens_sha256", "roles_sha256", "positions_sha256", "input_length", "score_from"] {
            let mut wrong = qual.clone();
            wrong["native_f32_qualification"]["windows"][id][field] = Value::Null;
            assert!(parse_panel_window(raw,&wrong,&manifest).is_err(), "{field}");
        }
        let mut changed = raw.clone();
        changed["tokens"][start] = json!((tokens[start].as_u64().unwrap()+1)%248320);
        assert!(parse_panel_window(&changed,&qual,&manifest).is_err());
        let mut changed = raw.clone();
        changed["roles"][start] = json!(if raw["roles"][start] == "ctx" {"gen"} else {"ctx"});
        assert!(parse_panel_window(&changed,&qual,&manifest).is_err());
    }

    #[test]
    fn qwen4_native_raw_descriptors_reject_aliases_and_wrong_extents() {
        use super::*;
        let desc = json!({"path":"prefix_short.f32","shape":[512,248320],"dtype":"<f4",
            "bytes":508559360,"sha256":"e240792885c09e517351a28e24536038a38b2e6122c8d6223adb35059c86b994"});
        let mut paths = std::collections::BTreeSet::new();
        assert!(qwen4_native_raw_descriptor(&desc, &[512,248320], "<f4",&mut paths));
        assert!(!qwen4_native_raw_descriptor(&desc, &[512,248320], "<f4",&mut paths));
        for (key,value) in [("path",json!("../prefix_short.f32")),("bytes",json!(508559359)),
            ("shape",json!([511,248320])),("dtype",json!("<f2")),("sha256",Value::Null)] {
            let mut invalid = desc.clone();
            invalid[key]=value;
            assert!(!qwen4_native_raw_descriptor(&invalid,&[512,248320],"<f4",&mut Default::default()));
        }
    }

    #[test]
    fn qwen4_rejects_index_matching_corrupt_manifest_in_both_loaders() {
        for (revision,config,manifest_sha) in [
            (QWEN_REVISION,QWEN_CONFIG,QWEN_MANIFEST_SHA256),
            (QWEN4_MOE_REVISION,QWEN4_MOE_CONFIG,QWEN4_MOE_MANIFEST_SHA256),
        ] {
            let cache = tempfile::tempdir().unwrap();
            let publication = cache.path().join(REPOSITORY.replace('/', "--")).join(revision);
            let directory = publication.join(config);
            std::fs::create_dir_all(&directory).unwrap();
            // A truncated manifest and an index that endorses its bytes must still fail the independent pin.
            let truncated = b"{";
            std::fs::write(directory.join("manifest.json"), truncated).unwrap();
            let index = json!({"schema": "cuteafd.fidelity.configs/1", "configs": [{
                "name": config, "path": format!("{config}/manifest.json"), "sha256": digest(truncated)
            }]});
            std::fs::write(publication.join("configs.json"), serde_json::to_vec(&index).unwrap()).unwrap();
            assert_eq!(pinned_manifest_sha256(REPOSITORY, revision, config), Some(manifest_sha));
            let cached = load_cached(cache.path(), REPOSITORY, revision, config).unwrap_err();
            let fetched = download(&ureq::Agent::new(), cache.path(), REPOSITORY, revision, config).unwrap_err();
            for error in [cached, fetched] {
                assert_eq!(error.to_string(), "pinned manifest checksum differs");
            }
        }
    }

    /// Optional existing immutable cache, like the generic published cache
    /// walk. Never download or synthesize a target reference in this test.
    #[test]
    fn cached_qwen4_moe_publication_matches_certified_target() {
        let Some(home) = std::env::var_os("HOME") else { return; };
        let cache = PathBuf::from(home).join(".cache/cuteafd/fidelity");
        let Some((reference,manifest_digest,dataset)) =
            load_cached(&cache,REPOSITORY,QWEN4_MOE_REVISION,QWEN4_MOE_CONFIG).unwrap() else { return; };
        assert_eq!(manifest_digest,QWEN4_MOE_MANIFEST_SHA256);
        assert_eq!(reference.windows.len(),64);
        assert_eq!(reference.windows.iter().map(|w| w.positions.len()).sum::<usize>(),32768);
        assert_eq!(dataset["root_checkpoint"]["id"],QWEN4_MOE_ROOT);
        assert_eq!(dataset["root_checkpoint"]["revision"],QWEN4_MOE_TARGET_ROOT_REVISION);
        assert_eq!(dataset["scoring_source_revision"],QWEN4_MOE_SCORING_SOURCE_REVISION);
        assert_eq!(dataset["target_root_revision"],QWEN4_MOE_TARGET_ROOT_REVISION);
        assert_eq!(dataset["root_equivalence_sha256"],QWEN4_ROOT_EQUIVALENCE_SHA256.unwrap());
        assert_eq!(dataset["qualification"],"reference");
        assert!(recipe_deviation_note(&dataset).is_some());
        eprintln!("loaded exact pinned {QWEN4_MOE_CONFIG} at {QWEN4_MOE_REVISION}: c93 target, c06 scoring, 64 windows");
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
        let workers = std::env::var("RUST_TEST_THREADS")
            .ok()
            .and_then(|raw| raw.trim().parse::<usize>().ok())
            .filter(|&n| n > 0)
            .map(|n| n.min(8))
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get().clamp(1, 8)))
            .min(sets.len().max(1));
        let next = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..workers)
                .map(|_| {
                    let sets = &sets;
                    let next = &next;
                    scope.spawn(move || loop {
                        let idx = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if idx >= sets.len() { break; }
                        let root = &sets[idx];
                        let manifest: Value = serde_json::from_slice(&std::fs::read(root.join("manifest.json")).unwrap()).unwrap();
                        let qualification: Value = serde_json::from_slice(&std::fs::read(root.join("qualification.json")).unwrap()).unwrap();
                        if manifest["family"] == "ling3" {
                            // Retired Ling-3.2-flash dataset may still sit in local fidelity caches.
                            assert!(qualification_label(&qualification, &manifest).is_err());
                            continue;
                        }
                        let label = qualification_label(&qualification, &manifest)
                            .unwrap_or_else(|e| panic!("{}: {e}", manifest["config"]));
                        let reference = load(root, &manifest)
                            .unwrap_or_else(|e| panic!("{}: {e}", manifest["config"]));
                        assert!(!reference.windows.is_empty());
                        eprintln!("loaded {}: {label}", manifest["config"]);
                    })
                })
                .collect();
            for handle in handles {
                if let Err(payload) = handle.join() {
                    std::panic::resume_unwind(payload);
                }
            }
        });
    }

    #[test]
    fn hy4_requires_bound_upstream_evidence_through_all_layers() {
        let (mut qualification, mut manifest) = kimi_reference_qualification();
        manifest["family"] = json!("hy4_flash");
        manifest["vocab"] = json!(120832);
        manifest["root_checkpoint"] = json!({"id": HY4_ROOT, "revision": HY4_ROOT_REVISION});
        for path in ["reference_provenance", "prefix_qualification"] {
            qualification[path]["snapshot_identity"]["config_sha256"] = json!(HY4_CONFIG_SHA256);
            qualification[path]["snapshot_identity"]["checkpoint"] = json!(HY4_ROOT);
            qualification[path]["snapshot_identity"]["snapshot_revision"] = json!(HY4_ROOT_REVISION);
        }
        qualification["prefix_qualification"]["vocab"] = json!(120832);
        let provenance = &mut qualification["reference_provenance"];
        provenance["source_identity_provider"] = json!("families.hy4_flash.golden");
        provenance["root_arithmetic"] = json!({"arithmetic": HY4_ARITHMETIC});
        let mut source = json!({"index_sha256": HY4_INDEX_SHA256, "checkpoint": HY4_ROOT, "revision": HY4_ROOT_REVISION,
            "transformers_revision": HY4_UPSTREAM});
        for key in ["model_sha256", "golden_sha256", "sources_sha256", "layer_major_sha256"] {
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
        let mut wrong_root = manifest.clone();
        wrong_root["root_checkpoint"] = json!({"id": HY41_FLASH_ROOT, "revision": HY41_FLASH_ROOT_REVISION});
        assert!(!hy4_reference_sources(&qualification["reference_provenance"], &wrong_root));
        qualification["reference_provenance"]["root_arithmetic"]["arithmetic"] = json!(HY41_FLASH_ARITHMETIC);
        assert!(qualification_label(&qualification, &manifest).is_err());
        qualification["reference_provenance"]["root_arithmetic"]["arithmetic"] = json!(HY4_ARITHMETIC);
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
    fn glm54_reference_requires_its_own_checkpoint_and_official_modeling() {
        let (mut qualification, mut manifest) = kimi_reference_qualification();
        manifest["family"] = json!("glm54");
        manifest["root_checkpoint"] = json!({"id": GLM54_ROOT, "revision": GLM54_ROOT_REVISION});
        for path in ["reference_provenance", "prefix_qualification"] {
            qualification[path]["snapshot_identity"]["checkpoint"] = json!(GLM54_ROOT);
            qualification[path]["snapshot_identity"]["snapshot_revision"] = json!(GLM54_ROOT_REVISION);
        }
        // What families/glm54/golden.py records.
        let mut source = json!({"checkpoint": GLM54_ROOT, "revision": GLM54_ROOT_REVISION});
        for (key, pin) in GLM54_SOURCES { source[key] = json!(pin); }
        for key in ["cast_ledger", "reference_adapter", "golden", "layer_major", "shape_invariant",
            "checkpoint_reader", "fixed_geometry"] {
            source[format!("{key}_sha256")] = json!("d".repeat(64));
        }
        qualification["reference_provenance"]["source_pin"] = source.clone();
        assert_eq!(qualification_label(&qualification, &manifest).unwrap(), "reference");
        let refused = |key: &str, change: &dyn Fn(&mut serde_json::Map<String, Value>)| {
            let mut changed = qualification.clone();
            change(changed["reference_provenance"]["source_pin"].as_object_mut().unwrap());
            assert!(qualification_label(&changed, &manifest).is_err(), "{key}");
        };
        for key in source.as_object().unwrap().keys() {
            refused(key, &|pins| { pins.remove(key); });
            refused(key, &|pins| { pins.insert(key.clone(), json!("0".repeat(63))); });
        }
        // Another file's hash is as well-formed as the pinned one.
        for (key, pin) in GLM54_SOURCES {
            refused(key, &|pins| { pins.insert(key.into(), json!("d".repeat(pin.len()))); });
        }
        let mut other = manifest.clone();
        other["root_checkpoint"]["id"] = json!("zai-org/GLM-5.3-BF16");
        assert!(qualification_label(&qualification, &other).is_err());
    }

    #[test]
    fn ling33_reference_requires_upstream_pins_phase_rounding_and_official_forward() {
        let (mut qualification, mut manifest) = kimi_reference_qualification();
        let root = LING33_ROOT;
        let revision = "dc830a57e4d00d675978946b7a48f33115a6af6c";
        let config = "07e5ab0eed549ee4bb9187ab0abb7e16e205b9ceb536d321abd2f97995095d11";
        manifest["family"] = json!("ling33");
        manifest["vocab"] = json!(157184);
        manifest["root_checkpoint"] = json!({"id": root, "revision": revision});
        for path in ["reference_provenance", "prefix_qualification"] {
            let identity = &mut qualification[path]["snapshot_identity"];
            identity["checkpoint"] = json!(root);
            identity["snapshot_revision"] = json!(revision);
            identity["config_sha256"] = json!(config);
        }
        qualification["prefix_qualification"]["vocab"] = json!(157184);
        let provenance = &mut qualification["reference_provenance"];
        provenance["source_identity_provider"] = json!("families.ling33.golden");
        provenance["harness_commit"] = json!("a".repeat(40));
        let mut source = json!({
            "checkpoint": root,
            "revision": revision,
            "ling33_model_sha256": "7ef4a45b20a6d5417496c32b8bcde4e452cc61c9dee5a9e1a3803504cfeb9e14",
            "ling33_golden_sha256": "2d6106a555b537b2f9ebe577c1cc2e28eb8b62337b3629004b69dc6ff953e102",
            "upstream": {
                "config.json": config,
                "model.safetensors.index.json": "5b10da79a7bea529433bccc164672f62c4e92c66900ded3cbcba74ceb140a7ca",
                "modeling_bailing_moe_v3_3.py": "48b95205f01ce0e95516b6abfc31b387f2d5b99b2d506c8fc0a3f1a4fa10ffa2"
            }
        });
        for key in ["numerics_source_sha256", "common_sha256", "shape_invariant_sha256", "kda_math_sha256",
            "model_sha256", "vision_sha256", "sources_sha256", "golden_sha256", "layer_major_sha256"] {
            source[key] = json!("d".repeat(64));
        }
        provenance["source_pin"] = source;
        provenance["reference_definition"] = json!({
            "rounding_points": {"kda_conv_round": "f32", "kda_qk_round": "f32", "mla_gate_round": "f32", "rope_phase_round": "bf16"},
            "bf16_rounding_points": ["rope_phase_round"], "tile_geometry": {"linear_rows": 128}, "harness_commit": "a".repeat(40)});
        provenance["official_forward"] = json!({"passed": true, "top1": 1.0, "kl": 6.1e-11, "relative_logit_l2": 2.85e-6,
            "limits": {"top1_min": 0.99, "kl_max": 0.0001, "relative_logit_l2_max": 0.01}});
        assert_eq!(qualification_label(&qualification, &manifest).unwrap(), "reference");
        for (path, value) in [
            ("/source_pin/revision", json!("e3042e5f03c61d012b1574a0956bb03b16f464fc")),
            ("/source_pin/upstream/config.json", json!("a".repeat(64))),
            ("/source_pin/upstream/model.safetensors.index.json", json!("a".repeat(64))),
            ("/source_pin/upstream/modeling_bailing_moe_v3_3.py", json!("a".repeat(64))),
            ("/reference_definition/rounding_points/rope_phase_round", json!("f32")),
            ("/reference_definition/bf16_rounding_points", json!([])),
            ("/official_forward/passed", json!(false)),
            ("/official_forward/kl", json!(0.001)),
        ] {
            let mut changed = qualification.clone();
            *changed["reference_provenance"].pointer_mut(path).unwrap() = value;
            assert!(qualification_label(&changed, &manifest).is_err(), "{path}");
        }
        qualification["reference_provenance"]["source_pin"].as_object_mut().unwrap().remove("ling33_model_sha256");
        assert!(qualification_label(&qualification, &manifest).is_err());
    }

    #[test]
    #[ignore = "requires the locally staged Ling-3.3-flash reference"]
    fn prepared_ling33_reference() {
        let root = PathBuf::from(std::env::var_os("CUTEAFD_LING33_REFERENCE_CONFIG").unwrap());
        let bytes = std::fs::read(root.join("manifest.json")).unwrap();
        assert_eq!(digest(&bytes), LING33_MANIFEST_SHA256);
        assert_eq!(pinned_manifest_sha256(REPOSITORY, LING33_REVISION, LING33_CONFIG), Some(LING33_MANIFEST_SHA256));
        let manifest: Value = serde_json::from_slice(&bytes).unwrap();
        let qualification: Value = serde_json::from_slice(&std::fs::read(root.join("qualification.json")).unwrap()).unwrap();
        assert_eq!(qualification_label(&qualification, &manifest).unwrap(), "reference");
        let reference = load(&root, &manifest).unwrap();
        assert_eq!(reference.checkpoint, LING33_ROOT);
        assert_eq!(reference.windows.len(), 64);
        assert_eq!(quick_windows(&reference).unwrap().len(), 8);
        for (shape, expected) in [("decode", 11177), ("prefill", 10806)] {
            let windows = standard_windows(&reference, shape, true).unwrap();
            assert_eq!(windows.len(), 32);
            let generated = windows.iter().flat_map(|w| w.positions.iter().map(|p| &w.roles[p.pos]))
                .filter(|role| *role == "gen").count();
            assert_eq!(generated, expected);
        }
    }

    #[test]
    fn nemochonk_reference_refuses_the_other_checkpoints_evidence() {
        // What the two published datasets record, each value under every path that repeats it.
        const ID: &[&str] = &["/manifest/root_checkpoint/id", "/manifest/checkpoint",
            "/qualification/reference_provenance/snapshot_identity/checkpoint",
            "/qualification/prefix_qualification/snapshot_identity/checkpoint",
            "/qualification/reference_provenance/source_pin/checkpoint"];
        const REVISION: &[&str] = &["/manifest/root_checkpoint/revision",
            "/qualification/reference_provenance/snapshot_identity/snapshot_revision",
            "/qualification/prefix_qualification/snapshot_identity/snapshot_revision",
            "/qualification/reference_provenance/source_pin/revision"];
        const PARAMS: &[&str] = &["/qualification/reference_provenance/snapshot_identity/config_sha256",
            "/qualification/prefix_qualification/snapshot_identity/config_sha256"];
        const LAYERS: &[&str] = &["/qualification/reference_provenance/official_forward/layers",
            "/qualification/reference_provenance/gates/official_forward/layers"];
        const HARNESS: &[&str] = &["/qualification/reference_provenance/harness_commit"];
        const GOLDEN: &[&str] = &["/qualification/reference_provenance/source_pin/golden_sha256"];
        const LAYER_MAJOR: &[&str] = &["/qualification/reference_provenance/source_pin/layer_major_sha256"];
        let layers = |n: usize| json!((0..n).map(|layer| json!({"layer": layer})).collect::<Vec<_>>());
        let flash = [
            (ID, json!("mistralai/NemoChonk-Flash-422B-A24B-Preview")),
            (REVISION, json!("418b84aa0a1f4c912fe220f544f515a44b259389")),
            (PARAMS, json!("3221b7d58b504dac6e2761ea38259f5373edddf5edf35be4f7c6245cc1b7fc65")),
            (LAYERS, layers(52)),
            (HARNESS, json!("a15d08b42a7141836e548e0e3550c6791dcc0b1e")),
            (GOLDEN, json!("a538a2f5401ed0ee5524c7b1bd63ce04c5bdfd4afa6615d9b41f413d2c4f264b")),
            (LAYER_MAJOR, json!("2d9d73ba45c87d7dedee31722a1aa252b2d0386627ee6aafb930975bd1518a8d")),
        ];
        let nano = [
            (ID, json!("mistralai/NemoChonk-Nano-95B-A7B-Preview")),
            (REVISION, json!("734979ee6f2e51b194a223139ce58b00f7a6dde2")),
            (PARAMS, json!("71eac6d54e6636845b090254b840e7950992e0be5ff4a0fe0ef5e8fa03b4a297")),
            (LAYERS, layers(40)),
            (HARNESS, json!("6e083d862e5292971f5f0d23a9460fa08c9f0678")),
            (GOLDEN, json!("7d9ce4fada8f74d1907c0ac00bedc6b4ee5a21489dcd575cff56b5b6cc404bc9")),
            (LAYER_MAJOR, json!("c3895c68bb873b1776fb202346cf09519ba26fa49037437217e33a2434b19588")),
        ];
        // The evidence that both references share.
        let (mut qualification, mut manifest) = kimi_reference_qualification();
        manifest["family"] = json!("nemochonk");
        manifest["vocab"] = json!(262144);
        qualification["prefix_qualification"]["vocab"] = json!(262144);
        for path in ["reference_provenance", "prefix_qualification"] {
            let identity = &mut qualification[path]["snapshot_identity"];
            identity["tokenizer_kind"] = json!("tekken");
            identity["tokenizer_sha256"] = json!("27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c");
        }
        let provenance = &mut qualification["reference_provenance"];
        provenance["source_pin"] = json!({"checkpoint": null, "revision": null, "golden_sha256": null, "layer_major_sha256": null,
            "config_sha256": "cbf5cbffefc5f4a2da0ce7c54ff6f325e19d23b4aa36a028c25d3697aae4cc70",
            "model_sha256": "eea04ec470493ffba9be978fc979c516b55a16010d9eaa5ee000caf68ec01dd7",
            "ops_sha256": "024d238fa163e4f86aadf3b531acc447017c3fdc998712a66d3a3a58027fc710",
            "shape_invariant_sha256": "c53d3932e2cb4d1d010c984320dc9f39544923071bf6864db8468f40ea0eaf03"});
        provenance["harness_commit"] = Value::Null;
        provenance["official_forward"] = json!({"passed": true, "top1": 1.0, "kl": 1.0e-10, "relative_logit_l2": 2.3e-6, "layers": null});
        provenance["gates"] = json!({"fixed_rows": 128, "official_forward": provenance["official_forward"],
            "arithmetic": {"dtype": "float32", "matmul_precision": "highest", "torch_matmul_tf32": false, "cudnn_tf32": false}});
        manifest["checkpoint"] = Value::Null;
        let shared = json!({"manifest": manifest, "qualification": qualification});
        let set = |evidence: &mut Value, paths: &[&str], value: &Value| for path in paths {
            *evidence.pointer_mut(path).unwrap_or_else(|| panic!("{path}")) = value.clone();
        };
        let label = |evidence: &Value| qualification_label(&evidence["qualification"], &evidence["manifest"]);
        for (own, other) in [(&flash, &nano), (&nano, &flash)] {
            let mut evidence = shared.clone();
            for (paths, value) in own { set(&mut evidence, paths, value); }
            assert_eq!(label(&evidence).unwrap(), "reference", "{}", own[0].1);
            let refused = |paths: &[&str], value: &Value| {
                let mut changed = evidence.clone();
                set(&mut changed, paths, value);
                let error = label(&changed).expect_err(&format!("{} accepted {paths:?} of the other checkpoint", own[0].1));
                // The checkpoint rule itself refused it, not a check of the evidence against itself.
                assert_eq!(error.to_string(), "incomplete reference-only provenance", "{paths:?}");
            };
            for (paths, value) in other { refused(paths, value); }
            // The source pin alone may name the other checkpoint, too.
            for (paths, value) in &other[..2] { refused(&paths[paths.len() - 1..], value); }
        }
    }

    #[test]
    #[ignore = "requires the locally staged NemoChonk Flash reference"]
    fn prepared_nemochonk_reference() {
        check_prepared_nemochonk("CUTEAFD_NEMOCHONK_REFERENCE_CONFIG",
            (NEMOCHONK_REVISION, NEMOCHONK_CONFIG, NEMOCHONK_MANIFEST_SHA256), 38, [13900, 13722]);
    }

    #[test]
    #[ignore = "requires the locally staged NemoChonk Nano reference"]
    fn prepared_nemochonk_nano_reference() {
        check_prepared_nemochonk("CUTEAFD_NEMOCHONK_NANO_REFERENCE_CONFIG",
            (NEMOCHONK_NANO_REVISION, NEMOCHONK_NANO_CONFIG, NEMOCHONK_NANO_MANIFEST_SHA256), 32, [10982, 10693]);
    }

    fn check_prepared_nemochonk(variable: &str, (revision, config, sha256): (&str, &str, &str), half: usize, generated: [usize; 2]) {
        let root = PathBuf::from(std::env::var_os(variable).unwrap());
        let bytes = std::fs::read(root.join("manifest.json")).unwrap();
        assert_eq!(digest(&bytes), sha256);
        assert_eq!(pinned_manifest_sha256(REPOSITORY, revision, config), Some(sha256));
        let manifest: Value = serde_json::from_slice(&bytes).unwrap();
        let qualification: Value = serde_json::from_slice(&std::fs::read(root.join("qualification.json")).unwrap()).unwrap();
        assert_eq!(qualification_label(&qualification, &manifest).unwrap(), "reference");
        let reference = load(&root, &manifest).unwrap();
        assert_eq!(reference.windows.len(), 2 * half);
        assert_eq!(quick_windows(&reference).unwrap().len(), 8);
        for (shape, expected) in ["decode", "prefill"].into_iter().zip(generated) {
            let windows = standard_windows(&reference, shape, true).unwrap();
            assert_eq!(windows.len(), half);
            let rows = windows.iter().flat_map(|w| w.positions.iter().map(|p| &w.roles[p.pos]))
                .filter(|role| *role == "gen").count();
            assert_eq!(rows, expected);
        }
        for field in ["source_pin/shape_invariant_sha256", "gates/arithmetic/torch_matmul_tf32",
            "snapshot_identity/tokenizer_kind", "official_forward/passed", "harness_commit"] {
            let mut broken = qualification.clone();
            *broken.pointer_mut(&format!("/reference_provenance/{field}")).unwrap() = Value::Null;
            assert!(qualification_label(&broken, &manifest).is_err(), "{field}");
        }
    }

    #[test]
    #[ignore = "requires the locally staged GLM-5.4 reference"]
    fn prepared_glm54_reference() {
        let root = PathBuf::from(std::env::var_os("CUTEAFD_GLM54_REFERENCE_CONFIG").unwrap());
        let bytes = std::fs::read(root.join("manifest.json")).unwrap();
        assert_eq!(digest(&bytes), GLM54_MANIFEST_SHA256);
        assert_eq!(pinned_manifest_sha256(REPOSITORY, GLM54_REVISION, GLM54_CONFIG), Some(GLM54_MANIFEST_SHA256));
        let manifest: Value = serde_json::from_slice(&bytes).unwrap();
        let qualification: Value = serde_json::from_slice(&std::fs::read(root.join("qualification.json")).unwrap()).unwrap();
        assert_eq!(qualification_label(&qualification, &manifest).unwrap(), "reference");
        let reference = load(&root, &manifest).unwrap();
        assert_eq!(reference.windows.len(), 72);
        assert_eq!(quick_windows(&reference).unwrap().len(), 8);
        for (shape, expected) in [("decode", 12169), ("prefill", 10287)] {
            let windows = standard_windows(&reference, shape, true).unwrap();
            assert_eq!(windows.len(), 36);
            let generated = windows.iter().flat_map(|w| w.positions.iter().map(|p| &w.roles[p.pos]))
                .filter(|role| *role == "gen").count();
            assert_eq!(generated, expected);
        }
        for (key, pin) in GLM54_SOURCES {
            let mut other = qualification.clone();
            let value = &mut other["reference_provenance"]["source_pin"][key];
            assert_eq!(*value, pin, "{key}");
            *value = json!(pin.chars().rev().collect::<String>());
            assert!(qualification_label(&other, &manifest).is_err(), "{key}");
        }
        for field in ["source_pin/shape_invariant_sha256", "snapshot_identity/checkpoint"] {
            let mut broken = qualification.clone();
            *broken.pointer_mut(&format!("/reference_provenance/{field}")).unwrap() = Value::Null;
            assert!(qualification_label(&broken, &manifest).is_err(), "{field}");
        }
    }

    #[test]
    fn muse_glimmer_reference_requires_pinned_sources_f32_arithmetic_and_official_forward() {
        let (mut qualification, mut manifest) = kimi_reference_qualification();
        let config = "31b40c168a3f00c9ad4c4c480733b3329a11223fdd50b95d286350b3098cb30e";
        let tokenizer = "c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d";
        manifest["family"] = json!("muse_glimmer");
        manifest["checkpoint"] = json!(MUSE_GLIMMER_ROOT);
        manifest["vocab"] = json!(202048);
        manifest["root_checkpoint"] = json!({"id": MUSE_GLIMMER_ROOT, "revision": MUSE_GLIMMER_ROOT_REVISION});
        for path in ["reference_provenance", "prefix_qualification"] {
            let identity = &mut qualification[path]["snapshot_identity"];
            identity["checkpoint"] = json!(MUSE_GLIMMER_ROOT);
            identity["snapshot_revision"] = json!(MUSE_GLIMMER_ROOT_REVISION);
            identity["config_sha256"] = json!(config);
            identity["tokenizer_sha256"] = json!(tokenizer);
        }
        qualification["prefix_qualification"]["vocab"] = json!(202048);
        let mut source = json!({
            "checkpoint": MUSE_GLIMMER_ROOT,
            "revision": MUSE_GLIMMER_ROOT_REVISION,
            "transformers": "5.18.0.dev0",
        });
        for (key, pin) in MUSE_GLIMMER_SOURCES { source[key] = json!(pin); }
        for key in ["cast_ledger_sha256", "reference_lock_sha256", "reference_adapter_sha256",
            "golden_sha256", "layer_major_sha256", "shape_invariant_sha256"] {
            source[key] = json!("d".repeat(64));
        }
        let layers: Vec<_> = (0..52).map(|i| json!({"layer": i, "max_abs_hidden_difference": 0.0, "relative_hidden_l2": 0.0})).collect();
        let forward = json!({
            "passed": true, "top1": 1.0, "kl": 2.7e-11, "relative_logit_l2": 2.98e-6, "layers": layers,
        });
        let provenance = &mut qualification["reference_provenance"];
        provenance["source_pin"] = source;
        provenance["official_forward"] = forward.clone();
        provenance["gates"] = json!({
            "fixed_rows": 128,
            "arithmetic": {"dtype": "float32", "matmul_precision": "highest", "torch_matmul_tf32": false, "cudnn_tf32": false},
            "official_forward": forward,
        });
        assert_eq!(qualification_label(&qualification, &manifest).unwrap(), "reference");
        for (key, pin) in MUSE_GLIMMER_SOURCES {
            let mut changed = qualification.clone();
            changed["reference_provenance"]["source_pin"][key] = json!("d".repeat(pin.len()));
            assert!(qualification_label(&changed, &manifest).is_err(), "{key}");
        }
        for (path, value) in [
            ("/source_pin/transformers", json!("5.22.1")),
            ("/source_pin/cast_ledger_sha256", json!("bad")),
            ("/gates/arithmetic/torch_matmul_tf32", json!(true)),
            ("/gates/fixed_rows", json!(64)),
            ("/official_forward/passed", json!(false)),
            ("/official_forward/kl", json!(0.001)),
        ] {
            let mut changed = qualification.clone();
            *changed["reference_provenance"].pointer_mut(path).unwrap() = value;
            assert!(qualification_label(&changed, &manifest).is_err(), "{path}");
        }
        let mut wrong_root = manifest.clone();
        wrong_root["root_checkpoint"]["id"] = json!("meta-models/Muse-Spark-Open-816B-A42B");
        assert!(qualification_label(&qualification, &wrong_root).is_err());
    }

    #[test]
    #[ignore = "requires the locally staged Muse-Glimmer reference"]
    fn prepared_muse_glimmer_reference() {
        let root = PathBuf::from(std::env::var_os("CUTEAFD_MUSE_GLIMMER_REFERENCE_CONFIG").unwrap());
        let bytes = std::fs::read(root.join("manifest.json")).unwrap();
        assert_eq!(digest(&bytes), MUSE_GLIMMER_MANIFEST_SHA256);
        assert_eq!(pinned_manifest_sha256(REPOSITORY, MUSE_GLIMMER_REVISION, MUSE_GLIMMER_CONFIG), Some(MUSE_GLIMMER_MANIFEST_SHA256));
        let manifest: Value = serde_json::from_slice(&bytes).unwrap();
        let qualification: Value = serde_json::from_slice(&std::fs::read(root.join("qualification.json")).unwrap()).unwrap();
        assert_eq!(qualification_label(&qualification, &manifest).unwrap(), "reference");
        let reference = load(&root, &manifest).unwrap();
        assert_eq!(reference.windows.len(), 64);
        assert_eq!(quick_windows(&reference).unwrap().len(), 8);
        for (shape, expected) in [("decode", 11950), ("prefill", 10932)] {
            let windows = standard_windows(&reference, shape, true).unwrap();
            assert_eq!(windows.len(), 32);
            let generated = windows.iter().flat_map(|w| w.positions.iter().map(|p| &w.roles[p.pos]))
                .filter(|role| *role == "gen").count();
            assert_eq!(generated, expected);
        }
        for (key, pin) in MUSE_GLIMMER_SOURCES {
            let mut other = qualification.clone();
            let value = &mut other["reference_provenance"]["source_pin"][key];
            assert_eq!(*value, pin, "{key}");
            *value = json!(pin.chars().rev().collect::<String>());
            assert!(qualification_label(&other, &manifest).is_err(), "{key}");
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
        for quant in ["deepseek-ai/DeepSeek-V4.1-Flash-1017", "org/DeepSeek-V4.1-Flash-1017-EXL3",
            "org/DeepSeek-V4.1-Flash-1017-NVFP4"] {
            assert_eq!(default_publication(quant), crate::fidelity_match::official("deepseek-ai/DeepSeek-V4.1-Flash-1017")
                .map(|p| (p.revision, p.config)), "{quant}");
            assert_ne!(default_publication(quant), Some((REVISION, CONFIG)), "{quant}");
        }
        // 1214 and 1214-named quants map to 1214's own published reference, never original/1017.
        let empty_hub = tempfile::tempdir().unwrap();
        for quant in ["deepseek-ai/DeepSeek-V4.1-Flash-1214", "org/DeepSeek-V4.1-Flash-1214-EXL3",
            "org/DeepSeek-V4.1-Flash-1214-NVFP4"] {
            assert_eq!(base_model(quant), Some("DeepSeek-V4.1-Flash-1214"), "{quant}");
            assert_eq!(named_publication(quant), Some((V41_1214_REVISION, V41_1214_CONFIG)), "{quant}");
            assert_eq!(default_publication_in(quant, empty_hub.path()), Some((V41_1214_REVISION, V41_1214_CONFIG)), "{quant}");
            assert_ne!(default_publication_in(quant, empty_hub.path()), Some((REVISION, CONFIG)), "{quant}");
            assert_ne!(default_publication_in(quant, empty_hub.path()), Some((V41_1017_REVISION, V41_1017_CONFIG)), "{quant}");
        }
        // Excluded suffixes (-FP8, -BF16, non-hyphen extensions) stop at the longest matching base
        // and fail closed rather than falling through to a shorter prefix like original DeepSeek-V4.1-Flash.
        for excluded in [
            "org/DeepSeek-V4.1-Flash-1214-FP8",
            "org/DeepSeek-V4.1-Flash-1214-BF16",
            "org/DeepSeek-V4.1-Flash-1214-FP8-MC",
            "org/DeepSeek-V4.1-Flash-1214_x",
            "org/DeepSeek-V4.1-Flash-1017-FP8",
            "org/DeepSeek-V4.1-Flash-1017-BF16",
            "org/DeepSeek-V4.1-Flash-FP8",
            "org/DeepSeek-V4.1-Flash-BF16",
            "org/GLM-5.3-Flash-BF16",
            "org/GLM-5.3-Flash-FP8",
        ] {
            assert_eq!(base_model(excluded), None, "{excluded}");
            assert_eq!(named_publication(excluded), None, "{excluded}");
            assert_eq!(default_publication_in(excluded, empty_hub.path()), None, "{excluded}");
            assert!(crate::fidelity_match::resolve_in(excluded, None, empty_hub.path()).is_err(), "{excluded}");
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
        #[derive(serde::Deserialize)]
        struct RawPanel { windows: Vec<RawWindow> }
        #[derive(serde::Deserialize)]
        struct RawWindow { id: String, block: String, bucket: String, roles: Vec<String>, score_from: usize }
        let mut reference: Reference = serde_json::from_value(json!({"name":"synthetic", "models":[], "vocab":1,
            "schema":"cuteafd.fidelity.reference/2", "checkpoint":"test", "set_sha256":"sealed",
            "expect":{"top1_min":0.9,"kl_max":0.06}})).unwrap();
        // Real sealed V4.1 metadata tests buckets and role counts without external files/network.
        let panel: RawPanel = serde_json::from_str(include_str!("../../../../set/deepseek_v41/v2_20261005/windows.json")).unwrap();
        for raw in panel.windows {
            let roles = raw.roles;
            let positions = (raw.score_from..roles.len()).map(|pos| CompactPosition {
                pos, next:0, next_lp:0.0, top:vec![Top{id:0,lp:0.0}], tail_lp:f64::NEG_INFINITY }).collect();
            reference.windows.push(Window {
                id: raw.id,
                block: raw.block,
                bucket: raw.bucket,
                tokens: vec![0u32; roles.len()],
                roles,
                score_from: raw.score_from,
                top_k: 1,
                media: Vec::new(),
                positions,
            });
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
        let saved_block = std::mem::replace(&mut reference.windows[0].block, "A".into());
        assert!(standard_windows(&reference,"decode",true).is_err());
        reference.windows[0].block = saved_block;
        let saved_roles: Vec<Vec<String>> = reference.windows.iter().map(|w| w.roles.clone()).collect();
        for w in &mut reference.windows {
            if split().decode.contains(&w.id) { w.roles.fill("ctx".into()); }
        }
        assert!(standard_windows(&reference,"decode",true).is_err());
        for (w, orig) in reference.windows.iter_mut().zip(&saved_roles) { w.roles = orig.clone(); }
        for w in &mut reference.windows {
            if split().decode.contains(&w.id) && w.block != "C" { w.roles.fill("gen".into()); }
        }
        assert!(standard_windows(&reference,"decode",true).is_ok());
        assert!(standard_windows(&reference,"prefill",true).is_ok());
        // The decode half has 8,998 scored generated rows; keep exactly the floor, then one fewer.
        for keep in [STANDARD_GENERATED_MIN, STANDARD_GENERATED_MIN - 1] {
            for (w, orig) in reference.windows.iter_mut().zip(&saved_roles) { w.roles = orig.clone(); }
            let mut excess = 8998 - keep;
            for w in reference.windows.iter_mut().filter(|w| split().decode.contains(&w.id)) {
                for p in &w.positions {
                    if excess > 0 && w.roles[p.pos] == "gen" { w.roles[p.pos] = "ctx".into(); excess -= 1; }
                }
            }
            assert_eq!(standard_windows(&reference,"decode",true).is_ok(), keep == STANDARD_GENERATED_MIN, "{keep}");
        }
        for (w, orig) in reference.windows.iter_mut().zip(saved_roles) { w.roles = orig; }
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
            (V41_1017_REVISION, V41_1017_CONFIG), (V41_1214_REVISION, V41_1214_CONFIG),
            (KIMI_K3_REVISION, KIMI_K3_CONFIG),
            (KIMI_K31_REVISION, KIMI_K31_CONFIG),
            (NEMOCHONK_REVISION, NEMOCHONK_CONFIG),
            (NEMOCHONK_NANO_REVISION, NEMOCHONK_NANO_CONFIG),
            (GLM54_REVISION, GLM54_CONFIG),
            (MUSE_SPARK_REVISION, MUSE_SPARK_CONFIG), (MUSE_GLIMMER_REVISION, MUSE_GLIMMER_CONFIG),
            (MISTRAL_LARGE4_REVISION, MISTRAL_LARGE4_CONFIG),
            (MINIMAX_M3_REVISION, MINIMAX_M3_CONFIG), (INKLING2_REVISION, INKLING2_CONFIG),
            (INKLING2_MINI_REVISION, INKLING2_MINI_CONFIG),
            (HY4_REVISION, HY4_CONFIG), (HY41_FLASH_REVISION, HY41_FLASH_CONFIG), (HY4_FULL_REVISION, HY4_FULL_CONFIG),
            (ERNIE55_FLASH_REVISION, ERNIE55_FLASH_CONFIG), (LING33_REVISION, LING33_CONFIG)] {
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
        if commit == MUSE_GLIMMER_REVISION && config == MUSE_GLIMMER_CONFIG {
            assert_eq!(reference.checkpoint, MUSE_GLIMMER_ROOT);
            assert_eq!(reference.windows.len(), 64);
            assert_eq!(identity["qualification"], "reference");
            assert_eq!(identity["text_checkpoint"], MUSE_GLIMMER_ROOT);
            assert_eq!((reference.expect.top1_min, reference.expect.kl_max), (0.90, 0.06));
            assert_eq!(quick_windows(&reference).unwrap().len(), 8);
            assert_eq!(standard_windows(&reference, "decode", false).unwrap().len(), 64);
            for (half, generated) in [("decode", 11950), ("prefill", 10932)] {
                assert_eq!(standard_windows(&reference, half, true).unwrap().len(), 32);
                assert_eq!(standard_balance(&reference)[half]["generated_positions"], generated);
            }
        }
        if commit == LING33_REVISION && config == LING33_CONFIG {
            assert_eq!(reference.checkpoint, LING33_ROOT);
            assert_eq!(reference.windows.len(), 64);
            assert_eq!(identity["qualification"], "reference");
            assert_eq!(identity["text_checkpoint"], LING33_ROOT);
            assert_eq!((reference.expect.top1_min, reference.expect.kl_max), (0.90, 0.06));
            assert_eq!(quick_windows(&reference).unwrap().len(), 8);
            assert_eq!(standard_windows(&reference, "decode", false).unwrap().len(), 64);
            for (half, generated) in [("decode", 11177), ("prefill", 10806)] {
                assert_eq!(standard_windows(&reference, half, true).unwrap().len(), 32);
                assert_eq!(standard_balance(&reference)[half]["generated_positions"], generated);
            }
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
        if commit == HY41_FLASH_REVISION && config == HY41_FLASH_CONFIG {
            assert_eq!(reference.checkpoint, HY41_FLASH_ROOT);
            assert_eq!(reference.windows.len(), 70);
            assert_eq!(identity["qualification"], "reference");
            assert_eq!(identity["text_checkpoint"], HY41_FLASH_ROOT);
            let balance = standard_balance(&reference);
            assert_eq!(balance["decode"]["generated_positions"], 11667);
            assert_eq!(balance["prefill"]["generated_positions"], 11549);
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
        if commit == V41_1214_REVISION && config == V41_1214_CONFIG {
            assert_eq!(reference.checkpoint, "deepseek-ai/DeepSeek-V4.1-Flash-1214");
            assert_eq!(reference.windows.len(), 64);
            assert_eq!(identity["qualification"], "reference");
            assert_eq!(identity["text_checkpoint"], "deepseek-ai/DeepSeek-V4.1-Flash-1214");
            assert_eq!((reference.expect.top1_min, reference.expect.kl_max), (0.90, 0.06));
            let balance = standard_balance(&reference);
            assert_eq!(balance["decode"]["generated_positions"], 11463);
            assert_eq!(balance["prefill"]["generated_positions"], 10647);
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
    #[ignore = "requires locally staged sealed Ergo independent-window reference"]
    fn prepared_ergo_independent_windows() {
        let root = PathBuf::from(std::env::var_os("CUTEAFD_ERGO_REFERENCE_CONFIG").unwrap());
        let manifest: Value = serde_json::from_slice(&std::fs::read(root.join("manifest.json")).unwrap()).unwrap();
        let qualification: Value = serde_json::from_slice(&std::fs::read(root.join("qualification.json")).unwrap()).unwrap();
        assert_eq!(pinned_manifest_sha256(REPOSITORY, ERGO_REVISION, ERGO_CONFIG), Some(ERGO_MANIFEST_SHA256));
        check_manifest_identity(&manifest, REPOSITORY, ERGO_REVISION, ERGO_CONFIG).unwrap();
        // The official MXFP4 sibling can be served but cannot supply this panel's logits.
        let mut sibling = manifest.clone();
        sibling["root_checkpoint"]["id"] = json!("Amazon-FMR/Ergo");
        let err = check_manifest_identity(&sibling, REPOSITORY, ERGO_REVISION, ERGO_CONFIG).unwrap_err();
        assert!(err.to_string().contains(ERGO_ROOT), "{err}");
        assert_eq!(qualification_label(&qualification, &manifest).unwrap(), "reference");
        let reference = load(&root, &manifest).unwrap();
        assert_eq!(reference.windows.len(), 64);
        assert_eq!(reference.windows.iter().map(|w| w.positions.len()).sum::<usize>(), 32768);
        for key in ["cross_shape_prefix_invariance", "cross_window_state_reuse", "completed_layers", "native_full_length_head"] {
            let mut bad = qualification.clone();
            bad["independent_windows"][key] = Value::Null;
            assert!(qualification_label(&bad, &manifest).is_err(), "{key}");
        }
        let mut paired = qualification.clone();
        paired["kind"] = json!("paired");
        assert!(qualification_label(&paired, &manifest).is_err());
        let mut renamed = manifest.clone();
        renamed["family"] = json!("other");
        assert!(qualification_label(&qualification, &renamed).is_err());
        assert!(load(&root, &renamed).is_err());
    }

    #[test]
    fn lfm3_requires_the_official_full_kind_even_for_paired_or_legacy_labels() {
        let manifest = json!({"family":"lfm3", "set_sha256":"set"});
        for kind in [json!("reference_only"), json!("paired"), Value::Null] {
            let q = json!({"kind":kind, "set_sha256":"set", "qualifies":true});
            assert!(qualification_label(&q, &manifest).unwrap_err().to_string()
                .contains("LFM3 requires official-full reference qualification"));
        }
    }

    #[test]
    #[ignore = "requires locally staged sealed LFM3 official-full reference config"]
    fn prepared_lfm3_official_full_rejects_mutated_actual_proof() {
        let root = PathBuf::from(std::env::var_os("CUTEAFD_LFM3_REFERENCE_CONFIG").unwrap());
        let manifest: Value = serde_json::from_slice(&std::fs::read(root.join("manifest.json")).unwrap()).unwrap();
        let qualification: Value = serde_json::from_slice(&std::fs::read(root.join("qualification.json")).unwrap()).unwrap();
        let panel: Value = serde_json::from_slice(&std::fs::read(root.join("windows.json")).unwrap()).unwrap();
        assert_eq!(qualification_label(&qualification, &manifest).unwrap(), "reference");
        assert_eq!(manifest["family"], "lfm3");
        for path in ["/reference_provenance/source_pin/modeling_lfm3.py",
            "/reference_provenance/runtime/tokenizers_native_sha256", "/reference_validation/full_seal_sha256",
            "/official_full/completed_layers", "/official_full/head", "/official_full/set_sha256"] {
            let mut bad = qualification.clone();
            *bad.pointer_mut(path).unwrap() = Value::Null;
            assert!(qualification_label(&bad, &manifest).is_err(), "{path}");
        }
        let mut bad = qualification.clone();
        bad["prefix_qualification"] = Value::Null;
        assert!(qualification_label(&bad, &manifest).is_err(), "no fabricated prefix proof, even null");
        let first = panel["windows"][0]["id"].as_str().unwrap();
        let mut missing = qualification.clone();
        missing["official_full"]["windows"].as_object_mut().unwrap().remove(first);
        assert!(qualification_label(&missing, &manifest).is_err());
        let mut duplicate = manifest.clone();
        duplicate["files"][1]["window"] = duplicate["files"][0]["window"].clone();
        assert!(qualification_label(&qualification, &duplicate).is_err());
        let mut renamed = manifest.clone();
        renamed["family"] = json!("other");
        assert!(qualification_label(&qualification, &renamed).is_err(), "pinned root may not bypass family proof");

        // Rehash deliberately altered proof metadata, so rejection is from
        // token coverage rather than the outer file checksum. No numerical
        // data are generated; the original sealed windows remain unchanged.
        let temporary = tempfile::tempdir().unwrap();
        std::os::unix::fs::symlink(root.join("windows.json"), temporary.path().join("windows.json")).unwrap();
        for field in ["tokens", "tokens_sha256"] {
            let mut bad = qualification.clone();
            bad["official_full"]["windows"][first][field] = if field == "tokens" {
                json!(bad["official_full"]["windows"][first]["tokens"].as_u64().unwrap() + 1)
            } else { json!("0".repeat(64)) };
            let mut manifest = manifest.clone();
            let bytes = serde_json::to_vec(&bad).unwrap();
            manifest["qualification_sha256"] = json!(digest(&bytes));
            std::fs::write(temporary.path().join("qualification.json"), bytes).unwrap();
            assert!(qualification_label(&bad, &manifest).is_ok(), "shape-valid proof mutation");
            let error = load(temporary.path(), &manifest).unwrap_err().to_string();
            assert!(error.contains("LFM3 official-full token proof differs"), "{field}: {error}");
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
