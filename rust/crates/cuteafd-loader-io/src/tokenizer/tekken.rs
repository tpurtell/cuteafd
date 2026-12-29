//! Tekken v15 puts reserved IDs before ordinary byte ranks. Read the
//! checkpoint itself, including its split pattern and model settings.
use anyhow::{ensure, Context, Result};
use base64::Engine;
use serde::Deserialize;
use std::path::Path;

#[derive(Deserialize)]
struct Config {
    version: String,
    pattern: String,
    default_vocab_size: usize,
    default_num_special_tokens: usize,
}

#[derive(Deserialize)]
struct Rank {
    rank: usize,
    token_bytes: String,
}

#[derive(Deserialize)]
struct Special {
    rank: usize,
    token_str: String,
}

#[derive(Deserialize)]
struct Document {
    config: Config,
    vocab: Vec<Rank>,
    special_tokens: Vec<Special>,
    model_settings_builder: Settings,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Settings {
    pub reasoning_effort: Effort,
    json_schema: Schema,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Effort {
    r#type: String,
    accepts_none: bool,
    pub default: String,
    pub values: Vec<String>,
}

#[derive(Clone, Debug, Deserialize)]
struct Schema {
    r#type: String,
}

/// Whether the snapshot is read through its `tekken.json`. A `tokenizer.json` beside it wins, except for NemoChonk:
/// its quantized packages ship both, and only Tekken knows the image tokens and the model settings (#1616).
pub fn present(snapshot: &Path) -> bool {
    snapshot.join("tekken.json").is_file() && (!snapshot.join("tokenizer.json").is_file() || is_nemochonk(snapshot))
}

fn is_nemochonk(snapshot: &Path) -> bool {
    std::fs::read(snapshot.join("config.json"))
        .ok()
        .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
        .is_some_and(|config| config["model_type"] == "nemochonk")
}

fn read(snapshot: &Path) -> Result<Document> {
    let path = snapshot.join("tekken.json");
    let doc: Document =
        serde_json::from_slice(&std::fs::read(&path)?).with_context(|| format!("parse {}", path.display()))?;
    ensure!(
        doc.config.version == "v15",
        "unsupported Tekken version {}",
        doc.config.version
    );
    let settings = &doc.model_settings_builder;
    let effort = &settings.reasoning_effort;
    ensure!(
        effort.r#type == "enum"
            && effort.accepts_none
            && effort.values.contains(&effort.default)
            && settings.json_schema.r#type == "json_schema",
        "invalid Tekken v15 model_settings_builder"
    );
    Ok(doc)
}

pub(super) fn load(snapshot: &Path) -> Result<(tokenizers::Tokenizer, Settings)> {
    let Document {
        config,
        vocab,
        special_tokens,
        model_settings_builder,
    } = read(snapshot)?;
    let base = config.default_num_special_tokens;
    let size = config.default_vocab_size;
    ensure!(
        size <= u32::MAX as usize
            && size >= base
            && size - base >= 256
            && size - base <= vocab.len()
            && special_tokens.len() == base,
        "invalid Tekken vocabulary sizes"
    );
    let mut specials = Vec::with_capacity(base);
    for (id, token) in special_tokens.into_iter().enumerate() {
        ensure!(
            id == token.rank && !token.token_str.is_empty(),
            "invalid Tekken special token {id}"
        );
        specials.push((id, token.token_str));
    }
    for (id, expected) in [
        (1, "<s>"),
        (2, "</s>"),
        (3, "[INST]"),
        (4, "[/INST]"),
        (5, "[AVAILABLE_TOOLS]"),
        (6, "[/AVAILABLE_TOOLS]"),
        (7, "[TOOL_RESULTS]"),
        (8, "[/TOOL_RESULTS]"),
        (9, "[TOOL_CALLS]"),
        (10, "[IMG]"),
        (12, "[IMG_BREAK]"),
        (13, "[IMG_END]"),
        (17, "[SYSTEM_PROMPT]"),
        (18, "[/SYSTEM_PROMPT]"),
        (32, "[ARGS]"),
        (33, "[CALL_ID]"),
        (34, "[THINK]"),
        (35, "[/THINK]"),
        (36, "[MODEL_SETTINGS]"),
        (37, "[/MODEL_SETTINGS]"),
    ] {
        ensure!(
            specials.get(id).is_some_and(|(_, s)| s == expected),
            "Tekken v15 missing {expected} at {id}"
        );
    }
    let mut ranks = Vec::with_capacity(size - base);
    for (i, entry) in vocab.into_iter().take(size - base).enumerate() {
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(entry.token_bytes)
            .with_context(|| format!("Tekken token bytes at rank {i}"))?;
        ensure!(
            i == entry.rank && !bytes.is_empty() && (i >= 256 || bytes == [i as u8]),
            "invalid Tekken byte rank {i}"
        );
        ranks.push(bytes);
    }
    let doc = super::tiktoken::build(&ranks, base, specials, &config.pattern);
    ensure!(
        doc["model"]["vocab"].as_object().is_some_and(|v| v.len() == size),
        "duplicate Tekken vocabulary entries"
    );
    let tokenizer = serde_json::from_value(doc).context("building Tekken v15 tokenizer")?;
    Ok((tokenizer, model_settings_builder))
}

#[cfg(test)]
mod tests {
    use super::super::{tiktoken, LoadedTokenizer};
    use serde_json::{json, Value};
    use std::fs;

    #[test]
    fn a_tokenizer_json_beside_tekken_wins_except_for_nemochonk() {
        let dir = tempfile::tempdir().unwrap();
        let write = |name: &str, text: &str| fs::write(dir.path().join(name), text).unwrap();
        assert!(!super::present(dir.path()));
        write("tekken.json", "{}");
        assert!(super::present(dir.path()));
        write("tokenizer.json", "{}");
        assert!(!super::present(dir.path()), "no config.json");
        for (config, tekken) in [(r#"{"model_type":"mistral_large4"}"#, false), ("not json", false), (r#"{"model_type":"nemochonk"}"#, true)] {
            write("config.json", config);
            assert_eq!(super::present(dir.path()), tekken, "{config}");
        }
        fs::remove_file(dir.path().join("tekken.json")).unwrap();
        assert!(!super::present(dir.path()));
    }

    #[test]
    fn tekken_v15_prefix() -> anyhow::Result<()> {
        // scripts/qualify/nemochonk/tekken-goldens.py extracts a prefix
        // shared by both Preview snapshots and checks IDs on the full vocab.
        let fixture: Value = serde_json::from_str(include_str!("tekken_v15_prefix.json"))?;
        let base = fixture["config"]["default_num_special_tokens"].as_u64().unwrap() as usize;
        let mut names: Vec<_> = (0..base).map(|id| format!("<SPECIAL_{id}>")).collect();
        for (name, rank) in fixture["controls"].as_object().unwrap() {
            names[rank.as_u64().unwrap() as usize] = name.clone();
        }
        let specials: Vec<_> = names
            .iter()
            .enumerate()
            .map(|(rank, name)| json!({"rank":rank,"token_str":name}))
            .collect();
        let vocab: Vec<_> = fixture["bytes"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
            .map(|(rank, bytes)| json!({"rank":rank,"token_bytes":bytes}))
            .collect();
        let mut doc = json!({"config":fixture["config"],"model_settings_builder":fixture["model_settings_builder"],
            "special_tokens":specials,"vocab":vocab});
        let dir = tempfile::tempdir()?;
        let snapshot = dir.path();
        let path = snapshot.join("tekken.json");
        fs::write(&path, serde_json::to_vec(&doc)?)?;
        fs::write(snapshot.join("tiktoken.model"), "")?;
        fs::write(snapshot.join("tokenization_kimi.py"), "")?;
        assert!(super::present(snapshot) && tiktoken::present(snapshot));
        let loaded = LoadedTokenizer::from_snapshot(snapshot)?;
        assert_eq!(loaded.added_token_ids(&["<s>", "[INST]"]), [1, 3]);
        let ids = loaded.encode_ordinary(fixture["text"].as_str().unwrap())?;
        assert_eq!(json!(ids), fixture["tokens"]);

        doc["config"]["version"] = json!("v14");
        fs::write(&path, serde_json::to_vec(&doc)?)?;
        assert!(super::read(snapshot)
            .err()
            .unwrap()
            .to_string()
            .contains("unsupported Tekken version"));
        doc["config"]["version"] = json!("v15");
        doc["special_tokens"][base - 1]["token_str"] = json!("A");
        fs::write(&path, serde_json::to_vec(&doc)?)?;
        assert!(super::load(snapshot)
            .err()
            .unwrap()
            .to_string()
            .contains("duplicate Tekken"));
        Ok(())
    }
}
