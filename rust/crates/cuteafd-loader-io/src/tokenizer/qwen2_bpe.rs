//! Standard HF Qwen2 BPE tokenizer loader for checkpoints that ship
//! `vocab.json` + `merges.txt` + `tokenizer_config.json` without a bundled
//! `tokenizer.json` (e.g. `Qwen/Qwen3-ASR-0.6B`).
use anyhow::{bail, ensure, Context, Result};
use serde_json::{json, Value};
use std::path::Path;

/// Official Qwen2 GPT-2 byte-level BPE pre-tokenization regex (`tokenization_qwen2.py`).
const QWEN2_PRETOKENIZE_PATTERN: &str =
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Whether `snapshot` carries a standalone `vocab.json` + `merges.txt` + `tokenizer_config.json`
/// Qwen2 tokenizer without `tokenizer.json`.
pub fn present(snapshot: &Path) -> bool {
    !snapshot.join("tokenizer.json").is_file()
        && snapshot.join("vocab.json").is_file()
        && snapshot.join("merges.txt").is_file()
        && snapshot.join("tokenizer_config.json").is_file()
}

/// Construct an equivalent in-memory HF `tokenizer.json` document from `vocab.json`,
/// `merges.txt`, and `tokenizer_config.json`.
pub fn tokenizer_json(snapshot: &Path) -> Result<Value> {
    let config: Value = serde_json::from_slice(
        &std::fs::read(snapshot.join("tokenizer_config.json"))
            .context("reading tokenizer_config.json")?,
    )
    .context("parsing tokenizer_config.json")?;
    let class = config["tokenizer_class"].as_str().unwrap_or("");
    ensure!(
        matches!(class, "Qwen2Tokenizer" | "Qwen2TokenizerFast"),
        "vocab.json/merges.txt loader supports Qwen2Tokenizer only (got {class:?})"
    );
    let mut vocab: Value = serde_json::from_slice(
        &std::fs::read(snapshot.join("vocab.json")).context("reading vocab.json")?,
    )
    .context("parsing vocab.json")?;
    ensure!(vocab.is_object(), "vocab.json must be a JSON object");

    let merges_raw =
        std::fs::read_to_string(snapshot.join("merges.txt")).context("reading merges.txt")?;
    let mut merges = Vec::new();
    for (line_no, line) in merges_raw.lines().enumerate() {
        let trimmed = line.trim_end_matches('\r');
        if trimmed.is_empty() || (line_no == 0 && trimmed.starts_with("#version:")) {
            continue;
        }
        let Some((lhs, rhs)) = trimmed.split_once(' ') else {
            bail!("malformed merges.txt entry on line {}", line_no + 1);
        };
        merges.push(json!([lhs, rhs]));
    }

    let mut added: Vec<(u64, Value)> = Vec::new();
    let vocab_obj = vocab.as_object_mut().expect("verified object");
    if let Some(decoder) = config["added_tokens_decoder"].as_object() {
        for (id_str, entry) in decoder {
            let id: u64 = id_str
                .parse()
                .with_context(|| format!("invalid added_tokens_decoder id {id_str:?}"))?;
            let content = entry["content"]
                .as_str()
                .with_context(|| format!("added token {id} missing content"))?;
            // Ensure the BPE vocab maps each added token to its exact checkpoint ID
            // so `tokenizers::AddedVocabulary` never renumbers sparse/trailing IDs.
            vocab_obj
                .entry(content.to_owned())
                .or_insert_with(|| json!(id));
            added.push((
                id,
                json!({
                    "id": id,
                    "content": content,
                    "single_word": entry["single_word"].as_bool().unwrap_or(false),
                    "lstrip": entry["lstrip"].as_bool().unwrap_or(false),
                    "rstrip": entry["rstrip"].as_bool().unwrap_or(false),
                    "normalized": entry["normalized"].as_bool().unwrap_or(false),
                    "special": entry["special"].as_bool().unwrap_or(true),
                }),
            ));
        }
    }
    added.sort_by_key(|(id, _)| *id);
    let added_tokens: Vec<Value> = added.into_iter().map(|(_, v)| v).collect();

    Ok(json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added_tokens,
        "normalizer": { "type": "NFC" },
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": { "Regex": QWEN2_PRETOKENIZE_PATTERN },
                    "behavior": "Isolated",
                    "invert": false
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": false,
                    "trim_offsets": false,
                    "use_regex": false
                }
            ]
        },
        "post_processor": null,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": true,
            "trim_offsets": true,
            "use_regex": true
        },
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": "",
            "end_of_word_suffix": "",
            "fuse_unk": false,
            "byte_fallback": false,
            "ignore_merges": false,
            "vocab": vocab,
            "merges": merges
        }
    }))
}

pub fn load(snapshot: &Path) -> Result<tokenizers::Tokenizer> {
    let document = tokenizer_json(snapshot)?;
    let tokenizer: tokenizers::Tokenizer = serde_json::from_value(document)
        .map_err(|error| anyhow::anyhow!("building Qwen2 BPE tokenizer from vocab.json/merges.txt: {error}"))?;
    if tokenizer.get_vocab_size(true) == 0 {
        bail!("Qwen2 BPE tokenizer produced an empty vocabulary");
    }
    Ok(tokenizer)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_qwen2_vocab_merges_and_special_tokens_without_tokenizer_json() {
        let dir = tempfile::tempdir().unwrap();
        let mut vocab = serde_json::Map::new();
        for (i, ch) in ['h', 'e', 'l', 'o', 'Ġ', 'w', 'r', 'd', 'Ċ'].iter().enumerate() {
            vocab.insert(ch.to_string(), json!(i));
        }
        vocab.insert("he".into(), json!(9));
        vocab.insert("ll".into(), json!(10));
        vocab.insert("hello".into(), json!(11));
        std::fs::write(
            dir.path().join("vocab.json"),
            serde_json::to_vec(&vocab).unwrap(),
        )
        .unwrap();
        std::fs::write(
            dir.path().join("merges.txt"),
            "#version: 0.2\nh e\nl l\nhe ll\nhell o\n",
        )
        .unwrap();
        // Keep merges valid by adding intermediate "hell"
        vocab.insert("hell".into(), json!(12));
        std::fs::write(
            dir.path().join("vocab.json"),
            serde_json::to_vec(&vocab).unwrap(),
        )
        .unwrap();
        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            serde_json::to_vec(&json!({
                "tokenizer_class": "Qwen2Tokenizer",
                "added_tokens_decoder": {
                    "151644": {"content": "<|im_start|>", "special": true, "lstrip": false, "rstrip": false, "single_word": false, "normalized": false},
                    "151645": {"content": "<|im_end|>", "special": true, "lstrip": false, "rstrip": false, "single_word": false, "normalized": false},
                    "151676": {"content": "<|audio_pad|>", "special": true, "lstrip": false, "rstrip": false, "single_word": false, "normalized": false},
                    "151704": {"content": "<asr_text>", "special": false, "lstrip": false, "rstrip": false, "single_word": false, "normalized": false}
                }
            }))
            .unwrap(),
        )
        .unwrap();

        assert!(present(dir.path()));
        let loaded = crate::tokenizer::LoadedTokenizer::from_snapshot(dir.path()).unwrap();
        let ids = loaded
            .encode_ids("<|im_start|>hello<|audio_pad|><asr_text><|im_end|>")
            .unwrap();
        assert_eq!(ids, vec![151644, 11, 151676, 151704, 151645]);
        assert_eq!(
            loaded.decode_ids(&ids, false).unwrap().text,
            "<|im_start|>hello<|audio_pad|><asr_text><|im_end|>"
        );
        // Literal encoding must NOT emit special token IDs for user-supplied text.
        let lit = loaded.encode_ordinary("hello").unwrap();
        assert_eq!(lit, vec![11]);
    }
}
