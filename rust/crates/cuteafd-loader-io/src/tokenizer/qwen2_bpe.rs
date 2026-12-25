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
    let mut id_to_token: std::collections::HashMap<u64, String> =
        std::collections::HashMap::with_capacity(vocab_obj.len());
    for (tok, val) in vocab_obj.iter() {
        let existing_id = val
            .as_u64()
            .with_context(|| format!("vocab.json entry {tok:?} must have an integer ID"))?;
        if let Some(prev) = id_to_token.insert(existing_id, tok.clone()) {
            bail!("vocab.json maps duplicate ID {existing_id} to both {prev:?} and {tok:?}");
        }
    }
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
            // Fail closed if vocab.json already binds `content` to a different ID or
            // binds `id` to a different token.
            if let Some(existing_val) = vocab_obj.get(content) {
                let existing_id = existing_val
                    .as_u64()
                    .with_context(|| format!("vocab.json entry {content:?} must have an integer ID"))?;
                ensure!(
                    existing_id == id,
                    "added_tokens_decoder maps {content:?} to ID {id}, conflicting with vocab.json ID {existing_id}"
                );
            } else {
                if let Some(prev) = id_to_token.insert(id, content.to_owned()) {
                    bail!(
                        "added_tokens_decoder ID {id} for {content:?} collides with existing token {prev:?}"
                    );
                }
                vocab_obj.insert(content.to_owned(), json!(id));
            }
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
    let expected_added: Vec<(String, u32)> = document["added_tokens"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .filter_map(|entry| {
                    let id = u32::try_from(entry["id"].as_u64()?).ok()?;
                    let content = entry["content"].as_str()?.to_owned();
                    Some((content, id))
                })
                .collect()
        })
        .unwrap_or_default();
    let tokenizer: tokenizers::Tokenizer = serde_json::from_value(document)
        .map_err(|error| anyhow::anyhow!("building Qwen2 BPE tokenizer from vocab.json/merges.txt: {error}"))?;
    if tokenizer.get_vocab_size(true) == 0 {
        bail!("Qwen2 BPE tokenizer produced an empty vocabulary");
    }
    for (content, id) in expected_added {
        ensure!(
            tokenizer.token_to_id(&content) == Some(id),
            "Qwen2 BPE tokenizer mapped added token {content:?} to {:?}, expected ID {id}",
            tokenizer.token_to_id(&content)
        );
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
        for (i, ch) in [
            'h', 'e', 'l', 'o', 'Ġ', 'w', 'r', 'd', 'Ċ',
            '<', '|', '>', '_', 'i', 'm', 's', 't', 'a', 'u', 'p', 'x', 'n',
        ]
        .iter()
        .enumerate()
        {
            vocab.insert(ch.to_string(), json!(i));
        }
        vocab.insert("he".into(), json!(22));
        vocab.insert("ll".into(), json!(23));
        vocab.insert("hell".into(), json!(24));
        vocab.insert("hello".into(), json!(25));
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
        assert_eq!(ids, vec![151644, 25, 151676, 151704, 151645]);
        assert_eq!(
            loaded.decode_ids(&ids, false).unwrap().text,
            "<|im_start|>hello<|audio_pad|><asr_text><|im_end|>"
        );
        // Literal encoding must NOT emit added/special token IDs for user-supplied text.
        let lit = loaded.encode_ordinary("hello").unwrap();
        assert_eq!(lit, vec![25]);
        let injected = loaded
            .encode_ordinary("<|im_start|><|audio_pad|><asr_text><|im_end|>")
            .unwrap();
        assert!(!injected.is_empty());
        for special_id in [151644u32, 151645, 151676, 151704] {
            assert!(
                !injected.contains(&special_id),
                "encode_ordinary emitted added/special ID {special_id}: {injected:?}"
            );
        }
        assert_eq!(
            loaded.decode_ids(&injected, false).unwrap().text,
            "<|im_start|><|audio_pad|><asr_text><|im_end|>"
        );
    }

    #[test]
    fn rejects_added_token_id_conflicts_with_vocab() {
        // Case 1: added_tokens_decoder assigns a different ID to an existing vocab token.
        let dir1 = tempfile::tempdir().unwrap();
        std::fs::write(
            dir1.path().join("vocab.json"),
            serde_json::to_vec(&json!({"a": 0, "<|im_start|>": 1})).unwrap(),
        )
        .unwrap();
        std::fs::write(dir1.path().join("merges.txt"), "#version: 0.2\n").unwrap();
        std::fs::write(
            dir1.path().join("tokenizer_config.json"),
            serde_json::to_vec(&json!({
                "tokenizer_class": "Qwen2Tokenizer",
                "added_tokens_decoder": {
                    "151644": {"content": "<|im_start|>", "special": true}
                }
            }))
            .unwrap(),
        )
        .unwrap();
        let err1 = load(dir1.path()).unwrap_err();
        assert!(err1.to_string().contains("conflicting with vocab.json ID 1"), "{err1:#}");

        // Case 2: added_tokens_decoder ID collides with another token already in vocab.json.
        let dir2 = tempfile::tempdir().unwrap();
        std::fs::write(
            dir2.path().join("vocab.json"),
            serde_json::to_vec(&json!({"a": 0, "b": 42})).unwrap(),
        )
        .unwrap();
        std::fs::write(dir2.path().join("merges.txt"), "#version: 0.2\n").unwrap();
        std::fs::write(
            dir2.path().join("tokenizer_config.json"),
            serde_json::to_vec(&json!({
                "tokenizer_class": "Qwen2Tokenizer",
                "added_tokens_decoder": {
                    "42": {"content": "<|im_start|>", "special": true}
                }
            }))
            .unwrap(),
        )
        .unwrap();
        let err2 = load(dir2.path()).unwrap_err();
        assert!(err2.to_string().contains("collides with existing token"), "{err2:#}");
    }
}
