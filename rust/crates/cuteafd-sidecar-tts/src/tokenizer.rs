//! Native Rust tokenizer loader for Qwen3-TTS (`tokenizer.json` OR `vocab.json` +
//! `merges.txt` + `tokenizer_config.json`) and exact `non_streaming_mode=True`
//! Talker prompt builder (`qwen3_tts_model.py:269,738`, `modeling_qwen3_tts.py:2174-2227`).

use std::path::Path;

use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};

use crate::config::{Qwen3TtsConfig, ResolvedVoiceLanguage};

/// Exact Qwen2Tokenizer pre-tokenization regex (`transformers v4.57.3 tokenization_qwen2.py`).
const QWEN2_PRETOKENIZE_REGEX: &str =
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

pub struct Qwen3TtsTokenizer {
    inner: tokenizers::Tokenizer,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NonStreamingPrompt {
    /// `[<|im_start|>, assistant, \n]` (3 text-only positions at 0..3).
    pub role_ids: [i32; 3],
    /// `[codec_think/nothink, codec_think_bos, (lang_id), codec_think_eos, spk_id]`
    /// (4 IDs for auto/non-dialect, 5 IDs for explicit language or Eric/Dylan dialect).
    pub meta_codec_ids: Vec<i32>,
    /// Piece text token IDs (corresponding to `input_id[:, 3:-5]`).
    pub text_ids: Vec<i32>,
    /// Total Talker prefill sequence length: `3 + (meta_codec_ids.len() + 1) + (text_ids.len() + 1) + 1`.
    pub prefill_len: usize,
}

impl Qwen3TtsTokenizer {
    /// Load tokenizer from a standard Hugging Face Qwen3-TTS snapshot directory.
    /// Supports both `tokenizer.json` (if present) and the native Qwen2 `vocab.json`
    /// + `merges.txt` + `tokenizer_config.json` layout shipped by `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice`.
    pub fn from_snapshot(snapshot: &Path) -> Result<Self> {
        let tok_json = snapshot.join("tokenizer.json");
        if tok_json.is_file() {
            let inner = tokenizers::Tokenizer::from_file(&tok_json)
                .map_err(|e| anyhow::anyhow!("loading {}: {e}", tok_json.display()))?;
            return Ok(Self { inner });
        }

        let vocab_path = snapshot.join("vocab.json");
        let merges_path = snapshot.join("merges.txt");
        let cfg_path = snapshot.join("tokenizer_config.json");
        ensure!(
            vocab_path.is_file() && merges_path.is_file(),
            "snapshot {} lacks both tokenizer.json and vocab.json+merges.txt",
            snapshot.display()
        );

        let mut vocab: Value = serde_json::from_slice(
            &std::fs::read(&vocab_path)
                .with_context(|| format!("reading {}", vocab_path.display()))?,
        )
        .with_context(|| format!("parsing {}", vocab_path.display()))?;
        ensure!(vocab.is_object(), "vocab.json must be a JSON object");

        let merges_raw = std::fs::read_to_string(&merges_path)
            .with_context(|| format!("reading {}", merges_path.display()))?;
        let mut merges: Vec<Value> = Vec::new();
        for (line_no, line) in merges_raw.lines().enumerate() {
            if line_no == 0 && line.starts_with("#version:") {
                continue;
            }
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Some((lhs, rhs)) = trimmed.split_once(' ') else {
                anyhow::bail!("invalid merge line {} in {}", line_no + 1, merges_path.display());
            };
            merges.push(json!([lhs, rhs]));
        }

        drop(merges_raw);

        let mut added_tokens: Vec<(u64, String, Value)> = Vec::new();
        if cfg_path.is_file() {
            let cfg: Value = serde_json::from_slice(
                &std::fs::read(&cfg_path)
                    .with_context(|| format!("reading {}", cfg_path.display()))?,
            )
            .with_context(|| format!("parsing {}", cfg_path.display()))?;
            if let Some(decoder) = cfg.get("added_tokens_decoder").and_then(Value::as_object) {
                let vocab_obj = vocab.as_object_mut().expect("verified object above");
                for (id_str, entry) in decoder {
                    let id: u64 = id_str
                        .parse()
                        .with_context(|| format!("invalid added_tokens_decoder key {id_str:?}"))?;
                    let content = entry
                        .get("content")
                        .and_then(Value::as_str)
                        .with_context(|| format!("added token {id} missing content"))?;
                    // Ensure BPE vocab binds the exact declared token ID so `tokenizers`
                    // preserves sparse/non-contiguous `added_tokens_decoder` IDs verbatim.
                    vocab_obj.entry(content.to_owned()).or_insert_with(|| json!(id));
                    added_tokens.push((
                        id,
                        content.to_owned(),
                        json!({
                            "id": id,
                            "content": content,
                            "single_word": entry.get("single_word").and_then(Value::as_bool).unwrap_or(false),
                            "lstrip": entry.get("lstrip").and_then(Value::as_bool).unwrap_or(false),
                            "rstrip": entry.get("rstrip").and_then(Value::as_bool).unwrap_or(false),
                            "normalized": entry.get("normalized").and_then(Value::as_bool).unwrap_or(false),
                            "special": entry.get("special").and_then(Value::as_bool).unwrap_or(false),
                        }),
                    ));
                }
            }
        }
        added_tokens.sort_by_key(|(id, _, _)| *id);
        let added_tokens_check: Vec<(u64, String)> =
            added_tokens.iter().map(|(id, c, _)| (*id, c.clone())).collect();
        let added_tokens_json: Vec<Value> = added_tokens.into_iter().map(|(_, _, v)| v).collect();

        let mut doc = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": added_tokens_json,
            "normalizer": {
                "type": "NFC"
            },
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {
                        "type": "Split",
                        "pattern": { "Regex": QWEN2_PRETOKENIZE_REGEX },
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
            "post_processor": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": false,
                "use_regex": false
            },
            "decoder": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": false,
                "use_regex": false
            },
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": "",
                "end_of_word_suffix": "",
                "fuse_unk": false,
                "byte_fallback": false,
                "ignore_merges": false
            }
        });

        // json! serializes interpolated values by reference. Move the two large
        // tables instead, then release them before constructing the native BPE.
        doc["model"]["vocab"] = vocab;
        doc["model"]["merges"] = Value::Array(merges);
        let bytes = serde_json::to_vec(&doc)?;
        drop(doc);
        let inner = tokenizers::Tokenizer::from_bytes(&bytes)
            .map_err(|e| anyhow::anyhow!("constructing Qwen2 BPE tokenizer: {e}"))?;
        for (expected_id, content) in added_tokens_check {
            let actual = inner.token_to_id(&content);
            ensure!(
                actual == Some(expected_id as u32),
                "added token {content:?} resolved to {actual:?}, expected {expected_id}"
            );
        }
        Ok(Self { inner })
    }

    pub fn encode(&self, text: &str) -> Result<Vec<i32>> {
        let enc = self
            .inner
            .encode(text, false)
            .map_err(|e| anyhow::anyhow!("tokenizing TTS text: {e}"))?;
        Ok(enc.get_ids().iter().map(|&id| id as i32).collect())
    }

    /// Build the exact `non_streaming_mode=True` Talker prefill prompt matching
    /// `qwen3_tts_model.py:269,738` and `modeling_qwen3_tts.py:2174-2227`:
    ///
    /// - Positions `0..3`: `role_ids` (`<|im_start|>assistant\n`, text only)
    /// - Positions `3..3+L_meta-1`: `tts_pad + meta_codec_ids[i]`
    /// - Position `3+L_meta-1`: `tts_bos + codec_pad`
    /// - Positions `3+L_meta..3+L_meta+N`: `text[0..N] + codec_pad`, `tts_eos + codec_pad`
    /// - Final prefill position: `tts_pad + codec_bos`
    pub fn build_non_streaming_prompt(
        &self,
        piece_text: &str,
        resolved: &ResolvedVoiceLanguage,
        config: &Qwen3TtsConfig,
    ) -> Result<NonStreamingPrompt> {
        let trimmed = piece_text.trim();
        ensure!(!trimmed.is_empty(), "TTS piece text must not be empty");

        // Official assistant framing (`qwen3_tts_model.py:269`):
        // `<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n`
        let framed = format!("<|im_start|>assistant\n{trimmed}<|im_end|>\n<|im_start|>assistant\n");
        let ids = self.encode(&framed)?;
        ensure!(
            ids.len() >= 8,
            "framed assistant prompt tokenized to {} tokens (expected >= 8)",
            ids.len()
        );

        let r = &config.root;
        let tc = &r.talker_config;
        let role_ids = [ids[0], ids[1], ids[2]];
        ensure!(
            role_ids[0] == r.im_start_token_id && role_ids[1] == r.assistant_token_id,
            "unexpected role prefix {:?} (expected [{}, {}, ...])",
            role_ids,
            r.im_start_token_id,
            r.assistant_token_id
        );
        let tail = &ids[ids.len() - 5..];
        ensure!(
            tail[0] == r.im_end_token_id
                && tail[2] == r.im_start_token_id
                && tail[3] == r.assistant_token_id,
            "unexpected assistant framing suffix {:?}",
            tail
        );

        let text_ids = ids[3..ids.len() - 5].to_vec();
        ensure!(
            !text_ids.is_empty(),
            "piece text tokenized to zero tokens after stripping assistant framing"
        );

        let mut meta_codec_ids = Vec::with_capacity(5);
        if let Some(lang_id) = resolved.language_id {
            meta_codec_ids.push(tc.codec_think_id);
            meta_codec_ids.push(tc.codec_think_bos_id);
            meta_codec_ids.push(lang_id);
            meta_codec_ids.push(tc.codec_think_eos_id);
        } else {
            meta_codec_ids.push(tc.codec_nothink_id);
            meta_codec_ids.push(tc.codec_think_bos_id);
            meta_codec_ids.push(tc.codec_think_eos_id);
        }
        meta_codec_ids.push(resolved.speaker_id);

        // Total prefill length = 3 (role) + meta_codec_ids.len() + 1 (tts_bos+codec_pad)
        //                      + text_ids.len() + 1 (tts_eos+codec_pad) + 1 (tts_pad+codec_bos)
        let prefill_len = 6 + meta_codec_ids.len() + text_ids.len();
        Ok(NonStreamingPrompt {
            role_ids,
            meta_codec_ids,
            text_ids,
            prefill_len,
        })
    }
}

#[cfg(test)]
pub(crate) mod test_helpers {
    use super::*;

    pub(crate) fn write_synthetic_qwen2_bpe_snapshot(dir: &Path) {
        // Minimal byte-level BPE with ASCII bytes + "assistant", "Hello", "world", and Qwen3-TTS special tokens.
        let mut vocab = serde_json::Map::new();
        // GPT-2 byte alphabet for printable ASCII + newline (\n -> Ċ at 198)
        let mut id = 0u64;
        for ch in '!'..='~' {
            vocab.insert(ch.to_string(), json!(id));
            id += 1;
        }
        vocab.insert("Ġ".into(), json!(197)); // space
        vocab.insert("Ċ".into(), json!(198)); // newline
        for (idx, tok) in [
            "as", "ass", "assi", "assis", "assist", "assista", "assistan",
            "He", "Hel", "Hell",
            "Ġw", "Ġwo", "Ġwor", "Ġworl",
        ]
        .iter()
        .enumerate()
        {
            vocab.insert((*tok).into(), json!(300 + idx as u64));
        }
        vocab.insert("Hello".into(), json!(500));
        vocab.insert("Ġworld".into(), json!(501));
        vocab.insert("assistant".into(), json!(77091));

        std::fs::write(dir.join("vocab.json"), Value::Object(vocab).to_string()).unwrap();
        // Build merges for "assistant", "Hello", "Ġworld"
        let merges = [
            "#version: 0.2",
            "a s",
            "as s",
            "ass i",
            "assi s",
            "assis t",
            "assist a",
            "assista n",
            "assistan t",
            "H e",
            "He l",
            "Hel l",
            "Hell o",
            "Ġ w",
            "Ġw o",
            "Ġwo r",
            "Ġwor l",
            "Ġworl d",
        ]
        .join("\n");
        std::fs::write(dir.join("merges.txt"), merges).unwrap();

        let tok_cfg = json!({
            "added_tokens_decoder": {
                "151644": {"content": "<|im_start|>", "special": true, "normalized": false},
                "151645": {"content": "<|im_end|>", "special": true, "normalized": false},
                "151671": {"content": "<tts_pad>", "special": true, "normalized": false},
                "151672": {"content": "<tts_text_bos>", "special": true, "normalized": false},
                "151673": {"content": "<tts_text_eod>", "special": true, "normalized": false},
            }
        });
        std::fs::write(dir.join("tokenizer_config.json"), tok_cfg.to_string()).unwrap();
    }
}

#[cfg(test)]
mod tests {
    use super::test_helpers::write_synthetic_qwen2_bpe_snapshot;
    use super::*;
    use crate::config::DEFAULT_TTS_VOICE;

    #[test]
    fn loads_vocab_merges_and_builds_exact_non_streaming_prompt_layout() {
        let dir = tempfile::tempdir().unwrap();
        write_synthetic_qwen2_bpe_snapshot(dir.path());
        let tok = Qwen3TtsTokenizer::from_snapshot(dir.path()).unwrap();
        let cfg = Qwen3TtsConfig::custom_voice_0b6_default();

        // 1. Auto language + non-dialect speaker (vivian=3065) -> 4 meta_codec_ids, prefill_len = 10 + N
        let r_auto = cfg
            .resolve_voice_and_language(Some("vivian"), Some("auto"), DEFAULT_TTS_VOICE)
            .unwrap();
        let p_auto = tok
            .build_non_streaming_prompt("Hello world", &r_auto, &cfg)
            .unwrap();
        assert_eq!(p_auto.role_ids, [151644, 77091, 198]);
        assert_eq!(p_auto.meta_codec_ids, vec![2155, 2156, 2157, 3065]);
        assert!(!p_auto.text_ids.is_empty());
        assert_eq!(p_auto.prefill_len, 10 + p_auto.text_ids.len());

        // 2. Explicit language (english=2050) -> 5 meta_codec_ids, prefill_len = 11 + N
        let r_en = cfg
            .resolve_voice_and_language(Some("ryan"), Some("english"), DEFAULT_TTS_VOICE)
            .unwrap();
        let p_en = tok
            .build_non_streaming_prompt("Hello world", &r_en, &cfg)
            .unwrap();
        assert_eq!(p_en.meta_codec_ids, vec![2154, 2156, 2050, 2157, 3061]);
        assert_eq!(p_en.prefill_len, 11 + p_en.text_ids.len());

        // 3. Dialect speaker (eric=2875, language=auto -> sichuan_dialect=2062) -> 5 meta_codec_ids
        let r_eric = cfg
            .resolve_voice_and_language(Some("eric"), None, DEFAULT_TTS_VOICE)
            .unwrap();
        let p_eric = tok
            .build_non_streaming_prompt("Hello", &r_eric, &cfg)
            .unwrap();
        assert_eq!(p_eric.meta_codec_ids, vec![2154, 2156, 2062, 2157, 2875]);
        assert_eq!(p_eric.prefill_len, 11 + p_eric.text_ids.len());
    }

    #[test]
    fn real_snapshot_tokenizer_matches_python_oracle_when_env_set() {
        let Some(snap) = std::env::var_os("CUTEAFD_TEST_TTS_SNAPSHOT") else {
            return;
        };
        let snap = std::path::PathBuf::from(snap);
        let tok = Qwen3TtsTokenizer::from_snapshot(&snap).unwrap();
        let cfg = Qwen3TtsConfig::from_snapshot(&snap).unwrap();
        let resolved = cfg
            .resolve_voice_and_language(Some("vivian"), Some("auto"), DEFAULT_TTS_VOICE)
            .unwrap();

        if let Some(cases_path) = std::env::var_os("CUTEAFD_TEST_TTS_PY_CASES") {
            let raw = std::fs::read_to_string(cases_path).unwrap();
            let cases: Vec<Value> = serde_json::from_str(&raw).unwrap();
            for (idx, item) in cases.iter().enumerate() {
                let text = item["text"].as_str().unwrap();
                let py_ids: Vec<i32> = item["ids"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_i64().unwrap() as i32)
                    .collect();
                let rs_ids = tok.encode(text).unwrap();
                assert_eq!(
                    rs_ids, py_ids,
                    "case {idx} token ID mismatch between Rust Qwen3TtsTokenizer and PurePythonQwen2Tokenizer for {text:?}"
                );
                if !text.contains("<|im_start|>") {
                    let prompt = tok.build_non_streaming_prompt(text, &resolved, &cfg).unwrap();
                    assert_eq!(
                        prompt.text_ids, py_ids,
                        "case {idx} framed slice mismatch for {text:?}"
                    );
                }
            }
        }
    }
}
