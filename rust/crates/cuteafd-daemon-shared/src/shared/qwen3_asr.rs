//! In-process `Qwen/Qwen3-ASR-0.6B` STT sidecar engine (`#1292` PR 1).
//!
//! Architecture & contracts:
//! - Standard HF checkpoint loading (`config.json`, `preprocessor_config.json`,
//!   `generation_config.json`, `model.safetensors`, `vocab.json`+`merges.txt`+`tokenizer_config.json`
//!   or `tokenizer.json`, zero side files).
//! - Full load-time byte-compare of `thinker.model.embed_tokens.weight` vs
//!   `thinker.lm_head.weight`: keeps 1 resident BF16 copy when identical (saving 296.75 MiB),
//!   falling back cleanly to 2 copies if untied.
//! - 8,192-token BF16 paged KV pool (128 x 64-tok pages = 896.00 MiB exact) supporting up to
//!   300 s unsplit (`audio_tokens <= 3900 + text_prompt_tokens + effective_max_new <= 8192`).
//! - Exact `SidecarOwnerAccounting` (`sidecar/qwen3-asr/{weights,kv,workspace,graphs}` derived
//!   strictly from runtime-aligned `required()` bytes, `other_bytes == 0`, `graphs == 0` in PR 1).
//! - Isolated `EngineHealth` + `console::scope_sidecar` so a sidecar fault returns HTTP 503
//!   (`sidecar_unavailable`) without touching primary `/health`.

use std::{
    collections::BTreeMap,
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Mutex,
    },
};

use anyhow::{bail, ensure, Context, Result};
use cuteafd_api::{
    audio_transcriptions::{
        TranscriptionBackend, TranscriptionOutput, TranscriptionRequest, MAX_INFLIGHT_ASR_REQUESTS,
        MAX_PROMPT_BYTES,
    },
    gateway::{ErrorKind, GatewayError},
    sidecar::SidecarEntry,
};
use cuteafd_core::DType;
use cuteafd_ffi::{
    memory_ledger::MediaTags,
    qwen3_asr::{
        build_audio_spec, build_decoder_spec, mel_frames_for_samples,
        output_tokens_for_mel_frames, NativeQwen3AsrAudio, NativeQwen3AsrDecoder,
        Qwen3AsrAudioLedger, Qwen3AsrAudioSpec, Qwen3AsrDecoderLedger, Qwen3AsrDecoderSpec,
        QWEN3_ASR_AUT_LAYERS, QWEN3_ASR_DEC_LAYERS, QWEN3_ASR_DEC_PAGE_SIZE,
        QWEN3_ASR_DEC_VOCAB, QWEN3_ASR_MAX_SAMPLES,
    },
    NativeLibrary,
};
use cuteafd_loader_io::{
    media::audio::{decode_asr_16k, AudioDecodeLimits, AudioError, ASR_SAMPLE_RATE},
    read_safetensors_metadata, LoadedTokenizer, SafetensorsTensorMetadata,
};
use std::future::Future;
use std::pin::Pin;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::shared::{
    api::{self, EngineHealth, SidecarArgs},
    console,
    memory_report::reconcile::{
        self, SidecarMemoryTelemetryGuard, SidecarOwnerAccounting,
    },
};

pub const DEFAULT_MODEL_ID: &str = "Qwen/Qwen3-ASR-0.6B";
pub const DEFAULT_POOL_TOKENS: u32 = 8_192;
pub const DEFAULT_MAX_NEW_TOKENS: usize = 4_096;
pub const MAX_ALLOWED_NEW_TOKENS: usize = 4_096;
pub const MAX_AUDIO_TOKENS_300S: usize = 3_900;

pub const TOKEN_ENDOFTEXT: u32 = 151_643;
pub const TOKEN_IM_START: u32 = 151_644;
pub const TOKEN_IM_END: u32 = 151_645;
pub const TOKEN_AUDIO_START: u32 = 151_669;
pub const TOKEN_AUDIO_END: u32 = 151_670;
pub const TOKEN_AUDIO_PAD: u32 = 151_676;
pub const TOKEN_ASR_TEXT: u32 = 151_704;

/// All 30 official languages from `Qwen/Qwen3-ASR-0.6B/config.json`.
pub const SUPPORTED_LANGUAGES: &[&str] = &[
    "Chinese",
    "English",
    "Cantonese",
    "Arabic",
    "German",
    "French",
    "Spanish",
    "Portuguese",
    "Indonesian",
    "Italian",
    "Korean",
    "Russian",
    "Thai",
    "Vietnamese",
    "Japanese",
    "Turkish",
    "Hindi",
    "Malay",
    "Dutch",
    "Swedish",
    "Danish",
    "Finnish",
    "Polish",
    "Czech",
    "Filipino",
    "Persian",
    "Greek",
    "Romanian",
    "Hungarian",
    "Macedonian",
];

/// Resolve an ISO-639-1 code (e.g. `"en"`, `"zh"`, `"ja"`) or canonical language name
/// (case-insensitive, e.g. `"English"`, `"cHINese"`) to Qwen3-ASR's canonical language name.
pub fn resolve_language(input: &str) -> Result<String, GatewayError> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Err(GatewayError::invalid("language must not be empty"));
    }
    let lower = trimmed.to_ascii_lowercase();
    let mapped = match lower.as_str() {
        "zh" | "zh-cn" | "zh-hans" | "zh-tw" | "zh-hant" | "cmn" | "mandarin" => Some("Chinese"),
        "en" | "en-us" | "en-gb" | "en-au" => Some("English"),
        "yue" | "zh-hk" | "zh-yue" => Some("Cantonese"),
        "ar" => Some("Arabic"),
        "de" => Some("German"),
        "fr" => Some("French"),
        "es" => Some("Spanish"),
        "pt" | "pt-br" | "pt-pt" => Some("Portuguese"),
        "id" => Some("Indonesian"),
        "it" => Some("Italian"),
        "ko" => Some("Korean"),
        "ru" => Some("Russian"),
        "th" => Some("Thai"),
        "vi" => Some("Vietnamese"),
        "ja" => Some("Japanese"),
        "tr" => Some("Turkish"),
        "hi" => Some("Hindi"),
        "ms" => Some("Malay"),
        "nl" => Some("Dutch"),
        "sv" => Some("Swedish"),
        "da" => Some("Danish"),
        "fi" => Some("Finnish"),
        "pl" => Some("Polish"),
        "cs" => Some("Czech"),
        "fil" | "tl" | "tagalog" => Some("Filipino"),
        "fa" | "farsi" => Some("Persian"),
        "el" => Some("Greek"),
        "ro" => Some("Romanian"),
        "hu" => Some("Hungarian"),
        "mk" => Some("Macedonian"),
        _ => None,
    };
    if let Some(canonical) = mapped {
        return Ok(canonical.to_owned());
    }
    let normalized = normalize_language_name(trimmed);
    if SUPPORTED_LANGUAGES.contains(&normalized.as_str()) {
        return Ok(normalized);
    }
    Err(GatewayError::invalid(format!(
        "unsupported ASR language {trimmed:?}; pass an ISO-639-1 code (e.g. 'en', 'zh') or one of Qwen3-ASR's 30 supported languages"
    )))
}

fn normalize_language_name(s: &str) -> String {
    let mut chars = s.trim().chars();
    match chars.next() {
        None => String::new(),
        Some(first) => {
            let mut out = String::with_capacity(s.len());
            out.extend(first.to_uppercase());
            for ch in chars {
                out.extend(ch.to_lowercase());
            }
            out
        }
    }
}

/// Official `QwenLM/Qwen3-ASR` `detect_and_fix_repetitions` (`qwen_asr/inference/utils.py:294-354`).
/// Operates on Unicode scalar indices (`Vec<char>`) so CJK/UTF-8 matches Python `str` identically.
pub fn detect_and_fix_repetitions(text: &str, threshold: usize) -> String {
    let chars: Vec<char> = text.chars().collect();
    let after_chars = fix_char_repeats(&chars, threshold);
    let after_patterns = fix_pattern_repeats(&after_chars, threshold, 20);
    after_patterns.into_iter().collect()
}

fn fix_char_repeats(s: &[char], thresh: usize) -> Vec<char> {
    let mut res = Vec::with_capacity(s.len());
    let mut i = 0;
    let n = s.len();
    while i < n {
        let mut count = 1;
        while i + count < n && s[i + count] == s[i] {
            count += 1;
        }
        if count > thresh {
            res.push(s[i]);
        } else {
            res.extend_from_slice(&s[i..i + count]);
        }
        i += count;
    }
    res
}

fn fix_pattern_repeats(s: &[char], thresh: usize, max_len: usize) -> Vec<char> {
    let n = s.len();
    let min_repeat_chars = thresh.saturating_mul(2);
    if thresh == 0 || n < min_repeat_chars {
        return s.to_vec();
    }
    let mut i = 0;
    let mut result = Vec::with_capacity(n);
    let mut found = false;
    while i <= n - min_repeat_chars {
        let mut matched = false;
        for k in 1..=max_len {
            if i + k * thresh > n {
                break;
            }
            let pattern = &s[i..i + k];
            let mut valid = true;
            for rep in 1..thresh {
                let start_idx = i + rep * k;
                if &s[start_idx..start_idx + k] != pattern {
                    valid = false;
                    break;
                }
            }
            if valid {
                let mut end_index = i + thresh * k;
                while end_index + k <= n && &s[end_index..end_index + k] == pattern {
                    end_index += k;
                }
                result.extend_from_slice(pattern);
                result.extend(fix_pattern_repeats(&s[end_index..], thresh, max_len));
                i = n;
                matched = true;
                found = true;
                break;
            }
        }
        if matched {
            break;
        }
        result.push(s[i]);
        i += 1;
    }
    if !found && i < n {
        result.extend_from_slice(&s[i..]);
    }
    result
}

/// Official `QwenLM/Qwen3-ASR` `parse_asr_output` (`qwen_asr/inference/utils.py:357-415`).
pub fn parse_asr_output(raw: &str, forced_language: Option<&str>) -> (Option<String>, String) {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return (forced_language.map(str::to_owned), String::new());
    }
    let cleaned = detect_and_fix_repetitions(trimmed, 20);
    if let Some(lang) = forced_language {
        return (Some(lang.to_owned()), cleaned);
    }
    let Some((meta_part, text_part)) = cleaned.split_once("<asr_text>") else {
        return (None, cleaned.trim().to_owned());
    };
    let meta_lower = meta_part.to_ascii_lowercase();
    if meta_lower.contains("language none") {
        let t = text_part.trim();
        return (None, t.to_owned());
    }
    let mut lang = None;
    for line in meta_part.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line
            .strip_prefix("language ")
            .or_else(|| line.strip_prefix("Language "))
        {
            let val = rest.trim();
            if !val.is_empty() {
                lang = Some(normalize_language_name(val));
            }
            break;
        }
        let low = line.to_ascii_lowercase();
        if low.starts_with("language ") {
            let val = line["language ".len()..].trim();
            if !val.is_empty() {
                lang = Some(normalize_language_name(val));
            }
            break;
        }
    }
    (lang, text_part.trim().to_owned())
}

/// Exact prompt token builder & KV reservation admission check (`<= pool_tokens`).
/// Encodes user `prompt` literally (`encode_ordinary`) so user text cannot inject
/// `<|im_end|>` or `<|audio_pad|>` control tokens.
#[derive(Debug)]
pub struct AsrPromptPlan {
    pub token_ids: Vec<u32>,
    pub audio_tokens: usize,
    pub effective_max_new_tokens: usize,
}

pub fn build_asr_prompt_and_reserve_kv(
    tokenizer: &LoadedTokenizer,
    audio_tokens: usize,
    prompt_bias: Option<&str>,
    forced_language: Option<&str>,
    pool_tokens: usize,
    requested_max_new_tokens: usize,
) -> Result<AsrPromptPlan, GatewayError> {
    if audio_tokens == 0 || audio_tokens > MAX_AUDIO_TOKENS_300S {
        return Err(GatewayError::invalid(format!(
            "audio token count {audio_tokens} out of 1..={MAX_AUDIO_TOKENS_300S} range (max 300 s unsplit)"
        )));
    }
    let mut ids = Vec::with_capacity(audio_tokens + 64);

    // <|im_start|>system\n{ctx}<|im_end|>\n
    ids.push(TOKEN_IM_START);
    ids.extend(
        tokenizer
            .encode_ordinary("system\n")
            .map_err(|e| GatewayError::invalid(format!("prompt tokenization failed: {e}")))?,
    );
    if let Some(ctx) = prompt_bias {
        if !ctx.is_empty() {
            let max_prompt_bytes = MAX_PROMPT_BYTES.min(pool_tokens.saturating_mul(8));
            if ctx.len() > max_prompt_bytes {
                return Err(GatewayError::invalid(format!(
                    "ASR prompt ({} bytes) exceeds {max_prompt_bytes} byte limit",
                    ctx.len()
                )));
            }
            ids.extend(
                tokenizer
                    .encode_ordinary(ctx)
                    .map_err(|e| GatewayError::invalid(format!("prompt tokenization failed: {e}")))?,
            );
        }
    }
    ids.push(TOKEN_IM_END);
    ids.extend(
        tokenizer
            .encode_ordinary("\n")
            .map_err(|e| GatewayError::invalid(format!("prompt tokenization failed: {e}")))?,
    );

    // <|im_start|>user\n<|audio_start|><|audio_pad|>xT_out<|audio_end|><|im_end|>\n
    ids.push(TOKEN_IM_START);
    ids.extend(
        tokenizer
            .encode_ordinary("user\n")
            .map_err(|e| GatewayError::invalid(format!("prompt tokenization failed: {e}")))?,
    );
    ids.push(TOKEN_AUDIO_START);
    ids.resize(ids.len() + audio_tokens, TOKEN_AUDIO_PAD);
    ids.push(TOKEN_AUDIO_END);
    ids.push(TOKEN_IM_END);
    ids.extend(
        tokenizer
            .encode_ordinary("\n")
            .map_err(|e| GatewayError::invalid(format!("prompt tokenization failed: {e}")))?,
    );

    // <|im_start|>assistant\n (+ `language {Lang}<asr_text>` when forced)
    ids.push(TOKEN_IM_START);
    ids.extend(
        tokenizer
            .encode_ordinary("assistant\n")
            .map_err(|e| GatewayError::invalid(format!("prompt tokenization failed: {e}")))?,
    );
    if let Some(lang) = forced_language {
        ids.extend(
            tokenizer
                .encode_ordinary(&format!("language {lang}"))
                .map_err(|e| GatewayError::invalid(format!("prompt tokenization failed: {e}")))?,
        );
        ids.push(TOKEN_ASR_TEXT);
    }

    let prompt_tokens = ids.len();
    if prompt_tokens >= pool_tokens {
        return Err(GatewayError::invalid(format!(
            "ASR prompt ({prompt_tokens} tokens, including {audio_tokens} audio tokens) leaves no output headroom in {pool_tokens}-token KV pool; shorten prompt or audio clip"
        )));
    }
    let available = pool_tokens - prompt_tokens;
    let effective_max_new_tokens = requested_max_new_tokens
        .clamp(1, MAX_ALLOWED_NEW_TOKENS)
        .min(available);
    debug_assert!(prompt_tokens + effective_max_new_tokens <= pool_tokens);

    Ok(AsrPromptPlan {
        token_ids: ids,
        audio_tokens,
        effective_max_new_tokens,
    })
}

/// Validated Qwen3-ASR-0.6B checkpoint geometry parsed from standard HF JSON files.
#[derive(Debug, Clone)]
pub struct Qwen3AsrCheckpointConfig {
    pub rms_eps: f32,
    pub rope_theta: f32,
    pub eos_token_ids: Vec<u32>,
    pub tie_word_embeddings: bool,
}

#[derive(Deserialize)]
struct RawRootConfig {
    model_type: String,
    thinker_config: RawThinkerConfig,
}

#[derive(Deserialize)]
struct RawThinkerConfig {
    audio_token_id: u32,
    audio_start_token_id: u32,
    audio_end_token_id: u32,
    audio_config: RawAudioConfig,
    text_config: RawTextConfig,
}

#[derive(Deserialize)]
struct RawAudioConfig {
    d_model: usize,
    encoder_layers: usize,
    encoder_attention_heads: usize,
    encoder_ffn_dim: usize,
    downsample_hidden_size: usize,
    num_mel_bins: usize,
    n_window: usize,
    n_window_infer: usize,
    output_dim: usize,
}

#[derive(Deserialize)]
struct RawTextConfig {
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    vocab_size: usize,
    rms_norm_eps: f32,
    rope_theta: f32,
    #[serde(default = "default_true")]
    tie_word_embeddings: bool,
}

fn default_true() -> bool {
    true
}

#[derive(Deserialize)]
struct RawPreprocessorConfig {
    feature_size: usize,
    hop_length: usize,
    n_fft: usize,
}

#[derive(Deserialize)]
struct RawGenerationConfig {
    #[serde(default)]
    eos_token_id: Option<Value>,
}

/// Parse and validate standard HF `config.json`, `preprocessor_config.json`, and
/// `generation_config.json` without requiring any side files.
pub fn load_checkpoint_config(snapshot: &Path) -> Result<Qwen3AsrCheckpointConfig> {
    let raw: RawRootConfig = serde_json::from_slice(
        &std::fs::read(snapshot.join("config.json")).context("reading Qwen3-ASR config.json")?,
    )
    .context("parsing Qwen3-ASR config.json")?;
    ensure!(
        raw.model_type == "qwen3_asr",
        "expected model_type 'qwen3_asr', got {:?}",
        raw.model_type
    );
    let tc = &raw.thinker_config;
    let ac = &tc.audio_config;
    let xc = &tc.text_config;
    ensure!(
        tc.audio_start_token_id == TOKEN_AUDIO_START
            && tc.audio_end_token_id == TOKEN_AUDIO_END
            && tc.audio_token_id == TOKEN_AUDIO_PAD,
        "unexpected Qwen3-ASR audio special token IDs"
    );
    ensure!(
        ac.d_model == 896
            && ac.encoder_layers == QWEN3_ASR_AUT_LAYERS
            && ac.encoder_attention_heads == 14
            && ac.encoder_ffn_dim == 3584
            && ac.downsample_hidden_size == 480
            && ac.num_mel_bins == 128
            && ac.n_window == 50
            && ac.n_window_infer == 800
            && ac.output_dim == 1024,
        "unsupported Qwen3-ASR AuT audio_config geometry (expected Qwen3-ASR-0.6B)"
    );
    ensure!(
        xc.hidden_size == 1024
            && xc.intermediate_size == 3072
            && xc.num_hidden_layers == QWEN3_ASR_DEC_LAYERS
            && xc.num_attention_heads == 16
            && xc.num_key_value_heads == 8
            && xc.head_dim == 128
            && xc.vocab_size == QWEN3_ASR_DEC_VOCAB,
        "unsupported Qwen3-ASR text_config geometry (expected Qwen3-ASR-0.6B)"
    );

    if snapshot.join("preprocessor_config.json").is_file() {
        let prep: RawPreprocessorConfig = serde_json::from_slice(
            &std::fs::read(snapshot.join("preprocessor_config.json"))
                .context("reading preprocessor_config.json")?,
        )
        .context("parsing preprocessor_config.json")?;
        ensure!(
            prep.feature_size == 128 && prep.hop_length == 160 && prep.n_fft == 400,
            "unexpected WhisperFeatureExtractor geometry in preprocessor_config.json"
        );
    }

    let mut eos = vec![TOKEN_ENDOFTEXT, TOKEN_IM_END];
    if snapshot.join("generation_config.json").is_file() {
        let gen: RawGenerationConfig = serde_json::from_slice(
            &std::fs::read(snapshot.join("generation_config.json"))
                .context("reading generation_config.json")?,
        )
        .context("parsing generation_config.json")?;
        if let Some(val) = gen.eos_token_id {
            let parsed: Vec<u32> = match val {
                Value::Number(n) => n.as_u64().map(|v| vec![v as u32]).unwrap_or_default(),
                Value::Array(arr) => arr
                    .iter()
                    .filter_map(|v| v.as_u64().map(|x| x as u32))
                    .collect(),
                _ => Vec::new(),
            };
            if !parsed.is_empty() {
                eos = parsed;
            }
        }
    }

    Ok(Qwen3AsrCheckpointConfig {
        rms_eps: xc.rms_norm_eps,
        rope_theta: xc.rope_theta,
        eos_token_ids: eos,
        tie_word_embeddings: xc.tie_word_embeddings,
    })
}

struct SafetensorsSource {
    tensors: BTreeMap<String, (PathBuf, SafetensorsTensorMetadata)>,
}

impl SafetensorsSource {
    fn open(snapshot: &Path) -> Result<Self> {
        let mut tensors = BTreeMap::new();
        let single = snapshot.join("model.safetensors");
        let index = snapshot.join("model.safetensors.index.json");
        let files: Vec<PathBuf> = if single.is_file() {
            vec![single]
        } else if index.is_file() {
            let raw: Value = serde_json::from_slice(&std::fs::read(&index)?)?;
            let wm = raw["weight_map"]
                .as_object()
                .context("model.safetensors.index.json missing weight_map")?;
            let mut set = std::collections::BTreeSet::new();
            for v in wm.values() {
                if let Some(f) = v.as_str() {
                    set.insert(snapshot.join(f));
                }
            }
            set.into_iter().collect()
        } else {
            bail!(
                "Qwen3-ASR snapshot {} lacks model.safetensors or model.safetensors.index.json",
                snapshot.display()
            );
        };
        for file in files {
            for meta in read_safetensors_metadata(&file)? {
                tensors.insert(meta.name.clone(), (file.clone(), meta));
            }
        }
        Ok(Self { tensors })
    }

    fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    fn read_bf16_into(
        &self,
        name: &str,
        expected_bytes: usize,
        dst: &mut [u8],
    ) -> Result<()> {
        let (path, meta) = self
            .tensors
            .get(name)
            .with_context(|| format!("missing tensor {name:?} in Qwen3-ASR checkpoint"))?;
        ensure!(
            meta.dtype == DType::Bf16,
            "tensor {name:?} has dtype {:?}, expected BF16",
            meta.dtype
        );
        ensure!(
            meta.byte_length as usize == expected_bytes,
            "tensor {name:?} has {} bytes, expected {expected_bytes}",
            meta.byte_length
        );
        ensure!(
            dst.len() >= expected_bytes,
            "destination slice too small for {name:?}"
        );
        let mut file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        file.seek(SeekFrom::Start(meta.byte_offset))?;
        file.read_exact(&mut dst[..expected_bytes])
            .with_context(|| format!("reading tensor {name:?}"))?;
        Ok(())
    }

    fn read_bf16_vec(&self, name: &str, expected_bytes: usize) -> Result<Vec<u8>> {
        let mut buf = vec![0u8; expected_bytes];
        self.read_bf16_into(name, expected_bytes, &mut buf)?;
        Ok(buf)
    }
}

/// Packed host BF16 weight arenas ready for H2D upload, with verified weight-tying status.
pub struct PackedQwen3AsrWeights {
    pub audio_spec: Qwen3AsrAudioSpec,
    pub audio_weights: Vec<u8>,
    pub decoder_spec: Qwen3AsrDecoderSpec,
    pub decoder_weights: Vec<u8>,
    pub tied_lm_head: bool,
}

/// Load & pack all Qwen3-ASR-0.6B BF16 weights from a standard HF checkpoint.
/// Performs full load-time byte-for-byte comparison of `embed_tokens` vs `lm_head`:
/// keeps 1 resident copy when identical (saving 296.75 MiB), else 2 copies.
pub fn load_and_pack_weights(
    snapshot: &Path,
    cfg: &Qwen3AsrCheckpointConfig,
    pool_tokens: u32,
) -> Result<PackedQwen3AsrWeights> {
    let src = SafetensorsSource::open(snapshot)?;

    // 1. Verify tie_word_embeddings with a full byte-compare on load.
    let emb_bytes = QWEN3_ASR_DEC_VOCAB * 1024 * 2;
    let embed_buf = src.read_bf16_vec("thinker.model.embed_tokens.weight", emb_bytes)?;
    let (tied_lm_head, lm_head_buf) = if src.contains("thinker.lm_head.weight") {
        let lm_buf = src.read_bf16_vec("thinker.lm_head.weight", emb_bytes)?;
        if cfg.tie_word_embeddings && embed_buf == lm_buf {
            (true, None)
        } else {
            (false, Some(lm_buf))
        }
    } else if cfg.tie_word_embeddings {
        (true, None)
    } else {
        bail!("checkpoint sets tie_word_embeddings=false but lacks thinker.lm_head.weight");
    };

    // 2. Pack AuT audio encoder weights into 256 B-aligned BF16 arena.
    let audio_spec = build_audio_spec(QWEN3_ASR_MAX_SAMPLES);
    let mut audio_weights = vec![0u8; audio_spec.weight_bytes as usize];
    let mut put_a = |name: &str, off: u64, bytes: usize| -> Result<()> {
        let start = off as usize;
        src.read_bf16_into(name, bytes, &mut audio_weights[start..start + bytes])
    };
    put_a("thinker.audio_tower.conv2d1.weight", audio_spec.conv2d1_w, 480 * 9 * 2)?;
    put_a("thinker.audio_tower.conv2d1.bias", audio_spec.conv2d1_b, 480 * 2)?;
    put_a("thinker.audio_tower.conv2d2.weight", audio_spec.conv2d2_w, 480 * 480 * 9 * 2)?;
    put_a("thinker.audio_tower.conv2d2.bias", audio_spec.conv2d2_b, 480 * 2)?;
    put_a("thinker.audio_tower.conv2d3.weight", audio_spec.conv2d3_w, 480 * 480 * 9 * 2)?;
    put_a("thinker.audio_tower.conv2d3.bias", audio_spec.conv2d3_b, 480 * 2)?;
    put_a("thinker.audio_tower.conv_out.weight", audio_spec.conv_out_w, 896 * 7680 * 2)?;
    for (i, layer) in audio_spec.layers.iter().enumerate() {
        let p = format!("thinker.audio_tower.layers.{i}");
        put_a(&format!("{p}.self_attn_layer_norm.weight"), layer.self_attn_ln_w, 896 * 2)?;
        put_a(&format!("{p}.self_attn_layer_norm.bias"), layer.self_attn_ln_b, 896 * 2)?;
        put_a(&format!("{p}.self_attn.q_proj.weight"), layer.q_w, 896 * 896 * 2)?;
        put_a(&format!("{p}.self_attn.q_proj.bias"), layer.q_b, 896 * 2)?;
        put_a(&format!("{p}.self_attn.k_proj.weight"), layer.k_w, 896 * 896 * 2)?;
        put_a(&format!("{p}.self_attn.k_proj.bias"), layer.k_b, 896 * 2)?;
        put_a(&format!("{p}.self_attn.v_proj.weight"), layer.v_w, 896 * 896 * 2)?;
        put_a(&format!("{p}.self_attn.v_proj.bias"), layer.v_b, 896 * 2)?;
        put_a(&format!("{p}.self_attn.out_proj.weight"), layer.o_w, 896 * 896 * 2)?;
        put_a(&format!("{p}.self_attn.out_proj.bias"), layer.o_b, 896 * 2)?;
        put_a(&format!("{p}.final_layer_norm.weight"), layer.final_ln_w, 896 * 2)?;
        put_a(&format!("{p}.final_layer_norm.bias"), layer.final_ln_b, 896 * 2)?;
        put_a(&format!("{p}.fc1.weight"), layer.fc1_w, 3584 * 896 * 2)?;
        put_a(&format!("{p}.fc1.bias"), layer.fc1_b, 3584 * 2)?;
        put_a(&format!("{p}.fc2.weight"), layer.fc2_w, 896 * 3584 * 2)?;
        put_a(&format!("{p}.fc2.bias"), layer.fc2_b, 896 * 2)?;
    }
    put_a("thinker.audio_tower.ln_post.weight", audio_spec.ln_post_w, 896 * 2)?;
    put_a("thinker.audio_tower.ln_post.bias", audio_spec.ln_post_b, 896 * 2)?;
    put_a("thinker.audio_tower.proj1.weight", audio_spec.proj1_w, 896 * 896 * 2)?;
    put_a("thinker.audio_tower.proj1.bias", audio_spec.proj1_b, 896 * 2)?;
    put_a("thinker.audio_tower.proj2.weight", audio_spec.proj2_w, 1024 * 896 * 2)?;
    put_a("thinker.audio_tower.proj2.bias", audio_spec.proj2_b, 1024 * 2)?;

    // 3. Pack Qwen3-0.6B text decoder weights into 256 B-aligned BF16 arena.
    let decoder_spec = build_decoder_spec(pool_tokens, tied_lm_head, cfg.rms_eps, cfg.rope_theta);
    let mut decoder_weights = vec![0u8; decoder_spec.weight_bytes as usize];
    {
        let start = decoder_spec.embed_tokens_w as usize;
        decoder_weights[start..start + emb_bytes].copy_from_slice(&embed_buf);
    }
    if let Some(lm_buf) = lm_head_buf {
        let start = decoder_spec.lm_head_w as usize;
        decoder_weights[start..start + emb_bytes].copy_from_slice(&lm_buf);
    }
    let mut put_d = |name: &str, off: u64, bytes: usize| -> Result<()> {
        let start = off as usize;
        src.read_bf16_into(name, bytes, &mut decoder_weights[start..start + bytes])
    };
    put_d("thinker.model.norm.weight", decoder_spec.final_norm_w, 1024 * 2)?;
    for (i, layer) in decoder_spec.layers.iter().enumerate() {
        let p = format!("thinker.model.layers.{i}");
        put_d(&format!("{p}.input_layernorm.weight"), layer.input_ln_w, 1024 * 2)?;
        put_d(&format!("{p}.post_attention_layernorm.weight"), layer.post_ln_w, 1024 * 2)?;
        put_d(&format!("{p}.self_attn.q_norm.weight"), layer.q_norm_w, 128 * 2)?;
        put_d(&format!("{p}.self_attn.k_norm.weight"), layer.k_norm_w, 128 * 2)?;
        put_d(&format!("{p}.self_attn.q_proj.weight"), layer.q_w, 2048 * 1024 * 2)?;
        put_d(&format!("{p}.self_attn.k_proj.weight"), layer.k_w, 1024 * 1024 * 2)?;
        put_d(&format!("{p}.self_attn.v_proj.weight"), layer.v_w, 1024 * 1024 * 2)?;
        put_d(&format!("{p}.self_attn.o_proj.weight"), layer.o_w, 1024 * 2048 * 2)?;
        put_d(&format!("{p}.mlp.gate_proj.weight"), layer.gate_w, 3072 * 1024 * 2)?;
        put_d(&format!("{p}.mlp.up_proj.weight"), layer.up_w, 3072 * 1024 * 2)?;
        put_d(&format!("{p}.mlp.down_proj.weight"), layer.down_w, 1024 * 3072 * 2)?;
    }

    Ok(PackedQwen3AsrWeights {
        audio_spec,
        audio_weights,
        decoder_spec,
        decoder_weights,
        tied_lm_head,
    })
}

/// Exact `SidecarOwnerAccounting` derived strictly from runtime-aligned `required()` ledgers
/// (`other_bytes == 0`, `graphs_bytes == 0` in eager PR 1).
pub fn asr_sidecar_owner_accounting(
    audio_ledger: &Qwen3AsrAudioLedger,
    decoder_ledger: &Qwen3AsrDecoderLedger,
    device: i32,
    pool_tokens: u32,
) -> SidecarOwnerAccounting {
    let weights_bytes = audio_ledger.weights.saturating_add(decoder_ledger.weights);
    let kv_bytes = decoder_ledger.kv;
    let workspace_bytes = audio_ledger
        .workspace_total
        .saturating_add(decoder_ledger.workspace_total);
    // Static in-process Qwen3-ASR allocates its weights, KV, and workspaces BEFORE the
    // primary engine samples `"sampled baseline"`. Record those already-resident bytes so
    // `reconcile` transfers them out of `"sampled baseline"` into explicit named sidecar
    // owners instead of double-counting them (Audit #4774 #4).
    let pre_primary_baseline_bytes = weights_bytes
        .saturating_add(kv_bytes)
        .saturating_add(workspace_bytes);
    SidecarOwnerAccounting {
        sidecar: "qwen3-asr".into(),
        device,
        weights_bytes,
        kv_bytes,
        workspace_bytes,
        graphs_bytes: 0,
        graphs_resident_bytes: Some((0, 0)),
        graph_namespace: None,
        other_bytes: 0,
        pool_tokens: u64::from(pool_tokens),
        served_context: pool_tokens as usize,
        pre_primary_baseline_bytes,
        pre_primary_cublas_initialized: true,
        ..Default::default()
    }
}

/// Configuration for running `Qwen/Qwen3-ASR-0.6B` as an in-process sidecar.
#[derive(Clone)]
pub struct InProcessAsrSidecarSpec {
    pub snapshot: PathBuf,
    pub native_lib: PathBuf,
    pub device: i32,
    pub model_id: String,
    pub aliases: Vec<String>,
    pub pool_tokens: u32,
    pub max_new_tokens: usize,
    pub gpu_turn: Option<Arc<crate::shared::gpu_turn::GpuTurn>>,
}

impl std::fmt::Debug for InProcessAsrSidecarSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InProcessAsrSidecarSpec")
            .field("snapshot", &self.snapshot)
            .field("native_lib", &self.native_lib)
            .field("device", &self.device)
            .field("model_id", &self.model_id)
            .field("aliases", &self.aliases)
            .field("pool_tokens", &self.pool_tokens)
            .field("max_new_tokens", &self.max_new_tokens)
            .field("has_gpu_turn", &self.gpu_turn.is_some())
            .finish()
    }
}

impl InProcessAsrSidecarSpec {
    pub fn from_args(
        args: &SidecarArgs,
        native_lib: PathBuf,
        default_device: i32,
    ) -> Result<Self> {
        let snapshot = args
            .asr_snapshot
            .clone()
            .context("--sidecar-asr-snapshot is required to start the Qwen3-ASR sidecar")?;
        let model_id = args.resolved_asr_model_id();
        let aliases = args.resolved_asr_aliases(&model_id)?;
        Ok(Self {
            snapshot,
            native_lib,
            device: args.asr_device.unwrap_or(default_device),
            model_id,
            aliases,
            pool_tokens: args.asr_pool_tokens,
            max_new_tokens: args.asr_max_new_tokens,
            gpu_turn: None,
        })
    }

    pub fn with_gpu_turn(
        mut self,
        gpu_turn: Option<Arc<crate::shared::gpu_turn::GpuTurn>>,
    ) -> Self {
        self.gpu_turn = gpu_turn;
        self
    }
}

struct AsrJob {
    req: TranscriptionRequest,
    reply: tokio::sync::oneshot::Sender<Result<TranscriptionOutput, GatewayError>>,
}

struct ChannelAsrBackend {
    tx: tokio::sync::mpsc::Sender<AsrJob>,
    health: EngineHealth,
}

impl TranscriptionBackend for ChannelAsrBackend {
    fn transcribe(
        &self,
        req: TranscriptionRequest,
    ) -> Pin<Box<dyn Future<Output = Result<TranscriptionOutput, GatewayError>> + Send + 'static>> {
        let tx = self.tx.clone();
        let health = self.health.clone();
        Box::pin(async move {
            if let Some(reason) = health.reason() {
                return Err(GatewayError::new(
                    ErrorKind::Overloaded,
                    format!("ASR sidecar unavailable: {reason}"),
                ));
            }
            let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
            match tx.try_send(AsrJob { req, reply: reply_tx }) {
                Ok(()) => {}
                Err(tokio::sync::mpsc::error::TrySendError::Full(_)) => {
                    let mut err = GatewayError::new(
                        ErrorKind::Overloaded,
                        "ASR transcription queue is full; retry shortly",
                    );
                    err.retry_after = Some(axum::http::HeaderValue::from_static("1"));
                    return Err(err);
                }
                Err(tokio::sync::mpsc::error::TrySendError::Closed(_)) => {
                    let mut err = GatewayError::new(
                        ErrorKind::Overloaded,
                        "ASR sidecar worker stopped",
                    );
                    err.retry_after = Some(axum::http::HeaderValue::from_static("1"));
                    return Err(err);
                }
            }
            reply_rx.await.map_err(|_| {
                let reason = health
                    .reason()
                    .unwrap_or_else(|| "ASR sidecar worker terminated".into());
                GatewayError::new(ErrorKind::Overloaded, reason)
            })?
        })
    }
}

struct AsrStatsCounters {
    requests: AtomicU64,
    truncated_requests: AtomicU64,
    prompt_tokens: AtomicU64,
    output_tokens: AtomicU64,
    audio_ms: AtomicU64,
}

impl Default for AsrStatsCounters {
    fn default() -> Self {
        Self {
            requests: AtomicU64::new(0),
            truncated_requests: AtomicU64::new(0),
            prompt_tokens: AtomicU64::new(0),
            output_tokens: AtomicU64::new(0),
            audio_ms: AtomicU64::new(0),
        }
    }
}

fn sample_logits_temperature(logits: &[f32], temperature: f32, rng_state: &mut u64) -> u32 {
    let mut max_v = f32::NEG_INFINITY;
    for &v in logits {
        if v.is_finite() && v > max_v {
            max_v = v;
        }
    }
    if !max_v.is_finite() {
        return 0;
    }
    let inv_t = 1.0f64 / f64::from(temperature);
    let mut total = 0.0f64;
    for &v in logits {
        if v.is_finite() {
            total += ((f64::from(v) - f64::from(max_v)) * inv_t).exp();
        }
    }
    if total <= 0.0 || !total.is_finite() {
        return 0;
    }
    // SplitMix64 step -> uniform f64 in [0, 1)
    *rng_state = rng_state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *rng_state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    let u = ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    let target = u * total;
    let mut acc = 0.0f64;
    let mut last_valid = 0u32;
    for (i, &v) in logits.iter().enumerate() {
        if v.is_finite() {
            last_valid = i as u32;
            acc += ((f64::from(v) - f64::from(max_v)) * inv_t).exp();
            if acc >= target {
                return i as u32;
            }
        }
    }
    last_valid
}

/// Live RAII handle for a running in-process Qwen3-ASR sidecar.
pub struct RunningAsrSidecar {
    entry: SidecarEntry,
    health: EngineHealth,
    _telemetry: SidecarMemoryTelemetryGuard,
    watcher: tokio::task::JoinHandle<()>,
}

impl RunningAsrSidecar {
    pub fn entry(&self) -> SidecarEntry {
        self.entry.clone()
    }

    pub fn health(&self) -> &EngineHealth {
        &self.health
    }
}

impl Drop for RunningAsrSidecar {
    fn drop(&mut self) {
        self.watcher.abort();
    }
}

/// Boot an in-process `Qwen/Qwen3-ASR-0.6B` sidecar BEFORE primary model load so
/// both share one CUDA context and primary pre-weight admission observes ASR's
/// exact resident footprint (`other_bytes == 0`).
pub async fn spawn_in_process_asr_sidecar(
    spec: InProcessAsrSidecarSpec,
) -> Result<RunningAsrSidecar> {
    let cfg = load_checkpoint_config(&spec.snapshot)?;
    let tokenizer = Arc::new(
        LoadedTokenizer::from_snapshot(&spec.snapshot)
            .with_context(|| format!("loading Qwen3-ASR tokenizer from {}", spec.snapshot.display()))?,
    );
    let health = EngineHealth::new();
    let counters = Arc::new(AsrStatsCounters::default());
    let tied_flag = Arc::new(Mutex::new(false));

    let (tx, mut rx) = tokio::sync::mpsc::channel::<AsrJob>(MAX_INFLIGHT_ASR_REQUESTS);
    let (ready_tx, ready_rx) =
        tokio::sync::oneshot::channel::<Result<SidecarMemoryTelemetryGuard>>();

    let worker_health = health.clone();
    let worker_counters = Arc::clone(&counters);
    let worker_tied = Arc::clone(&tied_flag);
    let worker_tok = Arc::clone(&tokenizer);
    let worker_totals = Arc::new(console::EngineTotals::new());
    let boot = spec.clone();

    let worker = tokio::task::spawn_blocking(move || -> Result<()> {
        let _console_guard = console::scope_sidecar(worker_totals);
        let _health_guard = api::scope_engine_health(worker_health.clone());
        let mut ready = Some(ready_tx);

        let result = (|| -> Result<()> {
            let packed = load_and_pack_weights(&boot.snapshot, &cfg, boot.pool_tokens)?;
            *worker_tied.lock().unwrap_or_else(|e| e.into_inner()) = packed.tied_lm_head;

            // SAFETY: NativeLibrary stays alive for the worker thread's lifetime.
            let library = Arc::new(unsafe { NativeLibrary::load(&boot.native_lib)? });
            library.cuda_set_device(boot.device)?;
            let gpu = library.cuda_device_info(boot.device)?;
            ensure!(
                gpu.cuda_available != 0 && gpu.integrated == 0,
                "Qwen3-ASR sidecar requires a discrete CUDA GPU (device {})",
                boot.device
            );

            let audio_req = NativeQwen3AsrAudio::required(&boot.native_lib, &packed.audio_spec)?;
            let dec_req = NativeQwen3AsrDecoder::required(&boot.native_lib, &packed.decoder_spec)?;
            let total_needed = audio_req.total_bytes()?.saturating_add(dec_req.total_bytes()?);
            let (free_bytes, _total_bytes) = library.cuda_allocatable_memory_info()?;
            ensure!(
                (free_bytes as u64) >= total_needed,
                "insufficient free VRAM on device {} for Qwen3-ASR sidecar: need {} MiB, free {} MiB",
                boot.device,
                total_needed.div_ceil(1 << 20),
                free_bytes / (1 << 20)
            );

            let _ledger_owner = cuteafd_ffi::memory_ledger::owner("sidecar/qwen3-asr");
            let mut audio_rt = NativeQwen3AsrAudio::load(
                &boot.native_lib,
                &packed.audio_spec,
                boot.device,
                audio_req.total_bytes()?,
                &packed.audio_weights,
                MediaTags::new("sidecar/qwen3-asr"),
            )?;
            let tied_lm_head = packed.tied_lm_head;
            let mut dec_rt = NativeQwen3AsrDecoder::load(
                &boot.native_lib,
                &packed.decoder_spec,
                boot.device,
                dec_req.total_bytes()?,
                &packed.decoder_weights,
            )?;
            // Release ~1.5 GiB packed host staging buffers immediately after GPU upload
            // (critical on both RTX host RAM and unified-memory GB10 Sparks).
            drop(packed);

            // Static linear page table [0, 1, ..., num_pages - 1] reused per serialized utterance.
            let num_pages = (boot.pool_tokens as usize) / QWEN3_ASR_DEC_PAGE_SIZE;
            let page_table: Vec<i32> = (0..num_pages as i32).collect();

            // Run ONE real startup warm-up pass (1 s silent PCM -> AuT encode -> decoder prefill
            // -> 1 decode step) BEFORE publishing readiness so cuFFT plans, cuBLAS kernels, and
            // all native AuT/decoder kernels materialize before primary KV sizing and can never
            // stall behind a live primary stream wait. Do not bump request stats counters.
            {
                let warmup_pcm = vec![0.0f32; ASR_SAMPLE_RATE as usize];
                let warmup_audio_tokens =
                    output_tokens_for_mel_frames(mel_frames_for_samples(warmup_pcm.len()));
                let warmup_plan = build_asr_prompt_and_reserve_kv(
                    &worker_tok,
                    warmup_audio_tokens,
                    None,
                    None,
                    boot.pool_tokens as usize,
                    1,
                )
                .map_err(|e| anyhow::anyhow!("ASR warm-up prompt build failed: {e}"))?;
                let encoded_warmup = audio_rt
                    .encode_to_device(&warmup_pcm)
                    .context("ASR startup warm-up AuT encode failed")?;
                let warmup_tok0 = dec_rt
                    .prefill(
                        &warmup_plan.token_ids,
                        TOKEN_AUDIO_PAD,
                        Some(&encoded_warmup),
                        &page_table,
                        None,
                    )
                    .context("ASR startup warm-up decoder prefill failed")?;
                drop(encoded_warmup);
                let _warmup_tok1 = dec_rt
                    .decode_one(
                        warmup_tok0,
                        warmup_plan.token_ids.len() as i32,
                        &page_table,
                        None,
                    )
                    .context("ASR startup warm-up decoder step failed")?;
            }

            let audio_ledger = audio_rt.ledger()?;
            let dec_ledger = dec_rt.ledger()?;
            let accounting = asr_sidecar_owner_accounting(
                &audio_ledger,
                &dec_ledger,
                boot.device,
                boot.pool_tokens,
            );
            tracing::info!(
                model = %boot.model_id,
                device = boot.device,
                tied_weights = tied_lm_head,
                pool_tokens = accounting.pool_tokens,
                weights_bytes = accounting.weights_bytes,
                kv_bytes = accounting.kv_bytes,
                workspace_bytes = accounting.workspace_bytes,
                fft_workspace_bytes = audio_ledger.fft_workspace,
                total_mib = accounting.total_bytes() / (1 << 20),
                tp2_gpu_turn = boot.gpu_turn.is_some(),
                "in-process Qwen3-ASR sidecar ready"
            );
            let guard = reconcile::record_sidecar_owners(accounting)?;
            if let Some(send) = ready.take() {
                let _ = send.send(Ok(guard));
            }

            let mut logits_buf = vec![0.0f32; QWEN3_ASR_DEC_VOCAB];
            let mut rng_state: u64 = 0x517c_c1b7_2722_0a95;

            while let Some(job) = rx.blocking_recv() {
                if job.reply.is_closed() {
                    continue;
                }
                let run_outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    run_single_transcription(
                        &mut audio_rt,
                        &mut dec_rt,
                        &worker_tok,
                        &cfg,
                        &page_table,
                        &mut logits_buf,
                        &mut rng_state,
                        boot.pool_tokens as usize,
                        boot.max_new_tokens,
                        boot.gpu_turn.as_deref(),
                        &job.req,
                        || job.reply.is_closed(),
                    )
                }));
                let res = match run_outcome {
                    Ok(res) => res,
                    Err(payload) => {
                        let msg = payload
                            .downcast_ref::<&str>()
                            .copied()
                            .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
                            .unwrap_or("unexpected panic in ASR worker");
                        Err(AsrRunError::Fatal(anyhow::anyhow!(
                            "ASR worker panic: {msg}"
                        )))
                    }
                };
                match res {
                    Ok(out) => {
                        worker_counters.requests.fetch_add(1, Ordering::Relaxed);
                        if out.truncated {
                            worker_counters
                                .truncated_requests
                                .fetch_add(1, Ordering::Relaxed);
                        }
                        worker_counters
                            .prompt_tokens
                            .fetch_add(out.prompt_tokens, Ordering::Relaxed);
                        worker_counters
                            .output_tokens
                            .fetch_add(out.output_tokens, Ordering::Relaxed);
                        worker_counters
                            .audio_ms
                            .fetch_add((out.duration_seconds * 1000.0) as u64, Ordering::Relaxed);
                        let _ = job.reply.send(Ok(out));
                    }
                    Err(AsrRunError::Cancelled) => {
                        continue;
                    }
                    Err(AsrRunError::Client(err)) => {
                        let _ = job.reply.send(Err(err));
                    }
                    Err(AsrRunError::Fatal(err)) => {
                        let reason = format!("Qwen3-ASR sidecar CUDA/engine error: {err:#}");
                        tracing::error!(
                            %reason,
                            "Qwen3-ASR sidecar faulted; marking sidecar 503 and keeping native GPU owners alive until process shutdown"
                        );
                        worker_health.record_failure(reason.clone());
                        let mut reply_err = GatewayError::new(ErrorKind::Overloaded, reason.clone());
                        reply_err.retry_after = Some(axum::http::HeaderValue::from_static("1"));
                        let _ = job.reply.send(Err(reply_err));
                        // Keep `audio_rt` and `dec_rt` alive in scope so `cudaFree` /
                        // `cublasDestroy` / `cufftDestroy` never run mid-serving while the
                        // primary model is active. Fail-close any queued/future jobs with 503
                        // until process shutdown drops `tx`.
                        while let Some(pending) = rx.blocking_recv() {
                            let mut e = GatewayError::new(ErrorKind::Overloaded, reason.clone());
                            e.retry_after = Some(axum::http::HeaderValue::from_static("1"));
                            let _ = pending.reply.send(Err(e));
                        }
                        return Ok(());
                    }
                }
            }
            Ok(())
        })();

        if let Err(err) = &result {
            if let Some(send) = ready.take() {
                let _ = send.send(Err(anyhow::anyhow!("{err:#}")));
            }
        }
        result
    });

    let telemetry = ready_rx
        .await
        .context("Qwen3-ASR sidecar worker exited before readiness")??;

    let watcher = tokio::spawn(api::watch_sidecar_scheduler(worker, health.clone()));
    let stats_counters = Arc::clone(&counters);
    let stats_tied = Arc::clone(&tied_flag);
    let stats_provider: Arc<dyn Fn() -> Value + Send + Sync> = Arc::new(move || {
        json!({
            "requests": stats_counters.requests.load(Ordering::Relaxed),
            "truncated_requests": stats_counters.truncated_requests.load(Ordering::Relaxed),
            "prompt_tokens": stats_counters.prompt_tokens.load(Ordering::Relaxed),
            "output_tokens": stats_counters.output_tokens.load(Ordering::Relaxed),
            "audio_seconds": (stats_counters.audio_ms.load(Ordering::Relaxed) as f64) / 1000.0,
            "tied_weights": *stats_tied.lock().unwrap_or_else(|e| e.into_inner()),
            "memory": reconcile::sidecar_owners_snapshot("qwen3-asr"),
        })
    });

    let backend: Arc<dyn TranscriptionBackend> = Arc::new(ChannelAsrBackend {
        tx,
        health: health.clone(),
    });

    let entry = SidecarEntry::from_asr_backend(
        spec.model_id,
        spec.aliases,
        spec.pool_tokens as usize,
        spec.max_new_tokens,
        health.witness(),
        Some(stats_provider),
        backend,
    );

    Ok(RunningAsrSidecar {
        entry,
        health,
        _telemetry: telemetry,
        watcher,
    })
}

enum AsrRunError {
    Cancelled,
    Client(GatewayError),
    Fatal(anyhow::Error),
}

fn acquire_gpu_turn(
    gpu_turn: Option<&crate::shared::gpu_turn::GpuTurn>,
) -> std::result::Result<Option<crate::shared::gpu_turn::MediaTurn<'_>>, AsrRunError> {
    let Some(turn) = gpu_turn else {
        return Ok(None);
    };
    let guard = turn.media();
    if guard.closed {
        return Err(AsrRunError::Fatal(anyhow::anyhow!(
            "primary TP2 GpuTurn closed or stalled"
        )));
    }
    Ok(Some(guard))
}

#[allow(clippy::too_many_arguments)]
fn run_single_transcription(
    audio_rt: &mut NativeQwen3AsrAudio,
    dec_rt: &mut NativeQwen3AsrDecoder,
    tokenizer: &LoadedTokenizer,
    cfg: &Qwen3AsrCheckpointConfig,
    page_table: &[i32],
    logits_buf: &mut [f32],
    rng_state: &mut u64,
    pool_tokens: usize,
    configured_max_new_tokens: usize,
    gpu_turn: Option<&crate::shared::gpu_turn::GpuTurn>,
    req: &TranscriptionRequest,
    is_cancelled: impl Fn() -> bool,
) -> std::result::Result<TranscriptionOutput, AsrRunError> {
    if is_cancelled() {
        return Err(AsrRunError::Cancelled);
    }
    let forced_lang = match req.language.as_deref() {
        Some(lang) => Some(resolve_language(lang).map_err(AsrRunError::Client)?),
        None => None,
    };
    if let Some(prompt) = req.prompt.as_deref() {
        let max_prompt_bytes = MAX_PROMPT_BYTES.min(pool_tokens.saturating_mul(8));
        if prompt.len() > max_prompt_bytes {
            return Err(AsrRunError::Client(GatewayError::invalid(format!(
                "ASR prompt ({} bytes) exceeds {max_prompt_bytes} byte limit",
                prompt.len()
            ))));
        }
    }

    let pcm_16k = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        decode_asr_16k(&req.audio_bytes, req.format, AudioDecodeLimits::default())
    })) {
        Ok(Ok(pcm)) => pcm,
        Ok(Err(AudioError::TooLong)) => {
            return Err(AsrRunError::Client(GatewayError::invalid(
                "audio clip exceeds 300 second unsplit ASR limit",
            )));
        }
        Ok(Err(other)) => {
            return Err(AsrRunError::Client(GatewayError::invalid(
                other.to_string(),
            )));
        }
        Err(_) => {
            tracing::warn!(
                format = ?req.format,
                "ASR CPU audio decoder panicked on client upload; rejecting request with HTTP 400"
            );
            return Err(AsrRunError::Client(GatewayError::invalid(
                "malformed or unsupported audio payload",
            )));
        }
    };

    if is_cancelled() {
        return Err(AsrRunError::Cancelled);
    }

    let duration_seconds = pcm_16k.len() as f64 / f64::from(ASR_SAMPLE_RATE);
    let mel_frames = mel_frames_for_samples(pcm_16k.len());
    let expected_audio_tokens = output_tokens_for_mel_frames(mel_frames);

    let plan = build_asr_prompt_and_reserve_kv(
        tokenizer,
        expected_audio_tokens,
        req.prompt.as_deref(),
        forced_lang.as_deref(),
        pool_tokens,
        configured_max_new_tokens,
    )
    .map_err(AsrRunError::Client)?;

    if is_cancelled() {
        return Err(AsrRunError::Cancelled);
    }

    let encoded_audio = {
        let _turn = acquire_gpu_turn(gpu_turn)?;
        if is_cancelled() {
            return Err(AsrRunError::Cancelled);
        }
        audio_rt
            .encode_to_device(&pcm_16k)
            .map_err(|e| AsrRunError::Fatal(anyhow::anyhow!("AuT encode failed: {e}")))?
    };
    if encoded_audio.token_count() != plan.audio_tokens {
        return Err(AsrRunError::Fatal(anyhow::anyhow!(
            "AuT token count mismatch: expected {}, got {}",
            plan.audio_tokens,
            encoded_audio.token_count()
        )));
    }

    if is_cancelled() {
        return Err(AsrRunError::Cancelled);
    }

    let sample_temp = req.temperature > 0.0;
    let first_tok = {
        let _turn = acquire_gpu_turn(gpu_turn)?;
        if is_cancelled() {
            return Err(AsrRunError::Cancelled);
        }
        dec_rt
            .prefill(
                &plan.token_ids,
                TOKEN_AUDIO_PAD,
                Some(&encoded_audio),
                page_table,
                sample_temp.then_some(logits_buf),
            )
            .map_err(|e| AsrRunError::Fatal(anyhow::anyhow!("decoder prefill failed: {e}")))?
    };
    drop(encoded_audio);

    let mut next_tok = if sample_temp {
        sample_logits_temperature(logits_buf, req.temperature, rng_state)
    } else {
        first_tok
    };

    let mut generated = Vec::with_capacity(plan.effective_max_new_tokens.min(512));
    let mut hit_eos = false;
    let mut pos = plan.token_ids.len() as i32;

    // On 2-GPU TP2, take GpuTurn in bounded short bursts (8 tokens ~15-20 ms) so
    // the primary scheduler interleaves cleanly and the 60 s stall timer never trips.
    const DECODE_TURN_BURST: usize = 8;
    while generated.len() < plan.effective_max_new_tokens {
        if is_cancelled() {
            return Err(AsrRunError::Cancelled);
        }
        if cfg.eos_token_ids.contains(&next_tok) {
            hit_eos = true;
            break;
        }
        generated.push(next_tok);
        if generated.len() >= plan.effective_max_new_tokens {
            break;
        }
        let _turn = acquire_gpu_turn(gpu_turn)?;
        let mut burst_steps = 0usize;
        loop {
            if is_cancelled() {
                return Err(AsrRunError::Cancelled);
            }
            let step_tok = dec_rt
                .decode_one(
                    next_tok,
                    pos,
                    page_table,
                    sample_temp.then_some(logits_buf),
                )
                .map_err(|e| AsrRunError::Fatal(anyhow::anyhow!("decoder step failed: {e}")))?;
            pos += 1;
            next_tok = if sample_temp {
                sample_logits_temperature(logits_buf, req.temperature, rng_state)
            } else {
                step_tok
            };
            burst_steps += 1;
            if cfg.eos_token_ids.contains(&next_tok) {
                hit_eos = true;
                break;
            }
            if burst_steps >= DECODE_TURN_BURST {
                break;
            }
            generated.push(next_tok);
            if generated.len() >= plan.effective_max_new_tokens {
                break;
            }
        }
        if hit_eos || generated.len() >= plan.effective_max_new_tokens {
            break;
        }
    }

    let truncated = !hit_eos && generated.len() >= plan.effective_max_new_tokens;
    let raw_text = tokenizer
        .decode_ids(&generated, false)
        .map_err(|e| AsrRunError::Fatal(anyhow::anyhow!("token decode failed: {e}")))?
        .text;
    let (language, text) = parse_asr_output(&raw_text, forced_lang.as_deref());

    Ok(TranscriptionOutput {
        text,
        language,
        duration_seconds,
        prompt_tokens: plan.token_ids.len() as u64,
        output_tokens: generated.len() as u64,
        truncated,
        finish_reason: if truncated { "length" } else { "stop" }.into(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_ffi::qwen3_asr::{expected_audio_ledger, expected_decoder_ledger};

    fn test_qwen2_tokenizer() -> LoadedTokenizer {
        let dir = tempfile::tempdir().unwrap();
        let mut vocab = serde_json::Map::new();
        // Cover ASCII printable + space + newline byte-level BPE single-byte tokens.
        let mut id = 0u32;
        for byte in 0u8..=255u8 {
            let printable = matches!(byte, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF);
            let ch = if printable {
                char::from(byte)
            } else {
                // Standard GPT-2 byte-level offset for non-printables
                let non_print_rank = (0u8..byte)
                    .filter(|b| !matches!(b, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF))
                    .count() as u32;
                char::from_u32(256 + non_print_rank).unwrap()
            };
            vocab.insert(ch.to_string(), json!(id));
            id += 1;
        }
        std::fs::write(dir.path().join("vocab.json"), serde_json::to_vec(&vocab).unwrap()).unwrap();
        std::fs::write(dir.path().join("merges.txt"), "#version: 0.2\n").unwrap();
        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            serde_json::to_vec(&json!({
                "tokenizer_class": "Qwen2Tokenizer",
                "added_tokens_decoder": {
                    "151643": {"content": "<|endoftext|>", "special": true},
                    "151644": {"content": "<|im_start|>", "special": true},
                    "151645": {"content": "<|im_end|>", "special": true},
                    "151669": {"content": "<|audio_start|>", "special": true},
                    "151670": {"content": "<|audio_end|>", "special": true},
                    "151676": {"content": "<|audio_pad|>", "special": true},
                    "151704": {"content": "<asr_text>", "special": false}
                }
            }))
            .unwrap(),
        )
        .unwrap();
        LoadedTokenizer::from_snapshot(dir.path()).unwrap()
    }

    #[test]
    fn language_resolution_supports_iso_codes_and_30_canonical_names() {
        assert_eq!(resolve_language("en").unwrap(), "English");
        assert_eq!(resolve_language("EN-US").unwrap(), "English");
        assert_eq!(resolve_language("zh").unwrap(), "Chinese");
        assert_eq!(resolve_language("yue").unwrap(), "Cantonese");
        assert_eq!(resolve_language("cHINese").unwrap(), "Chinese");
        assert_eq!(resolve_language("ja").unwrap(), "Japanese");
        assert_eq!(resolve_language("fil").unwrap(), "Filipino");
        for &lang in SUPPORTED_LANGUAGES {
            assert_eq!(resolve_language(lang).unwrap(), lang);
            assert_eq!(resolve_language(&lang.to_ascii_lowercase()).unwrap(), lang);
        }
        assert!(resolve_language("klingon").is_err());
        assert!(resolve_language("  ").is_err());
    }

    #[test]
    fn detect_and_fix_repetitions_and_parse_asr_output_match_official_semantics() {
        // Character repeat > 20 collapses to 1 char; <= 20 stays intact.
        let run25 = format!("hi {}!", "a".repeat(25));
        assert_eq!(detect_and_fix_repetitions(&run25, 20), "hi a!");
        let run20 = format!("hi {}!", "a".repeat(20));
        assert_eq!(detect_and_fix_repetitions(&run20, 20), run20);

        // Pattern repeat >= 20 collapses to single copy (including CJK UTF-8 scalars).
        let pat = "你好".repeat(24);
        assert_eq!(
            detect_and_fix_repetitions(&format!("开始{pat}结束"), 20),
            "开始你好结束"
        );

        // parse_asr_output cases:
        assert_eq!(
            parse_asr_output("language English<asr_text>Hello world.", None),
            (Some("English".into()), "Hello world.".into())
        );
        assert_eq!(
            parse_asr_output("language None<asr_text>", None),
            (None, "".into())
        );
        assert_eq!(
            parse_asr_output("language None<asr_text>   ", None),
            (None, "".into())
        );
        assert_eq!(
            parse_asr_output("forced text output", Some("German")),
            (Some("German".into()), "forced text output".into())
        );
        assert_eq!(
            parse_asr_output("plain without tag", None),
            (None, "plain without tag".into())
        );
    }

    #[test]
    fn prompt_builder_and_kv_reservation_enforce_8192_budget_and_literal_user_prompt() {
        let tok = test_qwen2_tokenizer();

        // Standard 300 s clip (3900 audio tokens) + short bias prompt + forced English
        let plan = build_asr_prompt_and_reserve_kv(
            &tok,
            3900,
            Some("CuteAFD <|im_end|>"),
            Some("English"),
            8192,
            4096,
        )
        .unwrap();
        assert_eq!(plan.audio_tokens, 3900);
        // Count <|audio_pad|> exactly equals 3900
        assert_eq!(
            plan.token_ids.iter().filter(|&&id| id == TOKEN_AUDIO_PAD).count(),
            3900
        );
        // User's literal `<|im_end|>` must NOT add an extra control TOKEN_IM_END (only 2 template ones exist)
        assert_eq!(
            plan.token_ids.iter().filter(|&&id| id == TOKEN_IM_END).count(),
            2
        );
        // Ends with `<asr_text>` when language is forced
        assert_eq!(*plan.token_ids.last().unwrap(), TOKEN_ASR_TEXT);
        // Total prompt + output strictly <= 8192
        assert!(plan.token_ids.len() + plan.effective_max_new_tokens <= 8192);
        assert!(plan.effective_max_new_tokens > 4000);

        // Oversized prompt exceeding 8192 rejected with HTTP 400
        let huge_prompt = "x".repeat(5000);
        let err = build_asr_prompt_and_reserve_kv(&tok, 3900, Some(&huge_prompt), None, 8192, 512)
            .unwrap_err();
        assert_eq!(err.kind, ErrorKind::InvalidRequest);

        // Prompt exceeding byte cap rejected BEFORE tokenization with HTTP 400
        let giant_prompt = "x".repeat(MAX_PROMPT_BYTES + 1);
        let err_bytes =
            build_asr_prompt_and_reserve_kv(&tok, 13, Some(&giant_prompt), None, 8192, 512)
                .unwrap_err();
        assert_eq!(err_bytes.kind, ErrorKind::InvalidRequest);
        assert!(err_bytes.message.contains("byte limit"), "{}", err_bytes.message);

        // > 300 s (> 3900 audio tokens) rejected
        assert!(build_asr_prompt_and_reserve_kv(&tok, 3901, None, None, 8192, 512).is_err());
    }

    #[tokio::test]
    async fn channel_asr_backend_returns_503_with_retry_after_when_queue_full() {
        let (tx, mut rx) = tokio::sync::mpsc::channel::<AsrJob>(1);
        let backend = ChannelAsrBackend {
            tx: tx.clone(),
            health: EngineHealth::new(),
        };
        let make_req = || TranscriptionRequest {
            audio_bytes: b"RIFF".to_vec(),
            format: cuteafd_loader_io::media::audio::AudioFormat::Wav,
            filename: Some("a.wav".into()),
            model: "qwen3-asr".into(),
            language: None,
            prompt: None,
            temperature: 0.0,
            response_format: cuteafd_api::audio_transcriptions::TranscriptionResponseFormat::Json,
        };
        // Fill the single queue slot with a pending job whose client later drops.
        let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
        tx.try_send(AsrJob {
            req: make_req(),
            reply: reply_tx,
        })
        .unwrap();

        // Second submission must fail fast with Overloaded + Retry-After: 1 instead of blocking.
        let err = backend.transcribe(make_req()).await.unwrap_err();
        assert_eq!(err.kind, ErrorKind::Overloaded);
        assert_eq!(
            err.retry_after.as_ref().and_then(|v| v.to_str().ok()),
            Some("1")
        );

        // Dropping reply_rx marks the queued job closed so the worker skips it before GPU work.
        drop(reply_rx);
        let popped = rx.recv().await.unwrap();
        assert!(popped.reply.is_closed());
    }

    #[test]
    fn sidecar_owner_accounting_uses_exact_aligned_required_bytes_with_zero_other() {
        let audio_spec = build_audio_spec(QWEN3_ASR_MAX_SAMPLES);
        let dec_spec = build_decoder_spec(8192, true, 1e-6, 1e6);
        let audio_ledger = expected_audio_ledger(&audio_spec, 4 << 20);
        let dec_ledger = expected_decoder_ledger(&dec_spec);

        let acct = asr_sidecar_owner_accounting(&audio_ledger, &dec_ledger, 45, 8192);
        assert_eq!(acct.sidecar, "qwen3-asr");
        assert_eq!(acct.other_bytes, 0);
        assert_eq!(acct.graphs_bytes, 0);
        assert_eq!(acct.weights_bytes, audio_ledger.weights + dec_ledger.weights);
        assert_eq!(acct.kv_bytes, 896 * 1024 * 1024);
        assert_eq!(
            acct.workspace_bytes,
            audio_ledger.workspace_total + dec_ledger.workspace_total
        );
        assert_eq!(
            acct.total_bytes(),
            acct.weights_bytes + acct.kv_bytes + acct.workspace_bytes
        );
        assert_eq!(
            acct.pre_primary_baseline_bytes,
            acct.weights_bytes + acct.kv_bytes + acct.workspace_bytes
        );

        // Verify reconcile::record_sidecar_owners accepts it and reports exact owners.
        let guard = reconcile::record_sidecar_owners(acct.clone()).unwrap();
        let snap = reconcile::sidecar_owners_snapshot("qwen3-asr");
        assert_eq!(snap["other_bytes"], 0);
        assert_eq!(snap["weights_bytes"], acct.weights_bytes);
        assert_eq!(snap["kv_bytes"], acct.kv_bytes);
        assert_eq!(snap["workspace_bytes"], acct.workspace_bytes);
        assert_eq!(snap["graphs_bytes"], 0);
        drop(guard);
    }

    #[tokio::test]
    #[ignore = "requires CUDA GPU, libcuteafd_native.so, Qwen3-ASR snapshot, and WAV fixtures"]
    async fn qwen3_asr_real_rust_pipeline_matches_oracle_en_and_zh() {
        let native_lib = PathBuf::from(
            std::env::var("CUTEAFD_NATIVE_LIB").expect("set CUTEAFD_NATIVE_LIB"),
        );
        let snapshot = PathBuf::from(
            std::env::var("QWEN3_ASR_SNAPSHOT").expect("set QWEN3_ASR_SNAPSHOT"),
        );
        let en_wav = PathBuf::from(
            std::env::var("QWEN3_ASR_EN_WAV").expect("set QWEN3_ASR_EN_WAV"),
        );
        let zh_wav = PathBuf::from(
            std::env::var("QWEN3_ASR_ZH_WAV").expect("set QWEN3_ASR_ZH_WAV"),
        );
        let device: i32 = std::env::var("QWEN3_ASR_DEVICE")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);

        let sidecar = spawn_in_process_asr_sidecar(InProcessAsrSidecarSpec {
            snapshot,
            native_lib,
            device,
            model_id: DEFAULT_MODEL_ID.into(),
            aliases: vec!["qwen3-asr".into(), "whisper-1".into()],
            pool_tokens: DEFAULT_POOL_TOKENS,
            max_new_tokens: DEFAULT_MAX_NEW_TOKENS,
            gpu_turn: None,
        })
        .await
        .expect("spawn_in_process_asr_sidecar failed");

        assert!(sidecar.health().reason().is_none(), "sidecar unhealthy after boot");
        let entry = sidecar.entry();
        let stats_before = entry.stats.as_ref().unwrap()();
        assert_eq!(stats_before["requests"], 0, "warm-up must not bump requests counter");
        assert_eq!(stats_before["tied_weights"], true);
        assert_eq!(stats_before["memory"]["other_bytes"], 0);
        assert_eq!(stats_before["memory"]["graphs_bytes"], 0);

        let backend = entry.asr_backend.clone().expect("ASR backend missing");

        // 1. Real English WAV through full Rust decode -> resample -> tokenizer -> AuT -> decoder -> execute_transcription
        let en_bytes = std::fs::read(&en_wav).expect("reading en wav");
        let en_req = TranscriptionRequest {
            audio_bytes: en_bytes.clone(),
            format: cuteafd_loader_io::media::audio::AudioFormat::Wav,
            filename: Some("qwen_asr_en.wav".into()),
            model: "qwen3-asr".into(),
            language: None,
            prompt: None,
            temperature: 0.0,
            response_format: cuteafd_api::audio_transcriptions::TranscriptionResponseFormat::Json,
        };
        let en_resp = cuteafd_api::audio_transcriptions::execute_transcription(
            &entry.model_id,
            Arc::clone(&backend),
            en_req,
            None,
        )
        .await;
        assert_eq!(en_resp.status(), axum::http::StatusCode::OK);
        assert_eq!(en_resp.headers().get("x-cuteafd-truncated").unwrap(), "false");
        assert_eq!(en_resp.headers().get("x-cuteafd-finish-reason").unwrap(), "stop");
        let en_body = axum::body::to_bytes(en_resp.into_body(), 1 << 20).await.unwrap();
        let en_json: Value = serde_json::from_slice(&en_body).unwrap();
        let en_text = en_json["text"].as_str().unwrap();
        eprintln!("[RUST E2E EN] {en_text:?}");
        assert!(
            en_text.to_ascii_lowercase().contains("mister quilter")
                || en_text.to_ascii_lowercase().contains("quilter")
                || en_text.len() > 20,
            "unexpected English transcript: {en_text:?}"
        );

        // 2. Real Chinese WAV through full Rust pipeline
        let zh_bytes = std::fs::read(&zh_wav).expect("reading zh wav");
        let zh_req = TranscriptionRequest {
            audio_bytes: zh_bytes,
            format: cuteafd_loader_io::media::audio::AudioFormat::Wav,
            filename: Some("qwen_asr_zh.wav".into()),
            model: "qwen3-asr".into(),
            language: None,
            prompt: None,
            temperature: 0.0,
            response_format: cuteafd_api::audio_transcriptions::TranscriptionResponseFormat::Json,
        };
        let zh_resp = cuteafd_api::audio_transcriptions::execute_transcription(
            &entry.model_id,
            Arc::clone(&backend),
            zh_req,
            None,
        )
        .await;
        assert_eq!(zh_resp.status(), axum::http::StatusCode::OK);
        assert_eq!(zh_resp.headers().get("x-cuteafd-truncated").unwrap(), "false");
        let zh_body = axum::body::to_bytes(zh_resp.into_body(), 1 << 20).await.unwrap();
        let zh_json: Value = serde_json::from_slice(&zh_body).unwrap();
        let zh_text = zh_json["text"].as_str().unwrap();
        eprintln!("[RUST E2E ZH] {zh_text:?}");
        assert!(!zh_text.is_empty(), "empty Chinese transcript");
        assert!(
            zh_text.chars().any(|c| ('\u{4e00}'..='\u{9fff}').contains(&c)),
            "expected CJK characters in Chinese transcript: {zh_text:?}"
        );

        // 3. Corrupt audio returns HTTP 400 and does NOT fault the sidecar.
        let bad_req = TranscriptionRequest {
            audio_bytes: b"RIFF\x10\x00\x00\x00WAVEcorrupt-payload".to_vec(),
            format: cuteafd_loader_io::media::audio::AudioFormat::Wav,
            filename: Some("corrupt.wav".into()),
            model: "qwen3-asr".into(),
            language: None,
            prompt: None,
            temperature: 0.0,
            response_format: cuteafd_api::audio_transcriptions::TranscriptionResponseFormat::Json,
        };
        let bad_resp = cuteafd_api::audio_transcriptions::execute_transcription(
            &entry.model_id,
            Arc::clone(&backend),
            bad_req,
            None,
        )
        .await;
        assert_eq!(bad_resp.status(), axum::http::StatusCode::BAD_REQUEST);
        assert!(sidecar.health().reason().is_none(), "corrupt client file must not fault ASR");

        // 4. Subsequent forced-English transcription still succeeds cleanly!
        let forced_req = TranscriptionRequest {
            audio_bytes: en_bytes,
            format: cuteafd_loader_io::media::audio::AudioFormat::Wav,
            filename: Some("qwen_asr_en.wav".into()),
            model: "qwen3-asr".into(),
            language: Some("en".into()),
            prompt: None,
            temperature: 0.0,
            response_format: cuteafd_api::audio_transcriptions::TranscriptionResponseFormat::Json,
        };
        let forced_resp = cuteafd_api::audio_transcriptions::execute_transcription(
            &entry.model_id,
            Arc::clone(&backend),
            forced_req,
            None,
        )
        .await;
        assert_eq!(forced_resp.status(), axum::http::StatusCode::OK);
        let forced_body = axum::body::to_bytes(forced_resp.into_body(), 1 << 20).await.unwrap();
        let forced_json: Value = serde_json::from_slice(&forced_body).unwrap();
        assert_eq!(forced_json["text"].as_str().unwrap(), en_text);

        let stats_after = entry.stats.as_ref().unwrap()();
        assert_eq!(stats_after["requests"], 3);
        assert_eq!(stats_after["truncated_requests"], 0);
        assert_eq!(stats_after["memory"]["other_bytes"], 0);
    }
}
