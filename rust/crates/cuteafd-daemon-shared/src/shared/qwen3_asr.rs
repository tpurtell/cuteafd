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
    net::SocketAddr,
    panic::{catch_unwind, AssertUnwindSafe},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Condvar, Mutex,
    },
    time::{Duration, Instant},
};

use anyhow::{bail, ensure, Context, Result};
use cuteafd_api::{
    audio_transcriptions::{
        TranscriptionBackend, TranscriptionOutput, TranscriptionRequest, TranscriptionSegment,
        MAX_INFLIGHT_ASR_REQUESTS, MAX_PROMPT_BYTES,
    },
    gateway::{ErrorKind, GatewayError},
    openai::health::HealthWitness,
    sidecar::SidecarEntry,
};
use cuteafd_loader_placement::plan::Checkpoint;
use cuteafd_ffi::{
    memory_ledger::MediaTags,
    qwen3_asr::{
        build_audio_spec, build_decoder_spec, mel_frames_for_samples,
        output_tokens_for_mel_frames, NativeQwen3AsrAudio, NativeQwen3AsrDecoder,
        Qwen3AsrAudioLedger, Qwen3AsrAudioSpec, Qwen3AsrDecoderLedger, Qwen3AsrDecoderSpec,
        Qwen3AsrError, QWEN3_ASR_AUT_LAYERS, QWEN3_ASR_DEC_LAYERS, QWEN3_ASR_DEC_PAGE_SIZE,
        QWEN3_ASR_DEC_VOCAB, QWEN3_ASR_MAX_SAMPLES,
    },
    NativeLibrary,
};
use cuteafd_loader_io::{
    media::audio::{
        decode_asr_16k, pad_asr_16k_min_duration, AudioDecodeLimits, AudioError, AudioFormat,
        ASR_MAX_CLIP_SAMPLES, ASR_MIN_CLIP_SAMPLES, ASR_MIN_PADDED_SAMPLES, ASR_SAMPLE_RATE,
    },
    LoadedTokenizer,
};
use cuteafd_transport::{
    sidecar_rpc::{
        encode_hex_32, parse_hex_32, CancelPhase, SidecarAsrExecutionError, SidecarAsrRequestMeta,
        SidecarAsrResponse, SidecarAuthSecret, SidecarCancelMetricsSnapshot, SidecarHealthResponse,
        SidecarLedgerReport, SidecarModelMetadata, SidecarProbeResponse, SidecarRpcClient,
        SidecarRpcClientError, SidecarRpcHandler, SidecarRpcServer, SidecarRpcServerConfig,
        SidecarTtsDoneResponse, SidecarTtsExecutionError, SidecarTtsRequest, SidecarTtsStreamChunk,
        ASR_BYTE_SEMAPHORE_CAP, TTS_MAX_INFLIGHT_REQUESTS,
    },
    worker_selection::PreweightMemorySample,
};
use std::future::Future;
use std::pin::Pin;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::shared::{
    api::{self, EngineHealth, SidecarArgs},
    checkpoint_read::read_bf16_into,
    console,
    memory_report::reconcile::{
        self, SidecarMemoryTelemetryGuard, SidecarOwnerAccounting,
        DEFAULT_SPARK_QUALIFICATION_BOUND_BYTES,
    },
    placement::preweight::{self, SidecarPreweightOwner},
};

pub const DEFAULT_MODEL_ID: &str = "Qwen/Qwen3-ASR-0.6B";
pub const DEFAULT_POOL_TOKENS: u32 = 8_192;
pub const DEFAULT_MAX_NEW_TOKENS: usize = 4_096;
pub const MAX_ALLOWED_NEW_TOKENS: usize = 4_096;
pub const MAX_AUDIO_TOKENS_300S: usize = 3_900;
/// Conservative near-silence guard thresholds evaluated on unpadded 16 kHz PCM
/// (RMS < 5e-4 ≈ -66 dBFS AND peak < 2e-3 ≈ -54 dBFS) so forced-language digital
/// silence never hallucinates while quiet real speech (or a short word inside long
/// silence) always passes through to the encoder/decoder.
pub const SILENCE_RMS_THRESHOLD: f32 = 5e-4;
pub const SILENCE_PEAK_THRESHOLD: f32 = 2e-3;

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

/// Packed host BF16 weight arenas ready for H2D upload, with verified weight-tying status.
pub struct PackedQwen3AsrWeights {
    pub audio_spec: Qwen3AsrAudioSpec,
    pub audio_weights: Vec<u8>,
    pub decoder_spec: Qwen3AsrDecoderSpec,
    pub decoder_weights: Vec<u8>,
    pub tied_lm_head: bool,
}

/// Detect whether `thinker.lm_head.weight` is tied (byte-identical or omitted) to
/// `thinker.model.embed_tokens.weight`, dropping temporary host buffers immediately.
pub fn detect_tied_lm_head(
    snapshot: &Path,
    cfg: &Qwen3AsrCheckpointConfig,
) -> Result<bool> {
    let src = Checkpoint::open(snapshot).context("opening Qwen3-ASR checkpoint")?;
    if !src.weight_map.contains_key("thinker.lm_head.weight") {
        ensure!(
            cfg.tie_word_embeddings,
            "checkpoint sets tie_word_embeddings=false but lacks thinker.lm_head.weight"
        );
        return Ok(true);
    }
    if !cfg.tie_word_embeddings {
        return Ok(false);
    }
    let emb_bytes = QWEN3_ASR_DEC_VOCAB * 1024 * 2;
    let mut embed_buf = vec![0u8; emb_bytes];
    read_bf16_into(&src, "thinker.model.embed_tokens.weight", &mut embed_buf)?;
    let mut lm_buf = vec![0u8; emb_bytes];
    read_bf16_into(&src, "thinker.lm_head.weight", &mut lm_buf)?;
    Ok(embed_buf == lm_buf)
}

fn pack_audio_weights_into(
    src: &Checkpoint,
    audio_spec: &Qwen3AsrAudioSpec,
    audio_weights: &mut [u8],
) -> Result<()> {
    ensure!(
        audio_weights.len() == audio_spec.weight_bytes as usize,
        "audio weight destination length {} != expected {}",
        audio_weights.len(),
        audio_spec.weight_bytes
    );
    let mut put_a = |name: &str, off: u64, bytes: usize| -> Result<()> {
        let start = off as usize;
        read_bf16_into(src, name, &mut audio_weights[start..start + bytes])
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
    Ok(())
}

fn pack_decoder_weights_into(
    src: &Checkpoint,
    decoder_spec: &Qwen3AsrDecoderSpec,
    tied_lm_head: bool,
    decoder_weights: &mut [u8],
) -> Result<()> {
    ensure!(
        decoder_weights.len() == decoder_spec.weight_bytes as usize,
        "decoder weight destination length {} != expected {}",
        decoder_weights.len(),
        decoder_spec.weight_bytes
    );
    let emb_bytes = QWEN3_ASR_DEC_VOCAB * 1024 * 2;
    let mut put_d = |name: &str, off: u64, bytes: usize| -> Result<()> {
        let start = off as usize;
        read_bf16_into(src, name, &mut decoder_weights[start..start + bytes])
    };
    put_d("thinker.model.embed_tokens.weight", decoder_spec.embed_tokens_w, emb_bytes)?;
    if !tied_lm_head {
        put_d("thinker.lm_head.weight", decoder_spec.lm_head_w, emb_bytes)?;
    }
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
    Ok(())
}

/// Pack both AuT audio encoder and Qwen3-0.6B decoder weights directly into one
/// contiguous pinned host mirror slice (`[0..audio_weight_bytes]` + `[audio_weight_bytes..total]`),
/// avoiding an extra 1.56 GiB heap copy on elastic VMM boot.
pub fn pack_weights_into_contiguous_slice(
    snapshot: &Path,
    audio_spec: &Qwen3AsrAudioSpec,
    decoder_spec: &Qwen3AsrDecoderSpec,
    tied_lm_head: bool,
    dst: &mut [u8],
) -> Result<()> {
    let audio_len = audio_spec.weight_bytes as usize;
    let dec_len = decoder_spec.weight_bytes as usize;
    ensure!(
        dst.len() == audio_len.saturating_add(dec_len),
        "ASR host mirror slice len {} != expected {}",
        dst.len(),
        audio_len.saturating_add(dec_len)
    );
    let src = Checkpoint::open(snapshot).context("opening Qwen3-ASR checkpoint")?;
    let (audio_dst, dec_dst) = dst.split_at_mut(audio_len);
    pack_audio_weights_into(&src, audio_spec, audio_dst)?;
    pack_decoder_weights_into(&src, decoder_spec, tied_lm_head, dec_dst)?;
    Ok(())
}

/// Load & pack all Qwen3-ASR-0.6B BF16 weights from a standard HF checkpoint.
/// Performs full load-time byte-for-byte comparison of `embed_tokens` vs `lm_head`:
/// keeps 1 resident copy when identical (saving 296.75 MiB), else 2 copies.
pub fn load_and_pack_weights(
    snapshot: &Path,
    cfg: &Qwen3AsrCheckpointConfig,
    pool_tokens: u32,
) -> Result<PackedQwen3AsrWeights> {
    let src = Checkpoint::open(snapshot).context("opening Qwen3-ASR checkpoint")?;

    // 1. Verify tie_word_embeddings with a full byte-compare on load.
    let emb_bytes = QWEN3_ASR_DEC_VOCAB * 1024 * 2;
    let mut embed_buf = vec![0; emb_bytes];
    read_bf16_into(&src, "thinker.model.embed_tokens.weight", &mut embed_buf)?;
    let (tied_lm_head, lm_head_buf) = if src.weight_map.contains_key("thinker.lm_head.weight") {
        let mut lm_buf = vec![0; emb_bytes];
        read_bf16_into(&src, "thinker.lm_head.weight", &mut lm_buf)?;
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
    pack_audio_weights_into(&src, &audio_spec, &mut audio_weights)?;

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
        read_bf16_into(&src, name, &mut decoder_weights[start..start + bytes])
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

/// Validate the target CUDA device for `Qwen3-ASR-0.6B`.
///
/// Discrete GPUs (`integrated == 0`) are always allowed. Integrated unified-memory GPUs
/// are allowed **only** on GB10 Spark SM121 (`(sm_major, sm_minor) == (12, 1)`) when
/// launched in Spark sidecar mode (`allow_spark_sm121 == true`); all other integrated GPUs
/// fail closed.
pub fn validate_asr_cuda_device(
    cuda_available: i32,
    integrated: i32,
    sm_major: i32,
    sm_minor: i32,
    allow_spark_sm121: bool,
    device: i32,
) -> Result<()> {
    ensure!(
        cuda_available != 0,
        "Qwen3-ASR sidecar requires a CUDA-capable GPU (device {device} unavailable)"
    );
    if integrated == 0 {
        return Ok(());
    }
    ensure!(
        allow_spark_sm121 && (sm_major, sm_minor) == (12, 1),
        "Qwen3-ASR sidecar requires a discrete CUDA GPU or SM121 GB10 Spark in Spark sidecar mode (device {device}: integrated={integrated}, sm={sm_major}.{sm_minor}, spark_mode={allow_spark_sm121})"
    );
    Ok(())
}

/// CPU-only audio container decode & resample to canonical `16 kHz mono f32le` PCM
/// (up to 1200 s per upload, 300 s per inference).
///
/// For Spark-hosted ASR, this runs strictly on the coordinator (`raptor`) BEFORE opening
/// `CAFDSC03` so zero `256 MiB` multi-channel source PCM ever touches Spark UMA (RFC §2.2/§4.2).
pub fn decode_audio_to_16k_mono(
    audio_bytes: &[u8],
    format: AudioFormat,
) -> std::result::Result<Vec<f32>, GatewayError> {
    let pcm_16k = match catch_unwind(AssertUnwindSafe(|| {
        decode_asr_16k(audio_bytes, format, AudioDecodeLimits::default())
    })) {
        Ok(Ok(pcm)) => pcm,
        Ok(Err(AudioError::DecoderUnavailable)) => {
            return Err(GatewayError::new(
                ErrorKind::Overloaded,
                "ASR container decoder unavailable",
            ));
        }
        Ok(Err(AudioError::TooLong(seconds))) => {
            return Err(GatewayError::invalid(format!(
                "audio clip exceeds {seconds} second ASR upload limit"
            )));
        }
        Ok(Err(other)) => return Err(GatewayError::invalid(other.to_string())),
        Err(_) => {
            tracing::warn!(
                ?format,
                "ASR CPU audio decoder panicked on client upload; rejecting request with HTTP 400"
            );
            return Err(GatewayError::invalid(
                "malformed or unsupported audio payload",
            ));
        }
    };
    if pcm_16k.len() < ASR_MIN_CLIP_SAMPLES {
        return Err(GatewayError::invalid(format!(
            "audio clip too short ({} samples at 16 kHz; minimum {ASR_MIN_CLIP_SAMPLES})",
            pcm_16k.len()
        )));
    }
    Ok(pcm_16k)
}

/// Qwen3-ASR utils.py seeks the quietest 100 ms near each cut and splits
/// at the quietest sample within it. Search only to the left of the hard
/// native/RPC ceiling and leave at least half a second for the last chunk.
fn asr_chunks(mut pcm: &[f32]) -> impl Iterator<Item = &[f32]> {
    const SEARCH: usize = 5 * ASR_SAMPLE_RATE as usize;
    const WINDOW: usize = ASR_SAMPLE_RATE as usize / 10;
    std::iter::from_fn(move || {
        if pcm.is_empty() {
            return None;
        }
        if pcm.len() <= ASR_MAX_CLIP_SAMPLES {
            return Some(std::mem::take(&mut pcm));
        }
        let left = ASR_MAX_CLIP_SAMPLES - SEARCH;
        let right = ASR_MAX_CLIP_SAMPLES.min(pcm.len() - ASR_MIN_PADDED_SAMPLES);
        let region = &pcm[left..right];
        let mut sum: f64 = region[..WINDOW].iter().map(|x| f64::from(x.abs())).sum();
        let mut best = sum;
        let mut start = 0;
        for i in WINDOW..region.len() {
            sum += f64::from(region[i].abs()) - f64::from(region[i - WINDOW].abs());
            if sum < best {
                best = sum;
                start = i + 1 - WINDOW;
            }
        }
        let quiet = (start..start + WINDOW)
            .min_by(|&i, &j| region[i].abs().total_cmp(&region[j].abs()))
            .unwrap();
        let (chunk, rest) = pcm.split_at(left + quiet);
        pcm = rest;
        Some(chunk)
    })
}

fn merge_asr_chunks(mut outputs: Vec<TranscriptionOutput>, samples: usize) -> TranscriptionOutput {
    // Decode rejects empty input. A failed chunk propagates before this point.
    let mut out = outputs.remove(0);
    if outputs.is_empty() {
        return out;
    }
    out.language = out.language.filter(|l| !l.is_empty());
    for next in outputs {
        out.text.push_str(&next.text);
        out.segments.extend(next.segments);
        if let Some(lang) = next.language.filter(|l| !l.is_empty()) {
            let langs = out.language.get_or_insert_with(String::new);
            if langs.rsplit(',').next() != Some(lang.as_str()) {
                if !langs.is_empty() {
                    langs.push(',');
                }
                langs.push_str(&lang);
            }
        }
        out.prompt_tokens += next.prompt_tokens;
        out.output_tokens += next.output_tokens;
        out.truncated |= next.truncated;
        out.compute_start_ms = out.compute_start_ms.or(next.compute_start_ms);
        out.compute_end_ms = next.compute_end_ms.or(out.compute_end_ms);
    }
    if out.truncated {
        out.finish_reason = "length".into();
    }
    out.duration_seconds = samples as f64 / f64::from(ASR_SAMPLE_RATE);
    out
}

/// Shared worker-level fatal wake handle so a sticky CUDA context fault (`700, 709, 710, 714-719`)
/// inside a co-hosted Spark sidecar wakes even an idle expert loop or `--sidecar-only` worker
/// immediately instead of hanging (RFC §5.1).
#[derive(Clone, Default)]
pub struct WorkerFatalWake {
    triggered: Arc<AtomicBool>,
    shutdown: Arc<AtomicBool>,
    reason: Arc<Mutex<Option<String>>>,
    cond: Arc<(Mutex<bool>, Condvar)>,
}

impl WorkerFatalWake {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn notify_fatal(&self, reason: impl Into<String>) {
        let msg = reason.into();
        {
            let mut slot = self.reason.lock().unwrap_or_else(|e| e.into_inner());
            if slot.is_none() {
                *slot = Some(msg);
            }
        }
        self.triggered.store(true, Ordering::Release);
        let (lock, cv) = &*self.cond;
        let mut flag = lock.lock().unwrap_or_else(|e| e.into_inner());
        *flag = true;
        cv.notify_all();
    }

    /// Signal clean graceful shutdown (e.g., SIGINT/SIGTERM on `--sidecar-only` worker).
    pub fn notify_shutdown(&self) {
        self.shutdown.store(true, Ordering::Release);
        let (lock, cv) = &*self.cond;
        let mut flag = lock.lock().unwrap_or_else(|e| e.into_inner());
        *flag = true;
        cv.notify_all();
    }

    pub fn is_fatal(&self) -> bool {
        self.triggered.load(Ordering::Acquire)
    }

    pub fn is_shutdown(&self) -> bool {
        self.shutdown.load(Ordering::Acquire)
    }

    pub fn reason(&self) -> Option<String> {
        self.reason.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub fn check_fatal(&self) -> Result<()> {
        if self.triggered.load(Ordering::Acquire) {
            let reason = self
                .reason()
                .unwrap_or_else(|| "fatal sticky CUDA fault in co-hosted Spark sidecar".into());
            bail!("{reason}");
        }
        Ok(())
    }

    /// Block until `notify_fatal()` fires (used by `--sidecar-only` worker main thread).
    pub fn wait_for_fatal(&self) -> String {
        let (lock, cv) = &*self.cond;
        let mut flag = lock.lock().unwrap_or_else(|e| e.into_inner());
        while !*flag {
            flag = cv.wait(flag).unwrap_or_else(|e| e.into_inner());
        }
        self.reason()
            .unwrap_or_else(|| "fatal sticky CUDA fault in Spark sidecar worker".into())
    }

    /// Block until either a sticky CUDA fault (`Some(reason)`) or graceful SIGINT/SIGTERM
    /// shutdown (`None`) fires.
    pub fn wait_for_fatal_or_shutdown(&self) -> Option<String> {
        let (lock, cv) = &*self.cond;
        let mut flag = lock.lock().unwrap_or_else(|e| e.into_inner());
        while !*flag {
            flag = cv.wait(flag).unwrap_or_else(|e| e.into_inner());
        }
        if self.is_fatal() {
            Some(
                self.reason()
                    .unwrap_or_else(|| "fatal sticky CUDA fault in Spark sidecar worker".into()),
            )
        } else {
            None
        }
    }
}

fn current_process_rss_bytes() -> u64 {
    let Ok(status) = std::fs::read_to_string("/proc/self/status") else {
        return 0;
    };
    let Some(line) = status.lines().find_map(|l| l.strip_prefix("VmRSS:")) else {
        return 0;
    };
    let Some(kib) = line.split_whitespace().next().and_then(|t| t.parse::<u64>().ok()) else {
        return 0;
    };
    kib.saturating_mul(1024)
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
    /// Allow SM121 GB10 Spark unified-memory GPU for in-process qualification tests
    /// (`false` in coordinator RTX production launches so non-discrete GPUs fail closed).
    pub allow_spark_sm121: bool,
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
            .field("allow_spark_sm121", &self.allow_spark_sm121)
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
            allow_spark_sm121: false,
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
    // A deferred upload keeps its decoded PCM instead of the compressed input.
    decoded: Option<(Vec<f32>, Duration)>,
    req: TranscriptionRequest,
    reply: tokio::sync::oneshot::Sender<Result<TranscriptionOutput, GatewayError>>,
}

impl AsrJob {
    fn take_upload(&mut self, pool_tokens: usize) -> Result<(Vec<f32>, Duration), AsrRunError> {
        if self.reply.is_closed() {
            return Err(AsrRunError::Cancelled(CancelPhase::Queued));
        }
        if let Some(upload) = self.decoded.take() {
            return Ok(upload);
        }
        let req = &mut self.req;
        if let Some(prompt) = req.prompt.as_deref() {
            let max_prompt_bytes = MAX_PROMPT_BYTES.min(pool_tokens.saturating_mul(8));
            if prompt.len() > max_prompt_bytes {
                return Err(AsrRunError::Client(GatewayError::invalid(format!(
                    "ASR prompt ({} bytes) exceeds {max_prompt_bytes} byte limit",
                    prompt.len()
                ))));
            }
        }
        let prep_start = Instant::now();
        let pcm_16k = decode_audio_to_16k_mono(&req.audio_bytes, req.format).map_err(AsrRunError::Client)?;
        let prep = prep_start.elapsed();
        req.audio_bytes = Vec::new();
        Ok((pcm_16k, prep))
    }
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
            match tx.try_send(AsrJob { decoded: None, req, reply: reply_tx }) {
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

#[derive(Default)]
struct AsrStatsCounters {
    completed: AsrUsage,
    partial: AsrUsage,
}

#[derive(Default)]
struct AsrUsage {
    requests: AtomicU64,
    truncated_requests: AtomicU64,
    prompt_tokens: AtomicU64,
    output_tokens: AtomicU64,
    audio_ms: AtomicU64,
}

impl AsrUsage {
    fn record(&self, outputs: &[TranscriptionOutput]) {
        self.requests.fetch_add(1, Ordering::Relaxed);
        if outputs.iter().any(|o| o.truncated) {
            self.truncated_requests.fetch_add(1, Ordering::Relaxed);
        }
        self.prompt_tokens.fetch_add(outputs.iter().map(|o| o.prompt_tokens).sum(), Ordering::Relaxed);
        self.output_tokens.fetch_add(outputs.iter().map(|o| o.output_tokens).sum(), Ordering::Relaxed);
        let seconds: f64 = outputs.iter().map(|o| o.duration_seconds).sum();
        self.audio_ms.fetch_add((seconds * 1000.0) as u64, Ordering::Relaxed);
    }

    fn snapshot(&self) -> Value {
        json!({
            "requests": self.requests.load(Ordering::Relaxed),
            "truncated_requests": self.truncated_requests.load(Ordering::Relaxed),
            "prompt_tokens": self.prompt_tokens.load(Ordering::Relaxed),
            "output_tokens": self.output_tokens.load(Ordering::Relaxed),
            "audio_seconds": (self.audio_ms.load(Ordering::Relaxed) as f64) / 1000.0,
        })
    }
}

// Preserve completed work on a later chunk error, cancellation or dropped RPC
// future. Only a complete transcript contributes to successful request totals.
struct PendingTranscript<'a> {
    samples: usize,
    outputs: Vec<TranscriptionOutput>,
    partial: &'a AsrUsage,
}

impl PendingTranscript<'_> {
    // Measure the unpadded coordinator input, including silent chunks. Neither
    // model padding nor a remote worker's reported duration can move a cue.
    fn push(&mut self, samples: usize, mut out: TranscriptionOutput) {
        let start = self.samples;
        self.samples += samples;
        if !out.text.is_empty() {
            out.segments.push(TranscriptionSegment {
                start: start as f64 / f64::from(ASR_SAMPLE_RATE),
                end: self.samples as f64 / f64::from(ASR_SAMPLE_RATE),
                text: out.text.clone(),
            });
        }
        self.outputs.push(out);
    }

    fn finish(mut self) -> TranscriptionOutput {
        merge_asr_chunks(std::mem::take(&mut self.outputs), self.samples)
    }
}

impl Drop for PendingTranscript<'_> {
    fn drop(&mut self) {
        if !self.outputs.is_empty() {
            self.partial.record(&self.outputs);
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

/// True when unpadded 16 kHz mono float32 PCM is digitally silent or strictly
/// below the conservative noise-floor gate (`rms < 5e-4` and `peak < 2e-3`).
/// Requiring BOTH RMS and peak below threshold ensures a brief quiet spoken word
/// inside a long silent clip is never skipped.
pub fn is_near_silent_pcm(pcm: &[f32]) -> bool {
    if pcm.is_empty() {
        return true;
    }
    let mut sum_sq = 0.0f64;
    let mut peak = 0.0f32;
    for &s in pcm {
        let a = s.abs();
        if a > peak {
            peak = a;
        }
        sum_sq += f64::from(s) * f64::from(s);
    }
    let rms = (sum_sq / pcm.len() as f64).sqrt() as f32;
    rms < SILENCE_RMS_THRESHOLD && peak < SILENCE_PEAK_THRESHOLD
}

/// Retire the in-process Qwen3-ASR native GPU runtime after the worker loop exits.
///
/// Any fatal CUDA/engine fault or panic quarantines BOTH the GPU runtime (leaving
/// weights/KV/workspace/cuBLAS/cuFFT handles leaked in `ManuallyDrop`) AND the
/// sidecar's [`NativeLibrary`] so destructors never invoke `cudaFree`,
/// `cublasDestroy`, `cufftDestroy`, or `dlclose` while the primary model continues
/// serving on the shared CUDA context. Only a clean shutdown drops the runtime,
/// taking `GpuTurn::media()` first on 2-GPU TP2 primaries.
fn retire_asr_runtime<T>(
    mut runtime: std::mem::ManuallyDrop<T>,
    library: Option<&NativeLibrary>,
    faulted: bool,
    gpu_turn: Option<&crate::shared::gpu_turn::GpuTurn>,
) -> bool {
    if faulted {
        if let Some(lib) = library {
            lib.quarantine_module_after_failed_drain();
        }
        tracing::error!(
            "quarantining Qwen3-ASR sidecar GPU storage and native library after fault to protect shared CUDA context"
        );
        return false;
    }
    let _teardown_turn = gpu_turn.map(crate::shared::gpu_turn::GpuTurn::media);
    // SAFETY: worker exited cleanly without a GPU/engine fault; drop once.
    unsafe { std::mem::ManuallyDrop::drop(&mut runtime) };
    true
}

#[cfg(any(test, feature = "dev-asr-batch"))]
mod batch;

struct AsrWork<'a> {
    rx: tokio::sync::mpsc::Receiver<AsrJob>,
    counters: &'a AsrStatsCounters,
    jobs: Vec<AsrJob>,
    // The first job that could not join the current batch stays ahead of the channel.
    deferred: Option<AsrJob>,
}

impl AsrWork<'_> {
    fn next(&mut self) -> Option<AsrJob> {
        self.deferred.take().or_else(|| self.rx.blocking_recv())
    }

    fn single(
        &mut self,
        run: impl FnOnce(&TranscriptionRequest, &dyn Fn() -> bool) -> Result<TranscriptionOutput, AsrRunError>,
    ) -> Result<(), AsrRunError> {
        let job = &self.jobs[0];
        let res = run(&job.req, &|| job.reply.is_closed());
        self.complete(0, res)
    }

    fn complete(
        &mut self,
        index: usize,
        res: Result<TranscriptionOutput, AsrRunError>,
    ) -> Result<(), AsrRunError> {
        if let Err(err @ AsrRunError::StickyCudaFault { .. }) = res {
            return Err(err);
        }
        let job = self.jobs.remove(index);
        match res {
            Ok(out) => {
                self.counters.completed.record(std::slice::from_ref(&out));
                let _ = job.reply.send(Ok(out));
            }
            Err(AsrRunError::Cancelled(_)) => {
                if !job.reply.is_closed() {
                    let _ = job.reply.send(Err(GatewayError::new(
                        ErrorKind::Overloaded,
                        "ASR transcription cancelled",
                    )));
                }
            }
            Err(AsrRunError::Client(err)) => {
                let _ = job.reply.send(Err(err));
            }
            Err(AsrRunError::Busy(reason)) => {
                let mut reply_err =
                    GatewayError::new(ErrorKind::Overloaded, reason).with_code("sidecar_busy");
                reply_err.retry_after = Some(axum::http::HeaderValue::from_static("1"));
                let _ = job.reply.send(Err(reply_err));
            }
            Err(AsrRunError::Evicted(reason)) => {
                let mut reply_err =
                    GatewayError::new(ErrorKind::Overloaded, reason).with_code("evicted_for_primary_kv");
                reply_err.retry_after = Some(axum::http::HeaderValue::from_static("1"));
                let _ = job.reply.send(Err(reply_err));
            }
            Err(AsrRunError::Recoverable(reason)) => Self::reject(job, &reason),
            Err(AsrRunError::StickyCudaFault { .. }) => unreachable!(),
        }
        Ok(())
    }

    fn fail_active(&mut self, reason: &str) {
        for job in self.jobs.drain(..) {
            Self::reject(job, reason);
        }
    }

    fn reject(job: AsrJob, reason: &str) {
        let mut err = GatewayError::new(ErrorKind::Overloaded, reason.to_owned());
        err.retry_after = Some(axum::http::HeaderValue::from_static("1"));
        let _ = job.reply.send(Err(err));
    }
}

fn run_asr_worker_loop<R>(
    rx: tokio::sync::mpsc::Receiver<AsrJob>,
    mut runtime: std::mem::ManuallyDrop<R>,
    library: Option<&NativeLibrary>,
    worker_health: &EngineHealth,
    worker_counters: &AsrStatsCounters,
    gpu_turn: Option<&crate::shared::gpu_turn::GpuTurn>,
    mut run_job: impl FnMut(&mut R, &mut AsrWork<'_>) -> Result<(), AsrRunError>,
) -> bool {
    let mut work = AsrWork {
        rx,
        counters: worker_counters,
        jobs: Vec::new(),
        deferred: None,
    };
    let mut faulted = false;
    while let Some(job) = work.next() {
        if job.reply.is_closed() {
            continue;
        }
        work.jobs.push(job);
        let outcome = catch_unwind(AssertUnwindSafe(|| run_job(&mut *runtime, &mut work)));
        let error = match outcome {
            Ok(Ok(())) => {
                debug_assert!(work.jobs.is_empty());
                continue;
            }
            Ok(Err(err)) => err,
            Err(payload) => {
                let msg = payload
                    .downcast_ref::<&str>()
                    .copied()
                    .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
                    .unwrap_or("unexpected panic in ASR worker");
                AsrRunError::Recoverable(format!("isolated ASR worker panic (sidecar healthy): {msg}"))
            }
        };
        match error {
            AsrRunError::StickyCudaFault { code, detail } => {
                faulted = true;
                let reason = format!("fatal sticky CUDA fault in sidecar/qwen3-asr: code {code}: {detail}");
                tracing::error!(%reason, "Qwen3-ASR sidecar faulted; marking sidecar 503 and quarantining native GPU owners");
                worker_health.record_failure(reason.clone());
                work.fail_active(&reason);
                // Quarantine the owner and fail even jobs already pulled off the channel.
                while let Some(pending) = work.next() {
                    AsrWork::reject(pending, &reason);
                }
                break;
            }
            AsrRunError::Recoverable(reason) => work.fail_active(&reason),
            other => work.fail_active(&format!("ASR worker failed: {other:?}")),
        }
    }
    retire_asr_runtime(runtime, library, faulted || !worker_health.is_healthy(), gpu_turn)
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

    let (tx, rx) = tokio::sync::mpsc::channel::<AsrJob>(MAX_INFLIGHT_ASR_REQUESTS);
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
            validate_asr_cuda_device(
                gpu.cuda_available,
                gpu.integrated,
                gpu.compute_capability_major,
                gpu.compute_capability_minor,
                boot.allow_spark_sm121,
                boot.device,
            )?;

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
            let total_admitted_bytes = accounting.total_bytes();
            tracing::info!(
                sidecar = "qwen3-asr",
                placement = "rtx",
                rank_or_device = %format!("rtx:{}", boot.device),
                reason = "in-process RTX sidecar",
                bytes = total_admitted_bytes,
                primary_kv_delta_bytes = 0u64,
                model = %boot.model_id,
                device = boot.device,
                tied_weights = tied_lm_head,
                pool_tokens = accounting.pool_tokens,
                weights_bytes = accounting.weights_bytes,
                kv_bytes = accounting.kv_bytes,
                workspace_bytes = accounting.workspace_bytes,
                fft_workspace_bytes = audio_ledger.fft_workspace,
                total_mib = total_admitted_bytes / (1 << 20),
                tp2_gpu_turn = boot.gpu_turn.is_some(),
                "in-process Qwen3-ASR sidecar ready"
            );
            #[cfg(feature = "dev-asr-batch")]
            if boot.gpu_turn.is_none() && !boot.allow_spark_sm121 && (boot.pool_tokens as usize) > boot.max_new_tokens.saturating_mul(2) {
                cuteafd_core::unqualified_work::warn_unqualified_work(
                    "decode", "qwen3-asr", "static-rtx-batch-1..4",
                    "Concurrent worker transcript parity and latency are unmeasured.",
                );
            }
            let guard = reconcile::record_sidecar_owners(accounting)?;
            if let Some(send) = ready.take() {
                let _ = send.send(Ok(guard));
            }

            let mut logits_buf = vec![0.0f32; QWEN3_ASR_DEC_VOCAB];
            let mut rng_state: u64 = 0x517c_c1b7_2722_0a95;
            let never_cancelled = AtomicBool::new(false);
            let gpu_runtime = std::mem::ManuallyDrop::new((audio_rt, dec_rt));
            let retired = run_asr_worker_loop(
                rx,
                gpu_runtime,
                Some(&library),
                &worker_health,
                &worker_counters,
                boot.gpu_turn.as_deref(),
                |(audio_rt, dec_rt), work| {
                    #[cfg(feature = "dev-asr-batch")]
                    if boot.gpu_turn.is_none()
                        && !boot.allow_spark_sm121
                        && batch::run(work, audio_rt, dec_rt, &worker_tok, &cfg, &page_table, boot.max_new_tokens)?
                    {
                        return Ok(());
                    }
                    let upload = work.jobs[0].take_upload(boot.pool_tokens as usize);
                    work.single(|req, is_cancelled| {
                        run_single_transcription(
                            audio_rt,
                            dec_rt,
                            &worker_tok,
                            &cfg,
                            &page_table,
                            &mut logits_buf,
                            &mut rng_state,
                            boot.pool_tokens as usize,
                            boot.max_new_tokens,
                            boot.gpu_turn.as_deref(),
                            req,
                            upload?,
                            &never_cancelled,
                            &worker_counters.partial,
                            is_cancelled,
                            false,
                        )
                    })
                },
            );
            if retired {
                let _library_turn = boot
                    .gpu_turn
                    .as_deref()
                    .map(crate::shared::gpu_turn::GpuTurn::media);
                drop(library);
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
    let stats_device = spec.device;
    let stats_provider: Arc<dyn Fn() -> Value + Send + Sync> = Arc::new(move || {
        let mem = reconcile::sidecar_owners_snapshot("qwen3-asr");
        let total_bytes = mem.get("total_bytes").and_then(Value::as_u64).unwrap_or(0);
        json!({
            "sidecar": "qwen3-asr",
            "placement": "rtx",
            "rank_or_device": format!("rtx:{stats_device}"),
            "reason": "in-process RTX sidecar",
            "bytes": total_bytes,
            "primary_kv_delta_bytes": 0,
            "partial_usage": stats_counters.partial.snapshot(),
            "requests": stats_counters.completed.requests.load(Ordering::Relaxed),
            "truncated_requests": stats_counters.completed.truncated_requests.load(Ordering::Relaxed),
            "prompt_tokens": stats_counters.completed.prompt_tokens.load(Ordering::Relaxed),
            "output_tokens": stats_counters.completed.output_tokens.load(Ordering::Relaxed),
            "audio_seconds": (stats_counters.completed.audio_ms.load(Ordering::Relaxed) as f64) / 1000.0,
            "tied_weights": *stats_tied.lock().unwrap_or_else(|e| e.into_inner()),
            "memory": mem,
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

/// Exact invariant-VA byte layout of `Qwen/Qwen3-ASR-0.6B` inside `sidecar_va["asr"]`.
///
/// Layout (all sub-arenas 256 B aligned, contiguous weights at offset 0 for one
/// single chunked H2D pass from `PinnedHostWeightMirror`):
/// `[audio_weights | decoder_weights | decoder_kv | audio_workspace | decoder_workspace | slab_slack]`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AsrElasticArenaSlices {
    pub audio_weights: std::ops::Range<usize>,
    pub decoder_weights: std::ops::Range<usize>,
    pub weights: std::ops::Range<usize>,
    pub decoder_kv: std::ops::Range<usize>,
    pub audio_workspace: std::ops::Range<usize>,
    pub decoder_workspace: std::ops::Range<usize>,
    pub active_weights_bytes: u64,
    pub active_kv_bytes: u64,
    pub active_workspace_bytes: u64,
    pub slot_bytes: usize,
    pub slab_rounding_slack_bytes: u64,
}

impl AsrElasticArenaSlices {
    pub fn compute(
        audio_ledger: &Qwen3AsrAudioLedger,
        decoder_ledger: &Qwen3AsrDecoderLedger,
        slab_bytes: usize,
    ) -> Result<Self> {
        ensure!(
            slab_bytes > 0 && slab_bytes % 256 == 0,
            "ASR elastic slab_bytes ({slab_bytes}) must be a positive multiple of 256 B"
        );
        let aw = usize::try_from(audio_ledger.weights).context("audio_ledger.weights overflow")?;
        let dw =
            usize::try_from(decoder_ledger.weights).context("decoder_ledger.weights overflow")?;
        let kv = usize::try_from(decoder_ledger.kv).context("decoder_ledger.kv overflow")?;
        let aws = usize::try_from(audio_ledger.workspace_total)
            .context("audio_ledger.workspace_total overflow")?;
        let dws = usize::try_from(decoder_ledger.workspace_total)
            .context("decoder_ledger.workspace_total overflow")?;
        for (label, len) in [
            ("audio_weights", aw),
            ("decoder_weights", dw),
            ("decoder_kv", kv),
            ("audio_workspace", aws),
            ("decoder_workspace", dws),
        ] {
            ensure!(
                len > 0 && len % 256 == 0,
                "ASR elastic slice {label} ({len} B) must be a positive multiple of 256 B"
            );
        }

        let mut cursor = 0usize;
        let take = |cur: &mut usize, len: usize| -> Result<std::ops::Range<usize>> {
            let start = *cur;
            let end = start.checked_add(len).context("ASR elastic VA overflow")?;
            *cur = end;
            Ok(start..end)
        };
        let audio_weights = take(&mut cursor, aw)?;
        let decoder_weights = take(&mut cursor, dw)?;
        let weights = audio_weights.start..decoder_weights.end;
        let decoder_kv = take(&mut cursor, kv)?;
        let audio_workspace = take(&mut cursor, aws)?;
        let decoder_workspace = take(&mut cursor, dws)?;

        let total_used = cursor;
        let slot_bytes = total_used
            .checked_add(slab_bytes - 1)
            .context("ASR elastic slot_bytes alignment overflow")?
            / slab_bytes
            * slab_bytes;
        let slab_rounding_slack_bytes = (slot_bytes - total_used) as u64;
        let active_weights_bytes = (weights.len()) as u64;
        let active_kv_bytes = kv as u64;
        let active_workspace_bytes = (aws + dws) as u64;
        debug_assert_eq!(
            active_weights_bytes + active_kv_bytes + active_workspace_bytes + slab_rounding_slack_bytes,
            slot_bytes as u64
        );

        Ok(Self {
            audio_weights,
            decoder_weights,
            weights,
            decoder_kv,
            audio_workspace,
            decoder_workspace,
            active_weights_bytes,
            active_kv_bytes,
            active_workspace_bytes,
            slot_bytes,
            slab_rounding_slack_bytes,
        })
    }

    pub fn slice_va(
        base: cuteafd_ffi::CuteafdDeviceBuffer,
        range: &std::ops::Range<usize>,
    ) -> Result<cuteafd_ffi::CuteafdDeviceBuffer> {
        ensure!(
            !base.ptr.is_null() && range.end <= base.bytes,
            "ASR elastic VA slice {:?} exceeds sidecar_va extent {}",
            range,
            base.bytes
        );
        Ok(cuteafd_ffi::CuteafdDeviceBuffer {
            ptr: (base.ptr as usize + range.start) as *mut std::ffi::c_void,
            bytes: range.len(),
            ..base
        })
    }
}

struct AsrElasticQueueState {
    items: std::collections::VecDeque<AsrJob>,
    closed: bool,
}

/// Shutdown-aware bounded FIFO queue for elastic ASR so `BoundedSidecarThread`'s
/// `stop_fn()` wakes an idle worker immediately even while `SidecarRouter` still
/// retains `Arc<ElasticChannelAsrBackend>`.
struct AsrElasticQueue {
    cap: usize,
    state: Mutex<AsrElasticQueueState>,
    cv: Condvar,
}

impl AsrElasticQueue {
    fn new(cap: usize) -> Self {
        Self {
            cap: cap.max(1),
            state: Mutex::new(AsrElasticQueueState {
                items: std::collections::VecDeque::with_capacity(cap.max(1)),
                closed: false,
            }),
            cv: Condvar::new(),
        }
    }

    fn try_push(&self, job: AsrJob) -> std::result::Result<(), (bool, AsrJob)> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if guard.closed {
            return Err((true, job));
        }
        if guard.items.len() >= self.cap {
            return Err((false, job));
        }
        guard.items.push_back(job);
        self.cv.notify_one();
        Ok(())
    }

    fn pop_blocking(&self, stop_flag: &AtomicBool) -> Option<AsrJob> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if guard.closed || stop_flag.load(Ordering::Acquire) {
                return None;
            }
            if let Some(job) = guard.items.pop_front() {
                return Some(job);
            }
            guard = self.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn close_and_drain(&self, reason: &str) {
        let drained: Vec<AsrJob> = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.closed = true;
            guard.items.drain(..).collect()
        };
        self.cv.notify_all();
        for job in drained {
            let mut err = GatewayError::new(ErrorKind::Overloaded, reason)
                .with_code("sidecar_unavailable");
            err.retry_after = Some(axum::http::HeaderValue::from_static("1"));
            let _ = job.reply.send(Err(err));
        }
    }
}

struct ElasticChannelAsrBackend {
    queue: Arc<AsrElasticQueue>,
    health: EngineHealth,
}

impl TranscriptionBackend for ElasticChannelAsrBackend {
    fn transcribe(
        &self,
        req: TranscriptionRequest,
    ) -> Pin<Box<dyn Future<Output = Result<TranscriptionOutput, GatewayError>> + Send + 'static>> {
        let queue = Arc::clone(&self.queue);
        let health = self.health.clone();
        Box::pin(async move {
            if let Some(reason) = health.reason() {
                let mut err = GatewayError::new(
                    ErrorKind::Overloaded,
                    format!("ASR sidecar unavailable: {reason}"),
                )
                .with_code("sidecar_unavailable");
                err.retry_after = Some(axum::http::HeaderValue::from_static("1"));
                return Err(err);
            }
            let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
            match queue.try_push(AsrJob {
                decoded: None,
                req,
                reply: reply_tx,
            }) {
                Ok(()) => {}
                Err((false, _)) => {
                    let mut err = GatewayError::new(
                        ErrorKind::Overloaded,
                        "ASR transcription queue is full; retry shortly",
                    )
                    .with_code("sidecar_busy");
                    err.retry_after = Some(axum::http::HeaderValue::from_static("1"));
                    return Err(err);
                }
                Err((true, _)) => {
                    let mut err = GatewayError::new(
                        ErrorKind::Overloaded,
                        "ASR sidecar worker stopped",
                    )
                    .with_code("sidecar_unavailable");
                    err.retry_after = Some(axum::http::HeaderValue::from_static("1"));
                    return Err(err);
                }
            }
            reply_rx.await.map_err(|_| {
                let reason = health
                    .reason()
                    .unwrap_or_else(|| "ASR sidecar worker terminated".into());
                let mut err = GatewayError::new(ErrorKind::Overloaded, reason)
                    .with_code("sidecar_unavailable");
                err.retry_after = Some(axum::http::HeaderValue::from_static("1"));
                err
            })?
        })
    }
}

/// Generation-gated `AsrAudioOps` wrapper for elastic VMM execution.
///
/// Acquires `LaunchGate(pinned_gen, Inference)` around async kernel enqueue, drops the
/// guard immediately after `encode_audio` returns, and awaits GPU completion via `post_wait`
/// outside `LaunchGate` so long 300 s clips never block `LaunchGate::close_and_drain(15 ms)`.
struct ElasticAsrAudioOps<'a, A: AsrAudioOps> {
    inner: &'a mut A,
    gate: &'a Arc<crate::shared::elastic_vmm::LaunchGate>,
    pinned_gen: u64,
    last_err: &'a std::cell::RefCell<Option<crate::shared::elastic_vmm::ElasticStageError>>,
    post_wait: Option<&'a dyn Fn() -> std::result::Result<(), Qwen3AsrError>>,
}

impl<'a, A: AsrAudioOps> ElasticAsrAudioOps<'a, A> {
    fn enter_gate(&self) -> std::result::Result<crate::shared::elastic_vmm::LaunchGuard, Qwen3AsrError> {
        use crate::shared::elastic_vmm::{
            ElasticStageError, GatePhase, LaunchGateRejected, LaunchKind,
        };
        self.gate
            .try_enter(self.pinned_gen, LaunchKind::Inference)
            .map_err(|err| {
                let stage_err = match err {
                    LaunchGateRejected::StateMismatch {
                        phase: GatePhase::Faulted,
                        ..
                    } => ElasticStageError::Faulted(
                        "asr elastic sidecar is permanently faulted".into(),
                    ),
                    other => ElasticStageError::Evicted(format!(
                        "asr elastic sidecar evicted for primary KV ({other})"
                    )),
                };
                *self.last_err.borrow_mut() = Some(stage_err);
                Qwen3AsrError::InvalidInput("asr elastic launch gate rejected")
            })
    }
}

impl<'a, A: AsrAudioOps> AsrAudioOps for ElasticAsrAudioOps<'a, A> {
    type Encoded<'b>
        = A::Encoded<'b>
    where
        Self: 'b;

    fn encode_audio(&mut self, pcm_16k: &[f32]) -> Result<Self::Encoded<'_>, Qwen3AsrError> {
        let guard = self.enter_gate()?;
        let encoded = self.inner.encode_audio(pcm_16k)?;
        // Drop LaunchGuard BEFORE waiting on the audio stream so urgent primary KV
        // reclaim drains LaunchGate immediately and synchronizes via RealSidecarStreamFence.
        drop(guard);
        if let Some(wait) = self.post_wait {
            wait()?;
        }
        Ok(encoded)
    }

    fn encoded_token_count<'b>(encoded: &Self::Encoded<'b>) -> usize
    where
        Self: 'b,
    {
        A::encoded_token_count(encoded)
    }
}

/// Generation-gated `AsrDecoderOps` wrapper for elastic VMM execution.
///
/// Forces 256-token `prefill_chunk` splitting and acquires/drops a fresh
/// `LaunchGate(pinned_gen, Inference)` guard on every chunk and decode step (< 15 ms).
struct ElasticAsrDecoderOps<'a, D> {
    inner: &'a mut D,
    gate: &'a Arc<crate::shared::elastic_vmm::LaunchGate>,
    pinned_gen: u64,
    last_err: &'a std::cell::RefCell<Option<crate::shared::elastic_vmm::ElasticStageError>>,
}

impl<'a, D> ElasticAsrDecoderOps<'a, D> {
    fn enter_gate(&self) -> std::result::Result<crate::shared::elastic_vmm::LaunchGuard, Qwen3AsrError> {
        use crate::shared::elastic_vmm::{
            ElasticStageError, GatePhase, LaunchGateRejected, LaunchKind,
        };
        self.gate
            .try_enter(self.pinned_gen, LaunchKind::Inference)
            .map_err(|err| {
                let stage_err = match err {
                    LaunchGateRejected::StateMismatch {
                        phase: GatePhase::Faulted,
                        ..
                    } => ElasticStageError::Faulted(
                        "asr elastic sidecar is permanently faulted".into(),
                    ),
                    other => ElasticStageError::Evicted(format!(
                        "asr elastic sidecar evicted for primary KV ({other})"
                    )),
                };
                *self.last_err.borrow_mut() = Some(stage_err);
                Qwen3AsrError::InvalidInput("asr elastic launch gate rejected")
            })
    }
}

impl<'a, A: AsrAudioOps, D: AsrDecoderOps<A>> AsrDecoderOps<ElasticAsrAudioOps<'a, A>>
    for ElasticAsrDecoderOps<'a, D>
{
    fn prefer_chunked_prefill(&self) -> bool {
        true
    }

    fn prefill(
        &mut self,
        token_ids: &[u32],
        encoded: &A::Encoded<'_>,
        page_table: &[i32],
        logits_out: Option<&mut [f32]>,
    ) -> Result<u32, Qwen3AsrError> {
        let _guard = self.enter_gate()?;
        self.inner.prefill(token_ids, encoded, page_table, logits_out)
    }

    fn prefill_chunk(
        &mut self,
        token_ids: &[u32],
        start_pos: usize,
        encoded: &A::Encoded<'_>,
        audio_offset: usize,
        page_table: &[i32],
        finalize: bool,
        logits_out: Option<&mut [f32]>,
    ) -> Result<Option<u32>, Qwen3AsrError> {
        let _guard = self.enter_gate()?;
        self.inner.prefill_chunk(
            token_ids,
            start_pos,
            encoded,
            audio_offset,
            page_table,
            finalize,
            logits_out,
        )
    }

    fn decode_one(
        &mut self,
        token_id: u32,
        pos: i32,
        page_table: &[i32],
        logits_out: Option<&mut [f32]>,
    ) -> Result<u32, Qwen3AsrError> {
        let _guard = self.enter_gate()?;
        self.inner.decode_one(token_id, pos, page_table, logits_out)
    }
}

fn map_elastic_stage_err_to_asr_run(
    err: crate::shared::elastic_vmm::ElasticStageError,
) -> AsrRunError {
    use crate::shared::elastic_vmm::ElasticStageError;
    match err {
        ElasticStageError::BusyTimeout(msg) => AsrRunError::Busy(msg),
        ElasticStageError::Evicted(msg) => AsrRunError::Evicted(msg),
        ElasticStageError::Faulted(msg) => AsrRunError::StickyCudaFault {
            code: 700,
            detail: msg,
        },
        ElasticStageError::ShuttingDown(msg) | ElasticStageError::StagingFailed(msg) => {
            AsrRunError::Recoverable(msg)
        }
    }
}

fn asr_run_error_to_gateway(err: AsrRunError) -> GatewayError {
    match err {
        AsrRunError::Client(e) => e,
        AsrRunError::Cancelled(_) => GatewayError::new(
            ErrorKind::Overloaded,
            "ASR transcription cancelled",
        ),
        AsrRunError::Busy(reason) => {
            let mut e = GatewayError::new(ErrorKind::Overloaded, reason).with_code("sidecar_busy");
            e.retry_after = Some(axum::http::HeaderValue::from_static("1"));
            e
        }
        AsrRunError::Evicted(reason) => {
            let mut e = GatewayError::new(ErrorKind::Overloaded, reason)
                .with_code("evicted_for_primary_kv");
            e.retry_after = Some(axum::http::HeaderValue::from_static("1"));
            e
        }
        AsrRunError::Recoverable(reason) => {
            let mut e = GatewayError::new(ErrorKind::Overloaded, reason)
                .with_code("sidecar_unavailable");
            e.retry_after = Some(axum::http::HeaderValue::from_static("1"));
            e
        }
        AsrRunError::StickyCudaFault { code, detail } => {
            let mut e = GatewayError::new(
                ErrorKind::Overloaded,
                format!("fatal sticky CUDA fault in sidecar/asr: code {code}: {detail}"),
            )
            .with_code("sidecar_unavailable");
            e.retry_after = Some(axum::http::HeaderValue::from_static("1"));
            e
        }
    }
}

/// Prepare an elastic VMM in-process `Qwen/Qwen3-ASR-0.6B` sidecar plan purely on CPU
/// (`0 B` physical GPU VRAM allocated while `Cold`!). Computes exact `sidecar_va["asr"]`
/// slices, pinned host mirror bytes (`sidecar/asr/host-weights`), and `SidecarSlotSpec`,
/// returning an [`ElasticSidecarPlan`] bound by `serve-qwen4` to `NativeElasticVmmPool`.
pub fn prepare_elastic_asr_sidecar_plan(
    spec: InProcessAsrSidecarSpec,
    elastic_cfg: crate::shared::elastic_vmm::ElasticVmmConfig,
) -> Result<crate::shared::elastic_vmm::ElasticSidecarPlan> {
    use crate::shared::elastic_vmm::{
        drain_streams_bounded, wait_stream_bounded, BoundedSidecarThread, ElasticSidecarBinding,
        ElasticSidecarHandle, ElasticSidecarPlan, ElasticStageError, ElasticVoiceWakeController,
        LaunchKind, PinnedHostWeightMirror, SidecarHostMirror, SidecarPriority, SidecarSlotSpec,
        ELASTIC_H2D_CHUNK_BYTES, ELASTIC_RETIRE_DRAIN_TIMEOUT, ELASTIC_SLOT_ASR,
    };

    elastic_cfg.validate()?;
    ensure!(
        (4_096..=65_536).contains(&spec.pool_tokens) && spec.pool_tokens % 64 == 0,
        "SIDECAR_ASR_POOL_TOKENS must be a multiple of 64 in 4096..=65536 (got {})",
        spec.pool_tokens
    );
    let cfg = load_checkpoint_config(&spec.snapshot)?;
    let tokenizer = Arc::new(
        LoadedTokenizer::from_snapshot(&spec.snapshot).with_context(|| {
            format!(
                "loading Qwen3-ASR tokenizer from {}",
                spec.snapshot.display()
            )
        })?,
    );
    let tied_lm_head = detect_tied_lm_head(&spec.snapshot, &cfg)?;
    let audio_spec = build_audio_spec(QWEN3_ASR_MAX_SAMPLES);
    let decoder_spec =
        build_decoder_spec(spec.pool_tokens, tied_lm_head, cfg.rms_eps, cfg.rope_theta);
    let audio_ledger = NativeQwen3AsrAudio::required(&spec.native_lib, &audio_spec)
        .context("querying Qwen3-ASR audio arena requirements on CPU")?;
    let decoder_ledger = NativeQwen3AsrDecoder::required(&spec.native_lib, &decoder_spec)
        .context("querying Qwen3-ASR decoder arena requirements on CPU")?;
    let slices =
        AsrElasticArenaSlices::compute(&audio_ledger, &decoder_ledger, elastic_cfg.slab_bytes())?;
    let host_mirror_bytes = slices.active_weights_bytes;

    let slot_spec = SidecarSlotSpec {
        slot_id: ELASTIC_SLOT_ASR,
        sidecar_id: "asr".into(),
        priority: SidecarPriority::VoiceRealtime,
        slot_bytes: slices.slot_bytes,
        active_weights_bytes: slices.active_weights_bytes,
        active_kv_bytes: slices.active_kv_bytes,
        active_workspace_bytes: slices.active_workspace_bytes,
        static_graph_and_const_bytes: 0,
        graphs_bytes: 0,
        graphs_resident_bytes: Some((0, 0)),
        graph_namespace: None,
        pool_tokens: u64::from(spec.pool_tokens),
        served_context: spec.pool_tokens as usize,
        host_weights_mirror_bytes: host_mirror_bytes,
    };
    let device = spec.device;
    let host_mirror_spec = SidecarHostMirror {
        sidecar_id: "asr".into(),
        bytes: host_mirror_bytes,
    };

    // Two-phase elastic boot (fixes #37232 first-wake cuBLAS/cuFFT EAGER timeout while keeping
    // Cold sidecar arenas at 0 B and `memory_reconciliation` exact to the byte):
    // - Phase 1 (HERE, before `serve-qwen4` samples `"sampled baseline"`): spawn the persistent
    //   ASR worker OS thread, pack the pinned host weight mirror (`sidecar/asr/host-weights`),
    //   and call `open_external_cold` on both AuT + decoder to pre-warm their shared thread-local
    //   cuBLAS handle and `cufftSetAutoAllocation(0)` cuFFT plan BEFORE primary baseline sampling.
    // - Phase 2 (inside `plan.spawn(binding)` after `NativeElasticVmmPool` reserves `sidecar_va`):
    //   hand `BoundAsrSlot` to the parked worker thread, which runs `bind_external_va` (pure
    //   pointer arithmetic, 0 B GPU allocations) and starts serving.
    struct BoundAsrSlot {
        slot_id: u32,
        sidecar_va_addr: usize,
        sidecar_va_bytes: usize,
        sidecar_va_device_id: i32,
        sidecar_va_flags: u64,
        launch_gate: Arc<crate::shared::elastic_vmm::LaunchGate>,
        wake_tx: crate::shared::elastic_vmm::SidecarWakeSender,
        stage_timeout_ms: u64,
        active_requests: Arc<std::sync::atomic::AtomicUsize>,
        activity_seq: Arc<AtomicU64>,
        admission_lock: Arc<Mutex<()>>,
        stream_registry: crate::shared::elastic_vmm::SidecarStreamRegistry,
    }
    struct PrewarmedAsrWorkerGuard {
        bind_tx: Option<std::sync::mpsc::SyncSender<BoundAsrSlot>>,
        thread: Option<BoundedSidecarThread>,
    }
    impl Drop for PrewarmedAsrWorkerGuard {
        fn drop(&mut self) {
            self.bind_tx.take();
            if let Some(thread) = self.thread.take() {
                let _ = thread.stop_and_join(Duration::from_secs(5));
            }
        }
    }

    let health = EngineHealth::new();
    let counters = Arc::new(AsrStatsCounters::default());
    let queue = Arc::new(AsrElasticQueue::new(MAX_INFLIGHT_ASR_REQUESTS));
    let stop_flag = Arc::new(AtomicBool::new(false));
    let stop_notify = Arc::new(tokio::sync::Notify::new());

    let (prewarm_tx, prewarm_rx) = std::sync::mpsc::channel::<Result<()>>();
    let (bind_tx, bind_rx) = std::sync::mpsc::sync_channel::<BoundAsrSlot>(1);
    let (bound_tx, bound_rx) = std::sync::mpsc::channel::<Result<()>>();

    let worker_health = health.clone();
    let worker_counters = Arc::clone(&counters);
    let worker_queue = Arc::clone(&queue);
    let worker_stop_flag = Arc::clone(&stop_flag);
    let worker_stop_notify = Arc::clone(&stop_notify);
    let worker_tok = Arc::clone(&tokenizer);
    let worker_totals = Arc::new(console::EngineTotals::new());
    let boot = spec.clone();
    let slices_worker = slices.clone();

    let stop_flag_for_stop = Arc::clone(&stop_flag);
    let stop_notify_for_stop = Arc::clone(&stop_notify);
    let queue_for_stop = Arc::clone(&queue);
    let prewarm_t0 = Instant::now();
    let thread = BoundedSidecarThread::spawn(
        ELASTIC_SLOT_ASR,
        move || {
            stop_flag_for_stop.store(true, Ordering::Release);
            stop_notify_for_stop.notify_waiters();
            queue_for_stop.close_and_drain("elastic Qwen3-ASR sidecar shutting down");
        },
        move || {
            let _console_guard = console::scope_sidecar(worker_totals);
            let _health_guard = api::scope_engine_health(worker_health.clone());
            let _ledger_owner = cuteafd_ffi::memory_ledger::owner("sidecar/asr");

            // Phase 1: Pre-baseline GPU check, pinned host weight packing, and cold external
            // owner creation (pre-warms shared thread-local cuBLAS + cuFFT plan, 0 B arenas!).
            let phase1_res = (|| -> Result<_> {
                // SAFETY: NativeLibrary stays alive until all streams retire cleanly
                // (or is quarantined in ManuallyDrop on fault/timeout).
                let library = Arc::new(unsafe { NativeLibrary::load(&boot.native_lib)? });
                library.cuda_set_device(boot.device)?;
                let gpu = library.cuda_device_info(boot.device)?;
                validate_asr_cuda_device(
                    gpu.cuda_available,
                    gpu.integrated,
                    gpu.compute_capability_major,
                    gpu.compute_capability_minor,
                    false,
                    boot.device,
                )?;
                ensure!(
                    gpu.integrated == 0
                        && (gpu.compute_capability_major, gpu.compute_capability_minor) == (12, 0),
                    "ELASTIC_VMM=on Qwen3-ASR requires a discrete SM120 RTX GPU (got sm={}.{}, integrated={})",
                    gpu.compute_capability_major,
                    gpu.compute_capability_minor,
                    gpu.integrated
                );

                // 1. Allocate pinned host mirror (`sidecar/asr/host-weights`) and pack
                //    AuT + decoder weights directly into pinned host RAM (0 B VRAM!).
                let mut host_mirror = PinnedHostWeightMirror::alloc_zeroed(
                    &library,
                    slices_worker.weights.len(),
                    "sidecar/asr/host-weights",
                )?;
                pack_weights_into_contiguous_slice(
                    &boot.snapshot,
                    &audio_spec,
                    &decoder_spec,
                    tied_lm_head,
                    host_mirror.bytes_mut(),
                )?;

                // 2. Create cold external AuT + decoder owners on this worker thread (pre-warms
                //    shared thread-local cuBLAS handle & `cufftSetAutoAllocation(0)` cuFFT plan
                //    before primary baseline, with 0 B sidecar weight/KV/workspace arenas!).
                // SAFETY: runs on this dedicated worker OS thread which will later bind VAs
                // and run reinit/inference.
                let audio_rt = unsafe {
                    NativeQwen3AsrAudio::open_external_cold(
                        &boot.native_lib,
                        &audio_spec,
                        boot.device,
                    )?
                };
                let dec_rt = unsafe {
                    NativeQwen3AsrDecoder::open_external_cold(
                        &boot.native_lib,
                        &decoder_spec,
                        boot.device,
                    )?
                };

                let audio_stream = audio_rt.stream()?;
                let dec_stream = dec_rt.stream()?;
                let h2d_stream = library.cuda_stream_create_named("sidecar/asr/h2d")?;

                Ok((
                    library,
                    std::mem::ManuallyDrop::new(host_mirror),
                    std::mem::ManuallyDrop::new((audio_rt, dec_rt)),
                    audio_stream,
                    dec_stream,
                    h2d_stream,
                ))
            })();

            let (library, mut host_mirror, mut gpu_runtime, audio_stream, dec_stream, h2d_stream) =
                match phase1_res {
                    Ok(state) => state,
                    Err(err) => {
                        let reason = format!("elastic Qwen3-ASR Phase-1 prewarm failed: {err:#}");
                        worker_health.record_failure(reason);
                        let _ = prewarm_tx.send(Err(err));
                        return;
                    }
                };

            if prewarm_tx.send(Ok(())).is_err() {
                unsafe {
                    std::mem::ManuallyDrop::drop(&mut gpu_runtime);
                    let _ = library.cuda_stream_destroy(h2d_stream);
                    std::mem::ManuallyDrop::drop(&mut host_mirror);
                }
                drop(library);
                return;
            }

            // Park until `elastic.spawn_sidecars()` hands us the reserved invariant `sidecar_va`.
            let bound = match bind_rx.recv() {
                Ok(b) => b,
                Err(_) => {
                    // Primary failed or shut down before binding sidecars; release Phase-1 handles.
                    unsafe {
                        std::mem::ManuallyDrop::drop(&mut gpu_runtime);
                        let _ = library.cuda_stream_destroy(h2d_stream);
                        std::mem::ManuallyDrop::drop(&mut host_mirror);
                    }
                    drop(library);
                    return;
                }
            };

            let slot_id = bound.slot_id;
            let stream_registry = bound.stream_registry.clone();
            let phase2_res = (|| -> Result<_> {
                let sidecar_va = cuteafd_ffi::CuteafdDeviceBuffer {
                    ptr: bound.sidecar_va_addr as *mut std::ffi::c_void,
                    bytes: bound.sidecar_va_bytes,
                    device_id: bound.sidecar_va_device_id,
                    flags: bound.sidecar_va_flags,
                };
                let audio_w_va =
                    AsrElasticArenaSlices::slice_va(sidecar_va, &slices_worker.audio_weights)?;
                let dec_w_va = AsrElasticArenaSlices::slice_va(
                    sidecar_va,
                    &slices_worker.decoder_weights,
                )?;
                let weights_va =
                    AsrElasticArenaSlices::slice_va(sidecar_va, &slices_worker.weights)?;
                let dec_kv_va =
                    AsrElasticArenaSlices::slice_va(sidecar_va, &slices_worker.decoder_kv)?;
                let audio_ws_va = AsrElasticArenaSlices::slice_va(
                    sidecar_va,
                    &slices_worker.audio_workspace,
                )?;
                let dec_ws_va = AsrElasticArenaSlices::slice_va(
                    sidecar_va,
                    &slices_worker.decoder_workspace,
                )?;

                // SAFETY: all slices are verified disjoint 256 B-aligned ranges inside
                // permanently reserved `sidecar_va["asr"]` (0 B GPU allocations, zero GPU
                // dereferences while Cold).
                let (audio_rt, dec_rt) = &mut *gpu_runtime;
                unsafe {
                    audio_rt.bind_external_va(
                        audio_w_va.ptr,
                        audio_w_va.bytes as u64,
                        audio_ws_va.ptr,
                        audio_ws_va.bytes as u64,
                    )?;
                    dec_rt.bind_external_va(
                        dec_w_va.ptr,
                        dec_w_va.bytes as u64,
                        dec_kv_va.ptr,
                        dec_kv_va.bytes as u64,
                        dec_ws_va.ptr,
                        dec_ws_va.bytes as u64,
                    )?;
                }

                stream_registry
                    .register_streams(slot_id, &[audio_stream, dec_stream, h2d_stream]);
                let controller = ElasticVoiceWakeController::new(
                    slot_id,
                    "asr",
                    Arc::clone(&bound.launch_gate),
                    bound.wake_tx.clone(),
                    bound.stage_timeout_ms,
                    Arc::clone(&bound.active_requests),
                    Arc::clone(&bound.activity_seq),
                    Arc::clone(&bound.admission_lock),
                    Arc::clone(&worker_stop_flag),
                    Arc::clone(&worker_stop_notify),
                )?;
                Ok((weights_va, controller))
            })();

            let (weights_va, controller) = match phase2_res {
                Ok(state) => state,
                Err(err) => {
                    let reason = format!("elastic Qwen3-ASR Phase-2 VA bind failed: {err:#}");
                    worker_health.record_failure(reason.clone());
                    stream_registry.mark_faulted(slot_id, reason);
                    let _ = bound_tx.send(Err(err));
                    unsafe {
                        std::mem::ManuallyDrop::drop(&mut gpu_runtime);
                        let _ = library.cuda_stream_destroy(h2d_stream);
                        std::mem::ManuallyDrop::drop(&mut host_mirror);
                    }
                    drop(library);
                    return;
                }
            };

            if bound_tx.send(Ok(())).is_err() {
                let _ = stream_registry.retire_drained(slot_id, || {
                    drain_streams_bounded(
                        &library,
                        boot.device,
                        &[audio_stream, dec_stream, h2d_stream],
                        ELASTIC_RETIRE_DRAIN_TIMEOUT,
                        "qwen3-asr-elastic-abort",
                    )
                });
                unsafe {
                    std::mem::ManuallyDrop::drop(&mut gpu_runtime);
                    let _ = library.cuda_stream_destroy(h2d_stream);
                    std::mem::ManuallyDrop::drop(&mut host_mirror);
                }
                drop(library);
                return;
            }

            tracing::info!(
                sidecar = "asr",
                elastic_vmm = true,
                placement = "rtx",
                rank_or_device = %format!("rtx:{}", boot.device),
                model = %boot.model_id,
                device = boot.device,
                tied_weights = tied_lm_head,
                pool_tokens = boot.pool_tokens,
                slot_mib = slices_worker.slot_bytes / (1 << 20),
                host_mirror_mib = slices_worker.active_weights_bytes / (1 << 20),
                "elastic VMM Qwen3-ASR sidecar ready (Cold, 0 B physical VRAM, cuBLAS+cuFFT pre-warmed)"
            );

            let num_pages = (boot.pool_tokens as usize) / QWEN3_ASR_DEC_PAGE_SIZE;
            let page_table: Vec<i32> = (0..num_pages as i32).collect();
            let mut logits_buf = vec![0.0f32; QWEN3_ASR_DEC_VOCAB];
            let mut rng_state: u64 = 0x517c_c1b7_2722_0a95;
            let never_cancelled = AtomicBool::new(false);
            let mut faulted = false;

            while let Some(job) = worker_queue.pop_blocking(&worker_stop_flag) {
                if job.reply.is_closed() {
                    continue;
                }
                let is_cancelled = || {
                    job.reply.is_closed() || worker_stop_flag.load(Ordering::Acquire)
                };
                let run_res = catch_unwind(AssertUnwindSafe(
                    || -> std::result::Result<TranscriptionOutput, AsrRunError> {
                        if is_cancelled() {
                            return Err(AsrRunError::Cancelled(CancelPhase::Queued));
                        }
                        if let Some(prompt) = job.req.prompt.as_deref() {
                            let max_prompt_bytes =
                                MAX_PROMPT_BYTES.min((boot.pool_tokens as usize).saturating_mul(8));
                            if prompt.len() > max_prompt_bytes {
                                return Err(AsrRunError::Client(GatewayError::invalid(format!(
                                    "ASR prompt ({} bytes) exceeds {max_prompt_bytes} byte limit",
                                    prompt.len()
                                ))));
                            }
                        }
                        let prep_start = Instant::now();
                        let pcm_16k =
                            decode_audio_to_16k_mono(&job.req.audio_bytes, job.req.format)
                                .map_err(AsrRunError::Client)?;
                        let prep = prep_start.elapsed();
                        let chunks: Vec<&[f32]> = asr_chunks(&pcm_16k).collect();

                        // Pure CPU near-silence check so silent audio never wakes the GPU.
                        if !chunks.is_empty() && chunks.iter().all(|c| is_near_silent_pcm(c)) {
                            let mut pending = PendingTranscript {
                                samples: 0,
                                outputs: Vec::new(),
                                partial: &worker_counters.partial,
                            };
                            for c in chunks {
                                match prepare_asr_pcm_utterance(
                                    &worker_tok,
                                    boot.pool_tokens as usize,
                                    boot.max_new_tokens,
                                    c,
                                    job.req.language.as_deref(),
                                    job.req.prompt.as_deref(),
                                    &is_cancelled,
                                )? {
                                    PreparedAsrUtterance::Silent(out) => {
                                        pending.push(c.len(), out);
                                    }
                                    PreparedAsrUtterance::Ready { .. } => {
                                        unreachable!("all chunks verified near-silent");
                                    }
                                }
                            }
                            return Ok(pending.finish());
                        }

                        let _active_guard = controller.begin_request();
                        let mut pending = PendingTranscript {
                            samples: 0,
                            outputs: Vec::new(),
                            partial: &worker_counters.partial,
                        };

                        for (index, chunk) in chunks.into_iter().enumerate() {
                            if is_cancelled() {
                                return Err(AsrRunError::Cancelled(CancelPhase::Queued));
                            }
                            let (audio_rt, dec_rt) = &mut *gpu_runtime;
                            let pinned_gen = controller
                                .ensure_resident_with(|wake_gen, deadline| {
                                    let t_stage = Instant::now();
                                    audio_rt
                                        .invalidate_external()
                                        .context("invalidating external ASR audio state")?;
                                    dec_rt
                                        .invalidate_external()
                                        .context("invalidating external ASR decoder state")?;
                                    let t_h2d = Instant::now();
                                    host_mirror.upload_chunked_under_gate(
                                        &library,
                                        boot.device,
                                        weights_va,
                                        h2d_stream,
                                        controller.launch_gate(),
                                        wake_gen,
                                        ELASTIC_H2D_CHUNK_BYTES,
                                        deadline,
                                        controller.stop_flag(),
                                    )?;
                                    let h2d_ms = t_h2d.elapsed().as_secs_f64() * 1000.0;
                                    let t_h2d_fence = Instant::now();
                                    wait_stream_bounded(
                                        &library,
                                        boot.device,
                                        h2d_stream,
                                        deadline,
                                        controller.stop_flag(),
                                        "asr-h2d-weights",
                                    )
                                    .with_context(|| {
                                        format!(
                                            "asr-h2d-weights failed (h2d_ms={h2d_ms:.1}, total_ms={:.1})",
                                            t_stage.elapsed().as_secs_f64() * 1000.0
                                        )
                                    })?;
                                    let h2d_fence_ms = t_h2d_fence.elapsed().as_secs_f64() * 1000.0;
                                    let t_reinit = Instant::now();
                                    {
                                        let _g = controller
                                            .launch_gate()
                                            .try_enter(wake_gen, LaunchKind::Waking)
                                            .map_err(|e| {
                                                anyhow::anyhow!(
                                                    "asr audio reinit preempted by LaunchGate: {e}"
                                                )
                                            })?;
                                        audio_rt
                                            .reinit_external()
                                            .context("reinitializing external ASR audio runtime")?;
                                    }
                                    {
                                        let _g = controller
                                            .launch_gate()
                                            .try_enter(wake_gen, LaunchKind::Waking)
                                            .map_err(|e| {
                                                anyhow::anyhow!(
                                                    "asr decoder reinit preempted by LaunchGate: {e}"
                                                )
                                            })?;
                                        dec_rt
                                            .reinit_external()
                                            .context("reinitializing external ASR decoder runtime")?;
                                    }
                                    let reinit_ms = t_reinit.elapsed().as_secs_f64() * 1000.0;
                                    let t_reinit_fence = Instant::now();
                                    wait_stream_bounded(
                                        &library,
                                        boot.device,
                                        audio_stream,
                                        deadline,
                                        controller.stop_flag(),
                                        "asr-audio-reinit",
                                    )
                                    .with_context(|| {
                                        format!(
                                            "asr-audio-reinit failed (h2d_ms={h2d_ms:.1}, h2d_fence_ms={h2d_fence_ms:.1}, reinit_ms={reinit_ms:.1}, total_ms={:.1})",
                                            t_stage.elapsed().as_secs_f64() * 1000.0
                                        )
                                    })?;
                                    wait_stream_bounded(
                                        &library,
                                        boot.device,
                                        dec_stream,
                                        deadline,
                                        controller.stop_flag(),
                                        "asr-decoder-reinit",
                                    )
                                    .with_context(|| {
                                        format!(
                                            "asr-decoder-reinit failed (h2d_ms={h2d_ms:.1}, h2d_fence_ms={h2d_fence_ms:.1}, reinit_ms={reinit_ms:.1}, total_ms={:.1})",
                                            t_stage.elapsed().as_secs_f64() * 1000.0
                                        )
                                    })?;
                                    let reinit_fence_ms =
                                        t_reinit_fence.elapsed().as_secs_f64() * 1000.0;
                                    let total_stage_ms = t_stage.elapsed().as_secs_f64() * 1000.0;
                                    tracing::info!(
                                        sidecar = "asr",
                                        wake_gen,
                                        h2d_ms = format_args!("{h2d_ms:.2}"),
                                        h2d_fence_ms = format_args!("{h2d_fence_ms:.2}"),
                                        reinit_ms = format_args!("{reinit_ms:.2}"),
                                        reinit_fence_ms = format_args!("{reinit_fence_ms:.2}"),
                                        total_stage_ms = format_args!("{total_stage_ms:.2}"),
                                        "elastic Qwen3-ASR wake staging complete"
                                    );
                                    Ok(())
                                })
                                .map_err(map_elastic_stage_err_to_asr_run)?;

                            let last_elastic_err: std::cell::RefCell<
                                Option<ElasticStageError>,
                            > = std::cell::RefCell::new(None);
                            let post_wait = || -> std::result::Result<(), Qwen3AsrError> {
                                wait_stream_bounded(
                                    &library,
                                    boot.device,
                                    audio_stream,
                                    Instant::now() + Duration::from_secs(30),
                                    controller.stop_flag(),
                                    "asr-audio-encode-wait",
                                )
                                .map_err(|e| {
                                    let msg = format!("{e:#}");
                                    if controller.stop_flag().load(Ordering::Acquire) {
                                        *last_elastic_err.borrow_mut() =
                                            Some(ElasticStageError::ShuttingDown(msg));
                                        Qwen3AsrError::InvalidInput("asr encode wait aborted by shutdown")
                                    } else {
                                        Qwen3AsrError::Native(700)
                                    }
                                })
                            };
                            let mut gated_audio = ElasticAsrAudioOps {
                                inner: audio_rt,
                                gate: controller.launch_gate(),
                                pinned_gen,
                                last_err: &last_elastic_err,
                                post_wait: Some(&post_wait),
                            };
                            let mut gated_dec = ElasticAsrDecoderOps {
                                inner: dec_rt,
                                gate: controller.launch_gate(),
                                pinned_gen,
                                last_err: &last_elastic_err,
                            };
                            let chunk_res = run_single_transcription_pcm_with_prep(
                                &mut gated_audio,
                                &mut gated_dec,
                                &worker_tok,
                                &cfg,
                                &page_table,
                                &mut logits_buf,
                                &mut rng_state,
                                boot.pool_tokens as usize,
                                boot.max_new_tokens,
                                None,
                                chunk,
                                job.req.language.as_deref(),
                                job.req.prompt.as_deref(),
                                job.req.temperature,
                                &never_cancelled,
                                &is_cancelled,
                                false,
                                if index == 0 { prep } else { Duration::ZERO },
                            );
                            match chunk_res {
                                Ok((out, _timings)) => pending.push(chunk.len(), out),
                                Err(err) => {
                                    if let Some(stage_err) = last_elastic_err.borrow_mut().take()
                                    {
                                        return Err(map_elastic_stage_err_to_asr_run(stage_err));
                                    }
                                    return Err(err);
                                }
                            }
                        }
                        Ok(pending.finish())
                    },
                ));

                let res = match run_res {
                    Ok(r) => r,
                    Err(payload) => {
                        let msg = payload
                            .downcast_ref::<&str>()
                            .copied()
                            .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
                            .unwrap_or("unexpected panic in elastic ASR worker");
                        Err(AsrRunError::Recoverable(format!(
                            "isolated elastic ASR worker panic (sidecar healthy): {msg}"
                        )))
                    }
                };

                match res {
                    Ok(out) => {
                        worker_counters.completed.record(std::slice::from_ref(&out));
                        let _ = job.reply.send(Ok(out));
                    }
                    Err(AsrRunError::StickyCudaFault { code, detail }) => {
                        faulted = true;
                        let reason = format!(
                            "fatal sticky CUDA fault in elastic sidecar/asr: code {code}: {detail}"
                        );
                        tracing::error!(%reason);
                        worker_health.record_failure(reason.clone());
                        stream_registry.mark_faulted(slot_id, reason.clone());
                        let _ = job.reply.send(Err(asr_run_error_to_gateway(
                            AsrRunError::StickyCudaFault { code, detail },
                        )));
                        worker_queue.close_and_drain(&reason);
                        break;
                    }
                    Err(other) => {
                        let _ = job.reply.send(Err(asr_run_error_to_gateway(other)));
                    }
                }
            }

            // Bounded retirement: fence all registered ASR streams BEFORE destroying
            // CUDA streams / external wrappers / pinned host mirror.
            if !faulted && worker_health.is_healthy() {
                if let Err(err) = stream_registry.retire_drained(slot_id, || {
                    drain_streams_bounded(
                        &library,
                        boot.device,
                        &[audio_stream, dec_stream, h2d_stream],
                        ELASTIC_RETIRE_DRAIN_TIMEOUT,
                        "qwen3-asr-elastic-retire",
                    )
                }) {
                    faulted = true;
                    tracing::error!(
                        %err,
                        "elastic Qwen3-ASR stream retirement drain failed; quarantining storage"
                    );
                }
            } else {
                let reason = worker_health
                    .reason()
                    .unwrap_or_else(|| "elastic Qwen3-ASR faulted".into());
                stream_registry.mark_faulted(slot_id, reason);
            }

            if faulted || !worker_health.is_healthy() {
                library.quarantine_module_after_failed_drain();
                tracing::error!(
                    "quarantining elastic Qwen3-ASR GPU storage and native library after fault"
                );
            } else {
                // SAFETY: all registered streams drained cleanly and no further GPU use exists.
                unsafe {
                    std::mem::ManuallyDrop::drop(&mut gpu_runtime);
                    let _ = library.cuda_stream_destroy(h2d_stream);
                    std::mem::ManuallyDrop::drop(&mut host_mirror);
                }
                drop(library);
            }
        },
    );

    match prewarm_rx.recv() {
        Ok(Ok(())) => {}
        Ok(Err(err)) => {
            drop(bind_tx);
            let _ = thread.stop_and_join(Duration::from_secs(5));
            return Err(err).context("pre-warming elastic Qwen3-ASR sidecar");
        }
        Err(_) => {
            drop(bind_tx);
            let _ = thread.stop_and_join(Duration::from_secs(5));
            bail!("elastic Qwen3-ASR sidecar worker exited during Phase-1 prewarm");
        }
    }
    tracing::info!(
        sidecar = "asr",
        device,
        prewarm_ms = format_args!("{:.1}", prewarm_t0.elapsed().as_secs_f64() * 1000.0),
        host_mirror_mib = host_mirror_bytes / (1 << 20),
        "elastic Qwen3-ASR Phase-1 prewarm complete before primary baseline (0 B sidecar arenas)"
    );

    let mut worker_guard = PrewarmedAsrWorkerGuard {
        bind_tx: Some(bind_tx),
        thread: Some(thread),
    };

    let spawn = Box::new(move |binding: ElasticSidecarBinding| -> Result<ElasticSidecarHandle> {
        ensure!(
            binding.slot_id == ELASTIC_SLOT_ASR,
            "unexpected elastic slot_id {} for Qwen3-ASR sidecar",
            binding.slot_id
        );
        ensure!(
            !binding.sidecar_va.ptr.is_null() && binding.sidecar_va.bytes >= slices.slot_bytes,
            "elastic sidecar_va too small for Qwen3-ASR ({} < {})",
            binding.sidecar_va.bytes,
            slices.slot_bytes
        );

        let slot_id = binding.slot_id;
        let active_requests_handle = Arc::clone(&binding.active_requests);
        let activity_seq_handle = Arc::clone(&binding.activity_seq);
        let tx = worker_guard
            .bind_tx
            .take()
            .context("elastic Qwen3-ASR worker bind channel already consumed")?;
        let thread = worker_guard
            .thread
            .take()
            .context("elastic Qwen3-ASR worker thread already consumed")?;

        tx.send(BoundAsrSlot {
            slot_id,
            sidecar_va_addr: binding.sidecar_va.ptr as usize,
            sidecar_va_bytes: binding.sidecar_va.bytes,
            sidecar_va_device_id: binding.sidecar_va.device_id,
            sidecar_va_flags: binding.sidecar_va.flags,
            launch_gate: Arc::clone(&binding.launch_gate),
            wake_tx: binding.wake_tx.clone(),
            stage_timeout_ms: binding.config.voice_stage_timeout_ms,
            active_requests: Arc::clone(&binding.active_requests),
            activity_seq: Arc::clone(&binding.activity_seq),
            admission_lock: Arc::clone(&binding.admission_lock),
            stream_registry: binding.stream_registry.clone(),
        })
        .map_err(|_| anyhow::anyhow!("elastic Qwen3-ASR worker exited before VA binding"))?;

        match bound_rx.recv() {
            Ok(Ok(())) => {}
            Ok(Err(err)) => {
                let _ = thread.stop_and_join(Duration::from_secs(2));
                return Err(err).context("binding elastic Qwen3-ASR sidecar VAs");
            }
            Err(_) => {
                let _ = thread.stop_and_join(Duration::from_secs(2));
                bail!("elastic Qwen3-ASR sidecar worker exited during VA bind");
            }
        }

        let stats_counters = Arc::clone(&counters);
        let stats_device = spec.device;
        let stats_provider: Arc<dyn Fn() -> Value + Send + Sync> = Arc::new(move || {
            let mem = reconcile::sidecar_owners_snapshot("asr");
            let total_bytes = mem.get("total_bytes").and_then(Value::as_u64).unwrap_or(0);
            json!({
                "sidecar": "asr",
                "elastic_vmm": true,
                "placement": "rtx",
                "rank_or_device": format!("rtx:{stats_device}"),
                "reason": "in-process elastic VMM RTX sidecar",
                "bytes": total_bytes,
                "primary_kv_delta_bytes": 0,
                "partial_usage": stats_counters.partial.snapshot(),
                "requests": stats_counters.completed.requests.load(Ordering::Relaxed),
                "truncated_requests": stats_counters.completed.truncated_requests.load(Ordering::Relaxed),
                "prompt_tokens": stats_counters.completed.prompt_tokens.load(Ordering::Relaxed),
                "output_tokens": stats_counters.completed.output_tokens.load(Ordering::Relaxed),
                "audio_seconds": (stats_counters.completed.audio_ms.load(Ordering::Relaxed) as f64) / 1000.0,
                "tied_weights": tied_lm_head,
                "memory": mem,
            })
        });

        let backend: Arc<dyn TranscriptionBackend> = Arc::new(ElasticChannelAsrBackend {
            queue,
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

        Ok(ElasticSidecarHandle {
            slot_id,
            sidecar_id: "asr".into(),
            entry,
            health,
            active_requests: active_requests_handle,
            activity_seq: activity_seq_handle,
            thread,
        })
    });

    Ok(ElasticSidecarPlan {
        slot_id: ELASTIC_SLOT_ASR,
        sidecar_id: "asr".into(),
        priority: SidecarPriority::VoiceRealtime,
        device,
        spec: slot_spec,
        host_mirror: host_mirror_spec,
        pre_primary_cublas_initialized: true,
        spawn,
    })
}

/// Split execution error classification for Qwen3-ASR (RFC §5.1).
#[derive(Debug)]
pub enum AsrRunError {
    /// Invalid user input (HTTP 400).
    Client(GatewayError),
    /// Request cancelled cleanly at an explicit phase boundary.
    Cancelled(CancelPhase),
    /// Elastic VMM cold wake timed out or primary KV had insufficient room (`503 sidecar_busy`,
    /// `Retry-After: 1`) — does NOT poison worker health.
    Busy(String),
    /// Elastic VMM sidecar was evicted for urgent primary KV reclamation
    /// (`503 evicted_for_primary_kv`, `Retry-After: 1`) — does NOT poison worker health.
    Evicted(String),
    /// Recoverable error (HTTP 503): pre-launch allocation failure, caught panic,
    /// or non-sticky native error — does NOT poison the worker or shared CUDA context.
    Recoverable(String),
    /// Sticky CUDA context fault (`700, 709, 710, 714-719`): shared context is poisoned
    /// and the owning worker MUST quarantine (RTX) or exit fatally (Spark).
    StickyCudaFault { code: i32, detail: String },
}

fn classify_native_error(stage: &str, err: Qwen3AsrError) -> AsrRunError {
    if err.is_sticky_cuda_fault() {
        let code = err.native_status_code().unwrap_or(700);
        AsrRunError::StickyCudaFault {
            code,
            detail: format!("{stage} failed: {err}"),
        }
    } else {
        AsrRunError::Recoverable(format!("{stage} failed (non-sticky): {err}"))
    }
}

/// Lifetime-safe audio encoder abstraction so CPU unit tests exercise the exact same
/// 4-phase cancellation & split fault-classification state machine as native CUDA execution
/// while preserving `EncodedAudio<'_>` borrow checking on real CUDA owners.
pub trait AsrAudioOps {
    type Encoded<'a>
    where
        Self: 'a;

    fn encode_audio(&mut self, pcm_16k: &[f32]) -> Result<Self::Encoded<'_>, Qwen3AsrError>;
    fn encoded_token_count<'a>(encoded: &Self::Encoded<'a>) -> usize
    where
        Self: 'a;
}

/// Lifetime-safe decoder abstraction paired with [`AsrAudioOps`].
pub trait AsrDecoderOps<A: AsrAudioOps> {
    /// When `true`, forces 256-token `prefill_chunk` splitting even without a TP2 `GpuTurn`
    /// so elastic VMM `LaunchGate` acquires/drops every bounded chunk (< 15 ms).
    fn prefer_chunked_prefill(&self) -> bool {
        false
    }

    fn prefill(
        &mut self,
        token_ids: &[u32],
        encoded: &A::Encoded<'_>,
        page_table: &[i32],
        logits_out: Option<&mut [f32]>,
    ) -> Result<u32, Qwen3AsrError>;
    #[allow(clippy::too_many_arguments)]
    fn prefill_chunk(
        &mut self,
        token_ids: &[u32],
        _start_pos: usize,
        encoded: &A::Encoded<'_>,
        _audio_offset: usize,
        page_table: &[i32],
        finalize: bool,
        logits_out: Option<&mut [f32]>,
    ) -> Result<Option<u32>, Qwen3AsrError> {
        if finalize {
            self.prefill(token_ids, encoded, page_table, logits_out)
                .map(Some)
        } else {
            Ok(None)
        }
    }
    fn decode_one(
        &mut self,
        token_id: u32,
        pos: i32,
        page_table: &[i32],
        logits_out: Option<&mut [f32]>,
    ) -> Result<u32, Qwen3AsrError>;
}

impl AsrAudioOps for NativeQwen3AsrAudio {
    type Encoded<'a> = cuteafd_ffi::qwen3_asr::EncodedAudio<'a>;

    fn encode_audio(&mut self, pcm_16k: &[f32]) -> Result<Self::Encoded<'_>, Qwen3AsrError> {
        self.encode_to_device(pcm_16k)
    }

    fn encoded_token_count<'a>(encoded: &Self::Encoded<'a>) -> usize
    where
        Self: 'a,
    {
        encoded.token_count()
    }
}

impl AsrDecoderOps<NativeQwen3AsrAudio> for NativeQwen3AsrDecoder {
    fn prefill(
        &mut self,
        token_ids: &[u32],
        encoded: &cuteafd_ffi::qwen3_asr::EncodedAudio<'_>,
        page_table: &[i32],
        logits_out: Option<&mut [f32]>,
    ) -> Result<u32, Qwen3AsrError> {
        NativeQwen3AsrDecoder::prefill(
            self,
            token_ids,
            TOKEN_AUDIO_PAD,
            Some(encoded),
            page_table,
            logits_out,
        )
    }

    fn prefill_chunk(
        &mut self,
        token_ids: &[u32],
        start_pos: usize,
        encoded: &cuteafd_ffi::qwen3_asr::EncodedAudio<'_>,
        audio_offset: usize,
        page_table: &[i32],
        finalize: bool,
        logits_out: Option<&mut [f32]>,
    ) -> Result<Option<u32>, Qwen3AsrError> {
        NativeQwen3AsrDecoder::prefill_chunk(
            self,
            token_ids,
            start_pos,
            TOKEN_AUDIO_PAD,
            Some(encoded),
            audio_offset,
            page_table,
            finalize,
            logits_out,
        )
    }

    fn decode_one(
        &mut self,
        token_id: u32,
        pos: i32,
        page_table: &[i32],
        logits_out: Option<&mut [f32]>,
    ) -> Result<u32, Qwen3AsrError> {
        NativeQwen3AsrDecoder::decode_one(self, token_id, pos, page_table, logits_out)
    }
}

/// Phase-timing detail returned alongside [`TranscriptionOutput`].
#[derive(Debug, Clone)]
pub struct TranscriptionTimings {
    pub encode_ms: f64,
    pub prefill_ms: f64,
    pub decode_ms: f64,
}

fn acquire_gpu_turn<'a>(
    gpu_turn: Option<&'a crate::shared::gpu_turn::GpuTurn>,
    wait: &mut Duration,
) -> std::result::Result<Option<crate::shared::gpu_turn::MediaTurn<'a>>, AsrRunError> {
    let start = Instant::now();
    let guard = crate::shared::gpu_turn::acquire_sidecar_turn(gpu_turn)
        .map_err(|err| AsrRunError::Recoverable(format!("{err:#}")))?;
    if guard.is_some() {
        *wait += start.elapsed();
    }
    Ok(guard)
}

enum PreparedAsrUtterance {
    /// Near-silent clip: validated cleanly, short-circuited to empty text without GPU work.
    Silent(TranscriptionOutput),
    /// Valid speech clip (padded to >= 0.5 s = 8,000 samples @ 16 kHz) ready for AuT + decoder.
    Ready {
        pcm_16k: Vec<f32>,
        duration_seconds: f64,
        forced_lang: Option<String>,
        plan: AsrPromptPlan,
    },
}

fn prepare_asr_pcm_utterance(
    tokenizer: &LoadedTokenizer,
    pool_tokens: usize,
    configured_max_new_tokens: usize,
    pcm_in: &[f32],
    language: Option<&str>,
    prompt: Option<&str>,
    is_cancelled: &dyn Fn() -> bool,
) -> std::result::Result<PreparedAsrUtterance, AsrRunError> {
    if is_cancelled() {
        return Err(AsrRunError::Cancelled(CancelPhase::Queued));
    }
    let forced_lang = match language {
        Some(lang) => Some(resolve_language(lang).map_err(AsrRunError::Client)?),
        None => None,
    };
    if let Some(ctx) = prompt {
        let max_prompt_bytes = MAX_PROMPT_BYTES.min(pool_tokens.saturating_mul(8));
        if ctx.len() > max_prompt_bytes {
            return Err(AsrRunError::Client(GatewayError::invalid(format!(
                "ASR prompt ({} bytes) exceeds {max_prompt_bytes} byte limit",
                ctx.len()
            ))));
        }
    }
    if pcm_in.len() < ASR_MIN_CLIP_SAMPLES || pcm_in.len() > ASR_MAX_CLIP_SAMPLES {
        return Err(AsrRunError::Client(GatewayError::invalid(format!(
            "canonical 16 kHz PCM length {} out of {ASR_MIN_CLIP_SAMPLES}..={ASR_MAX_CLIP_SAMPLES} range",
            pcm_in.len()
        ))));
    }

    // Measure true unpadded duration and check near-silence BEFORE 0.5 s zero-padding
    // so short quiet speech clips are never diluted by trailing zeros.
    let duration_seconds = pcm_in.len() as f64 / f64::from(ASR_SAMPLE_RATE);
    let near_silent = is_near_silent_pcm(pcm_in);
    let mut pcm_16k = pcm_in.to_vec();
    pad_asr_16k_min_duration(&mut pcm_16k);
    debug_assert!(pcm_16k.len() >= ASR_MIN_PADDED_SAMPLES);

    let mel_frames = mel_frames_for_samples(pcm_16k.len());
    let expected_audio_tokens = output_tokens_for_mel_frames(mel_frames);

    let plan = build_asr_prompt_and_reserve_kv(
        tokenizer,
        expected_audio_tokens,
        prompt,
        forced_lang.as_deref(),
        pool_tokens,
        configured_max_new_tokens,
    )
    .map_err(AsrRunError::Client)?;

    if is_cancelled() {
        return Err(AsrRunError::Cancelled(CancelPhase::Queued));
    }

    if near_silent {
        return Ok(PreparedAsrUtterance::Silent(TranscriptionOutput {
            segments: Vec::new(),
            text: String::new(),
            language: forced_lang,
            duration_seconds,
            prompt_tokens: 0,
            output_tokens: 0,
            truncated: false,
            finish_reason: "stop".into(),
            compute_start_ms: None,
            compute_end_ms: None,
        }));
    }

    Ok(PreparedAsrUtterance::Ready {
        pcm_16k,
        duration_seconds,
        forced_lang,
        plan,
    })
}

#[cfg(test)]
fn prepare_asr_utterance(
    tokenizer: &LoadedTokenizer,
    pool_tokens: usize,
    configured_max_new_tokens: usize,
    req: &TranscriptionRequest,
    is_cancelled: &dyn Fn() -> bool,
) -> std::result::Result<PreparedAsrUtterance, AsrRunError> {
    if is_cancelled() {
        return Err(AsrRunError::Cancelled(CancelPhase::Queued));
    }
    let pcm_16k =
        decode_audio_to_16k_mono(&req.audio_bytes, req.format).map_err(AsrRunError::Client)?;
    prepare_asr_pcm_utterance(
        tokenizer,
        pool_tokens,
        configured_max_new_tokens,
        &pcm_16k,
        req.language.as_deref(),
        req.prompt.as_deref(),
        is_cancelled,
    )
}

fn current_epoch_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

pub const DEFAULT_PROBE_SETTLING_TIMEOUT: Duration = Duration::from_secs(10);

/// Execute one Qwen3-ASR transcription on canonical `16 kHz mono f32` PCM with explicit
/// 4-phase cancellation checks (`Queued` before encode, `PostEncode` immediately after AuT
/// encode, `PostPrefill` immediately after decoder prefill, and `MidDecode` before every
/// autoregressive decode step) plus split recoverable vs sticky CUDA fault classification.
#[allow(clippy::too_many_arguments)]
pub fn run_single_transcription_pcm<A: AsrAudioOps, D: AsrDecoderOps<A>>(
    audio: &mut A,
    decoder: &mut D,
    tokenizer: &LoadedTokenizer,
    cfg: &Qwen3AsrCheckpointConfig,
    page_table: &[i32],
    logits_buf: &mut [f32],
    rng_state: &mut u64,
    pool_tokens: usize,
    configured_max_new_tokens: usize,
    gpu_turn: Option<&crate::shared::gpu_turn::GpuTurn>,
    pcm_16k: &[f32],
    language: Option<&str>,
    prompt: Option<&str>,
    temperature: f32,
    cancelled: &AtomicBool,
    extra_cancelled: impl Fn() -> bool,
    inject_prelaunch_alloc_failure: bool,
) -> std::result::Result<(TranscriptionOutput, TranscriptionTimings), AsrRunError> {
    run_single_transcription_pcm_with_prep(
        audio,
        decoder,
        tokenizer,
        cfg,
        page_table,
        logits_buf,
        rng_state,
        pool_tokens,
        configured_max_new_tokens,
        gpu_turn,
        pcm_16k,
        language,
        prompt,
        temperature,
        cancelled,
        extra_cancelled,
        inject_prelaunch_alloc_failure,
        Duration::ZERO,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_single_transcription_pcm_with_prep<A: AsrAudioOps, D: AsrDecoderOps<A>>(
    audio: &mut A,
    decoder: &mut D,
    tokenizer: &LoadedTokenizer,
    cfg: &Qwen3AsrCheckpointConfig,
    page_table: &[i32],
    logits_buf: &mut [f32],
    rng_state: &mut u64,
    pool_tokens: usize,
    configured_max_new_tokens: usize,
    gpu_turn: Option<&crate::shared::gpu_turn::GpuTurn>,
    pcm_in: &[f32],
    language: Option<&str>,
    prompt: Option<&str>,
    temperature: f32,
    cancelled: &AtomicBool,
    extra_cancelled: impl Fn() -> bool,
    inject_prelaunch_alloc_failure: bool,
    prep: Duration,
) -> std::result::Result<(TranscriptionOutput, TranscriptionTimings), AsrRunError> {
    let is_cancelled = || cancelled.load(Ordering::Acquire) || extra_cancelled();
    if is_cancelled() {
        return Err(AsrRunError::Cancelled(CancelPhase::Queued));
    }
    if inject_prelaunch_alloc_failure {
        return Err(AsrRunError::Recoverable(
            "injected pre-launch allocation failure (zero CUDA context corruption)".into(),
        ));
    }

    let (pcm_16k, duration_seconds, forced_lang, plan) = match prepare_asr_pcm_utterance(
        tokenizer,
        pool_tokens,
        configured_max_new_tokens,
        pcm_in,
        language,
        prompt,
        &is_cancelled,
    )? {
        PreparedAsrUtterance::Silent(out) => {
            return Ok((
                out,
                TranscriptionTimings {
                    encode_ms: 0.0,
                    prefill_ms: 0.0,
                    decode_ms: 0.0,
                },
            ));
        }
        PreparedAsrUtterance::Ready {
            pcm_16k,
            duration_seconds,
            forced_lang,
            plan,
        } => (pcm_16k, duration_seconds, forced_lang, plan),
    };

    let run_result = catch_unwind(AssertUnwindSafe(|| {
        let sample_temp = temperature > 0.0;
        let (mut stages, first_tok) = AsrStages::prefill(
            audio, decoder, &pcm_16k, &plan, page_table, sample_temp.then_some(&mut *logits_buf),
            gpu_turn, &is_cancelled,
        )?;
        let mut turn_wait = stages.turn_wait;
        let mut next_tok = if sample_temp {
            sample_logits_temperature(logits_buf, temperature, rng_state)
        } else {
            first_tok
        };

        let mut generated = Vec::with_capacity(plan.effective_max_new_tokens.min(512));
        let mut hit_eos = false;
        let mut pos = plan.token_ids.len() as i32;
        let t_dec = Instant::now();
        let prior_wait = turn_wait;
        let mut decode_bursts = 0usize;
        let mut decode_burst_max = Duration::ZERO;

        // On 2-GPU TP2 (`gpu_turn.is_some()`), cap each decode turn to at most 8 tokens
        // AND hand back `GpuTurn` once a burst reaches 25 ms wall time (pure ready-worker
        // handover, zero throttling). Measured on 2x RTX PRO 6000:
        // - `LFM3-1.7B-NVFP4` (TP2 heads + decode graphs):
        //   * 15 s (~214 prompt tokens): 8-token burst = 23.2 ms max (21.1 ms mean)
        //   * 60 s (~798 prompt tokens): 31.1 ms max burst (27.1 ms mean), primary max gap 63.6 ms (vs 112.2 ms uncapped)
        //   * 300 s (~3,918 prompt tokens): 50.0 ms max burst (30.6 ms mean), during-audio primary tok/s 18.59 vs 5.88 uncapped (whole-run 33.03 vs 21.68)
        // - `GLM-5.3-Flash-EXL3-K4-MC` (`serve-glmf` custom scheduler loop, 2 concurrent requests + 60 s):
        //   * 42 decode bursts (31.29 ms max, 27.37 ms mean), 1:1 turn alternation (47 ASR turns / 48 primary steps),
        //     primary during-ASR p50 41.0 ms (14.0 ms primary + 27.4 ms burst), max gap 90.2 ms, byte-identical output on both requests.
        const DECODE_TURN_BURST: usize = 8;
        const DECODE_TURN_TARGET_MS: f64 = 25.0;
        while generated.len() < plan.effective_max_new_tokens {
            // Phase 4 cancel check: BEFORE EVERY autoregressive decode step!
            if is_cancelled() {
                return Err(AsrRunError::Cancelled(CancelPhase::MidDecode));
            }
            if cfg.eos_token_ids.contains(&next_tok) {
                hit_eos = true;
                break;
            }
            generated.push(next_tok);
            if generated.len() >= plan.effective_max_new_tokens {
                break;
            }
            let _turn = acquire_gpu_turn(gpu_turn, &mut turn_wait)?;
            let burst_started = Instant::now();
            let mut burst_steps = 0usize;
            loop {
                if is_cancelled() {
                    return Err(AsrRunError::Cancelled(CancelPhase::MidDecode));
                }
                let step_tok = decoder
                    .decode_one(next_tok, pos, page_table, sample_temp.then_some(logits_buf))
                    .map_err(|e| classify_native_error("decoder step", e))?;
                pos += 1;
                next_tok = if sample_temp {
                    sample_logits_temperature(logits_buf, temperature, rng_state)
                } else {
                    step_tok
                };
                burst_steps += 1;
                if cfg.eos_token_ids.contains(&next_tok) {
                    hit_eos = true;
                    break;
                }
                if gpu_turn.is_none()
                    || burst_steps >= DECODE_TURN_BURST
                    || burst_started.elapsed().as_secs_f64() * 1000.0 >= DECODE_TURN_TARGET_MS
                {
                    break;
                }
                generated.push(next_tok);
                if generated.len() >= plan.effective_max_new_tokens {
                    break;
                }
            }
            decode_bursts += 1;
            decode_burst_max = decode_burst_max.max(burst_started.elapsed());
            if hit_eos || generated.len() >= plan.effective_max_new_tokens {
                break;
            }
        }
        let decode = t_dec.elapsed().saturating_sub(turn_wait - prior_wait);
        stages.turn_wait = turn_wait;
        stages.finish(
            tokenizer, &plan, forced_lang, duration_seconds, &generated, hit_eos, pos,
            gpu_turn.is_some(), prep, decode, decode_bursts, decode_burst_max,
        )
    }));

    match run_result {
        Ok(res) => res,
        Err(panic_payload) => {
            let msg = panic_payload
                .downcast_ref::<&str>()
                .map(|s| (*s).to_owned())
                .or_else(|| panic_payload.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "unknown panic".into());
            Err(AsrRunError::Recoverable(format!(
                "isolated ASR compute panic (worker healthy): {msg}"
            )))
        }
    }
}

struct AsrStages {
    compute_start_ms: u64,
    encoder: Duration,
    prefill: Duration,
    prefill_chunks: usize,
    prefill_chunk_max: Duration,
    turn_wait: Duration,
}

impl AsrStages {
    #[allow(clippy::too_many_arguments)]
    fn prefill<A: AsrAudioOps, D: AsrDecoderOps<A>>(
        audio: &mut A,
        decoder: &mut D,
        pcm_16k: &[f32],
        plan: &AsrPromptPlan,
        page_table: &[i32],
        mut logits_buf: Option<&mut [f32]>,
        gpu_turn: Option<&crate::shared::gpu_turn::GpuTurn>,
        is_cancelled: &dyn Fn() -> bool,
    ) -> Result<(Self, u32), AsrRunError> {
        let mut turn_wait = Duration::ZERO;
        let (encoded, compute_start_ms, encoder) = {
            let _turn = acquire_gpu_turn(gpu_turn, &mut turn_wait)?;
            if is_cancelled() {
                return Err(AsrRunError::Cancelled(CancelPhase::Queued));
            }
            let compute_start_ms = current_epoch_ms();
            let t_enc = Instant::now();
            let encoded = audio
                .encode_audio(pcm_16k)
                .map_err(|e| classify_native_error("AuT encode", e))?;
            (encoded, compute_start_ms, t_enc.elapsed())
        };
        let actual_audio_tokens = A::encoded_token_count(&encoded);
        if actual_audio_tokens != plan.audio_tokens {
            return Err(AsrRunError::Recoverable(format!(
                "AuT token count mismatch: expected {}, got {actual_audio_tokens}",
                plan.audio_tokens
            )));
        }

        // Phase 2 cancel check: IMMEDIATELY after AuT encode before decoder prefill!
        if is_cancelled() {
            return Err(AsrRunError::Cancelled(CancelPhase::PostEncode));
        }

        // On 2-GPU TP2 (`gpu_turn.is_some()`), split long prompt prefills into bounded
        // 256-token chunks, releasing/re-acquiring `GpuTurn` and checking cancellation
        // between chunks (pure ready-worker handover, zero throttling). Measured on
        // 2x RTX PRO 6000:
        // - `LFM3-1.7B-NVFP4` (TP2 heads + decode graphs): 300 s audio (3,918 prompt
        //   tokens) drops from 387.4 ms single-turn prefill to 16 chunks (48.7 ms max),
        //   raising during-300s-audio primary throughput from 5.88 to 18.59 tok/s
        //   (whole-run 21.68 -> 33.03 tok/s); 60 s (798 tokens) drops from 29.8 ms to
        //   4 chunks (10.0 ms max).
        // - `GLM-5.3-Flash-EXL3-K4-MC` (`serve-glmf` custom scheduler loop, 2 concurrent
        //   requests + 60 s real speech): 4 chunks (13.07 ms max, 37.25 ms total).
        // On 1-GPU / Spark (`gpu_turn.is_none()`), run `prefill()` in one call with zero extra turns.
        const PREFILL_TURN_CHUNK_TOKENS: usize = 256;
        let mut prefill_chunks = 0usize;
        let mut prefill_chunk_max = Duration::ZERO;
        let mut prefill = Duration::ZERO;
        let first_tok = if (gpu_turn.is_some() || decoder.prefer_chunked_prefill())
            && plan.token_ids.len() > PREFILL_TURN_CHUNK_TOKENS
        {
                let mut audio_offset = 0usize;
                let mut last_tok = 0u32;
                let total_len = plan.token_ids.len();
                let mut start_pos = 0usize;
                while start_pos < total_len {
                    if is_cancelled() {
                        return Err(AsrRunError::Cancelled(CancelPhase::PostEncode));
                    }
                    let end_pos = (start_pos + PREFILL_TURN_CHUNK_TOKENS).min(total_len);
                    let chunk = &plan.token_ids[start_pos..end_pos];
                    let finalize = end_pos == total_len;
                    let _turn = acquire_gpu_turn(gpu_turn, &mut turn_wait)?;
                    if is_cancelled() {
                        return Err(AsrRunError::Cancelled(CancelPhase::PostEncode));
                    }
                    let t_chunk = Instant::now();
                    let maybe_tok = decoder
                        .prefill_chunk(
                            chunk,
                            start_pos,
                            &encoded,
                            audio_offset,
                            page_table,
                            finalize,
                            if finalize { logits_buf.as_deref_mut() } else { None },
                        )
                        .map_err(|e| {
                            classify_native_error(
                                &format!("decoder prefill chunk @{start_pos}..{end_pos}"),
                                e,
                            )
                        })?;
                    let chunk_dur = t_chunk.elapsed();
                    prefill_chunks += 1;
                    prefill += chunk_dur;
                    prefill_chunk_max = prefill_chunk_max.max(chunk_dur);
                    audio_offset += chunk.iter().filter(|&&id| id == TOKEN_AUDIO_PAD).count();
                    if let Some(tok) = maybe_tok {
                        last_tok = tok;
                    }
                    start_pos = end_pos;
                }
                debug_assert_eq!(audio_offset, plan.audio_tokens);
                last_tok
            } else {
                let _turn = acquire_gpu_turn(gpu_turn, &mut turn_wait)?;
                if is_cancelled() {
                    return Err(AsrRunError::Cancelled(CancelPhase::PostEncode));
                }
                let t_pre = Instant::now();
                let tok = decoder
                    .prefill(
                        &plan.token_ids,
                        &encoded,
                        page_table,
                        logits_buf,
                    )
                    .map_err(|e| classify_native_error("decoder prefill", e))?;
                let dur = t_pre.elapsed();
                prefill_chunks = 1;
                prefill = dur;
                prefill_chunk_max = dur;
                tok
            };
        drop(encoded);

        // Phase 3 cancel check: IMMEDIATELY after decoder prefill before decode step 0!
        if is_cancelled() {
            return Err(AsrRunError::Cancelled(CancelPhase::PostPrefill));
        }

        Ok((Self { compute_start_ms, encoder, prefill, prefill_chunks, prefill_chunk_max, turn_wait }, first_tok))
    }

    #[allow(clippy::too_many_arguments)]
    fn finish(
        self,
        tokenizer: &LoadedTokenizer,
        plan: &AsrPromptPlan,
        forced_lang: Option<String>,
        duration_seconds: f64,
        generated: &[u32],
        hit_eos: bool,
        pos: i32,
        tp2_gpu_turn: bool,
        prep: Duration,
        decode: Duration,
        decode_bursts: usize,
        decode_burst_max: Duration,
    ) -> Result<(TranscriptionOutput, TranscriptionTimings), AsrRunError> {
        let Self { compute_start_ms, encoder, prefill, prefill_chunks, prefill_chunk_max, turn_wait } = self;
        let encode_ms = encoder.as_secs_f64() * 1000.0;
        let prefill_ms = prefill.as_secs_f64() * 1000.0;
        let decode_ms = decode.as_secs_f64() * 1000.0;
        let compute_end_ms = current_epoch_ms().max(compute_start_ms);

        let truncated = !hit_eos && generated.len() >= plan.effective_max_new_tokens;
        let raw_text = tokenizer
            .decode_ids(generated, false)
            .map_err(|e| AsrRunError::Recoverable(format!("token decode failed: {e}")))?
            .text;
        let (detected_lang, text) = parse_asr_output(&raw_text, forced_lang.as_deref());

        // Worker wall times, including existing native drains and host sampling.
        // Exclude GpuTurn contention from each stage. No per-token timers or extra sync.
        tracing::info!(
            audio_ms = duration_seconds * 1000.0,
            audio_tokens = plan.audio_tokens,
            prompt_tokens = plan.token_ids.len(),
            output_tokens = generated.len(),
            decode_steps = pos as usize - plan.token_ids.len(),
            truncated,
            tp2_gpu_turn,
            audio_prep_us = prep.as_micros() as u64,
            encoder_us = encoder.as_micros() as u64,
            decoder_prefill_us = prefill.as_micros() as u64,
            prefill_chunks,
            prefill_chunk_max_us = prefill_chunk_max.as_micros() as u64,
            decoder_loop_us = decode.as_micros() as u64,
            decode_bursts,
            decode_burst_max_us = decode_burst_max.as_micros() as u64,
            gpu_turn_wait_us = turn_wait.as_micros() as u64,
            "Qwen3-ASR transcription stage wall times"
        );

        Ok((
            TranscriptionOutput {
                segments: Vec::new(),
                text,
                language: detected_lang,
                duration_seconds,
                prompt_tokens: plan.token_ids.len() as u64,
                output_tokens: generated.len() as u64,
                truncated,
                finish_reason: if truncated { "length" } else { "stop" }.into(),
                compute_start_ms: Some(compute_start_ms),
                compute_end_ms: Some(compute_end_ms),
            },
            TranscriptionTimings {
                encode_ms,
                prefill_ms,
                decode_ms,
            },
        ))
    }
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
    (pcm_16k, prep): (Vec<f32>, Duration),
    cancelled: &AtomicBool,
    partial: &AsrUsage,
    extra_cancelled: impl Fn() -> bool,
    inject_prelaunch_alloc_failure: bool,
) -> std::result::Result<TranscriptionOutput, AsrRunError> {
    if cancelled.load(Ordering::Acquire) || extra_cancelled() {
        return Err(AsrRunError::Cancelled(CancelPhase::Queued));
    }
    let mut pending = PendingTranscript { samples: 0, outputs: Vec::new(), partial };
    for (index, chunk) in asr_chunks(&pcm_16k).enumerate() {
        let (out, _timings) = run_single_transcription_pcm_with_prep(
            audio_rt,
            dec_rt,
            tokenizer,
            cfg,
            page_table,
            logits_buf,
            rng_state,
            pool_tokens,
            configured_max_new_tokens,
            gpu_turn,
            chunk,
            req.language.as_deref(),
            req.prompt.as_deref(),
            req.temperature,
            cancelled,
            &extra_cancelled,
            inject_prelaunch_alloc_failure,
            if index == 0 { prep } else { Duration::ZERO },
        )?;
        req.stream.publish_chunk(&out.text);
        pending.push(chunk.len(), out);
    }
    Ok(pending.finish())
}

// ============================================================================
// Spark Worker Hosting (`expertd-native` single primary CUDA context + CAFDSC03)
// ============================================================================

/// Configuration for hosting `Qwen3-ASR-0.6B` inside `expertd-native` on a GB10 Spark.
#[derive(Debug, Clone)]
pub struct SparkAsrWorkerSpec {
    pub snapshot: PathBuf,
    pub model_id: String,
    pub pool_tokens: u32,
    pub max_new_tokens: usize,
}

#[derive(Debug, Clone)]
pub struct SparkTtsWorkerSpec {
    pub snapshot: PathBuf,
    pub model_id: String,
    pub revision: Option<String>,
    pub default_voice: String,
}

/// Live Spark-hosted TTS runtime handle implemented by `cuteafd-sidecar-tts` and registered
/// from the daemon binary crate (mirroring `vision::worker::register_v41_vision_worker` so
/// `cuteafd-daemon-shared` stays free of circular crate dependencies).
pub trait SparkTtsRuntime: Send + Sync + 'static {
    fn ledger(&self) -> SidecarLedgerReport;
    fn model_metadata(&self) -> SidecarModelMetadata;
    fn synthesize(
        &self,
        req: SidecarTtsRequest,
        cancelled: Arc<AtomicBool>,
        emit: &mut dyn FnMut(SidecarTtsStreamChunk) -> bool,
    ) -> std::result::Result<SidecarTtsDoneResponse, SidecarTtsExecutionError>;
    fn shutdown(&self);
}

pub type SparkTtsWorkerStarter = fn(
    &SparkTtsWorkerSpec,
    PathBuf,
    u64,
    usize,
    WorkerFatalWake,
) -> Result<Arc<dyn SparkTtsRuntime>>;

static SPARK_TTS_STARTER: std::sync::OnceLock<SparkTtsWorkerStarter> = std::sync::OnceLock::new();

/// Register the `Qwen3-TTS-0.6B` Spark worker starter from the daemon binary crate.
pub fn register_spark_tts_worker(starter: SparkTtsWorkerStarter) {
    let _ = SPARK_TTS_STARTER.set(starter);
}

/// Complete Spark-sidecar configuration passed to `expertd-native` (shared expert rank OR
/// `--sidecar-only` rank). Supports ASR-only, TTS-only, or co-hosted ASR + TTS on one
/// multiplexed `CAFDSC03` listener.
#[derive(Debug, Clone)]
pub struct SparkSidecarWorkerConfig {
    pub listen: String,
    pub auth_file: PathBuf,
    pub plan_hash: [u8; 32],
    pub rank: usize,
    pub world: usize,
    pub sidecar_only: bool,
    pub asr: Option<SparkAsrWorkerSpec>,
    pub tts: Option<SparkTtsWorkerSpec>,
}

struct SparkAsrWorkItem {
    meta: SidecarAsrRequestMeta,
    pcm_16k: Vec<f32>,
    cancelled: Arc<AtomicBool>,
    reply: std::sync::mpsc::SyncSender<std::result::Result<SidecarAsrResponse, SidecarAsrExecutionError>>,
}

struct SparkSidecarRpcService {
    plan_hash_hex: String,
    rank: usize,
    world: usize,
    sidecar_only: bool,
    asr_tx: Option<std::sync::mpsc::SyncSender<SparkAsrWorkItem>>,
    tts: Option<Arc<dyn SparkTtsRuntime>>,
    capabilities: Vec<String>,
    probe_state: Arc<Mutex<SidecarProbeResponse>>,
    /// Gate `CAFDSC03` `PROBE` until `RunningSparkSidecars::update_preweight_sample` installs
    /// the settled post-`release_sync_h2d_staging()` UMA sample (prevents serving a stale
    /// pre-load sample with zero consumption during startup).
    probe_settled: Arc<AtomicBool>,
    fatal_wake: WorkerFatalWake,
}

impl SidecarRpcHandler for SparkSidecarRpcService {
    fn probe(&self) -> Result<SidecarProbeResponse> {
        ensure!(
            self.probe_settled.load(Ordering::Acquire),
            "spark{} sidecar preweight sample settling; retry PROBE",
            self.rank
        );
        let mut snap = self
            .probe_state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        snap.process_rss_bytes = current_process_rss_bytes();
        Ok(snap)
    }

    fn health(&self) -> SidecarHealthResponse {
        let reason = self.fatal_wake.reason();
        let (models, sidecar_ledgers) = {
            let guard = self.probe_state.lock().unwrap_or_else(|e| e.into_inner());
            (guard.models.clone(), guard.sidecar_ledgers.clone())
        };
        SidecarHealthResponse {
            ok: reason.is_none(),
            plan_hash: self.plan_hash_hex.clone(),
            rank: self.rank,
            sidecar_only: self.sidecar_only,
            active_asr_requests: 0,
            queued_asr_bytes: 0,
            asr_byte_cap: ASR_BYTE_SEMAPHORE_CAP,
            active_tts_requests: 0,
            queued_tts_requests: 0,
            tts_inflight_cap: TTS_MAX_INFLIGHT_REQUESTS,
            cancel_metrics: SidecarCancelMetricsSnapshot::default(),
            tts_cancel_metrics: None,
            capabilities: self.capabilities.clone(),
            models,
            sidecar_ledgers,
            reason,
        }
    }

    fn transcribe_pcm(
        &self,
        meta: SidecarAsrRequestMeta,
        pcm_16k: Vec<f32>,
        cancelled: Arc<AtomicBool>,
    ) -> std::result::Result<SidecarAsrResponse, SidecarAsrExecutionError> {
        if let Some(reason) = self.fatal_wake.reason() {
            return Err(SidecarAsrExecutionError::FatalCuda {
                code: 700,
                message: reason,
            });
        }
        let Some(asr_tx) = &self.asr_tx else {
            return Err(SidecarAsrExecutionError::BadRequest(
                "qwen3-asr is not hosted on this Spark sidecar worker".into(),
            ));
        };
        let (reply_tx, reply_rx) = std::sync::mpsc::sync_channel(1);
        asr_tx
            .send(SparkAsrWorkItem {
                meta,
                pcm_16k,
                cancelled,
                reply: reply_tx,
            })
            .map_err(|_| {
                SidecarAsrExecutionError::Recoverable("Spark ASR compute thread stopped".into())
            })?;
        reply_rx.recv().map_err(|_| {
            if let Some(reason) = self.fatal_wake.reason() {
                SidecarAsrExecutionError::FatalCuda {
                    code: 700,
                    message: reason,
                }
            } else {
                SidecarAsrExecutionError::Recoverable(
                    "Spark ASR compute thread dropped request".into(),
                )
            }
        })?
    }

    fn synthesize_tts(
        &self,
        req: SidecarTtsRequest,
        cancelled: Arc<AtomicBool>,
        emit: &mut dyn FnMut(SidecarTtsStreamChunk) -> bool,
    ) -> std::result::Result<SidecarTtsDoneResponse, SidecarTtsExecutionError> {
        if let Some(reason) = self.fatal_wake.reason() {
            return Err(SidecarTtsExecutionError::FatalCuda {
                code: 700,
                message: reason,
            });
        }
        let Some(tts) = &self.tts else {
            return Err(SidecarTtsExecutionError::BadRequest {
                param: Some("model".into()),
                message: "qwen3-tts is not hosted on this Spark sidecar worker".into(),
            });
        };
        tts.synthesize(req, cancelled, emit)
    }

    fn on_fatal_cuda(&self, code: i32, message: &str) {
        let attribution = format!(
            "fatal sticky CUDA fault in Spark sidecar on spark{}: code {code}: {message}",
            self.rank
        );
        tracing::error!("{attribution}");
        self.fatal_wake.notify_fatal(attribution);
    }
}

/// Live handle keeping Spark-hosted sidecar GPU allocations and the `CAFDSC03` RPC server alive
/// inside `expertd-native`.
pub struct RunningSparkSidecars {
    server: Option<SidecarRpcServer>,
    probe_state: Arc<Mutex<SidecarProbeResponse>>,
    probe_settled: Arc<AtomicBool>,
    reserved_bytes: u64,
    asr_tx: Option<std::sync::mpsc::SyncSender<SparkAsrWorkItem>>,
    asr_worker_thread: Option<std::thread::JoinHandle<()>>,
    tts_runtime: Option<Arc<dyn SparkTtsRuntime>>,
}

impl Drop for RunningSparkSidecars {
    fn drop(&mut self) {
        // Stop accepting RPCs and drain in-flight RPC tasks first.
        drop(self.server.take());
        // Shut down TTS worker cleanly.
        if let Some(tts) = self.tts_runtime.take() {
            tts.shutdown();
        }
        // Drop ASR sender to exit ASR compute thread and join cleanly.
        drop(self.asr_tx.take());
        if let Some(handle) = self.asr_worker_thread.take() {
            let _ = handle.join();
        }
    }
}

impl RunningSparkSidecars {
    pub fn address(&self) -> SocketAddr {
        self.server
            .as_ref()
            .expect("SidecarRpcServer live while RunningSparkSidecars is live")
            .address()
    }

    pub fn reserved_bytes(&self) -> u64 {
        self.reserved_bytes
    }

    /// Install the settled `PreweightMemorySample` (after `release_sync_h2d_staging()` settles
    /// post-media/post-sidecar UMA headroom) and open `CAFDSC03` `PROBE` readiness.
    pub fn update_preweight_sample(&self, sample: PreweightMemorySample) {
        let mut guard = self.probe_state.lock().unwrap_or_else(|e| e.into_inner());
        guard.preweight = sample;
        guard.process_rss_bytes = current_process_rss_bytes();
        drop(guard);
        self.probe_settled.store(true, Ordering::Release);
    }

    pub fn probe_snapshot(&self) -> SidecarProbeResponse {
        let mut snap = self
            .probe_state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        snap.process_rss_bytes = current_process_rss_bytes();
        snap
    }
}

/// Start Spark-hosted sidecars (ASR-only, TTS-only, or co-hosted ASR + TTS) inside
/// `expertd-native` on the **same primary CUDA context** (device 0), right after
/// `start_encoders()` and BEFORE `release_sync_h2d_staging()` and `borrow_carveout()`.
/// Drops host weight staging buffers immediately after GPU upload (RFC §2.2).
#[allow(clippy::too_many_arguments)]
pub fn start_spark_sidecars(
    config: &SparkSidecarWorkerConfig,
    native_lib_path: PathBuf,
    device_budget: u64,
    initial_preweight: PreweightMemorySample,
    fatal_wake: WorkerFatalWake,
) -> Result<RunningSparkSidecars> {
    ensure!(
        config.asr.is_some() || config.tts.is_some(),
        "SparkSidecarWorkerConfig requires at least one enabled sidecar (asr or tts)"
    );
    let secret = SidecarAuthSecret::load_from_file(&config.auth_file)?;
    let listen_addr: SocketAddr = config
        .listen
        .parse()
        .with_context(|| format!("parsing --sidecar-listen {:?}", config.listen))?;
    let plan_hash_hex = encode_hex_32(&config.plan_hash);

    let mut remaining_budget = device_budget;
    let mut reserved_bytes = 0u64;
    let mut sidecar_ledgers = Vec::new();
    let mut models = Vec::new();
    let mut capabilities = Vec::new();

    // --- 1. Boot Spark-hosted Qwen3-ASR if configured ---
    let mut asr_tx_opt: Option<std::sync::mpsc::SyncSender<SparkAsrWorkItem>> = None;
    let mut asr_worker_thread: Option<std::thread::JoinHandle<()>> = None;
    if let Some(asr_spec) = config.asr.clone() {
        let cfg = load_checkpoint_config(&asr_spec.snapshot)?;
        let tokenizer = Arc::new(
            LoadedTokenizer::from_snapshot(&asr_spec.snapshot).with_context(|| {
                format!(
                    "loading Spark Qwen3-ASR tokenizer from {}",
                    asr_spec.snapshot.display()
                )
            })?,
        );
        let (work_tx, work_rx) = std::sync::mpsc::sync_channel::<SparkAsrWorkItem>(4);
        let (ready_tx, ready_rx) =
            std::sync::mpsc::sync_channel::<Result<(SidecarLedgerReport, bool)>>(1);

        let worker_rank = config.rank;
        let worker_fatal = fatal_wake.clone();
        let boot_asr = asr_spec.clone();
        let lib_for_asr = native_lib_path.clone();
        let asr_budget = remaining_budget;
        let handle = std::thread::Builder::new()
            .name(format!("spark{worker_rank}-asr-sidecar"))
            .spawn(move || {
                let boot = (|| -> Result<(NativeQwen3AsrAudio, NativeQwen3AsrDecoder, SidecarLedgerReport, bool)> {
                    let packed =
                        load_and_pack_weights(&boot_asr.snapshot, &cfg, boot_asr.pool_tokens)?;
                    // SAFETY: `NativeLibrary` handle is kept alive via runtime owners on device 0.
                    let library = unsafe { NativeLibrary::load(&lib_for_asr)? };
                    library.cuda_set_device(0)?;
                    let gpu = library.cuda_device_info(0)?;
                    validate_asr_cuda_device(
                        gpu.cuda_available,
                        gpu.integrated,
                        gpu.compute_capability_major,
                        gpu.compute_capability_minor,
                        true,
                        0,
                    )?;

                    let audio_req = NativeQwen3AsrAudio::required(&lib_for_asr, &packed.audio_spec)?;
                    let dec_req =
                        NativeQwen3AsrDecoder::required(&lib_for_asr, &packed.decoder_spec)?;
                    let total_needed = audio_req.total_bytes()?.saturating_add(dec_req.total_bytes()?);
                    ensure!(
                        total_needed <= asr_budget,
                        "spark{worker_rank} Qwen3-ASR sidecar native ledger ({total_needed} B) exceeds device budget ({asr_budget} B)"
                    );
                    let (free_bytes, _) = library.cuda_allocatable_memory_info()?;
                    ensure!(
                        (free_bytes as u64) >= total_needed,
                        "spark{worker_rank} insufficient allocatable memory for Qwen3-ASR: need {total_needed} B, free {free_bytes} B"
                    );

                    let _ledger_owner = cuteafd_ffi::memory_ledger::owner("sidecar/qwen3-asr");
                    let mut audio_rt = NativeQwen3AsrAudio::load(
                        &lib_for_asr,
                        &packed.audio_spec,
                        0,
                        audio_req.total_bytes()?,
                        &packed.audio_weights,
                        MediaTags::new("sidecar/qwen3-asr"),
                    )?;
                    let tied_lm_head = packed.tied_lm_head;
                    let mut dec_rt = NativeQwen3AsrDecoder::load(
                        &lib_for_asr,
                        &packed.decoder_spec,
                        0,
                        dec_req.total_bytes()?,
                        &packed.decoder_weights,
                    )?;
                    // Drop ~1.5 GiB packed host staging buffers immediately after GPU upload (RFC §2.2).
                    drop(packed);

                    let num_pages = (boot_asr.pool_tokens as usize) / QWEN3_ASR_DEC_PAGE_SIZE;
                    let warmup_page_table: Vec<i32> = (0..num_pages as i32).collect();

                    {
                        let warmup_pcm = vec![0.0f32; ASR_SAMPLE_RATE as usize];
                        let warmup_audio_tokens =
                            output_tokens_for_mel_frames(mel_frames_for_samples(warmup_pcm.len()));
                        let warmup_plan = build_asr_prompt_and_reserve_kv(
                            &tokenizer,
                            warmup_audio_tokens,
                            None,
                            None,
                            boot_asr.pool_tokens as usize,
                            1,
                        )
                        .map_err(|e| anyhow::anyhow!("Spark ASR warm-up prompt build failed: {e}"))?;
                        let encoded_warmup = audio_rt
                            .encode_to_device(&warmup_pcm)
                            .context("Spark ASR startup warm-up AuT encode failed")?;
                        let warmup_tok0 = dec_rt
                            .prefill(
                                &warmup_plan.token_ids,
                                TOKEN_AUDIO_PAD,
                                Some(&encoded_warmup),
                                &warmup_page_table,
                                None,
                            )
                            .context("Spark ASR startup warm-up decoder prefill failed")?;
                        drop(encoded_warmup);
                        let _warmup_tok1 = dec_rt
                            .decode_one(
                                warmup_tok0,
                                warmup_plan.token_ids.len() as i32,
                                &warmup_page_table,
                                None,
                            )
                            .context("Spark ASR startup warm-up decoder step failed")?;
                    }

                    let audio_ledger = audio_rt.ledger()?;
                    let dec_ledger = dec_rt.ledger()?;
                    let report = SidecarLedgerReport {
                        sidecar: "qwen3-asr".into(),
                        device: 0,
                        weights_bytes: audio_ledger.weights.saturating_add(dec_ledger.weights),
                        kv_bytes: dec_ledger.kv,
                        workspace_bytes: audio_ledger
                            .workspace_total
                            .saturating_add(dec_ledger.workspace_total),
                        graphs_bytes: 0,
                        other_bytes: 0,
                        pool_tokens: u64::from(boot_asr.pool_tokens),
                        served_context: boot_asr.pool_tokens as usize,
                        rpc_buffer_cap_bytes: ASR_BYTE_SEMAPHORE_CAP as u64,
                    };
                    Ok((audio_rt, dec_rt, report, tied_lm_head))
                })();

                let (mut audio_rt, mut dec_rt) = match boot {
                    Ok((audio_rt, dec_rt, report, tied)) => {
                        let _ = ready_tx.send(Ok((report, tied)));
                        (audio_rt, dec_rt)
                    }
                    Err(err) => {
                        let _ = ready_tx.send(Err(err));
                        return;
                    }
                };

                let num_pages = (boot_asr.pool_tokens as usize) / QWEN3_ASR_DEC_PAGE_SIZE;
                let page_table: Vec<i32> = (0..num_pages as i32).collect();
                let mut logits_buf = vec![0.0f32; QWEN3_ASR_DEC_VOCAB];
                let mut rng_state: u64 = 0x517c_c1b7_2722_0a95;

                while let Ok(item) = work_rx.recv() {
                    let max_new = item
                        .meta
                        .max_new_tokens
                        .unwrap_or(boot_asr.max_new_tokens)
                        .clamp(1, MAX_ALLOWED_NEW_TOKENS);
                    let res = run_single_transcription_pcm(
                        &mut audio_rt,
                        &mut dec_rt,
                        &tokenizer,
                        &cfg,
                        &page_table,
                        &mut logits_buf,
                        &mut rng_state,
                        boot_asr.pool_tokens as usize,
                        max_new,
                        None,
                        &item.pcm_16k,
                        item.meta.language.as_deref(),
                        item.meta.prompt.as_deref(),
                        item.meta.temperature,
                        &item.cancelled,
                        || false,
                        item.meta.inject_prelaunch_alloc_failure,
                    );
                    match res {
                        Ok((out, timings)) => {
                            let _ = item.reply.send(Ok(SidecarAsrResponse {
                                text: out.text,
                                language: out.language,
                                duration_seconds: out.duration_seconds,
                                prompt_tokens: out.prompt_tokens,
                                output_tokens: out.output_tokens,
                                truncated: out.truncated,
                                finish_reason: out.finish_reason,
                                encode_ms: timings.encode_ms,
                                prefill_ms: timings.prefill_ms,
                                decode_ms: timings.decode_ms,
                                compute_start_epoch_ms: out.compute_start_ms,
                                compute_end_epoch_ms: out.compute_end_ms,
                            }));
                        }
                        Err(AsrRunError::Client(err)) => {
                            let _ = item
                                .reply
                                .send(Err(SidecarAsrExecutionError::BadRequest(err.message)));
                        }
                        Err(AsrRunError::Cancelled(phase)) => {
                            let _ = item
                                .reply
                                .send(Err(SidecarAsrExecutionError::Cancelled(phase)));
                        }
                        Err(AsrRunError::Busy(msg)
                            | AsrRunError::Evicted(msg)
                            | AsrRunError::Recoverable(msg)) => {
                            let _ = item
                                .reply
                                .send(Err(SidecarAsrExecutionError::Recoverable(msg)));
                        }
                        Err(AsrRunError::StickyCudaFault { code, detail }) => {
                            let attribution = format!(
                                "fatal sticky CUDA fault in sidecar/qwen3-asr on spark{worker_rank}: code {code}: {detail}"
                            );
                            tracing::error!("{attribution}");
                            worker_fatal.notify_fatal(attribution.clone());
                            let _ = item.reply.send(Err(SidecarAsrExecutionError::FatalCuda {
                                code,
                                message: attribution,
                            }));
                            break;
                        }
                    }
                }
            })
            .context("spawning Spark Qwen3-ASR compute thread")?;

        let (ledger_report, tied_weights) = ready_rx
            .recv()
            .context("Spark Qwen3-ASR compute thread exited before readiness")??;
        ensure!(
            ledger_report.other_bytes == 0,
            "spark{} Qwen3-ASR ledger carries forbidden nonzero other_bytes ({})",
            config.rank,
            ledger_report.other_bytes
        );
        let asr_reserved = ledger_report.total_bytes();
        remaining_budget = remaining_budget
            .checked_sub(asr_reserved)
            .context("Spark Qwen3-ASR reservation exceeded device budget")?;
        reserved_bytes = reserved_bytes
            .checked_add(asr_reserved)
            .context("Spark sidecar reserved bytes overflow")?;
        sidecar_ledgers.push(ledger_report);
        let asr_revision = asr_spec
            .snapshot
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|s| {
                (40..=64).contains(&s.len())
                    && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
            })
            .map(str::to_owned);
        models.push(SidecarModelMetadata {
            kind: "qwen3-asr".into(),
            model_id: asr_spec.model_id.clone(),
            revision: asr_revision,
            pool_tokens: u64::from(asr_spec.pool_tokens),
            max_new_tokens: asr_spec.max_new_tokens,
            tied_weights,
            ..Default::default()
        });
        capabilities.push("qwen3-asr".into());
        asr_tx_opt = Some(work_tx);
        asr_worker_thread = Some(handle);
    }

    // --- 2. Boot Spark-hosted Qwen3-TTS if configured ---
    let mut tts_runtime: Option<Arc<dyn SparkTtsRuntime>> = None;
    if let Some(tts_spec) = config.tts.as_ref() {
        let starter = SPARK_TTS_STARTER.get().copied().context(
            "Spark Qwen3-TTS worker starter was not registered in this binary (expected cuteafd-daemon)",
        )?;
        let tts = starter(
            tts_spec,
            native_lib_path.clone(),
            remaining_budget,
            config.rank,
            fatal_wake.clone(),
        )?;
        let ledger_report = tts.ledger();
        ensure!(
            ledger_report.other_bytes == 0,
            "spark{} Qwen3-TTS ledger carries forbidden nonzero other_bytes ({})",
            config.rank,
            ledger_report.other_bytes
        );
        let tts_reserved = ledger_report.total_bytes();
        remaining_budget = remaining_budget
            .checked_sub(tts_reserved)
            .context("Spark Qwen3-TTS reservation exceeded remaining device budget")?;
        let _ = remaining_budget;
        reserved_bytes = reserved_bytes
            .checked_add(tts_reserved)
            .context("Spark sidecar reserved bytes overflow")?;
        sidecar_ledgers.push(ledger_report);
        models.push(tts.model_metadata());
        capabilities.push("qwen3-tts".into());
        tts_runtime = Some(tts);
    }

    let probe_state = Arc::new(Mutex::new(SidecarProbeResponse {
        plan_hash: plan_hash_hex.clone(),
        rank: config.rank,
        world: config.world,
        sidecar_only: config.sidecar_only,
        preweight: initial_preweight,
        sidecar_ledgers,
        process_rss_bytes: current_process_rss_bytes(),
        models,
        cancel_metrics: SidecarCancelMetricsSnapshot::default(),
        tts_cancel_metrics: None,
    }));

    let probe_settled = Arc::new(AtomicBool::new(false));
    let service = Arc::new(SparkSidecarRpcService {
        plan_hash_hex,
        rank: config.rank,
        world: config.world,
        sidecar_only: config.sidecar_only,
        asr_tx: asr_tx_opt.clone(),
        tts: tts_runtime.clone(),
        capabilities: capabilities.clone(),
        probe_state: Arc::clone(&probe_state),
        probe_settled: Arc::clone(&probe_settled),
        fatal_wake,
    });
    let server = SidecarRpcServer::start(
        SidecarRpcServerConfig::new(listen_addr, secret, config.plan_hash),
        service,
    )?;

    tracing::info!(
        rank = config.rank,
        sidecar_only = config.sidecar_only,
        address = %server.address(),
        capabilities = ?capabilities,
        admitted_bytes = reserved_bytes,
        other_bytes = 0u64,
        "Spark CAFDSC03 sidecar(s) loaded on primary CUDA context"
    );

    Ok(RunningSparkSidecars {
        server: Some(server),
        probe_state,
        probe_settled,
        reserved_bytes,
        asr_tx: asr_tx_opt,
        asr_worker_thread,
        tts_runtime,
    })
}

// ============================================================================
// Coordinator-Side Remote Spark ASR Backend (`RemoteSparkAsrBackend`)
// ============================================================================

/// Configuration for connecting the coordinator (`raptor`) to a Spark-hosted Qwen3-ASR sidecar.
#[derive(Debug, Clone)]
pub struct RemoteSparkAsrSpec {
    pub peer: SocketAddr,
    pub secret: SidecarAuthSecret,
    pub plan_hash: [u8; 32],
    pub spark_rank: usize,
    pub model_id: String,
    pub aliases: Vec<String>,
    pub pool_tokens: u32,
    pub max_new_tokens: usize,
    pub deduction_bytes: Option<u64>,
    pub native_ledger_bytes: Option<u64>,
    pub blas_bytes: Option<u64>,
    /// True when the Spark worker runs in `--sidecar-only` worker mode (no primary experts
    /// or engram on this rank; includes both pure idle Sparks and encoder/drafter-only ranks).
    pub sidecar_only: bool,
    /// True ONLY when the Spark rank is truly dedicated (`experts=0, engram=0, encoder=0,
    /// audio=0, drafter=0`), enabling independent `503` + 5 s `HEALTH` recovery and
    /// standalone `--sidecar-only` Interval-1 reconciliation.
    pub dedicated: bool,
    pub placement_reason: String,
    /// Background `HEALTH` recovery poll interval for truly dedicated ranks (default 5 s).
    pub health_poll_interval: Duration,
    /// Total wall-clock timeout while waiting for `PROBE` to report a settled `PreweightMemorySample`.
    pub probe_settling_timeout: Duration,
    /// Whether to install process-wide `spark_memory::install_sidecar_deductions` +
    /// `preweight::install_sidecar_preweight_owners` (true in production; tests can disable
    /// to avoid process-global `OnceLock` collisions across parallel tests).
    pub install_process_deductions: bool,
}

impl RemoteSparkAsrSpec {
    pub fn from_args(args: &SidecarArgs) -> Result<Self> {
        let peer_str = args
            .asr_peer
            .as_deref()
            .context("--sidecar-asr-peer is required for Spark-hosted Qwen3-ASR")?;
        let peer: SocketAddr = peer_str
            .parse()
            .with_context(|| format!("invalid --sidecar-asr-peer {peer_str:?}"))?;
        let auth_file = args
            .asr_auth_file
            .as_ref()
            .context("--sidecar-asr-auth-file is required for Spark-hosted Qwen3-ASR")?;
        let secret = SidecarAuthSecret::load_from_file(auth_file)?;
        let plan_hash_str = args
            .asr_plan_hash
            .as_deref()
            .context("--sidecar-asr-plan-hash is required for Spark-hosted Qwen3-ASR")?;
        let plan_hash = parse_hex_32(plan_hash_str)?;
        let spark_rank = args
            .asr_spark_rank
            .context("--sidecar-asr-spark-rank is required for Spark-hosted Qwen3-ASR")?;
        ensure!(
            spark_rank < 8,
            "--sidecar-asr-spark-rank must be in 0..=7 (got {spark_rank})"
        );
        let model_id = args.resolved_asr_model_id();
        let aliases = args.resolved_asr_aliases(&model_id)?;
        let sidecar_only = args.asr_sidecar_only || args.asr_dedicated;
        let placement_reason = args.asr_placement_reason.clone().unwrap_or_else(|| {
            if args.asr_dedicated {
                format!("idle Spark spark{spark_rank} (--sidecar-only)")
            } else if sidecar_only {
                format!("encoder/drafter Spark spark{spark_rank} (--sidecar-only)")
            } else {
                format!("shared expert Spark spark{spark_rank}")
            }
        });
        let (deduction_bytes, blas_bytes) = args.spark_audio_charges(cuteafd_loader_plan::plan::sidecar::SidecarKind::Asr)?;
        Ok(Self {
            peer,
            secret,
            plan_hash,
            spark_rank,
            model_id,
            aliases,
            pool_tokens: args.asr_pool_tokens,
            max_new_tokens: args.asr_max_new_tokens,
            deduction_bytes,
            native_ledger_bytes: args.asr_native_ledger_bytes,
            blas_bytes,
            sidecar_only,
            dedicated: args.asr_dedicated,
            placement_reason,
            health_poll_interval: Duration::from_secs(5),
            probe_settling_timeout: DEFAULT_PROBE_SETTLING_TIMEOUT,
            install_process_deductions: true,
        })
    }
}

struct RemoteHealthState {
    healthy: AtomicBool,
    reason: Mutex<Option<String>>,
    last_cancel_metrics: Mutex<SidecarCancelMetricsSnapshot>,
    last_worker_rss: AtomicU64,
}

impl RemoteHealthState {
    fn new(initial_rss: u64, initial_cancel: SidecarCancelMetricsSnapshot) -> Arc<Self> {
        Arc::new(Self {
            healthy: AtomicBool::new(true),
            reason: Mutex::new(None),
            last_cancel_metrics: Mutex::new(initial_cancel),
            last_worker_rss: AtomicU64::new(initial_rss),
        })
    }

    fn mark_unhealthy(&self, reason: impl Into<String>) {
        let msg = reason.into();
        *self.reason.lock().unwrap_or_else(|e| e.into_inner()) = Some(msg);
        self.healthy.store(false, Ordering::Release);
    }

    fn mark_healthy(&self) {
        *self.reason.lock().unwrap_or_else(|e| e.into_inner()) = None;
        self.healthy.store(true, Ordering::Release);
    }

    fn current_reason(&self) -> Option<String> {
        if self.healthy.load(Ordering::Acquire) {
            None
        } else {
            Some(
                self.reason
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clone()
                    .unwrap_or_else(|| "remote Spark ASR sidecar unavailable".into()),
            )
        }
    }

    fn witness(self: &Arc<Self>) -> HealthWitness {
        let state = Arc::clone(self);
        HealthWitness(Arc::new(move || state.current_reason()))
    }
}

/// Coordinator-side `TranscriptionBackend` talking to a GB10 Spark `Qwen3-ASR-0.6B` worker
/// over `CAFDSC03`. Runs CPU-only `decode_audio_to_16k_mono()` on the coordinator first so
/// only canonical `16 kHz mono f32le` (`<= 19,200,000 B`) ever traverses the wire.
pub struct RemoteSparkAsrBackend {
    client: SidecarRpcClient,
    spark_rank: usize,
    dedicated: bool,
    max_new_tokens: usize,
    health: Arc<RemoteHealthState>,
    counters: Arc<AsrStatsCounters>,
}

impl RemoteSparkAsrBackend {
    fn new(
        client: SidecarRpcClient,
        spark_rank: usize,
        dedicated: bool,
        max_new_tokens: usize,
        health: Arc<RemoteHealthState>,
        counters: Arc<AsrStatsCounters>,
    ) -> Self {
        Self {
            client,
            spark_rank,
            dedicated,
            max_new_tokens,
            health,
            counters,
        }
    }
}

impl TranscriptionBackend for RemoteSparkAsrBackend {
    fn transcribe(
        &self,
        req: TranscriptionRequest,
    ) -> Pin<Box<dyn Future<Output = Result<TranscriptionOutput, GatewayError>> + Send + 'static>> {
        let client = self.client.clone();
        let spark_rank = self.spark_rank;
        let dedicated = self.dedicated;
        let max_new_tokens = self.max_new_tokens;
        let health = Arc::clone(&self.health);
        let counters = Arc::clone(&self.counters);

        Box::pin(async move {
            if let Some(reason) = health.current_reason() {
                let mut err = GatewayError::new(
                    ErrorKind::Overloaded,
                    format!("Spark ASR sidecar unavailable: {reason}"),
                );
                err.retry_after = Some(axum::http::HeaderValue::from_static("1"));
                return Err(err);
            }
            if let Some(prompt) = req.prompt.as_deref() {
                if prompt.len() > MAX_PROMPT_BYTES {
                    return Err(GatewayError::invalid(format!(
                        "ASR prompt ({} bytes) exceeds {MAX_PROMPT_BYTES} byte limit",
                        prompt.len()
                    )));
                }
            }

            // Coordinator-side CPU audio decode/resample BEFORE opening CAFDSC03 (RFC §2.2/§4.2):
            // Zero 256 MiB multi-channel source PCM ever touches Spark UMA!
            let audio_bytes = req.audio_bytes;
            let format = req.format;
            let pcm_16k =
                tokio::task::spawn_blocking(move || decode_audio_to_16k_mono(&audio_bytes, format))
                    .await
                    .map_err(|e| {
                        GatewayError::new(
                            ErrorKind::Overloaded,
                            format!("coordinator audio decode worker failed: {e}"),
                        )
                    })??;

            let mut pending = PendingTranscript { samples: 0, outputs: Vec::new(), partial: &counters.partial };
            for chunk in asr_chunks(&pcm_16k) {
                let meta = SidecarAsrRequestMeta {
                    language: req.language.clone(),
                    prompt: req.prompt.clone(),
                    temperature: req.temperature,
                    max_new_tokens: Some(max_new_tokens),
                    sample_count: chunk.len() as u32,
                    inject_prelaunch_alloc_failure: false,
                };

                let resp = match client.transcribe_asr(meta, chunk).await {
                    Ok(resp) => Ok(resp),
                    Err(SidecarRpcClientError::BadRequest(msg))
                    | Err(SidecarRpcClientError::BadRequestParam { message: msg, .. }) => {
                        Err(GatewayError::invalid(msg))
                    }
                    Err(SidecarRpcClientError::QueueFull { message, .. }) => {
                        let mut err = GatewayError::new(ErrorKind::Overloaded, message);
                        err.retry_after = Some(axum::http::HeaderValue::from_static("1"));
                        Err(err)
                    }
                    Err(SidecarRpcClientError::Recoverable(msg)) => {
                        // Recoverable error (e.g., pre-launch alloc failure, caught panic):
                        // return 503 for this request ONLY without marking the sidecar dead!
                        let mut err = GatewayError::new(ErrorKind::Overloaded, msg);
                        err.retry_after = Some(axum::http::HeaderValue::from_static("1"));
                        Err(err)
                    }
                    Err(SidecarRpcClientError::Cancelled) => Err(GatewayError::new(
                        ErrorKind::Overloaded,
                        "ASR transcription cancelled",
                    )),
                    Err(SidecarRpcClientError::FatalCuda(msg)) => {
                        let reason = format!("spark{spark_rank} sticky CUDA fault: {msg}");
                        health.mark_unhealthy(reason.clone());
                        Err(GatewayError::new(ErrorKind::Overloaded, reason))
                    }
                    Err(SidecarRpcClientError::Transport(msg)) => {
                        let reason = format!("spark{spark_rank} CAFDSC03 transport error: {msg}");
                        if dedicated {
                            // RFC §5.1: on truly dedicated --sidecar-only rank disconnect, flip
                            // health = false (503) so the 5 s HEALTH probe manages recovery.
                            health.mark_unhealthy(reason.clone());
                        }
                        Err(GatewayError::new(ErrorKind::Overloaded, reason))
                    }
                }?;
                req.stream.publish_chunk(&resp.text);
                pending.push(chunk.len(), TranscriptionOutput {
                    segments: Vec::new(),
                    text: resp.text,
                    language: resp.language,
                    duration_seconds: resp.duration_seconds,
                    prompt_tokens: resp.prompt_tokens,
                    output_tokens: resp.output_tokens,
                    truncated: resp.truncated,
                    finish_reason: resp.finish_reason,
                    compute_start_ms: resp.compute_start_epoch_ms,
                    compute_end_ms: resp.compute_end_epoch_ms,
                });
            }
            let out = pending.finish();
            counters.completed.record(std::slice::from_ref(&out));
            Ok(out)
        })
    }
}

/// Live handle for a connected Spark-hosted Qwen3-ASR sidecar on the coordinator.
pub struct RunningRemoteSparkAsrSidecar {
    entry: SidecarEntry,
    health_state: Arc<RemoteHealthState>,
    probe: SidecarProbeResponse,
    preweight_owner: SidecarPreweightOwner,
    dedicated: bool,
    reconcile_report: Option<preweight::SidecarOnlyReconcileReport>,
    health_task: Option<tokio::task::JoinHandle<()>>,
}

impl RunningRemoteSparkAsrSidecar {
    pub fn entry(&self) -> SidecarEntry {
        self.entry.clone()
    }

    pub fn is_healthy(&self) -> bool {
        self.health_state.healthy.load(Ordering::Acquire)
    }

    pub fn probe(&self) -> &SidecarProbeResponse {
        &self.probe
    }

    pub fn preweight_owner(&self) -> &SidecarPreweightOwner {
        &self.preweight_owner
    }

    pub fn dedicated(&self) -> bool {
        self.dedicated
    }

    pub fn reconcile_report(&self) -> Option<&preweight::SidecarOnlyReconcileReport> {
        self.reconcile_report.as_ref()
    }
}

impl Drop for RunningRemoteSparkAsrSidecar {
    fn drop(&mut self) {
        if let Some(handle) = self.health_task.take() {
            handle.abort();
        }
    }
}

/// Connect coordinator to a Spark-hosted `Qwen3-ASR-0.6B` sidecar via authenticated `CAFDSC03`
/// `PROBE`, reconcile Interval 1 (for `--sidecar-only` ranks), install centralized
/// `spark_memory::install_sidecar_deductions` + `preweight::install_sidecar_preweight_owners`
/// (zero double-deduction), log structured placement, and start dedicated 5 s `HEALTH` recovery.
pub async fn connect_remote_spark_asr_sidecar(
    spec: RemoteSparkAsrSpec,
) -> Result<RunningRemoteSparkAsrSidecar> {
    connect_remote_spark_asr_sidecar_with_reconcile(spec, true).await
}

/// Connect coordinator to a Spark-hosted `Qwen3-ASR-0.6B` sidecar, optionally deferring
/// Interval-1 reconciliation and process-wide deduction installation to the caller (used when
/// coordinating multiple Spark sidecars such as ASR + TTS in `cuteafd-daemon`).
pub async fn connect_remote_spark_asr_sidecar_with_reconcile(
    spec: RemoteSparkAsrSpec,
    reconcile_here: bool,
) -> Result<RunningRemoteSparkAsrSidecar> {
    ensure!(
        !spec.dedicated || spec.sidecar_only,
        "spark{} invalid RemoteSparkAsrSpec: dedicated=true requires sidecar_only=true",
        spec.spark_rank
    );
    let expected_hash_hex = encode_hex_32(&spec.plan_hash);
    let client = SidecarRpcClient::new(spec.peer, spec.secret.clone(), spec.plan_hash);

    // Retry under a single wall-clock deadline if the Spark worker is still settling its
    // post-H2D PreweightMemorySample (returns retryable Recoverable until
    // `update_preweight_sample` publishes the final sample).
    let settling_timeout = spec.probe_settling_timeout.max(Duration::from_millis(1));
    let settling_deadline = Instant::now() + settling_timeout;
    let mut probe = None;
    let mut last_settling_reason: Option<String> = None;
    let mut attempt: u32 = 0;
    loop {
        let remaining = settling_deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            break;
        }
        attempt = attempt.saturating_add(1);
        match client.probe_with_timeout(remaining).await {
            Ok(p) => {
                probe = Some(p);
                break;
            }
            Err(SidecarRpcClientError::Recoverable(msg)) => {
                last_settling_reason = Some(msg.clone());
                let left = settling_deadline.saturating_duration_since(Instant::now());
                if left.is_zero() {
                    break;
                }
                tracing::debug!(
                    rank = spec.spark_rank,
                    attempt,
                    remaining_ms = left.as_millis() as u64,
                    reason = %msg,
                    "CAFDSC03 PROBE settling; retrying"
                );
                tokio::time::sleep(Duration::from_millis(100).min(left)).await;
            }
            Err(err) => {
                return Err(err).with_context(|| {
                    format!(
                        "CAFDSC03 PROBE failed for spark{} at {}",
                        spec.spark_rank, spec.peer
                    )
                });
            }
        }
    }
    let probe = probe.with_context(|| {
        format!(
            "CAFDSC03 PROBE timed out after {:?} waiting for settled preweight sample on spark{} at {} (last status: {})",
            settling_timeout,
            spec.spark_rank,
            spec.peer,
            last_settling_reason.as_deref().unwrap_or("deadline elapsed")
        )
    })?;
    ensure!(
        probe.plan_hash == expected_hash_hex,
        "spark{} CAFDSC03 PROBE plan_hash mismatch: expected {expected_hash_hex}, got {}",
        spec.spark_rank,
        probe.plan_hash
    );
    ensure!(
        probe.rank == spec.spark_rank,
        "spark{} CAFDSC03 PROBE rank mismatch: expected {}, got {}",
        spec.spark_rank,
        spec.spark_rank,
        probe.rank
    );
    ensure!(
        probe.sidecar_only == spec.sidecar_only,
        "spark{} CAFDSC03 PROBE hosting mode mismatch: coordinator expected sidecar_only={} (dedicated={}) but worker reported sidecar_only={}",
        spec.spark_rank,
        spec.sidecar_only,
        spec.dedicated,
        probe.sidecar_only
    );
    for ledger in &probe.sidecar_ledgers {
        ensure!(
            ledger.other_bytes == 0,
            "spark{} sidecar {} PROBE carries forbidden nonzero other_bytes ({})",
            spec.spark_rank,
            ledger.sidecar,
            ledger.other_bytes
        );
    }

    let asr_ledger = probe
        .sidecar_ledgers
        .iter()
        .find(|l| l.sidecar == "qwen3-asr")
        .context("CAFDSC03 PROBE missing qwen3-asr ledger")?
        .clone();
    let native_ledger_bytes = spec
        .native_ledger_bytes
        .unwrap_or_else(|| asr_ledger.total_bytes());
    let blas_bytes = spec.blas_bytes.unwrap_or(
        cuteafd_loader_plan::plan::sidecar::SM121_CUBLAS_THREAD_BYTES
            + cuteafd_loader_plan::plan::sidecar::SM121_CUBLAS_INIT_BYTES,
    );
    let post_context_total = match spec.deduction_bytes {
        Some(bytes) => bytes,
        None => {
            use cuteafd_loader_plan::plan::sidecar::{price_spark_sidecar, SidecarKind, SparkBlas, SM121_CUBLAS_THREAD_BYTES};
            let blas = if blas_bytes > SM121_CUBLAS_THREAD_BYTES { SparkBlas::Cold } else { SparkBlas::Gemm };
            price_spark_sidecar(SidecarKind::Asr, native_ledger_bytes, true, blas)
                .with_context(|| format!(
                    "pricing ASR for spark{} preweight reconcile (native_ledger_bytes={native_ledger_bytes})", spec.spark_rank
                ))?
                .total_bytes
        }
    };

    let owner = SidecarPreweightOwner {
        rank: spec.spark_rank,
        planned_total_bytes: post_context_total,
        planned_native_ledger_bytes: native_ledger_bytes,
        planned_blas_bytes: blas_bytes,
        sidecar_names: vec!["qwen3-asr".into()],
    };
    owner.validate()?;

    let reconcile_report = if reconcile_here && spec.dedicated {
        let policy = cuteafd_core::memory_policy::MemoryPolicy::current();
        let report = preweight::reconcile_sidecar_only_sample(
            &probe.preweight,
            probe.world,
            &owner,
            asr_ledger.other_bytes,
            policy.spark_cap,
            policy.spark_reserve.unwrap_or(0),
            DEFAULT_SPARK_QUALIFICATION_BOUND_BYTES,
        )
        .with_context(|| {
            format!(
                "reconciling --sidecar-only Interval 1 for spark{}",
                spec.spark_rank
            )
        })?;
        Some(report)
    } else {
        None
    };

    if reconcile_here && spec.install_process_deductions {
        let mut deductions = vec![0u64; spec.spark_rank + 1];
        deductions[spec.spark_rank] = owner.planned_total_bytes;
        cuteafd_loader_placement::serving_capacity::spark_memory::install_sidecar_deductions(
            &deductions,
        )?;
        preweight::install_sidecar_preweight_owners(std::slice::from_ref(&owner))?;
    }

    tracing::info!(
        sidecar = "qwen3-asr",
        placement = "spark",
        rank_or_device = %format!("spark{}", spec.spark_rank),
        reason = %spec.placement_reason,
        bytes = owner.planned_total_bytes,
        primary_kv_delta_bytes = 0u64,
        sidecar_only = spec.sidecar_only,
        dedicated = spec.dedicated,
        peer = %spec.peer,
        plan_hash = %expected_hash_hex,
        worker_rss_bytes = probe.process_rss_bytes,
        other_bytes = 0u64,
        "connected remote Spark Qwen3-ASR sidecar"
    );

    let health_state = RemoteHealthState::new(probe.process_rss_bytes, probe.cancel_metrics.clone());
    let counters = Arc::new(AsrStatsCounters::default());

    // Dedicated --sidecar-only background HEALTH recovery loop (RFC §5.1):
    // When unhealthy, polls authenticated CAFDSC03 HEALTH every 5 s (configurable in tests)
    // and flips health = true ONLY when `ok == true` AND `plan_hash == expected_hash_hex`!
    let health_task = if spec.dedicated {
        let bg_client = client.clone();
        let bg_health = Arc::clone(&health_state);
        let bg_hash = expected_hash_hex.clone();
        let bg_rank = spec.spark_rank;
        let poll_interval = spec.health_poll_interval;
        Some(tokio::spawn(async move {
            let mut interval = tokio::time::interval(poll_interval);
            interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            interval.tick().await; // skip immediate tick
            loop {
                interval.tick().await;
                match bg_client.health().await {
                    Ok(h) => {
                        *bg_health
                            .last_cancel_metrics
                            .lock()
                            .unwrap_or_else(|e| e.into_inner()) = h.cancel_metrics.clone();
                        if h.ok && h.plan_hash == bg_hash {
                            if !bg_health.healthy.load(Ordering::Acquire) {
                                tracing::info!(
                                    rank = bg_rank,
                                    plan_hash = %bg_hash,
                                    "dedicated Spark ASR sidecar recovered via authenticated HEALTH"
                                );
                            }
                            bg_health.mark_healthy();
                        } else if h.plan_hash != bg_hash {
                            bg_health.mark_unhealthy(format!(
                                "spark{bg_rank} HEALTH plan_hash mismatch (expected {bg_hash}, got {})",
                                h.plan_hash
                            ));
                        } else {
                            bg_health.mark_unhealthy(
                                h.reason
                                    .unwrap_or_else(|| format!("spark{bg_rank} HEALTH ok=false")),
                            );
                        }
                    }
                    Err(err) => {
                        bg_health.mark_unhealthy(format!(
                            "spark{bg_rank} HEALTH probe failed: {err}"
                        ));
                    }
                }
            }
        }))
    } else {
        None
    };

    let backend: Arc<dyn TranscriptionBackend> = Arc::new(RemoteSparkAsrBackend::new(
        client,
        spec.spark_rank,
        spec.dedicated,
        spec.max_new_tokens,
        Arc::clone(&health_state),
        Arc::clone(&counters),
    ));

    let stats_counters = Arc::clone(&counters);
    let stats_health = Arc::clone(&health_state);
    let stats_rank = spec.spark_rank;
    let stats_reason = spec.placement_reason.clone();
    let stats_bytes = owner.planned_total_bytes;
    let stats_sidecar_only = spec.sidecar_only;
    let stats_dedicated = spec.dedicated;
    let stats_ledger = asr_ledger;
    let stats_provider: Arc<dyn Fn() -> Value + Send + Sync> = Arc::new(move || {
        let cancel = stats_health
            .last_cancel_metrics
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        json!({
            "sidecar": "qwen3-asr",
            "placement": "spark",
            "rank_or_device": format!("spark{stats_rank}"),
            "reason": stats_reason,
            "bytes": stats_bytes,
            "primary_kv_delta_bytes": 0,
            "sidecar_only": stats_sidecar_only,
            "dedicated": stats_dedicated,
            "worker_rss_bytes": stats_health.last_worker_rss.load(Ordering::Relaxed),
            "partial_usage": stats_counters.partial.snapshot(),
            "requests": stats_counters.completed.requests.load(Ordering::Relaxed),
            "truncated_requests": stats_counters.completed.truncated_requests.load(Ordering::Relaxed),
            "prompt_tokens": stats_counters.completed.prompt_tokens.load(Ordering::Relaxed),
            "output_tokens": stats_counters.completed.output_tokens.load(Ordering::Relaxed),
            "audio_seconds": (stats_counters.completed.audio_ms.load(Ordering::Relaxed) as f64) / 1000.0,
            "cancel_metrics": cancel,
            "memory": {
                "device": stats_ledger.device,
                "weights_bytes": stats_ledger.weights_bytes,
                "kv_bytes": stats_ledger.kv_bytes,
                "workspace_bytes": stats_ledger.workspace_bytes,
                "graphs_bytes": stats_ledger.graphs_bytes,
                "other_bytes": stats_ledger.other_bytes,
                "rpc_buffer_cap_bytes": stats_ledger.rpc_buffer_cap_bytes,
                "total_bytes": stats_ledger.total_bytes(),
                "pool_tokens": stats_ledger.pool_tokens,
                "served_context": stats_ledger.served_context,
            }
        })
    });

    let entry = SidecarEntry::from_asr_backend(
        spec.model_id,
        spec.aliases,
        spec.pool_tokens as usize,
        spec.max_new_tokens,
        health_state.witness(),
        Some(stats_provider),
        backend,
    );

    Ok(RunningRemoteSparkAsrSidecar {
        entry,
        health_state,
        probe,
        preweight_owner: owner,
        dedicated: spec.dedicated,
        reconcile_report,
        health_task,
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
            stream: Default::default(),
            response_format: cuteafd_api::audio_transcriptions::TranscriptionResponseFormat::Json,
        };
        // Fill the single queue slot with a pending job whose client later drops.
        let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
        tx.try_send(AsrJob {
            decoded: None,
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

    #[test]
    #[ignore = "requires the official Qwen3-ASR-0.6B snapshot"]
    fn pack_official_asr_checkpoint() -> Result<()> {
        let snapshot = PathBuf::from(std::env::var("QWEN3_ASR_SNAPSHOT")?);
        let cfg = load_checkpoint_config(&snapshot)?;
        let packed = load_and_pack_weights(&snapshot, &cfg, 8192)?;
        assert!(packed.tied_lm_head);
        assert_eq!(packed.audio_weights.len(), packed.audio_spec.weight_bytes as usize);
        assert_eq!(packed.decoder_weights.len(), packed.decoder_spec.weight_bytes as usize);
        Ok(())
    }

    fn make_mono_pcm16_wav(sample_rate: u32, samples: &[i16]) -> Vec<u8> {
        let mut raw = Vec::with_capacity(samples.len() * 2);
        for &s in samples {
            raw.extend_from_slice(&s.to_le_bytes());
        }
        cuteafd_api::audio_transcriptions::pcm16_to_wav_bytes(&raw, sample_rate).unwrap()
    }

    fn make_sine_pcm16_dbfs(sample_rate: u32, duration_ms: usize, dbfs: f64) -> Vec<i16> {
        let rms = 10f64.powf(dbfs / 20.0);
        let peak = (rms * std::f64::consts::SQRT_2 * 32768.0).min(32767.0);
        let n = (sample_rate as usize * duration_ms) / 1000;
        (0..n)
            .map(|i| {
                let t = i as f64 / f64::from(sample_rate);
                (peak * (2.0 * std::f64::consts::PI * 440.0 * t).sin()).round() as i16
            })
            .collect()
    }

    #[test]
    fn near_silence_guard_skips_forced_language_silence_and_preserves_quiet_speech() {
        let tok = test_qwen2_tokenizer();
        let mk_req = |wav: Vec<u8>, lang: Option<&str>, prompt: Option<&str>| TranscriptionRequest {
            audio_bytes: wav,
            format: cuteafd_loader_io::media::audio::AudioFormat::Wav,
            filename: Some("clip.wav".into()),
            model: "qwen3-asr".into(),
            language: lang.map(str::to_owned),
            prompt: prompt.map(str::to_owned),
            temperature: 0.0,
            stream: Default::default(),
            response_format: cuteafd_api::audio_transcriptions::TranscriptionResponseFormat::Json,
        };

        // 1. 3s digital silence with forced English returns empty immediately (zero GPU tokens).
        let silence_wav = make_mono_pcm16_wav(16_000, &vec![0i16; 16_000 * 3]);
        let forced_res = prepare_asr_utterance(
            &tok,
            8192,
            4096,
            &mk_req(silence_wav.clone(), Some("en"), None),
            &|| false,
        )
        .unwrap();
        match forced_res {
            PreparedAsrUtterance::Silent(out) => {
                assert_eq!(out.text, "");
                assert_eq!(out.language.as_deref(), Some("English"));
                assert_eq!(out.prompt_tokens, 0);
                assert_eq!(out.output_tokens, 0);
                assert!(!out.truncated);
                assert_eq!(out.finish_reason, "stop");
                assert!((out.duration_seconds - 3.0).abs() < 1e-6);
            }
            PreparedAsrUtterance::Ready { .. } => {
                panic!("forced-language digital silence must short-circuit before GPU work");
            }
        }

        // 2. Auto-language near-silence (+-1 LSB dither) also short-circuits cleanly.
        let dither_wav = make_mono_pcm16_wav(
            16_000,
            &(0..16_000).map(|i| if i % 2 == 0 { 1i16 } else { -1i16 }).collect::<Vec<_>>(),
        );
        let auto_res =
            prepare_asr_utterance(&tok, 8192, 4096, &mk_req(dither_wav, None, None), &|| false)
                .unwrap();
        assert!(matches!(auto_res, PreparedAsrUtterance::Silent(ref out) if out.text.is_empty() && out.language.is_none()));

        // 3. Invalid language / oversized prompt on silence STILL returns Client 400.
        assert!(matches!(
            prepare_asr_utterance(
                &tok,
                8192,
                4096,
                &mk_req(silence_wav.clone(), Some("klingon"), None),
                &|| false
            ),
            Err(AsrRunError::Client(err)) if err.kind == ErrorKind::InvalidRequest
        ));
        let huge_prompt = "x".repeat(MAX_PROMPT_BYTES + 1);
        assert!(matches!(
            prepare_asr_utterance(
                &tok,
                8192,
                4096,
                &mk_req(silence_wav, Some("en"), Some(&huge_prompt)),
                &|| false
            ),
            Err(AsrRunError::Client(err)) if err.kind == ErrorKind::InvalidRequest
        ));

        // 4. Positive test: quiet real speech (-50 dBFS) WITH forced English MUST pass through!
        let quiet_speech = make_sine_pcm16_dbfs(16_000, 1000, -50.0);
        let quiet_wav = make_mono_pcm16_wav(16_000, &quiet_speech);
        let quiet_res =
            prepare_asr_utterance(&tok, 8192, 4096, &mk_req(quiet_wav, Some("en"), None), &|| false)
                .unwrap();
        assert!(
            matches!(quiet_res, PreparedAsrUtterance::Ready { .. }),
            "quiet speech at -50 dBFS must NOT be skipped by the silence guard"
        );

        // 5. Positive test: brief 100 ms quiet speech (-40 dBFS) embedded in 10 s of silence passes through!
        let mut sparse = vec![0i16; 16_000 * 10];
        let burst = make_sine_pcm16_dbfs(16_000, 100, -40.0);
        sparse[16_000 * 5..16_000 * 5 + burst.len()].copy_from_slice(&burst);
        let sparse_wav = make_mono_pcm16_wav(16_000, &sparse);
        let sparse_res = prepare_asr_utterance(
            &tok,
            8192,
            4096,
            &mk_req(sparse_wav, Some("en"), None),
            &|| false,
        )
        .unwrap();
        assert!(
            matches!(sparse_res, PreparedAsrUtterance::Ready { .. }),
            "short quiet speech inside a long silent clip must NOT be skipped"
        );
    }

    #[test]
    fn short_clips_under_half_second_pad_to_8000_samples_with_true_duration() {
        let tok = test_qwen2_tokenizer();
        // 200 ms speech @ 16 kHz (3,200 samples) -> padded to 8,000 samples (50 mel frames, 7 tokens)
        let short_samples = make_sine_pcm16_dbfs(16_000, 200, -26.0);
        assert_eq!(short_samples.len(), 3_200);
        let short_wav = make_mono_pcm16_wav(16_000, &short_samples);
        let req = TranscriptionRequest {
            audio_bytes: short_wav,
            format: cuteafd_loader_io::media::audio::AudioFormat::Wav,
            filename: Some("short.wav".into()),
            model: "qwen3-asr".into(),
            language: Some("en".into()),
            prompt: None,
            temperature: 0.0,
            stream: Default::default(),
            response_format: cuteafd_api::audio_transcriptions::TranscriptionResponseFormat::Json,
        };
        let prepared = prepare_asr_utterance(&tok, 8192, 4096, &req, &|| false).unwrap();
        match prepared {
            PreparedAsrUtterance::Ready {
                pcm_16k,
                duration_seconds,
                plan,
                ..
            } => {
                assert_eq!(pcm_16k.len(), ASR_MIN_PADDED_SAMPLES);
                assert!((duration_seconds - 0.2).abs() < 1e-6);
                assert!(pcm_16k[3_200..].iter().all(|&v| v == 0.0));
                assert!(pcm_16k[..3_200].iter().any(|&v| v.abs() > 0.01));
                assert_eq!(plan.audio_tokens, output_tokens_for_mel_frames(mel_frames_for_samples(8_000)));
            }
            PreparedAsrUtterance::Silent(_) => panic!("short speech clip must not be marked silent"),
        }

        // < 10 ms (100 samples @ 16 kHz) still fails closed with HTTP 400.
        let too_short_wav = make_mono_pcm16_wav(16_000, &vec![1000i16; 100]);
        let too_short_req = TranscriptionRequest {
            audio_bytes: too_short_wav,
            ..req
        };
        assert!(matches!(
            prepare_asr_utterance(&tok, 8192, 4096, &too_short_req, &|| false),
            Err(AsrRunError::Client(err)) if err.kind == ErrorKind::InvalidRequest
        ));
    }

    #[test]
    fn asr_spec_gpu_turn_and_retire_quarantine_or_take_teardown_turn() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        // 1. InProcessAsrSidecarSpec preserves shared Arc<GpuTurn> intact across clones.
        let args = SidecarArgs {
            asr_snapshot: Some(PathBuf::from("/fixture/qwen3-asr")),
            ..Default::default()
        };
        let base_spec =
            InProcessAsrSidecarSpec::from_args(&args, PathBuf::from("/lib.so"), 0).unwrap();
        assert!(base_spec.gpu_turn.is_none());
        let shared_turn = Arc::new(crate::shared::gpu_turn::GpuTurn::new());
        let tp2_spec = base_spec.with_gpu_turn(Some(Arc::clone(&shared_turn)));
        assert!(Arc::ptr_eq(tp2_spec.gpu_turn.as_ref().unwrap(), &shared_turn));
        let cloned = tp2_spec.clone();
        assert!(Arc::ptr_eq(cloned.gpu_turn.as_ref().unwrap(), &shared_turn));

        // 2. acquire_gpu_turn delegates to acquire_sidecar_turn:
        //    - None (1-card) -> Ok(None)
        //    - Unattached paired GpuTurn (primary scheduler never attached) -> fails closed!
        //    - Closed paired GpuTurn -> fails closed!
        let mut wait = Duration::ZERO;
        assert!(acquire_gpu_turn(None, &mut wait).unwrap().is_none());
        let unattached_turn = Arc::new(crate::shared::gpu_turn::GpuTurn::new());
        match acquire_gpu_turn(Some(&unattached_turn), &mut wait) {
            Err(AsrRunError::Recoverable(err)) => {
                assert!(
                    err.contains("never attached"),
                    "unexpected unattached error: {err}"
                );
            }
            other => panic!(
                "expected Recoverable on unattached paired GpuTurn, got {:?}",
                other.is_ok()
            ),
        }
        let closed_turn = Arc::new(crate::shared::gpu_turn::GpuTurn::new());
        {
            let _sched = closed_turn.scheduler().unwrap();
        }
        assert!(matches!(
            acquire_gpu_turn(Some(&closed_turn), &mut wait),
            Err(AsrRunError::Recoverable(_))
        ));

        struct DropCounter(Arc<AtomicUsize>);
        impl Drop for DropCounter {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        // 3. Faulted retirement quarantines storage AND NativeLibrary (no cudaFree/dlclose).
        let fault_fixture =
            cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests().unwrap();
        let fault_lib = fault_fixture.load().unwrap();
        let fault_drops = Arc::new(AtomicUsize::new(0));
        assert!(!retire_asr_runtime(
            std::mem::ManuallyDrop::new(DropCounter(Arc::clone(&fault_drops))),
            Some(&fault_lib),
            true,
            None,
        ));
        assert_eq!(fault_drops.load(Ordering::SeqCst), 0);
        assert!(fault_lib.is_quarantined_after_failed_drain());
        drop(fault_lib);
        assert!(
            fault_fixture.resident().unwrap(),
            "quarantined ASR NativeLibrary must not dlclose"
        );

        // 4. Clean TP2 teardown waits for primary SchedulerTurn::offer() (10s deadline) before dropping!
        let clean_fixture =
            cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests().unwrap();
        let clean_lib = clean_fixture.load().unwrap();
        let turn = Arc::new(crate::shared::gpu_turn::GpuTurn::new());
        let scheduler = turn.scheduler().unwrap();
        let clean_drops = Arc::new(AtomicUsize::new(0));
        std::thread::scope(|scope| {
            let scheduler = scheduler;
            let handle = scope.spawn(|| {
                assert!(retire_asr_runtime(
                    std::mem::ManuallyDrop::new(DropCounter(Arc::clone(&clean_drops))),
                    Some(&clean_lib),
                    false,
                    Some(&turn),
                ));
            });
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
            while !turn.has_waiters() {
                assert!(
                    !handle.is_finished() && std::time::Instant::now() < deadline,
                    "retire_asr_runtime exited or timed out before requesting its teardown turn"
                );
                std::thread::yield_now();
            }
            assert_eq!(
                clean_drops.load(Ordering::SeqCst),
                0,
                "clean ASR teardown must wait for paired primary SchedulerTurn::offer()"
            );
            scheduler.offer().unwrap();
            handle.join().unwrap();
        });
        assert_eq!(clean_drops.load(Ordering::SeqCst), 1);
        assert!(!clean_lib.is_quarantined_after_failed_drain());
        drop(clean_lib);
        assert!(!clean_fixture.resident().unwrap());
    }

    #[test]
    fn shutdown_during_in_flight_transcription_quiesces_and_retires_cleanly_under_gpu_turn() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct DropCounter(Arc<AtomicUsize>);
        impl Drop for DropCounter {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        let make_req = || TranscriptionRequest {
            audio_bytes: make_mono_pcm16_wav(16_000, &make_sine_pcm16_dbfs(16_000, 500, -24.0)),
            format: cuteafd_loader_io::media::audio::AudioFormat::Wav,
            filename: Some("speech.wav".into()),
            model: "qwen3-asr".into(),
            language: None,
            prompt: None,
            temperature: 0.0,
            stream: Default::default(),
            response_format: cuteafd_api::audio_transcriptions::TranscriptionResponseFormat::Json,
        };

        // Case A: Abrupt shutdown while in-flight transcription is blocked waiting on TP2 GpuTurn.
        // Client disconnects + channel closes -> skips CUDA step after GpuTurn release, skips queued
        // jobs, keeps EngineHealth healthy, and retires runtime cleanly under GpuTurn::media().
        let turn_a = Arc::new(crate::shared::gpu_turn::GpuTurn::new());
        let sched_a = turn_a.scheduler().unwrap();
        let health_a = EngineHealth::new();
        let counters_a = Arc::new(AsrStatsCounters::default());
        let drops_a = Arc::new(AtomicUsize::new(0));
        let cuda_runs_a = Arc::new(AtomicUsize::new(0));
        let (tx_a, rx_a) = tokio::sync::mpsc::channel::<AsrJob>(4);

        let (reply1_tx, reply1_rx) = tokio::sync::oneshot::channel();
        let (reply2_tx, reply2_rx) = tokio::sync::oneshot::channel();
        tx_a.try_send(AsrJob { decoded: None, req: make_req(), reply: reply1_tx }).unwrap();
        tx_a.try_send(AsrJob { decoded: None, req: make_req(), reply: reply2_tx }).unwrap();

        let worker_a = {
            let turn = Arc::clone(&turn_a);
            let health = health_a.clone();
            let counters = Arc::clone(&counters_a);
            let drops = Arc::clone(&drops_a);
            let cuda_runs = Arc::clone(&cuda_runs_a);
            std::thread::spawn(move || {
                run_asr_worker_loop(
                    rx_a,
                    std::mem::ManuallyDrop::new(DropCounter(drops)),
                    None,
                    &health,
                    &counters,
                    Some(&turn),
                    |_rt, work| work.single(|_req, is_cancelled| {
                        let mut wait = Duration::ZERO;
                        let _guard = acquire_gpu_turn(Some(&turn), &mut wait)?;
                        if is_cancelled() {
                            return Err(AsrRunError::Cancelled(CancelPhase::Queued));
                        }
                        cuda_runs.fetch_add(1, Ordering::SeqCst);
                        Ok(TranscriptionOutput {
                            segments: Vec::new(),
                            text: "should-not-run".into(),
                            language: None,
                            duration_seconds: 0.5,
                            prompt_tokens: 10,
                            output_tokens: 2,
                            truncated: false,
                            finish_reason: "stop".into(),
                            compute_start_ms: None,
                            compute_end_ms: None,
                        })
                    }),
                )
            })
        };

        // Wait until worker is blocked inside acquire_gpu_turn (GpuTurn::media()).
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !turn_a.has_waiters() {
            assert!(std::time::Instant::now() < deadline, "worker did not queue on GpuTurn");
            std::thread::yield_now();
        }
        // Trigger shutdown while job 1 is in flight and job 2 is queued!
        drop(reply1_rx);
        drop(reply2_rx);
        drop(tx_a);
        // Offer once for job 1's blocked turn (it observes cancellation and exits to teardown),
        // then drop SchedulerTurn (simulating primary shutdown) so teardown finishes cleanly.
        sched_a.offer().unwrap();
        drop(sched_a);
        let retired_a = worker_a.join().unwrap();
        assert!(retired_a, "abrupt cancellation + shutdown must retire cleanly without quarantine");
        assert_eq!(cuda_runs_a.load(Ordering::SeqCst), 0, "cancelled job must skip CUDA work");
        assert_eq!(drops_a.load(Ordering::SeqCst), 1, "runtime must be dropped exactly once");
        assert!(health_a.is_healthy(), "clean shutdown cancellation must not poison EngineHealth");
        assert_eq!(counters_a.completed.requests.load(Ordering::Relaxed), 0);

        // Case B: Graceful shutdown (`tx` dropped while client still awaits in-flight reply).
        // Worker completes the in-flight transcription, updates stats, and retires cleanly.
        let turn_b = Arc::new(crate::shared::gpu_turn::GpuTurn::new());
        let sched_b = turn_b.scheduler().unwrap();
        let health_b = EngineHealth::new();
        let counters_b = Arc::new(AsrStatsCounters::default());
        let drops_b = Arc::new(AtomicUsize::new(0));
        let (tx_b, rx_b) = tokio::sync::mpsc::channel::<AsrJob>(4);
        let (reply_b_tx, reply_b_rx) = tokio::sync::oneshot::channel();
        tx_b.try_send(AsrJob { decoded: None, req: make_req(), reply: reply_b_tx }).unwrap();
        // Close sender immediately (graceful drain: no further jobs accepted).
        drop(tx_b);

        let worker_b = {
            let turn = Arc::clone(&turn_b);
            let health = health_b.clone();
            let counters = Arc::clone(&counters_b);
            let drops = Arc::clone(&drops_b);
            std::thread::spawn(move || {
                run_asr_worker_loop(
                    rx_b,
                    std::mem::ManuallyDrop::new(DropCounter(drops)),
                    None,
                    &health,
                    &counters,
                    Some(&turn),
                    |_rt, work| work.single(|_req, is_cancelled| {
                        let mut wait = Duration::ZERO;
                        let _guard = acquire_gpu_turn(Some(&turn), &mut wait)?;
                        if is_cancelled() {
                            return Err(AsrRunError::Cancelled(CancelPhase::Queued));
                        }
                        Ok(TranscriptionOutput {
                            segments: Vec::new(),
                            text: "graceful transcript".into(),
                            language: Some("English".into()),
                            duration_seconds: 0.5,
                            prompt_tokens: 18,
                            output_tokens: 3,
                            truncated: false,
                            finish_reason: "stop".into(),
                            compute_start_ms: None,
                            compute_end_ms: None,
                        })
                    }),
                )
            })
        };

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !turn_b.has_waiters() {
            assert!(std::time::Instant::now() < deadline, "worker_b did not queue on GpuTurn");
            std::thread::yield_now();
        }
        // First offer lets the in-flight job finish; drop primary scheduler so teardown completes.
        sched_b.offer().unwrap();
        let out_b = reply_b_rx.blocking_recv().unwrap().unwrap();
        assert_eq!(out_b.text, "graceful transcript");
        drop(sched_b);
        assert!(worker_b.join().unwrap());
        assert_eq!(drops_b.load(Ordering::SeqCst), 1);
        assert!(health_b.is_healthy());
        assert_eq!(counters_b.completed.requests.load(Ordering::Relaxed), 1);
        assert_eq!(counters_b.completed.output_tokens.load(Ordering::Relaxed), 3);

        // Case C: Fatal CUDA error fails pending queued jobs with 503 and quarantines runtime!
        let health_c = EngineHealth::new();
        let counters_c = Arc::new(AsrStatsCounters::default());
        let drops_c = Arc::new(AtomicUsize::new(0));
        let (tx_c, rx_c) = tokio::sync::mpsc::channel::<AsrJob>(4);
        let (r1_tx, r1_rx) = tokio::sync::oneshot::channel();
        let (r2_tx, r2_rx) = tokio::sync::oneshot::channel();
        tx_c.try_send(AsrJob { decoded: None, req: make_req(), reply: r1_tx }).unwrap();
        tx_c.try_send(AsrJob { decoded: None, req: make_req(), reply: r2_tx }).unwrap();
        drop(tx_c);

        let retired_c = run_asr_worker_loop(
            rx_c,
            std::mem::ManuallyDrop::new(DropCounter(Arc::clone(&drops_c))),
            None,
            &health_c,
            &counters_c,
            None,
            |_rt, work| work.single(|_req, _| {
                Err(AsrRunError::StickyCudaFault {
                    code: 700,
                    detail: "simulated cuda fault".into(),
                })
            }),
        );
        assert!(!retired_c, "fatal fault must quarantine runtime instead of dropping");
        assert_eq!(drops_c.load(Ordering::SeqCst), 0);
        assert!(!health_c.is_healthy());
        assert_eq!(r1_rx.blocking_recv().unwrap().unwrap_err().kind, ErrorKind::Overloaded);
        assert_eq!(r2_rx.blocking_recv().unwrap().unwrap_err().kind, ErrorKind::Overloaded);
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
        let allow_spark_sm121 = std::env::var("QWEN3_ASR_ALLOW_SM121").as_deref() == Ok("1");

        let use_gpu_turn = std::env::var("QWEN3_ASR_TEST_GPU_TURN")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        let shared_turn = use_gpu_turn.then(|| Arc::new(crate::shared::gpu_turn::GpuTurn::new()));
        let stop_primary = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let primary_thread = shared_turn.as_ref().map(|turn| {
            let turn = Arc::clone(turn);
            let stop = Arc::clone(&stop_primary);
            std::thread::spawn(move || -> usize {
                let scheduler = turn.scheduler().expect("attach primary SchedulerTurn");
                let mut offers = 0usize;
                while !stop.load(Ordering::Acquire) {
                    if turn.has_waiters() {
                        scheduler.offer().expect("primary SchedulerTurn::offer failed");
                        offers += 1;
                    } else {
                        std::thread::sleep(std::time::Duration::from_millis(1));
                    }
                }
                offers
            })
        });

        let sidecar = spawn_in_process_asr_sidecar(InProcessAsrSidecarSpec {
            snapshot,
            native_lib,
            device,
            model_id: DEFAULT_MODEL_ID.into(),
            aliases: vec!["qwen3-asr".into(), "whisper-1".into()],
            pool_tokens: DEFAULT_POOL_TOKENS,
            max_new_tokens: DEFAULT_MAX_NEW_TOKENS,
            gpu_turn: shared_turn.clone(),
            allow_spark_sm121,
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
            stream: Default::default(),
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
        let en_text = en_json["text"].as_str().unwrap().to_owned();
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
            stream: Default::default(),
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
            stream: Default::default(),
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
            audio_bytes: en_bytes.clone(),
            format: cuteafd_loader_io::media::audio::AudioFormat::Wav,
            filename: Some("qwen_asr_en.wav".into()),
            model: "qwen3-asr".into(),
            language: Some("en".into()),
            prompt: None,
            temperature: 0.0,
            stream: Default::default(),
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

        // 5. Audit #4774 #2: 3 s digital silence with forced English returns empty text (zero hallucination).
        let silence_wav = make_mono_pcm16_wav(16_000, &vec![0i16; 16_000 * 3]);
        let sil_resp = cuteafd_api::audio_transcriptions::execute_transcription(
            &entry.model_id,
            Arc::clone(&backend),
            TranscriptionRequest {
                audio_bytes: silence_wav,
                format: cuteafd_loader_io::media::audio::AudioFormat::Wav,
                filename: Some("silence.wav".into()),
                model: "qwen3-asr".into(),
                language: Some("en".into()),
                prompt: None,
                temperature: 0.0,
                stream: Default::default(),
                response_format: cuteafd_api::audio_transcriptions::TranscriptionResponseFormat::Json,
            },
            None,
        )
        .await;
        assert_eq!(sil_resp.status(), axum::http::StatusCode::OK);
        let sil_body = axum::body::to_bytes(sil_resp.into_body(), 1 << 20).await.unwrap();
        let sil_json: Value = serde_json::from_slice(&sil_body).unwrap();
        assert_eq!(sil_json["text"].as_str().unwrap(), "");

        // 6. Audit #4774 #3: short < 0.5 s speech clip (0.3 s) pads to 8,000 samples and runs cleanly on GPU.
        let en_16k = decode_asr_16k(
            &en_bytes,
            cuteafd_loader_io::media::audio::AudioFormat::Wav,
            AudioDecodeLimits::default(),
        )
        .unwrap();
        let short_slice: Vec<i16> = en_16k[..4_800]
            .iter()
            .map(|&s| (s * 32767.0).clamp(-32768.0, 32767.0).round() as i16)
            .collect();
        let short_wav = make_mono_pcm16_wav(16_000, &short_slice);
        let short_resp = cuteafd_api::audio_transcriptions::execute_transcription(
            &entry.model_id,
            Arc::clone(&backend),
            TranscriptionRequest {
                audio_bytes: short_wav,
                format: cuteafd_loader_io::media::audio::AudioFormat::Wav,
                filename: Some("short_300ms.wav".into()),
                model: "qwen3-asr".into(),
                language: Some("en".into()),
                prompt: None,
                temperature: 0.0,
                stream: Default::default(),
                response_format: cuteafd_api::audio_transcriptions::TranscriptionResponseFormat::Json,
            },
            None,
        )
        .await;
        assert_eq!(short_resp.status(), axum::http::StatusCode::OK);

        // 7. In-process /v1/realtime Transcriber path (24 kHz PCM16 -> SidecarTranscriber -> Qwen3-ASR, zero HTTP hop).
        let en_24k = cuteafd_loader_io::media::audio::decode_at_rate(
            &en_bytes,
            cuteafd_loader_io::media::audio::AudioFormat::Wav,
            AudioDecodeLimits::default(),
            24_000,
        )
        .unwrap();
        let mut en_24k_pcm16 = Vec::with_capacity(en_24k.len() * 2);
        for s in en_24k {
            let q = (s * 32767.0).clamp(-32768.0, 32767.0).round() as i16;
            en_24k_pcm16.extend_from_slice(&q.to_le_bytes());
        }
        let sidecar_router =
            Arc::new(cuteafd_api::sidecar::SidecarRouter::new(vec![entry.clone()]).unwrap());
        let transcriber = sidecar_router
            .realtime_transcriber(None, true)
            .expect("SidecarRouter must expose realtime Transcriber");
        let (_cancel_tx, cancel_rx) = tokio::sync::watch::channel(false);
        let mut rt_stream = transcriber
            .transcribe_stream(cuteafd_api::gateway::TranscriptionRequest {
                item_id: "item_live_en".into(),
                format: "pcm16".into(),
                audio: en_24k_pcm16,
                model: Some("whisper-1".into()),
                language: Some("en".into()),
                prompt: None,
                cancel: cancel_rx,
                usage: None,
            })
            .await
            .expect("in-process realtime transcribe_stream failed");
        let rt_ev = cuteafd_api::gateway::realtime::audio::next_transcript_event(&mut rt_stream)
            .await
            .expect("missing Completed event")
            .expect("realtime transcription error");
        match rt_ev {
            cuteafd_api::gateway::TranscriptEvent::Completed { text, language, truncated } => {
                eprintln!("[RUST LIVE REALTIME 24K->16K] lang={language:?} truncated={truncated} text={text:?}");
                assert!(!truncated);
                assert_eq!(language.as_deref(), Some("English"));
                assert!(
                    text.to_ascii_lowercase().contains("quilter") || text.len() > 20,
                    "unexpected realtime transcript: {text:?}"
                );
            }
            other => panic!("unexpected realtime transcript event: {other:?}"),
        }

        let stats_after = entry.stats.as_ref().unwrap()();
        assert_eq!(stats_after["requests"], 6);
        assert_eq!(stats_after["truncated_requests"], 0);
        assert_eq!(stats_after["memory"]["other_bytes"], 0);

        drop(transcriber);
        drop(sidecar_router);
        drop(backend);
        drop(entry);
        drop(sidecar);
        stop_primary.store(true, Ordering::Release);
        if let Some(handle) = primary_thread {
            let offers = handle.join().expect("primary SchedulerTurn thread panicked");
            eprintln!("[RUST LIVE GPU_TURN] primary completed {offers} clean SchedulerTurn::offer() handoffs");
            assert!(offers >= 4, "expected multiple GpuTurn handoffs across real encode/prefill/decode bursts (got {offers})");
        }
    }

    #[tokio::test]
    #[ignore = "requires live --sidecar-only cuteafd worker (set QWEN3_ASR_LIVE_PEER, QWEN3_ASR_LIVE_AUTH_FILE, QWEN3_ASR_LIVE_PLAN_HASH, QWEN3_ASR_EN_WAV, QWEN3_ASR_ZH_WAV)"]
    async fn qwen3_asr_live_sidecar_only_worker_loopback_sm121() -> Result<()> {
        let peer: SocketAddr = std::env::var("QWEN3_ASR_LIVE_PEER")
            .expect("set QWEN3_ASR_LIVE_PEER")
            .parse()?;
        let auth_file = PathBuf::from(
            std::env::var("QWEN3_ASR_LIVE_AUTH_FILE").expect("set QWEN3_ASR_LIVE_AUTH_FILE"),
        );
        let plan_hash_hex =
            std::env::var("QWEN3_ASR_LIVE_PLAN_HASH").expect("set QWEN3_ASR_LIVE_PLAN_HASH");
        let plan_hash = parse_hex_32(&plan_hash_hex)?;
        let en_wav = PathBuf::from(
            std::env::var("QWEN3_ASR_EN_WAV").expect("set QWEN3_ASR_EN_WAV"),
        );
        let zh_wav = PathBuf::from(
            std::env::var("QWEN3_ASR_ZH_WAV").expect("set QWEN3_ASR_ZH_WAV"),
        );
        let report_path = std::env::var("QWEN3_ASR_LOOPBACK_REPORT")
            .ok()
            .map(PathBuf::from);
        let secret = SidecarAuthSecret::load_from_file(&auth_file)?;

        let remote = connect_remote_spark_asr_sidecar(RemoteSparkAsrSpec {
            peer,
            secret: secret.clone(),
            plan_hash,
            spark_rank: 0,
            model_id: DEFAULT_MODEL_ID.into(),
            aliases: vec!["qwen3-asr".into(), "whisper-1".into()],
            pool_tokens: DEFAULT_POOL_TOKENS,
            max_new_tokens: DEFAULT_MAX_NEW_TOKENS,
            deduction_bytes: None,
            native_ledger_bytes: None,
            blas_bytes: None,
            sidecar_only: true,
            dedicated: true,
            placement_reason: "kakapo SM121 --sidecar-only loopback qualification".into(),
            health_poll_interval: Duration::from_secs(5),
            probe_settling_timeout: DEFAULT_PROBE_SETTLING_TIMEOUT,
            install_process_deductions: false,
        })
        .await?;

        assert!(remote.is_healthy(), "live remote sidecar not healthy");
        let probe = remote.probe().clone();
        assert!(probe.sidecar_only, "expected sidecar_only == true");
        assert_eq!(probe.plan_hash, plan_hash_hex);
        assert_eq!(probe.sidecar_ledgers.len(), 1);
        assert_eq!(probe.sidecar_ledgers[0].other_bytes, 0);
        let rec = remote
            .reconcile_report()
            .expect("missing reconcile_sidecar_only_sample report")
            .clone();
        assert_eq!(rec.other_bytes, 0, "other_bytes must be 0");

        let entry = remote.entry();
        let backend = entry.asr_backend.clone().expect("ASR backend missing");

        // 1. Live CAFDSC03 HMAC RPC English WAV transcription
        let en_bytes = std::fs::read(&en_wav)?;
        let t_en = Instant::now();
        let en_resp = cuteafd_api::audio_transcriptions::execute_transcription(
            &entry.model_id,
            Arc::clone(&backend),
            TranscriptionRequest {
                audio_bytes: en_bytes.clone(),
                format: AudioFormat::Wav,
                filename: Some("qwen_asr_en.wav".into()),
                model: "qwen3-asr".into(),
                language: None,
                prompt: None,
                temperature: 0.0,
                stream: Default::default(),
                response_format: cuteafd_api::audio_transcriptions::TranscriptionResponseFormat::Json,
            },
            None,
        )
        .await;
        let en_wall_ms = t_en.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(en_resp.status(), axum::http::StatusCode::OK);
        assert_eq!(en_resp.headers().get("x-cuteafd-truncated").unwrap(), "false");
        assert_eq!(en_resp.headers().get("x-cuteafd-finish-reason").unwrap(), "stop");
        let en_body = axum::body::to_bytes(en_resp.into_body(), 1 << 20).await?;
        let en_json: Value = serde_json::from_slice(&en_body)?;
        let en_text = en_json["text"].as_str().unwrap().to_owned();
        eprintln!("[CAFDSC03 LOOPBACK EN] ({en_wall_ms:.1} ms) {en_text:?}");
        assert!(
            en_text.to_ascii_lowercase().contains("mister quilter")
                || en_text.to_ascii_lowercase().contains("quilter")
                || en_text.len() > 20,
            "unexpected English loopback transcript: {en_text:?}"
        );

        // 2. Live CAFDSC03 HMAC RPC Chinese WAV transcription
        let zh_bytes = std::fs::read(&zh_wav)?;
        let t_zh = Instant::now();
        let zh_resp = cuteafd_api::audio_transcriptions::execute_transcription(
            &entry.model_id,
            Arc::clone(&backend),
            TranscriptionRequest {
                audio_bytes: zh_bytes,
                format: AudioFormat::Wav,
                filename: Some("qwen_asr_zh.wav".into()),
                model: "qwen3-asr".into(),
                language: None,
                prompt: None,
                temperature: 0.0,
                stream: Default::default(),
                response_format: cuteafd_api::audio_transcriptions::TranscriptionResponseFormat::Json,
            },
            None,
        )
        .await;
        let zh_wall_ms = t_zh.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(zh_resp.status(), axum::http::StatusCode::OK);
        assert_eq!(zh_resp.headers().get("x-cuteafd-truncated").unwrap(), "false");
        let zh_body = axum::body::to_bytes(zh_resp.into_body(), 1 << 20).await?;
        let zh_json: Value = serde_json::from_slice(&zh_body)?;
        let zh_text = zh_json["text"].as_str().unwrap().to_owned();
        eprintln!("[CAFDSC03 LOOPBACK ZH] ({zh_wall_ms:.1} ms) {zh_text:?}");
        assert!(
            zh_text.chars().any(|c| ('\u{4e00}'..='\u{9fff}').contains(&c)),
            "expected CJK characters in Chinese loopback transcript: {zh_text:?}"
        );

        // 3. Corrupt audio returns HTTP 400 on coordinator before touching Spark, worker stays healthy.
        let bad_resp = cuteafd_api::audio_transcriptions::execute_transcription(
            &entry.model_id,
            Arc::clone(&backend),
            TranscriptionRequest {
                audio_bytes: b"RIFF\x10\x00\x00\x00WAVEcorrupt-payload".to_vec(),
                format: AudioFormat::Wav,
                filename: Some("corrupt.wav".into()),
                model: "qwen3-asr".into(),
                language: None,
                prompt: None,
                temperature: 0.0,
                stream: Default::default(),
                response_format: cuteafd_api::audio_transcriptions::TranscriptionResponseFormat::Json,
            },
            None,
        )
        .await;
        assert_eq!(bad_resp.status(), axum::http::StatusCode::BAD_REQUEST);
        assert!(remote.is_healthy());

        // 4. Forced-English parity + authenticated HEALTH check.
        let forced_resp = cuteafd_api::audio_transcriptions::execute_transcription(
            &entry.model_id,
            Arc::clone(&backend),
            TranscriptionRequest {
                audio_bytes: en_bytes,
                format: AudioFormat::Wav,
                filename: Some("qwen_asr_en.wav".into()),
                model: "qwen3-asr".into(),
                language: Some("en".into()),
                prompt: None,
                temperature: 0.0,
                stream: Default::default(),
                response_format: cuteafd_api::audio_transcriptions::TranscriptionResponseFormat::Json,
            },
            None,
        )
        .await;
        assert_eq!(forced_resp.status(), axum::http::StatusCode::OK);
        let forced_body = axum::body::to_bytes(forced_resp.into_body(), 1 << 20).await?;
        let forced_json: Value = serde_json::from_slice(&forced_body)?;
        assert_eq!(forced_json["text"].as_str().unwrap(), en_text);

        let raw_client = SidecarRpcClient::new(peer, secret, plan_hash);
        let health = raw_client.health().await?;
        assert!(health.ok && health.plan_hash == plan_hash_hex);
        let post_probe = raw_client.probe().await?;
        assert_eq!(post_probe.sidecar_ledgers[0].other_bytes, 0);

        let stats = (entry.stats.as_ref().unwrap())();
        assert_eq!(stats["requests"], 3);
        assert_eq!(stats["truncated_requests"], 0);
        assert_eq!(stats["memory"]["other_bytes"], 0);

        let summary = json!({
            "verdict": "PASS",
            "peer": peer.to_string(),
            "plan_hash": plan_hash_hex,
            "probe_initial": probe,
            "probe_post_requests": post_probe,
            "health_post_requests": health,
            "reconcile_sidecar_only": {
                "witness": rec.witness,
                "interval1_consumed_bytes": rec.interval1_consumed_bytes,
                "remaining_free_bytes": rec.remaining_free_bytes,
                "other_bytes": rec.other_bytes,
            },
            "transcriptions": {
                "en": { "text": en_text, "wall_ms": en_wall_ms },
                "zh": { "text": zh_text, "wall_ms": zh_wall_ms },
                "forced_en_matches_auto_en": true,
                "corrupt_wav_status": 400,
            },
            "stats": stats,
        });
        eprintln!("[CAFDSC03 LOOPBACK SUMMARY] {}", serde_json::to_string_pretty(&summary)?);
        if let Some(path) = report_path {
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::write(&path, serde_json::to_string_pretty(&summary)?)?;
        }
        Ok(())
    }

    #[test]
    fn sm121_device_validation_accepts_spark_gb10_and_refuses_other_integrated_gpus() {
        // Discrete RTX GPU: always accepted.
        assert!(validate_asr_cuda_device(1, 0, 12, 0, false, 0).is_ok());
        assert!(validate_asr_cuda_device(1, 0, 12, 0, true, 0).is_ok());
        // SM121 GB10 Spark: accepted ONLY in Spark sidecar mode.
        assert!(validate_asr_cuda_device(1, 1, 12, 1, true, 0).is_ok());
        assert!(validate_asr_cuda_device(1, 1, 12, 1, false, 0).is_err());
        // Non-SM121 integrated GPUs (e.g., Jetson Orin SM87 / Tegra): refused even in Spark mode!
        assert!(validate_asr_cuda_device(1, 1, 8, 7, true, 0).is_err());
        assert!(validate_asr_cuda_device(1, 1, 12, 0, true, 0).is_err());
        // No CUDA available: refused.
        assert!(validate_asr_cuda_device(0, 0, 12, 0, false, 0).is_err());
    }

    struct MockAsrAudio {
        cancel_after_encode: Option<Arc<AtomicBool>>,
        encode_calls: usize,
        inject_error: Option<fn() -> Qwen3AsrError>,
        panic_in_encode: bool,
    }

    struct MockAsrDecoder {
        cancel_after_prefill: Option<Arc<AtomicBool>>,
        cancel_after_decode_step: Option<(usize, Arc<AtomicBool>)>,
        prefill_calls: usize,
        decode_calls: usize,
        reservations: Vec<(Vec<i32>, usize)>,
        widths: Vec<usize>,
        fault_at_four: bool,
        recoverable_at_call: Option<usize>,
        cancel_at_four: Option<tokio::sync::oneshot::Receiver<Result<TranscriptionOutput, GatewayError>>>,
    }

    impl MockAsrAudio {
        fn new() -> Self {
            Self {
                cancel_after_encode: None,
                encode_calls: 0,
                inject_error: None,
                panic_in_encode: false,
            }
        }
    }

    impl MockAsrDecoder {
        fn new() -> Self {
            Self {
                cancel_after_prefill: None,
                cancel_after_decode_step: None,
                prefill_calls: 0,
                decode_calls: 0,
                reservations: Vec::new(),
                widths: Vec::new(),
                fault_at_four: false,
                recoverable_at_call: None,
                cancel_at_four: None,
            }
        }
    }

    impl AsrAudioOps for MockAsrAudio {
        type Encoded<'a> = usize;

        fn encode_audio(&mut self, pcm_16k: &[f32]) -> Result<usize, Qwen3AsrError> {
            self.encode_calls += 1;
            if self.panic_in_encode {
                panic!("simulated panic in AuT encode");
            }
            if let Some(f) = self.inject_error {
                return Err(f());
            }
            if let Some(flag) = &self.cancel_after_encode {
                flag.store(true, Ordering::Release);
            }
            let mel = mel_frames_for_samples(pcm_16k.len());
            Ok(output_tokens_for_mel_frames(mel))
        }

        fn encoded_token_count<'a>(encoded: &Self::Encoded<'a>) -> usize
        where
            Self: 'a,
        {
            *encoded
        }
    }

    impl AsrDecoderOps<MockAsrAudio> for MockAsrDecoder {
        fn prefill(
            &mut self,
            _token_ids: &[u32],
            _encoded: &usize,
            _page_table: &[i32],
            _logits_out: Option<&mut [f32]>,
        ) -> Result<u32, Qwen3AsrError> {
            self.reservations.push((_page_table.to_vec(), _token_ids.len()));
            self.prefill_calls += 1;
            if let Some(flag) = &self.cancel_after_prefill {
                flag.store(true, Ordering::Release);
            }
            Ok(b'A' as u32)
        }

        fn decode_one(
            &mut self,
            _token_id: u32,
            _pos: i32,
            _page_table: &[i32],
            _logits_out: Option<&mut [f32]>,
        ) -> Result<u32, Qwen3AsrError> {
            self.decode_calls += 1;
            if let Some((step, flag)) = &self.cancel_after_decode_step {
                if self.decode_calls == *step {
                    flag.store(true, Ordering::Release);
                }
            }
            if self.decode_calls >= 5 {
                Ok(TOKEN_IM_END)
            } else {
                Ok(b'B' as u32)
            }
        }
    }

    impl batch::BatchDecoder for MockAsrDecoder {
        fn step(
            &mut self,
            ids: &[u32],
            pos: &[i32],
            tables: &[i32],
            next: &mut [u32],
        ) -> Result<(), Qwen3AsrError> {
            self.widths.push(ids.len());
            if self.recoverable_at_call == Some(self.widths.len()) {
                return Err(Qwen3AsrError::Native(2));
            }
            if ids.len() == 4 {
                drop(self.cancel_at_four.take());
            }
            if self.fault_at_four && ids.len() == 4 {
                return Err(Qwen3AsrError::Native(700));
            }
            let mut used = std::collections::HashSet::new();
            for (i, table) in tables.chunks_exact(tables.len() / ids.len()).enumerate() {
                let (row, (pages, prompt)) = self
                    .reservations
                    .iter()
                    .enumerate()
                    .rev()
                    .find(|(_, (pages, _))| pages[0] == table[0])
                    .unwrap();
                assert_eq!(pages, &table[..pages.len()]);
                assert!(pages.iter().all(|&p| (0..128).contains(&p) && used.insert(p)));
                let step = pos[i] as usize - prompt;
                assert_eq!(ids[i], if step == 0 { b'A' } else { b'B' + row as u8 } as u32);
                next[i] = if step + 1 == [8, 4, 2, 3][row] {
                    TOKEN_IM_END
                } else {
                    (b'B' + row as u8) as u32
                };
            }
            Ok(())
        }
    }

    type TestAsrReply = tokio::sync::oneshot::Receiver<Result<TranscriptionOutput, GatewayError>>;

    fn queue_batch_request(tx: &tokio::sync::mpsc::Sender<AsrJob>, index: usize, sampled: bool) -> TestAsrReply {
        let (reply, receiver) = tokio::sync::oneshot::channel();
        let level = if sampled { -90.0 } else { -24.0 };
        let req = TranscriptionRequest {
            audio_bytes: make_mono_pcm16_wav(16_000, &make_sine_pcm16_dbfs(16_000, 500, level)),
            format: AudioFormat::Wav,
            filename: None,
            model: DEFAULT_MODEL_ID.into(),
            language: None,
            prompt: Some("a".repeat(index * 69)),
            temperature: if sampled { 0.5 } else { 0.0 },
            stream: Default::default(),
            response_format: cuteafd_api::audio_transcriptions::TranscriptionResponseFormat::Json,
        };
        tx.try_send(AsrJob {
            decoded: None,
            req,
            reply,
        })
        .unwrap();
        receiver
    }

    // Place a sampled clip between greedy requests. The near-silence path
    // completes it deterministically once the serial runner takes ownership.
    fn run_four_queued(sampled: usize, fail_at: Option<usize>) -> Vec<Result<TranscriptionOutput, GatewayError>> {
        let tokenizer = test_qwen2_tokenizer();
        let cfg = test_ckpt_cfg();
        let pages: Vec<_> = (0..128).collect();
        let health = EngineHealth::new();
        let counters = AsrStatsCounters::default();
        let (tx, rx) = tokio::sync::mpsc::channel(4);
        let replies: Vec<_> = (0..4)
            .map(|i| queue_batch_request(&tx, i, i == sampled))
            .collect();
        drop(tx);

        let mut audio = MockAsrAudio::new();
        let mut decoder = MockAsrDecoder::new();
        decoder.recoverable_at_call = fail_at;
        let mut heads = Vec::new();
        let retired = run_asr_worker_loop(
            rx,
            std::mem::ManuallyDrop::new(()),
            None,
            &health,
            &counters,
            None,
            |_, work| {
                let index = work.jobs[0].req.prompt.as_ref().unwrap().len() / 69;
                heads.push((index, work.rx.len()));
                if batch::run(work, &mut audio, &mut decoder, &tokenizer, &cfg, &pages, 7)? {
                    return Ok(());
                }
                let (pcm, _) = work.jobs[0].take_upload(8192)?;
                work.single(|req, cancelled| {
                    let (out, _) = run_single_transcription_pcm(
                        &mut audio,
                        &mut decoder,
                        &tokenizer,
                        &cfg,
                        &pages,
                        &mut [],
                        &mut 1,
                        8192,
                        7,
                        None,
                        &pcm,
                        None,
                        req.prompt.as_deref(),
                        req.temperature,
                        &AtomicBool::new(false),
                        cancelled,
                        false,
                    )?;
                    Ok(out)
                })
            },
        );
        assert!(retired && health.is_healthy());
        assert_eq!(
            heads,
            [(0, 3), (sampled, 3 - sampled), (sampled + 1, 2 - sampled)]
        );
        if fail_at.is_some() {
            assert_eq!(&decoder.widths[..3], &[1, 2, 2]);
        }
        let results: Vec<_> = replies
            .into_iter()
            .map(|rx| rx.blocking_recv().expect("worker dropped queued reply"))
            .collect();
        assert_eq!(
            counters.completed.requests.load(Ordering::Relaxed),
            results.iter().filter(|r| r.is_ok()).count() as u64
        );
        results
    }

    #[test]
    fn batch_defers_only_the_second_job_ahead_of_two_queued_requests() {
        let results = run_four_queued(1, None);
        let texts: Vec<_> = results
            .iter()
            .map(|r| r.as_ref().unwrap().text.as_str())
            .collect();
        assert_eq!(texts, ["ABBBBBB", "", "ACCC", "AD"]);
    }

    #[test]
    fn recoverable_batch_error_rejects_only_submitted_rows_then_resumes_fifo() {
        // At the third call rows 0 and 1 share a launch, job 2 is deferred,
        // and job 3 remains in the channel.
        let results = run_four_queued(2, Some(3));
        for result in &results[..2] {
            let err = result.as_ref().unwrap_err();
            assert_eq!(err.kind, ErrorKind::Overloaded);
            assert_eq!(err.retry_after.as_ref().unwrap(), "1");
            assert!(err.code.is_none());
            assert!(err.message.contains("decoder batch failed (non-sticky)"));
        }
        assert_eq!(results[2].as_ref().unwrap().text, "");
        assert_eq!(results[3].as_ref().unwrap().text, "AD");
    }

    #[test]
    fn batch_compacts_disjoint_rows_and_quarantines_all_live_jobs_on_fault() {
        let tokenizer = test_qwen2_tokenizer();
        let cfg = test_ckpt_cfg();
        let pages: Vec<_> = (0..128).collect();
        // The five-page case forces FIFO deferral, decoded upload reuse, and page recycling.
        for (fault, cancel, capacity) in [
            (false, false, 128),
            (true, false, 128),
            (false, true, 128),
            (false, false, 5),
        ] {
            let health = EngineHealth::new();
            let counters = AsrStatsCounters::default();
            let (tx, rx) = tokio::sync::mpsc::channel(5);
            let mut replies = Vec::new();
            for index in 0..(if fault { 5 } else { 4 }) {
                replies.push(queue_batch_request(&tx, index, false));
            }
            drop(tx);
            let mut audio = MockAsrAudio::new();
            let mut decoder = MockAsrDecoder::new();
            decoder.fault_at_four = fault;
            if cancel {
                decoder.cancel_at_four = replies.pop();
            }
            let retired = run_asr_worker_loop(
                rx,
                std::mem::ManuallyDrop::new(()),
                None,
                &health,
                &counters,
                None,
                |_, work| {
                    assert!(batch::run(
                        work,
                        &mut audio,
                        &mut decoder,
                        &tokenizer,
                        &cfg,
                        &pages[..capacity],
                        7
                    )?);
                    Ok(())
                },
            );
            assert_eq!(retired, !fault);
            assert_eq!(health.is_healthy(), !fault);
            assert_eq!(decoder.prefill_calls, 4);
            if capacity == 128 {
                assert_eq!(&decoder.widths[..4], &[1, 2, 3, 4]);
            } else {
                assert_eq!(decoder.widths.iter().max(), Some(&2));
            }
            assert_eq!(
                counters.completed.requests.load(Ordering::Relaxed),
                if fault { 0 } else { replies.len() as u64 }
            );
            for (i, reply) in replies.into_iter().enumerate() {
                let res = reply.blocking_recv().unwrap();
                if fault {
                    assert_eq!(res.unwrap_err().kind, ErrorKind::Overloaded);
                } else {
                    let out = res.unwrap();
                    assert_eq!(out.text, ["ABBBBBB", "ACCC", "AD", "AEE"][i]);
                    assert_eq!(out.truncated, i == 0);
                    assert_eq!(out.segments.len(), 1);
                    assert_eq!(out.segments[0].text, out.text);
                }
            }
        }
    }

    fn test_ckpt_cfg() -> Qwen3AsrCheckpointConfig {
        Qwen3AsrCheckpointConfig {
            rms_eps: 1e-6,
            rope_theta: 1e6,
            eos_token_ids: vec![TOKEN_ENDOFTEXT, TOKEN_IM_END],
            tie_word_embeddings: true,
        }
    }

    #[test]
    fn four_phase_cancellation_checks_inside_transcription_runner() {
        let tok = test_qwen2_tokenizer();
        let cfg = test_ckpt_cfg();
        let page_table: Vec<i32> = (0..128).collect();
        let mut logits = vec![0.0f32; 16];
        let mut rng = 1u64;
        let pcm = vec![0.1f32; 16_000];

        // 1. Pre-encode (queued) cancel -> 0 GPU work launched.
        {
            let mut audio = MockAsrAudio::new();
            let mut dec = MockAsrDecoder::new();
            let cancelled = AtomicBool::new(true);
            let err = run_single_transcription_pcm(
                &mut audio, &mut dec, &tok, &cfg, &page_table, &mut logits, &mut rng,
                8192, 64, None, &pcm, Some("en"), None, 0.0, &cancelled, || false, false,
            ).unwrap_err();
            assert!(matches!(err, AsrRunError::Cancelled(CancelPhase::Queued)));
            assert_eq!(audio.encode_calls, 0);
        }

        // 2. Post-encode cancel -> caught immediately after AuT encode (prefill_calls == 0).
        {
            let cancelled = Arc::new(AtomicBool::new(false));
            let mut audio = MockAsrAudio::new();
            let mut dec = MockAsrDecoder::new();
            audio.cancel_after_encode = Some(Arc::clone(&cancelled));
            let err = run_single_transcription_pcm(
                &mut audio, &mut dec, &tok, &cfg, &page_table, &mut logits, &mut rng,
                8192, 64, None, &pcm, Some("en"), None, 0.0, &cancelled, || false, false,
            ).unwrap_err();
            assert!(matches!(err, AsrRunError::Cancelled(CancelPhase::PostEncode)));
            assert_eq!(audio.encode_calls, 1);
            assert_eq!(dec.prefill_calls, 0);
        }

        // 3. Post-prefill cancel -> caught immediately after prefill (decode_calls == 0).
        {
            let cancelled = Arc::new(AtomicBool::new(false));
            let mut audio = MockAsrAudio::new();
            let mut dec = MockAsrDecoder::new();
            dec.cancel_after_prefill = Some(Arc::clone(&cancelled));
            let err = run_single_transcription_pcm(
                &mut audio, &mut dec, &tok, &cfg, &page_table, &mut logits, &mut rng,
                8192, 64, None, &pcm, Some("en"), None, 0.0, &cancelled, || false, false,
            ).unwrap_err();
            assert!(matches!(err, AsrRunError::Cancelled(CancelPhase::PostPrefill)));
            assert_eq!(audio.encode_calls, 1);
            assert_eq!(dec.prefill_calls, 1);
            assert_eq!(dec.decode_calls, 0);
        }

        // 4. Mid-decode cancel -> stops before step 3 after 2 decode steps.
        {
            let cancelled = Arc::new(AtomicBool::new(false));
            let mut audio = MockAsrAudio::new();
            let mut dec = MockAsrDecoder::new();
            dec.cancel_after_decode_step = Some((2, Arc::clone(&cancelled)));
            let err = run_single_transcription_pcm(
                &mut audio, &mut dec, &tok, &cfg, &page_table, &mut logits, &mut rng,
                8192, 64, None, &pcm, Some("en"), None, 0.0, &cancelled, || false, false,
            ).unwrap_err();
            assert!(matches!(err, AsrRunError::Cancelled(CancelPhase::MidDecode)));
            assert_eq!(dec.decode_calls, 2);
        }
    }

    #[test]
    fn split_fault_classification_and_idle_worker_fatal_wake() {
        let tok = test_qwen2_tokenizer();
        let cfg = test_ckpt_cfg();
        let page_table: Vec<i32> = (0..128).collect();
        let mut logits = vec![0.0f32; 16];
        let mut rng = 1u64;
        let pcm = vec![0.1f32; 16_000];
        let cancelled = AtomicBool::new(false);

        // 1. Pre-launch allocation failure injection -> Recoverable (503), zero GPU calls.
        {
            let mut audio = MockAsrAudio::new();
            let mut dec = MockAsrDecoder::new();
            let err = run_single_transcription_pcm(
                &mut audio, &mut dec, &tok, &cfg, &page_table, &mut logits, &mut rng,
                8192, 64, None, &pcm, Some("en"), None, 0.0, &cancelled, || false, true,
            ).unwrap_err();
            assert!(matches!(err, AsrRunError::Recoverable(_)), "{err:?}");
            assert_eq!(audio.encode_calls, 0);
        }

        // 2. Caught panic inside compute -> Recoverable (503), worker not poisoned.
        {
            let mut audio = MockAsrAudio::new();
            let mut dec = MockAsrDecoder::new();
            audio.panic_in_encode = true;
            let err = run_single_transcription_pcm(
                &mut audio, &mut dec, &tok, &cfg, &page_table, &mut logits, &mut rng,
                8192, 64, None, &pcm, Some("en"), None, 0.0, &cancelled, || false, false,
            ).unwrap_err();
            assert!(matches!(err, AsrRunError::Recoverable(msg) if msg.contains("panic")));
        }

        // 3. Non-sticky CUDA OOM (code 2) -> Recoverable (503), NOT StickyCudaFault.
        {
            let mut audio = MockAsrAudio::new();
            let mut dec = MockAsrDecoder::new();
            audio.inject_error = Some(|| Qwen3AsrError::Native(2));
            let err = run_single_transcription_pcm(
                &mut audio, &mut dec, &tok, &cfg, &page_table, &mut logits, &mut rng,
                8192, 64, None, &pcm, Some("en"), None, 0.0, &cancelled, || false, false,
            ).unwrap_err();
            assert!(matches!(err, AsrRunError::Recoverable(_)), "{err:?}");
        }

        // 4. Sticky CUDA fault (code 700) -> StickyCudaFault + WorkerFatalWake wakes idle loop!
        {
            let mut audio = MockAsrAudio::new();
            let mut dec = MockAsrDecoder::new();
            audio.inject_error = Some(|| Qwen3AsrError::Failure(anyhow::Error::new(Qwen3AsrError::Native(700))));
            let err = run_single_transcription_pcm(
                &mut audio, &mut dec, &tok, &cfg, &page_table, &mut logits, &mut rng,
                8192, 64, None, &pcm, Some("en"), None, 0.0, &cancelled, || false, false,
            ).unwrap_err();
            assert!(matches!(err, AsrRunError::StickyCudaFault { code: 700, .. }), "{err:?}");

            let wake = WorkerFatalWake::new();
            let idle_wake = wake.clone();
            let idle_thread = std::thread::spawn(move || idle_wake.wait_for_fatal());
            std::thread::sleep(Duration::from_millis(10));
            wake.notify_fatal("fatal sticky CUDA fault in sidecar/qwen3-asr on spark2: code 700");
            let reason = idle_thread.join().unwrap();
            assert!(reason.contains("sidecar/qwen3-asr on spark2"));
            assert!(reason.contains("code 700"));
            assert!(wake.check_fatal().is_err());
        }
    }

    fn make_pcm16_wav(sample_rate: u32, channels: u16, frames: usize) -> Vec<u8> {
        let data_bytes = (frames * usize::from(channels) * 2) as u32;
        let riff_size = 36 + data_bytes;
        let byte_rate = sample_rate * u32::from(channels) * 2;
        let block_align = channels * 2;
        let mut out = Vec::with_capacity(44 + data_bytes as usize);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&riff_size.to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes()); // PCM
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&sample_rate.to_le_bytes());
        out.extend_from_slice(&byte_rate.to_le_bytes());
        out.extend_from_slice(&block_align.to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_bytes.to_le_bytes());
        for i in 0..frames {
            let v = ((i as f32 * 0.05).sin() * 12000.0) as i16;
            for _ in 0..channels {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        out
    }

    struct LoopbackRemoteAsrHandler {
        plan_hash_hex: String,
        rank: usize,
        hold: Arc<AtomicBool>,
        last_received_samples: Arc<AtomicU64>,
    }

    impl SidecarRpcHandler for LoopbackRemoteAsrHandler {
        fn probe(&self) -> Result<SidecarProbeResponse> {
            let gb10 = 130_594_156_544u64;
            let pre_free = 120u64 << 30;
            let native = cuteafd_loader_plan::plan::sidecar::qwen3_asr_native_ledger_bytes(8_192)?;
            let post_free = pre_free - native;
            Ok(SidecarProbeResponse {
                plan_hash: self.plan_hash_hex.clone(),
                rank: self.rank,
                world: 1,
                sidecar_only: true,
                preweight: PreweightMemorySample {
                    rank: self.rank,
                    world: 1,
                    session_id: 0xbeef_1290,
                    device_id: 0,
                    device_name: "NVIDIA GB10".into(),
                    arch: "sm_121".into(),
                    sm_major: 12,
                    sm_minor: 1,
                    phase: cuteafd_transport::worker_selection::PreweightSamplePhase::PostMediaPreweight,
                    physical_bytes: gb10,
                    free_bytes: post_free,
                    pre_media_free_bytes: Some(pre_free),
                    media_reserved_bytes: native,
                    source: "loopback spark0".into(),
                },
                sidecar_ledgers: vec![SidecarLedgerReport {
                    sidecar: "qwen3-asr".into(),
                    device: 0,
                    weights_bytes: 1_564_852_480,
                    kv_bytes: 939_524_096,
                    workspace_bytes: native - 1_564_852_480 - 939_524_096,
                    graphs_bytes: 0,
                    other_bytes: 0,
                    pool_tokens: 8_192,
                    served_context: 8_192,
                    rpc_buffer_cap_bytes: ASR_BYTE_SEMAPHORE_CAP as u64,
                }],
                process_rss_bytes: 4_500_000_000,
                models: vec![SidecarModelMetadata {
                    kind: "qwen3-asr".into(),
                    model_id: DEFAULT_MODEL_ID.into(),
                    pool_tokens: 8_192,
                    max_new_tokens: 512,
                    tied_weights: true,
                    ..Default::default()
                }],
                cancel_metrics: SidecarCancelMetricsSnapshot::default(),
                tts_cancel_metrics: None,
            })
        }

        fn health(&self) -> SidecarHealthResponse {
            SidecarHealthResponse {
                ok: true,
                plan_hash: self.plan_hash_hex.clone(),
                rank: self.rank,
                sidecar_only: true,
                active_asr_requests: 0,
                queued_asr_bytes: 0,
                asr_byte_cap: ASR_BYTE_SEMAPHORE_CAP,
                active_tts_requests: 0,
                queued_tts_requests: 0,
                tts_inflight_cap: TTS_MAX_INFLIGHT_REQUESTS,
                cancel_metrics: SidecarCancelMetricsSnapshot::default(),
                tts_cancel_metrics: None,
                capabilities: vec!["qwen3-asr".into()],
                models: Vec::new(),
                sidecar_ledgers: Vec::new(),
                reason: None,
            }
        }

        fn transcribe_pcm(
            &self,
            meta: SidecarAsrRequestMeta,
            pcm_16k: Vec<f32>,
            _cancelled: Arc<AtomicBool>,
        ) -> std::result::Result<SidecarAsrResponse, SidecarAsrExecutionError> {
            self.last_received_samples
                .store(pcm_16k.len() as u64, Ordering::Relaxed);
            while self.hold.load(Ordering::Acquire) {
                std::thread::sleep(Duration::from_millis(2));
            }
            let fail_tail = meta.prompt.as_deref() == Some("fail-tail");
            if fail_tail && pcm_16k.len() < 16_000 * 6 {
                return Err(SidecarAsrExecutionError::Recoverable("tail failed".into()));
            }
            Ok(SidecarAsrResponse {
                text: format!("transcribed:{}", pcm_16k.len()),
                language: Some("English".into()),
                duration_seconds: pcm_16k.len() as f64 / 16_000.0,
                prompt_tokens: 40,
                output_tokens: 5,
                truncated: fail_tail,
                finish_reason: if fail_tail { "length" } else { "stop" }.into(),
                encode_ms: 1.0,
                prefill_ms: 1.0,
                decode_ms: 1.0,
                compute_start_epoch_ms: Some(1_700_000_000_000),
                compute_end_epoch_ms: Some(1_700_000_000_005),
            })
        }

        fn on_fatal_cuda(&self, _code: i32, _message: &str) {}
    }

    #[test]
    fn asr_chunks_cover_full_upload_and_choose_quiet_window() {
        let mut pcm = vec![0.5; 4 * ASR_MAX_CLIP_SAMPLES];
        let start = ASR_MAX_CLIP_SAMPLES - 32_000;
        pcm[start..start + 1600].fill(0.125);
        pcm[start + 777] = 0.0;
        pcm[start - 5000] = 0.0; // isolated zero outside the quiet window
        for n in [160, ASR_MAX_CLIP_SAMPLES, ASR_MAX_CLIP_SAMPLES + 1, pcm.len()] {
            let mut offset = 0;
            for chunk in asr_chunks(&pcm[..n]) {
                assert_eq!(chunk.as_ptr(), pcm[offset..].as_ptr());
                assert!((ASR_MIN_CLIP_SAMPLES..=ASR_MAX_CLIP_SAMPLES).contains(&chunk.len()));
                if offset == 0 {
                    assert_eq!(chunk.len(), if n <= ASR_MAX_CLIP_SAMPLES { n } else { start + 777 });
                }
                offset += chunk.len();
            }
            assert_eq!(offset, n);
        }
    }

    #[test]
    fn asr_merge_preserves_internal_truncation_and_language_changes() {
        let part = |text: &str, language: &str, time: u64, truncated: bool| TranscriptionOutput {
            segments: Vec::new(),
            text: text.into(),
            language: Some(language.into()),
            duration_seconds: 1.0,
            prompt_tokens: 10,
            output_tokens: 4,
            truncated,
            finish_reason: if truncated { "length" } else { "stop" }.into(),
            compute_start_ms: Some(time),
            compute_end_ms: Some(time + 1),
        };
        let partial = AsrUsage::default();
        let mut gap = PendingTranscript { samples: 0, outputs: Vec::new(), partial: &partial };
        gap.push(16_000, part("", "", 1, false));
        gap.push(160, part("short", "English", 2, false));
        let after_silence = gap.finish();
        assert_eq!(after_silence.segments.len(), 1);
        assert_eq!(after_silence.segments[0].start, 1.0);
        assert_eq!(after_silence.segments[0].end, 1.01);

        let mut pending = PendingTranscript { samples: 0, outputs: Vec::new(), partial: &partial };
        for (samples, chunk) in [16_001, 15_999, 16_000, 16_000].into_iter().zip([
            part("Hello", "English", 1, false),
            part("!", "English", 3, true),
            part("你好", "Chinese", 5, false),
            part("Bye", "English", 7, false),
        ]) {
            pending.push(samples, chunk);
        }
        let out = pending.finish();
        assert_eq!(out.segments[0].end, 16_001.0 / 16_000.0);
        assert_eq!(out.segments[1].start, out.segments[0].end);
        assert_eq!(out.segments[3].end, 4.0);
        assert_eq!(out.segments.iter().map(|s| s.text.as_str()).collect::<String>(), out.text);
        assert_eq!(out.text, "Hello!你好Bye");
        assert_eq!(out.language.as_deref(), Some("English,Chinese,English"));
        assert_eq!(out.duration_seconds, 4.0);
        assert_eq!((out.prompt_tokens, out.output_tokens), (40, 16));
        assert_eq!((out.compute_start_ms, out.compute_end_ms), (Some(1), Some(8)));
        assert!(out.truncated);
        assert_eq!(out.finish_reason, "length");
    }

    #[test]
    fn pending_transcript_accounts_only_unfinished_work_and_omits_empty_languages() {
        let partial = AsrUsage::default();
        let chunk = TranscriptionOutput {
            segments: Vec::new(),
            text: "part".into(),
            language: Some(String::new()),
            duration_seconds: 1.5,
            prompt_tokens: 12,
            output_tokens: 2,
            truncated: true,
            finish_reason: "length".into(),
            compute_start_ms: None,
            compute_end_ms: None,
        };
        let pending = || PendingTranscript {
            samples: 48_000,
            outputs: vec![chunk.clone(), chunk.clone()],
            partial: &partial,
        };
        let complete = pending().finish();
        assert_eq!(complete.language, None);
        assert_eq!(complete.text, "partpart");
        assert_eq!(partial.requests.load(Ordering::Relaxed), 0);
        drop(pending());
        assert_eq!(partial.snapshot(), json!({
            "requests": 1,
            "truncated_requests": 1,
            "prompt_tokens": 24,
            "output_tokens": 4,
            "audio_seconds": 3.0,
        }));
    }

    #[tokio::test]
    async fn coordinator_side_stereo_48k_decode_and_full_57_6m_spark_queue_503() -> Result<()> {
        let secret = SidecarAuthSecret::from_bytes([0x11; 32]);
        let plan_hash = [0x22; 32];
        let plan_hex = encode_hex_32(&plan_hash);
        let hold = Arc::new(AtomicBool::new(false));
        let last_samples = Arc::new(AtomicU64::new(0));
        let handler = Arc::new(LoopbackRemoteAsrHandler {
            plan_hash_hex: plan_hex,
            rank: 0,
            hold: Arc::clone(&hold),
            last_received_samples: Arc::clone(&last_samples),
        });
        let server = SidecarRpcServer::start(
            SidecarRpcServerConfig::new("127.0.0.1:0".parse()?, secret.clone(), plan_hash),
            handler,
        )?;

        let remote = connect_remote_spark_asr_sidecar(RemoteSparkAsrSpec {
            peer: server.address(),
            secret: secret.clone(),
            plan_hash,
            spark_rank: 0,
            model_id: DEFAULT_MODEL_ID.into(),
            aliases: vec!["qwen3-asr".into()],
            pool_tokens: 8_192,
            max_new_tokens: 512,
            deduction_bytes: None,
            native_ledger_bytes: None,
            blas_bytes: None,
            sidecar_only: true,
            dedicated: true,
            placement_reason: "idle Spark test".into(),
            health_poll_interval: Duration::from_millis(50),
            probe_settling_timeout: DEFAULT_PROBE_SETTLING_TIMEOUT,
            install_process_deductions: false,
        })
        .await?;
        assert!(remote.reconcile_report().is_some());
        assert_eq!(remote.reconcile_report().unwrap().other_bytes, 0);

        // 1. Send a high-rate 48 kHz STEREO WAV (0.5 s = 24,000 stereo frames = 96 KB WAV).
        //    Coordinator MUST decode & resample to canonical 16 kHz MONO (~8,000 samples) BEFORE CAFDSC03!
        let stereo_wav = make_pcm16_wav(48_000, 2, 24_000);
        let backend = remote.entry().asr_backend.clone().unwrap();
        let out = backend
            .transcribe(TranscriptionRequest {
                audio_bytes: stereo_wav.clone(),
                format: AudioFormat::Wav,
                filename: Some("stereo48k.wav".into()),
                model: "qwen3-asr".into(),
                language: Some("en".into()),
                prompt: None,
                temperature: 0.0,
                stream: Default::default(),
                response_format: cuteafd_api::audio_transcriptions::TranscriptionResponseFormat::Json,
            })
            .await
            .unwrap();
        assert_eq!(last_samples.load(Ordering::Relaxed), 8_000);
        assert_eq!(out.text, "transcribed:8000");

        // A single extra sample forces two legal RPCs and survives the split.
        let frames = ASR_MAX_CLIP_SAMPLES + 1;
        let mut request = TranscriptionRequest {
            audio_bytes: make_pcm16_wav(16_000, 1, frames),
            format: AudioFormat::Wav,
            filename: None,
            model: "qwen3-asr".into(),
            language: Some("en".into()),
            prompt: None,
            temperature: 0.0,
            stream: Default::default(),
            response_format: cuteafd_api::audio_transcriptions::TranscriptionResponseFormat::Json,
        };
        let (tx, mut chunks) = tokio::sync::mpsc::unbounded_channel();
        request.stream = cuteafd_api::audio_transcriptions::TranscriptionStream::Active(tx);
        let long = backend.transcribe(request.clone()).await.unwrap();
        let tail = last_samples.load(Ordering::Relaxed) as usize;
        assert!((ASR_MIN_PADDED_SAMPLES..=80_001).contains(&tail));
        assert_eq!(long.text, format!("transcribed:{}transcribed:{tail}", frames - tail));
        let first = chunks.try_recv().unwrap();
        let last = chunks.try_recv().unwrap();
        assert_eq!(format!("{first}{last}"), long.text);
        assert_eq!(long.segments.len(), 2);
        assert_eq!(long.segments[0].text, first);
        assert_eq!(long.segments[1].text, last);
        assert_eq!(long.segments[0].start, 0.0);
        assert_eq!(long.segments[0].end, (frames - tail) as f64 / 16_000.0);
        assert_eq!(long.segments[1].start, long.segments[0].end);
        assert_eq!(long.segments[1].end, long.duration_seconds);
        assert!(chunks.try_recv().is_err());
        assert_eq!(long.duration_seconds, frames as f64 / 16_000.0);
        assert_eq!((long.prompt_tokens, long.output_tokens), (80, 10));

        // A recoverable second RPC failure must not finalize a partial transcript
        // or count a successful request, but the first RPC consumed compute.
        let before = (remote.entry().stats.as_ref().unwrap())();
        assert_eq!(before["partial_usage"]["requests"], 0);
        request.prompt = Some("fail-tail".into());
        let err = backend.transcribe(request).await.unwrap_err();
        assert_eq!(err.kind, ErrorKind::Overloaded);
        assert!(err.message.contains("tail failed"));
        assert_eq!(chunks.try_recv().unwrap(), first);
        assert!(chunks.try_recv().is_err());
        let after = (remote.entry().stats.as_ref().unwrap())();
        for field in ["requests", "truncated_requests", "prompt_tokens", "output_tokens", "audio_seconds"] {
            assert_eq!(before[field], after[field]);
        }
        let partial = &after["partial_usage"];
        assert_eq!(partial["requests"], 1);
        assert_eq!(partial["truncated_requests"], 1);
        assert_eq!(partial["prompt_tokens"], 40);
        assert_eq!(partial["output_tokens"], 5);
        assert_eq!(partial["audio_seconds"], ((frames - tail) / 16) as f64 / 1000.0);
        assert!(remote.is_healthy());

        // 2. Saturate Spark's exact 57,600,000 B byte semaphore (3 x 19,200,000 B clips), then
        //    verify a 4th coordinator WAV request fails fast with HTTP 503 (Overloaded)!
        hold.store(true, Ordering::Release);
        let raw_client = SidecarRpcClient::new(server.address(), secret, plan_hash);
        let clip_300s = Arc::new(vec![0.0f32; 4_800_000]);
        let mut holders = Vec::new();
        for _ in 0..3 {
            let c = raw_client.clone();
            let p = Arc::clone(&clip_300s);
            holders.push(tokio::spawn(async move {
                c.transcribe_asr(
                    SidecarAsrRequestMeta {
                        language: None,
                        prompt: None,
                        temperature: 0.0,
                        max_new_tokens: None,
                        sample_count: 4_800_000,
                        inject_prelaunch_alloc_failure: false,
                    },
                    &p,
                )
                .await
            }));
        }
        let deadline = Instant::now() + Duration::from_secs(10);
        while server.byte_semaphore().snapshot() != (ASR_BYTE_SEMAPHORE_CAP, 3) {
            assert!(Instant::now() < deadline);
            tokio::time::sleep(Duration::from_millis(10)).await;
        }

        let err = backend
            .transcribe(TranscriptionRequest {
                audio_bytes: stereo_wav,
                format: AudioFormat::Wav,
                filename: Some("stereo48k.wav".into()),
                model: "qwen3-asr".into(),
                language: Some("en".into()),
                prompt: None,
                temperature: 0.0,
                stream: Default::default(),
                response_format: cuteafd_api::audio_transcriptions::TranscriptionResponseFormat::Json,
            })
            .await
            .unwrap_err();
        assert_eq!(err.kind, ErrorKind::Overloaded);
        assert!(err.message.contains("queue full"), "{}", err.message);

        hold.store(false, Ordering::Release);
        for h in holders {
            h.await??;
        }
        Ok(())
    }

    #[tokio::test]
    async fn dedicated_sidecar_only_restart_readiness_requires_matching_plan_hash() -> Result<()> {
        let secret = SidecarAuthSecret::from_bytes([0x33; 32]);
        let plan_hash = [0x44; 32];
        let plan_hex = encode_hex_32(&plan_hash);
        let hold = Arc::new(AtomicBool::new(false));
        let last_samples = Arc::new(AtomicU64::new(0));

        // 1. Boot dedicated Spark ASR server on an ephemeral loopback port.
        let server1 = SidecarRpcServer::start(
            SidecarRpcServerConfig::new("127.0.0.1:0".parse()?, secret.clone(), plan_hash),
            Arc::new(LoopbackRemoteAsrHandler {
                plan_hash_hex: plan_hex.clone(),
                rank: 0,
                hold: Arc::clone(&hold),
                last_received_samples: Arc::clone(&last_samples),
            }),
        )?;
        let addr = server1.address();

        let remote = connect_remote_spark_asr_sidecar(RemoteSparkAsrSpec {
            peer: addr,
            secret: secret.clone(),
            plan_hash,
            spark_rank: 0,
            model_id: DEFAULT_MODEL_ID.into(),
            aliases: vec!["qwen3-asr".into()],
            pool_tokens: 8_192,
            max_new_tokens: 512,
            deduction_bytes: None,
            native_ledger_bytes: None,
            blas_bytes: None,
            sidecar_only: true,
            dedicated: true,
            placement_reason: "dedicated --sidecar-only test".into(),
            health_poll_interval: Duration::from_millis(40),
            probe_settling_timeout: DEFAULT_PROBE_SETTLING_TIMEOUT,
            install_process_deductions: false,
        })
        .await?;
        assert!(remote.is_healthy());
        let stats = (remote.entry().stats.as_ref().unwrap())();
        assert_eq!(stats["placement"], "spark");
        assert_eq!(stats["rank_or_device"], "spark0");
        assert_eq!(stats["primary_kv_delta_bytes"], 0);
        assert_eq!(stats["memory"]["other_bytes"], 0);

        // 2. Stop the dedicated worker -> next request fails with 503 and flips healthy = false!
        drop(server1);
        let wav = make_pcm16_wav(16_000, 1, 1600);
        let backend = remote.entry().asr_backend.clone().unwrap();
        let err = backend
            .transcribe(TranscriptionRequest {
                audio_bytes: wav.clone(),
                format: AudioFormat::Wav,
                filename: None,
                model: "qwen3-asr".into(),
                language: None,
                prompt: None,
                temperature: 0.0,
                stream: Default::default(),
                response_format: cuteafd_api::audio_transcriptions::TranscriptionResponseFormat::Json,
            })
            .await
            .unwrap_err();
        assert_eq!(err.kind, ErrorKind::Overloaded);
        assert!(!remote.is_healthy());

        // 3. Restart on SAME port with MISMATCHED plan_hash in HEALTH -> MUST stay unhealthy (503)!
        let wrong_hex = encode_hex_32(&[0x99; 32]);
        let server_wrong = SidecarRpcServer::start(
            SidecarRpcServerConfig::new(addr, secret.clone(), plan_hash),
            Arc::new(LoopbackRemoteAsrHandler {
                plan_hash_hex: wrong_hex,
                rank: 0,
                hold: Arc::clone(&hold),
                last_received_samples: Arc::clone(&last_samples),
            }),
        )?;
        tokio::time::sleep(Duration::from_millis(150)).await;
        assert!(
            !remote.is_healthy(),
            "mismatched plan_hash in HEALTH must keep dedicated sidecar unhealthy (503)"
        );
        drop(server_wrong);

        // 4. Restart on SAME port with MATCHING plan_hash -> background HEALTH flips healthy = true!
        let _server_good = SidecarRpcServer::start(
            SidecarRpcServerConfig::new(addr, secret, plan_hash),
            Arc::new(LoopbackRemoteAsrHandler {
                plan_hash_hex: plan_hex,
                rank: 0,
                hold,
                last_received_samples: last_samples,
            }),
        )?;
        let deadline = Instant::now() + Duration::from_secs(5);
        while !remote.is_healthy() {
            assert!(Instant::now() < deadline, "dedicated sidecar did not recover via HEALTH");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let ok = backend
            .transcribe(TranscriptionRequest {
                audio_bytes: wav,
                format: AudioFormat::Wav,
                filename: None,
                model: "qwen3-asr".into(),
                language: None,
                prompt: None,
                temperature: 0.0,
                stream: Default::default(),
                response_format: cuteafd_api::audio_transcriptions::TranscriptionResponseFormat::Json,
            })
            .await
            .unwrap();
        assert_eq!(ok.text, "transcribed:1600");
        Ok(())
    }

    struct ConfigurableProbeHandler {
        plan_hash_hex: String,
        rank: usize,
        sidecar_only: bool,
        probe_settled: Arc<AtomicBool>,
    }

    impl SidecarRpcHandler for ConfigurableProbeHandler {
        fn probe(&self) -> Result<SidecarProbeResponse> {
            ensure!(
                self.probe_settled.load(Ordering::Acquire),
                "spark{} sidecar preweight sample settling; retry PROBE",
                self.rank
            );
            let native = 2_604_170_240u64;
            let pre = 120 * (1u64 << 30);
            let post = pre - native;
            Ok(SidecarProbeResponse {
                plan_hash: self.plan_hash_hex.clone(),
                rank: self.rank,
                world: 1,
                sidecar_only: self.sidecar_only,
                preweight: cuteafd_transport::worker_selection::PreweightMemorySample {
                    rank: self.rank,
                    world: 1,
                    session_id: 0xface_b00c,
                    device_id: 0,
                    device_name: "NVIDIA GB10".into(),
                    arch: "sm_121".into(),
                    sm_major: 12,
                    sm_minor: 1,
                    phase: cuteafd_transport::worker_selection::PreweightSamplePhase::PostMediaPreweight,
                    physical_bytes: 130_594_156_544,
                    free_bytes: post,
                    pre_media_free_bytes: Some(pre),
                    media_reserved_bytes: native,
                    source: "configurable probe test".into(),
                },
                sidecar_ledgers: vec![SidecarLedgerReport {
                    sidecar: "qwen3-asr".into(),
                    device: 0,
                    weights_bytes: 1_564_852_480,
                    kv_bytes: 939_524_096,
                    workspace_bytes: native - 1_564_852_480 - 939_524_096,
                    graphs_bytes: 0,
                    other_bytes: 0,
                    pool_tokens: 8_192,
                    served_context: 8_192,
                    rpc_buffer_cap_bytes: ASR_BYTE_SEMAPHORE_CAP as u64,
                }],
                process_rss_bytes: 1_040_000_000,
                models: vec![SidecarModelMetadata {
                    kind: "qwen3-asr".into(),
                    model_id: DEFAULT_MODEL_ID.into(),
                    pool_tokens: 8_192,
                    max_new_tokens: 4_096,
                    tied_weights: true,
                    ..Default::default()
                }],
                cancel_metrics: SidecarCancelMetricsSnapshot::default(),
                tts_cancel_metrics: None,
            })
        }

        fn health(&self) -> SidecarHealthResponse {
            SidecarHealthResponse {
                ok: true,
                plan_hash: self.plan_hash_hex.clone(),
                rank: self.rank,
                sidecar_only: self.sidecar_only,
                active_asr_requests: 0,
                queued_asr_bytes: 0,
                asr_byte_cap: ASR_BYTE_SEMAPHORE_CAP,
                active_tts_requests: 0,
                queued_tts_requests: 0,
                tts_inflight_cap: TTS_MAX_INFLIGHT_REQUESTS,
                cancel_metrics: SidecarCancelMetricsSnapshot::default(),
                tts_cancel_metrics: None,
                capabilities: vec!["qwen3-asr".into()],
                models: Vec::new(),
                sidecar_ledgers: Vec::new(),
                reason: None,
            }
        }

        fn transcribe_pcm(
            &self,
            _meta: SidecarAsrRequestMeta,
            pcm_16k: Vec<f32>,
            _cancelled: Arc<AtomicBool>,
        ) -> std::result::Result<SidecarAsrResponse, SidecarAsrExecutionError> {
            Ok(SidecarAsrResponse {
                text: format!("ok:{}", pcm_16k.len()),
                language: Some("English".into()),
                duration_seconds: pcm_16k.len() as f64 / 16_000.0,
                prompt_tokens: 40,
                output_tokens: 4,
                truncated: false,
                finish_reason: "stop".into(),
                encode_ms: 1.0,
                prefill_ms: 1.0,
                decode_ms: 1.0,
                compute_start_epoch_ms: Some(1_700_000_000_000),
                compute_end_epoch_ms: Some(1_700_000_000_003),
            })
        }

        fn on_fatal_cuda(&self, _code: i32, _message: &str) {}
    }

    #[tokio::test]
    async fn probe_readiness_gates_on_settled_sample_and_hosting_mode_mismatch_fails_closed() -> Result<()> {
        let secret = SidecarAuthSecret::from_bytes([0x55; 32]);
        let plan_hash = [0x66; 32];
        let plan_hex = encode_hex_32(&plan_hash);

        // 1. Before `probe_settled` flips true, direct PROBE returns retryable Recoverable;
        //    connect_remote_spark_asr_sidecar retries cleanly once settled!
        let settled = Arc::new(AtomicBool::new(false));
        let server = SidecarRpcServer::start(
            SidecarRpcServerConfig::new("127.0.0.1:0".parse()?, secret.clone(), plan_hash),
            Arc::new(ConfigurableProbeHandler {
                plan_hash_hex: plan_hex.clone(),
                rank: 0,
                sidecar_only: true,
                probe_settled: Arc::clone(&settled),
            }),
        )?;
        let raw_client = SidecarRpcClient::new(server.address(), secret.clone(), plan_hash);
        let err = raw_client.probe().await.unwrap_err();
        assert!(
            matches!(err, SidecarRpcClientError::Recoverable(ref m) if m.contains("settling")),
            "expected retryable settling error before settled_sample, got {err:?}"
        );

        let flip_settled = Arc::clone(&settled);
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(150)).await;
            flip_settled.store(true, Ordering::Release);
        });
        let connected = connect_remote_spark_asr_sidecar(RemoteSparkAsrSpec {
            peer: server.address(),
            secret: secret.clone(),
            plan_hash,
            spark_rank: 0,
            model_id: DEFAULT_MODEL_ID.into(),
            aliases: vec!["qwen3-asr".into()],
            pool_tokens: 8_192,
            max_new_tokens: 4_096,
            deduction_bytes: None,
            native_ledger_bytes: None,
            blas_bytes: None,
            sidecar_only: true,
            dedicated: true,
            placement_reason: "settled probe test".into(),
            health_poll_interval: Duration::from_secs(5),
            probe_settling_timeout: DEFAULT_PROBE_SETTLING_TIMEOUT,
            install_process_deductions: false,
        })
        .await?;
        assert!(connected.reconcile_report().is_some());
        drop(connected);

        // 1b. Permanently unsettled worker hits the bounded wall-clock settling deadline
        //     and reaches the exact `"timed out ... waiting for settled preweight sample"` diagnostic!
        let never_settled = SidecarRpcServer::start(
            SidecarRpcServerConfig::new("127.0.0.1:0".parse()?, secret.clone(), plan_hash),
            Arc::new(ConfigurableProbeHandler {
                plan_hash_hex: plan_hex.clone(),
                rank: 0,
                sidecar_only: true,
                probe_settled: Arc::new(AtomicBool::new(false)),
            }),
        )?;
        let started = Instant::now();
        let err_timeout = connect_remote_spark_asr_sidecar(RemoteSparkAsrSpec {
            peer: never_settled.address(),
            secret: secret.clone(),
            plan_hash,
            spark_rank: 0,
            model_id: DEFAULT_MODEL_ID.into(),
            aliases: vec!["qwen3-asr".into()],
            pool_tokens: 8_192,
            max_new_tokens: 4_096,
            deduction_bytes: None,
            native_ledger_bytes: None,
            blas_bytes: None,
            sidecar_only: true,
            dedicated: true,
            placement_reason: "settling timeout test".into(),
            health_poll_interval: Duration::from_secs(5),
            probe_settling_timeout: Duration::from_millis(250),
            install_process_deductions: false,
        })
        .await
        .err()
        .expect("expected settling timeout error")
        .to_string();
        assert!(
            err_timeout.contains("timed out")
                && err_timeout.contains("waiting for settled preweight sample"),
            "unexpected settling timeout error: {err_timeout}"
        );
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "settling timeout exceeded wall-clock bound: {:?}",
            started.elapsed()
        );
        drop(never_settled);

        // 2. Decoupled worker mode vs fault isolation:
        //    (a0) encoder-only + sidecar rank (`sidecar_only=true, dedicated=false`) MUST connect
        //         cleanly to a `--sidecar-only` worker without running standalone reconcile!
        let encoder_only_connected = connect_remote_spark_asr_sidecar(RemoteSparkAsrSpec {
            peer: server.address(),
            secret: secret.clone(),
            plan_hash,
            spark_rank: 0,
            model_id: DEFAULT_MODEL_ID.into(),
            aliases: vec!["qwen3-asr".into()],
            pool_tokens: 8_192,
            max_new_tokens: 4_096,
            deduction_bytes: None,
            native_ledger_bytes: None,
            blas_bytes: None,
            sidecar_only: true,
            dedicated: false,
            placement_reason: "encoder-only + sidecar rank".into(),
            health_poll_interval: Duration::from_secs(5),
            probe_settling_timeout: DEFAULT_PROBE_SETTLING_TIMEOUT,
            install_process_deductions: false,
        })
        .await?;
        assert!(!encoder_only_connected.dedicated());
        assert!(encoder_only_connected.reconcile_report().is_none());
        drop(encoder_only_connected);

        //    (a1) invalid spec (`dedicated=true, sidecar_only=false`) MUST fail closed immediately!
        let err_invalid = connect_remote_spark_asr_sidecar(RemoteSparkAsrSpec {
            peer: server.address(),
            secret: secret.clone(),
            plan_hash,
            spark_rank: 0,
            model_id: DEFAULT_MODEL_ID.into(),
            aliases: vec!["qwen3-asr".into()],
            pool_tokens: 8_192,
            max_new_tokens: 4_096,
            deduction_bytes: None,
            native_ledger_bytes: None,
            blas_bytes: None,
            sidecar_only: false,
            dedicated: true,
            placement_reason: "invalid dedicated without sidecar_only".into(),
            health_poll_interval: Duration::from_secs(5),
            probe_settling_timeout: DEFAULT_PROBE_SETTLING_TIMEOUT,
            install_process_deductions: false,
        })
        .await
        .err()
        .expect("expected invalid dedicated=true, sidecar_only=false failure")
        .to_string();
        assert!(err_invalid.contains("dedicated=true requires sidecar_only=true"), "{err_invalid}");

        //    (a) coordinator expects shared (sidecar_only=false, dedicated=false) but worker reports sidecar_only=true
        let err_a = connect_remote_spark_asr_sidecar(RemoteSparkAsrSpec {
            peer: server.address(),
            secret: secret.clone(),
            plan_hash,
            spark_rank: 0,
            model_id: DEFAULT_MODEL_ID.into(),
            aliases: vec!["qwen3-asr".into()],
            pool_tokens: 8_192,
            max_new_tokens: 4_096,
            deduction_bytes: None,
            native_ledger_bytes: None,
            blas_bytes: None,
            sidecar_only: false,
            dedicated: false,
            placement_reason: "mismatch shared vs sidecar_only".into(),
            health_poll_interval: Duration::from_secs(5),
            probe_settling_timeout: DEFAULT_PROBE_SETTLING_TIMEOUT,
            install_process_deductions: false,
        })
        .await
        .err()
        .expect("expected hosting mode mismatch (sidecar_only=false vs sidecar_only=true)")
        .to_string();
        assert!(err_a.contains("hosting mode mismatch"), "{err_a}");
        drop(server);

        //    (b) coordinator expects dedicated (sidecar_only=true, dedicated=true) but worker reports sidecar_only=false
        let shared_server = SidecarRpcServer::start(
            SidecarRpcServerConfig::new("127.0.0.1:0".parse()?, secret.clone(), plan_hash),
            Arc::new(ConfigurableProbeHandler {
                plan_hash_hex: plan_hex,
                rank: 0,
                sidecar_only: false,
                probe_settled: Arc::new(AtomicBool::new(true)),
            }),
        )?;
        let err_b = connect_remote_spark_asr_sidecar(RemoteSparkAsrSpec {
            peer: shared_server.address(),
            secret,
            plan_hash,
            spark_rank: 0,
            model_id: DEFAULT_MODEL_ID.into(),
            aliases: vec!["qwen3-asr".into()],
            pool_tokens: 8_192,
            max_new_tokens: 4_096,
            deduction_bytes: None,
            native_ledger_bytes: None,
            blas_bytes: None,
            sidecar_only: true,
            dedicated: true,
            placement_reason: "mismatch dedicated vs shared".into(),
            health_poll_interval: Duration::from_secs(5),
            probe_settling_timeout: DEFAULT_PROBE_SETTLING_TIMEOUT,
            install_process_deductions: false,
        })
        .await
        .err()
        .expect("expected hosting mode mismatch (sidecar_only=true vs sidecar_only=false)")
        .to_string();
        assert!(err_b.contains("hosting mode mismatch"), "{err_b}");
        Ok(())
    }

    /// Review #4813 Small #5: compare 256-token `prefill_chunk` against single-shot
    /// `prefill` for sequence lengths 255, 256, 257 (both text-tail and audio-tail at
    /// pos 256), and 512 (audio spanning the 256-token chunk border), checking BOTH
    /// last-token FP32 logits AND every written BF16 KV cache element across all
    /// 28 layers × (K, V) × seq_len × 8 KV heads × 128 head_dim.
    #[test]
    #[ignore = "requires CUDA GPU, CUTEAFD_NATIVE_LIB, QWEN3_ASR_SNAPSHOT, and QWEN3_ASR_EN_WAV"]
    fn qwen3_asr_prefill_chunk_256_matches_single_shot_logits_and_kv() {
        use cuteafd_ffi::qwen3_asr::{
            QWEN3_ASR_DEC_HEAD_DIM, QWEN3_ASR_DEC_KV_HEADS, QWEN3_ASR_DEC_LAYERS,
            QWEN3_ASR_DEC_PAGE_SIZE, QWEN3_ASR_DEC_VOCAB,
        };

        let native_lib_path = PathBuf::from(
            std::env::var("CUTEAFD_NATIVE_LIB").expect("set CUTEAFD_NATIVE_LIB"),
        );
        let snapshot = PathBuf::from(
            std::env::var("QWEN3_ASR_SNAPSHOT").expect("set QWEN3_ASR_SNAPSHOT"),
        );
        let en_wav = PathBuf::from(
            std::env::var("QWEN3_ASR_EN_WAV").expect("set QWEN3_ASR_EN_WAV"),
        );
        let device: i32 = std::env::var("QWEN3_ASR_DEVICE")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);

        const POOL_TOKENS: u32 = 1024;
        const MAX_PAGES: usize = (POOL_TOKENS as usize) / QWEN3_ASR_DEC_PAGE_SIZE; // 16
        const CHUNK_SIZE: usize = 256;

        let en_bytes = std::fs::read(&en_wav).expect("reading QWEN3_ASR_EN_WAV");
        let base_pcm = cuteafd_loader_io::media::audio::decode_at_rate(
            &en_bytes,
            cuteafd_loader_io::media::audio::AudioFormat::Wav,
            AudioDecodeLimits::default(),
            16_000,
        )
        .expect("decoding QWEN3_ASR_EN_WAV at 16 kHz");
        assert!(base_pcm.len() >= 16_000, "fixture audio too short");
        // Tile real speech up to 40 s (640,000 samples) so 512-token prompts inject real audio across the 256 boundary.
        let mut speech_40s = Vec::with_capacity(640_000);
        while speech_40s.len() < 640_000 {
            let take = (640_000 - speech_40s.len()).min(base_pcm.len());
            speech_40s.extend_from_slice(&base_pcm[..take]);
        }

        let cfg = load_checkpoint_config(&snapshot).expect("load_checkpoint_config failed");
        let packed = load_and_pack_weights(&snapshot, &cfg, POOL_TOKENS)
            .expect("load_and_pack_weights failed");
        // SAFETY: native_lib stays alive for the duration of the test.
        let native_lib =
            unsafe { NativeLibrary::load(&native_lib_path) }.expect("NativeLibrary::load");
        native_lib.cuda_set_device(device).expect("cuda_set_device");
        let audio_ledger =
            NativeQwen3AsrAudio::required(&native_lib_path, &packed.audio_spec).unwrap();
        let dec_ledger =
            NativeQwen3AsrDecoder::required(&native_lib_path, &packed.decoder_spec).unwrap();
        let mut audio_rt = NativeQwen3AsrAudio::load(
            &native_lib_path,
            &packed.audio_spec,
            device,
            audio_ledger.total_bytes().unwrap(),
            &packed.audio_weights,
            MediaTags::new("sidecar/qwen3-asr"),
        )
        .expect("NativeQwen3AsrAudio::load failed");
        let mut dec_rt = NativeQwen3AsrDecoder::load(
            &native_lib_path,
            &packed.decoder_spec,
            device,
            dec_ledger.total_bytes().unwrap(),
            &packed.decoder_weights,
        )
        .expect("NativeQwen3AsrDecoder::load failed");

        let tokenizer =
            LoadedTokenizer::from_snapshot(&snapshot).expect("LoadedTokenizer::from_snapshot");
        let prefix_ids = tokenizer
            .encode_ids("<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|>")
            .expect("encode prefix");
        let suffix_ids = tokenizer
            .encode_ids("<|audio_end|><|im_end|>\n<|im_start|>assistant\n")
            .expect("encode suffix");
        let pad_text_id = tokenizer.encode_ids(" speech").expect("encode pad")[0];

        let bf16_to_f32 = |bits: u16| f32::from_bits((bits as u32) << 16);
        let bf16_ordered = |bits: u16| -> u16 {
            if bits & 0x8000 != 0 {
                0x8000u16.wrapping_sub(bits)
            } else {
                bits | 0x8000
            }
        };

        // Two disjoint 8-page ranges inside the 16-page KV cache:
        // single-shot prefill writes pages 0..8, 256-token prefill_chunk writes pages 8..16.
        let single_pages: [i32; 8] = [0, 1, 2, 3, 4, 5, 6, 7];
        let chunked_pages: [i32; 8] = [8, 9, 10, 11, 12, 13, 14, 15];

        // (label, seq_len, pcm_samples, extra_prefix_pad)
        // - 272_000 samples = 17.0 s -> 1700 mel frames -> 221 audio tokens
        // - 560_000 samples = 35.0 s -> 3500 mel frames -> 455 audio tokens
        let cases: &[(&str, usize, usize, usize)] = &[
            ("len255", 255, 272_000, 0),
            ("len256", 256, 272_000, 0),
            ("len257_text_tail", 257, 272_000, 0),
            ("len257_audio_at_256", 257, 272_000, 257 - 221 - prefix_ids.len()),
            ("len512_audio_cross_256", 512, 560_000, 0),
        ];

        let kv_buf = dec_rt.kv_device_buffer().expect("kv_device_buffer");
        let mut kv_bytes = vec![0u8; kv_buf.bytes];
        let mut single_logits = vec![0.0f32; QWEN3_ASR_DEC_VOCAB];
        let mut chunked_logits = vec![0.0f32; QWEN3_ASR_DEC_VOCAB];

        for &(label, seq_len, pcm_samples, extra_prefix) in cases {
            let encoded = audio_rt
                .encode_to_device(&speech_40s[..pcm_samples])
                .expect("encode_to_device");
            let audio_tokens = encoded.token_count();
            let mut token_ids = Vec::with_capacity(seq_len);
            token_ids.extend_from_slice(&prefix_ids);
            token_ids.extend(std::iter::repeat_n(pad_text_id, extra_prefix));
            token_ids.extend(std::iter::repeat_n(TOKEN_AUDIO_PAD, audio_tokens));
            if token_ids.len() < seq_len {
                let rem = seq_len - token_ids.len();
                let take_suf = rem.min(suffix_ids.len());
                token_ids.extend_from_slice(&suffix_ids[..take_suf]);
                while token_ids.len() < seq_len {
                    token_ids.push(pad_text_id);
                }
            }
            assert_eq!(token_ids.len(), seq_len, "{label}: prompt length mismatch");
            assert_eq!(
                token_ids.iter().filter(|&&id| id == TOKEN_AUDIO_PAD).count(),
                audio_tokens,
                "{label}: audio token count mismatch"
            );

            let single_tok = dec_rt
                .prefill(
                    &token_ids,
                    TOKEN_AUDIO_PAD,
                    Some(&encoded),
                    &single_pages,
                    Some(&mut single_logits),
                )
                .expect("single-shot prefill failed");

            let mut audio_offset = 0usize;
            let mut chunked_tok = None;
            let mut start_pos = 0usize;
            while start_pos < seq_len {
                let end_pos = (start_pos + CHUNK_SIZE).min(seq_len);
                let chunk = &token_ids[start_pos..end_pos];
                let finalize = end_pos == seq_len;
                let maybe_tok = dec_rt
                    .prefill_chunk(
                        chunk,
                        start_pos,
                        TOKEN_AUDIO_PAD,
                        Some(&encoded),
                        audio_offset,
                        &chunked_pages,
                        finalize,
                        finalize.then_some(&mut chunked_logits[..]),
                    )
                    .expect("prefill_chunk failed");
                audio_offset += chunk.iter().filter(|&&id| id == TOKEN_AUDIO_PAD).count();
                if finalize {
                    chunked_tok = maybe_tok;
                }
                start_pos = end_pos;
            }
            assert_eq!(audio_offset, audio_tokens, "{label}: chunk audio_offset drift");
            let chunked_tok = chunked_tok.expect("finalize chunk must return next token");

            // 1. Compare last-token FP32 logits.
            let mut max_logit_diff = 0.0f32;
            let mut sum_logit_diff = 0.0f64;
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            for (&a, &b) in single_logits.iter().zip(&chunked_logits) {
                assert!(a.is_finite() && b.is_finite(), "{label}: non-finite logits");
                let d = (a - b).abs();
                if d > max_logit_diff {
                    max_logit_diff = d;
                }
                sum_logit_diff += d as f64;
                dot += (a as f64) * (b as f64);
                na += (a as f64) * (a as f64);
                nb += (b as f64) * (b as f64);
            }
            let logit_cos = dot / (na.sqrt() * nb.sqrt()).max(1e-30);
            let mean_logit_diff = sum_logit_diff / (QWEN3_ASR_DEC_VOCAB as f64);

            // 2. Copy KV cache D2H and compare every written BF16 element across all
            //    28 layers × 2 planes (K/V) × seq_len positions × 8 KV heads × 128 head_dim.
            native_lib
                .copy_d2h_quiescent(&mut kv_bytes, kv_buf)
                .expect("copy_d2h_quiescent on KV backing failed");
            let kv_u16: Vec<u16> = kv_bytes
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            let page_stride =
                QWEN3_ASR_DEC_KV_HEADS * QWEN3_ASR_DEC_PAGE_SIZE * QWEN3_ASR_DEC_HEAD_DIM;
            let elems_per_plane = MAX_PAGES * page_stride;

            let mut kv_total = 0u64;
            let mut kv_mismatches = 0u64;
            let mut max_kv_abs_diff = 0.0f32;
            let mut sum_kv_abs_diff = 0.0f64;
            let mut max_kv_ulp_diff = 0u16;
            let mut kv_dot = 0.0f64;
            let mut kv_na = 0.0f64;
            let mut kv_nb = 0.0f64;

            let mut l0_total = 0u64;
            let mut l0_mismatches = 0u64;
            let mut l0_max_ulp = 0u16;
            let mut l0_max_abs = 0.0f32;
            let mut l0_max_abs_pair = (0.0f32, 0.0f32, 0u16);
            let mut l0_sum_abs = 0.0f64;
            let mut l0_dot = 0.0f64;
            let mut l0_na = 0.0f64;
            let mut l0_nb = 0.0f64;

            for layer in 0..QWEN3_ASR_DEC_LAYERS {
                for plane_kind in 0..2 {
                    let plane_base = (layer * 2 + plane_kind) * elems_per_plane;
                    for pos in 0..seq_len {
                        let logical_page = pos / QWEN3_ASR_DEC_PAGE_SIZE;
                        let slot = pos % QWEN3_ASR_DEC_PAGE_SIZE;
                        let p_single = single_pages[logical_page] as usize;
                        let p_chunked = chunked_pages[logical_page] as usize;
                        for head in 0..QWEN3_ASR_DEC_KV_HEADS {
                            let in_page = (head * QWEN3_ASR_DEC_PAGE_SIZE + slot)
                                * QWEN3_ASR_DEC_HEAD_DIM;
                            let idx_s = plane_base + p_single * page_stride + in_page;
                            let idx_c = plane_base + p_chunked * page_stride + in_page;
                            for d in 0..QWEN3_ASR_DEC_HEAD_DIM {
                                let a = kv_u16[idx_s + d];
                                let b = kv_u16[idx_c + d];
                                kv_total += 1;
                                let ulp = if a != b {
                                    kv_mismatches += 1;
                                    let u = bf16_ordered(a).abs_diff(bf16_ordered(b));
                                    if u > max_kv_ulp_diff {
                                        max_kv_ulp_diff = u;
                                    }
                                    u
                                } else {
                                    0
                                };
                                let fa = bf16_to_f32(a);
                                let fb = bf16_to_f32(b);
                                let diff = (fa - fb).abs();
                                if diff > max_kv_abs_diff {
                                    max_kv_abs_diff = diff;
                                }
                                sum_kv_abs_diff += diff as f64;
                                kv_dot += (fa as f64) * (fb as f64);
                                kv_na += (fa as f64) * (fa as f64);
                                kv_nb += (fb as f64) * (fb as f64);
                                if layer == 0 {
                                    l0_total += 1;
                                    if a != b {
                                        l0_mismatches += 1;
                                        if ulp > l0_max_ulp {
                                            l0_max_ulp = ulp;
                                        }
                                    }
                                    if diff > l0_max_abs {
                                        l0_max_abs = diff;
                                        l0_max_abs_pair = (fa, fb, ulp);
                                    }
                                    l0_sum_abs += diff as f64;
                                    l0_dot += (fa as f64) * (fb as f64);
                                    l0_na += (fa as f64) * (fa as f64);
                                    l0_nb += (fb as f64) * (fb as f64);
                                }
                            }
                        }
                    }
                }
            }
            let kv_cos = kv_dot / (kv_na.sqrt() * kv_nb.sqrt()).max(1e-30);
            let kv_mean_abs = sum_kv_abs_diff / (kv_total as f64);
            let kv_exact_pct = 100.0 * (kv_total - kv_mismatches) as f64 / kv_total as f64;
            let l0_cos = l0_dot / (l0_na.sqrt() * l0_nb.sqrt()).max(1e-30);
            let l0_mean_abs = l0_sum_abs / (l0_total as f64);
            let l0_exact_pct = 100.0 * (l0_total - l0_mismatches) as f64 / l0_total as f64;
            eprintln!(
                "[PREFILL_EQUIV {label}] seq_len={seq_len} tok={single_tok}=={chunked_tok} \
                 logits(max_diff={max_logit_diff:.6}, mean_diff={mean_logit_diff:.6}, cos={logit_cos:.8}) \
                 l0_kv(exact={l0_exact_pct:.4}%, mean_abs={l0_mean_abs:.6}, max_abs={l0_max_abs:.6} [a={} b={} ulp={}], cos={l0_cos:.10}) \
                 all_kv(elems={kv_total}, exact={kv_exact_pct:.4}%, mean_abs={kv_mean_abs:.6}, max_abs={max_kv_abs_diff:.6}, cos={kv_cos:.8})",
                l0_max_abs_pair.0, l0_max_abs_pair.1, l0_max_abs_pair.2
            );

            assert_eq!(
                single_tok, chunked_tok,
                "{label}: greedy argmax mismatch (single={single_tok}, chunked={chunked_tok})"
            );
            if seq_len <= CHUNK_SIZE {
                assert_eq!(
                    max_logit_diff, 0.0,
                    "{label}: single-chunk prefill_chunk must be bitwise identical to prefill on logits"
                );
                assert_eq!(
                    kv_mismatches, 0,
                    "{label}: single-chunk prefill_chunk must be bitwise identical to prefill on KV cache"
                );
            } else {
                // Multi-chunk 256-tok prefill differs from single-shot (257/512) only by
                // cuBLAS GEMM tile / <=4-row GEMV BF16 reduction order: Layer 0 KV matches
                // to >99.9% exact BF16 bits (1-ULP on high-magnitude channels, cos >= 0.9999999),
                // and 28-layer propagated logits & full KV cache stay tightly aligned (cos >= 0.9998)
                // with identical greedy argmax.
                assert!(
                    l0_cos >= 0.9999999 && l0_exact_pct >= 99.9 && l0_mean_abs < 1e-3 && l0_max_abs_pair.2 <= 2,
                    "{label}: layer-0 KV cache drift too large (cos={l0_cos}, exact={l0_exact_pct}%, mean_abs={l0_mean_abs}, max_abs={l0_max_abs} pair={l0_max_abs_pair:?})"
                );
                assert!(
                    logit_cos >= 0.9998 && mean_logit_diff < 0.25 && max_logit_diff < 1.0,
                    "{label}: logit drift too large (cos={logit_cos}, mean_diff={mean_logit_diff}, max_diff={max_logit_diff})"
                );
                assert!(
                    kv_cos >= 0.9998 && kv_mean_abs < 0.05,
                    "{label}: KV cache drift too large (cos={kv_cos}, mean_abs={kv_mean_abs}, max_abs={max_kv_abs_diff})"
                );
            }
        }

        // Optional 300 s full-decode diagnostic (when QWEN3_ASR_300S_WAV is set):
        // compare single-shot prefill() vs 256-token prefill_chunk() end-to-end
        // greedy transcript on the exact 300 s fixture to verify repeat coverage.
        if let Ok(wav300) = std::env::var("QWEN3_ASR_300S_WAV") {
            drop(dec_rt);
            let packed8k = load_and_pack_weights(&snapshot, &cfg, DEFAULT_POOL_TOKENS)
                .expect("load_and_pack_weights 8192");
            let dec8k_ledger =
                NativeQwen3AsrDecoder::required(&native_lib_path, &packed8k.decoder_spec).unwrap();
            let mut dec8k = NativeQwen3AsrDecoder::load(
                &native_lib_path,
                &packed8k.decoder_spec,
                device,
                dec8k_ledger.total_bytes().unwrap(),
                &packed8k.decoder_weights,
            )
            .expect("NativeQwen3AsrDecoder::load 8192");
            let wav300_bytes = std::fs::read(&wav300).expect("reading QWEN3_ASR_300S_WAV");
            let pcm300 = cuteafd_loader_io::media::audio::decode_at_rate(
                &wav300_bytes,
                cuteafd_loader_io::media::audio::AudioFormat::Wav,
                AudioDecodeLimits::default(),
                16_000,
            )
            .expect("decode 300s wav");
            let encoded300 = audio_rt.encode_to_device(&pcm300).expect("encode 300s");
            let plan300 = build_asr_prompt_and_reserve_kv(
                &tokenizer,
                encoded300.token_count(),
                Some("English"),
                None,
                DEFAULT_POOL_TOKENS as usize,
                DEFAULT_MAX_NEW_TOKENS,
            )
            .expect("plan 300s");
            let pages8k: Vec<i32> =
                (0..(DEFAULT_POOL_TOKENS as i32 / QWEN3_ASR_DEC_PAGE_SIZE as i32)).collect();
            for chunked in [false, true] {
                let first_tok = if chunked {
                    let mut audio_off = 0usize;
                    let mut start = 0usize;
                    let mut last = 0u32;
                    while start < plan300.token_ids.len() {
                        let end = (start + CHUNK_SIZE).min(plan300.token_ids.len());
                        let ch = &plan300.token_ids[start..end];
                        let fin = end == plan300.token_ids.len();
                        let t = dec8k
                            .prefill_chunk(
                                ch,
                                start,
                                TOKEN_AUDIO_PAD,
                                Some(&encoded300),
                                audio_off,
                                &pages8k,
                                fin,
                                None,
                            )
                            .expect("300s prefill_chunk");
                        audio_off += ch.iter().filter(|&&id| id == TOKEN_AUDIO_PAD).count();
                        if let Some(tok) = t {
                            last = tok;
                        }
                        start = end;
                    }
                    last
                } else {
                    dec8k
                        .prefill(
                            &plan300.token_ids,
                            TOKEN_AUDIO_PAD,
                            Some(&encoded300),
                            &pages8k,
                            None,
                        )
                        .expect("300s prefill")
                };
                let mut gen = Vec::new();
                let mut next = first_tok;
                let mut pos = plan300.token_ids.len() as i32;
                while gen.len() < plan300.effective_max_new_tokens {
                    if cfg.eos_token_ids.contains(&next) {
                        break;
                    }
                    gen.push(next);
                    next = dec8k
                        .decode_one(next, pos, &pages8k, None)
                        .expect("300s decode_one");
                    pos += 1;
                }
                let raw = tokenizer.decode_ids(&gen, false).unwrap().text;
                let (_, txt) = parse_asr_output(&raw, Some("English"));
                let repeats = txt.matches("solo music").count();
                eprintln!(
                    "[300S_AUDIT chunked={chunked}] output_tokens={} chars={} repeats_solo_music={} tail={:?}",
                    gen.len(),
                    txt.len(),
                    repeats,
                    &txt[txt.len().saturating_sub(240)..]
                );
            }
        }
    }

    #[test]
    fn elastic_asr_arena_slices_conserve_exact_bytes_and_slack() {
        let audio_spec = build_audio_spec(QWEN3_ASR_MAX_SAMPLES);
        let dec_spec = build_decoder_spec(8192, true, 1e-6, 1e6);
        let audio_ledger = expected_audio_ledger(&audio_spec, 256);
        let dec_ledger = expected_decoder_ledger(&dec_spec);
        let slab = 16usize << 20;

        let slices = AsrElasticArenaSlices::compute(&audio_ledger, &dec_ledger, slab).unwrap();
        assert_eq!(slices.audio_weights.start, 0);
        assert_eq!(slices.audio_weights.end, slices.decoder_weights.start);
        assert_eq!(slices.weights.start, 0);
        assert_eq!(slices.weights.len() as u64, slices.active_weights_bytes);
        assert_eq!(slices.active_kv_bytes, 896 << 20);
        assert_eq!(
            slices.active_weights_bytes
                + slices.active_kv_bytes
                + slices.active_workspace_bytes
                + slices.slab_rounding_slack_bytes,
            slices.slot_bytes as u64
        );
        assert_eq!(slices.slot_bytes % slab, 0);
        assert_eq!(slices.slot_bytes, 156 * slab);
    }

    #[test]
    fn elastic_asr_ops_mid_prefill_and_mid_decode_eviction_return_evicted_without_faulting() {
        use crate::shared::elastic_vmm::{ElasticStageError, LaunchGate};
        use std::cell::RefCell;

        struct FakeAudio;
        impl AsrAudioOps for FakeAudio {
            type Encoded<'a> = usize;
            fn encode_audio(&mut self, pcm_16k: &[f32]) -> Result<Self::Encoded<'_>, Qwen3AsrError> {
                Ok(output_tokens_for_mel_frames(mel_frames_for_samples(pcm_16k.len())))
            }
            fn encoded_token_count<'a>(encoded: &Self::Encoded<'a>) -> usize
            where
                Self: 'a,
            {
                *encoded
            }
        }

        fn trigger_async_evict(gate: &Arc<LaunchGate>) -> std::thread::JoinHandle<u64> {
            let g = Arc::clone(gate);
            let h = std::thread::spawn(move || {
                g.close_and_drain(Duration::from_secs(1))
                    .expect("eviction drain must complete once current guard drops")
            });
            while gate.phase() != crate::shared::elastic_vmm::GatePhase::Closing
                && gate.phase() != crate::shared::elastic_vmm::GatePhase::Closed
            {
                std::thread::yield_now();
            }
            h
        }

        struct EvictingDecoder {
            gate: Arc<LaunchGate>,
            evict_on_chunk: Option<usize>,
            evict_on_decode: Option<usize>,
            chunks_seen: usize,
            decodes_seen: usize,
            evict_join: Option<std::thread::JoinHandle<u64>>,
            tokens: Vec<u32>,
        }
        impl AsrDecoderOps<FakeAudio> for EvictingDecoder {
            fn prefill(
                &mut self,
                _token_ids: &[u32],
                _encoded: &usize,
                _page_table: &[i32],
                _logits_out: Option<&mut [f32]>,
            ) -> Result<u32, Qwen3AsrError> {
                Ok(self.tokens[0])
            }
            fn prefill_chunk(
                &mut self,
                _token_ids: &[u32],
                _start_pos: usize,
                _encoded: &usize,
                _audio_offset: usize,
                _page_table: &[i32],
                finalize: bool,
                _logits_out: Option<&mut [f32]>,
            ) -> Result<Option<u32>, Qwen3AsrError> {
                let idx = self.chunks_seen;
                self.chunks_seen += 1;
                if self.evict_on_chunk == Some(idx) {
                    self.evict_join = Some(trigger_async_evict(&self.gate));
                }
                Ok(finalize.then_some(self.tokens[0]))
            }
            fn decode_one(
                &mut self,
                _token_id: u32,
                _pos: i32,
                _page_table: &[i32],
                _logits_out: Option<&mut [f32]>,
            ) -> Result<u32, Qwen3AsrError> {
                let idx = self.decodes_seen;
                self.decodes_seen += 1;
                if self.evict_on_decode == Some(idx) {
                    self.evict_join = Some(trigger_async_evict(&self.gate));
                }
                Ok(*self.tokens.get(idx + 1).unwrap_or(&TOKEN_IM_END))
            }
        }

        let tok = test_qwen2_tokenizer();
        let cfg = Qwen3AsrCheckpointConfig {
            rms_eps: 1e-6,
            rope_theta: 1e6,
            eos_token_ids: vec![TOKEN_ENDOFTEXT, TOKEN_IM_END],
            tie_word_embeddings: true,
        };
        let page_table: Vec<i32> = (0..128).collect();
        let mut logits = vec![0.0f32; QWEN3_ASR_DEC_VOCAB];
        let mut rng = 1u64;
        let cancelled = AtomicBool::new(false);
        // 30 s tone -> 390 audio tokens -> forces >= 2 256-token prefill chunks!
        let pcm_30s: Vec<f32> = (0..(30 * ASR_SAMPLE_RATE as usize))
            .map(|i| 0.25 * ((i as f32) * 0.05).sin())
            .collect();

        // Case 1: Eviction triggered after chunk 0 -> chunk 1 rejected cleanly as Evicted!
        let gate1 = Arc::new(LaunchGate::new());
        let gen1 = 1u64;
        gate1.open_for_waking(gen1).unwrap();
        gate1.promote_to_resident(gen1).unwrap();
        let err1: RefCell<Option<ElasticStageError>> = RefCell::new(None);
        let mut a1 = FakeAudio;
        let mut d1 = EvictingDecoder {
            gate: Arc::clone(&gate1),
            evict_on_chunk: Some(0),
            evict_on_decode: None,
            chunks_seen: 0,
            decodes_seen: 0,
            evict_join: None,
            tokens: vec![10, 11, TOKEN_IM_END],
        };
        let res1 = {
            let mut ga = ElasticAsrAudioOps {
                inner: &mut a1,
                gate: &gate1,
                pinned_gen: gen1,
                last_err: &err1,
                post_wait: None,
            };
            let mut gd = ElasticAsrDecoderOps {
                inner: &mut d1,
                gate: &gate1,
                pinned_gen: gen1,
                last_err: &err1,
            };
            run_single_transcription_pcm_with_prep(
                &mut ga,
                &mut gd,
                &tok,
                &cfg,
                &page_table,
                &mut logits,
                &mut rng,
                8192,
                64,
                None,
                &pcm_30s,
                Some("English"),
                None,
                0.0,
                &cancelled,
                || false,
                false,
                Duration::ZERO,
            )
        };
        assert!(res1.is_err());
        let evicted_gen1 = d1.evict_join.take().unwrap().join().unwrap();
        assert!(evicted_gen1 > gen1);
        let mapped1 = map_elastic_stage_err_to_asr_run(err1.into_inner().expect("elastic err"));
        assert!(matches!(mapped1, AsrRunError::Evicted(_)), "{mapped1:?}");
        let gw1 = asr_run_error_to_gateway(mapped1);
        assert_eq!(gw1.status(), 503);
        assert_eq!(gw1.code.as_deref(), Some("evicted_for_primary_kv"));
        assert_eq!(gw1.retry_after.as_ref().and_then(|v| v.to_str().ok()), Some("1"));
        assert_eq!(d1.chunks_seen, 1, "chunk 1 must never execute after eviction");

        // Case 2: Eviction mid-decode -> next decode_one rejected cleanly as Evicted!
        let gate2 = Arc::new(LaunchGate::new());
        let gen2 = 1u64;
        gate2.open_for_waking(gen2).unwrap();
        gate2.promote_to_resident(gen2).unwrap();
        let err2: RefCell<Option<ElasticStageError>> = RefCell::new(None);
        let mut a2 = FakeAudio;
        let mut d2 = EvictingDecoder {
            gate: Arc::clone(&gate2),
            evict_on_chunk: None,
            evict_on_decode: Some(0),
            chunks_seen: 0,
            decodes_seen: 0,
            evict_join: None,
            tokens: vec![10, 11, 12, TOKEN_IM_END],
        };
        let pcm_1s: Vec<f32> = (0..(ASR_SAMPLE_RATE as usize))
            .map(|i| 0.25 * ((i as f32) * 0.05).sin())
            .collect();
        let res2 = {
            let mut ga = ElasticAsrAudioOps {
                inner: &mut a2,
                gate: &gate2,
                pinned_gen: gen2,
                last_err: &err2,
                post_wait: None,
            };
            let mut gd = ElasticAsrDecoderOps {
                inner: &mut d2,
                gate: &gate2,
                pinned_gen: gen2,
                last_err: &err2,
            };
            run_single_transcription_pcm_with_prep(
                &mut ga,
                &mut gd,
                &tok,
                &cfg,
                &page_table,
                &mut logits,
                &mut rng,
                8192,
                64,
                None,
                &pcm_1s,
                Some("English"),
                None,
                0.0,
                &cancelled,
                || false,
                false,
                Duration::ZERO,
            )
        };
        assert!(res2.is_err());
        let evicted_gen2 = d2.evict_join.take().unwrap().join().unwrap();
        assert!(evicted_gen2 > gen2);
        let mapped2 = map_elastic_stage_err_to_asr_run(err2.into_inner().expect("elastic err"));
        assert!(matches!(mapped2, AsrRunError::Evicted(_)), "{mapped2:?}");
        assert_eq!(d2.decodes_seen, 1, "decode step 1 must never execute after eviction");

        // Case 3: Reload on next generation succeeds cleanly!
        let gen3 = evicted_gen2 + 1;
        gate2.open_for_waking(gen3).unwrap();
        gate2.promote_to_resident(gen3).unwrap();
        let err3: RefCell<Option<ElasticStageError>> = RefCell::new(None);
        d2.evict_on_decode = None;
        d2.decodes_seen = 0;
        let res3 = {
            let mut ga = ElasticAsrAudioOps {
                inner: &mut a2,
                gate: &gate2,
                pinned_gen: gen3,
                last_err: &err3,
                post_wait: None,
            };
            let mut gd = ElasticAsrDecoderOps {
                inner: &mut d2,
                gate: &gate2,
                pinned_gen: gen3,
                last_err: &err3,
            };
            run_single_transcription_pcm_with_prep(
                &mut ga,
                &mut gd,
                &tok,
                &cfg,
                &page_table,
                &mut logits,
                &mut rng,
                8192,
                64,
                None,
                &pcm_1s,
                Some("English"),
                None,
                0.0,
                &cancelled,
                || false,
                false,
                Duration::ZERO,
            )
        };
        assert!(res3.is_ok(), "reloaded generation must succeed: {res3:?}");
        assert!(err3.into_inner().is_none());

        // Case 4: BusyTimeout maps to 503 sidecar_busy + Retry-After: 1.
        let busy_gw = asr_run_error_to_gateway(map_elastic_stage_err_to_asr_run(
            ElasticStageError::BusyTimeout("asr stage timeout (500 ms)".into()),
        ));
        assert_eq!(busy_gw.status(), 503);
        assert_eq!(busy_gw.code.as_deref(), Some("sidecar_busy"));
        assert_eq!(
            busy_gw.retry_after.as_ref().and_then(|v| v.to_str().ok()),
            Some("1")
        );
    }
}
