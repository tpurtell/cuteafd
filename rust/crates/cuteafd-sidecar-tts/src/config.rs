//! Standard HF checkpoint configuration (`config.json`, `generation_config.json`,
//! `speech_tokenizer/config.json`), built-in speakers, OpenAI voice aliases,
//! and Eric/Dylan dialect resolution for `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice`.

use std::{collections::BTreeMap, path::Path};

use anyhow::{bail, ensure, Context, Result};
use serde::Deserialize;

pub const DEFAULT_TTS_MODEL_ID: &str = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice";
pub const DEFAULT_TTS_REVISION: &str = "85e237c12c027371202489a0ec509ded67b5e4b5";
pub const DEFAULT_TTS_VOICE: &str = "vivian";

pub const BUILTIN_SPEAKERS: [&str; 9] = [
    "serena", "vivian", "uncle_fu", "ryan", "aiden", "ono_anna", "sohee", "eric", "dylan",
];

pub const OPENAI_VOICE_ALIASES: [&str; 13] = [
    "alloy", "ash", "ballad", "cedar", "coral", "echo", "fable", "marin", "nova", "onyx", "sage",
    "shimmer", "verse",
];

/// Validate a configured `--sidecar-tts-default-voice` value (CPU-only).
pub fn is_valid_default_voice(voice: &str) -> bool {
    let lower = voice.trim().to_ascii_lowercase();
    BUILTIN_SPEAKERS.contains(&lower.as_str()) || OPENAI_VOICE_ALIASES.contains(&lower.as_str())
}

#[derive(Debug, Clone, Deserialize)]
pub struct Qwen3TtsGenerationConfig {
    #[serde(default = "default_true")]
    pub do_sample: bool,
    #[serde(default = "default_rep_pen")]
    pub repetition_penalty: f32,
    #[serde(default = "default_temp")]
    pub temperature: f32,
    #[serde(default = "default_top_p")]
    pub top_p: f32,
    #[serde(default = "default_top_k")]
    pub top_k: u32,
    #[serde(default = "default_true")]
    pub subtalker_dosample: bool,
    #[serde(default = "default_temp")]
    pub subtalker_temperature: f32,
    #[serde(default = "default_top_p")]
    pub subtalker_top_p: f32,
    #[serde(default = "default_top_k")]
    pub subtalker_top_k: u32,
    #[serde(default = "default_max_new_tokens")]
    pub max_new_tokens: u32,
}

impl Default for Qwen3TtsGenerationConfig {
    fn default() -> Self {
        Self {
            do_sample: true,
            repetition_penalty: 1.05,
            temperature: 0.9,
            top_p: 1.0,
            top_k: 50,
            subtalker_dosample: true,
            subtalker_temperature: 0.9,
            subtalker_top_p: 1.0,
            subtalker_top_k: 50,
            max_new_tokens: 8192,
        }
    }
}

fn default_true() -> bool {
    true
}
fn default_rep_pen() -> f32 {
    1.05
}
fn default_temp() -> f32 {
    0.9
}
fn default_top_p() -> f32 {
    1.0
}
fn default_top_k() -> u32 {
    50
}
fn default_max_new_tokens() -> u32 {
    8192
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum DialectEntry {
    Flag(bool),
    Dialect(String),
}

impl DialectEntry {
    pub fn dialect(&self) -> Option<&str> {
        match self {
            Self::Flag(_) => None,
            Self::Dialect(name) if !name.is_empty() => Some(name.as_str()),
            Self::Dialect(_) => None,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct CodePredictorConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub num_code_groups: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TalkerConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub num_code_groups: usize,
    pub vocab_size: usize,
    pub text_hidden_size: usize,
    pub text_vocab_size: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f64,
    pub codec_bos_id: i32,
    pub codec_eos_token_id: i32,
    pub codec_pad_id: i32,
    pub codec_think_id: i32,
    pub codec_nothink_id: i32,
    pub codec_think_bos_id: i32,
    pub codec_think_eos_id: i32,
    pub codec_language_id: BTreeMap<String, i32>,
    pub spk_id: BTreeMap<String, i32>,
    #[serde(default)]
    pub spk_is_dialect: BTreeMap<String, DialectEntry>,
    pub code_predictor_config: CodePredictorConfig,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Qwen3TtsRootConfig {
    pub model_type: String,
    pub tokenizer_type: String,
    pub tts_model_size: String,
    pub tts_model_type: String,
    pub assistant_token_id: i32,
    pub im_start_token_id: i32,
    pub im_end_token_id: i32,
    pub tts_bos_token_id: i32,
    pub tts_eos_token_id: i32,
    pub tts_pad_token_id: i32,
    pub talker_config: TalkerConfig,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SpeechDecoderConfig {
    pub latent_dim: usize,
    pub codebook_dim: usize,
    pub codebook_size: usize,
    pub decoder_dim: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub head_dim: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub num_hidden_layers: usize,
    pub num_quantizers: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f64,
    pub sliding_window: usize,
    pub upsample_rates: Vec<usize>,
    pub upsampling_ratios: Vec<usize>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SpeechTokenizerConfig {
    pub model_type: String,
    pub output_sample_rate: u32,
    pub decode_upsample_rate: usize,
    pub decoder_config: SpeechDecoderConfig,
}

#[derive(Debug, Clone)]
pub struct Qwen3TtsConfig {
    pub root: Qwen3TtsRootConfig,
    pub generation: Qwen3TtsGenerationConfig,
    pub speech_tokenizer: SpeechTokenizerConfig,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedVoiceLanguage {
    pub speaker: String,
    pub speaker_id: i32,
    pub language_name: String,
    pub language_id: Option<i32>,
}

impl Qwen3TtsConfig {
    /// Load and strictly validate all three standard HF JSON configs from `snapshot`.
    pub fn from_snapshot(snapshot: &Path) -> Result<Self> {
        let root_path = snapshot.join("config.json");
        let root: Qwen3TtsRootConfig = serde_json::from_slice(
            &std::fs::read(&root_path)
                .with_context(|| format!("reading {}", root_path.display()))?,
        )
        .with_context(|| format!("parsing {}", root_path.display()))?;

        let gen_path = snapshot.join("generation_config.json");
        let generation: Qwen3TtsGenerationConfig = if gen_path.is_file() {
            serde_json::from_slice(
                &std::fs::read(&gen_path)
                    .with_context(|| format!("reading {}", gen_path.display()))?,
            )
            .with_context(|| format!("parsing {}", gen_path.display()))?
        } else {
            Qwen3TtsGenerationConfig::default()
        };

        let st_path = snapshot.join("speech_tokenizer/config.json");
        let speech_tokenizer: SpeechTokenizerConfig = serde_json::from_slice(
            &std::fs::read(&st_path).with_context(|| format!("reading {}", st_path.display()))?,
        )
        .with_context(|| format!("parsing {}", st_path.display()))?;

        let cfg = Self {
            root,
            generation,
            speech_tokenizer,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Construct the exact verified `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice`
    /// configuration for pure-CPU unit tests.
    pub fn custom_voice_0b6_default() -> Self {
        let mut codec_language_id = BTreeMap::new();
        for (k, v) in [
            ("beijing_dialect", 2074),
            ("chinese", 2055),
            ("english", 2050),
            ("french", 2061),
            ("german", 2053),
            ("italian", 2070),
            ("japanese", 2058),
            ("korean", 2064),
            ("portuguese", 2071),
            ("russian", 2069),
            ("sichuan_dialect", 2062),
            ("spanish", 2054),
        ] {
            codec_language_id.insert(k.into(), v);
        }
        let mut spk_id = BTreeMap::new();
        for (k, v) in [
            ("aiden", 2861),
            ("dylan", 2878),
            ("eric", 2875),
            ("ono_anna", 2873),
            ("ryan", 3061),
            ("serena", 3066),
            ("sohee", 2864),
            ("uncle_fu", 3010),
            ("vivian", 3065),
        ] {
            spk_id.insert(k.into(), v);
        }
        let mut spk_is_dialect = BTreeMap::new();
        for k in ["aiden", "ono_anna", "ryan", "serena", "sohee", "uncle_fu", "vivian"] {
            spk_is_dialect.insert(k.into(), DialectEntry::Flag(false));
        }
        spk_is_dialect.insert("eric".into(), DialectEntry::Dialect("sichuan_dialect".into()));
        spk_is_dialect.insert("dylan".into(), DialectEntry::Dialect("beijing_dialect".into()));

        Self {
            root: Qwen3TtsRootConfig {
                model_type: "qwen3_tts".into(),
                tokenizer_type: "qwen3_tts_tokenizer_12hz".into(),
                tts_model_size: "0b6".into(),
                tts_model_type: "custom_voice".into(),
                assistant_token_id: 77091,
                im_start_token_id: 151644,
                im_end_token_id: 151645,
                tts_bos_token_id: 151672,
                tts_eos_token_id: 151673,
                tts_pad_token_id: 151671,
                talker_config: TalkerConfig {
                    hidden_size: 1024,
                    intermediate_size: 3072,
                    num_hidden_layers: 28,
                    num_attention_heads: 16,
                    num_key_value_heads: 8,
                    head_dim: 128,
                    num_code_groups: 16,
                    vocab_size: 3072,
                    text_hidden_size: 2048,
                    text_vocab_size: 151936,
                    rms_norm_eps: 1e-6,
                    rope_theta: 1_000_000.0,
                    codec_bos_id: 2149,
                    codec_eos_token_id: 2150,
                    codec_pad_id: 2148,
                    codec_think_id: 2154,
                    codec_nothink_id: 2155,
                    codec_think_bos_id: 2156,
                    codec_think_eos_id: 2157,
                    codec_language_id,
                    spk_id,
                    spk_is_dialect,
                    code_predictor_config: CodePredictorConfig {
                        hidden_size: 1024,
                        intermediate_size: 3072,
                        num_hidden_layers: 5,
                        num_attention_heads: 16,
                        num_key_value_heads: 8,
                        head_dim: 128,
                        num_code_groups: 16,
                        vocab_size: 2048,
                        rms_norm_eps: 1e-6,
                        rope_theta: 1_000_000.0,
                    },
                },
            },
            generation: Qwen3TtsGenerationConfig::default(),
            speech_tokenizer: SpeechTokenizerConfig {
                model_type: "qwen3_tts_tokenizer_12hz".into(),
                output_sample_rate: 24_000,
                decode_upsample_rate: 1920,
                decoder_config: SpeechDecoderConfig {
                    latent_dim: 1024,
                    codebook_dim: 512,
                    codebook_size: 2048,
                    decoder_dim: 1536,
                    hidden_size: 512,
                    intermediate_size: 1024,
                    head_dim: 64,
                    num_attention_heads: 16,
                    num_key_value_heads: 16,
                    num_hidden_layers: 8,
                    num_quantizers: 16,
                    rms_norm_eps: 1e-5,
                    rope_theta: 10_000.0,
                    sliding_window: 72,
                    upsample_rates: vec![8, 5, 4, 3],
                    upsampling_ratios: vec![2, 2],
                },
            },
        }
    }
}

impl Qwen3TtsRootConfig {
    pub(crate) fn validate_talker(&self) -> Result<()> {
        let r = self;
        let t = &r.talker_config;
        let cp = &t.code_predictor_config;
        ensure!(r.model_type == "qwen3_tts", "expected model_type='qwen3_tts', got {:?}", r.model_type);
        ensure!(
            r.tts_model_size == "0b6",
            "expected tts_model_size='0b6', got {:?}",
            r.tts_model_size
        );
        ensure!(
            r.tokenizer_type == "qwen3_tts_tokenizer_12hz",
            "expected tokenizer_type='qwen3_tts_tokenizer_12hz', got {:?}",
            r.tokenizer_type
        );
        ensure!(
            t.hidden_size == 1024
                && t.intermediate_size == 3072
                && t.num_hidden_layers == 28
                && t.num_attention_heads == 16
                && t.num_key_value_heads == 8
                && t.head_dim == 128
                && t.num_code_groups == 16
                && t.vocab_size == 3072
                && t.text_hidden_size == 2048
                && t.text_vocab_size == 151_936,
            "unsupported Qwen3-TTS Talker geometry"
        );
        ensure!(
            cp.hidden_size == 1024
                && cp.intermediate_size == 3072
                && cp.num_hidden_layers == 5
                && cp.num_attention_heads == 16
                && cp.num_key_value_heads == 8
                && cp.head_dim == 128
                && cp.num_code_groups == 16
                && cp.vocab_size == 2048,
            "unsupported Qwen3-TTS Code Predictor geometry"
        );
        let codec_vocab = i32::try_from(t.vocab_size).context("talker vocab_size exceeds i32")?;
        for (name, id) in [
            ("codec_pad_id", t.codec_pad_id),
            ("codec_bos_id", t.codec_bos_id),
            ("codec_eos_token_id", t.codec_eos_token_id),
            ("codec_think_id", t.codec_think_id),
            ("codec_nothink_id", t.codec_nothink_id),
            ("codec_think_bos_id", t.codec_think_bos_id),
            ("codec_think_eos_id", t.codec_think_eos_id),
        ] {
            ensure!(
                (0..codec_vocab).contains(&id),
                "talker_config.{name} ({id}) must be in 0..{codec_vocab}"
            );
        }
        for (speaker, &id) in &t.spk_id {
            ensure!(
                (0..codec_vocab).contains(&id),
                "talker_config.spk_id[{speaker:?}] ({id}) must be in 0..{codec_vocab}"
            );
        }
        for (language, &id) in &t.codec_language_id {
            ensure!(
                (0..codec_vocab).contains(&id),
                "talker_config.codec_language_id[{language:?}] ({id}) must be in 0..{codec_vocab}"
            );
        }
        let text_vocab =
            i32::try_from(t.text_vocab_size).context("talker text_vocab_size exceeds i32")?;
        for (name, id) in [
            ("assistant_token_id", r.assistant_token_id),
            ("im_start_token_id", r.im_start_token_id),
            ("im_end_token_id", r.im_end_token_id),
            ("tts_bos_token_id", r.tts_bos_token_id),
            ("tts_eos_token_id", r.tts_eos_token_id),
            ("tts_pad_token_id", r.tts_pad_token_id),
        ] {
            ensure!(
                (0..text_vocab).contains(&id),
                "{name} ({id}) must be in 0..{text_vocab}"
            );
        }
        Ok(())
    }
}

impl Qwen3TtsConfig {
    pub fn validate(&self) -> Result<()> {
        let r = &self.root;
        ensure!(
            r.tts_model_type == "custom_voice",
            "serving requires tts_model_type='custom_voice', got {:?}",
            r.tts_model_type
        );
        r.validate_talker()?;
        let st = &self.speech_tokenizer;
        let d = &st.decoder_config;

        ensure!(
            st.output_sample_rate == 24_000
                && st.decode_upsample_rate == 1920
                && d.latent_dim == 1024
                && d.codebook_dim == 512
                && d.codebook_size == 2048
                && d.decoder_dim == 1536
                && d.hidden_size == 512
                && d.intermediate_size == 1024
                && d.head_dim == 64
                && d.num_attention_heads == 16
                && d.num_key_value_heads == 16
                && d.num_hidden_layers == 8
                && d.num_quantizers == 16
                && d.sliding_window == 72
                && d.upsample_rates == [8, 5, 4, 3]
                && d.upsampling_ratios == [2, 2],
            "unsupported Qwen3-TTS 12Hz decoder geometry"
        );
        ensure!(
            !r.talker_config.spk_id.is_empty(),
            "CustomVoice checkpoint must declare non-empty talker_config.spk_id"
        );
        let g = &self.generation;
        ensure!(
            g.repetition_penalty.is_finite() && g.repetition_penalty > 0.0,
            "generation.repetition_penalty ({}) must be finite and > 0",
            g.repetition_penalty
        );
        if g.do_sample {
            ensure!(
                g.temperature.is_finite() && g.temperature >= 0.0,
                "generation.temperature ({}) must be finite and >= 0",
                g.temperature
            );
            ensure!(
                g.top_p.is_finite() && g.top_p > 0.0 && g.top_p <= 1.0,
                "generation.top_p ({}) must be in (0, 1]",
                g.top_p
            );
        }
        if g.subtalker_dosample {
            ensure!(
                g.subtalker_temperature.is_finite() && g.subtalker_temperature >= 0.0,
                "generation.subtalker_temperature ({}) must be finite and >= 0",
                g.subtalker_temperature
            );
            ensure!(
                g.subtalker_top_p.is_finite() && g.subtalker_top_p > 0.0 && g.subtalker_top_p <= 1.0,
                "generation.subtalker_top_p ({}) must be in (0, 1]",
                g.subtalker_top_p
            );
        }
        Ok(())
    }

    pub fn advertised_voices(&self) -> Vec<String> {
        let mut out: Vec<String> = self.root.talker_config.spk_id.keys().cloned().collect();
        for alias in OPENAI_VOICE_ALIASES {
            if !out.iter().any(|v| v == alias) {
                out.push(alias.to_owned());
            }
        }
        out
    }

    pub fn advertised_languages(&self) -> Vec<String> {
        let mut out = vec!["auto".to_owned()];
        out.extend(self.root.talker_config.codec_language_id.keys().cloned());
        out
    }

    /// Resolve voice (built-in speaker or OpenAI alias), language, and Eric/Dylan dialect rules
    /// matching `modeling_qwen3_tts.py:2102-2122`.
    pub fn resolve_voice_and_language(
        &self,
        requested_voice: Option<&str>,
        requested_language: Option<&str>,
        default_voice: &str,
    ) -> Result<ResolvedVoiceLanguage> {
        let tc = &self.root.talker_config;
        let default_speaker = self.map_voice_name(default_voice, DEFAULT_TTS_VOICE)?;
        let speaker = match requested_voice {
            None => default_speaker,
            Some(v) => self.map_voice_name(v, &default_speaker)?,
        };
        let &speaker_id = tc
            .spk_id
            .get(&speaker)
            .with_context(|| format!("resolved speaker '{speaker}' missing from config spk_id"))?;

        let raw_lang = requested_language
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("auto")
            .to_ascii_lowercase();

        let mut language_name = raw_lang.clone();
        let mut language_id = if raw_lang == "auto" {
            None
        } else {
            match tc.codec_language_id.get(&raw_lang) {
                Some(&id) => Some(id),
                None => {
                    let supported = self.advertised_languages().join(", ");
                    bail!("unsupported language '{raw_lang}'; supported languages: {supported}");
                }
            }
        };

        // Official dialect wiring (`modeling_qwen3_tts.py:2118-2122`):
        // whenever language is "chinese" or "auto", eric -> sichuan_dialect (2062)
        // and dylan -> beijing_dialect (2074).
        if matches!(raw_lang.as_str(), "chinese" | "auto") {
            if let Some(dialect) = tc.spk_is_dialect.get(&speaker).and_then(DialectEntry::dialect) {
                if let Some(&dialect_id) = tc.codec_language_id.get(dialect) {
                    language_name = dialect.to_owned();
                    language_id = Some(dialect_id);
                }
            }
        }

        Ok(ResolvedVoiceLanguage {
            speaker,
            speaker_id,
            language_name,
            language_id,
        })
    }

    fn map_voice_name(&self, raw: &str, fallback_for_alloy: &str) -> Result<String> {
        let tc = &self.root.talker_config;
        let lower = raw.trim().to_ascii_lowercase();
        if tc.spk_id.contains_key(&lower) {
            return Ok(lower);
        }
        // Deterministic OpenAI Speech + Realtime voice alias mapping onto
        // non-dialect built-in speakers so English requests using OpenAI
        // aliases with language="auto" never bind a regional Chinese dialect
        // unexpectedly.
        let mapped = match lower.as_str() {
            "alloy" => fallback_for_alloy,
            "shimmer" | "fable" => "serena",
            "marin" => "vivian",
            "nova" => "sohee",
            "coral" => "ono_anna",
            "echo" | "ballad" => "ryan",
            "ash" | "onyx" | "verse" => "aiden",
            "sage" | "cedar" => "uncle_fu",
            _ => {
                let supported = self.advertised_voices().join(", ");
                bail!("unsupported voice '{raw}'; supported voices: {supported}");
            }
        };
        if tc.spk_id.contains_key(mapped) {
            Ok(mapped.to_owned())
        } else {
            Ok(DEFAULT_TTS_VOICE.to_owned())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dialect_mapping_binds_eric_and_dylan_for_chinese_and_auto_only() {
        let cfg = Qwen3TtsConfig::custom_voice_0b6_default();

        // eric + auto/chinese -> sichuan_dialect (2062)
        for lang in [None, Some("auto"), Some("Auto"), Some("chinese"), Some("Chinese")] {
            let r = cfg
                .resolve_voice_and_language(Some("eric"), lang, DEFAULT_TTS_VOICE)
                .unwrap();
            assert_eq!(r.speaker, "eric");
            assert_eq!(r.speaker_id, 2875);
            assert_eq!(r.language_name, "sichuan_dialect");
            assert_eq!(r.language_id, Some(2062));
        }

        // dylan + auto/chinese -> beijing_dialect (2074)
        for lang in [None, Some("auto"), Some("chinese")] {
            let r = cfg
                .resolve_voice_and_language(Some("Dylan"), lang, DEFAULT_TTS_VOICE)
                .unwrap();
            assert_eq!(r.speaker, "dylan");
            assert_eq!(r.speaker_id, 2878);
            assert_eq!(r.language_name, "beijing_dialect");
            assert_eq!(r.language_id, Some(2074));
        }

        // eric + explicit english -> english (2050), NOT dialect!
        let eric_en = cfg
            .resolve_voice_and_language(Some("eric"), Some("english"), DEFAULT_TTS_VOICE)
            .unwrap();
        assert_eq!(eric_en.language_name, "english");
        assert_eq!(eric_en.language_id, Some(2050));

        // non-dialect speaker + auto -> language_id = None (codec_nothink)
        let viv_auto = cfg
            .resolve_voice_and_language(Some("vivian"), None, DEFAULT_TTS_VOICE)
            .unwrap();
        assert_eq!(viv_auto.speaker, "vivian");
        assert_eq!(viv_auto.speaker_id, 3065);
        assert_eq!(viv_auto.language_id, None);
    }

    #[test]
    fn openai_voice_aliases_resolve_deterministically_and_never_force_chinese_dialect() {
        let cfg = Qwen3TtsConfig::custom_voice_0b6_default();
        for (alias, expected) in [
            ("alloy", "vivian"),
            ("ash", "aiden"),
            ("ballad", "ryan"),
            ("cedar", "uncle_fu"),
            ("coral", "ono_anna"),
            ("echo", "ryan"),
            ("fable", "serena"),
            ("marin", "vivian"),
            ("nova", "sohee"),
            ("onyx", "aiden"),
            ("sage", "uncle_fu"),
            ("shimmer", "serena"),
            ("verse", "aiden"),
        ] {
            assert!(is_valid_default_voice(alias), "alias={alias}");
            let r = cfg
                .resolve_voice_and_language(Some(alias), None, DEFAULT_TTS_VOICE)
                .unwrap();
            assert_eq!(r.speaker, expected, "alias={alias}");
            assert_eq!(
                r.language_id, None,
                "OpenAI alias {alias} with language=auto must not bind a dialect"
            );
        }

        // Custom default voice overrides alloy and omitted voice
        let custom = cfg
            .resolve_voice_and_language(None, Some("english"), "ryan")
            .unwrap();
        assert_eq!(custom.speaker, "ryan");
        assert_eq!(custom.speaker_id, 3061);
        assert_eq!(custom.language_id, Some(2050));

        // Unknown voice & unknown language fail cleanly
        assert!(cfg.resolve_voice_and_language(Some("not_a_voice"), None, "vivian").is_err());
        assert!(cfg.resolve_voice_and_language(Some("vivian"), Some("klingon"), "vivian").is_err());
    }

    #[test]
    fn validate_rejects_out_of_range_codec_special_speaker_and_language_ids() {
        let base = Qwen3TtsConfig::custom_voice_0b6_default();
        base.validate().unwrap();
        let oob_values = [-1i32, 3072i32, 9999i32];

        for bad in oob_values {
            let mut c = base.clone();
            c.root.talker_config.codec_pad_id = bad;
            assert!(c.validate().is_err(), "codec_pad_id={bad}");

            let mut c = base.clone();
            c.root.talker_config.codec_bos_id = bad;
            assert!(c.validate().is_err(), "codec_bos_id={bad}");

            let mut c = base.clone();
            c.root.talker_config.codec_eos_token_id = bad;
            assert!(c.validate().is_err(), "codec_eos_token_id={bad}");

            let mut c = base.clone();
            c.root.talker_config.codec_think_id = bad;
            assert!(c.validate().is_err(), "codec_think_id={bad}");

            let mut c = base.clone();
            c.root.talker_config.codec_nothink_id = bad;
            assert!(c.validate().is_err(), "codec_nothink_id={bad}");

            let mut c = base.clone();
            c.root.talker_config.codec_think_bos_id = bad;
            assert!(c.validate().is_err(), "codec_think_bos_id={bad}");

            let mut c = base.clone();
            c.root.talker_config.codec_think_eos_id = bad;
            assert!(c.validate().is_err(), "codec_think_eos_id={bad}");

            let mut c = base.clone();
            c.root.talker_config.spk_id.insert("vivian".into(), bad);
            assert!(c.validate().is_err(), "spk_id={bad}");

            let mut c = base.clone();
            c.root
                .talker_config
                .codec_language_id
                .insert("english".into(), bad);
            assert!(c.validate().is_err(), "codec_language_id={bad}");
        }
    }
}
