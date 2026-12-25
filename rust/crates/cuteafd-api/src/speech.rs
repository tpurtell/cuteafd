//! OpenAI-compatible `POST /v1/audio/speech` surface for in-process TTS sidecars.
//!
//! PR 1 contract (`#1293`):
//! - Default `response_format = "wav"` (24 kHz mono PCM16 RIFF); `pcm` (raw
//!   24 kHz mono s16le) is also supported.
//! - Explicit HTTP `400 invalid_request_error` for unsupported formats
//!   (`mp3`, `opus`, `aac`, `flac`, `g711_ulaw`, `g711_alaw`), `speed != 1.0`,
//!   empty/whitespace `input`, `input.chars().count() > 4096`, non-empty
//!   `instructions`, or `stream_format == "sse"`.
//! - Faulted TTS sidecars fail closed with HTTP `503 sidecar_unavailable`
//!   (`Retry-After: 1`) without touching primary `/health`.
//! - Raw audio bytes are never logged anywhere.

use std::{future::Future, pin::Pin, sync::Arc};

use axum::{
    body::Bytes,
    extract::State,
    http::{header, HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::post,
    Json, Router,
};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::{
    openai::health::HealthWitness,
    sidecar::sidecar_unavailable_response,
    usage::{Details, UsageHandle},
};

pub const SPEECH_SAMPLE_RATE: u32 = 24_000;
pub const SPEECH_MAX_INPUT_CHARS: usize = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpeechFormat {
    Wav,
    Pcm,
}

impl SpeechFormat {
    pub const fn content_type(self) -> &'static str {
        match self {
            Self::Wav => "audio/wav",
            Self::Pcm => "audio/pcm",
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Wav => "wav",
            Self::Pcm => "pcm",
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct SpeechRequest {
    pub model: String,
    pub input: String,
    #[serde(default)]
    pub voice: Option<String>,
    #[serde(default)]
    pub response_format: Option<String>,
    #[serde(default)]
    pub language: Option<String>,
    #[serde(default)]
    pub speed: Option<f64>,
    #[serde(default)]
    pub instructions: Option<String>,
    #[serde(default)]
    pub stream_format: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ValidatedSpeechRequest {
    pub model: String,
    pub input: String,
    pub voice: Option<String>,
    pub response_format: SpeechFormat,
    pub language: Option<String>,
}

#[derive(Debug, Clone)]
pub struct SpeechOutput {
    pub pcm_i16: Vec<i16>,
    pub sample_rate: u32,
    pub text_tokens: u64,
    pub codec_frames: u64,
    pub hit_max_frames: bool,
}

#[derive(Debug, Clone)]
pub enum SpeechError {
    BadRequest { param: &'static str, message: String },
    Unavailable(String),
    Internal(String),
}

pub type SpeechFuture = Pin<Box<dyn Future<Output = Result<SpeechOutput, SpeechError>> + Send>>;

pub trait SpeechBackend: Send + Sync + 'static {
    fn synthesize(&self, request: ValidatedSpeechRequest) -> SpeechFuture;
}

/// Validate an incoming `/v1/audio/speech` JSON payload per PR 1 contract.
pub fn validate_speech_request(req: SpeechRequest) -> Result<ValidatedSpeechRequest, SpeechError> {
    if req.model.trim().is_empty() {
        return Err(SpeechError::BadRequest {
            param: "model",
            message: "model must not be empty".into(),
        });
    }
    if req.input.trim().is_empty() {
        return Err(SpeechError::BadRequest {
            param: "input",
            message: "input text must not be empty or whitespace-only".into(),
        });
    }
    let char_count = req.input.chars().count();
    if char_count > SPEECH_MAX_INPUT_CHARS {
        return Err(SpeechError::BadRequest {
            param: "input",
            message: format!(
                "input exceeds maximum length of {SPEECH_MAX_INPUT_CHARS} characters (got {char_count})"
            ),
        });
    }
    let response_format = match req.response_format.as_deref() {
        None => SpeechFormat::Wav,
        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
            "wav" => SpeechFormat::Wav,
            "pcm" => SpeechFormat::Pcm,
            other => {
                return Err(SpeechError::BadRequest {
                    param: "response_format",
                    message: format!(
                        "unsupported response_format '{other}'; supported formats are 'wav' (24 kHz mono PCM16) and 'pcm' (raw 24 kHz s16le)"
                    ),
                });
            }
        },
    };
    if let Some(speed) = req.speed {
        if !speed.is_finite() || (speed - 1.0).abs() > 1e-6 {
            return Err(SpeechError::BadRequest {
                param: "speed",
                message: format!(
                    "unsupported speed {speed}; Qwen3-TTS PR 1 supports only speed=1.0"
                ),
            });
        }
    }
    if let Some(instructions) = req.instructions.as_deref() {
        if !instructions.trim().is_empty() {
            return Err(SpeechError::BadRequest {
                param: "instructions",
                message: "instructions is unsupported on Qwen3-TTS-12Hz-0.6B-CustomVoice".into(),
            });
        }
    }
    if let Some(stream_format) = req.stream_format.as_deref() {
        let normalized = stream_format.trim().to_ascii_lowercase();
        if normalized != "audio" {
            return Err(SpeechError::BadRequest {
                param: "stream_format",
                message: format!(
                    "unsupported stream_format '{stream_format}'; only 'audio' (or omitted) is supported"
                ),
            });
        }
    }
    let voice = match req.voice {
        None => None,
        Some(v) => {
            let trimmed = v.trim();
            if trimmed.is_empty() {
                return Err(SpeechError::BadRequest {
                    param: "voice",
                    message: "voice must not be empty when provided".into(),
                });
            }
            Some(trimmed.to_owned())
        }
    };
    let language = match req.language {
        None => None,
        Some(lang) => {
            let trimmed = lang.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_owned())
            }
        }
    };

    Ok(ValidatedSpeechRequest {
        model: req.model,
        input: req.input,
        voice,
        response_format,
        language,
    })
}

/// Encode mono 16-bit signed PCM samples into a standard 44-byte RIFF WAVE container.
pub fn encode_wav_pcm16_mono(samples: &[i16], sample_rate: u32) -> Vec<u8> {
    let channels: u16 = 1;
    let bits_per_sample: u16 = 16;
    let block_align: u16 = channels * (bits_per_sample / 8);
    let byte_rate: u32 = sample_rate * u32::from(block_align);
    let data_bytes: u32 = (samples.len() * 2) as u32;
    let riff_chunk_size: u32 = 36u32.saturating_add(data_bytes);

    let mut out = Vec::with_capacity(44 + samples.len() * 2);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_chunk_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes()); // PCM fmt chunk size
    out.extend_from_slice(&1u16.to_le_bytes()); // audio format = 1 (PCM)
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&bits_per_sample.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &sample in samples {
        out.extend_from_slice(&sample.to_le_bytes());
    }
    out
}

/// Encode mono 16-bit signed PCM samples as raw little-endian bytes (`s16le`).
pub fn encode_raw_pcm16_le(samples: &[i16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 2);
    for &sample in samples {
        out.extend_from_slice(&sample.to_le_bytes());
    }
    out
}

pub fn speech_invalid_request(param: Option<&str>, message: impl Into<String>) -> Response {
    let message = crate::error::bounded_error_detail(&message.into());
    let body = json!({
        "error": {
            "message": message,
            "type": "invalid_request_error",
            "param": param,
            "code": "invalid_request_error",
        }
    });
    (StatusCode::BAD_REQUEST, Json(body)).into_response()
}

fn speech_internal_error(message: impl Into<String>) -> Response {
    let message = crate::error::bounded_error_detail(&message.into());
    let body = json!({
        "error": {
            "message": message,
            "type": "server_error",
            "param": Value::Null,
            "code": "server_error",
        }
    });
    (StatusCode::INTERNAL_SERVER_ERROR, Json(body)).into_response()
}

#[derive(Clone)]
struct SpeechState {
    model_id: String,
    backend: Arc<dyn SpeechBackend>,
    health: HealthWitness,
}

/// Mount an in-process `POST /v1/audio/speech` router for a TTS sidecar.
pub fn router(
    model_id: String,
    backend: Arc<dyn SpeechBackend>,
    health: HealthWitness,
) -> Router {
    let state = SpeechState {
        model_id,
        backend,
        health,
    };
    Router::new()
        .route("/v1/audio/speech", post(handle_speech))
        .with_state(state)
}

async fn handle_speech(
    State(state): State<SpeechState>,
    headers: HeaderMap,
    usage: Option<axum::Extension<UsageHandle>>,
    body: Bytes,
) -> Response {
    let parsed: SpeechRequest = match serde_json::from_slice(&body) {
        Ok(req) => req,
        Err(err) => {
            return speech_invalid_request(
                None,
                format!("invalid JSON body for /v1/audio/speech: {err}"),
            );
        }
    };
    let requested_model = parsed.model.clone();
    if let Some(axum::Extension(u)) = &usage {
        u.details(Details {
            model_requested: Some(requested_model.clone()),
            model_served: Some(state.model_id.clone()),
            n_audio: Some(1),
            ..Default::default()
        });
    }

    let validated = match validate_speech_request(parsed) {
        Ok(v) => v,
        Err(SpeechError::BadRequest { param, message }) => {
            return speech_invalid_request(Some(param), message);
        }
        Err(SpeechError::Unavailable(reason)) => {
            if let Some(axum::Extension(u)) = &usage {
                u.engine_error("sidecar_unavailable");
            }
            return sidecar_unavailable_response(
                "/v1/audio/speech",
                &headers,
                &requested_model,
                &reason,
            );
        }
        Err(SpeechError::Internal(msg)) => return speech_internal_error(msg),
    };

    if let Some(reason) = state.health.reason() {
        if let Some(axum::Extension(u)) = &usage {
            u.engine_error("sidecar_unavailable");
        }
        return sidecar_unavailable_response(
            "/v1/audio/speech",
            &headers,
            &requested_model,
            &reason,
        );
    }

    let format = validated.response_format;
    match state.backend.synthesize(validated).await {
        Ok(output) => {
            if let Some(axum::Extension(u)) = &usage {
                u.tokens(output.text_tokens, 0, output.codec_frames, 0);
                u.stop(if output.hit_max_frames { "length" } else { "stop" });
            }
            let payload = match format {
                SpeechFormat::Wav => encode_wav_pcm16_mono(&output.pcm_i16, output.sample_rate),
                SpeechFormat::Pcm => encode_raw_pcm16_le(&output.pcm_i16),
            };
            (
                StatusCode::OK,
                [
                    (header::CONTENT_TYPE, format.content_type()),
                    (header::CACHE_CONTROL, "no-store"),
                ],
                payload,
            )
                .into_response()
        }
        Err(SpeechError::BadRequest { param, message }) => {
            speech_invalid_request(Some(param), message)
        }
        Err(SpeechError::Unavailable(reason)) => {
            if let Some(axum::Extension(u)) = &usage {
                u.engine_error("sidecar_unavailable");
            }
            sidecar_unavailable_response("/v1/audio/speech", &headers, &requested_model, &reason)
        }
        Err(SpeechError::Internal(msg)) => {
            if let Some(reason) = state.health.reason() {
                if let Some(axum::Extension(u)) = &usage {
                    u.engine_error("sidecar_unavailable");
                }
                return sidecar_unavailable_response(
                    "/v1/audio/speech",
                    &headers,
                    &requested_model,
                    &reason,
                );
            }
            if let Some(axum::Extension(u)) = &usage {
                u.engine_error("worker");
            }
            speech_internal_error(msg)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn req_with(f: impl FnOnce(&mut SpeechRequest)) -> SpeechRequest {
        let mut r = SpeechRequest {
            model: "qwen3-tts".into(),
            input: "Hello world.".into(),
            voice: Some("vivian".into()),
            response_format: None,
            language: None,
            speed: None,
            instructions: None,
            stream_format: None,
        };
        f(&mut r);
        r
    }

    #[test]
    fn wav_header_and_pcm16_framing_are_exact_24khz_mono() {
        let samples = [0i16, 1000, -1000, i16::MAX, i16::MIN];
        let wav = encode_wav_pcm16_mono(&samples, SPEECH_SAMPLE_RATE);
        assert_eq!(wav.len(), 44 + samples.len() * 2);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(u32::from_le_bytes(wav[4..8].try_into().unwrap()), 36 + 10);
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(&wav[12..16], b"fmt ");
        assert_eq!(u32::from_le_bytes(wav[16..20].try_into().unwrap()), 16);
        assert_eq!(u16::from_le_bytes(wav[20..22].try_into().unwrap()), 1); // PCM
        assert_eq!(u16::from_le_bytes(wav[22..24].try_into().unwrap()), 1); // mono
        assert_eq!(u32::from_le_bytes(wav[24..28].try_into().unwrap()), 24_000);
        assert_eq!(u32::from_le_bytes(wav[28..32].try_into().unwrap()), 48_000);
        assert_eq!(u16::from_le_bytes(wav[32..34].try_into().unwrap()), 2);
        assert_eq!(u16::from_le_bytes(wav[34..36].try_into().unwrap()), 16);
        assert_eq!(&wav[36..40], b"data");
        assert_eq!(u32::from_le_bytes(wav[40..44].try_into().unwrap()), 10);
        assert_eq!(&wav[44..], &encode_raw_pcm16_le(&samples));
    }

    #[test]
    fn validation_defaults_to_wav_and_accepts_pcm() {
        let v = validate_speech_request(req_with(|_| {})).unwrap();
        assert_eq!(v.response_format, SpeechFormat::Wav);

        let v_pcm = validate_speech_request(req_with(|r| r.response_format = Some("PCM".into()))).unwrap();
        assert_eq!(v_pcm.response_format, SpeechFormat::Pcm);

        let v_audio = validate_speech_request(req_with(|r| r.stream_format = Some("audio".into()))).unwrap();
        assert_eq!(v_audio.response_format, SpeechFormat::Wav);

        let v_speed = validate_speech_request(req_with(|r| r.speed = Some(1.0))).unwrap();
        assert_eq!(v_speed.input, "Hello world.");
    }

    #[test]
    fn validation_rejects_unsupported_formats_speed_empty_long_instructions_and_sse() {
        for fmt in ["mp3", "opus", "aac", "flac", "g711_ulaw", "g711_alaw", "ogg"] {
            let err = validate_speech_request(req_with(|r| r.response_format = Some(fmt.into()))).unwrap_err();
            assert!(matches!(err, SpeechError::BadRequest { param: "response_format", .. }), "fmt={fmt}");
        }
        for bad_speed in [0.5, 1.25, 0.0, -1.0, f64::NAN, f64::INFINITY] {
            let err = validate_speech_request(req_with(|r| r.speed = Some(bad_speed))).unwrap_err();
            assert!(matches!(err, SpeechError::BadRequest { param: "speed", .. }), "speed={bad_speed}");
        }
        for empty in ["", "   \t\n "] {
            let err = validate_speech_request(req_with(|r| r.input = empty.into())).unwrap_err();
            assert!(matches!(err, SpeechError::BadRequest { param: "input", .. }));
        }
        let too_long = "a".repeat(SPEECH_MAX_INPUT_CHARS + 1);
        let err = validate_speech_request(req_with(|r| r.input = too_long)).unwrap_err();
        assert!(matches!(err, SpeechError::BadRequest { param: "input", .. }));
        // Exact boundary 4096 chars is accepted
        let at_limit = "a".repeat(SPEECH_MAX_INPUT_CHARS);
        assert!(validate_speech_request(req_with(|r| r.input = at_limit)).is_ok());

        let err = validate_speech_request(req_with(|r| r.instructions = Some("speak excitedly".into()))).unwrap_err();
        assert!(matches!(err, SpeechError::BadRequest { param: "instructions", .. }));
        // Empty/whitespace instructions is tolerated as absent
        assert!(validate_speech_request(req_with(|r| r.instructions = Some("   ".into()))).is_ok());

        let err = validate_speech_request(req_with(|r| r.stream_format = Some("sse".into()))).unwrap_err();
        assert!(matches!(err, SpeechError::BadRequest { param: "stream_format", .. }));
    }
}
