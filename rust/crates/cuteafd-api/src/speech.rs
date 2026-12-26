//! OpenAI-compatible `POST /v1/audio/speech` surface for in-process TTS sidecars.
//!
//! Contract (`#1293`):
//! - Default `response_format = "wav"` (buffered 24 kHz mono PCM16 RIFF with
//!   exact header byte lengths); `pcm` (raw 24 kHz mono s16le) streams chunks
//!   incrementally over HTTP as each sentence/segment finishes decoding.
//! - Raw g711_ulaw and g711_alaw stream 8 kHz mono bytes.
//! - Explicit HTTP `400 invalid_request_error` for unsupported formats, out-of-range speeds,
//!   empty/whitespace `input`, `input.chars().count() > 4096`, non-empty
//!   `instructions`, or `stream_format == "sse"`.
//! - Faulted TTS sidecars fail closed with HTTP `503 sidecar_unavailable`
//!   (`Retry-After: 1`) without touching primary `/health`.
//! - Raw audio bytes are never logged anywhere.

use std::{future::Future, pin::Pin, sync::Arc};

use axum::{
    body::{Body, Bytes},
    extract::{rejection::BytesRejection, DefaultBodyLimit, State},
    http::{header, HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::post,
    Json, Router,
};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::{
    gateway::{ErrorKind, GatewayError},
    openai::health::HealthWitness,
    sidecar::sidecar_unavailable_response,
    usage::{Details, UsageHandle},
};

mod tempo;
use tempo::Tempo;
mod compressed;
pub use compressed::Compression;
mod encoder;
pub use encoder::{SpeechEncoder, G711};

pub const SPEECH_SAMPLE_RATE: u32 = 24_000;
const MAX_BUFFERED_SAMPLES: usize = 600 * SPEECH_SAMPLE_RATE as usize;
pub const SPEECH_MAX_INPUT_CHARS: usize = 4096;
/// Explicit shared body size limit enforced uniformly by both the pre-endpoint
/// sidecar middleware and the nested `/v1/audio/speech` router.
pub const SPEECH_MAX_BODY_BYTES: usize = 1 << 20;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpeechFormat {
    Wav,
    Pcm,
    G711(G711),
    Compressed(Compression),
}

impl SpeechFormat {
    pub const fn content_type(self) -> &'static str {
        match self {
            Self::Compressed(codec) => codec.spec().1,
            Self::Wav => "audio/wav",
            Self::Pcm => "audio/pcm",
            Self::G711(G711::Ulaw) => "audio/pcmu",
            Self::G711(G711::Alaw) => "audio/pcma",
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Compressed(codec) => codec.spec().0,
            Self::Wav => "wav",
            Self::Pcm => "pcm",
            Self::G711(G711::Ulaw) => "g711_ulaw",
            Self::G711(G711::Alaw) => "g711_alaw",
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
pub struct SpeechChunk {
    pub pcm_i16: Vec<i16>,
    pub sample_rate: u32,
    pub text_tokens: u64,
    pub codec_frames: u64,
    pub hit_max_frames: bool,
}

impl SpeechChunk {
    /// All raw and compressed speech encoders consume native mono PCM16.
    pub fn check_native_rate(self) -> Result<Self, SpeechError> {
        if self.sample_rate != SPEECH_SAMPLE_RATE {
            return Err(SpeechError::Internal("unexpected speech sample rate".into()));
        }
        Ok(self)
    }
}

#[derive(Debug, Clone)]
pub enum SpeechError {
    BadRequest { param: &'static str, message: String },
    Unavailable(String),
    Busy(String),
    Evicted(String),
    Internal(String),
}

pub type SpeechFuture = Pin<Box<dyn Future<Output = Result<SpeechOutput, SpeechError>> + Send>>;
pub type SpeechChunkReceiver = tokio::sync::mpsc::Receiver<Result<SpeechChunk, SpeechError>>;
pub type SpeechStreamFuture =
    Pin<Box<dyn Future<Output = Result<SpeechChunkReceiver, SpeechError>> + Send>>;

pub trait SpeechBackend: Send + Sync + 'static {
    fn synthesize(&self, request: ValidatedSpeechRequest) -> SpeechFuture;

    /// Emit incremental PCM16 for all HTTP formats. Preserve WAV text splitting
    /// even though its collector now consumes chunks. The default wraps
    /// [`Self::synthesize`] into one chunk.
    fn synthesize_stream(&self, request: ValidatedSpeechRequest) -> SpeechStreamFuture {
        let fut = self.synthesize(request);
        Box::pin(async move {
            let output = fut.await?;
            let (tx, rx) = tokio::sync::mpsc::channel(1);
            let _ = tx
                .send(Ok(SpeechChunk {
                    pcm_i16: output.pcm_i16,
                    sample_rate: output.sample_rate,
                    text_tokens: output.text_tokens,
                    codec_frames: output.codec_frames,
                    hit_max_frames: output.hit_max_frames,
                }))
                .await;
            Ok(rx)
        })
    }
}

/// Validate an incoming `/v1/audio/speech` JSON payload.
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
            "flac" => SpeechFormat::Compressed(Compression::Flac),
            "mp3" => SpeechFormat::Compressed(Compression::Mp3),
            "opus" => SpeechFormat::Compressed(Compression::Opus),
            "aac" => SpeechFormat::Compressed(Compression::Aac),
            "wav" => SpeechFormat::Wav,
            "pcm" => SpeechFormat::Pcm,
            "g711_ulaw" => SpeechFormat::G711(G711::Ulaw),
            "g711_alaw" => SpeechFormat::G711(G711::Alaw),
            other => {
                return Err(SpeechError::BadRequest {
                    param: "response_format",
                    message: format!(
                        "unsupported response_format '{other}'; supported formats are 'flac', 'mp3', 'opus', 'aac', 'wav' (24 kHz mono PCM16), 'pcm' (raw 24 kHz s16le), 'g711_ulaw' and 'g711_alaw' (8 kHz mono)"
                    ),
                });
            }
        },
    };
    if let Some(speed) = req.speed {
        if !(0.25..=4.0).contains(&speed) {
            return Err(SpeechError::BadRequest {
                param: "speed",
                message: format!(
                    "unsupported speed {speed}; expected 0.25 through 4.0"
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
        .layer(DefaultBodyLimit::max(SPEECH_MAX_BODY_BYTES))
        .with_state(state)
}

fn speech_elastic_503_response(
    requested_model: &str,
    code: &'static str,
    reason: &str,
) -> Response {
    let message = crate::error::bounded_error_detail(&format!(
        "sidecar model '{requested_model}' is unavailable: {reason}"
    ));
    let body = json!({
        "error": {
            "message": message,
            "type": "server_error",
            "param": "model",
            "code": code,
        }
    });
    let mut response = (StatusCode::SERVICE_UNAVAILABLE, Json(body)).into_response();
    response
        .headers_mut()
        .insert(header::RETRY_AFTER, header::HeaderValue::from_static("1"));
    response
}

fn speech_error_response(
    err: SpeechError,
    state: &SpeechState,
    headers: &HeaderMap,
    requested_model: &str,
    usage: Option<&UsageHandle>,
) -> Response {
    match err {
        SpeechError::BadRequest { param, message } => speech_invalid_request(Some(param), message),
        SpeechError::Unavailable(reason) => {
            if let Some(u) = usage {
                u.engine_error("sidecar_unavailable");
            }
            sidecar_unavailable_response("/v1/audio/speech", headers, requested_model, &reason)
        }
        SpeechError::Busy(reason) => {
            if let Some(u) = usage {
                u.engine_error("sidecar_busy");
            }
            speech_elastic_503_response(requested_model, "sidecar_busy", &reason)
        }
        SpeechError::Evicted(reason) => {
            if let Some(u) = usage {
                u.engine_error("evicted_for_primary_kv");
            }
            speech_elastic_503_response(requested_model, "evicted_for_primary_kv", &reason)
        }
        SpeechError::Internal(msg) => {
            if let Some(reason) = state.health.reason() {
                if let Some(u) = usage {
                    u.engine_error("sidecar_unavailable");
                }
                return sidecar_unavailable_response(
                    "/v1/audio/speech",
                    headers,
                    requested_model,
                    &reason,
                );
            }
            if let Some(u) = usage {
                u.engine_error("worker");
            }
            speech_internal_error(msg)
        }
    }
}

struct StreamUsageGuard {
    usage: Option<UsageHandle>,
    text_tokens: u64,
    codec_frames: u64,
    hit_max_frames: bool,
    finalized: bool,
}

impl StreamUsageGuard {
    fn new(usage: Option<UsageHandle>) -> Self {
        Self {
            usage,
            text_tokens: 0,
            codec_frames: 0,
            hit_max_frames: false,
            finalized: false,
        }
    }

    fn record_chunk(&mut self, chunk: &SpeechChunk) {
        self.text_tokens = self.text_tokens.saturating_add(chunk.text_tokens);
        self.codec_frames = self.codec_frames.saturating_add(chunk.codec_frames);
        self.hit_max_frames |= chunk.hit_max_frames;
    }

    fn finish_ok(&mut self) {
        if !self.finalized {
            self.finalized = true;
            if let Some(u) = &self.usage {
                u.tokens(self.text_tokens, 0, self.codec_frames, 0);
                u.stop(if self.hit_max_frames { "length" } else { "stop" });
            }
        }
    }

    fn finish_err(&mut self, code: &'static str) {
        if !self.finalized {
            self.finalized = true;
            if let Some(u) = &self.usage {
                u.tokens(self.text_tokens, 0, self.codec_frames, 0);
                u.engine_error(code);
            }
        }
    }
}

impl Drop for StreamUsageGuard {
    fn drop(&mut self) {
        if !self.finalized {
            self.finalized = true;
            if let Some(u) = &self.usage {
                u.tokens(self.text_tokens, 0, self.codec_frames, 0);
                u.stop("cancelled");
            }
        }
    }
}

async fn collect_pcm(
    backend: &dyn SpeechBackend,
    request: ValidatedSpeechRequest,
    speed: f64,
    usage: &mut StreamUsageGuard,
) -> Result<Vec<i16>, SpeechError> {
    let mut rx = backend.synthesize_stream(request).await?;
    let mut pcm = Vec::new();
    while let Some(chunk) = rx.recv().await {
        let chunk = chunk?;
        usage.record_chunk(&chunk);
        let chunk = chunk.check_native_rate()?;
        // Reject before growing either the native buffer or the tempo output.
        // Dropping rx also cancels synthesis of any remaining pieces.
        let total = pcm.len().saturating_add(chunk.pcm_i16.len());
        if total > MAX_BUFFERED_SAMPLES || (total as f64 / speed).round() > MAX_BUFFERED_SAMPLES as f64 {
            return Err(SpeechError::Unavailable(
                "buffered speech exceeds 10 minutes before or after speed adjustment".into(),
            ));
        }
        pcm.extend(chunk.pcm_i16);
    }
    if pcm.is_empty() {
        return Err(SpeechError::Internal("empty speech output".into()));
    }
    Ok(Tempo::new(speed).push(pcm, true).await)
}

async fn handle_speech(
    State(state): State<SpeechState>,
    headers: HeaderMap,
    usage: Option<axum::Extension<UsageHandle>>,
    body: Result<Bytes, BytesRejection>,
) -> Response {
    let body = match body {
        Ok(bytes) => bytes,
        Err(err) => {
            if err.status() == StatusCode::PAYLOAD_TOO_LARGE {
                return GatewayError::new(
                    ErrorKind::RequestTooLarge,
                    format!("request body exceeds {SPEECH_MAX_BODY_BYTES} byte limit"),
                )
                .openai_response();
            }
            return speech_invalid_request(
                None,
                format!("failed to read request body for /v1/audio/speech: {}", err.body_text()),
            );
        }
    };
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

    // Speed is an HTTP output transform, never part of the backend or Spark request.
    let speed = parsed.speed.unwrap_or(1.0);
    let validated = match validate_speech_request(parsed) {
        Ok(v) => v,
        Err(err) => {
            return speech_error_response(
                err,
                &state,
                &headers,
                &requested_model,
                usage.as_ref().map(|u| &u.0),
            );
        }
    };

    let format = validated.response_format;
    if let Some(axum::Extension(u)) = &usage {
        u.details(Details {
            model_requested: Some(requested_model.clone()),
            model_served: Some(state.model_id.clone()),
            stream: matches!(format, SpeechFormat::Pcm | SpeechFormat::G711(_)),
            n_audio: Some(1),
            ..Default::default()
        });
    }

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

    match format {
        SpeechFormat::Wav | SpeechFormat::Compressed(_) => {
            let mut guard = StreamUsageGuard::new(usage.map(|u| u.0));
            let backend = state.backend.as_ref();
            let result = if let SpeechFormat::Compressed(codec) = format {
                compressed::synthesize(backend, validated, codec, speed, &mut guard).await
            } else {
                collect_pcm(backend, validated, speed, &mut guard)
                    .await
                    .map(|pcm| encode_wav_pcm16_mono(&pcm, SPEECH_SAMPLE_RATE))
            };
            match result {
                Ok(bytes) => {
                    guard.finish_ok();
                    ([
                        (header::CONTENT_TYPE, format.content_type()),
                        (header::CACHE_CONTROL, "no-store"),
                    ], bytes).into_response()
                }
                Err(err) => {
                    let code = match &err {
                        SpeechError::Busy(_) => "sidecar_busy",
                        SpeechError::Evicted(_) => "evicted_for_primary_kv",
                        SpeechError::Unavailable(_) => "sidecar_unavailable",
                        SpeechError::BadRequest { .. } => "invalid_request",
                        SpeechError::Internal(_) => "speech",
                    };
                    guard.finish_err(code);
                    speech_error_response(err, &state, &headers, &requested_model, None)
                }
            }
        }
        SpeechFormat::Pcm | SpeechFormat::G711(_) => {
            let mut rx = match state.backend.synthesize_stream(validated).await {
                Ok(rx) => rx,
                Err(err) => {
                    return speech_error_response(
                        err,
                        &state,
                        &headers,
                        &requested_model,
                        usage.as_ref().map(|u| &u.0),
                    );
                }
            };
            // Await the first decoded PCM chunk before committing HTTP 200 headers
            // so pre-flight/first-piece 400/503 errors still return exact JSON status
            // codes without adding any latency to time-to-first-audio-byte.
            let first = match rx.recv().await {
                Some(Ok(chunk)) => chunk,
                Some(Err(err)) => {
                    return speech_error_response(
                        err,
                        &state,
                        &headers,
                        &requested_model,
                        usage.as_ref().map(|u| &u.0),
                    );
                }
                None => {
                    let err = match state.health.reason() {
                        Some(reason) => SpeechError::Unavailable(reason),
                        None => SpeechError::Unavailable(
                            "speech backend closed stream before producing audio".into(),
                        ),
                    };
                    return speech_error_response(
                        err,
                        &state,
                        &headers,
                        &requested_model,
                        usage.as_ref().map(|u| &u.0),
                    );
                }
            };
            let health = state.health.clone();
            let usage_handle = usage.map(|axum::Extension(u)| u);
            // Construct the guard and record chunk 0 BEFORE building the stream
            // so dropping the response body before its first poll still records
            // chunk 0's token/frame counts and the `cancelled` stop reason.
            let mut guard = StreamUsageGuard::new(usage_handle);
            guard.record_chunk(&first);
            let body_stream = async_stream::stream! {
                let mut guard = guard;
                let mut encoder = SpeechEncoder::new(if let SpeechFormat::G711(law) = format { Some(law) } else { None });
                let mut tempo = Tempo::new(speed);
                let bytes = encoder.encode(&tempo.push(first.pcm_i16, false).await);
                if !bytes.is_empty() {
                    yield Ok::<Bytes, std::io::Error>(Bytes::from(bytes));
                }
                while let Some(item) = rx.recv().await {
                    match item {
                        Ok(chunk) => {
                            guard.record_chunk(&chunk);
                            let bytes = encoder.encode(&tempo.push(chunk.pcm_i16, false).await);
                            if !bytes.is_empty() {
                                yield Ok(Bytes::from(bytes));
                            }
                        }
                        Err(err) => {
                            let (code, detail) = match err {
                                SpeechError::Unavailable(reason) => ("sidecar_unavailable", reason),
                                SpeechError::Busy(reason) => ("sidecar_busy", reason),
                                SpeechError::Evicted(reason) => ("evicted_for_primary_kv", reason),
                                SpeechError::BadRequest { message, .. } => ("invalid_request", message),
                                SpeechError::Internal(msg) => {
                                    if let Some(reason) = health.reason() {
                                        ("sidecar_unavailable", reason)
                                    } else {
                                        ("worker", msg)
                                    }
                                }
                            };
                            guard.finish_err(code);
                            yield Err(std::io::Error::other(detail));
                            return;
                        }
                    }
                }
                let mut tail = encoder.encode(&tempo.push(Vec::new(), true).await);
                tail.extend(encoder.finish());
                if !tail.is_empty() { yield Ok(Bytes::from(tail)); }
                guard.finish_ok();
            };
            (
                StatusCode::OK,
                [
                    (header::CONTENT_TYPE, format.content_type()),
                    (header::CACHE_CONTROL, "no-store"),
                ],
                Body::from_stream(body_stream),
            )
                .into_response()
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
    fn only_native_pcm_can_enter_speech_encoders() {
        let chunk = SpeechChunk {
            pcm_i16: vec![1], sample_rate: 8000, text_tokens: 0,
            codec_frames: 1, hit_max_frames: false,
        };
        assert!(matches!(chunk.clone().check_native_rate(), Err(SpeechError::Internal(_))));
        assert!(SpeechChunk { sample_rate: SPEECH_SAMPLE_RATE, ..chunk }.check_native_rate().is_ok());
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
        for fmt in ["ogg", "wma"] {
            let err = validate_speech_request(req_with(|r| r.response_format = Some(fmt.into())))
                .unwrap_err();
            assert!(
                matches!(
                    err,
                    SpeechError::BadRequest {
                        param: "response_format",
                        ..
                    }
                ),
                "fmt={fmt}"
            );
        }
        for bad_speed in [0.249999, 4.000001, 0.0, -1.0, f64::NAN, f64::INFINITY] {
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

    struct NoopSpeechBackend;

    impl SpeechBackend for NoopSpeechBackend {
        fn synthesize(&self, _request: ValidatedSpeechRequest) -> SpeechFuture {
            Box::pin(async {
                Ok(SpeechOutput {
                    pcm_i16: vec![0, 1],
                    sample_rate: SPEECH_SAMPLE_RATE,
                    text_tokens: 1,
                    codec_frames: 1,
                    hit_max_frames: false,
                })
            })
        }
    }

    #[tokio::test]
    async fn speech_router_returns_json_413_on_oversized_body_and_400_on_invalid_speed() {
        use axum::{body::{to_bytes, Body}, http::Request};
        use tower::ServiceExt;

        let app = router(
            "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice".into(),
            Arc::new(NoopSpeechBackend),
            HealthWitness(Arc::new(|| None)),
        );

        // Out-of-range speed must return JSON 400 invalid_request_error.
        let invalid_speed_body =
            serde_json::to_vec(&json!({"model": "qwen3-tts", "input": "Hi", "speed": 4.001}))
                .unwrap();
        let resp = app
            .clone()
            .oneshot(
                Request::post("/v1/audio/speech")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(invalid_speed_body))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let parsed: Value =
            serde_json::from_slice(&to_bytes(resp.into_body(), 1 << 20).await.unwrap()).unwrap();
        assert_eq!(parsed["error"]["type"], "invalid_request_error");
        assert_eq!(parsed["error"]["param"], "speed");

        // Oversized body (> SPEECH_MAX_BODY_BYTES) must return JSON 413 (never Axum plain text).
        let huge = format!(
            r#"{{"model":"qwen3-tts","input":"{}"}}"#,
            "a".repeat(SPEECH_MAX_BODY_BYTES + 128)
        );
        let resp_413 = app
            .clone()
            .oneshot(
                Request::post("/v1/audio/speech")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(huge))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp_413.status(), StatusCode::PAYLOAD_TOO_LARGE);
        let ct = resp_413
            .headers()
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        assert!(ct.starts_with("application/json"), "expected JSON 413, got content-type={ct:?}");
        let parsed_413: Value =
            serde_json::from_slice(&to_bytes(resp_413.into_body(), 1 << 20).await.unwrap())
                .unwrap();
        assert!(parsed_413["error"]["message"]
            .as_str()
            .unwrap_or("")
            .contains(&SPEECH_MAX_BODY_BYTES.to_string()));

        // Body within SPEECH_MAX_BODY_BYTES whose input exceeds 4096 chars returns JSON 400.
        let long_input = format!(r#"{{"model":"qwen3-tts","input":"{}"}}"#, "b".repeat(8192));
        let resp_400 = app
            .oneshot(
                Request::post("/v1/audio/speech")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(long_input))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp_400.status(), StatusCode::BAD_REQUEST);
        let parsed_400: Value =
            serde_json::from_slice(&to_bytes(resp_400.into_body(), 1 << 20).await.unwrap())
                .unwrap();
        assert_eq!(parsed_400["error"]["param"], "input");
    }

    async fn next_body_frame(body: &mut Body) -> Option<Result<Bytes, axum::Error>> {
        use http_body::Body as _;
        std::future::poll_fn(|cx| std::pin::Pin::new(&mut *body).poll_frame(cx))
            .await
            .map(|res| res.map(|frame| frame.into_data().unwrap_or_default()))
    }

    #[tokio::test]
    async fn pcm_streams_incrementally_across_sentences_cancels_on_drop_and_preserves_wav() {
        use axum::{body::to_bytes, http::Request};
        use std::sync::{
            atomic::{AtomicBool, Ordering},
            Mutex,
        };
        use tower::ServiceExt;

        struct GatedStreamingBackend {
            gate_rx: Mutex<Option<tokio::sync::oneshot::Receiver<()>>>,
            drop_observed: Arc<AtomicBool>,
            fail_mode: Mutex<Option<SpeechError>>,
            mid_stream_fail: AtomicBool,
        }

        impl SpeechBackend for GatedStreamingBackend {
            fn synthesize(&self, _request: ValidatedSpeechRequest) -> SpeechFuture {
                Box::pin(async {
                    Ok(SpeechOutput {
                        pcm_i16: vec![10, -10, 20, -20, 30, -30],
                        sample_rate: SPEECH_SAMPLE_RATE,
                        text_tokens: 6,
                        codec_frames: 3,
                        hit_max_frames: false,
                    })
                })
            }

            fn synthesize_stream(&self, _request: ValidatedSpeechRequest) -> SpeechStreamFuture {
                let fail = self.fail_mode.lock().unwrap().take();
                let gate = self.gate_rx.lock().unwrap().take();
                let drop_observed = self.drop_observed.clone();
                let mid_fail = self.mid_stream_fail.load(Ordering::SeqCst);
                Box::pin(async move {
                    if let Some(err) = fail {
                        return Err(err);
                    }
                    let (tx, rx) = tokio::sync::mpsc::channel(4);
                    tokio::spawn(async move {
                        let _ = tx
                            .send(Ok(SpeechChunk {
                                pcm_i16: vec![10, -10],
                                sample_rate: SPEECH_SAMPLE_RATE,
                                text_tokens: 2,
                                codec_frames: 1,
                                hit_max_frames: false,
                            }))
                            .await;
                        if let Some(gate_rx) = gate {
                            let _ = gate_rx.await;
                        }
                        if tx.is_closed() {
                            drop_observed.store(true, Ordering::SeqCst);
                            return;
                        }
                        if mid_fail {
                            let _ = tx
                                .send(Err(SpeechError::Unavailable("mid-stream fault".into())))
                                .await;
                            return;
                        }
                        let _ = tx
                            .send(Ok(SpeechChunk {
                                pcm_i16: vec![20, -20],
                                sample_rate: SPEECH_SAMPLE_RATE,
                                text_tokens: 2,
                                codec_frames: 1,
                                hit_max_frames: false,
                            }))
                            .await;
                        let _ = tx
                            .send(Ok(SpeechChunk {
                                pcm_i16: vec![30, -30],
                                sample_rate: SPEECH_SAMPLE_RATE,
                                text_tokens: 2,
                                codec_frames: 1,
                                hit_max_frames: false,
                            }))
                            .await;
                    });
                    Ok(rx)
                })
            }
        }

        // 1. Streaming PCM yields frame 0 BEFORE sentence 1 gate is released,
        // then yields frames 1 & 2 matching WAV payload byte-for-byte!
        let (gate_tx, gate_rx) = tokio::sync::oneshot::channel();
        let drop_observed = Arc::new(AtomicBool::new(false));
        let backend = Arc::new(GatedStreamingBackend {
            gate_rx: Mutex::new(Some(gate_rx)),
            drop_observed: drop_observed.clone(),
            fail_mode: Mutex::new(None),
            mid_stream_fail: AtomicBool::new(false),
        });
        let app = router(
            "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice".into(),
            backend.clone(),
            HealthWitness(Arc::new(|| None)),
        );

        let resp = app
            .clone()
            .oneshot(
                Request::post("/v1/audio/speech")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        serde_json::to_vec(&json!({
                            "model": "qwen3-tts",
                            "input": "One. Two. Three.",
                            "response_format": "pcm",
                        }))
                        .unwrap(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(resp.headers().get(header::CONTENT_TYPE).unwrap(), "audio/pcm");
        assert!(
            resp.headers().get(header::CONTENT_LENGTH).is_none(),
            "chunked streaming PCM must not buffer behind a fixed Content-Length"
        );

        let mut body = resp.into_body();
        let frame0 = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            next_body_frame(&mut body),
        )
        .await
        .expect("chunk 0 must stream before chunk 1 gate is released")
        .unwrap()
        .unwrap();
        assert_eq!(frame0.as_ref(), &encode_raw_pcm16_le(&[10, -10]));

        gate_tx.send(()).unwrap();
        let frame1 = next_body_frame(&mut body).await.unwrap().unwrap();
        let frame2 = next_body_frame(&mut body).await.unwrap().unwrap();
        assert!(next_body_frame(&mut body).await.is_none());
        assert_eq!(frame1.as_ref(), &encode_raw_pcm16_le(&[20, -20]));
        assert_eq!(frame2.as_ref(), &encode_raw_pcm16_le(&[30, -30]));

        // WAV still returns exact 44-byte RIFF header + identical PCM payload.
        let wav_resp = app
            .clone()
            .oneshot(
                Request::post("/v1/audio/speech")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        serde_json::to_vec(&json!({
                            "model": "qwen3-tts",
                            "input": "One. Two. Three.",
                            "response_format": "wav",
                        }))
                        .unwrap(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(wav_resp.status(), StatusCode::OK);
        assert_eq!(wav_resp.headers().get(header::CONTENT_TYPE).unwrap(), "audio/wav");
        let wav_bytes = to_bytes(wav_resp.into_body(), 1 << 20).await.unwrap();
        assert_eq!(&wav_bytes[0..4], b"RIFF");
        assert_eq!(&wav_bytes[44..], &[frame0, frame1, frame2].concat()[..]);

        // 2. Client dropping PCM stream after frame 0 notifies backend via closed channel.
        let (gate_tx2, gate_rx2) = tokio::sync::oneshot::channel();
        *backend.gate_rx.lock().unwrap() = Some(gate_rx2);
        let resp2 = app
            .clone()
            .oneshot(
                Request::post("/v1/audio/speech")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        serde_json::to_vec(&json!({
                            "model": "qwen3-tts",
                            "input": "One. Two.",
                            "response_format": "pcm",
                        }))
                        .unwrap(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        let mut body2 = resp2.into_body();
        let _ = next_body_frame(&mut body2).await.unwrap().unwrap();
        drop(body2);
        gate_tx2.send(()).unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while !drop_observed.load(Ordering::SeqCst) {
            assert!(std::time::Instant::now() < deadline);
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }

        // 3. Pre-first-chunk BadRequest returns exact JSON 400 (never 200).
        *backend.fail_mode.lock().unwrap() = Some(SpeechError::BadRequest {
            param: "voice",
            message: "unsupported voice 'bogus'".into(),
        });
        let resp_400 = app
            .clone()
            .oneshot(
                Request::post("/v1/audio/speech")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        serde_json::to_vec(&json!({
                            "model": "qwen3-tts",
                            "input": "Hello.",
                            "voice": "bogus",
                            "response_format": "pcm",
                        }))
                        .unwrap(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp_400.status(), StatusCode::BAD_REQUEST);
        let body_400: Value =
            serde_json::from_slice(&to_bytes(resp_400.into_body(), 1 << 20).await.unwrap())
                .unwrap();
        assert_eq!(body_400["error"]["param"], "voice");

        // 4. Mid-stream backend fault aborts the HTTP stream with an explicit error frame.
        backend.mid_stream_fail.store(true, Ordering::SeqCst);
        let resp_mid = app
            .oneshot(
                Request::post("/v1/audio/speech")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        serde_json::to_vec(&json!({
                            "model": "qwen3-tts",
                            "input": "One. Two.",
                            "response_format": "pcm",
                        }))
                        .unwrap(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp_mid.status(), StatusCode::OK);
        let mut body_mid = resp_mid.into_body();
        assert!(next_body_frame(&mut body_mid).await.unwrap().is_ok());
        assert!(
            next_body_frame(&mut body_mid).await.unwrap().is_err(),
            "mid-stream error must abort HTTP chunked transfer with an error frame"
        );
    }

    #[tokio::test]
    async fn pcm_response_dropped_before_first_poll_records_first_chunk_and_cancelled_usage() {
        use crate::usage::{self, Counters, Middleware as UsageMiddleware, Record, UsageSink};
        use axum::http::Request;
        use std::sync::{atomic::Ordering, Mutex};
        use tower::ServiceExt;

        #[derive(Default)]
        struct CaptureSink {
            records: Mutex<Vec<Record>>,
            counters: Counters,
        }
        impl UsageSink for CaptureSink {
            fn record(&self, record: Record) {
                self.counters.recorded.fetch_add(1, Ordering::Relaxed);
                self.records.lock().unwrap().push(record);
            }
            fn counters(&self) -> &Counters {
                &self.counters
            }
        }

        struct TwoChunkBackend;
        impl SpeechBackend for TwoChunkBackend {
            fn synthesize(&self, _req: ValidatedSpeechRequest) -> SpeechFuture {
                Box::pin(async {
                    Ok(SpeechOutput {
                        pcm_i16: vec![1, 2],
                        sample_rate: SPEECH_SAMPLE_RATE,
                        text_tokens: 7,
                        codec_frames: 3,
                        hit_max_frames: false,
                    })
                })
            }

            fn synthesize_stream(&self, _req: ValidatedSpeechRequest) -> SpeechStreamFuture {
                Box::pin(async {
                    let (tx, rx) = tokio::sync::mpsc::channel(4);
                    let _ = tx
                        .send(Ok(SpeechChunk {
                            pcm_i16: vec![1, 2],
                            sample_rate: SPEECH_SAMPLE_RATE,
                            text_tokens: 7,
                            codec_frames: 3,
                            hit_max_frames: false,
                        }))
                        .await;
                    // Keep sender alive briefly so stream does not hit EOF before drop.
                    tokio::spawn(async move {
                        tx.closed().await;
                    });
                    Ok(rx)
                })
            }
        }

        let sink = Arc::new(CaptureSink::default());
        let app = router(
            "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice".into(),
            Arc::new(TwoChunkBackend),
            HealthWitness(Arc::new(|| None)),
        )
        .layer(axum::middleware::from_fn_with_state(
            UsageMiddleware::new(sink.clone()),
            usage::track,
        ));

        let resp = app
            .oneshot(
                Request::post("/v1/audio/speech")
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(
                        serde_json::to_vec(&json!({
                            "model": "qwen3-tts",
                            "input": "Hello world.",
                            "response_format": "pcm",
                        }))
                        .unwrap(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        // Drop the response body WITHOUT polling a single frame!
        drop(resp);

        let records = sink.records.lock().unwrap();
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].tokens_in, Some(7));
        assert_eq!(records[0].tokens_out, Some(3));
        assert_eq!(records[0].stop_reason.as_deref(), Some("cancelled"));
    }

    #[tokio::test]
    async fn elastic_busy_and_evicted_errors_return_503_with_retry_after_and_exact_code() {
        use axum::http::Request;
        use tower::ServiceExt;

        struct ElasticFailBackend(SpeechError);
        impl SpeechBackend for ElasticFailBackend {
            fn synthesize(&self, _req: ValidatedSpeechRequest) -> SpeechFuture {
                let err = self.0.clone();
                Box::pin(async move { Err(err) })
            }
        }

        for (err, expected_code) in [
            (
                SpeechError::Busy("voice stage timeout (500 ms)".into()),
                "sidecar_busy",
            ),
            (
                SpeechError::Evicted("evicted for primary KV reclaim".into()),
                "evicted_for_primary_kv",
            ),
        ] {
            let app = router(
                "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice".into(),
                Arc::new(ElasticFailBackend(err)),
                HealthWitness(Arc::new(|| None)),
            );
            let resp = app
                .oneshot(
                    Request::post("/v1/audio/speech")
                        .header(header::CONTENT_TYPE, "application/json")
                        .body(Body::from(
                            serde_json::to_vec(&json!({
                                "model": "qwen3-tts",
                                "input": "Hello world.",
                                "response_format": "wav",
                            }))
                            .unwrap(),
                        ))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
            assert_eq!(
                resp.headers()
                    .get(header::RETRY_AFTER)
                    .and_then(|v| v.to_str().ok()),
                Some("1")
            );
            let bytes = axum::body::to_bytes(resp.into_body(), 16 * 1024)
                .await
                .unwrap();
            let payload: Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(payload["error"]["code"], expected_code);
            assert_eq!(payload["error"]["type"], "server_error");
        }
    }
}
