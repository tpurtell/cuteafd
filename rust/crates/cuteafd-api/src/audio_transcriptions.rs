//! OpenAI-compatible `POST /v1/audio/transcriptions` multipart parser and handler
//! for in-process ASR sidecars (`Qwen/Qwen3-ASR-0.6B`).
//!
//! Uses a self-contained, bounded RFC-7578 `multipart/form-data` parser so offline
//! release/WIP container builds require zero extra external crates (`Cargo.lock` stays clean).

use std::sync::Arc;

use axum::{
    http::{header, HeaderMap, HeaderValue, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use cuteafd_loader_io::media::audio::{AudioFormat, ASR_MAX_ENCODED_BYTES};
use futures::future::BoxFuture;
use serde_json::json;

use crate::{
    gateway::{ErrorKind, GatewayError},
    usage::{Details, UsageHandle},
};

/// Maximum encoded audio file upload size (64 MiB).
pub const MAX_AUDIO_FILE_BYTES: usize = ASR_MAX_ENCODED_BYTES;
/// Maximum HTTP multipart request body size (64 MiB file + 1 MiB form fields/headers).
pub const MAX_MULTIPART_BODY_BYTES: usize = MAX_AUDIO_FILE_BYTES + (1 << 20);
/// Maximum byte length of the optional `prompt` bias text field (sized well within the KV token pool
/// so oversized prompts are rejected before audio decoding or BPE tokenization).
pub const MAX_PROMPT_BYTES: usize = 32 * 1024;
/// Maximum concurrent in-flight ASR multipart uploads buffered or queued per server instance.
pub const MAX_INFLIGHT_ASR_REQUESTS: usize = 16;
const MAX_MULTIPART_PARTS: usize = 64;
const MAX_PART_HEADER_BYTES: usize = 16 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TranscriptionResponseFormat {
    Json,
    VerboseJson,
    VerboseJsonSegments,
    Srt,
    Vtt,
    Text,
}

/// Only completed inference chunks are append-only. The backend future owns
/// the authoritative final result, including truncation and usage.
#[derive(Debug, Clone, Default)]
pub enum TranscriptionStream {
    #[default]
    Buffered,
    Requested,
    Active(tokio::sync::mpsc::UnboundedSender<String>),
}

impl TranscriptionStream {
    pub fn publish_chunk(&self, text: &str) {
        if let Self::Active(tx) = self {
            if !text.is_empty() {
                // At most five chunks per upload. Never stall the shared GPU
                // worker on HTTP backpressure. Dropping the reply cancels it.
                let _ = tx.send(text.to_owned());
            }
        }
    }
}

/// Validated offline transcription request passed to the in-process ASR backend.
#[derive(Debug, Clone)]
pub struct TranscriptionRequest {
    pub audio_bytes: Vec<u8>,
    pub format: AudioFormat,
    pub filename: Option<String>,
    pub model: String,
    pub language: Option<String>,
    pub prompt: Option<String>,
    pub temperature: f32,
    pub stream: TranscriptionStream,
    pub response_format: TranscriptionResponseFormat,
}

/// A nonempty inference chunk with times in seconds on the input audio timeline.
#[derive(Debug, Clone)]
pub struct TranscriptionSegment {
    pub start: f64,
    pub end: f64,
    pub text: String,
}

/// Completed transcription output returned by an ASR backend.
#[derive(Debug, Clone)]
pub struct TranscriptionOutput {
    pub segments: Vec<TranscriptionSegment>,
    pub text: String,
    pub language: Option<String>,
    pub duration_seconds: f64,
    pub prompt_tokens: u64,
    pub output_tokens: u64,
    pub truncated: bool,
    pub finish_reason: String,
    /// Server-side GPU compute start timestamp in UNIX epoch milliseconds (if measured).
    pub compute_start_ms: Option<u64>,
    /// Server-side GPU compute end timestamp in UNIX epoch milliseconds (if measured).
    pub compute_end_ms: Option<u64>,
}

/// Async backend contract for an in-process ASR sidecar engine.
pub trait TranscriptionBackend: Send + Sync {
    fn transcribe(
        &self,
        req: TranscriptionRequest,
    ) -> BoxFuture<'static, Result<TranscriptionOutput, GatewayError>>;
}

#[derive(Debug, Clone)]
struct MultipartPart {
    name: String,
    filename: Option<String>,
    content_type: Option<String>,
    body: Vec<u8>,
}

/// Split a header value on `;` delimiters outside double-quoted strings (respecting `\` escapes).
fn split_header_params(header_val: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let bytes = header_val.as_bytes();
    let mut start = 0usize;
    let mut in_quotes = false;
    let mut escaped = false;
    for (i, &b) in bytes.iter().enumerate() {
        if escaped {
            escaped = false;
            continue;
        }
        if in_quotes {
            match b {
                b'\\' => escaped = true,
                b'"' => in_quotes = false,
                _ => {}
            }
        } else {
            match b {
                b'"' => in_quotes = true,
                b';' => {
                    out.push(&header_val[start..i]);
                    start = i + 1;
                }
                _ => {}
            }
        }
    }
    out.push(&header_val[start..]);
    out
}

/// Extract the `boundary` parameter from a `multipart/form-data` `Content-Type` header.
pub fn extract_multipart_boundary(headers: &HeaderMap) -> Result<String, GatewayError> {
    let raw = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .ok_or_else(|| GatewayError::invalid("missing Content-Type: multipart/form-data header"))?;
    let mut parts = split_header_params(raw).into_iter();
    let media_type = parts
        .next()
        .map(str::trim)
        .unwrap_or("")
        .to_ascii_lowercase();
    if media_type != "multipart/form-data" {
        return Err(GatewayError::invalid(format!(
            "expected Content-Type multipart/form-data, got {media_type:?}"
        )));
    }
    for param in parts {
        let param = param.trim();
        if let Some((k, v)) = param.split_once('=') {
            if k.trim().eq_ignore_ascii_case("boundary") {
                let mut b = v.trim();
                if b.starts_with('"') && b.ends_with('"') && b.len() >= 2 {
                    b = &b[1..b.len() - 1];
                }
                if b.is_empty() || b.len() > 200 || b.bytes().any(|c| c == b'\r' || c == b'\n') {
                    return Err(GatewayError::invalid("invalid multipart boundary"));
                }
                return Ok(b.to_owned());
            }
        }
    }
    Err(GatewayError::invalid(
        "multipart/form-data Content-Type is missing boundary parameter",
    ))
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn parse_disposition_param(header_val: &str, target: &str) -> Option<String> {
    for segment in split_header_params(header_val).into_iter().skip(1) {
        let segment = segment.trim();
        let Some((k, v)) = segment.split_once('=') else {
            continue;
        };
        if !k.trim().eq_ignore_ascii_case(target) {
            continue;
        }
        let v = v.trim();
        if let Some(inner) = v.strip_prefix('"').and_then(|s| s.strip_suffix('"')) {
            let mut out = String::with_capacity(inner.len());
            let mut chars = inner.chars();
            while let Some(c) = chars.next() {
                if c == '\\' {
                    if let Some(escaped) = chars.next() {
                        out.push(escaped);
                    }
                } else {
                    out.push(c);
                }
            }
            return Some(out);
        }
        return Some(v.to_owned());
    }
    None
}

fn parse_multipart_parts(body: &[u8], boundary: &str) -> Result<Vec<MultipartPart>, GatewayError> {
    let delim = format!("--{boundary}");
    let delim_bytes = delim.as_bytes();
    let Some(first) = find_bytes(body, delim_bytes) else {
        return Err(GatewayError::invalid("malformed multipart body: missing boundary"));
    };
    let mut cursor = first + delim_bytes.len();
    let mut parts = Vec::new();

    // Detect the body's line ending ONCE from the opening delimiter and use only
    // that line ending for every header terminator and part boundary so binary
    // payloads containing `\r\n` can never swallow an LF-only part and total
    // scanning stays strictly linear O(body.len()).
    let initial_rest = body.get(cursor..).unwrap_or(&[]);
    if initial_rest.starts_with(b"--") {
        return Ok(parts);
    }
    let (eol, hdr_sep): (&[u8], &[u8]) = if initial_rest.starts_with(b"\r\n") {
        (b"\r\n", b"\r\n\r\n")
    } else if initial_rest.starts_with(b"\n") {
        (b"\n", b"\n\n")
    } else {
        return Err(GatewayError::invalid(
            "malformed multipart body: unexpected bytes after boundary",
        ));
    };
    let mut next_delim = Vec::with_capacity(eol.len() + delim_bytes.len());
    next_delim.extend_from_slice(eol);
    next_delim.extend_from_slice(delim_bytes);

    loop {
        if parts.len() >= MAX_MULTIPART_PARTS {
            return Err(GatewayError::invalid("multipart form exceeds maximum part count"));
        }
        let rest = body.get(cursor..).unwrap_or(&[]);
        if rest.starts_with(b"--") {
            break;
        }
        if rest.starts_with(eol) {
            cursor += eol.len();
        } else {
            return Err(GatewayError::invalid(
                "malformed multipart body: unexpected bytes after boundary",
            ));
        }

        // Split part headers from part body using only the detected line ending,
        // bounded to MAX_PART_HEADER_BYTES so malformed headers never scan the full file.
        let part_slice = body.get(cursor..).unwrap_or(&[]);
        let hdr_window = &part_slice[..part_slice.len().min(MAX_PART_HEADER_BYTES)];
        let Some(hdr_end) = find_bytes(hdr_window, hdr_sep) else {
            return Err(GatewayError::invalid(
                "malformed multipart part: missing header terminator",
            ));
        };
        let hdr_str = std::str::from_utf8(&part_slice[..hdr_end])
            .map_err(|_| GatewayError::invalid("multipart headers must be valid UTF-8"))?;

        let mut name: Option<String> = None;
        let mut filename: Option<String> = None;
        let mut content_type: Option<String> = None;
        for line in hdr_str.lines() {
            let line = line.trim_end_matches('\r');
            let Some((k, v)) = line.split_once(':') else {
                continue;
            };
            let k = k.trim();
            let v = v.trim();
            if k.eq_ignore_ascii_case("content-disposition") {
                name = parse_disposition_param(v, "name");
                filename = parse_disposition_param(v, "filename");
            } else if k.eq_ignore_ascii_case("content-type") {
                content_type = Some(v.to_owned());
            }
        }
        let name = name.ok_or_else(|| {
            GatewayError::invalid("multipart part missing Content-Disposition name")
        })?;

        let data_start = cursor + hdr_end + hdr_sep.len();
        let remaining = body.get(data_start..).unwrap_or(&[]);
        let Some(data_end_rel) = find_bytes(remaining, &next_delim) else {
            return Err(GatewayError::invalid(
                "malformed multipart body: missing closing boundary",
            ));
        };
        let next_cursor = data_start + data_end_rel + next_delim.len();

        parts.push(MultipartPart {
            name,
            filename,
            content_type,
            body: remaining[..data_end_rel].to_vec(),
        });
        cursor = next_cursor;
    }

    Ok(parts)
}

/// Require container signatures before invoking an external demuxer.
/// Filename and MIME hints only select the native WAV/FLAC/MP3 decoders.
pub fn detect_audio_format(
    bytes: &[u8],
    filename: Option<&str>,
    content_type: Option<&str>,
) -> Result<AudioFormat, GatewayError> {
    if bytes.len() >= 12 && &bytes[4..8] == b"ftyp" {
        return Ok(AudioFormat::Mp4);
    }
    if bytes.starts_with(b"OggS") {
        return Ok(AudioFormat::Ogg);
    }
    if bytes.starts_with(&[0x1A, 0x45, 0xDF, 0xA3]) {
        return Ok(AudioFormat::WebM);
    }

    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
        return Ok(AudioFormat::Wav);
    }
    if bytes.starts_with(b"fLaC") {
        return Ok(AudioFormat::Flac);
    }
    if bytes.starts_with(b"ID3")
        || (bytes.len() >= 2
            && bytes[0] == 0xFF
            && (bytes[1] & 0xE0) == 0xE0
            && (bytes[1] & 0x18) != 0x08
            && (bytes[1] & 0x06) != 0
            && bytes[1] != 0xFE
            && bytes[1] != 0xFF)
    {
        return Ok(AudioFormat::Mp3);
    }

    let ext = filename
        .and_then(|f| f.rsplit('.').next())
        .map(str::to_ascii_lowercase);
    let mime = content_type
        .map(|ct| ct.split(';').next().unwrap_or("").trim().to_ascii_lowercase());
    match ext.as_deref() {
        Some("wav") => return Ok(AudioFormat::Wav),
        Some("flac") => return Ok(AudioFormat::Flac),
        Some("mp3") => return Ok(AudioFormat::Mp3),
        _ => {}
    }
    match mime.as_deref() {
        Some("audio/wav" | "audio/x-wav" | "audio/wave" | "audio/vnd.wave") => {
            return Ok(AudioFormat::Wav);
        }
        Some("audio/flac" | "audio/x-flac") => return Ok(AudioFormat::Flac),
        Some("audio/mpeg" | "audio/mp3") => return Ok(AudioFormat::Mp3),
        _ => {}
    }

    Err(GatewayError::invalid(
        "unrecognized audio container: upload wav, flac, mp3, m4a, mp4, ogg, or webm",
    ))
}

/// Parse and validate a `POST /v1/audio/transcriptions` multipart request.
pub fn parse_transcription_request(
    headers: &HeaderMap,
    body: &[u8],
) -> Result<TranscriptionRequest, GatewayError> {
    let boundary = extract_multipart_boundary(headers)?;
    let parts = parse_multipart_parts(body, &boundary)?;

    let mut file_bytes: Option<Vec<u8>> = None;
    let mut filename: Option<String> = None;
    let mut file_ct: Option<String> = None;
    let mut model: Option<String> = None;
    let mut language: Option<String> = None;
    let mut prompt: Option<String> = None;
    let mut temperature: f32 = 0.0;
    let mut stream = false;
    let mut segments = false;
    let mut response_format = TranscriptionResponseFormat::Json;

    for part in parts {
        match part.name.as_str() {
            "file" => {
                if part.body.is_empty() {
                    return Err(GatewayError::invalid("audio file field is empty"));
                }
                if part.body.len() > MAX_AUDIO_FILE_BYTES {
                    return Err(GatewayError::new(
                        ErrorKind::RequestTooLarge,
                        format!(
                            "audio file exceeds {} byte limit (64 MiB)",
                            MAX_AUDIO_FILE_BYTES
                        ),
                    ));
                }
                file_bytes = Some(part.body);
                filename = part.filename;
                file_ct = part.content_type;
            }
            "model" => {
                let s = String::from_utf8(part.body)
                    .map_err(|_| GatewayError::invalid("model field must be UTF-8"))?;
                let trimmed = s.trim();
                if !trimmed.is_empty() {
                    model = Some(trimmed.to_owned());
                }
            }
            "language" => {
                let s = String::from_utf8(part.body)
                    .map_err(|_| GatewayError::invalid("language field must be UTF-8"))?;
                let trimmed = s.trim();
                if !trimmed.is_empty() {
                    language = Some(trimmed.to_owned());
                }
            }
            "prompt" => {
                if part.body.len() > MAX_PROMPT_BYTES {
                    return Err(GatewayError::invalid(format!(
                        "prompt field exceeds {} byte limit",
                        MAX_PROMPT_BYTES
                    )));
                }
                let s = String::from_utf8(part.body)
                    .map_err(|_| GatewayError::invalid("prompt field must be UTF-8"))?;
                if !s.is_empty() {
                    prompt = Some(s);
                }
            }
            "temperature" => {
                let s = String::from_utf8(part.body)
                    .map_err(|_| GatewayError::invalid("temperature field must be UTF-8"))?;
                let trimmed = s.trim();
                if !trimmed.is_empty() {
                    let parsed: f32 = trimmed.parse().map_err(|_| {
                        GatewayError::invalid("temperature must be a finite number in 0.0..=2.0")
                    })?;
                    if !parsed.is_finite() || !(0.0..=2.0).contains(&parsed) {
                        return Err(GatewayError::invalid(
                            "temperature must be finite and in 0.0..=2.0",
                        ));
                    }
                    temperature = parsed;
                }
            }
            "response_format" => {
                let s = String::from_utf8(part.body)
                    .map_err(|_| GatewayError::invalid("response_format field must be UTF-8"))?;
                match s.trim().to_ascii_lowercase().as_str() {
                    "" | "json" => response_format = TranscriptionResponseFormat::Json,
                    "text" => response_format = TranscriptionResponseFormat::Text,
                    "verbose_json" => response_format = TranscriptionResponseFormat::VerboseJson,
                    "srt" => response_format = TranscriptionResponseFormat::Srt,
                    "vtt" => response_format = TranscriptionResponseFormat::Vtt,
                    other => {
                        return Err(GatewayError::invalid(format!(
                            "unsupported response_format {other:?}; expected 'json', 'verbose_json', 'srt', 'vtt' or 'text'"
                        )));
                    }
                }
            }
            "timestamp_granularities[]" | "timestamp_granularities" => {
                if part.body.trim_ascii() != b"segment" {
                    return Err(GatewayError::invalid(
                        "only timestamp_granularities[]=segment is supported (inference chunks)",
                    ));
                }
                segments = true;
            }
            "stream" => {
                let s = String::from_utf8(part.body)
                    .map_err(|_| GatewayError::invalid("stream field must be UTF-8"))?;
                stream = match s.trim().to_ascii_lowercase().as_str() {
                    "" | "false" | "0" => false,
                    "true" | "1" => true,
                    other => return Err(GatewayError::invalid(format!(
                        "invalid stream value {other:?}; expected 'true' or 'false'"
                    ))),
                };
            }
            _ => {
                // Ignore unknown optional OpenAI multipart fields cleanly.
            }
        }
    }

    let model = model.ok_or_else(|| GatewayError::invalid("missing required 'model' field"))?;
    let audio_bytes =
        file_bytes.ok_or_else(|| GatewayError::invalid("missing required 'file' field"))?;
    let format = detect_audio_format(&audio_bytes, filename.as_deref(), file_ct.as_deref())?;

    if segments {
        if response_format != TranscriptionResponseFormat::VerboseJson {
            return Err(GatewayError::invalid("timestamp_granularities[] requires verbose_json"));
        }
        response_format = TranscriptionResponseFormat::VerboseJsonSegments;
    }
    if stream && matches!(response_format, TranscriptionResponseFormat::Text
        | TranscriptionResponseFormat::Srt | TranscriptionResponseFormat::Vtt) {
        return Err(GatewayError::invalid("stream=true requires json or verbose_json"));
    }
    Ok(TranscriptionRequest {
        stream: if stream { TranscriptionStream::Requested } else { TranscriptionStream::Buffered },
        audio_bytes,
        format,
        filename,
        model,
        language,
        prompt,
        temperature,
        response_format,
    })
}

/// Wrap raw mono signed 16-bit little-endian PCM bytes at `sample_rate` Hz into a
/// canonical 44-byte RIFF/WAVE payload so in-process `/v1/realtime` transcription
/// feeds straight into the shared `decode_asr_16k` resampler with zero duplicated DSP.
pub fn pcm16_to_wav_bytes(pcm16_le: &[u8], sample_rate: u32) -> Result<Vec<u8>, GatewayError> {
    if pcm16_le.is_empty() {
        return Err(GatewayError::invalid("input audio is empty"));
    }
    if pcm16_le.len() % 2 != 0 {
        return Err(GatewayError::invalid(
            "PCM16 audio requires complete 16-bit samples",
        ));
    }
    if !(8_000..=192_000).contains(&sample_rate) {
        return Err(GatewayError::invalid(format!(
            "unsupported PCM16 sample rate {sample_rate} Hz (expected 8000..=192000)"
        )));
    }
    let samples = pcm16_le.len() / 2;
    let max_samples = (sample_rate as usize).saturating_mul(300);
    if samples > max_samples {
        return Err(GatewayError::invalid(
            "audio clip exceeds 300 second unsplit ASR limit",
        ));
    }
    const WAV_HEADER_BYTES: usize = 44;
    let total_len = WAV_HEADER_BYTES
        .checked_add(pcm16_le.len())
        .ok_or_else(|| GatewayError::invalid("PCM16 audio length overflow"))?;
    if total_len > MAX_AUDIO_FILE_BYTES {
        return Err(GatewayError::new(
            ErrorKind::RequestTooLarge,
            format!(
                "audio payload exceeds {} byte limit (64 MiB)",
                MAX_AUDIO_FILE_BYTES
            ),
        ));
    }
    let data_len = u32::try_from(pcm16_le.len())
        .map_err(|_| GatewayError::invalid("PCM16 audio length exceeds WAV container limit"))?;
    let riff_size = data_len
        .checked_add(36)
        .ok_or_else(|| GatewayError::invalid("WAV size overflow"))?;
    let byte_rate = sample_rate
        .checked_mul(2)
        .ok_or_else(|| GatewayError::invalid("WAV byte rate overflow"))?;

    let mut wav = Vec::with_capacity(total_len);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&riff_size.to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes()); // PCM fmt chunk size
    wav.extend_from_slice(&1u16.to_le_bytes()); // WAVE_FORMAT_PCM
    wav.extend_from_slice(&1u16.to_le_bytes()); // mono
    wav.extend_from_slice(&sample_rate.to_le_bytes());
    wav.extend_from_slice(&byte_rate.to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes()); // block align (1 ch * 2 B)
    wav.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_len.to_le_bytes());
    wav.extend_from_slice(pcm16_le);
    Ok(wav)
}

/// Returns `Ok(true)` when raw `/v1/realtime` input audio bytes represent an empty
/// or sub-minimum (< 10 ms = `ASR_MIN_CLIP_SAMPLES` @ 16 kHz) clip in a valid
/// realtime format (such as muted clients hitting `idle_timeout_ms` via `drain_idle`).
/// Still rejects unsupported formats and misaligned odd-byte PCM16 payloads.
pub fn realtime_audio_is_below_min_duration(
    audio: &[u8],
    format: &str,
) -> Result<bool, GatewayError> {
    let (frames, rate): (usize, u32) = match format {
        "pcm16" | "pcm16_24k" | "audio/pcm" | "audio/pcm;rate=24000" => {
            if audio.len() % 2 != 0 {
                return Err(GatewayError::invalid(
                    "PCM16 audio requires complete 16-bit samples",
                ));
            }
            (audio.len() / 2, 24_000)
        }
        "pcm16_16k" | "audio/pcm;rate=16000" => {
            if audio.len() % 2 != 0 {
                return Err(GatewayError::invalid(
                    "PCM16 audio requires complete 16-bit samples",
                ));
            }
            (audio.len() / 2, 16_000)
        }
        "g711_ulaw" | "audio/pcmu" | "g711_alaw" | "audio/pcma" => (audio.len(), 8_000),
        other => {
            return Err(GatewayError::invalid(format!(
                "unsupported realtime input audio format {other:?}"
            )));
        }
    };
    if frames == 0 {
        return Ok(true);
    }
    let samples_16k = frames
        .saturating_mul(cuteafd_loader_io::media::audio::ASR_SAMPLE_RATE as usize)
        .div_ceil(rate as usize);
    Ok(samples_16k < cuteafd_loader_io::media::audio::ASR_MIN_CLIP_SAMPLES)
}

/// Convert raw `/v1/realtime` input audio bytes (`pcm16` 24 kHz, `pcm16_16k` 16 kHz,
/// `g711_ulaw` 8 kHz, or `g711_alaw` 8 kHz) into canonical mono PCM16 WAV bytes for
/// in-process ASR decoding and resampling (`cuteafd_loader_io::media::audio::decode_asr_16k`).
pub fn realtime_audio_to_wav(audio: &[u8], format: &str) -> Result<Vec<u8>, GatewayError> {
    match format {
        "pcm16" | "pcm16_24k" | "audio/pcm" | "audio/pcm;rate=24000" => {
            pcm16_to_wav_bytes(audio, 24_000)
        }
        "pcm16_16k" | "audio/pcm;rate=16000" => pcm16_to_wav_bytes(audio, 16_000),
        "g711_ulaw" | "audio/pcmu" => {
            if audio.is_empty() {
                return Err(GatewayError::invalid("input audio is empty"));
            }
            if audio.len() > 8_000 * 300 {
                return Err(GatewayError::invalid(
                    "audio clip exceeds 300 second unsplit ASR limit",
                ));
            }
            let mut pcm16 = Vec::with_capacity(audio.len() * 2);
            for &b in audio {
                let sample = crate::gateway::realtime::audio::decode_g711_ulaw_sample(b);
                pcm16.extend_from_slice(&sample.to_le_bytes());
            }
            pcm16_to_wav_bytes(&pcm16, 8_000)
        }
        "g711_alaw" | "audio/pcma" => {
            if audio.is_empty() {
                return Err(GatewayError::invalid("input audio is empty"));
            }
            if audio.len() > 8_000 * 300 {
                return Err(GatewayError::invalid(
                    "audio clip exceeds 300 second unsplit ASR limit",
                ));
            }
            let mut pcm16 = Vec::with_capacity(audio.len() * 2);
            for &b in audio {
                let sample = crate::gateway::realtime::audio::decode_g711_alaw_sample(b);
                pcm16.extend_from_slice(&sample.to_le_bytes());
            }
            pcm16_to_wav_bytes(&pcm16, 8_000)
        }
        other => Err(GatewayError::invalid(format!(
            "unsupported realtime input audio format {other:?}"
        ))),
    }
}

fn transcript_json(format: TranscriptionResponseFormat, out: &TranscriptionOutput) -> serde_json::Value {
    let mut body = json!({ "text": out.text });
    if matches!(format, TranscriptionResponseFormat::VerboseJson | TranscriptionResponseFormat::VerboseJsonSegments) {
        body["task"] = json!("transcribe");
        body["language"] = json!(out.language);
        body["duration"] = json!(out.duration_seconds);
        if format == TranscriptionResponseFormat::VerboseJsonSegments {
            body["segments"] = serde_json::Value::Array(out.segments.iter().enumerate().map(|(id, s)| {
                json!({"id": id, "start": s.start, "end": s.end, "text": s.text})
            }).collect());
        }
    }
    if out.truncated {
        body["truncated"] = json!(true);
        body["finish_reason"] = json!(out.finish_reason);
    }
    body
}

/// Construct before the first body poll so even a never-polled SSE response
/// retains its request metadata. Only the backend can report final token counts.
struct PendingUsage(Option<UsageHandle>);

impl Drop for PendingUsage {
    fn drop(&mut self) {
        if let Some(usage) = &self.0 {
            usage.stop("cancelled");
        }
    }
}

fn run_transcription(
    canonical_model_id: String,
    backend: Arc<dyn TranscriptionBackend>,
    req: TranscriptionRequest,
    usage: Option<UsageHandle>,
) -> impl std::future::Future<Output = Result<TranscriptionOutput, GatewayError>> {
    let stream = matches!(req.stream, TranscriptionStream::Active(_));
    if let Some(usage) = &usage {
        usage.details(Details {
            model_requested: Some(req.model.clone()),
            model_served: Some(canonical_model_id.clone()),
            stream,
            n_audio: Some(1),
            ..Default::default()
        });
    }
    let mut pending = PendingUsage(usage);
    async move {
        let result = backend.transcribe(req).await;
        if let Some(usage) = pending.0.take() {
            match &result {
                Ok(out) => {
                    usage.stop(&out.finish_reason);
                    usage.tokens(out.prompt_tokens, 0, out.output_tokens, 0);
                }
                Err(err) if err.kind == ErrorKind::Overloaded => {
                    let code = match err.code.as_deref() {
                        Some("sidecar_busy") => "sidecar_busy",
                        Some("evicted_for_primary_kv") => "evicted_for_primary_kv",
                        _ => "sidecar_unavailable",
                    };
                    usage.engine_error(code);
                }
                Err(_) if stream => usage.engine_error("transcription_failed"),
                Err(_) => {}
            }
        }
        if let Ok(out) = &result {
            if out.truncated {
                tracing::warn!(
                    model = canonical_model_id,
                    output_tokens = out.output_tokens,
                    finish_reason = %out.finish_reason,
                    "ASR transcription hit max_new_tokens cap; marking response truncated"
                );
            }
        }
        result
    }
}

pub(crate) fn stream_transcription(
    canonical_model_id: String,
    backend: Arc<dyn TranscriptionBackend>,
    mut req: TranscriptionRequest,
    usage: Option<UsageHandle>,
    permit: tokio::sync::OwnedSemaphorePermit,
) -> Response {
    use axum::response::sse::{Event, KeepAlive, Sse};

    let format = req.response_format;
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    req.stream = TranscriptionStream::Active(tx);
    let mut result = Box::pin(run_transcription(canonical_model_id, backend, req, usage));
    let frames = async_stream::stream! {
        // The body owns admission and the backend future. Disconnect drops
        // both, closing the worker reply or cancelling the outstanding RPC.
        let _permit = permit;
        let event = |body: serde_json::Value| Ok::<_, std::convert::Infallible>(
            Event::default().data(body.to_string())
        );
        let delta = |text: String| event(json!({"type": "transcript.text.delta", "delta": text}));
        let completed = loop {
            tokio::select! {
                Some(text) = rx.recv() => yield delta(text),
                completed = &mut result => break completed,
            }
        };
        // The last chunk can become ready in the same poll as completion.
        while let Ok(text) = rx.try_recv() {
            yield delta(text);
        }
        let body = match completed {
            Ok(out) => {
                let mut body = transcript_json(format, &out);
                body["type"] = json!("transcript.text.done");
                body
            }
            Err(err) => {
                let mut body = err.openai_body();
                body["type"] = json!("error");
                body
            }
        };
        yield event(body);
    };
    Sse::new(frames).keep_alive(KeepAlive::default()).into_response()
}

fn subtitles(segments: &[TranscriptionSegment], vtt: bool) -> Response {
    let timestamp = |seconds: f64| {
        let ms = (seconds * 1000.0).round() as u64;
        format!("{:02}:{:02}:{:02}{}{:03}", ms / 3_600_000, ms / 60_000 % 60,
            ms / 1000 % 60, if vtt { '.' } else { ',' }, ms % 1000)
    };
    let (content_type, prefix) = if vtt {
        ("text/vtt; charset=utf-8", "WEBVTT\n\n")
    } else {
        ("application/x-subrip; charset=utf-8", "")
    };
    let mut body = prefix.to_owned();
    let mut index = 0;
    for segment in segments {
        // Keep model text from opening new cues in either format.
        let text = segment.text.replace(['\r', '\n', '\0'], " ");
        let text = text.trim();
        if text.is_empty() {
            continue;
        }
        if !vtt {
            index += 1;
            body.push_str(&format!("{index}\n"));
        }
        body.push_str(&format!("{} --> {}\n", timestamp(segment.start), timestamp(segment.end)));
        if vtt {
            body.push_str(&text.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;"));
        } else {
            // SRT readers need not decode HTML entities.
            body.push_str(text);
        }
        body.push_str("\n\n");
    }
    ([(header::CONTENT_TYPE, content_type)], body).into_response()
}

/// Execute a buffered ASR request.
pub async fn execute_transcription(
    canonical_model_id: &str,
    backend: Arc<dyn TranscriptionBackend>,
    req: TranscriptionRequest,
    usage: Option<UsageHandle>,
) -> Response {
    let format = req.response_format;
    match run_transcription(canonical_model_id.to_owned(), backend, req, usage).await {
        Ok(out) => {
            let mut response = match format {
                TranscriptionResponseFormat::Srt | TranscriptionResponseFormat::Vtt => {
                    subtitles(&out.segments, format == TranscriptionResponseFormat::Vtt)
                }
                TranscriptionResponseFormat::Json | TranscriptionResponseFormat::VerboseJson
                | TranscriptionResponseFormat::VerboseJsonSegments => {
                    let body = transcript_json(format, &out);
                    (StatusCode::OK, Json(body)).into_response()
                }
                TranscriptionResponseFormat::Text => (
                    StatusCode::OK,
                    [(header::CONTENT_TYPE, "text/plain; charset=utf-8")],
                    out.text,
                )
                    .into_response(),
            };
            if let Ok(val) = HeaderValue::from_str(&out.finish_reason) {
                response
                    .headers_mut()
                    .insert("x-cuteafd-finish-reason", val);
            }
            response.headers_mut().insert(
                "x-cuteafd-truncated",
                HeaderValue::from_static(if out.truncated { "true" } else { "false" }),
            );
            if let Some(start_ms) = out.compute_start_ms {
                if let Ok(val) = HeaderValue::from_str(&start_ms.to_string()) {
                    response
                        .headers_mut()
                        .insert("x-cuteafd-asr-compute-start-ms", val);
                }
            }
            if let Some(end_ms) = out.compute_end_ms {
                if let Ok(val) = HeaderValue::from_str(&end_ms.to_string()) {
                    response
                        .headers_mut()
                        .insert("x-cuteafd-asr-compute-end-ms", val);
                }
            }
            response
        }
        Err(err) => err.openai_response(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn subtitles_round_shared_boundaries_and_skip_blank_cues() {
        let cue = |start, end, text: &str| TranscriptionSegment { start, end, text: text.into() };
        let response = subtitles(&[
            cue(0.0, 299.9999375, "first"),
            cue(299.9999375, 599.0, "你好"),
            cue(599.0, 880.0, " \n"),
            cue(880.0, 1200.0, "last"),
        ], false);
        let body = axum::body::to_bytes(response.into_body(), 1024).await.unwrap();
        assert_eq!(body, concat!(
            "1\n00:00:00,000 --> 00:05:00,000\nfirst\n\n",
            "2\n00:05:00,000 --> 00:09:59,000\n你好\n\n",
            "3\n00:14:40,000 --> 00:20:00,000\nlast\n\n",
        ));
    }

    fn build_multipart(boundary: &str, fields: &[(&str, Option<&str>, Option<&str>, &[u8])]) -> Vec<u8> {
        let mut out = Vec::new();
        for (name, filename, ct, body) in fields {
            out.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
            match filename {
                Some(f) => out.extend_from_slice(
                    format!("Content-Disposition: form-data; name=\"{name}\"; filename=\"{f}\"\r\n")
                        .as_bytes(),
                ),
                None => out.extend_from_slice(
                    format!("Content-Disposition: form-data; name=\"{name}\"\r\n").as_bytes(),
                ),
            }
            if let Some(ct) = ct {
                out.extend_from_slice(format!("Content-Type: {ct}\r\n").as_bytes());
            }
            out.extend_from_slice(b"\r\n");
            out.extend_from_slice(body);
            out.extend_from_slice(b"\r\n");
        }
        out.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
        out
    }

    #[test]
    fn container_magic_overrides_filename_and_mime() {
        for (bytes, format) in [
            (b"\0\0\0\x18ftypM4A ".as_slice(), AudioFormat::Mp4),
            (b"\0\0\0\x18ftypisom", AudioFormat::Mp4),
            (b"OggS", AudioFormat::Ogg),
            (&[0x1a, 0x45, 0xdf, 0xa3], AudioFormat::WebM),
        ] {
            assert_eq!(
                detect_audio_format(bytes, Some("a.wav"), Some("audio/mpeg")).unwrap(),
                format
            );
        }
        assert!(detect_audio_format(b"#EXTM3U", Some("a.m4a"), Some("audio/mp4")).is_err());
    }

    #[test]
    #[ignore = "dev-tier: requires FFmpeg with AAC and libopus encoders"]
    fn phone_and_browser_multipart_audio() {
        use cuteafd_loader_io::media::audio::{decode_asr_16k, AudioDecodeLimits, AudioError};
        use std::process::Command;

        let mut headers = HeaderMap::new();
        headers.insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("multipart/form-data; boundary=asrtest"),
        );
        let dir = tempfile::tempdir().unwrap();
        for (name, codec) in [
            ("phone.m4a", "aac"),
            ("phone.mp4", "aac"),
            ("browser.ogg", "libopus"),
            ("browser.webm", "libopus"),
        ] {
            let path = dir.path().join(name);
            assert!(Command::new("ffmpeg")
                .args(["-v", "error", "-f", "lavfi", "-i", "sine=r=48000:d=0.4",
                       "-ac", "2", "-c:a", codec])
                .arg(&path)
                .status().unwrap().success());
            let bytes = std::fs::read(path).unwrap();
            let body = build_multipart("asrtest", &[
                ("model", None, None, b"qwen3-asr"),
                ("file", Some(name), None, &bytes),
            ]);
            let req = parse_transcription_request(&headers, &body).unwrap();
            let mut limits = AudioDecodeLimits::default();
            let pcm = decode_asr_16k(&req.audio_bytes, req.format, limits).unwrap();
            assert!((6300..6900).contains(&pcm.len()), "{name}: {}", pcm.len());
            assert!(pcm.iter().all(|s| s.abs() <= 1.0));
            assert!(pcm.iter().any(|s| s.abs() > 0.01));
            assert!(matches!(
                decode_asr_16k(&bytes[..12], req.format, limits),
                Err(AudioError::Invalid(message)) if message == "audio container decoding failed or timed out"
            ));
            // Mono 16 kHz would fit, but the source is stereo 48 kHz.
            limits.source_pcm_bytes = 32768;
            assert!(matches!(
                decode_asr_16k(&bytes, req.format, limits),
                Err(AudioError::Invalid(message)) if message.contains("32768 bytes (4096 frames at 48000 Hz, 2 channels")
            ));
            limits = AudioDecodeLimits::default();
            limits.encoded_bytes = bytes.len() - 1;
            assert!(decode_asr_16k(&bytes, req.format, limits).is_err());
        }
    }

    fn wav_header_bytes() -> Vec<u8> {
        let mut b = b"RIFF\x24\x00\x00\x00WAVEfmt ".to_vec();
        b.extend_from_slice(&[0u8; 32]);
        b
    }

    #[test]
    fn parses_valid_wav_multipart_and_rejects_pr1_unsupported_options() {
        let boundary = "----CuteAfdTestBoundary";
        let mut headers = HeaderMap::new();
        headers.insert(
            header::CONTENT_TYPE,
            format!("multipart/form-data; boundary={boundary}")
                .parse()
                .unwrap(),
        );
        let wav = wav_header_bytes();
        let body = build_multipart(
            boundary,
            &[
                ("model", None, None, b"qwen3-asr"),
                ("file", Some("sample.wav"), Some("audio/wav"), &wav),
                ("language", None, None, b"en"),
                ("prompt", None, None, b"CuteAFD"),
                ("response_format", None, None, b"text"),
                ("temperature", None, None, b"0.0"),
            ],
        );
        let req = parse_transcription_request(&headers, &body).unwrap();
        assert_eq!(req.model, "qwen3-asr");
        assert_eq!(req.format, AudioFormat::Wav);
        assert_eq!(req.language.as_deref(), Some("en"));
        assert_eq!(req.prompt.as_deref(), Some("CuteAFD"));
        assert_eq!(req.response_format, TranscriptionResponseFormat::Text);

        // Word alignment is unavailable.
        let ts_body = build_multipart(
            boundary,
            &[
                ("model", None, None, b"qwen3-asr"),
                ("file", Some("a.wav"), Some("audio/wav"), &wav),
                ("timestamp_granularities[]", None, None, b"word"),
            ],
        );
        assert_eq!(
            parse_transcription_request(&headers, &ts_body).unwrap_err().kind,
            ErrorKind::InvalidRequest
        );

        // Segments require verbose_json.
        for (field, val) in [
            ("timestamp_granularities", b"segment".as_slice()),
            ("response_format", b"unknown".as_slice()),
            ("stream", b"maybe".as_slice()),
        ] {
            let b = build_multipart(
                boundary,
                &[
                    ("model", None, None, b"qwen3-asr"),
                    ("file", Some("a.wav"), Some("audio/wav"), &wav),
                    (field, None, None, val),
                ],
            );
            assert_eq!(
                parse_transcription_request(&headers, &b).unwrap_err().kind,
                ErrorKind::InvalidRequest,
                "field={field}"
            );
        }
    }

    #[test]
    fn rejects_overlong_prompt_and_handles_lf_binary_quoted_filenames_and_mp3_sniff() {
        let boundary = "----CuteAfdEdgeBoundary";
        let mut headers = HeaderMap::new();
        headers.insert(
            header::CONTENT_TYPE,
            format!("multipart/form-data; boundary={boundary}")
                .parse()
                .unwrap(),
        );
        let wav = wav_header_bytes();

        // 1. Overlong prompt (> MAX_PROMPT_BYTES) rejected immediately with HTTP 400.
        let huge_prompt = vec![b'a'; MAX_PROMPT_BYTES + 1];
        let overlong_body = build_multipart(
            boundary,
            &[
                ("model", None, None, b"qwen3-asr"),
                ("file", Some("a.wav"), Some("audio/wav"), &wav),
                ("prompt", None, None, &huge_prompt),
            ],
        );
        let err = parse_transcription_request(&headers, &overlong_body).unwrap_err();
        assert_eq!(err.kind, ErrorKind::InvalidRequest);
        assert!(err.message.contains("prompt field exceeds"), "{}", err.message);

        // 2. Quoted filename containing semicolons and escaped quotes keeps its extension.
        let non_magic_payload = b"raw-bytes-requiring-ext-fallback";
        let quoted_body = build_multipart(
            boundary,
            &[
                ("model", None, None, b"qwen3-asr"),
                ("file", Some(r#"a;b\"c;d.wav"#), None, non_magic_payload),
            ],
        );
        let req = parse_transcription_request(&headers, &quoted_body).unwrap();
        assert_eq!(req.filename.as_deref(), Some(r#"a;b"c;d.wav"#));
        assert_eq!(req.format, AudioFormat::Wav);

        // 3. LF-only multipart body with `\r\n\r\n` inside binary audio must NOT swallow
        //    later parts or split headers in the wrong place.
        let mut binary_with_crlf = wav_header_bytes();
        binary_with_crlf.extend_from_slice(b"\r\n\r\nfake-header-in-audio\r\n");
        let mut lf_body = Vec::new();
        lf_body.extend_from_slice(format!("--{boundary}\n").as_bytes());
        lf_body.extend_from_slice(b"Content-Disposition: form-data; name=\"file\"; filename=\"lf.wav\"\nContent-Type: audio/wav\n\n");
        lf_body.extend_from_slice(&binary_with_crlf);
        lf_body.extend_from_slice(format!("\n--{boundary}\n").as_bytes());
        lf_body.extend_from_slice(b"Content-Disposition: form-data; name=\"model\"\n\nqwen3-asr");
        lf_body.extend_from_slice(format!("\n--{boundary}\n").as_bytes());
        lf_body.extend_from_slice(b"Content-Disposition: form-data; name=\"language\"\n\nen");
        lf_body.extend_from_slice(format!("\n--{boundary}--\n").as_bytes());
        let lf_req = parse_transcription_request(&headers, &lf_body).unwrap();
        assert_eq!(lf_req.model, "qwen3-asr");
        assert_eq!(lf_req.language.as_deref(), Some("en"));
        assert_eq!(lf_req.audio_bytes, binary_with_crlf);

        // 4. CRLF multipart body with `\n\n` and `\n--boundary` inside binary payload preserves exact bytes.
        let mut binary_with_lf_delim = wav_header_bytes();
        binary_with_lf_delim.extend_from_slice(format!("\n\n\n--{boundary}\nstill-audio").as_bytes());
        let crlf_body = build_multipart(
            boundary,
            &[
                ("file", Some("crlf.wav"), Some("audio/wav"), &binary_with_lf_delim),
                ("model", None, None, b"qwen3-asr"),
            ],
        );
        let crlf_req = parse_transcription_request(&headers, &crlf_body).unwrap();
        assert_eq!(crlf_req.audio_bytes, binary_with_lf_delim);

        // 5. MP3 sync-word sniff accepts valid MPEG frames and rejects AAC ADTS & UTF-16LE BOM.
        assert_eq!(
            detect_audio_format(&[0xFF, 0xFB, 0x90, 0x64], None, None).unwrap(),
            AudioFormat::Mp3
        );
        assert_eq!(
            detect_audio_format(&[0xFF, 0xF3, 0x48, 0x00], None, None).unwrap(),
            AudioFormat::Mp3
        );
        assert_eq!(
            detect_audio_format(b"ID3\x03\x00\x00\x00", None, None).unwrap(),
            AudioFormat::Mp3
        );
        for bad in [
            [0xFF, 0xF1, 0x50, 0x80].as_slice(), // AAC ADTS (MPEG-4)
            [0xFF, 0xF9, 0x50, 0x80].as_slice(), // AAC ADTS (MPEG-2)
            [0xFF, 0xFE, 0x68, 0x00].as_slice(), // UTF-16LE BOM
            [0xFF, 0xFF, 0x00, 0x00].as_slice(), // non-MP3 padding
        ] {
            let err = detect_audio_format(bad, None, None).unwrap_err();
            assert_eq!(err.kind, ErrorKind::InvalidRequest, "bytes={bad:02x?}");
        }
    }

    #[test]
    fn realtime_audio_to_wav_roundtrips_through_shared_asr_16k_resampler() {
        use cuteafd_loader_io::media::audio::{decode_asr_16k, AudioDecodeLimits};

        // 1. 24 kHz mono PCM16 (0.5 s = 12,000 samples) -> resampled cleanly to 8,000 @ 16 kHz.
        let mut pcm_24k = Vec::with_capacity(12_000 * 2);
        for i in 0..12_000 {
            let s = ((i as f32) * 440.0 * 2.0 * std::f32::consts::PI / 24_000.0).sin() * 0.4;
            let q = (s * 32767.0).round() as i16;
            pcm_24k.extend_from_slice(&q.to_le_bytes());
        }
        let wav_24k = realtime_audio_to_wav(&pcm_24k, "pcm16").unwrap();
        assert_eq!(&wav_24k[0..4], b"RIFF");
        assert_eq!(&wav_24k[8..12], b"WAVE");
        assert_eq!(u32::from_le_bytes(wav_24k[24..28].try_into().unwrap()), 24_000);
        let decoded_24k =
            decode_asr_16k(&wav_24k, AudioFormat::Wav, AudioDecodeLimits::default()).unwrap();
        assert_eq!(decoded_24k.len(), 8_000);
        assert!(decoded_24k.iter().all(|v| v.is_finite() && (-1.0..=1.0).contains(v)));

        // 2. 16 kHz mono PCM16 (0.25 s = 4,000 samples) -> identity rate pass through decode_asr_16k.
        let mut pcm_16k = Vec::with_capacity(4_000 * 2);
        for i in 0..4_000 {
            let q = if i % 2 == 0 { 8_192i16 } else { -8_192i16 };
            pcm_16k.extend_from_slice(&q.to_le_bytes());
        }
        let wav_16k = realtime_audio_to_wav(&pcm_16k, "pcm16_16k").unwrap();
        let decoded_16k =
            decode_asr_16k(&wav_16k, AudioFormat::Wav, AudioDecodeLimits::default()).unwrap();
        assert_eq!(decoded_16k.len(), 4_000);
        assert!((decoded_16k[0] - 0.25).abs() < 1e-6);
        assert!((decoded_16k[1] + 0.25).abs() < 1e-6);

        // 3. 8 kHz G.711 u-law and A-law (0.5 s = 4,000 bytes) -> upsampled cleanly to 8,000 @ 16 kHz.
        for (fmt, byte) in [("g711_ulaw", 0x80u8), ("g711_alaw", 0xAAu8)] {
            let g711 = vec![byte; 4_000];
            let wav = realtime_audio_to_wav(&g711, fmt).unwrap();
            assert_eq!(u32::from_le_bytes(wav[24..28].try_into().unwrap()), 8_000);
            let decoded =
                decode_asr_16k(&wav, AudioFormat::Wav, AudioDecodeLimits::default()).unwrap();
            assert_eq!(decoded.len(), 8_000);
            assert!(decoded.iter().all(|v| v.is_finite()));
        }

        // 4. Reject empty, odd-byte PCM16, >300s, and unsupported formats.
        assert_eq!(
            realtime_audio_to_wav(&[], "pcm16").unwrap_err().kind,
            ErrorKind::InvalidRequest
        );
        assert_eq!(
            realtime_audio_to_wav(&[1, 2, 3], "pcm16").unwrap_err().kind,
            ErrorKind::InvalidRequest
        );
        assert_eq!(
            realtime_audio_to_wav(&[0, 0], "opus").unwrap_err().kind,
            ErrorKind::InvalidRequest
        );
        assert_eq!(
            pcm16_to_wav_bytes(&[0u8; 4], 4_000).unwrap_err().kind,
            ErrorKind::InvalidRequest
        );

        // 5. realtime_audio_is_below_min_duration identifies empty and <10 ms clips while
        // still rejecting odd-byte PCM16 and unknown formats.
        assert!(realtime_audio_is_below_min_duration(&[], "pcm16").unwrap());
        assert!(realtime_audio_is_below_min_duration(&[], "g711_ulaw").unwrap());
        assert!(realtime_audio_is_below_min_duration(&vec![0u8; 238 * 2], "pcm16").unwrap());
        assert!(!realtime_audio_is_below_min_duration(&vec![0u8; 239 * 2], "pcm16").unwrap());
        assert!(realtime_audio_is_below_min_duration(&vec![0u8; 159 * 2], "pcm16_16k").unwrap());
        assert!(!realtime_audio_is_below_min_duration(&vec![0u8; 160 * 2], "pcm16_16k").unwrap());
        assert!(realtime_audio_is_below_min_duration(&vec![0x80u8; 79], "g711_ulaw").unwrap());
        assert!(!realtime_audio_is_below_min_duration(&vec![0x80u8; 80], "g711_ulaw").unwrap());
        assert_eq!(
            realtime_audio_is_below_min_duration(&[1, 2, 3], "pcm16")
                .unwrap_err()
                .kind,
            ErrorKind::InvalidRequest
        );
        assert_eq!(
            realtime_audio_is_below_min_duration(&[], "opus")
                .unwrap_err()
                .kind,
            ErrorKind::InvalidRequest
        );
    }
}
