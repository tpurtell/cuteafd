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

/// Maximum encoded audio file upload size (32 MiB, matching 300 s compressed audio).
pub const MAX_AUDIO_FILE_BYTES: usize = ASR_MAX_ENCODED_BYTES;
/// Maximum HTTP multipart request body size (32 MiB file + 1 MiB form fields/headers).
pub const MAX_MULTIPART_BODY_BYTES: usize = MAX_AUDIO_FILE_BYTES + (1 << 20);
const MAX_MULTIPART_PARTS: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TranscriptionResponseFormat {
    Json,
    Text,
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
    pub response_format: TranscriptionResponseFormat,
}

/// Completed transcription output returned by an ASR backend.
#[derive(Debug, Clone)]
pub struct TranscriptionOutput {
    pub text: String,
    pub language: Option<String>,
    pub duration_seconds: f64,
    pub prompt_tokens: u64,
    pub output_tokens: u64,
    pub truncated: bool,
    pub finish_reason: String,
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

/// Extract the `boundary` parameter from a `multipart/form-data` `Content-Type` header.
pub fn extract_multipart_boundary(headers: &HeaderMap) -> Result<String, GatewayError> {
    let raw = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .ok_or_else(|| GatewayError::invalid("missing Content-Type: multipart/form-data header"))?;
    let mut parts = raw.split(';');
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
    for segment in header_val.split(';').skip(1) {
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

    loop {
        if parts.len() >= MAX_MULTIPART_PARTS {
            return Err(GatewayError::invalid("multipart form exceeds maximum part count"));
        }
        let rest = body.get(cursor..).unwrap_or(&[]);
        if rest.starts_with(b"--") {
            break;
        }
        if rest.starts_with(b"\r\n") {
            cursor += 2;
        } else if rest.starts_with(b"\n") {
            cursor += 1;
        } else {
            return Err(GatewayError::invalid(
                "malformed multipart body: unexpected bytes after boundary",
            ));
        }

        // Split part headers from part body (`\r\n\r\n` or `\n\n`).
        let part_slice = body.get(cursor..).unwrap_or(&[]);
        let (hdr_end, sep_len) = if let Some(pos) = find_bytes(part_slice, b"\r\n\r\n") {
            (pos, 4)
        } else if let Some(pos) = find_bytes(part_slice, b"\n\n") {
            (pos, 2)
        } else {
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

        let data_start = cursor + hdr_end + sep_len;
        let remaining = body.get(data_start..).unwrap_or(&[]);
        // Next delimiter is preceded by `\r\n` or `\n`.
        let crlf_delim = [b"\r\n".as_slice(), delim_bytes].concat();
        let lf_delim = [b"\n".as_slice(), delim_bytes].concat();
        let (data_end_rel, next_cursor) = if let Some(pos) = find_bytes(remaining, &crlf_delim) {
            (pos, data_start + pos + 2 + delim_bytes.len())
        } else if let Some(pos) = find_bytes(remaining, &lf_delim) {
            (pos, data_start + pos + 1 + delim_bytes.len())
        } else {
            return Err(GatewayError::invalid(
                "malformed multipart body: missing closing boundary",
            ));
        };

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

fn unsupported_container_error(container: &str) -> GatewayError {
    GatewayError::invalid(format!(
        "unsupported audio container '{container}': offline PR 1 supports wav, flac, and mp3 (m4a/mp4/ogg/webm decoding arrives in PR 3)"
    ))
}

/// Detect audio container format from magic bytes, filename extension, and MIME type.
/// Explicitly rejects `m4a`/`mp4`/`ogg`/`webm` with HTTP 400 in PR 1 (claude #4669 nit).
pub fn detect_audio_format(
    bytes: &[u8],
    filename: Option<&str>,
    content_type: Option<&str>,
) -> Result<AudioFormat, GatewayError> {
    // 1. Check unsupported container magic bytes first so mislabeled files fail cleanly.
    if bytes.len() >= 12 && &bytes[4..8] == b"ftyp" {
        return Err(unsupported_container_error("mp4/m4a"));
    }
    if bytes.starts_with(b"OggS") {
        return Err(unsupported_container_error("ogg"));
    }
    if bytes.starts_with(&[0x1A, 0x45, 0xDF, 0xA3]) {
        return Err(unsupported_container_error("webm"));
    }

    // 2. Check filename extension & MIME type for explicit unsupported containers.
    let ext = filename
        .and_then(|f| f.rsplit('.').next())
        .map(str::to_ascii_lowercase);
    if let Some(ext) = ext.as_deref() {
        if matches!(ext, "m4a" | "mp4" | "mp4a" | "ogg" | "oga" | "opus" | "webm") {
            return Err(unsupported_container_error(ext));
        }
    }
    let mime = content_type
        .map(|ct| ct.split(';').next().unwrap_or("").trim().to_ascii_lowercase());
    if let Some(m) = mime.as_deref() {
        if matches!(
            m,
            "audio/mp4"
                | "audio/m4a"
                | "audio/x-m4a"
                | "video/mp4"
                | "audio/ogg"
                | "application/ogg"
                | "audio/opus"
                | "audio/webm"
                | "video/webm"
        ) {
            return Err(unsupported_container_error(m));
        }
    }

    // 3. Supported container magic bytes.
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
        return Ok(AudioFormat::Wav);
    }
    if bytes.starts_with(b"fLaC") {
        return Ok(AudioFormat::Flac);
    }
    if bytes.starts_with(b"ID3")
        || (bytes.len() >= 2 && bytes[0] == 0xFF && (bytes[1] & 0xE0) == 0xE0)
    {
        return Ok(AudioFormat::Mp3);
    }

    // 4. Fallback to declared extension / MIME type for valid wav/flac/mp3.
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
        "unrecognized audio container: upload wav, flac, or mp3",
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
                            "audio file exceeds {} byte limit (32 MiB)",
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
                    "verbose_json" => {
                        return Err(GatewayError::invalid(
                            "response_format 'verbose_json' is not supported in PR 1 (arrives in PR 3)",
                        ));
                    }
                    "srt" | "vtt" => {
                        return Err(GatewayError::invalid(format!(
                            "response_format '{}' requires timestamps, which are not supported yet (planned for PR 4)",
                            s.trim()
                        )));
                    }
                    other => {
                        return Err(GatewayError::invalid(format!(
                            "unsupported response_format {other:?}; expected 'json' or 'text'"
                        )));
                    }
                }
            }
            "timestamp_granularities[]" | "timestamp_granularities" => {
                return Err(GatewayError::invalid(
                    "timestamp_granularities[] is not supported yet (planned for forced-aligner PR 4)",
                ));
            }
            "stream" => {
                let s = String::from_utf8(part.body)
                    .map_err(|_| GatewayError::invalid("stream field must be UTF-8"))?;
                match s.trim().to_ascii_lowercase().as_str() {
                    "" | "false" | "0" => {}
                    "true" | "1" => {
                        return Err(GatewayError::invalid(
                            "stream=true SSE transcription is not supported in PR 1 (arrives in PR 3)",
                        ));
                    }
                    other => {
                        return Err(GatewayError::invalid(format!(
                            "invalid stream value {other:?}; expected 'false'"
                        )));
                    }
                }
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

    Ok(TranscriptionRequest {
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

/// Execute an ASR request against `backend`, record usage metadata, and format the HTTP response.
pub async fn execute_transcription(
    canonical_model_id: &str,
    backend: Arc<dyn TranscriptionBackend>,
    req: TranscriptionRequest,
    usage: Option<UsageHandle>,
) -> Response {
    let requested_model = req.model.clone();
    let format = req.response_format;
    match backend.transcribe(req).await {
        Ok(out) => {
            if out.truncated {
                tracing::warn!(
                    model = canonical_model_id,
                    output_tokens = out.output_tokens,
                    finish_reason = %out.finish_reason,
                    "ASR transcription hit max_new_tokens cap; marking response truncated"
                );
            }
            if let Some(usage) = usage {
                usage.details(Details {
                    model_requested: Some(requested_model),
                    model_served: Some(canonical_model_id.to_owned()),
                    stream: false,
                    n_audio: Some(1),
                    stop_reason: Some(out.finish_reason.clone()),
                    ..Default::default()
                });
                usage.tokens(out.prompt_tokens, 0, out.output_tokens, 0);
            }
            let mut response = match format {
                TranscriptionResponseFormat::Json => {
                    let body = if out.truncated {
                        json!({
                            "text": out.text,
                            "truncated": true,
                            "finish_reason": out.finish_reason,
                        })
                    } else {
                        json!({ "text": out.text })
                    };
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
            response
        }
        Err(err) => {
            if let Some(usage) = usage {
                usage.details(Details {
                    model_requested: Some(requested_model),
                    model_served: Some(canonical_model_id.to_owned()),
                    stream: false,
                    n_audio: Some(1),
                    ..Default::default()
                });
                if err.kind == ErrorKind::Overloaded {
                    usage.engine_error("sidecar_unavailable");
                }
            }
            err.openai_response()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

        // Unsupported containers in PR 1 (m4a, mp4, ogg, webm) -> 400 InvalidRequest
        for (fname, ct, magic) in [
            ("clip.m4a", "audio/mp4", b"\x00\x00\x00\x18ftypM4A ".as_slice()),
            ("clip.mp4", "video/mp4", b"\x00\x00\x00\x18ftypisom".as_slice()),
            ("clip.ogg", "audio/ogg", b"OggS\x00\x02\x00\x00".as_slice()),
            ("clip.webm", "audio/webm", &[0x1A, 0x45, 0xDF, 0xA3, 0, 0, 0, 0]),
        ] {
            let b = build_multipart(
                boundary,
                &[
                    ("model", None, None, b"qwen3-asr"),
                    ("file", Some(fname), Some(ct), magic),
                ],
            );
            let err = parse_transcription_request(&headers, &b).unwrap_err();
            assert_eq!(err.kind, ErrorKind::InvalidRequest, "fname={fname}");
            assert!(err.message.contains("unsupported audio container"), "{}", err.message);
        }

        // timestamp_granularities[] -> 400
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

        // srt / vtt / verbose_json / stream=true -> 400
        for (field, val) in [
            ("response_format", b"srt".as_slice()),
            ("response_format", b"vtt".as_slice()),
            ("response_format", b"verbose_json".as_slice()),
            ("stream", b"true".as_slice()),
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
}
