//! Bounded audio input (300 s cap), calibrated 10ms log-dBFS RMS VAD, and
//! streaming `Transcriber` / `Synthesizer` traits for `/v1/realtime`.
use super::{
    super::error::GatewayError,
    protocol::{id, invalid},
};
use base64::{engine::general_purpose::STANDARD, Engine};
use futures::{future::BoxFuture, stream::BoxStream};
use serde_json::Value;

/// Maximum buffered or committed input audio duration in milliseconds (300 s).
pub const MAX_AUDIO_DURATION_MS: usize = 300_000;
/// 300 s at 24 kHz mono PCM16 (`48 B/ms`).
pub const MAX_PCM16_BYTES: usize = MAX_AUDIO_DURATION_MS * 48;
/// 300 s at 8 kHz mono G.711 μ-law / A-law (`8 B/ms`).
pub const MAX_G711_BYTES: usize = MAX_AUDIO_DURATION_MS * 8;

/// Error code emitted when buffered or submitted input audio exceeds 300 s.
pub const AUDIO_BUFFER_LIMIT_EXCEEDED: &str = "audio_buffer_limit_exceeded";

#[derive(Clone)]
pub struct TranscriptionRequest {
    pub item_id: String,
    pub format: String,
    pub audio: Vec<u8>,
    pub model: Option<String>,
    pub language: Option<String>,
    pub prompt: Option<String>,
    pub cancel: tokio::sync::watch::Receiver<bool>,
    /// Optional per-utterance child usage handle so in-process transcribers
    /// record prompt/output token counts consistently with `/v1/audio/transcriptions`.
    pub usage: Option<crate::usage::UsageHandle>,
}

impl std::fmt::Debug for TranscriptionRequest {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TranscriptionRequest")
            .field("item_id", &self.item_id)
            .field("format", &self.format)
            .field("audio_bytes", &self.audio.len())
            .field("model", &self.model)
            .field("language", &self.language)
            .field("prompt", &self.prompt)
            .field("has_usage", &self.usage.is_some())
            .finish()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TranscriptEvent {
    Delta(String),
    Completed {
        text: String,
        language: Option<String>,
        truncated: bool,
    },
}

pub type TranscriptStream = BoxStream<'static, Result<TranscriptEvent, GatewayError>>;

/// Pull the next event from a [`TranscriptStream`] without requiring callers to
/// depend directly on `futures::StreamExt`.
pub async fn next_transcript_event(
    stream: &mut TranscriptStream,
) -> Option<Result<TranscriptEvent, GatewayError>> {
    use futures::StreamExt;
    stream.next().await
}

pub trait Transcriber: Send + Sync {
    fn transcribe_stream(
        &self,
        req: TranscriptionRequest,
    ) -> BoxFuture<'static, Result<TranscriptStream, GatewayError>>;
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SynthesisRequest {
    pub generation_id: u64,
    pub voice: Option<String>,
    pub language: Option<String>,
    pub format: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioChunk {
    pub generation_id: u64,
    pub seq: u64,
    pub bytes: Vec<u8>,
    pub duration_ms: u32,
}

pub type AudioChunkStream = BoxStream<'static, Result<AudioChunk, GatewayError>>;

pub trait Synthesizer: Send + Sync {
    fn synthesize_stream(
        &self,
        req: SynthesisRequest,
        text_rx: tokio::sync::mpsc::Receiver<String>,
        cancel: tokio::sync::watch::Receiver<bool>,
    ) -> BoxFuture<'static, Result<AudioChunkStream, GatewayError>>;
}

/// Wrap a bounded `mpsc::Receiver` of [`AudioChunk`] items into an
/// [`AudioChunkStream`], invoking `on_drop` synchronously if the stream is
/// dropped (including before its first poll, e.g. on barge-in or disconnect).
pub fn audio_chunk_stream_from_receiver(
    mut rx: tokio::sync::mpsc::Receiver<Result<AudioChunk, GatewayError>>,
    on_drop: impl FnOnce() + Send + 'static,
) -> AudioChunkStream {
    struct DropHook<F: FnOnce()>(Option<F>);
    impl<F: FnOnce()> Drop for DropHook<F> {
        fn drop(&mut self) {
            if let Some(f) = self.0.take() {
                f();
            }
        }
    }
    let hook = DropHook(Some(on_drop));
    let stream = async_stream::stream! {
        let _hook = hook;
        while let Some(item) = rx.recv().await {
            yield item;
        }
    };
    Box::pin(stream)
}

/// Pull the next item from an [`AudioChunkStream`] (convenience helper for
/// downstream crates that do not depend on `futures` directly).
pub async fn next_audio_chunk(
    stream: &mut AudioChunkStream,
) -> Option<Result<AudioChunk, GatewayError>> {
    use futures::StreamExt;
    stream.next().await
}

/// Map OpenAI's `[0.0, 1.0]` VAD threshold wire value onto a calibrated
/// linear RMS amplitude via a log-dBFS curve:
/// - `0.0 -> -60 dBFS (0.00100 RMS)`
/// - `0.5 -> -36 dBFS (0.01585 RMS)`
/// - `1.0 -> -12 dBFS (0.25119 RMS)`
pub fn rms_threshold(threshold: f64) -> f64 {
    10f64.powf((-60.0 + 48.0 * threshold) / 20.0)
}

pub fn bytes_per_ms(format: &str) -> usize {
    if format == "pcm16" {
        48
    } else {
        8
    }
}

pub fn max_bytes_for_format(format: &str) -> usize {
    if format == "pcm16" {
        MAX_PCM16_BYTES
    } else {
        MAX_G711_BYTES
    }
}

pub fn audio_limit_error(format: &str) -> GatewayError {
    let max_bytes = max_bytes_for_format(format);
    invalid(
        "audio",
        &format!(
            "audio buffer exceeds 300 s limit ({max_bytes} B for {format}); commit or clear it"
        ),
    )
    .with_code(AUDIO_BUFFER_LIMIT_EXCEEDED)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TranscriptionConfig {
    pub model: String,
    pub language: Option<String>,
    pub prompt: Option<String>,
}

#[derive(Clone, Debug)]
pub struct Settings {
    pub format: String,
    pub output_format: String,
    pub voice: Option<String>,
    pub vad: Option<Vad>,
    pub transcription: bool,
    pub transcription_config: Option<TranscriptionConfig>,
}

#[derive(Clone, Debug)]
pub struct Vad {
    pub threshold: f64,
    pub prefix_ms: u32,
    pub silence_ms: u32,
    pub create_response: bool,
    pub interrupt_response: bool,
    pub idle_timeout_ms: Option<u64>,
}

impl Settings {
    pub fn bytes_per_ms(&self) -> usize {
        bytes_per_ms(&self.format)
    }

    pub fn max_bytes(&self) -> usize {
        max_bytes_for_format(&self.format)
    }
}

fn parse_ga_format(node: &Value, param: &str) -> Result<&'static str, GatewayError> {
    match node["type"].as_str().unwrap_or("audio/pcm") {
        "audio/pcm" => {
            if node["rate"].as_u64().unwrap_or(24000) != 24000 {
                return Err(invalid(
                    &format!("{param}.rate"),
                    "PCM must be 24000 Hz mono",
                ));
            }
            Ok("pcm16")
        }
        "audio/pcmu" => Ok("g711_ulaw"),
        "audio/pcma" => Ok("g711_alaw"),
        _ => Err(invalid(param, "unsupported audio format")),
    }
}

fn parse_beta_format(format: &str, param: &str) -> Result<&'static str, GatewayError> {
    match format {
        "pcm16" => Ok("pcm16"),
        "g711_ulaw" => Ok("g711_ulaw"),
        "g711_alaw" => Ok("g711_alaw"),
        _ => Err(invalid(param, "unsupported audio format")),
    }
}

pub fn settings(config: &Value, beta: bool) -> Result<Settings, GatewayError> {
    let input = if beta {
        config
    } else {
        &config["audio"]["input"]
    };
    let format = if beta {
        parse_beta_format(
            input["input_audio_format"].as_str().unwrap_or("pcm16"),
            "input_audio_format",
        )?
    } else {
        parse_ga_format(&input["format"], "audio.input.format")?
    };
    let output_format = if beta {
        parse_beta_format(
            config["output_audio_format"].as_str().unwrap_or("pcm16"),
            "output_audio_format",
        )?
    } else {
        parse_ga_format(&config["audio"]["output"]["format"], "audio.output.format")?
    };
    let voice_val = if beta {
        config.get("voice")
    } else {
        config.pointer("/audio/output/voice")
    };
    let voice = match voice_val {
        None | Some(Value::Null) => None,
        Some(v) => Some(
            v.as_str()
                .ok_or_else(|| invalid("voice", "voice must be a string"))?
                .to_owned(),
        ),
    };
    let td = &input["turn_detection"];
    let vad = if td.is_null() {
        None
    } else {
        if td["type"] == "semantic_vad" {
            return Err(GatewayError::unsupported(
                "semantic_vad requires a turn detection model; use server_vad or null",
            )
            .with_param("turn_detection.type"));
        }
        if td["type"] != "server_vad" {
            return Err(invalid(
                "turn_detection.type",
                "turn detection must be server_vad or null",
            ));
        }
        let threshold = td.get("threshold").map_or(Ok(0.5), |v| {
            v.as_f64()
                .ok_or_else(|| invalid("turn_detection.threshold", "threshold must be numeric"))
        })?;
        if !(0.0..=1.0).contains(&threshold) {
            return Err(invalid(
                "turn_detection.threshold",
                "threshold must be between 0 and 1",
            ));
        }
        let integer = |key: &str, default: u32, max: u32| -> Result<u32, GatewayError> {
            let n = td
                .get(key)
                .map_or(Some(default as u64), Value::as_u64)
                .ok_or_else(|| invalid(key, "must be a non-negative integer"))?;
            if n > max as u64 {
                return Err(invalid(key, "VAD duration exceeds supported limit"));
            }
            Ok(n as u32)
        };
        let boolean = |key: &str| -> Result<bool, GatewayError> {
            td.get(key).map_or(Ok(true), |v| {
                v.as_bool().ok_or_else(|| invalid(key, "must be a boolean"))
            })
        };
        let idle_timeout_ms =
            if let Some(timeout) = td.get("idle_timeout_ms").filter(|v| !v.is_null()) {
                let n = timeout.as_u64().ok_or_else(|| {
                    invalid("turn_detection.idle_timeout_ms", "must be an integer")
                })?;
                if !(6000..=30000).contains(&n) {
                    return Err(invalid(
                        "turn_detection.idle_timeout_ms",
                        "must be 6000..30000",
                    ));
                }
                Some(n)
            } else {
                None
            };
        Some(Vad {
            threshold,
            prefix_ms: integer("prefix_padding_ms", 300, 10000)?,
            silence_ms: integer("silence_duration_ms", 500, 10000)?,
            create_response: boolean("create_response")?,
            interrupt_response: boolean("interrupt_response")?,
            idle_timeout_ms,
        })
    };
    let trans = if beta {
        &config["input_audio_transcription"]
    } else {
        &input["transcription"]
    };
    let transcription_config = if trans.is_null() {
        None
    } else {
        let model = trans
            .as_object()
            .and_then(|o| o.get("model"))
            .and_then(Value::as_str)
            .ok_or_else(|| invalid("input_audio_transcription", "transcription requires a model"))?
            .to_owned();
        let opt_str = |key: &str| -> Result<Option<String>, GatewayError> {
            match trans.get(key) {
                None | Some(Value::Null) => Ok(None),
                Some(v) => Ok(Some(
                    v.as_str()
                        .ok_or_else(|| {
                            invalid(
                                &format!("input_audio_transcription.{key}"),
                                "must be a string",
                            )
                        })?
                        .to_owned(),
                )),
            }
        };
        Some(TranscriptionConfig {
            model,
            language: opt_str("language")?,
            prompt: opt_str("prompt")?,
        })
    };
    Ok(Settings {
        format: format.into(),
        output_format: output_format.into(),
        voice,
        vad,
        transcription: transcription_config.is_some(),
        transcription_config,
    })
}

/// Decode base64 input audio enforcing the 300 s format-specific byte cap
/// (`14,400,000 B` for 24 kHz `pcm16`, `2,400,000 B` for 8 kHz G.711).
pub fn decode(data: &str, format: &str) -> Result<Vec<u8>, GatewayError> {
    let max_bytes = max_bytes_for_format(format);
    if data.len() > max_bytes * 4 / 3 + 4 {
        return Err(audio_limit_error(format));
    }
    let bytes = decode_stored(data, format)?;
    if bytes.len() > max_bytes {
        return Err(audio_limit_error(format));
    }
    Ok(bytes)
}

/// Decode base64 audio bytes without applying the input 300 s cap (used when
/// reading already-stored assistant audio for truncation).
pub fn decode_stored(data: &str, format: &str) -> Result<Vec<u8>, GatewayError> {
    let bytes = STANDARD
        .decode(data)
        .map_err(|_| invalid("audio", "audio must be valid base64"))?;
    if format == "pcm16" && bytes.len() % 2 != 0 {
        return Err(invalid(
            "audio",
            "PCM16 audio requires complete 16-bit samples",
        ));
    }
    Ok(bytes)
}

#[derive(Debug)]
pub enum Activity {
    Started {
        item_id: String,
        start_ms: u64,
    },
    Stopped {
        item_id: String,
        end_ms: u64,
        audio: Vec<u8>,
    },
}

#[derive(Default)]
pub struct Buffer {
    bytes: Vec<u8>,
    pending: Vec<u8>,
    timeline_ms: u64,
    speech: Option<String>,
    silence_ms: u32,
    deferred_stop: Option<Activity>,
}

impl Buffer {
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty() && self.pending.is_empty() && self.deferred_stop.is_none()
    }
    pub fn len(&self) -> usize {
        let deferred = match &self.deferred_stop {
            Some(Activity::Stopped { audio, .. }) => audio.len(),
            _ => 0,
        };
        self.bytes.len() + self.pending.len() + deferred
    }
    pub fn speaking(&self) -> bool {
        self.speech.is_some()
    }
    pub fn has_deferred_stop(&self) -> bool {
        self.deferred_stop.is_some()
    }
    /// Idle commits may contain less than the manual commit's 100ms minimum.
    /// Enforces the 300 s per-format byte cap defensively.
    pub fn drain_idle(&mut self, settings: &Settings) -> (String, Vec<u8>, u64, u64) {
        let end = self.timeline_ms + (self.pending.len() / settings.bytes_per_ms()) as u64;
        self.bytes.append(&mut self.pending);
        let max_bytes = settings.max_bytes();
        if self.bytes.len() > max_bytes {
            let excess = self.bytes.len() - max_bytes;
            let align = settings.bytes_per_ms();
            let drop_bytes = ((excess + align - 1) / align) * align;
            let drop_bytes = drop_bytes.min(self.bytes.len());
            self.bytes.drain(..drop_bytes);
        }
        let start = end.saturating_sub((self.bytes.len() / settings.bytes_per_ms()) as u64);
        self.timeline_ms = end;
        let item_id = self.speech.take().unwrap_or_else(|| id("item"));
        self.silence_ms = 0;
        (item_id, std::mem::take(&mut self.bytes), start, end)
    }
    pub fn clear(&mut self) {
        self.bytes.clear();
        self.pending.clear();
        self.speech = None;
        self.silence_ms = 0;
        self.deferred_stop = None;
    }
    pub fn commit(&mut self, settings: &Settings) -> Result<(String, Vec<u8>), GatewayError> {
        let len = self.bytes.len() + self.pending.len();
        if len < 100 * settings.bytes_per_ms() {
            return Err(invalid(
                "audio",
                "input_audio_buffer_commit_empty: at least 100ms of audio is required",
            ));
        }
        if len > settings.max_bytes() {
            return Err(audio_limit_error(&settings.format));
        }
        self.bytes.append(&mut self.pending);
        self.silence_ms = 0;
        Ok((
            self.speech.take().unwrap_or_else(|| id("item")),
            std::mem::take(&mut self.bytes),
        ))
    }
    pub fn append(
        &mut self,
        data: &str,
        settings: &Settings,
    ) -> Result<Vec<Activity>, GatewayError> {
        self.append_with_limit(data, settings, usize::MAX)
            .map(|(events, _)| events)
    }
    pub fn append_with_limit(
        &mut self,
        data: &str,
        settings: &Settings,
        max_stops: usize,
    ) -> Result<(Vec<Activity>, bool), GatewayError> {
        let bytes = decode(data, &settings.format)?;
        if self.len() + bytes.len() > settings.max_bytes() {
            // Preserve already-accumulated audio so the client can commit or clear.
            return Err(audio_limit_error(&settings.format));
        }
        if settings.vad.is_none() {
            self.bytes.extend(bytes);
            return Ok((vec![], false));
        }
        self.pending.extend(bytes);
        Ok(self.process_vad_frames(settings, max_stops))
    }
    pub fn drain_ready_vad(
        &mut self,
        settings: &Settings,
        max_stops: usize,
    ) -> (Vec<Activity>, bool) {
        self.process_vad_frames(settings, max_stops)
    }
    fn process_vad_frames(
        &mut self,
        settings: &Settings,
        max_stops: usize,
    ) -> (Vec<Activity>, bool) {
        let mut events = Vec::new();
        let mut stops_emitted = 0usize;
        // Emit any previously finalized stop captured at its original silence boundary
        // before consulting updated VAD settings or processing remaining frames.
        if let Some(stop) = self.deferred_stop.take() {
            if stops_emitted < max_stops {
                events.push(stop);
                stops_emitted += 1;
            } else {
                self.deferred_stop = Some(stop);
                return (events, true);
            }
        }
        let Some(vad) = &settings.vad else {
            return (events, false);
        };
        let min_silence = vad.silence_ms.max(10);
        let frame_bytes = settings.bytes_per_ms() * 10;
        let full = self.pending.len() / frame_bytes * frame_bytes;
        if full == 0 {
            return (events, false);
        }
        let frames: Vec<u8> = self.pending.drain(..full).collect();
        let threshold = rms_threshold(vad.threshold);
        for (frame_idx, frame) in frames.chunks_exact(frame_bytes).enumerate() {
            let energy = energy(frame, &settings.format);
            if energy >= threshold && energy > 0.0 {
                if self.speech.is_none() {
                    let item_id = id("item");
                    let prefix_ms = (self.bytes.len() / settings.bytes_per_ms()) as u64;
                    events.push(Activity::Started {
                        item_id: item_id.clone(),
                        start_ms: self.timeline_ms.saturating_sub(prefix_ms),
                    });
                    self.speech = Some(item_id);
                }
                self.silence_ms = 0;
            } else if self.speech.is_some() {
                self.silence_ms += 10;
            }
            self.bytes.extend_from_slice(frame);
            self.timeline_ms += 10;
            if self.speech.is_some() && self.silence_ms >= min_silence {
                let item_id = self.speech.take().unwrap();
                let stop = Activity::Stopped {
                    item_id,
                    end_ms: self.timeline_ms,
                    audio: std::mem::take(&mut self.bytes),
                };
                self.silence_ms = 0;
                if stops_emitted < max_stops {
                    events.push(stop);
                    stops_emitted += 1;
                } else {
                    // Capture the finalized stop at its original boundary and restore
                    // any unconsumed frames so later session.update changes cannot merge
                    // new speech into this utterance.
                    self.deferred_stop = Some(stop);
                    let consumed = (frame_idx + 1) * frame_bytes;
                    if consumed < frames.len() {
                        let mut tail = frames[consumed..].to_vec();
                        tail.extend_from_slice(&self.pending);
                        self.pending = tail;
                    }
                    return (events, true);
                }
            } else if self.speech.is_none() {
                let keep = vad.prefix_ms as usize * settings.bytes_per_ms();
                if self.bytes.len() > keep {
                    self.bytes.drain(..self.bytes.len() - keep);
                }
            }
        }
        (events, false)
    }
}

/// Decode one ITU-T G.711 μ-law byte to a signed 16-bit linear PCM sample.
#[inline]
pub(crate) fn decode_g711_ulaw_sample(b: u8) -> i16 {
    let u = !b;
    let magnitude = (((u & 15) as i32) << 3) + 132;
    let magnitude = (magnitude << ((u >> 4) & 7)) - 132;
    (if u & 128 != 0 { -magnitude } else { magnitude }) as i16
}

/// Decode one ITU-T G.711 A-law byte to a signed 16-bit linear PCM sample.
#[inline]
pub(crate) fn decode_g711_alaw_sample(b: u8) -> i16 {
    let a = b ^ 0x55;
    let exponent = (a >> 4) & 7;
    let mut magnitude = ((a & 15) as i32) << 4;
    magnitude += if exponent == 0 { 8 } else { 264 };
    if exponent > 1 {
        magnitude <<= exponent - 1;
    }
    (if a & 128 == 0 { -magnitude } else { magnitude }) as i16
}

fn energy(frame: &[u8], format: &str) -> f64 {
    let samples: Vec<i16> = if format == "pcm16" {
        frame
            .chunks_exact(2)
            .map(|b| i16::from_le_bytes([b[0], b[1]]))
            .collect()
    } else if format == "g711_ulaw" {
        frame.iter().copied().map(decode_g711_ulaw_sample).collect()
    } else {
        frame.iter().copied().map(decode_g711_alaw_sample).collect()
    };
    if samples.is_empty() {
        return 0.0;
    }
    (samples
        .iter()
        .map(|s| (*s as f64 / 32768.0).powi(2))
        .sum::<f64>()
        / samples.len() as f64)
        .sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_settings(format: &str, vad: Option<Vad>) -> Settings {
        Settings {
            format: format.into(),
            output_format: "pcm16".into(),
            voice: None,
            vad,
            transcription: false,
            transcription_config: None,
        }
    }

    fn sine_pcm16_dbfs(dbfs: f64, duration_ms: usize) -> Vec<u8> {
        let rms = 10f64.powf(dbfs / 20.0);
        let peak = (rms * std::f64::consts::SQRT_2 * 32768.0).min(32767.0);
        let n_samples = duration_ms * 24;
        let mut out = Vec::with_capacity(n_samples * 2);
        for i in 0..n_samples {
            let t = i as f64 / 24_000.0;
            let sample = (peak * (2.0 * std::f64::consts::PI * 440.0 * t).sin()).round() as i16;
            out.extend_from_slice(&sample.to_le_bytes());
        }
        out
    }

    #[test]
    fn fragmented_vad_and_g711() {
        for (format, speech, silence) in [
            ("pcm16", vec![0xff, 0x7f], vec![0, 0]),
            ("g711_ulaw", vec![0x80], vec![0xff]),
            ("g711_alaw", vec![0xaa], vec![0xd5]),
        ] {
            let settings = test_settings(
                format,
                Some(Vad {
                    threshold: 0.2,
                    prefix_ms: 20,
                    silence_ms: 30,
                    create_response: true,
                    interrupt_response: true,
                    idle_timeout_ms: None,
                }),
            );
            let mut buffer = Buffer::default();
            let mut events = vec![];
            let frames = [
                silence.repeat(settings.bytes_per_ms() * 20 / silence.len()),
                speech.repeat(settings.bytes_per_ms() * 100 / speech.len()),
                silence.repeat(settings.bytes_per_ms() * 30 / silence.len()),
            ]
            .concat();
            for chunk in frames.chunks(speech.len() * 3) {
                events.extend(buffer.append(&STANDARD.encode(chunk), &settings).unwrap());
            }
            assert!(matches!(&events[0], Activity::Started { start_ms: 0, .. }));
            assert!(matches!(&events[1], Activity::Stopped { end_ms: 150, .. }));
            assert_eq!(events.len(), 2);
        }
    }

    #[test]
    fn calibrated_rms_vad_detects_conversational_speech_and_ignores_silence() {
        let thr_half = rms_threshold(0.5);
        assert!(
            (thr_half - 0.015_848_931_9).abs() < 1e-6,
            "t=0.5 must map to -36 dBFS (0.01585 RMS), got {thr_half}"
        );
        let settings = test_settings(
            "pcm16",
            Some(Vad {
                threshold: 0.5,
                prefix_ms: 20,
                silence_ms: 40,
                create_response: true,
                interrupt_response: true,
                idle_timeout_ms: None,
            }),
        );
        // Silence & low room noise (<-45 dBFS) must NEVER trigger speech at default 0.5.
        for quiet_dbfs in [-60.0, -50.0, -45.0] {
            let mut buf = Buffer::default();
            let quiet = sine_pcm16_dbfs(quiet_dbfs, 200);
            let events = buf.append(&STANDARD.encode(&quiet), &settings).unwrap();
            assert!(
                events.is_empty(),
                "quiet floor {quiet_dbfs} dBFS must not trigger VAD at threshold=0.5"
            );
            assert!(!buf.speaking());
        }
        // Conversational speech (-34..-18 dBFS) MUST trigger Started and Stopped at default 0.5.
        for speech_dbfs in [-34.0, -26.0, -18.0] {
            let mut buf = Buffer::default();
            let clip = [
                sine_pcm16_dbfs(-50.0, 20),
                sine_pcm16_dbfs(speech_dbfs, 120),
                sine_pcm16_dbfs(-50.0, 60),
            ]
            .concat();
            let events = buf.append(&STANDARD.encode(&clip), &settings).unwrap();
            assert!(
                matches!(events.first(), Some(Activity::Started { .. })),
                "speech at {speech_dbfs} dBFS must trigger Started at threshold=0.5: {events:?}"
            );
            assert!(
                matches!(events.last(), Some(Activity::Stopped { .. })),
                "trailing silence after {speech_dbfs} dBFS speech must trigger Stopped: {events:?}"
            );
        }
    }

    #[test]
    fn calibrated_rms_vad_detects_real_speech_wav_if_present() {
        let path = std::path::Path::new(
            "/home/tj/Developer/cuteafd/peerswarm.state/caches/audio-eval/qwen_asr_en.wav",
        );
        if !path.exists() {
            return;
        }
        let wav = std::fs::read(path).expect("read qwen_asr_en.wav");
        // Parse RIFF/WAVE header minimally (handles 16-bit and 24-bit mono PCM).
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        let mut pos = 12;
        let mut sample_rate = 0u32;
        let mut bits_per_sample = 0u16;
        let mut channels = 0u16;
        let mut data: &[u8] = &[];
        while pos + 8 <= wav.len() {
            let chunk_id = &wav[pos..pos + 4];
            let chunk_len = u32::from_le_bytes(wav[pos + 4..pos + 8].try_into().unwrap()) as usize;
            let body = &wav[pos + 8..(pos + 8 + chunk_len).min(wav.len())];
            if chunk_id == b"fmt " && body.len() >= 16 {
                channels = u16::from_le_bytes(body[2..4].try_into().unwrap());
                sample_rate = u32::from_le_bytes(body[4..8].try_into().unwrap());
                bits_per_sample = u16::from_le_bytes(body[14..16].try_into().unwrap());
            } else if chunk_id == b"data" {
                data = body;
                break;
            }
            pos += 8 + chunk_len + (chunk_len % 2);
        }
        assert_eq!(channels, 1);
        assert!(sample_rate >= 16_000 && !data.is_empty());
        // Convert mono PCM to 24 kHz PCM16 (simple stride/linear decimation for VAD envelope check).
        let samples_f64: Vec<f64> = match bits_per_sample {
            16 => data
                .chunks_exact(2)
                .map(|b| i16::from_le_bytes([b[0], b[1]]) as f64 / 32768.0)
                .collect(),
            24 => data
                .chunks_exact(3)
                .map(|b| {
                    let mut v = (b[0] as i32) | ((b[1] as i32) << 8) | ((b[2] as i32) << 16);
                    if v & 0x80_0000 != 0 {
                        v -= 0x100_0000;
                    }
                    v as f64 / 8_388_608.0
                })
                .collect(),
            other => panic!("unexpected bit depth {other}"),
        };
        let out_len = (samples_f64.len() as u64 * 24_000 / sample_rate as u64) as usize;
        let mut pcm16 = Vec::with_capacity(out_len * 2);
        for i in 0..out_len {
            let src_idx = ((i as u64 * sample_rate as u64) / 24_000) as usize;
            let s = (samples_f64[src_idx.min(samples_f64.len() - 1)] * 32767.0)
                .clamp(-32768.0, 32767.0) as i16;
            pcm16.extend_from_slice(&s.to_le_bytes());
        }
        let settings = test_settings(
            "pcm16",
            Some(Vad {
                threshold: 0.5,
                prefix_ms: 300,
                silence_ms: 500,
                create_response: true,
                interrupt_response: true,
                idle_timeout_ms: None,
            }),
        );
        let mut buf = Buffer::default();
        let mut started = 0usize;
        // Append in 100 ms chunks as a real client would.
        for chunk in pcm16.chunks(48 * 100) {
            for ev in buf.append(&STANDARD.encode(chunk), &settings).unwrap() {
                if matches!(ev, Activity::Started { .. }) {
                    started += 1;
                }
            }
        }
        assert!(
            started > 0,
            "calibrated default threshold=0.5 must detect real speech in qwen_asr_en.wav"
        );
    }

    #[test]
    fn buffer_cap_enforces_300s_for_pcm16_and_g711_retaining_audio() {
        for (format, max_bytes) in [
            ("pcm16", MAX_PCM16_BYTES),
            ("g711_ulaw", MAX_G711_BYTES),
            ("g711_alaw", MAX_G711_BYTES),
        ] {
            let settings = test_settings(format, None);
            assert_eq!(settings.max_bytes(), max_bytes);

            // Fill to exact 300 s limit in chunks.
            let mut buf = Buffer::default();
            let chunk = vec![0x10u8; max_bytes / 2];
            buf.append(&STANDARD.encode(&chunk), &settings).unwrap();
            buf.append(&STANDARD.encode(&chunk), &settings).unwrap();
            assert_eq!(buf.len(), max_bytes);

            // Exceeding by even 1 sample (2 B for pcm16, 1 B for g711) fails with structured code
            // WITHOUT dropping already-accumulated audio.
            let extra = if format == "pcm16" {
                vec![0u8; 2]
            } else {
                vec![0u8; 1]
            };
            let err = buf
                .append(&STANDARD.encode(&extra), &settings)
                .unwrap_err();
            assert_eq!(err.code.as_deref(), Some(AUDIO_BUFFER_LIMIT_EXCEEDED));
            assert_eq!(
                buf.len(),
                max_bytes,
                "accumulated audio must be retained after limit error"
            );

            // Client can still commit the retained 300 s buffer cleanly.
            let (_id, committed) = buf.commit(&settings).unwrap();
            assert_eq!(committed.len(), max_bytes);
            assert!(buf.is_empty());

            // Or clear after hitting limit.
            buf.append(&STANDARD.encode(&chunk), &settings).unwrap();
            let over_chunk = vec![0x20u8; max_bytes / 2 + extra.len()];
            let err = buf
                .append(&STANDARD.encode(&over_chunk), &settings)
                .unwrap_err();
            assert_eq!(err.code.as_deref(), Some(AUDIO_BUFFER_LIMIT_EXCEEDED));
            assert_eq!(buf.len(), max_bytes / 2);
            buf.clear();
            assert!(buf.is_empty());

            // Single oversized decode (e.g. conversation.item.create) also fails with exact code.
            let oversized = vec![0u8; max_bytes + extra.len()];
            let err = decode(&STANDARD.encode(&oversized), format).unwrap_err();
            assert_eq!(err.code.as_deref(), Some(AUDIO_BUFFER_LIMIT_EXCEEDED));
        }
    }

    #[test]
    fn audio_chunk_stream_drop_hook_runs_when_dropped_before_first_poll() {
        use std::sync::{
            atomic::{AtomicBool, Ordering},
            Arc,
        };
        let (tx, rx) = tokio::sync::mpsc::channel(2);
        let dropped = Arc::new(AtomicBool::new(false));
        let dropped_c = dropped.clone();
        let stream = audio_chunk_stream_from_receiver(rx, move || {
            dropped_c.store(true, Ordering::SeqCst);
        });
        assert!(!dropped.load(Ordering::SeqCst));
        assert!(!tx.is_closed());
        // Drop without ever polling the stream!
        drop(stream);
        assert!(
            dropped.load(Ordering::SeqCst),
            "on_drop callback must fire even when AudioChunkStream is dropped before its first poll"
        );
        assert!(tx.is_closed());
    }
}
