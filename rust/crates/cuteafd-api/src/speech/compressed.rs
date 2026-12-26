//! Buffered HTTP encoders from the release image's FFmpeg. Keep the process
//! owned by the request future so disconnects and timeouts also close the pipes.
use super::*;
use std::{process::Stdio, time::Duration};
use tokio::{
    io::{self, AsyncRead, AsyncReadExt, AsyncWriteExt},
    process::Command,
    sync::Semaphore,
};

// Bound PCM buffers as well as child processes. Start the deadline before
// requesting synthesis so a stalled queue cannot monopolize these slots.
const SYNTHESIS_TIMEOUT: Duration = Duration::from_secs(600);
static SLOTS: Semaphore = Semaphore::const_new(4);
const MAX_BYTES: usize = 32 << 20;
const MAX_DIAGNOSTIC: usize = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Compression {
    Flac,
    Mp3,
    Opus,
    Aac,
}

impl Compression {
    pub const fn spec(self) -> (&'static str, &'static str) {
        match self {
            Self::Flac => ("flac", "audio/flac"),
            Self::Mp3 => ("mp3", "audio/mpeg"),
            Self::Opus => ("opus", "audio/ogg"),
            Self::Aac => ("aac", "audio/aac"),
        }
    }
}

pub(super) async fn synthesize(
    backend: &dyn SpeechBackend,
    request: ValidatedSpeechRequest,
    codec: Compression,
    speed: f64,
    usage: &mut StreamUsageGuard,
) -> Result<Vec<u8>, SpeechError> {
    let _permit = SLOTS
        .try_acquire()
        .map_err(|_| SpeechError::Unavailable("speech encoders busy".into()))?;
    let pcm = tokio::time::timeout(
        SYNTHESIS_TIMEOUT,
        collect_pcm(backend, request, speed, usage),
    )
    .await
    .map_err(|_| SpeechError::Unavailable("speech synthesis timed out".into()))??;
    tokio::time::timeout(Duration::from_secs(30), encode(codec, &pcm))
        .await
        .map_err(|_| SpeechError::Unavailable("speech encoding timed out".into()))?
        .map_err(|error| {
            tracing::warn!(?codec, %error, "speech encoder failed");
            SpeechError::Unavailable("speech encoding failed; check FFmpeg codec support".into())
        })
}

async fn encode(codec: Compression, samples: &[i16]) -> std::io::Result<Vec<u8>> {
    let (encoder, muxer) = match codec {
        Compression::Flac => ("flac", "flac"),
        Compression::Mp3 => ("libmp3lame", "mp3"),
        // Opus accepts native 24 kHz input. Ogg Opus uses a 48 kHz clock,
        // and ffprobe reports the decoded rate as 48000 (see roundtrip test).
        Compression::Opus => ("libopus", "opus"),
        Compression::Aac => ("aac", "adts"),
    };
    let mut child = Command::new("ffmpeg")
        .args([
            "-nostdin",
            "-v",
            "error",
            "-filter_threads",
            "1",
            "-f",
            "s16le",
            "-ar",
            "24000",
            "-ac",
            "1",
            "-i",
            "pipe:0",
            "-threads",
            "1",
            "-c:a",
            encoder,
            "-f",
            muxer,
            "pipe:1",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()?;
    let mut stdin = child.stdin.take().unwrap();
    let stdout = child.stdout.take().unwrap();
    let stderr = child.stderr.take().unwrap();
    // Drain concurrently to avoid deadlock on full OS pipe buffers.
    let write = async move {
        for chunk in samples.chunks(8192) {
            stdin.write_all(&encode_raw_pcm16_le(chunk)).await?;
        }
        Ok::<_, std::io::Error>(())
    };
    // A broken stdin often means FFmpeg has a diagnostic to report. Defer
    // that error until both readers finish, but abort on output overflow
    // immediately, dropping the kill-on-drop child even if stdin is blocked.
    let (written, bytes, diagnostic) = tokio::try_join!(
        async { Ok::<_, io::Error>(write.await) },
        read_audio(stdout, MAX_BYTES),
        drain_diagnostic(stderr)
    )?;
    if !diagnostic.is_empty() {
        tracing::debug!(?codec, stderr = ?String::from_utf8_lossy(&diagnostic), "speech encoder diagnostic");
    }
    written?;
    if !child.wait().await?.success() || bytes.is_empty() {
        return Err(std::io::Error::other("invalid encoder output"));
    }
    Ok(bytes)
}

async fn read_audio(mut stdout: impl AsyncRead + Unpin, limit: usize) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    (&mut stdout)
        .take(limit as u64)
        .read_to_end(&mut bytes)
        .await?;
    // Avoid growing a full response buffer just to check the next byte.
    if bytes.len() == limit && stdout.read(&mut [0]).await? != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "encoded speech exceeds output limit",
        ));
    }
    Ok(bytes)
}

async fn drain_diagnostic(mut stderr: impl AsyncRead + Unpin) -> io::Result<Vec<u8>> {
    let mut diagnostic = Vec::with_capacity(MAX_DIAGNOSTIC);
    (&mut stderr)
        .take(MAX_DIAGNOSTIC as u64)
        .read_to_end(&mut diagnostic)
        .await?;
    // Keep reading after the retained prefix so the child can always exit.
    io::copy(&mut stderr, &mut io::sink()).await?;
    Ok(diagnostic)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn verbose_encoder_drains_beyond_pipe_capacity_and_retains_only_prefix() {
        let (mut tx, rx) = io::duplex(1024);
        let writer = async move {
            tx.write_all(&[b'a'; MAX_DIAGNOSTIC]).await.unwrap();
            for _ in 0..256 {
                tx.write_all(&[b'b'; 8192]).await.unwrap();
            }
        };
        let (_, diagnostic) = tokio::time::timeout(Duration::from_secs(5), async {
            tokio::join!(writer, drain_diagnostic(rx))
        })
        .await
        .unwrap();
        assert_eq!(diagnostic.unwrap(), vec![b'a'; MAX_DIAGNOSTIC]);
    }

    #[tokio::test]
    async fn oversized_audio_fails_without_waiting_for_eof_or_other_pipes() {
        let (mut tx, rx) = io::duplex(32);
        tx.write_all(b"12345").await.unwrap();
        let (_stderr_tx, stderr_rx) = io::duplex(32);
        let error = tokio::time::timeout(Duration::from_secs(1), async {
            tokio::try_join!(read_audio(rx, 4), drain_diagnostic(stderr_rx))
        })
        .await
        .unwrap()
        .unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        assert_eq!(read_audio(&b"1234"[..], 4).await.unwrap(), b"1234");
    }

    async fn request(backend: Arc<dyn SpeechBackend>, format: &str) -> Response {
        request_at_speed(backend, format, 1.0).await
    }

    async fn request_at_speed(
        backend: Arc<dyn SpeechBackend>,
        format: &str,
        speed: f64,
    ) -> Response {
        let state = SpeechState {
            model_id: "tts".into(),
            backend,
            health: HealthWitness(Arc::new(|| None)),
        };
        let body =
            json!({"model":"tts", "input":"Hello.", "response_format":format, "speed":speed});
        handle_speech(
            State(state),
            HeaderMap::new(),
            None,
            Ok(body.to_string().into()),
        )
        .await
    }

    #[tokio::test]
    async fn tempo_changes_encoder_input_without_changing_usage() {
        struct Audio;
        impl SpeechBackend for Audio {
            fn synthesize(&self, _: ValidatedSpeechRequest) -> SpeechFuture {
                Box::pin(async {
                    Ok(SpeechOutput {
                        pcm_i16: (0..2400).collect(),
                        sample_rate: SPEECH_SAMPLE_RATE,
                        text_tokens: 3,
                        codec_frames: 2,
                        hit_max_frames: false,
                    })
                })
            }
        }
        let request = validate_speech_request(
            serde_json::from_value(json!({
                "model": "tts", "input": "Hello.", "response_format": "flac", "speed": 0.5
            }))
            .unwrap(),
        )
        .unwrap();
        let mut usage = StreamUsageGuard::new(None);
        let pcm = collect_pcm(&Audio, request, 0.5, &mut usage).await.unwrap();
        assert_eq!(pcm.len(), 4800);
        assert_eq!((usage.text_tokens, usage.codec_frames), (3, 2));
    }

    #[tokio::test(start_paused = true)]
    async fn disconnect_and_capacity_errors_release_slots_and_close_producers() {
        struct Pending(std::sync::Mutex<Option<SpeechChunkReceiver>>);
        impl SpeechBackend for Pending {
            fn synthesize(&self, _: ValidatedSpeechRequest) -> SpeechFuture {
                unreachable!()
            }
            fn synthesize_stream(&self, _: ValidatedSpeechRequest) -> SpeechStreamFuture {
                let rx = self.0.lock().unwrap().take().unwrap();
                Box::pin(async move { Ok(rx) })
            }
        }
        // Keep the producer open. Both buffered formats must reject on the
        // first excess chunk without waiting for EOF or starting an encoder.
        for format in ["wav", "flac"] {
            let (tx, rx) = tokio::sync::mpsc::channel(2);
            let backend = Arc::new(Pending(std::sync::Mutex::new(Some(rx))));
            for len in [MAX_BUFFERED_SAMPLES / 4, 1] {
                tx.try_send(Ok(SpeechChunk {
                    pcm_i16: vec![1; len],
                    sample_rate: SPEECH_SAMPLE_RATE,
                    text_tokens: 1,
                    codec_frames: 1,
                    hit_max_frames: false,
                }))
                .unwrap();
            }
            let response = tokio::time::timeout(
                Duration::from_secs(1),
                request_at_speed(backend, format, 0.25),
            )
            .await
            .unwrap();
            assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
            let body = axum::body::to_bytes(response.into_body(), 4096)
                .await
                .unwrap();
            let error: Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(error["error"]["code"], "sidecar_unavailable");
            assert_ne!(error["error"]["param"], "speed");
            assert!(tx.is_closed());
        }

        let (tx, rx) = tokio::sync::mpsc::channel(1);
        let backend = Arc::new(Pending(std::sync::Mutex::new(Some(rx))));
        let mut pending = Box::pin(request(backend.clone(), "flac"));
        assert!(futures::poll!(&mut pending).is_pending());
        let _remaining = SLOTS.try_acquire_many(3).unwrap();
        assert_eq!(
            request(backend, "aac").await.status(),
            StatusCode::SERVICE_UNAVAILABLE
        );
        drop(pending);
        assert!(tx.is_closed());
        assert!(SLOTS.try_acquire().is_ok());

        // Both queue admission and draining a stalled producer share the deadline.
        struct Queued;
        impl SpeechBackend for Queued {
            fn synthesize(&self, _: ValidatedSpeechRequest) -> SpeechFuture {
                Box::pin(std::future::pending())
            }
        }
        let (tx, rx) = tokio::sync::mpsc::channel(1);
        let stalled = Arc::new(Pending(std::sync::Mutex::new(Some(rx))));
        for backend in [stalled as Arc<dyn SpeechBackend>, Arc::new(Queued)] {
            let start = tokio::time::Instant::now();
            assert_eq!(
                request(backend, "flac").await.status(),
                StatusCode::SERVICE_UNAVAILABLE
            );
            assert!(start.elapsed() >= SYNTHESIS_TIMEOUT);
            assert!(SLOTS.try_acquire().is_ok());
        }
        assert!(tx.is_closed());
    }

    #[tokio::test]
    #[ignore = "set TTS_TEST_WAV to a Qwen3-TTS PCM16 WAV and provide release FFmpeg and ffprobe"]
    async fn compressed_speech_roundtrip() {
        struct Recording(Vec<i16>);
        impl SpeechBackend for Recording {
            fn synthesize(&self, _: ValidatedSpeechRequest) -> SpeechFuture {
                let pcm_i16 = self.0.clone();
                Box::pin(async move {
                    Ok(SpeechOutput {
                        pcm_i16,
                        sample_rate: SPEECH_SAMPLE_RATE,
                        text_tokens: 1,
                        codec_frames: 1,
                        hit_max_frames: false,
                    })
                })
            }
        }
        let wav = std::fs::read(std::env::var_os("TTS_TEST_WAV").unwrap()).unwrap();
        let samples: Vec<_> = wav[44..]
            .chunks_exact(2)
            .map(|p| i16::from_le_bytes([p[0], p[1]]))
            .collect();
        assert_eq!(encode_wav_pcm16_mono(&samples, SPEECH_SAMPLE_RATE), wav);
        let backend = Arc::new(Recording(samples));
        for (fmt, mime, hz) in [
            ("flac", "audio/flac", 24000),
            ("mp3", "audio/mpeg", 24000),
            ("opus", "audio/ogg", 48000),
            ("aac", "audio/aac", 24000),
        ] {
            let response = request(backend.clone(), fmt).await;
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(response.headers()[header::CONTENT_TYPE], mime);
            assert_eq!(response.headers()[header::CACHE_CONTROL], "no-store");
            let bytes = axum::body::to_bytes(response.into_body(), MAX_BYTES)
                .await
                .unwrap();
            let file = tempfile::NamedTempFile::new().unwrap();
            std::fs::write(file.path(), &bytes).unwrap();
            let probe = Command::new("ffprobe")
                .args([
                    "-v",
                    "error",
                    "-show_entries",
                    "stream=sample_rate,channels,codec_name",
                    "-of",
                    "json",
                ])
                .arg(file.path())
                .output()
                .await
                .unwrap();
            let info: Value = serde_json::from_slice(&probe.stdout).unwrap();
            let stream = &info["streams"][0];
            assert_eq!(stream["sample_rate"], hz.to_string());
            assert_eq!(stream["codec_name"], fmt);
            assert_eq!(stream["channels"], 1);
            let decoded = Command::new("ffmpeg")
                .args(["-v", "error", "-i"])
                .arg(file.path())
                .args(["-f", "s16le", "pipe:1"])
                .output()
                .await
                .unwrap();
            assert!(decoded.status.success());
            assert!(decoded.stdout.len().abs_diff((wav.len() - 44) * hz / 24000) < 4096);
            if fmt == "flac" {
                assert_eq!(decoded.stdout, &wav[44..]);
            }
            eprintln!(
                "{fmt}: {} bytes, {} decoded samples at {hz} Hz",
                bytes.len(),
                decoded.stdout.len() / 2
            );
        }
    }
}
