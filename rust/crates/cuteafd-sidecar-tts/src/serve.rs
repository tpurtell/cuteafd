//! In-process Qwen3-TTS-12Hz-0.6B-CustomVoice sidecar runtime, incremental PCM
//! producer, HTTP `/v1/audio/speech` backend, and `/v1/realtime` `Synthesizer`
//! (`#1293` PR 1 + PR 2).
//!
//! - Boots BEFORE the primary engine loads so both engines share one CUDA context
//!   and primary admission sees Qwen3-TTS's exact resident VRAM footprint.
//! - Serializes synthesis on one dedicated worker OS thread scoped with
//!   `scope_engine_health`, `console::scope_sidecar`, and
//!   `memory_ledger::owner("sidecar/qwen3-tts")`.
//! - Drives BOTH `POST /v1/audio/speech` (`response_format=pcm` chunked streaming
//!   and buffered `response_format=wav`) AND `/v1/realtime` [`Synthesizer`] from
//!   one shared incremental PCM producer with bounded backpressure and strict
//!   cancellation / generation isolation.
//! - Publishes exact runtime-derived `SidecarOwnerAccounting` (`other_bytes == 0`)
//!   via `record_sidecar_owners` and ties owner retirement strictly to worker
//!   quiesce + join (preserving GPU fault quarantine via `ManuallyDrop`).
//! - Isolates device faults via `EngineHealth` (`503 sidecar_unavailable` on
//!   `/v1/audio/speech` and `sidecar_unavailable` on `/v1/realtime`, primary
//!   `/health` untouched).

use std::{
    collections::VecDeque,
    future::Future,
    mem::ManuallyDrop,
    path::PathBuf,
    pin::Pin,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Condvar, Mutex,
    },
    time::Duration,
};

use anyhow::{ensure, Context, Result};
use cuteafd_api::{
    gateway::{
        audio_chunk_stream_from_receiver, AudioChunk, AudioChunkStream, ErrorKind, GatewayError,
        SynthesisRequest, Synthesizer,
    },
    sidecar::SidecarEntry,
    speech::{
        SpeechBackend, SpeechChunk, SpeechChunkReceiver, SpeechEncoder, SpeechError, SpeechFuture,
        SpeechOutput, SpeechStreamFuture, ValidatedSpeechRequest, G711, SPEECH_SAMPLE_RATE,
    },
};
use cuteafd_daemon_shared::shared::{
    api::{scope_engine_health, EngineHealth, SidecarArgs},
    console::{self, EngineTotals},
    gpu_turn::{acquire_sidecar_turn, GpuTurn},
    memory_report::reconcile::{
        record_sidecar_owners, sidecar_owners_snapshot, SidecarMemoryTelemetryGuard,
        SidecarOwnerAccounting,
    },
};
use cuteafd_ffi::tts::{required_cpu, NativeTts, TtsError, TtsLedger, TtsSamplingParams};
use serde_json::json;
use tokio::sync::{mpsc, oneshot, watch, OwnedSemaphorePermit, Semaphore};

use crate::{
    config::{Qwen3TtsConfig, ResolvedVoiceLanguage},
    splitter::{
        piece_max_frames, split_sentences, split_text_into_pieces, StreamingSentenceSplitter,
        MAX_PIECE_CHARS,
    },
    tokenizer::{NonStreamingPrompt, Qwen3TtsTokenizer},
    weights::{build_weight_plan, pack_weights_into_slice, upload_weights},
};

const QUEUE_CAPACITY: usize = 64;
pub(crate) const HTTP_STREAM_CHUNK_CAP: usize = 16;
pub(crate) const REALTIME_SENTENCE_QUEUE_CAP: usize = 4;
const REALTIME_PIECE_CHUNK_CAP: usize = 8;
pub(crate) const REALTIME_AUDIO_OUT_CAP: usize = 8;
/// Bounded lookahead window before flushing a trailing ASCII-alphanumeric
/// period (`"First sentence."`) during a realtime generation pause while
/// preserving back-to-back hostname/decimal deltas (`"api."` + `"example.com"`).
pub(crate) const REALTIME_TRAILING_PERIOD_IDLE_FLUSH: Duration = Duration::from_millis(150);

/// Exact `SidecarOwnerAccounting` for the static in-process Qwen3-TTS sidecar
/// (`other_bytes == 0`, `graphs_bytes == 0` in eager PR 1), recording pre-primary
/// resident bytes so `reconcile` transfers them out of `"sampled baseline"` into
/// explicit named sidecar owners instead of double-counting (Audit #4774 #4).
pub fn tts_sidecar_owner_accounting(
    live_ledger: &cuteafd_ffi::tts::TtsLedger,
    device: i32,
    max_talker_positions: u32,
) -> SidecarOwnerAccounting {
    let pre_primary_baseline_bytes = live_ledger
        .weights_bytes
        .saturating_add(live_ledger.kv_bytes)
        .saturating_add(live_ledger.workspace_bytes);
    SidecarOwnerAccounting {
        sidecar: "qwen3-tts".into(),
        device,
        weights_bytes: live_ledger.weights_bytes,
        kv_bytes: live_ledger.kv_bytes,
        workspace_bytes: live_ledger.workspace_bytes,
        graphs_bytes: live_ledger.graphs_bytes,
        graphs_resident_bytes: Some((0, 0)),
        graph_namespace: None,
        other_bytes: live_ledger.other_bytes,
        pool_tokens: u64::from(max_talker_positions),
        served_context: max_talker_positions as usize,
        pre_primary_baseline_bytes,
        pre_primary_cublas_initialized: true,
        ..Default::default()
    }
}

#[derive(Clone)]
pub struct InProcessTtsSidecarSpec {
    pub snapshot: PathBuf,
    pub model_id: String,
    pub aliases: Vec<String>,
    pub device: i32,
    pub launcher_owner_bytes: Option<serde_json::Value>,
    pub default_voice: String,
    pub native_lib: PathBuf,
    pub gpu_turn: Option<Arc<GpuTurn>>,
}

impl std::fmt::Debug for InProcessTtsSidecarSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InProcessTtsSidecarSpec")
            .field("snapshot", &self.snapshot)
            .field("model_id", &self.model_id)
            .field("aliases", &self.aliases)
            .field("device", &self.device)
            .field("default_voice", &self.default_voice)
            .field("native_lib", &self.native_lib)
            .field("gpu_turn", &self.gpu_turn.is_some())
            .finish()
    }
}

impl InProcessTtsSidecarSpec {
    pub fn from_args(
        args: &SidecarArgs,
        native_lib: PathBuf,
        default_device: i32,
    ) -> Result<Self> {
        let snapshot = args
            .tts_snapshot
            .clone()
            .context("--sidecar-tts-snapshot is required to start the TTS sidecar")?;
        let model_id = args.resolved_tts_model_id();
        let aliases = args.resolved_tts_aliases(&model_id)?;
        Ok(Self {
            snapshot,
            model_id,
            aliases,
            launcher_owner_bytes: args.tts_owner_bytes.as_deref()
                .map(serde_json::from_str).transpose().context("invalid TTS admission JSON")?,
            device: args.tts_device.unwrap_or(default_device),
            default_voice: args.tts_default_voice.clone(),
            native_lib,
            gpu_turn: None,
        })
    }

    pub fn with_gpu_turn(mut self, gpu_turn: Option<Arc<GpuTurn>>) -> Self {
        self.gpu_turn = gpu_turn;
        self
    }
}

trait TtsPieceEngine: 'static {
    fn max_prefill_tokens(&self) -> usize;
    fn max_talker_positions(&self) -> usize;
    fn synthesize_piece(
        &mut self,
        prompt: &NonStreamingPrompt,
        config: &Qwen3TtsConfig,
        sampling: &TtsSamplingParams,
        checkpoint: &mut dyn FnMut(&[i16]) -> bool,
    ) -> Result<(Vec<i16>, u32, bool), TtsError>;
}

impl TtsPieceEngine for NativeTts {
    fn max_prefill_tokens(&self) -> usize {
        self.max_prefill_tokens() as usize
    }

    fn max_talker_positions(&self) -> usize {
        self.max_talker_positions() as usize
    }

    fn synthesize_piece(
        &mut self,
        prompt: &NonStreamingPrompt,
        config: &Qwen3TtsConfig,
        sampling: &TtsSamplingParams,
        checkpoint: &mut dyn FnMut(&[i16]) -> bool,
    ) -> Result<(Vec<i16>, u32, bool), TtsError> {
        let r = &config.root;
        let tc = &r.talker_config;
        NativeTts::synthesize_piece(
            self,
            prompt.role_ids,
            &prompt.meta_codec_ids,
            &prompt.text_ids,
            r.tts_bos_token_id,
            r.tts_eos_token_id,
            r.tts_pad_token_id,
            tc.codec_pad_id,
            tc.codec_bos_id,
            tc.codec_eos_token_id,
            sampling,
            checkpoint,
        )
    }
}

struct TtsPieceTask {
    prompts: Vec<NonStreamingPrompt>,
    speaker: String,
    language_name: String,
    base_seed: u64,
    piece_index_offset: usize,
    cancelled: Arc<AtomicBool>,
    chunk_tx: mpsc::Sender<Result<SpeechChunk, SpeechError>>,
    count_utterance_on_complete: bool,
    _permit: OwnedSemaphorePermit,
}

impl Drop for TtsPieceTask {
    fn drop(&mut self) {
        if std::thread::panicking() {
            let _ = self.chunk_tx.try_send(Err(SpeechError::Unavailable(
                "qwen3-tts sidecar worker panicked".into(),
            )));
        }
    }
}

struct QueueState {
    items: VecDeque<TtsPieceTask>,
    closed: bool,
}

/// Bounded FIFO queue with explicit shutdown quiescing that wakes the worker
/// immediately even when external router/synthesizer clones still exist.
struct TtsWorkQueue {
    state: Mutex<QueueState>,
    cv: Condvar,
    permits: Arc<Semaphore>,
    shutting_down: AtomicBool,
}

impl TtsWorkQueue {
    fn new(capacity: usize) -> Self {
        Self {
            state: Mutex::new(QueueState {
                items: VecDeque::with_capacity(capacity),
                closed: false,
            }),
            cv: Condvar::new(),
            permits: Arc::new(Semaphore::new(capacity)),
            shutting_down: AtomicBool::new(false),
        }
    }

    fn is_shutting_down(&self) -> bool {
        self.shutting_down.load(Ordering::Acquire)
    }

    async fn acquire_permit(&self) -> Result<OwnedSemaphorePermit, SpeechError> {
        if self.is_shutting_down() {
            return Err(SpeechError::Unavailable(
                "qwen3-tts sidecar shutting down".into(),
            ));
        }
        self.permits
            .clone()
            .acquire_owned()
            .await
            .map_err(|_| SpeechError::Unavailable("qwen3-tts sidecar shutting down".into()))
    }

    fn push(&self, task: TtsPieceTask) -> Result<(), SpeechError> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if guard.closed || self.shutting_down.load(Ordering::Acquire) {
            return Err(SpeechError::Unavailable(
                "qwen3-tts sidecar shutting down".into(),
            ));
        }
        guard.items.push_back(task);
        self.cv.notify_one();
        Ok(())
    }

    fn pop_blocking(&self) -> Option<TtsPieceTask> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if guard.closed {
                return None;
            }
            if let Some(item) = guard.items.pop_front() {
                return Some(item);
            }
            guard = self.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Quiesce all future submissions, cancel and drain queued tasks, and wake
    /// the worker thread immediately regardless of lingering client clones.
    fn close_and_drain(&self) {
        self.close_and_drain_with_reason("qwen3-tts sidecar shutting down");
    }

    fn close_and_drain_with_reason(&self, reason: &str) {
        self.shutting_down.store(true, Ordering::Release);
        self.permits.close();
        let drained: Vec<TtsPieceTask> = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.closed = true;
            guard.items.drain(..).collect()
        };
        self.cv.notify_all();
        for task in drained {
            task.cancelled.store(true, Ordering::Release);
            let _ = task
                .chunk_tx
                .try_send(Err(SpeechError::Unavailable(reason.to_owned())));
        }
    }
}

/// Unified client backing BOTH `POST /v1/audio/speech` (`SpeechBackend`:
/// buffered `wav` + chunked streaming `pcm`) AND `/v1/realtime` [`Synthesizer`].
struct TtsEngineInner {
    queue: Arc<TtsWorkQueue>,
    config: Arc<Qwen3TtsConfig>,
    tokenizer: Arc<Qwen3TtsTokenizer>,
    default_voice: String,
    max_prefill_tokens: usize,
    max_talker_positions: usize,
    health: EngineHealth,
    utterances_total: Arc<AtomicU64>,
    next_seed: AtomicU64,
}

#[derive(Clone)]
struct TtsEngineClient(Arc<TtsEngineInner>);

impl TtsEngineClient {
    fn next_seed(&self) -> u64 {
        self.0.next_seed.fetch_add(1, Ordering::Relaxed)
    }

    fn prepare_http_pieces(
        &self,
        request: &ValidatedSpeechRequest,
        streaming_sentences: bool,
    ) -> Result<(ResolvedVoiceLanguage, Vec<NonStreamingPrompt>), SpeechError> {
        let resolved = self
            .0
            .config
            .resolve_voice_and_language(
                request.voice.as_deref(),
                request.language.as_deref(),
                &self.0.default_voice,
            )
            .map_err(|err| {
                let msg = format!("{err:#}");
                let param = if msg.contains("language") {
                    "language"
                } else {
                    "voice"
                };
                SpeechError::BadRequest {
                    param,
                    message: msg,
                }
            })?;

        let raw_pieces = if streaming_sentences {
            split_sentences(&request.input, MAX_PIECE_CHARS)
        } else {
            split_text_into_pieces(&request.input, MAX_PIECE_CHARS)
        };
        if raw_pieces.is_empty() {
            return Err(SpeechError::BadRequest {
                param: "input",
                message: "input produced zero synthesizable text pieces".into(),
            });
        }

        let prompts = build_fitting_prompts(
            &raw_pieces,
            &resolved,
            &self.0.config,
            &self.0.tokenizer,
            self.0.max_prefill_tokens,
            self.0.max_talker_positions,
        )?;
        Ok((resolved, prompts))
    }

    #[allow(clippy::too_many_arguments)]
    async fn enqueue_prompts(
        &self,
        prompts: Vec<NonStreamingPrompt>,
        resolved: &ResolvedVoiceLanguage,
        base_seed: u64,
        piece_index_offset: usize,
        cancelled: Arc<AtomicBool>,
        count_utterance_on_complete: bool,
        channel_cap: usize,
    ) -> Result<SpeechChunkReceiver, SpeechError> {
        if let Some(reason) = self.0.health.reason() {
            return Err(SpeechError::Unavailable(reason));
        }
        if self.0.queue.is_shutting_down() {
            return Err(SpeechError::Unavailable(
                "qwen3-tts sidecar shutting down".into(),
            ));
        }
        let permit = self.0.queue.acquire_permit().await?;
        if cancelled.load(Ordering::Acquire) {
            return Err(SpeechError::Unavailable(
                "speech request cancelled by client".into(),
            ));
        }
        if let Some(reason) = self.0.health.reason() {
            return Err(SpeechError::Unavailable(reason));
        }
        // Reserve 1 extra slot strictly for terminal error/panic delivery so a
        // full PCM data buffer can never drop an error and mimic clean EOF.
        let (chunk_tx, chunk_rx) = mpsc::channel(channel_cap.max(1).saturating_add(1));
        self.0.queue.push(TtsPieceTask {
            prompts,
            speaker: resolved.speaker.clone(),
            language_name: resolved.language_name.clone(),
            base_seed,
            piece_index_offset,
            cancelled,
            chunk_tx,
            count_utterance_on_complete,
            _permit: permit,
        })?;
        Ok(chunk_rx)
    }
}

impl SpeechBackend for TtsEngineClient {
    fn synthesize(&self, request: ValidatedSpeechRequest) -> SpeechFuture {
        let client = self.clone();
        let seed = self.next_seed();
        Box::pin(async move {
            if let Some(reason) = client.0.health.reason() {
                return Err(SpeechError::Unavailable(reason));
            }
            if client.0.queue.is_shutting_down() {
                return Err(SpeechError::Unavailable(
                    "qwen3-tts sidecar shutting down".into(),
                ));
            }
            let (resolved, prompts) = client.prepare_http_pieces(&request, false)?;
            let cancelled = Arc::new(AtomicBool::new(false));
            let mut rx = client
                .enqueue_prompts(
                    prompts,
                    &resolved,
                    seed,
                    0,
                    cancelled,
                    true,
                    HTTP_STREAM_CHUNK_CAP,
                )
                .await?;

            let mut all_pcm: Vec<i16> = Vec::new();
            let mut total_text_tokens = 0u64;
            let mut total_codec_frames = 0u64;
            let mut any_hit_max = false;
            let mut sample_rate = SPEECH_SAMPLE_RATE;

            while let Some(item) = rx.recv().await {
                let chunk = item?;
                sample_rate = chunk.sample_rate;
                total_text_tokens = total_text_tokens.saturating_add(chunk.text_tokens);
                total_codec_frames = total_codec_frames.saturating_add(chunk.codec_frames);
                any_hit_max |= chunk.hit_max_frames;
                all_pcm.extend_from_slice(&chunk.pcm_i16);
            }

            if total_codec_frames == 0 {
                if let Some(reason) = client.0.health.reason() {
                    return Err(SpeechError::Unavailable(reason));
                }
                if client.0.queue.is_shutting_down() {
                    return Err(SpeechError::Unavailable(
                        "qwen3-tts sidecar shutting down".into(),
                    ));
                }
            }

            Ok(SpeechOutput {
                pcm_i16: all_pcm,
                sample_rate,
                text_tokens: total_text_tokens,
                codec_frames: total_codec_frames,
                hit_max_frames: any_hit_max,
            })
        })
    }

    fn synthesize_stream(&self, request: ValidatedSpeechRequest) -> SpeechStreamFuture {
        let client = self.clone();
        let seed = self.next_seed();
        Box::pin(async move {
            if let Some(reason) = client.0.health.reason() {
                return Err(SpeechError::Unavailable(reason));
            }
            if client.0.queue.is_shutting_down() {
                return Err(SpeechError::Unavailable(
                    "qwen3-tts sidecar shutting down".into(),
                ));
            }
            let sentences = request.response_format != cuteafd_api::speech::SpeechFormat::Wav;
            let (resolved, prompts) = client.prepare_http_pieces(&request, sentences)?;
            let cancelled = Arc::new(AtomicBool::new(false));
            client
                .enqueue_prompts(
                    prompts,
                    &resolved,
                    seed,
                    0,
                    cancelled,
                    true,
                    HTTP_STREAM_CHUNK_CAP,
                )
                .await
        })
    }
}

pub(crate) fn speech_error_to_gateway(err: SpeechError) -> GatewayError {
    match err {
        SpeechError::BadRequest { param, message } => {
            GatewayError::invalid(message).with_param(param)
        }
        SpeechError::Unavailable(reason) => {
            GatewayError::new(ErrorKind::Overloaded, reason).with_code("sidecar_unavailable")
        }
        SpeechError::Busy(reason) => {
            GatewayError::new(ErrorKind::Overloaded, reason).with_code("sidecar_busy")
        }
        SpeechError::Evicted(reason) => {
            GatewayError::new(ErrorKind::Overloaded, reason).with_code("evicted_for_primary_kv")
        }
        SpeechError::Internal(msg) => GatewayError::upstream(msg),
    }
}

pub(crate) async fn wait_watch_true(rx: &mut watch::Receiver<bool>) {
    if *rx.borrow() {
        return;
    }
    while rx.changed().await.is_ok() {
        if *rx.borrow() {
            return;
        }
    }
    // Sender dropped without flipping true; stay pending so normal EOF wins.
    std::future::pending::<()>().await;
}

impl Synthesizer for TtsEngineClient {
    fn synthesize_stream(
        &self,
        req: SynthesisRequest,
        mut text_rx: mpsc::Receiver<String>,
        cancel: watch::Receiver<bool>,
    ) -> Pin<Box<dyn Future<Output = Result<AudioChunkStream, GatewayError>> + Send + 'static>>
    {
        let client = self.clone();
        let base_seed = self.next_seed();

        Box::pin(async move {
            if let Some(reason) = client.0.health.reason() {
                return Err(GatewayError::new(ErrorKind::Overloaded, reason)
                    .with_code("sidecar_unavailable"));
            }
            if client.0.queue.is_shutting_down() {
                return Err(GatewayError::new(
                    ErrorKind::Overloaded,
                    "qwen3-tts sidecar shutting down",
                )
                .with_code("sidecar_unavailable"));
            }
            let law = match req.format.to_ascii_lowercase().as_str() {
                "pcm16" => None,
                "g711_ulaw" => Some(G711::Ulaw),
                "g711_alaw" => Some(G711::Alaw),
                _ => {
                    return Err(GatewayError::unsupported(format!(
                        "Qwen3-TTS supports pcm16, g711_ulaw or g711_alaw (got '{}')",
                        req.format
                    ))
                    .with_param("output_audio_format"))
                }
            };
            let resolved = client
                .0
                .config
                .resolve_voice_and_language(
                    req.voice.as_deref(),
                    req.language.as_deref(),
                    &client.0.default_voice,
                )
                .map_err(|err| {
                    let msg = format!("{err:#}");
                    let param = if msg.contains("language") {
                        "language"
                    } else {
                        "voice"
                    };
                    GatewayError::invalid(msg).with_param(param)
                })?;

            let cancelled = Arc::new(AtomicBool::new(*cancel.borrow()));
            let (audio_tx, audio_rx) =
                mpsc::channel::<Result<AudioChunk, GatewayError>>(REALTIME_AUDIO_OUT_CAP);

            if cancelled.load(Ordering::Acquire) {
                drop(audio_tx);
                return Ok(audio_chunk_stream_from_receiver(audio_rx, || {}));
            }

            let (sentence_tx, mut sentence_rx) =
                mpsc::channel::<String>(REALTIME_SENTENCE_QUEUE_CAP);

            // Stage 1: incrementally drain LLM text deltas into complete
            // sentences/clauses with bounded backpressure and bounded lookahead
            // idle flush for period-terminated sentences during pauses.
            let mut split_cancel = cancel.clone();
            let split_cancelled = cancelled.clone();
            tokio::spawn(async move {
                let mut splitter = StreamingSentenceSplitter::new(MAX_PIECE_CHARS);
                let mut pending_period_deadline: Option<tokio::time::Instant> = None;
                enum SplitEvent {
                    Cancel,
                    Closed,
                    Delta(Option<String>),
                    IdleFlush,
                }
                loop {
                    if split_cancelled.load(Ordering::Acquire) || *split_cancel.borrow() {
                        split_cancelled.store(true, Ordering::Release);
                        return;
                    }
                    let event = tokio::select! {
                        biased;
                        _ = wait_watch_true(&mut split_cancel) => SplitEvent::Cancel,
                        _ = sentence_tx.closed() => SplitEvent::Closed,
                        delta = text_rx.recv() => SplitEvent::Delta(delta),
                        _ = async {
                            if let Some(deadline) = pending_period_deadline {
                                tokio::time::sleep_until(deadline).await;
                            } else {
                                std::future::pending::<()>().await;
                            }
                        } => SplitEvent::IdleFlush,
                    };
                    match event {
                        SplitEvent::Cancel => {
                            split_cancelled.store(true, Ordering::Release);
                            return;
                        }
                        SplitEvent::Closed => return,
                        SplitEvent::IdleFlush => {
                            pending_period_deadline = None;
                            for piece in splitter.flush_pending_period() {
                                let sent = tokio::select! {
                                    biased;
                                    _ = wait_watch_true(&mut split_cancel) => {
                                        split_cancelled.store(true, Ordering::Release);
                                        return;
                                    }
                                    res = sentence_tx.send(piece) => res.is_ok(),
                                };
                                if !sent {
                                    return;
                                }
                            }
                        }
                        SplitEvent::Delta(Some(delta)) => {
                            if !delta.is_empty() {
                                for piece in splitter.push(&delta) {
                                    let sent = tokio::select! {
                                        biased;
                                        _ = wait_watch_true(&mut split_cancel) => {
                                            split_cancelled.store(true, Ordering::Release);
                                            return;
                                        }
                                        res = sentence_tx.send(piece) => res.is_ok(),
                                    };
                                    if !sent {
                                        return;
                                    }
                                }
                                pending_period_deadline = splitter.has_pending_period().then(|| {
                                    tokio::time::Instant::now()
                                        + REALTIME_TRAILING_PERIOD_IDLE_FLUSH
                                });
                            }
                        }
                        SplitEvent::Delta(None) => {
                            for piece in splitter.finish() {
                                let sent = tokio::select! {
                                    biased;
                                    _ = wait_watch_true(&mut split_cancel) => {
                                        split_cancelled.store(true, Ordering::Release);
                                        return;
                                    }
                                    res = sentence_tx.send(piece) => res.is_ok(),
                                };
                                if !sent {
                                    return;
                                }
                            }
                            return;
                        }
                    }
                }
            });

            // Stage 2: feed each ready sentence into the shared TTS worker
            // incremental PCM producer and emit generation-tagged AudioChunks.
            let mut prod_cancel = cancel;
            let prod_cancelled = cancelled.clone();
            let generation_id = req.generation_id;
            tokio::spawn(async move {
                let mut seq = 0u64;
                let mut encoder = SpeechEncoder::new(law);
                let mut elapsed_bytes = 0u64;
                let bytes_per_second = if law.is_some() {
                    u64::from(SPEECH_SAMPLE_RATE / 3) // 3:1 decimation, one byte per sample
                } else {
                    u64::from(SPEECH_SAMPLE_RATE) * std::mem::size_of::<i16>() as u64
                };
                let millis = |bytes: u64| bytes * 1000 / bytes_per_second;
                let mut packet = |bytes: Vec<u8>| {
                    let start = millis(elapsed_bytes);
                    elapsed_bytes += bytes.len() as u64;
                    let duration_ms = (millis(elapsed_bytes) - start) as u32;
                    let chunk = AudioChunk {
                        generation_id,
                        seq,
                        bytes,
                        duration_ms,
                    };
                    seq += 1;
                    chunk
                };
                let mut piece_offset = 0usize;
                let mut synthesized_any = false;
                let mut had_error = false;

                loop {
                    if prod_cancelled.load(Ordering::Acquire) || *prod_cancel.borrow() {
                        prod_cancelled.store(true, Ordering::Release);
                        return;
                    }
                    let next_sentence = tokio::select! {
                        biased;
                        _ = wait_watch_true(&mut prod_cancel) => {
                            prod_cancelled.store(true, Ordering::Release);
                            return;
                        }
                        _ = audio_tx.closed() => {
                            prod_cancelled.store(true, Ordering::Release);
                            return;
                        }
                        sentence = sentence_rx.recv() => sentence,
                    };
                    let Some(sentence) = next_sentence else {
                        break;
                    };

                    let prompts = match build_fitting_prompts(
                        &[sentence],
                        &resolved,
                        &client.0.config,
                        &client.0.tokenizer,
                        client.0.max_prefill_tokens,
                        client.0.max_talker_positions,
                    ) {
                        Ok(prompts) => prompts,
                        Err(err) => {
                            had_error = true;
                            tokio::select! {
                                biased;
                                _ = wait_watch_true(&mut prod_cancel) => return,
                                _ = audio_tx.send(Err(speech_error_to_gateway(err))) => {}
                            }
                            break;
                        }
                    };
                    let prompt_count = prompts.len();

                    let enqueue_res = tokio::select! {
                        biased;
                        _ = wait_watch_true(&mut prod_cancel) => {
                            prod_cancelled.store(true, Ordering::Release);
                            return;
                        }
                        _ = audio_tx.closed() => {
                            prod_cancelled.store(true, Ordering::Release);
                            return;
                        }
                        res = client.enqueue_prompts(
                            prompts,
                            &resolved,
                            base_seed,
                            piece_offset,
                            prod_cancelled.clone(),
                            false,
                            REALTIME_PIECE_CHUNK_CAP,
                        ) => res,
                    };
                    piece_offset = piece_offset.saturating_add(prompt_count);

                    let mut chunk_rx = match enqueue_res {
                        Ok(rx) => rx,
                        Err(err) => {
                            if prod_cancelled.load(Ordering::Acquire) || *prod_cancel.borrow() {
                                return;
                            }
                            had_error = true;
                            tokio::select! {
                                biased;
                                _ = wait_watch_true(&mut prod_cancel) => return,
                                _ = audio_tx.send(Err(speech_error_to_gateway(err))) => {}
                            }
                            break;
                        }
                    };

                    loop {
                        let next_chunk = tokio::select! {
                            biased;
                            _ = wait_watch_true(&mut prod_cancel) => {
                                prod_cancelled.store(true, Ordering::Release);
                                drop(chunk_rx);
                                return;
                            }
                            _ = audio_tx.closed() => {
                                prod_cancelled.store(true, Ordering::Release);
                                drop(chunk_rx);
                                return;
                            }
                            item = chunk_rx.recv() => item,
                        };
                        match next_chunk.map(|result| result.and_then(SpeechChunk::check_native_rate)) {
                            Some(Ok(chunk)) => {
                                if prod_cancelled.load(Ordering::Acquire) || *prod_cancel.borrow() {
                                    prod_cancelled.store(true, Ordering::Release);
                                    drop(chunk_rx);
                                    return;
                                }
                                if chunk.pcm_i16.is_empty() {
                                    continue;
                                }
                                synthesized_any = true;
                                let bytes = encoder.encode(&chunk.pcm_i16);
                                if bytes.is_empty() {
                                    continue;
                                }
                                let out_chunk = packet(bytes);
                                let sent = tokio::select! {
                                    biased;
                                    _ = wait_watch_true(&mut prod_cancel) => {
                                        prod_cancelled.store(true, Ordering::Release);
                                        drop(chunk_rx);
                                        return;
                                    }
                                    res = audio_tx.send(Ok(out_chunk)) => res.is_ok(),
                                };
                                if !sent {
                                    prod_cancelled.store(true, Ordering::Release);
                                    drop(chunk_rx);
                                    return;
                                }
                            }
                            Some(Err(err)) => {
                                if prod_cancelled.load(Ordering::Acquire) || *prod_cancel.borrow() {
                                    return;
                                }
                                tokio::select! {
                                    biased;
                                    _ = wait_watch_true(&mut prod_cancel) => return,
                                    _ = audio_tx.send(Err(speech_error_to_gateway(err))) => {}
                                }
                                return;
                            }
                            None => break,
                        }
                    }
                }

                if !had_error
                    && synthesized_any
                    && !prod_cancelled.load(Ordering::Acquire)
                    && !*prod_cancel.borrow()
                {
                    let tail = encoder.finish();
                    if !tail.is_empty() {
                        tokio::select! {
                            biased;
                            _ = wait_watch_true(&mut prod_cancel) => return,
                            result = audio_tx.send(Ok(packet(tail))) => if result.is_err() { return; },
                        }
                    }
                    client.0.utterances_total.fetch_add(1, Ordering::Relaxed);
                }
            });

            let drop_cancelled = cancelled;
            Ok(audio_chunk_stream_from_receiver(audio_rx, move || {
                drop_cancelled.store(true, Ordering::Release);
            }))
        })
    }
}

/// Running in-process Qwen3-TTS sidecar handle; keep alive for the lifetime of the server.
pub struct RunningTtsSidecar {
    entry: SidecarEntry,
    client: TtsEngineClient,
    gpu_turn: Option<Arc<GpuTurn>>,
    worker_handle: Option<std::thread::JoinHandle<()>>,
    memory_guard: Option<SidecarMemoryTelemetryGuard>,
}

impl RunningTtsSidecar {
    pub fn entry(&self) -> SidecarEntry {
        self.entry.clone()
    }

    pub fn synthesizer(&self) -> Arc<dyn Synthesizer> {
        Arc::new(self.client.clone())
    }

    #[cfg(test)]
    fn backend(&self) -> Arc<dyn SpeechBackend> {
        Arc::new(self.client.clone())
    }

    /// Quiesce new TTS requests, coordinate paired `GpuTurn` retirement, join
    /// the dedicated TTS worker thread (synchronizing & freeing healthy CUDA
    /// storage, or preserving fault quarantine via `ManuallyDrop`), and ONLY
    /// THEN retire sidecar memory accounting owners.
    ///
    /// Moving `memory_guard` into the same `spawn_blocking` closure as the join
    /// guarantees that even dropping/aborting the `shutdown()` future while
    /// pending cannot retire memory owners before the worker finishes and exits.
    pub async fn shutdown(mut self) {
        self.client.0.queue.close_and_drain();
        let handle = self.worker_handle.take();
        let gpu_turn = self.gpu_turn.take();
        let memory_guard = self.memory_guard.take();
        if let Some(handle) = handle {
            let _ = tokio::task::spawn_blocking(move || {
                {
                    let _join_turn = gpu_turn.as_deref().map(GpuTurn::joining);
                    let _ = handle.join();
                }
                drop(memory_guard);
            })
            .await;
        } else {
            drop(memory_guard);
        }
    }
}

// cuBLAS is a slice of workspace. Allocation and synthesis counters change during warm-up.
fn owner_bytes(ledger: &TtsLedger) -> Result<serde_json::Value> {
    ensure!(ledger.other_bytes == 0, "unclassified Qwen3-TTS bytes: {ledger:?}");
    // Eager TTS publishes zero resident/evicted graph bytes and has no graph namespace.
    ensure!(ledger.graphs_bytes == 0, "untracked Qwen3-TTS graph storage: {ledger:?}");
    Ok(json!({
        "weights": ledger.weights_bytes,
        "kv": ledger.kv_bytes,
        "workspace": ledger.workspace_bytes,
        "graphs": ledger.graphs_bytes,
    }))
}

fn check_owners(expected: &serde_json::Value, ledger: &TtsLedger, stage: &str) -> Result<()> {
    let actual = owner_bytes(ledger)?;
    ensure!(
        *expected == actual,
        "Qwen3-TTS {stage} owner mismatch: admitted {expected}, required {actual}"
    );
    Ok(())
}

impl Drop for RunningTtsSidecar {
    fn drop(&mut self) {
        self.client.0.queue.close_and_drain();
        if let Some(handle) = self.worker_handle.take() {
            let _join_turn = self.gpu_turn.as_deref().map(GpuTurn::joining);
            let _ = handle.join();
        }
        drop(self.memory_guard.take());
    }
}

/// Ensures cancelling/dropping the startup future after spawning the worker
/// thread (including during `boot_engine()` OR after `ready_tx.send(Ok(...))`)
/// closes the queue immediately and hands off `GpuTurn::joining()` + worker
/// `join()` to a blocking cleanup task without ever blocking the async executor.
struct StartupWorkerGuard {
    queue: Arc<TtsWorkQueue>,
    gpu_turn: Option<Arc<GpuTurn>>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl StartupWorkerGuard {
    fn disarm(mut self) -> Option<std::thread::JoinHandle<()>> {
        self.handle.take()
    }

    async fn finish_cleanup(mut self) {
        self.queue.close_and_drain();
        let handle = self.handle.take();
        let gpu_turn = self.gpu_turn.take();
        if let Some(handle) = handle {
            let _ = tokio::task::spawn_blocking(move || {
                let _join_turn = gpu_turn.as_deref().map(GpuTurn::joining);
                let _ = handle.join();
            })
            .await;
        }
    }
}

impl Drop for StartupWorkerGuard {
    fn drop(&mut self) {
        if let Some(handle) = self.handle.take() {
            self.queue.close_and_drain();
            let gpu_turn = self.gpu_turn.take();
            let cleanup = move || {
                let _join_turn = gpu_turn.as_deref().map(GpuTurn::joining);
                let _ = handle.join();
            };
            if let Ok(rt) = tokio::runtime::Handle::try_current() {
                let _ = rt.spawn_blocking(cleanup);
            } else {
                let _ = std::thread::Builder::new()
                    .name("qwen3-tts-cleanup".into())
                    .spawn(cleanup);
            }
        }
    }
}

struct WorkerExitGuard {
    health: EngineHealth,
    queue: Arc<TtsWorkQueue>,
    clean_exit: bool,
}

impl Drop for WorkerExitGuard {
    fn drop(&mut self) {
        let drain_reason = if !self.clean_exit && !self.queue.is_shutting_down() {
            let reason = self
                .health
                .reason()
                .unwrap_or_else(|| "qwen3-tts sidecar worker exited unexpectedly".to_owned());
            tracing::error!(%reason);
            self.health.record_failure(reason.clone());
            reason
        } else {
            self.health
                .reason()
                .unwrap_or_else(|| "qwen3-tts sidecar shutting down".to_owned())
        };
        // Always close and drain the queue on EVERY worker exit (normal stop,
        // terminal fault break, or panic unwind) so already-queued requests
        // never stall holding reply senders and queue permits with no consumer.
        self.queue.close_and_drain_with_reason(&drain_reason);
    }
}

struct WorkerBootOutput<E: TtsPieceEngine> {
    engine: E,
    accounting: SidecarOwnerAccounting,
    omitted_encoder_tensors: usize,
    omitted_encoder_mib: u64,
}

/// Exact invariant-VA byte layout of `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` inside
/// `sidecar_va["tts"]` (`[weights | kv | workspace | slab_slack]`, all 256 B aligned).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TtsElasticArenaSlices {
    pub weights: std::ops::Range<usize>,
    pub kv: std::ops::Range<usize>,
    pub workspace: std::ops::Range<usize>,
    pub active_weights_bytes: u64,
    pub active_kv_bytes: u64,
    pub active_workspace_bytes: u64,
    pub slot_bytes: usize,
    pub slab_rounding_slack_bytes: u64,
}

impl TtsElasticArenaSlices {
    pub fn compute(ledger: &TtsLedger, slab_bytes: usize) -> Result<Self> {
        ensure!(
            slab_bytes > 0 && slab_bytes % 256 == 0,
            "TTS elastic slab_bytes ({slab_bytes}) must be a positive multiple of 256 B"
        );
        ensure!(
            ledger.graphs_bytes == 0 && ledger.other_bytes == 0,
            "TTS elastic ledger expects zero graphs/other bytes: {ledger:?}"
        );
        let w = usize::try_from(ledger.weights_bytes).context("tts weights_bytes overflow")?;
        let kv = usize::try_from(ledger.kv_bytes).context("tts kv_bytes overflow")?;
        let ws = usize::try_from(ledger.workspace_bytes).context("tts workspace_bytes overflow")?;
        for (label, len) in [("weights", w), ("kv", kv), ("workspace", ws)] {
            ensure!(
                len > 0 && len % 256 == 0,
                "TTS elastic slice {label} ({len} B) must be a positive multiple of 256 B"
            );
        }
        let weights = 0..w;
        let kv_end = w.checked_add(kv).context("tts kv VA end overflow")?;
        let kv_range = w..kv_end;
        let ws_end = kv_end.checked_add(ws).context("tts workspace VA end overflow")?;
        let workspace = kv_end..ws_end;
        let slot_bytes = ws_end
            .checked_add(slab_bytes - 1)
            .context("tts slot_bytes alignment overflow")?
            / slab_bytes
            * slab_bytes;
        let slab_rounding_slack_bytes = (slot_bytes - ws_end) as u64;
        debug_assert_eq!(
            ledger.weights_bytes + ledger.kv_bytes + ledger.workspace_bytes + slab_rounding_slack_bytes,
            slot_bytes as u64
        );
        Ok(Self {
            weights,
            kv: kv_range,
            workspace,
            active_weights_bytes: ledger.weights_bytes,
            active_kv_bytes: ledger.kv_bytes,
            active_workspace_bytes: ledger.workspace_bytes,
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
            "TTS elastic VA slice {:?} exceeds sidecar_va extent {}",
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

/// Prepare an elastic VMM in-process `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` sidecar plan
/// purely on CPU (`0 B` physical GPU VRAM while `Cold`!). Computes exact `sidecar_va["tts"]`
/// slices across all three arenas (`weights`, `kv`, `workspace`), pinned host mirror bytes
/// (`sidecar/tts/host-weights`), and `SidecarSlotSpec`.
pub fn prepare_elastic_tts_sidecar_plan(
    spec: InProcessTtsSidecarSpec,
    elastic_cfg: cuteafd_daemon_shared::shared::elastic_vmm::ElasticVmmConfig,
) -> Result<cuteafd_daemon_shared::shared::elastic_vmm::ElasticSidecarPlan> {
    use cuteafd_daemon_shared::shared::elastic_vmm::{
        drain_streams_bounded, wait_stream_bounded, BoundedSidecarThread, ElasticSidecarBinding,
        ElasticSidecarHandle, ElasticSidecarPlan, ElasticStageError, ElasticVoiceWakeController,
        LaunchKind, PinnedHostWeightMirror, SidecarHostMirror, SidecarPriority, SidecarSlotSpec,
        ELASTIC_H2D_CHUNK_BYTES, ELASTIC_RETIRE_DRAIN_TIMEOUT, ELASTIC_SLOT_TTS,
    };

    elastic_cfg.validate()?;
    let config = Arc::new(Qwen3TtsConfig::from_snapshot(&spec.snapshot)?);
    let tokenizer = Arc::new(Qwen3TtsTokenizer::from_snapshot(&spec.snapshot)?);
    let weight_plan = build_weight_plan(&spec.snapshot)?;

    let plan_ledger = required_cpu(&weight_plan.spec)?;
    if let Some(admission) = &spec.launcher_owner_bytes {
        check_owners(admission, &plan_ledger, "launcher")?;
    }
    let admitted = owner_bytes(&plan_ledger)?;
    let slices = TtsElasticArenaSlices::compute(&plan_ledger, elastic_cfg.slab_bytes())?;
    let host_mirror_bytes = slices.active_weights_bytes;

    let slot_spec = SidecarSlotSpec {
        slot_id: ELASTIC_SLOT_TTS,
        sidecar_id: "tts".into(),
        priority: SidecarPriority::VoiceRealtime,
        slot_bytes: slices.slot_bytes,
        active_weights_bytes: slices.active_weights_bytes,
        active_kv_bytes: slices.active_kv_bytes,
        active_workspace_bytes: slices.active_workspace_bytes,
        static_graph_and_const_bytes: 0,
        graphs_bytes: 0,
        graphs_resident_bytes: Some((0, 0)),
        graph_namespace: None,
        pool_tokens: u64::from(weight_plan.spec.max_talker_positions),
        served_context: weight_plan.spec.max_talker_positions as usize,
        host_weights_mirror_bytes: host_mirror_bytes,
    };
    let device = spec.device;
    let host_mirror_spec = SidecarHostMirror {
        sidecar_id: "tts".into(),
        bytes: host_mirror_bytes,
    };
    let omitted_encoder_tensors = weight_plan.omitted_encoder_tensors;
    let omitted_encoder_mib = weight_plan.omitted_encoder_bytes / (1 << 20);

    // Two-phase elastic boot (fixes #37232 first-wake cuBLAS EAGER timeout while keeping
    // Cold sidecar arenas at 0 B and `memory_reconciliation` exact to the byte):
    // - Phase 1 (HERE, before `serve-qwen4` samples `"sampled baseline"`): spawn the persistent
    //   TTS worker OS thread, pack the pinned host weight mirror (`sidecar/tts/host-weights`),
    //   and call `NativeTts::create_external_cold` to pre-warm its thread-local cuBLAS handle
    //   and SM120 EAGER cuBLAS modules BEFORE primary baseline sampling (0 B sidecar arenas).
    // - Phase 2 (inside `plan.spawn(binding)` after `NativeElasticVmmPool` reserves `sidecar_va`):
    //   hand `BoundTtsSlot` to the parked worker thread, which runs `bind_external_va` (pure
    //   pointer arithmetic, 0 B GPU allocations) and starts serving.
    struct BoundTtsSlot {
        slot_id: u32,
        sidecar_va_addr: usize,
        sidecar_va_bytes: usize,
        sidecar_va_device_id: i32,
        sidecar_va_flags: u64,
        launch_gate: Arc<cuteafd_daemon_shared::shared::elastic_vmm::LaunchGate>,
        wake_tx: cuteafd_daemon_shared::shared::elastic_vmm::SidecarWakeSender,
        stage_timeout_ms: u64,
        active_requests: Arc<std::sync::atomic::AtomicUsize>,
        activity_seq: Arc<AtomicU64>,
        admission_lock: Arc<Mutex<()>>,
        stream_registry: cuteafd_daemon_shared::shared::elastic_vmm::SidecarStreamRegistry,
    }
    struct PrewarmedTtsWorkerGuard {
        bind_tx: Option<std::sync::mpsc::SyncSender<BoundTtsSlot>>,
        thread: Option<BoundedSidecarThread>,
    }
    impl Drop for PrewarmedTtsWorkerGuard {
        fn drop(&mut self) {
            self.bind_tx.take();
            if let Some(thread) = self.thread.take() {
                let _ = thread.stop_and_join(Duration::from_secs(5));
            }
        }
    }

    let health = EngineHealth::new();
    let totals = Arc::new(EngineTotals::new());
    let utterances_total = Arc::new(AtomicU64::new(0));
    let frames_total = Arc::new(AtomicU64::new(0));
    let truncations_total = Arc::new(AtomicU64::new(0));
    let queue = Arc::new(TtsWorkQueue::new(QUEUE_CAPACITY));
    let stop_flag = Arc::new(AtomicBool::new(false));
    let stop_notify = Arc::new(tokio::sync::Notify::new());

    let (prewarm_tx, prewarm_rx) = std::sync::mpsc::channel::<Result<(usize, usize)>>();
    let (bind_tx, bind_rx) = std::sync::mpsc::sync_channel::<BoundTtsSlot>(1);
    let (bound_tx, bound_rx) = std::sync::mpsc::channel::<Result<()>>();

    let worker_queue = Arc::clone(&queue);
    let worker_config = Arc::clone(&config);
    let worker_health = health.clone();
    let worker_totals = Arc::clone(&totals);
    let worker_utterances = Arc::clone(&utterances_total);
    let worker_frames = Arc::clone(&frames_total);
    let worker_truncations = Arc::clone(&truncations_total);
    let worker_stop_flag = Arc::clone(&stop_flag);
    let worker_stop_notify = Arc::clone(&stop_notify);
    let boot = spec.clone();
    let slices_worker = slices.clone();

    let stop_flag_for_stop = Arc::clone(&stop_flag);
    let stop_notify_for_stop = Arc::clone(&stop_notify);
    let queue_for_stop = Arc::clone(&queue);
    let prewarm_t0 = std::time::Instant::now();
    let thread = BoundedSidecarThread::spawn(
        ELASTIC_SLOT_TTS,
        move || {
            stop_flag_for_stop.store(true, Ordering::Release);
            stop_notify_for_stop.notify_waiters();
            queue_for_stop.close_and_drain();
        },
        move || {
            let _health_scope = scope_engine_health(worker_health.clone());
            let _console_scope = console::scope_sidecar(worker_totals.clone());
            let _ledger_owner = cuteafd_ffi::memory_ledger::owner("sidecar/tts");
            let mut exit_guard = WorkerExitGuard {
                health: worker_health.clone(),
                queue: worker_queue.clone(),
                clean_exit: false,
            };

            // Phase 1: Pre-baseline GPU device check, pinned host weight packing, and cold
            // external owner creation (warms thread-local cuBLAS + EAGER modules, 0 B arenas!).
            let phase1_res = (|| -> Result<_> {
                // SAFETY: NativeLibrary stays alive until all registered streams retire
                // cleanly (or is quarantined on fault/timeout).
                let library =
                    Arc::new(unsafe { cuteafd_ffi::NativeLibrary::load(&boot.native_lib)? });
                library.cuda_set_device(boot.device)?;
                let gpu = library.cuda_device_info(boot.device)?;
                ensure!(
                    gpu.cuda_available != 0
                        && gpu.integrated == 0
                        && (gpu.compute_capability_major, gpu.compute_capability_minor) == (12, 0),
                    "ELASTIC_VMM=on Qwen3-TTS requires a discrete SM120 RTX GPU (device {}: sm={}.{}, integrated={})",
                    boot.device,
                    gpu.compute_capability_major,
                    gpu.compute_capability_minor,
                    gpu.integrated
                );

                let required_ledger = NativeTts::required(&boot.native_lib, &weight_plan.spec)?;
                check_owners(&admitted, &required_ledger, "native plan")?;

                // 1. Allocate pinned host mirror (`sidecar/tts/host-weights`) and pack
                //    all 673 validated tensors directly from disk (0 B VRAM!).
                let mut host_mirror = PinnedHostWeightMirror::alloc_zeroed(
                    &library,
                    slices_worker.weights.len(),
                    "sidecar/tts/host-weights",
                )?;
                pack_weights_into_slice(&weight_plan, host_mirror.bytes_mut())?;
                let tts_spec = weight_plan.spec;
                drop(weight_plan);

                // 2. Create cold external TTS owner on this worker thread (pre-warms
                //    thread-local cuBLAS handle & EAGER modules before primary baseline,
                //    with 0 B weights/KV/workspace arenas!).
                // SAFETY: runs on this dedicated worker OS thread which will later bind VAs
                // and run reinit/synthesis.
                let tts = unsafe {
                    NativeTts::create_external_cold(&boot.native_lib, &tts_spec, boot.device)
                }
                .map_err(anyhow::Error::from)?;
                let max_prefill = tts.max_prefill_tokens() as usize;
                let max_talker = tts.max_talker_positions() as usize;
                let tts_stream = tts.stream().map_err(anyhow::Error::from)?;
                let h2d_stream = library.cuda_stream_create_named("sidecar/tts/h2d")?;

                Ok((
                    library,
                    ManuallyDrop::new(host_mirror),
                    ManuallyDrop::new(tts),
                    tts_stream,
                    h2d_stream,
                    max_prefill,
                    max_talker,
                ))
            })();

            let (library, mut host_mirror, mut tts, tts_stream, h2d_stream, max_prefill, max_talker) =
                match phase1_res {
                    Ok(state) => state,
                    Err(err) => {
                        let reason = format!("elastic Qwen3-TTS Phase-1 prewarm failed: {err:#}");
                        worker_health.record_failure(reason);
                        exit_guard.clean_exit = true;
                        let _ = prewarm_tx.send(Err(err));
                        return;
                    }
                };

            if prewarm_tx.send(Ok((max_prefill, max_talker))).is_err() {
                unsafe {
                    ManuallyDrop::drop(&mut tts);
                    let _ = library.cuda_stream_destroy(h2d_stream);
                    ManuallyDrop::drop(&mut host_mirror);
                }
                drop(library);
                exit_guard.clean_exit = true;
                return;
            }

            // Park until `elastic.spawn_sidecars()` hands us the reserved invariant `sidecar_va`.
            let bound = match bind_rx.recv() {
                Ok(b) => b,
                Err(_) => {
                    // Primary failed or shut down before binding sidecars; release Phase-1 handles.
                    unsafe {
                        ManuallyDrop::drop(&mut tts);
                        let _ = library.cuda_stream_destroy(h2d_stream);
                        ManuallyDrop::drop(&mut host_mirror);
                    }
                    drop(library);
                    exit_guard.clean_exit = true;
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
                let weights_va =
                    TtsElasticArenaSlices::slice_va(sidecar_va, &slices_worker.weights)?;
                let kv_va = TtsElasticArenaSlices::slice_va(sidecar_va, &slices_worker.kv)?;
                let workspace_va =
                    TtsElasticArenaSlices::slice_va(sidecar_va, &slices_worker.workspace)?;

                // SAFETY: `weights_va`, `kv_va`, and `workspace_va` are verified disjoint
                // 256 B-aligned slices inside permanently reserved `sidecar_va["tts"]` (0 B
                // GPU allocations, zero GPU dereferences while Cold).
                unsafe {
                    tts.bind_external_va(
                        weights_va.ptr,
                        weights_va.bytes as u64,
                        kv_va.ptr,
                        kv_va.bytes as u64,
                        workspace_va.ptr,
                        workspace_va.bytes as u64,
                    )
                }
                .map_err(anyhow::Error::from)?;

                stream_registry.register_streams(slot_id, &[tts_stream, h2d_stream]);
                let controller = ElasticVoiceWakeController::new(
                    slot_id,
                    "tts",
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
                    let reason = format!("elastic Qwen3-TTS Phase-2 VA bind failed: {err:#}");
                    worker_health.record_failure(reason.clone());
                    stream_registry.mark_faulted(slot_id, reason);
                    let _ = bound_tx.send(Err(err));
                    unsafe {
                        ManuallyDrop::drop(&mut tts);
                        let _ = library.cuda_stream_destroy(h2d_stream);
                        ManuallyDrop::drop(&mut host_mirror);
                    }
                    drop(library);
                    exit_guard.clean_exit = true;
                    return;
                }
            };

            if bound_tx.send(Ok(())).is_err() {
                let _ = stream_registry.retire_drained(slot_id, || {
                    drain_streams_bounded(
                        &library,
                        boot.device,
                        &[tts_stream, h2d_stream],
                        ELASTIC_RETIRE_DRAIN_TIMEOUT,
                        "qwen3-tts-elastic-abort",
                    )
                });
                unsafe {
                    ManuallyDrop::drop(&mut tts);
                    let _ = library.cuda_stream_destroy(h2d_stream);
                    ManuallyDrop::drop(&mut host_mirror);
                }
                drop(library);
                exit_guard.clean_exit = true;
                return;
            }

            tracing::info!(
                sidecar = "tts",
                elastic_vmm = true,
                model_id = %boot.model_id,
                device = boot.device,
                default_voice = %boot.default_voice,
                slot_mib = slices_worker.slot_bytes / (1 << 20),
                host_mirror_mib = slices_worker.active_weights_bytes / (1 << 20),
                omitted_encoder_tensors,
                omitted_encoder_mib,
                "elastic VMM Qwen3-TTS sidecar ready (Cold, 0 B physical VRAM, cuBLAS pre-warmed)"
            );

            let mut faulted = false;
            while let Some(task) = worker_queue.pop_blocking() {
                if worker_stop_flag.load(Ordering::Acquire) {
                    if !task.chunk_tx.is_closed() {
                        send_terminal_error(
                            &task.chunk_tx,
                            SpeechError::Unavailable("qwen3-tts sidecar shutting down".into()),
                        );
                    }
                    break;
                }
                if task.cancelled.load(Ordering::Acquire) || task.chunk_tx.is_closed() {
                    continue;
                }
                if let Some(reason) = worker_health.reason() {
                    send_terminal_error(&task.chunk_tx, SpeechError::Unavailable(reason));
                    continue;
                }

                let _active_guard = controller.begin_request();
                let wake_res = controller.ensure_resident_with(|wake_gen, deadline| {
                    let t_stage = std::time::Instant::now();
                    tts.invalidate_external()
                        .map_err(anyhow::Error::from)
                        .context("invalidating external Qwen3-TTS state")?;
                    let t_h2d = std::time::Instant::now();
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
                    let t_h2d_fence = std::time::Instant::now();
                    wait_stream_bounded(
                        &library,
                        boot.device,
                        h2d_stream,
                        deadline,
                        controller.stop_flag(),
                        "tts-h2d-weights",
                    )
                    .with_context(|| {
                        format!(
                            "tts-h2d-weights failed (h2d_ms={h2d_ms:.1}, total_ms={:.1})",
                            t_stage.elapsed().as_secs_f64() * 1000.0
                        )
                    })?;
                    let h2d_fence_ms = t_h2d_fence.elapsed().as_secs_f64() * 1000.0;
                    let t_reinit = std::time::Instant::now();
                    {
                        let _g = controller
                            .launch_gate()
                            .try_enter(wake_gen, LaunchKind::Waking)
                            .map_err(|e| {
                                anyhow::anyhow!("tts reinit preempted by LaunchGate: {e}")
                            })?;
                        tts.reinit_external()
                            .map_err(anyhow::Error::from)
                            .context("reinitializing external Qwen3-TTS runtime")?;
                    }
                    let reinit_ms = t_reinit.elapsed().as_secs_f64() * 1000.0;
                    let t_reinit_fence = std::time::Instant::now();
                    wait_stream_bounded(
                        &library,
                        boot.device,
                        tts_stream,
                        deadline,
                        controller.stop_flag(),
                        "tts-reinit",
                    )
                    .with_context(|| {
                        format!(
                            "tts-reinit failed (h2d_ms={h2d_ms:.1}, h2d_fence_ms={h2d_fence_ms:.1}, reinit_ms={reinit_ms:.1}, total_ms={:.1})",
                            t_stage.elapsed().as_secs_f64() * 1000.0
                        )
                    })?;
                    let reinit_fence_ms = t_reinit_fence.elapsed().as_secs_f64() * 1000.0;
                    let total_stage_ms = t_stage.elapsed().as_secs_f64() * 1000.0;
                    tracing::info!(
                        sidecar = "tts",
                        wake_gen,
                        h2d_ms = format_args!("{h2d_ms:.2}"),
                        h2d_fence_ms = format_args!("{h2d_fence_ms:.2}"),
                        reinit_ms = format_args!("{reinit_ms:.2}"),
                        reinit_fence_ms = format_args!("{reinit_fence_ms:.2}"),
                        total_stage_ms = format_args!("{total_stage_ms:.2}"),
                        "elastic Qwen3-TTS wake staging complete"
                    );
                    Ok(())
                });

                let pinned_gen = match wake_res {
                    Ok(gen) => gen,
                    Err(ElasticStageError::BusyTimeout(msg)) => {
                        send_terminal_error(&task.chunk_tx, SpeechError::Busy(msg));
                        continue;
                    }
                    Err(ElasticStageError::Evicted(msg)) => {
                        send_terminal_error(&task.chunk_tx, SpeechError::Evicted(msg));
                        continue;
                    }
                    Err(ElasticStageError::Faulted(msg)) => {
                        faulted = true;
                        worker_health.record_failure(msg.clone());
                        stream_registry.mark_faulted(slot_id, msg.clone());
                        send_terminal_error(&task.chunk_tx, SpeechError::Unavailable(msg.clone()));
                        worker_queue.close_and_drain_with_reason(&msg);
                        break;
                    }
                    Err(
                        ElasticStageError::ShuttingDown(msg)
                        | ElasticStageError::StagingFailed(msg),
                    ) => {
                        send_terminal_error(&task.chunk_tx, SpeechError::Unavailable(msg));
                        continue;
                    }
                };

                let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let gate_faulted = std::cell::Cell::new(false);
                    let _ = run_piece_task_with_runner(
                        &worker_config,
                        &task,
                        None,
                        &worker_queue.shutting_down,
                        || worker_stop_flag.load(Ordering::Acquire),
                        &worker_health,
                        &worker_totals,
                        &worker_utterances,
                        &worker_frames,
                        &worker_truncations,
                        |prompt, sampling, checkpoint| {
                            let r = &worker_config.root;
                            let tc = &r.talker_config;
                            tts.synthesize_piece_with_gate(
                                prompt.role_ids,
                                &prompt.meta_codec_ids,
                                &prompt.text_ids,
                                r.tts_bos_token_id,
                                r.tts_eos_token_id,
                                r.tts_pad_token_id,
                                tc.codec_pad_id,
                                tc.codec_bos_id,
                                tc.codec_eos_token_id,
                                sampling,
                                checkpoint,
                                &mut || match controller.enter_inference(pinned_gen) {
                                    Ok(guard) => Ok(guard),
                                    Err(ElasticStageError::Faulted(msg)) => {
                                        gate_faulted.set(true);
                                        Err(msg)
                                    }
                                    Err(other) => Err(other.to_string()),
                                },
                            )
                        },
                    );
                    gate_faulted.get()
                }));

                match panic_res {
                    Ok(true) => {
                        faulted = true;
                        let reason =
                            "elastic Qwen3-TTS LaunchGate permanently faulted".to_owned();
                        worker_health.record_failure(reason.clone());
                        stream_registry.mark_faulted(slot_id, reason.clone());
                        worker_queue.close_and_drain_with_reason(&reason);
                        break;
                    }
                    Ok(false) => {
                        if !worker_health.is_healthy() {
                            faulted = true;
                            let reason = worker_health
                                .reason()
                                .unwrap_or_else(|| "elastic Qwen3-TTS faulted".into());
                            stream_registry.mark_faulted(slot_id, reason.clone());
                            worker_queue.close_and_drain_with_reason(&reason);
                            break;
                        }
                    }
                    Err(_) => {
                        faulted = true;
                        let reason =
                            "elastic qwen3-tts sidecar worker panicked during synthesis"
                                .to_owned();
                        tracing::error!(%reason);
                        worker_health.record_failure(reason.clone());
                        stream_registry.mark_faulted(slot_id, reason.clone());
                        send_terminal_error(
                            &task.chunk_tx,
                            SpeechError::Unavailable(reason.clone()),
                        );
                        worker_queue.close_and_drain_with_reason(&reason);
                        break;
                    }
                }
            }

            // Bounded retirement: synchronize [tts_stream, h2d_stream] before drop.
            if !faulted && worker_health.is_healthy() {
                if let Err(err) = stream_registry.retire_drained(slot_id, || {
                    drain_streams_bounded(
                        &library,
                        boot.device,
                        &[tts_stream, h2d_stream],
                        ELASTIC_RETIRE_DRAIN_TIMEOUT,
                        "qwen3-tts-elastic-retire",
                    )
                }) {
                    faulted = true;
                    tracing::error!(
                        %err,
                        "elastic Qwen3-TTS stream retirement drain failed; quarantining storage"
                    );
                }
            } else {
                let reason = worker_health
                    .reason()
                    .unwrap_or_else(|| "elastic Qwen3-TTS faulted".into());
                stream_registry.mark_faulted(slot_id, reason);
            }

            if faulted || !worker_health.is_healthy() {
                library.quarantine_module_after_failed_drain();
                tracing::error!(
                    "quarantining elastic Qwen3-TTS GPU storage and native library after fault"
                );
            } else {
                // SAFETY: all registered streams drained cleanly and engine is healthy.
                unsafe {
                    ManuallyDrop::drop(&mut tts);
                    let _ = library.cuda_stream_destroy(h2d_stream);
                    ManuallyDrop::drop(&mut host_mirror);
                }
                drop(library);
            }
            exit_guard.clean_exit = true;
        },
    );

    let (max_prefill_tokens, max_talker_positions) = match prewarm_rx.recv() {
        Ok(Ok(caps)) => caps,
        Ok(Err(err)) => {
            drop(bind_tx);
            let _ = thread.stop_and_join(Duration::from_secs(5));
            return Err(err).context("pre-warming elastic in-process Qwen3-TTS sidecar");
        }
        Err(_) => {
            drop(bind_tx);
            let _ = thread.stop_and_join(Duration::from_secs(5));
            anyhow::bail!("elastic in-process Qwen3-TTS worker exited during Phase-1 prewarm");
        }
    };
    tracing::info!(
        sidecar = "tts",
        device,
        prewarm_ms = format_args!("{:.1}", prewarm_t0.elapsed().as_secs_f64() * 1000.0),
        host_mirror_mib = host_mirror_bytes / (1 << 20),
        "elastic Qwen3-TTS Phase-1 prewarm complete before primary baseline (0 B sidecar arenas)"
    );

    let mut worker_guard = PrewarmedTtsWorkerGuard {
        bind_tx: Some(bind_tx),
        thread: Some(thread),
    };

    let spawn = Box::new(move |binding: ElasticSidecarBinding| -> Result<ElasticSidecarHandle> {
        ensure!(
            binding.slot_id == ELASTIC_SLOT_TTS,
            "unexpected elastic slot_id {} for Qwen3-TTS sidecar",
            binding.slot_id
        );
        ensure!(
            !binding.sidecar_va.ptr.is_null() && binding.sidecar_va.bytes >= slices.slot_bytes,
            "elastic sidecar_va too small for Qwen3-TTS ({} < {})",
            binding.sidecar_va.bytes,
            slices.slot_bytes
        );

        let slot_id = binding.slot_id;
        let active_requests_handle = Arc::clone(&binding.active_requests);
        let activity_seq_handle = Arc::clone(&binding.activity_seq);
        let tx = worker_guard
            .bind_tx
            .take()
            .context("elastic Qwen3-TTS worker bind channel already consumed")?;
        let thread = worker_guard
            .thread
            .take()
            .context("elastic Qwen3-TTS worker thread already consumed")?;

        tx.send(BoundTtsSlot {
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
        .map_err(|_| anyhow::anyhow!("elastic Qwen3-TTS worker exited before VA binding"))?;

        match bound_rx.recv() {
            Ok(Ok(())) => {}
            Ok(Err(err)) => {
                let _ = thread.stop_and_join(Duration::from_secs(2));
                return Err(err).context("binding elastic in-process Qwen3-TTS sidecar VAs");
            }
            Err(_) => {
                let _ = thread.stop_and_join(Duration::from_secs(2));
                anyhow::bail!("elastic in-process Qwen3-TTS sidecar worker exited during VA bind");
            }
        }

        let client = TtsEngineClient(Arc::new(TtsEngineInner {
            queue,
            config: Arc::clone(&config),
            tokenizer: Arc::clone(&tokenizer),
            default_voice: spec.default_voice.clone(),
            max_prefill_tokens,
            max_talker_positions,
            health: health.clone(),
            utterances_total: Arc::clone(&utterances_total),
            next_seed: AtomicU64::new(1),
        }));

        let stats_totals = Arc::clone(&totals);
        let stats_device = spec.device;
        let stats_provider: Arc<dyn Fn() -> serde_json::Value + Send + Sync> = Arc::new(move || {
            let mem = sidecar_owners_snapshot("tts");
            json!({
                "sidecar": "tts",
                "elastic_vmm": true,
                "placement": "rtx",
                "rank_or_device": format!("rtx:{stats_device}"),
                "reason": "in-process elastic VMM RTX sidecar",
                "memory": mem,
                "utterances_total": utterances_total.load(Ordering::Relaxed),
                "frames_generated_total": frames_total.load(Ordering::Relaxed),
                "max_frames_truncations_total": truncations_total.load(Ordering::Relaxed),
                "totals": stats_totals.snapshot(),
            })
        });

        let speech_backend: Arc<dyn SpeechBackend> = Arc::new(client.clone());
        let realtime_synthesizer: Arc<dyn Synthesizer> = Arc::new(client.clone());
        let entry = SidecarEntry::from_tts_engine(
            spec.model_id.clone(),
            spec.aliases.clone(),
            health.witness(),
            config.advertised_voices(),
            config.advertised_languages(),
            speech_backend,
            Some(stats_provider),
        )
        .with_tts_synthesizer(realtime_synthesizer);

        Ok(ElasticSidecarHandle {
            slot_id,
            sidecar_id: "tts".into(),
            entry,
            health,
            active_requests: active_requests_handle,
            activity_seq: activity_seq_handle,
            thread,
        })
    });

    Ok(ElasticSidecarPlan {
        slot_id: ELASTIC_SLOT_TTS,
        sidecar_id: "tts".into(),
        priority: SidecarPriority::VoiceRealtime,
        device,
        spec: slot_spec,
        host_mirror: host_mirror_spec,
        pre_primary_cublas_initialized: true,
        spawn,
    })
}

/// Boot the in-process Qwen3-TTS-12Hz-0.6B-CustomVoice sidecar on its dedicated
/// serialized CUDA worker OS thread BEFORE the primary family loads.
pub async fn spawn_in_process_tts_sidecar(
    spec: InProcessTtsSidecarSpec,
) -> Result<RunningTtsSidecar> {
    let config = Arc::new(Qwen3TtsConfig::from_snapshot(&spec.snapshot)?);
    let tokenizer = Arc::new(Qwen3TtsTokenizer::from_snapshot(&spec.snapshot)?);
    let weight_plan = build_weight_plan(&spec.snapshot)?;

    let plan = required_cpu(&weight_plan.spec)?;
    if let Some(admission) = &spec.launcher_owner_bytes {
        check_owners(admission, &plan, "launcher")?;
    }
    let admitted = owner_bytes(&plan)?;

    // Validate native library & GPU device compatibility (discrete CUDA GPU).
    // SAFETY: `spec.native_lib` is the validated CuteAFD native shared library path
    // carrying our C ABI symbols; loaded read-only to query CUDA device properties.
    let library = unsafe { cuteafd_ffi::NativeLibrary::load(&spec.native_lib)? };
    let gpu = library.cuda_device_info(spec.device)?;
    ensure!(
        gpu.cuda_available != 0 && gpu.integrated == 0,
        "Qwen3-TTS sidecar requires a discrete RTX CUDA GPU (device {})",
        spec.device
    );

    let required_ledger = NativeTts::required(&spec.native_lib, &weight_plan.spec)?;
    check_owners(&admitted, &required_ledger, "native plan")?;
    let total_required = required_ledger.total_bytes()?;

    let max_talker_positions = weight_plan.spec.max_talker_positions;
    let omitted_encoder_tensors = weight_plan.omitted_encoder_tensors;
    let omitted_encoder_mib = weight_plan.omitted_encoder_bytes / (1 << 20);

    let boot_spec = spec.clone();
    let boot_config = config.clone();
    let boot_tokenizer = tokenizer.clone();

    spawn_tts_sidecar_with_engine(
        spec,
        config,
        tokenizer,
        "qwen3-tts".to_owned(),
        move || {
            let mut tts = NativeTts::create(
                &boot_spec.native_lib,
                &weight_plan.spec,
                boot_spec.device,
                total_required,
            )
            .map_err(anyhow::Error::from)?;
            upload_weights(&mut tts, &weight_plan)?;
            drop(weight_plan);

            // Run one short startup warm-up synthesis (Talker + Code Predictor + 12Hz
            // F32 decoder) BEFORE reporting readiness so all cuBLAS kernels & workspaces
            // materialize before primary KV sizing (never bumping user request counters).
            warmup_native_tts(
                &mut tts,
                &boot_config,
                &boot_tokenizer,
                &boot_spec.default_voice,
            )?;

            let live_ledger = tts.ledger().map_err(anyhow::Error::from)?;
            check_owners(&admitted, &live_ledger, "after warm-up")?;
            let accounting = tts_sidecar_owner_accounting(
                &live_ledger,
                boot_spec.device,
                max_talker_positions,
            );
            Ok(WorkerBootOutput {
                engine: tts,
                accounting,
                omitted_encoder_tensors,
                omitted_encoder_mib,
            })
        },
    )
    .await
}

async fn spawn_tts_sidecar_with_engine<E, F>(
    spec: InProcessTtsSidecarSpec,
    config: Arc<Qwen3TtsConfig>,
    tokenizer: Arc<Qwen3TtsTokenizer>,
    owner_name: String,
    boot_engine: F,
) -> Result<RunningTtsSidecar>
where
    E: TtsPieceEngine,
    F: FnOnce() -> Result<WorkerBootOutput<E>> + Send + 'static,
{
    spawn_tts_sidecar_with_engine_hook(spec, config, tokenizer, owner_name, boot_engine, || {}).await
}

async fn spawn_tts_sidecar_with_engine_hook<E, F, H>(
    spec: InProcessTtsSidecarSpec,
    config: Arc<Qwen3TtsConfig>,
    tokenizer: Arc<Qwen3TtsTokenizer>,
    owner_name: String,
    boot_engine: F,
    on_ready_sent: H,
) -> Result<RunningTtsSidecar>
where
    E: TtsPieceEngine,
    F: FnOnce() -> Result<WorkerBootOutput<E>> + Send + 'static,
    H: FnOnce() + Send + 'static,
{
    let health = EngineHealth::new();
    let totals = Arc::new(EngineTotals::new());
    let utterances_total = Arc::new(AtomicU64::new(0));
    let frames_total = Arc::new(AtomicU64::new(0));
    let truncations_total = Arc::new(AtomicU64::new(0));
    let queue = Arc::new(TtsWorkQueue::new(QUEUE_CAPACITY));

    struct ReadyInfo {
        accounting: SidecarOwnerAccounting,
        max_prefill_tokens: usize,
        max_talker_positions: usize,
        omitted_encoder_tensors: usize,
        omitted_encoder_mib: u64,
    }
    let (ready_tx, ready_rx) = oneshot::channel::<Result<ReadyInfo>>();

    let worker_queue = queue.clone();
    let worker_config = config.clone();
    let worker_health = health.clone();
    let worker_totals = totals.clone();
    let worker_utterances = utterances_total.clone();
    let worker_frames = frames_total.clone();
    let worker_truncations = truncations_total.clone();
    let worker_gpu_turn = spec.gpu_turn.clone();
    let ledger_owner_label = format!("sidecar/{owner_name}");

    let worker_handle = std::thread::Builder::new()
        .name("qwen3-tts".into())
        .spawn(move || {
            let _health_scope = scope_engine_health(worker_health.clone());
            let _console_scope = console::scope_sidecar(worker_totals.clone());
            let _ledger_owner = cuteafd_ffi::memory_ledger::owner(&ledger_owner_label);
            let mut exit_guard = WorkerExitGuard {
                health: worker_health.clone(),
                queue: worker_queue.clone(),
                clean_exit: false,
            };

            let booted = match boot_engine() {
                Ok(b) => b,
                Err(err) => {
                    exit_guard.clean_exit = true;
                    let _ = ready_tx.send(Err(err));
                    return;
                }
            };
            let max_prefill_tokens = booted.engine.max_prefill_tokens();
            let max_talker_positions = booted.engine.max_talker_positions();
            // Wrap engine in `ManuallyDrop` so faulted or unwinding exits
            // NEVER call `NativeTts::drop` (`cudaFree`/`cublasDestroy`) on a
            // faulted shared CUDA context.
            let mut engine = ManuallyDrop::new(booted.engine);

            if ready_tx
                .send(Ok(ReadyInfo {
                    accounting: booted.accounting,
                    max_prefill_tokens,
                    max_talker_positions,
                    omitted_encoder_tensors: booted.omitted_encoder_tensors,
                    omitted_encoder_mib: booted.omitted_encoder_mib,
                }))
                .is_err()
            {
                // Startup caller dropped before receiving readiness; tear down cleanly.
                let _media = worker_gpu_turn.as_deref().map(GpuTurn::media);
                // SAFETY: `engine` was just initialized cleanly and will never be used again.
                unsafe {
                    ManuallyDrop::drop(&mut engine);
                }
                exit_guard.clean_exit = true;
                return;
            }
            on_ready_sent();

            while let Some(task) = worker_queue.pop_blocking() {
                let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let _ = run_piece_task_with_runner(
                        &worker_config,
                        &task,
                        worker_gpu_turn.as_deref(),
                        &worker_queue.shutting_down,
                        || false,
                        &worker_health,
                        &worker_totals,
                        &worker_utterances,
                        &worker_frames,
                        &worker_truncations,
                        |prompt, sampling, checkpoint| {
                            engine.synthesize_piece(prompt, &worker_config, sampling, checkpoint)
                        },
                    );
                }));
                if panic_res.is_err() {
                    let reason = "qwen3-tts sidecar worker panicked during synthesis".to_owned();
                    tracing::error!(%reason);
                    worker_health.record_failure(reason.clone());
                    send_terminal_error(&task.chunk_tx, SpeechError::Unavailable(reason));
                }
            }

            if worker_health.is_healthy() {
                let _media = worker_gpu_turn.as_deref().map(GpuTurn::media);
                // SAFETY: loop exited cleanly and engine is healthy; no further use.
                unsafe {
                    ManuallyDrop::drop(&mut engine);
                }
            } else {
                tracing::error!(
                    "quarantining Qwen3-TTS sidecar GPU storage after fault to protect shared CUDA context"
                );
            }
            exit_guard.clean_exit = true;
        })
        .context("spawning dedicated qwen3-tts worker thread")?;

    let startup_guard = StartupWorkerGuard {
        queue: queue.clone(),
        gpu_turn: spec.gpu_turn.clone(),
        handle: Some(worker_handle),
    };

    let ready = match ready_rx.await {
        Ok(Ok(info)) => info,
        Ok(Err(err)) => {
            startup_guard.finish_cleanup().await;
            return Err(err).context("initializing in-process Qwen3-TTS sidecar");
        }
        Err(_) => {
            startup_guard.finish_cleanup().await;
            anyhow::bail!("in-process Qwen3-TTS sidecar worker exited during startup");
        }
    };

    let weights_mib = ready.accounting.weights_bytes / (1 << 20);
    let kv_mib = ready.accounting.kv_bytes / (1 << 20);
    let workspace_mib = ready.accounting.workspace_bytes / (1 << 20);
    let memory_guard = match record_sidecar_owners(ready.accounting) {
        Ok(guard) => guard,
        Err(err) => {
            startup_guard.finish_cleanup().await;
            return Err(err);
        }
    };

    tracing::info!(
        model_id = %spec.model_id,
        aliases = ?spec.aliases,
        device = spec.device,
        default_voice = %spec.default_voice,
        weights_mib,
        kv_mib,
        workspace_mib,
        omitted_encoder_tensors = ready.omitted_encoder_tensors,
        omitted_encoder_mib = ready.omitted_encoder_mib,
        "in-process Qwen3-TTS sidecar ready"
    );

    let client = TtsEngineClient(Arc::new(TtsEngineInner {
        queue,
        config: config.clone(),
        tokenizer,
        default_voice: spec.default_voice.clone(),
        max_prefill_tokens: ready.max_prefill_tokens,
        max_talker_positions: ready.max_talker_positions,
        health: health.clone(),
        utterances_total: utterances_total.clone(),
        next_seed: AtomicU64::new(1),
    }));

    let stats_totals = totals.clone();
    let stats_owner_name = owner_name;
    let stats_provider: Arc<dyn Fn() -> serde_json::Value + Send + Sync> = Arc::new(move || {
        json!({
            "memory": sidecar_owners_snapshot(&stats_owner_name),
            "utterances_total": utterances_total.load(Ordering::Relaxed),
            "frames_generated_total": frames_total.load(Ordering::Relaxed),
            "max_frames_truncations_total": truncations_total.load(Ordering::Relaxed),
            "totals": stats_totals.snapshot(),
        })
    });

    let speech_backend: Arc<dyn SpeechBackend> = Arc::new(client.clone());
    let realtime_synthesizer: Arc<dyn Synthesizer> = Arc::new(client.clone());
    let entry = SidecarEntry::from_tts_engine(
        spec.model_id.clone(),
        spec.aliases.clone(),
        health.witness(),
        config.advertised_voices(),
        config.advertised_languages(),
        speech_backend,
        Some(stats_provider),
    )
    .with_tts_synthesizer(realtime_synthesizer);

    let worker_handle = startup_guard.disarm();
    Ok(RunningTtsSidecar {
        entry,
        client,
        gpu_turn: spec.gpu_turn,
        worker_handle,
        memory_guard: Some(memory_guard),
    })
}

/// Deterministic 1-word startup warm-up pass exercising Talker prefill,
/// Code Predictor, Talker decode step, and explicit-F32 12Hz decoder before
/// reporting sidecar readiness.
pub(crate) fn warmup_native_tts(
    tts: &mut NativeTts,
    config: &Qwen3TtsConfig,
    tokenizer: &Qwen3TtsTokenizer,
    default_voice: &str,
) -> Result<()> {
    let resolved = config.resolve_voice_and_language(None, None, default_voice)?;
    let prompt = tokenizer.build_non_streaming_prompt("Hi.", &resolved, config)?;
    let r = &config.root;
    let tc = &r.talker_config;
    let sampling = TtsSamplingParams {
        do_sample: 0,
        temperature: 0.0,
        top_k: 50,
        top_p: 1.0,
        repetition_penalty: 1.05,
        subtalker_do_sample: 0,
        subtalker_temperature: 0.0,
        subtalker_top_k: 50,
        subtalker_top_p: 1.0,
        min_new_tokens: 2,
        max_frames: 4,
        utterance_seed: 0,
    };
    let (pcm, frames, _hit_max) = tts
        .synthesize_piece(
            prompt.role_ids,
            &prompt.meta_codec_ids,
            &prompt.text_ids,
            r.tts_bos_token_id,
            r.tts_eos_token_id,
            r.tts_pad_token_id,
            tc.codec_pad_id,
            tc.codec_bos_id,
            tc.codec_eos_token_id,
            &sampling,
            &mut |_| true,
        )
        .context("qwen3-tts startup warm-up synthesis failed")?;
    ensure!(
        frames >= 2 && pcm.len() == (frames as usize) * cuteafd_ffi::tts::TTS_SAMPLES_PER_FRAME,
        "qwen3-tts startup warm-up produced unexpected output (frames={frames}, samples={})",
        pcm.len()
    );
    Ok(())
}

/// Split a trimmed piece into two non-empty sub-pieces on a valid UTF-8 char
/// boundary, preferring whitespace near the midpoint when present.
fn split_piece_utf8_half(piece: &str) -> Option<(String, String)> {
    let chars: Vec<(usize, char)> = piece.char_indices().collect();
    if chars.len() < 2 {
        return None;
    }
    let mid = chars.len() / 2;
    let lo = (mid / 2).max(1);
    let hi = ((chars.len() + mid) / 2).min(chars.len() - 1);
    let mut cut_idx = mid;
    let mut best_dist = usize::MAX;
    for idx in lo..=hi {
        if chars[idx].1.is_whitespace() {
            let dist = idx.abs_diff(mid);
            if dist < best_dist {
                best_dist = dist;
                cut_idx = idx;
            }
        }
    }
    let split_at = |idx: usize| -> Option<(String, String)> {
        let byte = chars[idx].0;
        let left = piece[..byte].trim();
        let right = piece[byte..].trim();
        if !left.is_empty() && !right.is_empty() {
            Some((left.to_owned(), right.to_owned()))
        } else {
            None
        }
    };
    split_at(cut_idx).or_else(|| split_at(mid))
}

/// Tokenize all pieces and recursively split any piece whose assembled Talker
/// prefill length (`6 + meta_codec_ids.len() + text_ids.len()`) exceeds
/// `max_prefill_tokens` (or whose prefill + `piece_max_frames` exceeds
/// `max_talker_positions`). Returns HTTP 400 (`SpeechError::BadRequest`) without
/// marking `EngineHealth` unhealthy if a single scalar char still cannot fit.
pub(crate) fn build_fitting_prompts(
    raw_pieces: &[String],
    resolved: &ResolvedVoiceLanguage,
    config: &Qwen3TtsConfig,
    tokenizer: &Qwen3TtsTokenizer,
    max_prefill_tokens: usize,
    max_talker_positions: usize,
) -> Result<Vec<NonStreamingPrompt>, SpeechError> {
    let mut stack: Vec<String> = raw_pieces.iter().rev().cloned().collect();
    let mut prompts = Vec::with_capacity(raw_pieces.len());

    while let Some(piece) = stack.pop() {
        let prompt = tokenizer
            .build_non_streaming_prompt(&piece, resolved, config)
            .map_err(|e| SpeechError::BadRequest {
                param: "input",
                message: format!("failed to tokenize speech piece: {e:#}"),
            })?;
        let prefill_len = 6usize
            .saturating_add(prompt.meta_codec_ids.len())
            .saturating_add(prompt.text_ids.len());
        let max_frames = piece_max_frames(prompt.text_ids.len()) as usize;
        if prefill_len <= max_prefill_tokens
            && prefill_len.saturating_add(max_frames) <= max_talker_positions
        {
            prompts.push(prompt);
            continue;
        }
        let Some((left, right)) = split_piece_utf8_half(&piece) else {
            return Err(SpeechError::BadRequest {
                param: "input",
                message: format!(
                    "speech piece expands to {prefill_len} Talker prefill tokens, exceeding the native limit of {max_prefill_tokens}"
                ),
            });
        };
        stack.push(right);
        stack.push(left);
    }

    Ok(prompts)
}

/// Send one PCM data chunk onto a bounded `mpsc::Sender` from the blocking
/// worker thread without holding `GpuTurn`, keeping at least 1 channel slot
/// strictly reserved for terminal error/panic delivery and waking immediately
/// on receiver drop, barge-in cancellation, or shutdown.
fn send_chunk_cancellable(
    tx: &mpsc::Sender<Result<SpeechChunk, SpeechError>>,
    mut item: Result<SpeechChunk, SpeechError>,
    is_cancelled: &impl Fn() -> bool,
) -> bool {
    loop {
        if is_cancelled() {
            return false;
        }
        // Preserve 1 dedicated terminal slot for guaranteed error delivery.
        if tx.capacity() <= 1 {
            if tx.is_closed() {
                return false;
            }
            std::thread::sleep(Duration::from_millis(1));
            continue;
        }
        match tx.try_send(item) {
            Ok(()) => return true,
            Err(mpsc::error::TrySendError::Closed(_)) => return false,
            Err(mpsc::error::TrySendError::Full(returned)) => {
                item = returned;
                std::thread::sleep(Duration::from_millis(1));
            }
        }
    }
}

/// Deliver a terminal error on `tx` using the reserved terminal slot so a full
/// PCM buffer can never silently drop an error and look like a clean EOF.
fn send_terminal_error(tx: &mpsc::Sender<Result<SpeechChunk, SpeechError>>, err: SpeechError) {
    match tx.try_send(Err(err)) {
        Ok(()) | Err(mpsc::error::TrySendError::Closed(_)) => {}
        Err(mpsc::error::TrySendError::Full(returned)) => {
            let _ = tx.blocking_send(returned);
        }
    }
}

/// Shared incremental PCM producer running on the serialized TTS worker thread.
/// Serves HTTP `/v1/audio/speech` (`wav` + streaming `pcm`) AND `/v1/realtime`
/// [`Synthesizer`] identically. Returns `true` if aborted by cancellation/shutdown.
#[allow(clippy::too_many_arguments)]
fn run_piece_task_with_runner(
    config: &Qwen3TtsConfig,
    task: &TtsPieceTask,
    gpu_turn: Option<&GpuTurn>,
    shutting_down: &AtomicBool,
    extra_cancelled: impl Fn() -> bool,
    health: &EngineHealth,
    totals: &EngineTotals,
    utterances_total: &AtomicU64,
    frames_total: &AtomicU64,
    truncations_total: &AtomicU64,
    mut run_piece: impl FnMut(
        &NonStreamingPrompt,
        &TtsSamplingParams,
        &mut dyn FnMut(&[i16]) -> bool,
    ) -> Result<(Vec<i16>, u32, bool), TtsError>,
) -> bool {
    let base_cancelled = || {
        task.cancelled.load(Ordering::Acquire)
            || task.chunk_tx.is_closed()
            || shutting_down.load(Ordering::Acquire)
    };
    let is_cancelled = || base_cancelled() || extra_cancelled();

    if base_cancelled() {
        if shutting_down.load(Ordering::Acquire) && !task.chunk_tx.is_closed() {
            send_terminal_error(
                &task.chunk_tx,
                SpeechError::Unavailable("qwen3-tts sidecar shutting down".into()),
            );
        }
        return true;
    }
    if let Some(reason) = health.reason() {
        send_terminal_error(&task.chunk_tx, SpeechError::Unavailable(reason));
        return false;
    }

    struct TotalsRetireGuard<'a> {
        totals: &'a EngineTotals,
        frames_total: &'a AtomicU64,
        codec_frames: u64,
    }
    impl Drop for TotalsRetireGuard<'_> {
        fn drop(&mut self) {
            self.totals.output(self.codec_frames as usize);
            self.totals.retired();
            self.frames_total
                .fetch_add(self.codec_frames, Ordering::Relaxed);
        }
    }

    totals.admitted(task.prompts.len(), 0);
    let mut guard = TotalsRetireGuard {
        totals,
        frames_total,
        codec_frames: 0,
    };

    let g = &config.generation;
    let mut cancelled = false;
    let mut task_err: Option<SpeechError> = None;

    for (local_idx, prompt) in task.prompts.iter().enumerate() {
        if is_cancelled() {
            tracing::debug!(
                piece_index = task.piece_index_offset + local_idx,
                total_pieces = task.prompts.len(),
                "aborting Qwen3-TTS synthesis between pieces because caller cancelled or shutdown started"
            );
            cancelled = true;
            break;
        }

        let piece_idx = task.piece_index_offset.saturating_add(local_idx);
        let piece_tokens = prompt.text_ids.len();
        let max_frames = piece_max_frames(piece_tokens);

        let piece_seed = task
            .base_seed
            .wrapping_mul(0x9e3779b97f4a7c15)
            .wrapping_add((piece_idx as u64).wrapping_add(1));

        let sampling = TtsSamplingParams {
            do_sample: u32::from(g.do_sample),
            temperature: g.temperature,
            top_k: g.top_k,
            top_p: g.top_p,
            repetition_penalty: g.repetition_penalty,
            subtalker_do_sample: u32::from(g.subtalker_dosample),
            subtalker_temperature: g.subtalker_temperature,
            subtalker_top_k: g.subtalker_top_k,
            subtalker_top_p: g.subtalker_top_p,
            min_new_tokens: 2,
            max_frames,
            utterance_seed: piece_seed,
        };

        // On 2-card TP2, take the shared GpuTurn per piece via `acquire_sidecar_turn`
        // so native TTS CUDA calls fail closed if no primary paired scheduler ever
        // attached or once the primary turn closes, and never race with paired peer
        // pushes while letting the primary scheduler interleave between pieces.
        // Only the worker owns this engine. Each checkpoint is synchronous and
        // drained, so the scheduler can run without disturbing piece-local state.
        let mut turn = match acquire_sidecar_turn(gpu_turn) {
            Ok(turn) => turn,
            Err(err) => {
                if is_cancelled() && gpu_turn.is_some_and(GpuTurn::is_closed) {
                    tracing::debug!(
                        piece_index = piece_idx,
                        "aborting Qwen3-TTS piece after closed GpuTurn during cancel/shutdown"
                    );
                    cancelled = true;
                    break;
                }
                let reason = format!("{err:#}");
                health.record_failure(reason.clone());
                task_err = Some(SpeechError::Unavailable(reason));
                break;
            }
        };
        if is_cancelled() {
            drop(turn);
            tracing::debug!(
                piece_index = piece_idx,
                total_pieces = task.prompts.len(),
                "aborting Qwen3-TTS synthesis after GpuTurn wait because caller cancelled or shutdown started"
            );
            cancelled = true;
            break;
        }

        let mut turn_closed: Option<String> = None;
        // Credit the piece with its first audio, even if a later tile fails or is cancelled.
        let mut pending_text_tokens = piece_tokens as u64;
        let piece_res = run_piece(prompt, &sampling, &mut |pcm| {
            drop(turn.take());
            if !pcm.is_empty() {
                let frames = (pcm.len() / cuteafd_ffi::tts::TTS_SAMPLES_PER_FRAME) as u64;
                let chunk = SpeechChunk {
                    pcm_i16: pcm.to_vec(),
                    sample_rate: SPEECH_SAMPLE_RATE,
                    text_tokens: std::mem::take(&mut pending_text_tokens),
                    codec_frames: frames,
                    hit_max_frames: false,
                };
                guard.codec_frames = guard.codec_frames.saturating_add(frames);
                if !send_chunk_cancellable(&task.chunk_tx, Ok(chunk), &is_cancelled) {
                    cancelled = true;
                    return false;
                }
            }
            cancelled = is_cancelled();
            if cancelled {
                return false;
            }
            match acquire_sidecar_turn(gpu_turn) {
                Ok(next) => {
                    turn = next;
                }
                Err(err) => {
                    if is_cancelled() && gpu_turn.is_some_and(GpuTurn::is_closed) {
                        cancelled = true;
                    } else {
                        turn_closed = Some(format!("{err:#}"));
                    }
                    return false;
                }
            }
            cancelled = is_cancelled();
            !cancelled
        });
        // Release GpuTurn immediately before emitting PCM chunks over channels.
        drop(turn);

        if cancelled {
            break;
        }
        if let Some(reason) = turn_closed {
            health.record_failure(reason.clone());
            task_err = Some(SpeechError::Unavailable(reason));
            break;
        }
        match piece_res {
            Ok((pcm_piece, frames, hit_max)) => {
                if hit_max {
                    truncations_total.fetch_add(1, Ordering::Relaxed);
                    tracing::warn!(
                        piece_index = piece_idx,
                        total_pieces = task.prompts.len(),
                        piece_text_tokens = piece_tokens,
                        max_frames,
                        speaker = %task.speaker,
                        language = %task.language_name,
                        "qwen3-tts piece reached max_frames cap without EOS; truncating cleanly"
                    );
                }
                guard.codec_frames = guard.codec_frames.saturating_add(u64::from(frames));
                let chunk = SpeechChunk {
                    pcm_i16: pcm_piece,
                    sample_rate: SPEECH_SAMPLE_RATE,
                    text_tokens: pending_text_tokens,
                    codec_frames: u64::from(frames),
                    hit_max_frames: hit_max,
                };
                if !send_chunk_cancellable(&task.chunk_tx, Ok(chunk), &is_cancelled) {
                    cancelled = true;
                    break;
                }
            }
            Err(TtsError::InvalidInput(msg)) => {
                task_err = Some(SpeechError::BadRequest {
                    param: "input",
                    message: format!("invalid Qwen3-TTS synthesis input: {msg}"),
                });
                break;
            }
            Err(TtsError::Evicted(msg)) => {
                // Elastic VMM preemption for urgent primary KV reclaim: keep
                // EngineHealth healthy so subsequent requests cleanly reload.
                task_err = Some(SpeechError::Evicted(msg));
                break;
            }
            Err(other) => {
                let reason = format!("qwen3-tts CUDA synthesis fault: {other}");
                tracing::error!(%reason);
                health.record_failure(reason.clone());
                task_err = Some(SpeechError::Unavailable(reason));
                break;
            }
        }
    }

    drop(guard);

    if let Some(err) = task_err {
        send_terminal_error(&task.chunk_tx, err);
        return false;
    }
    if cancelled {
        if shutting_down.load(Ordering::Acquire) && !task.chunk_tx.is_closed() {
            send_terminal_error(
                &task.chunk_tx,
                SpeechError::Unavailable("qwen3-tts sidecar shutting down".into()),
            );
        }
        return true;
    }
    if task.count_utterance_on_complete {
        utterances_total.fetch_add(1, Ordering::Relaxed);
    }
    false
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn synthesize_utterance_with_runner(
    config: &Qwen3TtsConfig,
    tokenizer: &Qwen3TtsTokenizer,
    default_voice: &str,
    request: &ValidatedSpeechRequest,
    base_seed: u64,
    max_prefill_tokens: usize,
    max_talker_positions: usize,
    gpu_turn: Option<&GpuTurn>,
    is_cancelled: impl Fn() -> bool,
    health: &EngineHealth,
    totals: &EngineTotals,
    utterances_total: &AtomicU64,
    frames_total: &AtomicU64,
    truncations_total: &AtomicU64,
    mut run_piece: impl FnMut(
        &NonStreamingPrompt,
        &TtsSamplingParams,
    ) -> Result<(Vec<i16>, u32, bool), TtsError>,
) -> Result<SpeechOutput, SpeechError> {
    let resolved = config
        .resolve_voice_and_language(
            request.voice.as_deref(),
            request.language.as_deref(),
            default_voice,
        )
        .map_err(|err| {
            let msg = format!("{err:#}");
            let param = if msg.contains("language") {
                "language"
            } else {
                "voice"
            };
            SpeechError::BadRequest {
                param,
                message: msg,
            }
        })?;
    let raw_pieces = split_text_into_pieces(&request.input, MAX_PIECE_CHARS);
    if raw_pieces.is_empty() {
        return Err(SpeechError::BadRequest {
            param: "input",
            message: "input produced zero synthesizable text pieces".into(),
        });
    }
    let prompts = build_fitting_prompts(
        &raw_pieces,
        &resolved,
        config,
        tokenizer,
        max_prefill_tokens,
        max_talker_positions,
    )?;

    let (chunk_tx, mut chunk_rx) = mpsc::channel(prompts.len().max(1) + 2);
    let shutting_down = AtomicBool::new(false);
    let sem = Arc::new(Semaphore::new(1));
    let permit = sem.try_acquire_owned().unwrap();
    let task = TtsPieceTask {
        prompts,
        speaker: resolved.speaker,
        language_name: resolved.language_name,
        base_seed,
        piece_index_offset: 0,
        cancelled: Arc::new(AtomicBool::new(false)),
        chunk_tx,
        count_utterance_on_complete: true,
        _permit: permit,
    };

    let cancelled_observed = run_piece_task_with_runner(
        config,
        &task,
        gpu_turn,
        &shutting_down,
        is_cancelled,
        health,
        totals,
        utterances_total,
        frames_total,
        truncations_total,
        |prompt, sampling, _| run_piece(prompt, sampling),
    );
    drop(task);

    let mut all_pcm = Vec::new();
    let mut total_text_tokens = 0u64;
    let mut total_codec_frames = 0u64;
    let mut any_hit_max = false;
    while let Ok(item) = chunk_rx.try_recv() {
        let chunk = item?;
        total_text_tokens += chunk.text_tokens;
        total_codec_frames += chunk.codec_frames;
        any_hit_max |= chunk.hit_max_frames;
        all_pcm.extend_from_slice(&chunk.pcm_i16);
    }
    if cancelled_observed {
        return Err(SpeechError::Unavailable(
            "speech request cancelled by client".into(),
        ));
    }
    Ok(SpeechOutput {
        pcm_i16: all_pcm,
        sample_rate: SPEECH_SAMPLE_RATE,
        text_tokens: total_text_tokens,
        codec_frames: total_codec_frames,
        hit_max_frames: any_hit_max,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_api::{
        gateway::next_audio_chunk,
        speech::{encode_raw_pcm16_le, encode_wav_pcm16_mono, SpeechFormat},
    };
    use std::path::Path;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn launcher_matches_cpu_plan_and_rejects_warm_owner_drift() {
        let ledger = required_cpu(&cuteafd_ffi::tts::TtsSpec {
            weight_bytes: cuteafd_ffi::tts::QWEN3_TTS_WEIGHT_BYTES,
            ..Default::default()
        })
        .unwrap();
        let planned = cuteafd_daemon_shared::cuteafd_loader_plan::plan::sidecar::qwen3_tts_native_ledger()
            .unwrap();
        assert_eq!(ledger.weights_bytes, planned.weights_bytes);
        assert_eq!(ledger.kv_bytes, planned.kv_bytes);
        assert_eq!(ledger.workspace_bytes, planned.workspace_bytes);
        assert_eq!(ledger.graphs_bytes, planned.graphs_bytes);
        assert_eq!(ledger.other_bytes, 0);

        let owners = owner_bytes(&planned).unwrap();
        let mut warm = ledger;
        warm.utterances += 1;
        check_owners(&owners, &warm, "warm").unwrap();
        warm.workspace_bytes -= 256;
        warm.kv_bytes += 256;
        assert!(check_owners(&owners, &warm, "warm").is_err());
        warm.graphs_bytes += 256;
        assert!(owner_bytes(&warm).is_err());
        warm.graphs_bytes = 0;
        warm.other_bytes += 256;
        assert!(owner_bytes(&warm).is_err());
    }

    fn write_byte_fallback_test_tokenizer(dir: &Path) {
        let mut vocab = serde_json::Map::new();
        let mut bs: Vec<u8> = (b'!'..=b'~')
            .chain(0xA1u8..=0xACu8)
            .chain(0xAEu8..=0xFFu8)
            .collect();
        let mut cs: Vec<u32> = bs.iter().map(|&b| u32::from(b)).collect();
        let mut n = 0u32;
        for b in 0u8..=255u8 {
            if !bs.contains(&b) {
                bs.push(b);
                cs.push(256 + n);
                n += 1;
            }
        }
        for (idx, &cp) in cs.iter().enumerate() {
            let ch = char::from_u32(cp).unwrap();
            vocab.insert(ch.to_string(), json!(idx as u64));
        }
        for (idx, tok) in [
            "as", "ass", "assi", "assis", "assist", "assista", "assistan",
        ]
        .iter()
        .enumerate()
        {
            vocab.insert((*tok).into(), json!(300 + idx as u64));
        }
        vocab.insert("assistant".into(), json!(77091));
        std::fs::write(
            dir.join("vocab.json"),
            serde_json::Value::Object(vocab).to_string(),
        )
        .unwrap();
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

    struct MockPieceEngine<F> {
        max_prefill: usize,
        max_pos: usize,
        dropped: Arc<AtomicBool>,
        handler: F,
    }

    impl<F> Drop for MockPieceEngine<F> {
        fn drop(&mut self) {
            self.dropped.store(true, Ordering::Release);
        }
    }

    impl<F> TtsPieceEngine for MockPieceEngine<F>
    where
        F: FnMut(&NonStreamingPrompt, &TtsSamplingParams) -> Result<(Vec<i16>, u32, bool), TtsError>
            + Send
            + 'static,
    {
        fn max_prefill_tokens(&self) -> usize {
            self.max_prefill
        }
        fn max_talker_positions(&self) -> usize {
            self.max_pos
        }
        fn synthesize_piece(
            &mut self,
            prompt: &NonStreamingPrompt,
            _config: &Qwen3TtsConfig,
            sampling: &TtsSamplingParams,
            _checkpoint: &mut dyn FnMut(&[i16]) -> bool,
        ) -> Result<(Vec<i16>, u32, bool), TtsError> {
            (self.handler)(prompt, sampling)
        }
    }

    async fn spawn_mock_sidecar<F>(
        owner_name: &str,
        gpu_turn: Option<Arc<GpuTurn>>,
        dropped: Arc<AtomicBool>,
        handler: F,
    ) -> RunningTtsSidecar
    where
        F: FnMut(&NonStreamingPrompt, &TtsSamplingParams) -> Result<(Vec<i16>, u32, bool), TtsError>
            + Send
            + 'static,
    {
        let dir = tempfile::tempdir().unwrap();
        write_byte_fallback_test_tokenizer(dir.path());
        let tok = Arc::new(Qwen3TtsTokenizer::from_snapshot(dir.path()).unwrap());
        let cfg = Arc::new(Qwen3TtsConfig::custom_voice_0b6_default());
        let spec = InProcessTtsSidecarSpec {
            snapshot: dir.path().to_path_buf(),
            model_id: crate::config::DEFAULT_TTS_MODEL_ID.into(),
            aliases: vec!["qwen3-tts".into(), "tts-1".into()],
            device: 0,
            launcher_owner_bytes: None,
            default_voice: crate::config::DEFAULT_TTS_VOICE.into(),
            native_lib: PathBuf::from("/nonexistent"),
            gpu_turn,
        };
        let owner = owner_name.to_owned();
        let owner_for_acct = owner.clone();
        spawn_tts_sidecar_with_engine(spec, cfg, tok, owner, move || {
            Ok(WorkerBootOutput {
                engine: MockPieceEngine {
                    max_prefill: 512,
                    max_pos: 4096,
                    dropped,
                    handler,
                },
                accounting: SidecarOwnerAccounting {
                    sidecar: owner_for_acct,
                    device: 0,
                    weights_bytes: 1024,
                    kv_bytes: 512,
                    workspace_bytes: 256,
                    graphs_bytes: 0,
                    graphs_resident_bytes: Some((0, 0)),
                    graph_namespace: None,
                    other_bytes: 0,
                    pool_tokens: 4096,
                    served_context: 4096,
                    ..Default::default()
                },
                omitted_encoder_tensors: 0,
                omitted_encoder_mib: 0,
            })
        })
        .await
        .expect("mock TTS sidecar must boot cleanly")
    }

    #[test]
    fn oversized_tokenized_piece_splits_recursively_on_utf8_boundaries_and_preserves_health() {
        let dir = tempfile::tempdir().unwrap();
        write_byte_fallback_test_tokenizer(dir.path());
        let tok = Qwen3TtsTokenizer::from_snapshot(dir.path()).unwrap();
        let cfg = Qwen3TtsConfig::custom_voice_0b6_default();

        let emoji_input = "😀".repeat(200);
        assert!(emoji_input.chars().count() <= MAX_PIECE_CHARS);
        let req = ValidatedSpeechRequest {
            model: "qwen3-tts".into(),
            input: emoji_input,
            voice: Some("vivian".into()),
            response_format: SpeechFormat::Wav,
            language: Some("english".into()),
        };

        let health = EngineHealth::new();
        let totals = EngineTotals::new();
        let utterances = AtomicU64::new(0);
        let frames = AtomicU64::new(0);
        let truncs = AtomicU64::new(0);
        let mut seen_prefill_lens = Vec::new();
        let mut total_text_toks = 0usize;

        let out = synthesize_utterance_with_runner(
            &cfg,
            &tok,
            "vivian",
            &req,
            42,
            512,
            4096,
            None,
            || false,
            &health,
            &totals,
            &utterances,
            &frames,
            &truncs,
            |prompt, _sampling| {
                assert!(
                    prompt.prefill_len <= 512,
                    "prompt prefill_len {} must not exceed 512",
                    prompt.prefill_len
                );
                seen_prefill_lens.push(prompt.prefill_len);
                total_text_toks += prompt.text_ids.len();
                Ok((vec![1i16, 2i16], 1, false))
            },
        )
        .unwrap();

        assert!(
            seen_prefill_lens.len() >= 2,
            "811-token emoji piece must split recursively into >=2 sub-pieces"
        );
        assert_eq!(total_text_toks, 800);
        assert_eq!(out.text_tokens, 800);
        assert!(health.is_healthy());

        let tiny_req = ValidatedSpeechRequest {
            model: "qwen3-tts".into(),
            input: "😀".into(),
            voice: Some("vivian".into()),
            response_format: SpeechFormat::Wav,
            language: Some("english".into()),
        };
        let err = synthesize_utterance_with_runner(
            &cfg,
            &tok,
            "vivian",
            &tiny_req,
            42,
            12,
            4096,
            None,
            || false,
            &health,
            &totals,
            &utterances,
            &frames,
            &truncs,
            |_, _| panic!("native runner must not be called for unsplittable oversized piece"),
        )
        .unwrap_err();
        assert!(matches!(err, SpeechError::BadRequest { param: "input", .. }));
        assert!(
            health.is_healthy(),
            "400 BadRequest on oversized prefill must never mark sidecar unhealthy"
        );
    }

    #[test]
    fn cancellation_skips_remaining_pieces_without_poisoning_health() {
        let dir = tempfile::tempdir().unwrap();
        write_byte_fallback_test_tokenizer(dir.path());
        let tok = Qwen3TtsTokenizer::from_snapshot(dir.path()).unwrap();
        let cfg = Qwen3TtsConfig::custom_voice_0b6_default();

        let long_input = format!(
            "{}. {}. {}.",
            "alpha beta gamma delta epsilon".repeat(5),
            "zeta eta theta iota kappa".repeat(5),
            "lambda mu nu xi omicron".repeat(5)
        );
        let req = ValidatedSpeechRequest {
            model: "qwen3-tts".into(),
            input: long_input,
            voice: Some("vivian".into()),
            response_format: SpeechFormat::Wav,
            language: Some("english".into()),
        };

        let health = EngineHealth::new();
        let totals = EngineTotals::new();
        let utterances = AtomicU64::new(0);
        let frames = AtomicU64::new(0);
        let truncs = AtomicU64::new(0);
        let client_gone = AtomicBool::new(false);
        let native_calls = AtomicUsize::new(0);

        let err = synthesize_utterance_with_runner(
            &cfg,
            &tok,
            "vivian",
            &req,
            7,
            512,
            4096,
            None,
            || client_gone.load(Ordering::Relaxed),
            &health,
            &totals,
            &utterances,
            &frames,
            &truncs,
            |_prompt, _sampling| {
                native_calls.fetch_add(1, Ordering::SeqCst);
                client_gone.store(true, Ordering::Relaxed);
                Ok((vec![0i16; 4], 1, false))
            },
        )
        .unwrap_err();

        assert!(matches!(err, SpeechError::Unavailable(_)));
        assert_eq!(
            native_calls.load(Ordering::SeqCst),
            1,
            "must stop after the in-flight piece once caller disconnects"
        );
        assert!(
            health.is_healthy(),
            "client disconnect must never mark engine unhealthy"
        );
        assert_eq!(utterances.load(Ordering::Relaxed), 0);
        assert_eq!(frames.load(Ordering::Relaxed), 1);

        let (tx, rx) = oneshot::channel::<Result<SpeechOutput, SpeechError>>();
        assert!(!tx.is_closed());
        drop(rx);
        assert!(tx.is_closed());
    }

    #[test]
    fn grouped_turn_cancellation_stops_after_partial_audio_without_fault() {
        check_grouped_turn_delivery(true);
    }

    #[test]
    fn grouped_turn_credits_text_only_on_first_audio_tile() {
        check_grouped_turn_delivery(false);
    }

    fn check_grouped_turn_delivery(cancel_after_first: bool) {
        let cfg = Qwen3TtsConfig::custom_voice_0b6_default();
        let turn = GpuTurn::new();
        let sched = turn.scheduler().unwrap();
        let health = EngineHealth::new();
        let frames = AtomicU64::new(0);
        let utterances = AtomicU64::new(0);
        let (chunk_tx, mut rx) = mpsc::channel(3);
        let task = TtsPieceTask {
            prompts: vec![NonStreamingPrompt {
                role_ids: [151644, 77091, 198],
                meta_codec_ids: vec![],
                text_ids: vec![1],
                prefill_len: 7,
            }],
            speaker: "vivian".into(),
            language_name: "english".into(),
            base_seed: 1,
            piece_index_offset: 0,
            cancelled: Arc::new(AtomicBool::new(false)),
            chunk_tx,
            count_utterance_on_complete: true,
            _permit: Arc::new(Semaphore::new(1)).try_acquire_owned().unwrap(),
        };
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .unwrap();
        let (done_tx, done_rx) = oneshot::channel::<bool>();
        std::thread::scope(|s| {
            let turn_ref = &turn;
            let cfg_ref = &cfg;
            let task_ref = &task;
            let health_ref = &health;
            let utterances_ref = &utterances;
            let frames_ref = &frames;
            let rx_ref = &mut rx;
            s.spawn(move || {
                let ok = run_piece_task_with_runner(
                    cfg_ref,
                    task_ref,
                    Some(turn_ref),
                    &AtomicBool::new(false),
                    || false,
                    health_ref,
                    &EngineTotals::new(),
                    utterances_ref,
                    frames_ref,
                    &AtomicU64::new(0),
                    |_, _, checkpoint| {
                        assert!(checkpoint(&[]));
                        let tile = vec![7; 16 * cuteafd_ffi::tts::TTS_SAMPLES_PER_FRAME];
                        assert!(checkpoint(&tile));
                        let first = rx_ref.try_recv().unwrap().unwrap();
                        assert_eq!(first.pcm_i16, tile);
                        assert_eq!(first.text_tokens, 1);
                        if cancel_after_first {
                            task_ref.cancelled.store(true, Ordering::Release);
                            assert!(!checkpoint(&[]));
                            return Ok((vec![], 0, false));
                        }
                        assert!(checkpoint(&tile));
                        assert_eq!(rx_ref.try_recv().unwrap().unwrap().text_tokens, 0);
                        Ok((vec![7; cuteafd_ffi::tts::TTS_SAMPLES_PER_FRAME], 1, false))
                    },
                );
                let _ = done_tx.send(ok);
            });
            assert_eq!(
                rt.block_on(sched.idle(async { done_rx.await.unwrap() }))
                    .unwrap(),
                cancel_after_first
            );
        });
        drop(sched);
        if !cancel_after_first {
            let tail = rx.try_recv().unwrap().unwrap();
            assert_eq!(tail.text_tokens, 0);
            assert_eq!(tail.codec_frames, 1);
        }
        assert!(rx.try_recv().is_err());
        assert!(health.is_healthy());
        assert_eq!(
            frames.load(Ordering::Relaxed),
            if cancel_after_first { 16 } else { 33 }
        );
        assert_eq!(
            utterances.load(Ordering::Relaxed),
            u64::from(!cancel_after_first)
        );
    }

    #[test]
    fn gpu_turn_closed_refuses_cuda_work_and_marks_sidecar_unavailable() {
        let dir = tempfile::tempdir().unwrap();
        write_byte_fallback_test_tokenizer(dir.path());
        let tok = Qwen3TtsTokenizer::from_snapshot(dir.path()).unwrap();
        let cfg = Qwen3TtsConfig::custom_voice_0b6_default();

        let turn = Arc::new(GpuTurn::new());
        {
            let _sched = turn.scheduler().unwrap();
        }
        let req = ValidatedSpeechRequest {
            model: "qwen3-tts".into(),
            input: "Hello.".into(),
            voice: Some("vivian".into()),
            response_format: SpeechFormat::Wav,
            language: Some("english".into()),
        };
        let health = EngineHealth::new();
        let totals = EngineTotals::new();
        let utterances = AtomicU64::new(0);
        let frames = AtomicU64::new(0);
        let truncs = AtomicU64::new(0);

        let err = synthesize_utterance_with_runner(
            &cfg,
            &tok,
            "vivian",
            &req,
            1,
            512,
            4096,
            Some(&turn),
            || false,
            &health,
            &totals,
            &utterances,
            &frames,
            &truncs,
            |_, _| panic!("native runner must not execute when TP2 GpuTurn is closed"),
        )
        .unwrap_err();
        assert!(matches!(err, SpeechError::Unavailable(_)));
        assert!(!health.is_healthy());
    }

    #[test]
    fn gpu_turn_unattached_refuses_cuda_work_and_marks_sidecar_unavailable() {
        let dir = tempfile::tempdir().unwrap();
        write_byte_fallback_test_tokenizer(dir.path());
        let tok = Qwen3TtsTokenizer::from_snapshot(dir.path()).unwrap();
        let cfg = Qwen3TtsConfig::custom_voice_0b6_default();

        // Paired turn installed without any primary SchedulerTurn attached:
        // acquire_sidecar_turn must fail closed immediately without touching CUDA.
        let turn = Arc::new(GpuTurn::new());
        assert!(!turn.is_scheduler_attached());
        let req = ValidatedSpeechRequest {
            model: "qwen3-tts".into(),
            input: "Hello.".into(),
            voice: Some("vivian".into()),
            response_format: SpeechFormat::Wav,
            language: Some("english".into()),
        };
        let health = EngineHealth::new();
        let totals = EngineTotals::new();
        let utterances = AtomicU64::new(0);
        let frames = AtomicU64::new(0);
        let truncs = AtomicU64::new(0);

        let err = synthesize_utterance_with_runner(
            &cfg,
            &tok,
            "vivian",
            &req,
            1,
            512,
            4096,
            Some(&turn),
            || false,
            &health,
            &totals,
            &utterances,
            &frames,
            &truncs,
            |_, _| panic!("native runner must not execute when TP2 GpuTurn is unattached"),
        )
        .unwrap_err();
        match err {
            SpeechError::Unavailable(msg) => {
                assert!(msg.contains("never attached"), "unexpected message: {msg}");
            }
            other => panic!("expected Unavailable, got {other:?}"),
        }
        assert!(!health.is_healthy());
    }

    #[test]
    fn cancellation_during_blocked_gpu_turn_wait_skips_cuda_and_retires_totals() {
        let dir = tempfile::tempdir().unwrap();
        write_byte_fallback_test_tokenizer(dir.path());
        let tok = Qwen3TtsTokenizer::from_snapshot(dir.path()).unwrap();
        let cfg = Qwen3TtsConfig::custom_voice_0b6_default();

        let turn = Arc::new(GpuTurn::new());
        let sched = turn.scheduler().unwrap();

        let req = ValidatedSpeechRequest {
            model: "qwen3-tts".into(),
            input: "Hello.".into(),
            voice: Some("vivian".into()),
            response_format: SpeechFormat::Wav,
            language: Some("english".into()),
        };

        let health = Arc::new(EngineHealth::new());
        let totals = Arc::new(EngineTotals::new());
        let utterances = Arc::new(AtomicU64::new(0));
        let frames = Arc::new(AtomicU64::new(0));
        let truncs = Arc::new(AtomicU64::new(0));
        let client_gone = Arc::new(AtomicBool::new(false));
        let cancel_checks = Arc::new(AtomicUsize::new(0));
        let native_calls = Arc::new(AtomicUsize::new(0));

        let worker = {
            let turn = turn.clone();
            let health = health.clone();
            let totals = totals.clone();
            let utterances = utterances.clone();
            let frames = frames.clone();
            let truncs = truncs.clone();
            let client_gone = client_gone.clone();
            let cancel_checks = cancel_checks.clone();
            let native_calls = native_calls.clone();
            std::thread::spawn(move || {
                synthesize_utterance_with_runner(
                    &cfg,
                    &tok,
                    "vivian",
                    &req,
                    11,
                    512,
                    4096,
                    Some(&turn),
                    || {
                        cancel_checks.fetch_add(1, Ordering::SeqCst);
                        client_gone.load(Ordering::Acquire)
                    },
                    &health,
                    &totals,
                    &utterances,
                    &frames,
                    &truncs,
                    |_, _| {
                        native_calls.fetch_add(1, Ordering::SeqCst);
                        panic!("CUDA runner must not execute when cancelled during GpuTurn wait")
                    },
                )
            })
        };

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while turn.media_waiting() == 0 {
            assert!(
                !worker.is_finished(),
                "TTS worker exited before queueing on GpuTurn::media()"
            );
            assert!(
                std::time::Instant::now() < deadline,
                "TTS worker did not queue on GpuTurn::media()"
            );
            std::thread::yield_now();
        }
        assert_eq!(cancel_checks.load(Ordering::SeqCst), 1);
        client_gone.store(true, Ordering::Release);

        sched.offer().unwrap();

        let err = worker.join().unwrap().unwrap_err();
        assert!(matches!(err, SpeechError::Unavailable(_)));
        assert_eq!(cancel_checks.load(Ordering::SeqCst), 2);
        assert_eq!(native_calls.load(Ordering::SeqCst), 0);
        assert!(health.is_healthy());
        assert_eq!(totals.active(), 0);
        let snap = totals.snapshot();
        assert_eq!(snap["requests_admitted"], 1);
        assert_eq!(snap["requests_retired"], 1);
        assert_eq!(utterances.load(Ordering::Relaxed), 0);
        assert_eq!(frames.load(Ordering::Relaxed), 0);
        assert!(sched.check().is_ok());
    }

    #[tokio::test]
    async fn shared_producer_streams_pcm_incrementally_before_next_sentence_and_preserves_wav() {
        let dropped = Arc::new(AtomicBool::new(false));
        let piece_idx = Arc::new(AtomicUsize::new(0));
        let (p1_entered_tx, p1_entered_rx) = std::sync::mpsc::channel::<()>();
        let (p1_release_tx, p1_release_rx) = std::sync::mpsc::channel::<()>();
        let p1_release = Arc::new(Mutex::new(Some(p1_release_rx)));
        let p1_entered = Arc::new(Mutex::new(Some(p1_entered_tx)));
        let piece_idx_c = piece_idx.clone();

        let running = spawn_mock_sidecar("qwen3-tts-test-stream", None, dropped.clone(), move |_prompt, _| {
            let idx = piece_idx_c.fetch_add(1, Ordering::SeqCst);
            if idx == 1 {
                if let Some(tx) = p1_entered.lock().unwrap().take() {
                    let _ = tx.send(());
                }
                if let Some(rx) = p1_release.lock().unwrap().take() {
                    let _ = rx.recv_timeout(Duration::from_secs(10));
                }
            }
            let tag = (idx as i16 + 1) * 100;
            Ok((vec![tag; 480], 1, false))
        })
        .await;

        let backend = running.backend();
        let stats_fn = running.entry().stats.expect("stats provider");

        // 1. Streaming PCM yields chunk 0 BEFORE sentence 1 finishes!
        let mut rx = backend
            .synthesize_stream(ValidatedSpeechRequest {
                model: "qwen3-tts".into(),
                input: "First sentence. Second sentence.".into(),
                voice: Some("alloy".into()),
                response_format: SpeechFormat::Pcm,
                language: Some("english".into()),
            })
            .await
            .unwrap();

        let chunk0 = tokio::time::timeout(Duration::from_secs(5), rx.recv())
            .await
            .expect("chunk 0 must arrive before sentence 1 is released")
            .unwrap()
            .unwrap();
        assert_eq!(chunk0.pcm_i16, vec![100i16; 480]);
        assert_eq!(chunk0.codec_frames, 1);

        // Confirm worker is now blocked inside piece 1 before releasing it.
        p1_entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("worker must have started sentence 1");
        p1_release_tx.send(()).unwrap();

        let chunk1 = tokio::time::timeout(Duration::from_secs(5), rx.recv())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(chunk1.pcm_i16, vec![200i16; 480]);
        assert!(rx.recv().await.is_none());

        let stats = stats_fn();
        assert_eq!(stats["utterances_total"], 1);
        assert_eq!(stats["frames_generated_total"], 2);
        assert_eq!(stats["totals"]["requests_admitted"], 1);
        assert_eq!(stats["totals"]["requests_retired"], 1);
        assert_eq!(stats["memory"]["other_bytes"], 0);

        // 2. Buffered WAV returns exact RIFF header + full payload and increments stats.
        let wav_out = backend
            .synthesize(ValidatedSpeechRequest {
                model: "qwen3-tts".into(),
                input: "Single buffered sentence.".into(),
                voice: Some("ballad".into()),
                response_format: SpeechFormat::Wav,
                language: None,
            })
            .await
            .unwrap();
        assert_eq!(wav_out.pcm_i16, vec![300i16; 480]);
        let wav = encode_wav_pcm16_mono(&wav_out.pcm_i16, wav_out.sample_rate);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(wav.len(), 44 + 480 * 2);

        let stats2 = stats_fn();
        assert_eq!(stats2["utterances_total"], 2);
        assert_eq!(stats2["totals"]["requests_admitted"], 2);
        assert_eq!(stats2["totals"]["requests_retired"], 2);

        running.shutdown().await;
        assert!(dropped.load(Ordering::Acquire));
    }

    #[tokio::test]
    async fn realtime_synthesizer_streams_before_eos_maps_voices_and_cancels_cleanly_on_barge_in() {
        let dropped = Arc::new(AtomicBool::new(false));
        let seen_speakers: Arc<Mutex<Vec<i32>>> = Arc::new(Mutex::new(Vec::new()));
        let calls = Arc::new(AtomicUsize::new(0));
        let seen_speakers_c = seen_speakers.clone();
        let calls_c = calls.clone();

        let running = spawn_mock_sidecar("qwen3-tts-test-rt", None, dropped.clone(), move |prompt, _| {
            let n = calls_c.fetch_add(1, Ordering::SeqCst);
            // Speaker ID is always the final entry of `meta_codec_ids`.
            seen_speakers_c
                .lock()
                .unwrap()
                .push(*prompt.meta_codec_ids.last().unwrap());
            let sample_val = (n as i16 + 1) * 10;
            // 480 samples = 20 ms at 24 kHz
            Ok((vec![sample_val; 480], 1, false))
        })
        .await;

        let synth = running.synthesizer();
        let entry = running.entry();
        assert!(
            entry.tts_synthesizer.is_some(),
            "SidecarEntry must carry in-process Synthesizer"
        );

        // 1. Multi-sentence incremental streaming BEFORE LLM EOS (`text_tx` stays open!).
        let (text_tx, text_rx) = mpsc::channel(16);
        let (_cancel_tx, cancel_rx) = watch::channel(false);
        let mut stream = synth
            .synthesize_stream(
                SynthesisRequest {
                    generation_id: 7,
                    voice: Some("ballad".into()), // maps to ryan (3061)
                    language: None,
                    format: "pcm16".into(),
                },
                text_rx,
                cancel_rx,
            )
            .await
            .unwrap();

        // 1. Multi-sentence incremental streaming BEFORE LLM EOS (`text_tx` stays open!),
        // including a period-terminated delta with NO trailing space (flushed via bounded
        // lookahead idle timer) AND a split hostname ("api." + "example.com") sent
        // back-to-back without splitting!
        text_tx.send("First sentence.".into()).await.unwrap();
        // Chunk 0 MUST arrive promptly via bounded idle-flush while `text_tx` stays open!
        let c0 = tokio::time::timeout(Duration::from_secs(5), next_audio_chunk(&mut stream))
            .await
            .expect("period-terminated delta must flush audio before LLM EOS")
            .unwrap()
            .unwrap();
        assert_eq!(c0.generation_id, 7);
        assert_eq!(c0.seq, 0);
        assert_eq!(c0.duration_ms, 20);
        assert_eq!(c0.bytes, encode_raw_pcm16_le(&vec![10i16; 480]));

        // Hostname split across immediate deltas stays intact as a single piece!
        text_tx.send("Visit api.".into()).await.unwrap();
        text_tx.send("example.com now!".into()).await.unwrap();
        let c1 = tokio::time::timeout(Duration::from_secs(5), next_audio_chunk(&mut stream))
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(c1.generation_id, 7);
        assert_eq!(c1.seq, 1);
        assert_eq!(c1.bytes, encode_raw_pcm16_le(&vec![20i16; 480]));

        // Close LLM input -> stream ends cleanly.
        drop(text_tx);
        assert!(next_audio_chunk(&mut stream).await.is_none());
        assert_eq!(*seen_speakers.lock().unwrap(), vec![3061, 3061]);

        let stats_fn = entry.stats.as_ref().unwrap();
        assert_eq!(stats_fn()["utterances_total"], 1);

        // 2. Unsupported output format and unknown voice fail cleanly without poisoning health.
        let (_, rx_bad_fmt) = mpsc::channel(4);
        let (_, cancel_bad_fmt) = watch::channel(false);
        let bad_fmt = synth
            .synthesize_stream(
                SynthesisRequest {
                    generation_id: 8,
                    voice: Some("alloy".into()),
                    language: None,
                    format: "mp3".into(),
                },
                rx_bad_fmt,
                cancel_bad_fmt,
            )
            .await
            .err()
            .expect("mp3 must be rejected");
        assert_eq!(bad_fmt.param.as_deref(), Some("output_audio_format"));

        let (_, rx_bad_voice) = mpsc::channel(4);
        let (_, cancel_bad_voice) = watch::channel(false);
        let bad_voice = synth
            .synthesize_stream(
                SynthesisRequest {
                    generation_id: 9,
                    voice: Some("unknown_voice_xyz".into()),
                    language: None,
                    format: "pcm16".into(),
                },
                rx_bad_voice,
                cancel_bad_voice,
            )
            .await
            .err()
            .expect("unknown voice must be rejected");
        assert_eq!(bad_voice.param.as_deref(), Some("voice"));
        assert!(entry.health.reason().is_none());

        // 3. Barge-in cancellation stops remaining sentences promptly & emits zero stale chunks.
        let (text_tx2, text_rx2) = mpsc::channel(16);
        let (cancel_tx2, cancel_rx2) = watch::channel(false);
        let mut stream2 = synth
            .synthesize_stream(
                SynthesisRequest {
                    generation_id: 10,
                    voice: Some("marin".into()), // maps to vivian (3065)
                    language: None,
                    format: "pcm16".into(),
                },
                text_rx2,
                cancel_rx2,
            )
            .await
            .unwrap();
        text_tx2.send("Barge sentence one! ".into()).await.unwrap();
        let b0 = tokio::time::timeout(Duration::from_secs(5), next_audio_chunk(&mut stream2))
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(b0.generation_id, 10);
        assert_eq!(b0.seq, 0);

        // Flip cancel before sending more sentences -> remaining work never executes!
        cancel_tx2.send(true).unwrap();
        let calls_at_cancel = calls.load(Ordering::SeqCst);
        let _ = text_tx2
            .send("Should never be synthesized. Nor this.".into())
            .await;
        drop(text_tx2);
        assert!(
            tokio::time::timeout(Duration::from_secs(5), next_audio_chunk(&mut stream2))
                .await
                .unwrap()
                .is_none(),
            "cancelled stream must terminate without emitting stale chunks"
        );
        assert_eq!(
            calls.load(Ordering::SeqCst),
            calls_at_cancel,
            "barge-in cancel must prevent synthesizing subsequent sentences"
        );
        // Cancelled turn must NOT bump utterances_total and must retire totals cleanly.
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while stats_fn()["totals"]["requests_retired"] != stats_fn()["totals"]["requests_admitted"]
        {
            assert!(
                std::time::Instant::now() < deadline,
                "cancelled turn totals did not retire: {}",
                stats_fn()
            );
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
        let post_stats = stats_fn();
        assert_eq!(post_stats["utterances_total"], 1);
        assert_eq!(
            post_stats["totals"]["requests_admitted"],
            post_stats["totals"]["requests_retired"]
        );

        for format in ["g711_ulaw", "g711_alaw"] {
            let (tx, rx) = mpsc::channel(4);
            let (_cancel, cancel_rx) = watch::channel(false);
            let mut stream = synth
                .synthesize_stream(
                    SynthesisRequest {
                        generation_id: 11,
                        voice: Some("ballad".into()),
                        language: None,
                        format: format.into(),
                    },
                    rx,
                    cancel_rx,
                )
                .await
                .unwrap();
            tx.send("Hello there! ".into()).await.unwrap();
            let first = tokio::time::timeout(Duration::from_secs(5), next_audio_chunk(&mut stream))
                .await
                .unwrap()
                .unwrap()
                .unwrap();
            assert_eq!(
                (first.seq, first.duration_ms, first.bytes.len()),
                (0, 18, 144)
            );
            drop(tx);
            let tail = next_audio_chunk(&mut stream).await.unwrap().unwrap();
            assert_eq!((tail.seq, tail.duration_ms, tail.bytes.len()), (1, 2, 16));
            assert!(next_audio_chunk(&mut stream).await.is_none());
        }

        running.shutdown().await;
        assert!(dropped.load(Ordering::Acquire));
    }

    /// Audit #4775 #2 test 1: shutdown during an active piece with lingering
    /// backend/synthesizer clones must quiesce new work immediately, keep
    /// memory accounting registered until the worker finishes & drops the
    /// engine, join cleanly despite clones, and ONLY THEN retire owners.
    #[tokio::test]
    async fn shutdown_during_active_piece_quiesces_joins_with_clones_and_retires_owners_after_drop() {
        let owner_name = "qwen3-tts-test-shutdown-active";
        let dropped = Arc::new(AtomicBool::new(false));
        let (entered_tx, entered_rx) = std::sync::mpsc::channel::<()>();
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let entered = Arc::new(Mutex::new(Some(entered_tx)));
        let release = Arc::new(Mutex::new(Some(release_rx)));
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_c = calls.clone();

        let running = spawn_mock_sidecar(owner_name, None, dropped.clone(), move |_, _| {
            let n = calls_c.fetch_add(1, Ordering::SeqCst);
            if n == 0 {
                if let Some(tx) = entered.lock().unwrap().take() {
                    let _ = tx.send(());
                }
                if let Some(rx) = release.lock().unwrap().take() {
                    let _ = rx.recv_timeout(Duration::from_secs(10));
                }
            }
            Ok((vec![1i16; 16], 1, false))
        })
        .await;

        // Deliberately retain clones of entry, backend, and synthesizer across shutdown!
        let lingering_entry = running.entry();
        let lingering_backend = running.backend();
        let lingering_synth = running.synthesizer();
        assert!(sidecar_owners_snapshot(owner_name).is_object());

        let mut inflight_rx = lingering_backend
            .synthesize_stream(ValidatedSpeechRequest {
                model: "qwen3-tts".into(),
                input: "Sentence one. Sentence two. Sentence three.".into(),
                voice: Some("vivian".into()),
                response_format: SpeechFormat::Pcm,
                language: Some("english".into()),
            })
            .await
            .unwrap();

        entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("worker must enter piece 0");

        let shutdown_task = tokio::spawn(async move {
            running.shutdown().await;
        });

        // Wait until shutdown has closed the queue.
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while !matches!(
            lingering_backend
                .synthesize(ValidatedSpeechRequest {
                    model: "qwen3-tts".into(),
                    input: "Rejected during shutdown.".into(),
                    voice: Some("vivian".into()),
                    response_format: SpeechFormat::Wav,
                    language: None,
                })
                .await,
            Err(SpeechError::Unavailable(_))
        ) {
            assert!(std::time::Instant::now() < deadline);
            tokio::time::sleep(Duration::from_millis(5)).await;
        }

        // Realtime synthesizer must also reject new requests while quiescing!
        let (_, rx_q) = mpsc::channel(2);
        let (_, cancel_q) = watch::channel(false);
        assert!(lingering_synth
            .synthesize_stream(
                SynthesisRequest {
                    generation_id: 99,
                    voice: None,
                    language: None,
                    format: "pcm16".into(),
                },
                rx_q,
                cancel_q,
            )
            .await
            .is_err());

        // While piece 0 is still active, engine MUST NOT be dropped and memory
        // owners MUST STILL be registered!
        assert!(!dropped.load(Ordering::Acquire));
        assert!(
            sidecar_owners_snapshot(owner_name).is_object(),
            "memory owners must stay registered until worker joins"
        );
        assert!(!shutdown_task.is_finished());

        // Release piece 0 -> worker skips pieces 1 & 2, drops healthy engine, exits,
        // shutdown joins despite lingering clones, and retires memory owners!
        release_tx.send(()).unwrap();
        tokio::time::timeout(Duration::from_secs(5), shutdown_task)
            .await
            .expect("shutdown must not hang on lingering router/backend clones")
            .unwrap();

        assert_eq!(
            calls.load(Ordering::SeqCst),
            1,
            "shutdown must skip remaining pieces after the active piece"
        );
        assert!(
            dropped.load(Ordering::Acquire),
            "healthy engine must be dropped before shutdown returns"
        );
        assert_eq!(
            sidecar_owners_snapshot(owner_name),
            json!([]),
            "memory owners must retire strictly after worker join"
        );
        let stats = (lingering_entry.stats.as_ref().unwrap())();
        assert_eq!(
            stats["totals"]["requests_admitted"],
            stats["totals"]["requests_retired"]
        );
        let _ = inflight_rx.recv().await;
        drop((lingering_entry, lingering_backend, lingering_synth));
    }

    /// Audit #4775 #2 test 2: shutdown with a closed paired `GpuTurn` must
    /// refuse CUDA execution on queued work, join cleanly without hanging,
    /// and retire memory owners after join.
    #[tokio::test]
    async fn shutdown_with_closed_gpu_turn_skips_cuda_joins_and_retires_owners() {
        let owner_name = "qwen3-tts-test-shutdown-closed-turn";
        let dropped = Arc::new(AtomicBool::new(false));
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_c = calls.clone();

        let turn = Arc::new(GpuTurn::new());
        let sched = turn.scheduler().unwrap();

        let running =
            spawn_mock_sidecar(owner_name, Some(turn.clone()), dropped.clone(), move |_, _| {
                calls_c.fetch_add(1, Ordering::SeqCst);
                Ok((vec![1i16; 16], 1, false))
            })
            .await;

        let backend = running.backend();
        let mut rx = backend
            .synthesize_stream(ValidatedSpeechRequest {
                model: "qwen3-tts".into(),
                input: "Waiting on turn.".into(),
                voice: Some("vivian".into()),
                response_format: SpeechFormat::Pcm,
                language: None,
            })
            .await
            .unwrap();

        // Wait until worker queues on GpuTurn::media().
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while turn.media_waiting() == 0 {
            assert!(std::time::Instant::now() < deadline);
            tokio::time::sleep(Duration::from_millis(5)).await;
        }

        // Primary closes GpuTurn (dropping SchedulerTurn).
        drop(sched);

        // Request fails closed without running CUDA.
        let first = tokio::time::timeout(Duration::from_secs(5), rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert!(matches!(first, Err(SpeechError::Unavailable(_))));
        assert_eq!(calls.load(Ordering::SeqCst), 0);

        // Shutdown joins cleanly and retires memory owners.
        tokio::time::timeout(Duration::from_secs(5), running.shutdown())
            .await
            .expect("shutdown with closed GpuTurn must join cleanly");
        assert_eq!(sidecar_owners_snapshot(owner_name), json!([]));
    }

    /// Audit #4775 #2 test 3: shutdown after a GPU fault MUST preserve fault
    /// quarantine (never dropping/calling cudaFree on the faulted engine),
    /// still join the worker thread, and retire memory owners after join.
    #[tokio::test]
    async fn shutdown_after_gpu_fault_preserves_quarantine_and_retires_owners() {
        let owner_name = "qwen3-tts-test-shutdown-fault";
        let dropped = Arc::new(AtomicBool::new(false));
        let running = spawn_mock_sidecar(owner_name, None, dropped.clone(), move |_, _| {
            Err(TtsError::Native(-5))
        })
        .await;

        let entry = running.entry();
        let backend = running.backend();
        let err = backend
            .synthesize(ValidatedSpeechRequest {
                model: "qwen3-tts".into(),
                input: "Trigger fault.".into(),
                voice: Some("vivian".into()),
                response_format: SpeechFormat::Wav,
                language: None,
            })
            .await
            .unwrap_err();
        assert!(matches!(err, SpeechError::Unavailable(_)));
        assert!(entry.health.reason().is_some());
        // While server is still alive after fault, memory accounting stays registered!
        assert!(sidecar_owners_snapshot(owner_name).is_object());

        // Subsequent realtime synthesis also reports sidecar_unavailable immediately.
        let (_, text_rx) = mpsc::channel(2);
        let (_, cancel_rx) = watch::channel(false);
        let rt_err = running
            .synthesizer()
            .synthesize_stream(
                SynthesisRequest {
                    generation_id: 42,
                    voice: Some("alloy".into()),
                    language: None,
                    format: "pcm16".into(),
                },
                text_rx,
                cancel_rx,
            )
            .await
            .err()
            .expect("faulted TTS sidecar must reject realtime synthesis");
        assert_eq!(rt_err.code.as_deref(), Some("sidecar_unavailable"));

        tokio::time::timeout(Duration::from_secs(5), running.shutdown())
            .await
            .expect("shutdown after GPU fault must join cleanly");

        assert!(
            !dropped.load(Ordering::Acquire),
            "faulted TTS engine MUST remain quarantined (never dropped/cudaFree'd)"
        );
        assert_eq!(
            sidecar_owners_snapshot(owner_name),
            json!([]),
            "memory owners must retire once worker has joined"
        );
    }

    #[tokio::test]
    async fn healthy_shutdown_after_primary_closes_gpu_turn_drops_engine_and_retires_owners() {
        let owner_name = "qwen3-tts-test-shutdown-healthy-closed-turn";
        let dropped = Arc::new(AtomicBool::new(false));
        let turn = Arc::new(GpuTurn::new());
        let sched = turn.scheduler().unwrap();

        let running =
            spawn_mock_sidecar(owner_name, Some(turn.clone()), dropped.clone(), move |_, _| {
                Ok((vec![1i16; 16], 1, false))
            })
            .await;

        // Primary finishes cleanly and closes GpuTurn before TTS sidecar shuts down.
        drop(sched);
        tokio::time::timeout(Duration::from_secs(5), running.shutdown())
            .await
            .expect("healthy shutdown with closed GpuTurn must join cleanly");
        assert!(
            dropped.load(Ordering::Acquire),
            "healthy engine must drop and free CUDA storage on clean primary retirement"
        );
        assert_eq!(sidecar_owners_snapshot(owner_name), json!([]));
    }

    #[tokio::test]
    async fn streaming_pcm_client_drop_cancels_remaining_sentences_and_retires_totals() {
        let owner_name = "qwen3-tts-test-pcm-drop";
        let dropped = Arc::new(AtomicBool::new(false));
        let calls = Arc::new(AtomicUsize::new(0));
        let (p0_done_tx, p0_done_rx) = std::sync::mpsc::channel::<()>();
        let (p1_gate_tx, p1_gate_rx) = std::sync::mpsc::channel::<()>();
        let p0_done = Arc::new(Mutex::new(Some(p0_done_tx)));
        let p1_gate = Arc::new(Mutex::new(Some(p1_gate_rx)));
        let calls_c = calls.clone();

        let running = spawn_mock_sidecar(owner_name, None, dropped.clone(), move |_, _| {
            let n = calls_c.fetch_add(1, Ordering::SeqCst);
            if n == 0 {
                if let Some(tx) = p0_done.lock().unwrap().take() {
                    let _ = tx.send(());
                }
                if let Some(rx) = p1_gate.lock().unwrap().take() {
                    let _ = rx.recv_timeout(Duration::from_secs(10));
                }
            }
            Ok((vec![(n as i16 + 1) * 5; 64], 1, false))
        })
        .await;

        let stats_fn = running.entry().stats.expect("stats");
        let rx = running
            .backend()
            .synthesize_stream(ValidatedSpeechRequest {
                model: "qwen3-tts".into(),
                input: "One. Two. Three. Four.".into(),
                voice: Some("vivian".into()),
                response_format: SpeechFormat::Pcm,
                language: None,
            })
            .await
            .unwrap();

        p0_done_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        // Client disconnects while piece 0 is still finishing -> pieces 1..3 must be skipped!
        drop(rx);
        p1_gate_tx.send(()).unwrap();

        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while stats_fn()["totals"]["requests_retired"] != 1 {
            assert!(std::time::Instant::now() < deadline);
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(stats_fn()["utterances_total"], 0);
        assert_eq!(stats_fn()["totals"]["requests_admitted"], 1);
        assert_eq!(stats_fn()["totals"]["requests_retired"], 1);
        assert!(running.entry().health.reason().is_none());

        running.shutdown().await;
        assert!(dropped.load(Ordering::Acquire));
    }

    #[tokio::test]
    async fn realtime_barge_in_during_gpu_turn_wait_releases_turn_without_cuda_work() {
        let owner_name = "qwen3-tts-test-rt-turn-barge";
        let dropped = Arc::new(AtomicBool::new(false));
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_c = calls.clone();
        let turn = Arc::new(GpuTurn::new());
        let sched = turn.scheduler().unwrap();

        let running =
            spawn_mock_sidecar(owner_name, Some(turn.clone()), dropped.clone(), move |_, _| {
                calls_c.fetch_add(1, Ordering::SeqCst);
                Ok((vec![7i16; 480], 1, false))
            })
            .await;

        let stats_fn = running.entry().stats.expect("stats");
        let (text_tx, text_rx) = mpsc::channel(8);
        let (cancel_tx, cancel_rx) = watch::channel(false);
        let mut stream = running
            .synthesizer()
            .synthesize_stream(
                SynthesisRequest {
                    generation_id: 55,
                    voice: Some("echo".into()),
                    language: None,
                    format: "pcm16".into(),
                },
                text_rx,
                cancel_rx,
            )
            .await
            .unwrap();

        text_tx.send("Blocked behind primary decode! ".into()).await.unwrap();

        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while turn.media_waiting() == 0 {
            assert!(std::time::Instant::now() < deadline);
            tokio::time::sleep(Duration::from_millis(5)).await;
        }

        // Barge-in cancels while waiting on GpuTurn::media().
        cancel_tx.send(true).unwrap();
        assert!(
            tokio::time::timeout(Duration::from_secs(5), next_audio_chunk(&mut stream))
                .await
                .unwrap()
                .is_none()
        );
        // Offering the turn wakes the worker, which sees cancellation, drops turn
        // WITHOUT running CUDA, and retires EngineTotals cleanly!
        sched.offer().unwrap();
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while stats_fn()["totals"]["requests_retired"] != 1 {
            assert!(std::time::Instant::now() < deadline);
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        assert_eq!(stats_fn()["utterances_total"], 0);
        assert!(running.entry().health.reason().is_none());
        assert!(sched.check().is_ok());
        drop(sched);
        running.shutdown().await;
        assert!(dropped.load(Ordering::Acquire));
    }

    /// Review #4783 #7: aborting the `shutdown()` future while a piece is blocked
    /// MUST NOT drop `SidecarMemoryTelemetryGuard` early — memory owners must stay
    /// registered until the blocking join finishes and the healthy engine drops.
    #[tokio::test]
    async fn aborting_shutdown_future_while_piece_blocked_keeps_memory_owners_until_worker_joins() {
        let owner_name = "qwen3-tts-test-abort-shutdown";
        let dropped = Arc::new(AtomicBool::new(false));
        let (entered_tx, entered_rx) = std::sync::mpsc::channel::<()>();
        let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
        let entered = Arc::new(Mutex::new(Some(entered_tx)));
        let release = Arc::new(Mutex::new(Some(release_rx)));

        let running = spawn_mock_sidecar(owner_name, None, dropped.clone(), move |_, _| {
            if let Some(tx) = entered.lock().unwrap().take() {
                let _ = tx.send(());
            }
            if let Some(rx) = release.lock().unwrap().take() {
                let _ = rx.recv_timeout(Duration::from_secs(10));
            }
            Ok((vec![1i16; 16], 1, false))
        })
        .await;

        let backend = running.backend();
        let _inflight = backend
            .synthesize_stream(ValidatedSpeechRequest {
                model: "qwen3-tts".into(),
                input: "One. Two.".into(),
                voice: Some("vivian".into()),
                response_format: SpeechFormat::Pcm,
                language: None,
            })
            .await
            .unwrap();
        entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();

        let shutdown_task = tokio::spawn(async move {
            running.shutdown().await;
        });

        // Wait until shutdown has quiesced the queue and spawned the blocking join.
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while !matches!(
            backend
                .synthesize(ValidatedSpeechRequest {
                    model: "qwen3-tts".into(),
                    input: "Quiesced?".into(),
                    voice: Some("vivian".into()),
                    response_format: SpeechFormat::Wav,
                    language: None,
                })
                .await,
            Err(SpeechError::Unavailable(_))
        ) {
            assert!(std::time::Instant::now() < deadline);
            tokio::time::sleep(Duration::from_millis(5)).await;
        }

        // Allow `shutdown()` to reach its `.await` on `spawn_blocking`, then
        // abort the shutdown future while the worker is STILL blocked in piece 0!
        tokio::time::sleep(Duration::from_millis(20)).await;
        shutdown_task.abort();
        let _ = tokio::time::timeout(Duration::from_secs(5), shutdown_task)
            .await
            .expect("aborting pending shutdown future must not hang");

        // Memory owners MUST STILL be registered and engine MUST NOT be dropped yet!
        assert!(
            !dropped.load(Ordering::Acquire),
            "engine cannot be dropped while piece 0 is still blocked"
        );
        assert!(
            sidecar_owners_snapshot(owner_name).is_object(),
            "aborting shutdown future must NOT retire memory owners before worker joins"
        );

        // Release piece 0 -> blocking join finishes, drops engine, and retires owners!
        release_tx.send(()).unwrap();
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while sidecar_owners_snapshot(owner_name) != json!([]) {
            assert!(std::time::Instant::now() < deadline);
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert!(dropped.load(Ordering::Acquire));
    }

    /// Review #4783 #8: when preceding PCM pieces fill the bounded data channel
    /// completely before the consumer reads a single chunk, a failure OR panic on
    /// the next piece MUST STILL deliver its terminal error (never clean EOF or
    /// truncated WAV).
    #[tokio::test]
    async fn full_pcm_channel_still_delivers_terminal_error_and_panic_without_truncated_eof() {
        for panic_case in [false, true] {
            let owner_name = if panic_case {
                "qwen3-tts-test-full-chan-panic"
            } else {
                "qwen3-tts-test-full-chan-err"
            };
            let dropped = Arc::new(AtomicBool::new(false));
            let piece_counter = Arc::new(AtomicUsize::new(0));
            let piece_counter_c = piece_counter.clone();
            let running = spawn_mock_sidecar(owner_name, None, dropped.clone(), move |_, _| {
                let idx = piece_counter_c.fetch_add(1, Ordering::SeqCst);
                if idx < 2 {
                    Ok((vec![(idx as i16 + 1) * 11; 32], 1, false))
                } else if panic_case {
                    panic!("simulated panic with full PCM channel");
                } else {
                    Err(TtsError::Native(-7))
                }
            })
            .await;

            // Enqueue a 3-piece task with data channel capacity = 2 (mpsc cap = 3,
            // 1 reserved terminal slot) and DO NOT read `rx` until the worker has
            // finished terminal delivery AND dropped `chunk_tx` (`rx.is_closed()`).
            let req = ValidatedSpeechRequest {
                model: "qwen3-tts".into(),
                input: "One. Two. Three.".into(),
                voice: Some("vivian".into()),
                response_format: SpeechFormat::Pcm,
                language: Some("english".into()),
            };
            let (resolved, prompts) = running.client.prepare_http_pieces(&req, true).unwrap();
            assert_eq!(prompts.len(), 3);
            let mut rx = running
                .client
                .enqueue_prompts(
                    prompts,
                    &resolved,
                    99,
                    0,
                    Arc::new(AtomicBool::new(false)),
                    true,
                    2, // exactly filled by pieces 0 & 1!
                )
                .await
                .unwrap();

            // Wait until the worker has completely finished piece 2, delivered the
            // terminal error into the reserved slot, and dropped `chunk_tx`, WITHOUT
            // draining a single PCM chunk from `rx`!
            let deadline = std::time::Instant::now() + Duration::from_secs(5);
            while !rx.is_closed() {
                assert!(
                    std::time::Instant::now() < deadline,
                    "worker did not finish failing/panicking task while PCM channel stayed full"
                );
                tokio::time::sleep(Duration::from_millis(2)).await;
            }
            assert_eq!(
                rx.len(),
                3,
                "receiver must hold 2 PCM chunks + 1 terminal Err before first read"
            );

            // Now drain pieces 0 & 1, then MUST observe terminal Err(Unavailable), never None!
            let c0 = tokio::time::timeout(Duration::from_secs(5), rx.recv())
                .await
                .unwrap()
                .unwrap()
                .unwrap();
            assert_eq!(c0.pcm_i16, vec![11i16; 32]);
            let c1 = tokio::time::timeout(Duration::from_secs(5), rx.recv())
                .await
                .unwrap()
                .unwrap()
                .unwrap();
            assert_eq!(c1.pcm_i16, vec![22i16; 32]);
            let terminal = tokio::time::timeout(Duration::from_secs(5), rx.recv())
                .await
                .unwrap()
                .expect("terminal error must not be dropped when PCM channel is full");
            assert!(
                matches!(terminal, Err(SpeechError::Unavailable(_))),
                "expected Err(Unavailable), got {terminal:?}"
            );
            assert!(rx.recv().await.is_none());

            // Engine faulted/panicked -> quarantined on shutdown.
            running.shutdown().await;
            assert!(!dropped.load(Ordering::Acquire));
        }

        // Also verify buffered SpeechBackend::synthesize with > HTTP_STREAM_CHUNK_CAP
        // pieces returns Err(Unavailable) rather than a truncated WAV when piece 16 fails.
        let owner_wav = "qwen3-tts-test-full-wav-err";
        let dropped_wav = Arc::new(AtomicBool::new(false));
        let wav_calls = Arc::new(AtomicUsize::new(0));
        let wav_calls_c = wav_calls.clone();
        let running_wav = spawn_mock_sidecar(owner_wav, None, dropped_wav.clone(), move |_, _| {
            let n = wav_calls_c.fetch_add(1, Ordering::SeqCst);
            if n < HTTP_STREAM_CHUNK_CAP {
                Ok((vec![5i16; 16], 1, false))
            } else {
                Err(TtsError::Native(-9))
            }
        })
        .await;
        let long_wav_input = (0..=HTTP_STREAM_CHUNK_CAP)
            .map(|i| format!("Sentence number {i} is long enough to exceed piece coalescing limits reliably {}.", "word ".repeat(30)))
            .collect::<Vec<_>>()
            .join(" ");
        let wav_res = running_wav
            .backend()
            .synthesize(ValidatedSpeechRequest {
                model: "qwen3-tts".into(),
                input: long_wav_input,
                voice: Some("vivian".into()),
                response_format: SpeechFormat::Wav,
                language: Some("english".into()),
            })
            .await;
        assert!(
            matches!(wav_res, Err(SpeechError::Unavailable(_))),
            "buffered WAV must fail instead of returning truncated audio: {wav_res:?}"
        );
        running_wav.shutdown().await;
        assert!(!dropped_wav.load(Ordering::Acquire));
    }

    /// Review #4783 #9 + Review #4787 #2: deterministically gate boot completion
    /// until the first poll parks on `ready_rx`, wait for a post-send signal
    /// emitted AFTER `ready_tx.send(Ok(...))` succeeds, then drop the startup
    /// future without re-polling and prove the worker wakes, joins, and drops
    /// GPU storage cleanly.
    #[tokio::test]
    async fn dropping_startup_future_after_worker_ready_closes_queue_joins_and_drops_engine() {
        let owner_name = "qwen3-tts-test-startup-drop";
        let dropped = Arc::new(AtomicBool::new(false));
        let (boot_gate_tx, boot_gate_rx) = std::sync::mpsc::channel::<()>();
        let (ready_sent_tx, ready_sent_rx) = std::sync::mpsc::channel::<()>();

        let dir = tempfile::tempdir().unwrap();
        write_byte_fallback_test_tokenizer(dir.path());
        let tok = Arc::new(Qwen3TtsTokenizer::from_snapshot(dir.path()).unwrap());
        let cfg = Arc::new(Qwen3TtsConfig::custom_voice_0b6_default());
        let spec = InProcessTtsSidecarSpec {
            snapshot: dir.path().to_path_buf(),
            model_id: crate::config::DEFAULT_TTS_MODEL_ID.into(),
            aliases: vec!["qwen3-tts".into()],
            device: 0,
            launcher_owner_bytes: None,
            default_voice: crate::config::DEFAULT_TTS_VOICE.into(),
            native_lib: PathBuf::from("/nonexistent"),
            gpu_turn: None,
        };
        let dropped_c = dropped.clone();
        let owner_for_acct = owner_name.to_owned();
        let mut fut = Box::pin(spawn_tts_sidecar_with_engine_hook(
            spec,
            cfg,
            tok,
            owner_name.to_owned(),
            move || {
                boot_gate_rx
                    .recv_timeout(Duration::from_secs(10))
                    .expect("boot gate must release");
                Ok(WorkerBootOutput {
                    engine: MockPieceEngine {
                        max_prefill: 512,
                        max_pos: 4096,
                        dropped: dropped_c,
                        handler: |_: &NonStreamingPrompt, _: &TtsSamplingParams| {
                            Ok((vec![1i16; 16], 1, false))
                        },
                    },
                    accounting: SidecarOwnerAccounting {
                        sidecar: owner_for_acct,
                        device: 0,
                        weights_bytes: 1024,
                        kv_bytes: 512,
                        workspace_bytes: 256,
                        graphs_bytes: 0,
                        graphs_resident_bytes: Some((0, 0)),
                        graph_namespace: None,
                        other_bytes: 0,
                        pool_tokens: 4096,
                        served_context: 4096,
                        ..Default::default()
                    },
                    omitted_encoder_tensors: 0,
                    omitted_encoder_mib: 0,
                })
            },
            move || {
                let _ = ready_sent_tx.send(());
            },
        ));

        // 1. Poll startup future ONCE while `boot_engine` is gated -> guaranteed Pending!
        let waker = std::task::Waker::noop();
        let mut cx = std::task::Context::from_waker(&waker);
        assert!(
            fut.as_mut().poll(&mut cx).is_pending(),
            "first poll must park on ready_rx while boot_engine is gated"
        );

        // 2. Release boot gate and wait until AFTER `ready_tx.send(Ok(...))` has succeeded!
        boot_gate_tx.send(()).unwrap();
        ready_sent_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("worker must signal after ready_tx.send(Ok(...)) succeeds");
        assert!(
            !dropped.load(Ordering::Acquire),
            "engine must still be alive while worker waits in pop_blocking"
        );

        // 3. Drop startup future WITHOUT polling again -> StartupWorkerGuard closes
        // queue immediately and offloads join to blocking cleanup task.
        drop(fut);
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while !dropped.load(Ordering::Acquire) {
            assert!(
                std::time::Instant::now() < deadline,
                "dropping startup future after ready_tx.send must wake worker, join, and drop engine"
            );
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
        assert_eq!(sidecar_owners_snapshot(owner_name), json!([]));
    }

    /// Review #4787 #4 + Review #4788 #1: dropping a timed-out startup future
    /// while `boot_engine()` is still blocked MUST NOT block the async executor
    /// thread, MUST reserve `GpuTurn::joining()` across the worker join while
    /// boot is gated, and MUST release the join reservation once `boot_engine()`
    /// finishes so a scheduler permit can be acquired cleanly.
    #[tokio::test]
    async fn dropping_startup_future_while_boot_blocked_does_not_block_async_executor_and_cleans_up() {
        let owner_name = "qwen3-tts-test-startup-timeout";
        let dropped = Arc::new(AtomicBool::new(false));
        let turn = Arc::new(GpuTurn::new());
        let (boot_entered_tx, boot_entered_rx) = std::sync::mpsc::channel::<()>();
        let (boot_release_tx, boot_release_rx) = std::sync::mpsc::channel::<()>();

        let dir = tempfile::tempdir().unwrap();
        write_byte_fallback_test_tokenizer(dir.path());
        let tok = Arc::new(Qwen3TtsTokenizer::from_snapshot(dir.path()).unwrap());
        let cfg = Arc::new(Qwen3TtsConfig::custom_voice_0b6_default());
        let spec = InProcessTtsSidecarSpec {
            snapshot: dir.path().to_path_buf(),
            model_id: crate::config::DEFAULT_TTS_MODEL_ID.into(),
            aliases: vec!["qwen3-tts".into()],
            device: 0,
            launcher_owner_bytes: None,
            default_voice: crate::config::DEFAULT_TTS_VOICE.into(),
            native_lib: PathBuf::from("/nonexistent"),
            gpu_turn: Some(turn.clone()),
        };
        let dropped_c = dropped.clone();
        let owner_for_acct = owner_name.to_owned();
        let mut fut = Box::pin(spawn_tts_sidecar_with_engine(
            spec,
            cfg,
            tok,
            owner_name.to_owned(),
            move || {
                let _ = boot_entered_tx.send(());
                boot_release_rx
                    .recv_timeout(Duration::from_secs(10))
                    .expect("boot release must fire");
                Ok(WorkerBootOutput {
                    engine: MockPieceEngine {
                        max_prefill: 512,
                        max_pos: 4096,
                        dropped: dropped_c,
                        handler: |_: &NonStreamingPrompt, _: &TtsSamplingParams| {
                            Ok((vec![1i16; 16], 1, false))
                        },
                    },
                    accounting: SidecarOwnerAccounting {
                        sidecar: owner_for_acct,
                        device: 0,
                        weights_bytes: 1024,
                        kv_bytes: 512,
                        workspace_bytes: 256,
                        graphs_bytes: 0,
                        graphs_resident_bytes: Some((0, 0)),
                        graph_namespace: None,
                        other_bytes: 0,
                        pool_tokens: 4096,
                        served_context: 4096,
                        ..Default::default()
                    },
                    omitted_encoder_tensors: 0,
                    omitted_encoder_mib: 0,
                })
            },
        ));
        // Poll once and confirm worker has entered and blocked inside `boot_engine()`.
        let waker = std::task::Waker::noop();
        let mut cx = std::task::Context::from_waker(&waker);
        assert!(
            fut.as_mut().poll(&mut cx).is_pending(),
            "startup future must be Pending while boot_engine is blocked"
        );
        boot_entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("worker must enter boot_engine before timeout fires");

        // Now time out & drop the startup future while `boot_engine()` is definitely blocked!
        let started = std::time::Instant::now();
        let res = tokio::time::timeout(Duration::from_millis(20), fut).await;
        assert!(res.is_err(), "startup timeout must fire while boot_engine is blocked");
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "dropping timed-out startup future must return immediately without blocking async executor"
        );
        // Verify async runtime remains responsive while boot_engine is STILL blocked.
        tokio::task::yield_now().await;
        assert!(!dropped.load(Ordering::Acquire));

        // Prove background cleanup reserved `GpuTurn::joining()` while `boot_engine()` is gated:
        // `has_waiters()` becomes true with 0 media waiters, AND `turn.scheduler()` blocks!
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while !turn.has_waiters() {
            assert!(
                std::time::Instant::now() < deadline,
                "background cleanup must acquire GpuTurn::joining() while boot_engine is blocked"
            );
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
        assert_eq!(
            turn.media_waiting(),
            0,
            "active waiter while boot is gated must be JoinTurn, not a media waiter"
        );

        let (sched_entered_tx, sched_entered_rx) = oneshot::channel::<()>();
        let (sched_tx, mut sched_rx) = oneshot::channel::<()>();
        let turn_for_sched = turn.clone();
        let sched_task = tokio::task::spawn_blocking(move || {
            let _ = sched_entered_tx.send(());
            let sched = turn_for_sched
                .scheduler()
                .expect("scheduler permit must succeed after join reservation releases");
            let _ = sched_tx.send(());
            drop(sched);
        });
        tokio::time::timeout(Duration::from_secs(5), sched_entered_rx)
            .await
            .expect("blocking task must start before asserting GpuTurn::scheduler() is blocked")
            .unwrap();
        assert!(
            tokio::time::timeout(Duration::from_millis(40), &mut sched_rx)
                .await
                .is_err(),
            "GpuTurn::scheduler() must remain blocked while cleanup holds JoinTurn across boot_engine"
        );
        assert!(!dropped.load(Ordering::Acquire));

        // Release boot_engine -> worker drops engine under MediaTurn, cleanup joins worker and
        // releases JoinTurn -> blocked `turn.scheduler()` immediately acquires its permit!
        boot_release_tx.send(()).unwrap();
        tokio::time::timeout(Duration::from_secs(5), sched_rx)
            .await
            .expect("JoinTurn must release after worker exits so scheduler permit is acquired")
            .unwrap();
        sched_task.await.unwrap();
        assert!(
            dropped.load(Ordering::Acquire),
            "worker must have dropped mock engine before cleanup released JoinTurn"
        );
        assert!(!turn.has_waiters());
        assert_eq!(sidecar_owners_snapshot(owner_name), json!([]));
    }

    #[tokio::test]
    #[ignore = "requires CUDA GPU, CUTEAFD_NATIVE_LIB, and CUTEAFD_TEST_TTS_SNAPSHOT"]
    async fn real_in_process_tts_sidecar_boots_warms_and_synthesizes_wav() {
        let native_lib = PathBuf::from(
            std::env::var_os("CUTEAFD_NATIVE_LIB")
                .expect("CUTEAFD_NATIVE_LIB must point to libcuteafd_native_tts.so"),
        );
        let snapshot = PathBuf::from(
            std::env::var_os("CUTEAFD_TEST_TTS_SNAPSHOT")
                .expect("CUTEAFD_TEST_TTS_SNAPSHOT must point to Qwen3-TTS snapshot"),
        );
        let device: i32 = std::env::var("CUTEAFD_TEST_TTS_DEVICE")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);

        let running = spawn_in_process_tts_sidecar(InProcessTtsSidecarSpec {
            snapshot,
            model_id: crate::config::DEFAULT_TTS_MODEL_ID.into(),
            aliases: vec!["qwen3-tts".into(), "tts-1".into(), "tts-1-hd".into()],
            device,
            launcher_owner_bytes: None,
            default_voice: crate::config::DEFAULT_TTS_VOICE.into(),
            native_lib,
            gpu_turn: None,
        })
        .await
        .expect("spawn_in_process_tts_sidecar must boot and warm up cleanly");

        let stats_fn = running.entry().stats.expect("tts stats provider");
        let pre_stats = stats_fn();
        assert_eq!(pre_stats["utterances_total"], 0);
        assert_eq!(pre_stats["frames_generated_total"], 0);

        let out = running
            .backend()
            .synthesize(ValidatedSpeechRequest {
                model: "qwen3-tts".into(),
                input: "Hello from CuteAFD.".into(),
                voice: Some("vivian".into()),
                response_format: SpeechFormat::Wav,
                language: Some("english".into()),
            })
            .await
            .expect("live Rust in-process TTS synthesis must succeed");

        assert_eq!(out.sample_rate, SPEECH_SAMPLE_RATE);
        assert!(
            out.codec_frames >= 2,
            "expected >=2 codec frames, got {}",
            out.codec_frames
        );
        assert_eq!(
            out.pcm_i16.len(),
            (out.codec_frames as usize) * cuteafd_ffi::tts::TTS_SAMPLES_PER_FRAME
        );

        let peak = out
            .pcm_i16
            .iter()
            .map(|&s| i32::from(s).unsigned_abs())
            .max()
            .unwrap_or(0);
        let rms = (out
            .pcm_i16
            .iter()
            .map(|&s| {
                let f = f64::from(s);
                f * f
            })
            .sum::<f64>()
            / (out.pcm_i16.len() as f64))
            .sqrt();
        assert!(
            peak > 500,
            "synthesized WAV is unexpectedly silent (peak={peak})"
        );
        assert!(rms > 100.0, "synthesized WAV RMS too low ({rms:.1})");

        let wav = encode_wav_pcm16_mono(&out.pcm_i16, out.sample_rate);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(u32::from_le_bytes(wav[24..28].try_into().unwrap()), 24_000);
        assert_eq!(wav.len(), 44 + out.pcm_i16.len() * 2);

        let post_stats = stats_fn();
        assert_eq!(post_stats["utterances_total"], 1);
        assert_eq!(post_stats["frames_generated_total"], out.codec_frames);
        assert!(
            running.entry().health.reason().is_none(),
            "sidecar must remain healthy after synthesis"
        );
        running.shutdown().await;
    }

    #[test]
    fn tts_sidecar_owner_accounting_sets_pre_primary_baseline_bytes() {
        let ledger = cuteafd_ffi::tts::TtsLedger {
            weights_bytes: 2_268_872_960,
            kv_bytes: 474_284_032,
            workspace_bytes: 102_811_648,
            graphs_bytes: 0,
            other_bytes: 0,
            ..Default::default()
        };
        let acct = tts_sidecar_owner_accounting(&ledger, 46, 4096);
        assert_eq!(acct.sidecar, "qwen3-tts");
        assert_eq!(acct.other_bytes, 0);
        assert_eq!(acct.graphs_bytes, 0);
        assert_eq!(
            acct.pre_primary_baseline_bytes,
            ledger.weights_bytes + ledger.kv_bytes + ledger.workspace_bytes
        );
        let guard = record_sidecar_owners(acct.clone()).unwrap();
        let snap = sidecar_owners_snapshot("qwen3-tts");
        assert_eq!(snap["other_bytes"], 0);
        assert_eq!(snap["weights_bytes"], ledger.weights_bytes);
        assert_eq!(snap["kv_bytes"], ledger.kv_bytes);
        assert_eq!(snap["workspace_bytes"], ledger.workspace_bytes);
        drop(guard);
    }

    #[test]
    fn elastic_tts_arena_slices_conserve_exact_three_arenas_and_slack() {
        let ledger = required_cpu(&cuteafd_ffi::tts::TtsSpec {
            weight_bytes: cuteafd_ffi::tts::QWEN3_TTS_WEIGHT_BYTES,
            ..Default::default()
        })
        .unwrap();
        let slab = 16usize << 20;
        let slices = TtsElasticArenaSlices::compute(&ledger, slab).unwrap();
        assert_eq!(slices.weights.start, 0);
        assert_eq!(slices.weights.end, slices.kv.start);
        assert_eq!(slices.kv.end, slices.workspace.start);
        assert_eq!(slices.active_weights_bytes, 2_268_872_960);
        assert_eq!(slices.active_kv_bytes, 474_284_032);
        assert_eq!(slices.active_workspace_bytes, 102_811_648);
        assert_eq!(slices.slot_bytes, 170 * slab);
        assert_eq!(slices.slab_rounding_slack_bytes, 6_158_080);
        assert_eq!(
            slices.active_weights_bytes
                + slices.active_kv_bytes
                + slices.active_workspace_bytes
                + slices.slab_rounding_slack_bytes,
            slices.slot_bytes as u64
        );
    }

    #[test]
    fn elastic_tts_mid_piece_eviction_returns_evicted_without_faulting_health_and_reloads() {
        let dir = tempfile::tempdir().unwrap();
        write_byte_fallback_test_tokenizer(dir.path());
        let config = Qwen3TtsConfig::custom_voice_0b6_default();
        let tokenizer = Qwen3TtsTokenizer::from_snapshot(dir.path()).unwrap();
        let health = EngineHealth::new();
        let totals = EngineTotals::new();
        let utterances = AtomicU64::new(0);
        let frames = AtomicU64::new(0);
        let truncations = AtomicU64::new(0);
        let req = ValidatedSpeechRequest {
            model: "qwen3-tts".into(),
            input: "Hello elastic world.".into(),
            voice: Some("vivian".into()),
            response_format: SpeechFormat::Wav,
            language: Some("english".into()),
        };

        // 1. Mid-piece eviction returns SpeechError::Evicted AND keeps EngineHealth healthy!
        let err = synthesize_utterance_with_runner(
            &config,
            &tokenizer,
            "vivian",
            &req,
            1,
            512,
            4096,
            None,
            || false,
            &health,
            &totals,
            &utterances,
            &frames,
            &truncations,
            |_prompt, _sampling| Err(TtsError::Evicted("tts preempted for primary KV".into())),
        )
        .unwrap_err();
        assert!(matches!(err, SpeechError::Evicted(_)), "{err:?}");
        assert!(
            health.is_healthy(),
            "elastic eviction must NOT poison TTS EngineHealth"
        );
        let gw_evicted = speech_error_to_gateway(err);
        assert_eq!(gw_evicted.code.as_deref(), Some("evicted_for_primary_kv"));
        assert_eq!(gw_evicted.kind, ErrorKind::Overloaded);

        // 2. Stage timeout maps cleanly to GatewayError code "sidecar_busy".
        let gw_busy = speech_error_to_gateway(SpeechError::Busy("stage timeout".into()));
        assert_eq!(gw_busy.code.as_deref(), Some("sidecar_busy"));
        assert_eq!(gw_busy.kind, ErrorKind::Overloaded);

        // 3. Subsequent utterance reloads & succeeds cleanly!
        let ok = synthesize_utterance_with_runner(
            &config,
            &tokenizer,
            "vivian",
            &req,
            2,
            512,
            4096,
            None,
            || false,
            &health,
            &totals,
            &utterances,
            &frames,
            &truncations,
            |_prompt, _sampling| {
                Ok((
                    vec![100i16; cuteafd_ffi::tts::TTS_SAMPLES_PER_FRAME * 2],
                    2,
                    false,
                ))
            },
        )
        .expect("reloaded utterance after eviction must succeed");
        assert_eq!(ok.codec_frames, 2);
        assert!(health.is_healthy());
    }

    #[tokio::test]
    async fn tts_worker_fault_and_panic_drain_all_queued_requests_and_retire_permits() {
        let dir = tempfile::tempdir().unwrap();
        write_byte_fallback_test_tokenizer(dir.path());
        let config = Arc::new(Qwen3TtsConfig::custom_voice_0b6_default());
        let tokenizer = Arc::new(Qwen3TtsTokenizer::from_snapshot(dir.path()).unwrap());

        for panic_exit in [false, true] {
            let queue = Arc::new(TtsWorkQueue::new(QUEUE_CAPACITY));
            let health = EngineHealth::new();
            let client = TtsEngineClient(Arc::new(TtsEngineInner {
                queue: Arc::clone(&queue),
                config: Arc::clone(&config),
                tokenizer: Arc::clone(&tokenizer),
                default_voice: "vivian".into(),
                max_prefill_tokens: 512,
                max_talker_positions: 4096,
                health: health.clone(),
                utterances_total: Arc::new(AtomicU64::new(0)),
                next_seed: AtomicU64::new(1),
            }));

            let (req1_popped_tx, req1_popped_rx) = oneshot::channel::<()>();
            let (release_req1_tx, release_req1_rx) = std::sync::mpsc::channel::<()>();

            let worker_queue = Arc::clone(&queue);
            let worker_health = health.clone();
            let handle = std::thread::spawn(move || {
                let mut exit_guard = WorkerExitGuard {
                    health: worker_health.clone(),
                    queue: Arc::clone(&worker_queue),
                    clean_exit: false,
                };
                if let Some(task) = worker_queue.pop_blocking() {
                    let _ = req1_popped_tx.send(());
                    let _ = release_req1_rx.recv();
                    if panic_exit {
                        panic!("simulated unexpected tts worker panic");
                    } else {
                        let reason = "simulated terminal elastic TTS fault".to_owned();
                        worker_health.record_failure(reason.clone());
                        send_terminal_error(&task.chunk_tx, SpeechError::Unavailable(reason));
                        // Intentionally mark clean_exit = true WITHOUT calling close_and_drain
                        // manually to prove WorkerExitGuard::drop drains queued tasks on ALL exits!
                        exit_guard.clean_exit = true;
                    }
                }
            });

            let mk_req = |input: &str| ValidatedSpeechRequest {
                model: "qwen3-tts".into(),
                input: input.into(),
                voice: Some("vivian".into()),
                response_format: SpeechFormat::Wav,
                language: Some("english".into()),
            };

            let c1 = client.clone();
            let req1_fut = tokio::spawn(async move { c1.synthesize(mk_req("First request.")).await });
            // Wait until worker has popped Request #1 (holding permit #1).
            tokio::time::timeout(Duration::from_secs(2), req1_popped_rx)
                .await
                .expect("worker must pop request #1")
                .expect("req1_popped_tx dropped");

            // Queue Request #2 BEFORE faulting/panicking Request #1 so Request #2 sits in
            // TtsWorkQueue holding its reply sender and OwnedSemaphorePermit #2.
            let c2 = client.clone();
            let req2_fut =
                tokio::spawn(async move { c2.synthesize(mk_req("Second queued request.")).await });
            let deadline = std::time::Instant::now() + Duration::from_secs(2);
            while queue.state.lock().unwrap_or_else(|e| e.into_inner()).items.is_empty() {
                assert!(
                    std::time::Instant::now() < deadline,
                    "timed out waiting for request #2 to enter TtsWorkQueue"
                );
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            assert_eq!(queue.permits.available_permits(), QUEUE_CAPACITY - 2);

            // Release worker to fault or panic WITHOUT calling daemon shutdown.
            release_req1_tx.send(()).unwrap();

            let (r1, r2) = tokio::time::timeout(Duration::from_secs(2), async {
                let r1 = req1_fut.await.expect("req1 task join");
                let r2 = req2_fut.await.expect("req2 task join");
                (r1, r2)
            })
            .await
            .expect("both requests must terminate cleanly without hanging or daemon shutdown");

            assert!(
                matches!(r1, Err(SpeechError::Unavailable(_))),
                "req1 expected Unavailable (panic_exit={panic_exit}), got {r1:?}"
            );
            assert!(
                matches!(r2, Err(SpeechError::Unavailable(_))),
                "req2 expected Unavailable (panic_exit={panic_exit}), got {r2:?}"
            );

            let join_res = handle.join();
            if panic_exit {
                assert!(join_res.is_err(), "panic_exit worker should unwind");
            } else {
                assert!(join_res.is_ok(), "fault worker should exit cleanly");
            }

            assert!(
                !health.is_healthy(),
                "worker fault/panic must record EngineHealth failure"
            );
            assert!(
                queue.permits.is_closed(),
                "TtsWorkQueue semaphore must be closed after worker exit"
            );
            assert_eq!(
                queue.permits.available_permits(),
                QUEUE_CAPACITY,
                "all TtsWorkQueue permits must retire cleanly on worker exit (panic_exit={panic_exit})"
            );

            // Subsequent request must also fail immediately with Unavailable (never hang).
            let r3 = tokio::time::timeout(
                Duration::from_secs(1),
                client.synthesize(mk_req("Third post-fault request.")),
            )
            .await
            .expect("post-fault request must not hang");
            assert!(matches!(r3, Err(SpeechError::Unavailable(_))), "{r3:?}");
        }
    }
}
