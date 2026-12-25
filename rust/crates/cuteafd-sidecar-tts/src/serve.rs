//! In-process Qwen3-TTS-12Hz-0.6B-CustomVoice sidecar runtime & HTTP wiring (`#1293` PR 1).
//!
//! - Boots BEFORE the primary engine loads so both engines share one CUDA context
//!   and primary admission sees Qwen3-TTS's exact resident VRAM footprint.
//! - Serializes synthesis on one dedicated worker thread scoped with
//!   `scope_engine_health`, `console::scope_sidecar`, and `memory_ledger::owner("sidecar/qwen3-tts")`.
//! - Publishes exact runtime-derived `SidecarOwnerAccounting` (`other_bytes == 0`) via
//!   `record_sidecar_owners`.
//! - Isolates device faults via `EngineHealth` (`503 sidecar_unavailable` on `/v1/audio/speech`,
//!   primary `/health` untouched).

use std::{
    path::PathBuf,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
};

use anyhow::{ensure, Context, Result};
use cuteafd_api::{
    sidecar::SidecarEntry,
    speech::{
        SpeechBackend, SpeechError, SpeechFuture, SpeechOutput, ValidatedSpeechRequest,
        SPEECH_SAMPLE_RATE,
    },
};
use cuteafd_daemon_shared::shared::{
    api::{scope_engine_health, watch_sidecar_scheduler, EngineHealth, SidecarArgs},
    console::{self, EngineTotals},
    gpu_turn::GpuTurn,
    memory_report::reconcile::{
        record_sidecar_owners, sidecar_owners_snapshot, SidecarMemoryTelemetryGuard,
        SidecarOwnerAccounting,
    },
};
use cuteafd_ffi::tts::{required_cpu, NativeTts, TtsError, TtsLedger, TtsSamplingParams};
use serde_json::json;
use tokio::sync::{mpsc, oneshot};

use crate::{
    config::{Qwen3TtsConfig, ResolvedVoiceLanguage},
    splitter::{piece_max_frames, split_text_into_pieces, MAX_PIECE_CHARS},
    tokenizer::{NonStreamingPrompt, Qwen3TtsTokenizer},
    weights::{build_weight_plan, upload_weights},
};

const QUEUE_CAPACITY: usize = 64;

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

struct TtsWorkItem {
    request: ValidatedSpeechRequest,
    seed: u64,
    reply: oneshot::Sender<Result<SpeechOutput, SpeechError>>,
}

struct ChannelSpeechBackend {
    tx: mpsc::Sender<TtsWorkItem>,
    health: EngineHealth,
    next_seed: AtomicU64,
}

impl SpeechBackend for ChannelSpeechBackend {
    fn synthesize(&self, request: ValidatedSpeechRequest) -> SpeechFuture {
        let tx = self.tx.clone();
        let health = self.health.clone();
        let seed = self.next_seed.fetch_add(1, Ordering::Relaxed);
        Box::pin(async move {
            if let Some(reason) = health.reason() {
                return Err(SpeechError::Unavailable(reason));
            }
            let (reply_tx, reply_rx) = oneshot::channel();
            if tx
                .send(TtsWorkItem {
                    request,
                    seed,
                    reply: reply_tx,
                })
                .await
                .is_err()
            {
                let reason = health
                    .reason()
                    .unwrap_or_else(|| "qwen3-tts sidecar worker stopped".into());
                return Err(SpeechError::Unavailable(reason));
            }
            match reply_rx.await {
                Ok(result) => result,
                Err(_) => {
                    let reason = health
                        .reason()
                        .unwrap_or_else(|| "qwen3-tts sidecar worker dropped request".into());
                    Err(SpeechError::Unavailable(reason))
                }
            }
        })
    }
}

/// Running in-process Qwen3-TTS sidecar handle; keep alive for the lifetime of the server.
pub struct RunningTtsSidecar {
    entry: SidecarEntry,
    #[cfg(test)]
    backend: Arc<dyn SpeechBackend>,
    _memory_guard: SidecarMemoryTelemetryGuard,
    _watcher: tokio::task::JoinHandle<()>,
}

impl RunningTtsSidecar {
    pub fn entry(&self) -> SidecarEntry {
        self.entry.clone()
    }

    #[cfg(test)]
    async fn shutdown(self) {
        let Self {
            entry,
            backend,
            _memory_guard,
            _watcher,
        } = self;
        drop(entry);
        drop(backend);
        let _ = _watcher.await;
        drop(_memory_guard);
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

/// Boot the in-process Qwen3-TTS-12Hz-0.6B-CustomVoice sidecar on its dedicated
/// serialized CUDA worker thread BEFORE the primary family loads.
pub async fn spawn_in_process_tts_sidecar(spec: InProcessTtsSidecarSpec) -> Result<RunningTtsSidecar> {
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

    let health = EngineHealth::new();
    let totals = Arc::new(EngineTotals::new());
    let utterances_total = Arc::new(AtomicU64::new(0));
    let frames_total = Arc::new(AtomicU64::new(0));
    let truncations_total = Arc::new(AtomicU64::new(0));

    let max_talker_positions = weight_plan.spec.max_talker_positions;
    let omitted_encoder_tensors = weight_plan.omitted_encoder_tensors;
    let omitted_encoder_mib = weight_plan.omitted_encoder_bytes / (1 << 20);

    let (tx, mut rx) = mpsc::channel::<TtsWorkItem>(QUEUE_CAPACITY);
    let (ready_tx, ready_rx) = oneshot::channel::<Result<cuteafd_ffi::tts::TtsLedger>>();

    let worker_spec = spec.clone();
    let worker_config = config.clone();
    let worker_tokenizer = tokenizer.clone();
    let worker_health = health.clone();
    let worker_totals = totals.clone();
    let worker_utterances = utterances_total.clone();
    let worker_frames = frames_total.clone();
    let worker_truncations = truncations_total.clone();

    let worker = tokio::task::spawn_blocking(move || -> Result<()> {
        let _health_scope = scope_engine_health(worker_health.clone());
        let _console_scope = console::scope_sidecar(worker_totals.clone());
        let _ledger_owner = cuteafd_ffi::memory_ledger::owner("sidecar/qwen3-tts");

        let mut tts = match NativeTts::create(
            &worker_spec.native_lib,
            &weight_plan.spec,
            worker_spec.device,
            total_required,
        )
        .map_err(anyhow::Error::from)
        .and_then(|mut engine| {
            upload_weights(&mut engine, &weight_plan)?;
            Ok(engine)
        }) {
            Ok(engine) => engine,
            Err(err) => {
                let _ = ready_tx.send(Err(err));
                return Ok(());
            }
        };
        drop(weight_plan);

        // Run one short startup warm-up synthesis (Talker + Code Predictor + 12Hz
        // F32 decoder) BEFORE reporting readiness so all cuBLAS kernels & workspaces
        // materialize before primary KV sizing (never bumping user request counters).
        if let Err(err) = warmup_native_tts(
            &mut tts,
            &worker_config,
            &worker_tokenizer,
            &worker_spec.default_voice,
        ) {
            let _ = ready_tx.send(Err(err));
            return Ok(());
        }

        let live_ledger = match tts.ledger().map_err(anyhow::Error::from) {
            Ok(l) => l,
            Err(err) => {
                let _ = ready_tx.send(Err(err));
                return Ok(());
            }
        };
        if let Err(err) = check_owners(&admitted, &live_ledger, "after warm-up") {
            let _ = ready_tx.send(Err(err));
            return Ok(());
        }
        let _ = ready_tx.send(Ok(live_ledger));

        while let Some(item) = rx.blocking_recv() {
            if item.reply.is_closed() {
                tracing::debug!(seed = item.seed, "skipping cancelled queued Qwen3-TTS request");
                continue;
            }
            if let Some(reason) = worker_health.reason() {
                let _ = item.reply.send(Err(SpeechError::Unavailable(reason)));
                continue;
            }
            // Catch unexpected panics inside per-request processing so we never
            // unwind and drop/cudaFree GPU handles while the primary model is
            // actively decoding on the shared CUDA context.
            let result = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                synthesize_utterance(
                    &mut tts,
                    &worker_config,
                    &worker_tokenizer,
                    &worker_spec.default_voice,
                    &item.request,
                    item.seed,
                    worker_spec.gpu_turn.as_deref(),
                    || item.reply.is_closed(),
                    &worker_health,
                    &worker_totals,
                    &worker_utterances,
                    &worker_frames,
                    &worker_truncations,
                )
            })) {
                Ok(res) => res,
                Err(_) => {
                    let reason = "qwen3-tts sidecar worker panicked during synthesis".to_owned();
                    tracing::error!(%reason);
                    worker_health.record_failure(reason.clone());
                    Err(SpeechError::Unavailable(reason))
                }
            };
            let _ = item.reply.send(result);
        }
        // If a fatal GPU fault occurred while serving, quarantine `tts` rather than
        // calling cudaFree/cublasDestroy on a faulted handle on the shared context.
        if !worker_health.is_healthy() {
            tracing::error!(
                "quarantining Qwen3-TTS sidecar GPU storage after fault to protect shared CUDA context"
            );
            std::mem::forget(tts);
        }
        Ok(())
    });

    let live_ledger = match ready_rx.await {
        Ok(Ok(ledger)) => ledger,
        Ok(Err(err)) => return Err(err).context("initializing in-process Qwen3-TTS sidecar"),
        Err(_) => {
            let join_err = worker.await;
            anyhow::bail!("in-process Qwen3-TTS sidecar worker exited during startup: {join_err:?}");
        }
    };

    let accounting = SidecarOwnerAccounting {
        sidecar: "qwen3-tts".into(),
        device: spec.device,
        weights_bytes: live_ledger.weights_bytes,
        kv_bytes: live_ledger.kv_bytes,
        workspace_bytes: live_ledger.workspace_bytes,
        graphs_bytes: live_ledger.graphs_bytes,
        graphs_resident_bytes: Some((0, 0)),
        graph_namespace: None,
        other_bytes: live_ledger.other_bytes,
        pool_tokens: u64::from(max_talker_positions),
        served_context: max_talker_positions as usize,
        ..Default::default()
    };
    let memory_guard = record_sidecar_owners(accounting)?;

    tracing::info!(
        model_id = %spec.model_id,
        aliases = ?spec.aliases,
        device = spec.device,
        default_voice = %spec.default_voice,
        weights_mib = live_ledger.weights_bytes / (1 << 20),
        kv_mib = live_ledger.kv_bytes / (1 << 20),
        workspace_mib = live_ledger.workspace_bytes / (1 << 20),
        omitted_encoder_tensors,
        omitted_encoder_mib,
        "in-process Qwen3-TTS sidecar ready"
    );

    let watcher = tokio::spawn(watch_sidecar_scheduler(worker, health.clone()));

    let backend: Arc<dyn SpeechBackend> = Arc::new(ChannelSpeechBackend {
        tx,
        health: health.clone(),
        next_seed: AtomicU64::new(1),
    });

    let stats_totals = totals.clone();
    let stats_provider: Arc<dyn Fn() -> serde_json::Value + Send + Sync> = Arc::new(move || {
        json!({
            "memory": sidecar_owners_snapshot("qwen3-tts"),
            "utterances_total": utterances_total.load(Ordering::Relaxed),
            "frames_generated_total": frames_total.load(Ordering::Relaxed),
            "max_frames_truncations_total": truncations_total.load(Ordering::Relaxed),
            "totals": stats_totals.snapshot(),
        })
    });

    let entry = SidecarEntry::from_tts_engine(
        spec.model_id.clone(),
        spec.aliases.clone(),
        health.witness(),
        config.advertised_voices(),
        config.advertised_languages(),
        backend.clone(),
        Some(stats_provider),
    );

    Ok(RunningTtsSidecar {
        entry,
        #[cfg(test)]
        backend,
        _memory_guard: memory_guard,
        _watcher: watcher,
    })
}

/// Deterministic 1-word startup warm-up pass exercising Talker prefill,
/// Code Predictor, Talker decode step, and explicit-F32 12Hz decoder before
/// reporting sidecar readiness.
fn warmup_native_tts(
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
fn build_fitting_prompts(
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

#[allow(clippy::too_many_arguments)]
fn synthesize_utterance(
    tts: &mut NativeTts,
    config: &Qwen3TtsConfig,
    tokenizer: &Qwen3TtsTokenizer,
    default_voice: &str,
    request: &ValidatedSpeechRequest,
    base_seed: u64,
    gpu_turn: Option<&GpuTurn>,
    is_cancelled: impl Fn() -> bool,
    health: &EngineHealth,
    totals: &EngineTotals,
    utterances_total: &AtomicU64,
    frames_total: &AtomicU64,
    truncations_total: &AtomicU64,
) -> Result<SpeechOutput, SpeechError> {
    let max_prefill_tokens = tts.max_prefill_tokens() as usize;
    let max_talker_positions = tts.max_talker_positions() as usize;
    let r = &config.root;
    let tc = &r.talker_config;

    synthesize_utterance_with_runner(
        config,
        tokenizer,
        default_voice,
        request,
        base_seed,
        max_prefill_tokens,
        max_talker_positions,
        gpu_turn,
        is_cancelled,
        health,
        totals,
        utterances_total,
        frames_total,
        truncations_total,
        |prompt, sampling| {
            tts.synthesize_piece(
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
            )
        },
    )
}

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
    mut run_piece: impl FnMut(&NonStreamingPrompt, &TtsSamplingParams) -> Result<(Vec<i16>, u32, bool), TtsError>,
) -> Result<SpeechOutput, SpeechError> {
    let resolved = config
        .resolve_voice_and_language(
            request.voice.as_deref(),
            request.language.as_deref(),
            default_voice,
        )
        .map_err(|err| {
            let msg = format!("{err:#}");
            let param = if msg.contains("language") { "language" } else { "voice" };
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

    let g = &config.generation;

    let mut all_pcm: Vec<i16> = Vec::new();
    let mut total_text_tokens = 0u64;
    let mut total_codec_frames = 0u64;
    let mut any_hit_max = false;
    let mut cancelled = false;

    totals.admitted(prompts.len(), 0);
    let synth_result = (|| -> Result<(), SpeechError> {
        for (piece_idx, prompt) in prompts.iter().enumerate() {
            if is_cancelled() {
                tracing::debug!(
                    piece_index = piece_idx,
                    total_pieces = prompts.len(),
                    "aborting Qwen3-TTS synthesis between pieces because caller disconnected"
                );
                cancelled = true;
                return Ok(());
            }

            let piece_tokens = prompt.text_ids.len();
            let max_frames = piece_max_frames(piece_tokens);
            total_text_tokens += piece_tokens as u64;

            // Independent per-piece seed derived deterministically from (base_seed, piece_idx).
            let piece_seed = base_seed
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

            // On 2-card TP2, take the shared GpuTurn per piece so native TTS CUDA
            // calls never race with paired peer pushes and the primary scheduler can
            // interleave cleanly between pieces.
            let turn = gpu_turn.map(GpuTurn::media);
            if turn.as_ref().is_some_and(|t| t.closed) {
                let reason = "primary TP2 GPU turn closed; refusing new TTS CUDA work".to_owned();
                health.record_failure(reason.clone());
                return Err(SpeechError::Unavailable(reason));
            }
            if is_cancelled() {
                drop(turn);
                tracing::debug!(
                    piece_index = piece_idx,
                    total_pieces = prompts.len(),
                    "aborting Qwen3-TTS synthesis after GpuTurn wait because caller disconnected"
                );
                cancelled = true;
                return Ok(());
            }
            let (pcm_piece, frames, hit_max) = run_piece(prompt, &sampling).map_err(|err| {
                match err {
                    TtsError::InvalidInput(msg) => SpeechError::BadRequest {
                        param: "input",
                        message: format!("invalid Qwen3-TTS synthesis input: {msg}"),
                    },
                    other => {
                        let reason = format!("qwen3-tts CUDA synthesis fault: {other}");
                        tracing::error!(%reason);
                        health.record_failure(reason.clone());
                        SpeechError::Unavailable(reason)
                    }
                }
            })?;
            drop(turn);

            if hit_max {
                any_hit_max = true;
                truncations_total.fetch_add(1, Ordering::Relaxed);
                tracing::warn!(
                    piece_index = piece_idx,
                    total_pieces = prompts.len(),
                    piece_text_tokens = piece_tokens,
                    max_frames,
                    speaker = %resolved.speaker,
                    language = %resolved.language_name,
                    "qwen3-tts piece reached max_frames cap without EOS; truncating cleanly"
                );
            }

            total_codec_frames += u64::from(frames);
            all_pcm.extend_from_slice(&pcm_piece);
        }
        Ok(())
    })();
    totals.output(total_codec_frames as usize);
    totals.retired();
    synth_result?;
    if cancelled {
        frames_total.fetch_add(total_codec_frames, Ordering::Relaxed);
        return Err(SpeechError::Unavailable(
            "speech request cancelled by client".into(),
        ));
    }

    utterances_total.fetch_add(1, Ordering::Relaxed);
    frames_total.fetch_add(total_codec_frames, Ordering::Relaxed);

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
    use cuteafd_api::speech::SpeechFormat;
    use std::path::Path;
    use std::sync::atomic::{AtomicBool, AtomicUsize};

    #[test]
    fn launcher_matches_cpu_plan_and_rejects_warm_owner_drift() {
        let output = std::process::Command::new("python3")
            .args([
                "-c",
                "import json,runpy; print(json.dumps(runpy.run_path('../../../scripts/lib/coordinator-gpus.py')['TTS_OWNER_BYTES']))",
            ])
            .output()
            .unwrap();
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        let owners: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        let mut ledger = required_cpu(&cuteafd_ffi::tts::TtsSpec {
            weight_bytes: owners["weights"].as_u64().unwrap(),
            ..Default::default()
        })
        .unwrap();
        ledger.utterances += 1;
        check_owners(&owners, &ledger, "warm").unwrap();
        ledger.workspace_bytes -= 256;
        ledger.kv_bytes += 256;
        assert!(check_owners(&owners, &ledger, "warm").is_err());
        ledger.graphs_bytes += 256;
        assert!(owner_bytes(&ledger).is_err());
        ledger.graphs_bytes = 0;
        ledger.other_bytes += 256;
        assert!(owner_bytes(&ledger).is_err());
    }

    fn write_byte_fallback_test_tokenizer(dir: &Path) {
        // Minimal byte-level BPE where ASCII chars + UTF-8 byte symbols map 1 byte -> 1 token,
        // so multi-byte UTF-8 chars expand to 3-4 tokens per char.
        let mut vocab = serde_json::Map::new();
        // Standard GPT-2 byte-to-unicode table so any arbitrary UTF-8 string encodes cleanly.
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

    #[test]
    fn oversized_tokenized_piece_splits_recursively_on_utf8_boundaries_and_preserves_health() {
        let dir = tempfile::tempdir().unwrap();
        write_byte_fallback_test_tokenizer(dir.path());
        let tok = Qwen3TtsTokenizer::from_snapshot(dir.path()).unwrap();
        let cfg = Qwen3TtsConfig::custom_voice_0b6_default();

        // 200 4-byte emoji characters fit under MAX_PIECE_CHARS (220 chars) as 1 splitter piece,
        // but byte-level tokenization expands them to 800 text tokens (+11 overhead = 811 > 512)!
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

        // Single unsplittable character exceeding a tiny prefill cap returns HTTP 400
        // WITHOUT poisoning EngineHealth!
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
            12, // 11 metadata overhead + 4 UTF-8 byte tokens = 15 > 12, 1 char cannot split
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
                // Simulate HTTP client disconnecting during piece 0!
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
        assert!(health.is_healthy(), "client disconnect must never mark engine unhealthy");
        assert_eq!(utterances.load(Ordering::Relaxed), 0);
        assert_eq!(frames.load(Ordering::Relaxed), 1);

        // Also verify oneshot::Sender::is_closed() triggers immediately when receiver is dropped.
        let (tx, rx) = oneshot::channel::<Result<SpeechOutput, SpeechError>>();
        assert!(!tx.is_closed());
        drop(rx);
        assert!(tx.is_closed());
    }

    #[test]
    fn gpu_turn_closed_refuses_cuda_work_and_marks_sidecar_unavailable() {
        let dir = tempfile::tempdir().unwrap();
        write_byte_fallback_test_tokenizer(dir.path());
        let tok = Qwen3TtsTokenizer::from_snapshot(dir.path()).unwrap();
        let cfg = Qwen3TtsConfig::custom_voice_0b6_default();

        let turn = Arc::new(GpuTurn::new());
        // Acquiring and dropping the scheduler turn closes it permanently.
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
    fn cancellation_during_blocked_gpu_turn_wait_skips_cuda_and_retires_totals() {
        let dir = tempfile::tempdir().unwrap();
        write_byte_fallback_test_tokenizer(dir.path());
        let tok = Qwen3TtsTokenizer::from_snapshot(dir.path()).unwrap();
        let cfg = Qwen3TtsConfig::custom_voice_0b6_default();

        let turn = Arc::new(GpuTurn::new());
        // Primary scheduler holds the turn so GpuTurn::media() blocks until offered.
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

        // Wait deterministically until the worker has completed its pre-turn
        // cancellation check (returning false) and registered as a blocked waiter
        // inside `GpuTurn::media()`, BEFORE marking the client disconnected.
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
        assert_eq!(
            cancel_checks.load(Ordering::SeqCst),
            1,
            "worker must have completed exactly its pre-turn check before blocking on GpuTurn"
        );
        client_gone.store(true, Ordering::Release);

        // With the waiter already registered on `GpuTurn`, a single `offer()` hands
        // off the turn and blocks until the woken worker sees cancellation, drops
        // its `MediaTurn`, and returns the turn to the scheduler.
        sched.offer().unwrap();

        let err = worker.join().unwrap().unwrap_err();
        assert!(matches!(err, SpeechError::Unavailable(_)));
        assert_eq!(
            cancel_checks.load(Ordering::SeqCst),
            2,
            "must check cancellation both before and after acquiring GpuTurn"
        );
        assert_eq!(native_calls.load(Ordering::SeqCst), 0);
        assert!(health.is_healthy(), "cancellation must never poison health");
        assert_eq!(totals.active(), 0, "cancelled request must retire totals");
        let snap = totals.snapshot();
        assert_eq!(snap["requests_admitted"], 1);
        assert_eq!(snap["requests_retired"], 1);
        assert_eq!(utterances.load(Ordering::Relaxed), 0);
        assert_eq!(frames.load(Ordering::Relaxed), 0);
        assert!(sched.check().is_ok(), "primary GpuTurn must stay healthy");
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

        // Startup warm-up must NOT bump user utterance counters.
        let stats_fn = running.entry().stats.expect("tts stats provider");
        let pre_stats = stats_fn();
        assert_eq!(pre_stats["utterances_total"], 0);
        assert_eq!(pre_stats["frames_generated_total"], 0);

        // Run a real synthesis through the live ChannelSpeechBackend -> worker thread.
        let out = running
            .backend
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
        assert!(out.codec_frames >= 2, "expected >=2 codec frames, got {}", out.codec_frames);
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
        assert!(peak > 500, "synthesized WAV is unexpectedly silent (peak={peak})");
        assert!(rms > 100.0, "synthesized WAV RMS too low ({rms:.1})");

        let wav = cuteafd_api::speech::encode_wav_pcm16_mono(&out.pcm_i16, out.sample_rate);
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
}
