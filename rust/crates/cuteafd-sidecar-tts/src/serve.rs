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
    memory_report::reconcile::{
        record_sidecar_owners, sidecar_owners_snapshot, SidecarMemoryTelemetryGuard,
        SidecarOwnerAccounting,
    },
};
use cuteafd_ffi::tts::{NativeTts, TtsSamplingParams};
use serde_json::json;
use tokio::sync::{mpsc, oneshot};

use crate::{
    config::Qwen3TtsConfig,
    splitter::{piece_max_frames, split_text_into_pieces, MAX_PIECE_CHARS},
    tokenizer::Qwen3TtsTokenizer,
    weights::{build_weight_plan, upload_weights},
};

const QUEUE_CAPACITY: usize = 64;

#[derive(Debug, Clone)]
pub struct InProcessTtsSidecarSpec {
    pub snapshot: PathBuf,
    pub model_id: String,
    pub aliases: Vec<String>,
    pub device: i32,
    pub default_voice: String,
    pub native_lib: PathBuf,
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
            device: args.tts_device.unwrap_or(default_device),
            default_voice: args.tts_default_voice.clone(),
            native_lib,
        })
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
    _memory_guard: SidecarMemoryTelemetryGuard,
    _watcher: tokio::task::JoinHandle<()>,
}

impl RunningTtsSidecar {
    pub fn entry(&self) -> SidecarEntry {
        self.entry.clone()
    }
}

/// Boot the in-process Qwen3-TTS-12Hz-0.6B-CustomVoice sidecar on its dedicated
/// serialized CUDA worker thread BEFORE the primary family loads.
pub async fn spawn_in_process_tts_sidecar(spec: InProcessTtsSidecarSpec) -> Result<RunningTtsSidecar> {
    let config = Arc::new(Qwen3TtsConfig::from_snapshot(&spec.snapshot)?);
    let tokenizer = Arc::new(Qwen3TtsTokenizer::from_snapshot(&spec.snapshot)?);
    let weight_plan = build_weight_plan(&spec.snapshot)?;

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
    ensure!(
        required_ledger.other_bytes == 0,
        "Qwen3-TTS required ledger reported forbidden nonzero other_bytes ({})",
        required_ledger.other_bytes
    );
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

        let live_ledger = match tts.ledger().map_err(anyhow::Error::from) {
            Ok(l) => l,
            Err(err) => {
                let _ = ready_tx.send(Err(err));
                return Ok(());
            }
        };
        let _ = ready_tx.send(Ok(live_ledger));

        while let Some(item) = rx.blocking_recv() {
            if let Some(reason) = worker_health.reason() {
                let _ = item.reply.send(Err(SpeechError::Unavailable(reason)));
                continue;
            }
            let result = synthesize_utterance(
                &mut tts,
                &worker_config,
                &worker_tokenizer,
                &worker_spec.default_voice,
                &item.request,
                item.seed,
                &worker_health,
                &worker_totals,
                &worker_utterances,
                &worker_frames,
                &worker_truncations,
            );
            let _ = item.reply.send(result);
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

    let backend = Arc::new(ChannelSpeechBackend {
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
        backend,
        Some(stats_provider),
    );

    Ok(RunningTtsSidecar {
        entry,
        _memory_guard: memory_guard,
        _watcher: watcher,
    })
}

#[allow(clippy::too_many_arguments)]
fn synthesize_utterance(
    tts: &mut NativeTts,
    config: &Qwen3TtsConfig,
    tokenizer: &Qwen3TtsTokenizer,
    default_voice: &str,
    request: &ValidatedSpeechRequest,
    base_seed: u64,
    health: &EngineHealth,
    totals: &EngineTotals,
    utterances_total: &AtomicU64,
    frames_total: &AtomicU64,
    truncations_total: &AtomicU64,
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

    let pieces = split_text_into_pieces(&request.input, MAX_PIECE_CHARS);
    if pieces.is_empty() {
        return Err(SpeechError::BadRequest {
            param: "input",
            message: "input produced zero synthesizable text pieces".into(),
        });
    }

    let r = &config.root;
    let tc = &r.talker_config;
    let g = &config.generation;

    let mut all_pcm: Vec<i16> = Vec::new();
    let mut total_text_tokens = 0u64;
    let mut total_codec_frames = 0u64;
    let mut any_hit_max = false;

    totals.admitted(pieces.len(), 0);
    let synth_result = (|| -> Result<(), SpeechError> {
        for (piece_idx, piece) in pieces.iter().enumerate() {
            let prompt = tokenizer
                .build_non_streaming_prompt(piece, &resolved, config)
                .map_err(|e| SpeechError::BadRequest {
                    param: "input",
                    message: format!("failed to tokenize speech piece: {e:#}"),
                })?;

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

            let (pcm_piece, frames, hit_max) = tts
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
                .map_err(|err| {
                    let reason = format!("qwen3-tts CUDA synthesis fault: {err}");
                    tracing::error!(%reason);
                    health.record_failure(reason.clone());
                    SpeechError::Unavailable(reason)
                })?;

            if hit_max {
                any_hit_max = true;
                truncations_total.fetch_add(1, Ordering::Relaxed);
                tracing::warn!(
                    piece_index = piece_idx,
                    total_pieces = pieces.len(),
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
