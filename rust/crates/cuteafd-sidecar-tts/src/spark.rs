//! Spark-hosted `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` worker (`SparkTtsWorker`) and
//! coordinator-side remote streaming backend (`RemoteSparkTtsBackend`) over authenticated
//! `CAFDSC03` TCP RPC (`#1290` Track 2 PR 2b).
//!
//! Contracts:
//! - Worker side (`start_spark_tts_worker`, registered into `cuteafd-daemon-shared` by
//!   `cuteafd-daemon`): boots on device 0's shared primary CUDA context inside `expertd-native`
//!   (both `--sidecar-only` and shared-expert ranks), keeps `CUDA_MODULE_LOADING=LAZY` on Spark
//!   workers, uploads static weights into exact 256 B-aligned arenas (`other_bytes == 0`), drops
//!   host staging immediately, runs one deterministic warm-up synthesis before readiness, and
//!   streams incremental 24 kHz PCM16 frame groups using `#1314` bounded cancellation checkpoints.
//! - Coordinator side (`RemoteSparkTtsBackend` + `connect_remote_spark_tts_sidecar`): verifies
//!   `plan_hash`, `rank`, `sidecar_only` worker mode (decoupled from `dedicated` fault isolation),
//!   capability `"qwen3-tts"`, model ID, optional revision, voices/languages, and exact native ledger
//!   (`other_bytes == 0`) via `PROBE` + `HEALTH`; charges `0 B` coordinator RTX VRAM and acquires
//!   zero `GpuTurn`; serves both `POST /v1/audio/speech` (WAV, streaming PCM, G.711, FFmpeg
//!   FLAC/MP3/Opus/AAC) and `/v1/realtime` streaming `Synthesizer` with cooperative `OP_TTS_CANCEL`
//!   barge-in drain and automatic 5 s `HEALTH` recovery on dedicated ranks.

use std::{
    future::Future,
    mem::ManuallyDrop,
    net::SocketAddr,
    path::PathBuf,
    pin::Pin,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Mutex,
    },
    time::{Duration, Instant},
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
use cuteafd_daemon_shared::{
    cuteafd_loader_placement::serving_capacity::spark_memory,
    cuteafd_loader_plan::plan::sidecar::{
        price_spark_sidecar, SidecarKind, SparkBlas, SM121_CUBLAS_INIT_BYTES, SM121_CUBLAS_THREAD_BYTES,
        TTS_NATIVE_LEDGER_BYTES, TTS_RPC_BUFFER_BYTES,
    },
    cuteafd_transport::sidecar_rpc::{
        encode_hex_32, parse_hex_32, SidecarAuthSecret, SidecarLedgerReport, SidecarModelMetadata,
        SidecarProbeResponse, SidecarRpcClient, SidecarRpcClientError, SidecarTtsChunkMeta,
        SidecarTtsDoneResponse, SidecarTtsExecutionError, SidecarTtsRequest, SidecarTtsStreamChunk,
        SidecarTtsStreamEvent, SidecarTtsCancelMetricsSnapshot, TtsCancelPhase, TTS_PCM_SAMPLE_RATE,
    },
    shared::{
        api::SidecarArgs,
        memory_report::reconcile::DEFAULT_SPARK_QUALIFICATION_BOUND_BYTES,
        placement::preweight::{
            self, SidecarOnlyReconcileReport, SidecarPreweightOwner,
        },
        qwen3_asr::{
            SparkTtsRuntime, SparkTtsWorkerSpec, WorkerFatalWake,
            DEFAULT_PROBE_SETTLING_TIMEOUT,
        },
    },
};
use cuteafd_ffi::{
    tts::{required_cpu, NativeTts, TtsError, TtsSamplingParams, TTS_SAMPLES_PER_FRAME},
    NativeLibrary,
};
use serde_json::{json, Value};
use tokio::sync::{mpsc, watch};

use crate::{
    config::Qwen3TtsConfig,
    serve::{
        build_fitting_prompts, speech_error_to_gateway, wait_watch_true, warmup_native_tts,
        HTTP_STREAM_CHUNK_CAP, REALTIME_AUDIO_OUT_CAP, REALTIME_SENTENCE_QUEUE_CAP,
        REALTIME_TRAILING_PERIOD_IDLE_FLUSH,
    },
    splitter::{
        piece_max_frames, split_sentences, split_text_into_pieces, StreamingSentenceSplitter,
        MAX_PIECE_CHARS,
    },
    tokenizer::Qwen3TtsTokenizer,
    weights::{build_weight_plan, upload_weights},
};

/// Validate CUDA device compatibility for Qwen3-TTS: discrete CUDA GPUs (`integrated == 0`)
/// everywhere, plus NVIDIA GB10 SM121 (`integrated == 1, sm == 12.1`) in Spark sidecar mode.
pub fn validate_tts_cuda_device(
    cuda_available: i32,
    integrated: i32,
    sm_major: i32,
    sm_minor: i32,
    allow_spark_sm121: bool,
    device: i32,
) -> Result<()> {
    ensure!(
        cuda_available != 0,
        "Qwen3-TTS sidecar requires a CUDA-capable GPU (device {device} unavailable)"
    );
    if integrated == 0 {
        return Ok(());
    }
    ensure!(
        allow_spark_sm121 && (sm_major, sm_minor) == (12, 1),
        "Qwen3-TTS sidecar requires a discrete CUDA GPU or SM121 GB10 Spark in Spark sidecar mode \
         (device {device}: integrated={integrated}, sm={sm_major}.{sm_minor}, spark_mode={allow_spark_sm121})"
    );
    Ok(())
}

// ============================================================================
// Spark Worker-Side TTS Runtime (`SparkTtsWorker`)
// ============================================================================

struct SparkTtsWorkItem {
    req: SidecarTtsRequest,
    cancelled: Arc<AtomicBool>,
    chunk_tx: std::sync::mpsc::SyncSender<SidecarTtsStreamChunk>,
    reply: std::sync::mpsc::SyncSender<
        std::result::Result<SidecarTtsDoneResponse, SidecarTtsExecutionError>,
    >,
}

/// Live Spark-hosted `Qwen3-TTS-0.6B` runtime owning one serialized CUDA worker OS thread.
pub struct SparkTtsWorker {
    ledger: SidecarLedgerReport,
    metadata: SidecarModelMetadata,
    work_tx: Mutex<Option<std::sync::mpsc::SyncSender<SparkTtsWorkItem>>>,
    worker_thread: Mutex<Option<std::thread::JoinHandle<()>>>,
    fatal_wake: WorkerFatalWake,
}

impl SparkTtsRuntime for SparkTtsWorker {
    fn ledger(&self) -> SidecarLedgerReport {
        self.ledger.clone()
    }

    fn model_metadata(&self) -> SidecarModelMetadata {
        self.metadata.clone()
    }

    fn synthesize(
        &self,
        req: SidecarTtsRequest,
        cancelled: Arc<AtomicBool>,
        emit: &mut dyn FnMut(SidecarTtsStreamChunk) -> bool,
    ) -> std::result::Result<SidecarTtsDoneResponse, SidecarTtsExecutionError> {
        if let Some(reason) = self.fatal_wake.reason() {
            return Err(SidecarTtsExecutionError::FatalCuda {
                code: 700,
                message: reason,
            });
        }
        let tx = self
            .work_tx
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
            .ok_or_else(|| {
                SidecarTtsExecutionError::Recoverable("Spark TTS worker is shutting down".into())
            })?;

        let (chunk_tx, chunk_rx) = std::sync::mpsc::sync_channel::<SidecarTtsStreamChunk>(8);
        let (reply_tx, reply_rx) = std::sync::mpsc::sync_channel(1);
        tx.send(SparkTtsWorkItem {
            req,
            cancelled: Arc::clone(&cancelled),
            chunk_tx,
            reply: reply_tx,
        })
        .map_err(|_| {
            SidecarTtsExecutionError::Recoverable("Spark TTS compute thread stopped".into())
        })?;

        // Relay incremental PCM16 chunks synchronously to the `CAFDSC03` streaming writer
        // until the worker closes `chunk_tx` (upon piece completion, cancel, or error).
        while let Ok(chunk) = chunk_rx.recv() {
            if !emit(chunk) {
                cancelled.store(true, Ordering::Release);
                drop(chunk_rx);
                break;
            }
        }

        reply_rx.recv().map_err(|_| {
            if let Some(reason) = self.fatal_wake.reason() {
                SidecarTtsExecutionError::FatalCuda {
                    code: 700,
                    message: reason,
                }
            } else {
                SidecarTtsExecutionError::Recoverable(
                    "Spark TTS compute thread dropped request".into(),
                )
            }
        })?
    }

    fn shutdown(&self) {
        drop(self.work_tx.lock().unwrap_or_else(|e| e.into_inner()).take());
        if let Some(handle) = self
            .worker_thread
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            let _ = handle.join();
        }
    }
}

impl Drop for SparkTtsWorker {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[allow(clippy::too_many_arguments)]
fn run_spark_tts_request_with_runner(
    config: &Qwen3TtsConfig,
    tokenizer: &Qwen3TtsTokenizer,
    default_voice: &str,
    max_prefill_tokens: usize,
    max_talker_positions: usize,
    next_seed: &AtomicU64,
    req: &SidecarTtsRequest,
    cancelled: &AtomicBool,
    chunk_tx: &std::sync::mpsc::SyncSender<SidecarTtsStreamChunk>,
    mut run_piece: impl FnMut(
        &crate::tokenizer::NonStreamingPrompt,
        &TtsSamplingParams,
        &mut dyn FnMut(&[i16]) -> bool,
    ) -> std::result::Result<(Vec<i16>, u32, bool), TtsError>,
) -> std::result::Result<SidecarTtsDoneResponse, SidecarTtsExecutionError> {
    if req.inject_prelaunch_alloc_failure {
        return Err(SidecarTtsExecutionError::Recoverable(
            "injected TTS pre-launch allocation failure (context clean)".into(),
        ));
    }
    if req
        .instructions
        .as_deref()
        .is_some_and(|s| !s.trim().is_empty())
    {
        return Err(SidecarTtsExecutionError::BadRequest {
            param: Some("instructions".into()),
            message: "instructions is unsupported on Qwen3-TTS-12Hz-0.6B-CustomVoice".into(),
        });
    }
    if req.text.trim().is_empty() {
        return Err(SidecarTtsExecutionError::BadRequest {
            param: Some("input".into()),
            message: "input text must not be empty or whitespace-only".into(),
        });
    }

    let resolved = config
        .resolve_voice_and_language(
            req.voice.as_deref(),
            req.language.as_deref(),
            default_voice,
        )
        .map_err(|err| {
            let message = format!("{err:#}");
            let param = if message.contains("language") {
                "language"
            } else {
                "voice"
            };
            SidecarTtsExecutionError::BadRequest {
                param: Some(param.to_owned()),
                message,
            }
        })?;

    if cancelled.load(Ordering::Acquire) {
        return Err(SidecarTtsExecutionError::Cancelled(
            TtsCancelPhase::PreSynthesize,
        ));
    }

    let max_piece_chars = req.max_piece_chars.unwrap_or(MAX_PIECE_CHARS);
    let raw_pieces = if req.stream {
        split_sentences(&req.text, max_piece_chars)
    } else {
        split_text_into_pieces(&req.text, max_piece_chars)
    };
    if raw_pieces.is_empty() {
        return Err(SidecarTtsExecutionError::BadRequest {
            param: Some("input".into()),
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
    )
    .map_err(|err| match err {
        SpeechError::BadRequest { param, message } => SidecarTtsExecutionError::BadRequest {
            param: Some(param.to_owned()),
            message,
        },
        SpeechError::Unavailable(msg)
        | SpeechError::Busy(msg)
        | SpeechError::Evicted(msg)
        | SpeechError::Internal(msg) => {
            SidecarTtsExecutionError::Recoverable(msg)
        }
    })?;

    if cancelled.load(Ordering::Acquire) {
        return Err(SidecarTtsExecutionError::Cancelled(
            TtsCancelPhase::PreSynthesize,
        ));
    }

    let base_seed = if req.utterance_seed == 0 {
        next_seed.fetch_add(1, Ordering::Relaxed)
    } else {
        req.utterance_seed
    };

    let g = &config.generation;
    let mut chunk_index = 0u32;
    let mut total_frames = 0u64;
    let mut total_samples = 0u64;
    let mut total_text_tokens = 0u64;
    let mut any_hit_max = false;

    for (local_idx, prompt) in prompts.iter().enumerate() {
        if cancelled.load(Ordering::Acquire) {
            let phase = if local_idx == 0 {
                TtsCancelPhase::PreSynthesize
            } else {
                TtsCancelPhase::BetweenPieces
            };
            return Err(SidecarTtsExecutionError::Cancelled(phase));
        }

        let piece_idx = req.piece_index_offset.saturating_add(local_idx);
        let piece_tokens = prompt.text_ids.len();
        let max_frames = piece_max_frames(piece_tokens);
        let piece_seed = base_seed
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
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

        let mut mid_piece_cancelled = false;
        let piece_res = run_piece(prompt, &sampling, &mut |tile_pcm| {
            if cancelled.load(Ordering::Acquire) {
                mid_piece_cancelled = true;
                return false;
            }
            if !tile_pcm.is_empty() {
                let frames = (tile_pcm.len() / TTS_SAMPLES_PER_FRAME) as u64;
                total_frames = total_frames.saturating_add(frames);
                total_samples = total_samples.saturating_add(tile_pcm.len() as u64);
                let chunk = SidecarTtsStreamChunk {
                    meta: SidecarTtsChunkMeta {
                        sample_rate: SPEECH_SAMPLE_RATE,
                        codec_frames: frames,
                        text_tokens: 0, // credited once on the piece's final chunk
                        hit_max_frames: false,
                        piece_index: local_idx as u32,
                        chunk_index,
                    },
                    pcm_i16: tile_pcm.to_vec(),
                };
                chunk_index = chunk_index.saturating_add(1);
                if chunk_tx.send(chunk).is_err() {
                    mid_piece_cancelled = true;
                    return false;
                }
            }
            if cancelled.load(Ordering::Acquire) {
                mid_piece_cancelled = true;
                return false;
            }
            true
        });

        // Sticky CUDA context faults MUST take priority over simultaneous cancellation so a
        // concurrent cancel can never mask a poisoned CUDA context and bypass quarantine.
        if let Err(ref err) = piece_res {
            if err.is_sticky_cuda_fault() {
                let code = err.native_status_code().unwrap_or(700);
                return Err(SidecarTtsExecutionError::FatalCuda {
                    code,
                    message: format!("Qwen3-TTS native CUDA fault: {err}"),
                });
            }
        }

        if mid_piece_cancelled || cancelled.load(Ordering::Acquire) {
            return Err(SidecarTtsExecutionError::Cancelled(TtsCancelPhase::MidPiece));
        }

        match piece_res {
            Ok((tail_pcm, tail_frames, hit_max)) => {
                any_hit_max |= hit_max;
                total_frames = total_frames.saturating_add(u64::from(tail_frames));
                total_samples = total_samples.saturating_add(tail_pcm.len() as u64);
                total_text_tokens = total_text_tokens.saturating_add(piece_tokens as u64);
                let chunk = SidecarTtsStreamChunk {
                    meta: SidecarTtsChunkMeta {
                        sample_rate: SPEECH_SAMPLE_RATE,
                        codec_frames: u64::from(tail_frames),
                        text_tokens: piece_tokens as u64,
                        hit_max_frames: hit_max,
                        piece_index: local_idx as u32,
                        chunk_index,
                    },
                    pcm_i16: tail_pcm,
                };
                chunk_index = chunk_index.saturating_add(1);
                if chunk_tx.send(chunk).is_err() {
                    return Err(SidecarTtsExecutionError::Cancelled(TtsCancelPhase::MidPiece));
                }
            }
            Err(TtsError::InvalidInput(msg)) => {
                return Err(SidecarTtsExecutionError::BadRequest {
                    param: Some("input".into()),
                    message: format!("invalid Qwen3-TTS synthesis input: {msg}"),
                });
            }
            Err(err) => {
                if err.is_sticky_cuda_fault() {
                    let code = err.native_status_code().unwrap_or(700);
                    return Err(SidecarTtsExecutionError::FatalCuda {
                        code,
                        message: format!("Qwen3-TTS native CUDA fault: {err}"),
                    });
                }
                return Err(SidecarTtsExecutionError::Recoverable(format!(
                    "Qwen3-TTS non-sticky native error: {err}"
                )));
            }
        }
    }

    Ok(SidecarTtsDoneResponse {
        request_id: req.request_id.clone(),
        sample_rate: SPEECH_SAMPLE_RATE,
        total_frames,
        total_samples,
        text_tokens: total_text_tokens,
        pieces: prompts.len() as u32,
        hit_max_frames: any_hit_max,
        speaker: resolved.speaker,
        language: resolved.language_name,
        queue_wait_ms: 0.0,
        first_chunk_ms: 0.0,
        synth_ms: 0.0,
    })
}

/// Boot Spark-hosted `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` on device 0's shared primary CUDA
/// context inside `expertd-native` (registered via `register_spark_tts_worker` in `cuteafd`).
pub fn start_spark_tts_worker(
    spec: &SparkTtsWorkerSpec,
    native_lib_path: PathBuf,
    device_budget: u64,
    rank: usize,
    fatal_wake: WorkerFatalWake,
) -> Result<Arc<dyn SparkTtsRuntime>> {
    let config = Arc::new(Qwen3TtsConfig::from_snapshot(&spec.snapshot)?);
    let tokenizer = Arc::new(Qwen3TtsTokenizer::from_snapshot(&spec.snapshot)?);
    let _ = config
        .resolve_voice_and_language(None, None, &spec.default_voice)
        .with_context(|| {
            format!(
                "validating Spark Qwen3-TTS default voice {:?}",
                spec.default_voice
            )
        })?;

    let (work_tx, work_rx) = std::sync::mpsc::sync_channel::<SparkTtsWorkItem>(4);
    let (ready_tx, ready_rx) =
        std::sync::mpsc::sync_channel::<Result<(SidecarLedgerReport, SidecarModelMetadata)>>(1);

    let worker_spec = spec.clone();
    let worker_config = Arc::clone(&config);
    let worker_tokenizer = Arc::clone(&tokenizer);
    let worker_fatal = fatal_wake.clone();

    let worker_thread = std::thread::Builder::new()
        .name(format!("spark{rank}-tts-sidecar"))
        .spawn(move || {
            let boot = (|| -> Result<(NativeTts, SidecarLedgerReport, SidecarModelMetadata)> {
                let weight_plan = build_weight_plan(&worker_spec.snapshot)?;
                let cpu_ledger = required_cpu(&weight_plan.spec)?;
                ensure!(
                    cpu_ledger.other_bytes == 0 && cpu_ledger.graphs_bytes == 0,
                    "spark{rank} Qwen3-TTS CPU ledger has unexpected other/graph bytes: {cpu_ledger:?}"
                );

                // SAFETY: `NativeLibrary` stays alive for device validation and memory query.
                let library = unsafe { NativeLibrary::load(&native_lib_path)? };
                library.cuda_set_device(0)?;
                let gpu = library.cuda_device_info(0)?;
                validate_tts_cuda_device(
                    gpu.cuda_available,
                    gpu.integrated,
                    gpu.compute_capability_major,
                    gpu.compute_capability_minor,
                    true,
                    0,
                )?;

                let native_req = NativeTts::required(&native_lib_path, &weight_plan.spec)?;
                ensure!(
                    native_req.weights_bytes == cpu_ledger.weights_bytes
                        && native_req.kv_bytes == cpu_ledger.kv_bytes
                        && native_req.workspace_bytes == cpu_ledger.workspace_bytes
                        && native_req.graphs_bytes == 0
                        && native_req.other_bytes == 0,
                    "spark{rank} Qwen3-TTS native ledger mismatch: native={native_req:?} cpu={cpu_ledger:?}"
                );
                let total_needed = native_req.total_bytes()?;
                ensure!(
                    total_needed <= device_budget,
                    "spark{rank} Qwen3-TTS sidecar native ledger ({total_needed} B) exceeds device budget ({device_budget} B)"
                );
                let (free_bytes, _) = library.cuda_allocatable_memory_info()?;
                ensure!(
                    (free_bytes as u64) >= total_needed,
                    "spark{rank} insufficient allocatable memory for Qwen3-TTS: need {total_needed} B, free {free_bytes} B"
                );

                let _ledger_owner = cuteafd_ffi::memory_ledger::owner("sidecar/qwen3-tts");
                let mut tts = NativeTts::create(
                    &native_lib_path,
                    &weight_plan.spec,
                    0,
                    total_needed,
                )?;
                upload_weights(&mut tts, &weight_plan)?;
                let max_prefill = weight_plan.spec.max_prefill_tokens;
                let max_talker = weight_plan.spec.max_talker_positions;
                let max_decode = weight_plan.spec.max_decode_frames;
                // Drop ~2.16 GiB host staging immediately after upload (RFC §2.2).
                drop(weight_plan);

                // Run ONE deterministic startup warm-up pass so SM121 cuBLAS kernels & workspaces
                // materialize BEFORE PreweightMemorySample and before any live expert RPCs.
                warmup_native_tts(
                    &mut tts,
                    &worker_config,
                    &worker_tokenizer,
                    &worker_spec.default_voice,
                )?;

                let live = tts.ledger()?;
                ensure!(
                    live.other_bytes == 0
                        && live.graphs_bytes == 0
                        && live.weights_bytes == cpu_ledger.weights_bytes
                        && live.kv_bytes == cpu_ledger.kv_bytes
                        && live.workspace_bytes == cpu_ledger.workspace_bytes,
                    "spark{rank} Qwen3-TTS post-warmup ledger drift: live={live:?} expected={cpu_ledger:?}"
                );

                let ledger_report = SidecarLedgerReport {
                    sidecar: "qwen3-tts".into(),
                    device: 0,
                    weights_bytes: live.weights_bytes,
                    kv_bytes: live.kv_bytes,
                    workspace_bytes: live.workspace_bytes,
                    graphs_bytes: live.graphs_bytes,
                    other_bytes: live.other_bytes,
                    pool_tokens: u64::from(max_talker),
                    served_context: max_talker as usize,
                    rpc_buffer_cap_bytes: TTS_RPC_BUFFER_BYTES,
                };
                let metadata = SidecarModelMetadata {
                    kind: "qwen3-tts".into(),
                    model_id: worker_spec.model_id.clone(),
                    revision: worker_spec.revision.clone(),
                    pool_tokens: u64::from(max_talker),
                    max_new_tokens: max_decode as usize,
                    tied_weights: false,
                    voices: worker_config.advertised_voices(),
                    languages: worker_config.advertised_languages(),
                    sample_rate: Some(TTS_PCM_SAMPLE_RATE),
                    max_prefill_tokens: Some(max_prefill),
                    max_talker_positions: Some(max_talker),
                    max_decode_frames: Some(max_decode),
                };
                Ok((tts, ledger_report, metadata))
            })();

            let mut tts = match boot {
                Ok((tts, ledger, metadata)) => {
                    let _ = ready_tx.send(Ok((ledger, metadata)));
                    // Wrap in ManuallyDrop so sticky CUDA faults quarantine the poisoned context.
                    ManuallyDrop::new(tts)
                }
                Err(err) => {
                    let _ = ready_tx.send(Err(err));
                    return;
                }
            };

            let max_prefill = tts.max_prefill_tokens() as usize;
            let max_talker = tts.max_talker_positions() as usize;
            let next_seed = AtomicU64::new(1);
            let mut sticky_faulted = false;

            while let Ok(item) = work_rx.recv() {
                let r = &worker_config.root;
                let tc = &r.talker_config;
                let res = run_spark_tts_request_with_runner(
                    &worker_config,
                    &worker_tokenizer,
                    &worker_spec.default_voice,
                    max_prefill,
                    max_talker,
                    &next_seed,
                    &item.req,
                    &item.cancelled,
                    &item.chunk_tx,
                    |prompt, sampling, checkpoint| {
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
                            checkpoint,
                        )
                    },
                );
                // Close chunk_tx BEFORE sending terminal reply so the RPC streaming loop
                // drains every emitted chunk in order before reading the final status.
                drop(item.chunk_tx);
                if let Err(SidecarTtsExecutionError::FatalCuda { code, ref message }) = res {
                    let attribution = format!(
                        "fatal sticky CUDA fault in sidecar/qwen3-tts on spark{rank}: code {code}: {message}"
                    );
                    tracing::error!("{attribution}");
                    sticky_faulted = true;
                    worker_fatal.notify_fatal(attribution.clone());
                    let _ = item.reply.send(Err(SidecarTtsExecutionError::FatalCuda {
                        code,
                        message: attribution,
                    }));
                    break;
                }
                let _ = item.reply.send(res);
            }

            if !sticky_faulted && !worker_fatal.is_fatal() {
                // SAFETY: worker exited cleanly without sticky CUDA fault; safe to destroy arenas.
                unsafe {
                    ManuallyDrop::drop(&mut tts);
                }
            } else {
                tracing::error!(
                    rank,
                    "quarantining Spark Qwen3-TTS GPU storage after sticky CUDA fault"
                );
            }
        })
        .context("spawning Spark Qwen3-TTS compute thread")?;

    let (ledger, metadata) = ready_rx
        .recv()
        .context("Spark Qwen3-TTS compute thread exited before readiness")??;

    Ok(Arc::new(SparkTtsWorker {
        ledger,
        metadata,
        work_tx: Mutex::new(Some(work_tx)),
        worker_thread: Mutex::new(Some(worker_thread)),
        fatal_wake,
    }))
}

// ============================================================================
// Coordinator-Side Remote Spark TTS Backend (`RemoteSparkTtsBackend`)
// ============================================================================

/// Configuration for connecting the coordinator (`raptor`) to a Spark-hosted `Qwen3-TTS-0.6B`
/// sidecar over `CAFDSC03`.
#[derive(Debug, Clone)]
pub struct RemoteSparkTtsSpec {
    pub peer: SocketAddr,
    pub secret: SidecarAuthSecret,
    pub plan_hash: [u8; 32],
    pub spark_rank: usize,
    pub model_id: String,
    pub revision: Option<String>,
    pub aliases: Vec<String>,
    pub default_voice: String,
    pub deduction_bytes: Option<u64>,
    pub native_ledger_bytes: Option<u64>,
    pub blas_bytes: Option<u64>,
    /// True when the Spark worker runs in `--sidecar-only` worker mode (no primary experts
    /// or engram on this rank; includes both pure idle Sparks and encoder/drafter-only ranks).
    pub sidecar_only: bool,
    /// True ONLY when the Spark rank is truly dedicated (`experts=0, engram=0, encoder=0,
    /// audio=0, drafter=0`), enabling independent `503` + 5 s `HEALTH` recovery and
    /// standalone `--sidecar-only` Interval-1 reconciliation.
    pub dedicated: bool,
    pub placement_reason: String,
    pub health_poll_interval: Duration,
    pub probe_settling_timeout: Duration,
    pub install_process_deductions: bool,
}

impl RemoteSparkTtsSpec {
    pub fn from_args(args: &SidecarArgs) -> Result<Self> {
        let peer_str = args
            .tts_peer
            .as_deref()
            .context("--sidecar-tts-peer is required for Spark-hosted Qwen3-TTS")?;
        let peer: SocketAddr = peer_str
            .parse()
            .with_context(|| format!("invalid --sidecar-tts-peer {peer_str:?}"))?;
        let auth_file = args
            .tts_auth_file
            .as_ref()
            .context("--sidecar-tts-auth-file is required for Spark-hosted Qwen3-TTS")?;
        let secret = SidecarAuthSecret::load_from_file(auth_file)?;
        let plan_hash_str = args
            .tts_plan_hash
            .as_deref()
            .context("--sidecar-tts-plan-hash is required for Spark-hosted Qwen3-TTS")?;
        let plan_hash = parse_hex_32(plan_hash_str)?;
        let spark_rank = args
            .tts_spark_rank
            .context("--sidecar-tts-spark-rank is required for Spark-hosted Qwen3-TTS")?;
        ensure!(
            spark_rank < 8,
            "--sidecar-tts-spark-rank must be in 0..=7 (got {spark_rank})"
        );
        let model_id = args.resolved_tts_model_id();
        let aliases = args.resolved_tts_aliases(&model_id)?;
        let sidecar_only = args.tts_sidecar_only || args.tts_dedicated;
        let placement_reason = args.tts_placement_reason.clone().unwrap_or_else(|| {
            if args.tts_dedicated {
                format!("idle Spark spark{spark_rank} (--sidecar-only)")
            } else if sidecar_only {
                format!("encoder/drafter Spark spark{spark_rank} (--sidecar-only)")
            } else {
                format!("shared expert Spark spark{spark_rank}")
            }
        });
        let (deduction_bytes, blas_bytes) = args.spark_audio_charges(SidecarKind::Tts)?;
        Ok(Self {
            peer,
            secret,
            plan_hash,
            spark_rank,
            model_id,
            revision: args.tts_revision.clone(),
            aliases,
            default_voice: args.tts_default_voice.clone(),
            deduction_bytes,
            native_ledger_bytes: args.tts_native_ledger_bytes,
            blas_bytes,
            sidecar_only,
            dedicated: args.tts_dedicated,
            placement_reason,
            health_poll_interval: Duration::from_secs(5),
            probe_settling_timeout: DEFAULT_PROBE_SETTLING_TIMEOUT,
            install_process_deductions: true,
        })
    }
}

struct RemoteTtsHealthState {
    healthy: AtomicBool,
    reason: Mutex<Option<String>>,
    last_cancel_metrics: Mutex<SidecarTtsCancelMetricsSnapshot>,
    last_worker_rss: AtomicU64,
}

impl RemoteTtsHealthState {
    fn new(initial_rss: u64, initial_cancel: SidecarTtsCancelMetricsSnapshot) -> Arc<Self> {
        Arc::new(Self {
            healthy: AtomicBool::new(true),
            reason: Mutex::new(None),
            last_cancel_metrics: Mutex::new(initial_cancel),
            last_worker_rss: AtomicU64::new(initial_rss),
        })
    }

    fn mark_unhealthy(&self, reason: impl Into<String>) {
        let msg = reason.into();
        *self.reason.lock().unwrap_or_else(|e| e.into_inner()) = Some(msg);
        self.healthy.store(false, Ordering::Release);
    }

    fn mark_healthy(&self) {
        *self.reason.lock().unwrap_or_else(|e| e.into_inner()) = None;
        self.healthy.store(true, Ordering::Release);
    }

    fn current_reason(&self) -> Option<String> {
        if self.healthy.load(Ordering::Acquire) {
            None
        } else {
            Some(
                self.reason
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clone()
                    .unwrap_or_else(|| "remote Spark TTS sidecar unavailable".into()),
            )
        }
    }

    fn witness(self: &Arc<Self>) -> cuteafd_api::openai::health::HealthWitness {
        let state = Arc::clone(self);
        cuteafd_api::openai::health::HealthWitness(Arc::new(move || state.current_reason()))
    }
}

#[derive(Default)]
struct RemoteTtsCounters {
    utterances_total: AtomicU64,
    frames_generated_total: AtomicU64,
    max_frames_truncations_total: AtomicU64,
    next_req_seq: AtomicU64,
    next_seed: AtomicU64,
}

fn map_param_static(param: Option<&str>) -> &'static str {
    match param {
        Some("model") => "model",
        Some("voice") => "voice",
        Some("language") => "language",
        Some("instructions") => "instructions",
        Some("speed") => "speed",
        Some("response_format") => "response_format",
        Some("stream_format") => "stream_format",
        _ => "input",
    }
}

fn map_rpc_error_to_speech(
    err: SidecarRpcClientError,
    spark_rank: usize,
    dedicated: bool,
    health: &RemoteTtsHealthState,
) -> SpeechError {
    match err {
        SidecarRpcClientError::BadRequest(message) => SpeechError::BadRequest {
            param: "input",
            message,
        },
        SidecarRpcClientError::BadRequestParam { param, message } => SpeechError::BadRequest {
            param: map_param_static(param.as_deref()),
            message,
        },
        SidecarRpcClientError::QueueFull { message, .. } => SpeechError::Unavailable(message),
        SidecarRpcClientError::Recoverable(message) => SpeechError::Unavailable(message),
        SidecarRpcClientError::Cancelled => {
            SpeechError::Unavailable("speech synthesis cancelled".into())
        }
        SidecarRpcClientError::FatalCuda(msg) => {
            let reason = format!("spark{spark_rank} sticky CUDA fault: {msg}");
            health.mark_unhealthy(reason.clone());
            SpeechError::Unavailable(reason)
        }
        SidecarRpcClientError::Transport(msg) => {
            let reason = format!("spark{spark_rank} CAFDSC03 transport error: {msg}");
            if dedicated {
                health.mark_unhealthy(reason.clone());
            }
            SpeechError::Unavailable(reason)
        }
    }
}

/// Coordinator-side streaming TTS backend talking to a GB10 Spark `Qwen3-TTS-0.6B` worker
/// over authenticated `CAFDSC03` TCP RPC.
///
/// Implements BOTH `cuteafd_api::speech::SpeechBackend` (serving `POST /v1/audio/speech` for
/// WAV, streaming PCM, G.711, and FFmpeg FLAC/MP3/Opus/AAC) AND `cuteafd_api::gateway::Synthesizer`
/// (serving `/v1/realtime` incremental streaming audio deltas with cooperative `OP_TTS_CANCEL`
/// barge-in). Acquires zero coordinator RTX VRAM and zero `GpuTurn`.
#[derive(Clone)]
pub struct RemoteSparkTtsBackend {
    client: SidecarRpcClient,
    spark_rank: usize,
    dedicated: bool,
    default_voice: String,
    health: Arc<RemoteTtsHealthState>,
    counters: Arc<RemoteTtsCounters>,
}

impl RemoteSparkTtsBackend {
    fn next_request_id(&self, prefix: &str) -> String {
        let seq = self.counters.next_req_seq.fetch_add(1, Ordering::Relaxed) + 1;
        format!("{prefix}-{}-{seq}", std::process::id())
    }

    fn next_seed(&self) -> u64 {
        self.counters.next_seed.fetch_add(1, Ordering::Relaxed) + 1
    }

    fn fire_cooperative_cancel(client: SidecarRpcClient, request_id: String) {
        tokio::spawn(async move {
            let _ = tokio::time::timeout(Duration::from_secs(2), client.cancel_tts(&request_id))
                .await;
        });
    }

    async fn open_streaming_chunks(
        &self,
        req: SidecarTtsRequest,
        external_cancel: Option<Arc<AtomicBool>>,
        channel_cap: usize,
    ) -> std::result::Result<SpeechChunkReceiver, SpeechError> {
        let (rx, _done_pieces_rx) = self
            .open_streaming_chunks_with_done(req, external_cancel, channel_cap)
            .await?;
        Ok(rx)
    }

    async fn open_streaming_chunks_with_done(
        &self,
        req: SidecarTtsRequest,
        external_cancel: Option<Arc<AtomicBool>>,
        channel_cap: usize,
    ) -> std::result::Result<(SpeechChunkReceiver, tokio::sync::oneshot::Receiver<u32>), SpeechError> {
        if let Some(reason) = self.health.current_reason() {
            return Err(SpeechError::Unavailable(reason));
        }
        let req_id = req.request_id.clone();
        let mut rpc_stream = self
            .client
            .start_tts_stream(&req)
            .await
            .map_err(|err| map_rpc_error_to_speech(err, self.spark_rank, self.dedicated, &self.health))?;

        let (tx, rx) = mpsc::channel::<Result<SpeechChunk, SpeechError>>(channel_cap.max(1) + 1);
        let (done_tx, done_rx) = tokio::sync::oneshot::channel::<u32>();
        let client = self.client.clone();
        let health = Arc::clone(&self.health);
        let counters = Arc::clone(&self.counters);
        let spark_rank = self.spark_rank;
        let dedicated = self.dedicated;
        let count_utterance = req.count_utterance;

        tokio::spawn(async move {
            loop {
                if external_cancel
                    .as_ref()
                    .is_some_and(|c| c.load(Ordering::Acquire))
                    || tx.is_closed()
                {
                    drop(rpc_stream);
                    Self::fire_cooperative_cancel(client, req_id);
                    return;
                }
                let next_ev = tokio::select! {
                    biased;
                    _ = tx.closed() => {
                        drop(rpc_stream);
                        Self::fire_cooperative_cancel(client, req_id);
                        return;
                    }
                    ev = rpc_stream.next_event(None) => ev,
                };
                match next_ev {
                    Ok(Some(SidecarTtsStreamEvent::Chunk(chunk))) => {
                        if external_cancel
                            .as_ref()
                            .is_some_and(|c| c.load(Ordering::Acquire))
                        {
                            drop(rpc_stream);
                            Self::fire_cooperative_cancel(client, req_id);
                            return;
                        }
                        let speech_chunk = SpeechChunk {
                            pcm_i16: chunk.pcm_i16,
                            sample_rate: chunk.meta.sample_rate,
                            text_tokens: chunk.meta.text_tokens,
                            codec_frames: chunk.meta.codec_frames,
                            hit_max_frames: chunk.meta.hit_max_frames,
                        };
                        if speech_chunk.hit_max_frames {
                            counters
                                .max_frames_truncations_total
                                .fetch_add(1, Ordering::Relaxed);
                        }
                        counters
                            .frames_generated_total
                            .fetch_add(speech_chunk.codec_frames, Ordering::Relaxed);
                        if tx.send(Ok(speech_chunk)).await.is_err() {
                            drop(rpc_stream);
                            Self::fire_cooperative_cancel(client, req_id);
                            return;
                        }
                    }
                    Ok(Some(SidecarTtsStreamEvent::Done(done))) => {
                        if count_utterance {
                            counters.utterances_total.fetch_add(1, Ordering::Relaxed);
                        }
                        let _ = done_tx.send(done.pieces);
                        return;
                    }
                    Ok(None) => return,
                    Err(err) => {
                        let mapped = map_rpc_error_to_speech(err, spark_rank, dedicated, &health);
                        let _ = tx.send(Err(mapped)).await;
                        return;
                    }
                }
            }
        });
        Ok((rx, done_rx))
    }
}

impl SpeechBackend for RemoteSparkTtsBackend {
    fn synthesize(&self, request: ValidatedSpeechRequest) -> SpeechFuture {
        let backend = self.clone();
        let req = SidecarTtsRequest {
            request_id: self.next_request_id("tts-wav"),
            text: request.input,
            voice: request.voice.or_else(|| Some(self.default_voice.clone())),
            language: request.language,
            instructions: None,
            stream: false,
            max_piece_chars: None,
            utterance_seed: self.next_seed(),
            piece_index_offset: 0,
            deadline_ms: 0,
            count_utterance: true,
            inject_prelaunch_alloc_failure: false,
        };
        Box::pin(async move {
            let mut rx = backend
                .open_streaming_chunks(req, None, HTTP_STREAM_CHUNK_CAP)
                .await?;
            let mut all_pcm = Vec::new();
            let mut total_text_tokens = 0u64;
            let mut total_codec_frames = 0u64;
            let mut any_hit_max = false;
            let mut sample_rate = SPEECH_SAMPLE_RATE;
            while let Some(item) = rx.recv().await {
                let chunk = item?.check_native_rate()?;
                sample_rate = chunk.sample_rate;
                total_text_tokens = total_text_tokens.saturating_add(chunk.text_tokens);
                total_codec_frames = total_codec_frames.saturating_add(chunk.codec_frames);
                any_hit_max |= chunk.hit_max_frames;
                all_pcm.extend_from_slice(&chunk.pcm_i16);
            }
            if total_codec_frames == 0 {
                if let Some(reason) = backend.health.current_reason() {
                    return Err(SpeechError::Unavailable(reason));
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
        let backend = self.clone();
        let req = SidecarTtsRequest {
            request_id: self.next_request_id("tts-stream"),
            text: request.input,
            voice: request.voice.or_else(|| Some(self.default_voice.clone())),
            language: request.language,
            instructions: None,
            // This wire flag selects sentence splitting, independent of chunk delivery.
            stream: request.response_format != cuteafd_api::speech::SpeechFormat::Wav,
            max_piece_chars: None,
            utterance_seed: self.next_seed(),
            piece_index_offset: 0,
            deadline_ms: 0,
            count_utterance: true,
            inject_prelaunch_alloc_failure: false,
        };
        Box::pin(async move {
            backend
                .open_streaming_chunks(req, None, HTTP_STREAM_CHUNK_CAP)
                .await
        })
    }
}

impl Synthesizer for RemoteSparkTtsBackend {
    fn synthesize_stream(
        &self,
        req: SynthesisRequest,
        mut text_rx: mpsc::Receiver<String>,
        cancel: watch::Receiver<bool>,
    ) -> Pin<Box<dyn Future<Output = Result<AudioChunkStream, GatewayError>> + Send + 'static>>
    {
        let backend = self.clone();
        let base_seed = self.next_seed();
        Box::pin(async move {
            if let Some(reason) = backend.health.current_reason() {
                return Err(GatewayError::new(ErrorKind::Overloaded, reason)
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
            let voice = req
                .voice
                .clone()
                .or_else(|| Some(backend.default_voice.clone()));
            let language = req.language.clone();
            let cancelled = Arc::new(AtomicBool::new(*cancel.borrow()));
            let (audio_tx, audio_rx) =
                mpsc::channel::<Result<AudioChunk, GatewayError>>(REALTIME_AUDIO_OUT_CAP);

            if cancelled.load(Ordering::Acquire) {
                drop(audio_tx);
                return Ok(audio_chunk_stream_from_receiver(audio_rx, || {}));
            }

            let (sentence_tx, mut sentence_rx) =
                mpsc::channel::<String>(REALTIME_SENTENCE_QUEUE_CAP);

            // Stage 1: identical incremental StreamingSentenceSplitter + 150 ms trailing-period
            // idle flush as local in-process Qwen3-TTS.
            let mut split_cancel = cancel.clone();
            let split_cancelled = Arc::clone(&cancelled);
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

            // Stage 2: stream each ready sentence over CAFDSC03 OP_TTS_SYNTH_REQ and forward
            // incremental AudioChunks; barge-in triggers immediate TCP drop + OP_TTS_CANCEL!
            let mut prod_cancel = cancel;
            let prod_cancelled = Arc::clone(&cancelled);
            let generation_id = req.generation_id;
            tokio::spawn(async move {
                let mut seq = 0u64;
                let mut encoder = SpeechEncoder::new(law);
                let mut elapsed_bytes = 0u64;
                let bytes_per_second = if law.is_some() {
                    u64::from(SPEECH_SAMPLE_RATE / 3)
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
                    let request_id = backend.next_request_id(&format!("tts-rt-{generation_id}"));
                    let tts_req = SidecarTtsRequest {
                        request_id: request_id.clone(),
                        text: sentence,
                        voice: voice.clone(),
                        language: language.clone(),
                        instructions: None,
                        stream: true,
                        max_piece_chars: None,
                        utterance_seed: base_seed,
                        piece_index_offset: piece_offset,
                        deadline_ms: 0,
                        count_utterance: false,
                        inject_prelaunch_alloc_failure: false,
                    };

                    let open_res = tokio::select! {
                        biased;
                        _ = wait_watch_true(&mut prod_cancel) => {
                            prod_cancelled.store(true, Ordering::Release);
                            RemoteSparkTtsBackend::fire_cooperative_cancel(
                                backend.client.clone(),
                                request_id,
                            );
                            return;
                        }
                        _ = audio_tx.closed() => {
                            prod_cancelled.store(true, Ordering::Release);
                            RemoteSparkTtsBackend::fire_cooperative_cancel(
                                backend.client.clone(),
                                request_id,
                            );
                            return;
                        }
                        res = backend.open_streaming_chunks_with_done(
                            tts_req,
                            Some(Arc::clone(&prod_cancelled)),
                            8,
                        ) => res,
                    };

                    let (mut chunk_rx, done_pieces_rx) = match open_res {
                        Ok(pair) => pair,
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
                                RemoteSparkTtsBackend::fire_cooperative_cancel(
                                    backend.client.clone(),
                                    request_id,
                                );
                                return;
                            }
                            _ = audio_tx.closed() => {
                                prod_cancelled.store(true, Ordering::Release);
                                drop(chunk_rx);
                                RemoteSparkTtsBackend::fire_cooperative_cancel(
                                    backend.client.clone(),
                                    request_id,
                                );
                                return;
                            }
                            item = chunk_rx.recv() => item,
                        };
                        match next_chunk
                            .map(|result| result.and_then(SpeechChunk::check_native_rate))
                        {
                            Some(Ok(chunk)) => {
                                if prod_cancelled.load(Ordering::Acquire) || *prod_cancel.borrow() {
                                    prod_cancelled.store(true, Ordering::Release);
                                    drop(chunk_rx);
                                    RemoteSparkTtsBackend::fire_cooperative_cancel(
                                        backend.client.clone(),
                                        request_id,
                                    );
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
                                        RemoteSparkTtsBackend::fire_cooperative_cancel(
                                            backend.client.clone(),
                                            request_id,
                                        );
                                        return;
                                    }
                                    res = audio_tx.send(Ok(out_chunk)) => res.is_ok(),
                                };
                                if !sent {
                                    prod_cancelled.store(true, Ordering::Release);
                                    drop(chunk_rx);
                                    RemoteSparkTtsBackend::fire_cooperative_cancel(
                                        backend.client.clone(),
                                        request_id,
                                    );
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
                    // Advance realtime seed offsets by the actual split prompt count reported
                    // in DONE.pieces so multi-piece prompts never reuse seeds on later sentences.
                    let produced_pieces = done_pieces_rx.await.unwrap_or(1).max(1) as usize;
                    piece_offset = piece_offset.saturating_add(produced_pieces);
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
                    backend
                        .counters
                        .utterances_total
                        .fetch_add(1, Ordering::Relaxed);
                }
            });

            let drop_cancelled = cancelled;
            Ok(audio_chunk_stream_from_receiver(audio_rx, move || {
                drop_cancelled.store(true, Ordering::Release);
            }))
        })
    }
}

/// Live handle for a connected Spark-hosted `Qwen3-TTS-0.6B` sidecar on the coordinator.
pub struct RunningRemoteSparkTtsSidecar {
    entry: SidecarEntry,
    backend: RemoteSparkTtsBackend,
    health_state: Arc<RemoteTtsHealthState>,
    probe: SidecarProbeResponse,
    preweight_owner: SidecarPreweightOwner,
    dedicated: bool,
    reconcile_report: Option<SidecarOnlyReconcileReport>,
    health_task: Option<tokio::task::JoinHandle<()>>,
}

impl RunningRemoteSparkTtsSidecar {
    pub fn entry(&self) -> SidecarEntry {
        self.entry.clone()
    }

    pub fn backend(&self) -> RemoteSparkTtsBackend {
        self.backend.clone()
    }

    pub fn is_healthy(&self) -> bool {
        self.health_state.healthy.load(Ordering::Acquire)
    }

    pub fn probe(&self) -> &SidecarProbeResponse {
        &self.probe
    }

    pub fn preweight_owner(&self) -> &SidecarPreweightOwner {
        &self.preweight_owner
    }

    pub fn dedicated(&self) -> bool {
        self.dedicated
    }

    pub fn reconcile_report(&self) -> Option<&SidecarOnlyReconcileReport> {
        self.reconcile_report.as_ref()
    }
}

impl Drop for RunningRemoteSparkTtsSidecar {
    fn drop(&mut self) {
        if let Some(handle) = self.health_task.take() {
            handle.abort();
        }
    }
}

/// Connect coordinator to a Spark-hosted `Qwen3-TTS-0.6B` sidecar via authenticated `CAFDSC03`
/// `PROBE` + `HEALTH`, verifying model + revision + exact native ledger (`other_bytes == 0`),
/// reconciling Interval 1 for `--sidecar-only` ranks, installing centralized Spark deductions,
/// and starting 5 s `HEALTH` recovery on dedicated ranks.
pub async fn connect_remote_spark_tts_sidecar(
    spec: RemoteSparkTtsSpec,
) -> Result<RunningRemoteSparkTtsSidecar> {
    connect_remote_spark_tts_sidecar_with_reconcile(spec, true).await
}

/// Connect coordinator to a Spark-hosted `Qwen3-TTS-0.6B` sidecar, optionally deferring
/// Interval-1 reconciliation & process deduction installation to the caller (for unified
/// multi-sidecar ASR+TTS reconciliation in `cuteafd-daemon`).
pub async fn connect_remote_spark_tts_sidecar_with_reconcile(
    spec: RemoteSparkTtsSpec,
    reconcile_here: bool,
) -> Result<RunningRemoteSparkTtsSidecar> {
    ensure!(
        !spec.dedicated || spec.sidecar_only,
        "spark{} invalid RemoteSparkTtsSpec: dedicated=true requires sidecar_only=true",
        spec.spark_rank
    );
    let expected_hash_hex = encode_hex_32(&spec.plan_hash);
    let client = SidecarRpcClient::new(spec.peer, spec.secret.clone(), spec.plan_hash);

    // Retry PROBE under a single wall-clock deadline while the Spark worker finishes settling
    // its post-H2D PreweightMemorySample.
    let settling_timeout = spec.probe_settling_timeout.max(Duration::from_millis(1));
    let settling_deadline = Instant::now() + settling_timeout;
    let mut probe = None;
    let mut last_settling_reason: Option<String> = None;
    let mut attempt: u32 = 0;
    loop {
        let remaining = settling_deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            break;
        }
        attempt = attempt.saturating_add(1);
        match client.probe_with_timeout(remaining).await {
            Ok(p) => {
                probe = Some(p);
                break;
            }
            Err(SidecarRpcClientError::Recoverable(msg)) => {
                last_settling_reason = Some(msg.clone());
                let left = settling_deadline.saturating_duration_since(Instant::now());
                if left.is_zero() {
                    break;
                }
                tracing::debug!(
                    rank = spec.spark_rank,
                    attempt,
                    remaining_ms = left.as_millis() as u64,
                    reason = %msg,
                    "CAFDSC03 TTS PROBE settling; retrying"
                );
                tokio::time::sleep(Duration::from_millis(100).min(left)).await;
            }
            Err(err) => {
                return Err(err).with_context(|| {
                    format!(
                        "CAFDSC03 TTS PROBE failed for spark{} at {}",
                        spec.spark_rank, spec.peer
                    )
                });
            }
        }
    }
    let probe = probe.with_context(|| {
        format!(
            "CAFDSC03 TTS PROBE timed out after {:?} waiting for settled preweight sample on spark{} at {} (last status: {})",
            settling_timeout,
            spec.spark_rank,
            spec.peer,
            last_settling_reason.as_deref().unwrap_or("deadline elapsed")
        )
    })?;

    ensure!(
        probe.plan_hash == expected_hash_hex,
        "spark{} CAFDSC03 PROBE plan_hash mismatch: expected {expected_hash_hex}, got {}",
        spec.spark_rank,
        probe.plan_hash
    );
    ensure!(
        probe.rank == spec.spark_rank,
        "spark{} CAFDSC03 PROBE rank mismatch: expected {}, got {}",
        spec.spark_rank,
        spec.spark_rank,
        probe.rank
    );
    ensure!(
        probe.sidecar_only == spec.sidecar_only,
        "spark{} CAFDSC03 PROBE hosting mode mismatch: coordinator expected sidecar_only={} (dedicated={}) but worker reported sidecar_only={}",
        spec.spark_rank,
        spec.sidecar_only,
        spec.dedicated,
        probe.sidecar_only
    );
    for ledger in &probe.sidecar_ledgers {
        ensure!(
            ledger.other_bytes == 0,
            "spark{} sidecar {} PROBE carries forbidden nonzero other_bytes ({})",
            spec.spark_rank,
            ledger.sidecar,
            ledger.other_bytes
        );
    }

    // Verify authenticated HEALTH advertises capability, model, revision, speakers, and exact ledger!
    let health = client.health().await.with_context(|| {
        format!(
            "CAFDSC03 TTS HEALTH failed for spark{} at {}",
            spec.spark_rank, spec.peer
        )
    })?;
    ensure!(
        health.ok,
        "spark{} CAFDSC03 TTS HEALTH reported ok=false: {:?}",
        spec.spark_rank,
        health.reason
    );
    ensure!(
        health.plan_hash == expected_hash_hex,
        "spark{} CAFDSC03 HEALTH plan_hash mismatch: expected {expected_hash_hex}, got {}",
        spec.spark_rank,
        health.plan_hash
    );
    ensure!(
        health.rank == spec.spark_rank,
        "spark{} CAFDSC03 HEALTH rank mismatch: expected {}, got {}",
        spec.spark_rank,
        spec.spark_rank,
        health.rank
    );
    ensure!(
        health.sidecar_only == spec.sidecar_only,
        "spark{} CAFDSC03 HEALTH hosting mode mismatch: coordinator expected sidecar_only={} (dedicated={}) but worker reported sidecar_only={}",
        spec.spark_rank,
        spec.sidecar_only,
        spec.dedicated,
        health.sidecar_only
    );
    ensure!(
        health.capabilities.iter().any(|c| c == "qwen3-tts"),
        "spark{} CAFDSC03 HEALTH missing required 'qwen3-tts' capability (got {:?})",
        spec.spark_rank,
        health.capabilities
    );

    let tts_ledger = probe
        .sidecar_ledgers
        .iter()
        .find(|l| l.sidecar == "qwen3-tts")
        .context("CAFDSC03 PROBE missing qwen3-tts ledger")?
        .clone();
    let health_tts_ledger = health
        .sidecar_ledgers
        .iter()
        .find(|l| l.sidecar == "qwen3-tts")
        .context("CAFDSC03 HEALTH missing qwen3-tts ledger")?;
    ensure!(
        *health_tts_ledger == tts_ledger,
        "spark{} CAFDSC03 HEALTH qwen3-tts ledger differs from PROBE",
        spec.spark_rank
    );
    ensure!(
        tts_ledger.other_bytes == 0 && tts_ledger.graphs_bytes == 0,
        "spark{} qwen3-tts ledger has forbidden nonzero other/graphs bytes: {tts_ledger:?}",
        spec.spark_rank
    );

    let expected_native_ledger = spec.native_ledger_bytes.unwrap_or(TTS_NATIVE_LEDGER_BYTES);
    ensure!(
        tts_ledger.total_bytes() == expected_native_ledger,
        "spark{} qwen3-tts native ledger mismatch: worker reported {} B, coordinator expected {} B",
        spec.spark_rank,
        tts_ledger.total_bytes(),
        expected_native_ledger
    );

    let tts_meta = health
        .models
        .iter()
        .find(|m| m.kind == "qwen3-tts")
        .or_else(|| probe.models.iter().find(|m| m.kind == "qwen3-tts"))
        .context("CAFDSC03 HEALTH/PROBE missing qwen3-tts model metadata")?
        .clone();
    ensure!(
        tts_meta.model_id == spec.model_id,
        "spark{} qwen3-tts model_id mismatch: worker reported {:?}, expected {:?}",
        spec.spark_rank,
        tts_meta.model_id,
        spec.model_id
    );
    if let Some(expected_rev) = spec.revision.as_deref() {
        ensure!(
            tts_meta.revision.as_deref() == Some(expected_rev),
            "spark{} qwen3-tts revision mismatch: worker reported {:?}, expected {:?}",
            spec.spark_rank,
            tts_meta.revision,
            expected_rev
        );
    }
    ensure!(
        !tts_meta.voices.is_empty() && !tts_meta.languages.is_empty(),
        "spark{} qwen3-tts HEALTH metadata missing advertised voices/languages",
        spec.spark_rank
    );
    ensure!(
        tts_meta.sample_rate.unwrap_or(TTS_PCM_SAMPLE_RATE) == TTS_PCM_SAMPLE_RATE,
        "spark{} qwen3-tts unexpected sample_rate {:?}",
        spec.spark_rank,
        tts_meta.sample_rate
    );

    let native_ledger_bytes = expected_native_ledger;
    let blas_bytes = spec
        .blas_bytes
        .unwrap_or(SM121_CUBLAS_THREAD_BYTES + SM121_CUBLAS_INIT_BYTES);
    let post_context_total = match spec.deduction_bytes {
        Some(bytes) => bytes,
        None => {
            let blas = if blas_bytes > SM121_CUBLAS_THREAD_BYTES { SparkBlas::Cold } else { SparkBlas::Gemm };
            price_spark_sidecar(SidecarKind::Tts, native_ledger_bytes, true, blas)
                .with_context(|| format!(
                    "pricing TTS for spark{} preweight reconcile (native_ledger_bytes={native_ledger_bytes})", spec.spark_rank
                ))?
                .total_bytes
        }
    };

    let owner = SidecarPreweightOwner {
        rank: spec.spark_rank,
        planned_total_bytes: post_context_total,
        planned_native_ledger_bytes: native_ledger_bytes,
        planned_blas_bytes: blas_bytes,
        sidecar_names: vec!["qwen3-tts".into()],
    };
    owner.validate()?;

    let reconcile_report = if reconcile_here && spec.dedicated {
        let policy = cuteafd_core::memory_policy::MemoryPolicy::current();
        let report = preweight::reconcile_sidecar_only_sample(
            &probe.preweight,
            probe.world,
            &owner,
            tts_ledger.other_bytes,
            policy.spark_cap,
            policy.spark_reserve.unwrap_or(0),
            DEFAULT_SPARK_QUALIFICATION_BOUND_BYTES,
        )
        .with_context(|| {
            format!(
                "reconciling --sidecar-only Interval 1 for spark{}",
                spec.spark_rank
            )
        })?;
        Some(report)
    } else {
        None
    };

    if reconcile_here && spec.install_process_deductions {
        let mut deductions = vec![0u64; spec.spark_rank + 1];
        deductions[spec.spark_rank] = owner.planned_total_bytes;
        spark_memory::install_sidecar_deductions(&deductions)?;
        preweight::install_sidecar_preweight_owners(std::slice::from_ref(&owner))?;
    }

    tracing::info!(
        sidecar = "qwen3-tts",
        placement = "spark",
        rank_or_device = %format!("spark{}", spec.spark_rank),
        reason = %spec.placement_reason,
        bytes = owner.planned_total_bytes,
        primary_kv_delta_bytes = 0u64,
        sidecar_only = spec.sidecar_only,
        dedicated = spec.dedicated,
        peer = %spec.peer,
        plan_hash = %expected_hash_hex,
        worker_rss_bytes = probe.process_rss_bytes,
        other_bytes = 0u64,
        "connected remote Spark Qwen3-TTS sidecar"
    );

    let health_state = RemoteTtsHealthState::new(
        probe.process_rss_bytes,
        health.tts_cancel_metrics.clone().unwrap_or_default(),
    );
    let counters = Arc::new(RemoteTtsCounters::default());

    let health_task = if spec.dedicated {
        let bg_client = client.clone();
        let bg_health = Arc::clone(&health_state);
        let bg_hash = expected_hash_hex.clone();
        let bg_rank = spec.spark_rank;
        let bg_model_id = spec.model_id.clone();
        let bg_expected_ledger = native_ledger_bytes;
        let poll_interval = spec.health_poll_interval;
        Some(tokio::spawn(async move {
            let mut interval = tokio::time::interval(poll_interval);
            interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            interval.tick().await;
            loop {
                interval.tick().await;
                match bg_client.health().await {
                    Ok(h) => {
                        if let Some(cm) = h.tts_cancel_metrics.clone() {
                            *bg_health
                                .last_cancel_metrics
                                .lock()
                                .unwrap_or_else(|e| e.into_inner()) = cm;
                        }
                        let has_tts_cap = h.capabilities.iter().any(|c| c == "qwen3-tts");
                        let model_ok = h
                            .models
                            .iter()
                            .find(|m| m.kind == "qwen3-tts")
                            .is_some_and(|m| m.model_id == bg_model_id);
                        let ledger_ok = h
                            .sidecar_ledgers
                            .iter()
                            .find(|l| l.sidecar == "qwen3-tts")
                            .is_some_and(|l| {
                                l.other_bytes == 0 && l.total_bytes() == bg_expected_ledger
                            });
                        if h.ok
                            && h.plan_hash == bg_hash
                            && h.sidecar_only
                            && has_tts_cap
                            && model_ok
                            && ledger_ok
                        {
                            if !bg_health.healthy.load(Ordering::Acquire) {
                                tracing::info!(
                                    rank = bg_rank,
                                    plan_hash = %bg_hash,
                                    "dedicated Spark TTS sidecar recovered via authenticated HEALTH"
                                );
                            }
                            bg_health.mark_healthy();
                        } else if h.plan_hash != bg_hash {
                            bg_health.mark_unhealthy(format!(
                                "spark{bg_rank} HEALTH plan_hash mismatch (expected {bg_hash}, got {})",
                                h.plan_hash
                            ));
                        } else if !has_tts_cap || !model_ok || !ledger_ok {
                            bg_health.mark_unhealthy(format!(
                                "spark{bg_rank} HEALTH capability/model/ledger mismatch"
                            ));
                        } else {
                            bg_health.mark_unhealthy(
                                h.reason
                                    .unwrap_or_else(|| format!("spark{bg_rank} HEALTH ok=false")),
                            );
                        }
                    }
                    Err(err) => {
                        bg_health.mark_unhealthy(format!(
                            "spark{bg_rank} TTS HEALTH probe failed: {err}"
                        ));
                    }
                }
            }
        }))
    } else {
        None
    };

    let remote_backend = RemoteSparkTtsBackend {
        client,
        spark_rank: spec.spark_rank,
        dedicated: spec.dedicated,
        default_voice: spec.default_voice.clone(),
        health: Arc::clone(&health_state),
        counters: Arc::clone(&counters),
    };

    let stats_counters = Arc::clone(&counters);
    let stats_health = Arc::clone(&health_state);
    let stats_rank = spec.spark_rank;
    let stats_reason = spec.placement_reason.clone();
    let stats_bytes = owner.planned_total_bytes;
    let stats_sidecar_only = spec.sidecar_only;
    let stats_dedicated = spec.dedicated;
    let stats_ledger = tts_ledger;
    let stats_provider: Arc<dyn Fn() -> Value + Send + Sync> = Arc::new(move || {
        let cancel = stats_health
            .last_cancel_metrics
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        json!({
            "sidecar": "qwen3-tts",
            "placement": "spark",
            "rank_or_device": format!("spark{stats_rank}"),
            "reason": stats_reason,
            "bytes": stats_bytes,
            "primary_kv_delta_bytes": 0,
            "sidecar_only": stats_sidecar_only,
            "dedicated": stats_dedicated,
            "worker_rss_bytes": stats_health.last_worker_rss.load(Ordering::Relaxed),
            "utterances_total": stats_counters.utterances_total.load(Ordering::Relaxed),
            "frames_generated_total": stats_counters.frames_generated_total.load(Ordering::Relaxed),
            "max_frames_truncations_total": stats_counters.max_frames_truncations_total.load(Ordering::Relaxed),
            "tts_cancel_metrics": cancel,
            "memory": {
                "device": stats_ledger.device,
                "weights_bytes": stats_ledger.weights_bytes,
                "kv_bytes": stats_ledger.kv_bytes,
                "workspace_bytes": stats_ledger.workspace_bytes,
                "graphs_bytes": stats_ledger.graphs_bytes,
                "other_bytes": stats_ledger.other_bytes,
                "rpc_buffer_cap_bytes": stats_ledger.rpc_buffer_cap_bytes,
                "total_bytes": stats_ledger.total_bytes(),
                "pool_tokens": stats_ledger.pool_tokens,
                "served_context": stats_ledger.served_context,
            }
        })
    });

    let speech_backend: Arc<dyn SpeechBackend> = Arc::new(remote_backend.clone());
    let realtime_synthesizer: Arc<dyn Synthesizer> = Arc::new(remote_backend.clone());
    let entry = SidecarEntry::from_tts_engine(
        spec.model_id,
        spec.aliases,
        health_state.witness(),
        tts_meta.voices,
        tts_meta.languages,
        speech_backend,
        Some(stats_provider),
    )
    .with_tts_synthesizer(realtime_synthesizer);

    Ok(RunningRemoteSparkTtsSidecar {
        entry,
        backend: remote_backend,
        health_state,
        probe,
        preweight_owner: owner,
        dedicated: spec.dedicated,
        reconcile_report,
        health_task,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_api::{
        gateway::next_audio_chunk,
        speech::SpeechFormat,
    };
    use cuteafd_daemon_shared::cuteafd_transport::{
        sidecar_rpc::{
            SidecarCancelMetricsSnapshot, SidecarHealthResponse, SidecarRpcHandler,
            SidecarRpcServer, SidecarRpcServerConfig, ASR_BYTE_SEMAPHORE_CAP,
            TTS_MAX_INFLIGHT_REQUESTS,
        },
        worker_selection::{PreweightMemorySample, PreweightSamplePhase},
    };
    use tokio::sync::Notify;

    struct LoopbackTtsHandler {
        plan_hash_hex: String,
        rank: usize,
        sidecar_only: bool,
        model_id: String,
        revision: Option<String>,
        native_ledger_bytes: u64,
        fail_mid_piece_gate: Option<Arc<Notify>>,
        fail_mid_piece_release: Option<Arc<AtomicBool>>,
        synth_calls: Arc<AtomicU64>,
        cancel_seen: Arc<AtomicBool>,
        pieces_per_call: Arc<Mutex<Vec<u32>>>,
        recorded_seed_offsets: Arc<Mutex<Vec<(u64, usize)>>>,
    }

    impl LoopbackTtsHandler {
        fn new(plan_hash_hex: &str) -> Self {
            Self {
                plan_hash_hex: plan_hash_hex.to_owned(),
                rank: 0,
                sidecar_only: true,
                model_id: crate::config::DEFAULT_TTS_MODEL_ID.into(),
                revision: Some(crate::config::DEFAULT_TTS_REVISION.into()),
                native_ledger_bytes: TTS_NATIVE_LEDGER_BYTES,
                fail_mid_piece_gate: None,
                fail_mid_piece_release: None,
                synth_calls: Arc::new(AtomicU64::new(0)),
                cancel_seen: Arc::new(AtomicBool::new(false)),
                pieces_per_call: Arc::new(Mutex::new(Vec::new())),
                recorded_seed_offsets: Arc::new(Mutex::new(Vec::new())),
            }
        }

        fn ledger(&self) -> SidecarLedgerReport {
            SidecarLedgerReport {
                sidecar: "qwen3-tts".into(),
                device: 0,
                weights_bytes: 2_268_872_960,
                kv_bytes: 474_284_032,
                workspace_bytes: self.native_ledger_bytes - 2_268_872_960 - 474_284_032,
                graphs_bytes: 0,
                other_bytes: 0,
                pool_tokens: 4_096,
                served_context: 4_096,
                rpc_buffer_cap_bytes: TTS_RPC_BUFFER_BYTES,
            }
        }

        fn model_meta(&self) -> SidecarModelMetadata {
            let cfg = Qwen3TtsConfig::custom_voice_0b6_default();
            SidecarModelMetadata {
                kind: "qwen3-tts".into(),
                model_id: self.model_id.clone(),
                revision: self.revision.clone(),
                pool_tokens: 4_096,
                max_new_tokens: 512,
                tied_weights: false,
                voices: cfg.advertised_voices(),
                languages: cfg.advertised_languages(),
                sample_rate: Some(TTS_PCM_SAMPLE_RATE),
                max_prefill_tokens: Some(512),
                max_talker_positions: Some(4_096),
                max_decode_frames: Some(512),
            }
        }
    }

    impl SidecarRpcHandler for LoopbackTtsHandler {
        fn probe(&self) -> Result<SidecarProbeResponse> {
            let price = price_spark_sidecar(SidecarKind::Tts, self.native_ledger_bytes, true, SparkBlas::Cold)?;
            let pre_media = 120u64 << 30;
            Ok(SidecarProbeResponse {
                plan_hash: self.plan_hash_hex.clone(),
                rank: self.rank,
                world: 1,
                sidecar_only: self.sidecar_only,
                preweight: PreweightMemorySample {
                    rank: self.rank,
                    world: 1,
                    session_id: 0x1234_5678_abcd_ef01,
                    device_id: 0,
                    device_name: "NVIDIA GB10".into(),
                    arch: "sm_121".into(),
                    sm_major: 12,
                    sm_minor: 1,
                    phase: PreweightSamplePhase::PostMediaPreweight,
                    physical_bytes: 128u64 << 30,
                    free_bytes: pre_media - price.total_bytes + 1_000_000,
                    pre_media_free_bytes: Some(pre_media),
                    media_reserved_bytes: self.native_ledger_bytes,
                    source: "loopback spark0 tts".into(),
                },
                sidecar_ledgers: vec![self.ledger()],
                process_rss_bytes: 1_200_000_000,
                models: vec![self.model_meta()],
                cancel_metrics: SidecarCancelMetricsSnapshot::default(),
                tts_cancel_metrics: Some(SidecarTtsCancelMetricsSnapshot::default()),
            })
        }

        fn health(&self) -> SidecarHealthResponse {
            SidecarHealthResponse {
                ok: true,
                plan_hash: self.plan_hash_hex.clone(),
                rank: self.rank,
                sidecar_only: self.sidecar_only,
                active_asr_requests: 0,
                queued_asr_bytes: 0,
                asr_byte_cap: ASR_BYTE_SEMAPHORE_CAP,
                active_tts_requests: 0,
                queued_tts_requests: 0,
                tts_inflight_cap: TTS_MAX_INFLIGHT_REQUESTS,
                cancel_metrics: SidecarCancelMetricsSnapshot::default(),
                tts_cancel_metrics: Some(SidecarTtsCancelMetricsSnapshot::default()),
                capabilities: vec!["qwen3-tts".into()],
                models: vec![self.model_meta()],
                sidecar_ledgers: vec![self.ledger()],
                reason: None,
            }
        }

        fn synthesize_tts(
            &self,
            req: SidecarTtsRequest,
            cancelled: Arc<AtomicBool>,
            emit: &mut dyn FnMut(SidecarTtsStreamChunk) -> bool,
        ) -> std::result::Result<SidecarTtsDoneResponse, SidecarTtsExecutionError> {
            self.synth_calls.fetch_add(1, Ordering::Relaxed);
            self.recorded_seed_offsets
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((req.utterance_seed, req.piece_index_offset));
            let reported_pieces = {
                let mut queue = self
                    .pieces_per_call
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                if queue.is_empty() { 1 } else { queue.remove(0) }
            };
            let cfg = Qwen3TtsConfig::custom_voice_0b6_default();
            let resolved = cfg
                .resolve_voice_and_language(req.voice.as_deref(), req.language.as_deref(), "vivian")
                .map_err(|e| {
                    let msg = format!("{e:#}");
                    let param = if msg.contains("language") { "language" } else { "voice" };
                    SidecarTtsExecutionError::BadRequest {
                        param: Some(param.into()),
                        message: msg,
                    }
                })?;
            for idx in 0u32..3 {
                if cancelled.load(Ordering::Acquire) {
                    self.cancel_seen.store(true, Ordering::Release);
                    return Err(SidecarTtsExecutionError::Cancelled(TtsCancelPhase::MidPiece));
                }
                let sample_val = ((idx + 1) * 500) as i16;
                let pcm = vec![sample_val; TTS_SAMPLES_PER_FRAME];
                if !emit(SidecarTtsStreamChunk {
                    meta: SidecarTtsChunkMeta {
                        sample_rate: SPEECH_SAMPLE_RATE,
                        codec_frames: 1,
                        text_tokens: if idx == 2 { 5 } else { 0 },
                        hit_max_frames: false,
                        piece_index: 0,
                        chunk_index: idx,
                    },
                    pcm_i16: pcm,
                }) {
                    self.cancel_seen.store(true, Ordering::Release);
                    return Err(SidecarTtsExecutionError::Cancelled(TtsCancelPhase::MidPiece));
                }
                if idx == 0 {
                    if let Some(gate) = &self.fail_mid_piece_gate {
                        gate.notify_one();
                    }
                    if let Some(rel) = &self.fail_mid_piece_release {
                        while !rel.load(Ordering::Acquire) {
                            if cancelled.load(Ordering::Acquire) {
                                self.cancel_seen.store(true, Ordering::Release);
                                return Err(SidecarTtsExecutionError::Cancelled(
                                    TtsCancelPhase::MidPiece,
                                ));
                            }
                            std::thread::sleep(Duration::from_millis(2));
                        }
                    }
                }
            }
            Ok(SidecarTtsDoneResponse {
                request_id: req.request_id,
                sample_rate: SPEECH_SAMPLE_RATE,
                total_frames: 3,
                total_samples: 3 * TTS_SAMPLES_PER_FRAME as u64,
                text_tokens: 5,
                pieces: reported_pieces,
                hit_max_frames: false,
                speaker: resolved.speaker,
                language: resolved.language_name,
                queue_wait_ms: 0.0,
                first_chunk_ms: 0.0,
                synth_ms: 0.0,
            })
        }

        fn on_fatal_cuda(&self, _code: i32, _message: &str) {}
    }

    #[test]
    fn sm121_device_validation_accepts_discrete_and_gb10_only_in_spark_mode() {
        validate_tts_cuda_device(1, 0, 12, 0, false, 0).unwrap();
        validate_tts_cuda_device(1, 1, 12, 1, true, 0).unwrap();
        assert!(validate_tts_cuda_device(1, 1, 12, 1, false, 0).is_err());
        assert!(validate_tts_cuda_device(1, 1, 8, 9, true, 0).is_err());
        assert!(validate_tts_cuda_device(0, 0, 12, 0, true, 0).is_err());
    }

    #[tokio::test]
    async fn remote_spark_tts_speech_streaming_realtime_barge_in_and_recovery() -> Result<()> {
        let secret = SidecarAuthSecret::from_bytes([0x77; 32]);
        let plan_hash = [0x33; 32];
        let plan_hex = encode_hex_32(&plan_hash);

        let mut handler = LoopbackTtsHandler::new(&plan_hex);
        let mid_gate = Arc::new(Notify::new());
        let mid_release = Arc::new(AtomicBool::new(true));
        let cancel_seen = Arc::clone(&handler.cancel_seen);
        handler.fail_mid_piece_gate = Some(Arc::clone(&mid_gate));
        handler.fail_mid_piece_release = Some(Arc::clone(&mid_release));
        let server = SidecarRpcServer::start(
            SidecarRpcServerConfig::new("127.0.0.1:0".parse()?, secret.clone(), plan_hash),
            Arc::new(handler),
        )?;
        let addr = server.address();

        let remote = connect_remote_spark_tts_sidecar(RemoteSparkTtsSpec {
            peer: addr,
            secret: secret.clone(),
            plan_hash,
            spark_rank: 0,
            model_id: crate::config::DEFAULT_TTS_MODEL_ID.into(),
            revision: Some(crate::config::DEFAULT_TTS_REVISION.into()),
            aliases: vec!["qwen3-tts".into(), "tts-1".into()],
            default_voice: "vivian".into(),
            deduction_bytes: None,
            native_ledger_bytes: Some(TTS_NATIVE_LEDGER_BYTES),
            blas_bytes: None,
            sidecar_only: true,
            dedicated: true,
            placement_reason: "loopback idle spark0".into(),
            health_poll_interval: Duration::from_millis(40),
            probe_settling_timeout: DEFAULT_PROBE_SETTLING_TIMEOUT,
            install_process_deductions: false,
        })
        .await?;
        assert!(remote.is_healthy());
        assert_eq!(remote.reconcile_report().unwrap().other_bytes, 0);

        // 1. Buffered SpeechBackend::synthesize (WAV path)
        let backend = remote.backend();
        let out = SpeechBackend::synthesize(
            &backend,
            ValidatedSpeechRequest {
                model: "qwen3-tts".into(),
                input: "Hello Spark TTS.".into(),
                voice: Some("serena".into()),
                response_format: SpeechFormat::Wav,
                language: Some("english".into()),
            },
        )
        .await
        .expect("WAV synthesis succeeds");
        assert_eq!(out.sample_rate, SPEECH_SAMPLE_RATE);
        assert_eq!(out.codec_frames, 3);
        assert_eq!(out.pcm_i16.len(), 3 * TTS_SAMPLES_PER_FRAME);
        assert_eq!(out.text_tokens, 5);

        // 2. Streaming SpeechBackend::synthesize_stream (PCM path)
        let mut rx = SpeechBackend::synthesize_stream(
            &backend,
            ValidatedSpeechRequest {
                model: "qwen3-tts".into(),
                input: "Streaming hello.".into(),
                voice: Some("vivian".into()),
                response_format: SpeechFormat::Pcm,
                language: None,
            },
        )
        .await
        .expect("PCM stream opens");
        let mut chunks = 0usize;
        while let Some(item) = rx.recv().await {
            let c = item.expect("valid PCM chunk");
            assert_eq!(c.pcm_i16.len(), TTS_SAMPLES_PER_FRAME);
            chunks += 1;
        }
        assert_eq!(chunks, 3);

        // 3. Invalid voice -> SpeechError::BadRequest (HTTP 400 non-fault), backend stays healthy!
        let bad_err = SpeechBackend::synthesize(
            &backend,
            ValidatedSpeechRequest {
                model: "qwen3-tts".into(),
                input: "Hello.".into(),
                voice: Some("nonexistent_voice_xyz".into()),
                response_format: SpeechFormat::Wav,
                language: None,
            },
        )
        .await
        .unwrap_err();
        assert!(matches!(bad_err, SpeechError::BadRequest { param: "voice", .. }), "{bad_err:?}");
        assert!(remote.is_healthy());

        // 4. `/v1/realtime` Synthesizer streaming + mid-piece barge-in cancel via OP_TTS_CANCEL!
        mid_release.store(false, Ordering::Release);
        cancel_seen.store(false, Ordering::Release);
        let (text_tx, text_rx) = mpsc::channel(4);
        let (cancel_tx, cancel_rx) = watch::channel(false);
        let mut audio_stream = Synthesizer::synthesize_stream(
            &backend,
            SynthesisRequest {
                voice: Some("vivian".into()),
                format: "pcm16".into(),
                language: Some("english".into()),
                generation_id: 42,
            },
            text_rx,
            cancel_rx,
        )
        .await
        .expect("realtime synthesizer stream opens");
        text_tx.send("First sentence.".into()).await?;
        drop(text_tx);

        // Receive chunk 0 while worker is parked mid-piece -> then barge in!
        let first_chunk = next_audio_chunk(&mut audio_stream)
            .await
            .expect("chunk 0 present")
            .expect("chunk 0 ok");
        assert_eq!(first_chunk.generation_id, 42);
        assert_eq!(first_chunk.seq, 0);
        assert_eq!(first_chunk.bytes.len(), TTS_SAMPLES_PER_FRAME * 2);

        let _ = cancel_tx.send(true);
        let deadline = Instant::now() + Duration::from_secs(5);
        while !cancel_seen.load(Ordering::Acquire) {
            assert!(Instant::now() < deadline, "Spark TTS worker did not observe barge-in cancel");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert!(remote.is_healthy(), "barge-in cancel must not mark Spark TTS unhealthy");
        assert!(server.tts_cancel_metrics().snapshot().mid_piece >= 1);

        // 5. Dedicated Spark worker restart -> 503 while down, auto-recovers via HEALTH when back!
        drop(server);
        let down_err = SpeechBackend::synthesize(
            &backend,
            ValidatedSpeechRequest {
                model: "qwen3-tts".into(),
                input: "While down.".into(),
                voice: None,
                response_format: SpeechFormat::Wav,
                language: None,
            },
        )
        .await
        .unwrap_err();
        assert!(matches!(down_err, SpeechError::Unavailable(_)), "{down_err:?}");
        assert!(!remote.is_healthy());

        let _restarted = SidecarRpcServer::start(
            SidecarRpcServerConfig::new(addr, secret, plan_hash),
            Arc::new(LoopbackTtsHandler::new(&plan_hex)),
        )?;
        let recover_deadline = Instant::now() + Duration::from_secs(5);
        while !remote.is_healthy() {
            assert!(Instant::now() < recover_deadline, "dedicated Spark TTS did not recover");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let recovered = SpeechBackend::synthesize(
            &backend,
            ValidatedSpeechRequest {
                model: "qwen3-tts".into(),
                input: "Recovered cleanly.".into(),
                voice: None,
                response_format: SpeechFormat::Wav,
                language: None,
            },
        )
        .await
        .expect("synthesis succeeds after dedicated Spark TTS restart");
        assert_eq!(recovered.codec_frames, 3);
        Ok(())
    }

    #[tokio::test]
    async fn remote_spark_tts_rejects_revision_or_ledger_mismatch() -> Result<()> {
        let secret = SidecarAuthSecret::from_bytes([0x55; 32]);
        let plan_hash = [0x44; 32];
        let plan_hex = encode_hex_32(&plan_hash);
        let mut handler = LoopbackTtsHandler::new(&plan_hex);
        handler.revision = Some("0000000000000000000000000000000000000000".into());
        let server = SidecarRpcServer::start(
            SidecarRpcServerConfig::new("127.0.0.1:0".parse()?, secret.clone(), plan_hash),
            Arc::new(handler),
        )?;

        let err = connect_remote_spark_tts_sidecar(RemoteSparkTtsSpec {
            peer: server.address(),
            secret: secret.clone(),
            plan_hash,
            spark_rank: 0,
            model_id: crate::config::DEFAULT_TTS_MODEL_ID.into(),
            revision: Some(crate::config::DEFAULT_TTS_REVISION.into()),
            aliases: vec!["qwen3-tts".into()],
            default_voice: "vivian".into(),
            deduction_bytes: None,
            native_ledger_bytes: Some(TTS_NATIVE_LEDGER_BYTES),
            blas_bytes: None,
            sidecar_only: true,
            dedicated: true,
            placement_reason: "rev mismatch test".into(),
            health_poll_interval: Duration::from_secs(5),
            probe_settling_timeout: DEFAULT_PROBE_SETTLING_TIMEOUT,
            install_process_deductions: false,
        })
        .await
        .err()
        .expect("expected revision mismatch failure")
        .to_string();
        assert!(err.contains("revision mismatch"), "{err}");

        // Ledger mismatch fails closed too.
        let mut bad_ledger_handler = LoopbackTtsHandler::new(&plan_hex);
        bad_ledger_handler.native_ledger_bytes = TTS_NATIVE_LEDGER_BYTES + 256;
        let server2 = SidecarRpcServer::start(
            SidecarRpcServerConfig::new("127.0.0.1:0".parse()?, secret.clone(), plan_hash),
            Arc::new(bad_ledger_handler),
        )?;
        let err2 = connect_remote_spark_tts_sidecar(RemoteSparkTtsSpec {
            peer: server2.address(),
            secret,
            plan_hash,
            spark_rank: 0,
            model_id: crate::config::DEFAULT_TTS_MODEL_ID.into(),
            revision: Some(crate::config::DEFAULT_TTS_REVISION.into()),
            aliases: vec!["qwen3-tts".into()],
            default_voice: "vivian".into(),
            deduction_bytes: None,
            native_ledger_bytes: Some(TTS_NATIVE_LEDGER_BYTES),
            blas_bytes: None,
            sidecar_only: true,
            dedicated: true,
            placement_reason: "ledger mismatch test".into(),
            health_poll_interval: Duration::from_secs(5),
            probe_settling_timeout: DEFAULT_PROBE_SETTLING_TIMEOUT,
            install_process_deductions: false,
        })
        .await
        .err()
        .expect("expected ledger mismatch failure")
        .to_string();
        assert!(err2.contains("native ledger mismatch"), "{err2}");
        Ok(())
    }

    /// Live ARM64 GB10 SM121 `--sidecar-only` worker loopback qualification test (mirroring PR 2a's
    /// `qwen3_asr_live_sidecar_only_worker_loopback_sm121`). Invoked explicitly with `--ignored` on
    /// `cassowary` against a live `cuteafd expertd-native --sidecar-only --sidecar-tts-snapshot ...`.
    #[tokio::test]
    #[ignore = "live SM121 GB10 Spark worker loopback qualification (requires QWEN3_TTS_LIVE_PEER)"]
    async fn qwen3_tts_live_sidecar_only_worker_loopback_sm121() -> Result<()> {
        let peer: SocketAddr = std::env::var("QWEN3_TTS_LIVE_PEER")
            .context("QWEN3_TTS_LIVE_PEER not set")?
            .parse()?;
        let auth_file = PathBuf::from(
            std::env::var("QWEN3_TTS_LIVE_AUTH_FILE").context("QWEN3_TTS_LIVE_AUTH_FILE not set")?,
        );
        let plan_hash_hex = std::env::var("QWEN3_TTS_LIVE_PLAN_HASH")
            .context("QWEN3_TTS_LIVE_PLAN_HASH not set")?;
        let plan_hash = parse_hex_32(&plan_hash_hex)?;
        let secret = SidecarAuthSecret::load_from_file(&auth_file)?;
        let report_path = std::env::var("QWEN3_TTS_LOOPBACK_REPORT").ok();

        // 1. Bad HMAC secret must close with 0 response bytes!
        {
            let bad_secret = SidecarAuthSecret::from_bytes([0xde; 32]);
            let bad_client = SidecarRpcClient::new(peer, bad_secret, plan_hash);
            let err = bad_client.probe().await.unwrap_err();
            assert!(
                matches!(err, SidecarRpcClientError::Transport(_)),
                "expected Transport zero-byte close on bad HMAC, got {err:?}"
            );
        }

        // 1b. Print raw PROBE preweight & ledger metrics before reconcile so SM121 calibration
        //     data is always visible on stdout even if TTS_SPARK_RUNTIME_HOST_BYTES needs tuning.
        {
            let raw_client = SidecarRpcClient::new(peer, secret.clone(), plan_hash);
            let raw_probe = raw_client.probe().await?;
            let raw_delta = raw_probe
                .preweight
                .pre_media_free_bytes
                .map(|pre| i128::from(pre) - i128::from(raw_probe.preweight.free_bytes));
            let planned_post_ctx = price_spark_sidecar(
                SidecarKind::Tts,
                TTS_NATIVE_LEDGER_BYTES,
                true,
                SparkBlas::Cold,
            )?
            .post_context_bytes();
            println!(
                "RAW_SM121_PROBE: pre_media_free={:?} post_media_free={} interval1_drop={:?} media_reserved={} planned_post_ctx={} diff_from_planned={:?} rss={}",
                raw_probe.preweight.pre_media_free_bytes,
                raw_probe.preweight.free_bytes,
                raw_delta,
                raw_probe.preweight.media_reserved_bytes,
                planned_post_ctx,
                raw_delta.map(|d| d - i128::from(planned_post_ctx)),
                raw_probe.process_rss_bytes,
            );
        }

        // 2. Connect via production `connect_remote_spark_tts_sidecar` (verifies PROBE + HEALTH +
        //    exact native ledger + Interval 1 UMA reconcile + other_bytes == 0)!
        let remote = connect_remote_spark_tts_sidecar(RemoteSparkTtsSpec {
            peer,
            secret: secret.clone(),
            plan_hash,
            spark_rank: 0,
            model_id: crate::config::DEFAULT_TTS_MODEL_ID.into(),
            revision: Some(crate::config::DEFAULT_TTS_REVISION.into()),
            aliases: vec!["qwen3-tts".into(), "tts-1".into(), "tts-1-hd".into()],
            default_voice: "vivian".into(),
            deduction_bytes: None,
            native_ledger_bytes: Some(TTS_NATIVE_LEDGER_BYTES),
            blas_bytes: None,
            sidecar_only: true,
            dedicated: true,
            placement_reason: "cassowary SM121 --sidecar-only loopback qualification".into(),
            health_poll_interval: Duration::from_secs(5),
            probe_settling_timeout: DEFAULT_PROBE_SETTLING_TIMEOUT,
            install_process_deductions: false,
        })
        .await?;
        let reconcile = remote
            .reconcile_report()
            .context("expected Interval-1 reconcile report")?;
        assert_eq!(reconcile.other_bytes, 0);
        let probe = remote.probe();
        let tts_ledger = probe
            .sidecar_ledgers
            .iter()
            .find(|l| l.sidecar == "qwen3-tts")
            .unwrap();
        assert_eq!(tts_ledger.other_bytes, 0);
        assert_eq!(tts_ledger.total_bytes(), TTS_NATIVE_LEDGER_BYTES);

        // 3. Live incremental streaming synthesis (CustomVoice speaker = vivian & serena):
        let backend = remote.backend();
        let stream_start = Instant::now();
        let mut rx = SpeechBackend::synthesize_stream(
            &backend,
            ValidatedSpeechRequest {
                model: "qwen3-tts".into(),
                input: "Hello from NVIDIA GB10 Spark! Streaming speech synthesis works cleanly across the wire.".into(),
                voice: Some("vivian".into()),
                response_format: SpeechFormat::Pcm,
                language: Some("english".into()),
            },
        )
        .await
        .expect("live streaming synthesis must start");
        let mut first_chunk_ms = None;
        let mut chunk_count = 0usize;
        let mut total_samples = 0usize;
        let mut total_frames = 0u64;
        let mut energy_sq: f64 = 0.0;
        let mut peak_abs: i32 = 0;
        while let Some(item) = rx.recv().await {
            let chunk = item
                .expect("live streaming chunk ok")
                .check_native_rate()
                .map_err(|e| anyhow::anyhow!("unexpected sample rate: {e:?}"))?;
            if first_chunk_ms.is_none() && !chunk.pcm_i16.is_empty() {
                first_chunk_ms = Some(stream_start.elapsed().as_secs_f64() * 1000.0);
            }
            chunk_count += 1;
            total_samples += chunk.pcm_i16.len();
            total_frames += chunk.codec_frames;
            for &s in &chunk.pcm_i16 {
                let v = i32::from(s);
                peak_abs = peak_abs.max(v.abs());
                let f = f64::from(s) / 32768.0;
                energy_sq += f * f;
            }
        }
        let stream_total_ms = stream_start.elapsed().as_secs_f64() * 1000.0;
        let rms = (energy_sq / (total_samples.max(1) as f64)).sqrt();
        assert!(chunk_count >= 2, "expected incremental multi-chunk streaming, got {chunk_count} chunk(s)");
        assert!(total_samples >= TTS_SAMPLES_PER_FRAME * 4, "too few samples: {total_samples}");
        assert!(rms > 0.01 && peak_abs > 500, "synthesized audio appears silent: rms={rms}, peak={peak_abs}");

        // 4. Second speaker verification (CustomVoice speaker = serena):
        let serena_out = SpeechBackend::synthesize(
            &backend,
            ValidatedSpeechRequest {
                model: "qwen3-tts".into(),
                input: "Testing speaker selection on Spark.".into(),
                voice: Some("serena".into()),
                response_format: SpeechFormat::Wav,
                language: Some("english".into()),
            },
        )
        .await
        .expect("serena speaker synthesis succeeds");
        assert!(serena_out.pcm_i16.len() >= TTS_SAMPLES_PER_FRAME * 2);

        // 5. Invalid voice HTTP 400 non-fault (worker stays healthy):
        let bad_err = SpeechBackend::synthesize(
            &backend,
            ValidatedSpeechRequest {
                model: "qwen3-tts".into(),
                input: "Invalid speaker check.".into(),
                voice: Some("not_a_real_speaker".into()),
                response_format: SpeechFormat::Wav,
                language: Some("english".into()),
            },
        )
        .await
        .unwrap_err();
        assert!(matches!(bad_err, SpeechError::BadRequest { param: "voice", .. }), "{bad_err:?}");
        assert!(remote.is_healthy());

        // 6. Live mid-synthesis cooperative `OP_TTS_CANCEL` barge-in drain without worker fault:
        let rpc_client = SidecarRpcClient::new(peer, secret.clone(), plan_hash);
        let cancel_req_id = "cassowary-barge-in-1";
        let mut cancel_stream = rpc_client
            .start_tts_stream(&SidecarTtsRequest {
                request_id: cancel_req_id.into(),
                text: "This is a deliberately longer multi-sentence utterance designed to test live mid-synthesis cooperative cancellation on GB10 Spark hardware. As soon as the first frame group arrives over CAFDSC03, the client issues an authenticated cancel request and verifies bounded millisecond drain with zero worker fault.".into(),
                voice: Some("ryan".into()),
                language: Some("english".into()),
                instructions: None,
                stream: true,
                max_piece_chars: None,
                utterance_seed: 7,
                piece_index_offset: 0,
                deadline_ms: 0,
                count_utterance: false,
                inject_prelaunch_alloc_failure: false,
            })
            .await?;
        let first_ev = cancel_stream.next_event(Some(Duration::from_secs(30))).await?;
        assert!(
            matches!(first_ev, Some(SidecarTtsStreamEvent::Chunk(_))),
            "expected first chunk before barge-in cancel, got {first_ev:?}"
        );
        let cancel_sent = Instant::now();
        let cancel_ack = rpc_client.cancel_tts(cancel_req_id).await?;
        assert!(cancel_ack.found, "worker must find active request_id for cancel");
        let mut drained_cancelled = false;
        loop {
            match cancel_stream.next_event(Some(Duration::from_secs(30))).await {
                Ok(Some(SidecarTtsStreamEvent::Chunk(_))) => continue,
                Err(SidecarRpcClientError::Cancelled) => {
                    drained_cancelled = true;
                    break;
                }
                Ok(Some(SidecarTtsStreamEvent::Done(_))) => break,
                Ok(None) => break,
                Err(other) => panic!("unexpected error during barge-in cancel: {other:?}"),
            }
        }
        let cancel_drain_ms = cancel_sent.elapsed().as_secs_f64() * 1000.0;
        assert!(drained_cancelled, "expected STATUS_CANCELLED on mid-synthesis barge-in");

        // Verify worker is 100% healthy and serves another request cleanly after cancel!
        let post_health = rpc_client.health().await?;
        assert!(post_health.ok);
        let after_cancel = SpeechBackend::synthesize(
            &backend,
            ValidatedSpeechRequest {
                model: "qwen3-tts".into(),
                input: "Post cancel check.".into(),
                voice: Some("vivian".into()),
                response_format: SpeechFormat::Wav,
                language: Some("english".into()),
            },
        )
        .await
        .expect("synthesis succeeds cleanly after barge-in cancel");
        assert!(after_cancel.pcm_i16.len() >= TTS_SAMPLES_PER_FRAME * 2);

        let report = json!({
            "passed": true,
            "peer": peer.to_string(),
            "plan_hash": plan_hash_hex,
            "preweight": probe.preweight,
            "interval1_consumed_bytes": reconcile.interval1_consumed_bytes,
            "remaining_free_bytes": reconcile.remaining_free_bytes,
            "other_bytes": reconcile.other_bytes,
            "process_rss_bytes": probe.process_rss_bytes,
            "ledger": tts_ledger,
            "streaming": {
                "chunks": chunk_count,
                "total_frames": total_frames,
                "total_samples": total_samples,
                "audio_seconds": (total_samples as f64) / (SPEECH_SAMPLE_RATE as f64),
                "first_chunk_ms": first_chunk_ms,
                "total_ms": stream_total_ms,
                "rms": rms,
                "peak_abs": peak_abs,
            },
            "serena_samples": serena_out.pcm_i16.len(),
            "barge_in_cancel": {
                "found": cancel_ack.found,
                "drained_cancelled": drained_cancelled,
                "cancel_drain_ms": cancel_drain_ms,
                "worker_tts_cancel_metrics": post_health.tts_cancel_metrics,
            },
            "post_cancel_samples": after_cancel.pcm_i16.len(),
        });
        println!("{}", serde_json::to_string_pretty(&report)?);
        if let Some(path) = report_path {
            std::fs::write(&path, serde_json::to_string_pretty(&report)?)?;
        }
        Ok(())
    }

    #[test]
    fn sticky_cuda_fault_takes_priority_over_simultaneous_cancellation() -> Result<()> {
        let dir = tempfile::tempdir()?;
        crate::tokenizer::test_helpers::write_synthetic_qwen2_bpe_snapshot(dir.path());
        let tokenizer = Qwen3TtsTokenizer::from_snapshot(dir.path())?;
        let config = Qwen3TtsConfig::custom_voice_0b6_default();

        // Case A: cancellation flag flips true concurrently during piece execution AND the
        // native piece returns sticky CUDA fault 700 -> MUST return FatalCuda (never Cancelled)
        // so start_spark_tts_worker always quarantines ManuallyDrop<NativeTts> and exits fatally.
        let cancelled = Arc::new(AtomicBool::new(false));
        let (chunk_tx, _chunk_rx) = std::sync::mpsc::sync_channel(8);
        let next_seed = AtomicU64::new(1);
        let req = SidecarTtsRequest {
            request_id: "sticky-vs-cancel-a".into(),
            text: "Hello world".into(),
            voice: Some("vivian".into()),
            language: Some("english".into()),
            instructions: None,
            stream: true,
            max_piece_chars: None,
            utterance_seed: 1,
            piece_index_offset: 0,
            deadline_ms: 0,
            count_utterance: true,
            inject_prelaunch_alloc_failure: false,
        };
        let err_a = run_spark_tts_request_with_runner(
            &config,
            &tokenizer,
            "vivian",
            512,
            4_096,
            &next_seed,
            &req,
            &cancelled,
            &chunk_tx,
            |_prompt, _sampling, checkpoint| {
                // Cancel arrives mid-piece; checkpoint returns false, then native layer surfaces
                // sticky CUDA illegal memory access (700).
                cancelled.store(true, Ordering::Release);
                let keep_going = checkpoint(&[100i16; TTS_SAMPLES_PER_FRAME]);
                assert!(!keep_going);
                Err(TtsError::Native(700))
            },
        )
        .unwrap_err();
        assert!(
            matches!(err_a, SidecarTtsExecutionError::FatalCuda { code: 700, .. }),
            "sticky CUDA fault must override simultaneous mid-piece cancel, got {err_a:?}"
        );

        // Case B: chunk receiver drops mid-piece (setting mid_piece_cancelled = true) AND
        // native layer surfaces sticky CUDA fault 719 -> still FatalCuda { code: 719 }.
        let cancelled_b = Arc::new(AtomicBool::new(false));
        let (chunk_tx_b, chunk_rx_b) = std::sync::mpsc::sync_channel(1);
        drop(chunk_rx_b);
        let err_b = run_spark_tts_request_with_runner(
            &config,
            &tokenizer,
            "vivian",
            512,
            4_096,
            &next_seed,
            &req,
            &cancelled_b,
            &chunk_tx_b,
            |_prompt, _sampling, checkpoint| {
                let keep_going = checkpoint(&[200i16; TTS_SAMPLES_PER_FRAME]);
                assert!(!keep_going);
                Err(TtsError::Native(719))
            },
        )
        .unwrap_err();
        assert!(
            matches!(err_b, SidecarTtsExecutionError::FatalCuda { code: 719, .. }),
            "sticky CUDA fault 719 must override closed-channel mid-piece cancel, got {err_b:?}"
        );

        // Case C: non-sticky native error while cancelled still surfaces Cancelled cleanly.
        let cancelled_c = Arc::new(AtomicBool::new(false));
        let (chunk_tx_c, _chunk_rx_c) = std::sync::mpsc::sync_channel(8);
        let err_c = run_spark_tts_request_with_runner(
            &config,
            &tokenizer,
            "vivian",
            512,
            4_096,
            &next_seed,
            &req,
            &cancelled_c,
            &chunk_tx_c,
            |_prompt, _sampling, checkpoint| {
                cancelled_c.store(true, Ordering::Release);
                let _ = checkpoint(&[50i16; TTS_SAMPLES_PER_FRAME]);
                Err(TtsError::Native(2))
            },
        )
        .unwrap_err();
        assert!(
            matches!(err_c, SidecarTtsExecutionError::Cancelled(TtsCancelPhase::MidPiece)),
            "non-sticky error with concurrent cancel should report Cancelled, got {err_c:?}"
        );
        Ok(())
    }

    #[tokio::test]
    async fn realtime_synthesizer_advances_seed_offset_by_actual_done_pieces() -> Result<()> {
        let secret = SidecarAuthSecret::from_bytes([0x61; 32]);
        let plan_hash = [0x62; 32];
        let plan_hex = encode_hex_32(&plan_hash);

        let handler = LoopbackTtsHandler::new(&plan_hex);
        *handler.pieces_per_call.lock().unwrap() = vec![3, 2, 1];
        let recorded = Arc::clone(&handler.recorded_seed_offsets);

        let server = SidecarRpcServer::start(
            SidecarRpcServerConfig::new("127.0.0.1:0".parse()?, secret.clone(), plan_hash),
            Arc::new(handler),
        )?;

        let remote = connect_remote_spark_tts_sidecar(RemoteSparkTtsSpec {
            peer: server.address(),
            secret,
            plan_hash,
            spark_rank: 0,
            model_id: crate::config::DEFAULT_TTS_MODEL_ID.into(),
            revision: Some(crate::config::DEFAULT_TTS_REVISION.into()),
            aliases: vec!["qwen3-tts".into()],
            default_voice: "vivian".into(),
            deduction_bytes: None,
            native_ledger_bytes: Some(TTS_NATIVE_LEDGER_BYTES),
            blas_bytes: None,
            sidecar_only: true,
            dedicated: true,
            placement_reason: "seed offset progression test".into(),
            health_poll_interval: Duration::from_secs(5),
            probe_settling_timeout: DEFAULT_PROBE_SETTLING_TIMEOUT,
            install_process_deductions: false,
        })
        .await?;

        let backend = remote.backend();
        let (text_tx, text_rx) = mpsc::channel(8);
        let (_cancel_tx, cancel_rx) = watch::channel(false);
        let mut audio_stream = Synthesizer::synthesize_stream(
            &backend,
            SynthesisRequest {
                voice: Some("vivian".into()),
                format: "pcm16".into(),
                language: Some("english".into()),
                generation_id: 99,
            },
            text_rx,
            cancel_rx,
        )
        .await
        .expect("realtime stream opens");

        // Send 3 distinct sentences (with trailing whitespace so StreamingSentenceSplitter
        // flushes each sentence boundary cleanly); sentence 1 reports 3 pieces, sentence 2
        // reports 2 pieces, sentence 3 reports 1 piece.
        text_tx
            .send("First long sentence that splits into three pieces. ".into())
            .await?;
        text_tx
            .send("Second sentence that splits into two pieces. ".into())
            .await?;
        text_tx.send("Third short sentence.".into()).await?;
        drop(text_tx);

        let mut received_chunks = 0usize;
        while let Some(item) = next_audio_chunk(&mut audio_stream).await {
            let chunk = item.expect("valid audio chunk");
            assert_eq!(chunk.generation_id, 99);
            received_chunks += 1;
        }
        assert_eq!(received_chunks, 9);

        let calls = recorded.lock().unwrap().clone();
        assert_eq!(calls.len(), 3, "expected 3 sentence RPC calls, got {calls:?}");
        // Same base utterance_seed across all sentences in the generation:
        assert_eq!(calls[0].0, calls[1].0);
        assert_eq!(calls[1].0, calls[2].0);
        // Piece index offsets advance by actual DONE.pieces (0 -> +3 = 3 -> +2 = 5):
        assert_eq!(
            calls.iter().map(|&(_, off)| off).collect::<Vec<_>>(),
            vec![0, 3, 5],
            "realtime piece_index_offset must advance by actual DONE.pieces"
        );
        Ok(())
    }

    #[tokio::test]
    async fn remote_spark_tts_decouples_sidecar_only_worker_mode_from_dedicated_fault_isolation()
    -> Result<()> {
        let secret = SidecarAuthSecret::from_bytes([0x63; 32]);
        let plan_hash = [0x64; 32];
        let plan_hex = encode_hex_32(&plan_hash);

        // Worker runs `--sidecar-only` alongside an encoder (`sidecar_only = true`), while
        // coordinator marks fault isolation as non-dedicated (`dedicated = false`).
        let sidecar_only_server = SidecarRpcServer::start(
            SidecarRpcServerConfig::new("127.0.0.1:0".parse()?, secret.clone(), plan_hash),
            Arc::new(LoopbackTtsHandler::new(&plan_hex)),
        )?;

        // 1. CLI parsing: `--sidecar-tts-sidecar-only` alone sets `sidecar_only=true, dedicated=false`,
        //    while `--sidecar-tts-dedicated` implies `sidecar_only=true, dedicated=true`.
        let key_dir = tempfile::tempdir()?;
        let key_path = key_dir.path().join("auth.key");
        std::fs::write(&key_path, secret.as_bytes())?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&key_path, std::fs::Permissions::from_mode(0o600))?;
        }
        let enc_args = SidecarArgs {
            tts_peer: Some(sidecar_only_server.address().to_string()),
            tts_auth_file: Some(key_path.clone()),
            tts_plan_hash: Some(plan_hex.clone()),
            tts_spark_rank: Some(0),
            tts_sidecar_only: true,
            tts_dedicated: false,
            ..Default::default()
        };
        enc_args.validate_cpu(false)?;
        let mut enc_spec = RemoteSparkTtsSpec::from_args(&enc_args)?;
        assert!(enc_spec.sidecar_only);
        assert!(!enc_spec.dedicated);
        enc_spec.install_process_deductions = false;
        let connected = connect_remote_spark_tts_sidecar(enc_spec).await?;
        assert!(connected.is_healthy());
        assert!(!connected.dedicated());
        assert!(
            connected.reconcile_report().is_none(),
            "encoder-only + sidecar rank must not run standalone --sidecar-only reconcile"
        );
        let stats = (connected.entry().stats.as_ref().unwrap())();
        assert_eq!(stats["sidecar_only"], true);
        assert_eq!(stats["dedicated"], false);
        drop(connected);

        let ded_args = SidecarArgs {
            tts_peer: Some(sidecar_only_server.address().to_string()),
            tts_auth_file: Some(key_path),
            tts_plan_hash: Some(plan_hex.clone()),
            tts_spark_rank: Some(0),
            tts_sidecar_only: false,
            tts_dedicated: true,
            ..Default::default()
        };
        let ded_spec = RemoteSparkTtsSpec::from_args(&ded_args)?;
        assert!(ded_spec.sidecar_only);
        assert!(ded_spec.dedicated);

        // 2. Impossible spec (`dedicated=true, sidecar_only=false`) fails closed immediately!
        let err_invalid = connect_remote_spark_tts_sidecar(RemoteSparkTtsSpec {
            peer: sidecar_only_server.address(),
            secret: secret.clone(),
            plan_hash,
            spark_rank: 0,
            model_id: crate::config::DEFAULT_TTS_MODEL_ID.into(),
            revision: Some(crate::config::DEFAULT_TTS_REVISION.into()),
            aliases: vec!["qwen3-tts".into()],
            default_voice: "vivian".into(),
            deduction_bytes: None,
            native_ledger_bytes: Some(TTS_NATIVE_LEDGER_BYTES),
            blas_bytes: None,
            sidecar_only: false,
            dedicated: true,
            placement_reason: "invalid dedicated without sidecar_only".into(),
            health_poll_interval: Duration::from_secs(5),
            probe_settling_timeout: DEFAULT_PROBE_SETTLING_TIMEOUT,
            install_process_deductions: false,
        })
        .await
        .err()
        .expect("expected dedicated=true without sidecar_only=true to fail closed")
        .to_string();
        assert!(
            err_invalid.contains("dedicated=true requires sidecar_only=true"),
            "{err_invalid}"
        );

        // 3. Real mismatch (`sidecar_only=false` vs worker `sidecar_only=true`) still fails closed!
        let err_mismatch = connect_remote_spark_tts_sidecar(RemoteSparkTtsSpec {
            peer: sidecar_only_server.address(),
            secret: secret.clone(),
            plan_hash,
            spark_rank: 0,
            model_id: crate::config::DEFAULT_TTS_MODEL_ID.into(),
            revision: Some(crate::config::DEFAULT_TTS_REVISION.into()),
            aliases: vec!["qwen3-tts".into()],
            default_voice: "vivian".into(),
            deduction_bytes: None,
            native_ledger_bytes: Some(TTS_NATIVE_LEDGER_BYTES),
            blas_bytes: None,
            sidecar_only: false,
            dedicated: false,
            placement_reason: "shared expected vs sidecar_only worker".into(),
            health_poll_interval: Duration::from_secs(5),
            probe_settling_timeout: DEFAULT_PROBE_SETTLING_TIMEOUT,
            install_process_deductions: false,
        })
        .await
        .err()
        .expect("expected hosting mode mismatch")
        .to_string();
        assert!(err_mismatch.contains("hosting mode mismatch"), "{err_mismatch}");

        // 4. Reverse mismatch (`sidecar_only=true, dedicated=false` vs shared worker `sidecar_only=false`)
        //    also fails closed!
        let mut shared_handler = LoopbackTtsHandler::new(&plan_hex);
        shared_handler.sidecar_only = false;
        let shared_server = SidecarRpcServer::start(
            SidecarRpcServerConfig::new("127.0.0.1:0".parse()?, secret.clone(), plan_hash),
            Arc::new(shared_handler),
        )?;
        let err_rev = connect_remote_spark_tts_sidecar(RemoteSparkTtsSpec {
            peer: shared_server.address(),
            secret,
            plan_hash,
            spark_rank: 0,
            model_id: crate::config::DEFAULT_TTS_MODEL_ID.into(),
            revision: Some(crate::config::DEFAULT_TTS_REVISION.into()),
            aliases: vec!["qwen3-tts".into()],
            default_voice: "vivian".into(),
            deduction_bytes: None,
            native_ledger_bytes: Some(TTS_NATIVE_LEDGER_BYTES),
            blas_bytes: None,
            sidecar_only: true,
            dedicated: false,
            placement_reason: "sidecar_only expected vs shared worker".into(),
            health_poll_interval: Duration::from_secs(5),
            probe_settling_timeout: DEFAULT_PROBE_SETTLING_TIMEOUT,
            install_process_deductions: false,
        })
        .await
        .err()
        .expect("expected reverse hosting mode mismatch")
        .to_string();
        assert!(err_rev.contains("hosting mode mismatch"), "{err_rev}");
        Ok(())
    }
}
