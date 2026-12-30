//! Execution backends for `magi2-serve`:
//! - `ProductionMagi2Backend`: strictly **fail-closed** (refuses with `503 Service Unavailable`
//!   if checkpoint weights, `M2CP` companion, or GPU/RDMA executor is absent — ZERO silent fallbacks!).
//! - `MockFabricServeBackend`: explicit opt-in CPU integration/test backend running the real 40-layer
//!   `Magi2DitEngine` over `magi2-fabric`'s `4+12` / `0+16` distributed runtime + `StreamEdit`.

use crate::m2cp::{
    decode_m2cp_encode_sections, M2cpClient, M2cpDecodeRequest, M2cpEncodeRequest,
};
use crate::protocol::{
    parse_audio_noise_mask, parse_video_noise_mask, validate_common_video_params,
    CreateVideoEditRequest, CreateVideoRequest, StreamEditResultSummary,
};
use magi2_core::memory_ledger::{AspectRatio, ResolutionPreset, WorkloadSpec};
use magi2_core::quant_attn::AttentionPrecision;
use magi2_core::safetensors_meta::validate_checkpoint_dir;
use magi2_dit::attention::{BidirectionalAttentionExecutor, SinkMode};
use magi2_dit::cuda_runtime::{CudaMagi2Backend, CudaMagi2BackendConfig, CudaPreflightReport};
use magi2_dit::engine::{DenoiseRequest, Magi2DitEngine, MultiChunkDenoiseRequest};
use magi2_dit::moe::{MoEExecutor, ReferenceCpuMoEExecutor};
use magi2_dit::ode::StreamEditState;
use magi2_dit::sequence::SequenceBuildSpec;
use magi2_dit::{DitError, DitGeometry};
use magi2_fabric::{
    ClusterSpec, ClusterTopology, DistributedAttentionExecutor, DistributedMoEExecutor,
    ExecutionPlan, MockFabricTransport, NetworkFabricTransport, NetworkedSparkAttentionExecutor,
    NetworkedSparkMoEExecutor,
};
use magi2_transport::M2afTransportMode;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;
use thiserror::Error;

/// Transposes video latents from sequence/DiT row-major layout `[T, H, W, C]` (`T * H * W` tokens
/// of `C = 48` channels) to VAE channel-first layout `[C, T, H, W]` expected by `MAGI-2-TurboVAED`
/// and `Wan2.2_VAE` (matching `SandAI-org/MAGI-2` `data_proxy.py:224`).
pub fn transpose_video_latents_thwc_to_cthw(
    thwc: &[f32],
    t: usize,
    h: usize,
    w: usize,
    c: usize,
) -> Result<Vec<f32>, ServeError> {
    let spatial = t
        .checked_mul(h)
        .and_then(|v| v.checked_mul(w))
        .ok_or_else(|| ServeError::Internal("video latent spatial product overflow".into()))?;
    let expected = spatial
        .checked_mul(c)
        .ok_or_else(|| ServeError::Internal("video latent element count overflow".into()))?;
    if thwc.len() != expected {
        return Err(ServeError::Internal(format!(
            "video latent len {} != expected [T={t}, H={h}, W={w}, C={c}] ({expected})",
            thwc.len()
        )));
    }
    let mut cthw = vec![0.0f32; expected];
    for tok in 0..spatial {
        let src_base = tok * c;
        for ch in 0..c {
            cthw[ch * spatial + tok] = thwc[src_base + ch];
        }
    }
    Ok(cthw)
}

#[derive(Debug, Error)]
pub enum ServeError {
    #[error("bad request: {0}")]
    BadRequest(String),
    #[error("backend unavailable (fail-closed): {0}")]
    BackendUnavailable(String),
    #[error("job cancelled at step {step}")]
    Cancelled { step: usize },
    #[error("internal execution error: {0}")]
    Internal(String),
}

/// Progress & cancellation context passed into blocking job execution.
pub struct JobProgressContext {
    pub cancel: Arc<AtomicBool>,
    on_progress: Box<dyn Fn(usize, usize) + Send + Sync>,
}

impl JobProgressContext {
    pub fn new(
        cancel: Arc<AtomicBool>,
        on_progress: impl Fn(usize, usize) + Send + Sync + 'static,
    ) -> Self {
        Self {
            cancel,
            on_progress: Box::new(on_progress),
        }
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancel.load(Ordering::SeqCst)
    }

    pub fn report_step(&self, current_step: usize, total_steps: usize) {
        (self.on_progress)(current_step, total_steps);
    }
}

#[derive(Debug, Clone)]
pub struct JobExecutionOutput {
    pub output_mp4_path: PathBuf,
    pub output_bytes: u64,
    pub stream_edit_summary: Option<StreamEditResultSummary>,
}

/// Pluggable backend interface for `magi2-serve`.
pub trait ServeBackend: Send + Sync {
    fn backend_name(&self) -> &'static str;
    fn topology_label(&self) -> String;
    fn transport_label(&self) -> String {
        "tcp".into()
    }
    fn ledger_other_bytes_zero(&self) -> Option<bool> {
        None
    }
    fn check_ready(&self) -> Result<(), ServeError>;

    fn execute_generate(
        &self,
        job_id: &str,
        req: &CreateVideoRequest,
        output_mp4_path: &Path,
        ctx: &JobProgressContext,
    ) -> Result<JobExecutionOutput, ServeError>;

    fn execute_edit(
        &self,
        job_id: &str,
        req: &CreateVideoEditRequest,
        output_mp4_path: &Path,
        ctx: &JobProgressContext,
    ) -> Result<JobExecutionOutput, ServeError>;
}

/// Strictly fail-closed production backend: verifies all 37 `RBA-MAGI-2-NVFP4` shards,
/// single-arena `other_bytes == 0` memory ledger fit, `MAGI2_PROGRAMS.json` SM120/SM121 cubins,
/// live `M2CP` companion reachability, and attached `CudaMagi2Backend` (`--features cuda-ops`)
/// before accepting work. NEVER silently falls back to CPU mock weights!
#[derive(Debug, Clone)]
pub struct ProductionMagi2Backend {
    pub model_dir: Option<PathBuf>,
    pub companion_endpoint: Option<String>,
    pub gpu_executor_ready: bool,
    pub topology: ClusterTopology,
    pub transport_mode: M2afTransportMode,
    pub profile_step: bool,
    pub cuda_backend: Option<Arc<CudaMagi2Backend>>,
}

impl ProductionMagi2Backend {
    pub fn new(
        model_dir: Option<PathBuf>,
        companion_endpoint: Option<String>,
        gpu_executor_ready: bool,
        topology: ClusterTopology,
    ) -> Self {
        Self {
            model_dir,
            companion_endpoint,
            gpu_executor_ready,
            topology,
            transport_mode: M2afTransportMode::Auto,
            profile_step: false,
            cuda_backend: None,
        }
    }

    /// Constructs a `ProductionMagi2Backend` directly from a declarative `--cluster-spec`.
    pub fn from_cluster_spec(spec: &ClusterSpec) -> Self {
        let topo = spec.to_topology();
        if let Ok(cfg) = spec.to_cuda_backend_config() {
            let cuda = Arc::new(CudaMagi2Backend::new(cfg));
            let gpu_ready = cuda.is_cuda_ops_linked();
            Self {
                model_dir: Some(spec.model_dir.clone()),
                companion_endpoint: spec.companion_endpoint.clone(),
                gpu_executor_ready: gpu_ready,
                topology: topo,
                transport_mode: spec.transport_mode,
                profile_step: false,
                cuda_backend: Some(cuda),
            }
        } else {
            Self {
                model_dir: Some(spec.model_dir.clone()),
                companion_endpoint: spec.companion_endpoint.clone(),
                gpu_executor_ready: false,
                topology: topo,
                transport_mode: spec.transport_mode,
                profile_step: false,
                cuda_backend: None,
            }
        }
    }

    pub fn with_transport_mode(mut self, mode: M2afTransportMode) -> Self {
        self.transport_mode = mode;
        self
    }

    pub fn with_profile_step(mut self, enabled: bool) -> Self {
        self.profile_step = enabled;
        self
    }

    /// Attaches a real `CudaMagi2Backend` (`--features cuda-ops`) configured with `programs_dir`,
    /// RTX device ordinals, and 6× `magi2-sparkd` endpoints.
    pub fn with_cuda_backend(
        model_dir: PathBuf,
        programs_dir: PathBuf,
        companion_endpoint: Option<String>,
        rtx_devices: Vec<i32>,
        spark_endpoints: Vec<String>,
        topology: ClusterTopology,
        target_sm: i32,
    ) -> Self {
        let cfg = CudaMagi2BackendConfig {
            model_dir: model_dir.clone(),
            programs_dir,
            rtx_devices,
            spark_endpoints,
            rtx_count: topology.rtx_count,
            spark_count: topology.spark_count,
            heads_rtx: topology.heads_rtx,
            spark_attn_heads: topology.spark_attn_heads,
            attention_precision: topology.attention_precision,
            wave_cap: topology.wave_cap,
            target_sm,
        };
        let cuda_backend = Arc::new(CudaMagi2Backend::new(cfg));
        let gpu_ready = cuda_backend.is_cuda_ops_linked();
        Self {
            model_dir: Some(model_dir),
            companion_endpoint,
            gpu_executor_ready: gpu_ready,
            topology,
            transport_mode: M2afTransportMode::Auto,
            profile_step: false,
            cuda_backend: Some(cuda_backend),
        }
    }

    /// Pure-CPU dry-run admission check against real 37-shard headers, single-arena plan,
    /// `other_bytes == 0` memory ledgers, and `MAGI2_PROGRAMS.json` (zero GPU calls!).
    pub fn dry_run_preflight(&self, workload: WorkloadSpec) -> Result<CudaPreflightReport, ServeError> {
        let cuda = self.cuda_backend.as_ref().ok_or_else(|| {
            ServeError::BackendUnavailable(
                "CudaMagi2Backend not configured (--model + --programs required)".into(),
            )
        })?;
        cuda.preflight_check(workload).map_err(|e| {
            ServeError::BackendUnavailable(format!("CudaMagi2Backend preflight failed: {e}"))
        })
    }

    fn verify_all_prerequisites(&self, workload: WorkloadSpec) -> Result<(), ServeError> {
        if let Some(cuda) = &self.cuda_backend {
            let _report = cuda.preflight_check(workload).map_err(|e| {
                ServeError::BackendUnavailable(format!("CudaMagi2Backend preflight failed: {e}"))
            })?;
            let endpoint = self.companion_endpoint.as_deref().ok_or_else(|| {
                ServeError::BackendUnavailable(
                    "M2CP companion_endpoint is not configured; refusing silent fallback".into(),
                )
            })?;
            let mut client = M2cpClient::connect(endpoint).map_err(|e| {
                ServeError::BackendUnavailable(format!(
                    "M2CP companion unreachable at {endpoint}: {e}"
                ))
            })?;
            client.ping().map_err(|e| {
                ServeError::BackendUnavailable(format!("M2CP companion ping failed: {e}"))
            })?;
            return Ok(());
        }

        let model_dir = self.model_dir.as_ref().ok_or_else(|| {
            ServeError::BackendUnavailable(
                "checkpoint model_dir is not configured; refusing silent fallback".into(),
            )
        })?;
        if !model_dir.exists() {
            return Err(ServeError::BackendUnavailable(format!(
                "checkpoint model_dir {} does not exist; refusing silent fallback",
                model_dir.display()
            )));
        }
        validate_checkpoint_dir(model_dir, false).map_err(|e| {
            ServeError::BackendUnavailable(format!(
                "checkpoint validation failed (all 37 shards required): {e}"
            ))
        })?;

        let endpoint = self.companion_endpoint.as_deref().ok_or_else(|| {
            ServeError::BackendUnavailable(
                "M2CP companion_endpoint is not configured; refusing silent fallback".into(),
            )
        })?;
        let mut client = M2cpClient::connect(endpoint).map_err(|e| {
            ServeError::BackendUnavailable(format!("M2CP companion unreachable at {endpoint}: {e}"))
        })?;
        client.ping().map_err(|e| {
            ServeError::BackendUnavailable(format!("M2CP companion ping failed: {e}"))
        })?;

        if !self.gpu_executor_ready {
            return Err(ServeError::BackendUnavailable(
                "CUDA/RDMA MagiMoeV1 GPU executor is not attached; refusing silent CPU fallback"
                    .into(),
            ));
        }
        Ok(())
    }

    fn default_workload() -> WorkloadSpec {
        WorkloadSpec {
            resolution: ResolutionPreset::P720,
            aspect_ratio: AspectRatio::R16x9,
            fps: 25.0,
            seconds: 10.0,
            text_tokens: 512,
            ref_tokens: 0,
            steps: 16,
        }
    }
}

impl ServeBackend for ProductionMagi2Backend {
    fn backend_name(&self) -> &'static str {
        if self.cuda_backend.is_some() {
            "production_magi2_cuda_afd"
        } else {
            "production_magi2_afd"
        }
    }

    fn topology_label(&self) -> String {
        format!(
            "{}xRTX+{}xSpark/{}+{}/spark_attn={}",
            self.topology.rtx_count,
            self.topology.spark_count,
            self.topology.heads_rtx,
            16u8.saturating_sub(self.topology.heads_rtx),
            self.topology.spark_attn_heads
        )
    }

    fn transport_label(&self) -> String {
        format!("{:?}", self.transport_mode).to_ascii_lowercase()
    }

    fn ledger_other_bytes_zero(&self) -> Option<bool> {
        self.cuda_backend
            .as_ref()
            .and_then(|c| c.preflight_check(Self::default_workload()).ok())
            .map(|r| r.all_ledgers_zero_other_bytes)
    }

    fn check_ready(&self) -> Result<(), ServeError> {
        self.verify_all_prerequisites(Self::default_workload())
    }

    fn execute_generate(
        &self,
        job_id: &str,
        req: &CreateVideoRequest,
        output_mp4_path: &Path,
        ctx: &JobProgressContext,
    ) -> Result<JobExecutionOutput, ServeError> {
        let (res_preset, aspect, width, height) = validate_common_video_params(
            &req.prompt,
            &req.resolution,
            &req.aspect_ratio,
            req.fps,
            req.seconds,
            req.steps,
            req.guidance_scale,
        )
        .map_err(ServeError::BadRequest)?;
        let workload = WorkloadSpec {
            resolution: res_preset,
            aspect_ratio: aspect,
            fps: req.fps,
            seconds: req.seconds,
            text_tokens: 512,
            ref_tokens: 0,
            steps: req.steps as u32,
        };
        self.verify_all_prerequisites(workload)?;

        #[cfg(feature = "cuda-ops")]
        if let Some(cuda) = &self.cuda_backend {
            let endpoint = self.companion_endpoint.as_deref().ok_or_else(|| {
                ServeError::BackendUnavailable("missing M2CP companion endpoint".into())
            })?;
            // 1. Live M2CP encode (Qwen3.5-27B-FP8 text + optional I2V first-frame VAE)
            let mut m2cp = M2cpClient::connect(endpoint).map_err(|e| {
                ServeError::BackendUnavailable(format!("M2CP connect for encode: {e}"))
            })?;
            let mode_str = if req.first_frame_path.is_some() {
                "i2v"
            } else {
                "t2v"
            };
            let (enc_rep, enc_blob) = m2cp
                .encode(&M2cpEncodeRequest {
                    prompt: req.prompt.clone(),
                    mode: mode_str.into(),
                    width,
                    height,
                    fps: req.fps,
                    seconds: req.seconds,
                    first_frame_path: req.first_frame_path.clone(),
                    ref_image_paths: vec![],
                    ref_video_paths: vec![],
                    ref_audio_paths: vec![],
                    source_video_path: None,
                    source_audio_path: None,
                    video_noise_mask_json: None,
                    audio_noise_mask_json: None,
                    edit_feather_px: 0,
                    edit_region: None,
                })
                .map_err(|e| ServeError::Internal(format!("M2CP encode failed: {e}")))?;
            let sections = decode_m2cp_encode_sections(&enc_rep, &enc_blob)
                .map_err(|e| ServeError::Internal(format!("M2CP encode decode: {e}")))?;

            // 2. Connect live 6xSpark M2AF fabric (RoCE ibverbs / Auto / TCP) & verify workers!
            let spark_map: std::collections::BTreeMap<u8, String> = cuda
                .config
                .spark_endpoints
                .iter()
                .enumerate()
                .map(|(idx, ep)| (idx as u8, ep.clone()))
                .collect();
            let transport = Arc::new(
                NetworkFabricTransport::connect_with_mode(
                    magi2_fabric::P2pTransportMode::StagedWireLoopback,
                    &spark_map,
                    self.transport_mode,
                    None,
                )
                .map_err(|e| {
                    ServeError::BackendUnavailable(format!("connect 6xSpark M2AF failed: {e}"))
                })?,
            );
            for (&srank, client) in &transport.spark_clients {
                let info = client.ping().map_err(|e| {
                    ServeError::BackendUnavailable(format!("magi2-sparkd ping failed: {e}"))
                })?;
                eprintln!(
                    "[magi2-serve] spark{srank} READY mode={:?} heads={:?} mask=0x{:04x}",
                    client.active_transport_mode(),
                    info.owned_heads,
                    info.head_mask
                );
            }

            // 3. Open live GPU 482B DiT cluster session (2xRTX single static weight arenas +
            //    fixed workspaces + SM120a cubins + bidirectional P2P!)
            let load_t0 = std::time::Instant::now();
            let mut session = magi2_dit::cuda_dit::CudaDitSession::open_cluster(cuda, workload)
                .map_err(|e| ServeError::BackendUnavailable(format!("CUDA DiT session open: {e}")))?;
            session.set_profile_step(
                self.profile_step || magi2_dit::cuda_dit::profile_step_enabled_from_env(),
            );
            eprintln!(
                "[magi2-serve] loaded 2xRTX cluster session in {:.2}s (dual_rtx={}, rtx0_arena={:.2}GiB, rtx0_ws={:.2}GiB, rtx1_arena={:.2}GiB, rtx1_ws={:.2}GiB)",
                load_t0.elapsed().as_secs_f64(),
                session.peer_rtx1.is_some(),
                session.arena.plan.total_arena_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                session.runtime.workspace_plan.total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                session
                    .peer_rtx1
                    .as_ref()
                    .map(|p| p.arena.plan.total_arena_bytes as f64 / (1024.0 * 1024.0 * 1024.0))
                    .unwrap_or(0.0),
                session
                    .peer_rtx1
                    .as_ref()
                    .map(|p| p.ws_plan.total_bytes as f64 / (1024.0 * 1024.0 * 1024.0))
                    .unwrap_or(0.0),
            );
            let video_t = enc_rep.video_latent_shape[1];
            let video_h = enc_rep.video_latent_shape[2];
            let video_w = enc_rep.video_latent_shape[3];
            let audio_len = enc_rep.audio_latent_shape[0];
            let valid_rows = video_t * video_h * video_w + audio_len + enc_rep.text_tokens;
            let exec_plan = ExecutionPlan::build_full_magi2(self.topology.clone(), valid_rows)
                .map_err(|e| ServeError::Internal(format!("execution plan: {e}")))?;
            let session_id = job_id
                .bytes()
                .fold(1605u64, |a, b| a.wrapping_mul(131).wrapping_add(u64::from(b)));
            let bridge = magi2_fabric::NetworkedCudaFabricBridge::new(
                exec_plan,
                Arc::clone(&transport),
                0,
                session_id,
                0x4D41_4749,
                req.seed,
            );

            let uncond_text = if (req.guidance_scale - 1.0).abs() > 1e-6 {
                Some(vec![0.0f32; sections.text_embeds_f32.len()])
            } else {
                None
            };
            let chunks = req.chunks.max(1);
            let total_steps = req.steps * chunks;
            let base_req = DenoiseRequest {
                seq_spec: SequenceBuildSpec {
                    video_t,
                    video_h,
                    video_w,
                    audio_len,
                    text_len: enc_rep.text_tokens,
                    fps: req.fps,
                    sp_world_size: usize::from(self.topology.rtx_count),
                    ref_standalone_audios: vec![],
                    ref_images: vec![],
                    ref_videos: vec![],
                },
                text_embeds_f32: sections.text_embeds_f32,
                ref_features_f32: vec![],
                steps: req.steps,
                video_shift: 7.0,
                audio_shift: 3.0,
                seed: req.seed,
                schedule: req.schedule,
                guidance_scale: req.guidance_scale,
                uncond_text_embeds_f32: uncond_text,
                attention_precision: req.attention_precision,
                first_frame_f32: req
                    .first_frame_latents_f32
                    .clone()
                    .or(sections.first_frame_f32),
                video_edit: None,
                audio_edit: None,
                initial_noise_override: None,
            };
            let dit_t0 = std::time::Instant::now();
            let multi = session
                .denoise_multi_chunk_gpu(
                    &MultiChunkDenoiseRequest {
                        base_request: base_req,
                        num_chunks: chunks,
                        kv_cache_precision: req.attention_precision,
                    },
                    &bridge,
                    |c, _nc, step, steps| {
                        if ctx.is_cancelled() {
                            return false;
                        }
                        ctx.report_step(c * steps + step, total_steps);
                        !ctx.is_cancelled()
                    },
                )
                .map_err(|e| match e {
                    DitError::Cancelled { step } => ServeError::Cancelled { step },
                    other => ServeError::Internal(other.to_string()),
                })?;
            let dit_elapsed_s = dit_t0.elapsed().as_secs_f64();
            ctx.report_step(total_steps, total_steps);

            // Log per-Spark RoCE / fabric telemetry after denoising!
            let mut total_roce_tx = 0u64;
            let mut total_roce_rx = 0u64;
            let mut total_m2af_strict = 0u64;
            for (&srank, client) in &transport.spark_clients {
                if let Some(tel) = client.roce_telemetry() {
                    total_roce_tx += tel.bytes_tx;
                    total_roce_rx += tel.bytes_rx;
                    total_m2af_strict += tel.m2af_strict_frames;
                    eprintln!(
                        "[magi2-serve] roce spark{srank}: tx={:.2}GiB rx={:.2}GiB m2af_strict={} send_wc={} recv_wc={} hot_poll={} ev_wait={}",
                        tel.bytes_tx as f64 / (1024.0 * 1024.0 * 1024.0),
                        tel.bytes_rx as f64 / (1024.0 * 1024.0 * 1024.0),
                        tel.m2af_strict_frames,
                        tel.send_completions,
                        tel.recv_completions,
                        tel.hot_poll_hits,
                        tel.event_channel_waits,
                    );
                }
            }
            eprintln!(
                "[magi2-serve] denoise complete in {:.2}s ({:.2}s/step) | total_roce_tx={:.2}GiB total_roce_rx={:.2}GiB total_m2af_strict={}",
                dit_elapsed_s,
                dit_elapsed_s / (total_steps.max(1) as f64),
                total_roce_tx as f64 / (1024.0 * 1024.0 * 1024.0),
                total_roce_rx as f64 / (1024.0 * 1024.0 * 1024.0),
                total_m2af_strict,
            );

            // 4. Transpose video latents [T_total, H, W, 48] -> [48, T_total, H, W] & live M2CP decode!
            let video_cthw = transpose_video_latents_thwc_to_cthw(
                &multi.video_latents_f32,
                video_t * chunks,
                video_h,
                video_w,
                48,
            )?;
            let dec_t0 = std::time::Instant::now();
            let mut dec_client = M2cpClient::connect(endpoint).map_err(|e| {
                ServeError::BackendUnavailable(format!("M2CP connect for decode: {e}"))
            })?;
            let dec_rep = dec_client
                .decode(
                    &M2cpDecodeRequest {
                        output_mp4_path: output_mp4_path.display().to_string(),
                        width,
                        height,
                        fps: req.fps,
                        video_latent_shape: [48, video_t * chunks, video_h, video_w],
                        audio_latent_shape: [audio_len * chunks, 64],
                        video_bytes: video_cthw.len() * 4,
                        audio_bytes: multi.audio_latents_f32.len() * 4,
                        source_video_path: None,
                        source_audio_path: None,
                        video_noise_mask_json: None,
                        audio_noise_mask_json: None,
                        edit_feather_px: 0,
                        edit_region: None,
                    },
                    &video_cthw,
                    &multi.audio_latents_f32,
                )
                .map_err(|e| ServeError::Internal(format!("M2CP decode failed: {e}")))?;
            eprintln!(
                "[magi2-serve] M2CP decode + MP4 mux complete in {:.2}s ({} frames, {} bytes -> {})",
                dec_t0.elapsed().as_secs_f64(),
                dec_rep.output_frames,
                dec_rep.bytes_written,
                dec_rep.output_mp4_path,
            );

            return Ok(JobExecutionOutput {
                output_mp4_path: output_mp4_path.to_path_buf(),
                output_bytes: dec_rep.bytes_written,
                stream_edit_summary: None,
            });
        }
        let _ = (job_id, width, height, output_mp4_path, ctx);
        Err(ServeError::BackendUnavailable(
            "production 482B GPU generation requires --features cuda-ops + attached CudaMagi2Backend"
                .into(),
        ))
    }

    fn execute_edit(
        &self,
        job_id: &str,
        req: &CreateVideoEditRequest,
        output_mp4_path: &Path,
        ctx: &JobProgressContext,
    ) -> Result<JobExecutionOutput, ServeError> {
        let (res_preset, aspect, width, height) = validate_common_video_params(
            &req.prompt,
            &req.resolution,
            &req.aspect_ratio,
            req.fps,
            req.seconds,
            req.steps,
            req.guidance_scale,
        )
        .map_err(ServeError::BadRequest)?;
        let workload = WorkloadSpec {
            resolution: res_preset,
            aspect_ratio: aspect,
            fps: req.fps,
            seconds: req.seconds,
            text_tokens: 512,
            ref_tokens: 0,
            steps: req.steps as u32,
        };
        self.verify_all_prerequisites(workload)?;

        #[cfg(feature = "cuda-ops")]
        if let Some(cuda) = &self.cuda_backend {
            let endpoint = self.companion_endpoint.as_deref().ok_or_else(|| {
                ServeError::BackendUnavailable("missing M2CP companion endpoint".into())
            })?;
            let vm_str = req.video_noise_mask.as_ref().map(|v| v.to_string());
            let am_str = req.audio_noise_mask.as_ref().map(|v| v.to_string());
            let mut m2cp = M2cpClient::connect(endpoint).map_err(|e| {
                ServeError::BackendUnavailable(format!("M2CP connect for edit encode: {e}"))
            })?;
            let (enc_rep, enc_blob) = m2cp
                .encode(&M2cpEncodeRequest {
                    prompt: req.prompt.clone(),
                    mode: "edit".into(),
                    width,
                    height,
                    fps: req.fps,
                    seconds: req.seconds,
                    first_frame_path: None,
                    ref_image_paths: vec![],
                    ref_video_paths: vec![],
                    ref_audio_paths: vec![],
                    source_video_path: req.source_video_path.clone(),
                    source_audio_path: req.source_audio_path.clone(),
                    video_noise_mask_json: vm_str.clone(),
                    audio_noise_mask_json: am_str.clone(),
                    edit_feather_px: req.edit_feather_px,
                    edit_region: req.edit_region,
                })
                .map_err(|e| ServeError::Internal(format!("M2CP edit encode failed: {e}")))?;
            let sections = decode_m2cp_encode_sections(&enc_rep, &enc_blob)
                .map_err(|e| ServeError::Internal(format!("M2CP edit encode decode: {e}")))?;

            let video_t = enc_rep.video_latent_shape[1];
            let video_h = enc_rep.video_latent_shape[2];
            let video_w = enc_rep.video_latent_shape[3];
            let audio_len = enc_rep.audio_latent_shape[0];
            let v_tokens = video_t * video_h * video_w;
            let has_tail = (req.fps - 25.0).abs() < 1e-6;

            let v_mask = match &req.video_noise_mask {
                Some(val) => Some(
                    parse_video_noise_mask(val, video_t, video_h, video_w, has_tail)
                        .map_err(ServeError::BadRequest)?,
                ),
                None => sections.edit_video_mask_f32.clone(),
            };
            let a_mask = match &req.audio_noise_mask {
                Some(val) => {
                    Some(parse_audio_noise_mask(val, audio_len).map_err(ServeError::BadRequest)?)
                }
                None => sections.edit_audio_mask_f32.clone(),
            };
            let v_clean = req
                .source_video_latents_f32
                .clone()
                .or(sections.edit_video_clean_f32)
                .unwrap_or_else(|| vec![0.0f32; v_tokens * 48]);
            let a_clean = req
                .source_audio_latents_f32
                .clone()
                .or(sections.edit_audio_clean_f32)
                .unwrap_or_else(|| vec![0.0f32; audio_len * 64]);

            let video_edit = match &v_mask {
                Some(m) => Some(
                    StreamEditState::new(v_clean.clone(), m.clone(), v_tokens, 48)
                        .map_err(|e| ServeError::BadRequest(e.to_string()))?,
                ),
                None => None,
            };
            let audio_edit = match &a_mask {
                Some(m) => Some(
                    StreamEditState::new(a_clean.clone(), m.clone(), audio_len, 64)
                        .map_err(|e| ServeError::BadRequest(e.to_string()))?,
                ),
                None => None,
            };

            let spark_map: std::collections::BTreeMap<u8, String> = cuda
                .config
                .spark_endpoints
                .iter()
                .enumerate()
                .map(|(idx, ep)| (idx as u8, ep.clone()))
                .collect();
            let transport = Arc::new(
                NetworkFabricTransport::connect_with_mode(
                    magi2_fabric::P2pTransportMode::StagedWireLoopback,
                    &spark_map,
                    self.transport_mode,
                    None,
                )
                .map_err(|e| {
                    ServeError::BackendUnavailable(format!("connect 6xSpark M2AF failed: {e}"))
                })?,
            );
            let mut session = magi2_dit::cuda_dit::CudaDitSession::open_cluster(cuda, workload)
                .map_err(|e| ServeError::BackendUnavailable(format!("CUDA DiT session open: {e}")))?;
            session.set_profile_step(
                self.profile_step || magi2_dit::cuda_dit::profile_step_enabled_from_env(),
            );
            let valid_rows = v_tokens + audio_len + enc_rep.text_tokens;
            let exec_plan = ExecutionPlan::build_full_magi2(self.topology.clone(), valid_rows)
                .map_err(|e| ServeError::Internal(format!("execution plan: {e}")))?;
            let session_id = job_id
                .bytes()
                .fold(1605u64, |a, b| a.wrapping_mul(131).wrapping_add(u64::from(b)));
            let bridge = magi2_fabric::NetworkedCudaFabricBridge::new(
                exec_plan,
                Arc::clone(&transport),
                0,
                session_id,
                0x4D41_4749,
                req.seed,
            );
            let uncond_text = if (req.guidance_scale - 1.0).abs() > 1e-6 {
                Some(vec![0.0f32; sections.text_embeds_f32.len()])
            } else {
                None
            };
            let base_req = DenoiseRequest {
                seq_spec: SequenceBuildSpec {
                    video_t,
                    video_h,
                    video_w,
                    audio_len,
                    text_len: enc_rep.text_tokens,
                    fps: req.fps,
                    sp_world_size: usize::from(self.topology.rtx_count),
                    ref_standalone_audios: vec![],
                    ref_images: vec![],
                    ref_videos: vec![],
                },
                text_embeds_f32: sections.text_embeds_f32,
                ref_features_f32: vec![],
                steps: req.steps,
                video_shift: 7.0,
                audio_shift: 3.0,
                seed: req.seed,
                schedule: req.schedule,
                guidance_scale: req.guidance_scale,
                uncond_text_embeds_f32: uncond_text,
                attention_precision: req.attention_precision,
                first_frame_f32: None,
                video_edit,
                audio_edit,
                initial_noise_override: None,
            };
            let multi = session
                .denoise_multi_chunk_gpu(
                    &MultiChunkDenoiseRequest {
                        base_request: base_req,
                        num_chunks: 1,
                        kv_cache_precision: req.attention_precision,
                    },
                    &bridge,
                    |_c, _nc, step, steps| {
                        if ctx.is_cancelled() {
                            return false;
                        }
                        ctx.report_step(step, steps);
                        !ctx.is_cancelled()
                    },
                )
                .map_err(|e| match e {
                    DitError::Cancelled { step } => ServeError::Cancelled { step },
                    other => ServeError::Internal(other.to_string()),
                })?;
            ctx.report_step(req.steps, req.steps);

            let (mut vp, mut vg, mut vpart, mut v_exact) = (0usize, 0usize, 0usize, true);
            if let Some(m) = &v_mask {
                for (tok, &r) in m.iter().enumerate() {
                    if r == 0.0 {
                        vp += 1;
                        let base = tok * 48;
                        for c in 0..48 {
                            if multi.video_latents_f32[base + c].to_bits()
                                != v_clean[base + c].to_bits()
                            {
                                v_exact = false;
                            }
                        }
                    } else if r == 1.0 {
                        vg += 1;
                    } else {
                        vpart += 1;
                    }
                }
            }
            let (mut ap, mut ag, mut apart, mut a_exact) = (0usize, 0usize, 0usize, true);
            if let Some(m) = &a_mask {
                for (tok, &r) in m.iter().enumerate() {
                    if r == 0.0 {
                        ap += 1;
                        let base = tok * 64;
                        for c in 0..64 {
                            if multi.audio_latents_f32[base + c].to_bits()
                                != a_clean[base + c].to_bits()
                            {
                                a_exact = false;
                            }
                        }
                    } else if r == 1.0 {
                        ag += 1;
                    } else {
                        apart += 1;
                    }
                }
            }
            let summary = StreamEditResultSummary {
                video_preserved_tokens: vp,
                video_generated_tokens: vg,
                video_partial_tokens: vpart,
                audio_preserved_tokens: ap,
                audio_generated_tokens: ag,
                audio_partial_tokens: apart,
                unmasked_video_bitwise_exact: v_exact,
                unmasked_audio_bitwise_exact: a_exact,
            };

            let video_cthw = transpose_video_latents_thwc_to_cthw(
                &multi.video_latents_f32,
                video_t,
                video_h,
                video_w,
                48,
            )?;
            let mut dec_client = M2cpClient::connect(endpoint).map_err(|e| {
                ServeError::BackendUnavailable(format!("M2CP connect for edit decode: {e}"))
            })?;
            let dec_rep = dec_client
                .decode(
                    &M2cpDecodeRequest {
                        output_mp4_path: output_mp4_path.display().to_string(),
                        width,
                        height,
                        fps: req.fps,
                        video_latent_shape: [48, video_t, video_h, video_w],
                        audio_latent_shape: [audio_len, 64],
                        video_bytes: video_cthw.len() * 4,
                        audio_bytes: multi.audio_latents_f32.len() * 4,
                        source_video_path: req.source_video_path.clone(),
                        source_audio_path: req.source_audio_path.clone(),
                        video_noise_mask_json: vm_str,
                        audio_noise_mask_json: am_str,
                        edit_feather_px: req.edit_feather_px,
                        edit_region: req.edit_region,
                    },
                    &video_cthw,
                    &multi.audio_latents_f32,
                )
                .map_err(|e| ServeError::Internal(format!("M2CP edit decode failed: {e}")))?;

            return Ok(JobExecutionOutput {
                output_mp4_path: output_mp4_path.to_path_buf(),
                output_bytes: dec_rep.bytes_written,
                stream_edit_summary: Some(summary),
            });
        }
        let _ = (job_id, width, height, output_mp4_path, ctx);
        Err(ServeError::BackendUnavailable(
            "production 482B GPU StreamEdit requires --features cuda-ops + attached CudaMagi2Backend"
                .into(),
        ))
    }
}

/// Compact 40-layer, 16-MoE-head, 16Q/8KV geometry preserving every MAGI-2 architectural
/// invariant (`mm_layers=[0,1,38,39]`, 36 MoE layers, 4 mHC streams, `4+12` / `0+16` head splits)
/// for deterministic CPU integration tests and mock-fabric serving smoke tests.
pub fn mock_serve_40l_16head_geometry() -> DitGeometry {
    DitGeometry {
        num_layers: 40,
        hidden_size: 32,
        num_stream: 4,
        num_heads_q: 16,
        num_heads_kv: 8,
        head_dim: 16,
        rope_dim: 8,
        intermediate_size: 32,
        video_in_channels: 8,
        audio_in_channels: 12,
        text_in_channels: 16,
        num_modalities: 3,
        mm_layers: vec![0, 1, 38, 39],
        num_moe_heads: 16,
        moe_head_dim: 8,
        experts_per_head: 4,
        top_k: 2,
        route_scale: 5.16,
        expert_intermediate_size: 8,
        shared_intermediate_size: 8,
        modality_intermediate_size: 8,
        mm_mlp_chunk_rows: 4,
        moe_wave_cap: 4,
    }
}

/// Explicit opt-in deterministic CPU/mock-fabric backend for end-to-end HTTP integration tests
/// (supports both in-memory `MockFabricTransport` AND live 6-worker loopback `NetworkFabricTransport`
/// `M2AF` TCP sockets + live `M2CP` companion encode/decode!).
pub struct MockFabricServeBackend {
    pub topology: ClusterTopology,
    pub companion_endpoint: Option<String>,
    pub enable_m2cp_encode: bool,
    pub step_delay_ms: u64,
    pub latent_t: usize,
    pub latent_h: usize,
    pub latent_w: usize,
    pub audio_len: usize,
    network_transport: Option<Arc<NetworkFabricTransport>>,
    engine: Arc<Magi2DitEngine>,
    ref_moe: Arc<ReferenceCpuMoEExecutor>,
}

impl MockFabricServeBackend {
    pub fn new(topology: ClusterTopology, companion_endpoint: Option<String>) -> Self {
        let geom = mock_serve_40l_16head_geometry();
        let (engine, ref_moe) = Magi2DitEngine::build_deterministic_test_engine(geom)
            .expect("deterministic mock serve engine build must succeed");
        Self {
            topology,
            companion_endpoint,
            enable_m2cp_encode: false,
            step_delay_ms: 0,
            latent_t: 2,
            latent_h: 2,
            latent_w: 2,
            audio_len: 4,
            network_transport: None,
            engine: Arc::new(engine),
            ref_moe: Arc::new(ref_moe),
        }
    }

    /// Attaches a live 6-worker `NetworkFabricTransport` (`M2AF` sockets) so `/v1/videos` and
    /// `/v1/videos/edits` exercise real multi-worker socket fanout end-to-end!
    pub fn with_network_fabric(
        mut self,
        transport: Arc<NetworkFabricTransport>,
        enable_m2cp_encode: bool,
    ) -> Self {
        self.network_transport = Some(transport);
        self.enable_m2cp_encode = enable_m2cp_encode;
        self
    }

    pub fn with_m2cp_encode(mut self, enable: bool) -> Self {
        self.enable_m2cp_encode = enable;
        self
    }

    pub fn with_step_delay_ms(mut self, delay_ms: u64) -> Self {
        self.step_delay_ms = delay_ms;
        self
    }

    pub fn reference_moe(&self) -> Arc<ReferenceCpuMoEExecutor> {
        Arc::clone(&self.ref_moe)
    }

    fn build_fabric_executors(
        &self,
        valid_rows: usize,
        precision: AttentionPrecision,
    ) -> Result<
        (
            Box<dyn BidirectionalAttentionExecutor>,
            Box<dyn MoEExecutor>,
        ),
        ServeError,
    > {
        let mut topo = self.topology.clone();
        topo.attention_precision = precision;
        topo.wave_cap = topo.wave_cap.min(4).max(2);
        let plan = ExecutionPlan::build(
            topo,
            valid_rows,
            self.engine.geom.num_heads_q,
            self.engine.geom.num_heads_kv,
            self.engine.geom.head_dim,
            self.engine.geom.num_moe_heads,
        )
        .map_err(|e| ServeError::Internal(format!("fabric execution plan: {e}")))?;
        if let Some(net) = &self.network_transport {
            let attn = NetworkedSparkAttentionExecutor::new(
                plan.clone(),
                Arc::clone(net),
                SinkMode::OnlineFused,
            );
            let moe = NetworkedSparkMoEExecutor::new(
                plan,
                Arc::clone(net),
                Some(Arc::clone(&self.ref_moe)),
                1605,
                0x4D41_4749,
                1,
            );
            return Ok((Box::new(attn), Box::new(moe)));
        }
        let transport = Arc::new(MockFabricTransport::new());
        let attn = DistributedAttentionExecutor::new(
            plan.clone(),
            Arc::clone(&transport),
            SinkMode::OnlineFused,
        );
        let moe = DistributedMoEExecutor::from_reference(
            plan,
            transport,
            Arc::clone(&self.ref_moe),
            1605,
            0x4D41_4749,
            1,
        );
        Ok((Box::new(attn), Box::new(moe)))
    }

    fn maybe_m2cp_encode_text(
        &self,
        prompt: &str,
        mode: &str,
        width: u32,
        height: u32,
        fps: f64,
        seconds: f64,
        text_len: usize,
    ) -> Result<Option<Vec<f32>>, ServeError> {
        if !self.enable_m2cp_encode {
            return Ok(None);
        }
        let Some(ep) = &self.companion_endpoint else {
            return Ok(None);
        };
        let mut client = M2cpClient::connect(ep).map_err(|e| {
            ServeError::BackendUnavailable(format!("M2CP companion connect for encode: {e}"))
        })?;
        let (rep, blob) = client
            .encode(&M2cpEncodeRequest {
                prompt: prompt.to_string(),
                mode: mode.to_string(),
                width,
                height,
                fps,
                seconds,
                first_frame_path: None,
                ref_image_paths: vec![],
                ref_video_paths: vec![],
                ref_audio_paths: vec![],
                source_video_path: None,
                source_audio_path: None,
                video_noise_mask_json: None,
                audio_noise_mask_json: None,
                edit_feather_px: 0,
                edit_region: None,
            })
            .map_err(|e| ServeError::Internal(format!("M2CP encode failed: {e}")))?;
        let sections = decode_m2cp_encode_sections(&rep, &blob)
            .map_err(|e| ServeError::Internal(format!("M2CP decode encode sections: {e}")))?;
        let want = text_len * self.engine.geom.text_in_channels;
        if sections.text_embeds_f32.is_empty() {
            return Ok(None);
        }
        let mut projected = vec![0.0f32; want];
        for (i, dst) in projected.iter_mut().enumerate() {
            *dst = sections.text_embeds_f32[i % sections.text_embeds_f32.len()];
        }
        Ok(Some(projected))
    }

    fn write_or_m2cp_decode_mp4(
        &self,
        job_id: &str,
        width: u32,
        height: u32,
        fps: f64,
        video_latents: &[f32],
        audio_latents: &[f32],
        output_mp4_path: &Path,
        video_t: usize,
        audio_len: usize,
        edit_meta: Option<(&CreateVideoEditRequest, Option<String>, Option<String>)>,
    ) -> Result<u64, ServeError> {
        if let Some(parent) = output_mp4_path.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| ServeError::Internal(format!("create output dir: {e}")))?;
        }
        if let Some(ep) = &self.companion_endpoint {
            let mut client = M2cpClient::connect(ep).map_err(|e| {
                ServeError::BackendUnavailable(format!("M2CP companion connect failed: {e}"))
            })?;
            let (src_v, src_a, v_mask, a_mask, feather, region) = match edit_meta {
                Some((ereq, vm, am)) => (
                    ereq.source_video_path.clone(),
                    ereq.source_audio_path.clone(),
                    vm,
                    am,
                    ereq.edit_feather_px,
                    ereq.edit_region,
                ),
                None => (None, None, None, None, 0, None),
            };
            let dec_req = M2cpDecodeRequest {
                output_mp4_path: output_mp4_path.display().to_string(),
                width,
                height,
                fps,
                video_latent_shape: [
                    self.engine.geom.video_in_channels,
                    video_t,
                    self.latent_h,
                    self.latent_w,
                ],
                audio_latent_shape: [audio_len, self.engine.geom.audio_in_channels],
                video_bytes: video_latents.len() * 4,
                audio_bytes: audio_latents.len() * 4,
                source_video_path: src_v,
                source_audio_path: src_a,
                video_noise_mask_json: v_mask,
                audio_noise_mask_json: a_mask,
                edit_feather_px: feather,
                edit_region: region,
            };
            let rep = client
                .decode(&dec_req, video_latents, audio_latents)
                .map_err(|e| ServeError::Internal(format!("M2CP decode failed: {e}")))?;
            return Ok(rep.bytes_written);
        }

        // Write a minimal valid ISO-BMFF MP4 container (`ftyp` + `free` metadata + `mdat`) for pure CPU tests.
        let meta = format!(
            "magi2-mock-mp4 job={job_id} {}x{}@{}fps v_elems={} a_elems={}",
            width,
            height,
            fps,
            video_latents.len(),
            audio_latents.len()
        );
        let bytes = build_minimal_mp4_bytes(meta.as_bytes(), video_latents);
        fs::write(output_mp4_path, &bytes)
            .map_err(|e| ServeError::Internal(format!("write mp4: {e}")))?;
        Ok(bytes.len() as u64)
    }
}

fn build_minimal_mp4_bytes(tag: &[u8], latents: &[f32]) -> Vec<u8> {
    let mut out = Vec::new();
    // 1. ISO-BMFF `ftyp` box (24 bytes: isom / iso2 / mp41)
    let ftyp_size: u32 = 24;
    out.extend_from_slice(&ftyp_size.to_be_bytes());
    out.extend_from_slice(b"ftypisom\x00\x00\x02\x00isommp41");

    // 2. `free` box carrying job metadata tag
    let free_size: u32 = 8 + tag.len() as u32;
    out.extend_from_slice(&free_size.to_be_bytes());
    out.extend_from_slice(b"free");
    out.extend_from_slice(tag);

    // 3. `mdat` box carrying little-endian digest bytes of denoised latents
    let payload_len = (latents.len().min(64)) * 4;
    let mdat_size: u32 = 8 + payload_len as u32;
    out.extend_from_slice(&mdat_size.to_be_bytes());
    out.extend_from_slice(b"mdat");
    for &v in latents.iter().take(64) {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

impl ServeBackend for MockFabricServeBackend {
    fn backend_name(&self) -> &'static str {
        "mock_fabric_cpu_40l"
    }

    fn topology_label(&self) -> String {
        format!(
            "{}xRTX+{}xSpark/{}+{}/spark_attn={}",
            self.topology.rtx_count,
            self.topology.spark_count,
            self.topology.heads_rtx,
            16u8.saturating_sub(self.topology.heads_rtx),
            self.topology.spark_attn_heads
        )
    }

    fn check_ready(&self) -> Result<(), ServeError> {
        if let Some(ep) = &self.companion_endpoint {
            let mut client = M2cpClient::connect(ep).map_err(|e| {
                ServeError::BackendUnavailable(format!("M2CP companion unreachable at {ep}: {e}"))
            })?;
            client.ping().map_err(|e| {
                ServeError::BackendUnavailable(format!("M2CP companion ping failed: {e}"))
            })?;
        }
        Ok(())
    }

    fn execute_generate(
        &self,
        job_id: &str,
        req: &CreateVideoRequest,
        output_mp4_path: &Path,
        ctx: &JobProgressContext,
    ) -> Result<JobExecutionOutput, ServeError> {
        let (_, _, width, height) = validate_common_video_params(
            &req.prompt,
            &req.resolution,
            &req.aspect_ratio,
            req.fps,
            req.seconds,
            req.steps,
            req.guidance_scale,
        )
        .map_err(ServeError::BadRequest)?;
        let chunks = req.chunks.max(1);
        let text_len = 3usize;
        let valid_rows = self.latent_t * self.latent_h * self.latent_w + self.audio_len + text_len;
        let (attn_exec, moe_exec) =
            self.build_fabric_executors(valid_rows, req.attention_precision)?;

        let prompt_seed = req.prompt.bytes().fold(1u64, |acc, b| acc.wrapping_mul(31).wrapping_add(b as u64));
        let text_embeds: Vec<f32> = self
            .maybe_m2cp_encode_text(&req.prompt, "t2v", width, height, req.fps, req.seconds, text_len)?
            .unwrap_or_else(|| {
                (0..(text_len * self.engine.geom.text_in_channels))
                    .map(|i| (((i as u64 + prompt_seed) % 97) as f32) * 0.01 - 0.5)
                    .collect()
            });
        let uncond_text = if (req.guidance_scale - 1.0).abs() > 1e-6 {
            Some(vec![0.0f32; text_len * self.engine.geom.text_in_channels])
        } else {
            None
        };

        let frame0_len = self.latent_h * self.latent_w * self.engine.geom.video_in_channels;
        let first_frame_f32 = if let Some(ff) = &req.first_frame_latents_f32 {
            if ff.len() != frame0_len {
                return Err(ServeError::BadRequest(format!(
                    "first_frame_latents_f32 len {} != {frame0_len}",
                    ff.len()
                )));
            }
            Some(ff.clone())
        } else if req.first_frame_path.is_some() {
            Some(vec![0.35f32; frame0_len])
        } else {
            None
        };

        let base_req = DenoiseRequest {
            seq_spec: SequenceBuildSpec {
                video_t: self.latent_t,
                video_h: self.latent_h,
                video_w: self.latent_w,
                audio_len: self.audio_len,
                text_len,
                fps: req.fps,
                sp_world_size: self.topology.rtx_count as usize,
                ref_standalone_audios: vec![],
                ref_images: vec![],
                ref_videos: vec![],
            },
            text_embeds_f32: text_embeds,
            ref_features_f32: vec![],
            steps: req.steps,
            video_shift: 7.0,
            audio_shift: 3.0,
            seed: req.seed,
            schedule: req.schedule,
            guidance_scale: req.guidance_scale,
            uncond_text_embeds_f32: uncond_text,
            attention_precision: req.attention_precision,
            first_frame_f32,
            video_edit: None,
            audio_edit: None,
            initial_noise_override: None,
        };

        let total_steps = req.steps * chunks;
        let (vid_latents, aud_latents, out_t, out_a) = if chunks == 1 {
            let res = self
                .engine
                .denoise(&base_req, attn_exec.as_ref(), moe_exec.as_ref(), |step, steps| {
                    if ctx.is_cancelled() {
                        return false;
                    }
                    ctx.report_step(step, steps);
                    if self.step_delay_ms > 0 {
                        std::thread::sleep(Duration::from_millis(self.step_delay_ms));
                    }
                    !ctx.is_cancelled()
                })
                .map_err(|e| match e {
                    DitError::Cancelled { step } => ServeError::Cancelled { step },
                    other => ServeError::Internal(other.to_string()),
                })?;
            ctx.report_step(req.steps, req.steps);
            (
                res.video_latents_f32,
                res.audio_latents_f32,
                self.latent_t,
                self.audio_len,
            )
        } else {
            let multi = self
                .engine
                .denoise_chunks(
                    &MultiChunkDenoiseRequest {
                        base_request: base_req,
                        num_chunks: chunks,
                        kv_cache_precision: req.attention_precision,
                    },
                    attn_exec.as_ref(),
                    moe_exec.as_ref(),
                    |c, _nc, step, steps| {
                        if ctx.is_cancelled() {
                            return false;
                        }
                        ctx.report_step(c * steps + step, total_steps);
                        if self.step_delay_ms > 0 {
                            std::thread::sleep(Duration::from_millis(self.step_delay_ms));
                        }
                        !ctx.is_cancelled()
                    },
                )
                .map_err(|e| match e {
                    DitError::Cancelled { step } => ServeError::Cancelled { step },
                    other => ServeError::Internal(other.to_string()),
                })?;
            ctx.report_step(total_steps, total_steps);
            (
                multi.video_latents_f32,
                multi.audio_latents_f32,
                self.latent_t * chunks,
                self.audio_len * chunks,
            )
        };

        if ctx.is_cancelled() {
            return Err(ServeError::Cancelled { step: total_steps });
        }

        let bytes = self.write_or_m2cp_decode_mp4(
            job_id,
            width,
            height,
            req.fps,
            &vid_latents,
            &aud_latents,
            output_mp4_path,
            out_t,
            out_a,
            None,
        )?;
        Ok(JobExecutionOutput {
            output_mp4_path: output_mp4_path.to_path_buf(),
            output_bytes: bytes,
            stream_edit_summary: None,
        })
    }

    fn execute_edit(
        &self,
        job_id: &str,
        req: &CreateVideoEditRequest,
        output_mp4_path: &Path,
        ctx: &JobProgressContext,
    ) -> Result<JobExecutionOutput, ServeError> {
        let (_, _, width, height) = validate_common_video_params(
            &req.prompt,
            &req.resolution,
            &req.aspect_ratio,
            req.fps,
            req.seconds,
            req.steps,
            req.guidance_scale,
        )
        .map_err(ServeError::BadRequest)?;

        if req.video_noise_mask.is_none() && req.audio_noise_mask.is_none() {
            return Err(ServeError::BadRequest(
                "POST /v1/videos/edits requires at least one of video_noise_mask or audio_noise_mask"
                    .into(),
            ));
        }
        if req.first_frame_path.is_some() && req.video_noise_mask.is_some() {
            return Err(ServeError::BadRequest(
                "cannot combine locked first_frame_path with video_noise_mask".into(),
            ));
        }

        let v_tokens = self.latent_t * self.latent_h * self.latent_w;
        let v_ch = self.engine.geom.video_in_channels;
        let a_tokens = self.audio_len;
        let a_ch = self.engine.geom.audio_in_channels;
        let has_tail = (req.fps - 25.0).abs() < 1e-6;

        let v_mask = match &req.video_noise_mask {
            Some(val) => Some(
                parse_video_noise_mask(val, self.latent_t, self.latent_h, self.latent_w, has_tail)
                    .map_err(ServeError::BadRequest)?,
            ),
            None => None,
        };
        let a_mask = match &req.audio_noise_mask {
            Some(val) => {
                Some(parse_audio_noise_mask(val, a_tokens).map_err(ServeError::BadRequest)?)
            }
            None => None,
        };

        let v_clean: Vec<f32> = match &req.source_video_latents_f32 {
            Some(src) => {
                if src.len() != v_tokens * v_ch {
                    return Err(ServeError::BadRequest(format!(
                        "source_video_latents_f32 len {} != {}",
                        src.len(),
                        v_tokens * v_ch
                    )));
                }
                src.clone()
            }
            None => (0..(v_tokens * v_ch))
                .map(|i| -0.4 + (i as f32) * 0.017)
                .collect(),
        };
        let a_clean: Vec<f32> = match &req.source_audio_latents_f32 {
            Some(src) => {
                if src.len() != a_tokens * a_ch {
                    return Err(ServeError::BadRequest(format!(
                        "source_audio_latents_f32 len {} != {}",
                        src.len(),
                        a_tokens * a_ch
                    )));
                }
                src.clone()
            }
            None => (0..(a_tokens * a_ch))
                .map(|i| 0.25 - (i as f32) * 0.013)
                .collect(),
        };

        let video_edit = match &v_mask {
            Some(m) => Some(
                StreamEditState::new(v_clean.clone(), m.clone(), v_tokens, v_ch)
                    .map_err(|e| ServeError::BadRequest(e.to_string()))?,
            ),
            None => None,
        };
        let audio_edit = match &a_mask {
            Some(m) => Some(
                StreamEditState::new(a_clean.clone(), m.clone(), a_tokens, a_ch)
                    .map_err(|e| ServeError::BadRequest(e.to_string()))?,
            ),
            None => None,
        };

        let text_len = 3usize;
        let valid_rows = v_tokens + a_tokens + text_len;
        let (attn_exec, moe_exec) =
            self.build_fabric_executors(valid_rows, req.attention_precision)?;
        let text_embeds = self
            .maybe_m2cp_encode_text(&req.prompt, "edit", width, height, req.fps, req.seconds, text_len)?
            .unwrap_or_else(|| vec![0.15f32; text_len * self.engine.geom.text_in_channels]);
        let uncond_text = if (req.guidance_scale - 1.0).abs() > 1e-6 {
            Some(vec![0.0f32; text_len * self.engine.geom.text_in_channels])
        } else {
            None
        };

        let denoise_req = DenoiseRequest {
            seq_spec: SequenceBuildSpec {
                video_t: self.latent_t,
                video_h: self.latent_h,
                video_w: self.latent_w,
                audio_len: a_tokens,
                text_len,
                fps: req.fps,
                sp_world_size: self.topology.rtx_count as usize,
                ref_standalone_audios: vec![],
                ref_images: vec![],
                ref_videos: vec![],
            },
            text_embeds_f32: text_embeds,
            ref_features_f32: vec![],
            steps: req.steps,
            video_shift: 7.0,
            audio_shift: 3.0,
            seed: req.seed,
            schedule: req.schedule,
            guidance_scale: req.guidance_scale,
            uncond_text_embeds_f32: uncond_text,
            attention_precision: req.attention_precision,
            first_frame_f32: None,
            video_edit,
            audio_edit,
            initial_noise_override: None,
        };

        let res = self
            .engine
            .denoise(&denoise_req, attn_exec.as_ref(), moe_exec.as_ref(), |step, steps| {
                if ctx.is_cancelled() {
                    return false;
                }
                ctx.report_step(step, steps);
                if self.step_delay_ms > 0 {
                    std::thread::sleep(Duration::from_millis(self.step_delay_ms));
                }
                !ctx.is_cancelled()
            })
            .map_err(|e| match e {
                DitError::Cancelled { step } => ServeError::Cancelled { step },
                other => ServeError::Internal(other.to_string()),
            })?;
        ctx.report_step(req.steps, req.steps);

        // Audit bit-for-bit preservation of every unmasked (r == 0.0) video and audio latent!
        let (mut vp, mut vg, mut vpart, mut v_exact) = (0usize, 0usize, 0usize, true);
        if let Some(m) = &v_mask {
            for (tok, &r) in m.iter().enumerate() {
                if r == 0.0 {
                    vp += 1;
                    let base = tok * v_ch;
                    for c in 0..v_ch {
                        if res.video_latents_f32[base + c].to_bits() != v_clean[base + c].to_bits()
                        {
                            v_exact = false;
                        }
                    }
                } else if r == 1.0 {
                    vg += 1;
                } else {
                    vpart += 1;
                }
            }
        }
        let (mut ap, mut ag, mut apart, mut a_exact) = (0usize, 0usize, 0usize, true);
        if let Some(m) = &a_mask {
            for (tok, &r) in m.iter().enumerate() {
                if r == 0.0 {
                    ap += 1;
                    let base = tok * a_ch;
                    for c in 0..a_ch {
                        if res.audio_latents_f32[base + c].to_bits() != a_clean[base + c].to_bits()
                        {
                            a_exact = false;
                        }
                    }
                } else if r == 1.0 {
                    ag += 1;
                } else {
                    apart += 1;
                }
            }
        }

        let summary = StreamEditResultSummary {
            video_preserved_tokens: vp,
            video_generated_tokens: vg,
            video_partial_tokens: vpart,
            audio_preserved_tokens: ap,
            audio_generated_tokens: ag,
            audio_partial_tokens: apart,
            unmasked_video_bitwise_exact: v_exact,
            unmasked_audio_bitwise_exact: a_exact,
        };

        let vm_str = req.video_noise_mask.as_ref().map(|v| v.to_string());
        let am_str = req.audio_noise_mask.as_ref().map(|v| v.to_string());
        let bytes = self.write_or_m2cp_decode_mp4(
            job_id,
            width,
            height,
            req.fps,
            &res.video_latents_f32,
            &res.audio_latents_f32,
            output_mp4_path,
            self.latent_t,
            a_tokens,
            Some((req, vm_str, am_str)),
        )?;

        Ok(JobExecutionOutput {
            output_mp4_path: output_mp4_path.to_path_buf(),
            output_bytes: bytes,
            stream_edit_summary: Some(summary),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transpose_video_latents_thwc_to_cthw_exact_layout() {
        let (t, h, w, c) = (2usize, 3usize, 4usize, 48usize);
        let spatial = t * h * w;
        let mut thwc = vec![0.0f32; spatial * c];
        for ti in 0..t {
            for hi in 0..h {
                for wi in 0..w {
                    let tok = (ti * h + hi) * w + wi;
                    for ch in 0..c {
                        thwc[tok * c + ch] = (ti * 10000 + hi * 1000 + wi * 100 + ch) as f32;
                    }
                }
            }
        }
        let cthw = transpose_video_latents_thwc_to_cthw(&thwc, t, h, w, c).unwrap();
        assert_eq!(cthw.len(), thwc.len());
        for ch in 0..c {
            for ti in 0..t {
                for hi in 0..h {
                    for wi in 0..w {
                        let cthw_idx = ((ch * t + ti) * h + hi) * w + wi;
                        let want = (ti * 10000 + hi * 1000 + wi * 100 + ch) as f32;
                        assert_eq!(cthw[cthw_idx], want);
                    }
                }
            }
        }
        assert!(transpose_video_latents_thwc_to_cthw(&thwc[..10], t, h, w, c).is_err());
    }
}
