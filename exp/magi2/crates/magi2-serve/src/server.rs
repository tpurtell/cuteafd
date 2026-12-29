//! Async Axum HTTP server (`POST /v1/videos`, `POST /v1/videos/edits`, `GET /v1/videos`,
//! `GET /v1/videos/{id}`, `GET /v1/videos/{id}/content`, `DELETE /v1/videos/{id}`, `GET /healthz`)
//! with bounded job queue, live step progress & ETA, clean cancellation, and async MP4 streaming.

use crate::backend::{JobProgressContext, ServeBackend, ServeError};
use crate::multipart::parse_multipart_form;
use crate::protocol::{
    validate_common_video_params, ApiErrorBody, CreateVideoEditRequest, CreateVideoRequest,
    HealthResponse, VideoDeleteResponse, VideoJobResponse, VideoJobStatus, VideoListResponse,
    DEFAULT_MODEL_NAME,
};
use axum::body::Body;
use axum::extract::{Path as AxumPath, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use bytes::Bytes;
use magi2_core::quant_attn::AttentionPrecision;
use magi2_dit::ode::DenoiseScheduleKind;
use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc;
use tokio_util::io::ReaderStream;
use uuid::Uuid;

#[derive(Debug, Clone)]
pub struct ServeConfig {
    pub storage_dir: PathBuf,
    pub max_queued_jobs: usize,
    pub default_attention_precision: AttentionPrecision,
}

impl Default for ServeConfig {
    fn default() -> Self {
        Self {
            storage_dir: std::env::temp_dir().join("magi2-serve-storage"),
            max_queued_jobs: 16,
            default_attention_precision: AttentionPrecision::Bf16,
        }
    }
}

enum JobPayload {
    Generate(CreateVideoRequest),
    Edit(CreateVideoEditRequest),
}

struct JobEntry {
    response: VideoJobResponse,
    output_mp4_path: PathBuf,
    upload_dir: Option<PathBuf>,
    cancel: Arc<AtomicBool>,
    started_instant: Option<Instant>,
}

struct QueuedTask {
    job_id: String,
    payload: JobPayload,
}

pub struct AppState {
    pub config: ServeConfig,
    pub backend: Arc<dyn ServeBackend>,
    jobs: RwLock<BTreeMap<String, JobEntry>>,
    queue_tx: mpsc::Sender<QueuedTask>,
}

fn unix_now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

impl AppState {
    /// Creates `AppState` and spawns the background job worker consuming the bounded queue.
    pub fn new(config: ServeConfig, backend: Arc<dyn ServeBackend>) -> Arc<Self> {
        let _ = std::fs::create_dir_all(&config.storage_dir);
        let capacity = config.max_queued_jobs.max(1);
        let (tx, mut rx) = mpsc::channel::<QueuedTask>(capacity);
        let state = Arc::new(Self {
            config,
            backend,
            jobs: RwLock::new(BTreeMap::new()),
            queue_tx: tx,
        });

        let worker_state = Arc::clone(&state);
        tokio::spawn(async move {
            while let Some(task) = rx.recv().await {
                run_queued_task(Arc::clone(&worker_state), task).await;
            }
        });
        state
    }

    pub fn queued_or_running_count(&self) -> usize {
        self.jobs
            .read()
            .unwrap()
            .values()
            .filter(|j| matches!(j.response.status, VideoJobStatus::Queued | VideoJobStatus::InProgress))
            .count()
    }
}

async fn run_queued_task(state: Arc<AppState>, task: QueuedTask) {
    let job_id = task.job_id;
    let (cancel, output_path, upload_dir) = {
        let mut guard = state.jobs.write().unwrap();
        let Some(entry) = guard.get_mut(&job_id) else {
            return;
        };
        if entry.cancel.load(Ordering::SeqCst) || entry.response.status == VideoJobStatus::Cancelled
        {
            entry.response.status = VideoJobStatus::Cancelled;
            entry.response.completed_at = Some(unix_now_secs());
            entry.response.eta_seconds = Some(0.0);
            if let Some(ud) = &entry.upload_dir {
                let _ = std::fs::remove_dir_all(ud);
            }
            return;
        }
        entry.response.status = VideoJobStatus::InProgress;
        entry.response.started_at = Some(unix_now_secs());
        entry.started_instant = Some(Instant::now());
        (
            Arc::clone(&entry.cancel),
            entry.output_mp4_path.clone(),
            entry.upload_dir.clone(),
        )
    };

    let progress_state = Arc::clone(&state);
    let progress_id = job_id.clone();
    let ctx = JobProgressContext::new(cancel, move |curr, total| {
        let mut guard = progress_state.jobs.write().unwrap();
        if let Some(entry) = guard.get_mut(&progress_id) {
            entry.response.current_step = curr;
            entry.response.total_steps = total;
            entry.response.progress = if total == 0 {
                100
            } else {
                ((curr.min(total) * 100) / total) as u8
            };
            if let Some(t0) = entry.started_instant {
                let elapsed = t0.elapsed().as_secs_f64();
                if curr > 0 && curr < total {
                    let rate = elapsed / (curr as f64);
                    entry.response.eta_seconds = Some(rate * ((total - curr) as f64));
                } else if curr >= total {
                    entry.response.eta_seconds = Some(0.0);
                }
            }
        }
    });

    let backend = Arc::clone(&state.backend);
    let jid_for_run = job_id.clone();
    let result = tokio::task::spawn_blocking(move || match task.payload {
        JobPayload::Generate(req) => backend.execute_generate(&jid_for_run, &req, &output_path, &ctx),
        JobPayload::Edit(req) => backend.execute_edit(&jid_for_run, &req, &output_path, &ctx),
    })
    .await;

    let mut guard = state.jobs.write().unwrap();
    if let Some(entry) = guard.get_mut(&job_id) {
        entry.response.completed_at = Some(unix_now_secs());
        entry.response.eta_seconds = Some(0.0);
        match result {
            Ok(Ok(out)) => {
                if entry.cancel.load(Ordering::SeqCst) {
                    entry.response.status = VideoJobStatus::Cancelled;
                    let _ = std::fs::remove_file(&out.output_mp4_path);
                } else {
                    entry.response.status = VideoJobStatus::Completed;
                    entry.response.progress = 100;
                    entry.response.current_step = entry.response.total_steps;
                    entry.response.output_bytes = Some(out.output_bytes);
                    entry.response.stream_edit_summary = out.stream_edit_summary;
                }
            }
            Ok(Err(ServeError::Cancelled { .. })) => {
                entry.response.status = VideoJobStatus::Cancelled;
                let _ = std::fs::remove_file(&entry.output_mp4_path);
            }
            Ok(Err(err)) => {
                entry.response.status = VideoJobStatus::Failed;
                entry.response.error = Some(err.to_string());
                let _ = std::fs::remove_file(&entry.output_mp4_path);
            }
            Err(join_err) => {
                entry.response.status = VideoJobStatus::Failed;
                entry.response.error = Some(format!("worker task panicked: {join_err}"));
                let _ = std::fs::remove_file(&entry.output_mp4_path);
            }
        }
    }
    if let Some(ud) = upload_dir {
        let _ = std::fs::remove_dir_all(ud);
    }
}

fn api_error(status: StatusCode, code: &str, msg: impl Into<String>) -> Response {
    (
        status,
        Json(ApiErrorBody {
            error: msg.into(),
            code: code.into(),
        }),
    )
        .into_response()
}

pub fn build_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/healthz", get(handle_healthz))
        .route("/v1/videos", post(handle_create_video).get(handle_list_videos))
        .route("/v1/videos/edits", post(handle_create_video_edit))
        .route("/v1/videos/:id", get(handle_get_video).delete(handle_delete_video))
        .route("/v1/videos/:id/content", get(handle_get_video_content))
        .with_state(state)
}

async fn handle_healthz(State(state): State<Arc<AppState>>) -> Json<HealthResponse> {
    let (ready, detail) = match state.backend.check_ready() {
        Ok(()) => (true, None),
        Err(e) => (false, Some(e.to_string())),
    };
    Json(HealthResponse {
        status: if ready { "ok".into() } else { "unavailable".into() },
        backend: state.backend.backend_name().into(),
        ready,
        detail,
        topology: state.backend.topology_label(),
        transport_mode: state.backend.transport_label(),
        ledger_other_bytes_zero: state.backend.ledger_other_bytes_zero(),
        default_attention_precision: state.config.default_attention_precision,
        queued_jobs: state.queued_or_running_count(),
        max_queued_jobs: state.config.max_queued_jobs,
    })
}

fn parse_create_video_payload(
    headers: &HeaderMap,
    body: &Bytes,
    upload_dir: &PathBuf,
) -> Result<(CreateVideoRequest, bool), String> {
    let ct = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("application/json");
    if ct.to_ascii_lowercase().starts_with("multipart/form-data") {
        let mp = parse_multipart_form(ct, body)?;
        let prompt = mp
            .fields
            .get("prompt")
            .cloned()
            .ok_or_else(|| "missing multipart field \"prompt\"".to_string())?;
        let mut req = CreateVideoRequest {
            prompt,
            model: mp.fields.get("model").cloned(),
            resolution: mp
                .fields
                .get("resolution")
                .cloned()
                .unwrap_or_else(|| "540p".into()),
            aspect_ratio: mp
                .fields
                .get("aspect_ratio")
                .cloned()
                .unwrap_or_else(|| "16:9".into()),
            fps: mp
                .fields
                .get("fps")
                .map(|s| s.parse::<f64>().map_err(|_| format!("invalid fps {s:?}")))
                .transpose()?
                .unwrap_or(25.0),
            seconds: mp
                .fields
                .get("seconds")
                .map(|s| s.parse::<f64>().map_err(|_| format!("invalid seconds {s:?}")))
                .transpose()?
                .unwrap_or(4.0),
            steps: mp
                .fields
                .get("steps")
                .or_else(|| mp.fields.get("num_inference_steps"))
                .map(|s| s.parse::<usize>().map_err(|_| format!("invalid steps {s:?}")))
                .transpose()?
                .unwrap_or(16),
            seed: mp
                .fields
                .get("seed")
                .map(|s| s.parse::<u64>().map_err(|_| format!("invalid seed {s:?}")))
                .transpose()?
                .unwrap_or(42),
            guidance_scale: mp
                .fields
                .get("guidance_scale")
                .map(|s| {
                    s.parse::<f32>()
                        .map_err(|_| format!("invalid guidance_scale {s:?}"))
                })
                .transpose()?
                .unwrap_or(1.0),
            schedule: mp
                .fields
                .get("schedule")
                .map(|s| DenoiseScheduleKind::parse_str(s).map_err(|e| e.to_string()))
                .transpose()?
                .unwrap_or(DenoiseScheduleKind::FlowEuler),
            attention_precision: mp
                .fields
                .get("attention_precision")
                .map(|s| AttentionPrecision::parse_str(s).map_err(|e| e.to_string()))
                .transpose()?
                .unwrap_or(AttentionPrecision::Bf16),
            first_frame_path: mp.fields.get("first_frame_path").cloned(),
            first_frame_latents_f32: None,
            chunks: mp
                .fields
                .get("chunks")
                .map(|s| s.parse::<usize>().map_err(|_| format!("invalid chunks {s:?}")))
                .transpose()?
                .unwrap_or(1),
        };
        let mut created_uploads = false;
        if let Some(part) = mp
            .files
            .get("input_reference")
            .or_else(|| mp.files.get("first_frame"))
        {
            std::fs::create_dir_all(upload_dir)
                .map_err(|e| format!("failed to create upload dir: {e}"))?;
            let fname = part
                .filename
                .as_deref()
                .unwrap_or("first_frame.bin")
                .replace(['/', '\\'], "_");
            let dest = upload_dir.join(fname);
            std::fs::write(&dest, &part.data)
                .map_err(|e| format!("failed to write uploaded reference: {e}"))?;
            req.first_frame_path = Some(dest.display().to_string());
            created_uploads = true;
        }
        Ok((req, created_uploads))
    } else {
        let req: CreateVideoRequest = serde_json::from_slice(body)
            .map_err(|e| format!("invalid JSON request body: {e}"))?;
        Ok((req, false))
    }
}

fn parse_create_edit_payload(
    headers: &HeaderMap,
    body: &Bytes,
    upload_dir: &PathBuf,
) -> Result<(CreateVideoEditRequest, bool), String> {
    let ct = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("application/json");
    if ct.to_ascii_lowercase().starts_with("multipart/form-data") {
        let mp = parse_multipart_form(ct, body)?;
        let prompt = mp
            .fields
            .get("prompt")
            .cloned()
            .ok_or_else(|| "missing multipart field \"prompt\"".to_string())?;
        let mut req = CreateVideoEditRequest {
            prompt,
            model: mp.fields.get("model").cloned(),
            resolution: mp
                .fields
                .get("resolution")
                .cloned()
                .unwrap_or_else(|| "540p".into()),
            aspect_ratio: mp
                .fields
                .get("aspect_ratio")
                .cloned()
                .unwrap_or_else(|| "16:9".into()),
            fps: mp
                .fields
                .get("fps")
                .map(|s| s.parse::<f64>().map_err(|_| format!("invalid fps {s:?}")))
                .transpose()?
                .unwrap_or(25.0),
            seconds: mp
                .fields
                .get("seconds")
                .map(|s| s.parse::<f64>().map_err(|_| format!("invalid seconds {s:?}")))
                .transpose()?
                .unwrap_or(4.0),
            steps: mp
                .fields
                .get("steps")
                .or_else(|| mp.fields.get("num_inference_steps"))
                .map(|s| s.parse::<usize>().map_err(|_| format!("invalid steps {s:?}")))
                .transpose()?
                .unwrap_or(16),
            seed: mp
                .fields
                .get("seed")
                .map(|s| s.parse::<u64>().map_err(|_| format!("invalid seed {s:?}")))
                .transpose()?
                .unwrap_or(42),
            guidance_scale: mp
                .fields
                .get("guidance_scale")
                .map(|s| {
                    s.parse::<f32>()
                        .map_err(|_| format!("invalid guidance_scale {s:?}"))
                })
                .transpose()?
                .unwrap_or(1.0),
            schedule: mp
                .fields
                .get("schedule")
                .map(|s| DenoiseScheduleKind::parse_str(s).map_err(|e| e.to_string()))
                .transpose()?
                .unwrap_or(DenoiseScheduleKind::FlowEuler),
            attention_precision: mp
                .fields
                .get("attention_precision")
                .map(|s| AttentionPrecision::parse_str(s).map_err(|e| e.to_string()))
                .transpose()?
                .unwrap_or(AttentionPrecision::Bf16),
            source_video_path: mp.fields.get("source_video_path").cloned(),
            source_audio_path: mp.fields.get("source_audio_path").cloned(),
            source_video_latents_f32: None,
            source_audio_latents_f32: None,
            video_noise_mask: mp
                .fields
                .get("video_noise_mask")
                .map(|s| serde_json::from_str(s).map_err(|e| format!("invalid video_noise_mask JSON: {e}")))
                .transpose()?,
            audio_noise_mask: mp
                .fields
                .get("audio_noise_mask")
                .map(|s| serde_json::from_str(s).map_err(|e| format!("invalid audio_noise_mask JSON: {e}")))
                .transpose()?,
            edit_feather_px: mp
                .fields
                .get("edit_feather_px")
                .map(|s| s.parse::<u32>().map_err(|_| format!("invalid edit_feather_px {s:?}")))
                .transpose()?
                .unwrap_or(0),
            edit_region: mp
                .fields
                .get("edit_region")
                .map(|s| serde_json::from_str(s).map_err(|e| format!("invalid edit_region JSON: {e}")))
                .transpose()?,
            first_frame_path: mp.fields.get("first_frame_path").cloned(),
        };
        let mut created_uploads = false;
        for (key, target) in [
            ("source_video", &mut req.source_video_path),
            ("source_audio", &mut req.source_audio_path),
        ] {
            if let Some(part) = mp.files.get(key) {
                std::fs::create_dir_all(upload_dir)
                    .map_err(|e| format!("failed to create upload dir: {e}"))?;
                let fname = part
                    .filename
                    .as_deref()
                    .unwrap_or(key)
                    .replace(['/', '\\'], "_");
                let dest = upload_dir.join(fname);
                std::fs::write(&dest, &part.data)
                    .map_err(|e| format!("failed to write uploaded {key}: {e}"))?;
                *target = Some(dest.display().to_string());
                created_uploads = true;
            }
        }
        Ok((req, created_uploads))
    } else {
        let req: CreateVideoEditRequest = serde_json::from_slice(body)
            .map_err(|e| format!("invalid JSON request body: {e}"))?;
        Ok((req, false))
    }
}

async fn handle_create_video(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    // Fail closed immediately if backend prerequisites (GPU / M2CP / weights) are absent!
    if let Err(e) = state.backend.check_ready() {
        return api_error(StatusCode::SERVICE_UNAVAILABLE, "backend_unavailable", e.to_string());
    }
    let job_id = format!("video_gen_{}", Uuid::new_v4().simple());
    let upload_dir = state.config.storage_dir.join("uploads").join(&job_id);
    let (req, has_uploads) = match parse_create_video_payload(&headers, &body, &upload_dir) {
        Ok(v) => v,
        Err(msg) => return api_error(StatusCode::BAD_REQUEST, "invalid_request", msg),
    };
    let (_, _, width, height) = match validate_common_video_params(
        &req.prompt,
        &req.resolution,
        &req.aspect_ratio,
        req.fps,
        req.seconds,
        req.steps,
        req.guidance_scale,
    ) {
        Ok(v) => v,
        Err(msg) => {
            if has_uploads {
                let _ = std::fs::remove_dir_all(&upload_dir);
            }
            return api_error(StatusCode::BAD_REQUEST, "invalid_request", msg);
        }
    };
    if req.chunks == 0 || req.chunks > 16 {
        if has_uploads {
            let _ = std::fs::remove_dir_all(&upload_dir);
        }
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request",
            "chunks must be in 1..=16",
        );
    }

    let output_mp4_path = state.config.storage_dir.join(format!("{job_id}.mp4"));
    let total_steps = req.steps * req.chunks;
    let resp = VideoJobResponse {
        id: job_id.clone(),
        object: "video".into(),
        kind: "generate".into(),
        status: VideoJobStatus::Queued,
        model: req
            .model
            .clone()
            .unwrap_or_else(|| DEFAULT_MODEL_NAME.to_string()),
        prompt: req.prompt.clone(),
        resolution: req.resolution.clone(),
        size: format!("{width}x{height}"),
        fps: req.fps,
        seconds: req.seconds,
        steps: req.steps,
        seed: req.seed,
        guidance_scale: req.guidance_scale,
        schedule: req.schedule,
        attention_precision: req.attention_precision,
        progress: 0,
        current_step: 0,
        total_steps,
        eta_seconds: None,
        created_at: unix_now_secs(),
        started_at: None,
        completed_at: None,
        media_type: "video/mp4".into(),
        output_bytes: None,
        stream_edit_summary: None,
        error: None,
    };

    // Bounded queue admission check (`try_send` -> 429 Too Many Requests when saturated!)
    {
        let mut guard = state.jobs.write().unwrap();
        let active = guard
            .values()
            .filter(|j| {
                matches!(
                    j.response.status,
                    VideoJobStatus::Queued | VideoJobStatus::InProgress
                )
            })
            .count();
        if active >= state.config.max_queued_jobs {
            if has_uploads {
                let _ = std::fs::remove_dir_all(&upload_dir);
            }
            return api_error(
                StatusCode::TOO_MANY_REQUESTS,
                "queue_full",
                format!(
                    "job queue capacity ({}) reached; retry later",
                    state.config.max_queued_jobs
                ),
            );
        }
        guard.insert(
            job_id.clone(),
            JobEntry {
                response: resp.clone(),
                output_mp4_path,
                upload_dir: has_uploads.then_some(upload_dir.clone()),
                cancel: Arc::new(AtomicBool::new(false)),
                started_instant: None,
            },
        );
    }

    if state
        .queue_tx
        .try_send(QueuedTask {
            job_id: job_id.clone(),
            payload: JobPayload::Generate(req),
        })
        .is_err()
    {
        state.jobs.write().unwrap().remove(&job_id);
        if has_uploads {
            let _ = std::fs::remove_dir_all(&upload_dir);
        }
        return api_error(
            StatusCode::TOO_MANY_REQUESTS,
            "queue_full",
            "job queue saturated; retry later",
        );
    }

    (StatusCode::ACCEPTED, Json(resp)).into_response()
}

async fn handle_create_video_edit(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    // Fail closed immediately if backend prerequisites are absent!
    if let Err(e) = state.backend.check_ready() {
        return api_error(StatusCode::SERVICE_UNAVAILABLE, "backend_unavailable", e.to_string());
    }
    let job_id = format!("video_edit_{}", Uuid::new_v4().simple());
    let upload_dir = state.config.storage_dir.join("uploads").join(&job_id);
    let (req, has_uploads) = match parse_create_edit_payload(&headers, &body, &upload_dir) {
        Ok(v) => v,
        Err(msg) => return api_error(StatusCode::BAD_REQUEST, "invalid_request", msg),
    };
    let (_, _, width, height) = match validate_common_video_params(
        &req.prompt,
        &req.resolution,
        &req.aspect_ratio,
        req.fps,
        req.seconds,
        req.steps,
        req.guidance_scale,
    ) {
        Ok(v) => v,
        Err(msg) => {
            if has_uploads {
                let _ = std::fs::remove_dir_all(&upload_dir);
            }
            return api_error(StatusCode::BAD_REQUEST, "invalid_request", msg);
        }
    };
    if req.video_noise_mask.is_none() && req.audio_noise_mask.is_none() {
        if has_uploads {
            let _ = std::fs::remove_dir_all(&upload_dir);
        }
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_mask",
            "POST /v1/videos/edits requires video_noise_mask or audio_noise_mask",
        );
    }
    if req.first_frame_path.is_some() && req.video_noise_mask.is_some() {
        if has_uploads {
            let _ = std::fs::remove_dir_all(&upload_dir);
        }
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_edit_combination",
            "cannot combine locked first_frame_path with video_noise_mask",
        );
    }
    // Pre-validate scalar/array mask syntax for fast HTTP 400 rejection (booleans/NaN/out-of-range)!
    if let Some(vm) = &req.video_noise_mask {
        if let Err(msg) = validate_mask_value_recursive(vm, "video_noise_mask") {
            if has_uploads {
                let _ = std::fs::remove_dir_all(&upload_dir);
            }
            return api_error(StatusCode::BAD_REQUEST, "invalid_mask", msg);
        }
    }
    if let Some(am) = &req.audio_noise_mask {
        if let Err(msg) = validate_mask_value_recursive(am, "audio_noise_mask") {
            if has_uploads {
                let _ = std::fs::remove_dir_all(&upload_dir);
            }
            return api_error(StatusCode::BAD_REQUEST, "invalid_mask", msg);
        }
    }

    let output_mp4_path = state.config.storage_dir.join(format!("{job_id}.mp4"));
    let resp = VideoJobResponse {
        id: job_id.clone(),
        object: "video".into(),
        kind: "edit".into(),
        status: VideoJobStatus::Queued,
        model: req
            .model
            .clone()
            .unwrap_or_else(|| DEFAULT_MODEL_NAME.to_string()),
        prompt: req.prompt.clone(),
        resolution: req.resolution.clone(),
        size: format!("{width}x{height}"),
        fps: req.fps,
        seconds: req.seconds,
        steps: req.steps,
        seed: req.seed,
        guidance_scale: req.guidance_scale,
        schedule: req.schedule,
        attention_precision: req.attention_precision,
        progress: 0,
        current_step: 0,
        total_steps: req.steps,
        eta_seconds: None,
        created_at: unix_now_secs(),
        started_at: None,
        completed_at: None,
        media_type: "video/mp4".into(),
        output_bytes: None,
        stream_edit_summary: None,
        error: None,
    };

    {
        let mut guard = state.jobs.write().unwrap();
        let active = guard
            .values()
            .filter(|j| {
                matches!(
                    j.response.status,
                    VideoJobStatus::Queued | VideoJobStatus::InProgress
                )
            })
            .count();
        if active >= state.config.max_queued_jobs {
            if has_uploads {
                let _ = std::fs::remove_dir_all(&upload_dir);
            }
            return api_error(
                StatusCode::TOO_MANY_REQUESTS,
                "queue_full",
                format!(
                    "job queue capacity ({}) reached; retry later",
                    state.config.max_queued_jobs
                ),
            );
        }
        guard.insert(
            job_id.clone(),
            JobEntry {
                response: resp.clone(),
                output_mp4_path,
                upload_dir: has_uploads.then_some(upload_dir.clone()),
                cancel: Arc::new(AtomicBool::new(false)),
                started_instant: None,
            },
        );
    }

    if state
        .queue_tx
        .try_send(QueuedTask {
            job_id: job_id.clone(),
            payload: JobPayload::Edit(req),
        })
        .is_err()
    {
        state.jobs.write().unwrap().remove(&job_id);
        if has_uploads {
            let _ = std::fs::remove_dir_all(&upload_dir);
        }
        return api_error(
            StatusCode::TOO_MANY_REQUESTS,
            "queue_full",
            "job queue saturated; retry later",
        );
    }

    (StatusCode::ACCEPTED, Json(resp)).into_response()
}

fn validate_mask_value_recursive(val: &serde_json::Value, name: &str) -> Result<(), String> {
    match val {
        serde_json::Value::Bool(_) => Err(format!("{name}: boolean values are forbidden in mask")),
        serde_json::Value::Number(n) => {
            let f = n
                .as_f64()
                .ok_or_else(|| format!("{name}: non-finite mask value"))?;
            if !f.is_finite() || !(0.0..=1.0).contains(&f) {
                return Err(format!("{name}: mask value {f} outside [0.0, 1.0]"));
            }
            Ok(())
        }
        serde_json::Value::Array(arr) => {
            if arr.is_empty() {
                return Err(format!("{name}: mask array must not be empty"));
            }
            for item in arr {
                validate_mask_value_recursive(item, name)?;
            }
            Ok(())
        }
        serde_json::Value::Object(obj) => {
            let noise = obj
                .get("noise")
                .ok_or_else(|| format!("{name}: object mask requires \"noise\" key"))?;
            validate_mask_value_recursive(noise, name)?;
            if let Some(alpha) = obj.get("alpha") {
                validate_mask_value_recursive(alpha, "alpha")?;
            }
            Ok(())
        }
        _ => Err(format!("{name}: invalid mask JSON type")),
    }
}

async fn handle_list_videos(State(state): State<Arc<AppState>>) -> Json<VideoListResponse> {
    let data: Vec<VideoJobResponse> = state
        .jobs
        .read()
        .unwrap()
        .values()
        .map(|e| e.response.clone())
        .collect();
    Json(VideoListResponse {
        object: "list".into(),
        data,
    })
}

async fn handle_get_video(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    let guard = state.jobs.read().unwrap();
    match guard.get(&id) {
        Some(entry) => (StatusCode::OK, Json(entry.response.clone())).into_response(),
        None => api_error(StatusCode::NOT_FOUND, "not_found", format!("job {id} not found")),
    }
}

async fn handle_get_video_content(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    let (status, path) = {
        let guard = state.jobs.read().unwrap();
        let Some(entry) = guard.get(&id) else {
            return api_error(StatusCode::NOT_FOUND, "not_found", format!("job {id} not found"));
        };
        (entry.response.status, entry.output_mp4_path.clone())
    };
    match status {
        VideoJobStatus::Queued | VideoJobStatus::InProgress => {
            return api_error(
                StatusCode::CONFLICT,
                "not_ready",
                format!("job {id} is still {status:?}"),
            );
        }
        VideoJobStatus::Failed | VideoJobStatus::Cancelled => {
            return api_error(
                StatusCode::GONE,
                "job_terminated",
                format!("job {id} ended with status {status:?}"),
            );
        }
        VideoJobStatus::Completed => {}
    }

    let file = match tokio::fs::File::open(&path).await {
        Ok(f) => f,
        Err(e) => {
            return api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "missing_content",
                format!("failed to open MP4 output: {e}"),
            );
        }
    };
    let len = match file.metadata().await {
        Ok(m) => m.len(),
        Err(e) => {
            return api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "missing_content",
                format!("failed to stat MP4 output: {e}"),
            );
        }
    };

    let stream = ReaderStream::new(file);
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "video/mp4")
        .header(header::CONTENT_LENGTH, len.to_string())
        .header(header::ACCEPT_RANGES, "bytes")
        .body(Body::from_stream(stream))
        .unwrap()
}

async fn handle_delete_video(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    let mut guard = state.jobs.write().unwrap();
    let Some(entry) = guard.get_mut(&id) else {
        return api_error(StatusCode::NOT_FOUND, "not_found", format!("job {id} not found"));
    };
    let was_active = matches!(
        entry.response.status,
        VideoJobStatus::Queued | VideoJobStatus::InProgress
    );
    entry.cancel.store(true, Ordering::SeqCst);
    if entry.response.status == VideoJobStatus::Queued {
        entry.response.status = VideoJobStatus::Cancelled;
        entry.response.completed_at = Some(unix_now_secs());
        entry.response.eta_seconds = Some(0.0);
    }
    let _ = std::fs::remove_file(&entry.output_mp4_path);
    if let Some(ud) = &entry.upload_dir {
        let _ = std::fs::remove_dir_all(ud);
    }
    (
        StatusCode::OK,
        Json(VideoDeleteResponse {
            id,
            object: "video.deleted".into(),
            deleted: true,
            cancelled: was_active,
        }),
    )
        .into_response()
}

/// Binds a TCP listener and runs the async Axum HTTP server until shutdown.
pub async fn serve_tcp(
    bind: SocketAddr,
    config: ServeConfig,
    backend: Arc<dyn ServeBackend>,
) -> anyhow::Result<()> {
    let state = AppState::new(config, backend);
    let router = build_router(state);
    let listener = tokio::net::TcpListener::bind(bind).await?;
    tracing::info!(addr = %listener.local_addr()?, "magi2-serve HTTP server listening");
    axum::serve(listener, router).await?;
    Ok(())
}
