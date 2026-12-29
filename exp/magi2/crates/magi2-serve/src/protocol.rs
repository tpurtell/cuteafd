//! OpenAI / `vllm-omni` compatible HTTP request & response contracts for `/v1/videos` and
//! native masked `StreamEdit` (`/v1/videos/edits`), plus strict mask parsers and validators.

use magi2_core::memory_ledger::{AspectRatio, ResolutionPreset};
use magi2_core::quant_attn::AttentionPrecision;
use magi2_dit::ode::{pool_video_mask_causal_amax, DenoiseScheduleKind};
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const DEFAULT_MODEL_NAME: &str = "RBA-MAGI-2-NVFP4";
pub const MAX_PROMPT_CHARS: usize = 32_768;

fn default_resolution() -> String {
    "540p".into()
}
fn default_aspect() -> String {
    "16:9".into()
}
fn default_fps() -> f64 {
    25.0
}
fn default_seconds() -> f64 {
    4.0
}
fn default_steps() -> usize {
    16
}
fn default_seed() -> u64 {
    42
}
fn default_guidance() -> f32 {
    1.0
}
fn default_chunks() -> usize {
    1
}

/// Request payload for `POST /v1/videos` (T2V & I2V audio-video generation).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CreateVideoRequest {
    pub prompt: String,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default = "default_resolution")]
    pub resolution: String,
    #[serde(default = "default_aspect")]
    pub aspect_ratio: String,
    #[serde(default = "default_fps")]
    pub fps: f64,
    #[serde(default = "default_seconds")]
    pub seconds: f64,
    #[serde(default = "default_steps")]
    pub steps: usize,
    #[serde(default = "default_seed")]
    pub seed: u64,
    #[serde(default = "default_guidance")]
    pub guidance_scale: f32,
    #[serde(default)]
    pub schedule: DenoiseScheduleKind,
    #[serde(default)]
    pub attention_precision: AttentionPrecision,
    /// Optional image-to-video first-frame file path (or uploaded via multipart `input_reference`).
    #[serde(default)]
    pub first_frame_path: Option<String>,
    /// Optional inline first-frame latent vector for programmatic I2V conditioning.
    #[serde(default)]
    pub first_frame_latents_f32: Option<Vec<f32>>,
    /// Number of autoregressive chunks (default 1; `> 1` enables prior-chunk KV cache conditioning).
    #[serde(default = "default_chunks")]
    pub chunks: usize,
}

/// Request payload for `POST /v1/videos/edits` (native masked `StreamEdit`, zero extra checkpoint!).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CreateVideoEditRequest {
    pub prompt: String,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default = "default_resolution")]
    pub resolution: String,
    #[serde(default = "default_aspect")]
    pub aspect_ratio: String,
    #[serde(default = "default_fps")]
    pub fps: f64,
    #[serde(default = "default_seconds")]
    pub seconds: f64,
    #[serde(default = "default_steps")]
    pub steps: usize,
    #[serde(default = "default_seed")]
    pub seed: u64,
    #[serde(default = "default_guidance")]
    pub guidance_scale: f32,
    #[serde(default)]
    pub schedule: DenoiseScheduleKind,
    #[serde(default)]
    pub attention_precision: AttentionPrecision,
    #[serde(default)]
    pub source_video_path: Option<String>,
    #[serde(default)]
    pub source_audio_path: Option<String>,
    /// Optional inline clean source video latents `[T*H*W*C_v]` FP32 for latent-level StreamEdit.
    #[serde(default)]
    pub source_video_latents_f32: Option<Vec<f32>>,
    /// Optional inline clean source audio latents `[A*C_a]` FP32 for latent-level StreamEdit.
    #[serde(default)]
    pub source_audio_latents_f32: Option<Vec<f32>>,
    /// Video noise mask (`r in [0, 1]`): scalar, flat `[T*H*W]`, `[T,H,W]`, `[H,W]`, `[F,H,W]`,
    /// or `{"noise": ..., "alpha": ...}`.
    #[serde(default)]
    pub video_noise_mask: Option<Value>,
    /// Audio noise mask (`r in [0, 1]`): scalar or `[A]`.
    #[serde(default)]
    pub audio_noise_mask: Option<Value>,
    #[serde(default)]
    pub edit_feather_px: u32,
    #[serde(default)]
    pub edit_region: Option<[u32; 4]>,
    /// Explicitly rejected if combined with `video_noise_mask` (matches upstream `vllm-omni` contract).
    #[serde(default)]
    pub first_frame_path: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VideoJobStatus {
    Queued,
    InProgress,
    Completed,
    Failed,
    Cancelled,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StreamEditResultSummary {
    pub video_preserved_tokens: usize,
    pub video_generated_tokens: usize,
    pub video_partial_tokens: usize,
    pub audio_preserved_tokens: usize,
    pub audio_generated_tokens: usize,
    pub audio_partial_tokens: usize,
    pub unmasked_video_bitwise_exact: bool,
    pub unmasked_audio_bitwise_exact: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VideoJobResponse {
    pub id: String,
    pub object: String,
    pub kind: String,
    pub status: VideoJobStatus,
    pub model: String,
    pub prompt: String,
    pub resolution: String,
    pub size: String,
    pub fps: f64,
    pub seconds: f64,
    pub steps: usize,
    pub seed: u64,
    pub guidance_scale: f32,
    pub schedule: DenoiseScheduleKind,
    pub attention_precision: AttentionPrecision,
    pub progress: u8,
    pub current_step: usize,
    pub total_steps: usize,
    pub eta_seconds: Option<f64>,
    pub created_at: u64,
    pub started_at: Option<u64>,
    pub completed_at: Option<u64>,
    pub media_type: String,
    pub output_bytes: Option<u64>,
    pub stream_edit_summary: Option<StreamEditResultSummary>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VideoListResponse {
    pub object: String,
    pub data: Vec<VideoJobResponse>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VideoDeleteResponse {
    pub id: String,
    pub object: String,
    pub deleted: bool,
    pub cancelled: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HealthResponse {
    pub status: String,
    pub backend: String,
    pub ready: bool,
    pub detail: Option<String>,
    pub topology: String,
    #[serde(default)]
    pub transport_mode: String,
    #[serde(default)]
    pub ledger_other_bytes_zero: Option<bool>,
    pub default_attention_precision: AttentionPrecision,
    pub queued_jobs: usize,
    pub max_queued_jobs: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApiErrorBody {
    pub error: String,
    pub code: String,
}

pub fn parse_resolution_and_aspect(
    resolution: &str,
    aspect: &str,
) -> Result<(ResolutionPreset, AspectRatio, u32, u32), String> {
    let res = match resolution.to_ascii_lowercase().as_str() {
        "540p" => ResolutionPreset::P540,
        "720p" => ResolutionPreset::P720,
        other => {
            return Err(format!(
                "unsupported resolution {other:?} (expected \"540p\" or \"720p\")"
            ))
        }
    };
    let asp = match aspect {
        "16:9" => AspectRatio::R16x9,
        "9:16" => AspectRatio::R9x16,
        "4:3" => AspectRatio::R4x3,
        "3:4" => AspectRatio::R3x4,
        "1:1" => AspectRatio::R1x1,
        "21:9" => AspectRatio::R21x9,
        other => {
            return Err(format!(
                "unsupported aspect_ratio {other:?} (expected 16:9, 9:16, 4:3, 3:4, 1:1, or 21:9)"
            ))
        }
    };
    let (w, h) = res.dimensions(asp);
    Ok((res, asp, w, h))
}

pub fn validate_common_video_params(
    prompt: &str,
    resolution: &str,
    aspect_ratio: &str,
    fps: f64,
    seconds: f64,
    steps: usize,
    guidance_scale: f32,
) -> Result<(ResolutionPreset, AspectRatio, u32, u32), String> {
    if prompt.trim().is_empty() {
        return Err("prompt must not be empty".into());
    }
    if prompt.len() > MAX_PROMPT_CHARS {
        return Err(format!("prompt exceeds {MAX_PROMPT_CHARS} characters"));
    }
    let parsed = parse_resolution_and_aspect(resolution, aspect_ratio)?;
    if !((fps - 12.5).abs() < 1e-6 || (fps - 25.0).abs() < 1e-6) {
        return Err(format!("unsupported fps {fps} (expected 12.5 or 25)"));
    }
    if !seconds.is_finite() || !(0.5..=30.0).contains(&seconds) {
        return Err(format!(
            "unsupported duration seconds={seconds} (expected finite value in [0.5, 30.0])"
        ));
    }
    if steps == 0 || steps > 64 {
        return Err(format!("unsupported steps={steps} (expected 1..=64)"));
    }
    if !guidance_scale.is_finite() || !(0.0..=20.0).contains(&guidance_scale) {
        return Err(format!(
            "unsupported guidance_scale={guidance_scale} (expected finite value in [0.0, 20.0])"
        ));
    }
    Ok(parsed)
}

fn parse_mask_number(v: &Value, ctx: &str) -> Result<f32, String> {
    if v.is_boolean() {
        return Err(format!("{ctx}: boolean values are forbidden in noise mask"));
    }
    let f = v
        .as_f64()
        .ok_or_else(|| format!("{ctx}: expected numeric mask value in [0.0, 1.0]"))?;
    if !f.is_finite() || !(0.0..=1.0).contains(&f) {
        return Err(format!("{ctx}: mask value {f} outside [0.0, 1.0]"));
    }
    Ok(f as f32)
}

/// Parses and validates a `video_noise_mask` JSON value into a latent-grid vector `[latent_t * latent_h * latent_w]`
/// with exact `[0.0, 1.0]` bounds (rejecting booleans/NaN/out-of-range) and causal temporal `amax` pooling
/// when given a frame-space `[F, H, W]` mask!
pub fn parse_video_noise_mask(
    raw: &Value,
    latent_t: usize,
    latent_h: usize,
    latent_w: usize,
    has_tail_frame: bool,
) -> Result<Vec<f32>, String> {
    let val = if let Some(obj) = raw.as_object() {
        obj.get("noise")
            .ok_or_else(|| "video_noise_mask object must contain a \"noise\" key".to_string())?
    } else {
        raw
    };

    let hw = latent_h * latent_w;
    let total = latent_t * hw;

    // 1. Scalar broadcast
    if val.is_number() || val.is_boolean() {
        let s = parse_mask_number(val, "video_noise_mask")?;
        return Ok(vec![s; total]);
    }

    let arr = val
        .as_array()
        .ok_or_else(|| "video_noise_mask must be a scalar, array, or {noise, alpha} object".to_string())?;
    if arr.is_empty() {
        return Err("video_noise_mask array must not be empty".into());
    }

    // 2. Flat 1D `[T*H*W]`
    if !arr[0].is_array() {
        if arr.len() != total {
            return Err(format!(
                "flat video_noise_mask len {} != expected T*H*W={total}",
                arr.len()
            ));
        }
        let mut out = Vec::with_capacity(total);
        for (i, item) in arr.iter().enumerate() {
            out.push(parse_mask_number(item, &format!("video_noise_mask[{i}]"))?);
        }
        return Ok(out);
    }

    // 3. 2D spatial `[H, W]` broadcast across all `T` frames
    let first_inner = arr[0].as_array().unwrap();
    if first_inner.is_empty() {
        return Err("video_noise_mask inner array must not be empty".into());
    }
    if !first_inner[0].is_array() {
        if arr.len() != latent_h {
            return Err(format!(
                "2D video_noise_mask height {} != expected latent_h={latent_h}",
                arr.len()
            ));
        }
        let mut spatial = Vec::with_capacity(hw);
        for (r, row_val) in arr.iter().enumerate() {
            let row = row_val
                .as_array()
                .ok_or_else(|| format!("video_noise_mask[{r}] expected row array"))?;
            if row.len() != latent_w {
                return Err(format!(
                    "2D video_noise_mask row {r} width {} != expected latent_w={latent_w}",
                    row.len()
                ));
            }
            for (c, item) in row.iter().enumerate() {
                spatial.push(parse_mask_number(
                    item,
                    &format!("video_noise_mask[{r}][{c}]"),
                )?);
            }
        }
        let mut out = Vec::with_capacity(total);
        for _ in 0..latent_t {
            out.extend_from_slice(&spatial);
        }
        return Ok(out);
    }

    // 4. 3D `[T, H, W]` (exact latent grid) OR `[F, H, W]` (frame-space -> causal temporal amax pool!)
    let depth = arr.len();
    let mut flat_3d = Vec::with_capacity(depth * hw);
    for (t, frame_val) in arr.iter().enumerate() {
        let frame = frame_val
            .as_array()
            .ok_or_else(|| format!("video_noise_mask[{t}] expected 2D frame array"))?;
        if frame.len() != latent_h {
            return Err(format!(
                "3D video_noise_mask frame {t} height {} != latent_h={latent_h}",
                frame.len()
            ));
        }
        for (r, row_val) in frame.iter().enumerate() {
            let row = row_val
                .as_array()
                .ok_or_else(|| format!("video_noise_mask[{t}][{r}] expected row array"))?;
            if row.len() != latent_w {
                return Err(format!(
                    "3D video_noise_mask[{t}][{r}] width {} != latent_w={latent_w}",
                    row.len()
                ));
            }
            for (c, item) in row.iter().enumerate() {
                flat_3d.push(parse_mask_number(
                    item,
                    &format!("video_noise_mask[{t}][{r}][{c}]"),
                )?);
            }
        }
    }

    if depth == latent_t {
        Ok(flat_3d)
    } else {
        pool_video_mask_causal_amax(&flat_3d, depth, latent_t, latent_h, latent_w, has_tail_frame)
            .map_err(|e| format!("video_noise_mask causal pooling failed: {e}"))
    }
}

/// Parses and validates an `audio_noise_mask` JSON value into `[audio_len]` in `[0.0, 1.0]`.
pub fn parse_audio_noise_mask(raw: &Value, audio_len: usize) -> Result<Vec<f32>, String> {
    if raw.is_number() || raw.is_boolean() {
        let s = parse_mask_number(raw, "audio_noise_mask")?;
        return Ok(vec![s; audio_len]);
    }
    let arr = raw
        .as_array()
        .ok_or_else(|| "audio_noise_mask must be a scalar or 1D array".to_string())?;
    if arr.len() != audio_len {
        return Err(format!(
            "audio_noise_mask len {} != expected audio_len={audio_len}",
            arr.len()
        ));
    }
    let mut out = Vec::with_capacity(audio_len);
    for (i, item) in arr.iter().enumerate() {
        out.push(parse_mask_number(item, &format!("audio_noise_mask[{i}]"))?);
    }
    Ok(out)
}
