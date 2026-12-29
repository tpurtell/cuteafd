//! 16-step Flow-Matching Euler ODE (`denoise`), deterministic stream-seeded Gaussian noise,
//! I2V first-frame clamping, and native `StreamEdit` masked video+audio editing step math.
//!
//! Contracts derived from `SandAI-org/MAGI-2` `inference/pipeline/pipeline.py:143-184` and
//! `vllm-project/vllm-omni` `vllm_omni/diffusion/models/magi2/editing.py` (see `exp/magi2/NOTICE`).

use crate::DitError;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub const DEFAULT_NUM_STEPS: usize = 16;
pub const DEFAULT_VIDEO_SHIFT: f32 = 7.0;
pub const DEFAULT_AUDIO_SHIFT: f32 = 3.0;

/// Flow-matching ODE integrator schedule.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DenoiseScheduleKind {
    /// Distilled MAGI-2 default shifted Flow-Matching Euler (`x_{i+1} = x_i - v_i * delta_i`).
    #[default]
    FlowEuler,
    /// 2nd-order multistep Flow-Matching UniPC-2M predictor-corrector using `(v_i, v_{i-1})`
    /// (exact on quadratic flow trajectories; reduces to Euler on step 0).
    #[serde(rename = "flow_unipc", alias = "unipc", alias = "unipc_2m", alias = "flow_uni_pc")]
    FlowUniPc,
}

impl DenoiseScheduleKind {
    pub fn parse_str(s: &str) -> Result<Self, DitError> {
        match s.to_ascii_lowercase().as_str() {
            "euler" | "flow_euler" => Ok(Self::FlowEuler),
            "unipc" | "flow_unipc" | "unipc_2m" => Ok(Self::FlowUniPc),
            other => Err(DitError::InvalidArgument(format!(
                "unsupported denoise schedule {other:?} (expected flow_euler or flow_unipc)"
            ))),
        }
    }
}

/// Computes the effective velocity for one Euler or 2nd-order Flow-UniPC-2M step over
/// `sigma_i -> sigma_{i+1}` (`delta = sigma_i - sigma_{i+1}`).
///
/// For `FlowUniPc` at step `i >= 1` with `h_prev = sigma_{i-1} - sigma_i > 0`:
/// `v_eff = (1 + 0.5 * r) * v_curr - (0.5 * r) * v_prev` where `r = delta / h_prev`,
/// so `x_{i+1} = x_i - delta * v_eff` is exact on all quadratic flows `x(t) = a + b*t + c*t^2`.
pub fn compute_effective_velocity(
    schedule: DenoiseScheduleKind,
    v_curr: &[f32],
    v_prev: Option<(&[f32], f32)>, // (v_{i-1}, h_prev = sigma_{i-1} - sigma_i)
    delta: f32,
) -> Vec<f32> {
    match (schedule, v_prev) {
        (DenoiseScheduleKind::FlowUniPc, Some((vp, h_prev)))
            if vp.len() == v_curr.len() && h_prev > 1e-8 =>
        {
            let half_r = 0.5 * (delta / h_prev);
            let c_curr = 1.0 + half_r;
            let c_prev = -half_r;
            v_curr
                .iter()
                .zip(vp)
                .map(|(&vc, &vp_i)| c_curr * vc + c_prev * vp_i)
                .collect()
        }
        _ => v_curr.to_vec(),
    }
}

/// Combines conditional and unconditional velocities for Classifier-Free Guidance (CFG):
/// `v_cfg = v_uncond + guidance_scale * (v_cond - v_uncond)`.
pub fn apply_cfg_velocity(
    v_cond: &[f32],
    v_uncond: &[f32],
    guidance_scale: f32,
) -> Result<Vec<f32>, DitError> {
    if v_cond.len() != v_uncond.len() {
        return Err(DitError::ShapeMismatch(
            "CFG v_cond and v_uncond length mismatch".into(),
        ));
    }
    if !guidance_scale.is_finite() || guidance_scale < 0.0 {
        return Err(DitError::InvalidArgument(format!(
            "invalid guidance_scale {guidance_scale}"
        )));
    }
    Ok(v_cond
        .iter()
        .zip(v_uncond)
        .map(|(&vc, &vu)| vu + guidance_scale * (vc - vu))
        .collect())
}

/// Flow-matching shifted noise schedule: `sigma(u; shift) = shift * u / (1 + (shift - 1) * u)`
/// over `u_i = 1 - i / steps` for `i = 0..=steps` (returns `steps + 1` values, ending at `0.0`).
pub fn shifted_schedule(steps: usize, shift: f32) -> Result<Vec<f32>, DitError> {
    if steps == 0 || !shift.is_finite() || shift <= 0.0 {
        return Err(DitError::InvalidArgument(format!(
            "invalid schedule steps={steps}, shift={shift}"
        )));
    }
    let mut sigmas = Vec::with_capacity(steps + 1);
    for i in 0..=steps {
        let u = 1.0f32 - (i as f32) / (steps as f32);
        let s = if i == steps {
            0.0f32
        } else {
            (shift * u) / (1.0f32 + (shift - 1.0f32) * u)
        };
        sigmas.push(s);
    }
    Ok(sigmas)
}

/// Exact 63-bit stream seed derivation matching `SandAI-org/MAGI-2` `pipeline.py:143-148`:
/// `int.from_bytes(SHA256(f"{seed}:{stream}")[:8], "little") & ((1 << 63) - 1)`.
pub fn derive_stream_seed_63(seed: u64, stream: &str) -> u64 {
    let mut hasher = Sha256::new();
    hasher.update(format!("{seed}:{stream}").as_bytes());
    let digest = hasher.finalize();
    let raw = u64::from_le_bytes(digest[..8].try_into().unwrap());
    raw & ((1u64 << 63) - 1)
}

/// Deterministic Gaussian noise `N(0, I)` seeded from `derive_stream_seed_63(seed, stream)`.
/// Uses SplitMix64 + Box-Muller transform for reproducible CPU/Rust generation (oracle tests
/// comparing bitwise against PyTorch may also inject pre-sampled noise tensors directly).
pub fn sample_noise_f32(seed: u64, stream: &str, len: usize) -> Vec<f32> {
    let mut state = derive_stream_seed_63(seed, stream);
    let mut next_u64 = || -> u64 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let mut next_u01 = || -> f64 {
        // Strictly in (0, 1] for Box-Muller log safety
        let v = (next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
        v.max(1e-15)
    };

    let mut out = Vec::with_capacity(len);
    while out.len() < len {
        let u1 = next_u01();
        let u2 = next_u01();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        out.push((r * theta.cos()) as f32);
        if out.len() < len {
            out.push((r * theta.sin()) as f32);
        }
    }
    out
}

/// Exact 1/256-quantized model-input weight `w = ceil(256 * r) / 256` (`editing.py:259-280`).
#[inline]
pub fn quantize_edit_strength(r: f32) -> f32 {
    ((256.0f32 * r).ceil()) / 256.0f32
}

/// Validated latent-space `StreamEdit` controller for one modality (video `[V, C_v]` or audio `[A, C_a]`).
#[derive(Debug, Clone)]
pub struct StreamEditState {
    /// Clean encoded source latents `[num_tokens * channels]` FP32.
    pub x_clean: Vec<f32>,
    /// Unquantized per-token edit strength `r in [0.0, 1.0]` (`[num_tokens]`).
    pub r_mask: Vec<f32>,
    pub num_tokens: usize,
    pub channels: usize,
}

#[derive(Debug, Clone)]
pub struct StreamEditPrepared {
    /// Model input latents `x_tilde = lerp(x_clean, x_state, w)` (`[num_tokens * channels]`).
    pub x_tilde: Vec<f32>,
    /// Per-token model diffusion time `t_tok = w * sigma_i` (`[num_tokens]`).
    pub t_tok: Vec<f32>,
}

impl StreamEditState {
    pub fn new(
        x_clean: Vec<f32>,
        r_mask: Vec<f32>,
        num_tokens: usize,
        channels: usize,
    ) -> Result<Self, DitError> {
        if x_clean.len() != num_tokens * channels {
            return Err(DitError::ShapeMismatch(format!(
                "StreamEdit x_clean len {} != {num_tokens}*{channels}",
                x_clean.len()
            )));
        }
        if r_mask.len() != num_tokens {
            return Err(DitError::ShapeMismatch(format!(
                "StreamEdit r_mask len {} != {num_tokens}",
                r_mask.len()
            )));
        }
        for (i, &r) in r_mask.iter().enumerate() {
            if !r.is_finite() || !(0.0..=1.0).contains(&r) {
                return Err(DitError::InvalidArgument(format!(
                    "StreamEdit mask[{i}]={r} outside [0, 1]"
                )));
            }
        }
        Ok(Self {
            x_clean,
            r_mask,
            num_tokens,
            channels,
        })
    }

    /// Prepare step before DiT forward at schedule noise level `sigma_i`:
    /// `w = ceil(256*r)/256`, `x_tilde = lerp(x_clean, x_state, w)`, `t_tok = w * sigma_i`.
    pub fn prepare(
        &self,
        x_state: &[f32],
        sigma_i: f32,
    ) -> Result<StreamEditPrepared, DitError> {
        if x_state.len() != self.x_clean.len() {
            return Err(DitError::ShapeMismatch("StreamEdit prepare x_state len".into()));
        }
        let mut x_tilde = vec![0.0f32; x_state.len()];
        let mut t_tok = vec![0.0f32; self.num_tokens];

        for tok in 0..self.num_tokens {
            let r = self.r_mask[tok];
            let w = quantize_edit_strength(r);
            t_tok[tok] = w * sigma_i;
            let base = tok * self.channels;
            if w == 0.0 {
                x_tilde[base..base + self.channels]
                    .copy_from_slice(&self.x_clean[base..base + self.channels]);
            } else if w == 1.0 {
                x_tilde[base..base + self.channels]
                    .copy_from_slice(&x_state[base..base + self.channels]);
            } else {
                for c in 0..self.channels {
                    let xc = self.x_clean[base + c];
                    let xs = x_state[base + c];
                    x_tilde[base + c] = xc + w * (xs - xc);
                }
            }
        }

        Ok(StreamEditPrepared { x_tilde, t_tok })
    }

    /// Advance persistent state `x_state` after DiT predicts `velocity` at step `sigma_i -> sigma_next`
    /// (`delta = sigma_i - sigma_next`), enforcing exact endpoint guards at `r == 0.0` and `r == 1.0`!
    pub fn advance(
        &self,
        x_state: &[f32],
        x_tilde: &[f32],
        velocity: &[f32],
        sigma_i: f32,
        delta: f32,
    ) -> Result<Vec<f32>, DitError> {
        let n = self.x_clean.len();
        if x_state.len() != n || x_tilde.len() != n || velocity.len() != n {
            return Err(DitError::ShapeMismatch("StreamEdit advance len".into()));
        }
        let mut x_next = vec![0.0f32; n];
        let step_frac = if sigma_i > 0.0 { delta / sigma_i } else { 0.0 };

        for tok in 0..self.num_tokens {
            let r = self.r_mask[tok];
            let base = tok * self.channels;
            if r == 0.0 {
                // Exact source preservation endpoint!
                x_next[base..base + self.channels]
                    .copy_from_slice(&self.x_clean[base..base + self.channels]);
            } else if r == 1.0 {
                // Bitwise-exact unmasked Euler endpoint!
                for c in 0..self.channels {
                    x_next[base + c] = x_state[base + c] - velocity[base + c] * delta;
                }
            } else {
                let w = quantize_edit_strength(r);
                let t_tok = w * sigma_i;
                for c in 0..self.channels {
                    let xc = self.x_clean[base + c];
                    let xs = x_state[base + c];
                    let x0_hat = x_tilde[base + c] - velocity[base + c] * t_tok;
                    let x0_blend = xc + r * (x0_hat - xc);
                    x_next[base + c] = xs + step_frac * (x0_blend - xs);
                }
            }
        }
        Ok(x_next)
    }
}

/// Causal temporal `amax` pooling from frame-space `[num_frames, latent_h, latent_w]` to
/// latent-space `[latent_t, latent_h, latent_w]` matching `vllm-omni` `editing.py:48-87`:
/// - Frame 0 -> latent 0
/// - Frames `1 .. 1 + 4*(T-1)` grouped in blocks of 4 -> `amax` per block
/// - If `fps == 25.0` (`tail = 1`), any extra tail frame folds into `latent[T-1] = max(...)`
/// - Short masks repeat their last frame; excess frames beyond `1 + 4*(T-1) + tail` are truncated.
pub fn pool_video_mask_causal_amax(
    frame_mask: &[f32],
    num_frames: usize,
    latent_t: usize,
    latent_h: usize,
    latent_w: usize,
    has_tail_frame: bool,
) -> Result<Vec<f32>, DitError> {
    let hw = latent_h * latent_w;
    if num_frames == 0 || latent_t == 0 || frame_mask.len() != num_frames * hw {
        return Err(DitError::ShapeMismatch(
            "pool_video_mask_causal_amax invalid shape".into(),
        ));
    }
    let decoded_frames = 1 + 4 * (latent_t - 1);
    let target_frames = decoded_frames + usize::from(has_tail_frame);
    let frame_at = |f: usize| -> &[f32] {
        let clamped = f.min(num_frames - 1);
        &frame_mask[clamped * hw..(clamped + 1) * hw]
    };

    let mut out = vec![0.0f32; latent_t * hw];
    // Latent 0 = frame 0
    out[0..hw].copy_from_slice(frame_at(0));

    // Latents 1..T-1 = amax over 4-frame causal blocks
    for t in 1..latent_t {
        let f_start = 1 + 4 * (t - 1);
        let dst = &mut out[t * hw..(t + 1) * hw];
        dst.copy_from_slice(frame_at(f_start));
        for df in 1..4 {
            let src = frame_at(f_start + df);
            for i in 0..hw {
                dst[i] = dst[i].max(src[i]);
            }
        }
    }

    // 25 fps tail frame folds into last latent
    if has_tail_frame && target_frames > decoded_frames {
        let tail_src = frame_at(decoded_frames);
        let last = &mut out[(latent_t - 1) * hw..latent_t * hw];
        for i in 0..hw {
            last[i] = last[i].max(tail_src[i]);
        }
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shifted_schedule_matches_endpoints_and_monotonicity() {
        let sv = shifted_schedule(16, 7.0).unwrap();
        let sa = shifted_schedule(16, 3.0).unwrap();
        assert_eq!(sv.len(), 17);
        assert_eq!(sa.len(), 17);
        assert!((sv[0] - 1.0).abs() < 1e-6);
        assert_eq!(sv[16], 0.0);
        assert!((sa[0] - 1.0).abs() < 1e-6);
        assert_eq!(sa[16], 0.0);
        // Video shift=7 stays noisier longer than audio shift=3!
        for i in 1..16 {
            assert!(sv[i] > sa[i]);
            assert!(sv[i - 1] > sv[i]);
            assert!(sa[i - 1] > sa[i]);
        }
    }

    #[test]
    fn stream_edit_endpoints_are_exact_and_quantization_uses_1_over_256() {
        assert_eq!(quantize_edit_strength(0.0), 0.0);
        assert_eq!(quantize_edit_strength(1.0), 1.0);
        assert!((quantize_edit_strength(1e-4) - 1.0 / 256.0).abs() < 1e-7);

        let x_clean = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; // 3 tokens x 2 channels
        let x_state = vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0];
        let r_mask = vec![0.0, 1.0, 0.25];
        let edit = StreamEditState::new(x_clean.clone(), r_mask, 3, 2).unwrap();

        let sigma_i = 0.8f32;
        let sigma_next = 0.6f32;
        let delta = sigma_i - sigma_next;

        let prep = edit.prepare(&x_state, sigma_i).unwrap();
        // Token 0 (r=0): exact x_clean and t_tok=0
        assert_eq!(&prep.x_tilde[0..2], &[1.0, 2.0]);
        assert_eq!(prep.t_tok[0], 0.0);
        // Token 1 (r=1): exact x_state and t_tok=sigma_i
        assert_eq!(&prep.x_tilde[2..4], &[30.0, 40.0]);
        assert_eq!(prep.t_tok[1], sigma_i);
        // Token 2 (r=0.25 => w=64/256=0.25): exact lerp
        assert!((prep.x_tilde[4] - (5.0 + 0.25 * (50.0 - 5.0))).abs() < 1e-6);
        assert!((prep.t_tok[2] - 0.25 * sigma_i).abs() < 1e-6);

        let vel = vec![0.5, -0.5, 2.0, -3.0, 1.5, 2.5];
        let next = edit.advance(&x_state, &prep.x_tilde, &vel, sigma_i, delta).unwrap();
        // r=0 endpoint: bitwise exact x_clean!
        assert_eq!(&next[0..2], &[1.0, 2.0]);
        // r=1 endpoint: bitwise exact x_state - vel * delta!
        assert_eq!(next[2], x_state[2] - vel[2] * delta);
        assert_eq!(next[3], x_state[3] - vel[3] * delta);
        // r=0.25: finite and moved smoothly toward x0_blend
        assert!(next[4].is_finite() && next[5].is_finite());
    }

    #[test]
    fn causal_temporal_amax_pooling_matches_stride4_and_tail() {
        // latent_t=3 -> decoded_frames=9, with tail=1 -> 10 frames, hw=1
        let frames = vec![0.1, 0.0, 0.2, 0.0, 0.0, 0.0, 0.3, 0.0, 0.0, 0.9];
        let pooled = pool_video_mask_causal_amax(&frames, 10, 3, 1, 1, true).unwrap();
        assert_eq!(pooled, vec![0.1, 0.2, 0.9]);
    }
}
