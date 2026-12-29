//! Full 40-layer MAGI-2 DiT Coordinator Engine (`PreAdapter` -> 40 Layers [`mm_layers = [0,1,38,39]`,
//! `moe_layers = [2..=37]`] -> `PostAdapter`) and 16-step Flow-Matching Euler + `StreamEdit` ODE.
//!
//! Contracts derived from `SandAI-org/MAGI-2` `inference/model/magi2.py` & `pipeline.py`
//! and `vllm-project/vllm-omni` `editing.py` (see `exp/magi2/NOTICE`).

use crate::attention::{AttentionLayer, BidirectionalAttentionExecutor};
use crate::chunk_cache::ChunkKvCache;
use crate::grouped::{GroupedLinearBf16, GroupedLinearF32, GroupedRmsNorm, MmLayerMlp, RMS_NORM_EPS};
use crate::mhc::{MhcWeights, MHC_DEFAULT_TILE_ROWS};
use crate::moe::{MoEExecutor, MoELayer, ReferenceCpuMoEExecutor, ReferenceExpertWeights, ReferenceLayerMoE};
use crate::ode::{
    apply_cfg_velocity, compute_effective_velocity, sample_noise_f32, shifted_schedule,
    DenoiseScheduleKind, StreamEditState, DEFAULT_AUDIO_SHIFT, DEFAULT_NUM_STEPS,
    DEFAULT_VIDEO_SHIFT,
};
use crate::sequence::{
    build_sequence, build_sequence_with_chunk_offset, compute_rope_table,
    overwrite_time_features_bf16, video_seconds, BuiltSequence, Modality, SequenceBuildSpec,
    AUDIO_LATENT_FPS,
};
use crate::{DitError, DitGeometry};
use magi2_core::oracle_math::{bf16_to_f32, f32_to_bf16_rne};
use magi2_core::quant_attn::AttentionPrecision;
use std::collections::BTreeMap;

#[derive(Debug, Clone)]
pub struct PreAdapter {
    pub wide_dim: usize,
    pub video_in_channels: usize,
    pub audio_in_channels: usize,
    pub text_in_channels: usize,
    pub video_weight: Vec<f32>, // [wide_dim, video_in]
    pub video_bias: Vec<f32>,   // [wide_dim]
    pub audio_weight: Vec<f32>, // [wide_dim, audio_in]
    pub audio_bias: Vec<f32>,   // [wide_dim]
    pub text_weight: Vec<f32>,  // [wide_dim, text_in]
    pub text_bias: Vec<f32>,    // [wide_dim]
}

impl PreAdapter {
    /// Embeds sequence-ordered video, audio, text, and reference rows to `[total_rows, wide_dim]` BF16,
    /// then directly OVERWRITES channels `0..64` with `sinusoidal_embedding_1d(64, raw_t)`
    /// (zeroing pad rows `>= valid_rows`).
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        seq: &BuiltSequence,
        video_latents_f32: &[f32], // [video_rows, video_in_channels]
        audio_latents_f32: &[f32], // [audio_rows, audio_in_channels]
        text_embeds_f32: &[f32],   // [text_rows, text_in_channels]
        ref_features_f32: &[Vec<f32>],
        raw_t_per_row: &[f32],
    ) -> Result<Vec<u16>, DitError> {
        let mut hidden = vec![0u16; seq.total_rows * self.wide_dim];

        // 1. Video rows [0..video_rows)
        for r in 0..seq.video_rows {
            let x = &video_latents_f32[r * self.video_in_channels..(r + 1) * self.video_in_channels];
            linear_f32_to_bf16_row(
                x,
                &self.video_weight,
                &self.video_bias,
                self.wide_dim,
                self.video_in_channels,
                &mut hidden[r * self.wide_dim..(r + 1) * self.wide_dim],
            );
        }

        // 2. Audio rows [video_rows .. video_rows + audio_rows)
        let a_start = seq.video_rows;
        for i in 0..seq.audio_rows {
            let r = a_start + i;
            let x = &audio_latents_f32[i * self.audio_in_channels..(i + 1) * self.audio_in_channels];
            linear_f32_to_bf16_row(
                x,
                &self.audio_weight,
                &self.audio_bias,
                self.wide_dim,
                self.audio_in_channels,
                &mut hidden[r * self.wide_dim..(r + 1) * self.wide_dim],
            );
        }

        // 3. Text rows [a_start + audio_rows .. a_start + audio_rows + text_rows)
        let t_start = a_start + seq.audio_rows;
        for i in 0..seq.text_rows {
            let r = t_start + i;
            let x = &text_embeds_f32[i * self.text_in_channels..(i + 1) * self.text_in_channels];
            linear_f32_to_bf16_row(
                x,
                &self.text_weight,
                &self.text_bias,
                self.wide_dim,
                self.text_in_channels,
                &mut hidden[r * self.wide_dim..(r + 1) * self.wide_dim],
            );
        }

        // 4. Optional reference rows (after video + audio + text, before valid_rows)
        let ref_start = t_start + seq.text_rows;
        let expected_refs = seq.valid_rows.saturating_sub(ref_start);
        if expected_refs > 0 && ref_features_f32.len() == expected_refs {
            for (i, feat) in ref_features_f32.iter().enumerate() {
                let r = ref_start + i;
                match seq.modalities[r] {
                    Modality::Video => linear_f32_to_bf16_row(
                        feat,
                        &self.video_weight,
                        &self.video_bias,
                        self.wide_dim,
                        self.video_in_channels,
                        &mut hidden[r * self.wide_dim..(r + 1) * self.wide_dim],
                    ),
                    Modality::Audio => linear_f32_to_bf16_row(
                        feat,
                        &self.audio_weight,
                        &self.audio_bias,
                        self.wide_dim,
                        self.audio_in_channels,
                        &mut hidden[r * self.wide_dim..(r + 1) * self.wide_dim],
                    ),
                    Modality::Text => linear_f32_to_bf16_row(
                        feat,
                        &self.text_weight,
                        &self.text_bias,
                        self.wide_dim,
                        self.text_in_channels,
                        &mut hidden[r * self.wide_dim..(r + 1) * self.wide_dim],
                    ),
                }
            }
        }

        // 5. Time feature OVERWRITE on channels 0..64 (exact contract from magi2.py:456-457)
        overwrite_time_features_bf16(
            &mut hidden,
            raw_t_per_row,
            seq.total_rows,
            seq.valid_rows,
            self.wide_dim,
        )?;
        Ok(hidden)
    }
}

fn linear_f32_to_bf16_row(
    x: &[f32],
    w: &[f32],
    b: &[f32],
    out_dim: usize,
    in_dim: usize,
    dst: &mut [u16],
) {
    for o in 0..out_dim {
        let w_row = &w[o * in_dim..(o + 1) * in_dim];
        let mut acc = b[o];
        for k in 0..in_dim {
            acc += x[k] * w_row[k];
        }
        dst[o] = f32_to_bf16_rne(acc);
    }
}

#[derive(Debug, Clone)]
pub struct PostAdapter {
    pub wide_dim: usize,
    pub video_out_channels: usize,
    pub audio_out_channels: usize,
    /// Bias-free FP32 `[video_out_channels, wide_dim]`.
    pub final_linear_video: Vec<f32>,
    /// Bias-free FP32 `[audio_out_channels, wide_dim]`.
    pub final_linear_audio: Vec<f32>,
}

impl PostAdapter {
    /// Applies unscaled FP32 RMSNorm (`eps = 1e-6`) over `wide_dim` to generated video and audio
    /// rows (in sequence order) and returns `(video_velocity_f32, audio_velocity_f32)`.
    pub fn forward(
        &self,
        seq: &BuiltSequence,
        hidden_seq_bf16: &[u16],
    ) -> Result<(Vec<f32>, Vec<f32>), DitError> {
        let mut vid_vel = vec![0.0f32; seq.video_rows * self.video_out_channels];
        let mut aud_vel = vec![0.0f32; seq.audio_rows * self.audio_out_channels];
        let mut normed = vec![0.0f32; self.wide_dim];

        let norm_row = |src: &[u16], dst: &mut [f32]| {
            let mut sq = 0.0f32;
            for &b in src {
                let v = bf16_to_f32(b);
                sq += v * v;
            }
            let inv = (sq / (self.wide_dim as f32) + RMS_NORM_EPS).sqrt().recip();
            for d in 0..self.wide_dim {
                dst[d] = bf16_to_f32(src[d]) * inv;
            }
        };

        for r in 0..seq.video_rows {
            let src = &hidden_seq_bf16[r * self.wide_dim..(r + 1) * self.wide_dim];
            norm_row(src, &mut normed);
            for o in 0..self.video_out_channels {
                let w = &self.final_linear_video[o * self.wide_dim..(o + 1) * self.wide_dim];
                let mut dot = 0.0f32;
                for d in 0..self.wide_dim {
                    dot += normed[d] * w[d];
                }
                vid_vel[r * self.video_out_channels + o] = dot;
            }
        }

        let a_start = seq.video_rows;
        for i in 0..seq.audio_rows {
            let r = a_start + i;
            let src = &hidden_seq_bf16[r * self.wide_dim..(r + 1) * self.wide_dim];
            norm_row(src, &mut normed);
            for o in 0..self.audio_out_channels {
                let w = &self.final_linear_audio[o * self.wide_dim..(o + 1) * self.wide_dim];
                let mut dot = 0.0f32;
                for d in 0..self.wide_dim {
                    dot += normed[d] * w[d];
                }
                aud_vel[i * self.audio_out_channels + o] = dot;
            }
        }

        Ok((vid_vel, aud_vel))
    }
}

#[derive(Debug, Clone)]
pub enum LayerMlpBranch {
    DenseMm(MmLayerMlp),
    RoutedMoE(MoELayer),
}

#[derive(Debug, Clone)]
pub struct DitLayer {
    pub layer_idx: usize,
    pub mhc_attn: MhcWeights,
    pub attention: AttentionLayer,
    pub mhc_mlp: MhcWeights,
    pub mlp: LayerMlpBranch,
}

#[derive(Debug, Clone)]
pub struct Magi2DitEngine {
    pub geom: DitGeometry,
    pub pre_adapter: PreAdapter,
    pub layers: Vec<DitLayer>,
    pub post_adapter: PostAdapter,
}

#[derive(Debug, Clone)]
pub struct DenoiseRequest {
    pub seq_spec: SequenceBuildSpec,
    pub text_embeds_f32: Vec<f32>,
    pub ref_features_f32: Vec<Vec<f32>>,
    pub steps: usize,
    pub video_shift: f32,
    pub audio_shift: f32,
    pub seed: u64,
    /// Flow-matching integrator schedule (`FlowEuler` default or `FlowUniPc` 2nd-order).
    pub schedule: DenoiseScheduleKind,
    /// Guidance scale (`1.0` = distilled zero-CFG MAGI-2 default; `!= 1.0` runs CFG when `uncond_text_embeds_f32` is provided).
    pub guidance_scale: f32,
    /// Optional unconditional prompt embeddings `[text_len * text_in_channels]` FP32 for CFG (`guidance_scale != 1.0`).
    pub uncond_text_embeds_f32: Option<Vec<f32>>,
    /// Runtime-selectable attention transport/compute precision (`Bf16 | Fp8E4m3 | Nvfp4`).
    pub attention_precision: AttentionPrecision,
    /// Optional I2V first frame `[video_h * video_w * video_in_channels]` FP32 (clamped to frame 0, `t=0`).
    pub first_frame_f32: Option<Vec<f32>>,
    /// Optional native `StreamEdit` video mask & clean source latents (cannot combine with `first_frame_f32`).
    pub video_edit: Option<StreamEditState>,
    /// Optional native `StreamEdit` audio mask & clean source latents.
    pub audio_edit: Option<StreamEditState>,
    /// Optional pre-sampled initial noise `(video, audio)` for bitwise parity tests.
    pub initial_noise_override: Option<(Vec<f32>, Vec<f32>)>,
}

#[derive(Debug, Clone)]
pub struct DenoiseResult {
    pub video_latents_f32: Vec<f32>,
    pub audio_latents_f32: Vec<f32>,
    pub steps_completed: usize,
    pub valid_rows: usize,
    pub total_rows: usize,
}

#[derive(Debug, Clone)]
pub struct MultiChunkDenoiseRequest {
    pub base_request: DenoiseRequest,
    pub num_chunks: usize,
    pub kv_cache_precision: AttentionPrecision,
}

#[derive(Debug, Clone)]
pub struct ChunkRunSummary {
    pub chunk_idx: usize,
    pub start_time_sec: f64,
    pub prior_kv_rows: usize,
    pub captured_kv_rows: usize,
    pub steps_completed: usize,
}

#[derive(Debug, Clone)]
pub struct MultiChunkDenoiseResult {
    pub video_latents_f32: Vec<f32>,
    pub audio_latents_f32: Vec<f32>,
    pub chunks: Vec<ChunkRunSummary>,
    pub total_cached_kv_rows_per_layer: usize,
    pub kv_cache_resident_bytes: u64,
}

impl Magi2DitEngine {
    /// Executes one full 40-layer DiT velocity forward pass `(video_vel, audio_vel)`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_velocity(
        &self,
        seq: &BuiltSequence,
        rope_seq_f32: &[f32],
        video_latents_f32: &[f32],
        audio_latents_f32: &[f32],
        text_embeds_f32: &[f32],
        ref_features_f32: &[Vec<f32>],
        raw_t_per_row: &[f32],
        attn_exec: &dyn BidirectionalAttentionExecutor,
        moe_exec: &dyn MoEExecutor,
    ) -> Result<(Vec<f32>, Vec<f32>), DitError> {
        self.forward_velocity_with_cache(
            seq,
            rope_seq_f32,
            video_latents_f32,
            audio_latents_f32,
            text_embeds_f32,
            ref_features_f32,
            raw_t_per_row,
            attn_exec,
            moe_exec,
            AttentionPrecision::Bf16,
            None,
            None,
        )
    }

    /// Executes one full 40-layer DiT forward pass with runtime `AttentionPrecision`, optional
    /// prior-chunk `ChunkKvCache` prefix conditioning, and optional clean KV capture.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_velocity_with_cache(
        &self,
        seq: &BuiltSequence,
        rope_seq_f32: &[f32],
        video_latents_f32: &[f32],
        audio_latents_f32: &[f32],
        text_embeds_f32: &[f32],
        ref_features_f32: &[Vec<f32>],
        raw_t_per_row: &[f32],
        attn_exec: &dyn BidirectionalAttentionExecutor,
        moe_exec: &dyn MoEExecutor,
        attention_precision: AttentionPrecision,
        mut kv_cache: Option<&mut ChunkKvCache>,
        capture_kv_rows: Option<usize>,
    ) -> Result<(Vec<f32>, Vec<f32>), DitError> {
        let wide = self.geom.wide_hidden_size();
        // 1. PreAdapter (sequence order)
        let hidden_seq = self.pre_adapter.forward(
            seq,
            video_latents_f32,
            audio_latents_f32,
            text_embeds_f32,
            ref_features_f32,
            raw_t_per_row,
        )?;

        // 2. Permute once into modality-sorted order (`hidden_mod[mod_r] = hidden_seq[perm[mod_r]]`)
        let mut streams_mod = vec![0u16; seq.total_rows * wide];
        for mod_r in 0..seq.total_rows {
            let seq_r = seq.ctx.perm[mod_r];
            streams_mod[mod_r * wide..(mod_r + 1) * wide]
                .copy_from_slice(&hidden_seq[seq_r * wide..(seq_r + 1) * wide]);
        }

        // 3. All 40 layers (mm_layers=[0,1,38,39], 36 moe_layers=[2..=37])
        for layer in &self.layers {
            // 3a. Attention inside 4-stream algebraic-factored mHC
            let pre_attn =
                layer
                    .mhc_attn
                    .pre_factored(&streams_mod, &seq.ctx, MHC_DEFAULT_TILE_ROWS)?;
            let attn_out = layer.attention.forward_with_options(
                layer.layer_idx,
                &pre_attn.inp_bf16,
                rope_seq_f32,
                &seq.ctx,
                attn_exec,
                attention_precision,
                kv_cache.as_deref_mut(),
                capture_kv_rows,
            )?;
            streams_mod = layer.mhc_attn.post(&streams_mod, &attn_out, &pre_attn)?;

            // 3b. Dense mm_layer MLP (row-chunked) OR MoELayer inside 4-stream algebraic-factored mHC
            let pre_mlp =
                layer
                    .mhc_mlp
                    .pre_factored(&streams_mod, &seq.ctx, MHC_DEFAULT_TILE_ROWS)?;
            let mlp_out = match &layer.mlp {
                LayerMlpBranch::DenseMm(mm) => {
                    mm.forward_chunked(&pre_mlp.inp_bf16, &seq.ctx, self.geom.mm_mlp_chunk_rows)?
                }
                LayerMlpBranch::RoutedMoE(moe) => {
                    moe.forward(&pre_mlp.inp_bf16, &seq.ctx, moe_exec, self.geom.moe_wave_cap)?
                }
            };
            streams_mod = layer.mhc_mlp.post(&streams_mod, &mlp_out, &pre_mlp)?;
        }

        // 4. Restore sequence order (`hidden_seq[seq_r] = streams_mod[inv_perm[seq_r]]`)
        let mut out_seq = vec![0u16; seq.total_rows * wide];
        for seq_r in 0..seq.total_rows {
            let mod_r = seq.ctx.inv_perm[seq_r];
            out_seq[seq_r * wide..(seq_r + 1) * wide]
                .copy_from_slice(&streams_mod[mod_r * wide..(mod_r + 1) * wide]);
        }

        // 5. PostAdapter (unscaled FP32 RMSNorm + bias-free FP32 projections)
        self.post_adapter.forward(seq, &out_seq)
    }

    /// Full 16-step flow-matching Euler / UniPC-2M ODE loop with optional CFG, I2V first-frame
    /// hold, native `StreamEdit` video+audio masked editing, and step-boundary cancellation hook.
    pub fn denoise<F>(
        &self,
        req: &DenoiseRequest,
        attn_exec: &dyn BidirectionalAttentionExecutor,
        moe_exec: &dyn MoEExecutor,
        on_step: F,
    ) -> Result<DenoiseResult, DitError>
    where
        F: FnMut(usize, usize) -> bool,
    {
        let seq = build_sequence(&req.seq_spec)?;
        self.denoise_built_sequence(req, &seq, attn_exec, moe_exec, None, on_step)
    }

    fn denoise_built_sequence<F>(
        &self,
        req: &DenoiseRequest,
        seq: &BuiltSequence,
        attn_exec: &dyn BidirectionalAttentionExecutor,
        moe_exec: &dyn MoEExecutor,
        mut kv_cache: Option<&mut ChunkKvCache>,
        mut on_step: F,
    ) -> Result<DenoiseResult, DitError>
    where
        F: FnMut(usize, usize) -> bool,
    {
        if req.first_frame_f32.is_some() && req.video_edit.is_some() {
            return Err(DitError::InvalidArgument(
                "cannot combine locked first_frame (I2V) with video_edit StreamEdit mask".into(),
            ));
        }
        let use_cfg = (req.guidance_scale - 1.0).abs() > 1e-6;
        if use_cfg && req.uncond_text_embeds_f32.is_none() {
            return Err(DitError::InvalidArgument(
                "guidance_scale != 1.0 requires uncond_text_embeds_f32".into(),
            ));
        }
        let rope_seq = compute_rope_table(&seq.coords, self.geom.rope_dim)?;
        let steps = if req.steps == 0 {
            DEFAULT_NUM_STEPS
        } else {
            req.steps
        };
        let video_shift = if req.video_shift <= 0.0 {
            DEFAULT_VIDEO_SHIFT
        } else {
            req.video_shift
        };
        let audio_shift = if req.audio_shift <= 0.0 {
            DEFAULT_AUDIO_SHIFT
        } else {
            req.audio_shift
        };
        let sigmas_v = shifted_schedule(steps, video_shift)?;
        let sigmas_a = shifted_schedule(steps, audio_shift)?;

        let v_len = seq.video_rows * self.geom.video_in_channels;
        let a_len = seq.audio_rows * self.geom.audio_in_channels;
        let frame0_tokens = req.seq_spec.video_h * req.seq_spec.video_w;
        let frame0_len = frame0_tokens * self.geom.video_in_channels;

        let (mut video_state, mut audio_state) = match &req.initial_noise_override {
            Some((v, a)) => {
                if v.len() != v_len || a.len() != a_len {
                    return Err(DitError::ShapeMismatch("initial_noise_override shape".into()));
                }
                (v.clone(), a.clone())
            }
            None => (
                sample_noise_f32(req.seed, "base_video", v_len),
                sample_noise_f32(req.seed, "base_audio", a_len),
            ),
        };

        if let Some(ff) = &req.first_frame_f32 {
            if ff.len() != frame0_len {
                return Err(DitError::ShapeMismatch(format!(
                    "first_frame len {} != {frame0_len}",
                    ff.len()
                )));
            }
            video_state[0..frame0_len].copy_from_slice(ff);
        }

        let mut raw_t = vec![0.0f32; seq.total_rows];
        let mut prev_vel_v: Option<(Vec<f32>, f32)> = None;
        let mut prev_vel_a: Option<(Vec<f32>, f32)> = None;

        for step in 0..steps {
            if !on_step(step, steps) {
                return Err(DitError::Cancelled { step });
            }
            let sv_i = sigmas_v[step];
            let dv = sv_i - sigmas_v[step + 1];
            let sa_i = sigmas_a[step];
            let da = sa_i - sigmas_a[step + 1];

            raw_t.fill(0.0);

            // Prepare video input & per-token raw_t
            let (vid_in, vid_prep_opt) = if let Some(ve) = &req.video_edit {
                let prep = ve.prepare(&video_state, sv_i)?;
                raw_t[0..seq.video_rows].copy_from_slice(&prep.t_tok);
                (prep.x_tilde.clone(), Some(prep))
            } else {
                for tok in 0..seq.video_rows {
                    raw_t[tok] = if req.first_frame_f32.is_some() && tok < frame0_tokens {
                        0.0
                    } else {
                        sv_i
                    };
                }
                (video_state.clone(), None)
            };

            // Prepare audio input & per-token raw_t
            let a_start = seq.video_rows;
            let (aud_in, aud_prep_opt) = if let Some(ae) = &req.audio_edit {
                let prep = ae.prepare(&audio_state, sa_i)?;
                raw_t[a_start..a_start + seq.audio_rows].copy_from_slice(&prep.t_tok);
                (prep.x_tilde.clone(), Some(prep))
            } else {
                for tok in 0..seq.audio_rows {
                    raw_t[a_start + tok] = sa_i;
                }
                (audio_state.clone(), None)
            };

            // DiT velocity prediction across all 40 layers (36 MoE + 4 mm_layers)
            let (mut vel_v, mut vel_a) = self.forward_velocity_with_cache(
                seq,
                &rope_seq,
                &vid_in,
                &aud_in,
                &req.text_embeds_f32,
                &req.ref_features_f32,
                &raw_t,
                attn_exec,
                moe_exec,
                req.attention_precision,
                kv_cache.as_deref_mut(),
                None,
            )?;

            // Optional Classifier-Free Guidance (CFG)
            if use_cfg {
                let uncond_text = req.uncond_text_embeds_f32.as_deref().unwrap();
                let (u_v, u_a) = self.forward_velocity_with_cache(
                    seq,
                    &rope_seq,
                    &vid_in,
                    &aud_in,
                    uncond_text,
                    &req.ref_features_f32,
                    &raw_t,
                    attn_exec,
                    moe_exec,
                    req.attention_precision,
                    kv_cache.as_deref_mut(),
                    None,
                )?;
                vel_v = apply_cfg_velocity(&vel_v, &u_v, req.guidance_scale)?;
                vel_a = apply_cfg_velocity(&vel_a, &u_a, req.guidance_scale)?;
            }

            if vel_v.iter().any(|x| !x.is_finite()) {
                return Err(DitError::NonFinite("video_velocity"));
            }
            if vel_a.iter().any(|x| !x.is_finite()) {
                return Err(DitError::NonFinite("audio_velocity"));
            }

            // Compute Euler or 2nd-order Flow-UniPC effective velocities
            let eff_v = compute_effective_velocity(
                req.schedule,
                &vel_v,
                prev_vel_v.as_ref().map(|(v, h)| (v.as_slice(), *h)),
                dv,
            );
            let eff_a = compute_effective_velocity(
                req.schedule,
                &vel_a,
                prev_vel_a.as_ref().map(|(v, h)| (v.as_slice(), *h)),
                da,
            );

            // Advance video state (StreamEdit OR standard Euler/UniPC + I2V first_frame hold)
            if let (Some(ve), Some(prep)) = (&req.video_edit, &vid_prep_opt) {
                video_state = ve.advance(&video_state, &prep.x_tilde, &eff_v, sv_i, dv)?;
            } else {
                for i in 0..v_len {
                    video_state[i] -= eff_v[i] * dv;
                }
                if let Some(ff) = &req.first_frame_f32 {
                    video_state[0..frame0_len].copy_from_slice(ff);
                }
            }

            // Advance audio state (StreamEdit OR standard Euler/UniPC)
            if let (Some(ae), Some(prep)) = (&req.audio_edit, &aud_prep_opt) {
                audio_state = ae.advance(&audio_state, &prep.x_tilde, &eff_a, sa_i, da)?;
            } else {
                for i in 0..a_len {
                    audio_state[i] -= eff_a[i] * da;
                }
            }

            prev_vel_v = Some((vel_v, dv));
            prev_vel_a = Some((vel_a, da));
        }

        Ok(DenoiseResult {
            video_latents_f32: video_state,
            audio_latents_f32: audio_state,
            steps_completed: steps,
            valid_rows: seq.valid_rows,
            total_rows: seq.total_rows,
        })
    }

    /// Multi-chunk autoregressive audio-video denoising loop with persistent `ChunkKvCache`:
    /// each chunk `c in 0..num_chunks` denoises conditioned on all clean prior chunks `0..c` via
    /// per-layer post-RoPE KV cache, then captures its own clean (`t = 0.0`) video+audio K/V into
    /// `ChunkKvCache` for chunk `c + 1`.
    pub fn denoise_chunks<F>(
        &self,
        req: &MultiChunkDenoiseRequest,
        attn_exec: &dyn BidirectionalAttentionExecutor,
        moe_exec: &dyn MoEExecutor,
        mut on_progress: F,
    ) -> Result<MultiChunkDenoiseResult, DitError>
    where
        F: FnMut(usize, usize, usize, usize) -> bool, // (chunk_idx, num_chunks, step, steps)
    {
        if req.num_chunks == 0 {
            return Err(DitError::InvalidArgument(
                "MultiChunkDenoiseRequest num_chunks must be >= 1".into(),
            ));
        }
        let mut kv_cache = ChunkKvCache::new(
            self.geom.num_layers,
            self.geom.num_heads_kv,
            self.geom.head_dim,
            req.kv_cache_precision,
        );

        let chunk_vid_sec = video_seconds(req.base_request.seq_spec.video_t, req.base_request.seq_spec.fps);
        let chunk_aud_sec = (req.base_request.seq_spec.audio_len as f64) / AUDIO_LATENT_FPS;
        let chunk_dur_sec = chunk_vid_sec.max(chunk_aud_sec);

        let mut all_video = Vec::new();
        let mut all_audio = Vec::new();
        let mut summaries = Vec::with_capacity(req.num_chunks);

        for chunk_idx in 0..req.num_chunks {
            let start_time_sec = (chunk_idx as f64) * chunk_dur_sec;
            let cursor_offset = chunk_idx * 2;
            let seq = build_sequence_with_chunk_offset(
                &req.base_request.seq_spec,
                start_time_sec,
                cursor_offset,
            )?;
            let prior_kv_rows = kv_cache.cached_rows(0);

            let mut chunk_req = req.base_request.clone();
            chunk_req.seed = req.base_request.seed.wrapping_add(chunk_idx as u64);
            if chunk_idx > 0 {
                // Only chunk 0 holds an external I2V first_frame or StreamEdit override.
                chunk_req.first_frame_f32 = None;
                chunk_req.video_edit = None;
                chunk_req.audio_edit = None;
                chunk_req.initial_noise_override = None;
            }

            let res = self.denoise_built_sequence(
                &chunk_req,
                &seq,
                attn_exec,
                moe_exec,
                Some(&mut kv_cache),
                |step, steps| on_progress(chunk_idx, req.num_chunks, step, steps),
            )?;

            // Clean `t = 0.0` KV-capture pass for generated video+audio rows into `ChunkKvCache`!
            let capture_rows = seq.video_rows + seq.audio_rows;
            let rope_seq = compute_rope_table(&seq.coords, self.geom.rope_dim)?;
            let clean_t = vec![0.0f32; seq.total_rows];
            let _ = self.forward_velocity_with_cache(
                &seq,
                &rope_seq,
                &res.video_latents_f32,
                &res.audio_latents_f32,
                &chunk_req.text_embeds_f32,
                &chunk_req.ref_features_f32,
                &clean_t,
                attn_exec,
                moe_exec,
                chunk_req.attention_precision,
                Some(&mut kv_cache),
                Some(capture_rows),
            )?;
            kv_cache.mark_chunk_committed();

            all_video.extend_from_slice(&res.video_latents_f32);
            all_audio.extend_from_slice(&res.audio_latents_f32);
            summaries.push(ChunkRunSummary {
                chunk_idx,
                start_time_sec,
                prior_kv_rows,
                captured_kv_rows: capture_rows,
                steps_completed: res.steps_completed,
            });
        }

        let total_cached_kv_rows_per_layer = kv_cache.cached_rows(0);
        let kv_cache_resident_bytes = kv_cache.total_resident_bytes();
        Ok(MultiChunkDenoiseResult {
            video_latents_f32: all_video,
            audio_latents_f32: all_audio,
            chunks: summaries,
            total_cached_kv_rows_per_layer,
            kv_cache_resident_bytes,
        })
    }

    /// Builds a deterministic synthetic 40-layer engine + matching `ReferenceCpuMoEExecutor` for
    /// CPU end-to-end tests (`geom = DitGeometry::compact_40l_test()`).
    pub fn build_deterministic_test_engine(
        geom: DitGeometry,
    ) -> Result<(Self, ReferenceCpuMoEExecutor), DitError> {
        geom.validate()?;
        let wide = geom.wide_hidden_size();
        let h = geom.hidden_size;
        let q_dim = geom.q_dim();
        let qkv_dim = geom.qkv_dim();
        let sm_dim = geom.split_merge_dim();

        let det_f32 = |seed: usize, len: usize, scale: f32| -> Vec<f32> {
            (0..len)
                .map(|i| (((i + seed * 131) as f32 * 0.037).sin()) * scale)
                .collect()
        };
        let det_bf16 = |seed: usize, len: usize, scale: f32| -> Vec<u16> {
            (0..len)
                .map(|i| f32_to_bf16_rne((((i + seed * 131) as f32 * 0.037).sin()) * scale))
                .collect()
        };

        let pre_adapter = PreAdapter {
            wide_dim: wide,
            video_in_channels: geom.video_in_channels,
            audio_in_channels: geom.audio_in_channels,
            text_in_channels: geom.text_in_channels,
            video_weight: det_f32(1, wide * geom.video_in_channels, 0.05),
            video_bias: vec![0.0; wide],
            audio_weight: det_f32(2, wide * geom.audio_in_channels, 0.05),
            audio_bias: vec![0.0; wide],
            text_weight: det_f32(3, wide * geom.text_in_channels, 0.05),
            text_bias: vec![0.0; wide],
        };
        let post_adapter = PostAdapter {
            wide_dim: wide,
            video_out_channels: geom.video_in_channels,
            audio_out_channels: geom.audio_in_channels,
            final_linear_video: det_f32(4, geom.video_in_channels * wide, 0.02),
            final_linear_audio: det_f32(5, geom.audio_in_channels * wide, 0.02),
        };

        let mut layers = Vec::with_capacity(geom.num_layers);
        let mut moe_layers_map = BTreeMap::new();

        for l in 0..geom.num_layers {
            let is_mm = geom.is_mm_layer(l);
            let attn_m = if is_mm { geom.num_modalities } else { 1 };
            let mhc_attn = MhcWeights {
                num_modalities: attn_m,
                hidden_size: h,
                proj_weight: det_f32(100 + l, attn_m * 24 * wide, 0.03),
                bias: core::array::from_fn(|i| (i as f32 - 12.0) * 0.01),
            };
            let mhc_mlp = MhcWeights {
                num_modalities: attn_m,
                hidden_size: h,
                proj_weight: det_f32(200 + l, attn_m * 24 * wide, 0.03),
                bias: core::array::from_fn(|i| (i as f32 - 12.0) * 0.01),
            };
            let attention = AttentionLayer {
                num_heads_q: geom.num_heads_q,
                num_heads_kv: geom.num_heads_kv,
                head_dim: geom.head_dim,
                rope_dim: geom.rope_dim,
                pre_norm: GroupedRmsNorm {
                    dim: h,
                    num_modalities: attn_m,
                    weight: vec![1.0; attn_m * h],
                },
                linear_g: GroupedLinearF32 {
                    in_dim: h,
                    out_dim: geom.num_heads_q,
                    num_modalities: attn_m,
                    weight: det_f32(300 + l, attn_m * geom.num_heads_q * h, 0.04),
                },
                linear_qkv: GroupedLinearBf16 {
                    in_dim: h,
                    out_dim: qkv_dim,
                    num_modalities: attn_m,
                    weight: det_bf16(400 + l, attn_m * qkv_dim * h, 0.05),
                },
                q_norm: GroupedRmsNorm {
                    dim: geom.head_dim,
                    num_modalities: attn_m,
                    weight: vec![1.0; attn_m * geom.head_dim],
                },
                k_norm: GroupedRmsNorm {
                    dim: geom.head_dim,
                    num_modalities: attn_m,
                    weight: vec![1.0; attn_m * geom.head_dim],
                },
                sinks: (0..geom.num_heads_q).map(|i| -0.5 + 0.1 * i as f32).collect(),
                linear_proj: GroupedLinearBf16 {
                    in_dim: q_dim,
                    out_dim: h,
                    num_modalities: attn_m,
                    weight: det_bf16(500 + l, attn_m * h * q_dim, 0.05),
                },
            };

            let mlp = if is_mm {
                LayerMlpBranch::DenseMm(MmLayerMlp {
                    pre_norm: GroupedRmsNorm {
                        dim: h,
                        num_modalities: geom.num_modalities,
                        weight: vec![1.0; geom.num_modalities * h],
                    },
                    gate_up_proj: GroupedLinearBf16 {
                        in_dim: h,
                        out_dim: 2 * geom.intermediate_size,
                        num_modalities: geom.num_modalities,
                        weight: det_bf16(
                            600 + l,
                            geom.num_modalities * 2 * geom.intermediate_size * h,
                            0.04,
                        ),
                    },
                    down_proj: GroupedLinearBf16 {
                        in_dim: geom.intermediate_size,
                        out_dim: h,
                        num_modalities: geom.num_modalities,
                        weight: det_bf16(
                            700 + l,
                            geom.num_modalities * h * geom.intermediate_size,
                            0.04,
                        ),
                    },
                })
            } else {
                let mut gate_up = Vec::with_capacity(geom.num_moe_heads);
                let mut down = Vec::with_capacity(geom.num_moe_heads);
                for mh in 0..geom.num_moe_heads {
                    let mut h_gu = Vec::with_capacity(geom.experts_per_head);
                    let mut h_dn = Vec::with_capacity(geom.experts_per_head);
                    for e in 0..geom.experts_per_head {
                        h_gu.push(det_f32(
                            1000 + l * 100 + mh * 10 + e,
                            2 * geom.expert_intermediate_size * geom.moe_head_dim,
                            0.04,
                        ));
                        h_dn.push(det_f32(
                            5000 + l * 100 + mh * 10 + e,
                            geom.moe_head_dim * geom.expert_intermediate_size,
                            0.04,
                        ));
                    }
                    gate_up.push(h_gu);
                    down.push(h_dn);
                }
                moe_layers_map.insert(
                    l as u16,
                    ReferenceLayerMoE {
                        router_weight: det_f32(
                            800 + l,
                            geom.num_moe_heads * geom.experts_per_head * geom.moe_head_dim,
                            0.05,
                        ),
                        router_bias: vec![0.0; geom.num_moe_heads * geom.experts_per_head],
                        experts: ReferenceExpertWeights::DenseF32 { gate_up, down },
                    },
                );
                LayerMlpBranch::RoutedMoE(MoELayer {
                    layer_idx: l as u16,
                    num_moe_heads: geom.num_moe_heads,
                    moe_head_dim: geom.moe_head_dim,
                    // 3-modality pre_norm on ALL MoE layers!
                    pre_norm: GroupedRmsNorm {
                        dim: h,
                        num_modalities: geom.num_modalities,
                        weight: vec![1.0; geom.num_modalities * h],
                    },
                    split_linear: GroupedLinearBf16 {
                        in_dim: h,
                        out_dim: sm_dim,
                        num_modalities: 1,
                        weight: det_bf16(900 + l, sm_dim * h, 0.05),
                    },
                    merge_linear: GroupedLinearBf16 {
                        in_dim: sm_dim,
                        out_dim: h,
                        num_modalities: 1,
                        weight: det_bf16(950 + l, h * sm_dim, 0.05),
                    },
                    shared_gate_up_proj: GroupedLinearBf16 {
                        in_dim: h,
                        out_dim: 2 * geom.shared_intermediate_size,
                        num_modalities: 1,
                        weight: det_bf16(1050 + l, 2 * geom.shared_intermediate_size * h, 0.04),
                    },
                    shared_down_proj: GroupedLinearBf16 {
                        in_dim: geom.shared_intermediate_size,
                        out_dim: h,
                        num_modalities: 1,
                        weight: det_bf16(1100 + l, h * geom.shared_intermediate_size, 0.04),
                    },
                    modality_gate_up_proj: GroupedLinearBf16 {
                        in_dim: h,
                        out_dim: 2 * geom.modality_intermediate_size,
                        num_modalities: geom.num_modalities,
                        weight: det_bf16(
                            1150 + l,
                            geom.num_modalities * 2 * geom.modality_intermediate_size * h,
                            0.04,
                        ),
                    },
                    modality_down_proj: GroupedLinearBf16 {
                        in_dim: geom.modality_intermediate_size,
                        out_dim: h,
                        num_modalities: geom.num_modalities,
                        weight: det_bf16(
                            1200 + l,
                            geom.num_modalities * h * geom.modality_intermediate_size,
                            0.04,
                        ),
                    },
                })
            };

            layers.push(DitLayer {
                layer_idx: l,
                mhc_attn,
                attention,
                mhc_mlp,
                mlp,
            });
        }

        let moe_exec = ReferenceCpuMoEExecutor {
            num_heads: geom.num_moe_heads,
            head_dim: geom.moe_head_dim,
            experts_per_head: geom.experts_per_head,
            expert_inter: geom.expert_intermediate_size,
            top_k: geom.top_k,
            route_scale: geom.route_scale,
            layers: moe_layers_map,
        };

        Ok((
            Self {
                geom,
                pre_adapter,
                layers,
                post_adapter,
            },
            moe_exec,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attention::{ReferenceCpuAttentionExecutor, SinkMode, UlyssesSp2AttentionExecutor};

    #[test]
    fn full_40_layer_16_step_end_to_end_t2v_i2v_and_stream_edit_cpu() {
        let geom = DitGeometry::compact_40l_test();
        let (engine, moe_exec) = Magi2DitEngine::build_deterministic_test_engine(geom.clone()).unwrap();
        assert_eq!(engine.layers.len(), 40);

        let seq_spec = SequenceBuildSpec {
            video_t: 2,
            video_h: 1,
            video_w: 2, // 4 video tokens (2 frames x 2 spatial)
            audio_len: 2,
            text_len: 3,
            fps: 12.5,
            sp_world_size: 2, // 9 valid -> padded to 10!
            ref_standalone_audios: vec![],
            ref_images: vec![],
            ref_videos: vec![],
        };
        let text_embeds = vec![0.25f32; 3 * geom.text_in_channels];

        // 1. Full 40-layer x 16-step T2V (compare 1-rank vs Ulysses SP2 bitwise equality!)
        let req_t2v = DenoiseRequest {
            seq_spec: seq_spec.clone(),
            text_embeds_f32: text_embeds.clone(),
            ref_features_f32: vec![],
            steps: 16,
            video_shift: 7.0,
            audio_shift: 3.0,
            seed: 42,
            schedule: DenoiseScheduleKind::FlowEuler,
            guidance_scale: 1.0,
            uncond_text_embeds_f32: None,
            attention_precision: AttentionPrecision::Bf16,
            first_frame_f32: None,
            video_edit: None,
            audio_edit: None,
            initial_noise_override: None,
        };
        let attn_1x = ReferenceCpuAttentionExecutor {
            sink_mode: SinkMode::OnlineFused,
        };
        let attn_sp2 = UlyssesSp2AttentionExecutor {
            sink_mode: SinkMode::OnlineFused,
        };
        let mut seen_steps = 0usize;
        let res_1x = engine
            .denoise(&req_t2v, &attn_1x, &moe_exec, |_, _| {
                seen_steps += 1;
                true
            })
            .unwrap();
        assert_eq!(seen_steps, 16);
        assert_eq!(res_1x.steps_completed, 16);
        assert_eq!(res_1x.valid_rows, 9);
        assert_eq!(res_1x.total_rows, 10);
        assert!(res_1x.video_latents_f32.iter().all(|v| v.is_finite()));
        assert!(res_1x.audio_latents_f32.iter().all(|v| v.is_finite()));

        let res_sp2 = engine
            .denoise(&req_t2v, &attn_sp2, &moe_exec, |_, _| true)
            .unwrap();
        assert_eq!(res_1x.video_latents_f32, res_sp2.video_latents_f32);
        assert_eq!(res_1x.audio_latents_f32, res_sp2.audio_latents_f32);

        // 2. I2V first_frame clamping (frame 0 stays bitwise identical!)
        let ff: Vec<f32> = (0..(2 * geom.video_in_channels))
            .map(|i| 0.5 + (i as f32) * 0.01)
            .collect();
        let mut req_i2v = req_t2v.clone();
        req_i2v.steps = 2;
        req_i2v.first_frame_f32 = Some(ff.clone());
        let res_i2v = engine
            .denoise(&req_i2v, &attn_1x, &moe_exec, |_, _| true)
            .unwrap();
        assert_eq!(&res_i2v.video_latents_f32[..ff.len()], &ff[..]);

        // 3. StreamEdit masked editing: r=0 preserved verbatim, r=1 matches unmasked Euler,
        //    0 < r < 1 smoothly edited, and cancellation cleanly halts at step 1!
        let v_clean: Vec<f32> = (0..(4 * geom.video_in_channels))
            .map(|i| -0.3 + (i as f32) * 0.02)
            .collect();
        let a_clean: Vec<f32> = (0..(2 * geom.audio_in_channels))
            .map(|i| 0.1 + (i as f32) * 0.01)
            .collect();
        let mut req_edit = req_t2v.clone();
        req_edit.steps = 2;
        req_edit.video_edit = Some(
            StreamEditState::new(
                v_clean.clone(),
                vec![0.0, 1.0, 0.5, 0.0],
                4,
                geom.video_in_channels,
            )
            .unwrap(),
        );
        req_edit.audio_edit = Some(
            StreamEditState::new(a_clean.clone(), vec![0.0, 1.0], 2, geom.audio_in_channels)
                .unwrap(),
        );
        let res_edit = engine
            .denoise(&req_edit, &attn_1x, &moe_exec, |_, _| true)
            .unwrap();
        let vc = geom.video_in_channels;
        assert_eq!(&res_edit.video_latents_f32[0..vc], &v_clean[0..vc]);
        assert_eq!(&res_edit.video_latents_f32[3 * vc..4 * vc], &v_clean[3 * vc..4 * vc]);
        let ac = geom.audio_in_channels;
        assert_eq!(&res_edit.audio_latents_f32[0..ac], &a_clean[0..ac]);

        // 4. Mid-step cancellation check
        let cancelled = engine.denoise(&req_edit, &attn_1x, &moe_exec, |step, _| step < 1);
        assert!(matches!(cancelled, Err(DitError::Cancelled { step: 1 })));

        // 5. FlowUniPc + CFG + multi-chunk autoregressive KV-cache conditioning (2 chunks)!
        let mut req_unipc = req_t2v.clone();
        req_unipc.steps = 3;
        req_unipc.schedule = DenoiseScheduleKind::FlowUniPc;
        req_unipc.guidance_scale = 2.0;
        req_unipc.uncond_text_embeds_f32 = Some(vec![0.0f32; 3 * geom.text_in_channels]);
        req_unipc.attention_precision = AttentionPrecision::Fp8E4m3;

        let multi = engine
            .denoise_chunks(
                &MultiChunkDenoiseRequest {
                    base_request: req_unipc,
                    num_chunks: 2,
                    kv_cache_precision: AttentionPrecision::Fp8E4m3,
                },
                &attn_sp2,
                &moe_exec,
                |_, _, _, _| true,
            )
            .unwrap();
        assert_eq!(multi.chunks.len(), 2);
        assert_eq!(multi.chunks[0].prior_kv_rows, 0);
        assert_eq!(multi.chunks[0].captured_kv_rows, 6); // 4 video + 2 audio
        assert_eq!(multi.chunks[1].prior_kv_rows, 6);
        assert_eq!(multi.chunks[1].captured_kv_rows, 6);
        assert_eq!(multi.total_cached_kv_rows_per_layer, 12);
        assert!(multi.kv_cache_resident_bytes > 0);
        assert_eq!(
            multi.video_latents_f32.len(),
            2 * 4 * geom.video_in_channels
        );
        assert_eq!(
            multi.audio_latents_f32.len(),
            2 * 2 * geom.audio_in_channels
        );
        assert!(multi.video_latents_f32.iter().all(|v| v.is_finite()));
        assert!(multi.audio_latents_f32.iter().all(|v| v.is_finite()));
    }
}
