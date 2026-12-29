//! Exact MAGI-2 sequence builder, multimodal `_Clock` / `_coords`, partial 4-axis `FourierRope`
//! (`96/128` dims rotated in production, trailing 32 unrotated), `ForwardContext` stable modality
//! permutation (`VIDEO=0, AUDIO=1, TEXT=2`), and `sinusoidal_embedding_1d` time injection.
//!
//! Contracts derived from `SandAI-org/MAGI-2` `inference/pipeline/data_proxy.py` and
//! `inference/model/magi2.py` (see `exp/magi2/NOTICE`).

use crate::DitError;
use magi2_core::oracle_math::f32_to_bf16_rne;

pub const TIME_POS_FPS: f64 = 5.0;
pub const AUDIO_LATENT_FPS: f64 = 43.066;
pub const REFERENCE_VIDEO_FPS: f64 = 12.5;
pub const VAE_TEMPORAL_STRIDE: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum Modality {
    Video = 0,
    Audio = 1,
    Text = 2,
}

/// Stable modality sorting context computed once per local rank slice:
/// `perm[mod_row] = seq_row`, `inv_perm[seq_row] = mod_row`, `sizes = [n_video, n_audio, n_text]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForwardContext {
    pub perm: Vec<usize>,
    pub inv_perm: Vec<usize>,
    pub sizes: [usize; 3],
    pub valid_rows: usize,
    pub total_rows: usize,
}

impl ForwardContext {
    pub fn from_modalities(modalities: &[Modality], valid_rows: usize) -> Result<Self, DitError> {
        let total_rows = modalities.len();
        if valid_rows > total_rows {
            return Err(DitError::InvalidArgument(format!(
                "valid_rows ({valid_rows}) > total_rows ({total_rows})"
            )));
        }
        let mut buckets: [Vec<usize>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for (seq_idx, &m) in modalities.iter().enumerate() {
            buckets[m as usize].push(seq_idx);
        }
        let sizes = [buckets[0].len(), buckets[1].len(), buckets[2].len()];
        let mut perm = Vec::with_capacity(total_rows);
        for b in &buckets {
            perm.extend_from_slice(b);
        }
        let mut inv_perm = vec![0usize; total_rows];
        for (mod_idx, &seq_idx) in perm.iter().enumerate() {
            inv_perm[seq_idx] = mod_idx;
        }
        Ok(Self {
            perm,
            inv_perm,
            sizes,
            valid_rows,
            total_rows,
        })
    }

    pub fn modality_offsets(&self) -> [usize; 4] {
        [
            0,
            self.sizes[0],
            self.sizes[0] + self.sizes[1],
            self.total_rows,
        ]
    }
}

/// Reference item specifications for R2V sequence & coordinate building.
#[derive(Debug, Clone, PartialEq)]
pub struct RefVideoSpec {
    pub latent_t: usize,
    pub latent_h: usize,
    pub latent_w: usize,
    /// Optional paired audio latent count (`audio_parents` track sharing identical `(cursor, t0)` slot!).
    pub paired_audio_len: Option<usize>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RefImageSpec {
    pub latent_h: usize,
    pub latent_w: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SequenceBuildSpec {
    pub video_t: usize,
    pub video_h: usize,
    pub video_w: usize,
    pub audio_len: usize,
    pub text_len: usize,
    pub fps: f64,
    pub sp_world_size: usize,
    pub ref_standalone_audios: Vec<usize>,
    pub ref_images: Vec<RefImageSpec>,
    pub ref_videos: Vec<RefVideoSpec>,
}

/// Complete built sequence layout matching `SandAI-org/MAGI-2` `data_proxy.py`:
/// row order `[video] [audio] [text] [ref_audios] [ref_images] [ref_videos] [pad]`.
#[derive(Debug, Clone)]
pub struct BuiltSequence {
    pub valid_rows: usize,
    pub total_rows: usize,
    pub video_rows: usize,
    pub audio_rows: usize,
    pub text_rows: usize,
    pub modalities: Vec<Modality>,
    /// 10-element FP32 coords per row: `(text_pos, t, h, w, T, H, W, ref_T, ref_H, ref_W)`.
    pub coords: Vec<[f32; 10]>,
    pub ctx: ForwardContext,
}

pub fn video_seconds(latent_t: usize, fps: f64) -> f64 {
    let frames = 1 + (latent_t.saturating_sub(1)) * VAE_TEMPORAL_STRIDE;
    frames as f64 / fps
}

/// Exact `_Clock` & `_coords` sequence layout from `SandAI-org/MAGI-2` `data_proxy.py:72-192`.
pub fn build_sequence(spec: &SequenceBuildSpec) -> Result<BuiltSequence, DitError> {
    build_sequence_with_chunk_offset(spec, 0.0, 0)
}

/// Chunk-aware `_Clock` & `_coords` sequence layout for autoregressive multi-chunk generation:
/// shifts temporal positions by `chunk_time_offset_sec` (in seconds, scaled by `TIME_POS_FPS`)
/// and shifts reference/text cursor indices cleanly for chunk `chunk_idx`.
pub fn build_sequence_with_chunk_offset(
    spec: &SequenceBuildSpec,
    chunk_time_offset_sec: f64,
    chunk_cursor_offset: usize,
) -> Result<BuiltSequence, DitError> {
    if spec.sp_world_size == 0 {
        return Err(DitError::InvalidArgument("sp_world_size must be >= 1".into()));
    }
    if spec.fps <= 0.0 || !spec.fps.is_finite() {
        return Err(DitError::InvalidArgument("fps must be positive finite".into()));
    }
    if !chunk_time_offset_sec.is_finite() || chunk_time_offset_sec < 0.0 {
        return Err(DitError::InvalidArgument(
            "chunk_time_offset_sec must be finite and >= 0".into(),
        ));
    }
    let video_rows = spec.video_t * spec.video_h * spec.video_w;
    let audio_rows = spec.audio_len;
    let text_rows = spec.text_len;

    let gen_vid_sec = video_seconds(spec.video_t, spec.fps);
    let gen_aud_sec = (spec.audio_len as f64) / AUDIO_LATENT_FPS;
    let seconds = gen_vid_sec.max(gen_aud_sec);

    let mut modalities = Vec::new();
    let mut coords: Vec<[f32; 10]> = Vec::new();

    // 1. Generated video tokens (cursor = chunk_cursor_offset)
    let f_t = spec.video_t as f32;
    let f_h = spec.video_h as f32;
    let f_w = spec.video_w as f32;
    for ti in 0..spec.video_t {
        let local_sec = if ti == 0 || spec.video_t <= 1 {
            0.0
        } else {
            let dt = (seconds - 1.0 / spec.fps) / ((spec.video_t - 1) as f64);
            1.0 / spec.fps + dt * (ti as f64 - 0.5)
        };
        let t_pos = ((chunk_time_offset_sec + local_sec) * TIME_POS_FPS) as f32;
        for hi in 0..spec.video_h {
            for wi in 0..spec.video_w {
                modalities.push(Modality::Video);
                coords.push([
                    chunk_cursor_offset as f32,
                    t_pos,
                    hi as f32,
                    wi as f32,
                    f_t,
                    f_h,
                    f_w,
                    f_t,
                    f_h,
                    f_w,
                ]);
            }
        }
    }

    // 2. Generated audio tokens (cursor = chunk_cursor_offset + 1)
    for ai in 0..spec.audio_len {
        let local_sec = if spec.audio_len > 0 {
            (ai as f64 + 0.5) * (seconds / spec.audio_len as f64)
        } else {
            0.0
        };
        let t_pos = ((chunk_time_offset_sec + local_sec) * TIME_POS_FPS) as f32;
        modalities.push(Modality::Audio);
        coords.push([
            (chunk_cursor_offset + 1) as f32,
            t_pos,
            0.0,
            0.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
        ]);
    }

    // 3. Text tokens (cursor = chunk_cursor_offset + 2 .. + L - 1, zero_thw = true)
    for li in 0..spec.text_len {
        modalities.push(Modality::Text);
        coords.push([
            (chunk_cursor_offset + 2 + li) as f32,
            0.0,
            0.0,
            0.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1.0,
        ]);
    }

    // Leave exact 1-step cursor gap before references
    let mut cursor: usize = chunk_cursor_offset + 2 + spec.text_len + 1;
    let mut ref_t0_sec: f64 = chunk_time_offset_sec + seconds + 1.0;

    // 4. Standalone reference audios
    for &a_len in &spec.ref_standalone_audios {
        let dur = (a_len as f64) / AUDIO_LATENT_FPS;
        for ai in 0..a_len {
            let t_pos = ((ref_t0_sec + (ai as f64 + 0.5) * (dur / a_len.max(1) as f64))
                * TIME_POS_FPS) as f32;
            modalities.push(Modality::Audio);
            coords.push([cursor as f32, t_pos, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]);
        }
        cursor += 1;
        ref_t0_sec += dur + 1.0;
    }

    // 5. Reference images (single frame at ref_t0_sec, scaled to generated spatial reference)
    for img in &spec.ref_images {
        let ih = img.latent_h as f32;
        let iw = img.latent_w as f32;
        let t_pos = (ref_t0_sec * TIME_POS_FPS) as f32;
        for hi in 0..img.latent_h {
            for wi in 0..img.latent_w {
                modalities.push(Modality::Video);
                coords.push([
                    cursor as f32,
                    t_pos,
                    hi as f32,
                    wi as f32,
                    1.0,
                    ih,
                    iw,
                    1.0,
                    f_h,
                    f_w,
                ]);
            }
        }
        cursor += 1;
        ref_t0_sec += 1.0;
    }

    // 6. Reference videos (with optional paired audio track sharing EXACT same `(cursor, ref_t0_sec)` slot!)
    for rv in &spec.ref_videos {
        let vid_dur = video_seconds(rv.latent_t, REFERENCE_VIDEO_FPS);
        let aud_dur = rv
            .paired_audio_len
            .map(|n| (n as f64) / AUDIO_LATENT_FPS)
            .unwrap_or(0.0);
        let slot_dur = vid_dur.max(aud_dur);
        let r_t = rv.latent_t as f32;
        let r_h = rv.latent_h as f32;
        let r_w = rv.latent_w as f32;

        if let Some(a_len) = rv.paired_audio_len {
            for ai in 0..a_len {
                let t_pos = ((ref_t0_sec
                    + (ai as f64 + 0.5) * (slot_dur / a_len.max(1) as f64))
                    * TIME_POS_FPS) as f32;
                modalities.push(Modality::Audio);
                coords.push([cursor as f32, t_pos, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]);
            }
        }
        for ti in 0..rv.latent_t {
            let local_sec = if ti == 0 || rv.latent_t <= 1 {
                0.0
            } else {
                let dt = (slot_dur - 1.0 / REFERENCE_VIDEO_FPS) / ((rv.latent_t - 1) as f64);
                1.0 / REFERENCE_VIDEO_FPS + dt * (ti as f64 - 0.5)
            };
            let t_pos = ((ref_t0_sec + local_sec) * TIME_POS_FPS) as f32;
            for hi in 0..rv.latent_h {
                for wi in 0..rv.latent_w {
                    modalities.push(Modality::Video);
                    coords.push([
                        cursor as f32,
                        t_pos,
                        hi as f32,
                        wi as f32,
                        r_t,
                        r_h,
                        r_w,
                        r_t,
                        f_h,
                        f_w,
                    ]);
                }
            }
        }
        cursor += 1;
        ref_t0_sec += slot_dur + 1.0;
    }

    let valid_rows = modalities.len();
    let total_rows = valid_rows.div_ceil(spec.sp_world_size) * spec.sp_world_size;
    // Pad rows carry modality = TEXT and zero coords/time_features.
    for _ in valid_rows..total_rows {
        modalities.push(Modality::Text);
        coords.push([0.0; 10]);
    }

    let ctx = ForwardContext::from_modalities(&modalities, valid_rows)?;
    Ok(BuiltSequence {
        valid_rows,
        total_rows,
        video_rows,
        audio_rows,
        text_rows,
        modalities,
        coords,
        ctx,
    })
}

/// Computes generalized 4-axis `FourierRope` table `[rows, rope_dim]` FP32 (`rope_dim = 96` in
/// full MAGI-2, i.e., `12` bands × `4` axes × `[sin, cos]`).
pub fn compute_rope_table(coords: &[[f32; 10]], rope_dim: usize) -> Result<Vec<f32>, DitError> {
    if rope_dim == 0 || rope_dim % 8 != 0 {
        return Err(DitError::InvalidArgument(format!(
            "rope_dim={rope_dim} must be a positive multiple of 8"
        )));
    }
    let bands = rope_dim / 8;
    let half = rope_dim / 2;
    let mut freqs = Vec::with_capacity(bands);
    for b in 0..bands {
        freqs.push(10_000.0f32.powf(-(b as f32) / (bands as f32)));
    }

    let mut table = vec![0.0f32; coords.len() * rope_dim];
    for (row, c) in coords.iter().enumerate() {
        let scale = |sz: f32, rf: f32| -> f32 {
            if (sz - 1.0).abs() < 1e-6 {
                1.0
            } else {
                (rf - 1.0) / (sz - 1.0)
            }
        };
        let pos = [
            c[0],
            c[1] * scale(c[4], c[7]),
            (c[2] - (c[5] - 1.0) * 0.5) * scale(c[5], c[8]),
            (c[3] - (c[6] - 1.0) * 0.5) * scale(c[6], c[9]),
        ];
        let base = row * rope_dim;
        for ax in 0..4 {
            for b in 0..bands {
                let angle = pos[ax] * freqs[b];
                let idx = ax * bands + b;
                table[base + idx] = angle.sin();
                table[base + half + idx] = angle.cos();
            }
        }
    }
    Ok(table)
}

/// Applies partial `rope_dim / head_dim` RoPE to `[rows, num_heads, head_dim]` FP32 and returns BF16:
/// first `rope_dim` channels rotated, trailing `head_dim - rope_dim` channels copied unrotated!
pub fn apply_partial_rope_bf16(
    qk_f32: &[f32],
    rope_table: &[f32],
    rows: usize,
    num_heads: usize,
    head_dim: usize,
    rope_dim: usize,
) -> Result<Vec<u16>, DitError> {
    if qk_f32.len() != rows * num_heads * head_dim || rope_table.len() != rows * rope_dim {
        return Err(DitError::ShapeMismatch(
            "apply_partial_rope_bf16 input/rope length mismatch".into(),
        ));
    }
    let half = rope_dim / 2;
    let mut out = vec![0u16; qk_f32.len()];
    for r in 0..rows {
        let rope = &rope_table[r * rope_dim..(r + 1) * rope_dim];
        for h in 0..num_heads {
            let base = (r * num_heads + h) * head_dim;
            for i in 0..half {
                let x1 = qk_f32[base + i];
                let x2 = qk_f32[base + half + i];
                let s = rope[i];
                let c = rope[half + i];
                out[base + i] = f32_to_bf16_rne(x1 * c - x2 * s);
                out[base + half + i] = f32_to_bf16_rne(x2 * c + x1 * s);
            }
            for i in rope_dim..head_dim {
                out[base + i] = f32_to_bf16_rne(qk_f32[base + i]);
            }
        }
    }
    Ok(out)
}

/// Exact `sinusoidal_embedding_1d(64, raw_t)` from `data_proxy.py:42-47`:
/// `pos = raw_t * 1000.0`, `freqs[k] = exp(-ln(10000) * k / 32)` for `k=0..32`,
/// returns `[cos(pos*freqs), sin(pos*freqs)]` in BF16 (exact zeros for pad rows `row >= valid_rows`).
pub fn sinusoidal_embedding_1d_64(raw_t: f32) -> [u16; 64] {
    let mut out = [0u16; 64];
    let pos = raw_t * 1000.0;
    let log_step = -(10_000.0f32.ln()) / 32.0;
    for k in 0..32 {
        let freq = (log_step * (k as f32)).exp();
        let angle = pos * freq;
        out[k] = f32_to_bf16_rne(angle.cos());
        out[32 + k] = f32_to_bf16_rne(angle.sin());
    }
    out
}

/// Direct overwrite of channels `0..64` of `hidden_bf16` (`[rows, wide_dim]`) with `sinusoidal_embedding_1d`,
/// zeroing `0..64` on padding rows `row >= valid_rows`.
pub fn overwrite_time_features_bf16(
    hidden_bf16: &mut [u16],
    raw_t_per_row: &[f32],
    rows: usize,
    valid_rows: usize,
    wide_dim: usize,
) -> Result<(), DitError> {
    if wide_dim < 64 || hidden_bf16.len() != rows * wide_dim || raw_t_per_row.len() != rows {
        return Err(DitError::ShapeMismatch(
            "overwrite_time_features_bf16 dimension mismatch".into(),
        ));
    }
    for r in 0..rows {
        let base = r * wide_dim;
        if r >= valid_rows {
            hidden_bf16[base..base + 64].fill(0);
        } else {
            let emb = sinusoidal_embedding_1d_64(raw_t_per_row[r]);
            hidden_bf16[base..base + 64].copy_from_slice(&emb);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use magi2_core::oracle_math::compute_fourier_rope_96;

    #[test]
    fn sequence_clock_coords_and_modality_perm_match_spec() {
        let spec = SequenceBuildSpec {
            video_t: 2,
            video_h: 2,
            video_w: 2, // 8 video
            audio_len: 3,
            text_len: 4,
            fps: 12.5,
            sp_world_size: 2,
            ref_standalone_audios: vec![2],
            ref_images: vec![RefImageSpec {
                latent_h: 1,
                latent_w: 2,
            }],
            ref_videos: vec![RefVideoSpec {
                latent_t: 1,
                latent_h: 1,
                latent_w: 1,
                paired_audio_len: Some(1),
            }],
        };
        let seq = build_sequence(&spec).unwrap();
        // valid = 8 + 3 + 4 + 2 + 2 + (1 + 1) = 21 -> padded to 22 for SP2
        assert_eq!(seq.valid_rows, 21);
        assert_eq!(seq.total_rows, 22);
        // Video count = 8 + 2 (ref img) + 1 (ref vid) = 11
        // Audio count = 3 + 2 (ref aud) + 1 (paired ref vid aud) = 6
        // Text count = 4 + 1 (pad) = 5
        assert_eq!(seq.ctx.sizes, [11, 6, 5]);
        assert_eq!(seq.modalities[21], Modality::Text);

        // Verify exact 1-step cursor gap after text (`2..6` -> ref starts at cursor 7)
        assert_eq!(seq.coords[0][0], 0.0); // video
        assert_eq!(seq.coords[8][0], 1.0); // audio
        assert_eq!(seq.coords[11][0], 2.0); // text[0]
        assert_eq!(seq.coords[14][0], 5.0); // text[3]
        assert_eq!(seq.coords[15][0], 7.0); // ref_standalone_audio[0] (gap at 6!)
        assert_eq!(seq.coords[17][0], 8.0); // ref_image
        // Ref video + paired audio share exact same cursor (9.0)
        assert_eq!(seq.coords[19][0], 9.0);
        assert_eq!(seq.coords[20][0], 9.0);

        // Verify perm & inv_perm are exact inverses
        for i in 0..seq.total_rows {
            assert_eq!(seq.ctx.perm[seq.ctx.inv_perm[i]], i);
            assert_eq!(seq.ctx.inv_perm[seq.ctx.perm[i]], i);
        }

        // Verify generalized compute_rope_table matches core 96-dim oracle
        let rope96 = compute_rope_table(&seq.coords, 96).unwrap();
        let oracle0 = compute_fourier_rope_96(&seq.coords[17]);
        for k in 0..96 {
            assert!((rope96[17 * 96 + k] - oracle0[k]).abs() < 1e-6);
        }
    }
}
