//! 4-stream Manifold-Constrained Hyper-Connections (`HyperConnection` / mHC) with both
//! reference unfactored FP32 RMSNorm and algebraic RMS-scale factored tiled projection
//! (`M_tile = 4096`, avoiding `[S, 24576]` FP32 materialization and saving `22.3 GiB` at 227K tok).
//!
//! Math contracts attributed to `SandAI-org/MAGI-2` `inference/model/magi2.py:303-336`
//! (see `exp/magi2/NOTICE`).

use crate::sequence::ForwardContext;
use crate::DitError;
use magi2_core::oracle_math::{
    bf16_to_f32, f32_to_bf16_rne, quantize_bf16_f32, sinkhorn_20_f32,
};

pub const MHC_DEFAULT_TILE_ROWS: usize = 4096;
pub const MHC_RMS_EPS: f32 = 1e-6;

#[derive(Debug, Clone)]
pub struct MhcWeights {
    pub num_modalities: usize,
    pub hidden_size: usize,
    /// Packed FP32 weight `[num_modalities * 24, 4 * hidden_size]`.
    pub proj_weight: Vec<f32>,
    /// Shared FP32 bias `[24]` (always shared across modalities!).
    pub bias: [f32; 24],
}

#[derive(Debug, Clone)]
pub struct MhcPreState {
    /// Mixed branch input `[rows, hidden_size]` BF16.
    pub inp_bf16: Vec<u16>,
    /// `[rows, 4]` BF16.
    pub h_post_bf16: Vec<u16>,
    /// `[rows, 4, 4]` BF16.
    pub h_res_bf16: Vec<u16>,
}

impl MhcWeights {
    pub fn wide_dim(&self) -> usize {
        4 * self.hidden_size
    }

    fn validate_inputs(&self, streams_bf16: &[u16], ctx: &ForwardContext) -> Result<(), DitError> {
        let wide = self.wide_dim();
        if self.proj_weight.len() != self.num_modalities * 24 * wide {
            return Err(DitError::ShapeMismatch(format!(
                "mhc proj_weight len {} != {}*24*{wide}",
                self.proj_weight.len(),
                self.num_modalities
            )));
        }
        if streams_bf16.len() != ctx.total_rows * wide {
            return Err(DitError::ShapeMismatch(format!(
                "mhc streams len {} != {}*{wide}",
                streams_bf16.len(),
                ctx.total_rows
            )));
        }
        Ok(())
    }

    fn modality_for_row(&self, row: usize, ctx: &ForwardContext) -> usize {
        if self.num_modalities <= 1 {
            0
        } else if row < ctx.sizes[0] {
            0
        } else if row < ctx.sizes[0] + ctx.sizes[1] {
            1
        } else {
            2
        }
    }

    /// Reference unfactored `mHC.pre`: materializes FP32 RMSNorm over `[4*C]` before `proj`.
    pub fn pre_reference(
        &self,
        streams_bf16: &[u16],
        ctx: &ForwardContext,
    ) -> Result<MhcPreState, DitError> {
        self.validate_inputs(streams_bf16, ctx)?;
        let rows = ctx.total_rows;
        let hidden = self.hidden_size;
        let wide = self.wide_dim();

        let mut inp_bf16 = vec![0u16; rows * hidden];
        let mut h_post_bf16 = vec![0u16; rows * 4];
        let mut h_res_bf16 = vec![0u16; rows * 16];
        let mut normed = vec![0.0f32; wide];

        for r in 0..rows {
            let s_row = &streams_bf16[r * wide..(r + 1) * wide];
            let mut sq = 0.0f32;
            for &b in s_row {
                let v = bf16_to_f32(b);
                sq += v * v;
            }
            let inv_rms = (sq / (wide as f32) + MHC_RMS_EPS).sqrt().recip();
            for d in 0..wide {
                normed[d] = bf16_to_f32(s_row[d]) * inv_rms;
            }
            let m = self.modality_for_row(r, ctx);
            let w_base = m * 24 * wide;
            let mut logits = [0.0f32; 24];
            for o in 0..24 {
                let w_row = &self.proj_weight[w_base + o * wide..w_base + (o + 1) * wide];
                let mut dot = 0.0f32;
                for d in 0..wide {
                    dot += normed[d] * w_row[d];
                }
                logits[o] = dot + self.bias[o];
            }
            finish_mhc_row(
                s_row,
                &logits,
                hidden,
                &mut inp_bf16[r * hidden..(r + 1) * hidden],
                &mut h_post_bf16[r * 4..(r + 1) * 4],
                &mut h_res_bf16[r * 16..(r + 1) * 16],
            );
        }

        Ok(MhcPreState {
            inp_bf16,
            h_post_bf16,
            h_res_bf16,
        })
    }

    /// Algebraic RMS-scale factored tiled `mHC.pre` (production memory-saving path):
    /// never allocates `[rows, wide]` FP32; processes rows in `tile_rows` tiles, factoring
    /// scalar `alpha_r = rsqrt(mean(s_r^2) + 1e-6)` out of the linear projection!
    pub fn pre_factored(
        &self,
        streams_bf16: &[u16],
        ctx: &ForwardContext,
        tile_rows: usize,
    ) -> Result<MhcPreState, DitError> {
        self.validate_inputs(streams_bf16, ctx)?;
        let tile_rows = tile_rows.max(1);
        let rows = ctx.total_rows;
        let hidden = self.hidden_size;
        let wide = self.wide_dim();

        let mut inp_bf16 = vec![0u16; rows * hidden];
        let mut h_post_bf16 = vec![0u16; rows * 4];
        let mut h_res_bf16 = vec![0u16; rows * 16];

        let mut alpha_tile = vec![0.0f32; tile_rows];
        let mut raw_logits_tile = vec![0.0f32; tile_rows * 24];

        let mut start = 0usize;
        while start < rows {
            let len = (rows - start).min(tile_rows);
            // Pass 1: scalar RMS-inv per row directly from BF16
            for local in 0..len {
                let r = start + local;
                let s_row = &streams_bf16[r * wide..(r + 1) * wide];
                let mut sq = 0.0f32;
                for &b in s_row {
                    let v = bf16_to_f32(b);
                    sq += v * v;
                }
                alpha_tile[local] = (sq / (wide as f32) + MHC_RMS_EPS).sqrt().recip();
            }
            // Pass 2: tiled raw projection s_bf16 @ W_proj^T (no FP32 wide buffer!)
            for local in 0..len {
                let r = start + local;
                let s_row = &streams_bf16[r * wide..(r + 1) * wide];
                let m = self.modality_for_row(r, ctx);
                let w_base = m * 24 * wide;
                for o in 0..24 {
                    let w_row = &self.proj_weight[w_base + o * wide..w_base + (o + 1) * wide];
                    let mut dot = 0.0f32;
                    for d in 0..wide {
                        dot += bf16_to_f32(s_row[d]) * w_row[d];
                    }
                    raw_logits_tile[local * 24 + o] = dot;
                }
            }
            // Pass 3: scale by alpha_r + bias, Sinkhorn-20, pre_mix
            for local in 0..len {
                let r = start + local;
                let s_row = &streams_bf16[r * wide..(r + 1) * wide];
                let alpha = alpha_tile[local];
                let mut logits = [0.0f32; 24];
                for o in 0..24 {
                    logits[o] = raw_logits_tile[local * 24 + o] * alpha + self.bias[o];
                }
                finish_mhc_row(
                    s_row,
                    &logits,
                    hidden,
                    &mut inp_bf16[r * hidden..(r + 1) * hidden],
                    &mut h_post_bf16[r * 4..(r + 1) * 4],
                    &mut h_res_bf16[r * 16..(r + 1) * 16],
                );
            }
            start += len;
        }

        Ok(MhcPreState {
            inp_bf16,
            h_post_bf16,
            h_res_bf16,
        })
    }

    /// Exact `mHC.post`: writes `next_streams` `[rows, 4, hidden]` BF16 from `streams`, `out`,
    /// `h_post`, and `h_res`.
    pub fn post(
        &self,
        streams_bf16: &[u16],
        out_bf16: &[u16],
        pre: &MhcPreState,
    ) -> Result<Vec<u16>, DitError> {
        let hidden = self.hidden_size;
        let wide = self.wide_dim();
        let rows = out_bf16.len() / hidden;
        if streams_bf16.len() != rows * wide
            || out_bf16.len() != rows * hidden
            || pre.h_post_bf16.len() != rows * 4
            || pre.h_res_bf16.len() != rows * 16
        {
            return Err(DitError::ShapeMismatch("mhc post buffer size mismatch".into()));
        }
        let mut next = vec![0u16; rows * wide];
        for r in 0..rows {
            let s_row = &streams_bf16[r * wide..(r + 1) * wide];
            let o_row = &out_bf16[r * hidden..(r + 1) * hidden];
            let hp = &pre.h_post_bf16[r * 4..(r + 1) * 4];
            let hr = &pre.h_res_bf16[r * 16..(r + 1) * 16];
            let dst = &mut next[r * wide..(r + 1) * wide];
            for i in 0..4 {
                let hp_f = bf16_to_f32(hp[i]);
                let hr_f = [
                    bf16_to_f32(hr[i * 4]),
                    bf16_to_f32(hr[i * 4 + 1]),
                    bf16_to_f32(hr[i * 4 + 2]),
                    bf16_to_f32(hr[i * 4 + 3]),
                ];
                for c in 0..hidden {
                    let mut acc = hp_f * bf16_to_f32(o_row[c]);
                    for j in 0..4 {
                        acc += hr_f[j] * bf16_to_f32(s_row[j * hidden + c]);
                    }
                    dst[i * hidden + c] = f32_to_bf16_rne(acc);
                }
            }
        }
        Ok(next)
    }
}

fn finish_mhc_row(
    s_row: &[u16],
    logits: &[f32; 24],
    hidden: usize,
    inp_dst: &mut [u16],
    h_post_dst: &mut [u16],
    h_res_dst: &mut [u16],
) {
    let mut pre_w = [0.0f32; 4];
    for i in 0..4 {
        pre_w[i] = quantize_bf16_f32(1.0 / (1.0 + (-logits[i]).exp()));
        h_post_dst[i] = f32_to_bf16_rne(2.0 / (1.0 + (-logits[4 + i]).exp()));
    }
    let mut res_logits = [0.0f32; 16];
    res_logits.copy_from_slice(&logits[8..24]);
    let m20 = sinkhorn_20_f32(&res_logits);
    for r in 0..4 {
        for c in 0..4 {
            h_res_dst[r * 4 + c] = f32_to_bf16_rne(m20[r][c]);
        }
    }
    for c in 0..hidden {
        let mut acc = 0.0f32;
        for n in 0..4 {
            acc += pre_w[n] * bf16_to_f32(s_row[n * hidden + c]);
        }
        inp_dst[c] = f32_to_bf16_rne(acc);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sequence::Modality;

    #[test]
    fn factored_tiled_mhc_matches_unfactored_reference_across_3_modalities() {
        let hidden = 32usize;
        let mods = vec![
            Modality::Video,
            Modality::Video,
            Modality::Audio,
            Modality::Text,
            Modality::Text,
        ];
        let ctx = ForwardContext::from_modalities(&mods, 5).unwrap();
        let wide = 4 * hidden;
        let mhc = MhcWeights {
            num_modalities: 3,
            hidden_size: hidden,
            proj_weight: (0..(3 * 24 * wide))
                .map(|i| ((i as f32) * 0.037).sin() * 0.08)
                .collect(),
            bias: core::array::from_fn(|i| (i as f32 - 11.5) * 0.03),
        };
        let streams: Vec<u16> = (0..(5 * wide))
            .map(|i| f32_to_bf16_rne(((i as f32) * 0.19).cos() * 2.0))
            .collect();

        let r_ref = mhc.pre_reference(&streams, &ctx).unwrap();
        let r_fac = mhc.pre_factored(&streams, &ctx, 2).unwrap();

        let mut max_diff_inp = 0.0f32;
        for (a, b) in r_ref.inp_bf16.iter().zip(&r_fac.inp_bf16) {
            max_diff_inp = max_diff_inp.max((bf16_to_f32(*a) - bf16_to_f32(*b)).abs());
        }
        assert!(max_diff_inp <= 2e-2, "max_diff_inp={max_diff_inp}");

        let branch_out: Vec<u16> = (0..(5 * hidden))
            .map(|i| f32_to_bf16_rne(((i as f32) * 0.11).sin()))
            .collect();
        let next_ref = mhc.post(&streams, &branch_out, &r_ref).unwrap();
        let next_fac = mhc.post(&streams, &branch_out, &r_fac).unwrap();
        let mut max_diff_post = 0.0f32;
        for (a, b) in next_ref.iter().zip(&next_fac) {
            max_diff_post = max_diff_post.max((bf16_to_f32(*a) - bf16_to_f32(*b)).abs());
        }
        assert!(max_diff_post <= 2e-2, "max_diff_post={max_diff_post}");
    }
}
