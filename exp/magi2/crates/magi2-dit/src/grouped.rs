//! 3-modality & 1-modality `GroupedLinear`, `GroupedRmsNorm`, and row-chunked `mm_layer` dense
//! SwiGLU MLP (`M_chunk = 8192`, capping `gate_up` scratch at `0.50 GiB`, saving `13.4 GiB`).
//!
//! Contracts derived from `SandAI-org/MAGI-2` `inference/model/magi2.py:78-107`
//! (see `exp/magi2/NOTICE`).

use crate::sequence::ForwardContext;
use crate::DitError;
use magi2_core::oracle_math::{bf16_to_f32, f32_to_bf16_rne, swiglu7_bf16};

pub const RMS_NORM_EPS: f32 = 1e-6;

/// Bias-free `GroupedLinear` with packed BF16 weight `[num_modalities * out_dim, in_dim]`.
#[derive(Debug, Clone)]
pub struct GroupedLinearBf16 {
    pub in_dim: usize,
    pub out_dim: usize,
    pub num_modalities: usize,
    pub weight: Vec<u16>,
}

impl GroupedLinearBf16 {
    pub fn forward(&self, x_bf16: &[u16], ctx: &ForwardContext) -> Result<Vec<u16>, DitError> {
        self.forward_range(x_bf16, ctx, 0, ctx.total_rows)
    }

    /// Executes only rows `[row_start..row_end)` in modality-sorted order (enables row-chunked MLP!).
    pub fn forward_range(
        &self,
        x_bf16: &[u16],
        ctx: &ForwardContext,
        row_start: usize,
        row_end: usize,
    ) -> Result<Vec<u16>, DitError> {
        if self.weight.len() != self.num_modalities * self.out_dim * self.in_dim {
            return Err(DitError::ShapeMismatch("GroupedLinearBf16 weight shape".into()));
        }
        let rows = row_end.saturating_sub(row_start);
        if x_bf16.len() != rows * self.in_dim {
            return Err(DitError::ShapeMismatch(format!(
                "GroupedLinearBf16 input len {} != {rows}*{}",
                x_bf16.len(),
                self.in_dim
            )));
        }
        let offsets = ctx.modality_offsets();
        let mut out = vec![0u16; rows * self.out_dim];
        for local_r in 0..rows {
            let global_r = row_start + local_r;
            let m = if self.num_modalities <= 1 {
                0
            } else if global_r < offsets[1] {
                0
            } else if global_r < offsets[2] {
                1
            } else {
                2
            };
            let x_row = &x_bf16[local_r * self.in_dim..(local_r + 1) * self.in_dim];
            let w_mod = &self.weight
                [m * self.out_dim * self.in_dim..(m + 1) * self.out_dim * self.in_dim];
            let o_row = &mut out[local_r * self.out_dim..(local_r + 1) * self.out_dim];
            for o in 0..self.out_dim {
                let w_row = &w_mod[o * self.in_dim..(o + 1) * self.in_dim];
                let mut acc = 0.0f32;
                for k in 0..self.in_dim {
                    acc += bf16_to_f32(x_row[k]) * bf16_to_f32(w_row[k]);
                }
                o_row[o] = f32_to_bf16_rne(acc);
            }
        }
        Ok(out)
    }
}

/// Bias-free `GroupedLinear` with packed FP32 weight `[num_modalities * out_dim, in_dim]`
/// (used for `attention.linear_g` FP32 output gate!).
#[derive(Debug, Clone)]
pub struct GroupedLinearF32 {
    pub in_dim: usize,
    pub out_dim: usize,
    pub num_modalities: usize,
    pub weight: Vec<f32>,
}

impl GroupedLinearF32 {
    pub fn forward_from_bf16(
        &self,
        x_bf16: &[u16],
        ctx: &ForwardContext,
    ) -> Result<Vec<f32>, DitError> {
        if self.weight.len() != self.num_modalities * self.out_dim * self.in_dim {
            return Err(DitError::ShapeMismatch("GroupedLinearF32 weight shape".into()));
        }
        let rows = ctx.total_rows;
        if x_bf16.len() != rows * self.in_dim {
            return Err(DitError::ShapeMismatch("GroupedLinearF32 input shape".into()));
        }
        let offsets = ctx.modality_offsets();
        let mut out = vec![0.0f32; rows * self.out_dim];
        for r in 0..rows {
            let m = if self.num_modalities <= 1 {
                0
            } else if r < offsets[1] {
                0
            } else if r < offsets[2] {
                1
            } else {
                2
            };
            let x_row = &x_bf16[r * self.in_dim..(r + 1) * self.in_dim];
            let w_mod = &self.weight
                [m * self.out_dim * self.in_dim..(m + 1) * self.out_dim * self.in_dim];
            for o in 0..self.out_dim {
                let w_row = &w_mod[o * self.in_dim..(o + 1) * self.in_dim];
                let mut acc = 0.0f32;
                for k in 0..self.in_dim {
                    acc += bf16_to_f32(x_row[k]) * w_row[k];
                }
                out[r * self.out_dim + o] = acc;
            }
        }
        Ok(out)
    }
}

/// 1-modality or 3-modality RMSNorm with FP32 weights `[num_modalities * dim]`.
#[derive(Debug, Clone)]
pub struct GroupedRmsNorm {
    pub dim: usize,
    pub num_modalities: usize,
    pub weight: Vec<f32>,
}

impl GroupedRmsNorm {
    pub fn forward_bf16(&self, x_bf16: &[u16], ctx: &ForwardContext) -> Result<Vec<u16>, DitError> {
        if self.weight.len() != self.num_modalities * self.dim {
            return Err(DitError::ShapeMismatch("GroupedRmsNorm weight len".into()));
        }
        let rows = ctx.total_rows;
        if x_bf16.len() != rows * self.dim {
            return Err(DitError::ShapeMismatch("GroupedRmsNorm input len".into()));
        }
        let offsets = ctx.modality_offsets();
        let mut out = vec![0u16; x_bf16.len()];
        for r in 0..rows {
            let m = if self.num_modalities <= 1 {
                0
            } else if r < offsets[1] {
                0
            } else if r < offsets[2] {
                1
            } else {
                2
            };
            let x_row = &x_bf16[r * self.dim..(r + 1) * self.dim];
            let w_row = &self.weight[m * self.dim..(m + 1) * self.dim];
            let mut sq = 0.0f32;
            for &b in x_row {
                let v = bf16_to_f32(b);
                sq += v * v;
            }
            let inv = (sq / (self.dim as f32) + RMS_NORM_EPS).sqrt().recip();
            for d in 0..self.dim {
                out[r * self.dim + d] = f32_to_bf16_rne(bf16_to_f32(x_row[d]) * inv * w_row[d]);
            }
        }
        Ok(out)
    }

    /// Per-head FP32 RMSNorm (used for `q_norm` and `k_norm` over `[rows, num_heads, head_dim]`).
    pub fn forward_per_head_f32(
        &self,
        x_bf16: &[u16],
        num_heads: usize,
        ctx: &ForwardContext,
    ) -> Result<Vec<f32>, DitError> {
        if self.weight.len() != self.num_modalities * self.dim {
            return Err(DitError::ShapeMismatch("per-head GroupedRmsNorm weight".into()));
        }
        let rows = ctx.total_rows;
        if x_bf16.len() != rows * num_heads * self.dim {
            return Err(DitError::ShapeMismatch("per-head GroupedRmsNorm input".into()));
        }
        let offsets = ctx.modality_offsets();
        let mut out = vec![0.0f32; x_bf16.len()];
        for r in 0..rows {
            let m = if self.num_modalities <= 1 {
                0
            } else if r < offsets[1] {
                0
            } else if r < offsets[2] {
                1
            } else {
                2
            };
            let w_row = &self.weight[m * self.dim..(m + 1) * self.dim];
            for h in 0..num_heads {
                let base = (r * num_heads + h) * self.dim;
                let mut sq = 0.0f32;
                for d in 0..self.dim {
                    let v = bf16_to_f32(x_bf16[base + d]);
                    sq += v * v;
                }
                let inv = (sq / (self.dim as f32) + RMS_NORM_EPS).sqrt().recip();
                for d in 0..self.dim {
                    out[base + d] = bf16_to_f32(x_bf16[base + d]) * inv * w_row[d];
                }
            }
        }
        Ok(out)
    }
}

/// Applies exact FP32 `swiglu7` across `[rows, 2 * inter_dim]` BF16 -> `[rows, inter_dim]` BF16.
pub fn swiglu7_rows_bf16(gate_up_bf16: &[u16], rows: usize, inter_dim: usize) -> Result<Vec<u16>, DitError> {
    if gate_up_bf16.len() != rows * 2 * inter_dim {
        return Err(DitError::ShapeMismatch("swiglu7_rows_bf16 len".into()));
    }
    let mut out = vec![0u16; rows * inter_dim];
    for r in 0..rows {
        let base = r * 2 * inter_dim;
        for c in 0..inter_dim {
            out[r * inter_dim + c] =
                swiglu7_bf16(gate_up_bf16[base + c], gate_up_bf16[base + inter_dim + c]);
        }
    }
    Ok(out)
}

/// Multimodal boundary dense SwiGLU MLP (`mm_layers = [0, 1, 38, 39]`) with mandatory row-chunking
/// (`M_chunk = 8192` in production, capping `gate_up` BF16 scratch at `0.50 GiB`, saving `13.4 GiB`).
#[derive(Debug, Clone)]
pub struct MmLayerMlp {
    pub pre_norm: GroupedRmsNorm,
    pub gate_up_proj: GroupedLinearBf16,
    pub down_proj: GroupedLinearBf16,
}

impl MmLayerMlp {
    pub fn forward_chunked(
        &self,
        inp_bf16: &[u16],
        ctx: &ForwardContext,
        chunk_rows: usize,
    ) -> Result<Vec<u16>, DitError> {
        let normed = self.pre_norm.forward_bf16(inp_bf16, ctx)?;
        let rows = ctx.total_rows;
        let hidden = self.pre_norm.dim;
        let inter = self.down_proj.in_dim;
        let chunk = chunk_rows.max(1);
        let mut out = vec![0u16; rows * hidden];

        let mut start = 0usize;
        while start < rows {
            let end = (start + chunk).min(rows);
            let n = end - start;
            let x_slice = &normed[start * hidden..end * hidden];
            let gu = self.gate_up_proj.forward_range(x_slice, ctx, start, end)?;
            let act = swiglu7_rows_bf16(&gu, n, inter)?;
            let down = self.down_proj.forward_range(&act, ctx, start, end)?;
            out[start * hidden..end * hidden].copy_from_slice(&down);
            start = end;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sequence::Modality;

    #[test]
    fn row_chunked_mm_mlp_is_bitwise_identical_to_unchunked_across_3_modalities() {
        let hidden = 16usize;
        let inter = 24usize;
        let mods = vec![
            Modality::Video,
            Modality::Video,
            Modality::Video,
            Modality::Audio,
            Modality::Audio,
            Modality::Text,
            Modality::Text,
        ];
        let ctx = ForwardContext::from_modalities(&mods, 7).unwrap();
        let mlp = MmLayerMlp {
            pre_norm: GroupedRmsNorm {
                dim: hidden,
                num_modalities: 3,
                weight: (0..(3 * hidden)).map(|i| 0.8 + (i as f32) * 0.01).collect(),
            },
            gate_up_proj: GroupedLinearBf16 {
                in_dim: hidden,
                out_dim: 2 * inter,
                num_modalities: 3,
                weight: (0..(3 * 2 * inter * hidden))
                    .map(|i| f32_to_bf16_rne(((i as f32) * 0.07).sin() * 0.2))
                    .collect(),
            },
            down_proj: GroupedLinearBf16 {
                in_dim: inter,
                out_dim: hidden,
                num_modalities: 3,
                weight: (0..(3 * hidden * inter))
                    .map(|i| f32_to_bf16_rne(((i as f32) * 0.11).cos() * 0.2))
                    .collect(),
            },
        };
        let inp: Vec<u16> = (0..(7 * hidden))
            .map(|i| f32_to_bf16_rne(((i as f32) * 0.23).sin()))
            .collect();

        let full = mlp.forward_chunked(&inp, &ctx, 100).unwrap();
        let chunked = mlp.forward_chunked(&inp, &ctx, 2).unwrap();
        assert_eq!(full, chunked);
    }
}
