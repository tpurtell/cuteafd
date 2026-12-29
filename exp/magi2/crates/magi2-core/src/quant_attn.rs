//! Runtime-configurable Blackwell Attention Precision (`Bf16 | Fp8E4m3 | Nvfp4`),
//! Smooth-K channel-mean preprocessing + exact attention-sink shift, and CPU reference
//! FP8 E4M3FN (`K128` / configurable block size) & NVFP4 (`E2M1` + `UE4M3` block-16)
//! Q/K/V wire codecs matching `exp/magi2/native/cuda/magi2_quant_attn.cu` verbatim.

use crate::oracle_math::{
    bf16_to_f32, decode_e2m1, decode_e4m3fn, encode_e2m1_rne_sat, encode_ue4m3fn_rne_sat,
    f32_to_bf16_rne, is_valid_ue4m3_scale,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub const QUANT_ATTN_ABI_VERSION: u32 = 1;
pub const FP8_DEFAULT_BLOCK_SIZE: usize = 128;
pub const NVFP4_ATTN_GROUP_SIZE: usize = 16;

#[derive(Debug, Error)]
pub enum QuantAttnError {
    #[error("invalid quantized attention argument: {0}")]
    InvalidArg(String),
    #[error("shape mismatch: {0}")]
    ShapeMismatch(String),
    #[error("invalid UE4M3 scale byte 0x{0:02x}")]
    InvalidUe4m3Scale(u8),
}

/// Runtime-selectable Q/K/V transport & attention precision (no recompile required).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum AttentionPrecision {
    /// Baseline BF16 Q/K/V transport & attention (`2.0 B/elem`).
    #[default]
    Bf16,
    /// SageAttention2++ Smooth-K + per-block FP8 E4M3FN (`~1.03125 B/elem` at K128 -> `~1.94x` wire cut).
    #[serde(rename = "fp8_e4m3", alias = "fp8", alias = "fp8_e4m3fn")]
    Fp8E4m3,
    /// Blackwell NVFP4 (`E2M1` + `UE4M3` block-16 + per-head FP32 outer `d`, `0.59375 B/elem` -> `3.37x` wire cut).
    #[serde(alias = "fp4")]
    Nvfp4,
}

impl AttentionPrecision {
    pub const fn abi_code(self) -> u32 {
        match self {
            Self::Bf16 => 0,
            Self::Fp8E4m3 => 1,
            Self::Nvfp4 => 2,
        }
    }

    pub fn parse_str(s: &str) -> Result<Self, QuantAttnError> {
        match s.to_ascii_lowercase().as_str() {
            "bf16" | "bfloat16" => Ok(Self::Bf16),
            "fp8" | "fp8_e4m3" | "fp8_e4m3fn" | "sage" | "sage2" | "sage2pp" => Ok(Self::Fp8E4m3),
            "nvfp4" | "fp4" => Ok(Self::Nvfp4),
            other => Err(QuantAttnError::InvalidArg(format!(
                "unsupported attention_precision {other:?} (expected bf16, fp8_e4m3, or nvfp4)"
            ))),
        }
    }

    /// Exact wire payload bytes for a `[rows, num_heads, head_dim]` tensor under this precision
    /// (excluding optional Smooth-K channel mean vector `[num_heads, head_dim]` FP32 amortized over seq).
    pub fn wire_bytes(
        self,
        rows: usize,
        num_heads: usize,
        head_dim: usize,
        fp8_block_size: usize,
    ) -> Result<u64, QuantAttnError> {
        let elems = (rows as u64)
            .checked_mul(num_heads as u64)
            .and_then(|v| v.checked_mul(head_dim as u64))
            .ok_or_else(|| QuantAttnError::InvalidArg("wire_bytes overflow".into()))?;
        match self {
            Self::Bf16 => elems
                .checked_mul(2)
                .ok_or_else(|| QuantAttnError::InvalidArg("bf16 wire_bytes overflow".into())),
            Self::Fp8E4m3 => {
                if fp8_block_size == 0 || head_dim % fp8_block_size != 0 {
                    return Err(QuantAttnError::InvalidArg(format!(
                        "head_dim={head_dim} not divisible by fp8_block_size={fp8_block_size}"
                    )));
                }
                let scales = (rows as u64) * (num_heads as u64) * ((head_dim / fp8_block_size) as u64);
                Ok(elems + scales * 4)
            }
            Self::Nvfp4 => {
                if head_dim % NVFP4_ATTN_GROUP_SIZE != 0 {
                    return Err(QuantAttnError::InvalidArg(format!(
                        "head_dim={head_dim} not divisible by {NVFP4_ATTN_GROUP_SIZE}"
                    )));
                }
                let packed_q = elems / 2;
                let block_scales = elems / (NVFP4_ATTN_GROUP_SIZE as u64);
                let outer_scales = (rows as u64) * (num_heads as u64) * 4;
                Ok(packed_q + block_scales + outer_scales)
            }
        }
    }

    /// Compression ratio relative to BF16 (`>= 1.0`).
    pub fn compression_vs_bf16(self, head_dim: usize, fp8_block_size: usize) -> f64 {
        let bf16 = (head_dim * 2) as f64;
        match self {
            Self::Bf16 => 1.0,
            Self::Fp8E4m3 => {
                let blk = fp8_block_size.max(1);
                let blocks = (head_dim / blk).max(1) as f64;
                bf16 / (head_dim as f64 + blocks * 4.0)
            }
            Self::Nvfp4 => {
                let groups = (head_dim / NVFP4_ATTN_GROUP_SIZE).max(1) as f64;
                bf16 / ((head_dim as f64) * 0.5 + groups + 4.0)
            }
        }
    }
}

/// Signed `float8_e4m3fn` IEEE RNE-sat encoder (`[-448.0, 448.0]`).
#[inline]
pub fn encode_fp8_e4m3fn_rne_sat(x: f32) -> u8 {
    if !x.is_finite() || x == 0.0 {
        return 0;
    }
    let mag = encode_ue4m3fn_rne_sat(x.abs());
    if mag == 0 {
        0
    } else if x.is_sign_negative() {
        mag | 0x80
    } else {
        mag
    }
}

/// Computes Smooth-K per-head channel mean `[num_heads, head_dim]` FP32 over `0..valid_rows`.
pub fn compute_smooth_k_mean_bf16(
    k_bf16: &[u16],
    rows: usize,
    valid_rows: usize,
    num_heads: usize,
    head_dim: usize,
) -> Result<Vec<f32>, QuantAttnError> {
    let hd = num_heads * head_dim;
    if valid_rows > rows || k_bf16.len() != rows * hd {
        return Err(QuantAttnError::ShapeMismatch(
            "compute_smooth_k_mean_bf16 shape mismatch".into(),
        ));
    }
    let mut mean = vec![0.0f32; hd];
    if valid_rows == 0 {
        return Ok(mean);
    }
    for r in 0..valid_rows {
        let row_slice = &k_bf16[r * hd..(r + 1) * hd];
        for i in 0..hd {
            mean[i] += bf16_to_f32(row_slice[i]);
        }
    }
    let denom = valid_rows as f32;
    for m in &mut mean {
        *m /= denom;
    }
    Ok(mean)
}

/// Computes exact Smooth-K shifted per-token sinks `[rows, num_heads_q]` FP32:
/// `sinks_eff[t, h_q] = sinks[h_q] - (Q[t, h_q] . k_mean[h_q / group]) / sqrt(head_dim)`.
pub fn compute_smooth_k_sink_shift_f32(
    q_bf16: &[u16],
    k_mean_f32: &[f32],
    sinks_f32: &[f32],
    rows: usize,
    valid_rows: usize,
    num_heads_q: usize,
    num_heads_kv: usize,
    head_dim: usize,
) -> Result<Vec<f32>, QuantAttnError> {
    if valid_rows > rows
        || num_heads_kv == 0
        || num_heads_q % num_heads_kv != 0
        || q_bf16.len() != rows * num_heads_q * head_dim
        || k_mean_f32.len() != num_heads_kv * head_dim
        || sinks_f32.len() != num_heads_q
    {
        return Err(QuantAttnError::ShapeMismatch(
            "compute_smooth_k_sink_shift_f32 shape mismatch".into(),
        ));
    }
    let group = num_heads_q / num_heads_kv;
    let inv_sqrt_d = (head_dim as f32).sqrt().recip();
    let mut eff = vec![0.0f32; rows * num_heads_q];
    for r in 0..valid_rows {
        for hq in 0..num_heads_q {
            let hkv = hq / group;
            let q_base = (r * num_heads_q + hq) * head_dim;
            let km_base = hkv * head_dim;
            let mut dot = 0.0f32;
            for d in 0..head_dim {
                dot += bf16_to_f32(q_bf16[q_base + d]) * k_mean_f32[km_base + d];
            }
            eff[r * num_heads_q + hq] = sinks_f32[hq] - dot * inv_sqrt_d;
        }
    }
    Ok(eff)
}

#[derive(Debug, Clone)]
pub struct Fp8PackedQkv {
    pub data_fp8: Vec<u8>,
    pub scales_f32: Vec<f32>,
    pub rows: usize,
    pub valid_rows: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub block_size: usize,
}

impl Fp8PackedQkv {
    pub fn wire_bytes(&self) -> u64 {
        (self.data_fp8.len() + self.scales_f32.len() * 4) as u64
    }
}

pub fn quantize_qkv_fp8_e4m3_bf16(
    src_bf16: &[u16],
    channel_mean_f32: Option<&[f32]>,
    rows: usize,
    valid_rows: usize,
    num_heads: usize,
    head_dim: usize,
    block_size: usize,
) -> Result<Fp8PackedQkv, QuantAttnError> {
    if valid_rows > rows
        || block_size == 0
        || head_dim == 0
        || head_dim % block_size != 0
        || src_bf16.len() != rows * num_heads * head_dim
    {
        return Err(QuantAttnError::ShapeMismatch(
            "quantize_qkv_fp8_e4m3_bf16 invalid shape".into(),
        ));
    }
    if let Some(m) = channel_mean_f32 {
        if m.len() != num_heads * head_dim {
            return Err(QuantAttnError::ShapeMismatch(
                "channel_mean_f32 len mismatch".into(),
            ));
        }
    }
    let blocks_per_head = head_dim / block_size;
    let mut data_fp8 = vec![0u8; src_bf16.len()];
    let mut scales_f32 = vec![0.0f32; rows * num_heads * blocks_per_head];

    for r in 0..valid_rows {
        for h in 0..num_heads {
            let rh = r * num_heads + h;
            let elem_rh = rh * head_dim;
            let mean_h = h * head_dim;
            for blk in 0..blocks_per_head {
                let d0 = blk * block_size;
                let mut max_abs = 0.0f32;
                for i in 0..block_size {
                    let mut v = bf16_to_f32(src_bf16[elem_rh + d0 + i]);
                    if let Some(m) = channel_mean_f32 {
                        v -= m[mean_h + d0 + i];
                    }
                    max_abs = max_abs.max(v.abs());
                }
                let scale = max_abs / 448.0f32;
                scales_f32[rh * blocks_per_head + blk] = scale;
                if scale > 0.0 {
                    for i in 0..block_size {
                        let mut v = bf16_to_f32(src_bf16[elem_rh + d0 + i]);
                        if let Some(m) = channel_mean_f32 {
                            v -= m[mean_h + d0 + i];
                        }
                        data_fp8[elem_rh + d0 + i] = encode_fp8_e4m3fn_rne_sat(v / scale);
                    }
                }
            }
        }
    }

    Ok(Fp8PackedQkv {
        data_fp8,
        scales_f32,
        rows,
        valid_rows,
        num_heads,
        head_dim,
        block_size,
    })
}

pub fn dequantize_qkv_fp8_e4m3_bf16(
    packed: &Fp8PackedQkv,
    channel_mean_f32: Option<&[f32]>,
) -> Result<Vec<u16>, QuantAttnError> {
    if let Some(m) = channel_mean_f32 {
        if m.len() != packed.num_heads * packed.head_dim {
            return Err(QuantAttnError::ShapeMismatch(
                "channel_mean_f32 len mismatch".into(),
            ));
        }
    }
    let blocks_per_head = packed.head_dim / packed.block_size;
    let mut out = vec![0u16; packed.rows * packed.num_heads * packed.head_dim];
    for r in 0..packed.valid_rows {
        for h in 0..packed.num_heads {
            let rh = r * packed.num_heads + h;
            let elem_rh = rh * packed.head_dim;
            let mean_h = h * packed.head_dim;
            for blk in 0..blocks_per_head {
                let scale = packed.scales_f32[rh * blocks_per_head + blk];
                let d0 = blk * packed.block_size;
                for i in 0..packed.block_size {
                    let mut v = decode_e4m3fn(packed.data_fp8[elem_rh + d0 + i]) * scale;
                    if let Some(m) = channel_mean_f32 {
                        v += m[mean_h + d0 + i];
                    }
                    out[elem_rh + d0 + i] = f32_to_bf16_rne(v);
                }
            }
        }
    }
    Ok(out)
}

#[derive(Debug, Clone)]
pub struct Nvfp4PackedQkv {
    pub data_nvfp4: Vec<u8>,
    pub block_scales_ue4m3: Vec<u8>,
    pub outer_scales_f32: Vec<f32>,
    pub rows: usize,
    pub valid_rows: usize,
    pub num_heads: usize,
    pub head_dim: usize,
}

impl Nvfp4PackedQkv {
    pub fn wire_bytes(&self) -> u64 {
        (self.data_nvfp4.len() + self.block_scales_ue4m3.len() + self.outer_scales_f32.len() * 4)
            as u64
    }
}

pub fn quantize_qkv_nvfp4_bf16(
    src_bf16: &[u16],
    channel_mean_f32: Option<&[f32]>,
    rows: usize,
    valid_rows: usize,
    num_heads: usize,
    head_dim: usize,
) -> Result<Nvfp4PackedQkv, QuantAttnError> {
    if valid_rows > rows
        || head_dim == 0
        || head_dim % NVFP4_ATTN_GROUP_SIZE != 0
        || src_bf16.len() != rows * num_heads * head_dim
    {
        return Err(QuantAttnError::ShapeMismatch(
            "quantize_qkv_nvfp4_bf16 invalid shape".into(),
        ));
    }
    if let Some(m) = channel_mean_f32 {
        if m.len() != num_heads * head_dim {
            return Err(QuantAttnError::ShapeMismatch(
                "channel_mean_f32 len mismatch".into(),
            ));
        }
    }
    let num_groups = head_dim / NVFP4_ATTN_GROUP_SIZE;
    let half_dim = head_dim / 2;
    let mut data_nvfp4 = vec![0u8; rows * num_heads * half_dim];
    let mut block_scales_ue4m3 = vec![0u8; rows * num_heads * num_groups];
    let mut outer_scales_f32 = vec![0.0f32; rows * num_heads];
    let min_d = 2.0f32.powi(-126);

    for r in 0..valid_rows {
        for h in 0..num_heads {
            let rh = r * num_heads + h;
            let elem_rh = rh * head_dim;
            let mean_h = h * head_dim;

            let mut row_max = 0.0f32;
            for d in 0..head_dim {
                let mut v = bf16_to_f32(src_bf16[elem_rh + d]);
                if let Some(m) = channel_mean_f32 {
                    v -= m[mean_h + d];
                }
                row_max = row_max.max(v.abs());
            }
            let d_outer = (row_max / 2688.0f32).max(min_d);
            outer_scales_f32[rh] = d_outer;

            for g in 0..num_groups {
                let d0 = g * NVFP4_ATTN_GROUP_SIZE;
                let mut bmax = 0.0f32;
                for i in 0..NVFP4_ATTN_GROUP_SIZE {
                    let mut v = bf16_to_f32(src_bf16[elem_rh + d0 + i]);
                    if let Some(m) = channel_mean_f32 {
                        v -= m[mean_h + d0 + i];
                    }
                    bmax = bmax.max(v.abs());
                }
                let s_raw = ((bmax / d_outer) / 6.0f32).min(448.0f32);
                let s_byte = encode_ue4m3fn_rne_sat(s_raw);
                block_scales_ue4m3[rh * num_groups + g] = s_byte;
                let s_val = decode_e4m3fn(s_byte);
                if s_byte == 0 || s_val == 0.0 {
                    continue;
                }
                for pair in 0..(NVFP4_ATTN_GROUP_SIZE / 2) {
                    let d_even = d0 + pair * 2;
                    let mut v0 = bf16_to_f32(src_bf16[elem_rh + d_even]);
                    let mut v1 = bf16_to_f32(src_bf16[elem_rh + d_even + 1]);
                    if let Some(m) = channel_mean_f32 {
                        v0 -= m[mean_h + d_even];
                        v1 -= m[mean_h + d_even + 1];
                    }
                    let n0 = encode_e2m1_rne_sat((v0 / d_outer) / s_val);
                    let n1 = encode_e2m1_rne_sat((v1 / d_outer) / s_val);
                    data_nvfp4[rh * half_dim + (d_even / 2)] = n0 | (n1 << 4);
                }
            }
        }
    }

    Ok(Nvfp4PackedQkv {
        data_nvfp4,
        block_scales_ue4m3,
        outer_scales_f32,
        rows,
        valid_rows,
        num_heads,
        head_dim,
    })
}

pub fn dequantize_qkv_nvfp4_bf16(
    packed: &Nvfp4PackedQkv,
    channel_mean_f32: Option<&[f32]>,
) -> Result<Vec<u16>, QuantAttnError> {
    if let Some(m) = channel_mean_f32 {
        if m.len() != packed.num_heads * packed.head_dim {
            return Err(QuantAttnError::ShapeMismatch(
                "channel_mean_f32 len mismatch".into(),
            ));
        }
    }
    let num_groups = packed.head_dim / NVFP4_ATTN_GROUP_SIZE;
    let half_dim = packed.head_dim / 2;
    let mut out = vec![0u16; packed.rows * packed.num_heads * packed.head_dim];

    for r in 0..packed.valid_rows {
        for h in 0..packed.num_heads {
            let rh = r * packed.num_heads + h;
            let elem_rh = rh * packed.head_dim;
            let mean_h = h * packed.head_dim;
            let d_outer = packed.outer_scales_f32[rh];

            for g in 0..num_groups {
                let s_byte = packed.block_scales_ue4m3[rh * num_groups + g];
                if !is_valid_ue4m3_scale(s_byte) {
                    return Err(QuantAttnError::InvalidUe4m3Scale(s_byte));
                }
                let factor = d_outer * decode_e4m3fn(s_byte);
                let d0 = g * NVFP4_ATTN_GROUP_SIZE;
                for pair in 0..(NVFP4_ATTN_GROUP_SIZE / 2) {
                    let d_even = d0 + pair * 2;
                    let byte = packed.data_nvfp4[rh * half_dim + (d_even / 2)];
                    let mut v0 = decode_e2m1(byte & 0x0F) * factor;
                    let mut v1 = decode_e2m1(byte >> 4) * factor;
                    if let Some(m) = channel_mean_f32 {
                        v0 += m[mean_h + d_even];
                        v1 += m[mean_h + d_even + 1];
                    }
                    out[elem_rh + d_even] = f32_to_bf16_rne(v0);
                    out[elem_rh + d_even + 1] = f32_to_bf16_rne(v1);
                }
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cosine_bf16(a: &[u16], b: &[u16]) -> f64 {
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b) {
            let fx = bf16_to_f32(x) as f64;
            let fy = bf16_to_f32(y) as f64;
            dot += fx * fy;
            na += fx * fx;
            nb += fy * fy;
        }
        dot / (na.sqrt() * nb.sqrt())
    }

    #[test]
    fn fp8_smooth_k_and_nvfp4_roundtrips_meet_fidelity_and_compression() {
        let rows = 12usize;
        let valid = 10usize;
        let heads = 4usize;
        let hd = 128usize;

        let mut k = vec![0u16; rows * heads * hd];
        for r in 0..rows {
            for h in 0..heads {
                for d in 0..hd {
                    let dc = ((h * hd + d) as f32 * 0.11).sin() * 6.0;
                    let v = dc + (((r * 13 + h * 7 + d) as f32) * 0.19).cos() * 0.7;
                    k[(r * heads + h) * hd + d] = f32_to_bf16_rne(v);
                }
            }
        }

        let k_mean = compute_smooth_k_mean_bf16(&k, rows, valid, heads, hd).unwrap();
        let fp8 = quantize_qkv_fp8_e4m3_bf16(&k, Some(&k_mean), rows, valid, heads, hd, 128).unwrap();
        let k_fp8_deq = dequantize_qkv_fp8_e4m3_bf16(&fp8, Some(&k_mean)).unwrap();
        assert!(k_fp8_deq[valid * heads * hd..].iter().all(|&b| b == 0));
        let cos_fp8 = cosine_bf16(&k[..valid * heads * hd], &k_fp8_deq[..valid * heads * hd]);
        assert!(cos_fp8 >= 0.9995, "FP8 Smooth-K cos={cos_fp8}");

        let nv4 = quantize_qkv_nvfp4_bf16(&k, Some(&k_mean), rows, valid, heads, hd).unwrap();
        let k_nv4_deq = dequantize_qkv_nvfp4_bf16(&nv4, Some(&k_mean)).unwrap();
        assert!(k_nv4_deq[valid * heads * hd..].iter().all(|&b| b == 0));
        let cos_nv4 = cosine_bf16(&k[..valid * heads * hd], &k_nv4_deq[..valid * heads * hd]);
        assert!(cos_nv4 >= 0.99, "NVFP4 Smooth-K cos={cos_nv4}");

        let bf16_bytes = AttentionPrecision::Bf16.wire_bytes(rows, heads, hd, 128).unwrap();
        assert_eq!(fp8.wire_bytes(), AttentionPrecision::Fp8E4m3.wire_bytes(rows, heads, hd, 128).unwrap());
        assert_eq!(nv4.wire_bytes(), AttentionPrecision::Nvfp4.wire_bytes(rows, heads, hd, 128).unwrap());
        assert!(bf16_bytes as f64 / fp8.wire_bytes() as f64 > 1.93);
        assert!(bf16_bytes as f64 / nv4.wire_bytes() as f64 > 3.35);
    }
}
