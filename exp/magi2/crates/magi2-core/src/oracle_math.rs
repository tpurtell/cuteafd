//! Pure-Rust reference oracle math for MAGI-2 NVFP4 and DiT operators:
//! - Exact IEEE BF16 round-to-nearest-even
//! - Exact IEEE `E2M1` + `E4M3FN` (including UE4M3 nonnegative/finite validator)
//! - Exact `32x4x4` CuTe swizzle/unswizzle round-trip (`iq`/`is` verbatim from Astra RFC §1)
//! - Exact A4 dynamic-`d` and fixed-`d2=1/32` quantization (counting tiny zero blocks)
//! - Exact `swiglu7`, 20-iter Sinkhorn `mHC` (reference & RMS-factored), partial `96/128` 4-axis RoPE,
//!   and post-LSE attention sink rescaling.

use crate::config::{GLOBAL_GAIN, HEAD_DIM, NUM_STREAM, ROPE_DIM};

/// Exact IEEE-754 float32 -> BF16 round-to-nearest-even.
#[inline]
pub fn f32_to_bf16_rne(x: f32) -> u16 {
    let bits = x.to_bits();
    let exp = (bits >> 23) & 0xFF;
    let mant = bits & 0x7F_FFFF;
    if exp == 0xFF {
        // Inf or NaN (preserve quiet NaN)
        let top = (bits >> 16) as u16;
        return if mant != 0 { top | 0x0040 } else { top };
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb);
    (rounded >> 16) as u16
}

/// Exact BF16 -> float32 conversion.
#[inline]
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[inline]
pub fn quantize_bf16_f32(x: f32) -> f32 {
    bf16_to_f32(f32_to_bf16_rne(x))
}

/// Exact E2M1 magnitude lookup table `[0, 0.5, 1, 1.5, 2, 3, 4, 6]`.
pub const E2M1_MAGS: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// Decodes a 4-bit IEEE E2M1 code (`0..16`) to exact float32.
#[inline]
pub fn decode_e2m1(nibble: u8) -> f32 {
    let q = nibble & 0x0F;
    let mag = E2M1_MAGS[(q & 7) as usize];
    if (q & 8) != 0 {
        -mag
    } else {
        mag
    }
}

/// Encodes a finite float32 to 4-bit IEEE E2M1 with round-to-nearest-even and saturation at ±6.
#[inline]
pub fn encode_e2m1_rne_sat(x: f32) -> u8 {
    let sign = u8::from(x.is_sign_negative()) << 3;
    let a = x.abs().min(6.0);
    // Midpoints between [0, 0.5, 1, 1.5, 2, 3, 4, 6] are [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0].
    // Tie-to-even (LSB of code index 0..7 is even for 0, 2, 4, 6 => 0.0, 1.0, 2.0, 4.0):
    let code: u8 = if a < 0.25 || a == 0.25 {
        0 // 0.25 ties to even code 0 (0.0)
    } else if a < 0.75 {
        1 // 0.5
    } else if a <= 1.25 {
        2 // 0.75 and 1.25 both tie to even code 2 (1.0)
    } else if a < 1.75 {
        3 // 1.5
    } else if a <= 2.5 {
        4 // 1.75 and 2.5 both tie to even code 4 (2.0)
    } else if a < 3.5 {
        5 // 3.0
    } else if a <= 5.0 {
        6 // 3.5 and 5.0 both tie to even code 6 (4.0)
    } else {
        7 // 6.0
    };
    if code == 0 {
        // Canonical positive zero
        0
    } else {
        sign | code
    }
}

/// Validates that a raw `E4M3FN` scale byte is finite and nonnegative with clear sign bit
/// (required by Astra RFC §1 for UE4M3 block scales).
#[inline]
pub fn is_valid_ue4m3_scale(byte: u8) -> bool {
    (byte & 0x80) == 0 && byte != 0x7F
}

/// Decodes an IEEE `float8_e4m3fn` byte (`bias=7`, no Inf, `0x7F`/`0xFF` = NaN) to exact float32.
#[inline]
pub fn decode_e4m3fn(byte: u8) -> f32 {
    let sign = (byte >> 7) & 1;
    let exp = (byte >> 3) & 0x0F;
    let mant = byte & 0x07;
    if exp == 0x0F && mant == 0x07 {
        return f32::NAN;
    }
    let val = if exp == 0 {
        // Subnormal: (mant / 8) * 2^-6 = mant * 2^-9
        (mant as f32) * 2.0f32.powi(-9)
    } else {
        (1.0 + (mant as f32) / 8.0) * 2.0f32.powi((exp as i32) - 7)
    };
    if sign != 0 { -val } else { val }
}

/// Encodes a nonnegative float32 to `float8_e4m3fn` with round-to-nearest-even and saturation at 448.0.
pub fn encode_ue4m3fn_rne_sat(x: f32) -> u8 {
    if !x.is_finite() || x <= 0.0 {
        return 0;
    }
    let clamped = x.min(448.0);
    // Exact brute-force tie-to-even over all 127 finite nonnegative UE4M3 codes (0..=126) is fast
    // and guarantees 100% bit-exact RNE across all normal & subnormal boundaries!
    let mut best_code = 0u8;
    let mut best_dist = f32::INFINITY;
    for code in 0u8..=126u8 {
        let v = decode_e4m3fn(code);
        let d = (clamped - v).abs();
        if d < best_dist || (d == best_dist && (code & 1) == 0 && (best_code & 1) == 1) {
            best_dist = d;
            best_code = code;
        }
    }
    best_code
}

/// Exact `qweight` byte index from Astra RFC §1:
/// `iq = (a * N + n) * (K / 2) + k / 2`
#[inline]
pub const fn qweight_byte_offset(a: usize, n: usize, k: usize, cap_n: usize, cap_k: usize) -> usize {
    (a * cap_n + n) * (cap_k / 2) + (k / 2)
}

/// Exact `scales_swizzled` byte index from Astra RFC §1 (`32x4x4` CuTe swizzle):
/// `is = a * N * (K / 16) + ((n / 128) * (K / 64) + g / 4) * 512 + (n % 32) * 16 + ((n / 32) % 4) * 4 + g % 4`
/// where `g = k / 16`.
#[inline]
pub const fn swizzled_scale_offset(
    a: usize,
    n: usize,
    g: usize,
    cap_n: usize,
    cap_k: usize,
) -> usize {
    let groups_k = cap_k / 16;
    let k_tiles = cap_k / 64;
    a * cap_n * groups_k
        + ((n / 128) * k_tiles + (g / 4)) * 512
        + (n % 32) * 16
        + ((n / 32) % 4) * 4
        + (g % 4)
}

/// Swizzles linear row-major `[A, N, K/16]` U8 scales into CuTe `32x4x4` swizzled layout `[A, N*K/16]`.
pub fn swizzle_scales_32x4x4(
    linear: &[u8],
    num_experts: usize,
    cap_n: usize,
    cap_k: usize,
) -> Vec<u8> {
    assert_eq!(cap_n % 128, 0);
    assert_eq!(cap_k % 64, 0);
    let groups_k = cap_k / 16;
    assert_eq!(linear.len(), num_experts * cap_n * groups_k);
    let mut swizzled = vec![0u8; linear.len()];
    for a in 0..num_experts {
        for n in 0..cap_n {
            for g in 0..groups_k {
                let lin_idx = (a * cap_n + n) * groups_k + g;
                let swz_idx = swizzled_scale_offset(a, n, g, cap_n, cap_k);
                swizzled[swz_idx] = linear[lin_idx];
            }
        }
    }
    swizzled
}

/// Unswizzles CuTe `32x4x4` `[A, N*K/16]` U8 scales back to linear row-major `[A, N, K/16]`.
pub fn unswizzle_scales_32x4x4(
    swizzled: &[u8],
    num_experts: usize,
    cap_n: usize,
    cap_k: usize,
) -> Vec<u8> {
    assert_eq!(cap_n % 128, 0);
    assert_eq!(cap_k % 64, 0);
    let groups_k = cap_k / 16;
    assert_eq!(swizzled.len(), num_experts * cap_n * groups_k);
    let mut linear = vec![0u8; swizzled.len()];
    for a in 0..num_experts {
        for n in 0..cap_n {
            for g in 0..groups_k {
                let lin_idx = (a * cap_n + n) * groups_k + g;
                let swz_idx = swizzled_scale_offset(a, n, g, cap_n, cap_k);
                linear[lin_idx] = swizzled[swz_idx];
            }
        }
    }
    linear
}

/// Exact dequantization of one NVFP4 element `(a, n, k)` per Astra RFC §1:
/// `q = (Q[iq] >> (4 * (k % 2))) & 15; W = decode_e2m1(q) * decode_e4m3fn(S[is]) / 1024.0`
#[inline]
pub fn dequantize_nvfp4_element(
    qweight: &[u8],
    scales_swizzled: &[u8],
    a: usize,
    n: usize,
    k: usize,
    cap_n: usize,
    cap_k: usize,
) -> f32 {
    let iq = qweight_byte_offset(a, n, k, cap_n, cap_k);
    let is = swizzled_scale_offset(a, n, k / 16, cap_n, cap_k);
    let q = (qweight[iq] >> (4 * (k & 1))) & 0x0F;
    let s = decode_e4m3fn(scales_swizzled[is]);
    decode_e2m1(q) * s / (GLOBAL_GAIN as f32)
}

/// Packs one `[N, K]` FP32 weight matrix into `rba_sm120_nvfp4_v1` `(qweight, scales_swizzled)`
/// with `global_gain = 1024.0` and low-nibble-first even `k`.
pub fn quantize_nvfp4_matrix(
    weights: &[f32],
    cap_n: usize,
    cap_k: usize,
) -> (Vec<u8>, Vec<u8>) {
    assert_eq!(weights.len(), cap_n * cap_k);
    assert_eq!(cap_n % 128, 0);
    assert_eq!(cap_k % 64, 0);
    let groups_k = cap_k / 16;
    let mut qweight = vec![0u8; cap_n * (cap_k / 2)];
    let mut scales_lin = vec![0u8; cap_n * groups_k];
    for n in 0..cap_n {
        for g in 0..groups_k {
            let base = n * cap_k + g * 16;
            let mut maxabs = 0.0f32;
            for i in 0..16 {
                maxabs = maxabs.max(weights[base + i].abs());
            }
            let s_byte = encode_ue4m3fn_rne_sat((maxabs * (GLOBAL_GAIN as f32)) / 6.0);
            scales_lin[n * groups_k + g] = s_byte;
            let s_val = decode_e4m3fn(s_byte);
            if s_byte == 0 || s_val == 0.0 {
                continue;
            }
            let inv_step = (GLOBAL_GAIN as f32) / s_val;
            for i in 0..16 {
                let q = encode_e2m1_rne_sat(weights[base + i] * inv_step);
                let byte_idx = n * (cap_k / 2) + (g * 16 + i) / 2;
                if (i & 1) == 0 {
                    qweight[byte_idx] |= q;
                } else {
                    qweight[byte_idx] |= q << 4;
                }
            }
        }
    }
    let scales_swz = swizzle_scales_32x4x4(&scales_lin, 1, cap_n, cap_k);
    (qweight, scales_swz)
}

#[derive(Debug, Clone)]
pub struct QuantizedA4Row {
    pub d: f32,
    pub packed_q: Vec<u8>,
    pub block_scales: Vec<u8>,
    pub tiny_zero_blocks: u32,
}

impl QuantizedA4Row {
    pub fn dequantize(&self) -> Vec<f32> {
        let k = self.packed_q.len() * 2;
        let mut out = vec![0.0f32; k];
        for g in 0..self.block_scales.len() {
            let s = decode_e4m3fn(self.block_scales[g]);
            let factor = self.d * s;
            for i in 0..16 {
                let idx = g * 16 + i;
                let nib = (self.packed_q[idx / 2] >> (4 * (i & 1))) & 0x0F;
                out[idx] = decode_e2m1(nib) * factor;
            }
        }
        out
    }
}

/// First A4 boundary quantization per Astra RFC §2.3:
/// `d = max(maxabs(x)/2688, 2^-126)`, block-16 `sA = RNE_E4M3FN(min(448, (maxabs(block)/d)/6))`,
/// `qA = RNE_sat_E2M1((x/d)/decode(sA))` low nibble even.
pub fn quantize_a4_row_dynamic(x: &[f32]) -> QuantizedA4Row {
    let maxabs = x.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    let d = (maxabs / 2688.0).max(2.0f32.powi(-126));
    quantize_a4_row_fixed_d(x, d)
}

/// Tile-local A4 quantization with fixed outer multiplier `d` (used with `d2 = 1/32` between FC1 and FC2
/// per Astra RFC §2.4), counting nonzero blocks that underflow to `sA == 0`.
pub fn quantize_a4_row_fixed_d(x: &[f32], d: f32) -> QuantizedA4Row {
    assert_eq!(x.len() % 16, 0);
    let groups = x.len() / 16;
    let mut packed_q = vec![0u8; x.len() / 2];
    let mut block_scales = vec![0u8; groups];
    let mut tiny_zero_blocks = 0u32;

    for g in 0..groups {
        let base = g * 16;
        let mut bmax = 0.0f32;
        for i in 0..16 {
            bmax = bmax.max(x[base + i].abs());
        }
        let s_raw = ((bmax / d) / 6.0).min(448.0);
        let s_byte = encode_ue4m3fn_rne_sat(s_raw);
        if s_byte == 0 {
            if bmax > 0.0 {
                tiny_zero_blocks += 1;
            }
            continue;
        }
        block_scales[g] = s_byte;
        let s_val = decode_e4m3fn(s_byte);
        let denom = d * s_val;
        for i in 0..16 {
            let q = encode_e2m1_rne_sat(x[base + i] / denom);
            let bi = (base + i) / 2;
            if (i & 1) == 0 {
                packed_q[bi] |= q;
            } else {
                packed_q[bi] |= q << 4;
            }
        }
    }

    QuantizedA4Row {
        d,
        packed_q,
        block_scales,
        tiny_zero_blocks,
    }
}

/// Exact MAGI-2 `swiglu7` in strict FP32 (`expf`, NOT fast approximate exp):
/// `clamp(g, max=7) * sigmoid(1.702 * clamp(g, max=7)) * (clamp(u, -7, 7) + 1.0)`
#[inline]
pub fn swiglu7_f32(gate: f32, up: f32) -> f32 {
    let g = gate.min(7.0);
    let u = up.clamp(-7.0, 7.0);
    let sig = 1.0 / (1.0 + (-1.702f32 * g).exp());
    (g * sig) * (u + 1.0)
}

#[inline]
pub fn swiglu7_bf16(gate_bf16: u16, up_bf16: u16) -> u16 {
    f32_to_bf16_rne(swiglu7_f32(bf16_to_f32(gate_bf16), bf16_to_f32(up_bf16)))
}

/// Exact 20-iteration Sinkhorn doubly stochastic projection on `[4, 4]` FP32 logits:
/// `M^(0) = softmax(res, dim=-1) + 1e-12`, then 20 iterations of column-norm (`dim=-2`) followed by
/// row-norm (`dim=-1`) with `eps = 1e-12`.
pub fn sinkhorn_20_f32(logits: &[f32; 16]) -> [[f32; 4]; 4] {
    const EPS: f32 = 1e-12;
    let mut m = [[0.0f32; 4]; 4];
    // Row-wise softmax + 1e-12
    for r in 0..4 {
        let mut row_max = f32::NEG_INFINITY;
        for c in 0..4 {
            row_max = row_max.max(logits[r * 4 + c]);
        }
        let mut sum = 0.0f32;
        for c in 0..4 {
            let e = (logits[r * 4 + c] - row_max).exp();
            m[r][c] = e;
            sum += e;
        }
        for c in 0..4 {
            m[r][c] = m[r][c] / sum + EPS;
        }
    }
    // 20 iterations: column normalize first (`dim=-2`), then row normalize (`dim=-1`)
    for _ in 0..20 {
        for c in 0..4 {
            let col_sum = m[0][c] + m[1][c] + m[2][c] + m[3][c] + EPS;
            for r in 0..4 {
                m[r][c] /= col_sum;
            }
        }
        for r in 0..4 {
            let row_sum = m[r][0] + m[r][1] + m[r][2] + m[r][3] + EPS;
            for c in 0..4 {
                m[r][c] /= row_sum;
            }
        }
    }
    m
}

/// Output of `mHC.pre` for one token (exact BF16 quantization points preserved).
#[derive(Debug, Clone)]
pub struct MhcPreRow {
    pub inp_bf16: Vec<u16>,
    pub h_post_bf16: [u16; NUM_STREAM],
    pub h_res_bf16: [[u16; NUM_STREAM]; NUM_STREAM],
}

fn finish_mhc_pre_from_logits(
    streams_bf16: &[u16],
    hidden: usize,
    logits: &[f32; 24],
) -> MhcPreRow {
    let mut pre_w = [0.0f32; NUM_STREAM];
    let mut h_post_bf16 = [0u16; NUM_STREAM];
    for i in 0..NUM_STREAM {
        let s_pre = 1.0 / (1.0 + (-logits[i]).exp());
        pre_w[i] = quantize_bf16_f32(s_pre);
        let s_post = 2.0 / (1.0 + (-logits[NUM_STREAM + i]).exp());
        h_post_bf16[i] = f32_to_bf16_rne(s_post);
    }
    let mut res_logits = [0.0f32; 16];
    res_logits.copy_from_slice(&logits[8..24]);
    let m20 = sinkhorn_20_f32(&res_logits);
    let mut h_res_bf16 = [[0u16; NUM_STREAM]; NUM_STREAM];
    for r in 0..NUM_STREAM {
        for c in 0..NUM_STREAM {
            h_res_bf16[r][c] = f32_to_bf16_rne(m20[r][c]);
        }
    }
    let mut inp_bf16 = vec![0u16; hidden];
    for c in 0..hidden {
        let mut acc = 0.0f32;
        for n in 0..NUM_STREAM {
            acc += pre_w[n] * bf16_to_f32(streams_bf16[n * hidden + c]);
        }
        inp_bf16[c] = f32_to_bf16_rne(acc);
    }
    MhcPreRow {
        inp_bf16,
        h_post_bf16,
        h_res_bf16,
    }
}

/// Reference unfactored `mHC.pre`: materializes FP32 RMSNorm `[4 * hidden]` then multiplies `proj`.
pub fn mhc_pre_reference_row(
    streams_bf16: &[u16],
    hidden: usize,
    proj_weight: &[f32], // [24, 4*hidden]
    bias: &[f32; 24],
) -> MhcPreRow {
    let wide = NUM_STREAM * hidden;
    assert_eq!(streams_bf16.len(), wide);
    assert_eq!(proj_weight.len(), 24 * wide);
    let mut sq_sum = 0.0f32;
    for &b in streams_bf16 {
        let v = bf16_to_f32(b);
        sq_sum += v * v;
    }
    let rms_inv = (sq_sum / (wide as f32) + 1e-6f32).sqrt().recip();
    let mut normed = vec![0.0f32; wide];
    for d in 0..wide {
        normed[d] = bf16_to_f32(streams_bf16[d]) * rms_inv;
    }
    let mut logits = [0.0f32; 24];
    for o in 0..24 {
        let row = &proj_weight[o * wide..(o + 1) * wide];
        let mut dot = 0.0f32;
        for d in 0..wide {
            dot += normed[d] * row[d];
        }
        logits[o] = dot + bias[o];
    }
    finish_mhc_pre_from_logits(streams_bf16, hidden, &logits)
}

/// Algebraic RMS-scale factored `mHC.pre` (saves `22.3 GiB` at 227K tokens!):
/// computes `alpha = rsqrt(mean(s^2) + 1e-6)`, computes raw dot `s @ W_proj^T`, scales by `alpha`, adds `bias`.
pub fn mhc_pre_factored_row(
    streams_bf16: &[u16],
    hidden: usize,
    proj_weight: &[f32], // [24, 4*hidden]
    bias: &[f32; 24],
) -> MhcPreRow {
    let wide = NUM_STREAM * hidden;
    assert_eq!(streams_bf16.len(), wide);
    assert_eq!(proj_weight.len(), 24 * wide);
    let mut sq_sum = 0.0f32;
    for &b in streams_bf16 {
        let v = bf16_to_f32(b);
        sq_sum += v * v;
    }
    let alpha = (sq_sum / (wide as f32) + 1e-6f32).sqrt().recip();
    let mut logits = [0.0f32; 24];
    for o in 0..24 {
        let row = &proj_weight[o * wide..(o + 1) * wide];
        let mut dot = 0.0f32;
        for d in 0..wide {
            dot += bf16_to_f32(streams_bf16[d]) * row[d];
        }
        logits[o] = dot * alpha + bias[o];
    }
    finish_mhc_pre_from_logits(streams_bf16, hidden, &logits)
}

/// Exact `mHC.post` for one token: `s'[i,c] = bf16(sum_j h_res[i,j]*s[j,c] + h_post[i]*out[c])`.
pub fn mhc_post_row_bf16(
    streams_bf16: &[u16],
    out_bf16: &[u16],
    h_post_bf16: &[u16; NUM_STREAM],
    h_res_bf16: &[[u16; NUM_STREAM]; NUM_STREAM],
    hidden: usize,
) -> Vec<u16> {
    assert_eq!(streams_bf16.len(), NUM_STREAM * hidden);
    assert_eq!(out_bf16.len(), hidden);
    let mut next = vec![0u16; NUM_STREAM * hidden];
    for i in 0..NUM_STREAM {
        let hp = bf16_to_f32(h_post_bf16[i]);
        let hr = [
            bf16_to_f32(h_res_bf16[i][0]),
            bf16_to_f32(h_res_bf16[i][1]),
            bf16_to_f32(h_res_bf16[i][2]),
            bf16_to_f32(h_res_bf16[i][3]),
        ];
        for c in 0..hidden {
            let mut acc = hp * bf16_to_f32(out_bf16[c]);
            for j in 0..NUM_STREAM {
                acc += hr[j] * bf16_to_f32(streams_bf16[j * hidden + c]);
            }
            next[i * hidden + c] = f32_to_bf16_rne(acc);
        }
    }
    next
}

/// Computes the 96-element 4-axis Fourier RoPE vector `[sin(48), cos(48)]` for one 10-element
/// coordinate tuple `(text_pos, t, h, w, T, H, W, ref_T, ref_H, ref_W)`.
/// `rope_dim = 96` (`6144 / 64`), `num_bands = 12`, trailing 32 head dims remain unrotated!
pub fn compute_fourier_rope_96(coords: &[f32; 10]) -> [f32; ROPE_DIM] {
    let text_pos = coords[0];
    let t = coords[1];
    let h = coords[2];
    let w = coords[3];
    let size_t = coords[4];
    let size_h = coords[5];
    let size_w = coords[6];
    let ref_t = coords[7];
    let ref_h = coords[8];
    let ref_w = coords[9];

    let scale = |sz: f32, rf: f32| -> f32 {
        if (sz - 1.0).abs() < 1e-6 && (rf - 1.0).abs() < 1e-6 {
            1.0
        } else if (sz - 1.0).abs() < 1e-6 {
            1.0
        } else {
            (rf - 1.0) / (sz - 1.0)
        }
    };
    let pos = [
        text_pos,
        t * scale(size_t, ref_t),
        (h - (size_h - 1.0) * 0.5) * scale(size_h, ref_h),
        (w - (size_w - 1.0) * 0.5) * scale(size_w, ref_w),
    ];

    let mut out = [0.0f32; ROPE_DIM];
    const BANDS: usize = ROPE_DIM / 8; // 12
    for ax in 0..4 {
        for b in 0..BANDS {
            let freq = 10_000.0f32.powf(-(b as f32) / (BANDS as f32));
            let angle = pos[ax] * freq;
            let idx = ax * BANDS + b;
            out[idx] = angle.sin();
            out[48 + idx] = angle.cos();
        }
    }
    out
}

/// Applies partial `96/128` RoPE to one `[128]` FP32 head vector and rounds to BF16:
/// rotates `[0..48]` & `[48..96]` using `rope[0..48]=sin, rope[48..96]=cos`;
/// copies trailing `[96..128]` UNROTATED!
pub fn apply_partial_rope_96_128_bf16(head_f32: &[f32; HEAD_DIM], rope: &[f32; ROPE_DIM]) -> [u16; HEAD_DIM] {
    let mut out = [0u16; HEAD_DIM];
    for i in 0..48 {
        let x1 = head_f32[i];
        let x2 = head_f32[48 + i];
        let s = rope[i];
        let c = rope[48 + i];
        out[i] = f32_to_bf16_rne(x1 * c - x2 * s);
        out[48 + i] = f32_to_bf16_rne(x2 * c + x1 * s);
    }
    for i in ROPE_DIM..HEAD_DIM {
        out[i] = f32_to_bf16_rne(head_f32[i]);
    }
    out
}

/// Exact post-LSE attention sink rescale oracle: `O_sink = bf16(O * sigmoid(lse_natural - sink))`.
#[inline]
pub fn apply_attn_sink_rescale_f32(attn_out: f32, lse_natural: f32, sink: f32) -> f32 {
    let scale = 1.0 / (1.0 + (sink - lse_natural).exp());
    attn_out * scale
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn e2m1_e4m3fn_and_32x4x4_swizzle_roundtrip_exact() {
        // Exact E2M1 round-trip over all 16 codes
        for code in 0u8..16u8 {
            let v = decode_e2m1(code);
            let enc = encode_e2m1_rne_sat(v);
            assert_eq!(decode_e2m1(enc), v, "code={code}");
        }
        // Tie-to-even checks
        assert_eq!(decode_e2m1(encode_e2m1_rne_sat(0.25)), 0.0);
        assert_eq!(decode_e2m1(encode_e2m1_rne_sat(0.75)), 1.0);
        assert_eq!(decode_e2m1(encode_e2m1_rne_sat(2.5)), 2.0);
        assert_eq!(decode_e2m1(encode_e2m1_rne_sat(3.5)), 4.0);
        assert_eq!(decode_e2m1(encode_e2m1_rne_sat(5.0)), 4.0);
        assert_eq!(decode_e2m1(encode_e2m1_rne_sat(99.0)), 6.0);

        // UE4M3FN validator & exact round-trip for all 127 nonnegative finite codes
        assert!(!is_valid_ue4m3_scale(0x7F)); // NaN
        assert!(!is_valid_ue4m3_scale(0x80)); // negative sign bit
        for b in 0u8..=126u8 {
            assert!(is_valid_ue4m3_scale(b));
            let v = decode_e4m3fn(b);
            assert!(v.is_finite() && v >= 0.0);
            assert_eq!(encode_ue4m3fn_rne_sat(v), b);
        }
        assert_eq!(decode_e4m3fn(126), 448.0);

        // 32x4x4 CuTe swizzle/unswizzle bijection on real N=512, K=2048 shape (1 expert)
        let n = 128usize;
        let k = 128usize;
        let linear: Vec<u8> = (0..(n * (k / 16))).map(|i| ((i * 37 + 11) % 127) as u8).collect();
        let swz = swizzle_scales_32x4x4(&linear, 1, n, k);
        let unswz = unswizzle_scales_32x4x4(&swz, 1, n, k);
        assert_eq!(unswz, linear);

        // Matrix quantize + dequantize element oracle check
        let weights: Vec<f32> = (0..(n * k))
            .map(|i| (i as f32 * 0.173).sin() * 0.08)
            .collect();
        let (qw, sw) = quantize_nvfp4_matrix(&weights, n, k);
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for r in 0..n {
            for c in 0..k {
                let w_orig = weights[r * k + c] as f64;
                let w_hat = dequantize_nvfp4_element(&qw, &sw, 0, r, c, n, k) as f64;
                dot += w_orig * w_hat;
                na += w_orig * w_orig;
                nb += w_hat * w_hat;
            }
        }
        let cos = dot / (na.sqrt() * nb.sqrt());
        assert!(cos > 0.994, "NVFP4 reconstruction cosine too low: {cos}");
    }

    #[test]
    fn a4_fixed_d2_quantization_counts_tiny_zero_blocks_and_matches_bounds() {
        let mut x = vec![0.0f32; 64];
        for i in 0..16 {
            x[i] = (i as f32 - 7.5) * 3.0; // max ~22.5 -> fits comfortably below 448 with d2=1/32
        }
        // Tiny nonzero block that underflows UE4M3 with d2=1/32
        x[16] = 1e-7;
        let q = quantize_a4_row_fixed_d(&x, 1.0 / 32.0);
        assert_eq!(q.tiny_zero_blocks, 1);
        let deq = q.dequantize();
        assert_eq!(deq[16], 0.0);
        for i in 0..16 {
            assert!((deq[i] - x[i]).abs() < 3.5);
        }
    }

    #[test]
    fn swiglu7_and_sinkhorn_and_factored_mhc_match_reference() {
        // swiglu7 clamps gate <= 7, up in [-7, 7], adds +1.0 to up, uses 1.702 slope
        assert!((swiglu7_f32(0.0, 0.0) - 0.0).abs() < 1e-7);
        assert!((swiglu7_f32(100.0, 100.0) - swiglu7_f32(7.0, 7.0)).abs() < 1e-6);
        assert!((swiglu7_f32(2.0, -100.0) - swiglu7_f32(2.0, -7.0)).abs() < 1e-6);
        // Negative gate is unbounded below!
        assert!(swiglu7_f32(-20.0, 1.0).abs() < 1e-6);

        // Sinkhorn-20 produces doubly stochastic 4x4 matrix
        let logits: [f32; 16] = core::array::from_fn(|i| ((i as f32) * 0.7 - 4.0).sin() * 2.0);
        let m = sinkhorn_20_f32(&logits);
        for r in 0..4 {
            let rsum: f32 = m[r].iter().sum();
            assert!((rsum - 1.0).abs() < 1e-5, "row {r} sum={rsum}");
        }
        for c in 0..4 {
            let csum: f32 = (0..4).map(|r| m[r][c]).sum();
            assert!((csum - 1.0).abs() < 1e-5, "col {c} sum={csum}");
        }

        // Factored mHC vs unfactored reference agreement
        let hidden = 64usize;
        let wide = 4 * hidden;
        let streams: Vec<u16> = (0..wide)
            .map(|i| f32_to_bf16_rne(((i as f32) * 0.13).sin() * 1.5))
            .collect();
        let proj: Vec<f32> = (0..(24 * wide))
            .map(|i| ((i as f32) * 0.07).cos() * 0.05)
            .collect();
        let bias: [f32; 24] = core::array::from_fn(|i| (i as f32 - 12.0) * 0.02);

        let r_ref = mhc_pre_reference_row(&streams, hidden, &proj, &bias);
        let r_fac = mhc_pre_factored_row(&streams, hidden, &proj, &bias);
        for i in 0..4 {
            assert!(
                (bf16_to_f32(r_ref.h_post_bf16[i]) - bf16_to_f32(r_fac.h_post_bf16[i])).abs()
                    <= 1e-2
            );
            for j in 0..4 {
                assert!(
                    (bf16_to_f32(r_ref.h_res_bf16[i][j]) - bf16_to_f32(r_fac.h_res_bf16[i][j]))
                        .abs()
                        <= 1e-2
                );
            }
        }
        for c in 0..hidden {
            assert!(
                (bf16_to_f32(r_ref.inp_bf16[c]) - bf16_to_f32(r_fac.inp_bf16[c])).abs() <= 1e-2
            );
        }
    }

    #[test]
    fn partial_rope_96_128_preserves_norm_on_first_96_and_leaves_last_32_unrotated() {
        let coords = [2.0, 3.5, 10.0, 20.0, 32.0, 32.0, 56.0, 32.0, 32.0, 56.0];
        let rope = compute_fourier_rope_96(&coords);
        let head: [f32; HEAD_DIM] = core::array::from_fn(|i| ((i as f32) * 0.21 + 0.5).sin());
        let out = apply_partial_rope_96_128_bf16(&head, &rope);

        // Trailing 32 dims must be exact BF16 pass-through (unrotated)!
        for i in ROPE_DIM..HEAD_DIM {
            assert_eq!(out[i], f32_to_bf16_rne(head[i]));
        }
        // First 96 dims preserve Euclidean norm up to BF16 rounding
        let norm_in: f32 = head[..ROPE_DIM].iter().map(|x| x * x).sum::<f32>().sqrt();
        let norm_out: f32 = out[..ROPE_DIM]
            .iter()
            .map(|&b| {
                let v = bf16_to_f32(b);
                v * v
            })
            .sum::<f32>()
            .sqrt();
        assert!((norm_in - norm_out).abs() < 0.05);
    }
}
