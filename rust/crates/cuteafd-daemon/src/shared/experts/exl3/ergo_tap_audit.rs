//! Step 0A (#574 RFC Rev 3 §4.1A): Opt-in 5-Tap Real-Activation Paired Pre-Narrow
//! vs Stored Headroom Audit for shipping Ergo EXL3 K4 MUL1 Spark workers.
//!
//! Reads ONLY the four existing shipping scratch buffers already written by
//! `ergo_exl3_rank_{640,768}` (`up_accum` F32, `activation` BF16, `down_rotated` FP16,
//! `down_accum` F32) plus the immutable resident rotation scales (`up_svh`, `down_suh`,
//! `down_svh`) — zero new AOT kernels, zero extra GPU allocations, and zero hot-path
//! cost when `CUTEAFD_ERGO_TAP_AUDIT` is unset.
//!
//! Every `copy_d2h` call is a stream-ordered synchronous D2H copy
//! (`cudaMemcpyAsync(..., stream)` + `cudaStreamSynchronize(stream)` on the owner stream
//! only) executed immediately after each expert kernel launch, guaranteeing the reused
//! scratch buffers are completely snapshotted before the next expert or wave launches.
//! Heavy CPU reduction runs on a bounded (slab-count and byte-budget) background thread
//! pool and flushes monotonic atomic JSON snapshots under a dedicated flush lock to
//! `$CUTEAFD_PROFILE_DIR/ergo-tap-audit-<host>-rank<r>-<owner>.json`.

use anyhow::{Context, Result, bail, ensure};
use cuteafd_core::ExecutionOwner;
use cuteafd_ffi::{CuteafdDeviceBuffer as Buffer, NativeLibrary, ergo::HIDDEN};
use cuteafd_transport::ExpertV2SourceKind;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ffi::{OsString, c_void};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Ergo backbone routed MoE layer count (`1..=63`, matching `Config::routed_layers()`).
/// Used only as a fallback when no resident layer list is supplied.
pub(crate) const ERGO_ROUTED_LAYERS: usize = 63;

/// Exact FP16 maximum finite value (`0x7BFF`).
pub(crate) const FP16_MAX: f64 = 65_504.0;
/// Exact BF16 maximum finite value (`0x7F7F` = `(2 - 2^-7) * 2^127`).
pub(crate) const BF16_MAX: f64 = 3.389_531_389_251_535_5e38;
/// RFC §4.1A FP16 headroom ceiling (`max(|x|) <= 32,768`, `>= 2x` headroom to `65,504`).
pub(crate) const FP16_HEADROOM_MAX: f64 = 32_768.0;
/// RFC §4.1A BF16 headroom ceiling (`BF16_MAX / 2`).
pub(crate) const BF16_HEADROOM_MAX: f64 = BF16_MAX * 0.5;
/// RFC §4.1A element count threshold (`2^14 = 16,384`).
pub(crate) const COUNT_GT_2P14_THRESHOLD: f32 = 16_384.0;
/// RFC §4.1A maximum allowed nonzero -> zero narrowing underflow fraction (`0.1%`).
pub(crate) const MAX_UNDERFLOW_RATE: f64 = 1e-3;
/// RFC §4.1A maximum allowed paired relative L2 error (`1e-3`).
pub(crate) const MAX_REL_L2: f64 = 1e-3;
/// Exact `1 / sqrt(128)` constant used by `_w4a8_had128_quad` (`w4a8_trellis_decode.py:127`).
const HAD128_SCALE: f32 = 0.088_388_35_f32; // exact f32 representation of 0.088388347648
/// Exact FP16 minimum positive subnormal (`2^-24`, `0x0001`) for `i8` scale clamping.
const FP16_MIN_SUBNORMAL: f32 = 5.960_464_5e-8_f32;
/// Exact `2^126` (`0x7E800000`) used by `sanitize_f32_for_kv_quant`.
const KV_INT_MAX_ABS_INPUT: f32 = 8.507_059e37_f32;
/// Sink / first-token position boundary (`position < 16`).
pub(crate) const SINK_POSITION_LIMIT: u64 = 16;
/// Long-context position boundary (`position >= 8192`).
pub(crate) const LONG_CONTEXT_POSITION_MIN: u64 = 8_192;

// Order-preserving IEEE-754 bit-prefix log histogram over [2^-32, 2^32):
// - bin 0: exact |x| == 0.0
// - bin 1: 0 < |x| < 2^-32
// - bins 2 .. 2 + 64*32 - 1: 64 octaves [-32..+31], 32 sub-bins/octave (<= 3.125% width)
// - bin 2050: finite |x| >= 2^32
pub(crate) const HIST_MIN_EXP: i32 = -32;
pub(crate) const HIST_OCTAVES: usize = 64;
pub(crate) const HIST_SUBBINS: usize = 32;
pub(crate) const HIST_BINS: usize = 2 + HIST_OCTAVES * HIST_SUBBINS + 1; // 2051

/// Storage precision being evaluated for a paired tap.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum StoredFormat {
    Fp16,
    Bf16,
}

impl StoredFormat {
    pub(crate) fn format_max(self) -> f64 {
        match self {
            Self::Fp16 => FP16_MAX,
            Self::Bf16 => BF16_MAX,
        }
    }

    pub(crate) fn headroom_max(self) -> f64 {
        match self {
            Self::Fp16 => FP16_HEADROOM_MAX,
            Self::Bf16 => BF16_HEADROOM_MAX,
        }
    }
}

/// Workload slice buckets tracked independently alongside global and per-layer totals.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum WorkloadBucket {
    All,
    Prefill,
    SinkFirstToken,
    LongContext,
    Decode,
}

impl WorkloadBucket {
    pub(crate) const ALL_BUCKETS: [Self; 5] = [
        Self::All,
        Self::Prefill,
        Self::SinkFirstToken,
        Self::LongContext,
        Self::Decode,
    ];

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::Prefill => "prefill",
            Self::SinkFirstToken => "sink_first_token",
            Self::LongContext => "long_context",
            Self::Decode => "decode",
        }
    }
}

/// Exact row metadata resolved from `BackboneRequest` row descriptors.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RowMeta {
    pub(crate) source_kind: ExpertV2SourceKind,
    pub(crate) token_position: u64,
}

impl RowMeta {
    pub(crate) fn is_decode(self) -> bool {
        matches!(
            self.source_kind,
            ExpertV2SourceKind::Decode | ExpertV2SourceKind::MtpVerify
        )
    }

    pub(crate) fn is_prefill(self) -> bool {
        matches!(self.source_kind, ExpertV2SourceKind::Prefill)
    }

    pub(crate) fn is_sink(self) -> bool {
        self.token_position < SINK_POSITION_LIMIT
    }

    pub(crate) fn is_long_context(self) -> bool {
        self.token_position >= LONG_CONTEXT_POSITION_MIN
    }
}

// =============================================================================
// Exact IEEE-754 RNE Casts, H128 Butterfly, and Wire Quantizer Oracles
// =============================================================================

/// Exact IEEE-754 round-to-nearest-even `f32 -> binary16` (preserving FP16 subnormals).
#[inline]
pub(crate) fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 255 {
        if mant == 0 {
            return sign | 0x7C00; // +/-Inf
        }
        let payload = ((mant >> 13) as u16).max(1);
        return sign | 0x7E00 | payload; // quiet NaN
    }

    let unbiased = exp - 127;
    if unbiased >= -14 {
        let mut he = unbiased + 15;
        let q = mant >> 13;
        let rem = mant & 0x1FFF;
        let lsb = q & 1;
        let mut rounded = q + u32::from(rem > 0x1000 || (rem == 0x1000 && lsb != 0));
        if rounded == 1024 {
            he += 1;
            rounded = 0;
        }
        if he >= 31 {
            return sign | 0x7C00; // overflow to +/-Inf
        }
        return sign | ((he as u16) << 10) | (rounded as u16);
    }

    if unbiased >= -25 {
        let sig = 0x0080_0000_u32 | mant;
        let shift = (-1 - unbiased) as u32; // 14..=24
        let q = sig >> shift;
        let mask = (1u32 << shift) - 1;
        let half = 1u32 << (shift - 1);
        let rem = sig & mask;
        let lsb = q & 1;
        let rounded = q + u32::from(rem > half || (rem == half && lsb != 0));
        // Note: if unbiased == -15 and rounded == 1024, 0x0400 is exact min normal 2^-14.
        return sign | (rounded as u16);
    }

    sign // underflow to +/-0.0
}

/// Exact IEEE-754 `binary16 -> f32`.
#[inline]
pub(crate) fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = (u32::from(bits & 0x8000)) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Normalize FP16 subnormal: value = mant * 2^-24.
        let lz = mant.leading_zeros() - 21; // mant has at most 10 bits; lz in 1..=10
        let shifted = (mant << lz) & 0x03FF;
        let f32_exp = (127 - 14 - lz) << 23;
        return f32::from_bits(sign | f32_exp | (shifted << 13));
    }
    if exp == 31 {
        if mant == 0 {
            return f32::from_bits(sign | 0x7F80_0000);
        }
        return f32::from_bits(sign | 0x7FC0_0000 | (mant << 13));
    }
    let f32_exp = (exp + (127 - 15)) << 23;
    f32::from_bits(sign | f32_exp | (mant << 13))
}

/// Exact round-toward-`+inf` `f32 -> binary16` for positive `x in [0, 65504.0]` (`cvt.rp.f16.f32`).
#[inline]
pub(crate) fn f32_to_f16_bits_rp_pos(x: f32) -> u16 {
    debug_assert!(x.is_finite() && x >= 0.0);
    let mut bits = f32_to_f16_bits(x);
    if f16_bits_to_f32(bits) < x && bits < 0x7BFF {
        bits += 1;
    }
    bits
}

/// Round `f32` through exact IEEE-754 RNE FP16 and back to `f32`.
#[inline]
pub(crate) fn sim_fp16(x: f32) -> f32 {
    f16_bits_to_f32(f32_to_f16_bits(x))
}

/// Exact IEEE-754 round-to-nearest-even `f32 -> bfloat16`.
#[inline]
pub(crate) fn f32_to_bf16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7FFF_u32 + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

/// Exact `bfloat16 -> f32`.
#[inline]
pub(crate) fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Round `f32` through exact IEEE-754 RNE BF16 and back to `f32`.
#[inline]
pub(crate) fn sim_bf16(x: f32) -> f32 {
    bf16_bits_to_f32(f32_to_bf16_bits(x))
}

/// Exact in-place normalized Sylvester H128 transform on a 128-element F32 block,
/// matching `_w4a8_had128_quad` (`b12x/moe/_shared/kernels/w4a8_trellis_decode.py:90-129`).
#[inline]
pub(crate) fn had128_block_inplace(block: &mut [f32; 128]) {
    // Stages 0 and 1 (intra-lane H4 on every 4-element quad)
    for base in (0..128).step_by(4) {
        let v0 = block[base];
        let v1 = block[base + 1];
        let v2 = block[base + 2];
        let v3 = block[base + 3];
        let s0 = v0 + v1;
        let d0 = v0 - v1;
        let s1 = v2 + v3;
        let d1 = v2 - v3;
        block[base] = s0 + s1;
        block[base + 1] = d0 + d1;
        block[base + 2] = s0 - s1;
        block[base + 3] = d0 - d1;
    }
    // Stages 2..6 (warp butterfly strides 4, 8, 16, 32, 64)
    let mut step = 4usize;
    while step < 128 {
        let span = step * 2;
        let mut base = 0usize;
        while base < 128 {
            for j in 0..step {
                let a = block[base + j];
                let b = block[base + step + j];
                block[base + j] = a + b;
                block[base + step + j] = a - b;
            }
            base += span;
        }
        step *= 2;
    }
    for v in block.iter_mut() {
        *v *= HAD128_SCALE;
    }
}

/// Apply normalized H128 along an H128-aligned slice into `dst`.
pub(crate) fn had128_row(src: &[f32], dst: &mut [f32]) {
    debug_assert_eq!(src.len(), dst.len());
    debug_assert_eq!(src.len() % 128, 0);
    for (s_chunk, d_chunk) in src.chunks_exact(128).zip(dst.chunks_exact_mut(128)) {
        d_chunk.copy_from_slice(s_chunk);
        if let Ok(arr) = <&mut [f32; 128]>::try_from(d_chunk) {
            had128_block_inplace(arr);
        }
    }
}

/// Exact E4M3FN lookup table for non-negative codes `0..=126` (`127` is NaN).
#[cfg(test)]
fn e4m3_pos_table() -> [f32; 127] {
    let mut tbl = [0.0f32; 127];
    for code in 0..127usize {
        let exp = (code >> 3) & 0xF;
        let mant = code & 0x7;
        tbl[code] = if exp == 0 {
            (mant as f32) * 2.0f32.powi(-9)
        } else {
            (1.0 + (mant as f32) * 0.125) * 2.0f32.powi(exp as i32 - 7)
        };
    }
    tbl
}

#[inline]
pub(crate) fn e4m3_to_f32(code: u8) -> f32 {
    let sign = if (code & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let mag = code & 0x7F;
    if mag == 0x7F {
        return f32::NAN;
    }
    let exp = (mag >> 3) as i32;
    let mant = (mag & 0x7) as f32;
    let val = if exp == 0 {
        mant * 2.0f32.powi(-9)
    } else {
        (1.0 + mant * 0.125) * 2.0f32.powi(exp - 7)
    };
    sign * val
}

/// Exact saturating RNE `f32 -> E4M3FN` (`cvt.rn.satfinite.e4m3x2.f32`).
#[inline]
pub(crate) fn f32_to_e4m3_satfinite_rn(x: f32) -> u8 {
    if x.is_nan() {
        return 0x7F;
    }
    let sign = if x.is_sign_negative() { 0x80u8 } else { 0u8 };
    let ax = x.abs();
    if ax >= 448.0 {
        return sign | 0x7E;
    }
    if ax == 0.0 {
        return sign;
    }
    let bits = ax.to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let mant = bits & 0x007F_FFFF;

    if exp >= -6 {
        let mut e4 = exp + 7; // 1..=15
        let q = mant >> 20; // 3 bits
        let rem = mant & 0x000F_FFFF;
        let lsb = q & 1;
        let mut rounded = q + u32::from(rem > 0x0008_0000 || (rem == 0x0008_0000 && lsb != 0));
        if rounded == 8 {
            e4 += 1;
            rounded = 0;
        }
        let mag = ((e4 as u8) << 3) | (rounded as u8);
        return sign | mag.min(0x7E);
    }
    if exp >= -10 {
        let sig = 0x0080_0000_u32 | mant;
        let shift = (-6 - exp + 20) as u32; // 21..=24
        let q = sig >> shift;
        let mask = (1u32 << shift) - 1;
        let half = 1u32 << (shift - 1);
        let rem = sig & mask;
        let lsb = q & 1;
        let rounded = q + u32::from(rem > half || (rem == half && lsb != 0));
        return sign | (rounded as u8);
    }
    sign
}

/// Exact `fp8_scale(amax)` matching `expert_partial.py:109-137`.
/// Returns `(scale_f32, ue8m0_code, raw_scale_overflow)`.
#[inline]
pub(crate) fn fp8_ue8m0_scale(amax: f32) -> (f32, u8, bool) {
    if amax == 0.0 {
        return (1.0, 0, false);
    }
    if !amax.is_finite() {
        return (f32::INFINITY, 254, true);
    }
    let mut x = amax;
    let adjust = if x < f32::from_bits(0x0080_0000) {
        x *= f32::from_bits(0x4B80_0000); // 2^24
        24i32
    } else {
        0i32
    };
    let bits = x.to_bits();
    let biased = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    let mut exponent = biased - 135 - adjust;
    if mant > 6_291_456 {
        exponent += 1;
    }
    let overflow = exponent > 127;
    let clamped = exponent.clamp(-127, 127);
    let code = (clamped + 127) as u32;
    let scale_bits = if code == 0 {
        4_194_304_u32 // 2^-127
    } else {
        code << 23
    };
    (f32::from_bits(scale_bits), code as u8, overflow)
}

/// Exact `row_scale(amax)` matching `expert_partial.py:141-166`.
/// Returns `(row_scale_f32, reciprocal_f32, overflow)`.
#[inline]
pub(crate) fn nvfp4r_row_scale(amax: f32) -> (f32, f32, bool) {
    if amax == 0.0 {
        return (0.0, 0.0, false);
    }
    if !amax.is_finite() {
        return (f32::INFINITY, 0.0, true);
    }
    let bits = amax.to_bits();
    let raw_exp = ((bits >> 23) & 0xFF) as i32 - 10;
    let overflow = raw_exp > 253;
    let exp = raw_exp.clamp(1, 253) as u32;
    let scale = f32::from_bits(exp << 23);
    let inv = f32::from_bits((254 - exp) << 23);
    (scale, inv, overflow)
}

/// Exact saturating RNE `f32 -> E2M1` decoded back to `f32` (`cvt.rn.satfinite.e2m1x2.f32`).
#[inline]
pub(crate) fn quantize_dequant_e2m1(x: f32) -> f32 {
    if !x.is_finite() {
        return if x.is_nan() {
            0.0
        } else if x.is_sign_negative() {
            -6.0
        } else {
            6.0
        };
    }
    let sign = if x.is_sign_negative() { -1.0f32 } else { 1.0f32 };
    let ax = x.abs();
    // E2M1 positive magnitudes: 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0.
    // Tie-to-even midpoints:
    //   0.25 -> 0.0 (even code 0)
    //   0.75 -> 1.0 (even code 2)
    //   1.25 -> 1.0 (even code 2)
    //   1.75 -> 2.0 (even code 4)
    //   2.50 -> 2.0 (even code 4)
    //   3.50 -> 4.0 (even code 6)
    //   5.00 -> 4.0 (even code 6)
    let mag = if ax <= 0.25 {
        0.0
    } else if ax < 0.75 {
        0.5
    } else if ax <= 1.25 {
        1.0
    } else if ax < 1.75 {
        1.5
    } else if ax <= 2.5 {
        2.0
    } else if ax < 3.5 {
        3.0
    } else if ax <= 5.0 {
        4.0
    } else {
        6.0
    };
    sign * mag
}

#[inline]
fn sanitize_for_i8(x: f32) -> f32 {
    if x.is_nan() || x == 0.0 {
        0.0
    } else {
        x.clamp(-KV_INT_MAX_ABS_INPUT, KV_INT_MAX_ABS_INPUT)
    }
}

/// Exact per-64 asymmetric `i8` encode + decode matching `expert_partial.py:272-294`
/// & `kv_int_quant.py:2706-2757`. Writes decoded F32 into `out_dequant` and per-64
/// FP16 scales into `out_scales`. Returns `(nonfinite_input_count, scale_overflow_count)`.
pub(crate) fn quant_dequant_i8_row(
    row: &[f32],
    out_dequant: &mut [f32],
    out_scales: &mut [f32],
) -> (u64, u64) {
    debug_assert_eq!(row.len(), out_dequant.len());
    debug_assert_eq!(row.len() / 64, out_scales.len());
    let mut nonfinite = 0u64;
    let mut overflow = 0u64;
    for (g, (src, dst)) in row
        .chunks_exact(64)
        .zip(out_dequant.chunks_exact_mut(64))
        .enumerate()
    {
        let mut lo = 0.0f32;
        let mut hi = 0.0f32;
        let mut san = [0.0f32; 64];
        for (i, &v) in src.iter().enumerate() {
            if !v.is_finite() {
                nonfinite += 1;
            }
            let s = sanitize_for_i8(v);
            san[i] = s;
            lo = lo.min(s);
            hi = hi.max(s);
        }
        let span = hi - lo;
        if span > 0.0 {
            let raw_scale = span / 255.0;
            if raw_scale > FP16_MAX as f32 {
                overflow += 1;
            }
            let clamped = raw_scale.clamp(FP16_MIN_SUBNORMAL, FP16_MAX as f32);
            let bits = f32_to_f16_bits_rp_pos(clamped);
            let scale = f16_bits_to_f32(bits);
            out_scales[g] = scale;
            let zp = ((-lo / scale).clamp(0.0, 255.0)).round_ties_even() as i32;
            for i in 0..64 {
                let qf = (san[i] / scale).clamp(-255.0, 255.0);
                let q = (qf.round_ties_even() as i32 + zp).clamp(0, 255);
                dst[i] = (q - zp) as f32 * scale;
            }
        } else {
            out_scales[g] = 0.0;
            dst.fill(0.0);
        }
    }
    (nonfinite, overflow)
}

/// Exact per-32 UE8M0 + E4M3FN `fp8` encode + decode matching `expert_partial.py:298-317`.
pub(crate) fn quant_dequant_fp8_row(
    row: &[f32],
    out_dequant: &mut [f32],
    out_scales: &mut [f32],
) -> (u64, u64) {
    debug_assert_eq!(row.len(), out_dequant.len());
    debug_assert_eq!(row.len() / 32, out_scales.len());
    let mut nonfinite = 0u64;
    let mut overflow = 0u64;
    for (g, (src, dst)) in row
        .chunks_exact(32)
        .zip(out_dequant.chunks_exact_mut(32))
        .enumerate()
    {
        let mut amax = 0.0f32;
        let mut any_nf = false;
        for &v in src {
            if !v.is_finite() {
                nonfinite += 1;
                any_nf = true;
            } else {
                amax = amax.max(v.abs());
            }
        }
        if any_nf {
            out_scales[g] = f32::INFINITY;
            overflow += 1;
            dst.fill(f32::NAN);
            continue;
        }
        if amax == 0.0 {
            out_scales[g] = 0.0;
            dst.fill(0.0);
            continue;
        }
        let (scale, _code, ovf) = fp8_ue8m0_scale(amax);
        if ovf {
            overflow += 1;
        }
        out_scales[g] = scale;
        for i in 0..32 {
            let code = f32_to_e4m3_satfinite_rn(src[i] / scale);
            dst[i] = e4m3_to_f32(code) * scale;
        }
    }
    (nonfinite, overflow)
}

/// Exact row-scaled `nvfp4r` encode + decode matching `expert_partial.py:645-683`.
pub(crate) fn quant_dequant_nvfp4r_row(
    row: &[f32],
    out_dequant: &mut [f32],
    out_scales: &mut [f32],
) -> (u64, u64) {
    debug_assert_eq!(row.len(), out_dequant.len());
    debug_assert_eq!(row.len() / 16, out_scales.len());
    let mut nonfinite = 0u64;
    let mut amax = 0.0f32;
    for &v in row {
        if !v.is_finite() {
            nonfinite += 1;
        } else {
            amax = amax.max(v.abs());
        }
    }
    if nonfinite > 0 {
        out_scales.fill(f32::INFINITY);
        out_dequant.fill(f32::NAN);
        return (nonfinite, 1);
    }
    if amax == 0.0 {
        out_scales.fill(0.0);
        out_dequant.fill(0.0);
        return (0, 0);
    }
    let (row_s, inv, ovf) = nvfp4r_row_scale(amax);
    let mut overflow = u64::from(ovf);
    let min_e4m3_scale = 2.0f32.powi(-9);
    for (g, (src, dst)) in row
        .chunks_exact(16)
        .zip(out_dequant.chunks_exact_mut(16))
        .enumerate()
    {
        let mut blk_amax = 0.0f32;
        let mut scaled = [0.0f32; 16];
        for i in 0..16 {
            let y = src[i] * inv;
            scaled[i] = y;
            blk_amax = blk_amax.max(y.abs());
        }
        if blk_amax == 0.0 {
            out_scales[g] = 0.0;
            dst.fill(0.0);
            continue;
        }
        let code = f32_to_e4m3_satfinite_rn(blk_amax / 6.0);
        let mut blk_scale = e4m3_to_f32(code);
        if blk_scale < min_e4m3_scale {
            blk_scale = min_e4m3_scale;
        }
        let eff_scale = blk_scale * row_s;
        if !eff_scale.is_finite() {
            overflow += 1;
        }
        out_scales[g] = eff_scale;
        for i in 0..16 {
            dst[i] = quantize_dequant_e2m1(scaled[i] / blk_scale) * eff_scale;
        }
    }
    (nonfinite, overflow)
}

// =============================================================================
// Mergeable Histogram & Paired Tap Statistics Monoid
// =============================================================================

/// Map a finite `|x|` into `[0, HIST_BINS - 1]` using IEEE-754 exponent + top 5 mantissa bits.
#[inline]
pub(crate) fn hist_bin(abs_val: f32) -> usize {
    if abs_val == 0.0 {
        return 0;
    }
    let bits = abs_val.to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32 - 127;
    if exp < HIST_MIN_EXP {
        return 1;
    }
    let rel_exp = (exp - HIST_MIN_EXP) as usize;
    if rel_exp >= HIST_OCTAVES {
        return HIST_BINS - 1;
    }
    let mant_sub = ((bits >> 18) & 0x1F) as usize;
    2 + rel_exp * HIST_SUBBINS + mant_sub
}

/// Conservative upper bound of histogram bin `bin` (in `f64`).
pub(crate) fn hist_bin_upper(bin: usize) -> f64 {
    if bin == 0 {
        return 0.0;
    }
    if bin == 1 {
        return 2.0f64.powi(HIST_MIN_EXP);
    }
    if bin >= HIST_BINS - 1 {
        return f64::INFINITY;
    }
    let idx = bin - 2;
    let rel_exp = (idx / HIST_SUBBINS) as i32;
    let sub = (idx % HIST_SUBBINS) as f64;
    let exp = HIST_MIN_EXP + rel_exp;
    (1.0 + (sub + 1.0) / (HIST_SUBBINS as f64)) * 2.0f64.powi(exp)
}

/// Exact mergeable paired pre-narrow vs stored statistics for one tap.
#[derive(Clone, Debug)]
pub(crate) struct PairedTapStats {
    pub(crate) total_elements: u64,
    pub(crate) nonfinite_prenarrow: u64,
    pub(crate) nonfinite_stored: u64,
    pub(crate) overflow_count: u64,
    pub(crate) genuine_zero_count: u64,
    pub(crate) nonzero_prenarrow_count: u64,
    pub(crate) underflow_nonzero_to_zero_count: u64,
    pub(crate) count_gt_2p14: u64,
    pub(crate) count_gt_fp16_max: u64,
    pub(crate) max_abs_prenarrow: f64,
    pub(crate) max_abs_stored: f64,
    pub(crate) sum_prenarrow_sq: f64,
    pub(crate) sum_diff_sq: f64,
    pub(crate) hist: Vec<u64>,
}

impl Default for PairedTapStats {
    fn default() -> Self {
        Self {
            total_elements: 0,
            nonfinite_prenarrow: 0,
            nonfinite_stored: 0,
            overflow_count: 0,
            genuine_zero_count: 0,
            nonzero_prenarrow_count: 0,
            underflow_nonzero_to_zero_count: 0,
            count_gt_2p14: 0,
            count_gt_fp16_max: 0,
            max_abs_prenarrow: 0.0,
            max_abs_stored: 0.0,
            sum_prenarrow_sq: 0.0,
            sum_diff_sq: 0.0,
            hist: vec![0u64; HIST_BINS],
        }
    }
}

impl PairedTapStats {
    #[inline]
    pub(crate) fn record_slice(&mut self, prenarrow: &[f32], stored: &[f32]) {
        debug_assert_eq!(prenarrow.len(), stored.len());
        let mut row_pre_sq = 0.0f64;
        let mut row_diff_sq = 0.0f64;
        for (&p, &s) in prenarrow.iter().zip(stored.iter()) {
            self.total_elements += 1;
            let p_fin = p.is_finite();
            let s_fin = s.is_finite();
            if !p_fin {
                self.nonfinite_prenarrow += 1;
            }
            if !s_fin {
                self.nonfinite_stored += 1;
            }
            if p_fin && !s_fin {
                self.overflow_count += 1;
            }
            if p_fin {
                let ap = p.abs();
                let ap64 = f64::from(ap);
                if ap64 > self.max_abs_prenarrow {
                    self.max_abs_prenarrow = ap64;
                }
                if ap > COUNT_GT_2P14_THRESHOLD {
                    self.count_gt_2p14 += 1;
                }
                if ap > FP16_MAX as f32 {
                    self.count_gt_fp16_max += 1;
                }
                self.hist[hist_bin(ap)] += 1;
                if p == 0.0 {
                    self.genuine_zero_count += 1;
                } else {
                    self.nonzero_prenarrow_count += 1;
                    if s == 0.0 {
                        self.underflow_nonzero_to_zero_count += 1;
                    }
                }
                let p64 = f64::from(p);
                row_pre_sq += p64 * p64;
                if s_fin {
                    let s64 = f64::from(s);
                    let d = s64 - p64;
                    row_diff_sq += d * d;
                }
            }
            if s_fin {
                let as64 = f64::from(s.abs());
                if as64 > self.max_abs_stored {
                    self.max_abs_stored = as64;
                }
            }
        }
        self.sum_prenarrow_sq += row_pre_sq;
        self.sum_diff_sq += row_diff_sq;
    }

    pub(crate) fn merge(&mut self, other: &Self) {
        self.total_elements += other.total_elements;
        self.nonfinite_prenarrow += other.nonfinite_prenarrow;
        self.nonfinite_stored += other.nonfinite_stored;
        self.overflow_count += other.overflow_count;
        self.genuine_zero_count += other.genuine_zero_count;
        self.nonzero_prenarrow_count += other.nonzero_prenarrow_count;
        self.underflow_nonzero_to_zero_count += other.underflow_nonzero_to_zero_count;
        self.count_gt_2p14 += other.count_gt_2p14;
        self.count_gt_fp16_max += other.count_gt_fp16_max;
        if other.max_abs_prenarrow > self.max_abs_prenarrow {
            self.max_abs_prenarrow = other.max_abs_prenarrow;
        }
        if other.max_abs_stored > self.max_abs_stored {
            self.max_abs_stored = other.max_abs_stored;
        }
        self.sum_prenarrow_sq += other.sum_prenarrow_sq;
        self.sum_diff_sq += other.sum_diff_sq;
        for (dst, &src) in self.hist.iter_mut().zip(other.hist.iter()) {
            *dst += src;
        }
    }

    pub(crate) fn p99_99(&self) -> f64 {
        let finite_n = self.total_elements.saturating_sub(self.nonfinite_prenarrow);
        if finite_n == 0 {
            return 0.0;
        }
        let target = ((finite_n as f64) * 0.9999).ceil().max(1.0) as u64;
        let mut cum = 0u64;
        for (bin, &count) in self.hist.iter().enumerate() {
            cum += count;
            if cum >= target {
                let upper = hist_bin_upper(bin);
                return upper.min(self.max_abs_prenarrow);
            }
        }
        self.max_abs_prenarrow
    }

    pub(crate) fn margin_to_65504(&self) -> Option<f64> {
        if self.max_abs_prenarrow == 0.0 {
            None
        } else {
            Some(FP16_MAX / self.max_abs_prenarrow)
        }
    }

    pub(crate) fn margin_to_format_max(&self, format: StoredFormat) -> Option<f64> {
        if self.max_abs_prenarrow == 0.0 {
            None
        } else {
            Some(format.format_max() / self.max_abs_prenarrow)
        }
    }

    /// `count(x_prenarrow != 0 && x_stored == 0) / count(x_prenarrow != 0)`.
    /// Genuine zeros (`x_prenarrow == 0`) are NEVER counted as underflow.
    pub(crate) fn underflow_rate(&self) -> f64 {
        if self.nonzero_prenarrow_count == 0 {
            0.0
        } else {
            (self.underflow_nonzero_to_zero_count as f64) / (self.nonzero_prenarrow_count as f64)
        }
    }

    /// `||x_stored - x_prenarrow||_2 / ||x_prenarrow||_2`.
    /// Returns `None` if overflow/non-finite occurred (fail-closed) or `0.0` if all zero.
    pub(crate) fn rel_l2(&self) -> Option<f64> {
        if self.nonfinite_prenarrow > 0 || self.nonfinite_stored > 0 || self.overflow_count > 0 {
            return None;
        }
        if self.sum_prenarrow_sq == 0.0 {
            return Some(if self.sum_diff_sq == 0.0 { 0.0 } else { f64::INFINITY });
        }
        Some((self.sum_diff_sq / self.sum_prenarrow_sq).sqrt())
    }

    /// Evaluate all RFC §4.1A acceptance bars for `format`.
    pub(crate) fn evaluate(&self, format: StoredFormat) -> TapBarEvaluation {
        let mut failed = Vec::new();
        if self.total_elements == 0 {
            failed.push("empty_no_samples".to_string());
        }
        if self.nonfinite_prenarrow > 0 {
            failed.push(format!("nonfinite_prenarrow={}", self.nonfinite_prenarrow));
        }
        if self.nonfinite_stored > 0 {
            failed.push(format!("nonfinite_stored={}", self.nonfinite_stored));
        }
        if self.overflow_count > 0 {
            failed.push(format!("overflow_count={}", self.overflow_count));
        }
        let headroom_limit = format.headroom_max();
        if self.max_abs_prenarrow > headroom_limit {
            failed.push(format!(
                "headroom_exceeded(max={:.6e}>{:.6e})",
                self.max_abs_prenarrow, headroom_limit
            ));
        }
        let uflow = self.underflow_rate();
        if uflow > MAX_UNDERFLOW_RATE {
            failed.push(format!(
                "underflow_rate={:.6e}>{:.6e}",
                uflow, MAX_UNDERFLOW_RATE
            ));
        }
        match self.rel_l2() {
            None => failed.push("rel_l2_nonfinite_or_overflow".to_string()),
            Some(rl2) if !rl2.is_finite() || rl2 > MAX_REL_L2 => {
                failed.push(format!("rel_l2={:.6e}>{:.6e}", rl2, MAX_REL_L2));
            }
            Some(_) => {}
        }
        TapBarEvaluation {
            format,
            pass: failed.is_empty(),
            failed_bars: failed,
        }
    }

    pub(crate) fn to_serializable(&self, format: StoredFormat) -> SerializablePairedTapStats {
        let hist_sparse: Vec<(usize, u64)> = self
            .hist
            .iter()
            .enumerate()
            .filter(|(_, c)| **c > 0)
            .map(|(i, &c)| (i, c))
            .collect();
        SerializablePairedTapStats {
            format,
            total_elements: self.total_elements,
            nonfinite_prenarrow: self.nonfinite_prenarrow,
            nonfinite_stored: self.nonfinite_stored,
            overflow_count: self.overflow_count,
            genuine_zero_count: self.genuine_zero_count,
            nonzero_prenarrow_count: self.nonzero_prenarrow_count,
            underflow_nonzero_to_zero_count: self.underflow_nonzero_to_zero_count,
            underflow_rate: self.underflow_rate(),
            count_gt_2p14: self.count_gt_2p14,
            count_gt_fp16_max: self.count_gt_fp16_max,
            max_abs_prenarrow: self.max_abs_prenarrow,
            max_abs_stored: self.max_abs_stored,
            p99_99_prenarrow: self.p99_99(),
            margin_to_65504: self.margin_to_65504(),
            margin_to_format_max: self.margin_to_format_max(format),
            sum_prenarrow_sq: self.sum_prenarrow_sq,
            sum_diff_sq: self.sum_diff_sq,
            rel_l2: self.rel_l2(),
            evaluation: self.evaluate(format),
            hist_sparse,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct TapBarEvaluation {
    pub(crate) format: StoredFormat,
    pub(crate) pass: bool,
    pub(crate) failed_bars: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct SerializablePairedTapStats {
    pub(crate) format: StoredFormat,
    pub(crate) total_elements: u64,
    pub(crate) nonfinite_prenarrow: u64,
    pub(crate) nonfinite_stored: u64,
    pub(crate) overflow_count: u64,
    pub(crate) genuine_zero_count: u64,
    pub(crate) nonzero_prenarrow_count: u64,
    pub(crate) underflow_nonzero_to_zero_count: u64,
    pub(crate) underflow_rate: f64,
    pub(crate) count_gt_2p14: u64,
    pub(crate) count_gt_fp16_max: u64,
    pub(crate) max_abs_prenarrow: f64,
    pub(crate) max_abs_stored: f64,
    pub(crate) p99_99_prenarrow: f64,
    pub(crate) margin_to_65504: Option<f64>,
    pub(crate) margin_to_format_max: Option<f64>,
    pub(crate) sum_prenarrow_sq: f64,
    pub(crate) sum_diff_sq: f64,
    pub(crate) rel_l2: Option<f64>,
    pub(crate) evaluation: TapBarEvaluation,
    pub(crate) hist_sparse: Vec<(usize, u64)>,
}

/// Downstream wire quantization scale & reconstruction drift (F32 vs FP16/BF16 `fc2`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(crate) struct WireCodecStats {
    pub(crate) rows_audited: u64,
    pub(crate) scale_nonfinite_count: u64,
    pub(crate) scale_overflow_count: u64,
    pub(crate) max_abs_scale_ref: f64,
    pub(crate) max_abs_scale_cand: f64,
    pub(crate) sum_scale_ref_sq: f64,
    pub(crate) sum_scale_diff_sq: f64,
    pub(crate) sum_dequant_ref_sq: f64,
    pub(crate) sum_dequant_diff_sq: f64,
    pub(crate) sum_restored_f32_sq: f64,
    pub(crate) sum_cand_vs_f32_sq: f64,
}

impl WireCodecStats {
    pub(crate) fn record_row(
        &mut self,
        restored_f32: &[f32],
        ref_dequant: &[f32],
        cand_dequant: &[f32],
        ref_scales: &[f32],
        cand_scales: &[f32],
        nonfinite: u64,
        overflow: u64,
    ) {
        self.rows_audited += 1;
        self.scale_nonfinite_count += nonfinite;
        self.scale_overflow_count += overflow;
        let mut s_ref_sq = 0.0f64;
        let mut s_diff_sq = 0.0f64;
        for (&r, &c) in ref_scales.iter().zip(cand_scales.iter()) {
            if r.is_finite() {
                let r64 = f64::from(r);
                self.max_abs_scale_ref = self.max_abs_scale_ref.max(r64.abs());
                s_ref_sq += r64 * r64;
                if c.is_finite() {
                    let c64 = f64::from(c);
                    self.max_abs_scale_cand = self.max_abs_scale_cand.max(c64.abs());
                    let d = c64 - r64;
                    s_diff_sq += d * d;
                } else {
                    self.scale_nonfinite_count += 1;
                }
            } else {
                self.scale_nonfinite_count += 1;
            }
        }
        self.sum_scale_ref_sq += s_ref_sq;
        self.sum_scale_diff_sq += s_diff_sq;

        let mut dq_ref_sq = 0.0f64;
        let mut dq_diff_sq = 0.0f64;
        let mut f32_sq = 0.0f64;
        let mut cand_f32_sq = 0.0f64;
        for ((&f, &r), &c) in restored_f32
            .iter()
            .zip(ref_dequant.iter())
            .zip(cand_dequant.iter())
        {
            if f.is_finite() && r.is_finite() && c.is_finite() {
                let f64v = f64::from(f);
                let r64 = f64::from(r);
                let c64 = f64::from(c);
                f32_sq += f64v * f64v;
                dq_ref_sq += r64 * r64;
                let dr = c64 - r64;
                dq_diff_sq += dr * dr;
                let df = c64 - f64v;
                cand_f32_sq += df * df;
            }
        }
        self.sum_dequant_ref_sq += dq_ref_sq;
        self.sum_dequant_diff_sq += dq_diff_sq;
        self.sum_restored_f32_sq += f32_sq;
        self.sum_cand_vs_f32_sq += cand_f32_sq;
    }

    pub(crate) fn merge(&mut self, other: &Self) {
        self.rows_audited += other.rows_audited;
        self.scale_nonfinite_count += other.scale_nonfinite_count;
        self.scale_overflow_count += other.scale_overflow_count;
        self.max_abs_scale_ref = self.max_abs_scale_ref.max(other.max_abs_scale_ref);
        self.max_abs_scale_cand = self.max_abs_scale_cand.max(other.max_abs_scale_cand);
        self.sum_scale_ref_sq += other.sum_scale_ref_sq;
        self.sum_scale_diff_sq += other.sum_scale_diff_sq;
        self.sum_dequant_ref_sq += other.sum_dequant_ref_sq;
        self.sum_dequant_diff_sq += other.sum_dequant_diff_sq;
        self.sum_restored_f32_sq += other.sum_restored_f32_sq;
        self.sum_cand_vs_f32_sq += other.sum_cand_vs_f32_sq;
    }

    #[cfg(test)]
    pub(crate) fn dequant_rel_l2_vs_f32_wire(&self) -> Option<f64> {
        if self.scale_nonfinite_count > 0 {
            return None;
        }
        if self.sum_dequant_ref_sq == 0.0 {
            return Some(0.0);
        }
        Some((self.sum_dequant_diff_sq / self.sum_dequant_ref_sq).sqrt())
    }
}

/// Complete 5-tap statistics bundle for one layer, one workload slice, or global totals.
#[derive(Clone, Debug, Default)]
pub(crate) struct FiveTapBundle {
    pub(crate) routed_rows: u64,
    // Tap 1: fc1 pre-inverse-H128 (up_accum F32 vs simulated FP16 / BF16)
    pub(crate) tap1_fc1_fp16: PairedTapStats,
    pub(crate) tap1_fc1_bf16: PairedTapStats,
    // Tap 2: uh * svu pre-ReLU2 (F32 vs BF16, and vs Tap 1 FP16 -> BF16)
    pub(crate) tap2_pre_relu2_bf16: PairedTapStats,
    pub(crate) tap2_pre_relu2_from_fp16_fc1: PairedTapStats,
    // Tap 3: ReLU2 output (F32 max(0,u)^2 vs captured shipping BF16 activation, and vs Tap 1 FP16)
    pub(crate) tap3_relu2_shipping_bf16: PairedTapStats,
    pub(crate) tap3_relu2_from_fp16_fc1: PairedTapStats,
    // Tap 4: activated pre-fc2 (F32 fwdH128(act*down_suh) vs captured shipping FP16 down_rotated & sim BF16)
    pub(crate) tap4_activated_shipping_fp16: PairedTapStats,
    pub(crate) tap4_activated_sim_bf16: PairedTapStats,
    // Tap 5: fc2 pre-inverse-H128 (captured shipping F32 down_accum vs sim FP16 & sim BF16)
    pub(crate) tap5_fc2_fp16: PairedTapStats,
    pub(crate) tap5_fc2_bf16: PairedTapStats,
    // Tap 5 downstream: invH128(down_accum)*down_svh & wire scales (i8, fp8, nvfp4r)
    pub(crate) tap5_restored_fp16: PairedTapStats,
    pub(crate) tap5_restored_bf16: PairedTapStats,
    pub(crate) wire_i8_fp16: WireCodecStats,
    pub(crate) wire_i8_bf16: WireCodecStats,
    pub(crate) wire_fp8_fp16: WireCodecStats,
    pub(crate) wire_fp8_bf16: WireCodecStats,
    pub(crate) wire_nvfp4r_fp16: WireCodecStats,
    pub(crate) wire_nvfp4r_bf16: WireCodecStats,
    // Self-verification: max |CPU H128/ReLU2 - GPU captured scratch|
    pub(crate) crosscheck_tap3_gpu_vs_cpu_max_abs: f64,
    pub(crate) crosscheck_tap4_gpu_vs_cpu_max_abs: f64,
}

impl FiveTapBundle {
    pub(crate) fn merge(&mut self, other: &Self) {
        self.routed_rows += other.routed_rows;
        self.tap1_fc1_fp16.merge(&other.tap1_fc1_fp16);
        self.tap1_fc1_bf16.merge(&other.tap1_fc1_bf16);
        self.tap2_pre_relu2_bf16.merge(&other.tap2_pre_relu2_bf16);
        self.tap2_pre_relu2_from_fp16_fc1
            .merge(&other.tap2_pre_relu2_from_fp16_fc1);
        self.tap3_relu2_shipping_bf16
            .merge(&other.tap3_relu2_shipping_bf16);
        self.tap3_relu2_from_fp16_fc1
            .merge(&other.tap3_relu2_from_fp16_fc1);
        self.tap4_activated_shipping_fp16
            .merge(&other.tap4_activated_shipping_fp16);
        self.tap4_activated_sim_bf16
            .merge(&other.tap4_activated_sim_bf16);
        self.tap5_fc2_fp16.merge(&other.tap5_fc2_fp16);
        self.tap5_fc2_bf16.merge(&other.tap5_fc2_bf16);
        self.tap5_restored_fp16.merge(&other.tap5_restored_fp16);
        self.tap5_restored_bf16.merge(&other.tap5_restored_bf16);
        self.wire_i8_fp16.merge(&other.wire_i8_fp16);
        self.wire_i8_bf16.merge(&other.wire_i8_bf16);
        self.wire_fp8_fp16.merge(&other.wire_fp8_fp16);
        self.wire_fp8_bf16.merge(&other.wire_fp8_bf16);
        self.wire_nvfp4r_fp16.merge(&other.wire_nvfp4r_fp16);
        self.wire_nvfp4r_bf16.merge(&other.wire_nvfp4r_bf16);
        self.crosscheck_tap3_gpu_vs_cpu_max_abs = self
            .crosscheck_tap3_gpu_vs_cpu_max_abs
            .max(other.crosscheck_tap3_gpu_vs_cpu_max_abs);
        self.crosscheck_tap4_gpu_vs_cpu_max_abs = self
            .crosscheck_tap4_gpu_vs_cpu_max_abs
            .max(other.crosscheck_tap4_gpu_vs_cpu_max_abs);
    }

    pub(crate) fn to_serializable(&self) -> SerializableFiveTapBundle {
        SerializableFiveTapBundle {
            routed_rows: self.routed_rows,
            tap1_fc1_fp16: self.tap1_fc1_fp16.to_serializable(StoredFormat::Fp16),
            tap1_fc1_bf16: self.tap1_fc1_bf16.to_serializable(StoredFormat::Bf16),
            tap2_pre_relu2_bf16: self.tap2_pre_relu2_bf16.to_serializable(StoredFormat::Bf16),
            tap2_pre_relu2_from_fp16_fc1: self
                .tap2_pre_relu2_from_fp16_fc1
                .to_serializable(StoredFormat::Bf16),
            tap3_relu2_shipping_bf16: self
                .tap3_relu2_shipping_bf16
                .to_serializable(StoredFormat::Bf16),
            tap3_relu2_from_fp16_fc1: self
                .tap3_relu2_from_fp16_fc1
                .to_serializable(StoredFormat::Bf16),
            tap4_activated_shipping_fp16: self
                .tap4_activated_shipping_fp16
                .to_serializable(StoredFormat::Fp16),
            tap4_activated_sim_bf16: self
                .tap4_activated_sim_bf16
                .to_serializable(StoredFormat::Bf16),
            tap5_fc2_fp16: self.tap5_fc2_fp16.to_serializable(StoredFormat::Fp16),
            tap5_fc2_bf16: self.tap5_fc2_bf16.to_serializable(StoredFormat::Bf16),
            tap5_restored_fp16: self.tap5_restored_fp16.to_serializable(StoredFormat::Fp16),
            tap5_restored_bf16: self.tap5_restored_bf16.to_serializable(StoredFormat::Bf16),
            wire_i8_fp16: self.wire_i8_fp16.clone(),
            wire_i8_bf16: self.wire_i8_bf16.clone(),
            wire_fp8_fp16: self.wire_fp8_fp16.clone(),
            wire_fp8_bf16: self.wire_fp8_bf16.clone(),
            wire_nvfp4r_fp16: self.wire_nvfp4r_fp16.clone(),
            wire_nvfp4r_bf16: self.wire_nvfp4r_bf16.clone(),
            crosscheck_tap3_gpu_vs_cpu_max_abs: self.crosscheck_tap3_gpu_vs_cpu_max_abs,
            crosscheck_tap4_gpu_vs_cpu_max_abs: self.crosscheck_tap4_gpu_vs_cpu_max_abs,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct SerializableFiveTapBundle {
    pub(crate) routed_rows: u64,
    pub(crate) tap1_fc1_fp16: SerializablePairedTapStats,
    pub(crate) tap1_fc1_bf16: SerializablePairedTapStats,
    pub(crate) tap2_pre_relu2_bf16: SerializablePairedTapStats,
    pub(crate) tap2_pre_relu2_from_fp16_fc1: SerializablePairedTapStats,
    pub(crate) tap3_relu2_shipping_bf16: SerializablePairedTapStats,
    pub(crate) tap3_relu2_from_fp16_fc1: SerializablePairedTapStats,
    pub(crate) tap4_activated_shipping_fp16: SerializablePairedTapStats,
    pub(crate) tap4_activated_sim_bf16: SerializablePairedTapStats,
    pub(crate) tap5_fc2_fp16: SerializablePairedTapStats,
    pub(crate) tap5_fc2_bf16: SerializablePairedTapStats,
    pub(crate) tap5_restored_fp16: SerializablePairedTapStats,
    pub(crate) tap5_restored_bf16: SerializablePairedTapStats,
    pub(crate) wire_i8_fp16: WireCodecStats,
    pub(crate) wire_i8_bf16: WireCodecStats,
    pub(crate) wire_fp8_fp16: WireCodecStats,
    pub(crate) wire_fp8_bf16: WireCodecStats,
    pub(crate) wire_nvfp4r_fp16: WireCodecStats,
    pub(crate) wire_nvfp4r_bf16: WireCodecStats,
    pub(crate) crosscheck_tap3_gpu_vs_cpu_max_abs: f64,
    pub(crate) crosscheck_tap4_gpu_vs_cpu_max_abs: f64,
}

// =============================================================================
// Static Step 0A Decision Rules (RFC §4.1A, #1828-R2-4, #1829-I2)
// =============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Tap1Fc1Decision {
    LockFp16Fc1,
    LockBf16Fc1,
    Hold,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Tap4ActivatedDecision {
    PassFp16Activated,
    HoldExplicitActivatedAbi,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Tap5Fc2Decision {
    LockFp16Fc2,
    LockBf16Fc2,
    Hold,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum OverallStep0aVerdict {
    GoFp16Fc2,
    GoBf16Fc2,
    Hold,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct Step0aDecision {
    pub(crate) tap1_fc1: Tap1Fc1Decision,
    pub(crate) tap1_fp16_eval: TapBarEvaluation,
    pub(crate) tap1_bf16_eval: TapBarEvaluation,
    pub(crate) tap4_activated_independent: Tap4ActivatedDecision,
    pub(crate) tap4_fp16_eval: TapBarEvaluation,
    pub(crate) tap4_bf16_eval: TapBarEvaluation,
    pub(crate) tap5_fc2: Tap5Fc2Decision,
    pub(crate) tap5_fp16_eval: TapBarEvaluation,
    pub(crate) tap5_bf16_eval: TapBarEvaluation,
    pub(crate) overall: OverallStep0aVerdict,
    pub(crate) reasons: Vec<String>,
}

/// Decide Step 0A static precision & independent activated-buffer ABI strictly
/// from the paired 5-tap metrics (zero value-dependent fallback; `fidelity.rs`
/// `verdict()` deferred to Phase 1a per RFC §4.1A & `#1828-R2-4`).
pub(crate) fn evaluate_step0a_decision(bundle: &FiveTapBundle) -> Step0aDecision {
    let tap1_fp16_eval = bundle.tap1_fc1_fp16.evaluate(StoredFormat::Fp16);
    let tap1_bf16_eval = bundle.tap1_fc1_bf16.evaluate(StoredFormat::Bf16);
    let tap1_fc1 = if tap1_fp16_eval.pass {
        Tap1Fc1Decision::LockFp16Fc1
    } else if tap1_bf16_eval.pass {
        Tap1Fc1Decision::LockBf16Fc1
    } else {
        Tap1Fc1Decision::Hold
    };

    // Tap 4 (activated pre-fc2) is evaluated STRICTLY INDEPENDENTLY of Tap 1 (fc1):
    // changing fc1 dtype alone does NOT resolve activated-buffer spill/underflow (#1829-I2).
    let tap4_fp16_eval = bundle
        .tap4_activated_shipping_fp16
        .evaluate(StoredFormat::Fp16);
    let tap4_bf16_eval = bundle.tap4_activated_sim_bf16.evaluate(StoredFormat::Bf16);
    let tap4_activated_independent = if tap4_fp16_eval.pass {
        Tap4ActivatedDecision::PassFp16Activated
    } else {
        Tap4ActivatedDecision::HoldExplicitActivatedAbi
    };

    // Tap 5 (fc2_dtype) decided strictly on Tap 5 range & error alone in Step 0 (#1828-R2-4).
    let tap5_fp16_eval = bundle.tap5_fc2_fp16.evaluate(StoredFormat::Fp16);
    let tap5_bf16_eval = bundle.tap5_fc2_bf16.evaluate(StoredFormat::Bf16);
    let tap5_fc2 = if tap5_fp16_eval.pass {
        Tap5Fc2Decision::LockFp16Fc2
    } else if tap5_bf16_eval.pass {
        Tap5Fc2Decision::LockBf16Fc2
    } else {
        Tap5Fc2Decision::Hold
    };

    let mut reasons = Vec::new();
    if tap1_fc1 != Tap1Fc1Decision::LockFp16Fc1 {
        reasons.push(format!(
            "tap1_fc1_fp16 failed {:?} -> {:?}",
            tap1_fp16_eval.failed_bars, tap1_fc1
        ));
    }
    if tap4_activated_independent != Tap4ActivatedDecision::PassFp16Activated {
        reasons.push(format!(
            "tap4_activated_fp16 failed {:?} (independent of fc1; sim_bf16 pass={})",
            tap4_fp16_eval.failed_bars, tap4_bf16_eval.pass
        ));
    }
    if tap5_fc2 != Tap5Fc2Decision::LockFp16Fc2 {
        reasons.push(format!(
            "tap5_fc2_fp16 failed {:?} -> {:?}",
            tap5_fp16_eval.failed_bars, tap5_fc2
        ));
    }

    let overall = if tap1_fc1 == Tap1Fc1Decision::Hold
        || tap4_activated_independent == Tap4ActivatedDecision::HoldExplicitActivatedAbi
        || tap5_fc2 == Tap5Fc2Decision::Hold
    {
        OverallStep0aVerdict::Hold
    } else if tap5_fc2 == Tap5Fc2Decision::LockFp16Fc2 {
        OverallStep0aVerdict::GoFp16Fc2
    } else {
        OverallStep0aVerdict::GoBf16Fc2
    };

    Step0aDecision {
        tap1_fc1,
        tap1_fp16_eval,
        tap1_bf16_eval,
        tap4_activated_independent,
        tap4_fp16_eval,
        tap4_bf16_eval,
        tap5_fc2,
        tap5_fp16_eval,
        tap5_bf16_eval,
        overall,
        reasons,
    }
}

// =============================================================================
// Per-Expert Core Evaluation (Pure CPU, Unit-Testable Without GPU)
// =============================================================================

/// Scratch buffers reused per worker thread so the hot loop does zero heap allocations.
#[derive(Default)]
struct WorkerScratch {
    up_fp16: Vec<f32>,
    up_bf16: Vec<f32>,
    u_pre_f32: Vec<f32>,
    u_bf16_from_f32: Vec<f32>,
    u_from_fp16_f32: Vec<f32>,
    u_from_fp16_bf16: Vec<f32>,
    relu2_pre_f32: Vec<f32>,
    relu2_ship_bf16: Vec<f32>,
    relu2_from_fp16_bf16: Vec<f32>,
    act_scaled_f32: Vec<f32>,
    act_rot_pre_f32: Vec<f32>,
    act_rot_ship_fp16: Vec<f32>,
    act_rot_sim_bf16: Vec<f32>,
    dn_fp16: Vec<f32>,
    dn_bf16: Vec<f32>,
    restored_f32: Vec<f32>,
    restored_fp16: Vec<f32>,
    restored_bf16: Vec<f32>,
    dq_ref: Vec<f32>,
    dq_fp16: Vec<f32>,
    dq_bf16: Vec<f32>,
    sc_ref: Vec<f32>,
    sc_fp16: Vec<f32>,
    sc_bf16: Vec<f32>,
}

impl WorkerScratch {
    fn ensure_sizes(&mut self, w: usize, h: usize) {
        for v in [
            &mut self.up_fp16,
            &mut self.up_bf16,
            &mut self.u_pre_f32,
            &mut self.u_bf16_from_f32,
            &mut self.u_from_fp16_f32,
            &mut self.u_from_fp16_bf16,
            &mut self.relu2_pre_f32,
            &mut self.relu2_ship_bf16,
            &mut self.relu2_from_fp16_bf16,
            &mut self.act_scaled_f32,
            &mut self.act_rot_pre_f32,
            &mut self.act_rot_ship_fp16,
            &mut self.act_rot_sim_bf16,
        ] {
            v.resize(w, 0.0);
        }
        for v in [
            &mut self.dn_fp16,
            &mut self.dn_bf16,
            &mut self.restored_f32,
            &mut self.restored_fp16,
            &mut self.restored_bf16,
            &mut self.dq_ref,
            &mut self.dq_fp16,
            &mut self.dq_bf16,
        ] {
            v.resize(h, 0.0);
        }
        let max_scales = h / 16; // nvfp4r has H/16 = 512 scales
        self.sc_ref.resize(max_scales, 0.0);
        self.sc_fp16.resize(max_scales, 0.0);
        self.sc_bf16.resize(max_scales, 0.0);
    }
}

/// Immutable resident checkpoint rotation scales for one `(layer, expert)` (in F32).
#[derive(Clone, Debug)]
pub(crate) struct CachedExpertScales {
    pub(crate) up_svh: Vec<f32>,
    pub(crate) down_suh: Vec<f32>,
    pub(crate) down_svh: Vec<f32>,
}

/// One captured expert execution slab from the 4 shipping scratch buffers.
pub(crate) struct ExpertTapSlab {
    pub(crate) layer: usize,
    pub(crate) width: usize,
    pub(crate) rows: usize,
    pub(crate) row_metas: Vec<RowMeta>,
    pub(crate) scales: Arc<CachedExpertScales>,
    pub(crate) up_accum: Vec<f32>,     // [rows, width] F32
    pub(crate) activation: Vec<u16>,   // [rows, width] BF16 raw bits
    pub(crate) down_rotated: Vec<u16>, // [rows, width] FP16 raw bits
    pub(crate) down_accum: Vec<f32>,   // [rows, HIDDEN] F32
    pub(crate) wire_stride: usize,
}

impl ExpertTapSlab {
    /// Exact dynamic host payload footprint (in bytes) of this slab's owned buffers
    /// (excluding the `Arc`-shared `CachedExpertScales` resident in `scale_cache`).
    pub(crate) fn payload_bytes(&self) -> usize {
        self.row_metas
            .len()
            .saturating_mul(std::mem::size_of::<RowMeta>())
            .saturating_add(
                self.up_accum
                    .len()
                    .saturating_mul(std::mem::size_of::<f32>()),
            )
            .saturating_add(
                self.activation
                    .len()
                    .saturating_mul(std::mem::size_of::<u16>()),
            )
            .saturating_add(
                self.down_rotated
                    .len()
                    .saturating_mul(std::mem::size_of::<u16>()),
            )
            .saturating_add(
                self.down_accum
                    .len()
                    .saturating_mul(std::mem::size_of::<f32>()),
            )
    }
}

/// Per-slab accumulated deltas merged into `AuditAccumulator` under lock.
#[derive(Default)]
struct SlabDelta {
    layer: usize,
    layer_bundle: FiveTapBundle,
    buckets: [FiveTapBundle; 5],
}

fn process_slab(slab: &ExpertTapSlab, scratch: &mut WorkerScratch) -> SlabDelta {
    let w = slab.width;
    let h = HIDDEN;
    let n = slab.rows;
    scratch.ensure_sizes(w, h);

    let mut delta = SlabDelta {
        layer: slab.layer,
        ..Default::default()
    };

    // Identify the worst-magnitude Tap 5 row in this slab so wire-quant always audits it
    // even when wire_stride > 1.
    let mut worst_row = 0usize;
    let mut worst_abs = -1.0f32;
    if slab.wire_stride > 1 {
        for r in 0..n {
            let row = &slab.down_accum[r * h..(r + 1) * h];
            let mut m = 0.0f32;
            for &v in row {
                let av = if v.is_finite() { v.abs() } else { f32::INFINITY };
                if av > m {
                    m = av;
                }
            }
            if m > worst_abs {
                worst_abs = m;
                worst_row = r;
            }
        }
    }

    let up_svh = &slab.scales.up_svh;
    let down_suh = &slab.scales.down_suh;
    let down_svh = &slab.scales.down_svh;

    for r in 0..n {
        let meta = slab.row_metas[r];
        let up_row = &slab.up_accum[r * w..(r + 1) * w];
        let act_bits = &slab.activation[r * w..(r + 1) * w];
        let drot_bits = &slab.down_rotated[r * w..(r + 1) * w];
        let dn_row = &slab.down_accum[r * h..(r + 1) * h];

        // --- Tap 1: fc1 pre-inverse-H128 ---
        for j in 0..w {
            let x = up_row[j];
            scratch.up_fp16[j] = sim_fp16(x);
            scratch.up_bf16[j] = sim_bf16(x);
        }

        // --- Tap 2: uh * svu pre-ReLU2 ---
        had128_row(up_row, &mut scratch.u_pre_f32);
        had128_row(&scratch.up_fp16, &mut scratch.u_from_fp16_f32);
        for j in 0..w {
            let sv = up_svh[j];
            let u = scratch.u_pre_f32[j] * sv;
            scratch.u_pre_f32[j] = u;
            scratch.u_bf16_from_f32[j] = sim_bf16(u);

            let uf = scratch.u_from_fp16_f32[j] * sv;
            scratch.u_from_fp16_f32[j] = uf;
            scratch.u_from_fp16_bf16[j] = sim_bf16(uf);
        }

        // --- Tap 3: ReLU2 output ---
        let mut xcheck_tap3 = 0.0f64;
        for j in 0..w {
            let u_pre = scratch.u_pre_f32[j];
            let r_pre = if u_pre > 0.0 { u_pre * u_pre } else { 0.0 };
            scratch.relu2_pre_f32[j] = r_pre;

            let gpu_act = bf16_bits_to_f32(act_bits[j]);
            scratch.relu2_ship_bf16[j] = gpu_act;

            // Exact shipping CPU mirror of trellis_transform.py:95-101 for GPU cross-check
            let u_ship_bf16 = scratch.u_bf16_from_f32[j];
            let u_pos = if u_ship_bf16 > 0.0 { u_ship_bf16 } else { 0.0 };
            let cpu_act = sim_bf16(u_pos * u_pos);
            if gpu_act.is_finite() && cpu_act.is_finite() {
                xcheck_tap3 = xcheck_tap3.max(f64::from((gpu_act - cpu_act).abs()));
            }

            let uf_bf16 = scratch.u_from_fp16_bf16[j];
            let uf_pos = if uf_bf16 > 0.0 { uf_bf16 } else { 0.0 };
            scratch.relu2_from_fp16_bf16[j] = sim_bf16(uf_pos * uf_pos);
        }

        // --- Tap 4: activated pre-fc2 (evaluated independently of fc1 dtype!) ---
        for j in 0..w {
            scratch.act_scaled_f32[j] = scratch.relu2_ship_bf16[j] * down_suh[j];
        }
        had128_row(&scratch.act_scaled_f32, &mut scratch.act_rot_pre_f32);
        let mut xcheck_tap4 = 0.0f64;
        for j in 0..w {
            let pre = scratch.act_rot_pre_f32[j];
            let gpu_drot = f16_bits_to_f32(drot_bits[j]);
            scratch.act_rot_ship_fp16[j] = gpu_drot;
            scratch.act_rot_sim_bf16[j] = sim_bf16(pre);
            let cpu_drot = sim_fp16(pre);
            if gpu_drot.is_finite() && cpu_drot.is_finite() {
                xcheck_tap4 = xcheck_tap4.max(f64::from((gpu_drot - cpu_drot).abs()));
            }
        }

        // --- Tap 5: fc2 pre-inverse-H128 ---
        for j in 0..h {
            let x = dn_row[j];
            scratch.dn_fp16[j] = sim_fp16(x);
            scratch.dn_bf16[j] = sim_bf16(x);
        }

        // --- Tap 5 downstream: invH128 + down_svh + wire quant (i8, fp8, nvfp4r) ---
        let audit_wire = slab.wire_stride <= 1
            || (r % slab.wire_stride == 0)
            || r == worst_row
            || meta.is_sink()
            || meta.is_decode();
        if audit_wire {
            had128_row(dn_row, &mut scratch.restored_f32);
            had128_row(&scratch.dn_fp16, &mut scratch.restored_fp16);
            had128_row(&scratch.dn_bf16, &mut scratch.restored_bf16);
            for j in 0..h {
                let sv = down_svh[j];
                scratch.restored_f32[j] *= sv;
                scratch.restored_fp16[j] *= sv;
                scratch.restored_bf16[j] *= sv;
            }
        }

        // Record into layer bundle + every matching workload bucket
        let mut targets: [Option<usize>; 5] = [None; 5];
        let mut nt = 0usize;
        targets[nt] = Some(0); // All
        nt += 1;
        if meta.is_prefill() {
            targets[nt] = Some(1);
            nt += 1;
        }
        if meta.is_sink() {
            targets[nt] = Some(2);
            nt += 1;
        }
        if meta.is_long_context() {
            targets[nt] = Some(3);
            nt += 1;
        }
        if meta.is_decode() {
            targets[nt] = Some(4);
            nt += 1;
        }

        // Helper closure to update a single FiveTapBundle for this row
        let update_bundle = |b: &mut FiveTapBundle| {
            b.routed_rows += 1;
            b.tap1_fc1_fp16.record_slice(up_row, &scratch.up_fp16);
            b.tap1_fc1_bf16.record_slice(up_row, &scratch.up_bf16);
            b.tap2_pre_relu2_bf16
                .record_slice(&scratch.u_pre_f32, &scratch.u_bf16_from_f32);
            b.tap2_pre_relu2_from_fp16_fc1
                .record_slice(&scratch.u_pre_f32, &scratch.u_from_fp16_bf16);
            b.tap3_relu2_shipping_bf16
                .record_slice(&scratch.relu2_pre_f32, &scratch.relu2_ship_bf16);
            b.tap3_relu2_from_fp16_fc1
                .record_slice(&scratch.relu2_pre_f32, &scratch.relu2_from_fp16_bf16);
            b.tap4_activated_shipping_fp16
                .record_slice(&scratch.act_rot_pre_f32, &scratch.act_rot_ship_fp16);
            b.tap4_activated_sim_bf16
                .record_slice(&scratch.act_rot_pre_f32, &scratch.act_rot_sim_bf16);
            b.tap5_fc2_fp16.record_slice(dn_row, &scratch.dn_fp16);
            b.tap5_fc2_bf16.record_slice(dn_row, &scratch.dn_bf16);
            if audit_wire {
                b.tap5_restored_fp16
                    .record_slice(&scratch.restored_f32, &scratch.restored_fp16);
                b.tap5_restored_bf16
                    .record_slice(&scratch.restored_f32, &scratch.restored_bf16);
            }
            b.crosscheck_tap3_gpu_vs_cpu_max_abs =
                b.crosscheck_tap3_gpu_vs_cpu_max_abs.max(xcheck_tap3);
            b.crosscheck_tap4_gpu_vs_cpu_max_abs =
                b.crosscheck_tap4_gpu_vs_cpu_max_abs.max(xcheck_tap4);
        };

        update_bundle(&mut delta.layer_bundle);
        for t in targets[..nt].iter().flatten() {
            update_bundle(&mut delta.buckets[*t]);
        }

        // Compute wire-quant codecs once for this row, then record into layer + matching buckets.
        if audit_wire {
            // i8 (per-64 -> 128 scales)
            let n_i8 = h / 64;
            let (nf_r, ov_r) = quant_dequant_i8_row(
                &scratch.restored_f32,
                &mut scratch.dq_ref,
                &mut scratch.sc_ref[..n_i8],
            );
            let (nf_f, ov_f) = quant_dequant_i8_row(
                &scratch.restored_fp16,
                &mut scratch.dq_fp16,
                &mut scratch.sc_fp16[..n_i8],
            );
            let (nf_b, ov_b) = quant_dequant_i8_row(
                &scratch.restored_bf16,
                &mut scratch.dq_bf16,
                &mut scratch.sc_bf16[..n_i8],
            );
            delta.layer_bundle.wire_i8_fp16.record_row(
                &scratch.restored_f32,
                &scratch.dq_ref,
                &scratch.dq_fp16,
                &scratch.sc_ref[..n_i8],
                &scratch.sc_fp16[..n_i8],
                nf_r + nf_f,
                ov_r + ov_f,
            );
            delta.layer_bundle.wire_i8_bf16.record_row(
                &scratch.restored_f32,
                &scratch.dq_ref,
                &scratch.dq_bf16,
                &scratch.sc_ref[..n_i8],
                &scratch.sc_bf16[..n_i8],
                nf_r + nf_b,
                ov_r + ov_b,
            );
            for t in targets[..nt].iter().flatten() {
                delta.buckets[*t].wire_i8_fp16.record_row(
                    &scratch.restored_f32,
                    &scratch.dq_ref,
                    &scratch.dq_fp16,
                    &scratch.sc_ref[..n_i8],
                    &scratch.sc_fp16[..n_i8],
                    nf_r + nf_f,
                    ov_r + ov_f,
                );
                delta.buckets[*t].wire_i8_bf16.record_row(
                    &scratch.restored_f32,
                    &scratch.dq_ref,
                    &scratch.dq_bf16,
                    &scratch.sc_ref[..n_i8],
                    &scratch.sc_bf16[..n_i8],
                    nf_r + nf_b,
                    ov_r + ov_b,
                );
            }

            // fp8 (per-32 -> 256 scales)
            let n_fp8 = h / 32;
            let (nf_r, ov_r) = quant_dequant_fp8_row(
                &scratch.restored_f32,
                &mut scratch.dq_ref,
                &mut scratch.sc_ref[..n_fp8],
            );
            let (nf_f, ov_f) = quant_dequant_fp8_row(
                &scratch.restored_fp16,
                &mut scratch.dq_fp16,
                &mut scratch.sc_fp16[..n_fp8],
            );
            let (nf_b, ov_b) = quant_dequant_fp8_row(
                &scratch.restored_bf16,
                &mut scratch.dq_bf16,
                &mut scratch.sc_bf16[..n_fp8],
            );
            delta.layer_bundle.wire_fp8_fp16.record_row(
                &scratch.restored_f32,
                &scratch.dq_ref,
                &scratch.dq_fp16,
                &scratch.sc_ref[..n_fp8],
                &scratch.sc_fp16[..n_fp8],
                nf_r + nf_f,
                ov_r + ov_f,
            );
            delta.layer_bundle.wire_fp8_bf16.record_row(
                &scratch.restored_f32,
                &scratch.dq_ref,
                &scratch.dq_bf16,
                &scratch.sc_ref[..n_fp8],
                &scratch.sc_bf16[..n_fp8],
                nf_r + nf_b,
                ov_r + ov_b,
            );
            for t in targets[..nt].iter().flatten() {
                delta.buckets[*t].wire_fp8_fp16.record_row(
                    &scratch.restored_f32,
                    &scratch.dq_ref,
                    &scratch.dq_fp16,
                    &scratch.sc_ref[..n_fp8],
                    &scratch.sc_fp16[..n_fp8],
                    nf_r + nf_f,
                    ov_r + ov_f,
                );
                delta.buckets[*t].wire_fp8_bf16.record_row(
                    &scratch.restored_f32,
                    &scratch.dq_ref,
                    &scratch.dq_bf16,
                    &scratch.sc_ref[..n_fp8],
                    &scratch.sc_bf16[..n_fp8],
                    nf_r + nf_b,
                    ov_r + ov_b,
                );
            }

            // nvfp4r (per-16 -> 512 scales)
            let n_fp4 = h / 16;
            let (nf_r, ov_r) = quant_dequant_nvfp4r_row(
                &scratch.restored_f32,
                &mut scratch.dq_ref,
                &mut scratch.sc_ref[..n_fp4],
            );
            let (nf_f, ov_f) = quant_dequant_nvfp4r_row(
                &scratch.restored_fp16,
                &mut scratch.dq_fp16,
                &mut scratch.sc_fp16[..n_fp4],
            );
            let (nf_b, ov_b) = quant_dequant_nvfp4r_row(
                &scratch.restored_bf16,
                &mut scratch.dq_bf16,
                &mut scratch.sc_bf16[..n_fp4],
            );
            delta.layer_bundle.wire_nvfp4r_fp16.record_row(
                &scratch.restored_f32,
                &scratch.dq_ref,
                &scratch.dq_fp16,
                &scratch.sc_ref[..n_fp4],
                &scratch.sc_fp16[..n_fp4],
                nf_r + nf_f,
                ov_r + ov_f,
            );
            delta.layer_bundle.wire_nvfp4r_bf16.record_row(
                &scratch.restored_f32,
                &scratch.dq_ref,
                &scratch.dq_bf16,
                &scratch.sc_ref[..n_fp4],
                &scratch.sc_bf16[..n_fp4],
                nf_r + nf_b,
                ov_r + ov_b,
            );
            for t in targets[..nt].iter().flatten() {
                delta.buckets[*t].wire_nvfp4r_fp16.record_row(
                    &scratch.restored_f32,
                    &scratch.dq_ref,
                    &scratch.dq_fp16,
                    &scratch.sc_ref[..n_fp4],
                    &scratch.sc_fp16[..n_fp4],
                    nf_r + nf_f,
                    ov_r + ov_f,
                );
                delta.buckets[*t].wire_nvfp4r_bf16.record_row(
                    &scratch.restored_f32,
                    &scratch.dq_ref,
                    &scratch.dq_bf16,
                    &scratch.sc_ref[..n_fp4],
                    &scratch.sc_bf16[..n_fp4],
                    nf_r + nf_b,
                    ov_r + ov_b,
                );
            }
        }
    }

    delta
}

// =============================================================================
// JSON Report Schema & Background Async Pool
// =============================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct RankTapAuditReport {
    pub(crate) schema_version: u32,
    pub(crate) host: String,
    pub(crate) rank: usize,
    pub(crate) world: usize,
    pub(crate) owner: String,
    pub(crate) updated_unix_ns: u64,
    pub(crate) waves_audited: u64,
    pub(crate) wire_stride: usize,
    pub(crate) layers_present: Vec<usize>,
    pub(crate) thresholds: ThresholdSpec,
    pub(crate) decision: Step0aDecision,
    pub(crate) global: SerializableFiveTapBundle,
    pub(crate) buckets: BTreeMap<String, SerializableFiveTapBundle>,
    pub(crate) per_layer: BTreeMap<usize, SerializableFiveTapBundle>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct ThresholdSpec {
    pub(crate) fp16_max: f64,
    pub(crate) fp16_headroom_max: f64,
    pub(crate) bf16_max: f64,
    pub(crate) bf16_headroom_max: f64,
    pub(crate) count_gt_threshold: f32,
    pub(crate) max_underflow_rate: f64,
    pub(crate) max_rel_l2: f64,
}

impl Default for ThresholdSpec {
    fn default() -> Self {
        Self {
            fp16_max: FP16_MAX,
            fp16_headroom_max: FP16_HEADROOM_MAX,
            bf16_max: BF16_MAX,
            bf16_headroom_max: BF16_HEADROOM_MAX,
            count_gt_threshold: COUNT_GT_2P14_THRESHOLD,
            max_underflow_rate: MAX_UNDERFLOW_RATE,
            max_rel_l2: MAX_REL_L2,
        }
    }
}

struct AuditAccumulator {
    waves_audited: u64,
    buckets: [FiveTapBundle; 5],
    per_layer: BTreeMap<usize, FiveTapBundle>,
    layers_since_flush: BTreeSet<usize>,
    dirty: bool,
    flushes_completed: u64,
    last_flush: Instant,
}

impl AuditAccumulator {
    fn new() -> Self {
        Self {
            waves_audited: 0,
            buckets: std::array::from_fn(|_| FiveTapBundle::default()),
            per_layer: BTreeMap::new(),
            layers_since_flush: BTreeSet::new(),
            dirty: false,
            flushes_completed: 0,
            last_flush: Instant::now(),
        }
    }

    fn merge_delta(&mut self, delta: &SlabDelta) {
        self.per_layer
            .entry(delta.layer)
            .or_default()
            .merge(&delta.layer_bundle);
        for (dst, src) in self.buckets.iter_mut().zip(delta.buckets.iter()) {
            if src.routed_rows > 0 {
                dst.merge(src);
            }
        }
        self.layers_since_flush.insert(delta.layer);
        self.dirty = true;
    }

    fn snapshot(&self, meta: &ReportMeta) -> RankTapAuditReport {
        let updated_unix_ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos().min(u64::MAX as u128) as u64);
        let mut buckets = BTreeMap::new();
        for (idx, bucket) in WorkloadBucket::ALL_BUCKETS.iter().enumerate() {
            buckets.insert(bucket.as_str().to_string(), self.buckets[idx].to_serializable());
        }
        let mut per_layer = BTreeMap::new();
        for (&layer, bundle) in &self.per_layer {
            per_layer.insert(layer, bundle.to_serializable());
        }
        let layers_present: Vec<usize> = self.per_layer.keys().copied().collect();
        let decision = evaluate_step0a_decision(&self.buckets[0]);
        RankTapAuditReport {
            schema_version: 1,
            host: meta.host.clone(),
            rank: meta.rank,
            world: meta.world,
            owner: meta.owner.clone(),
            updated_unix_ns,
            waves_audited: self.waves_audited,
            wire_stride: meta.wire_stride,
            layers_present,
            thresholds: ThresholdSpec::default(),
            decision,
            global: self.buckets[0].to_serializable(),
            buckets,
            per_layer,
        }
    }
}

#[derive(Clone)]
struct ReportMeta {
    host: String,
    rank: usize,
    world: usize,
    owner: String,
    output_path: PathBuf,
    wire_stride: usize,
    expected_layer_count: usize,
    expected_last_layer: Option<usize>,
    flush_interval: Duration,
}

struct QueueState {
    queue: VecDeque<(ExpertTapSlab, usize)>,
    queued_bytes: usize,
    in_flight: usize,
    closed: bool,
    max_queued_slabs: usize,
    max_queued_bytes: usize,
}

const MAX_QUEUED_SLABS: usize = 128;
const MAX_QUEUED_BYTES: usize = 256 * 1024 * 1024;
const PERIODIC_FLUSH_INTERVAL: Duration = Duration::from_secs(5);
const IDLE_FLUSH_INTERVAL: Duration = Duration::from_millis(500);

static TEMP_FILE_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FlushTrigger {
    Periodic,
    FullLayerCoverage,
    IdleCompletion,
    Force,
}

fn lock_or_recover<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|poisoned| {
        tracing::warn!("recovering poisoned Ergo tap audit mutex");
        poisoned.into_inner()
    })
}

fn wait_or_recover<'a, T>(cvar: &Condvar, guard: MutexGuard<'a, T>) -> MutexGuard<'a, T> {
    cvar.wait(guard).unwrap_or_else(|poisoned| {
        tracing::warn!("recovering poisoned Ergo tap audit condvar wait");
        poisoned.into_inner()
    })
}

fn expected_layer_coverage(resident_layers: &[usize]) -> (usize, Option<usize>) {
    if resident_layers.is_empty() {
        (ERGO_ROUTED_LAYERS, Some(ERGO_ROUTED_LAYERS))
    } else {
        let unique: BTreeSet<usize> = resident_layers.iter().copied().collect();
        (unique.len(), unique.iter().next_back().copied())
    }
}

fn enqueue_slab_into(queue_state: &(Mutex<QueueState>, Condvar, Condvar), slab: ExpertTapSlab) {
    let slab_bytes = slab.payload_bytes();
    let (lock, not_empty, not_full) = queue_state;
    let mut st = lock_or_recover(lock);
    // Bound both slab count and queued host bytes. Always admit a single slab when
    // `queued_slabs == 0` so an oversized prefill wave can never deadlock.
    while !st.closed
        && (st.queue.len() >= st.max_queued_slabs
            || (!st.queue.is_empty()
                && st.queued_bytes.saturating_add(slab_bytes) > st.max_queued_bytes))
    {
        st = wait_or_recover(not_full, st);
    }
    if !st.closed {
        st.in_flight += 1;
        st.queued_bytes = st.queued_bytes.saturating_add(slab_bytes);
        st.queue.push_back((slab, slab_bytes));
        not_empty.notify_one();
    }
}

fn pop_slab_from(queue_state: &(Mutex<QueueState>, Condvar, Condvar)) -> Option<ExpertTapSlab> {
    let (lock, not_empty, not_full) = queue_state;
    let mut st = lock_or_recover(lock);
    while st.queue.is_empty() && !st.closed {
        st = wait_or_recover(not_empty, st);
    }
    match st.queue.pop_front() {
        Some((slab, slab_bytes)) => {
            st.queued_bytes = st.queued_bytes.saturating_sub(slab_bytes);
            not_full.notify_all();
            Some(slab)
        }
        None => None,
    }
}

fn safe_name(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if cleaned.is_empty() {
        "unknown".into()
    } else {
        cleaned
    }
}

fn owner_slug(owner: ExecutionOwner) -> String {
    match owner {
        ExecutionOwner::Prefill => "prefill".into(),
        ExecutionOwner::Decode(lane) => format!("decode{lane}"),
    }
}

fn unique_temp_path(path: &Path) -> PathBuf {
    let pid = std::process::id();
    let seq = TEMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
    let mut tmp_name = path
        .file_name()
        .map(OsString::from)
        .unwrap_or_else(|| OsString::from("ergo-tap-audit.json"));
    tmp_name.push(format!(".{pid}.{seq}.tmp"));
    path.with_file_name(tmp_name)
}

fn write_report_atomic(path: &Path, report: &RankTapAuditReport) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("creating tap audit dir {}", parent.display()))?;
        }
    }
    let tmp = unique_temp_path(path);
    let bytes = serde_json::to_vec_pretty(report).context("serializing Ergo tap audit report")?;
    if let Err(err) = std::fs::write(&tmp, &bytes) {
        let _ = std::fs::remove_file(&tmp);
        return Err(err)
            .with_context(|| format!("writing temp tap audit report {}", tmp.display()));
    }
    if let Err(err) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(err).with_context(|| {
            format!(
                "atomically publishing tap audit report {} -> {}",
                tmp.display(),
                path.display()
            )
        });
    }
    Ok(())
}

/// Serialize snapshotting and atomic publication under `flush_lock` (lock order:
/// `flush_lock -> acc -> queue_state`) so concurrent flushes never race on disk and
/// older snapshots can never overwrite newer ones.
fn flush_report(
    flush_lock: &Mutex<()>,
    acc: &Mutex<AuditAccumulator>,
    meta: &ReportMeta,
    trigger: FlushTrigger,
) -> Result<bool> {
    let _flush_guard = lock_or_recover(flush_lock);
    let report = {
        let mut acc_guard = lock_or_recover(acc);
        let should_write = match trigger {
            FlushTrigger::Force => {
                acc_guard.dirty || (acc_guard.waves_audited > 0 && acc_guard.flushes_completed == 0)
            }
            FlushTrigger::IdleCompletion => acc_guard.dirty,
            FlushTrigger::FullLayerCoverage => {
                acc_guard.dirty
                    && meta.expected_layer_count > 0
                    && acc_guard.layers_since_flush.len() >= meta.expected_layer_count
            }
            FlushTrigger::Periodic => {
                acc_guard.dirty && acc_guard.last_flush.elapsed() >= meta.flush_interval
            }
        };
        if !should_write {
            return Ok(false);
        }
        let snapshot = acc_guard.snapshot(meta);
        acc_guard.dirty = false;
        acc_guard.last_flush = Instant::now();
        acc_guard.layers_since_flush.clear();
        snapshot
    };

    match write_report_atomic(&meta.output_path, &report) {
        Ok(()) => {
            let mut acc_guard = lock_or_recover(acc);
            acc_guard.flushes_completed = acc_guard.flushes_completed.saturating_add(1);
            Ok(true)
        }
        Err(err) => {
            let mut acc_guard = lock_or_recover(acc);
            acc_guard.dirty = true;
            Err(err)
        }
    }
}

/// Opt-in Spark-side Step 0A tap auditor owned by `ergo::SparkWorker`.
pub(crate) struct ErgoTapAudit {
    meta: ReportMeta,
    queue_state: Arc<(Mutex<QueueState>, Condvar, Condvar)>,
    acc: Arc<Mutex<AuditAccumulator>>,
    flush_lock: Arc<Mutex<()>>,
    workers: Vec<JoinHandle<()>>,
    /// Immutable resident checkpoint rotation scales cached per `(layer, expert)`.
    scale_cache: BTreeMap<(usize, usize), Arc<CachedExpertScales>>,
}

impl ErgoTapAudit {
    /// Returns `Ok(None)` unless `CUTEAFD_ERGO_TAP_AUDIT=1` (exact).
    /// Fails closed if enabled without `CUTEAFD_PROFILE_DIR` or if worker thread spawn fails.
    pub(crate) fn from_env(
        rank: usize,
        world: usize,
        owner: ExecutionOwner,
        resident_layers: &[usize],
    ) -> Result<Option<Self>> {
        let Some((meta, threads)) =
            Self::parse_env(rank, world, owner, resident_layers, |k| std::env::var(k).ok())?
        else {
            return Ok(None);
        };
        tracing::info!(
            host = %meta.host,
            rank = meta.rank,
            world = meta.world,
            owner = %meta.owner,
            threads,
            wire_stride = meta.wire_stride,
            expected_layers = meta.expected_layer_count,
            expected_last_layer = ?meta.expected_last_layer,
            flush_interval_ms = meta.flush_interval.as_millis() as u64,
            max_queued_slabs = MAX_QUEUED_SLABS,
            max_queued_bytes = MAX_QUEUED_BYTES,
            path = %meta.output_path.display(),
            "Ergo Step 0A 5-tap headroom audit enabled"
        );
        Ok(Some(Self::new(meta, threads)?))
    }

    fn parse_env(
        rank: usize,
        world: usize,
        owner: ExecutionOwner,
        resident_layers: &[usize],
        get: impl Fn(&str) -> Option<String>,
    ) -> Result<Option<(ReportMeta, usize)>> {
        if get("CUTEAFD_ERGO_TAP_AUDIT").as_deref() != Some("1") {
            return Ok(None);
        }
        let dir = get("CUTEAFD_PROFILE_DIR")
            .filter(|v| !v.is_empty())
            .context("CUTEAFD_ERGO_TAP_AUDIT=1 requires CUTEAFD_PROFILE_DIR (PROFILE_DIR)")?;
        let host = get("CUTEAFD_PROFILE_HOST")
            .or_else(|| get("HOSTNAME"))
            .unwrap_or_else(|| "unknown".into());
        let host = safe_name(&host);
        let owner_name = owner_slug(owner);
        let output_path =
            Path::new(&dir).join(format!("ergo-tap-audit-{host}-rank{rank}-{owner_name}.json"));

        let wire_stride = match get("CUTEAFD_ERGO_TAP_AUDIT_WIRE_STRIDE") {
            Some(v) if !v.is_empty() => {
                let n: usize = v
                    .parse()
                    .context("CUTEAFD_ERGO_TAP_AUDIT_WIRE_STRIDE must be a positive integer")?;
                ensure!(n >= 1, "CUTEAFD_ERGO_TAP_AUDIT_WIRE_STRIDE must be >= 1");
                n
            }
            _ => 1,
        };
        let default_threads = std::thread::available_parallelism()
            .map(|n| (n.get() / 2).clamp(2, 12))
            .unwrap_or(4);
        let threads = match get("CUTEAFD_ERGO_TAP_AUDIT_THREADS") {
            Some(v) if !v.is_empty() => {
                let n: usize = v
                    .parse()
                    .context("CUTEAFD_ERGO_TAP_AUDIT_THREADS must be a positive integer")?;
                ensure!(
                    (1..=64).contains(&n),
                    "CUTEAFD_ERGO_TAP_AUDIT_THREADS must be in 1..=64"
                );
                n
            }
            _ => default_threads,
        };
        let (expected_layer_count, expected_last_layer) = expected_layer_coverage(resident_layers);

        Ok(Some((
            ReportMeta {
                host,
                rank,
                world,
                owner: owner_name,
                output_path,
                wire_stride,
                expected_layer_count,
                expected_last_layer,
                flush_interval: PERIODIC_FLUSH_INTERVAL,
            },
            threads,
        )))
    }

    fn new(meta: ReportMeta, threads: usize) -> Result<Self> {
        Self::new_with_limits(meta, threads, MAX_QUEUED_SLABS, MAX_QUEUED_BYTES)
    }

    fn new_with_limits(
        meta: ReportMeta,
        threads: usize,
        max_queued_slabs: usize,
        max_queued_bytes: usize,
    ) -> Result<Self> {
        ensure!(threads >= 1, "Ergo tap audit requires at least one worker thread");
        let max_queued_slabs = max_queued_slabs.max(1);
        let queue_state = Arc::new((
            Mutex::new(QueueState {
                queue: VecDeque::with_capacity(max_queued_slabs.min(MAX_QUEUED_SLABS)),
                queued_bytes: 0,
                in_flight: 0,
                closed: false,
                max_queued_slabs,
                max_queued_bytes,
            }),
            Condvar::new(), // not_empty
            Condvar::new(), // not_full
        ));
        let acc = Arc::new(Mutex::new(AuditAccumulator::new()));
        let flush_lock = Arc::new(Mutex::new(()));
        let mut workers = Vec::with_capacity(threads);

        for idx in 0..threads {
            let q = Arc::clone(&queue_state);
            let a = Arc::clone(&acc);
            let f = Arc::clone(&flush_lock);
            let m = meta.clone();
            let spawn_res = std::thread::Builder::new()
                .name(format!("ergo-tap-audit-{idx}"))
                .spawn(move || {
                    let mut scratch = WorkerScratch::default();
                    while let Some(slab) = pop_slab_from(&q) {
                        let delta = process_slab(&slab, &mut scratch);

                        let flush_trigger = {
                            let mut acc_guard = lock_or_recover(&a);
                            acc_guard.merge_delta(&delta);
                            let remaining = {
                                let (lock, _, _) = &*q;
                                let mut st = lock_or_recover(lock);
                                st.in_flight = st.in_flight.saturating_sub(1);
                                st.in_flight
                            };
                            if !acc_guard.dirty {
                                None
                            } else {
                                let periodic_due =
                                    acc_guard.last_flush.elapsed() >= m.flush_interval;
                                let full_coverage = m.expected_layer_count > 0
                                    && acc_guard.layers_since_flush.len()
                                        >= m.expected_layer_count;
                                let at_last_layer = m.expected_last_layer == Some(delta.layer);
                                let idle_completion = remaining == 0
                                    && (at_last_layer
                                        || acc_guard.flushes_completed == 0
                                        || acc_guard.last_flush.elapsed() >= IDLE_FLUSH_INTERVAL);
                                if idle_completion {
                                    Some(FlushTrigger::IdleCompletion)
                                } else if full_coverage {
                                    Some(FlushTrigger::FullLayerCoverage)
                                } else if periodic_due {
                                    Some(FlushTrigger::Periodic)
                                } else {
                                    None
                                }
                            }
                        };

                        if let Some(trigger) = flush_trigger {
                            if let Err(err) = flush_report(&f, &a, &m, trigger) {
                                tracing::warn!(
                                    error = %err,
                                    path = %m.output_path.display(),
                                    "failed to flush Ergo tap audit snapshot"
                                );
                            }
                        }
                    }
                });
            match spawn_res {
                Ok(handle) => workers.push(handle),
                Err(err) => {
                    // Shut down and join any workers already started before returning Err.
                    {
                        let (lock, not_empty, not_full) = &*queue_state;
                        let mut st = lock_or_recover(lock);
                        st.closed = true;
                        not_empty.notify_all();
                        not_full.notify_all();
                    }
                    for handle in workers.drain(..) {
                        let _ = handle.join();
                    }
                    return Err(err)
                        .with_context(|| format!("spawning Ergo tap audit worker thread {idx}"));
                }
            }
        }

        Ok(Self {
            meta,
            queue_state,
            acc,
            flush_lock,
            workers,
            scale_cache: BTreeMap::new(),
        })
    }

    pub(crate) fn note_wave(&mut self) {
        let mut guard = lock_or_recover(&self.acc);
        guard.waves_audited += 1;
    }

    /// Force a serialized, monotonic atomic flush to disk if dirty (or on first wave).
    pub(crate) fn flush(&self) -> Result<bool> {
        flush_report(&self.flush_lock, &self.acc, &self.meta, FlushTrigger::Force)
    }

    /// Copy the 4 existing shipping scratch buffers (and lazily cache immutable
    /// resident rotation scales) on `stream`, then enqueue for parallel reduction.
    ///
    /// Called ONLY when opt-in diagnostic mode (`PROFILE=ergo-tap-audit`,
    /// `CUTEAFD_ERGO_TAP_AUDIT=1`) is enabled; normal serving (`tap_audit.is_none()`)
    /// never calls this path and incurs zero host waits.
    ///
    /// # Safety
    /// All device buffers must be valid live allocations written on the non-null,
    /// non-capturing `stream`. Each read uses `NativeLibrary::copy_d2h`
    /// (`cuteafd_copy_d2h`: `cudaMemcpyAsync(..., stream)` followed by
    /// `cudaStreamSynchronize(stream)` on `stream` only, never device-wide), so every
    /// host `Vec` is completely populated and every reused scratch buffer is completely
    /// read before `capture_expert` returns and before the next expert kernel or
    /// subsequent wave launches on `stream`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn capture_expert(
        &mut self,
        library: &NativeLibrary,
        layer: usize,
        expert: usize,
        width: usize,
        rows: usize,
        row_metas: Vec<RowMeta>,
        up_svh_dev: Buffer,
        down_suh_dev: Buffer,
        down_svh_dev: Buffer,
        up_accum_dev: Buffer,
        activation_dev: Buffer,
        down_rotated_dev: Buffer,
        down_accum_dev: Buffer,
        stream: *mut c_void,
    ) -> Result<()> {
        ensure!(rows > 0 && row_metas.len() == rows, "Ergo tap audit row extent mismatch");
        ensure!(
            width > 0 && width % 128 == 0,
            "Ergo tap audit expects H128-aligned width, got {width}"
        );

        let scales = match self.scale_cache.get(&(layer, expert)) {
            Some(cached) => Arc::clone(cached),
            None => {
                let up_svh = unsafe { copy_f16_vec(library, up_svh_dev, width, stream)? };
                let down_suh = unsafe { copy_f16_vec(library, down_suh_dev, width, stream)? };
                let down_svh = unsafe { copy_f16_vec(library, down_svh_dev, HIDDEN, stream)? };
                let cached = Arc::new(CachedExpertScales {
                    up_svh,
                    down_suh,
                    down_svh,
                });
                self.scale_cache.insert((layer, expert), Arc::clone(&cached));
                cached
            }
        };

        let up_accum = unsafe { copy_f32_vec(library, up_accum_dev, rows * width, stream)? };
        let activation = unsafe { copy_u16_vec(library, activation_dev, rows * width, stream)? };
        let down_rotated =
            unsafe { copy_u16_vec(library, down_rotated_dev, rows * width, stream)? };
        let down_accum = unsafe { copy_f32_vec(library, down_accum_dev, rows * HIDDEN, stream)? };

        let slab = ExpertTapSlab {
            layer,
            width,
            rows,
            row_metas,
            scales,
            up_accum,
            activation,
            down_rotated,
            down_accum,
            wire_stride: self.meta.wire_stride,
        };
        self.enqueue_slab(slab);
        Ok(())
    }

    fn enqueue_slab(&self, slab: ExpertTapSlab) {
        enqueue_slab_into(&self.queue_state, slab);
    }

    /// Snapshot the current report after waiting for all queued slabs to drain.
    #[cfg(test)]
    fn drain_and_snapshot(&self) -> RankTapAuditReport {
        loop {
            let (lock, _, _) = &*self.queue_state;
            let st = lock_or_recover(lock);
            if st.in_flight == 0 {
                break;
            }
            drop(st);
            std::thread::sleep(Duration::from_millis(2));
        }
        let guard = lock_or_recover(&self.acc);
        guard.snapshot(&self.meta)
    }
}

impl Drop for ErgoTapAudit {
    fn drop(&mut self) {
        {
            let (lock, not_empty, not_full) = &*self.queue_state;
            let mut st = lock_or_recover(lock);
            st.closed = true;
            not_empty.notify_all();
            not_full.notify_all();
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
        if let Err(err) = self.flush() {
            tracing::warn!(
                error = %err,
                path = %self.meta.output_path.display(),
                "failed final Ergo tap audit flush on drop"
            );
        }
    }
}

/// Per-wave audit context passed into `ErgoRank::enqueue` when auditing is active.
pub(crate) struct WaveAuditContext<'a> {
    pub(crate) audit: &'a mut ErgoTapAudit,
    pub(crate) layer: usize,
    pub(crate) row_metas: Vec<RowMeta>,
}

impl<'a> WaveAuditContext<'a> {
    pub(crate) fn from_request(
        audit: &'a mut ErgoTapAudit,
        request: &cuteafd_transport::expert::BackboneRequest<'_>,
    ) -> Result<Option<Self>> {
        if request.is_precompile_warmup() {
            return Ok(None);
        }
        let rows = request.rows() as usize;
        let mut row_metas = Vec::with_capacity(rows);
        for i in 0..rows {
            let desc = request.row_descriptor(i)?;
            if desc.source_kind == ExpertV2SourceKind::Benchmark {
                return Ok(None);
            }
            row_metas.push(RowMeta {
                source_kind: desc.source_kind,
                token_position: desc.token_position,
            });
        }
        audit.note_wave();
        Ok(Some(Self {
            audit,
            layer: request.layer() as usize,
            row_metas,
        }))
    }
}

unsafe fn copy_bytes(
    library: &NativeLibrary,
    src: Buffer,
    bytes: usize,
    stream: *mut c_void,
) -> Result<Vec<u8>> {
    if bytes > src.bytes {
        bail!(
            "Ergo tap audit D2H read {bytes} exceeds buffer extent {}",
            src.bytes
        );
    }
    let mut dst = vec![0u8; bytes];
    let view = Buffer { bytes, ..src };
    // SAFETY: `NativeLibrary::copy_d2h` (`cuteafd_copy_d2h`) queues `cudaMemcpyAsync`
    // on `stream` and executes `cudaStreamSynchronize(stream)` before returning, so
    // `dst` is completely written and `src` is completely read before subsequent kernels
    // launch on `stream`.
    unsafe { library.copy_d2h(&mut dst, view, stream)? };
    Ok(dst)
}

unsafe fn copy_f32_vec(
    library: &NativeLibrary,
    src: Buffer,
    len: usize,
    stream: *mut c_void,
) -> Result<Vec<f32>> {
    let raw = unsafe { copy_bytes(library, src, len * 4, stream)? };
    Ok(raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

unsafe fn copy_u16_vec(
    library: &NativeLibrary,
    src: Buffer,
    len: usize,
    stream: *mut c_void,
) -> Result<Vec<u16>> {
    let raw = unsafe { copy_bytes(library, src, len * 2, stream)? };
    Ok(raw
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect())
}

unsafe fn copy_f16_vec(
    library: &NativeLibrary,
    src: Buffer,
    len: usize,
    stream: *mut c_void,
) -> Result<Vec<f32>> {
    let bits = unsafe { copy_u16_vec(library, src, len, stream)? };
    Ok(bits.into_iter().map(f16_bits_to_f32).collect())
}

// =============================================================================
// Unit Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ieee754_fp16_and_bf16_round_to_nearest_even_exact() {
        // Exact boundaries for FP16:
        assert_eq!(f32_to_f16_bits(0.0), 0x0000);
        assert_eq!(f32_to_f16_bits(-0.0), 0x8000);
        assert_eq!(f32_to_f16_bits(1.0), 0x3C00);
        assert_eq!(f32_to_f16_bits(-2.0), 0xC000);
        assert_eq!(f32_to_f16_bits(65_504.0), 0x7BFF);
        assert_eq!(f16_bits_to_f32(0x7BFF), 65_504.0);
        // Halfway between 65504 and 65536 is 65520: tie-to-even overflows to +Inf!
        assert_eq!(f32_to_f16_bits(65_519.99), 0x7BFF);
        assert_eq!(f32_to_f16_bits(65_520.0), 0x7C00);
        assert!(sim_fp16(65_520.0).is_infinite());
        assert_eq!(f32_to_f16_bits(-65_520.0), 0xFC00);
        // Subnormals: min subnormal = 2^-24 (0x0001), tie at 2^-25 rounds to even (0x0000)
        let min_sub = 2.0f32.powi(-24);
        assert_eq!(f32_to_f16_bits(min_sub), 0x0001);
        assert_eq!(f16_bits_to_f32(0x0001), min_sub);
        assert_eq!(f32_to_f16_bits(min_sub * 0.5), 0x0000); // exact tie -> even 0
        assert_eq!(f32_to_f16_bits(min_sub * 0.5001), 0x0001); // above tie -> 2^-24
        assert_eq!(f32_to_f16_bits(min_sub * 1.5), 0x0002); // tie between 1 and 2 -> even 2
        // Subnormal-to-normal rollover at 2^-14 - 2^-25 -> 0x0400 (2^-14)
        let min_norm = 2.0f32.powi(-14);
        assert_eq!(f32_to_f16_bits(min_norm - min_sub * 0.25), 0x0400);
        assert_eq!(f16_bits_to_f32(0x0400), min_norm);
        // Round-toward-+inf for positive i8 scale
        assert_eq!(f32_to_f16_bits_rp_pos(1.0), 0x3C00);
        assert_eq!(f32_to_f16_bits_rp_pos(1.0 + 1e-6), 0x3C01);
        assert!(f16_bits_to_f32(f32_to_f16_bits_rp_pos(1.0 + 1e-6)) > 1.0 + 1e-6);

        // BF16 exact checks
        assert_eq!(f32_to_bf16_bits(1.0), 0x3F80);
        assert_eq!(bf16_bits_to_f32(0x3F80), 1.0);
        assert_eq!(f32_to_bf16_bits(65_536.0), 0x4780);
        assert_eq!(sim_bf16(100_000.0), 99_840.0);
        assert!(sim_bf16(f32::NAN).is_nan());
        assert!(sim_fp16(f32::NAN).is_nan());
    }

    #[test]
    fn e4m3_and_had128_match_oracles() {
        let tbl = e4m3_pos_table();
        for (code, &expected) in tbl.iter().enumerate() {
            assert_eq!(e4m3_to_f32(code as u8), expected);
            assert_eq!(f32_to_e4m3_satfinite_rn(expected), code as u8);
            if code > 0 {
                assert_eq!(e4m3_to_f32((code as u8) | 0x80), -expected);
                assert_eq!(f32_to_e4m3_satfinite_rn(-expected), (code as u8) | 0x80);
            }
        }
        assert_eq!(f32_to_e4m3_satfinite_rn(1000.0), 0x7E);
        assert_eq!(e4m3_to_f32(0x7E), 448.0);

        // Sylvester H128 is orthonormal and self-inverse: H128(H128(x)) == x.
        let mut x = [0.0f32; 128];
        for (i, v) in x.iter_mut().enumerate() {
            *v = ((i as f32 * 1.37).sin()) * 3.5 + (i as f32) * 0.02;
        }
        let orig = x;
        had128_block_inplace(&mut x);
        let norm_orig: f64 = orig.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let norm_rot: f64 = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        assert!((norm_orig - norm_rot).abs() / norm_orig < 1e-6);
        had128_block_inplace(&mut x);
        for (a, b) in orig.iter().zip(x.iter()) {
            assert!((a - b).abs() < 1e-5, "H128 involution mismatch: {a} vs {b}");
        }
    }

    #[test]
    fn synthetic_overflow_fails_fp16_and_passes_bf16_when_low_error() {
        // Exact BF16-representable values exceeding FP16 max (65504)
        let mut pre = vec![256.0f32; 4096];
        pre[0] = 70_144.0; // exact in BF16 (0x4789), overflows FP16 (> 65520 -> +Inf)
        pre[1] = -80_384.0; // exact in BF16 (0xC79D), overflows FP16
        let fp16: Vec<f32> = pre.iter().map(|&v| sim_fp16(v)).collect();
        let bf16: Vec<f32> = pre.iter().map(|&v| sim_bf16(v)).collect();

        let mut s_fp16 = PairedTapStats::default();
        s_fp16.record_slice(&pre, &fp16);
        assert_eq!(s_fp16.overflow_count, 2);
        assert_eq!(s_fp16.nonfinite_stored, 2);
        assert_eq!(s_fp16.nonfinite_prenarrow, 0);
        assert_eq!(s_fp16.count_gt_2p14, 2);
        assert_eq!(s_fp16.count_gt_fp16_max, 2);
        assert!(s_fp16.rel_l2().is_none());
        let ev_fp16 = s_fp16.evaluate(StoredFormat::Fp16);
        assert!(!ev_fp16.pass);
        assert!(ev_fp16.failed_bars.iter().any(|r| r.contains("overflow_count=2")));

        let mut s_bf16 = PairedTapStats::default();
        s_bf16.record_slice(&pre, &bf16);
        assert_eq!(s_bf16.overflow_count, 0);
        assert_eq!(s_bf16.rel_l2(), Some(0.0));
        assert!(s_bf16.evaluate(StoredFormat::Bf16).pass);
    }

    #[test]
    fn synthetic_headroom_violation_fails_fp16_without_overflow() {
        // max = 40,960 > 32,768 (< 2x headroom to 65,504), zero FP16 overflows
        let mut pre = vec![128.0f32; 4096];
        pre[7] = 40_960.0;
        let fp16: Vec<f32> = pre.iter().map(|&v| sim_fp16(v)).collect();
        let mut s = PairedTapStats::default();
        s.record_slice(&pre, &fp16);
        assert_eq!(s.overflow_count, 0);
        assert_eq!(s.count_gt_2p14, 1);
        assert!(s.margin_to_65504().unwrap() < 2.0);
        let ev = s.evaluate(StoredFormat::Fp16);
        assert!(!ev.pass);
        assert!(ev.failed_bars.iter().any(|r| r.contains("headroom_exceeded")));
    }

    #[test]
    fn genuine_zeros_produce_zero_false_underflow_while_true_underflow_fails() {
        // Case A: 75% genuine ReLU2 zeros + 25% healthy nonzeros -> 0% underflow!
        let mut pre = vec![0.0f32; 4000];
        for i in 0..1000 {
            pre[i] = 1.0 + (i as f32) * 0.01;
        }
        let fp16: Vec<f32> = pre.iter().map(|&v| sim_fp16(v)).collect();
        let mut s = PairedTapStats::default();
        s.record_slice(&pre, &fp16);
        assert_eq!(s.genuine_zero_count, 3000);
        assert_eq!(s.nonzero_prenarrow_count, 1000);
        assert_eq!(s.underflow_nonzero_to_zero_count, 0);
        assert_eq!(s.underflow_rate(), 0.0);
        assert!(s.evaluate(StoredFormat::Fp16).pass);

        // Case B: 0.2% of nonzero elements are 1e-8 (< 2^-25) -> flush to 0 in FP16 -> FAIL!
        let mut pre_uf = vec![0.0f32; 4000];
        for i in 0..1000 {
            pre_uf[i] = if i < 2 { 1e-8 } else { 1.0 }; // 2 / 1000 = 0.2% > 0.1%
        }
        let fp16_uf: Vec<f32> = pre_uf.iter().map(|&v| sim_fp16(v)).collect();
        let bf16_uf: Vec<f32> = pre_uf.iter().map(|&v| sim_bf16(v)).collect();

        let mut s_fp16 = PairedTapStats::default();
        s_fp16.record_slice(&pre_uf, &fp16_uf);
        assert_eq!(s_fp16.genuine_zero_count, 3000);
        assert_eq!(s_fp16.nonzero_prenarrow_count, 1000);
        assert_eq!(s_fp16.underflow_nonzero_to_zero_count, 2);
        assert!((s_fp16.underflow_rate() - 0.002).abs() < 1e-12);
        let ev_fp16 = s_fp16.evaluate(StoredFormat::Fp16);
        assert!(!ev_fp16.pass);
        assert!(ev_fp16.failed_bars.iter().any(|r| r.contains("underflow_rate")));

        // BF16 preserves 1e-8 cleanly without underflow!
        let mut s_bf16 = PairedTapStats::default();
        s_bf16.record_slice(&pre_uf, &bf16_uf);
        assert_eq!(s_bf16.underflow_nonzero_to_zero_count, 0);
        assert!(s_bf16.evaluate(StoredFormat::Bf16).pass);
    }

    #[test]
    fn rel_l2_failure_detected_precisely() {
        let pre = vec![1.0f32; 1000];
        let mut stored = pre.clone();
        // Inject 0.002 perturbation on all elements -> rel_l2 = 2e-3 > 1e-3
        for v in stored.iter_mut() {
            *v += 0.002;
        }
        let mut s = PairedTapStats::default();
        s.record_slice(&pre, &stored);
        let rl2 = s.rel_l2().unwrap();
        assert!((rl2 - 0.002).abs() < 1e-6);
        let ev = s.evaluate(StoredFormat::Fp16);
        assert!(!ev.pass);
        assert!(ev.failed_bars.iter().any(|r| r.contains("rel_l2")));
    }

    #[test]
    fn tap4_independent_verdict_and_tap5_static_decision_rules() {
        let healthy = vec![2.0f32; 256];
        let healthy_fp16: Vec<f32> = healthy.iter().map(|&v| sim_fp16(v)).collect();
        let healthy_bf16: Vec<f32> = healthy.iter().map(|&v| sim_bf16(v)).collect();

        // Helper: healthy baseline bundle where everything passes FP16
        let make_healthy = || {
            let mut b = FiveTapBundle::default();
            b.routed_rows = 1;
            b.tap1_fc1_fp16.record_slice(&healthy, &healthy_fp16);
            b.tap1_fc1_bf16.record_slice(&healthy, &healthy_bf16);
            b.tap4_activated_shipping_fp16
                .record_slice(&healthy, &healthy_fp16);
            b.tap4_activated_sim_bf16
                .record_slice(&healthy, &healthy_bf16);
            b.tap5_fc2_fp16.record_slice(&healthy, &healthy_fp16);
            b.tap5_fc2_bf16.record_slice(&healthy, &healthy_bf16);
            b
        };

        // 1. All healthy -> GO FP16 fc2
        let d_go_fp16 = evaluate_step0a_decision(&make_healthy());
        assert_eq!(d_go_fp16.tap1_fc1, Tap1Fc1Decision::LockFp16Fc1);
        assert_eq!(
            d_go_fp16.tap4_activated_independent,
            Tap4ActivatedDecision::PassFp16Activated
        );
        assert_eq!(d_go_fp16.tap5_fc2, Tap5Fc2Decision::LockFp16Fc2);
        assert_eq!(d_go_fp16.overall, OverallStep0aVerdict::GoFp16Fc2);

        // 2. Tap 5 fails FP16 headroom (max = 49,152 > 32,768) while BF16 clears -> LOCK BF16 fc2!
        let mut b_bf16 = make_healthy();
        let mut t5 = vec![256.0f32; 1024];
        t5[0] = 49_152.0; // exact in BF16, fails FP16 32,768 headroom
        b_bf16.tap5_fc2_fp16 = PairedTapStats::default();
        b_bf16.tap5_fc2_bf16 = PairedTapStats::default();
        b_bf16
            .tap5_fc2_fp16
            .record_slice(&t5, &t5.iter().map(|&v| sim_fp16(v)).collect::<Vec<_>>());
        b_bf16
            .tap5_fc2_bf16
            .record_slice(&t5, &t5.iter().map(|&v| sim_bf16(v)).collect::<Vec<_>>());
        let d_go_bf16 = evaluate_step0a_decision(&b_bf16);
        assert_eq!(d_go_bf16.tap5_fc2, Tap5Fc2Decision::LockBf16Fc2);
        assert_eq!(d_go_bf16.overall, OverallStep0aVerdict::GoBf16Fc2);

        // 3. Tap 5 fails BOTH FP16 (overflow) and BF16 (rel_l2 > 1e-3) -> HOLD!
        let mut b_hold_t5 = make_healthy();
        let mut t5_bad: Vec<f32> = (0..1024)
            .map(|i| 1.0 + (i as f32) * 0.003_713) // continuous floats -> BF16 rel_l2 ~ 2.2e-3 > 1e-3
            .collect();
        t5_bad[0] = 70_000.0; // overflows FP16
        b_hold_t5.tap5_fc2_fp16 = PairedTapStats::default();
        b_hold_t5.tap5_fc2_bf16 = PairedTapStats::default();
        b_hold_t5.tap5_fc2_fp16.record_slice(
            &t5_bad,
            &t5_bad.iter().map(|&v| sim_fp16(v)).collect::<Vec<_>>(),
        );
        b_hold_t5.tap5_fc2_bf16.record_slice(
            &t5_bad,
            &t5_bad.iter().map(|&v| sim_bf16(v)).collect::<Vec<_>>(),
        );
        let d_hold_t5 = evaluate_step0a_decision(&b_hold_t5);
        assert_eq!(d_hold_t5.tap5_fc2, Tap5Fc2Decision::Hold);
        assert_eq!(d_hold_t5.overall, OverallStep0aVerdict::Hold);

        // 4. Tap 4 fails FP16 (e.g. underflow > 0.1%) while Tap 1 & Tap 5 pass ->
        //    Tap 4 independently forces HoldExplicitActivatedAbi & Overall Hold!
        let mut b_hold_t4 = make_healthy();
        let mut t4 = vec![2.0f32; 1000];
        t4[0] = 1e-8;
        t4[1] = 1e-8;
        b_hold_t4.tap4_activated_shipping_fp16 = PairedTapStats::default();
        b_hold_t4.tap4_activated_sim_bf16 = PairedTapStats::default();
        b_hold_t4.tap4_activated_shipping_fp16.record_slice(
            &t4,
            &t4.iter().map(|&v| sim_fp16(v)).collect::<Vec<_>>(),
        );
        b_hold_t4.tap4_activated_sim_bf16.record_slice(
            &t4,
            &t4.iter().map(|&v| sim_bf16(v)).collect::<Vec<_>>(),
        );
        let d_hold_t4 = evaluate_step0a_decision(&b_hold_t4);
        assert_eq!(d_hold_t4.tap1_fc1, Tap1Fc1Decision::LockFp16Fc1);
        assert_eq!(d_hold_t4.tap5_fc2, Tap5Fc2Decision::LockFp16Fc2);
        assert_eq!(
            d_hold_t4.tap4_activated_independent,
            Tap4ActivatedDecision::HoldExplicitActivatedAbi
        );
        assert_eq!(d_hold_t4.overall, OverallStep0aVerdict::Hold);
    }

    #[test]
    fn monoid_merge_and_p99_99_match_single_pass() {
        let mut all_vals = Vec::with_capacity(20_000);
        for i in 0..20_000usize {
            // 19,998 values in [0.1, 10.0], 2 tail values at 500.0 and 1000.0
            let v = if i == 19_998 {
                500.0
            } else if i == 19_999 {
                1_000.0
            } else {
                0.1 + (i as f32 % 100.0) * 0.1
            };
            all_vals.push(v);
        }
        let all_fp16: Vec<f32> = all_vals.iter().map(|&v| sim_fp16(v)).collect();

        let mut whole = PairedTapStats::default();
        whole.record_slice(&all_vals, &all_fp16);

        let mut part_a = PairedTapStats::default();
        let mut part_b = PairedTapStats::default();
        part_a.record_slice(&all_vals[..7_777], &all_fp16[..7_777]);
        part_b.record_slice(&all_vals[7_777..], &all_fp16[7_777..]);
        part_a.merge(&part_b);

        assert_eq!(part_a.total_elements, whole.total_elements);
        assert_eq!(part_a.max_abs_prenarrow, whole.max_abs_prenarrow);
        assert_eq!(part_a.hist, whole.hist);
        assert!((part_a.rel_l2().unwrap() - whole.rel_l2().unwrap()).abs() < 1e-12);
        // p99.99 of 20,000 elements is index 19,998 (1-based) -> the 19,998th element is <= 10.0!
        // Index 19,999 is 500.0, index 20,000 is 1000.0. ceil(20000 * 0.9999) = 19,998 -> ~10.0.
        let p = whole.p99_99();
        assert!((9.5..=10.5).contains(&p), "unexpected p99.99: {p}");
        assert_eq!(part_a.p99_99(), whole.p99_99());
    }

    #[test]
    fn full_slab_pipeline_crosscheck_and_background_pool_flush() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let out_path = dir.path().join("ergo-tap-audit-test-rank0-prefill.json");
        let audit = ErgoTapAudit::new(
            ReportMeta {
                host: "test".into(),
                rank: 0,
                world: 6,
                owner: "prefill".into(),
                output_path: out_path.clone(),
                wire_stride: 1,
                expected_layer_count: ERGO_ROUTED_LAYERS,
                expected_last_layer: Some(ERGO_ROUTED_LAYERS),
                flush_interval: PERIODIC_FLUSH_INTERVAL,
            },
            2,
        )?;

        let w = 640usize;
        let rows = 4usize;
        let up_svh: Vec<f32> = (0..w).map(|j| sim_fp16(0.5 + (j % 13) as f32 * 0.05)).collect();
        let down_suh: Vec<f32> = (0..w).map(|j| sim_fp16(0.4 + (j % 11) as f32 * 0.04)).collect();
        let down_svh: Vec<f32> = (0..HIDDEN)
            .map(|j| sim_fp16(0.3 + (j % 17) as f32 * 0.03))
            .collect();

        let mut up_accum = vec![0.0f32; rows * w];
        let mut activation = vec![0u16; rows * w];
        let mut down_rotated = vec![0u16; rows * w];
        let mut down_accum = vec![0.0f32; rows * HIDDEN];

        let mut tmp_u = vec![0.0f32; w];
        let mut tmp_act_sc = vec![0.0f32; w];
        let mut tmp_drot = vec![0.0f32; w];
        for r in 0..rows {
            for j in 0..w {
                up_accum[r * w + j] = (((r * 37 + j * 13) % 97) as f32 - 48.0) * 0.08;
            }
            had128_row(&up_accum[r * w..(r + 1) * w], &mut tmp_u);
            for j in 0..w {
                let u = sim_bf16(tmp_u[j] * up_svh[j]);
                let pos = if u > 0.0 { u } else { 0.0 };
                let act_bits = f32_to_bf16_bits(pos * pos);
                activation[r * w + j] = act_bits;
                tmp_act_sc[j] = bf16_bits_to_f32(act_bits) * down_suh[j];
            }
            had128_row(&tmp_act_sc, &mut tmp_drot);
            for j in 0..w {
                down_rotated[r * w + j] = f32_to_f16_bits(tmp_drot[j]);
            }
            for j in 0..HIDDEN {
                down_accum[r * HIDDEN + j] = (((r * 19 + j * 29) % 101) as f32 - 50.0) * 0.1;
            }
        }

        let row_metas = vec![
            RowMeta {
                source_kind: ExpertV2SourceKind::Prefill,
                token_position: 0, // sink + prefill
            },
            RowMeta {
                source_kind: ExpertV2SourceKind::Prefill,
                token_position: 100, // prefill
            },
            RowMeta {
                source_kind: ExpertV2SourceKind::Prefill,
                token_position: 12_000, // long_context + prefill
            },
            RowMeta {
                source_kind: ExpertV2SourceKind::Decode,
                token_position: 12_001, // decode + long_context
            },
        ];

        let slab = ExpertTapSlab {
            layer: 63,
            width: w,
            rows,
            row_metas,
            scales: Arc::new(CachedExpertScales {
                up_svh,
                down_suh,
                down_svh,
            }),
            up_accum,
            activation,
            down_rotated,
            down_accum,
            wire_stride: 1,
        };
        audit.enqueue_slab(slab);
        let report = audit.drain_and_snapshot();
        assert_eq!(report.layers_present, vec![63]);
        assert_eq!(report.global.routed_rows, 4);
        assert_eq!(report.buckets["prefill"].routed_rows, 3);
        assert_eq!(report.buckets["sink_first_token"].routed_rows, 1);
        assert_eq!(report.buckets["long_context"].routed_rows, 2);
        assert_eq!(report.buckets["decode"].routed_rows, 1);
        // Self-crosscheck against simulated GPU scratch must be exact 0.0!
        assert_eq!(report.global.crosscheck_tap3_gpu_vs_cpu_max_abs, 0.0);
        assert_eq!(report.global.crosscheck_tap4_gpu_vs_cpu_max_abs, 0.0);
        assert_eq!(report.decision.overall, OverallStep0aVerdict::GoFp16Fc2);
        let restored_rl2 = report.global.tap5_restored_fp16.rel_l2.unwrap();
        let i8_rl2 = report.global.wire_i8_fp16.dequant_rel_l2_vs_f32_wire().unwrap();
        let fp8_rl2 = report.global.wire_fp8_fp16.dequant_rel_l2_vs_f32_wire().unwrap();
        let nvfp4r_rl2 = report.global.wire_nvfp4r_fp16.dequant_rel_l2_vs_f32_wire().unwrap();
        assert!(
            restored_rl2 < 1e-3,
            "unexpected tap5_restored_fp16 rel_l2: {restored_rl2}"
        );
        // Discrete i8 quantization boundary flips add O(sqrt(p) * 1/255) relative to F32-wire,
        // bounded well below 5e-3 for FP16-rounded inputs.
        assert!(i8_rl2 < 5e-3, "unexpected wire_i8_fp16 rel_l2: {i8_rl2}");
        assert!(fp8_rl2 < 2e-2, "unexpected wire_fp8_fp16 rel_l2: {fp8_rl2}");
        assert!(
            nvfp4r_rl2 < 5e-2,
            "unexpected wire_nvfp4r_fp16 rel_l2: {nvfp4r_rl2}"
        );

        drop(audit);
        assert!(out_path.is_file(), "drop must flush atomic JSON report");
        let parsed: RankTapAuditReport = serde_json::from_slice(&std::fs::read(&out_path)?)?;
        assert_eq!(parsed.rank, 0);
        assert_eq!(parsed.decision.overall, OverallStep0aVerdict::GoFp16Fc2);
        Ok(())
    }

    #[test]
    fn nonfinite_prenarrow_forces_hold_for_both_fp16_and_bf16() {
        let mut pre = vec![1.0f32; 256];
        pre[42] = f32::NAN;
        let fp16: Vec<f32> = pre.iter().map(|&v| sim_fp16(v)).collect();
        let bf16: Vec<f32> = pre.iter().map(|&v| sim_bf16(v)).collect();

        let mut b = FiveTapBundle::default();
        b.routed_rows = 1;
        let ok = vec![1.0f32; 256];
        b.tap1_fc1_fp16.record_slice(&ok, &ok);
        b.tap1_fc1_bf16.record_slice(&ok, &ok);
        b.tap4_activated_shipping_fp16.record_slice(&ok, &ok);
        b.tap4_activated_sim_bf16.record_slice(&ok, &ok);
        b.tap5_fc2_fp16.record_slice(&pre, &fp16);
        b.tap5_fc2_bf16.record_slice(&pre, &bf16);

        let dec = evaluate_step0a_decision(&b);
        assert_eq!(dec.tap5_fc2, Tap5Fc2Decision::Hold);
        assert_eq!(dec.overall, OverallStep0aVerdict::Hold);
        assert_eq!(b.tap5_fc2_fp16.nonfinite_prenarrow, 1);
        assert_eq!(b.tap5_fc2_bf16.nonfinite_prenarrow, 1);
        assert!(b.tap5_fc2_fp16.rel_l2().is_none());
        assert!(b.tap5_fc2_bf16.rel_l2().is_none());
    }

    #[test]
    fn env_config_parsing_and_fail_closed_validation() -> Result<()> {
        let vars = |pairs: &[(&str, &str)]| {
            let map: BTreeMap<String, String> = pairs
                .iter()
                .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                .collect();
            move |k: &str| map.get(k).cloned()
        };
        let full_layers: Vec<usize> = (1..=ERGO_ROUTED_LAYERS).collect();
        // Default off -> Ok(None)
        assert!(
            ErgoTapAudit::parse_env(0, 6, ExecutionOwner::Prefill, &full_layers, vars(&[]))?
                .is_none()
        );
        assert!(
            ErgoTapAudit::parse_env(
                0,
                6,
                ExecutionOwner::Prefill,
                &full_layers,
                vars(&[("CUTEAFD_ERGO_TAP_AUDIT", "0")])
            )?
            .is_none()
        );
        // Enabled without PROFILE_DIR -> fail closed
        assert!(
            ErgoTapAudit::parse_env(
                0,
                6,
                ExecutionOwner::Prefill,
                &full_layers,
                vars(&[("CUTEAFD_ERGO_TAP_AUDIT", "1")])
            )
            .is_err()
        );
        // Invalid wire stride / threads -> fail closed
        assert!(
            ErgoTapAudit::parse_env(
                0,
                6,
                ExecutionOwner::Prefill,
                &full_layers,
                vars(&[
                    ("CUTEAFD_ERGO_TAP_AUDIT", "1"),
                    ("CUTEAFD_PROFILE_DIR", "/tmp/p"),
                    ("CUTEAFD_ERGO_TAP_AUDIT_WIRE_STRIDE", "0"),
                ])
            )
            .is_err()
        );
        assert!(
            ErgoTapAudit::parse_env(
                0,
                6,
                ExecutionOwner::Prefill,
                &full_layers,
                vars(&[
                    ("CUTEAFD_ERGO_TAP_AUDIT", "1"),
                    ("CUTEAFD_PROFILE_DIR", "/tmp/p"),
                    ("CUTEAFD_ERGO_TAP_AUDIT_THREADS", "99"),
                ])
            )
            .is_err()
        );
        // Valid decode0 & prefill configurations produce disjoint per-rank/owner filenames
        // and derive expected layer coverage from resident layers.
        let subset_layers = [2usize, 5, 9, 12];
        let (meta_p, thr_p) = ErgoTapAudit::parse_env(
            2,
            6,
            ExecutionOwner::Prefill,
            &subset_layers,
            vars(&[
                ("CUTEAFD_ERGO_TAP_AUDIT", "1"),
                ("CUTEAFD_PROFILE_DIR", "/var/log/audit"),
                ("CUTEAFD_PROFILE_HOST", "emu"),
                ("CUTEAFD_ERGO_TAP_AUDIT_THREADS", "8"),
                ("CUTEAFD_ERGO_TAP_AUDIT_WIRE_STRIDE", "2"),
            ]),
        )?
        .expect("enabled");
        assert_eq!(thr_p, 8);
        assert_eq!(meta_p.wire_stride, 2);
        assert_eq!(meta_p.expected_layer_count, 4);
        assert_eq!(meta_p.expected_last_layer, Some(12));
        assert_eq!(
            meta_p.output_path,
            PathBuf::from("/var/log/audit/ergo-tap-audit-emu-rank2-prefill.json")
        );
        let (meta_d, _) = ErgoTapAudit::parse_env(
            2,
            6,
            ExecutionOwner::Decode(0),
            &[],
            vars(&[
                ("CUTEAFD_ERGO_TAP_AUDIT", "1"),
                ("CUTEAFD_PROFILE_DIR", "/var/log/audit"),
                ("CUTEAFD_PROFILE_HOST", "emu"),
            ]),
        )?
        .expect("enabled");
        assert_eq!(meta_d.expected_layer_count, ERGO_ROUTED_LAYERS);
        assert_eq!(meta_d.expected_last_layer, Some(ERGO_ROUTED_LAYERS));
        assert_eq!(
            meta_d.output_path,
            PathBuf::from("/var/log/audit/ergo-tap-audit-emu-rank2-decode0.json")
        );
        assert_ne!(meta_p.output_path, meta_d.output_path);
        Ok(())
    }

    fn make_synthetic_slab(layer: usize, rows: usize, width: usize) -> ExpertTapSlab {
        let up_svh = vec![1.0f32; width];
        let down_suh = vec![1.0f32; width];
        let down_svh = vec![1.0f32; HIDDEN];
        let up_accum = vec![0.5f32; rows * width];
        let activation = vec![f32_to_bf16_bits(0.25); rows * width];
        let down_rotated = vec![f32_to_f16_bits(0.25); rows * width];
        let down_accum = vec![0.5f32; rows * HIDDEN];
        let row_metas = vec![
            RowMeta {
                source_kind: ExpertV2SourceKind::Prefill,
                token_position: 42,
            };
            rows
        ];
        ExpertTapSlab {
            layer,
            width,
            rows,
            row_metas,
            scales: Arc::new(CachedExpertScales {
                up_svh,
                down_suh,
                down_svh,
            }),
            up_accum,
            activation,
            down_rotated,
            down_accum,
            wire_stride: 1,
        }
    }

    #[test]
    fn byte_budget_backpressure_blocks_above_budget_and_admits_single_oversized_slab() -> Result<()>
    {
        let slab_a = make_synthetic_slab(1, 2, 640);
        let slab_a_bytes = slab_a.payload_bytes();
        assert!(slab_a_bytes > 60_000, "unexpected slab size: {slab_a_bytes}");
        // Budget fits 1 slab comfortably, but NOT 2 slabs (even though slab cap is 128).
        let budget = slab_a_bytes + (slab_a_bytes / 2);

        let queue_state = Arc::new((
            Mutex::new(QueueState {
                queue: VecDeque::new(),
                queued_bytes: 0,
                in_flight: 0,
                closed: false,
                max_queued_slabs: MAX_QUEUED_SLABS,
                max_queued_bytes: budget,
            }),
            Condvar::new(),
            Condvar::new(),
        ));

        // 1. Slab A fits within byte budget -> enqueues immediately.
        enqueue_slab_into(&queue_state, slab_a);
        {
            let st = lock_or_recover(&queue_state.0);
            assert_eq!(st.queue.len(), 1);
            assert_eq!(st.queued_bytes, slab_a_bytes);
        }

        // 2. Slab B would push queued_bytes to 2 * slab_a_bytes > budget -> blocks despite len=1 < 128.
        let (tx, rx) = std::sync::mpsc::channel();
        let q_prod = Arc::clone(&queue_state);
        let slab_b = make_synthetic_slab(2, 2, 640);
        let prod = std::thread::spawn(move || {
            enqueue_slab_into(&q_prod, slab_b);
            let _ = tx.send(());
        });
        assert!(
            rx.recv_timeout(Duration::from_millis(60)).is_err(),
            "enqueue_slab must block when byte budget would be exceeded"
        );
        {
            let st = lock_or_recover(&queue_state.0);
            assert_eq!(st.queue.len(), 1);
            assert_eq!(st.queued_bytes, slab_a_bytes);
        }

        // Popping Slab A frees byte budget and unblocks Slab B immediately.
        let popped_a = pop_slab_from(&queue_state).expect("slab A");
        assert_eq!(popped_a.layer, 1);
        rx.recv_timeout(Duration::from_secs(2))
            .expect("producer must unblock after pop frees byte budget");
        prod.join().expect("producer join");
        let popped_b = pop_slab_from(&queue_state).expect("slab B");
        assert_eq!(popped_b.layer, 2);
        {
            let st = lock_or_recover(&queue_state.0);
            assert_eq!(st.queue.len(), 0);
            assert_eq!(st.queued_bytes, 0);
        }

        // 3. Single oversized slab (> budget) MUST be admitted when queue is empty (no deadlock!).
        let oversized = make_synthetic_slab(3, 6, 640);
        let oversized_bytes = oversized.payload_bytes();
        assert!(oversized_bytes > budget);
        enqueue_slab_into(&queue_state, oversized);
        {
            let st = lock_or_recover(&queue_state.0);
            assert_eq!(st.queue.len(), 1);
            assert_eq!(st.queued_bytes, oversized_bytes);
        }

        // 4. Another slab arriving while the oversized slab occupies the queue MUST block until popped.
        let (tx2, rx2) = std::sync::mpsc::channel();
        let q_prod2 = Arc::clone(&queue_state);
        let small = make_synthetic_slab(4, 1, 640);
        let small_bytes = small.payload_bytes();
        let prod2 = std::thread::spawn(move || {
            enqueue_slab_into(&q_prod2, small);
            let _ = tx2.send(());
        });
        assert!(
            rx2.recv_timeout(Duration::from_millis(60)).is_err(),
            "subsequent slab must wait while oversized slab is queued"
        );
        let popped_ov = pop_slab_from(&queue_state).expect("oversized slab");
        assert_eq!(popped_ov.layer, 3);
        rx2.recv_timeout(Duration::from_secs(2))
            .expect("small slab must unblock once oversized slab is popped");
        prod2.join().expect("producer2 join");
        {
            let st = lock_or_recover(&queue_state.0);
            assert_eq!(st.queue.len(), 1);
            assert_eq!(st.queued_bytes, small_bytes);
        }
        let popped_small = pop_slab_from(&queue_state).expect("small slab");
        assert_eq!(popped_small.layer, 4);
        assert_eq!(lock_or_recover(&queue_state.0).queued_bytes, 0);
        Ok(())
    }

    #[test]
    fn oversized_slabs_drain_end_to_end_without_deadlock() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let out_path = dir.path().join("ergo-tap-audit-oversized-rank0-prefill.json");
        // Budget of 1 byte forces every single slab to exercise the oversized-slab path!
        let audit = ErgoTapAudit::new_with_limits(
            ReportMeta {
                host: "test".into(),
                rank: 0,
                world: 6,
                owner: "prefill".into(),
                output_path: out_path.clone(),
                wire_stride: 1,
                expected_layer_count: 4,
                expected_last_layer: Some(4),
                flush_interval: PERIODIC_FLUSH_INTERVAL,
            },
            2,
            MAX_QUEUED_SLABS,
            1,
        )?;
        for layer in 1..=4usize {
            audit.enqueue_slab(make_synthetic_slab(layer, 2, 640));
            audit.enqueue_slab(make_synthetic_slab(layer, 1, 640));
        }
        let report = audit.drain_and_snapshot();
        assert_eq!(report.global.routed_rows, 12);
        assert_eq!(report.layers_present, vec![1, 2, 3, 4]);
        drop(audit);
        assert!(out_path.is_file());
        Ok(())
    }

    #[test]
    fn periodic_and_layer_coverage_flushes_fire_while_queue_remains_busy() -> Result<()> {
        let dir = tempfile::tempdir()?;

        // Part A: Time-based periodic flush fires even when `remaining > 0` continuously.
        let periodic_path = dir.path().join("ergo-tap-audit-periodic-rank0-prefill.json");
        let audit_periodic = ErgoTapAudit::new(
            ReportMeta {
                host: "test".into(),
                rank: 0,
                world: 6,
                owner: "prefill".into(),
                output_path: periodic_path.clone(),
                wire_stride: 1,
                expected_layer_count: 8,
                expected_last_layer: Some(8),
                flush_interval: Duration::from_millis(25),
            },
            2,
        )?;
        // Hold a synthetic in_flight count so `remaining` stays >= 1 during processing.
        {
            let mut st = lock_or_recover(&audit_periodic.queue_state.0);
            st.in_flight += 1;
        }
        std::thread::sleep(Duration::from_millis(35));
        audit_periodic.enqueue_slab(make_synthetic_slab(1, 1, 640));
        let deadline = Instant::now() + Duration::from_secs(3);
        while !periodic_path.is_file() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(
            periodic_path.is_file(),
            "time-based periodic flush must publish even when remaining > 0"
        );
        let parsed: RankTapAuditReport = serde_json::from_slice(&std::fs::read(&periodic_path)?)?;
        assert_eq!(parsed.layers_present, vec![1]);
        {
            let mut st = lock_or_recover(&audit_periodic.queue_state.0);
            st.in_flight = st.in_flight.saturating_sub(1);
        }
        drop(audit_periodic);

        // Part B: Full layer coverage flush fires without any magic layer 63 and while remaining > 0.
        let cov_path = dir.path().join("ergo-tap-audit-coverage-rank0-prefill.json");
        let audit_cov = ErgoTapAudit::new(
            ReportMeta {
                host: "test".into(),
                rank: 0,
                world: 6,
                owner: "prefill".into(),
                output_path: cov_path.clone(),
                wire_stride: 1,
                expected_layer_count: 3,
                expected_last_layer: Some(12),
                flush_interval: Duration::from_secs(3600),
            },
            2,
        )?;
        {
            let mut st = lock_or_recover(&audit_cov.queue_state.0);
            st.in_flight += 1;
        }
        for layer in [10usize, 11, 12] {
            audit_cov.enqueue_slab(make_synthetic_slab(layer, 1, 640));
        }
        let deadline = Instant::now() + Duration::from_secs(3);
        while !cov_path.is_file() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(
            cov_path.is_file(),
            "full layer coverage must trigger flush without magic layer 63 even when remaining > 0"
        );
        let parsed_cov: RankTapAuditReport = serde_json::from_slice(&std::fs::read(&cov_path)?)?;
        assert_eq!(parsed_cov.layers_present, vec![10, 11, 12]);
        {
            let mut st = lock_or_recover(&audit_cov.queue_state.0);
            st.in_flight = st.in_flight.saturating_sub(1);
        }
        drop(audit_cov);

        // Part C: `expected_last_layer` completion flush fires when `remaining == 0`
        // without waiting for `flush_interval` or full-layer coverage.
        let last_path = dir.path().join("ergo-tap-audit-lastlayer-rank0-prefill.json");
        let audit_last = ErgoTapAudit::new(
            ReportMeta {
                host: "test".into(),
                rank: 0,
                world: 6,
                owner: "prefill".into(),
                output_path: last_path.clone(),
                wire_stride: 1,
                expected_layer_count: 8,
                expected_last_layer: Some(12),
                flush_interval: Duration::from_secs(3600),
            },
            1,
        )?;
        audit_last.enqueue_slab(make_synthetic_slab(5, 1, 640));
        let _ = audit_last.drain_and_snapshot();
        // Wait for initial idle flush (`flushes_completed == 0`) to finish.
        let deadline = Instant::now() + Duration::from_secs(3);
        while lock_or_recover(&audit_last.acc).flushes_completed < 1 && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(lock_or_recover(&audit_last.acc).flushes_completed, 1);
        // Immediately enqueue `expected_last_layer = 12` (< 500ms elapsed, only 2/8 layers seen).
        audit_last.enqueue_slab(make_synthetic_slab(12, 1, 640));
        let _ = audit_last.drain_and_snapshot();
        let deadline = Instant::now() + Duration::from_secs(3);
        while lock_or_recover(&audit_last.acc).flushes_completed < 2 && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(lock_or_recover(&audit_last.acc).flushes_completed >= 2);
        let parsed_last: RankTapAuditReport = serde_json::from_slice(&std::fs::read(&last_path)?)?;
        assert_eq!(parsed_last.layers_present, vec![5, 12]);
        drop(audit_last);
        Ok(())
    }

    #[test]
    fn concurrent_flushes_are_serialized_monotonic_and_clean_up_temp_files() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let out_path = dir.path().join("ergo-tap-audit-concurrent-rank0-prefill.json");
        let audit = Arc::new(ErgoTapAudit::new(
            ReportMeta {
                host: "test".into(),
                rank: 0,
                world: 6,
                owner: "prefill".into(),
                output_path: out_path.clone(),
                wire_stride: 1,
                expected_layer_count: 4,
                expected_last_layer: Some(4),
                flush_interval: Duration::from_millis(1),
            },
            4,
        )?);

        let stop_reader = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let reader_stop = Arc::clone(&stop_reader);
        let reader_path = out_path.clone();
        let reader = std::thread::spawn(move || -> Result<usize> {
            let mut last_waves = 0u64;
            let mut reads = 0usize;
            while !reader_stop.load(Ordering::Relaxed) {
                if let Ok(bytes) = std::fs::read(&reader_path) {
                    let rep: RankTapAuditReport = serde_json::from_slice(&bytes)
                        .context("concurrent reader saw torn/invalid JSON")?;
                    assert!(
                        rep.waves_audited >= last_waves,
                        "non-monotonic flush detected: saw waves={} after {}",
                        rep.waves_audited,
                        last_waves
                    );
                    last_waves = rep.waves_audited;
                    reads += 1;
                }
                std::thread::yield_now();
            }
            Ok(reads)
        });

        let threads = 8usize;
        let iters = 24usize;
        let mut handles = Vec::with_capacity(threads);
        for t in 0..threads {
            let a = Arc::clone(&audit);
            handles.push(std::thread::spawn(move || -> Result<()> {
                for i in 0..iters {
                    {
                        let mut g = lock_or_recover(&a.acc);
                        g.waves_audited += 1;
                        g.dirty = true;
                    }
                    if i % 6 == 0 {
                        a.enqueue_slab(make_synthetic_slab((t % 4) + 1, 1, 640));
                    }
                    a.flush()?;
                }
                Ok(())
            }));
        }
        for h in handles {
            h.join().expect("flusher thread panicked")?;
        }
        let _ = audit.drain_and_snapshot();
        audit.flush()?;
        stop_reader.store(true, Ordering::Relaxed);
        let _reads = reader.join().expect("reader thread panicked")?;

        let final_rep: RankTapAuditReport = serde_json::from_slice(&std::fs::read(&out_path)?)?;
        assert_eq!(final_rep.waves_audited, (threads * iters) as u64);
        assert_eq!(final_rep.global.routed_rows, (threads * (iters / 6)) as u64);

        // Verify zero leftover `.tmp` files in the directory.
        let leftover_tmps: Vec<_> = std::fs::read_dir(dir.path())?
            .filter_map(|e| e.ok())
            .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("tmp"))
            .collect();
        assert!(
            leftover_tmps.is_empty(),
            "leftover temp files found after concurrent flushes: {leftover_tmps:?}"
        );

        // Direct concurrent `write_report_atomic` calls also use unique temp paths with no ENOENT.
        let direct_path = dir.path().join("ergo-tap-audit-direct-rank0-prefill.json");
        let rep_arc = Arc::new(final_rep);
        let mut direct_handles = Vec::new();
        for _ in 0..8 {
            let p = direct_path.clone();
            let r = Arc::clone(&rep_arc);
            direct_handles.push(std::thread::spawn(move || -> Result<()> {
                for _ in 0..16 {
                    write_report_atomic(&p, &r)?;
                }
                Ok(())
            }));
        }
        for h in direct_handles {
            h.join().expect("direct writer panicked")?;
        }
        let parsed_direct: RankTapAuditReport =
            serde_json::from_slice(&std::fs::read(&direct_path)?)?;
        assert_eq!(parsed_direct.waves_audited, rep_arc.waves_audited);

        // Error path cleans up unique temp file when rename fails (target is a directory).
        let dir_target = dir.path().join("not-a-file.json");
        std::fs::create_dir(&dir_target)?;
        assert!(write_report_atomic(&dir_target, &rep_arc).is_err());
        let leftover_after_err: Vec<_> = std::fs::read_dir(dir.path())?
            .filter_map(|e| e.ok())
            .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("tmp"))
            .collect();
        assert!(
            leftover_after_err.is_empty(),
            "temp file leaked after rename error: {leftover_after_err:?}"
        );
        Ok(())
    }

    #[test]
    fn mutex_poison_recovery_never_panics_and_flushes_cleanly() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let out_path = dir.path().join("ergo-tap-audit-poison-rank0-prefill.json");
        let mut audit = ErgoTapAudit::new(
            ReportMeta {
                host: "test".into(),
                rank: 0,
                world: 6,
                owner: "prefill".into(),
                output_path: out_path.clone(),
                wire_stride: 1,
                expected_layer_count: 1,
                expected_last_layer: Some(1),
                flush_interval: PERIODIC_FLUSH_INTERVAL,
            },
            1,
        )?;

        // Deliberately poison both `acc` and `flush_lock`.
        let acc_clone = Arc::clone(&audit.acc);
        let _ = std::thread::spawn(move || {
            let _g = acc_clone.lock().unwrap();
            panic!("simulated poison on acc");
        })
        .join();
        let flush_clone = Arc::clone(&audit.flush_lock);
        let _ = std::thread::spawn(move || {
            let _g = flush_clone.lock().unwrap();
            panic!("simulated poison on flush_lock");
        })
        .join();

        assert!(audit.acc.is_poisoned());
        assert!(audit.flush_lock.is_poisoned());

        // Diagnostic auditor must recover safely without panicking or aborting the daemon.
        audit.note_wave();
        audit.enqueue_slab(make_synthetic_slab(1, 1, 640));
        let snap = audit.drain_and_snapshot();
        assert_eq!(snap.waves_audited, 1);
        assert_eq!(snap.global.routed_rows, 1);
        audit.flush()?;
        drop(audit);

        let parsed: RankTapAuditReport = serde_json::from_slice(&std::fs::read(&out_path)?)?;
        assert_eq!(parsed.waves_audited, 1);
        assert_eq!(parsed.global.routed_rows, 1);
        Ok(())
    }
}
