//! Exact sliding-window (`window = 2048`) boundary, ring-wrap, RoPE, single-key,
//! and 64-key-page verification for Muse-Glimmer-1.5-30B SWA attention (`#1085` I2).
//!
//! Full-model prefill-vs-decode checks (`--check-prefill-rounding`) can pass even if
//! the SWA window is off by one (`2047` / `2049` / `2112`), RoPE is off by one, or a
//! key/page is dropped, because natural-language attention weight is concentrated on
//! recent tokens and diluted across 52 layers.
//!
//! This module builds zero-dilution adversarial synthetic `(Q_raw, K_raw, V)` probes
//! evaluated at `query_pos = ring_rows + 3` (wrapping past both `window = 2048` and
//! `ring_rows = 2112` / `2176`) with all `V` entries strictly in `{0.0, 1.0}` (exact
//! under BF16, FP8 E4M3, and asymmetric I8 KV caches):
//!
//! - Head `0` (`edge_in_2047`): targets `t = query_pos - 2047` (oldest INCLUDED key).
//!   Fails with `delta = 1.0` if `window <= 2047` or if `t = query_pos - 2047` is dropped.
//! - Head `1` (`edge_out_2048`): targets `t = query_pos - 2048` (first EXCLUDED key).
//!   Fails with `delta = 1.0` if `window >= 2049` (including `2112`).
//! - Head `2` (`edge_out_2049`): targets `t = query_pos - 2049` (second EXCLUDED key).
//!   Fails with `delta = 1.0` if `window >= 2050` (including `2112`).
//! - Head `3` (`rope_exact`): pre-inverted high-frequency pair `d = 0` (`inv_freq[0] = 1.0`
//!   rad/token) targeting `t = query_pos - 17` (`V[3] = 1`) with `±90°` distractors at
//!   `query_pos - 18` and `query_pos - 19` (`V[8] = 1`). Any `±1` relative RoPE shift
//!   flips attention onto a distractor (`delta = 1.0`), and direct `q_out` comparison
//!   catches global `Q+K` RoPE shifts (`delta > 4.0`).
//! - Head `4` (`ring_wrap_current`): targets `t = query_pos` (`V[4] = 1`) while stale
//!   overwritten ring slot `t = query_pos % ring_rows` carries poison (`V[9] = 1`).
//! - Head `5` / `6` (`split_kv_1024` / `split_kv_1023`): target the 2-split SWA decode
//!   boundary (`split_chunk = 1024`) at `query_pos - 1024` and `query_pos - 1023`.
//! - Head `7` (`causal_future`): targets `t = query_pos + 1` (present in multi-token
//!   prefill `kv_step`; must remain strictly masked, `out = 0.0`).
//! - Head `8` (`uniform_pages_and_keys`): `q_rot` lives solely in RoPE pair `15` where
//!   EVERY key is identically `0.0` (exact `0.0` score in BF16/FP8/I8 -> uniform `1/2048`
//!   weight over every visible key):
//!   - Dims `16..48` encode `1` on channel `16 + ((t / 64) % 32)` -> exact `1/32 = 0.03125`
//!     per 64-key page; dropping ANY 64-key page produces `delta = 0.03125` (`125x` bar).
//!   - Dims `64..128` encode `1` on channel `64 + (t % 64)` -> exact `1/64 = 0.015625`
//!     per residue; dropping ANY single key in `[query_pos - 2047, query_pos]` drops its
//!     channel to `31/2047 = 0.015144` (`delta = 4.81e-4` vs `2.5e-4` bar).
//! - Heads `9..16`: mirror the probes across the remaining warp lanes of the `tile_m = 16`
//!   GQA CTA; TP1 repeats the same 16-head probe identically on both KV groups.

use super::programs::AttentionPrograms;
use crate::shared::memory::{
    device::{Allocation, Device, Stream},
    Tag,
};
use anyhow::{bail, ensure, Result};
use cuteafd_ffi::{
    CuteafdDeviceBuffer as Buffer, DecodeStepHeader, DecodeStepHeaderDeviceRef,
};
use cuteafd_loader_muse_glimmer::families::muse_glimmer::{
    attention_scratch_bytes, Config, KvLayout, MuseKvFormats, HEAD_DIM, ROPE_HALF_DIM,
    SWA_DECODE_MAX_SPLITS,
};
use std::sync::LazyLock;

pub const SWA_WINDOW: usize = 2048;
pub const SWA_PAGE_ROWS: usize = 64;
const QK_SCALE: f32 = 3.87;
const RMS_NORM_EPS: f32 = 1e-5;
const GQA_GROUP: usize = 16;

// Tolerances calibrated to pass BF16 / FP8 / I8 exact SWA kernels while failing
// decisively on 2047/2049 window errors (delta 1.0), RoPE ±1 (delta 1.0 / >4.0),
// dropped 64-key pages (delta 0.03125), and any dropped single key (delta 4.81e-4).
const SPIKE_TOL: f64 = 0.05;
const UNIFORM_PAGE_TOL: f64 = 0.002;
const UNIFORM_KEY_TOL: f64 = 0.00025;
const Q_ROPE_TOL: f64 = 0.35;

static INV_FREQ: LazyLock<[f32; ROPE_HALF_DIM]> = LazyLock::new(|| {
    std::array::from_fn(|i| 1.0 / Config::ROPE_THETA.powf((2 * i) as f32 / HEAD_DIM as f32))
});

#[inline]
pub(super) fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    ((bits.wrapping_add(0x7fff + ((bits >> 16) & 1))) >> 16) as u16
}

#[inline]
pub(super) fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

#[inline]
fn bf16_round(v: f32) -> f32 {
    bf16_bits_to_f32(f32_to_bf16_bits(v))
}

/// Visible SWA key range `[lo, hi]` (inclusive) for a query at `pos` under `window`.
#[inline]
pub(super) fn swa_visible_range(pos: usize, window: usize) -> (usize, usize) {
    assert!(window > 0, "SWA window must be positive");
    (pos.saturating_sub(window - 1), pos)
}

/// Inverse split-half D128 RoPE on a single 2D pair `(pair, pair + 64)` so that
/// `qk_norm_rope_swa` at `position` rotates the resulting unit-RMS vector back onto
/// `(target_cos, target_sin)`.
fn write_pre_inverted_pair(
    dst: &mut [u16],
    pair: usize,
    position: usize,
    target_cos: f32,
    target_sin: f32,
) {
    debug_assert_eq!(dst.len(), HEAD_DIM);
    debug_assert!(pair < ROPE_HALF_DIM);
    let angle = (position as f32) * INV_FREQ[pair];
    let c = bf16_round(angle.cos());
    let s = bf16_round(angle.sin());
    let amp = (HEAD_DIM as f32).sqrt();
    let u0 = target_cos * amp;
    let u2 = target_sin * amp;
    dst[pair] = f32_to_bf16_bits(u0 * c + u2 * s);
    dst[pair + ROPE_HALF_DIM] = f32_to_bf16_bits(-u0 * s + u2 * c);
}

#[derive(Debug, Clone)]
pub struct SwaEdgeProbe {
    pub heads: usize,
    pub kv_heads: usize,
    pub ring_rows: usize,
    pub query_pos: usize,
    pub total_tokens: usize,
    /// `[total_tokens, heads, 128]` raw BF16 queries (before QK-norm/3.87/RoPE).
    pub q_raw: Vec<u16>,
    /// `[total_tokens, kv_heads, 128]` raw BF16 keys (before QK-norm/RoPE).
    pub k_raw: Vec<u16>,
    /// `[total_tokens, kv_heads, 128]` BF16 values (entries strictly in `{0.0, 1.0}`).
    pub v: Vec<u16>,
}

impl SwaEdgeProbe {
    pub fn build(heads: usize, kv_heads: usize, ring_rows: usize) -> Result<Self> {
        ensure!(
            kv_heads > 0 && heads == kv_heads * GQA_GROUP,
            "Muse-Glimmer SWA edge probe requires 16:1 GQA (heads={heads}, kv_heads={kv_heads})"
        );
        ensure!(
            ring_rows >= SWA_WINDOW + 64 && ring_rows % SWA_PAGE_ROWS == 0,
            "ring_rows ({ring_rows}) must be a multiple of 64 and >= {}",
            SWA_WINDOW + 64
        );
        // Evaluate strictly past both `window = 2048` and `ring_rows` wrap, with one
        // future token `query_pos + 1` to test causal masking inside multi-token prefill.
        let query_pos = ring_rows + 3;
        let total_tokens = query_pos + 2;

        let t_in_2047 = query_pos - (SWA_WINDOW - 1);
        let t_out_2048 = query_pos - SWA_WINDOW;
        let t_out_2049 = query_pos - (SWA_WINDOW + 1);
        let t_rope = query_pos - 17;
        let t_rope_pos = query_pos - 18;
        let t_rope_neg = query_pos - 19;
        let t_stale_wrap = query_pos % ring_rows;
        let t_split_1024 = query_pos - 1024;
        let t_split_1023 = query_pos - 1023;
        let t_future = query_pos + 1;

        let one = f32_to_bf16_bits(1.0);
        let mut k_raw = vec![0u16; total_tokens * kv_heads * HEAD_DIM];
        let mut v = vec![0u16; total_tokens * kv_heads * HEAD_DIM];

        for t in 0..total_tokens {
            let (pair, tc, ts, spike_dim) = if t == t_in_2047 {
                (1, 1.0, 0.0, Some(0))
            } else if t == t_out_2048 {
                (2, 1.0, 0.0, Some(1))
            } else if t == t_out_2049 {
                (3, 1.0, 0.0, Some(2))
            } else if t == t_rope {
                (0, 1.0, 0.0, Some(3))
            } else if t == t_rope_pos {
                (0, 0.0, 1.0, Some(8))
            } else if t == t_rope_neg {
                (0, 0.0, -1.0, Some(8))
            } else if t == t_stale_wrap {
                (4, 1.0, 0.0, Some(9))
            } else if t == query_pos {
                (4, 1.0, 0.0, Some(4))
            } else if t == t_split_1024 {
                (5, 1.0, 0.0, Some(5))
            } else if t == t_split_1023 {
                (6, 1.0, 0.0, Some(6))
            } else if t == t_future {
                (7, 1.0, 0.0, Some(7))
            } else {
                // Background keys live in pair 10, orthogonal to all probe heads (0..8, 15).
                (10, 1.0, 0.0, None)
            };
            let page_ch = 16 + ((t / SWA_PAGE_ROWS) % 32);
            let key_ch = 64 + (t % SWA_PAGE_ROWS);

            for g in 0..kv_heads {
                let off = (t * kv_heads + g) * HEAD_DIM;
                write_pre_inverted_pair(&mut k_raw[off..off + HEAD_DIM], pair, t, tc, ts);
                if let Some(dim) = spike_dim {
                    v[off + dim] = one;
                }
                v[off + page_ch] = one;
                v[off + key_ch] = one;
            }
        }

        // Map the 16 query heads per KV group onto the 9 distinct probes (with heads 9..15
        // mirroring the edge, RoPE, wrap, split, causal, and uniform probes).
        const HEAD_PAIR: [usize; GQA_GROUP] = [
            1,  // h=0:  edge_in_2047  (t = p - 2047)
            2,  // h=1:  edge_out_2048 (t = p - 2048, MUST be excluded)
            3,  // h=2:  edge_out_2049 (t = p - 2049, MUST be excluded)
            0,  // h=3:  rope_exact    (t = p - 17 vs ±90° distractors at p-18/p-19)
            4,  // h=4:  ring_wrap     (t = p vs stale slot p % ring_rows)
            5,  // h=5:  split_kv_1024 (t = p - 1024)
            6,  // h=6:  split_kv_1023 (t = p - 1023)
            7,  // h=7:  causal_future (t = p + 1, MUST be masked)
            15, // h=8:  uniform       (orthogonal to ALL keys -> 1/2048 per visible key)
            1,  // h=9:  mirror edge_in_2047
            2,  // h=10: mirror edge_out_2048
            0,  // h=11: mirror rope_exact
            4,  // h=12: mirror ring_wrap
            5,  // h=13: mirror split_kv_1024
            7,  // h=14: mirror causal_future
            15, // h=15: mirror uniform
        ];

        let mut q_raw = vec![0u16; total_tokens * heads * HEAD_DIM];
        // Populate valid unit-RMS raw queries for every token so QK-norm never divides by zero.
        for t in 0..total_tokens {
            for h in 0..heads {
                let off = (t * heads + h) * HEAD_DIM;
                let pair = if t == query_pos {
                    HEAD_PAIR[h % GQA_GROUP]
                } else {
                    15
                };
                write_pre_inverted_pair(&mut q_raw[off..off + HEAD_DIM], pair, t, 1.0, 0.0);
            }
        }

        Ok(Self {
            heads,
            kv_heads,
            ring_rows,
            query_pos,
            total_tokens,
            q_raw,
            k_raw,
            v,
        })
    }

    pub fn rope_cos_sin_for_range(&self, start: usize, len: usize) -> (Vec<u16>, Vec<u16>) {
        let mut cos = Vec::with_capacity(len * ROPE_HALF_DIM);
        let mut sin = Vec::with_capacity(len * ROPE_HALF_DIM);
        for pos in start..start + len {
            let p = pos as f32;
            for &inv in INV_FREQ.iter() {
                let angle = p * inv;
                cos.push(f32_to_bf16_bits(angle.cos()));
                sin.push(f32_to_bf16_bits(angle.sin()));
            }
        }
        (cos, sin)
    }

    /// Exact CPU `qk_norm_rope_swa` transform (matching SparkInfer `_QkNormRopeCore._norm_rope_head`).
    pub fn qk_norm_rope_head(&self, raw: &[u16], pos: usize, is_query: bool) -> [f32; HEAD_DIM] {
        debug_assert_eq!(raw.len(), HEAD_DIM);
        let mut x = [0.0f32; HEAD_DIM];
        let mut sq = 0.0f32;
        for d in 0..HEAD_DIM {
            let v = bf16_bits_to_f32(raw[d]);
            x[d] = v;
            sq += v * v;
        }
        let inv = 1.0f32 / (sq * (1.0f32 / HEAD_DIM as f32) + RMS_NORM_EPS).sqrt();
        let mut a = [0.0f32; HEAD_DIM];
        for d in 0..HEAD_DIM {
            let mut val = bf16_round(x[d] * inv);
            if is_query {
                val = bf16_round(val * QK_SCALE);
            }
            a[d] = val;
        }
        let mut out = [0.0f32; HEAD_DIM];
        let pf = pos as f32;
        for d in 0..ROPE_HALF_DIM {
            let angle = pf * INV_FREQ[d];
            let c = bf16_round(angle.cos());
            let s = bf16_round(angle.sin());
            let a0 = a[d];
            let a2 = a[d + ROPE_HALF_DIM];
            out[d] = bf16_round(bf16_round(a0 * c) + bf16_round((-a2) * s));
            out[d + ROPE_HALF_DIM] = bf16_round(bf16_round(a2 * c) + bf16_round(a0 * s));
        }
        out
    }

    /// Independent closed-form analytical oracle for `q_out[query_pos]` and
    /// `attn_out[query_pos]` under the exact `window = 2048` contract.
    /// Intentionally shares NO code with `swa_visible_range` or `simulate_cpu` so
    /// mutating the window/RoPE/ring implementation cannot mask a bug in the oracle.
    pub fn oracle_at_query_pos(&self) -> (Vec<f32>, Vec<f32>) {
        let p = self.query_pos;
        let mut q_expected = vec![0.0f32; self.heads * HEAD_DIM];
        let mut out_expected = vec![0.0f32; self.heads * HEAD_DIM];

        for h in 0..self.heads {
            let q_off = (p * self.heads + h) * HEAD_DIM;
            let raw = &self.q_raw[q_off..q_off + HEAD_DIM];
            let mut sq = 0.0f64;
            for &b in raw {
                let x = f64::from(bf16_bits_to_f32(b));
                sq += x * x;
            }
            let inv = 1.0f64 / (sq / HEAD_DIM as f64 + f64::from(RMS_NORM_EPS)).sqrt();
            let mut a = [0.0f64; HEAD_DIM];
            for d in 0..HEAD_DIM {
                a[d] = f64::from(bf16_bits_to_f32(raw[d])) * inv * f64::from(QK_SCALE);
            }
            for d in 0..ROPE_HALF_DIM {
                let angle = (p as f64) * f64::from(INV_FREQ[d]);
                let (s, c) = angle.sin_cos();
                q_expected[h * HEAD_DIM + d] = (a[d] * c - a[d + ROPE_HALF_DIM] * s) as f32;
                q_expected[h * HEAD_DIM + d + ROPE_HALF_DIM] =
                    (a[d + ROPE_HALF_DIM] * c + a[d] * s) as f32;
            }

            let dst = &mut out_expected[h * HEAD_DIM..(h + 1) * HEAD_DIM];
            match h % GQA_GROUP {
                0 | 9 => dst[0] = 1.0,  // edge_in_2047: t = p - 2047 INCLUDED
                1 | 10 => dst[1] = 0.0, // edge_out_2048: t = p - 2048 EXCLUDED
                2 => dst[2] = 0.0,      // edge_out_2049: t = p - 2049 EXCLUDED
                3 | 11 => {
                    dst[3] = 1.0; // rope_exact: t = p - 17 aligned
                    dst[8] = 0.0; // ±90° distractors rejected
                }
                4 | 12 => {
                    dst[4] = 1.0; // ring_wrap: current t = p read
                    dst[9] = 0.0; // stale overwritten slot p % ring_rows rejected
                }
                5 | 13 => dst[5] = 1.0, // split_kv_1024: t = p - 1024
                6 => dst[6] = 1.0,      // split_kv_1023: t = p - 1023
                7 | 14 => dst[7] = 0.0, // causal_future: t = p + 1 MASKED
                8 | 15 => {
                    // Uniform 1/2048 over all 2048 visible keys: 64 keys per page (1/32),
                    // 32 occurrences per mod-64 residue (1/64).
                    for pg in 0..32 {
                        dst[16 + pg] = 1.0 / 32.0;
                    }
                    for rem in 0..SWA_PAGE_ROWS {
                        dst[64 + rem] = 1.0 / 64.0;
                    }
                }
                _ => unreachable!(),
            }
        }
        (q_expected, out_expected)
    }

    /// Exact CPU simulator of `qk_norm_rope_swa` + circular `ring` + `attention_swa_*`
    /// (with configurable `max_splits = 1` prefill or `max_splits = 2, split_chunk = 1024`
    /// split-KV decode) plus optional fault injection for mutation self-testing.
    pub fn simulate_cpu(&self, fault: SwaFault, max_splits: usize) -> (Vec<f32>, Vec<f32>) {
        let p = self.query_pos;
        let window = match fault {
            SwaFault::Window(w) => w,
            _ => SWA_WINDOW,
        };
        let q_rope_pos = match fault {
            SwaFault::QueryRopeShift(delta) => (p as isize + delta).max(0) as usize,
            SwaFault::GlobalRopeShift(delta) => (p as isize + delta).max(0) as usize,
            _ => p,
        };
        let key_rope_delta: isize = match fault {
            SwaFault::GlobalRopeShift(delta) => delta,
            _ => 0,
        };

        // 1. Populate the circular ring `0..query_pos` and current step `query_pos..total_tokens`.
        let mut ring_k = vec![[0.0f32; HEAD_DIM]; self.ring_rows * self.kv_heads];
        let mut ring_v = vec![[0.0f32; HEAD_DIM]; self.ring_rows * self.kv_heads];
        let mut step_k = vec![[0.0f32; HEAD_DIM]; self.total_tokens * self.kv_heads];
        let mut step_v = vec![[0.0f32; HEAD_DIM]; self.total_tokens * self.kv_heads];

        for t in 0..self.total_tokens {
            let k_pos = (t as isize + key_rope_delta).max(0) as usize;
            for g in 0..self.kv_heads {
                let off = (t * self.kv_heads + g) * HEAD_DIM;
                let k_rot = self.qk_norm_rope_head(&self.k_raw[off..off + HEAD_DIM], k_pos, false);
                let mut v_row = [0.0f32; HEAD_DIM];
                for d in 0..HEAD_DIM {
                    v_row[d] = bf16_bits_to_f32(self.v[off + d]);
                }
                step_k[t * self.kv_heads + g] = k_rot;
                step_v[t * self.kv_heads + g] = v_row;
                if t < p {
                    let skip_commit =
                        matches!(fault, SwaFault::SkipRingOverwrite) && t >= self.ring_rows;
                    if !skip_commit {
                        let slot = (t % self.ring_rows) * self.kv_heads + g;
                        ring_k[slot] = k_rot;
                        ring_v[slot] = v_row;
                    }
                }
            }
        }

        // 2. Transform query at `query_pos`.
        let mut q_out = vec![0.0f32; self.heads * HEAD_DIM];
        for h in 0..self.heads {
            let off = (p * self.heads + h) * HEAD_DIM;
            let q_rot =
                self.qk_norm_rope_head(&self.q_raw[off..off + HEAD_DIM], q_rope_pos, true);
            q_out[h * HEAD_DIM..(h + 1) * HEAD_DIM].copy_from_slice(&q_rot);
        }

        // 3. Determine visible keys according to `window` and fault injection.
        let (lo, mut hi) = swa_visible_range(p, window);
        if matches!(fault, SwaFault::CausalLeak) {
            hi = (p + 1).min(self.total_tokens - 1);
        }
        let mut visible_keys: Vec<usize> = (lo..=hi)
            .filter(|&k| match fault {
                SwaFault::DropKey(dead) => k != dead,
                SwaFault::DropPage64(page_start) => !(page_start..page_start + SWA_PAGE_ROWS).contains(&k),
                _ => true,
            })
            .collect();
        if visible_keys.is_empty() {
            visible_keys.push(p);
        }

        let softmax_scale = 1.0f64 / (HEAD_DIM as f64).sqrt();
        let mut attn_out = vec![0.0f32; self.heads * HEAD_DIM];
        let split_chunk = 1024usize;
        let num_splits = if max_splits <= 1 {
            1
        } else {
            visible_keys.len().div_ceil(split_chunk).clamp(1, max_splits)
        };

        for h in 0..self.heads {
            let g = h / GQA_GROUP;
            let qh = &q_out[h * HEAD_DIM..(h + 1) * HEAD_DIM];

            let mut split_partials = Vec::with_capacity(num_splits);
            let mut split_lses = Vec::with_capacity(num_splits);
            let per_split = visible_keys.len().div_ceil(num_splits);

            for s_idx in 0..num_splits {
                let start = s_idx * per_split;
                let end = ((s_idx + 1) * per_split).min(visible_keys.len());
                if start >= end {
                    continue;
                }
                let slice = &visible_keys[start..end];
                let mut scores = Vec::with_capacity(slice.len());
                let mut max_s = f64::NEG_INFINITY;
                for &k in slice {
                    let read_stale_ring =
                        matches!(fault, SwaFault::SkipRingOverwrite) && k == p;
                    let kr = if k < p || read_stale_ring {
                        &ring_k[(k % self.ring_rows) * self.kv_heads + g]
                    } else {
                        &step_k[k * self.kv_heads + g]
                    };
                    let mut dot = 0.0f64;
                    for d in 0..HEAD_DIM {
                        dot += f64::from(qh[d]) * f64::from(kr[d]);
                    }
                    let sc = dot * softmax_scale;
                    max_s = max_s.max(sc);
                    scores.push(sc);
                }
                let mut sum_exp = 0.0f64;
                let mut acc = [0.0f64; HEAD_DIM];
                for (&k, &sc) in slice.iter().zip(&scores) {
                    let w = (sc - max_s).exp();
                    sum_exp += w;
                    let read_stale_ring =
                        matches!(fault, SwaFault::SkipRingOverwrite) && k == p;
                    let vr = if k < p || read_stale_ring {
                        &ring_v[(k % self.ring_rows) * self.kv_heads + g]
                    } else {
                        &step_v[k * self.kv_heads + g]
                    };
                    for d in 0..HEAD_DIM {
                        acc[d] += w * f64::from(vr[d]);
                    }
                }
                for val in &mut acc {
                    *val /= sum_exp;
                }
                split_partials.push(acc);
                split_lses.push(max_s + sum_exp.ln());
            }

            // Exact log-sum-exp merge across splits (matching MimoRowSplitMerge).
            let global_lse_max = split_lses
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            let mut denom = 0.0f64;
            let mut merged = [0.0f64; HEAD_DIM];
            for (part, &lse) in split_partials.iter().zip(&split_lses) {
                let w = (lse - global_lse_max).exp();
                denom += w;
                for d in 0..HEAD_DIM {
                    merged[d] += w * part[d];
                }
            }
            for d in 0..HEAD_DIM {
                attn_out[h * HEAD_DIM + d] = bf16_round((merged[d] / denom) as f32);
            }
        }
        (q_out, attn_out)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SwaFault {
    None,
    Window(usize),
    QueryRopeShift(isize),
    GlobalRopeShift(isize),
    DropKey(usize),
    DropPage64(usize),
    CausalLeak,
    SkipRingOverwrite,
}

#[derive(Debug, Clone, Copy)]
pub struct SwaEdgeMetrics {
    pub q_rope_max_err: f64,
    pub edge_in_2047_err: f64,
    pub edge_out_2048_err: f64,
    pub edge_out_2049_err: f64,
    pub rope_exact_err: f64,
    pub ring_wrap_err: f64,
    pub split_kv_err: f64,
    pub causal_future_err: f64,
    pub uniform_page_max_err: f64,
    pub uniform_key_max_err: f64,
}

/// Validate `q_out` and `attn_out` at `query_pos` against the exact `window = 2048` oracle.
/// Fails closed on any window off-by-one (`2047` / `2049` / `2112`), RoPE off-by-one,
/// ring-wrap failure, split-KV boundary miss, causal leak, dropped 64-key page, or dropped key.
pub fn validate_swa_window_edge_output(
    label: &str,
    heads: usize,
    q_actual: &[f32],
    q_expected: &[f32],
    out_actual: &[f32],
    out_expected: &[f32],
) -> Result<SwaEdgeMetrics> {
    let n = heads * HEAD_DIM;
    ensure!(
        q_actual.len() == n && q_expected.len() == n && out_actual.len() == n && out_expected.len() == n,
        "{label}: SWA edge output length mismatch (expected {n})"
    );
    let mut m = SwaEdgeMetrics {
        q_rope_max_err: 0.0,
        edge_in_2047_err: 0.0,
        edge_out_2048_err: 0.0,
        edge_out_2049_err: 0.0,
        rope_exact_err: 0.0,
        ring_wrap_err: 0.0,
        split_kv_err: 0.0,
        causal_future_err: 0.0,
        uniform_page_max_err: 0.0,
        uniform_key_max_err: 0.0,
    };

    for (&a, &e) in q_actual.iter().zip(q_expected) {
        ensure!(a.is_finite(), "{label}: non-finite q_out value {a}");
        m.q_rope_max_err = m.q_rope_max_err.max((f64::from(a) - f64::from(e)).abs());
    }
    if m.q_rope_max_err > Q_ROPE_TOL {
        bail!(
            "{label}: SWA qk_norm_rope_swa q_out mismatch max_abs_err={:.6} > tol={Q_ROPE_TOL}",
            m.q_rope_max_err
        );
    }

    for h in 0..heads {
        let a = &out_actual[h * HEAD_DIM..(h + 1) * HEAD_DIM];
        let e = &out_expected[h * HEAD_DIM..(h + 1) * HEAD_DIM];
        for &v in a {
            ensure!(v.is_finite(), "{label}: non-finite attn_out in head {h}");
        }
        let err = |d: usize| (f64::from(a[d]) - f64::from(e[d])).abs();
        match h % GQA_GROUP {
            0 | 9 => {
                let d0 = err(0);
                m.edge_in_2047_err = m.edge_in_2047_err.max(d0);
                if d0 > SPIKE_TOL {
                    bail!(
                        "{label}: SWA window-edge inclusion (pos-2047, head {h}) FAILED: actual={:.6}, expected={:.6}, err={:.6} (window < 2048 or oldest key dropped)",
                        a[0], e[0], d0
                    );
                }
            }
            1 | 10 => {
                let d1 = err(1);
                m.edge_out_2048_err = m.edge_out_2048_err.max(d1);
                if d1 > SPIKE_TOL {
                    bail!(
                        "{label}: SWA window-edge exclusion (pos-2048, head {h}) FAILED: actual={:.6}, expected={:.6}, err={:.6} (window >= 2049 leaked excluded key)",
                        a[1], e[1], d1
                    );
                }
            }
            2 => {
                let d2 = err(2);
                m.edge_out_2049_err = m.edge_out_2049_err.max(d2);
                if d2 > SPIKE_TOL {
                    bail!(
                        "{label}: SWA window-edge exclusion (pos-2049, head {h}) FAILED: actual={:.6}, expected={:.6}, err={:.6} (window >= 2050 leaked excluded key)",
                        a[2], e[2], d2
                    );
                }
            }
            3 | 11 => {
                let dr = err(3).max(err(8));
                m.rope_exact_err = m.rope_exact_err.max(dr);
                if dr > SPIKE_TOL {
                    bail!(
                        "{label}: SWA RoPE alignment (head {h}) FAILED: target={:.6} (exp {:.6}), distractor={:.6} (exp {:.6}), err={:.6}",
                        a[3], e[3], a[8], e[8], dr
                    );
                }
            }
            4 | 12 => {
                let dw = err(4).max(err(9));
                m.ring_wrap_err = m.ring_wrap_err.max(dw);
                if dw > SPIKE_TOL {
                    bail!(
                        "{label}: SWA ring-wrap overwrite (head {h}) FAILED: current={:.6} (exp {:.6}), stale={:.6} (exp {:.6}), err={:.6}",
                        a[4], e[4], a[9], e[9], dw
                    );
                }
            }
            5 | 13 => {
                let ds = err(5);
                m.split_kv_err = m.split_kv_err.max(ds);
                if ds > SPIKE_TOL {
                    bail!(
                        "{label}: SWA split-KV boundary (pos-1024, head {h}) FAILED: actual={:.6}, expected={:.6}, err={:.6}",
                        a[5], e[5], ds
                    );
                }
            }
            6 => {
                let ds = err(6);
                m.split_kv_err = m.split_kv_err.max(ds);
                if ds > SPIKE_TOL {
                    bail!(
                        "{label}: SWA split-KV boundary (pos-1023, head {h}) FAILED: actual={:.6}, expected={:.6}, err={:.6}",
                        a[6], e[6], ds
                    );
                }
            }
            7 | 14 => {
                let dc = err(7);
                m.causal_future_err = m.causal_future_err.max(dc);
                if dc > SPIKE_TOL {
                    bail!(
                        "{label}: SWA causal future mask (pos+1, head {h}) FAILED: actual={:.6}, expected={:.6}, err={:.6}",
                        a[7], e[7], dc
                    );
                }
            }
            8 | 15 => {
                for pg in 0..32 {
                    let dp = err(16 + pg);
                    m.uniform_page_max_err = m.uniform_page_max_err.max(dp);
                    if dp > UNIFORM_PAGE_TOL {
                        bail!(
                            "{label}: SWA 64-key page {pg} coverage (head {h}) FAILED: actual={:.6}, expected={:.6}, err={:.6}",
                            a[16 + pg], e[16 + pg], dp
                        );
                    }
                }
                for rem in 0..SWA_PAGE_ROWS {
                    let dk = err(64 + rem);
                    m.uniform_key_max_err = m.uniform_key_max_err.max(dk);
                    if dk > UNIFORM_KEY_TOL {
                        bail!(
                            "{label}: SWA single-key residue {rem} coverage (head {h}) FAILED: actual={:.6}, expected={:.6}, err={:.6}",
                            a[64 + rem], e[64 + rem], dk
                        );
                    }
                }
            }
            _ => unreachable!(),
        }
    }
    Ok(m)
}

fn as_bytes<T>(slice: &[T]) -> &[u8] {
    // SAFETY: POD primitive slices with no uninitialized padding.
    unsafe { std::slice::from_raw_parts(slice.as_ptr().cast(), std::mem::size_of_val(slice)) }
}

fn bf16_bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|c| bf16_bits_to_f32(u16::from_ne_bytes([c[0], c[1]])))
        .collect()
}

/// Standalone GPU kernel verification exercising the real compiled SparkInfer
/// `qk_norm_rope_swa`, `swa_commit`, `attention_swa_prefill`, `attention_swa_decode`
/// (2-split `MimoRowSplitMerge`), and (when present) `*_live` decode twins directly on
/// zero-dilution synthetic sharp-K/V tensors across the `window = 2048` / `ring_rows`
/// boundary. Requires zero model weights.
pub(super) fn run_gpu_kernel_check(
    device: Device<'_>,
    attention: &AttentionPrograms<'_>,
    cfg: &Config,
    world: usize,
    kv: &KvLayout,
    formats: MuseKvFormats,
) -> Result<serde_json::Value> {
    let heads = cfg.num_attention_heads / world;
    let kv_heads = cfg.num_key_value_heads / world;
    let ring_rows = usize::try_from(kv.ring.rows)?;
    let rec_bytes = usize::try_from(kv.sliding_record_bytes)?;
    let probe = SwaEdgeProbe::build(heads, kv_heads, ring_rows)?;
    let (q_oracle, out_oracle) = probe.oracle_at_query_pos();

    let max_chunk = SWA_WINDOW;
    let stream = Stream::new(device)?;
    let alloc = |bytes: usize, label: &'static str| -> Result<Allocation<'_>> {
        Allocation::new(device, bytes.max(16), Tag::workspace(label))
    };

    let q_raw_buf = alloc(max_chunk * heads * HEAD_DIM * 2, "glimmer/swa-edge-qraw")?;
    let k_raw_buf = alloc(max_chunk * kv_heads * HEAD_DIM * 2, "glimmer/swa-edge-kraw")?;
    let v_buf = alloc(max_chunk * kv_heads * HEAD_DIM * 2, "glimmer/swa-edge-v")?;
    let q_out_buf = alloc(max_chunk * heads * HEAD_DIM * 2, "glimmer/swa-edge-qout")?;
    let attn_out_buf = alloc(max_chunk * heads * HEAD_DIM * 2, "glimmer/swa-edge-out")?;
    let kv_step_buf = alloc(max_chunk * rec_bytes, "glimmer/swa-edge-step")?;
    let ring_buf = alloc(ring_rows * rec_bytes, "glimmer/swa-edge-ring")?;
    let cos_buf = alloc(max_chunk * ROPE_HALF_DIM * 2, "glimmer/swa-edge-cos")?;
    let sin_buf = alloc(max_chunk * ROPE_HALF_DIM * 2, "glimmer/swa-edge-sin")?;
    let pos_buf = alloc(max_chunk * 8, "glimmer/swa-edge-pos")?;
    let ring_slot_buf = alloc(max_chunk * 8, "glimmer/swa-edge-rslot")?;
    let step_slot_buf = alloc(max_chunk * 8, "glimmer/swa-edge-sslot")?;
    let seq_first_buf = alloc(max_chunk * 4, "glimmer/swa-edge-first")?;
    let scratch_bytes = attention_scratch_bytes(heads, 4, SWA_DECODE_MAX_SPLITS)?.max(1024);
    let scratch_buf = alloc(scratch_bytes, "glimmer/swa-edge-scratch")?;
    let header_buf = alloc(16, "glimmer/swa-edge-hdr")?;

    let upload_chunk = |start: usize, len: usize| -> Result<()> {
        let (cos, sin) = probe.rope_cos_sin_for_range(start, len);
        let positions: Vec<i64> = (start..start + len).map(|p| p as i64).collect();
        let ring_slots: Vec<i64> = (start..start + len)
            .map(|p| (p % ring_rows) as i64)
            .collect();
        let step_slots: Vec<i64> = (0..len).map(|i| i as i64).collect();
        let seq_first = vec![0i32; len];
        let q_slice = &probe.q_raw[start * heads * HEAD_DIM..(start + len) * heads * HEAD_DIM];
        let k_slice = &probe.k_raw[start * kv_heads * HEAD_DIM..(start + len) * kv_heads * HEAD_DIM];
        let v_slice = &probe.v[start * kv_heads * HEAD_DIM..(start + len) * kv_heads * HEAD_DIM];
        device.run(|| {
            device.library.copy_h2d(q_raw_buf.buffer, as_bytes(q_slice))?;
            device.library.copy_h2d(k_raw_buf.buffer, as_bytes(k_slice))?;
            device.library.copy_h2d(v_buf.buffer, as_bytes(v_slice))?;
            device.library.copy_h2d(cos_buf.buffer, as_bytes(&cos))?;
            device.library.copy_h2d(sin_buf.buffer, as_bytes(&sin))?;
            device.library.copy_h2d(pos_buf.buffer, as_bytes(&positions))?;
            device.library.copy_h2d(ring_slot_buf.buffer, as_bytes(&ring_slots))?;
            device.library.copy_h2d(step_slot_buf.buffer, as_bytes(&step_slots))?;
            device.library.copy_h2d(seq_first_buf.buffer, as_bytes(&seq_first))?;
            Ok(())
        })
    };

    let qk_bufs = [
        q_raw_buf.buffer,
        k_raw_buf.buffer,
        v_buf.buffer,
        step_slot_buf.buffer,
        cos_buf.buffer,
        sin_buf.buffer,
        step_slot_buf.buffer,
        q_out_buf.buffer,
        kv_step_buf.buffer,
    ];
    let swa_bufs = [
        q_out_buf.buffer,
        kv_step_buf.buffer,
        ring_buf.buffer,
        pos_buf.buffer,
        ring_slot_buf.buffer,
        seq_first_buf.buffer,
        attn_out_buf.buffer,
        scratch_buf.buffer,
    ];
    let commit_bufs = [
        kv_step_buf.buffer,
        ring_buf.buffer,
        ring_slot_buf.buffer,
        seq_first_buf.buffer,
    ];

    let read_row_f32 = |buf: Buffer, row: usize| -> Result<Vec<f32>> {
        let row_bytes = heads * HEAD_DIM * 2;
        let view = Buffer {
            ptr: buf.ptr.wrapping_byte_add(row * row_bytes),
            bytes: row_bytes,
            ..buf
        };
        let mut raw = vec![0u8; row_bytes];
        device.run(|| device.library.copy_d2h_quiescent(&mut raw, view))?;
        Ok(bf16_bytes_to_f32(&raw))
    };

    // Pass 1: Prefill (`attention_swa_prefill`, single-split, multi-token wrap chunk + causal p+1).
    device.run(|| unsafe {
        device
            .library
            .cuda_zero_bytes_async(ring_buf.buffer, ring_buf.buffer.bytes, stream.raw)?;
        device.library.cuda_stream_synchronize(stream.raw)
    })?;
    upload_chunk(0, SWA_WINDOW)?;
    device.run(|| unsafe {
        attention.launch_qk_norm_rope_swa(&qk_bufs, SWA_WINDOW as i32, None, stream.raw)?;
        attention.launch_swa_commit(&commit_bufs, SWA_WINDOW as i32, None, stream.raw)?;
        device.library.cuda_stream_synchronize(stream.raw)
    })?;
    let tail_len = probe.total_tokens - SWA_WINDOW;
    upload_chunk(SWA_WINDOW, tail_len)?;
    device.run(|| unsafe {
        attention.launch_qk_norm_rope_swa(&qk_bufs, tail_len as i32, None, stream.raw)?;
        attention.launch_attention_swa_prefill(&swa_bufs, tail_len as i32, stream.raw)?;
        attention.launch_swa_commit(&commit_bufs, tail_len as i32, None, stream.raw)?;
        device.library.cuda_stream_synchronize(stream.raw)
    })?;
    let prefill_row = probe.query_pos - SWA_WINDOW;
    let q_pre = read_row_f32(q_out_buf.buffer, prefill_row)?;
    let out_pre = read_row_f32(attn_out_buf.buffer, prefill_row)?;
    let m_pre = validate_swa_window_edge_output(
        &format!("attention_swa_prefill(kv={},ring={ring_rows},tp{world})", formats.sliding.label()),
        heads,
        &q_pre,
        &q_oracle,
        &out_pre,
        &out_oracle,
    )?;

    // Pass 2: Exact 2-split Decode (`attention_swa_decode`, split_chunk=1024, MimoRowSplitMerge).
    device.run(|| unsafe {
        device
            .library
            .cuda_zero_bytes_async(ring_buf.buffer, ring_buf.buffer.bytes, stream.raw)?;
        device.library.cuda_stream_synchronize(stream.raw)
    })?;
    upload_chunk(0, SWA_WINDOW)?;
    device.run(|| unsafe {
        attention.launch_qk_norm_rope_swa(&qk_bufs, SWA_WINDOW as i32, None, stream.raw)?;
        attention.launch_swa_commit(&commit_bufs, SWA_WINDOW as i32, None, stream.raw)?;
        device.library.cuda_stream_synchronize(stream.raw)
    })?;
    let mid_len = probe.query_pos - SWA_WINDOW;
    upload_chunk(SWA_WINDOW, mid_len)?;
    device.run(|| unsafe {
        attention.launch_qk_norm_rope_swa(&qk_bufs, mid_len as i32, None, stream.raw)?;
        attention.launch_swa_commit(&commit_bufs, mid_len as i32, None, stream.raw)?;
        device.library.cuda_stream_synchronize(stream.raw)
    })?;
    upload_chunk(probe.query_pos, 1)?;
    device.run(|| unsafe {
        attention.launch_qk_norm_rope_swa(&qk_bufs, 1, None, stream.raw)?;
        attention.launch_attention_swa_decode(&swa_bufs, 1, None, stream.raw)?;
        attention.launch_swa_commit(&commit_bufs, 1, None, stream.raw)?;
        device.library.cuda_stream_synchronize(stream.raw)
    })?;
    let q_dec = read_row_f32(q_out_buf.buffer, 0)?;
    let out_dec = read_row_f32(attn_out_buf.buffer, 0)?;
    let m_dec = validate_swa_window_edge_output(
        &format!("attention_swa_decode(kv={},ring={ring_rows},tp{world})", formats.sliding.label()),
        heads,
        &q_dec,
        &q_oracle,
        &out_dec,
        &out_oracle,
    )?;

    // Pass 3: Optional `*_live` 2-split Decode twin (`live=1, bucket=4`) when twins are shipped.
    let mut live_checked = false;
    if attention.missing_live().is_empty() {
        device.run(|| unsafe {
            device
                .library
                .cuda_zero_bytes_async(ring_buf.buffer, ring_buf.buffer.bytes, stream.raw)?;
            device.library.cuda_stream_synchronize(stream.raw)
        })?;
        upload_chunk(0, SWA_WINDOW)?;
        device.run(|| unsafe {
            attention.launch_qk_norm_rope_swa(&qk_bufs, SWA_WINDOW as i32, None, stream.raw)?;
            attention.launch_swa_commit(&commit_bufs, SWA_WINDOW as i32, None, stream.raw)?;
            device.library.cuda_stream_synchronize(stream.raw)
        })?;
        upload_chunk(SWA_WINDOW, mid_len)?;
        device.run(|| unsafe {
            attention.launch_qk_norm_rope_swa(&qk_bufs, mid_len as i32, None, stream.raw)?;
            attention.launch_swa_commit(&commit_bufs, mid_len as i32, None, stream.raw)?;
            device.library.cuda_stream_synchronize(stream.raw)
        })?;
        // Bucket 4 with 1 live row and 3 padded rows (-1 positions / slots).
        let (cos1, sin1) = probe.rope_cos_sin_for_range(probe.query_pos, 1);
        let mut cos4 = vec![0u16; 4 * ROPE_HALF_DIM];
        let mut sin4 = vec![0u16; 4 * ROPE_HALF_DIM];
        cos4[..ROPE_HALF_DIM].copy_from_slice(&cos1);
        sin4[..ROPE_HALF_DIM].copy_from_slice(&sin1);
        let pos4 = [probe.query_pos as i64, -1, -1, -1];
        let rslot4 = [(probe.query_pos % ring_rows) as i64, -1, -1, -1];
        let sslot4 = [0i64, -1, -1, -1];
        let first4 = [0i32; 4];
        let mut q4 = vec![0u16; 4 * heads * HEAD_DIM];
        let mut k4 = vec![0u16; 4 * kv_heads * HEAD_DIM];
        let mut v4 = vec![0u16; 4 * kv_heads * HEAD_DIM];
        let qp = probe.query_pos;
        q4[..heads * HEAD_DIM].copy_from_slice(&probe.q_raw[qp * heads * HEAD_DIM..(qp + 1) * heads * HEAD_DIM]);
        k4[..kv_heads * HEAD_DIM].copy_from_slice(&probe.k_raw[qp * kv_heads * HEAD_DIM..(qp + 1) * kv_heads * HEAD_DIM]);
        v4[..kv_heads * HEAD_DIM].copy_from_slice(&probe.v[qp * kv_heads * HEAD_DIM..(qp + 1) * kv_heads * HEAD_DIM]);
        let hdr = DecodeStepHeader::new(1, 4, false)?;
        let hdr_ref = DecodeStepHeaderDeviceRef::from_buffer(header_buf.buffer)?;
        let live_ptr = Some(hdr_ref.live_rows_ptr().cast_mut().cast());
        device.run(|| {
            device.library.copy_h2d(q_raw_buf.buffer, as_bytes(&q4))?;
            device.library.copy_h2d(k_raw_buf.buffer, as_bytes(&k4))?;
            device.library.copy_h2d(v_buf.buffer, as_bytes(&v4))?;
            device.library.copy_h2d(cos_buf.buffer, as_bytes(&cos4))?;
            device.library.copy_h2d(sin_buf.buffer, as_bytes(&sin4))?;
            device.library.copy_h2d(pos_buf.buffer, as_bytes(&pos4))?;
            device.library.copy_h2d(ring_slot_buf.buffer, as_bytes(&rslot4))?;
            device.library.copy_h2d(step_slot_buf.buffer, as_bytes(&sslot4))?;
            device.library.copy_h2d(seq_first_buf.buffer, as_bytes(&first4))?;
            device.library.copy_h2d(header_buf.buffer, hdr.as_bytes())?;
            unsafe {
                attention.launch_qk_norm_rope_swa(&qk_bufs, 4, live_ptr, stream.raw)?;
                attention.launch_attention_swa_decode(&swa_bufs, 4, live_ptr, stream.raw)?;
                attention.launch_swa_commit(&commit_bufs, 4, live_ptr, stream.raw)?;
                device.library.cuda_stream_synchronize(stream.raw)
            }
        })?;
        let q_live = read_row_f32(q_out_buf.buffer, 0)?;
        let out_live = read_row_f32(attn_out_buf.buffer, 0)?;
        let _ = validate_swa_window_edge_output(
            &format!("attention_swa_decode_live(kv={},ring={ring_rows},tp{world})", formats.sliding.label()),
            heads,
            &q_live,
            &q_oracle,
            &out_live,
            &out_oracle,
        )?;
        live_checked = true;
    }

    println!(
        "muse-glimmer-golden --check-swa-window-edge PASS (tp{world}, kv={}, window={SWA_WINDOW}, ring={ring_rows}, query_pos={}, live_checked={live_checked}): prefill(in2047={:.2e} out2048={:.2e} rope={:.2e} page={:.2e} key={:.2e}) decode(in2047={:.2e} out2048={:.2e} rope={:.2e} split={:.2e} page={:.2e} key={:.2e})",
        formats.sliding.label(),
        probe.query_pos,
        m_pre.edge_in_2047_err,
        m_pre.edge_out_2048_err,
        m_pre.rope_exact_err,
        m_pre.uniform_page_max_err,
        m_pre.uniform_key_max_err,
        m_dec.edge_in_2047_err,
        m_dec.edge_out_2048_err,
        m_dec.rope_exact_err,
        m_dec.split_kv_err,
        m_dec.uniform_page_max_err,
        m_dec.uniform_key_max_err,
    );

    Ok(serde_json::json!({
        "window": SWA_WINDOW,
        "ring_rows": ring_rows,
        "query_pos": probe.query_pos,
        "swa_kv_cache": formats.sliding.label(),
        "world": world,
        "live_checked": live_checked,
        "prefill": {
            "q_rope_max_err": m_pre.q_rope_max_err,
            "edge_in_2047_err": m_pre.edge_in_2047_err,
            "edge_out_2048_err": m_pre.edge_out_2048_err,
            "edge_out_2049_err": m_pre.edge_out_2049_err,
            "rope_exact_err": m_pre.rope_exact_err,
            "ring_wrap_err": m_pre.ring_wrap_err,
            "causal_future_err": m_pre.causal_future_err,
            "uniform_page_max_err": m_pre.uniform_page_max_err,
            "uniform_key_max_err": m_pre.uniform_key_max_err,
        },
        "decode": {
            "q_rope_max_err": m_dec.q_rope_max_err,
            "edge_in_2047_err": m_dec.edge_in_2047_err,
            "edge_out_2048_err": m_dec.edge_out_2048_err,
            "edge_out_2049_err": m_dec.edge_out_2049_err,
            "rope_exact_err": m_dec.rope_exact_err,
            "ring_wrap_err": m_dec.ring_wrap_err,
            "split_kv_err": m_dec.split_kv_err,
            "uniform_page_max_err": m_dec.uniform_page_max_err,
            "uniform_key_max_err": m_dec.uniform_key_max_err,
        },
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn swa_2048_window_edge_passes_exact_prefill_and_split_decode_for_tp1_tp2_and_both_rings() -> Result<()> {
        for (heads, kv_heads) in [(32usize, 2usize), (16, 1)] {
            for ring_rows in [2112usize, 2176] {
                let probe = SwaEdgeProbe::build(heads, kv_heads, ring_rows)?;
                let (q_ref, out_ref) = probe.oracle_at_query_pos();
                assert_eq!(swa_visible_range(probe.query_pos, SWA_WINDOW), (probe.query_pos - 2047, probe.query_pos));
                for (route, max_splits) in [("prefill", 1usize), ("decode_2split", SWA_DECODE_MAX_SPLITS)] {
                    let (q_act, out_act) = probe.simulate_cpu(SwaFault::None, max_splits);
                    let m = validate_swa_window_edge_output(
                        &format!("{route}(h={heads},ring={ring_rows})"),
                        heads,
                        &q_act,
                        &q_ref,
                        &out_act,
                        &out_ref,
                    )?;
                    assert!(m.q_rope_max_err < Q_ROPE_TOL, "{m:?}");
                    assert!(m.edge_in_2047_err < 1e-4, "{m:?}");
                    assert!(m.edge_out_2048_err < 1e-4, "{m:?}");
                    assert!(m.edge_out_2049_err < 1e-4, "{m:?}");
                    assert!(m.rope_exact_err < 1e-4, "{m:?}");
                    assert!(m.ring_wrap_err < 1e-4, "{m:?}");
                    assert!(m.split_kv_err < 1e-4, "{m:?}");
                    assert!(m.causal_future_err < 1e-4, "{m:?}");
                    assert_eq!(m.uniform_page_max_err, 0.0, "exact 1/32 = 0.03125 per 64-key page");
                    assert_eq!(m.uniform_key_max_err, 0.0, "exact 1/64 = 0.015625 per residue");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn swa_2048_window_edge_fails_decisively_at_2047_2049_2112_rope_and_dropped_keys_or_pages() -> Result<()> {
        let probe = SwaEdgeProbe::build(32, 2, 2112)?;
        let (q_ref, out_ref) = probe.oracle_at_query_pos();
        let p = probe.query_pos;

        // 1. Window 2047 (off by -1): misses oldest included key `p - 2047` with err = 1.0!
        for splits in [1, SWA_DECODE_MAX_SPLITS] {
            let (q, o) = probe.simulate_cpu(SwaFault::Window(2047), splits);
            let err = validate_swa_window_edge_output("w2047", 32, &q, &q_ref, &o, &out_ref)
                .unwrap_err()
                .to_string();
            assert!(
                err.contains("window-edge inclusion (pos-2047") && err.contains("err=1.000000"),
                "w2047 splits={splits}: {err}"
            );
        }

        // 2. Window 2049 (off by +1): leaks first excluded key `p - 2048` with err = 1.0!
        for splits in [1, SWA_DECODE_MAX_SPLITS] {
            let (q, o) = probe.simulate_cpu(SwaFault::Window(2049), splits);
            let err = validate_swa_window_edge_output("w2049", 32, &q, &q_ref, &o, &out_ref)
                .unwrap_err()
                .to_string();
            assert!(
                err.contains("window-edge exclusion (pos-2048") && err.contains("err=1.000000"),
                "w2049 splits={splits}: {err}"
            );
        }

        // 3. Window 2112 (full ring without window mask): leaks `p - 2048` with err = 1.0!
        let (q, o) = probe.simulate_cpu(SwaFault::Window(2112), SWA_DECODE_MAX_SPLITS);
        let err = validate_swa_window_edge_output("w2112", 32, &q, &q_ref, &o, &out_ref)
            .unwrap_err()
            .to_string();
        assert!(err.contains("window-edge exclusion (pos-2048") && err.contains("err=1.000000"), "{err}");

        // 4. RoPE off-by-one: both +1 and -1 relative Q shifts flip attention onto distractor
        //    (err = 1.0), AND global Q+K shift fails `q_out` RoPE check (err > 4.0).
        for shift in [1isize, -1] {
            let (q, o) = probe.simulate_cpu(SwaFault::QueryRopeShift(shift), SWA_DECODE_MAX_SPLITS);
            // Fails `q_out` check first:
            let q_err = validate_swa_window_edge_output("q_rope", 32, &q, &q_ref, &o, &out_ref)
                .unwrap_err()
                .to_string();
            assert!(q_err.contains("q_out mismatch"), "shift={shift}: {q_err}");
            // Even passing exact `q_ref` for `q_out` check, the attention output ITSELF fails RoPE alignment!
            let attn_err =
                validate_swa_window_edge_output("attn_rope", 32, &q_ref, &q_ref, &o, &out_ref)
                    .unwrap_err()
                    .to_string();
            assert!(
                attn_err.contains("RoPE alignment") && attn_err.contains("err=1.000000"),
                "shift={shift}: {attn_err}"
            );

            let (qg, og) = probe.simulate_cpu(SwaFault::GlobalRopeShift(shift), 1);
            let g_err = validate_swa_window_edge_output("global_rope", 32, &qg, &q_ref, &og, &out_ref)
                .unwrap_err()
                .to_string();
            assert!(g_err.contains("q_out mismatch"), "global shift={shift}: {g_err}");
        }

        // 5. Dropping ANY single key (edge, interior arbitrary key, split boundary, wrap key, current).
        for dead_key in [p - 2047, p - 1500, p - 1024, p - 500, 2112, p] {
            let (q, o) = probe.simulate_cpu(SwaFault::DropKey(dead_key), SWA_DECODE_MAX_SPLITS);
            let err = validate_swa_window_edge_output("drop_key", 32, &q, &q_ref, &o, &out_ref)
                .unwrap_err()
                .to_string();
            assert!(
                err.contains("FAILED"),
                "dropped key {dead_key} must fail: {err}"
            );
        }

        // 6. Dropping EVERY 64-key page across the entire 2048-key window fails with delta = 0.03125!
        let (lo, _) = swa_visible_range(p, SWA_WINDOW);
        for pg_idx in 0..32 {
            let page_start = lo + pg_idx * SWA_PAGE_ROWS;
            let (q, o) = probe.simulate_cpu(SwaFault::DropPage64(page_start), SWA_DECODE_MAX_SPLITS);
            let err = validate_swa_window_edge_output("drop_page", 32, &q, &q_ref, &o, &out_ref)
                .unwrap_err()
                .to_string();
            assert!(
                err.contains("FAILED"),
                "dropped 64-key page {pg_idx} (start={page_start}) must fail: {err}"
            );
        }

        // 7. Causal future leak (`p + 1`) and stale ring wrap (`p % ring_rows`) fail with err = 1.0!
        let (q, o) = probe.simulate_cpu(SwaFault::CausalLeak, 1);
        let c_err = validate_swa_window_edge_output("causal", 32, &q, &q_ref, &o, &out_ref)
            .unwrap_err()
            .to_string();
        assert!(c_err.contains("causal future mask") && c_err.contains("err=1.000000"), "{c_err}");

        let (q, o) = probe.simulate_cpu(SwaFault::SkipRingOverwrite, SWA_DECODE_MAX_SPLITS);
        let w_err = validate_swa_window_edge_output("wrap", 32, &q, &q_ref, &o, &out_ref)
            .unwrap_err()
            .to_string();
        assert!(w_err.contains("ring-wrap overwrite") && w_err.contains("err=1.000000"), "{w_err}");

        Ok(())
    }

    #[test]
    fn pinned_sparkinfer_swa_window_and_mask_match_2048_contract() {
        // Guard against drift between Rust's `SWA_WINDOW = 2048` and the pinned SparkInfer
        // `MimoGqaAttention` mask (`kp <= p - window`, `lo = p_first - (window - 1)`) and
        // `export_b12x_muse_glimmer_aot.py` (`WINDOW = 2048`).
        let exporter = include_str!("../../../../../../python/tools/aot/export_b12x_muse_glimmer_aot.py");
        assert!(exporter.contains(&format!("WINDOW = {SWA_WINDOW}")));
        let mimo = include_str!("../../../../../../third_party/sparkinfer/b12x/integration/cuteafd/_mimo_kernels.py");
        assert!(mimo.contains("masked = masked | (kp <= p - Int64(self.window))"));
        assert!(mimo.contains("p_first - Int64(self.window - 1)"));
    }
}
