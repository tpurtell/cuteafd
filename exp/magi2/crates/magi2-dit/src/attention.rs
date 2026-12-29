//! Bidirectional GQA (`64Q / 8KV`, `head_dim = 128`) with per-head FP32 QK-norm, partial
//! `96/128` 4-axis RoPE, online vs post-LSE attention `sinks`, FP32 `linear_g` output gate,
//! `linear_proj`, and an extensible `BidirectionalAttentionExecutor` trait so Chunk 2 can plug in
//! `b12x` SM120 sink-FA, Ulysses SP2, or optional Spark KV-group/query-row split cleanly!
//!
//! Contracts derived from `SandAI-org/MAGI-2` `inference/model/magi2.py:104-169`
//! (see `exp/magi2/NOTICE`).

use crate::grouped::{GroupedLinearBf16, GroupedLinearF32, GroupedRmsNorm};
use crate::sequence::{apply_partial_rope_bf16, ForwardContext};
use crate::DitError;
use magi2_core::oracle_math::{apply_attn_sink_rescale_f32, bf16_to_f32, f32_to_bf16_rne};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SinkMode {
    /// Online fused sink logit in softmax denominator (matches `b12x` `Softmax.finalize(sink_val=...)`).
    OnlineFused,
    /// Standard FlashAttention output + natural LSE followed by `bf16(O * sigmoid(LSE_natural - sink))`.
    PostLseRescale,
}

#[derive(Debug, Clone, Copy)]
pub struct AttentionCall<'a> {
    /// Sequence-ordered Q `[total_rows, num_heads_q, head_dim]` BF16.
    pub q_seq_bf16: &'a [u16],
    /// Sequence-ordered K `[total_rows, num_heads_kv, head_dim]` BF16.
    pub k_seq_bf16: &'a [u16],
    /// Sequence-ordered V `[total_rows, num_heads_kv, head_dim]` BF16.
    pub v_seq_bf16: &'a [u16],
    /// Per-Q-head FP32 attention sinks `[num_heads_q]`.
    pub sinks_f32: &'a [f32],
    pub total_rows: usize,
    pub valid_rows: usize,
    pub num_heads_q: usize,
    pub num_heads_kv: usize,
    pub head_dim: usize,
}

/// Extensible bidirectional GQA+sinks backend trait (Design Review `#5519` #5):
/// supports single-GPU CPU oracle, `b12x` SM120 sink-FA, 2× RTX Ulysses SP2, and future
/// Spark KV-group / query-row attention partitioning without changing `AttentionLayer`.
pub trait BidirectionalAttentionExecutor: Send + Sync {
    /// Returns sequence-ordered BF16 attention output `[total_rows, num_heads_q, head_dim]`
    /// with exact zeros on padding rows `valid_rows..total_rows`.
    fn run_bidirectional_gqa(&self, call: &AttentionCall<'_>) -> Result<Vec<u16>, DitError>;
}

/// Exact CPU reference bidirectional GQA executor supporting both `OnlineFused` and `PostLseRescale`.
#[derive(Debug, Clone, Copy)]
pub struct ReferenceCpuAttentionExecutor {
    pub sink_mode: SinkMode,
}

impl Default for ReferenceCpuAttentionExecutor {
    fn default() -> Self {
        Self {
            sink_mode: SinkMode::OnlineFused,
        }
    }
}

impl BidirectionalAttentionExecutor for ReferenceCpuAttentionExecutor {
    fn run_bidirectional_gqa(&self, call: &AttentionCall<'_>) -> Result<Vec<u16>, DitError> {
        let rows = call.total_rows;
        let valid = call.valid_rows;
        let hq = call.num_heads_q;
        let hkv = call.num_heads_kv;
        let d = call.head_dim;
        if call.q_seq_bf16.len() != rows * hq * d
            || call.k_seq_bf16.len() != rows * hkv * d
            || call.v_seq_bf16.len() != rows * hkv * d
            || call.sinks_f32.len() != hq
            || valid > rows
            || hkv == 0
            || hq % hkv != 0
        {
            return Err(DitError::ShapeMismatch(
                "ReferenceCpuAttentionExecutor invalid call geometry".into(),
            ));
        }

        let group_size = hq / hkv;
        let scale = (d as f32).sqrt().recip();
        let mut out = vec![0u16; rows * hq * d];
        let mut scores = vec![0.0f32; valid];
        let mut acc = vec![0.0f32; d];

        for q_row in 0..valid {
            for h in 0..hq {
                let kv_h = h / group_size;
                let q_base = (q_row * hq + h) * d;
                let mut max_s = f32::NEG_INFINITY;
                for k_row in 0..valid {
                    let k_base = (k_row * hkv + kv_h) * d;
                    let mut dot = 0.0f32;
                    for i in 0..d {
                        dot += bf16_to_f32(call.q_seq_bf16[q_base + i])
                            * bf16_to_f32(call.k_seq_bf16[k_base + i]);
                    }
                    let s = dot * scale;
                    scores[k_row] = s;
                    max_s = max_s.max(s);
                }
                let sink = call.sinks_f32[h];
                acc.fill(0.0);

                match self.sink_mode {
                    SinkMode::OnlineFused => {
                        let m = max_s.max(sink);
                        let mut denom = (sink - m).exp();
                        for k_row in 0..valid {
                            let w = (scores[k_row] - m).exp();
                            denom += w;
                            let v_base = (k_row * hkv + kv_h) * d;
                            for i in 0..d {
                                acc[i] += w * bf16_to_f32(call.v_seq_bf16[v_base + i]);
                            }
                        }
                        let inv_d = denom.recip();
                        let out_base = (q_row * hq + h) * d;
                        for i in 0..d {
                            out[out_base + i] = f32_to_bf16_rne(acc[i] * inv_d);
                        }
                    }
                    SinkMode::PostLseRescale => {
                        let mut denom = 0.0f32;
                        for k_row in 0..valid {
                            let w = (scores[k_row] - max_s).exp();
                            denom += w;
                            let v_base = (k_row * hkv + kv_h) * d;
                            for i in 0..d {
                                acc[i] += w * bf16_to_f32(call.v_seq_bf16[v_base + i]);
                            }
                        }
                        let lse_natural = max_s + denom.ln();
                        let inv_d = denom.recip();
                        let out_base = (q_row * hq + h) * d;
                        for i in 0..d {
                            // Standard FlashAttention BF16 output followed by FP32 sink rescale
                            let o_bf16 = bf16_to_f32(f32_to_bf16_rne(acc[i] * inv_d));
                            out[out_base + i] =
                                f32_to_bf16_rne(apply_attn_sink_rescale_f32(o_bf16, lse_natural, sink));
                        }
                    }
                }
            }
        }
        // Padding rows `valid..rows` stay exact 0u16!
        Ok(out)
    }
}

/// 2-rank Ulysses SP2 attention executor verifying exact GQA-group head split (`hq/2` Q, `hkv/2` KV per rank)
/// across the full valid sequence with `seq <-> head` transpose.
#[derive(Debug, Clone, Copy)]
pub struct UlyssesSp2AttentionExecutor {
    pub sink_mode: SinkMode,
}

impl BidirectionalAttentionExecutor for UlyssesSp2AttentionExecutor {
    fn run_bidirectional_gqa(&self, call: &AttentionCall<'_>) -> Result<Vec<u16>, DitError> {
        if call.num_heads_q % 2 != 0 || call.num_heads_kv % 2 != 0 {
            return Err(DitError::InvalidArgument(
                "UlyssesSp2AttentionExecutor requires even Q and KV head counts".into(),
            ));
        }
        let hq_half = call.num_heads_q / 2;
        let hkv_half = call.num_heads_kv / 2;
        let d = call.head_dim;
        let rows = call.total_rows;
        let inner = ReferenceCpuAttentionExecutor {
            sink_mode: self.sink_mode,
        };
        let mut combined = vec![0u16; rows * call.num_heads_q * d];

        for rank in 0..2 {
            let mut q_sub = vec![0u16; rows * hq_half * d];
            let mut k_sub = vec![0u16; rows * hkv_half * d];
            let mut v_sub = vec![0u16; rows * hkv_half * d];
            for r in 0..rows {
                let q_src = (r * call.num_heads_q + rank * hq_half) * d;
                let q_dst = r * hq_half * d;
                q_sub[q_dst..q_dst + hq_half * d]
                    .copy_from_slice(&call.q_seq_bf16[q_src..q_src + hq_half * d]);

                let kv_src = (r * call.num_heads_kv + rank * hkv_half) * d;
                let kv_dst = r * hkv_half * d;
                k_sub[kv_dst..kv_dst + hkv_half * d]
                    .copy_from_slice(&call.k_seq_bf16[kv_src..kv_src + hkv_half * d]);
                v_sub[kv_dst..kv_dst + hkv_half * d]
                    .copy_from_slice(&call.v_seq_bf16[kv_src..kv_src + hkv_half * d]);
            }
            let sub_call = AttentionCall {
                q_seq_bf16: &q_sub,
                k_seq_bf16: &k_sub,
                v_seq_bf16: &v_sub,
                sinks_f32: &call.sinks_f32[rank * hq_half..(rank + 1) * hq_half],
                total_rows: rows,
                valid_rows: call.valid_rows,
                num_heads_q: hq_half,
                num_heads_kv: hkv_half,
                head_dim: d,
            };
            let sub_out = inner.run_bidirectional_gqa(&sub_call)?;
            for r in 0..rows {
                let dst = (r * call.num_heads_q + rank * hq_half) * d;
                let src = r * hq_half * d;
                combined[dst..dst + hq_half * d]
                    .copy_from_slice(&sub_out[src..src + hq_half * d]);
            }
        }
        Ok(combined)
    }
}

/// Complete MAGI-2 Attention block (`mm_layers` use `num_modalities=3`, `moe_layers` use `1`).
#[derive(Debug, Clone)]
pub struct AttentionLayer {
    pub num_heads_q: usize,
    pub num_heads_kv: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub pre_norm: GroupedRmsNorm,
    pub linear_g: GroupedLinearF32,
    pub linear_qkv: GroupedLinearBf16,
    pub q_norm: GroupedRmsNorm,
    pub k_norm: GroupedRmsNorm,
    pub sinks: Vec<f32>,
    pub linear_proj: GroupedLinearBf16,
}

impl AttentionLayer {
    /// Executes the full MAGI-2 attention block in exact upstream order:
    /// 1. `x = pre_norm(inp)` (BF16, modality order)
    /// 2. `g = linear_g(x.float())` (FP32, `[S, num_heads_q]`, modality order)
    /// 3. `q, k, v = linear_qkv(x).split([q_dim, kv_dim, kv_dim])` (BF16, modality order)
    /// 4. Per-head FP32 `q_norm` & `k_norm` (modality order), then `inv_perm` -> sequence order
    /// 5. Partial `rope_dim / head_dim` 4-axis RoPE -> BF16 (sequence order); `v` permuted to seq order
    /// 6. Bidirectional GQA with `sinks` (valid rows only; pad rows = 0)
    /// 7. Permute `out` back to modality order, multiply by FP32 `sigmoid(g)`, cast BF16, `linear_proj`!
    pub fn forward(
        &self,
        inp_mod_bf16: &[u16],
        rope_seq_f32: &[f32],
        ctx: &ForwardContext,
        attn_exec: &dyn BidirectionalAttentionExecutor,
    ) -> Result<Vec<u16>, DitError> {
        let rows = ctx.total_rows;
        let q_dim = self.num_heads_q * self.head_dim;
        let kv_dim = self.num_heads_kv * self.head_dim;
        let qkv_dim = q_dim + 2 * kv_dim;

        // 1. pre_norm
        let x = self.pre_norm.forward_bf16(inp_mod_bf16, ctx)?;

        // 2. FP32 output gate logits
        let g_mod_f32 = self.linear_g.forward_from_bf16(&x, ctx)?;

        // 3. QKV projection & split (modality order)
        let qkv = self.linear_qkv.forward(&x, ctx)?;
        let mut q_mod = vec![0u16; rows * q_dim];
        let mut k_mod = vec![0u16; rows * kv_dim];
        let mut v_seq = vec![0u16; rows * kv_dim];
        for mod_r in 0..rows {
            let src = &qkv[mod_r * qkv_dim..(mod_r + 1) * qkv_dim];
            q_mod[mod_r * q_dim..(mod_r + 1) * q_dim].copy_from_slice(&src[0..q_dim]);
            k_mod[mod_r * kv_dim..(mod_r + 1) * kv_dim]
                .copy_from_slice(&src[q_dim..q_dim + kv_dim]);
            let seq_r = ctx.perm[mod_r];
            v_seq[seq_r * kv_dim..(seq_r + 1) * kv_dim]
                .copy_from_slice(&src[q_dim + kv_dim..qkv_dim]);
        }

        // 4. Per-head FP32 QK-norm (modality order), then reorder to sequence order (`inv_perm`)
        let q_norm_mod = self.q_norm.forward_per_head_f32(&q_mod, self.num_heads_q, ctx)?;
        let k_norm_mod = self.k_norm.forward_per_head_f32(&k_mod, self.num_heads_kv, ctx)?;

        let mut q_norm_seq = vec![0.0f32; rows * q_dim];
        let mut k_norm_seq = vec![0.0f32; rows * kv_dim];
        for seq_r in 0..rows {
            let mod_r = ctx.inv_perm[seq_r];
            q_norm_seq[seq_r * q_dim..(seq_r + 1) * q_dim]
                .copy_from_slice(&q_norm_mod[mod_r * q_dim..(mod_r + 1) * q_dim]);
            k_norm_seq[seq_r * kv_dim..(seq_r + 1) * kv_dim]
                .copy_from_slice(&k_norm_mod[mod_r * kv_dim..(mod_r + 1) * kv_dim]);
        }

        // 5. Partial RoPE (only first `rope_dim` rotated, trailing dims untouched!) -> BF16
        let q_seq_bf16 = apply_partial_rope_bf16(
            &q_norm_seq,
            rope_seq_f32,
            rows,
            self.num_heads_q,
            self.head_dim,
            self.rope_dim,
        )?;
        let k_seq_bf16 = apply_partial_rope_bf16(
            &k_norm_seq,
            rope_seq_f32,
            rows,
            self.num_heads_kv,
            self.head_dim,
            self.rope_dim,
        )?;

        // 6. Bidirectional GQA with sinks
        let attn_seq_bf16 = attn_exec.run_bidirectional_gqa(&AttentionCall {
            q_seq_bf16: &q_seq_bf16,
            k_seq_bf16: &k_seq_bf16,
            v_seq_bf16: &v_seq,
            sinks_f32: &self.sinks,
            total_rows: rows,
            valid_rows: ctx.valid_rows,
            num_heads_q: self.num_heads_q,
            num_heads_kv: self.num_heads_kv,
            head_dim: self.head_dim,
        })?;

        // 7. Reorder back to modality order (`perm`), apply FP32 sigmoid output gate, `linear_proj`
        let mut gated_mod_bf16 = vec![0u16; rows * q_dim];
        for mod_r in 0..rows {
            let seq_r = ctx.perm[mod_r];
            for h in 0..self.num_heads_q {
                let g_sig = 1.0 / (1.0 + (-g_mod_f32[mod_r * self.num_heads_q + h]).exp());
                let src_base = (seq_r * self.num_heads_q + h) * self.head_dim;
                let dst_base = (mod_r * self.num_heads_q + h) * self.head_dim;
                for d in 0..self.head_dim {
                    let v = bf16_to_f32(attn_seq_bf16[src_base + d]) * g_sig;
                    gated_mod_bf16[dst_base + d] = f32_to_bf16_rne(v);
                }
            }
        }
        self.linear_proj.forward(&gated_mod_bf16, ctx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn online_fused_sink_matches_post_lse_oracle_and_ulysses_sp2_is_bitwise_exact() {
        let rows = 6usize;
        let valid = 5usize; // row 5 is padding -> must be excluded from K/V and output 0!
        let hq = 8usize;
        let hkv = 2usize;
        let d = 16usize;

        let q: Vec<u16> = (0..(rows * hq * d))
            .map(|i| f32_to_bf16_rne(((i as f32) * 0.13).sin() * 0.8))
            .collect();
        let k: Vec<u16> = (0..(rows * hkv * d))
            .map(|i| f32_to_bf16_rne(((i as f32) * 0.17).cos() * 0.8))
            .collect();
        let v: Vec<u16> = (0..(rows * hkv * d))
            .map(|i| f32_to_bf16_rne(((i as f32) * 0.21).sin() * 0.8))
            .collect();
        let sinks: Vec<f32> = (0..hq).map(|h| (h as f32) * 0.4 - 1.0).collect();

        let call = AttentionCall {
            q_seq_bf16: &q,
            k_seq_bf16: &k,
            v_seq_bf16: &v,
            sinks_f32: &sinks,
            total_rows: rows,
            valid_rows: valid,
            num_heads_q: hq,
            num_heads_kv: hkv,
            head_dim: d,
        };

        let online = ReferenceCpuAttentionExecutor {
            sink_mode: SinkMode::OnlineFused,
        }
        .run_bidirectional_gqa(&call)
        .unwrap();
        let post_lse = ReferenceCpuAttentionExecutor {
            sink_mode: SinkMode::PostLseRescale,
        }
        .run_bidirectional_gqa(&call)
        .unwrap();
        let sp2 = UlyssesSp2AttentionExecutor {
            sink_mode: SinkMode::OnlineFused,
        }
        .run_bidirectional_gqa(&call)
        .unwrap();

        // SP2 must be bitwise identical to single-rank online!
        assert_eq!(online, sp2);

        // Padding row must be exact zeros!
        assert!(online[valid * hq * d..].iter().all(|&b| b == 0));

        // Online fused sink vs post-LSE rescale agree within BF16 rounding tolerance!
        let mut max_diff = 0.0f32;
        for (&a, &b) in online.iter().zip(&post_lse) {
            max_diff = max_diff.max((bf16_to_f32(a) - bf16_to_f32(b)).abs());
        }
        assert!(max_diff <= 1e-2, "online vs post-LSE max_diff={max_diff}");
    }
}
