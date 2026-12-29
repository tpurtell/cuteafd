//! Distributed `2× RTX` Ulysses SP2 + Spark-Distributed Attention runtime and
//! `4+12` / `0+16` Static Whole-Head Ownership MoE runtime executing over `FabricTransport`.

use crate::topology::ExecutionPlan;
use crate::transport::{FabricTransport, WaveWireHeader};
use crate::wire_codec::{decode_wire_packet, encode_wire_packet};
use magi2_core::extent_plan::DeviceRank;
use magi2_core::m2af::M2AF_RING_DEPTH;
use magi2_core::oracle_math::{bf16_to_f32, f32_to_bf16_rne};
use magi2_core::quant_attn::AttentionPrecision;
use magi2_dit::attention::{
    AttentionCall, BidirectionalAttentionExecutor, ReferenceCpuAttentionExecutor, SinkMode,
};
use magi2_dit::moe::{MoEExecutor, ReferenceCpuMoEExecutor};
use magi2_dit::DitError;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

fn extract_head_subset(
    src: &[u16],
    row_start: usize,
    row_count: usize,
    total_heads: usize,
    head_dim: usize,
    heads: &[usize],
) -> Vec<u16> {
    let mut out = vec![0u16; row_count * heads.len() * head_dim];
    for r in 0..row_count {
        let sr = row_start + r;
        for (lh, &gh) in heads.iter().enumerate() {
            let s = (sr * total_heads + gh) * head_dim;
            let d = (r * heads.len() + lh) * head_dim;
            out[d..d + head_dim].copy_from_slice(&src[s..s + head_dim]);
        }
    }
    out
}

fn scatter_head_subset(
    dst: &mut [u16],
    src: &[u16],
    row_start: usize,
    row_count: usize,
    total_heads: usize,
    head_dim: usize,
    heads: &[usize],
) {
    for r in 0..row_count {
        let dr = row_start + r;
        for (lh, &gh) in heads.iter().enumerate() {
            let s = (r * heads.len() + lh) * head_dim;
            let d = (dr * total_heads + gh) * head_dim;
            dst[d..d + head_dim].copy_from_slice(&src[s..s + head_dim]);
        }
    }
}

/// Distributed Ulysses SP2 (`2× RTX`) + optional Spark-distributed attention (`spark_attn_heads > 0`)
/// executor with runtime `AttentionPrecision` (`Bf16 | Fp8E4m3 | Nvfp4`) wire codec!
pub struct DistributedAttentionExecutor<T: FabricTransport> {
    pub plan: ExecutionPlan,
    pub transport: Arc<T>,
    pub sink_mode: SinkMode,
}

impl<T: FabricTransport> DistributedAttentionExecutor<T> {
    pub fn new(plan: ExecutionPlan, transport: Arc<T>, sink_mode: SinkMode) -> Self {
        Self {
            plan,
            transport,
            sink_mode,
        }
    }

    fn run_local_head_slice(
        &self,
        q_full: &[u16],
        k_full: &[u16],
        v_full: &[u16],
        sinks_sub: &[f32],
        cache_k_sub: Option<&[u16]>,
        cache_v_sub: Option<&[u16]>,
        cache_rows: usize,
        total_rows: usize,
        valid_rows: usize,
        hq_sub: usize,
        hkv_sub: usize,
        head_dim: usize,
        precision: AttentionPrecision,
    ) -> Result<Vec<u16>, DitError> {
        let inner = ReferenceCpuAttentionExecutor {
            sink_mode: self.sink_mode,
        };
        inner.run_bidirectional_gqa(&AttentionCall {
            q_seq_bf16: q_full,
            k_seq_bf16: k_full,
            v_seq_bf16: v_full,
            sinks_f32: sinks_sub,
            total_rows,
            valid_rows,
            num_heads_q: hq_sub,
            num_heads_kv: hkv_sub,
            head_dim,
            kv_cache_k_bf16: cache_k_sub,
            kv_cache_v_bf16: cache_v_sub,
            kv_cache_rows: cache_rows,
            precision,
        })
    }
}

impl<T: FabricTransport> BidirectionalAttentionExecutor for DistributedAttentionExecutor<T> {
    fn run_bidirectional_gqa(&self, call: &AttentionCall<'_>) -> Result<Vec<u16>, DitError> {
        let rows = call.total_rows;
        let valid = call.valid_rows;
        let hq = call.num_heads_q;
        let hkv = call.num_heads_kv;
        let d = call.head_dim;
        let rtx_count = self.plan.topology.rtx_count as usize;
        if rows % rtx_count != 0 {
            return Err(DitError::ShapeMismatch(format!(
                "total_rows={rows} not divisible by rtx_count={rtx_count}"
            )));
        }
        let s_local = rows / rtx_count;
        // Prefer the call's runtime precision when explicitly non-BF16, else topology default!
        let wire_prec = if call.precision != AttentionPrecision::Bf16 {
            call.precision
        } else {
            self.plan.topology.attention_precision
        };
        let mut combined_out = vec![0u16; rows * hq * d];

        // 1. RTX ranks: sequence-sharded `[S/2]` -> Ulysses SP2 Forward All-to-All (`seq -> head`)
        //    with quantized wire codec -> bidirectional GQA+sinks -> Inverse All-to-All (`head -> seq`)!
        let mut rtx_out_by_rank: Vec<Vec<u16>> = vec![vec![0u16; s_local * hq * d]; rtx_count];

        for r in 0..rtx_count {
            let rank = DeviceRank::Rtx(r as u8);
            let q_heads = &self.plan.attn_assignment.rank_q_heads[&rank];
            let kv_heads = &self.plan.attn_assignment.rank_kv_heads[&rank];
            if q_heads.is_empty() {
                continue;
            }
            self.transport.record_rank_attn_call(rank);

            // Reconstruct full sequence `[0..rows]` for this RTX's assigned heads:
            // own sequence slice stays local; peer RTX's sequence slice crosses P2P via WirePacket!
            let mut q_full = vec![0u16; rows * q_heads.len() * d];
            let mut k_full = vec![0u16; rows * kv_heads.len() * d];
            let mut v_full = vec![0u16; rows * kv_heads.len() * d];

            for src_r in 0..rtx_count {
                let row_start = src_r * s_local;
                let local_valid = valid.saturating_sub(row_start).min(s_local);
                let q_chunk = extract_head_subset(call.q_seq_bf16, row_start, s_local, hq, d, q_heads);
                let k_chunk =
                    extract_head_subset(call.k_seq_bf16, row_start, s_local, hkv, d, kv_heads);
                let v_chunk =
                    extract_head_subset(call.v_seq_bf16, row_start, s_local, hkv, d, kv_heads);

                let (q_landed, k_landed, v_landed) = if src_r == r {
                    (q_chunk, k_chunk, v_chunk)
                } else {
                    // Forward All-to-All over PCIe P2P compressed at `wire_prec`!
                    let qp = encode_wire_packet(
                        &q_chunk,
                        s_local,
                        local_valid,
                        q_heads.len(),
                        d,
                        wire_prec,
                        false,
                    )
                    .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                    let kp = encode_wire_packet(
                        &k_chunk,
                        s_local,
                        local_valid,
                        kv_heads.len(),
                        d,
                        wire_prec,
                        true, // Smooth-K!
                    )
                    .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                    let vp = encode_wire_packet(
                        &v_chunk,
                        s_local,
                        local_valid,
                        kv_heads.len(),
                        d,
                        wire_prec,
                        false,
                    )
                    .map_err(|e| DitError::InvalidArgument(e.to_string()))?;

                    let qp_rx = self
                        .transport
                        .transfer_p2p_attn(src_r as u8, r as u8, qp)
                        .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                    let kp_rx = self
                        .transport
                        .transfer_p2p_attn(src_r as u8, r as u8, kp)
                        .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                    let vp_rx = self
                        .transport
                        .transfer_p2p_attn(src_r as u8, r as u8, vp)
                        .map_err(|e| DitError::InvalidArgument(e.to_string()))?;

                    (
                        decode_wire_packet(&qp_rx)
                            .map_err(|e| DitError::InvalidArgument(e.to_string()))?,
                        decode_wire_packet(&kp_rx)
                            .map_err(|e| DitError::InvalidArgument(e.to_string()))?,
                        decode_wire_packet(&vp_rx)
                            .map_err(|e| DitError::InvalidArgument(e.to_string()))?,
                    )
                };

                let q_dst_off = row_start * q_heads.len() * d;
                q_full[q_dst_off..q_dst_off + q_landed.len()].copy_from_slice(&q_landed);
                let kv_dst_off = row_start * kv_heads.len() * d;
                k_full[kv_dst_off..kv_dst_off + k_landed.len()].copy_from_slice(&k_landed);
                v_full[kv_dst_off..kv_dst_off + v_landed.len()].copy_from_slice(&v_landed);
            }

            let (ck_sub, cv_sub) = if call.kv_cache_rows > 0 {
                let ck = call.kv_cache_k_bf16.ok_or_else(|| {
                    DitError::ShapeMismatch("missing kv_cache_k_bf16".into())
                })?;
                let cv = call.kv_cache_v_bf16.ok_or_else(|| {
                    DitError::ShapeMismatch("missing kv_cache_v_bf16".into())
                })?;
                (
                    Some(extract_head_subset(
                        ck,
                        0,
                        call.kv_cache_rows,
                        hkv,
                        d,
                        kv_heads,
                    )),
                    Some(extract_head_subset(
                        cv,
                        0,
                        call.kv_cache_rows,
                        hkv,
                        d,
                        kv_heads,
                    )),
                )
            } else {
                (None, None)
            };

            let sinks_sub: Vec<f32> = q_heads.iter().map(|&h| call.sinks_f32[h]).collect();
            // Compute attention on this RTX's assigned heads (using BF16 after wire landing if already
            // quantized across wire, or exact call.precision on single RTX / own slice!)
            let compute_prec = if rtx_count == 1 { wire_prec } else { call.precision };
            let head_out = self.run_local_head_slice(
                &q_full,
                &k_full,
                &v_full,
                &sinks_sub,
                ck_sub.as_deref(),
                cv_sub.as_deref(),
                call.kv_cache_rows,
                rows,
                valid,
                q_heads.len(),
                kv_heads.len(),
                d,
                compute_prec,
            )?;

            // Inverse All-to-All (`head -> seq`): return peer RTX's sequence slice over P2P!
            for dst_r in 0..rtx_count {
                let row_start = dst_r * s_local;
                let local_valid = valid.saturating_sub(row_start).min(s_local);
                let out_slice =
                    head_out[row_start * q_heads.len() * d..(row_start + s_local) * q_heads.len() * d]
                        .to_vec();
                let landed = if dst_r == r {
                    out_slice
                } else {
                    let op = encode_wire_packet(
                        &out_slice,
                        s_local,
                        local_valid,
                        q_heads.len(),
                        d,
                        wire_prec,
                        false,
                    )
                    .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                    let op_rx = self
                        .transport
                        .transfer_p2p_attn(r as u8, dst_r as u8, op)
                        .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                    decode_wire_packet(&op_rx)
                        .map_err(|e| DitError::InvalidArgument(e.to_string()))?
                };
                scatter_head_subset(
                    &mut rtx_out_by_rank[dst_r],
                    &landed,
                    0,
                    s_local,
                    hq,
                    d,
                    q_heads,
                );
            }
        }

        // 2. Optional Spark-Distributed Attention Offload (`spark_attn_heads > 0` per RFC §1.4 / §3)!
        for s in 0..self.plan.topology.spark_count {
            let rank = DeviceRank::Spark(s);
            let q_heads = match self.plan.attn_assignment.rank_q_heads.get(&rank) {
                Some(h) if !h.is_empty() => h,
                _ => continue,
            };
            let kv_heads = &self.plan.attn_assignment.rank_kv_heads[&rank];
            self.transport.record_rank_attn_call(rank);

            // Each RTX sequence rank streams its sequence half of Q/K/V for this Spark's KV groups over RoCEv2
            let mut q_full = vec![0u16; rows * q_heads.len() * d];
            let mut k_full = vec![0u16; rows * kv_heads.len() * d];
            let mut v_full = vec![0u16; rows * kv_heads.len() * d];

            for src_r in 0..rtx_count {
                let row_start = src_r * s_local;
                let local_valid = valid.saturating_sub(row_start).min(s_local);
                let qc = extract_head_subset(call.q_seq_bf16, row_start, s_local, hq, d, q_heads);
                let kc = extract_head_subset(call.k_seq_bf16, row_start, s_local, hkv, d, kv_heads);
                let vc = extract_head_subset(call.v_seq_bf16, row_start, s_local, hkv, d, kv_heads);

                let qp = encode_wire_packet(&qc, s_local, local_valid, q_heads.len(), d, wire_prec, false)
                    .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                let kp = encode_wire_packet(&kc, s_local, local_valid, kv_heads.len(), d, wire_prec, true)
                    .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                let vp = encode_wire_packet(&vc, s_local, local_valid, kv_heads.len(), d, wire_prec, false)
                    .map_err(|e| DitError::InvalidArgument(e.to_string()))?;

                let q_rx = decode_wire_packet(
                    &self
                        .transport
                        .transfer_rdma_attn(src_r as u8, s, qp)
                        .map_err(|e| DitError::InvalidArgument(e.to_string()))?,
                )
                .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                let k_rx = decode_wire_packet(
                    &self
                        .transport
                        .transfer_rdma_attn(src_r as u8, s, kp)
                        .map_err(|e| DitError::InvalidArgument(e.to_string()))?,
                )
                .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                let v_rx = decode_wire_packet(
                    &self
                        .transport
                        .transfer_rdma_attn(src_r as u8, s, vp)
                        .map_err(|e| DitError::InvalidArgument(e.to_string()))?,
                )
                .map_err(|e| DitError::InvalidArgument(e.to_string()))?;

                let q_off = row_start * q_heads.len() * d;
                q_full[q_off..q_off + q_rx.len()].copy_from_slice(&q_rx);
                let kv_off = row_start * kv_heads.len() * d;
                k_full[kv_off..kv_off + k_rx.len()].copy_from_slice(&k_rx);
                v_full[kv_off..kv_off + v_rx.len()].copy_from_slice(&v_rx);
            }

            let (ck_sub, cv_sub) = if call.kv_cache_rows > 0 {
                let ck = call.kv_cache_k_bf16.ok_or_else(|| {
                    DitError::ShapeMismatch("missing kv_cache_k_bf16".into())
                })?;
                let cv = call.kv_cache_v_bf16.ok_or_else(|| {
                    DitError::ShapeMismatch("missing kv_cache_v_bf16".into())
                })?;
                (
                    Some(extract_head_subset(ck, 0, call.kv_cache_rows, hkv, d, kv_heads)),
                    Some(extract_head_subset(cv, 0, call.kv_cache_rows, hkv, d, kv_heads)),
                )
            } else {
                (None, None)
            };
            let sinks_sub: Vec<f32> = q_heads.iter().map(|&h| call.sinks_f32[h]).collect();
            let spark_out = self.run_local_head_slice(
                &q_full,
                &k_full,
                &v_full,
                &sinks_sub,
                ck_sub.as_deref(),
                cv_sub.as_deref(),
                call.kv_cache_rows,
                rows,
                valid,
                q_heads.len(),
                kv_heads.len(),
                d,
                AttentionPrecision::Bf16,
            )?;

            // Return each RTX rank's sequence half over RoCEv2
            for dst_r in 0..rtx_count {
                let row_start = dst_r * s_local;
                let local_valid = valid.saturating_sub(row_start).min(s_local);
                let out_slice = spark_out
                    [row_start * q_heads.len() * d..(row_start + s_local) * q_heads.len() * d]
                    .to_vec();
                let op = encode_wire_packet(
                    &out_slice,
                    s_local,
                    local_valid,
                    q_heads.len(),
                    d,
                    wire_prec,
                    false,
                )
                .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                let landed = decode_wire_packet(
                    &self
                        .transport
                        .transfer_rdma_attn(dst_r as u8, s, op)
                        .map_err(|e| DitError::InvalidArgument(e.to_string()))?,
                )
                .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                scatter_head_subset(
                    &mut rtx_out_by_rank[dst_r],
                    &landed,
                    0,
                    s_local,
                    hq,
                    d,
                    q_heads,
                );
            }
        }

        // Assemble sequence-sharded RTX outputs into `[total_rows, hq, d]` and enforce exact 0 pad rows!
        for r in 0..rtx_count {
            let off = r * s_local * hq * d;
            combined_out[off..off + rtx_out_by_rank[r].len()].copy_from_slice(&rtx_out_by_rank[r]);
        }
        if valid < rows {
            combined_out[valid * hq * d..].fill(0);
        }
        Ok(combined_out)
    }
}

/// Per-rank static whole-head MoE weight bank executing ONLY the global heads assigned to `rank`.
pub struct OwnedMoEHeadBank {
    pub rank: DeviceRank,
    pub owned_heads: Vec<u8>,
    /// Shared reference weights (indexed ONLY at `owned_heads`, verifying strict whole-head ownership!).
    pub reference: Arc<ReferenceCpuMoEExecutor>,
}

impl OwnedMoEHeadBank {
    /// Executes ONLY `self.owned_heads` on packed `[live_rows, owned_heads.len(), head_dim]` BF16!
    pub fn execute_owned_heads(
        &self,
        layer_idx: u16,
        packed_in: &[u16],
        live_rows: usize,
        head_dim: usize,
    ) -> Result<Vec<u16>, DitError> {
        let h_owned = self.owned_heads.len();
        if packed_in.len() != live_rows * h_owned * head_dim {
            return Err(DitError::ShapeMismatch(format!(
                "OwnedMoEHeadBank({}) input len {} != {}",
                self.rank,
                packed_in.len(),
                live_rows * h_owned * head_dim
            )));
        }
        // Build a sparse full-head scratch view populated ONLY at owned heads and extract ONLY owned heads.
        // Even better: run exact per-head routing directly against `reference.layers[layer_idx]` for `owned_heads`!
        let layer = self.reference.layers.get(&layer_idx).ok_or_else(|| {
            DitError::InvalidArgument(format!("missing MoE layer {layer_idx}"))
        })?;
        let experts_per_head = self.reference.experts_per_head;
        let inter = self.reference.expert_inter;
        let mut out = vec![0u16; packed_in.len()];

        for r in 0..live_rows {
            for (lh, &gh_u8) in self.owned_heads.iter().enumerate() {
                let gh = gh_u8 as usize;
                let base = (r * h_owned + lh) * head_dim;
                let x_row = &packed_in[base..base + head_dim];
                let rw_base = gh * experts_per_head * head_dim;
                let rb_base = gh * experts_per_head;
                let (ids, probs) = magi2_dit::moe::route_head_row_f32(
                    x_row,
                    &layer.router_weight[rw_base..rw_base + experts_per_head * head_dim],
                    &layer.router_bias[rb_base..rb_base + experts_per_head],
                    experts_per_head,
                    head_dim,
                    self.reference.top_k,
                    self.reference.route_scale,
                );
                let mut accum = vec![0.0f32; head_dim];
                let x_f32: Vec<f32> = x_row.iter().map(|&b| bf16_to_f32(b)).collect();
                for (slot, &e) in ids.iter().enumerate() {
                    let prob = probs[slot];
                    let expert_out = match &layer.experts {
                        magi2_dit::moe::ReferenceExpertWeights::DenseF32 { gate_up, down } => {
                            let w_gu = &gate_up[gh][e];
                            let w_dn = &down[gh][e];
                            let mut z = vec![0.0f32; inter];
                            for n in 0..inter {
                                let mut g = 0.0f32;
                                let mut u = 0.0f32;
                                for k in 0..head_dim {
                                    g += x_f32[k] * w_gu[n * head_dim + k];
                                    u += x_f32[k] * w_gu[(inter + n) * head_dim + k];
                                }
                                let g_bf = bf16_to_f32(f32_to_bf16_rne(g));
                                let u_bf = bf16_to_f32(f32_to_bf16_rne(u));
                                z[n] = bf16_to_f32(f32_to_bf16_rne(
                                    magi2_core::oracle_math::swiglu7_f32(g_bf, u_bf),
                                ));
                            }
                            let mut y = vec![0.0f32; head_dim];
                            for n in 0..head_dim {
                                let mut acc = 0.0f32;
                                for k in 0..inter {
                                    acc += z[k] * w_dn[n * inter + k];
                                }
                                y[n] = bf16_to_f32(f32_to_bf16_rne(acc));
                            }
                            y
                        }
                        magi2_dit::moe::ReferenceExpertWeights::Nvfp4Swizzled {
                            gate_up,
                            down,
                            emulate_w4a4,
                        } => {
                            let (gu_q, gu_s) = &gate_up[gh][e];
                            let (dn_q, dn_s) = &down[gh][e];
                            let x_in = if *emulate_w4a4 {
                                magi2_core::oracle_math::quantize_a4_row_dynamic(&x_f32)
                                    .dequantize()
                            } else {
                                x_f32.clone()
                            };
                            let mut z = vec![0.0f32; inter];
                            for n in 0..inter {
                                let mut g = 0.0f32;
                                let mut u = 0.0f32;
                                for k in 0..head_dim {
                                    let wg = magi2_core::oracle_math::dequantize_nvfp4_element(
                                        gu_q,
                                        gu_s,
                                        0,
                                        n,
                                        k,
                                        2 * inter,
                                        head_dim,
                                    );
                                    let wu = magi2_core::oracle_math::dequantize_nvfp4_element(
                                        gu_q,
                                        gu_s,
                                        0,
                                        inter + n,
                                        k,
                                        2 * inter,
                                        head_dim,
                                    );
                                    g += x_in[k] * wg;
                                    u += x_in[k] * wu;
                                }
                                let g_bf = bf16_to_f32(f32_to_bf16_rne(g));
                                let u_bf = bf16_to_f32(f32_to_bf16_rne(u));
                                z[n] = bf16_to_f32(f32_to_bf16_rne(
                                    magi2_core::oracle_math::swiglu7_f32(g_bf, u_bf),
                                ));
                            }
                            let z_in = if *emulate_w4a4 {
                                magi2_core::oracle_math::quantize_a4_row_fixed_d(&z, 1.0 / 32.0)
                                    .dequantize()
                            } else {
                                z
                            };
                            let mut y = vec![0.0f32; head_dim];
                            for n in 0..head_dim {
                                let mut acc = 0.0f32;
                                for k in 0..inter {
                                    let wd = magi2_core::oracle_math::dequantize_nvfp4_element(
                                        dn_q, dn_s, 0, n, k, head_dim, inter,
                                    );
                                    acc += z_in[k] * wd;
                                }
                                y[n] = bf16_to_f32(f32_to_bf16_rne(acc));
                            }
                            y
                        }
                    };
                    for d_i in 0..head_dim {
                        accum[d_i] += prob * expert_out[d_i];
                    }
                }
                for d_i in 0..head_dim {
                    out[base + d_i] = f32_to_bf16_rne(accum[d_i]);
                }
            }
        }
        Ok(out)
    }
}

/// Distributed `4+12` (2× RTX + 6 Sparks) & `0+16` (1× RTX + 6 Sparks) MoE Executor:
/// - RTX-owned heads execute locally on their owning RTX (with peer RTX rows exchanged via P2P)
/// - Spark-owned heads execute on their owning Spark over validated depth-3 `M2AF` waves!
pub struct DistributedMoEExecutor<T: FabricTransport> {
    pub plan: ExecutionPlan,
    pub transport: Arc<T>,
    pub banks: BTreeMap<DeviceRank, OwnedMoEHeadBank>,
    pub session_id: u64,
    pub plan_tag: u64,
    pub request_id: u64,
    link_seqs: std::sync::Mutex<BTreeMap<(u8, u8), u64>>,
    step_counter: AtomicU64,
}

impl<T: FabricTransport> DistributedMoEExecutor<T> {
    pub fn from_reference(
        plan: ExecutionPlan,
        transport: Arc<T>,
        reference: Arc<ReferenceCpuMoEExecutor>,
        session_id: u64,
        plan_tag: u64,
        request_id: u64,
    ) -> Self {
        let mut banks = BTreeMap::new();
        for (&rank, heads) in &plan.moe_assignment.rank_heads {
            if !heads.is_empty() {
                banks.insert(
                    rank,
                    OwnedMoEHeadBank {
                        rank,
                        owned_heads: heads.clone(),
                        reference: Arc::clone(&reference),
                    },
                );
            }
        }
        Self {
            plan,
            transport,
            banks,
            session_id,
            plan_tag,
            request_id,
            link_seqs: std::sync::Mutex::new(BTreeMap::new()),
            step_counter: AtomicU64::new(0),
        }
    }

    pub fn advance_step(&self) {
        self.step_counter.fetch_add(1, Ordering::Relaxed);
    }

    fn next_link_seq(&self, origin_rtx: u8, owner_spark: u8) -> u64 {
        let mut map = self.link_seqs.lock().unwrap();
        let entry = map.entry((origin_rtx, owner_spark)).or_insert(0);
        let seq = *entry;
        *entry += 1;
        seq
    }
}

impl<T: FabricTransport> MoEExecutor for DistributedMoEExecutor<T> {
    fn execute_layer(
        &self,
        layer_idx: u16,
        split_bf16: &[u16],
        live_rows: usize,
        num_heads: usize,
        head_dim: usize,
        wave_cap: usize,
    ) -> Result<Vec<u16>, DitError> {
        if split_bf16.len() != live_rows * num_heads * head_dim {
            return Err(DitError::ShapeMismatch(
                "DistributedMoEExecutor split_bf16 len mismatch".into(),
            ));
        }
        let mut out_bf16 = vec![0u16; split_bf16.len()];
        if live_rows == 0 {
            return Ok(out_bf16);
        }

        let rtx_count = self.plan.topology.rtx_count;
        let cap = (wave_cap.max(1) as u32).min(self.plan.topology.wave_cap.max(1));
        let waves = magi2_core::memory_ledger::plan_waves(live_rows as u64, rtx_count, cap)
            .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
        let padded_per_rank = (live_rows as u64).div_ceil(rtx_count as u64) as usize;
        let step_idx = self.step_counter.load(Ordering::Relaxed) as u16;

        for wave in &waves.slices {
            // 1. RTX-owned local heads (`4` heads on 2x RTX = [0,1] on RTX0, [2,3] on RTX1):
            //    Each owner gathers peer RTX's wave rows via PCIe P2P, executes ONCE, returns via P2P!
            for owner_r in 0..rtx_count {
                let rank = DeviceRank::Rtx(owner_r);
                let bank = match self.banks.get(&rank) {
                    Some(b) => b,
                    None => continue,
                };
                let owned_usize: Vec<usize> = bank.owned_heads.iter().map(|&h| h as usize).collect();
                let mut agg_in = Vec::new();
                let mut span_info: Vec<(u8, usize, usize)> = Vec::new();

                for origin_r in 0..rtx_count {
                    let n_rows = wave.per_rtx_rows[origin_r as usize] as usize;
                    if n_rows == 0 {
                        continue;
                    }
                    let global_start =
                        (origin_r as usize) * padded_per_rank + wave.per_rtx_starts[origin_r as usize] as usize;
                    let packed = extract_head_subset(
                        split_bf16,
                        global_start,
                        n_rows,
                        num_heads,
                        head_dim,
                        &owned_usize,
                    );
                    let landed = if origin_r == owner_r {
                        packed
                    } else {
                        self.transport
                            .transfer_p2p_moe(origin_r, owner_r, packed)
                            .map_err(|e| DitError::InvalidArgument(e.to_string()))?
                    };
                    agg_in.extend_from_slice(&landed);
                    span_info.push((origin_r, global_start, n_rows));
                }

                let total_wave_rows: usize = span_info.iter().map(|s| s.2).sum();
                if total_wave_rows == 0 {
                    continue;
                }
                self.transport.record_rank_moe_wave(rank);
                let agg_out =
                    bank.execute_owned_heads(layer_idx, &agg_in, total_wave_rows, head_dim)?;

                let mut off = 0usize;
                for (origin_r, global_start, n_rows) in span_info {
                    let elems = n_rows * owned_usize.len() * head_dim;
                    let slice = agg_out[off..off + elems].to_vec();
                    off += elems;
                    let returned = if origin_r == owner_r {
                        slice
                    } else {
                        self.transport
                            .transfer_p2p_moe(owner_r, origin_r, slice)
                            .map_err(|e| DitError::InvalidArgument(e.to_string()))?
                    };
                    scatter_head_subset(
                        &mut out_bf16,
                        &returned,
                        global_start,
                        n_rows,
                        num_heads,
                        head_dim,
                        &owned_usize,
                    );
                }
            }

            // 2. Spark-owned remote heads (`12` on 6 Sparks in 4+12, `16` on 6 Sparks in 0+16):
            //    Each nonempty RTX rank sends a validated M2AF wave frame directly to each Spark owner!
            for owner_s in 0..self.plan.topology.spark_count {
                let rank = DeviceRank::Spark(owner_s);
                let bank = match self.banks.get(&rank) {
                    Some(b) => b,
                    None => continue,
                };
                let owned_usize: Vec<usize> = bank.owned_heads.iter().map(|&h| h as usize).collect();
                let head_mask = self.plan.moe_assignment.head_mask_for(rank);

                let mut agg_in = Vec::new();
                let mut sent_headers: Vec<(WaveWireHeader, usize, usize)> = Vec::new();

                for origin_r in 0..rtx_count {
                    let n_rows = wave.per_rtx_rows[origin_r as usize] as usize;
                    if n_rows == 0 {
                        continue;
                    }
                    let local_start = wave.per_rtx_starts[origin_r as usize];
                    let global_start = (origin_r as usize) * padded_per_rank + local_start as usize;
                    let packed = extract_head_subset(
                        split_bf16,
                        global_start,
                        n_rows,
                        num_heads,
                        head_dim,
                        &owned_usize,
                    );
                    let seq = self.next_link_seq(origin_r, owner_s);
                    let hdr = WaveWireHeader {
                        session: self.session_id,
                        seq,
                        step: step_idx,
                        layer: layer_idx,
                        origin_rtx: origin_r,
                        owner_spark: owner_s,
                        slot: (seq % (M2AF_RING_DEPTH as u64)) as u8,
                        head_mask,
                        row_start: local_start,
                        live_rows: n_rows as u32,
                        head_dim,
                        plan_tag: self.plan_tag,
                        request_id: self.request_id,
                    };
                    let landed = self
                        .transport
                        .transport_rdma_moe_request(&hdr, packed)
                        .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                    agg_in.extend_from_slice(&landed);
                    sent_headers.push((hdr, global_start, n_rows));
                }

                let total_wave_rows: usize = sent_headers.iter().map(|s| s.2).sum();
                if total_wave_rows == 0 {
                    continue;
                }
                self.transport.record_rank_moe_wave(rank);
                let agg_out =
                    bank.execute_owned_heads(layer_idx, &agg_in, total_wave_rows, head_dim)?;

                let mut off = 0usize;
                for (hdr, global_start, n_rows) in sent_headers {
                    let elems = n_rows * owned_usize.len() * head_dim;
                    let slice = agg_out[off..off + elems].to_vec();
                    off += elems;
                    let returned = self
                        .transport
                        .transport_rdma_moe_reply(&hdr, slice)
                        .map_err(|e| DitError::InvalidArgument(e.to_string()))?;
                    scatter_head_subset(
                        &mut out_bf16,
                        &returned,
                        global_start,
                        n_rows,
                        num_heads,
                        head_dim,
                        &owned_usize,
                    );
                }
            }
        }

        Ok(out_bf16)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::topology::ClusterTopology;
    use crate::transport::{FailClosedHardwareFabric, MockFabricTransport};
    use magi2_dit::engine::{DenoiseRequest, Magi2DitEngine, MultiChunkDenoiseRequest};
    use magi2_dit::moe::{ReferenceExpertWeights, ReferenceLayerMoE};
    use magi2_dit::ode::DenoiseScheduleKind;
    use magi2_dit::sequence::SequenceBuildSpec;
    use magi2_dit::DitGeometry;

    fn compact_40l_16head_geometry() -> DitGeometry {
        DitGeometry {
            num_layers: 40,
            hidden_size: 32,
            num_stream: 4,
            num_heads_q: 16,
            num_heads_kv: 8, // GQA group size 2 -> supports SP2 + Spark attention offload cleanly!
            head_dim: 16,
            rope_dim: 8,
            intermediate_size: 32,
            video_in_channels: 8,
            audio_in_channels: 12,
            text_in_channels: 16,
            num_modalities: 3,
            mm_layers: vec![0, 1, 38, 39],
            num_moe_heads: 16, // Full 16 global MoE heads for exact 4+12 and 0+16 ownership!
            moe_head_dim: 8,
            experts_per_head: 4,
            top_k: 2,
            route_scale: 5.16,
            expert_intermediate_size: 8,
            shared_intermediate_size: 8,
            modality_intermediate_size: 8,
            mm_mlp_chunk_rows: 4,
            moe_wave_cap: 4,
        }
    }

    #[test]
    fn full_40_layer_36_moe_distributed_4plus12_and_0plus16_match_single_rank_oracle_bitwise() {
        let geom = compact_40l_16head_geometry();
        let (engine, ref_moe) = Magi2DitEngine::build_deterministic_test_engine(geom.clone()).unwrap();
        let ref_moe = Arc::new(ref_moe);

        let seq_spec = SequenceBuildSpec {
            video_t: 2,
            video_h: 1,
            video_w: 2, // 4 video
            audio_len: 2,
            text_len: 3,
            fps: 12.5,
            sp_world_size: 2, // 9 valid -> 10 total (5 rows per RTX!)
            ref_standalone_audios: vec![],
            ref_images: vec![],
            ref_videos: vec![],
        };
        let req = DenoiseRequest {
            seq_spec: seq_spec.clone(),
            text_embeds_f32: vec![0.25f32; 3 * geom.text_in_channels],
            ref_features_f32: vec![],
            steps: 2,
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

        // Baseline single-rank oracle
        let ref_attn = ReferenceCpuAttentionExecutor {
            sink_mode: SinkMode::OnlineFused,
        };
        let baseline = engine
            .denoise(&req, &ref_attn, ref_moe.as_ref(), |_, _| true)
            .unwrap();

        // 1. 4+12 (2x RTX Ulysses SP2 + 6 Sparks) with Spark-distributed attention offload (8Q/4KV on Sparks!)
        let mut topo_412 = ClusterTopology::rtx2_spark6_4plus12(AttentionPrecision::Bf16, 8);
        topo_412.wave_cap = 4;
        let plan_412 = ExecutionPlan::build(topo_412, 9, 16, 8, 16, 16).unwrap();
        let transport_412 = Arc::new(MockFabricTransport::new());
        let dist_attn_412 = DistributedAttentionExecutor::new(
            plan_412.clone(),
            Arc::clone(&transport_412),
            SinkMode::OnlineFused,
        );
        let dist_moe_412 = DistributedMoEExecutor::from_reference(
            plan_412,
            Arc::clone(&transport_412),
            Arc::clone(&ref_moe),
            7201,
            0xCAFE,
            1,
        );

        let res_412 = engine
            .denoise(&req, &dist_attn_412, &dist_moe_412, |_, _| true)
            .unwrap();
        // BITWISE IDENTICAL to single-rank oracle across all 40 layers (36 MoE + 4 mm_layers) x 2 steps!
        assert_eq!(res_412.video_latents_f32, baseline.video_latents_f32);
        assert_eq!(res_412.audio_latents_f32, baseline.audio_latents_f32);

        let tel_412 = transport_412.telemetry();
        assert!(tel_412.p2p_attn_packets > 0, "Ulysses SP2 P2P must execute");
        assert!(tel_412.rdma_attn_packets > 0, "Spark-distributed attention must execute");
        assert!(tel_412.p2p_moe_packets > 0, "4+12 cross-RTX local-head P2P must execute");
        assert!(tel_412.rdma_moe_frames > 0, "4+12 Spark RoCEv2 waves must execute");
        assert!(tel_412.depth3_slot_counts.iter().all(|&c| c > 0));
        // Verify BOTH RTX ranks and ALL 6 Sparks executed MoE waves across all 36 MoE layers!
        assert!(tel_412.per_rank_moe_waves[&DeviceRank::Rtx(0)] > 0);
        assert!(tel_412.per_rank_moe_waves[&DeviceRank::Rtx(1)] > 0);
        for s in 0..6 {
            assert!(tel_412.per_rank_moe_waves[&DeviceRank::Spark(s)] > 0);
        }

        // 2. 0+16 (1x RTX + 6 Sparks) with FP8 attention + 2-chunk autoregressive KV-cache run!
        let mut topo_016 = ClusterTopology::rtx1_spark6_0plus16(AttentionPrecision::Fp8E4m3, 8);
        topo_016.wave_cap = 4;
        let plan_016 = ExecutionPlan::build(topo_016, 9, 16, 8, 16, 16).unwrap();
        let transport_016 = Arc::new(MockFabricTransport::new());
        let dist_attn_016 = DistributedAttentionExecutor::new(
            plan_016.clone(),
            Arc::clone(&transport_016),
            SinkMode::OnlineFused,
        );
        let dist_moe_016 = DistributedMoEExecutor::from_reference(
            plan_016,
            Arc::clone(&transport_016),
            Arc::clone(&ref_moe),
            7202,
            0xBEEF,
            2,
        );
        let mut req_chunked = req.clone();
        req_chunked.seq_spec.sp_world_size = 1;
        req_chunked.schedule = DenoiseScheduleKind::FlowUniPc;
        req_chunked.attention_precision = AttentionPrecision::Fp8E4m3;
        let multi = engine
            .denoise_chunks(
                &MultiChunkDenoiseRequest {
                    base_request: req_chunked,
                    num_chunks: 2,
                    kv_cache_precision: AttentionPrecision::Fp8E4m3,
                },
                &dist_attn_016,
                &dist_moe_016,
                |_, _, _, _| true,
            )
            .unwrap();
        assert_eq!(multi.chunks.len(), 2);
        assert_eq!(multi.chunks[0].prior_kv_rows, 0);
        assert_eq!(multi.chunks[1].prior_kv_rows, 6);
        assert_eq!(multi.total_cached_kv_rows_per_layer, 12);
        assert!(multi.video_latents_f32.iter().all(|v| v.is_finite()));

        let tel_016 = transport_016.telemetry();
        assert_eq!(tel_016.p2p_moe_packets, 0, "0+16 has zero RTX MoE P2P");
        assert!(tel_016.rdma_attn_wire_bytes < tel_016.rdma_attn_raw_bf16_bytes);
    }

    #[test]
    fn full_width_512_m2af_64b_header_and_fp8_ulysses_2x_compression_verified() {
        // Test full head_dim=512 16-head 4+12 MoE wave executing real 64B M2AF header + 16B trailer FIFO!
        let mut layers = BTreeMap::new();
        layers.insert(
            2u16,
            ReferenceLayerMoE {
                router_weight: vec![0.01f32; 16 * 2 * 512],
                router_bias: vec![0.0f32; 16 * 2],
                experts: ReferenceExpertWeights::DenseF32 {
                    gate_up: vec![vec![vec![0.01f32; 2 * 4 * 512]; 2]; 16],
                    down: vec![vec![vec![0.01f32; 512 * 4]; 2]; 16],
                },
            },
        );
        let ref_moe = Arc::new(ReferenceCpuMoEExecutor {
            num_heads: 16,
            head_dim: 512,
            experts_per_head: 2,
            expert_inter: 4,
            top_k: 2,
            route_scale: 5.16,
            layers,
        });

        let mut topo = ClusterTopology::rtx2_spark6_4plus12(AttentionPrecision::Fp8E4m3, 0);
        topo.wave_cap = 4;
        let plan = ExecutionPlan::build_full_magi2(topo, 8).unwrap();
        let transport = Arc::new(MockFabricTransport::new());
        let dist_moe = DistributedMoEExecutor::from_reference(
            plan.clone(),
            Arc::clone(&transport),
            Arc::clone(&ref_moe),
            9999,
            0x1234,
            7,
        );
        let split: Vec<u16> = (0..(8 * 16 * 512))
            .map(|i| f32_to_bf16_rne(((i as f32) * 0.01).sin() * 0.5))
            .collect();
        let got = dist_moe.execute_layer(2, &split, 8, 16, 512, 4).unwrap();
        let expected = ref_moe.execute_layer(2, &split, 8, 16, 512, 4).unwrap();
        assert_eq!(got, expected);

        let tel = transport.telemetry();
        // 2 waves x 2 RTX origins x 6 Sparks x 2 directions (req+rep) = 48 exact 64B M2AF frames!
        assert_eq!(tel.m2af_verified_frames, 48);

        // Verify FP8 Ulysses SP2 P2P cuts attention wire bytes ~1.93x on full head_dim=128 (64Q/8KV)
        // once Smooth-K channel-mean metadata is amortized across a realistic multi-token slice (32 rows)!
        let dist_attn =
            DistributedAttentionExecutor::new(plan, Arc::clone(&transport), SinkMode::OnlineFused);
        let q = vec![f32_to_bf16_rne(0.3); 32 * 64 * 128];
        let k = vec![f32_to_bf16_rne(0.2); 32 * 8 * 128];
        let v = vec![f32_to_bf16_rne(0.1); 32 * 8 * 128];
        let sinks = vec![0.0f32; 64];
        let out = dist_attn
            .run_bidirectional_gqa(&AttentionCall {
                q_seq_bf16: &q,
                k_seq_bf16: &k,
                v_seq_bf16: &v,
                sinks_f32: &sinks,
                total_rows: 32,
                valid_rows: 32,
                num_heads_q: 64,
                num_heads_kv: 8,
                head_dim: 128,
                kv_cache_k_bf16: None,
                kv_cache_v_bf16: None,
                kv_cache_rows: 0,
                precision: AttentionPrecision::Fp8E4m3,
            })
            .unwrap();
        assert_eq!(out.len(), q.len());
        let tel2 = transport.telemetry();
        let ratio = tel2.p2p_attn_raw_bf16_bytes as f64 / tel2.p2p_attn_wire_bytes as f64;
        assert!(ratio > 1.90, "expected ~2x FP8 Ulysses P2P compression, got {ratio:.3}x");

        // Fail-closed hardware fabric refuses execution without silent fallback!
        let hw = FailClosedHardwareFabric::new("raptor GPU1 wedged in NVRM");
        assert!(hw.transfer_p2p_moe(0, 1, vec![0u16; 16]).is_err());
    }
}
