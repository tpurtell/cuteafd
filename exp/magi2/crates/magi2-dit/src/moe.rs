//! Clean `MoEExecutor` trait boundary (`[T, H, d_head]` BF16 -> `[T, H, d_head]` BF16),
//! `MagiMoeV1` + `M2AF` plug-in adapter for Track 1A's local/remote NVFP4 kernels,
//! deterministic `ReferenceCpuMoEExecutor` (supporting both FP32/BF16 and real `rba_sm120_nvfp4_v1`
//! `32x4x4` W4A4/W4A16 experts), and full `MoELayer` orchestration (`routed + (shared + specific)`).
//!
//! Contracts derived from `SandAI-org/MAGI-2` `inference/model/magi2.py:187-295`
//! and `rfc-1605-magi2-afd-kernels.md` §2 (see `exp/magi2/NOTICE`).

use crate::grouped::{swiglu7_rows_bf16, GroupedLinearBf16, GroupedRmsNorm};
use crate::sequence::ForwardContext;
use crate::DitError;
use magi2_core::abi::{MagiMoeV1Descriptor, MagiMoeV1HeadRecord, MagiMoeV1RowSpan};
use magi2_core::extent_plan::{DeviceRank, HeadAssignment};
use magi2_core::m2af::{M2afFrameKind, M2afHeader, M2afTrailer};
use magi2_core::oracle_math::{
    bf16_to_f32, dequantize_nvfp4_element, f32_to_bf16_rne, quantize_a4_row_dynamic,
    quantize_a4_row_fixed_d, swiglu7_f32,
};

/// Clean plug-in boundary between `magi2-dit` coordinator and routed Multi-Head MoE execution.
/// Accepts post-`split_linear` `[live_rows, num_moe_heads, moe_head_dim]` BF16 rows per layer
/// and returns `[live_rows, num_moe_heads, moe_head_dim]` BF16 routed outputs.
pub trait MoEExecutor: Send + Sync {
    fn execute_layer(
        &self,
        layer_idx: u16,
        split_bf16: &[u16],
        live_rows: usize,
        num_heads: usize,
        head_dim: usize,
        wave_cap: usize,
    ) -> Result<Vec<u16>, DitError>;
}

/// Wave dispatch frame built by `MagiMoeV1ExecutorAdapter` for Track 1A's local `MagiMoeV1`
/// kernel and remote `M2AF` RoCEv2 transport.
#[derive(Debug, Clone)]
pub struct PlannedRemoteWaveFrame {
    pub rank: DeviceRank,
    pub header: M2afHeader,
    pub trailer: M2afTrailer,
    /// Packed contiguous BF16 payload `[live_rows, rank_heads, 512]` ready for RDMA SEND.
    pub payload_bf16: Vec<u16>,
}

/// Plug-in backend callback invoked by `MagiMoeV1ExecutorAdapter` once waves and descriptors are
/// packed and validated (implemented by Track 1A's CUDA/RoCEv2 runner in integration!).
pub trait MagiMoeV1Backend: Send + Sync {
    fn run_local_descriptor(
        &self,
        descriptor: &MagiMoeV1Descriptor,
        input_bf16: &[u16],
    ) -> Result<Vec<u16>, DitError>;

    fn exchange_remote_wave(
        &self,
        frame: &PlannedRemoteWaveFrame,
    ) -> Result<(M2afHeader, M2afTrailer, Vec<u16>), DitError>;
}

/// Ready-to-wire `MoEExecutor` adapter splitting `[live_rows, 16, 512]` BF16 into balanced waves
/// (`W = ceil(live_rows / wave_cap)`), building validated `MagiMoeV1Descriptor`s for RTX-owned
/// heads and validated `M2AF` 64B-header + 16B-trailer wave frames for Spark-owned heads.
pub struct MagiMoeV1ExecutorAdapter<B: MagiMoeV1Backend> {
    pub assignment: HeadAssignment,
    pub session_id: u64,
    pub plan_tag: u64,
    pub request_id: u64,
    pub origin_rank: u8,
    pub step_idx: u16,
    pub backend: B,
    /// Optional prebuilt local RTX head records per layer (`layer_idx -> Vec<MagiMoeV1HeadRecord>`).
    pub local_head_records: std::collections::BTreeMap<u16, Vec<MagiMoeV1HeadRecord>>,
    pub local_scratch_ptr: u64,
    pub local_scratch_bytes: u64,
    pub local_status_ptr: u64,
}

impl<B: MagiMoeV1Backend> MagiMoeV1ExecutorAdapter<B> {
    /// Packs `[rows, total_heads, head_dim]` into contiguous `[rows, subset_heads.len(), head_dim]`
    /// for a specific owner rank's ascending global head list.
    pub fn pack_heads_for_rank(
        split_bf16: &[u16],
        row_start: usize,
        row_count: usize,
        total_heads: usize,
        head_dim: usize,
        owned_heads: &[u8],
    ) -> Vec<u16> {
        let mut packed = vec![0u16; row_count * owned_heads.len() * head_dim];
        for r in 0..row_count {
            let src_row = row_start + r;
            for (local_h, &global_h) in owned_heads.iter().enumerate() {
                let src = (src_row * total_heads + global_h as usize) * head_dim;
                let dst = (r * owned_heads.len() + local_h) * head_dim;
                packed[dst..dst + head_dim].copy_from_slice(&split_bf16[src..src + head_dim]);
            }
        }
        packed
    }

    /// Scatters `[row_count, owned_heads.len(), head_dim]` back into `[total_rows, total_heads, head_dim]`.
    pub fn unpack_heads_from_rank(
        dst_bf16: &mut [u16],
        packed_bf16: &[u16],
        row_start: usize,
        row_count: usize,
        total_heads: usize,
        head_dim: usize,
        owned_heads: &[u8],
    ) {
        for r in 0..row_count {
            let dst_row = row_start + r;
            for (local_h, &global_h) in owned_heads.iter().enumerate() {
                let src = (r * owned_heads.len() + local_h) * head_dim;
                let dst = (dst_row * total_heads + global_h as usize) * head_dim;
                dst_bf16[dst..dst + head_dim].copy_from_slice(&packed_bf16[src..src + head_dim]);
            }
        }
    }
}

impl<B: MagiMoeV1Backend> MoEExecutor for MagiMoeV1ExecutorAdapter<B> {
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
                "MagiMoeV1ExecutorAdapter split_bf16 size mismatch".into(),
            ));
        }
        let mut out_bf16 = vec![0u16; split_bf16.len()];
        if live_rows == 0 {
            return Ok(out_bf16);
        }
        let cap = wave_cap.max(1);
        let num_waves = live_rows.div_ceil(cap);
        let base_rows = live_rows / num_waves;
        let rem_rows = live_rows % num_waves;

        let mut row_start = 0usize;
        for wave in 0..num_waves {
            let rows_this_wave = base_rows + usize::from(wave < rem_rows);
            let seq = (self.step_idx as u64) * 100_000 + (layer_idx as u64) * 1_000 + (wave as u64);

            for (&rank, owned_heads) in &self.assignment.rank_heads {
                if owned_heads.is_empty() {
                    continue;
                }
                let packed = Self::pack_heads_for_rank(
                    split_bf16,
                    row_start,
                    rows_this_wave,
                    num_heads,
                    head_dim,
                    owned_heads,
                );
                match rank {
                    DeviceRank::Rtx(_) => {
                        let mut desc = MagiMoeV1Descriptor::default();
                        desc.layer_idx = layer_idx;
                        desc.active_head_count = owned_heads.len() as u8;
                        desc.span_count = 1;
                        desc.head_mask = self.assignment.head_mask_for(rank);
                        desc.admitted_row_capacity = cap as u32;
                        desc.scratch_ptr = self.local_scratch_ptr;
                        desc.scratch_bytes = self.local_scratch_bytes;
                        desc.status_ptr = self.local_status_ptr;
                        desc.spans[0] = MagiMoeV1RowSpan {
                            input_ptr: 0x1000, // placeholder validated when concrete GPU ptrs bound
                            output_ptr: 0x1000 + (packed.len() as u64) * 2 + 256,
                            live_rows: rows_this_wave as u32,
                            row_start: row_start as u32,
                            origin_rank: self.origin_rank,
                            _pad: [0; 7],
                        };
                        if let Some(recs) = self.local_head_records.get(&layer_idx) {
                            for (i, r) in recs.iter().enumerate() {
                                desc.heads[i] = *r;
                            }
                            desc.validate(Some(desc.head_mask))?;
                        }
                        let local_out = self.backend.run_local_descriptor(&desc, &packed)?;
                        Self::unpack_heads_from_rank(
                            &mut out_bf16,
                            &local_out,
                            row_start,
                            rows_this_wave,
                            num_heads,
                            head_dim,
                            owned_heads,
                        );
                    }
                    DeviceRank::Spark(spark_id) => {
                        let header = M2afHeader::new(
                            M2afFrameKind::Request,
                            self.session_id,
                            seq,
                            self.step_idx,
                            layer_idx,
                            self.origin_rank,
                            spark_id,
                            self.assignment.head_mask_for(rank),
                            row_start as u32,
                            rows_this_wave as u32,
                            self.plan_tag,
                            self.request_id,
                        )?;
                        let trailer = M2afTrailer::new(seq);
                        let frame = PlannedRemoteWaveFrame {
                            rank,
                            header,
                            trailer,
                            payload_bf16: packed,
                        };
                        let (rep_hdr, rep_tr, rep_payload) =
                            self.backend.exchange_remote_wave(&frame)?;
                        let expected_reply = header.into_reply();
                        if rep_hdr != expected_reply || rep_tr != trailer {
                            return Err(DitError::InvalidArgument(
                                "M2AF reply header/trailer did not echo request".into(),
                            ));
                        }
                        Self::unpack_heads_from_rank(
                            &mut out_bf16,
                            &rep_payload,
                            row_start,
                            rows_this_wave,
                            num_heads,
                            head_dim,
                            owned_heads,
                        );
                    }
                }
            }
            row_start += rows_this_wave;
        }
        Ok(out_bf16)
    }
}

/// Deterministic owner FP32 routing (Astra RFC §2.1 & SandAI `magi2.py:222-255`):
/// - `scores[e] = sigmoid(x_h · router_w[e])` (FP32)
/// - top-k by `scores[e] + expert_bias[e]` descending, exact ties broken by smaller expert id
/// - weights `route_scale * scores[e] / max(sum_selected(scores), 1e-12)` in FP32
pub fn route_head_row_f32(
    x_bf16: &[u16],
    router_weight: &[f32], // [experts, head_dim]
    router_bias: &[f32],   // [experts]
    experts: usize,
    head_dim: usize,
    top_k: usize,
    route_scale: f32,
) -> (Vec<usize>, Vec<f32>) {
    let mut scored: Vec<(usize, f32, f32)> = Vec::with_capacity(experts);
    for e in 0..experts {
        let w = &router_weight[e * head_dim..(e + 1) * head_dim];
        let mut dot = 0.0f32;
        for k in 0..head_dim {
            dot += bf16_to_f32(x_bf16[k]) * w[k];
        }
        let s = 1.0 / (1.0 + (-dot).exp());
        let biased = s + router_bias[e];
        scored.push((e, biased, s));
    }
    scored.sort_by(|a, b| {
        b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
    });
    scored.truncate(top_k);
    let denom = scored
        .iter()
        .map(|x| x.2)
        .sum::<f32>()
        .max(1e-12f32);
    // Return sorted by ascending expert id for deterministic combine order (Astra RFC §2.5)!
    scored.sort_by_key(|x| x.0);
    let ids: Vec<usize> = scored.iter().map(|x| x.0).collect();
    let weights: Vec<f32> = scored.iter().map(|x| route_scale * (x.2 / denom)).collect();
    (ids, weights)
}

#[derive(Debug, Clone)]
pub enum ReferenceExpertWeights {
    /// Dense FP32 reference weights per `(head, expert)`:
    /// `gate_up[head][expert]` = `[2 * inter, head_dim]`, `down[head][expert]` = `[head_dim, inter]`.
    DenseF32 {
        gate_up: Vec<Vec<Vec<f32>>>,
        down: Vec<Vec<Vec<f32>>>,
    },
    /// Real `rba_sm120_nvfp4_v1` `32x4x4` swizzled NVFP4 weights (supports W4A16 & emulated W4A4!).
    Nvfp4Swizzled {
        /// `[head][expert]` `(qweight, scales_swizzled)` for `W_gate_up` (`[2*inter, head_dim]`).
        gate_up: Vec<Vec<(Vec<u8>, Vec<u8>)>>,
        /// `[head][expert]` `(qweight, scales_swizzled)` for `W_down` (`[head_dim, inter]`).
        down: Vec<Vec<(Vec<u8>, Vec<u8>)>>,
        emulate_w4a4: bool,
    },
}

#[derive(Debug, Clone)]
pub struct ReferenceLayerMoE {
    pub router_weight: Vec<f32>, // [num_heads * experts_per_head, head_dim]
    pub router_bias: Vec<f32>,   // [num_heads * experts_per_head]
    pub experts: ReferenceExpertWeights,
}

/// Pure-Rust deterministic reference `MoEExecutor` for full 40-layer CPU pipeline & oracle tests.
#[derive(Debug, Clone)]
pub struct ReferenceCpuMoEExecutor {
    pub num_heads: usize,
    pub head_dim: usize,
    pub experts_per_head: usize,
    pub expert_inter: usize,
    pub top_k: usize,
    pub route_scale: f32,
    pub layers: std::collections::BTreeMap<u16, ReferenceLayerMoE>,
}

impl MoEExecutor for ReferenceCpuMoEExecutor {
    fn execute_layer(
        &self,
        layer_idx: u16,
        split_bf16: &[u16],
        live_rows: usize,
        num_heads: usize,
        head_dim: usize,
        _wave_cap: usize,
    ) -> Result<Vec<u16>, DitError> {
        if num_heads != self.num_heads || head_dim != self.head_dim {
            return Err(DitError::ShapeMismatch(
                "ReferenceCpuMoEExecutor head geometry mismatch".into(),
            ));
        }
        let layer = self.layers.get(&layer_idx).ok_or_else(|| {
            DitError::InvalidArgument(format!("missing ReferenceLayerMoE for layer {layer_idx}"))
        })?;
        let inter = self.expert_inter;
        let mut out = vec![0u16; live_rows * num_heads * head_dim];

        for r in 0..live_rows {
            for h in 0..num_heads {
                let x_base = (r * num_heads + h) * head_dim;
                let x_row = &split_bf16[x_base..x_base + head_dim];
                let rw_base = h * self.experts_per_head * head_dim;
                let rb_base = h * self.experts_per_head;
                let (ids, probs) = route_head_row_f32(
                    x_row,
                    &layer.router_weight[rw_base..rw_base + self.experts_per_head * head_dim],
                    &layer.router_bias[rb_base..rb_base + self.experts_per_head],
                    self.experts_per_head,
                    head_dim,
                    self.top_k,
                    self.route_scale,
                );
                let mut accum = vec![0.0f32; head_dim];
                let x_f32: Vec<f32> = x_row.iter().map(|&b| bf16_to_f32(b)).collect();

                for (slot, &e) in ids.iter().enumerate() {
                    let prob = probs[slot];
                    let expert_out: Vec<f32> = match &layer.experts {
                        ReferenceExpertWeights::DenseF32 { gate_up, down } => {
                            let w_gu = &gate_up[h][e];
                            let w_dn = &down[h][e];
                            let mut z = vec![0.0f32; inter];
                            for n in 0..inter {
                                let mut g = 0.0f32;
                                let mut u = 0.0f32;
                                for k in 0..head_dim {
                                    g += x_f32[k] * w_gu[n * head_dim + k];
                                    u += x_f32[k] * w_gu[(inter + n) * head_dim + k];
                                }
                                // Match BF16 gate/up boundary & strict FP32 swiglu7
                                let g_bf = bf16_to_f32(f32_to_bf16_rne(g));
                                let u_bf = bf16_to_f32(f32_to_bf16_rne(u));
                                z[n] = bf16_to_f32(f32_to_bf16_rne(swiglu7_f32(g_bf, u_bf)));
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
                        ReferenceExpertWeights::Nvfp4Swizzled {
                            gate_up,
                            down,
                            emulate_w4a4,
                        } => {
                            let (gu_q, gu_s) = &gate_up[h][e];
                            let (dn_q, dn_s) = &down[h][e];
                            let x_in = if *emulate_w4a4 {
                                quantize_a4_row_dynamic(&x_f32).dequantize()
                            } else {
                                x_f32.clone()
                            };
                            let mut z = vec![0.0f32; inter];
                            for n in 0..inter {
                                let mut g = 0.0f32;
                                let mut u = 0.0f32;
                                for k in 0..head_dim {
                                    let wg = dequantize_nvfp4_element(
                                        gu_q,
                                        gu_s,
                                        0,
                                        n,
                                        k,
                                        2 * inter,
                                        head_dim,
                                    );
                                    let wu = dequantize_nvfp4_element(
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
                                z[n] = bf16_to_f32(f32_to_bf16_rne(swiglu7_f32(g_bf, u_bf)));
                            }
                            let z_in = if *emulate_w4a4 {
                                quantize_a4_row_fixed_d(&z, 1.0 / 32.0).dequantize()
                            } else {
                                z
                            };
                            let mut y = vec![0.0f32; head_dim];
                            for n in 0..head_dim {
                                let mut acc = 0.0f32;
                                for k in 0..inter {
                                    let wd = dequantize_nvfp4_element(
                                        dn_q, dn_s, 0, n, k, head_dim, inter,
                                    );
                                    acc += z_in[k] * wd;
                                }
                                y[n] = bf16_to_f32(f32_to_bf16_rne(acc));
                            }
                            y
                        }
                    };
                    for d in 0..head_dim {
                        accum[d] += prob * expert_out[d];
                    }
                }
                for d in 0..head_dim {
                    out[x_base + d] = f32_to_bf16_rne(accum[d]);
                }
            }
        }
        Ok(out)
    }
}

/// Complete MAGI-2 `MoELayer` (`layers 2..=37`):
/// - `pre_norm` uses **`num_modalities = 3`** on ALL MoE layers!
/// - `shared_expert` (`num_modalities = 1`) + `modality_specific_expert` (`num_modalities = 3`)
/// - `split_linear` -> `MoEExecutor::execute_layer` -> `merge_linear`
/// - Exact parenthesization `routed + (shared + specific)` with BF16 boundaries (`magi2.py:295`).
#[derive(Debug, Clone)]
pub struct MoELayer {
    pub layer_idx: u16,
    pub num_moe_heads: usize,
    pub moe_head_dim: usize,
    pub pre_norm: GroupedRmsNorm, // num_modalities = 3!
    pub split_linear: GroupedLinearBf16,
    pub merge_linear: GroupedLinearBf16,
    pub shared_gate_up_proj: GroupedLinearBf16,
    pub shared_down_proj: GroupedLinearBf16,
    pub modality_gate_up_proj: GroupedLinearBf16,
    pub modality_down_proj: GroupedLinearBf16,
}

impl MoELayer {
    pub fn forward(
        &self,
        inp_mod_bf16: &[u16],
        ctx: &ForwardContext,
        moe_exec: &dyn MoEExecutor,
        wave_cap: usize,
    ) -> Result<Vec<u16>, DitError> {
        let rows = ctx.total_rows;
        let x = self.pre_norm.forward_bf16(inp_mod_bf16, ctx)?;

        // Branch 1: shared_expert
        let shared_gu = self.shared_gate_up_proj.forward(&x, ctx)?;
        let shared_act = swiglu7_rows_bf16(&shared_gu, rows, self.shared_down_proj.in_dim)?;
        let shared = self.shared_down_proj.forward(&shared_act, ctx)?;

        // Branch 2: 3-modality specific expert
        let mod_gu = self.modality_gate_up_proj.forward(&x, ctx)?;
        let mod_act = swiglu7_rows_bf16(&mod_gu, rows, self.modality_down_proj.in_dim)?;
        let specific = self.modality_down_proj.forward(&mod_act, ctx)?;

        // Branch 3: split_linear -> MoEExecutor -> merge_linear
        let split = self.split_linear.forward(&x, ctx)?;
        let moe_out = moe_exec.execute_layer(
            self.layer_idx,
            &split,
            rows,
            self.num_moe_heads,
            self.moe_head_dim,
            wave_cap,
        )?;
        let routed = self.merge_linear.forward(&moe_out, ctx)?;

        // Exact upstream parenthesization: `routed + (shared + specific)` with BF16 boundaries
        let mut combined = vec![0u16; routed.len()];
        for i in 0..routed.len() {
            let ss = bf16_to_f32(f32_to_bf16_rne(
                bf16_to_f32(shared[i]) + bf16_to_f32(specific[i]),
            ));
            combined[i] = f32_to_bf16_rne(bf16_to_f32(routed[i]) + ss);
        }
        Ok(combined)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use magi2_core::oracle_math::quantize_nvfp4_matrix;

    #[test]
    fn route_head_breaks_exact_ties_by_smaller_expert_id_and_scales_by_5_16() {
        let x = vec![f32_to_bf16_rne(0.0); 8];
        let w = vec![0.0f32; 10 * 8];
        let bias = vec![0.0f32; 10]; // all logits identical -> exact ties!
        let (ids, probs) = route_head_row_f32(&x, &w, &bias, 10, 8, 4, 5.16);
        assert_eq!(ids, vec![0, 1, 2, 3]);
        let sum: f32 = probs.iter().sum();
        assert!((sum - 5.16).abs() < 1e-5);
    }

    #[test]
    fn nvfp4_emulated_w4a4_vs_w4a16_reference_moe_closely_matches() {
        // Test real 32x4x4 swizzled NVFP4 geometry (N%128==0, K%64==0)
        let hdim = 128usize;
        let inter = 128usize;
        let experts = 2usize;
        let w_gu_f32: Vec<f32> = (0..(2 * inter * hdim))
            .map(|i| ((i as f32) * 0.031).sin() * 0.08)
            .collect();
        let w_dn_f32: Vec<f32> = (0..(hdim * inter))
            .map(|i| ((i as f32) * 0.053).cos() * 0.08)
            .collect();
        let gu_packed = quantize_nvfp4_matrix(&w_gu_f32, 2 * inter, hdim);
        let dn_packed = quantize_nvfp4_matrix(&w_dn_f32, hdim, inter);

        let make_exec = |emulate_w4a4: bool| {
            let mut layers = std::collections::BTreeMap::new();
            layers.insert(
                2u16,
                ReferenceLayerMoE {
                    router_weight: vec![0.01f32; experts * hdim],
                    router_bias: vec![0.0, 0.1],
                    experts: ReferenceExpertWeights::Nvfp4Swizzled {
                        gate_up: vec![vec![gu_packed.clone(); experts]],
                        down: vec![vec![dn_packed.clone(); experts]],
                        emulate_w4a4,
                    },
                },
            );
            ReferenceCpuMoEExecutor {
                num_heads: 1,
                head_dim: hdim,
                experts_per_head: experts,
                expert_inter: inter,
                top_k: 2,
                route_scale: 5.16,
                layers,
            }
        };
        let split: Vec<u16> = (0..(2 * hdim))
            .map(|i| f32_to_bf16_rne(((i as f32) * 0.19).sin() * 1.2))
            .collect();
        let y_w4a16 = make_exec(false)
            .execute_layer(2, &split, 2, 1, hdim, 8)
            .unwrap();
        let y_w4a4 = make_exec(true)
            .execute_layer(2, &split, 2, 1, hdim, 8)
            .unwrap();
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&a, &b) in y_w4a16.iter().zip(&y_w4a4) {
            let fa = bf16_to_f32(a) as f64;
            let fb = bf16_to_f32(b) as f64;
            dot += fa * fb;
            na += fa * fa;
            nb += fb * fb;
        }
        let cos = dot / (na.sqrt() * nb.sqrt());
        assert!(cos > 0.97, "W4A4 vs W4A16 diagnostic cosine unexpectedly low: {cos}");
    }
}
