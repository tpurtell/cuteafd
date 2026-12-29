/*
 * Production SM120 / SM121 CUDA kernels for non-LLM MAGI-2 DiT operators.
 *
 * Strictly isolated under `exp/magi2/native/cuda/`.
 * All tensor indexing uses 64-bit offsets (int64_t) to prevent 32-bit overflow on
 * 227K+ token x 24,576 channel 4-stream states (> 5.5e9 elements).
 * Precise FP32 expf is used throughout (Sinkhorn-20, swiglu7, sigmoid gates, sinks)
 * to match the PyTorch oracle across 40 layers x 16 Euler steps.
 *
 * Math contracts attributed to SandAI-org/MAGI-2 & vllm-project/vllm-omni
 * (see `exp/magi2/NOTICE`).
 */
#include "magi2_ops.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int kThreads = 256;
constexpr int kWarpSize = 32;
constexpr int kWarpsPerBlock = kThreads / kWarpSize;

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t bits) {
    __nv_bfloat16_raw raw;
    raw.x = bits;
    return __bfloat162float(__nv_bfloat16(raw));
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float v) {
    __nv_bfloat16_raw raw = __float2bfloat16_rn(v);
    return raw.x;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val, float* sh_mem) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) {
        sh_mem[warp] = val;
    }
    __syncthreads();
    if (warp == 0) {
        float wsum = (lane < kWarpsPerBlock) ? sh_mem[lane] : 0.0f;
        wsum = warp_reduce_sum(wsum);
        if (lane == 0) {
            sh_mem[0] = wsum;
        }
    }
    __syncthreads();
    return sh_mem[0];
}

__device__ __forceinline__ int32_t modality_of_row(
    int64_t row,
    int32_t num_modalities,
    int64_t mod0_end,
    int64_t mod1_end) {
    if (num_modalities <= 1) {
        return 0;
    }
    if (row < mod0_end) {
        return 0;
    }
    if (row < mod1_end) {
        return 1;
    }
    return 2;
}

// -----------------------------------------------------------------------------
// 1. Algebraic RMS-scale factor for 4-stream mHC (eliminates [T, 24576] FP32!)
// -----------------------------------------------------------------------------
__global__ void k_mhc_rms_inv_bf16(
    const uint16_t* __restrict__ streams_bf16,
    float* __restrict__ rms_inv_out,
    int64_t rows,
    int32_t wide_dim,
    float eps) {
    __shared__ float sh_sum[kWarpsPerBlock];
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) return;

    const int64_t base = row * static_cast<int64_t>(wide_dim);
    float acc = 0.0f;
    for (int32_t i = threadIdx.x; i < wide_dim; i += kThreads) {
        const float v = bf16_bits_to_f32(streams_bf16[base + i]);
        acc = fmaf(v, v, acc);
    }
    const float total_sq = block_reduce_sum(acc, sh_sum);
    if (threadIdx.x == 0) {
        rms_inv_out[row] = rsqrtf(total_sq / static_cast<float>(wide_dim) + eps);
    }
}

// -----------------------------------------------------------------------------
// 2. Fused mHC Sinkhorn-20 (strict FP32 expf, col-norm then row-norm) + pre_mix
//    Zero register spill: 4x4 matrix lives in __shared__ float sh_m[16] updated
//    by thread 0 (or 16 threads) while all 256 threads stream hidden_dim!
// -----------------------------------------------------------------------------
__global__ void k_mhc_sinkhorn_and_pre_bf16(
    const uint16_t* __restrict__ streams_bf16,
    const float* __restrict__ raw_logits_f32,
    const float* __restrict__ rms_inv_f32,
    const float* __restrict__ bias_f32,
    uint16_t* __restrict__ inp_bf16,
    uint16_t* __restrict__ h_post_bf16,
    uint16_t* __restrict__ h_res_bf16,
    int64_t rows,
    int32_t hidden_dim) {
    __shared__ float sh_pre_w[4];
    __shared__ float sh_m[16];

    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) return;

    const float alpha = rms_inv_f32[row];
    const int64_t logit_base = row * 24LL;

    if (threadIdx.x < 4) {
        const int i = threadIdx.x;
        const float pre_l = raw_logits_f32[logit_base + i] * alpha + bias_f32[i];
        const float post_l = raw_logits_f32[logit_base + 4 + i] * alpha + bias_f32[4 + i];
        const float s_pre = 1.0f / (1.0f + expf(-pre_l));
        const float s_post = 2.0f / (1.0f + expf(-post_l));
        // Exact BF16 quantization point for pre_w before mixing!
        const uint16_t pre_bf16 = f32_to_bf16_bits(s_pre);
        sh_pre_w[i] = bf16_bits_to_f32(pre_bf16);
        h_post_bf16[row * 4LL + i] = f32_to_bf16_bits(s_post);
    }

    if (threadIdx.x < 16) {
        const int idx = threadIdx.x;
        sh_m[idx] = raw_logits_f32[logit_base + 8 + idx] * alpha + bias_f32[8 + idx];
    }
    __syncthreads();

    // 4-thread row softmax + 20-iter Sinkhorn (column normalize first, then row normalize).
    if (threadIdx.x < 4) {
        constexpr float kEps = 1e-12f;
        const int r = threadIdx.x;
        float r0 = sh_m[r * 4 + 0];
        float r1 = sh_m[r * 4 + 1];
        float r2 = sh_m[r * 4 + 2];
        float r3 = sh_m[r * 4 + 3];
        const float rmax = fmaxf(fmaxf(r0, r1), fmaxf(r2, r3));
        r0 = expf(r0 - rmax);
        r1 = expf(r1 - rmax);
        r2 = expf(r2 - rmax);
        r3 = expf(r3 - rmax);
        const float inv_s = 1.0f / (r0 + r1 + r2 + r3);
        sh_m[r * 4 + 0] = r0 * inv_s + kEps;
        sh_m[r * 4 + 1] = r1 * inv_s + kEps;
        sh_m[r * 4 + 2] = r2 * inv_s + kEps;
        sh_m[r * 4 + 3] = r3 * inv_s + kEps;
    }
    __syncthreads();

    // 20 iterations synchronized across the single warp (all threads participate in __syncthreads)
    #pragma unroll 1
    for (int iter = 0; iter < 20; ++iter) {
        constexpr float kEps = 1e-12f;
        if (threadIdx.x < 4) {
            const int c = threadIdx.x;
            const float csum =
                sh_m[0 * 4 + c] + sh_m[1 * 4 + c] + sh_m[2 * 4 + c] + sh_m[3 * 4 + c] + kEps;
            const float inv_c = 1.0f / csum;
            sh_m[0 * 4 + c] *= inv_c;
            sh_m[1 * 4 + c] *= inv_c;
            sh_m[2 * 4 + c] *= inv_c;
            sh_m[3 * 4 + c] *= inv_c;
        }
        __syncthreads();
        if (threadIdx.x < 4) {
            const int r = threadIdx.x;
            const float rsum =
                sh_m[r * 4 + 0] + sh_m[r * 4 + 1] + sh_m[r * 4 + 2] + sh_m[r * 4 + 3] + kEps;
            const float inv_r = 1.0f / rsum;
            sh_m[r * 4 + 0] *= inv_r;
            sh_m[r * 4 + 1] *= inv_r;
            sh_m[r * 4 + 2] *= inv_r;
            sh_m[r * 4 + 3] *= inv_r;
        }
        __syncthreads();
    }

    if (threadIdx.x < 16) {
        h_res_bf16[row * 16LL + threadIdx.x] = f32_to_bf16_bits(sh_m[threadIdx.x]);
    }

    const float w0 = sh_pre_w[0];
    const float w1 = sh_pre_w[1];
    const float w2 = sh_pre_w[2];
    const float w3 = sh_pre_w[3];
    const int64_t hdim = static_cast<int64_t>(hidden_dim);
    const int64_t s_base = row * (4LL * hdim);
    const int64_t o_base = row * hdim;

    for (int32_t c = threadIdx.x; c < hidden_dim; c += kThreads) {
        float acc = w0 * bf16_bits_to_f32(streams_bf16[s_base + c]);
        acc = fmaf(w1, bf16_bits_to_f32(streams_bf16[s_base + hdim + c]), acc);
        acc = fmaf(w2, bf16_bits_to_f32(streams_bf16[s_base + 2LL * hdim + c]), acc);
        acc = fmaf(w3, bf16_bits_to_f32(streams_bf16[s_base + 3LL * hdim + c]), acc);
        inp_bf16[o_base + c] = f32_to_bf16_bits(acc);
    }
}

// -----------------------------------------------------------------------------
// 3. Fused mHC post: s'[t,i,c] = bf16(sum_j h_res[t,i,j]*s[t,j,c] + h_post[t,i]*out[t,c])
// -----------------------------------------------------------------------------
__global__ void k_mhc_post_bf16(
    const uint16_t* __restrict__ streams_bf16,
    const uint16_t* __restrict__ out_bf16,
    const uint16_t* __restrict__ h_post_bf16,
    const uint16_t* __restrict__ h_res_bf16,
    uint16_t* __restrict__ next_streams_bf16,
    int64_t rows,
    int32_t hidden_dim) {
    __shared__ float sh_hp[4];
    __shared__ float sh_hr[16];

    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) return;

    if (threadIdx.x < 4) {
        sh_hp[threadIdx.x] = bf16_bits_to_f32(h_post_bf16[row * 4LL + threadIdx.x]);
    }
    if (threadIdx.x < 16) {
        sh_hr[threadIdx.x] = bf16_bits_to_f32(h_res_bf16[row * 16LL + threadIdx.x]);
    }
    __syncthreads();

    const int64_t hdim = static_cast<int64_t>(hidden_dim);
    const int64_t s_base = row * (4LL * hdim);
    const int64_t o_base = row * hdim;

    for (int32_t c = threadIdx.x; c < hidden_dim; c += kThreads) {
        const float s0 = bf16_bits_to_f32(streams_bf16[s_base + c]);
        const float s1 = bf16_bits_to_f32(streams_bf16[s_base + hdim + c]);
        const float s2 = bf16_bits_to_f32(streams_bf16[s_base + 2LL * hdim + c]);
        const float s3 = bf16_bits_to_f32(streams_bf16[s_base + 3LL * hdim + c]);
        const float ov = bf16_bits_to_f32(out_bf16[o_base + c]);

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float acc = sh_hp[i] * ov;
            acc = fmaf(sh_hr[i * 4 + 0], s0, acc);
            acc = fmaf(sh_hr[i * 4 + 1], s1, acc);
            acc = fmaf(sh_hr[i * 4 + 2], s2, acc);
            acc = fmaf(sh_hr[i * 4 + 3], s3, acc);
            next_streams_bf16[s_base + static_cast<int64_t>(i) * hdim + c] = f32_to_bf16_bits(acc);
        }
    }
}

// -----------------------------------------------------------------------------
// 4. GroupedRMSNorm (1 or 3 modalities, BF16 out for pre_norm, FP32 out for qk_norm)
// -----------------------------------------------------------------------------
__global__ void k_grouped_rms_norm_bf16(
    const uint16_t* __restrict__ x_bf16,
    const float* __restrict__ weight_f32,
    uint16_t* __restrict__ out_bf16,
    int64_t rows,
    int32_t dim,
    int32_t num_modalities,
    int64_t mod0_end,
    int64_t mod1_end,
    float eps) {
    __shared__ float sh_sum[kWarpsPerBlock];
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) return;

    const int32_t mod = modality_of_row(row, num_modalities, mod0_end, mod1_end);
    const int64_t base = row * static_cast<int64_t>(dim);
    const int64_t w_base = static_cast<int64_t>(mod) * static_cast<int64_t>(dim);

    float sq = 0.0f;
    for (int32_t i = threadIdx.x; i < dim; i += kThreads) {
        const float v = bf16_bits_to_f32(x_bf16[base + i]);
        sq = fmaf(v, v, sq);
    }
    const float total_sq = block_reduce_sum(sq, sh_sum);
    const float inv_rms = rsqrtf(total_sq / static_cast<float>(dim) + eps);

    for (int32_t i = threadIdx.x; i < dim; i += kThreads) {
        const float v = bf16_bits_to_f32(x_bf16[base + i]);
        const float w = (weight_f32 != nullptr) ? weight_f32[w_base + i] : 1.0f;
        out_bf16[base + i] = f32_to_bf16_bits(v * inv_rms * w);
    }
}

__global__ void k_grouped_rms_norm_f32(
    const uint16_t* __restrict__ x_bf16,
    const float* __restrict__ weight_f32,
    float* __restrict__ out_f32,
    int64_t rows,
    int32_t num_heads,
    int32_t head_dim,
    int32_t num_modalities,
    int64_t mod0_end,
    int64_t mod1_end,
    float eps) {
    // 1 warp per (row, head) for head_dim=128
    const int64_t total_items = rows * static_cast<int64_t>(num_heads);
    const int64_t item =
        (static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(kWarpsPerBlock)) +
        static_cast<int64_t>(threadIdx.x >> 5);
    if (item >= total_items) return;

    const int lane = threadIdx.x & 31;
    const int64_t row = item / static_cast<int64_t>(num_heads);
    const int32_t mod = modality_of_row(row, num_modalities, mod0_end, mod1_end);
    const int64_t base = item * static_cast<int64_t>(head_dim);
    const int64_t w_base = static_cast<int64_t>(mod) * static_cast<int64_t>(head_dim);

    float sq = 0.0f;
    for (int32_t d = lane; d < head_dim; d += kWarpSize) {
        const float v = bf16_bits_to_f32(x_bf16[base + d]);
        sq = fmaf(v, v, sq);
    }
    const float total_sq = __shfl_sync(0xffffffffu, warp_reduce_sum(sq), 0);
    const float inv_rms = rsqrtf(total_sq / static_cast<float>(head_dim) + eps);

    for (int32_t d = lane; d < head_dim; d += kWarpSize) {
        const float v = bf16_bits_to_f32(x_bf16[base + d]);
        const float w = (weight_f32 != nullptr) ? weight_f32[w_base + d] : 1.0f;
        out_f32[base + d] = v * inv_rms * w;
    }
}

// -----------------------------------------------------------------------------
// 5. Partial 96/128 4-Axis Multimodal RoPE (dims 0..96 rotated, 96..128 untouched!)
// -----------------------------------------------------------------------------
__global__ void k_partial_rope_96_128_bf16(
    const float* __restrict__ qk_f32,
    const float* __restrict__ rope_96_f32,
    uint16_t* __restrict__ out_bf16,
    int64_t rows,
    int32_t num_heads) {
    // 1 block processes 1 row across all heads; each thread handles (h, d) where d in 0..80:
    // d in 0..48 rotates pair (d, d+48); d in 48..80 copies unrotated (d+48) = 96..128!
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) return;

    __shared__ float sh_rope[96];
    if (threadIdx.x < 96) {
        sh_rope[threadIdx.x] = rope_96_f32[row * 96LL + threadIdx.x];
    }
    __syncthreads();

    const int64_t row_base = row * static_cast<int64_t>(num_heads) * 128LL;
    const int32_t total_work = num_heads * 80;
    for (int32_t idx = threadIdx.x; idx < total_work; idx += kThreads) {
        const int32_t h = idx / 80;
        const int32_t slot = idx - h * 80;
        const int64_t hb = row_base + static_cast<int64_t>(h) * 128LL;
        if (slot < 48) {
            const float x1 = qk_f32[hb + slot];
            const float x2 = qk_f32[hb + 48 + slot];
            const float s = sh_rope[slot];
            const float c = sh_rope[48 + slot];
            out_bf16[hb + slot] = f32_to_bf16_bits(x1 * c - x2 * s);
            out_bf16[hb + 48 + slot] = f32_to_bf16_bits(x2 * c + x1 * s);
        } else {
            const int32_t tail_d = 96 + (slot - 48);
            out_bf16[hb + tail_d] = f32_to_bf16_bits(qk_f32[hb + tail_d]);
        }
    }
}

// -----------------------------------------------------------------------------
// 6. Clamped SwiGLU (`swiglu7`, strict FP32 expf, limit=7.0, alpha=1.702, offset=+1.0)
// -----------------------------------------------------------------------------
__global__ void k_swiglu7_bf16(
    const uint16_t* __restrict__ gate_up_bf16,
    uint16_t* __restrict__ out_bf16,
    int64_t rows,
    int32_t inter_dim) {
    const int64_t total = rows * static_cast<int64_t>(inter_dim);
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(kThreads) + threadIdx.x;
    if (idx >= total) return;

    const int64_t idim = static_cast<int64_t>(inter_dim);
    const int64_t row = idx / idim;
    const int64_t col = idx - row * idim;
    const int64_t in_base = row * (2LL * idim);

    const float g = fminf(bf16_bits_to_f32(gate_up_bf16[in_base + col]), 7.0f);
    const float u = fminf(fmaxf(bf16_bits_to_f32(gate_up_bf16[in_base + idim + col]), -7.0f), 7.0f);
    const float sig = 1.0f / (1.0f + expf(-1.702f * g));
    out_bf16[idx] = f32_to_bf16_bits((g * sig) * (u + 1.0f));
}

// -----------------------------------------------------------------------------
// 7. Attention Sink Rescale + Modality Permute + FP32 Sigmoid Output Gate
// -----------------------------------------------------------------------------
__global__ void k_attn_sink_rescale_and_gate_bf16(
    const uint16_t* __restrict__ attn_seq_bf16,
    const float* __restrict__ lse_seq_f32,
    const float* __restrict__ sinks_f32,
    const float* __restrict__ gate_mod_f32,
    const int32_t* __restrict__ perm_mod_to_seq,
    uint16_t* __restrict__ out_mod_bf16,
    int64_t rows,
    int64_t valid_rows,
    int32_t num_heads,
    int32_t head_dim,
    int32_t apply_sink_rescale) {
    const int64_t hidden_q = static_cast<int64_t>(num_heads) * static_cast<int64_t>(head_dim);
    const int64_t mod_row = static_cast<int64_t>(blockIdx.x);
    if (mod_row >= rows) return;

    const int64_t seq_row = (perm_mod_to_seq != nullptr)
        ? static_cast<int64_t>(perm_mod_to_seq[mod_row])
        : mod_row;
    const bool is_pad = (seq_row >= valid_rows);
    const int64_t out_base = mod_row * hidden_q;
    const int64_t in_base = seq_row * hidden_q;
    const int64_t g_base = mod_row * static_cast<int64_t>(num_heads);
    const int64_t lse_base = seq_row * static_cast<int64_t>(num_heads);

    for (int64_t idx = threadIdx.x; idx < hidden_q; idx += kThreads) {
        if (is_pad) {
            out_mod_bf16[out_base + idx] = 0u;
            continue;
        }
        const int32_t h = static_cast<int32_t>(idx / static_cast<int64_t>(head_dim));
        float v = bf16_bits_to_f32(attn_seq_bf16[in_base + idx]);
        if (apply_sink_rescale != 0) {
            const float sink_scale = 1.0f / (1.0f + expf(sinks_f32[h] - lse_seq_f32[lse_base + h]));
            // Match exact BF16 post-LSE boundary before output gate
            v = bf16_bits_to_f32(f32_to_bf16_bits(v * sink_scale));
        }
        const float g_sig = 1.0f / (1.0f + expf(-gate_mod_f32[g_base + h]));
        out_mod_bf16[out_base + idx] = f32_to_bf16_bits(v * g_sig);
    }
}

// -----------------------------------------------------------------------------
// 8. PreAdapter Time Overwrite: hidden[row, 0..64] = sinusoidal_embedding_1d(64, raw_t)
//    (pad rows >= valid_rows receive 0.0)
// -----------------------------------------------------------------------------
__global__ void k_preadapter_time_overwrite_bf16(
    uint16_t* __restrict__ hidden_bf16,
    const float* __restrict__ raw_t_f32,
    int64_t rows,
    int64_t valid_rows,
    int32_t wide_dim) {
    // 1 warp per row; lanes 0..31 compute cos(pos*freq_k) at k and sin(pos*freq_k) at 32+k
    const int64_t row =
        static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(kWarpsPerBlock) +
        static_cast<int64_t>(threadIdx.x >> 5);
    if (row >= rows) return;

    const int lane = threadIdx.x & 31;
    const int64_t base = row * static_cast<int64_t>(wide_dim);
    if (row >= valid_rows) {
        hidden_bf16[base + lane] = 0u;
        hidden_bf16[base + 32 + lane] = 0u;
        return;
    }
    const float pos = raw_t_f32[row] * 1000.0f;
    // -ln(10000) / 32 = -0.28782313662425574f
    const float freq = expf(-0.28782313662425574f * static_cast<float>(lane));
    const float angle = pos * freq;
    hidden_bf16[base + lane] = f32_to_bf16_bits(cosf(angle));
    hidden_bf16[base + 32 + lane] = f32_to_bf16_bits(sinf(angle));
}

// -----------------------------------------------------------------------------
// 9. StreamEdit Prepare & Advance (exact vllm-omni 1/256 clock + endpoint guards)
// -----------------------------------------------------------------------------
__global__ void k_stream_edit_prepare_f32(
    const float* __restrict__ x_clean,
    const float* __restrict__ x_state,
    const float* __restrict__ r_mask,
    float sigma_i,
    float* __restrict__ x_tilde_out,
    float* __restrict__ t_tok_out,
    int64_t num_tokens,
    int32_t channels) {
    const int64_t total = num_tokens * static_cast<int64_t>(channels);
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(kThreads) + threadIdx.x;
    if (idx >= total) return;

    const int64_t tok = idx / static_cast<int64_t>(channels);
    const int64_t ch = idx - tok * static_cast<int64_t>(channels);
    const float r = r_mask[tok];
    const float w = ceilf(256.0f * r) * (1.0f / 256.0f);
    if (ch == 0) {
        t_tok_out[tok] = w * sigma_i;
    }
    const float xc = x_clean[idx];
    const float xs = x_state[idx];
    x_tilde_out[idx] = (w == 0.0f) ? xc : ((w == 1.0f) ? xs : (xc + w * (xs - xc)));
}

__global__ void k_stream_edit_advance_f32(
    const float* __restrict__ x_clean,
    const float* __restrict__ x_state,
    const float* __restrict__ x_tilde,
    const float* __restrict__ velocity,
    const float* __restrict__ r_mask,
    float sigma_i,
    float delta_sigma,
    float* __restrict__ x_next_out,
    int64_t num_tokens,
    int32_t channels) {
    const int64_t total = num_tokens * static_cast<int64_t>(channels);
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(kThreads) + threadIdx.x;
    if (idx >= total) return;

    const int64_t tok = idx / static_cast<int64_t>(channels);
    const float r = r_mask[tok];
    const float xc = x_clean[idx];
    if (r == 0.0f) {
        x_next_out[idx] = xc;
        return;
    }
    const float xs = x_state[idx];
    const float v = velocity[idx];
    if (r == 1.0f) {
        x_next_out[idx] = xs - v * delta_sigma;
        return;
    }
    const float w = ceilf(256.0f * r) * (1.0f / 256.0f);
    const float x0_hat = x_tilde[idx] - v * (w * sigma_i);
    const float x0_blend = xc + r * (x0_hat - xc);
    const float step_frac = (sigma_i > 0.0f) ? (delta_sigma / sigma_i) : 0.0f;
    x_next_out[idx] = xs + step_frac * (x0_blend - xs);
}

static inline int check_launch(cudaError_t err) {
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

}  // namespace

extern "C" {

int magi2_mhc_rms_inv_bf16(
    const uint16_t* streams_bf16,
    float* rms_inv_out,
    int64_t rows,
    int32_t wide_dim,
    float eps,
    void* stream) {
    if (rows <= 0) return 0;
    if (streams_bf16 == nullptr || rms_inv_out == nullptr || wide_dim <= 0) return -1;
    k_mhc_rms_inv_bf16<<<static_cast<unsigned int>(rows), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        streams_bf16, rms_inv_out, rows, wide_dim, eps);
    return check_launch(cudaGetLastError());
}

int magi2_mhc_sinkhorn_and_pre_bf16(
    const uint16_t* streams_bf16,
    const float* raw_logits_f32,
    const float* rms_inv_f32,
    const float* bias_f32,
    uint16_t* inp_bf16,
    uint16_t* h_post_bf16,
    uint16_t* h_res_bf16,
    int64_t rows,
    int32_t hidden_dim,
    void* stream) {
    if (rows <= 0) return 0;
    if (streams_bf16 == nullptr || raw_logits_f32 == nullptr || rms_inv_f32 == nullptr ||
        bias_f32 == nullptr || inp_bf16 == nullptr || h_post_bf16 == nullptr ||
        h_res_bf16 == nullptr || hidden_dim <= 0) {
        return -1;
    }
    k_mhc_sinkhorn_and_pre_bf16<<<static_cast<unsigned int>(rows), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        streams_bf16, raw_logits_f32, rms_inv_f32, bias_f32, inp_bf16, h_post_bf16, h_res_bf16,
        rows, hidden_dim);
    return check_launch(cudaGetLastError());
}

int magi2_mhc_post_bf16(
    const uint16_t* streams_bf16,
    const uint16_t* out_bf16,
    const uint16_t* h_post_bf16,
    const uint16_t* h_res_bf16,
    uint16_t* next_streams_bf16,
    int64_t rows,
    int32_t hidden_dim,
    void* stream) {
    if (rows <= 0) return 0;
    if (streams_bf16 == nullptr || out_bf16 == nullptr || h_post_bf16 == nullptr ||
        h_res_bf16 == nullptr || next_streams_bf16 == nullptr || hidden_dim <= 0) {
        return -1;
    }
    k_mhc_post_bf16<<<static_cast<unsigned int>(rows), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        streams_bf16, out_bf16, h_post_bf16, h_res_bf16, next_streams_bf16, rows, hidden_dim);
    return check_launch(cudaGetLastError());
}

int magi2_grouped_rms_norm_bf16(
    const uint16_t* x_bf16,
    const float* weight_f32,
    uint16_t* out_bf16,
    int64_t rows,
    int32_t dim,
    int32_t num_modalities,
    int64_t mod0_end,
    int64_t mod1_end,
    float eps,
    void* stream) {
    if (rows <= 0) return 0;
    if (x_bf16 == nullptr || out_bf16 == nullptr || dim <= 0) return -1;
    k_grouped_rms_norm_bf16<<<static_cast<unsigned int>(rows), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        x_bf16, weight_f32, out_bf16, rows, dim, num_modalities, mod0_end, mod1_end, eps);
    return check_launch(cudaGetLastError());
}

int magi2_grouped_rms_norm_f32(
    const uint16_t* x_bf16,
    const float* weight_f32,
    float* out_f32,
    int64_t rows,
    int32_t num_heads,
    int32_t head_dim,
    int32_t num_modalities,
    int64_t mod0_end,
    int64_t mod1_end,
    float eps,
    void* stream) {
    if (rows <= 0 || num_heads <= 0) return 0;
    if (x_bf16 == nullptr || out_f32 == nullptr || head_dim <= 0) return -1;
    const int64_t total_items = rows * static_cast<int64_t>(num_heads);
    const int64_t blocks = (total_items + kWarpsPerBlock - 1) / kWarpsPerBlock;
    k_grouped_rms_norm_f32<<<static_cast<unsigned int>(blocks), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        x_bf16, weight_f32, out_f32, rows, num_heads, head_dim, num_modalities, mod0_end, mod1_end, eps);
    return check_launch(cudaGetLastError());
}

int magi2_partial_rope_96_128_bf16(
    const float* qk_f32,
    const float* rope_96_f32,
    uint16_t* out_bf16,
    int64_t rows,
    int32_t num_heads,
    void* stream) {
    if (rows <= 0 || num_heads <= 0) return 0;
    if (qk_f32 == nullptr || rope_96_f32 == nullptr || out_bf16 == nullptr) return -1;
    k_partial_rope_96_128_bf16<<<static_cast<unsigned int>(rows), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        qk_f32, rope_96_f32, out_bf16, rows, num_heads);
    return check_launch(cudaGetLastError());
}

int magi2_swiglu7_bf16(
    const uint16_t* gate_up_bf16,
    uint16_t* out_bf16,
    int64_t rows,
    int32_t inter_dim,
    void* stream) {
    if (rows <= 0 || inter_dim <= 0) return 0;
    if (gate_up_bf16 == nullptr || out_bf16 == nullptr) return -1;
    const int64_t total = rows * static_cast<int64_t>(inter_dim);
    const int64_t blocks = (total + kThreads - 1) / kThreads;
    k_swiglu7_bf16<<<static_cast<unsigned int>(blocks), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        gate_up_bf16, out_bf16, rows, inter_dim);
    return check_launch(cudaGetLastError());
}

int magi2_attn_sink_rescale_and_gate_bf16(
    const uint16_t* attn_seq_bf16,
    const float* lse_seq_f32,
    const float* sinks_f32,
    const float* gate_mod_f32,
    const int32_t* perm_mod_to_seq,
    uint16_t* out_mod_bf16,
    int64_t rows,
    int64_t valid_rows,
    int32_t num_heads,
    int32_t head_dim,
    int32_t apply_sink_rescale,
    void* stream) {
    if (rows <= 0) return 0;
    if (attn_seq_bf16 == nullptr || gate_mod_f32 == nullptr || out_mod_bf16 == nullptr ||
        num_heads <= 0 || head_dim <= 0) {
        return -1;
    }
    if (apply_sink_rescale != 0 && (lse_seq_f32 == nullptr || sinks_f32 == nullptr)) return -1;
    k_attn_sink_rescale_and_gate_bf16<<<static_cast<unsigned int>(rows), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        attn_seq_bf16, lse_seq_f32, sinks_f32, gate_mod_f32, perm_mod_to_seq, out_mod_bf16,
        rows, valid_rows, num_heads, head_dim, apply_sink_rescale);
    return check_launch(cudaGetLastError());
}

int magi2_preadapter_time_overwrite_bf16(
    uint16_t* hidden_bf16,
    const float* raw_t_f32,
    int64_t rows,
    int64_t valid_rows,
    int32_t wide_dim,
    void* stream) {
    if (rows <= 0) return 0;
    if (hidden_bf16 == nullptr || raw_t_f32 == nullptr || wide_dim < 64) return -1;
    const int64_t blocks = (rows + kWarpsPerBlock - 1) / kWarpsPerBlock;
    k_preadapter_time_overwrite_bf16<<<static_cast<unsigned int>(blocks), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        hidden_bf16, raw_t_f32, rows, valid_rows, wide_dim);
    return check_launch(cudaGetLastError());
}

int magi2_stream_edit_prepare_f32(
    const float* x_clean,
    const float* x_state,
    const float* r_mask,
    float sigma_i,
    float* x_tilde_out,
    float* t_tok_out,
    int64_t num_tokens,
    int32_t channels,
    void* stream) {
    if (num_tokens <= 0 || channels <= 0) return 0;
    if (x_clean == nullptr || x_state == nullptr || r_mask == nullptr ||
        x_tilde_out == nullptr || t_tok_out == nullptr) {
        return -1;
    }
    const int64_t total = num_tokens * static_cast<int64_t>(channels);
    const int64_t blocks = (total + kThreads - 1) / kThreads;
    k_stream_edit_prepare_f32<<<static_cast<unsigned int>(blocks), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        x_clean, x_state, r_mask, sigma_i, x_tilde_out, t_tok_out, num_tokens, channels);
    return check_launch(cudaGetLastError());
}

int magi2_stream_edit_advance_f32(
    const float* x_clean,
    const float* x_state,
    const float* x_tilde,
    const float* velocity,
    const float* r_mask,
    float sigma_i,
    float delta_sigma,
    float* x_next_out,
    int64_t num_tokens,
    int32_t channels,
    void* stream) {
    if (num_tokens <= 0 || channels <= 0) return 0;
    if (x_clean == nullptr || x_state == nullptr || x_tilde == nullptr ||
        velocity == nullptr || r_mask == nullptr || x_next_out == nullptr) {
        return -1;
    }
    const int64_t total = num_tokens * static_cast<int64_t>(channels);
    const int64_t blocks = (total + kThreads - 1) / kThreads;
    k_stream_edit_advance_f32<<<static_cast<unsigned int>(blocks), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        x_clean, x_state, x_tilde, velocity, r_mask, sigma_i, delta_sigma, x_next_out, num_tokens, channels);
    return check_launch(cudaGetLastError());
}

void magi2_ops_abi_sizes(
    uint32_t* out_abi_version,
    uint32_t* out_span_size,
    uint32_t* out_head_size,
    uint32_t* out_status_size,
    uint32_t* out_desc_size) {
    if (out_abi_version) *out_abi_version = MAGI_MOE_V1_ABI_VERSION;
    if (out_span_size) *out_span_size = static_cast<uint32_t>(sizeof(MagiMoeV1RowSpan));
    if (out_head_size) *out_head_size = static_cast<uint32_t>(sizeof(MagiMoeV1HeadRecord));
    if (out_status_size) *out_status_size = static_cast<uint32_t>(sizeof(MagiMoeV1DeviceStatus));
    if (out_desc_size) *out_desc_size = static_cast<uint32_t>(sizeof(MagiMoeV1Descriptor));
}

}  // extern "C"
