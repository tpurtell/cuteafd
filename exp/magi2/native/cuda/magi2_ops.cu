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
#include <string.h>

namespace {

constexpr int kThreads = 256;
constexpr int kWarpSize = 32;
constexpr int kWarpsPerBlock = kThreads / kWarpSize;
constexpr int kMhcPreMaxSmemHidden = 6144;

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t bits) {
    __nv_bfloat16_raw raw;
    raw.x = bits;
    return __bfloat162float(__nv_bfloat16(raw));
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float v) {
    __nv_bfloat16_raw raw = __float2bfloat16_rn(v);
    return raw.x;
}

__device__ __forceinline__ float2 bf16x2_word_to_f2(uint32_t w) {
    __nv_bfloat162 b2;
    memcpy(&b2, &w, sizeof(b2));
    return __bfloat1622float2(b2);
}

__device__ __forceinline__ uint32_t f2_to_bf16x2_word(float lo, float hi) {
    __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(lo, hi));
    uint32_t w = 0u;
    memcpy(&w, &b2, sizeof(w));
    return w;
}

__device__ __forceinline__ void unpack_uint4_bf16(uint4 v, float out[8]) {
    const float2 f0 = bf16x2_word_to_f2(v.x);
    const float2 f1 = bf16x2_word_to_f2(v.y);
    const float2 f2 = bf16x2_word_to_f2(v.z);
    const float2 f3 = bf16x2_word_to_f2(v.w);
    out[0] = f0.x; out[1] = f0.y;
    out[2] = f1.x; out[3] = f1.y;
    out[4] = f2.x; out[5] = f2.y;
    out[6] = f3.x; out[7] = f3.y;
}

static inline bool is_aligned_16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

static inline void clamp_modality_bounds(
    int64_t rows,
    int64_t mod0_end,
    int64_t mod1_end,
    int64_t starts[3],
    int64_t ends[3]) {
    const int64_t e0 = (mod0_end < 0) ? 0 : ((mod0_end > rows) ? rows : mod0_end);
    const int64_t e1 = (mod1_end < e0) ? e0 : ((mod1_end > rows) ? rows : mod1_end);
    starts[0] = 0;  ends[0] = e0;
    starts[1] = e0; ends[1] = e1;
    starts[2] = e1; ends[2] = rows;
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
// 1. Algebraic RMS-scale factor for 4-stream mHC (128-bit vectorized fast path!)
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
    const uint16_t* row_ptr = streams_bf16 + base;
    float acc = 0.0f;
    if (((wide_dim & 7) == 0) && ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u)) {
        const uint4* vec_ptr = reinterpret_cast<const uint4*>(row_ptr);
        const int32_t vec_dim = wide_dim >> 3;
        for (int32_t i = static_cast<int32_t>(threadIdx.x); i < vec_dim; i += kThreads) {
            const uint4 raw = vec_ptr[i];
            const float2 f0 = bf16x2_word_to_f2(raw.x);
            const float2 f1 = bf16x2_word_to_f2(raw.y);
            const float2 f2 = bf16x2_word_to_f2(raw.z);
            const float2 f3 = bf16x2_word_to_f2(raw.w);
            acc = fmaf(f0.x, f0.x, acc);
            acc = fmaf(f0.y, f0.y, acc);
            acc = fmaf(f1.x, f1.x, acc);
            acc = fmaf(f1.y, f1.y, acc);
            acc = fmaf(f2.x, f2.x, acc);
            acc = fmaf(f2.y, f2.y, acc);
            acc = fmaf(f3.x, f3.x, acc);
            acc = fmaf(f3.y, f3.y, acc);
        }
    } else {
        for (int32_t i = static_cast<int32_t>(threadIdx.x); i < wide_dim; i += kThreads) {
            const float v = bf16_bits_to_f32(row_ptr[i]);
            acc = fmaf(v, v, acc);
        }
    }
    const float total_sq = block_reduce_sum(acc, sh_sum);
    if (threadIdx.x == 0) {
        rms_inv_out[row] = rsqrtf(total_sq / static_cast<float>(wide_dim) + eps);
    }
}

// -----------------------------------------------------------------------------
// 1b. Fused single-pass mHC algebraic rms_inv + direct BF16 x FP32 N=24 GEMM
//     BM=64 rows, N=24 cols, BK=32, 256 threads (0 bank conflicts on both sh_a
//     and sh_b via stride 65/25 bijections, 6 CTAs/SM = 100% occupancy, 0 spills).
//     Reads BF16 streams ONCE (eliminating 5.69 GB FP32 cast + 2.85 GB rms_inv!).
// -----------------------------------------------------------------------------
template <bool FastVec, bool ComputeRms>
__global__ void k_mhc_rms_inv_and_proj_n24_bf16_x_f32(
    const uint16_t* __restrict__ a_bf16,
    const float* __restrict__ b_f32,
    float* __restrict__ rms_inv_out,
    float* __restrict__ c_f32,
    int64_t rows,
    int32_t wide_dim,
    float eps) {
    // Strides 65 & 25 make (a_sub*8 + a_row_loc) and (b_sub*4 + b_n) exact bijections mod 32 -> 0 bank conflicts!
    __shared__ float sh_a[32][65];
    __shared__ float sh_b[32][25];
    __shared__ float sh_sq[64][4];

    const int64_t row_block = static_cast<int64_t>(blockIdx.x) * 64LL;
    const int tid = static_cast<int>(threadIdx.x);

    const int a_row_loc = tid >> 2;  // 0..63 (only 8 rows/warp, 64B coalesced per row)
    const int a_sub = tid & 3;       // 0..3 (8 elems each = 32)
    const int64_t a_row = row_block + static_cast<int64_t>(a_row_loc);
    const bool a_valid = (a_row < rows);
    const uint16_t* a_ptr = a_valid ? (a_bf16 + a_row * static_cast<int64_t>(wide_dim)) : nullptr;

    const int b_n = tid >> 3;        // 0..23 for tid < 192 (4 cols/warp, 128B coalesced per col)
    const int b_sub = tid & 7;       // 0..7 (4 elems each = 32)
    const float* b_ptr = (tid < 192)
        ? (b_f32 + static_cast<int64_t>(b_n) * static_cast<int64_t>(wide_dim))
        : nullptr;

    const int tm = tid & 31;         // 0..31 (rows tm and tm+32)
    const int tn = tid >> 5;         // 0..7  (cols tn, tn+8, tn+16, warp-uniform broadcast)

    float acc00 = 0.0f, acc01 = 0.0f, acc02 = 0.0f;
    float acc10 = 0.0f, acc11 = 0.0f, acc12 = 0.0f;
    float row_sq = 0.0f;

    for (int32_t k0 = 0; k0 < wide_dim; k0 += 32) {
        if constexpr (FastVec) {
            if (a_valid) {
                const uint4 raw = *reinterpret_cast<const uint4*>(a_ptr + k0 + a_sub * 8);
                float v[8];
                unpack_uint4_bf16(raw, v);
                const int k_off = a_sub * 8;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    sh_a[k_off + j][a_row_loc] = v[j];
                    if constexpr (ComputeRms) {
                        row_sq = fmaf(v[j], v[j], row_sq);
                    }
                }
            } else {
                const int k_off = a_sub * 8;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    sh_a[k_off + j][a_row_loc] = 0.0f;
                }
            }
            if (tid < 192) {
                const float4 bw = *reinterpret_cast<const float4*>(b_ptr + k0 + b_sub * 4);
                const int k_off = b_sub * 4;
                sh_b[k_off + 0][b_n] = bw.x;
                sh_b[k_off + 1][b_n] = bw.y;
                sh_b[k_off + 2][b_n] = bw.z;
                sh_b[k_off + 3][b_n] = bw.w;
            }
        } else {
            const int k_off = a_sub * 8;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int32_t k_idx = k0 + k_off + j;
                float val = 0.0f;
                if (a_valid && k_idx < wide_dim) {
                    val = bf16_bits_to_f32(a_ptr[k_idx]);
                    if constexpr (ComputeRms) {
                        row_sq = fmaf(val, val, row_sq);
                    }
                }
                sh_a[k_off + j][a_row_loc] = val;
            }
            if (tid < 192) {
                const int k_off_b = b_sub * 4;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int32_t k_idx = k0 + k_off_b + j;
                    sh_b[k_off_b + j][b_n] = (k_idx < wide_dim) ? b_ptr[k_idx] : 0.0f;
                }
            }
        }
        __syncthreads();

        #pragma unroll 8
        for (int kk = 0; kk < 32; ++kk) {
            const float a0 = sh_a[kk][tm];
            const float a1 = sh_a[kk][tm + 32];
            const float b0 = sh_b[kk][tn];
            const float b1 = sh_b[kk][tn + 8];
            const float b2 = sh_b[kk][tn + 16];
            acc00 = fmaf(a0, b0, acc00);
            acc01 = fmaf(a0, b1, acc01);
            acc02 = fmaf(a0, b2, acc02);
            acc10 = fmaf(a1, b0, acc10);
            acc11 = fmaf(a1, b1, acc11);
            acc12 = fmaf(a1, b2, acc12);
        }
        __syncthreads();
    }

    const int64_t r0 = row_block + static_cast<int64_t>(tm);
    if (r0 < rows) {
        float* dst0 = c_f32 + r0 * 24LL;
        dst0[tn] = acc00;
        dst0[tn + 8] = acc01;
        dst0[tn + 16] = acc02;
    }
    const int64_t r1 = row_block + static_cast<int64_t>(tm + 32);
    if (r1 < rows) {
        float* dst1 = c_f32 + r1 * 24LL;
        dst1[tn] = acc10;
        dst1[tn + 8] = acc11;
        dst1[tn + 16] = acc12;
    }

    if constexpr (ComputeRms) {
        sh_sq[a_row_loc][a_sub] = row_sq;
        __syncthreads();
        if (tid < 64) {
            const int64_t r = row_block + static_cast<int64_t>(tid);
            if (r < rows) {
                const float total_sq =
                    (sh_sq[tid][0] + sh_sq[tid][1]) + (sh_sq[tid][2] + sh_sq[tid][3]);
                rms_inv_out[r] = rsqrtf(total_sq / static_cast<float>(wide_dim) + eps);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 1c. Direct BF16 x FP32 N=64 GEMM (attention.linear_g: [rows, 6144] -> [rows, 64])
//     BM=64, N=64, BK=32, 256 threads (4x4 float4 LDS.128 on BOTH A & B,
//     0 bank conflicts on both loads and stores, 0 spills).
// -----------------------------------------------------------------------------
template <bool FastVec>
__global__ void k_proj_n64_bf16_x_f32(
    const uint16_t* __restrict__ a_bf16,
    const float* __restrict__ b_f32,
    float* __restrict__ c_f32,
    int64_t rows,
    int32_t in_dim) {
    // 68 = 64 + 4 (16-byte aligned for float4 LDS.128, 0 bank conflicts).
    __shared__ float sh_a[32][68];
    __shared__ float sh_b[32][68];

    const int64_t row_block = static_cast<int64_t>(blockIdx.x) * 64LL;
    const int tid = static_cast<int>(threadIdx.x);

    // Every warp writes 32 consecutive rows/cols at the same k -> 0 bank conflicts!
    const int loc64 = tid & 63;      // 0..63
    const int sub4 = tid >> 6;       // 0..3 (8 K-elems each = 32)
    const int64_t a_row = row_block + static_cast<int64_t>(loc64);
    const bool a_valid = (a_row < rows);
    const uint16_t* a_ptr = a_valid ? (a_bf16 + a_row * static_cast<int64_t>(in_dim)) : nullptr;
    const float* b_ptr = b_f32 + static_cast<int64_t>(loc64) * static_cast<int64_t>(in_dim);

    // Compute mapping: 16 threads along M (4 contiguous rows each = 64) x 16 along N (4 contiguous cols = 64).
    const int tm4 = (tid & 15) * 4;  // 0, 4, ..., 60
    const int tn4 = (tid >> 4) * 4;  // 0, 4, ..., 60

    float acc[4][4] = {
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 0.0f, 0.0f},
    };

    for (int32_t k0 = 0; k0 < in_dim; k0 += 32) {
        const int k_off = sub4 * 8;
        if constexpr (FastVec) {
            if (a_valid) {
                const uint4 raw = *reinterpret_cast<const uint4*>(a_ptr + k0 + k_off);
                float v[8];
                unpack_uint4_bf16(raw, v);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    sh_a[k_off + j][loc64] = v[j];
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    sh_a[k_off + j][loc64] = 0.0f;
                }
            }
            const float4 bw0 = *reinterpret_cast<const float4*>(b_ptr + k0 + k_off);
            const float4 bw1 = *reinterpret_cast<const float4*>(b_ptr + k0 + k_off + 4);
            sh_b[k_off + 0][loc64] = bw0.x;
            sh_b[k_off + 1][loc64] = bw0.y;
            sh_b[k_off + 2][loc64] = bw0.z;
            sh_b[k_off + 3][loc64] = bw0.w;
            sh_b[k_off + 4][loc64] = bw1.x;
            sh_b[k_off + 5][loc64] = bw1.y;
            sh_b[k_off + 6][loc64] = bw1.z;
            sh_b[k_off + 7][loc64] = bw1.w;
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int32_t k_idx = k0 + k_off + j;
                sh_a[k_off + j][loc64] =
                    (a_valid && k_idx < in_dim) ? bf16_bits_to_f32(a_ptr[k_idx]) : 0.0f;
                sh_b[k_off + j][loc64] = (k_idx < in_dim) ? b_ptr[k_idx] : 0.0f;
            }
        }
        __syncthreads();

        #pragma unroll 8
        for (int kk = 0; kk < 32; ++kk) {
            const float4 av = *reinterpret_cast<const float4*>(&sh_a[kk][tm4]);
            const float4 bv = *reinterpret_cast<const float4*>(&sh_b[kk][tn4]);
            acc[0][0] = fmaf(av.x, bv.x, acc[0][0]);
            acc[0][1] = fmaf(av.x, bv.y, acc[0][1]);
            acc[0][2] = fmaf(av.x, bv.z, acc[0][2]);
            acc[0][3] = fmaf(av.x, bv.w, acc[0][3]);
            acc[1][0] = fmaf(av.y, bv.x, acc[1][0]);
            acc[1][1] = fmaf(av.y, bv.y, acc[1][1]);
            acc[1][2] = fmaf(av.y, bv.z, acc[1][2]);
            acc[1][3] = fmaf(av.y, bv.w, acc[1][3]);
            acc[2][0] = fmaf(av.z, bv.x, acc[2][0]);
            acc[2][1] = fmaf(av.z, bv.y, acc[2][1]);
            acc[2][2] = fmaf(av.z, bv.z, acc[2][2]);
            acc[2][3] = fmaf(av.z, bv.w, acc[2][3]);
            acc[3][0] = fmaf(av.w, bv.x, acc[3][0]);
            acc[3][1] = fmaf(av.w, bv.y, acc[3][1]);
            acc[3][2] = fmaf(av.w, bv.z, acc[3][2]);
            acc[3][3] = fmaf(av.w, bv.w, acc[3][3]);
        }
        __syncthreads();
    }

    const bool c_aligned_16 = ((reinterpret_cast<uintptr_t>(c_f32) & 15u) == 0u);
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int64_t row = row_block + static_cast<int64_t>(tm4 + r);
        if (row < rows) {
            float* dst = c_f32 + row * 64LL + tn4;
            if (c_aligned_16) {
                *reinterpret_cast<float4*>(dst) =
                    make_float4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
            } else {
                dst[0] = acc[r][0];
                dst[1] = acc[r][1];
                dst[2] = acc[r][2];
                dst[3] = acc[r][3];
            }
        }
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
// 2b. Fused mHC Sinkhorn-20 + 4-stream pre-mix + GroupedRMSNorm (128-bit vectorized!)
//     Eliminates [rows, hidden_dim] BF16 branch_inp write+read while preserving exact
//     BF16 rounding boundary via 12 KiB static SMEM (`hidden_dim <= 6144`).
// -----------------------------------------------------------------------------
__global__ void k_mhc_sinkhorn_pre_and_rms_norm_bf16(
    const uint16_t* __restrict__ streams_bf16,
    const float* __restrict__ raw_logits_f32,
    const float* __restrict__ rms_inv_f32,
    const float* __restrict__ bias_f32,
    const float* __restrict__ norm_weight_f32,
    uint16_t* __restrict__ norm_out_bf16,
    uint16_t* __restrict__ h_post_bf16,
    uint16_t* __restrict__ h_res_bf16,
    int64_t rows,
    int32_t hidden_dim,
    int32_t num_modalities,
    int64_t mod0_end,
    int64_t mod1_end,
    float eps) {
    __shared__ float sh_pre_w[4];
    __shared__ float sh_m[16];
    __shared__ float sh_sum[kWarpsPerBlock];
    __shared__ alignas(16) uint16_t sh_inp[kMhcPreMaxSmemHidden];

    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) return;

    const float alpha = rms_inv_f32[row];
    const int64_t logit_base = row * 24LL;

    if (threadIdx.x < 4) {
        const int i = static_cast<int>(threadIdx.x);
        const float pre_l = raw_logits_f32[logit_base + i] * alpha + bias_f32[i];
        const float post_l = raw_logits_f32[logit_base + 4 + i] * alpha + bias_f32[4 + i];
        const float s_pre = 1.0f / (1.0f + expf(-pre_l));
        const float s_post = 2.0f / (1.0f + expf(-post_l));
        const uint16_t pre_bf16 = f32_to_bf16_bits(s_pre);
        sh_pre_w[i] = bf16_bits_to_f32(pre_bf16);
        h_post_bf16[row * 4LL + i] = f32_to_bf16_bits(s_post);
    }

    if (threadIdx.x < 16) {
        const int idx = static_cast<int>(threadIdx.x);
        sh_m[idx] = raw_logits_f32[logit_base + 8 + idx] * alpha + bias_f32[8 + idx];
    }
    __syncthreads();

    if (threadIdx.x < 4) {
        constexpr float kEps = 1e-12f;
        const int r = static_cast<int>(threadIdx.x);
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

    #pragma unroll 1
    for (int iter = 0; iter < 20; ++iter) {
        constexpr float kEps = 1e-12f;
        if (threadIdx.x < 4) {
            const int c = static_cast<int>(threadIdx.x);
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
            const int r = static_cast<int>(threadIdx.x);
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
    const int32_t mod = modality_of_row(row, num_modalities, mod0_end, mod1_end);
    const float* w_ptr = (norm_weight_f32 != nullptr)
        ? (norm_weight_f32 + static_cast<int64_t>(mod) * hdim)
        : nullptr;

    const uint16_t* s0_p = streams_bf16 + s_base;
    const uint16_t* s1_p = streams_bf16 + s_base + hdim;
    const uint16_t* s2_p = streams_bf16 + s_base + 2LL * hdim;
    const uint16_t* s3_p = streams_bf16 + s_base + 3LL * hdim;
    uint16_t* o_p = norm_out_bf16 + o_base;

    const bool fast_vec =
        (hidden_dim <= kMhcPreMaxSmemHidden) &&
        ((hidden_dim & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(s0_p) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(o_p) & 15u) == 0u) &&
        (w_ptr == nullptr || ((reinterpret_cast<uintptr_t>(w_ptr) & 15u) == 0u));

    float sq = 0.0f;
    if (fast_vec) {
        const uint4* v0 = reinterpret_cast<const uint4*>(s0_p);
        const uint4* v1 = reinterpret_cast<const uint4*>(s1_p);
        const uint4* v2 = reinterpret_cast<const uint4*>(s2_p);
        const uint4* v3 = reinterpret_cast<const uint4*>(s3_p);
        uint4* sh_v = reinterpret_cast<uint4*>(sh_inp);
        const int32_t vec_dim = hidden_dim >> 3;

        for (int32_t i = static_cast<int32_t>(threadIdx.x); i < vec_dim; i += kThreads) {
            const uint4 u0 = v0[i];
            const uint4 u1 = v1[i];
            const uint4 u2 = v2[i];
            const uint4 u3 = v3[i];

            auto mix_word = [&](uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) -> uint32_t {
                const float2 f0 = bf16x2_word_to_f2(a0);
                const float2 f1 = bf16x2_word_to_f2(a1);
                const float2 f2 = bf16x2_word_to_f2(a2);
                const float2 f3 = bf16x2_word_to_f2(a3);
                const float m_lo = fmaf(w3, f3.x, fmaf(w2, f2.x, fmaf(w1, f1.x, w0 * f0.x)));
                const float m_hi = fmaf(w3, f3.y, fmaf(w2, f2.y, fmaf(w1, f1.y, w0 * f0.y)));
                const uint32_t packed = f2_to_bf16x2_word(m_lo, m_hi);
                const float2 r = bf16x2_word_to_f2(packed);
                sq = fmaf(r.x, r.x, sq);
                sq = fmaf(r.y, r.y, sq);
                return packed;
            };
            sh_v[i] = make_uint4(
                mix_word(u0.x, u1.x, u2.x, u3.x),
                mix_word(u0.y, u1.y, u2.y, u3.y),
                mix_word(u0.z, u1.z, u2.z, u3.z),
                mix_word(u0.w, u1.w, u2.w, u3.w));
        }
        const float total_sq = block_reduce_sum(sq, sh_sum);
        const float inv_rms = rsqrtf(total_sq / static_cast<float>(hidden_dim) + eps);

        uint4* o_v = reinterpret_cast<uint4*>(o_p);
        const float4* w_v = reinterpret_cast<const float4*>(w_ptr);
        for (int32_t i = static_cast<int32_t>(threadIdx.x); i < vec_dim; i += kThreads) {
            const uint4 inp_u = sh_v[i];
            const float4 w_lo = (w_v != nullptr) ? w_v[2 * i + 0] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            const float4 w_hi = (w_v != nullptr) ? w_v[2 * i + 1] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            const float2 r0 = bf16x2_word_to_f2(inp_u.x);
            const float2 r1 = bf16x2_word_to_f2(inp_u.y);
            const float2 r2 = bf16x2_word_to_f2(inp_u.z);
            const float2 r3 = bf16x2_word_to_f2(inp_u.w);
            o_v[i] = make_uint4(
                f2_to_bf16x2_word(r0.x * inv_rms * w_lo.x, r0.y * inv_rms * w_lo.y),
                f2_to_bf16x2_word(r1.x * inv_rms * w_lo.z, r1.y * inv_rms * w_lo.w),
                f2_to_bf16x2_word(r2.x * inv_rms * w_hi.x, r2.y * inv_rms * w_hi.y),
                f2_to_bf16x2_word(r3.x * inv_rms * w_hi.z, r3.y * inv_rms * w_hi.w));
        }
    } else {
        const bool use_smem = (hidden_dim <= kMhcPreMaxSmemHidden);
        for (int32_t c = static_cast<int32_t>(threadIdx.x); c < hidden_dim; c += kThreads) {
            float acc = w0 * bf16_bits_to_f32(s0_p[c]);
            acc = fmaf(w1, bf16_bits_to_f32(s1_p[c]), acc);
            acc = fmaf(w2, bf16_bits_to_f32(s2_p[c]), acc);
            acc = fmaf(w3, bf16_bits_to_f32(s3_p[c]), acc);
            const uint16_t bits = f32_to_bf16_bits(acc);
            if (use_smem) {
                sh_inp[c] = bits;
            }
            const float rv = bf16_bits_to_f32(bits);
            sq = fmaf(rv, rv, sq);
        }
        const float total_sq = block_reduce_sum(sq, sh_sum);
        const float inv_rms = rsqrtf(total_sq / static_cast<float>(hidden_dim) + eps);
        for (int32_t c = static_cast<int32_t>(threadIdx.x); c < hidden_dim; c += kThreads) {
            float rv;
            if (use_smem) {
                rv = bf16_bits_to_f32(sh_inp[c]);
            } else {
                float acc = w0 * bf16_bits_to_f32(s0_p[c]);
                acc = fmaf(w1, bf16_bits_to_f32(s1_p[c]), acc);
                acc = fmaf(w2, bf16_bits_to_f32(s2_p[c]), acc);
                acc = fmaf(w3, bf16_bits_to_f32(s3_p[c]), acc);
                rv = bf16_bits_to_f32(f32_to_bf16_bits(acc));
            }
            const float w = (w_ptr != nullptr) ? w_ptr[c] : 1.0f;
            o_p[c] = f32_to_bf16_bits(rv * inv_rms * w);
        }
    }
}

// -----------------------------------------------------------------------------
// 3. Fused mHC post (128-bit vectorized fast path, word-by-word for 0 spills!)
//    s'[t,i,c] = bf16(sum_j h_res[t,i,j]*s[t,j,c] + h_post[t,i]*out[t,c])
// -----------------------------------------------------------------------------
__device__ __forceinline__ uint32_t mhc_post_word(
    uint32_t w_s0, uint32_t w_s1, uint32_t w_s2, uint32_t w_s3, uint32_t w_ov,
    float hp, float r0, float r1, float r2, float r3) {
    const float2 s0 = bf16x2_word_to_f2(w_s0);
    const float2 s1 = bf16x2_word_to_f2(w_s1);
    const float2 s2 = bf16x2_word_to_f2(w_s2);
    const float2 s3 = bf16x2_word_to_f2(w_s3);
    const float2 ov = bf16x2_word_to_f2(w_ov);
    const float lo = fmaf(r3, s3.x, fmaf(r2, s2.x, fmaf(r1, s1.x, fmaf(r0, s0.x, hp * ov.x))));
    const float hi = fmaf(r3, s3.y, fmaf(r2, s2.y, fmaf(r1, s1.y, fmaf(r0, s0.y, hp * ov.y))));
    return f2_to_bf16x2_word(lo, hi);
}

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

    const uint16_t* s0_p = streams_bf16 + s_base;
    const uint16_t* s1_p = streams_bf16 + s_base + hdim;
    const uint16_t* s2_p = streams_bf16 + s_base + 2LL * hdim;
    const uint16_t* s3_p = streams_bf16 + s_base + 3LL * hdim;
    const uint16_t* ov_p = out_bf16 + o_base;
    uint16_t* d0_p = next_streams_bf16 + s_base;
    uint16_t* d1_p = next_streams_bf16 + s_base + hdim;
    uint16_t* d2_p = next_streams_bf16 + s_base + 2LL * hdim;
    uint16_t* d3_p = next_streams_bf16 + s_base + 3LL * hdim;

    if (((hidden_dim & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(s0_p) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(ov_p) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(d0_p) & 15u) == 0u)) {
        const uint4* v_s0 = reinterpret_cast<const uint4*>(s0_p);
        const uint4* v_s1 = reinterpret_cast<const uint4*>(s1_p);
        const uint4* v_s2 = reinterpret_cast<const uint4*>(s2_p);
        const uint4* v_s3 = reinterpret_cast<const uint4*>(s3_p);
        const uint4* v_ov = reinterpret_cast<const uint4*>(ov_p);
        uint4* v_d[4] = {
            reinterpret_cast<uint4*>(d0_p),
            reinterpret_cast<uint4*>(d1_p),
            reinterpret_cast<uint4*>(d2_p),
            reinterpret_cast<uint4*>(d3_p),
        };
        const int32_t vec_dim = hidden_dim >> 3;
        for (int32_t idx = static_cast<int32_t>(threadIdx.x); idx < vec_dim; idx += kThreads) {
            const uint4 u0 = v_s0[idx];
            const uint4 u1 = v_s1[idx];
            const uint4 u2 = v_s2[idx];
            const uint4 u3 = v_s3[idx];
            const uint4 uo = v_ov[idx];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float hp = sh_hp[i];
                const float r0 = sh_hr[i * 4 + 0];
                const float r1 = sh_hr[i * 4 + 1];
                const float r2 = sh_hr[i * 4 + 2];
                const float r3 = sh_hr[i * 4 + 3];
                v_d[i][idx] = make_uint4(
                    mhc_post_word(u0.x, u1.x, u2.x, u3.x, uo.x, hp, r0, r1, r2, r3),
                    mhc_post_word(u0.y, u1.y, u2.y, u3.y, uo.y, hp, r0, r1, r2, r3),
                    mhc_post_word(u0.z, u1.z, u2.z, u3.z, uo.z, hp, r0, r1, r2, r3),
                    mhc_post_word(u0.w, u1.w, u2.w, u3.w, uo.w, hp, r0, r1, r2, r3));
            }
        }
    } else {
        for (int32_t c = static_cast<int32_t>(threadIdx.x); c < hidden_dim; c += kThreads) {
            const float s0 = bf16_bits_to_f32(s0_p[c]);
            const float s1 = bf16_bits_to_f32(s1_p[c]);
            const float s2 = bf16_bits_to_f32(s2_p[c]);
            const float s3 = bf16_bits_to_f32(s3_p[c]);
            const float ov = bf16_bits_to_f32(ov_p[c]);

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
}

// -----------------------------------------------------------------------------
// 3b. Fused 3-way MoE combine bf16(routed + bf16(shared + specific)) + mHC post
//     Eliminates [rows, hidden_dim] branch_out write+read across all 36 MoE layers!
// -----------------------------------------------------------------------------
__device__ __forceinline__ uint32_t moe_combine3_word(uint32_t w_rt, uint32_t w_sh, uint32_t w_sp) {
    const float2 rt = bf16x2_word_to_f2(w_rt);
    const float2 sh = bf16x2_word_to_f2(w_sh);
    const float2 sp = bf16x2_word_to_f2(w_sp);
    const float2 ss = bf16x2_word_to_f2(f2_to_bf16x2_word(sh.x + sp.x, sh.y + sp.y));
    return f2_to_bf16x2_word(rt.x + ss.x, rt.y + ss.y);
}

__global__ void k_mhc_post_moe3_bf16(
    const uint16_t* __restrict__ streams_bf16,
    const uint16_t* __restrict__ routed_bf16,
    const uint16_t* __restrict__ shared_bf16,
    const uint16_t* __restrict__ specific_bf16,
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

    const uint16_t* s0_p = streams_bf16 + s_base;
    const uint16_t* s1_p = streams_bf16 + s_base + hdim;
    const uint16_t* s2_p = streams_bf16 + s_base + 2LL * hdim;
    const uint16_t* s3_p = streams_bf16 + s_base + 3LL * hdim;
    const uint16_t* rt_p = routed_bf16 + o_base;
    const uint16_t* sh_p = shared_bf16 + o_base;
    const uint16_t* sp_p = specific_bf16 + o_base;
    uint16_t* d0_p = next_streams_bf16 + s_base;
    uint16_t* d1_p = next_streams_bf16 + s_base + hdim;
    uint16_t* d2_p = next_streams_bf16 + s_base + 2LL * hdim;
    uint16_t* d3_p = next_streams_bf16 + s_base + 3LL * hdim;

    if (((hidden_dim & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(s0_p) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(rt_p) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(sh_p) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(sp_p) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(d0_p) & 15u) == 0u)) {
        const uint4* v_s0 = reinterpret_cast<const uint4*>(s0_p);
        const uint4* v_s1 = reinterpret_cast<const uint4*>(s1_p);
        const uint4* v_s2 = reinterpret_cast<const uint4*>(s2_p);
        const uint4* v_s3 = reinterpret_cast<const uint4*>(s3_p);
        const uint4* v_rt = reinterpret_cast<const uint4*>(rt_p);
        const uint4* v_sh = reinterpret_cast<const uint4*>(sh_p);
        const uint4* v_sp = reinterpret_cast<const uint4*>(sp_p);
        uint4* v_d[4] = {
            reinterpret_cast<uint4*>(d0_p),
            reinterpret_cast<uint4*>(d1_p),
            reinterpret_cast<uint4*>(d2_p),
            reinterpret_cast<uint4*>(d3_p),
        };
        const int32_t vec_dim = hidden_dim >> 3;
        for (int32_t idx = static_cast<int32_t>(threadIdx.x); idx < vec_dim; idx += kThreads) {
            const uint4 ur = v_rt[idx];
            const uint4 uh = v_sh[idx];
            const uint4 up = v_sp[idx];
            const uint4 uo = make_uint4(
                moe_combine3_word(ur.x, uh.x, up.x),
                moe_combine3_word(ur.y, uh.y, up.y),
                moe_combine3_word(ur.z, uh.z, up.z),
                moe_combine3_word(ur.w, uh.w, up.w));
            const uint4 u0 = v_s0[idx];
            const uint4 u1 = v_s1[idx];
            const uint4 u2 = v_s2[idx];
            const uint4 u3 = v_s3[idx];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float hp = sh_hp[i];
                const float r0 = sh_hr[i * 4 + 0];
                const float r1 = sh_hr[i * 4 + 1];
                const float r2 = sh_hr[i * 4 + 2];
                const float r3 = sh_hr[i * 4 + 3];
                v_d[i][idx] = make_uint4(
                    mhc_post_word(u0.x, u1.x, u2.x, u3.x, uo.x, hp, r0, r1, r2, r3),
                    mhc_post_word(u0.y, u1.y, u2.y, u3.y, uo.y, hp, r0, r1, r2, r3),
                    mhc_post_word(u0.z, u1.z, u2.z, u3.z, uo.z, hp, r0, r1, r2, r3),
                    mhc_post_word(u0.w, u1.w, u2.w, u3.w, uo.w, hp, r0, r1, r2, r3));
            }
        }
    } else {
        for (int32_t c = static_cast<int32_t>(threadIdx.x); c < hidden_dim; c += kThreads) {
            const float sh = bf16_bits_to_f32(sh_p[c]);
            const float sp = bf16_bits_to_f32(sp_p[c]);
            const float ss = bf16_bits_to_f32(f32_to_bf16_bits(sh + sp));
            const float rt = bf16_bits_to_f32(rt_p[c]);
            const float ov = bf16_bits_to_f32(f32_to_bf16_bits(rt + ss));
            const float s0 = bf16_bits_to_f32(s0_p[c]);
            const float s1 = bf16_bits_to_f32(s1_p[c]);
            const float s2 = bf16_bits_to_f32(s2_p[c]);
            const float s3 = bf16_bits_to_f32(s3_p[c]);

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
// 5b. Single-Pass Fused QKV Split + Grouped Q/K Per-Head FP32 RMSNorm +
//     inv_perm Sequence Gather + Partial 96/128 4-Axis RoPE -> BF16 + V Gather
//     1 block = 1 sequence row (256 threads = 8 warps), 1 warp/head, 64-bit coalesced
//     uint2 loads/stores, warp-shuffle RoPE pairs (partner = lane +/- 12), 0 spills!
// -----------------------------------------------------------------------------
__global__ void k_qkv_qk_norm_perm_rope_bf16(
    const uint16_t* __restrict__ qkv_mod_bf16,
    const float* __restrict__ q_norm_weight_f32,
    const float* __restrict__ k_norm_weight_f32,
    const float* __restrict__ rope_96_seq_f32,
    const int32_t* __restrict__ inv_perm_seq_to_mod,
    uint16_t* __restrict__ q_rope_seq_bf16,
    uint16_t* __restrict__ k_rope_seq_bf16,
    uint16_t* __restrict__ v_seq_bf16,
    int64_t rows,
    int32_t num_heads_q,
    int32_t num_heads_kv,
    int32_t num_modalities,
    int64_t mod0_end,
    int64_t mod1_end,
    float eps) {
    __shared__ float sh_rope[96];
    __shared__ float sh_qw[128];
    __shared__ float sh_kw[128];

    const int64_t seq_row = static_cast<int64_t>(blockIdx.x);
    if (seq_row >= rows) return;

    const int64_t mod_row = (inv_perm_seq_to_mod != nullptr)
        ? static_cast<int64_t>(inv_perm_seq_to_mod[seq_row])
        : seq_row;
    const int32_t mod = modality_of_row(mod_row, num_modalities, mod0_end, mod1_end);
    const int64_t w_off = static_cast<int64_t>(mod) * 128LL;

    if (threadIdx.x < 96) {
        sh_rope[threadIdx.x] = rope_96_seq_f32[seq_row * 96LL + threadIdx.x];
    }
    if (threadIdx.x < 128) {
        sh_qw[threadIdx.x] = (q_norm_weight_f32 != nullptr) ? q_norm_weight_f32[w_off + threadIdx.x] : 1.0f;
        sh_kw[threadIdx.x] = (k_norm_weight_f32 != nullptr) ? k_norm_weight_f32[w_off + threadIdx.x] : 1.0f;
    }
    __syncthreads();

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int d0 = lane * 4;
    const int partner = (lane < 12) ? (lane + 12) : ((lane < 24) ? (lane - 12) : lane);
    const int rope_slot = (lane < 12) ? d0 : ((lane < 24) ? (d0 - 48) : 0);

    float rs0 = 0.0f, rs1 = 0.0f, rs2 = 0.0f, rs3 = 0.0f;
    float rc0 = 1.0f, rc1 = 1.0f, rc2 = 1.0f, rc3 = 1.0f;
    if (lane < 24) {
        rs0 = sh_rope[rope_slot + 0];
        rs1 = sh_rope[rope_slot + 1];
        rs2 = sh_rope[rope_slot + 2];
        rs3 = sh_rope[rope_slot + 3];
        rc0 = sh_rope[48 + rope_slot + 0];
        rc1 = sh_rope[48 + rope_slot + 1];
        rc2 = sh_rope[48 + rope_slot + 2];
        rc3 = sh_rope[48 + rope_slot + 3];
    }

    const int32_t total_heads = num_heads_q + 2 * num_heads_kv;
    const uint16_t* qkv_row = qkv_mod_bf16 + mod_row * (static_cast<int64_t>(total_heads) * 128LL);
    uint16_t* q_row = q_rope_seq_bf16 + seq_row * (static_cast<int64_t>(num_heads_q) * 128LL);
    uint16_t* k_row = k_rope_seq_bf16 + seq_row * (static_cast<int64_t>(num_heads_kv) * 128LL);
    uint16_t* v_row = v_seq_bf16 + seq_row * (static_cast<int64_t>(num_heads_kv) * 128LL);

    const bool vec8 =
        (((reinterpret_cast<uintptr_t>(qkv_row) | reinterpret_cast<uintptr_t>(q_row) |
           reinterpret_cast<uintptr_t>(k_row) | reinterpret_cast<uintptr_t>(v_row)) & 7u) == 0u);

    auto norm_and_rope_head = [&](const uint16_t* src_h, uint16_t* dst_h, const float* sh_w) {
        float x0, x1, x2, x3;
        if (vec8) {
            const uint2 raw = reinterpret_cast<const uint2*>(src_h)[lane];
            const float2 f0 = bf16x2_word_to_f2(raw.x);
            const float2 f1 = bf16x2_word_to_f2(raw.y);
            x0 = f0.x; x1 = f0.y; x2 = f1.x; x3 = f1.y;
        } else {
            x0 = bf16_bits_to_f32(src_h[d0 + 0]);
            x1 = bf16_bits_to_f32(src_h[d0 + 1]);
            x2 = bf16_bits_to_f32(src_h[d0 + 2]);
            x3 = bf16_bits_to_f32(src_h[d0 + 3]);
        }

        const float sq = fmaf(x3, x3, fmaf(x2, x2, fmaf(x1, x1, x0 * x0)));
        const float total_sq = __shfl_sync(0xffffffffu, warp_reduce_sum(sq), 0);
        const float inv_rms = rsqrtf(total_sq * (1.0f / 128.0f) + eps);

        const float n0 = x0 * inv_rms * sh_w[d0 + 0];
        const float n1 = x1 * inv_rms * sh_w[d0 + 1];
        const float n2 = x2 * inv_rms * sh_w[d0 + 2];
        const float n3 = x3 * inv_rms * sh_w[d0 + 3];

        const float p0 = __shfl_sync(0xffffffffu, n0, partner);
        const float p1 = __shfl_sync(0xffffffffu, n1, partner);
        const float p2 = __shfl_sync(0xffffffffu, n2, partner);
        const float p3 = __shfl_sync(0xffffffffu, n3, partner);

        float o0, o1, o2, o3;
        if (lane < 12) {
            o0 = n0 * rc0 - p0 * rs0;
            o1 = n1 * rc1 - p1 * rs1;
            o2 = n2 * rc2 - p2 * rs2;
            o3 = n3 * rc3 - p3 * rs3;
        } else if (lane < 24) {
            o0 = n0 * rc0 + p0 * rs0;
            o1 = n1 * rc1 + p1 * rs1;
            o2 = n2 * rc2 + p2 * rs2;
            o3 = n3 * rc3 + p3 * rs3;
        } else {
            o0 = n0; o1 = n1; o2 = n2; o3 = n3;
        }

        if (vec8) {
            reinterpret_cast<uint2*>(dst_h)[lane] = make_uint2(
                f2_to_bf16x2_word(o0, o1),
                f2_to_bf16x2_word(o2, o3));
        } else {
            dst_h[d0 + 0] = f32_to_bf16_bits(o0);
            dst_h[d0 + 1] = f32_to_bf16_bits(o1);
            dst_h[d0 + 2] = f32_to_bf16_bits(o2);
            dst_h[d0 + 3] = f32_to_bf16_bits(o3);
        }
    };

    for (int32_t h_all = warp; h_all < total_heads; h_all += kWarpsPerBlock) {
        const uint16_t* src_h = qkv_row + static_cast<int64_t>(h_all) * 128LL;
        if (h_all < num_heads_q) {
            norm_and_rope_head(src_h, q_row + static_cast<int64_t>(h_all) * 128LL, sh_qw);
        } else if (h_all < num_heads_q + num_heads_kv) {
            const int32_t hk = h_all - num_heads_q;
            norm_and_rope_head(src_h, k_row + static_cast<int64_t>(hk) * 128LL, sh_kw);
        } else {
            const int32_t hv = h_all - num_heads_q - num_heads_kv;
            uint16_t* dst_v = v_row + static_cast<int64_t>(hv) * 128LL;
            if (vec8) {
                reinterpret_cast<uint2*>(dst_v)[lane] = reinterpret_cast<const uint2*>(src_h)[lane];
            } else {
                dst_v[d0 + 0] = src_h[d0 + 0];
                dst_v[d0 + 1] = src_h[d0 + 1];
                dst_v[d0 + 2] = src_h[d0 + 2];
                dst_v[d0 + 3] = src_h[d0 + 3];
            }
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
//    Precomputes per-head sigmoid & sink_scale once per block in SMEM + 128-bit uint4 I/O!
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
    __shared__ float sh_g_sig[128];
    __shared__ float sh_sink_scale[128];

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

    const bool use_sh = (num_heads <= 128);
    if (use_sh && !is_pad && static_cast<int32_t>(threadIdx.x) < num_heads) {
        const int32_t h = static_cast<int32_t>(threadIdx.x);
        sh_g_sig[h] = 1.0f / (1.0f + expf(-gate_mod_f32[g_base + h]));
        if (apply_sink_rescale != 0) {
            sh_sink_scale[h] = 1.0f / (1.0f + expf(sinks_f32[h] - lse_seq_f32[lse_base + h]));
        }
    }
    if (use_sh) {
        __syncthreads();
    }

    const uint16_t* in_p = attn_seq_bf16 + in_base;
    uint16_t* out_p = out_mod_bf16 + out_base;

    if (use_sh && ((head_dim & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(in_p) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(out_p) & 15u) == 0u)) {
        const int64_t vec_q = hidden_q >> 3;
        const int32_t vec_hd = head_dim >> 3;
        const uint4* v_in = reinterpret_cast<const uint4*>(in_p);
        uint4* v_out = reinterpret_cast<uint4*>(out_p);
        if (is_pad) {
            const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
            for (int64_t i = static_cast<int64_t>(threadIdx.x); i < vec_q; i += kThreads) {
                v_out[i] = zero;
            }
            return;
        }
        for (int64_t i = static_cast<int64_t>(threadIdx.x); i < vec_q; i += kThreads) {
            const int32_t h = static_cast<int32_t>(i / static_cast<int64_t>(vec_hd));
            const float g_sig = sh_g_sig[h];
            const uint4 raw = v_in[i];
            auto scale_word = [&](uint32_t w) -> uint32_t {
                float2 f = bf16x2_word_to_f2(w);
                if (apply_sink_rescale != 0) {
                    const float sc = sh_sink_scale[h];
                    f = bf16x2_word_to_f2(f2_to_bf16x2_word(f.x * sc, f.y * sc));
                }
                return f2_to_bf16x2_word(f.x * g_sig, f.y * g_sig);
            };
            v_out[i] = make_uint4(
                scale_word(raw.x),
                scale_word(raw.y),
                scale_word(raw.z),
                scale_word(raw.w));
        }
        return;
    }

    for (int64_t idx = static_cast<int64_t>(threadIdx.x); idx < hidden_q; idx += kThreads) {
        if (is_pad) {
            out_p[idx] = 0u;
            continue;
        }
        const int32_t h = static_cast<int32_t>(idx / static_cast<int64_t>(head_dim));
        float v = bf16_bits_to_f32(in_p[idx]);
        if (apply_sink_rescale != 0) {
            const float sink_scale = use_sh
                ? sh_sink_scale[h]
                : (1.0f / (1.0f + expf(sinks_f32[h] - lse_seq_f32[lse_base + h])));
            v = bf16_bits_to_f32(f32_to_bf16_bits(v * sink_scale));
        }
        const float g_sig = use_sh ? sh_g_sig[h] : (1.0f / (1.0f + expf(-gate_mod_f32[g_base + h])));
        out_p[idx] = f32_to_bf16_bits(v * g_sig);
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

int magi2_mhc_rms_inv_and_proj_bf16_x_f32(
    const uint16_t* streams_bf16,
    const float* weight_f32,
    float* rms_inv_out,
    float* logits_out_f32,
    int64_t rows,
    int32_t wide_dim,
    int32_t num_modalities,
    int64_t mod0_end,
    int64_t mod1_end,
    float eps,
    void* stream) {
    if (rows <= 0) return 0;
    if (streams_bf16 == nullptr || weight_f32 == nullptr || logits_out_f32 == nullptr ||
        wide_dim <= 0 || (num_modalities != 1 && num_modalities != 3)) {
        return -1;
    }
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    auto launch_seg = [&](const uint16_t* a_ptr, const float* b_ptr, float* rms_ptr, float* c_ptr, int64_t seg_rows) -> int {
        if (seg_rows <= 0) return 0;
        const unsigned int blocks = static_cast<unsigned int>((seg_rows + 63LL) / 64LL);
        const bool fast_vec = ((wide_dim & 31) == 0) && is_aligned_16(a_ptr) && is_aligned_16(b_ptr);
        if (rms_ptr != nullptr) {
            if (fast_vec) {
                k_mhc_rms_inv_and_proj_n24_bf16_x_f32<true, true><<<blocks, kThreads, 0, cu_stream>>>(
                    a_ptr, b_ptr, rms_ptr, c_ptr, seg_rows, wide_dim, eps);
            } else {
                k_mhc_rms_inv_and_proj_n24_bf16_x_f32<false, true><<<blocks, kThreads, 0, cu_stream>>>(
                    a_ptr, b_ptr, rms_ptr, c_ptr, seg_rows, wide_dim, eps);
            }
        } else {
            if (fast_vec) {
                k_mhc_rms_inv_and_proj_n24_bf16_x_f32<true, false><<<blocks, kThreads, 0, cu_stream>>>(
                    a_ptr, b_ptr, nullptr, c_ptr, seg_rows, wide_dim, eps);
            } else {
                k_mhc_rms_inv_and_proj_n24_bf16_x_f32<false, false><<<blocks, kThreads, 0, cu_stream>>>(
                    a_ptr, b_ptr, nullptr, c_ptr, seg_rows, wide_dim, eps);
            }
        }
        return check_launch(cudaGetLastError());
    };

    if (num_modalities == 1) {
        return launch_seg(streams_bf16, weight_f32, rms_inv_out, logits_out_f32, rows);
    }
    int64_t starts[3], ends[3];
    clamp_modality_bounds(rows, mod0_end, mod1_end, starts, ends);
    const int64_t k64 = static_cast<int64_t>(wide_dim);
    const int64_t w_stride = 24LL * k64;
    for (int m = 0; m < 3; ++m) {
        const int64_t seg = ends[m] - starts[m];
        if (seg <= 0) continue;
        const int rc = launch_seg(
            streams_bf16 + starts[m] * k64,
            weight_f32 + static_cast<int64_t>(m) * w_stride,
            (rms_inv_out != nullptr) ? (rms_inv_out + starts[m]) : nullptr,
            logits_out_f32 + starts[m] * 24LL,
            seg);
        if (rc != 0) return rc;
    }
    return 0;
}

int magi2_grouped_bf16_x_f32_n64(
    const uint16_t* x_bf16,
    const float* weight_f32,
    float* out_f32,
    int64_t rows,
    int32_t in_dim,
    int32_t num_modalities,
    int64_t mod0_end,
    int64_t mod1_end,
    void* stream) {
    if (rows <= 0) return 0;
    if (x_bf16 == nullptr || weight_f32 == nullptr || out_f32 == nullptr ||
        in_dim <= 0 || (num_modalities != 1 && num_modalities != 3)) {
        return -1;
    }
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    auto launch_seg = [&](const uint16_t* a_ptr, const float* b_ptr, float* c_ptr, int64_t seg_rows) -> int {
        if (seg_rows <= 0) return 0;
        const unsigned int blocks = static_cast<unsigned int>((seg_rows + 63LL) / 64LL);
        const bool fast_vec = ((in_dim & 31) == 0) && is_aligned_16(a_ptr) && is_aligned_16(b_ptr);
        if (fast_vec) {
            k_proj_n64_bf16_x_f32<true><<<blocks, kThreads, 0, cu_stream>>>(
                a_ptr, b_ptr, c_ptr, seg_rows, in_dim);
        } else {
            k_proj_n64_bf16_x_f32<false><<<blocks, kThreads, 0, cu_stream>>>(
                a_ptr, b_ptr, c_ptr, seg_rows, in_dim);
        }
        return check_launch(cudaGetLastError());
    };

    if (num_modalities == 1) {
        return launch_seg(x_bf16, weight_f32, out_f32, rows);
    }
    int64_t starts[3], ends[3];
    clamp_modality_bounds(rows, mod0_end, mod1_end, starts, ends);
    const int64_t k64 = static_cast<int64_t>(in_dim);
    const int64_t w_stride = 64LL * k64;
    for (int m = 0; m < 3; ++m) {
        const int64_t seg = ends[m] - starts[m];
        if (seg <= 0) continue;
        const int rc = launch_seg(
            x_bf16 + starts[m] * k64,
            weight_f32 + static_cast<int64_t>(m) * w_stride,
            out_f32 + starts[m] * 64LL,
            seg);
        if (rc != 0) return rc;
    }
    return 0;
}

int magi2_mhc_sinkhorn_pre_and_rms_norm_bf16(
    const uint16_t* streams_bf16,
    const float* raw_logits_f32,
    const float* rms_inv_f32,
    const float* bias_f32,
    const float* norm_weight_f32,
    uint16_t* norm_out_bf16,
    uint16_t* h_post_bf16,
    uint16_t* h_res_bf16,
    int64_t rows,
    int32_t hidden_dim,
    int32_t num_modalities,
    int64_t mod0_end,
    int64_t mod1_end,
    float eps,
    void* stream) {
    if (rows <= 0) return 0;
    if (streams_bf16 == nullptr || raw_logits_f32 == nullptr || rms_inv_f32 == nullptr ||
        bias_f32 == nullptr || norm_out_bf16 == nullptr || h_post_bf16 == nullptr ||
        h_res_bf16 == nullptr || hidden_dim <= 0) {
        return -1;
    }
    k_mhc_sinkhorn_pre_and_rms_norm_bf16<<<static_cast<unsigned int>(rows), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        streams_bf16, raw_logits_f32, rms_inv_f32, bias_f32, norm_weight_f32, norm_out_bf16,
        h_post_bf16, h_res_bf16, rows, hidden_dim, num_modalities, mod0_end, mod1_end, eps);
    return check_launch(cudaGetLastError());
}

int magi2_mhc_post_moe3_bf16(
    const uint16_t* streams_bf16,
    const uint16_t* routed_bf16,
    const uint16_t* shared_bf16,
    const uint16_t* specific_bf16,
    const uint16_t* h_post_bf16,
    const uint16_t* h_res_bf16,
    uint16_t* next_streams_bf16,
    int64_t rows,
    int32_t hidden_dim,
    void* stream) {
    if (rows <= 0) return 0;
    if (streams_bf16 == nullptr || routed_bf16 == nullptr || shared_bf16 == nullptr ||
        specific_bf16 == nullptr || h_post_bf16 == nullptr || h_res_bf16 == nullptr ||
        next_streams_bf16 == nullptr || hidden_dim <= 0) {
        return -1;
    }
    k_mhc_post_moe3_bf16<<<static_cast<unsigned int>(rows), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        streams_bf16, routed_bf16, shared_bf16, specific_bf16, h_post_bf16, h_res_bf16,
        next_streams_bf16, rows, hidden_dim);
    return check_launch(cudaGetLastError());
}

int magi2_qkv_qk_norm_perm_rope_bf16(
    const uint16_t* qkv_mod_bf16,
    const float* q_norm_weight_f32,
    const float* k_norm_weight_f32,
    const float* rope_96_seq_f32,
    const int32_t* inv_perm_seq_to_mod,
    uint16_t* q_rope_seq_bf16,
    uint16_t* k_rope_seq_bf16,
    uint16_t* v_seq_bf16,
    int64_t rows,
    int32_t num_heads_q,
    int32_t num_heads_kv,
    int32_t num_modalities,
    int64_t mod0_end,
    int64_t mod1_end,
    float eps,
    void* stream) {
    if (rows <= 0 || num_heads_q <= 0 || num_heads_kv <= 0) return 0;
    if (qkv_mod_bf16 == nullptr || rope_96_seq_f32 == nullptr ||
        q_rope_seq_bf16 == nullptr || k_rope_seq_bf16 == nullptr || v_seq_bf16 == nullptr) {
        return -1;
    }
    k_qkv_qk_norm_perm_rope_bf16<<<static_cast<unsigned int>(rows), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        qkv_mod_bf16, q_norm_weight_f32, k_norm_weight_f32, rope_96_seq_f32, inv_perm_seq_to_mod,
        q_rope_seq_bf16, k_rope_seq_bf16, v_seq_bf16, rows, num_heads_q, num_heads_kv,
        num_modalities, mod0_end, mod1_end, eps);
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
