/*
 * Blackwell SM120 / SM121 Quantized Q/K/V Transport & SageAttention2++ / FP4 Kernels.
 *
 * Strictly isolated under `exp/magi2/native/cuda/`.
 * Design invariants:
 *   - 100% 64-bit int64_t element indexing for all `seq * heads * head_dim` offsets.
 *   - Zero register/local-memory spills (`0 bytes stack frame, 0 bytes spill stores/loads`).
 *   - Exact IEEE FP8 E4M3FN conversion via `<cuda_fp8.h>` and exact RNE-sat E2M1 / UE4M3FN
 *     with FP32 device division (matching `oracle-div.patch` midpoint discipline).
 *   - Deterministic zeroing of padding rows `row >= valid_rows`.
 */
#include "magi2_quant_attn.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int kThreads = 256;
constexpr int kWarpSize = 32;
constexpr int kWarpsPerBlock = kThreads / kWarpSize;
constexpr float kNvfp4MinOuterD = 1.17549435e-38f;  // 2^-126 exact FP32 min normal

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t bits) {
    __nv_bfloat16_raw raw;
    raw.x = bits;
    return __bfloat162float(__nv_bfloat16(raw));
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float v) {
    __nv_bfloat16_raw raw = __float2bfloat16_rn(v);
    return raw.x;
}

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3_sat(float v) {
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ uint8_t f32_to_ue4m3_rne_sat(float v) {
    if (!(v > 0.0f)) {
        return 0u;
    }
    const float clamped = fminf(v, 448.0f);
    const uint8_t raw = static_cast<uint8_t>(
        __nv_cvt_float_to_fp8(clamped, __NV_SATFINITE, __NV_E4M3));
    return static_cast<uint8_t>(raw & 0x7Fu);
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t bits) {
    const __half_raw h = __nv_cvt_fp8_to_halfraw(
        static_cast<__nv_fp8_storage_t>(bits), __NV_E4M3);
    return __half2float(__half(h));
}

__device__ __forceinline__ uint8_t f32_to_e2m1_rne_sat(float x) {
    const uint8_t sign = (signbit(x) != 0) ? 8u : 0u;
    const float a = fminf(fabsf(x), 6.0f);
    // Exact tie-to-even midpoints of [0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    uint8_t code;
    if (a <= 0.25f) {
        code = 0u;
    } else if (a < 0.75f) {
        code = 1u;
    } else if (a <= 1.25f) {
        code = 2u;
    } else if (a < 1.75f) {
        code = 3u;
    } else if (a <= 2.5f) {
        code = 4u;
    } else if (a < 3.5f) {
        code = 5u;
    } else if (a <= 5.0f) {
        code = 6u;
    } else {
        code = 7u;
    }
    return (code == 0u) ? 0u : static_cast<uint8_t>(sign | code);
}

__device__ __forceinline__ float e2m1_to_f32(uint8_t nib) {
    const uint8_t q = nib & 0x0Fu;
    const uint8_t m = q & 7u;
    float mag;
    if (m == 0u) {
        mag = 0.0f;
    } else if (m == 1u) {
        mag = 0.5f;
    } else if (m == 2u) {
        mag = 1.0f;
    } else if (m == 3u) {
        mag = 1.5f;
    } else if (m == 4u) {
        mag = 2.0f;
    } else if (m == 5u) {
        mag = 3.0f;
    } else if (m == 6u) {
        mag = 4.0f;
    } else {
        mag = 6.0f;
    }
    return ((q & 8u) != 0u) ? -mag : mag;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_allreduce_max(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, offset));
    }
    return val;
}

__device__ __forceinline__ float halfwarp_allreduce_max(float val) {
    #pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, offset));
    }
    return val;
}

// -----------------------------------------------------------------------------
// 1. Smooth-K Per-Head Channel Mean: mean[h, d] = (1/valid) * sum_t K[t, h, d]
// -----------------------------------------------------------------------------
__global__ void k_smooth_k_mean_bf16(
    const uint16_t* __restrict__ k_bf16,
    float* __restrict__ k_mean_f32,
    int64_t valid_rows,
    int32_t num_heads,
    int32_t head_dim) {
    __shared__ float sh_sum[kWarpsPerBlock];
    const int64_t hd_idx = static_cast<int64_t>(blockIdx.x);
    const int64_t total_hd = static_cast<int64_t>(num_heads) * static_cast<int64_t>(head_dim);
    if (hd_idx >= total_hd) return;

    const int64_t row_stride = total_hd;
    float acc = 0.0f;
    for (int64_t r = static_cast<int64_t>(threadIdx.x); r < valid_rows; r += kThreads) {
        acc += bf16_bits_to_f32(k_bf16[r * row_stride + hd_idx]);
    }

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        sh_sum[warp] = acc;
    }
    __syncthreads();

    if (warp == 0) {
        float wsum = (lane < kWarpsPerBlock) ? sh_sum[lane] : 0.0f;
        wsum = warp_reduce_sum(wsum);
        if (lane == 0) {
            k_mean_f32[hd_idx] = (valid_rows > 0) ? (wsum / static_cast<float>(valid_rows)) : 0.0f;
        }
    }
}

// -----------------------------------------------------------------------------
// 2. FP8 E4M3FN Per-Block Q/K/V Quantize & Pack (optional Smooth-K subtraction)
//    1 warp per (row, head, block) -> zero spills, 64-bit indexed!
// -----------------------------------------------------------------------------
__global__ void k_quant_qkv_fp8_e4m3_bf16(
    const uint16_t* __restrict__ src_bf16,
    const float* __restrict__ channel_mean_f32,
    uint8_t* __restrict__ dst_fp8,
    float* __restrict__ scales_f32,
    int64_t rows,
    int64_t valid_rows,
    int32_t num_heads,
    int32_t head_dim,
    int32_t block_size) {
    const int32_t blocks_per_head = head_dim / block_size;
    const int64_t total_items =
        rows * static_cast<int64_t>(num_heads) * static_cast<int64_t>(blocks_per_head);
    const int64_t item =
        static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(kWarpsPerBlock) +
        static_cast<int64_t>(threadIdx.x >> 5);
    if (item >= total_items) return;

    const int lane = threadIdx.x & 31;
    const int64_t row_head = item / static_cast<int64_t>(blocks_per_head);
    const int32_t blk = static_cast<int32_t>(item - row_head * static_cast<int64_t>(blocks_per_head));
    const int64_t row = row_head / static_cast<int64_t>(num_heads);
    const int32_t h = static_cast<int32_t>(row_head - row * static_cast<int64_t>(num_heads));

    const int32_t d_start = blk * block_size;
    const int64_t elem_base = row_head * static_cast<int64_t>(head_dim) + static_cast<int64_t>(d_start);
    const int64_t mean_base = static_cast<int64_t>(h) * static_cast<int64_t>(head_dim) + static_cast<int64_t>(d_start);

    if (row >= valid_rows) {
        if (lane == 0) {
            scales_f32[item] = 0.0f;
        }
        for (int32_t i = lane; i < block_size; i += kWarpSize) {
            dst_fp8[elem_base + static_cast<int64_t>(i)] = 0u;
        }
        return;
    }

    float max_abs = 0.0f;
    for (int32_t i = lane; i < block_size; i += kWarpSize) {
        float v = bf16_bits_to_f32(src_bf16[elem_base + static_cast<int64_t>(i)]);
        if (channel_mean_f32 != nullptr) {
            v -= channel_mean_f32[mean_base + static_cast<int64_t>(i)];
        }
        max_abs = fmaxf(max_abs, fabsf(v));
    }
    max_abs = warp_allreduce_max(max_abs);

    const float scale = max_abs / 448.0f;
    if (lane == 0) {
        scales_f32[item] = scale;
    }

    if (scale == 0.0f) {
        for (int32_t i = lane; i < block_size; i += kWarpSize) {
            dst_fp8[elem_base + static_cast<int64_t>(i)] = 0u;
        }
        return;
    }

    for (int32_t i = lane; i < block_size; i += kWarpSize) {
        float v = bf16_bits_to_f32(src_bf16[elem_base + static_cast<int64_t>(i)]);
        if (channel_mean_f32 != nullptr) {
            v -= channel_mean_f32[mean_base + static_cast<int64_t>(i)];
        }
        dst_fp8[elem_base + static_cast<int64_t>(i)] = f32_to_fp8_e4m3_sat(v / scale);
    }
}

// -----------------------------------------------------------------------------
// 3. FP8 E4M3FN Per-Block Q/K/V Dequantize & Unpack (optional Smooth-K restore)
// -----------------------------------------------------------------------------
__global__ void k_dequant_qkv_fp8_e4m3_bf16(
    const uint8_t* __restrict__ src_fp8,
    const float* __restrict__ scales_f32,
    const float* __restrict__ channel_mean_f32,
    uint16_t* __restrict__ dst_bf16,
    int64_t rows,
    int64_t valid_rows,
    int32_t num_heads,
    int32_t head_dim,
    int32_t block_size) {
    const int64_t total = rows * static_cast<int64_t>(num_heads) * static_cast<int64_t>(head_dim);
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(kThreads) + threadIdx.x;
    if (idx >= total) return;

    const int64_t row_head = idx / static_cast<int64_t>(head_dim);
    const int32_t d = static_cast<int32_t>(idx - row_head * static_cast<int64_t>(head_dim));
    const int64_t row = row_head / static_cast<int64_t>(num_heads);
    if (row >= valid_rows) {
        dst_bf16[idx] = 0u;
        return;
    }

    const int32_t h = static_cast<int32_t>(row_head - row * static_cast<int64_t>(num_heads));
    const int32_t blocks_per_head = head_dim / block_size;
    const int32_t blk = d / block_size;
    const int64_t scale_idx = row_head * static_cast<int64_t>(blocks_per_head) + static_cast<int64_t>(blk);

    float v = fp8_e4m3_to_f32(src_fp8[idx]) * scales_f32[scale_idx];
    if (channel_mean_f32 != nullptr) {
        v += channel_mean_f32[static_cast<int64_t>(h) * static_cast<int64_t>(head_dim) + static_cast<int64_t>(d)];
    }
    dst_bf16[idx] = f32_to_bf16_bits(v);
}

// -----------------------------------------------------------------------------
// 4. Blackwell NVFP4 (E2M1 + UE4M3 block-16 + per-head FP32 outer d) Pack
//    1 warp per (row, head); 2 half-warps pack two 16-elem groups per iteration!
// -----------------------------------------------------------------------------
__global__ void k_quant_qkv_nvfp4_bf16(
    const uint16_t* __restrict__ src_bf16,
    const float* __restrict__ channel_mean_f32,
    uint8_t* __restrict__ dst_nvfp4,
    uint8_t* __restrict__ block_scales_ue4m3,
    float* __restrict__ outer_scales_f32,
    int64_t rows,
    int64_t valid_rows,
    int32_t num_heads,
    int32_t head_dim) {
    const int64_t total_items = rows * static_cast<int64_t>(num_heads);
    const int64_t item =
        static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(kWarpsPerBlock) +
        static_cast<int64_t>(threadIdx.x >> 5);
    if (item >= total_items) return;

    const int lane = threadIdx.x & 31;
    const int half = lane >> 4;
    const int sub_lane = lane & 15;
    const int64_t row = item / static_cast<int64_t>(num_heads);
    const int32_t h = static_cast<int32_t>(item - row * static_cast<int64_t>(num_heads));

    const int32_t num_groups = head_dim >> 4;
    const int64_t elem_base = item * static_cast<int64_t>(head_dim);
    const int64_t q_base = item * static_cast<int64_t>(head_dim >> 1);
    const int64_t s_base = item * static_cast<int64_t>(num_groups);
    const int64_t mean_base = static_cast<int64_t>(h) * static_cast<int64_t>(head_dim);

    if (row >= valid_rows) {
        if (lane == 0) {
            outer_scales_f32[item] = 0.0f;
        }
        for (int32_t g = lane; g < num_groups; g += kWarpSize) {
            block_scales_ue4m3[s_base + static_cast<int64_t>(g)] = 0u;
        }
        const int32_t half_dim = head_dim >> 1;
        for (int32_t b = lane; b < half_dim; b += kWarpSize) {
            dst_nvfp4[q_base + static_cast<int64_t>(b)] = 0u;
        }
        return;
    }

    // Pass 1: row-head maxabs -> outer multiplier d = max(row_max / 2688, 2^-126)
    float row_max = 0.0f;
    for (int32_t d = lane; d < head_dim; d += kWarpSize) {
        float v = bf16_bits_to_f32(src_bf16[elem_base + static_cast<int64_t>(d)]);
        if (channel_mean_f32 != nullptr) {
            v -= channel_mean_f32[mean_base + static_cast<int64_t>(d)];
        }
        row_max = fmaxf(row_max, fabsf(v));
    }
    row_max = warp_allreduce_max(row_max);
    const float d_outer = fmaxf(row_max / 2688.0f, kNvfp4MinOuterD);
    if (lane == 0) {
        outer_scales_f32[item] = d_outer;
    }

    // Pass 2: block-16 UE4M3 scale + E2M1 nibble packing (2 groups per warp step)
    for (int32_t g_pair = 0; g_pair < num_groups; g_pair += 2) {
        const int32_t g = g_pair + half;
        const bool active = (g < num_groups);
        float v = 0.0f;
        if (active) {
            const int32_t d = (g << 4) + sub_lane;
            v = bf16_bits_to_f32(src_bf16[elem_base + static_cast<int64_t>(d)]);
            if (channel_mean_f32 != nullptr) {
                v -= channel_mean_f32[mean_base + static_cast<int64_t>(d)];
            }
        }
        const float bmax = halfwarp_allreduce_max(fabsf(v));
        const float s_raw = fminf((bmax / d_outer) / 6.0f, 448.0f);
        const uint8_t s_byte = f32_to_ue4m3_rne_sat(s_raw);
        const float s_val = fp8_e4m3_to_f32(s_byte);
        const uint32_t nib = (active && s_byte != 0u && s_val > 0.0f)
            ? static_cast<uint32_t>(f32_to_e2m1_rne_sat((v / d_outer) / s_val))
            : 0u;
        const uint32_t odd_nib = __shfl_down_sync(0xffffffffu, nib, 1);

        if (active) {
            if (sub_lane == 0) {
                block_scales_ue4m3[s_base + static_cast<int64_t>(g)] = s_byte;
            }
            if ((sub_lane & 1) == 0) {
                const int64_t byte_off = static_cast<int64_t>(g) * 8LL + static_cast<int64_t>(sub_lane >> 1);
                dst_nvfp4[q_base + byte_off] = static_cast<uint8_t>(nib | (odd_nib << 4));
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 5. Blackwell NVFP4 Q/K/V Dequantize & Unpack -> BF16
//    1 thread unpacks 1 byte (2 elements: even low nibble, odd high nibble).
// -----------------------------------------------------------------------------
__global__ void k_dequant_qkv_nvfp4_bf16(
    const uint8_t* __restrict__ src_nvfp4,
    const uint8_t* __restrict__ block_scales_ue4m3,
    const float* __restrict__ outer_scales_f32,
    const float* __restrict__ channel_mean_f32,
    uint16_t* __restrict__ dst_bf16,
    int64_t rows,
    int64_t valid_rows,
    int32_t num_heads,
    int32_t head_dim) {
    const int32_t half_dim = head_dim >> 1;
    const int64_t total_bytes =
        rows * static_cast<int64_t>(num_heads) * static_cast<int64_t>(half_dim);
    const int64_t b_idx =
        static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(kThreads) + threadIdx.x;
    if (b_idx >= total_bytes) return;

    const int64_t row_head = b_idx / static_cast<int64_t>(half_dim);
    const int32_t byte_in_head = static_cast<int32_t>(b_idx - row_head * static_cast<int64_t>(half_dim));
    const int64_t row = row_head / static_cast<int64_t>(num_heads);
    const int64_t out_even = b_idx * 2LL;

    if (row >= valid_rows) {
        dst_bf16[out_even] = 0u;
        dst_bf16[out_even + 1LL] = 0u;
        return;
    }

    const int32_t h = static_cast<int32_t>(row_head - row * static_cast<int64_t>(num_heads));
    const int32_t d_even = byte_in_head << 1;
    const int32_t g = d_even >> 4;
    const int32_t num_groups = head_dim >> 4;

    const float d_outer = outer_scales_f32[row_head];
    const uint8_t s_byte = block_scales_ue4m3[row_head * static_cast<int64_t>(num_groups) + static_cast<int64_t>(g)];
    const float factor = d_outer * fp8_e4m3_to_f32(s_byte);
    const uint8_t packed = src_nvfp4[b_idx];

    float v0 = e2m1_to_f32(packed & 0x0Fu) * factor;
    float v1 = e2m1_to_f32(packed >> 4) * factor;
    if (channel_mean_f32 != nullptr) {
        const int64_t mean_base = static_cast<int64_t>(h) * static_cast<int64_t>(head_dim) + static_cast<int64_t>(d_even);
        v0 += channel_mean_f32[mean_base];
        v1 += channel_mean_f32[mean_base + 1LL];
    }
    dst_bf16[out_even] = f32_to_bf16_bits(v0);
    dst_bf16[out_even + 1LL] = f32_to_bf16_bits(v1);
}

// -----------------------------------------------------------------------------
// 6. Smooth-K Exact Attention Sink Shift:
//    sinks_eff[t, h_q] = sinks[h_q] - (Q[t, h_q] . k_mean[h_q / group]) / sqrt(head_dim)
// -----------------------------------------------------------------------------
__global__ void k_quant_attn_sink_shift_f32(
    const uint16_t* __restrict__ q_bf16,
    const float* __restrict__ k_mean_f32,
    const float* __restrict__ sinks_f32,
    float* __restrict__ sinks_eff_f32,
    int64_t rows,
    int64_t valid_rows,
    int32_t num_heads_q,
    int32_t group_size,
    int32_t head_dim) {
    const int64_t total_items = rows * static_cast<int64_t>(num_heads_q);
    const int64_t item =
        static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(kWarpsPerBlock) +
        static_cast<int64_t>(threadIdx.x >> 5);
    if (item >= total_items) return;

    const int lane = threadIdx.x & 31;
    const int64_t row = item / static_cast<int64_t>(num_heads_q);
    if (row >= valid_rows) {
        if (lane == 0) {
            sinks_eff_f32[item] = 0.0f;
        }
        return;
    }

    const int32_t hq = static_cast<int32_t>(item - row * static_cast<int64_t>(num_heads_q));
    const int32_t hkv = hq / group_size;
    const int64_t q_base = item * static_cast<int64_t>(head_dim);
    const int64_t km_base = static_cast<int64_t>(hkv) * static_cast<int64_t>(head_dim);

    float dot = 0.0f;
    for (int32_t d = lane; d < head_dim; d += kWarpSize) {
        dot = fmaf(
            bf16_bits_to_f32(q_bf16[q_base + static_cast<int64_t>(d)]),
            k_mean_f32[km_base + static_cast<int64_t>(d)],
            dot);
    }
    dot = warp_reduce_sum(dot);
    if (lane == 0) {
        sinks_eff_f32[item] = sinks_f32[hq] - dot * rsqrtf(static_cast<float>(head_dim));
    }
}

static inline int check_launch(cudaError_t err) {
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

}  // namespace

extern "C" {

int magi2_smooth_k_mean_bf16(
    const uint16_t* k_bf16,
    float* k_mean_f32,
    int64_t rows,
    int64_t valid_rows,
    int32_t num_heads,
    int32_t head_dim,
    void* stream) {
    if (rows < 0 || valid_rows < 0 || valid_rows > rows || num_heads <= 0 || head_dim <= 0) {
        return -1;
    }
    if (k_bf16 == nullptr || k_mean_f32 == nullptr) {
        return -1;
    }
    const int64_t blocks = static_cast<int64_t>(num_heads) * static_cast<int64_t>(head_dim);
    k_smooth_k_mean_bf16<<<static_cast<unsigned int>(blocks), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        k_bf16, k_mean_f32, valid_rows, num_heads, head_dim);
    return check_launch(cudaGetLastError());
}

int magi2_quant_qkv_fp8_e4m3_bf16(
    const uint16_t* src_bf16,
    const float* channel_mean_f32,
    uint8_t* dst_fp8,
    float* scales_f32,
    int64_t rows,
    int64_t valid_rows,
    int32_t num_heads,
    int32_t head_dim,
    int32_t block_size,
    void* stream) {
    if (rows == 0) return 0;
    if (rows < 0 || valid_rows < 0 || valid_rows > rows || num_heads <= 0 || head_dim <= 0 ||
        block_size <= 0 || (head_dim % block_size) != 0) {
        return -1;
    }
    if (src_bf16 == nullptr || dst_fp8 == nullptr || scales_f32 == nullptr) {
        return -1;
    }
    const int32_t blocks_per_head = head_dim / block_size;
    const int64_t total_items =
        rows * static_cast<int64_t>(num_heads) * static_cast<int64_t>(blocks_per_head);
    const int64_t grid = (total_items + kWarpsPerBlock - 1) / kWarpsPerBlock;
    k_quant_qkv_fp8_e4m3_bf16<<<static_cast<unsigned int>(grid), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        src_bf16, channel_mean_f32, dst_fp8, scales_f32, rows, valid_rows, num_heads, head_dim, block_size);
    return check_launch(cudaGetLastError());
}

int magi2_dequant_qkv_fp8_e4m3_bf16(
    const uint8_t* src_fp8,
    const float* scales_f32,
    const float* channel_mean_f32,
    uint16_t* dst_bf16,
    int64_t rows,
    int64_t valid_rows,
    int32_t num_heads,
    int32_t head_dim,
    int32_t block_size,
    void* stream) {
    if (rows == 0) return 0;
    if (rows < 0 || valid_rows < 0 || valid_rows > rows || num_heads <= 0 || head_dim <= 0 ||
        block_size <= 0 || (head_dim % block_size) != 0) {
        return -1;
    }
    if (src_fp8 == nullptr || scales_f32 == nullptr || dst_bf16 == nullptr) {
        return -1;
    }
    const int64_t total = rows * static_cast<int64_t>(num_heads) * static_cast<int64_t>(head_dim);
    const int64_t grid = (total + kThreads - 1) / kThreads;
    k_dequant_qkv_fp8_e4m3_bf16<<<static_cast<unsigned int>(grid), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        src_fp8, scales_f32, channel_mean_f32, dst_bf16, rows, valid_rows, num_heads, head_dim, block_size);
    return check_launch(cudaGetLastError());
}

int magi2_quant_qkv_nvfp4_bf16(
    const uint16_t* src_bf16,
    const float* channel_mean_f32,
    uint8_t* dst_nvfp4,
    uint8_t* block_scales_ue4m3,
    float* outer_scales_f32,
    int64_t rows,
    int64_t valid_rows,
    int32_t num_heads,
    int32_t head_dim,
    void* stream) {
    if (rows == 0) return 0;
    if (rows < 0 || valid_rows < 0 || valid_rows > rows || num_heads <= 0 || head_dim <= 0 ||
        (head_dim % 16) != 0) {
        return -1;
    }
    if (src_bf16 == nullptr || dst_nvfp4 == nullptr || block_scales_ue4m3 == nullptr ||
        outer_scales_f32 == nullptr) {
        return -1;
    }
    const int64_t total_items = rows * static_cast<int64_t>(num_heads);
    const int64_t grid = (total_items + kWarpsPerBlock - 1) / kWarpsPerBlock;
    k_quant_qkv_nvfp4_bf16<<<static_cast<unsigned int>(grid), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        src_bf16, channel_mean_f32, dst_nvfp4, block_scales_ue4m3, outer_scales_f32,
        rows, valid_rows, num_heads, head_dim);
    return check_launch(cudaGetLastError());
}

int magi2_dequant_qkv_nvfp4_bf16(
    const uint8_t* src_nvfp4,
    const uint8_t* block_scales_ue4m3,
    const float* outer_scales_f32,
    const float* channel_mean_f32,
    uint16_t* dst_bf16,
    int64_t rows,
    int64_t valid_rows,
    int32_t num_heads,
    int32_t head_dim,
    void* stream) {
    if (rows == 0) return 0;
    if (rows < 0 || valid_rows < 0 || valid_rows > rows || num_heads <= 0 || head_dim <= 0 ||
        (head_dim % 16) != 0) {
        return -1;
    }
    if (src_nvfp4 == nullptr || block_scales_ue4m3 == nullptr || outer_scales_f32 == nullptr ||
        dst_bf16 == nullptr) {
        return -1;
    }
    const int64_t total_bytes =
        rows * static_cast<int64_t>(num_heads) * static_cast<int64_t>(head_dim >> 1);
    const int64_t grid = (total_bytes + kThreads - 1) / kThreads;
    k_dequant_qkv_nvfp4_bf16<<<static_cast<unsigned int>(grid), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        src_nvfp4, block_scales_ue4m3, outer_scales_f32, channel_mean_f32, dst_bf16,
        rows, valid_rows, num_heads, head_dim);
    return check_launch(cudaGetLastError());
}

int magi2_quant_attn_sink_shift_f32(
    const uint16_t* q_bf16,
    const float* k_mean_f32,
    const float* sinks_f32,
    float* sinks_eff_f32,
    int64_t rows,
    int64_t valid_rows,
    int32_t num_heads_q,
    int32_t num_heads_kv,
    int32_t head_dim,
    void* stream) {
    if (rows == 0) return 0;
    if (rows < 0 || valid_rows < 0 || valid_rows > rows || num_heads_q <= 0 ||
        num_heads_kv <= 0 || (num_heads_q % num_heads_kv) != 0 || head_dim <= 0) {
        return -1;
    }
    if (q_bf16 == nullptr || k_mean_f32 == nullptr || sinks_f32 == nullptr ||
        sinks_eff_f32 == nullptr) {
        return -1;
    }
    const int32_t group_size = num_heads_q / num_heads_kv;
    const int64_t total_items = rows * static_cast<int64_t>(num_heads_q);
    const int64_t grid = (total_items + kWarpsPerBlock - 1) / kWarpsPerBlock;
    k_quant_attn_sink_shift_f32<<<static_cast<unsigned int>(grid), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        q_bf16, k_mean_f32, sinks_f32, sinks_eff_f32, rows, valid_rows, num_heads_q, group_size, head_dim);
    return check_launch(cudaGetLastError());
}

void magi2_quant_attn_abi_info(
    uint32_t* out_abi_version,
    uint32_t* out_fp8_default_block,
    uint32_t* out_nvfp4_group_size) {
    if (out_abi_version) *out_abi_version = MAGI2_QUANT_ATTN_ABI_VERSION;
    if (out_fp8_default_block) *out_fp8_default_block = MAGI2_QUANT_ATTN_FP8_DEFAULT_BLOCK;
    if (out_nvfp4_group_size) *out_nvfp4_group_size = MAGI2_QUANT_ATTN_NVFP4_GROUP_SIZE;
}

}  // extern "C"
