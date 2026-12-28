#include "common.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cmath>
#include <cstdint>

namespace {
constexpr int kEngramDim = 5120;
constexpr int kEngramCopies = 4;
constexpr int kEngramThreads = 256;
constexpr int kEngramItems = kEngramDim / kEngramThreads;

__device__ float warp_sum(float value) {
  for (int offset = 16; offset; offset >>= 1)
    value += __shfl_down_sync(0xffffffffu, value, offset);
  return value;
}

// One block per (token, residual stream), keeping the residual in registers.
__global__ void engram_gate_kernel(const uint16_t* x, const uint16_t* kv,
    const uint16_t* q_weight, const uint16_t* k_weight, const uint8_t* text_mask,
    uint16_t* out) {
  const size_t row = blockIdx.x;
  const size_t copy = blockIdx.y;
  const int tid = threadIdx.x;
  const size_t x_base = (row * kEngramCopies + copy) * kEngramDim;
  if (text_mask && !text_mask[row]) {
    for (int col = tid; col < kEngramDim; col += kEngramThreads)
      out[x_base + col] = x[x_base + col];
    return;
  }
  const size_t key_base = (row * (kEngramCopies + 1) + copy) * kEngramDim;
  const size_t value_base = (row * (kEngramCopies + 1) + kEngramCopies) * kEngramDim;
  float residual[kEngramItems];
  float xx = 0, kk = 0, dot = 0;
#pragma unroll
  for (int i = 0; i < kEngramItems; ++i) {
    const int col = tid + i * kEngramThreads;
    const float h = bf16_to_f32(x[x_base + col]);
    const float k = bf16_to_f32(kv[key_base + col]);
    const float weight = bf16_to_f32(q_weight[copy * kEngramDim + col]) *
                         bf16_to_f32(k_weight[copy * kEngramDim + col]);
    residual[i] = h;
    xx = __fadd_rn(xx, __fmul_rn(h, h));
    kk = __fadd_rn(kk, __fmul_rn(k, k));
    dot = __fadd_rn(dot, __fmul_rn(__fmul_rn(h, weight), k));
  }
  xx = warp_sum(xx); kk = warp_sum(kk); dot = warp_sum(dot);
  __shared__ float sums[3][8];
  const int lane = tid % 32, warp = tid / 32;
  if (lane == 0) { sums[0][warp] = xx; sums[1][warp] = kk; sums[2][warp] = dot; }
  __syncthreads();
  if (warp == 0) {
    xx = warp_sum(lane < 8 ? sums[0][lane] : 0);
    kk = warp_sum(lane < 8 ? sums[1][lane] : 0);
    dot = warp_sum(lane < 8 ? sums[2][lane] : 0);
    if (lane == 0) {
      const float rstd = rsqrtf(xx / kEngramDim + 1e-20f) * rsqrtf(kk / kEngramDim + 1e-20f);
      dot = __fmul_rn(__fmul_rn(dot, rstd), rsqrtf(float(kEngramDim)));
      sums[0][0] = sigmoid_f32(copysignf(sqrtf(fmaxf(fabsf(dot), 1e-6f)), dot));
    }
  }
  __syncthreads();
  const float gate = sums[0][0];
#pragma unroll
  for (int i = 0; i < kEngramItems; ++i) {
    const int col = tid + i * kEngramThreads;
    const float value = bf16_to_f32(kv[value_base + col]);
    out[x_base + col] = __bfloat16_as_ushort(__float2bfloat16_rn(
        __fadd_rn(residual[i], __fmul_rn(gate, value))));
  }
}
}  // namespace

extern "C" cuteafd_status_t cuteafd_cuda_engram_gate_bf16_async(
    const uint16_t* x, const uint16_t* kv, const uint16_t* q_weight,
    const uint16_t* k_weight, const uint8_t* text_mask, uint16_t* out,
    int rows, void* cuda_stream) {
  if (!x || !kv || !q_weight || !k_weight || !out || rows <= 0) {
    cuteafd_set_last_error_message("engram gate requires non-null tensors and positive rows");
    return CUTEAFD_STATUS_INVALID_ARGUMENT;
  }
  engram_gate_kernel<<<dim3(rows, kEngramCopies), kEngramThreads, 0,
      reinterpret_cast<cudaStream_t>(cuda_stream)>>>(x, kv, q_weight, k_weight, text_mask, out);
  return status_from_cuda(cudaGetLastError());
}

namespace {
__global__ void engram_dequant_kernel(const uint8_t* weights, const uint8_t* scales, uint16_t* out) {
  const size_t row = blockIdx.x;
  const size_t col = threadIdx.x;
  __nv_fp8_e4m3 value;
  value.__x = weights[row * 256 + col];
  const uint8_t exponent = scales[row * 8 + col / 32];
  const float scale = exponent == 255 ? CUDART_NAN_F :
      __int_as_float(exponent == 0 ? 0x00400000u : uint32_t(exponent) << 23);
  out[row * 256 + col] = __bfloat16_as_ushort(__float2bfloat16_rn(static_cast<float>(value) * scale));
}
}
extern "C" cuteafd_status_t cuteafd_cuda_engram_dequant_bf16_async(
    const uint8_t* weights, const uint8_t* scales, uint16_t* out, int hash_rows, void* cuda_stream) {
  if (!weights || !scales || !out || hash_rows <= 0) {
    cuteafd_set_last_error_message("engram dequant requires non-null tensors and positive rows");
    return CUTEAFD_STATUS_INVALID_ARGUMENT;
  }
  engram_dequant_kernel<<<hash_rows, 256, 0, reinterpret_cast<cudaStream_t>(cuda_stream)>>>(weights, scales, out);
  return status_from_cuda(cudaGetLastError());
}

namespace {
__global__ void engram_nvfp4_dequant_kernel(const uint8_t* weights, const uint8_t* scales,
    float global_scale, uint16_t* out) {
  const size_t row = blockIdx.x;
  const size_t col = threadIdx.x;
  const uint8_t packed = weights[row * 128 + col / 2];
  const uint8_t code = (packed >> ((col & 1) * 4)) & 15;
  const float magnitudes[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  const float value = (code & 8) ? -magnitudes[code & 7] : magnitudes[code & 7];
  __nv_fp8_e4m3 scale;
  scale.__x = scales[row * 16 + col / 16];
  out[row * 256 + col] = __bfloat16_as_ushort(__float2bfloat16_rn(
      __fmul_rn(__fmul_rn(value, static_cast<float>(scale)), global_scale)));
}
}
extern "C" cuteafd_status_t cuteafd_cuda_engram_nvfp4_dequant_bf16_async(
    const uint8_t* weights, const uint8_t* scales, float global_scale,
    uint16_t* out, int hash_rows, void* cuda_stream) {
  if (!weights || !scales || !out || hash_rows <= 0 || !std::isfinite(global_scale) || global_scale <= 0.f) {
    cuteafd_set_last_error_message("NVFP4 engram dequant requires tensors, positive rows and a finite positive global scale");
    return CUTEAFD_STATUS_INVALID_ARGUMENT;
  }
  engram_nvfp4_dequant_kernel<<<hash_rows, 256, 0,
      reinterpret_cast<cudaStream_t>(cuda_stream)>>>(weights, scales, global_scale, out);
  return status_from_cuda(cudaGetLastError());
}

namespace {
constexpr uint32_t kEngramHeads = 24u;
constexpr uint32_t kFq6Nibbles = 0x0f0f0f0fu;

__device__ __forceinline__ uint32_t fq6_k0(uint32_t lane) {
  constexpr uint32_t k0[4] = {0xa4b0a0d3u, 0x56a38bfbu, 0x67bc822du, 0xed744423u};
  return k0[lane];
}

__device__ __forceinline__ uint32_t fq6_k1(uint32_t lane) {
  constexpr uint32_t k1[4] = {0xca260199u, 0xe0a3bae7u, 0x30541ca5u, 0x6764aa37u};
  return k1[lane];
}

__device__ __forceinline__ uint32_t fq6_nibble_sum(uint32_t x) {
  return x - 15u * ((x >> 4) & kFq6Nibbles);
}

// FITQ 2.0 int8row dequant: U8 [hash_rows, 256] + F16 [hash_rows] -> BF16 [hash_rows, 256].
// Exact match to upstream fitq/format/tables.py: bf16_rn((f32(u8) - 128.0) * f16_to_f32(scale)).
// On masked image rows (text_mask[row / 24] == 0), emits literal BF16 +0.0 (0x0000) directly.
__global__ void engram_int8row_dequant_kernel(const uint8_t* __restrict__ weights,
    const uint16_t* __restrict__ scales_f16, const uint8_t* __restrict__ text_mask,
    uint16_t* __restrict__ out) {
  const size_t row = blockIdx.x;
  const size_t col = threadIdx.x;
  const size_t idx = row * 256 + col;
  if (text_mask != nullptr && text_mask[row / kEngramHeads] == 0) {
    out[idx] = 0u;
    return;
  }
  const float scale = __half2float(__ushort_as_half(scales_f16[row]));
  const float centered = static_cast<float>(static_cast<int>(weights[idx]) - 128);
  out[idx] = __bfloat16_as_ushort(__float2bfloat16_rn(__fmul_rn(centered, scale)));
}

// FITQ 2.0 packedrow (fq6) dequant: 64 threads/block (4 columns/thread), 16-word __shared__
// coarse ring + 32 planar 4-bit fine words + F16 [hash_rows] + manifest FP32 unit -> BF16 [hash_rows, 256].
// Exact match to upstream fitq/format/tables.py: bf16_rn(((f32(q) - 120.0) * unit) * f16_to_f32(scale)).
// On masked image rows (text_mask[row / 24] == 0), emits literal BF16 +0.0 (0x0000) directly.
__global__ void engram_fq6_dequant_kernel(const uint32_t* __restrict__ streams,
    const uint16_t* __restrict__ scales_f16, float unit,
    const uint8_t* __restrict__ text_mask, uint16_t* __restrict__ out) {
  const size_t row = blockIdx.x;
  const uint32_t t = threadIdx.x;
  const size_t out_base = row * 256 + static_cast<size_t>(t) * 4;
  // Block-uniform check before __syncthreads so masked image rows never read streams or scales.
  if (text_mask != nullptr && text_mask[row / kEngramHeads] == 0) {
    if ((reinterpret_cast<uintptr_t>(out) & 7u) == 0) {
      *reinterpret_cast<uint64_t*>(out + out_base) = 0ull;
    } else {
      out[out_base + 0] = 0u;
      out[out_base + 1] = 0u;
      out[out_base + 2] = 0u;
      out[out_base + 3] = 0u;
    }
    return;
  }

  __shared__ uint32_t s_ring[16];
  const size_t stream_base = row * 48;
  if (t < 16u) {
    s_ring[t] = streams[stream_base + t];
  }
  const uint32_t fine_word = streams[stream_base + 16u + (t >> 1)];
  const float scale = __half2float(__ushort_as_half(scales_f16[row]));
  __syncthreads();

  const uint32_t start = (8u * t + 488u) & 511u;
  const uint32_t word = start >> 5;
  const uint32_t shift = start & 31u;
  const uint32_t state = __funnelshift_l(s_ring[(word + 1u) & 15u], s_ring[word], shift);
  const uint32_t a = state * fq6_k0(t & 3u);
  const uint32_t b = state * fq6_k1(t & 3u);
  const uint32_t coarse = fq6_nibble_sum(a) + fq6_nibble_sum(b);
  const uint32_t fine_val = (fine_word >> (4u * (t & 1u))) & kFq6Nibbles;
  const uint32_t q = 3u * coarse + 4u * fine_val;

  uint16_t h[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int qi = static_cast<int>((q >> (8 * i)) & 0xffu);
    const float centered = static_cast<float>(qi - 120);
    const float val = __fmul_rn(__fmul_rn(centered, unit), scale);
    h[i] = __bfloat16_as_ushort(__float2bfloat16_rn(val));
  }
  if ((reinterpret_cast<uintptr_t>(out) & 7u) == 0) {
    const uint64_t packed = static_cast<uint64_t>(h[0])
        | (static_cast<uint64_t>(h[1]) << 16)
        | (static_cast<uint64_t>(h[2]) << 32)
        | (static_cast<uint64_t>(h[3]) << 48);
    *reinterpret_cast<uint64_t*>(out + out_base) = packed;
  } else {
    out[out_base + 0] = h[0];
    out[out_base + 1] = h[1];
    out[out_base + 2] = h[2];
    out[out_base + 3] = h[3];
  }
}
}  // namespace

extern "C" cuteafd_status_t cuteafd_cuda_engram_int8row_dequant_bf16_async(
    const uint8_t* weights, const uint16_t* scales_f16, const uint8_t* text_mask,
    uint16_t* out, int hash_rows, void* cuda_stream) {
  if (!weights || !scales_f16 || !out || hash_rows <= 0) {
    cuteafd_set_last_error_message("int8row engram dequant requires non-null tensors and positive rows");
    return CUTEAFD_STATUS_INVALID_ARGUMENT;
  }
  if ((reinterpret_cast<uintptr_t>(scales_f16) & 1u) != 0 ||
      (reinterpret_cast<uintptr_t>(out) & 1u) != 0) {
    cuteafd_set_last_error_message("int8row engram dequant requires 2-byte aligned scales and output");
    return CUTEAFD_STATUS_INVALID_ARGUMENT;
  }
  if (text_mask != nullptr && (hash_rows % static_cast<int>(kEngramHeads)) != 0) {
    cuteafd_set_last_error_message("int8row engram dequant with text_mask requires hash_rows divisible by 24");
    return CUTEAFD_STATUS_INVALID_ARGUMENT;
  }
  engram_int8row_dequant_kernel<<<hash_rows, 256, 0,
      reinterpret_cast<cudaStream_t>(cuda_stream)>>>(weights, scales_f16, text_mask, out);
  return status_from_cuda(cudaGetLastError());
}

extern "C" cuteafd_status_t cuteafd_cuda_engram_fq6_dequant_bf16_async(
    const uint32_t* streams, const uint16_t* scales_f16, float unit,
    const uint8_t* text_mask, uint16_t* out, int hash_rows, void* cuda_stream) {
  if (!streams || !scales_f16 || !out || hash_rows <= 0 || !std::isfinite(unit) || unit <= 0.f) {
    cuteafd_set_last_error_message(
        "fq6 engram dequant requires non-null tensors, positive rows and a finite positive unit");
    return CUTEAFD_STATUS_INVALID_ARGUMENT;
  }
  if ((reinterpret_cast<uintptr_t>(streams) & 3u) != 0 ||
      (reinterpret_cast<uintptr_t>(scales_f16) & 1u) != 0 ||
      (reinterpret_cast<uintptr_t>(out) & 1u) != 0) {
    cuteafd_set_last_error_message(
        "fq6 engram dequant requires 4-byte aligned streams and 2-byte aligned scales/output");
    return CUTEAFD_STATUS_INVALID_ARGUMENT;
  }
  if (text_mask != nullptr && (hash_rows % static_cast<int>(kEngramHeads)) != 0) {
    cuteafd_set_last_error_message("fq6 engram dequant with text_mask requires hash_rows divisible by 24");
    return CUTEAFD_STATUS_INVALID_ARGUMENT;
  }
  engram_fq6_dequant_kernel<<<hash_rows, 64, 0,
      reinterpret_cast<cudaStream_t>(cuda_stream)>>>(streams, scales_f16, unit, text_mask, out);
  return status_from_cuda(cudaGetLastError());
}
